"""Acoplamento serial 3D OpenMC <-> PySubchannel — Test Case 2A (Feixe PWR 5x5).

Implementa o protocolo completo da Seção 4–6 de `test-case-2a-benchmark-spec.md`
(Xie et al., 2023 / Jareteg et al., 2014) preservando integralmente o núcleo MIT
do PySubchannel (zero imports obrigatórios de `openmc`/`h5py` no host):

  - `--openmc-backend auto|docker|native|surrogate`
    * `docker`: executa OpenMC (ex.: `openmc/openmc:latest`) e extrai tallies HDF5
      dentro do container, devolvendo `.npz`/`.json` para o PySubchannel no host.
    * `native`: executa `openmc` instalado localmente com `OPENMC_CROSS_SECTIONS`.
    * `surrogate`: modelo físico 3D pino-a-pino em xadrez 4%/2% (rápido, sem OpenMC).
  - `--fluid-mode iapws|constant`
    * `iapws`: tabela IAPWS-IF97 real com cache binário `.npz`.
    * `constant`: propriedades constantes exatas da Tabela 8
      (rho=759.85, cp=4899.0, k=0.5826, mu=9.177e-5).
  - Mapeamento bidirecional exato:
    * Potência nodal pino-a-pino `q_rod(n_z, 5, 5)` preservando o contraste 4%/2%
      (sem diluição média canal->pino).
    * Conversão explícita de eixo Y: `(ry, rx)` (`ry=0` em `-y`) <-> `RectLattice`
      `(r, c)` (`r = N - 1 - ry`, `c = rx`).
    * Feedback Doppler efetivo de Arnold & Dannels (`T_s + 0.35*(T_c - T_s)`).
    * Refletores axiais inferior/superior de 0.2 m atualizados com médias de entrada/saída.
  - Sub-relaxação (Picard padrão `omega=0.5`, Aitken ou Robbins-Monro) e critério
    de convergência hierárquica em 3 níveis (Δk_eff, RMS de campos e piso MC).
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from pysubchannel.core.properties import build_or_load_iapws_table, enthalpy_from_pt
from pysubchannel.core.state import FluidTable2D
from pysubchannel.coupling import (
    EV_TO_JOULE,
    FieldRelaxer,
    HierarchicalConvergenceReport,
    PinCellFeedback,
    RelaxationConfig,
    build_constant_property_fluid_table,
    evaluate_hierarchical_convergence,
    extract_pin_cell_feedback,
    map_pin_power_w_to_session,
    patch_openmc_materials_xml,
    pysc_pin_to_openmc_lattice_rc,
)
from pysubchannel.io import SimulationInput, build_simulation, save_result_bundle
from pysubchannel.io.runner import export_standard_outputs
from pysubchannel.performance.metrics import evaluate_performance

# Constantes de referência do Test Case 2A (Tabela 8 e Seção 6)
TABLE8_RHO_COOL = 759.85       # kg/m^3
TABLE8_CP_COOL = 4899.0        # J/(kg*K)
TABLE8_K_COOL = 0.5826         # W/(m*K)
TABLE8_MU_COOL = 9.177e-5      # Pa*s

KEFF_REF_JARETEG = 1.17109
KEFF_REF_XIE = 1.17260
DEFAULT_NUCLEAR_DATA_CANDIDATES = (
    Path(r"d:\trab\openmc\nuclear_data\cross_sections.xml"),
    Path("/nuclear_data/cross_sections.xml"),
)


@dataclass(frozen=True)
class TransportStepResult:
    """Saída normalizada de uma iteração neutrônica 3D (n_z, 5, 5)."""

    pin_power_raw: NDArray[np.float64]       # (n_z, N, N)
    pin_power_std: NDArray[np.float64] | None
    z_edges_m: NDArray[np.float64]           # (n_z + 1,) [m] (escala global 0.2 -> 3.2 m)
    k_eff: float
    k_eff_std: float
    score_used: str = "heating-local"
    source_rate_nps: float | None = None
    unit: str = "eV/src"


class TestCase2ATransportDriver(Protocol):
    """Protocolo interno dos drivers de transporte 3D do Test Case 2A."""

    def initialize(self) -> None: ...

    def update_materials(
        self,
        t_fuel_eff_k: NDArray[np.float64],
        t_cool_k: NDArray[np.float64],
        rho_cool_kg_m3: NDArray[np.float64],
        *,
        t_cool_inlet_k: float,
        rho_cool_inlet_kg_m3: float,
        t_cool_outlet_k: float,
        rho_cool_outlet_kg_m3: float,
    ) -> None: ...

    def run_transport(self, iteration: int) -> TransportStepResult: ...

    def finalize(self) -> None: ...


# =============================================================================
# 1. GERADORES DOS SCRIPTS AUXILIARES OPENMC (MODELO 3D + EXTRATOR HDF5)
# =============================================================================
def _render_build_model_coupled_py(
    *,
    n_axial: int,
    batches: int,
    inactive: int,
    particles: int,
    t_fuel_init: float,
    t_cool_init: float,
    rho_cool_init_g_cm3: float,
    t_gap_init: float = 560.0,
    t_clad_init: float = 560.0,
) -> str:
    return f'''"""Gera XMLs OpenMC 3D com materiais clonados por nó para o Test Case 2A (5x5)."""

import json
import openmc

N_AXIAL_ACTIVE = {int(n_axial)}
N_PINS = 5
BATCHES = {int(batches)}
INACTIVE = {int(inactive)}
PARTICLES = {int(particles)}

T_COOLANT_INIT = {float(t_cool_init)!r}
T_FUEL_INIT = {float(t_fuel_init)!r}
T_GAP_INIT = {float(t_gap_init)!r}
T_CLAD_INIT = {float(t_clad_init)!r}

# Geometria [cm] (Tabela 7 e Fig. 25 de Xie et al., 2023)
PITCH = 1.25
HALF_W = 0.5 * N_PINS * PITCH
R_FUEL = 0.41
R_CLAD_IN = 0.42
R_CLAD_OUT = 0.48

Z_BOT = 0.0
Z_ACT_BOT = 20.0
Z_ACT_TOP = 320.0
Z_TOP = 340.0

# Densidades [g/cm^3] (Tabela 8 de Xie et al., 2023)
RHO_FUEL = 10.3
RHO_GAP = 1.625e-4
RHO_CLAD = 6.5
RHO_COOLANT = {float(rho_cool_init_g_cm3)!r}
BORON_PPMW = 1000.0


def make_uo2(enrichment_wt: float, temperature: float, name: str) -> openmc.Material:
    mat = openmc.Material(name=name, temperature=temperature)
    mat.set_density('g/cm3', RHO_FUEL)
    mat.add_element('U', 1.0, enrichment=enrichment_wt)
    mat.add_element('O', 2.0)
    return mat


def make_helium(temperature: float, name: str = 'gap_he') -> openmc.Material:
    mat = openmc.Material(name=name, temperature=temperature)
    mat.set_density('g/cm3', RHO_GAP)
    mat.add_element('He', 1.0)
    return mat


def make_zircaloy2(temperature: float, name: str = 'clad_zircaloy2') -> openmc.Material:
    mat = openmc.Material(name=name, temperature=temperature)
    mat.set_density('g/cm3', RHO_CLAD)
    mat.add_element('Zr', 0.98135, 'wo')
    mat.add_element('Sn', 0.01450, 'wo')
    mat.add_element('Fe', 0.00135, 'wo')
    mat.add_element('Cr', 0.00100, 'wo')
    mat.add_element('Ni', 0.00055, 'wo')
    mat.add_element('O',  0.00125, 'wo')
    return mat


def make_borated_water(
    temperature: float,
    density: float = RHO_COOLANT,
    boron_ppmw: float = BORON_PPMW,
    name: str = 'coolant_h2o_1000ppmB',
) -> openmc.Material:
    w_b = boron_ppmw * 1.0e-6
    w_h2o = 1.0 - w_b
    m_h = 2.0 * 1.00794
    m_o = 15.9994
    m_h2o = m_h + m_o
    mat = openmc.Material(name=name, temperature=temperature)
    mat.set_density('g/cm3', density)
    mat.add_element('H', w_h2o * (m_h / m_h2o), 'wo')
    mat.add_element('O', w_h2o * (m_o / m_h2o), 'wo')
    mat.add_element('B', w_b, 'wo')
    mat.add_s_alpha_beta('c_H_in_H2O')
    return mat


fuel_4pct_base = make_uo2(4.0, T_FUEL_INIT, name='fuel_uo2_4pct_base')
fuel_2pct_base = make_uo2(2.0, T_FUEL_INIT, name='fuel_uo2_2pct_base')
gap_mat = make_helium(T_GAP_INIT)
clad_mat = make_zircaloy2(T_CLAD_INIT)
coolant_bot = make_borated_water(T_COOLANT_INIT, name='coolant_bottom_reflector')
coolant_top = make_borated_water(T_COOLANT_INIT, name='coolant_top_reflector')
coolant_outer = make_borated_water(T_COOLANT_INIT, name='coolant_outer_safety')

all_materials = [gap_mat, clad_mat, coolant_bot, coolant_top, coolant_outer]

r_fuel_surf = openmc.ZCylinder(r=R_FUEL)
r_clad_in_surf = openmc.ZCylinder(r=R_CLAD_IN)
r_clad_out_surf = openmc.ZCylinder(r=R_CLAD_OUT)


def make_pin_universe(fuel_m: openmc.Material, cool_m: openmc.Material, tag: str) -> openmc.Universe:
    c_fuel = openmc.Cell(name=f'fuel_{{tag}}', fill=fuel_m, region=-r_fuel_surf)
    c_gap = openmc.Cell(name=f'gap_{{tag}}', fill=gap_mat, region=+r_fuel_surf & -r_clad_in_surf)
    c_clad = openmc.Cell(name=f'clad_{{tag}}', fill=clad_mat, region=+r_clad_in_surf & -r_clad_out_surf)
    c_cool = openmc.Cell(name=f'cool_{{tag}}', fill=cool_m, region=+r_clad_out_surf)
    return openmc.Universe(name=f'univ_{{tag}}', cells=[c_fuel, c_gap, c_clad, c_cool])


outer_coolant_univ = openmc.Universe(
    name='outer_coolant',
    cells=[openmc.Cell(fill=coolant_outer)],
)

# Rede 3D (N_AXIAL_ACTIVE, 5, 5):
# ATENCAO: em openmc.RectLattice, r=0 eh +y (topo) e r=N-1 eh -y (fundo).
# Ja em openmc.RegularMesh e no PySubchannel, ry=0 eh -y e ry=N-1 eh +y.
# Portanto: r = (N_PINS - 1) - ry, c = rx.
# O material_map.json ja grava os IDs na ordem [k][ry][rx] para indexacao direta.
lattice = openmc.RectLattice(name='pwr_5x5_checkerboard')
lattice.outer = outer_coolant_univ
dz = (Z_ACT_TOP - Z_ACT_BOT) / N_AXIAL_ACTIVE
lattice.lower_left = (-HALF_W, -HALF_W, Z_ACT_BOT)
lattice.pitch = (PITCH, PITCH, dz)

fuel_ids_ry_rx = [[[0 for _ in range(N_PINS)] for _ in range(N_PINS)] for _ in range(N_AXIAL_ACTIVE)]
cool_ids_ry_rx = [[[0 for _ in range(N_PINS)] for _ in range(N_PINS)] for _ in range(N_AXIAL_ACTIVE)]

universes_3d = []
for k in range(N_AXIAL_ACTIVE):
    layer = []
    for r in range(N_PINS):
        ry = (N_PINS - 1) - r
        row_u = []
        for c in range(N_PINS):
            rx = c
            is_high = (r + c) % 2 == 0
            base_fuel = fuel_4pct_base if is_high else fuel_2pct_base
            f_clone = base_fuel.clone()
            f_clone.name = f'fuel_{{"4pct" if is_high else "2pct"}}_z{{k:02d}}_ry{{ry}}_rx{{rx}}'
            w_clone = coolant_outer.clone()
            w_clone.name = f'cool_z{{k:02d}}_ry{{ry}}_rx{{rx}}'
            all_materials.extend([f_clone, w_clone])
            fuel_ids_ry_rx[k][ry][rx] = int(f_clone.id)
            cool_ids_ry_rx[k][ry][rx] = int(w_clone.id)
            row_u.append(make_pin_universe(f_clone, w_clone, f'z{{k:02d}}_ry{{ry}}_rx{{rx}}'))
        layer.append(row_u)
    universes_3d.append(layer)
lattice.universes = universes_3d

x_min = openmc.XPlane(x0=-HALF_W, boundary_type='reflective')
x_max = openmc.XPlane(x0=+HALF_W, boundary_type='reflective')
y_min = openmc.YPlane(y0=-HALF_W, boundary_type='reflective')
y_max = openmc.YPlane(y0=+HALF_W, boundary_type='reflective')

z_bot = openmc.ZPlane(z0=Z_BOT, boundary_type='vacuum')
z_act_bot = openmc.ZPlane(z0=Z_ACT_BOT)
z_act_top = openmc.ZPlane(z0=Z_ACT_TOP)
z_top = openmc.ZPlane(z0=Z_TOP, boundary_type='vacuum')

radial_box = +x_min & -x_max & +y_min & -y_max

bottom_refl_cell = openmc.Cell(
    name='bottom_water_reflector',
    fill=coolant_bot,
    region=radial_box & +z_bot & -z_act_bot,
)
active_assembly_cell = openmc.Cell(
    name='active_5x5_assembly',
    fill=lattice,
    region=radial_box & +z_act_bot & -z_act_top,
)
top_refl_cell = openmc.Cell(
    name='top_water_reflector',
    fill=coolant_top,
    region=radial_box & +z_act_top & -z_top,
)

root_universe = openmc.Universe(
    name='root',
    cells=[bottom_refl_cell, active_assembly_cell, top_refl_cell],
)
geometry = openmc.Geometry(root_universe)
materials = openmc.Materials(all_materials)

settings = openmc.Settings()
settings.run_mode = 'eigenvalue'
settings.batches = BATCHES
settings.inactive = INACTIVE
settings.particles = PARTICLES
source_box = openmc.stats.Box(
    lower_left=(-HALF_W, -HALF_W, Z_ACT_BOT),
    upper_right=(+HALF_W, +HALF_W, Z_ACT_TOP),
)
settings.source = openmc.IndependentSource(
    space=source_box,
    constraints={{'fissionable': True}},
)
settings.temperature = {{
    'default': T_COOLANT_INIT,
    'method': 'interpolation',
    'range': (500.0, 2000.0),
    'tolerance': 1000.0,
}}

entropy_mesh = openmc.RegularMesh()
entropy_mesh.lower_left = (-HALF_W, -HALF_W, Z_ACT_BOT)
entropy_mesh.upper_right = (+HALF_W, +HALF_W, Z_ACT_TOP)
entropy_mesh.dimension = (5, 5, 20)
settings.entropy_mesh = entropy_mesh

tallies = openmc.Tallies()
energy_2g_filter = openmc.EnergyFilter([0.0, 0.625, 20.0e6])

pin_power_mesh = openmc.RegularMesh(name='pin_power_3d_mesh')
pin_power_mesh.lower_left = (-HALF_W, -HALF_W, Z_ACT_BOT)
pin_power_mesh.upper_right = (+HALF_W, +HALF_W, Z_ACT_TOP)
pin_power_mesh.dimension = (N_PINS, N_PINS, N_AXIAL_ACTIVE)

t_pin_power = openmc.Tally(name='pin_power_3d')
t_pin_power.filters = [openmc.MeshFilter(pin_power_mesh)]
t_pin_power.scores = ['heating-local', 'kappa-fission', 'fission']
tallies.append(t_pin_power)

central_axial_mesh = openmc.RegularMesh(name='central_pin_axial_mesh')
central_axial_mesh.lower_left = (-0.5 * PITCH, -0.5 * PITCH, Z_BOT)
central_axial_mesh.upper_right = (+0.5 * PITCH, +0.5 * PITCH, Z_TOP)
central_axial_mesh.dimension = (1, 1, 170)

t_axial_flux = openmc.Tally(name='axial_flux_central_pin')
t_axial_flux.filters = [openmc.MeshFilter(central_axial_mesh), energy_2g_filter]
t_axial_flux.scores = ['flux']
tallies.append(t_axial_flux)

radial_mid_mesh = openmc.RegularMesh(name='radial_midplane_mesh')
radial_mid_mesh.lower_left = (-HALF_W, -HALF_W, 165.0)
radial_mid_mesh.upper_right = (+HALF_W, +HALF_W, 175.0)
radial_mid_mesh.dimension = (50, 50, 1)

t_radial_flux = openmc.Tally(name='radial_flux_midplane')
t_radial_flux.filters = [openmc.MeshFilter(radial_mid_mesh), energy_2g_filter]
t_radial_flux.scores = ['flux']
tallies.append(t_radial_flux)

t_global = openmc.Tally(name='global_heating')
t_global.scores = ['heating-local', 'kappa-fission']
tallies.append(t_global)

model = openmc.Model(
    geometry=geometry,
    materials=materials,
    settings=settings,
    tallies=tallies,
)
model.export_to_xml()

mat_map = {{
    'n_axial': N_AXIAL_ACTIVE,
    'n_pins': N_PINS,
    'index_order': 'z_ry_rx_with_ry0_at_minus_y',
    'fuel_ids': fuel_ids_ry_rx,
    'cool_ids': cool_ids_ry_rx,
    'bottom_reflector_id': int(coolant_bot.id),
    'top_reflector_id': int(coolant_top.id),
    'outer_coolant_id': int(coolant_outer.id),
    'clad_id': int(clad_mat.id),
    'gap_id': int(gap_mat.id),
    'pin_power_tally_id': int(t_pin_power.id),
}}
with open('material_map.json', 'w', encoding='utf-8') as fh:
    json.dump(mat_map, fh, indent=2)
print(f"XMLs 3D gerados com sucesso: {{len(all_materials)}} materiais (n_z={{N_AXIAL_ACTIVE}}).")
'''


def _render_extract_statepoint_py(preferred_score: str = "heating-local") -> str:
    return f'''"""Extrai tallies do statepoint HDF5 OpenMC para NPZ/JSON (sem h5py no host)."""

import glob
import json
import os
import re
import numpy as np
import openmc

PREFERRED_SCORE = {preferred_score!r}


def find_latest_statepoint(directory: str = '.') -> str:
    candidates = glob.glob(os.path.join(directory, 'statepoint.*.h5'))
    if not candidates:
        raise FileNotFoundError(f"Nenhum statepoint.*.h5 encontrado em '{{directory}}'.")

    def batch_num(path_str: str) -> int:
        m = re.search(r'statepoint\\.(\\d+)\\.h5$', path_str)
        return int(m.group(1)) if m else -1

    return max(candidates, key=batch_num)


def extract_2g(tally: openmc.Tally):
    mesh_axis = None
    energy_axis = None
    mesh = None
    for idx, flt in enumerate(tally.filters):
        if isinstance(flt, openmc.MeshFilter):
            mesh_axis = idx
            mesh = flt.mesh
        elif isinstance(flt, openmc.EnergyFilter):
            energy_axis = idx
    nx, ny, nz = (int(d) for d in mesh.dimension)
    shapes = [len(f.bins) for f in tally.filters]
    s_idx = tally.get_score_index('flux')
    mean_nd = tally.mean[:, 0, s_idx].reshape(*shapes)
    std_nd = tally.std_dev[:, 0, s_idx].reshape(*shapes)
    if mesh_axis != 0:
        mean_nd = np.moveaxis(mean_nd, [mesh_axis, energy_axis], [0, 1])
        std_nd = np.moveaxis(std_nd, [mesh_axis, energy_axis], [0, 1])
    return (
        mean_nd[:, 0].reshape((nz, ny, nx)),
        std_nd[:, 0].reshape((nz, ny, nx)),
        mean_nd[:, 1].reshape((nz, ny, nx)),
        std_nd[:, 1].reshape((nz, ny, nx)),
        mesh,
    )


sp_path = find_latest_statepoint('.')
with openmc.StatePoint(sp_path) as sp:
    t_pin = sp.get_tally(name='pin_power_3d')
    score_used = PREFERRED_SCORE
    if score_used not in t_pin.scores:
        score_used = 'kappa-fission'
    s_idx = t_pin.get_score_index(score_used)
    mesh = t_pin.find_filter(openmc.MeshFilter).mesh
    nx, ny, nz = (int(d) for d in mesh.dimension)
    pin_mean = np.asarray(t_pin.mean[:, 0, s_idx], dtype=np.float64).reshape((nz, ny, nx))
    pin_std = np.asarray(t_pin.std_dev[:, 0, s_idx], dtype=np.float64).reshape((nz, ny, nx))
    if float(np.sum(np.maximum(pin_mean, 0.0))) <= 0.0 and 'kappa-fission' in t_pin.scores:
        score_used = 'kappa-fission'
        s_idx = t_pin.get_score_index(score_used)
        pin_mean = np.asarray(t_pin.mean[:, 0, s_idx], dtype=np.float64).reshape((nz, ny, nx))
        pin_std = np.asarray(t_pin.std_dev[:, 0, s_idx], dtype=np.float64).reshape((nz, ny, nx))

    z_edges_m = np.linspace(
        float(mesh.lower_left[2]) * 1.0e-2,
        float(mesh.upper_right[2]) * 1.0e-2,
        nz + 1,
        dtype=np.float64,
    )

    payload = {{
        'pin_mean': pin_mean,
        'pin_std': pin_std,
        'z_edges_m': z_edges_m,
    }}

    try:
        th_m, th_s, fa_m, fa_s, ax_mesh = extract_2g(sp.get_tally(name='axial_flux_central_pin'))
        payload['axial_flux_th'] = th_m[:, 0, 0]
        payload['axial_flux_th_std'] = th_s[:, 0, 0]
        payload['axial_flux_fast'] = fa_m[:, 0, 0]
        payload['axial_flux_fast_std'] = fa_s[:, 0, 0]
        payload['axial_flux_z_edges_m'] = np.linspace(
            float(ax_mesh.lower_left[2]) * 1.0e-2,
            float(ax_mesh.upper_right[2]) * 1.0e-2,
            int(ax_mesh.dimension[2]) + 1,
            dtype=np.float64,
        )
    except Exception:
        pass

    try:
        th_m, th_s, fa_m, fa_s, _ = extract_2g(sp.get_tally(name='radial_flux_midplane'))
        payload['radial_flux_th'] = th_m[0, :, :]
        payload['radial_flux_fast'] = fa_m[0, :, :]
    except Exception:
        pass

    global_heating_ev = None
    try:
        t_glob = sp.get_tally(name='global_heating')
        if score_used in t_glob.scores:
            gs = t_glob.get_score_index(score_used)
            global_heating_ev = float(t_glob.mean[0, 0, gs])
    except Exception:
        pass

    keff_val = float(sp.keff.nominal_value)
    keff_std = float(sp.keff.std_dev)

np.savez('extracted_tallies.npz', **payload)
meta = {{
    'statepoint': os.path.basename(sp_path),
    'k_eff': keff_val,
    'k_eff_std': keff_std,
    'score_used': score_used,
    'global_heating_ev_src': global_heating_ev,
    'shape': [nz, ny, nx],
}}
with open('extracted_meta.json', 'w', encoding='utf-8') as fh:
    json.dump(meta, fh, indent=2)
print(f"Tallies extraídos de {{meta['statepoint']}}: k_eff={{keff_val:.5f}} +/- {{keff_std:.5f}} ({{score_used}}).")
'''


def write_openmc_helper_scripts(
    openmc_dir: Path,
    *,
    n_axial: int,
    batches: int,
    inactive: int,
    particles: int,
    t_fuel_init: float,
    t_cool_init: float,
    rho_cool_init_g_cm3: float,
    score: str = "heating-local",
) -> tuple[Path, Path]:
    """Escreve `build_model_coupled.py` e `extract_statepoint.py` em `openmc_dir`."""
    openmc_dir.mkdir(parents=True, exist_ok=True)
    build_py = openmc_dir / "build_model_coupled.py"
    extract_py = openmc_dir / "extract_statepoint.py"
    build_py.write_text(
        _render_build_model_coupled_py(
            n_axial=n_axial,
            batches=batches,
            inactive=inactive,
            particles=particles,
            t_fuel_init=t_fuel_init,
            t_cool_init=t_cool_init,
            rho_cool_init_g_cm3=rho_cool_init_g_cm3,
        ),
        encoding="utf-8",
    )
    extract_py.write_text(_render_extract_statepoint_py(score), encoding="utf-8")
    return build_py, extract_py


def update_test_case_2a_materials_xml(
    mat_xml: Path,
    mat_map: dict[str, Any],
    *,
    t_fuel_eff_k: NDArray[np.float64],
    t_cool_k: NDArray[np.float64],
    rho_cool_kg_m3: NDArray[np.float64],
    t_cool_inlet_k: float,
    rho_cool_inlet_kg_m3: float,
    t_cool_outlet_k: float,
    rho_cool_outlet_kg_m3: float,
    t_bounds_k: tuple[float, float] = (500.0, 2000.0),
) -> Path:
    """Atualiza `materials.xml` 3D respeitando indexação `(iz, ry, rx)` e refletores."""
    t_lo, t_hi = float(t_bounds_k[0]), float(t_bounds_k[1])
    fuel_ids = mat_map["fuel_ids"]
    cool_ids = mat_map["cool_ids"]
    n_z = len(fuel_ids)
    n_pins = len(fuel_ids[0])

    tf = np.clip(np.asarray(t_fuel_eff_k, dtype=np.float64), t_lo, t_hi)
    tc = np.clip(np.asarray(t_cool_k, dtype=np.float64), t_lo, t_hi)
    rc_g_cm3 = np.maximum(np.asarray(rho_cool_kg_m3, dtype=np.float64) * 1.0e-3, 1.0e-4)

    rho_map: dict[int, float] = {}
    temp_map: dict[int, float] = {}

    for k in range(n_z):
        for ry in range(n_pins):
            for rx in range(n_pins):
                fid = int(fuel_ids[k][ry][rx])
                cid = int(cool_ids[k][ry][rx])
                temp_map[fid] = float(tf[k, ry, rx])
                temp_map[cid] = float(tc[k, ry, rx])
                rho_map[cid] = float(rc_g_cm3[k, ry, rx])

    bot_id = int(mat_map["bottom_reflector_id"])
    top_id = int(mat_map["top_reflector_id"])
    temp_map[bot_id] = float(np.clip(t_cool_inlet_k, t_lo, t_hi))
    rho_map[bot_id] = float(max(rho_cool_inlet_kg_m3 * 1.0e-3, 1.0e-4))
    temp_map[top_id] = float(np.clip(t_cool_outlet_k, t_lo, t_hi))
    rho_map[top_id] = float(max(rho_cool_outlet_kg_m3 * 1.0e-3, 1.0e-4))

    if "outer_coolant_id" in mat_map:
        out_id = int(mat_map["outer_coolant_id"])
        temp_map[out_id] = float(np.clip(np.mean(tc), t_lo, t_hi))
        rho_map[out_id] = float(np.mean(rc_g_cm3))

    return patch_openmc_materials_xml(mat_xml, rho_map, temp_map)


# =============================================================================
# 2. DRIVERS DE TRANSPORTE (DOCKER, NATIVE E SURROGATE)
# =============================================================================
def resolve_nuclear_data_path(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit).expanduser().resolve()
    elif os.environ.get("OPENMC_CROSS_SECTIONS"):
        p = Path(os.environ["OPENMC_CROSS_SECTIONS"]).expanduser().resolve()
    else:
        p = next((c for c in DEFAULT_NUCLEAR_DATA_CANDIDATES if c.exists()), DEFAULT_NUCLEAR_DATA_CANDIDATES[0])
    if p.is_dir():
        p = p / "cross_sections.xml"
    if not p.is_file():
        raise FileNotFoundError(
            f"Arquivo cross_sections.xml não encontrado: '{p}'. "
            "Informe --nuclear-data ou defina OPENMC_CROSS_SECTIONS."
        )
    return p


def _cleanup_old_statepoints(openmc_dir: Path, iteration: int, *, keep: bool) -> None:
    for sp in sorted(openmc_dir.glob("statepoint.*.h5")):
        if keep:
            dst = openmc_dir / f"statepoint_iter_{max(iteration - 1, 0):02d}.h5"
            if not dst.exists():
                shutil.copy2(sp, dst)
        sp.unlink(missing_ok=True)
    for summ in (openmc_dir / "summary.h5", openmc_dir / "extracted_tallies.npz", openmc_dir / "extracted_meta.json"):
        summ.unlink(missing_ok=True)


def _load_extracted_result(openmc_dir: Path) -> TransportStepResult:
    meta = json.loads((openmc_dir / "extracted_meta.json").read_text(encoding="utf-8"))
    with np.load(openmc_dir / "extracted_tallies.npz") as data:
        pin_mean = np.ascontiguousarray(np.asarray(data["pin_mean"], dtype=np.float64))
        pin_std = np.ascontiguousarray(np.asarray(data["pin_std"], dtype=np.float64))
        z_edges_m = np.ascontiguousarray(np.asarray(data["z_edges_m"], dtype=np.float64))
    return TransportStepResult(
        pin_power_raw=pin_mean,
        pin_power_std=pin_std,
        z_edges_m=z_edges_m,
        k_eff=float(meta["k_eff"]),
        k_eff_std=float(meta["k_eff_std"]),
        score_used=str(meta.get("score_used", "heating-local")),
        unit="eV/src",
    )


class DockerOpenMCTestCase2ADriver:
    """Executa OpenMC 3D dentro do container Docker (`openmc/openmc:latest`)."""

    def __init__(
        self,
        openmc_dir: Path,
        nuclear_data_xs: Path,
        *,
        docker_image: str = "openmc/openmc:latest",
        n_axial: int = 30,
        batches: int = 200,
        inactive: int = 50,
        particles: int = 50_000,
        t_fuel_init: float = 600.0,
        t_cool_init: float = 540.0,
        rho_cool_init_g_cm3: float = TABLE8_RHO_COOL * 1.0e-3,
        score: str = "heating-local",
        threads: int | None = None,
        keep_statepoints: bool = False,
    ) -> None:
        self.openmc_dir = openmc_dir.resolve()
        self.xs_path = nuclear_data_xs.resolve()
        self.docker_image = docker_image
        self.n_axial = int(n_axial)
        self.batches = int(batches)
        self.inactive = int(inactive)
        self.particles = int(particles)
        self.t_fuel_init = float(t_fuel_init)
        self.t_cool_init = float(t_cool_init)
        self.rho_cool_init_g_cm3 = float(rho_cool_init_g_cm3)
        self.score = score
        self.threads = threads
        self.keep_statepoints = keep_statepoints
        self._mat_map: dict[str, Any] = {}

    def _docker_exec(self, inner_cmd: list[str]) -> None:
        xs_dir = self.xs_path.parent.resolve()
        cmd = [
            "docker",
            "run",
            "--rm",
            "-v",
            f"{self.openmc_dir}:/work",
            "-v",
            f"{xs_dir}:/nuclear_data:ro",
            "-e",
            f"OPENMC_CROSS_SECTIONS=/nuclear_data/{self.xs_path.name}",
            "-w",
            "/work",
            self.docker_image,
            *inner_cmd,
        ]
        proc = subprocess.run(cmd, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Comando Docker OpenMC falhou (código {proc.returncode}): {' '.join(inner_cmd)}")

    def initialize(self) -> None:
        write_openmc_helper_scripts(
            self.openmc_dir,
            n_axial=self.n_axial,
            batches=self.batches,
            inactive=self.inactive,
            particles=self.particles,
            t_fuel_init=self.t_fuel_init,
            t_cool_init=self.t_cool_init,
            rho_cool_init_g_cm3=self.rho_cool_init_g_cm3,
            score=self.score,
        )
        self._docker_exec(["python3", "build_model_coupled.py"])
        self._mat_map = json.loads((self.openmc_dir / "material_map.json").read_text(encoding="utf-8"))

    def update_materials(
        self,
        t_fuel_eff_k: NDArray[np.float64],
        t_cool_k: NDArray[np.float64],
        rho_cool_kg_m3: NDArray[np.float64],
        *,
        t_cool_inlet_k: float,
        rho_cool_inlet_kg_m3: float,
        t_cool_outlet_k: float,
        rho_cool_outlet_kg_m3: float,
    ) -> None:
        update_test_case_2a_materials_xml(
            self.openmc_dir / "materials.xml",
            self._mat_map,
            t_fuel_eff_k=t_fuel_eff_k,
            t_cool_k=t_cool_k,
            rho_cool_kg_m3=rho_cool_kg_m3,
            t_cool_inlet_k=t_cool_inlet_k,
            rho_cool_inlet_kg_m3=rho_cool_inlet_kg_m3,
            t_cool_outlet_k=t_cool_outlet_k,
            rho_cool_outlet_kg_m3=rho_cool_outlet_kg_m3,
        )

    def run_transport(self, iteration: int) -> TransportStepResult:
        _cleanup_old_statepoints(self.openmc_dir, iteration, keep=self.keep_statepoints)
        omc_cmd = ["openmc"]
        if self.threads is not None and self.threads > 0:
            omc_cmd.extend(["-s", str(int(self.threads))])
        self._docker_exec(omc_cmd)
        self._docker_exec(["python3", "extract_statepoint.py"])
        return _load_extracted_result(self.openmc_dir)

    def finalize(self) -> None:
        return None


class NativeOpenMCTestCase2ADriver:
    """Executa OpenMC instalado localmente no ambiente Python/PATH."""

    def __init__(
        self,
        openmc_dir: Path,
        nuclear_data_xs: Path,
        *,
        executable: str = "openmc",
        n_axial: int = 30,
        batches: int = 200,
        inactive: int = 50,
        particles: int = 50_000,
        t_fuel_init: float = 600.0,
        t_cool_init: float = 540.0,
        rho_cool_init_g_cm3: float = TABLE8_RHO_COOL * 1.0e-3,
        score: str = "heating-local",
        threads: int | None = None,
        keep_statepoints: bool = False,
    ) -> None:
        self.openmc_dir = openmc_dir.resolve()
        self.xs_path = nuclear_data_xs.resolve()
        self.executable = executable
        self.n_axial = int(n_axial)
        self.batches = int(batches)
        self.inactive = int(inactive)
        self.particles = int(particles)
        self.t_fuel_init = float(t_fuel_init)
        self.t_cool_init = float(t_cool_init)
        self.rho_cool_init_g_cm3 = float(rho_cool_init_g_cm3)
        self.score = score
        self.threads = threads
        self.keep_statepoints = keep_statepoints
        self._mat_map: dict[str, Any] = {}

    def _run_local(self, cmd: list[str]) -> None:
        env = dict(os.environ)
        env["OPENMC_CROSS_SECTIONS"] = str(self.xs_path)
        proc = subprocess.run(cmd, cwd=self.openmc_dir, env=env, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Comando OpenMC nativo falhou (código {proc.returncode}): {' '.join(cmd)}")

    def initialize(self) -> None:
        write_openmc_helper_scripts(
            self.openmc_dir,
            n_axial=self.n_axial,
            batches=self.batches,
            inactive=self.inactive,
            particles=self.particles,
            t_fuel_init=self.t_fuel_init,
            t_cool_init=self.t_cool_init,
            rho_cool_init_g_cm3=self.rho_cool_init_g_cm3,
            score=self.score,
        )
        self._run_local([sys.executable, "build_model_coupled.py"])
        self._mat_map = json.loads((self.openmc_dir / "material_map.json").read_text(encoding="utf-8"))

    def update_materials(
        self,
        t_fuel_eff_k: NDArray[np.float64],
        t_cool_k: NDArray[np.float64],
        rho_cool_kg_m3: NDArray[np.float64],
        *,
        t_cool_inlet_k: float,
        rho_cool_inlet_kg_m3: float,
        t_cool_outlet_k: float,
        rho_cool_outlet_kg_m3: float,
    ) -> None:
        update_test_case_2a_materials_xml(
            self.openmc_dir / "materials.xml",
            self._mat_map,
            t_fuel_eff_k=t_fuel_eff_k,
            t_cool_k=t_cool_k,
            rho_cool_kg_m3=rho_cool_kg_m3,
            t_cool_inlet_k=t_cool_inlet_k,
            rho_cool_inlet_kg_m3=rho_cool_inlet_kg_m3,
            t_cool_outlet_k=t_cool_outlet_k,
            rho_cool_outlet_kg_m3=rho_cool_outlet_kg_m3,
        )

    def run_transport(self, iteration: int) -> TransportStepResult:
        _cleanup_old_statepoints(self.openmc_dir, iteration, keep=self.keep_statepoints)
        omc_cmd = [self.executable]
        if self.threads is not None and self.threads > 0:
            omc_cmd.extend(["-s", str(int(self.threads))])
        self._run_local(omc_cmd)
        self._run_local([sys.executable, "extract_statepoint.py"])
        return _load_extracted_result(self.openmc_dir)

    def finalize(self) -> None:
        return None


class SurrogateTestCase2ADriver:
    """Driver substituto físico 3D em xadrez 4%/2% (testes e pré-verificação sem OpenMC)."""

    def __init__(
        self,
        n_axial: int,
        *,
        n_pins: int = 5,
        total_power_w: float = 1.25e6,
        t_fuel_init: float = 600.0,
        t_cool_init: float = 540.0,
        rho_cool_init_kg_m3: float = TABLE8_RHO_COOL,
        mc_noise_rel: float = 0.0,
        k_eff_noise_pcm: float = 0.0,
        seed: int = 42,
    ) -> None:
        self.n_axial = int(n_axial)
        self.n_pins = int(n_pins)
        self.total_power_w = float(total_power_w)
        self.mc_noise_rel = max(float(mc_noise_rel), 0.0)
        self.k_eff_noise_pcm = max(float(k_eff_noise_pcm), 0.0)
        self._rng = np.random.default_rng(int(seed))
        self.z_edges_m = np.linspace(0.20, 3.20, self.n_axial + 1, dtype=np.float64)
        self._dz = np.diff(self.z_edges_m)
        z_mid = 0.5 * (self.z_edges_m[:-1] + self.z_edges_m[1:])
        self._u_z = (z_mid - 0.20) / 3.0
        # Mascara xadrez consistente com RectLattice: (r + c) % 2 == 0 -> 4% U-235
        radial = np.empty((self.n_pins, self.n_pins), dtype=np.float64)
        for ry in range(self.n_pins):
            for rx in range(self.n_pins):
                r, c = pysc_pin_to_openmc_lattice_rc(ry, rx, self.n_pins)
                radial[ry, rx] = 1.23 if ((r + c) % 2 == 0) else 0.75
        self._radial = radial
        self._t_fuel = np.full((self.n_axial, self.n_pins, self.n_pins), float(t_fuel_init))
        self._t_cool = np.full((self.n_axial, self.n_pins, self.n_pins), float(t_cool_init))
        self._rho_cool = np.full((self.n_axial, self.n_pins, self.n_pins), float(rho_cool_init_kg_m3))
        self._t_refl_bot = float(t_cool_init)
        self._rho_refl_bot = float(rho_cool_init_kg_m3)
        self._t_refl_top = float(t_cool_init)
        self._rho_refl_top = float(rho_cool_init_kg_m3)

    def initialize(self) -> None:
        return None

    def update_materials(
        self,
        t_fuel_eff_k: NDArray[np.float64],
        t_cool_k: NDArray[np.float64],
        rho_cool_kg_m3: NDArray[np.float64],
        *,
        t_cool_inlet_k: float,
        rho_cool_inlet_kg_m3: float,
        t_cool_outlet_k: float,
        rho_cool_outlet_kg_m3: float,
    ) -> None:
        self._t_fuel = np.asarray(t_fuel_eff_k, dtype=np.float64).copy()
        self._t_cool = np.asarray(t_cool_k, dtype=np.float64).copy()
        self._rho_cool = np.asarray(rho_cool_kg_m3, dtype=np.float64).copy()
        self._t_refl_bot = float(t_cool_inlet_k)
        self._rho_refl_bot = float(rho_cool_inlet_kg_m3)
        self._t_refl_top = float(t_cool_outlet_k)
        self._rho_refl_top = float(rho_cool_outlet_kg_m3)

    def run_transport(self, iteration: int) -> TransportStepResult:
        del iteration
        # Perfil cossenoidal + "warping" nos extremos pelos refletores de agua (Fig. 31)
        base_ax = np.sin(math.pi * self._u_z) + 0.32
        refl_warp = (
            0.09 * (self._rho_refl_bot / 760.0) * np.exp(-self._u_z / 0.04)
            + 0.09 * (self._rho_refl_top / 760.0) * np.exp(-(1.0 - self._u_z) / 0.04)
        )
        rho_ax = np.mean(self._rho_cool, axis=(1, 2))
        rho_mean = max(float(np.mean(rho_ax)), 1.0)
        # Inclinacao axial por densidade de moderador (pico deslocado para < 1.7 m)
        density_tilt = np.power(np.clip(rho_ax / rho_mean, 0.5, 1.8), 1.4) * (1.0 + 0.06 * (0.5 - self._u_z))
        tf_mod = np.power(np.clip(np.mean(self._t_fuel) / np.maximum(self._t_fuel, 300.0), 0.7, 1.3), 0.08)

        p_3d = ((base_ax + refl_warp) * density_tilt * self._dz)[:, None, None] * self._radial[None, :, :] * tf_mod
        p_3d = np.maximum(p_3d, 1.0e-15)
        p_w = p_3d * (self.total_power_w / float(np.sum(p_3d)))

        # Feedback de reatividade calibrado em torno de k_eff ~ 1.172 (Seção 6)
        d_tf = float(np.mean(self._t_fuel)) - 600.0
        d_rho = float(np.mean(self._rho_cool)) - TABLE8_RHO_COOL
        k_eff = 1.17260 + (-2.5 * d_tf + 14.0 * d_rho) * 1.0e-5
        k_std = self.k_eff_noise_pcm * 1.0e-5
        if k_std > 0.0:
            k_eff += float(self._rng.normal(0.0, k_std))

        src_rate = 1.0e17
        raw_ev = p_w / (EV_TO_JOULE * src_rate)
        if self.mc_noise_rel > 0.0:
            std_ev = raw_ev * self.mc_noise_rel
            raw_ev = np.maximum(raw_ev + self._rng.normal(0.0, std_ev), 1.0e-30)
        else:
            std_ev = np.zeros_like(raw_ev)

        return TransportStepResult(
            pin_power_raw=np.ascontiguousarray(raw_ev, dtype=np.float64),
            pin_power_std=np.ascontiguousarray(std_ev, dtype=np.float64),
            z_edges_m=self.z_edges_m.copy(),
            k_eff=float(k_eff),
            k_eff_std=float(k_std),
            score_used="surrogate",
            source_rate_nps=src_rate,
            unit="eV/src",
        )

    def finalize(self) -> None:
        return None


# =============================================================================
# 3. ORQUESTRAÇÃO PRINCIPAL (SEQUÊNCIA SERIAL DE 6 ETAPAS)
# =============================================================================
def _auto_detect_backend(nuclear_data: str | None, docker_image: str, openmc_exe: str) -> str:
    has_native = (
        importlib.util.find_spec("openmc") is not None
        and shutil.which(openmc_exe) is not None
    )
    if has_native:
        return "native"
    has_docker = shutil.which("docker") is not None
    if has_docker:
        try:
            resolve_nuclear_data_path(nuclear_data)
            proc = subprocess.run(
                ["docker", "image", "inspect", docker_image],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            if proc.returncode == 0:
                return "docker"
        except FileNotFoundError:
            pass
    return "surrogate"


def _build_fluid_for_tc2a(
    fluid_mode: str,
    run_dir: Path,
    p_out: float,
    t_inlet: float,
) -> tuple[FluidTable2D, str]:
    mode = fluid_mode.strip().lower()
    if mode == "constant":
        tbl = build_constant_property_fluid_table(
            rho=TABLE8_RHO_COOL,
            cp=TABLE8_CP_COOL,
            k=TABLE8_K_COOL,
            mu=TABLE8_MU_COOL,
            t_ref=t_inlet,
            h_ref=1.1671e6,
            p_min=12.0e6,
            p_max=17.5e6,
            h_min=0.90e6,
            h_max=2.70e6,
        )
        return tbl, "constant_table8"
    if mode == "iapws":
        cache = run_dir / "fluid_iapws_tc2a.npz"
        tbl = build_or_load_iapws_table(
            cache,
            p_min=12.0e6,
            p_max=17.5e6,
            n_p=30,
            h_min=1.05e6,
            h_max=2.70e6,
            n_h=166,
        )
        # Sanity check de inversao
        _ = enthalpy_from_pt(tbl, p_out, t_inlet)
        return tbl, "iapws_npz"
    raise ValueError(f"fluid_mode inválido: '{fluid_mode}'. Use 'iapws' ou 'constant'.")


def run_coupled_test_case_2a(
    *,
    input_yaml: str | Path | None = None,
    run_dir: str | Path = "./test_case_2a_coupled_run",
    openmc_backend: str = "auto",
    nuclear_data: str | None = None,
    docker_image: str = "openmc/openmc:latest",
    openmc_exe: str = "openmc",
    threads: int | None = None,
    batches: int = 200,
    inactive: int = 50,
    particles: int = 50_000,
    max_iterations: int = 15,
    omega: float = 0.5,
    relax_scheme: str = "picard",
    doppler_formula: str = "arnold_dannels",
    fluid_mode: str = "iapws",
    total_power_w: float | None = None,
    mass_flux: float | None = None,
    inlet_velocity: float | None = None,
    t_fuel_init: float = 600.0,
    t_cool_init: float = 540.0,
    rho_cool_init_g_cm3: float = TABLE8_RHO_COOL * 1.0e-3,
    score: str = "heating-local",
    mc_noise_rel: float = 0.0,
    export_vtk: bool = True,
    keep_statepoints: bool = False,
    tol_keff_pcm: float = 5.0,
    tol_rms_s: float = 1.0e-3,
    tol_rms_t_fuel_k: float = 0.5,
    tol_rms_t_cool_k: float = 0.1,
    tol_rms_rho_kg_m3: float = 0.5,
    verbose: bool = True,
) -> dict[str, Any]:
    """Executa o benchmark Test Case 2A acoplado OpenMC <-> PySubchannel."""
    t0 = time.perf_counter()
    yaml_path = (
        Path(input_yaml).resolve()
        if input_yaml is not None
        else (Path(__file__).resolve().parent / "test_case_2a_5x5_openmc.yaml")
    )
    out_dir = Path(run_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    openmc_dir = out_dir / "openmc"

    sim = SimulationInput.from_file(yaml_path)
    p_out = float(sim.operating.pressure_out)
    t_inlet = float(sim.operating.t_inlet)
    fluid, actual_fluid = _build_fluid_for_tc2a(fluid_mode, out_dir, p_out, t_inlet)
    built = build_simulation(sim, fluid_table=fluid, fluid_source_label=actual_fluid)
    session = built.session
    n_z = int(session.geom.n_z)
    n_pins = int(session.n_rods_side or 5)

    p_target_w = float(total_power_w) if total_power_w is not None else float(sim.operating.total_power or 1.25e6)
    if mass_flux is not None and inlet_velocity is not None:
        raise ValueError("Informe apenas --mass-flux OU --inlet-velocity, não ambos.")
    if inlet_velocity is not None:
        rho_in = TABLE8_RHO_COOL if fluid_mode == "constant" else float(rho_cool_init_g_cm3 * 1.0e3)
        g_eff = float(inlet_velocity) * rho_in
        m_in = g_eff * session.geom.area
        h_in = enthalpy_from_pt(fluid, p_out, t_inlet)
        session.set_inlet_bc(m_in, np.full(session.geom.n_ch, h_in, dtype=np.float64), p_out)
    elif mass_flux is not None:
        m_in = float(mass_flux) * session.geom.area
        h_in = enthalpy_from_pt(fluid, p_out, t_inlet)
        session.set_inlet_bc(m_in, np.full(session.geom.n_ch, h_in, dtype=np.float64), p_out)

    backend_eff = (
        _auto_detect_backend(nuclear_data, docker_image, openmc_exe)
        if openmc_backend == "auto"
        else openmc_backend.strip().lower()
    )
    driver: TestCase2ATransportDriver
    if backend_eff == "docker":
        xs_path = resolve_nuclear_data_path(nuclear_data)
        driver = DockerOpenMCTestCase2ADriver(
            openmc_dir,
            xs_path,
            docker_image=docker_image,
            n_axial=n_z,
            batches=batches,
            inactive=inactive,
            particles=particles,
            t_fuel_init=t_fuel_init,
            t_cool_init=t_cool_init,
            rho_cool_init_g_cm3=rho_cool_init_g_cm3,
            score=score,
            threads=threads,
            keep_statepoints=keep_statepoints,
        )
    elif backend_eff == "native":
        xs_path = resolve_nuclear_data_path(nuclear_data)
        driver = NativeOpenMCTestCase2ADriver(
            openmc_dir,
            xs_path,
            executable=openmc_exe,
            n_axial=n_z,
            batches=batches,
            inactive=inactive,
            particles=particles,
            t_fuel_init=t_fuel_init,
            t_cool_init=t_cool_init,
            rho_cool_init_g_cm3=rho_cool_init_g_cm3,
            score=score,
            threads=threads,
            keep_statepoints=keep_statepoints,
        )
    elif backend_eff == "surrogate":
        driver = SurrogateTestCase2ADriver(
            n_z,
            n_pins=n_pins,
            total_power_w=p_target_w,
            t_fuel_init=t_fuel_init,
            t_cool_init=t_cool_init,
            rho_cool_init_kg_m3=rho_cool_init_g_cm3 * 1.0e3,
            mc_noise_rel=mc_noise_rel,
            k_eff_noise_pcm=mc_noise_rel * 1000.0,
        )
    else:
        raise ValueError(f"openmc_backend inválido: '{openmc_backend}'.")

    rel_cfg = RelaxationConfig(scheme=relax_scheme, omega=omega, omega_min=0.05, omega_max=1.0)
    r_power = FieldRelaxer(rel_cfg)
    r_tf = FieldRelaxer(rel_cfg)
    r_tc = FieldRelaxer(rel_cfg)
    r_rho = FieldRelaxer(rel_cfg)

    history: list[dict[str, Any]] = []
    p_prev_w: NDArray[np.float64] | None = None
    tf_prev: NDArray[np.float64] | None = None
    tc_prev: NDArray[np.float64] | None = None
    rho_prev: NDArray[np.float64] | None = None
    keff_prev: float | None = None
    t_top_prev: float | None = None
    rho_top_prev: float | None = None
    last_fb: PinCellFeedback | None = None
    last_power_w: NDArray[np.float64] | None = None
    last_power_std_w: NDArray[np.float64] | None = None
    last_keff = 0.0
    last_keff_std = 0.0
    last_th_metrics: dict[str, float] = {}
    last_conv: HierarchicalConvergenceReport | None = None
    consecutive_tier12 = 0
    converged = False

    if verbose:
        print("=" * 84)
        print("Test Case 2A — Acoplamento Serial OpenMC <-> PySubchannel (Feixe PWR 5x5)")
        print("=" * 84)
        print(f"  Backend OpenMC : {backend_eff} | Fluido: {actual_fluid} | Doppler: {doppler_formula}")
        print(f"  Potência total : {p_target_w * 1e-6:.4f} MW | Relaxação: {relax_scheme} (omega={omega:.2f})")
        print(f"  Malha TH       : {session.geom.n_ch} subcanais | {n_z} níveis axiais | T_in={t_inlet:.2f} K | P_out={p_out * 1e-6:.2f} MPa")
        print("-" * 84)
        print(f"{'Iter':>4} {'k_eff':>10} {'±pcm':>6} {'Δk(pcm)':>8} {'RMS(S)':>10} {'RMS(U)':>10} {'RMS(Tf)':>9} {'RMS(Tc)':>9} {'E_bal(%)':>10} {'Mass_err':>9}")

    driver.initialize()
    try:
        for it in range(1, max_iterations + 1):
            tr = driver.run_transport(it)
            raw = np.maximum(np.asarray(tr.pin_power_raw, dtype=np.float64), 0.0)
            raw_sum = float(np.sum(raw))
            if raw_sum <= 0.0:
                raise RuntimeError("Potência total do tally OpenMC é nula ou negativa.")
            scale = p_target_w / raw_sum
            p_raw_w = raw * scale
            p_raw_std_w = (np.maximum(tr.pin_power_std, 0.0) * scale) if tr.pin_power_std is not None else None

            if p_prev_w is None:
                p_eff_w = p_raw_w.copy()
                omega_used = 1.0
            else:
                p_eff_w, omega_used, _ = r_power.update(p_prev_w, p_raw_w)
                # Garante normalização integral exata após combinação convexa
                p_eff_w *= p_target_w / max(float(np.sum(p_eff_w)), 1.0e-30)

            _, map_err = map_pin_power_w_to_session(
                session,
                p_eff_w,
                z_edges_openmc_m=tr.z_edges_m,
                conservation_tol=1.0e-12,
            )
            last_th_metrics = dict(session.solve(dt=None))
            mass_err = float(last_th_metrics.get("mass_balance_error", 0.0))
            energy_err = float(last_th_metrics.get("energy_balance_error", 0.0))

            fb = extract_pin_cell_feedback(session, doppler_formula=doppler_formula)
            if tf_prev is None or tc_prev is None or rho_prev is None:
                tf_eff = fb.t_fuel_eff_k.copy()
                tc_eff = fb.t_cool_k.copy()
                rho_eff = fb.rho_cool_kg_m3.copy()
                t_top_eff = fb.t_cool_outlet_k
                rho_top_eff = fb.rho_cool_outlet_kg_m3
            else:
                tf_eff, _, _ = r_tf.update(tf_prev, fb.t_fuel_eff_k)
                tc_eff, _, _ = r_tc.update(tc_prev, fb.t_cool_k)
                rho_eff, _, _ = r_rho.update(rho_prev, fb.rho_cool_kg_m3)
                assert t_top_prev is not None and rho_top_prev is not None
                t_top_eff = (1.0 - omega_used) * t_top_prev + omega_used * fb.t_cool_outlet_k
                rho_top_eff = (1.0 - omega_used) * rho_top_prev + omega_used * fb.rho_cool_outlet_kg_m3

            if p_prev_w is not None and tf_prev is not None and tc_prev is not None and rho_prev is not None and keff_prev is not None:
                conv = evaluate_hierarchical_convergence(
                    p_curr_w=p_eff_w,
                    p_prev_w=p_prev_w,
                    p_std_w=p_raw_std_w,
                    t_fuel_curr=tf_eff,
                    t_fuel_prev=tf_prev,
                    t_cool_curr=tc_eff,
                    t_cool_prev=tc_prev,
                    rho_curr=rho_eff,
                    rho_prev=rho_prev,
                    k_eff_curr=tr.k_eff,
                    k_eff_prev=keff_prev,
                    k_eff_std=tr.k_eff_std,
                    tol_keff_pcm=tol_keff_pcm,
                    tol_rms_s=tol_rms_s,
                    tol_rms_t_fuel_k=tol_rms_t_fuel_k,
                    tol_rms_t_cool_k=tol_rms_t_cool_k,
                    tol_rms_rho_kg_m3=tol_rms_rho_kg_m3,
                    use_mc_noise_floor=True,
                )
            else:
                conv = HierarchicalConvergenceReport(
                    delta_keff_pcm=math.inf,
                    rms_s=math.inf,
                    rms_u=(
                        float(np.sqrt(np.mean((p_raw_std_w / max(float(np.mean(p_eff_w)), 1.0e-30)) ** 2)))
                        if p_raw_std_w is not None
                        else None
                    ),
                    rms_t_fuel_k=math.inf,
                    rms_t_cool_k=math.inf,
                    rms_rho_kg_m3=math.inf,
                    tier1_ok=False,
                    tier2_ok=False,
                    tier3_noise_floor_ok=False,
                    converged=False,
                )

            if conv.tier1_ok and conv.tier2_ok:
                consecutive_tier12 += 1
            else:
                consecutive_tier12 = 0

            row = {
                "iteration": it,
                "k_eff": float(tr.k_eff),
                "k_eff_std": float(tr.k_eff_std),
                "delta_keff_pcm": float(conv.delta_keff_pcm) if math.isfinite(conv.delta_keff_pcm) else None,
                "rms_s": float(conv.rms_s) if math.isfinite(conv.rms_s) else None,
                "rms_u": float(conv.rms_u) if (conv.rms_u is not None and math.isfinite(conv.rms_u)) else None,
                "rms_t_fuel_k": float(conv.rms_t_fuel_k) if math.isfinite(conv.rms_t_fuel_k) else None,
                "rms_t_cool_k": float(conv.rms_t_cool_k) if math.isfinite(conv.rms_t_cool_k) else None,
                "rms_rho_kg_m3": float(conv.rms_rho_kg_m3) if math.isfinite(conv.rms_rho_kg_m3) else None,
                "omega": float(omega_used),
                "map_conservation_err": float(map_err),
                "mass_balance_error": mass_err,
                "energy_balance_error": energy_err,
                "tier1_ok": conv.tier1_ok,
                "tier2_ok": conv.tier2_ok,
                "tier3_noise_floor_ok": conv.tier3_noise_floor_ok,
                "converged": conv.converged,
                "score_used": tr.score_used,
            }
            history.append(row)

            if verbose:
                dk_s = f"{conv.delta_keff_pcm:8.2f}" if math.isfinite(conv.delta_keff_pcm) else "     ---"
                rs_s = f"{conv.rms_s:10.3e}" if math.isfinite(conv.rms_s) else "       ---"
                ru_s = f"{conv.rms_u:10.3e}" if (conv.rms_u is not None and math.isfinite(conv.rms_u)) else "       ---"
                tf_s = f"{conv.rms_t_fuel_k:9.3f}" if math.isfinite(conv.rms_t_fuel_k) else "      ---"
                tc_s = f"{conv.rms_t_cool_k:9.3f}" if math.isfinite(conv.rms_t_cool_k) else "      ---"
                print(
                    f"{it:4d} {tr.k_eff:10.5f} {tr.k_eff_std * 1e5:6.1f} {dk_s} {rs_s} {ru_s} "
                    f"{tf_s} {tc_s} {energy_err * 100.0:10.6f} {mass_err:9.2e}"
                )

            last_fb = fb
            last_power_w = p_eff_w.copy()
            last_power_std_w = p_raw_std_w.copy() if p_raw_std_w is not None else None
            last_keff = float(tr.k_eff)
            last_keff_std = float(tr.k_eff_std)
            last_conv = conv

            p_prev_w = p_eff_w.copy()
            tf_prev = tf_eff.copy()
            tc_prev = tc_eff.copy()
            rho_prev = rho_eff.copy()
            keff_prev = tr.k_eff
            t_top_prev = t_top_eff
            rho_top_prev = rho_top_eff

            if conv.converged or consecutive_tier12 >= 2:
                converged = True
                break

            if it < max_iterations:
                driver.update_materials(
                    tf_eff,
                    tc_eff,
                    rho_eff,
                    t_cool_inlet_k=fb.t_cool_inlet_k,
                    rho_cool_inlet_kg_m3=fb.rho_cool_inlet_kg_m3,
                    t_cool_outlet_k=t_top_eff,
                    rho_cool_outlet_kg_m3=rho_top_eff,
                )
    finally:
        driver.finalize()

    assert last_fb is not None and last_power_w is not None and last_conv is not None

    # Diagnósticos de validação (Seção 6 do benchmark)
    mask_4pct = np.zeros((n_pins, n_pins), dtype=bool)
    for ry in range(n_pins):
        for rx in range(n_pins):
            r, c = pysc_pin_to_openmc_lattice_rc(ry, rx, n_pins)
            mask_4pct[ry, rx] = (r + c) % 2 == 0
    mask_2pct = ~mask_4pct

    z_mid_m = 0.5 * (session.geom.z_nodes[:-1] + session.geom.z_nodes[1:]) + 0.20
    p_ax_4pct = np.mean(last_power_w[:, mask_4pct], axis=1)
    p_ax_2pct = np.mean(last_power_w[:, mask_2pct], axis=1)
    ratio_4_to_2 = float(np.sum(p_ax_4pct) / max(float(np.sum(p_ax_2pct)), 1.0e-30))
    z_peak_4pct_m = float(z_mid_m[int(np.argmax(p_ax_4pct))])

    sys_r = session.get_system_response()
    t_out_ch = session.state.temperature[-1, :]
    t_out_min_k = float(np.min(t_out_ch))
    t_out_max_k = float(np.max(t_out_ch))
    tf_4_avg = float(np.mean(last_fb.t_fuel_eff_k[:, mask_4pct]))
    tf_2_avg = float(np.mean(last_fb.t_fuel_eff_k[:, mask_2pct]))
    tf_cl_max = float(np.max(session.fuel_state.t_fuel_centerline)) if session.fuel_state is not None else float(np.max(last_fb.t_fuel_eff_k))

    # Persistência de artefatos (raiz out_dir para retrocompatibilidade + pacote autossuficiente test_case_2a_RES/)
    res_dir = out_dir / "test_case_2a_RES"
    res_dir.mkdir(parents=True, exist_ok=True)
    yaml_text = yaml_path.read_text(encoding="utf-8")

    hist_csv = out_dir / "coupling_history.csv"
    res_hist_csv = res_dir / "coupling_history.csv"
    if history:
        fieldnames = list(history[0].keys())
        for h_target in (hist_csv, res_hist_csv):
            with h_target.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(history)

    fields_npz = out_dir / "coupled_fields_3d.npz"
    res_fields_npz = res_dir / "coupled_fields_3d.npz"
    npz_payload: dict[str, np.ndarray] = {
        "z_nodes_active_m": session.geom.z_nodes,
        "z_centers_global_m": z_mid_m,
        "pin_power_w": last_power_w,
        "t_fuel_eff_k": last_fb.t_fuel_eff_k,
        "t_cool_pin_k": last_fb.t_cool_k,
        "rho_cool_pin_kg_m3": last_fb.rho_cool_kg_m3,
        "t_cool_ch_k": session.state.temperature,
        "rho_cool_ch_kg_m3": session.state.density,
        "mass_flow_ch_kg_s": session.state.mass_flow,
        "pressure_ch_pa": session.state.pressure,
        "mask_4pct": mask_4pct.astype(np.int8),
    }
    if last_power_std_w is not None:
        npz_payload["pin_power_std_w"] = last_power_std_w
    np.savez_compressed(fields_npz, **npz_payload)
    shutil.copy2(fields_npz, res_fields_npz)

    # Dados extras de pino para enriquecer o arquivo ParaView das varetas
    r_fuel_m = float(built.fuel_spec.r_fuel) if built.fuel_spec is not None else 0.0041
    vol_pin_z = math.pi * r_fuel_m * r_fuel_m * session.geom.dz[:, None]
    n_pins_tot = n_pins * n_pins
    enrich_2d = np.where(mask_4pct, 4.0, 2.0).astype(np.float64)
    pin_power_2d = np.ascontiguousarray(last_power_w.reshape(n_z, n_pins_tot), dtype=np.float64)
    power_density_2d = pin_power_2d / vol_pin_z
    extra_rod_vtk = {
        "pin_power_W": pin_power_2d,
        "power_density_W_m3": power_density_2d,
        "t_fuel_eff_K": np.ascontiguousarray(last_fb.t_fuel_eff_k.reshape(n_z, n_pins_tot), dtype=np.float64),
        "t_cool_pin_K": np.ascontiguousarray(last_fb.t_cool_k.reshape(n_z, n_pins_tot), dtype=np.float64),
        "rho_cool_pin_kg_m3": np.ascontiguousarray(last_fb.rho_cool_kg_m3.reshape(n_z, n_pins_tot), dtype=np.float64),
        "enrichment_wt_pct": np.broadcast_to(enrich_2d.reshape(1, n_pins_tot), (n_z, n_pins_tot)).copy(),
    }

    wall_dist_eff = (
        built.assembly.wall_distance
        if (built.assembly is not None and built.assembly.wall_distance is not None)
        else (0.5 * built.assembly.pitch if built.assembly is not None else 6.25e-3)
    )
    pitch_eff = built.assembly.pitch if built.assembly is not None else 12.5e-3
    std_exported = export_standard_outputs(
        res_dir,
        prefix="test_case_2a",
        geom=session.geom,
        state=session.state,
        fuel_spec=built.fuel_spec,
        fuel_state=session.fuel_state,
        n_rods_vtk=n_pins,
        pitch_vtk=pitch_eff,
        wall_distance_vtk=wall_dist_eff,
        guide_tube_mask=session.guide_tube_mask,
        guide_tube_diameter_vtk=built.guide_tube_diameter_vtk,
        write_vtk=bool(export_vtk),
        vtk_binary=True,
        vtk_fuel_rods=True,
        write_outlet_csv=True,
        write_axial_csv=True,
        extra_rod_vtk_data=extra_rod_vtk,
    )

    # Tabelas CSV prontas para pós-processamento (Excel / pandas / matplotlib / gnuplot)
    z_active_mid = 0.5 * (session.geom.z_nodes[:-1] + session.geom.z_nodes[1:])
    vol_pin_cm3 = vol_pin_z[:, 0] * 1.0e6
    ax_prof_csv = res_dir / "test_case_2a_axial_profiles.csv"
    with ax_prof_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "iz",
                "z_active_m",
                "z_global_m",
                "power_4pct_avg_W",
                "power_2pct_avg_W",
                "q_vol_4pct_W_cm3",
                "q_vol_2pct_W_cm3",
                "t_fuel_eff_4pct_K",
                "t_fuel_eff_2pct_K",
                "t_fuel_cl_max_K",
                "t_cool_avg_K",
                "t_cool_min_K",
                "t_cool_max_K",
                "rho_cool_avg_kg_m3",
            ]
        )
        t_ch_mid = 0.5 * (session.state.temperature[:-1, :] + session.state.temperature[1:, :])
        rho_ch_mid = 0.5 * (session.state.density[:-1, :] + session.state.density[1:, :])
        for iz in range(n_z):
            tf_cl_iz = (
                float(np.max(session.fuel_state.t_fuel_centerline[iz, :]))
                if session.fuel_state is not None
                else float(np.max(last_fb.t_fuel_eff_k[iz, :]))
            )
            w.writerow(
                [
                    iz,
                    f"{z_active_mid[iz]:.6f}",
                    f"{z_mid_m[iz]:.6f}",
                    f"{p_ax_4pct[iz]:.4f}",
                    f"{p_ax_2pct[iz]:.4f}",
                    f"{p_ax_4pct[iz] / vol_pin_cm3[iz]:.4f}",
                    f"{p_ax_2pct[iz] / vol_pin_cm3[iz]:.4f}",
                    f"{float(np.mean(last_fb.t_fuel_eff_k[iz, mask_4pct])):.3f}",
                    f"{float(np.mean(last_fb.t_fuel_eff_k[iz, mask_2pct])):.3f}",
                    f"{tf_cl_iz:.3f}",
                    f"{float(np.mean(t_ch_mid[iz, :])):.3f}",
                    f"{float(np.min(t_ch_mid[iz, :])):.3f}",
                    f"{float(np.max(t_ch_mid[iz, :])):.3f}",
                    f"{float(np.mean(rho_ch_mid[iz, :])):.3f}",
                ]
            )

    pins_3d_csv = res_dir / "test_case_2a_pins_3d.csv"
    with pins_3d_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "iz",
                "z_active_m",
                "z_global_m",
                "ry",
                "rx",
                "openmc_r",
                "openmc_c",
                "enrichment_wt_pct",
                "pin_power_W",
                "pin_power_std_W",
                "linear_power_W_m",
                "power_density_W_cm3",
                "t_fuel_centerline_K",
                "t_fuel_surface_K",
                "t_fuel_eff_K",
                "t_clad_outer_K",
                "t_cool_pin_K",
                "rho_cool_pin_kg_m3",
            ]
        )
        for iz in range(n_z):
            dz_iz = float(session.geom.dz[iz])
            vol_cm3 = float(vol_pin_cm3[iz])
            for ry in range(n_pins):
                for rx in range(n_pins):
                    r_id = ry * n_pins + rx
                    omc_r, omc_c = pysc_pin_to_openmc_lattice_rc(ry, rx, n_pins)
                    p_w = float(last_power_w[iz, ry, rx])
                    p_std = float(last_power_std_w[iz, ry, rx]) if last_power_std_w is not None else 0.0
                    t_cl = float(session.fuel_state.t_fuel_centerline[iz, r_id]) if session.fuel_state is not None else float("nan")
                    t_fs = float(session.fuel_state.t_fuel_surface[iz, r_id]) if session.fuel_state is not None else float("nan")
                    t_co = float(session.fuel_state.t_clad_outer[iz, r_id]) if session.fuel_state is not None else float("nan")
                    w.writerow(
                        [
                            iz,
                            f"{z_active_mid[iz]:.6f}",
                            f"{z_mid_m[iz]:.6f}",
                            ry,
                            rx,
                            omc_r,
                            omc_c,
                            f"{4.0 if mask_4pct[ry, rx] else 2.0:.1f}",
                            f"{p_w:.4f}",
                            f"{p_std:.4f}",
                            f"{p_w / dz_iz:.4f}",
                            f"{p_w / vol_cm3:.4f}",
                            "" if not math.isfinite(t_cl) else f"{t_cl:.3f}",
                            "" if not math.isfinite(t_fs) else f"{t_fs:.3f}",
                            f"{float(last_fb.t_fuel_eff_k[iz, ry, rx]):.3f}",
                            "" if not math.isfinite(t_co) else f"{t_co:.3f}",
                            f"{float(last_fb.t_cool_k[iz, ry, rx]):.3f}",
                            f"{float(last_fb.rho_cool_kg_m3[iz, ry, rx]):.3f}",
                        ]
                    )

    subch_3d_csv = res_dir / "test_case_2a_subchannels_3d.csv"
    n_side = n_pins + 1
    with subch_3d_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "iz",
                "z_active_m",
                "ch",
                "ry",
                "rx",
                "temperature_K",
                "density_kg_m3",
                "pressure_Pa",
                "enthalpy_J_kg",
                "mass_flux_kg_m2s",
                "axial_velocity_m_s",
                "linear_power_W_m",
            ]
        )
        for iz in range(n_z):
            for ry in range(n_side):
                for rx in range(n_side):
                    ch = ry * n_side + rx
                    m_mid = 0.5 * (float(session.state.mass_flow[iz, ch]) + float(session.state.mass_flow[iz + 1, ch]))
                    w.writerow(
                        [
                            iz,
                            f"{z_active_mid[iz]:.6f}",
                            ch,
                            ry,
                            rx,
                            f"{0.5 * (float(session.state.temperature[iz, ch]) + float(session.state.temperature[iz + 1, ch])):.4f}",
                            f"{0.5 * (float(session.state.density[iz, ch]) + float(session.state.density[iz + 1, ch])):.4f}",
                            f"{0.5 * (float(session.state.pressure[iz, ch]) + float(session.state.pressure[iz + 1, ch])):.2f}",
                            f"{0.5 * (float(session.state.enthalpy[iz, ch]) + float(session.state.enthalpy[iz + 1, ch])):.2f}",
                            f"{m_mid / float(session.geom.area[ch]):.4f}",
                            f"{0.5 * (float(session.state.axial_velocity[iz, ch]) + float(session.state.axial_velocity[iz + 1, ch])):.5f}",
                            f"{float(session.state.linear_power[iz, ch]):.4f}",
                        ]
                    )

    artifacts_map: dict[str, str] = {
        "history_csv": str(hist_csv),
        "fields_npz": str(fields_npz),
        "result_bundle": str(res_dir),
        "axial_profiles_csv": str(ax_prof_csv),
        "pins_3d_csv": str(pins_3d_csv),
        "subchannels_3d_csv": str(subch_3d_csv),
    }
    for k, vp in std_exported.items():
        artifacts_map[k] = str(vp)
    if "vtk_multiblock" in std_exported:
        artifacts_map["vtk_paraview"] = str(std_exported["vtk_multiblock"])

    wall_time_s = float(time.perf_counter() - t0)
    th_summary_json = res_dir / "test_case_2a_summary.json"
    perf_report = evaluate_performance(
        session.geom,
        session.state,
        session.fuel_state,
        last_th_metrics,
        limits=built.limits,
        wall_time_s=wall_time_s,
    )
    th_summary_doc = {
        "case": {"name": sim.case.name, "mode": sim.mode},
        "performance": perf_report.to_flat_dict(),
        "mass_balance_error": float(last_th_metrics.get("mass_balance_error", 0.0)),
        "energy_balance_error": float(last_th_metrics.get("energy_balance_error", 0.0)),
        "exported_files": dict(artifacts_map),
    }
    th_summary_json.write_text(
        json.dumps(th_summary_doc, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    artifacts_map["th_summary_json"] = str(th_summary_json)

    summary = {
        "benchmark": "Test Case 2A (5x5 PWR Pin Bundle, Xie et al. 2023 / Jareteg et al. 2014)",
        "openmc_backend": backend_eff,
        "fluid_source": actual_fluid,
        "doppler_formula": doppler_formula,
        "relaxation": {"scheme": relax_scheme, "omega": float(omega)},
        "converged": bool(converged),
        "iterations": len(history),
        "wall_time_s": wall_time_s,
        "k_eff": last_keff,
        "k_eff_std": last_keff_std,
        "delta_keff_vs_jareteg_pcm": (last_keff - KEFF_REF_JARETEG) * 1.0e5,
        "delta_keff_vs_xie_pcm": (last_keff - KEFF_REF_XIE) * 1.0e5,
        "total_power_w": p_target_w,
        "mass_flow_total_kg_s": float(sys_r["mass_flow_total"]),
        "t_inlet_k": t_inlet,
        "t_outlet_mixed_k": float(sys_r["t_out_mixed"]),
        "t_outlet_min_k": t_out_min_k,
        "t_outlet_max_k": t_out_max_k,
        "t_fuel_eff_4pct_avg_k": tf_4_avg,
        "t_fuel_eff_2pct_avg_k": tf_2_avg,
        "t_fuel_centerline_max_k": tf_cl_max,
        "delta_p_core_pa": float(sys_r["delta_p_core"]),
        "power_ratio_4pct_to_2pct": ratio_4_to_2,
        "z_peak_4pct_global_m": z_peak_4pct_m,
        "mass_balance_error": float(last_th_metrics.get("mass_balance_error", 0.0)),
        "energy_balance_error": float(last_th_metrics.get("energy_balance_error", 0.0)),
        "final_convergence": asdict(last_conv),
        "artifacts": artifacts_map,
        "history": history,
    }
    summary_json = out_dir / "coupling_summary.json"
    res_summary_json = res_dir / "coupling_summary.json"
    summary_text = json.dumps(summary, indent=2, ensure_ascii=False)
    summary_json.write_text(summary_text, encoding="utf-8")
    res_summary_json.write_text(summary_text, encoding="utf-8")

    # Gera gui_result.json para abertura imediata e completa na Web GUI
    from pysubchannel.gui.service import build_gui_result_from_built_session

    gui_payload = build_gui_result_from_built_session(
        sim,
        built,
        metrics=last_th_metrics,
        source_kind="openmc_coupling",
        elapsed_s=wall_time_s,
        converged_override=bool(converged and last_th_metrics.get("converged", 0.0) >= 0.5),
        coupling_payload=summary,
    )

    bundle_extra: dict[str, Path] = {
        **std_exported,
        "coupling_history": res_hist_csv if res_hist_csv.is_file() else hist_csv,
        "coupling_summary": res_summary_json,
        "coupled_fields_3d": res_fields_npz,
        "axial_profiles_csv": ax_prof_csv,
        "pins_3d_csv": pins_3d_csv,
        "subchannels_3d_csv": subch_3d_csv,
        "th_summary_json": th_summary_json,
    }
    save_result_bundle(
        res_dir,
        case_stem="test_case_2a",
        case_name=sim.case.name,
        case_file=yaml_path,
        yaml_text=yaml_text,
        session=session,
        mode="bundle",
        is_transient=False,
        converged=bool(converged and last_th_metrics.get("converged", 0.0) >= 0.5),
        gui_payload=gui_payload,
        extra_files=bundle_extra,
    )

    if verbose:
        print("-" * 84)
        print(f"  Convergido      : {'SIM' if converged else 'NÃO'} ({len(history)} iters, {summary['wall_time_s']:.2f} s)")
        print(
            f"  k_eff final     : {last_keff:.5f} ± {last_keff_std * 1e5:.1f} pcm "
            f"(Δ vs Jareteg={summary['delta_keff_vs_jareteg_pcm']:+.0f} pcm | Δ vs Xie={summary['delta_keff_vs_xie_pcm']:+.0f} pcm)"
        )
        print(f"  T_cool saída    : média={summary['t_outlet_mixed_k']:.2f} K | faixa=[{t_out_min_k:.2f}, {t_out_max_k:.2f}] K (ref: 549.7–568.8 K)")
        print(f"  T_fuel,eff      : 4%={tf_4_avg:.2f} K | 2%={tf_2_avg:.2f} K | T_cl,max={tf_cl_max:.2f} K")
        print(f"  Xadrez / Tilt   : P(4%)/P(2%)={ratio_4_to_2:.3f} | z_pico(4%)={z_peak_4pct_m:.3f} m (meio=1.700 m)")
        print(f"  Conservação     : massa={summary['mass_balance_error']:.2e} | energia={summary['energy_balance_error'] * 100:.6f}% (alvo < 0.05%)")
        print(f"  Saídas em       : {out_dir}")
        print(f"  Abrir na GUI    : {res_dir}")
        if "vtk_multiblock" in std_exported:
            print(f"  ParaView (.vtm) : {std_exported['vtk_multiblock']}")
        print(f"  CSVs pós-proc.  : {ax_prof_csv.name}, {pins_3d_csv.name}, {subch_3d_csv.name}, coupling_history.csv")
        print("=" * 84)

    return summary


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Executa o benchmark Test Case 2A (5x5 PWR) acoplado OpenMC <-> PySubchannel."
    )
    p.add_argument("--input", type=str, default=None, help="YAML PySubchannel (padrão: test_case_2a_5x5_openmc.yaml).")
    p.add_argument("--run-dir", type=str, default="./test_case_2a_coupled_run", help="Diretório de saída.")
    p.add_argument(
        "--openmc-backend",
        choices=("auto", "docker", "native", "surrogate"),
        default="auto",
        help="Backend de transporte OpenMC.",
    )
    p.add_argument("--nuclear-data", type=str, default=None, help="Caminho para cross_sections.xml ou diretório.")
    p.add_argument("--docker-image", type=str, default="openmc/openmc:latest", help="Imagem Docker do OpenMC.")
    p.add_argument("--openmc-exe", type=str, default="openmc", help="Executável nativo do OpenMC.")
    p.add_argument("--threads", type=int, default=None, help="Número de threads OpenMP (-s N) no OpenMC.")
    p.add_argument("--batches", type=int, default=200, help="Número total de batches OpenMC.")
    p.add_argument("--inactive", type=int, default=50, help="Número de batches inativos OpenMC.")
    p.add_argument("--particles", type=int, default=50_000, help="Partículas por geração OpenMC.")
    p.add_argument("--max-iterations", type=int, default=15, help="Máximo de iterações acopladas.")
    p.add_argument("--omega", type=float, default=0.5, help="Fator de sub-relaxação (padrão: 0.5).")
    p.add_argument(
        "--relax-scheme",
        choices=("picard", "aitken", "robbins_monro"),
        default="picard",
        help="Esquema de relaxação.",
    )
    p.add_argument(
        "--doppler-formula",
        choices=("arnold_dannels", "rowlands", "volume_avg"),
        default="arnold_dannels",
        help="Fórmula da temperatura Doppler efetiva.",
    )
    p.add_argument(
        "--fluid-mode",
        choices=("iapws", "constant"),
        default="iapws",
        help="Propriedades do refrigerante: IAPWS-IF97 (.npz) ou constantes (Tabela 8).",
    )
    p.add_argument("--total-power-w", type=float, default=None, help="Override de potência total [W].")
    p.add_argument("--mass-flux", type=float, default=None, help="Override de fluxo mássico [kg/(m^2*s)].")
    p.add_argument("--inlet-velocity", type=float, default=None, help="Override de velocidade de entrada [m/s].")
    p.add_argument("--t-fuel-init", type=float, default=600.0, help="Temperatura inicial do combustível [K].")
    p.add_argument("--t-cool-init", type=float, default=540.0, help="Temperatura inicial do refrigerante [K].")
    p.add_argument("--rho-cool-init", type=float, default=TABLE8_RHO_COOL * 1.0e-3, help="Densidade inicial [g/cm^3].")
    p.add_argument("--score", choices=("heating-local", "kappa-fission"), default="heating-local", help="Score OpenMC.")
    p.add_argument("--mc-noise-rel", type=float, default=0.0, help="Ruído MC relativo (somente modo surrogate).")
    p.add_argument("--vtk", action="store_true", help="Garante exportação ParaView (.vtu/.vtm) (já habilitada por padrão).")
    p.add_argument("--no-vtk", action="store_true", help="Desativa exportação de arquivos ParaView (.vtu/.vtm).")
    p.add_argument("--keep-statepoints", action="store_true", help="Preserva statepoint_iter_XX.h5 por iteração.")
    p.add_argument("-q", "--quiet", action="store_true", help="Modo silencioso.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    run_coupled_test_case_2a(
        input_yaml=args.input,
        run_dir=args.run_dir,
        openmc_backend=args.openmc_backend,
        nuclear_data=args.nuclear_data,
        docker_image=args.docker_image,
        openmc_exe=args.openmc_exe,
        threads=args.threads,
        batches=args.batches,
        inactive=args.inactive,
        particles=args.particles,
        max_iterations=args.max_iterations,
        omega=args.omega,
        relax_scheme=args.relax_scheme,
        doppler_formula=args.doppler_formula,
        fluid_mode=args.fluid_mode,
        total_power_w=args.total_power_w,
        mass_flux=args.mass_flux,
        inlet_velocity=args.inlet_velocity,
        t_fuel_init=args.t_fuel_init,
        t_cool_init=args.t_cool_init,
        rho_cool_init_g_cm3=args.rho_cool_init,
        score=args.score,
        mc_noise_rel=args.mc_noise_rel,
        export_vtk=not args.no_vtk,
        keep_statepoints=args.keep_statepoints,
        verbose=not args.quiet,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
