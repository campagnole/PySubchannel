"""Pure-Python adapter for the Serpent 2 IFC multiphysics interface (v0.5.0).

Supports reading and writing Serpent 2 IFC files (Vieira et al., 2020):
  - Type 2 (regular 3D Cartesian mesh)
  - Type 7 (unstructured / 1:1 cell-by-cell mesh)
  - `IMP_KEFF` parser for `*_res.m` output files

Serpent 2 conventions (converted exclusively at this Ring 3 boundary):
  - Coordinates in `cm` (`m * 100`).
  - **Negative** mass density in `g/cm³` (`-rho_kg_m3 * 1e-3`).
  - Temperature in `K`.
  - Output power in `W`.
"""

from __future__ import annotations

import re
import subprocess
from collections.abc import Callable
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from pysubchannel.coupling.openmc.adapter import OpenMCTallyResult
from pysubchannel.coupling.registry import register_coupling_adapter

_IMP_KEFF_RE = re.compile(
    r"IMP_KEFF\s*\([^)]*\)\s*=\s*\[\s*([+-]?\d+(?:\.\d*)?(?:[eE][+-]?\d+)?)\s+([+-]?\d+(?:\.\d*)?(?:[eE][+-]?\d+)?)\s*\]"
)


def write_serpent_ifc_regular_mesh(
    path: str | Path,
    x_edges_m: NDArray[np.float64],
    y_edges_m: NDArray[np.float64],
    z_edges_m: NDArray[np.float64],
    rho_kg_m3: NDArray[np.float64],
    temp_k: NDArray[np.float64],
    *,
    material_name: str = "water",
    output_power_flag: int = 1,
) -> Path:
    """Write a Serpent 2 IFC type 2 file (regular 3D Cartesian mesh)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    xe = np.asarray(x_edges_m, dtype=np.float64).ravel() * 100.0
    ye = np.asarray(y_edges_m, dtype=np.float64).ravel() * 100.0
    ze = np.asarray(z_edges_m, dtype=np.float64).ravel() * 100.0
    nx = int(xe.size - 1)
    ny = int(ye.size - 1)
    nz = int(ze.size - 1)
    rho = np.asarray(rho_kg_m3, dtype=np.float64).ravel()
    temp = np.asarray(temp_k, dtype=np.float64).ravel()
    if rho.size != nx * ny * nz or temp.size != nx * ny * nz:
        raise ValueError(
            f"rho/temp must have {nx * ny * nz} cells, got {rho.size}/{temp.size}."
        )

    lines = [
        f"2 {material_name} {int(output_power_flag)}",
        f"{nx} {float(xe[0]):.6f} {float(xe[-1]):.6f}",
        f"{ny} {float(ye[0]):.6f} {float(ye[-1]):.6f}",
        f"{nz} {float(ze[0]):.6f} {float(ze[-1]):.6f}",
    ]
    for r_si, t_k in zip(rho, temp, strict=True):
        # Serpent convention: negative value indicates mass density in g/cm³
        lines.append(f"{-float(r_si) * 1.0e-3:.8f} {float(t_k):.4f}")
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def write_serpent_ifc_unstructured_cells(
    path: str | Path,
    cell_centroids_m: NDArray[np.float64],
    rho_kg_m3: NDArray[np.float64],
    temp_k: NDArray[np.float64],
    *,
    material_name: str = "fuel",
    output_power_flag: int = 1,
) -> Path:
    """Write a Serpent 2 IFC type 7 file (cell-by-cell / *fine-mesh* 1:1)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    pts = np.asarray(cell_centroids_m, dtype=np.float64) * 100.0
    rho = np.asarray(rho_kg_m3, dtype=np.float64).ravel()
    temp = np.asarray(temp_k, dtype=np.float64).ravel()
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"cell_centroids_m must have shape (n_cells, 3), got {pts.shape}.")
    n_cells = int(pts.shape[0])
    if rho.size != n_cells or temp.size != n_cells:
        raise ValueError(
            f"rho/temp must have {n_cells} values, got {rho.size}/{temp.size}."
        )

    lines = [
        f"7 {material_name} {int(output_power_flag)}",
        f"{n_cells}",
    ]
    for idx in range(n_cells):
        cx, cy, cz = float(pts[idx, 0]), float(pts[idx, 1]), float(pts[idx, 2])
        lines.append(
            f"{idx + 1} {cx:.6f} {cy:.6f} {cz:.6f} {-float(rho[idx]) * 1.0e-3:.8f} {float(temp[idx]):.4f}"
        )
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def read_serpent_ifc_power(
    path: str | Path,
) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
    """Read per-cell power [W] and optional relative uncertainty from Serpent 2 IFC output."""
    src = Path(path)
    if not src.is_file():
        raise FileNotFoundError(f"Serpent IFC power file not found: {src}")
    vals: list[float] = []
    stds: list[float] = []
    has_std = False
    for raw_line in src.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("%") or line.startswith("#"):
            continue
        parts = line.split()
        vals.append(float(parts[0]))
        if len(parts) >= 2:
            has_std = True
            stds.append(float(parts[1]))
    if not vals:
        raise ValueError(f"No power data found in {src}.")
    p_arr = np.asarray(vals, dtype=np.float64)
    s_arr = (
        np.asarray(stds, dtype=np.float64) * np.abs(p_arr)
        if has_std and len(stds) == len(vals)
        else None
    )
    return p_arr, s_arr


def read_serpent_keff(res_m_path: str | Path) -> tuple[float, float]:
    """Extract `(IMP_KEFF, std_abs)` from a Serpent 2 `*_res.m` file."""
    src = Path(res_m_path)
    if not src.is_file():
        raise FileNotFoundError(f"Serpent *_res.m file not found: {src}")
    text = src.read_text(encoding="utf-8")
    matches = _IMP_KEFF_RE.findall(text)
    if not matches:
        raise ValueError(f"IMP_KEFF not found in {src}.")
    k_val_s, k_rel_std_s = matches[-1]
    k_val = float(k_val_s)
    k_std = abs(k_val) * float(k_rel_std_s)
    return k_val, k_std


@register_coupling_adapter(
    name="serpent",
    display_name="Serpent 2 (IFC Neutronics)",
    domain="neutronics",
    description="Serpent 2 IFC neutronics <-> PySubchannel (type 2 regular & type 7 unstructured mesh).",
    package="pysubchannel.coupling.serpent",
    optional_dependencies=(),
    out_of_process=True,
    ui_enabled_by_default=True,
    reference="Leppänen et al. (2015); Vieira et al. (2020)",
)
class SerpentIFCDriver:
    """Serpent 2 IFC driver compatible with the `OpenMCDriver` protocol (duck-typed)."""

    def __init__(
        self,
        ifc_path: str | Path,
        power_output_path: str | Path,
        res_m_path: str | Path,
        *,
        cell_centroids_m: NDArray[np.float64] | None = None,
        x_edges_m: NDArray[np.float64] | None = None,
        y_edges_m: NDArray[np.float64] | None = None,
        z_edges_m: NDArray[np.float64] | None = None,
        material_name: str = "water",
        executable: str = "sss2",
        deck_name: str = "case.sss",
        runner_fn: Callable[[list[str], Path], int] | None = None,
    ) -> None:
        self.ifc_path = Path(ifc_path)
        self.power_output_path = Path(power_output_path)
        self.res_m_path = Path(res_m_path)
        self.cell_centroids_m = cell_centroids_m
        self.x_edges_m = x_edges_m
        self.y_edges_m = y_edges_m
        self.z_edges_m = z_edges_m
        self.material_name = str(material_name)
        self.executable = str(executable)
        self.deck_name = str(deck_name)
        self._runner_fn = runner_fn

    def initialize(self) -> None:
        self.ifc_path.parent.mkdir(parents=True, exist_ok=True)

    def update_materials(
        self,
        t_fuel_k: NDArray[np.float64],
        t_cool_k: NDArray[np.float64],
        rho_cool_g_cm3: NDArray[np.float64],
    ) -> None:
        rho_si = np.asarray(rho_cool_g_cm3, dtype=np.float64).ravel() * 1.0e3
        temp_k = np.asarray(t_cool_k, dtype=np.float64).ravel()
        if self.x_edges_m is not None and self.y_edges_m is not None and self.z_edges_m is not None:
            write_serpent_ifc_regular_mesh(
                self.ifc_path,
                self.x_edges_m,
                self.y_edges_m,
                self.z_edges_m,
                rho_si,
                temp_k,
                material_name=self.material_name,
            )
        elif self.cell_centroids_m is not None:
            write_serpent_ifc_unstructured_cells(
                self.ifc_path,
                self.cell_centroids_m,
                rho_si,
                temp_k,
                material_name=self.material_name,
            )
        else:
            raise ValueError(
                "SerpentIFCDriver requires (x_edges_m, y_edges_m, z_edges_m) or cell_centroids_m."
            )

    def run_transport(self) -> OpenMCTallyResult:
        cmd = [self.executable, self.deck_name]
        if self._runner_fn is not None:
            rc = int(self._runner_fn(cmd, self.ifc_path.parent))
        else:
            proc = subprocess.run(cmd, cwd=self.ifc_path.parent, check=False)
            rc = int(proc.returncode)
        if rc != 0:
            raise RuntimeError(f"Serpent execution failed with exit code {rc}.")
        p_w, p_std_w = read_serpent_ifc_power(self.power_output_path)
        k_eff, k_std = read_serpent_keff(self.res_m_path)
        return OpenMCTallyResult(
            heating_raw=p_w,
            heating_std=p_std_w,
            k_eff=k_eff,
            k_eff_std=k_std,
            unit="W",
        )

    def finalize(self) -> None:
        return None
