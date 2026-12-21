from __future__ import annotations

import base64
import math
import struct
from collections.abc import Mapping, Sequence
from pathlib import Path
from xml.sax.saxutils import quoteattr

import numpy as np
from numpy.typing import NDArray

from pysubchannel.core.core_map import CoreModel
from pysubchannel.core.fuel import FuelRodSpec, FuelRodState
from pysubchannel.core.geometry import SubchannelGeometry
from pysubchannel.core.state import SubchannelState


def _encode_vtk_binary(arr: NDArray[np.generic], dtype: str) -> str:
    """Codifica um array NumPy no formato inline binary base64 padrão VTK XML (header UInt32 LE)."""
    raw = np.ascontiguousarray(arr, dtype=dtype).tobytes()
    header = struct.pack("<I", len(raw))
    return base64.b64encode(header + raw).decode("ascii")


def _write_vtu_hexahedra(
    filepath: Path,
    points: NDArray[np.float64],
    connectivity: NDArray[np.int32],
    cell_data: dict[str, NDArray[np.float64]],
    *,
    binary: bool = False,
) -> None:
    """Escreve uma malha 3D de hexaedros (VTK_HEXAHEDRON = 12) em formato XML .vtu (ASCII ou binário base64)."""
    n_pts = int(points.shape[0])
    n_cells = int(connectivity.shape[0])
    offsets = np.arange(8, 8 * n_cells + 1, 8, dtype=np.int32)
    cell_types = np.full(n_cells, 12, dtype=np.uint8)
    fmt = "binary" if binary else "ascii"

    if binary:
        pts_str = _encode_vtk_binary(points, "<f8")
        conn_str = _encode_vtk_binary(connectivity, "<i4")
        off_str = _encode_vtk_binary(offsets, "<i4")
        typ_str = _encode_vtk_binary(cell_types, "<u1")
    else:
        pts_str = " ".join(f"{v:.7g}" for v in points.ravel())
        conn_str = " ".join(str(int(v)) for v in connectivity.ravel())
        off_str = " ".join(str(int(v)) for v in offsets)
        typ_str = " ".join(str(int(v)) for v in cell_types)

    lines: list[str] = [
        '<?xml version="1.0"?>',
        '<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">',
        "  <UnstructuredGrid>",
        f'    <Piece NumberOfPoints="{n_pts}" NumberOfCells="{n_cells}">',
        "      <Points>",
        f'        <DataArray type="Float64" NumberOfComponents="3" format="{fmt}">',
        f"          {pts_str}",
        "        </DataArray>",
        "      </Points>",
        "      <Cells>",
        f'        <DataArray type="Int32" Name="connectivity" format="{fmt}">',
        f"          {conn_str}",
        "        </DataArray>",
        f'        <DataArray type="Int32" Name="offsets" format="{fmt}">',
        f"          {off_str}",
        "        </DataArray>",
        f'        <DataArray type="UInt8" Name="types" format="{fmt}">',
        f"          {typ_str}",
        "        </DataArray>",
        "      </Cells>",
        "      <CellData>",
    ]

    for name, arr in cell_data.items():
        flat = np.asarray(arr, dtype=np.float64).ravel()
        lines.append(f'        <DataArray type="Float64" Name="{name}" format="{fmt}">')
        if binary:
            lines.append("          " + _encode_vtk_binary(flat, "<f8"))
        else:
            lines.append("          " + " ".join(f"{v:.7g}" for v in flat))
        lines.append("        </DataArray>")

    lines.extend([
        "      </CellData>",
        "    </Piece>",
        "  </UnstructuredGrid>",
        "</VTKFile>",
    ])
    filepath.parent.mkdir(parents=True, exist_ok=True)
    filepath.write_text("\n".join(lines), encoding="utf-8")


def export_subchannels_vtu(
    filepath: str | Path,
    geom: SubchannelGeometry,
    state: SubchannelState,
    n_rods: int,
    pitch: float,
    wall_distance: float | None = None,
    *,
    binary: bool = False,
    extra_cell_data: Mapping[str, NDArray[np.float64]] | None = None,
) -> Path:
    """Exporta os campos termohidráulicos (monofásico + bifásico) dos subcanais para ParaView."""
    w_dist = 0.5 * pitch if wall_distance is None else wall_distance
    n_side = n_rods + 1

    edges = np.empty(n_side + 1, dtype=np.float64)
    edges[0] = 0.0
    edges[1] = w_dist
    for c in range(2, n_side):
        edges[c] = w_dist + (c - 1) * pitch
    edges[n_side] = w_dist + (n_rods - 1) * pitch + w_dist

    ny, nz = n_side + 1, geom.n_z + 1
    X, Y, Z = np.meshgrid(edges, edges, geom.z_nodes, indexing="ij")
    points = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])

    def pt_id(ix: int, iy: int, iz: int) -> int:
        return (ix * ny + iy) * nz + iz

    n_cells = geom.n_z * geom.n_ch
    conn = np.empty((n_cells, 8), dtype=np.int32)

    temp_c = np.empty(n_cells, dtype=np.float64)
    enth_c = np.empty(n_cells, dtype=np.float64)
    rho_c = np.empty(n_cells, dtype=np.float64)
    pres_c = np.empty(n_cells, dtype=np.float64)
    gflux_c = np.empty(n_cells, dtype=np.float64)
    q_c = np.empty(n_cells, dtype=np.float64)
    void_c = np.empty(n_cells, dtype=np.float64)
    xeq_c = np.empty(n_cells, dtype=np.float64)
    xflow_c = np.empty(n_cells, dtype=np.float64)
    dnbr_c = np.empty(n_cells, dtype=np.float64)
    fdh_c = np.empty(n_cells, dtype=np.float64)
    fq_c = np.empty(n_cells, dtype=np.float64)
    fr_c = np.empty(n_cells, dtype=np.float64)
    kgrid_c = np.empty(n_cells, dtype=np.float64)
    kgrid_eff_c = np.empty(n_cells, dtype=np.float64)
    htc_mult_c = np.empty(n_cells, dtype=np.float64)
    fchf_c = np.empty(n_cells, dtype=np.float64)
    vel_c = np.empty(n_cells, dtype=np.float64)
    dp_tot_c = np.empty(n_cells, dtype=np.float64)
    dp_loc_c = np.empty(n_cells, dtype=np.float64)
    dp_fric_c = np.empty(n_cells, dtype=np.float64)
    kloss_loc_c = np.empty(n_cells, dtype=np.float64)
    kloss_cum_c = np.empty(n_cells, dtype=np.float64)

    cid = 0
    for n in range(geom.n_z):
        for ry in range(n_side):
            for rx in range(n_side):
                ch = ry * n_side + rx
                conn[cid, 0] = pt_id(rx, ry, n)
                conn[cid, 1] = pt_id(rx + 1, ry, n)
                conn[cid, 2] = pt_id(rx + 1, ry + 1, n)
                conn[cid, 3] = pt_id(rx, ry + 1, n)
                conn[cid, 4] = pt_id(rx, ry, n + 1)
                conn[cid, 5] = pt_id(rx + 1, ry, n + 1)
                conn[cid, 6] = pt_id(rx + 1, ry + 1, n + 1)
                conn[cid, 7] = pt_id(rx, ry + 1, n + 1)

                temp_c[cid] = 0.5 * (state.temperature[n, ch] + state.temperature[n + 1, ch])
                enth_c[cid] = 0.5 * (state.enthalpy[n, ch] + state.enthalpy[n + 1, ch])
                rho_c[cid] = 0.5 * (state.density[n, ch] + state.density[n + 1, ch])
                pres_c[cid] = 0.5 * (state.pressure[n, ch] + state.pressure[n + 1, ch])
                m_mid = 0.5 * (state.mass_flow[n, ch] + state.mass_flow[n + 1, ch])
                gflux_c[cid] = m_mid / geom.area[ch]
                q_c[cid] = state.linear_power[n, ch]
                void_c[cid] = 0.5 * (state.void_fraction[n, ch] + state.void_fraction[n + 1, ch])
                xeq_c[cid] = 0.5 * (state.quality_eq[n, ch] + state.quality_eq[n + 1, ch])
                xflow_c[cid] = 0.5 * (state.quality_flow[n, ch] + state.quality_flow[n + 1, ch])
                dnbr_val = float(state.dnbr[n, ch])
                dnbr_c[cid] = min(dnbr_val, 20.0) if np.isfinite(dnbr_val) else 20.0
                fdh_c[cid] = state.f_delta_h[n + 1, ch]
                fq_c[cid] = state.f_q[n, ch]
                fr_c[cid] = state.f_radial[ch]
                kgrid_c[cid] = geom.k_grid[n, ch]
                kgrid_eff_c[cid] = state.k_grid_eff[n, ch]
                htc_mult_c[cid] = geom.htc_grid_mult[n, ch]
                fchf_c[cid] = state.f_chf_grid[n, ch]
                vel_c[cid] = 0.5 * (
                    state.axial_velocity[n, ch] + state.axial_velocity[n + 1, ch]
                )
                dp_tot_c[cid] = 0.5 * (
                    state.pressure_drop_total[n, ch] + state.pressure_drop_total[n + 1, ch]
                )
                dp_loc_c[cid] = state.pressure_drop_local[n, ch]
                dp_fric_c[cid] = 0.5 * (
                    state.pressure_drop_friction[n, ch] + state.pressure_drop_friction[n + 1, ch]
                )
                kloss_loc_c[cid] = state.loss_coeff_local[n, ch]
                kloss_cum_c[cid] = 0.5 * (
                    state.loss_coeff_cum[n, ch] + state.loss_coeff_cum[n + 1, ch]
                )
                cid += 1

    cell_data: dict[str, NDArray[np.float64]] = {
        "temperature_K": temp_c,
        "enthalpy_J_kg": enth_c,
        "density_kg_m3": rho_c,
        "pressure_Pa": pres_c,
        "mass_flux_kg_m2s": gflux_c,
        "linear_power_W_m": q_c,
        "void_fraction": void_c,
        "quality_eq": xeq_c,
        "quality_flow": xflow_c,
        "dnbr": dnbr_c,
        "f_delta_h": fdh_c,
        "f_q": fq_c,
        "f_radial": fr_c,
        "k_grid": kgrid_c,
        "k_grid_eff": kgrid_eff_c,
        "htc_grid_mult": htc_mult_c,
        "f_chf_grid": fchf_c,
        "axial_velocity_m_s": vel_c,
        "pressure_drop_total_Pa": dp_tot_c,
        "pressure_drop_local_Pa": dp_loc_c,
        "pressure_drop_friction_Pa": dp_fric_c,
        "loss_coeff_local": kloss_loc_c,
        "loss_coeff_cum": kloss_cum_c,
    }
    if extra_cell_data:
        for name, arr in extra_cell_data.items():
            flat = np.ascontiguousarray(np.asarray(arr, dtype=np.float64)).ravel()
            if flat.size != n_cells:
                raise ValueError(
                    f"Campo extra VTK '{name}' tem {flat.size} elementos; esperado {n_cells}."
                )
            cell_data[name] = flat

    out_path = Path(filepath)
    _write_vtu_hexahedra(
        out_path,
        points,
        conn,
        cell_data,
        binary=binary,
    )
    return out_path


def export_fuel_rods_vtu(
    filepath: str | Path,
    geom: SubchannelGeometry,
    spec: FuelRodSpec,
    fstate: FuelRodState,
    n_rods: int,
    pitch: float,
    wall_distance: float | None = None,
    n_theta: int = 12,
    guide_tube_mask: NDArray[np.bool_] | None = None,
    guide_tube_diameter: float | None = None,
    *,
    binary: bool = False,
    extra_rod_data: Mapping[str, NDArray[np.float64]] | None = None,
) -> Path:
    """Exporta varetas combustíveis (UO2 + Zry-4) e tubos guias em 3D (.vtu).

    Códigos ``material_id``:
      - ``0.0``: pastilha de UO2
      - ``1.0``: revestimento de Zircaloy-4
      - ``2.0``: tubo guia / instrumentação (anular, sem geração térmica)
    """
    w_dist = 0.5 * pitch if wall_distance is None else wall_distance
    n_r = spec.n_radial

    if guide_tube_mask is not None:
        gt_mask = np.asarray(guide_tube_mask, dtype=np.bool_).reshape(n_rods, n_rods)
    elif fstate.is_guide_tube is not None:
        gt_mask = np.asarray(fstate.is_guide_tube, dtype=np.bool_).reshape(n_rods, n_rods)
    else:
        gt_mask = np.zeros((n_rods, n_rods), dtype=np.bool_)

    r_gt_out = spec.r_clad_outer if guide_tube_diameter is None else 0.5 * float(guide_tube_diameter)
    r_gt_in = 0.90 * r_gt_out

    rf_faces = np.linspace(0.0, spec.r_fuel, spec.n_fuel_rings + 1, dtype=np.float64)
    rf_faces[0] = 1e-4 * spec.r_fuel
    rc_faces = np.linspace(
        spec.r_clad_inner, spec.r_clad_outer, spec.n_clad_rings + 1, dtype=np.float64
    )

    fuel_r0 = np.concatenate([rf_faces[:-1], rc_faces[:-1]])
    fuel_r1 = np.concatenate([rf_faces[1:], rc_faces[1:]])
    fuel_mat = np.concatenate([
        np.zeros(spec.n_fuel_rings, dtype=np.float64),
        np.ones(spec.n_clad_rings, dtype=np.float64),
    ])

    thetas = np.linspace(0.0, 2.0 * math.pi, n_theta + 1, dtype=np.float64)
    cos0, cos1 = np.cos(thetas[:-1]), np.cos(thetas[1:])
    sin0, sin1 = np.sin(thetas[:-1]), np.sin(thetas[1:])

    n_gt = int(np.sum(gt_mask))
    n_fuel = n_rods * n_rods - n_gt
    n_cells = geom.n_z * (n_fuel * n_r + n_gt) * n_theta

    points = np.empty((n_cells, 8, 3), dtype=np.float64)
    conn = np.arange(n_cells * 8, dtype=np.int32).reshape(n_cells, 8)

    temp_c = np.empty(n_cells, dtype=np.float64)
    mat_c = np.empty(n_cells, dtype=np.float64)
    doppler_c = np.empty(n_cells, dtype=np.float64)
    htc_c = np.empty(n_cells, dtype=np.float64)
    q_c = np.empty(n_cells, dtype=np.float64)

    n_rods_tot = n_rods * n_rods
    extra_rod_2d: dict[str, NDArray[np.float64]] = {}
    extra_rod_cells: dict[str, NDArray[np.float64]] = {}
    if extra_rod_data:
        for name, raw_arr in extra_rod_data.items():
            arr = np.asarray(raw_arr, dtype=np.float64)
            if arr.shape == (geom.n_z, n_rods_tot):
                arr_2d = np.ascontiguousarray(arr, dtype=np.float64)
            elif arr.shape == (geom.n_z, n_rods, n_rods):
                arr_2d = np.ascontiguousarray(arr.reshape(geom.n_z, n_rods_tot), dtype=np.float64)
            elif arr.shape == (n_rods, n_rods):
                arr_2d = np.ascontiguousarray(
                    np.broadcast_to(arr.reshape(1, n_rods_tot), (geom.n_z, n_rods_tot)),
                    dtype=np.float64,
                )
            elif arr.shape == (n_rods_tot,):
                arr_2d = np.ascontiguousarray(
                    np.broadcast_to(arr.reshape(1, n_rods_tot), (geom.n_z, n_rods_tot)),
                    dtype=np.float64,
                )
            else:
                raise ValueError(
                    f"Campo extra de vareta '{name}' tem shape {arr.shape}; esperado "
                    f"({geom.n_z}, {n_rods_tot}), ({geom.n_z}, {n_rods}, {n_rods}), "
                    f"({n_rods}, {n_rods}) ou ({n_rods_tot},)."
                )
            extra_rod_2d[name] = arr_2d
            extra_rod_cells[name] = np.empty(n_cells, dtype=np.float64)

    z0_arr = geom.z_nodes[:-1]
    z1_arr = geom.z_nodes[1:]

    # Pré-calcula offsets angulares (n_rings, n_theta) para varetas combustíveis e tubos guias
    f_x0 = fuel_r0[:, None] * cos0[None, :]
    f_y0 = fuel_r0[:, None] * sin0[None, :]
    f_x1 = fuel_r1[:, None] * cos0[None, :]
    f_y1 = fuel_r1[:, None] * sin0[None, :]
    f_x2 = fuel_r1[:, None] * cos1[None, :]
    f_y2 = fuel_r1[:, None] * sin1[None, :]
    f_x3 = fuel_r0[:, None] * cos1[None, :]
    f_y3 = fuel_r0[:, None] * sin1[None, :]

    gt_x0 = r_gt_in * cos0
    gt_y0 = r_gt_in * sin0
    gt_x1 = r_gt_out * cos0
    gt_y1 = r_gt_out * sin0
    gt_x2 = r_gt_out * cos1
    gt_y2 = r_gt_out * sin1
    gt_x3 = r_gt_in * cos1
    gt_y3 = r_gt_in * sin1

    cursor = 0
    for ry in range(n_rods):
        yc = w_dist + ry * pitch
        for rx in range(n_rods):
            xc = w_dist + rx * pitch
            r_id = ry * n_rods + rx

            pts_view: NDArray[np.float64]
            if gt_mask[ry, rx]:
                block = geom.n_z * n_theta
                sl = slice(cursor, cursor + block)
                pts_view = points[sl].reshape(geom.n_z, n_theta, 8, 3)

                pts_view[:, :, 0, 0] = xc + gt_x0[None, :]
                pts_view[:, :, 0, 1] = yc + gt_y0[None, :]
                pts_view[:, :, 1, 0] = xc + gt_x1[None, :]
                pts_view[:, :, 1, 1] = yc + gt_y1[None, :]
                pts_view[:, :, 2, 0] = xc + gt_x2[None, :]
                pts_view[:, :, 2, 1] = yc + gt_y2[None, :]
                pts_view[:, :, 3, 0] = xc + gt_x3[None, :]
                pts_view[:, :, 3, 1] = yc + gt_y3[None, :]
                pts_view[:, :, 4:8, 0:2] = pts_view[:, :, 0:4, 0:2]
                pts_view[:, :, 0:4, 2] = z0_arr[:, None, None]
                pts_view[:, :, 4:8, 2] = z1_arr[:, None, None]

                temp_c[sl] = np.repeat(fstate.t_clad_outer[:, r_id], n_theta)
                mat_c[sl] = 2.0
                doppler_c[sl] = np.repeat(fstate.t_fuel_doppler[:, r_id], n_theta)
                htc_c[sl] = np.repeat(fstate.htc[:, r_id], n_theta)
                q_c[sl] = 0.0
                for ename, arr_2d in extra_rod_2d.items():
                    extra_rod_cells[ename][sl] = np.repeat(arr_2d[:, r_id], n_theta)
                cursor += block
            else:
                block = geom.n_z * n_r * n_theta
                sl = slice(cursor, cursor + block)
                pts_view = points[sl].reshape(geom.n_z, n_r, n_theta, 8, 3)

                pts_view[:, :, :, 0, 0] = xc + f_x0[None, :, :]
                pts_view[:, :, :, 0, 1] = yc + f_y0[None, :, :]
                pts_view[:, :, :, 1, 0] = xc + f_x1[None, :, :]
                pts_view[:, :, :, 1, 1] = yc + f_y1[None, :, :]
                pts_view[:, :, :, 2, 0] = xc + f_x2[None, :, :]
                pts_view[:, :, :, 2, 1] = yc + f_y2[None, :, :]
                pts_view[:, :, :, 3, 0] = xc + f_x3[None, :, :]
                pts_view[:, :, :, 3, 1] = yc + f_y3[None, :, :]
                pts_view[:, :, :, 4:8, 0:2] = pts_view[:, :, :, 0:4, 0:2]
                pts_view[:, :, :, 0:4, 2] = z0_arr[:, None, None, None]
                pts_view[:, :, :, 4:8, 2] = z1_arr[:, None, None, None]

                temp_c[sl] = np.repeat(fstate.t_radial[:, r_id, :], n_theta, axis=1).ravel()
                mat_c[sl] = np.tile(np.repeat(fuel_mat, n_theta), geom.n_z)
                doppler_c[sl] = np.repeat(fstate.t_fuel_doppler[:, r_id], n_r * n_theta)
                htc_c[sl] = np.repeat(fstate.htc[:, r_id], n_r * n_theta)
                q_c[sl] = np.repeat(fstate.linear_power[:, r_id], n_r * n_theta)
                for ename, arr_2d in extra_rod_2d.items():
                    extra_rod_cells[ename][sl] = np.repeat(arr_2d[:, r_id], n_r * n_theta)
                cursor += block

    rod_cell_data: dict[str, NDArray[np.float64]] = {
        "temperature_K": temp_c,
        "material_id": mat_c,
        "t_fuel_doppler_K": doppler_c,
        "htc_W_m2K": htc_c,
        "linear_power_W_m": q_c,
    }
    rod_cell_data.update(extra_rod_cells)

    out_path = Path(filepath)
    _write_vtu_hexahedra(
        out_path,
        points.reshape(-1, 3),
        conn,
        rod_cell_data,
        binary=binary,
    )
    return out_path


def export_core_vtu(
    filepath: str | Path,
    core_model: CoreModel,
    state: SubchannelState,
    *,
    binary: bool = True,
) -> Path:
    """Exporta um núcleo multi-escala (Lumped, Zooming ou Full-Core + bypass) em `.vtu` 3D.

    Usa as fronteiras 2D reais ``core_model.channel_bounds`` de cada subcanal (retângulos de
    tamanhos arbitrários) extrudadas ao longo de ``z_nodes``, com escrita binária base64
    vetorizada (zero dependências externas, escalável para >10^5 células).
    """
    geom = core_model.geometry
    n_z = geom.n_z
    n_ch = geom.n_ch
    n_planes = n_z + 1
    bounds = core_model.channel_bounds  # (n_ch, 4) -> x0, y0, x1, y1

    # 4 vértices de canto (x, y) por subcanal extrudados em n_z + 1 planos axiais
    # Layout de pontos: (n_ch, n_planes, 4, 3) -> shape (n_ch * n_planes * 4, 3)
    x0 = bounds[:, 0]
    y0 = bounds[:, 1]
    x1 = bounds[:, 2]
    y1 = bounds[:, 3]
    corners_xy = np.stack(
        [
            np.column_stack([x0, y0]),
            np.column_stack([x1, y0]),
            np.column_stack([x1, y1]),
            np.column_stack([x0, y1]),
        ],
        axis=1,
    )  # (n_ch, 4, 2)

    pts = np.empty((n_ch, n_planes, 4, 3), dtype=np.float64)
    pts[:, :, :, 0] = corners_xy[:, None, :, 0]
    pts[:, :, :, 1] = corners_xy[:, None, :, 1]
    pts[:, :, :, 2] = geom.z_nodes[None, :, None]
    points = pts.reshape(-1, 3)

    # Conectividade vetorizada (n_z, n_ch, 8) -> (n_z * n_ch, 8)
    ch_idx = np.arange(n_ch, dtype=np.int32)[None, :]
    z_idx = np.arange(n_z, dtype=np.int32)[:, None]
    base_bot = (ch_idx * n_planes + z_idx) * 4
    base_top = base_bot + 4
    conn = np.stack(
        [
            base_bot + 0,
            base_bot + 1,
            base_bot + 2,
            base_bot + 3,
            base_top + 0,
            base_top + 1,
            base_top + 2,
            base_top + 3,
        ],
        axis=-1,
    ).reshape(-1, 8)

    def _mid(arr: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.ascontiguousarray(0.5 * (arr[:-1, :] + arr[1:, :]), dtype=np.float64).ravel()

    m_mid = 0.5 * (state.mass_flow[:-1, :] + state.mass_flow[1:, :])
    gflux = (m_mid / geom.area[None, :]).ravel()
    dnbr_clean = np.where(
        np.isfinite(state.dnbr), np.minimum(state.dnbr, 20.0), 20.0
    ).ravel()

    # Campos por canal replicados axialmente (n_z, n_ch)
    def _bcast_ch(arr_1d: NDArray[np.generic]) -> NDArray[np.float64]:
        return np.broadcast_to(
            np.asarray(arr_1d, dtype=np.float64)[None, :], (n_z, n_ch)
        ).ravel()

    cell_data: dict[str, NDArray[np.float64]] = {
        "temperature_K": _mid(state.temperature),
        "enthalpy_J_kg": _mid(state.enthalpy),
        "density_kg_m3": _mid(state.density),
        "pressure_Pa": _mid(state.pressure),
        "mass_flux_kg_m2s": gflux,
        "linear_power_W_m": state.linear_power.ravel(),
        "void_fraction": _mid(state.void_fraction),
        "quality_eq": _mid(state.quality_eq),
        "quality_flow": _mid(state.quality_flow),
        "dnbr": dnbr_clean,
        "f_delta_h": state.f_delta_h[1:, :].ravel(),
        "f_q": state.f_q.ravel(),
        "f_radial": _bcast_ch(state.f_radial),
        "axial_velocity_m_s": _mid(state.axial_velocity),
        "pressure_drop_total_Pa": _mid(state.pressure_drop_total),
        "pressure_drop_friction_Pa": _mid(state.pressure_drop_friction),
        "loss_coeff_local": state.loss_coeff_local.ravel(),
        "loss_coeff_cum": _mid(state.loss_coeff_cum),
        "k_grid_eff": state.k_grid_eff.ravel(),
        "assembly_id": _bcast_ch(core_model.channel_assembly_idx),
        "assembly_type_id": _bcast_ch(
            core_model.channel_assembly_type_id
            if core_model.channel_assembly_type_id is not None
            else np.where(core_model.channel_is_bypass, -1, 0)
        ),
        "fidelity_level": _bcast_ch(core_model.channel_fidelity_code),
        "is_bypass": _bcast_ch(core_model.channel_is_bypass),
        "inlet_k_loss": _bcast_ch(geom.inlet_k_loss),
        "outlet_k_loss": _bcast_ch(geom.outlet_k_loss),
        "inlet_blocked": _bcast_ch(geom.inlet_blocked),
        "outlet_blocked": _bcast_ch(geom.outlet_blocked),
    }

    out_path = Path(filepath)
    _write_vtu_hexahedra(out_path, points, conn, cell_data, binary=binary)
    return out_path


def export_pvd_collection(
    entries: Sequence[tuple[float, str | Path]],
    out_path: str | Path,
) -> Path:
    """Exporta um índice temporal ParaView `.pvd` referenciando arquivos `.vtu` decimados."""
    target = Path(out_path)
    if target.suffix.lower() != ".pvd":
        target = target.with_suffix(".pvd")
    target.parent.mkdir(parents=True, exist_ok=True)
    base_dir = target.parent.resolve()

    lines = [
        '<?xml version="1.0"?>',
        '<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">',
        "  <Collection>",
    ]
    for t_val, vtu_path in entries:
        vp = Path(vtu_path)
        try:
            rel = vp.resolve().relative_to(base_dir).as_posix()
        except ValueError:
            rel = vp.as_posix()
        lines.append(
            f'    <DataSet timestep="{float(t_val):.8g}" group="" part="0" file={quoteattr(rel)}/>'
        )
    lines.extend(["  </Collection>", "</VTKFile>", ""])
    target.write_text("\n".join(lines), encoding="utf-8")
    return target


def export_multiblock_vtm(
    entries: Sequence[tuple[str, str | Path]],
    out_path: str | Path,
) -> Path:
    """Exporta um conjunto VTK MultiBlock `.vtm` para abrir subcanais + varetas juntos no ParaView."""
    target = Path(out_path)
    if target.suffix.lower() != ".vtm":
        target = target.with_suffix(".vtm")
    target.parent.mkdir(parents=True, exist_ok=True)
    base_dir = target.parent.resolve()

    lines = [
        '<?xml version="1.0"?>',
        '<VTKFile type="vtkMultiBlockDataSet" version="1.0" byte_order="LittleEndian">',
        "  <vtkMultiBlockDataSet>",
    ]
    for idx, (name, vtu_path) in enumerate(entries):
        vp = Path(vtu_path)
        try:
            rel = vp.resolve().relative_to(base_dir).as_posix()
        except ValueError:
            rel = vp.as_posix()
        lines.append(
            f'    <DataSet index="{idx}" name={quoteattr(str(name))} file={quoteattr(rel)}/>'
        )
    lines.extend(["  </vtkMultiBlockDataSet>", "</VTKFile>", ""])
    target.write_text("\n".join(lines), encoding="utf-8")
    return target
