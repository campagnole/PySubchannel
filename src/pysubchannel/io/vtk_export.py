from __future__ import annotations

import base64
import math
import struct
import zlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from xml.sax.saxutils import quoteattr

import numpy as np
from numpy.typing import NDArray

from pysubchannel.core.core_map import CoreModel
from pysubchannel.core.fuel import FuelRodSpec, FuelRodState
from pysubchannel.core.geometry import SubchannelGeometry
from pysubchannel.core.state import SubchannelState


def _encode_vtk_binary(arr: NDArray[np.generic], dtype: str) -> str:
    """Encodes a NumPy array in the standard VTK XML inline binary base64 format (UInt32 LE header)."""
    raw = np.ascontiguousarray(arr, dtype=dtype).tobytes()
    header = struct.pack("<I", len(raw))
    return base64.b64encode(header + raw).decode("ascii")


def _encode_vtk_zlib_binary(
    arr: NDArray[np.generic],
    dtype: str,
    *,
    block_size: int = 32768,
    level: int = 6,
) -> str:
    """Encodes a NumPy array in the inline `vtkZLibDataCompressor` format (UInt32 LE).

    Important: in the VTK XML inline base64 standard with zlib compression, the header
    and compressed body MUST be base64-encoded separately and concatenated.
    """
    raw = np.ascontiguousarray(arr, dtype=dtype).tobytes()
    total_len = len(raw)
    if total_len == 0:
        header = struct.pack("<3I", 0, 0, 0)
        return base64.b64encode(header).decode("ascii")

    bs = max(int(block_size), 1)
    n_blocks = (total_len + bs - 1) // bs
    last_block_size = total_len - (n_blocks - 1) * bs

    comp_blocks: list[bytes] = []
    comp_sizes: list[int] = []
    for i in range(n_blocks):
        start = i * bs
        chunk = raw[start : start + bs]
        comp = zlib.compress(chunk, level=level)
        comp_blocks.append(comp)
        comp_sizes.append(len(comp))

    header = struct.pack(
        f"<{3 + n_blocks}I",
        n_blocks,
        bs,
        last_block_size,
        *comp_sizes,
    )
    return base64.b64encode(header).decode("ascii") + base64.b64encode(
        b"".join(comp_blocks)
    ).decode("ascii")


def _b64_chars_for_bytes(num_bytes: int) -> int:
    return ((num_bytes + 2) // 3) * 4


def decode_vtk_zlib_binary(b64_text: str, dtype: str) -> NDArray[Any]:
    """Decodes an inline base64 block produced by `_encode_vtk_zlib_binary`."""
    cleaned = "".join(b64_text.split())
    first_chars = _b64_chars_for_bytes(12)
    fixed_hdr_bytes = base64.b64decode(cleaned[:first_chars])
    n_blocks, _, _ = struct.unpack("<3I", fixed_hdr_bytes[:12])
    if n_blocks == 0:
        return np.empty(0, dtype=dtype)

    full_hdr_bytes_len = (3 + n_blocks) * 4
    full_hdr_chars = _b64_chars_for_bytes(full_hdr_bytes_len)
    hdr_bytes = base64.b64decode(cleaned[:full_hdr_chars])
    hdr_vals = struct.unpack(f"<{3 + n_blocks}I", hdr_bytes[:full_hdr_bytes_len])
    comp_sizes = hdr_vals[3:]

    body = base64.b64decode(cleaned[full_hdr_chars:])
    parts: list[bytes] = []
    offset = 0
    for csize in comp_sizes:
        parts.append(zlib.decompress(body[offset : offset + csize]))
        offset += csize
    return np.frombuffer(b"".join(parts), dtype=dtype).copy()


def _encode_data_array(
    arr: NDArray[np.generic],
    dtype: str,
    *,
    binary: bool,
    compress: bool,
) -> str:
    if not binary:
        return " ".join(
            f"{v:.7g}" if np.issubdtype(np.dtype(dtype), np.floating) else str(int(v))
            for v in np.asarray(arr).ravel()
        )
    if compress:
        return _encode_vtk_zlib_binary(arr, dtype)
    return _encode_vtk_binary(arr, dtype)


def _write_vtu_hexahedra(
    filepath: Path,
    points: NDArray[np.float64],
    connectivity: NDArray[np.int32],
    cell_data: dict[str, NDArray[np.float64]],
    *,
    binary: bool = False,
    compress: bool = True,
) -> None:
    """Writes a 3D hexahedral mesh (VTK_HEXAHEDRON = 12) in XML .vtu format (ASCII, binary, or zlib binary)."""
    n_pts = int(points.shape[0])
    n_cells = int(connectivity.shape[0])
    offsets = np.arange(8, 8 * n_cells + 1, 8, dtype=np.int32)
    cell_types = np.full(n_cells, 12, dtype=np.uint8)
    fmt = "binary" if binary else "ascii"
    use_zlib = bool(binary and compress)

    pts_str = _encode_data_array(points, "<f8", binary=binary, compress=use_zlib)
    conn_str = _encode_data_array(connectivity, "<i4", binary=binary, compress=use_zlib)
    off_str = _encode_data_array(offsets, "<i4", binary=binary, compress=use_zlib)
    typ_str = _encode_data_array(cell_types, "<u1", binary=binary, compress=use_zlib)

    if use_zlib:
        vtk_open = (
            '<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian" '
            'header_type="UInt32" compressor="vtkZLibDataCompressor">'
        )
    else:
        vtk_open = '<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">'

    lines: list[str] = [
        '<?xml version="1.0"?>',
        vtk_open,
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
        lines.append("          " + _encode_data_array(flat, "<f8", binary=binary, compress=use_zlib))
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
    compress: bool = True,
    extra_cell_data: Mapping[str, NDArray[np.float64]] | None = None,
) -> Path:
    """Exports subchannel thermal-hydraulic fields (single-phase + two-phase) to ParaView."""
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
                    f"Extra VTK field '{name}' has {flat.size} elements; expected {n_cells}."
                )
            cell_data[name] = flat

    out_path = Path(filepath)
    _write_vtu_hexahedra(
        out_path,
        points,
        conn,
        cell_data,
        binary=binary,
        compress=compress,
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
    compress: bool = True,
    extra_rod_data: Mapping[str, NDArray[np.float64]] | None = None,
) -> Path:
    """Exports fuel rods (UO2 + Zry-4) and guide tubes in 3D (.vtu) with shared vertices.

    ``material_id`` codes:
      - ``0.0``: UO2 pellet
      - ``1.0``: Zircaloy-4 cladding
      - ``2.0``: guide / instrumentation tube (annular, no heat generation)
    """
    w_dist = 0.5 * pitch if wall_distance is None else wall_distance
    n_z = int(geom.n_z)
    n_planes = n_z + 1
    n_f = int(spec.n_fuel_rings)
    n_c = int(spec.n_clad_rings)
    n_r = int(spec.n_radial)

    if guide_tube_mask is not None:
        gt_mask = np.asarray(guide_tube_mask, dtype=np.bool_).reshape(n_rods, n_rods)
    elif fstate.is_guide_tube is not None:
        gt_mask = np.asarray(fstate.is_guide_tube, dtype=np.bool_).reshape(n_rods, n_rods)
    else:
        gt_mask = np.zeros((n_rods, n_rods), dtype=np.bool_)

    r_gt_out = spec.r_clad_outer if guide_tube_diameter is None else 0.5 * float(guide_tube_diameter)
    r_gt_in = 0.90 * r_gt_out

    rf_faces = np.linspace(0.0, spec.r_fuel, n_f + 1, dtype=np.float64)
    rf_faces[0] = 1e-4 * spec.r_fuel
    rc_faces = np.linspace(
        spec.r_clad_inner, spec.r_clad_outer, n_c + 1, dtype=np.float64
    )
    # Shared radial levels preserving the physical He gap separation between pellet and cladding
    fuel_r_levels = np.concatenate([rf_faces, rc_faces])
    n_fuel_rad_pts = int(fuel_r_levels.shape[0])  # (n_f + 1) + (n_c + 1)
    gt_r_levels = np.array([r_gt_in, r_gt_out], dtype=np.float64)

    fuel_mat = np.concatenate([
        np.zeros(n_f, dtype=np.float64),
        np.ones(n_c, dtype=np.float64),
    ])

    thetas = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False, dtype=np.float64)
    cos_t = np.cos(thetas)
    sin_t = np.sin(thetas)

    n_gt = int(np.sum(gt_mask))
    n_fuel = n_rods * n_rods - n_gt
    n_cells = n_z * (n_fuel * n_r + n_gt) * n_theta
    n_pts_fuel_rod = n_planes * n_fuel_rad_pts * n_theta
    n_pts_gt_rod = n_planes * 2 * n_theta
    n_points = n_fuel * n_pts_fuel_rod + n_gt * n_pts_gt_rod

    points = np.empty((n_points, 3), dtype=np.float64)
    conn = np.empty((n_cells, 8), dtype=np.int32)

    temp_c = np.empty(n_cells, dtype=np.float64)
    mat_c = np.empty(n_cells, dtype=np.float64)
    doppler_c = np.empty(n_cells, dtype=np.float64)
    tcl_c = np.empty(n_cells, dtype=np.float64)
    tfs_c = np.empty(n_cells, dtype=np.float64)
    tfa_c = np.empty(n_cells, dtype=np.float64)
    tco_c = np.empty(n_cells, dtype=np.float64)
    htc_c = np.empty(n_cells, dtype=np.float64)
    q_c = np.empty(n_cells, dtype=np.float64)

    n_rods_tot = n_rods * n_rods
    extra_rod_2d: dict[str, NDArray[np.float64]] = {}
    extra_rod_cells: dict[str, NDArray[np.float64]] = {}
    if extra_rod_data:
        for name, raw_arr in extra_rod_data.items():
            arr = np.asarray(raw_arr, dtype=np.float64)
            if arr.shape == (n_z, n_rods_tot):
                arr_2d = np.ascontiguousarray(arr, dtype=np.float64)
            elif arr.shape == (n_z, n_rods, n_rods):
                arr_2d = np.ascontiguousarray(arr.reshape(n_z, n_rods_tot), dtype=np.float64)
            elif arr.shape == (n_rods, n_rods):
                arr_2d = np.ascontiguousarray(
                    np.broadcast_to(arr.reshape(1, n_rods_tot), (n_z, n_rods_tot)),
                    dtype=np.float64,
                )
            elif arr.shape == (n_rods_tot,):
                arr_2d = np.ascontiguousarray(
                    np.broadcast_to(arr.reshape(1, n_rods_tot), (n_z, n_rods_tot)),
                    dtype=np.float64,
                )
            else:
                raise ValueError(
                    f"Extra rod field '{name}' has shape {arr.shape}; expected "
                    f"({n_z}, {n_rods_tot}), ({n_z}, {n_rods}, {n_rods}), "
                    f"({n_rods}, {n_rods}), or ({n_rods_tot},)."
                )
            extra_rod_2d[name] = arr_2d
            extra_rod_cells[name] = np.empty(n_cells, dtype=np.float64)

    # Local offsets (n_rad, n_theta) for points
    f_dx = fuel_r_levels[:, None] * cos_t[None, :]
    f_dy = fuel_r_levels[:, None] * sin_t[None, :]
    gt_dx = gt_r_levels[:, None] * cos_t[None, :]
    gt_dy = gt_r_levels[:, None] * sin_t[None, :]
    z_arr = np.asarray(geom.z_nodes, dtype=np.float64)

    # Local template connectivity (0-based) for fuel rod and guide tube
    iz_idx = np.arange(n_z, dtype=np.int32)[:, None, None]
    th0 = np.arange(n_theta, dtype=np.int32)[None, None, :]
    th1 = ((np.arange(n_theta, dtype=np.int32) + 1) % n_theta)[None, None, :]

    ring_in = np.concatenate([
        np.arange(n_f, dtype=np.int32),
        np.arange(n_f + 1, n_f + 1 + n_c, dtype=np.int32),
    ])[None, :, None]
    ring_out = ring_in + 1
    f_stride_z = n_fuel_rad_pts * n_theta
    f_base0 = iz_idx * f_stride_z
    f_base1 = f_base0 + f_stride_z
    fuel_conn_tmpl = np.stack(
        [
            f_base0 + ring_in * n_theta + th0,
            f_base0 + ring_out * n_theta + th0,
            f_base0 + ring_out * n_theta + th1,
            f_base0 + ring_in * n_theta + th1,
            f_base1 + ring_in * n_theta + th0,
            f_base1 + ring_out * n_theta + th0,
            f_base1 + ring_out * n_theta + th1,
            f_base1 + ring_in * n_theta + th1,
        ],
        axis=-1,
    ).reshape(-1, 8)

    gt_stride_z = 2 * n_theta
    gt_iz = np.arange(n_z, dtype=np.int32)[:, None]
    gt_th0 = np.arange(n_theta, dtype=np.int32)[None, :]
    gt_th1 = ((np.arange(n_theta, dtype=np.int32) + 1) % n_theta)[None, :]
    gt_b0 = gt_iz * gt_stride_z
    gt_b1 = gt_b0 + gt_stride_z
    gt_conn_tmpl = np.stack(
        [
            gt_b0 + gt_th0,
            gt_b0 + n_theta + gt_th0,
            gt_b0 + n_theta + gt_th1,
            gt_b0 + gt_th1,
            gt_b1 + gt_th0,
            gt_b1 + n_theta + gt_th0,
            gt_b1 + n_theta + gt_th1,
            gt_b1 + gt_th1,
        ],
        axis=-1,
    ).reshape(-1, 8)

    fuel_mat_tiled = np.tile(np.repeat(fuel_mat, n_theta), n_z)
    cell_cursor = 0
    pt_cursor = 0
    for ry in range(n_rods):
        yc = w_dist + ry * pitch
        for rx in range(n_rods):
            xc = w_dist + rx * pitch
            r_id = ry * n_rods + rx

            if gt_mask[ry, rx]:
                p_sl = slice(pt_cursor, pt_cursor + n_pts_gt_rod)
                pts_view = points[p_sl].reshape(n_planes, 2, n_theta, 3)
                pts_view[:, :, :, 0] = xc + gt_dx[None, :, :]
                pts_view[:, :, :, 1] = yc + gt_dy[None, :, :]
                pts_view[:, :, :, 2] = z_arr[:, None, None]

                block = n_z * n_theta
                c_sl = slice(cell_cursor, cell_cursor + block)
                conn[c_sl] = gt_conn_tmpl + pt_cursor

                temp_c[c_sl] = np.repeat(fstate.t_clad_outer[:, r_id], n_theta)
                mat_c[c_sl] = 2.0
                doppler_c[c_sl] = np.repeat(fstate.t_fuel_doppler[:, r_id], n_theta)
                tcl_c[c_sl] = np.repeat(fstate.t_fuel_centerline[:, r_id], n_theta)
                tfs_c[c_sl] = np.repeat(fstate.t_fuel_surface[:, r_id], n_theta)
                tfa_c[c_sl] = np.repeat(fstate.t_fuel_avg[:, r_id], n_theta)
                tco_c[c_sl] = np.repeat(fstate.t_clad_outer[:, r_id], n_theta)
                htc_c[c_sl] = np.repeat(fstate.htc[:, r_id], n_theta)
                q_c[c_sl] = 0.0
                for ename, arr_2d in extra_rod_2d.items():
                    extra_rod_cells[ename][c_sl] = np.repeat(arr_2d[:, r_id], n_theta)

                pt_cursor += n_pts_gt_rod
                cell_cursor += block
            else:
                p_sl = slice(pt_cursor, pt_cursor + n_pts_fuel_rod)
                pts_view = points[p_sl].reshape(n_planes, n_fuel_rad_pts, n_theta, 3)
                pts_view[:, :, :, 0] = xc + f_dx[None, :, :]
                pts_view[:, :, :, 1] = yc + f_dy[None, :, :]
                pts_view[:, :, :, 2] = z_arr[:, None, None]

                block = n_z * n_r * n_theta
                c_sl = slice(cell_cursor, cell_cursor + block)
                conn[c_sl] = fuel_conn_tmpl + pt_cursor

                temp_c[c_sl] = np.repeat(fstate.t_radial[:, r_id, :], n_theta, axis=1).ravel()
                mat_c[c_sl] = fuel_mat_tiled
                doppler_c[c_sl] = np.repeat(fstate.t_fuel_doppler[:, r_id], n_r * n_theta)
                tcl_c[c_sl] = np.repeat(fstate.t_fuel_centerline[:, r_id], n_r * n_theta)
                tfs_c[c_sl] = np.repeat(fstate.t_fuel_surface[:, r_id], n_r * n_theta)
                tfa_c[c_sl] = np.repeat(fstate.t_fuel_avg[:, r_id], n_r * n_theta)
                tco_c[c_sl] = np.repeat(fstate.t_clad_outer[:, r_id], n_r * n_theta)
                htc_c[c_sl] = np.repeat(fstate.htc[:, r_id], n_r * n_theta)
                q_c[c_sl] = np.repeat(fstate.linear_power[:, r_id], n_r * n_theta)
                for ename, arr_2d in extra_rod_2d.items():
                    extra_rod_cells[ename][c_sl] = np.repeat(arr_2d[:, r_id], n_r * n_theta)

                pt_cursor += n_pts_fuel_rod
                cell_cursor += block

    rod_cell_data: dict[str, NDArray[np.float64]] = {
        "temperature_K": temp_c,
        "material_id": mat_c,
        "t_fuel_doppler_K": doppler_c,
        "t_fuel_centerline_K": tcl_c,
        "t_fuel_surface_K": tfs_c,
        "t_fuel_avg_K": tfa_c,
        "t_clad_outer_K": tco_c,
        "htc_W_m2K": htc_c,
        "linear_power_W_m": q_c,
    }
    rod_cell_data.update(extra_rod_cells)

    out_path = Path(filepath)
    _write_vtu_hexahedra(
        out_path,
        points,
        conn,
        rod_cell_data,
        binary=binary,
        compress=compress,
    )
    return out_path


def export_core_vtu(
    filepath: str | Path,
    core_model: CoreModel,
    state: SubchannelState,
    *,
    binary: bool = True,
    compress: bool = True,
    extra_cell_data: Mapping[str, NDArray[np.float64]] | None = None,
) -> Path:
    """Exports a multi-scale core (Lumped, Zooming, or Full-Core + bypass) in 3D `.vtu`.

    Uses the actual 2D channel boundaries ``core_model.channel_bounds`` (rectangles of
    arbitrary size) extruded along ``z_nodes``, with vectorized binary base64 writing
    (zero external dependencies, scalable to >10^5 cells).
    """
    geom = core_model.geometry
    n_z = geom.n_z
    n_ch = geom.n_ch
    n_planes = n_z + 1
    bounds = core_model.channel_bounds  # (n_ch, 4) -> x0, y0, x1, y1

    # 4 corner vertices (x, y) per subchannel extruded over n_z + 1 axial planes
    # Point layout: (n_ch, n_planes, 4, 3) -> shape (n_ch * n_planes * 4, 3)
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

    # Vectorized connectivity (n_z, n_ch, 8) -> (n_z * n_ch, 8)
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

    # Per-channel fields replicated axially (n_z, n_ch)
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
    if extra_cell_data:
        expected_n = n_z * n_ch
        for name, raw_arr in extra_cell_data.items():
            arr_f = np.ascontiguousarray(np.asarray(raw_arr, dtype=np.float64)).ravel()
            if arr_f.size != expected_n:
                raise ValueError(
                    f"extra_cell_data['{name}'] size {arr_f.size} does not match n_z*n_ch={expected_n}."
                )
            cell_data[str(name)] = arr_f

    out_path = Path(filepath)
    _write_vtu_hexahedra(out_path, points, conn, cell_data, binary=binary, compress=compress)
    return out_path


def export_pvd_collection(
    entries: Sequence[tuple[float, str | Path]],
    out_path: str | Path,
) -> Path:
    """Exports a ParaView `.pvd` time collection index referencing decimated `.vtu` files."""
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
    """Exports a VTK MultiBlock `.vtm` dataset to open subchannels + rods together in ParaView."""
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


def export_distributed_pvtu(
    filepath: str | Path,
    geom: SubchannelGeometry,
    state: SubchannelState,
    owned_channels: NDArray[np.int32],
    rank: int,
    n_ranks: int,
    *,
    core_model: CoreModel | None = None,
    n_rods: int | None = None,
    pitch: float | None = None,
    wall_distance: float | None = None,
    binary: bool = True,
    compress: bool = True,
    write_master_pvtu: bool = True,
    nonempty_ranks: Sequence[int] | None = None,
) -> tuple[Path, Path | None]:
    """Export per-rank `.vtu` subdomain piece and ParaView master `.pvtu` descriptor.

    Each MPI rank writes only its owned subchannels (`owned_channels`) into
    `<stem>_rank<r:04d>.vtu` (with an added `mpi_rank` cell field), while Rank 0
    writes `<stem>.pvtu` referencing all non-empty rank pieces.
    """
    pvtu_path = Path(filepath)
    if pvtu_path.suffix.lower() != ".pvtu":
        pvtu_path = pvtu_path.with_suffix(".pvtu")
    pvtu_path.parent.mkdir(parents=True, exist_ok=True)

    owned = np.ascontiguousarray(owned_channels, dtype=np.int32)
    n_z = geom.n_z
    n_planes = n_z + 1
    n_own = int(owned.shape[0])

    # Build 2D channel bounds (x0, y0, x1, y1) for owned channels
    if core_model is not None:
        bounds_own = core_model.channel_bounds[owned]
    elif n_rods is not None and pitch is not None:
        n_side = int(n_rods) + 1
        wd = float(wall_distance) if wall_distance is not None else 0.5 * float(pitch)
        x_edges = np.empty(n_side + 1, dtype=np.float64)
        x_edges[0] = -wd
        for k in range(1, n_side):
            x_edges[k] = (k - 0.5) * float(pitch)
        x_edges[n_side] = (n_rods - 1) * float(pitch) + wd
        y_edges = x_edges.copy()
        bounds_own = np.empty((n_own, 4), dtype=np.float64)
        for loc_i, gid_int in enumerate(owned):
            gid = int(gid_int)
            cy = gid // n_side
            cx = gid % n_side
            bounds_own[loc_i, 0] = x_edges[cx]
            bounds_own[loc_i, 1] = y_edges[cy]
            bounds_own[loc_i, 2] = x_edges[cx + 1]
            bounds_own[loc_i, 3] = y_edges[cy + 1]
    else:
        # Fallback unit grid layout for generic graphs
        side = max(int(math.ceil(math.sqrt(max(geom.n_ch, 1)))), 1)
        dh_nom = float(np.mean(geom.dh)) if geom.dh.size > 0 else 0.012
        bounds_own = np.empty((n_own, 4), dtype=np.float64)
        for loc_i, gid_int in enumerate(owned):
            gid = int(gid_int)
            cy = gid // side
            cx = gid % side
            bounds_own[loc_i, 0] = cx * dh_nom
            bounds_own[loc_i, 1] = cy * dh_nom
            bounds_own[loc_i, 2] = (cx + 1) * dh_nom
            bounds_own[loc_i, 3] = (cy + 1) * dh_nom

    piece_path: Path | None = None
    field_names: list[str] = [
        "temperature_K",
        "enthalpy_J_kg",
        "density_kg_m3",
        "pressure_Pa",
        "mass_flux_kg_m2s",
        "linear_power_W_m",
        "void_fraction",
        "dnbr",
        "axial_velocity_m_s",
        "pressure_drop_total_Pa",
        "mpi_rank",
    ]

    if n_own > 0:
        x0 = bounds_own[:, 0]
        y0 = bounds_own[:, 1]
        x1 = bounds_own[:, 2]
        y1 = bounds_own[:, 3]
        corners_xy = np.stack(
            [
                np.column_stack([x0, y0]),
                np.column_stack([x1, y0]),
                np.column_stack([x1, y1]),
                np.column_stack([x0, y1]),
            ],
            axis=1,
        )
        pts = np.empty((n_own, n_planes, 4, 3), dtype=np.float64)
        pts[:, :, :, 0] = corners_xy[:, None, :, 0]
        pts[:, :, :, 1] = corners_xy[:, None, :, 1]
        pts[:, :, :, 2] = geom.z_nodes[None, :, None]
        points = pts.reshape(-1, 3)

        ch_idx = np.arange(n_own, dtype=np.int32)[None, :]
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

        def _mid_own(arr: NDArray[np.float64]) -> NDArray[np.float64]:
            sub = arr[:, owned]
            return np.ascontiguousarray(0.5 * (sub[:-1, :] + sub[1:, :]), dtype=np.float64).ravel()

        m_mid = 0.5 * (state.mass_flow[:-1, owned] + state.mass_flow[1:, owned])
        gflux = (m_mid / geom.area[None, owned]).ravel()
        dnbr_sub = state.dnbr[:, owned]
        dnbr_clean = np.where(np.isfinite(dnbr_sub), np.minimum(dnbr_sub, 20.0), 20.0).ravel()

        cell_data: dict[str, NDArray[np.float64]] = {
            "temperature_K": _mid_own(state.temperature),
            "enthalpy_J_kg": _mid_own(state.enthalpy),
            "density_kg_m3": _mid_own(state.density),
            "pressure_Pa": _mid_own(state.pressure),
            "mass_flux_kg_m2s": gflux,
            "linear_power_W_m": np.ascontiguousarray(state.linear_power[:, owned], dtype=np.float64).ravel(),
            "void_fraction": _mid_own(state.void_fraction),
            "dnbr": dnbr_clean,
            "axial_velocity_m_s": _mid_own(state.axial_velocity),
            "pressure_drop_total_Pa": _mid_own(state.pressure_drop_total),
            "mpi_rank": np.full(n_z * n_own, float(rank), dtype=np.float64),
        }
        piece_path = pvtu_path.with_name(f"{pvtu_path.stem}_rank{int(rank):04d}.vtu")
        _write_vtu_hexahedra(piece_path, points, conn, cell_data, binary=binary, compress=compress)

    if write_master_pvtu:
        ranks_to_list = (
            [int(r) for r in nonempty_ranks]
            if nonempty_ranks is not None
            else list(range(max(int(n_ranks), 1)))
        )
        lines = [
            '<?xml version="1.0"?>',
            '<VTKFile type="PUnstructuredGrid" version="0.1" byte_order="LittleEndian">',
            '  <PUnstructuredGrid GhostLevel="0">',
            "    <PPoints>",
            '      <PDataArray type="Float64" NumberOfComponents="3"/>',
            "    </PPoints>",
            "    <PCellData>",
        ]
        for fname in field_names:
            lines.append(f'      <PDataArray type="Float64" Name={quoteattr(fname)}/>')
        lines.append("    </PCellData>")
        for r_id in ranks_to_list:
            pname = f"{pvtu_path.stem}_rank{r_id:04d}.vtu"
            lines.append(f"    <Piece Source={quoteattr(pname)}/>")
        lines.extend(["  </PUnstructuredGrid>", "</VTKFile>", ""])
        pvtu_path.write_text("\n".join(lines), encoding="utf-8")

    return pvtu_path, piece_path
