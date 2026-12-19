from __future__ import annotations

import threading
import warnings

import numpy as np
from numba import njit, prange
from numpy.typing import NDArray
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import MatrixRankWarning, splu, spsolve

from pysubchannel.backends.base import SimulationCancelledError


@njit(cache=True)
def build_graph_coloring_kernel(
    n_ch: int,
    gap_from: np.ndarray,
    gap_to: np.ndarray,
    ch_gap_ptr: np.ndarray,
    ch_gap_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Coloração gulosa determinística do grafo lateral para Gauss-Seidel paralelo sem races.

    Retorna `(color_ptr, color_nodes)` em CSR: todos os subcanais dentro da mesma cor são
    mutuamente não-adjacentes e podem ser atualizados em paralelo com `prange`.
    """
    colors = np.full(n_ch, -1, dtype=np.int32)
    max_deg = 0
    for i in range(n_ch):
        deg = ch_gap_ptr[i + 1] - ch_gap_ptr[i]
        if deg > max_deg:
            max_deg = deg

    max_colors = max_deg + 2
    used = np.full(max_colors, -1, dtype=np.int32)
    n_colors = 0

    for i in range(n_ch):
        for idx in range(ch_gap_ptr[i], ch_gap_ptr[i + 1]):
            g = ch_gap_indices[idx]
            ii = gap_from[g]
            jj = gap_to[g]
            nb = jj if i == ii else ii
            c_nb = colors[nb]
            if c_nb >= 0:
                used[c_nb] = i
        c = 0
        while c < max_colors and used[c] == i:
            c += 1
        colors[i] = c
        if c + 1 > n_colors:
            n_colors = c + 1

    counts = np.zeros(n_colors, dtype=np.int32)
    for i in range(n_ch):
        counts[colors[i]] += 1

    color_ptr = np.zeros(n_colors + 1, dtype=np.int32)
    for c in range(n_colors):
        color_ptr[c + 1] = color_ptr[c] + counts[c]

    cursor = color_ptr.copy()
    color_nodes = np.empty(n_ch, dtype=np.int32)
    for i in range(n_ch):
        c = colors[i]
        color_nodes[cursor[c]] = i
        cursor[c] += 1

    return color_ptr, color_nodes


@njit(cache=True)
def build_auto_coarse_groups_kernel(
    n_ch: int,
    gap_from: np.ndarray,
    gap_to: np.ndarray,
    ch_gap_ptr: np.ndarray,
    ch_gap_indices: np.ndarray,
    target_size: int = 24,
) -> tuple[np.ndarray, int]:
    """Agregação BFS determinística do grafo lateral para o espaço grosso de 2 níveis."""
    group = np.full(n_ch, -1, dtype=np.int32)
    queue = np.empty(n_ch, dtype=np.int32)
    g_id = 0

    for seed in range(n_ch):
        if group[seed] >= 0:
            continue
        group[seed] = g_id
        head = 0
        tail = 0
        queue[tail] = seed
        tail += 1
        count = 1

        while head < tail and count < target_size:
            u = queue[head]
            head += 1
            for idx in range(ch_gap_ptr[u], ch_gap_ptr[u + 1]):
                g = ch_gap_indices[idx]
                ii = gap_from[g]
                jj = gap_to[g]
                nb = jj if u == ii else ii
                if group[nb] < 0:
                    group[nb] = g_id
                    queue[tail] = nb
                    tail += 1
                    count += 1
                    if count >= target_size:
                        break
        g_id += 1

    return group, g_id


def build_coarse_topology(
    n_ch: int,
    gap_from: NDArray[np.int32],
    gap_to: NDArray[np.int32],
    ch_gap_ptr: NDArray[np.int32],
    ch_gap_indices: NDArray[np.int32],
    coarse_group: NDArray[np.int32],
) -> tuple[NDArray[np.int32], int, NDArray[np.int32], NDArray[np.int32], NDArray[np.int32]]:
    """Prepara índices de grupo grosso e conectividade inter-grupos (uma vez por execução)."""
    if coarse_group.size == n_ch and n_ch > 0:
        uniq, inv = np.unique(coarse_group, return_inverse=True)
        grp = np.ascontiguousarray(inv, dtype=np.int32)
        n_grp = int(uniq.shape[0])
    else:
        target = 24 if n_ch >= 64 else max(4, n_ch // 4)
        grp, n_grp = build_auto_coarse_groups_kernel(
            n_ch, gap_from, gap_to, ch_gap_ptr, ch_gap_indices, target
        )

    n_gap = int(gap_from.shape[0])
    gap_to_cgap = np.full(n_gap, -1, dtype=np.int32)
    edge_map: dict[tuple[int, int], int] = {}
    c_from_list: list[int] = []
    c_to_list: list[int] = []

    if n_gap > 0 and n_grp > 1:
        g_from_grp = grp[gap_from]
        g_to_grp = grp[gap_to]
        inter_idx = np.flatnonzero(g_from_grp != g_to_grp)
        for g_int in inter_idx:
            g = int(g_int)
            a = int(g_from_grp[g])
            b = int(g_to_grp[g])
            if a > b:
                a, b = b, a
            key = (a, b)
            cg = edge_map.get(key)
            if cg is None:
                cg = len(c_from_list)
                edge_map[key] = cg
                c_from_list.append(a)
                c_to_list.append(b)
            gap_to_cgap[g] = cg

    c_from = np.asarray(c_from_list, dtype=np.int32)
    c_to = np.asarray(c_to_list, dtype=np.int32)
    return grp, n_grp, c_from, c_to, gap_to_cgap


_EMPTY_2D = np.empty((0, 0), dtype=np.float64)


@njit(cache=True)
def assemble_pressure_correction_coo_transient(
    dz: np.ndarray,
    gap_from: np.ndarray,
    gap_to: np.ndarray,
    ch_gap_ptr: np.ndarray,
    ch_gap_indices: np.ndarray,
    ch_gap_sign: np.ndarray,
    mass_flow: np.ndarray,
    cross_flow: np.ndarray,
    d_ax: np.ndarray,
    d_lat: np.ndarray,
    use_plenum: bool,
    d_in: np.ndarray,
    m_tot_target: float,
    mass_accum: np.ndarray,
    d_comp: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Monta matriz esparsa SPD (COO) de P' com acumulação temporal e compressibilidade opcionais."""
    n_z = dz.shape[0]
    n_ch = ch_gap_ptr.shape[0] - 1
    n_gap = gap_from.shape[0]
    n_grid = n_z * n_ch
    n_unknowns = n_grid + (1 if use_plenum else 0)
    has_mass_acc = mass_accum.shape[0] == n_z
    has_d_comp = d_comp.shape[0] == n_z

    extra_nnz = (2 * n_ch + 1) if use_plenum else 0
    max_nnz = n_grid * 3 + n_z * (2 * n_gap) + extra_nnz
    rows = np.empty(max_nnz, dtype=np.int32)
    cols = np.empty(max_nnz, dtype=np.int32)
    vals = np.empty(max_nnz, dtype=np.float64)
    rhs = np.zeros(n_unknowns, dtype=np.float64)

    nnz = 0
    plenum_idx = n_grid
    plenum_diag = 0.0
    m0_sum = 0.0

    for n in range(n_z):
        dzn = dz[n]
        for i in range(n_ch):
            row = n * n_ch + i
            diag = d_comp[n, i] if has_d_comp else 0.0

            c_up = d_ax[n, i]
            diag += c_up
            if n + 1 < n_z and c_up != 0.0:
                rows[nnz] = row
                cols[nnz] = (n + 1) * n_ch + i
                vals[nnz] = -c_up
                nnz += 1

            if n > 0:
                c_dn = d_ax[n - 1, i]
                diag += c_dn
                if c_dn != 0.0:
                    rows[nnz] = row
                    cols[nnz] = (n - 1) * n_ch + i
                    vals[nnz] = -c_dn
                    nnz += 1
            elif use_plenum:
                m0_sum += mass_flow[0, i]
                cin = d_in[i]
                if cin > 0.0:
                    diag += cin
                    plenum_diag += cin
                    rows[nnz] = row
                    cols[nnz] = plenum_idx
                    vals[nnz] = -cin
                    nnz += 1
                    rows[nnz] = plenum_idx
                    cols[nnz] = row
                    vals[nnz] = -cin
                    nnz += 1

            net_lat = 0.0
            for idx in range(ch_gap_ptr[i], ch_gap_ptr[i + 1]):
                g = ch_gap_indices[idx]
                s = ch_gap_sign[idx]
                ii = gap_from[g]
                jj = gap_to[g]
                nb = jj if i == ii else ii

                c_lat = dzn * d_lat[n, g]
                diag += c_lat
                rows[nnz] = row
                cols[nnz] = n * n_ch + nb
                vals[nnz] = -c_lat
                nnz += 1

                net_lat += s * cross_flow[n + 1, g]

            rows[nnz] = row
            cols[nnz] = row
            vals[nnz] = diag
            nnz += 1

            acc_val = mass_accum[n, i] if has_mass_acc else 0.0
            rhs[row] = mass_flow[n, i] - mass_flow[n + 1, i] - dzn * net_lat - acc_val

    if use_plenum:
        rows[nnz] = plenum_idx
        cols[nnz] = plenum_idx
        vals[nnz] = plenum_diag
        nnz += 1
        rhs[plenum_idx] = m_tot_target - m0_sum

    return rows[:nnz], cols[:nnz], vals[:nnz], rhs


@njit(cache=True)
def solve_pressure_correction_pcg_ssor_transient_kernel(
    dz: np.ndarray,
    gap_from: np.ndarray,
    gap_to: np.ndarray,
    ch_gap_ptr: np.ndarray,
    ch_gap_indices: np.ndarray,
    ch_gap_sign: np.ndarray,
    mass_flow: np.ndarray,
    cross_flow: np.ndarray,
    d_ax: np.ndarray,
    d_lat: np.ndarray,
    use_plenum: bool,
    d_in: np.ndarray,
    m_tot_target: float,
    mass_accum: np.ndarray,
    d_comp: np.ndarray,
    tol_rel: float = 1e-12,
    max_iter: int = 600,
    omega: float = 1.45,
) -> tuple[np.ndarray, float, bool]:
    """PCG matrix-free com SSOR 3D suportando acumulação temporal e compressibilidade."""
    n_z = dz.shape[0]
    n_ch = ch_gap_ptr.shape[0] - 1
    n_gap = gap_from.shape[0]
    has_mass_acc = mass_accum.shape[0] == n_z
    has_d_comp = d_comp.shape[0] == n_z

    b = np.empty((n_z, n_ch), dtype=np.float64)
    diag = np.zeros((n_z, n_ch), dtype=np.float64)

    plenum_diag = 0.0
    m0_sum = 0.0
    for n in range(n_z):
        dzn = dz[n]
        for i in range(n_ch):
            d_val = d_ax[n, i] + (d_ax[n - 1, i] if n > 0 else 0.0)
            if has_d_comp:
                d_val += d_comp[n, i]
            if n == 0 and use_plenum:
                d_val += d_in[i]
                plenum_diag += d_in[i]
                m0_sum += mass_flow[0, i]
            net_lat = 0.0
            for idx in range(ch_gap_ptr[i], ch_gap_ptr[i + 1]):
                g = ch_gap_indices[idx]
                s = ch_gap_sign[idx]
                net_lat += s * cross_flow[n + 1, g]
                d_val += dzn * d_lat[n, g]
            acc_val = mass_accum[n, i] if has_mass_acc else 0.0
            b[n, i] = mass_flow[n, i] - mass_flow[n + 1, i] - dzn * net_lat - acc_val
            diag[n, i] = d_val

    b_pl = (m_tot_target - m0_sum) if use_plenum else 0.0
    inv_pl_diag = (1.0 / plenum_diag) if (use_plenum and plenum_diag > 1e-30) else 0.0

    b_norm2 = b_pl * b_pl
    for n in range(n_z):
        for i in range(n_ch):
            b_norm2 += b[n, i] * b[n, i]

    x = np.zeros((n_z, n_ch), dtype=np.float64)
    x_pl = 0.0
    if b_norm2 <= 1e-60:
        return x.ravel(), 0.0, True

    inv_diag = 1.0 / diag
    r = b.copy()
    r_pl = b_pl
    z = np.empty((n_z, n_ch), dtype=np.float64)
    p = np.empty((n_z, n_ch), dtype=np.float64)
    ap = np.empty((n_z, n_ch), dtype=np.float64)

    for n in range(n_z):
        dzn = dz[n]
        for i in range(n_ch):
            s_lo = d_ax[n - 1, i] * z[n - 1, i] if n > 0 else 0.0
            for idx in range(ch_gap_ptr[i], ch_gap_ptr[i + 1]):
                g = ch_gap_indices[idx]
                if ch_gap_sign[idx] < 0:
                    s_lo += dzn * d_lat[n, g] * z[n, gap_from[g]]
            z[n, i] = (r[n, i] + omega * s_lo) * inv_diag[n, i]

    z_pl = 0.0
    if use_plenum:
        s_pl_lo = 0.0
        for i in range(n_ch):
            s_pl_lo += d_in[i] * z[0, i]
        z_pl = (r_pl + omega * s_pl_lo) * inv_pl_diag

    rz = (r_pl * z_pl) if use_plenum else 0.0
    p_pl = z_pl
    for n in range(n_z - 1, -1, -1):
        dzn = dz[n]
        for i in range(n_ch - 1, -1, -1):
            s_hi = d_ax[n, i] * z[n + 1, i] if n + 1 < n_z else 0.0
            if n == 0 and use_plenum:
                s_hi += d_in[i] * z_pl
            for idx in range(ch_gap_ptr[i], ch_gap_ptr[i + 1]):
                g = ch_gap_indices[idx]
                if ch_gap_sign[idx] > 0:
                    s_hi += dzn * d_lat[n, g] * z[n, gap_to[g]]
            z[n, i] = z[n, i] + omega * s_hi * inv_diag[n, i]
            p[n, i] = z[n, i]
            rz += r[n, i] * z[n, i]

    tol2 = tol_rel * tol_rel * b_norm2

    for _ in range(max_iter):
        ap_pl = 0.0
        for n in range(n_z):
            dzn = dz[n]
            for i in range(n_ch):
                val = d_ax[n, i] * p[n, i]
                if has_d_comp:
                    val += d_comp[n, i] * p[n, i]
                if n + 1 < n_z:
                    val -= d_ax[n, i] * p[n + 1, i]
                if n > 0:
                    val += d_ax[n - 1, i] * (p[n, i] - p[n - 1, i])
                if n == 0 and use_plenum:
                    val += d_in[i] * (p[0, i] - p_pl)
                    ap_pl += d_in[i] * (p_pl - p[0, i])
                ap[n, i] = val
            for g in range(n_gap):
                ii = gap_from[g]
                jj = gap_to[g]
                flux = dzn * d_lat[n, g] * (p[n, ii] - p[n, jj])
                ap[n, ii] += flux
                ap[n, jj] -= flux

        p_ap = (p_pl * ap_pl) if use_plenum else 0.0
        for n in range(n_z):
            for i in range(n_ch):
                p_ap += p[n, i] * ap[n, i]
        if p_ap <= 1e-60:
            break

        alpha = rz / p_ap
        r_norm2 = 0.0
        if use_plenum:
            x_pl += alpha * p_pl
            r_pl -= alpha * ap_pl
            r_norm2 += r_pl * r_pl
        for n in range(n_z):
            for i in range(n_ch):
                x[n, i] += alpha * p[n, i]
                rn = r[n, i] - alpha * ap[n, i]
                r[n, i] = rn
                r_norm2 += rn * rn

        if r_norm2 <= tol2:
            return x.ravel(), x_pl, True

        for n in range(n_z):
            dzn = dz[n]
            for i in range(n_ch):
                s_lo = d_ax[n - 1, i] * z[n - 1, i] if n > 0 else 0.0
                for idx in range(ch_gap_ptr[i], ch_gap_ptr[i + 1]):
                    g = ch_gap_indices[idx]
                    if ch_gap_sign[idx] < 0:
                        s_lo += dzn * d_lat[n, g] * z[n, gap_from[g]]
                z[n, i] = (r[n, i] + omega * s_lo) * inv_diag[n, i]

        if use_plenum:
            s_pl_lo = 0.0
            for i in range(n_ch):
                s_pl_lo += d_in[i] * z[0, i]
            z_pl = (r_pl + omega * s_pl_lo) * inv_pl_diag

        rz_new = (r_pl * z_pl) if use_plenum else 0.0
        for n in range(n_z - 1, -1, -1):
            dzn = dz[n]
            for i in range(n_ch - 1, -1, -1):
                s_hi = d_ax[n, i] * z[n + 1, i] if n + 1 < n_z else 0.0
                if n == 0 and use_plenum:
                    s_hi += d_in[i] * z_pl
                for idx in range(ch_gap_ptr[i], ch_gap_ptr[i + 1]):
                    g = ch_gap_indices[idx]
                    if ch_gap_sign[idx] > 0:
                        s_hi += dzn * d_lat[n, g] * z[n, gap_to[g]]
                z[n, i] = z[n, i] + omega * s_hi * inv_diag[n, i]
                rz_new += r[n, i] * z[n, i]

        if rz <= 1e-60:
            break
        beta = rz_new / rz
        if use_plenum:
            p_pl = z_pl + beta * p_pl
        for n in range(n_z):
            for i in range(n_ch):
                p[n, i] = z[n, i] + beta * p[n, i]
        rz = rz_new

    return x.ravel(), x_pl, False


@njit(cache=True)
def assemble_pressure_correction_coo(
    dz: np.ndarray,
    gap_from: np.ndarray,
    gap_to: np.ndarray,
    ch_gap_ptr: np.ndarray,
    ch_gap_indices: np.ndarray,
    ch_gap_sign: np.ndarray,
    mass_flow: np.ndarray,
    cross_flow: np.ndarray,
    d_ax: np.ndarray,
    d_lat: np.ndarray,
    use_plenum: bool,
    d_in: np.ndarray,
    m_tot_target: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Monta matriz esparsa exatamente SPD (COO) de correção de pressão P' (+ pleno opcional)."""
    n_z = dz.shape[0]
    n_ch = ch_gap_ptr.shape[0] - 1
    n_gap = gap_from.shape[0]
    n_grid = n_z * n_ch
    n_unknowns = n_grid + (1 if use_plenum else 0)

    extra_nnz = (2 * n_ch + 1) if use_plenum else 0
    max_nnz = n_grid * 3 + n_z * (2 * n_gap) + extra_nnz
    rows = np.empty(max_nnz, dtype=np.int32)
    cols = np.empty(max_nnz, dtype=np.int32)
    vals = np.empty(max_nnz, dtype=np.float64)
    rhs = np.zeros(n_unknowns, dtype=np.float64)

    nnz = 0
    plenum_idx = n_grid
    plenum_diag = 0.0
    m0_sum = 0.0

    for n in range(n_z):
        dzn = dz[n]
        for i in range(n_ch):
            row = n * n_ch + i
            diag = 0.0

            c_up = d_ax[n, i]
            diag += c_up
            if n + 1 < n_z and c_up != 0.0:
                rows[nnz] = row
                cols[nnz] = (n + 1) * n_ch + i
                vals[nnz] = -c_up
                nnz += 1

            if n > 0:
                c_dn = d_ax[n - 1, i]
                diag += c_dn
                if c_dn != 0.0:
                    rows[nnz] = row
                    cols[nnz] = (n - 1) * n_ch + i
                    vals[nnz] = -c_dn
                    nnz += 1
            elif use_plenum:
                m0_sum += mass_flow[0, i]
                cin = d_in[i]
                if cin > 0.0:
                    diag += cin
                    plenum_diag += cin
                    rows[nnz] = row
                    cols[nnz] = plenum_idx
                    vals[nnz] = -cin
                    nnz += 1
                    rows[nnz] = plenum_idx
                    cols[nnz] = row
                    vals[nnz] = -cin
                    nnz += 1

            net_lat = 0.0
            for idx in range(ch_gap_ptr[i], ch_gap_ptr[i + 1]):
                g = ch_gap_indices[idx]
                s = ch_gap_sign[idx]
                ii = gap_from[g]
                jj = gap_to[g]
                nb = jj if i == ii else ii

                c_lat = dzn * d_lat[n, g]
                diag += c_lat
                rows[nnz] = row
                cols[nnz] = n * n_ch + nb
                vals[nnz] = -c_lat
                nnz += 1

                net_lat += s * cross_flow[n + 1, g]

            rows[nnz] = row
            cols[nnz] = row
            vals[nnz] = diag
            nnz += 1

            rhs[row] = mass_flow[n, i] - mass_flow[n + 1, i] - dzn * net_lat

    if use_plenum:
        rows[nnz] = plenum_idx
        cols[nnz] = plenum_idx
        vals[nnz] = plenum_diag
        nnz += 1
        rhs[plenum_idx] = m_tot_target - m0_sum

    return rows[:nnz], cols[:nnz], vals[:nnz], rhs


@njit(cache=True)
def solve_pressure_correction_pcg_ssor_kernel(
    dz: np.ndarray,
    gap_from: np.ndarray,
    gap_to: np.ndarray,
    ch_gap_ptr: np.ndarray,
    ch_gap_indices: np.ndarray,
    ch_gap_sign: np.ndarray,
    mass_flow: np.ndarray,
    cross_flow: np.ndarray,
    d_ax: np.ndarray,
    d_lat: np.ndarray,
    use_plenum: bool,
    d_in: np.ndarray,
    m_tot_target: float,
    tol_rel: float = 1e-12,
    max_iter: int = 600,
    omega: float = 1.45,
) -> tuple[np.ndarray, float, bool]:
    """PCG matrix-free com pré-condicionador 3D SSOR (com suporte opcional a pleno uniforme)."""
    n_z = dz.shape[0]
    n_ch = ch_gap_ptr.shape[0] - 1
    n_gap = gap_from.shape[0]

    b = np.empty((n_z, n_ch), dtype=np.float64)
    diag = np.zeros((n_z, n_ch), dtype=np.float64)

    plenum_diag = 0.0
    m0_sum = 0.0
    for n in range(n_z):
        dzn = dz[n]
        for i in range(n_ch):
            d_val = d_ax[n, i] + (d_ax[n - 1, i] if n > 0 else 0.0)
            if n == 0 and use_plenum:
                d_val += d_in[i]
                plenum_diag += d_in[i]
                m0_sum += mass_flow[0, i]
            net_lat = 0.0
            for idx in range(ch_gap_ptr[i], ch_gap_ptr[i + 1]):
                g = ch_gap_indices[idx]
                s = ch_gap_sign[idx]
                net_lat += s * cross_flow[n + 1, g]
                d_val += dzn * d_lat[n, g]
            b[n, i] = mass_flow[n, i] - mass_flow[n + 1, i] - dzn * net_lat
            diag[n, i] = d_val

    b_pl = (m_tot_target - m0_sum) if use_plenum else 0.0
    inv_pl_diag = (1.0 / plenum_diag) if (use_plenum and plenum_diag > 1e-30) else 0.0

    b_norm2 = b_pl * b_pl
    for n in range(n_z):
        for i in range(n_ch):
            b_norm2 += b[n, i] * b[n, i]

    x = np.zeros((n_z, n_ch), dtype=np.float64)
    x_pl = 0.0
    if b_norm2 <= 1e-60:
        return x.ravel(), 0.0, True

    inv_diag = 1.0 / diag
    r = b.copy()
    r_pl = b_pl
    z = np.empty((n_z, n_ch), dtype=np.float64)
    p = np.empty((n_z, n_ch), dtype=np.float64)
    ap = np.empty((n_z, n_ch), dtype=np.float64)

    # Passo SSOR inicial
    for n in range(n_z):
        dzn = dz[n]
        for i in range(n_ch):
            s_lo = d_ax[n - 1, i] * z[n - 1, i] if n > 0 else 0.0
            for idx in range(ch_gap_ptr[i], ch_gap_ptr[i + 1]):
                g = ch_gap_indices[idx]
                if ch_gap_sign[idx] < 0:
                    s_lo += dzn * d_lat[n, g] * z[n, gap_from[g]]
            z[n, i] = (r[n, i] + omega * s_lo) * inv_diag[n, i]

    z_pl = 0.0
    if use_plenum:
        s_pl_lo = 0.0
        for i in range(n_ch):
            s_pl_lo += d_in[i] * z[0, i]
        z_pl = (r_pl + omega * s_pl_lo) * inv_pl_diag

    rz = (r_pl * z_pl) if use_plenum else 0.0
    p_pl = z_pl
    for n in range(n_z - 1, -1, -1):
        dzn = dz[n]
        for i in range(n_ch - 1, -1, -1):
            s_hi = d_ax[n, i] * z[n + 1, i] if n + 1 < n_z else 0.0
            if n == 0 and use_plenum:
                s_hi += d_in[i] * z_pl
            for idx in range(ch_gap_ptr[i], ch_gap_ptr[i + 1]):
                g = ch_gap_indices[idx]
                if ch_gap_sign[idx] > 0:
                    s_hi += dzn * d_lat[n, g] * z[n, gap_to[g]]
            z[n, i] = z[n, i] + omega * s_hi * inv_diag[n, i]
            p[n, i] = z[n, i]
            rz += r[n, i] * z[n, i]

    tol2 = tol_rel * tol_rel * b_norm2

    for _ in range(max_iter):
        ap_pl = 0.0
        for n in range(n_z):
            dzn = dz[n]
            for i in range(n_ch):
                val = d_ax[n, i] * p[n, i]
                if n + 1 < n_z:
                    val -= d_ax[n, i] * p[n + 1, i]
                if n > 0:
                    val += d_ax[n - 1, i] * (p[n, i] - p[n - 1, i])
                if n == 0 and use_plenum:
                    val += d_in[i] * (p[0, i] - p_pl)
                    ap_pl += d_in[i] * (p_pl - p[0, i])
                ap[n, i] = val
            for g in range(n_gap):
                ii = gap_from[g]
                jj = gap_to[g]
                flux = dzn * d_lat[n, g] * (p[n, ii] - p[n, jj])
                ap[n, ii] += flux
                ap[n, jj] -= flux

        p_ap = (p_pl * ap_pl) if use_plenum else 0.0
        for n in range(n_z):
            for i in range(n_ch):
                p_ap += p[n, i] * ap[n, i]
        if p_ap <= 1e-60:
            break

        alpha = rz / p_ap
        r_norm2 = 0.0
        if use_plenum:
            x_pl += alpha * p_pl
            r_pl -= alpha * ap_pl
            r_norm2 += r_pl * r_pl
        for n in range(n_z):
            for i in range(n_ch):
                x[n, i] += alpha * p[n, i]
                rn = r[n, i] - alpha * ap[n, i]
                r[n, i] = rn
                r_norm2 += rn * rn

        if r_norm2 <= tol2:
            return x.ravel(), x_pl, True

        for n in range(n_z):
            dzn = dz[n]
            for i in range(n_ch):
                s_lo = d_ax[n - 1, i] * z[n - 1, i] if n > 0 else 0.0
                for idx in range(ch_gap_ptr[i], ch_gap_ptr[i + 1]):
                    g = ch_gap_indices[idx]
                    if ch_gap_sign[idx] < 0:
                        s_lo += dzn * d_lat[n, g] * z[n, gap_from[g]]
                z[n, i] = (r[n, i] + omega * s_lo) * inv_diag[n, i]

        if use_plenum:
            s_pl_lo = 0.0
            for i in range(n_ch):
                s_pl_lo += d_in[i] * z[0, i]
            z_pl = (r_pl + omega * s_pl_lo) * inv_pl_diag

        rz_new = (r_pl * z_pl) if use_plenum else 0.0
        for n in range(n_z - 1, -1, -1):
            dzn = dz[n]
            for i in range(n_ch - 1, -1, -1):
                s_hi = d_ax[n, i] * z[n + 1, i] if n + 1 < n_z else 0.0
                if n == 0 and use_plenum:
                    s_hi += d_in[i] * z_pl
                for idx in range(ch_gap_ptr[i], ch_gap_ptr[i + 1]):
                    g = ch_gap_indices[idx]
                    if ch_gap_sign[idx] > 0:
                        s_hi += dzn * d_lat[n, g] * z[n, gap_to[g]]
                z[n, i] = z[n, i] + omega * s_hi * inv_diag[n, i]
                rz_new += r[n, i] * z[n, i]

        if rz <= 1e-60:
            break
        beta = rz_new / rz
        if use_plenum:
            p_pl = z_pl + beta * p_pl
        for n in range(n_z):
            for i in range(n_ch):
                p[n, i] = z[n, i] + beta * p[n, i]
        rz = rz_new

    return x.ravel(), x_pl, False


# ==================== KERNELS PARALELOS (prange) DO SOLVER 2-NÍVEIS ====================


@njit(cache=True, parallel=True)
def _build_rhs_and_factor_line_tdma_transient_parallel(
    dz: np.ndarray,
    ch_gap_ptr: np.ndarray,
    ch_gap_indices: np.ndarray,
    ch_gap_sign: np.ndarray,
    mass_flow: np.ndarray,
    cross_flow: np.ndarray,
    d_ax: np.ndarray,
    d_lat: np.ndarray,
    use_plenum: bool,
    d_in: np.ndarray,
    m_tot_target: float,
    mass_accum: np.ndarray,
    d_comp: np.ndarray,
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray, np.ndarray, float]:
    n_z = dz.shape[0]
    n_ch = ch_gap_ptr.shape[0] - 1
    has_mass_acc = mass_accum.shape[0] == n_z
    has_d_comp = d_comp.shape[0] == n_z

    b = np.empty((n_z, n_ch), dtype=np.float64)
    inv_piv = np.empty((n_ch, n_z), dtype=np.float64)
    c_star = np.empty((n_ch, n_z), dtype=np.float64)
    sub_diag = np.empty((n_ch, n_z), dtype=np.float64)

    plenum_diag = 0.0
    m0_sum = 0.0
    for i in prange(n_ch):
        if use_plenum:
            plenum_diag += d_in[i]
            m0_sum += mass_flow[0, i]

        p_start = ch_gap_ptr[i]
        p_end = ch_gap_ptr[i + 1]

        for n in range(n_z):
            dzn = dz[n]
            d_up = d_ax[n, i]
            d_dn = d_ax[n - 1, i] if n > 0 else 0.0
            d_val = d_up + d_dn
            if has_d_comp:
                d_val += d_comp[n, i]
            if n == 0 and use_plenum:
                d_val += d_in[i]

            net_lat = 0.0
            for idx in range(p_start, p_end):
                g = ch_gap_indices[idx]
                s = ch_gap_sign[idx]
                net_lat += s * cross_flow[n + 1, g]
                d_val += dzn * d_lat[n, g]

            acc_val = mass_accum[n, i] if has_mass_acc else 0.0
            b[n, i] = mass_flow[n, i] - mass_flow[n + 1, i] - dzn * net_lat - acc_val
            sub_diag[i, n] = -d_dn

            if n == 0:
                ip = 1.0 / max(d_val, 1e-30)
                inv_piv[i, 0] = ip
                c_star[i, 0] = (-d_up * ip) if n_z > 1 else 0.0
            else:
                denom = d_val - (-d_dn) * c_star[i, n - 1]
                ip = 1.0 / max(denom, 1e-30)
                inv_piv[i, n] = ip
                c_star[i, n] = (-d_up * ip) if (n + 1 < n_z) else 0.0

    b_pl = (m_tot_target - m0_sum) if use_plenum else 0.0
    return b, b_pl, inv_piv, c_star, sub_diag, plenum_diag


@njit(cache=True, parallel=True)
def _matvec_p_prime_transient_parallel(
    dz: np.ndarray,
    gap_from: np.ndarray,
    gap_to: np.ndarray,
    ch_gap_ptr: np.ndarray,
    ch_gap_indices: np.ndarray,
    d_ax: np.ndarray,
    d_lat: np.ndarray,
    use_plenum: bool,
    d_in: np.ndarray,
    d_comp: np.ndarray,
    p: np.ndarray,
    p_pl: float,
    ap_out: np.ndarray,
) -> float:
    n_z, n_ch = p.shape
    has_d_comp = d_comp.shape[0] == n_z
    ap_pl = 0.0

    for i in prange(n_ch):
        p_start = ch_gap_ptr[i]
        p_end = ch_gap_ptr[i + 1]
        if use_plenum:
            ap_pl += d_in[i] * (p_pl - p[0, i])

        for n in range(n_z):
            dzn = dz[n]
            p_ni = p[n, i]
            val = d_ax[n, i] * p_ni
            if has_d_comp:
                val += d_comp[n, i] * p_ni
            if n + 1 < n_z:
                val -= d_ax[n, i] * p[n + 1, i]
            if n > 0:
                val += d_ax[n - 1, i] * (p_ni - p[n - 1, i])
            if n == 0 and use_plenum:
                val += d_in[i] * (p_ni - p_pl)

            for idx in range(p_start, p_end):
                g = ch_gap_indices[idx]
                ii = gap_from[g]
                jj = gap_to[g]
                nb = jj if i == ii else ii
                val += dzn * d_lat[n, g] * (p_ni - p[n, nb])

            ap_out[n, i] = val

    return ap_pl


@njit(cache=True)
def _assemble_coarse_galerkin_transient_coo(
    dz: np.ndarray,
    d_ax: np.ndarray,
    d_lat: np.ndarray,
    use_plenum: bool,
    d_in: np.ndarray,
    d_comp: np.ndarray,
    coarse_group: np.ndarray,
    n_grp: int,
    c_from: np.ndarray,
    c_to: np.ndarray,
    gap_to_cgap: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_z, n_ch = d_ax.shape
    n_gap = d_lat.shape[1]
    n_cgap = c_from.shape[0]
    has_d_comp = d_comp.shape[0] == n_z

    d_ax_c = np.zeros((n_z, n_grp), dtype=np.float64)
    d_comp_c = np.zeros((n_z, n_grp), dtype=np.float64)
    d_in_c = np.zeros(n_grp, dtype=np.float64)
    for i in range(n_ch):
        gc = coarse_group[i]
        if use_plenum:
            d_in_c[gc] += d_in[i]
        for n in range(n_z):
            d_ax_c[n, gc] += d_ax[n, i]
            if has_d_comp:
                d_comp_c[n, gc] += d_comp[n, i]

    d_lat_c = np.zeros((n_z, n_cgap), dtype=np.float64)
    for g in range(n_gap):
        cg = gap_to_cgap[g]
        if cg >= 0:
            for n in range(n_z):
                d_lat_c[n, cg] += d_lat[n, g]

    n_grid_c = n_z * n_grp
    plenum_idx = n_grid_c
    max_nnz = n_grid_c * 3 + n_z * (2 * n_cgap) + ((2 * n_grp + 1) if use_plenum else 0)
    rows = np.empty(max_nnz, dtype=np.int32)
    cols = np.empty(max_nnz, dtype=np.int32)
    vals = np.empty(max_nnz, dtype=np.float64)
    diag_c = np.zeros(n_grid_c, dtype=np.float64)

    nnz = 0
    plenum_diag = 0.0

    for n in range(n_z):
        dzn = dz[n]
        for gc in range(n_grp):
            row = n * n_grp + gc
            c_up = d_ax_c[n, gc]
            diag_c[row] += c_up + d_comp_c[n, gc]
            if n + 1 < n_z and c_up != 0.0:
                rows[nnz] = row
                cols[nnz] = (n + 1) * n_grp + gc
                vals[nnz] = -c_up
                nnz += 1
            if n > 0:
                c_dn = d_ax_c[n - 1, gc]
                diag_c[row] += c_dn
                if c_dn != 0.0:
                    rows[nnz] = row
                    cols[nnz] = (n - 1) * n_grp + gc
                    vals[nnz] = -c_dn
                    nnz += 1
            elif use_plenum:
                cin = d_in_c[gc]
                if cin > 0.0:
                    diag_c[row] += cin
                    plenum_diag += cin
                    rows[nnz] = row
                    cols[nnz] = plenum_idx
                    vals[nnz] = -cin
                    nnz += 1
                    rows[nnz] = plenum_idx
                    cols[nnz] = row
                    vals[nnz] = -cin
                    nnz += 1

        for cg in range(n_cgap):
            c_lat = dzn * d_lat_c[n, cg]
            if c_lat == 0.0:
                continue
            ga = c_from[cg]
            gb = c_to[cg]
            ra = n * n_grp + ga
            rb = n * n_grp + gb
            diag_c[ra] += c_lat
            diag_c[rb] += c_lat
            rows[nnz] = ra
            cols[nnz] = rb
            vals[nnz] = -c_lat
            nnz += 1
            rows[nnz] = rb
            cols[nnz] = ra
            vals[nnz] = -c_lat
            nnz += 1

    for idx in range(n_grid_c):
        rows[nnz] = idx
        cols[nnz] = idx
        vals[nnz] = diag_c[idx]
        nnz += 1

    if use_plenum:
        rows[nnz] = plenum_idx
        cols[nnz] = plenum_idx
        vals[nnz] = plenum_diag
        nnz += 1

    return rows[:nnz], cols[:nnz], vals[:nnz]


@njit(cache=True, parallel=True)
def _build_rhs_and_factor_line_tdma_parallel(
    dz: np.ndarray,
    ch_gap_ptr: np.ndarray,
    ch_gap_indices: np.ndarray,
    ch_gap_sign: np.ndarray,
    mass_flow: np.ndarray,
    cross_flow: np.ndarray,
    d_ax: np.ndarray,
    d_lat: np.ndarray,
    use_plenum: bool,
    d_in: np.ndarray,
    m_tot_target: float,
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray, np.ndarray, float]:
    """Monta RHS e pré-fatora os N_ch sistemas tridiagonais axiais em paralelo (prange).

    Usa layout transposto `(n_ch, n_z)` para os fatores Thomas `(inv_piv, c_star, sub_diag)`
    garantindo acesso contíguo na memória L1 durante cada varredura Line-TDMA do PCG.
    """
    n_z = dz.shape[0]
    n_ch = ch_gap_ptr.shape[0] - 1

    b = np.empty((n_z, n_ch), dtype=np.float64)
    inv_piv = np.empty((n_ch, n_z), dtype=np.float64)
    c_star = np.empty((n_ch, n_z), dtype=np.float64)
    sub_diag = np.empty((n_ch, n_z), dtype=np.float64)

    plenum_diag = 0.0
    m0_sum = 0.0
    for i in prange(n_ch):
        if use_plenum:
            plenum_diag += d_in[i]
            m0_sum += mass_flow[0, i]

        p_start = ch_gap_ptr[i]
        p_end = ch_gap_ptr[i + 1]

        for n in range(n_z):
            dzn = dz[n]
            d_up = d_ax[n, i]
            d_dn = d_ax[n - 1, i] if n > 0 else 0.0
            d_val = d_up + d_dn
            if n == 0 and use_plenum:
                d_val += d_in[i]

            net_lat = 0.0
            for idx in range(p_start, p_end):
                g = ch_gap_indices[idx]
                s = ch_gap_sign[idx]
                net_lat += s * cross_flow[n + 1, g]
                d_val += dzn * d_lat[n, g]

            b[n, i] = mass_flow[n, i] - mass_flow[n + 1, i] - dzn * net_lat
            sub_diag[i, n] = -d_dn

            if n == 0:
                ip = 1.0 / max(d_val, 1e-30)
                inv_piv[i, 0] = ip
                c_star[i, 0] = (-d_up * ip) if n_z > 1 else 0.0
            else:
                denom = d_val - (-d_dn) * c_star[i, n - 1]
                ip = 1.0 / max(denom, 1e-30)
                inv_piv[i, n] = ip
                c_star[i, n] = (-d_up * ip) if (n + 1 < n_z) else 0.0

    b_pl = (m_tot_target - m0_sum) if use_plenum else 0.0
    return b, b_pl, inv_piv, c_star, sub_diag, plenum_diag


@njit(cache=True, parallel=True)
def _apply_line_tdma_parallel(
    r: np.ndarray,
    r_pl: float,
    inv_piv: np.ndarray,
    c_star: np.ndarray,
    sub_diag: np.ndarray,
    use_plenum: bool,
    inv_pl_diag: float,
    omega_s: float,
    z_out: np.ndarray,
) -> float:
    """Aplica z = omega_s * D_line^{-1} r em paralelo sobre todos os subcanais (prange)."""
    n_z, n_ch = r.shape
    for i in prange(n_ch):
        # Forward substitution
        y_prev = r[0, i] * inv_piv[i, 0]
        z_out[0, i] = y_prev
        for n in range(1, n_z):
            y_curr = (r[n, i] - sub_diag[i, n] * y_prev) * inv_piv[i, n]
            z_out[n, i] = y_curr
            y_prev = y_curr
        # Backward substitution + escala omega_s
        x_next = y_prev
        z_out[n_z - 1, i] = omega_s * x_next
        for n in range(n_z - 2, -1, -1):
            x_curr = z_out[n, i] - c_star[i, n] * x_next
            z_out[n, i] = omega_s * x_curr
            x_next = x_curr

    return (omega_s * r_pl * inv_pl_diag) if use_plenum else 0.0


@njit(cache=True, parallel=True)
def _matvec_p_prime_parallel(
    dz: np.ndarray,
    gap_from: np.ndarray,
    gap_to: np.ndarray,
    ch_gap_ptr: np.ndarray,
    ch_gap_indices: np.ndarray,
    d_ax: np.ndarray,
    d_lat: np.ndarray,
    use_plenum: bool,
    d_in: np.ndarray,
    p: np.ndarray,
    p_pl: float,
    ap_out: np.ndarray,
) -> float:
    """Produto matriz-vetor simétrico matrix-free Ap = A @ p em paralelo (prange, zero races)."""
    n_z, n_ch = p.shape
    ap_pl = 0.0

    for i in prange(n_ch):
        p_start = ch_gap_ptr[i]
        p_end = ch_gap_ptr[i + 1]
        if use_plenum:
            ap_pl += d_in[i] * (p_pl - p[0, i])

        for n in range(n_z):
            dzn = dz[n]
            p_ni = p[n, i]
            val = d_ax[n, i] * p_ni
            if n + 1 < n_z:
                val -= d_ax[n, i] * p[n + 1, i]
            if n > 0:
                val += d_ax[n - 1, i] * (p_ni - p[n - 1, i])
            if n == 0 and use_plenum:
                val += d_in[i] * (p_ni - p_pl)

            for idx in range(p_start, p_end):
                g = ch_gap_indices[idx]
                ii = gap_from[g]
                jj = gap_to[g]
                nb = jj if i == ii else ii
                val += dzn * d_lat[n, g] * (p_ni - p[n, nb])

            ap_out[n, i] = val

    return ap_pl


@njit(cache=True)
def _assemble_coarse_galerkin_coo(
    dz: np.ndarray,
    d_ax: np.ndarray,
    d_lat: np.ndarray,
    use_plenum: bool,
    d_in: np.ndarray,
    coarse_group: np.ndarray,
    n_grp: int,
    c_from: np.ndarray,
    c_to: np.ndarray,
    gap_to_cgap: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Monta a matriz grossa de Galerkin A_c = P^T A P (dimensão N_z * N_grp [+ 1])."""
    n_z, n_ch = d_ax.shape
    n_gap = d_lat.shape[1]
    n_cgap = c_from.shape[0]

    d_ax_c = np.zeros((n_z, n_grp), dtype=np.float64)
    d_in_c = np.zeros(n_grp, dtype=np.float64)
    for i in range(n_ch):
        gc = coarse_group[i]
        if use_plenum:
            d_in_c[gc] += d_in[i]
        for n in range(n_z):
            d_ax_c[n, gc] += d_ax[n, i]

    d_lat_c = np.zeros((n_z, n_cgap), dtype=np.float64)
    for g in range(n_gap):
        cg = gap_to_cgap[g]
        if cg >= 0:
            for n in range(n_z):
                d_lat_c[n, cg] += d_lat[n, g]

    n_grid_c = n_z * n_grp
    plenum_idx = n_grid_c
    max_nnz = n_grid_c * 3 + n_z * (2 * n_cgap) + ((2 * n_grp + 1) if use_plenum else 0)
    rows = np.empty(max_nnz, dtype=np.int32)
    cols = np.empty(max_nnz, dtype=np.int32)
    vals = np.empty(max_nnz, dtype=np.float64)
    diag_c = np.zeros(n_grid_c, dtype=np.float64)

    nnz = 0
    plenum_diag = 0.0

    for n in range(n_z):
        dzn = dz[n]
        for gc in range(n_grp):
            row = n * n_grp + gc
            c_up = d_ax_c[n, gc]
            diag_c[row] += c_up
            if n + 1 < n_z and c_up != 0.0:
                rows[nnz] = row
                cols[nnz] = (n + 1) * n_grp + gc
                vals[nnz] = -c_up
                nnz += 1
            if n > 0:
                c_dn = d_ax_c[n - 1, gc]
                diag_c[row] += c_dn
                if c_dn != 0.0:
                    rows[nnz] = row
                    cols[nnz] = (n - 1) * n_grp + gc
                    vals[nnz] = -c_dn
                    nnz += 1
            elif use_plenum:
                cin = d_in_c[gc]
                if cin > 0.0:
                    diag_c[row] += cin
                    plenum_diag += cin
                    rows[nnz] = row
                    cols[nnz] = plenum_idx
                    vals[nnz] = -cin
                    nnz += 1
                    rows[nnz] = plenum_idx
                    cols[nnz] = row
                    vals[nnz] = -cin
                    nnz += 1

        for cg in range(n_cgap):
            c_lat = dzn * d_lat_c[n, cg]
            if c_lat == 0.0:
                continue
            ga = c_from[cg]
            gb = c_to[cg]
            ra = n * n_grp + ga
            rb = n * n_grp + gb
            diag_c[ra] += c_lat
            diag_c[rb] += c_lat
            rows[nnz] = ra
            cols[nnz] = rb
            vals[nnz] = -c_lat
            nnz += 1
            rows[nnz] = rb
            cols[nnz] = ra
            vals[nnz] = -c_lat
            nnz += 1

    for idx in range(n_grid_c):
        rows[nnz] = idx
        cols[nnz] = idx
        vals[nnz] = diag_c[idx]
        nnz += 1

    if use_plenum:
        rows[nnz] = plenum_idx
        cols[nnz] = plenum_idx
        vals[nnz] = plenum_diag
        nnz += 1

    return rows[:nnz], cols[:nnz], vals[:nnz]


@njit(cache=True)
def _restrict_residual_to_coarse(
    r: np.ndarray,
    r_pl: float,
    coarse_group: np.ndarray,
    n_grp: int,
    use_plenum: bool,
    r_c_out: np.ndarray,
) -> None:
    """Restrição canônica r_c = P^T r (soma sobre os subcanais de cada grupo grosso)."""
    n_z, n_ch = r.shape
    r_c_out.fill(0.0)
    for n in range(n_z):
        base = n * n_grp
        for i in range(n_ch):
            r_c_out[base + coarse_group[i]] += r[n, i]
    if use_plenum:
        r_c_out[n_z * n_grp] = r_pl


@njit(cache=True, parallel=True)
def _prolong_and_add_parallel(
    e_c: np.ndarray,
    coarse_group: np.ndarray,
    n_grp: int,
    z_inout: np.ndarray,
) -> None:
    """Prolongamento constante por peça z += P e_c em paralelo (prange)."""
    n_z, n_ch = z_inout.shape
    for i in prange(n_ch):
        gc = coarse_group[i]
        for n in range(n_z):
            z_inout[n, i] += e_c[n * n_grp + gc]


@njit(cache=True, parallel=True)
def _axpy_residual_parallel(
    r_base: np.ndarray,
    az: np.ndarray,
    r_out: np.ndarray,
) -> None:
    """r_out = r_base - az em paralelo."""
    n_z, n_ch = r_base.shape
    for i in prange(n_ch):
        for n in range(n_z):
            r_out[n, i] = r_base[n, i] - az[n, i]


@njit(cache=True, parallel=True)
def _add_inplace_parallel(dst: np.ndarray, src: np.ndarray) -> None:
    n_z, n_ch = dst.shape
    for i in prange(n_ch):
        for n in range(n_z):
            dst[n, i] += src[n, i]


@njit(cache=True, parallel=True)
def _dot_2d_parallel(a: np.ndarray, b: np.ndarray) -> float:
    n_z, n_ch = a.shape
    acc = 0.0
    for i in prange(n_ch):
        s = 0.0
        for n in range(n_z):
            s += a[n, i] * b[n, i]
        acc += s
    return acc


@njit(cache=True, parallel=True)
def _pcg_update_xr_parallel(
    x: np.ndarray,
    r: np.ndarray,
    p: np.ndarray,
    ap: np.ndarray,
    alpha: float,
) -> float:
    n_z, n_ch = x.shape
    r_norm2 = 0.0
    for i in prange(n_ch):
        s = 0.0
        for n in range(n_z):
            x[n, i] += alpha * p[n, i]
            rn = r[n, i] - alpha * ap[n, i]
            r[n, i] = rn
            s += rn * rn
        r_norm2 += s
    return r_norm2


@njit(cache=True, parallel=True)
def _pcg_update_p_parallel(p: np.ndarray, z: np.ndarray, beta: float) -> None:
    n_z, n_ch = p.shape
    for i in prange(n_ch):
        for n in range(n_z):
            p[n, i] = z[n, i] + beta * p[n, i]


def solve_pressure_correction_2level(
    dz: NDArray[np.float64],
    gap_from: NDArray[np.int32],
    gap_to: NDArray[np.int32],
    ch_gap_ptr: NDArray[np.int32],
    ch_gap_indices: NDArray[np.int32],
    ch_gap_sign: NDArray[np.int8],
    mass_flow: NDArray[np.float64],
    cross_flow: NDArray[np.float64],
    d_ax: NDArray[np.float64],
    d_lat: NDArray[np.float64],
    use_plenum: bool,
    d_in: NDArray[np.float64],
    m_tot_target: float,
    coarse_group: NDArray[np.int32],
    n_grp: int,
    c_from: NDArray[np.int32],
    c_to: NDArray[np.int32],
    gap_to_cgap: NDArray[np.int32],
    *,
    tol_rel: float = 1e-12,
    max_iter: int = 300,
    omega_s: float = 0.85,
    cancel_event: threading.Event | None = None,
    mass_accum: NDArray[np.float64] | None = None,
    d_comp: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], float, bool]:
    """PCG matrix-free paralelo (prange) com pré-condicionador simétrico V-cycle de 2 níveis.

    Combina suavizador Line-TDMA axial exato (prange sobre N_ch) e solução exata no espaço
    grosso de Galerkin A_c = P^T A P (dimensão N_z * N_grp [+ 1]), incondicionalmente SPD.
    """
    n_z = int(dz.shape[0])
    n_ch = int(ch_gap_ptr.shape[0] - 1)
    is_trans = mass_accum is not None or d_comp is not None
    m_acc = mass_accum if mass_accum is not None else _EMPTY_2D
    dc_arr = d_comp if d_comp is not None else _EMPTY_2D

    if is_trans:
        b, b_pl, inv_piv, c_star, sub_diag, plenum_diag = (
            _build_rhs_and_factor_line_tdma_transient_parallel(
                dz,
                ch_gap_ptr,
                ch_gap_indices,
                ch_gap_sign,
                mass_flow,
                cross_flow,
                d_ax,
                d_lat,
                use_plenum,
                d_in,
                m_tot_target,
                m_acc,
                dc_arr,
            )
        )
    else:
        b, b_pl, inv_piv, c_star, sub_diag, plenum_diag = _build_rhs_and_factor_line_tdma_parallel(
            dz,
            ch_gap_ptr,
            ch_gap_indices,
            ch_gap_sign,
            mass_flow,
            cross_flow,
            d_ax,
            d_lat,
            use_plenum,
            d_in,
            m_tot_target,
        )
    inv_pl_diag = (1.0 / plenum_diag) if (use_plenum and plenum_diag > 1e-30) else 0.0

    b_norm2 = _dot_2d_parallel(b, b) + (b_pl * b_pl if use_plenum else 0.0)
    x = np.zeros((n_z, n_ch), dtype=np.float64)
    x_pl = 0.0
    if b_norm2 <= 1e-60:
        return x.ravel(), 0.0, True

    # Monta e fatora o operador grosso de Galerkin A_c uma única vez
    use_coarse = n_grp >= 1 and n_grp < n_ch
    lu_c = None
    n_c_unknowns = n_z * n_grp + (1 if use_plenum else 0)
    if use_coarse:
        if is_trans:
            c_rows, c_cols, c_vals = _assemble_coarse_galerkin_transient_coo(
                dz,
                d_ax,
                d_lat,
                use_plenum,
                d_in,
                dc_arr,
                coarse_group,
                n_grp,
                c_from,
                c_to,
                gap_to_cgap,
            )
        else:
            c_rows, c_cols, c_vals = _assemble_coarse_galerkin_coo(
                dz,
                d_ax,
                d_lat,
                use_plenum,
                d_in,
                coarse_group,
                n_grp,
                c_from,
                c_to,
                gap_to_cgap,
            )
        mat_c = coo_matrix(
            (c_vals, (c_rows, c_cols)), shape=(n_c_unknowns, n_c_unknowns)
        ).tocsc()
        lu_c = splu(mat_c)

    r = b.copy()
    r_pl = b_pl
    z = np.empty((n_z, n_ch), dtype=np.float64)
    z_tmp = np.empty((n_z, n_ch), dtype=np.float64)
    r_tmp = np.empty((n_z, n_ch), dtype=np.float64)
    az = np.empty((n_z, n_ch), dtype=np.float64)
    ap = np.empty((n_z, n_ch), dtype=np.float64)
    r_c = np.empty(n_c_unknowns, dtype=np.float64)

    def _matvec(v: NDArray[np.float64], v_pl: float, out: NDArray[np.float64]) -> float:
        if is_trans:
            return float(
                _matvec_p_prime_transient_parallel(
                    dz,
                    gap_from,
                    gap_to,
                    ch_gap_ptr,
                    ch_gap_indices,
                    d_ax,
                    d_lat,
                    use_plenum,
                    d_in,
                    dc_arr,
                    v,
                    v_pl,
                    out,
                )
            )
        return float(
            _matvec_p_prime_parallel(
                dz,
                gap_from,
                gap_to,
                ch_gap_ptr,
                ch_gap_indices,
                d_ax,
                d_lat,
                use_plenum,
                d_in,
                v,
                v_pl,
                out,
            )
        )

    def _apply_precond(r_in: NDArray[np.float64], r_pl_in: float) -> float:
        # Pré-condicionador simétrico V-cycle de 2 níveis (incondicionalmente SPD para 0 < omega_s < 1):
        # 1) Pré-suavização Line-TDMA axial em paralelo
        z_pl_val = _apply_line_tdma_parallel(
            r_in, r_pl_in, inv_piv, c_star, sub_diag, use_plenum, inv_pl_diag, omega_s, z
        )
        if lu_c is None:
            return z_pl_val

        # 2) Correção exata no espaço grosso de Galerkin A_c = P^T A P
        az_pl = _matvec(z, z_pl_val, az)
        _axpy_residual_parallel(r_in, az, r_tmp)
        r_pl_tmp = r_pl_in - az_pl
        _restrict_residual_to_coarse(r_tmp, r_pl_tmp, coarse_group, n_grp, use_plenum, r_c)
        e_c = np.ascontiguousarray(lu_c.solve(r_c), dtype=np.float64)
        _prolong_and_add_parallel(e_c, coarse_group, n_grp, z)
        if use_plenum:
            z_pl_val += float(e_c[n_z * n_grp])

        # 3) Pós-suavização simétrica Line-TDMA axial
        az_pl = _matvec(z, z_pl_val, az)
        _axpy_residual_parallel(r_in, az, r_tmp)
        r_pl_tmp = r_pl_in - az_pl
        dz_pl = _apply_line_tdma_parallel(
            r_tmp, r_pl_tmp, inv_piv, c_star, sub_diag, use_plenum, inv_pl_diag, omega_s, z_tmp
        )
        _add_inplace_parallel(z, z_tmp)
        if use_plenum:
            z_pl_val += dz_pl
        return z_pl_val

    z_pl = _apply_precond(r, r_pl)
    p = z.copy()
    p_pl = z_pl
    rz = _dot_2d_parallel(r, z) + (r_pl * z_pl if use_plenum else 0.0)
    tol2 = tol_rel * tol_rel * b_norm2

    for pcg_it in range(max_iter):
        if cancel_event is not None and (pcg_it & 3) == 0 and cancel_event.is_set():
            raise SimulationCancelledError("Simulação interrompida durante o solver PCG 2-níveis.")
        ap_pl = _matvec(p, p_pl, ap)
        p_ap = _dot_2d_parallel(p, ap) + (p_pl * ap_pl if use_plenum else 0.0)
        if p_ap <= 1e-60:
            break

        alpha = rz / p_ap
        r_norm2 = _pcg_update_xr_parallel(x, r, p, ap, alpha)
        if use_plenum:
            x_pl += alpha * p_pl
            r_pl -= alpha * ap_pl
            r_norm2 += r_pl * r_pl

        if r_norm2 <= tol2:
            return x.ravel(), x_pl, True

        z_pl = _apply_precond(r, r_pl)
        rz_new = _dot_2d_parallel(r, z) + (r_pl * z_pl if use_plenum else 0.0)
        if rz <= 1e-60:
            break
        beta = rz_new / rz
        _pcg_update_p_parallel(p, z, beta)
        if use_plenum:
            p_pl = z_pl + beta * p_pl
        rz = rz_new

    return x.ravel(), x_pl, False


def solve_pressure_correction_pyamg(
    dz: NDArray[np.float64],
    gap_from: NDArray[np.int32],
    gap_to: NDArray[np.int32],
    ch_gap_ptr: NDArray[np.int32],
    ch_gap_indices: NDArray[np.int32],
    ch_gap_sign: NDArray[np.int8],
    mass_flow: NDArray[np.float64],
    cross_flow: NDArray[np.float64],
    d_ax: NDArray[np.float64],
    d_lat: NDArray[np.float64],
    use_plenum: bool,
    d_in: NDArray[np.float64],
    m_tot_target: float,
    *,
    tol_rel: float = 1e-12,
    max_iter: int = 200,
    amg_cache: dict[str, object] | None = None,
    cancel_event: threading.Event | None = None,
    mass_accum: NDArray[np.float64] | None = None,
    d_comp: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], float, bool]:
    """Resolve o sistema SPD de correção de pressão P' via AMG (pyamg, dependência opcional MIT).

    Usa suavizador Gauss-Seidel simétrico (garantindo pré-condicionador SPD para CG) e reutiliza
    a hierarquia AMG em `amg_cache` por até 6 iterações externas SIMPLE quando dimensão e modo de
    pleno são mantidos, reconstruindo automaticamente se não convergir.
    """
    if cancel_event is not None and cancel_event.is_set():
        raise SimulationCancelledError("Simulação interrompida antes do solver AMG (pyamg).")

    try:
        import pyamg
    except ImportError as exc:
        raise ImportError(
            "O solver linear 'pcg_pyamg' requer o pacote opcional `pyamg` (MIT). "
            'Instale com `pip install -e ".[fullcore]"` ou `pip install pyamg`.'
        ) from exc

    from scipy.sparse.linalg import cg

    n_z = int(dz.shape[0])
    n_ch = int(ch_gap_ptr.shape[0] - 1)
    n_grid = n_z * n_ch
    n_unknowns = n_grid + (1 if use_plenum else 0)

    if mass_accum is not None or d_comp is not None:
        rows, cols, vals, rhs = assemble_pressure_correction_coo_transient(
            dz,
            gap_from,
            gap_to,
            ch_gap_ptr,
            ch_gap_indices,
            ch_gap_sign,
            mass_flow,
            cross_flow,
            d_ax,
            d_lat,
            use_plenum,
            d_in,
            m_tot_target,
            mass_accum if mass_accum is not None else _EMPTY_2D,
            d_comp if d_comp is not None else _EMPTY_2D,
        )
    else:
        rows, cols, vals, rhs = assemble_pressure_correction_coo(
            dz,
            gap_from,
            gap_to,
            ch_gap_ptr,
            ch_gap_indices,
            ch_gap_sign,
            mass_flow,
            cross_flow,
            d_ax,
            d_lat,
            use_plenum,
            d_in,
            m_tot_target,
        )
    rhs_norm = float(np.linalg.norm(rhs))
    if rhs_norm <= 1e-30:
        return np.zeros(n_grid, dtype=np.float64), 0.0, True

    mat = coo_matrix((vals, (rows, cols)), shape=(n_unknowns, n_unknowns)).tocsr()

    def _build_amg_precond() -> object:
        ml = pyamg.smoothed_aggregation_solver(
            mat,
            symmetry="symmetric",
            presmoother=("gauss_seidel", {"sweep": "symmetric"}),
            postsmoother=("gauss_seidel", {"sweep": "symmetric"}),
        )
        return ml.aspreconditioner(cycle="V")

    def _cg_cancel_cb(_xk: NDArray[np.float64]) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise SimulationCancelledError("Simulação interrompida durante o solver AMG (pyamg).")

    cb = _cg_cancel_cb if cancel_event is not None else None
    cache_key = (n_unknowns, bool(use_plenum))
    precond = None
    reuse_count = 0
    if amg_cache is not None and amg_cache.get("key") == cache_key:
        reuse_count = int(amg_cache.get("reuse", 0))  # type: ignore[call-overload]
        if reuse_count < 6:
            precond = amg_cache.get("M")

    try:
        rebuilt_now = False
        if precond is None:
            precond = _build_amg_precond()
            rebuilt_now = True
            if amg_cache is not None:
                amg_cache["key"] = cache_key
                amg_cache["M"] = precond
                amg_cache["reuse"] = 1
        elif amg_cache is not None:
            amg_cache["reuse"] = reuse_count + 1

        sol, info = cg(mat, rhs, rtol=tol_rel, atol=0.0, maxiter=max_iter, M=precond, callback=cb)
        sol = np.asarray(sol, dtype=np.float64)
        res_norm = float(np.linalg.norm(rhs - mat @ sol)) if np.all(np.isfinite(sol)) else float("inf")
        ok = bool(
            info == 0
            and np.all(np.isfinite(sol))
            and res_norm <= max(tol_rel * 100.0, 1e-10) * rhs_norm
        )

        if not ok and not rebuilt_now:
            if cancel_event is not None and cancel_event.is_set():
                raise SimulationCancelledError("Simulação interrompida durante reconstrução AMG.")
            precond = _build_amg_precond()
            if amg_cache is not None:
                amg_cache["key"] = cache_key
                amg_cache["M"] = precond
                amg_cache["reuse"] = 1
            sol, info = cg(
                mat, rhs, rtol=tol_rel, atol=0.0, maxiter=max_iter, M=precond, callback=cb
            )
            sol = np.asarray(sol, dtype=np.float64)
            res_norm = (
                float(np.linalg.norm(rhs - mat @ sol)) if np.all(np.isfinite(sol)) else float("inf")
            )
            ok = bool(
                info == 0
                and np.all(np.isfinite(sol))
                and res_norm <= max(tol_rel * 100.0, 1e-10) * rhs_norm
            )
    except SimulationCancelledError:
        raise
    except Exception:  # noqa: BLE001
        return np.zeros(n_grid, dtype=np.float64), 0.0, False

    if not ok or not np.all(np.isfinite(sol)):
        return np.zeros(n_grid, dtype=np.float64), 0.0, False

    if use_plenum:
        return np.ascontiguousarray(sol[:n_grid], dtype=np.float64), float(sol[n_grid]), True
    return np.ascontiguousarray(sol, dtype=np.float64), 0.0, True


def solve_pressure_correction_direct(
    dz: NDArray[np.float64],
    gap_from: NDArray[np.int32],
    gap_to: NDArray[np.int32],
    ch_gap_ptr: NDArray[np.int32],
    ch_gap_indices: NDArray[np.int32],
    ch_gap_sign: NDArray[np.int8],
    mass_flow: NDArray[np.float64],
    cross_flow: NDArray[np.float64],
    d_ax: NDArray[np.float64],
    d_lat: NDArray[np.float64],
    use_plenum: bool,
    d_in: NDArray[np.float64],
    m_tot_target: float,
    *,
    mass_accum: NDArray[np.float64] | None = None,
    d_comp: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], float]:
    """Resolve o sistema SPD de correção de pressão P' diretamente via SuperLU (casos pequenos)."""
    n_z = int(dz.shape[0])
    n_ch = int(ch_gap_ptr.shape[0] - 1)
    n_grid = n_z * n_ch
    n_unknowns = n_grid + (1 if use_plenum else 0)

    if mass_accum is not None or d_comp is not None:
        rows, cols, vals, rhs = assemble_pressure_correction_coo_transient(
            dz,
            gap_from,
            gap_to,
            ch_gap_ptr,
            ch_gap_indices,
            ch_gap_sign,
            mass_flow,
            cross_flow,
            d_ax,
            d_lat,
            use_plenum,
            d_in,
            m_tot_target,
            mass_accum if mass_accum is not None else _EMPTY_2D,
            d_comp if d_comp is not None else _EMPTY_2D,
        )
    else:
        rows, cols, vals, rhs = assemble_pressure_correction_coo(
            dz,
            gap_from,
            gap_to,
            ch_gap_ptr,
            ch_gap_indices,
            ch_gap_sign,
            mass_flow,
            cross_flow,
            d_ax,
            d_lat,
            use_plenum,
            d_in,
            m_tot_target,
        )
    if not (np.all(np.isfinite(vals)) and np.all(np.isfinite(rhs))):
        raise ValueError("Matriz de correção de pressão singular ou não finita.")
    mat = coo_matrix((vals, (rows, cols)), shape=(n_unknowns, n_unknowns)).tocsr()
    diag = mat.diagonal()
    if not (np.all(np.isfinite(diag)) and np.all(np.abs(diag) > 0.0)):
        raise ValueError("Matriz de correção de pressão singular ou não finita.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", MatrixRankWarning)
            sol = np.asarray(spsolve(mat, rhs), dtype=np.float64)
    except MatrixRankWarning as exc:
        raise ValueError("Matriz de correção de pressão singular ou não finita.") from exc
    if not np.all(np.isfinite(sol)):
        raise ValueError("Matriz de correção de pressão singular ou não finita.")
    if use_plenum:
        return np.ascontiguousarray(sol[:n_grid], dtype=np.float64), float(sol[n_grid])
    return np.ascontiguousarray(sol, dtype=np.float64), 0.0
