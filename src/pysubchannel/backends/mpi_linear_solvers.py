"""Distributed OpenMPI matrix-free 2-level PCG pressure-correction solver (Ring 1).

Solves the strictly SPD global pressure-correction system `A P' = b` (steady-state or
Backward Euler transient, 1D or 2D deformed, with optional uniform lower plenum) across
`P` MPI ranks partitioned laterally via `SubdomainPartition`:
  - Exact local axial Line-TDMA pre/post-smoother over owned channels (`n_owned`) with
    optional Numba `prange` hybrid threading (zero axial MPI communication).
  - Exact matrix-free matvec `A @ p` via 1-ring halo exchange across rank-boundary gaps.
  - Exact global Galerkin coarse operator `A_c = P^T A P` reduced via a single
    `Allreduce(SUM)` without double-counting cut gaps, preserving SPD symmetry and
    algebraic equivalence with serial `solve_pressure_correction_2level`.
"""

from __future__ import annotations

import threading

import numpy as np
from numba import njit, prange
from numpy.typing import NDArray
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from pysubchannel.backends.base import SimulationCancelledError
from pysubchannel.backends.parallel import ParallelCommunicator
from pysubchannel.backends.partition import SubdomainPartition

_EMPTY_2D = np.empty((0, 0), dtype=np.float64)


@njit(cache=True)
def _mpi_build_rhs_and_factor_line_tdma(
    n_owned: int,
    dz: np.ndarray,
    local_ch_gap_ptr: np.ndarray,
    local_ch_gap_indices: np.ndarray,
    local_ch_gap_sign: np.ndarray,
    mass_flow_local: np.ndarray,
    cross_flow_local: np.ndarray,
    d_ax_owned: np.ndarray,
    d_lat_local: np.ndarray,
    use_plenum: bool,
    d_in_owned: np.ndarray,
    mass_accum_owned: np.ndarray,
    d_comp_owned: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Assemble local RHS and Thomas Line-TDMA factors on owned subchannels `[0..n_owned-1]`."""
    n_z = dz.shape[0]
    has_mass_acc = mass_accum_owned.shape[0] == n_z
    has_d_comp = d_comp_owned.shape[0] == n_z

    b_owned = np.empty((n_z, n_owned), dtype=np.float64)
    inv_piv = np.empty((n_owned, n_z), dtype=np.float64)
    c_star = np.empty((n_owned, n_z), dtype=np.float64)
    sub_diag = np.empty((n_owned, n_z), dtype=np.float64)

    plenum_diag_loc = 0.0
    m0_sum_loc = 0.0
    for i in range(n_owned):
        if use_plenum:
            plenum_diag_loc += d_in_owned[i]
            m0_sum_loc += mass_flow_local[0, i]
        p_start = local_ch_gap_ptr[i]
        p_end = local_ch_gap_ptr[i + 1]

        for n in range(n_z):
            dzn = dz[n]
            d_up = d_ax_owned[n, i]
            d_dn = d_ax_owned[n - 1, i] if n > 0 else 0.0
            d_val = d_up + d_dn
            if has_d_comp:
                d_val += d_comp_owned[n, i]
            if n == 0 and use_plenum:
                d_val += d_in_owned[i]

            net_lat = 0.0
            for idx in range(p_start, p_end):
                g = local_ch_gap_indices[idx]
                s = local_ch_gap_sign[idx]
                net_lat += s * cross_flow_local[n + 1, g]
                d_val += dzn * d_lat_local[n, g]

            acc_val = mass_accum_owned[n, i] if has_mass_acc else 0.0
            b_owned[n, i] = mass_flow_local[n, i] - mass_flow_local[n + 1, i] - dzn * net_lat - acc_val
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

    return b_owned, inv_piv, c_star, sub_diag, plenum_diag_loc, m0_sum_loc


@njit(cache=True, parallel=True)
def _mpi_build_rhs_and_factor_line_tdma_parallel(
    n_owned: int,
    dz: np.ndarray,
    local_ch_gap_ptr: np.ndarray,
    local_ch_gap_indices: np.ndarray,
    local_ch_gap_sign: np.ndarray,
    mass_flow_local: np.ndarray,
    cross_flow_local: np.ndarray,
    d_ax_owned: np.ndarray,
    d_lat_local: np.ndarray,
    use_plenum: bool,
    d_in_owned: np.ndarray,
    mass_accum_owned: np.ndarray,
    d_comp_owned: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Parallel (prange over owned channels) RHS assembly and axial Line-TDMA factorization."""
    n_z = dz.shape[0]
    has_mass_acc = mass_accum_owned.shape[0] == n_z
    has_d_comp = d_comp_owned.shape[0] == n_z

    b_owned = np.empty((n_z, n_owned), dtype=np.float64)
    inv_piv = np.empty((n_owned, n_z), dtype=np.float64)
    c_star = np.empty((n_owned, n_z), dtype=np.float64)
    sub_diag = np.empty((n_owned, n_z), dtype=np.float64)

    plenum_diag_loc = 0.0
    m0_sum_loc = 0.0
    for i in prange(n_owned):
        if use_plenum:
            plenum_diag_loc += d_in_owned[i]
            m0_sum_loc += mass_flow_local[0, i]
        p_start = local_ch_gap_ptr[i]
        p_end = local_ch_gap_ptr[i + 1]

        for n in range(n_z):
            dzn = dz[n]
            d_up = d_ax_owned[n, i]
            d_dn = d_ax_owned[n - 1, i] if n > 0 else 0.0
            d_val = d_up + d_dn
            if has_d_comp:
                d_val += d_comp_owned[n, i]
            if n == 0 and use_plenum:
                d_val += d_in_owned[i]

            net_lat = 0.0
            for idx in range(p_start, p_end):
                g = local_ch_gap_indices[idx]
                s = local_ch_gap_sign[idx]
                net_lat += s * cross_flow_local[n + 1, g]
                d_val += dzn * d_lat_local[n, g]

            acc_val = mass_accum_owned[n, i] if has_mass_acc else 0.0
            b_owned[n, i] = mass_flow_local[n, i] - mass_flow_local[n + 1, i] - dzn * net_lat - acc_val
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

    return b_owned, inv_piv, c_star, sub_diag, plenum_diag_loc, m0_sum_loc


@njit(cache=True)
def _mpi_apply_line_tdma(
    n_owned: int,
    r_owned: np.ndarray,
    inv_piv: np.ndarray,
    c_star: np.ndarray,
    sub_diag: np.ndarray,
    omega_s: float,
    z_local_out: np.ndarray,
) -> None:
    """Apply z_local_out[:, i] = omega_s * D_line^{-1} r_owned[:, i] on owned subchannels."""
    n_z = r_owned.shape[0]
    for i in range(n_owned):
        y_prev = r_owned[0, i] * inv_piv[i, 0]
        z_local_out[0, i] = y_prev
        for n in range(1, n_z):
            y_curr = (r_owned[n, i] - sub_diag[i, n] * y_prev) * inv_piv[i, n]
            z_local_out[n, i] = y_curr
            y_prev = y_curr
        x_next = y_prev
        z_local_out[n_z - 1, i] = omega_s * x_next
        for n in range(n_z - 2, -1, -1):
            x_curr = z_local_out[n, i] - c_star[i, n] * x_next
            z_local_out[n, i] = omega_s * x_curr
            x_next = x_curr


@njit(cache=True, parallel=True)
def _mpi_apply_line_tdma_parallel(
    n_owned: int,
    r_owned: np.ndarray,
    inv_piv: np.ndarray,
    c_star: np.ndarray,
    sub_diag: np.ndarray,
    omega_s: float,
    z_local_out: np.ndarray,
) -> None:
    """Parallel (prange over owned channels) axial Line-TDMA smoother."""
    n_z = r_owned.shape[0]
    for i in prange(n_owned):
        y_prev = r_owned[0, i] * inv_piv[i, 0]
        z_local_out[0, i] = y_prev
        for n in range(1, n_z):
            y_curr = (r_owned[n, i] - sub_diag[i, n] * y_prev) * inv_piv[i, n]
            z_local_out[n, i] = y_curr
            y_prev = y_curr
        x_next = y_prev
        z_local_out[n_z - 1, i] = omega_s * x_next
        for n in range(n_z - 2, -1, -1):
            x_curr = z_local_out[n, i] - c_star[i, n] * x_next
            z_local_out[n, i] = omega_s * x_curr
            x_next = x_curr


@njit(cache=True)
def _mpi_matvec_owned(
    n_owned: int,
    dz: np.ndarray,
    local_gap_from: np.ndarray,
    local_gap_to: np.ndarray,
    local_ch_gap_ptr: np.ndarray,
    local_ch_gap_indices: np.ndarray,
    d_ax_owned: np.ndarray,
    d_lat_local: np.ndarray,
    use_plenum: bool,
    d_in_owned: np.ndarray,
    d_comp_owned: np.ndarray,
    p_local: np.ndarray,
    p_pl: float,
    ap_owned_out: np.ndarray,
) -> float:
    """Evaluate exact matrix-free `(A p)[:, :n_owned]` assuming `p_local[:, n_owned:]` is halo-synced."""
    n_z = dz.shape[0]
    has_d_comp = d_comp_owned.shape[0] == n_z
    ap_pl_loc = 0.0

    for i in range(n_owned):
        p_start = local_ch_gap_ptr[i]
        p_end = local_ch_gap_ptr[i + 1]
        if use_plenum:
            ap_pl_loc += d_in_owned[i] * (p_pl - p_local[0, i])

        for n in range(n_z):
            dzn = dz[n]
            p_ni = p_local[n, i]
            val = d_ax_owned[n, i] * p_ni
            if has_d_comp:
                val += d_comp_owned[n, i] * p_ni
            if n + 1 < n_z:
                val -= d_ax_owned[n, i] * p_local[n + 1, i]
            if n > 0:
                val += d_ax_owned[n - 1, i] * (p_ni - p_local[n - 1, i])
            if n == 0 and use_plenum:
                val += d_in_owned[i] * (p_ni - p_pl)

            for idx in range(p_start, p_end):
                g = local_ch_gap_indices[idx]
                ii = local_gap_from[g]
                jj = local_gap_to[g]
                nb = jj if i == ii else ii
                val += dzn * d_lat_local[n, g] * (p_ni - p_local[n, nb])

            ap_owned_out[n, i] = val

    return ap_pl_loc


@njit(cache=True, parallel=True)
def _mpi_matvec_owned_parallel(
    n_owned: int,
    dz: np.ndarray,
    local_gap_from: np.ndarray,
    local_gap_to: np.ndarray,
    local_ch_gap_ptr: np.ndarray,
    local_ch_gap_indices: np.ndarray,
    d_ax_owned: np.ndarray,
    d_lat_local: np.ndarray,
    use_plenum: bool,
    d_in_owned: np.ndarray,
    d_comp_owned: np.ndarray,
    p_local: np.ndarray,
    p_pl: float,
    ap_owned_out: np.ndarray,
) -> float:
    """Parallel (prange over owned channels) matrix-free matvec on halo-synced `p_local`."""
    n_z = dz.shape[0]
    has_d_comp = d_comp_owned.shape[0] == n_z
    ap_pl_loc = 0.0

    for i in prange(n_owned):
        p_start = local_ch_gap_ptr[i]
        p_end = local_ch_gap_ptr[i + 1]
        if use_plenum:
            ap_pl_loc += d_in_owned[i] * (p_pl - p_local[0, i])

        for n in range(n_z):
            dzn = dz[n]
            p_ni = p_local[n, i]
            val = d_ax_owned[n, i] * p_ni
            if has_d_comp:
                val += d_comp_owned[n, i] * p_ni
            if n + 1 < n_z:
                val -= d_ax_owned[n, i] * p_local[n + 1, i]
            if n > 0:
                val += d_ax_owned[n - 1, i] * (p_ni - p_local[n - 1, i])
            if n == 0 and use_plenum:
                val += d_in_owned[i] * (p_ni - p_pl)

            for idx in range(p_start, p_end):
                g = local_ch_gap_indices[idx]
                ii = local_gap_from[g]
                jj = local_gap_to[g]
                nb = jj if i == ii else ii
                val += dzn * d_lat_local[n, g] * (p_ni - p_local[n, nb])

            ap_owned_out[n, i] = val

    return ap_pl_loc


@njit(cache=True)
def _mpi_accumulate_coarse_coeffs_local(
    n_owned: int,
    d_ax_owned: np.ndarray,
    d_comp_owned: np.ndarray,
    d_in_owned: np.ndarray,
    d_lat_local: np.ndarray,
    local_gap_is_owned: np.ndarray,
    local_gap_to_cgap: np.ndarray,
    owned_coarse_group: np.ndarray,
    n_grp: int,
    n_cgap: int,
    use_plenum: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Accumulate this rank's exact non-overlapping share of Galerkin coarse coefficients."""
    n_z = d_ax_owned.shape[0]
    n_local_gap = d_lat_local.shape[1]
    has_d_comp = d_comp_owned.shape[0] == n_z

    d_ax_c = np.zeros((n_z, n_grp), dtype=np.float64)
    d_comp_c = np.zeros((n_z, n_grp), dtype=np.float64)
    d_in_c = np.zeros(n_grp, dtype=np.float64)
    for i in range(n_owned):
        gc = owned_coarse_group[i]
        if use_plenum:
            d_in_c[gc] += d_in_owned[i]
        for n in range(n_z):
            d_ax_c[n, gc] += d_ax_owned[n, i]
            if has_d_comp:
                d_comp_c[n, gc] += d_comp_owned[n, i]

    d_lat_c = np.zeros((n_z, n_cgap), dtype=np.float64)
    for lg in range(n_local_gap):
        if local_gap_is_owned[lg] == 0:
            continue
        cg = local_gap_to_cgap[lg]
        if cg >= 0:
            for n in range(n_z):
                d_lat_c[n, cg] += d_lat_local[n, lg]

    return d_ax_c, d_comp_c, d_in_c, d_lat_c


@njit(cache=True)
def _assemble_coarse_coo_from_reduced(
    dz: np.ndarray,
    d_ax_c: np.ndarray,
    d_comp_c: np.ndarray,
    d_in_c: np.ndarray,
    d_lat_c: np.ndarray,
    use_plenum: bool,
    c_from: np.ndarray,
    c_to: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assemble global SPD Galerkin coarse operator A_c from allreduced coarse arrays."""
    n_z, n_grp = d_ax_c.shape
    n_cgap = c_from.shape[0]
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


@njit(cache=True)
def _mpi_restrict_owned_to_coarse(
    r_owned: np.ndarray,
    owned_coarse_group: np.ndarray,
    n_grp: int,
    r_c_local_out: np.ndarray,
) -> None:
    """Restrict owned residual entries into local coarse buffer `r_c_local_out`."""
    n_z, n_owned = r_owned.shape
    r_c_local_out.fill(0.0)
    for n in range(n_z):
        base = n * n_grp
        for i in range(n_owned):
            r_c_local_out[base + owned_coarse_group[i]] += r_owned[n, i]


@njit(cache=True)
def _mpi_prolong_add_owned(
    e_c: np.ndarray,
    owned_coarse_group: np.ndarray,
    n_grp: int,
    n_owned: int,
    z_local_inout: np.ndarray,
) -> None:
    n_z = z_local_inout.shape[0]
    for i in range(n_owned):
        gc = owned_coarse_group[i]
        for n in range(n_z):
            z_local_inout[n, i] += e_c[n * n_grp + gc]


@njit(cache=True, parallel=True)
def _mpi_prolong_add_owned_parallel(
    e_c: np.ndarray,
    owned_coarse_group: np.ndarray,
    n_grp: int,
    n_owned: int,
    z_local_inout: np.ndarray,
) -> None:
    n_z = z_local_inout.shape[0]
    for i in prange(n_owned):
        gc = owned_coarse_group[i]
        for n in range(n_z):
            z_local_inout[n, i] += e_c[n * n_grp + gc]


@njit(cache=True)
def _mpi_dot_owned(a: np.ndarray, b: np.ndarray, n_owned: int) -> float:
    n_z = a.shape[0]
    acc = 0.0
    for n in range(n_z):
        for i in range(n_owned):
            acc += a[n, i] * b[n, i]
    return acc


@njit(cache=True)
def _mpi_pcg_update_xr_owned(
    x_local: np.ndarray,
    r_owned: np.ndarray,
    p_local: np.ndarray,
    ap_owned: np.ndarray,
    alpha: float,
    n_owned: int,
) -> float:
    n_z = r_owned.shape[0]
    r_norm2 = 0.0
    for n in range(n_z):
        for i in range(n_owned):
            x_local[n, i] += alpha * p_local[n, i]
            rn = r_owned[n, i] - alpha * ap_owned[n, i]
            r_owned[n, i] = rn
            r_norm2 += rn * rn
    return r_norm2


@njit(cache=True)
def _mpi_pcg_update_p_owned(
    p_local: np.ndarray,
    z_local: np.ndarray,
    beta: float,
    n_owned: int,
) -> None:
    n_z = p_local.shape[0]
    for n in range(n_z):
        for i in range(n_owned):
            p_local[n, i] = z_local[n, i] + beta * p_local[n, i]


def solve_pressure_correction_2level_mpi(
    dz: NDArray[np.float64],
    part: SubdomainPartition,
    comm: ParallelCommunicator,
    mass_flow_local: NDArray[np.float64],
    cross_flow_local: NDArray[np.float64],
    d_ax_owned: NDArray[np.float64],
    d_lat_local: NDArray[np.float64],
    use_plenum: bool,
    d_in_owned: NDArray[np.float64],
    m_tot_target: float,
    owned_coarse_group: NDArray[np.int32],
    n_grp: int,
    c_from: NDArray[np.int32],
    c_to: NDArray[np.int32],
    local_gap_to_cgap: NDArray[np.int32],
    *,
    tol_rel: float = 1e-12,
    max_iter: int = 500,
    omega_s: float = 0.85,
    use_local_parallel: bool = False,
    cancel_event: threading.Event | None = None,
    mass_accum_owned: NDArray[np.float64] | None = None,
    d_comp_owned: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], float, bool]:
    """Distributed matrix-free PCG with symmetric 2-level V-cycle preconditioner over OpenMPI.

    Returns `(p_prime_local, p_plenum_prime, converged)` where `p_prime_local` has shape
    `(n_z, part.n_local_ch)` and is already halo-synchronized on `[:, n_owned:]`.
    """
    n_z = int(dz.shape[0])
    n_owned = part.n_owned
    n_local_ch = part.n_local_ch
    m_acc = mass_accum_owned if mass_accum_owned is not None else _EMPTY_2D
    dc_arr = d_comp_owned if d_comp_owned is not None else _EMPTY_2D

    build_fn = (
        _mpi_build_rhs_and_factor_line_tdma_parallel
        if (use_local_parallel and n_owned > 0)
        else _mpi_build_rhs_and_factor_line_tdma
    )
    b_owned, inv_piv, c_star, sub_diag, plenum_diag_loc, m0_sum_loc = build_fn(
        n_owned,
        dz,
        part.local_ch_gap_ptr,
        part.local_ch_gap_indices,
        part.local_ch_gap_sign,
        mass_flow_local,
        cross_flow_local,
        d_ax_owned,
        d_lat_local,
        use_plenum,
        d_in_owned,
        m_acc,
        dc_arr,
    )

    if use_plenum:
        pl_red = comm.allreduce_sum_array(
            np.array([plenum_diag_loc, m0_sum_loc], dtype=np.float64)
        )
        plenum_diag = float(pl_red[0])
        m0_sum = float(pl_red[1])
        b_pl = m_tot_target - m0_sum
        inv_pl_diag = (1.0 / plenum_diag) if plenum_diag > 1e-30 else 0.0
    else:
        b_pl = 0.0
        inv_pl_diag = 0.0

    b_norm2_loc = _mpi_dot_owned(b_owned, b_owned, n_owned)
    b_norm2 = comm.allreduce_sum_float(b_norm2_loc) + (b_pl * b_pl if use_plenum else 0.0)

    x_local = np.zeros((n_z, n_local_ch), dtype=np.float64)
    x_pl = 0.0
    if b_norm2 <= 1e-60:
        return x_local, 0.0, True

    # Assemble exact global Galerkin coarse operator A_c = P^T A P via single Allreduce(SUM)
    use_coarse = n_grp >= 1 and n_grp < part.n_ch_global
    lu_c = None
    n_c_unknowns = n_z * n_grp + (1 if use_plenum else 0)
    n_cgap = int(c_from.shape[0])
    if use_coarse:
        d_ax_c_loc, d_comp_c_loc, d_in_c_loc, d_lat_c_loc = _mpi_accumulate_coarse_coeffs_local(
            n_owned,
            d_ax_owned,
            dc_arr,
            d_in_owned,
            d_lat_local,
            part.local_gap_is_owned,
            local_gap_to_cgap,
            owned_coarse_group,
            n_grp,
            n_cgap,
            use_plenum,
        )
        sz_ax = n_z * n_grp
        sz_in = n_grp
        sz_lat = n_z * n_cgap
        packed_loc = np.empty(2 * sz_ax + sz_in + sz_lat, dtype=np.float64)
        packed_loc[:sz_ax] = d_ax_c_loc.ravel()
        packed_loc[sz_ax : 2 * sz_ax] = d_comp_c_loc.ravel()
        packed_loc[2 * sz_ax : 2 * sz_ax + sz_in] = d_in_c_loc
        if sz_lat > 0:
            packed_loc[2 * sz_ax + sz_in :] = d_lat_c_loc.ravel()
        packed_glob = comm.allreduce_sum_array(packed_loc)
        d_ax_c = packed_glob[:sz_ax].reshape(n_z, n_grp)
        d_comp_c = packed_glob[sz_ax : 2 * sz_ax].reshape(n_z, n_grp)
        d_in_c = packed_glob[2 * sz_ax : 2 * sz_ax + sz_in]
        d_lat_c = (
            packed_glob[2 * sz_ax + sz_in :].reshape(n_z, n_cgap)
            if sz_lat > 0
            else np.empty((n_z, 0), dtype=np.float64)
        )
        c_rows, c_cols, c_vals = _assemble_coarse_coo_from_reduced(
            dz, d_ax_c, d_comp_c, d_in_c, d_lat_c, use_plenum, c_from, c_to
        )
        mat_c = coo_matrix(
            (c_vals, (c_rows, c_cols)), shape=(n_c_unknowns, n_c_unknowns)
        ).tocsc()
        lu_c = splu(mat_c)

    tdma_fn = (
        _mpi_apply_line_tdma_parallel
        if (use_local_parallel and n_owned > 0)
        else _mpi_apply_line_tdma
    )
    matvec_fn = (
        _mpi_matvec_owned_parallel
        if (use_local_parallel and n_owned > 0)
        else _mpi_matvec_owned
    )
    prolong_fn = (
        _mpi_prolong_add_owned_parallel
        if (use_local_parallel and n_owned > 0)
        else _mpi_prolong_add_owned
    )

    r_owned = b_owned.copy()
    r_pl = b_pl
    z_local = np.zeros((n_z, n_local_ch), dtype=np.float64)
    z_tmp_local = np.zeros((n_z, n_local_ch), dtype=np.float64)
    r_tmp_owned = np.empty((n_z, n_owned), dtype=np.float64)
    az_owned = np.empty((n_z, n_owned), dtype=np.float64)
    ap_owned = np.empty((n_z, n_owned), dtype=np.float64)
    p_local = np.zeros((n_z, n_local_ch), dtype=np.float64)
    r_c_loc = np.empty(n_c_unknowns, dtype=np.float64)

    def _matvec(v_local: NDArray[np.float64], v_pl: float, out_owned: NDArray[np.float64], tag: int) -> float:
        part.exchange_channel_field_2d(comm, v_local, tag=tag)
        ap_pl_l = float(
            matvec_fn(
                n_owned,
                dz,
                part.local_gap_from,
                part.local_gap_to,
                part.local_ch_gap_ptr,
                part.local_ch_gap_indices,
                d_ax_owned,
                d_lat_local,
                use_plenum,
                d_in_owned,
                dc_arr,
                v_local,
                v_pl,
                out_owned,
            )
        )
        if use_plenum:
            return comm.allreduce_sum_float(ap_pl_l)
        return 0.0

    def _apply_precond(r_in: NDArray[np.float64], r_pl_in: float) -> float:
        # 1) Exact local axial Line-TDMA pre-smoother (zero MPI communication)
        tdma_fn(n_owned, r_in, inv_piv, c_star, sub_diag, omega_s, z_local)
        z_pl_val = (omega_s * r_pl_in * inv_pl_diag) if use_plenum else 0.0
        if lu_c is None:
            return z_pl_val

        # 2) Exact correction on global Galerkin coarse space A_c = P^T A P
        az_pl = _matvec(z_local, z_pl_val, az_owned, tag=201)
        if n_owned > 0:
            r_tmp_owned[:, :] = r_in - az_owned
        r_pl_tmp = r_pl_in - az_pl
        _mpi_restrict_owned_to_coarse(r_tmp_owned, owned_coarse_group, n_grp, r_c_loc)
        if use_plenum:
            r_c_loc[n_z * n_grp] = 0.0
        r_c_glob = comm.allreduce_sum_array(r_c_loc)
        if use_plenum:
            r_c_glob[n_z * n_grp] = r_pl_tmp
        e_c = np.ascontiguousarray(lu_c.solve(r_c_glob), dtype=np.float64)
        prolong_fn(e_c, owned_coarse_group, n_grp, n_owned, z_local)
        if use_plenum:
            z_pl_val += float(e_c[n_z * n_grp])

        # 3) Symmetric exact local axial Line-TDMA post-smoother
        az_pl = _matvec(z_local, z_pl_val, az_owned, tag=202)
        if n_owned > 0:
            r_tmp_owned[:, :] = r_in - az_owned
        r_pl_tmp = r_pl_in - az_pl
        tdma_fn(n_owned, r_tmp_owned, inv_piv, c_star, sub_diag, omega_s, z_tmp_local)
        if n_owned > 0:
            z_local[:, :n_owned] += z_tmp_local[:, :n_owned]
        if use_plenum:
            z_pl_val += omega_s * r_pl_tmp * inv_pl_diag
        return z_pl_val

    z_pl = _apply_precond(r_owned, r_pl)
    if n_owned > 0:
        p_local[:, :n_owned] = z_local[:, :n_owned]
    p_pl = z_pl
    rz = comm.allreduce_sum_float(_mpi_dot_owned(r_owned, z_local, n_owned)) + (
        r_pl * z_pl if use_plenum else 0.0
    )
    tol2 = tol_rel * tol_rel * b_norm2

    for pcg_it in range(max_iter):
        if cancel_event is not None and (pcg_it & 3) == 0:
            cancelled = comm.allreduce_or_bool(cancel_event.is_set())
            if cancelled:
                raise SimulationCancelledError(
                    "Simulation interrupted during the distributed 2-level PCG solver."
                )

        ap_pl = _matvec(p_local, p_pl, ap_owned, tag=203)
        p_ap = comm.allreduce_sum_float(_mpi_dot_owned(p_local, ap_owned, n_owned)) + (
            p_pl * ap_pl if use_plenum else 0.0
        )
        if p_ap <= 1e-60:
            break

        alpha = rz / p_ap
        r_norm2_loc = _mpi_pcg_update_xr_owned(x_local, r_owned, p_local, ap_owned, alpha, n_owned)
        if use_plenum:
            x_pl += alpha * p_pl
            r_pl -= alpha * ap_pl
        r_norm2 = comm.allreduce_sum_float(r_norm2_loc) + (r_pl * r_pl if use_plenum else 0.0)

        if r_norm2 <= tol2:
            part.exchange_channel_field_2d(comm, x_local, tag=204)
            return x_local, x_pl, True

        z_pl = _apply_precond(r_owned, r_pl)
        rz_new = comm.allreduce_sum_float(_mpi_dot_owned(r_owned, z_local, n_owned)) + (
            r_pl * z_pl if use_plenum else 0.0
        )
        if rz <= 1e-60:
            break
        beta = rz_new / rz
        _mpi_pcg_update_p_owned(p_local, z_local, beta, n_owned)
        if use_plenum:
            p_pl = z_pl + beta * p_pl
        rz = rz_new

    part.exchange_channel_field_2d(comm, x_local, tag=204)
    return x_local, x_pl, False
