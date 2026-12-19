"""Mapeamento espacial conservativo (`MeshMapper`) para acoplamento multifísico (v0.5.0).

Suporta:
  - Modo **fine-mesh 1:1** (`identity_1to1`, Vieira et al., 2020): zero erro de interpolação.
  - Sobreposição axial 1D exata (`build_axial_overlap_matrix`, `from_axial_grids`).
  - Sobreposição retangular 2D exata em CSR (`build_box_overlap_matrix`).
  - Malha 3D cartesiana (`from_cartesian_3d`, compatível com `openmc.RegularMesh`).
  - Malhas não-estruturadas célula-a-célula (`from_unstructured_cells`, OpenMC/Serpent IFC).
  - Nuvens de pontos (`from_point_cloud`, preCICE/OpenFOAM/OFFBEAT).

Todas as coordenadas e grandezas são estritamente SI (`m`, `W`, `W/m`, `kg/s`, `J/kg`, `K`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix, eye, kron
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class SessionCoordinates:
    """Coordenadas espaciais SI extraídas de uma `SubchannelSession`."""

    channel_bounds: NDArray[np.float64]      # (n_ch, 4) -> [x0, y0, x1, y1] [m]
    channel_centers_xy: NDArray[np.float64]  # (n_ch, 2) -> [cx, cy] [m]
    rod_xy: NDArray[np.float64] | None       # (n_rods, 2) ou None [m]
    z_nodes: NDArray[np.float64]             # (n_z + 1,) [m]
    z_centers: NDArray[np.float64]           # (n_z,) [m]
    dz: NDArray[np.float64]                  # (n_z,) [m]


def extract_session_coordinates(session: Any) -> SessionCoordinates:
    """Extrai limites 2D, centros XY e malha axial SI de `SubchannelSession`."""
    geom = session.geom
    z_nodes = np.ascontiguousarray(geom.z_nodes, dtype=np.float64)
    dz = np.ascontiguousarray(geom.dz, dtype=np.float64)
    z_centers = np.ascontiguousarray(0.5 * (z_nodes[:-1] + z_nodes[1:]), dtype=np.float64)
    n_ch = int(geom.n_ch)

    if getattr(session, "core_model", None) is not None:
        cm = session.core_model
        bounds = np.ascontiguousarray(cm.channel_bounds, dtype=np.float64)
        centers = np.ascontiguousarray(
            np.column_stack(
                [0.5 * (bounds[:, 0] + bounds[:, 2]), 0.5 * (bounds[:, 1] + bounds[:, 3])]
            ),
            dtype=np.float64,
        )
        rod_xy = np.ascontiguousarray(cm.rod_topology.rod_xy, dtype=np.float64)
        return SessionCoordinates(
            channel_bounds=bounds,
            channel_centers_xy=centers,
            rod_xy=rod_xy,
            z_nodes=z_nodes,
            z_centers=z_centers,
            dz=dz,
        )

    if getattr(session, "n_rods_side", None) is not None:
        n_r = int(session.n_rods_side)
        n_side = n_r + 1
        assy = getattr(session, "assembly", None)
        pitch = float(assy.pitch) if assy is not None else 12.6e-3
        w_dist = (
            float(assy.wall_distance)
            if (assy is not None and assy.wall_distance is not None)
            else 0.5 * pitch
        )
        widths = np.full(n_side, pitch, dtype=np.float64)
        widths[0] = w_dist
        widths[-1] = w_dist
        edges = np.zeros(n_side + 1, dtype=np.float64)
        edges[1:] = np.cumsum(widths)
        bounds = np.empty((n_ch, 4), dtype=np.float64)
        centers = np.empty((n_ch, 2), dtype=np.float64)
        for iy in range(n_side):
            for ix in range(n_side):
                ch = iy * n_side + ix
                x0, x1 = float(edges[ix]), float(edges[ix + 1])
                y0, y1 = float(edges[iy]), float(edges[iy + 1])
                bounds[ch] = (x0, y0, x1, y1)
                centers[ch] = (0.5 * (x0 + x1), 0.5 * (y0 + y1))
        rod_pos_1d = edges[1:-1]
        rod_xy = np.empty((n_r * n_r, 2), dtype=np.float64)
        for ry in range(n_r):
            for rx in range(n_r):
                rod_xy[ry * n_r + rx] = (float(rod_pos_1d[rx]), float(rod_pos_1d[ry]))
        return SessionCoordinates(
            channel_bounds=bounds,
            channel_centers_xy=centers,
            rod_xy=rod_xy,
            z_nodes=z_nodes,
            z_centers=z_centers,
            dz=dz,
        )

    # Fallback genérico (canal único / PSBT S1-S4)
    bounds = np.empty((n_ch, 4), dtype=np.float64)
    centers = np.empty((n_ch, 2), dtype=np.float64)
    side = np.sqrt(np.maximum(geom.area, 1.0e-12))
    x_cur = 0.0
    for i in range(n_ch):
        s_i = float(side[i])
        bounds[i] = (x_cur, 0.0, x_cur + s_i, s_i)
        centers[i] = (x_cur + 0.5 * s_i, 0.5 * s_i)
        x_cur += s_i
    return SessionCoordinates(
        channel_bounds=bounds,
        channel_centers_xy=centers,
        rod_xy=None,
        z_nodes=z_nodes,
        z_centers=z_centers,
        dz=dz,
    )


def _validate_monotonic_edges(edges: NDArray[np.float64], name: str) -> NDArray[np.float64]:
    arr = np.asarray(edges, dtype=np.float64).ravel()
    if arr.size < 2 or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} deve ter pelo menos 2 nós finitos.")
    if np.any(np.diff(arr) <= 0.0):
        raise ValueError(f"{name} deve ser estritamente crescente.")
    return np.ascontiguousarray(arr, dtype=np.float64)


def build_axial_overlap_matrix(
    z_src: NDArray[np.float64],
    z_dst: NDArray[np.float64],
) -> tuple[csr_matrix, csr_matrix]:
    """Constrói matrizes CSR `(W_cons, W_avg)` de sobreposição axial exata 1D.

    - ``W_cons`` (shape `(n_dst, n_src)`): projeta grandezas extensivas (soma das colunas = 1
      quando os intervalos de origem estão contidos no destino).
    - ``W_avg`` (shape `(n_dst, n_src)`): projeta grandezas intensivas (soma das linhas = 1
      para todo intervalo de destino com sobreposição).
    """
    zs = _validate_monotonic_edges(z_src, "z_src")
    zd = _validate_monotonic_edges(z_dst, "z_dst")
    n_s = int(zs.size - 1)
    n_d = int(zd.size - 1)

    rows: list[int] = []
    cols: list[int] = []
    overlaps: list[float] = []

    j = 0
    for i in range(n_d):
        d0 = float(zd[i])
        d1 = float(zd[i + 1])
        while j < n_s and float(zs[j + 1]) <= d0:
            j += 1
        k = j
        while k < n_s and float(zs[k]) < d1:
            ov = min(d1, float(zs[k + 1])) - max(d0, float(zs[k]))
            if ov > 0.0:
                rows.append(i)
                cols.append(k)
                overlaps.append(ov)
            k += 1

    ov_arr = np.asarray(overlaps, dtype=np.float64)
    rows_arr = np.asarray(rows, dtype=np.int32)
    cols_arr = np.asarray(cols, dtype=np.int32)

    if ov_arr.size == 0:
        empty = csr_matrix((n_d, n_s), dtype=np.float64)
        return empty, empty.copy()

    dz_src = np.diff(zs)
    w_cons_data = ov_arr / dz_src[cols_arr]
    w_cons = csr_matrix((w_cons_data, (rows_arr, cols_arr)), shape=(n_d, n_s), dtype=np.float64)

    ov_mat = csr_matrix((ov_arr, (rows_arr, cols_arr)), shape=(n_d, n_s), dtype=np.float64)
    row_sums = np.asarray(ov_mat.sum(axis=1)).ravel()
    inv_row = np.where(row_sums > 0.0, 1.0 / np.maximum(row_sums, 1.0e-30), 0.0)
    w_avg = csr_matrix((ov_arr * inv_row[rows_arr], (rows_arr, cols_arr)), shape=(n_d, n_s), dtype=np.float64)
    return w_cons, w_avg


def build_box_overlap_matrix(
    bounds_src: NDArray[np.float64],
    bounds_dst: NDArray[np.float64],
) -> tuple[csr_matrix, csr_matrix]:
    """Constrói matrizes CSR `(W_cons, W_avg)` de sobreposição retangular exata 2D.

    Cada linha de `bounds_src` / `bounds_dst` é `[x0, y0, x1, y1]` [m].
    """
    bs = np.asarray(bounds_src, dtype=np.float64)
    bd = np.asarray(bounds_dst, dtype=np.float64)
    if bs.ndim != 2 or bs.shape[1] != 4 or bd.ndim != 2 or bd.shape[1] != 4:
        raise ValueError("bounds_src e bounds_dst devem ter shape (n, 4) -> [x0, y0, x1, y1].")
    n_s = int(bs.shape[0])
    n_d = int(bd.shape[0])
    area_src = (bs[:, 2] - bs[:, 0]) * (bs[:, 3] - bs[:, 1])
    if np.any(area_src <= 0.0):
        raise ValueError("Todas as caixas em bounds_src devem ter área > 0.")

    # Indexação por ordenação em X para escalabilidade em núcleos grandes
    order_s = np.argsort(bs[:, 0], kind="mergesort")
    xs0_sorted = bs[order_s, 0]
    xs1_sorted = bs[order_s, 2]
    ys0_sorted = bs[order_s, 1]
    ys1_sorted = bs[order_s, 3]
    prefix_max_x1 = np.maximum.accumulate(xs1_sorted)

    rows: list[int] = []
    cols: list[int] = []
    ov_areas: list[float] = []

    for i in range(n_d):
        dx0 = float(bd[i, 0])
        dy0 = float(bd[i, 1])
        dx1 = float(bd[i, 2])
        dy1 = float(bd[i, 3])
        if dx1 <= dx0 or dy1 <= dy0:
            continue
        hi = int(np.searchsorted(xs0_sorted, dx1, side="left"))
        lo = int(np.searchsorted(prefix_max_x1, dx0, side="right"))
        if hi <= lo:
            continue
        sub_x0 = xs0_sorted[lo:hi]
        sub_x1 = xs1_sorted[lo:hi]
        sub_y0 = ys0_sorted[lo:hi]
        sub_y1 = ys1_sorted[lo:hi]
        ox = np.minimum(dx1, sub_x1) - np.maximum(dx0, sub_x0)
        oy = np.minimum(dy1, sub_y1) - np.maximum(dy0, sub_y0)
        hit = (ox > 0.0) & (oy > 0.0)
        if not np.any(hit):
            continue
        local_idx = np.nonzero(hit)[0]
        src_idx = order_s[lo + local_idx]
        ov_vals = ox[hit] * oy[hit]
        rows.extend([i] * int(src_idx.size))
        cols.extend(int(c) for c in src_idx)
        ov_areas.extend(float(v) for v in ov_vals)

    ov_arr = np.asarray(ov_areas, dtype=np.float64)
    rows_arr = np.asarray(rows, dtype=np.int32)
    cols_arr = np.asarray(cols, dtype=np.int32)
    if ov_arr.size == 0:
        empty = csr_matrix((n_d, n_s), dtype=np.float64)
        return empty, empty.copy()

    w_cons_data = ov_arr / area_src[cols_arr]
    w_cons = csr_matrix((w_cons_data, (rows_arr, cols_arr)), shape=(n_d, n_s), dtype=np.float64)

    ov_mat = csr_matrix((ov_arr, (rows_arr, cols_arr)), shape=(n_d, n_s), dtype=np.float64)
    row_sums = np.asarray(ov_mat.sum(axis=1)).ravel()
    inv_row = np.where(row_sums > 0.0, 1.0 / np.maximum(row_sums, 1.0e-30), 0.0)
    w_avg = csr_matrix((ov_arr * inv_row[rows_arr], (rows_arr, cols_arr)), shape=(n_d, n_s), dtype=np.float64)
    return w_cons, w_avg


class MeshMapper:
    """Operador esparso conservativo/intensivo entre malhas multifísicas (Anel 3)."""

    def __init__(
        self,
        w_cons: csr_matrix,
        w_avg: csr_matrix,
        *,
        mode: str = "conservative_mesh",
        n_src_axial: int | None = None,
        n_dst_axial: int | None = None,
        n_src_lateral: int | None = None,
        n_dst_lateral: int | None = None,
    ) -> None:
        if w_cons.shape != w_avg.shape:
            raise ValueError(
                f"w_cons {w_cons.shape} e w_avg {w_avg.shape} devem ter o mesmo shape."
            )
        self.w_cons: csr_matrix = w_cons.tocsr().astype(np.float64)
        self.w_avg: csr_matrix = w_avg.tocsr().astype(np.float64)
        self.mode = str(mode)
        self.n_dst = int(self.w_cons.shape[0])
        self.n_src = int(self.w_cons.shape[1])
        self.n_src_axial = n_src_axial
        self.n_dst_axial = n_dst_axial
        self.n_src_lateral = n_src_lateral
        self.n_dst_lateral = n_dst_lateral

    @classmethod
    def identity_1to1(
        cls,
        n_cells: int,
        *,
        n_axial: int | None = None,
        n_lateral: int | None = None,
    ) -> MeshMapper:
        """Modo *fine-mesh* 1:1 (Vieira et al., 2020): zero erro de interpolação espacial."""
        if n_cells < 1:
            raise ValueError(f"n_cells deve ser >= 1, recebido {n_cells}.")
        ident = eye(n_cells, format="csr", dtype=np.float64)
        return cls(
            ident,
            ident.copy(),
            mode="one_to_one",
            n_src_axial=n_axial,
            n_dst_axial=n_axial,
            n_src_lateral=n_lateral,
            n_dst_lateral=n_lateral,
        )

    @classmethod
    def from_axial_grids(
        cls,
        z_src: NDArray[np.float64],
        z_dst: NDArray[np.float64],
        n_lateral: int = 1,
    ) -> MeshMapper:
        """Cria mapeador 1D axial ou 3D extrudado com índices laterais coincidentes."""
        if n_lateral < 1:
            raise ValueError(f"n_lateral deve ser >= 1, recebido {n_lateral}.")
        wc_ax, wa_ax = build_axial_overlap_matrix(z_src, z_dst)
        if n_lateral == 1:
            return cls(
                wc_ax,
                wa_ax,
                mode="conservative_mesh",
                n_src_axial=int(wc_ax.shape[1]),
                n_dst_axial=int(wc_ax.shape[0]),
                n_src_lateral=1,
                n_dst_lateral=1,
            )
        id_lat = eye(n_lateral, format="csr", dtype=np.float64)
        return cls(
            kron(wc_ax, id_lat, format="csr"),
            kron(wa_ax, id_lat, format="csr"),
            mode="conservative_mesh",
            n_src_axial=int(wc_ax.shape[1]),
            n_dst_axial=int(wc_ax.shape[0]),
            n_src_lateral=n_lateral,
            n_dst_lateral=n_lateral,
        )

    @classmethod
    def from_cartesian_3d(
        cls,
        x_src: NDArray[np.float64],
        y_src: NDArray[np.float64],
        z_src: NDArray[np.float64],
        bounds_dst_xy: NDArray[np.float64],
        z_dst: NDArray[np.float64],
    ) -> MeshMapper:
        """Mapeador 3D para `openmc.RegularMesh` -> subcanais/elementos `(n_z, n_ch)`."""
        xs = _validate_monotonic_edges(x_src, "x_src")
        ys = _validate_monotonic_edges(y_src, "y_src")
        zs = _validate_monotonic_edges(z_src, "z_src")
        zd = _validate_monotonic_edges(z_dst, "z_dst")
        nx_s = int(xs.size - 1)
        ny_s = int(ys.size - 1)
        bounds_src = np.empty((ny_s * nx_s, 4), dtype=np.float64)
        for iy in range(ny_s):
            for ix in range(nx_s):
                bounds_src[iy * nx_s + ix] = (xs[ix], ys[iy], xs[ix + 1], ys[iy + 1])

        wc_xy, wa_xy = build_box_overlap_matrix(bounds_src, bounds_dst_xy)
        wc_ax, wa_ax = build_axial_overlap_matrix(zs, zd)
        return cls(
            kron(wc_ax, wc_xy, format="csr"),
            kron(wa_ax, wa_xy, format="csr"),
            mode="conservative_mesh",
            n_src_axial=int(wc_ax.shape[1]),
            n_dst_axial=int(wc_ax.shape[0]),
            n_src_lateral=int(wc_xy.shape[1]),
            n_dst_lateral=int(wc_xy.shape[0]),
        )

    @classmethod
    def from_unstructured_cells(
        cls,
        src_centroids: NDArray[np.float64],
        dst_centroids: NDArray[np.float64],
        src_volumes: NDArray[np.float64] | None = None,
        dst_volumes: NDArray[np.float64] | None = None,
        *,
        cell_map: NDArray[np.int32] | None = None,
        k_nearest: int = 4,
    ) -> MeshMapper:
        """Mapeador para malhas não-estruturadas (OpenMC `UnstructuredMesh` / Serpent IFC).

        Se `cell_map` for fornecido (shape `(n_src,)` indicando o índice destino de cada célula
        origem), constrói mapeamento exato conservativo célula-a-célula. Caso contrário, usa
        projeção conservativa pelos `k_nearest` vizinhos mais próximos ponderada pelo inverso da
        distância com normalização exata de coluna (`W_cons`) e linha (`W_avg`).
        """
        cs = np.asarray(src_centroids, dtype=np.float64)
        cd = np.asarray(dst_centroids, dtype=np.float64)
        if cs.ndim != 2 or cd.ndim != 2 or cs.shape[1] != cd.shape[1]:
            raise ValueError("Centroides devem ser 2D com mesma dimensão espacial.")
        n_s = int(cs.shape[0])
        n_d = int(cd.shape[0])

        if cell_map is not None:
            cm = np.asarray(cell_map, dtype=np.int32).ravel()
            if cm.shape != (n_s,) or np.any(cm < 0) or np.any(cm >= n_d):
                raise ValueError("cell_map inválido para (n_src, n_dst).")
            rows = cm
            cols = np.arange(n_s, dtype=np.int32)
            w_cons = csr_matrix((np.ones(n_s, dtype=np.float64), (rows, cols)), shape=(n_d, n_s))
            if src_volumes is not None:
                vs = np.asarray(src_volumes, dtype=np.float64).ravel()
                w_vol = csr_matrix((np.maximum(vs, 0.0), (rows, cols)), shape=(n_d, n_s))
            else:
                w_vol = w_cons.copy()
            rsum = np.asarray(w_vol.sum(axis=1)).ravel()
            inv_r = np.where(rsum > 0.0, 1.0 / np.maximum(rsum, 1.0e-30), 0.0)
            w_avg = csr_matrix((w_vol.data * inv_r[w_vol.tocoo().row], (rows, cols)), shape=(n_d, n_s))
            mode = "one_to_one" if (n_s == n_d and np.array_equal(cm, np.arange(n_s))) else "unstructured"
            return cls(w_cons, w_avg, mode=mode)

        k_eff = min(max(int(k_nearest), 1), n_d)
        tree_d = cKDTree(cd)
        dists, idxs = tree_d.query(cs, k=k_eff)
        if k_eff == 1:
            dists = dists[:, None]
            idxs = idxs[:, None]
        raw_w = 1.0 / np.maximum(dists, 1.0e-12)
        if dst_volumes is not None:
            vd = np.maximum(np.asarray(dst_volumes, dtype=np.float64).ravel(), 1.0e-30)
            raw_w = raw_w * vd[idxs]
        col_sum = np.maximum(np.sum(raw_w, axis=1, keepdims=True), 1.0e-30)
        w_cons_dense_vals = raw_w / col_sum

        rows_c = idxs.ravel().astype(np.int32)
        cols_c = np.repeat(np.arange(n_s, dtype=np.int32), k_eff)
        w_cons = csr_matrix(
            (w_cons_dense_vals.ravel(), (rows_c, cols_c)), shape=(n_d, n_s), dtype=np.float64
        )

        # Para campos intensivos (W_avg), consulta a partir dos destinos garante soma de linhas = 1
        k_avg = min(max(int(k_nearest), 1), n_s)
        tree_s = cKDTree(cs)
        d_s, idx_s = tree_s.query(cd, k=k_avg)
        if k_avg == 1:
            d_s = d_s[:, None]
            idx_s = idx_s[:, None]
        rw_s = 1.0 / np.maximum(d_s, 1.0e-12)
        exact_hit = d_s[:, 0] <= 1.0e-12
        if np.any(exact_hit):
            rw_s[exact_hit, :] = 0.0
            rw_s[exact_hit, 0] = 1.0
        r_sum = np.maximum(np.sum(rw_s, axis=1, keepdims=True), 1.0e-30)
        w_avg_vals = rw_s / r_sum
        rows_a = np.repeat(np.arange(n_d, dtype=np.int32), k_avg)
        cols_a = idx_s.ravel().astype(np.int32)
        w_avg = csr_matrix((w_avg_vals.ravel(), (rows_a, cols_a)), shape=(n_d, n_s), dtype=np.float64)
        return cls(w_cons, w_avg, mode="unstructured")

    @classmethod
    def from_point_cloud(
        cls,
        coords_src: NDArray[np.float64],
        coords_dst: NDArray[np.float64],
        *,
        method: str = "inverse_distance",
        k_nearest: int = 4,
    ) -> MeshMapper:
        """Mapeador para nuvens de vértices (preCICE / OpenFOAM / OFFBEAT)."""
        m_key = method.strip().lower()
        if m_key not in ("nearest", "inverse_distance"):
            raise ValueError(f"method inválido: '{method}'. Use 'nearest' ou 'inverse_distance'.")
        k_eff = 1 if m_key == "nearest" else int(k_nearest)
        return cls.from_unstructured_cells(
            coords_src, coords_dst, k_nearest=k_eff
        )

    def _flatten_src(self, arr: NDArray[np.float64]) -> tuple[NDArray[np.float64], bool]:
        a = np.asarray(arr, dtype=np.float64)
        if a.ndim == 1 and a.shape[0] == self.n_src:
            return a, False
        if a.size == self.n_src:
            return a.ravel(), True
        raise ValueError(
            f"Shape de origem incompatível: recebido {a.shape} (size={a.size}), esperado size={self.n_src}."
        )

    def _reshape_dst(self, flat: NDArray[np.float64], was_nd: bool) -> NDArray[np.float64]:
        if was_nd and self.n_dst_axial is not None and self.n_dst_lateral is not None:
            if self.n_dst_axial * self.n_dst_lateral == self.n_dst:
                return np.ascontiguousarray(
                    flat.reshape((self.n_dst_axial, self.n_dst_lateral)), dtype=np.float64
                )
        return np.ascontiguousarray(flat, dtype=np.float64)

    def map_power_total_w(self, p_src_w: NDArray[np.float64]) -> NDArray[np.float64]:
        """Projeta potência extensiva [W] garantindo conservação integral."""
        flat, was_nd = self._flatten_src(p_src_w)
        out = np.asarray(self.w_cons @ flat, dtype=np.float64)
        return self._reshape_dst(out, was_nd)

    def map_linear_power(
        self,
        q_prime_src: NDArray[np.float64],
        dz_src: NDArray[np.float64],
        dz_dst: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Projeta potência linear [W/m] conservando exatamente a integral `sum(q' * dz)`."""
        q_arr = np.asarray(q_prime_src, dtype=np.float64)
        dzs = np.asarray(dz_src, dtype=np.float64).ravel()
        dzd = np.asarray(dz_dst, dtype=np.float64).ravel()
        if q_arr.ndim == 2:
            p_src = q_arr * dzs[:, None]
            p_dst = self.map_power_total_w(p_src)
            if p_dst.ndim == 2:
                return np.ascontiguousarray(p_dst / dzd[:, None], dtype=np.float64)
            return np.ascontiguousarray(
                p_dst.reshape(dzd.size, -1) / dzd[:, None], dtype=np.float64
            )
        p_src_1d = q_arr.ravel() * dzs
        p_dst_1d = self.map_power_total_w(p_src_1d)
        return np.ascontiguousarray(p_dst_1d / dzd, dtype=np.float64)

    def map_mass_flow(self, m_src: NDArray[np.float64]) -> NDArray[np.float64]:
        """Projeta vazão mássica extensiva [kg/s] conservando a soma total."""
        flat, was_nd = self._flatten_src(m_src)
        out = np.asarray(self.w_cons @ flat, dtype=np.float64)
        return self._reshape_dst(out, was_nd)

    def map_intensive_field(self, field_src: NDArray[np.float64]) -> NDArray[np.float64]:
        """Projeta campo intensivo (T, rho, P, HTC) preservando constantes e limites."""
        flat, was_nd = self._flatten_src(field_src)
        out = np.asarray(self.w_avg @ flat, dtype=np.float64)
        return self._reshape_dst(out, was_nd)

    def map_mass_weighted_enthalpy(
        self,
        m_src: NDArray[np.float64],
        h_src: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Projeta `(m_dot, h)` conservando simultaneamente `sum(m_dot)` e `sum(m_dot * h)`."""
        m_flat, was_nd = self._flatten_src(m_src)
        h_flat, _ = self._flatten_src(h_src)
        e_src = m_flat * h_flat
        m_dst = np.asarray(self.w_cons @ m_flat, dtype=np.float64)
        e_dst = np.asarray(self.w_cons @ e_src, dtype=np.float64)
        h_avg_fallback = np.asarray(self.w_avg @ h_flat, dtype=np.float64)
        h_dst = np.where(np.abs(m_dst) > 1.0e-30, e_dst / np.where(np.abs(m_dst) > 1.0e-30, m_dst, 1.0), h_avg_fallback)
        return self._reshape_dst(m_dst, was_nd), self._reshape_dst(h_dst, was_nd)

    @staticmethod
    def power_conservation_error(
        p_src: NDArray[np.float64],
        p_dst: NDArray[np.float64],
        *,
        dz_src: NDArray[np.float64] | None = None,
        dz_dst: NDArray[np.float64] | None = None,
    ) -> float:
        """Erro relativo integral de conservação entre campos de potência origem e destino."""
        ps = np.asarray(p_src, dtype=np.float64)
        pd = np.asarray(p_dst, dtype=np.float64)
        if dz_src is not None:
            dzs = np.asarray(dz_src, dtype=np.float64).ravel()
            tot_s = float(np.sum(ps * dzs[:, None])) if ps.ndim == 2 else float(np.sum(ps * dzs))
        else:
            tot_s = float(np.sum(ps))
        if dz_dst is not None:
            dzd = np.asarray(dz_dst, dtype=np.float64).ravel()
            tot_d = float(np.sum(pd * dzd[:, None])) if pd.ndim == 2 else float(np.sum(pd * dzd))
        else:
            tot_d = float(np.sum(pd))
        return abs(tot_d - tot_s) / max(abs(tot_s), 1.0e-30)

    def verify_conservation(
        self,
        p_src: NDArray[np.float64],
        p_dst: NDArray[np.float64],
        *,
        dz_src: NDArray[np.float64] | None = None,
        dz_dst: NDArray[np.float64] | None = None,
        tol: float = 1.0e-12,
    ) -> float:
        """Retorna erro relativo de conservação e lança `ValueError` se exceder `tol`."""
        err = self.power_conservation_error(p_src, p_dst, dz_src=dz_src, dz_dst=dz_dst)
        if err > tol:
            raise ValueError(
                f"Violação de conservação no MeshMapper ({self.mode}): "
                f"erro relativo = {err:.3e} > tol = {tol:.3e}."
            )
        return err
