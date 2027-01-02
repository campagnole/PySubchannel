"""2D lateral CSR graph partitioner and 1-ring halo subdomain builder (Ring 1).

Partitions the planar subchannel set `{0, ..., n_ch - 1}` across `P` MPI ranks while
keeping the full axial column (`n_z` cells) of each owned subchannel rank-local so that:
  - axial Line-TDMA smoothers execute 100% locally with zero axial communication;
  - inter-rank coupling occurs solely across cut lateral gaps via 1-ring halo exchanges.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pysubchannel.backends.parallel import (
    VALID_MPI_PARTITIONERS,
    ParallelCommunicator,
    is_pymetis_available,
)
from pysubchannel.core.geometry import SubchannelGeometry


def _partition_contiguous(n_ch: int, n_ranks: int) -> NDArray[np.int32]:
    owner = np.empty(n_ch, dtype=np.int32)
    base = n_ch // n_ranks
    rem = n_ch % n_ranks
    cursor = 0
    for r in range(n_ranks):
        cnt = base + (1 if r < rem else 0)
        owner[cursor : cursor + cnt] = r
        cursor += cnt
    return owner


def _find_pseudo_peripheral_seed(
    nodes: NDArray[np.int32],
    allowed_mask: NDArray[np.int8],
    gap_from: NDArray[np.int32],
    gap_to: NDArray[np.int32],
    ch_gap_ptr: NDArray[np.int32],
    ch_gap_indices: NDArray[np.int32],
) -> int:
    """Two-pass BFS pseudo-peripheral node finder (deterministic Cuthill-McKee seed)."""
    seed = int(nodes[0])
    # Pick lowest-degree node as initial seed
    best_deg = int(ch_gap_ptr[seed + 1] - ch_gap_ptr[seed])
    for u_int in nodes:
        u = int(u_int)
        d = int(ch_gap_ptr[u + 1] - ch_gap_ptr[u])
        if d < best_deg:
            best_deg = d
            seed = u

    for _ in range(2):
        visited: set[int] = {seed}
        q: deque[int] = deque([seed])
        last = seed
        while q:
            u = q.popleft()
            last = u
            for idx in range(int(ch_gap_ptr[u]), int(ch_gap_ptr[u + 1])):
                g = int(ch_gap_indices[idx])
                ii = int(gap_from[g])
                jj = int(gap_to[g])
                nb = jj if u == ii else ii
                if allowed_mask[nb] != 0 and nb not in visited:
                    visited.add(nb)
                    q.append(nb)
        seed = last
    return seed


def _partition_subset_bfs(
    subset: NDArray[np.int32],
    target_ranks: list[int],
    n_ch: int,
    gap_from: NDArray[np.int32],
    gap_to: NDArray[np.int32],
    ch_gap_ptr: NDArray[np.int32],
    ch_gap_indices: NDArray[np.int32],
) -> dict[int, int]:
    """Deterministically partition a subset of subchannels across `target_ranks` via BFS order."""
    n_sub = int(subset.shape[0])
    k = len(target_ranks)
    if n_sub == 0 or k == 0:
        return {}
    if k == 1:
        return {int(u): target_ranks[0] for u in subset}

    allowed = np.zeros(n_ch, dtype=np.int8)
    allowed[subset] = 1

    # Produce a deterministic locality-preserving BFS traversal over all connected components
    visited = np.zeros(n_ch, dtype=np.int8)
    ordered: list[int] = []
    remaining = subset
    while remaining.size > 0:
        seed = _find_pseudo_peripheral_seed(
            remaining, allowed, gap_from, gap_to, ch_gap_ptr, ch_gap_indices
        )
        visited[seed] = 1
        q: deque[int] = deque([seed])
        while q:
            u = q.popleft()
            ordered.append(u)
            nbs: list[int] = []
            for idx in range(int(ch_gap_ptr[u]), int(ch_gap_ptr[u + 1])):
                g = int(ch_gap_indices[idx])
                ii = int(gap_from[g])
                jj = int(gap_to[g])
                nb = jj if u == ii else ii
                if allowed[nb] != 0 and visited[nb] == 0:
                    visited[nb] = 1
                    nbs.append(nb)
            # Sort neighbors by degree then index for deterministic low-cut wavefronts
            nbs.sort(key=lambda x: (int(ch_gap_ptr[x + 1] - ch_gap_ptr[x]), x))
            q.extend(nbs)
        remaining = subset[visited[subset] == 0]

    # Slice the locality-ordered sequence into exact balanced quotas
    base = n_sub // k
    rem = n_sub % k
    mapping: dict[int, int] = {}
    cursor = 0
    for idx_r, r in enumerate(target_ranks):
        cnt = base + (1 if idx_r < rem else 0)
        for u in ordered[cursor : cursor + cnt]:
            mapping[u] = r
        cursor += cnt
    return mapping


def _partition_coarse_group(geom: SubchannelGeometry, n_ranks: int) -> NDArray[np.int32]:
    """Assembly/coarse-group-aligned weighted partitioning with balanced load and low cut."""
    n_ch = geom.n_ch
    cg = geom.coarse_group
    if cg.size != n_ch or n_ch == 0:
        return _partition_graph_bfs(geom, n_ranks)

    uniq, inv = np.unique(cg, return_inverse=True)
    n_grp = int(uniq.shape[0])
    if n_grp <= 1:
        return _partition_graph_bfs(geom, n_ranks)

    grp_members: list[list[int]] = [[] for _ in range(n_grp)]
    for i in range(n_ch):
        grp_members[int(inv[i])].append(i)
    grp_weights = np.array([len(m) for m in grp_members], dtype=np.int32)

    # If there are fewer coarse groups than ranks, assign ranks proportionally to group weights
    # and split multi-rank groups internally via balanced BFS.
    if n_grp < n_ranks:
        rank_counts = np.ones(n_grp, dtype=np.int32)
        extra = n_ranks - n_grp
        for _ in range(extra):
            # Give an extra rank to the group with highest subchannels-per-rank ratio
            ratios = grp_weights.astype(np.float64) / rank_counts.astype(np.float64)
            # Only split a group if it has more channels than assigned ranks
            candidates = np.where(grp_weights > rank_counts)[0]
            if candidates.size == 0:
                break
            best_g = int(candidates[int(np.argmax(ratios[candidates]))])
            rank_counts[best_g] += 1

        owner = np.zeros(n_ch, dtype=np.int32)
        r_cursor = 0
        for g_id in range(n_grp):
            k = int(rank_counts[g_id])
            sub_ranks = list(range(r_cursor, r_cursor + k))
            r_cursor += k
            sub_arr = np.asarray(grp_members[g_id], dtype=np.int32)
            sub_map = _partition_subset_bfs(
                sub_arr,
                sub_ranks,
                n_ch,
                geom.gap_from,
                geom.gap_to,
                geom.ch_gap_ptr,
                geom.ch_gap_indices,
            )
            for u, r in sub_map.items():
                owner[u] = r
        return owner

    # Build inter-group adjacency graph weighted by number of shared gaps
    grp_adj: list[dict[int, int]] = [{} for _ in range(n_grp)]
    for g in range(geom.n_gap):
        ga = int(inv[int(geom.gap_from[g])])
        gb = int(inv[int(geom.gap_to[g])])
        if ga != gb:
            grp_adj[ga][gb] = grp_adj[ga].get(gb, 0) + 1
            grp_adj[gb][ga] = grp_adj[gb].get(ga, 0) + 1

    # Order coarse groups via BFS on the group graph for spatial locality
    visited_g = [False] * n_grp
    ordered_groups: list[int] = []
    for seed in range(n_grp):
        if visited_g[seed]:
            continue
        visited_g[seed] = True
        q: deque[int] = deque([seed])
        while q:
            u = q.popleft()
            ordered_groups.append(u)
            nbs = sorted(grp_adj[u].keys(), key=lambda x: (-grp_adj[u][x], x))
            for nb in nbs:
                if not visited_g[nb]:
                    visited_g[nb] = True
                    q.append(nb)

    # Greedy contiguous prefix-sum assignment over locality-ordered groups
    target_per_rank = float(n_ch) / float(n_ranks)
    grp_owner = np.full(n_grp, -1, dtype=np.int32)
    cur_rank = 0
    cum_w = 0
    for idx_g, g_id in enumerate(ordered_groups):
        remaining_groups = n_grp - idx_g
        remaining_ranks = n_ranks - cur_rank
        if remaining_groups == remaining_ranks and cur_rank < n_ranks - 1 and cum_w > 0:
            cur_rank += 1
        elif (
            cur_rank < n_ranks - 1
            and cum_w >= (cur_rank + 1) * target_per_rank - 0.5 * float(grp_weights[g_id])
            and cum_w > cur_rank * target_per_rank
        ):
            cur_rank += 1
        grp_owner[g_id] = cur_rank
        cum_w += int(grp_weights[g_id])

    owner = np.empty(n_ch, dtype=np.int32)
    for i in range(n_ch):
        owner[i] = grp_owner[int(inv[i])]
    return owner


def _partition_graph_bfs(geom: SubchannelGeometry, n_ranks: int) -> NDArray[np.int32]:
    n_ch = geom.n_ch
    all_nodes = np.arange(n_ch, dtype=np.int32)
    mapping = _partition_subset_bfs(
        all_nodes,
        list(range(n_ranks)),
        n_ch,
        geom.gap_from,
        geom.gap_to,
        geom.ch_gap_ptr,
        geom.ch_gap_indices,
    )
    owner = np.empty(n_ch, dtype=np.int32)
    for i in range(n_ch):
        owner[i] = mapping[i]
    return owner


def _partition_metis(geom: SubchannelGeometry, n_ranks: int) -> NDArray[np.int32]:
    if not is_pymetis_available() or geom.n_ch <= n_ranks:
        return _partition_graph_bfs(geom, n_ranks)
    import pymetis  # noqa: PLC0415

    adj: list[list[int]] = []
    for i in range(geom.n_ch):
        nbs: list[int] = []
        for idx in range(int(geom.ch_gap_ptr[i]), int(geom.ch_gap_ptr[i + 1])):
            g = int(geom.ch_gap_indices[idx])
            ii = int(geom.gap_from[g])
            jj = int(geom.gap_to[g])
            nbs.append(jj if i == ii else ii)
        adj.append(nbs)
    _, membership = pymetis.part_graph(int(n_ranks), adjacency=adj)
    return np.ascontiguousarray(np.asarray(membership, dtype=np.int32))


def partition_subchannels(
    geom: SubchannelGeometry,
    n_ranks: int,
    *,
    method: str = "auto",
) -> NDArray[np.int32]:
    """Partition `0..n_ch-1` into `n_ranks` disjoint lateral subdomains.

    Returns `owner_rank` (`int32`, shape `(n_ch,)`) with values in `[0, n_ranks - 1]`.
    """
    m = method.strip().lower()
    if m not in VALID_MPI_PARTITIONERS:
        raise ValueError(
            f"Invalid mpi partitioner '{method}'. Expected one of {sorted(VALID_MPI_PARTITIONERS)}."
        )
    n_ch = geom.n_ch
    p = max(int(n_ranks), 1)
    if p == 1 or n_ch == 0:
        return np.zeros(n_ch, dtype=np.int32)
    if p >= n_ch:
        return np.arange(n_ch, dtype=np.int32)

    if m == "contiguous":
        return _partition_contiguous(n_ch, p)
    if m == "graph_bfs":
        return _partition_graph_bfs(geom, p)
    if m == "coarse_group":
        return _partition_coarse_group(geom, p)
    if m == "metis":
        return _partition_metis(geom, p)

    # method == "auto": prefer coarse_group when geometry provides assembly/coarse groups
    if geom.coarse_group.size == n_ch and int(np.unique(geom.coarse_group).size) >= 2:
        return _partition_coarse_group(geom, p)
    return _partition_graph_bfs(geom, p)


def compute_edge_cut(geom: SubchannelGeometry, owner_rank: NDArray[np.int32]) -> int:
    """Count the number of lateral gaps crossing distinct MPI ranks."""
    if geom.n_gap == 0:
        return 0
    return int(np.sum(owner_rank[geom.gap_from] != owner_rank[geom.gap_to]))


@dataclass(frozen=True)
class SubdomainPartition:
    """Per-rank lateral subdomain topology and deterministic 1-ring halo schedule."""

    rank: int
    n_ranks: int
    n_ch_global: int
    n_gap_global: int
    owner_rank: NDArray[np.int32]
    owned_global: NDArray[np.int32]
    halo_global: NDArray[np.int32]
    local_to_global_ch: NDArray[np.int32]
    global_to_local_ch: NDArray[np.int32]
    local_to_global_gap: NDArray[np.int32]
    local_gap_from: NDArray[np.int32]
    local_gap_to: NDArray[np.int32]
    local_gap_is_owned: NDArray[np.int8]
    local_ch_gap_ptr: NDArray[np.int32]
    local_ch_gap_indices: NDArray[np.int32]
    local_ch_gap_sign: NDArray[np.int8]
    send_neighbors: tuple[int, ...]
    send_local_indices: dict[int, NDArray[np.int32]]
    recv_neighbors: tuple[int, ...]
    recv_local_indices: dict[int, NDArray[np.int32]]
    edge_cut_global: int

    @property
    def n_owned(self) -> int:
        return int(self.owned_global.shape[0])

    @property
    def n_halo(self) -> int:
        return int(self.halo_global.shape[0])

    @property
    def n_local_ch(self) -> int:
        return int(self.local_to_global_ch.shape[0])

    @property
    def n_local_gap(self) -> int:
        return int(self.local_to_global_gap.shape[0])

    def exchange_channel_field_2d(
        self,
        comm: ParallelCommunicator,
        arr_local: NDArray[np.float64],
        *,
        tag: int = 10,
    ) -> None:
        """Synchronize halo columns `arr_local[:, n_owned:]` in place across neighbor ranks."""
        if self.n_ranks <= 1 or (not self.send_neighbors and not self.recv_neighbors):
            return
        n_rows = int(arr_local.shape[0])
        send_bufs: dict[int, NDArray[np.float64]] = {
            peer: np.ascontiguousarray(arr_local[:, self.send_local_indices[peer]], dtype=np.float64)
            for peer in self.send_neighbors
        }
        recv_shapes: dict[int, tuple[int, ...]] = {
            peer: (n_rows, int(self.recv_local_indices[peer].shape[0]))
            for peer in self.recv_neighbors
        }
        received = comm.exchange_halos_f64(send_bufs, recv_shapes, tag=tag)
        for peer, buf in received.items():
            arr_local[:, self.recv_local_indices[peer]] = buf

    def exchange_channel_field_1d(
        self,
        comm: ParallelCommunicator,
        arr_local: NDArray[np.float64],
        *,
        tag: int = 11,
    ) -> None:
        """Synchronize halo entries `arr_local[n_owned:]` in place across neighbor ranks."""
        if self.n_ranks <= 1 or (not self.send_neighbors and not self.recv_neighbors):
            return
        send_bufs: dict[int, NDArray[np.float64]] = {
            peer: np.ascontiguousarray(arr_local[self.send_local_indices[peer]], dtype=np.float64)
            for peer in self.send_neighbors
        }
        recv_shapes: dict[int, tuple[int, ...]] = {
            peer: (int(self.recv_local_indices[peer].shape[0]),)
            for peer in self.recv_neighbors
        }
        received = comm.exchange_halos_f64(send_bufs, recv_shapes, tag=tag)
        for peer, buf in received.items():
            arr_local[self.recv_local_indices[peer]] = buf

    def gather_channel_field_2d(
        self,
        comm: ParallelCommunicator,
        arr_owned: NDArray[np.float64],
        *,
        root: int = 0,
    ) -> NDArray[np.float64] | None:
        """Gather owned columns `(n_rows, n_owned)` into global `(n_rows, n_ch_global)` on `root`."""
        payload = (
            self.owned_global,
            np.ascontiguousarray(arr_owned[:, : self.n_owned], dtype=np.float64),
        )
        gathered = comm.gather(payload, root=root)
        if gathered is None:
            return None
        n_rows = int(arr_owned.shape[0])
        out = np.empty((n_rows, self.n_ch_global), dtype=np.float64)
        for g_idx, vals in gathered:
            if g_idx.size > 0:
                out[:, g_idx] = vals
        return out

    def allgather_channel_field_2d(
        self,
        comm: ParallelCommunicator,
        arr_owned: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Allgather owned columns `(n_rows, n_owned)` into global `(n_rows, n_ch_global)`."""
        payload = (
            self.owned_global,
            np.ascontiguousarray(arr_owned[:, : self.n_owned], dtype=np.float64),
        )
        gathered = comm.allgather(payload)
        n_rows = int(arr_owned.shape[0])
        out = np.empty((n_rows, self.n_ch_global), dtype=np.float64)
        for g_idx, vals in gathered:
            if g_idx.size > 0:
                out[:, g_idx] = vals
        return out

    def allgather_gap_field_2d(
        self,
        comm: ParallelCommunicator,
        arr_local_gap: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Allgather uniquely owned local gap columns into global `(n_rows, n_gap_global)`."""
        owned_mask = self.local_gap_is_owned != 0
        g_idx = self.local_to_global_gap[owned_mask]
        vals = np.ascontiguousarray(arr_local_gap[:, owned_mask], dtype=np.float64)
        gathered = comm.allgather((g_idx, vals))
        n_rows = int(arr_local_gap.shape[0])
        out = np.empty((n_rows, self.n_gap_global), dtype=np.float64)
        for gi, v in gathered:
            if gi.size > 0:
                out[:, gi] = v
        return out


def build_subdomain_partition(
    geom: SubchannelGeometry,
    rank: int,
    n_ranks: int,
    *,
    method: str = "auto",
    owner_rank: NDArray[np.int32] | None = None,
) -> SubdomainPartition:
    """Build rank `rank`'s local subdomain, CSR adjacency, and exact 1-ring halo schedule."""
    r = int(rank)
    p = max(int(n_ranks), 1)
    n_ch = geom.n_ch
    n_gap = geom.n_gap

    owners = (
        partition_subchannels(geom, p, method=method)
        if owner_rank is None
        else np.ascontiguousarray(owner_rank, dtype=np.int32)
    )
    if owners.shape != (n_ch,):
        raise ValueError(f"owner_rank must have shape ({n_ch},), got {owners.shape}.")

    owned_global = np.ascontiguousarray(np.flatnonzero(owners == r), dtype=np.int32)
    n_owned = int(owned_global.shape[0])

    # Identify all gaps touching at least one owned subchannel and all 1-ring halo channels
    local_gap_list: list[int] = []
    halo_set: set[int] = set()
    send_to_peer_globals: dict[int, set[int]] = {}
    recv_from_peer_globals: dict[int, set[int]] = {}

    for g in range(n_gap):
        ii = int(geom.gap_from[g])
        jj = int(geom.gap_to[g])
        ri = int(owners[ii])
        rj = int(owners[jj])
        if ri == r or rj == r:
            local_gap_list.append(g)
            if ri == r and rj != r:
                halo_set.add(jj)
                send_to_peer_globals.setdefault(rj, set()).add(ii)
                recv_from_peer_globals.setdefault(rj, set()).add(jj)
            elif rj == r and ri != r:
                halo_set.add(ii)
                send_to_peer_globals.setdefault(ri, set()).add(jj)
                recv_from_peer_globals.setdefault(ri, set()).add(ii)

    halo_global = np.ascontiguousarray(sorted(halo_set), dtype=np.int32)
    local_to_global_ch = np.ascontiguousarray(
        np.concatenate([owned_global, halo_global]), dtype=np.int32
    )
    global_to_local_ch = np.full(n_ch, -1, dtype=np.int32)
    if local_to_global_ch.size > 0:
        global_to_local_ch[local_to_global_ch] = np.arange(local_to_global_ch.size, dtype=np.int32)

    local_to_global_gap = np.ascontiguousarray(local_gap_list, dtype=np.int32)
    n_local_gap = int(local_to_global_gap.shape[0])
    local_gap_from = np.empty(n_local_gap, dtype=np.int32)
    local_gap_to = np.empty(n_local_gap, dtype=np.int32)
    local_gap_is_owned = np.zeros(n_local_gap, dtype=np.int8)

    # Build local CSR restricted to owned channels (0..n_owned-1)
    adj_gaps: list[list[tuple[int, int]]] = [[] for _ in range(n_owned)]
    for lg in range(n_local_gap):
        gg = int(local_to_global_gap[lg])
        gi = int(geom.gap_from[gg])
        gj = int(geom.gap_to[gg])
        li = int(global_to_local_ch[gi])
        lj = int(global_to_local_ch[gj])
        local_gap_from[lg] = li
        local_gap_to[lg] = lj
        ri = int(owners[gi])
        rj = int(owners[gj])
        if min(ri, rj) == r:
            local_gap_is_owned[lg] = 1
        if li < n_owned:
            adj_gaps[li].append((lg, 1))
        if lj < n_owned:
            adj_gaps[lj].append((lg, -1))

    ptr = np.zeros(n_owned + 1, dtype=np.int32)
    total_inc = 0
    for i in range(n_owned):
        total_inc += len(adj_gaps[i])
        ptr[i + 1] = total_inc

    indices = np.empty(total_inc, dtype=np.int32)
    signs = np.empty(total_inc, dtype=np.int8)
    cursor = 0
    for i in range(n_owned):
        for lg, sgn in adj_gaps[i]:
            indices[cursor] = lg
            signs[cursor] = sgn
            cursor += 1

    # Order send and recv index lists by ascending global ID for exact rank-to-rank alignment
    send_neighbors = tuple(sorted(send_to_peer_globals.keys()))
    send_local_indices = {
        peer: np.ascontiguousarray(
            [int(global_to_local_ch[gid]) for gid in sorted(send_to_peer_globals[peer])],
            dtype=np.int32,
        )
        for peer in send_neighbors
    }
    recv_neighbors = tuple(sorted(recv_from_peer_globals.keys()))
    recv_local_indices = {
        peer: np.ascontiguousarray(
            [int(global_to_local_ch[gid]) for gid in sorted(recv_from_peer_globals[peer])],
            dtype=np.int32,
        )
        for peer in recv_neighbors
    }

    return SubdomainPartition(
        rank=r,
        n_ranks=p,
        n_ch_global=n_ch,
        n_gap_global=n_gap,
        owner_rank=owners,
        owned_global=owned_global,
        halo_global=halo_global,
        local_to_global_ch=local_to_global_ch,
        global_to_local_ch=global_to_local_ch,
        local_to_global_gap=local_to_global_gap,
        local_gap_from=local_gap_from,
        local_gap_to=local_gap_to,
        local_gap_is_owned=local_gap_is_owned,
        local_ch_gap_ptr=ptr,
        local_ch_gap_indices=indices,
        local_ch_gap_sign=signs,
        send_neighbors=send_neighbors,
        send_local_indices=send_local_indices,
        recv_neighbors=recv_neighbors,
        recv_local_indices=recv_local_indices,
        edge_cut_global=compute_edge_cut(geom, owners),
    )


def partition_rods_balanced(n_rods: int, n_ranks: int) -> tuple[NDArray[np.int32], ...]:
    """Partition `0..n_rods-1` into `n_ranks` balanced contiguous slices for distributed rod conduction."""
    p = max(int(n_ranks), 1)
    base = n_rods // p
    rem = n_rods % p
    slices: list[NDArray[np.int32]] = []
    cursor = 0
    for r in range(p):
        cnt = base + (1 if r < rem else 0)
        slices.append(np.arange(cursor, cursor + cnt, dtype=np.int32))
        cursor += cnt
    return tuple(slices)


def slice_local_geometry_arrays(
    geom: SubchannelGeometry,
    part: SubdomainPartition,
) -> dict[str, Any]:
    """Extract contiguous SoA geometry arrays for `part.local_to_global_ch` and `local_to_global_gap`."""
    ch_idx = part.local_to_global_ch
    gap_idx = part.local_to_global_gap
    has_deformed = geom.has_axial_deformation
    out: dict[str, Any] = {
        "dz": np.ascontiguousarray(geom.dz, dtype=np.float64),
        "area": np.ascontiguousarray(geom.area[ch_idx], dtype=np.float64),
        "wetted_perim": np.ascontiguousarray(geom.wetted_perim[ch_idx], dtype=np.float64),
        "heated_perim": np.ascontiguousarray(geom.heated_perim[ch_idx], dtype=np.float64),
        "dh": np.ascontiguousarray(geom.dh[ch_idx], dtype=np.float64),
        "gap_width": np.ascontiguousarray(geom.gap_width[gap_idx], dtype=np.float64),
        "gap_length": np.ascontiguousarray(geom.gap_length[gap_idx], dtype=np.float64),
        "gap_k_mult": np.ascontiguousarray(geom.gap_k_mult[gap_idx], dtype=np.float64),
        "gap_beta_mult": np.ascontiguousarray(geom.gap_beta_mult[gap_idx], dtype=np.float64),
        "inlet_k_loss": np.ascontiguousarray(geom.inlet_k_loss[ch_idx], dtype=np.float64),
        "outlet_k_loss": np.ascontiguousarray(geom.outlet_k_loss[ch_idx], dtype=np.float64),
        "inlet_blocked": np.ascontiguousarray(geom.inlet_blocked[ch_idx], dtype=np.int8),
        "outlet_blocked": np.ascontiguousarray(geom.outlet_blocked[ch_idx], dtype=np.int8),
        "k_grid": np.ascontiguousarray(geom.k_grid[:, ch_idx], dtype=np.float64),
        "beta_grid_add": np.ascontiguousarray(geom.beta_grid_add[:, gap_idx], dtype=np.float64),
        "vane_force_coeff": np.ascontiguousarray(geom.vane_force_coeff[:, gap_idx], dtype=np.float64),
        "vane_swirl_divfree": np.ascontiguousarray(geom.vane_swirl_divfree[:, gap_idx], dtype=np.float64),
        "htc_grid_mult": np.ascontiguousarray(geom.htc_grid_mult[:, ch_idx], dtype=np.float64),
        "grid_tdc_eff": np.ascontiguousarray(geom.grid_tdc_eff[:, ch_idx], dtype=np.float64),
        "f_chf_grid_override": np.ascontiguousarray(geom.f_chf_grid_override[:, ch_idx], dtype=np.float64),
        "has_deformed": has_deformed,
    }
    if has_deformed:
        out["area_z"] = np.ascontiguousarray(geom.area_z[:, ch_idx], dtype=np.float64)
        out["wetted_perim_z"] = np.ascontiguousarray(geom.wetted_perim_z[:, ch_idx], dtype=np.float64)
        out["heated_perim_z"] = np.ascontiguousarray(geom.heated_perim_z[:, ch_idx], dtype=np.float64)
        out["dh_z"] = np.ascontiguousarray(geom.dh_z[:, ch_idx], dtype=np.float64)
        out["gap_width_z"] = np.ascontiguousarray(geom.gap_width_z[:, gap_idx], dtype=np.float64)
    return out
