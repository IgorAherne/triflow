# Copyright (c) 2026 Haoxuan Li.
# Licensed under the Automotive Development Public Non-Commercial License v1.0.
# See LICENSE for details.
# Changed by Spellcast3D (2026-11-04): the priority watershed runs compiled (same order, same results), the bilateral
# filter's lookup grid is built in slabs, the numba kernels are cached; see CHANGES.md.

"""NVV (voxelized nearest-vertex vectors) utilities.

This module groups the low-level operations over NVV fields: representation
conversions, numba-accelerated bilateral filters, and the priority-watershed
clustering used by ``topology_flow2mesh_QEM``.
"""

import numpy as np
import torch
from numba import njit, prange
from scipy.spatial import cKDTree

# ---------------------------------------------------------------------------
# NVV representation conversions (pure torch, no deps)
# ---------------------------------------------------------------------------

eps = 1e-8


def vector2dirnorm(coords=None, feats=None, resolution=None):
    """Split NVV features into ``(direction, magnitude)`` per voxel.

    Args:
        coords: Passed through unchanged.
        feats: ``(N, 3)`` NVV vectors.
        resolution: Unused (kept for signature symmetry with siblings).

    Returns:
        ``(coords, feats_dirnorm)`` where ``feats_dirnorm`` has shape
        ``(N, 4)``: unit-length direction in columns 0–2 and magnitude in
        column 3.
    """
    assert feats is not None
    r = torch.norm(feats, dim=-1, keepdim=True)
    direction = feats / (r + eps)
    feats_transformed = torch.cat([direction, r], dim=-1)
    return coords, feats_transformed


def dirnorm2vector(coords=None, feats=None, resolution=None):
    """Reconstruct NVV vectors from a ``(direction, magnitude)`` representation.

    Inverse of :func:`vector2dirnorm`; re-normalizes direction to unit length
    before multiplying by the scalar magnitude.
    """
    assert feats is not None
    direction = feats[..., 0:3]
    direction = torch.nn.functional.normalize(direction, dim=-1)
    r = feats[..., 3:4]
    vector = direction * (r + eps)
    return coords, vector


def vector2pos(coords, feats, resolution):
    """Convert NVV vectors to absolute target positions in normalized ``[-0.5, 0.5]``.

    The target position of a voxel is its own normalized center plus the NVV
    offset; this helper computes that for every entry.

    Args:
        coords: ``(N, C)`` coordinates; only the last 3 columns are used.
        feats: ``(N, 3)`` NVV vectors.
        resolution: Grid resolution ``R``.
    """
    coords_xyz = coords[:, -3:].float()
    coords_xyz = (coords_xyz + 0.5) / resolution
    coords_xyz -= 0.5
    target_pos = coords_xyz + feats
    return coords, target_pos


def coords2pos(coords, feats, resolution):
    """Return per-voxel centers in normalized ``[-0.5, 0.5]``.

    ``feats`` is accepted but ignored — the signature mirrors
    :func:`vector2pos` so callers can use it as a drop-in for ablation
    (comparing NVV-offset targets against zero-offset ones).
    """
    coords_xyz = coords[:, -3:].float()
    coords_xyz = (coords_xyz + 0.5) / resolution
    coords_xyz -= 0.5
    return coords, coords_xyz


def vector2nid(coords=None, feats=None, resolution=None):
    """Quantize NVV vectors into per-axis neighbor indices in ``{-1, 0, 1}``.

    For each axis, normalizes by the max absolute component and then
    thresholds at ``±0.33`` — voxels whose NVV points predominantly in that
    axis's positive/negative direction snap to ``+1`` / ``-1``; others snap
    to ``0``. Used by the ``neighbor_index_acc`` metric in the NVV VAE
    evaluation.
    """
    assert feats is not None
    vectors = feats
    ax_max = torch.max(torch.abs(vectors), dim=-1, keepdim=True)[0] + eps
    norm_vectors = vectors / ax_max
    new_feats = torch.zeros_like(feats)
    new_feats = torch.where(norm_vectors > 0.33, torch.ones_like(new_feats), new_feats)
    new_feats = torch.where(
        norm_vectors < -0.33, -torch.ones_like(new_feats), new_feats
    )
    return coords, new_feats


# ---------------------------------------------------------------------------
# Geodesic bilateral filtering (numba-accelerated, grid-based BFS)
# ---------------------------------------------------------------------------


@njit(parallel=True, fastmath=True, cache=True)
def _bilateral_geodesic_grid_kernel(
    coords_idx, lookup_grid, nvv, threshold, sigma_s, sigma_r
):
    """Numba core for the geodesic bilateral filter.

    BFS-walks the 6-connected voxel neighborhood out to distance ``threshold``
    (geodesic, i.e. only through occupied voxels — unoccupied cells in
    ``lookup_grid`` store ``-1`` and are skipped), accumulating a bilateral
    weighted average of NVV values. Weights combine a spatial Gaussian on
    the BFS hop count and a range Gaussian on the NVV difference.
    """
    N = coords_idx.shape[0]
    filtered_nvv = np.zeros_like(nvv)
    s_denom = 1.0 / (2.0 * sigma_s**2)
    r_denom = 1.0 / (2.0 * sigma_r**2)

    adj = np.array(
        [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
        dtype=np.int32,
    )

    side = 2 * threshold + 1
    local_vol = side**3

    for i in prange(N):
        root_x, root_y, root_z = coords_idx[i]
        v_i = nvv[i]

        visited = np.zeros(local_vol, dtype=np.uint8)
        queue = np.empty((local_vol, 4), dtype=np.int32)
        q_start = 0
        q_end = 0

        queue[q_end] = [0, 0, 0, 0]
        mid_idx = threshold * (side**2) + threshold * side + threshold
        visited[mid_idx] = 1
        q_end += 1

        total_w = 0.0
        weighted_sum = np.zeros(3, dtype=np.float64)

        while q_start < q_end:
            rx, ry, rz, d = queue[q_start]
            q_start += 1

            curr_idx = lookup_grid[root_x + rx, root_y + ry, root_z + rz]
            v_j = nvv[curr_idx]
            d_s_sq = float(d)
            dv = v_i - v_j
            d_r_sq = dv[0] ** 2 + dv[1] ** 2 + dv[2] ** 2
            w = np.exp(-(d_s_sq * s_denom + d_r_sq * r_denom))
            weighted_sum += v_j * w
            total_w += w

            if d < threshold:
                for a in range(6):
                    nrx, nry, nrz = rx + adj[a, 0], ry + adj[a, 1], rz + adj[a, 2]
                    if (
                        abs(nrx) <= threshold
                        and abs(nry) <= threshold
                        and abs(nrz) <= threshold
                    ):
                        l_idx = (
                            (nrx + threshold) * side**2
                            + (nry + threshold) * side
                            + (nrz + threshold)
                        )
                        if visited[l_idx] == 0:
                            if (
                                lookup_grid[root_x + nrx, root_y + nry, root_z + nrz]
                                != -1
                            ):
                                visited[l_idx] = 1
                                queue[q_end] = [nrx, nry, nrz, d + 1]
                                q_end += 1

        if total_w > 1e-12:
            filtered_nvv[i] = weighted_sum / total_w
        else:
            filtered_nvv[i] = v_i

    return filtered_nvv


_FILTER_GRID_BYTES = 1 << 26  # one slab's lookup grid


def filter_nvv_geodesic_fast(coords, nvv, threshold=3, sigma_s=1.0, sigma_r=0.01):
    """Geodesic bilateral filter over an occupied voxel set.

    Snaps the coordinates to an integer lookup grid and runs
    :func:`_bilateral_geodesic_grid_kernel` in parallel. The filter is
    "geodesic" because the neighborhood is a BFS through occupied voxels
    only, so NVV smoothing does not leak across disconnected components.

    Args:
        coords: ``(N, 3)`` voxel coordinates.
        nvv: ``(N, 3)`` NVV vectors.
        threshold: Maximum BFS hop distance considered.
        sigma_s: Spatial-domain Gaussian bandwidth (in hop units).
        sigma_r: Range-domain Gaussian bandwidth (in NVV units).

    Returns:
        Filtered ``(N, 3)`` NVV vectors, in the same order as the input.
    """
    coords_idx = np.round(coords).astype(np.int32)
    sort_idx = np.lexsort((coords_idx[:, 2], coords_idx[:, 1], coords_idx[:, 0]))
    coords_idx = coords_idx[sort_idx]
    nvv_sorted = nvv[sort_idx].astype(np.float64)

    min_b = coords_idx.min(axis=0) - threshold
    coords_idx -= min_b
    grid_shape = coords_idx.max(axis=0) + threshold + 1

    # The lookup grid of the whole bounding box took up to ~0.5 GB at 512^3.
    # Slabs along x instead: each slab's voxels with the voxels within
    # `threshold` of it (all a walk from them can reach) in a grid of their
    # own. A voxel's walk and sums are then the same, in the same order.
    filtered_sorted = np.zeros_like(nvv_sorted)
    xs = coords_idx[:, 0]
    plane = int(grid_shape[1]) * int(grid_shape[2]) * 4
    width = max(1, _FILTER_GRID_BYTES // plane - 2 * threshold)
    for x0 in range(threshold, int(grid_shape[0]) - threshold, width):
        x1 = x0 + width
        lo, a, b, hi = np.searchsorted(xs, [x0 - threshold, x0, x1, x1 + threshold])
        if a == b:
            continue
        # the slab's voxels first: the kernel filters the first rows it is given
        rows = np.concatenate([np.arange(a, b), np.arange(lo, a), np.arange(b, hi)])
        local = coords_idx[rows]
        local[:, 0] -= x0 - threshold
        lookup_grid = np.full(
            (x1 - x0 + 2 * threshold, grid_shape[1], grid_shape[2]), -1, dtype=np.int32
        )
        lookup_grid[local[:, 0], local[:, 1], local[:, 2]] = np.arange(
            len(local), dtype=np.int32
        )
        filtered = _bilateral_geodesic_grid_kernel(
            local[: b - a], lookup_grid, nvv_sorted[rows], threshold, sigma_s, sigma_r
        )
        filtered_sorted[a:b] = filtered[: b - a]
        del lookup_grid, filtered, local

    unsort_idx = np.empty_like(sort_idx)
    unsort_idx[sort_idx] = np.arange(len(sort_idx))
    return filtered_sorted[unsort_idx]


# ---------------------------------------------------------------------------
# NVV target point watershed algorithm
# ---------------------------------------------------------------------------


@njit(cache=True)
def _vertex_neighbors(faces, num_verts):
    """CSR adjacency ``(indptr, indices)`` of a triangle mesh's vertices over
    its unique edges, each row sorted."""
    count = np.zeros(num_verts + 1, np.int64)
    for f in range(faces.shape[0]):
        for k in range(3):
            count[faces[f, k] + 1] += 2
    for i in range(num_verts):
        count[i + 1] += count[i]
    fill = count[:-1].copy()
    neighbors = np.empty(count[num_verts], np.int64)
    for f in range(faces.shape[0]):
        for k in range(3):
            a = faces[f, k]
            b = faces[f, (k + 1) % 3]
            neighbors[fill[a]] = b
            fill[a] += 1
            neighbors[fill[b]] = a
            fill[b] += 1
    indptr = np.zeros(num_verts + 1, np.int64)
    out = 0
    for v in range(num_verts):
        start, end = count[v], count[v + 1]
        for i in range(start + 1, end):  # insertion sort: a row holds a dozen entries
            x = neighbors[i]
            j = i - 1
            while j >= start and neighbors[j] > x:
                neighbors[j + 1] = neighbors[j]
                j -= 1
            neighbors[j + 1] = x
        for i in range(start, end):  # rows shrink in place, each read before it is overwritten
            if i == start or neighbors[i] != neighbors[i - 1]:
                neighbors[out] = neighbors[i]
                out += 1
        indptr[v + 1] = out
    return indptr, neighbors[:out].copy()


@njit(cache=True)
def _heap_less(dist, vert, root, i, j):
    """Python's tuple order on the heap entries ``(dist, vert, root)``."""
    if dist[i] != dist[j]:
        return dist[i] < dist[j]
    if vert[i] != vert[j]:
        return vert[i] < vert[j]
    return root[i] < root[j]


@njit(cache=True)
def _heap_swap(dist, vert, root, i, j):
    dist[i], dist[j] = dist[j], dist[i]
    vert[i], vert[j] = vert[j], vert[i]
    root[i], root[j] = root[j], root[i]


@njit(cache=True)
def _heap_push(dist, vert, root, size, d, v, r):
    """Add ``(d, v, r)`` to a heap of ``size`` entries; returns the arrays
    (new ones when they had to grow)."""
    if size == dist.shape[0]:
        dist = np.concatenate((dist, np.empty(size)))
        vert = np.concatenate((vert, np.empty(size, np.int64)))
        root = np.concatenate((root, np.empty(size, np.int64)))
    dist[size], vert[size], root[size] = d, v, r
    i = size
    while i > 0:
        parent = (i - 1) // 2
        if not _heap_less(dist, vert, root, i, parent):
            break
        _heap_swap(dist, vert, root, i, parent)
        i = parent
    return dist, vert, root


@njit(cache=True)
def _heap_pop(dist, vert, root, size):
    """Remove the smallest of ``size`` entries and return its ``(vert, root)``."""
    v, r = vert[0], root[0]
    last = size - 1
    dist[0], vert[0], root[0] = dist[last], vert[last], root[last]
    i = 0
    while True:
        child = 2 * i + 1
        if child >= last:
            break
        if child + 1 < last and _heap_less(dist, vert, root, child + 1, child):
            child += 1
        if not _heap_less(dist, vert, root, child, i):
            break
        _heap_swap(dist, vert, root, i, child)
        i = child
    return v, r


@njit(cache=True)
def _priority_watershed(
    indptr, indices, targets, root_pos, roots, seed_dist, seed_vert, seed_root, two
):
    """Grow every root's region over the mesh graph, nearest target first.

    A binary heap of ``(dist, vert, root)`` taken in Python's tuple order, as
    ``heapq`` took them: the regions depend on that order alone, so they come
    out the same. ``two`` is 2.0 given at run time: ``x ** two`` calls the C
    library's ``pow`` as numpy's scalar ``x ** 2`` does (now and then a bit
    away from ``x * x``), where a constant exponent would be folded into
    ``x * x``.

    Returns each vertex's root (``-1`` where no root reaches).
    """
    num_verts = indptr.shape[0] - 1
    owner = np.full(num_verts, -1, np.int64)
    for r in roots:
        owner[r] = r
    capacity = max(16, 2 * seed_dist.shape[0])
    dist = np.empty(capacity)
    vert = np.empty(capacity, np.int64)
    root = np.empty(capacity, np.int64)
    size = 0
    for k in range(seed_dist.shape[0]):
        dist, vert, root = _heap_push(
            dist, vert, root, size, seed_dist[k], seed_vert[k], seed_root[k]
        )
        size += 1
    while size > 0:
        u, r = _heap_pop(dist, vert, root, size)
        size -= 1
        if owner[u] != -1:
            continue
        owner[u] = r
        px, py, pz = root_pos[r, 0], root_pos[r, 1], root_pos[r, 2]
        for e in range(indptr[u], indptr[u + 1]):
            v = indices[e]
            if owner[v] == -1:
                dx = targets[v, 0] - px
                dy = targets[v, 1] - py
                dz = targets[v, 2] - pz
                d = np.sqrt(dx**two + dy**two + dz**two)
                dist, vert, root = _heap_push(dist, vert, root, size, d, v, r)
                size += 1
    return owner


def get_target_point_priority_watershed(
    mesh,
    coords,
    nvv,
    root_threshold=0.5,
    resolution=None,
):
    """Cluster mesh vertices into target groups via a priority watershed on NVV targets.

    For each voxel, its "ideal target" is its center + NVV offset. Voxels
    whose NVV is smaller than ``root_threshold`` on every axis are declared
    *roots* (they barely move); a Dijkstra-style watershed then grows each
    root's cluster across the mesh graph by greedily absorbing neighboring
    vertices whose ideal target is closest to the cluster's root position.

    Args:
        mesh: A ``trimesh.Trimesh``.
        coords: ``(N, 3)`` voxel coordinates.
        nvv: ``(N, 3)`` NVV vectors.
        root_threshold: Max absolute NVV component for a voxel to be
            considered a root.
        resolution: If set, ``nvv`` is rescaled by this factor (use when
            ``nvv`` is normalized to ``[-1, 1]`` grid units).

    Returns:
        ``(target_pts_per_vert, refined_root_ids)``:

        * ``target_pts_per_vert``: ``(V, 3)``; the assigned root position
          for each mesh vertex.
        * ``refined_root_ids``: ``(V,)`` int array; the mesh-vertex index of
          each vertex's assigned root.
    """
    nvv_scaled = nvv if resolution is None else nvv * resolution
    voxel_target_pos = coords.astype(float) + 0.5 + nvv_scaled

    mesh_vertices = np.asarray(mesh.vertices)
    num_verts = len(mesh_vertices)
    # each query is answered on its own, so all cores give the same nearest points
    coords_tree = cKDTree(coords.astype(float) + 0.5)
    _, mesh_vert_to_voxel_idx = coords_tree.query(mesh_vertices, workers=-1)
    del coords_tree
    vert_ideal_targets = voxel_target_pos[mesh_vert_to_voxel_idx]

    mask_small_nvv = np.all(np.abs(nvv_scaled) <= root_threshold, axis=1)
    root_candidate_pts = voxel_target_pos[mask_small_nvv]
    del voxel_target_pos, mask_small_nvv

    mesh_tree = cKDTree(mesh_vertices)
    _, root_mesh_vert_ids = mesh_tree.query(root_candidate_pts, workers=-1)
    del mesh_tree
    root_mesh_vert_ids = np.unique(root_mesh_vert_ids)

    # the vertices' neighbours over the mesh's edges (``mesh.edges_unique``
    # without the copies trimesh would cache on the mesh)
    indptr, indices = _vertex_neighbors(
        np.ascontiguousarray(mesh.faces, dtype=np.int64), num_verts
    )

    all_root_positions = np.zeros((num_verts, 3))
    all_root_positions[root_mesh_vert_ids] = vert_ideal_targets[root_mesh_vert_ids]

    # Seed the heap with every root's neighbours. Their distance was
    # np.linalg.norm(diff) = sqrt(diff.dot(diff)), a BLAS dot; np.vecdot runs
    # the same dot row by row.
    counts = indptr[root_mesh_vert_ids + 1] - indptr[root_mesh_vert_ids]
    seed_root = np.repeat(root_mesh_vert_ids, counts)
    first = np.repeat(indptr[root_mesh_vert_ids] - (np.cumsum(counts) - counts), counts)
    seed_vert = indices[first + np.arange(len(seed_root))]
    diff = vert_ideal_targets[seed_vert] - all_root_positions[seed_root]
    seed_dist = np.sqrt(np.vecdot(diff, diff))
    del diff, first

    refined_root_ids = _priority_watershed(
        indptr,
        indices,
        vert_ideal_targets,
        all_root_positions,
        root_mesh_vert_ids,
        seed_dist,
        seed_vert,
        seed_root,
        2.0,
    )
    target_pts_per_vert = all_root_positions[refined_root_ids]
    return target_pts_per_vert, refined_root_ids
