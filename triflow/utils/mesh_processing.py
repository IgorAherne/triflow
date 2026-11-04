# Copyright (c) 2026 Haoxuan Li.
# Licensed under the Automotive Development Public Non-Commercial License v1.0.
# See LICENSE for details.
# Changed by Spellcast3D (2026-11-04): every MeshLib mesh is built through build_mrmesh (MeshLib's own repair, as
# published; a fixed-order split of the non-manifold spots with TRIFLOW_FIXED_BUILD=1, for comparing runs); occupancy
# and signed distances are read without a Python object per voxel; less memory held; see CHANGES.md.

import ctypes
import os
import tempfile
import time

import meshiki
import meshlib.mrmeshnumpy as mrmeshnumpy
import meshlib.mrmeshpy as mrmesh
import numpy as np
import open3d as o3d
import trimesh
from numba import njit
from scipy.spatial import cKDTree

from triflow.utils.sparse_voxel import get_coords_coarse2fine


def pack_trimesh(mesh):
    """Clean up a trimesh in place: merge duplicate verts, drop degenerate
    and unreferenced geometry. Returns the same mesh for chaining.
    """
    trimesh.grouping.merge_vertices(
        mesh, merge_tex=True, merge_norm=True, digits_vertex=5
    )
    mesh.update_faces(mesh.unique_faces())
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()
    return mesh


# ----------------------------------------------------------------------------
# Building MeshLib meshes in a fixed order
# ----------------------------------------------------------------------------


@njit(cache=True)
def _corner_root(parent, c):
    """Union-find root of corner ``c``, halving the path on the way."""
    while parent[c] != c:
        parent[c] = parent[parent[c]]
        c = parent[c]
    return c


@njit(cache=True)
def _edge_mates(corner_vert, num_verts):
    """Pair the faces on each edge, in face order.

    ``corner_vert[3 f + k]`` is the vertex of face ``f``'s corner ``k``; the
    corner's half-edge runs to the face's next corner. On every edge the first
    face (the lowest index) is paired with the first face that runs the edge
    the other way; any other face on the edge stays unpaired there.

    Returns ``(mate, loose)``: for a pairing corner, the first face's corner on
    that edge (``-1`` elsewhere), and whether a corner's half-edge was left
    unpaired on an edge that has a first face already.
    """
    n = corner_vert.shape[0]
    size = n + n // 2 + 1
    table_key = np.full(size, -1, np.int64)
    table_first = np.empty(size, np.int64)
    table_paired = np.zeros(size, np.bool_)
    mate = np.full(n, -1, np.int64)
    loose = np.zeros(n, np.bool_)
    for c in range(n):
        a = corner_vert[c]
        b = corner_vert[c - c % 3 + (c % 3 + 1) % 3]
        key = min(a, b) * num_verts + max(a, b)
        h = (np.uint64(key) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(16)
        slot = np.int64(h % np.uint64(size))
        while table_key[slot] != -1 and table_key[slot] != key:
            slot += 1
            if slot == size:
                slot = 0
        if table_key[slot] == -1:
            table_key[slot] = key
            table_first[slot] = c
            continue
        f = table_first[slot]
        if not table_paired[slot] and corner_vert[f] != a:  # the first face runs b -> a
            table_paired[slot] = True
            mate[c] = f
        else:
            loose[c] = True
    return mate, loose


@njit(cache=True)
def _split_fans(corner_vert, num_verts, mate):
    """Give every fan of faces around a vertex its own vertex.

    The corners at one vertex whose faces are paired on an edge there
    (:func:`_edge_mates`) form its fans. A vertex keeps its index for the fan
    of its lowest corner (the lowest face); each further fan gets a new
    vertex, numbered in the order of the fans' lowest corners.

    Returns ``(corner_vert, source)``: the corners' vertices after the split,
    and for each new vertex ``num_verts + i`` the vertex it copies.
    """
    n = corner_vert.shape[0]
    parent = np.arange(n)
    for c2 in range(n):
        c1 = mate[c2]
        if c1 < 0:
            continue
        n1 = c1 - c1 % 3 + (c1 % 3 + 1) % 3
        n2 = c2 - c2 % 3 + (c2 % 3 + 1) % 3
        # c1 runs a -> b and c2 runs b -> a: c1 and n2 sit at a, n1 and c2 at b
        for x, y in ((c1, n2), (n1, c2)):
            rx = _corner_root(parent, x)
            ry = _corner_root(parent, y)
            if rx < ry:
                parent[ry] = rx
            elif ry < rx:
                parent[rx] = ry
    fan_vert = np.full(n, -1, np.int64)
    claimed = np.zeros(num_verts, np.bool_)
    source = np.empty(n, np.int64)
    out = np.empty(n, np.int64)
    num_new = 0
    for c in range(n):  # a fan's root is its lowest corner, so fans come in that order
        r = _corner_root(parent, c)
        if fan_vert[r] < 0:
            v = corner_vert[c]
            if claimed[v]:
                fan_vert[r] = num_verts + num_new
                source[num_new] = v
                num_new += 1
            else:
                claimed[v] = True
                fan_vert[r] = v
        out[c] = fan_vert[r]
    return out, source[:num_new].copy()


def split_nonmanifold(faces, vertices):
    """Make a triangle soup manifold by copying vertices, in a fixed order.

    On every edge the lowest-index face stays joined with the lowest-index face
    running the edge the other way (any further face is not joined across that
    edge), and every vertex gets one copy per fan of faces joined around it:
    the fan with the lowest face keeps the vertex's index. That separates
    bow-ties and, in all but rare folds, the faces beyond two on an edge; a
    face that still shares such an edge afterwards gets its own copies of its
    three vertices. This is MeshLib's ``duplicateNonManifoldVertices`` with its
    choices fixed by the face order: new vertices are appended (the original
    ones keep their indices), so the result depends on the arrays alone. Faces
    that repeat a vertex are dropped (MeshLib skips them too).

    Returns ``(faces, vertices)``.
    """
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    vertices = np.asarray(vertices)
    proper = (
        (faces[:, 0] != faces[:, 1])
        & (faces[:, 1] != faces[:, 2])
        & (faces[:, 2] != faces[:, 0])
    )
    if not proper.all():
        faces = faces[proper]
    corner_vert = np.ascontiguousarray(faces).reshape(-1)
    origin = np.arange(len(vertices))  # the input vertex each vertex copies
    mate, _ = _edge_mates(corner_vert, len(origin))
    corner_vert, source = _split_fans(corner_vert, len(origin), mate)
    origin = np.concatenate([origin, origin[source]])
    mate, loose = _edge_mates(corner_vert, len(origin))
    if loose.any():
        # the faces still sharing an edge beyond two get vertices of their own;
        # the pairs they were in are gone, the others stay as they were
        alone = np.repeat(loose.reshape(-1, 3).any(axis=1), 3)
        mate[alone] = -1
        mate[(mate >= 0) & alone[np.maximum(mate, 0)]] = -1
        corners = np.flatnonzero(alone)
        origin = np.concatenate([origin, origin[corner_vert[corners]]])
        corner_vert[corners] = len(origin) - len(corners) + np.arange(len(corners))
        corner_vert, source = _split_fans(corner_vert, len(origin), mate)
        origin = np.concatenate([origin, origin[source]])
    if len(origin) > len(vertices):
        vertices = np.concatenate([vertices, vertices[origin[len(vertices):]]])
    return corner_vert.reshape(-1, 3), vertices


# TRIFLOW_FIXED_BUILD=1: build_mrmesh resolves non-manifold input itself, in a fixed order, so that two runs give the
# same mesh (for comparing runs). Not the default: MeshLib's own repair makes about a fifth fewer vertex copies on
# Pixal3D's meshes and skips the faces it cannot attach, and the retopology's output from it carried about 7 % fewer
# faces and half the tiny boundary loops.
FIXED_BUILD = os.environ.get("TRIFLOW_FIXED_BUILD", "0") == "1"


def build_mrmesh(faces, vertices):
    """Build a ``meshlib.mrmeshpy.Mesh`` from arrays: MeshLib's own repair of
    non-manifold input (``duplicateNonManifoldVertices``, which runs in
    parallel and resolves it differently from run to run), or with
    ``TRIFLOW_FIXED_BUILD=1`` :func:`split_nonmanifold` first, in a fixed
    order, and MeshLib then builds the manifold result as it is, every face
    kept: the same mesh on every run.
    """
    if not FIXED_BUILD:
        return mrmeshnumpy.meshFromFacesVerts(faces, vertices)
    faces, vertices = split_nonmanifold(faces, vertices)
    mesh = mrmeshnumpy.meshFromFacesVerts(
        faces, vertices, duplicateNonManifoldVertices=False
    )
    built = mesh.topology.numValidFaces()
    if built != len(faces):
        raise RuntimeError(
            f"MeshLib skipped {len(faces) - built} of {len(faces)} faces of a mesh "
            "made manifold for it"
        )
    return mesh


def extract_point_proj_results(result):
    """Extract face indices and barycentrics from a ``std_vector_MeshProjectionResult``.

    Reads the underlying C++ struct fields directly via ctypes to avoid a
    per-element Python loop. The returned barycentric coordinates satisfy
    ``bary[:, 0] + bary[:, 1] + bary[:, 2] = 1``, with column ``i`` equal
    to 1 when the projection lands on triangle vertex ``i``.

    Args:
        result: A ``mrmesh.std_vector_MeshProjectionResult``.

    Returns:
        ``(face_ids, bary)`` where ``face_ids`` has shape ``(N,)`` and
        ``bary`` has shape ``(N, 3)``.
    """
    n = len(result)
    elem_size = (
        mrmesh.std_vector_MeshProjectionResult.element_type_byte_size
    )  # 32 bytes
    stride_int32 = elem_size // 4  # 8 int32 units per element

    # --- Offsets ---
    face_off = (
        mrmesh.MeshProjectionResult._offsetof_proj + mrmesh.PointOnFace._offsetof_face
    )  # likely 0

    mtp_off = mrmesh.MeshProjectionResult._offsetof_mtp  # 16
    bary_off = mrmesh.MeshTriPoint._offsetof_bary  # 4
    a_off = mrmesh.TriPointf._offsetof_a  # 0
    b_off = mrmesh.TriPointf._offsetof_b  # 4

    a_abs = mtp_off + bary_off + a_off  # 20
    b_abs = mtp_off + bary_off + b_off  # 24

    base = result.data_pointer()

    total_ints = n * stride_int32
    array_type = ctypes.c_int32 * total_ints
    raw = np.ctypeslib.as_array(array_type.from_address(base))

    face_ids = raw[face_off // 4 : total_ints : stride_int32]

    a_vals = raw[a_abs // 4 : total_ints : stride_int32].view(np.float32)
    b_vals = raw[b_abs // 4 : total_ints : stride_int32].view(np.float32)

    c_vals = 1.0 - a_vals - b_vals

    bary = np.empty((n, 3), dtype=np.float32)
    bary[:, 1] = a_vals  # a == 1 -> vertex 1
    bary[:, 2] = b_vals  # b == 1 -> vertex 2
    bary[:, 0] = c_vals  # c == 1 -> vertex 0

    return face_ids, bary


def merge_close_vertices(vertices, threshold=2.0):
    """Snap groups of vertices within ``threshold`` distance to a single point.

    Uses ``trimesh.grouping.group_distance`` to find the groups and replaces
    every vertex in a group with the group's representative. The mesh's face
    connectivity is left untouched; this is typically followed by a
    :func:`pack_trimesh` call to drop the resulting degenerate faces.

    Args:
        vertices: ``(N, 3)`` array of positions.
        threshold: Maximum distance for two vertices to be merged.

    Returns:
        A new ``(N, 3)`` array with merged positions.
    """
    unique, groups_dist = trimesh.grouping.group_distance(vertices, distance=threshold)
    verts = vertices.copy()
    for u, g in zip(unique, groups_dist):
        verts[g] = u
    return verts


def decimate_mrmesh(mesh, min_edge_length=2.0):
    """Collapse short edges of an mrmesh in place.

    Runs ``mrmesh.decimateMesh`` with a pre-collapse callback that only
    allows collapses on edges shorter than ``min_edge_length``. This is used
    after voxel-scale discretization to merge voxel-adjacent vertices that
    would otherwise produce tiny faces.

    Args:
        mesh: A ``mrmesh.Mesh`` (modified in place).
        min_edge_length: Minimum allowed edge length before collapse.
    """
    mesh.packOptimally()

    settings = mrmesh.DecimateSettings()

    settings.tinyEdgeLength = min_edge_length
    settings.maxError = float("inf")
    settings.maxEdgeLen = min_edge_length * 5.0
    settings.optimizeVertexPos = False

    def pre_collapse(edge_id, _):
        org, dst = mesh.topology.org(edge_id), mesh.topology.dest(edge_id)
        p0 = mesh.points[org]
        p1 = mesh.points[dst]
        length = (p0 - p1).length()
        return length < min_edge_length

    settings.preCollapse = pre_collapse

    mrmesh.decimateMesh(mesh, settings)

    mesh.pack()


def discretize_mesh(
    mesh,
    resolution,
    pad_space,
    merge_threshold=2.0,
    round_verts=False,
    verbose=True,
):
    """Scale and translate a mesh into an integer voxel grid.

    The mesh's bounding box is rescaled so its longest side fits within
    ``resolution - 2 * pad_space`` voxels, then centered at
    ``(resolution / 2, resolution / 2, resolution / 2)``.

    Args:
        mesh: ``mrmesh.Mesh`` to discretize (modified in place).
        resolution: Target grid resolution.
        pad_space: Number of voxels of padding to leave around the bounding
            box.
        merge_threshold: If ``> 0``, nearby vertices are snapped together
            via :func:`merge_close_vertices` after discretization.
        round_verts: If ``True``, round each vertex coordinate to the nearest
            voxel center ``(i + 0.5)``.
        verbose: Print progress.

    Returns:
        ``(mesh, metadata)`` where ``metadata`` contains ``scale_factor``.
    """
    metadata = {}
    if verbose:
        print(
            f"Discretizing mesh to resolution {resolution} with padding {pad_space}..."
        )

    bbox = mesh.computeBoundingBox()
    size = bbox.max - bbox.min
    max_dim = max(size.x, size.y, size.z)

    if max_dim == 0:
        scale_factor = 1.0
    else:
        scale_factor = (resolution - 2 * pad_space) / max_dim
    metadata["scale_factor"] = scale_factor
    center = (bbox.min + bbox.max) / 2
    translation_to_origin = mrmesh.Vector3f(0, 0, 0) - center

    scale_val = scale_factor
    col_x = mrmesh.Vector3f(scale_val, 0.0, 0.0)
    col_y = mrmesh.Vector3f(0.0, scale_val, 0.0)
    col_z = mrmesh.Vector3f(0.0, 0.0, scale_val)

    scale_mtx = mrmesh.Matrix3f(col_x, col_y, col_z)

    xform = mrmesh.AffineXf3f.linear(scale_mtx)
    xform = xform * mrmesh.AffineXf3f.translation(translation_to_origin)

    final_offset = mrmesh.Vector3f(resolution / 2, resolution / 2, resolution / 2)
    xform = mrmesh.AffineXf3f.translation(final_offset) * xform

    mesh.transform(xform)
    mesh.invalidateCaches()

    points_np = mrmeshnumpy.getNumpyVerts(mesh)
    faces_np = mrmeshnumpy.getNumpyFaces(mesh.topology)

    if merge_threshold > 0.0:
        points_np = merge_close_vertices(points_np, threshold=merge_threshold)

    if round_verts:
        points_np = np.round(points_np - 0.5).astype(np.float32) + 0.5

    rounded_trimesh = trimesh.Trimesh(vertices=points_np, faces=faces_np)
    rounded_trimesh = pack_trimesh(rounded_trimesh)

    mesh = build_mrmesh(
        rounded_trimesh.faces, rounded_trimesh.vertices
    )

    mesh.pack()

    return mesh, metadata


_VOXEL_PLY_HEADER = (
    "ply\nformat binary_little_endian 1.0\ncomment Created by Open3D\n"
    "element origin 1\nproperty double x\nproperty double y\nproperty double z\n"
    "element voxel_size 1\nproperty double val\n"
    "element vertex {count}\nproperty double x\nproperty double y\nproperty double z\n"
    "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
)
_VOXEL_PLY_RECORD = np.dtype(
    [("x", "<f8"), ("y", "<f8"), ("z", "<f8"), ("red", "u1"), ("green", "u1"), ("blue", "u1")]
)


def _voxel_grid_indices(voxel_grid):
    """The grid indices of an Open3D ``VoxelGrid``'s voxels, in the order of
    ``get_voxels()``, as an ``(N, 3)`` int32 array.

    Open3D has no array accessor, and a Python object per voxel costs seconds
    on millions of them; its binary PLY writer stores the same indices in the
    same order (as doubles), which numpy reads at once. Any other file layout
    (another Open3D) falls back to ``get_voxels()``.
    """
    with tempfile.TemporaryDirectory(prefix="triflow-voxels-") as folder:
        path = os.path.join(folder, "voxels.ply")
        if o3d.io.write_voxel_grid(path, voxel_grid, write_ascii=False):
            with open(path, "rb") as f:
                head = f.read(1024)
            header_end = head.find(b"end_header\n") + len(b"end_header\n")
            try:
                count = int(head.split(b"element vertex ", 1)[1].split(b"\n", 1)[0])
            except (IndexError, ValueError):
                count = -1
            body = header_end + 4 * 8  # the origin (3 doubles) and the voxel size (1 double)
            if (
                count >= 0
                and head[:header_end] == _VOXEL_PLY_HEADER.format(count=count).encode()
                and os.path.getsize(path) == body + count * _VOXEL_PLY_RECORD.itemsize
            ):
                records = np.fromfile(path, dtype=_VOXEL_PLY_RECORD, count=count, offset=body)
                indices = np.empty((count, 3), dtype=np.int32)
                exact = True
                for k, axis in enumerate("xyz"):
                    indices[:, k] = records[axis]
                    exact = exact and np.array_equal(indices[:, k], records[axis])
                if exact:
                    return indices
    voxels = voxel_grid.get_voxels()
    return np.array([voxel.grid_index for voxel in voxels], dtype=np.int32).reshape(-1, 3)


def get_precise_occupancy(mesh, resolution, verbose=True):
    """Find the voxels that intersect the mesh surface using Open3D.

    Converts the mrmesh into an Open3D ``TriangleMesh`` and uses
    ``VoxelGrid.create_from_triangle_mesh_within_bounds`` to get
    surface-intersecting voxel indices. This is exact surface rasterization,
    not a signed-distance or conservative-hull approximation.

    Args:
        mesh: ``mrmesh.Mesh``.
        resolution: Cubic grid resolution ``R``.
        verbose: Print progress.

    Returns:
        ``np.ndarray`` of shape ``(N, 3)`` int32 voxel indices in
        ``[0, R)``.
    """
    if verbose:
        print(f"Computing precise occupancy (Open3D) for resolution {resolution}...")
    t0 = time.time()

    faces_np = mrmeshnumpy.getNumpyFaces(mesh.topology)
    verts_np = mrmeshnumpy.getNumpyVerts(mesh)

    if faces_np.size == 0:
        if verbose:
            print("  Mesh is empty. No occupancy found.")
        return np.array([], dtype=np.int32).reshape(0, 3)

    o3d_mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(verts_np.astype(np.float64)),
        o3d.utility.Vector3iVector(faces_np),
    )

    voxel_size = 1.0
    minb, maxb = (0.0, 0.0, 0.0), (resolution, resolution, resolution)

    voxel_grid = o3d.geometry.VoxelGrid.create_from_triangle_mesh_within_bounds(
        o3d_mesh, voxel_size, minb, maxb
    )

    if not voxel_grid.has_voxels():
        if verbose:
            print("  Open3D Voxelization found no occupied voxels.")
        return np.array([], dtype=np.int32).reshape(0, 3)

    occupied_indices = _voxel_grid_indices(voxel_grid)
    del voxel_grid

    mask = (
        (occupied_indices[:, 0] >= 0)
        & (occupied_indices[:, 0] < resolution)
        & (occupied_indices[:, 1] >= 0)
        & (occupied_indices[:, 1] < resolution)
        & (occupied_indices[:, 2] >= 0)
        & (occupied_indices[:, 2] < resolution)
    )

    occupied_indices = occupied_indices[mask]

    if verbose:
        print(
            f"  Precise occupancy (Open3D): {len(occupied_indices)} voxels. Time: {time.time()-t0:.2f}s"
        )
    return occupied_indices


_SDF_CHUNK = 1 << 20  # points per MeshLib query: its copies of them stay small


def _signed_distances(mesh, points, out):
    """MeshLib's signed distances (``findSignedDistances``) of the float32
    ``points`` ``(n, 3)``, written into ``out`` ``(n,)``; read straight from
    MeshLib's float32 result, which ``np.array`` used to walk one Python float
    at a time."""
    distances = mrmesh.findSignedDistances(mesh, mrmeshnumpy.fromNumpyArray(points))
    values = distances.vec  # owned by `distances`, which stays alive while it is read
    count = values.size()
    if count != len(out):
        raise RuntimeError(f"MeshLib returned {count} distances for {len(out)} points")
    if count:
        out[:] = np.ctypeslib.as_array(
            (ctypes.c_float * count).from_address(values.data_pointer())
        )


def compute_sparse_sdf(mesh, occupied_indices, resolution, verbose=True):
    """Compute SDF values at voxel centers for a given set of occupied indices.

    Uses mrmesh's ``findSignedDistances`` for the actual query and normalizes
    the result by ``resolution`` so the SDF is expressed in normalized grid
    units.

    Args:
        mesh: ``mrmesh.Mesh``.
        occupied_indices: ``(N, 3)`` int array of voxel indices.
        resolution: Cubic grid resolution (used for normalization).
        verbose: Print progress.

    Returns:
        ``(N, 1)`` float array of normalized SDF values.
    """
    if verbose:
        print(
            f"Computing sparse SDF (direct query) for {len(occupied_indices)} voxels..."
        )
    t0 = time.time()

    sdf_values = np.empty(len(occupied_indices))
    for start in range(0, len(occupied_indices), _SDF_CHUNK):
        part = occupied_indices[start : start + _SDF_CHUNK]
        _signed_distances(
            mesh, part.astype(np.float32) + 0.5, sdf_values[start : start + len(part)]
        )
    sdf_values = sdf_values.reshape(-1, 1)
    sdf_values /= resolution

    if verbose:
        print(f"  Sparse SDF calculation complete. Time: {time.time()-t0:.2f}s")
    return sdf_values


def compute_sparse_direction(
    mesh,
    occupied_indices,
    resolution,
    augmented=False,
    prev_verts=None,
    post_verts=None,
    get_metadata=True,
    verbose=True,
):
    """Compute the NVV (nearest-vertex vector) at each occupied voxel center.

    For each voxel, finds the closest point on the mesh surface, looks up
    which triangle vertex that point is nearest to (via the largest
    barycentric coordinate), and returns the offset from the voxel center
    to that vertex, normalized by ``resolution``.

    When ``augmented`` is ``True``, the query point used for the projection
    is re-mapped from the augmented mesh back onto the pre-augmentation
    mesh: the nearest post-augmentation vertex is found, and its
    pre-augmentation counterpart is used as the actual query position. This
    keeps the NVV field consistent with the unaugmented topology while
    sampling at the augmented voxel grid.

    Args:
        mesh: ``mrmesh.Mesh`` used for the projection (the unaugmented one
            when ``augmented=True``).
        occupied_indices: ``(N, 3)`` int voxel indices.
        resolution: Cubic grid resolution (used to normalize).
        augmented: Whether to remap query points through the prev/post
            vertex pair.
        prev_verts: Pre-augmentation vertex positions (``(V, 3)``), required
            when ``augmented=True``.
        post_verts: Post-augmentation vertex positions (``(V, 3)``), required
            when ``augmented=True``.
        get_metadata: If ``True``, also return face-sampling statistics in
            the returned metadata dict.
        verbose: Print progress.

    Returns:
        ``(directions, metadata)`` where ``directions`` has shape ``(N, 3)``
        and is normalized to grid-voxel units.
    """
    if verbose:
        print(f"Computing sparse direction for {len(occupied_indices)} voxels...")
    t0 = time.time()

    metadata = {}

    voxel_centers = occupied_indices.astype(np.float32) + 0.5
    if augmented:
        tree_post = cKDTree(post_verts)
        _, idxs = tree_post.query(voxel_centers, k=1)
        query_points = prev_verts[idxs]
    else:
        query_points = voxel_centers

    Points2MeshProjector = mrmesh.PointsToMeshProjector()
    Points2MeshProjector.updateMeshData(mesh)
    voxel_centers_mrmesh = mrmeshnumpy.fromNumpyArray(query_points)
    result = mrmesh.std_vector_MeshProjectionResult()
    objxf = mrmesh.AffineXf3f()
    refobjxf = mrmesh.AffineXf3f()
    up_dist_limit = 10000.0
    low_dist_limit = 0.0
    Points2MeshProjector.findProjections(
        result, voxel_centers_mrmesh, objxf, refobjxf, up_dist_limit, low_dist_limit
    )
    if verbose:
        print(f"  Projections computed in {time.time()-t0:.2f}s")

    face_ids, bary_coords = extract_point_proj_results(result)

    verts_np = mrmeshnumpy.getNumpyVerts(mesh)
    faces_np = mrmeshnumpy.getNumpyFaces(mesh.topology)

    if get_metadata:
        triangle_id_counts = np.bincount(face_ids, minlength=len(faces_np))
        metadata["faces_sampled"] = np.sum(triangle_id_counts > 0).item()
        metadata["faces_sampled_3+times"] = np.sum(triangle_id_counts >= 3).item()
        metadata["faces_samples_0.25_quantile"] = np.quantile(
            triangle_id_counts, 0.25
        ).item()
        metadata["faces_samples_0.5_quantile"] = np.quantile(
            triangle_id_counts, 0.5
        ).item()
        metadata["faces_samples_0.75_quantile"] = np.quantile(
            triangle_id_counts, 0.75
        ).item()

    # the nearest corner of each voxel's projection triangle, gathered without
    # the (N, 3, 3) array of whole triangles
    max_idx = np.argmax(bary_coords, axis=1)
    selected_vertices = verts_np[faces_np[face_ids, max_idx]]
    del face_ids, bary_coords, max_idx, result
    directions = selected_vertices - voxel_centers

    directions /= resolution

    if verbose:
        print(f"  Sparse direction calculation complete. Time: {time.time()-t0:.2f}s")
    return directions, metadata


def adaptive_remesh(
    trimesh_mesh,
    target_edge_length=2.0,
    get_metadata=True,
    allow_collapse=True,
    verbose=True,
):
    """Remesh a trimesh to a target uniform edge length using mrmesh's adaptive remesher.

    Args:
        trimesh_mesh: A ``trimesh.Trimesh`` to remesh.
        target_edge_length: Desired uniform edge length of the output.
        get_metadata: If ``True``, also compute chamfer / max distance from
            the input and put them in the returned metadata dict.
        allow_collapse: If ``False``, a pre-collapse hook blocks every
            collapse, preserving the original vertex count.
        verbose: Print progress.

    Returns:
        ``(remeshed_trimesh, metadata)``.
    """
    t0 = time.time()
    metadata = {}

    mesh = build_mrmesh(
        trimesh_mesh.faces,
        trimesh_mesh.vertices,
    )

    settings = mrmesh.RemeshSettings()
    settings.targetEdgeLen = target_edge_length
    settings.useCurvature = False

    def pre_collapse(edge_id, new_pos):
        return False

    if not allow_collapse:
        settings.preCollapse = pre_collapse

    mrmesh.remesh(mesh, settings)

    verts_np = mrmeshnumpy.getNumpyVerts(mesh)
    faces_np = mrmeshnumpy.getNumpyFaces(mesh.topology)
    remeshed_trimesh = trimesh.Trimesh(vertices=verts_np, faces=faces_np)
    remeshed_trimesh = pack_trimesh(remeshed_trimesh)
    remeshed_trimesh._cache.clear()  # what packing computed (hashes, edges, areas)

    if get_metadata:
        remeshed_mrmesh = build_mrmesh(
            remeshed_trimesh.faces, remeshed_trimesh.vertices
        )
        orig_points = trimesh_mesh.sample(100000)
        testPoints_mrmesh = mrmeshnumpy.fromNumpyArray(orig_points)
        signed_distances_mrmesh = mrmesh.findSignedDistances(remeshed_mrmesh, testPoints_mrmesh)
        sdf_values = np.array(signed_distances_mrmesh.vec)
        chamfer_dist = np.mean(np.abs(sdf_values))
        max_dist = np.max(np.abs(sdf_values))

        metadata["remesh_chamfer_dist"] = chamfer_dist
        metadata["remesh_max_dist"] = max_dist
        metadata["remesh_num_vertices"] = len(remeshed_trimesh.vertices)
        metadata["remesh_num_faces"] = len(remeshed_trimesh.faces)

    if verbose:
        print(
            f"  Remeshed mesh: {len(remeshed_trimesh.vertices)} vertices, {len(remeshed_trimesh.faces)} faces."
        )
        if get_metadata:
            print(
                f"  Chamfer distance to original mesh: {chamfer_dist:.4f}, max dist: {max_dist:.4f}"
            )
        print(f"  Adaptive Remeshing time: {time.time()-t0:.2f}s")

    return remeshed_trimesh, metadata


def fill_hole_mrmesh(mesh):
    """Close every hole in an mrmesh in place using mrmesh's universal-metric filler.

    Needed before SDF-based remeshing so that the voxelized distance field
    does not leak through open surfaces and produce a thickened shell.
    """
    hole_edges = mesh.topology.findHoleRepresentiveEdges()
    for e in hole_edges:
        params = mrmesh.FillHoleParams()
        params.metric = mrmesh.getUniversalMetric(mesh)
        mrmesh.fillHole(mesh, e, params)


def sdf_remesh(trimesh_mesh, voxel_size=1.0, get_metadata=True, verbose=True):
    """Remesh by voxelizing the SDF and re-extracting an iso-surface.

    This is more robust to poorly-triangulated or self-intersecting input
    meshes than :func:`adaptive_remesh` because it goes through a signed
    distance volume in between. Holes are filled first via
    :func:`fill_hole_mrmesh` to keep the SDF well-defined.

    Args:
        trimesh_mesh: A ``trimesh.Trimesh``.
        voxel_size: Voxel size used to build the intermediate SDF volume.
            Smaller values preserve more detail at the cost of memory.
        get_metadata: If ``True``, also compute chamfer / max distance from
            the input.
        verbose: Print progress.

    Returns:
        ``(remeshed_trimesh, metadata)``.
    """
    t0 = time.time()
    metadata = {}

    mesh = build_mrmesh(trimesh_mesh.faces, trimesh_mesh.vertices)
    fill_hole_mrmesh(mesh)

    params = mrmesh.MeshToVolumeParams()
    params.surfaceOffset = 3
    params.type = mrmesh.MeshToVolumeParams.Type.Signed
    params.voxelSize = mrmesh.Vector3f.diagonal(voxel_size)
    voxelsShift = mrmesh.AffineXf3f()
    params.outXf = voxelsShift
    vdbVolume = mrmesh.meshToDistanceVdbVolume(mesh, params)

    gSettings = mrmesh.GridToMeshSettings()
    gSettings.voxelSize = params.voxelSize
    gSettings.isoValue = 0.0
    remeshed_mrmesh = mrmesh.gridToMesh(vdbVolume.data, gSettings)
    remeshed_mrmesh.transform(voxelsShift)

    verts_np = mrmeshnumpy.getNumpyVerts(remeshed_mrmesh)
    faces_np = mrmeshnumpy.getNumpyFaces(remeshed_mrmesh.topology)
    remeshed_trimesh = trimesh.Trimesh(vertices=verts_np, faces=faces_np)
    remeshed_trimesh = pack_trimesh(remeshed_trimesh)
    remeshed_trimesh._cache.clear()  # what packing computed (hashes, edges, areas)

    if get_metadata:
        orig_points = trimesh_mesh.sample(100000)
        testPoints_mrmesh = mrmeshnumpy.fromNumpyArray(orig_points)
        signed_distances_mrmesh = mrmesh.findSignedDistances(remeshed_mrmesh, testPoints_mrmesh)
        sdf_values = np.array(signed_distances_mrmesh.vec)
        chamfer_dist = np.mean(np.abs(sdf_values))
        max_dist = np.max(np.abs(sdf_values))

        metadata["remesh_chamfer_dist"] = chamfer_dist
        metadata["remesh_max_dist"] = max_dist
        metadata["remesh_num_vertices"] = len(remeshed_trimesh.vertices)
        metadata["remesh_num_faces"] = len(remeshed_trimesh.faces)

    if verbose:
        print(
            f"  Remeshed mesh: {len(remeshed_trimesh.vertices)} vertices, {len(remeshed_trimesh.faces)} faces."
        )
        if get_metadata:
            print(
                f"  Chamfer distance to original mesh: {chamfer_dist:.4f}, max dist: {max_dist:.4f}"
            )
        print(f"  SDF Remeshing time: {time.time()-t0:.2f}s")

    return remeshed_trimesh, metadata


def robust_remesh(
    original_mesh,
    remesh_voxel_size=1.0,
    remesh_method="sdf",
    allow_collapse=True,
    get_metadata=True,
    verbose=True,
):
    """Remesh a trimesh, preferring SDF remeshing and falling back to adaptive.

    Tries :func:`sdf_remesh` first (more robust for irregular inputs). If it
    throws, returns an empty mesh, or produces a mesh that deviates too far
    from the original (``remesh_max_dist > 2.0``), falls back to
    :func:`adaptive_remesh` with the same effective voxel size.

    Args:
        original_mesh: Input ``trimesh.Trimesh``.
        remesh_voxel_size: Voxel size for ``sdf_remesh`` (and doubled as the
            target edge length for the adaptive fallback).
        remesh_method: ``"sdf"`` or ``"adaptive"``. ``"adaptive"`` skips the
            SDF path entirely.
        allow_collapse: Passed to the adaptive remesher; see its docstring.
        get_metadata: If ``True``, compute chamfer / max-distance metadata.
        verbose: Print progress and (if the SDF remesh raised) the exception
            that triggered the fallback.

    Returns:
        ``(remeshed_trimesh, metadata)``; ``metadata["remesh_method"]`` says
        which branch produced the result.
    """
    fallback_to_adaptive = False
    mesh = None
    metadata = {}

    if remesh_method == "sdf":
        try:
            mesh, remesh_metadata = sdf_remesh(
                original_mesh,
                voxel_size=remesh_voxel_size,
                get_metadata=get_metadata,
                verbose=verbose,
            )
            metadata.update(remesh_metadata)
            if get_metadata:
                metadata["remesh_method"] = "sdf"
            fallback_to_adaptive = (
                remesh_metadata["remesh_num_faces"] == 0
                or remesh_metadata["remesh_max_dist"] > 2.0
            )
        except Exception as e:
            fallback_to_adaptive = True
            if verbose:
                print(f"  SDF remeshing raised ({e}); will fall back to adaptive.")

    if verbose and fallback_to_adaptive:
        print("  Falling back to adaptive remeshing due to SDF remeshing issues.")

    if remesh_method == "adaptive" or fallback_to_adaptive:
        mesh, remesh_metadata = adaptive_remesh(
            original_mesh,
            target_edge_length=remesh_voxel_size * 2.0,
            allow_collapse=allow_collapse,
            get_metadata=get_metadata,
            verbose=verbose,
        )
        metadata.update(remesh_metadata)
        if get_metadata:
            metadata["remesh_method"] = "adaptive"

    return mesh, metadata


def _wendland_c2(r):
    """Wendland C² radial basis function ``(1 - r)^4 * (4 r + 1)``.

    Evaluated at ``r`` (typically a distance normalized to a support
    radius). Values at or beyond ``r = 1`` are zero. Used by
    :func:`_interpolate_displacement` as the smooth falloff weight.
    """
    mask = r < 1.0
    out = np.zeros_like(r)
    rm = r[mask]
    out[mask] = (1 - rm) ** 4 * (4 * rm + 1)
    return out


def _interpolate_displacement(vertices, ctrl_pos, ctrl_disp, radius):
    """Scatter a set of control-point displacements onto ``vertices``.

    Each control point ``ctrl_pos[i]`` contributes its displacement
    ``ctrl_disp[i]`` to every vertex within ``radius``, weighted by the
    Wendland C² falloff on the normalized distance.
    """
    disp = np.zeros_like(vertices)
    tree = cKDTree(vertices)
    for p, d in zip(ctrl_pos, ctrl_disp):
        idx = tree.query_ball_point(p, radius)
        if not idx:
            continue
        v = vertices[idx] - p
        r = np.linalg.norm(v, axis=1) / radius
        w = _wendland_c2(r)
        disp[idx] += w[:, None] * d
    return disp


def _static_falloff(vertices, static_pos, radius):
    """Per-vertex ``1 - exp(-d² / (2 r²))`` falloff against the nearest static point.

    Produces a scalar in ``[0, 1]`` per vertex: zero exactly on a static
    point and rising smoothly to 1 far away. Used by :func:`augment_mesh`
    to keep the augmented mesh anchored at the original mesh's vertices.
    """
    tree = cKDTree(static_pos)
    dists, _ = tree.query(vertices, k=1)
    mask = 1.0 - np.exp(-(dists**2) / (2 * radius**2))
    return mask[:, None]


def augment_mesh(
    original_mesh: trimesh.Trimesh,
    mesh: trimesh.Trimesh = None,
    remesh_method="sdf",
    remesh_voxel_size=1.0,
    num_bumps_low=4,
    num_bumps_high=8,
    low_freq_strength=5,
    high_freq_strength=1,
    static_radius=5,
    low_radius=5,
    high_radius=1,
    get_metadata=True,
    verbose=True,
):
    """Apply random sub-triangle distortions to a remeshed mesh for data augmentation.

    Builds two sets of control points via farthest-point sampling: a small
    "low-frequency" set (big Wendland bumps) and a larger "high-frequency"
    set (small bumps). Random displacements are scattered onto the mesh
    vertices through the Wendland kernel, then attenuated by
    :func:`_static_falloff` against the original (pre-augmentation)
    vertices so the augmentation does not drift the mesh away from its
    source anchors.

    Args:
        original_mesh: The reference ``trimesh.Trimesh`` used as static
            anchors.
        mesh: Optional pre-remeshed ``trimesh.Trimesh``. If ``None``, the
            input is first remeshed via :func:`robust_remesh`.
        remesh_method: Which remeshing backend to use when ``mesh`` is
            ``None``; forwarded to :func:`robust_remesh`.
        remesh_voxel_size: Voxel size for the initial remesh.
        num_bumps_low: Number of low-frequency (large) control points.
        num_bumps_high: Number of high-frequency (small) control points.
        low_freq_strength: Standard deviation of the low-frequency
            displacements (in mesh units).
        high_freq_strength: Standard deviation of the high-frequency
            displacements.
        static_radius: Falloff radius for the static-point mask.
        low_radius: Support radius of the Wendland kernel for low-frequency
            bumps.
        high_radius: Support radius of the Wendland kernel for
            high-frequency bumps.
        get_metadata: Passed to :func:`robust_remesh` when a remesh is
            performed internally.
        verbose: Print per-stage timings.

    Returns:
        ``(augmented_trimesh, metadata)``.
    """
    t0 = time.time()
    metadata = {}
    original_verts = np.asarray(original_mesh.vertices)
    if mesh is None:
        mesh, remesh_metadata = robust_remesh(
            original_mesh,
            remesh_voxel_size=remesh_voxel_size,
            remesh_method=remesh_method,
            get_metadata=get_metadata,
            verbose=verbose,
        )
        metadata.update(remesh_metadata)
        if verbose:
            print(f"  Mesh augmentation time for remesh: {time.time()-t0:.2f}s")

    vertices = np.asarray(mesh.vertices)
    static_pos = original_verts

    vertices_subsampled = np.random.choice(
        len(vertices), size=min(len(vertices), 16384), replace=False
    )
    vertices_subsampled = vertices[vertices_subsampled]
    low_pos = meshiki.fps(vertices_subsampled, num_bumps_low, backend="kdline")
    high_pos = meshiki.fps(vertices_subsampled, num_bumps_high, backend="kdline")

    low_disp = np.random.randn(num_bumps_low, 3) * low_freq_strength
    high_disp = np.random.randn(num_bumps_high, 3) * high_freq_strength

    if verbose:
        print(f"  Mesh augmentation time for fps: {time.time()-t0:.2f}s")

    disp_low = _interpolate_displacement(vertices, low_pos, low_disp, low_radius)
    disp_high = _interpolate_displacement(vertices, high_pos, high_disp, high_radius)
    disp = disp_low + disp_high

    if verbose:
        print(f"  Mesh augmentation time for interpolate: {time.time()-t0:.2f}s")

    mask = _static_falloff(vertices, static_pos, radius=static_radius)
    disp *= mask

    if verbose:
        print(f"  Mesh augmentation time for falloff: {time.time()-t0:.2f}s")

    new_vertices = vertices + disp

    if verbose:
        print(f"  Mesh augmentation time: {time.time()-t0:.2f}s")

    return (
        trimesh.Trimesh(
            vertices=new_vertices,
            faces=np.asarray(mesh.faces),
            process=False,
        ),
        metadata,
    )


def _compute_fine_nvv(
    mesh,
    augmented_mrmesh,
    res_fine,
    augment,
    remeshed_mesh,
    augmented_mesh,
    get_metadata,
    verbose,
):
    """Compute fine-resolution occupancy + NVV for one processed mesh.

    The occupancy mask is taken from the (possibly augmented) mrmesh, while
    the NVV direction field is queried against the pre-augmentation
    ``mesh`` — :func:`compute_sparse_direction` remaps each augmented voxel
    back through the pre/post vertex pair when ``augment`` is ``True``.

    Returns:
        ``(occ_fine, dir_fine, dir_metadata)``.
    """
    if verbose:
        print(f"\n--- Processing Fine Resolution ({res_fine}) ---")
    occ_fine = get_precise_occupancy(augmented_mrmesh, res_fine, verbose=verbose)
    dir_fine, dir_metadata = compute_sparse_direction(
        mesh,
        occ_fine,
        res_fine,
        augmented=augment,
        prev_verts=remeshed_mesh.vertices if augment else None,
        post_verts=augmented_mesh.vertices if augment else None,
        get_metadata=get_metadata,
        verbose=verbose,
    )
    return occ_fine, dir_fine, dir_metadata


def _compute_coarse_sdf(augmented_mrmesh, res_fine, res_coarse, ratio, verbose):
    """Compute coarse occupancy and its packed coarse-to-fine SDF payload.

    Builds a downscaled copy of ``augmented_mrmesh`` (so one coarse voxel
    occupies a unit cube), finds the coarse occupancy mask, expands every
    coarse voxel to its ``r^3`` fine children, and queries the SDF at each
    child center.

    Returns:
        ``(occ_coarse, sdf_coarse)`` where ``sdf_coarse`` has shape
        ``(N, r^3)``; both are empty arrays when no coarse voxel is
        occupied.
    """
    if verbose:
        print(f"\n--- Processing Coarse Resolution ({res_coarse}) ---")

    # Downscale the augmented mesh so one coarse voxel occupies a unit cube.
    mesh_coarse = mrmesh.Mesh(augmented_mrmesh)
    scale_down_val = 1.0 / ratio
    col_x_down = mrmesh.Vector3f(scale_down_val, 0.0, 0.0)
    col_y_down = mrmesh.Vector3f(0.0, scale_down_val, 0.0)
    col_z_down = mrmesh.Vector3f(0.0, 0.0, scale_down_val)
    scale_down_mtx = mrmesh.Matrix3f(col_x_down, col_y_down, col_z_down)
    scale_down = mrmesh.AffineXf3f.linear(scale_down_mtx)
    mesh_coarse.transform(scale_down)
    mesh_coarse.invalidateCaches()

    occ_coarse = get_precise_occupancy(mesh_coarse, res_coarse, verbose=verbose)
    del mesh_coarse
    N = len(occ_coarse)
    ratio_cubed = int(ratio) ** 3

    if verbose:
        print("Generating Coarse-to-Fine SDF mapping...")

    if N > 0:
        if verbose:
            print(f"  Mapped {N} coarse voxels to {N * ratio_cubed} fine voxels.")
            print(f"Computing sparse SDF (direct query) for {N * ratio_cubed} voxels...")
        t0 = time.time()
        # compute_sparse_sdf over get_coords_coarse2fine's list, a block of
        # coarse voxels at a time (their children are a block of that list)
        sdf_coarse = np.empty((N, ratio_cubed))
        step = max(1, _SDF_CHUNK // ratio_cubed)
        for start in range(0, N, step):
            children = get_coords_coarse2fine(occ_coarse[start : start + step], ratio)
            _signed_distances(
                augmented_mrmesh,
                children.astype(np.float32) + 0.5,
                sdf_coarse[start : start + step].reshape(-1),
            )
        sdf_coarse /= res_fine
        if verbose:
            print(f"  Sparse SDF calculation complete. Time: {time.time()-t0:.2f}s")
    else:
        if verbose:
            print("  No coarse voxels occupied. Skipping SDF calculation.")
        sdf_coarse = np.array([], dtype=np.float32).reshape(0, ratio_cubed)

    return occ_coarse, sdf_coarse


def process_one_mesh(
    input_file,
    res_coarse=64,
    res_fine=128,
    pad=1.5,
    round_verts=True,
    decimate_length=8.0,
    vertex_merge_threshold=2.0,
    augment=False,
    augment_density=True,
    augment_strength=1.0,
    remesh_method="sdf",
    cast=True,
    get_metadata=True,
    verbose=True,
):
    """End-to-end preprocessing of a single mesh file for training or inference.

    Loads a mesh, scales and discretizes it into a fine voxel grid, and
    computes the sparse payload used throughout the codebase:

    * ``occ_fine`` — fine-resolution occupancy mask.
    * ``nvv_fine`` — voxelized nearest-vertex vectors at each occupied fine
      voxel.
    * ``occ_coarse`` — coarse-resolution occupancy mask.
    * ``sdf_coarse2fine`` — per coarse voxel, ``r^3`` SDF values at its
      fine children (packed into one row).

    Optionally performs training-time data augmentation: random subdivision
    density increase, random scale/translation in the voxel grid, and
    sub-triangle ARAP-style random distortions via :func:`augment_mesh`.

    Args:
        input_file: Path to the input mesh (any format ``trimesh.load``
            understands; the ``.ply`` files produced by
            ``prepare_dataset`` are the usual input).
        res_coarse: Coarse grid resolution.
        res_fine: Fine grid resolution. Must be an integer multiple of
            ``res_coarse``.
        pad: Number of coarse voxels of padding around the bounding box.
        round_verts: If ``True``, snap discretized vertices to voxel
            centers.
        decimate_length: Minimum edge length threshold for post-
            discretization decimation. ``0`` disables decimation.
        vertex_merge_threshold: Minimum vertex distance for the merge step
            in :func:`discretize_mesh`.
        augment: If ``True``, applies random scale / translation and
            sub-triangle distortions.
        augment_density: If ``True``, also randomly subdivides the input
            mesh up to a face-count cap before discretization (only
            relevant under ``augment=True``).
        augment_strength: Scalar multiplier for the distortion amplitude.
        remesh_method: ``"sdf"`` or ``"adaptive"``; passed through to
            :func:`robust_remesh`.
        cast: If ``True``, cast the output arrays to compact dtypes
            (float16 / uint{8,16,32}) before returning to save memory
            during on-disk caching.
        get_metadata: If ``True``, populate the metadata dict with chamfer,
            max-distance, face-sampling, and remesh statistics.
        verbose: Print per-stage progress.

    Returns:
        ``(results, trimesh_mesh, augmented_mesh, metadata)``:

        * ``results``: dict of sparse tensors (``occ_fine``, ``nvv_fine``,
          ``res_fine``, ``occ_coarse``, ``sdf_coarse2fine``, ``res_coarse``).
        * ``trimesh_mesh``: the decimated discretized mesh as a
          ``trimesh.Trimesh``.
        * ``augmented_mesh``: the same mesh *after* the optional
          sub-triangle distortions (or ``trimesh_mesh`` when
          ``augment=False``).
        * ``metadata``: dict of per-sample statistics.
    """
    t0 = time.time()

    ratio = int(res_fine / res_coarse)
    results = {}
    metadata = {}

    if verbose:
        print(f"Loading {input_file}...")
    try:
        orig_trimesh_mesh = trimesh.load(input_file, force="mesh", process=False)
    except Exception as e:
        if verbose:
            print(f"Error loading mesh {input_file}: {e}")
        raise e

    if augment and augment_density:
        # Cap the subdivided face count at ~32k so downstream preprocessing
        # stays within a bounded memory budget even for initially-coarse inputs.
        MAX_FACES = 32000
        face_mux = MAX_FACES / len(orig_trimesh_mesh.faces)
        if face_mux > 4.0:
            max_subdiv = np.log(face_mux) / np.log(4)
            max_subdiv = np.floor(max_subdiv).astype(int)
            subdiv = np.random.randint(0, max_subdiv + 1)
        else:
            subdiv = 0
        for _ in range(subdiv):
            orig_trimesh_mesh = orig_trimesh_mesh.subdivide()

    metadata["original_num_vertices"] = len(orig_trimesh_mesh.vertices)
    metadata["original_num_faces"] = len(orig_trimesh_mesh.faces)
    metadata["original_num_edges"] = len(orig_trimesh_mesh.edges)

    mesh = build_mrmesh(
        orig_trimesh_mesh.faces, orig_trimesh_mesh.vertices
    )

    mesh, metadata_discretize = discretize_mesh(
        mesh,
        res_fine,
        pad * ratio,
        merge_threshold=vertex_merge_threshold,
        round_verts=round_verts,
        verbose=verbose,
    )
    metadata.update(metadata_discretize)

    verts_np = mrmeshnumpy.getNumpyVerts(mesh)
    faces_np = mrmeshnumpy.getNumpyFaces(mesh.topology)
    discretized_mesh = trimesh.Trimesh(vertices=verts_np, faces=faces_np)

    if decimate_length > 0.0:
        decimate_mrmesh(mesh, min_edge_length=decimate_length)

    verts_np = mrmeshnumpy.getNumpyVerts(mesh)
    faces_np = mrmeshnumpy.getNumpyFaces(mesh.topology)
    trimesh_mesh = trimesh.Trimesh(vertices=verts_np, faces=faces_np)

    metadata["discretized_num_vertices"] = len(discretized_mesh.vertices)
    metadata["discretized_num_faces"] = len(discretized_mesh.faces)
    metadata["discretized_num_edges"] = len(discretized_mesh.edges)

    metadata["decimated_num_vertices"] = len(trimesh_mesh.vertices)
    metadata["decimated_num_faces"] = len(trimesh_mesh.faces)
    metadata["decimated_num_edges"] = len(trimesh_mesh.edges)

    if get_metadata:
        orig_points = discretized_mesh.sample(100000)
        testPoints_mrmesh = mrmeshnumpy.fromNumpyArray(orig_points)
        signed_distances_mrmesh = mrmesh.findSignedDistances(mesh, testPoints_mrmesh)
        sdf_values = np.array(signed_distances_mrmesh.vec)
        chamfer_dist = np.mean(np.abs(sdf_values))
        max_dist = np.max(np.abs(sdf_values))

        metadata["decimated_chamfer_dist"] = chamfer_dist
        metadata["decimated_max_dist"] = max_dist

    if augment:
        remeshed_mesh, remesh_metadata = robust_remesh(
            trimesh_mesh,
            remesh_voxel_size=1,
            remesh_method=remesh_method,
            get_metadata=get_metadata,
            verbose=verbose,
        )
        metadata.update(remesh_metadata)
        augmented_mesh, aug_metadata = augment_mesh(
            trimesh_mesh,
            mesh=remeshed_mesh,
            remesh_voxel_size=1,
            num_bumps_low=32,
            num_bumps_high=64,
            low_freq_strength=0.5 * augment_strength,
            high_freq_strength=1 * augment_strength,
            static_radius=res_fine // 8,
            low_radius=res_fine // 2,
            high_radius=res_fine // 8,
            get_metadata=get_metadata,
            verbose=verbose,
        )
        metadata.update(aug_metadata)
        augmented_mrmesh = build_mrmesh(
            augmented_mesh.faces, augmented_mesh.vertices
        )
    else:
        if get_metadata:
            remeshed_mesh, remesh_metadata = robust_remesh(
                trimesh_mesh,
                remesh_voxel_size=1,
                remesh_method=remesh_method,
                get_metadata=get_metadata,
                verbose=verbose,
            )
            metadata.update(remesh_metadata)
        augmented_mesh = trimesh_mesh
        augmented_mrmesh = mesh

    # --- Fine-resolution occupancy + NVV ---
    occ_fine, dir_fine, dir_metadata = _compute_fine_nvv(
        mesh,
        augmented_mrmesh,
        res_fine,
        augment,
        remeshed_mesh if augment else None,
        augmented_mesh,
        get_metadata,
        verbose,
    )
    metadata.update(dir_metadata)

    results["occ_fine"] = occ_fine
    results["nvv_fine"] = dir_fine
    results["res_fine"] = res_fine

    # --- Coarse-resolution occupancy + packed SDF payload ---
    occ_coarse, sdf_coarse = _compute_coarse_sdf(
        augmented_mrmesh, res_fine, res_coarse, ratio, verbose
    )

    results["occ_coarse"] = occ_coarse
    results["sdf_coarse2fine"] = sdf_coarse
    results["res_coarse"] = res_coarse

    if cast:
        results["nvv_fine"] = results["nvv_fine"].astype(np.float16)
        results["sdf_coarse2fine"] = results["sdf_coarse2fine"].astype(np.float16)

        if res_coarse <= 2**8:
            results["occ_coarse"] = results["occ_coarse"].astype(np.uint8)
        elif res_coarse <= 2**16:
            results["occ_coarse"] = results["occ_coarse"].astype(np.uint16)
        else:
            results["occ_coarse"] = results["occ_coarse"].astype(np.uint32)

        if res_fine <= 2**8:
            results["occ_fine"] = results["occ_fine"].astype(np.uint8)
        elif res_fine <= 2**16:
            results["occ_fine"] = results["occ_fine"].astype(np.uint16)
        else:
            results["occ_fine"] = results["occ_fine"].astype(np.uint32)

    metadata["num_occ_coarse"] = len(results["occ_coarse"])
    metadata["num_occ_fine"] = len(results["occ_fine"])

    quad_ratio = compute_quad_ratio(trimesh_mesh)
    metadata["quad_ratio"] = quad_ratio

    if verbose:
        print(f"Done processing mesh in {time.time() - t0:.2f} seconds.")

    return results, trimesh_mesh, augmented_mesh, metadata


def compute_quad_ratio(mesh: trimesh.Trimesh):
    """Return the fraction of faces that can be paired into quads.

    Runs ``meshiki``'s quadrangulation pass on a copy of the mesh and
    reports its ``quad_ratio`` — a scalar in ``[0, 1]`` that is close to 1
    for meshes with largely quadrilateral topology and 0 for purely
    triangle-dominated ones. Used as a conditioning signal for the flow
    model.
    """
    meshiki_mesh = meshiki.Mesh(mesh.vertices, mesh.faces)
    meshiki_mesh.quadrangulate(thresh_bihedral=5, thresh_convex=185)
    return meshiki_mesh.quad_ratio
