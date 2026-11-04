# Changes to TriFlow in this fork (ADPNCL 1.0, section 3.4)

This fork (github.com/IgorAherne/triflow-spellcast3d) of TriFlow (github.com/lihcxr/TriFlow, commit 873a2cd) carries
the changes below, made for Spellcast3D. Every modification here is derived from TriFlow, the Covered Software
provided by its Contributor, Haoxuan Li (Copyright (c) 2026 Haoxuan Li), under the Automotive Development Public
Non-Commercial License v1.0 (LICENSE). Each changed file says so near its top ("Changed by Spellcast3D (date): ...")
and keeps its original notice; this file documents the differences and the date of each, as section 3.4 (a) asks,
and is what is provided to the Contributor under section 3.4 (b).

## 2026-11-03 - triflow/utils/mesh_reconstruction.py: small holes closed (Spellcast3D)

`topology_flow2mesh_QEM` gained `fill_holes_up_to` (default 6): after pyfqmr's simplification and before the normals
are fixed, `fill_small_holes` closes the boundary loops of at most that many edges (a missing triangle or two, the
"quad holes" the simplification leaves where the input had none), each triangulated with the least total area and
the shortest chords (`_loop_triangles`) and wound like the faces around it; loops through a non-manifold vertex,
loops that repeat a vertex, islands (a loop that is the whole rim of a small piece) and loops wider than 5 % of the
mesh's bounding diagonal are left alone. Why: Spellcast3D's artists saw such holes on otherwise clean meshes; the
rims the input itself has (an open bottom) are not touched.

## 2026-11-03 - inference.py: statistics only when needed, the card's memory released between phases (Spellcast3D)

`process_one_mesh` is called with `get_metadata` only when `face_count` or `quad_ratio` is None (the statistics serve
those defaults alone: 100,000 signed distances and more, seconds and memory on a large mesh). `torch.cuda.empty_cache()`
after the two encoders, after the sampling and once the decoded field is on the CPU, with the GPU tensors dropped
before the CPU stage: torch's cache otherwise kept each phase's peak beside the next one's (18.7 GB reserved for
9.2 GB of tensors on a 2.2 M-voxel model), which on a 12 GB card spilled into shared system memory and slowed the
decode tenfold. The results are unchanged.


## 2026-11-03 - the VAEs' inference in less GPU memory, same results (Spellcast3D)

Why: on a large model (the "tree": 9.9 M narrow-band SDF voxels into the SDF encoder, 2.2 M fine voxels out of the
NVV decoder) the SDF encode and the NVV decode each held about 9 GB of tensors, beyond an 8 GB card; now about 2.7 and
3.5 GB, weights included (RTX 3060). The outputs are bit-identical to the original code's (the SDF latent, the NVV
latent and the decoded field, checked on two models in one process with TRIFLOW_LEAN_VAE=0 against =1, and against
the original code's saved outputs). The new paths run only while autograd is off (training keeps the original
code) and the environment variable TRIFLOW_LEAN_VAE=0 switches them off.

- triflow/models/lean_sparse.py (new): memory-lean forms of Direct3D-S2's sparse layers, swapped in by class (same
  parameters and state-dict keys): `LeanSparseGroupNorm32` normalises one group of channels at a time with the same
  torch kernel (the original makes a float32 copy, a transposed copy and a zeroed buffer of the whole tensor);
  `LeanSparseDownBlock3d` normalises, activates and mean-pools one group at a time and pools the skip input a slice
  of channels at a time (the original pools through float64 copies, and a float64 tensor of ones, of the whole
  fine tensor), its pooling coordinates computed once for both poolings, as SparseDownsample computes them; for
  float16 features, the encoders' type under autocast, the float64 sums are exact in any order, so the result is
  the same (other types keep the original path); `SparseSiLUInPlace` for a SiLU whose input nothing else reads.
- triflow/models/direct3ds2_sparse_vae.py: `SparseReferencedSubdivide` gives each reference voxel its parent's
  features by lookup instead of expanding every voxel into 2^3 children first (6.4 GB at the tree's finest level);
  `SparseNVVDecoder` decodes its finest level in slabs of x (`SLAB_VOXELS`, 2^17 fine voxels) when the model has more
  fine voxels: each slab's subdivision and 3x3x3 convolution run with the one-voxel rim the convolution reads, only
  the slab's own rows are kept, and out_layer runs once on the gathered rows (in the precision it computes in, so
  cuBLAS sees the same call as on the whole grid); torch's cache is emptied between its levels then. On torchsparse's
  gather-scatter dataflow (GPUs below sm_75) the slab's per-offset products are cuBLAS calls with fewer rows, which
  may change the last bit of a few values (none measured at this slab size on an RTX 3060 made to use it).
  `SparseNVVEncoder.forward` runs each lean down block in its two halves so that the fine level is freed before the
  coarser level's convolutions, and on a large input empties torch's cache before the first level and after each
  pooling (each level's tensors have sizes of their own; without expandable segments, which Windows lacks, the
  cache kept them side by side). `Direct3ds2SparseVAE` swaps the lean layers into its encoder's and decoder's blocks.
- triflow/utils/sparse_voxel.py: `get_coords_coarse2fine(..., rows=)` builds only the children asked for, with the
  same values and order.
- triflow/callbacks/latent_flow.py: `GetCondition.get_sdf_latent` builds the fine coordinates of the SDF's narrow
  band only (the original built all 13 M children's int64 coordinates, then masked them), as int32, the type the
  encoder converts them to.
## 2026-11-04 - triflow/utils/mesh_reconstruction.py: the mesh built through build_mrmesh (Spellcast3D)

`trimesh2mrmesh` builds through `mesh_processing.build_mrmesh`: MeshLib's own builder as before, or with
`TRIFLOW_FIXED_BUILD=1` the non-manifold spots of the dense mesh resolved in a fixed order first (see that file's
entry), so that the projections and the QEM run on the same mesh every time when runs are compared. The default
run is unchanged.

## 2026-11-04 - triflow/utils/mesh_reconstruction.py: topology_flow2mesh_QEM holds less memory (Spellcast3D)

pyfqmr's `setMesh` (its own copy of the dense mesh, 740 MB on a 2 M-face mesh) runs right before `simplify_mesh`
instead of at the top of the function, the MeshLib mesh, its tree and the projections are dropped once the filtered
vectors are known, and the KD-tree over the voxel centres is built only inside the `debug_output` branch, the one
place that reads it (0.6 s and 100 MB per model otherwise). The same calls in the same order on the same arrays:
the output is unchanged. Why: the stage's RAM peak on a large model, on 16 GB PCs.


## 2026-11-04 - triflow/utils/mesh_processing.py: MeshLib meshes built in a fixed order; occupancy and signed distances read faster; less memory (Spellcast3D)

- `build_mrmesh(faces, vertices)` and `split_nonmanifold` (new): every MeshLib mesh this file builds goes through
  `build_mrmesh` (`process_one_mesh`'s first build and the augmented one, `discretize_mesh`'s rebuild,
  `adaptive_remesh` and its statistics, `sdf_remesh`); `mesh_reconstruction.trimesh2mrmesh` uses it too. By default
  it is the published call, `meshFromFacesVerts(faces, vertices)`, whose repair of non-manifold input
  (`duplicateNonManifoldVertices=True`) runs in parallel in an order that changes from run to run: the same arrays
  built three times gave different meshes (the tree's input, 283,648 faces, came out with 283,584 / 283,596 /
  283,597 faces kept and 143,291 / 143,295 / 143,283 vertices), and everything after the build inherits the
  difference (occupancy, latents, the output mesh). With the environment variable `TRIFLOW_FIXED_BUILD=1`
  `split_nonmanifold` resolves the non-manifold spots first, in a fixed order: the faces on every edge are paired
  in face order (the lowest-index face with the lowest-index face that runs the edge the other way), every vertex
  gets one copy per fan of faces joined around it (the fan of the lowest face keeps the vertex's index), a face
  that still shares an over-full edge after that gets its own three vertices, faces that repeat a vertex index are
  dropped (MeshLib skips them too), and MeshLib then builds the result with `duplicateNonManifoldVertices=False`
  and must keep every face. Two runs then give identical occ_fine, nvv_fine, dense mesh, occ_coarse,
  sdf_coarse2fine and remesh on the tree and the ork. It is not the default because its mesh is not MeshLib's:
  4,270 copies on the tree's input against ~3,620 from MeshLib's repair (which also skips ~55 faces), and the
  retopology's output from it carried about 7 % more faces and twice the tiny boundary loops (the ork: 12,536
  faces and 65 non-manifold edges against 11,687 and 41). The switch serves the comparisons of this fork's other
  changes against the published code (both sides built the same way) and nothing in a normal run.
- `get_precise_occupancy`: the voxel indices of Open3D's `VoxelGrid` are read from its binary PLY writer
  (`_voxel_grid_indices`; a temporary file) instead of a Python `Voxel` object per voxel. The array is identical,
  in the same order. Any other file layout falls back to `get_voxels()`. Tree, 2.19 M voxels: 5.1 s -> 1.9 s;
  1.08 GB -> 0.32 GB held while it runs.
- `compute_sparse_sdf` and `_compute_coarse_sdf`: MeshLib's float32 distances are copied straight into the float64
  result; `np.array(result.vec)` walked them one Python float at a time (6.5 s of the tree's 7 s). The points go to
  MeshLib 2^20 at a time, and `_compute_coarse_sdf` makes the fine children (`get_coords_coarse2fine`) a block of
  coarse voxels at a time instead of all 13 M as int64. The values are identical. The tree's coarse SDF:
  6.4 s -> 1.0 s; +791 MB -> +136 MB transient.
- `compute_sparse_direction`: each voxel's nearest triangle corner is gathered directly, without the (N, 3, 3)
  array of whole triangles: the same values, ~200 MB less on the tree.
- `adaptive_remesh` and `sdf_remesh`: trimesh's cached arrays are dropped once the remeshed mesh is packed
  (vertices and faces unchanged): ~200 MB less held on a 2 M-face mesh for as long as the mesh lives (through the
  sampling and the QEM). `_compute_coarse_sdf` frees its scaled copy of the mesh once the coarse occupancy is known.
- Why: the CPU stages' time and RAM in Spellcast3D's retopology; and TriFlow's results, which changed from run to
  run on Pixal3D's meshes. Proof that only the builds changed the results: every function above, given the same
  input mesh, returns arrays equal (np.array_equal, dtype and order) to the published code's on two models; see
  code/devtools/triflow/reports/cpu-report.md in the Spellcast3D repository.

## 2026-11-04 - triflow/utils/nvv.py: the priority watershed compiled, the bilateral filter in slabs, numba kernels cached (Spellcast3D)

- `get_target_point_priority_watershed`: the Dijkstra-style watershed runs in numba (`_priority_watershed`: a
  binary heap of `(dist, vert, root)` taken in Python's tuple order, as `heapq` took them; the regions depend on
  that order alone). The neighbours come from the faces (`_vertex_neighbors`, the same rows as the published
  `csr_matrix` over `mesh.edges_unique`, without trimesh caching its edge arrays on the mesh). The KD-tree queries
  use all cores; each query is answered on its own, so the result is the same. The float arithmetic is kept bit
  for bit: the seeds' distance was `np.linalg.norm` (`sqrt(x.dot(x))`, a BLAS dot), now `np.vecdot`, which runs
  the same dot per row. The loop's `x ** 2` on numpy scalars calls the C library's `pow` (it differs from `x * x`
  in the last bit for ~0.05 % of values), and the compiled loop calls the same `pow` with the exponent passed in at
  run time, so that it is not folded into `x * x`. Outputs (`refined_root_ids`, `target_pts_per_vert`) equal to
  the published ones on two models. Tree, 986 k vertices: 13.7 s -> 2.2 s, +786 MB -> +166 MB transient.
- `filter_nvv_geodesic_fast`: the lookup grid is built per slab along x (`_FILTER_GRID_BYTES`, 64 MB), holding
  the slab's voxels and those within `threshold` of it, instead of one grid over the whole bounding box (up to
  ~0.5 GB at 512^3). The kernel is unchanged, and every voxel's walk and sums are the same. Output equal to the
  published one on two models; the tree's transient +578 MB -> +259 MB.
- `cache=True` on the numba kernels: the filter kernel's 3-6.6 s compile happened in every process, and is now
  done once per install (the cached code is the same code; the output is bit-identical). numba writes its cache
  next to the source unless NUMBA_CACHE_DIR is set; Spellcast3D's launcher sets it to the venv.
- Why: the QEM stage's time and RAM in Spellcast3D's retopology; results unchanged.
