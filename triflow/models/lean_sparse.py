# Added by Spellcast3D (2026-11-03) to this fork of TriFlow, derived from TriFlow (Copyright (c) 2026 Haoxuan Li),
# under its licence (the Automotive Development Public Non-Commercial License v1.0, see LICENSE): memory-lean
# inference forms of Direct3D-S2's sparse VAE layers as TriFlow uses them; see CHANGES.md.

"""Memory-lean forms of Direct3D-S2's sparse VAE layers, for inference.

Each form gives the same bits as the layer it stands in for: the same torch kernels on the same numbers in the
same precision, only in pieces (a group of channels, a slab of voxels) so that the full-size float32 / float64
copies the original forms make never exist together. A VAE with millions of fine voxels then fits a smaller card.

They take over only while autograd is off (training keeps the original forms) and can be switched off with the
environment variable TRIFLOW_LEAN_VAE=0, to compare against the original forms. The NVV decoder's own lean paths
(its finest level in slabs, the subdivision by parent lookup) live in direct3ds2_sparse_vae.py and follow the same
switch.

Why the pieces give the same bits:
- group norm: torch's CUDA group norm computes each (sample, group) row's mean and variance from that row alone
  (a Welford reduction whose block size depends only on the row's length), then each channel's output as
  a * x + b from its own row statistics, weight and bias. One group's channels normalised on their own (as a
  one-group norm) therefore come out exactly as they do inside the whole tensor.
- mean pooling (SparseDownsample): the original sums in float64 by atomic adds, which have no fixed order; for
  float16 features a parent's sum of at most 2^3 children is exact in float64 whatever the order, so summing a
  slice of channels at a time gives the same sums, and the same division then gives the same result. Other
  precisions keep the original path.
- SiLU written over its input gives the values the out-of-place SiLU gives.
"""

import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from direct3d_s2.models.autoencoders.encoder import SparseDownBlock3d
from direct3d_s2.modules import sparse as sp
from direct3d_s2.modules.sparse import SparseTensor

# float64 working memory a pooling pass may take for one slice of channels (bytes); a slice is at least one channel
POOL_SLICE_BYTES = 128 << 20


def lean_enabled() -> bool:
    """Whether the lean forms run: autograd off, and not switched off by TRIFLOW_LEAN_VAE=0."""
    return not torch.is_grad_enabled() and os.environ.get("TRIFLOW_LEAN_VAE", "1") != "0"


def _group_norm_channels(norm: nn.GroupNorm, feats: torch.Tensor, cols: slice) -> torch.Tensor:
    """``norm`` (one of its groups: the channels ``cols``) over the rows ``feats`` (one sample), in float32, as
    a (channels, rows) tensor: the values the whole-tensor group norm gives these channels."""
    group = torch.empty((1, cols.stop - cols.start, feats.shape[0]), dtype=torch.float32, device=feats.device)
    group[0].copy_(feats[:, cols].t())
    weight = norm.weight[cols] if norm.weight is not None else None
    bias = norm.bias[cols] if norm.bias is not None else None
    # torch.group_norm is what F.group_norm calls, without its Python check against a one-value group (the whole
    # tensor's group norm accepts a one-voxel sample, so its one-group pieces must too)
    return torch.group_norm(group, 1, weight, bias, norm.eps, torch.backends.cudnn.enabled)[0]


class LeanSparseGroupNorm32(sp.SparseGroupNorm32):
    """SparseGroupNorm32 one group of channels at a time (the original normalises a float32 copy of the whole
    tensor, with a transposed copy and a zeroed buffer beside it: about nine times the float16 input)."""

    def forward(self, x: SparseTensor) -> SparseTensor:
        if not lean_enabled():
            return super().forward(x)
        feats = x.feats
        out = torch.zeros(feats.shape, dtype=feats.dtype, device=feats.device)
        width = feats.shape[1] // self.num_groups
        for rows in x.layout:
            for g in range(self.num_groups):
                cols = slice(g * width, (g + 1) * width)
                out[rows, cols] = _group_norm_channels(self, feats[rows], cols).t()
        return x.replace(out)


class SparseSiLUInPlace(sp.SparseSiLU):
    """SparseSiLU written over its input: for a SiLU whose input nothing else reads (inside an nn.Sequential,
    after another layer)."""

    def forward(self, input: SparseTensor) -> SparseTensor:
        if not lean_enabled():
            return super().forward(input)
        return input.replace(F.silu(input.feats, inplace=True))


class _MeanPool:
    """SparseDownsample's mean pooling over one coordinate set, for any number of feature tensors on it.

    The coordinates, their order and the parents' order are SparseDownsample's (Direct3D-S2, spatial.py); the
    mean is torch.scatter_reduce's "mean" onto zeros as that layer calls it, which counts the zero it starts from:
    (0 + the children's sum) / (1 + their number)."""

    def __init__(self, input: SparseTensor, factor):
        DIM = input.coords.shape[-1] - 1
        factor = factor if isinstance(factor, tuple) else (factor,) * DIM
        assert DIM == len(factor), "Input coordinates must have the same dimension as the downsample factor."
        coord = list(input.coords.unbind(dim=-1))
        for i, f in enumerate(factor):
            coord[i + 1] = coord[i + 1] // f
        MAX = [coord[i + 1].max().item() + 1 for i in range(DIM)]
        OFFSET = torch.cumprod(torch.tensor(MAX[::-1]), 0).tolist()[::-1] + [1]
        code = sum([c * o for c, o in zip(coord, OFFSET)])
        del coord
        code, self.idx = code.unique(return_inverse=True)
        self.count = torch.bincount(self.idx, minlength=code.shape[0]).unsqueeze(1).to(torch.float64).add_(1)
        self.coords = torch.stack(
            [code // OFFSET[0]] + [(code // OFFSET[i + 1]) % MAX[i] for i in range(DIM)], dim=-1
        )
        self.factor = factor

    def sums(self, feats: torch.Tensor, rows=slice(None), out: torch.Tensor = None) -> torch.Tensor:
        """The float64 sums of ``feats`` (the rows ``rows`` of the input) per parent, added to ``out``."""
        if out is None:
            out = torch.zeros((self.count.shape[0], feats.shape[1]), dtype=torch.float64, device=feats.device)
        return out.index_add_(0, self.idx[rows], feats.double())

    def mean(self, sums: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        return (sums / self.count).to(dtype)

    def pool(self, feats: torch.Tensor) -> torch.Tensor:
        """The pooled float16 features, a slice of channels at a time."""
        out = torch.empty((self.count.shape[0], feats.shape[1]), dtype=feats.dtype, device=feats.device)
        width = max(1, POOL_SLICE_BYTES // (8 * max(1, feats.shape[0])))
        for c0 in range(0, feats.shape[1], width):
            cols = slice(c0, c0 + width)
            out[:, cols] = self.mean(self.sums(feats[:, cols]), feats.dtype)
        return out

    def tensor(self, input: SparseTensor, feats: torch.Tensor) -> SparseTensor:
        """The pooled tensor as SparseDownsample returns it (without the cache entries for SparseUpsample, which
        nothing in TriFlow's VAEs reads)."""
        out = SparseTensor(feats, self.coords, input.shape)
        out._scale = tuple([s // f for s, f in zip(input._scale, self.factor)])
        out._spatial_cache = input._spatial_cache
        return out


class LeanSparseDownBlock3d(SparseDownBlock3d):
    """SparseDownBlock3d whose activation and pooling run one group of channels at a time.

    The original normalises the whole fine tensor, keeps the activated copy and pools it and the input through
    float64 copies (and a float64 tensor of ones) of the whole tensor. Here each group is normalised, activated and
    pooled on its own, so the fine level holds only the input and one group's working copies; the pooling
    coordinates are computed once for both poolings. Used when its activation is GroupNorm32 + SiLU, its pooling
    a mean, and the features float16 (the encoders under autocast); otherwise the original forward runs.

    ``pool_level`` and ``out_level`` are the two halves of the forward, for a caller that lets go of the finer
    level between them (SparseNVVEncoder.forward)."""

    def lean_applies(self, x: SparseTensor) -> bool:
        return (
            lean_enabled()
            and x.feats.dtype == torch.float16
            and len(self.act_layers) == 2
            and isinstance(self.act_layers[0], sp.SparseGroupNorm32)
            and isinstance(self.act_layers[1], sp.SparseSiLU)
            and isinstance(self.down, sp.SparseDownsample)
            and self.down.mode == "mean"
        )

    def _forward(self, x: SparseTensor) -> SparseTensor:
        if not self.lean_applies(x):
            return super()._forward(x)
        return self.out_level(*self.pool_level(x))

    def pool_level(self, x: SparseTensor):
        """The activated input and the input, pooled to the coarser level: ``(h, x)``."""
        norm = self.act_layers[0]
        pool = _MeanPool(x, self.down.factor)
        feats = x.feats
        h = torch.empty((pool.count.shape[0], feats.shape[1]), dtype=feats.dtype, device=feats.device)
        width = feats.shape[1] // norm.num_groups
        for g in range(norm.num_groups):
            cols = slice(g * width, (g + 1) * width)
            sums = None
            for rows in x.layout:
                act = _group_norm_channels(norm, feats[rows], cols).t().to(feats.dtype)
                sums = pool.sums(F.silu(act, inplace=True), rows, sums)
                del act
            h[:, cols] = pool.mean(sums, feats.dtype)
            del sums
        return pool.tensor(x, h), pool.tensor(x, pool.pool(feats))

    def out_level(self, h: SparseTensor, x: SparseTensor) -> SparseTensor:
        """The coarser level's convolutions and the skip connection, on ``pool_level``'s output."""
        h = self.out_layers(h)
        return h + self.skip_connection(x)


def use_lean_layers(blocks: nn.Module) -> None:
    """Give the layers under ``blocks`` (a VAE's down- or upsampling blocks) their lean forms, in place: the same
    modules, parameters and state-dict keys, with a forward that saves memory while autograd is off."""
    for module in blocks.modules():
        if type(module) is SparseDownBlock3d:
            module.__class__ = LeanSparseDownBlock3d
        elif type(module) is sp.SparseGroupNorm32:
            module.__class__ = LeanSparseGroupNorm32
        elif isinstance(module, nn.Sequential):
            for i, layer in enumerate(module):
                if i > 0 and type(layer) is sp.SparseSiLU:
                    layer.__class__ = SparseSiLUInPlace
