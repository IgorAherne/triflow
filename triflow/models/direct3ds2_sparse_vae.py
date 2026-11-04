# Copyright (c) 2026 Haoxuan Li.
# Licensed under the Automotive Development Public Non-Commercial License v1.0.
# See LICENSE for details.
# Changed by Spellcast3D (2026-11-03): inference in less GPU memory, same results (the finest decoder level in slabs,
# subdivision by parent lookup, lean encoder layers from lean_sparse.py); see CHANGES.md.
#
# Adapted from third_party/Direct3D-S2 (DreamTechAI/Direct3D-S2, MIT):
# SparseNVVEncoder / SparseNVVDecoder / Direct3ds2SparseVAE subclass
# SparseSDFEncoder / SparseSDFDecoder / SparseSDFVAE, and
# SparseReferencedSubdivideBlock3d subclasses SparseSubdivideBlock3d, to carry
# NVV features instead of SDF. See the class docstrings for what changed.

from typing import List, Literal, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from direct3d_s2.models.autoencoders.decoder import (
    SparseSDFDecoder,
    SparseSubdivideBlock3d,
)
from direct3d_s2.models.autoencoders.distributions import DiagonalGaussianDistribution
from direct3d_s2.models.autoencoders.encoder import SparseDownBlock3d, SparseSDFEncoder
from direct3d_s2.models.autoencoders.ss_vae import SparseSDFVAE
from direct3d_s2.modules import sparse as sp
from direct3d_s2.modules.sparse import SparseTensor

from triflow.models.lean_sparse import LeanSparseDownBlock3d, lean_enabled, use_lean_layers
from triflow.utils.sparse_voxel import find_coords_indices, fine_coords2coarse_coords

# fine voxels per slab of the NVV decoder's finest level; a model with fewer decodes that level whole
SLAB_VOXELS = 1 << 17


class SparseReferencedSubdivide(nn.Module):
    """Upsample a sparse tensor by a factor of 2 on each spatial axis.

    For each input voxel, emits ``2^D`` children that cover its volume in
    the finer grid (``D`` = number of spatial dimensions). Features are
    replicated from the parent voxel. If ``reference_coords`` is supplied,
    the upsampled child voxels are filtered down to the subset that also
    appears in ``reference_coords`` — used when we want the decoder to
    follow a known fine-resolution coordinate layout instead of producing
    the full regular grid.
    """

    def __init__(self):
        super(SparseReferencedSubdivide, self).__init__()

    def forward(self, input: SparseTensor, reference_coords=None) -> SparseTensor:
        """Return an upsampled SparseTensor.

        Args:
            input: Sparse input tensor with coords of shape ``(N, 1 + D)``
                (batch index in column 0).
            reference_coords: Optional target coord set; if given, only
                children whose coord appears in this set are kept.

        Returns:
            A SparseTensor at 2× the input's spatial scale.
        """
        if (
            reference_coords is not None
            and reference_coords.shape[1] == input.coords.shape[1]
            and lean_enabled()
        ):
            # the rows the expansion below keeps, without the expansion (2^D copies of every feature): each
            # reference voxel takes its parent's features
            parents = reference_coords.clone()
            parents[:, 1:] //= 2
            indices = find_coords_indices(parents, input.coords)
            del parents
            assert (
                indices >= 0
            ).all(), "Some upsampled coords not found in reference coords."
            new_coords = reference_coords.to(input.coords.dtype, copy=True)
            out = SparseTensor(input.feats[indices], new_coords, input.shape)
            out._scale = input._scale * 2
            out._spatial_cache = input._spatial_cache
            return out

        DIM = input.coords.shape[-1] - 1
        # upsample scale=2^DIM
        n_cube = torch.ones([2] * DIM, device=input.device, dtype=torch.int)
        n_coords = torch.nonzero(n_cube)
        n_coords = torch.cat([torch.zeros_like(n_coords[:, :1]), n_coords], dim=-1)
        factor = n_coords.shape[0]
        assert factor == 2**DIM
        new_coords = input.coords.clone()
        new_coords[:, 1:] *= 2
        new_coords = new_coords.unsqueeze(1) + n_coords.unsqueeze(0).to(
            new_coords.dtype
        )

        new_feats = input.feats.unsqueeze(1).expand(
            input.feats.shape[0], factor, *input.feats.shape[1:]
        )

        new_coords = new_coords.flatten(0, 1)
        new_feats = new_feats.flatten(0, 1)
        if reference_coords is not None:
            indices = find_coords_indices(reference_coords, new_coords)
            assert (
                indices >= 0
            ).all(), "Some upsampled coords not found in reference coords."
            new_feats = new_feats[indices]
            new_coords = new_coords[indices]

        out = SparseTensor(new_feats, new_coords, input.shape)
        out._scale = input._scale * 2
        out._spatial_cache = input._spatial_cache
        return out


class SparseReferencedSubdivideBlock3d(SparseSubdivideBlock3d):
    """Upsample-plus-conv block that respects a target coordinate set.

    Like ``SparseSubdivideBlock3d`` but uses
    :class:`SparseReferencedSubdivide` as the upsample step, allowing the
    caller to constrain the output coordinate set via ``reference_coords``.
    Used by :class:`SparseNVVDecoder` so that each upsample level produces
    coords aligned with the target fine grid rather than a regular octree
    expansion.

    Args:
        channels: Input channel count.
        out_channels: Output channel count (defaults to ``channels``).
        use_checkpoint: If ``True``, wraps ``_forward`` in a gradient
            checkpoint to save memory during training.
    """

    def __init__(
        self,
        channels: int,
        out_channels: Optional[int] = None,
        use_checkpoint: bool = False,
    ):
        super().__init__(
            channels=channels,
            out_channels=out_channels,
            use_checkpoint=use_checkpoint,
        )
        self.sub = SparseReferencedSubdivide()

    def _forward(self, x: sp.SparseTensor, reference_coords=None) -> sp.SparseTensor:
        """Apply activation → (referenced) subdivide → output projection."""
        h = self.act_layers(x)
        h = self.sub(h, reference_coords=reference_coords)
        h = self.out_layers(h)
        return h

    def forward(self, x: torch.Tensor, reference_coords=None):
        """Dispatch to ``_forward`` with optional gradient checkpointing."""
        if self.use_checkpoint:
            return torch.utils.checkpoint.checkpoint(
                self._forward, x, reference_coords=reference_coords, use_reentrant=False
            )
        else:
            return self._forward(x, reference_coords=reference_coords)


class SparseNVVDecoder(SparseSDFDecoder):
    """Decoder that produces per-voxel NVV vectors on a known target coordinate grid.

    Inherits the SDF decoder's bottleneck + attention blocks and replaces
    the upsample pipeline with a chain of
    :class:`SparseReferencedSubdivideBlock3d` layers, each one upsampling
    the latent by 2× and snapping to the corresponding level of the target
    fine grid. This lets the decoder write features exactly at the voxels
    that the downstream mesh-reconstruction stage needs, instead of having
    to resample from a dense output.

    The channel count is reduced step by step via ``channel_down_factors``;
    the final ``SparseLinear`` projects to ``out_channels`` and the result
    is passed through either a tanh or identity activation.

    Args:
        resolution: Fine-grid spatial resolution.
        model_channels: Inner channel count at the top of the decoder.
        latent_channels: Channel count of the latent input.
        num_blocks: Number of transformer / attention blocks.
        num_heads: Attention heads (forwarded to the parent class).
        num_head_channels: Per-head channel count.
        mlp_ratio: Attention block MLP expansion ratio.
        attn_mode: Attention mode (``"full"``, ``"swin"``, ...).
        window_size: Window size for windowed attention modes.
        pe_mode: Positional encoding mode (``"ape"`` or ``"rope"``).
        use_fp16: Cast parameters to float16 after init.
        use_checkpoint: Enable gradient checkpointing in each block.
        qk_rms_norm: Enable RMSNorm on the QK branch.
        representation_config: Forwarded to the parent class.
        out_channels: Final output channel count.
        chunk_size: Reserved (must be ``1``; chunked decoding is not yet
            implemented for NVV).
        channel_down_factors: Per-upsample divisor applied to
            ``model_channels`` to get each level's channel count.
        out_active_type: Output activation — ``"tanh"`` or ``"identity"``.
    """

    def __init__(
        self,
        resolution: int,
        model_channels: int,
        latent_channels: int,
        num_blocks: int,
        num_heads: Optional[int] = None,
        num_head_channels: Optional[int] = 64,
        mlp_ratio: float = 4,
        attn_mode: Literal[
            "full", "shift_window", "shift_sequence", "shift_order", "swin"
        ] = "swin",
        window_size: int = 8,
        pe_mode: Literal["ape", "rope"] = "ape",
        use_fp16: bool = False,
        use_checkpoint: bool = False,
        qk_rms_norm: bool = False,
        representation_config: dict = None,
        out_channels: int = 1,
        chunk_size: int = 1,
        channel_down_factors: List[int] = [4, 8, 16],
        out_active_type: str = "tanh",
    ):
        super().__init__(
            resolution=resolution,
            model_channels=model_channels,
            latent_channels=latent_channels,
            num_blocks=num_blocks,
            num_heads=num_heads,
            num_head_channels=num_head_channels,
            mlp_ratio=mlp_ratio,
            attn_mode=attn_mode,
            window_size=window_size,
            pe_mode=pe_mode,
            use_fp16=use_fp16,
            use_checkpoint=use_checkpoint,
            qk_rms_norm=qk_rms_norm,
            representation_config=representation_config,
            out_channels=out_channels,
            chunk_size=chunk_size,
        )

        self.channel_down_factors = channel_down_factors
        self.out_active_type = out_active_type
        self.num_upsamples = len(channel_down_factors)
        assert self.num_upsamples > 0, "At least one upsample block is required."

        upsamples = []
        for i in range(self.num_upsamples):
            in_ch = (
                model_channels // self.channel_down_factors[i - 1]
                if i > 0
                else model_channels
            )
            out_ch = model_channels // self.channel_down_factors[i]
            upsamples.append(
                SparseReferencedSubdivideBlock3d(
                    channels=in_ch,
                    out_channels=out_ch,
                    use_checkpoint=use_checkpoint,
                )
            )

        self.upsample = nn.ModuleList(upsamples)

        self.out_layer = sp.SparseLinear(
            model_channels // self.channel_down_factors[-1], self.out_channels
        )
        if out_active_type == "tanh":
            self.out_active = sp.SparseTanh()
        elif out_active_type == "identity":
            self.out_active = torch.nn.Identity()
        else:
            raise ValueError(f"Unsupported out_active: {out_active_type}")

        self.initialize_weights()
        if use_fp16:
            self.convert_to_fp16()
        # inference decodes the finest level in slabs of about this many voxels (see _finest_level_in_slabs)
        self.slab_voxels = SLAB_VOXELS

    def initialize_weights(self) -> None:
        """Zero-init the final output layer so training starts from the identity."""
        super().initialize_weights()
        # Zero-out output layers:
        nn.init.constant_(self.out_layer.weight, 0)
        nn.init.constant_(self.out_layer.bias, 0)

    def forward(
        self,
        x: sp.SparseTensor,
        fine_coords=None,
        factor: float = None,
        return_feat: bool = False,
    ):
        """Run the bottleneck and the referenced upsample chain.

        If ``fine_coords`` is given, pre-computes the coarser-level target
        coord sets by halving the fine coords repeatedly, then walks the
        upsample stack feeding each block the appropriate level's reference
        coords. This ensures the decoder output's coord set matches
        ``fine_coords`` exactly.

        Args:
            x: Input sparse latent.
            fine_coords: Target fine-resolution coordinates. When set, the
                decoder's output will exactly match this coord set.
            factor: Forwarded to the base decoder.
            return_feat: If ``True``, also return the penultimate feature
                tensor (before the output projection).

        Returns:
            A SparseTensor whose coords align with ``fine_coords`` (or a
            tuple ``(output, penultimate)`` when ``return_feat=True``).
        """
        h = super(SparseSDFDecoder, self).forward(x, factor)

        if fine_coords is not None:
            reference_coords = []
            reference_coords.append(fine_coords)
            current_level_coords = fine_coords
            for _ in range(len(self.upsample) - 1):
                current_level_coords = fine_coords2coarse_coords(
                    current_level_coords, 2
                )
                reference_coords.append(current_level_coords)

        if self.chunk_size <= 1:
            in_slabs = (
                fine_coords is not None
                and not return_feat
                and fine_coords.shape[0] > self.slab_voxels
                and lean_enabled()
            )
            last = len(self.upsample) - 1
            for i, block in enumerate(self.upsample):
                ref_coords = reference_coords.pop() if fine_coords is not None else None
                if in_slabs:
                    # each level's tensors have sizes of their own: hand the previous level's cached blocks back
                    # to the card, or torch's cache holds both (no expandable segments on Windows)
                    torch.cuda.empty_cache()
                if in_slabs and i == last:
                    h = block.act_layers(h)
                    return self._finest_level_in_slabs(block, h, ref_coords, x.dtype)
                h = block(h, reference_coords=ref_coords)
            h = h.type(x.dtype)

            if return_feat:
                return self.out_active(self.out_layer(h)), h

            h = self.out_layer(h)
            h = self.out_active(h)
            return h
        else:
            raise NotImplementedError("Chunked nvv decoding not implemented yet.")

    def _finest_level_in_slabs(self, block, parents, fine_coords, dtype):
        """The last upsample block's subdivision and output convolution, then ``out_layer`` and ``out_active``,
        one slab of the fine grid (a range of x) at a time: the same values as on the whole grid in a fraction of
        its memory (the finest level is the decoder's largest by far: millions of voxels with float32 features).

        Each slab is convolved together with the one-voxel rim its 3x3x3 convolution reads beyond it, and only the
        slab's own rows are kept, so every kept voxel's convolution sees the same neighbours as on the whole grid.
        The kept rows go, in the precision ``out_layer`` computes in, into one tensor in ``fine_coords``' order,
        and ``out_layer`` runs once on it, as on the whole grid (cuBLAS may pick another kernel for fewer rows).

        With torchsparse's implicit-GEMM dataflow a row's sums run in the same order whatever the other rows. Its
        gather-scatter dataflow (GPUs below sm_75) multiplies each kernel offset's rows with cuBLAS, whose kernel
        can depend on their number: there a slab may change the last bit of a few values (none at SLAB_VOXELS on
        an RTX 3060 made to use it; 11 of 6.6 million values, by 4e-6, at half of it).

        Args:
            block: The last :class:`SparseReferencedSubdivideBlock3d`.
            parents: ``block.act_layers`` applied to the level above.
            fine_coords: The fine coordinates the output follows.
            dtype: The decoder input's dtype (the whole-grid path casts to it before ``out_layer``).
        """
        coords = fine_coords.to(parents.coords.dtype, copy=True)
        parent_of = coords.clone()
        parent_of[:, 1:] //= 2
        parent_of = find_coords_indices(parent_of, parents.coords)
        assert (
            parent_of >= 0
        ).all(), "Some upsampled coords not found in reference coords."

        # under autocast, out_layer (a Linear) casts its input once more
        linear_dtype = dtype
        if torch.is_autocast_enabled("cuda") and dtype.is_floating_point and dtype != torch.float64:
            linear_dtype = torch.get_autocast_dtype("cuda")
        h = torch.empty(
            (coords.shape[0], block.out_channels), dtype=linear_dtype, device=coords.device
        )
        xs = coords[:, 1]
        for x0, x1 in self._slabs(xs):
            own = ((xs >= x0) & (xs < x1)).nonzero().squeeze(1)
            rim = ((xs == x0 - 1) | (xs == x1)).nonzero().squeeze(1)
            rows = torch.cat([own, rim])
            slab = SparseTensor(parents.feats[parent_of[rows]], coords[rows])
            del rows, rim
            slab = block.out_layers(slab)
            h[own] = slab.feats[: own.shape[0]].type(dtype).to(linear_dtype)
            del slab, own
        del parents, parent_of
        h = self.out_layer(SparseTensor(h, coords))
        return self.out_active(h)

    def _slabs(self, xs):
        """``[x0, x1)`` ranges covering every x in ``xs``, each holding about ``slab_voxels`` voxels (one x
        plane at least)."""
        slabs, start, total = [], None, 0
        for x, count in enumerate(torch.bincount(xs.long()).tolist()):
            if start is None:
                if count == 0:
                    continue
                start = x
            total += count
            if total >= self.slab_voxels:
                slabs.append((start, x + 1))
                start, total = None, 0
        if start is not None:
            slabs.append((start, x + 1))
        return slabs


class SparseNVVEncoder(SparseSDFEncoder):
    """Encoder that maps sparse per-voxel NVV features to a coarse latent.

    Mirrors :class:`SparseNVVDecoder`: starts at a narrow channel count,
    grows through a chain of ``SparseDownBlock3d`` layers, and ends in a
    ``SparseLinear`` that outputs ``2 * latent_channels`` (mean and
    log-variance of the posterior).

    Args are analogous to :class:`SparseNVVDecoder`, with
    ``channel_down_factors`` applied in reverse order to grow from narrow
    to wide.
    """

    def __init__(
        self,
        resolution: int,
        in_channels: int,
        model_channels: int,
        latent_channels: int,
        num_blocks: int,
        num_heads: Optional[int] = None,
        num_head_channels: Optional[int] = 64,
        mlp_ratio: float = 4,
        attn_mode: Literal[
            "full", "shift_window", "shift_sequence", "shift_order", "swin"
        ] = "swin",
        window_size: int = 8,
        pe_mode: Literal["ape", "rope"] = "ape",
        use_fp16: bool = False,
        use_checkpoint: bool = False,
        qk_rms_norm: bool = False,
        channel_down_factors: List[int] = [4, 8, 16],
    ):
        super().__init__(
            resolution=resolution,
            latent_channels=latent_channels,
            in_channels=model_channels,
            model_channels=model_channels,
            num_blocks=num_blocks,
            num_heads=num_heads,
            num_head_channels=num_head_channels,
            mlp_ratio=mlp_ratio,
            attn_mode=attn_mode,
            window_size=window_size,
            pe_mode=pe_mode,
            use_fp16=use_fp16,
            use_checkpoint=use_checkpoint,
            qk_rms_norm=qk_rms_norm,
        )
        self.channel_down_factors = channel_down_factors
        self.num_downsamples = len(channel_down_factors)
        assert self.num_downsamples > 0, "At least one downsample block is required."

        self.input_layer1 = sp.SparseLinear(
            in_channels, model_channels // self.channel_down_factors[-1]
        )

        downsamples = []
        for i in range(self.num_downsamples):
            in_ch = model_channels // self.channel_down_factors[-i - 1]
            out_ch = (
                model_channels // self.channel_down_factors[-i - 2]
                if i < self.num_downsamples - 1
                else model_channels
            )
            downsamples.append(
                SparseDownBlock3d(
                    channels=in_ch,
                    out_channels=out_ch,
                    use_checkpoint=use_checkpoint,
                )
            )

        self.downsample = nn.ModuleList(downsamples)

        self.resolution = resolution
        self.out_layer = sp.SparseLinear(model_channels, 2 * latent_channels)

        self.initialize_weights()
        if use_fp16:
            self.convert_to_fp16()

    def forward(self, x: sp.SparseTensor, factor: float = None):
        """SparseSDFEncoder.forward, with each lean down block (see lean_sparse.py) run in its two halves, so that
        the finer level (the input's millions of voxels at the first block) is let go before the coarser level's
        convolutions run. On a large input torch's cache is handed back to the card before the first level and
        after each pooling: each level's tensors have sizes of their own, and without expandable segments (Windows)
        the cache would otherwise keep the finer level's blocks beside the coarser level's."""
        release = lean_enabled() and x.coords.shape[0] > SLAB_VOXELS
        if release:
            torch.cuda.empty_cache()
        x = self.input_layer1(x)
        for block in self.downsample:
            if isinstance(block, LeanSparseDownBlock3d) and block.lean_applies(x):
                h, x = block.pool_level(x)
                if release:
                    torch.cuda.empty_cache()
                x = block.out_level(h, x)
                del h
            else:
                x = block(x)
        h = super(SparseSDFEncoder, self).forward(x, factor)
        h = h.type(x.dtype)
        h = h.replace(F.layer_norm(h.feats, h.feats.shape[-1:]))
        h = self.out_layer(h)
        return h


class Direct3ds2SparseVAE(SparseSDFVAE):
    """Sparse VAE used for both the SDF and NVV stages of the TriFlow pipeline.

    Wraps the ``direct3d_s2`` ``SparseSDFVAE`` with two toggles:

    * ``use_nvv_encoder``: replaces the default SDF encoder with
      :class:`SparseNVVEncoder`.
    * ``use_nvv_decoder``: replaces the default SDF decoder with
      :class:`SparseNVVDecoder`, which takes ``fine_coords`` at forward
      time to constrain the output coordinate set.

    Both toggles are independent: the SDF VAE stage uses neither (pure
    inherited pipeline), while the NVV VAE stage uses both.

    Args:
        in_channels: Number of input feature channels per voxel.
        embed_dim: Latent channel count.
        resolution: Fine-grid spatial resolution.
        model_channels_encoder: Encoder inner channel count.
        num_blocks_encoder: Encoder transformer block count.
        num_heads_encoder: Encoder attention head count.
        num_head_channels_encoder: Per-head channel count in the encoder.
        model_channels_decoder: Decoder inner channel count.
        num_blocks_decoder: Decoder transformer block count.
        num_heads_decoder: Decoder attention head count.
        num_head_channels_decoder: Per-head channel count in the decoder.
        out_channels: Decoder output channel count.
        use_fp16: Cast parameters to float16 after init.
        use_checkpoint: Enable gradient checkpointing in each block.
        chunk_size: Reserved (see :class:`SparseNVVDecoder`).
        latents_scale: Multiplicative normalization of the latent.
        latents_shift: Additive normalization of the latent.
        out_active: Output activation — ``"tanh"`` or ``"identity"``.
        use_nvv_decoder: If ``True``, swap in :class:`SparseNVVDecoder`.
        decoder_channel_down_factors: Per-level divisors for the NVV
            decoder (ignored when ``use_nvv_decoder=False``).
        use_nvv_encoder: If ``True``, swap in :class:`SparseNVVEncoder`.
        encoder_channel_down_factors: Per-level divisors for the NVV
            encoder (ignored when ``use_nvv_encoder=False``).
        attn_mode: Attention mode forwarded to both encoder and decoder.
    """

    def __init__(
        self,
        *,
        in_channels: int = 1,
        embed_dim: int = 0,
        resolution: int = 64,
        model_channels_encoder: int = 512,
        num_blocks_encoder: int = 4,
        num_heads_encoder: int = 8,
        num_head_channels_encoder: int = 64,
        model_channels_decoder: int = 512,
        num_blocks_decoder: int = 4,
        num_heads_decoder: int = 8,
        num_head_channels_decoder: int = 64,
        out_channels: int = 1,
        use_fp16: bool = False,
        use_checkpoint: bool = False,
        chunk_size: int = 1,
        latents_scale: float = 1.0,
        latents_shift: float = 0.0,
        out_active: str = "tanh",
        use_nvv_decoder: bool = False,
        decoder_channel_down_factors: List[int] = [4, 8, 16],
        use_nvv_encoder: bool = False,
        encoder_channel_down_factors: List[int] = [4, 8, 16],
        attn_mode: Literal[
            "full", "shift_window", "shift_sequence", "shift_order", "swin"
        ] = "swin",
    ):
        super().__init__(
            embed_dim=embed_dim,
            resolution=resolution,
            model_channels_encoder=model_channels_encoder,
            num_blocks_encoder=num_blocks_encoder,
            num_heads_encoder=num_heads_encoder,
            num_head_channels_encoder=num_head_channels_encoder,
            model_channels_decoder=model_channels_decoder,
            num_blocks_decoder=num_blocks_decoder,
            num_heads_decoder=num_heads_decoder,
            num_head_channels_decoder=num_head_channels_decoder,
            out_channels=out_channels,
            use_fp16=use_fp16,
            use_checkpoint=use_checkpoint,
            chunk_size=chunk_size,
            latents_scale=latents_scale,
            latents_shift=latents_shift,
        )
        self.use_fp16 = use_fp16
        self.out_active = out_active
        self.use_nvv_decoder = use_nvv_decoder
        self.channel_down_factors = decoder_channel_down_factors
        self.in_channels = in_channels
        self.use_nvv_encoder = use_nvv_encoder
        self.encoder_channel_down_factors = encoder_channel_down_factors
        self.attn_mode = attn_mode

        if self.use_nvv_encoder:
            self.encoder = SparseNVVEncoder(
                resolution=resolution,
                in_channels=in_channels,
                model_channels=model_channels_encoder,
                latent_channels=embed_dim,
                num_blocks=num_blocks_encoder,
                num_heads=num_heads_encoder,
                num_head_channels=num_head_channels_encoder,
                use_fp16=use_fp16,
                use_checkpoint=use_checkpoint,
                channel_down_factors=encoder_channel_down_factors,
                attn_mode=attn_mode,
            )
        else:
            # handle in channels
            if in_channels != 1:
                self.encoder.input_layer1 = sp.SparseLinear(
                    in_channels, model_channels_encoder // 16
                )

        if self.use_nvv_decoder:
            self.decoder = SparseNVVDecoder(
                resolution=resolution,
                model_channels=model_channels_decoder,
                latent_channels=embed_dim,
                num_blocks=num_blocks_decoder,
                num_heads=num_heads_decoder,
                num_head_channels=num_head_channels_decoder,
                out_channels=out_channels,
                use_fp16=use_fp16,
                use_checkpoint=use_checkpoint,
                chunk_size=chunk_size,
                channel_down_factors=decoder_channel_down_factors,
                out_active_type=out_active,
                attn_mode=attn_mode,
            )
        else:
            # handle out activation
            if out_active == "tanh":
                pass
            elif out_active == "identity":
                self.decoder.out_active = torch.nn.Identity()
            else:
                raise ValueError(f"Unsupported out_active: {out_active}")

        self.encoder.initialize_weights()

        use_lean_layers(self.encoder.downsample)
        use_lean_layers(self.decoder.upsample)

    def forward(self, batch, sample_posterior: bool = True):
        """Encode, sample from the posterior, and decode.

        Args:
            batch: Dict with keys ``feats`` (``(N, in_channels)``) and
                ``coords`` (``(N, 1 + D)`` int with batch index in column 0).
            sample_posterior: If ``True``, the latent is sampled from the
                posterior (training behavior) and ``posterior`` is also
                returned; if ``False``, the latent's mode is used.

        Returns:
            ``reconst_x`` or ``(reconst_x, posterior)``.
        """
        if self.use_fp16:
            batch["feats"] = batch["feats"].half()

        fine_coords = batch["coords"].clone().int()

        z, posterior = self.encode(batch, sample_posterior=sample_posterior)

        if self.use_nvv_decoder:
            reconst_x = self.decoder(z, fine_coords=fine_coords)
        else:
            reconst_x = self.decoder(z)

        if sample_posterior:
            ret = reconst_x, posterior
        else:
            ret = reconst_x
        return ret

    def encode(self, batch, sample_posterior: bool = True):
        """Encode a batch and return ``(latent_sparse_tensor, posterior)``.

        If ``sample_posterior`` is ``True``, the returned sparse tensor
        wraps a sampled latent; otherwise it wraps the posterior mode.
        """
        feats, coords = batch["feats"].clone(), batch["coords"].clone()
        if feats.ndim == 1:
            feats = feats.unsqueeze(-1)
        coords = coords.int()

        x = sp.SparseTensor(feats, coords)
        h = self.encoder(x, batch.get("factor", None))
        posterior = DiagonalGaussianDistribution(h.feats, feat_dim=1)
        if sample_posterior:
            z = posterior.sample()
        else:
            z = posterior.mode()
        z = h.replace(z)

        return z, posterior
