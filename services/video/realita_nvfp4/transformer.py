"""SenseNova-Realita streaming transformer — curve-form adaLN, fused qkv,
sdpa attention. Implements the upstream CausalTransformer calling convention
so vendored streaming/kv_cache/packing/scheduler logic plugs in unchanged.

Weight source: ComfyUI checkpoint via comfy_loader (semantics verified M1).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dit import (
    MODALITY_NUM, DiTBlock, AdalnProj, CurveTimeEmbed, H3Attention, H3MLP,
)

try:
    from sageattention import sageattn as _sageattn
except Exception:
    _sageattn = None

import os as _os
_ATTN_MODE = _os.environ.get('REALITA_ATTN', 'sage')
USE_SAGE = _ATTN_MODE != 'sdpa' and _sageattn is not None
USE_SAGE_INT8 = _ATTN_MODE == 'sage_int8'
FAST_KERNELS = _os.environ.get('REALITA_FAST_KERNELS', '1') != '0'
FUSE_NEXT = _os.getenv("REALITA_FUSE_NEXT") == "1"
WRITE_ONLY_KV = _os.getenv("REALITA_WRITE_ONLY_KV") == "1"
FUSE_RESIDUAL = _os.getenv("REALITA_FUSE_RESIDUAL") == "1"
FUSE_ADALN_FP4 = _os.environ.get('REALITA_FUSE_ADALN_FP4', '0') == '1'
ROPED_KV = _os.environ.get('REALITA_ROPED_KV', '1') != '0'
FUSE_ROLLING_ROPE = _os.getenv('REALITA_FUSE_ROLLING_ROPE') == '1'


def _can_store_roped(cache) -> bool:
    """True when every cached entry's RoPE positions stay constant for the
    whole generation (single segment, <= max_rope_offset+1 chunks), so K can
    be stored rotated once instead of rotating the full prefix every forward.
    Matches locavatar's can_persist_roped condition."""
    plan = getattr(cache, 'plan', None)
    if plan is None:
        return False
    try:
        return (int(plan.segment_starts.numel()) == 1
                and plan.num_chunks <= plan.policy.media_rope_max_chunk_offset + 1)
    except Exception:
        return False

from .fast_kernels import (
    apply_rotary_emb_inplace, fused_adaln_rmsnorm, fused_adaln_residual_inplace,
    fused_rmsnorm_rope_inplace,
)

ROPE_FREQ_DIM = 16
ROPE_THETA = 10000.0
HIDDEN = 5376
HEADS = 56
HEAD_DIM = 128
FFN = 14336
NUM_LAYERS = 50
NUM_REFINER = 2


def apply_rotary_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: [B, S, H, D]; cos/sin: [S, rotary_dim]. Rotates leading channels."""
    rotary_dim = cos.shape[-1]
    rot, passthrough = x[..., :rotary_dim], x[..., rotary_dim:]
    cos = cos.to(x.dtype)[None, :, None, :]
    sin = sin.to(x.dtype)[None, :, None, :]
    x1, x2 = rot.chunk(2, dim=-1)
    rotated = torch.cat((-x2, x1), dim=-1)
    return torch.cat((rot * cos + rotated * sin, passthrough), dim=-1).contiguous()


class H3RotaryPosEmbed(nn.Module):
    """3-axis (t,h,w) rotary. inv_freq [16] shared; cos/sin [S, 96]."""

    def __init__(self, freq_dim=ROPE_FREQ_DIM, theta=ROPE_THETA):
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, 2 * freq_dim, 2, dtype=torch.float32) / (2 * freq_dim)))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        position_ids = position_ids.to(torch.float32)
        freqs = position_ids.unsqueeze(-1) * self.inv_freq.view(1, 1, -1).to(position_ids.device)
        ft, fh, fw = freqs.unbind(dim=1)
        freqs = torch.cat((ft, fh, fw), dim=-1)
        freqs = torch.cat((freqs, freqs), dim=-1)
        return freqs.cos(), freqs.sin()


class StreamingAttention(nn.Module):
    """Fused-qkv attention with upstream streaming-cache semantics (sdpa).

    Cache stores UNROTATED keys; key rope is applied after retrieval over the
    full key tensor; query rope uses the trailing rows of rotary_emb.
    """

    def __init__(self, hidden=HIDDEN, heads=HEADS, head_dim=HEAD_DIM, eps=1e-5):
        super().__init__()
        self.heads = heads
        self.head_dim = head_dim
        inner = heads * head_dim
        self.qkv_proj = nn.Linear(hidden, inner * 3, bias=False)
        self.q_norm = nn.RMSNorm(head_dim, eps=eps)
        self.k_norm = nn.RMSNorm(head_dim, eps=eps)
        self.out_proj = nn.Linear(inner, hidden, bias=False)

    def forward(self, x, rotary_emb=None, layout=None, block_index=None, *, projected=False):
        # x: [1, S, hidden] packed (batch enforced 1 in streaming)
        s = x.shape[1]
        dtype = x.dtype
        store_roped = False
        qkv = x if projected else self.qkv_proj(x)
        q, k, v = qkv.split(self.heads * self.head_dim, dim=-1)
        if FAST_KERNELS:
            qw = self.q_norm.weight if self.q_norm.weight.dtype == dtype else self.q_norm.weight.to(dtype)
            kw = self.k_norm.weight if self.k_norm.weight.dtype == dtype else self.k_norm.weight.to(dtype)
            q = q.view(1, s, self.heads, self.head_dim)
            k = k.view(1, s, self.heads, self.head_dim)
        else:
            q = self.q_norm(q.view(1, s, self.heads, self.head_dim).float()).to(dtype)
            k = self.k_norm(k.view(1, s, self.heads, self.head_dim).float()).to(dtype)
        v = v.view(1, s, self.heads, self.head_dim)

        if layout is not None and rotary_emb is not None:
            valid = layout.valid_query_length or s
            padding = s - valid
            if padding:
                q, k, v = q[:, :valid], k[:, :valid], v[:, :valid]
            query_rope = tuple(c[-q.shape[1]:] for c in rotary_emb)
            store_roped = (FAST_KERNELS and ROPED_KV
                           and _can_store_roped(layout.cache))
            if FAST_KERNELS:
                # fused RMSNorm + optional RoPE (in place, strided views OK)
                if not (WRITE_ONLY_KV and layout.skip_post_kv):
                    fused_rmsnorm_rope_inplace(
                        q, qw, query_rope[0], query_rope[1], self.q_norm.eps, rotate=True)
                fused_rmsnorm_rope_inplace(
                    k, kw, query_rope[0], query_rope[1], self.k_norm.eps,
                    rotate=bool(store_roped))
            else:
                q = apply_rotary_emb(q, *query_rope)
            fused = (FUSE_ROLLING_ROPE and FAST_KERNELS and not store_roped
                     and getattr(layout.cache, 'sage_layout', None) == 'int8'
                     and bool(layout.cache._prefix_keys))
            if WRITE_ONLY_KV and layout.skip_post_kv and getattr(layout.cache, "sage_layout", None) == "int8":
                layout.cache.get_and_update_kv_cache(k, v, block_idx=block_index, write_only=True)
                return None
            if fused:
                k, v, _, _ = layout.cache.get_and_update_kv_cache(
                    k, v, block_idx=block_index, rope=rotary_emb)
            else:
                k, v, _, _ = layout.cache.get_and_update_kv_cache(k, v, block_idx=block_index)
            if layout.skip_post_kv:
                return None
            if not store_roped and not fused:
                # When prefix is nonempty, k is a view into the scratch workspace so
                # in-place RoPE never mutates stored unrotated cache entries.
                if FAST_KERNELS and getattr(layout.cache, '_prefix_keys', ()):
                    apply_rotary_emb_inplace(k, *rotary_emb)
                else:
                    k = apply_rotary_emb(k, *rotary_emb)
        elif rotary_emb is not None:
            if FAST_KERNELS:
                fused_rmsnorm_rope_inplace(
                    q, qw, rotary_emb[0], rotary_emb[1], self.q_norm.eps, rotate=True)
                fused_rmsnorm_rope_inplace(
                    k, kw, rotary_emb[0], rotary_emb[1], self.k_norm.eps, rotate=True)
            else:
                q = apply_rotary_emb(q, *rotary_emb)
                k = apply_rotary_emb(k, *rotary_emb)
            padding = 0
        else:
            if FAST_KERNELS:
                # no RoPE supplied: norm only
                dummy = torch.zeros(1, 1, 1, 96, dtype=dtype, device=q.device)
                fused_rmsnorm_rope_inplace(
                    q, qw, dummy[0, 0, 0], dummy[0, 0, 0], self.q_norm.eps, rotate=False)
                fused_rmsnorm_rope_inplace(
                    k, kw, dummy[0, 0, 0], dummy[0, 0, 0], self.k_norm.eps, rotate=False)
            padding = 0

        # attention — no causal mask: the sink+window packing
        # provides causality at chunk granularity; within-chunk is bidirectional.
        if USE_SAGE_INT8 and layout is not None and store_roped:
            # direct prequantized int8 attention over the assembled bf16 workspace
            # (same noise regime as production sage — quantization is transient
            # per-forward, nothing coarse is baked into persistent storage)
            from .sage_direct import attention_direct, quantize_blocks_into
            import triton as _tri
            dev = q.device
            h, d = q.shape[2], q.shape[3]
            sq = q.shape[1]
            skv = k.shape[1]
            sm = (1.0 / d ** 0.5) * 1.44269504
            qi = torch.empty(q.shape, dtype=torch.int8, device=dev)
            qs = torch.empty((1, h, _tri.cdiv(sq, 128)), dtype=torch.float32, device=dev)
            quantize_blocks_into(q, qi, qs, sm, seq_len=sq, blk=128)
            ki = torch.empty(k.shape, dtype=torch.int8, device=dev)
            ks = torch.empty((1, h, _tri.cdiv(skv, 64)), dtype=torch.float32, device=dev)
            quantize_blocks_into(k, ki, ks, 1.0, seq_len=skv, blk=64)
            out = attention_direct(qi, qs, ki, ks, v, sq, skv, output_dtype=q.dtype)
            if padding:
                out = F.pad(out, (0, 0, 0, 0, 0, padding))
            return self.out_proj(out.reshape(1, out.shape[1], -1))
        if (layout is not None and getattr(layout.cache, 'sage_layout', 'off') != 'off'
                and layout.cache._prefix_keys):
            if layout.cache.prefix_phase:
                out = layout.cache.bank.attention(block_index, q, k, v, layout.cache.prefix_cut)
            else:
                from .sage_layout import attention
                cache = layout.cache
                center = None
                if (cache.k_sums is not None and not cache._persist
                        and cache._entry_key[0] == "noisy" and 3979 <= k.size(1) <= 8192):
                    from .k_mean import mean
                    center = mean(k, k.size(1) - q.size(1), cache.k_sums[block_index],
                                  cache.reuse_keys)
                out = attention(q, k, v, center)
        elif USE_SAGE:
            out = _sageattn(q, k, v, tensor_layout="NHD")  # [1, S, H, D], zero transpose!
        else:
            qh, kh, vh = (t.transpose(1, 2) for t in (q, k, v))
            out = F.scaled_dot_product_attention(qh, kh, vh).transpose(1, 2)
        if padding:
            out = F.pad(out, (0, 0, 0, 0, 0, padding))
        return self.out_proj(out.reshape(1, out.shape[1], -1))


class StreamingDiTBlock(nn.Module):
    def __init__(self, hidden=HIDDEN, ffn=FFN, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.norm1_weight = nn.Parameter(torch.ones(hidden))
        self.norm2_weight = nn.Parameter(torch.ones(hidden))
        self.attn = StreamingAttention(hidden, HEADS, HEAD_DIM, eps)
        self.mlp = H3MLP(hidden, ffn)

    def forward(self, x, adaln_out, adaln_indices, rotary_emb, layout, block_index):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = adaln_out
        if FAST_KERNELS:
            from .svdquant_linear import SvdquantNvfp4Linear
            fuse = (FUSE_ADALN_FP4 and x.dtype == torch.bfloat16 and x.shape[-1] % 64 == 0
                    and isinstance(self.attn.qkv_proj, SvdquantNvfp4Linear)
                    and isinstance(self.mlp.fc1, SvdquantNvfp4Linear)
                    and isinstance(self.mlp.fc2, SvdquantNvfp4Linear))
            h = fused_adaln_rmsnorm(x, self.norm1_weight, shift_msa, scale_msa, adaln_indices,
                                    self.eps, self.attn.qkv_proj if fuse else None,
                                    residual=layout.pending)
            layout.pending = None
            y = self.attn(h, rotary_emb, layout, block_index, projected=fuse)
            if layout.skip_post_kv:
                return x
            residual = None
            if FUSE_RESIDUAL and fuse and x.is_contiguous() and y.is_contiguous():
                residual = (y, gate_msa)
            else:
                fused_adaln_residual_inplace(x, y, gate_msa, adaln_indices)
            del h, y
            h = fused_adaln_rmsnorm(x, self.norm2_weight, shift_mlp, scale_mlp, adaln_indices,
                                    self.eps, self.mlp.fc1 if fuse else None, residual=residual, defer_up=fuse)
            del residual
            delta = self.mlp(h, projected=fuse)
            # The next block reads the same token order and modality indices.
            # Consume its predecessor's residual before reducing the RMS.
            if FUSE_NEXT and fuse and layout.has_next and x.is_contiguous() and delta.is_contiguous():
                layout.pending = (delta, gate_mlp)
            else:
                fused_adaln_residual_inplace(x, delta, gate_mlp, adaln_indices)
            return x
        dtype = x.dtype
        h = F.rms_norm(x, (x.shape[-1],), weight=self.norm1_weight.to(dtype), eps=self.eps)
        h = h * (1.0 + scale_msa.index_select(0, adaln_indices).to(dtype)) \
            + shift_msa.index_select(0, adaln_indices).to(dtype)
        x = x + gate_msa.index_select(0, adaln_indices).to(dtype) \
            * self.attn(h, rotary_emb, layout, block_index)
        h = F.rms_norm(x, (x.shape[-1],), weight=self.norm2_weight.to(dtype), eps=self.eps)
        h = h * (1.0 + scale_mlp.index_select(0, adaln_indices).to(dtype)) \
            + shift_mlp.index_select(0, adaln_indices).to(dtype)
        x = x + gate_mlp.index_select(0, adaln_indices).to(dtype) * self.mlp(h)
        return x


class RefinerBlock(nn.Module):
    """Plain pre-norm block: no adaLN, no rope."""

    def __init__(self, hidden=HIDDEN, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.norm1_weight = nn.Parameter(torch.ones(hidden))
        self.norm2_weight = nn.Parameter(torch.ones(hidden))
        self.attn = H3Attention(hidden, HEADS, HEAD_DIM, eps)
        self.mlp = H3MLP(hidden, FFN)

    def forward(self, x):
        dtype = x.dtype
        h = F.rms_norm(x, (x.shape[-1],), weight=self.norm1_weight.to(dtype), eps=self.eps)
        x = x + self.attn(h)
        h = F.rms_norm(x, (x.shape[-1],), weight=self.norm2_weight.to(dtype), eps=self.eps)
        return x + self.mlp(h)


class AdaLayerNormOut(nn.Module):
    """Final norm: per-timestep shift/scale (not per-modality)."""

    def __init__(self, hidden=HIDDEN, t_dim=8, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.norm_weight = nn.Parameter(torch.ones(hidden))
        self.linear = nn.Linear(t_dim, 2 * hidden, bias=True)

    def forward(self, x, temb, timestep_indices):
        dtype = x.dtype
        shift, scale = self.linear(temb.to(self.linear.weight.dtype)).chunk(2, dim=-1)
        h = F.rms_norm(x, (x.shape[-1],), weight=self.norm_weight.to(dtype), eps=self.eps)
        return h * (1.0 + scale.index_select(0, timestep_indices).to(dtype)) \
            + shift.index_select(0, timestep_indices).to(dtype)


class StreamingAttentionLayout:
    skip_post_kv = False
    pending = None
    has_next = False

    def __init__(self, cache, chunk_index=None, valid_query_length=None):
        self.cache = cache
        self.chunk_index = chunk_index
        self.valid_query_length = valid_query_length


class RealitaTransformer(nn.Module):
    """Full streaming DiT, curve-form adaLN. See docs/02-m2-design.md."""

    def __init__(self, num_layers=NUM_LAYERS):
        super().__init__()
        self.num_layers = num_layers
        self.proj_in = nn.Linear(96, HIDDEN, bias=True)          # video_patch_proj
        self.audio_proj_in = nn.Linear(32, HIDDEN, bias=True)    # audio_patch_proj
        self.context_embedder = nn.Linear(5120, HIDDEN, bias=True)  # condition_proj
        self.rope = H3RotaryPosEmbed()
        self.refiner_blocks = nn.ModuleList(RefinerBlock() for _ in range(NUM_REFINER))
        self.refiner_final_norm_weight = nn.Parameter(torch.ones(HIDDEN))
        self.blocks = nn.ModuleList(StreamingDiTBlock() for _ in range(num_layers))
        self.adaln_projs = nn.ModuleList(AdalnProj(8, HIDDEN, apply_silu=False) for _ in range(num_layers))
        self.norm_out = AdaLayerNormOut(HIDDEN, t_dim=8)
        self.proj_out = nn.Linear(HIDDEN, 96, bias=True)
        self.audio_proj_out = nn.Linear(HIDDEN, 32, bias=True)
        self.curve_table = None  # set by loader: CurveTimeEmbed

    def token_refiner(self, x):
        for block in self.refiner_blocks:
            x = block(x)
        return F.rms_norm(x, (x.shape[-1],), weight=self.refiner_final_norm_weight.to(x.dtype), eps=1e-5)

    def forward(
        self,
        hidden_states, audio_hidden_states, encoder_hidden_states,
        timestep, timestep_indices, token_tags, position_ids,
        video_indices, audio_indices, text_indices,
        *, kv_cache, streaming_mode, chunk_index=None,
        condition_video_states=None, condition_audio_states=None,
        return_dict=True, **kwargs,
    ):
        sequence_length = position_ids.shape[0]

        if streaming_mode == "condition":
            text_embeds = video_embeds = audio_embeds = None
            if text_indices.numel():
                text_embeds = self.context_embedder(
                    encoder_hidden_states.to(self.context_embedder.weight.dtype))
                text_embeds = self.token_refiner(text_embeds)
            if video_indices.numel():
                video_embeds = self.proj_in(condition_video_states.to(self.proj_in.weight.dtype))
            if audio_indices.numel():
                audio_embeds = self.audio_proj_in(condition_audio_states.to(self.audio_proj_in.weight.dtype))
            template = next(v for v in (text_embeds, video_embeds, audio_embeds) if v is not None)
            packed = template.new_zeros((template.shape[0], sequence_length, template.shape[-1]))
            if text_embeds is not None:
                packed = packed.index_copy(1, text_indices, text_embeds)
            if video_embeds is not None:
                packed = packed.index_copy(1, video_indices, video_embeds.to(packed.dtype))
            if audio_embeds is not None:
                packed = packed.index_copy(1, audio_indices, audio_embeds.to(packed.dtype))
            prefix = kwargs.get('condition_prefix')
            if prefix is None:
                prefix = kv_cache.condition_prefix_position_ids().to(position_ids.device)
            key_position_ids = torch.cat((prefix, position_ids), dim=0)
            kv_cache.begin_condition()
        else:
            video_embeds = self.proj_in(hidden_states.to(self.proj_in.weight.dtype))
            audio_embeds = self.audio_proj_in(audio_hidden_states.to(self.audio_proj_in.weight.dtype))
            packed = video_embeds.new_zeros((video_embeds.shape[0], sequence_length, video_embeds.shape[-1]))
            packed = packed.index_copy(1, video_indices, video_embeds)
            packed = packed.index_copy(1, audio_indices, audio_embeds.to(video_embeds.dtype))
            prefix = kv_cache.prefix_position_ids(chunk_index).to(position_ids.device)
            key_position_ids = torch.cat((prefix, position_ids), dim=0)
            kv_cache.begin_chunk(chunk_index)

        rotary_emb = self.rope(key_position_ids)
        temb = self.curve_table(timestep)  # [num_unique_timesteps, 8]
        adaln_indices = timestep_indices * MODALITY_NUM + token_tags

        layout = StreamingAttentionLayout(
            cache=kv_cache, chunk_index=chunk_index, valid_query_length=sequence_length)
        cache_only = kwargs.get('cache_only', False)
        for i, block in enumerate(self.blocks):
            # locavatar skip_post_kv: the last cache write is the only observable
            # output of the final block during prefill and clean passes.
            layout.has_next = i + 1 < len(self.blocks)
            layout.skip_post_kv = FAST_KERNELS and cache_only and i == len(self.blocks) - 1
            adaln_out = self.adaln_projs[i](temb)
            packed = block(packed, adaln_out, adaln_indices, rotary_emb, layout, i)
        if streaming_mode == "condition" or cache_only:
            return None

        packed = self.norm_out(packed, temb, timestep_indices).to(self.proj_out.weight.dtype)
        video_output = self.proj_out(packed)
        audio_output = self.audio_proj_out(packed)
        video_output = video_output[:, :sequence_length].index_select(1, video_indices)
        audio_output = audio_output[:, :sequence_length].index_select(1, audio_indices)

        class Out:
            sample = video_output
            audio_sample = audio_output
        return Out() if return_dict else (video_output, audio_output)
