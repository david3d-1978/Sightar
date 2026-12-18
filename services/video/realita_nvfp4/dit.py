"""MiniMax-H3 / SenseNova-Realita DiT modules — pure PyTorch reference.

Math transcribed from diffusers transformer_minimax_h3 and ComfyUI
comfy/ldm/minimax/model.py (they agree; verified numerically 2026-12-14).

Key semantics:
- qkv fused rows [q; k; v] equal thirds; swiglu fc1 halves [gate; up] -> silu(gate)*up
- adaLN modulation x6 order: shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp
- modulation rows = timestep_index * 3 + modality_tag (video 0, text 1, audio 2)
- curve-form: temb = lerp over adaln_t_table rows (t in [0,1]), NO silu before linear
- official full-form: temb = time_embedder 2688-dim, silu before linear
"""
from __future__ import annotations

import math
import os as _os

import torch
import torch.nn as nn
import torch.nn.functional as F

FAST_KERNELS = _os.environ.get('REALITA_FAST_KERNELS', '1') != '0'

MODALITY_NUM = 3
TAG_VIDEO, TAG_TEXT, TAG_AUDIO = 0, 1, 2


def sinusoidal_time_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """t: [M] in [0,1] -> [M, dim] cos-first embedding (freq_dim=256)."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
    args = t.to(torch.float32)[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class TimeEmbedderMLP(nn.Module):
    """Official full-form: sinusoidal(256) -> linear_1(5376) -> silu -> linear_2(2688)."""

    def __init__(self, freq_dim=256, hidden=5376, out=2688):
        super().__init__()
        self.freq_dim = freq_dim
        self.linear_1 = nn.Linear(freq_dim, hidden)
        self.linear_2 = nn.Linear(hidden, out)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        emb = sinusoidal_time_embedding(t, self.freq_dim).to(self.linear_1.weight.dtype)
        return self.linear_2(F.silu(self.linear_1(emb)))


class CurveTimeEmbed:
    """Curve-form: adaln_t_table [1025, 8] rows indexed by t in [0,1] with lerp.

    Not a module (no trainable params beyond the table buffer).
    """

    def __init__(self, table: torch.Tensor):
        self.table = table  # [grid, 8] fp32

    def __call__(self, t: torch.Tensor) -> torch.Tensor:
        table = self.table.to(t.device)
        pos = t.clamp(0.0, 1.0).to(torch.float32) * (table.shape[0] - 1)
        i0 = pos.floor().long().clamp(max=table.shape[0] - 2)
        frac = (pos - i0).unsqueeze(1)
        return torch.lerp(table[i0], table[i0 + 1], frac)


class AdalnProj(nn.Module):
    """linear -> [M*3, 6*hidden] chunk 6. apply_silu False for curve-form."""

    def __init__(self, t_dim: int, hidden: int, apply_silu: bool):
        super().__init__()
        self.apply_silu = apply_silu
        self.hidden = hidden
        self.linear = nn.Linear(t_dim, 6 * hidden * MODALITY_NUM, bias=True)

    def forward(self, temb: torch.Tensor) -> tuple[torch.Tensor, ...]:
        x = F.silu(temb) if self.apply_silu else temb
        x = self.linear(x.to(self.linear.weight.dtype))
        x = x.view(-1, 6 * self.hidden)
        return x.chunk(6, dim=-1)


class H3Attention(nn.Module):
    def __init__(self, hidden=5376, heads=56, head_dim=128, eps=1e-5):
        super().__init__()
        self.heads = heads
        self.head_dim = head_dim
        inner = heads * head_dim
        self.qkv_proj = nn.Linear(hidden, inner * 3, bias=False)
        self.q_norm = nn.RMSNorm(head_dim, eps=eps)
        self.k_norm = nn.RMSNorm(head_dim, eps=eps)
        self.out_proj = nn.Linear(inner, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, S, hidden]
        b, s = x.shape[0], x.shape[1]
        q, k, v = self.qkv_proj(x).split(self.heads * self.head_dim, dim=-1)
        q = self.q_norm(q.view(b, s, self.heads, self.head_dim).float()).to(x.dtype)
        k = self.k_norm(k.view(b, s, self.heads, self.head_dim).float()).to(x.dtype)
        v = v.view(b, s, self.heads, self.head_dim)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))  # [B, H, S, D]
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(b, s, -1)
        return self.out_proj(out)


class H3MLP(nn.Module):
    def __init__(self, hidden=5376, ffn=14336):
        super().__init__()
        self.fc1 = nn.Linear(hidden, ffn * 2, bias=False)
        self.fc2 = nn.Linear(ffn, hidden, bias=False)

    def forward(self, x: torch.Tensor, *, projected=False) -> torch.Tensor:
        from .svdquant_linear import SvdquantNvfp4Linear
        lora = None
        if projected and isinstance(x, tuple):
            x, lora = x
        if FAST_KERNELS and isinstance(self.fc2, SvdquantNvfp4Linear) \
                and isinstance(self.fc1, SvdquantNvfp4Linear) and x.dtype == torch.bfloat16:
            fc1_out = x if projected else self.fc1(x)
            flat_fc1 = fc1_out.reshape(-1, fc1_out.shape[-1])
            from .fast_kernels import swiglu_smooth_h16_quantize_nvfp4_swizzled
            qx, blocks, act = swiglu_smooth_h16_quantize_nvfp4_swizzled(
                flat_fc1, self.fc2.inv_smooth, self.fc2.hadamard16, lora=lora)
            out_shape = (*x.shape[:-1], self.fc2.out_features)
            return self.fc2.forward_prequant(act, qx, blocks, out_shape, x.dtype)
        gate, up = self.fc1(x).chunk(2, dim=-1)  # comfy order: first half is gate
        return self.fc2(F.silu(gate) * up)


def _rmsnorm(x, weight, eps):
    return F.rms_norm(x, (x.shape[-1],), weight=weight, eps=eps)


class DiTBlock(nn.Module):
    """Pre-norm attention + MLP with per-(timestep, modality) adaLN modulation."""

    def __init__(self, hidden=5376, heads=56, head_dim=128, ffn=14336, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.norm1_weight = nn.Parameter(torch.ones(hidden))
        self.norm2_weight = nn.Parameter(torch.ones(hidden))
        self.attn = H3Attention(hidden, heads, head_dim, eps)
        self.mlp = H3MLP(hidden, ffn)

    def forward(self, x, adaln_out, adaln_indices):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = adaln_out
        dtype = x.dtype

        h = _rmsnorm(x, self.norm1_weight.to(dtype), self.eps)
        h = h * (1.0 + scale_msa.index_select(0, adaln_indices).to(dtype)) \
            + shift_msa.index_select(0, adaln_indices).to(dtype)
        x = x + gate_msa.index_select(0, adaln_indices).to(dtype) * self.attn(h)

        h = _rmsnorm(x, self.norm2_weight.to(dtype), self.eps)
        h = h * (1.0 + scale_mlp.index_select(0, adaln_indices).to(dtype)) \
            + shift_mlp.index_select(0, adaln_indices).to(dtype)
        x = x + gate_mlp.index_select(0, adaln_indices).to(dtype) * self.mlp(h)
        return x


def build_adaln_indices(timestep_indices: torch.Tensor, token_tags: torch.Tensor) -> torch.Tensor:
    return timestep_indices * MODALITY_NUM + token_tags
