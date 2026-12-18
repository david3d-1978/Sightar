"""Fused MiniMax H3 inference kernels for graph capture only."""

from copy import copy
from functools import partial

import torch
import triton
import triton.language as tl


@triton.jit
def _qk(X, C, S, Y, eps: tl.constexpr):
    row = tl.program_id(0) * 16 + tl.arange(0, 16)
    j = tl.arange(0, 64)
    off = row[:, None] * 64 + j[None, :]
    x = tl.load(X + off).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 1) / 64.0 + eps)
    # The two 24-wide halves share frequencies. Channels 48..63 pass through.
    other = tl.where(j < 24, j + 24, j - 24)
    z = tl.load(X + row[:, None] * 64 + other[None, :]).to(tl.float32)
    a = (x * inv[:, None]).to(X.dtype.element_ty)
    b = (z * inv[:, None]).to(X.dtype.element_ty)
    idx = (row // 32)[:, None] * 48 + j[None, :]
    c = tl.load(C + idx, j[None, :] < 48, 1.0).to(X.dtype.element_ty)
    s = tl.load(S + idx, j[None, :] < 48, 0.0).to(X.dtype.element_ty)
    b = tl.where(j[None, :] < 24, -b, b)
    tl.store(Y + off, a * c + b * s)


@triton.jit
def _norm(X, W, Y, eps: tl.constexpr):
    j = tl.arange(0, 2048)
    off = tl.program_id(0) * 2048 + j
    x = tl.load(X + off).to(tl.float32)
    y = x * tl.rsqrt(tl.sum(x * x, 0) / 2048.0 + eps)
    tl.store(Y + off, y * tl.load(W + j).to(tl.float32))


@triton.jit
def _gate(X, Y):
    i = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    p = i + (i // 8192) * 8192
    g = tl.load(X + p + 8192).to(tl.float32)
    a = (g * tl.sigmoid(g)).to(X.dtype.element_ty)
    tl.store(Y + i, tl.load(X + p) * a)


class _FP8:
    """Tensor-scaled E4M3 weights, unit activation scale in the fused producers.

    The graph must retain these tensors because cuBLAS reads their addresses
    on every replay. The source VAE remains available for eager decoding.
    """

    def __init__(self, linear):
        w = linear.weight.float()
        self.scale = w.abs().amax().clamp_min_(1e-8) / 448
        self.w = (w / self.scale).to(torch.float8_e4m3fn).t()
        self.one = torch.ones((), device=w.device)
        self.dtype = linear.weight.dtype
        self.bias = linear.bias.detach().to(dtype=self.dtype, copy=True)

    def __call__(self, x):
        return torch._scaled_mm(
            x.flatten(0, 1),
            self.w,
            self.one,
            self.scale,
            bias=self.bias,
            out_dtype=self.dtype,
            use_fast_accum=True,
        ).view(*x.shape[:2], -1)


def _block(b, x, rotary_emb, *, ff):
    if (
        x.ndim != 3
        or x.size(-1) != 2048
        or not x.is_contiguous()
        or any(
            t.shape != (*x.shape[:2], 1, 48) or not t.is_contiguous()
            for t in rotary_emb
        )
    ):
        raise ValueError("Unexpected H3 hidden state or rotary layout")

    def norm(n, dtype=None):
        y = torch.empty_like(x, dtype=dtype or b.attn.to_q.weight.dtype)
        _norm[(x.numel() // 2048,)](x, n.weight, y, n.eps)
        return y

    a = b.attn
    u = norm(b.norm1)

    def rotate(linear):
        q = linear(u)
        y = torch.empty_like(q)
        _qk[(q.numel() // 1024,)](
            q, *rotary_emb, y, a.norm_q.eps, enable_fp_fusion=False
        )
        return y.unflatten(-1, (32, 64)).transpose(1, 2)

    q, k = rotate(a.to_q), rotate(a.to_k)
    v = a.to_v(u).unflatten(-1, (32, 64)).transpose(1, 2)
    att = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    x = x + a.to_out[0](att.transpose(1, 2).flatten(2)) * b.scale1
    dtype = torch.float8_e4m3fn if ff else u.dtype
    up, down = ff or (b.ff.net[0].proj, b.ff.net[2])
    z = up(norm(b.norm2, dtype))
    act = z.new_empty((*z.shape[:-1], 8192), dtype=dtype)
    _gate[(act.numel() // 1024,)](z, act)
    return x + down(act) * b.scale2


def _pack(b):
    return _FP8(b.ff.net[0].proj), _FP8(b.ff.net[2])


@torch.no_grad()
def stage_local_ffn(vae):
    """Engine only, before first graph capture. Keep an eager CPU backup."""
    for b in vae.decoder.transformer_blocks:
        b._local_fp8 = _pack(b)
        b.ff.cpu()
    vae._local_offloaded = True


@torch.no_grad()
def fused_decoder_view(vae, fp8=False):
    """Share immutable weights, keeping the original module's forward intact."""
    view = copy(vae)
    view._modules = vae._modules.copy()
    view.decoder = copy(vae.decoder)
    view.decoder._modules = vae.decoder._modules.copy()
    blocks = []
    for b in vae.decoder.transformer_blocks:
        if (
            b.attn.heads != 32
            or b.attn.to_q.weight.shape != (2048, 2048)
            or b.ff.net[0].proj.out_features != 16384
            or vae.config.decoder_rope_dim_ratio != 0.75
        ):
            raise ValueError(
                "Fused video VAE requires the H3 32x64 decoder with 48 rotary channels"
            )
        block = copy(b)
        ff = (getattr(b, "_local_fp8", None) or _pack(b)) if fp8 else None
        block.forward = partial(_block, b, ff=ff)
        blocks.append(block)
    view.decoder.transformer_blocks = torch.nn.ModuleList(blocks)
    return view
