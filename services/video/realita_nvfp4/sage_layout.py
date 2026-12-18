"""Assemble BF16 K and SageAttention 2.2's permuted V from a single KV arena."""

import torch
import triton
import triton.language as tl


def validate_backend():
    """The private wheel ABI and accumulation mode must match the NHD dispatcher."""
    from sageattention import core
    from sageattention.quant import _fused

    if (
        core.get_cuda_version() < (12, 8)
        or not hasattr(_fused, "scale_fuse_quant_cuda")
        or not hasattr(core, "per_warp_int8_cuda")
        or not hasattr(
            getattr(core, "_qattn_sm89", None),
            "qk_int8_sv_f8_accum_f16_fuse_v_scale_attn_inst_buf",
        )
    ):
        raise RuntimeError(
            "Incompatible SageAttention backend. Set REALITA_SAGE_LAYOUT=off."
        )


@triton.jit
def _persist(K, V, DK, DV, N, STRIDE, WIDTH: tl.constexpr):
    i = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    off = (i // WIDTH) * STRIDE + i % WIDTH
    for j in tl.static_range(2):
        src = K if j == 0 else V
        dst = DK if j == 0 else DV
        x = tl.load(src + off, i < N, 0.0).to(tl.float32)
        tl.store(dst + i, tl.clamp(x, -448.0, 448.0).to(tl.float8e4nv), i < N)


def persist(k, v, dk, dv):
    assert k.stride() == v.stride() and k.stride()[2:] == (128, 1)
    _persist[(triton.cdiv(k.numel(), 1024),)](
        k, v, dk, dv, k.numel(), k.stride(1), k.size(2) * 128
    )


@triton.jit
def _read_half(A, S, K, row, offset, scale, hd, mask, P, STRIDE, HD: tl.constexpr):
    if row < P:
        q = tl.load(A + offset * HD + hd, mask, 0).to(tl.float32)
        sc = tl.load(S + scale * HD + hd, mask, 0.0).to(tl.float32)
        value = (q * sc).to(tl.bfloat16)
    else:
        value = tl.load(K + (row - P) * STRIDE + hd, mask, 0.0)
    return value.to(tl.float32)


@triton.jit(do_not_specialize=["P", "STRIDE"])
def _assemble_k_rope(A, S, ROWS, K, KO, COS, SIN, P, STRIDE, H: tl.constexpr):
    row = tl.program_id(0)
    h = tl.program_id(1) * 8 + tl.arange(0, 8)
    d = tl.arange(0, 64)
    hd = h[:, None] * 128 + d[None, :]
    rot = (h[:, None] < H) & (d[None, :] < 48)
    tail = (h[:, None] < H) & (d[None, :] < 32)
    off = tl.load(ROWS + row * 4, row < P, 0)
    sc = tl.load(ROWS + row * 4 + 2, row < P, 0)
    a = _read_half(A, S, K, row, off, sc, hd, rot, P, STRIDE, H * 128)
    b = _read_half(A, S, K, row, off, sc, hd + 48, rot, P, STRIDE, H * 128)
    c = tl.load(COS + row * 96 + d, d < 48, 0.0).to(tl.float32)
    s = tl.load(SIN + row * 96 + d, d < 48, 0.0).to(tl.float32)
    c2 = tl.load(COS + row * 96 + 48 + d, d < 48, 0.0).to(tl.float32)
    s2 = tl.load(SIN + row * 96 + 48 + d, d < 48, 0.0).to(tl.float32)
    base = KO + row * (H * 128) + hd
    y1 = a * c[None, :] - b * s[None, :]
    # Match the FMA contraction used by _rope_inplace_kernel on SM120.
    y2 = tl.fma(a, s2[None, :], b * c2[None, :])
    tl.store(base, y1.to(tl.bfloat16), rot)
    tl.store(base + 48, y2.to(tl.bfloat16), rot)
    tl.store(
        base + 96,
        _read_half(A, S, K, row, off, sc, hd + 96, tail, P, STRIDE, H * 128),
        tail,
    )


@triton.jit(do_not_specialize=["P", "N", "PAD", "STRIDE"])
def _assemble(
    A,
    S,
    ROWS,
    K,
    V,
    KO,
    VO,
    P,
    N,
    PAD,
    STRIDE,
    H: tl.constexpr,
    FP8: tl.constexpr,
    FIRST: tl.constexpr,
    MAXIMA,
    FACTOR,
):
    h = tl.program_id(1)
    r = tl.program_id(0) * 64 + tl.arange(0, 64)
    d = tl.arange(0, 128)
    hd = h * 128 + d
    for j in tl.static_range(FIRST, 2):
        off = tl.load(ROWS + r * 4 + j, r < P, 0)
        x = tl.load(A + off[:, None] * (H * 128) + hd[None, :], r[:, None] < P, 0.0).to(
            tl.float32
        )
        if not FP8:
            sc = tl.load(ROWS + r * 4 + 2 + j, r < P, 0)
            x *= tl.load(
                S + sc[:, None] * (H * 128) + hd[None, :], r[:, None] < P, 0.0
            ).to(tl.float32)
        src = K if j == 0 else V
        cur = tl.load(
            src + (r[:, None] - P) * STRIDE + hd[None, :],
            ((r >= P) & (r < N))[:, None],
            0.0,
        )
        y = tl.where((r < P)[:, None], x.to(tl.bfloat16), cur)
        if j == 0:
            tl.store(KO + r[:, None] * (H * 128) + hd[None, :], y, r[:, None] < N)
        else:
            if MAXIMA is not None:
                # Only immutable rows contribute, even on a mixed boundary tile.
                pref = tl.where((r < P)[:, None], tl.abs(y.to(tl.float32)), 0.)
                tl.store(MAXIMA + tl.program_id(0) * (H * 128) + hd, tl.max(pref, 0))
            if FACTOR is not None:
                mult = tl.load(FACTOR + hd)
                y = (y.to(tl.float32) * mult[None, :]).to(tl.float8e4nv)
            # Groups of 16: 0,1,8,9,2,3,10,11,... . Zero-pad to 64.
            v = tl.reshape(
                tl.permute(tl.reshape(y, (4, 2, 4, 2, 128)), (0, 2, 1, 3, 4)), (64, 128)
            )
            tl.store(VO + (d[:, None] * H + h) * PAD + r[None, :], tl.trans(v))


@triton.jit
def _v_tail_max(V, PART, M, STRIDE, WIDTH: tl.constexpr):
    r = tl.program_id(1) * 64 + tl.arange(0, 64)
    d = tl.program_id(0) * 64 + tl.arange(0, 64)
    x = tl.load(V + r[:, None] * STRIDE + d[None, :], r[:, None] < M, 0.)
    tl.store(PART + tl.program_id(1) * WIDTH + d, tl.max(tl.abs(x.to(tl.float32)), 0))


@triton.jit
def _v_merge(PART, PREFIX, FACTOR, SCALE, T, WIDTH: tl.constexpr, TILE: tl.constexpr):
    d = tl.program_id(0) * 32 + tl.arange(0, 32)
    r = tl.arange(0, TILE)
    x = tl.load(PART + r[:, None] * WIDTH + d[None, :], r[:, None] < T, 0.)
    peak = tl.max(x, 0)
    if FACTOR is None:
        tl.store(PREFIX + d, peak)
    else:
        peak = tl.maximum(peak, tl.load(PREFIX + d))
        # Match the SM120 wheel, including halfway E4M3 cases. Dividing by
        # the stored scale or using div.rn here changes some FP8 bytes.
        a = tl.full((32,), 2.25, tl.float32)
        mult = tl.inline_asm_elementwise(
            "div.approx.ftz.f32 $0,$1,$2;", constraints="=f,f,f",
            args=[a, peak], dtype=tl.float32, is_pure=True, pack=1)
        tl.store(FACTOR + d, mult)
        tl.store(SCALE + d, peak * (1.0 / 2.25))


def assemble(arena, scales, rows, k, v, wk, wv, rope=None, skip_k=0,
             v_peak=None, hit=False):
    p = rows.size(0)
    n = p + k.size(1)
    pad = triton.cdiv(n, 64) * 64
    h = k.size(2)
    assert k.stride() == v.stride() and k.stride()[2:] == (128, 1)
    vt = wv.view(-1)[: 128 * h * pad].view(1, 128, h, pad)
    if rope is not None:
        # H3 repeats its 48 frequencies for the second half. Preserve
        # the BF16 rounding between per-channel dequantization and RoPE.
        assert arena.dtype == torch.int8 and all(
            t.shape == (n, 96) and t.is_contiguous() for t in rope
        )
        assert skip_k in (0, p)
        _assemble_k_rope[(n - skip_k, triton.cdiv(h, 8))](
            arena, scales, rows, k, wk[:, skip_k:], rope[0][skip_k:], rope[1][skip_k:],
            p - skip_k, k.stride(1), h
        )
    maxima = factor = None
    if v_peak is not None:
        width = h * 128
        tiles = triton.cdiv(v.size(1), 64) if hit else pad // 64
        partial = torch.empty((tiles, width), device=v.device, dtype=torch.float32)
        if hit:
            factor = torch.empty_like(v_peak)
            vs = torch.empty_like(v_peak)
            _v_tail_max[(width // 64, tiles)](v, partial, v.size(1), v.stride(1), width)
            _v_merge[(width // 32,)](partial, v_peak, factor, vs, tiles, width,
                                     triton.next_power_of_2(tiles))
            vt = torch.empty_like(vt, dtype=torch.float8_e4m3fn)
        else:
            maxima = partial
    _assemble[(pad // 64, h)](
        arena,
        scales,
        rows,
        k,
        v,
        wk,
        vt,
        p,
        n,
        pad,
        k.stride(1),
        h,
        arena.dtype == torch.float8_e4m3fn,
        int(rope is not None),
        maxima,
        factor,
    )
    if maxima is not None:
        _v_merge[(width // 32,)](partial, v_peak, None, None, tiles, width,
                                 triton.next_power_of_2(tiles))
    if factor is not None:
        return wk[:, :n], (vt, vs.view(1, h, 128))
    return wk[:, :n], vt


def attention(q, k, vt, center=None):
    """Mirror the installed sm120 fp32+fp16 path with the V transpose already done."""
    from sageattention import core
    from sageattention.quant import _fused

    qi, qs, ki, ks = core.per_warp_int8_cuda(
        q, k, k.mean(1, keepdim=True) if center is None else center, tensor_layout="NHD", BLKQ=128, WARPQ=32, BLKK=64
    )
    if isinstance(vt, tuple):
        vf, vs = vt
    else:
        vf = torch.empty_like(vt, dtype=torch.float8_e4m3fn)
        vs = torch.empty((1, q.size(2), 128), device=q.device, dtype=torch.float32)
        # The wheel uses scale_max=2.25 for the FP16 accumulation buffer.
        _fused.scale_fuse_quant_cuda(vt, vf, vs, k.size(1), 2.25, 0)
    out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    core._qattn_sm89.qk_int8_sv_f8_accum_f16_fuse_v_scale_attn_inst_buf(
        qi, ki, vf, out, qs, ks, vs, 0, 0, 2, 128**-0.5, 0
    )
    return out
