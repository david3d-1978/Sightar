"""Fused Triton hot-path kernels for SenseNova-Realita NVFP4 streaming DiT.

Targets the measured non-GEMM bottlenecks at 384x640 steady-state chunks:
1. smooth_h16_quantize_nvfp4_swizzled: single-pass inv_smooth * x -> optional
   16-pt Walsh-Hadamard butterfly -> blockwise E4M3 scale -> E2M1 pack ->
   SWIZZLE_32_4_4 store (fixed act_gscale=1/16 matching locavatar sm_120,
   eliminating the global amax reduction pass and 3 intermediate launches).
2. apply_rotary_emb_inplace: single-pass in-place RoPE on [1, S, H, D] bf16
   (touches only leading rotary_dim=96 channels, zero allocation).
3. dequant_kv_into: per-channel int8 KV -> bf16 directly into shared workspace
   (zero fp32/bf16 intermediate allocation or extra copy).
4. quantize_kv_per_channel: fast per-channel int8 KV quantization for clean pass.
5. fused_adaln_rmsnorm / fused_adaln_residual_inplace: avoids materializing
   6x [S, 5376] index_select tensors per block (reads 64KB table from L2).
"""
from __future__ import annotations

import os
import torch
import triton
import triton.language as tl

from ._quant_triton import swizzled_offset

ACT_GSCALE = 1.0 / 16.0
PACK_REFINE = os.getenv("REALITA_PACK_REFINE") == "1"
INV_ACT_GSCALE = 16.0


def _ceil_multiple(value: int, multiple: int) -> int:
    return ((value + multiple - 1) // multiple) * multiple


@triton.jit
def _hadamard16_rows(v, N_BLOCKS: tl.constexpr):
    """In-register 16-pt normalized Sylvester Walsh-Hadamard on [N_BLOCKS, 16] f32.

    Uses 4 identical Stockham butterfly stages: operate on LSB, rotate the 4
    binary index bits right via transpose(8, 2) -> (2, 8). After 4 rotations
    all bits return to original order. Zero shared memory, pure registers.
    """
    # Stage 1 (bit 0)
    a, b = tl.split(tl.reshape(v, (N_BLOCKS, 8, 2)))
    v = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 2, 1)), (N_BLOCKS, 16))
    # Stage 2 (bit 1)
    a, b = tl.split(tl.reshape(v, (N_BLOCKS, 8, 2)))
    v = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 2, 1)), (N_BLOCKS, 16))
    # Stage 3 (bit 2)
    a, b = tl.split(tl.reshape(v, (N_BLOCKS, 8, 2)))
    v = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 2, 1)), (N_BLOCKS, 16))
    # Stage 4 (bit 3)
    a, b = tl.split(tl.reshape(v, (N_BLOCKS, 8, 2)))
    v = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 2, 1)), (N_BLOCKS, 16))
    return v * 0.25


@triton.jit
def _pack_activation(values, N: tl.constexpr, USE_H16: tl.constexpr, INV_GSCALE: tl.constexpr, REFINE: tl.constexpr):
    v16 = tl.reshape(values, (N, 16))
    if USE_H16:
        v16 = _hadamard16_rows(v16, N)

    norm = v16 * INV_GSCALE
    amax = tl.max(tl.abs(norm), 1)
    scale = tl.clamp(amax / 6.0, 1.0e-6, 448.0).to(tl.float8e4nv)
    decoded = scale.to(tl.float32)
    divisor = tl.where(decoded > 0, decoded, 1.0)
    if REFINE:
        # One reciprocal per 16 lanes. Correct the product before E2M1
        # conversion to retain exact half-way rounding at block boundaries.
        inv = tl.div_rn(tl.full((N,), 1., tl.float32), divisor)
        approx = norm * inv[:, None]
        rem = tl.fma(-approx, divisor[:, None], norm)
        divided = tl.fma(rem, inv[:, None], approx)
    else:
        divided = tl.div_rn(norm, divisor[:, None])
    scaled = tl.where(decoded[:, None] > 0, divided, 0.0)
    even, odd = tl.split(tl.reshape(scaled, (N, 8, 2)))
    packed = tl.inline_asm_elementwise(
        "{ .reg .b8 pair; cvt.rn.satfinite.e2m1x2.f32 pair, $2, $1; cvt.u32.u8 $0, pair; }",
        constraints="=r,f,f", args=[even, odd], dtype=tl.uint32, is_pure=True, pack=1,
    ).to(tl.uint8)

    return packed, scale


@triton.jit(do_not_specialize=['M'])
def _smooth_h16_nvfp4_kernel(
    X, INV_SMOOTH, Q, SWIZZLED,
    M,
    K: tl.constexpr,
    PAD_BLOCKS: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCKS: tl.constexpr,
    USE_H16: tl.constexpr,
    INV_GSCALE: tl.constexpr, REFINE: tl.constexpr,
):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    first_block = tl.program_id(1) * BLOCKS
    block = first_block + tl.arange(0, BLOCKS)
    col = first_block * 16 + tl.arange(0, BLOCKS * 16)
    row_mask = row[:, None] < M
    col_mask = col[None, :] < K
    mask = row_mask & col_mask

    inv_s = tl.load(INV_SMOOTH + col, col < K, other=0.0).to(tl.float32)
    values = tl.load(X + row[:, None].to(tl.int64) * K + col[None, :], mask, other=0.0).to(tl.float32)
    values = values * inv_s[None, :]

    packed, scale = _pack_activation(values, ROWS * BLOCKS, USE_H16, INV_GSCALE, REFINE)

    byte_col = first_block * 8 + tl.arange(0, BLOCKS * 8)
    tl.store(
        Q + row[:, None].to(tl.int64) * (K // 2) + byte_col[None, :],
        tl.reshape(packed, (ROWS, BLOCKS * 8)),
        row_mask & (byte_col[None, :] < K // 2),
    )
    offset = swizzled_offset(row[:, None], block[None, :], PAD_BLOCKS)
    tl.store(SWIZZLED + offset, tl.reshape(scale, (ROWS, BLOCKS)), block[None, :] < PAD_BLOCKS)


def smooth_h16_quantize_nvfp4_swizzled(
    x: torch.Tensor,
    inv_smooth: torch.Tensor,
    hadamard16: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass inv_smooth + optional H16 + NVFP4 block quantize & swizzle.

    Uses fixed ACT_GSCALE = 1/16 (matching locavatar sm_120). Caller multiplies
    GEMM output by weight_scale2 * ACT_GSCALE (constant Python float).
    """
    if not x.is_contiguous():
        x = x.contiguous()
    m, k = x.shape
    rows = _ceil_multiple(m, 128)
    pad_blocks = _ceil_multiple(k // 16, 4)
    packed = torch.empty((m, k // 2), dtype=torch.uint8, device=x.device)
    swizzled = torch.empty((rows, pad_blocks), dtype=torch.float8_e4m3fn, device=x.device)
    if m:
        with torch.cuda.device(x.device):
            _smooth_h16_nvfp4_kernel[(rows // 8, (pad_blocks + 15) // 16)](
                x, inv_smooth, packed, swizzled,
                m, k, pad_blocks, 8, 16, hadamard16, INV_ACT_GSCALE, PACK_REFINE,
            )
    return packed.view(torch.float4_e2m1fn_x2), swizzled


@triton.jit(do_not_specialize=['S', 'STRIDE_S', 'STRIDE_H', 'STRIDE_CS'])
def _rope_inplace_kernel(
    X, COS, SIN,
    S,
    H: tl.constexpr,
    D: tl.constexpr,
    HALF: tl.constexpr,
    HALF_PAD: tl.constexpr,
    STRIDE_S, STRIDE_H,
    STRIDE_CS,
    H_TILE: tl.constexpr,
):
    s = tl.program_id(0)
    h_base = tl.program_id(1) * H_TILE
    h = h_base + tl.arange(0, H_TILE)
    d = tl.arange(0, HALF_PAD)
    h_mask = h < H
    d_mask = d < HALF
    mask = h_mask[:, None] & d_mask[None, :]

    cs_off = s.to(tl.int64) * STRIDE_CS
    c1 = tl.load(COS + cs_off + d, d_mask, other=1.0).to(tl.float32)
    s1 = tl.load(SIN + cs_off + d, d_mask, other=0.0).to(tl.float32)
    c2 = tl.load(COS + cs_off + HALF + d, d_mask, other=1.0).to(tl.float32)
    s2 = tl.load(SIN + cs_off + HALF + d, d_mask, other=0.0).to(tl.float32)

    base = s.to(tl.int64) * STRIDE_S + h[:, None].to(tl.int64) * STRIDE_H
    x1 = tl.load(X + base + d[None, :], mask, other=0.0).to(tl.float32)
    x2 = tl.load(X + base + HALF + d[None, :], mask, other=0.0).to(tl.float32)

    y1 = x1 * c1[None, :] - x2 * s1[None, :]
    y2 = x2 * c2[None, :] + x1 * s2[None, :]

    tl.store(X + base + d[None, :], y1.to(X.dtype.element_ty), mask)
    tl.store(X + base + HALF + d[None, :], y2.to(X.dtype.element_ty), mask)


def apply_rotary_emb_inplace(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """In-place rotary embedding on x [1, S, H, D]; cos/sin [S, rotary_dim]."""
    assert x.ndim == 4 and x.shape[0] == 1
    _, s, h, d = x.shape
    rotary_dim = cos.shape[-1]
    half = rotary_dim // 2
    half_pad = 1 << (half - 1).bit_length()
    if not cos.is_contiguous():
        cos = cos.contiguous()
    if not sin.is_contiguous():
        sin = sin.contiguous()
    h_tile = 8
    grid = (s, (h + h_tile - 1) // h_tile)
    with torch.cuda.device(x.device):
        _rope_inplace_kernel[grid](
            x, cos, sin, s, h, d, half, half_pad,
            x.stride(1), x.stride(2), cos.stride(0), h_tile,
        )
    return x


@triton.jit(do_not_specialize=['L', 'STRIDE_QL', 'STRIDE_QH', 'STRIDE_DL', 'STRIDE_DH'])
def _dequant_kv_into_kernel(
    Q, SCALE, DST,
    L,
    H: tl.constexpr,
    D: tl.constexpr,
    ROW_TILE: tl.constexpr,
    STRIDE_QL, STRIDE_QH,
    STRIDE_DL, STRIDE_DH,
):
    l_base = tl.program_id(0) * ROW_TILE
    h = tl.program_id(1)
    l = l_base + tl.arange(0, ROW_TILE)
    d = tl.arange(0, D)
    mask = l[:, None] < L

    sc = tl.load(SCALE + h.to(tl.int64) * D + d).to(tl.float32)
    q_off = l[:, None].to(tl.int64) * STRIDE_QL + h.to(tl.int64) * STRIDE_QH + d[None, :]
    qv = tl.load(Q + q_off, mask, other=0).to(tl.float32)
    out = (qv * sc[None, :]).to(DST.dtype.element_ty)

    d_off = l[:, None].to(tl.int64) * STRIDE_DL + h.to(tl.int64) * STRIDE_DH + d[None, :]
    tl.store(DST + d_off, out, mask)


def dequant_kv_into(q: torch.Tensor, scale: torch.Tensor, dst: torch.Tensor) -> None:
    """Dequantize int8 q [1, L, H, D] with scale [1, 1, H, D] directly into dst [1, L, H, D]."""
    _, l, h, d = q.shape
    if l == 0:
        return
    row_tile = 8
    with torch.cuda.device(q.device):
        _dequant_kv_into_kernel[((l + row_tile - 1) // row_tile, h)](
            q, scale, dst, l, h, d, row_tile,
            q.stride(1), q.stride(2), dst.stride(1), dst.stride(2),
        )


@triton.jit(do_not_specialize=[
    'NSEG', 'TOTAL', 'L_CUR', 'CUR_KS', 'CUR_KH', 'CUR_VS', 'CUR_VH'])
def _gather_dequant_kv_kernel(
    ARENA_Q, ARENA_S, META,
    WS_K, WS_V,
    CUR_K, CUR_V,
    NSEG, TOTAL, L_CUR,
    CUR_KS, CUR_KH, CUR_VS, CUR_VH,
    H: tl.constexpr, D: tl.constexpr, ROW_TILE: tl.constexpr,
):
    """Gather all int8 prefix entries (per metadata) + current bf16 K/V into
    the shared bf16 workspaces in ONE launch. META[i] = (dst, rows, qk, qv,
    sk, sv) with arena offsets in token-row units."""
    l = tl.program_id(0) * ROW_TILE + tl.arange(0, ROW_TILE)
    h = tl.program_id(1)
    d = tl.arange(0, D)
    HD: tl.constexpr = H * D
    end = TOTAL + L_CUR
    lmask = l < end
    is_pref = l < TOTAL

    qk_row = tl.zeros([ROW_TILE], tl.int64)
    qv_row = tl.zeros([ROW_TILE], tl.int64)
    sk_row = tl.zeros([ROW_TILE], tl.int64)
    sv_row = tl.zeros([ROW_TILE], tl.int64)
    pref_valid = l < 0
    for i in range(NSEG):
        base = META + i * 6
        d0 = tl.load(base + 0)
        rows = tl.load(base + 1)
        qk_off = tl.load(base + 2)
        qv_off = tl.load(base + 3)
        sk_off = tl.load(base + 4)
        sv_off = tl.load(base + 5)
        m = is_pref & (l >= d0) & (l < d0 + rows)
        r = l - d0
        qk_row = tl.where(m, qk_off + r, qk_row)
        qv_row = tl.where(m, qv_off + r, qv_row)
        sk_row = tl.where(m, sk_off, sk_row)
        sv_row = tl.where(m, sv_off, sv_row)
        pref_valid = pref_valid | m

    pm = pref_valid[:, None]
    q_off = qk_row[:, None].to(tl.int64) * HD + h * D + d[None, :]
    s_off = sk_row[:, None].to(tl.int64) * HD + h * D + d[None, :]
    k_pref = (tl.load(ARENA_Q + q_off, pm, other=0).to(tl.float32)
              * tl.load(ARENA_S + s_off, pm, other=0.0).to(tl.float32))
    qv_off_p = qv_row[:, None].to(tl.int64) * HD + h * D + d[None, :]
    sv_off_p = sv_row[:, None].to(tl.int64) * HD + h * D + d[None, :]
    v_pref = (tl.load(ARENA_Q + qv_off_p, pm, other=0).to(tl.float32)
              * tl.load(ARENA_S + sv_off_p, pm, other=0.0).to(tl.float32))

    cur_mask = (lmask & (~is_pref))[:, None]
    rc = (l - TOTAL)[:, None].to(tl.int64)
    k_cur = tl.load(CUR_K + rc * CUR_KS + h * CUR_KH + d[None, :],
                    cur_mask, other=0.0).to(tl.float32)
    v_cur = tl.load(CUR_V + rc * CUR_VS + h * CUR_VH + d[None, :],
                    cur_mask, other=0.0).to(tl.float32)
    k_out = tl.where(is_pref[:, None], k_pref, k_cur)
    v_out = tl.where(is_pref[:, None], v_pref, v_cur)
    w_off = l[:, None].to(tl.int64) * HD + h * D + d[None, :]
    tl.store(WS_K + w_off, k_out.to(WS_K.dtype.element_ty), lmask[:, None])
    tl.store(WS_V + w_off, v_out.to(WS_V.dtype.element_ty), lmask[:, None])


def gather_dequant_kv_workspace(
    arena_q: torch.Tensor, arena_s: torch.Tensor, meta: torch.Tensor, nseg: int,
    ws_k: torch.Tensor, ws_v: torch.Tensor,
    cur_k: torch.Tensor, cur_v: torch.Tensor,
    total: int, h: int, d: int,
) -> None:
    end = total + cur_k.shape[1]
    if end == 0:
        return
    row_tile = 8
    with torch.cuda.device(cur_k.device):
        _gather_dequant_kv_kernel[((end + row_tile - 1) // row_tile, h)](
            arena_q, arena_s, meta, ws_k, ws_v, cur_k, cur_v,
            nseg, total, cur_k.shape[1],
            cur_k.stride(1), cur_k.stride(2), cur_v.stride(1), cur_v.stride(2),
            h, d, row_tile,
        )


@triton.jit(do_not_specialize=['S', 'STRIDE_XS', 'STRIDE_XH', 'STRIDE_XD', 'STRIDE_CS'])
def _rmsnorm_rope_inplace_kernel(
    X, W, COS, SIN,
    S,
    H: tl.constexpr, D: tl.constexpr,
    HALF: tl.constexpr, HALF_PAD: tl.constexpr,
    ROT_DIM: tl.constexpr, PASS_DIM: tl.constexpr,
    EPS: tl.constexpr,
    STRIDE_XS, STRIDE_XH, STRIDE_XD, STRIDE_CS,
    ROTATE: tl.constexpr,
):
    """Fused per-head RMSNorm + (optional) rotate-half RoPE, in place.
    Splits D into two rotary halves [0,HALF), [HALF,ROT_DIM) and the
    unrotated tail [ROT_DIM,D). Matches F.rms_norm(bf16) -> rope(bf16)
    rounding by rounding the normalized value to X.dtype before rotating."""
    s = tl.program_id(0)
    h = tl.program_id(1)
    hd = tl.arange(0, HALF_PAD)
    m_half = hd < HALF
    m_pass = hd < PASS_DIM
    base = s.to(tl.int64) * STRIDE_XS + h.to(tl.int64) * STRIDE_XH
    off1 = base + hd * STRIDE_XD
    off2 = base + (HALF + hd) * STRIDE_XD
    offp = base + (ROT_DIM + hd) * STRIDE_XD

    x1 = tl.load(X + off1, m_half, other=0.0).to(tl.float32)
    x2 = tl.load(X + off2, m_half, other=0.0).to(tl.float32)
    xp = tl.load(X + offp, m_pass, other=0.0).to(tl.float32)
    sumsq = tl.sum(x1 * x1) + tl.sum(x2 * x2) + tl.sum(xp * xp)
    inv = tl.rsqrt(sumsq / D + EPS)

    w1 = tl.load(W + hd, m_half, other=0.0).to(tl.float32)
    w2 = tl.load(W + (HALF + hd), m_half, other=0.0).to(tl.float32)
    wp = tl.load(W + (ROT_DIM + hd), m_pass, other=0.0).to(tl.float32)
    y1 = (x1 * inv * w1).to(X.dtype.element_ty).to(tl.float32)
    y2 = (x2 * inv * w2).to(X.dtype.element_ty).to(tl.float32)
    yp = (xp * inv * wp).to(X.dtype.element_ty).to(tl.float32)

    if ROTATE:
        cs = s.to(tl.int64) * STRIDE_CS
        c1 = tl.load(COS + cs + hd, m_half, other=1.0).to(tl.float32)
        s1 = tl.load(SIN + cs + hd, m_half, other=0.0).to(tl.float32)
        c2 = tl.load(COS + cs + HALF + hd, m_half, other=1.0).to(tl.float32)
        s2 = tl.load(SIN + cs + HALF + hd, m_half, other=0.0).to(tl.float32)
        z1 = y1 * c1 - y2 * s1
        z2 = y2 * c2 + y1 * s2
    else:
        z1 = y1
        z2 = y2
    tl.store(X + off1, z1.to(X.dtype.element_ty), m_half)
    tl.store(X + off2, z2.to(X.dtype.element_ty), m_half)
    tl.store(X + offp, yp.to(X.dtype.element_ty), m_pass)


def fused_rmsnorm_rope_inplace(
    x: torch.Tensor,
    weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float = 1e-5,
    rotate: bool = True,
) -> torch.Tensor:
    """In-place fused RMSNorm(x, weight) + RoPE on x [1, S, H, D]."""
    assert x.ndim == 4 and x.shape[0] == 1
    _, s, h, d = x.shape
    if not cos.is_contiguous():
        cos = cos.contiguous()
    if not sin.is_contiguous():
        sin = sin.contiguous()
    rot_dim = int(cos.shape[-1])
    half = rot_dim // 2
    pass_dim = d - rot_dim
    half_pad = 1 << (max(half, pass_dim, 1) - 1).bit_length()
    weight = weight if weight.dtype == x.dtype else weight.to(x.dtype)
    if s:
        grid = (s, h)
        with torch.cuda.device(x.device):
            _rmsnorm_rope_inplace_kernel[grid](
                x, weight, cos, sin,
                s, h, d, half, half_pad, rot_dim, pass_dim, eps,
                x.stride(1), x.stride(2), x.stride(3), cos.stride(0),
                rotate,
            )
    return x


@triton.jit
def _finish_lora(base, gain, delta):
    value = tl.inline_asm_elementwise(
        "{ .reg .f32 t; mul.rn.f32 t,$1,$2; add.rn.f32 $0,t,$3; }",
        constraints="=f,f,f,f", args=[base, gain, delta], dtype=tl.float32, is_pure=True, pack=1)
    return value.to(tl.bfloat16).to(tl.float32)


@triton.jit(do_not_specialize=['M'])
def _swiglu_smooth_h16_nvfp4_kernel(
    FC1, INV_SMOOTH, Q, SWIZZLED, ACT, MID, LORA, GAIN,
    M,
    K: tl.constexpr,
    PAD_BLOCKS: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCKS: tl.constexpr,
    USE_H16: tl.constexpr,
    INV_GSCALE: tl.constexpr, REFINE: tl.constexpr,
):
    """Fused SwiGLU(gate, up) + bf16 activation output (for LoRA input) +
    inv_smooth + optional H16 + NVFP4 swizzled quantize in one pass."""
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    first_block = tl.program_id(1) * BLOCKS
    block = first_block + tl.arange(0, BLOCKS)
    col = first_block * 16 + tl.arange(0, BLOCKS * 16)
    row_mask = row[:, None] < M
    col_mask = col[None, :] < K
    mask = row_mask & col_mask

    base = row[:, None].to(tl.int64) * (2 * K) + col[None, :]
    gate = tl.load(FC1 + base, mask, other=0.0).to(tl.float32)
    up = tl.load(FC1 + base + K, mask, other=0.0).to(tl.float32)
    if MID is not None:
        # cuBLAS accumulates rank 32 in four K=8 groups on this path.
        # A single K=32 tl.dot rounds differently. Zero-pad each group
        # to K=16 for SM120 mma and retain separate beta multiplication.
        r = tl.arange(0, 16)
        g = tl.full((ROWS, BLOCKS*16), 0., tl.float32)
        u = tl.full((ROWS, BLOCKS*16), 0., tl.float32)
        for group in tl.static_range(4):
            offset = (group * 8 + r)[None, :]
            mid = tl.load(MID + row[:, None] * 32 + offset, row_mask & (r[None,:] < 8), 0.)
            w = LORA + col[:, None] * 32 + offset
            valid = (col[:, None] < K) & (r[None,:] < 8)
            wg = tl.load(w, valid, 0.)
            wu = tl.load(w + K * 32, valid, 0.)
            g = tl.dot(mid, tl.trans(wg), g)
            u = tl.dot(mid, tl.trans(wu), u)
        gate = _finish_lora(gate, GAIN, g)
        up = _finish_lora(up, GAIN, u)
    silu = gate / (1.0 + tl.exp(-gate))
    # match bf16 eager path rounding: silu -> bf16, multiply -> bf16
    silu_b = silu.to(FC1.dtype.element_ty).to(tl.float32)
    act_b = (silu_b * up).to(FC1.dtype.element_ty)
    tl.store(ACT + row[:, None].to(tl.int64) * K + col[None, :], act_b, mask)

    inv_s = tl.load(INV_SMOOTH + col, col < K, other=0.0).to(tl.float32)
    values = act_b.to(tl.float32) * inv_s[None, :]

    packed, scale = _pack_activation(values, ROWS * BLOCKS, USE_H16, INV_GSCALE, REFINE)

    byte_col = first_block * 8 + tl.arange(0, BLOCKS * 8)
    tl.store(
        Q + row[:, None].to(tl.int64) * (K // 2) + byte_col[None, :],
        tl.reshape(packed, (ROWS, BLOCKS * 8)),
        row_mask & (byte_col[None, :] < K // 2),
    )
    offset = swizzled_offset(row[:, None], block[None, :], PAD_BLOCKS)
    tl.store(SWIZZLED + offset, tl.reshape(scale, (ROWS, BLOCKS)), block[None, :] < PAD_BLOCKS)


def swiglu_smooth_h16_quantize_nvfp4_swizzled(
    fc1_out: torch.Tensor,
    inv_smooth: torch.Tensor,
    hadamard16: bool = True,
    lora=None, tile=None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """fc1_out [M, 2K] bf16 -> (packed fp4 [M,K/2], swizzled scales, act [M,K] bf16)."""
    if not fc1_out.is_contiguous():
        fc1_out = fc1_out.contiguous()
    m, two_k = fc1_out.shape
    k = two_k // 2
    rows = _ceil_multiple(m, 128)
    pad_blocks = _ceil_multiple(k // 16, 4)
    packed = torch.empty((m, k // 2), dtype=torch.uint8, device=fc1_out.device)
    swizzled = torch.empty((rows, pad_blocks), dtype=torch.float8_e4m3fn, device=fc1_out.device)
    act = torch.empty((m, k), dtype=fc1_out.dtype, device=fc1_out.device)
    if m:
        with torch.cuda.device(fc1_out.device):
            mid, weight, gain = lora if lora is not None else (None, None, 1.)
            nr, nb, warps = tile or ((32, 4, 4) if lora is not None else (8, 16, 4))
            _swiglu_smooth_h16_nvfp4_kernel[(rows // nr, triton.cdiv(pad_blocks, nb))](
                fc1_out, inv_smooth, packed, swizzled, act, mid, weight, gain,
                m, k, pad_blocks, nr, nb, hadamard16, INV_ACT_GSCALE, PACK_REFINE, num_warps=warps,
            )
    return packed.view(torch.float4_e2m1fn_x2), swizzled, act


@triton.jit(do_not_specialize=['L', 'STRIDE_SL', 'STRIDE_SH', 'STRIDE_QL', 'STRIDE_QH'])
def _quant_kv_per_channel_kernel(
    SRC, Q_OUT, SCALE,
    L,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_L: tl.constexpr,
    BLOCK_D: tl.constexpr,
    STRIDE_SL, STRIDE_SH,
    STRIDE_QL, STRIDE_QH,
):
    """Single-launch per-channel absmax + int8 quantization.
    Grid: (H, D // BLOCK_D). Two passes over L: absmax then quantize."""
    h = tl.program_id(0)
    d = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = d < D
    lr = tl.arange(0, BLOCK_L)
    amax = tl.zeros([BLOCK_D], tl.float32)
    for l0 in range(0, L, BLOCK_L):
        l = l0 + lr
        mask = (l[:, None] < L) & d_mask[None, :]
        off = l[:, None].to(tl.int64) * STRIDE_SL + h.to(tl.int64) * STRIDE_SH + d[None, :]
        v = tl.load(SRC + off, mask, other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(v), axis=0))
    scale = tl.maximum(amax / 127.0, 1.0e-8)
    scale_h = scale.to(SCALE.dtype.element_ty)
    tl.store(SCALE + h.to(tl.int64) * D + d, scale_h, d_mask)
    inv_sc = 1.0 / scale_h.to(tl.float32)
    for l0 in range(0, L, BLOCK_L):
        l = l0 + lr
        mask = (l[:, None] < L) & d_mask[None, :]
        off = l[:, None].to(tl.int64) * STRIDE_SL + h.to(tl.int64) * STRIDE_SH + d[None, :]
        v = tl.load(SRC + off, mask, other=0.0).to(tl.float32)
        q = tl.clamp(tl.extra.cuda.libdevice.rint(v * inv_sc[None, :]), -127.0, 127.0).to(tl.int8)
        q_off = l[:, None].to(tl.int64) * STRIDE_QL + h.to(tl.int64) * STRIDE_QH + d[None, :]
        tl.store(Q_OUT + q_off, q, mask)


SPLIT_KV = os.getenv("REALITA_SPLIT_KV") == "1"


@triton.jit
def _kv_partial(X, TMP, L, STRIDE, WIDTH: tl.constexpr):
    col = tl.program_id(0) * 64 + tl.arange(0, 64)
    row = tl.program_id(1) * 64 + tl.arange(0, 64)
    x = tl.load(X + row[:, None] * STRIDE + col[None, :], row[:, None] < L, 0.)
    tl.store(TMP + tl.program_id(1) * WIDTH + col, tl.max(tl.abs(x.to(tl.float32)), 0))


@triton.jit
def _kv_scale(TMP, S, N, WIDTH: tl.constexpr):
    col = tl.program_id(0) * 32 + tl.arange(0, 32)
    r = tl.arange(0, 32)
    v = tl.load(TMP + r[:, None] * WIDTH + col[None, :], r[:, None] < N, 0.)
    tl.store(S + col, tl.maximum(tl.max(v, 0) / 127., 1.e-8))


@triton.jit
def _kv_pack(X, S, Q, L, STRIDE, WIDTH: tl.constexpr):
    col = tl.program_id(0) * 128 + tl.arange(0, 128)
    row = tl.program_id(1) * 16 + tl.arange(0, 16)
    inv = 1. / tl.load(S + col).to(tl.float32)
    x = tl.load(X + row[:, None] * STRIDE + col[None, :], row[:, None] < L, 0.)
    q = tl.extra.cuda.libdevice.rint(x.to(tl.float32) * inv[None, :])
    tl.store(Q + row[:, None] * WIDTH + col[None, :], tl.clamp(q, -127., 127.).to(tl.int8), row[:, None] < L)


def quantize_kv_per_channel_into(
    t: torch.Tensor, q: torch.Tensor, scale: torch.Tensor
) -> None:
    """Quantize [1, L, H, D] bf16 into provided dst views (q int8, scale fp16)."""
    _, l, h, d = t.shape
    if (SPLIT_KV and 1024 <= l <= 2048 and d == 128 and t.stride()[2:] == (128, 1)
            and q.is_contiguous() and scale.is_contiguous()):
        width, n = h * d, triton.cdiv(l, 64)
        tmp = torch.empty((n, width), device=t.device, dtype=torch.float32)
        with torch.cuda.device(t.device):
            _kv_partial[(width // 64, n)](t, tmp, l, t.stride(1), width)
            _kv_scale[(width // 32,)](tmp, scale, n, width)
            _kv_pack[(width // 128, triton.cdiv(l, 16))](t, scale, q, l, t.stride(1), width)
        return
    if l:
        block_d = 32
        block_l = 64
        with torch.cuda.device(t.device):
            _quant_kv_per_channel_kernel[(h, (d + block_d - 1) // block_d)](
                t, q, scale, l, h, d, block_l, block_d,
                t.stride(1), t.stride(2), q.stride(1), q.stride(2),
            )


def quantize_kv_per_channel(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """[1, L, H, D] bf16 -> int8 [1, L, H, D] + fp16 scale [1, 1, H, D] in one kernel."""
    _, l, h, d = t.shape
    scale = torch.empty((1, 1, h, d), dtype=torch.float16, device=t.device)
    q = torch.empty((1, l, h, d), dtype=torch.int8, device=t.device)
    quantize_kv_per_channel_into(t, q, scale)
    return q, scale


@triton.jit(do_not_specialize=['S', 'STRIDE_XS', 'STRIDE_OS', 'STRIDE_MS'])
def _adaln_rmsnorm_kernel(
    X, W, SHIFT, SCALE, IDX, OUT, INV, Q, SC, Y, GATE, GS,
    S,
    D: tl.constexpr,
    D_PAD: tl.constexpr,
    EPS: tl.constexpr,
    STRIDE_XS, STRIDE_OS, STRIDE_MS,
    USE_H16: tl.constexpr, INV_GSCALE: tl.constexpr, REFINE: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, D_PAD)
    mask = col < D

    x = tl.load(X + row.to(tl.int64) * STRIDE_XS + col, mask, other=0.0).to(tl.float32)
    if Y is not None:
        gi = tl.load(IDX + row).to(tl.int64)
        g = tl.load(GATE + gi * GS + col, mask, 0.).to(tl.float32)
        delta = tl.load(Y + row * D + col, mask, 0.).to(tl.float32)
        updated = (x + g * delta).to(X.dtype.element_ty)
        tl.store(X + row.to(tl.int64) * STRIDE_XS + col, updated, mask)
        x = updated.to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / D + EPS)
    w = tl.load(W + col, mask, other=0.0).to(tl.float32)

    idx = tl.load(IDX + row).to(tl.int64)
    sc = tl.load(SCALE + idx * STRIDE_MS + col, mask, other=0.0).to(tl.float32)
    sh = tl.load(SHIFT + idx * STRIDE_MS + col, mask, other=0.0).to(tl.float32)

    y = (x * inv_rms * w) * (1.0 + sc) + sh
    # Round at the same BF16 boundary as the separate LoRA and FP4 paths.
    act = y.to(OUT.dtype.element_ty)
    tl.store(OUT + row.to(tl.int64) * STRIDE_OS + col, act, mask)
    if INV is not None:
        inv = tl.load(INV + col, mask, other=0.).to(tl.float32)
        packed, scales = _pack_activation(act.to(tl.float32) * inv, D_PAD // 16,
                                          USE_H16, INV_GSCALE, REFINE)
        byte = tl.arange(0, D_PAD // 2)
        tl.store(Q + row * (D // 2) + byte, tl.reshape(packed, (D_PAD // 2,)), byte < D // 2)
        block = tl.arange(0, D_PAD // 16)
        tl.store(SC + swizzled_offset(row, block, D // 16), scales, block < D // 16)


def fused_adaln_rmsnorm(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    eps: float = 1e-5,
    projection=None, residual=None, defer_up=False,
) -> torch.Tensor:
    """Fused RMSNorm(x, w) * (1 + scale[idx]) + shift[idx] without materializing index_select."""
    shape = x.shape
    d = shape[-1]
    x2 = x.reshape(-1, d)
    delta = gate = None
    if residual is not None:
        delta, gate = residual
        assert x.is_contiguous() and delta.is_contiguous() and delta.shape == x.shape
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    s = x2.shape[0]
    out = torch.empty_like(x2)
    d_pad = 1 << (d - 1).bit_length()
    inv = q = scales = None
    h16 = False
    if projection is not None:
        assert d % 64 == 0 and s and x.dtype == torch.bfloat16
        inv, h16 = projection.inv_smooth, projection.hadamard16
        q = torch.empty((s, d // 2), device=x.device, dtype=torch.uint8)
        scales = torch.empty((_ceil_multiple(s, 128), d // 16),
                             device=x.device, dtype=torch.float8_e4m3fn)
    if s:
        with torch.cuda.device(x.device):
            _adaln_rmsnorm_kernel[(s,)](
                x2, norm_weight, shift, scale, indices, out, inv, q, scales, delta, gate, gate.stride(0) if gate is not None else 0,
                s, d, d_pad, eps,
                x2.stride(0), out.stride(0), shift.stride(0), h16, INV_ACT_GSCALE, PACK_REFINE,
            )
    if projection is not None:
        return projection.forward_prequant(out, q.view(torch.float4_e2m1fn_x2), scales,
                                           (*shape[:-1], projection.out_features), x.dtype,
                                           **({"defer_up": True} if defer_up else {}))
    return out.reshape(shape)


@triton.jit(do_not_specialize=['S', 'STRIDE_XS', 'STRIDE_YS', 'STRIDE_GS'])
def _adaln_residual_inplace_kernel(
    X, Y, GATE, IDX,
    S,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    STRIDE_XS, STRIDE_YS, STRIDE_GS,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = col < D

    idx = tl.load(IDX + row).to(tl.int64)
    g = tl.load(GATE + idx * STRIDE_GS + col, mask, other=0.0).to(tl.float32)
    x = tl.load(X + row.to(tl.int64) * STRIDE_XS + col, mask, other=0.0).to(tl.float32)
    y = tl.load(Y + row.to(tl.int64) * STRIDE_YS + col, mask, other=0.0).to(tl.float32)
    tl.store(X + row.to(tl.int64) * STRIDE_XS + col, (x + g * y).to(X.dtype.element_ty), mask)


def fused_adaln_residual_inplace(
    x: torch.Tensor,
    y: torch.Tensor,
    gate: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    """In-place x += gate[indices] * y without materializing index_select."""
    d = x.shape[-1]
    x2 = x.reshape(-1, d)
    y2 = y.reshape(-1, d)
    s = x2.shape[0]
    if s:
        block_d = 512
        with torch.cuda.device(x.device):
            _adaln_residual_inplace_kernel[(s, (d + block_d - 1) // block_d)](
                x2, y2, gate, indices, s, d, block_d,
                x2.stride(0), y2.stride(0), gate.stride(0),
            )
    return x
