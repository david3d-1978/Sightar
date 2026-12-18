# -*- coding: utf-8 -*-
"""Direct pre-quantized int8 attention for the streaming KV cache.

Vendored from sageattention.triton (Apache-2.0, SageAttention team) with two patches:
1. V dtype flexible: p is cast to V's dtype instead of hardcoded fp16, so bf16/fp16 V work.
2. fp8 e4m3 V support: fp8 V is loaded as-is (half memory traffic) and upconverted
   in-register before the dot.

Plus quantize kernels that write per-block int8 K/Q into PREALLOCATED regions
(the cache arena), which sage's allocating API does not support.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _quant_block_kernel(Input, Output, Scale, L,
                        stride_iz, stride_ih, stride_in,
                        stride_oz, stride_oh, stride_on,
                        stride_sz, stride_sh,
                        sm_scale,
                        C: tl.constexpr, BLK: tl.constexpr):
    """One scale per BLK rows per head; scale = max|x*sm_scale|/127. Writes into a
    preallocated region (strided). Matches sage quant_per_block numerics exactly."""
    off_blk = tl.program_id(0)
    off_h = tl.program_id(1)
    off_b = tl.program_id(2)
    offs_n = off_blk * BLK + tl.arange(0, BLK)
    offs_k = tl.arange(0, C)
    input_ptrs = Input + off_b * stride_iz + off_h * stride_ih + offs_n[:, None] * stride_in + offs_k[None, :]
    output_ptrs = Output + off_b * stride_oz + off_h * stride_oh + offs_n[:, None] * stride_on + offs_k[None, :]
    scale_ptrs = Scale + off_b * stride_sz + off_h * stride_sh + off_blk
    x = tl.load(input_ptrs, mask=offs_n[:, None] < L)
    x = x.to(tl.float32)
    x *= sm_scale
    scale = tl.max(tl.abs(x)) / 127.
    x_int8 = x / scale
    x_int8 += 0.5 * tl.where(x_int8 >= 0, 1, -1)
    x_int8 = x_int8.to(tl.int8)
    tl.store(output_ptrs, x_int8, mask=offs_n[:, None] < L)
    tl.store(scale_ptrs, scale)


def quantize_blocks_into(x, out_int8, out_scale, sm_scale, seq_len=None, blk=64):
    """sage convention: caller passes sm_scale*1.44269504 for Q, 1.0 for K.
    x: [B, L, H, C] bf16/fp16 -> int8 per-blk-row blocks written into preallocated
    out_int8 [B, Lcap, H, C] (row 0-aligned) and out_scale [B, H, ceil(cap/blk)] fp32.
    Only the first seq_len rows are quantized."""
    b, l, h, c = x.shape
    if seq_len is None:
        seq_len = l
    grid = (triton.cdiv(seq_len, blk), h, b)
    _quant_block_kernel[grid](
        x, out_int8, out_scale, seq_len,
        x.stride(0), x.stride(2), x.stride(1),
        out_int8.stride(0), out_int8.stride(2), out_int8.stride(1),
        out_scale.stride(0), out_scale.stride(1),
        sm_scale, C=c, BLK=blk)
    return out_int8, out_scale


@triton.jit
def _attn_fwd_inner(acc, l_i, m_i, q, q_scale, qo_len, kv_len,
                    K_ptrs, K_scale_ptr, V_ptrs, stride_kn, stride_vn,
                    BLOCK_M: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_N: tl.constexpr,
                    offs_m: tl.constexpr, offs_n: tl.constexpr,
                    V_FP8: tl.constexpr):
    lo, hi = 0, kv_len
    for start_n in range(lo, hi, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        k_mask = offs_n[None, :] < (kv_len - start_n)
        k = tl.load(K_ptrs, mask=k_mask)
        k_scale = tl.load(K_scale_ptr)
        qk = tl.dot(q, k).to(tl.float32) * (q_scale * k_scale)
        qk += tl.where(k_mask, 0, -1.0e6)
        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        qk = qk - m_ij[:, None]
        p = tl.math.exp2(qk)
        l_ij = tl.sum(p, 1)
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + l_ij
        acc = acc * alpha[:, None]
        v = tl.load(V_ptrs, mask=offs_n[:, None] < (kv_len - start_n))
        if V_FP8:
            v = v.to(tl.float16)
        p = p.to(v.dtype)
        acc += tl.dot(p, v, out_dtype=tl.float32)
        m_i = m_ij
        K_ptrs += BLOCK_N * stride_kn
        K_scale_ptr += 1
        V_ptrs += BLOCK_N * stride_vn
    return acc, l_i, m_i


@triton.jit
def _attn_fwd(Q, K, V, Q_scale, K_scale, Out,
              stride_qz, stride_qh, stride_qn,
              stride_kz, stride_kh, stride_kn,
              stride_vz, stride_vh, stride_vn,
              stride_oz, stride_oh, stride_on,
              qo_len, kv_len, H: tl.constexpr,
              HEAD_DIM: tl.constexpr,
              BLOCK_M: tl.constexpr,
              BLOCK_N: tl.constexpr,
              V_FP8: tl.constexpr,
              RETURN_LSE: tl.constexpr,
              Lse, Acc_scale=None):
    start_m = tl.program_id(0)
    off_z = tl.program_id(2).to(tl.int64)
    off_h = tl.program_id(1).to(tl.int64)
    q_scale_offset = (off_z * H + off_h) * tl.cdiv(qo_len, BLOCK_M)
    k_scale_offset = (off_z * H + off_h) * tl.cdiv(kv_len, BLOCK_N)
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, HEAD_DIM)
    Q_ptrs = Q + (off_z * stride_qz + off_h * stride_qh) + offs_m[:, None] * stride_qn + offs_k[None, :]
    Q_scale_ptr = Q_scale + q_scale_offset + start_m
    K_ptrs = K + (off_z * stride_kz + off_h * stride_kh) + offs_n[None, :] * stride_kn + offs_k[:, None]
    K_scale_ptr = K_scale + k_scale_offset
    V_ptrs = V + (off_z * stride_vz + off_h * stride_vh) + offs_n[:, None] * stride_vn + offs_k[None, :]
    O_block_ptr = Out + (off_z * stride_oz + off_h * stride_oh) + offs_m[:, None] * stride_on + offs_k[None, :]
    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32) + 1.0
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    q = tl.load(Q_ptrs, mask=offs_m[:, None] < qo_len)
    q_scale = tl.load(Q_scale_ptr)
    acc, l_i, m_i = _attn_fwd_inner(acc, l_i, m_i, q, q_scale, qo_len, kv_len,
                                    K_ptrs, K_scale_ptr, V_ptrs, stride_kn, stride_vn,
                                    BLOCK_M, HEAD_DIM, BLOCK_N, offs_m, offs_n, V_FP8)
    if RETURN_LSE:
        # standard flash merge contract: store NORMALIZED acc (fp32) and
        # lse = log2(sum_j 2^qk_j) per row; merge weights are 2^(lse - max_lse).
        acc = acc / l_i[:, None]
        tl.store(O_block_ptr, acc, mask=(offs_m[:, None] < qo_len))
        lse_ptrs = Lse + (off_z * H + off_h) * qo_len + offs_m
        tl.store(lse_ptrs, tl.log2(l_i) + m_i, mask=(offs_m < qo_len))
    else:
        acc = acc / l_i[:, None]
        tl.store(O_block_ptr, acc.to(Out.type.element_ty), mask=(offs_m[:, None] < qo_len))


def attention_segment(q_int8, q_scale, k_int8, k_scale, v, qo_len, kv_len):
    """One segment of a multi-part KV. Returns (acc fp32 [1,qo_len,H,D] unnormalized,
    lse fp32 [1,H,qo_len]) for later merge_segments()."""
    assert q_int8.shape[0] == 1 and k_int8.shape[0] == 1
    BLOCK_M, BLOCK_N = 128, 64
    h, head_dim = q_int8.shape[2], q_int8.shape[3]
    acc = torch.empty((1, qo_len, h, head_dim), dtype=torch.float32, device=q_int8.device)
    lse = torch.empty((1, h, qo_len), dtype=torch.float32, device=q_int8.device)
    grid = (triton.cdiv(qo_len, BLOCK_M), h, 1)
    v_fp8 = v.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
    _attn_fwd[grid](
        q_int8, k_int8, v, q_scale, k_scale, acc,
        q_int8.stride(0), q_int8.stride(2), q_int8.stride(1),
        k_int8.stride(0), k_int8.stride(2), k_int8.stride(1),
        v.stride(0), v.stride(2), v.stride(1),
        acc.stride(0), acc.stride(2), acc.stride(1),
        qo_len, kv_len, H=h, HEAD_DIM=head_dim,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, V_FP8=v_fp8,
        RETURN_LSE=True, Lse=lse,
        num_warps=8, num_stages=4)
    return acc, lse


def merge_segments(results, output_dtype=torch.bfloat16):
    """results: list of (acc fp32 [1,L,H,D] unnormalized w/ exp2 weights, lse [1,H,L]).
    out = sum_s(acc_s * 2^lse_s) / sum_s(2^lse_s) — acc already carries the exp2 weights,
    lse = log2(sum weights) per row, so normalized output = sum acc_s / sum 2^lse_s.
    Use max-shift for numerical safety."""
    accs = torch.stack([r[0] for r in results])          # [S,1,L,H,D] normalized per-seg
    lses = torch.stack([r[1] for r in results])          # [S,1,H,L]
    lmax = lses.amax(dim=0, keepdim=True)
    w = torch.exp2(lses - lmax)                          # [S,1,H,L] = den_s up to shift
    num = (accs * w.permute(0, 1, 3, 2).unsqueeze(-1)).sum(dim=0)   # [1,L,H,D]
    den = w.sum(dim=0).permute(0, 2, 1).unsqueeze(-1)               # [1,L,H,1]
    return (num / den).to(output_dtype)


def attention_direct(q_int8, q_scale, k_int8, k_scale, v, qo_len, kv_len, output_dtype=torch.bfloat16):
    """Pre-quantized attention. q_int8/k_int8: [1, L, H, D] int8 per-block quantized
    (q blocks 128 rows, k blocks 64 rows; softmax scale ALREADY folded at quant time).
    q_scale: [1, H, ceil(qcap/128)] fp32; k_scale: [1, H, ceil(kcap/64)] fp32.
    v: [1, kvlen, H, D] fp16/bf16/fp8e4m3. Returns [1, qo_len, H, D].
    Batch fixed at 1 (streaming); no GQA (H3 is full MHA)."""
    assert q_int8.shape[0] == 1 and k_int8.shape[0] == 1
    BLOCK_M, BLOCK_N = 128, 64
    h, head_dim = q_int8.shape[2], q_int8.shape[3]
    o = torch.empty((1, qo_len, h, head_dim), dtype=output_dtype, device=q_int8.device)
    grid = (triton.cdiv(qo_len, BLOCK_M), h, 1)
    v_fp8 = v.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
    _attn_fwd[grid](
        q_int8, k_int8, v, q_scale, k_scale, o,
        q_int8.stride(0), q_int8.stride(2), q_int8.stride(1),
        k_int8.stride(0), k_int8.stride(2), k_int8.stride(1),
        v.stride(0), v.stride(2), v.stride(1),
        o.stride(0), o.stride(2), o.stride(1),
        qo_len, kv_len, H=h, HEAD_DIM=head_dim,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, V_FP8=v_fp8,
        RETURN_LSE=False, Lse=q_scale,  # unused dummy
        num_warps=8, num_stages=4)
    return o


if __name__ == "__main__":
    torch.manual_seed(0)
    import torch.nn.functional as F
    q = torch.randn(1, 1024, 56, 128, dtype=torch.bfloat16, device="cuda")
    k = torch.randn(1, 4096, 56, 128, dtype=torch.bfloat16, device="cuda")
    vb = torch.randn(1, 4096, 56, 128, dtype=torch.bfloat16, device="cuda")
    sm = 1 / 128 ** 0.5

    qi = torch.empty(q.shape, dtype=torch.int8, device="cuda")
    qs = torch.empty((1, 56, triton.cdiv(1024, 128)), dtype=torch.float32, device="cuda")
    quantize_blocks_into(q, qi, qs, sm * 1.44269504, seq_len=1024, blk=128)  # q folds softmax scale x log2e
    ki = torch.empty(k.shape, dtype=torch.int8, device="cuda")
    ks = torch.empty((1, 56, triton.cdiv(4096, 64)), dtype=torch.float32, device="cuda")
    quantize_blocks_into(k, ki, ks, 1.0, seq_len=4096, blk=64)  # k NOT scaled (sage convention)

    for vtest, tag in ((vb.to(torch.float16), "fp16"), (vb, "bf16"),
                       (vb.to(torch.float8_e4m3fn), "fp8e4m3")):
        out = attention_direct(qi, qs, ki, ks, vtest, 1024, 4096)
        ref = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), vb.transpose(1, 2)).transpose(1, 2)
        err = ((out.float() - ref.float()).abs().max() / ref.float().abs().max()).item()
        print(f"V={tag}: finite={torch.isfinite(out).all().item()} relerr={err*100:.3f}%")
