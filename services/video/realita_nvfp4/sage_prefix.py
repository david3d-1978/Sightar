"""One quantized prefix per DiT layer, valid within a noisy chunk only."""
import torch
import triton
import triton.language as tl


@triton.jit
def _anchor(K, OUT, N, H: tl.constexpr):
    head = tl.program_id(0)
    i = tl.arange(0, 16)
    d = tl.arange(0, 128)
    rows = i * (N - 1) // 8
    ptr = K + head * 128 + d
    x = tl.load(ptr[None, :] + rows[:, None] * (H * 128),
                i[:, None] < 9, 0.).to(tl.float32)
    delta = 9. * x - tl.sum(x, 0)[None, :]
    distances = tl.where(i < 9, tl.sum(delta * delta, 1), float('inf'))
    row = tl.argmin(distances, 0) * (N - 1) // 8
    a = tl.load(ptr + row * (H * 128)).to(tl.float32)
    residual = tl.where(i[:, None] < 9, x - a[None, :], 0.)
    good = (tl.sum(residual * residual) < tl.sum(x * x)) & (
        tl.max(tl.abs(residual)) <= 1.125 * tl.max(tl.abs(x)))
    tl.store(OUT + head * 128 + d, tl.where(good, a, 0.))


@triton.jit(do_not_specialize=['PAD'])
def _vscale(V, SCALE, PAD, H: tl.constexpr, TILE: tl.constexpr):
    c = tl.program_id(0)
    i = tl.arange(0, TILE)
    x = tl.load(V + c * PAD + i, i < PAD, 0.).to(tl.float32)
    # The native FP8 kernel targets 2.25 rather than the INT8 limit of 127.
    scale = tl.maximum(tl.max(tl.abs(x), 0) * (1.12 / 2.25), 1.e-12)
    tl.store(SCALE + (c % H) * 128 + c // H, scale)


@triton.jit(do_not_specialize=['PAD', 'TAIL', 'OFFSET'])
def _quant_tail(V, SCALE, OUT, PAD, TAIL, OFFSET, H: tl.constexpr):
    # Input already has the wheel's 16-row permutation and zero padding.
    c = tl.program_id(0)
    i = tl.program_id(1) * 256 + tl.arange(0, 256)
    scale = tl.load(SCALE + (c % H) * 128 + c // H)
    v = tl.load(V + c * TAIL + i, i < TAIL, 0.).to(tl.float32)
    tl.store(OUT + c * PAD + OFFSET + i, (v / scale).to(tl.float8e4nv), i < TAIL)


class PrefixBank:
    def __init__(self, blocks, capacity, heads, device, *, frozen_mean=False):
        self.h = heads
        self.frozen_mean = frozen_mean
        # A flat span per layer allows contiguous views even for short chunks.
        opts = dict(device=device)
        self.k = torch.empty((blocks, capacity, heads, 128), dtype=torch.int8, **opts)
        self.v = torch.empty((blocks, capacity*heads*128), dtype=torch.float8_e4m3fn, **opts)
        self.ks = torch.empty((blocks, heads * (capacity // 64)), dtype=torch.float32, **opts)
        self.vs = torch.empty((blocks, 1, heads, 128), dtype=torch.float32, **opts)
        self.center = torch.empty((blocks, 1, heads, 128), dtype=torch.bfloat16, **opts)

    def attention(self, layer, q, k, vt, offset):
        from sageattention import core
        from sageattention.quant import _fused
        n = offset + k.size(1)
        pad = offset + vt.size(-1)
        h = self.h
        ki = self.k[layer:layer+1, :n]
        ks = self.ks[layer, :h*(pad//64)].view(1, h, -1)
        vf = self.v[layer, :pad*h*128].view(1, 128, h, pad)
        vs = self.vs[layer]
        center = self.center[layer]
        if not offset and self.frozen_mean:
            # Ablation: preserve the wheel's first-step quantization exactly.
            center.copy_(k.mean(1))
            _fused.scale_fuse_quant_cuda(vt, vf, vs, n, 2.25, 0)
        else:
            if not offset:
                _anchor[(h,)](k, center, n, h)
                _vscale[(128*h,)](vt, vs, pad, h, triton.next_power_of_2(pad))
            _quant_tail[(128*h, triton.cdiv(pad-offset, 256))](
                vt, vs, vf, pad, pad-offset, offset, h)
        qi = torch.empty(q.shape, dtype=torch.int8, device=q.device)
        qs = torch.empty((1, h, triton.cdiv(q.size(1), 128)*4),
                         dtype=torch.float32, device=q.device)
        _fused.quant_per_warp_int8_cuda(q, qi, qs, 128, 32, 0)
        tail_scales = torch.empty((1, h, (pad-offset)//64), dtype=torch.float32,
                                  device=q.device) if offset else ks
        _fused.quant_per_block_int8_fuse_sub_mean_cuda(
            k, center, ki[:, offset:], tail_scales, 64, 0)
        if offset:
            ks[:, :, offset//64:].copy_(tail_scales)
        out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
        core._qattn_sm89.qk_int8_sv_f8_accum_f16_fuse_v_scale_attn_inst_buf(
            qi, ki, vf, out, qs, ks, vs, 0, 0, 2, 128**-0.5, 0)
        return out
