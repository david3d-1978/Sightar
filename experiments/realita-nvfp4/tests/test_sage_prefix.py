"""Check anchor selection and tail-only updates against a full fixed-scale repack."""
from pathlib import Path
import sys

import torch
from sageattention import core
from sageattention.quant import _fused

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from realita_nvfp4.sage_prefix import PrefixBank, _quant_tail


def permute(v):
    n, h = v.shape[1:3]
    vt = v.new_empty((1, 128, h, (n+63)//64*64))
    _fused.transpose_pad_permute_cuda(v, vt, 0)
    return vt


def check(bank, n):
    h = bank.h
    m = 1258
    p = n - m
    cut = p // 64 * 64

    def rand(length):
        return torch.randn(1, length, h, 128, device='cuda', dtype=torch.bfloat16)

    q, k, v = rand(m), rand(n), rand(n)
    k[:, :, ::2] += 3
    vt = permute(v)
    bank.attention(0, q, k, vt, 0)
    idx = torch.arange(9, device='cuda') * (n-1) // 8
    samples = k[0, idx].float().transpose(0, 1)
    nearest = (samples - samples.mean(1, keepdim=True)).square().sum(-1).argmin(1)
    anchor = samples[torch.arange(h, device='cuda'), nearest]
    residual = samples - anchor[:, None]
    good = ((residual.square().sum((1, 2)) < samples.square().sum((1, 2)))
            & (residual.abs().amax((1, 2)) <= 1.125 * samples.abs().amax((1, 2))))
    assert good.any() and not good.all()
    assert torch.equal(bank.center[0, 0].float(), anchor * good[:, None])
    torch.testing.assert_close(bank.vs[0], v.float().abs().amax(1) * (1.12/2.25))
    for _ in range(3):
        k[:, p:] = rand(m)
        v[:, p:] = rand(m)
        q = rand(m)
        hit = bank.attention(0, q, k[:, cut:], permute(v[:, cut:]), cut)
        # Preserve the first step's parameters, but rebuild every byte, even
        # in the immutable prefix. This isolates the effect of partial writes.
        qi, qs, ki, ks = core.per_warp_int8_cuda(
            q, k, bank.center[0][:, None], tensor_layout='NHD', BLKQ=128, WARPQ=32, BLKK=64)
        vt = permute(v)
        pad = vt.size(-1)
        vf = torch.empty_like(vt, dtype=torch.float8_e4m3fn)
        _quant_tail[(128*h, (pad+255)//256)](vt, bank.vs[0], vf, pad, pad, 0, h)
        assert torch.equal(ki, bank.k[:1, :n])
        assert torch.equal(ks.flatten(), bank.ks[0, :ks.numel()])
        assert torch.equal(vf.view(torch.uint8).flatten(), bank.v[0, :vf.numel()].view(torch.uint8))
        expected = torch.empty_like(q)
        core._qattn_sm89.qk_int8_sv_f8_accum_f16_fuse_v_scale_attn_inst_buf(
            qi, ki, vf, expected, qs, ks, bank.vs[0], 0, 0, 2, 128**-0.5, 0)
        assert torch.equal(hit, expected)
    print(f'{n} rows: fixed-parameter full repack and all three hits matched')


if __name__ == '__main__':
    torch.manual_seed(42)
    cache = PrefixBank(1, 5440, 56, 'cuda')
    for length in (2256, 5437):
        check(cache, length)
