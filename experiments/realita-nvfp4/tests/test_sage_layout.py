"""Compare the fused assembly and native Sage path on non-aligned KV lengths."""
from pathlib import Path
import sys

import torch
from sageattention import sageattn
from sageattention.quant import _fused

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from realita_nvfp4.sage_layout import assemble, attention, persist


def check(n, fp8):
    h, m = 56, 1258
    p = n - m
    pad = (n+63)//64*64

    def tensor(length):
        return torch.randn(1, length, h, 128, device='cuda', dtype=torch.bfloat16)

    q, k, v = tensor(3*m).view(1, m, 3, h, 128).unbind(2)
    scales = torch.rand(2, h, 128, device='cuda', dtype=torch.float16) * .03
    if fp8:
        a = torch.empty(2*p, h, 128, device='cuda', dtype=torch.float8_e4m3fn)
        _, pk, pv = tensor(3*p).view(1, p, 3, h, 128).unbind(2)
        pk[:, 0] = 500
        persist(pk, pv, a[:p], a[p:])
        expected = torch.cat((pk, pv), 1).clamp(-448, 448).to(a.dtype)
        assert torch.equal(a.view(torch.uint8), expected[0].view(torch.uint8))
        prefix = a.bfloat16()
    else:
        a = torch.randint(-127, 128, (2*p, h, 128), device='cuda', dtype=torch.int8)
        prefix = (a.view(2, p, h, 128).float() * scales[:, None].float()).bfloat16().flatten(0, 1)
    r = torch.arange(p, device='cuda', dtype=torch.int32)
    rows = torch.stack((r, r+p, torch.zeros_like(r), torch.ones_like(r)), 1)
    ko, vt = assemble(a, scales, rows, k, v, tensor(pad), tensor(pad))
    kr = torch.cat((prefix[:p][None], k), 1)
    vr = torch.cat((prefix[p:][None], v), 1)
    expected_v = torch.empty_like(vt)
    _fused.transpose_pad_permute_cuda(vr, expected_v, 0)
    assert torch.equal(ko, kr) and torch.equal(vt, expected_v)
    assert torch.equal(attention(q, ko, vt), sageattn(q, kr, vr, tensor_layout='NHD'))
    print(f'KV={n} fp8={fp8} passed')


if __name__ == '__main__':
    torch.manual_seed(42)
    for length in (2256, 5437):
        for storage in (False, True):
            check(length, storage)
