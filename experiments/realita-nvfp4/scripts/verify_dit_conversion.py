# Verify ComfyUI convrot-int8 DiT against official bf16 shard 1.
# Tests: key mapping exactness (unquantized tensors), qkv/fc1 fusion order,
# convrot unrotation correctness. Self-discriminating: wrong transform -> ~100% error.
import sys
import numpy as np
import torch
from safetensors import safe_open

COMFY = r'C:\ComfyUI_Data\models\diffusion_models\minimax_h3_sensenova_realita_v1_pruned_int8_convrot.safetensors'


def hadamard4(variant):
    if variant == 'sylvester':
        return torch.tensor([
            [1, 1, 1, 1],
            [1, -1, 1, -1],
            [1, 1, -1, -1],
            [1, -1, -1, 1],
        ], dtype=torch.float64) / 2.0
    # skew variant seen in tela convrot.cuh butterfly
    return torch.tensor([
        [1, 1, 1, -1],
        [1, 1, -1, 1],
        [1, -1, 1, 1],
        [-1, 1, 1, 1],
    ], dtype=torch.float64) / 2.0


def kron4(m):
    out = m
    for _ in range(3):
        out = torch.kron(out, m)
    return out  # 256x256


def dequant_rows(w_i8, scale):
    return w_i8.to(torch.float64) * scale.to(torch.float64)


def unrotate(w, kmat, group=256):
    # w: [out, in] float64; rotate input side per 256-group: W @ K per group
    out_dim, in_dim = w.shape
    assert in_dim % group == 0, f'in_dim {in_dim} not divisible by {group}'
    w = w.reshape(out_dim, in_dim // group, group)
    return torch.einsum('ogk,kl->ogl', w, kmat).reshape(out_dim, in_dim)


def relerr(a, b):
    a = a.to(torch.float64)
    b = b.to(torch.float64)
    denom = b.norm().item()
    if denom == 0:
        return float('nan')
    return ((a - b).norm() / b.norm()).item()


def main(official_shard):
    cf = safe_open(COMFY, framework='pt')
    of = safe_open(official_shard, framework='pt')
    results = []

    def report(name, err, threshold, exact=False):
        ok = err < threshold
        results.append((name, err, ok))
        print(f'{"PASS" if ok else "FAIL"}  {name}: relerr={err:.6g} (threshold {threshold})')

    # ---- 1. unquantized exact-match keys: validates key mapping direction ----
    print('== unquantized key-mapping tests (expect ~exact) ==')
    pairs = [
        ('video_patch_proj.weight', 'proj_in.weight'),
        ('video_patch_proj.bias', 'proj_in.bias'),
        ('audio_patch_proj.weight', 'audio_proj_in.weight'),
        ('condition_proj.weight', 'context_embedder.weight'),
        ('condition_proj.bias', 'context_embedder.bias'),
        ('blocks.0.norm1.weight', 'transformer_blocks.0.norm1.weight'),
        ('blocks.0.norm2.weight', 'transformer_blocks.0.norm2.weight'),
    ]
    for ck, ok_ in pairs:
        if ck not in cf.keys() or ok_ not in of.keys():
            print(f'SKIP {ck} vs {ok_} (missing)')
            continue
        a = cf.get_tensor(ck).to(torch.float64)
        b = of.get_tensor(ok_).to(torch.float64)
        if a.shape != b.shape:
            print(f'FAIL {ck} shape {tuple(a.shape)} vs {ok_} {tuple(b.shape)}')
            results.append((ck, float('inf'), False))
            continue
        report(f'{ck} == {ok_}', relerr(a, b), 1e-3)

    # ---- 2. int8 quantized keys: convrot unrotation + fusion order ----
    print('== int8 convrot tests (expect small but nonzero: int8 noise) ==')
    k4s = kron4(hadamard4('sylvester'))
    k4k = kron4(hadamard4('skew'))

    def load_dequant(stem):
        w = cf.get_tensor(stem + '.weight')
        s = cf.get_tensor(stem + '.weight_scale')
        return dequant_rows(w, s)

    # test fusion order on blocks.0 qkv: rows [0:7168]=q [7168:14336]=k [14336:21504]=v
    dq = load_dequant('blocks.0.attn.qkv_proj')
    otq = of.get_tensor('transformer_blocks.0.attn.to_q.weight').to(torch.float64)
    print('official to_q shape:', tuple(otq.shape), 'comfy qkv dequant shape:', tuple(dq.shape))

    inner = otq.shape[0]  # 7168 expected
    print('-- transform discrimination on q rows (no-rot / sylvester / skew):')
    for label, mat in [('norot', None), ('sylvester', k4s), ('skew', k4k)]:
        w = dq if mat is None else unrotate(dq, mat)
        err = relerr(w[:inner], otq)
        print(f'   {label}: relerr={err:.6g}')

    # pick best on q, then verify all submatrices with it
    best = min(
        [('norot', None), ('sylvester', k4s), ('skew', k4k)],
        key=lambda t: relerr((dq if t[1] is None else unrotate(dq, t[1]))[:inner], otq),
    )
    print('best transform:', best[0])
    mat = best[1]

    def rot(w):
        return w if mat is None else unrotate(w, mat)

    qkv = rot(dq)
    report('qkv rows[0:7168] == to_q', relerr(qkv[:inner], otq), 0.05)
    report('qkv rows[7168:14336] == to_k', relerr(qkv[inner:2 * inner], of.get_tensor('transformer_blocks.0.attn.to_k.weight')), 0.05)
    report('qkv rows[14336:21504] == to_v', relerr(qkv[2 * inner:3 * inner], of.get_tensor('transformer_blocks.0.attn.to_v.weight')), 0.05)

    outd = rot(load_dequant('blocks.0.attn.out_proj'))
    report('out_proj == to_out.0', relerr(outd, of.get_tensor('transformer_blocks.0.attn.to_out.0.weight')), 0.05)

    fc1 = rot(load_dequant('blocks.0.mlp.fc1'))
    ff0 = of.get_tensor('transformer_blocks.0.ff.net.0.proj.weight').to(torch.float64)
    print('ff.net.0.proj shape:', tuple(ff0.shape), 'comfy fc1 shape:', tuple(fc1.shape))
    report('fc1 == ff.net.0.proj (same row order)', relerr(fc1, ff0), 0.05)
    # alternative: swapped halves
    half = fc1.shape[0] // 2
    swapped = torch.cat([fc1[half:], fc1[:half]], dim=0)
    report('fc1 halves-swapped == ff.net.0.proj', relerr(swapped, ff0), 0.05)

    fc2 = rot(load_dequant('blocks.0.mlp.fc2'))
    report('fc2 == ff.net.2', relerr(fc2, of.get_tensor('transformer_blocks.0.ff.net.2.weight')), 0.05)

    print()
    npass = sum(1 for _, _, ok in results if ok)
    print(f'{npass}/{len(results)} checks passed')
    return 0 if npass == len(results) else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1]))
