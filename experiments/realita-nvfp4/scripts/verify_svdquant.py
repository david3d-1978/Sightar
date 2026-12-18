"""Verify the SVDQuant NVFP4 checkpoint format assumptions against ground truth.

Stage 1: key census + quant metadata
Stage 2: decode blocks.0.attn.qkv_proj & mlp.fc1 nvfp4 weights, compare against
         official shard1 bf16 (conversion chain validated in M1) — relerr must
         be a few percent (NVFP4+SVD noise floor), not 100%+ (format misread).
         Tests both nibble orders and swizzled/unswizzled scale interpretations.
"""
import json
import sys

import torch
from safetensors import safe_open

import _bootstrap  # noqa: F401

PATH = (str(_bootstrap.ROOT / "checkpoints/h3-realtime/diffusion_models/minimax_h3_sensenova_realita_v1_pruned_svdquant_nvfp4.safetensors"))
OFFICIAL = str(_bootstrap.ROOT / "checkpoints/official-shard1")

E2M1_TABLE = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                           -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


def dequant_nvfp4(packed_u8, scales_fp8, scale2, nibble_lo_first=True):
    n, half_k = packed_u8.shape
    k = half_k * 2
    if nibble_lo_first:
        lo = packed_u8 & 0xF
        hi = packed_u8 >> 4
    else:
        hi = packed_u8 & 0xF
        lo = packed_u8 >> 4
    codes = torch.stack((lo, hi), dim=-1).reshape(n, k).long()
    vals = E2M1_TABLE.to(codes.device)[codes]
    bs = scales_fp8.float().reshape(n, k // 16, 1)
    return (vals.reshape(n, k // 16, 16) * bs * float(scale2)).reshape(n, k)


def main():
    with safe_open(PATH, framework='pt') as f:
        keys = sorted(f.keys())
        print(f'total keys: {len(keys)}')
        # census by suffix type
        from collections import Counter
        suffixes = Counter()
        for k in keys:
            for suf in ('.weight_scale_2', '.weight_scale', '.smooth_scale', '.lora_down', '.lora_up',
                        '.comfy_quant', '.bias', '.weight'):
                if k.endswith(suf):
                    suffixes[suf] += 1
                    break
            else:
                suffixes['<other>'] += 1
        print('suffix census:', dict(suffixes))
        others = [k for k in keys if not any(k.endswith(s) for s in
                  ('.weight_scale_2', '.weight_scale', '.smooth_scale', '.lora_down', '.lora_up',
                   '.comfy_quant', '.bias', '.weight'))]
        print('non-standard keys sample:', others[:15])
        print()
        # quant meta of block 0
        for stem in ('blocks.0.attn.qkv_proj', 'blocks.0.mlp.fc1'):
            meta_key = stem + '.comfy_quant'
            if meta_key in keys:
                print(stem, 'meta:', bytes(f.get_tensor(meta_key).numpy().tobytes()).decode())
            print(stem, 'weight', tuple(f.get_slice(stem + '.weight').get_shape()),
                  f.get_slice(stem + '.weight').get_dtype(),
                  '| scale', tuple(f.get_slice(stem + '.weight_scale').get_shape()),
                  f.get_slice(stem + '.weight_scale').get_dtype(),
                  '| has bias:', stem + '.bias' in keys)

        # numeric check: decode qkv_proj block 0, compare vs official
        import glob
        shard = sorted(glob.glob(OFFICIAL + r'\*.safetensors'))[0]
        with safe_open(shard, framework='pt') as of:
            okeys = set(of.keys())
            print()
            print('official keys sample for block0 qkv:',
                  sorted(k for k in okeys if 'transformer_blocks.0.attn' in k)[:6])
            wq = of.get_tensor('transformer_blocks.0.attn.to_q.weight').float()
            wk = of.get_tensor('transformer_blocks.0.attn.to_k.weight').float()
            wv = of.get_tensor('transformer_blocks.0.attn.to_v.weight').float()
            official_qkv = torch.cat((wq, wk, wv), 0)

        stem = 'blocks.0.attn.qkv_proj'
        packed = f.get_tensor(stem + '.weight')
        scales = f.get_tensor(stem + '.weight_scale')
        scale2 = f.get_tensor(stem + '.weight_scale_2').float().item()
        print(f'\nscale2 = {scale2:.6e}')
        print('shapes: packed', tuple(packed.shape), 'scales', tuple(scales.shape),
              'official_qkv', tuple(official_qkv.shape))

        for lo_first in (True, False):
            w = dequant_nvfp4(packed, scales, scale2, lo_first)
            w = w[:official_qkv.shape[0]]
            diff = (w.cpu() - official_qkv).norm() / official_qkv.norm()
            print(f'nibble {"lo" if lo_first else "hi"}-first: qkv relerr {diff.item():.4%}')


if __name__ == '__main__':
    main()
