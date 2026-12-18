"""Loader for minimax_h3_video_vae_int8_convrot.safetensors (the CORRECT comfy
video VAE — 36 ViT layers, diffusers-native-ish naming; distinct from the
structurally lossy sol_vae which is rejected).

Mapping (validated empirically against the official decoder, see docs/02):
- decoder.x_embedder -> decoder.proj_in
- attn.to_qkv fused rows [q;k;v] -> split to_q/to_k/to_v, int8 convrot dequant
- attn.to_out -> attn.to_out.0
- ff.w1 -> ff.net.0.proj with swiglu half swap (comfy rows [gate; value],
  diffusers SwiGLU wants [value; gate]); ff.w2 -> ff.net.2
- mask_token: diffusers decoder uses a zeros cls token (official checkpoint
  has no such weight either) -> unused
- encoder convs / quant convs / norms / scales: direct names
"""
from __future__ import annotations

import torch
import torch.nn as nn
from safetensors import safe_open

from .convrot import dequant_unrotate
from .paths import resolve_paths
import json
import os

COMFY_VIDEO_VAE_INT8 = str(resolve_paths().video_vae_int8)


def _dq(cf, key, device, dtype):
    w = dequant_unrotate(cf.get_tensor(key), cf.get_tensor(key[:-len('.weight')] + '.weight_scale'))
    return w.to(dtype).to(device)


def load_video_vae_int8(path: str | None = None, device=torch.device('cuda'),
                        dtype=torch.float16, swiglu_swap: bool = True,
                        config_path: str | None = None):
    from diffusers import AutoencoderKLMiniMaxH3
    paths = resolve_paths()
    if path is None:
        path = str(paths.require(video_vae_int8=True, video_vae_config=True).video_vae_int8)
    if config_path is None:
        config_path = str(paths.video_vae_config)
    cfg = json.load(open(config_path))
    cfg.pop('_class_name', None)
    cfg.pop('_diffusers_version', None)
    with torch.device('meta'):
        vae = AutoencoderKLMiniMaxH3(**cfg)

    device = torch.device(device)
    state = {}
    with safe_open(path, framework='pt', device=str(device)) as cf:
        keys = set(cf.keys())

        def get(k):
            return cf.get_tensor(k)

        used = set()

        def put(dst, tensor):
            state[dst] = tensor.contiguous()

        n_layers = cfg['decoder_num_layers']
        for k in sorted(keys):
            if k.endswith(('.comfy_quant', '.weight_scale')):
                continue
            if '.transformer_blocks.' in k:
                continue  # per-block below
            if k == 'decoder.mask_token':
                used.add(k)
                continue  # diffusers uses zeros cls token; see module docstring
            # direct names otherwise, with the single x_embedder rename
            dst = k.replace('decoder.x_embedder.', 'decoder.proj_in.')
            # encoder uses old-style comfy names -> diffusers hierarchy
            import re as _re
            m = _re.match(r'encoder\.down\.(\d+)\.block\.(\d+)\.(conv1|conv2|norm1|norm2|nin_shortcut)\.', dst)
            if m:
                b, r, part = m.groups()
                part = 'conv_shortcut' if part == 'nin_shortcut' else part
                leaf = dst.rsplit('.', 1)[1]
                dst = f'encoder.down_blocks.{b}.resnets.{r}.{part}.{leaf}'
            else:
                m2 = _re.match(r'encoder\.down\.(\d+)\.downsample\.conv\.', dst)
                if m2:
                    leaf = dst.rsplit('.', 1)[1]
                    dst = f'encoder.down_blocks.{m2.group(1)}.downsamplers.0.conv.{leaf}'
            if k.endswith('.weight') and cf.get_slice(k).get_dtype() == 'I8':
                put(dst, _dq(cf, k, device, dtype))
            else:
                t = get(k)
                put(dst, t.to(dtype).to(device) if t.is_floating_point() else t.to(device))
            used.add(k)

        for i in range(n_layers):
            p = f'decoder.transformer_blocks.{i}.'
            dp = p  # same prefix in diffusers
            qw = _dq(cf, p + 'attn.to_qkv.weight', device, dtype)
            qb = get(p + 'attn.to_qkv.bias').to(dtype).to(device)
            # comfy qkv rows are PER-HEAD interleaved [q(64) k(64) v(64)] x32
            # heads (verified in comfy/ldm/minimax/vae.py: view(B,L,-1,3*dim)
            # + chunk on last dim) — deinterleave, do NOT split in thirds.
            heads = 32
            per = qw.shape[0] // heads  # 192
            dh = per // 3
            qwr = qw.reshape(heads, per, qw.shape[1])
            qbr = qb.reshape(heads, per)
            for j, part in enumerate(('to_q', 'to_k', 'to_v')):
                put(dp + f'attn.{part}.weight',
                    qwr[:, j * dh:(j + 1) * dh].reshape(heads * dh, qw.shape[1]))
                put(dp + f'attn.{part}.bias',
                    qbr[:, j * dh:(j + 1) * dh].reshape(heads * dh))
            used.update((p + 'attn.to_qkv.weight', p + 'attn.to_qkv.bias'))
            put(dp + 'attn.to_out.0.weight', _dq(cf, p + 'attn.to_out.weight', device, dtype))
            put(dp + 'attn.to_out.0.bias', get(p + 'attn.to_out.bias').to(dtype).to(device))
            used.update((p + 'attn.to_out.weight', p + 'attn.to_out.bias'))
            w1 = _dq(cf, p + 'ff.w1.weight', device, dtype)
            b1 = get(p + 'ff.w1.bias').to(dtype).to(device)
            half = w1.shape[0] // 2
            if swiglu_swap:
                w1 = torch.cat((w1[half:], w1[:half]), 0)
                b1 = torch.cat((b1[half:], b1[:half]), 0)
            put(dp + 'ff.net.0.proj.weight', w1)
            put(dp + 'ff.net.0.proj.bias', b1)
            used.update((p + 'ff.w1.weight', p + 'ff.w1.bias'))
            put(dp + 'ff.net.2.weight', _dq(cf, p + 'ff.w2.weight', device, dtype))
            put(dp + 'ff.net.2.bias', get(p + 'ff.w2.bias').to(dtype).to(device))
            used.update((p + 'ff.w2.weight', p + 'ff.w2.bias'))
            for name in ('norm1.weight', 'norm2.weight', 'scale1', 'scale2'):
                put(dp + name, get(p + name).to(dtype).to(device))
                used.add(p + name)

        unused = sorted(k for k in keys if k not in used and not k.endswith(('.comfy_quant', '.weight_scale')))

    missing = []
    for name, param in list(vae.named_parameters()) + list(vae.named_buffers()):
        if name in state:
            _replace(vae, name, state[name])
        elif name.endswith('inv_freq'):
            pass  # rebuilt below
        else:
            missing.append(name)

    rope_dim = int(cfg['decoder_attention_head_dim'] * cfg['decoder_rope_dim_ratio'])
    theta = cfg['decoder_rope_theta']
    inv = 1.0 / theta ** torch.arange(0, 1, 2 * 3 / rope_dim, dtype=torch.float32)
    for mod in vae.modules():
        if hasattr(mod, 'inv_freq') and getattr(mod.inv_freq, 'is_meta', False):
            assert mod.inv_freq.shape == inv.shape
            mod.inv_freq = inv.to(device)

    vae = vae.eval().requires_grad_(False)
    print(f'int8 video vae loaded: {len(state)} tensors, vram {torch.cuda.memory_allocated() / 1e9:.2f} GB')
    if missing:
        print('MISSING:', missing[:8])
    if unused:
        print('unused:', unused[:8])
    return vae


def _replace(model, name, tensor):
    parts = name.split('.')
    mod = model
    for part in parts[:-1]:
        mod = mod[int(part)] if part.isdigit() else getattr(mod, part)
    leaf = parts[-1]
    if leaf in mod._parameters:
        mod._parameters[leaf] = nn.Parameter(tensor, requires_grad=False)
    elif leaf in mod._buffers:
        mod._buffers[leaf] = tensor
    else:
        setattr(mod, leaf, tensor)
