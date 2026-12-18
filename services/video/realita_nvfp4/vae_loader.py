"""ComfyUI VAE loaders — key remapping + int8 convrot dequant.

Video VAE (sol): encoder convs fp16 direct; pure-ViT decoder with 24 blocks
(comfy) vs 36 in official config — architectural deviation of the comfy file,
decode quality must be validated against the official VAE (download in
checkpoints/official-assets/vae). int8 convrot weights are dequantized and
unrotated once at load (VAE is small — no need for the runtime convrot path).

Key traps encoded here:
- qkv fused rows [q;k;v] -> split into diffusers to_q/to_k/to_v
- swiglu: comfy ff.w1 rows are [gate; value]; diffusers SwiGLU wants
  [value; gate] (first half value, second gate) -> SWAP halves, bias too
- attn.to_out -> attn.to_out.0; ff.w1 -> ff.net.0.proj; ff.w2 -> ff.net.2
- encoder.down.N.block.M -> encoder.down_blocks.N.resnets.M;
  nin_shortcut -> conv_shortcut; downsample.conv -> downsamplers.0.conv
- decoder.x_embedder -> decoder.proj_in
- latents_mean/std live in config, not weights
"""
from __future__ import annotations

import json
import re

import torch
import torch.nn as nn
from safetensors import safe_open

from .convrot import dequant_unrotate
from .paths import REPO_ROOT

COMFY_VIDEO_VAE = r'C:\ComfyUI_Data\models\vae\minimax_h3_sol_vae_int8_convrot.safetensors'
COMFY_AUDIO_VAE = r'C:\ComfyUI_Data\models\vae\minimax_h3_audio_vae_fp32.safetensors'
VAE_CONFIG = str(REPO_ROOT / "refs" / "vae__config.json")
AUDIO_VAE_CONFIG = str(REPO_ROOT / "refs" / "audio_vae__config.json")


def _dequant_convrot(cf, key: str, device) -> torch.Tensor:
    """int8 weight + fp32 row scale -> unrotated fp16 weight."""
    w = dequant_unrotate(cf.get_tensor(key), cf.get_tensor(key[:-len('.weight')] + '.weight_scale'))
    return w.to(torch.float16).to(device)


def load_video_vae(path: str = COMFY_VIDEO_VAE, device=torch.device('cuda'),
                   num_layers: int = 24):
    from diffusers import AutoencoderKLMiniMaxH3
    cfg = json.load(open(VAE_CONFIG))
    cfg.pop('_class_name', None)
    cfg.pop('_diffusers_version', None)
    cfg['decoder_num_layers'] = num_layers  # comfy file has 24, official 36
    with torch.device('meta'):
        vae = AutoencoderKLMiniMaxH3(**cfg)

    state = {}
    with safe_open(path, framework='pt') as cf:
        keys = set(cf.keys())

        def get(k):
            return cf.get_tensor(k)

        used = set()

        def put(dst, tensor):
            state[dst] = tensor
            return tensor

        for k in sorted(keys):
            if k.endswith('.comfy_quant') or k.endswith('.weight_scale'):
                continue
            if k in ('latents_mean', 'latents_std'):
                used.add(k)
                continue  # config values, verified bit-identical in M1
            if k.endswith('.weight'):
                base, suffix, is_w = k[:-len('.weight')], '.weight', True
            elif k.endswith('.bias'):
                base, suffix, is_w = k[:-len('.bias')], '.bias', False
            else:
                base, suffix, is_w = k, '', False  # e.g. register_tokens
            t = None
            dst = None
            if base in ('quant_conv', 'post_quant_conv'):
                dst = base + suffix

            # --- encoder conv mapping ---
            m = re.match(r'encoder\.down\.(\d+)\.block\.(\d+)\.(conv1|conv2|norm1|norm2|nin_shortcut)$', base)
            if m:
                b, r, part = m.groups()
                part = 'conv_shortcut' if part == 'nin_shortcut' else part
                dst = f'encoder.down_blocks.{b}.resnets.{r}.{part}{suffix}'
            elif re.match(r'encoder\.down\.\d+\.downsample\.conv$', base):
                b = re.match(r'encoder\.down\.(\d+)', base).group(1)
                dst = f'encoder.down_blocks.{b}.downsamplers.0.conv{suffix}'
            elif base.startswith('encoder.'):
                dst = base + suffix  # conv_in/conv_out/norm_out map directly

            # --- ViT decoder mapping ---
            if base.startswith('decoder.blocks.'):
                continue  # handled below per block
            elif base == 'decoder.x_embedder':
                dst = 'decoder.proj_in' + suffix
            elif base.startswith('decoder.'):
                dst = base + suffix  # norm_out/proj_out/register_tokens direct

            if dst is not None:
                if is_w and cf.get_slice(k).get_dtype() == 'I8':
                    t = _dequant_convrot(cf, k, device)
                else:
                    t = get(k).to(device)
                put(dst, t)
                used.add(k)

        # --- per-block ViT decoder weights (int8 convrot) ---
        for i in range(num_layers):
            p = f'decoder.blocks.{i}.'
            dp = f'decoder.transformer_blocks.{i}.'
            # qkv split (rows [q;k;v]) — weight int8 convrot, bias fp16
            qw = _dequant_convrot(cf, p + 'attn.to_qkv.weight', device)
            qb = get(p + 'attn.to_qkv.bias').to(device)
            third = qw.shape[0] // 3
            for j, part in enumerate(('to_q', 'to_k', 'to_v')):
                put(dp + f'attn.{part}.weight', qw[j * third:(j + 1) * third].contiguous())
                put(dp + f'attn.{part}.bias', qb[j * third:(j + 1) * third].contiguous())
            used.add(p + 'attn.to_qkv.weight')
            used.add(p + 'attn.to_qkv.bias')
            put(dp + 'attn.to_out.0.weight', _dequant_convrot(cf, p + 'attn.to_out.weight', device))
            put(dp + 'attn.to_out.0.bias', get(p + 'attn.to_out.bias').to(device))
            used.update((p + 'attn.to_out.weight', p + 'attn.to_out.bias'))
            # swiglu: comfy rows [gate; value] -> diffusers [value; gate]
            w1 = _dequant_convrot(cf, p + 'ff.w1.weight', device)
            b1 = get(p + 'ff.w1.bias').to(device)
            half = w1.shape[0] // 2
            put(dp + 'ff.net.0.proj.weight', torch.cat((w1[half:], w1[:half]), 0).contiguous())
            put(dp + 'ff.net.0.proj.bias', torch.cat((b1[half:], b1[:half]), 0).contiguous())
            used.update((p + 'ff.w1.weight', p + 'ff.w1.bias'))
            put(dp + 'ff.net.2.weight', _dequant_convrot(cf, p + 'ff.w2.weight', device))
            put(dp + 'ff.net.2.bias', get(p + 'ff.w2.bias').to(device))
            used.update((p + 'ff.w2.weight', p + 'ff.w2.bias'))
            for name in ('norm1.weight', 'norm2.weight', 'scale1', 'scale2'):
                put(dp + name, get(p + name).to(device))
                used.add(p + name)

        unused = sorted(k for k in keys if k not in used
                        and not k.endswith('.comfy_quant') and not k.endswith('.weight_scale'))

    # materialize into the meta model
    missing = []
    for name, param in list(vae.named_parameters()) + list(vae.named_buffers()):
        if name in state:
            _replace_tensor(vae, name, state[name])
        elif name.endswith('inv_freq'):
            continue  # recomputed below
        elif name not in state:
            missing.append(name)

    # rebuild rope inv_freq on device (meta buffers). Exact upstream formula:
    # dim = int(attention_head_dim * rope_dim_ratio); step = 2*num_axes/dim
    rope_dim = int(cfg['decoder_attention_head_dim'] * cfg['decoder_rope_dim_ratio'])
    theta = cfg['decoder_rope_theta']
    inv = 1.0 / theta ** torch.arange(0, 1, 2 * 3 / rope_dim, dtype=torch.float32)
    for modname, mod in vae.named_modules():
        if hasattr(mod, 'inv_freq') and getattr(mod.inv_freq, 'is_meta', False):
            assert mod.inv_freq.shape == inv.shape, (mod.inv_freq.shape, inv.shape)
            mod.inv_freq = inv.to(device)

    vae = vae.eval().requires_grad_(False)
    print(f'video vae loaded: {len(state)} tensors, vram {torch.cuda.memory_allocated() / 1e9:.2f} GB')
    if missing:
        print('MISSING (left meta):', missing[:10], '...' if len(missing) > 10 else '')
    if unused:
        print('unused comfy keys:', unused[:10], '...' if len(unused) > 10 else '')
    return vae


def _replace_tensor(model, name: str, tensor: torch.Tensor):
    parts = name.split('.')
    mod = model
    for part in parts[:-1]:
        mod = getattr(mod, part) if not part.isdigit() else mod[int(part)]
    leaf = parts[-1]
    if leaf in mod._parameters:
        mod._parameters[leaf] = nn.Parameter(tensor, requires_grad=False)
    elif leaf in mod._buffers:
        mod._buffers[leaf] = tensor
    else:
        object.__setattr__(mod, leaf, tensor) if not hasattr(mod, leaf) else setattr(mod, leaf, tensor)
