"""Loader for ComfyUI-format Realita checkpoints.

DiT: int8 convrot dequant+unrotate, curve-form adaLN, fused qkv / swiglu fc1.
Conversion semantics verified 2026-12-14 (docs/01-comfyui-model-reuse-analysis.md).
"""
from __future__ import annotations

import torch
from safetensors import safe_open

from .convrot import dequant_unrotate

COMFY_DIT = r'C:\ComfyUI_Data\models\diffusion_models\minimax_h3_sensenova_realita_v1_pruned_int8_convrot.safetensors'


def _dequant_maybe_convrot(f, key: str, device) -> torch.Tensor:
    """Load a weight, dequantizing int8+convrot when present."""
    w = f.get_tensor(key)
    stem = key[:-len('.weight')] if key.endswith('.weight') else key
    scale_key = stem + '.weight_scale'
    if w.dtype == torch.int8 and scale_key in f.keys():
        scale = f.get_tensor(scale_key)
        return dequant_unrotate(w.to(device), scale.to(device))
    return w


def load_comfy_block(path: str, idx: int, device=torch.device('cuda'),
                     out_dtype=torch.float32) -> dict[str, torch.Tensor]:
    """Convert one transformer block from the comfy checkpoint.

    Returns keys matching realita_nvfp4.dit.DiTBlock/H3Attention/H3MLP:
    norm1_weight, norm2_weight, qkv_proj.weight, out_proj.weight,
    q_norm.weight, k_norm.weight, fc1.weight, fc2.weight,
    adaln_proj.linear.weight/bias (narrow [96768, 8] curve form).
    """
    out = {}
    with safe_open(path, framework='pt') as f:
        p = f'blocks.{idx}.'
        for name, ck in [
            ('norm1_weight', p + 'norm1.weight'),
            ('norm2_weight', p + 'norm2.weight'),
            ('q_norm.weight', p + 'attn.q_norm.weight'),
            ('k_norm.weight', p + 'attn.k_norm.weight'),
        ]:
            out[name] = f.get_tensor(ck).to(device, out_dtype)
        for name, ck in [
            ('qkv_proj.weight', p + 'attn.qkv_proj.weight'),
            ('out_proj.weight', p + 'attn.out_proj.weight'),
            ('fc1.weight', p + 'mlp.fc1.weight'),
            ('fc2.weight', p + 'mlp.fc2.weight'),
        ]:
            out[name] = _dequant_maybe_convrot(f, ck, device).to(out_dtype)
        out['adaln_proj.linear.weight'] = f.get_tensor(p + 'adaln_proj.linear.weight').to(device, out_dtype)
        out['adaln_proj.linear.bias'] = f.get_tensor(p + 'adaln_proj.linear.bias').to(device, out_dtype)
    return out


def load_curve_table(path: str, device=torch.device('cuda')) -> torch.Tensor:
    with safe_open(path, framework='pt') as f:
        return f.get_tensor('adaln_t_table').to(device)


def load_official_block(shard_path: str, idx: int, device=torch.device('cuda'),
                        out_dtype=torch.float32) -> dict[str, torch.Tensor]:
    """Load one block from an official diffusers-format shard, restructured
    into the same fused keys as load_comfy_block for parity testing."""
    out = {}
    with safe_open(shard_path, framework='pt') as f:
        p = f'transformer_blocks.{idx}.'
        q = f.get_tensor(p + 'attn.to_q.weight')
        k = f.get_tensor(p + 'attn.to_k.weight')
        v = f.get_tensor(p + 'attn.to_v.weight')
        out['qkv_proj.weight'] = torch.cat([q, k, v], dim=0).to(device, out_dtype)
        out['out_proj.weight'] = f.get_tensor(p + 'attn.to_out.0.weight').to(device, out_dtype)
        # diffusers ff.net.0.proj rows are [hidden; gate]; comfy fc1 is [gate; up].
        # reorder into comfy [gate; up] so one forward implementation serves both.
        ff0 = f.get_tensor(p + 'ff.net.0.proj.weight')
        half = ff0.shape[0] // 2
        out['fc1.weight'] = torch.cat([ff0[half:], ff0[:half]], dim=0).to(device, out_dtype)
        out['fc2.weight'] = f.get_tensor(p + 'ff.net.2.weight').to(device, out_dtype)
        out['norm1_weight'] = f.get_tensor(p + 'norm1.weight').to(device, out_dtype)
        out['norm2_weight'] = f.get_tensor(p + 'norm2.weight').to(device, out_dtype)
        out['q_norm.weight'] = f.get_tensor(p + 'attn.norm_q.weight').to(device, out_dtype)
        out['k_norm.weight'] = f.get_tensor(p + 'attn.norm_k.weight').to(device, out_dtype)
        out['adaln_proj.linear.weight'] = f.get_tensor(p + 'adaln_proj.linear.weight').to(device, out_dtype)
        out['adaln_proj.linear.bias'] = f.get_tensor(p + 'adaln_proj.linear.bias').to(device, out_dtype)
    return out


def load_official_time_embedder(shard_path: str, device=torch.device('cuda')) -> dict[str, torch.Tensor]:
    out = {}
    with safe_open(shard_path, framework='pt') as f:
        for k in ('linear_1.weight', 'linear_1.bias', 'linear_2.weight', 'linear_2.bias'):
            out[k] = f.get_tensor('time_embedder.' + k).to(device)
    return out
