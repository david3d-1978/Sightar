"""Loader for the locraftapp/h3-realtime SVDQuant-r32 NVFP4 Realita DiT.

mirrors model_loader.py assembly but swaps the 200 int8 convrot matmuls for
SvdquantNvfp4Linear (native FP4 tensor cores + smooth division + rank-32 lora).
Open questions validated at load time and in scripts/verify_svdquant.py:
  - nibble packing order (hi-first comfy vs lo-first torch)
  - whether weight_scale is pre-swizzled (TE was; DiT int8 was n/a)
  - hadamard16 per-tensor flags
"""
from __future__ import annotations

import json

import torch
from safetensors import safe_open

from .dit import CurveTimeEmbed
from .paths import resolve_paths
from .svdquant_linear import SvdquantNvfp4Linear
from .transformer import H3RotaryPosEmbed, RealitaTransformer

SVDQUANT_DIT = str(resolve_paths().dit_path)


def _read_quant_meta(f, keys: set[str], stem: str) -> dict:
    key = stem + '.comfy_quant'
    if key not in keys:
        return {}
    return json.loads(bytes(f.get_tensor(key).cpu().numpy().tobytes()).decode())


def _load_svdquant_linear(f, keys: set[str], stem: str, device) -> SvdquantNvfp4Linear:
    """stem is e.g. 'blocks.0.attn.qkv_proj' (no .weight suffix)."""
    meta = _read_quant_meta(f, keys, stem)
    packed = f.get_tensor(stem + '.weight')  # U8 [N, K/2]
    scales = f.get_tensor(stem + '.weight_scale')  # F8_E4M3 [N, K/16]
    scale2 = f.get_tensor(stem + '.weight_scale_2')
    smooth = f.get_tensor(stem + '.smooth_scale')
    lora_down = f.get_tensor(stem + '.lora_down')
    lora_up = f.get_tensor(stem + '.lora_up')
    bias = f.get_tensor(stem + '.bias') if stem + '.bias' in keys else None
    hadamard = int(meta.get('hadamard', 0)) == 16

    packed = packed.to(device)
    # nibble order: locavatar CUDA kernels unpack lo-first (standard torch
    # packing); verified numerically in verify script — flip here if needed.
    packed = packed.view(torch.float4_e2m1fn_x2)

    # weight scales in this checkpoint are RAW layout — must swizzle (verified
    # 2026-12-15: raw 57.2% err vs swizzled 9.4% = fp4 floor, unlike the TE
    # file which was pre-swizzled).
    from .quant_backends import swizzle_32_4_4
    scales = swizzle_32_4_4(scales.to(device))
    layer = SvdquantNvfp4Linear(
        packed, scales, scale2.to(device), smooth.to(device),
        lora_down.to(device), lora_up.to(device),
        None if bias is None else bias.to(device),
        hadamard16=hadamard,
    )
    return layer


def load_realita_transformer_svdquant(path: str | None = None, device=torch.device('cuda'),
                                      num_layers: int = 50) -> RealitaTransformer:
    if path is None:
        path = str(resolve_paths().require(dit=True).dit_path)
    device = torch.device(device)
    with torch.device('meta'):
        model = RealitaTransformer(num_layers=num_layers)
    loaded = 0
    hadamard_count = 0
    with safe_open(path, framework='pt', device=str(device)) as f:
        keys = set(f.keys())

        def get(k):
            return f.get_tensor(k)

        def copy_param(param, key):
            return torch.nn.Parameter(get(key).to(device), requires_grad=False)

        # outer shells — same names as the int8 convrot checkpoint lineage
        for attr, key in [
            ('proj_in', 'video_patch_proj'), ('audio_proj_in', 'audio_patch_proj'),
            ('context_embedder', 'condition_proj'),
        ]:
            lin = getattr(model, attr)
            lin.weight = copy_param(lin.weight, key + '.weight')
            if lin.bias is not None and key + '.bias' in keys:
                lin.bias = copy_param(lin.bias, key + '.bias')

        for i, block in enumerate(model.refiner_blocks):
            p = f'token_refiner.blocks.{i}.'
            block.norm1_weight = torch.nn.Parameter(get(p + 'norm1.weight').to(device), requires_grad=False)
            block.norm2_weight = torch.nn.Parameter(get(p + 'norm2.weight').to(device), requires_grad=False)
            for attr, ck in [('qkv_proj', 'attn.qkv_proj'), ('out_proj', 'attn.out_proj')]:
                lin = getattr(block.attn, attr)
                lin.weight = torch.nn.Parameter(get(p + ck + '.weight').to(device), requires_grad=False)
            block.attn.q_norm.weight = torch.nn.Parameter(get(p + 'attn.q_norm.weight').to(device), requires_grad=False)
            block.attn.k_norm.weight = torch.nn.Parameter(get(p + 'attn.k_norm.weight').to(device), requires_grad=False)
            for attr, ck in [('fc1', 'mlp.fc1'), ('fc2', 'mlp.fc2')]:
                lin = getattr(block.mlp, attr)
                lin.weight = torch.nn.Parameter(get(p + ck + '.weight').to(device), requires_grad=False)
        model.refiner_final_norm_weight = torch.nn.Parameter(
            get('token_refiner.final_norm.weight').to(device), requires_grad=False)

        for i, block in enumerate(model.blocks):
            p = f'blocks.{i}.'
            block.norm1_weight = torch.nn.Parameter(get(p + 'norm1.weight').to(device), requires_grad=False)
            block.norm2_weight = torch.nn.Parameter(get(p + 'norm2.weight').to(device), requires_grad=False)
            block.attn.q_norm.weight = torch.nn.Parameter(get(p + 'attn.q_norm.weight').to(device), requires_grad=False)
            block.attn.k_norm.weight = torch.nn.Parameter(get(p + 'attn.k_norm.weight').to(device), requires_grad=False)
            block.attn.qkv_proj = _load_svdquant_linear(f, keys, p + 'attn.qkv_proj', device)
            block.attn.out_proj = _load_svdquant_linear(f, keys, p + 'attn.out_proj', device)
            block.mlp.fc1 = _load_svdquant_linear(f, keys, p + 'mlp.fc1', device)
            block.mlp.fc2 = _load_svdquant_linear(f, keys, p + 'mlp.fc2', device)
            hadamard_count += sum(
                int(m.hadamard16) for m in (block.attn.qkv_proj, block.attn.out_proj, block.mlp.fc1, block.mlp.fc2)
            )
            loaded += 4

        # adaLN per-block projections + final layer + curve table (same key
        # lineage as the int8 checkpoint — verified in keys census)
        from .model_loader import _set_linear
        for i, block in enumerate(model.blocks):
            p = f'blocks.{i}.'
            ap = model.adaln_projs[i]
            _set_linear(ap.linear, get(p + 'adaln_proj.linear.weight').to(device),
                        get(p + 'adaln_proj.linear.bias').to(device))

        flw = get('final_layer.adaln_proj.linear.weight').to(device)
        flb = get('final_layer.adaln_proj.linear.bias').to(device)
        model.norm_out.linear = torch.nn.Linear(8, flw.shape[0], bias=True, device=device)
        _set_linear(model.norm_out.linear, flw, flb)
        model.norm_out.norm_weight = torch.nn.Parameter(
            get('final_layer.norm.weight').to(device), requires_grad=False)
        _set_linear(model.proj_out, get('final_layer.video_out.weight').to(device),
                    get('final_layer.video_out.bias').to(device))
        _set_linear(model.audio_proj_out, get('final_layer.audio_out.weight').to(device),
                    get('final_layer.audio_out.bias').to(device))

        model.curve_table = CurveTimeEmbed(get('adaln_t_table').to(device))
        if 'rope.inv_freq' in keys:
            model.rope.inv_freq = get('rope.inv_freq').to(device)
        else:
            model.rope.inv_freq = H3RotaryPosEmbed().inv_freq.to(device)

    meta_left = [n for n, t in (*model.named_parameters(), *model.named_buffers()) if t.is_meta]
    if meta_left:
        raise RuntimeError(f'RealitaTransformer has uninitialized meta tensors: {meta_left[:8]}')
    model = model.to(device).eval()
    # unify floating dtypes to bf16 (kv-cache dtype mixing lesson); curve
    # table stays fp32 as in the int8 loader.
    with torch.no_grad():
        for param in model.parameters():
            if param.is_floating_point() and param.dtype != torch.bfloat16:
                param.data = param.data.to(torch.bfloat16)
    print(f'loaded RealitaTransformer SVDQUANT: {loaded} nvfp4 linears ({hadamard_count} hadamard16), '
          f'vram {torch.cuda.memory_allocated() / 1e9:.2f} GB')
    return model
