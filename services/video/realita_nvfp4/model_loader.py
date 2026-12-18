"""Full-model loader: ComfyUI Realita checkpoint -> RealitaTransformer.

Memory layout: 200 big matmuls stay int8 convrot (ConvRotInt8Linear, ~19 GB);
everything else bf16/fp16/fp32 as stored. Loads directly onto the target
device. Verified conversion semantics — see docs/01 + scripts/test_block0_parity.py.
"""
from __future__ import annotations

import torch
from safetensors import safe_open

from .convrot_linear import ConvRotInt8Linear
from .dit import CurveTimeEmbed
from .transformer import RealitaTransformer

COMFY_DIT = r'C:\ComfyUI_Data\models\diffusion_models\minimax_h3_sensenova_realita_v1_pruned_int8_convrot.safetensors'


def _convrot_or_copy(f, key: str, device):
    w = f.get_tensor(key)
    stem = key[:-len('.weight')]
    scale_key = stem + '.weight_scale'
    if w.dtype == torch.int8 and scale_key in f.keys():
        return ConvRotInt8Linear(w.to(device), f.get_tensor(scale_key).to(device))
    return None  # caller handles plain tensors


def _set_linear(linear: torch.nn.Linear, weight: torch.Tensor, bias: torch.Tensor | None = None):
    linear.weight = torch.nn.Parameter(weight, requires_grad=False)
    if bias is not None and linear.bias is not None:
        linear.bias = torch.nn.Parameter(bias, requires_grad=False)


def load_realita_transformer(path: str = COMFY_DIT, device=torch.device('cuda'),
                             num_layers: int = 50) -> RealitaTransformer:
    model = RealitaTransformer(num_layers=num_layers)
    loaded_convrot = 0
    with safe_open(path, framework='pt') as f:
        keys = set(f.keys())

        # --- outer shell projections (fp32 as stored) ---
        _set_linear(model.proj_in, f.get_tensor('video_patch_proj.weight').to(device),
                    f.get_tensor('video_patch_proj.bias').to(device))
        _set_linear(model.audio_proj_in, f.get_tensor('audio_patch_proj.weight').to(device),
                    f.get_tensor('audio_patch_proj.bias').to(device))
        _set_linear(model.context_embedder, f.get_tensor('condition_proj.weight').to(device),
                    f.get_tensor('condition_proj.bias').to(device))

        # --- token refiner (bf16 unquantized) ---
        for i, block in enumerate(model.refiner_blocks):
            p = f'token_refiner.blocks.{i}.'
            block.norm1_weight = torch.nn.Parameter(f.get_tensor(p + 'norm1.weight').to(device), requires_grad=False)
            block.norm2_weight = torch.nn.Parameter(f.get_tensor(p + 'norm2.weight').to(device), requires_grad=False)
            _set_linear(block.attn.qkv_proj, f.get_tensor(p + 'attn.qkv_proj.weight').to(device))
            _set_linear(block.attn.out_proj, f.get_tensor(p + 'attn.out_proj.weight').to(device))
            block.attn.q_norm.weight = torch.nn.Parameter(f.get_tensor(p + 'attn.q_norm.weight').to(device), requires_grad=False)
            block.attn.k_norm.weight = torch.nn.Parameter(f.get_tensor(p + 'attn.k_norm.weight').to(device), requires_grad=False)
            _set_linear(block.mlp.fc1, f.get_tensor(p + 'mlp.fc1.weight').to(device))
            _set_linear(block.mlp.fc2, f.get_tensor(p + 'mlp.fc2.weight').to(device))
        model.refiner_final_norm_weight = torch.nn.Parameter(
            f.get_tensor('token_refiner.final_norm.weight').to(device), requires_grad=False)

        # --- 50 streaming blocks: int8 convrot matmuls ---
        for i, block in enumerate(model.blocks):
            p = f'blocks.{i}.'
            block.norm1_weight = torch.nn.Parameter(f.get_tensor(p + 'norm1.weight').to(device), requires_grad=False)
            block.norm2_weight = torch.nn.Parameter(f.get_tensor(p + 'norm2.weight').to(device), requires_grad=False)
            block.attn.q_norm.weight = torch.nn.Parameter(f.get_tensor(p + 'attn.q_norm.weight').to(device), requires_grad=False)
            block.attn.k_norm.weight = torch.nn.Parameter(f.get_tensor(p + 'attn.k_norm.weight').to(device), requires_grad=False)
            for attr, ck in [
                ('qkv_proj', p + 'attn.qkv_proj.weight'),
                ('out_proj', p + 'attn.out_proj.weight'),
            ]:
                layer = _convrot_or_copy(f, ck, device)
                assert layer is not None, f'{ck} expected int8 convrot'
                setattr(block.attn, attr, layer)
                loaded_convrot += 1
            for attr, ck in [
                ('fc1', p + 'mlp.fc1.weight'),
                ('fc2', p + 'mlp.fc2.weight'),
            ]:
                layer = _convrot_or_copy(f, ck, device)
                assert layer is not None, f'{ck} expected int8 convrot'
                setattr(block.mlp, attr, layer)
                loaded_convrot += 1
            ap = model.adaln_projs[i]
            _set_linear(ap.linear, f.get_tensor(p + 'adaln_proj.linear.weight').to(device),
                        f.get_tensor(p + 'adaln_proj.linear.bias').to(device))

        # --- final layer ---
        flw = f.get_tensor('final_layer.adaln_proj.linear.weight').to(device)
        flb = f.get_tensor('final_layer.adaln_proj.linear.bias').to(device)
        # comfy final adaln [2*hidden, 8] matches norm_out.linear [2*hidden, t_dim=8]
        model.norm_out.linear = torch.nn.Linear(8, flw.shape[0], bias=True).to(device)
        _set_linear(model.norm_out.linear, flw, flb)
        model.norm_out.norm_weight = torch.nn.Parameter(f.get_tensor('final_layer.norm.weight').to(device), requires_grad=False)
        _set_linear(model.proj_out, f.get_tensor('final_layer.video_out.weight').to(device),
                    f.get_tensor('final_layer.video_out.bias').to(device))
        _set_linear(model.audio_proj_out, f.get_tensor('final_layer.audio_out.weight').to(device),
                    f.get_tensor('final_layer.audio_out.bias').to(device))

        # --- curve table + rope ---
        model.curve_table = CurveTimeEmbed(f.get_tensor('adaln_t_table').to(device))
        if 'rope.inv_freq' in keys:
            model.rope.inv_freq = f.get_tensor('rope.inv_freq').to(device)

    model = model.to(device).eval()
    # Normalize compute dtype: the checkpoint stores non-quantized weights in
    # mixed fp32/fp16/bf16; mixed dtypes poison the shared KV cache workspace
    # (torch.promote_types -> fp32 keys vs bf16 queries). Unify to bf16 like
    # the upstream pipeline. ConvRot int8 buffers and the fp32 curve table
    # are not parameters and stay untouched.
    with torch.no_grad():
        for p in model.parameters():
            if p.is_floating_point() and p.dtype != torch.bfloat16:
                p.data = p.data.to(torch.bfloat16)
    print(f'loaded RealitaTransformer: {loaded_convrot} convrot int8 layers, '
          f'{num_layers} blocks, vram {torch.cuda.memory_allocated() / 1e9:.2f} GB')
    return model
