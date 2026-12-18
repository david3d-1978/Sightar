"""Qwen3-VL text encoder loader for the ComfyUI nvfp4_awq checkpoint.

Decode recipe validated in M1 (docs/01-comfyui-model-reuse-analysis.md):
- fp4 hi-nibble-first -> nibble-flip at load
- weight_scale fp8 already in SWIZZLE_32_4_4 layout -> feed scaled_mm directly
- W = fp4val * fp8_blockscale * fp32 weight_scale_2
- input_layernorm / post_attention_layernorm weights are AWQ pre-scaled ->
  use as-is (self-consistent for qkv/gate/up inputs)
- o_proj / down_proj carry explicit pre_quant_scale [in] -> multiply input
  activations before quantization inside the linear
- embed_tokens int8 rowwise -> dequant bf16
- vision tower bf16 unquantized -> direct copy

Memory rationale: bf16 dequant of the 50-layer text tower would be ~49GB and
cannot fit a 32GB RTX 5090 even alone, so the NVFP4 tensor-core path (vidu
Nvfp4Linear forward, validated byte-exact activation kernel) is the primary
correctness-mode runtime, not an M4 optimization.
"""
from __future__ import annotations

import json

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

from .quant_backends import quantize_nvfp4_swizzled
from .paths import resolve_paths

COMFY_TE = str(resolve_paths().te_weights)
TE_CONFIG = str(resolve_paths().te_config)
NUM_TE_LAYERS = 50

_SCALED_MM_KW = dict(
    scale_recipe_a=F.ScalingType.BlockWise1x16,
    scale_recipe_b=F.ScalingType.BlockWise1x16,
    swizzle_a=F.SwizzleType.SWIZZLE_32_4_4,
    swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
    output_dtype=torch.bfloat16,
)


def nibble_flip(u8: torch.Tensor) -> torch.Tensor:
    return ((u8 & 0x0F) << 4) | (u8 >> 4)


class ComfyNvfp4Linear(nn.Module):
    """vidu Nvfp4Linear forward semantics, weights pre-quantized in comfy format."""

    def __init__(self, packed_u8: torch.Tensor, scale_fp8_swizzled: torch.Tensor,
                 global_scale: torch.Tensor, pre_quant_scale: torch.Tensor | None = None):
        super().__init__()
        out_dim, packed_k = packed_u8.shape
        self.out_features = out_dim
        self.in_features = packed_k * 2
        self.register_buffer('weight_fp4', packed_u8.view(torch.float4_e2m1fn_x2))
        self.register_buffer('weight_scale', scale_fp8_swizzled)
        self.register_buffer('weight_global_scale', global_scale.reshape(()).float())
        if pre_quant_scale is not None:
            self.register_buffer('pre_quant_scale', pre_quant_scale.float())
        else:
            self.pre_quant_scale = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = (*x.shape[:-1], self.out_features)
        x = x.reshape(-1, self.in_features)
        if self.pre_quant_scale is not None:
            x = (x.float() * self.pre_quant_scale).to(torch.bfloat16)
        flat, blocks, scale = quantize_nvfp4_swizzled(x)
        out = F.scaled_mm(flat, self.weight_fp4.t(), scale_a=blocks, scale_b=self.weight_scale,
                          **_SCALED_MM_KW)
        gain = scale * self.weight_global_scale
        out.mul_(gain.to(torch.bfloat16))
        return out.reshape(shape)


def _load_nvfp4_linear(cf, keys: set[str], stem: str, device) -> ComfyNvfp4Linear:
    packed = cf.get_tensor(stem + '.weight')  # U8 [out, in/2]
    if packed.dtype != torch.uint8:
        packed = packed.view(torch.uint8)
    packed = nibble_flip(packed).to(device)
    scale = cf.get_tensor(stem + '.weight_scale').to(device)  # already swizzled
    g = cf.get_tensor(stem + '.weight_scale_2').to(device)
    pqs_key = stem + '.pre_quant_scale'
    pqs = cf.get_tensor(pqs_key).to(device) if pqs_key in keys else None
    return ComfyNvfp4Linear(packed, scale, g, pqs)


def build_te_config(config_path: str | None = None):
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig
    if config_path is None:
        config_path = str(resolve_paths().require(te=True).te_config)
    raw = json.load(open(config_path))
    tc, vc = dict(raw['text_config']), dict(raw['vision_config'])
    tc['num_hidden_layers'] = NUM_TE_LAYERS
    for d in (tc, vc):
        for k in ('torch_dtype', 'dtype'):
            d.pop(k, None)
    cfg = Qwen3VLConfig(text_config=tc, vision_config=vc)
    cfg._attn_implementation = 'sdpa'
    return cfg


def load_text_encoder(path: str | None = None, device=torch.device('cuda'),
                      config_path: str | None = None):
    """Returns the inner Qwen3VLModel with nvfp4 text tower, bf16 vision tower."""
    from transformers import Qwen3VLForConditionalGeneration
    if path is None:
        paths = resolve_paths().require(te=True)
        path = str(paths.te_weights)
        if config_path is None:
            config_path = str(paths.te_config)
    cfg = build_te_config(config_path)
    with torch.device('meta'):
        full = Qwen3VLForConditionalGeneration(cfg)
    model = full.model  # inner: .visual + .language_model

    device = torch.device(device)
    with safe_open(path, framework='pt', device=str(device)) as cf:
        keys = set(cf.keys())
        lm = model.language_model

        # --- embed_tokens: int8 rowwise -> bf16 ---
        w = cf.get_tensor('model.embed_tokens.weight')
        s = cf.get_tensor('model.embed_tokens.weight_scale')
        embed = (w.float() * s.float()).to(torch.bfloat16).to(device)
        del w, s
        lm.embed_tokens.weight = nn.Parameter(embed, requires_grad=False)

        # --- 50 decoder layers ---
        for i in range(NUM_TE_LAYERS):
            layer = lm.layers[i]
            p = f'model.layers.{i}.'
            for att in ('q_proj', 'k_proj', 'v_proj', 'o_proj'):
                setattr(layer.self_attn, att, _load_nvfp4_linear(cf, keys, p + f'self_attn.{att}', device))
            for att in ('gate_proj', 'up_proj', 'down_proj'):
                setattr(layer.mlp, att, _load_nvfp4_linear(cf, keys, p + f'mlp.{att}', device))
            for norm, ck in [
                (layer.input_layernorm, p + 'input_layernorm.weight'),
                (layer.post_attention_layernorm, p + 'post_attention_layernorm.weight'),
                (layer.self_attn.q_norm, p + 'self_attn.q_norm.weight'),
                (layer.self_attn.k_norm, p + 'self_attn.k_norm.weight'),
            ]:
                norm.weight = nn.Parameter(
                    cf.get_tensor(ck).to(torch.bfloat16).to(device), requires_grad=False)

        # --- final norm: absent in comfy file (never used — we hook the
        # layer-49 output pre-final-norm, matching upstream semantics on the
        # unpruned 64-layer model). Fill with ones to keep forward valid.
        lm.norm.weight = nn.Parameter(torch.ones(5120, dtype=torch.bfloat16, device=device),
                                      requires_grad=False)

        # --- vision tower: bf16 direct copy, key names identical ---
        visual_keys = [k for k in keys if k.startswith('visual.')]
        copied = 0
        hf_sd = {}
        for k in visual_keys:
            if k.endswith('.weight') or k.endswith('.bias'):
                hf_sd['visual.' + k[len('visual.'):]] = cf.get_tensor(k).to(torch.bfloat16).to(device)
                copied += 1
        # patch_embed.proj is a Conv3d in hf — same tensor layout
        missing = []

        def assign(module, prefix):
            nonlocal missing
            for name, child in module.named_children():
                full = f'{prefix}.{name}' if prefix else name
                assign(child, full)
            for pname in list(module._parameters):
                full = f'{prefix}.{pname}' if prefix else pname
                if full in hf_sd:
                    module._parameters[pname] = nn.Parameter(hf_sd[full], requires_grad=False)
                else:
                    missing.append(full)

        assign(model.visual, 'visual')

    # Materialize rotary inv_freq buffers — the model was built on meta device
    # and these are the only non-parameter state. Rebuild from config.
    from transformers.models.qwen3_vl.modeling_qwen3_vl import (
        Qwen3VLTextRotaryEmbedding, Qwen3VLVisionRotaryEmbedding)
    lm = model.language_model
    lm.rotary_emb.inv_freq = Qwen3VLTextRotaryEmbedding(cfg.text_config).inv_freq.to(device)
    vision_head_dim = cfg.vision_config.hidden_size // cfg.vision_config.num_heads
    model.visual.rotary_pos_emb.inv_freq = (
        Qwen3VLVisionRotaryEmbedding(vision_head_dim // 2).inv_freq.to(device))

    model = model.eval().requires_grad_(False)
    n_nvfp4 = sum(1 for m in model.modules() if isinstance(m, ComfyNvfp4Linear))
    print(f'loaded TE: {n_nvfp4} nvfp4 layers, vision keys copied {copied}, '
          f'vram {torch.cuda.memory_allocated() / 1e9:.2f} GB')
    if missing:
        print('vision params NOT filled (using meta!):', missing[:8], '...' if len(missing) > 8 else '')
    return model
