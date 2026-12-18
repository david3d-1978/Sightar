"""SVDQuant-r32 NVFP4 linear — locavatar h3-realtime format, torch native path.

Format per checkpoint (locraftapp/h3-realtime svdquant, semantics verified in
engines/nvidia/h3/src + quantize_realita_svdquant_nvfp4.py):
  <p>.weight          U8 packed fp4-e2m1 [N, K/2]
  <p>.weight_scale    F8_E4M3 [N, K/16] blockwise scales
  <p>.weight_scale_2  F32 [1] global multiply scale
  <p>.smooth_scale    BF16 [K] — engine divides activation x by s per channel
  <p>.lora_down       BF16 [32, K] — low-rank bypass in RAW x space
  <p>.lora_up         BF16 [N, 32]
  <p>.comfy_quant     U8 json {"format":"nvfp4","svdquant_rank":32,"hadamard":0|16}

Forward:  y = nvfp4_mm(x / s) * scale2' + (x @ lora_down^T) @ lora_up^T + bias
where the nvfp4 mm runs on torch scaled_mm BlockWise1x16 tensor cores, with
the activation itself nvfp4-quantized on the fly (W4A4). Optional hadamard16
rotation applied to x/s before quantization when the checkpoint requests it
(h16 kernels) — the weights are pre-rotated, so the runtime activation must
be rotated to match. Numerical validation against locavatar reference is in
scripts/ (see docs/02).
"""
from __future__ import annotations

import os

import torch
import torch.nn as nn

from .quant_backends import quantize_nvfp4_swizzled
from .fast_kernels import ACT_GSCALE, smooth_h16_quantize_nvfp4_swizzled

FUSE_FC1 = os.getenv('REALITA_FUSE_FC1') == '1'
FAST_KERNELS = os.environ.get('REALITA_FAST_KERNELS', '1') != '0'

_RECIPE = None
_SWIZZLE = None


def _scaling_consts():
    global _RECIPE, _SWIZZLE
    if _RECIPE is None:
        import torch.nn.functional as F
        _RECIPE = F.ScalingType.BlockWise1x16
        _SWIZZLE = F.SwizzleType.SWIZZLE_32_4_4
    return _RECIPE, _SWIZZLE


class SvdquantNvfp4Linear(nn.Module):
    """NVFP4 weight + nvfp4 activation mm (scaled_mm) + smooth division +
    rank-32 bf16 lora bypass. Drop-in nn.Linear replacement."""

    def __init__(self, weight_fp4: torch.Tensor, weight_scale_swizzled: torch.Tensor,
                 weight_scale2: torch.Tensor, smooth_scale: torch.Tensor,
                 lora_down: torch.Tensor, lora_up: torch.Tensor,
                 bias: torch.Tensor | None, hadamard16: bool = False):
        super().__init__()
        self.out_features, packed_k = weight_fp4.shape
        self.in_features = 2 * packed_k
        self.register_buffer('weight_fp4', weight_fp4)
        self.register_buffer('weight_scale', weight_scale_swizzled)
        self.register_buffer('weight_scale2', weight_scale2.reshape(()).float())
        self.gain_float = float(weight_scale2.reshape(()).item()) * ACT_GSCALE
        self.register_buffer('inv_smooth', (1.0 / smooth_scale.float()).to(torch.bfloat16))
        self.register_buffer('lora_down', lora_down)
        self.register_buffer('lora_up', lora_up)
        self.register_buffer('bias', bias)
        self.hadamard16 = hadamard16
        if hadamard16:
            self.register_buffer('h16', _sylvester_hadamard(16, weight_fp4.device))

    def forward_prequant(
        self, flat_bf16: torch.Tensor, qx: torch.Tensor, blocks: torch.Tensor,
        out_shape, in_dtype: torch.dtype, *, defer_up=False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, float]]:
        """GEMM + LoRA with activation quantization already produced by caller
        (e.g. fused SwiGLU+quant). flat_bf16 is the raw linear input for LoRA.
        With defer_up, eligible FC1 calls return the main product and
        (mid, up weight, gain) for the fused SwiGLU consumer.
        """
        import torch.nn.functional as F
        recipe, swizzle = _scaling_consts()
        out = F.scaled_mm(qx, self.weight_fp4.t(), scale_a=blocks, scale_recipe_a=recipe,
                          scale_b=self.weight_scale, scale_recipe_b=recipe,
                          swizzle_a=swizzle, swizzle_b=swizzle,
                          output_dtype=torch.bfloat16)
        lora_mid = flat_bf16 @ self.lora_down.t()
        if (defer_up and FUSE_FC1 and self.out_features == 28672 and self.in_features == 5376
                and flat_bf16.size(0) in (1256, 1258) and self.bias is None
                and self.lora_up.dtype == torch.bfloat16 and self.lora_up.shape == (28672, 32)
                and self.lora_up.is_contiguous() and in_dtype == torch.bfloat16):
            return out.reshape(out_shape), (lora_mid, self.lora_up, self.gain_float)
        torch.addmm(out, lora_mid, self.lora_up.t(), beta=self.gain_float, alpha=1.0, out=out)
        if self.bias is not None:
            out.add_(self.bias)
        return (out if in_dtype == torch.bfloat16 else out.to(in_dtype)).reshape(out_shape)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        import torch.nn.functional as F
        shape = (*x.shape[:-1], self.out_features)
        if not x.numel():
            out = x.new_empty(shape)
            return out if self.bias is None else out + self.bias
        flat = x.reshape(-1, self.in_features)
        flat_bf16 = flat if flat.dtype == torch.bfloat16 else flat.to(torch.bfloat16)
        recipe, swizzle = _scaling_consts()
        if FAST_KERNELS:
            qx, blocks = smooth_h16_quantize_nvfp4_swizzled(flat_bf16, self.inv_smooth, self.hadamard16)
            return self.forward_prequant(flat_bf16, qx, blocks, shape, x.dtype)
        # low-rank bypass in raw x space (bf16 tensor cores — cheap at rank 32)
        lora = (flat_bf16 @ self.lora_down.t()) @ self.lora_up.t()
        # smooth-quantized main path
        xs = flat_bf16 * self.inv_smooth
        if self.hadamard16:
            xs = _apply_hadamard16(xs, self.h16)
        qx, blocks, act_scale = quantize_nvfp4_swizzled(xs)
        out = F.scaled_mm(qx, self.weight_fp4.t(), scale_a=blocks, scale_recipe_a=recipe,
                          scale_b=self.weight_scale, scale_recipe_b=recipe,
                          swizzle_a=swizzle, swizzle_b=swizzle,
                          output_dtype=torch.bfloat16)
        gain = (act_scale * self.weight_scale2).to(torch.bfloat16)
        out = out * gain + lora
        if self.bias is not None:
            out = out + self.bias
        return out.to(x.dtype).reshape(shape)


def _sylvester_hadamard(n: int, device) -> torch.Tensor:
    h = torch.ones((1, 1), dtype=torch.float32, device=device)
    while h.shape[0] < n:
        h = torch.cat((torch.cat((h, h), 0), torch.cat((h, -h), 0)), 1)
    return (h / (n ** 0.5)).to(torch.bfloat16)


def _apply_hadamard16(x: torch.Tensor, h16: torch.Tensor) -> torch.Tensor:
    """In-block 16-point Walsh-Hadamard rotation along the K dim (K % 16 == 0)."""
    shape = x.shape
    k = shape[-1]
    xr = x.reshape(-1, k // 16, 16)
    yr = torch.einsum('ngk,kl->ngl', xr, h16)
    return yr.reshape(shape)
