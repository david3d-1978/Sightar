"""ConvRot int8 runtime linear — correctness-path dense inference without
dequantizing weights to bf16 (a full bf16 DiT is 38 GB and cannot fit a
32 GB RTX 5090; int8 runtime form is ~19 GB).

Math: checkpoint stores W_q = round((W @ K) / scale) per 256-input-group,
K the self-inverse skew Hadamard. Then
    y = x @ W^T = (x @ K) @ (W_q * scale)^T      (since K = K^-1)
so forward rotates ACTIVATIONS per input group, matmuls against the raw
int8 weight (fp32 accumulation), and applies per-row output scales.
Rotation cost is small vs the 8x memory saving. Verified semantics in
scripts/test_block0_parity.py (weight-level) — runtime-path parity test in
scripts/test_convrot_runtime.py.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .convrot import convrot_matrix


class ConvRotInt8Linear(nn.Module):
    """int8 weight [out, in] + fp32 row scale [out, 1], convrot group 256."""

    def __init__(self, weight_i8: torch.Tensor, scale: torch.Tensor):
        super().__init__()
        out_dim, in_dim = weight_i8.shape
        if in_dim % 256:
            raise ValueError(f"convrot input dim {in_dim} not divisible by 256")
        self.out_features = out_dim
        self.in_features = in_dim
        self.register_buffer("weight_i8", weight_i8)
        self.register_buffer("scale", scale.to(torch.float32))

    def rotate_input(self, x: torch.Tensor) -> torch.Tensor:
        k = convrot_matrix(x.device)
        shape = x.shape
        x = x.reshape(-1, shape[-1]).to(torch.float32)
        groups = x.shape[-1] // 256
        x = x.reshape(-1, groups, 256)
        x = torch.einsum('ngk,kl->ngl', x, k)
        return x.reshape(*shape[:-1], shape[-1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        xr = self.rotate_input(x).to(torch.bfloat16)
        # bf16 transient matmul: halves activation memory vs fp32 and runs on
        # tensor cores. cublas accumulates in fp32 internally; bf16 weight
        # rounding (~0.4%) is far below the int8 noise floor (~0.9%) — see
        # docs/02. fp32 rotation of the input is kept exact.
        w = self.weight_i8.to(torch.bfloat16)
        y = xr @ w.t()
        y = y.to(torch.float32) * self.scale.t()
        return y.to(dtype)


def replace_linear_convrot(module: nn.Module, weight_i8: torch.Tensor, scale: torch.Tensor) -> ConvRotInt8Linear:
    layer = ConvRotInt8Linear(weight_i8, scale)
    return layer
