"""ConvRot-256 unrotation, verified 2026-12-14 against official bf16 weights.

ComfyUI int8 convrot checkpoints store W_stored = W_orig @ K per 256-wide
input group, where K = H4^⊗4 with the SKEW Hadamard H4 (not Sylvester).
K is symmetric and self-inverse, so unrotation applies the same matrix.
Verified: skew relerr 0.87% (int8 noise) vs 140%+ for wrong variants.
"""
import torch

_H4_SKEW = torch.tensor([
    [1, 1, 1, -1],
    [1, 1, -1, 1],
    [1, -1, 1, 1],
    [-1, 1, 1, 1],
], dtype=torch.float32) / 2.0

_CACHE: dict[torch.device, torch.Tensor] = {}


def convrot_matrix(device: torch.device) -> torch.Tensor:
    """256x256 skew-Hadamard K = H4⊗H4⊗H4⊗H4 (symmetric, self-inverse)."""
    k = _CACHE.get(device)
    if k is None:
        h = _H4_SKEW
        k = torch.kron(torch.kron(h, h), torch.kron(h, h)).to(device)
        _CACHE[device] = k
    return k


def dequant_unrotate(weight_i8: torch.Tensor, scale: torch.Tensor, group: int = 256,
                     out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """[out, in] int8 + [out, 1] fp32 scale -> unrotated dequantized weight.

    Rotation acts on the input dimension in groups of 256. Self-inverse,
    so the same einsum un-does it.
    """
    out_dim, in_dim = weight_i8.shape
    if in_dim % group:
        raise ValueError(f"input dim {in_dim} not divisible by convrot group {group}")
    w = weight_i8.to(torch.float32) * scale.to(torch.float32)
    k = convrot_matrix(weight_i8.device)
    w = w.reshape(out_dim, in_dim // group, group)
    w = torch.einsum('ogk,kl->ogl', w, k)
    return w.reshape(out_dim, in_dim).to(out_dtype)
