"""Loader for the locavatar FAST8 (8-layer) streaming video VAE decoder.

Weights: locraftapp/h3-realtime vae/fast-8L/decoder.safetensors (BF16 linears,
FP32 norms/scales/projections). Same MiniMaxH3VideoViTDecoder3d architecture as
the official 36-layer decoder but with 8 transformer blocks, so diffusers'
AutoencoderKLMiniMaxH3 module structure loads the keys directly. Only the
decoder + post_quant_conv are materialized; encoder stays on the meta device
(reference-image encoding continues to use the official VAE).

Decode recipe (matches locavatar h3_video_vae.cpp fast path):
- latents are un-normalized with the official latents_mean/std then
  post_quant_conv -> decoder
- hidden/residuals stay FP32; GEMMs run in BF16 (autocast)
- default spatial tiling of diffusers AutoencoderKLMiniMaxH3 (256px tiles)
"""
from __future__ import annotations

import json
import os

import torch

from .paths import resolve_paths
from .safe_io import FastTensorReader
from .video_vae_loader import _replace

FAST8_VIDEO_VAE = str(resolve_paths().fast8_decoder)


def decode_tile_batch(vae, z):
    """Batch independent, equal-sized FAST8 tiles while retaining diffusers blending."""
    if not vae.use_tiling:
        return vae._decode_clip(z)
    r = vae.spatial_compression_ratio
    ys, heights, yo = vae._split_tiles(
        z.shape[-2] * r, vae.tile_sample_min_height, vae.tile_sample_min_overlap_height)
    xs, widths, xo = vae._split_tiles(
        z.shape[-1] * r, vae.tile_sample_min_width, vae.tile_sample_min_overlap_width)
    if len(set(heights)) != 1 or len(set(widths)) != 1:
        return vae._decode_clip(z)
    h, w = heights[0] // r, widths[0] // r
    tiles = [z[..., y//r:y//r+h, x//r:x//r+w] for y in ys for x in xs]
    outputs = []
    # Bound temporary activations even on larger geometries.
    for i in range(0, len(tiles), 6):
        batch = torch.cat(tiles[i:i+6], dim=0)
        outputs.extend(vae.decoder(vae.post_quant_conv(batch)).split(z.shape[0]))
    rows = [outputs[i:i+len(xs)] for i in range(0, len(outputs), len(xs))]
    return vae._stitch_tiles(rows, yo, xo)


def load_fast8_video_vae(path: str | None = None, device=torch.device('cuda'),
                         config_path: str | None = None):
    from diffusers import AutoencoderKLMiniMaxH3

    paths = resolve_paths()
    if path is None:
        path = str(paths.require(fast8=True, video_vae_config=True).fast8_decoder)
    if config_path is None:
        config_path = str(paths.video_vae_config)
    cfg = json.load(open(config_path))
    cfg.pop('_class_name', None)
    cfg.pop('_diffusers_version', None)
    cfg['decoder_num_layers'] = 8
    with torch.device('meta'):
        vae = AutoencoderKLMiniMaxH3(**cfg)

    device = torch.device(device)
    loaded = 0
    reader = FastTensorReader(path, device=str(device))
    try:
        for key in sorted(reader.keys()):
            if key.endswith('.input_amax'):
                continue  # training-time quantization metadata, unused for bf16 decode
            _replace(vae, key, reader.get_tensor(key))
            loaded += 1
    finally:
        reader.close()

    # non-persistent rope buffers were created on meta; materialize them
    rope_dim = int(cfg['decoder_attention_head_dim'] * cfg['decoder_rope_dim_ratio'])
    theta = cfg['decoder_rope_theta']
    inv = 1.0 / theta ** torch.arange(0, 1, 2 * 3 / rope_dim, dtype=torch.float32)
    for mod in vae.modules():
        if hasattr(mod, 'inv_freq') and getattr(mod, 'inv_freq').is_meta:
            assert mod.inv_freq.shape == inv.shape
            mod.inv_freq = inv.to(device)

    left = [n for n, t in (*vae.decoder.named_parameters(),
                           *vae.decoder.named_buffers(),
                           *vae.post_quant_conv.named_parameters()) if t.is_meta]
    if left:
        raise RuntimeError(f'FAST8 VAE has uninitialized meta tensors: {left[:8]}')

    vae = vae.eval().requires_grad_(False)
    vae.fast_decoder = True
    print(f'FAST8 video VAE loaded: {loaded} tensors, '
          f'decoder params {sum(p.numel() for p in vae.decoder.parameters()) / 1e6:.1f}M, '
          f'vram {torch.cuda.memory_allocated() / 1e9:.2f} GB')
    return vae
