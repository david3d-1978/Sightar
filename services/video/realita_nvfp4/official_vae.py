"""Official video+audio VAE loading (bypasses from_pretrained).

The comfy sol-VAE was rejected (see docs/02: structurally lossy repackage —
24 vs 36 ViT layers, grid artifacts). Official weights live in
checkpoints/official-assets/{vae,audio_vae} (~5GB video fp32, fp16 runtime).

from_pretrained is unusable because the shipped config carries
keep_in_fp32_modules which conflicts with low_cpu_mem_usage=False in
diffusers 0.40 — manual state_dict load validated 0 missing/0 unexpected.
"""
from __future__ import annotations

import glob
import json
import os

import torch
from safetensors import safe_open

from .paths import resolve_paths

ASSETS = str(resolve_paths().video_vae_config.parent.parent)


def _load_sharded(folder: str, device='cuda') -> dict:
    sd = {}
    shards = sorted(glob.glob(os.path.join(folder, 'diffusion_pytorch_model-0000*.safetensors')))
    if not shards:
        shards = [os.path.join(folder, 'diffusion_pytorch_model.safetensors')]
    for shard in shards:
        with safe_open(shard, framework='pt', device=str(device)) as f:
            for k in f.keys():
                sd[k] = f.get_tensor(k)
    return sd


def load_video_vae(device=torch.device("cuda"), dtype=torch.float32, folder: str | None = None):
    from diffusers import AutoencoderKLMiniMaxH3
    if folder is None:
        folder = str(resolve_paths().video_vae_dir)
    config_path = os.path.join(folder, 'config.json')
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f'official video VAE config not found: {config_path}')
    cfg = json.load(open(config_path))
    cfg.pop('_class_name', None)
    cfg.pop('_diffusers_version', None)
    vae = AutoencoderKLMiniMaxH3(**cfg)  # plain init: rope buffers materialize
    missing, unexpected = vae.load_state_dict(_load_sharded(folder), strict=False)
    assert not missing and not unexpected, (missing[:4], unexpected[:4])
    vae = vae.to(dtype).to(device).eval().requires_grad_(False)
    print(f'official video vae loaded ({len(vae.decoder.transformer_blocks)} vit layers), '
          f'vram {torch.cuda.memory_allocated() / 1e9:.2f} GB')
    return vae


def load_audio_vae(device=torch.device('cuda'), dtype=torch.float32, folder: str | None = None):
    from diffusers import AutoencoderKLMiniMaxH3Audio
    device = torch.device(device)
    if folder is None:
        folder = str(resolve_paths().require(audio_vae=True).audio_vae_dir)
    config_path = os.path.join(folder, 'config.json')
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f'audio VAE config not found: {config_path}')
    cfg = json.load(open(config_path))
    cfg.pop('_class_name', None)
    cfg.pop('_diffusers_version', None)
    with torch.device('meta'):
        vae = AutoencoderKLMiniMaxH3Audio(**cfg)
    missing, unexpected = vae.load_state_dict(_load_sharded(folder, device=device), strict=False, assign=True)
    assert not missing and not unexpected, (missing[:4], unexpected[:4])
    vae = vae.to(dtype=dtype, device=device).eval().requires_grad_(False)
    print(f'official audio vae loaded, vram {torch.cuda.memory_allocated() / 1e9:.2f} GB')
    return vae
