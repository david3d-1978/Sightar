"""Central model-path resolution for the Realita NVFP4 engine.

Two model-root layouts are supported:

1. Flat / ComfyUI-style root (recommended for the node project):
     <root>/diffusion_models/minimax_h3_sensenova_realita_v1_pruned_svdquant_nvfp4.safetensors
     <root>/vae/fast-8L/{decoder.safetensors,config.json}
     <root>/vae/{config.json,minimax_h3_video_vae_int8_convrot.safetensors}
     <root>/audio_vae/{diffusion_pytorch_model.safetensors,config.json}
     <root>/tokenizer/...
     <root>/processor/...
     <root>/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors

2. Development layout (this repository's current checkpoints/ folder):
     <root>/h3-realtime/diffusion_models/...safetensors
     <root>/h3-realtime/vae/fast-8L/...
     <root>/official-assets/{audio_vae,tokenizer,processor,vae/config.json}

Resolution order for each component: explicit argument > environment variable >
first existing candidate in the above layouts > legacy dev-machine path.

Environment overrides:
  REALITA_MODEL_ROOT          root directory (default: <repo>/checkpoints)
  REALITA_DIT_PATH            SVDQuant NVFP4 DiT safetensors
  REALITA_FAST8_VAE_PATH      FAST8 8L decoder safetensors
  REALITA_TE_PATH             Qwen3-VL nvfp4_awq text encoder safetensors
  REALITA_VIDEO_VAE_PATH      official video VAE int8 convrot safetensors
  REALITA_VIDEO_VAE_CONFIG    official video VAE config.json
  REALITA_AUDIO_VAE_DIR       audio VAE directory (config + weights)
  REALITA_TOKENIZER_DIR       tokenizer directory
  REALITA_PROCESSOR_DIR       processor directory
  REALITA_TE_CONFIG           Qwen3-VL config json (default refs/text_encoder__config.json)
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]

DIT_BASENAME = "minimax_h3_sensenova_realita_v1_pruned_svdquant_nvfp4.safetensors"
FAST8_DECODER_BASENAME = "decoder.safetensors"
VIDEO_VAE_INT8_BASENAME = "minimax_h3_video_vae_int8_convrot.safetensors"
TE_BASENAMES = (
    "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    "qwen3vl_32b_minimax_h3_nvfp4_convrot.safetensors",
)

_LEGACY_TE = Path(r"C:\ComfyUI_Data\models\text_encoders\qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")
_LEGACY_VIDEO_VAE = Path(r"C:\ComfyUI_Data\models\vae\minimax_h3_video_vae_int8_convrot.safetensors")


def _arg_path(value) -> Path | None:
    if value is None or value == "":
        return None
    return Path(value).expanduser()


def _env_path(name: str) -> Path | None:
    value = os.environ.get(name)
    return Path(value).expanduser() if value else None


def _pick_file(*candidates: Path) -> Path:
    for cand in candidates:
        if cand.is_file():
            return cand
    return candidates[0]


def _pick_dir(*candidates: Path) -> Path:
    for cand in candidates:
        if cand.is_dir():
            return cand
    return candidates[0]


@dataclass(frozen=True)
class ModelPaths:
    model_root: Path
    refs_dir: Path
    dit_path: Path
    fast8_dir: Path
    fast8_decoder: Path
    fast8_config: Path
    audio_vae_dir: Path
    tokenizer_dir: Path
    processor_dir: Path
    video_vae_config: Path
    video_vae_dir: Path
    video_vae_int8: Path
    te_weights: Path
    te_config: Path

    def require(self, *, dit: bool = False, fast8: bool = False,
                audio_vae: bool = False, video_vae_int8: bool = False,
                video_vae_config: bool = False, te: bool = False,
                tokenizer: bool = False, processor: bool = False) -> "ModelPaths":
        checks: list[tuple[bool, Path | list[Path], str]] = []
        if dit:
            checks.append((self.dit_path.is_file(), self.dit_path, "DiT"))
        if fast8:
            checks.append((self.fast8_decoder.is_file(), self.fast8_decoder, "FAST8 VAE decoder"))
        if audio_vae:
            checks.append((self.audio_vae_dir.is_dir(), self.audio_vae_dir, "audio VAE dir"))
        if video_vae_int8:
            checks.append((self.video_vae_int8.is_file(), self.video_vae_int8, "int8 video VAE"))
        if video_vae_config:
            checks.append((self.video_vae_config.is_file(), self.video_vae_config, "video VAE config"))
        if te:
            checks.append((self.te_weights.is_file(), self.te_weights, "text encoder weights"))
            checks.append((self.te_config.is_file(), self.te_config, "text encoder config"))
        if tokenizer:
            checks.append((self.tokenizer_dir.is_dir(), self.tokenizer_dir, "tokenizer dir"))
        if processor:
            checks.append((self.processor_dir.is_dir(), self.processor_dir, "processor dir"))
        missing = [f"{label}: {path}" for ok, path, label in checks if not ok]
        if missing:
            raise FileNotFoundError(
                "Realita model files not found (set REALITA_MODEL_ROOT or pass "
                "model_root=...):\n  " + "\n  ".join(missing)
            )
        return self

    def summary(self) -> str:
        return (
            f"model_root={self.model_root}\n"
            f"  dit={self.dit_path}\n"
            f"  fast8_decoder={self.fast8_decoder}\n"
            f"  audio_vae_dir={self.audio_vae_dir}\n"
            f"  video_vae_config={self.video_vae_config}\n"
            f"  video_vae_int8={self.video_vae_int8}\n"
            f"  te_weights={self.te_weights}\n"
            f"  tokenizer_dir={self.tokenizer_dir}\n"
            f"  processor_dir={self.processor_dir}"
        )


def resolve_paths(
    model_root=None,
    *,
    dit=None,
    fast8_decoder=None,
    te_weights=None,
    video_vae_int8=None,
    video_vae_config=None,
    audio_vae_dir=None,
    tokenizer_dir=None,
    processor_dir=None,
    te_config=None,
) -> ModelPaths:
    root_arg = model_root or os.environ.get("REALITA_MODEL_ROOT")
    if root_arg:
        root = Path(root_arg).expanduser()
    else:
        root = REPO_ROOT / "checkpoints"
    root = root.resolve() if root.exists() else root

    dit_path = _arg_path(dit) or _env_path("REALITA_DIT_PATH") or _pick_file(
        root / "diffusion_models" / DIT_BASENAME,
        root / "h3-realtime" / "diffusion_models" / DIT_BASENAME,
    )
    fast8_decoder_path = _arg_path(fast8_decoder) or _env_path("REALITA_FAST8_VAE_PATH") or _pick_file(
        root / "vae" / "fast-8L" / FAST8_DECODER_BASENAME,
        root / "h3-realtime" / "vae" / "fast-8L" / FAST8_DECODER_BASENAME,
    )
    fast8_dir = fast8_decoder_path.parent
    audio_dir = _arg_path(audio_vae_dir) or _env_path("REALITA_AUDIO_VAE_DIR") or _pick_dir(
        root / "audio_vae",
        root / "official-assets" / "audio_vae",
    )
    tok_dir = _arg_path(tokenizer_dir) or _env_path("REALITA_TOKENIZER_DIR") or _pick_dir(
        root / "tokenizer",
        root / "official-assets" / "tokenizer",
    )
    proc_dir = _arg_path(processor_dir) or _env_path("REALITA_PROCESSOR_DIR") or _pick_dir(
        root / "processor",
        root / "official-assets" / "processor",
    )
    vv_cfg = _arg_path(video_vae_config) or _env_path("REALITA_VIDEO_VAE_CONFIG") or _pick_file(
        root / "vae" / "config.json",
        root / "official-assets" / "vae" / "config.json",
    )
    vv_int8 = _arg_path(video_vae_int8) or _env_path("REALITA_VIDEO_VAE_PATH") or _pick_file(
        root / "vae" / VIDEO_VAE_INT8_BASENAME,
        _LEGACY_VIDEO_VAE,
    )
    te_candidates: list[Path] = []
    if te_weights is not None:
        te_path = _arg_path(te_weights)
    else:
        env_te = _env_path("REALITA_TE_PATH")
        if env_te is not None:
            te_path = env_te
        else:
            for name in TE_BASENAMES:
                te_candidates.append(root / "text_encoders" / name)
            te_candidates.append(_LEGACY_TE)
            te_path = _pick_file(*te_candidates)
    te_cfg = _arg_path(te_config) or _env_path("REALITA_TE_CONFIG") or (
        REPO_ROOT / "refs" / "text_encoder__config.json"
    )
    return ModelPaths(
        model_root=root,
        refs_dir=REPO_ROOT / "refs",
        dit_path=dit_path,
        fast8_dir=fast8_dir,
        fast8_decoder=fast8_decoder_path,
        fast8_config=fast8_dir / "config.json",
        audio_vae_dir=audio_dir,
        tokenizer_dir=tok_dir,
        processor_dir=proc_dir,
        video_vae_config=vv_cfg,
        video_vae_dir=vv_cfg.parent,
        video_vae_int8=vv_int8,
        te_weights=te_path,
        te_config=te_cfg,
    )


def default_paths() -> ModelPaths:
    """Resolve paths from the current environment (call per use, not cached)."""
    return resolve_paths()
