"""High-level Realita NVFP4 engine API (stage-0 integration layer).

Owns model/path resolution, staged model loading with memory release, prompt &
reference-encoding caches (memory + optional disk), and a single-call generate
interface returning canonical video/audio tensors. Intended to be embedded by
scripts and the ComfyUI custom-node worker.

Loading order is staged to keep peak VRAM low on a single 32 GB GPU:
  1. Prompt encoding via Qwen3-VL TE (16.5 GB) is done first and TE is evicted.
  2. Reference-image encoding via the official int8 video VAE (5.25 GB) is
     done next; with FAST8 decode enabled the official VAE is released after
     encoding (unless release_reference_vae=False).
  3. Generation models (DiT 13 GB + FAST8 1.1 GB + audio VAE 0.6 GB) are loaded
     and kept resident across generate() calls.
All caches are keyed by content digests; repeated prompts/images/audio skip
the corresponding encoder loads entirely.
"""
from __future__ import annotations

import gc
import hashlib
import os
import tempfile
import threading
import time
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

import torch

from .paths import ModelPaths, REPO_ROOT, resolve_paths

_RNG_WARMED = False


def warm_cuda_runtime() -> None:
    """Pay the one-time CUDA RNG/kernel warm-up while VRAM is still empty.

    On Windows the first torch.randn/zeros after GPU memory reaches ~75-80%
    occupancy can stall for 8-17 s; warming at low occupancy avoids that.
    """
    global _RNG_WARMED
    if _RNG_WARMED:
        return
    if torch.cuda.is_available():
        torch.randn(1, device="cuda")
        torch.cuda.synchronize()
        _RNG_WARMED = True


@dataclass
class EngineConfig:
    device: str = "cuda"
    use_fast8_vae: bool = True
    # With FAST8 decode the official 3.2 GB (5.25 GB dequantized fp16) int8
    # video VAE is only needed for reference-image encoding. Releasing it after
    # encoding saves ~5.25 GB steady-state VRAM; set False to keep it resident
    # for fast repeated reference-image changes.
    release_reference_vae: bool = True
    defer_audio: bool = True
    overlap: bool = False
    reuse_last_step_kv: bool = False
    chunk_timing: bool = False
    cache_dir: str | Path | None = None
    warm_runtime: bool = True
    preload_modules: bool = True
    keep_prompt_cache_in_memory: bool = True
    preload_conditions: tuple[tuple[str, str], ...] = ()
    keep_reference_cache_in_memory: bool = True
    # Fixed (x, y) in output pixels. Keeps the reference VAE resident.
    mouth_center: tuple[int, int] | None = None
    mouth_size: int = 224
    sink_chunk_num: int = 1
    fast8_overlap: int = 64
    source_pcm: bool = False
    stream_rgb8: bool = False  # deliver uint8 NCTHW to on_chunk, keep normal output float

    def __post_init__(self):
        if self.sink_chunk_num not in (0, 1) or self.fast8_overlap not in (32, 64):
            raise ValueError("Expected sink 0/1 and FAST8 minimum overlap 32/64")
        if self.mouth_center is not None:
            if not self.use_fast8_vae or self.mouth_size not in (224, 256):
                raise ValueError("Mouth refinement needs FAST8 and size 224 or 256")


@dataclass
class GenerationResult:
    video: torch.Tensor       # [1, 3, T, H, W] float32 CPU in [0, 1]
    audio: torch.Tensor       # [1, 2, S] float32 CPU at sample_rate
    sample_rate: int
    num_frames: int
    height: int
    width: int
    seed: int
    elapsed: float = 0.0
    timings: dict = field(default_factory=dict)

    def frames_bhwc(self) -> torch.Tensor:
        """[T, H, W, 3] float32 CPU view (ComfyUI-friendly frame stack)."""
        return self.video[0].permute(1, 2, 3, 0).contiguous()


def _sha_bytes(h, data: bytes) -> None:
    h.update(len(data).to_bytes(8, "little"))
    h.update(data)


def _key_digest(*parts) -> str:
    h = hashlib.sha256()
    for part in parts:
        if isinstance(part, bytes):
            _sha_bytes(h, part)
        elif isinstance(part, str):
            _sha_bytes(h, part.encode("utf-8"))
        elif isinstance(part, (tuple, list)):
            h.update(b"T")
            for item in part:
                h2 = hashlib.sha256()
                h2.update(_key_digest(item).encode("ascii"))
                h.update(h2.digest())
        else:
            _sha_bytes(h, repr(part).encode("utf-8"))
    return h.hexdigest()


def _image_digest(img) -> str:
    h = hashlib.sha256()
    _sha_bytes(h, f"{img.width}x{img.height}:{img.mode}".encode("ascii"))
    _sha_bytes(h, img.tobytes())
    return h.hexdigest()


def _waveform_digest(wav: torch.Tensor) -> str:
    t = wav.detach().to("cpu", torch.float32).contiguous()
    h = hashlib.sha256()
    _sha_bytes(h, repr(tuple(t.shape)).encode("ascii"))
    _sha_bytes(h, t.numpy().tobytes())
    return h.hexdigest()


class RealitaEngine:
    """Single-process Realita NVFP4 generator (RefA2VA / RefA2V)."""

    SAMPLE_RATE = 32000

    def __init__(
        self,
        config: EngineConfig | None = None,
        paths: ModelPaths | None = None,
        model_root: str | Path | None = None,
    ) -> None:
        self.config = config or EngineConfig()
        self.paths = paths or resolve_paths(model_root)
        self.device = torch.device(self.config.device)
        self._lock = threading.RLock()

        self.transformer = None
        self.audio_vae = None
        self.video_vae = None    # official int8 video VAE (ref encode / fallback decode)
        self.fast_vae = None     # FAST8 8L streaming decoder
        self._pipe = None

        self._prompt_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self._refimg_cache: dict[str, tuple[torch.Tensor, list[tuple[int, int, int]]]] = {}
        self._last_resized = None
        self._refaudio_cache: dict[str, torch.Tensor] = {}

        self.stats = {
            "prompt_cache_hits": 0, "prompt_cache_misses": 0,
            "refimg_cache_hits": 0, "refimg_cache_misses": 0,
            "refaudio_cache_hits": 0, "refaudio_cache_misses": 0,
        }
        if self.config.warm_runtime and self.device.type == "cuda":
            warm_cuda_runtime()
        if self.config.preload_modules:
            self._preload_modules()

    @staticmethod
    def _preload_modules() -> None:
        """Import pipeline modules up front (one-time ~4 s CPU cost) so the
        first generate() call does not include Python import latency."""
        try:
            from .upstream.pipeline import PreparedInput, SenseNovaRealitaPipeline  # noqa: F401
            from .upstream.packing import (  # noqa: F401
                ImageReferenceGeometry, audio_latent_num_frames,
                video_latent_num_frames,
            )
            from .upstream.scheduler import RenoiseScheduler  # noqa: F401
            from .upstream.vae_handler import VAEHandler  # noqa: F401
            from .upstream_shims import H3Task, InferenceConfig  # noqa: F401
        except Exception:
            pass

    # ---- model lifecycle ----

    @property
    def loaded(self) -> dict:
        return {
            "transformer": self.transformer is not None,
            "audio_vae": self.audio_vae is not None,
            "fast8_vae": self.fast_vae is not None,
            "reference_video_vae": self.video_vae is not None,
        }

    def vram_gb(self) -> float:
        if self.device.type != "cuda":
            return 0.0
        return torch.cuda.memory_allocated(self.device) / 1e9

    def _log(self, msg: str) -> None:
        print(f"[engine] {msg}", flush=True)

    def _release_video_vae(self) -> None:
        if self.video_vae is not None and self.config.use_fast8_vae:
            self.video_vae = None
            gc.collect()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            self._log(f"released reference video VAE, vram {self.vram_gb():.2f} GB")

    def _ensure_video_vae(self):
        packed = (self.config.mouth_center is not None
                  and os.getenv("REALITA_VAE_GRAPH", "0") != "0"
                  and os.getenv("REALITA_VAE_FUSED") == "fp8all")
        if self.video_vae is None:
            self.paths.require(video_vae_int8=True, video_vae_config=True)
            from .video_vae_loader import load_video_vae_int8
            t0 = time.perf_counter()
            self.video_vae = load_video_vae_int8(
                path=str(self.paths.video_vae_int8),
                device=self.device,
                config_path=str(self.paths.video_vae_config),
            )
            if packed:
                from .vae_fused import stage_local_ffn
                stage_local_ffn(self.video_vae)
                torch.cuda.empty_cache()
            self._log(f"loaded reference video VAE in {time.perf_counter() - t0:.2f}s")
        elif not packed and getattr(self.video_vae, "_local_offloaded", False):
            # Never evict again once a graph could reference the original weights.
            for block in self.video_vae.decoder.transformer_blocks:
                block.ff.to(self.device)
            self.video_vae._local_offloaded = False
        return self.video_vae

    def _ensure_audio_vae(self):
        if self.audio_vae is None:
            self.paths.require(audio_vae=True)
            from .official_vae import load_audio_vae
            t0 = time.perf_counter()
            self.audio_vae = load_audio_vae(
                device=self.device, folder=str(self.paths.audio_vae_dir))
            self._log(f"loaded audio VAE in {time.perf_counter() - t0:.2f}s")
        return self.audio_vae

    def _ensure_generation_models(self) -> None:
        from .svdquant_loader import load_realita_transformer_svdquant
        if self.transformer is None:
            self.paths.require(dit=True)
            t0 = time.perf_counter()
            self.transformer = load_realita_transformer_svdquant(
                path=str(self.paths.dit_path), device=self.device)
            self._log(f"loaded DiT in {time.perf_counter() - t0:.2f}s")
        self._ensure_audio_vae()
        if self.config.use_fast8_vae:
            if self.fast_vae is None:
                self.paths.require(fast8=True, video_vae_config=True)
                from .fast_vae_loader import load_fast8_video_vae
                t0 = time.perf_counter()
                self.fast_vae = load_fast8_video_vae(
                    path=str(self.paths.fast8_decoder),
                    device=self.device,
                    config_path=str(self.paths.video_vae_config),
                )
                if self.config.fast8_overlap != 64:
                    self.fast_vae.enable_tiling(
                        tile_sample_min_overlap_height=self.config.fast8_overlap,
                        tile_sample_min_overlap_width=self.config.fast8_overlap,
                    )
                self._log(f"loaded FAST8 VAE in {time.perf_counter() - t0:.2f}s")
        if not self.config.use_fast8_vae or self.config.mouth_center is not None:
            self._ensure_video_vae()
        self._log(f"generation models resident, vram {self.vram_gb():.2f} GB")

    def unload(self, *, free_caches: bool = False) -> None:
        """Drop all resident GPU models (and optionally in-memory caches)."""
        with self._lock:
            self._pipe = None
            self.transformer = None
            self.audio_vae = None
            self.video_vae = None
            self.fast_vae = None
            try:
                from .vae_graph import GRAPHS as _VAE_GRAPHS
                _VAE_GRAPHS.clear()
            except Exception:
                pass
            if free_caches:
                self._prompt_cache.clear()
                self._refimg_cache.clear()
                self._last_resized = None
                self._refaudio_cache.clear()
            gc.collect()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            self._log(f"unloaded models, vram {self.vram_gb():.2f} GB")

    # ---- cache helpers ----

    def _cache_path(self, kind: str, digest: str) -> Path | None:
        if not self.config.cache_dir:
            return None
        folder = Path(self.config.cache_dir) / kind
        folder.mkdir(parents=True, exist_ok=True)
        return folder / f"{digest}.pt"

    @staticmethod
    def _disk_store(path, payload):
        # A cancelled warmup must not leave a partially readable condition.
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            name = Path(tmp.name)
        try:
            torch.save(payload, name)
            name.replace(path)
        finally:
            name.unlink(missing_ok=True)

    def _disk_load(self, path: Path | None):
        if path is None or not path.is_file():
            return None
        try:
            return torch.load(path, map_location="cpu", weights_only=True)
        except Exception as exc:
            self._log(f"warning: ignoring unreadable cache {path}: {exc}")
            return None

    # ---- inputs ----

    @staticmethod
    def _coerce_image(item):
        from PIL import Image
        import numpy as np
        if isinstance(item, (str, Path)):
            return Image.open(item).convert("RGB")
        if isinstance(item, Image.Image):
            return item.convert("RGB")
        if isinstance(item, np.ndarray):
            arr = item
            if arr.ndim == 3 and arr.shape[-1] in (1, 3, 4):
                return Image.fromarray(arr.astype("uint8")).convert("RGB")
            raise ValueError("numpy reference image must be HxWxC uint8")
        if torch.is_tensor(item):
            t = item.detach().cpu()
            if t.ndim == 4:
                t = t[0]
            if t.ndim == 3 and t.shape[0] in (1, 3, 4) and t.shape[-1] not in (1, 3, 4):
                t = t.permute(1, 2, 0)
            if t.dtype.is_floating_point:
                t = (t.clamp(0, 1) * 255).round().to(torch.uint8)
            else:
                t = t.to(torch.uint8)
            return Image.fromarray(t.numpy()).convert("RGB")
        raise TypeError(f"unsupported reference image type: {type(item)!r}")

    def _prepare_images(self, reference_image, width: int, height: int):
        if reference_image is None:
            raise ValueError("reference_image is required")
        items = reference_image if isinstance(reference_image, (list, tuple)) else [reference_image]
        if not items:
            raise ValueError("at least one reference image is required")
        images = []
        for item in items:
            if self.config.keep_reference_cache_in_memory and isinstance(item, (str, Path)):
                # Hash the compressed bytes so replacing the photo in place is safe.
                # Bound this cache to one resized image, independent of source resolution.
                from io import BytesIO
                from PIL import Image
                raw = Path(item).read_bytes()
                key = (hashlib.sha256(raw).digest(), width, height)
                if self._last_resized is None or self._last_resized[0] != key:
                    with Image.open(BytesIO(raw)) as src:
                        resized = src.convert("RGB").resize((width, height))
                    self._last_resized = (key, resized)
                images.append(self._last_resized[1].copy())
                continue
            img = self._coerce_image(item)
            # Match the existing scripts' preprocessing: resize to target
            # canvas and convert to RGB before both TE and VAE encoding.
            images.append(img.resize((width, height)))
        return images

    @staticmethod
    def _coerce_waveform(src) -> torch.Tensor:
        """Return float32 CPU waveform [C<=2, S] at 32 kHz."""
        if isinstance(src, (str, Path)):
            import soundfile as sf
            data, sr = sf.read(str(src), dtype="float32", always_2d=True)
            wav = torch.from_numpy(data.T.copy()).contiguous()  # [C, S]
            if sr != 32000:
                try:
                    import torchaudio.functional as AF
                except Exception as exc:  # pragma: no cover
                    raise RuntimeError(
                        "torchaudio is required to resample non-32kHz audio") from exc
                wav = AF.resample(wav, sr, 32000)
            if wav.shape[0] > 2:
                wav = wav[:2]
            return wav.float()
        if torch.is_tensor(src):
            t = src.detach().cpu().float()
            if t.ndim == 1:
                t = t[None, :]
            elif t.ndim == 3:
                t = t[0]
            elif t.ndim == 2:
                if t.shape[0] > 2 and t.shape[1] <= 2:
                    t = t.T
            else:
                raise ValueError(f"unsupported audio tensor shape {tuple(t.shape)}")
            if t.shape[0] > 2:
                t = t[:2]
            if t.shape[-1] == 0:
                raise ValueError("audio input is empty")
            return t.contiguous()
        raise TypeError(f"unsupported audio input type: {type(src)!r}")

    # ---- prompt / reference encoding with caches ----

    def _get_prompt_block(self, digest: str):
        if self.config.keep_prompt_cache_in_memory:
            blk = self._prompt_cache.get(digest)
            if blk is not None:
                return blk
        obj = self._disk_load(self._cache_path("prompt", digest))
        if obj is not None:
            blk = (obj["embeds"].to("cpu", torch.bfloat16), obj["tags"].to("cpu", torch.long))
            if self.config.keep_prompt_cache_in_memory:
                self._prompt_cache[digest] = blk
            return blk
        return None

    def _save_prompt_block(self, digest: str, block) -> None:
        blk = (block[0].detach().to("cpu", torch.bfloat16),
               block[1].detach().to("cpu", torch.long))
        if self.config.keep_prompt_cache_in_memory:
            self._prompt_cache[digest] = blk
        path = self._cache_path("prompt", digest)
        if path is not None:
            self._disk_store(path, {"embeds": blk[0], "tags": blk[1]})

    def _ensure_prompt_blocks(
        self, global_text: str, motions: Sequence[str], task: str,
        images, return_hits: bool = False, *, extra_portraits=(), stage_encoder=False,
    ):
        img_digests = tuple(_image_digest(img) for img in images)
        audio_refs = int(task == "refa2va")
        specs = [("global", global_text, img_digests, audio_refs)]
        specs += [("motion", text) for text in motions]
        requested = len(specs)
        # Stage the other fixed modes during the same text encoder load.
        # Extra blocks stay on CPU and never enter this request's layout.
        for extra_prompt, extra_motion in self.config.preload_conditions:
            for spec in (("global", extra_prompt, img_digests, audio_refs), ("motion", extra_motion)):
                if spec not in specs:
                    specs.append(spec)
        # Batch single-image RefA2V profiles through one encoder load.
        portraits = {img_digests: images}
        globals_only = [s for s in specs if s[0] == "global"]
        for other in extra_portraits:
            key = tuple(_image_digest(img) for img in other)
            if key not in portraits:
                portraits[key] = other
                specs.extend(("global", s[1], key, audio_refs) for s in globals_only)
        digests = [_key_digest("prompt", *spec) for spec in specs]
        blocks = [self._get_prompt_block(d) for d in digests]
        hits = sum(1 for b in blocks if b is not None)
        requested_hits = sum(b is not None for b in blocks[:requested])

        if hits < len(blocks):
            from .te_encoder import PromptEncoder
            self.paths.require(te=True, tokenizer=True, processor=True)
            t0 = time.perf_counter()
            if stage_encoder and (self.transformer is not None or self.video_vae is not None):
                self.unload(free_caches=False)
            enc = PromptEncoder(device=self.device, paths=self.paths)
            try:
                for idx, (spec, existing) in enumerate(zip(specs, blocks)):
                    if existing is not None:
                        continue
                    if spec[0] == "global":
                        blk = enc.encode_reference_prompt(spec[1], portraits[spec[2]], audio_refs)
                    else:
                        blk = enc.encode_text(spec[1])
                    self._save_prompt_block(digests[idx], blk)
                    blocks[idx] = self._prompt_cache.get(digests[idx]) or (
                        blk[0].detach().to("cpu", torch.bfloat16),
                        blk[1].detach().to("cpu", torch.long),
                    )
            finally:
                del enc
                gc.collect()
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
            self._log(f"encoded {len(blocks) - hits}/{len(blocks)} prompt blocks "
                      f"in {time.perf_counter() - t0:.2f}s (TE evicted)")

        self.stats["prompt_cache_hits"] += hits
        self.stats["prompt_cache_misses"] += len(blocks) - hits
        if return_hits:
            return blocks[:requested], requested_hits, requested - requested_hits
        return blocks[:requested]

    def prepare_portraits(self, portraits, prompt, motion, width, height):
        """Stage all missing RefA2V conditions before loading the generation models."""
        with self._lock:
            sets = [self._prepare_images(img, width, height) for img in portraits]
            if not sets:
                return
            self._ensure_prompt_blocks(prompt, [motion.strip()], "refa2v", sets[0],
                                       extra_portraits=sets[1:], stage_encoder=True)
            for images in sets:
                self._ensure_reference_images(images, width, height)

    def _get_refimg_cache(self, digest: str):
        if self.config.keep_reference_cache_in_memory:
            item = self._refimg_cache.get(digest)
            if item is not None:
                return item
        obj = self._disk_load(self._cache_path("refimg", digest))
        if obj is not None:
            item = (obj["clean_reference"].to("cpu", torch.float32),
                    [tuple(int(v) for v in g) for g in obj["geometries"]])
            if self.config.keep_reference_cache_in_memory:
                self._refimg_cache[digest] = item
            return item
        return None

    def _ensure_reference_images(self, images, width: int, height: int):
        from .upstream.packing import ImageReferenceGeometry
        from .upstream.pipeline import SenseNovaRealitaPipeline

        digest = _key_digest("refimg", tuple(_image_digest(img) for img in images))
        item = self._get_refimg_cache(digest)
        if item is None:
            self.stats["refimg_cache_misses"] += 1
            self._ensure_video_vae()
            shell = types.SimpleNamespace(
                device=self.device,
                vae=types.SimpleNamespace(vae=self.video_vae),
            )
            t0 = time.perf_counter()
            with torch.no_grad():
                clean, refs = SenseNovaRealitaPipeline._encode_reference_images(shell, images)
            geoms = [(int(g.latent_height), int(g.latent_width), int(g.num_latent_frames))
                     for g in refs]
            item = (clean.detach().to("cpu", torch.float32), geoms)
            if self.config.keep_reference_cache_in_memory:
                self._refimg_cache[digest] = item
            path = self._cache_path("refimg", digest)
            if path is not None:
                self._disk_store(path, {"clean_reference": item[0], "geometries": geoms})
            self._log(f"encoded reference image(s) in {time.perf_counter() - t0:.2f}s")
            if (self.config.use_fast8_vae and self.config.release_reference_vae
                    and self.config.mouth_center is None):
                self._release_video_vae()
        else:
            self.stats["refimg_cache_hits"] += 1
        clean_cpu, geoms = item
        references = [ImageReferenceGeometry(h, w, t) for h, w, t in geoms]
        return clean_cpu.to(self.device), references

    def _encode_reference_audio_raw(self, wav: torch.Tensor) -> torch.Tensor:
        """Mirror pipeline.VAEHandler.encode_audio_rows on [C,S] waveform."""
        from .upstream.vae_handler import VAEHandler
        audio = wav.to(self.device, torch.float32)
        if audio.shape[0] == 1:
            audio = audio.expand(2, -1)
        proxy = types.SimpleNamespace(audio_vae=self.audio_vae)
        with torch.no_grad():
            latents = VAEHandler.encode_audio_rows(
                proxy, audio.unsqueeze(1).contiguous())
        return latents.detach().to("cpu", torch.float32)

    def _ensure_reference_audio(self, wav: torch.Tensor) -> torch.Tensor:
        digest = _key_digest("refaudio", _waveform_digest(wav))
        if self.config.keep_reference_cache_in_memory:
            cached = self._refaudio_cache.get(digest)
        else:
            cached = None
        if cached is None:
            obj = self._disk_load(self._cache_path("refaudio", digest))
            if obj is not None:
                cached = obj["latents"].to("cpu", torch.float32)
        if cached is None:
            self.stats["refaudio_cache_misses"] += 1
            self._ensure_audio_vae()
            t0 = time.perf_counter()
            cached = self._encode_reference_audio_raw(wav)
            if self.config.keep_reference_cache_in_memory:
                self._refaudio_cache[digest] = cached
            path = self._cache_path("refaudio", digest)
            if path is not None:
                torch.save({"latents": cached}, path)
            self._log(f"encoded reference audio in {time.perf_counter() - t0:.2f}s")
        else:
            self.stats["refaudio_cache_hits"] += 1
        return cached.to(self.device)

    def _normalize_target_audio(self, wav: torch.Tensor, num_audio_latents: int) -> torch.Tensor:
        """Mirror upstream pipeline._normalize_target_audio for RefA2V."""
        import torch.nn.functional as F
        audio = wav.to(self.device, torch.float32)
        if audio.shape[0] not in (1, 2) or not audio.shape[-1]:
            raise ValueError("target audio must be mono/stereo nonempty")
        target_samples = num_audio_latents * int(self.audio_vae.hop_length)
        audio = audio[..., :target_samples]
        audio = F.pad(
            audio, (0, max(0, target_samples - audio.shape[-1])))
        audio = audio.expand(2, -1) if audio.shape[0] == 1 else audio[:2]
        return audio.unsqueeze(1).contiguous()

    # ---- generation ----

    def generate(
        self,
        *,
        prompt: str,
        reference_image,
        motion_prompt: str | Sequence[str] | None = None,
        motion_segment_starts: Sequence[int] | None = None,
        num_frames: int = 124,
        height: int = 640,
        width: int = 384,
        seed: int = 42,
        task: str = "refa2va",
        reference_audio=None,
        target_audio=None,
        progress: Callable[[int, int], None] | None = None,
        scheduler=None,
        on_chunk=None,
    ) -> GenerationResult | None:
        """With on_chunk(index, video_parts, audio_parts), deliver stable CPU
        tensors incrementally instead of retaining a clip. Empty tuples are
        possible during lookahead. The last callback includes decoder tails.
        """
        from .upstream.pipeline import PreparedInput, SenseNovaRealitaPipeline
        from .upstream.packing import (
            audio_latent_num_frames, video_latent_num_frames,
        )
        from .upstream.scheduler import RenoiseScheduler
        from .upstream.vae_handler import VAEHandler
        from .upstream_shims import H3Task, InferenceConfig

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a nonempty string")
        if task not in ("refa2va", "refa2v"):
            raise NotImplementedError(f"task {task!r} is not supported by the engine yet")
        num_frames = int(num_frames)
        height = int(height)
        width = int(width)
        if num_frames % 17 != 5:
            raise ValueError(f"num_frames must have form 17*n+5, got {num_frames}")
        if height % 32 or width % 32:
            raise ValueError("height and width must be multiples of 32")
        if isinstance(motion_prompt, str):
            motions = [motion_prompt]
        elif motion_prompt is None:
            motions = [prompt]
        else:
            motions = list(motion_prompt)
        motions = [m.strip() if isinstance(m, str) else "" for m in motions]
        if not motions or not all(motions):
            raise ValueError("motion_prompt(s) must be nonempty strings")
        if motion_segment_starts is None:
            if len(motions) != 1:
                raise ValueError("motion_segment_starts is required for multiple motion prompts")
            segment_starts = (0,)
        else:
            segment_starts = tuple(int(v) for v in motion_segment_starts)
            if len(segment_starts) != len(motions):
                raise ValueError("motion_segment_starts length must match motion prompts")
        if task == "refa2va":
            if reference_audio is None:
                raise ValueError("reference_audio is required for task='refa2va'")
            if target_audio is not None:
                raise ValueError("target_audio is only valid for task='refa2v'")
        else:
            if target_audio is None:
                raise ValueError("target_audio (driving audio) is required for task='refa2v'")
            if reference_audio is not None:
                raise ValueError("reference_audio is not used for task='refa2v'")

        with self._lock:
            t_start = time.perf_counter()
            timings: dict[str, float] = {}

            images = self._prepare_images(reference_image, width, height)
            ref_wav = (self._coerce_waveform(reference_audio)
                       if task == "refa2va" else None)
            tgt_wav = (self._coerce_waveform(target_audio)
                       if task == "refa2v" else None)

            # 1) prompt encoding (TE staged + evicted)
            t0 = time.perf_counter()
            blocks = self._ensure_prompt_blocks(prompt, motions, task, images)
            timings["prompt_s"] = time.perf_counter() - t0

            # 2) reference image encoding (official VAE staged; released after)
            t0 = time.perf_counter()
            clean_reference, references = self._ensure_reference_images(
                images, width, height)
            timings["reference_image_s"] = time.perf_counter() - t0

            # 3) reference audio (RefA2VA)
            t0 = time.perf_counter()
            reference_audio_t = (
                self._ensure_reference_audio(ref_wav) if ref_wav is not None else None
            )
            timings["reference_audio_s"] = time.perf_counter() - t0

            # 4) generation models (DiT + audio VAE + FAST8/official video VAE)
            t0 = time.perf_counter()
            self._ensure_generation_models()
            timings["generation_load_s"] = time.perf_counter() - t0

            prompt_embeds = torch.cat(
                [b[0].to(self.device) for b in blocks], dim=1).to(torch.bfloat16)
            tag_blocks = tuple(b[1].to("cpu", torch.long) for b in blocks)
            geometry = torch.tensor(
                [
                    video_latent_num_frames(num_frames),
                    height // 16,
                    width // 16,
                    audio_latent_num_frames(num_frames),
                ],
                device=self.device,
                dtype=torch.long,
            )
            num_audio_latents = int(geometry[3])
            if task == "refa2v":
                target_audio_t = self._normalize_target_audio(
                    tgt_wav, num_audio_latents)
            else:
                target_audio_t = torch.empty(0, device=self.device)

            prepared = PreparedInput(
                prompt_embeds=prompt_embeds,
                tag_blocks=tag_blocks,
                geometry=geometry,
                references=references,
                clean_reference_video=clean_reference,
                reference_audio=reference_audio_t,
                segment_starts=segment_starts,
                num_frames=num_frames,
                task=H3Task(task),
                target_audio=target_audio_t,
            )

            handler = VAEHandler(
                self.video_vae, self.audio_vae,
                video_decode_vae=(self.fast_vae if self.config.use_fast8_vae else None),
            )
            handler.mouth_center = self.config.mouth_center
            handler.mouth_size = self.config.mouth_size
            handler.stream_rgb8 = self.config.stream_rgb8 and on_chunk is not None
            pipe = SenseNovaRealitaPipeline.__new__(SenseNovaRealitaPipeline)
            pipe.device = self.device
            pipe.dtype = torch.bfloat16
            pipe.config = InferenceConfig()
            if self.config.sink_chunk_num != 1:
                from .upstream_shims import AttentionConfig
                pipe.config = InferenceConfig(AttentionConfig(sink_chunk_num=self.config.sink_chunk_num))
            pipe.transformer = self.transformer
            pipe.vae = handler
            self._pipe = pipe

            if scheduler is None:
                scheduler = RenoiseScheduler()

            t0 = time.perf_counter()
            with torch.no_grad():
                out = pipe.generate(
                    prepared, scheduler, int(seed),
                    source_pcm=self.config.source_pcm and task == "refa2v",
                    overlap=bool(self.config.overlap),
                    defer_audio=bool(self.config.defer_audio),
                    reuse_last_step_kv=bool(self.config.reuse_last_step_kv),
                    chunk_timing=bool(self.config.chunk_timing),
                    progress=progress,
                    on_chunk=on_chunk,
                )
            if on_chunk is not None:
                return None
            timings["generate_s"] = time.perf_counter() - t0
            if out is None:
                raise RuntimeError("pipeline returned no output")
            video, audio = out
            video = video.detach().to("cpu", torch.float32).contiguous()
            audio = audio.detach().to("cpu", torch.float32).contiguous()
            if video.ndim != 5 or video.shape[1] != 3 or video.shape[2] != num_frames:
                raise RuntimeError(f"unexpected video shape {tuple(video.shape)}")
            timings["total_s"] = time.perf_counter() - t_start
            return GenerationResult(
                video=video,
                audio=audio,
                sample_rate=self.SAMPLE_RATE,
                num_frames=num_frames,
                height=height,
                width=width,
                seed=int(seed),
                elapsed=timings["total_s"],
                timings=timings,
            )

    # ---- warmup ----

    def warmup(
        self,
        *,
        num_frames: int = 124,
        height: int = 640,
        width: int = 384,
        num_reference_audio_latents: int = 180,
        prompt_tag_lengths: Sequence[int] = (1024, 256),
        load_models: bool = True,
    ) -> None:
        """Pre-load generation models and pre-allocate/commit the KV arena.

        On Windows, the first GPU allocation/kernel after reserving the ~4 GB
        static KV arena can stall ~6-7 s while the driver commits the memory.
        Calling warmup() at worker start makes that one-time cost explicit and
        leaves the arena blocks in the caching allocator for prompt reuse.
        """
        with self._lock:
            if self.device.type != "cuda":
                return
            warm_cuda_runtime()
            if load_models:
                self._ensure_generation_models()
            if self.transformer is None:
                return
            from .compressed_kv_cache import CompressedKVCache
            from .upstream.packing import (
                ImageReferenceGeometry, audio_latent_num_frames,
                video_latent_num_frames,
            )
            from .upstream.streaming import build_streaming_plan
            from .upstream_shims import AttentionConfig
            nlf = video_latent_num_frames(num_frames)
            nalf = audio_latent_num_frames(num_frames)
            lh, lw = height // 16, width // 16
            tags = tuple(torch.zeros(int(n), dtype=torch.long)
                         for n in prompt_tag_lengths)
            plan = build_streaming_plan(
                text_token_tags=tags,
                references=[ImageReferenceGeometry(latent_height=lh, latent_width=lw)],
                num_reference_audio_latents=int(num_reference_audio_latents),
                num_latent_frames=nlf,
                latent_height=lh,
                latent_width=lw,
                num_audio_latents=nalf,
                segment_starts=(0,),
                policy=AttentionConfig(),
            )
            t0 = time.perf_counter()
            cache = CompressedKVCache(
                num_blocks=len(self.transformer.blocks), plan=plan)
            cache._template_dtype = torch.bfloat16
            attn = self.transformer.blocks[0].attn
            cache.ensure_arena(1, attn.heads, attn.head_dim, self.device)
            # touch GPU so the driver commits the new arena pages now
            torch.cuda.synchronize(self.device)
            torch.zeros(1, device=self.device)
            torch.cuda.synchronize(self.device)
            del cache
            gc.collect()
            self._log(
                f"warmup done in {time.perf_counter() - t0:.2f}s "
                f"(reserved {torch.cuda.memory_reserved(self.device) / 1e9:.2f} GB)"
            )


__all__ = ["EngineConfig", "GenerationResult", "RealitaEngine",
           "warm_cuda_runtime"]
