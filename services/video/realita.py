"""Realita NVFP4 implementation, with no HTTP, database or audio service dependencies."""

import hashlib
import math
import os
from itertools import chain, islice
import numpy as np

from . import Result, SAMPLE_RATE

PROMPT = """subject_definitions:
<Picture 1> is the reference portrait for [Shot 1].
<Subject 1> is the person in <Picture 1>.
<Audio 1> is the complete driving speech, retained unchanged.

summary:
[reference generation + audio reuse] A single unedited portrait shot of <Subject 1> speaking naturally to the camera.

retention_analysis:
<Picture 1>: preserve the composition, pose, background and lighting.
<Subject 1>: preserve identity, hair, facial features and clothing.
<Audio 1>: reuse the original speech with its exact timing.

detailed_description:
[Shot 1] Static Shot. The camera stays fixed. The speaker articulates in time with the original speech, with subtle expressions and natural blinking. Keep the face in focus.

overall_soundscape:
Original audio.

non_diegetic_music:
N/A"""
MOTION = """[Shot 1] Static Shot. <Subject 1> speaks in sync with <Audio 1>, with a relaxed expression, natural blinks and slight head movement. The mouth stays visible. During pauses the lips relax."""
IDLE_PROMPT = (
    PROMPT.replace("driving speech", "silent track")
    .replace(
        "speaking naturally to the camera",
        "listening quietly with lips closed and relaxed shoulders",
    )
    .replace("original speech", "silent recording")
    .replace(
        "The speaker articulates in time with the silent recording, with subtle expressions and natural blinking.",
        "The person listens quietly with lips gently closed, breathing softly and blinking naturally.",
    )
)
IDLE_MOTION = """[Shot 1] Static Shot. <Subject 1> listens attentively in silence, breathing gently and blinking naturally. The head remains nearly still while listening carefully. The lips stay softly closed without any speech throughout the shot."""


class RealitaBackend:
    name = "realita-nvfp4"
    batch_frames = 17
    idle_signature = (IDLE_PROMPT, IDLE_MOTION, "480x640-v1")

    def __init__(self, cache_root, *, prompts=None):
        p = prompts or {}
        self.speech = p.get("speech", PROMPT), p.get("motion", MOTION)
        self.idle = p.get("idle", IDLE_PROMPT), p.get("idle_motion", IDLE_MOTION)
        self.idle_signature = (*self.idle, "480x640-v1")
        self.cache_root = cache_root
        self.engine = None
        self.prepared = set()
        os.environ.setdefault("REALITA_RESIDENT_ARENA", "1")
        os.environ.setdefault("REALITA_WEB_LOOKAHEAD", "1")
        os.environ.setdefault("REALITA_AUDIO_EDGES", "1")
        os.environ.setdefault("REALITA_FIXED_CONDITIONS", "1")
        for item in """REALITA_EARLY_AUDIO=1 REALITA_FUSE_FC1=1 REALITA_PACK_REFINE=1 REALITA_OVERLAP_STAGE=video REALITA_K_SUM=0 REALITA_ASYNC_VIDEO_COPY=1 REALITA_V_PEAK=1 REALITA_WRITE_ONLY_KV=1 REALITA_FUSE_NEXT=1 REALITA_K_LAYERS=0 REALITA_FUSE_RESIDUAL=1 REALITA_SPLIT_KV=1 REALITA_KEEP_GRAPH_POOL=1 REALITA_FUSE_ROLLING_ROPE=1 REALITA_STREAM_AUDIO_GRAPH=1 REALITA_ROLLING_GRAPH=1 REALITA_FUSE_ADALN_FP4=1 REALITA_VAE_FUSED=fp8all REALITA_GRAPH=1 REALITA_VAE_GRAPH=1 REALITA_SAGE_LAYOUT=int8""".split():
            key, val = item.split("=")
            os.environ[key] = val

    def get_engine(self, center):
        from realita_nvfp4.engine import EngineConfig, RealitaEngine
        from realita_nvfp4.paths import resolve_paths

        if self.engine is None:
            paths = resolve_paths()
            sources = [
                paths.te_weights,
                paths.te_config,
                paths.video_vae_int8,
                paths.video_vae_config,
                paths.tokenizer_dir,
                paths.processor_dir,
            ]
            signature = [
                (str(path), path.stat().st_mtime_ns, path.stat().st_size)
                for path in sources
            ]
            version = hashlib.sha256(repr(signature).encode()).hexdigest()[:16]
            self.engine = RealitaEngine(
                EngineConfig(
                    cache_dir=self.cache_root / ("v1-" + version),
                    mouth_center=center,
                    mouth_size=256,
                    fast8_overlap=32,
                    sink_chunk_num=0,
                    source_pcm=True,
                    preload_conditions=(self.speech, self.idle),
                    stream_rgb8=True,
                    reuse_last_step_kv=True,
                )
            )
        return self.engine

    def prepare(self, items):
        if not items:
            return
        model = self.get_engine(items[0][1])
        missing = {hashlib.sha256(img.tobytes()).digest(): img for img, _ in items}
        for digest in self.prepared:
            missing.pop(digest, None)
        if missing:
            model.prepare_portraits(missing.values(), *self.speech, 480, 640)
            self.prepared.update(missing)

    def is_prepared(self, image):
        return hashlib.sha256(image.tobytes()).digest() in self.prepared

    def generate(self, image, pcm, center, emit, *, continuation=None, idle=False):
        import torch

        self.prepare([(image, center)])
        engine = self.engine
        engine.config.mouth_center = center
        target = math.ceil(pcm.shape[1] * 24 / SAMPLE_RATE)
        # Only reserve a long planning horizon for unfinished streaming TTS.
        # The callback terminates the loop as soon as all real frames are sent.
        horizon = 60 * 24 if continuation is not None else target
        frames = 17 * max(1, math.ceil((horizon - 5) / 17)) + 5
        count = 0

        def deliver(i, video, audio):
            nonlocal count, target
            if torch.cuda.memory_reserved() > 26 * 1024**3:
                torch.cuda.empty_cache()
            if emit is None or not video:
                return
            if continuation is not None:
                target = continuation.frames
            n = min(sum(v.shape[2] for v in video), target - count)
            if n > 0:
                arrays = [v[0].permute(1, 2, 3, 0).numpy() for v in video]
                emit(islice(chain.from_iterable(arrays), n), n)
                count += n
            if continuation is not None and continuation.complete and count == target:
                return False

        deliver.continuation = continuation
        prompt, motion = self.idle if idle else self.speech
        engine.generate(
            prompt=prompt,
            motion_prompt=motion,
            task="refa2v",
            seed=43 if idle else 42,
            width=480,
            height=640,
            num_frames=frames,
            reference_image=image,
            target_audio=torch.from_numpy(pcm),
            on_chunk=deliver,
        )

        if emit is not None and count != target:
            raise ValueError("Incomplete video")
        return Result(target, engine.vram_gb())

    def warmup(self, image, center, pcm, status, prepare_idle):
        import torch

        for message, samples in [("正在加载模型", pcm), ("正在捕获 CUDA Graph", pcm)]:
            status(message)
            self.generate(image, samples, center, None)
        status("准备待机画面")
        prepare_idle()
        for message in ("预热连续对话", "正在验证流式推理"):
            status(message)
            self.generate(
                image, np.zeros((2, SAMPLE_RATE * 6), np.float32), center, None
            )
        torch.cuda.empty_cache()
