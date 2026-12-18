"""Single-device Vidu S3 Avatar Mini. All CUDA state belongs to one worker."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import math
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

from . import SAMPLE_RATE, FPS, Result
from services.performance import LIVE_BEATS

ROOT = Path(__file__).resolve().parents[2]
PROMPT = (
    "A person speaks naturally with subtle head movement and clear lip synchronization."
)
IDLE = "A person listens calmly, mouth closed, blinking naturally, with subtle head movement."


# Keep studio direction independent of any specific portrait or setting.
STUDIO_PROMPT = (
    "The person speaks naturally, looking steadily toward the camera with relaxed eyes. "
    "The lips and jaw move in sync with the speech. The head moves slightly. "
    "The framing, lighting and background stay the same."
)
# A continuous nine-second listening sequence. Return to the initial
# position without splicing independently generated clips.
IDLE_BEATS = {
    "rest": "With lips closed, the listener takes a slow breath. The shoulders lift gently and settle, and the chin rises a little.",
    "listen": "Still silent, the listener slowly tilts the head slightly to one side, leaning forward a little with attentive eyes and closed lips.",
    "return": "The listener gently straightens the head and eases back to the original upright pose. The shoulders relax, lips still closed.",
}
STUDIO_IDLE = (
    "The person listens quietly with lips gently closed, looking steadily toward the camera "
    "with relaxed eyes. The shoulders rise slightly with each breath. "
    "The framing, lighting and background stay the same."
)


# The speaking styles have the same encoded length so the same captured
# graph and packed buffers can be used across workbench and chat turns.
EXPRESSIVE = "The person speaks naturally to camera with expressive eyes. The mouth opens, narrows and rounds with each syllable, the jaw rising and falling. The head tilts and nods gently. The background stays unchanged."
SINGING = "The person sings softly, facing the camera with a calm, relaxed expression. The lips shape each syllable with moderate jaw movement. The head follows the rhythm gently. The background and lighting stay the same."
PERFORMANCES = {"speech": 0, "expressive": 2, "singing": 3}


def configure(cache):
    from .vidu_paths import model_root, source_root
    source = Path(
        os.getenv("VIDU_S3_VIDU_ROOT", source_root())
    )
    models = model_root()
    if not (source / "engine/apps/media.py").is_file():
        raise FileNotFoundError(
            f"Set VIDU_S3_VIDU_ROOT to a Vidu-S3 checkout: {source}"
        )
    sys.path[:0] = [str(Path(__file__).parent), str(source.resolve())]
    weights = {
        "LOCRAFT_BACKBONE": "diffusion_models/vidu_s3_avatar_mini_backbone_nvfp4.safetensors",
        "LOCRAFT_REFINER": "diffusion_models/vidu_s3_avatar_refiner_nvfp4.safetensors",
        "WAN_ENCODER": "vae/vidu_s3_wan22_encoder_bf16.safetensors",
        "T5GEMMA_INT4": "text_encoders/vidu_s3_t5gemma_9b_int4",
    }
    for name, suffix in weights.items():
        path = Path(
            os.environ.setdefault("VIDU_S3_" + name, str(models / "loccraft" / suffix))
        )
        if not path.exists():
            raise FileNotFoundError(f"Missing Vidu weight: {path}")
    for key in ("TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "CUDA_CACHE_PATH"):
        os.environ.setdefault(key, str(cache / key))
    for key in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"):
        os.environ.pop(key, None)
    os.environ["HF_HUB_OFFLINE"] = "1"
    for flag in (
        "FUSE_NVFP4_SWIGLU PACK_STATIC_KV PACK_EXTERNAL_HISTORY VAE_FUSE_RMS_SILU "
        "VAE_CHANNELS_LAST VAE_CL_RMS VAE_FUSED_FINALIZE VAE_FIXED_TEMPORAL_CACHE "
        "VAE_SKIP_RESIDUAL_CLONE VAE_BFLOAT16_UPSAMPLE VAE_NATIVE_CONV_PADDING "
        "VAE_SINGLE_FRAME_CONV2D GRAPH_REUSE_ACROSS_PREFILL"
    ).split():
        os.environ["VIDU_" + flag] = "1"
    os.environ["VIDU_GRAPH_FILL"] = "0"
    os.environ["VIDU_VAE_CUDNN_BENCHMARK"] = "0"
    return models


def digest(image):
    return sha256(image.convert("RGB").tobytes()).hexdigest()


class FixedCaptions:
    """Per-model eager caption cache for the immutable studio prompts.

    Upstream prefill and partial-KV calls omit the optional caption_cache
    argument. The graph runner supplies its own cache once the KV is full.
    Do not cache any acoustic or portrait inputs across requests.
    """

    def __init__(self, blocks):
        self.active = None
        self.entries = {}
        self.recent = []
        for index, block in enumerate(blocks):
            block.prepare_conditions = self.wrap(index, block.prepare_conditions)

    def select(self, key):
        # Retain at most three sets of layer KV, even in very long chats.
        if key in self.recent:
            self.recent.remove(key)
        self.recent.append(key)
        if len(self.recent) > 3:
            oldest = self.recent.pop(0)
            self.entries = {k: v for k, v in self.entries.items() if k[0] != oldest}
        self.active = key

    def wrap(self, index, prepare):
        def with_caption(*args, **kwargs):
            if self.active is None or len(args) != 9 or "caption_cache" in kwargs:
                return prepare(*args, **kwargs)
            key = self.active, index
            cached = self.entries.get(key)
            if cached is not None:
                return prepare(*args, caption_cache=cached, **kwargs)
            result = prepare(*args, **kwargs)
            caption = result[3].caption
            self.entries[key] = result[0], (caption.key, caption.value)
            return result

        return with_caption


def studio_budget(width):
    return {480: 0.79, 512: 0.825, 544: 0.825, 576: 0.89}[width]


def configure_studio_kv(model, frames):
    """Retain the sink and an integral number of three-latent rolling chunks."""
    rolling = frames - model.sink_frame_num
    if rolling < 3 or rolling % 3:
        raise ValueError("Incompatible Vidu KV window")
    model.kv_cache_max_frames = frames
    model.window_chunks = rolling // 3
    # Allocate to the same capacity that is used during CUDA graph capture.
    os.environ["VIDU_PACK_STATIC_KV_FRAMES"] = str(frames)


class FrameFinish:
    """Sharpen the lip region without freezing the hair or changing VAE feedback."""

    def __init__(self, hw, center, device="cuda"):
        import torch

        h, w = hw
        x, y = center
        # A soft, localized luminance boost. Keep the original chroma of teeth and lips.
        radius = round(w * 0.135)
        self.left, self.right = max(0, x - radius), min(w, x + radius)
        self.top, self.bottom = max(0, y - radius), min(h, y + radius)
        dx = (torch.arange(self.left, self.right, device=device) - x) / radius
        dy = (torch.arange(self.top, self.bottom, device=device) - y) / (radius * 0.75)
        self.mouth = ((1 - dx.square() - dy[:, None].square()) * 1.7).clamp_(0, 1)
        self.weights = torch.tensor([0.299, 0.587, 0.114], device=device).view(
            1, 3, 1, 1
        )

    def __call__(self, frames):
        from torch.nn.functional import avg_pool2d

        # Hair and shoulders can reach any edge. Keep the full decoded frame live.
        rgb = frames.float()
        roi = rgb[:, :, self.top : self.bottom, self.left : self.right]
        lum = (roi * self.weights).sum(1, keepdim=True)
        detail = lum - avg_pool2d(lum, 5, stride=1, padding=2, count_include_pad=False)
        roi.add_((detail * 0.52).clamp_(-0.065, 0.065) * self.mouth)
        return rgb


class ViduBackend:
    name = "vidu-s3-nvfp4"
    batch_frames = 12
    idle_signature = (IDLE, "480x640-vidu-2")

    def __init__(self, cache_root, *, size=(480, 640), studio=False, prompts=None):
        self.studio = studio
        p = prompts or {}
        self.studio_prompts = {
            0: p.get("speech", STUDIO_PROMPT),
            1: p.get("idle", STUDIO_IDLE),
            2: p.get("expressive", EXPRESSIVE),
            3: p.get("singing", SINGING),
        }
        self.graph_length = None
        width, height = size
        if any(v <= 0 or v % 32 for v in size):
            raise ValueError("Vidu dimensions must be positive multiples of 32")
        self.hw = height, width
        # Each resolution has a different noise grid. At 480, seed 0 can
        # introduce a sudden background change even with a fixed camera.
        self.seed = 42 if studio and width == 480 else 0
        self.kv_frames = 13 if studio and width == 512 else 19
        self.low = height // 2, width // 2
        self.ref_prefix = "ref1-" if size == (480, 640) else f"ref1-{width}x{height}-"
        if studio:
            self.idle_signature = (
                self.studio_prompts[1],
                f"{width}x{height}-vidu-4",
                tuple(IDLE_BEATS.items()),
            )
            if self.kv_frames != 19 or self.seed:
                self.idle_signature += (self.kv_frames, self.seed)
        elif size != (480, 640):
            self.idle_signature = (IDLE, f"{width}x{height}-vidu-2")
        self.cache = cache_root / self.name
        self.prepared = {}
        self.loaded = False
        self.warm = False

    def cached(self, key, build):
        import torch

        path = self.cache / (key + ".pt")
        if path.is_file():
            return torch.load(path, map_location="cpu", weights_only=True)
        value = build()
        with tempfile.NamedTemporaryFile(dir=self.cache, delete=False) as f:
            tmp = Path(f.name)
        try:
            torch.save(value, tmp)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
        return value

    def load(self):
        if self.loaded:
            return
        self.cache.mkdir(parents=True, exist_ok=True)
        root = configure(self.cache)
        import torch
        from vidu_s3_nvfp4.conditioning import encode_captions, make_vae
        from vidu_s3_nvfp4.models import BACKBONE, REFINER, DAC, WAV2VEC
        from vidu_s3_nvfp4.cuda_graph import configure_avatar_cuda_graph
        from vidu_s3_nvfp4.fused_swiglu import install_nvfp4_swiglu_fusion
        from vidu_s3_nvfp4.quant_backends import (
            load_or_convert_backbone,
            load_or_convert_refiner,
        )
        from engine.audio_vae import DacAudioVAE
        from engine.wav2vec import Wav2Vec2Encoder

        torch.cuda.set_device(0)
        if self.studio:
            os.environ["VIDU_CACHE_CAPTION"] = "1"
            # Leave space for the Vulkan language model and the desktop on Windows.
            fraction = studio_budget(self.hw[1])
            torch.cuda.set_per_process_memory_fraction(fraction, 0)
        torch.backends.cudnn.benchmark = False
        install_nvfp4_swiglu_fusion()

        def stamp(key):
            p = Path(os.environ["VIDU_S3_" + key])
            return sha256(
                repr(
                    [
                        (str(q), q.stat().st_size, q.stat().st_mtime_ns)
                        for q in (sorted(p.iterdir()) if p.is_dir() else [p])
                    ]
                ).encode()
            ).hexdigest()[:16]

        self.version = stamp("WAN_ENCODER")
        self.text_version = stamp("T5GEMMA_INT4")
        self.model_root = root
        prompts = self.studio_prompts if self.studio else {0: PROMPT, 1: IDLE}
        self.captions = self.cached(
            "text-" + stamp("T5GEMMA_INT4") + sha256(str(prompts).encode()).hexdigest(),
            lambda: encode_captions(root, prompts, "cuda"),
        )
        if self.studio:
            # Build all live embeddings while the GPU is still empty. Store on CPU.
            live = {k: self.studio_prompts[0] + "\n" + v for k, v in LIVE_BEATS.items()}
            self.live = self.cached(
                "live-" + self.text_version + sha256(str(live).encode()).hexdigest(),
                lambda: encode_captions(root, live, "cuda", validate_length=True),
            )
            self.captions.update(self.live)
            listening = {
                k: self.studio_prompts[1] + "\n" + v for k, v in IDLE_BEATS.items()
            }
            self.captions.update(
                self.cached(
                    "listen-"
                    + self.text_version
                    + sha256(str(listening).encode()).hexdigest(),
                    lambda: encode_captions(
                        root, listening, "cuda", validate_length=True
                    ),
                )
            )
        self.dac = DacAudioVAE(str(root / DAC), device="cuda", dtype="fp32")
        self.speech = Wav2Vec2Encoder(str(root / WAV2VEC), device="cuda", dtype="bf16")
        self.vae = make_vae(root, light=True, feedback=True, single_frame_conv2d=True)
        self.bb, _ = load_or_convert_backbone(
            root / BACKBONE,
            backend="nvfp4",
            device="cuda:0",
            timesteps=(0.0, 0.75, 0.953125, 1.0),
        )
        if self.studio:
            configure_studio_kv(self.bb, self.kv_frames)
        self.graph = configure_avatar_cuda_graph(self.bb, True)
        self.fixed = FixedCaptions(self.bb.vidu_blocks) if self.studio else None
        self.ref, _ = load_or_convert_refiner(
            root / REFINER, backend="nvfp4", device="cuda:0"
        )
        self.ref.use_cuda_graph = True
        self.stream = torch.cuda.Stream()
        self.audio_stream = torch.cuda.Stream()
        self.pool = ThreadPoolExecutor(1)
        self.loaded = True

    def prepare(self, items):
        self.load()
        import torch
        from engine.apps.media import load_image
        from vidu_s3_nvfp4.conditioning import encode_reference

        with torch.inference_mode():
            for image, _ in items:
                key = digest(image)
                if key not in self.prepared:
                    self.prepared[key] = self.cached(
                        self.ref_prefix + self.version + key,
                        lambda: tuple(
                            encode_reference(
                                self.vae, load_image(image, *size), "portrait"
                            )
                            for size in (self.low, self.hw)
                        ),
                    )

    def is_prepared(self, image):
        return digest(image) in self.prepared

    def warmup(self, image, center, pcm, status, prepare_idle):
        status("正在捕获 CUDA Graph")
        self.generate(
            image,
            np.zeros((2, SAMPLE_RATE * 5), np.float32),
            center,
            None,
            warming=self.studio,
        )
        prepare_idle()
        if self.studio:
            import torch

            torch.cuda.empty_cache()

    def release_backbone_graph(self):
        import torch

        self.graph.clear()
        self.graph._caption_condition_cache = None
        self.graph_length = None
        self.warm = False
        for block in self.bb.vidu_blocks:
            block.self_attention._packed_static_kv = None
        torch.cuda.empty_cache()

    def timeline_captions(self, timeline):
        """Encode all misses in one T5 load. Cache trimmed CPU tensors by text."""
        from vidu_s3_nvfp4.conditioning import encode_captions

        unique = dict.fromkeys(row["prompt"] for row in timeline)
        keys = {
            t: "cue-" + self.text_version + sha256(t.encode()).hexdigest()
            for t in unique
        }
        missing = {
            k: t for t, k in keys.items() if not (self.cache / (k + ".pt")).is_file()
        }
        if missing:
            # Don't compete with the transient text encoder for the graph pool.
            self.release_backbone_graph()
            encoded = encode_captions(
                self.model_root, missing, "cuda", validate_length=True
            )
        else:
            encoded = {}
        for text, key in keys.items():
            unique[text] = self.cached(key, lambda: encoded[key])
        print(
            f"Vidu timeline: {len(timeline)} segments, {len(missing)} new prompts",
            flush=True,
        )
        return {
            math.ceil(row["time_range"][0] * 2): unique[row["prompt"]]
            for row in timeline
        }

    def generate(
        self,
        image,
        pcm,
        center,
        emit,
        *,
        continuation=None,
        idle=False,
        warming=False,
        performance="speech",
        timeline=None,
    ):
        self.prepare([(image, center)])
        import torch

        with torch.inference_mode():
            # The captured backbone holds raw pointers into packed KV. A longer
            # idle caption can reallocate that buffer even for an eager decode.
            # Bypass both packing and the backbone graph for the silent clip.
            prompt_id = 1 if idle else PERFORMANCES[performance]
            cues = None
            live = getattr(continuation, "directions", None)
            if warming and self.studio:
                live = {0: "calm"}
            if live:
                prompt_id = live[0]
            if self.studio and idle:
                prompt_id = next(iter(IDLE_BEATS))
                cues = {6 * i: self.captions[tag] for i, tag in enumerate(IDLE_BEATS)}
            if self.studio and not idle:
                if live:
                    cues = {index: self.live[tag] for index, tag in live.items()}
                    layouts = self.live
                else:
                    cues = (
                        self.timeline_captions(timeline)
                        if timeline
                        else {0: self.captions[prompt_id]}
                    )
                    layouts = cues
                lengths = {pair[0].shape[1] for pair in layouts.values()}
                padded = len(lengths) > 1
                length = math.ceil(max(lengths) / 64) * 64 if padded else max(lengths)
                layout = (length, padded)
                if self.graph_length is not None and layout != self.graph_length:
                    # Captured graphs refer to packed KV by address. Retire the
                    # graph before eager packing can resize any of these buffers.
                    self.release_backbone_graph()
                self.graph_length = layout
                os.environ["VIDU_PAD_CAPTION_GRAPH"] = "1" if padded else "0"
                os.environ["VIDU_CAPTION_GRAPH_TARGET"] = str(length)
            if self.fixed is not None:
                if timeline:
                    self.fixed.active = None
                else:
                    self.fixed.select(prompt_id)
            if idle:
                self.graph.enabled = False
                os.environ["VIDU_PACK_STATIC_KV"] = "0"
            try:
                # Drain any pending audio work before resetting or switching avatars.
                with ThreadPoolExecutor(1, thread_name_prefix="vidu-audio") as pool:
                    return self._run(
                        self.prepared[digest(image)],
                        pcm,
                        emit,
                        continuation,
                        idle,
                        pool,
                        center,
                        warming,
                        prompt_id,
                        cues,
                    )
            finally:
                if self.fixed is not None:
                    self.fixed.active = None
                os.environ["VIDU_PAD_CAPTION_GRAPH"] = "0"
                os.environ.pop("VIDU_CAPTION_GRAPH_TARGET", None)
                self.graph.enabled = True
                os.environ["VIDU_PACK_STATIC_KV"] = "1"
                torch.cuda.synchronize()
                self.vae.streaming_decode_finish()
                self.bb.reset()
                # The eager signature retains every tensor in the last KV window.
                # Graphs own their static inputs and the packed K/V storage itself.
                if self.studio:
                    for block in self.bb.vidu_blocks:
                        packed = getattr(
                            block.self_attention, "_packed_static_kv", None
                        )
                        if packed is not None:
                            packed["sources"] = packed["signature"] = None
                self.ref.reset()
                if self.studio and torch.cuda.memory_reserved() > 23 * 2**30:
                    torch.cuda.empty_cache()

    def features(self, pcm, offset, count):
        import torch
        from engine.apps.media import _build_avatar_audio, resample_audio

        # Bound wav2vec attention memory. Give subsequent windows one second of context.
        left = min(2, offset)
        hop = SAMPLE_RATE // 2
        clip = pcm[:, (offset - left) * hop : (offset + count) * hop]
        clip = torch.from_numpy(np.ascontiguousarray(clip)).unsqueeze(0)
        clip = torch.nn.functional.pad(clip, (0, (left + count) * hop - clip.shape[-1]))
        audio = resample_audio(clip, SAMPLE_RATE, 48000)
        feat = _build_avatar_audio(
            audio, (left + count) / 2, self.dac, self.speech, torch.device("cuda")
        )
        if not torch.isfinite(feat).all():
            raise ValueError("Invalid Vidu audio features")
        return feat[:, :, 25 * left :]

    def _prefetch(self, pcm, offset, count):
        import torch

        with torch.inference_mode(), torch.cuda.stream(self.audio_stream):
            result = self.features(pcm, offset, count)
            self.audio_stream.synchronize()
            return result

    def _run(self, pair, pcm, emit, tail, idle, pool, center, warming, prompt_id, cues):
        import torch
        from engine.transformer import (
            ViduS3AvatarBackboneRequest,
            ViduS3AvatarRefinerRequest,
        )

        torch.cuda.reset_peak_memory_stats()
        source, reference = pair
        cues = cues or {0: self.captions[prompt_id]}
        target = math.ceil(pcm.shape[1] * FPS / SAMPLE_RATE)
        offset, end, sent = 0, 0, 0
        before = self.graph.stats.copy()

        pending = None

        def extend(i):
            nonlocal pcm, end, target
            if tail is not None and not tail.complete:
                extra = tail.extend((i + 1) * 12, SAMPLE_RATE / FPS)
                if extra is not None:
                    start, samples = extra
                    if samples is not None:
                        pcm = np.pad(
                            pcm,
                            ((0, 0), (0, max(0, start + len(samples) - pcm.shape[1]))),
                        )
                        pcm[:, start : start + len(samples)] = samples
                        target = tail.frames
                        if getattr(tail, "directions", None):
                            for index in cues.keys() - tail.directions.keys():
                                if index >= i:
                                    del cues[index]
                            for index, tag in tail.directions.items():
                                if index >= i:
                                    cues[index] = self.live[tag]
                        end = i

        def condition(i):
            nonlocal offset, end, features, pending
            extend(i)
            if i >= end:
                offset = i
                end = min(i + 16, (target + 11) // 12)
                if pending is None:
                    features = self.features(pcm, offset, end - offset)
                else:
                    features = pending.result()
                    pending = None
                    features.record_stream(torch.cuda.current_stream())
            # Only schedule immutable PCM. A TTS tail can change a partial window.
            # Keep the exact same 8 s slices and left context as synchronous encoding.
            remaining = (target + 11) // 12 - end
            if (
                self.warm
                and (tail is None or tail.complete)
                and i == end - 3
                and remaining > 0
                and pending is None
                and os.getenv("VIDU_AUDIO_PREFETCH", "1") == "1"
            ):
                pending = pool.submit(self._prefetch, pcm, end, min(16, remaining))
            pos = 8 + 25 * (i - offset)
            return features[..., pos : pos + 25]

        def infer(audio, head=False):
            # Chunk zero is the causal head. The first body window keeps its
            # prompt. All later transitions preserve RNG, rolling KV and VAE.
            key = 0 if head else self.bb.chunk_index - 1
            prompt, mask = (
                cues.get(key, (None, None)) if head or key > 0 else (None, None)
            )
            if prompt is not None and idle and self.studio:
                self.fixed.select(tuple(IDLE_BEATS)[key // 6])
            if prompt is not None and getattr(tail, "directions", None):
                tag = tail.directions[key]
                self.fixed.select(tag)
                if os.getenv("SIGHTAR_TRACE_DIRECTION") == "1":
                    print("Live cue", key, tag, flush=True)
            req = ViduS3AvatarBackboneRequest(
                prompt=prompt,
                prompt_mask=mask,
                audio_ref=audio[:, :64],
                speech_cond=audio[:, 64:],
                resolution=self.low,
                duration=target / FPS,
                seed=self.seed,
                cond_video_latent=source if head else None,
                mode="prefill" if head else "decode",
                cache_references=True,
            )
            if prompt is not None and len(cues) > 1:
                self.graph._caption_condition_cache = None
            result = self.bb.infer(req).video_latent
            # Capture/priming leaves a signature holding a full rolling window
            # and the first caption. Replays update packed tensors in place.
            if len(cues) > 1 and self.graph.entry is not None:
                for block in self.bb.vidu_blocks:
                    packed = getattr(block.self_attention, "_packed_static_kv", None)
                    if packed is not None:
                        packed["sources"] = packed["signature"] = None
            return result

        def parallel(audio):
            with torch.inference_mode(), torch.cuda.stream(self.stream):
                result = infer(audio)
                self.stream.synchronize()
                return result

        finish = (
            FrameFinish(self.hw, center) if self.studio and not idle and emit else None
        )
        features = None
        audio = condition(0)
        head = infer(features[..., :8], True)
        window = torch.cat((head, infer(audio)), dim=2)
        i = 0
        while sent < target:
            # Only the first two windows are needed for refiner capture.
            # Release VAE state before filling the backbone KV and capturing its graph.
            if warming and i >= 2:
                if i == 2:
                    self.vae.streaming_decode_finish()
                    self.ref.reset()
                    torch.cuda.empty_cache()
                if self.graph.stats["replays"] > before["replays"]:
                    break
                i += 1
                if sent + 12 >= target:
                    break
                sent += 12
                window = infer(condition(i))
                continue
            # A live TTS stream may have supplied exactly one window.
            # Ask for its successor before deciding to finish the VAE.
            if sent + 12 >= target and tail is not None and not tail.complete:
                extend(i + 1)
            more = sent + 12 < target
            next_audio = condition(i + 1) if more else None
            future = None
            if (
                not idle
                and self.graph.entry is not None
                and len(self.ref.forward_graphs) == 2
            ):
                self.warm = True
            if more and self.warm and not idle:
                self.stream.wait_stream(torch.cuda.current_stream())
                future = self.pool.submit(parallel, next_audio)
            try:
                req = ViduS3AvatarRefinerRequest(
                    video_latent=window,
                    audio_ref=audio[:, :64],
                    reference_latent=reference,
                    latent_start=0 if not i else 4 + (i - 1) * 3,
                    seed=self.seed,
                )
                refined = self.ref.infer(req).video_latent
                if self.studio and not self.warm and i in (0, 6):
                    torch.cuda.empty_cache()
                frames = self.vae.streaming_decode_chunk(refined[0])
                if more:
                    reference = self.vae.encode_single_image(frames[-1:]).transpose(
                        1, 2
                    )
                # The causal head has no corresponding sample in Sightar's original PCM.
                frames = frames[int(i == 0) :][: target - sent]
                if not torch.isfinite(frames).all():
                    raise ValueError(f"Invalid Vidu pixels at window {i}")
                if finish is not None:
                    frames = finish(frames)
                batch = (
                    frames.float()
                    .clamp_(-1, 1)
                    .add_(1)
                    .mul_(127.5)
                    .round_()
                    .byte()
                    .permute(0, 2, 3, 1)
                    .contiguous()
                    .cpu()
                    .numpy()
                )
                if emit:
                    emit(batch, len(batch))
                sent += len(batch)
                del frames, refined, req, batch
            finally:
                if future is not None:
                    window = future.result()
            if more:
                if future is None:
                    window = infer(next_audio)
                audio = next_audio
            i += 1
        self.warm = self.graph.entry is not None and len(self.ref.forward_graphs) == 2
        self.last_stats = {
            k: self.graph.stats[k] - before[k] for k in ("captures", "replays")
        }
        if (
            getattr(tail, "directions", None)
            and os.getenv("SIGHTAR_TRACE_DIRECTION") == "1"
        ):
            print("Live graph", self.last_stats, flush=True)
        return Result(sent, torch.cuda.max_memory_allocated() / 1e9)
