from __future__ import annotations

import functools
import gc
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
from huggingface_hub import hf_hub_download
from huggingface_hub.constants import HF_HUB_OFFLINE
from huggingface_hub.errors import HFValidationError
from huggingface_hub.utils import validate_repo_id
from PIL import Image
from tqdm import tqdm

from ..upstream_shims import InferenceConfig
from ..upstream_shims import H3Task
from ..upstream_shims import RUNTIME
REALITA_TRANSFORMER_SUBFOLDER = "transformer"
from .kv_cache import KVCache
from ..te_encoder import PromptEncoder

from .vae_handler import CausalAudioEncoder, VAEHandler
from .packing import (
    PIXEL_MEAN,
    PIXEL_STD,
    ImageReferenceGeometry,
    PackedSequence,
    audio_latent_num_frames,
    build_row_timesteps,
    patchify_video_latents,
    video_latent_num_frames,
)
from .scheduler import H3Sigma, H3State, RenoiseScheduler
from .streaming import (
    GLOBAL_KEY,
    REFERENCE_KEY,
    CacheKey,
    StreamingPlan,
    build_streaming_plan,
    chunk_key,
    prompt_key,
)

REFERENCE_NOISE_AUGMENTATION = 0.999
VIDEO_LATENT_CHANNELS = 24
AUDIO_LATENT_CHANNELS = 32


def _main_revision(repo_id: str) -> str:
    result: list[str | None] = [None, None]
    try:
        if RUNTIME.is_main:
            config_path = hf_hub_download(
                repo_id,
                "config.json",
                subfolder=REALITA_TRANSFORMER_SUBFOLDER,
                revision="main",
                local_files_only=HF_HUB_OFFLINE,
            )
            # Keep the snapshot path so the parent directory identifies the commit.
            commit = Path(config_path).parents[1].name
            if not re.fullmatch(r"[0-9a-f]{40}", commit):
                raise RuntimeError(
                    f"invalid commit SHA in Hub cache path: {config_path}"
                )
            result[0] = commit
    except Exception as error:
        result[1] = str(error)
        raise
    finally:
        if RUNTIME.world_size > 1:
            dist.broadcast_object_list(result, src=0, group=RUNTIME.group)

    commit, error_message = result
    if commit is None:
        raise RuntimeError(f"could not resolve main for {repo_id}: {error_message}")
    return commit


def _model_source(
    repo_path: str | Path, revision: str | None
) -> tuple[str, str | None]:
    local_path = Path(repo_path).expanduser()
    if local_path.is_dir():
        return str(local_path.resolve()), None
    if local_path.exists() or local_path.is_symlink():
        raise NotADirectoryError(f"model repository is not a directory: {local_path}")
    if isinstance(repo_path, Path):
        raise FileNotFoundError(f"local model repository not found: {local_path}")
    try:
        validate_repo_id(repo_path)
    except HFValidationError as error:
        raise FileNotFoundError(
            f"local model repository not found: {local_path}"
        ) from error
    if revision is None:
        revision = _main_revision(repo_path)
    return repo_path, revision.lower()


def _copy_video_async(frames: torch.Tensor) -> torch.Tensor:
    """Enqueue a full-precision transfer. Caller fences before CPU delivery."""
    host = torch.empty_like(frames, device="cpu", pin_memory=True)
    frames.record_stream(torch.cuda.current_stream(frames.device))
    return host.copy_(frames, non_blocking=True)


@dataclass
class PreparedInput:
    prompt_embeds: torch.Tensor
    tag_blocks: tuple[torch.Tensor, ...]
    geometry: torch.Tensor
    references: list[ImageReferenceGeometry]
    clean_reference_video: torch.Tensor
    reference_audio: torch.Tensor | None
    segment_starts: tuple[int, ...]
    num_frames: int
    task: H3Task
    target_audio: torch.Tensor


class SenseNovaRealitaPipeline:
    """SenseNova-Realita inference pipeline."""

    @classmethod
    def from_pretrained(
        cls, repo_path: str | Path, *, config: InferenceConfig
    ) -> SenseNovaRealitaPipeline:
        """Load a local model directory or a Hugging Face model repository."""
        return cls(config, repo_path=repo_path)

    def __init__(
        self, config: InferenceConfig, *, repo_path: str | Path | None = None
    ) -> None:
        if not RUNTIME.initialized:
            raise RuntimeError("distributed runtime must be initialized first")
        self.config = config
        self.device = RUNTIME.device
        self.dtype = torch.bfloat16
        source, revision = _model_source(
            config.model.repo_path if repo_path is None else repo_path,
            config.model.revision,
        )
        if revision is None:
            transformer_config = Path(
                source, REALITA_TRANSFORMER_SUBFOLDER, "config.json"
            )
            if not transformer_config.is_file():
                raise FileNotFoundError(
                    f"Realita transformer config not found: {transformer_config}"
                )

        self.prompt_encoder = PromptEncoder(
            source, self.dtype, self.device, revision=revision
        )
        self.prompt_encoder.encoder = shard_module(
            self.prompt_encoder.encoder, dtype=self.dtype
        )
        self.vae = VAEHandler(source, self.device, revision=revision)

        transformer, loading_info = CausalTransformer.from_pretrained(
            source,
            subfolder=REALITA_TRANSFORMER_SUBFOLDER,
            revision=revision,
            dtype=self.dtype,
            use_safetensors=True,
            low_cpu_mem_usage=True,
            local_files_only=revision is None or HF_HUB_OFFLINE,
            output_loading_info=True,
        )
        if any(loading_info.values()):
            raise RuntimeError(
                f"Realita transformer weights do not match: {loading_info}"
            )
        transformer.requires_grad_(False).eval()
        self.transformer = shard_module(
            transformer, dtype=self.dtype, reduce_dtype=torch.float32
        )
        gc.collect()
        torch.cuda.empty_cache()

    @staticmethod
    def _reference_images(batch: dict) -> list[Image.Image]:
        values = batch.get("reference_image")
        if not isinstance(values, list) or len(values) != 1:
            raise ValueError("reference_image must contain exactly one tensor")
        images = []
        for value in values:
            if not torch.is_tensor(value) or value.ndim != 4 or value.shape[0] != 1:
                raise ValueError("reference images must have shape [1,3,H,W]")
            pixels = value[0].detach().to("cpu")
            if pixels.shape[0] != 3 or pixels.shape[-2] % 32 or pixels.shape[-1] % 32:
                raise ValueError("prepared reference images must be RGB and 32-aligned")
            if pixels.dtype != torch.uint8:
                pixels = pixels.float()
                if pixels.min() < 0:
                    pixels = pixels.add(1).div(2)
                if pixels.max() <= 1:
                    pixels = pixels.mul(255)
                pixels = pixels.round().clamp(0, 255).to(torch.uint8)
            array = pixels.permute(1, 2, 0).contiguous().numpy()
            images.append(Image.fromarray(array, mode="RGB"))
        return images

    @torch.no_grad()
    def _encode_reference_images(
        self, images: list[Image.Image]
    ) -> tuple[torch.Tensor, list[ImageReferenceGeometry]]:
        video_vae = self.vae.vae
        pixel_mean = torch.tensor(PIXEL_MEAN, device=self.device).view(1, -1, 1, 1, 1)
        pixel_std = torch.tensor(PIXEL_STD, device=self.device).view(1, -1, 1, 1, 1)
        latent_mean = torch.tensor(video_vae.config.latents_mean).view(1, -1, 1, 1, 1)
        latent_std = torch.tensor(video_vae.config.latents_std).view(1, -1, 1, 1, 1)
        rows = []
        geometries = []
        for image in images:
            pixels = torch.from_numpy(np.asarray(image).copy()).to(self.device)
            pixels = pixels.permute(2, 0, 1)[None, :, None].float().div(255)
            moments = video_vae._encode_clip(((pixels - pixel_mean) / pixel_std).to(video_vae.encoder.conv_in.weight.dtype))
            posterior = DiagonalGaussianDistribution(moments)
            latents = posterior.sample(generator=torch.Generator().manual_seed(42))
            latents = latents.to(torch.float16).float().cpu()
            if latents.shape[2] != 1:
                raise RuntimeError("reference image VAE must emit one latent frame")
            geometry = ImageReferenceGeometry(
                latent_height=latents.shape[3], latent_width=latents.shape[4]
            )
            geometries.append(geometry)
            rows.append(patchify_video_latents((latents - latent_mean) / latent_std))
        return torch.cat(rows)[None].to(self.device), geometries

    @torch.no_grad()
    def _encode_reference_audio(self, batch: dict) -> torch.Tensor:
        audio = batch.get("ref_audio_array")
        if (
            not torch.is_tensor(audio)
            or audio.ndim not in (2, 3)
            or audio.shape[0] != 1
        ):
            raise ValueError("RefA2VA requires ref_audio_array shaped [1,S] or [1,C,S]")
        audio = audio if audio.ndim == 2 else audio[0]
        if audio.shape[0] not in (1, 2) or not audio.shape[-1]:
            raise ValueError("reference audio must be nonempty mono or stereo")
        audio = audio.to(self.device, torch.float32)
        if audio.shape[0] == 1:
            audio = audio.expand(2, -1)
        return self.vae.encode_audio_rows(audio.unsqueeze(1).contiguous())

    def _normalize_target_audio(
        self, batch: dict, task: H3Task, num_audio_latents: int
    ) -> torch.Tensor:
        if task != H3Task.refa2v:
            return torch.empty(0, device=self.device)
        audio = batch.get("audio_array")
        if (
            not torch.is_tensor(audio)
            or audio.ndim not in (2, 3)
            or audio.shape[0] != 1
        ):
            raise ValueError("RefA2V requires audio_array shaped [1,S] or [1,C,S]")
        audio = audio[0].unsqueeze(0) if audio.ndim == 2 else audio[0]
        if audio.shape[0] == 0:
            raise ValueError("target audio is empty")
        target_samples = num_audio_latents * self.vae.audio_vae.hop_length
        audio = audio[..., :target_samples].to(self.device, torch.float32)
        audio = F.pad(audio, (0, target_samples - audio.shape[-1]))
        audio = audio.expand(2, -1) if audio.shape[0] == 1 else audio[:2]
        return audio.unsqueeze(1).contiguous()

    @torch.no_grad()
    def preprocess(self, batch: dict) -> PreparedInput:
        shape = batch.get("video_shape")
        if not torch.is_tensor(shape) or shape.shape != (1, 3):
            raise ValueError("video_shape must have shape [1,3]")
        num_frames, height, width = map(int, shape[0].tolist())
        if num_frames % 17 != 5 or height % 32 or width % 32:
            raise ValueError("target must have 17*n+5 frames and a 32-aligned canvas")

        prompts = batch.get("prompt")
        motions = batch.get("motion_prompts")
        starts = batch.get("motion_segment_starts")
        tasks = batch.get("task")
        if not isinstance(prompts, list) or len(prompts) != 1 or not prompts[0].strip():
            raise ValueError("prompt must contain one nonempty string")
        if (
            not isinstance(motions, list)
            or not motions
            or not all(isinstance(text, str) and text.strip() for text in motions)
        ):
            raise ValueError("motion_prompts must contain nonempty strings")
        if not torch.is_tensor(starts) or starts.ndim != 1:
            raise ValueError("motion_segment_starts must be one-dimensional")
        segment_starts = tuple(map(int, starts.tolist()))
        if len(segment_starts) != len(motions):
            raise ValueError("motion prompts and segment starts differ in length")
        if not isinstance(tasks, list) or len(tasks) != 1:
            raise ValueError("task must contain exactly one value")
        task = H3Task(tasks[0])

        images = self._reference_images(batch)
        global_block = self.prompt_encoder.encode_reference_prompt(
            prompts[0], images, int(task == H3Task.refa2va)
        )
        motion_blocks = [self.prompt_encoder.encode_text(text) for text in motions]
        blocks = (global_block, *motion_blocks)
        prompt_embeds = torch.cat([block[0] for block in blocks], dim=1).to(self.dtype)
        tag_blocks = tuple(block[1].cpu() for block in blocks)

        clean_reference, references = self._encode_reference_images(images)
        reference_audio = (
            self._encode_reference_audio(batch) if task == H3Task.refa2va else None
        )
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
        target_audio = self._normalize_target_audio(batch, task, int(geometry[3]))
        return PreparedInput(
            prompt_embeds=prompt_embeds,
            tag_blocks=tag_blocks,
            geometry=geometry,
            references=references,
            clean_reference_video=clean_reference,
            reference_audio=reference_audio,
            segment_starts=segment_starts,
            num_frames=num_frames,
            task=task,
            target_audio=target_audio,
        )

    def _noise_state(
        self, prepared: PreparedInput, generator: torch.Generator
    ) -> tuple[H3State, torch.Tensor]:
        import os as _no, time as _nt
        _nt0 = _nt.perf_counter()
        def _nmark(tag):
            if _no.environ.get('REALITA_PHASE_TIMING', '0') == '1':
                print(f'[noise {tag}] {_nt.perf_counter() - _nt0:.2f}s', flush=True)
        reference_noise = []
        for reference in prepared.references:
            noise = torch.randn(
                (
                    1,
                    VIDEO_LATENT_CHANNELS,
                    reference.num_latent_frames,
                    reference.latent_height,
                    reference.latent_width,
                ),
                generator=generator,
                device=self.device,
            )
            reference_noise.append(patchify_video_latents(noise))
        _nmark('ref_randn')
        condition_noise = torch.cat(reference_noise)[None]
        condition = (
            REFERENCE_NOISE_AUGMENTATION * prepared.clean_reference_video
            + (1.0 - REFERENCE_NOISE_AUGMENTATION) * condition_noise
        )
        nlf, height, width, audio = map(int, prepared.geometry.tolist())
        video = torch.randn(
            (1, VIDEO_LATENT_CHANNELS, nlf, height, width),
            generator=generator,
            device=self.device,
        )
        _nmark('video_randn')
        state = H3State(
            patchify_video_latents(video)[None],
            torch.randn(
                (1, 2 * audio, AUDIO_LATENT_CHANNELS),
                generator=generator,
                device=self.device,
            ),
        )
        _nmark('patch_audio')
        out = H3State(state.video.cpu(), state.audio.cpu())
        _nmark('cpu')
        return out, condition

    def _plan(self, prepared: PreparedInput) -> StreamingPlan:
        nlf, height, width, audio = map(int, prepared.geometry.tolist())
        reference_audio_latents = (
            0
            if prepared.reference_audio is None
            else prepared.reference_audio.shape[1] // 2
        )
        return build_streaming_plan(
            text_token_tags=prepared.tag_blocks,
            references=prepared.references,
            num_reference_audio_latents=reference_audio_latents,
            num_latent_frames=nlf,
            latent_height=height,
            latent_width=width,
            num_audio_latents=audio,
            segment_starts=prepared.segment_starts,
            policy=self.config.attention,
        )

    @staticmethod
    def _layout_to_device(
        layout: PackedSequence, device: torch.device
    ) -> PackedSequence:
        return PackedSequence(
            sequence_length=layout.sequence_length,
            position_ids=layout.position_ids.to(device),
            token_tags=layout.token_tags.to(device),
            video_indices=layout.video_indices.to(device),
            audio_indices=layout.audio_indices.to(device),
            text_indices=layout.text_indices.to(device),
            num_condition_video_rows=layout.num_condition_video_rows,
            num_condition_audio_rows=layout.num_condition_audio_rows,
        )

    def _prefill(
        self,
        cache: KVCache,
        layout_cpu: PackedSequence,
        *,
        entry_key: CacheKey,
        prefix_keys: tuple[CacheKey, ...],
        prompt_embeds: torch.Tensor,
        video: torch.Tensor | None = None,
        audio: torch.Tensor | None = None,
    ) -> None:
        runner = getattr(self, '_graph_runner', None)
        if runner is not None and runner.restore_condition(
            entry_key, layout_cpu, prompt_embeds, video, audio
        ):
            return
        timesteps, indices = build_row_timesteps(
            layout_cpu,
            video_timestep=1.0,
            audio_timestep=1.0,
            condition_video_timestep=REFERENCE_NOISE_AUGMENTATION,
            condition_audio_timestep=1.0,
        )
        layout = self._layout_to_device(layout_cpu, self.device)
        cache.prepare(entry_key, prefix_keys, persist=True)
        forward = self.transformer if runner is None else functools.partial(runner.run, self.transformer)
        forward(
            hidden_states=None,
            **({'cache_only': True} if runner is not None else {}),
            audio_hidden_states=None,
            condition_video_states=video,
            condition_audio_states=audio,
            encoder_hidden_states=prompt_embeds,
            timestep=timesteps.to(self.device),
            timestep_indices=indices.to(self.device),
            token_tags=layout.token_tags,
            position_ids=layout.position_ids,
            video_indices=layout.video_indices,
            audio_indices=layout.audio_indices,
            text_indices=layout.text_indices,
            kv_cache=cache,
            streaming_mode="condition",
        )
        if runner is not None and runner.keep_conditions:
            runner.conditions[entry_key] = tuple(
                t.clone() if t is not None else None
                for t in (layout_cpu.position_ids, layout_cpu.token_tags, prompt_embeds, video, audio)
            )

    def _forward_chunk(
        self,
        cache: KVCache,
        plan: StreamingPlan,
        state: H3State,
        sigma: H3Sigma,
        chunk_index: int,
        *,
        clean: bool,
        empty_prompt: torch.Tensor,
        persist_noisy: bool = False,
        step_id=None,
    ) -> H3State | None:
        runner = getattr(self, '_graph_runner', None)
        if runner is not None and runner.layout_index == chunk_index:
            layout_cpu, layout = runner.layouts
        else:
            layout_cpu = plan.chunk_layout(chunk_index)
            layout = self._layout_to_device(layout_cpu, self.device)
            if runner is not None:
                runner.layout_index = chunk_index
                runner.layouts = layout_cpu, layout
        # Chunk rows are always video followed by stereo audio. Reuse the
        # exact scheduler table for each shape within this request only.
        tables = runner.tables if runner is not None and runner.rolling else {}
        table_key = (layout_cpu.video_indices.numel(), layout_cpu.audio_indices.numel(), clean, step_id)
        if table_key not in tables:
            ts, idx = build_row_timesteps(
                layout_cpu, video_timestep=1.0 if clean else 1.0 - float(sigma.video[0]),
                audio_timestep=1.0 if clean else 1.0 - float(sigma.audio[0]))
            tables[table_key] = ts.to(self.device), idx.to(self.device)
        timesteps, indices = tables[table_key]
        if clean:
            entry_key = chunk_key(chunk_index)
            prefix_keys = plan.clean_prefix_keys(chunk_index)
            persist = True
        elif persist_noisy:
            # reuse_last_step_kv: persist the final denoise step's KV as the
            # chunk entry (skips the separate clean forward, -20% DiT work)
            entry_key = chunk_key(chunk_index)
            prefix_keys = plan.noisy_prefix_keys(chunk_index)
            persist = True
        else:
            entry_key = ("noisy", chunk_index)
            prefix_keys = plan.noisy_prefix_keys(chunk_index)
            persist = False
        cache.prepare(entry_key, prefix_keys, persist=persist)
        forward = self.transformer if runner is None else functools.partial(runner.run, self.transformer)
        output = forward(
            **({'cache_only': clean} if runner is not None else {}),
            hidden_states=state.video,
            audio_hidden_states=state.audio,
            encoder_hidden_states=empty_prompt,
            timestep=timesteps.to(self.device),
            timestep_indices=indices.to(self.device),
            token_tags=layout.token_tags,
            position_ids=layout.position_ids,
            video_indices=layout.video_indices,
            audio_indices=layout.audio_indices,
            text_indices=layout.text_indices,
            kv_cache=cache,
            streaming_mode="chunk",
            chunk_index=chunk_index,
        )
        if clean and runner is not None:
            return None
        if output is None:
            raise RuntimeError("transformer returned no chunk output")
        return H3State(video=-output.sample, audio=-output.audio_sample)

    @torch.no_grad()
    def generate(
        self, prepared: PreparedInput, scheduler: RenoiseScheduler, seed: int,
        *,
        overlap: bool | None = None,
        defer_audio: bool | None = None,
        source_pcm: bool = False,
        reuse_last_step_kv: bool | None = None,
        chunk_timing: bool | None = None,
        progress=None,
        on_chunk=None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Generate jointly across ranks and return decoded media on rank 0."""
        import time as _pt
        _tgen = _pt.perf_counter()
        def _mark(tag):
            import os as _o
            if _o.environ.get('REALITA_PHASE_TIMING', '0') == '1':
                print(f'[gen {tag}] {_pt.perf_counter() - _tgen:.2f}s', flush=True)
        _mark('start')
        plan = self._plan(prepared)
        _mark('plan')
        lengths = tuple(tags.numel() for tags in prepared.tag_blocks)
        blocks = torch.split(prepared.prompt_embeds, lengths, dim=1)
        empty_prompt = blocks[0][:, :0]
        import os as _os
        if _os.environ.get('REALITA_CACHE', 'compressed') == 'compressed':
            from ..compressed_kv_cache import CompressedKVCache as _CacheImpl
        else:
            _CacheImpl = KVCache
        cache = _CacheImpl(num_blocks=len(self.transformer.blocks), plan=plan)
        self._graph_runner = None
        arena = None
        if (_os.getenv("REALITA_GRAPH") == "1" and hasattr(cache, "ensure_arena")
                and _os.getenv("REALITA_ATTN", "sage") == "sage"):
            from ..graph_runner import ChunkGraphRunner
            rolling = cache.sage_layout == 'int8' and _os.getenv('REALITA_ROLLING_GRAPH') == '1'
            resident = (source_pcm and rolling and plan.policy.sink_chunk_num == 0
                        and len(plan.prompt_position_ids) == 1
                        and _os.getenv("REALITA_RESIDENT_ARENA") == "1")
            arena = cache._compute_arena_geometry(resident=resident)
            # Chunk counts and individual row lists are plan metadata. Reuse
            # only identical capacities and fixed layouts. The runner keys
            # individual graph captures by RoPE regime.
            share = resident or (rolling and plan.num_chunks > plan.policy.media_rope_max_chunk_offset + 1)
            geometry = (cache.sage_layout, arena[2:] if share else arena, repr(plan.policy),
                        None if share else plan.num_chunks, torch.cuda.current_stream().cuda_stream, rolling)
            runner = getattr(self.transformer, "_chunk_graphs", None)
            if runner is None or runner.geometry != geometry:
                if runner is not None and source_pcm:
                    # Changing utterance length can replace a multi-GB arena.
                    # Release the previous graph pool before allocating another
                    # to avoid WDDM paging on a resident single-GPU server.
                    import gc
                    torch.cuda.synchronize()
                    self.transformer._chunk_graphs = None
                    del runner
                    gc.collect()
                    torch.cuda.empty_cache()
                runner = ChunkGraphRunner(cache, geometry)
                self.transformer._chunk_graphs = runner
            self._graph_runner = runner
            runner.layout_index = None
            runner.tables = {}
            cache = runner.cache
            cache.plan = plan
            runner.keep_conditions = (resident and _os.getenv("REALITA_FIXED_CONDITIONS") == "1"
                                      and len(plan.fixed_keys()) == 2)
            fixed = cache._sage_store_roped_ok()
            if not runner.keep_conditions or getattr(runner, "condition_rope", None) != fixed:
                runner.conditions.clear()
            runner.condition_rope = fixed
        else:
            self.transformer._chunk_graphs = None
        if hasattr(cache, 'ensure_arena'):
            _attn = self.transformer.blocks[0].attn
            _dtype = getattr(self.transformer, 'dtype', torch.bfloat16)
            cache._template_dtype = torch.bfloat16
            cache.ensure_arena(1, _attn.heads, _attn.head_dim, self.device, geometry=arena)
        _mark('arena')
        generator = torch.Generator(self.device).manual_seed(seed)
        noise, condition_video = self._noise_state(prepared, generator)
        _mark('noise')
        scheduler.set_timesteps(self.config.num_inference_steps, self.device)

        self._prefill(
            cache,
            plan.global_layout(),
            entry_key=GLOBAL_KEY,
            prefix_keys=(),
            prompt_embeds=blocks[0],
        )
        self._prefill(
            cache,
            plan.reference_layout(),
            entry_key=REFERENCE_KEY,
            prefix_keys=(GLOBAL_KEY,),
            prompt_embeds=empty_prompt,
            video=condition_video,
            audio=prepared.reference_audio,
        )
        cache.finalize_condition()
        _mark('prefill_cond')

        use_clean_audio = prepared.task == H3Task.refa2v
        if use_clean_audio != bool(prepared.target_audio.numel()):
            raise ValueError("only RefA2V accepts target audio")
        audio_encoder = (
            CausalAudioEncoder(self.vae.audio_vae, prepared.target_audio)
            if use_clean_audio
            else None
        )
        total_audio = plan.num_audio_latents
        pcm = None
        if source_pcm:
            from .vae_handler import DrivingAudio
            pcm = DrivingAudio(audio_encoder, total_audio, getattr(on_chunk, "continuation", None))
            audio_encoder = pcm
        video_outputs = []
        audio_outputs = []
        active_segment = None

        try:
            output_decoders = None
            if RUNTIME.is_main:
                output_decoders = (
                    self.vae.create_video_decoder(
                        prepared.geometry, prepared.num_frames
                    ),
                    pcm if pcm is not None else self.vae.create_audio_decoder(total_audio),
                )
            import os as _os2
            if overlap is None:
                overlap = _os2.environ.get('REALITA_OVERLAP', '0') != '0'
            if defer_audio is None:
                defer_audio = _os2.environ.get('REALITA_DEFER_AUDIO', '1') != '0'
            if reuse_last_step_kv is None:
                reuse_last_step_kv = _os2.environ.get('REALITA_REUSE_KV', '0') == '1'
            else:
                reuse_last_step_kv = bool(reuse_last_step_kv)
            if chunk_timing is None:
                chunk_timing = _os2.environ.get('REALITA_CHUNK_TIMING', '0') == '1'
            decode_worker = None
            decode_stream = None
            stage = "serial"
            copy_stream = None
            # Default OFF: in Python, worker-thread VAE launch loops fight the
            # main thread for the GIL (video.push 0.12s -> 2.7s under overlap).
            # Overlap becomes worthwhile again once decode/DiT are CUDA graphs.
            if on_chunk is not None:
                defer_audio = False
                overlap = False
                stage = _os2.getenv("REALITA_OVERLAP_STAGE", "serial")
                if stage not in ("serial", "video", "audio"):
                    raise ValueError("Unknown overlap stage")
                if _os2.getenv("REALITA_STREAM_PARALLEL") == "1":
                    stage = "both"
                if stage != "serial":
                    decode_stream = getattr(self._graph_runner, "decode_stream", None)
                    if decode_stream is None:
                        decode_stream = torch.cuda.Stream(device=self.device)
                        if self._graph_runner is not None:
                            self._graph_runner.decode_stream = decode_stream
                if stage != "both" and _os2.getenv("REALITA_ASYNC_VIDEO_COPY") == "1":
                    copy_stream = getattr(self._graph_runner, "copy_stream", None)
                    if copy_stream is None:
                        copy_stream = torch.cuda.Stream(device=self.device)
                        if self._graph_runner is not None:
                            self._graph_runner.copy_stream = copy_stream
            early_audio = (stage == "video" and copy_stream is not None
                           and _os2.getenv("REALITA_EARLY_AUDIO") == "1")
            # With original PCM there is no audio decoder to overlap with the
            # video tail. Queue the next audio encode and first DiT step before
            # waiting for D2H. Drain before the next video decoder invocation.
            lookahead = (source_pcm and early_audio and reuse_last_step_kv
                         and not chunk_timing and _os2.getenv("REALITA_WEB_LOOKAHEAD") == "1")
            pending_chunk = None
            if overlap and output_decoders is not None:
                from ..decode_overlap import DecodeWorker
                decode_worker = DecodeWorker(self.device)
            if output_decoders is not None and defer_audio:
                output_decoders[1].defer_until_finish = True
            for chunk_index in tqdm(
                range(plan.num_chunks), disable=not RUNTIME.is_main, desc="generating"
            ):
                import time as _ct
                _ck0 = _ct.perf_counter()
                segment = plan.segment_index(chunk_index)
                if segment != active_segment:
                    self._prefill(
                        cache,
                        plan.prompt_layout(segment),
                        entry_key=prompt_key(segment),
                        prefix_keys=plan.fixed_keys(),
                        prompt_embeds=blocks[segment + 1],
                    )
                    active_segment = segment

                video_slice, audio_slice = plan.chunk_slices(chunk_index)
                video_state = noise.video[:, video_slice].to(self.device)
                if audio_encoder is None:
                    left = noise.audio[:, audio_slice]
                    right_slice = slice(
                        total_audio + audio_slice.start,
                        total_audio + audio_slice.stop,
                    )
                    right = noise.audio[:, right_slice]
                    audio_state = torch.cat((left, right), dim=1).to(self.device)
                else:
                    audio_state = audio_encoder.encode_until(audio_slice.stop)
                state = H3State(video_state, audio_state)
                has_future = chunk_index + 1 < plan.num_chunks

                for step_index in range(self.config.num_inference_steps):
                    sigma = scheduler.sigma_at(step_index, 1)
                    next_sigma = scheduler.sigma_at(step_index + 1, 1)
                    if use_clean_audio:
                        zero = torch.zeros_like(sigma.audio)
                        sigma = H3Sigma(sigma.video, zero)
                        next_sigma = H3Sigma(next_sigma.video, zero)
                    last_step = step_index == self.config.num_inference_steps - 1
                    prediction = self._forward_chunk(
                        cache,
                        plan,
                        state,
                        sigma,
                        chunk_index,
                        clean=False,
                        empty_prompt=empty_prompt,
                        persist_noisy=bool(reuse_last_step_kv and last_step and has_future),
                        step_id=step_index,
                    )
                    if pending_chunk is not None:
                        copy_stream.synchronize()
                        if on_chunk(pending_chunk, tuple(video_outputs), tuple(audio_outputs)) is False:
                            return None
                        video_outputs.clear()
                        audio_outputs.clear()
                        pending_chunk = None
                    step_noise = H3State(
                        torch.randn(
                            state.video.shape,
                            generator=generator,
                            device=self.device,
                        ),
                        torch.randn(
                            state.audio.shape,
                            generator=generator,
                            device=self.device,
                        ),
                    )
                    state = scheduler.step(
                        state, prediction, sigma, next_sigma, step_noise
                    )
                    if use_clean_audio:
                        state = H3State(state.video, audio_state)

                # The final denoised latents are read-only during clean KV
                # publication. Decode them concurrently without a Python worker.
                if decode_stream is not None and output_decoders is not None:
                    main_stream = torch.cuda.current_stream(self.device)
                    decode_stream.wait_stream(main_stream)
                    video_decoder, audio_decoder = output_decoders
                    with torch.cuda.stream(decode_stream):
                        if stage in ("video", "both"):
                            state.video.record_stream(decode_stream)
                            decoded_video = video_decoder.push(state.video)
                        if stage in ("audio", "both"):
                            state.audio.record_stream(decode_stream)
                            decoded_audio = audio_decoder.push(state.audio)
                if has_future and not reuse_last_step_kv:
                    clean_sigma = H3Sigma(
                        torch.zeros(1, device=self.device),
                        torch.zeros(1, device=self.device),
                    )
                    self._forward_chunk(
                        cache,
                        plan,
                        state,
                        clean_sigma,
                        chunk_index,
                        clean=True,
                        empty_prompt=empty_prompt,
                    )
                cache.finish_chunk(chunk_index)
                if output_decoders is not None:
                    video_decoder, audio_decoder = output_decoders
                    if stage in ("video", "audio"):
                        # Only join a decoder when its output is consumed.
                        if stage == "video":
                            if not early_audio:
                                main_stream.wait_stream(decode_stream)
                        else:
                            decoded_video = video_decoder.push(state.video)
                        if copy_stream is not None:
                            # The copy fence also joins video before the next chunk.
                            copy_stream.wait_stream(decode_stream if early_audio else main_stream)
                            with torch.cuda.stream(copy_stream):
                                for frames in decoded_video:
                                    video_outputs.append(_copy_video_async(frames))
                        else:
                            video_outputs.extend(f.cpu() for f in decoded_video)
                        if stage == "audio":
                            main_stream.wait_stream(decode_stream)
                        else:
                            decoded_audio = audio_decoder.push(state.audio)
                        audio_outputs.extend(a.cpu() for _, a in decoded_audio)
                        if lookahead and has_future:
                            pending_chunk = chunk_index
                        elif copy_stream is not None:
                            copy_stream.synchronize()
                        del decoded_audio, decoded_video
                    elif decode_stream is not None:
                        main_stream.wait_stream(decode_stream)
                        video_outputs.extend(frames.cpu() for frames in decoded_video)
                        audio_outputs.extend(audio.cpu() for _, audio in decoded_audio)
                    elif decode_worker is not None:
                        decode_worker.submit(video_decoder, audio_decoder,
                                             state.video, state.audio)
                    elif copy_stream is not None:
                        parts = video_decoder.push(state.video)
                        copy_stream.wait_stream(torch.cuda.current_stream(self.device))
                        with torch.cuda.stream(copy_stream):
                            video_outputs.extend(_copy_video_async(f) for f in parts)
                        del parts
                        audio_outputs.extend(
                            audio.cpu() for _, audio in audio_decoder.push(state.audio)
                        )
                        # The callback may keep its tensors after returning.
                        # Only release the fence after the independent audio work.
                        copy_stream.synchronize()
                    else:
                        video_outputs.extend(
                            frames.cpu() for frames in video_decoder.push(state.video)
                        )
                        audio_outputs.extend(
                            audio.cpu() for _, audio in audio_decoder.push(state.audio)
                        )
                    if on_chunk is not None and has_future and pending_chunk is None:
                        if on_chunk(chunk_index, tuple(video_outputs), tuple(audio_outputs)) is False:
                            return None
                        video_outputs.clear()
                        audio_outputs.clear()
                if chunk_timing:
                    print(f'[chunk {chunk_index}] {_ct.perf_counter() - _ck0:.3f}s', flush=True)
                if progress is not None:
                    try:
                        progress(chunk_index, plan.num_chunks)
                    except Exception:
                        pass

            _mark('loop_done')
            if output_decoders is None:
                return None
            if decode_worker is not None:
                v_out, a_out = decode_worker.drain()
                video_outputs.extend(v_out)
                audio_outputs.extend(a_out)
                decode_worker.shutdown()
            video_decoder, audio_decoder = output_decoders
            video_outputs.append(video_decoder.finish().cpu())
            _, audio_tail = audio_decoder.finish()
            audio_outputs.append(audio_tail.cpu())
            if on_chunk is not None:
                on_chunk(chunk_index, tuple(video_outputs), tuple(audio_outputs))
                return None
            _mark('finish_decoders')
            _vc = torch.cat(video_outputs, dim=2)
            _ac = torch.cat(audio_outputs, dim=-1)
            _mark('cat')
            return _vc, _ac
        finally:
            if self._graph_runner is None:
                cache.clear()
            else:
                cache.clear(retain_arena=True)
