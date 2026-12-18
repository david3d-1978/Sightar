from __future__ import annotations

import math
import os

import torch
from diffusers import AutoencoderKLMiniMaxH3, AutoencoderKLMiniMaxH3Audio
from huggingface_hub.constants import HF_HUB_OFFLINE

from .packing import (
    PIXEL_MEAN,
    PIXEL_STD,
    unpack_audio_tokens,
    unpatchify_video_tokens,
)


class VAEHandler:
    """Upstream logic vendored; construction injects pre-loaded VAEs instead
    of from_pretrained (weights come from our validated loaders)."""

    def __init__(self, video_vae, audio_vae, video_decode_vae=None):
        if video_vae is None and video_decode_vae is None:
            raise ValueError("VAEHandler requires at least one video VAE")
        # Fallback: when the official reference-encoding VAE has been released
        # after reference encoding, the decode VAE also supplies config constants.
        self.vae = video_vae if video_vae is not None else video_decode_vae
        self.video_decode_vae = video_vae if video_decode_vae is None else video_decode_vae
        self.audio_vae = audio_vae
        if int(self.audio_vae.config.sampling_rate) != 32000:
            raise ValueError("MiniMax-H3 requires a 32 kHz audio VAE")
        self.vae.requires_grad_(False).eval()
        self.audio_vae.requires_grad_(False).eval()
        # Constant tensors cached per device: rebuilding them with
        # torch.tensor(..., device='cuda') inside the chunk loop triggers a
        # blocking H2D copy that stalled up to ~1.4 s per chunk in production.
        self._const_cache: dict = {}

    def _video_consts(self, device):
        key = ('video', str(device))
        c = self._const_cache.get(key)
        if c is None:
            c = (
                torch.tensor(self.vae.config.latents_mean, device=device).view(1, -1, 1, 1, 1),
                torch.tensor(self.vae.config.latents_std, device=device).view(1, -1, 1, 1, 1),
                torch.tensor(PIXEL_MEAN, device=device).view(1, -1, 1, 1, 1),
                torch.tensor(PIXEL_STD, device=device).view(1, -1, 1, 1, 1),
            )
            self._const_cache[key] = c
        return c

    def _audio_consts(self, device):
        key = ('audio', str(device))
        c = self._const_cache.get(key)
        if c is None:
            c = (
                torch.tensor(self.audio_vae.config.latents_mean, device=device,
                             dtype=torch.float32).view(1, -1, 1),
                torch.tensor(self.audio_vae.config.latents_std, device=device,
                             dtype=torch.float32).view(1, -1, 1),
            )
            self._const_cache[key] = c
        return c

    def video_latents_from_rows(
        self,
        rows: torch.Tensor,
        num_latent_frames: int,
        latent_height: int,
        latent_width: int,
    ) -> torch.Tensor:
        latents = unpatchify_video_tokens(
            rows, num_latent_frames, latent_height, latent_width
        )
        mean, std, _, _ = self._video_consts(rows.device)
        return latents * std + mean

    def postprocess_video(self, video: torch.Tensor) -> torch.Tensor:
        _, _, mean, std = self._video_consts(video.device)
        pixels = (video.float() * std + mean).clamp(0, 1)
        if getattr(self, "stream_rgb8", False):
            return pixels.mul_(255).round_().to(torch.uint8).contiguous(
                memory_format=torch.channels_last_3d
            )
        return pixels

    @torch.no_grad()
    def encode_audio_rows(self, stereo_audio: torch.Tensor) -> torch.Tensor:
        latents = self.audio_vae.encode(stereo_audio, return_dict=False)[0].mode()
        latents = latents.float()
        mean = torch.tensor(
            self.audio_vae.config.latents_mean,
            device=latents.device,
            dtype=latents.dtype,
        ).view(1, -1, 1)
        std = torch.tensor(
            self.audio_vae.config.latents_std,
            device=latents.device,
            dtype=latents.dtype,
        ).view(1, -1, 1)
        latents = (latents - mean) / std
        return latents.transpose(1, 2).reshape(1, -1, latents.shape[1])

    def audio_latents_from_rows(
        self, rows: torch.Tensor, num_audio_latents: int
    ) -> torch.Tensor:
        if rows.ndim != 3 or rows.shape[:2] != (1, 2 * num_audio_latents):
            raise ValueError(f"audio rows must be [1,2*T,C], got {tuple(rows.shape)}")
        latents = unpack_audio_tokens(rows[0], num_audio_latents)
        mean, std = self._audio_consts(rows.device)
        return latents * std + mean

    def decode_audio_latents(self, latents: torch.Tensor) -> torch.Tensor:
        audio = self.audio_vae.decode(latents, return_dict=False)[0]
        return audio.float().permute(1, 0, 2)

    def create_audio_decoder(self, num_audio_latents: int) -> "AudioDecoder":
        return AudioDecoder(self, num_audio_latents=num_audio_latents)

    def create_video_decoder(
        self, geometry: torch.Tensor, num_frames: int
    ) -> "VideoDecoder":
        return VideoDecoder(self, geometry, num_frames=num_frames)


class CausalAudioEncoder:
    MAX_WINDOW_SECONDS = 15

    def __init__(self, audio_vae, waveform: torch.Tensor):
        if waveform.ndim != 3 or waveform.shape[:2] != (2, 1):
            raise ValueError(
                f"audio waveform must be [2,1,S], got {tuple(waveform.shape)}"
            )
        self.audio_vae = audio_vae
        self.waveform = waveform
        sample_rate = int(audio_vae.config.sampling_rate)
        if sample_rate <= 0 or audio_vae.hop_length <= 0:
            raise ValueError("audio VAE sample rate and hop length must be positive")
        self.max_window_latents = (
            self.MAX_WINDOW_SECONDS * sample_rate // audio_vae.hop_length
        )
        self.committed_latents = 0
        self.rolling = None
        self._normalization = None

    @torch.no_grad()
    def encode_until(self, audio_end: int) -> torch.Tensor:
        if audio_end <= self.committed_latents:
            raise ValueError("audio prefix must advance")
        if audio_end - self.committed_latents > self.max_window_latents:
            raise ValueError("audio increment exceeds the causal encoder window")
        window_start = max(0, audio_end - self.max_window_latents)
        sample_start = window_start * self.audio_vae.hop_length
        sample_end = audio_end * self.audio_vae.hop_length
        if sample_end > self.waveform.shape[-1]:
            raise ValueError("audio prefix exceeds normalized waveform")
        sample = self.waveform[..., sample_start:sample_end]
        if self.rolling is not None:
            latents = self.rolling.encode(sample, window_start)
        else:
            latents = self.audio_vae.encode(sample, return_dict=False)[0].mode().float()
        if self._normalization is None:
            self._normalization = tuple(
                torch.as_tensor(values, device=latents.device, dtype=latents.dtype).view(1, -1, 1)
                for values in (self.audio_vae.config.latents_mean, self.audio_vae.config.latents_std)
            )
        mean, std = self._normalization
        latents = (latents - mean) / std
        expected = audio_end - window_start
        if latents.shape[-1] < expected:
            raise RuntimeError("audio VAE returned too few latent frames")
        chunk_start = self.committed_latents - window_start
        chunk = latents[..., chunk_start:expected]
        self.committed_latents = audio_end
        return chunk.transpose(1, 2).reshape(1, -1, chunk.shape[1]).contiguous()


class RollingAudioTrunk:
    """Reuse only the convolutional interior. Attention still sees all 600 rows."""

    def __init__(self, vae):
        self.vae = vae
        self.hidden = None
        self.start = 0
        self.verified = False
        self.disabled = False

    def encode(self, sample, start):
        vae = self.vae
        shift = start - self.start
        if self.disabled or sample.shape[-1] != 600 * 800:
            self.hidden = None
            return vae.encode(sample, return_dict=False)[0].mode().float()
        if self.hidden is None or not 0 < shift <= 32:
            hidden = vae.encoder(sample)
        else:
            # H3 DAC's 2/4/4/5/5 strides, dilations 1/3/9 and final k=3
            # give <16 hops of context in each direction. Recompute both
            # boundaries and the new tail, keeping stereo batch and phase.
            # Shorter inputs can change cuDNN reduction order on Windows.
            edges = vae.encoder(torch.cat((sample[..., :64*800], sample[..., -128*800:]), -1))
            hidden = torch.cat((edges[..., :16], self.hidden[..., shift+16:-16],
                                edges[..., -(shift+16):]), -1)
            if not self.verified:
                full = vae.encoder(sample)
                if not torch.equal(hidden, full):
                    self.disabled = True
                    hidden = full
                    print("Audio edge parity failed, reverting to full windows", flush=True)
                else:
                    self.verified = True
        self.hidden, self.start = hidden, start
        projected = vae.pre_block(hidden.transpose(1, 2)).transpose(1, 2)
        return vae.mean_proj(projected).float()


class DrivingAudio:
    """Reuse stereo input for playback. Encode short utterances once.

    For longer inputs keep the model's rolling causal encoder and bounded
    history. Hold the last hop for the pipeline's required finish callback.
    """
    def __init__(self, encoder, length, continuation=None):
        self.encoder = encoder
        self.continuation = continuation
        self.hop = encoder.audio_vae.hop_length
        self.pcm = encoder.waveform[:, 0].unsqueeze(0).cpu()
        self.read = self.sent = 0
        # Avoid a growing series of different-size temporary allocations
        # before the causal window fills. The uploaded waveform is complete.
        prefix = min(length, encoder.max_window_latents)
        if continuation is not None:
            prefix = min(prefix, math.ceil(continuation.samples / self.hop))
        if (os.getenv("REALITA_AUDIO_EDGES") == "1" and length > prefix == 600
                and self.hop == 800 and encoder.waveform.is_cuda
                and tuple(encoder.audio_vae.config.encoder_rates) == (2, 4, 4, 5, 5)
                and next(encoder.audio_vae.encoder.parameters()).dtype == torch.float32):
            encoder.rolling = RollingAudioTrunk(encoder.audio_vae)
        self.full = encoder.encode_until(prefix).reshape(2, prefix, -1)

    def encode_until(self, end):
        if self.continuation is not None:
            # The bidirectional DAC needs 16 hops of right context. Only
            # commit safe rows until the remainder of the utterance arrives.
            tail = self.continuation.extend(end, self.hop)
            if tail is not None:
                start, samples = tail
                if samples is not None:
                    segment = torch.from_numpy(samples)
                    self.pcm[..., start:start+len(samples)].copy_(segment)
                    self.encoder.waveform[:, 0, start:start+len(samples)].copy_(segment)
                self.encoder.committed_latents = 0
                self.encoder.rolling = None
                n = min(self.encoder.max_window_latents, self.encoder.waveform.size(-1) // self.hop)
                self.full = self.encoder.encode_until(n).reshape(2, n, -1)
                self.continuation = None
        if end > self.full.size(1):
            # The first crossing may straddle the precomputed prefix.
            # Recompute that entire increment with the usual causal window.
            self.encoder.committed_latents = self.read
            self.read = end
            return self.encoder.encode_until(end)
        rows = self.full[:, self.read:end].reshape(1, -1, self.full.size(-1)).contiguous()
        self.read = end
        return rows

    def push(self, rows):
        start = self.sent
        self.sent += rows.size(1) // 2 * self.hop
        if self.sent == self.pcm.size(-1):
            self.sent -= self.hop
        return [(start, self.pcm[..., start:self.sent])]

    def finish(self):
        if self.sent + self.hop != self.pcm.size(-1):
            raise RuntimeError("Incomplete driving audio")
        return self.sent, self.pcm[..., self.sent:]


class AudioDecoder:
    def __init__(self, handler: VAEHandler, *, num_audio_latents: int) -> None:
        if num_audio_latents < 1:
            raise ValueError("audio decode length must be positive")
        self.handler = handler
        self.num_audio_latents = num_audio_latents
        self.context_latents = self._context_latents(handler.audio_vae)
        self.hop_length = int(handler.audio_vae.hop_length)
        if self.context_latents < 1 or self.hop_length < 1:
            raise ValueError("audio decoder context and hop length must be positive")
        self._latents: torch.Tensor | None = None
        self._buffer_start = 0
        self._received = 0
        self._emitted = 0
        self._finished = False
        # When True, accumulate latents and decode once in finish() (matches
        # locavatar: one full decode instead of re-decoding a sliding context
        # window every chunk, ~7x less audio VAE work for a 5 s clip).
        self.defer_until_finish = False
        self.graph_audio = os.getenv('REALITA_STREAM_AUDIO_GRAPH') == '1'

    @staticmethod
    def _context_latents(audio_vae) -> int:
        decoder = audio_vae.decoder

        def conv_radius(conv, step: float) -> float:
            kernel = int(conv.kernel_size[0])
            dilation = int(getattr(conv, "dilation", (1,))[0])
            return (kernel - 1) * dilation * step / 2

        def activation_radius(activation, step: float) -> float:
            upsample = activation.upsample
            downsample = activation.downsample.lowpass
            ratio = int(upsample.stride)
            return (int(upsample.filter.shape[-1]) - 1) * step / 2 + (
                int(downsample.filter.shape[-1]) - 1
            ) * step / ratio / 2

        radius = conv_radius(decoder.conv_pre, 1.0)
        step = 1.0
        for stage, wrapped in enumerate(decoder.ups):
            upsampler = wrapped[0]
            radius += conv_radius(upsampler, step)
            step /= int(upsampler.stride[0])
            stage_radius = 0.0
            offset = stage * decoder.num_kernels
            for block in decoder.resblocks[offset : offset + decoder.num_kernels]:
                block_radius = 0.0
                for conv1, conv2, act1, act2 in zip(
                    block.convs1,
                    block.convs2,
                    block.activations[::2],
                    block.activations[1::2],
                    strict=True,
                ):
                    block_radius += activation_radius(act1, step)
                    block_radius += conv_radius(conv1, step)
                    block_radius += activation_radius(act2, step)
                    block_radius += conv_radius(conv2, step)
                stage_radius = max(stage_radius, block_radius)
            radius += stage_radius
        radius += activation_radius(decoder.activation_post, step)
        radius += conv_radius(decoder.conv_post, step)
        return math.ceil(radius) + 1

    def _decode_until(self, end: int) -> tuple[int, torch.Tensor]:
        if self._latents is None or not self._emitted < end <= self._received:
            raise RuntimeError("invalid audio emission range")
        if self.graph_audio and self._buffer_start and not self._finished and self._latents.is_cuda:
            from ..vae_graph import decode_stream_audio
            audio = decode_stream_audio(self.handler, self._latents)
        else:
            audio = self.handler.decode_audio_latents(self._latents)
        expected = self._latents.shape[-1] * self.hop_length
        if audio.shape[-1] != expected:
            raise RuntimeError("audio VAE decode length mismatch")
        local_start = (self._emitted - self._buffer_start) * self.hop_length
        local_end = (end - self._buffer_start) * self.hop_length
        start_sample = self._emitted * self.hop_length
        output = audio[..., local_start:local_end]
        self._emitted = end
        keep_start = max(0, self._emitted - self.context_latents)
        drop = keep_start - self._buffer_start
        if drop:
            self._latents = self._latents[..., drop:]
            self._buffer_start = keep_start
        return start_sample, output

    @torch.no_grad()
    def push(self, rows: torch.Tensor) -> list[tuple[int, torch.Tensor]]:
        if self._finished:
            raise RuntimeError("cannot push after audio decode finished")
        if rows.ndim != 3 or rows.shape[0] != 1 or rows.shape[1] % 2:
            raise ValueError("audio rows must be [1,2*T,C]")
        length = rows.shape[1] // 2
        if length < 1 or self._received + length > self.num_audio_latents:
            raise ValueError("invalid audio chunk length")
        latents = self.handler.audio_latents_from_rows(rows, length)
        self._latents = (
            latents
            if self._latents is None
            else torch.cat((self._latents, latents), dim=-1)
        )
        self._received += length
        if self.defer_until_finish:
            return []
        stable_end = max(0, self._received - self.context_latents)
        return [] if stable_end <= self._emitted else [self._decode_until(stable_end)]

    @torch.no_grad()
    def finish(self) -> tuple[int, torch.Tensor]:
        if self._finished or self._received != self.num_audio_latents:
            raise RuntimeError("audio decoder did not receive the expected latents")
        self._finished = True
        result = self._decode_until(self.num_audio_latents)
        self._latents = None
        return result


class VideoDecoder:
    def __init__(
        self, handler: VAEHandler, geometry: torch.Tensor, *, num_frames: int
    ) -> None:
        nlf, self.latent_height, self.latent_width, _ = map(int, geometry.tolist())
        if nlf < 7:
            raise ValueError("streaming video decode requires at least 7 latents")
        self.handler = handler
        self.num_latent_frames = nlf
        self.num_frames = num_frames
        self.rows_per_frame = (self.latent_height // 2) * (self.latent_width // 2)
        self.rows: torch.Tensor | None = None
        self.received_latents = 0
        self.pending_overlap: torch.Tensor | None = None
        self.emitted_frames = 0
        self.mouth_patch = None
        if getattr(handler, 'mouth_center', None) is not None:
            from ..mouth_vae import MouthPatch
            if (not getattr(handler.video_decode_vae, 'fast_decoder', False)
                    or handler.vae is handler.video_decode_vae or handler.vae is None):
                raise ValueError('Mouth refinement requires FAST8 and the full reference VAE')
            size = getattr(handler, 'mouth_size', 224)
            self.mouth_patch = MouthPatch(handler.mouth_center, size, size)

    def _decode_window(self, rows: torch.Tensor) -> torch.Tensor:
        latents = self.handler.video_latents_from_rows(
            rows, 7, self.latent_height, self.latent_width
        )
        vae = self.handler.video_decode_vae
        if getattr(vae, 'fast_decoder', False):
            # FAST8 weights: BF16 linears, FP32 norms/residuals (matches locavatar)
            lat_f = latents.float()
            import os as _vos
            if _vos.environ.get('REALITA_BATCH_TILES', '0') == '1':
                from ..fast_vae_loader import decode_tile_batch
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    decoded = decode_tile_batch(vae, lat_f)
            elif _vos.environ.get('REALITA_VAE_GRAPH', '0') != '0':
                try:
                    from ..vae_graph import get_decode_graph
                    decoded = get_decode_graph(vae, lat_f).run(lat_f)
                except Exception as _e:  # pragma: no cover - eager fallback
                    print(f'[vae_graph] capture failed, eager fallback: {_e}', flush=True)
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        decoded = vae._decode_clip(lat_f)
            else:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    decoded = vae._decode_clip(lat_f)
        else:
            parameter = next(vae.parameters())
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                decoded = vae._decode_clip(latents.to(parameter.dtype))
        if self.mouth_patch is not None:
            decoded = self.mouth_patch.apply(self.handler.vae, latents, decoded,
                                            _vos.getenv('REALITA_VAE_GRAPH', '0') != '0')
        if decoded.shape[2] != 28:
            raise RuntimeError("a 7-latent H3 window must decode to 28 frames")
        return decoded

    @torch.no_grad()
    def push(self, rows: torch.Tensor) -> list[torch.Tensor]:
        if rows.shape[1] % self.rows_per_frame:
            raise ValueError("video rows do not contain complete latent frames")
        self.rows = rows if self.rows is None else torch.cat((self.rows, rows), dim=1)
        self.received_latents += rows.shape[1] // self.rows_per_frame
        if self.received_latents > self.num_latent_frames:
            raise ValueError("received too many video latents")
        outputs = []
        window_rows = 7 * self.rows_per_frame
        stride_rows = 5 * self.rows_per_frame
        while self.rows.shape[1] >= window_rows:
            decoded = self._decode_window(self.rows[:, :window_rows])
            primary = decoded[:, :, 3:20]
            tail = decoded[:, :, 23:28]
            if self.pending_overlap is not None:
                primary = self.handler.vae._blend(
                    self.pending_overlap, primary, 5, dim=-3
                )
            outputs.append(self.handler.postprocess_video(primary))
            self.pending_overlap = tail
            self.rows = self.rows[:, stride_rows:]
            self.emitted_frames += primary.shape[2]
        return outputs

    @torch.no_grad()
    def finish(self) -> torch.Tensor:
        if (
            self.rows is None
            or self.received_latents != self.num_latent_frames
            or self.rows.shape[1] != 2 * self.rows_per_frame
            or self.pending_overlap is None
        ):
            raise RuntimeError("video decoder ended in an invalid state")
        tail = self.handler.postprocess_video(self.pending_overlap)
        self.emitted_frames += tail.shape[2]
        if self.emitted_frames != self.num_frames:
            raise RuntimeError(
                f"emitted {self.emitted_frames} frames, expected {self.num_frames}"
            )
        self.pending_overlap = None
        return tail
