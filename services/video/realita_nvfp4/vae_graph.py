"""CUDA graph capture for FAST8 and local 36-layer video VAE windows.

The Python eager decode launches ~1000 small ops per window (~0.11 s wall,
half of it CPU launch overhead). The window shape is fixed for a given
geometry, so capture it once into a CUDA graph with static input/output
buffers and replay from the main or a worker thread as a single call.
"""
from __future__ import annotations

import os
import torch
from .graph_runner import capture_graph

GRAPHS: dict = {}


@torch.no_grad()
def decode_stream_audio(handler, latents):
    """Only the two common sliding-window lengths, never the whole utterance."""
    vae = handler.audio_vae
    graphs = getattr(vae, '_stream_graphs', None)
    if graphs is None:
        graphs = vae._stream_graphs = {}
    key = (tuple(latents.shape), latents.dtype, latents.device)
    if key not in graphs:
        if len(graphs) >= 2:
            return handler.decode_audio_latents(latents)
        buf = latents.contiguous().clone()
        stream = torch.cuda.Stream(device=latents.device)
        stream.wait_stream(torch.cuda.current_stream(latents.device))
        with torch.cuda.stream(stream):
            handler.decode_audio_latents(buf)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with capture_graph(graph, stream):
            out = handler.decode_audio_latents(buf)
        graphs[key] = graph, buf, out
    graph, buf, out = graphs[key]
    buf.copy_(latents)
    graph.replay()
    return out.clone()


class VaeDecodeGraph:
    def __init__(self, vae, shape, device):
        self.shape = tuple(shape)
        self.device = torch.device(device)
        fast = getattr(vae, 'fast_decoder', False)
        self.fast = fast
        amp_dtype = torch.bfloat16 if fast else torch.float16
        self.static_in = torch.zeros(self.shape, dtype=torch.float32 if fast else next(vae.parameters()).dtype,
                                     device=self.device)
        # warm up kernels/allocator on a side stream before capture
        s = torch.cuda.Stream(device=self.device)
        cur = torch.cuda.current_stream(self.device)
        s.wait_stream(cur)
        with torch.cuda.stream(s):
            with torch.no_grad(), torch.autocast("cuda", dtype=amp_dtype):
                _ = vae._decode_clip(self.static_in)
        cur.wait_stream(s)
        torch.cuda.synchronize(self.device)

        self.graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), capture_graph(self.graph, s):
            with torch.autocast("cuda", dtype=amp_dtype):
                self.static_out = vae._decode_clip(self.static_in)

    @torch.no_grad()
    def run(self, latents: torch.Tensor) -> torch.Tensor:
        self.static_in.copy_(latents)
        self.graph.replay()
        # clone: the graph output buffer is reused on the next replay while
        # callers may still hold the temporal overlap tail of this window.
        return self.static_out.clone()


def get_decode_graph(vae, latents: torch.Tensor) -> VaeDecodeGraph:
    mode = os.getenv('REALITA_VAE_FUSED', 'off')
    if mode not in ('off', 'fast', 'full', 'both', 'fp8fast', 'fp8all'):
        raise ValueError(f'Unknown REALITA_VAE_FUSED mode: {mode}')
    fast = getattr(vae, 'fast_decoder', False)
    fp8 = mode == 'fp8all' or (mode == 'fp8fast' and fast)
    fused = mode in ('both','fp8all','fp8fast') or mode == ('fast' if fast else 'full')
    key = (
        fused,fp8,
        vae, tuple(latents.shape), str(latents.device),
        bool(getattr(vae, "use_tiling", False)),
        int(getattr(vae, "tile_sample_min_height", 0)),
        int(getattr(vae, "tile_sample_min_width", 0)),
        int(getattr(vae, "tile_sample_min_overlap_height", 0)),
        int(getattr(vae, "tile_sample_min_overlap_width", 0)),
    )
    g = GRAPHS.get(key)
    if g is None:
        if fused and not getattr(vae, 'sol24', False):
            from .vae_fused import fused_decoder_view
            vae = fused_decoder_view(vae,fp8)
        g = VaeDecodeGraph(vae, latents.shape, latents.device)
        if fp8:
            g.weights = vae
        GRAPHS[key] = g
    return g
