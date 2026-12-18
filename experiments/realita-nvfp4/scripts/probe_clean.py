"""Eager-only quality probe for hybrid clean/noisy KV. No graph reuse across depths."""

from pathlib import Path
from unittest.mock import patch
import torch
from bench_stream import RealitaEngine, EngineConfig, GLOBAL, MOTION
from realita_nvfp4.graph_runner import ChunkGraphRunner
from realita_nvfp4.upstream.pipeline import SenseNovaRealitaPipeline as Pipe, chunk_key

forward = Pipe._forward_chunk


def hybrid(depth):
    def run(pipe, cache, plan, state, sigma, chunk_index, **kw):
        args = pipe, cache, plan, state, sigma, chunk_index
        if not kw["clean"]:
            if (
                kw["step_id"] == pipe.config.num_inference_steps - 1
                and chunk_index + 1 < plan.num_chunks
            ):
                kw["persist_noisy"] = True
            return forward(*args, **kw)
        key = chunk_key(chunk_index)
        assert key in cache._entry_loc and all(key in b for b in cache._buffers)
        if depth == 0:
            return None
        # Unregister only the layers to be recomputed. Their arena addresses
        # remain bound, so eager cache publication overwrites the same slots.
        for block in cache._buffers[:depth]:
            del block[key]
        model = pipe.transformer
        with patch.object(model, "blocks", model.blocks[:depth]):
            result = forward(*args, **kw)
        assert all(key in b for b in cache._buffers)
        return result

    return run


def main():
    root = Path("upstream/examples/01_refa2va")
    request = dict(
        prompt=GLOBAL,
        motion_prompt=MOTION,
        seed=42,
        num_frames=260,
        reference_image=root / "reference.jpg",
        reference_audio=root / "audio.wav",
    )
    engine = RealitaEngine(EngineConfig(mouth_center=(218, 260), mouth_size=256))
    with patch.object(ChunkGraphRunner, "run", lambda self, model, **kw: model(**kw)):
        ref = engine.generate(**request)
        from bench_384 import video_metrics

        for depth in (50, 20, 40, 49, 0):
            with patch.object(Pipe, "_forward_chunk", hybrid(depth)):
                out = engine.generate(**request)
            if depth == 50:
                assert torch.equal(ref.video, out.video) and torch.equal(
                    ref.audio, out.audio
                )
            a, b = ref.audio.double().flatten(), out.audio.double().flatten()
            print(
                "DEPTH",
                depth,
                "cos",
                torch.cosine_similarity(a, b, dim=0).item(),
                "rms",
                (a - b).square().mean().sqrt().item(),
            )
            with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
                video_metrics(ref.video, out.video)
                video_metrics(
                    ref.video[..., 234:286, 172:264], out.video[..., 234:286, 172:264]
                )
            del out


if __name__ == "__main__":
    main()
