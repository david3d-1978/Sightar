"""LocAvatar showcase controls. Run one case per fresh process."""

# ruff: noqa: E402
from _bootstrap import OUTPUTS
import argparse
import os
import sys
import json
import statistics
from pathlib import Path
from time import perf_counter as clock
from unittest.mock import patch
from contextlib import ExitStack

for item in """REALITA_EARLY_AUDIO=1 REALITA_FUSE_FC1=1 REALITA_PACK_REFINE=1 REALITA_OVERLAP_STAGE=serial REALITA_K_SUM=0 REALITA_ASYNC_VIDEO_COPY=0 REALITA_V_PEAK=1 REALITA_WRITE_ONLY_KV=1 REALITA_FUSE_NEXT=1 REALITA_K_LAYERS=0 REALITA_FUSE_RESIDUAL=1 REALITA_SPLIT_KV=1 REALITA_KEEP_GRAPH_POOL=1 REALITA_FUSE_ROLLING_ROPE=1 REALITA_STREAM_AUDIO_GRAPH=1 REALITA_ROLLING_GRAPH=1 REALITA_FUSE_ADALN_FP4=1 REALITA_VAE_FUSED=fp8all REALITA_GRAPH=1 REALITA_VAE_GRAPH=1 REALITA_SAGE_LAYOUT=int8""".split():
    k, v = item.split("=")
    os.environ[k] = v
import torch
from portrait_prompt import GLOBAL, MOTION

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from realita_nvfp4.engine import RealitaEngine, EngineConfig
from realita_nvfp4 import upstream_shims as shims
from realita_nvfp4.upstream import pipeline as pipe
from realita_nvfp4.upstream.vae_handler import VideoDecoder, VAEHandler


class SourceAudio:
    """RefA2V reuses the source PCM. No voice synthesis or round-trip decode."""

    def push(self, rows):
        return []

    def finish(self):
        return 0, torch.empty(0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("case", choices=list("ABCD"))
    p.add_argument("--clean", action="store_true")
    p.add_argument("--sink", type=int, choices=[0, 1], default=0)
    p.add_argument("--sync", action="store_true")
    p.add_argument("--repeat", type=int, default=3)
    args = p.parse_args()
    drive = args.case != "A"
    w = 384 if args.case in "AB" else 480
    root = Path("upstream/examples/01_refa2va")
    name = (
        args.case
        + ("_clean" if args.clean else "")
        + ("_sink" if args.sink else "")
        + ("_sync" if args.sync else "")
    )
    engine = RealitaEngine(EngineConfig(reuse_last_step_kv=not args.clean))
    stream = torch.cuda.Stream()
    cls = pipe.SenseNovaRealitaPipeline
    generate, prefill, push, finish = (
        cls.generate,
        cls._prefill,
        VideoDecoder.push,
        VideoDecoder.finish,
    )

    @torch.no_grad()
    def run(self, prepared, *a, **kw):
        self.config = shims.InferenceConfig(
            shims.AttentionConfig(sink_chunk_num=args.sink)
        )
        with ExitStack() as stack:
            if drive:
                enc = pipe.CausalAudioEncoder(self.vae.audio_vae, prepared.target_audio)
                n = int(prepared.geometry[3])
                full = enc.encode_until(n).reshape(2, n, -1)

                class Slices:
                    start = 0

                    def encode_until(self, end):
                        out = (
                            full[:, self.start : end]
                            .reshape(1, -1, full.size(-1))
                            .contiguous()
                        )
                        self.start = end
                        return out

                stack.enter_context(
                    patch.object(pipe, "CausalAudioEncoder", lambda *_: Slices())
                )
                stack.enter_context(
                    patch.object(
                        VAEHandler, "create_audio_decoder", lambda *_: SourceAudio()
                    )
                )
            return generate(self, prepared, *a, **kw)

    def start(self, *a, **kw):
        if not times:
            torch.cuda.synchronize()
            times.append(clock())
        return prefill(self, *a, **kw)

    def decode(self, rows):
        if args.sync:
            return push(self, rows)
        stream.wait_stream(torch.cuda.current_stream())
        rows.record_stream(stream)
        with torch.cuda.stream(stream):
            for f in push(self, rows):
                host = torch.empty_like(f, device="cpu", pin_memory=True)
                host.copy_(f, non_blocking=True)
                frames.append(host)
        return []

    def drain(self):
        torch.cuda.current_stream().synchronize()
        end_loop.append(clock())
        stream.synchronize()
        return finish(self)

    def receive(i, v, a):
        torch.cuda.current_stream().synchronize()
        times.append(clock())
        frames.extend(v)
        audio.extend(a)

    results = []
    with ExitStack() as stack:
        stack.enter_context(patch.object(cls, "generate", run))
        stack.enter_context(patch.object(cls, "_prefill", start))
        stack.enter_context(patch.object(VideoDecoder, "push", decode))
        stack.enter_context(patch.object(VideoDecoder, "finish", drain))
        if args.case == "D":
            from realita_nvfp4 import fast_vae_loader as loader
            from realita_nvfp4.sol_vae import load_sol24

            stack.enter_context(
                patch.object(loader, "load_fast8_video_vae", load_sol24)
            )
        for trial in range(3 + args.repeat):
            times, frames, audio, end_loop = [], [], [], []
            torch.cuda.reset_peak_memory_stats()
            t = clock()
            engine.generate(
                prompt=GLOBAL,
                motion_prompt=MOTION,
                seed=42,
                width=w,
                height=640,
                num_frames=124,
                reference_image=root / "reference.jpg",
                task="refa2v" if drive else "refa2va",
                target_audio=root / "audio.wav" if drive else None,
                reference_audio=None if drive else root / "audio.wav",
                on_chunk=receive,
            )
            wall = clock() - t
            if args.case == "D" and trial == 0:
                from realita_nvfp4.vae_graph import GRAPHS

                graph = next(iter(GRAPHS.values()))
                torch.save(
                    (graph.static_in.cpu(), graph.static_out.cpu()),
                    str(OUTPUTS / "sol_pair.pt"),
                )
            assert len(times) == 9 and sum(x.size(2) for x in frames) == 124
            assert all(
                x.shape[-2:] == (640, w) and torch.isfinite(x).all() for x in frames
            )
            if not drive:
                assert sum(x.size(-1) for x in audio) == 165600
            dt = [y - x for x, y in zip(times, times[1:])]
            import hashlib

            digest = hashlib.sha256()
            for x in frames + audio:
                digest.update(x.numpy().tobytes())
            result = dict(
                hash=digest.hexdigest(),
                trial=trial,
                wall=wall,
                gen=times[-1] - times[0],
                fps=124 / (times[-1] - times[0]),
                steady=107 / (end_loop[0] - times[1]),
                drain=times[-1] - end_loop[0],
                ms=[round(x * 1000, 2) for x in dt],
                peak=torch.cuda.max_memory_allocated() / 2**30,
                reserved=torch.cuda.memory_reserved() / 2**30,
                graphs=len(engine._pipe._graph_runner.entries),
                replays=engine._pipe._graph_runner.replays,
            )
            print("TRIAL", result, flush=True)
            results.append(result)
            (OUTPUTS / f"ctrl_{name}.json").write_text(
                json.dumps(dict(args=vars(args), results=results), indent=2)
            )
    print(
        "MEAN",
        name,
        {
            k: statistics.mean(x[k] for x in results[3:])
            for k in ("gen", "fps", "steady", "wall")
        },
    )


if __name__ == "__main__":
    main()
