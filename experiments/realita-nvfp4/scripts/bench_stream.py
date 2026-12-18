"""Measure real CPU A/V delivery, including lookahead, rolling KV and decoder tails."""

from _bootstrap import OUTPUTS
import argparse
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch
from contextlib import ExitStack

import numpy as np
import torch
from portrait_prompt import GLOBAL, MOTION

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from realita_nvfp4.engine import EngineConfig, RealitaEngine


def report(rows, frames, wall):
    intervals = np.array([r["dt"] for r in rows[1:]])
    # Playback can start only after enough media is ready to bridge the next delivery.
    start = max(r["t"] - prev["ready"] for prev, r in zip(rows, rows[1:]))
    return dict(
        fps=frames / wall,
        p50_ms=np.median(intervals) * 1000,
        p95_ms=np.percentile(intervals, 95) * 1000,
        worst_ms=intervals.max() * 1000,
        over_budget=int((intervals > 17 / 24).sum()),
        start_s=start,
        first_av_s=next(r["t"] for r in rows if r["ready"] > 0),
        peak_GB=max(r["peak"] for r in rows),
        reserved_GB=max(r["reserved"] for r in rows),
    )


def verify(engine, request, out):
    # Keep this check short. Compare against clean-KV eager DiT, original
    # serial video path and one full audio decode, all using the same RNG.
    from realita_nvfp4.graph_runner import ChunkGraphRunner
    from realita_nvfp4 import transformer, fast_kernels, svdquant_linear

    with (
        patch.object(ChunkGraphRunner, "run", lambda self, model, **kw: model(**kw)),
        patch.object(engine._pipe._graph_runner.cache, "v_peaks", None),
        patch.object(engine._pipe._graph_runner.cache, "k_sums", None),
        patch.object(transformer, "FUSE_ROLLING_ROPE", False),
        patch.object(transformer, "FUSE_RESIDUAL", False),
        patch.object(transformer, "FUSE_NEXT", False),
        patch.object(transformer, "WRITE_ONLY_KV", False),
        patch.object(fast_kernels, "SPLIT_KV", False),
        patch.object(fast_kernels, "PACK_REFINE", False),
        patch.object(svdquant_linear, "FUSE_FC1", False),
        patch.dict(os.environ, {"REALITA_STREAM_AUDIO_GRAPH": "0"}),
    ):
        ref = engine.generate(**request)
    v, a = [], []

    def collect(i, video, audio):
        v.extend(video)
        a.extend(audio)

    engine.generate(**request, on_chunk=collect)
    from bench_384 import export_comparison, video_metrics

    video, audio = torch.cat(v, 2), torch.cat(a, -1)
    assert video.shape == ref.video.shape and audio.shape == ref.audio.shape
    assert torch.isfinite(video).all() and torch.isfinite(audio).all()
    diff = (ref.audio - audio).float()
    print(
        "VERIFY",
        "video_exact",
        torch.equal(video, ref.video),
        "audio_exact",
        torch.equal(audio, ref.audio),
        "audio_max",
        diff.abs().max().item(),
        "audio_rms",
        diff.square().mean().sqrt().item(),
        "audio_cos",
        torch.nn.functional.cosine_similarity(
            audio.flatten().double(), ref.audio.flatten().double(), dim=0
        ).item(),
    )
    with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
        video_metrics(ref.video, video)
        y0, y1, x0, x1 = (
            round(i * request["width"] / 384) for i in (234, 286, 172, 264)
        )
        if (request["width"], request["height"]) == (480, 640):
            y0, y1 = 220, 285
        video_metrics(ref.video[..., y0:y1, x0:x1], video[..., y0:y1, x0:x1])
    export_comparison(Path(out).name, 42, (video, audio))
    torch.testing.assert_close(video, ref.video, rtol=0, atol=0)
    assert diff.square().mean().sqrt() < 1e-4


class Recorder:
    """Bound the encoding backlog to two chunks, propagating worker errors."""

    def __init__(self, path, width=384, height=640):
        import av
        from collections import deque
        from concurrent.futures import ThreadPoolExecutor

        self.pending = deque()
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.mux = av.open(path, "w")
        self.video = self.mux.add_stream("libx264", rate=24)
        self.video.width, self.video.height = width, height
        self.video.pix_fmt = "yuv420p"
        self.video.options = {"preset": "veryfast", "crf": "15", "tune": "zerolatency"}
        self.audio = self.mux.add_stream("aac", rate=32000)
        self.audio.layout = "stereo"
        self.audio.bit_rate = 192000
        self.pts = 0

    def encode(self, video, audio):
        import av

        for part in video:
            for frame in part[0].permute(1, 2, 3, 0).numpy():
                pixels = np.ascontiguousarray(
                    (frame * 255).round().clip(0, 255).astype(np.uint8)
                )
                self.mux.mux(
                    self.video.encode(
                        av.VideoFrame.from_ndarray(pixels, format="rgb24")
                    )
                )
        for part in audio:
            f = av.AudioFrame.from_ndarray(
                part.reshape(2, -1).contiguous().numpy(), format="fltp", layout="stereo"
            )
            f.sample_rate = 32000
            f.pts = self.pts
            self.pts += f.samples
            self.mux.mux(self.audio.encode(f))

    def submit(self, video, audio):
        if len(self.pending) >= 2:
            self.pending.popleft().result()
        self.pending.append(self.pool.submit(self.encode, video, audio))

    def close(self):
        self.pool.shutdown()
        try:
            for f in self.pending:
                f.result()
            self.mux.mux(self.video.encode())
            self.mux.mux(self.audio.encode())
        finally:
            self.mux.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--width", type=int, choices=(384, 480), default=384)
    p.add_argument("--chunks", type=int, default=32)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--long", type=int, default=0)
    p.add_argument("--verify", action="store_true")
    p.add_argument(
        "--profile-dit",
        action="store_true",
        help="Time noisy and clean forwards with CUDA events on the long trial",
    )
    p.add_argument("--record", action="store_true")
    p.add_argument(
        "--compare",
        action="store_true",
        help="After warmup, alternate serial/parallel delivery in ABBA order",
    )
    p.add_argument("--out", default=str(OUTPUTS / "stream"))
    p.add_argument(
        "--stages",
        action="store_true",
        help="Two warmups then mirrored serial/video/audio trials",
    )
    p.add_argument(
        "--crop-3x4",
        action="store_true",
        help="Center-crop reference to 480x640 at --width 480",
    )
    p.add_argument(
        "--drive",
        action="store_true",
        help="RefA2V with the original audio as driving PCM, up to 15 seconds",
    )
    p.add_argument(
        "--tile32",
        action="store_true",
        help="FAST8 with LocAvatar 32px minimum spatial overlap",
    )
    p.add_argument("--sol24", action="store_true")
    p.add_argument("--showcase-kv", action="store_true")
    args = p.parse_args()
    with ExitStack() as stack:
        if args.drive:
            if args.verify or max(args.chunks, args.long) > 21:
                p.error("--drive needs <=21 chunks and does not support --verify")
        if args.sol24:
            from realita_nvfp4 import fast_vae_loader
            from realita_nvfp4.sol_vae import load_sol24

            stack.enter_context(
                patch.object(fast_vae_loader, "load_fast8_video_vae", load_sol24)
            )
        if args.tile32 and args.sol24:
            p.error("--tile32 applies to FAST8 only")
        run(args, p)


def run(args, p):
    if args.stages:
        if args.compare or os.getenv("REALITA_STREAM_PARALLEL") == "1":
            p.error("stage tests require separate serial scheduling")
        args.repeat = 8
        modes = (
            "serial",
            "serial",
            "serial",
            "video",
            "audio",
            "audio",
            "video",
            "serial",
        )
        timings = {key: [] for key in modes}
    if args.compare and (args.repeat < 6 or (args.repeat - 2) % 4):
        p.error("--compare requires two warmups followed by complete groups of four")
    if args.record and not args.long:
        p.error("--record needs --long")
    width, height = args.width, args.width * 5 // 3
    root = Path("upstream/examples/01_refa2va")
    reference = root / "reference.jpg"
    center = (218, 260) if width == 384 else (273, 325)
    if args.crop_3x4:
        if width != 480:
            p.error("--crop-3x4 requires --width 480")
        from PIL import Image, ImageOps

        height = 640
        center = (273, 252)
        with Image.open(reference) as source:
            reference = ImageOps.fit(
                source.convert("RGB"), (width, height), method=Image.Resampling.BICUBIC
            )
        reference.save(args.out + "_input.png")
    trials = {False: [], True: []}
    e = RealitaEngine(
        EngineConfig(
            mouth_center=None if args.sol24 else center,
            mouth_size=256,
            sink_chunk_num=0 if args.showcase_kv else 1,
            source_pcm=args.drive,
            fast8_overlap=32 if args.tile32 else 64,
            reuse_last_step_kv=args.showcase_kv,
        )
    )
    request = dict(
        width=width,
        height=height,
        prompt=GLOBAL,
        motion_prompt=MOTION,
        reference_image=reference,
        task="refa2v" if args.drive else "refa2va",
        reference_audio=None if args.drive else root / "audio.wav",
        target_audio=root / "audio.wav" if args.drive else None,
        seed=42,
    )
    for trial, chunks in enumerate(
        [args.chunks] * args.repeat + ([args.long] if args.long else [])
    ):
        frames = 17 * (chunks - 1) + 5
        if args.stages:
            stage = (
                modes[trial]
                if trial < args.repeat
                else min(timings, key=lambda k: np.mean(timings[k]))
            )
            os.environ["REALITA_OVERLAP_STAGE"] = stage
            print("STAGE", trial, stage, flush=True)
        if args.compare and 2 <= trial < args.repeat:
            os.environ["REALITA_STREAM_PARALLEL"] = (
                "1" if (trial - 2) % 4 in (1, 2) else "0"
            )
        if args.compare and trial == args.repeat:
            # Select once, before measuring the independent long request.
            os.environ["REALITA_STREAM_PARALLEL"] = str(
                int(np.median(trials[True]) < np.median(trials[False]))
            )
        recorder = (
            Recorder(args.out + ".mp4", width, height)
            if args.record and trial == args.repeat
            else None
        )
        rows = []
        v = a = 0

        profile = args.profile_dit and trial == args.repeat
        events = []

        stages = {}
        callback_ms = 0.0

        def measure(fn, name):
            def wrapped(*args, **kwargs):
                label = name
                if name == "decoder":
                    label = "fast" if args[0].fast else "local"
                begin = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                begin.record()
                result = fn(*args, **kwargs)
                end.record()
                stages.setdefault(label, []).append((begin, end))
                return result

            return wrapped

        def timed_run(runner, model, **kw):
            if kw["streaming_mode"] == "condition":
                return original(runner, model, **kw)
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            out = original(runner, model, **kw)
            end.record()
            events.append((kw.get("cache_only", False), begin, end))
            return out

        def receive(i, video, audio):
            nonlocal v, a, callback_ms
            t = time.perf_counter() - start
            g = e._pipe._graph_runner
            assert i == len(rows)
            v += sum(x.shape[2] for x in video)
            a += sum(x.shape[-1] for x in audio)
            row = dict(
                i=i,
                t=t,
                dt=t - (rows[-1]["t"] if rows else 0),
                v=v,
                a=a,
                ready=min(v / 24, a / 32000),
                alloc=torch.cuda.memory_allocated() / 1e9,
                peak=torch.cuda.max_memory_allocated() / 1e9,
                reserved=torch.cuda.memory_reserved() / 1e9,
                graphs=len(g.entries),
                replay=g.replays,
            )
            if profile:
                delivered = torch.cuda.Event(enable_timing=True)
                delivered.record()
                delivered.synchronize()
                for name in ("video", "fast", "local", "audio", "async_copy"):
                    row[name + "_ms"] = sum(
                        a.elapsed_time(b) for a, b in stages.get(name, ())
                    )
                row["callback_prev_ms"] = callback_ms
                if (
                    "video" in stages
                    and "audio" in stages
                    and os.getenv("REALITA_OVERLAP_STAGE", "serial") == "serial"
                ):
                    row["video_delivery_ms"] = stages["video"][-1][1].elapsed_time(
                        stages["audio"][0][0]
                    )
                    row["audio_delivery_ms"] = stages["audio"][-1][1].elapsed_time(
                        delivered
                    )
                # Cross-stream timestamps are valid after both delivery fences.
                if stages.get("video") and stages.get("audio"):
                    video_end = stages["video"][-1][1]
                    audio_begin, audio_end = (
                        stages["audio"][0][0],
                        stages["audio"][-1][1],
                    )
                    row["audio_lead_ms"] = audio_begin.elapsed_time(video_end)
                    row["audio_tail_ms"] = video_end.elapsed_time(audio_end)
                stages.clear()
                for clean, name in ((True, "clean_ms"), (False, "denoise_ms")):
                    row[name] = sum(
                        a.elapsed_time(b) for c, a, b in events if c == clean
                    )
                events.clear()
            if args.sol24 and "fast_ms" in row:
                row["sol24_ms"] = row.pop("fast_ms")
            if audio:
                samples = np.concatenate([x.numpy() for x in audio], axis=-1)
                assert np.isfinite(samples).all()
                row["audio_rms"] = float(np.sqrt(np.mean(samples * samples)))
            if video:
                samples = video[0].numpy()[..., ::8, ::8]
                assert np.isfinite(samples).all()
                row["motion"] = float(np.abs(np.diff(samples, axis=2)).mean())
                if (
                    args.long
                    and trial == args.repeat
                    and (i in (1, chunks // 2, chunks - 1) or i % 30 == 0)
                ):
                    from PIL import Image

                    rgb = video[0][0, :, 0].permute(1, 2, 0).numpy()
                    Image.fromarray(
                        (rgb * 255).round().clip(0, 255).astype(np.uint8)
                    ).save(f"{args.out}_frame{i}.png")
            rows.append(row)
            if recorder:
                recorder.submit(video, audio)
            torch.cuda.reset_peak_memory_stats()
            print(json.dumps(row), flush=True)
            callback_ms = (time.perf_counter() - start - t) * 1000

        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        try:
            if profile:
                from realita_nvfp4.graph_runner import ChunkGraphRunner

                original = ChunkGraphRunner.run
                from realita_nvfp4.upstream.vae_handler import (
                    VideoDecoder,
                    AudioDecoder,
                )
                from realita_nvfp4.vae_graph import VaeDecodeGraph
                from realita_nvfp4.upstream import pipeline

                with ExitStack() as stack:
                    stack.enter_context(
                        patch.object(ChunkGraphRunner, "run", timed_run)
                    )
                    for cls, method, label in (
                        (VideoDecoder, "push", "video"),
                        (AudioDecoder, "push", "audio"),
                        (VaeDecodeGraph, "run", "decoder"),
                        (pipeline, "_copy_video_async", "async_copy"),
                    ):
                        stack.enter_context(
                            patch.object(
                                cls, method, measure(getattr(cls, method), label)
                            )
                        )
                    e.generate(**request, num_frames=frames, on_chunk=receive)
            else:
                e.generate(**request, num_frames=frames, on_chunk=receive)
            wall = time.perf_counter() - start
        finally:
            if recorder:
                recorder.close()
        assert (
            v == frames and len(rows) == chunks and a == round(frames / 24 * 40) * 800
        )
        summary = report(rows, frames, wall)
        summary["parallel"] = (
            os.getenv("REALITA_STREAM_PARALLEL") == "1"
            or os.getenv("REALITA_OVERLAP_STAGE", "serial") != "serial"
        )
        summary["optimizations"] = {
            flag: os.getenv("REALITA_" + flag) == "1"
            for flag in ("EARLY_AUDIO", "FUSE_FC1", "PACK_REFINE")
        }
        summary.update(
            tile32=args.tile32,
            task=request["task"],
            crop_3x4=args.crop_3x4,
            width=width,
            height=height,
            decoder="sol24" if args.sol24 else "fast8_local256",
            showcase_kv=args.showcase_kv,
        )
        summary["stage"] = os.getenv("REALITA_OVERLAP_STAGE", "serial")
        if args.stages and 2 <= trial < args.repeat:
            timings[stage].append(wall)
        if trial >= 2 and trial < args.repeat:
            trials[os.getenv("REALITA_STREAM_PARALLEL") == "1"].append(wall)
        print("RESULT", trial, wall, summary, flush=True)
        Path(f"{args.out}_{trial}.json").write_text(
            json.dumps(
                dict(wall=wall, frames=frames, rows=rows, summary=summary), indent=2
            )
        )
    if args.verify:
        verify(e, dict(request, num_frames=17 * 15 + 5), args.out)


if __name__ == "__main__":
    main()
