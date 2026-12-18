"""Vidu S3 native-size benchmark. Run one geometry per process."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageOps
from services.video.vidu import ViduBackend, studio_budget
from apps.render import load_audio
from storage.works import Archive

SIZES = {480: 640, 512: 704, 544: 736, 576: 768}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("width", type=int, choices=SIZES)
    parser.add_argument("--seconds", type=int, default=180)
    parser.add_argument(
        "--memory-fraction", type=float, help="Optional CUDA allocator budget"
    )
    parser.add_argument(
        "--cache-caption",
        action="store_true",
        help="Reuse per-layer conditioning for a constant prompt",
    )
    parser.add_argument(
        "--studio", action="store_true", help="Use the platform's Vidu settings"
    )
    args = parser.parse_args()
    os.environ["VIDU_CACHE_CAPTION"] = "1" if args.cache_caption else "0"
    if args.studio and args.memory_fraction is not None:
        parser.error("--studio already sets the platform CUDA allocator budget")
    if args.memory_fraction is not None:
        if not 0 < args.memory_fraction <= 1:
            parser.error("memory fraction must be in (0, 1]")
        import torch

        torch.cuda.set_per_process_memory_fraction(args.memory_fraction, 0)
        print(
            "allocator budget GiB",
            args.memory_fraction
            * torch.cuda.get_device_properties(0).total_memory
            / 2**30,
        )
    w, h = args.width, SIZES[args.width]
    out = Path(os.environ["SIGHTAR_RUN_DIR"]) / str(w)
    out.mkdir(parents=True, exist_ok=True)
    pic = ImageOps.fit(
        Image.open("upstream/examples/01_refa2va/reference.jpg").convert("RGB"), (w, h)
    )
    pcm = load_audio(Path("upstream/examples/01_refa2va/audio.wav"))
    assert pcm.shape == (2, 96000)
    model = ViduBackend(Path("data/avatar_cache"), size=(w, h), studio=args.studio)
    center = (round(273 * w / 480), round(252 * h / 640))
    model.prepare([(pic, center)])
    model.warmup(pic, center, pcm, print, lambda: None)
    import torch

    print("warm", model.last_stats, torch.cuda.memory_reserved() / 2**30)

    def run(label, audio):
        writer = Archive({}, audio, output=out / (label + ".mp4"))
        rows = []
        pending = None

        def encode(batch):
            for frame in batch:
                writer.append(frame)
            if writer.failed:
                raise RuntimeError("MP4 encode failed")

        def emit(batch, n):
            nonlocal pending
            assert batch.shape == (n, h, w, 3)
            t = time.perf_counter() - start
            row = [
                len(rows),
                t,
                t - (rows[-1][1] if rows else 0),
                torch.cuda.memory_allocated() / 2**30,
                torch.cuda.memory_reserved() / 2**30,
                n,
            ]
            rows.append(row)
            if len(rows) % 16 == 0 or len(rows) <= 3:
                print(row, flush=True)
            if pending is not None:
                pending.result()
            pending = pool.submit(encode, batch)

        try:
            with ThreadPoolExecutor(1) as pool:
                start = time.perf_counter()
                result = model.generate(pic, audio, center, emit)
                pending.result()
            assert result.frames == writer.frames == round(audio.shape[1] * 24 / 32000)
            assert writer.publish()
            elapsed = time.perf_counter() - start
        finally:
            writer.close()
        a = np.array(rows)
        gap = a[1:, 2]
        info = dict(
            studio=args.studio,
            kv_frames=model.bb.kv_cache_max_frames,
            seed=model.seed,
            memory_fraction=studio_budget(w) if args.studio else args.memory_fraction,
            cache_caption=args.cache_caption or args.studio,
            caption_hits=model.graph.stats["caption_cache_hits"],
            width=w,
            height=h,
            frames=result.frames,
            seconds=elapsed,
            fps=result.frames / elapsed,
            first=a[0, 1],
            peak=result.vram_gb / 1.073741824,
            reserved=a[:, 4].max(),
            p95=float(np.percentile(gap, 95)),
            worst=gap.max(),
            over=int((gap > 0.5).sum()),
            buffer=float(np.max(a[:, 1] - a[:, 0] * 0.5)),
            graph=model.last_stats,
        )
        print(label, info, flush=True)
        (out / (label + ".json")).write_text(json.dumps(dict(**info, rows=rows)))

    run("short", pcm)
    if args.seconds > 0:
        # Release free segments between trials before the longer KV schedule.
        # Leave the graph, model, geometry and timing interval untouched.
        if torch.cuda.memory_reserved() > 27 * 2**30:
            torch.cuda.empty_cache()
            print("reserved after trim", torch.cuda.memory_reserved() / 2**30)
        run("long", np.resize(pcm.T, (args.seconds * 32000, 2)).T.copy())


if __name__ == "__main__":
    main()
