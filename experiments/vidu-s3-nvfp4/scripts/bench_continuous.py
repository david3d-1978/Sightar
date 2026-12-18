"""Per-batch timings, RGB hash and allocator stats on a single local GPU."""

from pathlib import Path
import time
import hashlib
import json
import os
import argparse
import numpy as np
from PIL import Image, ImageOps
from services.video import load_backend
from apps.render import load_audio
from storage.works import Archive


def main():
    out = Path(os.environ["SIGHTAR_RUN_DIR"])
    parser = argparse.ArgumentParser(
        description="Matched 480x640 portraits and sustained Vidu delivery"
    )
    parser.add_argument("tag", choices=["base", "ahead", "realita"])
    tag = parser.parse_args().tag
    if tag != "realita":
        os.environ["VIDU_AUDIO_PREFETCH"] = "1" if tag == "ahead" else "0"
    im = ImageOps.fit(
        Image.open("upstream/examples/01_refa2va/reference.jpg").convert("RGB"),
        (480, 640),
    )
    pcm = load_audio(Path("upstream/examples/01_refa2va/audio.wav"))
    assert pcm.shape == (2, 96000), "Expected the 3 second 32 kHz reference clip"
    v = load_backend(
        "realita-nvfp4" if tag == "realita" else "vidu-s3-nvfp4",
        Path("data/avatar_cache"),
    )
    center = (273, 252)
    v.prepare([(im, center)])
    v.warmup(im, center, pcm, print, lambda: None)
    import torch

    def run(name, x, save):
        writer = Archive({}, x, output=out / (name + ".mp4")) if save else None
        times = []
        sha = hashlib.sha256()

        def emit(batch, n):
            t = time.perf_counter() - start
            row = [
                len(times),
                t,
                t - (times[-1][1] if times else 0),
                torch.cuda.memory_allocated() / 2**30,
                torch.cuda.memory_reserved() / 2**30,
                n,
            ]
            times.append(row)
            if len(times) % 16 == 0 or len(times) < 3:
                print(row, flush=True)
            for a in batch:
                sha.update(np.ascontiguousarray(a))
                if writer:
                    writer.append(a)

        start = time.perf_counter()
        try:
            res = v.generate(im, x, center, emit)
            elapsed = time.perf_counter() - start
            if writer:
                assert writer.publish()
        finally:
            if writer:
                writer.close()
        assert (
            sum(r[-1] for r in times) == res.frames == round(x.shape[-1] * 24 / 32000)
        )
        info = dict(
            fps=res.frames / elapsed,
            seconds=elapsed,
            peak=res.vram_gb / 1.073741824,
            first=times[0][1],
            hash=sha.hexdigest(),
            graph=getattr(v, "last_stats", {}),
        )
        print(name, info)
        (out / (name + ".json")).write_text(json.dumps(dict(**info, rows=times)))

    run(tag + "short", pcm, True)
    if tag != "realita":
        run(tag, np.tile(pcm, (1, 60)), False)


if __name__ == "__main__":
    main()
