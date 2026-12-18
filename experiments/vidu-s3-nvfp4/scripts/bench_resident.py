from pathlib import Path
import json
import hashlib
from time import perf_counter as clock
import os
import numpy as np
from PIL import Image, ImageOps
from services.video import load_backend
from apps.render import load_audio


def main():
    root = Path(__file__).resolve().parents[1]
    out = Path(os.getenv("SIGHTAR_RUN_DIR", root / "runs/resident480"))
    out.mkdir(parents=True, exist_ok=True)
    assets = Path(os.getenv("VIDU_S3_VIDU_ROOT", root / "local/Vidu-S3")) / "assets"
    image = ImageOps.fit(
        Image.open(assets / "avatar_example_image.png").convert("RGB"), (480, 640)
    )
    other = ImageOps.fit(
        Image.open("upstream/examples/01_refa2va/reference.jpg").convert("RGB"),
        (480, 640),
    )
    full = load_audio(assets / "avatar_example_audio.wav")
    pcm = full[:, : 8 * 32000]
    center = (240, 300)
    backend = load_backend("vidu-s3-nvfp4", Path("data/avatar_cache"))
    start = clock()
    backend.prepare([(image, center), (other, center)])
    print("load", clock() - start)
    records = {}
    digests = []
    for name, im, samples in [
        ("warm", image, pcm[:, :160000]),
        ("first", image, pcm),
        ("idle", other, pcm[:, :96000] * 0),
        ("switch", other, pcm[:, :80800]),
        ("repeat", image, pcm),
        ("long", image, full),
    ]:
        times = []
        digest = hashlib.sha256()

        def emit(batch, n):
            times.append(clock() - start)
            assert len(batch) == n
            digest.update(batch.tobytes())

        start = clock()
        result = backend.generate(im, samples, center, emit, idle=name == "idle")
        elapsed = clock() - start
        print(
            name,
            result,
            backend.last_stats,
            "seconds",
            round(elapsed, 3),
            "fps",
            round(result.frames / elapsed, 2),
            "times",
            np.round(np.diff([0] + times), 3),
            "hash",
            digest.hexdigest()[:12],
        )
        assert result.frames == (samples.shape[1] * 24 + 31999) // 32000
        if name in ("first", "repeat", "long"):
            assert (
                backend.last_stats["captures"] == 0
                and backend.last_stats["replays"] > 0
            )
        realtime = max(t - i * 0.5 for i, t in enumerate(times))
        records[name] = dict(
            times=times,
            frames=result.frames,
            seconds=elapsed,
            fps=result.frames / elapsed,
            vram_gb=result.vram_gb,
            playback_buffer_s=realtime,
            sha256=digest.hexdigest(),
            **backend.last_stats,
        )
        (out / "resident.json").write_text(json.dumps(records, indent=2))
        if name != "long":
            digests.append(digest.digest())
    assert digests[1] == digests[-1], "Different outputs after portrait switch"


if __name__ == "__main__":
    main()
