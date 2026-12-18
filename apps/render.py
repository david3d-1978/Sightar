"""Sightar offline audio-driven MP4 export."""

import argparse
import io
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import soundfile as sf

from services.video import SAMPLE_RATE, SIZE, load_backend
from storage import profiles, works


def load_audio(path):
    samples, rate = sf.read(path, dtype="float32", always_2d=True)
    if rate != SAMPLE_RATE:
        import av

        stereo = samples[:, [0, min(1, samples.shape[1] - 1)]].T.copy()
        source = av.AudioFrame.from_ndarray(stereo, format="fltp", layout="stereo")
        source.sample_rate = rate
        converter = av.AudioResampler(format="fltp", layout="stereo", rate=SAMPLE_RATE)
        frames = converter.resample(source) + converter.resample(None)
        if not frames:
            raise ValueError("Empty audio")
        samples = np.concatenate([frame.to_ndarray() for frame in frames], axis=1).T
    if len(samples) < SAMPLE_RATE // 10 or not np.isfinite(samples).all():
        raise ValueError("Expected at least 0.1 s of finite PCM")
    return samples[:, [0, min(1, samples.shape[1] - 1)]].T.copy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--avatar", help="Saved profile ID or unique name")
    source.add_argument("--image", type=Path)
    parser.add_argument(
        "--center",
        nargs=2,
        type=int,
        metavar=("X", "Y"),
        help="Mouth center after crop to 480x640",
    )
    parser.add_argument("--audio", required=True, type=Path)
    parser.add_argument(
        "--output", type=Path, help="New MP4 path. Defaults to the local works library"
    )
    parser.add_argument(
        "--video-backend", default=os.getenv("AVATAR_VIDEO_BACKEND", "vidu-s3-nvfp4")
    )
    args = parser.parse_args()
    if args.output and (args.output.suffix.lower() != ".mp4" or args.output.exists()):
        parser.error("Choose a new .mp4 output path")
    if args.avatar:
        profiles.initialize()
        items = [
            item
            for item in profiles.profiles()
            if args.avatar in (item["id"], item["name"])
        ]
        if len(items) != 1:
            parser.error("Use a unique avatar name or ID")
        item = items[0]
        name = item["name"]
        photo = io.BytesIO(profiles.image(item["id"], item["rev"], "photo")[1])
        center = tuple(args.center or item["center"])
    else:
        photo = args.image
        name = photo.stem
        center = tuple(args.center or (240, 320))
    if not all(0 <= v < n for v, n in zip(center, SIZE)):
        parser.error("Mouth center outside 480x640")
    with Image.open(photo) as src:
        image = ImageOps.fit(ImageOps.exif_transpose(src).convert("RGB"), SIZE)
    pcm = load_audio(args.audio)
    cache = profiles.DB.parent / "avatar_cache"
    if args.video_backend == "vidu-s3-nvfp4":
        from services.video.vidu import ViduBackend
        video = ViduBackend(cache, size=(512, 704), studio=True)
        image = ImageOps.fit(image, (512, 704))
        center = (round((center[0] - 240) * 1.1 + 256), round(center[1] * 1.1))
    else:
        video = load_backend(args.video_backend, cache)
    writer = works.Archive(
        dict(avatar=name, title=args.audio.name), pcm, output=args.output
    )

    def emit(batch, count):
        previous = writer.frames
        for frame in batch:
            writer.append(frame)
        if writer.failed or writer.frames - previous != count:
            raise RuntimeError("Invalid batch or MP4 encoder failure")

    try:
        result = video.generate(image, pcm, center, emit)
        if result.frames != writer.frames:
            raise RuntimeError("Incomplete render")
        saved = writer.publish()
        if not saved:
            raise RuntimeError("MP4 export failed")
        print(args.output or works.ROOT / saved / "video.mp4")
    finally:
        writer.close()


if __name__ == "__main__":
    main()
