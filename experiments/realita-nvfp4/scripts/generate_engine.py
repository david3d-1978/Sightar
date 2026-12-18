"""Generate a clip through the high-level RealitaEngine API.

Example (RefA2VA, 384x640, 22 frames):
  python -m experiments run realita-nvfp4 generate_engine --frames 22 --width 384 --height 640
"""
from __future__ import annotations

from _bootstrap import OUTPUTS
import argparse
import json
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from realita_nvfp4.engine import EngineConfig, RealitaEngine  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--preset", choices=("auto", "portrait", "example"), default="auto")
    ap.add_argument("--motion-prompt", default=None)
    ap.add_argument("--image", default=str(REPO_ROOT / "upstream/examples/01_refa2va/reference.jpg"))
    ap.add_argument("--ref-audio", default=str(REPO_ROOT / "upstream/examples/01_refa2va/audio.wav"))
    ap.add_argument("--target-audio", default=None)
    ap.add_argument("--task", choices=("refa2va", "refa2v"), default="refa2va")
    ap.add_argument("--frames", type=int, default=22)
    ap.add_argument("--width", type=int, default=384)
    ap.add_argument("--height", type=int, default=640)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model-root", default=None)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--out", default=str(OUTPUTS / "engine_gen"))
    ap.add_argument("--save-pt", action="store_true")
    ap.add_argument("--no-fast8", action="store_true")
    ap.add_argument("--mouth-center", nargs=2, type=int, metavar=("X", "Y"),
                    help="Refine a fixed region with the 36-layer VAE (output pixels)")
    ap.add_argument("--mouth-size", type=int, choices=(224, 256), default=224)
    ap.add_argument("--keep-ref-vae", action="store_true")
    ap.add_argument("--reuse-kv", action="store_true")
    ap.add_argument("--warmup", action="store_true")
    ap.add_argument("--repeat", type=int, default=1,
                    help="Repeat the same request in one engine and save only the last output")
    args = ap.parse_args()
    if args.repeat < 1:
        ap.error("--repeat must be positive")

    if args.prompt is None or args.motion_prompt is None:
        example = json.load(
            open(REPO_ROOT / "upstream/examples/examples.json", encoding="utf-8"))[0]
        from portrait_prompt import prompts
        global_text, motion = prompts(example, args.image, args.preset)
        if args.prompt is None:
            args.prompt = global_text
        if args.motion_prompt is None:
            args.motion_prompt = motion

    cfg = EngineConfig(
        use_fast8_vae=not args.no_fast8,
        mouth_center=tuple(args.mouth_center) if args.mouth_center else None,
        mouth_size=args.mouth_size,
        release_reference_vae=not args.keep_ref_vae,
        cache_dir=args.cache_dir,
        reuse_last_step_kv=args.reuse_kv,
    )
    engine = RealitaEngine(cfg, model_root=args.model_root)
    print(engine.paths.summary(), flush=True)
    if args.warmup:
        engine.warmup(num_frames=args.frames, width=args.width, height=args.height)

    kwargs = dict(
        prompt=args.prompt,
        motion_prompt=args.motion_prompt,
        reference_image=args.image,
        num_frames=args.frames,
        height=args.height,
        width=args.width,
        seed=args.seed,
        task=args.task,
    )
    if args.task == "refa2va":
        kwargs["reference_audio"] = args.ref_audio
    else:
        kwargs["target_audio"] = args.target_audio or args.ref_audio

    for i in range(args.repeat):
        t0 = time.perf_counter()
        result = engine.generate(**kwargs)
        wall = time.perf_counter() - t0
        print(
            f"generated video {tuple(result.video.shape)} audio {tuple(result.audio.shape)} "
            f"run={i+1} wall={wall:.4f}s fps={args.frames/wall:.3f} "
            + ", ".join(f"{k}={v:.2f}s" for k, v in result.timings.items()),
            flush=True,
        )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    import numpy as np
    import soundfile as sf
    import av

    frames = (result.frames_bhwc().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
    container = av.open(str(out) + ".mp4", "w")
    stream = container.add_stream("h264", rate=24)
    stream.width, stream.height = args.width, args.height
    stream.pix_fmt = "yuv420p"
    for frame in frames:
        for pkt in stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
            container.mux(pkt)
    for pkt in stream.encode(None):
        container.mux(pkt)
    container.close()
    audio = result.audio.numpy()
    if audio.ndim == 3:
        audio = audio[0]
    sf.write(str(out) + ".wav", audio.T, result.sample_rate)
    if args.save_pt:
        torch.save({"video": result.video, "audio": result.audio}, str(out) + ".pt")
    print(f"saved {out}.mp4 / .wav", flush=True)


if __name__ == "__main__":
    main()
