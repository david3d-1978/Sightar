"""A/B graph replay on the two fixed INT8 latent sequences from document 14."""

import argparse
import hashlib
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from statistics import median
import torch
from compare_vae_rows import (
    OUT,
    video_only,
    run,
    load_fast8_video_vae,
    load_video_vae_int8,
    video_metrics,
)


@torch.no_grad()
def local():
    """Replay the seven exact 256px portrait crops without FAST8 or blending."""
    from realita_nvfp4.vae_graph import get_decode_graph

    h = video_only(load_video_vae_int8())
    data = torch.load(
        OUT / "vae_rows_portrait.pt", weights_only=True, map_location="cpu"
    )
    rows = torch.cat(data["rows"], 1)
    assert hashlib.sha256(rows.view(torch.uint8).numpy()).hexdigest() == data["sha256"]
    z = h.video_latents_from_rows(rows.cuda(), 37, 40, 24)
    left, top = (round((v - 128) / 16) for v in (218, 260))
    crops = [
        z[:, :, i : i + 7, top : top + 16, left : left + 16].contiguous()
        for i in range(0, 31, 5)
    ]
    graphs = {}
    for mode in ("off", "both", "fp8all"):
        os.environ["REALITA_VAE_FUSED"] = mode
        graphs[mode] = get_decode_graph(h.vae, crops[0])
        graphs[mode].run(crops[0])
    torch.cuda.synchronize()
    times = {key: [] for key in graphs}
    for i in range(6):
        for mode in list(graphs) if i % 2 == 0 else list(reversed(graphs)):
            start, end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            start.record()
            for crop in crops:
                graphs[mode].run(crop)
            end.record()
            end.synchronize()
            times[mode].append(start.elapsed_time(end))
    for mode, samples in times.items():
        print(mode, "seven crops ms", median(samples), samples)


@torch.no_grad()
def main():
    h = video_only(load_fast8_video_vae())
    h.vae = load_video_vae_int8()
    h.mouth_size = 256
    for case, x, y in [("portrait", 218, 260), ("close", 178, 292)]:
        h.mouth_center = x, y
        data = torch.load(
            OUT / f"vae_rows_{case}.pt", weights_only=True, map_location="cpu"
        )
        assert (
            hashlib.sha256(
                torch.cat(data["rows"], 1).view(torch.uint8).numpy()
            ).hexdigest()
            == data["sha256"]
        )
        rows = [r.cuda() for r in data["rows"]]
        region = (..., slice(y - 26, y + 26), slice(x - 46, x + 46))
        official = []
        for i in range(124):
            with Image.open(OUT / f"vae_official36_{case}/{i:03}.png") as image:
                official.append(
                    np.asarray(image.crop((x - 46, y - 26, x + 46, y + 26)))
                )
        official = (
            torch.from_numpy(np.stack(official)).permute(3, 0, 1, 2)[None].cuda() / 255
        )
        sheet = Image.new("RGB", (1240, 720), "#101722")
        draw = ImageDraw.Draw(sheet)
        font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 19)
        for col, frame in enumerate((15, 50, 65, 80)):
            draw.text((235 + col * 280, 14), f"#{frame}", font=font)
        for idx, mode in enumerate(["off", "both", "fp8fast", "fp8all"]):
            os.environ["REALITA_VAE_FUSED"] = mode
            run(h, rows, True)
            times = []
            for _ in range(3):
                result, ms, _ = run(h, rows, True)
                times.append(ms)
            print(case, mode, median(times))
            assert torch.isfinite(result).all()
            mouth = (result[region] * 255).round().clamp(0, 255) / 255
            print("Mouth vs official", end=" ")
            with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
                video_metrics(official, mouth)
            draw.text((14, 114 + idx * 166), mode, font=font)
            for col, frame in enumerate((15, 50, 65, 80)):
                pixels = (
                    (mouth[0, :, frame] * 255).byte().permute(1, 2, 0).cpu().numpy()
                )
                sheet.paste(
                    Image.fromarray(pixels).resize(
                        (276, 156), Image.Resampling.NEAREST
                    ),
                    (116 + col * 280, 52 + idx * 166),
                )
            if mode == "off":
                ref = result
            else:
                with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
                    video_metrics(ref, result)
                    video_metrics(ref[region], result[region])
        sheet.save(OUT / f"fused256_{case}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", action="store_true")
    if parser.parse_args().local:
        local()
    else:
        main()
