"""Frame delivery, A/V timestamps and aligned face diagnostics for bench_sizes."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps


def measure(path, detector, net, reference):
    import cv2
    import mediapipe as mp

    def face(im):
        landmarks = detector.detect(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(im))
        ).face_landmarks
        if not landmarks:
            return None
        pt = np.array([(p.x, p.y) for p in landmarks[0]], np.float32) * np.array(
            [im.shape[1], im.shape[0]], np.float32
        )
        five = np.array(
            [pt[[33, 133]].mean(0), pt[[362, 263]].mean(0), pt[1], pt[61], pt[291]],
            np.float32,
        )
        crop = net.alignCrop(
            cv2.cvtColor(im, cv2.COLOR_RGB2BGR),
            np.r_[np.zeros(4, np.float32), five.ravel(), np.float32(1)],
        )
        feat = net.feature(crop).ravel().copy()
        return pt, feat / np.linalg.norm(feat)

    short = path.stem == "short"
    ref = face(reference)[1]
    frames = []
    rows = []
    h = hashlib.sha256()
    audio = []
    with av.open(str(path)) as c:
        a = c.streams.audio[0]
        assert a.start_time == 0 and a.rate == 32000
        duration = float(a.duration * a.time_base)
        cursor = 0
        for f in c.decode(audio=0):
            assert abs(f.time * a.rate - cursor) < 0.5
            cursor += f.samples
            x = f.to_ndarray()
            h.update(x.tobytes())
            if short:
                audio.append(x)
        # Encoded AAC can include a final, partially used audio block.
        assert 0 <= cursor - round(duration * a.rate) < 1024
    if short:
        audio = np.concatenate(audio, axis=1)
    with av.open(str(path)) as c:
        v = c.streams.video[0]
        v.thread_count = 2
        assert (
            v.start_time == 0
            and v.average_rate == 24
            and abs(float(v.duration * v.time_base) - duration) < 1e-5
        )
        for i, f in enumerate(c.decode(video=0)):
            assert abs(f.time - i / 24) < 1e-5
            # Shift the sampled phase to cover different phonemes of the 3s loop.
            if not short and i % 24 != (12 + 7 * (i // 24)) % 24:
                continue
            img = f.to_ndarray(format="rgb24")
            if short:
                frames.append(Image.fromarray(img))
            result = face(img)
            if result is None:
                rows.append([i] + [np.nan] * 9)
                continue
            pts, feat = result
            x, y = pts[[13, 14]].mean(0)
            size = np.linalg.norm(pts[61] - pts[291])
            opening = np.linalg.norm(pts[13] - pts[14]) / size
            # Evaluate the same apparent mouth size, rather than a fixed patch of the native raster.
            width = round(size * 0.7)
            height = round(size * 0.38)
            patch = img[
                round(y) - height : round(y) + height,
                round(x) - width : round(x) + width,
            ]
            gray = cv2.cvtColor(
                cv2.resize(patch, (72, 40), interpolation=cv2.INTER_AREA),
                cv2.COLOR_RGB2GRAY,
            )
            edges = cv2.Laplacian(gray, cv2.CV_32F).std()
            rms = (
                np.mean(
                    audio[:, round(i * 32000 / 24) : round((i + 1) * 32000 / 24)] ** 2
                )
                ** 0.5
                if short
                else np.nan
            )
            rows.append([i, feat @ ref, x, y, size, opening, edges, rms, *pts[1]])
        count = i + 1
        assert count == v.frames == round(duration * 24)
    a = np.array(rows)
    np.savetxt(
        path.with_suffix(".faces.csv"),
        a,
        delimiter=",",
        header="frame,id,x,y,width,opening,edges,rms,nose_x,nose_y",
    )
    info = dict(
        frames=count,
        duration=duration,
        audio=h.hexdigest(),
        tracked=int(np.isfinite(a[:, 1]).sum()),
        sampled=len(a),
        identity=np.nanmedian(a[:, 1]),
        id05=np.nanpercentile(a[:, 1], 5),
        mouth_px=np.nanmedian(a[:, 4]),
    )
    if short:
        nose = a[:, 8:] * 480 / reference.shape[1]
        info.update(
            edges=np.nanmedian(a[a[:, 7] > 0.025, 6]),
            opening=np.nanpercentile(a[:, 5], 95),
            movement95=np.nanpercentile(
                np.linalg.norm(np.diff(nose, axis=0), axis=1), 95
            ),
            accel95=np.nanpercentile(
                np.linalg.norm(np.diff(nose, n=2, axis=0), axis=1), 95
            ),
        )
    else:
        info.update(first30=np.nanmedian(a[:30, 1]), last30=np.nanmedian(a[-30:, 1]))
    return info, frames, a


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--widths", nargs="+", type=int, default=[480, 512, 544, 576])
    parser.add_argument("--short-only", action="store_true")
    args = parser.parse_args()
    root = args.directory
    deps = Path(
        os.getenv("SIGHTAR_FACE_EVAL", "experiments/realita-nvfp4/outputs/face_eval")
    )
    sys.path.insert(0, str(deps.resolve()))
    import cv2
    import mediapipe as mp

    cv2.setNumThreads(1)
    opts = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(deps / "face.task")),
        num_faces=1,
    )
    net = cv2.FaceRecognizerSF.create(str(deps / "sface.onnx"), "")
    results = {}
    groups = []
    image = Image.open("upstream/examples/01_refa2va/reference.jpg").convert("RGB")
    with mp.tasks.vision.FaceLandmarker.create_from_options(opts) as det:
        for width in args.widths:
            d = root / str(width)
            meta = json.loads((d / "short.json").read_text())
            ref = np.asarray(ImageOps.fit(image, (width, meta["height"])))
            for label in ("short",) if args.short_only else ("short", "long"):
                p = d / (label + ".mp4")
                if not p.exists():
                    continue
                info, frames, a = measure(p, det, net, ref)
                results[f"{width}-{label}"] = info
                print(width, label, info, flush=True)
                if label == "short":
                    groups.append((width, meta["height"], frames, a))
                else:
                    run = json.loads((d / "long.json").read_text())
                    with (d / "delivery.csv").open("w", newline="") as f:
                        writer = csv.writer(f)
                        writer.writerow(
                            [
                                "batch",
                                "elapsed_s",
                                "interval_s",
                                "allocated_gib",
                                "reserved_gib",
                                "frames",
                            ]
                        )
                        writer.writerows(run["rows"])
    (root / "quality.json").write_text(json.dumps(results, indent=2))
    # Identical timestamps chosen by mean aperture across all candidates.
    aperture = np.nanmean([g[3][:, 5] for g in groups], axis=0)
    indices = [k + int(aperture[k : k + 12].argmax()) for k in range(0, 72, 12)]
    sheet = Image.new("RGB", (6 * 208, 348 * len(groups)), "#10191e")
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 17)
    except OSError:
        font = ImageFont.load_default()
    for row, (w, h, frames, a) in enumerate(groups):
        for col, i in enumerate(indices):
            u, y = col * 208, row * 348
            draw.text((u + 8, y + 6), f"{w} x {h}    #{i}", font=font, fill="#cdf4ec")
            if not np.isfinite(a[i, 2]):
                continue
            x0, y0 = a[i, 2:4]
            ratio = w / 480

            def part(x, y, r, b):
                return frames[i].crop(
                    tuple(
                        round(z)
                        for z in (
                            x0 + x * ratio,
                            y0 + y * ratio,
                            x0 + r * ratio,
                            y0 + b * ratio,
                        )
                    )
                )

            sheet.paste(
                part(-102, -136, 102, 60).resize((204, 196), Image.Resampling.LANCZOS),
                (u + 2, y + 31),
            )
            sheet.paste(
                part(-45, -25, 45, 25).resize((204, 113), Image.Resampling.NEAREST),
                (u + 2, y + 230),
            )
    sheet.save(root / "mouth.png")


if __name__ == "__main__":
    main()
