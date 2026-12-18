"""Matched opening comparison of short RefA2VA streams, at equal display size."""

from stream_faces import ROOT, DEP, track, mp, av, np
from PIL import Image, ImageDraw, ImageFont
import json


def measure(width, det, name=None, height=None):
    name = name or f"portrait{width}"
    rows = []
    crops = []
    with av.open(str(ROOT / (name + ".mp4"))) as m:
        print([(s.type, s.frames, float(s.duration * s.time_base)) for s in m.streams])
        audio = np.concatenate([f.to_ndarray() for f in m.decode(audio=0)], axis=1)
    with av.open(str(ROOT / (name + ".mp4"))) as m:
        for i, f in enumerate(m.decode(video=0)):
            im = f.to_ndarray(format="rgb24")
            assert im.shape == (height or width * 5 // 3, width, 3)
            p = track(det, im)
            x, y = np.rint(p[7:9].mean(0)).astype(int)
            span = np.linalg.norm(p[5] - p[6])
            gap = np.linalg.norm(p[7] - p[8]) / span
            rms = np.sqrt(
                np.mean(
                    audio[:, round(i * 32000 / 24) : round((i + 1) * 32000 / 24)] ** 2
                )
            )
            a, b = width // 12, width // 24
            crop = im[y - b : y + b, x - a : x + a]
            crops.append(
                Image.fromarray(crop).resize((400, 200), Image.Resampling.BICUBIC)
            )
            rows.append([span, gap, rms])
    data = np.array(rows)
    assert len(rows) == 124
    print(
        name,
        "median mouth px",
        np.median(data[:, 0]),
        "voiced",
        sum(data[:, 2] > 0.025),
    )
    for i in range(2, 5):
        d = json.loads((ROOT / f"{name}_{i}.json").read_text())
        print(
            i,
            d["wall"],
            {
                k: round(d["summary"][k], 3)
                for k in ["fps", "peak_GB", "p50_ms", "worst_ms"]
            },
        )
    return data, crops


if __name__ == "__main__":
    opts = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(DEP / "face.task")),
        num_faces=1,
    )
    with mp.tasks.vision.FaceLandmarker.create_from_options(opts) as det:
        pairs = [measure(w, det) for w in (384, 480)]
    sheet = Image.new("RGB", (860, 1040), "#102031")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 18)
    for j, (data, crops) in enumerate(pairs):
        x = 20 + j * 420
        draw.text((x, 14), ["384 x 640", "480 x 800"][j], font=font, fill="#7cf3d4")
        voiced = np.where(data[:, 2] > 0.025)[0]
        picked = []
        for row, ratio in enumerate([0.12, 0.2, 0.28, 0.35]):
            available = [i for i in voiced if all(abs(i - t) > 2 for t in picked)]
            ix = min(available, key=lambda i: abs(data[i, 1] - ratio))
            picked.append(ix)
            y = 48 + row * 246
            sheet.paste(crops[ix], (x, y))
            draw.text(
                (x, y + 205),
                f"{ix / 24:.2f}s    width {data[ix, 0]:.1f}px    opening {data[ix, 1]:.2f}",
                font=font,
                fill="white",
            )
    sheet.save(ROOT / "portrait_mouth.png")
