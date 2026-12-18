"""CPU diagnostics on 24 fps RefA2VA recordings. See docs/23-sol-stream.md."""

# ruff: noqa: E402
from _bootstrap import OUTPUTS
import sys
import hashlib
from pathlib import Path
import av
import numpy as np
from PIL import Image

ROOT = OUTPUTS
DEP = Path(__file__).resolve().parents[1] / "outputs/face_eval"
sys.path.insert(0, str(DEP.resolve()))
import matplotlib.pyplot  # noqa: F401
import cv2
import mediapipe as mp

cv2.setNumThreads(1)
reference = Path("upstream/examples/01_refa2va/reference.jpg")
names = ["gemm_early", "local_match", "sol_stream"]


def track(det, img):
    faces = det.detect(
        mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img))
    ).face_landmarks
    if not faces:
        return None
    pts = np.array([(p.x, p.y) for p in faces[0]]) * [img.shape[1], img.shape[0]]
    return pts[[33, 133, 362, 263, 1, 61, 291, 13, 14, 0, 17]].astype(np.float32)


def feature(net, img, p):
    align = np.array([p[:2].mean(0), p[2:4].mean(0), *p[4:7]], np.float32)
    crop = net.alignCrop(
        cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
        np.r_[np.zeros(4, np.float32), align.flatten(), np.float32(1)],
    )
    f = net.feature(crop).flatten().copy()
    return f / np.linalg.norm(f)


def inspect(name, det, net, ref):
    file = ROOT / (name + ".mp4")
    with av.open(str(file)) as m:
        audio = np.concatenate([f.to_ndarray() for f in m.decode(audio=0)], axis=1)
        duration = audio.shape[1] / 32000
        print(
            name,
            "audio",
            duration,
            hashlib.sha256(audio.tobytes()).hexdigest(),
            flush=True,
        )
    rows = []
    with av.open(str(file)) as m:
        for i, f in enumerate(m.decode(video=0)):
            im = f.to_ndarray(format="rgb24")
            assert abs(f.time - i / 24) < 1e-5
            p = track(det, im)
            rms = (
                np.mean(
                    audio[:, round(i * 32000 / 24) : round((i + 1) * 32000 / 24)] ** 2
                )
                ** 0.5
            )
            if p is None:
                rows.append([rms] + [np.nan] * 6)
                continue
            opening = np.linalg.norm(p[7] - p[8]) / np.linalg.norm(p[5] - p[6])
            x, y = np.rint(p[7:9].mean(0)).astype(int)
            g = cv2.cvtColor(im[y - 10 : y + 10, x - 18 : x + 18], cv2.COLOR_RGB2GRAY)
            sharp = cv2.Laplacian(g, cv2.CV_32F).var() ** 0.5
            ident = float(feature(net, im, p) @ ref) if i % 12 == 0 else np.nan
            rows.append([rms, opening, x, y, sharp, ident, np.linalg.norm(p[5] - p[6])])
    assert len(rows) == 3048 and abs(duration - 127) < 0.04
    arr = np.array(rows)
    np.save(ROOT / (name + "_face.npy"), arr)
    report(name, arr)


def report(name, r):
    vol, op, x, y, sharp, ident, width = r.T
    voice = vol > 0.025

    def lag(a, b):
        valid = np.isfinite(b)
        b = np.interp(np.arange(len(b)), np.where(valid)[0], b[valid])
        a = np.log(a + 0.003)
        cor = [
            np.corrcoef(a[8:-8], b[8 + i : len(a) - 8 + i])[0, 1] for i in range(-8, 9)
        ]
        return [int(np.argmax(cor) - 8), round(max(cor), 3), round(cor[8], 3)]

    print(
        name,
        "missing",
        sum(~np.isfinite(op)),
        "voice",
        sum(voice),
        "open",
        np.nanmedian(op[voice]),
        "quiet",
        np.nanmedian(op[~voice]),
        "sharp",
        np.nanmedian(sharp[voice]),
        "id p5 med",
        np.nanpercentile(ident, [5, 50]),
        "quarters",
        [round(np.nanmedian(x), 4) for x in np.array_split(ident, 4)],
        "lag",
        lag(vol, op),
        "quarters",
        [lag(t[:, 0], t[:, 1]) for t in np.array_split(r, 4)],
        "width",
        np.nanmedian(width),
        flush=True,
    )


if __name__ == "__main__":
    opts = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(DEP / "face.task")),
        num_faces=1,
    )
    net = cv2.FaceRecognizerSF.create(str(DEP / "sface.onnx"), "")
    with mp.tasks.vision.FaceLandmarker.create_from_options(opts) as det:
        im = np.asarray(Image.open(reference).convert("RGB"))
        ref = feature(net, im, track(det, im))
        for n in sys.argv[1:]:
            inspect(n, det, net, ref)
