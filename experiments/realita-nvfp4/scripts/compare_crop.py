"""480 portrait comparison. Select closest voiced aperture, pair the two 3:4 decoders by frame."""

from compare_portrait import measure, mp, ROOT, DEP, np, Image, ImageDraw, ImageFont
from stream_faces import cv2, av
import hashlib

opts = mp.tasks.vision.FaceLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=str(DEP / "face.task")),
    num_faces=1,
)
names = ["portrait480", "crop_local", "crop_sol", "crop_tile"]
with mp.tasks.vision.FaceLandmarker.create_from_options(opts) as det:
    series = [measure(480, det, n, 800 if j == 0 else 640) for j, n in enumerate(names)]
sheet = Image.new("RGB", (1260, 1040), "#112031")
draw = ImageDraw.Draw(sheet)
font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 19)
for j, (data, crops) in enumerate(series):
    with av.open(str(ROOT / (names[j] + ".mp4"))) as m:
        pcm = np.concatenate([f.to_ndarray() for f in m.decode(audio=0)], axis=1)
    voiced = np.where(data[:, 2] > 0.025)[0]
    edges = []
    for i in voiced:
        g = cv2.cvtColor(np.asarray(crops[i].resize((80, 40))), cv2.COLOR_RGB2GRAY)
        edges.append(cv2.Laplacian(g[10:30, 22:58], cv2.CV_32F).std())
    print(
        names[j],
        hashlib.sha256(pcm.tobytes()).hexdigest(),
        "mouth edge",
        np.median(edges),
        flush=True,
    )
    if j == 3:
        continue
    x = 15 + 415 * j
    draw.text(
        (x, 14),
        ["480 x 800    Local 256", "480 x 640    Local 256", "480 x 640    Sol-H3 24L"][
            j
        ],
        font=font,
        fill="#7cf3d4",
    )
    if j != 2:
        picked = []
        for ratio in (0.12, 0.2, 0.28, 0.35):
            available = [i for i in voiced if all(abs(i - t) > 2 for t in picked)]
            picked.append(min(available, key=lambda i: abs(data[i, 1] - ratio)))
    for row, i in enumerate(picked):
        y = 48 + row * 246
        sheet.paste(crops[i], (x, y))
        draw.text(
            (x, y + 204),
            f"{i / 24:.2f}s    width {data[i, 0]:.1f}px    opening {data[i, 1]:.2f}",
            font=font,
            fill="white",
        )
sheet.save(ROOT / "crop_mouth.png")


def frames(n):
    with av.open(str(ROOT / (n + ".mp4"))) as m:
        for f in m.decode(video=0):
            yield f.to_ndarray(format="rgb24").astype("float32")


def ssim(x, y):
    def blur(z):
        return cv2.GaussianBlur(z, (11, 11), 1.5)

    a, b = blur(x), blur(y)
    lum = (2 * a * b + 2.55**2) / (a * a + b * b + 2.55**2)
    structure = (2 * (blur(x * y) - a * b) + 7.65**2) / (
        blur(x * x) - a * a + blur(y * y) - b * b + 7.65**2
    )
    return (lum * structure)[5:-5, 5:-5].mean()


scores = []
diffs = []
for a, b in zip(frames("crop_local"), frames("crop_tile"), strict=True):
    scores.append([ssim(a, b), ssim(a[220:285, 214:330], b[220:285, 214:330])])
    diff = (a - b) ** 2
    seam = np.abs(np.diff(b, axis=1)).mean((0, 2))
    diffs.append(
        [
            diff.mean(),
            diff[220:285, 214:330].mean(),
            seam[223],
            seam[255],
            seam[218:263].mean(),
        ]
    )
print(
    "frames",
    len(diffs),
    "MSE RGB / mouth, seam gradients x224, x256 and neighborhood",
    np.mean(diffs, 0),
)
print("PSNR", 10 * np.log10(255**2 / np.mean(diffs, 0)[:2]))

print("SSIM", np.mean(scores, 0))
