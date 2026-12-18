"""Contact sheets and speech-frame metrics for the three 384x640 runs."""

from _bootstrap import OUTPUTS
from pathlib import Path
import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

root = OUTPUTS
names = ["gemm_early", "local_match", "sol_stream"]
labels = ["Original KV / Local 256", "Showcase KV / Local 256", "Showcase KV / Sol-H3"]
data = [np.load(root / (n + "_face.npy")) for n in names]
font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 17)
bold = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 20)


def select(a):
    indices = []
    for part in np.array_split(np.arange(len(a)), 6):
        # 95th percentile opening on voiced frames, avoid extreme landmarks.
        part = part[(a[part, 0] > 0.025) & np.isfinite(a[part, 1])]
        op = a[part, 1]
        indices.append(part[np.argmin(abs(op - np.percentile(op, 95)))])
    return indices


indices = [select(data[0]), select(data[2]), select(data[2])]
mouth = Image.new("RGB", (980, 68 + 6 * 206), "#101a26")
face = Image.new("RGB", (1000, 70 + 3 * 315), "#101a26")
for im, title in [
    (mouth, "Speaking frames   /   72 x 40 px crops at 4x"),
    (face, "Portraits   /   matching timestamps"),
]:
    d = ImageDraw.Draw(im)
    d.text((20, 8), title, font=bold, fill="#7cf3d4")
    for j, lab in enumerate(labels):
        d.text((20 + 320 * j, 39), lab, font=bold, fill="white")
for col, (n, a) in enumerate(zip(names, data)):
    ii = indices[col]
    with av.open(str(root / (n + ".mp4"))) as m:
        for i, f in enumerate(m.decode(video=0)):
            if i in ii:
                x, y = a[i, 2:4].astype(int)
                tile = (
                    f.to_image()
                    .crop((x - 36, y - 20, x + 36, y + 20))
                    .resize((288, 160), Image.Resampling.NEAREST)
                )
                pos = (20 + 320 * col, 68 + 206 * ii.index(i))
                mouth.paste(tile, pos)
                ImageDraw.Draw(mouth).text(
                    (pos[0], pos[1] + 164),
                    f"{i / 24:.2f} s   /   frame {i}",
                    font=font,
                    fill="white",
                )
            tt = [24, 1524, 3024]
            if i in tt:
                pos = (20 + 320 * col, 70 + 315 * tt.index(i))
                face.paste(f.to_image().crop((64, 80, 364, 360)), pos)
                ImageDraw.Draw(face).text(
                    (pos[0], pos[1] + 282), f"{i / 24:.1f} s", font=font, fill="white"
                )
    print(n, ii)
mouth.save(root / "sol_mouth.png")
face.save(root / "sol_identity.png")
a, b = data[1:]
ok = (a[:, 0] > 0.025) & (a[:, 1] > 0.1) & (b[:, 1] > 0.1)
print(
    "paired",
    sum(ok),
    "median gradient",
    np.median(a[ok, 4]),
    np.median(b[ok, 4]),
    "correlation",
    np.corrcoef(a[ok, 1], b[ok, 1])[0, 1],
)
