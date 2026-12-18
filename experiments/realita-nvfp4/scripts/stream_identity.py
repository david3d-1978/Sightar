"""Within-video face feature consistency, sampled every 0.5 seconds."""

from stream_faces import cv2, mp, av, np, names, DEP, ROOT, track, feature

opts = mp.tasks.vision.FaceLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=str(DEP / "face.task")),
    num_faces=1,
)
net = cv2.FaceRecognizerSF.create(str(DEP / "sface.onnx"), "")
with mp.tasks.vision.FaceLandmarker.create_from_options(opts) as det:
    for name in names:
        emb = []
        with av.open(str(ROOT / (name + ".mp4"))) as m:
            for i, f in enumerate(m.decode(video=0)):
                if i % 12:
                    continue
                im = f.to_ndarray(format="rgb24")
                p = track(det, im)
                if p is None:
                    continue
                emb.append(feature(net, im, p))
        emb = np.stack(emb)
        base = emb[:10].mean(0)
        sim = emb @ base / np.linalg.norm(base)
        print(
            name,
            len(sim),
            "median after 5s",
            np.median(sim[10:]),
            "p5",
            np.percentile(sim[10:], 5),
            "by quarter",
            [round(float(np.median(x)), 3) for x in np.array_split(sim, 4)],
            flush=True,
        )
