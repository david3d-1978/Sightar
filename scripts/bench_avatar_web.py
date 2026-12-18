"""Benchmark a running local avatar server with fixed input and per-frame hashes."""

import argparse
import hashlib
import json
import time
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import soundfile as sf
from websockets.sync.client import connect


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", help="Output prefix in outputs/")
    parser.add_argument("seconds", type=int, nargs="+")
    parser.add_argument("--compare", help="Baseline prefix for exact JPEG comparison")
    args = parser.parse_args()
    base = "http://127.0.0.1:8765"
    root = Path(__file__).resolve().parents[1]
    photo = urlopen(base + "/portrait.png").read()
    audio, sr = sf.read(
        root / "upstream/examples/01_refa2va/audio.wav", dtype="float32", always_2d=True
    )
    assert sr == 32000 and audio.shape[1] in (1, 2)
    if audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)
    for index, duration in enumerate(args.seconds):
        deadline = time.monotonic() + 120
        while not json.load(urlopen(base + "/status", timeout=5))["ready"]:
            if time.monotonic() > deadline:
                raise TimeoutError("Avatar server isn't ready")
            time.sleep(0.5)
        assert duration >= 1
        samples = np.resize(audio, (sr * duration, 2)).T.copy()
        times, hashes = [], []
        with connect("ws://127.0.0.1:8765/stream", origin=base, compression=None) as ws:
            start = time.perf_counter()
            ws.send(json.dumps(dict(x=273, y=252, samples=samples.shape[1])))
            ws.send(photo)
            for channel in samples:
                for offset in range(0, channel.size, 262144):
                    ws.send(channel[offset : offset + 262144].tobytes())
            for msg in ws:
                if isinstance(msg, bytes):
                    assert int.from_bytes(msg[:4], "little") == len(hashes)
                    times.append(time.perf_counter() - start)
                    hashes.append(hashlib.sha256(msg[4:]).hexdigest())
                else:
                    meta = json.loads(msg)
                    if "error" in meta:
                        raise RuntimeError(meta)
                    if meta.get("done"):
                        break
            assert meta.get("done") and len(times) == duration * 24
            print(index, duration, meta, "first", round(times[0], 3), flush=True)
            path = root / "outputs" / f"{args.tag}_{index}.json"
            path.parent.mkdir(exist_ok=True)
            path.write_text(json.dumps(dict(meta=meta, times=times, hashes=hashes)))
            if args.compare:
                ref = json.loads(
                    (path.parent / f"{args.compare}_{index}.json").read_text()
                )
                if hashes != ref["hashes"]:
                    raise AssertionError(f"JPEG mismatch at request {index}")
                print("Identical JPEGs:", len(hashes), flush=True)


if __name__ == "__main__":
    main()
