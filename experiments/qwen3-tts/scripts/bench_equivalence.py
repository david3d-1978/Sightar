"""Compare local Qwen workers through the real streaming pipe, without playing audio."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from statistics import median
import sys
import time

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from services import qwen_tts as engine
from storage import profiles

LINES = (
    "你好，欢迎来到心可达。今天天气不错，我们一起出去走走吧。",
    "别着急，我在听。你愿意跟我说说发生了什么吗？",
    "好消息！我们终于成功了，真是太好了！",
)


def measure(root, voice):
    engine.ROOT = root.resolve()
    rows = []
    try:
        for i in range(7):
            start = time.perf_counter()
            packets = []
            for block in engine._request(voice, LINES[i % 3], lambda: False, False):
                if not packets:
                    first = time.perf_counter() - start
                packets.append(block)
            elapsed = time.perf_counter() - start
            pcm = np.concatenate(packets)
            if not len(pcm) or not np.isfinite(pcm).all() or not np.any(pcm):
                raise ValueError("Invalid audio")
            f = io.BytesIO()
            sf.write(f, pcm, 24000, format="WAV", subtype="PCM_16")
            rows.append(
                dict(
                    first_ms=round(first * 1000, 1),
                    rtf=elapsed * 24000 / len(pcm),
                    samples=len(pcm),
                    sha256=hashlib.sha256(f.getvalue()).hexdigest(),
                )
            )
    finally:
        engine.close()
    return dict(
        cold_ms=rows[0]["first_ms"],
        first_ms=median(r["first_ms"] for r in rows[1:]),
        rtf=median(r["rtf"] for r in rows[1:]),
        trials=rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, default=engine.ROOT)
    parser.add_argument("--db", type=Path, default=profiles.DB)
    parser.add_argument("--voice", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    profiles.DB = args.db.resolve(strict=True)
    if not args.voice.startswith("custom_") or not profiles.reference(args.voice):
        parser.error("Choose an existing custom voice ID")
    report = {}
    for label, root in (("baseline", args.baseline), ("candidate", args.candidate)):
        result = report[label] = measure(root, args.voice)
        print(label, result["first_ms"], result["rtf"], flush=True)
    report["matches"] = sum(
        a["sha256"] == b["sha256"]
        for a, b in zip(
            report["baseline"]["trials"], report["candidate"]["trials"], strict=True
        )
    )
    with args.out.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2)
    print("Identical WAVs", report["matches"], "/ 7")
    if report["matches"] != 7:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
