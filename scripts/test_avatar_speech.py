"""CPU-only voice benchmark. Requires setup_avatar_chat.py, no LLM or video GPU."""

import json
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import _bootstrap  # noqa: F401
from apps.gateway import dialog as dialogue
from services import tts as voices
from storage import profiles
from apps.gateway import server as avatar_web


class Sink:
    state = SimpleNamespace(name="OPEN")

    def __init__(self):
        self.chunks = []
        self.events = []

    def send(self, msg):
        if isinstance(msg, bytes):
            assert msg[:4] == b"\xff" * 4
            self.chunks.append(np.frombuffer(msg[4:], "<f4"))
        else:
            self.events.append(json.loads(msg))

    def submit(self, stereo, tail):
        assert np.array_equal(stereo[0], self.chunks[0]) and np.array_equal(
            stereo[0], stereo[1]
        )
        start, samples = tail.extend(600, 800)
        assert start >= stereo.shape[-1] and start - stereo.shape[-1] < 1334
        assert np.array_equal(samples, self.chunks[1])


def main():
    for profile in profiles.profiles():
        im, center = avatar_web.warmup_portrait(profile["id"])
        assert im.size == (480, 640) and list(center) == profile["center"]
    voices.warmup()
    texts = [
        "你好，很高兴认识你！",
        "今天想聊点什么呢？",
        "一起去公园散散步吧。",
        "我来帮你想个办法。",
        "让我们一起出发吧！",
    ]
    for key in voices.LABELS:
        times = []
        for text in texts * 3:
            start = time.perf_counter()
            pcm = voices.synthesize(text, key)
            times.append((time.perf_counter() - start) * 1000)
            assert np.isfinite(pcm).all() and 0.01 < np.max(abs(pcm)) <= 1
        print(key, "median/p95/max ms", np.percentile(times, [50, 95, 100]).round(1))
        sink = Sink()
        with (
            patch.object(dialogue, "state", return_value={"state": "ready"}),
            patch.object(dialogue, "_tokens", return_value=iter(texts[:2])),
            patch.object(voices, "synthesize", wraps=voices.synthesize) as synth,
        ):
            dialogue.answer(
                sink, dict(text="你好", _persona={"voice": key}), b"", sink.submit
            )
            assert [call.args[1] for call in synth.call_args_list] == [key, key]
            assert sink.events[-1].get("turnDone") and len(sink.chunks) == 2


if __name__ == "__main__":
    main()
