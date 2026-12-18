"""GPU regression for studio and chat portrait preparation. No server or profile edits."""

import hashlib
import json
import time
from types import SimpleNamespace

import soundfile as sf
import _bootstrap  # noqa: F401
from apps.gateway import server as web


class Sink:
    state = SimpleNamespace(name="OPEN")

    def __init__(self):
        self.digest = hashlib.sha256()
        self.first = None

    def send(self, data):
        if isinstance(data, bytes):
            self.digest.update(data)
        elif "first" in json.loads(data):
            self.first = time.perf_counter() - self.start


def main():
    items = list(web.portraits())
    assert len(items) >= 2
    web.prepare(items)
    engine = web.video.engine
    print("prepared", len(items), engine.stats)
    before = engine.stats.copy()
    for item in items:
        assert len(web.build_idle(*item)) == 72
    audio, rate = sf.read(web.EX / "audio.wav", dtype="float32", always_2d=True)
    assert rate == web.SAMPLE_RATE
    pcm = audio[: rate * 2].T.copy()
    import numpy as np

    if len(pcm) == 1:
        pcm = np.repeat(pcm, 2, axis=0)
    results = []
    model = None
    for i in (0, 0, 1, 0):
        image, center = items[i]
        sink = Sink()
        sink.start = time.perf_counter()
        web.render(image, pcm, center, sink)
        if model is None:
            model = engine.transformer
        assert engine.transformer is model and model is not None
        results.append(sink.digest.hexdigest())
        print(
            "switch", i, "first", sink.first, "digest", results[-1][:12], engine.stats
        )
    assert results[1] == results[3] and results[1] != results[2]
    for kind in ("prompt_cache_misses", "refimg_cache_misses"):
        assert before[kind] == engine.stats[kind]
    print("PASS")


if __name__ == "__main__":
    main()
