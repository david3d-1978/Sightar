"""CPU-only studio upload regression. Requires Chrome and playwright-core on NODE_PATH."""

import math
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import wave

import numpy as np
import av

import _bootstrap  # noqa: F401
from apps.gateway import server as web
from services.video import Result


def main():
    rate = web.SAMPLE_RATE
    second = np.arange(rate, dtype="<i2")
    stereo = np.column_stack((second, -second))
    length = 420 * rate + 753

    class TestBackend:
        name = "test-cpu"
        batch_frames = 13
        idle_signature = ("test-v1",)

        def __init__(self, cache_root):
            assert cache_root.parent == web.profiles.DB.parent

        def is_prepared(self, image):
            return True

        def prepare(self, items):
            assert items

        def warmup(self, image, center, pcm, status, prepare_idle):
            prepare_idle()

        def generate(self, image, pcm, center, emit, *, continuation=None, idle=False):
            assert continuation is None
            if idle:
                emit((np.full((640, 480, 3), n * 3, np.uint8) for n in range(72)), 72)
                return Result(72, 0)
            assert pcm.shape == (2, length)
            # Chrome normalizes PCM16 positives by 32767 and negatives by 32768.
            scale = np.array([[32767], [32768]], dtype=np.float32)
            for start in range(0, length, rate):
                actual = np.rint(pcm[:, start : start + rate] * scale)
                np.testing.assert_array_equal(actual, stereo.T[:, : length - start])
            print("Verified both channels:", length, "samples each", flush=True)
            count = math.ceil(length * 24 / rate)
            for start in range(0, count, self.batch_frames):
                size = min(self.batch_frames, count - start)
                batch = [
                    np.full((64, 48, 3), n % 256, np.uint8)
                    for n in range(start, start + size)
                ]
                emit(batch, size)
            return Result(count, 0)

    sys.modules[__name__].TestBackend = TestBackend
    with tempfile.TemporaryDirectory() as tmp:
        web.works.ROOT = Path(tmp) / "works"
        web.profiles.DB = Path(tmp) / "test.sqlite3"
        wav = Path(tmp) / "long.wav"
        with wave.open(str(wav), "wb") as out:
            out.setparams((2, 2, rate, length, "NONE", "NONE"))
            for start in range(0, length, rate):
                out.writeframesraw(stereo[: length - start].tobytes())
        sys.argv = [
            __file__,
            "--port",
            "8786",
            "--video-backend",
            __name__ + ":TestBackend",
        ]
        ready = threading.Event()
        serve = web.serve
        servers = []

        def capture(*args, **kwargs):
            server = serve(*args, **kwargs)
            servers.append(server)
            ready.set()
            return server

        web.serve = capture
        thread = threading.Thread(target=web.main, daemon=True)
        thread.start()
        assert ready.wait(10)
        try:
            subprocess.run(
                ["node", str(Path(__file__).with_name("test_sightar_i18n.cjs"))],
                check=True,
                timeout=60,
            )
            subprocess.run(
                ["node", str(Path(__file__).with_suffix(".cjs")), str(wav)],
                check=True,
                timeout=85,
            )
            with av.open(str(wav.with_suffix(".mp4"))) as media:
                video, audio = media.streams.video[0], media.streams.audio[0]
                assert video.frames == 10081 and audio.rate == rate
                assert abs(audio.duration * audio.time_base - length / rate) < 0.002
            assert not web.works.listing()
            assert "torch" not in sys.modules
            print("Alternate video plugin PASS")

        finally:
            servers[0].shutdown()
            thread.join(5)


if __name__ == "__main__":
    main()
