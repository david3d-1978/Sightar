"""Browser voice regression using local models, an isolated profile and synthesized mic input."""

import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading

from PIL import Image, ImageOps
import numpy as np

from apps.gateway import server as web
from services import tts


def main():
    os.environ.pop("AVATAR_LLM_URL", None)
    from services import llm
    from services.video.worker import VideoWorker

    os.environ.setdefault("SIGHTAR_TEST_WIDTH", "512")
    out = Path(os.environ["SIGHTAR_RUN_DIR"]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    # Reuse input waveforms across A/B runs. Synthesizers may vary pause length.
    source = os.getenv("SIGHTAR_VOICE_INPUT")
    if source:
        for i in range(8):
            (out / f"q{i}.pcm").write_bytes((Path(source) / f"q{i}.pcm").read_bytes())
    else:
        prompts = [
            "你好，我叫小明。",
            "请讲一个小兔子去森林里找朋友的故事。",
            "停一下，二加三等于几？",
            "你还记得我叫什么名字吗？",
            "请介绍一下杭州的西湖。",
            "打住，今天我们聊点别的。",
            "谢谢你，再见。",
        ]
        for i, q in enumerate(prompts):
            samples = tts.synthesize(q, "chaowen")
            active = np.flatnonzero(abs(samples) > 0.01)
            samples[: active[-1] + 321].astype("<f4").tofile(out / f"q{i}.pcm")
        from apps.render import load_audio

        recorded = load_audio(web.EX / "audio.wav").mean(axis=0)
        recorded[: np.flatnonzero(abs(recorded) > 0.01)[-1] + 321].astype("<f4").tofile(
            out / "q7.pcm"
        )
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        cache = web.profiles.DB.parent / "avatar_cache"
        selected = os.getenv("SIGHTAR_QWEN_TEST")
        ref = web.profiles.reference(selected) if selected else None
        web.profiles.DB = root / "db.sqlite3"
        web.profiles.PRESETS = root
        web.works.ROOT = root / "works"
        web.profiles.initialize()
        extra = {}
        if selected:
            assert ref
            key = web.profiles.save_reference("Test", *ref)
            extra = dict(voice=key, ttsEngine="qwen3")
        raw = (web.EX / "reference.jpg").read_bytes()
        width = os.getenv("SIGHTAR_TEST_WIDTH", "512")
        source = Image.open(io.BytesIO(raw))
        scale = max(480 / source.width, 640 / source.height)
        buf = io.BytesIO()
        ImageOps.fit(Image.open(io.BytesIO(raw)).convert("RGB"), (480, 640)).save(
            buf, "PNG"
        )
        web.profiles.change(
            dict(
                **extra,
                action="save",
                name="小映",
                role="语音助手",
                personality="亲切自然",
                center=[273, 252],
                view=dict(
                    x=(480 - source.width * scale) / 2,
                    y=(640 - source.height * scale) / 2,
                    scale=scale,
                ),
            ),
            raw,
            buf.getvalue(),
        )
        web.create_backend = lambda name: VideoWorker(
            name, cache, web.vidu_size if name == web.VIDU else web.SIZE
        )
        port = os.getenv("SIGHTAR_TEST_PORT", "18783")
        sys.argv = [
            __file__,
            "--port",
            port,
            "--video-backend",
            "vidu-s3-nvfp4",
            "--vidu-width",
            width,
        ]
        servers = []
        serve = web.serve
        ready = threading.Event()

        def capture(*args, **kw):
            srv = serve(*args, **kw)
            servers.append(srv)
            ready.set()
            return srv

        web.serve = capture
        t = threading.Thread(target=web.main, daemon=True)
        t.start()
        assert ready.wait(10)
        try:

            def session(folder):
                subprocess.run(
                    [
                        "node",
                        str(Path(__file__).with_suffix(".cjs")),
                        str(folder),
                        port,
                    ],
                    check=True,
                    timeout=540,
                )

            session(out)
            # A second browser session can exercise other pauses with the same GPU worker.
            if alternate := os.getenv("SIGHTAR_VOICE_REPEAT"):
                second = out / "repeat"
                second.mkdir(exist_ok=True)
                for i in range(8):
                    (second / f"q{i}.pcm").write_bytes(
                        (Path(alternate) / f"q{i}.pcm").read_bytes()
                    )
                session(second)
        finally:
            servers[0].shutdown()
            t.join(5)
            web.gpu.submit(web.video.close).result()
            web.gpu.shutdown()
            llm.shutdown()


if __name__ == "__main__":
    main()
