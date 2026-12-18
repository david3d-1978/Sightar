"""Exercise a saved voice in isolation with synthetic PCM, no GPU or LLM."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import time
import numpy as np

import _bootstrap  # noqa: F401
from apps.gateway import dialog as dialogue
from storage import profiles
from services import tts as voices
from test_avatar_speech import Sink


class ImportSocket:
    def __init__(self, pcm, **req):
        self.frames = iter([json.dumps(req), pcm])

    def recv(self, timeout):
        return next(self.frames)

    def send(self, msg):
        self.result = json.loads(msg)


def request(pcm, **req):
    ws = ImportSocket(pcm, **req)
    from apps.gateway.voice_routes import import_voice

    import_voice(ws)
    return ws.result


def main():
    # Padding is removed without collapsing the pause or modifying PCM.
    x = np.repeat(np.array([0, 12000, 0, -12000, 0], dtype="<i2"), 24000)
    cleaned = voices.reference_samples(x.tobytes())
    assert len(cleaned) == 3 * 24000 + 1440 + 2400
    assert np.array_equal(cleaned[1440:-2400], x[24000:-24000] / 32768)
    assert len(voices.reference_samples(bytes(96000))) == 48000
    x = voices.synthesize("好啊，在吃喝玩乐方面，我可是行家！", "xiao_ya")
    import soxr

    raw = np.tile(np.array([-9000, 9000], dtype="<i2"), 72000)
    raw[72000:76800] = 0
    prompt = "今天我们一起去公园，天气不错。"
    with patch(
        "services.asr.recognize", return_value="今天我们一起去公园。"
    ) as recognize:
        for _ in range(2):
            prefix, clip = voices.clone_input(prompt, raw.tobytes())
            assert prefix == "今天我们一起去公园。" and len(clip) == 74400
            assert np.isclose(np.sqrt(np.mean(clip**2)), 0.1)
        assert recognize.call_count == 1
        other = prompt.replace("公园", "学校")
        full, clip = voices.clone_input(other, raw.tobytes())
        assert full == other and len(clip) == len(raw)

    pcm = (soxr.resample(x, 32000, 24000).clip(-1, 1) * 32767).astype("<i2").tobytes()
    assert "error" in request(bytes(144000), action="asr")
    transcript = request(pcm, action="asr")["transcript"]
    print("ASR", transcript)
    assert len(transcript) > 3
    with (
        TemporaryDirectory() as tmp,
        patch.object(profiles, "DB", Path(tmp) / "test.db"),
    ):
        profiles.initialize()
        corrected = transcript.rstrip("。") + "！"
        key = request(pcm, action="save", transcript=corrected, name="测试音色")["key"]
        assert profiles.reference(key) == (corrected, pcm)
        row = profiles.profiles()[0]
        args = [
            profiles.image(row["id"], row["rev"], kind)[1]
            for kind in ["source", "photo"]
        ]
        profiles.change(dict(row, action="save", voice=key), *args)
        profiles.initialize()
        persona = profiles.profile(row["id"], 2)
        assert persona["voice"] == key and voices.available(key)
        assert "error" in request(None, action="delete", key=key)
        sink = Sink()
        sentences = ["今天天气真不错，", "我们一起去公园走走吧。"]
        with (
            patch.object(dialogue, "state", return_value={"state": "ready"}),
            patch.object(dialogue, "_tokens", return_value=iter(sentences)),
            patch.object(voices, "synthesize", wraps=voices.synthesize) as synth,
        ):
            dialogue.answer(sink, dict(text="你好", _persona=persona), b"", sink.submit)
            assert [call.args[1] for call in synth.call_args_list] == [key, key]
            assert sink.events[-1].get("turnDone") and len(sink.chunks) == 2
        for chunk in sink.chunks:
            result = dialogue.recognize(
                (soxr.resample(chunk, 32000, 16000).clip(-1, 1) * 32767)
                .astype("<i2")
                .tobytes()
            )
            print("Generated", result)
            assert len(result) > 1
        times = []
        for i in range(5):
            start = time.perf_counter()
            voices.synthesize("你好，很高兴认识你。", key)
            times.append((time.perf_counter() - start) * 1000)
        print("CPU median TTS ms", round(np.median(times)))
        profiles.change(dict(row, action="save", rev=2), *args)
        assert request(None, action="delete", key=key)["ok"]
        assert profiles.reference(key) is None
        assert dialogue.llm._state == "idle"
        print("OK")


if __name__ == "__main__":
    main()
