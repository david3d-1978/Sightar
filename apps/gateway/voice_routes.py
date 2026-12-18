"""Voice preview, reference import and transcription endpoints."""

import json
import sqlite3
import sys
import re
import numpy as np
from services.tts import ROOT, clone_available, available, wav_bytes, synthesize
from services import asr


def preview(ws):
    try:
        header = ws.recv(timeout=10)
        if not isinstance(header, str) or len(header) > 2048:
            raise ValueError()
        req = json.loads(header)
        text, key = req["text"], req["voice"]
        if (
            not isinstance(text, str)
            or not 1 <= len(text) <= 120
            or not isinstance(key, str)
            or not available(key)
        ):
            raise ValueError()
        if req.get("ttsEngine") == "qwen3":
            from services import qwen_tts

            try:
                pcm = qwen_tts.synthesize(text, key, lambda: ws.state.name != "OPEN")
            except (RuntimeError, ValueError, OSError, ImportError):
                ws.send("Qwen3-TTS is unavailable. Check the worker configuration.")
                return
        else:
            pcm = synthesize(text, key)
        ws.send(wav_bytes(pcm))
    except (RuntimeError, ValueError, TypeError, KeyError, OSError, ImportError):
        ws.send("无法合成，请检查音色模型和开场白。")


def import_voice(ws):
    from storage import profiles

    try:
        header = ws.recv(timeout=15)
        if not isinstance(header, str) or len(header) > 4096:
            raise ValueError("请求无效")
        req = json.loads(header)
        action = req["action"]
        if action == "delete":
            profiles.delete_reference(
                req["key"], req.get("replacement"), req.get("expected")
            )
            from services import qwen_tts

            qwen_tts.forget(req["key"])
            ws.send(json.dumps({"ok": True}))
            return
        if not clone_available():
            raise ValueError("请运行 scripts/setup_avatar_chat.py 安装参考音色模型。")
        raw = ws.recv(timeout=15)
        if (
            not isinstance(raw, bytes)
            or len(raw) % 2
            or not 96000 <= len(raw) <= 720000
        ):
            raise ValueError("请选择 2–15 秒的录音。")
        samples = np.frombuffer(raw, "<i2").astype(np.float32) / 32768
        if np.std(samples) < 0.002:
            raise ValueError("录音音量过低，请使用清晰的人声。")
        if action == "asr":
            if str(ROOT / "packages") not in sys.path:
                sys.path.insert(0, str(ROOT / "packages"))
            import soxr

            mono = soxr.resample(samples, 24000, 16000)
            transcript = asr.recognize(
                (np.clip(mono, -1, 1) * 32767).astype("<i2").tobytes()
            )
            ws.send(json.dumps(dict(transcript=transcript)))
            return
        text = req["transcript"].strip()
        if not 1 <= len(text) <= 200 or not re.search(r"[一-鿿A-Za-z0-9]", text):
            raise ValueError("请填写与录音一致的文字。")
        if action == "preview":
            line = req["text"].strip()
            if not 1 <= len(line) <= 80 or not re.search(r"[一-鿿A-Za-z0-9]", line):
                raise ValueError("请填写试听内容。")
            ws.send(wav_bytes(synthesize(line, reference=(text, raw))))
        elif action == "save":
            key = profiles.save_reference(req["name"], text, raw)
            ws.send(json.dumps(dict(key=key)))
        else:
            raise ValueError("请求无效")
    except ValueError as e:
        ws.send(json.dumps(dict(error=str(e) or "请检查音频和文字。")))
    except (
        OSError,
        RuntimeError,
        KeyError,
        TypeError,
        ImportError,
        AttributeError,
        sqlite3.Error,
    ):
        ws.send(json.dumps(dict(error="音色处理失败，请检查本地模型与录音。")))
