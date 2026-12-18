"""Single resident Qwen worker, using local pipes and an isolated Python runtime."""

import atexit
import base64
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
import numpy as np

from services import tts

BASE = Path(__file__).resolve().parents[1]
ROOT = Path(os.getenv("SIGHTAR_QWEN_ROOT", BASE / "runtime/qwen")).resolve()
PYTHON = str(Path(os.getenv(
    "SIGHTAR_QWEN_PYTHON", BASE / ".venv-qwen/Scripts/python.exe"
)).resolve())
_lock = threading.Lock()
_process = None
_ready = {}
_pending = set()
_errors = {}
_guard = threading.Lock()


def available():
    return (
        Path(PYTHON).is_file()
        and (ROOT / "model-base/qwen3_tts_talker.q5_k.gguf").is_file()
        and (ROOT / "qwen3_tts_gguf/inference/engine.py").is_file()
        and (ROOT / "qwen3_tts_gguf/inference/bin/llama.dll").is_file()
        and (ROOT / "model-base/qwen3_tts_decoder.fp16.onnx").is_file()
        and (ROOT / "model-base/embeddings/text_embedding_projected.npy").is_file()
    )


def close():
    global _process
    p, _process = _process, None
    _ready.clear()
    if p is not None:
        try:
            p.stdin.close()
            p.wait(5)
        except (OSError, subprocess.TimeoutExpired):
            p.kill()
            p.wait()


atexit.register(close)


def _start():
    global _process, _events
    if _process is not None and _process.poll() is None:
        return
    close()
    if not available():
        raise ValueError("Qwen3-TTS is not configured.")
    _events = queue.Queue()
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    env["PATH"] = os.pathsep.join(
        [
            str(Path(PYTHON).parent),
            str(Path(PYTHON).parent / "Library/bin"),
            env.get("PATH", ""),
        ]
    )
    _process = subprocess.Popen(
        [
            PYTHON,
            "-B",
            "-u",
            "-X",
            "utf8",
            str(Path(__file__).with_name("qwen_worker.py")),
        ],
        cwd=ROOT,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )

    def read(pipe, q):
        try:
            for line in pipe:
                if line.startswith(b"@tts "):
                    q.put(line[5:].strip())
        finally:
            q.put(b"exit")

    threading.Thread(target=read, args=(_process.stdout, _events), daemon=True).start()


def _reference(key):
    if key.startswith("custom_"):
        from storage import profiles

        ref = profiles.reference(key)
        if not ref:
            raise ValueError("Unknown voice")
        text, raw = ref
        import re

        digits = "零一二三四五六七八九"
        text = re.sub(
            r"[0-9]+\.[0-9]+",
            lambda m: "".join("点" if c == "." else digits[int(c)] for c in m[0]),
            text,
        )
        return text, raw
    line = "你好，很高兴认识你。今天我们一起聊点什么呢？"
    x = tts.synthesize(line, key)
    import soxr

    return line, (soxr.resample(x, 32000, 24000).clip(-1, 1) * 32767).astype(
        "<i2"
    ).tobytes()


def _request(voice, text, stopped, pace):
    with _lock:
        if stopped():
            raise InterruptedError()
        _start()
        msg = dict(
            key=voice,
            text=text,
            pace=pace,
            lead=float(os.getenv("SIGHTAR_QWEN_LEAD", "2.4")),
        )
        if voice not in _ready:
            transcript, raw = _reference(voice)
            msg.update(pcm=base64.b64encode(raw).decode(), reference=transcript)
        finished = False
        try:
            _process.stdin.write(json.dumps(msg).encode() + b"\n")
            _process.stdin.flush()
            deadline = time.monotonic() + 65
            cancelled = False
            while time.monotonic() < deadline:
                if stopped() and not cancelled:
                    _process.stdin.write(b"cancel\n")
                    _process.stdin.flush()
                    cancelled = True
                    deadline = min(deadline, time.monotonic() + 4)
                try:
                    event = _events.get(timeout=0.05)
                except queue.Empty:
                    continue
                if event == b"done":
                    finished = True
                    if voice not in _ready:
                        if len(_ready) >= 6:
                            _ready.pop(next(iter(_ready)))
                        _ready[voice] = True
                    if cancelled:
                        raise InterruptedError()
                    return
                if not event.startswith(b"pcm "):
                    raise ValueError("Qwen3-TTS synthesis failed.")
                if not cancelled:
                    try:
                        yield np.frombuffer(base64.b64decode(event[4:]), "<f4")
                    except GeneratorExit:
                        # A bounded producer queue can be full at interruption.
                        # Drain the worker through its end marker before reuse.
                        _process.stdin.write(b"cancel\n")
                        _process.stdin.flush()
                        until = time.monotonic() + 4
                        while time.monotonic() < until:
                            try:
                                if _events.get(timeout=0.1) == b"done":
                                    finished = True
                                    break
                            except queue.Empty:
                                pass
                        return
            raise TimeoutError("Qwen3-TTS timeout")
        finally:
            if not finished:
                close()


def forget(voice):
    # Send in FIFO order after any in-flight synthesis. No reply is expected.
    with _lock:
        _errors.pop(voice, None)
        if _ready.pop(voice, None) and _process and _process.poll() is None:
            try:
                _process.stdin.write(json.dumps({"forget": voice}).encode() + b"\n")
                _process.stdin.flush()
            except OSError:
                close()


def state(voice):
    with _guard:
        if _process and _process.poll() is None and voice in _ready:
            return "ready"
        if not available() or _errors.get(voice, 0) > time.monotonic():
            return "error"
        if voice not in _pending:
            _pending.add(voice)

            def warm():
                try:
                    list(_request(voice, "", lambda: False, False))
                except Exception:
                    import traceback

                    traceback.print_exc()
                    _errors[voice] = time.monotonic() + 20
                finally:
                    with _guard:
                        _pending.discard(voice)

            threading.Thread(target=warm, daemon=True).start()
        return "loading"


def chunks(text, voice, stopped=lambda: False, pace=True):
    if str(tts.ROOT / "packages") not in sys.path:
        sys.path.insert(0, str(tts.ROOT / "packages"))
    import soxr

    resampler = soxr.ResampleStream(24000, 32000, 1, dtype="float32", quality="HQ")
    total = 0
    for x in _request(voice, tts.speech_text(text), stopped, pace):
        total += len(x)
        if total > 60 * 24000 or not np.isfinite(x).all():
            raise ValueError("Invalid Qwen PCM")
        y = resampler.resample_chunk(x)
        if len(y):
            yield y.clip(-1, 1) * 0.5
    if not total:
        raise ValueError("Empty Qwen reply")
    y = resampler.resample_chunk(np.empty(0, "f"), last=True)
    if len(y):
        yield y.clip(-1, 1) * 0.5


def synthesize(text, voice, stopped=lambda: False):
    return np.concatenate(list(chunks(text, voice, stopped, False)))
