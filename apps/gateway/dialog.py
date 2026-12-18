"""Cancellable conversation orchestration for the local gateway."""

import json
import queue
import re
import threading
import time
import numpy as np
from websockets.exceptions import ConnectionClosed
from services import asr, llm, qwen_tts, tts as voices
from services.performance import chat_cues
from services.asr import recognize
from services.llm import tokens as _tokens


def _warm_speech():
    asr.warmup()
    voices.warmup()
    asr.recognize(bytes(32000))


def state():
    return llm.state(_warm_speech)


def _match_level(first, tail):
    """Gently match voiced levels without boosting pauses or clipping."""

    def voiced(x):
        blocks = x[: len(x) // 640 * 640].reshape(-1, 640)
        rms = np.sqrt(np.mean(blocks**2, axis=1))
        active = rms[rms > 0.008]
        return float(np.median(active)) if len(active) else 0

    a, b = voiced(first), voiced(tail)
    if a and b:
        gain = min(
            float(np.clip((a / b) ** 0.6, 0.8, 1.25)), 1 / float(np.max(np.abs(tail)))
        )
        tail *= gain
    return tail


class SpeechTail:
    """One continuous audio and video sequence, including the optional second phrase."""

    def __init__(self, ws, first, receive):
        self.ws = ws
        self.samples = len(first)
        self.frames = (self.samples * 24 + 31999) // 32000
        self.receive = receive
        self.complete = False
        self.directions = {}

    def extend(self, end, hop):
        wait = (end + 16) * hop >= self.samples
        item = self.receive(wait)
        if item is ...:
            return None
        self.complete = True
        start = round(self.frames * 32000 / 24)
        if item is not None:
            if isinstance(item, tuple):
                item, _, text = item
                if self.directions:
                    self.directions = chat_cues(
                        text, len(item), start_frame=self.frames, prior=self.directions
                    )
            if start + len(item) > 60 * 32000:
                raise ValueError("Speech exceeds one minute")
            self.frames += (len(item) * 24 + 31999) // 32000
            self.ws.send(b"\xff" * 4 + item.tobytes())
        return start, item


def live_length(text):
    # Subsequent Qwen packets have no forced alignment. Estimate the
    # internal beats only, then anchor each new clause to its real PCM.
    return max(96000, len(text) * 6400)


class StreamingTail(SpeechTail):
    """Continuous 32 kHz PCM. Only the final packet can be a partial video window."""

    def extend(self, end, hop):
        if self.complete or end <= self.frames:
            return None
        start = self.samples
        arrays = []
        while not self.complete:
            part = self.receive(not arrays)
            if part is ...:
                break
            if part is None:
                self.complete = True
                break
            pcm, final, text = part
            if text:
                self.directions = chat_cues(
                    text,
                    live_length(text),
                    start_frame=self.frames,
                    prior={
                        i: tag
                        for i, tag in self.directions.items()
                        if i * 12 < self.frames
                    },
                )
            self.samples += len(pcm)
            if self.samples > 60 * 32000:
                raise ValueError("Speech exceeds one minute")
            self.frames = (self.samples * 24 + 31999) // 32000
            arrays.append(pcm)
            self.complete = final
        if not arrays:
            return start, None
        pcm = np.concatenate(arrays)
        self.ws.send(b"\xff" * 4 + pcm.tobytes())
        return start, pcm


def answer(ws, request, raw, submit):
    """One cancellable turn. The CPU producer runs ahead of the GPU by at most two phrases."""

    def send(**fields):
        ws.send(json.dumps(fields, ensure_ascii=False))

    if state()["state"] != "ready":
        send(error="对话模型尚未就绪，请稍后再试。")
        return
    question = str(request.get("text", "")).strip()[:200]
    history = request.get("history", [])
    if (
        not isinstance(history, list)
        or len(history) > 6
        or any(
            not isinstance(turn, list)
            or len(turn) != 2
            or not all(isinstance(s, str) for s in turn)
            for turn in history
        )
    ):
        raise ValueError("Invalid history")
    if not question:
        if not isinstance(raw, bytes) or not 3200 <= len(raw) <= 16000 * 2 * 20:
            send(error="请说一段不超过 20 秒的话。")
            return
        question = recognize(raw)
        if not question:
            send(error="没有听清，请再说一次。")
            return
    send(transcript=question)
    parts = queue.Queue(2)
    cancel = threading.Event()

    def enqueue(item):
        while not cancel.is_set():
            try:
                parts.put(item, timeout=0.1)
                return
            except queue.Full:
                pass
        raise InterruptedError()

    voice = (request.get("_persona") or {}).get("voice", voices.DEFAULT)
    if not voices.available(voice):
        send(error="缺少该音色，请先运行 scripts/setup_avatar_chat.py")
        return

    qwen = (request.get("_persona") or {}).get("ttsEngine") == "qwen3"
    streaming = qwen and request.get("_direct")

    def stopped():
        return cancel.is_set() or ws.state.name != "OPEN"

    def produce():
        try:
            pending = np.empty(0, np.float32)
            clock = None
            produced = 0

            def synthesize(line, final):
                nonlocal pending, clock, produced
                if not qwen:
                    return voices.synthesize(line, voice)
                if not streaming:
                    return qwen_tts.synthesize(line, voice, stopped)
                if clock is None:
                    clock = time.monotonic()
                else:
                    # Protect the early Vidu windows while there is sufficient
                    # speech in the first clause to start the next one later.
                    until = clock + min(2.2, produced / 32000 - 0.45)
                    while time.monotonic() < until:
                        if stopped():
                            raise InterruptedError()
                        cancel.wait(min(0.025, max(0, until - time.monotonic())))
                for chunk in qwen_tts.chunks(line, voice, stopped):
                    produced += len(chunk)
                    pending = np.concatenate((pending, chunk))
                    # Keep residual samples across TTS packets and phrases.
                    while len(pending) >= 16000:
                        enqueue((pending[:16000], False, line))
                        pending = pending[16000:]
                        line = ""
                if final and len(pending):
                    enqueue((pending, True, line))
                    pending = np.empty(0, np.float32)
                return True

            buf = ""
            first_audio = None
            length = 0
            for token in _tokens(history, question, request.get("_persona")):
                if cancel.is_set() or ws.state.name != "OPEN":
                    return
                token = re.sub(r"[*#`~]", "", token)
                send(delta=token, continuing=first_audio is not None)
                buf += token
                length += len(token)
                # Start the first phrase early. Bundle the rest into one H3
                # request to avoid repeatedly restarting the video window.
                if first_audio is None and (
                    (
                        len(buf) >= 7
                        and (re.search(r"[。！？；!?\n]$", buf) or buf[-1] in "，,：")
                    )
                    or len(buf) >= 30
                ):
                    line = voices.speech_text(buf)
                    if line:
                        first_audio = synthesize(line, False)
                        if not streaming:
                            enqueue((first_audio, False, line))
                    buf = ""
                if length >= 80:
                    break
            line = voices.speech_text(buf)
            if line:
                tail = synthesize(line, True)
                if not streaming:
                    if first_audio is not None:
                        _match_level(first_audio, tail)
                    enqueue((tail, True, line))
            elif streaming and len(pending):
                enqueue((pending, True, ""))
            elif first_audio is None and not length:
                raise ValueError("Empty reply")
            enqueue(None)
        except (InterruptedError, ConnectionClosed):
            return
        except Exception:
            if not cancel.is_set():
                enqueue(False)

    def receive(wait):
        while ws.state.name == "OPEN":
            try:
                item = parts.get(timeout=0.1 if wait else 0)
            except queue.Empty:
                if not wait:
                    return ...
                continue
            if item is False:
                raise ValueError("Speech generation failed")
            return item
        raise InterruptedError()

    threading.Thread(target=produce, daemon=True).start()
    try:
        part = receive(True)
        if part is None:
            send(turnDone=True, silent=True)
            return
        first, final, first_text = part
        ws.send(b"\xff" * 4 + first.tobytes())
        if request.get("_direct"):
            follow = (StreamingTail if streaming else SpeechTail)(ws, first, receive)
            follow.complete = final
            follow.directions = chat_cues(
                first_text, live_length(first_text) if streaming else len(first)
            )
        else:
            follow = None if final else SpeechTail(ws, first, receive)
        submit(np.stack((first, first)), follow)
        send(turnDone=True)
    except ValueError:
        send(error="无法生成回复，请检查语言模型和语音服务。")
    finally:
        cancel.set()
