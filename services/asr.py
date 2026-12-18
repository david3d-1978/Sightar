"""Local SenseVoice transcription. No language model or GPU startup."""

import sys
import threading
from pathlib import Path
import numpy as np

MODELS = Path(__file__).resolve().parents[1] / "checkpoints/chat"
_listen = threading.Lock()
_asr = None


def warmup():
    with _listen:
        _ensure_asr()


def _ensure_asr():
    # Caller holds _listen. Importing a reference must not start the LLM.
    global _asr
    if _asr is None:
        sys.path.insert(0, str(MODELS / "packages"))
        import sherpa_onnx as sherpa

        _asr = sherpa.OfflineRecognizer.from_sense_voice(
            model=str(MODELS / "model.int8.onnx"),
            tokens=str(MODELS / "tokens.txt"),
            num_threads=4,
            use_itn=True,
        )


def recognize(raw):
    if not isinstance(raw, bytes) or not 3200 <= len(raw) <= 640000 or len(raw) % 2:
        return ""
    with _listen:
        _ensure_asr()
        stream = _asr.create_stream()
        stream.accept_waveform(
            16000, np.frombuffer(raw, "<i2").astype(np.float32) / 32768
        )
        _asr.decode_stream(stream)
        return stream.result.text.strip()[:200]
