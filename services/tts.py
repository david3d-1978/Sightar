"""Local voice catalogue shared by preview and realtime dialogue."""

import io
import hashlib
from pathlib import Path
import re
import sys
import threading
import wave
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "checkpoints/chat"
DEFAULT = "huayan"
LABELS = {
    "huayan": "华言 · 温和女声",
    "melo": "清音 · 明亮女声",
    "xiao_ya": "小雅 · 轻快女声",
    "chaowen": "超文 · 男声",
}
_engines = {}
_lock = threading.Lock()


def directory(key):
    return ROOT / (
        "vits-melo-tts-zh_en" if key == "melo" else f"vits-piper-zh_CN-{key}-medium"
    )


CLONE = ROOT / "sherpa-onnx-zipvoice-distill-int8-zh-en-emilia"


def clone_available():
    return (
        all(
            (CLONE / name).exists()
            for name in (
                "encoder.int8.onnx",
                "decoder.int8.onnx",
                "tokens.txt",
                "lexicon.txt",
                "espeak-ng-data",
            )
        )
        and (ROOT / "vocos_24khz.onnx").exists()
    )


def available(key):
    if isinstance(key, str) and key.startswith("custom_"):
        from storage import profiles

        return clone_available() and profiles.reference(key) is not None
    return (
        key in LABELS
        and (
            directory(key)
            / ("model.onnx" if key == "melo" else f"zh_CN-{key}-medium.onnx")
        ).is_file()
    )


def engine(key):
    if key in _engines:
        return _engines[key]
    if not available(key):
        raise ValueError("缺少音色，请运行 scripts/setup_avatar_chat.py")
    packages = str(ROOT / "packages")
    if packages not in sys.path:
        sys.path.insert(0, packages)
    import sherpa_onnx as sherpa

    v = directory(key)
    model = "model.onnx" if key == "melo" else f"zh_CN-{key}-medium.onnx"
    use_espeak = key == "huayan"
    config = sherpa.OfflineTtsVitsModelConfig(
        model=str(v / model),
        tokens=str(v / "tokens.txt"),
        data_dir=str(v / "espeak-ng-data") if use_espeak else "",
        lexicon="" if use_espeak else str(v / "lexicon.txt"),
    )
    rules = (
        ""
        if use_espeak
        else ",".join(str(v / f) for f in ("date.fst", "phone.fst", "number.fst"))
    )
    tts = sherpa.OfflineTts(
        sherpa.OfflineTtsConfig(
            model=sherpa.OfflineTtsModelConfig(
                vits=config, num_threads=6 if key == "melo" else 3
            ),
            rule_fsts=rules,
        )
    )
    _engines[key] = tts
    return tts


def warmup():
    for key in LABELS:
        if available(key):
            synthesize("你好，很高兴认识你。", key)


def clone_engine():
    # One shared network. Per-voice conditioning is supplied with each call.
    if "zipvoice" not in _engines:
        if not clone_available():
            raise ValueError("请运行 scripts/setup_avatar_chat.py 安装参考音色模型。")
        sys.path.insert(0, str(ROOT / "packages"))
        import sherpa_onnx as sherpa

        cfg = sherpa.OfflineTtsZipvoiceModelConfig(
            tokens=str(CLONE / "tokens.txt"),
            encoder=str(CLONE / "encoder.int8.onnx"),
            decoder=str(CLONE / "decoder.int8.onnx"),
            vocoder=str(ROOT / "vocos_24khz.onnx"),
            lexicon=str(CLONE / "lexicon.txt"),
            data_dir=str(CLONE / "espeak-ng-data"),
        )
        _engines["zipvoice"] = sherpa.OfflineTts(
            sherpa.OfflineTtsConfig(
                model=sherpa.OfflineTtsModelConfig(zipvoice=cfg, num_threads=5)
            )
        )
    return _engines["zipvoice"]


# Keep ordinary digits (including the base of keycap emoji), letters and
# punctuation. Strip modifiers even if the LLM streamed them separately.
_PICTURES = re.compile(
    r"[\U0001F000-\U0001FAFF\U000E0020-\U000E007F\uFE0E\uFE0F\u200D\u20E3"
    r"\u2600-\u27BF\u2300-\u23FF\u2B00-\u2BFF\u2194-\u2199\u21A9\u21AA"
    r"\u25AA\u25AB\u25B6\u25C0\u25FB-\u25FE\u2934\u2935\u3030\u303D\u3297\u3299"
    r"\u00A9\u00AE\u203C\u2049\u2122\u2139]+"
)
_FACES = re.compile(
    r"(?:[:;=][-^']?[)(DPp](?![A-Za-z])|[（(]?\^[_-]?\^[）)]?|[QAＴT]_[QAＴT])"
)


def speech_text(text):
    text = _FACES.sub(" ", _PICTURES.sub(" ", text)).replace("_", "")
    text = re.sub(r"[ \t]+", " ", text).strip()
    return text if any(c.isalnum() for c in text) else ""


def reference_samples(raw):
    """Remove edge padding on the 24 kHz conditioning copy only."""
    samples = np.frombuffer(raw, "<i2").astype(np.float32) / 32768
    hop = 240
    count = len(samples) // hop
    if count < 200:
        return samples
    rms = np.sqrt(np.mean(samples[: count * hop].reshape(-1, hop) ** 2, axis=1))
    threshold = float(np.clip(np.percentile(rms, 95) * 0.025, 0.0005, 0.006))
    active = np.flatnonzero(rms > threshold)
    if not len(active):
        return samples
    # Guard quiet consonants and preserve every pause within the utterance.
    start = max(0, (active[0] - 6) * hop)
    end = min(len(samples), (active[-1] + 11) * hop)
    if end - start < 48000:
        return samples
    return samples[start:end]


# Cache offsets, never recordings or transcripts. Called under _lock.
_reference_cuts = {}


def verified_cut(samples, text):
    """Prefer a short reference only at a pause matching a complete clause."""
    if len(samples) < 5.5 * 24000:
        return None
    ends = [m.end() for m in re.finditer(r"[，。！？；、,.!?;]", text)]
    if not ends:
        return None
    rms = np.sqrt(np.mean(samples[: 240 * 450].reshape(-1, 240) ** 2, axis=1))
    spans = np.flatnonzero(np.diff(np.r_[False, rms < 0.006, False])).reshape(-1, 2)
    candidates = [
        (left + right) * 120
        for left, right in spans
        if right - left >= 12 and 270 <= left and right < 450
    ]
    if not candidates:
        return None
    cut = min(candidates, key=lambda v: abs(v - 3.2 * 24000))
    try:
        from services import asr
        import soxr

        mono = soxr.resample(samples[:cut], 24000, 16000)
        heard = asr.recognize((mono.clip(-1, 1) * 32767).astype("<i2").tobytes())
    except (ImportError, RuntimeError, OSError, ValueError):
        return None

    def words(s):
        return "".join(c for c in s.lower() if c.isalnum())

    match = words(heard)
    if len(match) >= 8:
        for end in ends:
            if words(text[end:]) and words(text[:end]) == match:
                return cut, end
    return None


def clone_input(text, raw):
    samples = reference_samples(raw)
    key = hashlib.sha256(text.encode() + b"\0" + raw).digest()
    if key not in _reference_cuts:
        if len(_reference_cuts) >= 64:
            _reference_cuts.clear()
        _reference_cuts[key] = verified_cut(samples, text)
    cut = _reference_cuts[key]
    if cut:
        samples = samples[: cut[0]]
        text = text[: cut[1]]
        if text.endswith(tuple("，,、；;")):
            text = text[:-1] + "。"
    # Attenuate loud, compressed recordings to ZipVoice's target RMS.
    rms = float(np.sqrt(np.mean(samples**2)))
    if rms > 0.1:
        samples = samples * (0.1 / rms)
    return text, samples


def synthesize(text, key=DEFAULT, *, reference=None):
    text = speech_text(text)
    text = re.sub(r"[\r\n]+", "，", text.strip()).strip("，")
    text = re.sub(r"(?<=[一-鿿])\s+(?=[一-鿿])", "", text)
    text = re.sub(r"[。！？；，,]+(?=[。！？；，,])", "", text)
    text = re.sub(r"[：；、]", "，", text)
    if not text:
        raise ValueError("请输入试听文字")
    if reference is None and key.startswith("custom_"):
        from storage import profiles

        reference = profiles.reference(key)
        if reference is None:
            raise ValueError("音色已删除")
    with _lock:
        if reference is None:
            audio = engine(key).generate(text, speed=1.0)
        else:
            model = clone_engine()
            prompt, samples = clone_input(*reference)
            audio = model.generate(
                text,
                prompt_text=prompt,
                prompt_samples=samples,
                sample_rate=24000,
                speed=1.0,
                num_steps=4
                if len(samples) <= 3.6 * 24000 and len(reference[1]) >= 5.5 * 48000
                else 2,
            )
    import soxr

    if not len(audio.samples):
        raise ValueError("Empty voice")
    samples = soxr.resample(
        np.asarray(audio.samples, np.float32), audio.sample_rate, 32000
    )
    if not np.isfinite(samples).all() or len(samples) > 32000 * 40:
        raise ValueError("Invalid voice")
    # Preserve consonants and natural pauses but drop long model padding.
    active = np.flatnonzero(np.abs(samples) > 0.006)
    if len(active):
        pause = 0.17 if text.endswith(("。", "！", "？", "!", "?")) else 0.085
        samples = samples[max(0, active[0] - 960) : active[-1] + 1600].copy()
        ramp = np.linspace(0, 1, min(160, len(samples) // 2), dtype=np.float32)
        if len(ramp):
            samples[: len(ramp)] *= ramp
            samples[-len(ramp) :] *= ramp[::-1]
        samples = np.pad(samples, (0, int(32000 * pause)))
    if reference is not None and len(samples):
        peak = float(np.max(np.abs(samples)))
        if peak > 0.96:
            samples *= 0.96 / peak
    return np.clip(samples, -1, 1).astype("<f4")


def wav_bytes(pcm):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setparams((1, 2, 32000, 0, "NONE", "not compressed"))
        wav.writeframes((pcm * 32767).astype("<i2").tobytes())
    return buf.getvalue()
