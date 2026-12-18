"""Audio-driven Vidu I2V timelines. All times are seconds on the source clock."""

import math
import re

import numpy as np

from services.video import SAMPLE_RATE

MAX_SEGMENTS = 2048
MAX_PROMPT = 16384
MAX_TOTAL = 4 * 1024**2


def validate(rows, seconds):
    """Use the same first half-second window at or after the cue as S3."""
    if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_SEGMENTS:
        raise ValueError("segments")
    last = 0
    total = 0
    result = []
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError("row")
        times = row.get("time_range")
        text = row.get("prompt")
        if (
            not isinstance(text, str)
            or not text.strip()
            or len(text) > MAX_PROMPT
            or chr(0) in text
        ):
            raise ValueError("prompt")
        total += len(text.encode())
        if (
            total > MAX_TOTAL
            or not isinstance(times, list)
            or len(times) != 2
            or not all(
                type(v) in (float, int)
                and 0 <= v <= seconds + 0.001
                and math.isfinite(v)
                for v in times
            )
        ):
            raise ValueError("times")
        start, end = times
        if abs(start - last) > 1e-6 or end <= start:
            raise ValueError("gap")
        if i == len(rows) - 1 and abs(end - seconds) <= 0.001:
            end = seconds
        if math.ceil(start * 2) >= math.ceil(end * 2):
            raise ValueError("unreachable segment")
        result.append(dict(time_range=[start, end], prompt=text))
        last = end
    if abs(seconds - last) > 1e-6:
        raise ValueError("duration")
    return result


def boundaries(level, duration):
    """Minimize boundary energy on the 500 ms inference grid."""
    if duration < 6:
        return [0, duration]
    # Keep any fractional tail on the last segment. All other cuts land on the inference grid.
    n = math.ceil(duration * 2)
    cost = [math.inf] * (n + 1)
    prev = [-1] * (n + 1)
    cost[0] = 0
    for i in range(6, n + 1):
        t = i / 2 if i < n else duration
        pause = 0 if i == n else float(np.mean(level[i * 25 - 6 : i * 25 + 6]))
        for j in range(max(0, i - 10), i - 5):
            span = t - j / 2
            if not 3 <= span <= 5:
                continue
            score = cost[j] + 0.38 * (span - 4) ** 2 + pause
            if score < cost[i]:
                cost[i], prev[i] = score, j
    if prev[n] < 0:
        raise ValueError("duration")
    points = [duration]
    while n:
        n = prev[n]
        points.append(n / 2)
    return points[::-1]


# Each motion ends at a clearly defined pose. Its successor releases that pose.
BEATS = {
    "rest": (
        "The shoulders settle softly with a quiet breath.",
        "a relaxed level head and soft shoulders",
        "Keep the shoulders relaxed as the next phrase begins.",
    ),
    "accent": (
        "The chin dips in one compact nod, then rises smoothly.",
        "a level head and attentive gaze",
        "Maintain that attentive gaze and let the neck relax.",
    ),
    "turn": (
        "The head inclines slightly to the right while the shoulders remain loose.",
        "a slight rightward tilt",
        "Ease the head smoothly back to center.",
    ),
    "listen": (
        "The eyebrows lift slightly and the head tilts a little to the left.",
        "a slight leftward tilt with raised brows",
        "Level the head and relax the brows.",
    ),
    "lean": (
        "The upper body leans a little closer, shoulders moving together, gaze on the viewer.",
        "a small forward lean",
        "Ease back to the original seated or standing posture.",
    ),
    "lift": (
        "The chin lifts a little as the posture straightens.",
        "a small chin lift",
        "Lower the chin to a comfortable level.",
    ),
    "beat": (
        "The head and shoulders drift gently to the left together on the beat.",
        "a slight leftward sway",
        "Glide smoothly back to center with the shoulders following.",
    ),
    "sustain": (
        "The chest opens with a breath and the chin rises slightly through the sustained note.",
        "a gently raised chin",
        "Ease out of the note and level the chin.",
    ),
}


def recognize(samples):
    from services import asr

    if not (asr.MODELS / "model.int8.onnx").is_file():
        return ""
    raw = (
        np.clip(samples.reshape(-1, 2).mean(1) * 32767, -32768, 32767)
        .astype("<i2")
        .tobytes()
    )
    return asr.recognize(raw).lower()


# Expressions are separate from head/body motion. An energetic passage
# should not silently turn into a smile or a large jaw movement.
EXPRESSIONS = {
    "neutral": "Keep a composed, attentive gaze and relaxed cheeks. The lip corners rest naturally between phrases.",
    "serious": "A steady, serious gaze and level brows convey quiet concentration. The cheeks are relaxed and the lip corners settle level.",
    "reflective": "A thoughtful, wistful gaze softens gradually. The cheeks stay relaxed, with level lip corners and a gentle, composed brow.",
    "warm": "The eyes soften and a faint smile appears briefly at the phrase ending, then the cheeks and lip corners relax.",
}
MOODS = ("auto", *EXPRESSIONS)
_SAD = re.compile(
    r"悲|泪|淚|愁|遗憾|遺憾|思念|想念|孤独|孤獨|难过|難過|伤心|傷心|失去|离别|離別|告别|告別|心碎|痛苦|想哭|去世|悼念|抱歉|失落|不幸|不开心|不高兴|不快乐|不幸福|\b(sad|grief|lonely|heartbreak|heartbroken|tears|sorrow|regret|miss you|sorry|passed away|goodbye|not happy)\b"
)
_SERIOUS = re.compile(
    r"事故|风险|風險|危险|危險|灾|警告|地震|受伤|紧急|严肃|严重|嚴重|死亡|遇难|安全|通知|禁止|故障|生病|病情|不能笑|别笑|不要笑|\b(warning|emergency|danger|risk|accident|serious|urgent|safety|injury|tragedy)\b"
)
_POSITIVE = re.compile(
    r"开心|開心|高兴|高興|快乐|快樂|喜悦|幸福|欢笑|欢呼|太好了|太棒|真棒|好消息|恭喜|祝贺|庆祝|甜蜜|欣喜|\b(happy|delighted|joy|cheerful|congratulations|wonderful|excited|celebrate|great news)\b"
)
_NEGATED = re.compile(
    r"(?:不|没|別|别|無|未|并非|不是|假装|强颜).{0,5}(?:开心|快乐|高兴|幸福|欢笑|喜悦|笑)|\b(not|never|no|isn't|wasn't)\b.{0,16}\b(happy|joy|delighted|excited|smile)\b"
)
_WELCOME = re.compile(r"谢谢|感謝|感谢|欢迎|你好|\b(thanks?|hello|welcome)\b")


def text_mood(words, *, lyrics=False):
    words = words.lower()
    if _SERIOUS.search(words):
        return "serious"
    if _NEGATED.search(words) or _SAD.search(words):
        return "reflective"
    if _POSITIVE.search(words) or (not lyrics and _WELCOME.search(words)):
        return "warm"
    return "neutral"


def transcript(samples, transcribe):
    try:
        return transcribe(samples[: len(samples) // 2 * 2]).lower()
    except (ImportError, RuntimeError, OSError):
        return ""


def song_mood(mono, transcribe):
    # Short musical phrases are hard to transcribe in isolation. Count
    # independent windows, not repeated words in a single line.
    block = 10 * SAMPLE_RATE
    votes = [
        text_mood(transcript(mono[i : i + block], transcribe), lyrics=True)
        for i in range(0, len(mono), block)
        if len(mono) - i >= SAMPLE_RATE
    ]
    down = votes.count("reflective") + votes.count("serious")
    up = votes.count("warm")
    if down >= 2 and down > up:
        return "reflective"
    if up >= 2 and down == 0:
        return "warm"
    return "neutral"


def speech_phrases(mono, rms, high, transcribe):
    """Use sentence pauses independently of the 3–5 s visual boundaries."""
    silent = rms < max(0.002, high * 0.07)
    edges = np.flatnonzero(np.diff(np.r_[False, silent, False])).reshape(-1, 2)
    pos = 0
    for a, b in [*edges, (len(rms), len(rms) + 18)]:
        if b - a < 18:
            continue
        # Bound recognition even when a speaker never pauses. Keep chunks
        # roughly equal so the last ASR call isn't a word fragment.
        span = a - pos
        if span >= 10:
            count = math.ceil(span / 500)
            for j in range(count):
                left = pos + span * j // count
                right = pos + span * (j + 1) // count
                step = SAMPLE_RATE // 50
                raw = mono[max(0, left - 4) * step : (right + 4) * step]
                yield left, right, transcript(raw, transcribe)
        pos = b


def plan(pcm, visual, style, direction, transcribe=recognize, *, mood="auto"):
    if mood not in MOODS:
        raise ValueError("Invalid mood")
    duration = pcm.shape[1] / SAMPLE_RATE
    # 20 ms RMS, smoothed to avoid following every consonant.
    mono = pcm.mean(0)
    step = SAMPLE_RATE // 50
    data = np.pad(mono, (0, (-len(mono)) % step)).reshape(-1, step)
    rms = np.sqrt(np.mean(data**2, axis=1))
    high = max(0.002, float(np.percentile(rms, 90)))
    level = np.convolve(np.minimum(1, rms / high), np.ones(5) / 5, mode="same")
    points = boundaries(level, duration)
    rows = []
    previous = last2 = None
    singing = style == "singing"
    if singing and mood == "auto":
        mood = song_mood(mono, transcribe)
    phrases = (
        list(speech_phrases(mono, rms, high, transcribe))
        if not singing and mood == "auto"
        else []
    )
    cursor = 0
    previous_mood = "neutral"
    last_smile = -3
    base = (
        visual.strip()
        or "The person in the initial portrait, with the same face, hair, outfit and accessories."
    )
    for i, (start, end) in enumerate(zip(points, points[1:])):
        a, b = round(start * 50), round(end * 50)
        energy = level[a:b]
        quiet = float(np.percentile(rms[a:b], 95)) < max(0.002, high * 0.085)
        crest = min(float(end - start), round((np.argmax(energy) + 0.5) / 50, 2))
        words = ""
        if not quiet and phrases:
            while cursor < len(phrases) and phrases[cursor][1] <= a:
                cursor += 1
            overlap = 0
            for idx in range(cursor, len(phrases)):
                left, right, phrase = phrases[idx]
                if left >= b:
                    break
                shared = min(right, b) - max(left, a)
                if shared > overlap:
                    words, overlap = phrase, shared
        feeling = text_mood(words) if mood == "auto" else mood
        if quiet:
            feeling = "neutral"
        if feeling == "warm":
            if i - last_smile < 3 or previous_mood in ("serious", "reflective"):
                feeling = "neutral"
            else:
                last_smile = i
        expression = EXPRESSIONS[feeling]
        if previous_mood != feeling:
            expression = "Let the previous expression fade smoothly. " + expression
        previous_mood = feeling
        if quiet:
            choices = ["rest"]
        elif singing:
            choices = (
                ["sustain", "beat", "turn", "lift"]
                if energy.mean() > 0.58
                else ["beat", "turn", "lift", "rest"]
            )
        elif re.search(r"谢谢|欢迎|你好|开心|thank|hello|welcome", words):
            choices = ["turn", "lift", "rest"]
        elif re.search(r"[?？]|为什么|怎么|吗|what|why|how", words):
            choices = ["listen", "lean", "rest"]
        elif energy.mean() > 0.62 or re.search(r"注意|重要|首先|important", words):
            choices = ["accent", "lean", "lift"]
        elif style == "expressive":
            choices = ["lean", "turn", "accent", "listen", "lift"]
        else:
            choices = ["rest", "turn", "accent", "lift"]
        if not quiet and (not words or choices[0] == "rest"):
            shift = (i + int(crest * 2)) % len(choices)
            choices = choices[shift:] + choices[:shift]
        key = next((k for k in choices if k != previous and k != last2), choices[0])
        action, ending, _ = BEATS[key]
        opening = (
            "Start in the exact pose of the portrait."
            if not previous
            else f"Continue from {BEATS[previous][1]}. {BEATS[previous][2]}"
        )
        if quiet:
            mouth = "The lips rest gently closed. Breathing remains visible."
            timing = "Let the breath lead the movement."
        else:
            mouth = (
                "Shape sustained vowels with small, fluid changes of lip shape. The jaw stays loose and closes gently between phrases."
                if singing
                else "Lips open, narrow, round and briefly meet, with the jaw moving naturally with the speech. Relax the lips in pauses."
            )
            timing = (
                f"Let this single motion peak near {crest:.1f} seconds, then settle."
            )
        overview = "listens quietly" if quiet else "sings" if singing else "speaks"
        style_line = "" if quiet else direction.strip()
        prompt = f"""# Multimodal Input Description
None

# Visual Style
Natural live-action portrait with consistent light, color and perspective.

# Static Description
<Subject1>: {base}
<Scene1>: The original surroundings, with the same objects, spatial relationships and lighting as the first frame.

# Retention Analysis
None

# Shot Overview
<Subject1> {overview} in the same continuous shot in <Scene1>.

# Dynamic Description
At 0.0-{end - start:.1f} seconds, keep the camera at the preceding angle and distance. Preserve the framing and background throughout. {opening}
{style_line}
{expression}
{action} {timing} Keep the face and lips visible. {mouth}
Finish with {ending}. Let that pose carry smoothly into the next moment.

# Frame Overlays
No titles, captions or graphics."""
        rows.append(dict(time_range=[start, end], prompt=prompt))
        last2, previous = previous, key
    return validate(rows, duration)


# Live direction uses a closed vocabulary. Appending each instruction to
# the default speech prompt yields a 64-token input to T5Gemma.
LIVE_BEATS = {
    "calm": "The speaker stays composed, with level lip corners, an attentive gaze and an easy breath. The shoulders remain relaxed.",
    "warm": "A gentle, welcoming smile briefly warms the eyes. The chin dips once in greeting, then returns gently to level.",
    "question": "The speaker lifts the eyebrows and tilts the head a little to one side, then settles into an attentive gaze.",
    "serious": "A steady, focused gaze and level lip corners convey seriousness. The head stays upright with a slight deliberate chin dip.",
    "comfort": "A quiet, sympathetic, thoughtful gaze softens. The head inclines slightly forward and the relaxed lip corners stay level.",
    "explain": "The speaker leans forward very slightly to emphasize one important point, then eases back smoothly with a calm, focused expression.",
    "agree": "The speaker makes one small, gentle nod of agreement, returning to a level head with a relaxed, attentive expression.",
    "farewell": "The speaker gives a small, friendly parting nod with a gentle smile, then slowly eases into a relaxed listening pose.",
    "settle": "The head eases back to center as the previous expression softens. The gaze settles and the shoulders relax with a breath.",
}


def reply_beat(text, previous=None):
    """Choose a single visible intent, prioritizing tone over punctuation."""
    words = text.strip().lower()
    mood = text_mood(words)
    if mood == "serious":
        return "serious"
    if mood == "reflective" or re.search(
        r"理解你|辛苦了|陪着你|别担心|take care|here for you", words
    ):
        return "comfort"
    if re.search(r"再见|拜拜|下次见|晚安|goodbye|see you|good night", words):
        beat = "farewell"
    elif mood == "warm":
        beat = "warm"
    elif re.search(
        r"[？?]|为什么|怎么|想听|要不要|好吗|可以吗|能否|would you|do you", words
    ):
        beat = "question"
    elif re.search(
        r"^(好[的啊呀，。]|对[的啊，。]|是的|没错|当然|可以|明白|收到|没问题|yes\b|sure\b|okay\b)",
        words,
    ):
        beat = "agree"
    elif re.search(
        r"因为|所以|比如|首先|其次|然后|最后|建议|解释|介绍|等于|关键|其实|可以|because|first\b|example|suggest",
        words,
    ):
        beat = "explain"
    else:
        beat = "calm"
    # Don't repeat a greeting or nod as a phrase is extended.
    if previous in ("serious", "comfort") and beat in ("warm", "farewell"):
        return "calm"
    if previous in ("warm", "farewell", "agree", "question", "explain") and (
        beat in (previous, "calm")
        or previous in ("warm", "farewell")
        and beat in ("warm", "farewell")
    ):
        return "settle"
    return beat


def chat_cues(text, samples, *, start_frame=0, prior=None):
    """Map the spoken reply to half-second body windows on the TTS clock."""
    cues = dict(prior or {})
    start = math.ceil(start_frame / 12)
    end = math.ceil((start_frame + math.ceil(samples * 24 / SAMPLE_RATE)) / 12)
    previous = cues[max(cues)] if cues else None
    if previous and (end - start < 2 or start < 3):
        # A tiny fragment should not cause a sudden pose change.
        start = max(start, 3)
        if end - start < 2:
            return cues
    windows = end - start
    if windows <= 0:
        return cues
    count = 1 if windows <= 10 else round(windows / 8)
    count = min(count, windows // 6) if count > 1 else 1
    cuts = [0]
    punctuation = [m.end() for m in re.finditer(r"[。！？；，、,.!?;：:]", text)]
    for j in range(1, count):
        target = round(j * len(text) / count)
        candidates = [
            i
            for i in punctuation
            if cuts[-1] < i < len(text)
            and abs(i - target) <= max(1, len(text) / (3 * count))
        ]
        cuts.append(
            min(candidates, key=lambda i: abs(i - target)) if candidates else target
        )
    cuts.append(len(text))
    for j in range(count):
        phrase = text[cuts[j] : cuts[j + 1]]
        beat = reply_beat(phrase, previous)
        index = start + round(windows * j / count)
        if beat != previous:
            cues[index] = beat
        previous = beat
    return cues
