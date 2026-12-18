"""CPU-only regression for S3 timeline planning and validation."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import _bootstrap  # noqa: F401
from services.performance import (
    boundaries,
    plan,
    validate,
    reply_beat,
    chat_cues,
    LIVE_BEATS,
)
from services.video import SAMPLE_RATE


class PerformanceTests(unittest.TestCase):
    def test_live_chat(self):
        for line, expected in [
            ("你好，很高兴认识你！", "warm"),
            ("欢迎回来，请注意风险！", "serious"),
            ("我理解你现在并不开心。", "comfort"),
            ("你想先听哪一个？", "question"),
            ("首先，我们来看一个例子。", "explain"),
            ("当然可以。", "agree"),
            ("下次见！", "farewell"),
            ("现在是下午。", "calm"),
        ]:
            self.assertEqual(reply_beat(line), expected)
            self.assertIn(expected, LIVE_BEATS)
        self.assertEqual(reply_beat("谢谢！", "serious"), "calm")

    def test_live_clock(self):
        first = chat_cues("你好！", 2 * SAMPLE_RATE + 1)
        more = chat_cues(
            "首先看这里。你想试试吗？", 8 * SAMPLE_RATE, start_frame=49, prior=first
        )
        self.assertEqual(first, {0: "warm"})
        self.assertEqual(more, {0: "warm", 5: "explain", 13: "question"})
        self.assertEqual(
            chat_cues("谢谢！", 2 * SAMPLE_RATE, start_frame=49, prior=first)[5],
            "settle",
        )
        self.assertEqual(chat_cues("谢谢！", 100, start_frame=49, prior=first), first)

    def test_dialog_cues_are_per_turn(self):
        from apps.gateway import dialog

        sent = []
        ws = SimpleNamespace(send=sent.append, state=SimpleNamespace(name="OPEN"))
        replies = [
            iter(["你好，很高兴认识你。", "需要我介绍一下吗？"]),
            iter(["请注意风险。"]),
            iter(["你好，很高兴认识你。", "好的。"]),
        ]

        def check(stereo, tail):
            self.assertEqual(stereo.shape, (2, 2 * SAMPLE_RATE))
            self.assertFalse(tail.complete)
            self.assertEqual(tail.directions, {0: "warm"})
            start, _ = tail.extend(48, SAMPLE_RATE / 24)
            self.assertEqual(start, 2 * SAMPLE_RATE)
            self.assertTrue(tail.complete)
            self.assertEqual(tail.directions, {0: "warm", 4: "question"})

        def single(stereo, tail):
            self.assertTrue(tail.complete)
            self.assertEqual(tail.directions, {0: "serious"})

        def undirected(stereo, tail):
            tail.extend(48, SAMPLE_RATE / 24)
            self.assertEqual(tail.directions, {})

        with (
            patch.object(dialog, "state", return_value={"state": "ready"}),
            patch.object(dialog, "_tokens", side_effect=replies),
            patch.object(dialog.voices, "available", return_value=True),
            patch.object(
                dialog.voices,
                "synthesize",
                return_value=np.zeros(2 * SAMPLE_RATE, np.float32),
            ),
        ):
            for submit in [check, single, undirected]:
                dialog.answer(
                    ws,
                    dict(text="你好", _direct=submit is not undirected),
                    None,
                    submit,
                )
                self.assertIn("turnDone", sent[-1])
        self.assertEqual(sum(isinstance(packet, bytes) for packet in sent), 5)

    def test_chat_filters_split_emoji_and_silent_turns(self):
        import json
        from apps.gateway import dialog
        from services import tts

        self.assertEqual(tts.speech_text("😊👩🏽‍💻🇨🇳❤️！"), "")
        self.assertEqual(tts.speech_text("第1️⃣名，得分(8)"), "第1 名，得分(8)")
        self.assertEqual(tts.speech_text("早安^_^"), "早安")
        sent = []
        ws = SimpleNamespace(send=sent.append, state=SimpleNamespace(name="OPEN"))
        turns = [
            ["你好", "👩", "🏽‍", "💻", "欢迎回来。", "❤️", "😊！"],
            ["👍", "🏾", "！"],
            ["今天好吗？"],
        ]
        with (
            patch.object(dialog, "state", return_value={"state": "ready"}),
            patch.object(dialog, "_tokens", side_effect=map(iter, turns)),
            patch.object(tts, "available", return_value=True),
            patch.object(
                tts, "synthesize", return_value=np.zeros(32000, np.float32)
            ) as speak,
        ):

            def submit(stereo, tail):
                if not tail.complete:
                    self.assertIsNone(tail.extend(48, 32000 / 24)[1])

            for i in range(3):
                sent.clear()
                dialog.answer(ws, dict(text="你好", _direct=True), None, submit)
                msgs = [json.loads(m) for m in sent if isinstance(m, str)]
                self.assertTrue(msgs[-1].get("turnDone"))
                self.assertEqual(bool(msgs[-1].get("silent")), i == 1)
                self.assertEqual(
                    "".join(m.get("delta", "") for m in msgs), "".join(turns[i])
                )
                self.assertEqual(sum(isinstance(m, bytes) for m in sent), int(i != 1))
            self.assertEqual(
                [call.args[0] for call in speak.call_args_list],
                ["你好 欢迎回来。", "今天好吗？"],
            )

    def test_qwen_stream(self):
        from apps.gateway import dialog
        import json

        for length in (1234, 16000, 32000, 38123, 144000):
            sent = []
            ws = SimpleNamespace(send=sent.append, state=SimpleNamespace(name="OPEN"))
            pcm = np.linspace(-0.5, 0.5, length, dtype="f")

            def submit(stereo, tail):
                self.assertLessEqual(stereo.shape[1], 16000)
                data = stereo[0].copy()
                while not tail.complete:
                    extra = tail.extend(tail.frames + 12, 32000 / 24)
                    if extra is not None:
                        start, samples = extra
                        self.assertEqual(len(data), start)
                        if samples is not None:
                            data = np.concatenate((data, samples))
                np.testing.assert_array_equal(data, pcm)
                self.assertEqual(tail.frames, (length * 24 + 31999) // 32000)

            with (
                patch.object(dialog, "state", return_value={"state": "ready"}),
                patch.object(dialog, "_tokens", return_value=iter(["很高兴见到你。"])),
                patch.object(dialog.voices, "available", return_value=True),
                patch.object(
                    dialog.qwen_tts, "chunks", return_value=np.array_split(pcm, 7)
                ),
            ):
                dialog.answer(
                    ws,
                    dict(text="你好", _direct=True, _persona={"ttsEngine": "qwen3"}),
                    None,
                    submit,
                )
                self.assertTrue(json.loads(sent[-1])["turnDone"])
                audio = b"".join(m[4:] for m in sent if isinstance(m, bytes))
                self.assertEqual(audio, pcm.tobytes())

    def test_lengths(self):
        for t in [0.1, 3, 5, 5.7, 6, 6.001, 7.02, 10.18, 11, 15, 30, 72, 180, 420.07]:
            cuts = boundaries(np.zeros(round(t * 50)), t)
            self.assertEqual((cuts[0], cuts[-1]), (0, t))
            self.assertTrue(all((v * 2).is_integer() for v in cuts[1:-1]))
            if t >= 6:
                self.assertTrue(all(3 <= d <= 5 for d in np.diff(cuts)))
            else:
                self.assertEqual(len(cuts), 2)

    def test_pause(self):
        level = np.ones(400)
        level[168:182] = 0
        self.assertEqual(boundaries(level, 8), [0, 3.5, 8])

    def test_carry_and_silence(self):
        pcm = np.zeros((2, SAMPLE_RATE * 12), np.float32)
        pcm[:, : SAMPLE_RATE * 4] = 0.25
        seen = []

        def transcript(x):
            seen.append(len(x))
            return "谢谢"

        rows = plan(pcm, "Red shirt", "speech", "Speak naturally.", transcript)
        self.assertIn("smile", rows[0]["prompt"])
        self.assertIn("Continue from", rows[1]["prompt"])
        self.assertIn("lips rest gently closed", rows[-1]["prompt"])
        self.assertTrue(
            all(
                "Red shirt" in x["prompt"] and x["prompt"].count("# ") == 7
                for x in rows
            )
        )
        self.assertTrue(seen)
        rows = plan(
            pcm,
            "Blue shirt",
            "singing",
            "Sing.",
            lambda _: self.fail("Unexpected ASR"),
            mood="neutral",
        )
        self.assertIn("sustained vowels", rows[0]["prompt"])

    def test_expressions(self):
        pcm = np.full((2, SAMPLE_RATE * 16), 0.15, np.float32)
        for style in ("speech", "expressive"):
            for words, cue in [
                ("请注意道路安全。", "serious"),
                ("今天整理文件。", "relaxed cheeks"),
                ("我不开心。", "wistful"),
                ("谢谢大家，注意风险。", "serious"),
                ("I am not happy", "wistful"),
            ]:
                rows = plan(pcm, "", style, "", lambda _: words)
                self.assertIn(cue, rows[0]["prompt"])
                self.assertTrue(all("smile" not in q["prompt"] for q in rows))
            rows = plan(pcm, "", style, "", lambda _: "好消息！")
            self.assertIn("faint smile", rows[0]["prompt"])
            self.assertNotIn("smile", rows[1]["prompt"])
            neutral = plan(pcm, "", style, "", lambda _: self.fail(), mood="neutral")
            self.assertTrue(all("smile" not in q["prompt"] for q in neutral))
        with self.assertRaises(ValueError):
            plan(pcm, "", "speech", "", mood="bogus")

    def test_phrase_spanning_a_visual_cut(self):
        pcm = np.full((2, SAMPLE_RATE * 18), 0.15, np.float32)
        for start in (5, 11):
            pcm[:, start * SAMPLE_RATE : int((start + 0.8) * SAMPLE_RATE)] = 0
        words = iter(["道路安全通知", "今天整理文件", "恭喜大家"])
        rows = plan(pcm, "", "speech", "", lambda _: next(words))
        self.assertIn("serious", rows[0]["prompt"])
        self.assertNotIn("smile", rows[2]["prompt"])
        self.assertIn("faint smile", rows[-1]["prompt"])

    def test_lyrics(self):
        pcm = np.full((2, SAMPLE_RATE * 30), 0.15, np.float32)
        words = iter(["微笑", "泪水", "悲伤"])
        rows = plan(pcm, "", "singing", "", lambda _: next(words))
        self.assertTrue(
            all("wistful" in q["prompt"] and "smile" not in q["prompt"] for q in rows)
        )
        words = iter(["快乐", "", ""])
        rows = plan(pcm, "", "singing", "", lambda _: next(words))
        self.assertTrue(all("smile" not in q["prompt"] for q in rows))

    def test_json(self):
        def segment(a, b, p="a" * 3000):
            return {"time_range": [a, b], "prompt": p}

        good = [segment(0, 3), segment(3, 6)]
        self.assertEqual(validate(good, 6), good)
        for invalid in [
            [],
            None,
            [segment(0, 6, " ")],
            [segment(0, 6.1)],
            [segment(0, 3), segment(3.1, 6)],
            [segment(0, 4), segment(3, 6)],
            [segment(0, 1.2), segment(1.2, 1.3), segment(1.3, 6)],
            [segment(0, float("nan"))],
            [segment(False, 6)],
        ]:
            with self.assertRaises(ValueError):
                validate(invalid, 6)


if __name__ == "__main__":
    unittest.main()
