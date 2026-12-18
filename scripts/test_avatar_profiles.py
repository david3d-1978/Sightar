"""Exercise the library in a disposable database, never in the user's collection."""

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import hashlib
import json
from unittest.mock import patch

from PIL import Image

import _bootstrap  # noqa: F401
from storage import profiles


class LibraryTest(unittest.TestCase):
    def test_lifecycle(self):
        stream = BytesIO()
        Image.new("RGB", (480, 640), "teal").save(stream, "PNG")
        photo = stream.getvalue()
        with (
            TemporaryDirectory() as folder,
            patch.object(profiles, "DB", Path(folder) / "test.db"),
        ):
            presets = Path(folder) / "fixtures"
            presets.mkdir()
            self.enterContext(patch.object(profiles, "PRESETS", presets))
            pcm = bytes(48000)
            key = "custom_" + "1" * 32
            (presets / (key + ".pcm")).write_bytes(pcm)
            (presets / "voices.json").write_text(
                json.dumps(
                    [
                        dict(
                            id=key,
                            name="Test",
                            transcript="Hi",
                            sha256=hashlib.sha256(pcm).hexdigest(),
                        )
                    ]
                )
            )
            items = []
            for i, voice in enumerate([key, "chaowen", "huayan"]):
                for kind in ("source", "photo"):
                    (presets / f"{i}-{kind}.png").write_bytes(photo)
                items.append(
                    dict(
                        id=f"test{i}",
                        slug=str(i),
                        name=f"Fixture {i}",
                        center=[240, 320],
                        view=dict(x=0, y=0, scale=1),
                        voice=voice,
                        sourceSha256=hashlib.sha256(photo).hexdigest(),
                        photoSha256=hashlib.sha256(photo).hexdigest(),
                    )
                )
            (presets / "presets.json").write_text(json.dumps(items))
            profiles.initialize(photo)
            self.assertEqual(profiles.reference(key), ("Hi", pcm))
            original, *others = profiles.profiles()
            self.assertEqual(
                [a["name"] for a in profiles.profiles()],
                [f"Fixture {i}" for i in range(3)],
            )
            self.assertEqual(len({a["voice"] for a in profiles.profiles()}), 3)
            for row in others:
                profiles.change(dict(row, action="delete"))
            photo = profiles.image(original["id"], 1, "photo")[1]
            key = original["id"]
            self.assertEqual(profiles.image(key, 1, "photo")[1], photo)
            req = dict(
                original,
                action="save",
                name="阿青",
                voice="chaowen",
                ttsEngine="qwen3",
                center=[222, 320],
                personality="喜欢讲故事",
                visual="Blue shirt, daylight.",
            )
            profiles.change(req, photo, photo)
            with self.assertRaises(ValueError):
                profiles.change(req, photo, photo)
            with self.assertRaises(ValueError):
                profiles.change(dict(req, action="delete"))
            current = profiles.profile(key, 2)
            self.assertEqual(current["voice"], "chaowen")
            self.assertEqual(current["ttsEngine"], "qwen3")
            self.assertEqual(current["center"], [222, 320])
            self.assertEqual(current["personality"], "喜欢讲故事")
            self.assertEqual(current["visual"], "Blue shirt, daylight.")
            self.assertIsNone(profiles.image(key, 1, "source"))
            for invalid in (
                {"voice": "bad"},
                {"ttsEngine": "bad"},
                {"name": "  "},
                {"center": [480, 640]},
                {"personality": "a" * 401},
                {"visual": "a" * 1201},
            ):
                with self.assertRaises(ValueError):
                    profiles.change({**req, "rev": 2, **invalid}, photo, photo)
            profiles.change(dict(action="delete", id=key, rev=2))
            profiles.initialize(photo)
            self.assertEqual(profiles.profiles(), [])
            new = profiles.change(dict(current, action="save"), photo, photo)
            self.assertNotEqual(key, new)
            self.assertEqual(profiles.profile(new, 1)["name"], "阿青")


if __name__ == "__main__":
    unittest.main()
