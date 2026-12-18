"""Exercise the consent gate without authorizing or starting a real install."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import setup_sightar
import vidu_license as gate


class Consent(unittest.TestCase):
    def setUp(self):
        self.out = self.enterContext(redirect_stdout(StringIO()))

    def test_fail_closed(self):
        for answer in ("", "no", "y", "accept", EOFError(), KeyboardInterrupt()):
            with (
                self.subTest(answer=answer),
                patch("builtins.input", side_effect=[answer]),
            ):
                with self.assertRaises(SystemExit):
                    gate.confirm()

    def test_read_and_once(self):
        with patch("builtins.input", side_effect=["R", "ACCEPT"]) as prompt:
            digest = gate.confirm()
            self.assertIn("Exhibit A", self.out.getvalue())
            self.assertEqual(gate.confirm(digest), gate.SHA)
            self.assertEqual(prompt.call_count, 2)

    def test_changed_or_missing(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "license"
            with patch.object(gate, "LICENSE", path):
                with self.assertRaises(SystemExit):
                    gate.confirm(gate.SHA)
                path.write_text("changed")
                with self.assertRaises(SystemExit):
                    gate.confirm(gate.SHA)

    def test_stop_before_setup(self):
        with (
            patch("sys.argv", ["setup_sightar.py"]),
            patch("builtins.input", return_value=""),
            patch.object(setup_sightar, "run") as run,
        ):
            with self.assertRaises(SystemExit):
                setup_sightar.main()
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
