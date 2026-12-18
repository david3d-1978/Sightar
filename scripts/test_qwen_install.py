"""Small offline tests for installer routing and model preservation."""

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import setup_qwen as setup


class InstallerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.name = "tokenizer.json"
        self.target = self.root / "model-base" / self.name
        self.target.parent.mkdir()
        self.src = self.root / "exported"
        self.src.mkdir()
        (self.src / self.name).write_bytes(b"local")
        self.manifest = self.enterContext(
            patch.object(
                setup,
                "manifest",
                side_effect=lambda k: {
                    self.name: [
                        hashlib.sha256(x).hexdigest()
                        for x in (b"public", b"local", b"local", b"local")
                    ]
                }
                if k == "qwen"
                else {},
            )
        )
        self.build = self.enterContext(
            patch("qwen_export.export", return_value=self.src)
        )

    def test_default_then_reuse(self):
        setup.provision(self.root, False, None)
        self.assertEqual(self.target.read_bytes(), b"local")
        setup.provision(self.root, False, None)
        setup.provision(self.root, True, None)
        self.build.assert_called_once()

    def test_offline_never_installs(self):
        with self.assertRaises(SystemExit):
            setup.provision(self.root, True, None)
        self.build.assert_not_called()
        self.assertFalse(self.target.exists())

    def test_existing_and_copy(self):
        setup.provision(self.root, False, self.src)
        self.target.write_bytes(b"public")
        setup.provision(self.root, False, None)
        self.assertEqual(self.target.read_bytes(), b"public")
        self.build.assert_not_called()

    def test_invalid_preserved(self):
        self.target.write_bytes(b"broken")
        with self.assertRaises(SystemExit):
            setup.provision(self.root, False, self.src)
        self.assertEqual(self.target.read_bytes(), b"broken")
        self.build.assert_not_called()

    def test_explicit_prebuilt(self):
        with patch.object(setup, "fetch") as fetch:
            setup.provision(self.root, False, None, prebuilt=True)
            self.assertTrue(fetch.call_args.args[0].startswith(setup.HUB))
        self.build.assert_not_called()


if __name__ == "__main__":
    unittest.main()
