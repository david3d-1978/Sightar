"""Check prompt storage, revision checks and video process lifecycle without CUDA."""

import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

import _bootstrap  # noqa: F401
from apps.gateway import server
from storage import settings, profiles
from services.video.worker import VIDU


class PromptSettings(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.enterContext(patch.object(profiles, "DB", Path(tmp.name) / "db"))
        settings.initialize()

    def test_independent_defaults(self):
        for name in settings.DEFAULTS:
            old = settings.read()[name]
            new = old["values"] | {"idle": "Quiet."}
            saved = settings.save(name, new, old["revision"])
            self.assertEqual(settings.read()[name]["values"], new)
            self.assertNotEqual(saved["values"], old["defaults"])
            with self.assertRaises(settings.Conflict):
                settings.save(name, old["defaults"], old["revision"])
            for bad in ("  ", None, "a" * (old["limit"] + 1)):
                with self.assertRaises(ValueError):
                    settings.save(name, new | {"idle": bad}, saved["revision"])
            self.assertEqual(
                settings.save(name, old["defaults"], saved["revision"]), old
            )

    def test_reload(self):
        worker = server.create_backend(VIDU)
        lock = threading.Lock()
        gpu = Mock()
        ws = Mock()
        data = settings.read()[VIDU]
        ws.recv.return_value = json.dumps(
            dict(
                engine=VIDU,
                values=data["values"] | {"idle": "Listen quietly."},
                revision=data["revision"],
            )
        )
        with patch.multiple(
            server,
            video=worker,
            backend_name=VIDU,
            busy=lock,
            gpu=gpu,
            state={"ready": True},
            status=Mock(),
        ):
            with lock:
                server.save_settings(ws)
            self.assertEqual(json.loads(ws.send.call_args.args[0]), {"error": "busy"})
            server.save_settings(ws)
            self.assertTrue(json.loads(ws.send.call_args.args[0])["restarting"])
            gpu.submit.assert_called_once_with(
                server.switch_backend, VIDU, None, worker.size
            )
            self.assertNotEqual(
                server.create_backend(VIDU).idle_signature, worker.idle_signature
            )
            self.assertTrue(lock.locked())
            lock.release()


if __name__ == "__main__":
    unittest.main()
