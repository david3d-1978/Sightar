"""Run the voice deletion UI against a disposable local library."""

import subprocess
import sys
import tempfile
import threading
from pathlib import Path
import _bootstrap  # noqa: F401
from apps.gateway import server as web
from storage import profiles


def main():
    with tempfile.TemporaryDirectory() as tmp:
        profiles.DB = Path(tmp) / "test.sqlite3"
        profiles.initialize()
        key = profiles.save_reference("Assigned", "你好", bytes(120000))
        profiles.save_reference("Unused", "你好", bytes(120000))
        rows = profiles.profiles()
        for row in rows[:2]:
            profiles.change(
                dict(row, voice=key, action="save"),
                *(
                    profiles.image(row["id"], row["rev"], kind)[1]
                    for kind in ("source", "photo")
                ),
            )
        for replacement, expected in [
            ("huayan", {}),
            (key, {r["id"]: r["rev"] + 1 for r in rows[:2]}),
        ]:
            try:
                profiles.delete_reference(key, replacement, expected)
            except ValueError:
                assert profiles.reference(key)
            else:
                raise AssertionError("Unsafe deletion")
        sys.argv = [__file__, "--port", "18794", "--on-demand"]
        servers = []
        ready = threading.Event()
        serve = web.serve

        def capture(*args, **kwargs):
            servers.append(serve(*args, **kwargs))
            ready.set()
            return servers[0]

        web.serve = capture
        t = threading.Thread(target=web.main, daemon=True)
        t.start()
        assert ready.wait(10)
        try:
            subprocess.run(
                ["node", str(Path(__file__).with_suffix(".cjs"))],
                check=True,
                timeout=45,
            )
            assert not profiles.custom_voices()
            updated = profiles.profiles()
            assert all(r["voice"] == "huayan" for r in updated[:2])
            assert rows[2:] == updated[2:]
            print("Voice deletion PASS")
        finally:
            servers[0].shutdown()
            t.join(5)


if __name__ == "__main__":
    main()
