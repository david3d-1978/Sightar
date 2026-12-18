"""End-to-end GPU smoke test with temporary library and local LLM only."""

import os
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import _bootstrap  # noqa: F401
from apps.gateway import server as web


def main():
    os.environ.pop("AVATAR_LLM_URL", None)
    with tempfile.TemporaryDirectory() as tmp:
        cache = web.profiles.DB.parent / "avatar_cache"
        web.profiles.DB = Path(tmp) / "profiles.db"
        web.works.ROOT = Path(tmp) / "works"
        if cache.exists():
            shutil.copytree(cache, Path(tmp) / "avatar_cache")
        port = "8787"
        sys.argv = [__file__, "--port", port]
        ready = threading.Event()
        serve = web.serve
        servers = []

        def capture(*args, **kwargs):
            server = serve(*args, **kwargs)
            servers.append(server)
            ready.set()
            return server

        web.serve = capture
        thread = threading.Thread(target=web.main, daemon=True)
        thread.start()
        assert ready.wait(10)
        try:
            subprocess.run(
                ["node", "scripts/test_avatar_chat.cjs"],
                env={**os.environ, "AVATAR_TEST_PORT": port},
                check=True,
                timeout=260,
            )
        finally:
            servers[0].shutdown()
            thread.join(5)
            web.gpu.shutdown()
            from services import llm

            llm.shutdown()


if __name__ == "__main__":
    main()
