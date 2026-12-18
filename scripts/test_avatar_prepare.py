"""Create a portrait while H3 is resident, using a disposable profile library."""

import io
import json
import shutil
import tempfile
import threading
import time
from pathlib import Path
from unittest.mock import Mock

import numpy as np
from PIL import ImageOps

import _bootstrap  # noqa: F401
from apps.gateway import server as web


def main():
    with tempfile.TemporaryDirectory() as tmp:
        cache = web.profiles.DB.parent / "avatar_cache"
        web.profiles.DB = Path(tmp) / "test.sqlite3"
        web.profiles.initialize()
        if cache.exists():
            shutil.copytree(cache, Path(tmp) / "avatar_cache")
        items = list(web.portraits())
        web.prepare(items)
        image, center = items[0]
        web.render(image, np.zeros((2, 32000), np.float32), center)
        web.status("ready", True)
        threading.Thread(target=web.process_updates, daemon=True).start()
        photo = io.BytesIO()
        ImageOps.mirror(image).save(photo, "PNG")
        req = dict(
            action="save",
            name="test",
            view=dict(x=0, y=0, scale=1),
            center=[479 - center[0], center[1]],
        )

        def save():
            ws = Mock()
            ws.recv.side_effect = [json.dumps(req), photo.getvalue(), photo.getvalue()]
            web.profiles.manage(ws, web.profile_updates.set)
            result = json.loads(ws.send.call_args.args[0])
            assert result["ok"]
            deadline = time.monotonic() + 240
            while web.profile_updates.is_set() or web.busy.locked():
                assert time.monotonic() < deadline
                time.sleep(0.1)
            assert web.state["status"] == "模型已就绪"
            return result["id"]

        before = web.video.engine.stats.copy()
        key = save()
        new = web.warmup_portrait(key)
        assert len(web.read_idle(web.idle_path(*new))) == 72
        after = web.video.engine.stats.copy()
        assert after["prompt_cache_misses"] - before["prompt_cache_misses"] == 2
        assert after["refimg_cache_misses"] - before["refimg_cache_misses"] == 1
        model = web.video.engine.transformer
        req.update(id=key, rev=1, name="changed")
        save()
        assert web.video.engine.stats == after and model is web.video.engine.transformer
        print("PASS creation, idle, rename", after)


if __name__ == "__main__":
    main()
