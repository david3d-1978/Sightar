"""CPU checks for size routing, source reprojection and isolated Vidu caches."""

import io
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image
import _bootstrap  # noqa: F401
from apps.gateway import server
from services.video import SIZE, VIDU_SIZES
from services.video.vidu import FixedCaptions, FrameFinish, ViduBackend, STUDIO_IDLE
from services.video.worker import VIDU, VideoWorker, VideoOutOfMemory, frame_shape


class VideoSizes(unittest.TestCase):
    def test_sizes(self):
        keys = set()
        for w, h in VIDU_SIZES:
            item = VideoWorker(VIDU, Path("."), (w, h))
            self.assertEqual(
                item.idle_signature,
                ViduBackend(Path("."), size=(w, h), studio=True).idle_signature,
            )
            self.assertEqual(item.idle_signature[0], STUDIO_IDLE)
            self.assertNotIn("blink", STUDIO_IDLE)
            self.assertEqual(frame_shape(item.size), (24, h, w, 3))
            self.assertEqual(
                server.scaled_center((240, 320), item.size), (w // 2, h // 2)
            )
            with patch.object(server, "video", item):
                keys.add(server.idle_path(Image.new("RGB", SIZE), (240, 320)))
        self.assertEqual(len(keys), 4)
        with self.assertRaises(ValueError):
            VideoWorker(VIDU, Path("."), (544, 640))
        with self.assertRaises(ValueError):
            VideoWorker("realita-nvfp4", Path("."), (544, 736))

    def test_reproject(self):
        src = Image.new("RGB", (960, 1440), "blue")
        src.paste("red", (440, 680, 520, 760))
        raw = io.BytesIO()
        src.save(raw, "PNG")
        view = dict(x=0, y=-40, scale=0.5)
        server.original_crop.cache_clear()
        self.addCleanup(server.original_crop.cache_clear)
        with (
            patch.object(
                server.profiles, "image", return_value=("image/png", raw.getvalue())
            ),
            patch.object(server.profiles, "profile", return_value={"view": view}),
        ):
            for w, h in VIDU_SIZES:
                crop = server.original_crop("id", 1, (w, h))
                self.assertEqual(crop.size, (w, h))
                self.assertEqual(crop.getpixel((w // 2, h // 2)), (255, 0, 0))
                self.assertEqual(crop.getpixel((0, 0)), (0, 0, 255))

    def test_caption_separation(self):
        calls = []

        class Block:
            def prepare_conditions(self, *args, caption_cache=None):
                calls.append(caption_cache)
                pair = SimpleNamespace(key=3, value=4)
                return args[0], None, None, SimpleNamespace(caption=pair), None

        block = Block()
        cache = FixedCaptions([block])
        for i in (0, 0, 1, 1, 0):
            cache.active = i
            block.prepare_conditions(i, *[None] * 8)
        self.assertEqual(calls, [None, (0, (3, 4)), None, (1, (3, 4)), (0, (3, 4))])
        block.prepare_conditions(*[None] * 9, caption_cache="graph")
        self.assertEqual(calls[-1], "graph")

    def test_studio_kv_and_seed(self):
        import os
        from services.video.vidu import configure_studio_kv, studio_budget

        with patch.dict(os.environ):
            for size in VIDU_SIZES:
                worker = ViduBackend(Path("."), size=size, studio=True)
                model = SimpleNamespace(sink_frame_num=4)
                configure_studio_kv(model, worker.kv_frames)
                expected = 13 if size[0] == 512 else 19
                self.assertEqual(model.window_chunks * 3 + 4, expected)
                self.assertEqual(
                    int(os.environ["VIDU_PACK_STATIC_KV_FRAMES"]), expected
                )
                self.assertEqual(worker.seed, 42 if size == SIZE else 0)
                offline = ViduBackend(Path("."), size=size)
                self.assertEqual((offline.kv_frames, offline.seed), (19, 0))
            for invalid in (4, 11):
                with self.assertRaises(ValueError):
                    configure_studio_kv(model, invalid)
            self.assertEqual(studio_budget(512), 0.825)

    def test_vram_fallback(self):
        for size, target in zip(VIDU_SIZES, [None, SIZE, (512, 704), (512, 704)]):
            with patch.object(server, "video", VideoWorker(VIDU, Path("."), size)):
                self.assertEqual(server.smaller_video_size(), target)
        original = VideoWorker(VIDU, Path("."), (544, 736))
        with (
            patch.object(server, "video", original),
            patch.object(server, "vidu_size", original.size),
            patch.object(server, "busy") as lock,
            patch.object(server, "status"),
            patch.object(server.traceback, "print_exc"),
            patch.object(
                server, "warm_current", side_effect=[VideoOutOfMemory(), None]
            ) as warm,
        ):
            server.warmup("preferred")
            self.assertEqual(warm.call_count, 2)
            warm.assert_called_with("preferred")
            self.assertEqual(server.output_size(), (512, 704))
            lock.release.assert_called_once()

    def test_live_edges(self):
        import torch

        for w, h in VIDU_SIZES:
            finish = FrameFinish((h, w), (w // 2, h // 2), device="cpu")
            first = torch.zeros((1, 3, h, w))
            finish(first)
            current = torch.rand_like(first)
            result = finish(current.clone())
            self.assertTrue(torch.equal(result[:, :, :100], current[:, :, :100]))
            self.assertTrue(torch.equal(result[:, :, -100:], current[:, :, -100:]))
            self.assertTrue(torch.equal(result[:, :, :, :40], current[:, :, :, :40]))
            self.assertTrue(torch.equal(result[:, :, :, -40:], current[:, :, :, -40:]))
            self.assertFalse(torch.equal(result, current))


if __name__ == "__main__":
    unittest.main()
