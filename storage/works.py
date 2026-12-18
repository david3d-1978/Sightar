"""Local studio archive. Publish only finalized MP4s, independently of live playback."""

from fractions import Fraction
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import time
import traceback
import uuid

import numpy as np
from PIL import Image
from websockets.datastructures import Headers
from websockets.http11 import Response

ROOT = Path(__file__).resolve().parents[1] / "data" / "works"
RATE = 32000
FPS = 24
ID = r"[a-f0-9]{32}"


class Archive:
    def __init__(self, info, pcm, *, output=None):
        self.output = output
        self.info = info
        self.pcm = pcm
        self.key = uuid.uuid4().hex
        self.temp = self.container = None
        self.failed = False
        self.frames = self.samples = 0

    def _open(self, rgb):
        import av

        self.av = av
        root = self.output.parent if self.output else ROOT
        root.mkdir(parents=True, exist_ok=True)
        self.temp = TemporaryDirectory(dir=root, prefix=".pending-")
        self.folder = Path(self.temp.name)
        cover = Image.fromarray(rgb)
        cover.thumbnail((300, 400))
        cover.save(self.folder / "cover.jpg", quality=90)
        self.container = av.open(str(self.folder / "video.mp4"), "w")
        v = self.container.add_stream(
            "libx264", rate=FPS, options={"preset": "veryfast", "crf": "16"}
        )
        v.width, v.height, v.pix_fmt = rgb.shape[1], rgb.shape[0], "yuv420p"
        v.thread_count = 2
        v.gop_size = FPS
        self.video = v
        self.audio = self.container.add_stream("aac", rate=RATE)
        self.audio.layout = "stereo"
        self.audio.bit_rate = 160000

    def _encode(self, stream, frame):
        for packet in stream.encode(frame):
            self.container.mux(packet)

    def _audio_until(self, limit):
        while self.samples < limit:
            end = min(self.samples + 1024, limit)
            frame = self.av.AudioFrame.from_ndarray(
                np.ascontiguousarray(self.pcm[:, self.samples : end]),
                format="fltp",
                layout="stereo",
            )
            frame.pts, frame.sample_rate = self.samples, RATE
            frame.time_base = Fraction(1, RATE)
            self._encode(self.audio, frame)
            self.samples = end

    def append(self, rgb):
        if self.failed:
            return
        try:
            if not self.container:
                self._open(rgb)
            frame = self.av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.pts = self.frames
            frame.time_base = Fraction(1, FPS)
            self._encode(self.video, frame)
            self.frames += 1
            self._audio_until(
                min(self.pcm.shape[1], self.frames * RATE // FPS // 1024 * 1024)
            )
        except Exception:
            traceback.print_exc()
            self.failed = True

    def publish(self):
        if self.failed or self.frames != (self.pcm.shape[1] * FPS + RATE - 1) // RATE:
            return None
        try:
            self._audio_until(self.pcm.shape[1])
            self._encode(self.video, None)
            self._encode(self.audio, None)
            self.container.close()
            self.container = None
            if self.output:
                # Exclusive creation keeps an existing export intact on concurrent jobs.
                os.link(self.folder / "video.mp4", self.output)
                return self.output
            meta = dict(
                id=self.key,
                avatar=str(self.info.get("avatar", ""))[:80],
                title=str(self.info.get("title", ""))[:160],
                created=int(time.time() * 1000),
                duration=self.samples / RATE,
                size=(self.folder / "video.mp4").stat().st_size,
            )
            (self.folder / "info.json").write_text(
                json.dumps(meta, ensure_ascii=False), encoding="utf8"
            )
            self.folder.rename(ROOT / self.key)
            return self.key
        except Exception:
            traceback.print_exc()
            return None

    def close(self):
        try:
            if self.container:
                self.container.close()
        finally:
            if self.temp:
                self.temp.cleanup()


def listing():
    items = []
    for file in ROOT.glob("*/info.json"):
        if not re.fullmatch(ID, file.parent.name):
            continue
        try:
            item = json.loads(file.read_text(encoding="utf8"))
            if item["id"] == file.parent.name and (file.parent / "video.mp4").is_file():
                items.append(item)
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return sorted(items, key=lambda i: i["created"], reverse=True)


def remove(ws):
    key = ws.recv(timeout=15)
    if not isinstance(key, str) or not re.fullmatch(ID, key):
        ws.send("invalid")
        return
    folder = ROOT / key
    try:
        if folder.is_symlink() or folder.is_junction():
            raise ValueError()
        (folder / "video.mp4").unlink()
        for name in ("cover.jpg", "info.json"):
            (folder / name).unlink(missing_ok=True)
        folder.rmdir()
    except (OSError, ValueError):
        ws.send("failed")
        return
    ws.send("ok")


def media(req):
    match = re.fullmatch(r"/work/(" + ID + r")/(cover\.jpg|video\.mp4)", req.path)
    if not match:
        return None
    key, name = match.groups()
    try:
        stream = (ROOT / key / name).open("rb")
    except OSError:
        return None
    with stream:
        size = os.fstat(stream.fileno()).st_size
        headers = Headers(
            {
                "Content-Type": "video/mp4" if name.endswith("mp4") else "image/jpeg",
                "Cache-Control": "no-store",
                "Connection": "close",
                "Accept-Ranges": "bytes",
                "Cross-Origin-Resource-Policy": "same-origin",
            }
        )
        start, end = 0, size - 1
        ranges = req.headers.get_all("Range")
        if ranges:
            m = re.fullmatch(r"bytes=([0-9]{0,18})-([0-9]{0,18})", ranges[0])
            if m and m[1]:
                start = int(m[1])
                end = min(end, int(m[2]) if m[2] else end, start + 2**21 - 1)
            elif m and m[2]:
                start = max(0, size - int(m[2]))
            else:
                start = size
            if start > end:
                headers["Content-Range"] = f"bytes */{size}"
                headers["Content-Length"] = "0"
                return Response(416, "Range Not Satisfiable", headers, b"")
            headers["Content-Range"] = f"bytes {start}-{end}/{size}"
        stream.seek(start)
        body = stream.read(end - start + 1)
        headers["Content-Length"] = str(len(body))
        return Response(
            206 if ranges else 200, "Partial Content" if ranges else "OK", headers, body
        )
