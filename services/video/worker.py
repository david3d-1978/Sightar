"""One spawned CUDA owner per gateway, with a bounded shared RGB buffer."""

import hashlib
import multiprocessing as mp
import traceback

import numpy as np

from . import SIZE, VIDU_SIZES

BUILTINS = ("realita-nvfp4", "vidu-s3-nvfp4")
VIDU = "vidu-s3-nvfp4"


class VideoOutOfMemory(RuntimeError):
    """A GPU allocation failed in the video process."""


def frame_shape(size):
    return (24, size[1], size[0], 3)


def _serve(pipe, memory, name, cache_root, size, prompts):
    if name == VIDU:
        from .vidu import ViduBackend

        backend = ViduBackend(cache_root, size=size, studio=True, prompts=prompts)
    else:
        from .realita import RealitaBackend

        backend = RealitaBackend(cache_root, prompts=prompts)
    rgb = np.frombuffer(memory, np.uint8).reshape(frame_shape(size))

    def exchange(*msg):
        pipe.send(msg)
        ok, value = pipe.recv()
        if not ok:
            raise InterruptedError()
        return value

    def emit(batch, n):
        if not 0 < n <= len(rgb):
            raise ValueError("Unexpected RGB batch size")
        if isinstance(batch, np.ndarray):
            rgb[:n] = batch
        else:
            for frame, array in zip(rgb[:n], batch, strict=True):
                frame[:] = array
        exchange("frames", n)

    class Tail:
        def __init__(self, initial):
            self.frames, self.samples, self.complete, self.directions = initial

        def extend(self, end, hop):
            extra, self.frames, self.complete, self.directions = exchange(
                "extend", end, hop
            )
            return extra

    while True:
        try:
            cmd, args = pipe.recv()
        except EOFError:
            return
        if cmd == "close":
            return
        try:
            if cmd == "prepare":
                result = backend.prepare(args)
            elif cmd == "warm":
                result = backend.warmup(
                    *args, lambda msg: pipe.send(("status", msg)), lambda: None
                )
            elif cmd == "run":
                image, pcm, center, initial, idle, performance, timeline = args
                result = backend.generate(
                    image,
                    pcm,
                    center,
                    emit,
                    continuation=Tail(initial) if initial else None,
                    idle=idle,
                    **(
                        {"performance": performance, "timeline": timeline}
                        if name == VIDU
                        else {}
                    ),
                )
            pipe.send(("done", result))
        except InterruptedError:
            pipe.send(("cancelled", None))
        except Exception as exc:
            traceback.print_exc()
            oom = (
                type(exc).__name__ == "OutOfMemoryError"
                or "cuda out of memory" in str(exc).lower()
            )
            pipe.send(("oom" if oom else "failed", traceback.format_exc()))


class VideoWorker:
    """Called serially by the gateway's GPU executor. No CUDA in the web process."""

    def __init__(self, name, cache_root, size=SIZE, *, prompts=None):
        from .realita import RealitaBackend
        from .vidu import ViduBackend

        cls = {"realita-nvfp4": RealitaBackend, "vidu-s3-nvfp4": ViduBackend}[name]
        if size not in (VIDU_SIZES if name == VIDU else (SIZE,)):
            raise ValueError("Unsupported video output size")
        self.prompts = prompts or {}
        self.size = size
        self.name = name
        self.cache_root = cache_root
        self.idle_signature = (
            (
                self.prompts.get("idle", cls.idle_signature[0]),
                self.prompts.get("idle_motion", cls.idle_signature[1]),
                cls.idle_signature[2],
            )
            if name != VIDU
            else cls(
                cache_root, size=size, studio=True, prompts=self.prompts
            ).idle_signature
        )
        self.batch_frames = cls.batch_frames
        self.process = None
        self.prepared = set()

    def _start(self):
        ctx = mp.get_context("spawn")
        self.pipe, peer = ctx.Pipe()
        self.memory = ctx.RawArray("B", int(np.prod(frame_shape(self.size))))
        self.process = ctx.Process(
            target=_serve,
            args=(
                peer,
                self.memory,
                self.name,
                self.cache_root,
                self.size,
                self.prompts,
            ),
            daemon=True,
        )
        self.process.start()
        peer.close()

    def alive(self):
        return self.process is not None and self.process.is_alive()

    def close(self):
        if self.process is None:
            return
        try:
            self.pipe.send(("close", None))
        except OSError:
            pass
        self.pipe.close()
        self.process.join(5)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join()
        self.process.close()
        self.process = self.memory = None
        self.prepared.clear()

    def _call(self, cmd, args, status=None, emit=None, tail=None):
        if self.process is None:
            self._start()
        self.pipe.send((cmd, args))
        failure = None
        while True:
            event, *values = self.pipe.recv()
            if event == "done":
                return values[0]
            if event == "oom":
                raise VideoOutOfMemory(values[0])
            if event == "failed":
                raise RuntimeError(values[0])
            if event == "cancelled":
                raise failure or InterruptedError()
            if event == "status":
                status(*values)
                continue
            try:
                reply = None
                if event == "frames" and emit:
                    n = values[0]
                    # JPEG encoding continues asynchronously after acknowledgement.
                    emit(
                        np.frombuffer(self.memory, np.uint8)
                        .reshape(frame_shape(self.size))[:n]
                        .copy(),
                        n,
                    )
                elif event == "extend":
                    reply = (
                        tail.extend(*values),
                        tail.frames,
                        tail.complete,
                        getattr(tail, "directions", {}),
                    )
            except Exception as exc:
                failure = exc
                self.pipe.send((False, None))
            else:
                self.pipe.send((True, reply))

    def is_prepared(self, image):
        return hashlib.sha256(image.tobytes()).digest() in self.prepared

    def prepare(self, items):
        self._call("prepare", items)
        self.prepared.update(
            hashlib.sha256(image.tobytes()).digest() for image, _ in items
        )

    def warmup(self, image, center, pcm, status, prepare_idle):
        self._call("warm", (image, center, pcm), status=status)
        status("准备待机画面")
        prepare_idle()

    def generate(
        self,
        image,
        pcm,
        center,
        emit,
        *,
        continuation=None,
        idle=False,
        performance="speech",
        timeline=None,
    ):
        initial = (
            (
                continuation.frames,
                continuation.samples,
                continuation.complete,
                getattr(continuation, "directions", {}),
            )
            if continuation
            else None
        )
        return self._call(
            "run",
            (image, pcm, center, initial, idle, performance, timeline),
            emit=emit,
            tail=continuation,
        )
