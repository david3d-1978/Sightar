"""In-process video service contract. One serialized worker per GPU."""

from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Callable, Iterable, Protocol

import numpy as np
from PIL.Image import Image

SAMPLE_RATE = 32000
FPS = 24
SIZE = (480, 640)
VIDU_SIZES = (SIZE, (512, 704), (544, 736), (576, 768))
Center = tuple[int, int]
Emit = Callable[[Iterable[np.ndarray], int], None]


class Continuation(Protocol):
    frames: int
    complete: bool

    def extend(self, end: int, hop: int): ...


@dataclass(frozen=True)
class Result:
    frames: int
    vram_gb: float


class VideoBackend(Protocol):
    """Stereo planar float32 PCM in, ordered RGB uint8 frame batches out."""

    name: str
    batch_frames: int
    idle_signature: tuple[str, ...]

    def prepare(self, items: list[tuple[Image, Center]]) -> None: ...
    def is_prepared(self, image: Image) -> bool: ...
    def generate(
        self,
        image: Image,
        pcm: np.ndarray,
        center: Center,
        emit: Emit | None,
        *,
        continuation: Continuation | None = None,
        idle: bool = False,
    ) -> Result: ...
    def warmup(
        self,
        image: Image,
        center: Center,
        pcm: np.ndarray,
        status: Callable[[str], None],
        prepare_idle: Callable[[], None],
    ) -> None: ...


def load_backend(name: str, cache_root: Path) -> VideoBackend:
    """Select from trusted startup config only. Plugins supply module:factory."""
    spec = {
        "realita-nvfp4": "services.video.realita:RealitaBackend",
        "vidu-s3-nvfp4": "services.video.vidu:ViduBackend",
    }.get(name, name)
    module, sep, factory = spec.partition(":")
    if not sep or not module or not factory:
        raise ValueError(
            f"Unknown video backend {name!r}. Use realita-nvfp4, vidu-s3-nvfp4 or module:factory"
        )
    backend = getattr(import_module(module), factory)(cache_root)
    if (
        not all(
            callable(getattr(backend, f, None))
            for f in ("prepare", "generate", "warmup", "is_prepared")
        )
        or not backend.idle_signature
        or not backend.name
        or type(backend.batch_frames) is not int
        or backend.batch_frames < 1
    ):
        raise TypeError(f"Incomplete video backend: {name}")
    return backend
