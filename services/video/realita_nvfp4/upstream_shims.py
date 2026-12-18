"""Pydantic-free shims for vendored upstream logic (single-GPU, no dist)."""
from dataclasses import dataclass


@dataclass(frozen=True)
class AttentionConfig:
    """Matches configs/inference.yaml upstream defaults (strictly validated
    upstream; here plain values)."""
    chunk_size: int = 5
    sink_chunk_num: int = 1
    latest_chunk_num: int = 2
    audio_latest_chunk_num: int = 7
    media_rope_max_chunk_offset: int = 7
    sink_text_condition: bool = True
    sink_ref_condition: bool = True
    motion_prompt_origin: int = 20480
    media_origin: int = 30000


class H3Task:
    """StrEnum upstream; plain constants suffice here."""
    refa2va = 'refa2va'
    refa2v = 'refa2v'
    ref2va = 'ref2va'
    ref2v = 'ref2v'

    def __init__(self, value):
        if value not in (self.refa2va, self.refa2v, self.ref2va, self.ref2v):
            raise ValueError(f'unknown task {value}')
        self.value = value

    def __eq__(self, other):
        if isinstance(other, H3Task):
            return self.value == other.value
        return self.value == other

    def __hash__(self):
        return hash(self.value)

    def __repr__(self):
        return f'H3Task.{self.value}'


@dataclass(frozen=True)
class InferenceConfig:
    """Subset of upstream InferenceConfig actually consumed by pipeline."""
    attention: AttentionConfig = None
    num_inference_steps: int = 4

    def __post_init__(self):
        if self.attention is None:
            object.__setattr__(self, 'attention', AttentionConfig())


class _Runtime:
    """Single-process stand-in for distributed.runtime.RUNTIME."""
    is_main = True
    world_size = 1
    group = None


RUNTIME = _Runtime()
