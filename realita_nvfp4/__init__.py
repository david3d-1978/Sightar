"""Compatibility namespace for existing engine clients and benchmarks."""
from pathlib import Path

__path__ = [str(Path(__file__).resolve().parents[1] / "services/video/realita_nvfp4")]
