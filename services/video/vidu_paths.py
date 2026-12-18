"""Shared paths for deployment and inference."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def model_root():
    default = ROOT / "models/vidu-s3"
    legacy = Path("C:/ComfyUI_Data/models/vidu-s3")
    if not default.exists() and (legacy / "loccraft").is_dir():
        default = legacy
    return Path(os.getenv("VIDU_S3_MODEL_ROOT", default)).resolve()


def source_root():
    return Path(os.getenv("VIDU_S3_VIDU_ROOT", ROOT / "runtime/Vidu-S3")).resolve()
