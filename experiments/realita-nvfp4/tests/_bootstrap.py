"""Resolve the repository, sibling scripts and local experiment output."""
import os
from pathlib import Path
import sys

ENGINE = Path(__file__).resolve().parents[1]
ROOT = ENGINE.parents[1]
sys.path[:0] = [str(ROOT), str(ENGINE / "scripts")]
OUTPUTS = Path(os.environ.get("SIGHTAR_RUN_DIR", ENGINE / "outputs"))
OUTPUTS.mkdir(parents=True, exist_ok=True)
