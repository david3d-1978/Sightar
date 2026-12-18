"""Provision the pinned Vidu runtime. Run from the Sightar checkout."""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from services.video.vidu_paths import model_root, source_root

REV = "8bbc0e7fa769264212d85b4ab2eb1d3572b6bf85"
PLAN = ROOT / "scripts/vidu.edits"
LEGACY = "e618dc87d7200a20dd7ccf005d491f10cd8bcd5dba6aa3e4b8b50e0c1a355f27"


def adapt(src, readonly):
    """Apply Sightar changes locally, after validating every input and output."""
    writes = {}
    for name, (before, after, edits) in json.loads(
        PLAN.read_text(encoding="utf8")
    ).items():
        path = (src / name).resolve()
        if src.resolve() not in path.parents:
            raise ValueError(name)
        original = path.read_text(encoding="utf8")
        digest = hashlib.sha256(original.encode()).hexdigest()
        if digest == after:
            continue
        if readonly or digest != before:
            raise SystemExit(f"Unexpected Vidu source or missing adaptation: {path}")
        lines = original.splitlines(True)
        output = lines.copy()
        # Half-open ranges index the pinned checkout. A string adds a new
        # line. A list reuses a local line, with optional slice substitutions.
        for start, end, replacements in reversed(edits):
            block = []
            for item in replacements:
                if isinstance(item, str):
                    text = item
                else:
                    index, spaces, *parts = item
                    local = lines[index].strip()
                    body = (
                        "".join(
                            part if isinstance(part, str) else local[slice(*part)]
                            for part in parts
                        )
                        if parts
                        else local
                    )
                    text = " " * spaces + body
                block.append(text + "\n")
            output[start:end] = block
        result = "".join(output)
        if hashlib.sha256(result.encode()).hexdigest() != after:
            raise ValueError(f"Adaptation mismatch: {name}")
        compile(result, name, "exec")
        writes[path] = result
    for path, result in writes.items():
        path.write_bytes(result.encode())


def upstream(check):
    src = source_root()
    git = ["git", "-C", str(src)]
    if not src.exists() and not check:
        src.parent.mkdir(parents=True, exist_ok=True)
        subprocess.check_call(
            [
                "git",
                "clone",
                "--no-checkout",
                "https://github.com/shengshu-ai/Vidu-S3.git",
                str(src),
            ]
        )
        subprocess.check_call(git + ["checkout", "--detach", REV])
    if (
        not (src / ".git").exists()
        or subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip()
        != REV
    ):
        raise SystemExit(f"Expected Vidu-S3 {REV} in {src}")
    adapt(src, check or bool(os.getenv("VIDU_S3_VIDU_ROOT")))
    print("Vidu-S3", REV, src)


def models(root, check):
    script = ROOT / "experiments/vidu-s3-nvfp4/scripts/download_avatar_mini.py"
    spec = importlib.util.spec_from_file_location("avatar_download", script)
    dl = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = dl
    spec.loader.exec_module(dl)
    manifest = json.loads(PLAN.with_suffix(".lock").read_text())
    print("Model directory", root, flush=True)
    errors = []
    for name, (url, size, digest) in manifest.items():
        path = root / name
        if name.endswith("int4/chat_template.jinja") and not path.exists():
            continue  # plain tokenizer calls only
        if name.endswith("int4/config.json") and path.is_file():
            if hashlib.sha256(path.read_bytes()).hexdigest() == LEGACY:
                continue
        remote = dl.RemoteFile(
            "https://huggingface.co/" + url, size, digest, len(digest) == 40
        )
        if check or path.exists():
            if not remote.matches(path):
                errors.append(str(path))
        else:
            dl.download(remote, path)
    if errors:
        raise SystemExit(
            "Missing or invalid files (existing files preserved): " + repr(errors)
        )
    print("Vidu model checksums OK")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify", action="store_true", help="Offline, no installation"
    )
    parser.add_argument("--model-root", type=Path, default=model_root())
    parser.add_argument("--accepted-license-sha256", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not args.verify:
        from vidu_license import confirm

        confirm(args.accepted_license_sha256)
    import torch
    import torchaudio, torchvision, sageattention, triton, transformers, av, soundfile, websockets

    print(
        sys.executable,
        torch.__version__,
        torch.version.cuda,
        torch.cuda.get_device_name(),
    )
    if torch.cuda.get_device_capability() != (12, 0):
        raise SystemExit("This Windows NVFP4 build targets SM120")
    upstream(args.verify)
    models(args.model_root.resolve(), args.verify)


if __name__ == "__main__":
    main()
