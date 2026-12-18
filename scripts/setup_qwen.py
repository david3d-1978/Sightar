"""Install the independent Qwen speech worker. Run in .venv-qwen."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile

HERE = Path(__file__).resolve().parent
REV = "b580b3b45eda6264f0b11dafb21168ce5d36226a"
HUB = "https://huggingface.co/Solidaxel/Qwen3-TTS-GGUF/resolve/9225eef0babc8dbd2a01ceb7347714385e9f2897/"
DLL = "https://github.com/ggml-org/llama.cpp/releases/download/b8330/llama-b8330-bin-win-vulkan-x64.zip"
ZIP_HASH = "fd35122799035bbf168404f9d7d9eeab4178e3793ee0031654015dd26ce166b2"


def manifest(name):
    return json.loads((HERE / (name + ".lock")).read_text())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(url, target, expected, local=None):
    target.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        if local:
            shutil.copyfile(local, tmp)
        else:
            print("Downloading", target.name, flush=True)
            with urllib.request.urlopen(url, timeout=120) as src, tmp.open("wb") as out:
                shutil.copyfileobj(src, out)
        if digest(tmp) != expected:
            raise ValueError(f"SHA256 mismatch: {target.name}")
        tmp.rename(target)
    finally:
        tmp.unlink(missing_ok=True)


def provision(root, verify, reuse, source=None, prebuilt=False):
    source_files = manifest("qwen-source")
    native = manifest("qwen-bin")
    models = manifest("qwen")
    lib = root / "qwen3_tts_gguf/inference/bin"
    with tempfile.TemporaryDirectory() as temp:
        tmp = Path(temp)
        checkout = tmp / "src"
        for name, expected in source_files.items():
            path = root / name
            if not path.exists() and not verify:
                if not checkout.exists():
                    subprocess.check_call(
                        [
                            "git",
                            "clone",
                            "--no-checkout",
                            "https://github.com/HaujetZhao/Qwen3-TTS-GGUF.git",
                            str(checkout),
                        ]
                    )
                    git = ["git", "-C", str(checkout), "-c", "core.autocrlf=false"]
                    subprocess.check_call(
                        git + ["checkout", REV, "--", "qwen3_tts_gguf"]
                    )
                    subprocess.check_call(
                        git + ["apply", "--whitespace=nowarn", str(HERE / "qwen.patch")]
                    )
                data = (checkout / name).read_bytes().replace(b"\r\n", b"\n")
                if hashlib.sha256(data).hexdigest() != expected:
                    raise ValueError(name)
                path.parent.mkdir(exist_ok=True, parents=True)
                path.write_bytes(data)
            if not path.is_file() or digest(path) != expected:
                raise SystemExit(f"Missing or modified source: {path}")
        archive = tmp / "llama.zip"
        for name, expected in native.items():
            path = lib / name
            if not path.exists() and not verify:
                if not archive.exists():
                    fetch(DLL, archive, ZIP_HASH)
                with zipfile.ZipFile(archive) as z:
                    data = z.read(next(n for n in z.namelist() if Path(n).name == name))
                if hashlib.sha256(data).hexdigest() != expected:
                    raise ValueError(name)
                lib.mkdir(exist_ok=True)
                path.write_bytes(data)
            if not path.is_file() or digest(path) != expected:
                raise SystemExit(f"Missing or modified DLL: {path}")
    from qwen_export import export

    allowed = {0, 1, 2, 3}
    pending = []
    for name, hashes in models.items():
        target = root / "model-base" / name
        path = target if target.exists() else (reuse / name if reuse else None)
        if path is None or not path.is_file():
            if verify or reuse:
                raise SystemExit(f"Missing model: {name}")
        else:
            h = digest(path)
            allowed &= {i for i, value in enumerate(hashes) if h == value}
            if not allowed:
                raise SystemExit(f"Unrecognized or mixed model set: {name}")
        if not target.exists():
            pending.append((name, target, path))
    missing = any(not local for _, _, local in pending)
    if missing and not prebuilt and 3 in allowed:
        cache = root.parent / "qwen-build"
        built = cache / "built"
        if not built.exists():
            built = export(cache, source, fetch, digest)
        return provision(root, False, built)
    for name, target, local in pending:
        if not local and 0 not in allowed and len(set(models[name])) > 1:
            raise SystemExit(
                "Incomplete local variant. Supply --reuse with its model-base directory."
            )
        fetch(HUB + name, target, models[name][min(allowed)], local)
    print(
        "Verified",
        root,
        ("public", "local", "reproduced", "official-export")[min(allowed)],
        len(models),
        "model files",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(os.getenv("SIGHTAR_QWEN_ROOT", HERE.parent / "runtime/qwen")),
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--reuse", type=Path, help="Copy a verified model-base directory once"
    )
    group.add_argument("--verify", action="store_true", help="Offline checks only")
    group.add_argument(
        "--official", type=Path, help="Local official 1.7B Base checkpoint"
    )
    group.add_argument(
        "--prebuilt", action="store_true", help="Use Solidaxel for a new installation"
    )
    args = parser.parse_args()
    root = args.root.resolve()
    provision(root, args.verify, args.reuse, args.official, args.prebuilt)
    os.chdir(root)
    sys.path.insert(0, str(root))
    import onnxruntime as ort
    from tokenizers import Tokenizer
    from qwen3_tts_gguf.inference import llama

    Tokenizer.from_file("model-base/tokenizer.json").encode("hello")
    llama.init_llama_lib()
    print(sys.executable, ort.get_available_providers(), "llama.cpp OK")


if __name__ == "__main__":
    main()
