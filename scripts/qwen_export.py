"""Build the verified Qwen Base variant in disposable, isolated environments."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import zipfile

HERE = Path(__file__).resolve().parent
MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
REV = "fd4b254389122332181a7c3db7f27e918eec64e3"
REPO = "https://github.com/HaujetZhao/Qwen3-TTS-GGUF.git"
NEW = "74feb581bc8cefb835fc608107e857036d7580a1"
OLD = "b580b3b45eda6264f0b11dafb21168ce5d36226a"
ZIP = "https://github.com/ggml-org/llama.cpp/releases/download/b10621/llama-b10621-bin-win-vulkan-x64.zip"
ZIP_SHA = "2672d85bf87c8280d94dee01eb6a86280046878f70a07d786a93637fa9081163"


def run(*cmd, cwd=None, **extra):
    env = os.environ.copy()
    for key in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV"):
        env.pop(key, None)
    env.update(PYTHONUTF8="1", HF_HUB_OFFLINE="1", **extra)
    subprocess.run(cmd, check=True, cwd=cwd, env=env)


def official(cache, source, digest):
    files = json.loads((HERE / "qwen-official.lock").read_text())
    home = Path.home() / ".cache"
    candidates = [
        home / "huggingface/hub/models--Qwen--Qwen3-TTS-12Hz-1.7B-Base/snapshots" / REV,
        home / "modelscope/hub/models/Qwen/Qwen3-TTS-12Hz-1___7B-Base",
        home / "modelscope/hub/models" / MODEL,
    ]
    if source:
        candidates.insert(0, source)
    for name, (size, sha) in files.items():
        target = cache / name
        if target.is_file() and target.stat().st_size == size and digest(target) == sha:
            continue
        if target.exists():
            raise ValueError(
                f"Damaged source cache, move aside before retrying: {target}"
            )
        target.parent.mkdir(parents=True, exist_ok=True)
        for folder in candidates:
            src = folder / name
            if src.is_file() and src.stat().st_size == size and digest(src) == sha:
                print("Reusing", src, flush=True)
                shutil.copyfile(src, target)
                break
        else:
            part = target.with_suffix(target.suffix + ".part")
            if not part.exists() or part.stat().st_size < size:
                run(
                    "curl.exe",
                    "-fL",
                    "--retry",
                    "4",
                    "--continue-at",
                    "-",
                    "-o",
                    part,
                    f"https://huggingface.co/{MODEL}/resolve/{REV}/{name}",
                )
            if part.stat().st_size != size or digest(part) != sha:
                raise ValueError(
                    f"Invalid download, move aside before retrying: {part}"
                )
            part.rename(target)
        if digest(target) != sha:
            raise ValueError(target)


def environment(root, kind):
    folder = root / kind
    py = folder / "Scripts/python.exe"
    if not py.exists():
        run("uv", "venv", "--python", "3.12" if kind == "quant" else "3.14", folder)
    install = ["uv", "pip", "install", "--python", py]
    if kind == "quant":
        run(*install, "onnxruntime==1.23.2", "onnx==1.20.1", "numpy==2.3.5")
    else:
        v, tv, tag = (
            ("2.10.0", "0.25.0", "cpu")
            if kind == "old"
            else ("2.11.0", "0.26.0", "cu130")
        )
        run(
            *install,
            "--no-deps",
            "--index",
            f"https://download.pytorch.org/whl/{tag}",
            f"torch=={v}+{tag}",
            f"torchvision=={tv}+{tag}",
            f"torchaudio=={v}+{tag}",
        )
        run(
            *install,
            *(
                "transformers==4.57.6 accelerate==1.12.0 onnx==1.24.0 "
                "onnxscript==0.7.2 sentencepiece einops gguf==0.19.0 scipy soundfile "
                "onnxruntime==1.32.0 numpy==2.5.5 pillow setuptools<82 sympy networkx "
                "jinja2 regex protobuf tqdm safetensors librosa==1.1.0 sox==1.5.0"
            ).split(),
        )
    run("uv", "pip", "check", "--python", py)
    return py


def export(cache, source, fetch, digest):
    cache.mkdir(parents=True, exist_ok=True)
    raw = cache / "official"
    official(raw, source, digest)
    repo = cache / "repo"
    if not repo.exists():
        run("git", "clone", "--no-checkout", REPO, repo)
    archive = cache / "llama.zip"
    if not archive.exists():
        fetch(ZIP, archive, ZIP_SHA)
    if digest(archive) != ZIP_SHA:
        raise ValueError(archive)
    for kind, rev, stages in [
        ("old", OLD, [11]),
        ("new", NEW, [12, 13, 14, 15, 21, 22, 23, 24, 31, 32, 33, 34, 16]),
    ]:
        py = environment(cache, kind)
        src = cache / (kind + "-src")
        src.mkdir(exist_ok=True)
        pack = cache / (kind + ".zip")
        run("git", "-C", repo, "archive", "--format=zip", "-o", pack, rev)
        with zipfile.ZipFile(pack) as z:
            z.extractall(src)
        with (src / "export_config.py").open("a", encoding="utf8") as f:
            f.write(
                f"\nMODEL_DIR = Path({str(raw)!r})\nEXPORT_DIR = Models.base.dest\n"
            )
        if kind == "new":
            with zipfile.ZipFile(archive) as z:
                z.extractall(src / "qwen3_tts_gguf/inference/bin")
        for stage in stages:
            script = next(src.glob(f"{stage}-*.py"))
            print("Export", script.name, flush=True)
            extra = (
                {"PYTHONPATH": str(src / "qwen3_tts_gguf/export")}
                if stage == 33
                else {}
            )
            run(py, "-u", script, cwd=src, **extra)
    py = environment(cache, "quant")
    output = cache / "built"
    if output.exists():
        raise ValueError(f"Review existing build before rebuilding: {output}")
    run(
        py,
        HERE.parent / "experiments/qwen3-tts/scripts/rebuild_voice.py",
        "--codec",
        cache / "old-src/model-base/qwen3_tts_codec_encoder.fp32.onnx",
        "--components",
        cache / "new-src/model-base",
        "--out",
        output,
    )
    return output
