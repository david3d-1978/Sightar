"""Install optional CPU chat models under checkpoints/chat on Windows py314."""

import argparse
import shutil
import hashlib
from pathlib import Path
import subprocess
import sys
import tarfile
import zipfile

ROOT = Path(__file__).resolve().parents[1] / "checkpoints/chat"
ASR = "https://huggingface.co/locraftapp/vidu-s3-avatar-mini-int4/resolve/30d223fc2caafceb1785193a38465d8ca0ea8bad/asr/sensevoice-small-int8/"
ASR_FALLBACK = "https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main/"
FILES = {
    "model.int8.onnx": (
        ASR + "model.int8.onnx",
        "c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51",
    ),
    "tokens.txt": (
        ASR + "tokens.txt",
        "f449eb28dc567533d7fa59be34e2abca8784f771850c78a47fb731a31429a1dc",
    ),
    "voice.tar.bz2": (
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-zh_CN-huayan-medium.tar.bz2",
        "dbdfec42b91d9cee31cce9ff4b3e9c305eb6fbf60546d071f7e46273554cce6b",
    ),
    "llama.zip": (
        "https://github.com/ggml-org/llama.cpp/releases/download/b13413/llama-b13413-bin-win-cpu-x64.zip",
        "45d96dc05c6401bf543b2434da79616cd6bd4bfc51f573853abae9520df5641c",
    ),
    "vulkan.zip": (
        "https://github.com/ggml-org/llama.cpp/releases/download/b13413/llama-b13413-bin-win-vulkan-x64.zip",
        "0589eba026e63050fb002850e841696dae23fc83a18f3f1f5596470d373217fd",
    ),
    "qwen.gguf": (
        "https://huggingface.co/Qwen/Qwen3-1.7B-GGUF/resolve/main/Qwen3-1.7B-Q8_0.gguf",
        "061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a",
    ),
}


ZIPVOICE = "sherpa-onnx-zipvoice-distill-int8-zh-en-emilia"
FILES["vocos_24khz.onnx"] = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/vocoder-models/vocos_24khz.onnx",
    "bcb3b970e384161c4d634f0bb9e999ff1c471b34c9bc0b1049a5014065ed3cc0",
)
VOICES = {
    ZIPVOICE: "77219c8b40f4ee8d73a7f902305ff6c1128ef9b54461c41b4ca6ed890b6c2803",
    "vits-piper-zh_CN-xiao_ya-medium": "9396a3dffbb95b037acaa18094500f58d0db9a7c4f2689554e2539717cf0db65",
    "vits-piper-zh_CN-chaowen-medium": "1b69bdcf10bb6331c7f8a7591940febeb175c6bb86caa3802d96531f8e4ad211",
    "vits-melo-tts-zh_en": "e58351ed7149f290a54534538badd4077cdbe6fddc964b24d0bee870415d1514",
}
for folder, checksum in VOICES.items():
    archive = folder + ".tar.bz2"
    FILES[archive] = (
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/" + archive,
        checksum,
    )


def verify(path, digest):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"Unexpected SHA-256 for {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    check = parser.parse_args().verify
    if not check:
        ROOT.mkdir(exist_ok=True, parents=True)
    for name, (url, digest) in FILES.items():
        print(name, flush=True)
        path = ROOT / name
        if check or path.exists():
            verify(path, digest)
        else:
            tmp = path.with_name(name + ".part")
            sources = [url]
            if url.startswith(ASR):
                sources.append(ASR_FALLBACK + name)
            for source in sources:
                try:
                    subprocess.run(
                        ["curl.exe", "-fL", "--retry", "3", source, "-o", str(tmp)], check=True
                    )
                    verify(tmp, digest)
                    break
                except (subprocess.CalledProcessError, ValueError):
                    if source == sources[-1]:
                        raise
            tmp.replace(path)

    if check:
        sys.path.insert(0, str(ROOT.parents[1]))
        from services import asr, tts
        for folder in ("llama", "llama-vk"):
            subprocess.run([ROOT / folder / "llama-server.exe", "--version"], check=True, timeout=30)
        if not tts.clone_available() or not all(tts.available(k) for k in tts.LABELS):
            raise SystemExit("Incomplete chat voices")
        asr.warmup()
        tts.warmup()
        print("ASR and default TTS loaded")
    if not check and not (ROOT / "llama-vk/llama-server.exe").exists():
        with zipfile.ZipFile(ROOT / "vulkan.zip") as f:
            f.extractall(ROOT / "llama-vk")
    if not check and not (ROOT / "llama/llama-server.exe").exists():
        with zipfile.ZipFile(ROOT / "llama.zip") as f:
            f.extractall(ROOT / "llama")
    if not check and not (ROOT / "vits-piper-zh_CN-huayan-medium/zh_CN-huayan-medium.onnx").exists():
        with tarfile.open(ROOT / "voice.tar.bz2") as f:
            f.extractall(ROOT, filter="data")
    for folder in VOICES:
        model = (
            folder.removeprefix("vits-piper-") + ".onnx"
            if "piper" in folder
            else "model.onnx"
        )
        if folder == ZIPVOICE:
            model = "decoder.int8.onnx"
        if not check and not (ROOT / folder / model).exists():
            with tarfile.open(ROOT / (folder + ".tar.bz2")) as f:
                f.extractall(ROOT, filter="data")
    packages = ROOT / "packages"
    if not check and not all((packages / p).exists() for p in ["sherpa_onnx", "soxr"]):
        subprocess.run(
            [
                *(["uv", "pip", "install", "--python", sys.executable]
                  if shutil.which("uv") else [sys.executable, "-m", "pip", "install"]),
                "--only-binary=:all:",
                "--no-deps",
                "--target",
                str(packages),
                "sherpa-onnx==1.13.8",
                "sherpa-onnx-core==1.13.8",
                "soxr==1.2.0",
            ],
            check=True,
        )
    sys.path.insert(0, str(packages))
    import sherpa_onnx
    import soxr
    import httpx

    print("Ready:", sherpa_onnx.__version__, soxr.__version__, httpx.__version__)


if __name__ == "__main__":
    main()
