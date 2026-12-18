"""Install or audit the Windows Sightar Beta stack without starting services."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def run(*cmd):
    subprocess.run(cmd, cwd=ROOT, check=True)


def environment(folder, requirements, verify):
    python = ROOT / folder / "Scripts/python.exe"
    if not verify:
        if not python.exists():
            run("uv", "venv", "--python", "3.14", folder)
        run(python, "-c", "import sys; assert sys.version_info[:2] == (3,14)")
        extra = ["httpx"] if folder == ".venv" else []
        run("uv", "pip", "install", "--python", python, "-r", requirements, *extra)
    run(
        python,
        "-c",
        "import sys; print(sys.executable, sys.version); assert sys.version_info[:2] == (3,14)",
    )
    run("uv", "pip", "check", "--python", python)
    return python


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--verify", action="store_true", help="Only inspect existing installations"
    )
    mode.add_argument(
        "--reuse-qwen", type=Path, help="Copy a supported model-base directory once"
    )
    mode.add_argument(
        "--qwen-official", type=Path, help="Local official Qwen Base source folder"
    )
    mode.add_argument(
        "--qwen-prebuilt",
        action="store_true",
        help="Use the smaller prebuilt installation",
    )
    args = parser.parse_args()
    if sys.platform != "win32":
        parser.error("This Beta installer targets Windows x64")
    consent = []
    if not args.verify:
        from vidu_license import confirm
        consent = ["--accepted-license-sha256", confirm()]
    for tool in ("uv", "git", "curl.exe"):
        if not shutil.which(tool):
            parser.error("Missing " + tool)
    for key in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"):
        os.environ.pop(key, None)
    print(
        f"Workspace {ROOT}, {shutil.disk_usage(ROOT).free / 2**30:.1f} GiB free",
        flush=True,
    )
    check = ["--verify"] if args.verify else []
    reuse = ["--reuse", args.reuse_qwen.resolve()] if args.reuse_qwen else []
    if args.qwen_official:
        reuse = ["--official", args.qwen_official.resolve()]
    elif args.qwen_prebuilt:
        reuse = ["--prebuilt"]
    errors = []

    def step(name, fn):
        print(f"\n--- {name} ---", flush=True)
        start = time.monotonic()
        try:
            fn()
        except (OSError, subprocess.CalledProcessError) as exc:
            errors.append(name)
            print(f"FAIL {name} {exc}", flush=True)
        else:
            print(f"PASS {name} {time.monotonic() - start:.1f}s", flush=True)

    py = ROOT / ".venv/Scripts/python.exe"
    speech = Path(
        os.getenv("SIGHTAR_QWEN_PYTHON", ROOT / ".venv-qwen/Scripts/python.exe")
    ).resolve()
    step(
        "Gateway environment",
        lambda: environment(".venv", "scripts/vidu.txt", args.verify),
    )
    if "SIGHTAR_QWEN_PYTHON" not in os.environ:
        step(
            "Qwen environment",
            lambda: environment(".venv-qwen", "scripts/qwen.txt", args.verify),
        )
    else:
        step(
            "External Qwen environment",
            lambda: run("uv", "pip", "check", "--python", speech),
        )
    step("Vidu S3", lambda: run(py, "scripts/setup_vidu.py", *check, *consent))
    step("Qwen3-TTS", lambda: run(speech, "scripts/setup_qwen.py", *check, *reuse))
    if not args.verify:
        step("Chat installation", lambda: run(py, "scripts/setup_avatar_chat.py"))
    step(
        "SenseVoice, llama.cpp, local voices",
        lambda: run(py, "scripts/setup_avatar_chat.py", "--verify"),
    )
    step(
        "Gateway",
        lambda: run(
            py,
            "-c",
            "from apps.gateway import server; from services import qwen_tts; "
            "assert qwen_tts.available(); "
            "assert all((server.WEB / f).is_file() for f in ('index.html','app.js','chat.js','i18n.js'))",
        ),
    )
    if errors:
        raise SystemExit("Failed checks: " + ", ".join(errors))
    print("Sightar Beta ready. Run start_sightar.bat")


if __name__ == "__main__":
    main()
