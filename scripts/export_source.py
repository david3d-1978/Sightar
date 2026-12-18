"""Build a code-only tree from Sightar without copying repository history."""
import argparse
import ast
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
RULES = re.compile(
    r"(?:\.gitignore|README\.md|(?:setup_sightar|start_sightar|start_avatar)\.bat"
    r"|scripts/(?:vidu|qwen(?:-source|-bin|-official)?)\.(?:patch|lock|txt|edits)"
    r"|README\.zh-CN\.md|LICENSE|NOTICE|THIRD_PARTY_NOTICES\.md|licenses/[A-Za-z0-9_.-]+"
    r"|refs/\w+__config\.json|docs/[\w.-]+\.md"
    r"|(?:apps|services|storage|realita_nvfp4|scripts)/(?:[\w-]+/)*(?:LICENSE|[\w-]+\.(?:py|js|cjs|html|css|sh))"
    r"|experiments/(?:\w+\.py|README\.md|[a-z][a-z0-9-]*/(?:README\.md|docs/[\w.-]+\.md|(?:scripts|tests)/[\w-]+\.(?:py|sh|cjs))))"
)
SECRET = re.compile(rb"(?:hf_|ghp_|sk-)[A-Za-z0-9_-]{24,}|-----BEGIN (?:\w+ )?PRIVATE KEY-----")


def sources():
    top = subprocess.check_output(["git", "rev-parse", "--show-toplevel"], cwd=ROOT).decode().strip()
    if Path(top).resolve() != ROOT:
        raise SystemExit("Initialize this source tree as its own Git repository first")
    paths = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=ROOT
    ).decode("utf8").split("\0")
    for name in sorted(set(paths)):
        path = ROOT / name
        if not RULES.fullmatch(name) or not path.is_file():
            continue
        if path.resolve() != path or path.stat().st_size > 2_000_000:
            raise ValueError(f"Unexpected link or large file: {name}")
        data = path.read_bytes()
        if b"\0" in data or SECRET.search(data):
            raise ValueError(f"Review binary or potential credential: {name}")
        data.decode("utf-8")
        if path.suffix == ".py":
            ast.parse(data, filename=name)
        yield name, data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="New directory under outputs/")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    files = dict(sources())
    for required in (".gitignore", "setup_sightar.bat", "scripts/setup_sightar.py", "apps/gateway/server.py", "services/video/vidu_s3_nvfp4/LICENSE",
                     "services/video/realita_nvfp4/upstream/LICENSE", "experiments/__main__.py",
                     "scripts/vidu.lock", "scripts/vidu.edits", "scripts/vidu.txt",
                     "scripts/qwen_export.py", "scripts/qwen-official.lock",
                     "experiments/qwen3-tts/scripts/rebuild_voice.py", "scripts/setup_qwen.py", "scripts/qwen.lock", "scripts/qwen-source.lock",
                     "scripts/qwen-bin.lock", "scripts/qwen.patch", "scripts/qwen.txt",
                     "docs/release-v0.1.0-beta.md", "scripts/vidu_license.py", "licenses/Vidu-S3-LICENSE", "scripts/setup_vidu.py", "experiments/vidu-s3-nvfp4/scripts/download_avatar_mini.py"):
        if required not in files:
            raise SystemExit(f"Missing {required}")
    if args.list:
        print(*files, sep="\n")
    if args.out:
        target = args.out.resolve()
        if ROOT / "outputs" not in target.parents:
            parser.error("Choose a new directory below outputs/")
        target.mkdir(parents=True, exist_ok=False)
        for name, data in files.items():
            path = target / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(data)
    print(f"{len(files)} source files, {sum(map(len, files.values())):,} bytes")


if __name__ == "__main__":
    main()
