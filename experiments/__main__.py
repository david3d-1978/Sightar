"""List and run reproducible, isolated engine experiments."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import uuid

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
SLUG = re.compile(r"[a-z][a-z0-9]*(?:-[a-z0-9]+)*")


def entries(engine):
    return {p.stem: p for name in ("scripts", "tests")
            for p in sorted((engine / name).glob("*.py"))
            if not p.name.startswith("_") and p.resolve().is_relative_to(engine)}


def git(*args):
    try:
        return subprocess.check_output(["git", *args], cwd=ROOT, stderr=subprocess.DEVNULL,
                                       encoding="utf8", errors="replace").strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def run(engine, script, args):
    now = datetime.now(timezone.utc)
    out = engine / "runs" / f"{now:%Y%m%dT%H%M%SZ}-{script.stem}-{uuid.uuid4().hex[:8]}"
    out.mkdir(parents=True)
    paths = [engine, engine / "scripts", ROOT, ROOT / "services/video"]
    pythonpath = os.pathsep.join([str(p) for p in paths] + list(filter(None, [os.getenv("PYTHONPATH")])))
    env = dict(os.environ, SIGHTAR_RUN_DIR=str(out), PYTHONPATH=pythonpath, PYTHONIOENCODING="utf-8")
    if "SIGHTAR_ARTIFACTS" in env:
        artifacts = Path(env["SIGHTAR_ARTIFACTS"]).resolve(strict=True)
        if not artifacts.is_dir() or not any(artifacts.is_relative_to(engine / name)
                                             for name in ("outputs", "runs")):
            raise ValueError("Choose an existing artifact directory within this engine")
        env["SIGHTAR_RUN_DIR"] = str(artifacts)
    record = dict(artifacts=env["SIGHTAR_RUN_DIR"], engine=engine.name, script=script.relative_to(engine).as_posix(), args=args,
                  start=now.isoformat(), python=sys.version, revision=git("rev-parse", "HEAD"),
                  dirty=bool(git("status", "--porcelain")), status="running")
    manifest = out / "manifest.json"

    def save():
        temp = manifest.with_suffix(".tmp")
        temp.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf8")
        temp.replace(manifest)

    print(out, flush=True)
    save()
    start = time.monotonic()
    code = 1
    try:
        with (out / "console.log").open("w", encoding="utf8") as log, subprocess.Popen(
            [sys.executable, "-u", str(script), *args], cwd=ROOT, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            encoding="utf8", errors="replace"
        ) as child:
            try:
                for line in child.stdout:
                    log.write(line)
                    log.flush()
                    print(line, end="", flush=True)
                code = child.wait()
            finally:
                if child.poll() is None:
                    child.terminate()
    except KeyboardInterrupt:
        code = 130
    finally:
        record.update(status="ok" if code == 0 else "failed", exit_code=code,
                      elapsed_s=round(time.monotonic() - start, 3))
        save()
    return code


def main():
    engines = {d.name: d for d in sorted(BASE.iterdir()) if SLUG.fullmatch(d.name)
               and not d.is_symlink() and (d / "scripts").is_dir()}
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("list")
    init = sub.add_parser("init")
    init.add_argument("name")
    launch = sub.add_parser("run")
    launch.add_argument("name", choices=engines)
    launch.add_argument("script")
    launch.add_argument("args", nargs=argparse.REMAINDER)
    ns = parser.parse_args()
    if ns.action == "list":
        for name, engine in engines.items():
            print(name, *entries(engine))
    elif ns.action == "init":
        if not SLUG.fullmatch(ns.name) or (BASE / ns.name).exists():
            parser.error("Expected a new lower-case engine slug")
        engine = BASE / ns.name
        engine.mkdir()
        for folder in ("scripts", "tests", "docs", "local", "history", "outputs", "runs"):
            (engine / folder).mkdir()
        (engine / "README.md").write_text(f"# {ns.name}\\n", encoding="utf8")
        (engine / "scripts/__init__.py").touch()
    else:
        engine = engines[ns.name]
        script = entries(engine).get(ns.script.removesuffix(".py"))
        if not script:
            parser.error("Unknown script. See python -m experiments list")
        return run(engine, script, ns.args)


if __name__ == "__main__":
    sys.exit(main())
