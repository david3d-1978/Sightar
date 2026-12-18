"""Local engine prompt overrides. Keep built-in defaults in the adapters."""

from contextlib import closing
import hashlib
import json
import sqlite3

from services.video.realita import PROMPT, MOTION, IDLE_PROMPT, IDLE_MOTION
from services.video.vidu import STUDIO_PROMPT, STUDIO_IDLE, EXPRESSIVE, SINGING
from . import profiles

DEFAULTS = {
    "vidu-s3-nvfp4": dict(
        speech=STUDIO_PROMPT, expressive=EXPRESSIVE, singing=SINGING, idle=STUDIO_IDLE
    ),
    "realita-nvfp4": dict(
        speech=PROMPT, motion=MOTION, idle=IDLE_PROMPT, idle_motion=IDLE_MOTION
    ),
}
LIMITS = {"vidu-s3-nvfp4": 1024, "realita-nvfp4": 4096}


class Conflict(Exception):
    pass


def _snapshot(db, engine):
    defaults = DEFAULTS[engine]
    row = None
    if db is not None:
        row = db.execute(
            "SELECT overrides FROM video_prompts WHERE engine=?", (engine,)
        ).fetchone()
    overrides = json.loads(row[0]) if row else {}
    values = {k: overrides.get(k, v) for k, v in defaults.items()}
    revision = hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()
    return dict(
        defaults=defaults, values=values, revision=revision, limit=LIMITS[engine]
    )


def initialize():
    with closing(sqlite3.connect(profiles.DB)) as db, db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS video_prompts(engine TEXT PRIMARY KEY, overrides TEXT NOT NULL)"
        )


def read():
    # Direct workers and offline tests may open a library predating the gateway migration.
    if not profiles.DB.exists():
        return {name: _snapshot(None, name) for name in DEFAULTS}
    with closing(sqlite3.connect(profiles.DB)) as db:
        ready = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='video_prompts'"
        ).fetchone()
        return {name: _snapshot(db if ready else None, name) for name in DEFAULTS}


def save(engine, values, revision):
    if not isinstance(engine, str) or engine not in DEFAULTS:
        raise ValueError("Unknown engine")
    defaults = DEFAULTS[engine]
    if not isinstance(values, dict) or values.keys() != defaults.keys():
        raise ValueError("Invalid fields")
    overrides = {}
    for key, value in values.items():
        if (
            not isinstance(value, str)
            or not value.strip()
            or len(value) > LIMITS[engine]
            or chr(0) in value
        ):
            raise ValueError("Invalid prompt")
        value = value.strip()
        value.encode("utf-8")
        if value != defaults[key]:
            overrides[key] = value
    with closing(sqlite3.connect(profiles.DB)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        if _snapshot(db, engine)["revision"] != revision:
            raise Conflict()
        db.execute(
            "INSERT OR REPLACE INTO video_prompts VALUES(?,?)",
            (engine, json.dumps(overrides)),
        )
        return _snapshot(db, engine)
