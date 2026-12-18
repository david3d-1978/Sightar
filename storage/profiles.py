"""Local avatar library. Original image, crop, and persona change atomically."""

import hashlib
from services import tts as voices
import io
import json
import math
from pathlib import Path
import sqlite3
from contextlib import closing
import uuid

from PIL import Image

DB = Path(__file__).resolve().parents[1] / "data" / "avatars.sqlite3"
FIELDS = {"name": 32, "role": 60, "personality": 400, "greeting": 120, "visual": 1200}
LIMIT = 32 * 1024**2


PRESETS = DB.parents[1] / "assets" / "avatars"


def initialize(portrait=None):
    DB.parent.mkdir(exist_ok=True, parents=True)
    with closing(sqlite3.connect(DB)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        version = db.execute("PRAGMA user_version").fetchone()[0]
        db.execute(
            "CREATE TABLE IF NOT EXISTS custom_voices(id TEXT PRIMARY KEY, name TEXT UNIQUE COLLATE NOCASE, transcript TEXT NOT NULL, pcm BLOB NOT NULL)"
        )
        if version >= 2:
            return
        manifest = PRESETS / "presets.json"
        items = (
            json.loads(manifest.read_text(encoding="utf8"))
            if manifest.is_file()
            else []
        )
        if version == 0:
            db.execute(
                "CREATE TABLE profiles(id TEXT UNIQUE, rev INTEGER, meta TEXT, source BLOB, photo BLOB, thumb BLOB)"
            )
            # Import optional release voices before profiles resolve their bindings.
            catalog = PRESETS / "voices.json"
            if catalog.is_file():
                for voice in json.loads(catalog.read_text(encoding="utf8")):
                    key = voice["id"]
                    if key != "custom_" + uuid.UUID(key.removeprefix("custom_")).hex:
                        raise ValueError("Invalid preset voice ID")
                    pcm = (PRESETS / (key + ".pcm")).read_bytes()
                    if (
                        not pcm
                        or len(pcm) % 2
                        or len(pcm) > LIMIT
                        or hashlib.sha256(pcm).hexdigest() != voice["sha256"]
                    ):
                        raise ValueError("Invalid preset voice data")
                    db.execute(
                        "INSERT INTO custom_voices VALUES(?,?,?,?)",
                        (key, voice["name"], voice["transcript"], pcm),
                    )
            for entry in items:
                files = []
                for kind in ("source", "photo"):
                    data = (
                        PRESETS / (entry["slug"] + "-" + kind + ".png")
                    ).read_bytes()
                    if hashlib.sha256(data).hexdigest() != entry[kind + "Sha256"]:
                        raise ValueError("预制数字人文件校验失败")
                    files.append(data)
                _save(db, entry, *files, seed=True)
        else:
            # Preserve every local image, crop, edit and deletion. Only backfill
            # the missing voice, matching built-in profiles by stable ID.
            defaults = {item["id"]: item["voice"] for item in items}
            for key, raw in db.execute("SELECT id,meta FROM profiles").fetchall():
                meta = json.loads(raw)
                if "voice" not in meta:
                    meta["voice"] = defaults.get(key, voices.DEFAULT)
                    db.execute(
                        "UPDATE profiles SET meta=? WHERE id=?",
                        (json.dumps(meta, ensure_ascii=False), key),
                    )
        db.execute("PRAGMA user_version=2")


def profiles():
    with closing(sqlite3.connect(DB)) as db:
        return [
            dict(id=i, rev=r, **json.loads(m))
            for i, r, m in db.execute("SELECT id,rev,meta FROM profiles ORDER BY rowid")
        ]


def profile(i, rev):
    with closing(sqlite3.connect(DB)) as db:
        row = db.execute(
            "SELECT meta FROM profiles WHERE id=? AND rev=?", (i, rev)
        ).fetchone()
        if not row:
            raise ValueError("资料已变更，请刷新后再试")
        return json.loads(row[0])


def image(i, rev, kind):
    if kind not in ("photo", "thumb", "source"):
        return None
    with closing(sqlite3.connect(DB)) as db:
        row = db.execute(
            f"SELECT {kind} FROM profiles WHERE id=? AND rev=?", (i, rev)
        ).fetchone()
    if not row:
        return None
    data = row[0]
    with Image.open(io.BytesIO(data)) as img:
        return Image.MIME[img.format], data


def _save(db, req, source, photo, *, seed=False):
    key = req.get("id")
    engine = req.get("ttsEngine")
    voice = req.get("voice")
    if key and not seed:
        previous = db.execute("SELECT meta FROM profiles WHERE id=?", (key,)).fetchone()
        if previous:
            saved = json.loads(previous[0])
            if engine is None:
                engine = saved.get("ttsEngine")
            if voice is None:
                voice = saved.get("voice")
            if "visual" not in req:
                req = {**req, "visual": saved.get("visual", "")}
    if voice is None:
        voice = voices.DEFAULT
    if not isinstance(voice, str) or (
        voice not in voices.LABELS
        and not db.execute(
            "SELECT 1 FROM custom_voices WHERE id=?", (voice,)
        ).fetchone()
    ):
        raise ValueError("未知音色")
    if engine is None:
        engine = "local"
    if engine not in ("local", "qwen3"):
        raise ValueError("Unknown speech engine")
    meta = {"voice": voice, "ttsEngine": engine}
    for field, limit in FIELDS.items():
        value = req.get(field, "").strip()
        if len(value) > limit or (field == "name" and not value):
            raise ValueError("请检查姓名与文字长度")
        meta[field] = value
    x, y = req["center"]
    if not (type(x) is int and type(y) is int and 0 <= x < 480 and 0 <= y < 640):
        raise ValueError("嘴部位置无效")
    meta["center"] = [x, y]
    view = {k: float(req["view"][k]) for k in ("x", "y", "scale")}
    if not all(math.isfinite(v) for v in view.values()) or view["scale"] <= 0:
        raise ValueError("构图参数无效")
    meta["view"] = view
    if (
        not isinstance(source, bytes)
        or not isinstance(photo, bytes)
        or len(source) > LIMIT
        or len(photo) > 1500000
    ):
        raise ValueError("照片过大")
    with Image.open(io.BytesIO(source), formats=["PNG", "JPEG", "WEBP"]) as img:
        img.verify()
    with Image.open(io.BytesIO(photo), formats=["PNG"]) as img:
        if img.size != (480, 640):
            raise ValueError("请重新裁剪照片")
        thumb = io.BytesIO()
        img.convert("RGB").resize((300, 400), Image.Resampling.LANCZOS).save(
            thumb, "JPEG", quality=89
        )
    data = (json.dumps(meta, ensure_ascii=False), source, photo, thumb.getvalue())
    if seed or key is None:
        key = key if seed else uuid.uuid4().hex
        db.execute("INSERT INTO profiles VALUES (?,1,?,?,?,?)", (key, *data))
    elif not db.execute(
        "UPDATE profiles SET rev=rev+1,meta=?,source=?,photo=?,thumb=? WHERE id=? AND rev=?",
        (*data, key, req["rev"]),
    ).rowcount:
        raise ValueError("资料已变更，请刷新后再试")
    return key


def change(req, source=None, photo=None):
    with closing(sqlite3.connect(DB)) as db, db:
        db.execute("PRAGMA secure_delete=ON")
        db.execute("BEGIN IMMEDIATE")
        if req["action"] == "delete":
            if not db.execute(
                "DELETE FROM profiles WHERE id=? AND rev=?", (req["id"], req["rev"])
            ).rowcount:
                raise ValueError("资料已变更，请刷新后再试")
            return None
        if req["action"] != "save":
            raise ValueError("操作无效")
        return _save(db, req, source, photo)


def manage(ws, changed=None):
    try:
        header = ws.recv(timeout=15)
        if not isinstance(header, str) or len(header) > 8192:
            raise ValueError("资料过长")
        req = json.loads(header)
        files = (
            [ws.recv(timeout=30), ws.recv(timeout=30)]
            if req["action"] == "save"
            else []
        )
        key = change(req, *files)
        if changed:
            changed()
        result = dict(ok=True, id=key)
    except (
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        OSError,
        sqlite3.Error,
        Image.DecompressionBombError,
    ):
        result = dict(error="保存或删除失败，请检查图片与资料，或刷新后重试。")
    ws.send(json.dumps(result))


def custom_voices():
    with closing(sqlite3.connect(DB)) as db:
        return [
            dict(key=k, name=n, custom=True, available=voices.clone_available())
            for k, n in db.execute("SELECT id,name FROM custom_voices ORDER BY rowid")
        ]


def reference(key):
    with closing(sqlite3.connect(DB)) as db:
        return db.execute(
            "SELECT transcript,pcm FROM custom_voices WHERE id=?", (key,)
        ).fetchone()


def save_reference(name, text, pcm):
    name = name.strip()
    if not 1 <= len(name) <= 32 or name in {
        n.split(" · ")[0] for n in voices.LABELS.values()
    }:
        raise ValueError("请填写 1–32 字的独立音色名称。")
    key = "custom_" + uuid.uuid4().hex
    with closing(sqlite3.connect(DB)) as db, db:
        try:
            db.execute(
                "INSERT INTO custom_voices VALUES(?,?,?,?)", (key, name, text, pcm)
            )
        except sqlite3.IntegrityError as err:
            raise ValueError("音色名称已存在，请换个名字。") from err
    return key


def delete_reference(key, replacement=None, expected=None):
    """Change only the confirmed profile revisions and delete in one transaction."""
    if not isinstance(key, str) or not key.startswith("custom_"):
        raise ValueError("音色不存在，请刷新页面。")
    with closing(sqlite3.connect(DB)) as db, db:
        db.execute("PRAGMA secure_delete=ON")
        db.execute("BEGIN IMMEDIATE")
        users = []
        for ident, rev, raw in db.execute("SELECT id,rev,meta FROM profiles"):
            meta = json.loads(raw)
            if meta.get("voice") == key:
                users.append((ident, rev, meta))
        if expected is not None and expected != {i: r for i, r, _ in users}:
            raise ValueError("音色绑定已变化，请刷新页面后重试。")
        if users:
            if expected is None or not replacement:
                raise ValueError(
                    f"「{users[0][2]['name']}」正在使用该音色，请先切换音色并保存数字人。"
                )
            if (
                not isinstance(replacement, str)
                or replacement == key
                or (
                    replacement not in voices.LABELS
                    and not db.execute(
                        "SELECT 1 FROM custom_voices WHERE id=?", (replacement,)
                    ).fetchone()
                )
            ):
                raise ValueError("请选择其他可用音色。")
            for ident, _, meta in users:
                meta["voice"] = replacement
                db.execute(
                    "UPDATE profiles SET rev=rev+1,meta=? WHERE id=?",
                    (json.dumps(meta, ensure_ascii=False), ident),
                )
        if not db.execute("DELETE FROM custom_voices WHERE id=?", (key,)).rowcount:
            raise ValueError("音色不存在，请刷新页面。")
