"""Sightar HTTP/WebSocket gateway and single-GPU session scheduler."""

import argparse
from functools import lru_cache
from storage import profiles, works, settings
from services import tts as voices
from services import performance as choreography
from services.video import SAMPLE_RATE, SIZE, VIDU_SIZES, load_backend
from services.video.worker import BUILTINS, VIDU, VideoWorker, VideoOutOfMemory
from . import voice_routes
import hashlib
import io
import json
import os
from pathlib import Path
import threading
import time
import traceback
import zipfile
import tempfile
from concurrent.futures import ThreadPoolExecutor
from http import HTTPStatus

from PIL import Image, ImageOps
import numpy as np
from websockets.sync.server import serve
from websockets.exceptions import ConnectionClosed
from websockets.http11 import Response
from websockets.datastructures import Headers

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "apps/avatar_web"
EX = ROOT / "upstream/examples/01_refa2va"
PCM_BLOCK_SAMPLES = 262144  # 1 MiB of float32
with (
    Image.open(EX / "reference.jpg")
    if (EX / "reference.jpg").is_file()
    else Image.new("RGB", (480, 640), "#263040")
) as im:
    default = ImageOps.fit(
        im.convert("RGB"), (480, 640), method=Image.Resampling.BICUBIC
    )
buf = io.BytesIO()
default.save(buf, "PNG")
portrait = buf.getvalue()

gpu = ThreadPoolExecutor(1, thread_name_prefix="sightar")
busy = threading.Lock()
state = {"status": "正在加载模型", "ready": False}
video = None
backend_name = os.getenv("AVATAR_VIDEO_BACKEND", "vidu-s3-nvfp4")
vidu_size = SIZE
profile_updates = threading.Event()


def status(message, ready=False):
    global state
    state = dict(status=message, ready=ready)
    print(message, flush=True)


def send(ws, **data):
    ws.send(json.dumps(data, ensure_ascii=False))


def create_backend(name):
    cache = profiles.DB.parent / "avatar_cache"
    if name in BUILTINS:
        return VideoWorker(
            name,
            cache,
            vidu_size if name == VIDU else SIZE,
            prompts=settings.read()[name]["values"],
        )
    return load_backend(name, cache)


def backend():
    global video
    if video is None:
        video = create_backend(backend_name)
    return video


def prepare(items):
    backend().prepare(items)


def render(
    image,
    pcm,
    center,
    ws=None,
    continuation=None,
    idle=False,
    performance="speech",
    timeline=None,
):
    archive = getattr(ws, "archive", None)
    idle_jpegs = []
    count = 0
    started = time.perf_counter()
    pending = None

    def encode(batch, start):
        for j, pixels in enumerate(batch):
            out = io.BytesIO()
            Image.fromarray(pixels).save(out, "JPEG", quality=94, subsampling=0)
            packet = (start + j).to_bytes(4, "little") + out.getvalue()
            if idle:
                idle_jpegs.append(packet)
            else:
                ws.send(packet)
                if archive:
                    archive.append(pixels)

    def emit(batch, n):
        nonlocal pending, count
        if pending is not None:
            pending.result()
        if ws is not None and ws.state.name != "OPEN":
            raise InterruptedError()
        if count == 0 and not idle:
            send(ws, first=round(time.perf_counter() - started, 3))
        pending = writer.submit(encode, batch, count)
        count += n

    with ThreadPoolExecutor(1, thread_name_prefix="jpeg") as writer:
        result = backend().generate(
            image,
            pcm,
            center,
            emit if ws is not None or idle else None,
            continuation=continuation,
            idle=idle,
            **({"performance": performance} if performance != "speech" else {}),
            **({"timeline": timeline} if timeline else {}),
        )
        if pending is not None:
            pending.result()
    target = result.frames
    elapsed = time.perf_counter() - started
    print(
        f"{target} frames in {elapsed:.3f}s, VRAM {result.vram_gb:.2f} GB", flush=True
    )
    if idle:
        return idle_jpegs
    if ws is not None:
        if count != target:
            raise ValueError("Incomplete video")
        send(
            ws,
            done=True,
            work=archive.publish() if archive else None,
            frames=count,
            seconds=round(elapsed, 3),
            fps=round(count / elapsed, 2),
            vram=round(result.vram_gb, 2),
        )


def output_size():
    return getattr(backend(), "size", SIZE)


def scaled_center(center, size):
    scale = size[0] / 480
    return (
        min(size[0] - 1, round(center[0] * scale)),
        min(size[1] - 1, round(size[1] / 2 + (center[1] - 320) * scale)),
    )


@lru_cache(maxsize=12)
def original_crop(key, revision, size):
    """Reproject the stored 480x640 view, retaining its horizontal field of view."""
    item = profiles.profile(key, revision)
    view = item["view"]
    data = profiles.image(key, revision, "source")
    if not data:
        raise ValueError("Avatar unavailable")
    with Image.open(io.BytesIO(data[1])) as src:
        image = ImageOps.exif_transpose(src).convert("RGB")
    w, h = size
    scale = w / 480
    inv = 1 / (scale * view["scale"])
    x0 = -view["x"] / view["scale"]
    y0 = (-view["y"] + 320 - h / (2 * scale)) / view["scale"]
    # When the photo covers the requested view, use a high-quality downsample.
    if (
        x0 >= 0
        and y0 >= 0
        and x0 + w * inv <= image.width
        and y0 + h * inv <= image.height
    ):
        return image.resize(
            size, Image.Resampling.LANCZOS, box=(x0, y0, x0 + w * inv, y0 + h * inv)
        )
    return image.transform(
        size,
        Image.Transform.AFFINE,
        (inv, 0, x0, 0, inv, y0),
        Image.Resampling.BICUBIC,
        fillcolor="#171e22",
    )


def native_input(image, center, key=None, revision=None):
    size = output_size()
    if size == SIZE:
        return image, center
    if key:
        image = original_crop(key, revision, size)
    else:
        image = ImageOps.pad(
            image, size, method=Image.Resampling.LANCZOS, color="#171e22"
        )
    return image, scaled_center(center, size)


def portraits(preferred=None):
    rows = sorted(profiles.profiles(), key=lambda item: item["id"] != preferred)
    for item in rows:
        asset = profiles.image(item["id"], item["rev"], "photo")
        if asset:
            with Image.open(io.BytesIO(asset[1])) as src:
                yield native_input(
                    src.convert("RGB"), tuple(item["center"]), item["id"], item["rev"]
                )


def warmup_portrait(preferred=None):
    return next(portraits(preferred), (default, (273, 252)))


def idle_folder():
    name = backend().name
    root = profiles.DB.parent / "avatar_cache" / "idle"
    if name == "realita-nvfp4":
        return root
    folder = root / hashlib.sha256(name.encode()).hexdigest()
    return folder / ("%dx%d" % output_size()) if name == VIDU else folder


def idle_path(image, center):
    digest = hashlib.sha256(image.tobytes())
    digest.update(repr((center, *backend().idle_signature)).encode())
    return idle_folder() / (digest.hexdigest() + ".zip")


def idle_format():
    # seconds and sampling stride at 24 fps. Keep browser bitmap memory bounded.
    return (9, 2) if backend().name == VIDU else (3, 1)


def read_idle(path):
    if not path.is_file():
        return None
    try:
        with zipfile.ZipFile(path) as src:
            seconds, stride = idle_format()
            return [src.read(str(i)) for i in range(seconds * 24 // stride)]
    except (OSError, KeyError, zipfile.BadZipFile):
        return None


def build_idle(image, center):
    path = idle_path(image, center)
    frames = read_idle(path)
    if frames is not None:
        return frames
    seconds, stride = idle_format()
    frames = render(
        image, np.zeros((2, SAMPLE_RATE * seconds), np.float32), center, idle=True
    )
    if len(frames) != seconds * 24:
        raise ValueError("Incomplete idle video")
    if stride > 1:
        frames = [
            i.to_bytes(4, "little") + packet[4:]
            for i, packet in enumerate(frames[::stride])
        ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        name = Path(tmp.name)
    try:
        with zipfile.ZipFile(name, "w") as dst:
            for i, frame in enumerate(frames):
                dst.writestr(str(i), frame)
        name.replace(path)
    finally:
        name.unlink(missing_ok=True)
    return frames


def prune_idle(items):
    keep = {idle_path(*item) for item in items}
    for path in idle_folder().glob("*.zip"):
        if path not in keep:
            try:
                path.unlink(missing_ok=True)
            except PermissionError:
                # Windows may still have an idle player reading this clip.
                continue


def update_library():
    items = list(portraits())
    prune_idle(items)
    if items:
        prepare(items)
    for item in items:
        if not idle_path(*item).is_file():
            build_idle(*item)


def process_updates():
    while True:
        profile_updates.wait()
        with busy:
            profile_updates.clear()
            original_crop.cache_clear()
            if not state.get("ready"):
                # Library-only mode must not start an encoder or occupy the GPU.
                try:
                    prune_idle(list(portraits()))
                except Exception:
                    traceback.print_exc()
                continue
            status("正在准备数字人")
            try:
                gpu.submit(update_library).result()
                status("模型已就绪", True)
            except Exception:
                traceback.print_exc()
                status("预处理失败，使用时重试", True)


def switch_backend(name, preferred, size):
    global video, backend_name, vidu_size
    video.close()
    if name == VIDU:
        vidu_size = size
    original_crop.cache_clear()
    backend_name = name
    video = create_backend(name)
    warmup(preferred)


def smaller_video_size():
    if not isinstance(video, VideoWorker) or video.name != VIDU:
        return None
    return next(
        (size for size in reversed(VIDU_SIZES) if size[0] < min(544, video.size[0])),
        None,
    )


def warmup(preferred=None):
    global video, vidu_size
    try:
        while True:
            try:
                warm_current(preferred)
                return
            except VideoOutOfMemory:
                smaller = smaller_video_size()
                if not smaller:
                    raise
                traceback.print_exc()
                status("显存不足，正在降低分辨率")
                video.close()
                vidu_size = smaller
                original_crop.cache_clear()
                video = create_backend(VIDU)
    except Exception:
        traceback.print_exc()
        if isinstance(video, VideoWorker):
            video.close()
        status("预热失败，请查看服务日志")
        state.update(standby=True)
    finally:
        busy.release()


def warm_current(preferred):
    import soundfile as sf

    items = list(portraits(preferred)) or [native_input(default, (273, 252))]
    image, center = items[0]
    status("检查数字人编码")
    prepare(items)
    if (EX / "audio.wav").is_file():
        wave, sr = sf.read(EX / "audio.wav", dtype="float32", always_2d=True)
        assert sr == SAMPLE_RATE
    else:
        wave = np.zeros((3 * SAMPLE_RATE, 2), dtype=np.float32)

    def prepare_idle():
        for item in items:
            build_idle(*item)

    backend().warmup(image, center, wave.T.copy(), status, prepare_idle)
    status("模型已就绪", True)


def receive_pcm(ws, samples):
    """Receive planar stereo without allocating from an untrusted length header."""
    if samples is None:  # Older clients send both channels in one message.
        data = ws.recv(timeout=15)
        if (
            not isinstance(data, bytes)
            or len(data) % 8
            or len(data) < SAMPLE_RATE // 10 * 8
        ):
            raise ValueError()
        raw = bytearray(data)
    else:
        if type(samples) is not int or samples < SAMPLE_RATE // 10:
            raise ValueError()
        raw = bytearray()
        for _ in range(2):
            for start in range(0, samples, PCM_BLOCK_SAMPLES):
                block = ws.recv(timeout=15)
                expected = min(samples - start, PCM_BLOCK_SAMPLES) * 4
                if not isinstance(block, bytes) or len(block) != expected:
                    raise ValueError()
                raw.extend(block)
    pcm = np.frombuffer(raw, dtype="<f4").reshape(2, -1)
    for channel in pcm:
        for start in range(0, channel.size, PCM_BLOCK_SAMPLES):
            if not np.isfinite(channel[start : start + PCM_BLOCK_SAMPLES]).all():
                raise ValueError()
    return pcm


def save_settings(ws):
    global video
    try:
        raw = ws.recv(timeout=10)
        if not isinstance(raw, str) or len(raw) > 100000:
            raise ValueError()
        req = json.loads(raw)
        if not isinstance(req, dict):
            raise ValueError()
        if not busy.acquire(False):
            return send(ws, error="busy")
        restarting = False
        try:
            name = req["engine"]
            data = settings.save(name, req["values"], req["revision"])
            if (
                name == backend_name
                and isinstance(video, VideoWorker)
                and video.prompts != data["values"]
            ):
                if state.get("standby"):
                    video.close()
                    video = create_backend(name)
                else:
                    status("正在加载模型")
                    gpu.submit(switch_backend, name, None, video.size)
                    restarting = True
        finally:
            if not restarting:
                busy.release()
        send(ws, data=data, restarting=restarting)
    except settings.Conflict:
        send(ws, error="conflict")
    except (KeyError, ValueError, TypeError):
        send(ws, error="invalid")


def plan_audio(ws):
    try:
        req = json.loads(ws.recv(timeout=10))
        if not isinstance(req, dict) or req.get("performance") not in (
            "speech",
            "expressive",
            "singing",
        ):
            raise ValueError()
        style = req["performance"]
        avatar = profiles.profile(req["profileId"], req["revision"])
        if type(req.get("samples")) is not int:
            raise ValueError()
        pcm = receive_pcm(ws, req["samples"])
        direction = settings.read()[VIDU]["values"][style]
        timeline = choreography.plan(
            pcm,
            avatar.get("visual", ""),
            style,
            direction,
            mood=req.get("mood", "auto"),
        )
        send(ws, timeline=timeline)
    except (ValueError, KeyError, TypeError, TimeoutError):
        send(ws, error="invalid")


def session(ws):
    chat = ws.request.path == "/dialog"
    idle = ws.request.path == "/idle"
    try:
        if ws.request.path == "/plan-audio":
            return plan_audio(ws)
        if ws.request.path == "/save-settings":
            return save_settings(ws)
        if ws.request.path == "/voice-import":
            return voice_routes.import_voice(ws)
        if ws.request.path == "/voice-preview":
            return voice_routes.preview(ws)
        if ws.request.path == "/switch-video":
            req = json.loads(ws.recv(timeout=5))
            name = req.get("backend")
            width = req.get("width", vidu_size[0] if name == VIDU else SIZE[0])
            choices = VIDU_SIZES if name == VIDU else (SIZE,)
            size = next(
                (v for v in choices if type(width) is int and v[0] == width), None
            )
            if (
                size is None
                or name not in BUILTINS
                or backend_name not in BUILTINS
                or not busy.acquire(False)
            ):
                return send(ws, accepted=False)
            if name == backend_name and size == output_size():
                busy.release()
            else:
                status("正在加载模型")
                gpu.submit(switch_backend, name, req.get("profileId"), size)
            return send(ws, accepted=True)
        if ws.request.path == "/load-models":
            command = ws.recv(timeout=5)
            if (
                isinstance(command, str)
                and command.startswith("load:")
                and busy.acquire(blocking=False)
            ):
                if state.get("standby"):
                    status("正在加载模型")
                    gpu.submit(warmup, command[5:])
                else:
                    busy.release()
            return
        if ws.request.path == "/remove-work":
            return works.remove(ws)
        if ws.request.path == "/profiles":
            return profiles.manage(ws, profile_updates.set)
        if not idle and state.get("standby"):
            send(ws, error="请先加载推理模型")
            return
        if ws.request.path == "/hear":
            from . import dialog as avatar_dialog

            if avatar_dialog.state()["state"] == "ready":
                send(ws, partial=avatar_dialog.recognize(ws.recv(timeout=5)))
            return
        if not chat and not idle and ws.request.path != "/stream":
            return
        header = ws.recv(timeout=15)
        if not isinstance(header, str) or len(header) > (
            8192 if chat or idle else 8 * 1024**2
        ):
            raise ValueError()
        req = json.loads(header)
        if chat and req.get("profileId"):
            req["_persona"] = profiles.profile(req["profileId"], req["revision"])
        else:
            req["_persona"] = None
        x, y = int(req["x"]), int(req["y"])
        if not (0 <= x < 480 and 0 <= y < 640):
            raise ValueError()
        data = ws.recv(timeout=15)
        length = req.get("audioBytes") if chat else None
        if length is not None and (
            type(length) is not int or not 0 <= length <= 640000
        ):
            raise ValueError()
        raw = ws.recv(timeout=15) if chat and length != 0 else b""
        if length is not None and len(raw) != length:
            raise ValueError()
        if (
            not isinstance(data, bytes)
            or len(data) > 1500000
            or not isinstance(raw, bytes)
        ):
            raise ValueError()
        with Image.open(io.BytesIO(data), formats=["PNG"]) as src:
            if src.size != (480, 640):
                raise ValueError()
            image = src.convert("RGB")
        selected_backend = backend()
        timeline = None
        if req.get("timeline") is not None:
            if (
                chat
                or idle
                or selected_backend.name != VIDU
                or type(req.get("samples")) is not int
            ):
                raise ValueError()
            try:
                timeline = choreography.validate(
                    req["timeline"], req["samples"] / SAMPLE_RATE
                )
            except ValueError:
                return send(ws, error="请检查时间轴格式、分段和音频时长。")
        performance = "speech"
        if not chat and not idle and selected_backend.name == VIDU:
            performance = req.get("performance", "speech")
            if performance not in ("speech", "expressive", "singing"):
                raise ValueError("Unsupported performance")
        if req.get("width", output_size()[0]) != output_size()[0]:
            raise ValueError("Refresh output size")
        image, (x, y) = native_input(
            image, (x, y), req.get("profileId"), req.get("revision")
        )
        if not chat and not idle:
            pcm = receive_pcm(ws, req.get("samples"))
    except ConnectionClosed:
        return
    except Exception as exc:
        site = traceback.extract_tb(exc.__traceback__)[-1]
        print("Input rejected", type(exc).__name__, site.name, site.lineno, flush=True)
        send(
            ws,
            error="对话输入无效。"
            if chat
            else "输入无效，请使用至少 0.1 秒的完整音频。",
        )
        return
    if idle:
        frames = read_idle(idle_path(image, (x, y)))
        if frames:
            for frame in frames:
                ws.send(frame)
            return
        if req.get("cachedOnly") or not state.get("ready"):
            return
    if not busy.acquire(timeout=3 if chat else 0):
        send(ws, error="推理服务正在工作，请稍后再试。")
        return
    if selected_backend is not backend():
        busy.release()
        return send(ws, error="推理服务正在工作，请稍后再试。")
    recovering = False
    try:
        if idle:
            status("准备待机画面")
            frames = gpu.submit(build_idle, image, (x, y)).result()
            for frame in frames:
                ws.send(frame)
            return
        cached = backend().is_prepared(image)
        status("对话中" if chat else "生成中" if cached else "正在切换人物")
        send(
            ws,
            started=True,
            cached=cached,
            batchFrames=backend().batch_frames,
            segments=len(timeline or []),
        )

        def submit(samples, continuation=None):
            if ws.state.name != "OPEN":
                raise InterruptedError()
            gpu.submit(
                render,
                image,
                samples,
                (x, y),
                ws,
                continuation,
                performance=performance,
                timeline=timeline,
            ).result()

        if chat:
            from . import dialog as avatar_dialog

            req["_direct"] = selected_backend.name == VIDU
            avatar_dialog.answer(ws, req, raw, submit)
        else:
            if isinstance(req.get("save"), dict):
                ws.archive = works.Archive(req["save"], pcm)
                try:
                    submit(pcm)
                finally:
                    ws.archive.close()
            else:
                submit(pcm)
    except (ConnectionClosed, InterruptedError):
        print("Playback cancelled", flush=True)
    except VideoOutOfMemory:
        traceback.print_exc()
        smaller = smaller_video_size()
        if smaller:
            status("显存不足，正在降低分辨率")
            gpu.submit(switch_backend, VIDU, req.get("profileId"), smaller)
            recovering = True  # warmup releases busy after the replacement is ready
        else:
            video.close()
        try:
            send(
                ws,
                error="显存不足，正在降低分辨率，请等待模型就绪后重试。"
                if smaller
                else "推理失败，请检查服务日志和可用显存。",
            )
        except ConnectionClosed:
            pass
    except Exception as exc:
        traceback.print_exc()
        try:
            send(
                ws,
                error="单段提示词超出 4096 token，请缩短。"
                if "Vidu segment exceeds" in str(exc)
                else "推理失败，请检查服务日志和可用显存。",
            )
        except ConnectionClosed:
            pass
    finally:
        if not recovering:
            if isinstance(video, VideoWorker) and not video.alive():
                video.close()
                status("预热失败，请查看服务日志")
                state.update(standby=True)
            else:
                status("模型已就绪", True)
            busy.release()


def main():
    global video, backend_name, vidu_size
    parser = argparse.ArgumentParser(description="Sightar local avatar platform")
    parser.add_argument(
        "--video-backend",
        default=backend_name,
        help="realita-nvfp4, vidu-s3-nvfp4 or module:factory",
    )
    parser.add_argument(
        "--vidu-width", type=int, choices=[s[0] for s in VIDU_SIZES], default=512
    )
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--on-demand",
        action="store_true",
        help="Start the library without loading inference models",
    )
    args = parser.parse_args()
    backend_name = args.video_backend
    vidu_size = next(s for s in VIDU_SIZES if s[0] == args.vidu_width)
    profiles.initialize(portrait)
    settings.initialize()
    video = create_backend(backend_name)
    hosts = [f"{host}:{args.port}" for host in ("127.0.0.1", "localhost")]

    def http(conn, req):
        if req.headers.get("Host") not in hosts:
            return conn.respond(HTTPStatus.FORBIDDEN, "Local only")
        if req.path in (
            "/stream",
            "/dialog",
            "/idle",
            "/hear",
            "/profiles",
            "/remove-work",
            "/voice-preview",
            "/voice-import",
            "/load-models",
            "/switch-video",
            "/save-settings",
            "/plan-audio",
        ):
            return None
        files = {
            "/": ("index.html", "text/html; charset=utf-8"),
            "/avatars": ("index.html", "text/html; charset=utf-8"),
            "/avatars.js": ("avatars.js", "text/javascript"),
            "/avatars.css": ("avatars.css", "text/css"),
            "/settings": ("index.html", "text/html; charset=utf-8"),
            "/timeline.js": ("timeline.js", "text/javascript"),
            "/timeline.css": ("timeline.css", "text/css"),
            "/settings.js": ("settings.js", "text/javascript"),
            "/settings.css": ("settings.css", "text/css"),
            "/works": ("index.html", "text/html; charset=utf-8"),
            "/works.js": ("works.js", "text/javascript"),
            "/works.css": ("works.css", "text/css"),
            "/chat": ("index.html", "text/html; charset=utf-8"),
            "/chat.js": ("chat.js", "text/javascript"),
            "/idle.js": ("idle.js", "text/javascript"),
            "/mic.js": ("mic.js", "text/javascript"),
            "/chat.css": ("chat.css", "text/css"),
            "/i18n.js": ("i18n.js", "text/javascript"),
            "/app.js": ("app.js", "text/javascript"),
            "/style.css": ("style.css", "text/css"),
        }
        if req.path in files:
            name, mime = files[req.path]
            body = (WEB / name).read_bytes()
        elif req.path == "/settings-data":
            mime, body = (
                "application/json",
                json.dumps(settings.read(), ensure_ascii=False).encode(),
            )
        elif req.path == "/voices":
            mime, body = (
                "application/json",
                json.dumps(
                    [
                        dict(key=k, name=v, available=voices.available(k))
                        for k, v in voices.LABELS.items()
                    ]
                    + profiles.custom_voices()
                ).encode(),
            )
        elif req.path == "/work-list":
            mime, body = "application/json", json.dumps(works.listing()).encode()
        elif req.path.startswith("/work/"):
            return works.media(req) or conn.respond(HTTPStatus.NOT_FOUND, "Not found")
        elif req.path == "/avatar-list":
            mime, body = "application/json", json.dumps(profiles.profiles()).encode()
        elif req.path.startswith("/avatar-image/"):
            path = req.path.split("/")
            asset = profiles.image(*path[2:]) if len(path) == 5 else None
            if not asset:
                return conn.respond(HTTPStatus.NOT_FOUND, "Avatar unavailable")
            mime, body = asset
        elif req.path == "/portrait.png":
            mime, body = "image/png", portrait
        elif req.path == "/sample.wav":
            if not (EX / "audio.wav").is_file():
                return conn.respond(HTTPStatus.NO_CONTENT, "")
            mime, body = "audio/wav", (EX / "audio.wav").read_bytes()
        elif req.path == "/status":
            mime, body = (
                "application/json",
                json.dumps(
                    dict(
                        state,
                        videoBackend=backend().name,
                        videoSize=output_size(),
                        idleRevision=hashlib.sha256(
                            repr(backend().idle_signature).encode()
                        ).hexdigest()[:16],
                        viduSizes=VIDU_SIZES,
                        viduWidth=vidu_size[0],
                        videoChoices=BUILTINS if backend_name in BUILTINS else [],
                    )
                ).encode(),
            )
        elif req.path == "/chat-state" and state.get("standby"):
            mime, body = "application/json", b'{"state":"standby"}'
        elif req.path == "/chat-state":
            from . import dialog as avatar_dialog

            info = dict(avatar_dialog.state())
            key = req.headers.get("X-Sightar-Avatar")
            if key and info["state"] == "ready":
                from services import qwen_tts

                try:
                    persona = profiles.profile(
                        key, int(req.headers.get("X-Sightar-Revision", "0"))
                    )
                    if persona.get("ttsEngine") == "qwen3":
                        info["state"] = qwen_tts.state(persona["voice"])
                        info["qwenError"] = info["state"] == "error"
                except ValueError:
                    info["state"] = "error"
            mime, body = "application/json", json.dumps(info).encode()
        else:
            return conn.respond(HTTPStatus.NOT_FOUND, "Not found")
        return Response(
            200,
            "OK",
            Headers(
                {
                    "Content-Type": mime,
                    "Content-Length": str(len(body)),
                    "Cache-Control": "no-store",
                    "X-Frame-Options": "DENY",
                    "Connection": "close",
                }
            ),
            body,
        )

    with serve(
        session,
        "127.0.0.1",
        args.port,
        process_request=http,
        origins=["http://" + h for h in hosts],
        compression=None,
        max_size=profiles.LIMIT,
        max_queue=4,
        ping_timeout=60,
    ) as server:
        print("http://" + hosts[0], flush=True)
        if args.on_demand:
            state.update(status="推理未加载", ready=False, standby=True)
        else:
            busy.acquire()
            gpu.submit(warmup)
        threading.Thread(target=process_updates, daemon=True).start()
        server.serve_forever()


if __name__ == "__main__":
    main()
