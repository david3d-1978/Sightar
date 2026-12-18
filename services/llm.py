"""Local llama.cpp lifecycle and remote-compatible LLM token streaming."""

import atexit

import json
import os
from pathlib import Path
import re
import secrets
import socket
import subprocess
import threading
import time
import traceback

import httpx

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "checkpoints/chat"
SYSTEM = """你是一个友善自然的中文语音助手。直接回答用户当前的问题，优先使用之前的对话中用户明确告诉你的事实。注意用户说的“我”指的是用户自己。
用适合朗读的中文口语，通常只说一到两句，总共不超过六十个字。不要使用表情、括号、列表、Markdown 或思考过程。"""
_lock = threading.Lock()
_child = None
_remote = os.getenv("AVATAR_LLM_URL", "").strip()
_model = os.getenv("AVATAR_LLM_MODEL", "Qwen3-1.7B")
_state = "idle"
_job = None
_http = httpx.Client(trust_env=False, timeout=15)
_gpu_llm = (MODELS / "llama-vk/llama-server.exe").exists() and os.getenv(
    "AVATAR_LLM_GPU", "1"
) == "1"


def _bind_lifetime(child):
    """Close the local model with the Windows host, even on a forced exit."""
    if os.name != "nt":
        return
    import ctypes as c
    from ctypes.wintypes import HANDLE, DWORD, BOOL

    global _job
    kernel = c.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateJobObjectW
    create.restype = HANDLE
    create.argtypes = (c.c_void_p, c.c_wchar_p)
    set_info = kernel.SetInformationJobObject
    set_info.argtypes = (HANDLE, DWORD, c.c_void_p, DWORD)
    set_info.restype = BOOL
    assign = kernel.AssignProcessToJobObject
    assign.argtypes = (HANDLE, HANDLE)
    assign.restype = BOOL
    if _job is None:
        # JOBOBJECT_BASIC_LIMIT_INFORMATION, 64-bit Windows.
        class Limits(c.Structure):
            _fields_ = [
                ("process_time", c.c_int64),
                ("job_time", c.c_int64),
                ("flags", DWORD),
                ("min_ws", c.c_size_t),
                ("max_ws", c.c_size_t),
                ("active", DWORD),
                ("affinity", c.c_size_t),
                ("priority", DWORD),
                ("scheduling", DWORD),
            ]

        class Extended(c.Structure):
            _fields_ = [
                ("basic", Limits),
                ("io", c.c_uint64 * 6),
                ("memory", c.c_size_t * 4),
            ]

        limits = Extended(
            basic=Limits(flags=0x2000)
        )  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        _job = create(None, None)
        if not _job or not set_info(_job, 9, c.byref(limits), c.sizeof(limits)):
            raise c.WinError(c.get_last_error())
    if not assign(_job, int(child._handle)):
        raise c.WinError(c.get_last_error())


def shutdown():
    if _child is not None and _child.poll() is None:
        _child.terminate()
        _child.wait(timeout=5)


atexit.register(shutdown)


def state(warmup=None):
    global _state
    with _lock:
        if _state == "ready" and _child is not None and _child.poll() is not None:
            _state = "idle"
        if _state == "idle":
            _state = "loading"
            threading.Thread(target=_initialize, args=(warmup,), daemon=True).start()
        return dict(state=_state, model=_model, remote=bool(_remote))


def _initialize(warmup):
    global _state, _child, _endpoint, _key, _gpu_llm
    try:
        if _remote:
            _endpoint = _remote
            _key = os.getenv("AVATAR_LLM_KEY", "")
        else:
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            _key = secrets.token_urlsafe(24)
            _endpoint = f"http://127.0.0.1:{port}/v1/chat/completions"
            args = [
                str(
                    MODELS / ("llama-vk" if _gpu_llm else "llama") / "llama-server.exe"
                ),
                "-m",
                str(MODELS / "qwen.gguf"),
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--no-webui",
                "--reasoning",
                "off",
                "-t",
                "6",
                "-c",
                "4096",
                "-np",
                "1",
                "-ub",
                "128",
                "-ngl",
                "99" if _gpu_llm else "0",
                "--alias",
                _model,
                "--log-disable",
            ]
            _child = subprocess.Popen(
                args,
                env={**os.environ, "LLAMA_API_KEY": _key},
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            _bind_lifetime(_child)
        if warmup:
            warmup()
        if not _remote:
            for _ in range(100):
                if _child.poll() is not None:
                    raise RuntimeError("Local llama-server exited")
                try:
                    if next(tokens([], "你好"), None):
                        break
                except httpx.HTTPError:
                    time.sleep(0.2)
            else:
                raise RuntimeError("Local model did not start")
        if _gpu_llm and not _remote:
            # Compile both prompt and autoregressive kernels before the
            # browser can submit the first turn. Never prime remote services.
            for history in (
                [],
                [["你好。", "你好，很高兴见到你！"]],
                [
                    [
                        "你能简短介绍一下春天的景色吗？",
                        "春天的花开了，公园里满是鲜艳的花朵，微风吹过树梢。",
                    ]
                ]
                * 6,
            ):
                stream = tokens(history, "请说一句简短的问候。")
                try:
                    for i, _ in enumerate(stream):
                        if i == 12:
                            break
                finally:
                    stream.close()
        _state = "ready"
        print(
            "Dialogue ready",
            "remote" if _remote else ("Vulkan" if _gpu_llm else "CPU"),
            flush=True,
        )
    except Exception:
        traceback.print_exc()
        shutdown()
        if _gpu_llm and not _remote:
            _gpu_llm = False
            print("Retrying local dialogue on CPU", flush=True)
            _initialize(warmup)
        else:
            _state = "error"


def tokens(history, question, persona=None):
    system = SYSTEM
    if persona:
        system += f"\n你的名字是{persona['name']}，这是助手的名字。"
        if persona["role"]:
            system += "你的身份是" + persona["role"] + "。"
        if persona["personality"]:
            system += "始终保持以下性格和表达习惯：" + persona["personality"]
    messages = [dict(role="system", content=system)]
    name = None
    for user, answer in history[-6:]:
        # Keep a self-introduction attached to the speaker, not the assistant.
        match = re.search(
            r"(?:^|[，。！？,\s])(?:我叫|我的名字是|请叫我)([\u4e00-\u9fffA-Za-z]{1,8})(?:$|[，。！,\s])",
            user,
        )
        if match and not match[1].startswith(("什么", "啥")):
            name = match[1]
        messages.extend(
            [
                dict(role="user", content=str(user)[:200]),
                dict(role="assistant", content=str(answer)[:150]),
            ]
        )
    if name:
        question = f"用户姓名：{name}。请直接回答这位用户的问题：{question}"
    messages.append(dict(role="user", content=question))
    payload = dict(
        model=_model, messages=messages, max_tokens=128, stream=True, temperature=0.35
    )
    if not _remote:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    headers = {"Authorization": "Bearer " + _key} if _key else {}
    with _http.stream("POST", _endpoint, json=payload, headers=headers) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line.startswith("data:"):
                continue
            line = line[5:].strip()
            if line == "[DONE]":
                return
            choices = json.loads(line).get("choices", [])
            if choices:
                text = choices[0].get("delta", {}).get("content")
                if text:
                    yield text
