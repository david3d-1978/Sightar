"""Sightar Qwen3-TTS worker. Runs under a dedicated Python environment, never in the video process."""

import base64
import json
import os
from pathlib import Path
import queue
import sys
import threading
import time
import traceback
import numpy as np


def cpu_predictor(threads):
    from qwen3_tts_gguf.inference import llama

    # This fork accepts n_gpu_layers but ignores it inside load_model().
    # Override only the predictor's native defaults in this isolated process.
    load = llama.load_model
    init = llama.init_llama_lib

    def load_one(path):
        if "predictor" not in str(path).lower():
            return load(path)

        def configure():
            init()
            default = llama.llama_model_default_params

            def cpu():
                params = default()
                params.n_gpu_layers = 0
                return params

            llama.llama_model_default_params = cpu

        default = llama.llama_model_default_params
        llama.init_llama_lib = configure
        try:
            return load(path)
        finally:
            llama.init_llama_lib = init
            llama.llama_model_default_params = default

    llama.load_model = load_one
    context = llama.LlamaContext

    class Context(context):
        def __init__(self, model, *args, **kwargs):
            if kwargs.get("n_ctx", 0) <= 128:
                kwargs.update(
                    n_threads=threads, n_threads_batch=threads, offload_kqv=False
                )
            super().__init__(model, *args, **kwargs)

    llama.LlamaContext = Context


def main():
    wire = sys.stdout
    control = os.fdopen(os.dup(sys.stdin.fileno()), "rb")
    sys.stdin = open(os.devnull, "r")
    sys.stdout = sys.stderr
    sys.path.insert(0, str(Path.cwd()))

    # Only the parent writes to the wire. Model and native log lines are ignored.
    def send(kind, data=""):
        print("@tts " + kind + " " + data, file=wire, flush=True)

    requests = queue.Queue()
    stop = threading.Event()

    def read():
        try:
            for line in control:
                if line.strip() == b"cancel":
                    stop.set()
                else:
                    stop.clear()
                    requests.put(json.loads(line))
        finally:
            stop.set()
            requests.put(None)

    from qwen3_tts_gguf.inference import TTSEngine, TTSConfig, TTSResult

    if os.getenv("SIGHTAR_QWEN_PREDICTOR") == "cpu":
        cpu_predictor(6)
    engine = TTSEngine(
        model_dir="model-base", onnx_provider="CPU", chunk_size=11, verbose=False
    )
    if not engine.ready:
        raise RuntimeError("Qwen3-TTS failed to initialize")
    try:
        stream = engine.create_stream()
        stream.decoder.set_disable_local_playback(True)
        anchors = {}
        generate = stream._run_engine_loop_gen

        def scheduled(*args):
            for i, item in enumerate(generate(*args)):
                # Limit how far synthesis may outrun the media clock. Never
                # throttle the first packet. Break normally to flush decoder state.
                if pacing and i >= 11:
                    delay = start + (i + 1) * 0.08 - lead - time.monotonic()
                    if delay > 0:
                        stop.wait(delay)
                if stop.is_set():
                    break
                yield item

        stream._run_engine_loop_gen = scheduled

        threading.Thread(target=read, daemon=True).start()
        while True:
            req = requests.get()
            if req is None:
                break
            try:
                if "forget" in req:
                    removed = anchors.pop(req["forget"], None)
                    if stream.voice is removed:
                        stream.voice = None
                    del removed
                    continue
                key = req["key"]
                if key not in anchors:
                    samples = (
                        np.frombuffer(base64.b64decode(req["pcm"]), "<i2").astype("f")
                        / 32768
                    )
                    text = req["reference"]
                    result = TTSResult(
                        text=text,
                        text_ids=stream.tokenizer.encode(text).ids,
                        spk_emb=engine.speaker_encoder.encode(samples),
                        codes=engine.codec_encoder.encode(samples),
                    )
                    if not stream.set_voice(result):
                        raise ValueError("Invalid voice")
                    if len(anchors) >= 6:
                        anchors.pop(next(iter(anchors)))
                    anchors[key] = stream.voice
                stream.voice = anchors[key]
                if req["text"] and not stop.is_set():

                    # Discard only leading silence. Keep 60 ms across packet
                    # boundaries for quiet consonants and low-energy attacks.
                    prefix = np.empty(0, dtype=np.float32)

                    def callback(pcm, idx):
                        nonlocal prefix
                        if prefix is not None and len(pcm):
                            pcm = np.concatenate((prefix, np.asarray(pcm).reshape(-1)))
                            onset = np.flatnonzero(np.abs(pcm) > 0.006)
                            if not len(onset):
                                prefix = pcm[-1440:].copy()
                                return
                            pcm = pcm[max(0, onset[0] - 1440):]
                            prefix = None
                        if not stop.is_set() and len(pcm):
                            send(
                                "pcm",
                                base64.b64encode(
                                    np.asarray(pcm, "<f4").tobytes()
                                ).decode("ascii"),
                            )

                    stream.decoder.set_audio_callback(callback)
                    lead = req["lead"]
                    pacing = req["pace"] and lead > 0
                    start = time.monotonic()
                    config = TTSConfig(
                        max_steps=min(660, max(100, len(req["text"]) * 7)),
                        temperature=0.6,
                        sub_temperature=0.6,
                        seed=42,
                        sub_seed=45,
                        streaming=True,
                    )
                    result = stream.clone(
                        text=req["text"], language="chinese", config=config
                    )
                    if result is None and not stop.is_set():
                        raise ValueError("Synthesis failed")
                send("done")
            except Exception:
                traceback.print_exc()
                send("error")
    finally:
        if "stream" in locals():
            del stream._run_engine_loop_gen
            stream.shutdown()
            del scheduled, generate, stream
            import gc

            gc.collect()
        engine.shutdown()


if __name__ == "__main__":
    main()
