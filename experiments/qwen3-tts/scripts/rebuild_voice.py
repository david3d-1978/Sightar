"""Assemble a separate Qwen3-TTS 1.7B Base model set from official exports.

Run with the isolated quantizer environment. The inference runtime is unchanged.
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def clean(g):
    g.ClearField("doc_string")
    if hasattr(g, "metadata_props"):
        g.ClearField("metadata_props")
    for field, value in g.ListFields():
        if field.message_type:
            for v in value if field.is_repeated else [value]:
                if v.DESCRIPTOR.fields_by_name.get("doc_string"):
                    clean(v)


def assemble(codec, components, destination):
    if destination.exists():
        raise FileExistsError(f"Use a new destination: {destination}")
    versions = (ort.__version__, onnx.__version__, np.__version__)
    if versions != ("1.23.2", "1.20.1", "2.3.5"):
        raise RuntimeError(f"Unexpected quantizer versions {versions}")
    manifest = Path(__file__).resolve().parents[3] / "scripts/qwen.lock"
    files = json.loads(manifest.read_text(encoding="utf8"))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        root = Path(tmp) / "model-base"
        root.mkdir()
        for name, hashes in files.items():
            target = root / name
            target.parent.mkdir(exist_ok=True, parents=True)
            if name.endswith("codec_encoder.fp16.onnx"):
                # Filenames are fixed by the upstream worker, including INT8 encoders.
                quantize_dynamic(
                    str(codec),
                    str(target),
                    per_channel=True,
                    reduce_range=False,
                    op_types_to_quantize=["MatMul", "Attention", "Conv"],
                    weight_type=QuantType.QUInt8,
                )
            else:
                src = components / name.replace(
                    "speaker_encoder.fp16", "speaker_encoder.int8"
                )
                if not name.endswith(".onnx") and digest(src) != hashes[1]:
                    raise ValueError(f"Unexpected Base component: {name}")
                shutil.copyfile(src, target)
            if name.endswith(".onnx"):
                # Exclude trace paths and documentation, retain all computation and weights.
                model = onnx.load(target)
                clean(model)
                target.write_bytes(model.SerializeToString(deterministic=True))
                del model
                if digest(target) != hashes[3]:
                    raise ValueError(f"Unexpected ONNX export: {name} {digest(target)}")
                # The upstream FP16 converter inserts casts after their consumers.
                # Validate with the same CPU graph loader used for speech.
                options = ort.SessionOptions()
                options.intra_op_num_threads = 1
                options.log_severity_level = 3
                session = ort.InferenceSession(
                    str(target), options, providers=["CPUExecutionProvider"]
                )
                if not session.get_inputs() or not session.get_outputs():
                    raise ValueError(name)
                del session
                print(name, digest(target))
        root.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--codec", type=Path, required=True, help="FP32 codec from b580b3b"
    )
    parser.add_argument(
        "--components", type=Path, required=True, help="74feb58 model-base"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    assemble(args.codec.resolve(), args.components.resolve(), args.out.resolve())
