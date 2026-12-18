"""Compare a captured Sol-H3 streaming window with the official PyTorch reference.
Install the official Sol-H3-VAE code/sol_h3_vae package on PYTHONPATH first.
"""

from _bootstrap import OUTPUTS
import torch
from sol_h3_vae import SolH3VAEDecoder
from bench_384 import video_metrics
from realita_nvfp4.sol_vae import WEIGHTS
from realita_nvfp4.paths import resolve_paths


@torch.no_grad()
def main():
    # bench_384 enables TF32 on import. Restore the controls runner defaults.
    torch.backends.cuda.matmul.allow_tf32 = False
    raw, output = torch.load(
        str(OUTPUTS / "sol_pair.pt"), map_location="cuda", weights_only=True
    )
    ref = SolH3VAEDecoder(resolve_paths().video_vae_config, WEIGHTS, engine="ref")
    shape = (1, 1, 24, 1, 1)
    z = (
        raw.transpose(1, 2) - ref.model.latents_mean.view(shape)
    ) / ref.model.latents_std.view(shape)
    expected = ref.decode(z)
    kept = torch.cat([output[:, :, 3:20], output[:, :, 23:28]], 2)
    assert expected.shape == kept.shape and torch.isfinite(kept).all()

    processor = ref.processor

    def rgb(x):
        return processor.revert_tensor(x).clamp(0, 1)

    video_metrics(rgb(expected), rgb(kept))
    del ref
    torch.cuda.empty_cache()
    import os
    from realita_nvfp4.sol_vae import SolDecoder
    from realita_nvfp4.fast_vae_loader import load_fast8_video_vae
    from realita_nvfp4.vae_graph import get_decode_graph
    import json
    import statistics

    os.environ["REALITA_VAE_FUSED"] = "fp8all"
    for label, vae in [
        ("FAST8", load_fast8_video_vae()),
        (
            "Sol24",
            SolDecoder(
                json.loads(resolve_paths().video_vae_config.read_text()), raw.device
            ),
        ),
    ]:
        g = get_decode_graph(vae, raw)
        out = g.run(raw)
        if label == "Sol24":
            print(
                "Captured replay vs benchmark",
                torch.equal(out, output),
                "max",
                (out - output).abs().max().item(),
            )
        ms = []
        for _ in range(10):
            a, b = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            a.record()
            g.run(raw)
            b.record()
            b.synchronize()
            ms.append(a.elapsed_time(b))
        print(label, "median ms", statistics.median(ms), flush=True)


if __name__ == "__main__":
    main()
