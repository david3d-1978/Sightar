"""Compare the H3 rolling DAC trunk to recomputing only the window edges."""

from pathlib import Path
import sys
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))


@torch.no_grad()
def main():
    from realita_nvfp4.official_vae import load_audio_vae

    vae = load_audio_vae()
    data, sr = sf.read(
        ROOT / "upstream/examples/01_refa2va/audio.wav", dtype="float32", always_2d=True
    )
    assert sr == 32000
    x = torch.from_numpy(data.T.copy()).cuda()[:, None].repeat(1, 1, 9)
    hop = vae.hop_length
    width = 600
    ref = x[..., : width * hop].contiguous()
    initial = vae.encoder(ref)
    print("initial", initial.shape)

    def project(h):
        return vae.mean_proj(vae.pre_block(h.transpose(1, 2)).transpose(1, 2))

    for advance in [1, 17, 28, 29]:
        clip = x[..., advance * hop : (advance + width) * hop].contiguous()
        full = vae.encoder(clip)
        expected = project(full)
        for size in (64, 96, 128, 192, 256):
            parts = torch.cat((clip[..., : size * hop], clip[..., -size * hop :]))
            edges = vae.encoder(parts)
            got = torch.cat(
                [
                    edges[:2, :, :16],
                    initial[:, :, advance + 16 : -16],
                    edges[2:, :, -(advance + 16) :],
                ],
                2,
            )
            diff = (got - full).abs()
            err = (project(got) - expected).abs()
            print(
                advance,
                size,
                "max",
                diff.max().item(),
                "mean",
                diff.mean().item(),
                "latent",
                err.max().item(),
                "neq",
                err.count_nonzero().item(),
            )
    for sample in [clip, parts, parts[..., : 64 * hop].contiguous()]:
        for _ in range(3):
            vae.encoder(sample)
        a, b = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        a.record()
        for _ in range(10):
            vae.encoder(sample)
        b.record()
        b.synchronize()
        print("conv", sample.shape, a.elapsed_time(b) / 10, "ms")


if __name__ == "__main__":
    main()
