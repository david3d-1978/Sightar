"""Validate the sliding H3 audio convolution against every original posterior."""

from pathlib import Path
import sys
import torch
import soundfile as sf

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))


@torch.no_grad()
def main():
    from realita_nvfp4.official_vae import load_audio_vae
    from realita_nvfp4.upstream.vae_handler import RollingAudioTrunk

    vae = load_audio_vae()
    data, sr = sf.read(
        ROOT / "upstream/examples/01_refa2va/audio.wav", dtype="float32", always_2d=True
    )
    assert sr == 32000
    torch.manual_seed(42)
    for signal in (
        torch.from_numpy(data.T.copy())
        .cuda()[:, None]
        .expand(2, 1, -1)
        .repeat(1, 1, 21),
        torch.randn(2, 1, 800 * 2500, device="cuda") * 0.12,
    ):
        encoder = RollingAudioTrunk(vae)
        times = [[], []]
        for i in range(66):
            start = 0 if i == 0 else 1 + ((i - 1) * 85) // 3
            sample = signal[..., 800 * start : 800 * (start + 600)]
            a, b, c = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
            a.record()
            expected = vae.encode(sample, return_dict=False)[0].mode()
            b.record()
            actual = encoder.encode(sample, start)
            c.record()
            c.synchronize()
            if i >= 2:
                times[0].append(a.elapsed_time(b))
                times[1].append(b.elapsed_time(c))
            assert not encoder.disabled
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        print(
            "66 exact windows, mean full / cached ms:",
            *[sum(t) / len(t) for t in times],
            flush=True,
        )


if __name__ == "__main__":
    main()
