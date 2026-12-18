"""Measure reuse boundaries of the 7/5 video windows on real portrait latents."""

import hashlib
import statistics

import torch
from compare_vae_rows import OUT, video_only, load_fast8_video_vae, load_video_vae_int8
from realita_nvfp4.vae_fused import fused_decoder_view


def latency(fn):
    for _ in range(5):
        fn()
    samples = []
    for _ in range(7):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(20):
            fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / 20)
    return statistics.median(samples)


@torch.no_grad()
def probe(fast):
    data = torch.load(
        OUT / "vae_rows_portrait.pt", weights_only=True, map_location="cpu"
    )
    rows = torch.cat(data["rows"], 1)
    assert hashlib.sha256(rows.view(torch.uint8).numpy()).hexdigest() == data["sha256"]
    model = load_fast8_video_vae() if fast else load_video_vae_int8()
    z = video_only(model).video_latents_from_rows(rows.cuda(), 37, 40, 24)
    if not fast:
        z = z[..., 8:24, 6:22].to(next(model.parameters()).dtype)
    else:
        z = z.float()
    view = fused_decoder_view(model, True)
    block = view.decoder.transformer_blocks[0]
    layers = (block.attn.to_q, block.attn.to_k, block.attn.to_v)
    # Keep the tile order of the actual decoder. Registers follow all image tokens.
    records = []

    def start(mod, args):
        n = args[0].size(1) - view.decoder.num_register_tokens - 1
        assert n % 7 == 0
        records.append(dict(hw=n // 7, x=args[0]))

    def capture(mod, args, out):
        records[-1]["u"] = args[0]
        records[-1][layers.index(mod)] = out

    def finish(mod, args, out):
        records[-1]["out"] = out

    hooks = [
        block.register_forward_pre_hook(start),
        block.register_forward_hook(finish),
    ]
    hooks.extend(layer.register_forward_hook(capture) for layer in layers)
    with torch.autocast("cuda", dtype=torch.bfloat16 if fast else torch.float16):
        try:
            for offset in (0, 5):
                view._decode_clip(z[:, :, offset : offset + 7].contiguous())
                if offset == 0:
                    first = records
                    records = []
        finally:
            for hook in hooks:
                hook.remove()
        assert len(first) == len(records) and first
        times = []
        for prev, cur in zip(first, records):
            hw = cur["hw"]
            assert hw == prev["hw"]

            def tail(x):
                return x[:, 5 * hw : 7 * hw]

            def full():
                return [layer(cur["u"]) for layer in layers]

            def hit():
                return [
                    torch.cat((tail(prev[i]), layer(cur["u"][:, 2 * hw :])), 1)
                    for i, layer in enumerate(layers)
                ]

            mismatch = {
                key: (tail(prev[key]) != cur[key][:, : 2 * hw]).float().mean().item()
                for key in ("x", "u", 0, 1, 2, "out")
            }
            exact = [torch.equal(x, cur[i]) for i, x in enumerate(hit())]
            print("fast" if fast else "local", hw, mismatch, "reconstructed", exact)
            times.append((latency(full), latency(hit)))
        print("QKV total ms full / reused", [sum(x) for x in zip(*times)])


if __name__ == "__main__":
    probe(True)
    probe(False)
