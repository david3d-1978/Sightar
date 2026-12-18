"""Sol-H3 24-layer seven-latent streaming decoder, single GPU, batch 1."""

from types import SimpleNamespace
import json
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from safetensors import safe_open
from .vae_fused import _FP8, _norm, _gate, _qk

WEIGHTS = Path("checkpoints/h3-realtime/sol_h3_vae.safetensors")


def geometry(h, w, odd, rope, device):
    # Each spatial query attends to the intersecting native blocks' registers.
    ids = torch.arange(7 * h * w).reshape(7, h, w)
    glob = torch.arange(7 * h * w, 7 * h * w + 10).view(2, 5)

    def parts(length, size):
        for j in range(-(size // 2) if odd else 0, length, size):
            yield slice(max(j, 0), min(j + size, length))

    windows = []
    for t in parts(7, 5):
        g = glob[t.start // 5 : (t.stop - 1) // 5 + 1].flatten()
        for y in parts(h, 16):
            for x in parts(w, 16):
                idx = ids[t, y, x].flatten()
                windows.append((idx, torch.cat([idx, g])))
    for b in range(2):
        windows.append(
            (glob[b], torch.cat([ids[b * 5 : b * 5 + 5].flatten(), glob[b]]))
        )
    order = torch.cat([q for q, k in windows])
    assert torch.equal(order.sort().values, torch.arange(order.numel()))
    windows = [(q.to(device), k.to(device)) for q, k in windows]

    def axis(n, size):
        return (
            (torch.arange(n, device=device) + (size // 2 if odd else 0)) % size + 0.5
        ) * 2 / size - 1

    grid = torch.stack(
        torch.meshgrid(axis(7, 5), axis(h, 16), axis(w, 16), indexing="ij"), -1
    )
    grid = F.pad(grid.reshape(1, -1, 3), (0, 0, 0, 16))
    return windows, order.argsort().to(device), rope(grid)


class SolDecoder(nn.Module):
    fast_decoder = True
    sol24 = True

    def __init__(self, config, device):
        super().__init__()
        from diffusers.models.autoencoders.autoencoder_kl_minimax_h3 import (
            MiniMaxH3VideoRotaryPosEmbed,
        )

        self.config = SimpleNamespace(**config)
        self.eps = config["decoder_norm_eps"]
        self.rope = MiniMaxH3VideoRotaryPosEmbed(
            48, theta=config["decoder_rope_theta"]
        ).to(device)
        self.layers = []
        self.tables = {}
        with safe_open(str(WEIGHTS), framework="pt", device="cpu") as f:

            def get(k):
                return f.get_tensor(k).to(device)

            def linear(prefix, kind=None):
                weight = get(prefix + ".weight")
                bias = get(prefix + ".bias")
                if kind == "qkv":
                    weight = (
                        weight.view(32, 3, 64, -1).transpose(0, 1).reshape_as(weight)
                    )
                    bias = bias.view(32, 3, 64).transpose(0, 1).reshape_as(bias)
                if kind == "gate":
                    weight = torch.cat(weight.chunk(2)[::-1])
                    bias = torch.cat(bias.chunk(2)[::-1])
                return _FP8(
                    SimpleNamespace(weight=weight.bfloat16(), bias=bias.bfloat16())
                )

            for i in range(24):
                p = f"blocks.{i}."
                self.layers.append(
                    (
                        get(p + "norm1.weight"),
                        linear(p + "attn.to_qkv", "qkv"),
                        linear(p + "attn.to_out"),
                        get(p + "scale1"),
                        get(p + "norm2.weight"),
                        linear(p + "ff.w1", "gate"),
                        linear(p + "ff.w2"),
                        get(p + "scale2"),
                    )
                )
            self.extra = {k: get(k) for k in f.keys() if not k.startswith("blocks.")}

    def _blend(self, a, b, blend_extent, dim):
        from diffusers import AutoencoderKLMiniMaxH3

        return AutoencoderKLMiniMaxH3._blend(self, a, b, blend_extent, dim)

    def _decode_clip(self, z):
        _, _, t, h, w = z.shape
        assert t == 7 and z.shape[0] == 1 and h * w % 16 == 0
        if (h, w) not in self.tables:
            self.tables[h, w] = [geometry(h, w, i, self.rope, z.device) for i in (0, 1)]

        def params(k):
            return self.extra[k + ".weight"], self.extra[k + ".bias"]

        with torch.autocast("cuda", enabled=False):
            x = F.conv3d(z.float(), *params("post_quant_conv")).movedim(1, -1)
            x = F.linear(x, *params("x_embedder")).reshape(1, -1, 2048)
        g = F.pad(self.extra["register_tokens"], (0, 0, 0, 1)).repeat(1, 2, 1)
        x = F.pad(torch.cat([x, g], 1), (0, 0, 0, 6))

        def norm(a, weight):
            y = torch.empty_like(a, dtype=torch.float8_e4m3fn)
            _norm[(a.size(1),)](a, weight, y, self.eps)
            return y

        for i, (n1, qkv, proj, s1, n2, up, down, s2) in enumerate(self.layers):
            windows, inv, rot = self.tables[h, w][i % 2]
            q, k, v = qkv(norm(x, n1)).chunk(3, dim=-1)

            def turn(a):
                a = a.contiguous()
                out = torch.empty_like(a)
                _qk[(a.numel() // 1024,)](
                    a, *rot, out, self.eps, enable_fp_fusion=False
                )
                return out.view(-1, 32, 64)

            q, k, v = turn(q), turn(k), v.reshape(-1, 32, 64)

            def take(a, idx):
                return a.index_select(0, idx).transpose(0, 1).unsqueeze(0)

            parts = [
                F.scaled_dot_product_attention(take(q, j), take(k, keys), take(v, keys))
                .squeeze(0)
                .transpose(0, 1)
                for j, keys in windows
            ]
            a = torch.cat(parts).index_select(0, inv).view(1, -1, 2048)
            x = x + proj(F.pad(a, (0, 0, 0, 6)).to(torch.float8_e4m3fn)) * s1
            hidden = up(norm(x, n2))
            act = hidden.new_empty((1, x.size(1), 8192), dtype=torch.float8_e4m3fn)
            _gate[(act.numel() // 1024,)](hidden, act)
            x = x + down(act) * s2
        with torch.autocast("cuda", enabled=False):
            y = F.layer_norm(
                x[:, : t * h * w], (2048,), *params("norm_out"), eps=self.eps
            )
            y = F.linear(y, *params("proj_out"))
        return (
            y.view(1, t, h, w, 3, 4, 16, 16)
            .permute(0, 4, 1, 5, 2, 6, 3, 7)
            .reshape(1, 3, 28, h * 16, w * 16)
        )


def load_sol24(*, path, device, config_path):
    return SolDecoder(json.loads(Path(config_path).read_text()), device)
