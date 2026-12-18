"""Decode a small spatial crop of the same seven latents with the reference VAE."""
import torch


class MouthPatch:
    def __init__(self, center, width=224, height=224):
        self.x, self.y = center
        self.width, self.height = width, height
        self.mask = None

    @torch.no_grad()
    def apply(self, full, latents, decoded, graph):
        ratio = full.spatial_compression_ratio
        h, w = self.height // ratio, self.width // ratio
        H, W = latents.shape[-2:]
        if not (0 <= self.x < W*ratio and 0 <= self.y < H*ratio and w <= W and h <= H):
            raise ValueError('Mouth patch does not fit the output')
        left = min(W-w, max(0, round(self.x / ratio - w/2)))
        top = min(H-h, max(0, round(self.y / ratio - h/2)))
        crop = latents[..., top:top+h, left:left+w].contiguous()
        if graph:
            from .vae_graph import get_decode_graph
            patch = get_decode_graph(full, crop).run(crop)
        else:
            with torch.autocast('cuda', dtype=torch.float16):
                patch = full._decode_clip(crop.to(next(full.parameters()).dtype))
        if self.mask is None:
            def ramp(n):
                pos = torch.arange(n, device=latents.device)
                t = ((torch.minimum(pos, n-1-pos)-8)/24).clamp(0, 1)
                return t*t*(3-2*t)
            self.mask = (ramp(h*ratio)[:, None]*ramp(w*ratio)[None, :]).to(decoded.dtype)
        y, x = top*ratio, left*ratio
        area = decoded[..., y:y+h*ratio, x:x+w*ratio]
        area.lerp_(patch.to(area.dtype), self.mask)
        return decoded
