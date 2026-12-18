"""Paired VAE benchmark. Run capture_vae_rows.py once before this script."""
from _bootstrap import OUTPUTS
import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
OUT = OUTPUTS
sys.path.insert(0, str(ROOT))
from bench_384 import export_comparison, video_metrics
from realita_nvfp4.fast_vae_loader import load_fast8_video_vae
from realita_nvfp4.official_vae import load_video_vae
from realita_nvfp4.paths import resolve_paths
from realita_nvfp4.upstream.vae_handler import VAEHandler, VideoDecoder
from realita_nvfp4.video_vae_loader import load_video_vae_int8


SHARDS = [
    '72f4c6be84ac0674f27398cde991dd9d719762f3952c4921aa66b2ce542f6374',
    '2e05e8bc23fa4071043e17fd242be8acd0685e781a43987432b2eae925be4198',
    'c05d6ac4b1a33de372799d708531da6320f6a3ce6d1ce6d895e770988e004a39',
]


def verify_official():
    folder = resolve_paths().video_vae_dir
    for i, expected in enumerate(SHARDS, 1):
        path = folder / f'diffusion_pytorch_model-{i:05d}-of-00003.safetensors'
        with path.open('rb') as f:
            actual = hashlib.file_digest(f, 'sha256').hexdigest()
        if actual != expected:
            raise ValueError(f'Checksum mismatch for {path}')
        print(path.name, actual)


class TimedDecoder(VideoDecoder):
    def _decode_window(self, rows):
        start, end = self.events[len(self.used)]
        start.record()
        result = super()._decode_window(rows)
        end.record()
        self.used.append((start, end))
        return result


def video_only(model):
    # Just the video side of VAEHandler. No audio VAE or DiT is loaded.
    handler = VAEHandler.__new__(VAEHandler)
    handler.vae = handler.video_decode_vae = model
    handler._const_cache = {}
    handler._video_consts(torch.device('cuda'))
    return handler


def run(handler, rows, graph=False):
    os.environ['REALITA_VAE_GRAPH'] = '1' if graph else '0'
    dec = TimedDecoder(handler, torch.tensor([37, 40, 24, 207], device='cpu'), num_frames=124)
    dec.events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                  for _ in range(7)]
    dec.used = []
    torch.cuda.synchronize()
    t = perf_counter()
    frames = [v for chunk in rows for v in dec.push(chunk)]
    frames.append(dec.finish())
    out = torch.cat(frames, dim=2)
    torch.cuda.synchronize()
    wall = (perf_counter() - t) * 1000
    assert len(dec.used) == 7 and out.shape == (1, 3, 124, 640, 384)
    return out, wall, [a.elapsed_time(b) for a, b in dec.used]


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--convrot', action='store_true', help='Extra control using converted INT8 weights')
    args = parser.parse_args()
    os.environ['REALITA_BATCH_TILES'] = '0'
    name = 'convrot36' if args.convrot else 'official36'
    if not args.convrot:
        verify_official()
    fast = load_fast8_video_vae()
    full = load_video_vae_int8() if args.convrot else load_video_vae(dtype=torch.float32)
    assert [len(m.decoder.transformer_blocks) for m in (fast, full)] == [8, 36]
    for attr in ('latents_mean', 'latents_std'):
        assert getattr(fast.config, attr) == getattr(full.config, attr)
    for attr in ('use_tiling', 'tile_sample_min_height', 'tile_sample_min_width',
                 'tile_sample_min_overlap_height', 'tile_sample_min_overlap_width'):
        assert getattr(fast, attr) == getattr(full, attr)
    handlers = {'fast8': video_only(fast), name: video_only(full)}
    report = {}
    for case in ('portrait', 'close'):
        data = torch.load(OUT / f'vae_rows_{case}.pt', map_location='cpu', weights_only=True)
        digest = hashlib.sha256(torch.cat(data['rows'], 1).view(torch.uint8).numpy()).hexdigest()
        assert digest == data['sha256']
        print(case, digest)
        rows = [r.cuda() for r in data['rows']]
        report[case] = {'sha256': digest}
        times = {k: [] for k in handlers}
        windows = {k: [] for k in handlers}
        # One full warmup per path; ABBA twice per framing, same GPU row tensors.
        for handler in handlers.values():
            run(handler, rows)
        videos = {}
        for key in ['fast8', name, name, 'fast8'] * 2:
            out, ms, win = run(handlers[key], rows)
            times[key].append(ms)
            windows[key].extend(win)
            if key not in videos:
                assert torch.isfinite(out).all()
                videos[key] = out.cpu()
            del out
        for key in handlers:
            print(case, key, 'wall ms', times[key], 'median', median(times[key]),
                  'window median ms', median(windows[key]))
            report[case][key] = dict(wall_ms=times[key], windows_ms=windows[key])
        print('FAST8 matches captured samples:', torch.equal(
            videos['fast8'][:, :, [0, 18, 36, 54, 72, 90, 108, 123]], data['check']))
        if not args.convrot:
            from realita_nvfp4.vae_graph import GRAPHS
            run(handlers['fast8'], rows, graph=True)
            assert GRAPHS
            replay = []
            for _ in range(4):
                result, wall, _ = run(handlers['fast8'], rows, graph=True)
                replay.append(wall)
            print(case, 'FAST8 graph ms', replay, 'median', median(replay),
                  'exact', torch.equal(result.cpu(), videos['fast8']))
            report[case]['fast8_graph_ms'] = replay
        with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
            video_metrics(videos[name], videos['fast8'])
        for key, video in videos.items():
            export_comparison(f'vae_{key}_{case}', 42, (video, data['audio']))
            # Lossless RGB before any YUV conversion or H.264 compression.
            folder = OUT / f'vae_{key}_{case}'
            folder.mkdir(exist_ok=True)
            for i, frame in enumerate(video[0].permute(1, 2, 3, 0)):
                rgb = (frame * 255).round().clamp(0, 255).byte().numpy()
                Image.fromarray(rgb).save(folder / f'{i:03}.png', compress_level=1)
        (OUT / f'vae_timing_{name}.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
