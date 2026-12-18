"""Compare ROI decodes from saved latents to the official full-frame decoder."""
from statistics import median
import argparse
import hashlib
from contextlib import nullcontext
from unittest.mock import patch
import numpy as np
import _bootstrap
from compare_vae_rows import OUT, video_only, run, load_fast8_video_vae, load_video_vae_int8
from realita_nvfp4.mouth_vae import MouthPatch
from bench_384 import video_metrics
from PIL import Image
import torch


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sweep', action='store_true')
    parser.add_argument('--size', type=int, choices=(224, 256), default=224)
    args = parser.parse_args()
    handler = video_only(load_fast8_video_vae())
    handler.vae = load_video_vae_int8()
    for case, x, y in [('portrait', 218, 260), ('close', 178, 292)]:
        data = torch.load(OUT/f'vae_rows_{case}.pt', weights_only=True, map_location='cpu')
        assert hashlib.sha256(torch.cat(data['rows'], 1).view(torch.uint8).numpy()).hexdigest() == data['sha256']
        rows = [r.cuda() for r in data['rows']]
        folder = OUT / f'vae_official36_{case}'
        ref = torch.from_numpy(np.stack([np.array(Image.open(folder / f'{i:03}.png'))
                                         for i in range(124)])).cuda().float()
        sizes = [(128,96), (128,128), (160,128), (192,160), (224,192), (256,192)] if args.sweep else []
        for w, h in [(0,0), *sizes, (224,224), (256,256)]:
            handler.mouth_center = (x, y) if w else None
            handler.mouth_size = w
            override = patch('realita_nvfp4.mouth_vae.MouthPatch',
                             lambda c, *_: MouthPatch(c, w, h))
            with override if (w,h) in sizes else nullcontext():
                run(handler, rows, True)
                times = []
                for _ in range(3):
                    result, ms, _ = run(handler, rows, True)
                    times.append(ms)
            rgb = (result[0].permute(1,2,3,0)*255).round().clamp(0,255)
            diff = rgb - ref
            roi = diff[:,y-26:y+26,x-46:x+46]
            if not w:
                base = roi.square().mean((1,2,3))
                original = rgb
            else:
                outside = rgb != original
                left = round((x-w/2)/16)*16
                top = round((y-h/2)/16)*16
                outside[:,top:top+h,left:left+w] = False
                assert not outside.any()
            psnr = lambda t: 10*torch.log10(255**2/t.square().mean()).item()
            print(case,w,h, 'ms', round(median(times),2),'mouth PSNR',round(psnr(roi),3),
                  'better frames',int((roi.square().mean((1,2,3)) < base).sum()),
                  'temporal residual', round(roi.diff(dim=0).abs().mean().item(),3),
                  'frame PSNR',round(psnr(diff),3),flush=True)
            if (w,h) not in sizes:
                def mouth(t):
                    return t[:,y-26:y+26,x-46:x+46].permute(3,0,1,2)[None]/255
                with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
                    video_metrics(mouth(ref), mouth(rgb))
                    if w == h == args.size or not w:
                        print('Whole frame', end=' ')
                        video_metrics(ref.permute(3,0,1,2)[None]/255, rgb.permute(3,0,1,2)[None]/255)
            if w == h == args.size:
                dest = OUT / f'vae_hybrid_{case}'
                dest.mkdir(exist_ok=True)
                for index, frame in enumerate(rgb.byte().cpu().numpy()):
                    Image.fromarray(frame).save(dest/f'{index:03}.png', compress_level=1)
            crops = torch.cat([rgb[i,y-32:y+32,x-32:x+32] for i in (15,50,65,80)],dim=1)
            Image.fromarray(crops.byte().cpu().numpy()).resize((768,192), Image.Resampling.NEAREST).save(
                OUT / f'roi_{case}_{w}_{h}.png')


if __name__ == '__main__':
    main()

