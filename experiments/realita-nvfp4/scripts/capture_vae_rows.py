"""Save the video decoder inputs once for each portrait framing."""
from _bootstrap import OUTPUTS
from pathlib import Path
from unittest.mock import patch
import hashlib
import os
import sys

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from portrait_prompt import GLOBAL, MOTION


def main():
    os.environ.update(REALITA_GRAPH='1', REALITA_FUSE_ADALN_FP4='1',
                      REALITA_VAE_GRAPH='1', REALITA_SAGE_LAYOUT='int8',
                      REALITA_ATTN='sage', REALITA_BATCH_TILES='0')
    from realita_nvfp4.engine import RealitaEngine, EngineConfig
    from realita_nvfp4.upstream.vae_handler import VideoDecoder

    source = ROOT / 'upstream/examples/01_refa2va'
    image = Image.open(source / 'reference.jpg').convert('RGB')
    cases = {'portrait': image, 'close': image.crop((1380, 860, 3600, 4560))}
    engine = RealitaEngine(EngineConfig())
    for im in cases.values():
        images = engine._prepare_images(im, 384, 640)
        engine._ensure_prompt_blocks(GLOBAL, [MOTION], 'refa2va', images)
        engine._ensure_reference_images(images, 384, 640)

    original = VideoDecoder.push
    saved = []

    def capture(decoder, rows):
        saved.append(rows.detach().clone())
        return original(decoder, rows)

    for name, im in cases.items():
        saved.clear()
        with patch.object(VideoDecoder, 'push', capture):
            result = engine.generate(prompt=GLOBAL, motion_prompt=MOTION, reference_image=im,
                                     reference_audio=str(source / 'audio.wav'), seed=42,
                                     num_frames=124, width=384, height=640)
        rows = [r.cpu() for r in saved]
        assert len(rows) == 8 and sum(r.size(1) for r in rows) == 37*40*24//4
        digest = hashlib.sha256(torch.cat(rows, 1).view(torch.uint8).numpy()).hexdigest()
        print(name, digest, [r.size(1) for r in rows])
        torch.save(dict(rows=rows, audio=result.audio, sha256=digest,
                        check=result.video[:, :, [0, 18, 36, 54, 72, 90, 108, 123]]),
                   OUTPUTS / f'vae_rows_{name}.pt')


if __name__ == '__main__':
    main()
