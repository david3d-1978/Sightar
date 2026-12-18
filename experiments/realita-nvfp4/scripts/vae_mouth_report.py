"""Create synchronized pairs from the pre-codec PNGs produced by compare_vae_rows."""
from _bootstrap import OUTPUTS
from pathlib import Path
import argparse
import av
from PIL import Image, ImageDraw, ImageFont
import torch

OUT = OUTPUTS
FONT = 'C:/Windows/Fonts/msyh.ttc'
INK = '#f5f7fa'
BG = '#101722'


def text(image, point, label, size=20, color=INK):
    ImageDraw.Draw(image).text(point, label, font=ImageFont.truetype(FONT, size),
                               fill=color, anchor='mm')


def compare(case, other):
    labels = ['FAST8', '官方 36 层' if other == 'official36' else 'INT8 36 层']
    if other == 'hybrid':
        labels[1] = '局部 36 层'
    dirs = [OUT / f'vae_{key}_{case}' for key in ('fast8', other)]
    center = (218, 260) if case == 'portrait' else (178, 292)
    x, y = center
    box = (x - 64, y - 32, x + 64, y + 32)
    selected = (15, 50, 65, 80)
    tag = '原构图' if case == 'portrait' else '近景'
    sheet = Image.new('RGB', (922, 782 if other == 'hybrid' else 564), BG)
    if other == 'hybrid':
        text(sheet, (67, 636), '官方 36 层', 19)
        for col, frame in enumerate(selected):
            with Image.open(OUT / f'vae_official36_{case}/{frame:03}.png') as im:
                tile = im.crop((x-32, y-32, x+32, y+32))
                sheet.paste(tile.resize((192, 192), Image.Resampling.NEAREST), (134+196*col, 540))
    text(sheet, (461, 25), f'{tag}    /    同一份 latent    /    口部 3×', 22)
    for col, frame in enumerate(selected):
        text(sheet, (230 + col * 196, 73), f'#{frame}    {frame / 24:.3f} s', 16, '#aec7de')
    for row, label in enumerate(labels):
        text(sheet, (67, 200 + row*218), label, 19)
    stem = OUT / f'mouth_vs_{other}_{case}'
    audio = torch.load(OUT / f'vae_rows_{case}.pt', weights_only=True, map_location='cpu')['audio']
    with av.open(str(stem.with_suffix('.mp4')), 'w') as mux:
        stream = mux.add_stream('libx264', rate=24)
        stream.width, stream.height = 784, 916
        stream.pix_fmt = 'yuv420p'
        stream.options = {'crf': '12', 'preset': 'fast'}
        sound = mux.add_stream('aac', rate=32000)
        sound.layout = 'stereo'
        sound.bit_rate = 192000
        for i in range(124):
            pair = Image.new('RGB', (784, 916), BG)
            for j, folder in enumerate(dirs):
                with Image.open(folder / f'{i:03}.png') as im:
                    crop = im.crop(box)
                    left = 4 + j*392
                    text(pair, (left+192, 21), labels[j])
                    pair.paste(im, (left, 42))
                    pair.paste(crop.resize((384, 192), Image.Resampling.NEAREST), (left, 688))
                    if i in selected:
                        # Keep source pixels visible. No sharpening or face restoration.
                        tile = crop.crop((32, 0, 96, 64)).resize((192, 192), Image.Resampling.NEAREST)
                        sheet.paste(tile, (134 + selected.index(i)*196, 104 + 218*j))
            text(pair, (392, 897), f'{tag}      384 × 640      /      口部 3×      /      #{i:03}', 16)
            mux.mux(stream.encode(av.VideoFrame.from_image(pair)))
        mux.mux(stream.encode())
        pcm = av.AudioFrame.from_ndarray(audio.reshape(2, -1).contiguous().numpy(),
                                        format='fltp', layout='stereo')
        pcm.sample_rate = 32000
        pcm.pts = 0
        mux.mux(sound.encode(pcm))
        mux.mux(sound.encode())
    sheet.save(stem.with_suffix('.png'))
    print(stem)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--convrot', action='store_true')
    parser.add_argument('--hybrid', action='store_true')
    args = parser.parse_args()
    for case in ('portrait', 'close'):
        compare(case, 'hybrid' if args.hybrid else 'convrot36' if args.convrot else 'official36')
