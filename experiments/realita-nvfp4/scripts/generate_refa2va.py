"""M2 end-to-end driver: refa2va generation on a single RTX 5090.

Memory choreography (32GB budget): TE (16.5GB) encodes all prompts first,
then is evicted before the DiT (21GB) + VAEs load. This mirrors the tela
lesson that encoder reload cost dominates unless sequenced.
"""
from _bootstrap import OUTPUTS
import sys
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import gc
import json

import numpy as np
import torch
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

import _bootstrap  # noqa: F401

# Warm CUDA RNG kernel while VRAM is empty: the first torch.randn on GPU
# takes 8-17 s when the card is already ~80% full (Windows driver stall).
if torch.cuda.is_available():
    torch.randn(1, device='cuda')
    torch.cuda.synchronize()


from realita_nvfp4.upstream_shims import InferenceConfig, H3Task
from realita_nvfp4.upstream.scheduler import RenoiseScheduler

import time as _time
_fwd_times = []
def _timed_forward(orig):
    def wrapped(*a, **k):
        torch.cuda.synchronize()
        t0 = _time.time()
        r = orig(*a, **k)
        torch.cuda.synchronize()
        _fwd_times.append(_time.time() - t0)
        print(f'[fwd {len(_fwd_times)}] {_fwd_times[-1]:.2f}s mode={k.get("streaming_mode")}', flush=True)
        return r
    return wrapped



def load_wav(path, target_sr=32000):
    import av
    import torchaudio  # noqa: F401 — may not exist; fallback below
    raise RuntimeError('use soundfile path')


def read_wav(path):
    import soundfile as sf
    data, sr = sf.read(path, dtype='float32', always_2d=True)  # [S, C]
    wav = torch.from_numpy(data.T)  # [C, S]
    if sr != 32000:
        import torchaudio.functional as AF
        wav = AF.resample(wav, sr, 32000)
    return wav[:2]


def main():
    dev = torch.device('cuda')
    seed = 42
    # ---- small first test: 22 frames (17+5), single motion segment ----
    num_frames, height, width = 22, 640, 384  # low tier; high tier 800x480

    example = json.load(open(r'upstream\examples\examples.json', encoding='utf-8'))[0]
    global_text = example['global_text']
    motion_text = example['segments'][0]['motion_text']

    print('== stage 1: text encoding (TE resident) ==')
    from realita_nvfp4.te_encoder import PromptEncoder
    enc = PromptEncoder(device=dev)
    from PIL import Image
    images = [Image.open(r'upstream\examples\01_refa2va\reference.jpg').convert('RGB').resize((width, height))]
    global_block = enc.encode_reference_prompt(global_text, images, 1)
    motion_block = enc.encode_text(motion_text)
    blocks = (global_block, motion_block)
    prompt_embeds = torch.cat([b[0] for b in blocks], dim=1).to(torch.bfloat16)
    tag_blocks = tuple(b[1].cpu() for b in blocks)
    print('prompt embeds', tuple(prompt_embeds.shape), 'tags', [tuple(t.shape) for t in tag_blocks])
    del enc
    gc.collect()
    torch.cuda.empty_cache()
    print('TE evicted, vram', torch.cuda.memory_allocated() / 1e9)

    print('== stage 2: load DiT + VAEs ==')
    from realita_nvfp4.svdquant_loader import load_realita_transformer_svdquant as load_realita_transformer
    from realita_nvfp4.video_vae_loader import load_video_vae_int8
    from realita_nvfp4.official_vae import load_audio_vae
    transformer = load_realita_transformer(device=dev)
    video_vae = load_video_vae_int8(device=dev)
    audio_vae = load_audio_vae(device=dev)
    fast_decode_vae = None
    if os.environ.get('REALITA_FAST_VAE', '1') != '0':
        from realita_nvfp4.fast_vae_loader import load_fast8_video_vae
        fast_decode_vae = load_fast8_video_vae(device=dev)

    print('== stage 3: pipeline wiring ==')
    from realita_nvfp4.upstream.pipeline import SenseNovaRealitaPipeline
    from realita_nvfp4.upstream.vae_handler import VAEHandler
    pipe = SenseNovaRealitaPipeline.__new__(SenseNovaRealitaPipeline)
    pipe.device = dev
    pipe.dtype = torch.bfloat16
    pipe.config = InferenceConfig()
    pipe.transformer = transformer
    pipe.vae = VAEHandler(video_vae, audio_vae, video_decode_vae=fast_decode_vae)

    # reference encoding replicated from pipeline.preprocess (prompt part done)
    from realita_nvfp4.upstream.pipeline import PreparedInput
    from realita_nvfp4.upstream.packing import (
        video_latent_num_frames, audio_latent_num_frames)

    task = H3Task('refa2va')
    clean_reference, references = pipe._encode_reference_images(images)
    print('reference rows', tuple(clean_reference.shape))

    wav = read_wav(r'upstream\examples\01_refa2va\audio.wav')
    print('ref audio wav', tuple(wav.shape))
    batch = {'ref_audio_array': wav[None]}  # [1, C, S]
    reference_audio = pipe._encode_reference_audio(batch)
    print('reference audio rows', tuple(reference_audio.shape))

    geometry = torch.tensor(
        [video_latent_num_frames(num_frames), height // 16, width // 16,
         audio_latent_num_frames(num_frames)],
        device=dev, dtype=torch.long)
    prepared = PreparedInput(
        prompt_embeds=prompt_embeds,
        tag_blocks=tag_blocks,
        geometry=geometry,
        references=references,
        clean_reference_video=clean_reference,
        reference_audio=reference_audio,
        segment_starts=(0,),
        num_frames=num_frames,
        task=task,
        target_audio=torch.empty(0, device=dev),
    )

    transformer.forward = _timed_forward(transformer.forward)
    print('== stage 4: generate ==')
    scheduler = RenoiseScheduler()
    out = pipe.generate(prepared, scheduler, seed)
    video, audio = out
    print('video', tuple(video.shape), 'audio', tuple(audio.shape))
    torch.save({'video': video, 'audio': audio}, str(OUTPUTS / "gen_test1.pt"))
    print('SAVED', OUTPUTS / 'gen_test1.pt')

    # export mp4 + wav for inspection
    v = video[0].permute(1, 2, 3, 0).numpy()  # [T,H,W,3]
    v = (v * 255).astype(np.uint8)
    import av
    container = av.open(str(OUTPUTS / "gen_test1.mp4"), 'w')
    stream = container.add_stream('h264', rate=24)
    stream.width, stream.height = width, height
    stream.pix_fmt = 'yuv420p'
    for frame in v:
        for pkt in stream.encode(av.VideoFrame.from_ndarray(frame, format='rgb24')):
            container.mux(pkt)
    for pkt in stream.encode(None):
        container.mux(pkt)
    container.close()
    import soundfile as sf
    a = audio.numpy()  # [C, 1, S] or similar
    a = a.reshape(a.shape[0], -1).T
    sf.write(str(OUTPUTS / "gen_test1.wav"), a, 32000)
    print('EXPORTED', OUTPUTS / 'gen_test1.mp4', '+ wav')


if __name__ == '__main__':
    main()
