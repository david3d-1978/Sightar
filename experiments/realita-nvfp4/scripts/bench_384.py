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
        # CUDA events on the current stream only: does NOT wait for other
        # streams (side-stream decode), so overlap timing stays honest.
        if os.environ.get('REALITA_GRAPH', '0') == '1':
            # events cannot be recorded inside graph capture streams
            import time as _tw
            _t0 = _tw.perf_counter()
            r = orig(*a, **k)
            if not torch.cuda.is_current_stream_capturing():
                torch.cuda.synchronize()
            _fwd_times.append(_tw.perf_counter() - _t0)
            print(f'[fwd {len(_fwd_times)}] {_fwd_times[-1]:.2f}s mode={k.get("streaming_mode")} '
                  f'alloc={torch.cuda.memory_allocated()/1e9:.2f}G res={torch.cuda.memory_reserved()/1e9:.2f}G',
                  flush=True)
            return r
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        prof_n = int(os.environ.get('REALITA_PROFILE_FWD', '0'))
        do_prof = prof_n and len(_fwd_times) + 1 == prof_n
        if do_prof:
            from torch.profiler import profile, ProfilerActivity
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                start.record()
                r = orig(*a, **k)
                end.record()
                end.synchronize()
            print(prof.key_averages().table(sort_by='self_cuda_time_total', row_limit=25), flush=True)
        else:
            start.record()
            r = orig(*a, **k)
            end.record()
            end.synchronize()
        _fwd_times.append(start.elapsed_time(end) / 1000.0)
        print(f'[fwd {len(_fwd_times)}] {_fwd_times[-1]:.2f}s mode={k.get("streaming_mode")} '
              f'alloc={torch.cuda.memory_allocated()/1e9:.2f}G res={torch.cuda.memory_reserved()/1e9:.2f}G',
              flush=True)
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


def video_metrics(a, b):
    """RGB in [0,1]. Average valid-window SSIM over frames and channels."""
    import torch.nn.functional as F
    x = torch.arange(-5, 6, device='cuda', dtype=torch.float32)
    g = torch.softmax(-x.square() / (2 * 1.5**2), dim=0)
    kernel = torch.outer(g, g)[None, None]
    scores = []
    for u, v in zip(a.split(4, 2), b.split(4, 2)):
        u, v = (t.flatten(0, 2).unsqueeze(1).cuda().float() for t in (u, v))
        moments = torch.cat([u, v, u*u, v*v, u*v])
        mu, mv, uu, vv, uv = F.conv2d(moments, kernel).chunk(5)
        luminance = (2*mu*mv + 0.01**2) / (mu.square() + mv.square() + 0.01**2)
        structure = (2*(uv-mu*mv) + 0.03**2) / (uu-mu.square()+vv-mv.square()+0.03**2)
        scores.append((luminance * structure).mean((1, 2, 3)))
    diff = (a-b).float()
    print(f'PSNR={-10*torch.log10(diff.square().mean()):.3f} dB '
          f'SSIM={torch.cat(scores).mean().item():.6f} max={diff.abs().max().item():.6f}')


def export_comparison(mode, seed, result):
    import av
    from pathlib import Path
    video, audio = result
    path = OUTPUTS / f'prefix_{mode}_{seed}.mp4'
    samples = audio.reshape(2, -1).float().contiguous().numpy()
    with av.open(str(path), 'w') as mux:
        vs = mux.add_stream('libx264', rate=24)
        vs.width, vs.height = video.shape[-1], video.shape[-2]
        vs.pix_fmt = 'yuv420p'
        vs.options = {'crf': '15', 'preset': 'fast'}
        sound = mux.add_stream('aac', rate=32000)
        sound.layout = 'stereo'
        sound.bit_rate = 192000
        for frame in video[0].permute(1, 2, 3, 0).numpy():
            rgb = np.ascontiguousarray((frame * 255).round().clip(0, 255).astype(np.uint8))
            mux.mux(vs.encode(av.VideoFrame.from_ndarray(rgb, format='rgb24')))
        mux.mux(vs.encode())
        pcm = av.AudioFrame.from_ndarray(samples, format='fltp', layout='stereo')
        pcm.sample_rate = 32000
        pcm.pts = 0
        mux.mux(sound.encode(pcm))
        mux.mux(sound.encode())
    print('Exported', path)


def main():
    dev = torch.device('cuda')
    seed = 42
    num_frames, height, width = 124, 640, 384

    example = json.load(open(r'upstream\examples\examples.json', encoding='utf-8'))[0]
    from portrait_prompt import prompts
    global_text, motion_text = prompts(example, r'upstream\examples\01_refa2va\reference.jpg')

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

    if os.environ.get('REALITA_TRACE', '0') == '1':
        import time as _tt, threading
        _t0 = _tt.perf_counter()
        def _wrap(name, obj, attr):
            orig = getattr(obj, attr)
            def wrapped(*a, **k):
                ts = _tt.perf_counter() - _t0
                r = orig(*a, **k)
                te = _tt.perf_counter() - _t0
                print(f'[{ts:7.3f}->{te:7.3f} d={te-ts:6.3f}] {name} ({threading.current_thread().name})', flush=True)
                return r
            setattr(obj, attr, wrapped)
        from realita_nvfp4.upstream.vae_handler import VideoDecoder, AudioDecoder, VAEHandler as _VH
        _wrap('latents_from_rows', _VH, 'video_latents_from_rows')
        _wrap('video.push', VideoDecoder, 'push')
        _wrap('video._decode_window', VideoDecoder, '_decode_window')
        _wrap('video.finish', VideoDecoder, 'finish')
        _wrap('audio.push', AudioDecoder, 'push')
        _wrap('audio.finish', AudioDecoder, 'finish')
        from realita_nvfp4.decode_overlap import DecodeWorker
        _wrap('decode.submit', DecodeWorker, 'submit')
        _wrap('decode.drain', DecodeWorker, 'drain')
        from realita_nvfp4.upstream.scheduler import RenoiseScheduler as _RS
        _wrap('scheduler.step', _RS, 'step')

    # reference encoding replicated from pipeline.preprocess (prompt part done)
    from realita_nvfp4.upstream.pipeline import PreparedInput
    from realita_nvfp4.upstream.packing import (
        video_latent_num_frames, audio_latent_num_frames)

    task = H3Task('refa2va')
    import time as _ste
    _s0 = _ste.perf_counter()
    clean_reference, references = pipe._encode_reference_images(images)
    torch.cuda.synchronize()
    print('reference rows', tuple(clean_reference.shape), f'(ref image encode {_ste.perf_counter()-_s0:.2f}s)', flush=True)

    audio_path = r'upstream\examples\01_refa2va\audio.wav'
    wav = read_wav(audio_path)
    print('ref audio wav', tuple(wav.shape))
    batch = {'ref_audio_array': wav[None]}  # [1, C, S]
    _s0 = _ste.perf_counter()
    reference_audio = pipe._encode_reference_audio(batch)
    torch.cuda.synchronize()
    print('reference audio rows', tuple(reference_audio.shape), f'(ref audio encode {_ste.perf_counter()-_s0:.2f}s)', flush=True)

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

    chunks = pipe._plan(prepared).num_chunks
    print(f'{num_frames} frames, {chunks} chunks')
    if os.getenv('REALITA_VAE_AB') == '1':
        import hashlib
        from itertools import permutations
        from pathlib import Path
        from statistics import median
        from realita_nvfp4.vae_graph import GRAPHS
        if (os.getenv('REALITA_SAGE_LAYOUT') != 'int8' or os.getenv('REALITA_VAE_GRAPH') != '1'
                or os.getenv('REALITA_GRAPH') != '1' or fast_decode_vae is None):
            raise ValueError('VAE A/B requires INT8 layout, DiT and VAE graphs and FAST8')
        print('audio SHA256', hashlib.sha256(Path(audio_path).read_bytes()).hexdigest())
        pipe.vae.mouth_center = (218, 260)
        pipe.vae.mouth_size = 256
        modes = ('off', 'fp8fast', 'fp8all')
        saved = {}
        samples = {mode: [] for mode in modes}
        for i, order in enumerate([modes, *permutations(modes)]):
            trial_seed = seed + i % 2
            results = {}
            for mode in order:
                os.environ['REALITA_VAE_FUSED'] = mode
                scheduler = RenoiseScheduler()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = _time.perf_counter()
                results[mode] = pipe.generate(prepared, scheduler, trial_seed)
                torch.cuda.synchronize()
                elapsed = _time.perf_counter() - start
                if i:
                    samples[mode].append(num_frames/elapsed)
                print(f'vae={mode} i={i} seed={trial_seed} wall={elapsed:.4f} fps={num_frames/elapsed:.3f} '
                      f'peak={torch.cuda.max_memory_allocated()/1e9:.3f}', flush=True)
            if not i and len(GRAPHS) < 5:
                raise RuntimeError('Expected 2 FAST8 and 3 local graphs. Check for eager fallback.')
            if i:
                for mode in modes[1:]:
                    assert torch.equal(results['off'][1], results[mode][1])
                saved.setdefault(trial_seed, results)
        for mode, fps in samples.items():
            print(f'{mode} median={median(fps):.3f} min={min(fps):.3f} >=25={sum(f >= 25 for f in fps)}/{len(fps)}')
        for s, results in saved.items():
            for mode, result in results.items():
                print('seed',s,mode)
                if mode != 'off':
                    with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
                        video_metrics(results['off'][0],result[0])
                        video_metrics(results['off'][0][...,234:286,172:264],result[0][...,234:286,172:264])
                if s == seed:
                    export_comparison(mode+'256',s,result)
        return
    if os.getenv('REALITA_MOUTH_AB') == '1':
        # One layout per process to avoid retaining a second KV arena during capture.
        mode = os.environ.get('REALITA_SAGE_LAYOUT', 'int8')
        if mode not in ('int8', 'anchor'):
            raise ValueError('Use int8 or anchor for the mouth comparison')
        os.environ['REALITA_SAGE_LAYOUT'] = mode
        size = 224 if mode == 'int8' else 256
        for i, enabled in enumerate([False, True] + [False, True, True, False]*2):
            pipe.vae.mouth_center = (218, 260) if enabled else None
            pipe.vae.mouth_size = size
            trial_seed = seed + (i//2) % 2
            scheduler = RenoiseScheduler()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = _time.perf_counter()
            result = pipe.generate(prepared, scheduler, trial_seed)
            torch.cuda.synchronize()
            elapsed = _time.perf_counter() - start
            print(f'{mode} i={i} seed={trial_seed} size={size if enabled else 0} '
                  f'wall={elapsed:.4f} fps={num_frames/elapsed:.3f} '
                  f'peak={torch.cuda.max_memory_allocated()/1e9:.3f}', flush=True)
            if i % 2 == 0:
                ref = result
            elif i >= 2:
                assert torch.equal(ref[1], result[1])
                changed = ref[0] != result[0]
                r = size//2 + 8
                changed[..., 260-r:260+r, 218-r:218+r] = False
                assert not changed.any()
        return
    if os.getenv('REALITA_KV_AB') == '1':
        import statistics
        from torch.nn.functional import cosine_similarity
        refs = {}
        os.environ['REALITA_GRAPH'] = '1'
        trials = int(os.getenv('REALITA_DIT_TRIALS', '4'))
        modes = os.getenv('REALITA_KV_MODES', 'off,int8,fp8').split(',')
        if trials < 2 or modes[0] not in ('off', 'int8+vae'):
            raise ValueError('Start with off and use at least two trials for seed parity')
        for mode in modes:
            os.environ['REALITA_SAGE_LAYOUT'] = mode.split('+')[0]
            os.environ['REALITA_VAE_GRAPH'] = str(int('+vae' in mode))
            samples = []
            for i in range(2 + trials):
                # Keep capture serialized. Overlap only fully warmed graphs.
                os.environ['REALITA_OVERLAP'] = str(int(i >= 2 and '+overlap' in mode))
                trial_seed = seed + i % 2
                scheduler = RenoiseScheduler()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = _time.perf_counter()
                result = pipe.generate(prepared, scheduler, trial_seed)
                torch.cuda.synchronize()
                elapsed = _time.perf_counter() - start
                if i >= 2:
                    samples.append(elapsed)
                ref = refs.setdefault(trial_seed, result)
                exact = [torch.equal(a,b) for a,b in zip(ref,result)]
                print(f'kv={mode} i={i} seed={trial_seed} wall={elapsed:.4f} fps={num_frames/elapsed:.3f} '
                      f'peak={torch.cuda.max_memory_allocated()/1e9:.3f} exact={exact}', flush=True)
                if not all(exact) and i in (2,3):
                    video_metrics(ref[0], result[0])
                    a, b = ref[1].flatten().float(), result[1].flatten().float()
                    print('audio cosine', cosine_similarity(a,b,dim=0).item(),
                          'SNR dB', (20*torch.log10(a.norm()/(a-b).norm())).item(), flush=True)
                if i == 2 and os.getenv('REALITA_EXPORT_PREFIX') == '1':
                    export_comparison(mode, trial_seed, result)
                if mode in ('off', 'int8', 'int8+vae') and not all(exact):
                    raise AssertionError('Lossless Sage layout parity failed')
            print(f'{mode} median={statistics.median(samples):.4f} worst={max(samples):.4f}', flush=True)
        return
    if os.getenv('REALITA_DIT_AB') == '1':
        import statistics
        import realita_nvfp4.transformer as dit
        references = {}
        trials = int(os.getenv('REALITA_DIT_TRIALS', '5'))
        if trials < 2:
            raise ValueError('At least two trials are needed to exercise both seeds')
        for mode in ('0', '1'):
            dit.FUSE_ADALN_FP4 = mode == '1' and os.getenv('REALITA_FUSE_ADALN_FP4') == '1'
            os.environ['REALITA_GRAPH'] = mode
            samples = []
            warmups = 2 if mode == '1' else 1
            for i in range(warmups + trials):
                trial_seed = seed + max(0, i - warmups) % 2
                scheduler = RenoiseScheduler()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = _time.perf_counter()
                result = pipe.generate(prepared, scheduler, trial_seed)
                torch.cuda.synchronize()
                elapsed = _time.perf_counter() - start
                if i >= warmups:
                    samples.append(elapsed)
                if mode == '0':
                    references.setdefault(trial_seed, result)
                reference = references[trial_seed]
                runner = pipe._graph_runner
                exact = [torch.equal(a,b) for a,b in zip(reference,result)]
                print(f'graph={mode} fused={dit.FUSE_ADALN_FP4} i={i} seed={trial_seed} '
                      f'wall={elapsed:.4f} fps={num_frames/elapsed:.3f} '
                      f'peak={torch.cuda.max_memory_allocated()/1e9:.3f} '
                      f'replays={runner.replays if runner else 0} '
                      f'exact={exact}', flush=True)
                if not all(exact):
                    video_metrics(reference[0], result[0])
                    raise AssertionError('DiT parity failed')
            print(f'median={statistics.median(samples):.4f} worst={max(samples):.4f} '
                  f'24fps={sum(t <= num_frames / 24 for t in samples)}/{trials}', flush=True)
        video_metrics(reference[0], result[0])
        return
    if os.getenv('REALITA_AB') == '1':
        import statistics
        if fast_decode_vae is None or os.getenv('REALITA_VAE_GRAPH', '0') != '0':
            raise ValueError('Tile comparison requires FAST8 eager decode')
        times = {'base': [], 'tiles': []}
        os.environ['REALITA_OVERLAP'] = '0'
        for i, mode in enumerate(['base', 'tiles'] + ['base', 'tiles', 'tiles', 'base'] * 2):
            os.environ['REALITA_BATCH_TILES'] = str(int(mode == 'tiles'))
            scheduler = RenoiseScheduler()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = _time.perf_counter()
            result = pipe.generate(prepared, scheduler, seed)
            torch.cuda.synchronize()
            elapsed = _time.perf_counter() - start
            if i == 0:
                reference = result
            if mode == 'tiles':
                candidate = result
            if i >= 2:
                times[mode].append(elapsed)
            print(f'{mode} warmup={i < 2} generate={elapsed:.4f}s fps={num_frames/elapsed:.2f} '
                  f'peak={torch.cuda.max_memory_allocated()/1e9:.3f}GB '
                  f'exact={[torch.equal(a,b) for a,b in zip(reference,result)]}', flush=True)
        for mode, samples in times.items():
            print(f'{mode} median={statistics.median(samples):.4f}s mean={statistics.mean(samples):.4f}s')
        with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
            video_metrics(reference[0], candidate[0])
        return
    transformer.forward = _timed_forward(transformer.forward)
    _prewarm = os.environ.get('REALITA_PREWARM', '0')
    if _prewarm != '0':
        _gb = float(_prewarm) if _prewarm != '1' else 4.0
        _x = torch.empty(int(_gb * 1e9) // 4, dtype=torch.int32, device=dev)
        del _x
        print('allocator prewarmed %.1fGB (reserved %.2fG)' % (_gb, torch.cuda.memory_reserved() / 1e9), flush=True)
    print('== stage 4: generate ==')
    import time as _t2
    _gen_t0 = _t2.time()
    scheduler = RenoiseScheduler()
    out = pipe.generate(prepared, scheduler, seed)
    _gen_only = _t2.time() - _gen_t0
    video, audio = out
    print('video', tuple(video.shape), 'audio', tuple(audio.shape))
    _save_t0 = _t2.time()
    torch.save({'video': video, 'audio': audio}, str(OUTPUTS / "gen_bench1.pt"))
    print(f'GEN ONLY wall {_gen_only:.2f}s; save {_t2.time()-_save_t0:.2f}s')
    print('SAVED', OUTPUTS / 'gen_bench1.pt')
    import time as _t3
    print(f'BENCH generate + save: {_t3.time() - _gen_t0:.2f}s for {chunks} chunks')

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
