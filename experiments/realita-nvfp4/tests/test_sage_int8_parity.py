# Compare sage_int8 segmented attention vs sage bf16 path on the real nvfp4 DiT.
# Tiny grid (8x8 latent), 2 chunks x (4 noisy + 1 clean), same seed both modes,
# per-step relerr to distinguish integration bugs from noise amplification.
import sys
import _bootstrap  # noqa: F401
import torch
import realita_nvfp4.transformer as T
from realita_nvfp4.svdquant_loader import load_realita_transformer_svdquant as load_realita_transformer
from realita_nvfp4.upstream.streaming import (
    build_streaming_plan, GLOBAL_KEY, REFERENCE_KEY, prompt_key, chunk_key,
)
from realita_nvfp4.upstream.packing import (
    ImageReferenceGeometry, build_row_timesteps, video_latent_num_frames,
    audio_latent_num_frames,
)
from realita_nvfp4.compressed_kv_cache import CompressedKVCache
from realita_nvfp4.upstream.kv_cache import KVCache
from realita_nvfp4.upstream_shims import AttentionConfig

NUM_FRAMES = 90
LH = LW = 8
dev = torch.device('cuda')


def run_mode(model, plan, sage_int8, cache_cls=CompressedKVCache):
    T.USE_SAGE_INT8 = sage_int8
    T.USE_SAGE = not sage_int8
    try:
        cache = cache_cls(num_blocks=50, plan=plan)
    except TypeError:
        cache = cache_cls(plan)
    torch.manual_seed(123)

    def to_dev(layout):
        return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in dict(
            position_ids=layout.position_ids, token_tags=layout.token_tags,
            video_indices=layout.video_indices, audio_indices=layout.audio_indices,
            text_indices=layout.text_indices).items()}

    def prefill(layout, entry_key, prefix_keys, prompt_embeds, video=None, audio=None):
        ts, idx = build_row_timesteps(layout, video_timestep=1.0, audio_timestep=1.0)
        cache.prepare(entry_key, prefix_keys, persist=True)
        with torch.no_grad():
            model(hidden_states=None, audio_hidden_states=None,
                  condition_video_states=video, condition_audio_states=audio,
                  encoder_hidden_states=prompt_embeds,
                  timestep=ts.to(dev), timestep_indices=idx.to(dev),
                  **to_dev(layout), kv_cache=cache, streaming_mode='condition')

    gl = plan.global_layout()
    prefill(gl, GLOBAL_KEY, (), torch.randn(1, gl.text_indices.numel(), 5120, device=dev))
    rl = plan.reference_layout()
    nvr, nar = rl.num_condition_video_rows, rl.num_condition_audio_rows
    prefill(rl, REFERENCE_KEY, (GLOBAL_KEY,), torch.randn(1, 0, 5120, device=dev),
            video=torch.randn(1, nvr, 96, device=dev),
            audio=torch.randn(1, nar, 32, device=dev))
    cache.finalize_condition()
    pl = plan.prompt_layout(0)
    prefill(pl, prompt_key(0), plan.fixed_keys(),
            torch.randn(1, pl.text_indices.numel(), 5120, device=dev))

    chunks = []
    for chunk_index in range(min(5, plan.num_chunks)):
        cl = plan.chunk_layout(chunk_index)
        vs, asl = plan.chunk_slices(chunk_index)
        vrows = vs.stop - vs.start
        arows = 2 * (asl.stop - asl.start)
        hid = torch.randn(1, vrows, 96, device=dev)
        ahid = torch.randn(1, arows, 32, device=dev)
        steps = []
        for step in range(5):
            noisy = step < 4
            key = ('noisy', chunk_index) if noisy else chunk_key(chunk_index)
            ts, idx = build_row_timesteps(
                cl, video_timestep=0.8 if noisy else 0.0,
                audio_timestep=0.8 if noisy else 0.0)
            prefix = tuple(plan.noisy_prefix_keys(chunk_index) if noisy
                           else plan.clean_prefix_keys(chunk_index))
            cache.prepare(key, prefix, persist=not noisy)
            with torch.no_grad():
                out = model(hidden_states=hid, audio_hidden_states=ahid,
                            encoder_hidden_states=torch.empty(1, 0, 5120, device=dev),
                            timestep=ts.to(dev), timestep_indices=idx.to(dev),
                            **to_dev(cl), kv_cache=cache, streaming_mode='chunk',
                            chunk_index=chunk_index)
            steps.append((out.sample.detach().clone(), out.audio_sample.detach().clone()))
        chunks.append(steps)
        cache.finish_chunk(chunk_index)
    return chunks


def main():
    model = load_realita_transformer(device=dev)
    policy = AttentionConfig()
    nlf = video_latent_num_frames(NUM_FRAMES)
    nal = audio_latent_num_frames(NUM_FRAMES)
    global_tags = torch.ones(12, dtype=torch.long)
    motion_tags = torch.ones(8, dtype=torch.long)
    refs = [ImageReferenceGeometry(latent_height=LH, latent_width=LW, num_latent_frames=1)]
    plan = build_streaming_plan(
        text_token_tags=(global_tags, motion_tags),
        references=refs,
        num_reference_audio_latents=10,
        num_latent_frames=nlf,
        latent_height=LH,
        latent_width=LW,
        num_audio_latents=nal,
        segment_starts=(0,),
        policy=policy,
    )
    print('plan chunks:', plan.num_chunks, flush=True)
    cmp_out = run_mode(model, plan, False)                       # int8 compressed cache, bf16 attention
    print('baseline done', flush=True)
    new_out = run_mode(model, plan, True)                        # fp8 pivot attention
    print('fp8-pivot done', flush=True)
    for i, (rsteps, nsteps) in enumerate(zip(cmp_out, new_out)):
        for step in (0, 4):
            rv, ra = rsteps[step]; nv, na = nsteps[step]
            fin_v = torch.isfinite(nv).float().mean().item()
            fin_a = torch.isfinite(na).float().mean().item()
            ev = ((rv.float() - nv.float()).abs().max() / rv.float().abs().max()).item() if fin_v == 1.0 else float('nan')
            print(f'chunk{i} step{step}: video relerr {ev*100:.2f}% finite v {fin_v:.2f} a {fin_a:.2f}', flush=True)
    import sys; sys.exit(0)
    print('=== DECISIVE: both bf16 lossless cache, only attention differs ===')
    for i, (rsteps, nsteps) in enumerate(zip(ref_out, ora_out)):
        for step in (0, 4):
            rv, ra = rsteps[step]; nv, na = nsteps[step]
            ev = ((rv.float() - nv.float()).abs().max() / rv.float().abs().max()).item()
            ea = ((ra.float() - na.float()).abs().max() / max(ra.float().abs().max().item(), 1e-9)).item()
            print(f'chunk{i} step{step}: video {ev*100:.2f}% audio {ea*100:.2f}%', flush=True)
    print('=== calibration: bf16 cache vs int8 cache (same bf16 attention) ===')
    for i, (rsteps, nsteps) in enumerate(zip(ref_out, cmp_out)):
        rv, ra = rsteps[0]; nv, na = nsteps[0]
        err = ((rv.float() - nv.float()).abs().max() / rv.float().abs().max()).item()
        print(f'chunk{i} step0 video: int8-cache-only relerr {err*100:.2f}%', flush=True)
    print('=== sage_int8 vs bf16 oracle ===')
    for i, (rsteps, nsteps) in enumerate(zip(ref_out, new_out)):
        for step, ((rv, ra), (nv, na)) in enumerate(zip(rsteps, nsteps)):
            err = ((rv.float() - nv.float()).abs().max() / rv.float().abs().max()).item()
            print(f'chunk{i} step{step} video: relerr {err*100:.2f}%', flush=True)


if __name__ == '__main__':
    main()
