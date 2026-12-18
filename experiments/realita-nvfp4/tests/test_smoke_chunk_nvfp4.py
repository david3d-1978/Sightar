# M2 shape smoke test: prefill (global+reference+prompt) + one noisy chunk
# forward through the full streaming path. Random inputs — validates
# packing/indices/cache/rope shapes and numerical finiteness, not semantics.
import sys
import torch

import _bootstrap  # noqa: F401
from realita_nvfp4.svdquant_loader import load_realita_transformer_svdquant as load_realita_transformer
from realita_nvfp4.upstream.streaming import (
    build_streaming_plan, GLOBAL_KEY, REFERENCE_KEY, prompt_key, chunk_key,
)
from realita_nvfp4.upstream.packing import (
    ImageReferenceGeometry, build_row_timesteps, video_latent_num_frames,
    audio_latent_num_frames,
)
from realita_nvfp4.upstream.kv_cache import KVCache
from realita_nvfp4.upstream_shims import AttentionConfig

NUM_FRAMES = 22  # 17+5 -> 7 latent frames -> 2 chunks
LH = LW = 8      # tiny latent spatial grid, rows_per_frame = 16


def main():
    dev = torch.device('cuda')
    torch.manual_seed(0)
    model = load_realita_transformer(device=dev)
    policy = AttentionConfig()

    nlf = video_latent_num_frames(NUM_FRAMES)
    nal = audio_latent_num_frames(NUM_FRAMES)
    print(f'latent frames {nlf}, audio latents {nal}')

    global_tags = torch.ones(12, dtype=torch.long)   # 12 text tokens
    motion_tags = torch.ones(8, dtype=torch.long)    # 8 text tokens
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
    print(f'plan: {plan.num_chunks} chunks, rows_per_frame {plan.rows_per_frame}')
    cache = KVCache(num_blocks=50, plan=plan)

    def to_dev(layout):
        return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in dict(
            position_ids=layout.position_ids, token_tags=layout.token_tags,
            video_indices=layout.video_indices, audio_indices=layout.audio_indices,
            text_indices=layout.text_indices).items()}

    def prefill(layout, entry_key, prefix_keys, prompt_embeds, video=None, audio=None):
        ts, idx = build_row_timesteps(layout, video_timestep=1.0, audio_timestep=1.0)
        cache.prepare(entry_key, prefix_keys, persist=True)
        with torch.no_grad():
            model(
                hidden_states=None, audio_hidden_states=None,
                condition_video_states=video, condition_audio_states=audio,
                encoder_hidden_states=prompt_embeds,
                timestep=ts.to(dev), timestep_indices=idx.to(dev),
                **to_dev(layout),
                kv_cache=cache, streaming_mode='condition',
            )

    # 1. global prefill (text only)
    gl = plan.global_layout()
    print('global layout: len', gl.sequence_length, 'text rows', gl.text_indices.numel())
    prefill(gl, GLOBAL_KEY, (), torch.randn(1, gl.text_indices.numel(), 5120, device=dev))
    print('global prefill OK')

    # 2. reference prefill (video+audio condition)
    rl = plan.reference_layout()
    nvr, nar = rl.num_condition_video_rows, rl.num_condition_audio_rows
    print('reference layout: len', rl.sequence_length, 'video rows', nvr, 'audio rows', nar)
    prefill(rl, REFERENCE_KEY, (GLOBAL_KEY,), torch.randn(1, 0, 5120, device=dev),
            video=torch.randn(1, nvr, 96, device=dev),
            audio=torch.randn(1, nar, 32, device=dev))
    print('reference prefill OK')
    cache.finalize_condition()

    # 3. motion prompt prefill
    pl = plan.prompt_layout(0)
    prefill(pl, prompt_key(0), plan.fixed_keys(), torch.randn(1, pl.text_indices.numel(), 5120, device=dev))
    print('prompt prefill OK')

    # 4. noisy chunk forward
    chunk_index = 0
    cl = plan.chunk_layout(chunk_index)
    vs, asl = plan.chunk_slices(chunk_index)
    vrows = vs.stop - vs.start
    arows = 2 * (asl.stop - asl.start)
    print(f'chunk layout: len {cl.sequence_length}, video rows {vrows}, audio rows {arows}')
    ts, idx = build_row_timesteps(cl, video_timestep=0.8, audio_timestep=0.8)
    cache.prepare(('noisy', chunk_index), (GLOBAL_KEY, REFERENCE_KEY, prompt_key(0)), persist=False)
    with torch.no_grad():
        out = model(
            hidden_states=torch.randn(1, vrows, 96, device=dev),
            audio_hidden_states=torch.randn(1, arows, 32, device=dev),
            encoder_hidden_states=torch.randn(1, 0, 5120, device=dev),
            timestep=ts.to(dev), timestep_indices=idx.to(dev),
            **to_dev(cl),
            kv_cache=cache, streaming_mode='chunk', chunk_index=chunk_index,
        )
    v, a = out.sample, out.audio_sample
    print('output shapes:', tuple(v.shape), tuple(a.shape))
    print('finite:', torch.isfinite(v).all().item(), torch.isfinite(a).all().item())
    assert v.shape == (1, vrows, 96) and a.shape == (1, arows, 32)
    assert torch.isfinite(v).all() and torch.isfinite(a).all()
    cache.finish_chunk(chunk_index)
    print('SMOKE PASS')


if __name__ == '__main__':
    main()
