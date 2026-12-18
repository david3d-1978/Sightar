"""Unit parity test: CompressedKVCache vs upstream KVCache.

Simulates the exact pipeline call sequence (prefills, then per chunk:
4 noisy forwards + 1 clean forward + finish_chunk) on a tiny synthetic
streaming plan. Verifies structural parity (shapes, eviction timing) and
quantifies the int8 roundtrip divergence. Lightweight: tiny tensors, no model.
"""
import sys
sys.path.insert(0, '.')

import torch

from realita_nvfp4.compressed_kv_cache import CompressedKVCache
from realita_nvfp4.upstream.kv_cache import KVCache
from realita_nvfp4.upstream.streaming import (
    GLOBAL_KEY, REFERENCE_KEY, build_streaming_plan, chunk_key, prompt_key,
)
from realita_nvfp4.upstream.packing import ImageReferenceGeometry
from realita_nvfp4.upstream_shims import AttentionConfig

torch.manual_seed(0)
dev = torch.device('cuda')
NUM_BLOCKS = 3
H, D = 4, 16


def make_plan():
    policy = AttentionConfig()
    tags = (torch.zeros(4, dtype=torch.long), torch.zeros(3, dtype=torch.long))
    ref = [ImageReferenceGeometry(latent_height=4, latent_width=4)]
    # 37 latent frames / 207 audio latents mirrors the 8-chunk 384x640
    # benchmark. The old 3-chunk plan never aged a chunk into audio_chunk_key,
    # so it missed the eviction-era scale-slicing bug.
    return build_streaming_plan(
        text_token_tags=tags, references=ref, num_reference_audio_latents=2,
        num_latent_frames=37, latent_height=4, latent_width=4,
        num_audio_latents=207, segment_starts=(0,), policy=policy,
    )


def rand_kv(rows):
    k = torch.randn(1, rows, H, D, device=dev, dtype=torch.bfloat16)
    v = torch.randn(1, rows, H, D, device=dev, dtype=torch.bfloat16)
    return k, v


def rows_of(plan, key):
    return plan.entry_position_ids(key).shape[0]


def run_sequence(cache_cls, plan, num_chunks):
    """Run the pipeline-faithful sequence; record every joined-KV result."""
    cache = cache_cls(num_blocks=NUM_BLOCKS, plan=plan)
    record = []

    def do_forward(entry_key, prefix_keys, rows, persist, tag):
        cache.prepare(entry_key, prefix_keys, persist=persist)
        for b in range(NUM_BLOCKS):
            torch.manual_seed(hash((str(entry_key), b)) % 2**31)
            k, v = rand_kv(rows)
            jk, jv, start, end = cache.get_and_update_kv_cache(k, v, block_idx=b)
            record.append({
                "tag": tag, "block": b, "shape": tuple(jk.shape),
                "joined_k": jk.float().clone(), "joined_v": jv.float().clone(),
                "start": start, "end": end,
                "self_k": k.float(), "self_rows": rows,
                "prefix_keys": tuple(prefix_keys),
            })

    # prefills
    do_forward(GLOBAL_KEY, (), rows_of(plan, GLOBAL_KEY), True, "prefill_global")
    do_forward(REFERENCE_KEY, (GLOBAL_KEY,), rows_of(plan, REFERENCE_KEY), True, "prefill_ref")
    cache.finalize_condition()

    for chunk in range(num_chunks):
        if chunk == 0:
            do_forward(prompt_key(0), plan.fixed_keys(), rows_of(plan, prompt_key(0)),
                       True, "prefill_prompt")
        rows = rows_of(plan, chunk_key(chunk))
        for step in range(4):
            do_forward(("noisy", chunk), plan.noisy_prefix_keys(chunk), rows,
                       False, f"chunk{chunk}_noisy{step}")
        do_forward(chunk_key(chunk), plan.clean_prefix_keys(chunk), rows,
                   True, f"chunk{chunk}_clean")
        cache.finish_chunk(chunk)
        if isinstance(cache, CompressedKVCache):
            for block in cache._buffers:
                for key, (qk, sk, qv, sv) in block.items():
                    if key[0] == "audio_chunk":
                        assert qk.shape[1] > 0 and sk.shape[1] == 1, (
                            f"aged entry {key} has bad shapes "
                            f"q={tuple(qk.shape)} scale={tuple(sk.shape)}")
    return cache, record


def main():
    plan = make_plan()
    print(f"plan: {plan.num_chunks} chunks, specs={plan.chunk_specs.tolist()}")
    num_chunks = plan.num_chunks

    ref_cache, ref_rec = run_sequence(KVCache, plan, num_chunks)
    new_cache, new_rec = run_sequence(CompressedKVCache, plan, num_chunks)

    assert len(ref_rec) == len(new_rec), "record count mismatch"
    max_rel = 0.0
    struct_ok = True
    aged_reads = 0
    for r, n in zip(ref_rec, new_rec):
        if r["shape"] != n["shape"] or r["start"] != n["start"] or r["end"] != n["end"]:
            print(f'STRUCT MISMATCH {r["tag"]} block{r["block"]}: '
                  f'{r["shape"]}/{r["start"]}/{r["end"]} vs {n["shape"]}/{n["start"]}/{n["end"]}')
            struct_ok = False
            continue
        rel = ((n["joined_k"] - r["joined_k"]).norm() /
               r["joined_k"].norm().clamp_min(1e-8)).item()
        max_rel = max(max_rel, rel)
    # confirm the aging path actually ran and its entries were read back
    aged_reads = sum(
        1 for r in ref_rec
        if any(tuple(key)[0] == "audio_chunk" for key in r.get("prefix_keys", ()))
    )
    print(f"structure parity: {'OK' if struct_ok else 'FAIL'}")
    print(f"max joined-K relerr (int8 roundtrip expected ~0.5-1%): {max_rel*100:.3f}%")
    print(f"forwards reading aged audio_chunk entries: {aged_reads}")
    print(f"cache stats: {new_cache.stats}")
    # entry lifecycle parity
    ref_keys = sorted(tuple(sorted(b.keys())) for b in ref_cache._buffers[0:1])[0]
    new_keys = sorted(tuple(sorted(b.keys())) for b in new_cache._buffers[0:1])[0]
    print(f"final entries ref={ref_keys}")
    print(f"final entries new={new_keys}")
    same = ref_keys == new_keys
    print(f"entry lifecycle parity: {'OK' if same else 'FAIL'}")
    ok = struct_ok and same and max_rel < 0.02 and aged_reads > 0
    print("CACHE PARITY", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
