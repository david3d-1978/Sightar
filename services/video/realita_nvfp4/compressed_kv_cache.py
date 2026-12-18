"""Compressed KV cache — drop-in replacement for upstream KVCache.

Same interface and lifecycle semantics, but:
1. Persisted entries stored as per-channel int8 K/V by default
   (~3.9x memory reduction vs bf16). Steady-state cache at 384x640:
   ~21GB bf16 -> ~5.4GB. MANDATORY for long videos on one 32GB card (docs/04).
2. Static slot arena: all chunk/audio/fixed entry storage is preallocated once
   per block. Chunk persistence/eviction just reuse slot views — zero per-chunk
   allocations (Windows cudaMalloc is ~0.5-1s, which caused 1s+ clean-forward
   stalls) and stable tensor addresses for CUDA graph capture.
3. Shared prefix workspaces preallocated to the plan's maximum joined length.

Entry lifecycle mirrors upstream exactly: prepare/persist, finish_chunk
trim-to-audio + eviction, finalize_condition pruning.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .fast_kernels import (
    dequant_kv_into, gather_dequant_kv_workspace,
    quantize_kv_per_channel, quantize_kv_per_channel_into,
)
from .upstream.streaming import (
    GLOBAL_KEY, REFERENCE_KEY, audio_chunk_key, prompt_key,
)

import os as _os
_TIMING = _os.environ.get('REALITA_CACHE_TIMING', '0') == '1'

if TYPE_CHECKING:
    from .upstream.streaming import CacheKey, StreamingPlan


import os as _os
_SAGE_INT8 = _os.environ.get('REALITA_ATTN', 'sage') == 'sage_int8'


def _sage_write_entry(k_roped, v):
    """Quantize one immutable entry into sage-direct format.
    k_roped/v: [1, rows, H, D] bf16, K already roped. Returns
    (k_int8, k_scale fp32, v_fp16, rows). Dynamic allocation — torch caching
    allocator reuses across chunks; entries are written once each."""
    from .sage_direct import quantize_blocks_into
    import triton as _tri
    rows = k_roped.shape[1]
    h, d = k_roped.shape[2], k_roped.shape[3]
    ki = torch.empty(k_roped.shape, dtype=torch.int8, device=k_roped.device)
    ks = torch.empty((1, h, _tri.cdiv(rows, 64)), dtype=torch.float32, device=k_roped.device)
    quantize_blocks_into(k_roped, ki, ks, 1.0, seq_len=rows, blk=64)
    return ki, ks, v.to(torch.float16).contiguous(), rows


class CompressedKVCache:
    """Drop-in for upstream KVCache (same public interface)."""

    def __init__(self, *, num_blocks: int, plan: "StreamingPlan") -> None:
        self.plan = plan
        self.sage_layout = _os.getenv('REALITA_SAGE_LAYOUT', 'off')
        self.k_sums = None
        self.v_peaks = None
        self.rotated_keys = None
        self.reuse_keys = False
        self.bank = None
        self.prefix_phase = None
        self.prefix_cut = 0
        self._row_maps = {}
        self.graph_rows = None
        self.num_blocks = num_blocks
        # per-block dicts: key -> (q_k, s_k, q_v, s_v) quantized storage views
        self._buffers: list[dict] = [{} for _ in range(num_blocks)]
        self._sage_entries: list[dict] = [{} for _ in range(num_blocks)]
        self._prefix_keys: tuple["CacheKey", ...] = ()
        self._entry_key: "CacheKey" | None = None
        self._persist = False
        self._key_workspace: torch.Tensor | None = None
        self._value_workspace: torch.Tensor | None = None
        self._workspace_prefix: tuple["CacheKey", ...] | None = None
        self._workspace_prefix_len: int = 0
        self.stats = {"prefix_reuse": 0, "prefix_rebuild": 0}
        self._t_quant = 0.0
        self._n_quant = 0
        # static arena (lazily initialized once H/D/device are known)
        self._arena_ready = False
        self._template_shape: tuple[int, int, int] | None = None  # (B, H, D)
        self._template_dtype = None
        self._arena_bufs: list[dict] = []
        self._entry_loc: dict = {}       # key -> (pool, slot_idx, rows)
        self._free_full: list[int] = []
        self._free_audio: list[int] = []
        self._fixed_keys: list = []
        self._fixed_rows: dict = {}
        self._max_full_rows = 0
        self._max_audio_rows = 0
        self._max_workspace_len = 0
        self._n_full_slots = 0
        self._n_audio_slots = 0
        self._meta_cache: dict = {}
        self._layout = None
        self._fixed_offsets = None
        self._q_per_block = 0
        self._s_per_block = 0
        self._arena_hd = 0
        self._meta_gpu = None
        self._meta_pin = None
        self._meta_count = 0
        self._meta_cap = 128
        self._meta_max_seg = 32

    # ---- static arena ----

    def _compute_arena_geometry(self, *, resident=False):
        plan = self.plan
        num_chunks = plan.num_chunks
        chunk_rows = {}
        audio_rows = {}
        max_full = 0
        max_audio = 1
        for c in range(num_chunks):
            vs, aus = plan.chunk_slices(c)
            vrows = vs.stop - vs.start
            arows = 2 * (aus.stop - aus.start)
            chunk_rows[c] = vrows + arows
            audio_rows[c] = arows
            max_full = max(max_full, vrows + arows)
            max_audio = max(max_audio, arows)
        # worst-case live full/audio entries across the generation
        r_full = 1
        r_audio = 2
        max_ws = 0
        for c in range(num_chunks):
            full_n = 0
            aud_n = 0
            prefix_rows = 0
            for keys in (plan.clean_prefix_keys(c), plan.noisy_prefix_keys(c)):
                fn = sum(1 for k in keys if k[0] == "chunk")
                an = sum(1 for k in keys if k[0] == "audio_chunk")
                full_n = max(full_n, fn)
                aud_n = max(aud_n, an)
                prefix_rows = max(
                    prefix_rows,
                    sum(int(plan.entry_position_ids(k).shape[0]) for k in keys),
                )
            r_full = max(r_full, full_n + 1)
            r_audio = max(r_audio, aud_n + 2)
            max_ws = max(max_ws, prefix_rows + chunk_rows[c])
        for nxt in range(1, num_chunks):
            r_full = max(r_full, len(plan.cached_history_indices(nxt)))
        fixed_keys = []
        fixed_rows = {}
        for key in (GLOBAL_KEY, REFERENCE_KEY, *(
            prompt_key(s) for s in range(len(plan.prompt_position_ids))
        )):
            try:
                rows = int(plan.entry_position_ids(key).shape[0])
            except Exception:
                continue
            if rows <= 0:
                continue
            fixed_keys.append(key)
            fixed_rows[key] = rows
        if resident:
            # Reserve the complete sliding window even for a short first
            # utterance. Only capacity changes, never the actual prefix rows.
            policy = plan.policy
            max_audio = max(max_audio, 58)  # stereo, ceil(17 * 40 / 24)
            max_full = max(max_full, policy.chunk_size * plan.rows_per_frame + max_audio)
            r_full = max(r_full, policy.latest_chunk_num)
            extra = policy.audio_latest_chunk_num - policy.latest_chunk_num
            r_audio = max(r_audio, extra + 2)
            max_ws = max(max_ws, sum(fixed_rows.values()) + r_full * max_full + extra * max_audio)
        return (chunk_rows, audio_rows, max_full, max_audio, r_full, r_audio,
                max_ws, fixed_keys, fixed_rows)

    def ensure_arena(self, batch: int, heads: int, channels: int, device, *, geometry=None) -> None:
        if self._arena_ready:
            return
        device = torch.device(device)
        (chunk_rows, audio_rows, max_full, max_audio, r_full, r_audio,
         max_ws, fixed_keys, fixed_rows) = geometry or self._compute_arena_geometry()
        self._max_full_rows = max_full
        self._max_audio_rows = max_audio
        self._n_full_slots = r_full
        self._n_audio_slots = r_audio
        self._max_workspace_len = max_ws
        self._arena_hd = heads * channels
        self._fixed_keys = fixed_keys
        self._fixed_rows = fixed_rows
        self._free_full = list(range(r_full))
        self._free_audio = list(range(r_audio))
        self._entry_loc = {}

        def _prod(shape):
            n = 1
            for x in shape:
                n *= x
            return n

        def make_block_specs():
            q_total = 0
            s_total = 0

            def add_q(shape):
                nonlocal q_total
                off = q_total
                q_total += _prod(shape)
                return off, tuple(shape)

            def add_s(shape):
                nonlocal s_total
                off = s_total
                s_total += _prod(shape)
                return off, tuple(shape)

            layout = {"full_q": (add_q((r_full, max_full, heads, channels)),
                                 add_q((r_full, max_full, heads, channels))),
                      "full_s": (add_s((r_full, 1, heads, channels)),
                                 add_s((r_full, 1, heads, channels))),
                      "audio_q": (add_q((r_audio, max_audio, heads, channels)),
                                  add_q((r_audio, max_audio, heads, channels))),
                      "audio_s": (add_s((r_audio, 1, heads, channels)),
                                  add_s((r_audio, 1, heads, channels)))}
            fixed_offsets = {}
            for key in fixed_keys:
                rows = fixed_rows[key]
                fixed_offsets[key] = (
                    add_q((1, rows, heads, channels)),
                    add_s((1, 1, heads, channels)),
                    add_q((1, rows, heads, channels)),
                    add_s((1, 1, heads, channels)),
                )
            return layout, fixed_offsets, q_total, s_total

        layout, fixed_offsets, q_per_block, s_per_block = make_block_specs()
        self._layout = layout
        self._fixed_offsets = fixed_offsets
        self._q_per_block = q_per_block
        self._s_per_block = s_per_block
        # ONE int8 buffer + ONE fp16 buffer for ALL blocks: 2 cudaMallocs total
        # (Windows cudaMalloc is slow; per-block allocations cost ~15 s).
        if self.sage_layout != 'off':
            if (self.sage_layout not in ('int8', 'fp8', 'anchor', 'frozen') or batch != 1 or channels != 128
                    or _os.getenv('REALITA_ATTN', 'sage') != 'sage'
                    or _os.getenv('REALITA_FAST_KERNELS', '1') == '0'
                    or self._template_dtype != torch.bfloat16
                    or torch.cuda.get_device_capability(device) != (12, 0)):
                raise ValueError('Sage layout requires a supported mode, sm120, BF16 fast kernels and Sage NHD D=128')
            from .sage_layout import validate_backend
            validate_backend()
            max_ws = (max_ws + 63) // 64 * 64
            if self.sage_layout in ('anchor', 'frozen'):
                from .sage_prefix import PrefixBank
                from .transformer import ROPED_KV, _can_store_roped
                if not ROPED_KV or not _can_store_roped(self) or max_ws > 8192:
                    raise ValueError('Anchor reuse requires fixed RoPE and at most 8192 KV rows')
                self.bank = PrefixBank(self.num_blocks, max_ws, heads, device,
                                       frozen_mean=self.sage_layout == 'frozen')
        storage = torch.float8_e4m3fn if self.sage_layout == 'fp8' else torch.int8
        qbuf_all = torch.empty(q_per_block * self.num_blocks, dtype=storage, device=device)
        sbuf_all = torch.empty(s_per_block * self.num_blocks,
                               dtype=torch.float16, device=device)

        def make_block(bi):
            qbase = bi * q_per_block
            sbase = bi * s_per_block

            def q_tensor(spec):
                off, shape = spec
                n = _prod(shape)
                return qbuf_all[qbase + off:qbase + off + n].view(shape)

            def s_tensor(spec):
                off, shape = spec
                n = _prod(shape)
                return sbuf_all[sbase + off:sbase + off + n].view(shape)

            entry = {
                "_qbase": qbuf_all[qbase:qbase + q_per_block],
                "_sbase": sbuf_all[sbase:sbase + s_per_block],
                "full_k": q_tensor(layout["full_q"][0]),
                "full_v": q_tensor(layout["full_q"][1]),
                "full_sk": s_tensor(layout["full_s"][0]),
                "full_sv": s_tensor(layout["full_s"][1]),
                "audio_k": q_tensor(layout["audio_q"][0]),
                "audio_v": q_tensor(layout["audio_q"][1]),
                "audio_sk": s_tensor(layout["audio_s"][0]),
                "audio_sv": s_tensor(layout["audio_s"][1]),
                "fixed": {},
            }
            for key in fixed_keys:
                qk_s, sk_s, qv_s, sv_s = fixed_offsets[key]
                entry["fixed"][key] = (
                    q_tensor(qk_s), s_tensor(sk_s),
                    q_tensor(qv_s), s_tensor(sv_s),
                )
            return entry

        self._arena_bufs = [make_block(bi) for bi in range(self.num_blocks)]
        # preallocated workspaces sized to the plan's max joined length
        dtype = torch.bfloat16 if self._template_dtype is None else self._template_dtype
        self._key_workspace = torch.empty(
            (batch, max_ws, heads, channels), dtype=dtype, device=device)
        self._value_workspace = torch.empty_like(self._key_workspace)
        if self.sage_layout == "int8" and _os.getenv("REALITA_K_SUM") == "1":
            from .k_mean import ROWS, WIDTH
            props = torch.cuda.get_device_properties(device)
            if (heads != 56 or props.multi_processor_count != 170
                    or props.max_threads_per_multi_processor != 1536
                    or not torch.__version__.startswith("2.11.")):
                raise ValueError("K reduction requires the validated torch 2.11 RTX 5090 layout")
            if max_ws >= 3979:
                self.k_sums = torch.empty((self.num_blocks, ROWS, WIDTH), device=device,
                                          dtype=torch.float32)
        # The changing V tail is reduced separately on subsequent steps.
        if self.sage_layout == "int8" and _os.getenv("REALITA_V_PEAK") == "1":
            self.v_peaks = torch.empty((self.num_blocks, heads, channels),
                                       device=device, dtype=torch.float32)
        # Optional private rotated K workspaces still use a fresh full mean.
        layers = min(self.num_blocks, int(_os.getenv("REALITA_K_LAYERS", "0")))
        if layers > 0 and self.sage_layout == "int8":
            self.rotated_keys = torch.empty((layers, *self._key_workspace.shape),
                                            dtype=dtype, device=device)
        # preallocated metadata staging: async pinned H2D avoids the sporadic
        # ~0.3s blocking small-tensor copies seen with fresh torch.tensor(..., cuda)
        self._meta_gpu = torch.empty(
            (self._meta_cap, self._meta_max_seg, 6),
            dtype=torch.int64, device=device)
        try:
            self._meta_pin = torch.empty(
                (self._meta_cap, self._meta_max_seg, 6), dtype=torch.int64, pin_memory=True)
        except Exception:
            self._meta_pin = None
        self._meta_count = 0
        self._arena_ready = True
        mb = sum(
            (b["full_k"].numel() + b["full_v"].numel()
             + b["audio_k"].numel() + b["audio_v"].numel()) // (1024 * 1024)
            for b in self._arena_bufs)
        print(f'CompressedKVCache arena: R_full={r_full} max_rows={max_full} '
              f'R_audio={r_audio} max_audio={max_audio} workspace={max_ws} '
              f'kv_storage={storage} full_and_audio={mb}MiB vram {torch.cuda.memory_allocated() / 1e9:.2f} GB',
              flush=True)

    def _ensure_arena_from_key(self, template: torch.Tensor, block_idx: int):
        # fallback lazy init for callers that don't call ensure_arena()
        batch, _, heads, channels = template.shape
        self.ensure_arena(batch, heads, channels, template.device)

    def row_map(self, locs, device):
        rows = self._row_maps.get(locs)
        if rows is None:
            parts = []
            for loc in locs:
                qk, qv, sk, sv = self._loc_row_offsets(loc)
                i = torch.arange(loc[2], dtype=torch.int32)
                parts.append(torch.stack((i+qk, i+qv, torch.full_like(i, sk),
                                          torch.full_like(i, sv)), dim=1))
            rows = self._row_maps[locs] = torch.cat(parts).to(device)
        return rows

    def _loc_row_offsets(self, loc):
        pool, slot, rows = loc
        hd = self._arena_hd
        L = self._layout
        if pool == "full":
            mf = self._max_full_rows
            return (L["full_q"][0][0] // hd + slot * mf,
                    L["full_q"][1][0] // hd + slot * mf,
                    L["full_s"][0][0] // hd + slot,
                    L["full_s"][1][0] // hd + slot)
        if pool == "audio":
            ma = self._max_audio_rows
            return (L["audio_q"][0][0] // hd + slot * ma,
                    L["audio_q"][1][0] // hd + slot * ma,
                    L["audio_s"][0][0] // hd + slot,
                    L["audio_s"][1][0] // hd + slot)
        specs = self._fixed_offsets[slot]
        return (specs[0][0] // hd, specs[2][0] // hd,
                specs[1][0] // hd, specs[3][0] // hd)

    def _get_meta(self, prefix_keys, device):
        sig = (str(device), tuple((k, self._entry_loc.get(k)) for k in prefix_keys))
        got = self._meta_cache.get(sig)
        if got is not None:
            return got
        vals = []
        dst = 0
        nseg = 0
        for k in prefix_keys:
            loc = self._entry_loc[k]
            rows = int(loc[2])
            qk, qv, sk, sv = self._loc_row_offsets(loc)
            vals.extend((dst, rows, qk, qv, sk, sv))
            dst += rows
            nseg += 1
        if (self._meta_gpu is not None and nseg <= self._meta_max_seg
                and self._meta_count < self._meta_cap):
            slot = self._meta_count
            self._meta_count += 1
            if self._meta_pin is not None:
                self._meta_pin[slot, :nseg].copy_(
                    torch.tensor(vals, dtype=torch.int64).view(nseg, 6))
                self._meta_gpu[slot, :nseg].copy_(
                    self._meta_pin[slot, :nseg], non_blocking=True)
            else:
                self._meta_gpu[slot, :nseg].copy_(
                    torch.tensor(vals, dtype=torch.int64).view(nseg, 6),
                    non_blocking=False)
            meta = self._meta_gpu[slot, :nseg]
        else:
            meta = torch.tensor(vals, dtype=torch.int64, device=device).view(nseg, 6)
        got = (meta, dst, nseg)
        self._meta_cache[sig] = got
        return got

    def _views(self, block_idx: int, loc):
        pool, slot, rows = loc
        b = self._arena_bufs[block_idx]
        if pool == "full":
            return (b["full_k"][slot:slot + 1, :rows],
                    b["full_sk"][slot:slot + 1],
                    b["full_v"][slot:slot + 1, :rows],
                    b["full_sv"][slot:slot + 1])
        if pool == "audio":
            return (b["audio_k"][slot:slot + 1, :rows],
                    b["audio_sk"][slot:slot + 1],
                    b["audio_v"][slot:slot + 1, :rows],
                    b["audio_sv"][slot:slot + 1])
        if pool == "fixed":
            return b["fixed"][slot]
        raise ValueError(pool)

    def _alloc_entry(self, key, rows: int):
        kind, index = key
        if key in self._fixed_rows:
            if rows > self._fixed_rows[key]:
                raise RuntimeError(f'fixed entry {key} rows {rows} > arena {self._fixed_rows[key]}')
            loc = ("fixed", key, rows)
            self._entry_loc[key] = loc
            return loc
        if kind == "chunk":
            if rows > self._max_full_rows:
                raise RuntimeError(f'chunk rows {rows} > arena max {self._max_full_rows}')
            if not self._free_full:
                raise RuntimeError('full slot pool exhausted')
            slot = self._free_full.pop()
            loc = ("full", slot, rows)
            self._entry_loc[key] = loc
            return loc
        if kind == "audio_chunk":
            if rows > self._max_audio_rows:
                raise RuntimeError(f'audio rows {rows} > arena max {self._max_audio_rows}')
            if not self._free_audio:
                raise RuntimeError('audio slot pool exhausted')
            slot = self._free_audio.pop()
            loc = ("audio", slot, rows)
            self._entry_loc[key] = loc
            return loc
        return None

    def _free_entry_loc(self, key):
        loc = self._entry_loc.pop(key, None)
        if loc is None:
            return None
        pool, slot, rows = loc
        if pool == "full":
            self._free_full.append(slot)
        elif pool == "audio":
            self._free_audio.append(slot)
        return loc

    # ---- lifecycle (identical semantics to upstream) ----

    def prepare(self, entry_key, prefix_keys, *, persist: bool) -> None:
        self.prefix_phase = None
        self.reuse_keys = ((self.rotated_keys is not None or self.v_peaks is not None or self.k_sums is not None)
                           and not persist
                           and entry_key[0] == "noisy" and self._entry_key == entry_key
                           and self._prefix_keys == prefix_keys)
        if self.bank is not None and entry_key[0] == 'noisy' and not persist:
            # Same plan, current chunk and ordered keys imply immutable positions
            # and slots until finish_chunk. Invalidation also runs between requests.
            hit = self._entry_key == entry_key and self._prefix_keys == prefix_keys
            self.prefix_phase = 'hit' if hit else 'fill'
        if len(set(prefix_keys)) != len(prefix_keys):
            raise ValueError("cache prefix contains duplicate entries")
        if entry_key in prefix_keys:
            raise ValueError("cache entry cannot appear in its own prefix")
        is_prompt = entry_key[0] == "prompt"
        if is_prompt and any(key[0] == "prompt" for key in prefix_keys):
            raise ValueError("motion prompts cannot attend another motion prompt")
        missing = [key for key in prefix_keys if key not in self._buffers[0]]
        if missing:
            raise RuntimeError(f"cache prefix is missing entries: {missing}")
        if persist:
            if is_prompt:
                for block in self._buffers:
                    for key in tuple(block):
                        if key[0] == "prompt":
                            del block[key]
            elif entry_key in self._buffers[0]:
                raise RuntimeError(f"cache entry already exists: {entry_key}")
        self._prefix_keys = prefix_keys
        self._entry_key = entry_key
        self._persist = persist

    def begin_condition(self) -> None:
        if self._entry_key is None:
            raise RuntimeError("cache was not prepared for condition input")

    def begin_chunk(self, chunk_index: int) -> None:
        if self._entry_key is None:
            raise RuntimeError("cache was not prepared for chunk input")

    def prefix_position_ids(self, current_chunk_index: int) -> torch.Tensor:
        # device-cached: CUDA graph capture forbids CPU->CUDA copies inside forward;
        # content is constant for a given prefix composition so caching is exact.
        sig = (self._prefix_keys, current_chunk_index)
        if getattr(self, '_ppid_sig', None) != sig:
            t = self.plan.prefix_position_ids(self._prefix_keys, current_chunk_index)
            self._ppid_dev = t.to(self._key_workspace.device, non_blocking=True)
            self._ppid_sig = sig
        return self._ppid_dev

    def condition_prefix_position_ids(self) -> torch.Tensor:
        positions = [self.plan.entry_position_ids(key) for key in self._prefix_keys]
        return (
            torch.cat(positions)
            if positions
            else self.plan.global_position_ids.new_empty((0, 3))
        )

    # ---- core read/write path ----

    def get_and_update_kv_cache(self, key, value, block_idx: int, *, rope=None, write_only=False):
        if key.ndim != 4 or key.shape != value.shape:
            raise ValueError("KV tensors must have matching [B,L,H,D] shapes")
        if not 0 <= block_idx < self.num_blocks:
            raise IndexError(f"invalid transformer block {block_idx}")
        if self._entry_key is None:
            raise RuntimeError("cache was not prepared")
        if not self._arena_ready:
            batch, _, heads, channels = key.shape
            self._template_dtype = key.dtype
            self.ensure_arena(batch, heads, channels, key.device)
        block = self._buffers[block_idx]

        # persist current entry compressed (write-once per chunk at clean step;
        # noisy steps do not persist — same as upstream persist flag semantics)
        if self._persist:
            if _TIMING:
                import time as _t
                _t0 = _t.perf_counter()
            loc = self._entry_loc.get(self._entry_key)
            if loc is None:
                loc = self._alloc_entry(self._entry_key, key.shape[1])
            if loc is not None:
                qk, sk, qv, sv = self._views(block_idx, loc)
                if self.sage_layout == 'fp8':
                    from .sage_layout import persist
                    persist(key, value, qk, qv)
                else:
                    quantize_kv_per_channel_into(key, qk, sk)
                    quantize_kv_per_channel_into(value, qv, sv)
                block[self._entry_key] = (qk, sk, qv, sv)
            else:
                # unknown key kind fallback: dynamic storage
                qk, sk = quantize_kv_per_channel(key)
                qv, sv = quantize_kv_per_channel(value)
                block[self._entry_key] = (qk, sk, qv, sv)
            if _SAGE_INT8:
                # fp8 e4m3 scale-free storage (locavatar arch): no scale coupling,
                # uniform per-element precision. key arrives roped (store_roped required).
                se = self._sage_entries[block_idx]
                # Clamp to avoid NaNs in the legacy direct-attention mirror.
                se[self._entry_key] = (key.clamp(-448, 448).to(torch.float8_e4m3fn).contiguous(),
                                       value.clamp(-448, 448).to(torch.float8_e4m3fn).contiguous())
            if _TIMING:
                self._t_quant += _t.perf_counter() - _t0
                self._n_quant += 1

        if write_only:
            assert self._persist
            return None
        start = sum(block[item][0].shape[1] for item in self._prefix_keys)
        end = start + key.shape[1]
        if not self._prefix_keys:
            return key, value, start, end

        if self.sage_layout != 'off':
            from .sage_layout import assemble
            # Cache only row addresses. Chunk eviction changes slot ownership
            # and values, so gather the current bytes on every replay.
            rows = self.graph_rows
            if rows is None:
                rows = self.row_map(tuple(self._entry_loc[k] for k in self._prefix_keys), key.device)
            b = self._arena_bufs[block_idx]
            # Restart at the last complete K block. V permutation divides 64.
            self.prefix_cut = start // 64 * 64 if self.prefix_phase == 'hit' else 0
            wk = self._key_workspace
            skip = 0
            if (rope is not None and self.rotated_keys is not None
                    and block_idx < len(self.rotated_keys) and not self._persist
                    and self._entry_key[0] == "noisy"):
                wk = self.rotated_keys[block_idx]
                skip = start if self.reuse_keys else 0
            # Prefix rows remain unchanged until finish_chunk. Clean KV and
            # condition forwards have their own histories and cannot reuse it.
            peak = None
            if (self.v_peaks is not None and not self._persist
                    and self._entry_key[0] == "noisy"):
                peak = self.v_peaks[block_idx]
            k, vt = assemble(b['_qbase'], b['_sbase'], rows[self.prefix_cut:], key, value,
                             wk, self._value_workspace, rope=rope, skip_k=skip,
                             v_peak=peak, hit=self.reuse_keys)
            return k, vt, start, end

        # Fast path: one fused gather+dequant launch per block into the shared
        # preallocated workspaces (replaces per-prefix-entry loop: at steady
        # state up to ~10 entries x 2 kernels x 50 blocks per forward).
        if (self._arena_ready and key.dtype == torch.bfloat16
                and all(k in self._entry_loc
                        and self._entry_loc[k] is not None
                        for k in self._prefix_keys)):
            meta, total, nseg = self._get_meta(self._prefix_keys, key.device)
            assert total == start
            self._ensure_workspaces(end, key)
            b = self._arena_bufs[block_idx]
            h, d = key.shape[2], key.shape[3]
            gather_dequant_kv_workspace(
                b["_qbase"], b["_sbase"], meta, nseg,
                self._key_workspace, self._value_workspace,
                key, value, total, h, d,
            )
            return (self._key_workspace[:, :end],
                    self._value_workspace[:, :end], start, end)

        # Fallback: per-entry dequantization into preallocated shared workspace
        self._ensure_workspaces(end, key)
        offset = 0
        for item in self._prefix_keys:
            qk, sk, qv, sv = block[item]
            n = qk.shape[1]
            dequant_kv_into(qk, sk, self._key_workspace[:, offset:offset + n])
            dequant_kv_into(qv, sv, self._value_workspace[:, offset:offset + n])
            offset += n
        self._key_workspace[:, offset:end].copy_(key)
        self._value_workspace[:, offset:end].copy_(value)
        return self._key_workspace[:, :end], self._value_workspace[:, :end], start, end

    def _ensure_workspaces(self, length: int, template: torch.Tensor) -> None:
        batch, _, heads, channels = template.shape
        dtype = template.dtype
        ws = self._key_workspace
        if (
            ws is None
            or ws.device != template.device
            or ws.dtype != dtype
            or (ws.shape[0], *ws.shape[2:]) != (batch, heads, channels)
            or ws.shape[1] < length
        ):
            capacity = max(length, self._max_workspace_len,
                           ws.shape[1] * 2 if ws is not None else length)
            self._key_workspace = torch.empty(
                (batch, capacity, heads, channels),
                device=template.device, dtype=dtype)
            self._value_workspace = torch.empty_like(self._key_workspace)

    # ---- eviction (identical semantics to upstream) ----

    def finalize_condition(self) -> None:
        keep = set(self.plan.fixed_keys())
        for block in self._buffers:
            for key in tuple(block):
                if key[0] in {"global", "reference"} and key not in keep:
                    del block[key]
                    if key in self._entry_loc and key not in keep:
                        self._entry_loc.pop(key, None)
        self._invalidate()

    def finish_chunk(self, chunk_index: int) -> None:
        next_chunk = chunk_index + 1
        keep_full = set()
        keep_audio = set()
        if next_chunk < self.plan.num_chunks:
            keep_full = set(self.plan.cached_history_indices(next_chunk))
            keep_audio = set(self.plan.recent_audio_indices(next_chunk)) - keep_full

        for entry in tuple(self._buffers[0]):
            kind, index = entry
            if kind == "chunk" and index not in keep_full:
                if index in keep_audio:
                    rows = self.plan.chunk_audio_row_slice(index)
                    audio_key = audio_chunk_key(index)
                    rows_n = rows.stop - rows.start
                    audio_loc = self._alloc_entry(audio_key, rows_n)
                    for b, block in enumerate(self._buffers):
                        qk, sk, qv, sv = block.pop(entry)
                        if audio_loc is not None:
                            aqk, ask, aqv, asv = self._views(b, audio_loc)
                            # Scales are per-channel [B,1,H,D] and row-independent:
                            # trimming to audio rows keeps them whole.
                            aqk.copy_(qk[:, rows])
                            ask.copy_(sk)
                            aqv.copy_(qv[:, rows])
                            asv.copy_(sv)
                            block[audio_key] = (aqk, ask, aqv, asv)
                        else:
                            block[audio_key] = (
                                qk[:, rows].clone(), sk.clone(),
                                qv[:, rows].clone(), sv.clone(),
                            )
                    self._free_entry_loc(entry)
                else:
                    for block in self._buffers:
                        del block[entry]
                    self._free_entry_loc(entry)
            elif kind == "audio_chunk" and index not in keep_audio:
                for block in self._buffers:
                    del block[entry]
                self._free_entry_loc(entry)
        if _SAGE_INT8:
            self._sage_finish_chunk_mirror()
        self._invalidate()

    def _sage_finish_chunk_mirror(self) -> None:
        """Mirror finish_chunk entry lifecycle in the fp8 store. fp8 is scale-free
        so aged audio slices are just row slices of the fp8 entries."""
        live = set(self._buffers[0])
        for bi in range(self.num_blocks):
            se = self._sage_entries[bi]
            for key in tuple(se):
                if key not in live:
                    del se[key]
            for key in live:
                if key in se or key[0] != "audio_chunk":
                    continue
                # freshly aged audio slice: fp8 is scale-free so rows slice directly
                # from the per-channel audio entry via one dequant hop
                qk, sk, qv, sv = self._buffers[bi][key]
                rows = qk.shape[1]
                kd = torch.empty((1, rows, qk.shape[2], qk.shape[3]), dtype=torch.bfloat16, device=qk.device)
                vd = torch.empty_like(kd)
                dequant_kv_into(qk, sk, kd)
                dequant_kv_into(qv, sv, vd)
                se[key] = (kd.to(torch.float8_e4m3fn).contiguous(),
                           vd.to(torch.float8_e4m3fn).contiguous())

    def _sage_store_roped_ok(self) -> bool:
        try:
            return (int(self.plan.segment_starts.numel()) == 1
                    and self.plan.num_chunks <= self.plan.policy.media_rope_max_chunk_offset + 1)
        except Exception:
            return False

    def sage_segments(self, block_idx: int):
        """Return [(k_fp8, v_fp8), ...] for current prefix entries in insertion
        order, or None if any prefix entry lacks fp8 format."""
        segs = []
        for key in self._prefix_keys:
            got = self._sage_entries[block_idx].get(key)
            if got is None:
                return None
            segs.append(got)
        return segs

    def _invalidate(self) -> None:
        self._workspace_prefix = None
        self._workspace_prefix_len = 0
        self._prefix_keys = ()
        self._entry_key = None
        self._persist = False

    def clear(self, *, retain_arena=False) -> None:
        if _TIMING:
            print(f'[cache timing] quantize calls={self._n_quant} wall={self._t_quant:.3f}s')
        self._buffers = [{} for _ in range(self.num_blocks)]
        self._sage_entries = [{} for _ in range(self.num_blocks)]
        if self._arena_ready:
            self._free_full = list(range(self._n_full_slots))
            self._free_audio = list(range(self._n_audio_slots))
            self._entry_loc = {}
            self._ppid_sig = None
            if retain_arena:
                self._invalidate()
                return
            self.rotated_keys = None
            self.k_sums = None
            self.v_peaks = None
            self._meta_cache.clear()
            self._key_workspace = None
            self._value_workspace = None
        else:
            self._buffers.clear()
            self._key_workspace = None
            self._value_workspace = None
        self._invalidate()
