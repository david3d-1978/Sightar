"""Serial DiT graphs sharing one compressed KV arena per model."""
import os
from contextlib import contextmanager
import torch


@contextmanager
def capture_graph(graph, stream, pool=None):
    """Avoid repeatedly flushing both host and device allocators on Windows."""
    if os.getenv('REALITA_KEEP_GRAPH_POOL') != '1':
        with torch.cuda.graph(graph, pool=pool, stream=stream):
            yield
        return
    torch.cuda.synchronize(stream.device)
    with torch.cuda.stream(stream):
        graph.capture_begin(pool=pool)
        try:
            yield
        finally:
            graph.capture_end()


class ChunkGraphRunner:
    def __init__(self, cache, geometry):
        self.cache = cache
        self.geometry = geometry
        self.entries = {}
        self.warm = set()
        self.pool = torch.cuda.graph_pool_handle()
        self.stream = torch.cuda.Stream()
        self.replays = 0
        self.conditions = {}
        self.keep_conditions = False
        self.rolling = cache.sage_layout == 'int8' and os.getenv('REALITA_ROLLING_GRAPH') == '1'

    def restore_condition(self, key, layout, prompt, video, audio):
        """Fixed KV slots aren't overwritten by the rolling history ring."""
        if not self.keep_conditions:
            return False
        cache = self.cache
        inputs = (layout.position_ids, layout.token_tags, prompt, video, audio)
        previous = self.conditions.get(key)
        if previous is None:
            return False
        if not all(
            a is b or (a is not None and b is not None and torch.equal(a, b))
            for a, b in zip(inputs, previous)
        ):
            # Later prefill entries depend on the current prefix. Invalidate
            # before any write, including when a request gets interrupted.
            # Retain already validated parents, so the dictionary always
            # contains a contiguous prefix, even after a failed recompute.
            while key in self.conditions:
                self.conditions.popitem()
            return False
        loc = cache._alloc_entry(key, layout.position_ids.shape[0])
        for i, block in enumerate(cache._buffers):
            block[key] = cache._views(i, loc)
        return True

    def run(self, model, **kwargs):
        cache = self.cache
        tensors = {k: v for k, v in kwargs.items() if torch.is_tensor(v)}
        # Gather kernels specialize on prefix length, segment count and offsets.
        # Metadata is immutable and retained with this arena across requests.
        locations = tuple((k, cache._entry_loc.get(k)) for k in cache._prefix_keys)
        if any(loc is None for _, loc in locations):
            return model(**kwargs)
        condition = kwargs['streaming_mode'] == 'condition'
        cache_only = kwargs.get('cache_only', False)
        positions = (cache.condition_prefix_position_ids().to(kwargs['position_ids'].device)
                     if condition else cache.prefix_position_ids(kwargs['chunk_index']))
        if condition:
            kwargs['condition_prefix'] = positions
        # Bind the actual destination before keying the graph. Replay cannot
        # run the Python registration in get_and_update_kv_cache.
        dest = None
        if cache._persist:
            dest = cache._alloc_entry(cache._entry_key, kwargs['position_ids'].shape[0])
            if dest is None:
                return model(**kwargs)
        # INT8 gather reads all source offsets from one tensor. Hold only its
        # length static and refresh its contents when the ring rotates.
        rows = None
        layout_key = locations
        if self.rolling and not condition and locations:
            rows = cache.row_map(tuple(loc for _, loc in locations), positions.device)
            layout_key = rows.size(0)
        # A single resident arena may now serve both fixed and rolling RoPE.
        # Their captured KV writes and gathers must remain distinct.
        fixed_rope = cache._sage_store_roped_ok()
        key = (fixed_rope, condition, cache_only, cache.prefix_phase, cache.reuse_keys, dest, layout_key, tuple((k, v.shape, v.dtype) for k, v in tensors.items()),
               cache._key_workspace.data_ptr(), cache._value_workspace.data_ptr())
        ent = self.entries.get(key)
        if ent is None:
            if len(self.entries) >= (64 if self.rolling else 34):
                return model(**kwargs)
            if key not in self.warm:
                self.warm.add(key)
                self.stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(self.stream):
                    out = model(**kwargs)
                torch.cuda.current_stream().wait_stream(self.stream)
                if out is not None:
                    out.sample.record_stream(torch.cuda.current_stream())
                    out.audio_sample.record_stream(torch.cuda.current_stream())
                return out
            static = {k: v.clone() for k, v in tensors.items()}
            graph = torch.cuda.CUDAGraph()
            static_rows = rows.clone() if rows is not None else None
            cache.graph_rows = static_rows
            try:
                with capture_graph(graph, self.stream, self.pool):
                    out = model(**{**kwargs, **static})
            finally:
                cache.graph_rows = None
            ent = self.entries[key] = graph, static, positions, out, static_rows
        elif dest is not None:
            for i, block in enumerate(cache._buffers):
                block[cache._entry_key] = cache._views(i, dest)
        graph, static, prefix, out, static_rows = ent
        if static_rows is not None:
            static_rows.copy_(rows)
        if prefix is not positions:
            prefix.copy_(positions)
        for k, v in static.items():
            v.copy_(tensors[k])
        graph.replay()
        self.replays += 1
        # Caller immediately negates both samples before the next replay.
        return out
