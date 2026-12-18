"""FastTensorReader — manual byte-level safetensors reader for direct-GPU loading.

Why this exists (docs/05): safetensors 0.8.0 safe_open(device='cuda') on Windows
produces DETERMINISTIC weight corruption in our loaders (noise videos) with no
error raised; cpu-path is bit-exact correct but pages the whole file through RAM.
The corruption mechanism is inside the library's device path — bypass it entirely.

Format (safetensors): 8-byte LE header length, JSON header, raw tensor data.
We memmap the file (file-backed, does not commit RAM), and for each tensor do an
explicit controlled H2D copy while the mapping is guaranteed alive (we own the
file object for the reader's lifetime — caller must close()).
"""
from __future__ import annotations

import json
import struct

import numpy as np
import torch

_DT = {
    'U8': (torch.uint8, np.uint8),
    'I8': (torch.int8, np.int8),
    'I16': (torch.int16, np.int16),
    'U16': (torch.int16, np.int16),  # rare; treat raw
    'I32': (torch.int32, np.int32),
    'I64': (torch.int64, np.int64),
    'F16': (torch.float16, np.float16),
    'F32': (torch.float32, np.float32),
    'F64': (torch.float64, np.float64),
    'BF16': (torch.bfloat16, np.uint16),  # bf16 has no numpy dtype — view as u16 then bitcast
    'F8_E4M3': (torch.float8_e4m3fn, np.uint8),  # bitcast from raw bytes
    'F8_E5M2': (torch.float8_e5m2, np.uint8),
}


class FastTensorReader:
    """API-compatible with safe_open surface used by our loaders:
    keys(), get_tensor(key) -> cuda tensor, context-manager.
    """

    def __init__(self, path, device='cuda'):
        self._file = open(path, 'rb')
        header_len = struct.unpack('<Q', self._file.read(8))[0]
        self._header = json.loads(self._file.read(header_len))
        self._data_start = 8 + header_len
        self._mmap = np.memmap(path, dtype=np.uint8, mode='r')
        self.device = torch.device(device)

    def keys(self):
        return [k for k in self._header.keys() if k != '__metadata__']

    def __contains__(self, key):
        return key in self._header

    def get_tensor(self, key):
        meta = self._header[key]
        if 'dtype' not in meta:
            raise KeyError(f'{key!r} is not a tensor entry')
        tdtype, ndtype = _DT[meta['dtype']]
        begin, end = meta['data_offsets']
        raw = self._mmap[self._data_start + begin: self._data_start + end]
        arr = raw.view(ndtype).reshape(meta['shape'])
        cpu = torch.from_numpy(np.ascontiguousarray(arr))
        if tdtype in (torch.bfloat16, torch.float8_e4m3fn, torch.float8_e5m2):
            cpu = cpu.view(tdtype)
        elif cpu.dtype != tdtype:
            cpu = cpu.view(tdtype) if cpu.dtype.itemsize == torch.tensor([], dtype=tdtype).element_size() else cpu.to(tdtype)
        return cpu.to(self.device)


    def get_slice(self, key):
        return _Slice(self, key)

    def get_dtype(self, key):
        return self._header[key]['dtype']

    def close(self):
        self._mmap._mmap.close()
        self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class _Slice:
    """Minimal compat for safetensors get_slice used by our loaders:
    get_dtype() and numpy-style slicing __getitem__."""

    def __init__(self, reader, key):
        self._reader = reader
        self._key = key

    def get_dtype(self):
        return self._reader._header[self._key]['dtype']

    def __getitem__(self, index):
        t = self._reader.get_tensor(self._key)
        return t[index]


class safe_open_cuda(FastTensorReader):
    """Back-compat alias with the earlier (failed) sync-fix wrapper signature."""
    pass
