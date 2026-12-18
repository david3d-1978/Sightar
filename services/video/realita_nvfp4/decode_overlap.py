"""Async VAE decode overlap — decode chunk N on a side CUDA stream while the
main stream runs DiT denoise for chunk N+1.

Design: single worker thread (preserves chunk order), dedicated CUDA stream,
event-based sync with the main compute stream. record_stream protects
cross-stream tensor lifetimes from the caching allocator.
"""
from __future__ import annotations

import concurrent.futures

import torch


class DecodeWorker:
    def __init__(self, device):
        self.device = device
        self.stream = torch.cuda.Stream(device=device)
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self.futures: list[concurrent.futures.Future] = []

    def submit(self, video_decoder, audio_decoder, video, audio):
        """Queue async decode of one chunk. video/audio are GPU tensors whose
        producing work is already enqueued on the current (main) stream."""
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream(self.device))
        video.record_stream(self.stream)
        audio.record_stream(self.stream)

        def job():
            with torch.cuda.stream(self.stream):
                self.stream.wait_event(event)
                vframes = [frames.cpu() for frames in video_decoder.push(video)]
                aaudio = [a.cpu() for _, a in audio_decoder.push(audio)]
            return vframes, aaudio

        self.futures.append(self.executor.submit(job))

    def drain(self):
        """Collect all completed decode results in chunk order."""
        video_out, audio_out = [], []
        for fut in self.futures:
            vframes, aaudio = fut.result()
            video_out.extend(vframes)
            audio_out.extend(aaudio)
        self.futures.clear()
        return video_out, audio_out

    def shutdown(self):
        self.executor.shutdown(wait=True)
