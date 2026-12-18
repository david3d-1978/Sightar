# Sightar · 心可达

**A local talking avatar studio for Windows.** Turn a portrait and a recording into a video, or have a two-way voice conversation with the same character.

[简体中文](README.zh-CN.md) · **v0.1.0 Beta** · Windows x64 · Tested on RTX 5090 · [Setup guide](docs/beta-install.md)

[Watch the 16-second demo](https://github.com/david3d-1978/Sightar/releases/download/v0.1.0-beta/Sightar-Demo.mp4) · [Xiaoya speaking · 512 × 704](https://github.com/david3d-1978/Sightar/releases/download/v0.1.0-beta/Xiaoya.mp4)

## Vidu S3 on one RTX 5090

**45.73 fps at 384 × 640 in steady-state inference** on a single RTX 5090. Two 8-second runs reached **45.17** and **46.31 fps** across nine overlapping 12-frame windows per run (backbone indices 8–16). This measures the NVFP4 backbone, refiner and LightVAE pipeline after warmup, excluding startup and file export.

### 180-second video generation

**32.98 fps steady state · 32.77 fps over 180 seconds** at the default 512 × 704 resolution with KV 13. Sightar generated 4,320 frames in **131.81 seconds** for a three-minute video at 24 fps.

| Resolution | Steady fps | Full 180 s fps | Generation time | Peak allocated VRAM |
| --- | ---: | ---: | ---: | ---: |
| 480 × 640 | 34.05 | 33.72 | 128.09 s | 21.36 GiB |
| **512 × 704** | **32.98** | **32.77** | **131.81 s** | **20.27 GiB** |
| 544 × 736 | 29.10 | 28.89 | 149.56 s | 23.46 GiB |
| 576 × 768 | 25.65 | 25.49 | 169.46 s | 24.35 GiB |

Measured after warmup with one portrait and a 3-second audio clip repeated 60 times. Steady fps uses the last 4,080 frames after the first 10 seconds of output. Full-run fps includes the first batch, RGB transfer and MP4 encoding. These are video generation rates, not Live Chat throughput. Playback is 24 fps.

Each row is a separate recorded run. Cache and KV settings varied across runs. VRAM is peak PyTorch allocation in the video process. Higher resolutions may exceed the available memory during chat. [Benchmark script](experiments/vidu-s3-nvfp4/scripts/bench_sizes.py) · [Live Chat measurements](docs/beta-regression.md)

[![Avatar Studio](https://github.com/david3d-1978/Sightar/releases/download/v0.1.0-beta/en-studio.png)](https://github.com/david3d-1978/Sightar/releases/download/v0.1.0-beta/Sightar-Demo.mp4)

> **Before installing Vidu S3** · The pinned agreement excludes the EU, UK, US and Republic of Korea unless you hold applicable separate written authorization. Read the [agreement and acceptable use policy](licenses/Vidu-S3-LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md). The MIT license covers original Sightar code only.

[Beta release notes](docs/release-v0.1.0-beta.md) · [Model reuse](docs/qwen-install.md) · [Performance](docs/beta-regression.md)

[Download v0.1.0 Beta](https://github.com/david3d-1978/Sightar/releases/tag/v0.1.0-beta)

## Two ways to use an avatar

| Studio | Live Chat |
| --- | --- |
| Choose an avatar, drop in a speech recording or a song, then generate and watch the result as it streams. | Choose a character, enable the microphone and speak. Start talking during a reply to interrupt it. |
| Use automatic performance direction, edit timed cues or import a Director timeline. Replay and seek through completed videos. | Local speech recognition, a language model and a streaming voice synthesizer drive the video. The avatar stays animated between turns. |

Each avatar keeps its portrait crop, persona, visual description and voice. The **Videos** page stores finished work locally. Switch between English and Simplified Chinese in the header. The browser remembers your choice.

| Live Chat | Avatar library |
| --- | --- |
| ![Live Chat](https://github.com/david3d-1978/Sightar/releases/download/v0.1.0-beta/en-chat.png) | ![Avatar library](https://github.com/david3d-1978/Sightar/releases/download/v0.1.0-beta/en-avatars.png) |

<details>
<summary>Settings · Video library</summary>

![Settings](https://github.com/david3d-1978/Sightar/releases/download/v0.1.0-beta/en-settings.png)

![Video library](https://github.com/david3d-1978/Sightar/releases/download/v0.1.0-beta/en-works.png)

</details>

## Quick start

Use Windows x64, Git, [uv](https://docs.astral.sh/uv/), a recent NVIDIA driver supporting CUDA 13 and Vulkan, and a short writable project path. The default NVFP4 backend targets SM120. The tested configuration is a single RTX 5090 with 32 GiB VRAM. Other GPUs and operating systems are unverified.

The installer downloads third-party software and weights. Review [the terms and territory restrictions](THIRD_PARTY_NOTICES.md) before installation. Allow about 20 GiB for Vidu weights and another 30 GiB for the Qwen build, plus Python environments, chat models, caches and output.

From PowerShell in the project directory, run

```powershell
.\setup_sightar.bat
.\setup_sightar.bat --verify
.\start_sightar.bat
```

The installer asks for Vidu S3 consent before installing dependencies or fetching Vidu files. Enter `R` to read the full terms. Type `ACCEPT` only if you agree and are eligible. Press Enter to cancel the entire setup. Consent applies to this run only. Offline verification needs no acceptance prompt.

Open [Sightar](http://127.0.0.1:8765/). Initial compilation and standby video generation can take several minutes. Wait until the models are ready.

- **Source checkout** starts with an empty library. Open **Avatars**, add a portrait, adjust the crop, choose a voice and save.
- **Preset edition** includes three characters and two reference voices. 小雅同学 is selected on first use in Studio and Live Chat. The Videos library starts empty.
- **Existing installation** keeps saved profiles and recordings. Do not replace your data directory with another installation's database.

For a UI preview without loading the video model, use `start_sightar.bat --on-demand`. For offline export, stop the gateway first and supply your own files.

```powershell
.\.venv\Scripts\python.exe -m apps.render --image portrait.jpg --audio speech.wav --output demo.mp4
```

## Engines and local data

| Component | Default or option |
| --- | --- |
| Video | Vidu S3 Avatar Mini NVFP4, 512 × 704, KV 13. Try `--vidu-width 480` for lower VRAM use. Realita H3 is a separate optional installation. |
| Speech and conversation | SenseVoice, Qwen3-1.7B through llama.cpp, local voices and optional per-avatar Qwen3-TTS cloning |
| Storage | Personal library and video output under `data/`. Model files, runtimes and build caches stay outside Git. |

The first install needs internet access. Inference defaults to local services. Configuring an external language model may send conversation text to that endpoint. Keep the gateway on localhost. Use only media and voices you are authorized to use, and disclose synthetic content.

[Video installation](docs/vidu-install.md) · [Voice installation and model reuse](docs/qwen-install.md) · [Architecture](docs/35-platform.md) · [Measured performance and limitations](docs/beta-regression.md)

**Beta limits.** The player targets 24 fps. A response within two seconds is not guaranteed. Warmup, background GPU load, speech pauses and room echo affect latency and interruption accuracy. The regression tests use simulated microphone input.

## License

Original Sightar code is [MIT licensed](LICENSE). Third-party components, models, voices, portraits and generated media have separate terms. **This product is based on Vidu S3.** Read [Third-party notices](THIRD_PARTY_NOTICES.md) before use or redistribution.
