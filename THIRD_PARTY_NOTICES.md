# Sightar · Third-party notices / 第三方声明

**This product is based on Vidu S3.**

The [MIT license](LICENSE) applies to original Sightar contributions. It does not grant rights to upstream code, models, character likenesses, reference audio, or generated media. This inventory distinguishes shipped code from dependencies obtained separately.

## Vidu S3

The [Vidu S3 Community Model License Agreement](licenses/Vidu-S3-LICENSE) governs covered materials. See the accompanying [NOTICE](licenses/Vidu-S3-NOTICE) and [component terms](licenses/Vidu-S3-THIRD_PARTY_NOTICES.md). The pinned [upstream source](https://github.com/shengshu-ai/Vidu-S3/tree/8bbc0e7fa769264212d85b4ab2eb1d3572b6bf85) is downloaded separately. The installer reads the pinned files from the local checkout and applies Sightar changes using scripts/vidu.edits. It checks source hashes before and after adaptation. Changes cover backbone and refiner execution, attention, packed KV, rotary embeddings, refiner affine kernels and video VAE execution. These materials remain subject to their upstream terms.

The pinned agreement excludes the European Union, United Kingdom, United States and Republic of Korea from its applicable territory. It also sets commercial conditions including a revenue threshold, attribution and an acceptable use policy. Review the agreement before installation, distribution or hosted deployment. Do not assume unrestricted worldwide redistribution rights.

固定版本的 Vidu S3 协议将欧盟、英国、美国及韩国排除在适用地域之外。使用与分发相关材料前，请核对地域、商业收入门槛、署名、服务运营和可接受使用要求。安装器从用户本地的固定版本读取原始代码并校验适配前后的哈希。此流程不扩大许可范围。

## Terms by component / 分组件许可

The installation prompt records no identity or location and grants no additional rights. It cannot authorize global redistribution. The pinned Vidu terms cover commercial and non-commercial use. Review sections II–V and Exhibit A for eligibility, attribution, downstream obligations, hosted use and output restrictions. In particular, section IV.7 limits use of outputs for model training. The agreement defines a USD 1 million annual revenue threshold for relevant products and services, including affiliates. Above it, notify the licensor and obtain separate written authorization before continuing commercial exploitation.

安装时的确认不采集身份或位置，也不改变地域和再分发限制。商业产品应显著展示 Vidu S3，向下游提供适用条款。许可方对相关产品与服务的年度总收入设有 100 万美元门槛，计算范围包括关联方。超过门槛须通知许可方并在继续商业利用前取得书面授权。另请留意输出训练限制和 Gemma 组件的下游要求。

| Scope / 范围 | Applicable materials / 对应文件 |
| --- | --- |
| Vidu S3 Avatar Mini, Refiner, LightVAE | [Agreement](licenses/Vidu-S3-LICENSE) · [Original notice](licenses/Vidu-S3-NOTICE) · [Component terms](licenses/Vidu-S3-THIRD_PARTY_NOTICES.md) |
| Wan-derived VAE components | [Apache-2.0](licenses/video-vae-LICENSE.Apache-2.0) · [Notice](licenses/video-vae-NOTICE) |
| Audio VAE and Descript Audio Codec | [Audio VAE](licenses/audio-vae-LICENSE) · [DAC MIT](licenses/audio-vae-LICENSE.DAC-MIT) · [Notice](licenses/audio-vae-NOTICE) |
| Optional Realita H3 | [Inference code](services/video/realita_nvfp4/upstream/LICENSE) · [MiniMax H3 terms](licenses/MINIMAX-H3-LICENSE) where applicable. Check the specific checkpoint before use. 权重按所用模型的许可单独授权。 |

The VAE notices and MiniMax H3 agreement are reproduced from the [LocAvatar license collection](https://github.com/locraftapp/locavatar/tree/main/licenses). Paths inside upstream notices refer to their original repositories.

## Code included in the source tree

- [Vidu S3 single-GPU NVFP4](https://github.com/david3d-1978/vidu-s3-single-gpu-nvfp4) · Windows integration and streaming adaptations. [MIT notice](services/video/vidu_s3_nvfp4/LICENSE).
- [SenseNova Realita](https://github.com/OpenSenseNova/SenseNova-Realita) · optional integration, upstream helpers and packing adaptations. [Apache License 2.0](services/video/realita_nvfp4/upstream/LICENSE). Retain individual copyright headers.
- [Qwen3-TTS-GGUF](https://github.com/HaujetZhao/Qwen3-TTS-GGUF) · Sightar patches engine startup, decoder and speaker interprocess communication. [Upstream MIT notice](licenses/Qwen3-TTS-GGUF-LICENSE). The installer obtains the inference and export sources separately.

## Downloaded separately

| Component | Origin and terms to review |
| --- | --- |
| Video checkpoints and conditioning | [Locraft compact weights](https://huggingface.co/locraftapp/vidu-s3-avatar-mini-int4), [GensPI Vidu-S3](https://huggingface.co/GensPI/Vidu-S3), [wav2vec2](https://huggingface.co/facebook/wav2vec2-base-960h), [Gemma terms](https://ai.google.dev/gemma/terms). See the Vidu notices above. |
| Speech synthesis | [Qwen3-TTS Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base), [optional Solidaxel conversion](https://huggingface.co/Solidaxel/Qwen3-TTS-GGUF), [sherpa-onnx voice models](https://github.com/k2-fsa/sherpa-onnx/releases/tag/tts-models), [Vocos](https://github.com/k2-fsa/sherpa-onnx/releases/tag/vocoder-models). Check each voice's own terms. |
| Speech recognition and language model | [SenseVoice export](https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17), [Qwen3-1.7B-GGUF](https://huggingface.co/Qwen/Qwen3-1.7B-GGUF), [llama.cpp](https://github.com/ggml-org/llama.cpp). |
| Runtimes and kernels | [PyTorch](https://github.com/pytorch/pytorch), [Triton Windows](https://github.com/woct0rdho/triton-windows), [SageAttention Windows](https://github.com/woct0rdho/SageAttention), [Transformers](https://github.com/huggingface/transformers), [ONNX Runtime](https://github.com/microsoft/onnxruntime), [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx), [PyAV](https://github.com/PyAV-Org/PyAV) and [FFmpeg](https://ffmpeg.org/legal.html). Consult installed package licenses and dependency lists in scripts/. |

[LocAvatar](https://github.com/locraftapp/locavatar) informed performance experiments and interface design. Model mirrors and upstream licenses remain separate from Sightar.

## Preset edition and demonstration media

The optional preset edition includes three AI-generated fictional portraits and two AI-generated voice references with their transcripts. These are excluded from the source repository, as are screenshots and demo clips derived from them. No rights to redistribute, clone, impersonate or commercially exploit a person's likeness or voice are granted by the code license. Obtain permission covering your intended use and label synthetic media.

预设版的三位虚拟人物和两条参考声音均由 AI 生成。角色照片、参考录音、转写文字及据此制作的宣传素材均不在代码许可范围内。分发前需确认相应授权，禁止未经同意冒用他人身份。
