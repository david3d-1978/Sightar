# Qwen3-TTS · Windows x64

A dedicated Vulkan and CPU worker for optional voice cloning. Requires Git, uv and a Vulkan driver. Run in the Sightar project root. The gateway still needs its chat dependencies for resampling, ASR and built-in voices.

## Beta 默认安装 / Default installation

在项目根目录执行 `.\setup_sightar.bat`。已有完整模型时，安装器会校验后直接使用。新安装先检查官方权重缓存，经 SHA-256 校验后，缺少的文件从 [Qwen3-TTS-12Hz-1.7B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base/tree/fd4b254389122332181a7c3db7f27e918eec64e3) 下载。首次安装需要联网获取代码、工具及依赖。请用本地可写的短路径，导出期间保持终端开启。为 Qwen 构建额外预留约 30 GiB，uv 缓存和视频模型另计。

Choose one installation command. Existing complete model sets are preserved. The default uses official Base weights, local export and isolated build environments. Allow about 30 GiB extra for the build, plus uv caches and video weights.

| 你的情况 / Scenario | PowerShell |
|---|---|
| 默认全平台安装 / Full install | `.\setup_sightar.bat` |
| 已有官方原始权重 / Local source checkpoint | `.\setup_sightar.bat --qwen-official "D:\models\Qwen3-TTS-12Hz-1.7B-Base"` |
| 已有支持的成品目录 / Existing model set | `.\setup_sightar.bat --reuse-qwen "D:\models\model-base"` |
| 新安装直接下载第三方成品 / Alternative prebuilt weights | `.\setup_sightar.bat --qwen-prebuilt` |
| 仅离线检查 / Offline audit | `.\setup_sightar.bat --verify` |

原始目录应包含 model.safetensors 和 speech_tokenizer 子目录。可复用默认 Hugging Face 或 ModelScope 缓存。使用其他位置时指定 --qwen-official。--reuse-qwen 接受已量化的 25 个文件，首次复制后不再依赖原目录。各参数不会替换已安装的有效版本。若要并存多套模型，先设置 SIGHTAR_QWEN_ROOT 指向新的独立运行目录，启动时保持同一设置。

导出环境、原始权重和中间文件在运行目录旁边的 qwen-build，默认 runtime/qwen-build。导出完成并通过检查后，推理只使用 runtime/qwen 和 .venv-qwen，可移走构建缓存。下载中断可重新运行命令续传。已有文件校验失败或版本混用时，先备份错误提示中的文件，避免用其他版本的单个文件替换。查看[复现细节](../experiments/qwen3-tts/README.md)。

## 仅安装独立语音服务 / Standalone worker

聊天依赖另见 [实时聊天](29-avatar-chat.md)。

```powershell
uv venv --python 3.14 .venv-qwen
uv pip install --python .venv-qwen/Scripts/python.exe -r scripts/qwen.txt
.\.venv-qwen\Scripts\python.exe scripts/setup_qwen.py
.\.venv-qwen\Scripts\python.exe scripts/setup_qwen.py --verify
```

To reuse an existing supported model set, replace the first setup command with the following. Files are copied once to runtime/qwen. No dependency on the original directory remains.
已有模型时使用下列命令代替首次安装。仅接受清单中的完整版本，不会覆盖不匹配的文件。更换版本时可指定新的 --root 并在启动前设置 SIGHTAR_QWEN_ROOT 为同一路径。

```powershell
.\.venv-qwen\Scripts\python.exe scripts/setup_qwen.py --reuse "D:\models\model-base"
```

Choose Qwen3 in the avatar editor and preview a voice before starting chat.
Wait for warmup. Generated prosody and pauses may vary between model sets.
The worker runs locally through pipes. Runtime files, logs and profiles are excluded from source exports.

- [HaujetZhao inference source](https://github.com/HaujetZhao/Qwen3-TTS-GGUF/tree/b580b3b45eda6264f0b11dafb21168ce5d36226a) with scripts/qwen.patch for engine startup, decoder and speaker IPC
- [llama.cpp b8330](https://github.com/ggml-org/llama.cpp/releases/tag/b8330) Windows Vulkan
- Optional prebuilt [Solidaxel 1.7B Base](https://huggingface.co/Solidaxel/Qwen3-TTS-GGUF) Talker Q5_K, Predictor Q8_0 and ONNX
- [SenseVoice mirror](https://huggingface.co/locraftapp/vidu-s3-avatar-mini-int4/tree/main/asr/sensevoice-small-int8) for the separate chat installer

Use only authorized voice samples. Review upstream terms before redistribution.
