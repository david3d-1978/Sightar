# Qwen3-TTS 音色复现实验

目标为 Qwen3-TTS-12Hz-1.7B-Base，保留 Sightar 的异步解码器、Vulkan b8330 和现有音色预处理。下列环境仅用于导出。统一安装器已集成以下流程，校验清单支持原版和重导版。不要将模型、音色样本或外部源码提交到仓库。

## 生成中间文件

使用两个独立的 [HaujetZhao/Qwen3-TTS-GGUF](https://github.com/HaujetZhao/Qwen3-TTS-GGUF) 检出目录。分别把 export_config.py 的 Models.base.source 指向同一套官方模型，包含主模型和 speech_tokenizer。不要用线上服务的目录作为输出。

1. 在 74feb581bc8cefb835fc608107e857036d7580a1 运行 12–16、21–24、31–34 的导出脚本。保留 Speaker INT8、Decoder FP16、Talker Q5_K、Predictor Q8_0、tokenizer 和 embeddings。测试使用 PyTorch 2.11.0+cu130、Transformers 4.57.6、ONNX 1.24.0、ONNX Script 0.7.2、ORT 1.32.0、NumPy 2.5.5，量化工具为 llama.cpp b10621。33 脚本需把该目录的 qwen3_tts_gguf/export 加入 PYTHONPATH。完成后清除临时 PYTHONPATH。
2. 在 b580b3b45eda6264f0b11dafb21168ce5d36226a 将 export_config.py 的 model 设为 Models.base 后执行 11-Export-Codec-Encoder.py。测试使用 Python 3.14、PyTorch 2.10.0+cpu、torchvision 0.25.0+cpu、torchaudio 2.10.0+cpu，其余主要版本同上。保留 FP32 ONNX 和相邻 .data 文件。不要直接采用步骤 1 的 Codec FP16，也不要混用其他型号。
3. 在 Sightar 根目录执行以下命令，把两个参数改为实际导出路径。使用独立 Python 3.12 量化，不影响 Python 3.14 推理环境。

```powershell
uv venv --python 3.12 outputs/codec-env
uv pip install --python outputs/codec-env/Scripts/python.exe onnxruntime==1.23.2 onnx==1.20.1 numpy==2.3.5
.\outputs\codec-env\Scripts\python.exe experiments/qwen3-tts/scripts/rebuild_voice.py --codec D:\old\model-base\qwen3_tts_codec_encoder.fp32.onnx --components D:\new\model-base --out outputs/rebuilt/model-base
```

脚本要求新目录，校验 22 个非 ONNX 组件的 SHA-256。三个 ONNX 移除路径等调试元数据后确定性序列化，校验固定 SHA-256 并用 ORT CPU 加载。上游运行时固定读取 fp16 文件名，两个编码器内容实际为动态 INT8。上游 FP16 Decoder 的节点顺序会触发通用 ONNX checker 报错，使用 ORT 加载验证。不要把该结论外推到其他推理库。

## 复现判据

在相同的异步推理程序中，固定温度 0.6、随机种子 42/45 和分包 11 帧。先对比参考音频的离散编码，再比较整段 WAV。此次本机两条参考音频的 2448 个编码全部相同，一个音色三句七次合成 WAV 逐字节一致。不同平台、版本和参考音色仍需复核。动态量化工具链会改变少量整数舍入值。本次同时改变了 ORT、ONNX、NumPy 和 Python 版本，不能单独归因于其中一个库。

## Beta 安装验证

在独立源码目录新建运行环境。两份官方 safetensors 使用本机缓存，额外验证了 9 个缺失配置和分词文件的在线补下载。三个导出环境和异步推理环境相互隔离。Vidu 权重及上游检出目录复用本机已有文件。

同一台 RTX 5090 上，使用同一条获授权的本地音色和三句中文，先稳定版后重导版，再反向重复。每次启动合成七段，计时剔除第一次冷启动，每个版本共十二次热合成。14 对 24 kHz PCM16 WAV 逐字节一致，结果仅覆盖本次输入。稳定版首包中位数 473.75 ms、RTF 0.420，重导版 502.15 ms、RTF 0.444。数值反映单独语音服务，不能用于推断完整聊天延迟。

使用本机已有自定义音色 ID 和独立基准目录复测。输出报告仅包含时间、样本数和音频校验值。选择新的报告文件名。

```powershell
.\.venv\Scripts\python.exe experiments/qwen3-tts/scripts/bench_equivalence.py --baseline D:\baseline\qwen --voice custom_REPLACE_WITH_ID --out compare.json
```
