# Vidu S3 NVFP4

独立实验入口。当前维护 [推理模块](../../services/video/vidu_s3_nvfp4/)、scripts/ 和 tests/。基于 [vidu-s3-single-gpu-nvfp4](https://github.com/microbluey/vidu-s3-single-gpu-nvfp4) 的本地修改版，基线 f269e2ff382c8ac2c55cf9ecf0709861494cae32，适用 [MIT 许可](../../services/video/vidu_s3_nvfp4/LICENSE)。移植调整包含 Windows 路径、平台导入和实验输出位置。

独立安装 [Vidu-S3](https://github.com/shengshu-ai/Vidu-S3) 和模型。默认工作区为本引擎 local/，其中 Vidu-S3/ 放上游代码，models/ 放权重。可通过 VIDU_S3_ROOT 指定其他工作区，或显式传入 --vidu-root、--model-root。上游代码、权重及本机补丁不随源码分发，复现时需单独核对版本。

```powershell
python -m experiments run vidu-s3-nvfp4 run_avatar_mini --help
python -m experiments run vidu-s3-nvfp4 test_cli_and_models
```

原 vidu_s3_nvfp4/ 的实验输出在 outputs/，PORTING_NOTES.md 在 history/，其余原始工作区保存在 local/。包括 nvfp4-src/、Vidu-S3/ 和 tmp/locavatar-inspect/ 各自的 Git 历史。旧 nvfp4-src/ 只作为原始快照，不在该副本继续开发。

## Sightar 平台

进入已安装 Vidu 依赖的 py314 环境。平台和独立实验共用当前工作区的 Vidu-S3 上游代码。平台使用 loccraft 精简权重，默认从 C:/ComfyUI_Data/models/vidu-s3 读取，无需运行 ComfyUI。可设置 VIDU_S3_VIDU_ROOT 指向包含 engine/ 的兼容上游目录，VIDU_S3_MODEL_ROOT 指向模型根目录。保留本地 Vidu-S3 对静态 KV、SageAttention、Refiner 的修改，未经验证的其他上游版本可能不兼容。

模型根目录除 avatar-mini、refiner、audio_vae、lightvae、local/wav2vec 等基础文件外，还需 loccraft/diffusion_models 内的 NVFP4 主干与精修模型、loccraft/vae 内的 Wan encoder 和 loccraft/text_encoders 内的 T5Gemma INT4。精简权重路径也可通过 VIDU_S3_LOCRAFT_BACKBONE、VIDU_S3_LOCRAFT_REFINER、VIDU_S3_WAN_ENCODER、VIDU_S3_T5GEMMA_INT4 单独覆盖。

```powershell
.\start_sightar.bat --video-backend vidu-s3-nvfp4
```

关闭常驻服务后，可单独执行离线命令或跑分。

```powershell
python -m apps.render --video-backend vidu-s3-nvfp4 --image upstream/examples/01_refa2va/reference.jpg --audio upstream/examples/01_refa2va/audio.wav --output outputs/vidu.mp4
python -m experiments run vidu-s3-nvfp4 bench_resident
```

bench_resident 依赖本机 Vidu-S3 官方示例和 Realita 示例图，按预热、说话、待机、换人、切回、长音频测试，保存逐批时间和图回放次数。计时从常驻请求进入到原始 RGB 输出，不含浏览器、JPEG 和 MP4。服务固定 480×640、24 fps。服务关闭 cuDNN 自动选型和填充阶段多图捕获。模型切换后需重新加载和预热。

## 长时间流式与语音回归

在项目根目录的 py314 环境中分别执行，测试时关闭其他占用 GPU 的服务。

```powershell
python -m experiments run vidu-s3-nvfp4 bench_continuous base
python -m experiments run vidu-s3-nvfp4 bench_continuous ahead
python -m experiments run vidu-s3-nvfp4 bench_continuous realita
python -m experiments run vidu-s3-nvfp4 bench_voice
```

bench_continuous 采用 upstream/examples/01_refa2va/ 下的 reference.jpg 和 3 秒 audio.wav，按工作台构图预处理为 480×640。三个模式都生成短样片。base 与 ahead 还把同一段音频重复 60 次，对照同步编码与预取，逐批记录序号、累计秒、间隔秒、已分配 GiB、已预留 GiB、帧数。用 hash 核对原始 RGB 输出。长测不含 MP4 封装与浏览器显示。可通过 VIDU_AUDIO_PREFETCH=0 临时关闭平台预取。

预取只对完成预热且音频已确定的窗口生效。在前一个窗口还剩 3 个半秒块时，通过独立线程和 CUDA Stream 准备下一个窗口。保留前一秒上下文，按原顺序交给视频模型。在线 TTS 尚未提供续句时不预取。取消或退出前等待后台任务结束。

用 PowerShell 设置 $env:SIGHTAR_TEST_WIDTH='544' 后运行 bench_voice，可在 544×736 下验证待机与多轮对话。bench_voice 需要本机 Chrome、可解析 playwright-core 的 Node 环境、离线聊天模型和内置音色。使用临时资料库和 18783 端口，可用 SIGHTAR_TEST_PORT 指定其他端口。浏览器虚拟麦克风包含 7 条本地合成录音和项目原始录音，叠加延迟 93 ms、增益 0.45 的播放回声。启用 `SIGHTAR_TEST_ROOM=1` 时再叠加 137、210 和 320 ms 的三路反射声，完整回答后留出 1.55 秒静音，检查是否出现额外对话。测试经过实际 AudioWorklet、ASR、LLM、TTS、视频服务和浏览器播放时钟，不访问物理麦克风。复跑时可将 SIGHTAR_VOICE_INPUT 指向已有 q0.pcm 至 q7.pcm 的目录，SIGHTAR_VOICE_REPEAT 指向第二组同格式录音，复用同一工作进程启动第二次对话。测试输出与录音保存在本地 runs/。

## 原生尺寸对照

每次启动一个独立进程。默认生成 3 秒短样片，再循环相同音频做 180 秒长测。输出在本次运行目录的宽度子目录中。工作台默认尺寸仍为 480×640，共享内存按选择的分辨率分配。

```powershell
python -m experiments run vidu-s3-nvfp4 bench_sizes 480
python -m experiments run vidu-s3-nvfp4 bench_sizes 512
python -m experiments run vidu-s3-nvfp4 bench_sizes 544
python -m experiments run vidu-s3-nvfp4 bench_sizes 576 --memory-fraction 0.90
python -m experiments run vidu-s3-nvfp4 bench_sizes 576 --memory-fraction 0.90 --cache-caption
```

四档分别为 480×640、512×704、544×736、576×768。输入从 upstream/examples/01_refa2va/reference.jpg 原图按目标比例居中裁剪，音频取同目录 3 秒 audio.wav。指定 --seconds 0 可单独测试短片。添加 --studio 可用网页服务的固定提示词缓存、显存预算和图像处理设置，此时不另设 --memory-fraction。--memory-fraction 限制 PyTorch 的分配器预算，不包含驱动和其他程序。--cache-caption 启用固定提示词逐层条件复用。每轮记录实际交付时刻、显存分配与预留、图捕获和回放统计。长片吞吐包含异步 H.264 编码、音频和 MP4 封装，计时不含模型加载、预热、网络和浏览器。buffer 表示要以 24 fps 连续播放这些已交付批次，从请求开始计算的最小起播等待秒数。

把各运行目录中的宽度子目录汇集到一个本地实验目录后运行 `python -m experiments run vidu-s3-nvfp4 analyze_sizes <目录>`。通过 SIGHTAR_FACE_EVAL 指定含 mediapipe、OpenCV、face.task 及 sface.onnx 的本地目录，默认复用 Realita 的 face_eval。分析脚本逐帧检查视频时间戳并核对音频起点、连续性、轨道时长和音频哈希。短片逐帧、长片每秒交错抽一帧测人脸。口部梯度和位置指标只作辅助，比较动作时配合视频。所有素材和测量数据仅留在本地。
