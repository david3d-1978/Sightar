# Sightar 心可达 · Windows Beta

> [Vidu S3 license / 许可协议](../licenses/Vidu-S3-LICENSE) · Enter `R` to read, `ACCEPT` to accept and confirm eligibility, or Enter to cancel. 输入 `R` 阅读全文，确认同意且有使用资格后输入 `ACCEPT`，回车取消。仅本次安装有效。离线检查 `--verify` 不安装、不询问。


[本机回归结果与已知限制](beta-regression.md)

## 安装

使用本地可写目录，安装 Git 和 uv，更新支持 CUDA 13 和 Vulkan 的显卡驱动。默认目标为单卡 RTX 5090。先关闭其他模型服务，避免首次预热时显存不足。运行 `setup_sightar.bat`。安装程序通过 uv 创建两套 Python 3.14 环境，检查依赖并准备以下组件。

| 组件 | 位置 | 检查内容 |
| --- | --- | --- |
| Web 网关与视频 | .venv | 依赖、导入、网页入口 |
| Vidu S3 | runtime/Vidu-S3、models/vidu-s3 | SM120、源码版本和本地适配、权重哈希 |
| Qwen3-TTS | .venv-qwen、runtime/qwen | 源码和 DLL 哈希、模型版本、分词和原生库初始化 |
| 本地聊天 | checkpoints/chat | 下载文件哈希、两套 llama-server 版本、SenseVoice 加载、基础音色合成 |

已有 Vidu 模型可设置 `VIDU_S3_MODEL_ROOT`，并在启动时保留该环境变量。未设置时，若项目模型目录不存在，会尝试复用 C:\ComfyUI_Data\models\vidu-s3。已有 Qwen 音色模型可在首次安装时执行以下命令一次。

```powershell
.\setup_sightar.bat --reuse-qwen "D:\models\model-base"
```

默认下载官方 Qwen3-TTS 1.7B Base 并导出量化。已有完整成品时直接校验复用。已有原始权重可用 `--qwen-official` 指定目录。希望跳过本地导出的新用户可用 `--qwen-prebuilt`，语速和停顿可能不同。详见 [Qwen](qwen-install.md) 与 [Vidu](vidu-install.md)。Realita 是单独安装的可选后端，本检查仅覆盖默认 Beta 组合。

## 运行与排查

运行 `start_sightar.bat`，访问 http://127.0.0.1:8765/ 。创建数字人并上传有权使用的照片、音色。选择 Qwen3 并试听，再打开实时聊天。等待待机视频和音色就绪后再说话。首次加载会编译内核并生成缓存。

运行 `setup_sightar.bat --verify` 进行离线检查。请保留 checkpoints/chat 内用于校验和重新解压的归档文件。出现 FAIL 时先查看对应步骤上方的错误。缺少文件可重新运行安装。校验不符时先备份对应文件，确认模型版本后再恢复。不要删除 data 中的个人资产。检查不会启动网页或执行完整视频生成。

## Browser regression

The developer test requires Node, playwright-core, Chrome and authorized private fixtures. Keep test data outside source exports. Run from an isolated checkout. Provide upstream/examples/01_refa2va/reference.jpg and two directories of q0.pcm through q7.pcm (32 kHz mono float32). Use a custom voice key from that test database.

```powershell
$env:PYTHONPATH = $PWD.Path
$env:SIGHTAR_RUN_DIR = "$PWD/outputs/voice-run"
$env:SIGHTAR_TEST_ROOM = '1'
$env:SIGHTAR_TEST_WIDTH = '512'
$env:SIGHTAR_QWEN_TEST = 'custom_REPLACE_WITH_TEST_KEY'
$env:SIGHTAR_VOICE_INPUT = 'D:\fixtures\session1'
$env:SIGHTAR_VOICE_REPEAT = 'D:\fixtures\session2'
.\.venv\Scripts\python.exe experiments/vidu-s3-nvfp4/scripts/bench_voice.py
.\.venv\Scripts\python.exe experiments/vidu-s3-nvfp4/scripts/report_voice.py $env:SIGHTAR_RUN_DIR
```

Require PASS for each session. The browser measures input end to playback start, interruption onset to old playback ending, scheduled audio gaps and video frame time against the audio output clock. These tests simulate microphone input and room echo. They do not measure physical speaker latency or phoneme alignment.
