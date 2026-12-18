# Sightar · 心可达

**心之所向，皆可抵达。**

[English](README.md) · **v0.1.0 Beta** · Windows 本地数字人平台 · 单卡 RTX 5090 实测

用一张照片创建数字人。上传一段话或一首歌，就能在工作台边生成边观看。切到实时聊天，可以与同一个数字人多轮对话，也可以在对方说话时直接开口打断。

[观看 16 秒产品演示](https://github.com/david3d-1978/Sightar/releases/download/v0.1.0-beta/Sightar-Demo.mp4) · [小雅同学原生推理视频 · 512 × 704](https://github.com/david3d-1978/Sightar/releases/download/v0.1.0-beta/Xiaoya.mp4)

## 单卡 RTX 5090 · Vidu S3 数字人推理实测

**384 × 640 纯推理稳态达 45.73 fps**，两次实测分别为 **45.17 和 46.31 fps**。每次使用 8 秒样片，取预热后 9 个并行窗口（主干索引 8–16，每窗口 12 帧），合并计算 NVFP4 主干、Refiner 和 LightVAE 的流水线吞吐量，不含启动和文件导出。

### 180 秒整段视频生成

默认 **512 × 704、KV 13** 下，**稳态 32.98 fps，180 秒整段平均 32.77 fps**。生成一段 24 fps 的三分钟视频，共 4,320 帧，用时 **131.81 秒**。

| 分辨率 | 稳态生成 fps | 180 秒整段 fps | 生成耗时 | 峰值显存分配 |
| --- | ---: | ---: | ---: | ---: |
| 480 × 640 | 34.05 | 33.72 | 128.09 s | 21.36 GiB |
| **512 × 704** | **32.98** | **32.77** | **131.81 s** | **20.27 GiB** |
| 544 × 736 | 29.10 | 28.89 | 149.56 s | 23.46 GiB |
| 576 × 768 | 25.65 | 25.49 | 169.46 s | 24.35 GiB |

模型预热后，用同一张照片和 3 秒音频循环 60 次。稳态取开头 10 秒输出之后的 4,080 帧，整段包含首批、RGB 回传和 MP4 编码。表中为视频生成速度，播放器按 24 fps 播放。实时聊天另有语音识别、语言模型和语音合成开销。

各行来自独立长测，缓存和 KV 配置有所不同。显存为视频进程的 PyTorch 峰值分配。高分辨率下同时运行聊天模型可能超出显存预算。[测试脚本](experiments/vidu-s3-nvfp4/scripts/bench_sizes.py) · [实时聊天实测](docs/beta-regression.md)

[![数字人工作台](https://github.com/david3d-1978/Sightar/releases/download/v0.1.0-beta/zh-CN-studio.png)](https://github.com/david3d-1978/Sightar/releases/download/v0.1.0-beta/Sightar-Demo.mp4)

> **安装前请阅读**　Vidu S3 协议将欧盟、英国、美国及韩国排除在许可地域之外，另有适用书面授权的情况除外。请查看[完整协议与可接受使用政策](licenses/Vidu-S3-LICENSE)和[第三方声明](THIRD_PARTY_NOTICES.md)。MIT 仅适用于心可达自有代码。

[Beta 版本说明](docs/release-v0.1.0-beta.md) · [模型复用](docs/qwen-install.md) · [性能实测](docs/beta-regression.md)

[下载 v0.1.0 Beta](https://github.com/david3d-1978/Sightar/releases/tag/v0.1.0-beta)

## 从创建角色到生成视频

| 页面 | 可以做什么 |
| --- | --- |
| 数字人管理 | 缩放和移动照片，设置姓名、性格、视觉描述，选择、试听或上传音色。 |
| 工作台 | 选择数字人和音频，自动编排动作与表情，或导入时间轴并逐段调整。成片支持拖动进度条重播。 |
| 实时聊天 | 开启麦克风，等待模型就绪后开始对话。数字人在倾听时会播放待机动画。 |
| 成品管理 | 浏览和播放保存在本机的视频。 |
| 设置 | 修改视频引擎的提示词，随时恢复默认值。界面默认英文，右上角可切换中文并记住选择。 |

| 实时聊天 | 数字人管理 |
| --- | --- |
| ![实时聊天](https://github.com/david3d-1978/Sightar/releases/download/v0.1.0-beta/zh-CN-chat.png) | ![数字人管理](https://github.com/david3d-1978/Sightar/releases/download/v0.1.0-beta/zh-CN-avatars.png) |

<details>
<summary>系统设置 · 成品管理</summary>

![系统设置](https://github.com/david3d-1978/Sightar/releases/download/v0.1.0-beta/zh-CN-settings.png)

![成品管理](https://github.com/david3d-1978/Sightar/releases/download/v0.1.0-beta/zh-CN-works.png)

</details>

## 快速开始

准备 Windows x64、Git、[uv](https://docs.astral.sh/uv/) 和支持 CUDA 13、Vulkan 的 NVIDIA 驱动。默认视频引擎面向 SM120，实测平台为单卡 RTX 5090、32 GiB 显存。其他硬件和系统尚未验证。

先阅读[第三方许可与地域限制](THIRD_PARTY_NOTICES.md)。首次安装需要联网。Vidu 权重约 20 GiB，Qwen 构建建议另留 30 GiB，Python 环境、聊天模型、缓存与成片还会占用额外空间。

将项目放在本地可写的短路径，在项目根目录打开 PowerShell，依次安装、检查和启动。

```powershell
.\setup_sightar.bat
.\setup_sightar.bat --verify
.\start_sightar.bat
```

安装依赖和获取 Vidu 文件前，安装程序会显示许可提示。输入 `R` 阅读全文，只有在同意协议并具备使用资格时才输入 `ACCEPT`。直接回车将取消整个安装。确认仅对本次安装生效，离线检查无需再次确认。

打开 [心可达](http://127.0.0.1:8765/)。首次编译和生成待机视频可能需要几分钟。只想预览界面时可运行 `start_sightar.bat --on-demand`。

- **源码版**初始角色库为空，请先创建数字人。Git 仓库不含照片、上传音色、成品和模型。
- **预设版**含小雅同学、酒吧小沛、晓彤和两款参考音色。工作台和实时聊天首次打开时默认选中小雅同学，成品库为空。
- **已有用户**继续使用原有资料，安装不会重置角色、音色和浏览器选择。请勿用其他安装目录的数据库覆盖个人数据。

## 推理与存储

默认采用 Vidu S3 Avatar Mini NVFP4，分辨率 512 × 704，KV 13。显存紧张时可运行 `start_sightar.bat --vidu-width 480`。Realita H3 为独立安装的可选引擎。聊天默认使用本机 SenseVoice、llama.cpp 和 Qwen3-1.7B。每个角色可独立选择本地音色引擎或 Qwen3-TTS。

离线导出前先停止网页服务，替换下列照片和音频文件。

```powershell
.\.venv\Scripts\python.exe -m apps.render --image portrait.jpg --audio speech.wav --output demo.mp4
```

个人资料和成片存放在 `data/`。推理默认在本地运行，配置外部语言模型后对话文本可能会发送到指定服务。请仅在本机使用网关，使用已获授权的照片和声音，并标明合成内容。

**Beta 已知限制**　播放器目标为 24 fps，不能保证每次对话都在两秒内开始播放。首次加载、后台负载、停顿和外放回声都会影响体验。当前浏览器回归采用模拟麦克风输入。

[统一安装](docs/beta-install.md) · [Vidu 模型](docs/vidu-install.md) · [音色与权重复用](docs/qwen-install.md) · [架构](docs/35-platform.md) · [回归数据](docs/beta-regression.md)

## 许可

心可达自有代码使用 [MIT 许可证](LICENSE)。第三方组件、模型、照片、音色和生成媒体另有条款。**This product is based on Vidu S3.** 使用或分发前请阅读[第三方声明](THIRD_PARTY_NOTICES.md)。
