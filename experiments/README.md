# Sightar · 引擎实验与源码发布

平台运行代码在 `services/video/<包名>/`，每个引擎的研究工作区在 `experiments/<引擎名>/`。包名用下划线，引擎名用短横线。[Realita](realita-nvfp4/README.md) 当前支持工作台和实时聊天。[Vidu S3](vidu-s3-nvfp4/README.md) 支持独立实验、离线渲染和平台流式生成。

| 每个引擎的目录 | 用途 | 源码发布 |
| --- | --- | --- |
| README.md、docs/ | 环境、依赖、复现步骤和审阅过的设计说明 | 是 |
| scripts/、tests/ | 跑分、生成、分析、工具与回归测试 | 是 |
| runs/ | 每次执行一个独立目录，保存参数、版本、状态、控制台日志和默认结果 | 否 |
| outputs/ | 旧实验结果和兼容旧脚本的工作目录 | 否 |
| history/ | 原始研究笔记、测量记录与对比图 | 否 |
| local/ | 外部仓库、临时脚本、机器配置和缓存 | 否 |

平台端到端测试仍用根目录 scripts/。平台资产、模型和作品继续放在 assets/、checkpoints/、data/。根 outputs/ 保留平台测试及未确认归属的旧文件。不要把用户照片、音色、日志或原始指标写进源码和公开说明。

## 在 Sightar 根目录执行

```powershell
python -m experiments list
python -m experiments run realita-nvfp4 bench_stream --help
python -m experiments run vidu-s3-nvfp4 run_avatar_mini --help
python -m experiments run vidu-s3-nvfp4 test_cli_and_models
```

每次执行启动独立 Python 子进程，工作目录为项目根目录。运行目录名使用 UTC 时间、脚本名和随机后缀。manifest.json 记录命令参数、Git 版本、工作区是否有改动、耗时和退出码。耗时含进程启动，不等于模型 FPS。不要通过命令行传入密钥。比较速度时保持素材、分辨率、模型版本、预热、帧数、统计边界一致，区分首帧、整段和稳态指标。

脚本可读取 `SIGHTAR_RUN_DIR` 作为默认产物目录，显式输出参数优先。分析已有产物时，可在 PowerShell 中使用下面的方式指定同一引擎的 outputs 或某个 runs 子目录。分析脚本可能在该目录写入同名报告，日志仍写入新目录。

```powershell
$env:SIGHTAR_ARTIFACTS = "experiments/realita-nvfp4/outputs"
try { python -m experiments run realita-nvfp4 compare_vae_rows }
finally { Remove-Item Env:SIGHTAR_ARTIFACTS }
```

## 加入第三个引擎

执行 `python -m experiments init example-engine`，在 scripts/ 和 tests/ 放入名称互不重复的 Python 入口，帮助模块以下划线开头。运行器自动发现。推理代码放到 services/video/example_engine/。需要接入工作台时，再按[视频后端协议](../docs/35-platform.md)实现适配器。运行时代码不应导入实验脚本。

## 首次发布源码

原开发仓库历史含旧日志和图片。不要直接推送原仓库，也不要把嵌套仓库作为 gitlink 加入。先在开发目录检查并导出新的源码树。

```powershell
python scripts/export_source.py --list
python scripts/export_source.py --out outputs/Sightar-source
```

导出读取当前工作树的已跟踪和未忽略新文件，按源码路径、扩展名、大小和文本内容再次过滤，保留两份上游 LICENSE 及 refs 下运行用的配置。不会复制 .git、模型、上游工作区、实验数据、个人素材、预制包和密钥文件。目标必须是 outputs/ 下尚不存在的新目录。新增代码类型时需同步检查 .gitignore 和 scripts/export_source.py。自动检查不能识别所有源码内嵌的隐私内容，发布前仍需人工审阅。

将导出的目录放在原仓库之外作为新仓库，执行 `git init -b main` 和 `git add --dry-run .` 检查范围。此后从新仓库开发与发布。模型、示例和预制数字人单独分发，在首次启动前按原路径安装。没有预制包时从空角色库启动。不要复制旧 .git。
