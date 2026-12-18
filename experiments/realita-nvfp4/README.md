# SenseNova Realita NVFP4

平台默认后端。实现见 [服务代码](../../services/video/realita_nvfp4/)，配置路径由 paths.py 解析。保留根目录 checkpoints/ 和 upstream/examples/01_refa2va/ 的 reference.jpg、audio.wav。模型和输入需自行准备。

```powershell
python -m experiments run realita-nvfp4 bench_stream --width 480 --chunks 12 --crop-3x4 --drive --tile32
```

原根目录 scripts/ 下的引擎程序分为 scripts/ 与 tests/。旧 docs/01 至 25 和 figs/ 已移到本机 history/，原文中旧路径按迁移前解释。local/migration.json 可查旧文件与新位置。旧的多阶段比对脚本需要在同一产物目录执行，见[实验指南](../README.md)。
