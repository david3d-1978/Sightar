# Sightar v0.1.0 · Vidu S3

> [Vidu S3 license / 许可协议](../licenses/Vidu-S3-LICENSE) · Enter `R` to read, `ACCEPT` to accept and confirm eligibility, or Enter to cancel. 输入 `R` 阅读全文，确认同意且有使用资格后输入 `ACCEPT`，回车取消。仅本次安装有效。离线检查 `--verify` 不安装、不询问。


Windows x64, RTX 5090 (32 GiB), CUDA 13 compatible driver, Git, uv and CPython 3.14 x64.
Run from the project root in PowerShell. Reserve 20 GiB for weights plus room for Python wheels, compiler caches and output.
The default is **Vidu S3 Avatar Mini NVFP4, 512×704, KV 13**.

在项目根目录执行。已有完整模型可先指定目录。没有模型时跳过第一行，安装程序会下载缺少的文件。

```powershell
$env:VIDU_S3_MODEL_ROOT = 'C:\ComfyUI_Data\models\vidu-s3'
uv venv --python 3.14 .venv
uv pip install --python .venv\Scripts\python.exe -r scripts/vidu.txt
.\.venv\Scripts\python.exe scripts/setup_vidu.py
.\.venv\Scripts\python.exe scripts/setup_vidu.py --verify
.\start_sightar.bat
```

Skip the first line for a new installation. Model priority is VIDU_S3_MODEL_ROOT, then models/vidu-s3, then the legacy C:\ComfyUI_Data\models\vidu-s3 if present.
For a custom location keep the variable set when launching. No ComfyUI installation is required.
Use --verify for an offline audit. Setup resumes partial downloads, reports mismatches and preserves existing files.
Move a damaged file aside before retrying. The optional chat template is unused.
The source package excludes weights, virtual environments, upstream checkouts and private media.

下载清单见 scripts/vidu.lock。大文件校验 SHA-256，小文件使用 Git blob ID。仅兼容已验证的旧版 T5Gemma 配置及清单版本。
上游 [Vidu-S3](https://github.com/shengshu-ai/Vidu-S3/tree/8bbc0e7fa769264212d85b4ab2eb1d3572b6bf85) 固定在 8bbc0e7，安装到 runtime/Vidu-S3。
scripts/vidu.edits 在本地适配七个文件，覆盖 backbone、refiner、KV、RoPE、注意力和 VAE。
如指定 VIDU_S3_VIDU_ROOT，需自行提供同版本且已完成该适配的检出目录。安装程序不会修改该目录。

Model sources are [Locraft](https://huggingface.co/locraftapp/vidu-s3-avatar-mini-int4), [Vidu](https://huggingface.co/GensPI/Vidu-S3) and [wav2vec2](https://huggingface.co/facebook/wav2vec2-base-960h).
Review upstream terms before distributing models. Live chat and Realita require separate dependencies.

## Offline smoke test / 离线验证

Stop the gateway first. Supply a portrait and speech recording. Choose a new output filename.

```powershell
.\.venv\Scripts\python.exe -m apps.render --image portrait.jpg --audio speech.wav --output demo.mp4
```
