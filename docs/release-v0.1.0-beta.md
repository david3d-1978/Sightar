# Sightar 心可达 · v0.1.0 Beta

**Beta release / 测试版**

This snapshot freezes Studio, Live Chat, avatar and video management, bilingual UI and the existing inference configuration. Vidu S3 defaults to 512 × 704 with KV 13. Local Qwen3-TTS uses the asynchronous decoder. The release adds installation consent and preserves the existing model and playback settings.

本版冻结工作台、实时聊天、数字人及成品管理和双语界面。默认视频配置为 Vidu S3 512 × 704、KV 13。Qwen3-TTS 保留异步解码。首次编译需要时间，首句不承诺两秒内起播。[性能口径](beta-regression.md)

| Package | Contents |
| --- | --- |
| source | Code, documentation, patches and notices. No weights, personal assets or run history. |
| presets | Source plus three portraits and two reference voices. 小雅同学 is the first selection. The video library starts empty. |

安装前请核对 [Vidu S3 许可](../licenses/Vidu-S3-LICENSE)和[第三方声明](../THIRD_PARTY_NOTICES.md)。预设包另需确认肖像、音色及分发授权。校验文件见 SHA256SUMS.txt。现有资料库优先，升级不会覆盖用户设置。

Before distributing any package, review regional rights for Vidu S3 materials and any applicable media permissions. Local tags and checksums identify a build, not permission to publish it.
