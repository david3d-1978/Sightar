"""Local, per-install consent for the pinned Vidu S3 release."""

import hashlib
from pathlib import Path

LICENSE = Path(__file__).resolve().parents[1] / "licenses/Vidu-S3-LICENSE"
SHA = "090d8ad7967af11932e2fcb815d70ee9cdb2effd40096277edb243d0f2e1bc45"


def confirm(accepted=None):
    try:
        terms = LICENSE.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise SystemExit(f"Cannot read Vidu S3 license: {exc}") from exc
    if hashlib.sha256(terms.encode()).hexdigest() != SHA:
        raise SystemExit("Vidu S3 license changed. Check the release files.")
    if accepted == SHA:
        return SHA
    print(f"""
Sightar / 心可达    ·    Vidu S3 Community Model License Agreement
This product is based on Vidu S3.    2026-12-06
Full agreement and Acceptable Use Policy / 完整协议及可接受使用政策
{LICENSE}
https://github.com/shengshu-ai/Vidu-S3/blob/8bbc0e7fa769264212d85b4ab2eb1d3572b6bf85/LICENSE

The EU, UK, US and Republic of Korea are excluded unless separately
authorized in writing. Commercial use, distribution and outputs have
additional conditions. See the full agreement, including the USD 1M
annual revenue threshold. Accept only if authorized to use Vidu S3.
欧盟、英国、美国和韩国不在许可地域内，除非另有适用的书面授权。
商业使用、分发及输出另有条件，包括相关年收入超过 100 万美元时的要求。
请阅读完整协议。输入 ACCEPT 表示接受协议及可接受使用政策，并确认有权使用。
""")
    try:
        answer = input(
            "Type ACCEPT to agree and confirm eligibility, R to read, Enter to cancel / R 阅读，回车取消 > "
        )
        if answer.strip().upper() == "R":
            print(terms)
            answer = input(
                "Type ACCEPT to agree and confirm eligibility / 输入 ACCEPT 确认，回车取消 > "
            )
    except (EOFError, KeyboardInterrupt, OSError):
        answer = ""
    if answer.strip() != "ACCEPT":
        raise SystemExit("Installation cancelled. 未确认许可，已取消安装。")
    return SHA
