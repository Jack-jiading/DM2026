"""Generate the "小组分工说明" PDF (one page) from report/members.json.

Usage:
    python report/make_division_pdf.py
Out:
    report/数据挖掘导论2026课程大作业_分工说明.pdf
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT_PDF = HERE / "数据挖掘导论2026课程大作业_分工说明.pdf"
OUT_HTML = HERE / "division.html"

CSS = """
@page { size: A4; margin: 22mm 20mm; }
body { font-family: "Times New Roman", "SimSun", "Songti SC", serif; font-size: 11pt; line-height: 1.6; color: #000; }
h1 { font-family: "Times New Roman", "SimHei", sans-serif; font-size: 16pt; text-align: center; margin: 0 0 2mm 0; letter-spacing: 1pt; }
.sub { text-align: center; font-size: 10.5pt; color: #333; margin: 0 0 8mm 0; }
table { width: 100%; border-collapse: collapse; margin: 4mm 0 5mm 0; font-size: 10.5pt; }
th, td { border: 0.6pt solid #000; padding: 2.2mm 2mm; vertical-align: middle; }
th { background: #f0f0f0; font-family: "Times New Roman", "SimHei", sans-serif; text-align: center; }
td.c { text-align: center; }
p { text-indent: 2em; margin: 0 0 2.2mm 0; text-align: justify; }
.sig { margin-top: 14mm; text-align: right; line-height: 2.0; }
"""


def build_html() -> str:
    cfg = json.loads((HERE / "members.json").read_text(encoding="utf-8"))
    ms = cfg["members"]
    total = sum(m["pct"] for m in ms)
    rows = "\n".join(
        f'<tr><td class="c">{i + 1}</td><td class="c">{m["name"]}</td><td class="c">{m["id"]}</td>'
        f'<td>{m["work"]}</td><td class="c">{m["pct"]}%</td></tr>'
        for i, m in enumerate(ms)
    )
    if len(ms) == 1:
        note = (
            "<p>说明：本作业由本人独立完成，未与其他同学组队。上表中的工作量占比按全部任务模块、"
            "实验实现、结果分析与报告撰写的工作量计入，合计 100%。</p>"
        )
        sig = '<div class="sig">签名：____________________<br>日期：＿＿＿＿年＿＿月＿＿日</div>'
    else:
        note = (
            f"<p>说明：小组{len(ms)}名成员共同完成选题、方法讨论与结果核对；上表按各自实际承担的任务模块、"
            "实验实现、结果分析与报告撰写工作量进行分摊，经全体成员确认无异议，合计 100%。</p>"
        )
        n_sig = "　　".join(["____________________"] * len(ms))
        sig = f'<div class="sig">小组成员签名：{n_sig}<br>日期：＿＿＿＿年＿＿月＿＿日</div>'
    return f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><title>小组分工说明</title><style>{CSS}</style></head>
<body>
<h1>《数据挖掘导论》2026 课程大作业　分工说明</h1>
<div class="sub">作业：四个必做任务（图像无监督聚类、图像异常检测、时间序列预测、无监督疾病判断）＋ 拓展一（跨模态异常检测）</div>
<table>
<thead><tr><th style="width:7%">序号</th><th style="width:16%">姓名</th><th style="width:20%">学号</th><th>分工内容</th><th style="width:12%">工作量占比</th></tr></thead>
<tbody>
{rows}
<tr><td class="c" colspan="4"><b>合计</b></td><td class="c"><b>{total}%</b></td></tr>
</tbody>
</table>
{note}
<p>全部实验代码、结果与报告均由本人独立完成，数据来自课程提供的公开数据集，未使用任何未注明来源的外部结果。</p>
{sig}
</body></html>"""


def main() -> None:
    html = build_html()
    OUT_HTML.write_text(html, encoding="utf-8")
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        page = browser.new_page()
        page.goto(OUT_HTML.resolve().as_uri(), wait_until="networkidle")
        page.emulate_media(media="print")
        page.wait_for_timeout(300)
        page.pdf(path=str(OUT_PDF), format="A4", print_background=True, prefer_css_page_size=True)
        browser.close()
    print("[ok]", OUT_PDF)


if __name__ == "__main__":
    main()