"""Assemble report.html from the part files and print it to PDF with headless Chrome.

Usage:
    python report/build_report.py                # html + pdf
    python report/build_report.py --html-only    # only report/report.html

The layout copies the course LaTeX template: US Letter, two columns, Times New
Roman + SimSun/SimHei/KaiTi, running header "数据挖掘导论课程报告2026年" and a
centred Arabic page number in the footer.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARTS = ["sec0_front.html", "sec1_intro.html", "sec2_task1.html", "sec3_task2.html", "sec4_task3.html",
         "sec5_task4.html", "sec6_ext.html", "sec7_conclusion.html", "sec8_refs.html", "sec9_appendix.html"]

HEADER = """
<div style="width:100%; font-family:'Times New Roman','SimSun',serif; font-size:9pt; text-align:center; margin:0 6mm; padding-bottom:1mm; border-bottom:0.4pt solid #000; color:#000;">
数据挖掘导论课程报告2026年
</div>
"""
FOOTER = """
<div style="width:100%; font-family:'Times New Roman',serif; font-size:9pt; text-align:center; color:#000;">
<span class="pageNumber"></span>
</div>
"""


def build_html() -> Path:
    import re

    css = (HERE / "report.css").read_text(encoding="utf-8")
    body = []
    for p in PARTS:
        f = HERE / "parts" / p
        if f.exists():
            body.append(f.read_text(encoding="utf-8"))
        else:
            print(f"[warn] missing part {p}", file=sys.stderr)
    text = "\n".join(body)

    # ---- member placeholders {{m1.name}} / {{m1.id}} / {{m1.pct}} / {{m1.work}} ----
    import json as _json

    mfile = HERE / "members.json"
    if mfile.exists():
        cfg = _json.loads(mfile.read_text(encoding="utf-8"))
        for i, m in enumerate(cfg.get("members", []), 1):
            for field in ("name", "id", "pct", "work"):
                text = text.replace("{{m%d.%s}}" % (i, field), str(m.get(field, "")))

    # ---- automatic figure/table numbering --------------------------------
    # All parts use tokens {{fig:key}} / {{tab:key}}.  Numbers are assigned
    # in the order of the CAPTIONS (a caption never precedes the object it
    # labels), and in-text references inherit the caption's number.  This is
    # robust to a sentence mentioning Fig. 7 before Fig. 6.
    counters = {"fig": 0, "tab": 0}
    mapping: dict[str, int] = {}
    cap_pat = re.compile(r'(?:cap-hd">\s*(?:图|表)|tabcap">\s*表|cap-hd">\s*附表)\s*\{\{(fig|tab):([A-Za-z0-9_\-]+)\}\}')
    for kind, key in cap_pat.findall(text):
        tag = f"{kind}:{key}"
        if tag not in mapping:
            counters[kind] += 1
            mapping[tag] = counters[kind]
    # fallback: tokens that never appear in a caption (should not happen)
    for kind, key in re.findall(r"\{\{(fig|tab):([A-Za-z0-9_\-]+)\}\}", text):
        tag = f"{kind}:{key}"
        if tag not in mapping:
            counters[kind] += 1
            mapping[tag] = counters[kind]
    text = re.sub(r"\{\{(fig|tab):([A-Za-z0-9_\-]+)\}\}",
                  lambda m: str(mapping[f"{m.group(1)}:{m.group(2)}"]), text)
    print("[numbering]", {k: v for k, v in mapping.items()})

    html = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>数据挖掘导论课程报告2026年</title>
<style>{css}</style>
</head><body>
{text}
</body></html>"""
    out = HERE / "report.html"
    out.write_text(html, encoding="utf-8")
    print(f"[ok] {out} ({len(html)/1024:.1f} KB)")
    return out


def print_pdf(html_path: Path, pdf_path: Path) -> None:
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        page = browser.new_page()
        page.goto(html_path.resolve().as_uri(), wait_until="networkidle")
        page.emulate_media(media="print")
        page.wait_for_timeout(800)
        page.pdf(path=str(pdf_path), format="Letter", print_background=True,
                 margin={"top": "19mm", "bottom": "18mm", "left": "16mm", "right": "16mm"},
                 display_header_footer=True, header_template=HEADER, footer_template=FOOTER,
                 prefer_css_page_size=False)
        browser.close()
    print(f"[ok] {pdf_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--html-only", action="store_true")
    args = ap.parse_args()
    h = build_html()
    if not args.html_only:
        pdf = HERE / "数据挖掘导论2026课程大作业_报告.pdf"
        print_pdf(h, pdf)