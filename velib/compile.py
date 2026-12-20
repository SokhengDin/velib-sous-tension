"""python -m velib.compile : report and slides to PDF."""

import typst

FONTS = ["slides/fonts"]

for src in ("report/report.typ", "slides/slides.typ"):
    typst.compile(src, output=src.replace(".typ", ".pdf"), root=".", font_paths=FONTS)
    print("built", src.replace(".typ", ".pdf"))
