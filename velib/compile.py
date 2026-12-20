"""python -m velib.compile : report and slides to PDF."""

import typst

for src in ("report/report.typ", "slides/slides.typ"):
    typst.compile(src, output=src.replace(".typ", ".pdf"), root=".")
    print("built", src.replace(".typ", ".pdf"))
