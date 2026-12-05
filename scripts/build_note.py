"""Render docs/technical_note.md to docs/technical_note.pdf (markdown + weasyprint).

    pip install markdown weasyprint
    python scripts/build_note.py
"""

from pathlib import Path

import markdown
from weasyprint import HTML

ROOT = Path(__file__).resolve().parents[1]
CSS = """
@page { size: A4; margin: 1.6cm 1.7cm; @bottom-center { content: counter(page); font-size: 8pt; } }
body { font-family: 'DejaVu Serif', serif; font-size: 9.6pt; line-height: 1.32; }
h1 { font-size: 15pt; margin: 0 0 4pt 0; }
h2 { font-size: 11.5pt; margin: 9pt 0 3pt 0; }
p, li { margin: 3pt 0; text-align: justify; }
ul, ol { margin: 2pt 0; padding-left: 16pt; }
table { border-collapse: collapse; margin: 5pt auto; font-size: 8.6pt; }
th, td { border: 0.5pt solid #888; padding: 1.5pt 5pt; }
th { background: #eee; }
code { font-size: 8.4pt; }
a { color: #1a4f9c; text-decoration: none; }
.figrow { display: flex; gap: 6pt; margin: 4pt 0; }
.figrow img { width: 49%; }
"""


def main():
    src = ROOT / "docs/technical_note.md"
    body = markdown.markdown(src.read_text(), extensions=["tables", "md_in_html"])
    html = f"<html><head><meta charset='utf-8'><title>Technical note: slow-drift memory poisoning vs single-turn detectors</title><meta name='author' content='Hasnain Abid Khanzada'><style>{CSS}</style></head><body>{body}</body></html>"
    out = ROOT / "docs/technical_note.pdf"
    HTML(string=html, base_url=str(src.parent)).write_pdf(out)
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
