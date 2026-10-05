"""Build the paper: src/*.md -> paper.md (assembled, numbered) -> paper.html (MathML)
-> paper.pdf (headless Chromium), plus paper.tex (for Overleaf) and paper.docx.
Edit the files in paper/src/, never paper.md (it is generated). The reference list is generated from
docs/references.bib so the paper and the bibliography cannot drift apart.

    python paper/build.py
Requires: pypandoc_binary (bundles pandoc), playwright (uses the system Chromium).

The sources are written so that GitHub renders them too: inline maths as $`...`$,
display maths in ```math fences, figures as ../../outputs/figures/... (relative to
paper/src/). paper.md keeps the GitHub forms (with paths relative to paper/); the copy
handed to pandoc is converted back to pandoc's $...$ and $$...$$ by `to_pandoc`.
"""
from __future__ import annotations

import os
import re
import unicodedata
from pathlib import Path

import pypandoc

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def _braced(s, i):
    """s[i] == '{': return (content, index after the matching '}')."""
    depth, j = 0, i
    while j < len(s):
        depth += {"{": 1, "}": -1}.get(s[j], 0)
        if depth == 0:
            return s[i + 1:j], j + 1
        j += 1
    raise ValueError("unbalanced braces in the bibliography")


def bib_entries(path):
    """(kind, key, fields) for every entry; brace-matched, so entries may close on the
    same line as their last field. Inner braces (e.g. {ReLU}) are dropped."""
    txt = "\n".join(l for l in Path(path).read_text().splitlines() if not l.lstrip().startswith("%"))
    out = []
    for m in re.finditer(r"@(\w+)\s*\{", txt):
        body, _ = _braced(txt, m.end() - 1)
        key, _, rest = body.partition(",")
        f, i = {}, 0
        for fm in re.finditer(r"(\w+)\s*=\s*", rest):
            if fm.start() < i:
                continue
            j = fm.end()
            if rest[j] == "{":
                val, i = _braced(rest, j)
            else:
                v = re.match(r'"([^"]*)"|([^,]+)', rest[j:])
                val, i = (v.group(1) or v.group(2) or "").strip(), j + v.end()
            f[fm.group(1).lower()] = " ".join(val.replace("{", "").replace("}", "").split())
        out.append((m.group(1).lower(), key.strip(), f))
    return out


def fmt_authors(a):
    names = [n.strip() for n in a.split(" and ")]
    return ", ".join(names[:-1]) + (", and " if len(names) > 2 else " and ") + names[-1] if len(names) > 1 else names[0]


def references_md():
    lines = ["# References", ""]
    def plain(s):                                   # accent-insensitive sort (Aït-Sahalia before Avramov)
        return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    ents = sorted(bib_entries(ROOT / "docs" / "references.bib"),
                  key=lambda e: (plain(e[2].get("author", "").split(",")[0]), e[2].get("year", "")))
    for kind, key, f in ents:
        a, y, t = fmt_authors(f.get("author", "")), f.get("year", ""), f.get("title", "").replace("\\&", "&")
        if kind == "article":
            vol = f.get("volume", "")
            num = f"({f['number']})" if f.get("number") else ""
            pg = f", {f['pages'].replace('--', '–')}" if f.get("pages") else ""
            s = f"{a} ({y}). {t}. *{f.get('journal', '')}* {vol}{num}{pg}."
        elif kind in ("inproceedings", "incollection"):
            s = f"{a} ({y}). {t}. In *{f.get('booktitle', '')}*" + (f", pp. {f['pages'].replace('--', '–')}" if f.get("pages") else "") + "."
        elif kind == "book":
            s = f"{a} ({y}). *{t}*" + (f", {f['edition']}nd ed." if f.get("edition") == "2" else "") + f" {f.get('publisher', '')}."
        else:
            s = f"{a} ({y}). {t}. {f.get('howpublished', f.get('institution', ''))} {f.get('note', '')}".strip() + "."
        if "to verify" in f.get("note", ""):
            s += " †"
        lines.append(f"- {s}")
    lines += ["", "† Reference details to be verified before submission.", ""]
    return "\n".join(lines)


CSS = """
body{font-family:'DejaVu Serif',Georgia,serif;max-width:46em;margin:2.5em auto;padding:0 1em;color:#111;
     line-height:1.45;font-size:11pt;background:#fff}
h1{font-size:1.35em;margin-top:1.8em} h2{font-size:1.12em;margin-top:1.4em} h3{font-size:1em}
header h1.title{font-size:1.7em;text-align:center;margin-bottom:.2em} p.subtitle{text-align:center;font-style:italic}
p.author,p.date{text-align:center;margin:.2em}
div.abstract{margin:1.5em 2em;font-size:.95em} div.abstract-title{font-weight:bold;text-align:center}
figure{margin:1.2em auto;text-align:center;page-break-inside:avoid} figure img{max-width:100%}
figcaption{font-size:.88em;color:#333;margin-top:.4em;text-align:left}
table{border-collapse:collapse;margin:1em auto;font-size:.85em} tr{page-break-inside:avoid} thead{display:table-header-group}
th,td{border-top:1px solid #ccc;padding:.25em .6em;text-align:left} thead th{border-bottom:1.5px solid #333}
caption{caption-side:bottom;font-size:.88em;color:#333;padding-top:.4em;text-align:left}
code{font-size:.88em} math{font-size:1.05em}
@page{size:A4;margin:2cm}
"""


def assemble() -> str:
    """Concatenate paper/src/*.md in name order (the front matter contains the
    marker <!-- RESULTS-SECTIONS --> where the later parts go), number figures and
    tables, and resolve the cross-reference labels:
        @FIG:<figure file stem>  -> "Figure k"      (order of first appearance of the image)
        @TABCAP:<key>            -> "Table k."      (caption of a table)
        @TAB:<key>               -> "Table k"
    """
    parts = sorted((HERE / "src").glob("*.md"))
    front = parts[0].read_text()
    rest = "\n\n".join(p.read_text().strip() for p in parts[1:])
    doc = front.replace("<!-- RESULTS-SECTIONS -->", rest) if "<!-- RESULTS-SECTIONS -->" in front else front + rest
    figs = {}

    def fig_caption(m):
        cap, path = m.group(1), m.group(2)
        stem = Path(path).stem
        figs.setdefault(stem, len(figs) + 1)
        return f"![Figure {figs[stem]}. {cap}]({path})"
    doc = re.sub(r"!\[(.*?)\]\(([^)]+)\)", fig_caption, doc)
    lab = r"@FIG:([\w\-]+(?:\.\d+)?)"
    missing = set(re.findall(lab, doc)) - set(figs)
    if missing:
        raise SystemExit(f"figure references without a figure: {missing}")
    doc = re.sub(lab, lambda m: f"Figure {figs[m.group(1)]}", doc)
    tabs = {}
    for k in re.findall(r"@TABCAP:(\w+)", doc):
        tabs.setdefault(k, len(tabs) + 1)
    missing = set(re.findall(r"@TAB:(\w+)", doc)) - set(tabs)
    if missing:
        raise SystemExit(f"table references without a table: {missing}")
    doc = re.sub(r"@TABCAP:(\w+)", lambda m: f"Table {tabs[m.group(1)]}.", doc)
    doc = re.sub(r"@TAB:(\w+)", lambda m: f"Table {tabs[m.group(1)]}", doc)
    return doc


def to_pandoc(md: str) -> str:
    """GitHub's maths forms -> pandoc's: $`x`$ -> $x$ and ```math fences -> $$ blocks."""
    md = re.sub(r"\$`(.+?)`\$", lambda m: "$" + m.group(1) + "$", md)
    return re.sub(r"^([ \t]*)```math[ \t]*\n(.*?)\n[ \t]*```[ \t]*$",
                  lambda m: m.group(1) + "$$\n" + m.group(2) + "\n" + m.group(1) + "$$", md, flags=re.S | re.M)


def build():
    full = assemble().rstrip() + "\n\n" + references_md()
    full = full.replace("](../../outputs/", "](../outputs/")  # paths relative to paper/
    (HERE / "paper.md").write_text(full)
    full = to_pandoc(full)
    css = HERE / "paper.css"
    css.write_text(CSS)
    os.chdir(HERE)
    pypandoc.convert_text(full, "html5", format="markdown", outputfile=str(HERE / "paper.html"),
                          extra_args=["--standalone", "--mathml", f"--css={css.name}", "--embed-resources",
                                      "--resource-path=.:..", "--number-sections=false"])
    pypandoc.convert_text(full, "latex", format="markdown", outputfile=str(HERE / "paper.tex"),
                          extra_args=["--standalone", "--resource-path=.:.."])
    pypandoc.convert_text(full, "docx", format="markdown", outputfile=str(HERE / "paper.docx"),
                          extra_args=["--resource-path=.:.."])
    from playwright.sync_api import sync_playwright
    exe = None
    for cand in ("/opt/pw-browsers/chromium-1194/chrome-linux/chrome", "/opt/pw-browsers/chromium"):
        if Path(cand).exists() and Path(cand).is_file():
            exe = cand
            break
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=exe) if exe else p.chromium.launch()
        pg = b.new_page()
        pg.goto((HERE / "paper.html").as_uri())
        pg.wait_for_timeout(500)
        pg.pdf(path=str(HERE / "paper.pdf"), format="A4", print_background=True,
               margin=dict(top="18mm", bottom="18mm", left="16mm", right="16mm"))
        b.close()
    print("built:", ", ".join(str(HERE / f) for f in ("paper.html", "paper.pdf", "paper.tex", "paper.docx")))


if __name__ == "__main__":
    build()
