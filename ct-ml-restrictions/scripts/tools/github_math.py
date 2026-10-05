"""Write the Markdown formulas in the forms GitHub renders, and check that they are.

GitHub runs its Markdown parser first and MathJax 3.2 afterwards, which breaks formulas
written for pandoc or LaTeX in four ways:

1. ``$$ ... $$`` blocks pass through Markdown, which reads ``\\;``, ``\\,``, ``\\{`` as
   backslash escapes and hands MathJax ``;``, ``,``, ``{``. Display maths therefore goes
   in a fenced block that opens with three backticks and the word math.
2. Inline ``$...$`` containing ``_`` or ``*`` can pair up as emphasis, and backslash
   escapes are eaten too. Inline maths is written ``$`...`$`` (a code span between
   dollars), which Markdown leaves alone. Inside emphasis or a link GitHub never looks
   for maths at all.
3. Some macros are refused outright ("The following macros are not allowed: ...").
   The list is GitHub's, as measured by others; ``\\operatorname`` is the common one,
   replaced by ``\\mathrm``.
4. Inside a math fence a ``<`` followed by a letter is read as an HTML tag and the rest
   of the formula disappears; we write ``\\lt``. A page may hold at most 2000 opening
   braces of maths (and a formula 1000).

Equation numbers are written ``\\qquad (2.1)`` at the end of a display formula, not
``\\tag`` (pandoc's maths reader does not accept ``\\tag`` outside an environment
either, so the paper keeps the inline form).

    python scripts/tools/github_math.py --fix docs paper/src README.md
    python scripts/tools/github_math.py --check docs paper/src README.md paper/paper.md
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REFUSED = ["DeclareMathOperator", "DeclarePairedDelimiters", "renewtagform", "newtagform", "colorbox",
           "fcolorbox", "hphantom", "vphantom", "phantom", "operatorname", "Newextarrow", "definecolor",
           "mathchoice", "unicode", "mmlToken", "newcommand", "renewcommand", "def", "require", "bbox",
           "href", "class", "cssId", "style", "html"]
BRACES_PAGE, BRACES_FORMULA = 2000, 1000
# CommonMark: a backtick fence's info string has no backticks; a closing fence has none
FENCE = re.compile(r"^( {0,3})(`{3,}(?=[^`]*$)|~{3,})(.*)$")
DISPLAY_CLOSE = re.compile(r"^(.*?)\$\$\s*([.,;:]?)\s*$")
INLINE_CODE_FORM = re.compile(r"\$`(.+?)`\$")


# ------------------------------------------------------------------ rewriting a formula
def fix_tex(tex: str, display: bool) -> str:
    tex = re.sub(r"\\operatorname\*?\{([^}]*)\}", r"\\mathrm{\1}", tex)
    if display:
        tex = re.sub(r"\\tag\{([^}]*)\}", r"\\qquad (\1)", tex)
        tex = re.sub(r"<(?=\s*[A-Za-z/!?])", r"\\lt ", tex)
    return tex


def _closes(line, marker):
    """A closing fence: the same character, at least as long, and no info string."""
    s = line.strip()
    return len(line) - len(line.lstrip()) <= 3 and set(s) == {marker[0]} and len(s) >= len(marker)


def _iter_blocks(lines):
    """Yield (kind, start, end) over the file: 'code' fences, 'math' fences, '$$' display
    blocks and 'text' runs (one line at a time). A '$$' block must close on a line that
    ends in '$$' (optionally followed by punctuation); an unclosed one is left as text."""
    i = 0
    while i < len(lines):
        m = FENCE.match(lines[i])
        if m:
            marker = m.group(2)
            j = i + 1
            while j < len(lines) and not _closes(lines[j], marker):
                j += 1
            yield ("math" if m.group(3).strip() == "math" else "code", i, min(j, len(lines) - 1))
            i = j + 1
            continue
        s = lines[i].strip()
        if s.startswith("$$"):
            if DISPLAY_CLOSE.match(s[2:]) and s[2:].strip() not in ("", ".", ",", ";", ":"):
                yield ("display", i, i)                # $$ ... $$ on one line
                i += 1
                continue
            if s == "$$":
                j = i + 1
                while j < len(lines) and not DISPLAY_CLOSE.match(lines[j].strip()):
                    j += 1
                if j < len(lines):
                    yield ("display", i, j)
                    i = j + 1
                    continue
            yield ("unclosed", i, i)                    # leave it alone, report it
            i += 1
            continue
        yield ("text", i, i)
        i += 1


def _display_body(block_lines):
    """The TeX between the $$ delimiters and any punctuation after the closing $$."""
    joined = "\n".join(block_lines).strip()
    m = re.match(r"^\$\$(.*?)\$\$\s*([.,;:]?)\s*$", joined, flags=re.S)
    return m.group(1).strip("\n"), m.group(2)


def _split_code_spans(text):
    """Split a paragraph into (is_code, chunk) so that maths inside `code` is left alone;
    the $`...`$ form counts as maths, not code."""
    out, i, buf = [], 0, ""
    while i < len(text):
        if text.startswith("$`", i):
            close = text.find("`$", i + 2)
            if close != -1:
                buf += text[i:close + 2]
                i = close + 2
                continue
        if text[i] == "`":
            run = len(text[i:]) - len(text[i:].lstrip("`"))
            close = text.find("`" * run, i + run)
            if close != -1:
                out.append((False, buf))
                out.append((True, text[i:close + run]))
                buf, i = "", close + run
                continue
        buf += text[i]
        i += 1
    out.append((False, buf))
    return out


INLINE = re.compile(r"(?<![\\$`])\$(?![\s$`])((?:\\\$|[^$])+?)(?<![\s\\])\$(?![\d$])", re.S)


def fix_inline(par: str, table_row: bool) -> str:
    def rep(m):
        tex = fix_tex(m.group(1), display=False).replace("\n", " ")
        if table_row:  # a | inside a table cell ends the cell
            tex = tex.replace("\\|", "\\Vert{}").replace("|", "\\vert{}")
        return f"$`{tex}`$"
    return "".join(chunk if code else INLINE.sub(rep, chunk) for code, chunk in _split_code_spans(par))


def fix_text(text: str) -> str:
    lines = text.split("\n")
    out = []
    para: list[str] = []

    def flush():
        if para:
            joined = "\n".join(para)
            out.extend(fix_inline(joined, table_row=joined.lstrip().startswith("|")).split("\n"))
            para.clear()

    for kind, a, b in _iter_blocks(lines):
        if kind == "code":
            flush()
            out.extend(lines[a:b + 1])
        elif kind == "math":
            flush()
            out.append(lines[a])
            out.extend(fix_tex(l, display=True) for l in lines[a + 1:b])
            out.append(lines[b])
        elif kind == "display":
            flush()
            indent = re.match(r"\s*", lines[a]).group(0)
            body, punct = _display_body(lines[a:b + 1])
            body = fix_tex(body, display=True)
            out.append(indent + "```math")
            out.extend(indent + l.strip() if l.strip() else "" for l in body.split("\n") if l.strip())
            out.append(indent + "```")
            if punct:                                   # '$$.' : keep the full stop as text
                out.append(indent + punct)
        elif kind == "unclosed":
            flush()
            out.append(lines[a])
        else:
            line = lines[a]
            if not line.strip() or line.lstrip().startswith("|") != (para and para[0].lstrip().startswith("|")):
                flush()
            if line.strip():
                para.append(line)
                if line.lstrip().startswith("|"):  # table rows are their own units
                    flush()
            else:
                out.append(line)
    flush()
    return "\n".join(out)


# ------------------------------------------------------------------ checking
def formulas(text: str):
    """Yield (line, display, tex) for every formula in GitHub's forms, plus problems for
    forms GitHub does not render reliably."""
    lines = text.split("\n")
    found, problems = [], []
    for kind, a, b in _iter_blocks(lines):
        if kind == "math":
            found.append((a + 1, True, "\n".join(lines[a + 1:b])))
        elif kind == "display":
            problems.append((a + 1, "$$ display maths: use a ```math fence"))
        elif kind == "unclosed":
            problems.append((a + 1, "$$ without a closing $$"))
        elif kind == "text":
            line = lines[a]
            if line.lstrip().startswith("!["):
                continue  # figure captions are alt text on GitHub (shown by the paper build)
            for code, chunk in _split_code_spans(line):
                if code:
                    continue
                if "$$" in chunk:
                    problems.append((a + 1, "inline $$ (GitHub's $$ depends on the Markdown around it)"))
                for m in INLINE.finditer(chunk):
                    problems.append((a + 1, f"inline $...$ (write $`...`$): ${m.group(1)[:40]}$"))
            for m in INLINE_CODE_FORM.finditer(line):
                found.append((a + 1, False, m.group(1)))
                if line.lstrip().startswith("|") and "|" in m.group(1):
                    problems.append((a + 1, "'|' inside a formula in a table row ends the cell: write \\vert"))
    # GitHub does not look for maths inside emphasis; emphasis can span the lines of a paragraph
    para, start = [], 0
    blocks = list(_iter_blocks(lines)) + [("end", len(lines), len(lines))]
    for kind, a, b in blocks:
        if kind == "text" and lines[a].strip() and not lines[a].lstrip().startswith(("![", "|", "#")):
            if not para:
                start = a
            para.append(lines[a])
            continue
        if para:
            masked = INLINE_CODE_FORM.sub("\0", " ".join(para))
            for m in re.finditer(r"(?<![*\w])([*_])(?![*_\s])([^*_]+?)(?<![\s*_])\1(?![*\w])", masked):
                if "\0" in m.group(2):
                    problems.append((start + 1, "maths inside emphasis is not rendered by GitHub"))
            para = []
    return found, problems


def check_file(path: Path):
    text = path.read_text()
    found, problems = formulas(text)
    total = 0
    for line, display, tex in found:
        for name in REFUSED:
            if re.search(r"\\" + name + r"(?![A-Za-z])", tex):
                problems.append((line, f"refused macro \\{name}"))
        if display and re.search(r"<\s*[A-Za-z/!?]", tex):
            problems.append((line, "'<' before a letter inside a math fence: write \\lt"))
        if "\\tag" in tex:
            problems.append((line, "\\tag: write \\qquad (n.m)"))
        n = tex.count("{")
        total += n
        if n > BRACES_FORMULA:
            problems.append((line, f"{n} braces in one formula"))
    if total > BRACES_PAGE:
        problems.append((0, f"{total} opening braces of maths on the page (GitHub stops at {BRACES_PAGE})"))
    return len(found), total, sorted(problems)


def md_files(paths):
    for p in map(Path, paths):
        yield from (sorted(p.rglob("*.md")) if p.is_dir() else [p])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--fix", action="store_true")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    bad = 0
    for f in md_files(a.paths):
        if a.fix:
            new = fix_text(f.read_text())
            if new != f.read_text():
                f.write_text(new)
                print("fixed", f)
        if a.check or not a.fix:
            n, braces, probs = check_file(f)
            for line, msg in probs:
                print(f"{f}:{line}: {msg}")
            bad += len(probs)
            print(f"{f}: {n} formulas, {braces} braces, {len(probs)} problems")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
