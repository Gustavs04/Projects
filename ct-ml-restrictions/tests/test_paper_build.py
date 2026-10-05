"""The paper build: the bibliography must parse completely (an earlier parser silently
returned no entries, leaving the reference list empty) and GitHub's maths forms must
convert back to pandoc's."""
import importlib.util
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("build", ROOT / "paper" / "build.py")
B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(B)


def test_every_bib_entry_parses():
    txt = (ROOT / "docs" / "references.bib").read_text()
    n_entries = len(re.findall(r"^@\w+\{", txt, flags=re.M))
    ents = B.bib_entries(ROOT / "docs" / "references.bib")
    assert len(ents) == n_entries > 40
    assert all(f.get("title") and f.get("author") and f.get("year") for _, _, f in ents)
    assert len({k for _, k, _ in ents}) == len(ents)                  # no duplicate keys
    assert B.references_md().count("\n- ") == n_entries


def test_to_pandoc():
    md = "x $`a_1`$ y\n\n```math\nb \\qquad (1.1)\n```\n\n`$code$` stays"
    out = B.to_pandoc(md)
    assert "$a_1$" in out and "$$\nb \\qquad (1.1)\n$$" in out and "`$code$`" in out
