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


def test_bib_parser_skips_strings_and_comments(tmp_path):
    bib = tmp_path / "t.bib"
    bib.write_text('@string{jf = "Journal of Finance"}\n'
                   '@comment{old: @article{Fake, title={x}, author={y}, year={1}}}\n'
                   '@article{A1, author = "Doe, J. and {Smith}, K.", title = "On {"}{ReLU}{"} nets",\n'
                   '  year = 2020, journal = jf, pages={1--2}}\n'
                   '@book{B2,\n  title={T},\n  author={Roe, R.},\n  year={1999},\n}\n')
    ents = B.bib_entries(bib)
    assert [k for _, k, _ in ents] == ["A1", "B2"]
    f = ents[0][2]
    assert f["author"] == "Doe, J. and Smith, K." and f["title"] == 'On "ReLU" nets'
    assert f["year"] == "2020" and f["pages"] == "1--2"


def test_to_pandoc():
    md = ("x $`a_1`$ y\n\n```math\nb \\qquad (1.1)\n```\n\n`$code$` stays, `` $`kept`$ `` too\n\n"
          "```python\ns = \"$`x`$\"\n```\n\n  ```math\n  c\n  ```")
    out = B.to_pandoc(md)
    assert "$a_1$" in out and "$$\nb \\qquad (1.1)\n$$" in out and "`$code$`" in out
    assert "`` $`kept`$ ``" in out and 's = "$`x`$"' in out           # code is never converted
    assert "  $$\n  c\n  $$" in out
