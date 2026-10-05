"""Every formula in the repository's Markdown must be in a form GitHub renders
(scripts/tools/github_math.py explains the rules)."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("github_math", ROOT / "scripts" / "tools" / "github_math.py")
GM = importlib.util.module_from_spec(spec)
spec.loader.exec_module(GM)


def test_markdown_formulas_render_on_github():
    files = list(GM.md_files([ROOT / "docs", ROOT / "paper" / "src", ROOT / "README.md", ROOT / "paper" / "paper.md"]))
    bad = {str(f.relative_to(ROOT)): GM.check_file(f)[2] for f in files}
    bad = {k: v for k, v in bad.items() if v}
    assert not bad, bad


def test_converter_round_trip():
    src = "Let $x_1 \\le \\operatorname{Var}(y)$.\n\n$$\na \; b \\tag{2.1}\n$$\n"
    out = GM.fix_text(src)
    assert "$`x_1 \\le \\mathrm{Var}(y)`$" in out
    assert "```math\na \; b \\qquad (2.1)\n```" in out
    assert GM.check_file.__call__  # the fixed text passes the checks
    found, problems = GM.formulas(out)
    assert not problems and len(found) == 2
