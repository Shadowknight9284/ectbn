"""The documentation works: every code block runs and prints exactly the output shown below it."""
import ast
import contextlib
import io
import re
import runpy
import warnings
from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs" / "guide.md"
EXAMPLES = sorted((ROOT / "examples").glob("*.py"))
BLOCK = re.compile(r"```python\n(.*?)```(?:\n\n```text\n(.*?)```)?", re.S)

pytestmark = pytest.mark.skipif(not GUIDE.exists(), reason="docs are not part of the source distribution")


@pytest.mark.parametrize("name", ["docs/guide.md", "README.md"])
def test_code_blocks_print_the_output_shown(name, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    blocks = BLOCK.findall((ROOT / name).read_text())
    assert blocks
    namespace = {"__name__": "__main__"}
    for code, expected in blocks:
        out = io.StringIO()
        with contextlib.redirect_stdout(out), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            exec(compile(code, name, "exec"), namespace)
        assert out.getvalue() == expected, code


def test_guide_shows_the_same_functions_as_the_example():
    source = (ROOT / "examples" / "03_fit_your_event_log.py").read_text()
    functions = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)]
    assert functions
    for function in functions:
        assert ast.get_source_segment(source, function) in GUIDE.read_text()


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_example_runs(path, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    runpy.run_path(str(path), run_name="__main__")
    assert capsys.readouterr().out


def test_relative_links_in_the_guide_exist():
    for target in re.findall(r"\]\((?!https?:|#)([^)#]+)", GUIDE.read_text()):
        assert (GUIDE.parent / target).exists(), target


def test_readme_links_work_on_pypi():
    # PyPI shows the README without the repository, so relative links break there.
    assert not re.findall(r"\]\((?!https?:|#)([^)]+)\)", (ROOT / "README.md").read_text())
