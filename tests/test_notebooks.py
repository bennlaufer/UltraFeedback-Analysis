import ast
import re
import shutil
from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

REPO_ROOT = Path(__file__).resolve().parents[1]
ANALYSIS_DIR = REPO_ROOT / "analysis"
SAMPLE_DIR = REPO_ROOT / "sample"
NOTEBOOK_NAMES = [
    "01-build-dataset.ipynb",
    "02-explore.ipynb",
    "03-prompt-tokens.ipynb",
    "04-data-prep.ipynb",
    "05-feature-engineering.ipynb",
    "06-model-prep.ipynb",
    "07-model-build.ipynb",
]
MAX_NOTEBOOK_BYTES = 200_000
ABSOLUTE_PATH_RE = re.compile(
    r"(?<![\w:./\\~-])(?:/[\w.~-]|//[\w.-])"
    r"|(?<![\w:./~-])\\\\+[\w.-]+\\"
    r"|(?<!\w)(?i:file):/+[\w.~-]"
    r"|(?<![A-Za-z])[A-Za-z]:[\\/]"
)
TEXT_ONLY_OUTPUT_TYPES = {"stream", "execute_result"}


def decoded_strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from decoded_strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from decoded_strings(item)


def check_code_cell(source):
    tree = ast.parse(source)
    for node in ast.walk(tree):
        assert not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)), (
            "def or class in a code cell"
        )
        is_exec = (isinstance(node, ast.Name) and node.id == "exec") or (
            isinstance(node, ast.Attribute) and node.attr == "exec"
        )
        assert not is_exec, "exec in a code cell"


def test_seven_notebooks_in_stage_order():
    assert sorted(path.name for path in ANALYSIS_DIR.glob("*.ipynb")) == NOTEBOOK_NAMES


@pytest.mark.parametrize("name", NOTEBOOK_NAMES)
def test_notebook_format(name):
    path = ANALYSIS_DIR / name
    nb = nbformat.read(path, as_version=4)

    assert (nb.nbformat, nb.nbformat_minor) == (4, 5)
    nbformat.validate(nb)
    assert nb.metadata.kernelspec.name == "python3"

    ids = [cell.id for cell in nb.cells]
    assert all(isinstance(cell_id, str) and cell_id for cell_id in ids)
    assert len(set(ids)) == len(ids)

    first = nb.cells[0]
    assert first.cell_type == "markdown" and re.match(r"# \S", first.source), "H1 intro missing"
    for previous, cell in zip(nb.cells, nb.cells[1:]):
        if cell.cell_type == "code":
            assert previous.cell_type == "markdown", "code cell without a markdown note before it"

    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        check_code_cell(cell.source)
        assert cell.outputs, "code cell has no saved output"
        for output in cell.outputs:
            assert output.output_type in TEXT_ONLY_OUTPUT_TYPES, f"non-text output {output.output_type}"
            if output.output_type == "execute_result":
                assert set(output.data) == {"text/plain"}, "non-text execute_result"

    assert path.stat().st_size < MAX_NOTEBOOK_BYTES
    for text in decoded_strings(nb):
        assert not ABSOLUTE_PATH_RE.search(text), f"absolute path in notebook: {text[:80]!r}"


def test_notebooks_run_in_fresh_kernels_on_sample(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    (root / "analysis").mkdir(parents=True)
    (root / "data").mkdir()
    for name in NOTEBOOK_NAMES:
        shutil.copy(ANALYSIS_DIR / name, root / "analysis" / name)
    for source in SAMPLE_DIR.glob("*.jsonl"):
        shutil.copy(source, root / "data" / source.name)
    shutil.copytree(REPO_ROOT / "vendor", root / "vendor")
    monkeypatch.setenv("ULTRAFEEDBACK_SAMPLE", "1")
    tmp = tmp_path / "tmp"
    tmp.mkdir()
    monkeypatch.setenv("TMPDIR", str(tmp))
    for name in ("TIKTOKEN_CACHE_DIR", "DATA_GYM_CACHE_DIR", "NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")
        monkeypatch.setenv(name.lower(), "http://127.0.0.1:9")

    for name in NOTEBOOK_NAMES:
        nb = nbformat.read(root / "analysis" / name, as_version=4)
        NotebookClient(
            nb,
            kernel_name="python3",
            timeout=600,
            resources={"metadata": {"path": str(root)}},
        ).execute()
