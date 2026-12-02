"""Validate the generated Kaggle source bundle without downloads or training."""
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zlib

import nbformat

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/kaggle_qwen_1_5b_ravan_async_heldout.ipynb"


def test_notebook_bundle_is_current_and_supports_all_tasks_offline(tmp_path):
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(notebook)
    for index, cell in enumerate(notebook.cells):
        if cell.cell_type == "code":
            compile(cell.source, f"cell-{index}", "exec")
    scope = {}
    exec(notebook.cells[2].source, scope)
    payload = zlib.decompress(base64.b64decode(scope["BUNDLE_ZLIB_BASE64"]))
    assert hashlib.sha256(payload).hexdigest() in notebook.cells[1].source
    files = json.loads(payload)
    for relative, encoded in files.items():
        content = base64.b64decode(encoded)
        expected = (ROOT / relative).read_text(encoding="utf-8-sig").encode("utf-8")
        assert content == expected, f"stale bundle: {relative}"
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    plan = json.loads(subprocess.check_output([
        sys.executable, str(tmp_path / "scripts/run_ravan_confirmation.py"),
        "--output-root", str(tmp_path / "results"), "--mode", "confirmation", "--dry-run",
    ], cwd=tmp_path, text=True))
    assert plan["jobs"] == 24
    assert plan["seeds"] == list(range(6101, 6107))
    assert set(plan["tasks"]) == {"sst2", "qnli", "mnli_m", "mnli_mm"}
    assert "fedsteer" in plan["excluded"]
    assert not (tmp_path / "results").exists()
    development = json.loads(subprocess.check_output([
        sys.executable, str(tmp_path / "scripts/run_ravan_confirmation.py"),
        "--output-root", str(tmp_path / "dev"), "--mode", "development", "--profile", "delta",
        "--learning-rate", "2e-5", "--accumulation", "8", "--return-multiplier", "2", "--dry-run",
    ], cwd=tmp_path, text=True))
    assert development["jobs"] == 12
    assert development["seeds"] == [4101, 4102, 4103]
    assert development["method"] == "ravan_async_delta"
    assert development["examples_processed_per_job"] == 640
    assert development["example_config"]["dataset"]["eval_split"] == "validation"
    assert development["example_config"]["dataset"]["eval_examples"] == 512
    assert not (tmp_path / "dev").exists()
    assert 'PROFILE = "conservative"' in notebook.cells[1].source
    assert "SETTINGS_SHA256" in notebook.cells[1].source
