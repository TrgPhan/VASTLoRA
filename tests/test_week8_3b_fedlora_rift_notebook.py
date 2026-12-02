from __future__ import annotations

import json
import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/kaggle_qwen_3b_week8_fedlora_rift_confirmation.ipynb"
EXPECTED_METHODS = [
    "raw",
    "fedrot",
    "flora_lora",
    "fedavg_lora",
    "flexlora",
    "rift",
    "rift_core",
    "rift_diag",
]


def _notebook() -> dict:
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))


def _cell_containing(fragment: str) -> str:
    for cell in _notebook()["cells"]:
        source = "".join(cell.get("source", []))
        if fragment in source:
            return source
    raise AssertionError(f"Notebook cell not found: {fragment}")


def test_all_code_cells_compile() -> None:
    for index, cell in enumerate(_notebook()["cells"]):
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), f"notebook-cell-{index}", "exec")


def test_settings_expose_exact_model_seed_and_variant_controls() -> None:
    source = _cell_containing("REPO_URL =")
    scope: dict = {}
    exec(compile(source, "settings-cell", "exec"), scope)

    assert scope["MODEL_NAME"] == "Qwen/Qwen2.5-3B-Instruct"
    assert len(scope["MODEL_REVISION"]) == 40
    assert scope["VARIANTS"] == EXPECTED_METHODS
    assert scope["NUM_SEEDS"] == 1
    assert scope["SEEDS"] is None
    assert scope["RUN_TRAINING"] is False


def test_runtime_matrix_changes_only_declared_metadata_and_method_fields(
    tmp_path: Path,
) -> None:
    base = json.loads(
        (ROOT / "configs/rift_core_heldout_confirmation_matrix.json").read_text(
            encoding="utf-8"
        )
    )
    source = _cell_containing("SUPPORTED_VARIANTS =")
    scope = {
        "json": json,
        "REPO_DIR": ROOT,
        "WORK_ROOT": tmp_path,
        "RUN_MODE": "confirmation",
    }
    exec(compile(source, "matrix-cell", "exec"), scope)
    matrix = scope["matrix"]

    assert matrix["methods"] == EXPECTED_METHODS
    assert matrix["tasks"] == base["tasks"]
    assert matrix["regimes"] == base["regimes"]
    assert matrix["runner"] == base["runner"]
    assert matrix["seeds"] == base["seeds"]
    expected_experiment = dict(base["experiment"])
    expected_experiment["factor_implementation"] = "persistent_factors_v2"
    assert matrix["experiment"] == expected_experiment


def test_runner_commands_always_pin_the_3b_model_and_revision() -> None:
    dry_run = _cell_containing("dry_run =")
    training = _cell_containing("if RUN_TRAINING and jobs:")

    for source in (dry_run, training):
        assert "'--model-name', MODEL_NAME" in source
        assert "'--model-revision', MODEL_REVISION" in source
    assert "CUDA_VISIBLE_DEVICES=str(gpu)" in training
    assert "if completed_job(job) and not FORCE_RERUN" in training


def test_every_selected_method_validates_for_every_week8_task() -> None:
    script = ROOT / "scripts/run_week8_classification_matrix.py"
    spec = importlib.util.spec_from_file_location("week8_3b_notebook_runner", script)
    assert spec is not None and spec.loader is not None
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    matrix = json.loads(
        (ROOT / "configs/rift_core_heldout_confirmation_matrix.json").read_text(
            encoding="utf-8"
        )
    )
    matrix["methods"] = list(EXPECTED_METHODS)
    matrix["experiment"]["factor_implementation"] = "persistent_factors_v2"
    regime = matrix["regimes"][0]

    for task in matrix["tasks"]:
        base = json.loads((ROOT / task["base_config"]).read_text(encoding="utf-8"))
        config = runner._build_config(base, task, regime, matrix)
        config["model"].update(
            name="Qwen/Qwen2.5-3B-Instruct",
            revision="aa8e72537993ba99e69dfaafa59ed015b17504d1",
        )
        for method in EXPECTED_METHODS:
            runner._validate_generated_config(config, method)


def test_summary_uses_current_result_schema() -> None:
    source = _cell_containing("rows = []")

    for key in (
        "final_accuracy",
        "final_class_nll",
        "harmful_update_rate",
        "late_harmful_update_rate",
    ):
        assert f"metrics.get('{key}')" in source
