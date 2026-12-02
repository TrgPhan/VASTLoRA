"""Package tested RAVAN sources with a pinned public GitHub checkout.

The embedded source bundle avoids requiring publication of unrelated local work.
Run this generator again after editing any bundled file.
"""
from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
import zlib

ROOT = Path(__file__).resolve().parents[1]
BASE_COMMIT = "ca4ceddc3126826326366b6965c353b8ea574a88"
DESTINATION = ROOT / "notebooks/kaggle_qwen_1_5b_ravan_async_heldout.ipynb"


def build():
    paths = sorted({*ROOT.joinpath("src").rglob("*.py"),
                    ROOT / "scripts/run_kaggle_3b.py", ROOT / "scripts/run_alignfed_reference.py",
                    ROOT / "scripts/run_week8_classification_matrix.py", ROOT / "scripts/run_ravan_confirmation.py",
                    ROOT / "scripts/audit_ravan_results.py",
                    ROOT / "tests/test_ravan_confirmation.py",
                    ROOT / "configs/ravan_async_stability_study.json",
                    ROOT / "configs/rift_core_heldout_confirmation_matrix.json",
                    ROOT / "configs/local_1_5b_rift_development.json"})
    # Canonical UTF-8/LF source makes the bundle reproducible across Git checkouts.
    # The payload hash still fingerprints the exact bytes deployed to Kaggle.
    files = {p.relative_to(ROOT).as_posix(): base64.b64encode(
        p.read_text(encoding="utf-8-sig").encode("utf-8")).decode() for p in paths}
    payload = json.dumps(files, sort_keys=True).encode()
    packed = base64.b64encode(zlib.compress(payload, 9)).decode()
    sha = hashlib.sha256(payload).hexdigest()
    cells = []

    def cell(kind, text):
        result = {"cell_type": kind, "id": f"ravan-{len(cells)}", "metadata": {}, "source": text.splitlines(keepends=True)}
        if kind == "code":
            result.update(execution_count=None, outputs=[])
        cells.append(result)

    cell("markdown", """# RAVAN async: stability study and held-out supplement

Qwen2.5-1.5B-Instruct; SST-2, QNLI, MNLI-m, MNLI-mm; confirmation seeds 6101-6106 (24 jobs).
Enable Internet and GPU T4 x2. Each GPU runs one independent job.

**Fidelity:** RAVAN multi-head `s B H A`, frozen orthogonal bases, learned H/scales, product upload,
and random head selection; asynchronous freshness-weighted interpolation is a documented adaptation.
Profiles expose LR, accumulation, aggregation and environment ablations. Client trainable-parameter caps are matched,
NOT effective rank, memory or runtime. No server rank-8 recompression. This is not a full reproduction of
the original RAVAN benchmark. No automatic GO verdict or modification of the existing results board.

**FedSteer is excluded:** the existing diagnostic projection is not its inactive-client replay algorithm.
This notebook does not run RIFT, AlignFed, Spectral or a mislabeled FedSteer placeholder.

The public GitHub base is pinned. New tested sources are bundled below with SHA256 and overlaid explicitly;
they do not require a new GitHub push. The bundle is source code, not model weights or experimental results.
Reference: https://arxiv.org/abs/2506.05568, Eqs. 7-8 and Gram-Schmidt/random-selection variants.

Start with smoke, then development. `conservative` is an untested candidate: LR 5e-5,
accumulation 4, original async interpolation. It is not a guaranteed improvement.
`delta` changes aggregation and is labeled ravan_async_delta. `equal_speed` and `iid`
are environment controls; they are not directly comparable with the old results board.
""")
    cell("code", f'''from pathlib import Path
import base64
import hashlib
import json
import os
import subprocess
import sys
import zipfile
import zlib
from IPython.display import display, Markdown, FileLink

RUN_MODE = "smoke"  # smoke: 4 jobs; development: 12 jobs; confirmation: 24 jobs.
PROFILE = "conservative"  # legacy, lr_only, conservative, delta, equal_speed, iid
LEARNING_RATE = None  # Optional override, e.g. 2e-5, 5e-5, 1e-4, 2e-4.
ACCUMULATION = None  # Optional effective batch override (microbatch remains 1).
RETURN_MULTIPLIER = 1  # 4 with accumulation=1 matches examples of 40 returns x accumulation=4.
TASKS = ["sst2", "qnli", "mnli_m", "mnli_mm"]
GPU_IDS = [0, 1]
MAX_JOBS = None  # Cap new jobs only; None runs all missing jobs.
RESUME_ROOTS = []  # Directory containing task folders from THIS bundle and mode.
REPO_URL = "https://github.com/TrgPhan/VASTLoRA.git"
REPO_REF = "{BASE_COMMIT}"
BUNDLE_SHA256 = "{sha}"
WORK_ROOT = Path("/kaggle/working")
REPO_DIR = WORK_ROOT / ("RIFTLoRA-ravan-" + BUNDLE_SHA256[:12])
RUN_SETTINGS = dict(mode=RUN_MODE, profile=PROFILE, learning_rate=LEARNING_RATE,
                    accumulation=ACCUMULATION, return_multiplier=RETURN_MULTIPLIER, tasks=TASKS)
SETTINGS_SHA256 = hashlib.sha256(json.dumps(RUN_SETTINGS, sort_keys=True).encode()).hexdigest()
OUTPUT_ROOT = WORK_ROOT / ("ravan_v2_" + RUN_MODE + "_" + PROFILE + "_" + SETTINGS_SHA256[:8] + "_" + BUNDLE_SHA256[:8])
if RUN_MODE not in {{"smoke", "development", "confirmation"}}:
    raise ValueError("Unknown RUN_MODE")
if not TASKS or len(set(TASKS)) != len(TASKS) or not set(TASKS).issubset({{"sst2", "qnli", "mnli_m", "mnli_mm"}}):
    raise ValueError("Unknown or duplicate tasks")
EXPECTED_JOBS = len(TASKS) * {{"smoke": 1, "development": 3, "confirmation": 6}}[RUN_MODE]
WORK_ROOT.mkdir(parents=True, exist_ok=True)
print({{"settings": RUN_SETTINGS, "expected_jobs": EXPECTED_JOBS,
       "output": str(OUTPUT_ROOT), "bundle": BUNDLE_SHA256}})
''')
    cell("code", f'BUNDLE_ZLIB_BASE64 = "{packed}"\n')
    cell("code", '''payload = zlib.decompress(base64.b64decode(BUNDLE_ZLIB_BASE64))
if hashlib.sha256(payload).hexdigest() != BUNDLE_SHA256:
    raise RuntimeError("Source bundle checksum mismatch")
files = json.loads(payload)
if not REPO_DIR.exists():
    subprocess.run(["git", "clone", "--no-checkout", REPO_URL, str(REPO_DIR)], check=True)
    subprocess.run(["git", "checkout", "--detach", REPO_REF], cwd=REPO_DIR, check=True)
actual = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_DIR, text=True).strip()
if actual != REPO_REF:
    raise RuntimeError("Wrong base checkout; use a separate REPO_DIR")
marker = REPO_DIR / ".ravan_bundle.json"
if not marker.exists():
    dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=normal"], cwd=REPO_DIR, text=True).strip()
    if dirty:
        raise RuntimeError("Refusing to overlay a modified checkout")
    for relative, encoded in files.items():
        target = (REPO_DIR / relative).resolve()
        if not target.is_relative_to(REPO_DIR.resolve()):
            raise RuntimeError("Unsafe bundle path")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(base64.b64decode(encoded))
    marker.write_text(json.dumps({"base_commit": REPO_REF, "bundle_sha256": BUNDLE_SHA256}))
if json.loads(marker.read_text())["bundle_sha256"] != BUNDLE_SHA256:
    raise RuntimeError("Different bundle already installed")
for relative, encoded in files.items():
    if (REPO_DIR / relative).read_bytes() != base64.b64decode(encoded):
        raise RuntimeError("Modified bundled source: " + relative)
print("Verified GitHub base plus explicit source bundle:", REPO_REF, BUNDLE_SHA256)
''')
    cell("code", '''# Preserve Kaggle CUDA Torch; remove unused torchao incompatible with this PEFT stack.
import importlib.metadata as metadata
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torchao"], check=True)
constraint = WORK_ROOT / "ravan-torch-constraint.txt"
constraint.write_text("torch==" + metadata.version("torch") + "\\n")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-c", str(constraint),
                "-e", ".[scale,dev]", "filelock>=3.13", "transformers==5.10.2", "peft==0.20.0",
                "accelerate==1.14.0", "bitsandbytes==0.50.2", "datasets==5.0.0"], cwd=REPO_DIR, check=True)
subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_ravan_confirmation.py"], cwd=REPO_DIR, check=True)
subprocess.run(["nvidia-smi"], check=True)
RUNNER = REPO_DIR / "scripts/run_ravan_confirmation.py"
common = [sys.executable, "-u", str(RUNNER), "--mode", RUN_MODE, "--output-root", str(OUTPUT_ROOT)]
common.extend(["--profile", PROFILE, "--return-multiplier", str(RETURN_MULTIPLIER)])
if LEARNING_RATE is not None:
    common.extend(["--learning-rate", str(LEARNING_RATE)])
if ACCUMULATION is not None:
    common.extend(["--accumulation", str(ACCUMULATION)])
for task in TASKS:
    common.extend(["--task", task])
plan = json.loads(subprocess.check_output(common + ["--dry-run"], cwd=REPO_DIR, text=True))
assert plan["jobs"] == EXPECTED_JOBS
display(plan)
''')
    cell("code", '''# Pre-download once before starting both workers; no model is instantiated in the notebook process.
prefetch = """
import json
from pathlib import Path
from huggingface_hub import snapshot_download
from datasets import load_dataset
base = json.loads(Path('configs/local_1_5b_rift_development.json').read_text())
snapshot_download(base['model']['name'], revision=base['model']['revision'])
for subset in ['sst2', 'qnli', 'mnli']:
    load_dataset(base['dataset']['hub_path'], subset, revision=base['dataset']['revision'])
"""
subprocess.run([sys.executable, "-c", prefetch], cwd=REPO_DIR, check=True)
''')
    cell("markdown", """## Run and resume

Run smoke first, then development (seeds 4101-4103, 512 eval). After choosing settings on dev,
change RUN_MODE to confirmation (seeds 6101-6106, 1024 eval) and rerun from settings.
The historical confirmation cohort has already been examined; this is a historical retest, not fresh evidence.
Development SST-2 uses official validation and still excludes historical heldout rows from the client pool.
Every declared seed stays in the completion ledger.
Compare legacy to lr_only, lr_only to conservative, and conservative to delta/equal_speed/iid.
Accumulation 4 uses four times as many client examples per return. For an equal-example control,
run lr_only with RETURN_MULTIPLIER=4. This changes the return budget, which is recorded explicitly.
Completed results are reused only if config, source fingerprint and CSV checksums match.
Mid-job training resume is not supported: an interrupted job restarts from zero with the same seed.
Failure/OOM stops the workers without changing model logic, sample count, rank or batch size.
Do not reuse old RIFT/Spectral results as RAVAN results or interpret incomplete jobs as zero scores.
To resume another session, attach saved outputs and set RESUME_ROOTS to the corresponding output folder.
""")
    cell("code", '''OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
(OUTPUT_ROOT / "source_bundle.json").write_bytes(payload)
(OUTPUT_ROOT / "source_provenance.json").write_text(json.dumps({"base_commit": REPO_REF, "bundle_sha256": BUNDLE_SHA256}, indent=2))
(OUTPUT_ROOT / "notebook_settings.json").write_text(json.dumps(RUN_SETTINGS, indent=2))
command = list(common)
for gpu in GPU_IDS:
    command.extend(["--gpu", str(gpu)])
for path in RESUME_ROOTS:
    command.extend(["--resume-root", str(path)])
if MAX_JOBS is not None:
    command.extend(["--max-jobs", str(MAX_JOBS)])
# Send SIGINT to the launcher so it can terminate and wait for its worker processes.
process = subprocess.Popen(command, cwd=REPO_DIR)
try:
    code = process.wait()
except KeyboardInterrupt:
    import signal
    process.send_signal(signal.SIGINT)
    process.wait()
    raise
if code:
    raise RuntimeError("Experiment stopped; inspect logs, then run summary/archive cells. No automatic fallback.")
''')
    cell("code", '''subprocess.run(common + ["--summarize-only"], cwd=REPO_DIR, check=True)
display(Markdown((OUTPUT_ROOT / "results.md").read_text()))
display(json.loads((OUTPUT_ROOT / "completion.json").read_text()))
# Optional CPU audit, including independent NLL recomputation and per-class collapse statistics.
if any(OUTPUT_ROOT.glob("*/ravan_async_seed*/result.json")):
    subprocess.run([sys.executable, "scripts/audit_ravan_results.py", "--output-root", str(OUTPUT_ROOT),
                    "--report", str(OUTPUT_ROOT / "prediction_audit.json")], cwd=REPO_DIR, check=True)
archive = WORK_ROOT / (OUTPUT_ROOT.name + ".zip")
with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as handle:
    for path in OUTPUT_ROOT.rglob("*"):
        if path.is_file() and path.name != ".launcher.lock":
            handle.write(path, path.relative_to(OUTPUT_ROOT.parent))
display(FileLink(str(archive)))
''')
    notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                                "language_info": {"name": "python", "version": "3.12"}},
                "nbformat": 4, "nbformat_minor": 5}
    for index, entry in enumerate(cells):
        if entry["cell_type"] == "code":
            compile("".join(entry["source"]), f"cell-{index}", "exec")
    DESTINATION.write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")
    print(f"Built {DESTINATION.name}: {len(files)} bundled files, SHA256={sha}")


if __name__ == "__main__":
    build()
