import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_week9_generation as runner
from build_week9_remote_release import build_release, source_files
from remote_week9_7b import connection, endpoint


def test_7b_pilot_preserves_science_and_changes_only_model_and_cohort(tmp_path):
    old = runner.load_matrix()
    pilot = runner.load_matrix(profile="qwen7b-pilot")
    assert runner.load_matrix() == old
    assert pilot["phase"] == "development"
    assert pilot["seeds"] == [9101]
    assert pilot["experiment"] == old["experiment"]
    assert pilot["methods"] == old["methods"]
    jobs = list(runner.specs(pilot, tmp_path / "7b"))
    assert len(jobs) == 7
    baseline = list(runner.specs(old, tmp_path / "old"))[0][2]
    for method, seed, config, result in jobs:
        assert seed == 9101
        assert config["dataset"] == baseline["dataset"]
        assert config["model"]["name"] == "Qwen/Qwen2.5-7B-Instruct"
        assert config["model"]["revision"] == "a09a35458c702b33eeacc393d103063234e8bc28"
        assert config["model"]["load_in_4bit"]
        assert config["model"]["target_modules"] == ["q_proj", "v_proj"]
        assert config["experiment"]["warmup_returns"] == 8
        assert config["experiment"]["collected_returns"] == 64
    assert pilot["name"] != old["name"]


def test_pilot_cannot_be_mislabeled_confirmation_or_combined_with_budget():
    with pytest.raises(ValueError, match="requires development"):
        runner.load_matrix("confirmation", profile="qwen7b-pilot")
    with pytest.raises(ValueError, match="cannot be combined"):
        runner.load_matrix(study="budget", profile="qwen7b-pilot")
    smoke = runner.load_matrix(smoke=True, profile="qwen7b-pilot")
    assert smoke["phase"] == "smoke" and smoke["seeds"] == [9001]
    assert smoke["experiment"]["collected_returns"] == 5
    assert smoke["tasks"][0]["model_overrides"]["name"].endswith("7B-Instruct")


def test_7b_convergence_profile_extends_budget_without_changing_method_math(tmp_path):
    old = runner.load_matrix()
    study = runner.load_matrix(profile="qwen7b-convergence")
    assert study["phase"] == "development"
    assert study["seeds"] == [9101]
    assert study["methods"] == ["raw", "spectral_surgery", "alignfed_calibration", "rift_core"]
    assert study["experiment"]["warmup_returns"] == old["experiment"]["warmup_returns"] == 8
    assert study["experiment"]["collected_returns"] == 512
    assert study["experiment"]["generation_eval_returns"] == [64, 128, 256, 512]
    for key in ("calibration_gradient_examples", "calibration_gate_examples", "monitor_examples",
                "rift_core", "spectral_surgery", "rift_step_scales"):
        assert study["experiment"][key] == old["experiment"][key]
    assert study["tasks"][0]["prompt_format"] == "chat_concise_v1"
    assert study["tasks"][0]["eligibility_prompt_formats"] == ["chat_v1", "chat_concise_v1"]
    assert study["tasks"][0]["model_overrides"]["name"] == "Qwen/Qwen2.5-7B-Instruct"
    assert study["tasks"][0]["model_overrides"]["gradient_checkpointing"] is False
    assert study["gates"]["baselines"] == ["raw", "alignfed_calibration", "spectral_surgery"]
    assert len(list(runner.specs(study, tmp_path / "7b-convergence"))) == 4

    smoke = runner.load_matrix(smoke=True, profile="qwen7b-convergence")
    assert smoke["experiment"]["collected_returns"] == 5
    assert smoke["experiment"]["generation_eval_returns"] == [2, 5]
    with pytest.raises(ValueError, match="requires development"):
        runner.load_matrix("confirmation", profile="qwen7b-convergence")
    with pytest.raises(ValueError, match="cannot be combined"):
        runner.load_matrix(study="budget", profile="qwen7b-convergence")


def test_7b_post_profile_is_separate_rift_diagnostic_cohort(tmp_path):
    post = runner.load_matrix(profile="qwen7b-rift-diagnostics")
    assert post["methods"] == ["rift", "rift_diag"]
    assert post["seeds"] == [9101]
    assert post["experiment"]["collected_returns"] == 512
    assert post["experiment"]["generation_eval_returns"] == [64, 128, 256, 512]
    assert post["tasks"][0]["model_overrides"]["name"] == "Qwen/Qwen2.5-7B-Instruct"
    assert len(list(runner.specs(post, tmp_path / "post"))) == 2


def test_7b_seed9102_profile_has_six_methods_and_distinct_seed(tmp_path):
    followup = runner.load_matrix(profile="qwen7b-seed9102")
    assert followup["methods"] == [
        "raw", "spectral_surgery", "alignfed_calibration", "rift", "rift_diag", "rift_core"
    ]
    assert followup["seeds"] == [9102]
    assert followup["experiment"]["collected_returns"] == 512
    assert followup["experiment"]["generation_eval_returns"] == [64, 128, 256, 512]
    assert len(list(runner.specs(followup, tmp_path / "seed9102"))) == 6


def test_one_shot_completion_keeps_exact_two_plus_six_scientific_profiles():
    post = runner.load_matrix(profile="qwen7b-rift-diagnostics")
    followup = runner.load_matrix(profile="qwen7b-seed9102")
    assert [(post["seeds"], post["methods"]), (followup["seeds"], followup["methods"])] == [
        ([9101], ["rift", "rift_diag"]),
        ([9102], ["raw", "spectral_surgery", "alignfed_calibration", "rift", "rift_diag", "rift_core"]),
    ]
    remote_script = (ROOT / "scripts/run_week9_7b_remote.sh").read_text(encoding="utf-8")
    pipeline_script = (ROOT / "scripts/run_week9_7b_completion.sh").read_text(encoding="utf-8")
    assert "completion_profiles=(qwen7b-rift-diagnostics qwen7b-seed9102)" in remote_script
    assert '--workers-per-gpu "$workers_per_gpu"' in remote_script
    assert "run_phase bootstrap" in pipeline_script
    assert pipeline_script.index("run_phase bootstrap") < pipeline_script.index("run_phase preflight-completion")
    assert pipeline_script.index("run_phase preflight-completion") < pipeline_script.index("run_phase completion")


def test_deploy_completion_dry_run_uploads_and_starts_exactly_one_remote_pipeline(tmp_path):
    release_dir = tmp_path / "rift-week9-7b-0123456789ab"
    release_dir.mkdir()
    archive = release_dir / "source.tar.gz"
    archive.write_bytes(b"frozen release")
    metadata = {
        "release_id": release_dir.name,
        "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
    }
    release = release_dir / "release.json"
    release.write_text(json.dumps(metadata), encoding="utf-8")
    completed = subprocess.run(
        [sys.executable, str(ROOT / "scripts/remote_week9_7b.py"), "deploy-completion",
         "--host", "127.0.0.1", "--port", "2222", "--release", str(release), "--dry-run"],
        text=True, capture_output=True, check=True,
    )
    assert completed.stdout.count("tmux new-session") == 1
    assert "run_week9_7b_completion.sh" in completed.stdout
    assert "2 seed9101 jobs -> 6 seed9102 jobs" in completed.stdout


@pytest.mark.parametrize("host,user", [("--help", "root"), ("x;touch", "root"), ("host", "root;id")])
def test_remote_endpoint_rejects_shell_and_option_injection(host, user):
    with pytest.raises(ValueError):
        endpoint(host, user)


def test_scp_uses_ssh_transport_without_requiring_sftp():
    class Args:
        port = 30004
        identity = None

    command = connection(Args(), scp=True)
    assert command[:3] == ["scp", "-O", "-P"]
    assert "ServerAliveCountMax=6" in command


def test_snapshot_includes_uncommitted_code_but_not_credentials_or_outputs(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    (repo / "pyproject.toml").write_text('[project]\nname="test"\n')
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=Test", "-c", "user.email=test@localhost",
                    "-c", "commit.gpgsign=false", "commit", "-qm", "init"], check=True)
    (repo / "scripts").mkdir()
    (repo / "scripts" / "new.py").write_text("print('new')\n")
    (repo / "scripts" / "kaggle.json").write_text('{"key":"secret"}')
    (repo / "outputs").mkdir()
    (repo / "outputs" / "result.json").write_text("{}")
    selected = dict(source_files(repo))
    assert "scripts/new.py" in selected
    assert "scripts/kaggle.json" not in selected
    assert not any(p.startswith("outputs/") for p in selected)
    metadata = build_release(repo, tmp_path / "release")
    assert metadata["source_worktree_dirty"]
    assert len(metadata["snapshot_commit"]) == 40
    import tarfile
    with tarfile.open(metadata["archive"]) as archive:
        member = archive.extractfile(metadata["release_id"] + "/release_source_manifest.json")
        manifest = json.load(member)
        assert "scripts/new.py" in manifest["files_sha256"]
