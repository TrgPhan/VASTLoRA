"""Poll a remote Week 9 7B release and pull new result/checkpoint JSON files.

The watcher is intentionally read-only on the server.  It downloads only
``result.json`` and ``metrics.json`` artifacts, then refreshes an
auto-generated section in the local Week 9 results document.  Keep this
process running in a PowerShell window while the remote tmux pipeline runs.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time
from typing import Any

from remote_week9_7b import connection, endpoint


AUTO_BEGIN = "<!-- WEEK9-7B-WATCHER:BEGIN -->"
AUTO_END = "<!-- WEEK9-7B-WATCHER:END -->"
DEFAULT_OUTPUT = Path("outputs/week9_7b_current_results/remote_snapshot")
DEFAULT_REPORT = Path("docs/week9/week9_7b_current_results_vi.md")
COHORTS = (
    "week9_7b_rift_diagnostics_v1",
    "week9_7b_seed9102_v1",
    "week9_7b_seed9101_missing_v1",
)


def load_release(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    release_id = data.get("release_id", "")
    if not release_id.startswith("rift-week9-7b-"):
        raise ValueError(f"invalid release id: {release_id}")
    return data


def ssh_command(args: argparse.Namespace, release_id: str) -> list[str]:
    return connection(args) + [endpoint(args.host, args.user)]


def remote_snapshot(args: argparse.Namespace, release_id: str) -> tuple[list[str], dict[str, str], str, str | None]:
    root = f"/workspace/{release_id}"
    cohort_args = " ".join(shlex.quote(f"outputs/{name}") for name in COHORTS)
    command = (
        "set +e; "
        "echo __WATCHER_LOG__; tail -n 12 outputs/remote_environment/completion.log 2>/dev/null || true; "
        "if [ -f outputs/remote_environment/seed9102.exit ]; then echo Seed9102_exit=$(cat outputs/remote_environment/seed9102.exit); "
        "elif tmux has-session -t rift-week9-7b-e152815eb13d-seed9102-job 2>/dev/null; then echo Seed9102_status=running; "
        "else echo Seed9102_status=not-running; fi; "
        "echo __WATCHER_PIPELINE_EXIT__; cat outputs/remote_environment/completion-pipeline.exit 2>/dev/null || true; "
        "echo __WATCHER_FILES__; "
        f"find {cohort_args} -type f \\( -name result.json -o -name metrics.json \\) -print 2>/dev/null; "
        "echo __WATCHER_HASHES__; "
        f"find {cohort_args} -type f \\( -name result.json -o -name metrics.json \\) -print0 2>/dev/null "
        "| xargs -0 -r sha256sum"
    )
    completed = subprocess.run(
        ssh_command(args, release_id) + [f"cd {shlex.quote(root)}; {command}"],
        text=True,
        capture_output=True,
        check=False,
        timeout=max(30, args.ssh_timeout),
    )
    output = completed.stdout or completed.stderr
    lines = output.splitlines()
    try:
        file_start = lines.index("__WATCHER_FILES__") + 1
        hash_start = lines.index("__WATCHER_HASHES__")
    except ValueError:
        raise RuntimeError(f"remote query failed (ssh exit {completed.returncode}): {output[-1000:]}")
    files = [line.strip() for line in lines[file_start:hash_start] if line.strip().startswith("outputs/")]
    hashes: dict[str, str] = {}
    for line in lines[hash_start + 1 :]:
        parts = line.split(maxsplit=1)
        if len(parts) == 2 and parts[1].startswith("outputs/"):
            hashes[parts[1]] = parts[0]
    log = ""
    if "__WATCHER_LOG__" in lines:
        log_start = lines.index("__WATCHER_LOG__") + 1
        log_end = lines.index("__WATCHER_PIPELINE_EXIT__") if "__WATCHER_PIPELINE_EXIT__" in lines else len(lines)
        log = "\n".join(lines[log_start:log_end]).strip()
    pipeline_exit: str | None = None
    if "__WATCHER_PIPELINE_EXIT__" in lines:
        exit_start = lines.index("__WATCHER_PIPELINE_EXIT__") + 1
        if exit_start < len(lines) and lines[exit_start].strip() in {"0", "1", "2"}:
            pipeline_exit = lines[exit_start].strip()
    return files, hashes, log, pipeline_exit


def local_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def pull_files(args: argparse.Namespace, release_id: str, files: list[str], hashes: dict[str, str]) -> list[Path]:
    target = endpoint(args.host, args.user)
    root = Path(args.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    pulled: list[Path] = []
    for relative in files:
        expected = hashes.get(relative)
        destination = root / Path(relative)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists() and expected and local_sha256(destination) == expected:
            continue
        command = connection(args, scp=True) + [
            f"{target}:/workspace/{release_id}/{relative}",
            str(destination),
        ]
        subprocess.run(command, check=True, timeout=max(30, args.ssh_timeout))
        if expected and local_sha256(destination) != expected:
            raise RuntimeError(f"SHA256 mismatch after download: {relative}")
        pulled.append(destination)
    return pulled


def number(value: Any, digits: int = 6) -> str:
    if value is None:
        return "—"
    return f"{float(value):.{digits}f}"


def percent(value: Any) -> str:
    if value is None:
        return "—"
    return f"{100.0 * float(value):.2f}%"


def collect_rows(output_dir: Path) -> list[dict[str, Any]]:
    candidates: dict[tuple[str, int], list[tuple[int, Path, dict[str, Any]]]] = {}
    for path in output_dir.rglob("*.json"):
        if path.name not in {"result.json", "metrics.json"}:
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        method = data.get("method") or data.get("variant")
        seed = data.get("seed")
        if not method or not isinstance(seed, int):
            continue
        is_final = path.name == "result.json"
        measured = int(data.get("measured_returns", data.get("metrics", {}).get("measured_event_count", -1)))
        candidates.setdefault((str(method), seed), []).append((2 if is_final else 1, path, data | {"_measured": measured}))

    rows: list[dict[str, Any]] = []
    for (method, seed), entries in sorted(candidates.items()):
        priority, path, data = max(entries, key=lambda item: (item[0], item[2].get("_measured", -1)))
        metrics = data.get("metrics", {})
        safety = data.get("safety", {})
        final = path.name == "result.json"
        measured = data.get("_measured")
        total = data.get("total_returns", metrics.get("total_returns"))
        rows.append({
            "method": method,
            "seed": seed,
            "status": "final" if final else f"checkpoint {measured}",
            "returns": f"{measured}" if final else f"{measured}/{data.get('config', {}).get('experiment', {}).get('collected_returns', 512)}",
            "nll": metrics.get("final_nll", metrics.get("nll")),
            "ppl": metrics.get("final_perplexity", metrics.get("perplexity")),
            "rouge": metrics.get("final_rouge_l", metrics.get("rouge_l")),
            "exact": metrics.get("final_exact_match", metrics.get("exact_match")),
            "harm": metrics.get("harmful_update_rate", safety.get("harmful_update_rate")),
            "accept": metrics.get("acceptance_rate", safety.get("acceptance_rate")),
            "path": str(path).replace("\\", "/"),
            "total": total,
        })
    return rows


def render_auto_section(rows: list[dict[str, Any]], log: str, pipeline_exit: str | None) -> str:
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    lines = [AUTO_BEGIN, f"## Watcher snapshot ({now})", "", "| Method | Seed | Status | Returns | NLL | PPL | ROUGE-L | Exact | Harmful | Acceptance |", "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    if rows:
        for row in rows:
            lines.append(
                f"| `{row['method']}` | {row['seed']} | {row['status']} | {row['returns']} | "
                f"{number(row['nll'])} | {number(row['ppl'])} | {number(row['rouge'])} | "
                f"{percent(row['exact'])} | {percent(row['harm'])} | {percent(row['accept'])} |"
            )
    else:
        lines.append("| *(chưa có result/checkpoint JSON)* | | | | | | | | | |")
    lines += ["", f"Pipeline exit: `{pipeline_exit or 'đang chạy/chưa có marker'}`", "", "```text", log[-2000:] if log else "(chưa đọc được completion.log)", "```", "", AUTO_END]
    return "\n".join(lines)


def update_report(path: Path, section: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        text = path.read_text(encoding="utf-8")
    else:
        text = "# Week 9 Qwen 7B: kết quả hiện tại\n\n"
    if AUTO_BEGIN in text and AUTO_END in text:
        before = text.split(AUTO_BEGIN, 1)[0].rstrip()
        after = text.split(AUTO_END, 1)[1].lstrip()
        text = before + "\n\n" + section + ("\n\n" + after if after else "\n")
    else:
        text = text.rstrip() + "\n\n" + section + "\n"
    path.write_text(text, encoding="utf-8")


def poll_once(args: argparse.Namespace, release_id: str) -> tuple[list[Path], str | None]:
    files, hashes, log, pipeline_exit = remote_snapshot(args, release_id)
    pulled = pull_files(args, release_id, files, hashes)
    rows = collect_rows(Path(args.output_dir))
    update_report(Path(args.report), render_auto_section(rows, log, pipeline_exit))
    return pulled, pipeline_exit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--user", default="root")
    parser.add_argument("--identity", type=Path)
    parser.add_argument("--release", type=Path, required=True, help="release.json used by the running completion pipeline")
    parser.add_argument("--interval", type=int, default=60)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--ssh-timeout", type=int, default=45)
    parser.add_argument("--once", action="store_true", help="poll once and exit")
    args = parser.parse_args()
    if args.interval < 5:
        parser.error("--interval must be at least 5 seconds")
    release = load_release(args.release)
    release_id = release["release_id"]
    while True:
        stamp = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")
        try:
            pulled, pipeline_exit = poll_once(args, release_id)
            print(f"[{stamp}] files={len(pulled)} pipeline_exit={pipeline_exit or 'running'}", flush=True)
            for path in pulled:
                print(f"  pulled {path}", flush=True)
        except (OSError, RuntimeError, subprocess.SubprocessError) as error:
            print(f"[{stamp}] watcher retry after error: {error}", file=sys.stderr, flush=True)
        if args.once:
            return
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
