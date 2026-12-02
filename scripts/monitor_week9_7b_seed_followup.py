"""Wait for the current Week 9 cohorts, then start the six-method seed follow-up."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import time

from remote_week9_7b import connection, endpoint


def load_release(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    release_id = data.get("release_id", "")
    if not release_id.startswith("rift-week9-7b-"):
        raise ValueError(f"invalid release id: {release_id}")
    return data


def snapshot(args, release: dict, phase: str) -> tuple[int | None, str]:
    release_id = release["release_id"]
    directory = f"/workspace/{release_id}"
    if phase == "post":
        log_name, exit_name = "post-convergence", "post-convergence.exit"
        session_pattern = f"^{release_id}-post-job$"
    elif phase == "followup":
        log_name, exit_name = "followup", "followup.exit"
        session_pattern = f"^{release_id}-followup-job$"
    else:
        log_name, exit_name = "convergence", "convergence.exit"
        session_pattern = f"^{release_id}-convergence-job$"
    command = (
        "set +e; "
        f"echo '[progress]'; tail -n 10 {directory}/outputs/remote_environment/{log_name}.log 2>/dev/null; "
        f"echo '[phase-exit]'; test -f {directory}/outputs/remote_environment/{exit_name} && cat {directory}/outputs/remote_environment/{exit_name} || true; "
        f"echo '[sessions]'; tmux list-sessions -F '#{{session_name}}' 2>/dev/null | grep -E '{session_pattern}' || true; "
        "echo '[gpu]'; nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,power.draw --format=csv,noheader"
    )
    result = subprocess.run(connection(args) + [endpoint(args.host, args.user), command],
                            text=True, capture_output=True, check=False)
    output = result.stdout if result.stdout else result.stderr
    code = None
    lines = output.splitlines()
    try:
        index = lines.index("[phase-exit]")
        if index + 1 < len(lines) and lines[index + 1].strip() in {"0", "1", "2"}:
            code = int(lines[index + 1].strip())
    except ValueError:
        pass
    return code, output.strip()


def run_remote(args, action: str, release_path: Path) -> None:
    command = [sys.executable, "scripts/remote_week9_7b.py", action,
               "--host", args.host, "--port", str(args.port), "--user", args.user,
               "--release", str(release_path)]
    if args.identity:
        command += ["--identity", str(args.identity)]
    print("$ " + " ".join(command), flush=True)
    subprocess.run(command, check=True)


def has_active_session(output: str) -> bool:
    try:
        start = output.splitlines().index("[sessions]") + 1
        end = output.splitlines().index("[gpu]")
    except ValueError:
        return False
    return any(line.strip() for line in output.splitlines()[start:end])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--user", default="root")
    parser.add_argument("--identity", type=Path)
    parser.add_argument("--gate-release", type=Path, required=True,
                        help="post-convergence release that must finish successfully")
    parser.add_argument("--followup-release", type=Path, required=True,
                        help="release with the six-method seed 9102 profile")
    parser.add_argument("--interval", type=int, default=60)
    args = parser.parse_args()
    if args.interval < 5:
        parser.error("--interval must be at least 5 seconds")
    gate = load_release(args.gate_release)
    followup = load_release(args.followup_release)
    if gate["release_id"] == followup["release_id"]:
        raise ValueError("gate and follow-up releases must be different")

    while True:
        now = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")
        gate_code, gate_output = snapshot(args, gate, "post")
        print(f"\n[{now}] gate_release={gate['release_id']} exit={gate_code}", flush=True)
        print(gate_output, flush=True)
        if gate_code is not None:
            if gate_code != 0:
                raise SystemExit(f"Gate post-cohort failed with exit code {gate_code}")
            if has_active_session(gate_output):
                print("Gate exit marker is present but its tmux session is still closing; waiting.", flush=True)
                time.sleep(args.interval)
                continue
            followup_code, followup_output = snapshot(args, followup, "followup")
            print(f"[{now}] followup_release={followup['release_id']} exit={followup_code}", flush=True)
            print(followup_output, flush=True)
            if followup_code is None:
                # Upload only after the gate completed. This avoids using disk and
                # a second release while the current six-job sequence is active.
                run_remote(args, "upload", args.followup_release)
                run_remote(args, "bootstrap", args.followup_release)
                run_remote(args, "preflight-followup", args.followup_release)
                run_remote(args, "followup", args.followup_release)
                print("Started six-method seed 9102 follow-up cohort.", flush=True)
            elif followup_code != 0:
                raise SystemExit(f"Seed 9102 follow-up failed with exit code {followup_code}")
            else:
                print("Seed 9102 follow-up cohort finished.", flush=True)
                return
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
