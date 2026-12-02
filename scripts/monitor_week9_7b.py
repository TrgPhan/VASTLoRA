"""Continuously monitor a remote Week 9 run and optionally queue RIFT diagnostics."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import time

from remote_week9_7b import connection, endpoint


def metadata(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    release_id = data["release_id"]
    if not release_id.startswith("rift-week9-7b-"):
        raise ValueError(f"unexpected release id: {release_id}")
    return data


def remote_snapshot(args, release: dict, *, phase: str = "convergence") -> tuple[int | None, str]:
    release_id = release["release_id"]
    directory = f"/workspace/{release_id}"
    log_name = "convergence" if phase == "convergence" else "post-convergence"
    exit_name = "convergence.exit" if phase == "convergence" else "post-convergence.exit"
    session_suffix = "convergence" if phase == "convergence" else "post"
    command = (
        f"set +e; "
        f"echo '[progress]'; tail -n 8 {directory}/outputs/remote_environment/{log_name}.log 2>/dev/null; "
        f"echo '[exit]'; test -f {directory}/outputs/remote_environment/convergence.exit && cat {directory}/outputs/remote_environment/convergence.exit || true; "
        f"echo '[phase-exit]'; test -f {directory}/outputs/remote_environment/{exit_name} && cat {directory}/outputs/remote_environment/{exit_name} || true; "
        f"echo '[sessions]'; tmux list-sessions -F '#{{session_name}}' 2>/dev/null | grep -E '^{release_id}(-convergence|-post)?-job$' || true; "
        "echo '[gpu]'; nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,power.draw --format=csv,noheader"
    )
    result = subprocess.run(
        connection(args) + [endpoint(args.host, args.user), command],
        text=True, capture_output=True, check=False,
    )
    output = result.stdout if result.stdout else result.stderr
    code = None
    lines = output.splitlines()
    try:
        exit_index = lines.index("[phase-exit]")
        if exit_index + 1 < len(lines) and lines[exit_index + 1].strip() in {"0", "1", "2"}:
            code = int(lines[exit_index + 1].strip())
    except ValueError:
        pass
    return code, output.strip()


def run_local(args: list[str]) -> None:
    print("$ " + " ".join(args), flush=True)
    subprocess.run(args, check=True)


def session_exists(args, release: dict, suffix: str) -> bool:
    release_id = release["release_id"]
    session = f"{release_id}-{suffix}-job"
    command = f"tmux has-session -t {session} 2>/dev/null"
    result = subprocess.run(connection(args) + [endpoint(args.host, args.user), command], check=False)
    return result.returncode == 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--user", default="root")
    parser.add_argument("--identity", type=Path)
    parser.add_argument("--release", type=Path, required=True,
                        help="currently running convergence release.json")
    parser.add_argument("--post-release", type=Path,
                        help="release.json containing the post-convergence RIFT profile")
    parser.add_argument("--interval", type=int, default=60)
    parser.add_argument("--auto-start-post", action="store_true",
                        help="upload/bootstrap/preflight/start RIFT and RIFT-diag after convergence")
    args = parser.parse_args()
    if args.interval < 5:
        parser.error("--interval must be at least 5 seconds")
    current = metadata(args.release)
    post = metadata(args.post_release) if args.post_release else None
    if args.auto_start_post and post is None:
        parser.error("--post-release is required with --auto-start-post")
    if post and post["release_id"] == current["release_id"]:
        raise ValueError("post release must be distinct from convergence release")

    convergence_done = False
    post_started = False
    while True:
        now = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")
        code, snapshot = remote_snapshot(args, current, phase="convergence")
        print(f"\n[{now}] convergence_exit={code}", flush=True)
        print(snapshot, flush=True)
        if code is not None:
            convergence_done = True
            if code != 0:
                raise SystemExit(f"Convergence failed with exit code {code}")
            if args.auto_start_post and not post_started:
                if session_exists(args, current, "convergence"):
                    print("Convergence marker is present but tmux is still closing; waiting.", flush=True)
                else:
                    post_args = [sys.executable, "scripts/remote_week9_7b.py"]
                    common = ["--host", args.host, "--port", str(args.port), "--user", args.user,
                              "--release", str(args.post_release)]
                    if args.identity:
                        common += ["--identity", str(args.identity)]
                    run_local(post_args + ["upload"] + common)
                    run_local(post_args + ["bootstrap"] + common)
                    run_local(post_args + ["preflight-post"] + common)
                    run_local(post_args + ["post-convergence"] + common)
                    post_started = True
                    print("Started post-convergence RIFT/RIFT-diag cohort.", flush=True)
            if post_started and post:
                post_code, post_snapshot = remote_snapshot(args, post, phase="post")
                print(f"[{now}] post-release={post['release_id']} post_exit={post_code}", flush=True)
                print(post_snapshot, flush=True)
                if post_code is not None:
                    print("Post-convergence cohort finished.", flush=True)
                    return
            elif convergence_done and not args.auto_start_post:
                return
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
