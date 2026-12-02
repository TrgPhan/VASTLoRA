"""Upload, start and retrieve a frozen Week9 7B pilot through system OpenSSH."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess


def endpoint(host, user):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]*", host):
        raise ValueError("Use an IPv4 address or DNS hostname, without a port")
    if not re.fullmatch(r"[a-z_][a-z0-9_-]*", user):
        raise ValueError("Invalid SSH user")
    return f"{user}@{host}"


def connection(args, scp=False):
    command = ["scp" if scp else "ssh"]
    # Vast templates do not all expose an SFTP subsystem. Force the legacy SCP
    # protocol, which still runs through the same authenticated SSH transport.
    if scp:
        command.append("-O")
    command += ["-P" if scp else "-p", str(args.port),
               "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=30",
               "-o", "ServerAliveCountMax=6", "-o", "StrictHostKeyChecking=accept-new"]
    identity = args.identity
    if identity is None:
        candidate = Path.home() / ".ssh" / "id_ed25519"
        if candidate.exists():
            identity = candidate
    if identity:
        command += ["-i", str(identity.resolve()), "-o", "IdentitiesOnly=yes"]
    return command


def run(args, command):
    print(shlex.join(command), flush=True)
    if not args.dry_run:
        subprocess.run(command, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=[
        "check", "upload", "bootstrap", "preflight", "smoke", "pilot", "retry",
        "preflight-convergence", "smoke-convergence", "convergence", "retry-convergence",
        "preflight-post", "post-convergence", "report-post", "preflight-followup", "followup", "report-followup",
        "preflight-completion", "completion", "report-completion",
        "deploy-completion", "resume-completion",
        "status", "report", "report-convergence", "download",
    ])
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--user", default="root")
    parser.add_argument("--identity", type=Path)
    parser.add_argument("--release", type=Path, help="release.json from build_week9_remote_release.py")
    parser.add_argument("--destination", type=Path, default=Path("outputs/remote_week9_downloads"))
    parser.add_argument("--dry-run", action="store_true", help="print commands; never connect or train")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("invalid port")
    target = endpoint(args.host, args.user)
    ssh = connection(args) + [target]
    if args.action == "check":
        run(args, ssh + ["nvidia-smi; python3 --version; df -h /workspace; command -v tmux; command -v flock"])
        return
    if args.release is None:
        parser.error("--release is required for this action")
    metadata = json.loads(args.release.read_text(encoding="utf-8"))
    release_id = metadata["release_id"]
    if not re.fullmatch(r"rift-week9-7b-[0-9a-f]{12}", release_id):
        raise ValueError("Invalid release ID")
    directory = "/workspace/" + release_id
    convergence_action = args.action in {
        "preflight-convergence", "smoke-convergence", "convergence", "retry-convergence",
        "report-convergence",
    }
    post_action = args.action in {"preflight-post", "post-convergence", "report-post"}
    followup_action = args.action in {"preflight-followup", "followup", "report-followup"}
    completion_action = args.action in {
        "preflight-completion", "completion", "report-completion",
        "deploy-completion", "resume-completion",
    }
    session = release_id + (
        "-convergence-job" if convergence_action else
        "-post-job" if post_action else
        "-followup-job" if followup_action else
        "-completion-job" if completion_action else "-job"
    )
    if args.action in {"upload", "deploy-completion"}:
        archive = args.release.resolve().parent / "source.tar.gz"
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        if digest != metadata["archive_sha256"]:
            raise ValueError("Archive SHA256 mismatch; rebuild release")
        remote_archive = directory + ".tar.gz"
        run(args, ssh + [f"test ! -e {directory} && mkdir -p /workspace"])
        run(args, connection(args, scp=True) + [str(archive), f"{target}:{remote_archive}"])
        command = (f"set -e; test ! -e {directory}; "
                   f"echo '{digest}  {remote_archive}' | sha256sum -c -; "
                   f"tar -xzf {remote_archive} -C /workspace; "
                   f"git -C {directory} rev-parse HEAD")
        run(args, ssh + [command])
        if args.action == "deploy-completion":
            body = (
                f"cd {directory} && mkdir -p outputs/remote_environment && "
                "( bash scripts/run_week9_7b_completion.sh ) "
                "> outputs/remote_environment/completion-pipeline.log 2>&1; "
                f"code=$?; echo $code > {directory}/outputs/remote_environment/completion-pipeline.exit; "
                "exit $code"
            )
            command = (
                f"set -e; cd {directory}; "
                f"if tmux has-session -t {session} 2>/dev/null; then echo 'Completion pipeline already running'; exit 1; fi; "
                f"tmux new-session -d -s {session} {shlex.quote(body)}"
            )
            run(args, ssh + [command])
            print(f"Started {session}: bootstrap -> preflight -> 2 seed9101 jobs -> 6 seed9102 jobs", flush=True)
    elif args.action == "resume-completion":
        body = (
            f"cd {directory} && mkdir -p outputs/remote_environment && "
            "( bash scripts/run_week9_7b_completion.sh ) "
            "> outputs/remote_environment/completion-pipeline.log 2>&1; "
            f"code=$?; echo $code > {directory}/outputs/remote_environment/completion-pipeline.exit; "
            "exit $code"
        )
        command = (
            f"set -e; cd {directory}; "
            f"if test \"$(cat outputs/remote_environment/completion-pipeline.exit 2>/dev/null)\" = 0; "
            "then echo 'Completion pipeline already finished'; exit 0; fi; "
            f"if tmux has-session -t {session} 2>/dev/null; then echo 'Completion pipeline already running'; exit 1; fi; "
            f"tmux new-session -d -s {session} {shlex.quote(body)}"
        )
        run(args, ssh + [command])
    elif args.action in {
        "bootstrap", "preflight", "smoke", "pilot", "retry", "preflight-convergence",
        "smoke-convergence", "convergence", "retry-convergence", "preflight-post", "post-convergence",
        "preflight-followup", "followup", "preflight-completion", "completion",
    }:
        job = "bash scripts/bootstrap_week9_remote.sh" if args.action == "bootstrap" else f"bash scripts/run_week9_7b_remote.sh {args.action}"
        body = (f"cd {directory} && mkdir -p outputs/remote_environment && "
                f"( {job} ) > outputs/remote_environment/{args.action}.log 2>&1; "
                f"code=$?; echo $code > {directory}/outputs/remote_environment/{args.action}.exit; exit $code")
        command = (f"set -e; cd {directory}; "
                   f"if tmux has-session -t {session} 2>/dev/null; then echo 'Job already running'; exit 1; fi; "
                   f"tmux new-session -d -s {session} {shlex.quote(body)}")
        run(args, ssh + [command])
    elif args.action == "status":
        run(args, ssh + [f"cd {directory} && "
                        "(tmux list-sessions || true); nvidia-smi; "
                        f"tail -n 15 {directory}/outputs/remote_environment/*.log; "
                        f"grep -H . {directory}/outputs/remote_environment/*.exit || true"])
    elif args.action in {"report", "report-convergence", "report-post", "report-followup", "report-completion"}:
        run(args, ssh + [f"cd {directory} && bash scripts/run_week9_7b_remote.sh {args.action}"])
    else:
        remote_archive = directory + "-outputs.tar.gz"
        command = (f"set -e; if tmux list-sessions -F '#{{session_name}}' 2>/dev/null | "
                   f"grep -Eq '^{release_id}(-convergence|-post|-followup|-completion)?-job$'; then "
                   "echo 'Wait for all release jobs to finish before taking a result snapshot'; exit 1; fi; "
                   f"cd {directory}; tar -czf {remote_archive} outputs release_source_manifest.json; "
                   f"sha256sum {remote_archive} > {remote_archive}.sha256")
        run(args, ssh + [command])
        if not args.dry_run:
            args.destination.mkdir(parents=True, exist_ok=True)
        local_archive = args.destination / (release_id + "-outputs.tar.gz")
        local_digest = args.destination / (release_id + "-outputs.tar.gz.sha256")
        run(args, connection(args, scp=True) + [f"{target}:{remote_archive}", str(local_archive)])
        run(args, connection(args, scp=True) + [f"{target}:{remote_archive}.sha256", str(local_digest)])
        if not args.dry_run:
            expected = local_digest.read_text(encoding="utf-8").split()[0]
            actual = hashlib.sha256(local_archive.read_bytes()).hexdigest()
            if actual != expected:
                raise RuntimeError(f"Downloaded archive SHA256 mismatch: expected {expected}, got {actual}")
            print(f"Verified download SHA256 {actual}", flush=True)


if __name__ == "__main__":
    main()
