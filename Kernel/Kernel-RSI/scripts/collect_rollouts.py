"""Collect one seed-task rollout using public Harbor and a scoped GPU session."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import tomllib

from mcp_stdio import IDENTIFIER, SessionClient, check_context


BRIDGE = Path(__file__).with_name("mcp_stdio.py")
SESSION_ENV = ("KGB_SESSION_URL", "KGB_SESSION_TOKEN", "KGB_SESSION_ID")


def stage_task(source, target):
    environment = source / "environment"
    if environment.is_symlink() or not environment.is_dir():
        raise ValueError("Expected a regular task environment directory")
    build_context = target / "environment"
    build_context.mkdir(parents=True)
    for path, destination in ((source / "instruction.md", target / "instruction.md"),
                              (source / "task.toml", target / "task.toml"),
                              (environment / "Dockerfile", build_context / "Dockerfile")):
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Expected a regular {path.name} in the task package")
        shutil.copyfile(path, destination)
    config = tomllib.loads((target / "task.toml").read_text(encoding="utf-8"))
    if (set(config) - {"schema_version", "metadata", "agent", "environment"}
            or set(config.get("environment", {})) - {"build_timeout_sec", "cpus", "memory_mb", "gpus"}
            or set(config.get("agent", {})) - {"timeout_sec"}):
        raise ValueError("Use a task from the public export with a buildable Dockerfile")
    assets = environment / "files"
    if assets.is_symlink() or (assets.exists() and not assets.is_dir()):
        raise ValueError("Expected regular public task assets")
    if assets.is_dir():
        for path in assets.rglob("*"):
            if path.is_symlink() or not (path.is_dir() or path.is_file()):
                raise ValueError("Unexpected public task asset type")
        shutil.copytree(assets, build_context / "files")
    shutil.copyfile(BRIDGE, build_context / "mcp_stdio.py")
    with (build_context / "Dockerfile").open("a", encoding="utf-8") as file:
        file.write("\nRUN python -m pip install --no-cache-dir mcp==1.26.0\n"
                   "COPY mcp_stdio.py /opt/kernel-rsi/mcp_stdio.py\n")


def session_env(path, instruction):
    try:
        session = json.loads(path.read_bytes())
        url, token, session_id, prompt_sha = (session[key] for key in ("url", "agent_token", "session_id", "prompt_sha"))
    except (TypeError, ValueError, KeyError):
        raise ValueError("Expected a provisioned GPU session record with url, agent_token, session_id and prompt_sha") from None
    if (not all(isinstance(value, str) for value in (url, token, session_id, prompt_sha))
            or not IDENTIFIER.fullmatch(session_id)
            or hashlib.sha256(instruction.read_bytes()).hexdigest() != prompt_sha):
        raise ValueError("GPU session record does not match the staged task instruction")
    check_context(SessionClient(url, token).call("context"), session_id, {"preparing"})
    return dict(zip(SESSION_ENV, (url, token, session_id)))


def collect(task, session, output, model, check):
    from harbor.models.job.config import JobConfig
    from harbor.models.task.task import Task

    if not task.is_dir() or task.is_symlink() or not IDENTIFIER.fullmatch(task.name):
        raise ValueError("Supply a published seed task directory")
    with tempfile.TemporaryDirectory(prefix="kernel-rsi-rollout-") as directory:
        root = Path(directory)
        staged = root / task.name
        stage_task(task, staged)
        credentials = session_env(session, staged / "instruction.md")
        config = {
            "schema_version": 2,
            "jobs_dir": str(output),
            "job_name": "harbor",
            "n_samples": 1,
            "n_concurrent_trials": 1,
            "retry": {"max_retries": 0},
            "verifier": {"disable": True},
            "environment": {"type": "docker", "delete": True},
            "tasks": [{"path": str(staged)}],
            "agents": [{
                "name": "claude-code", "model_name": model,
                "env": {name: "${" + name + "}" for name in SESSION_ENV},
                "mcp_servers": [{"name": "kernelgenbench", "transport": "stdio", "command": "python",
                                 "args": ["/opt/kernel-rsi/mcp_stdio.py"]}],
            }],
        }
        JobConfig.model_validate(config)
        Task(staged, disable_verification=True)
        if check:
            print(f"Verified Harbor task configuration and GPU session binding for {task.name}")
            return 0
        output.mkdir(mode=0o700, parents=True, exist_ok=False)
        config_path = root / "job.json"
        config_path.write_text(json.dumps(config), encoding="utf-8")
        env = {**os.environ, **credentials}
        return subprocess.run(["harbor", "run", "--config", str(config_path)], cwd=root,
                              env=env, stdin=subprocess.DEVNULL, check=False).returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--session-file", type=Path, required=True, help="Provisioned session record outside Git")
    parser.add_argument("--output", type=Path, required=True, help="New local directory for raw Harbor output")
    parser.add_argument("--model", required=True, help="Harbor model name for Claude Code")
    parser.add_argument("--check", action="store_true", help="Validate the staged task and session without running Harbor")
    args = parser.parse_args()
    os.umask(0o077)
    try:
        return collect(args.task.absolute(), args.session_file, args.output.absolute(), args.model, args.check)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
