from __future__ import annotations

import os
import resource
import shlex
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal, Sequence
from uuid import uuid4


SandboxMode = Literal["subprocess", "docker"]

DEFAULT_SANDBOX_MODE: Final[SandboxMode] = "subprocess"
DEFAULT_TIMEOUT_SECONDS: Final[int] = 120
DEFAULT_MEMORY_LIMIT_MB: Final[int] = 1024
DEFAULT_CPU_TIME_SECONDS: Final[int] = 60
DEFAULT_MAX_OUTPUT_CHARS: Final[int] = 20_000
DEFAULT_SANDBOX_CHECKPOINT_DIR: Final[Path] = Path("storage/checkpoints/sandbox_runs")
DEFAULT_IGNORED_NAMES: Final[tuple[str, ...]] = (
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    "node_modules",
    "dist",
    "build",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "coverage",
    "checkpoints",
    "chroma_db",
)
FORBIDDEN_COMMAND_CHARS: Final[tuple[str, ...]] = (";", "|", "&", ">", "<", "`", "$", "\n", "\r")
ALLOWED_EXECUTABLES: Final[frozenset[str]] = frozenset(
    {"python", "python3", "pytest", "node", "npm", "npx", "pnpm", "yarn"}
)
ALLOWED_PYTHON_MODULES: Final[frozenset[str]] = frozenset({"pytest", "unittest", "compileall"})
ALLOWED_NPX_TOOLS: Final[frozenset[str]] = frozenset({"jest", "vitest", "mocha", "playwright"})


class SandboxSecurityError(RuntimeError):
    """Raised when a command or file path violates sandbox safety rules."""


@dataclass(frozen=True)
class SandboxPolicy:
    mode: SandboxMode = DEFAULT_SANDBOX_MODE
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS
    memory_limit_mb: int = DEFAULT_MEMORY_LIMIT_MB
    cpu_time_seconds: int = DEFAULT_CPU_TIME_SECONDS
    max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS
    docker_image: str | None = None


@dataclass(frozen=True)
class SandboxCommandResult:
    command: str
    passed: bool
    exit_code: int
    stdout: str
    stderr: str
    duration_seconds: float


@dataclass(frozen=True)
class SandboxRun:
    run_id: str
    run_dir: Path
    workspace_dir: Path
    policy: SandboxPolicy
    results: list[SandboxCommandResult]


def _truncate_output(text: str, *, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "\n\n[... truncated ...]"


def _copy_repository(source_root: Path, destination_root: Path) -> None:
    shutil.copytree(
        source_root,
        destination_root,
        ignore=shutil.ignore_patterns(*DEFAULT_IGNORED_NAMES),
        dirs_exist_ok=True,
    )


def _resolve_safe_relative_path(relative_path: str) -> Path:
    candidate = Path(relative_path)
    if candidate.is_absolute():
        raise SandboxSecurityError(f"Absolute paths are not allowed in sandbox drafts: {relative_path}")
    if any(part == ".." for part in candidate.parts):
        raise SandboxSecurityError(f"Parent directory traversal is not allowed: {relative_path}")
    return candidate


def _overlay_code(workspace_dir: Path, current_code: dict[str, str]) -> None:
    for relative_path, content in current_code.items():
        safe_relative_path = _resolve_safe_relative_path(relative_path)
        target_path = workspace_dir / safe_relative_path
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_text(content, encoding="utf-8")


def _sanitize_command(command: str) -> list[str]:
    stripped = command.strip()
    if not stripped:
        raise SandboxSecurityError("Empty commands are not allowed.")
    if any(char in stripped for char in FORBIDDEN_COMMAND_CHARS):
        raise SandboxSecurityError(f"Command contains a forbidden shell character: {command}")

    tokens = shlex.split(stripped)
    if not tokens:
        raise SandboxSecurityError("Command produced no tokens after parsing.")

    executable = Path(tokens[0]).name
    if executable not in ALLOWED_EXECUTABLES:
        raise SandboxSecurityError(f"Executable is not allowed in sandbox mode: {executable}")

    _validate_command_tokens(executable, tokens)
    return tokens


def _validate_command_tokens(executable: str, tokens: Sequence[str]) -> None:
    if executable in {"python", "python3"}:
        _validate_python_tokens(tokens)
        return
    if executable == "pytest":
        return
    if executable == "node":
        _validate_node_tokens(tokens)
        return
    if executable in {"npm", "pnpm", "yarn"}:
        _validate_package_manager_tokens(tokens)
        return
    if executable == "npx":
        _validate_npx_tokens(tokens)
        return
    raise SandboxSecurityError(f"Unsupported executable: {executable}")


def _validate_python_tokens(tokens: Sequence[str]) -> None:
    if len(tokens) < 2:
        raise SandboxSecurityError("Python commands must specify a module or script.")

    if tokens[1] == "-m":
        if len(tokens) < 3 or tokens[2] not in ALLOWED_PYTHON_MODULES:
            raise SandboxSecurityError("Only pytest, unittest, or compileall modules are allowed.")
        return

    script_path = tokens[1]
    if not script_path.endswith(".py"):
        raise SandboxSecurityError("Python commands must target an approved module or a .py script.")
    _resolve_safe_relative_path(script_path)


def _validate_node_tokens(tokens: Sequence[str]) -> None:
    if len(tokens) < 2:
        raise SandboxSecurityError("Node commands must specify --test, --check, or a script path.")

    first_argument = tokens[1]
    if first_argument in {"--test", "--check"}:
        for token in tokens[2:]:
            if token.startswith("-"):
                continue
            if token.endswith((".js", ".cjs", ".mjs")):
                _resolve_safe_relative_path(token)
        return

    if first_argument.endswith((".js", ".cjs", ".mjs")):
        _resolve_safe_relative_path(first_argument)
        return

    raise SandboxSecurityError("Node commands must use --test, --check, or a direct script path.")


def _validate_package_manager_tokens(tokens: Sequence[str]) -> None:
    if len(tokens) < 2 or tokens[1] not in {"test", "run"}:
        raise SandboxSecurityError("Package manager commands must use `test` or `run`.")
    if tokens[1] == "run" and len(tokens) < 3:
        raise SandboxSecurityError("Package manager `run` commands must include a script name.")


def _validate_npx_tokens(tokens: Sequence[str]) -> None:
    if len(tokens) < 2:
        raise SandboxSecurityError("npx commands must include a tool name.")
    tool_name = Path(tokens[1]).name
    if tool_name not in ALLOWED_NPX_TOOLS:
        raise SandboxSecurityError(f"npx tool is not allowed in sandbox mode: {tool_name}")


def _build_environment(run_dir: Path) -> dict[str, str]:
    home_dir = run_dir / "home"
    tmp_dir = run_dir / "tmp"
    home_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(home_dir),
        "TMPDIR": str(tmp_dir),
        "TEMP": str(tmp_dir),
        "TMP": str(tmp_dir),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "npm_config_cache": str(run_dir / "npm-cache"),
        "YARN_CACHE_FOLDER": str(run_dir / "yarn-cache"),
        "NO_PROXY": "*",
        "no_proxy": "*",
    }
    if os.name == "nt":
        env["SYSTEMROOT"] = os.environ.get("SYSTEMROOT", "")
    return env


def _build_preexec_fn(policy: SandboxPolicy):
    def _apply_limits() -> None:
        os.setsid()

        limit_definitions = [
            (resource.RLIMIT_CPU, policy.cpu_time_seconds),
            (resource.RLIMIT_CORE, 0),
            (resource.RLIMIT_FSIZE, 10 * 1024 * 1024),
            (resource.RLIMIT_NOFILE, 128),
            (resource.RLIMIT_NPROC, 64),
        ]
        memory_limit_bytes = policy.memory_limit_mb * 1024 * 1024
        limit_definitions.append((resource.RLIMIT_AS, memory_limit_bytes))

        for limit_name, limit_value in limit_definitions:
            try:
                resource.setrlimit(limit_name, (limit_value, limit_value))
            except (OSError, ValueError):
                continue

    return _apply_limits


class LocalSandbox:
    """Isolated best-effort runner for validator commands over drafted code."""

    def __init__(
        self,
        *,
        repo_root: str | Path,
        checkpoint_root: str | Path = DEFAULT_SANDBOX_CHECKPOINT_DIR,
        policy: SandboxPolicy | None = None,
    ) -> None:
        self.repo_root = Path(repo_root).expanduser().resolve()
        self.checkpoint_root = Path(checkpoint_root).expanduser().resolve()
        self.policy = policy or SandboxPolicy()
        self.checkpoint_root.mkdir(parents=True, exist_ok=True)

    def run_validation(
        self,
        *,
        current_code: dict[str, str],
        commands: Sequence[str],
        stop_on_failure: bool = True,
    ) -> SandboxRun:
        run_id = f"sandbox_{uuid4().hex[:12]}"
        run_dir = Path(tempfile.mkdtemp(prefix=f"{run_id}_", dir=self.checkpoint_root))
        workspace_dir = run_dir / "workspace"
        _copy_repository(self.repo_root, workspace_dir)
        _overlay_code(workspace_dir, current_code)

        manifest_path = run_dir / "manifest.txt"
        manifest_path.write_text(
            "\n".join(
                [
                    f"repo_root={self.repo_root}",
                    f"mode={self.policy.mode}",
                    "commands=" + ", ".join(commands),
                    "files=" + ", ".join(sorted(current_code)),
                ]
            ),
            encoding="utf-8",
        )

        results: list[SandboxCommandResult] = []
        for command in commands:
            result = self._run_single_command(run_dir=run_dir, workspace_dir=workspace_dir, command=command)
            results.append(result)
            if stop_on_failure and not result.passed:
                break

        return SandboxRun(
            run_id=run_id,
            run_dir=run_dir,
            workspace_dir=workspace_dir,
            policy=self.policy,
            results=results,
        )

    def _run_single_command(
        self,
        *,
        run_dir: Path,
        workspace_dir: Path,
        command: str,
    ) -> SandboxCommandResult:
        validated_tokens = _sanitize_command(command)
        execution_tokens = self._build_execution_tokens(workspace_dir, validated_tokens)
        env = _build_environment(run_dir)
        started_at = time.monotonic()

        try:
            completed = subprocess.run(
                execution_tokens,
                cwd=workspace_dir,
                env=env,
                capture_output=True,
                text=True,
                timeout=self.policy.timeout_seconds,
                shell=False,
                preexec_fn=None if self.policy.mode == "docker" else _build_preexec_fn(self.policy),
            )
            duration_seconds = time.monotonic() - started_at
            stdout = _truncate_output(completed.stdout, max_chars=self.policy.max_output_chars)
            stderr = _truncate_output(completed.stderr, max_chars=self.policy.max_output_chars)
            return SandboxCommandResult(
                command=command,
                passed=completed.returncode == 0,
                exit_code=completed.returncode,
                stdout=stdout,
                stderr=stderr,
                duration_seconds=duration_seconds,
            )
        except subprocess.TimeoutExpired as exc:
            duration_seconds = time.monotonic() - started_at
            stdout = _truncate_output(exc.stdout or "", max_chars=self.policy.max_output_chars)
            stderr = _truncate_output(
                (exc.stderr or "") + f"\nSandbox timeout after {self.policy.timeout_seconds} seconds.",
                max_chars=self.policy.max_output_chars,
            )
            return SandboxCommandResult(
                command=command,
                passed=False,
                exit_code=-9,
                stdout=stdout,
                stderr=stderr,
                duration_seconds=duration_seconds,
            )
        except FileNotFoundError as exc:
            duration_seconds = time.monotonic() - started_at
            return SandboxCommandResult(
                command=command,
                passed=False,
                exit_code=-1,
                stdout="",
                stderr=f"Sandbox executable not found: {exc}",
                duration_seconds=duration_seconds,
            )

    def _build_execution_tokens(self, workspace_dir: Path, validated_tokens: list[str]) -> list[str]:
        if self.policy.mode == "subprocess":
            return validated_tokens

        if self.policy.mode == "docker":
            if not self.policy.docker_image:
                raise SandboxSecurityError("Docker mode requires a docker image.")
            return [
                "docker",
                "run",
                "--rm",
                "--network",
                "none",
                "-v",
                f"{workspace_dir}:/workspace",
                "-w",
                "/workspace",
                self.policy.docker_image,
                *validated_tokens,
            ]

        raise SandboxSecurityError(f"Unsupported sandbox mode: {self.policy.mode}")
