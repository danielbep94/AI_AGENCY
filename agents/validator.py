from __future__ import annotations

import json
import os
from typing import Any, Final

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

try:
    from litellm import completion
    from litellm import completion_cost
except ImportError:  # pragma: no cover - validator can still produce deterministic feedback
    completion = None
    completion_cost = None

from agents.state import (
    AgentState,
    TestResult,
    register_cost,
    register_test_result,
    register_validation_status,
    should_stop,
)
from tools.sandbox import LocalSandbox, SandboxCommandResult, SandboxPolicy, SandboxSecurityError


DEFAULT_VALIDATOR_MODEL: Final[str] = os.getenv("VALIDATOR_MODEL", "ollama_chat/llama3.1")
DEFAULT_VALIDATOR_MAX_TOKENS: Final[int] = 1_500
DEFAULT_VALIDATOR_VALIDATION_RETRIES: Final[int] = 1
DEFAULT_VALIDATOR_OLLAMA_BASE_URL: Final[str] = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
DEFAULT_VALIDATOR_TIMEOUT_SECONDS: Final[int] = 120
DEFAULT_VALIDATOR_DOCKER_IMAGE: Final[str | None] = os.getenv("VALIDATOR_DOCKER_IMAGE")

VALIDATOR_SYSTEM_PROMPT: Final[str] = """
You are the Local Validator for a secure AI engineering agency.
Your job is to review coder output and sandbox test results, then decide whether the proposed change passed validation.

Rules:
- Return JSON only.
- Be concise and concrete.
- If validation failed, include the most important stack trace or error excerpt.
- Recommend the next action the coder should take.
- Do not claim that tests passed if any command failed.
""".strip()


class ValidatorReview(BaseModel):
    model_config = ConfigDict(extra="forbid")

    Validation_Passed: bool = Field(description="Whether the sandbox validation passed.")
    Summary: str = Field(description="Concise validation summary.")
    Stack_Trace: str | None = Field(default=None, description="Primary stack trace or error excerpt if validation failed.")
    Recommended_Action: str = Field(description="Suggested next action for the graph.")

    @field_validator("Summary", "Recommended_Action")
    @classmethod
    def validate_non_empty_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Validator review text fields cannot be empty.")
        return cleaned

    @field_validator("Stack_Trace")
    @classmethod
    def validate_stack_trace(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    def model_post_init(self, __context: Any) -> None:
        if not self.Validation_Passed and not self.Stack_Trace:
            raise ValueError("Stack_Trace is required when validation fails.")


def _extract_message_text(response: Any) -> str:
    choices = getattr(response, "choices", None) or response["choices"]
    if not choices:
        return ""

    message = choices[0].message if hasattr(choices[0], "message") else choices[0]["message"]
    content = getattr(message, "content", None) if not isinstance(message, dict) else message.get("content")

    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "\n".join(part.strip() for part in parts if part.strip())

    return ""


def _extract_completion_cost(response: Any) -> float:
    if completion_cost is not None:
        try:
            return float(completion_cost(completion_response=response))
        except Exception:
            pass

    hidden_params = getattr(response, "_hidden_params", None)
    if isinstance(hidden_params, dict):
        raw_cost = hidden_params.get("response_cost")
        if raw_cost is not None:
            try:
                return float(raw_cost)
            except (TypeError, ValueError):
                return 0.0

    return 0.0


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    cleaned_text = raw_text.strip()
    if not cleaned_text:
        raise ValueError("Validator returned an empty response.")

    try:
        parsed = json.loads(cleaned_text)
    except json.JSONDecodeError:
        start = cleaned_text.find("{")
        end = cleaned_text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise ValueError("Validator response did not contain a valid JSON object.") from None
        parsed = json.loads(cleaned_text[start : end + 1])

    if not isinstance(parsed, dict):
        raise ValueError("Validator response JSON must be an object.")
    return parsed


def _validate_review(raw_text: str) -> ValidatorReview:
    parsed_json = _extract_json_object(raw_text)
    return ValidatorReview.model_validate(parsed_json)


def _truncate_text(text: str, *, max_chars: int = 2_500) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "\n\n[... truncated ...]"


def _resolve_validation_commands(state: AgentState) -> list[str]:
    planned = [command.strip() for command in state["planned_tests"] if command.strip()]
    if planned:
        return planned

    inferred_commands: list[str] = []
    changed_files = sorted(state["current_code"])
    python_files = [path for path in changed_files if path.endswith(".py")]
    node_files = [path for path in changed_files if path.endswith((".js", ".mjs", ".cjs"))]

    if python_files:
        inferred_commands.append("python3 -m compileall .")
    for file_path in node_files[:5]:
        inferred_commands.append(f"node --check {file_path}")

    return inferred_commands


def _make_test_result(command_result: SandboxCommandResult) -> TestResult:
    return TestResult(
        command=command_result.command,
        passed=command_result.passed,
        exit_code=command_result.exit_code,
        stdout=command_result.stdout,
        stderr=command_result.stderr,
    )


def _make_synthetic_failure_result(command: str, message: str) -> TestResult:
    return TestResult(
        command=command,
        passed=False,
        exit_code=1,
        stdout="",
        stderr=message,
    )


def _build_validator_prompt(
    state: AgentState,
    *,
    new_results: list[TestResult],
) -> str:
    changed_files = "\n".join(
        f"- {path}\n{_truncate_text(content, max_chars=1_000)}"
        for path, content in sorted(state["current_code"].items())
    ) or "None"
    test_sections = []
    for result in new_results:
        test_sections.append(
            "\n".join(
                [
                    f"Command: {result['command']}",
                    f"Passed: {result['passed']}",
                    f"Exit Code: {result['exit_code']}",
                    "STDOUT:",
                    _truncate_text(result["stdout"]),
                    "STDERR:",
                    _truncate_text(result["stderr"]),
                ]
            )
        )
    test_output = "\n\n".join(test_sections) or "No test output."

    return "\n\n".join(
        [
            f"User request:\n{state['user_request']}",
            "Coder summary:\n" + (state["patch_summary"] or "None"),
            "Changed files and excerpts:\n" + changed_files,
            "Sandbox test results:\n" + test_output,
            (
                "Return JSON with exactly this shape:\n"
                "{\n"
                '  "Validation_Passed": true,\n'
                '  "Summary": "Validation summary",\n'
                '  "Stack_Trace": null,\n'
                '  "Recommended_Action": "Next action"\n'
                "}"
            ),
        ]
    )


def _build_validation_repair_prompt(raw_output: str, validation_error: str) -> str:
    return "\n\n".join(
        [
            "Your previous output failed validation.",
            "Validation error:\n" + validation_error,
            "Previous output:\n" + raw_output,
            "Return a corrected JSON object only.",
        ]
    )


def _fallback_review(new_results: list[TestResult]) -> ValidatorReview:
    failed_results = [result for result in new_results if not result["passed"]]
    if not new_results:
        return ValidatorReview(
            Validation_Passed=False,
            Summary="Validation did not run because no test commands were available.",
            Stack_Trace="No validation command was available for the proposed changes.",
            Recommended_Action="Provide at least one safe test command or add a compilable validation target.",
        )

    if failed_results:
        primary_failure = failed_results[0]
        stack_trace = primary_failure["stderr"] or primary_failure["stdout"] or "Validation failed without output."
        return ValidatorReview(
            Validation_Passed=False,
            Summary=f"Validation failed on `{primary_failure['command']}`.",
            Stack_Trace=_truncate_text(stack_trace, max_chars=4_000),
            Recommended_Action="Fix the reported failure and rerun the validator.",
        )

    return ValidatorReview(
        Validation_Passed=True,
        Summary="All sandbox validation commands completed successfully.",
        Stack_Trace=None,
        Recommended_Action="Proceed with the validated change set.",
    )


def _review_with_llama(
    state: AgentState,
    *,
    new_results: list[TestResult],
    model: str,
    max_tokens: int,
    validation_retries: int,
    ollama_base_url: str,
) -> ValidatorReview:
    fallback = _fallback_review(new_results)
    if completion is None:
        return fallback

    messages: list[dict[str, str]] = [
        {"role": "system", "content": VALIDATOR_SYSTEM_PROMPT},
        {"role": "user", "content": _build_validator_prompt(state, new_results=new_results)},
    ]
    last_error: str | None = None

    for _attempt in range(validation_retries + 1):
        try:
            response = completion(
                model=model,
                temperature=0.1,
                max_tokens=max_tokens,
                api_base=ollama_base_url,
                response_format={"type": "json_object"},
                messages=messages,
            )
        except Exception:
            return fallback

        raw_output = _extract_message_text(response)
        response_cost = _extract_completion_cost(response)
        if response_cost > 0:
            register_cost(
                state,
                provider="ollama",
                model=model,
                purpose="validator_review",
                amount_usd=response_cost,
            )

        try:
            return _validate_review(raw_output)
        except (ValidationError, ValueError) as exc:
            last_error = str(exc)
            messages.extend(
                [
                    {"role": "assistant", "content": raw_output},
                    {"role": "user", "content": _build_validation_repair_prompt(raw_output, last_error)},
                ]
            )

    return fallback


def local_validator_node(
    state: AgentState,
    *,
    model: str = DEFAULT_VALIDATOR_MODEL,
    max_tokens: int = DEFAULT_VALIDATOR_MAX_TOKENS,
    validation_retries: int = DEFAULT_VALIDATOR_VALIDATION_RETRIES,
    ollama_base_url: str = DEFAULT_VALIDATOR_OLLAMA_BASE_URL,
    timeout_seconds: int = DEFAULT_VALIDATOR_TIMEOUT_SECONDS,
    sandbox_mode: str = "subprocess",
    docker_image: str | None = DEFAULT_VALIDATOR_DOCKER_IMAGE,
) -> AgentState:
    """LangGraph node: run sandboxed validation commands, then summarize with local Llama."""

    if should_stop(state):
        return state

    state["metadata"]["validator_model"] = model
    if not state["current_code"]:
        synthetic_result = _make_synthetic_failure_result(
            "validator:missing_code",
            "No drafted code was available for validation.",
        )
        register_test_result(state, synthetic_result)
        review = _fallback_review([synthetic_result])
        register_validation_status(state, status="failed", summary=review.Summary)
        state["last_stack_trace"] = review.Stack_Trace
        state["metadata"]["validator_review"] = review.model_dump()
        return state

    commands = _resolve_validation_commands(state)
    state["metadata"]["resolved_validation_commands"] = commands
    previous_result_count = len(state["test_results"])

    if not commands:
        synthetic_result = _make_synthetic_failure_result(
            "validator:no_safe_command",
            "No planned or inferred safe validation commands were available.",
        )
        register_test_result(state, synthetic_result)
        new_results = [synthetic_result]
        review = _fallback_review(new_results)
        register_validation_status(state, status="failed", summary=review.Summary)
        state["last_stack_trace"] = review.Stack_Trace
        state["metadata"]["validator_review"] = review.model_dump()
        return state

    sandbox = LocalSandbox(
        repo_root=state["repo_path"],
        policy=SandboxPolicy(
            mode="docker" if sandbox_mode == "docker" else "subprocess",
            timeout_seconds=timeout_seconds,
            docker_image=docker_image,
        ),
    )

    try:
        sandbox_run = sandbox.run_validation(current_code=state["current_code"], commands=commands)
        state["metadata"]["sandbox_run_id"] = sandbox_run.run_id
        state["metadata"]["sandbox_run_dir"] = str(sandbox_run.run_dir)
        state["metadata"]["sandbox_workspace_dir"] = str(sandbox_run.workspace_dir)
        state["metadata"]["sandbox_mode"] = sandbox_run.policy.mode

        for command_result in sandbox_run.results:
            register_test_result(state, _make_test_result(command_result))
    except SandboxSecurityError as exc:
        synthetic_result = _make_synthetic_failure_result("validator:sandbox_security", str(exc))
        register_test_result(state, synthetic_result)
    except Exception as exc:
        synthetic_result = _make_synthetic_failure_result("validator:sandbox_runtime", str(exc))
        register_test_result(state, synthetic_result)

    new_results = state["test_results"][previous_result_count:]
    review = _review_with_llama(
        state,
        new_results=new_results,
        model=model,
        max_tokens=max_tokens,
        validation_retries=validation_retries,
        ollama_base_url=ollama_base_url,
    )
    actual_passed = bool(new_results) and all(result["passed"] for result in new_results)
    if review.Validation_Passed != actual_passed:
        review = _fallback_review(new_results)

    if review.Validation_Passed:
        register_validation_status(state, status="passed", summary=review.Summary)
        state["last_stack_trace"] = None
    else:
        register_validation_status(state, status="failed", summary=review.Summary)
        state["last_stack_trace"] = review.Stack_Trace

    state["metadata"]["validator_review"] = review.model_dump()
    state["metadata"]["validator_test_count"] = len(new_results)
    return state
