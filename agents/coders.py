from __future__ import annotations

import json
import os
from typing import Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

try:
    from litellm import completion
    from litellm import completion_cost
except ImportError:  # pragma: no cover - allows schema and routing imports without runtime deps
    completion = None
    completion_cost = None

from agents.state import (
    AgentState,
    CoderName,
    register_coder_failure,
    register_coder_success,
    register_cost,
    should_stop,
)


ROUTE_TO_DEEPSEEK: Final[str] = "deepseek_coder"
ROUTE_TO_CLAUDE: Final[str] = "claude_coder"
ROUTE_TO_VALIDATOR: Final[str] = "local_validator"
ROUTE_TO_STOP: Final[str] = "stop"

DEFAULT_DEEPSEEK_MODEL: Final[str] = os.getenv("DEEPSEEK_CODER_MODEL", "ollama_chat/deepseek-coder-v2")
DEFAULT_CLAUDE_MODEL: Final[str] = os.getenv(
    "LEAD_CODER_MODEL",
    "anthropic/claude-3-5-sonnet-20241022",
)
DEFAULT_OLLAMA_BASE_URL: Final[str] = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
DEFAULT_CODER_MAX_TOKENS: Final[int] = 3_500
DEFAULT_CODER_VALIDATION_RETRIES: Final[int] = 1

LOCAL_CODER_SYSTEM_PROMPT: Final[str] = """
You are the mid-tier local coder in a cost-sensitive AI engineering agency.
Your model is cheaper than the lead coder, so you should solve straightforward coding work efficiently.

Rules:
- Return JSON only.
- Prefer grounded, repository-aware edits.
- If the task is too risky, too broad, blocked by ambiguity, or likely to require significant architectural judgment,
  set Needs_Escalation to true and explain why.
- Only propose file changes you can justify from the provided context.
- Include full file contents for the files you propose changing.
""".strip()

LEAD_CODER_SYSTEM_PROMPT: Final[str] = """
You are the lead coder in a secure AI engineering agency.
You handle complex or escalated work after the local coder fails or requests help.

Rules:
- Return JSON only.
- Produce the most implementation-ready answer possible from the provided context.
- Use repository-aware file paths and full file contents for proposed changes.
- Keep tests practical and focused on proving the change.
""".strip()


class CodeFileDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = Field(description="Repository-relative path for a changed or new file.")
    change_type: Literal["create", "update"] = Field(description="Whether the file is new or existing.")
    rationale: str = Field(description="Why this file needs to change.")
    content: str = Field(description="Full proposed file content.")

    @field_validator("path", "rationale", "content")
    @classmethod
    def validate_non_empty_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("File draft fields cannot be empty.")
        return cleaned


class CoderResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    Summary: str = Field(description="High-level implementation summary.")
    Files: list[CodeFileDraft] = Field(description="Full file drafts for the proposed implementation.")
    Tests: list[str] = Field(description="Commands the local validator should run next.")
    Needs_Escalation: bool = Field(description="Whether the task should be escalated to the lead coder.")
    Failure_Reason: str | None = Field(default=None, description="Why escalation is needed, if applicable.")

    @field_validator("Summary")
    @classmethod
    def validate_summary(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Summary cannot be empty.")
        return cleaned

    @field_validator("Tests")
    @classmethod
    def validate_tests(cls, value: list[str]) -> list[str]:
        cleaned_tests: list[str] = []
        seen: set[str] = set()
        for item in value:
            cleaned = item.strip()
            if not cleaned or cleaned in seen:
                continue
            seen.add(cleaned)
            cleaned_tests.append(cleaned)
        return cleaned_tests

    @field_validator("Failure_Reason")
    @classmethod
    def validate_failure_reason(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    def model_post_init(self, __context: Any) -> None:
        if self.Needs_Escalation and not self.Failure_Reason:
            raise ValueError("Failure_Reason is required when Needs_Escalation is true.")
        if not self.Needs_Escalation and not self.Files:
            raise ValueError("Files must include at least one draft when escalation is not requested.")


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
        raise ValueError("Coder returned an empty response.")

    try:
        parsed = json.loads(cleaned_text)
    except json.JSONDecodeError:
        start = cleaned_text.find("{")
        end = cleaned_text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise ValueError("Coder response did not contain a valid JSON object.") from None
        parsed = json.loads(cleaned_text[start : end + 1])

    if not isinstance(parsed, dict):
        raise ValueError("Coder response JSON must be an object.")
    return parsed


def _validate_coder_response(raw_text: str) -> CoderResponse:
    parsed_json = _extract_json_object(raw_text)
    return CoderResponse.model_validate(parsed_json)


def _build_coder_prompt(state: AgentState, *, coder: CoderName) -> str:
    historical_context = "\n".join(f"- {item}" for item in state["historical_context"]) or "None"
    impacted_files = "\n".join(f"- {item}" for item in state["impacted_files"]) or "None"
    plan_steps = "\n".join(f"{index}. {step}" for index, step in enumerate(state["step_by_step_plan"], start=1)) or "None"
    previous_failure = state["coder_failure_reason"] or "None"
    stack_trace = state["last_stack_trace"] or "None"

    return "\n\n".join(
        [
            f"Coder tier: {coder}",
            f"User request:\n{state['user_request']}",
            "Task category:\n" + (state["task_category"] or "Unknown"),
            "Manager plan:\n" + plan_steps,
            "Manager impacted files:\n" + impacted_files,
            "Gemini impact analysis:\n" + (state["impact_analysis"] or "None"),
            "Historical memory:\n" + historical_context,
            "Previous coder failure reason:\n" + previous_failure,
            "Latest validator stack trace:\n" + stack_trace,
            "Repository context map:\n" + (state["context_map"] or "None"),
            (
                "Return JSON with exactly this shape:\n"
                "{\n"
                '  "Summary": "What you changed",\n'
                '  "Files": [\n'
                "    {\n"
                '      "path": "relative/path.py",\n'
                '      "change_type": "create",\n'
                '      "rationale": "Why this file changes",\n'
                '      "content": "full file content here"\n'
                "    }\n"
                "  ],\n"
                '  "Tests": ["pytest -q"],\n'
                '  "Needs_Escalation": false,\n'
                '  "Failure_Reason": null\n'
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


def _call_coder_model(
    *,
    state: AgentState,
    coder: CoderName,
    model: str,
    system_prompt: str,
    max_tokens: int,
    validation_retries: int,
    provider: str,
    api_base: str | None = None,
) -> tuple[CoderResponse | None, str | None]:
    if completion is None:
        return None, "LiteLLM is not installed in the active environment."

    messages: list[dict[str, str]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": _build_coder_prompt(state, coder=coder)},
    ]
    last_error: str | None = None

    for attempt in range(validation_retries + 1):
        completion_kwargs: dict[str, Any] = {
            "model": model,
            "temperature": 0.1,
            "max_tokens": max_tokens,
            "messages": messages,
        }
        if api_base:
            completion_kwargs["api_base"] = api_base

        try:
            response = completion(**completion_kwargs)
        except Exception as exc:
            return None, str(exc)

        raw_output = _extract_message_text(response)
        response_cost = _extract_completion_cost(response)
        if response_cost > 0:
            register_cost(
                state,
                provider=provider,
                model=model,
                purpose=f"{coder}_coding",
                amount_usd=response_cost,
            )

        try:
            validated = _validate_coder_response(raw_output)
        except (ValidationError, ValueError) as exc:
            last_error = str(exc)
            if attempt >= validation_retries:
                return None, last_error

            messages.extend(
                [
                    {"role": "assistant", "content": raw_output},
                    {"role": "user", "content": _build_validation_repair_prompt(raw_output, last_error)},
                ]
            )
            continue

        return validated, None

    return None, last_error or "Unknown coder validation failure."


def _store_coder_output(
    state: AgentState,
    *,
    coder: CoderName,
    output: CoderResponse,
    model: str,
) -> AgentState:
    drafted_files = {file.path: file.content for file in output.Files}
    register_coder_success(
        state,
        coder=coder,
        patch_summary=output.Summary,
        current_code=drafted_files,
        planned_tests=output.Tests,
    )
    state["metadata"]["last_coder_model"] = model
    state["metadata"]["last_coder_output"] = output.model_dump()
    state["metadata"]["current_code_actions"] = {
        file.path: file.change_type for file in output.Files
    }
    return state


def route_to_coder(state: AgentState) -> str:
    if should_stop(state):
        return ROUTE_TO_STOP

    if state["active_coder"] == "claude-3-5-sonnet":
        return ROUTE_TO_CLAUDE

    if state["coder_status"] == "escalated" or state["metadata"].get("deepseek_failed"):
        return ROUTE_TO_CLAUDE

    return ROUTE_TO_DEEPSEEK


def route_after_deepseek(state: AgentState) -> str:
    if should_stop(state):
        return ROUTE_TO_STOP

    if state["coder_status"] in {"failed", "escalated"} or state["metadata"].get("deepseek_failed"):
        return ROUTE_TO_CLAUDE

    return ROUTE_TO_VALIDATOR


def route_after_claude(state: AgentState) -> str:
    if should_stop(state):
        return ROUTE_TO_STOP

    if state["coder_status"] == "success":
        return ROUTE_TO_VALIDATOR

    return ROUTE_TO_STOP


def deepseek_coder_node(
    state: AgentState,
    *,
    model: str = DEFAULT_DEEPSEEK_MODEL,
    max_tokens: int = DEFAULT_CODER_MAX_TOKENS,
    validation_retries: int = DEFAULT_CODER_VALIDATION_RETRIES,
    ollama_base_url: str = DEFAULT_OLLAMA_BASE_URL,
) -> AgentState:
    """Local mid-tier coder. Escalates to Claude when the task is too risky or the call fails."""

    if should_stop(state):
        return state

    output, error_message = _call_coder_model(
        state=state,
        coder="deepseek-coder-v2",
        model=model,
        system_prompt=LOCAL_CODER_SYSTEM_PROMPT,
        max_tokens=max_tokens,
        validation_retries=validation_retries,
        provider="ollama",
        api_base=ollama_base_url,
    )

    if error_message:
        register_coder_failure(
            state,
            coder="deepseek-coder-v2",
            reason=error_message,
            escalated=True,
        )
        state["metadata"]["deepseek_failed"] = True
        state["metadata"]["deepseek_failure_type"] = "runtime_or_validation"
        return state

    assert output is not None
    if output.Needs_Escalation:
        register_coder_failure(
            state,
            coder="deepseek-coder-v2",
            reason=output.Failure_Reason or "DeepSeek requested escalation.",
            escalated=True,
        )
        state["metadata"]["deepseek_failed"] = True
        state["metadata"]["deepseek_failure_type"] = "model_requested_escalation"
        state["metadata"]["last_coder_output"] = output.model_dump()
        return state

    state["metadata"]["deepseek_failed"] = False
    return _store_coder_output(
        state,
        coder="deepseek-coder-v2",
        output=output,
        model=model,
    )


def claude_coder_node(
    state: AgentState,
    *,
    model: str = DEFAULT_CLAUDE_MODEL,
    max_tokens: int = DEFAULT_CODER_MAX_TOKENS,
    validation_retries: int = DEFAULT_CODER_VALIDATION_RETRIES,
) -> AgentState:
    """Lead coder for escalated or higher-complexity implementation work."""

    if should_stop(state):
        return state

    from tools.secrets_manager import load_provider_api_keys

    load_provider_api_keys()
    output, error_message = _call_coder_model(
        state=state,
        coder="claude-3-5-sonnet",
        model=model,
        system_prompt=LEAD_CODER_SYSTEM_PROMPT,
        max_tokens=max_tokens,
        validation_retries=validation_retries,
        provider="anthropic",
    )

    if error_message:
        register_coder_failure(
            state,
            coder="claude-3-5-sonnet",
            reason=error_message,
            escalated=False,
        )
        state["metadata"]["claude_failed"] = True
        return state

    assert output is not None
    state["metadata"]["claude_failed"] = False
    return _store_coder_output(
        state,
        coder="claude-3-5-sonnet",
        output=output,
        model=model,
    )
