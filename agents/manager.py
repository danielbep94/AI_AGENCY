from __future__ import annotations

import json
import os
from typing import Any, Final

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

try:
    from litellm import completion
    from litellm import completion_cost
except ImportError:  # pragma: no cover - allows schema imports even if runtime deps are not installed
    completion = None
    completion_cost = None

from agents.state import AgentState, register_cost, should_stop


DEFAULT_MANAGER_MODEL: Final[str] = os.getenv("MANAGER_MODEL", "openai/gpt-4o")
DEFAULT_MANAGER_MAX_TOKENS: Final[int] = 1_500
DEFAULT_MANAGER_VALIDATION_RETRIES: Final[int] = 1

MANAGER_SYSTEM_PROMPT: Final[str] = """
You are the Manager node for a secure AI engineering agency.
Your job is to translate a feature request, repository impact analysis, and retrieved memory into a concrete execution plan.

Output rules:
- Return JSON only. No markdown, no prose outside the JSON object.
- The JSON object must contain exactly these keys:
  Category
  Impacted_Files
  Step_By_Step_Plan
- Category must be a single hashtag-style label such as #PBIP, #Database, #Backend, #Frontend, #DataEngineering, or #Security.
- Impacted_Files must list the files most likely to change first. Include proposed new files if needed.
- Step_By_Step_Plan must be an ordered implementation plan with concise, actionable steps.
- Do not invent files, services, or integrations that are not supported by the repository context unless you clearly need a new file.
- If the repository is sparse, still provide the best grounded plan based on the current structure.
""".strip()


class ManagerPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    Category: str = Field(description="Single primary work category in hashtag form.")
    Impacted_Files: list[str] = Field(description="Ordered list of files likely to be touched.")
    Step_By_Step_Plan: list[str] = Field(description="Ordered implementation steps.")

    @field_validator("Category")
    @classmethod
    def validate_category(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("Category cannot be empty.")
        normalized = "#" + normalized.lstrip("#").replace(" ", "_")
        return normalized

    @field_validator("Impacted_Files")
    @classmethod
    def validate_impacted_files(cls, value: list[str]) -> list[str]:
        cleaned_files: list[str] = []
        seen: set[str] = set()
        for item in value:
            cleaned = item.strip()
            if not cleaned or cleaned in seen:
                continue
            seen.add(cleaned)
            cleaned_files.append(cleaned)

        if not cleaned_files:
            raise ValueError("Impacted_Files must include at least one file path.")
        return cleaned_files

    @field_validator("Step_By_Step_Plan")
    @classmethod
    def validate_step_by_step_plan(cls, value: list[str]) -> list[str]:
        cleaned_steps = [step.strip() for step in value if step.strip()]
        if not cleaned_steps:
            raise ValueError("Step_By_Step_Plan must include at least one actionable step.")
        return cleaned_steps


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
        raise ValueError("Manager returned an empty response.")

    try:
        parsed = json.loads(cleaned_text)
    except json.JSONDecodeError:
        start = cleaned_text.find("{")
        end = cleaned_text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise ValueError("Manager response did not contain a valid JSON object.") from None
        parsed = json.loads(cleaned_text[start : end + 1])

    if not isinstance(parsed, dict):
        raise ValueError("Manager response JSON must be an object.")
    return parsed


def _build_user_prompt(state: AgentState) -> str:
    historical_context = "\n".join(f"- {item}" for item in state["historical_context"]) or "None"

    return "\n\n".join(
        [
            f"User idea:\n{state['user_request']}",
            "Gemini impact analysis:\n" + (state["impact_analysis"] or "None"),
            "Retrieved project memory:\n" + historical_context,
            (
                "Return a JSON object with exactly these keys:\n"
                '{\n'
                '  "Category": "#Backend",\n'
                '  "Impacted_Files": ["path/to/file.py"],\n'
                '  "Step_By_Step_Plan": ["First step", "Second step"]\n'
                '}'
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


def _validate_manager_plan(raw_text: str) -> ManagerPlan:
    parsed_json = _extract_json_object(raw_text)
    return ManagerPlan.model_validate(parsed_json)


def manager_planning_node(
    state: AgentState,
    *,
    model: str = DEFAULT_MANAGER_MODEL,
    max_tokens: int = DEFAULT_MANAGER_MAX_TOKENS,
    validation_retries: int = DEFAULT_MANAGER_VALIDATION_RETRIES,
) -> AgentState:
    """LangGraph node: create a validated execution plan from request, impact analysis, and memory."""

    if should_stop(state):
        return state

    if completion is None:
        raise RuntimeError("LiteLLM is not installed in the active environment.")

    from tools.secrets_manager import load_provider_api_keys

    load_provider_api_keys()
    messages: list[dict[str, str]] = [
        {"role": "system", "content": MANAGER_SYSTEM_PROMPT},
        {"role": "user", "content": _build_user_prompt(state)},
    ]
    last_error: str | None = None

    for attempt in range(validation_retries + 1):
        response = completion(
            model=model,
            temperature=0.1,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
            messages=messages,
        )
        raw_output = _extract_message_text(response)

        response_cost = _extract_completion_cost(response)
        if response_cost > 0:
            register_cost(
                state,
                provider="openai",
                model=model,
                purpose="manager_planning",
                amount_usd=response_cost,
            )

        try:
            validated_plan = _validate_manager_plan(raw_output)
        except (ValidationError, ValueError) as exc:
            last_error = str(exc)
            if attempt >= validation_retries:
                raise ValueError(f"Manager planning output could not be validated: {last_error}") from exc

            messages.extend(
                [
                    {"role": "assistant", "content": raw_output},
                    {"role": "user", "content": _build_validation_repair_prompt(raw_output, last_error)},
                ]
            )
            continue

        state["task_category"] = validated_plan.Category
        state["impacted_files"] = validated_plan.Impacted_Files
        state["step_by_step_plan"] = validated_plan.Step_By_Step_Plan
        state["pending_human_approval"] = True
        state["metadata"]["manager_model"] = model
        state["metadata"]["manager_plan"] = validated_plan.model_dump()
        state["metadata"]["manager_validation_retries"] = attempt
        return state

    raise ValueError(f"Manager planning output could not be validated: {last_error or 'Unknown error'}")
