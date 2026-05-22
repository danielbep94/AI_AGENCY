from __future__ import annotations

import json
import os
from typing import Any, Final

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

try:
    from litellm import completion
    from litellm import completion_cost
except ImportError:  # pragma: no cover - falls back to heuristic reviews
    completion = None
    completion_cost = None

from agents.state import AgentState, register_cost, register_supreme_court_status, should_stop


DEFAULT_SUPREME_COURT_MAX_ROUNDS: Final[int] = 2
DEFAULT_SUPREME_COURT_MAX_TOKENS: Final[int] = 1_200
DEFAULT_GEMINI_JUDGE_MODEL: Final[str] = os.getenv("SUPREME_COURT_GEMINI_MODEL", "gemini/gemini-1.5-pro")
DEFAULT_MANAGER_JUDGE_MODEL: Final[str] = os.getenv("SUPREME_COURT_MANAGER_MODEL", "openai/gpt-4o")
DEFAULT_CLAUDE_JUDGE_MODEL: Final[str] = os.getenv(
    "SUPREME_COURT_CLAUDE_MODEL",
    "anthropic/claude-3-5-sonnet-20241022",
)
MIGRATION_KEYWORDS: Final[tuple[str, ...]] = (
    "#database",
    "migration",
    ".sql",
    "schema",
    "alembic",
    "flyway",
    "liquibase",
    "snowflake",
    "bigquery",
    "warehouse",
    "dbt",
    "ddl",
)

JUDGE_DEFINITIONS: Final[tuple[dict[str, str], ...]] = (
    {
        "name": "SchemaJudge",
        "role": "Repository librarian focused on schema impact, dependency blast radius, and downstream consumers.",
        "model": DEFAULT_GEMINI_JUDGE_MODEL,
        "provider": "google",
    },
    {
        "name": "ExecutionJudge",
        "role": "Delivery manager focused on rollout safety, rollback planning, and release sequencing.",
        "model": DEFAULT_MANAGER_JUDGE_MODEL,
        "provider": "openai",
    },
    {
        "name": "ImplementationJudge",
        "role": "Lead engineer focused on migration correctness, testability, and operational edge cases.",
        "model": DEFAULT_CLAUDE_JUDGE_MODEL,
        "provider": "anthropic",
    },
)

SUPREME_COURT_SYSTEM_PROMPT: Final[str] = """
You are a Supreme Court judge reviewing a proposed database migration or schema-affecting change.

Return JSON only.
Decide whether the current plan is safe enough to proceed.
Reject plans that do not clearly address rollback, pre-deploy safety checks, and post-deploy validation.
Be concise, concrete, and grounded in the provided repository context and plan.
""".strip()


class SupremeCourtJudgeReview(BaseModel):
    model_config = ConfigDict(extra="forbid")

    Judge: str = Field(description="Name of the judge.")
    Approve: bool = Field(description="Whether the judge approves the plan.")
    Concerns: list[str] = Field(description="Concrete risks or objections.")
    Required_Safeguards: list[str] = Field(description="Plan safeguards that must be added.")
    Recommended_Checks: list[str] = Field(description="Validation or rollout checks to run.")

    @field_validator("Judge")
    @classmethod
    def validate_judge_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Judge name cannot be empty.")
        return cleaned

    @field_validator("Concerns", "Required_Safeguards", "Recommended_Checks")
    @classmethod
    def normalize_string_lists(cls, value: list[str]) -> list[str]:
        cleaned_items: list[str] = []
        seen: set[str] = set()
        for item in value:
            cleaned = item.strip()
            if not cleaned or cleaned in seen:
                continue
            seen.add(cleaned)
            cleaned_items.append(cleaned)
        return cleaned_items


def requires_migration_consensus(state: AgentState) -> bool:
    searchable_parts = [
        (state["task_category"] or "").lower(),
        state["impact_analysis"].lower(),
        state["user_request"].lower(),
        " ".join(path.lower() for path in state["impacted_files"]),
        " ".join(step.lower() for step in state["step_by_step_plan"]),
    ]
    searchable_text = "\n".join(part for part in searchable_parts if part)
    return any(keyword in searchable_text for keyword in MIGRATION_KEYWORDS)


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
        raise ValueError("Supreme Court judge returned an empty response.")

    try:
        parsed = json.loads(cleaned_text)
    except json.JSONDecodeError:
        start = cleaned_text.find("{")
        end = cleaned_text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise ValueError("Supreme Court judge response did not contain a valid JSON object.") from None
        parsed = json.loads(cleaned_text[start : end + 1])

    if not isinstance(parsed, dict):
        raise ValueError("Supreme Court judge JSON must be an object.")
    return parsed


def _validate_review(raw_text: str) -> SupremeCourtJudgeReview:
    parsed_json = _extract_json_object(raw_text)
    return SupremeCourtJudgeReview.model_validate(parsed_json)


def _plan_text(state: AgentState) -> str:
    impacted_files = "\n".join(f"- {item}" for item in state["impacted_files"]) or "None"
    plan_steps = "\n".join(f"{index}. {step}" for index, step in enumerate(state["step_by_step_plan"], start=1)) or "None"
    return "\n\n".join(
        [
            f"Task category: {state['task_category'] or 'Unknown'}",
            "User request:\n" + state["user_request"],
            "Impacted files:\n" + impacted_files,
            "Step-by-step plan:\n" + plan_steps,
            "Impact analysis:\n" + (state["impact_analysis"] or "None"),
        ]
    )


def _build_judge_prompt(state: AgentState, *, judge_name: str, judge_role: str) -> str:
    return "\n\n".join(
        [
            f"Judge name: {judge_name}",
            f"Judge role: {judge_role}",
            _plan_text(state),
            (
                "Return JSON with exactly this shape:\n"
                "{\n"
                '  "Judge": "SchemaJudge",\n'
                '  "Approve": false,\n'
                '  "Concerns": ["Concrete concern"],\n'
                '  "Required_Safeguards": ["Required safeguard"],\n'
                '  "Recommended_Checks": ["Recommended check"]\n'
                "}"
            ),
        ]
    )


def _has_any_keywords(text: str, keywords: tuple[str, ...]) -> bool:
    return any(keyword in text for keyword in keywords)


def _heuristic_review(state: AgentState, *, judge_name: str, judge_role: str) -> SupremeCourtJudgeReview:
    plan_text = _plan_text(state).lower()
    concerns: list[str] = []
    safeguards: list[str] = []
    checks: list[str] = []

    has_rollback = _has_any_keywords(plan_text, ("rollback", "roll back", "revert", "backout"))
    has_backup = _has_any_keywords(plan_text, ("backup", "snapshot", "restore point"))
    has_precheck = _has_any_keywords(plan_text, ("pre-deploy", "predeploy", "dry run", "staging", "shadow", "canary"))
    has_post_validation = _has_any_keywords(plan_text, ("validate", "verification", "reconcile", "row count", "smoke test"))
    has_idempotency = _has_any_keywords(plan_text, ("idempotent", "repeatable", "rerun"))

    if not has_rollback:
        concerns.append(f"{judge_name}: the plan does not include an explicit rollback/backout step.")
        safeguards.append("Add an explicit rollback or backout step for the migration.")
    if not has_backup:
        concerns.append(f"{judge_name}: the plan does not mention a backup, snapshot, or restore point.")
        safeguards.append("Add a backup or restore-point step before any destructive schema change.")
    if not has_precheck:
        concerns.append(f"{judge_name}: the plan does not include a safe pre-deploy check or dry run.")
        safeguards.append("Add a pre-deploy dry run or staging validation step.")
    if not has_post_validation:
        concerns.append(f"{judge_name}: the plan does not include a post-deploy validation checkpoint.")
        safeguards.append("Add a post-deploy validation step with concrete checks.")
    if not has_idempotency:
        checks.append("Confirm the migration is idempotent or explicitly single-run safe.")

    if "schema" in judge_role.lower():
        checks.append("Verify downstream models, dashboards, and warehouse consumers for schema compatibility.")
    if "delivery" in judge_role.lower():
        checks.append("Confirm the rollout sequence, deployment window, and operator approval path.")
    if "lead engineer" in judge_role.lower():
        checks.append("Run targeted migration tests and validate generated SQL against representative data.")

    approve = len(safeguards) == 0
    return SupremeCourtJudgeReview(
        Judge=judge_name,
        Approve=approve,
        Concerns=concerns,
        Required_Safeguards=safeguards,
        Recommended_Checks=checks,
    )


def _call_live_judge(
    state: AgentState,
    *,
    judge_name: str,
    judge_role: str,
    model: str,
    provider: str,
    max_tokens: int,
) -> SupremeCourtJudgeReview | None:
    if completion is None:
        return None

    try:
        response = completion(
            model=model,
            temperature=0.1,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": SUPREME_COURT_SYSTEM_PROMPT},
                {"role": "user", "content": _build_judge_prompt(state, judge_name=judge_name, judge_role=judge_role)},
            ],
        )
    except Exception:
        return None

    response_cost = _extract_completion_cost(response)
    if response_cost > 0:
        register_cost(
            state,
            provider=provider,
            model=model,
            purpose=f"supreme_court_{judge_name.lower()}",
            amount_usd=response_cost,
        )

    try:
        return _validate_review(_extract_message_text(response))
    except (ValidationError, ValueError):
        return None


def _dedupe_strings(items: list[str]) -> list[str]:
    deduped: list[str] = []
    seen: set[str] = set()
    for item in items:
        cleaned = item.strip()
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        deduped.append(cleaned)
    return deduped


def _inject_safeguards_into_plan(state: AgentState, safeguards: list[str]) -> None:
    if not safeguards:
        return

    existing_steps = set(state["step_by_step_plan"])
    for safeguard in safeguards:
        plan_step = safeguard if safeguard in existing_steps else f"Supreme Court safeguard: {safeguard}"
        if plan_step not in existing_steps:
            state["step_by_step_plan"].append(plan_step)
            existing_steps.add(plan_step)


def supreme_court_consensus_node(
    state: AgentState,
    *,
    max_rounds: int = DEFAULT_SUPREME_COURT_MAX_ROUNDS,
    max_tokens: int = DEFAULT_SUPREME_COURT_MAX_TOKENS,
) -> AgentState:
    """Review database/schema changes with a multi-judge consensus loop before coding begins."""

    if should_stop(state):
        return state

    requires_consensus = requires_migration_consensus(state)
    if not requires_consensus:
        register_supreme_court_status(
            state,
            requires_consensus=False,
            round_number=0,
            verdict="not_required",
            summary="Migration consensus was not required for this plan.",
            safeguards=[],
        )
        return state

    can_use_live_judges = False
    if completion is not None:
        try:
            from tools.secrets_manager import load_provider_api_keys

            load_provider_api_keys()
            can_use_live_judges = True
        except Exception:
            can_use_live_judges = False

    all_round_reviews: list[dict[str, Any]] = []

    for round_number in range(1, max_rounds + 1):
        if should_stop(state):
            return state

        register_supreme_court_status(
            state,
            requires_consensus=True,
            round_number=round_number,
            verdict="pending",
            summary=f"Supreme Court review round {round_number} in progress.",
            safeguards=state["supreme_court_safeguards"],
        )

        round_reviews: list[SupremeCourtJudgeReview] = []
        for judge in JUDGE_DEFINITIONS:
            review = None
            if can_use_live_judges:
                review = _call_live_judge(
                    state,
                    judge_name=judge["name"],
                    judge_role=judge["role"],
                    model=judge["model"],
                    provider=judge["provider"],
                    max_tokens=max_tokens,
                )
            if review is None:
                review = _heuristic_review(
                    state,
                    judge_name=judge["name"],
                    judge_role=judge["role"],
                )
            round_reviews.append(review)

        all_round_reviews.append(
            {
                "round": round_number,
                "reviews": [review.model_dump() for review in round_reviews],
            }
        )

        approvals = sum(1 for review in round_reviews if review.Approve)
        safeguards = _dedupe_strings(
            [
                *state["supreme_court_safeguards"],
                *[item for review in round_reviews for item in review.Required_Safeguards],
                *[item for review in round_reviews for item in review.Recommended_Checks],
            ]
        )
        _inject_safeguards_into_plan(state, safeguards)
        state["supreme_court_safeguards"] = safeguards

        if approvals >= 2:
            summary = f"Supreme Court approved the migration plan in round {round_number} with {approvals}/3 approvals."
            register_supreme_court_status(
                state,
                requires_consensus=True,
                round_number=round_number,
                verdict="approved",
                summary=summary,
                safeguards=safeguards,
            )
            state["metadata"]["supreme_court_reviews"] = all_round_reviews
            state["metadata"]["supreme_court_live_models_used"] = can_use_live_judges
            return state

    rejection_concerns = _dedupe_strings(
        [item for round_entry in all_round_reviews for review in round_entry["reviews"] for item in review["Concerns"]]
    )
    rejection_summary = "Supreme Court rejected the migration plan after exhausting the consensus loop."
    if rejection_concerns:
        rejection_summary += " Primary concerns: " + "; ".join(rejection_concerns[:3])

    register_supreme_court_status(
        state,
        requires_consensus=True,
        round_number=max_rounds,
        verdict="rejected",
        summary=rejection_summary,
        safeguards=state["supreme_court_safeguards"],
    )
    state["final_response"] = rejection_summary
    state["stop_reason"] = "Supreme Court rejected the proposed migration plan."
    state["metadata"]["supreme_court_reviews"] = all_round_reviews
    state["metadata"]["supreme_court_live_models_used"] = can_use_live_judges
    return state
