from __future__ import annotations

from typing import Any, Literal, TypedDict


CoderName = Literal["deepseek-coder-v2", "claude-3-5-sonnet", "none"]
CoderStatus = Literal["idle", "success", "failed", "escalated"]
ValidatorStatus = Literal["idle", "passed", "failed", "skipped"]
SupremeCourtVerdict = Literal["not_required", "pending", "approved", "rejected"]


class CostEvent(TypedDict):
    provider: str
    model: str
    purpose: str
    amount_usd: float


class TestResult(TypedDict):
    command: str
    passed: bool
    exit_code: int
    stdout: str
    stderr: str


class AgentState(TypedDict):
    project_id: str
    project_namespace: str
    repo_path: str
    user_request: str
    iteration: int
    max_iterations: int
    api_cost_usd: float
    api_cost_limit_usd: float
    cost_events: list[CostEvent]
    consecutive_test_failures: int
    max_consecutive_test_failures: int
    bankruptcy_guard_triggered: bool
    stop_reason: str | None
    context_map: str
    impact_analysis: str
    historical_context: list[str]
    task_category: str | None
    impacted_files: list[str]
    step_by_step_plan: list[str]
    pending_human_approval: bool
    requires_migration_consensus: bool
    supreme_court_round: int
    supreme_court_verdict: SupremeCourtVerdict
    supreme_court_summary: str | None
    supreme_court_safeguards: list[str]
    active_coder: CoderName
    coder_status: CoderStatus
    coder_failure_reason: str | None
    coder_attempts: dict[str, int]
    current_code: dict[str, str]
    patch_summary: str
    planned_tests: list[str]
    validator_status: ValidatorStatus
    validation_summary: str | None
    test_results: list[TestResult]
    last_stack_trace: str | None
    final_response: str | None
    metadata: dict[str, Any]


def build_initial_state(
    *,
    project_id: str,
    user_request: str,
    repo_path: str,
    api_cost_limit_usd: float = 5.0,
    max_iterations: int = 12,
    max_consecutive_test_failures: int = 3,
) -> AgentState:
    return AgentState(
        project_id=project_id,
        project_namespace=project_id,
        repo_path=repo_path,
        user_request=user_request,
        iteration=0,
        max_iterations=max_iterations,
        api_cost_usd=0.0,
        api_cost_limit_usd=api_cost_limit_usd,
        cost_events=[],
        consecutive_test_failures=0,
        max_consecutive_test_failures=max_consecutive_test_failures,
        bankruptcy_guard_triggered=False,
        stop_reason=None,
        context_map="",
        impact_analysis="",
        historical_context=[],
        task_category=None,
        impacted_files=[],
        step_by_step_plan=[],
        pending_human_approval=True,
        requires_migration_consensus=False,
        supreme_court_round=0,
        supreme_court_verdict="not_required",
        supreme_court_summary=None,
        supreme_court_safeguards=[],
        active_coder="none",
        coder_status="idle",
        coder_failure_reason=None,
        coder_attempts={
            "deepseek-coder-v2": 0,
            "claude-3-5-sonnet": 0,
        },
        current_code={},
        patch_summary="",
        planned_tests=[],
        validator_status="idle",
        validation_summary=None,
        test_results=[],
        last_stack_trace=None,
        final_response=None,
        metadata={},
    )


def register_cost(
    state: AgentState,
    *,
    provider: str,
    model: str,
    purpose: str,
    amount_usd: float,
) -> AgentState:
    state["api_cost_usd"] += amount_usd
    state["cost_events"].append(
        CostEvent(
            provider=provider,
            model=model,
            purpose=purpose,
            amount_usd=amount_usd,
        )
    )

    if state["api_cost_usd"] > state["api_cost_limit_usd"]:
        state["bankruptcy_guard_triggered"] = True
        state["stop_reason"] = (
            f"API cost limit exceeded: {state['api_cost_usd']:.4f} > {state['api_cost_limit_usd']:.4f}"
        )

    return state


def register_test_result(state: AgentState, result: TestResult) -> AgentState:
    state["test_results"].append(result)

    if result["passed"]:
        state["consecutive_test_failures"] = 0
        state["last_stack_trace"] = None
        return state

    state["consecutive_test_failures"] += 1
    state["last_stack_trace"] = result["stderr"] or result["stdout"]

    if state["consecutive_test_failures"] > state["max_consecutive_test_failures"]:
        state["bankruptcy_guard_triggered"] = True
        state["stop_reason"] = (
            "Local validation failed too many times in a row: "
            f"{state['consecutive_test_failures']} attempts."
        )

    return state


def should_stop(state: AgentState) -> bool:
    if state["bankruptcy_guard_triggered"]:
        return True

    if state["iteration"] >= state["max_iterations"]:
        state["stop_reason"] = "Maximum LangGraph iteration limit reached."
        return True

    return False


def register_validation_status(
    state: AgentState,
    *,
    status: ValidatorStatus,
    summary: str,
) -> AgentState:
    state["validator_status"] = status
    state["validation_summary"] = summary
    return state


def register_supreme_court_status(
    state: AgentState,
    *,
    requires_consensus: bool,
    round_number: int,
    verdict: SupremeCourtVerdict,
    summary: str | None,
    safeguards: list[str] | None = None,
) -> AgentState:
    state["requires_migration_consensus"] = requires_consensus
    state["supreme_court_round"] = round_number
    state["supreme_court_verdict"] = verdict
    state["supreme_court_summary"] = summary
    state["supreme_court_safeguards"] = safeguards or []
    return state


def register_coder_success(
    state: AgentState,
    *,
    coder: CoderName,
    patch_summary: str,
    current_code: dict[str, str],
    planned_tests: list[str],
) -> AgentState:
    if coder != "none":
        state["coder_attempts"][coder] = state["coder_attempts"].get(coder, 0) + 1

    state["active_coder"] = coder
    state["coder_status"] = "success"
    state["coder_failure_reason"] = None
    state["patch_summary"] = patch_summary
    state["current_code"] = current_code
    state["planned_tests"] = planned_tests
    state["validator_status"] = "idle"
    state["validation_summary"] = None
    return state


def register_coder_failure(
    state: AgentState,
    *,
    coder: CoderName,
    reason: str,
    escalated: bool = False,
) -> AgentState:
    if coder != "none":
        state["coder_attempts"][coder] = state["coder_attempts"].get(coder, 0) + 1

    state["active_coder"] = coder
    state["coder_status"] = "escalated" if escalated else "failed"
    state["coder_failure_reason"] = reason
    state["patch_summary"] = ""
    state["current_code"] = {}
    state["planned_tests"] = []
    state["validator_status"] = "idle"
    state["validation_summary"] = None
    return state
