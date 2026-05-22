from __future__ import annotations

import argparse
import json
import os
import sqlite3
import uuid
from pathlib import Path
from typing import Any, Callable, Final, Literal

from agents.state import AgentState, build_initial_state, should_stop


DEFAULT_CHECKPOINT_PATH: Final[Path] = Path("storage/checkpoints/agency_graph.sqlite")
APPROVAL_NODE_NAME: Final[str] = "approval_checkpoint"


def _counted_node(node_fn: Callable[[AgentState], AgentState]) -> Callable[[AgentState], AgentState]:
    def _wrapped(state: AgentState) -> AgentState:
        state["iteration"] += 1
        return node_fn(state)

    return _wrapped


def memory_recall_node(state: AgentState) -> AgentState:
    try:
        from tools.memory_rag import recall_into_state

        return recall_into_state(state)
    except Exception as exc:
        state["historical_context"] = []
        state["metadata"]["memory_recall_error"] = str(exc)
        return state


def approval_checkpoint_node(state: AgentState) -> AgentState:
    state["pending_human_approval"] = False
    state["metadata"]["plan_approved"] = True
    return state


def prepare_retry_after_validation_node(state: AgentState) -> AgentState:
    if state["validator_status"] != "failed":
        return state

    state["pending_human_approval"] = False
    state["coder_failure_reason"] = state["validation_summary"] or "Local validation failed."

    if state["active_coder"] == "deepseek-coder-v2":
        state["coder_status"] = "escalated"
        state["metadata"]["deepseek_failed"] = True
        state["metadata"]["deepseek_failure_type"] = "validator_failure"
    elif state["active_coder"] == "claude-3-5-sonnet":
        state["coder_status"] = "failed"
        state["metadata"]["claude_failed"] = True

    return state


def route_after_manager(state: AgentState) -> Literal["supreme_court", "approval_checkpoint"]:
    from agents.supreme_court import requires_migration_consensus

    return "supreme_court" if requires_migration_consensus(state) else APPROVAL_NODE_NAME


def route_after_supreme_court(state: AgentState) -> Literal["approval_checkpoint", "end"]:
    if should_stop(state) or state["supreme_court_verdict"] == "rejected":
        return "end"
    return APPROVAL_NODE_NAME


def route_after_validation(state: AgentState) -> Literal["end", "prepare_retry_after_validation"]:
    if should_stop(state) or state["validator_status"] == "passed":
        return "end"
    return "prepare_retry_after_validation"


def build_checkpointer(checkpoint_path: str | Path = DEFAULT_CHECKPOINT_PATH) -> Any:
    os.environ.setdefault("LANGGRAPH_STRICT_MSGPACK", "true")

    try:
        from langgraph.checkpoint.sqlite import SqliteSaver
    except ImportError:
        from langgraph.checkpoint.memory import InMemorySaver

        return InMemorySaver()

    resolved_path = Path(checkpoint_path).expanduser().resolve()
    resolved_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(resolved_path), check_same_thread=False)
    return SqliteSaver(connection)


def build_run_config(thread_id: str | None = None) -> dict[str, dict[str, str]]:
    resolved_thread_id = thread_id or str(uuid.uuid4())
    return {"configurable": {"thread_id": resolved_thread_id, "checkpoint_ns": ""}}


def build_agency_graph(
    *,
    checkpointer: Any | None = None,
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT_PATH,
    interrupt_before: list[str] | None = None,
    debug: bool = False,
) -> Any:
    from agents.coders import (
        ROUTE_TO_CLAUDE,
        ROUTE_TO_DEEPSEEK,
        ROUTE_TO_STOP,
        ROUTE_TO_VALIDATOR,
        claude_coder_node,
        deepseek_coder_node,
        route_after_claude,
        route_after_deepseek,
        route_to_coder,
    )
    from agents.librarian import librarian_impact_analysis_node
    from agents.manager import manager_planning_node
    from agents.supreme_court import supreme_court_consensus_node
    from agents.validator import local_validator_node
    from langgraph.graph import END, START, StateGraph

    builder = StateGraph(AgentState)

    builder.add_node("memory_recall", _counted_node(memory_recall_node))
    builder.add_node("librarian", _counted_node(librarian_impact_analysis_node))
    builder.add_node("manager", _counted_node(manager_planning_node))
    builder.add_node("supreme_court", _counted_node(supreme_court_consensus_node))
    builder.add_node(APPROVAL_NODE_NAME, _counted_node(approval_checkpoint_node))
    builder.add_node("deepseek_coder", _counted_node(deepseek_coder_node))
    builder.add_node("claude_coder", _counted_node(claude_coder_node))
    builder.add_node("local_validator", _counted_node(local_validator_node))
    builder.add_node("prepare_retry_after_validation", _counted_node(prepare_retry_after_validation_node))

    builder.add_edge(START, "memory_recall")
    builder.add_edge("memory_recall", "librarian")
    builder.add_edge("librarian", "manager")

    builder.add_conditional_edges(
        "manager",
        route_after_manager,
        {
            "supreme_court": "supreme_court",
            APPROVAL_NODE_NAME: APPROVAL_NODE_NAME,
        },
    )
    builder.add_conditional_edges(
        "supreme_court",
        route_after_supreme_court,
        {
            APPROVAL_NODE_NAME: APPROVAL_NODE_NAME,
            "end": END,
        },
    )
    builder.add_conditional_edges(
        APPROVAL_NODE_NAME,
        route_to_coder,
        {
            ROUTE_TO_DEEPSEEK: "deepseek_coder",
            ROUTE_TO_CLAUDE: "claude_coder",
            ROUTE_TO_STOP: END,
        },
    )
    builder.add_conditional_edges(
        "deepseek_coder",
        route_after_deepseek,
        {
            ROUTE_TO_CLAUDE: "claude_coder",
            ROUTE_TO_VALIDATOR: "local_validator",
            ROUTE_TO_STOP: END,
        },
    )
    builder.add_conditional_edges(
        "claude_coder",
        route_after_claude,
        {
            ROUTE_TO_VALIDATOR: "local_validator",
            ROUTE_TO_STOP: END,
        },
    )
    builder.add_conditional_edges(
        "local_validator",
        route_after_validation,
        {
            "end": END,
            "prepare_retry_after_validation": "prepare_retry_after_validation",
        },
    )
    builder.add_conditional_edges(
        "prepare_retry_after_validation",
        route_to_coder,
        {
            ROUTE_TO_DEEPSEEK: "deepseek_coder",
            ROUTE_TO_CLAUDE: "claude_coder",
            ROUTE_TO_STOP: END,
        },
    )

    resolved_checkpointer = checkpointer or build_checkpointer(checkpoint_path)
    resolved_interrupt_before = interrupt_before or [APPROVAL_NODE_NAME]

    return builder.compile(
        checkpointer=resolved_checkpointer,
        interrupt_before=resolved_interrupt_before,
        debug=debug,
        name="ai_engineering_agency",
    )


def create_initial_state(
    *,
    project_id: str,
    user_request: str,
    repo_path: str | Path,
    api_cost_limit_usd: float = 5.0,
    max_iterations: int = 12,
    max_consecutive_test_failures: int = 3,
) -> AgentState:
    return build_initial_state(
        project_id=project_id,
        user_request=user_request,
        repo_path=str(Path(repo_path).expanduser().resolve()),
        api_cost_limit_usd=api_cost_limit_usd,
        max_iterations=max_iterations,
        max_consecutive_test_failures=max_consecutive_test_failures,
    )


def run_until_human_approval(
    *,
    project_id: str,
    user_request: str,
    repo_path: str | Path = ".",
    thread_id: str | None = None,
) -> dict[str, Any]:
    graph = build_agency_graph()
    config = build_run_config(thread_id)
    initial_state = create_initial_state(
        project_id=project_id,
        user_request=user_request,
        repo_path=repo_path,
    )
    result = graph.invoke(initial_state, config=config)
    if isinstance(result, dict):
        result.setdefault("metadata", {})
        result["metadata"]["thread_id"] = config["configurable"]["thread_id"]
    return result


def resume_after_human_approval(
    *,
    thread_id: str,
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT_PATH,
) -> dict[str, Any]:
    graph = build_agency_graph(checkpoint_path=checkpoint_path)
    config = build_run_config(thread_id)
    result = graph.invoke(None, config=config)
    if isinstance(result, dict):
        result.setdefault("metadata", {})
        result["metadata"]["thread_id"] = config["configurable"]["thread_id"]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the LangGraph AI engineering agency.")
    parser.add_argument("--project-id", help="Project namespace used for memory isolation.")
    parser.add_argument("--request", help="Feature or task request to process.")
    parser.add_argument("--repo-path", default=".", help="Repository root to analyze.")
    parser.add_argument("--thread-id", help="Optional LangGraph thread id for checkpoint resume.")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume a previously interrupted run using the provided thread id.",
    )
    args = parser.parse_args()

    if args.resume:
        if not args.thread_id:
            raise SystemExit("--resume requires --thread-id.")
        result = resume_after_human_approval(thread_id=args.thread_id)
    else:
        if not args.project_id or not args.request:
            raise SystemExit("Initial runs require both --project-id and --request.")
        result = run_until_human_approval(
            project_id=args.project_id,
            user_request=args.request,
            repo_path=args.repo_path,
            thread_id=args.thread_id,
        )

    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
