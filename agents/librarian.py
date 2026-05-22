from __future__ import annotations

import os
from typing import Any, Final

try:
    from litellm import completion
    from litellm import completion_cost
except ImportError:  # pragma: no cover - allows import without active runtime deps
    completion = None
    completion_cost = None

from agents.state import AgentState, register_cost, should_stop
from tools.repo_mapper import build_context_map


DEFAULT_LIBRARIAN_MODEL: Final[str] = os.getenv("GEMINI_LIBRARIAN_MODEL", "gemini/gemini-1.5-pro")
DEFAULT_CONTEXT_MAP_MAX_CORE_FILES: Final[int] = 20
DEFAULT_CONTEXT_MAP_MAX_CHARS_PER_FILE: Final[int] = 4_000
DEFAULT_GEMINI_MAX_TOKENS: Final[int] = 2_000

LIBRARIAN_SYSTEM_PROMPT: Final[str] = """
You are the Librarian for a secure AI engineering agency.
Your job is to inspect a repository context map and produce an impact analysis for a requested feature.

Rules:
- Be concrete and repository-aware.
- Call out likely impacted modules, integration points, schemas, pipelines, tests, and deployment surfaces.
- Highlight unknowns or missing files instead of guessing.
- Prefer low-risk change paths and mention migration risks when data models may change.
- Keep the output concise but actionable for downstream planning agents.
""".strip()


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


def _build_user_prompt(state: AgentState) -> str:
    historical_context = "\n".join(f"- {item}" for item in state["historical_context"]) or "None"

    return "\n\n".join(
        [
            f"Feature request:\n{state['user_request']}",
            "Relevant historical context from local memory:\n" + historical_context,
            "Repository context map:\n" + state["context_map"],
            (
                "Return an impact analysis with these sections:\n"
                "1. Summary\n"
                "2. Likely Impacted Areas\n"
                "3. Recommended File Touchpoints\n"
                "4. Risks and Unknowns\n"
                "5. Suggested Validation Checks"
            ),
        ]
    )


def librarian_impact_analysis_node(
    state: AgentState,
    *,
    model: str = DEFAULT_LIBRARIAN_MODEL,
    max_core_files: int = DEFAULT_CONTEXT_MAP_MAX_CORE_FILES,
    max_chars_per_file: int = DEFAULT_CONTEXT_MAP_MAX_CHARS_PER_FILE,
    max_tokens: int = DEFAULT_GEMINI_MAX_TOKENS,
) -> AgentState:
    """LangGraph node: build a repo map locally, then ask Gemini for an impact analysis."""

    if should_stop(state):
        return state

    if completion is None:
        raise RuntimeError("LiteLLM is not installed in the active environment.")

    from tools.secrets_manager import load_provider_api_keys

    load_provider_api_keys()
    context_map = build_context_map(
        state["repo_path"],
        max_core_files=max_core_files,
        max_chars_per_file=max_chars_per_file,
    )
    state["context_map"] = context_map

    response = completion(
        model=model,
        temperature=0.1,
        max_tokens=max_tokens,
        messages=[
            {"role": "system", "content": LIBRARIAN_SYSTEM_PROMPT},
            {"role": "user", "content": _build_user_prompt(state)},
        ],
    )

    state["impact_analysis"] = _extract_message_text(response)
    state["metadata"]["librarian_model"] = model
    state["metadata"]["context_map_core_file_limit"] = max_core_files
    state["metadata"]["context_map_chars_per_file"] = max_chars_per_file

    response_cost = _extract_completion_cost(response)
    if response_cost > 0:
        register_cost(
            state,
            provider="google",
            model=model,
            purpose="librarian_impact_analysis",
            amount_usd=response_cost,
        )

    return state
