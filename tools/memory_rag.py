from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final, Mapping, TypedDict
from urllib import error, request
from uuid import uuid4

import chromadb

from agents.state import AgentState

try:
    import ollama
except ImportError:  # pragma: no cover - safe fallback if dependency is missing at runtime
    ollama = None


PrimitiveMetadata = str | int | float | bool

DEFAULT_OLLAMA_BASE_URL: Final[str] = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
DEFAULT_OLLAMA_EMBED_MODEL: Final[str] = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
DEFAULT_CHROMA_PATH: Final[Path] = Path("storage/chroma_db")
DEFAULT_COLLECTION_NAME: Final[str] = "agency_memory"


class RecallItem(TypedDict):
    id: str
    document: str
    metadata: dict[str, PrimitiveMetadata]
    distance: float | None


class MemoryRAGError(RuntimeError):
    """Raised when the local memory engine cannot complete an operation."""


def _post_json(url: str, payload: dict[str, Any], timeout: int) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    http_request = request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with request.urlopen(http_request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _normalize_embedding_payload(payload: dict[str, Any]) -> list[float]:
    if "embeddings" in payload:
        embeddings = payload["embeddings"]
        if embeddings and isinstance(embeddings[0], list):
            return [float(value) for value in embeddings[0]]
        if embeddings and isinstance(embeddings[0], (int, float)):
            return [float(value) for value in embeddings]

    if "embedding" in payload:
        embedding = payload["embedding"]
        return [float(value) for value in embedding]

    raise MemoryRAGError("Ollama response did not include an embedding vector.")


def _generate_embedding_with_ollama_sdk(
    text: str,
    *,
    model: str,
    ollama_base_url: str,
) -> list[float] | None:
    if ollama is None:
        return None

    client = ollama.Client(host=ollama_base_url)

    if hasattr(client, "embed"):
        payload = client.embed(model=model, input=text)
        return _normalize_embedding_payload(dict(payload))

    if hasattr(client, "embeddings"):
        payload = client.embeddings(model=model, prompt=text)
        return _normalize_embedding_payload(dict(payload))

    return None


def _generate_embedding_with_http(
    text: str,
    *,
    model: str,
    ollama_base_url: str,
    timeout: int,
) -> list[float]:
    base_url = ollama_base_url.rstrip("/")
    new_endpoint = f"{base_url}/api/embed"
    legacy_endpoint = f"{base_url}/api/embeddings"

    try:
        payload = _post_json(new_endpoint, {"model": model, "input": text}, timeout=timeout)
        return _normalize_embedding_payload(payload)
    except error.HTTPError as exc:
        if exc.code != 404:
            raise MemoryRAGError(f"Ollama embedding request failed with status {exc.code}.") from exc
    except error.URLError as exc:
        raise MemoryRAGError(
            f"Could not reach Ollama at {base_url}. Confirm the local server is running."
        ) from exc

    try:
        payload = _post_json(legacy_endpoint, {"model": model, "prompt": text}, timeout=timeout)
        return _normalize_embedding_payload(payload)
    except error.HTTPError as exc:
        raise MemoryRAGError(f"Ollama legacy embedding request failed with status {exc.code}.") from exc
    except error.URLError as exc:
        raise MemoryRAGError(
            f"Could not reach Ollama at {base_url}. Confirm the local server is running."
        ) from exc


def generate_local_embedding(
    text: str,
    *,
    model: str = DEFAULT_OLLAMA_EMBED_MODEL,
    ollama_base_url: str = DEFAULT_OLLAMA_BASE_URL,
    timeout: int = 60,
) -> list[float]:
    """Generate a local embedding using Ollama with nomic-embed-text by default."""

    cleaned_text = text.strip()
    if not cleaned_text:
        raise ValueError("Embedding input cannot be empty.")

    sdk_embedding = _generate_embedding_with_ollama_sdk(
        cleaned_text,
        model=model,
        ollama_base_url=ollama_base_url,
    )
    if sdk_embedding is not None:
        return sdk_embedding

    return _generate_embedding_with_http(
        cleaned_text,
        model=model,
        ollama_base_url=ollama_base_url,
        timeout=timeout,
    )


def _sanitize_metadata(metadata: Mapping[str, Any] | None) -> dict[str, PrimitiveMetadata]:
    sanitized: dict[str, PrimitiveMetadata] = {}
    if not metadata:
        return sanitized

    for key, value in metadata.items():
        if value is None:
            continue
        if isinstance(value, bool):
            sanitized[key] = value
            continue
        if isinstance(value, (str, int, float)):
            sanitized[key] = value
            continue
        sanitized[key] = json.dumps(value, sort_keys=True, default=str)

    return sanitized


def _build_where_clause(
    *,
    project: str,
    metadata_filter: Mapping[str, PrimitiveMetadata] | None = None,
) -> dict[str, Any]:
    clauses: list[dict[str, PrimitiveMetadata]] = [{"project": project}]

    for key, value in (metadata_filter or {}).items():
        if key == "project":
            continue
        clauses.append({key: value})

    if len(clauses) == 1:
        return clauses[0]

    return {"$and": clauses}


class MemoryRAG:
    """Thin wrapper around a local Chroma collection with Ollama embeddings."""

    def __init__(
        self,
        *,
        persist_directory: str | Path = DEFAULT_CHROMA_PATH,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        embedding_model: str = DEFAULT_OLLAMA_EMBED_MODEL,
        ollama_base_url: str = DEFAULT_OLLAMA_BASE_URL,
        ollama_timeout: int = 60,
    ) -> None:
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.embedding_model = embedding_model
        self.ollama_base_url = ollama_base_url
        self.ollama_timeout = ollama_timeout
        self.client = chromadb.PersistentClient(path=str(self.persist_directory))
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"description": "Local engineering memory with project-isolated recall."},
        )

    def store_memory(
        self,
        *,
        project: str,
        content: str,
        memory_type: str,
        metadata: Mapping[str, Any] | None = None,
        document_id: str | None = None,
    ) -> str:
        cleaned_content = content.strip()
        if not cleaned_content:
            raise ValueError("Memory content cannot be empty.")

        embedding = generate_local_embedding(
            cleaned_content,
            model=self.embedding_model,
            ollama_base_url=self.ollama_base_url,
            timeout=self.ollama_timeout,
        )
        resolved_document_id = document_id or f"{project}:{memory_type}:{uuid4().hex}"
        base_metadata: dict[str, PrimitiveMetadata] = {
            "project": project,
            "memory_type": memory_type,
            "embedding_model": self.embedding_model,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        base_metadata.update(_sanitize_metadata(metadata))

        self.collection.upsert(
            ids=[resolved_document_id],
            documents=[cleaned_content],
            metadatas=[base_metadata],
            embeddings=[embedding],
        )
        return resolved_document_id

    def recall(
        self,
        *,
        project: str,
        prompt: str,
        n_results: int = 5,
        metadata_filter: Mapping[str, PrimitiveMetadata] | None = None,
    ) -> list[RecallItem]:
        cleaned_prompt = prompt.strip()
        if not cleaned_prompt:
            raise ValueError("Recall prompt cannot be empty.")

        embedding = generate_local_embedding(
            cleaned_prompt,
            model=self.embedding_model,
            ollama_base_url=self.ollama_base_url,
            timeout=self.ollama_timeout,
        )
        where = _build_where_clause(project=project, metadata_filter=metadata_filter)
        raw_results = self.collection.query(
            query_embeddings=[embedding],
            n_results=n_results,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        ids = raw_results.get("ids", [[]])[0]
        documents = raw_results.get("documents", [[]])[0]
        metadatas = raw_results.get("metadatas", [[]])[0]
        distances = raw_results.get("distances", [[]])[0]

        recall_items: list[RecallItem] = []
        for index, doc_id in enumerate(ids):
            metadata = dict(metadatas[index] or {})
            recall_items.append(
                RecallItem(
                    id=doc_id,
                    document=documents[index],
                    metadata=metadata,
                    distance=distances[index] if index < len(distances) else None,
                )
            )

        return recall_items


def memory_hook(
    *,
    project: str,
    git_commit_summary: str,
    commit_sha: str | None = None,
    branch_name: str | None = None,
    extra_metadata: Mapping[str, Any] | None = None,
    memory_rag: MemoryRAG | None = None,
) -> str:
    """Store a git commit summary as a project-scoped memory record."""

    rag = memory_rag or MemoryRAG()
    metadata: dict[str, Any] = {
        "source": "git",
        "record_type": "commit_summary",
    }
    if commit_sha:
        metadata["commit_sha"] = commit_sha
    if branch_name:
        metadata["branch_name"] = branch_name
    if extra_metadata:
        metadata.update(extra_metadata)

    return rag.store_memory(
        project=project,
        content=git_commit_summary,
        memory_type="git_commit_summary",
        metadata=metadata,
    )


def recall_memories(
    *,
    project: str,
    prompt: str,
    n_results: int = 5,
    metadata_filter: Mapping[str, PrimitiveMetadata] | None = None,
    memory_rag: MemoryRAG | None = None,
) -> list[RecallItem]:
    """Query past project memories relevant to a new request."""

    rag = memory_rag or MemoryRAG()
    return rag.recall(
        project=project,
        prompt=prompt,
        n_results=n_results,
        metadata_filter=metadata_filter,
    )


def recall_into_state(
    state: AgentState,
    *,
    prompt: str | None = None,
    n_results: int = 5,
    metadata_filter: Mapping[str, PrimitiveMetadata] | None = None,
    memory_rag: MemoryRAG | None = None,
) -> AgentState:
    """Load project memory into the shared LangGraph state."""

    project = state["project_namespace"] or state["project_id"]
    results = recall_memories(
        project=project,
        prompt=prompt or state["user_request"],
        n_results=n_results,
        metadata_filter=metadata_filter,
        memory_rag=memory_rag,
    )
    state["historical_context"] = [item["document"] for item in results]
    state["metadata"]["retrieved_memory_ids"] = [item["id"] for item in results]
    return state
