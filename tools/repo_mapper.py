from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Iterable, Sequence


DEFAULT_IGNORED_DIR_NAMES: Final[frozenset[str]] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".idea",
        ".vscode",
        ".venv",
        "venv",
        "__pycache__",
        "node_modules",
        "dist",
        "build",
        "coverage",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".next",
        ".turbo",
        ".cache",
        "checkpoints",
        "chroma_db",
        "target",
    }
)
DEFAULT_IGNORED_FILE_SUFFIXES: Final[tuple[str, ...]] = (
    ".pyc",
    ".pyo",
    ".pyd",
    ".so",
    ".dylib",
    ".dll",
    ".exe",
    ".bin",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".pdf",
    ".zip",
    ".tar",
    ".gz",
    ".lock",
)
DEFAULT_CORE_FILE_SUFFIXES: Final[tuple[str, ...]] = (
    ".py",
    ".ts",
    ".tsx",
    ".js",
    ".jsx",
    ".json",
    ".yaml",
    ".yml",
    ".toml",
    ".sql",
    ".md",
)
DEFAULT_PRIORITY_FILE_NAMES: Final[frozenset[str]] = frozenset(
    {
        "main.py",
        "app.py",
        "manage.py",
        "requirements.txt",
        "pyproject.toml",
        "package.json",
        "README.md",
        "Dockerfile",
        "docker-compose.yml",
        "docker-compose.yaml",
        ".env.example",
    }
)


@dataclass(frozen=True)
class RepositoryFile:
    path: Path
    relative_path: str
    is_dir: bool
    depth: int
    size_bytes: int


@dataclass(frozen=True)
class RepositorySnapshot:
    root_path: Path
    entries: list[RepositoryFile]
    core_files: list[RepositoryFile]


def _should_ignore_dir(dir_name: str, ignored_dir_names: set[str]) -> bool:
    return dir_name in ignored_dir_names


def _should_ignore_file(path: Path) -> bool:
    return path.name.startswith(".DS_Store") or path.suffix.lower() in DEFAULT_IGNORED_FILE_SUFFIXES


def _is_text_candidate(path: Path) -> bool:
    if path.name in DEFAULT_PRIORITY_FILE_NAMES:
        return True
    return path.suffix.lower() in DEFAULT_CORE_FILE_SUFFIXES


def crawl_repository(
    root_path: str | Path,
    *,
    ignored_dir_names: Iterable[str] = DEFAULT_IGNORED_DIR_NAMES,
    max_files: int = 500,
    max_core_files: int = 20,
    max_file_size_bytes: int = 150_000,
) -> RepositorySnapshot:
    root = Path(root_path).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Repository root does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Repository root is not a directory: {root}")

    ignored = set(ignored_dir_names)
    entries: list[RepositoryFile] = []
    candidate_core_files: list[RepositoryFile] = []

    for current_root, dir_names, file_names in os.walk(root):
        current_path = Path(current_root)
        dir_names[:] = sorted(name for name in dir_names if not _should_ignore_dir(name, ignored))
        relative_dir = current_path.relative_to(root)
        depth = 0 if relative_dir == Path(".") else len(relative_dir.parts)

        if current_path != root:
            entries.append(
                RepositoryFile(
                    path=current_path,
                    relative_path=str(relative_dir),
                    is_dir=True,
                    depth=depth,
                    size_bytes=0,
                )
            )

        for file_name in sorted(file_names):
            absolute_path = current_path / file_name
            if _should_ignore_file(absolute_path):
                continue

            relative_path = absolute_path.relative_to(root)
            try:
                size_bytes = absolute_path.stat().st_size
            except OSError:
                continue

            file_entry = RepositoryFile(
                path=absolute_path,
                relative_path=str(relative_path),
                is_dir=False,
                depth=len(relative_path.parts),
                size_bytes=size_bytes,
            )
            entries.append(file_entry)

            if (
                len(candidate_core_files) < max_files
                and size_bytes <= max_file_size_bytes
                and _is_text_candidate(absolute_path)
            ):
                candidate_core_files.append(file_entry)

    core_files = sorted(candidate_core_files, key=_core_file_sort_key)[:max_core_files]
    return RepositorySnapshot(root_path=root, entries=entries, core_files=core_files)


def _core_file_sort_key(file_entry: RepositoryFile) -> tuple[int, int, str]:
    priority = 0 if file_entry.path.name in DEFAULT_PRIORITY_FILE_NAMES else 1
    return (priority, file_entry.depth, file_entry.relative_path)


def _format_tree(entries: Sequence[RepositoryFile]) -> str:
    lines: list[str] = ["."]
    for entry in entries:
        indent = "  " * entry.depth
        name = f"{entry.path.name}/" if entry.is_dir else entry.path.name
        lines.append(f"{indent}- {name}")
    return "\n".join(lines)


def _safe_read_text(path: Path, max_chars: int) -> str:
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return f"[Could not read file: {exc}]"

    if len(text) <= max_chars:
        return text

    truncated = text[:max_chars].rstrip()
    return f"{truncated}\n\n[... truncated ...]"


def _format_core_file_sections(
    snapshot: RepositorySnapshot,
    *,
    max_chars_per_file: int,
) -> str:
    if not snapshot.core_files:
        return "No core files were selected."

    sections: list[str] = []
    for file_entry in snapshot.core_files:
        excerpt = _safe_read_text(file_entry.path, max_chars=max_chars_per_file)
        sections.append(
            "\n".join(
                [
                    f"## {file_entry.relative_path}",
                    "```",
                    excerpt,
                    "```",
                ]
            )
        )
    return "\n\n".join(sections)


def build_context_map(
    root_path: str | Path,
    *,
    max_core_files: int = 20,
    max_chars_per_file: int = 4_000,
    max_file_size_bytes: int = 150_000,
) -> str:
    snapshot = crawl_repository(
        root_path,
        max_core_files=max_core_files,
        max_file_size_bytes=max_file_size_bytes,
    )
    tree = _format_tree(snapshot.entries)
    core_sections = _format_core_file_sections(snapshot, max_chars_per_file=max_chars_per_file)

    return "\n\n".join(
        [
            f"# Context Map: {snapshot.root_path}",
            "## Directory Structure",
            tree,
            "## Core File Excerpts",
            core_sections,
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a repository context map for the Librarian node.")
    parser.add_argument("path", nargs="?", default=".", help="Repository root to crawl.")
    parser.add_argument("--max-core-files", type=int, default=20, help="Maximum number of core files to include.")
    parser.add_argument(
        "--max-chars-per-file",
        type=int,
        default=4_000,
        help="Maximum excerpt length per core file.",
    )
    args = parser.parse_args()

    context_map = build_context_map(
        args.path,
        max_core_files=args.max_core_files,
        max_chars_per_file=args.max_chars_per_file,
    )
    print(context_map)


if __name__ == "__main__":
    main()
