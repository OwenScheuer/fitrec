"""Safe, streaming parsing of the Python-dict-per-line raw files."""

from __future__ import annotations

import ast
import gzip
from collections import deque
from concurrent.futures import Executor, Future
from pathlib import Path
from typing import Callable, Iterable, Iterator, TypeVar

T = TypeVar("T")


class RecordParseError(ValueError):
    """A line is not a Python dict literal."""


def parse_record(line: str) -> dict:
    """Parse one raw line. Never evaluates code."""
    try:
        record = ast.literal_eval(line)
    except (ValueError, SyntaxError, MemoryError, RecursionError) as exc:
        raise RecordParseError(f"{type(exc).__name__}: {exc}"[:200]) from exc
    if not isinstance(record, dict):
        raise RecordParseError(f"expected dict, got {type(record).__name__}")
    return record


def iter_line_chunks(path: Path, chunk_size: int) -> Iterator[tuple[int, int, list[str]]]:
    """Yield (chunk_index, first_line_number, lines), with 0-based line numbers.

    A truncated or corrupt gzip raises EOFError/BadGzipFile rather than
    silently producing a partial dataset.
    """
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        chunk: list[str] = []
        chunk_index = 0
        first_line = 0
        for line_number, line in enumerate(handle):
            if not chunk:
                first_line = line_number
            chunk.append(line)
            if len(chunk) == chunk_size:
                yield chunk_index, first_line, chunk
                chunk_index += 1
                chunk = []
        if chunk:
            yield chunk_index, first_line, chunk


def bounded_map(
    executor: Executor | None,
    func: Callable[..., T],
    items: Iterable[tuple],
    max_pending: int,
) -> Iterator[T]:
    """Ordered map holding at most `max_pending` tasks.

    `Pool.imap` would keep consuming the input while workers lag, so a large
    file could accumulate in memory. With no executor it runs serially.
    """
    if executor is None:
        for args in items:
            yield func(*args)
        return
    pending: deque[Future] = deque()
    for args in items:
        pending.append(executor.submit(func, *args))
        if len(pending) >= max_pending:
            yield pending.popleft().result()
    while pending:
        yield pending.popleft().result()
