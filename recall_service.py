"""Client for an optional local retrieval service (the ``service`` recall arm).

A retrieval service keeps a DERIVED hybrid index over this LCM database (for
example keyword terms with CJK unigrams+bigrams plus dense vectors) in its own
process, so model inference and indexing never run inside the gateway. LCM
asks it over a Unix socket::

    GET /lcm_search?db=<absolute lcm.db path>&q=<query>&limit=<n>
    -> {"hits": [{"store_id": int, "char_start": int, "char_end": int,
                  "score": float, ...}], "ready": bool, "pending": int|null,
        "model": str}

The service only proposes ``(store_id, span)`` candidates. Every hit is
hydrated from THIS database on a read-only connection; a candidate whose row is
gone or whose span falls outside the row is dropped, so the service can never
inject content. Any transport/protocol failure raises
``RecallServiceUnavailable`` and lcm_recall skips the arm.
"""

from __future__ import annotations

import http.client
import json
import socket
import sqlite3
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

# The service accepts at most this many query characters; a proactive-recall
# query (a whole user turn) is cut to fit rather than rejected.
MAX_QUERY_CHARS = 2000
# Window width of the reference service; used only to label chunk_index.
_WINDOW_STEP = 600


class RecallServiceUnavailable(RuntimeError):
    """The service could not answer (down, slow, or malformed reply)."""


class _UnixHTTPConnection(http.client.HTTPConnection):
    def __init__(self, path: str, timeout: float) -> None:
        super().__init__("localhost", timeout=timeout)
        self._socket_path = path

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect(self._socket_path)
        self.sock = sock


def search(
    socket_path: str,
    db_path: str,
    query: str,
    *,
    limit: int,
    timeout: float,
) -> dict[str, Any]:
    """Ask the service for candidates. Returns the parsed reply."""
    path = str(socket_path or "").strip()
    if not path:
        raise RecallServiceUnavailable("no service socket configured")
    if not Path(path).exists():
        raise RecallServiceUnavailable("service socket is missing")
    params = urlencode(
        {
            "db": str(Path(db_path).resolve()),
            "q": str(query)[:MAX_QUERY_CHARS],
            "limit": max(1, int(limit)),
        }
    )
    conn = _UnixHTTPConnection(path, timeout=max(0.05, float(timeout)))
    try:
        conn.request("GET", f"/lcm_search?{params}")
        response = conn.getresponse()
        body = response.read()
    except (OSError, http.client.HTTPException) as exc:
        raise RecallServiceUnavailable(f"service request failed: {exc}") from exc
    finally:
        conn.close()
    if response.status != 200:
        raise RecallServiceUnavailable(f"service answered HTTP {response.status}")
    try:
        payload = json.loads(body)
    except ValueError as exc:
        raise RecallServiceUnavailable("service reply is not JSON") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("hits"), list):
        raise RecallServiceUnavailable("service reply has no hits list")
    return payload


def candidates(payload: dict[str, Any]) -> list[tuple[int, int, int, float]]:
    """Well-formed ``(store_id, char_start, char_end, score)`` in service order."""
    out: list[tuple[int, int, int, float]] = []
    seen: set[int] = set()
    for hit in payload.get("hits") or []:
        if not isinstance(hit, dict):
            continue
        try:
            store_id = int(hit["store_id"])
            start = int(hit.get("char_start", 0))
            end = int(hit.get("char_end", 0))
            score = float(hit.get("score", 0.0))
        except (KeyError, TypeError, ValueError):
            continue
        if store_id in seen or start < 0 or end <= start:
            continue
        seen.add(store_id)
        out.append((store_id, start, end, score))
    return out


def hydrate(
    db_path: str,
    ranked: list[tuple[int, int, int, float]],
    *,
    deadline: float,
    snippet_chars: int,
) -> list[dict[str, Any]]:
    """Resolve candidates to message-excerpt hits from the LCM database."""
    if not ranked:
        return []
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("service hydration deadline exhausted")
    uri = f"{Path(db_path).resolve().as_uri()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=max(0.001, remaining))
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only=ON")
        conn.set_progress_handler(lambda: 1 if time.monotonic() >= deadline else 0, 1000)
        rows: dict[int, sqlite3.Row] = {}
        ids = [store_id for store_id, *_ in ranked]
        for start in range(0, len(ids), 500):
            batch = ids[start:start + 500]
            marks = ",".join("?" for _ in batch)
            for row in conn.execute(
                f"SELECT store_id, session_id, source, role, timestamp, content "
                f"FROM messages WHERE store_id IN ({marks})",
                batch,
            ):
                rows[int(row["store_id"])] = row
    except sqlite3.OperationalError as exc:
        if time.monotonic() >= deadline:
            raise TimeoutError("service hydration deadline exhausted") from exc
        raise
    finally:
        conn.close()
    hits: list[dict[str, Any]] = []
    for store_id, char_start, char_end, _score in ranked:
        row = rows.get(store_id)
        if row is None:
            continue
        content = row["content"] if isinstance(row["content"], str) else ""
        if char_end > len(content):
            continue  # the row changed since the service indexed it
        excerpt = content[char_start:char_end]
        if not excerpt.strip():
            continue
        hits.append(
            {
                "kind": "message_excerpt",
                "store_id": store_id,
                "session_id": row["session_id"],
                "source": row["source"] or "",
                "role": row["role"],
                "timestamp": row["timestamp"] or 0,
                "chunk_span": {
                    "chunk_index": char_start // _WINDOW_STEP,
                    "char_start": char_start,
                    "char_end": char_end,
                },
                "content_offset": char_start,
                "snippet": excerpt[:snippet_chars],
            }
        )
    return hits
