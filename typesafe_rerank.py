"""TypeSafe (Jev) reranker for the ``lcm_recall`` rerank stage.

``LCM_RERANK_PROVIDER=typesafe`` sends ONE request to TypeSafe's System One API
(``POST /v1/systemone``): the query is the ``state``, and every candidate is
one Noul (yes/no) question whose answer is the probability that the candidate
comes from the discussion the query looks for. Candidates are sorted by that
probability. Jev does not generate text, so a call takes well under a second
and costs input tokens only, which makes it usable for proactive recall too.

The question says what counts as a match: substantive content (facts,
findings, decisions, the originating question) counts; text that only talks
about looking for the topic (search requests, search steps, "nothing found"
reports) does not, even when it repeats the query words. An agent's memory
holds much of the latter, and a plain relevance question ranks it first.

The key is ``TYPESAFE_API_KEY`` from the profile environment. Any failure
raises ``TypeSafeRerankError``; the caller keeps the fused order.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Callable

from . import profile_env as _profile_env

API_URL = "https://api.typesafe.ai/v1/systemone"
DEFAULT_MODEL = "jev-1.14.0"
SNIPPET_CHARS = 600

QUESTION = (
    "The user typed `search_query` to find a past conversation in an AI agent's "
    "memory. Does `excerpt` come from the discussion the user is looking for?"
)
CRITERIA = {
    "true": (
        "The excerpt holds substantive content on the topic of the query: facts, "
        "findings, conclusions, decisions, or the question that started that "
        "discussion."
    ),
    "false": (
        "The excerpt is on another topic, or it only talks about looking for the "
        "topic: a search request, search steps, search results, a \"nothing "
        "found\" report, or debugging of a search tool, even when it repeats the "
        "query words."
    ),
}


class TypeSafeRerankError(RuntimeError):
    """The reranker could not answer (no key, HTTP error, malformed reply)."""


def build_request(query: str, documents: list[str], *, model: str) -> dict[str, Any]:
    questions = {
        f"c{index}": {
            "type": "noul",
            "instructions": {"excerpt": text[:SNIPPET_CHARS], "question": QUESTION},
            "criteria": CRITERIA,
        }
        for index, text in enumerate(documents)
    }
    return {"model": model or DEFAULT_MODEL, "state": {"search_query": query}, "questions": questions}


def _post(body: bytes, api_key: str, timeout: float) -> dict[str, Any]:
    request = urllib.request.Request(
        API_URL,
        data=body,
        method="POST",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read(4 << 20))
    except urllib.error.HTTPError as exc:
        raise TypeSafeRerankError(f"typesafe HTTP {exc.code}") from None
    except (OSError, ValueError) as exc:
        raise TypeSafeRerankError(f"typesafe request failed: {type(exc).__name__}") from None


def scores(
    query: str,
    documents: list[str],
    *,
    model: str = DEFAULT_MODEL,
    timeout: float,
    post: Callable[[bytes, str, float], dict[str, Any]] | None = None,
) -> list[float]:
    """The yes-probability of every document, in input order."""
    api_key = (_profile_env.environ.get("TYPESAFE_API_KEY") or "").strip()
    if not api_key:
        raise TypeSafeRerankError("TYPESAFE_API_KEY is not set")
    body = json.dumps(build_request(query, documents, model=model)).encode("utf-8")
    reply = (post or _post)(body, api_key, timeout)
    answers = reply.get("answers") if isinstance(reply, dict) else None
    if not isinstance(answers, dict):
        raise TypeSafeRerankError("typesafe reply has no answers")
    out: list[float] = []
    for index in range(len(documents)):
        answer = answers.get(f"c{index}")
        value = answer.get("noul") if isinstance(answer, dict) else None
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise TypeSafeRerankError("typesafe reply is missing a candidate")
        out.append(float(value))
    return out


def rerank(
    query: str,
    documents: list[str],
    *,
    model: str = DEFAULT_MODEL,
    timeout: float,
    post: Callable[[bytes, str, float], dict[str, Any]] | None = None,
) -> list[int]:
    """Indexes of ``documents``, most likely match first (ties keep input order)."""
    values = scores(query, documents, model=model, timeout=timeout, post=post)
    return sorted(range(len(documents)), key=lambda index: -values[index])
