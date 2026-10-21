"""The TypeSafe (Jev) reranker: request shape, ordering, failures, and wiring."""
from __future__ import annotations

import json

import pytest

import hermes_lcm.typesafe_rerank as ts
from hermes_lcm.config import LCMConfig


def _reply(*values):
    return {"model": "jev-1.14.0", "answers": {f"c{i}": {"type": "noul", "noul": v} for i, v in enumerate(values)},
            "usage": {"input_tokens": 10, "output_tokens": 1}}


@pytest.fixture
def key(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "ts-test-key")


def test_one_request_with_one_noul_per_candidate(key):
    seen = {}

    def post(body, api_key, timeout):
        seen.update(body=json.loads(body), api_key=api_key, timeout=timeout)
        return _reply(0.2, 0.9)

    order = ts.rerank("onlyfan 争议", ["a" * 900, "b"], model="jev-1.14.0", timeout=4.0, post=post)
    assert order == [1, 0]
    body = seen["body"]
    assert body["model"] == "jev-1.14.0"
    assert body["state"] == {"search_query": "onlyfan 争议"}
    assert sorted(body["questions"]) == ["c0", "c1"]
    question = body["questions"]["c0"]
    assert question["type"] == "noul"
    assert len(question["instructions"]["excerpt"]) == ts.SNIPPET_CHARS
    assert question["instructions"]["question"] == ts.QUESTION
    assert "search request" in question["criteria"]["false"]
    assert seen["api_key"] == "ts-test-key" and seen["timeout"] == 4.0


def test_ties_keep_the_fused_order(key):
    assert ts.rerank("q", ["a", "b", "c"], timeout=1.0, post=lambda *a: _reply(0.5, 0.7, 0.5)) == [1, 0, 2]


def test_missing_key_fails_before_any_request(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "")
    with pytest.raises(ts.TypeSafeRerankError, match="TYPESAFE_API_KEY"):
        ts.rerank("q", ["a"], timeout=1.0, post=lambda *a: pytest.fail("no request without a key"))


@pytest.mark.parametrize("reply", [{}, {"answers": {"c0": {"noul": 0.4}}}, {"answers": {"c0": {"noul": "x"}, "c1": {}}}])
def test_malformed_reply_raises(key, reply):
    with pytest.raises(ts.TypeSafeRerankError):
        ts.rerank("q", ["a", "b"], timeout=1.0, post=lambda *a: reply)


def test_config_reads_the_model(monkeypatch):
    monkeypatch.setenv("LCM_RERANK_PROVIDER", "typesafe")
    monkeypatch.setenv("LCM_TYPESAFE_MODEL", "jev-1.13.0")
    config = LCMConfig.from_env()
    assert config.rerank_provider == "typesafe"
    assert config.typesafe_model == "jev-1.13.0"
    assert LCMConfig().typesafe_model == ""
