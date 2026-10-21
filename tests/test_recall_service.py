"""lcm_recall's external retrieval-service arm and the LLM/TypeSafe rerankers.

A fake service on a real Unix socket returns canned (store_id, span) candidates;
LCM must hydrate them from its own database, drop anything the row does not
support, fuse them with the FTS arm, and degrade to FTS when the service is down.
"""
from __future__ import annotations

import json
import tempfile
import threading
from http.server import BaseHTTPRequestHandler
from pathlib import Path
import socketserver
from types import SimpleNamespace
from urllib.parse import parse_qs, urlparse

import pytest

import hermes_lcm.recall_service as recall_service
import hermes_lcm.tools as lcm_tools
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryDAG
from hermes_lcm.store import MessageStore

CURRENT = "session-cur"


class _UnixServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True


class FakeService:
    """Answers /lcm_search with ``self.hits`` and records the requests."""

    def __init__(self):
        self.hits: list[dict] = []
        self.ready = True
        self.status = 200
        self.requests: list[dict] = []
        self.path = str(Path(tempfile.mkdtemp(prefix="lcmsvc")) / "s.sock")
        service = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # noqa: D401 - silence
                return

            def address_string(self):
                return "unix"

            def do_GET(self):
                url = urlparse(self.path)
                service.requests.append({"path": url.path, **{k: v[0] for k, v in parse_qs(url.query).items()}})
                body = json.dumps(
                    {"hits": service.hits, "ready": service.ready, "pending": 0 if service.ready else 9, "model": "fake"}
                ).encode()
                self.send_response(service.status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.server = _UnixServer(self.path, Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def service():
    fake = FakeService()
    try:
        yield fake
    finally:
        fake.close()


@pytest.fixture
def engine(tmp_path, service):
    config = LCMConfig(
        database_path=str(tmp_path / "recall.db"),
        embeddings_enabled=False,
        recall_service_socket=service.path,
        recall_service_timeout_s=2.0,
    )
    store = MessageStore(config.database_path, ingest_protection_config=config)
    dag = SummaryDAG(config.database_path)
    eng = SimpleNamespace(
        _config=config,
        _store=store,
        _dag=dag,
        _hermes_home=str(tmp_path),
        current_session_id=CURRENT,
    )
    try:
        yield eng
    finally:
        dag.close()
        store.close()


def _add(engine, session_id, content, role="assistant"):
    return engine._store.append(session_id, {"role": role, "content": content})


def _span(store_id, text, needle, width=None):
    start = text.index(needle)
    end = start + (width or len(needle))
    return {"store_id": store_id, "char_start": start, "char_end": end, "score": 0.03}


def _recall(engine, query, **args):
    return json.loads(lcm_tools.lcm_recall({"query": query, **args}, engine=engine))


def test_service_hit_that_fts_cannot_match_is_hydrated_from_the_database(engine, service):
    text = "结论：OnlyFans 每周通过平台账户给创作者统一打款，扣除 20% 抽成。"
    sid = _add(engine, "session-a", text)
    service.hits = [_span(sid, text, "OnlyFans 每周通过平台账户给创作者统一打款")]

    payload = _recall(engine, "平台怎样向创作者付钱", scope_bias=0.0)

    assert service.requests[0]["path"] == "/lcm_search"
    assert service.requests[0]["db"] == str(Path(engine._store.db_path).resolve())
    hit = payload["hits"][0]
    assert hit["store_id"] == sid and hit["arms"] == ["service"]
    start = text.index("OnlyFans 每周")
    assert hit["chunk_span"]["char_start"] == start
    assert hit["snippet"] == text[start:start + len("OnlyFans 每周通过平台账户给创作者统一打款")]
    assert hit["expand_hint"] == f"lcm_expand(store_id={sid}, content_offset={start})"
    assert payload["provenance"]["coverage"]["service"] == "ok"
    assert payload["provenance"]["service"]["model"] == "fake"
    assert payload["degraded"] is False


def test_candidates_the_row_does_not_support_are_dropped(engine, service):
    text = "short row about payouts"
    sid = _add(engine, "session-a", text)
    service.hits = [
        {"store_id": 999_999, "char_start": 0, "char_end": 5},          # no such row
        {"store_id": sid, "char_start": 0, "char_end": len(text) + 50},  # span past the row
        {"store_id": sid, "char_start": 5, "char_end": 3},               # inverted span
        {"store_id": "x"},                                               # malformed
    ]
    payload = _recall(engine, "zzzz-no-fts-match", scope_bias=0.0)
    assert payload["hits"] == []


def test_service_down_degrades_to_fts(engine, service, tmp_path):
    sid = _add(engine, "session-a", "kanban payout schedule for creators")
    engine._config.recall_service_socket = str(tmp_path / "missing.sock")

    payload = _recall(engine, "kanban payout", scope_bias=0.0)

    assert [h["store_id"] for h in payload["hits"]] == [sid]
    assert payload["provenance"]["coverage"]["service"] == "none"
    assert "retrieval service unavailable" in payload["degraded_reason"]


def test_service_http_error_degrades_to_fts(engine, service):
    sid = _add(engine, "session-a", "kanban payout schedule for creators")
    service.status = 503
    payload = _recall(engine, "kanban payout", scope_bias=0.0)
    assert [h["store_id"] for h in payload["hits"]] == [sid]
    assert "HTTP 503" in payload["degraded_reason"]


def test_building_index_is_reported_but_hits_are_used(engine, service):
    text = "Paxum pays creators by e-wallet."
    sid = _add(engine, "session-a", text)
    service.ready = False
    service.hits = [_span(sid, text, "Paxum pays creators")]
    payload = _recall(engine, "电子钱包 打款", scope_bias=0.0)
    assert payload["hits"][0]["store_id"] == sid
    assert payload["provenance"]["coverage"]["service"] == "partial"
    assert "retrieval service index is still building" in payload["degraded_reason"]


def test_fts_and_service_on_one_message_fuse_and_take_the_verbatim_span(engine, service):
    text = "x" * 400 + " kanban payout is weekly through the platform account. " + "y" * 400
    sid = _add(engine, "session-a", text)
    other = _add(engine, "session-b", "kanban payout in another note")
    service.hits = [_span(sid, text, "kanban payout is weekly")]

    payload = _recall(engine, "kanban payout", scope_bias=0.0)

    first = payload["hits"][0]
    assert first["store_id"] == sid
    assert set(first["arms"]) == {"fts", "service"}
    start = text.index("kanban payout is weekly")
    assert first["chunk_span"]["char_start"] == start
    assert first["snippet"].startswith("kanban payout is weekly")
    assert other in {h["store_id"] for h in payload["hits"]}


def test_answer_ready_cites_a_service_span(engine, service):
    text = "前言。" * 50 + "创作者提现走 Paxum 或银行转账。" + "尾声。" * 50
    sid = _add(engine, "session-a", text)
    service.hits = [_span(sid, text, "创作者提现走 Paxum 或银行转账。")]

    payload = _recall(engine, "创作者 提现", detail="answer_ready", scope_bias=0.0)

    hit = payload["hits"][0]
    assert hit["store_id"] == sid
    offset = int(hit["content_offset"])
    returned = int(hit["content_returned_chars"])
    assert text[offset:offset + returned] == hit["content"]
    assert "创作者提现走 Paxum" in hit["content"]


def test_summaries_only_recall_does_not_call_the_service(engine, service):
    _recall(engine, "anything", include="summaries")
    assert service.requests == []


def test_long_query_is_cut_for_the_service(engine, service):
    _recall(engine, "长" * (recall_service.MAX_QUERY_CHARS + 500))
    assert len(service.requests[0]["q"]) == recall_service.MAX_QUERY_CHARS


# -- LLM reranker --------------------------------------------------------------

def _two_service_hits(engine, service):
    a_text = "alpha note about creator payouts"
    b_text = "beta note about creator payouts"
    a = _add(engine, "session-a", a_text)
    b = _add(engine, "session-b", b_text)
    service.hits = [_span(a, a_text, "alpha note"), _span(b, b_text, "beta note")]
    return a, b


def test_llm_rerank_reorders_with_the_configured_task(engine, service, monkeypatch):
    a, b = _two_service_hits(engine, service)
    engine._config.rerank_enabled = True
    engine._config.rerank_provider = "llm"
    calls = []

    def fake_call_llm(**kwargs):
        calls.append(kwargs)
        reply = json.dumps({"order": [1, 0]})
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply))])

    import importlib

    # The module object _llm_rerank imports at call time (another test may have
    # replaced it in sys.modules, so do not rely on the package attribute).
    aux = importlib.import_module("agent.auxiliary_client")
    monkeypatch.setattr(aux, "call_llm", fake_call_llm)
    payload = _recall(engine, "zzzz creator payouts", scope_bias=0.0)

    assert payload["provenance"]["rerank"] == "applied"
    assert [h["store_id"] for h in payload["hits"]][:2] == [b, a]
    assert calls[0]["task"] == "lcm_rerank"
    assert calls[0]["timeout"] == engine._config.rerank_timeout_s
    prompt = json.dumps(calls[0]["messages"], ensure_ascii=False)
    assert "alpha note" in prompt and "beta note" in prompt


def test_llm_rerank_left_out_candidates_keep_fused_order_behind(engine, service, monkeypatch):
    a, b = _two_service_hits(engine, service)
    engine._config.rerank_enabled = True
    engine._config.rerank_provider = "llm"
    monkeypatch.setattr(lcm_tools, "_llm_rerank", lambda query, docs, timeout: [1])
    payload = _recall(engine, "zzzz creator payouts", scope_bias=0.0)
    assert [h["store_id"] for h in payload["hits"]][:2] == [b, a]


def test_llm_rerank_failure_keeps_fused_order(engine, service, monkeypatch):
    a, b = _two_service_hits(engine, service)
    engine._config.rerank_enabled = True
    engine._config.rerank_provider = "llm"

    def boom(query, docs, timeout):
        raise RuntimeError("model down")

    monkeypatch.setattr(lcm_tools, "_llm_rerank", boom)
    payload = _recall(engine, "zzzz creator payouts", scope_bias=0.0)
    assert payload["provenance"]["rerank"].startswith("skipped")
    assert [h["store_id"] for h in payload["hits"]][:2] == [a, b]


def test_typesafe_rerank_reorders_with_the_configured_model(engine, service, monkeypatch):
    a, b = _two_service_hits(engine, service)
    engine._config.rerank_enabled = True
    engine._config.rerank_provider = "typesafe"
    engine._config.typesafe_model = "jev-1.13.0"
    import hermes_lcm.typesafe_rerank as ts

    seen = []

    def fake_rerank(query, documents, *, model, timeout):
        seen.append((query, documents, model, timeout))
        return [1, 0]

    monkeypatch.setattr(ts, "rerank", fake_rerank)
    payload = _recall(engine, "zzzz creator payouts", scope_bias=0.0)
    assert payload["provenance"]["rerank"] == "applied"
    assert [h["store_id"] for h in payload["hits"]][:2] == [b, a]
    query, documents, model, timeout = seen[0]
    assert model == "jev-1.13.0" and timeout == engine._config.rerank_timeout_s
    assert any("alpha note" in d for d in documents) and any("beta note" in d for d in documents)


def test_typesafe_rerank_without_key_keeps_fused_order(engine, service, monkeypatch):
    a, b = _two_service_hits(engine, service)
    engine._config.rerank_enabled = True
    engine._config.rerank_provider = "typesafe"
    monkeypatch.setenv("TYPESAFE_API_KEY", "")
    payload = _recall(engine, "zzzz creator payouts", scope_bias=0.0)
    assert payload["provenance"]["rerank"] == "skipped: TYPESAFE_API_KEY is not set"
    assert [h["store_id"] for h in payload["hits"]][:2] == [a, b]


def test_rerank_window_limits_what_the_model_sees(engine, service, monkeypatch):
    _two_service_hits(engine, service)
    engine._config.rerank_enabled = True
    engine._config.rerank_provider = "llm"
    engine._config.rerank_window = 1
    seen = []
    monkeypatch.setattr(lcm_tools, "_llm_rerank", lambda query, docs, timeout: seen.append(docs) or [0])
    _recall(engine, "zzzz creator payouts", scope_bias=0.0)
    assert len(seen[0]) == 1


def test_rerank_not_allowed_skips_the_model(engine, service, monkeypatch):
    _two_service_hits(engine, service)
    engine._config.rerank_enabled = True
    engine._config.rerank_provider = "llm"
    monkeypatch.setattr(lcm_tools, "_llm_rerank", lambda *a, **k: pytest.fail("rerank must not run"))
    payload = json.loads(
        lcm_tools.lcm_recall({"query": "zzzz creator payouts"}, engine=engine, rerank_allowed=False)
    )
    assert payload["provenance"]["rerank"] == "disabled"


@pytest.mark.parametrize(
    "reply, expected",
    [
        ('{"order": [2, 0, 2, 9, "1"]}', [2, 0, 1]),
        ('Here you go: {"order": [1]} thanks', [1]),
        ("no json", None),
        ('{"ranking": [0]}', None),
    ],
)
def test_parse_rerank_order(reply, expected):
    assert lcm_tools._parse_rerank_order(reply, 3) == expected


def test_config_reads_service_and_rerank_env(monkeypatch):
    monkeypatch.setenv("LCM_RECALL_SERVICE_SOCKET", "/run/x.sock")
    monkeypatch.setenv("LCM_RECALL_SERVICE_TIMEOUT_S", "1.5")
    monkeypatch.setenv("LCM_RERANK_PROVIDER", "llm")
    monkeypatch.setenv("LCM_RERANK_WINDOW", "12")
    monkeypatch.setenv("LCM_RERANK_TIMEOUT_S", "9")
    monkeypatch.setenv("LCM_PROACTIVE_RECALL_RERANK", "true")
    monkeypatch.setenv("LCM_RECALL_ARM_WEIGHTS", "service=0.7")
    config = LCMConfig.from_env()
    assert config.recall_service_socket == "/run/x.sock"
    assert config.recall_service_timeout_s == 1.5
    assert config.rerank_provider == "llm"
    assert config.rerank_window == 12
    assert config.rerank_timeout_s == 9.0
    assert config.proactive_recall_rerank is True
    assert config.recall_arm_weights["service"] == 0.7


def test_cjk_query_skips_the_like_scan_when_the_service_answers(engine, service, monkeypatch):
    text = "创作者提现走 Paxum。"
    sid = _add(engine, "session-a", text)
    service.hits = [_span(sid, text, "创作者提现走 Paxum")]
    monkeypatch.setattr(lcm_tools, "_lcm_recall_fts_arm", lambda *a, **k: pytest.fail("LIKE scan must be skipped"))
    payload = _recall(engine, "创作者 提现", scope_bias=0.0)
    assert payload["provenance"]["coverage"]["fts"].startswith("skipped")
    assert [h["store_id"] for h in payload["hits"]] == [sid]


def test_cjk_query_still_scans_when_the_service_is_down(engine, service, tmp_path):
    sid = _add(engine, "session-a", "创作者提现走 Paxum。")
    engine._config.recall_service_socket = str(tmp_path / "missing.sock")
    payload = _recall(engine, "创作者提现", scope_bias=0.0)
    assert payload["provenance"]["coverage"]["fts"] == "ok"
    assert [h["store_id"] for h in payload["hits"]] == [sid]


def test_latin_query_keeps_the_fts_arm_next_to_the_service(engine, service):
    text = "deploy sha d04056d609 to local/main"
    sid = _add(engine, "session-a", text)
    service.hits = [_span(sid, text, "deploy sha")]
    payload = _recall(engine, "d04056d609", scope_bias=0.0)
    assert payload["provenance"]["coverage"]["fts"] == "ok"
    assert set(payload["hits"][0]["arms"]) == {"fts", "service"}
