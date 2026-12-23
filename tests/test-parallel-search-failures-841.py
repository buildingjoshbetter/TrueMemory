"""Issue #841: multi-query search reports failed queries instead of dropping them."""
from __future__ import annotations

import ast
import builtins
import concurrent.futures
import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
NAMES = {"_parallel_search", "truememory_search", "truememory_search_deep"}


class _Reservation:
    def __init__(self) -> None:
        self.closed = 0

    @contextmanager
    def join(self, conn=None):
        yield

    def close(self) -> None:
        self.closed += 1


class _Operation:
    tier = "edge"
    reranker_id = "synthetic-reranker"

    def __init__(self) -> None:
        self.children: list[_Reservation] = []

    def fork_child(self) -> _Reservation:
        child = _Reservation()
        self.children.append(child)
        return child


def _load(behavior: dict[str, object]) -> tuple[dict, _Operation, SimpleNamespace]:
    """Load the real functions from mcp_server.py with synthetic memories."""

    class Memory:
        def __init__(self, path=None) -> None:
            self._engine = SimpleNamespace(db_path=path, conn=object(),
                                           _open_connection_handle=lambda: None)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def search_deep(self, query, user_id=None, limit=10, llm_fn=None):
            outcome = behavior[query]
            if isinstance(outcome, BaseException):
                raise outcome
            return list(outcome)

        def resolve_temporal_query(self, query, user_id=None):
            return {"query": query}

    operation = _Operation()
    parent = Memory(path="synthetic.db")

    @contextmanager
    def search_operation(**kwargs):
        yield parent, operation

    tree = ast.parse((ROOT / "truememory" / "mcp_server.py").read_text(encoding="utf-8"))
    nodes: list[ast.stmt] = [ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)]
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in NAMES:
            node.decorator_list = []
            nodes.append(node)
    namespace = dict(
        __builtins__=builtins, json=json, threading=threading, ThreadPoolExecutor=ThreadPoolExecutor,
        log=logging.getLogger("test-841"), Memory=Memory, _search_operation=search_operation,
        _set_reranker=lambda name: None, _touch_search_time=lambda: None, _get_llm_fn=lambda: None,
        _resolve_deepsearch_llm=lambda tier: None, _SEARCH_INTERNAL_LIMIT=100, _DEEP_INTERNAL_LIMIT=500,
        _DEEP_RERANKER="synthetic-deep-reranker",
    )
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), "mcp_server-841", "exec"), namespace)
    return namespace, operation, parent


def _hit(memory_id: int, score: float) -> dict:
    return {"id": memory_id, "content": f"synthetic memory {memory_id}", "score": score}


@pytest.fixture
def timeout_expires(monkeypatch):
    """Make any Future.result(timeout=...) behave as if its limit expired.

    The 0.8.0 code waited ``f.result(timeout=60)`` and dropped the query on
    TimeoutError. This simulates a slow CPU rerank without sleeping 60 s.
    """
    original = concurrent.futures.Future.result

    def result(self, timeout=None):
        if timeout is not None:
            raise concurrent.futures.TimeoutError()
        return original(self)

    monkeypatch.setattr(concurrent.futures.Future, "result", result)


@pytest.mark.parametrize("tool", ["truememory_search", "truememory_search_deep"])
def test_slow_queries_keep_their_results(tool, timeout_expires):
    ns, operation, _ = _load({"alpha": [_hit(1, 0.9)], "beta": [_hit(2, 0.8)]})
    response = json.loads(ns[tool]("alpha | beta"))
    assert [item["id"] for item in response] == [1, 2]
    assert all(child.closed for child in operation.children)


@pytest.mark.parametrize("tool", ["truememory_search", "truememory_search_deep"])
def test_partial_failure_is_reported(tool):
    ns, _, _ = _load({"alpha": [_hit(1, 0.9)], "beta": RuntimeError("synthetic model server busy")})
    response = json.loads(ns[tool]("alpha | beta"))
    assert [item["id"] for item in response["results"]] == [1]
    assert response["failed_queries"] == [
        {"query": "beta", "error": "RuntimeError: synthetic model server busy"},
    ]


@pytest.mark.parametrize("tool", ["truememory_search", "truememory_search_deep"])
def test_partial_failure_in_temporal_envelope(tool):
    ns, _, _ = _load({"alpha": [_hit(1, 0.9)], "beta": TimeoutError("synthetic slow rerank")})
    response = json.loads(ns[tool]("alpha | beta", include_temporal_resolution=True))
    assert [item["id"] for item in response["results"]] == [1]
    assert len(response["temporal_resolutions"]) == 2
    assert response["failed_queries"][0]["query"] == "beta"
    assert response["failed_queries"][0]["error"].startswith("TimeoutError")


@pytest.mark.parametrize("tool", ["truememory_search", "truememory_search_deep"])
def test_every_query_failing_is_an_error_not_an_empty_list(tool):
    ns, operation, _ = _load({"alpha": RuntimeError("synthetic failure"), "beta": RuntimeError("synthetic failure")})
    with pytest.raises(RuntimeError, match="All 2 search queries failed"):
        ns[tool]("alpha | beta")
    assert all(child.closed for child in operation.children)


@pytest.mark.parametrize("tool", ["truememory_search", "truememory_search_deep"])
def test_success_keeps_the_plain_list(tool):
    ns, _, _ = _load({"alpha": [_hit(1, 0.5)], "beta": [_hit(1, 0.5), _hit(2, 0.7)]})
    response = json.loads(ns[tool]("alpha | beta"))
    assert isinstance(response, list)
    assert [item["id"] for item in response] == [2, 1]


def test_genuine_no_match_stays_an_empty_list():
    ns, _, _ = _load({"alpha": [], "beta": []})
    assert json.loads(ns["truememory_search_deep"]("alpha | beta")) == []


def test_failures_out_parameter_is_optional():
    ns, operation, parent = _load({"alpha": [_hit(1, 0.9)], "beta": RuntimeError("synthetic failure")})
    results = ns["_parallel_search"](["alpha", "beta"], None, 10, None, 10, memory=parent, operation=operation)
    assert [item["id"] for item in results] == [1]
