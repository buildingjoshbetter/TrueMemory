"""Regression tests for issue #841: _parallel_search must report timeouts/failures."""

from __future__ import annotations

import ast
import builtins
import logging
import threading
import time
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

ROOT = Path(__file__).resolve().parent.parent


class _DummyRejection(RuntimeError):
    pass


def _load_parallel_search(memory_cls, raise_if_rejection_fn=None):
    """AST-extract _parallel_search from truememory/mcp_server.py without heavy imports."""
    tree = ast.parse((ROOT / "truememory" / "mcp_server.py").read_text(encoding="utf-8"))
    func_node = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_parallel_search"
    )
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)

    def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "truememory.tier_switch.runtime":
            mod = types.ModuleType(name)
            mod.raise_if_serving_rejection = raise_if_rejection_fn or (lambda exc: None)
            return mod
        return builtins.__import__(name, globals, locals, fromlist, level)

    ns = {
        "__builtins__": dict(vars(builtins), __import__=_safe_import),
        "contextmanager": contextmanager,
        "Iterator": Iterator,
        "Memory": memory_cls,
        "ThreadPoolExecutor": ThreadPoolExecutor,
        "threading": threading,
        "log": logging.getLogger("test_issue_841"),
    }
    mod = ast.fix_missing_locations(ast.Module(body=[future, func_node], type_ignores=[]))
    exec(compile(mod, "mcp_server_parallel_search", "exec"), ns)
    return ns["_parallel_search"]


class _DummyReservation:
    @contextmanager
    def join(self, conn=None):
        yield

    def close(self):
        pass


class _DummyOperation:
    def fork_child(self):
        return _DummyReservation()


class _DummyEngine:
    def __init__(self, db_path=":memory:"):
        self.db_path = db_path
        self.conn = None

    def _open_connection_handle(self):
        pass


def _make_memory_cls(search_fn):
    class _DummyMemory:
        def __init__(self, path=None):
            self._engine = _DummyEngine(db_path=path or ":memory:")

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def search_deep(self, query, user_id=None, limit=10, llm_fn=None):
            return search_fn(query)

    return _DummyMemory


class TestParallelSearchTimeouts(unittest.TestCase):
    def test_all_queries_timeout_raises_instead_of_returning_empty_list(self) -> None:
        def _slow_rerank(query: str):
            time.sleep(0.25)
            return [{"id": 1, "score": 0.9, "content": query}]

        parallel_search = _load_parallel_search(_make_memory_cls(_slow_rerank))
        mem = _make_memory_cls(_slow_rerank)()
        with self.assertRaises(RuntimeError) as ctx:
            parallel_search(
                ["query one", "query two"],
                user_id=None,
                internal_limit=10,
                llm_fn=None,
                output_limit=5,
                memory=mem,
                operation=_DummyOperation(),
                timeout=0.05,
            )
        msg = str(ctx.exception)
        self.assertIn("TimeoutError", msg)
        self.assertIn("query one", msg)
        self.assertIn("query two", msg)

    def test_non_timeout_failures_log_warning_and_preserve_legacy_empty_list(self) -> None:
        def _failing(query: str):
            raise ValueError(f"boom for {query}")

        parallel_search = _load_parallel_search(_make_memory_cls(_failing))
        mem = _make_memory_cls(_failing)()
        with self.assertLogs("test_issue_841", level="WARNING") as cm:
            results = parallel_search(
                ["alpha", "beta"],
                user_id=None,
                internal_limit=10,
                llm_fn=None,
                output_limit=5,
                memory=mem,
                operation=_DummyOperation(),
                timeout=1.0,
            )
        self.assertEqual(results, [])
        joined = "\n".join(cm.output)
        self.assertIn("alpha", joined)
        self.assertIn("beta", joined)
        self.assertIn("ValueError", joined)

    def test_partial_timeout_returns_succeeded_results_and_logs_warning(self) -> None:
        def _mixed(query: str):
            if query == "slow":
                time.sleep(0.25)
            return [{"id": 42, "score": 0.95, "content": f"hit:{query}"}]

        parallel_search = _load_parallel_search(_make_memory_cls(_mixed))
        mem = _make_memory_cls(_mixed)()
        with self.assertLogs("test_issue_841", level="WARNING") as cm:
            results = parallel_search(
                ["slow", "fast"],
                user_id=None,
                internal_limit=10,
                llm_fn=None,
                output_limit=5,
                memory=mem,
                operation=_DummyOperation(),
                timeout=0.05,
            )
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["id"], 42)
        self.assertTrue(any("slow" in line and "TimeoutError" in line for line in cm.output))

    def test_serving_rejection_propagates_directly(self) -> None:
        def _reject(query: str):
            raise _DummyRejection("admission rejected")

        def _reraise(exc):
            if isinstance(exc, _DummyRejection):
                raise exc

        parallel_search = _load_parallel_search(
            _make_memory_cls(_reject), raise_if_rejection_fn=_reraise
        )
        mem = _make_memory_cls(_reject)()
        with self.assertRaises(_DummyRejection):
            parallel_search(
                ["q1", "q2"],
                user_id=None,
                internal_limit=10,
                llm_fn=None,
                output_limit=5,
                memory=mem,
                operation=_DummyOperation(),
                timeout=1.0,
            )

    def test_empty_queries_returns_empty_list(self) -> None:
        parallel_search = _load_parallel_search(_make_memory_cls(lambda q: []))
        mem = _make_memory_cls(lambda q: [])()
        results = parallel_search(
            [],
            user_id=None,
            internal_limit=10,
            llm_fn=None,
            output_limit=5,
            memory=mem,
            operation=_DummyOperation(),
            timeout=1.0,
        )
        self.assertEqual(results, [])


if __name__ == "__main__":
    unittest.main()
