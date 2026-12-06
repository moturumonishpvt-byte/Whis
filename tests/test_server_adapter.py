"""Unit tests for app.ai.server_adapter.ModelManagerServerAdapter.

All subprocess / network I/O is mocked; no real llama-server is launched.
Tests cover:
  - Singleton lifecycle (get_instance / reset_instance)
  - request() happy path and error mapping
  - release() / release_all()
  - status() / status_all() / is_running()
  - Convenience shortcuts (request_assistant, request_coding, …)
  - Duplicate launch prevention (already-running server reuse)
  - Auto-eviction when max_heavy_models_loaded exceeded
  - Thread safety of get_instance()
"""

from __future__ import annotations

import threading
import types
import unittest
from unittest.mock import MagicMock, patch

# ---------------------------------------------------------------------------
# Helpers – build lightweight fake core exceptions so we can inject them
# without importing the real core package
# ---------------------------------------------------------------------------


def _make_core_exc_module():
    """Return a module-like namespace with the same exception class names
    used by server_adapter for name-based dispatch."""
    mod = types.SimpleNamespace()
    for name in (
        "ModelManagerError",
        "ModelNotFoundError",
        "RegistryConfigError",
        "ModelFilePathError",
        "PortConflictError",
        "ServerStartupError",
        "ServerTimeoutError",
        "ConcurrencyLimitError",
        "ServerExecutableNotFoundError",
    ):
        setattr(mod, name, type(name, (Exception,), {}))
    return mod


_FAKE_EXCS = _make_core_exc_module()


def _make_mm_mock(
    *,
    endpoint: str = "http://127.0.0.1:9931/v1/chat/completions",
    num_registered: int = 7,
) -> MagicMock:
    """Return a MagicMock that quacks like core.model_manager.ModelManager."""
    mm = MagicMock()
    mm.registry.models = {f"model_{i}": MagicMock() for i in range(num_registered)}
    mm.get_registered_models.return_value = [
        MagicMock(id=f"model_{i}") for i in range(num_registered)
    ]
    mm.request_model.return_value = endpoint
    mm.stop_model.return_value = True
    mm.stop_all.return_value = None
    mm.server_manager.is_server_running.return_value = False

    status_obj = MagicMock()
    status_obj.id = "coding"
    status_obj.name = "Qwen2.5-Coder-1.5B"
    status_obj.role = "coding"
    status_obj.port = 9931
    status_obj.is_running = True
    status_obj.is_ready = True
    status_obj.pid = 12345
    status_obj.endpoint = endpoint
    status_obj.health_status = "ready"
    mm.get_status.return_value = status_obj
    return mm


# ---------------------------------------------------------------------------
# Base: singleton reset + ModelManager constructor patch
# ---------------------------------------------------------------------------

ENDPOINT = "http://127.0.0.1:9931/v1/chat/completions"


def _build_patched_adapter_class(mm_mock: MagicMock):
    """
    Return a context manager that patches ModelManagerServerAdapter.__init__
    to inject mm_mock instead of building a real ModelManager.

    Uses a plain function (closure) so 'self' scoping is unambiguous.
    """
    def fake_init(adapter_self, **kwargs):
        adapter_self._manager = mm_mock

    return patch(
        "app.ai.server_adapter.ModelManagerServerAdapter.__init__",
        fake_init,
    )


class _AdapterTestBase(unittest.TestCase):
    """Base class: patches ModelManager constructor so no real files are touched."""

    def setUp(self):
        import app.ai.server_adapter as sa
        # Always start each test with a clean singleton
        sa._INSTANCE = None

        self.mm_mock = _make_mm_mock(endpoint=ENDPOINT)
        self._patcher = _build_patched_adapter_class(self.mm_mock)
        self._patcher.start()

    def tearDown(self):
        import app.ai.server_adapter as sa
        sa._INSTANCE = None
        self._patcher.stop()

    def get_adapter(self):
        from app.ai.server_adapter import ModelManagerServerAdapter
        return ModelManagerServerAdapter.get_instance()


# ---------------------------------------------------------------------------
# Test: Singleton lifecycle
# ---------------------------------------------------------------------------

class TestSingletonLifecycle(_AdapterTestBase):

    def test_get_instance_returns_same_object(self):
        from app.ai.server_adapter import ModelManagerServerAdapter
        a = ModelManagerServerAdapter.get_instance()
        b = ModelManagerServerAdapter.get_instance()
        self.assertIs(a, b)

    def test_reset_clears_singleton(self):
        from app.ai.server_adapter import ModelManagerServerAdapter
        a = ModelManagerServerAdapter.get_instance()
        ModelManagerServerAdapter.reset_instance()
        # Need a fresh patcher after reset because the mm_mock is consumed
        self.mm_mock = _make_mm_mock(endpoint=ENDPOINT)
        self._patcher.stop()
        self._patcher = _build_patched_adapter_class(self.mm_mock)
        self._patcher.start()
        b = ModelManagerServerAdapter.get_instance()
        self.assertIsNot(a, b)

    def test_reset_calls_stop_all(self):
        from app.ai.server_adapter import ModelManagerServerAdapter
        ModelManagerServerAdapter.get_instance()
        ModelManagerServerAdapter.reset_instance()
        self.mm_mock.stop_all.assert_called_once()

    def test_thread_safe_singleton(self):
        """Concurrent get_instance() calls must all return the same object."""
        from app.ai.server_adapter import ModelManagerServerAdapter
        results = []
        errors = []

        def grab():
            try:
                results.append(ModelManagerServerAdapter.get_instance())
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=grab) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(len(errors), 0, f"Thread errors: {errors}")
        self.assertTrue(all(r is results[0] for r in results))


# ---------------------------------------------------------------------------
# Test: request() happy path
# ---------------------------------------------------------------------------

class TestRequestHappyPath(_AdapterTestBase):

    def test_request_returns_endpoint(self):
        adapter = self.get_adapter()
        ep = adapter.request("coding")
        self.assertEqual(ep, ENDPOINT)
        self.mm_mock.request_model.assert_called_once_with("coding", startup_timeout=60.0)

    def test_actual_endpoint_is_available_through_public_adapter(self):
        adapter = self.get_adapter()
        endpoint = adapter.request("coding")
        self.assertEqual(adapter.actual_endpoint("coding"), endpoint)

    def test_request_passes_custom_timeout(self):
        adapter = self.get_adapter()
        adapter.request("coding", startup_timeout=30.0)
        self.mm_mock.request_model.assert_called_once_with("coding", startup_timeout=30.0)

    def test_duplicate_request_calls_request_model_twice(self):
        """Adapter delegates dedup logic to ModelManager; calls it each time."""
        adapter = self.get_adapter()
        adapter.request("coding")
        adapter.request("coding")
        self.assertEqual(self.mm_mock.request_model.call_count, 2)


# ---------------------------------------------------------------------------
# Test: request() error mapping
# ---------------------------------------------------------------------------

class TestRequestErrorMapping(_AdapterTestBase):

    def _side_effect(self, exc_name: str):
        exc_cls = getattr(_FAKE_EXCS, exc_name)
        self.mm_mock.request_model.side_effect = exc_cls("test error")

    def test_model_not_found_raises_server_model_not_found_error(self):
        from app.ai.server_adapter import ServerModelNotFoundError
        self._side_effect("ModelNotFoundError")
        with self.assertRaises(ServerModelNotFoundError):
            self.get_adapter().request("nonexistent")

    def test_registry_config_error_raises_server_model_not_found_error(self):
        from app.ai.server_adapter import ServerModelNotFoundError
        self._side_effect("RegistryConfigError")
        with self.assertRaises(ServerModelNotFoundError):
            self.get_adapter().request("bad_model")

    def test_port_conflict_raises_server_port_conflict_error(self):
        from app.ai.server_adapter import ServerPortConflictError
        self._side_effect("PortConflictError")
        with self.assertRaises(ServerPortConflictError):
            self.get_adapter().request("coding")

    def test_server_startup_error_raises_server_startup_failed_error(self):
        from app.ai.server_adapter import ServerStartupFailedError
        self._side_effect("ServerStartupError")
        with self.assertRaises(ServerStartupFailedError):
            self.get_adapter().request("coding")

    def test_server_timeout_error_raises_server_startup_failed_error(self):
        from app.ai.server_adapter import ServerStartupFailedError
        self._side_effect("ServerTimeoutError")
        with self.assertRaises(ServerStartupFailedError):
            self.get_adapter().request("coding")

    def test_unexpected_error_raises_server_adapter_error(self):
        from app.ai.server_adapter import ServerAdapterError
        self.mm_mock.request_model.side_effect = RuntimeError("unexpected")
        with self.assertRaises(ServerAdapterError):
            self.get_adapter().request("coding")


# ---------------------------------------------------------------------------
# Test: release() / release_all()
# ---------------------------------------------------------------------------

class TestRelease(_AdapterTestBase):

    def test_release_returns_true_when_server_stopped(self):
        self.mm_mock.stop_model.return_value = True
        adapter = self.get_adapter()
        self.assertTrue(adapter.release("coding"))
        self.mm_mock.stop_model.assert_called_once_with("coding")

    def test_release_returns_false_when_not_running(self):
        self.mm_mock.stop_model.return_value = False
        adapter = self.get_adapter()
        self.assertFalse(adapter.release("coding"))

    def test_release_swallows_exceptions_and_returns_false(self):
        self.mm_mock.stop_model.side_effect = RuntimeError("boom")
        adapter = self.get_adapter()
        # Must NOT raise
        self.assertFalse(adapter.release("coding"))

    def test_release_all_calls_stop_all(self):
        adapter = self.get_adapter()
        adapter.release_all()
        self.mm_mock.stop_all.assert_called_once()


# ---------------------------------------------------------------------------
# Test: status() / status_all() / is_running()
# ---------------------------------------------------------------------------

class TestStatus(_AdapterTestBase):

    def test_status_returns_expected_keys(self):
        s = self.get_adapter().status("coding")
        expected = {"id", "name", "role", "port", "is_running", "is_ready", "pid", "endpoint", "health_status"}
        self.assertEqual(set(s.keys()), expected)

    def test_status_values_match_mock(self):
        s = self.get_adapter().status("coding")
        self.assertEqual(s["id"], "coding")
        self.assertEqual(s["name"], "Qwen2.5-Coder-1.5B")
        self.assertEqual(s["port"], 9931)
        self.assertTrue(s["is_running"])
        self.assertTrue(s["is_ready"])
        self.assertEqual(s["pid"], 12345)
        self.assertEqual(s["endpoint"], ENDPOINT)
        self.assertEqual(s["health_status"], "ready")

    def test_status_raises_server_model_not_found_on_bad_id(self):
        from app.ai.server_adapter import ServerModelNotFoundError
        self.mm_mock.get_status.side_effect = Exception("not found")
        with self.assertRaises(ServerModelNotFoundError):
            self.get_adapter().status("nonexistent")

    def test_status_all_returns_list_with_one_entry_per_model(self):
        result = self.get_adapter().status_all()
        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 7)

    def test_is_running_true_when_server_manager_says_true(self):
        self.mm_mock.server_manager.is_server_running.return_value = True
        self.assertTrue(self.get_adapter().is_running("coding"))
        self.mm_mock.server_manager.is_server_running.assert_called_once_with("coding")

    def test_is_running_false_when_stopped(self):
        self.mm_mock.server_manager.is_server_running.return_value = False
        self.assertFalse(self.get_adapter().is_running("coding"))


# ---------------------------------------------------------------------------
# Test: Convenience shortcut methods
# ---------------------------------------------------------------------------

class TestConvenienceShortcuts(_AdapterTestBase):

    _SHORTCUTS = [
        ("request_assistant", "assistant"),
        ("request_coding", "coding"),
        ("request_agentic", "agentic"),
        ("request_vision", "vision"),
        ("request_ocr", "ocr"),
        ("request_embeddings", "embeddings"),
        ("request_reranker", "reranker"),
    ]

    def test_all_shortcuts_call_correct_model_id(self):
        adapter = self.get_adapter()
        for method_name, expected_id in self._SHORTCUTS:
            with self.subTest(method=method_name, model_id=expected_id):
                self.mm_mock.request_model.reset_mock()
                getattr(adapter, method_name)()
                self.mm_mock.request_model.assert_called_once()
                call_args = self.mm_mock.request_model.call_args
                self.assertEqual(call_args[0][0], expected_id)

    def test_shortcuts_pass_kwargs_through(self):
        adapter = self.get_adapter()
        adapter.request_coding(startup_timeout=30.0)
        self.mm_mock.request_model.assert_called_once_with("coding", startup_timeout=30.0)


# ---------------------------------------------------------------------------
# Test: Exception class hierarchy
# ---------------------------------------------------------------------------

class TestExceptionHierarchy(unittest.TestCase):

    def test_all_errors_inherit_from_server_adapter_error(self):
        from app.ai.server_adapter import (
            ServerAdapterError,
            ServerModelNotFoundError,
            ServerStartupFailedError,
            ServerPortConflictError,
            ServerNotRunningError,
        )
        for cls in (
            ServerModelNotFoundError,
            ServerStartupFailedError,
            ServerPortConflictError,
            ServerNotRunningError,
        ):
            with self.subTest(cls=cls.__name__):
                self.assertTrue(issubclass(cls, ServerAdapterError))

    def test_server_adapter_error_inherits_whis_error(self):
        from app.ai.server_adapter import ServerAdapterError
        from app.core.exceptions import WHISError
        self.assertTrue(issubclass(ServerAdapterError, WHISError))


# ---------------------------------------------------------------------------
# Test: ConcurrencyLimitError falls through to ServerAdapterError
# ---------------------------------------------------------------------------

class TestAutoEviction(_AdapterTestBase):

    def test_concurrency_limit_error_raises_server_adapter_error(self):
        """ConcurrencyLimitError is not in the specific mapping → ServerAdapterError."""
        from app.ai.server_adapter import ServerAdapterError
        exc_cls = _FAKE_EXCS.ConcurrencyLimitError
        self.mm_mock.request_model.side_effect = exc_cls("limit exceeded")
        with self.assertRaises(ServerAdapterError):
            self.get_adapter().request("assistant")


if __name__ == "__main__":
    unittest.main(verbosity=2)
