"""Unit tests for app.ai.http_client.HttpModelClient and InferenceEngine server integration.

All network calls and subprocesses are mocked. Tests cover:
1. HTTP request construction and JSON payload.
2. Successful response parsing (content, usage, tokens).
3. HTTP error handling (400, 404, 500).
4. Connection failures and unreachable endpoint.
5. Request timeouts.
6. Model role selection and endpoint resolution via server_adapter.
7. Model release and release_all delegation.
8. InferenceEngine CLI mode preserved by default (use_server=False).
9. InferenceEngine server mode (use_server=True) routes to HttpModelClient.
10. Server errors in InferenceEngine raise InferenceError (not silently swallowed or falling back to CLI).
11. ModelRouter with use_server=True forwards parameter to InferenceEngine.
12. ModelRouter preserves CLI execution by default.
"""

from __future__ import annotations

import io
import json
import unittest
import urllib.error
from unittest.mock import MagicMock, patch

from app.ai.http_client import (
    HttpClientConnectionError,
    HttpClientError,
    HttpClientResponseError,
    HttpClientTimeoutError,
    HttpChatResponse,
    HttpModelClient,
)
from app.ai.inference import InferenceEngine, InferenceError, InferenceResponse
from app.ai.router import ModelRouter, RouterResponse, RoutingPolicy
from app.ai.runtime import GenerationConfig, InferenceResult


class TestHttpModelClient(unittest.TestCase):
    """Unit tests for HttpModelClient request construction, execution, and error handling."""

    def setUp(self):
        self.mock_adapter = MagicMock()
        self.mock_adapter.request.return_value = "http://127.0.0.1:9930/v1/chat/completions"
        self.client = HttpModelClient(server_adapter=self.mock_adapter, default_timeout=15.0)

    def test_endpoint_resolution_calls_adapter(self):
        """Client obtains endpoint from server_adapter using model_role."""
        endpoint = self.client._resolve_endpoint("coding")
        self.mock_adapter.request.assert_called_once_with("coding", startup_timeout=60.0)
        self.assertEqual(endpoint, "http://127.0.0.1:9930/v1/chat/completions")

    def test_endpoint_resolution_failure_raises_connection_error(self):
        """Failure to acquire endpoint from adapter raises HttpClientConnectionError."""
        self.mock_adapter.request.side_effect = RuntimeError("Server startup failed")
        with self.assertRaises(HttpClientConnectionError) as ctx:
            self.client.chat_completion(
                messages=[{"role": "user", "content": "Hi"}],
                model_role="assistant",
            )
        self.assertIn("Cannot acquire HTTP server endpoint", str(ctx.exception))
        self.assertEqual(ctx.exception.model_role, "assistant")

    @patch("urllib.request.urlopen")
    def test_successful_chat_completion(self, mock_urlopen):
        """Valid JSON response from llama-server parses into HttpChatResponse."""
        fake_response_data = {
            "choices": [
                {
                    "message": {"role": "assistant", "content": "Hello there!"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 12,
                "completion_tokens": 4,
                "total_tokens": 16,
            },
        }
        mock_resp = MagicMock()
        mock_resp.status = 200
        mock_resp.read.return_value = json.dumps(fake_response_data).encode("utf-8")
        mock_resp.__enter__.return_value = mock_resp
        mock_urlopen.return_value = mock_resp

        res = self.client.chat_completion(
            messages=[{"role": "user", "content": "Hello"}],
            model_role="assistant",
            temperature=0.2,
            max_tokens=64,
        )

        self.assertIsInstance(res, HttpChatResponse)
        self.assertEqual(res.text, "Hello there!")
        self.assertEqual(res.model_role, "assistant")
        self.assertEqual(res.prompt_tokens, 12)
        self.assertEqual(res.completion_tokens, 4)
        self.assertEqual(res.total_tokens, 16)
        self.assertEqual(res.finish_reason, "stop")
        self.assertTrue(res.success)

        # Verify request parameters
        call_args = mock_urlopen.call_args
        req = call_args[0][0]
        self.assertEqual(req.get_method(), "POST")
        self.assertEqual(req.get_header("Content-type"), "application/json")
        sent_body = json.loads(req.data.decode("utf-8"))
        self.assertEqual(sent_body["model"], "assistant")
        self.assertEqual(sent_body["temperature"], 0.2)
        self.assertEqual(sent_body["max_tokens"], 64)
        self.assertEqual(sent_body["messages"], [{"role": "user", "content": "Hello"}])

    @patch("urllib.request.urlopen")
    def test_http_error_response_raises_response_error(self, mock_urlopen):
        """HTTP error (400, 500) raises HttpClientResponseError with status code."""
        err = urllib.error.HTTPError(
            url="http://127.0.0.1:9930/v1/chat/completions",
            code=500,
            msg="Internal Server Error",
            hdrs={},
            fp=io.BytesIO(b"Internal failure"),
        )
        mock_urlopen.side_effect = err

        with self.assertRaises(HttpClientResponseError) as ctx:
            self.client.chat_completion(
                messages=[{"role": "user", "content": "Hi"}],
                model_role="coding",
            )
        self.assertEqual(ctx.exception.status_code, 500)
        self.assertEqual(ctx.exception.model_role, "coding")

    @patch("urllib.request.urlopen")
    def test_connection_error_raises_client_connection_error(self, mock_urlopen):
        """URLError raises HttpClientConnectionError."""
        mock_urlopen.side_effect = urllib.error.URLError("Connection refused")

        with self.assertRaises(HttpClientConnectionError) as ctx:
            self.client.chat_completion(
                messages=[{"role": "user", "content": "Hi"}],
                model_role="vision",
            )
        self.assertEqual(ctx.exception.model_role, "vision")
        self.assertIn("Connection error reaching", str(ctx.exception))

    @patch("urllib.request.urlopen")
    def test_timeout_raises_client_timeout_error(self, mock_urlopen):
        """TimeoutError raises HttpClientTimeoutError."""
        mock_urlopen.side_effect = TimeoutError("timed out")

        with self.assertRaises(HttpClientTimeoutError) as ctx:
            self.client.chat_completion(
                messages=[{"role": "user", "content": "Hi"}],
                model_role="assistant",
                timeout=2.0,
            )
        self.assertEqual(ctx.exception.model_role, "assistant")
        self.assertIn("timed out after 2.0s", str(ctx.exception))

    @patch("urllib.request.urlopen")
    def test_malformed_json_raises_response_error(self, mock_urlopen):
        """Non-JSON response raises HttpClientResponseError."""
        mock_resp = MagicMock()
        mock_resp.status = 200
        mock_resp.read.return_value = b"<html>Not JSON</html>"
        mock_resp.__enter__.return_value = mock_resp
        mock_urlopen.return_value = mock_resp

        with self.assertRaises(HttpClientResponseError):
            self.client.chat_completion(
                messages=[{"role": "user", "content": "Hi"}],
                model_role="assistant",
            )

    @patch("urllib.request.urlopen")
    def test_missing_choices_raises_response_error(self, mock_urlopen):
        """JSON response missing 'choices' list raises HttpClientResponseError."""
        mock_resp = MagicMock()
        mock_resp.status = 200
        mock_resp.read.return_value = b'{"error": "invalid format"}'
        mock_resp.__enter__.return_value = mock_resp
        mock_urlopen.return_value = mock_resp

        with self.assertRaises(HttpClientResponseError):
            self.client.chat_completion(
                messages=[{"role": "user", "content": "Hi"}],
                model_role="assistant",
            )

    def test_release_methods_delegate_to_adapter(self):
        """release_model and release_all delegate to underlying adapter."""
        self.mock_adapter.release.return_value = True
        res = self.client.release_model("assistant")
        self.assertTrue(res)
        self.mock_adapter.release.assert_called_once_with("assistant")

        self.client.release_all()
        self.mock_adapter.release_all.assert_called_once()


class TestInferenceEngineServerIntegration(unittest.TestCase):
    """Tests for InferenceEngine with optional use_server parameter."""

    def setUp(self):
        self.engine = InferenceEngine()

    @patch.object(InferenceEngine, "_ensure_model_loaded")
    def test_generate_default_cli_mode_unchanged(self, mock_ensure_loaded):
        """Default generate(use_server=False) calls runtime.generate (CLI pipeline)."""
        mock_ensure_loaded.return_value = (0.1, True)
        self.engine.runtime.generate = MagicMock(
            return_value=InferenceResult(
                text="CLI output",
                model_id="qwen3.5-4b",
                success=True,
                elapsed_seconds=0.5,
                prompt_tokens_estimate=10,
                generated_tokens_estimate=5,
            )
        )

        resp = self.engine.generate(prompt="What is Python?", use_server=False)
        self.assertEqual(resp.text, "CLI output")
        self.engine.runtime.generate.assert_called_once()
        mock_ensure_loaded.assert_called_once()

    def test_generate_server_mode_routes_to_http_client(self):
        """When use_server=True, generates via HttpModelClient chat_completion."""
        mock_client = MagicMock()
        mock_client.chat_completion.return_value = HttpChatResponse(
            text="Server output from assistant",
            model_role="assistant",
            endpoint="http://127.0.0.1:9930/v1/chat/completions",
            success=True,
            elapsed_seconds=0.45,
            prompt_tokens=15,
            completion_tokens=8,
        )
        self.engine._http_client = mock_client

        resp = self.engine.generate(
            prompt="Hello server",
            capability="chat",
            use_server=True,
        )

        self.assertIsInstance(resp, InferenceResponse)
        self.assertEqual(resp.text, "Server output from assistant")
        self.assertEqual(resp.model_id, "assistant")
        self.assertTrue(resp.success)
        mock_client.chat_completion.assert_called_once()
        sent_messages = mock_client.chat_completion.call_args[1]["messages"]
        self.assertEqual(sent_messages, [{"role": "user", "content": "Hello server"}])

    def test_generate_server_mode_passes_system_prompt_and_config(self):
        """System prompt and config (max_new_tokens, temperature) passed to chat_completion."""
        mock_client = MagicMock()
        mock_client.chat_completion.return_value = HttpChatResponse(
            text="Code output",
            model_role="coding",
            endpoint="http://127.0.0.1:9938/v1/chat/completions",
            success=True,
            elapsed_seconds=0.2,
        )
        self.engine._http_client = mock_client

        cfg = GenerationConfig(max_new_tokens=128, temperature=0.1, timeout=30.0)
        resp = self.engine.generate(
            prompt="Write a sort function",
            system_prompt="You are a python expert.",
            capability="code",
            config=cfg,
            use_server=True,
        )

        call_kwargs = mock_client.chat_completion.call_args[1]
        self.assertEqual(call_kwargs["model_role"], "coding")
        self.assertEqual(call_kwargs["temperature"], 0.1)
        self.assertEqual(call_kwargs["max_tokens"], 128)
        self.assertEqual(call_kwargs["timeout"], 30.0)
        self.assertEqual(
            call_kwargs["messages"],
            [
                {"role": "system", "content": "You are a python expert."},
                {"role": "user", "content": "Write a sort function"},
            ],
        )

    def test_generate_server_mode_failure_raises_inference_error_no_cli_fallback(self):
        """Server execution failure raises InferenceError; does NOT silently fall back to CLI."""
        mock_client = MagicMock()
        mock_client.chat_completion.side_effect = HttpClientConnectionError("Connection refused", model_role="assistant")
        self.engine._http_client = mock_client
        self.engine.runtime.generate = MagicMock()

        with self.assertRaises(InferenceError) as ctx:
            self.engine.generate(prompt="Fail please", use_server=True)

        self.assertIn("Server inference failed for model role 'assistant'", str(ctx.exception))
        # Ensure CLI runtime was NEVER invoked
        self.engine.runtime.generate.assert_not_called()

    def test_ask_forwards_use_server(self):
        """ask() convenience method forwards use_server parameter."""
        mock_client = MagicMock()
        mock_client.chat_completion.return_value = HttpChatResponse(
            text="Ask reply",
            model_role="assistant",
            endpoint="http://127.0.0.1:9930/v1/chat/completions",
            success=True,
            elapsed_seconds=0.1,
        )
        self.engine._http_client = mock_client

        resp = self.engine.ask("Simple question", use_server=True)
        self.assertEqual(resp.text, "Ask reply")
        mock_client.chat_completion.assert_called_once()


class TestRouterServerIntegration(unittest.TestCase):
    """Tests for ModelRouter forwarding use_server to InferenceEngine."""

    def setUp(self):
        self.router = ModelRouter(policy=RoutingPolicy.LOCAL)

    def test_router_forwards_use_server_to_engine(self):
        """ModelRouter forwards use_server=True to engine.generate."""
        self.router.engine.generate = MagicMock(
            return_value=InferenceResponse(
                text="Router server response",
                model_id="assistant",
                success=True,
                elapsed_seconds=0.3,
                load_seconds=0.0,
                inference_seconds=0.3,
            )
        )

        resp = self.router.route(prompt="Hello router", use_server=True)
        self.assertIsInstance(resp, RouterResponse)
        self.assertEqual(resp.text, "Router server response")
        self.router.engine.generate.assert_called_once()
        call_kwargs = self.router.engine.generate.call_args[1]
        self.assertTrue(call_kwargs.get("use_server"))

    def test_router_cli_default_unchanged(self):
        """When use_server is not provided, router forwards kwargs without altering CLI execution."""
        self.router.engine.generate = MagicMock(
            return_value=InferenceResponse(
                text="Router CLI response",
                model_id="qwen3.5-4b",
                success=True,
                elapsed_seconds=1.2,
                load_seconds=0.5,
                inference_seconds=0.7,
            )
        )

        resp = self.router.route(prompt="Default routing")
        self.assertEqual(resp.text, "Router CLI response")
        self.router.engine.generate.assert_called_once()


if __name__ == "__main__":
    unittest.main(verbosity=2)
