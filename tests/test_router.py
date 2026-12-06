"""Tests for WHIS Stage 9: ModelRouter and CloudAdapter."""

from __future__ import annotations

import time
import unittest
from dataclasses import dataclass
from typing import Any, Optional
from unittest.mock import MagicMock, patch

from app.ai.cloud import (
    CloudAdapter,
    CloudAdapterError,
    CloudNotConfiguredError,
    CloudProvider,
    CloudResponse,
    NullCloudAdapter,
    OpenAIAdapter,
)
from app.ai.inference import InferenceError, InferenceResponse
from app.ai.router import (
    ModelRouter,
    RouteDecision,
    RouterError,
    RouterResponse,
    RoutingPolicy,
    resolve_capability,
)


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _make_local_resp(text: str = "local answer", model_id: str = "qwen3.5-4b") -> InferenceResponse:
    return InferenceResponse(
        text=text,
        model_id=model_id,
        success=True,
        elapsed_seconds=0.1,
        load_seconds=0.0,
        inference_seconds=0.1,
    )


def _make_cloud_resp(text: str = "cloud answer") -> CloudResponse:
    return CloudResponse(
        text=text,
        provider=CloudProvider.OPENAI,
        model_id="gpt-4o-mini",
        success=True,
        elapsed_seconds=0.2,
    )


class _AlwaysAvailableCloudAdapter(CloudAdapter):
    """Test double: always available, returns a canned cloud response."""

    provider = CloudProvider.CUSTOM

    def __init__(self, text: str = "cloud answer", fail: bool = False) -> None:
        self._text = text
        self._fail = fail

    def is_available(self) -> bool:
        return True

    def generate(self, prompt: str, **kwargs: Any) -> CloudResponse:
        if self._fail:
            raise CloudAdapterError("Simulated cloud failure.")
        return CloudResponse(
            text=self._text,
            provider=self.provider,
            model_id="test-cloud-model",
            success=True,
            elapsed_seconds=0.05,
        )


class _UnavailableCloudAdapter(CloudAdapter):
    """Test double: always unavailable."""

    provider = CloudProvider.NONE

    def is_available(self) -> bool:
        return False

    def generate(self, prompt: str, **kwargs: Any) -> CloudResponse:  # type: ignore[override]
        raise CloudNotConfiguredError("Not configured.")


def _mock_engine(text: str = "local answer", fail: bool = False) -> MagicMock:
    engine = MagicMock()
    if fail:
        engine.generate.side_effect = InferenceError("Simulated local failure.")
    else:
        engine.generate.return_value = _make_local_resp(text)
    return engine


# ──────────────────────────────────────────────────────────────────────────────
# Cloud adapter tests
# ──────────────────────────────────────────────────────────────────────────────

class TestNullCloudAdapter(unittest.TestCase):
    """NullCloudAdapter must be unavailable and raise on generate."""

    def test_01_not_available(self) -> None:
        adapter = NullCloudAdapter()
        self.assertFalse(adapter.is_available())

    def test_02_generate_raises(self) -> None:
        adapter = NullCloudAdapter()
        with self.assertRaises(CloudNotConfiguredError):
            adapter.generate("hello")

    def test_03_provider_is_none(self) -> None:
        self.assertEqual(NullCloudAdapter.provider, CloudProvider.NONE)


class TestOpenAIAdapter(unittest.TestCase):
    """OpenAIAdapter config and availability."""

    def test_04_no_key_is_unavailable(self) -> None:
        with patch.dict("os.environ", {}, clear=False):
            import os
            os.environ.pop("WHIS_OPENAI_API_KEY", None)
            adapter = OpenAIAdapter(api_key=None, base_url="http://localhost")
            self.assertFalse(adapter.is_available())

    def test_05_with_key_is_available(self) -> None:
        adapter = OpenAIAdapter(api_key="sk-test", base_url="http://localhost")
        self.assertTrue(adapter.is_available())

    def test_06_provider_is_openai(self) -> None:
        self.assertEqual(OpenAIAdapter.provider, CloudProvider.OPENAI)

    def test_07_generate_raises_without_key(self) -> None:
        adapter = OpenAIAdapter(api_key=None)
        with self.assertRaises(CloudNotConfiguredError):
            adapter.generate("hello")

    def test_08_generate_raises_on_network_error(self) -> None:
        """Simulate a network error — should raise CloudProviderUnavailableError."""
        import urllib.error
        adapter = OpenAIAdapter(api_key="sk-test", base_url="http://127.0.0.1:19999")
        # Port 19999 is expected to be closed; connection should fail quickly
        with self.assertRaises((CloudAdapterError,)):
            adapter.generate("hello", max_tokens=1)


class TestCustomCloudAdapter(unittest.TestCase):
    """Custom test-double adapter."""

    def test_09_custom_adapter_is_available(self) -> None:
        adapter = _AlwaysAvailableCloudAdapter()
        self.assertTrue(adapter.is_available())

    def test_10_custom_adapter_returns_response(self) -> None:
        adapter = _AlwaysAvailableCloudAdapter(text="test cloud output")
        resp = adapter.generate("test prompt")
        self.assertTrue(resp.success)
        self.assertEqual(resp.text, "test cloud output")


# ──────────────────────────────────────────────────────────────────────────────
# ModelRouter — policy=LOCAL
# ──────────────────────────────────────────────────────────────────────────────

class TestRouterLocalPolicy(unittest.TestCase):
    """Policy=LOCAL: always uses local engine, ignores cloud."""

    def test_11_local_success(self) -> None:
        engine = _mock_engine("hello from local")
        router = ModelRouter(inference_engine=engine, policy=RoutingPolicy.LOCAL)
        resp = router.route("What is Python?")
        self.assertTrue(resp.success)
        self.assertEqual(resp.text, "hello from local")
        self.assertEqual(resp.decision.backend, "local")
        self.assertEqual(resp.decision.policy, RoutingPolicy.LOCAL)
        engine.generate.assert_called_once()

    def test_12_local_fail_raises_router_error(self) -> None:
        engine = _mock_engine(fail=True)
        router = ModelRouter(inference_engine=engine, policy=RoutingPolicy.LOCAL)
        with self.assertRaises(RouterError):
            router.route("A query")

    def test_13_local_policy_ignores_available_cloud(self) -> None:
        engine = _mock_engine("local wins")
        cloud = _AlwaysAvailableCloudAdapter(text="cloud wins")
        router = ModelRouter(inference_engine=engine, cloud_adapter=cloud, policy=RoutingPolicy.LOCAL)
        resp = router.route("test")
        self.assertEqual(resp.decision.backend, "local")
        self.assertEqual(resp.text, "local wins")

    def test_14_empty_prompt_raises_value_error(self) -> None:
        router = ModelRouter()
        with self.assertRaises(ValueError):
            router.route("")

    def test_15_whitespace_prompt_raises_value_error(self) -> None:
        router = ModelRouter()
        with self.assertRaises(ValueError):
            router.route("   ")


# ──────────────────────────────────────────────────────────────────────────────
# ModelRouter — policy=CLOUD
# ──────────────────────────────────────────────────────────────────────────────

class TestRouterCloudPolicy(unittest.TestCase):
    """Policy=CLOUD: always uses cloud, raises if unavailable."""

    def test_16_cloud_success(self) -> None:
        engine = _mock_engine()
        cloud = _AlwaysAvailableCloudAdapter(text="cloud answer here")
        router = ModelRouter(inference_engine=engine, cloud_adapter=cloud, policy=RoutingPolicy.CLOUD)
        resp = router.route("How big is the sun?")
        self.assertTrue(resp.success)
        self.assertEqual(resp.text, "cloud answer here")
        self.assertEqual(resp.decision.backend, "cloud")
        engine.generate.assert_not_called()

    def test_17_cloud_unavailable_raises_router_error(self) -> None:
        router = ModelRouter(
            inference_engine=_mock_engine(),
            cloud_adapter=_UnavailableCloudAdapter(),
            policy=RoutingPolicy.CLOUD,
        )
        with self.assertRaises(RouterError):
            router.route("test")

    def test_18_cloud_adapter_failure_raises_router_error(self) -> None:
        cloud = _AlwaysAvailableCloudAdapter(fail=True)
        router = ModelRouter(
            inference_engine=_mock_engine(),
            cloud_adapter=cloud,
            policy=RoutingPolicy.CLOUD,
        )
        with self.assertRaises(RouterError):
            router.route("Will fail")

    def test_19_null_adapter_cloud_policy_raises(self) -> None:
        router = ModelRouter(policy=RoutingPolicy.CLOUD)
        with self.assertRaises(RouterError):
            router.route("Something")


# ──────────────────────────────────────────────────────────────────────────────
# ModelRouter — policy=AUTO
# ──────────────────────────────────────────────────────────────────────────────

class TestRouterAutoPolicy(unittest.TestCase):
    """Policy=AUTO: prefers local, falls back to cloud."""

    def test_20_auto_local_succeeds_no_cloud_call(self) -> None:
        engine = _mock_engine("local ok")
        cloud = _AlwaysAvailableCloudAdapter()
        router = ModelRouter(inference_engine=engine, cloud_adapter=cloud, policy=RoutingPolicy.AUTO)
        resp = router.route("Simple task")
        self.assertEqual(resp.text, "local ok")
        self.assertEqual(resp.decision.backend, "local")
        self.assertFalse(resp.decision.fallback_used)

    def test_21_auto_local_fails_fallback_to_cloud(self) -> None:
        engine = _mock_engine(fail=True)
        cloud = _AlwaysAvailableCloudAdapter(text="cloud fallback answer")
        router = ModelRouter(inference_engine=engine, cloud_adapter=cloud, policy=RoutingPolicy.AUTO)
        resp = router.route("Complex task")
        self.assertTrue(resp.success)
        self.assertEqual(resp.text, "cloud fallback answer")
        self.assertEqual(resp.decision.backend, "cloud")
        self.assertTrue(resp.decision.fallback_used)

    def test_22_auto_both_fail_raises_router_error(self) -> None:
        engine = _mock_engine(fail=True)
        cloud = _AlwaysAvailableCloudAdapter(fail=True)
        router = ModelRouter(inference_engine=engine, cloud_adapter=cloud, policy=RoutingPolicy.AUTO)
        with self.assertRaises(RouterError):
            router.route("Will fail everywhere")

    def test_23_auto_no_cloud_local_fail_raises(self) -> None:
        engine = _mock_engine(fail=True)
        router = ModelRouter(inference_engine=engine, policy=RoutingPolicy.AUTO)
        with self.assertRaises(RouterError):
            router.route("No cloud configured")

    def test_24_auto_length_heuristic_routes_to_cloud(self) -> None:
        """Long prompts bypass local when cloud is available."""
        engine = _mock_engine("local (should not be called)")
        cloud = _AlwaysAvailableCloudAdapter(text="cloud for long prompt")
        router = ModelRouter(
            inference_engine=engine,
            cloud_adapter=cloud,
            policy=RoutingPolicy.AUTO,
            prefer_local_below_chars=10,
        )
        resp = router.route("A" * 50)  # 50 chars > threshold of 10
        self.assertEqual(resp.decision.backend, "cloud")
        engine.generate.assert_not_called()

    def test_25_auto_short_prompt_stays_local(self) -> None:
        """Short prompts stay local even with threshold set."""
        engine = _mock_engine("short local answer")
        cloud = _AlwaysAvailableCloudAdapter()
        router = ModelRouter(
            inference_engine=engine,
            cloud_adapter=cloud,
            policy=RoutingPolicy.AUTO,
            prefer_local_below_chars=1000,
        )
        resp = router.route("Hi")  # 2 chars < 1000
        self.assertEqual(resp.decision.backend, "local")


# ──────────────────────────────────────────────────────────────────────────────
# ModelRouter — per-request policy override
# ──────────────────────────────────────────────────────────────────────────────

class TestRouterPolicyOverride(unittest.TestCase):
    """Per-request policy overrides instance default."""

    def test_26_per_request_override_to_cloud(self) -> None:
        engine = _mock_engine("local")
        cloud = _AlwaysAvailableCloudAdapter(text="cloud override")
        router = ModelRouter(
            inference_engine=engine,
            cloud_adapter=cloud,
            policy=RoutingPolicy.LOCAL,  # default local
        )
        resp = router.route("test", policy=RoutingPolicy.CLOUD)
        self.assertEqual(resp.decision.backend, "cloud")
        engine.generate.assert_not_called()

    def test_27_per_request_override_to_local(self) -> None:
        engine = _mock_engine("local override")
        cloud = _AlwaysAvailableCloudAdapter()
        router = ModelRouter(
            inference_engine=engine,
            cloud_adapter=cloud,
            policy=RoutingPolicy.CLOUD,  # default cloud
        )
        resp = router.route("test", policy=RoutingPolicy.LOCAL)
        self.assertEqual(resp.decision.backend, "local")

    def test_28_set_policy_changes_default(self) -> None:
        router = ModelRouter()
        self.assertEqual(router.policy, RoutingPolicy.LOCAL)
        router.set_policy(RoutingPolicy.AUTO)
        self.assertEqual(router.policy, RoutingPolicy.AUTO)


# ──────────────────────────────────────────────────────────────────────────────
# ModelRouter — cloud_available helper
# ──────────────────────────────────────────────────────────────────────────────

class TestRouterCloudAvailability(unittest.TestCase):

    def test_29_cloud_available_false_by_default(self) -> None:
        router = ModelRouter()
        self.assertFalse(router.cloud_available())

    def test_30_cloud_available_true_with_adapter(self) -> None:
        router = ModelRouter(cloud_adapter=_AlwaysAvailableCloudAdapter())
        self.assertTrue(router.cloud_available())

    def test_31_cloud_available_false_with_unavailable_adapter(self) -> None:
        router = ModelRouter(cloud_adapter=_UnavailableCloudAdapter())
        self.assertFalse(router.cloud_available())


class TestRoutingModesAndCapabilities(unittest.TestCase):
    def test_strict_manual_never_falls_back(self) -> None:
        engine = _mock_engine(fail=True)
        router = ModelRouter(inference_engine=engine)
        with self.assertRaises(RouterError) as ctx:
            router.route(
                "Hello",
                model_id="lfm2.5-230m",
                strict_manual=True,
            )
        self.assertIn("does not fall back", str(ctx.exception).lower())
        self.assertEqual(engine.generate.call_count, 1)
        self.assertEqual(
            engine.generate.call_args.kwargs["model_id"],
            "lfm2.5-230m",
        )
    def test_quality_failure_reasons_are_observable(self) -> None:
        from app.ai.router import quality_failure_reason
        self.assertEqual(quality_failure_reason(""), "empty_output")
        self.assertEqual(
            quality_failure_reason("<think> hidden reasoning"),
            "leaked_reasoning",
        )
        self.assertEqual(
            quality_failure_reason("same " * 20),
            "repetitive_output",
        )

    def test_normal_response_does_not_escalate(self) -> None:
        from app.ai.router import quality_failure_reason
        self.assertIsNone(
            quality_failure_reason(
                "A process is an independent program instance that has its own memory and resources."
            )
        )

    def test_fallback_chain_has_no_duplicates_or_primary_retry(self) -> None:
        engine = _mock_engine(fail=True)
        router = ModelRouter(inference_engine=engine, policy=RoutingPolicy.LOCAL)
        try:
            router.route("Hello", model_id="lfm2.5-230m")
        except RouterError:
            pass
        attempted = [
            call.kwargs["model_id"]
            for call in engine.generate.call_args_list
        ]
        self.assertEqual(len(attempted), len(set(attempted)))
        self.assertNotEqual(attempted[0], attempted[-1] if len(attempted) == 1 else attempted[1])

    def test_educational_questions_are_not_engineering_tasks(self) -> None:
        from app.ai.router import classify_request
        for prompt in (
            "What is authentication?",
            "Explain authentication in Python.",
            "What is multiprocessing?",
            "Explain inheritance in Python.",
        ):
            with self.subTest(prompt=prompt):
                self.assertNotEqual(
                    classify_request(prompt)["level"],
                    "specialized",
                )

    def test_workspace_analysis_and_modification_dispatch_to_engineering(self) -> None:
        from app.ai.router import classify_request
        self.assertEqual(
            classify_request("Analyze this workspace and identify its modules")["level"],
            "specialized",
        )
        self.assertEqual(
            classify_request("Fix the authentication module")["level"],
            "specialized",
        )

    def test_primary_brain_tier_routing(self) -> None:
        engine = _mock_engine()
        router = ModelRouter(inference_engine=engine, policy=RoutingPolicy.LOCAL)

        for prompt in ("Hi", "Good morning", "Thank you"):
            engine.reset_mock()
            response = router.route(prompt)
            self.assertEqual(engine.generate.call_args.kwargs["model_id"], "lfm2.5-230m")

        router.route("Define recursion")
        self.assertEqual(engine.generate.call_args.kwargs["model_id"], "lfm2.5-350m")

        router.route("Explain the difference between multiprocessing and multithreading")
        self.assertEqual(engine.generate.call_args.kwargs["model_id"], "qwen3-0.6b")

    def test_explicit_model_override_is_preserved(self) -> None:
        engine = _mock_engine()
        router = ModelRouter(inference_engine=engine, policy=RoutingPolicy.LOCAL)
        router.route("Hi", model_id="qwen3-coder-30b")
        self.assertEqual(engine.generate.call_args.kwargs["model_id"], "qwen3-coder-30b")

    def test_auto_routes_simple_questions_to_lfm_without_changing_capability_map(self) -> None:
        for prompt in (
            "What is 2+2? Answer with only the final answer.",
            "Hello!",
            "What is the capital of France?",
            "Say hello",
        ):
            with self.subTest(prompt=prompt):
                engine = _mock_engine()
                router = ModelRouter(inference_engine=engine, policy=RoutingPolicy.AUTO)

                router.route(prompt, capability="chat")

                expected = "lfm2.5-230m" if prompt in ("Hello!", "Say hello") else "lfm2.5-350m"
                self.assertEqual(
                    engine.generate.call_args.kwargs["model_id"],
                    expected,
                )
                config = engine.generate.call_args.kwargs.get("config")
                self.assertIsNotNone(config)
                self.assertEqual(
                    config.max_new_tokens,
                    128 if expected == "lfm2.5-230m" else 256,
                )
                self.assertFalse(config.reasoning)
                self.assertEqual(config.reasoning_budget, 0)

        self.assertEqual(resolve_capability("chat")[0], "lfm2.5-230m")

    def test_auto_keeps_complex_requests_on_qwen(self) -> None:
        engine = _mock_engine()
        router = ModelRouter(inference_engine=engine, policy=RoutingPolicy.AUTO)

        router.route(
            "Explain how a distributed database handles partitions and recovery.",
            capability="chat",
        )

        self.assertEqual(engine.generate.call_args.kwargs["model_id"], "qwen3.5-4b")
        config = engine.generate.call_args.kwargs["config"]
        self.assertEqual(config.max_new_tokens, 384)
        self.assertFalse(config.reasoning)
        self.assertEqual(config.reasoning_budget, 0)

    def test_capability_mapping_selects_expected_local_models(self) -> None:
        expected = {
            "chat": "lfm2.5-230m",
            "conversation": "lfm2.5-230m",
            "fast_reasoning": "lfm2.5-thinking-1.2b",
            "code": "qwen3-coder-30b",
            "coding": "qwen3-coder-30b",
            "vision": "qwen3-vl-4b",
            "ocr": "glm-ocr",
            "complex_reasoning": "qwen3.5-4b",
        }
        for capability, model_id in expected.items():
            with self.subTest(capability=capability):
                self.assertEqual(resolve_capability(capability)[0], model_id)
                engine = _mock_engine()
                router = ModelRouter(inference_engine=engine)
                response = router.route(
                    "test", capability=capability, policy=RoutingPolicy.PRIVATE
                )
                self.assertEqual(engine.generate.call_args.kwargs["model_id"], model_id)
                self.assertEqual(response.decision.backend, "local")

    def test_private_and_fast_are_local_and_complex_reasoning_prefers_cloud(self) -> None:
        private_cloud = MagicMock(spec=CloudAdapter)
        private_cloud.is_available.return_value = True
        private_engine = _mock_engine()
        private_router = ModelRouter(
            inference_engine=private_engine,
            cloud_adapter=private_cloud,
        )

        private_response = private_router.route(
            "private", capability="complex_reasoning", policy=RoutingPolicy.PRIVATE
        )
        self.assertEqual(private_response.decision.backend, "local")
        self.assertEqual(private_response.decision.policy, RoutingPolicy.PRIVATE)
        self.assertEqual(private_engine.generate.call_args.kwargs["model_id"], "qwen3.5-4b")
        private_cloud.is_available.assert_not_called()
        private_cloud.generate.assert_not_called()

        engine = _mock_engine()
        cloud = _AlwaysAvailableCloudAdapter(text="cloud reasoning")
        router = ModelRouter(inference_engine=engine, cloud_adapter=cloud)
        fast_response = router.route("quick", policy=RoutingPolicy.FAST)
        self.assertEqual(fast_response.decision.policy, RoutingPolicy.FAST)
        self.assertEqual(engine.generate.call_args.kwargs["model_id"], "lfm2.5-230m")
        self.assertEqual(engine.generate.call_count, 1)

        agent_response = router.ask_agent("reason", capability="complex_reasoning")
        self.assertEqual(agent_response.decision.backend, "cloud")
        self.assertEqual(agent_response.decision.policy, RoutingPolicy.AGENT)
        auto_response = router.route(
            "reason", capability="complex_reasoning", policy=RoutingPolicy.AUTO
        )
        self.assertEqual(auto_response.decision.backend, "cloud")
        self.assertEqual(auto_response.decision.policy, RoutingPolicy.AUTO)

    def test_best_prefers_cloud_and_falls_back_to_local(self) -> None:
        cloud = _AlwaysAvailableCloudAdapter(text="best cloud answer")
        router = ModelRouter(inference_engine=_mock_engine(), cloud_adapter=cloud)
        cloud_response = router.route("best", policy=RoutingPolicy.BEST)
        self.assertEqual(cloud_response.decision.backend, "cloud")
        self.assertEqual(cloud_response.decision.policy, RoutingPolicy.BEST)

        local_router = ModelRouter(
            inference_engine=_mock_engine("local fallback"),
            cloud_adapter=_UnavailableCloudAdapter(),
        )
        local_response = local_router.route(
            "best", capability="conversation", policy=RoutingPolicy.BEST
        )
        self.assertEqual(local_response.decision.backend, "local")
        self.assertEqual(
            local_router.engine.generate.call_args.kwargs["model_id"],
            "lfm2.5-230m",
        )

    def test_agent_complex_reasoning_falls_back_locally_on_cloud_failure(self) -> None:
        engine = _mock_engine("local fallback")
        router = ModelRouter(
            inference_engine=engine,
            cloud_adapter=_AlwaysAvailableCloudAdapter(fail=True),
        )
        response = router.ask_agent("reason", capability="complex_reasoning")
        self.assertEqual(response.decision.backend, "local")
        self.assertEqual(engine.generate.call_args.kwargs["model_id"], "qwen3.5-4b")


# ──────────────────────────────────────────────────────────────────────────────
# RouterResponse / RouteDecision structure
# ──────────────────────────────────────────────────────────────────────────────

class TestRouterResponseStructure(unittest.TestCase):

    def test_32_router_response_has_text_str(self) -> None:
        engine = _mock_engine("answer text")
        router = ModelRouter(inference_engine=engine)
        resp = router.route("q")
        self.assertEqual(str(resp), "answer text")

    def test_33_route_decision_fields(self) -> None:
        engine = _mock_engine("ok")
        router = ModelRouter(inference_engine=engine, policy=RoutingPolicy.LOCAL)
        resp = router.route("q")
        d = resp.decision
        self.assertIsInstance(d, RouteDecision)
        self.assertIn(d.backend, ("local", "cloud"))
        self.assertIsInstance(d.reason, str)
        self.assertGreater(len(d.reason), 0)

    def test_34_local_response_attached(self) -> None:
        engine = _mock_engine("local resp")
        router = ModelRouter(inference_engine=engine)
        resp = router.route("q")
        self.assertIsNotNone(resp.local_response)
        self.assertIsNone(resp.cloud_response)

    def test_35_cloud_response_attached(self) -> None:
        cloud = _AlwaysAvailableCloudAdapter(text="cloud resp")
        router = ModelRouter(
            inference_engine=_mock_engine(),
            cloud_adapter=cloud,
            policy=RoutingPolicy.CLOUD,
        )
        resp = router.route("q")
        self.assertIsNotNone(resp.cloud_response)
        self.assertIsNone(resp.local_response)

    def test_36_elapsed_seconds_positive(self) -> None:
        engine = _mock_engine("fast")
        router = ModelRouter(inference_engine=engine)
        resp = router.route("q")
        self.assertGreaterEqual(resp.elapsed_seconds, 0.0)


# ──────────────────────────────────────────────────────────────────────────────
# CloudResponse structure
# ──────────────────────────────────────────────────────────────────────────────

class TestCloudResponseStructure(unittest.TestCase):

    def test_37_cloud_response_str(self) -> None:
        resp = CloudResponse(
            text="hello cloud",
            provider=CloudProvider.OPENAI,
            model_id="gpt-4o",
            success=True,
            elapsed_seconds=0.5,
        )
        self.assertEqual(str(resp), "hello cloud")

    def test_38_cloud_response_token_counts_default_zero(self) -> None:
        resp = CloudResponse(
            text="x",
            provider=CloudProvider.CUSTOM,
            model_id="m",
            success=True,
            elapsed_seconds=0.1,
        )
        self.assertEqual(resp.prompt_tokens, 0)
        self.assertEqual(resp.completion_tokens, 0)
