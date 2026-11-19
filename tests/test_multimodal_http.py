"""Focused unit tests for Phase 4.1 Step 2: Multimodal Vision & OCR HTTP Integration.

Tests cover:
1. Base64 image data URI encoding (`encode_image_to_data_uri`).
2. Multimodal message dictionary construction (`build_multimodal_user_message`).
3. Non-existent image file error handling in encoding.
4. HttpModelClient sending multimodal payload with structured content.
5. VisionEngine.understand_image CLI default behavior preserved.
6. VisionEngine.understand_image with use_server=True routes to HttpModelClient (role='vision').
7. VisionEngine.understand_image failure handling with use_server=True (no silent fallback).
8. OCREngine.extract_text CLI default behavior preserved.
9. OCREngine.extract_text with use_server=True routes to HttpModelClient (role='ocr').
10. OCREngine.extract_text failure handling with use_server=True (no silent fallback).
11. VisionEngine.extract_text forwards use_server and parameters to OCREngine.
"""

from __future__ import annotations

import os
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from app.ai.http_client import (
    HttpChatResponse,
    HttpClientConnectionError,
    HttpModelClient,
    build_multimodal_user_message,
    encode_image_to_data_uri,
)
from app.ai.runtime import GenerationConfig, InferenceResult
from app.models.ocr import GLM_OCR_MODEL_ID, OCREngine
from app.vision import VisionEngine
from app.vision.image import ImageResult, understand_image, validate_image


def _create_minimal_bmp(path: str, width: int = 4, height: int = 4) -> None:
    """Create a minimal valid 24-bit BMP image for testing."""
    row_bytes = ((width * 24 + 31) // 32) * 4
    image_size = row_bytes * height
    bmi_size = 40
    pixel_offset = 14 + bmi_size
    file_size = pixel_offset + image_size

    bmp_header = struct.pack("<2sIHHI", b"BM", file_size, 0, 0, pixel_offset)
    bmi = struct.pack(
        "<IiiHHIIIIII",
        bmi_size, width, -height, 1, 24, 0, image_size, 0, 0, 0, 0,
    )
    pixel_data = bytes(image_size)

    with open(path, "wb") as f:
        f.write(bmp_header)
        f.write(bmi)
        f.write(pixel_data)


class TestMultimodalHelpers(unittest.TestCase):
    """Tests for image encoding and multimodal payload helper functions."""

    def setUp(self):
        self.tmp = tempfile.NamedTemporaryFile(suffix=".bmp", delete=False)
        self.tmp.close()
        _create_minimal_bmp(self.tmp.name)

    def tearDown(self):
        if os.path.exists(self.tmp.name):
            os.unlink(self.tmp.name)

    def test_encode_image_to_data_uri_valid(self):
        """Image encodes into a valid data URI format."""
        data_uri = encode_image_to_data_uri(self.tmp.name)
        self.assertTrue(data_uri.startswith("data:image/bmp;base64,"))
        self.assertTrue(len(data_uri) > 30)

    def test_encode_image_missing_file_raises(self):
        """Non-existent image file raises FileNotFoundError."""
        with self.assertRaises(FileNotFoundError):
            encode_image_to_data_uri("nonexistent_image_12345.png")

    def test_build_multimodal_user_message_structure(self):
        """Constructs an OpenAI-compatible multimodal content list."""
        msg = build_multimodal_user_message("What is this?", self.tmp.name)
        self.assertEqual(msg["role"], "user")
        content = msg["content"]
        self.assertIsInstance(content, list)
        self.assertEqual(len(content), 2)
        self.assertEqual(content[0], {"type": "text", "text": "What is this?"})
        self.assertEqual(content[1]["type"], "image_url")
        self.assertTrue(content[1]["image_url"]["url"].startswith("data:image/bmp;base64,"))


class TestVisionEngineServerIntegration(unittest.TestCase):
    """Tests for VisionEngine using persistent server mode."""

    def setUp(self):
        self.tmp = tempfile.NamedTemporaryFile(suffix=".bmp", delete=False)
        self.tmp.close()
        _create_minimal_bmp(self.tmp.name)
        self.engine = VisionEngine()

    def tearDown(self):
        if os.path.exists(self.tmp.name):
            os.unlink(self.tmp.name)

    def test_understand_image_default_cli_mode(self):
        """Default use_server=False uses RuntimeAdapter CLI."""
        mock_runtime = MagicMock()
        mock_runtime.generate.return_value = InferenceResult(
            text="CLI detected a blue square",
            model_id="qwen3-vl-4b",
            success=True,
            elapsed_seconds=0.5,
        )
        mock_registry = MagicMock()

        res = self.engine.understand_image(
            image_path=self.tmp.name,
            prompt="Describe this",
            runtime_adapter=mock_runtime,
            model_registry=mock_registry,
            use_server=False,
        )

        self.assertTrue(res.success)
        self.assertEqual(res.text, "CLI detected a blue square")
        mock_runtime.generate.assert_called_once()

    def test_understand_image_server_mode_routes_to_http_client(self):
        """When use_server=True, delegates to HttpModelClient with model_role='vision'."""
        mock_client = MagicMock()
        mock_client.chat_completion.return_value = HttpChatResponse(
            text="Server detected a blue square",
            model_role="vision",
            endpoint="http://127.0.0.1:9934/v1/chat/completions",
            success=True,
            elapsed_seconds=0.3,
        )

        res = self.engine.understand_image(
            image_path=self.tmp.name,
            prompt="Describe this",
            use_server=True,
            http_client=mock_client,
        )

        self.assertTrue(res.success)
        self.assertEqual(res.text, "Server detected a blue square")
        self.assertEqual(res.model_id, "qwen3-vl-4b")
        mock_client.chat_completion.assert_called_once()

        call_kwargs = mock_client.chat_completion.call_args[1]
        self.assertEqual(call_kwargs["model_role"], "vision")
        messages = call_kwargs["messages"]
        self.assertEqual(len(messages), 1)
        self.assertEqual(messages[0]["content"][0]["text"], "Describe this")

    def test_understand_image_server_mode_failure_no_cli_fallback(self):
        """Server failure returns ImageResult(success=False) with error message without CLI fallback."""
        mock_client = MagicMock()
        mock_client.chat_completion.side_effect = HttpClientConnectionError("Connection refused", model_role="vision")
        mock_runtime = MagicMock()

        res = self.engine.understand_image(
            image_path=self.tmp.name,
            prompt="Describe this",
            runtime_adapter=mock_runtime,
            use_server=True,
            http_client=mock_client,
        )

        self.assertFalse(res.success)
        self.assertIn("Vision server inference failed", res.error)
        mock_runtime.generate.assert_not_called()


class TestOCREngineServerIntegration(unittest.TestCase):
    """Tests for OCREngine using persistent server mode."""

    def setUp(self):
        self.tmp = tempfile.NamedTemporaryFile(suffix=".bmp", delete=False)
        self.tmp.close()
        _create_minimal_bmp(self.tmp.name)
        self.ocr = OCREngine()

    def tearDown(self):
        if os.path.exists(self.tmp.name):
            os.unlink(self.tmp.name)

    def test_extract_text_default_cli_mode(self):
        """Default use_server=False uses RuntimeAdapter CLI."""
        mock_runtime = MagicMock()
        mock_runtime.generate.return_value = InferenceResult(
            text="CLI OCR TEXT",
            model_id="glm-ocr",
            success=True,
            elapsed_seconds=0.2,
        )
        mock_registry = MagicMock()

        ocr = OCREngine(runtime_adapter=mock_runtime, model_registry=mock_registry)
        res = ocr.extract_text(self.tmp.name, engine="glm", use_server=False)

        self.assertTrue(res.success)
        self.assertEqual(res.text, "CLI OCR TEXT")
        mock_runtime.generate.assert_called_once()

    def test_extract_text_server_mode_routes_to_http_client(self):
        """When use_server=True, routes to HttpModelClient with model_role='ocr'."""
        mock_client = MagicMock()
        mock_client.chat_completion.return_value = HttpChatResponse(
            text="EXTRACTED OCR TEXT VIA SERVER",
            model_role="ocr",
            endpoint="http://127.0.0.1:9935/v1/chat/completions",
            success=True,
            elapsed_seconds=0.15,
        )

        ocr = OCREngine(http_client=mock_client)
        res = ocr.extract_text(self.tmp.name, use_server=True)

        self.assertTrue(res.success)
        self.assertEqual(res.text, "EXTRACTED OCR TEXT VIA SERVER")
        self.assertEqual(res.model_id, GLM_OCR_MODEL_ID)
        mock_client.chat_completion.assert_called_once()

        call_kwargs = mock_client.chat_completion.call_args[1]
        self.assertEqual(call_kwargs["model_role"], "ocr")

    def test_extract_text_server_mode_failure_no_cli_fallback(self):
        """Server failure returns ImageResult(success=False) with error message without CLI fallback."""
        mock_client = MagicMock()
        mock_client.chat_completion.side_effect = HttpClientConnectionError("Connection refused", model_role="ocr")
        mock_runtime = MagicMock()

        ocr = OCREngine(runtime_adapter=mock_runtime, http_client=mock_client)
        res = ocr.extract_text(self.tmp.name, use_server=True)

        self.assertFalse(res.success)
        self.assertIn("OCR server inference failed", res.error)
        mock_runtime.generate.assert_not_called()

    def test_vision_engine_extract_text_forwards_use_server(self):
        """VisionEngine.extract_text passes use_server to OCREngine."""
        mock_client = MagicMock()
        mock_client.chat_completion.return_value = HttpChatResponse(
            text="PASSTHROUGH TEXT",
            model_role="ocr",
            endpoint="http://127.0.0.1:9935/v1/chat/completions",
            success=True,
            elapsed_seconds=0.1,
        )

        vision = VisionEngine()
        res = vision.extract_text(
            image_path=self.tmp.name,
            use_server=True,
            http_client=mock_client,
        )

        self.assertTrue(res.success)
        self.assertEqual(res.text, "PASSTHROUGH TEXT")
        mock_client.chat_completion.assert_called_once()


if __name__ == "__main__":
    unittest.main(verbosity=2)
