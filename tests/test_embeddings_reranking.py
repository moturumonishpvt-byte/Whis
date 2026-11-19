"""Unit tests for HttpEmbeddingProvider and HttpRerankerClient.

All network calls are mocked — no real server required.
"""

import io
import json
import unittest
from unittest.mock import MagicMock, patch

from app.memory.embeddings import HttpEmbeddingProvider
from app.memory.exceptions import EmbeddingError
from app.memory.reranker import (
    HttpRerankerClient,
    RerankResponse,
    RerankResult,
    RerankerError,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_mock_server_adapter(endpoint: str = "http://127.0.0.1:9933/v1/embeddings") -> MagicMock:
    adapter = MagicMock()
    adapter.request.return_value = endpoint
    return adapter


def _make_reranker_adapter(endpoint: str = "http://127.0.0.1:9932/v1/rerank") -> MagicMock:
    adapter = MagicMock()
    adapter.request.return_value = endpoint
    return adapter


def _make_http_response(payload: dict) -> MagicMock:
    """Create a context-manager mock that returns JSON bytes."""
    body = json.dumps(payload).encode("utf-8")
    resp = MagicMock()
    resp.read.return_value = body
    resp.__enter__ = lambda s: s
    resp.__exit__ = MagicMock(return_value=False)
    return resp


# ---------------------------------------------------------------------------
# HttpEmbeddingProvider Tests
# ---------------------------------------------------------------------------

class TestHttpEmbeddingProviderEmbed(unittest.TestCase):
    """Test 1: embed() with mocked urlopen → valid embedding list returned."""

    def test_embed_returns_valid_vector(self):
        adapter = _make_mock_server_adapter()
        provider = HttpEmbeddingProvider(server_adapter=adapter)

        payload = {
            "object": "list",
            "data": [
                {"index": 0, "object": "embedding", "embedding": [0.1, 0.2, 0.3]},
            ],
        }
        mock_resp = _make_http_response(payload)

        with patch("urllib.request.urlopen", return_value=mock_resp):
            result = provider.embed("Hello WHIS")

        self.assertEqual(result, [0.1, 0.2, 0.3])


class TestHttpEmbeddingProviderEmbedBatch(unittest.TestCase):
    """Test 2: embed_batch() with multi-item response → sorted by index."""

    def test_embed_batch_sorted_by_index(self):
        adapter = _make_mock_server_adapter()
        provider = HttpEmbeddingProvider(server_adapter=adapter)

        # Deliberately reversed order in the response
        payload = {
            "data": [
                {"index": 1, "embedding": [0.4, 0.5]},
                {"index": 0, "embedding": [0.1, 0.2]},
            ]
        }
        mock_resp = _make_http_response(payload)

        with patch("urllib.request.urlopen", return_value=mock_resp):
            results = provider.embed_batch(["first text", "second text"])

        self.assertEqual(len(results), 2)
        # index 0 must come first
        self.assertEqual(results[0], [0.1, 0.2])
        self.assertEqual(results[1], [0.4, 0.5])


class TestHttpEmbeddingProviderEmptyText(unittest.TestCase):
    """Test 3: Empty text raises EmbeddingError."""

    def test_empty_string_raises(self):
        provider = HttpEmbeddingProvider(server_adapter=MagicMock())
        with self.assertRaises(EmbeddingError):
            provider.embed("")

    def test_whitespace_only_raises(self):
        provider = HttpEmbeddingProvider(server_adapter=MagicMock())
        with self.assertRaises(EmbeddingError):
            provider.embed("   ")


class TestHttpEmbeddingProviderHTTPError(unittest.TestCase):
    """Test 4: HTTP error from embedding server raises EmbeddingError."""

    def test_http_error_raises_embedding_error(self):
        import urllib.error

        adapter = _make_mock_server_adapter()
        provider = HttpEmbeddingProvider(server_adapter=adapter)

        http_err = urllib.error.HTTPError(
            url="http://127.0.0.1:9933/v1/embeddings",
            code=500,
            msg="Internal Server Error",
            hdrs=None,
            fp=io.BytesIO(b"server error body"),
        )

        with patch("urllib.request.urlopen", side_effect=http_err):
            with self.assertRaises(EmbeddingError) as ctx:
                provider.embed("test text")

        self.assertIn("500", str(ctx.exception))


class TestHttpEmbeddingProviderMalformedJSON(unittest.TestCase):
    """Test 5: Malformed JSON response raises EmbeddingError."""

    def test_malformed_json_raises(self):
        adapter = _make_mock_server_adapter()
        provider = HttpEmbeddingProvider(server_adapter=adapter)

        bad_resp = MagicMock()
        bad_resp.read.return_value = b"not valid json {{{"
        bad_resp.__enter__ = lambda s: s
        bad_resp.__exit__ = MagicMock(return_value=False)

        with patch("urllib.request.urlopen", return_value=bad_resp):
            with self.assertRaises(EmbeddingError) as ctx:
                provider.embed("test text")

        self.assertIn("Malformed JSON", str(ctx.exception))


class TestHttpEmbeddingProviderMissingData(unittest.TestCase):
    """Test 6: Missing 'data' list in response raises EmbeddingError."""

    def test_missing_data_key_raises(self):
        adapter = _make_mock_server_adapter()
        provider = HttpEmbeddingProvider(server_adapter=adapter)

        payload = {"object": "list"}  # no 'data' key
        mock_resp = _make_http_response(payload)

        with patch("urllib.request.urlopen", return_value=mock_resp):
            with self.assertRaises(EmbeddingError) as ctx:
                provider.embed("test text")

        self.assertIn("data", str(ctx.exception))

    def test_empty_data_list_raises(self):
        adapter = _make_mock_server_adapter()
        provider = HttpEmbeddingProvider(server_adapter=adapter)

        payload = {"data": []}  # empty list → falsy
        mock_resp = _make_http_response(payload)

        with patch("urllib.request.urlopen", return_value=mock_resp):
            with self.assertRaises(EmbeddingError):
                provider.embed("test text")


# ---------------------------------------------------------------------------
# HttpRerankerClient Tests
# ---------------------------------------------------------------------------

class TestHttpRerankerClientRerank(unittest.TestCase):
    """Test 7: rerank() with mocked urlopen → RerankResponse with sorted results."""

    def test_rerank_returns_sorted_response(self):
        adapter = _make_reranker_adapter()
        client = HttpRerankerClient(server_adapter=adapter)

        payload = {
            "model": "reranker",
            "results": [
                {"index": 0, "relevance_score": 0.12, "document": {"text": "Python is a language"}},
                {"index": 1, "relevance_score": 0.95, "document": {"text": "WHIS is an AI"}},
            ],
        }
        mock_resp = _make_http_response(payload)

        with patch("urllib.request.urlopen", return_value=mock_resp):
            response = client.rerank("WHIS assistant", ["Python is a language", "WHIS is an AI"])

        self.assertIsInstance(response, RerankResponse)
        self.assertEqual(len(response.results), 2)
        # Must be sorted descending by relevance_score
        self.assertGreater(response.results[0].relevance_score, response.results[1].relevance_score)
        self.assertAlmostEqual(response.results[0].relevance_score, 0.95)


class TestHttpRerankerClientEmptyQuery(unittest.TestCase):
    """Test 8: Empty query raises RerankerError."""

    def test_empty_query_raises(self):
        client = HttpRerankerClient(server_adapter=MagicMock())
        with self.assertRaises(RerankerError):
            client.rerank("", ["document one"])

    def test_whitespace_query_raises(self):
        client = HttpRerankerClient(server_adapter=MagicMock())
        with self.assertRaises(RerankerError):
            client.rerank("   ", ["document one"])


class TestHttpRerankerClientEmptyDocuments(unittest.TestCase):
    """Test 9: Empty documents list raises RerankerError."""

    def test_empty_documents_raises(self):
        client = HttpRerankerClient(server_adapter=MagicMock())
        with self.assertRaises(RerankerError):
            client.rerank("some query", [])


class TestHttpRerankerClientHTTPError(unittest.TestCase):
    """Test 10: HTTP error raises RerankerError."""

    def test_http_error_raises_reranker_error(self):
        import urllib.error

        adapter = _make_reranker_adapter()
        client = HttpRerankerClient(server_adapter=adapter)

        http_err = urllib.error.HTTPError(
            url="http://127.0.0.1:9932/v1/rerank",
            code=503,
            msg="Service Unavailable",
            hdrs=None,
            fp=io.BytesIO(b"service unavailable"),
        )

        with patch("urllib.request.urlopen", side_effect=http_err):
            with self.assertRaises(RerankerError) as ctx:
                client.rerank("test query", ["doc1", "doc2"])

        self.assertIn("503", str(ctx.exception))


class TestHttpRerankerClientTopN(unittest.TestCase):
    """Test 11: top_n parameter limits results."""

    def test_top_n_limits_results(self):
        adapter = _make_reranker_adapter()
        client = HttpRerankerClient(server_adapter=adapter)

        # Server already returns limited results (plumbing test)
        payload = {
            "model": "reranker",
            "results": [
                {"index": 0, "relevance_score": 0.9, "document": {"text": "doc A"}},
                {"index": 1, "relevance_score": 0.7, "document": {"text": "doc B"}},
            ],
        }
        mock_resp = _make_http_response(payload)

        with patch("urllib.request.urlopen", return_value=mock_resp) as mock_urlopen:
            response = client.rerank("query", ["doc A", "doc B", "doc C"], top_n=2)

        # Verify top_n was sent in the request payload
        call_args = mock_urlopen.call_args
        req_obj = call_args[0][0]
        sent_data = json.loads(req_obj.data.decode("utf-8"))
        self.assertEqual(sent_data.get("top_n"), 2)

        # Verify response has at most 2 results
        self.assertLessEqual(len(response.results), 2)


class TestHttpRerankerClientSortedDescending(unittest.TestCase):
    """Test 12: Results sorted descending by relevance_score."""

    def test_results_sorted_descending(self):
        adapter = _make_reranker_adapter()
        client = HttpRerankerClient(server_adapter=adapter)

        # Return results in ascending order (server may do this)
        payload = {
            "model": "reranker",
            "results": [
                {"index": 2, "relevance_score": 0.1, "document": {"text": "low"}},
                {"index": 0, "relevance_score": 0.9, "document": {"text": "high"}},
                {"index": 1, "relevance_score": 0.5, "document": {"text": "mid"}},
            ],
        }
        mock_resp = _make_http_response(payload)

        with patch("urllib.request.urlopen", return_value=mock_resp):
            response = client.rerank("query", ["high", "mid", "low"])

        scores = [r.relevance_score for r in response.results]
        self.assertEqual(scores, sorted(scores, reverse=True))


class TestHttpRerankerClientMissingResults(unittest.TestCase):
    """Test 13: Missing 'results' in response raises RerankerError."""

    def test_missing_results_key_raises(self):
        adapter = _make_reranker_adapter()
        client = HttpRerankerClient(server_adapter=adapter)

        payload = {"model": "reranker"}  # no 'results'
        mock_resp = _make_http_response(payload)

        with patch("urllib.request.urlopen", return_value=mock_resp):
            with self.assertRaises(RerankerError) as ctx:
                client.rerank("query", ["doc1"])

        self.assertIn("results", str(ctx.exception))

    def test_non_list_results_raises(self):
        adapter = _make_reranker_adapter()
        client = HttpRerankerClient(server_adapter=adapter)

        payload = {"results": "not a list"}
        mock_resp = _make_http_response(payload)

        with patch("urllib.request.urlopen", return_value=mock_resp):
            with self.assertRaises(RerankerError):
                client.rerank("query", ["doc1"])


if __name__ == "__main__":
    unittest.main()
