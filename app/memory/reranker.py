"""HTTP Reranker Client for WHIS memory and retrieval subsystem.

Enables reranking of query-document candidates using persistent llama-server
instances through ModelManagerServerAdapter (role 'reranker', e.g. BGE-Reranker-v2-M3).

Conforms to standard llama-server /v1/rerank schema:
Request:
    {
        "model": "reranker",
        "query": "search query",
        "documents": ["doc 1", "doc 2", ...],
        "top_n": 5
    }
Response:
    {
        "model": "reranker",
        "results": [
            {"index": 1, "relevance_score": 0.95, "document": {"text": "..."}},
            {"index": 0, "relevance_score": 0.12, "document": {"text": "..."}}
        ]
    }
"""

from __future__ import annotations

import json
import logging
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Union

from app.core.exceptions import WHISError

logger = logging.getLogger(__name__)

DEFAULT_RERANK_TIMEOUT = 60.0


class RerankerError(WHISError):
    """Base exception for reranking client errors."""


@dataclass(frozen=True)
class RerankResult:
    """Individual ranked document result with relevance score."""

    index: int
    relevance_score: float
    document: str


@dataclass(frozen=True)
class RerankResponse:
    """Full structured response from a rerank query."""

    results: List[RerankResult]
    model_role: str
    endpoint: str
    elapsed_seconds: float


class HttpRerankerClient:
    """Client for querying persistent llama-server reranking endpoints (/v1/rerank)."""

    def __init__(
        self,
        server_adapter: Optional[Any] = None,
        model_role: str = "reranker",
        timeout: float = DEFAULT_RERANK_TIMEOUT,
    ) -> None:
        if server_adapter is not None:
            self.server_adapter = server_adapter
        else:
            from app.ai.server_adapter import ModelManagerServerAdapter
            self.server_adapter = ModelManagerServerAdapter.get_instance()

        self.model_role = model_role
        self.timeout = timeout

    def _resolve_endpoint(self) -> str:
        """Resolve endpoint from ModelManagerServerAdapter."""
        try:
            return self.server_adapter.request(self.model_role, startup_timeout=self.timeout)
        except Exception as exc:
            raise RerankerError(
                f"Cannot acquire HTTP server endpoint for reranker role '{self.model_role}': {exc}"
            ) from exc

    def rerank(
        self,
        query: str,
        documents: List[str],
        top_n: Optional[int] = None,
    ) -> RerankResponse:
        """Score and rerank documents based on relevance to query.

        Args:
            query: The search query.
            documents: List of document text candidates.
            top_n: Optional number of top results to return.

        Returns:
            RerankResponse containing sorted list of RerankResult objects.

        Raises:
            RerankerError: On empty query, empty documents, network errors, or malformed responses.
        """
        if not query or not str(query).strip():
            raise RerankerError("Query cannot be empty for reranking.")

        if not documents:
            raise RerankerError("Document list cannot be empty for reranking.")

        endpoint = self._resolve_endpoint()
        t_start = time.monotonic()

        payload: Dict[str, Any] = {
            "model": self.model_role,
            "query": query.strip(),
            "documents": [str(d) for d in documents],
        }
        if top_n is not None and top_n > 0:
            payload["top_n"] = int(top_n)

        json_bytes = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            endpoint,
            data=json_bytes,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")
            except Exception:
                pass
            raise RerankerError(
                f"HTTP {exc.code} from reranker server for role '{self.model_role}': {err_body or exc.reason}"
            ) from exc
        except urllib.error.URLError as exc:
            raise RerankerError(
                f"Connection error reaching reranker server at {endpoint}: {exc.reason}"
            ) from exc
        except TimeoutError as exc:
            raise RerankerError(
                f"Rerank request to '{self.model_role}' timed out after {self.timeout:.1f}s"
            ) from exc
        except Exception as exc:
            raise RerankerError(
                f"Unexpected error communicating with reranker server for role '{self.model_role}': {exc}"
            ) from exc

        elapsed = time.monotonic() - t_start

        try:
            parsed = json.loads(body)
        except Exception as exc:
            raise RerankerError(f"Malformed JSON response from reranker server: {exc}") from exc

        raw_results = parsed.get("results")
        if raw_results is None or not isinstance(raw_results, list):
            raise RerankerError(f"Reranker response missing 'results' list: {parsed}")

        results: List[RerankResult] = []
        for item in raw_results:
            idx = item.get("index", 0)
            score = float(item.get("relevance_score", 0.0))
            doc_text = ""
            doc_val = item.get("document")
            if isinstance(doc_val, dict):
                doc_text = doc_val.get("text", "")
            elif isinstance(doc_val, str):
                doc_text = doc_val
            elif idx < len(documents):
                doc_text = documents[idx]

            results.append(
                RerankResult(
                    index=idx,
                    relevance_score=score,
                    document=doc_text,
                )
            )

        # Sort descending by relevance_score
        results.sort(key=lambda r: r.relevance_score, reverse=True)

        if top_n is not None and top_n > 0:
            results = results[:top_n]

        return RerankResponse(
            results=results,
            model_role=self.model_role,
            endpoint=endpoint,
            elapsed_seconds=elapsed,
        )
