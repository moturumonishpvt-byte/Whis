"""Retrieval abstraction for semantic context construction (RAG)."""

from __future__ import annotations

from typing import List, Optional, Union

from app.memory.manager import MemoryManager
from app.memory.models import MemoryCategory, MemorySearchResult
from app.memory.reranker import HttpRerankerClient


class MemoryRetriever:
    """Retrieves relevant memories and constructs formatted context for Stage 4 inference."""

    def __init__(
        self,
        manager: MemoryManager,
        reranker: Optional[HttpRerankerClient] = None,
    ) -> None:
        self.manager: MemoryManager = manager
        self.reranker: Optional[HttpRerankerClient] = reranker

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        category: Optional[Union[str, MemoryCategory]] = None,
        use_reranker: bool = False,
    ) -> List[MemorySearchResult]:
        """Perform semantic retrieval using the underlying MemoryManager.
        
        Args:
            query: The search text query.
            top_k: Number of final results to return.
            category: Optional category filter.
            use_reranker: If True and reranker is provided, reranks candidate memories.
        """
        # If reranking is requested, retrieve a larger candidate pool first
        fetch_k = top_k * 3 if (use_reranker and self.reranker is not None) else top_k
        candidates = self.manager.recall(query=query, top_k=fetch_k, category=category)
        
        if not use_reranker or self.reranker is None or not candidates:
            return candidates[:top_k]

        # Extract document texts for reranker
        documents = [c.record.content for c in candidates]
        try:
            rerank_resp = self.reranker.rerank(query=query, documents=documents, top_n=top_k)
            reranked_results: List[MemorySearchResult] = []
            for item in rerank_resp.results:
                candidate = candidates[item.index]
                reranked_results.append(
                    MemorySearchResult(record=candidate.record, score=item.relevance_score)
                )
            return reranked_results
        except Exception:
            # If reranking fails, raise to caller without silent fallback when explicitly requested
            raise

    def build_context(
        self,
        query: str,
        top_k: int = 5,
        category: Optional[Union[str, MemoryCategory]] = None,
        header: str = "Relevant Memories:",
        use_reranker: bool = False,
    ) -> str:
        """Build structured memory context block suitable for prompt injection."""
        results = self.retrieve(
            query=query,
            top_k=top_k,
            category=category,
            use_reranker=use_reranker,
        )
        if not results:
            return ""

        lines = [header]
        for res in results:
            lines.append(f"- {res.record.content}")
        return "\n".join(lines)

