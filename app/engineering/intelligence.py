"""Project Intelligence Engine for WHIS: repository structural indexing and semantic retrieval."""

from __future__ import annotations

import ast
import fnmatch
import hashlib
import json
import logging
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Set, Union

from app.memory.embeddings import EmbeddingProvider, MockEmbeddingProvider
from app.memory.reranker import HttpRerankerClient
from app.memory.vector_store import VectorStore

logger = logging.getLogger(__name__)

DEFAULT_EXCLUDES = {
    ".git", ".venv", "venv", ".tts-venv", "__pycache__", "node_modules", "dist", "build",
    ".idea", ".vscode", ".pytest_cache", ".coverage", "htmlcov", "data", "models", "runtime"
}

SENSITIVE_PATTERNS = {
    ".env*", "id_rsa*", "id_ed25519*", "*.pem", "*.key", "*secret*", "*password*", "*.pfx"
}


class ProjectIntelligenceEngine:
    """Understands, structures, and indexes software repositories."""

    def __init__(
        self,
        workspace_root: Optional[Union[str, Path]] = None,
        embedding_provider: Optional[EmbeddingProvider] = None,
        reranker: Optional[HttpRerankerClient] = None,
    ) -> None:
        self.workspace_root = Path(workspace_root or Path.cwd()).resolve()
        self.embedding_provider = embedding_provider or MockEmbeddingProvider(dimension=128)
        self.reranker = reranker
        self.vector_store = VectorStore()
        # In-memory structural index: rel_path -> metadata
        self._file_index: Dict[str, Dict[str, Any]] = {}
        # File hashes to support incremental indexing
        self._file_hashes: Dict[str, str] = {}
        # Code snippets for semantic search: snippet_id -> dict
        self._snippets: Dict[str, Dict[str, Any]] = {}

    def switch_workspace(self, new_workspace: Union[str, Path]) -> None:
        """Switch active workspace and reset local index."""
        self.workspace_root = Path(new_workspace).resolve()
        self._file_index.clear()
        self._file_hashes.clear()
        self._snippets.clear()
        self.vector_store.clear()
        logger.info("ProjectIntelligenceEngine: switched workspace to '%s'", self.workspace_root)

    def detect_project_profile(self) -> Dict[str, Any]:
        """Detect language, frameworks, build systems, and entry points in workspace."""
        profile: Dict[str, Any] = {
            "languages": [],
            "frameworks": [],
            "build_systems": [],
            "entry_points": [],
            "has_git": (self.workspace_root / ".git").exists(),
        }

        # Python
        if any(self.workspace_root.glob("*.py")) or (self.workspace_root / "pyproject.toml").exists() or (self.workspace_root / "requirements.txt").exists():
            profile["languages"].append("Python")
            if (self.workspace_root / "pyproject.toml").exists():
                profile["build_systems"].append("pyproject.toml")
            if (self.workspace_root / "setup.py").exists():
                profile["build_systems"].append("setup.py")
            if (self.workspace_root / "requirements.txt").exists():
                profile["build_systems"].append("pip (requirements.txt)")

        # JavaScript / TypeScript
        pkg_json = self.workspace_root / "package.json"
        if pkg_json.exists():
            profile["languages"].append("JavaScript/TypeScript")
            profile["build_systems"].append("npm/yarn/pnpm")
            try:
                pkg_data = json.loads(pkg_json.read_text(encoding="utf-8"))
                deps = {**pkg_data.get("dependencies", {}), **pkg_data.get("devDependencies", {})}
                for fw in ("react", "vue", "next", "angular", "express", "electron", "svelte"):
                    if fw in deps:
                        profile["frameworks"].append(fw)
            except Exception:
                pass

        # Rust
        if (self.workspace_root / "Cargo.toml").exists():
            profile["languages"].append("Rust")
            profile["build_systems"].append("cargo")

        # Entry points check
        for candidate in ("main.py", "app.py", "index.js", "src/index.ts", "src/main.rs", "app/main.py"):
            if (self.workspace_root / candidate).exists():
                profile["entry_points"].append(candidate)

        return profile

    def _compute_hash(self, path: Path) -> str:
        try:
            return hashlib.md5(path.read_bytes()).hexdigest()
        except Exception:
            return ""

    def _is_sensitive(self, path: Path) -> bool:
        name_lower = path.name.lower()
        for pat in SENSITIVE_PATTERNS:
            if fnmatch.fnmatch(name_lower, pat):
                return True
        return False

    def scan_and_index(self, incremental: bool = True) -> Dict[str, Any]:
        """Scan repository files, parse definitions, and build vector embeddings."""
        files_indexed = 0
        snippets_indexed = 0
        current_files: Set[str] = set()

        for root, dirs, files in os.walk(self.workspace_root):
            dirs[:] = [d for d in dirs if d not in DEFAULT_EXCLUDES]
            for file_name in files:
                full_path = Path(root) / file_name
                if self._is_sensitive(full_path):
                    continue

                try:
                    rel_path = str(full_path.relative_to(self.workspace_root)).replace("\\", "/")
                except ValueError:
                    continue

                current_files.add(rel_path)
                file_hash = self._compute_hash(full_path)

                # Skip indexing unchanged files in incremental mode
                if incremental and self._file_hashes.get(rel_path) == file_hash:
                    continue

                self._file_hashes[rel_path] = file_hash
                meta = self._index_single_file(full_path, rel_path)
                self._file_index[rel_path] = meta
                files_indexed += 1

                # Generate snippets and index vectors for python files
                if full_path.suffix.lower() == ".py":
                    snips = meta.get("definitions", [])
                    for s in snips:
                        snip_id = f"{rel_path}:{s['name']}:{s['line']}"
                        snip_text = f"File: {rel_path}\n{s['type']} {s['name']}\n{s.get('docstring') or ''}"
                        self._snippets[snip_id] = {
                            "file": rel_path,
                            "line": s["line"],
                            "name": s["name"],
                            "type": s["type"],
                            "text": snip_text,
                        }
                        try:
                            vec = self.embedding_provider.embed(snip_text)
                            self.vector_store.add(snip_id, vec)
                            snippets_indexed += 1
                        except Exception as exc:
                            logger.debug("Failed embedding snippet %s: %s", snip_id, exc)

        # Clean deleted files from index
        deleted = set(self._file_index.keys()) - current_files
        for d in deleted:
            self._file_index.pop(d, None)
            self._file_hashes.pop(d, None)

        return {
            "total_files_in_index": len(self._file_index),
            "files_reindexed": files_indexed,
            "snippets_indexed": snippets_indexed,
            "files_removed": len(deleted),
        }

    def _index_single_file(self, full_path: Path, rel_path: str) -> Dict[str, Any]:
        stat = full_path.stat()
        meta: Dict[str, Any] = {
            "path": rel_path,
            "size": stat.st_size,
            "modified": stat.st_mtime,
            "definitions": [],
            "imports": [],
        }

        if full_path.suffix.lower() == ".py":
            try:
                code = full_path.read_text(encoding="utf-8", errors="ignore")
                tree = ast.parse(code)
                for node in ast.walk(tree):
                    if isinstance(node, ast.FunctionDef):
                        meta["definitions"].append({
                            "type": "function",
                            "name": node.name,
                            "line": node.lineno,
                            "docstring": ast.get_docstring(node),
                        })
                    elif isinstance(node, ast.ClassDef):
                        meta["definitions"].append({
                            "type": "class",
                            "name": node.name,
                            "line": node.lineno,
                            "docstring": ast.get_docstring(node),
                        })
                    elif isinstance(node, ast.Import):
                        for alias in node.names:
                            meta["imports"].append(alias.name)
                    elif isinstance(node, ast.ImportFrom):
                        if node.module:
                            meta["imports"].append(node.module)
            except Exception:
                pass

        return meta

    def semantic_search(
        self,
        query: str,
        top_k: int = 5,
        use_reranker: bool = False,
    ) -> List[Dict[str, Any]]:
        """Find relevant code snippets using vector search and optional reranker."""
        if not self._snippets:
            return []

        try:
            query_vec = self.embedding_provider.embed(query)
            ranked = self.vector_store.search(query_vec, top_k=top_k * 2 if use_reranker else top_k)
        except Exception as exc:
            logger.warning("Semantic search vector lookup failed: %s", exc)
            return []

        candidates = []
        for snip_id, score in ranked:
            if snip_id in self._snippets:
                item = dict(self._snippets[snip_id])
                item["score"] = score
                candidates.append(item)

        if not use_reranker or not self.reranker or not candidates:
            return candidates[:top_k]

        docs = [c["text"] for c in candidates]
        try:
            r_resp = self.reranker.rerank(query=query, documents=docs, top_n=top_k)
            reranked = []
            for item in r_resp.results:
                cand = dict(candidates[item.index])
                cand["score"] = item.relevance_score
                reranked.append(cand)
            return reranked
        except Exception:
            return candidates[:top_k]

    def get_file_summary(self, rel_path: str) -> Optional[Dict[str, Any]]:
        return self._file_index.get(rel_path.replace("\\", "/"))
