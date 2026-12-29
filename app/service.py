"""StudyRAG Studio production service layer: multi-document persistence + hybrid retrieval.

This module is additive. The legacy create_app() contract in app.main is untouched.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import sqlite3
import threading
import time
import uuid
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Sequence

from app.generation.llm import LLMError, LLMTimeoutError
from app.generation.models import Answer, Citation
from app.generation.pipeline import (
    _REFUSAL_TEXT,
    _build_generated_answer,
    QueryPipelineError,
)
from app.generation.prompts import build_grounded_prompt
from app.ingestion.chunking import split_document
from app.ingestion.models import Chunk, Document
from app.persistence.database import initialize_database
from app.persistence.documents import DocumentPersistenceError, save_document
from app.persistence.indexes import FaissPersistenceError, load_faiss_index, save_faiss_index
from app.persistence.queries import QueryPersistenceError, save_query_failure, save_query_success
from app.retrieval.bm25_index import BM25ChunkIndex, BM25IndexError
from app.retrieval.faiss_index import FaissChunkIndex, FaissIndexError
from app.retrieval.hybrid import fuse_retrieval_results
from app.retrieval.models import RetrievalResult

ROOT = Path(__file__).resolve().parents[1]
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", override=False)
except Exception:
    pass
DEFAULT_STORAGE_DIR = ROOT / "runtime_data"
DEFAULT_CORPUS_DIR = ROOT / "corpus"
INDEX_ID = "production-main"
MAX_UPLOAD_BYTES = 2 * 1024 * 1024
logger = logging.getLogger(__name__)


class ProductionServiceError(Exception):
    """Service-level HTTP-mappable error."""

    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


class HashingEmbedding:
    """Deterministic lightweight 512-d hashing embedding (offline CI fallback)."""

    backend_name = "hash_deterministic_512"
    dimension = 512

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self.dimension
            tokens = re.findall(r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]", str(text).lower())
            for i, tok in enumerate(tokens):
                h = hashlib.sha256((str(i % 3) + "|" + tok).encode("utf-8")).digest()
                idx = int.from_bytes(h[:4], "big") % self.dimension
                sign = 1.0 if (h[4] & 1) == 0 else -1.0
                vec[idx] += sign * (1.0 + len(tok) / 10.0)
            norm = math.sqrt(sum(v * v for v in vec))
            if norm > 0:
                vec = [v / norm for v in vec]
            vectors.append(vec)
        return vectors


class LazyAutoEmbedding:
    """Try local BGE first when a model cache is configured; fall back to hash."""

    backend_name = "auto"

    def __init__(self) -> None:
        self._inner = None

    def _resolve(self):
        if self._inner is not None:
            return self._inner
        mode = os.getenv("STUDYRAG_EMBEDDING_BACKEND", "auto").strip().lower()
        cache = os.getenv("STUDYRAG_MODEL_CACHE", "").strip()
        if mode not in ("auto", "local", "hash"):
            raise ValueError("STUDYRAG_EMBEDDING_BACKEND must be auto, local or hash")
        if mode == "local" and not cache:
            raise ValueError("local embedding requires STUDYRAG_MODEL_CACHE")
        if mode in ("local", "auto") and cache:
            try:
                from app.retrieval.local_embedding import LocalChineseEmbedding
                self._inner = LocalChineseEmbedding(cache_folder=cache)
                self._inner.backend_name = "local_bge_small_zh_v1.5"
                return self._inner
            except Exception:
                if mode == "local":
                    raise
                logger.warning("local embedding unavailable; auto mode selected hash fallback")
        self._inner = HashingEmbedding()
        return self._inner

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return self._resolve().embed(texts)

    @property
    def dimension(self) -> int:
        return 512

    def backend_label(self) -> str:
        return getattr(self._resolve(), "backend_name", "hash_deterministic_512")


class OfflineExtractiveLLM:
    """Offline evidence-extraction answer mode used when no DeepSeek key is configured."""

    backend_name = "offline_extractive"

    # Offline extraction cannot infer a paraphrase reliably. Require overlap
    # beyond generic question words; a relative retrieval rank is not confidence.
    _QUESTION_WORDS = re.compile(
        r"请问|为什么|怎么样|是什么|叫什么|怎么|如何|什么|怎样|是否|请解释|请说明|一个|这种"
    )
    _EN_STOP = frozenset("a an the is are to of on in and or why how what does do can it".split())

    def generate(self, prompt: str) -> str:
        question_part, separator, evidence = prompt.partition("\n\n证据：\n")
        if not separator:
            return _REFUSAL_TEXT
        question = question_part.rpartition("\n问题：\n")[-1].lower()
        q_words = {
            w for w in re.findall(r"[a-z0-9_]+", question)
            if len(w) >= 2 and w not in self._EN_STOP
        }
        runs = re.findall(r"[\u4e00-\u9fff]+", self._QUESTION_WORDS.sub(" ", question))
        q_pairs = {run[i:i+2] for run in runs for i in range(len(run)-1)}
        blocks = re.split(r"(?m)^\[来源(\d+)\]\s*\n", evidence)
        best_score = 0
        best_answer = _REFUSAL_TEXT
        for number, block in zip(blocks[1::2], blocks[2::2]):
            _, has_content, content = block.partition("内容：")
            if not has_content:
                continue
            for sentence in re.split(r"(?<=[。!?！？；;])|\n+", content):
                sentence = sentence.strip()
                if not sentence or sentence.startswith("#"):
                    continue
                low = sentence.lower()
                words = q_words.intersection(re.findall(r"[a-z0-9_]+", low))
                pairs = {pair for pair in q_pairs if pair in low}
                # One two-character topic by itself (e.g. 幂等) can be a full
                # query; longer descriptions need corroborating Chinese overlap.
                if not words and len(pairs) < min(2, max(1, len(q_pairs))):
                    continue
                score = 7 * len(words) + 2 * len(pairs)
                if score > best_score:
                    best_score = score
                    best_answer = f"{sentence} [来源{number}]"
        return best_answer


def _backend_label(provider: Any) -> str:
    label = getattr(provider, "backend_name", None)
    if label:
        return str(label)
    name = getattr(provider, "model_name", None)
    if name:
        return str(name)
    return type(provider).__name__.lower()


def build_default_llm_provider():
    """Read DEEPSEEK_API_KEY from env/.env; gracefully fall back to offline extraction."""
    from app.generation.openai_llm import OpenAICompatibleLLM

    key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if key:
        provider = OpenAICompatibleLLM(
            api_key=key,
            base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com").strip() or "https://api.deepseek.com",
            model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat").strip() or "deepseek-chat",
            temperature=0.0,
            timeout=float(os.getenv("STUDYRAG_LLM_TIMEOUT", "60")),
        )
        provider.backend_name = "deepseek_live"
        return provider
    return OfflineExtractiveLLM()


def build_default_embedding_provider():
    return LazyAutoEmbedding()


def _connect(db_path: Path) -> sqlite3.Connection:
    conn = initialize_database(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def _ensure_extension_tables(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS production_document_meta (
            document_id TEXT PRIMARY KEY,
            chunk_size INTEGER NOT NULL,
            overlap INTEGER NOT NULL,
            FOREIGN KEY (document_id) REFERENCES documents(document_id) ON DELETE CASCADE
        );
        CREATE TABLE IF NOT EXISTS chunk_vectors (
            chunk_id TEXT PRIMARY KEY,
            vector TEXT NOT NULL,
            FOREIGN KEY (chunk_id) REFERENCES chunks(chunk_id) ON DELETE CASCADE
        );
        CREATE TABLE IF NOT EXISTS production_embedding_state (
            singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
            backend TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS production_query_meta (
            query_id TEXT PRIMARY KEY,
            mode TEXT,
            vector_weight REAL,
            top_k INTEGER,
            request_id TEXT,
            hit_count INTEGER DEFAULT 0,
            FOREIGN KEY (query_id) REFERENCES query_records(query_id) ON DELETE CASCADE
        );
        """
    )
    conn.commit()


def _document_id_for(source: str, content_hash: str) -> str:
    payload = (source + "\0" + content_hash).encode("utf-8")
    return "doc-" + hashlib.sha256(payload).hexdigest()[:16]


def _first_heading(content: str) -> str | None:
    for line in content.splitlines():
        if line.startswith("# "):
            t = line[2:].strip()
            if t:
                return t
    return None


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _documents_from_conn(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    rows = conn.execute(
        """SELECT d.document_id, d.source, d.title, d.created_at,
                  (SELECT COUNT(*) FROM chunks c WHERE c.document_id = d.document_id) AS chunk_count
           FROM documents d ORDER BY d.created_at ASC, d.document_id ASC"""
    ).fetchall()
    return [dict(r) for r in rows]


def _chunks_from_conn(conn: sqlite3.Connection) -> list[Chunk]:
    rows = conn.execute(
        """SELECT c.chunk_id, c.document_id, c.position, c.content, d.source
           FROM chunks c JOIN documents d ON d.document_id = c.document_id
           ORDER BY d.created_at ASC, d.document_id ASC, c.position ASC"""
    ).fetchall()
    return [Chunk(chunk_id=r["chunk_id"], document_id=r["document_id"], content=r["content"], source=r["source"], position=int(r["position"])) for r in rows]


class ProductionService:
    """SQLite + FAISS + BM25 persistent multi-document service."""

    def __init__(
        self,
        storage_dir: str | Path | None = None,
        embedding_provider: Any | None = None,
        llm_provider: Any | None = None,
    ) -> None:
        if storage_dir is not None:
            self.storage_dir = Path(storage_dir)
        else:
            configured_storage = os.getenv("STUDYRAG_STORAGE_DIR", "").strip()
            self.storage_dir = ROOT / configured_storage if configured_storage else DEFAULT_STORAGE_DIR
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.storage_dir / "studyrag.sqlite3"
        self.faiss_path = self.storage_dir / "studyrag.faiss"
        self.embedding_provider = embedding_provider if embedding_provider is not None else build_default_embedding_provider()
        self.llm_provider = llm_provider if llm_provider is not None else build_default_llm_provider()
        self._lock = threading.RLock()
        self._chunks: list[Chunk] = []
        self._vector_index: FaissChunkIndex | None = None
        self._bm25: BM25ChunkIndex | None = None
        self._init_extensions()
        self._reload_state()

    def _conn(self) -> sqlite3.Connection:
        return _connect(self.db_path)

    def _init_extensions(self) -> None:
        conn = self._conn()
        try:
            _ensure_extension_tables(conn)
        finally:
            conn.close()

    # ------------------------- state load/rebuild -------------------------
    def _reload_state(self) -> None:
        with self._lock:
            conn = self._conn()
            try:
                _ensure_extension_tables(conn)
                chunks = _chunks_from_conn(conn)
                if not chunks:
                    self._chunks, self._vector_index, self._bm25 = [], None, None
                    return
                backend = self.embedding_backend_label()
                state = conn.execute(
                    "SELECT backend FROM production_embedding_state WHERE singleton = 1"
                ).fetchone()
                # A legacy database has no trustworthy embedding identity.
                # Re-embed once rather than silently mixing incompatible vectors.
                same_backend = state is not None and state["backend"] == backend
                vm = self._vector_map(conn) if same_backend else {}
                complete = set(vm) == {c.chunk_id for c in chunks}
                loaded = None
                if complete:
                    try:
                        persisted = load_faiss_index(conn, INDEX_ID)
                        if persisted is not None:
                            index = persisted.index
                            if tuple(c.chunk_id for c in index.chunks) == tuple(c.chunk_id for c in chunks):
                                loaded = index
                    except (OSError, FaissPersistenceError, sqlite3.Error):
                        pass
                if loaded is None:
                    missing = [c for c in chunks if c.chunk_id not in vm]
                    if missing:
                        vm.update(self._embed_chunks(missing))
                    index = FaissChunkIndex(chunks, [vm[c.chunk_id] for c in chunks])
                    # Persist source-of-truth vectors + identity and discard any
                    # stale FAISS metadata atomically before refreshing the cache.
                    with conn:
                        self._save_vector_map(conn, vm)
                        self._set_embedding_backend(conn, backend)
                        self._invalidate_faiss(conn)
                    self._chunks, self._vector_index, self._bm25 = chunks, index, BM25ChunkIndex(chunks)
                    self._persist_faiss_cache(conn)
                else:
                    self._chunks, self._vector_index, self._bm25 = chunks, loaded, BM25ChunkIndex(chunks)
            finally:
                conn.close()

    def _vector_map(self, conn: sqlite3.Connection) -> dict[str, list[float]]:
        rows = conn.execute("SELECT chunk_id, vector FROM chunk_vectors").fetchall()
        out = {}
        for r in rows:
            try:
                v = json.loads(r["vector"])
                if isinstance(v, list) and v:
                    out[r["chunk_id"]] = [float(x) for x in v]
            except (TypeError, ValueError):
                continue
        return out

    def _save_vector_map(self, conn: sqlite3.Connection, pairs: dict[str, list[float]]) -> None:
        # Transaction ownership belongs to the caller.
        for cid, vec in pairs.items():
            conn.execute("INSERT OR REPLACE INTO chunk_vectors (chunk_id, vector) VALUES (?, ?)", (cid, json.dumps(vec)))

    def _embed_chunks(self, chunks: Sequence[Chunk]) -> dict[str, list[float]]:
        vectors = self.embedding_provider.embed([c.content for c in chunks])
        if len(vectors) != len(chunks):
            raise ProductionServiceError(500, "embedding_count_mismatch", "embedding count mismatch")
        return {c.chunk_id: vectors[i] for i, c in enumerate(chunks)}

    def _set_embedding_backend(self, conn: sqlite3.Connection, backend: str) -> None:
        conn.execute(
            "INSERT OR REPLACE INTO production_embedding_state (singleton, backend) VALUES (1, ?)", (backend,)
        )

    def _invalidate_faiss(self, conn: sqlite3.Connection) -> None:
        conn.execute("DELETE FROM faiss_indexes WHERE index_id = ?", (INDEX_ID,))

    def _persist_faiss_cache(self, conn: sqlite3.Connection) -> None:
        # SQLite is authoritative. Cache failures must not undo a committed
        # document or leave the process searching a stale in-memory index.
        try:
            self.faiss_path.unlink(missing_ok=True)
            self.faiss_path.with_name(f".{self.faiss_path.name}.{INDEX_ID}.tmp").unlink(missing_ok=True)
            if self._vector_index is not None:
                save_faiss_index(conn, INDEX_ID, self._vector_index, self.faiss_path)
        except (OSError, FaissPersistenceError, sqlite3.Error):
            conn.rollback()
            logger.warning("FAISS cache refresh failed; SQLite data is intact and the index will be rebuilt on restart")

    def _build_indexes(self, conn: sqlite3.Connection):
        chunks = _chunks_from_conn(conn)
        if not chunks:
            return chunks, None, None
        vm = self._vector_map(conn)
        return chunks, FaissChunkIndex(chunks, [vm[c.chunk_id] for c in chunks]), BM25ChunkIndex(chunks)

    # ------------------------- stats/docs -------------------------
    def stats(self) -> dict[str, Any]:
        docs = self.list_documents()
        return {
            "total_documents": len(docs),
            "total_chunks": sum(d["chunk_count"] for d in docs),
            "vector_dimension": int(self._vector_index.dimension) if self._vector_index is not None else 0,
            "embedding_backend": self.embedding_backend_label(),
            "llm_backend": self.llm_backend_label(),
            "index_ready": bool(self._vector_index is not None and self._chunks),
        }

    def embedding_backend_label(self) -> str:
        if isinstance(self.embedding_provider, LazyAutoEmbedding):
            return self.embedding_provider.backend_label()
        return _backend_label(self.embedding_provider)

    def llm_backend_label(self) -> str:
        return _backend_label(self.llm_provider)

    def list_documents(self) -> list[dict[str, Any]]:
        conn = self._conn()
        try:
            return _documents_from_conn(conn)
        finally:
            conn.close()

    def get_chunks(self, document_id: str) -> list[dict[str, Any]] | None:
        conn = self._conn()
        try:
            exists = conn.execute("SELECT 1 FROM documents WHERE document_id = ?", (document_id,)).fetchone()
            if not exists:
                return None
            rows = conn.execute("SELECT chunk_id, position, content FROM chunks WHERE document_id = ? ORDER BY position", (document_id,)).fetchall()
            return [{"chunk_id": r["chunk_id"], "position": int(r["position"]), "char_count": len(r["content"]), "preview": r["content"][:160], "content": r["content"]} for r in rows]
        finally:
            conn.close()

    # ------------------------- upload / delete -------------------------
    def upload_document(self, filename: str, content: str, chunk_size: int = 500, overlap: int = 50) -> dict[str, Any]:
        started = time.perf_counter()
        source = Path(filename).name
        content = content.strip()
        content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
        with self._lock:
            conn = self._conn()
            try:
                _ensure_extension_tables(conn)
                existing = conn.execute(
                    "SELECT document_id, source, title FROM documents WHERE content_hash = ?", (content_hash,)
                ).fetchone()
                if existing is not None:
                    meta = conn.execute("SELECT chunk_size, overlap FROM production_document_meta WHERE document_id = ?", (existing["document_id"],)).fetchone()
                    if meta is not None and (int(meta["chunk_size"]) != int(chunk_size) or int(meta["overlap"]) != int(overlap)):
                        raise ProductionServiceError(409, "document_conflict", "same content was indexed with different chunk parameters")
                    cnt = conn.execute("SELECT COUNT(*) AS c FROM chunks WHERE document_id = ?", (existing["document_id"],)).fetchone()["c"]
                    return {"document_id": existing["document_id"], "source": existing["source"], "title": existing["title"], "chunk_count": int(cnt), "status": "skipped_duplicate", "duration_ms": round((time.perf_counter() - started) * 1000, 2), "message": "内容与切分参数相同，已幂等跳过重复向量化"}

                document_id = _document_id_for(source, content_hash)
                document = Document(document_id=document_id, content=content, source=source, title=_first_heading(content) or Path(source).stem)
                try:
                    chunks = split_document(document, chunk_size, overlap)
                except ValueError as e:
                    raise ProductionServiceError(422, "invalid_chunk_params", str(e))
                if not chunks:
                    raise ProductionServiceError(422, "empty_document", "document has no usable content")
                # Embed only after the duplicate check. Validate the candidate
                # indexes before commit so a failed build cannot half-index a document.
                pairs = self._embed_chunks(chunks)
                candidate = None

                def stage_related_writes(transaction: sqlite3.Connection) -> None:
                    nonlocal candidate
                    transaction.execute(
                        "INSERT INTO production_document_meta (document_id, chunk_size, overlap) VALUES (?, ?, ?)",
                        (document_id, chunk_size, overlap),
                    )
                    self._save_vector_map(transaction, pairs)
                    self._set_embedding_backend(transaction, self.embedding_backend_label())
                    candidate = self._build_indexes(transaction)
                    self._invalidate_faiss(transaction)

                try:
                    save_document(conn, document, chunks, before_commit=stage_related_writes)
                except DocumentPersistenceError as e:
                    if e.__cause__ is None:
                        raise ProductionServiceError(409, "document_conflict", str(e)) from e
                    raise ProductionServiceError(500, "document_persistence_failed", "document could not be persisted") from e
                except (FaissIndexError, BM25IndexError, KeyError) as e:
                    raise ProductionServiceError(500, "index_build_failed", "document index could not be built") from e
                # A process stop here is recoverable: cache metadata was deleted
                # in the transaction; startup rebuilds from persisted vectors.
                if candidate is None:
                    self._reload_state()
                else:
                    self._chunks, self._vector_index, self._bm25 = candidate
                    self._persist_faiss_cache(conn)
                count = len(chunks)
                return {"document_id": document_id, "source": source, "title": document.title, "chunk_count": count, "status": "indexed", "duration_ms": round((time.perf_counter() - started) * 1000, 2), "message": "已自动切分、向量化并写入 SQLite + FAISS + BM25"}
            finally:
                conn.close()

    def delete_document(self, document_id: str) -> dict[str, Any]:
        with self._lock:
            conn = self._conn()
            try:
                exists = conn.execute("SELECT 1 FROM documents WHERE document_id = ?", (document_id,)).fetchone()
                if not exists:
                    raise ProductionServiceError(404, "document_not_found", "document not found")
                with conn:
                    chunk_ids = [r["chunk_id"] for r in conn.execute("SELECT chunk_id FROM chunks WHERE document_id = ?", (document_id,)).fetchall()]
                    if chunk_ids:
                        conn.execute("DELETE FROM query_hits WHERE chunk_id IN (SELECT chunk_id FROM chunks WHERE document_id = ?)", (document_id,))
                    conn.execute("DELETE FROM documents WHERE document_id = ?", (document_id,))
                    candidate = self._build_indexes(conn)
                    self._invalidate_faiss(conn)
                self._chunks, self._vector_index, self._bm25 = candidate
                self._persist_faiss_cache(conn)
                return {"deleted": document_id, "stats": self.stats()}
            finally:
                conn.close()

    def load_demo(self, corpus_dir: str | Path | None = None) -> dict[str, Any]:
        cdir = Path(corpus_dir) if corpus_dir is not None else DEFAULT_CORPUS_DIR
        files = sorted([p for p in cdir.glob("*.md") if p.is_file()])
        loaded = 0
        skipped = 0
        docs = []
        for p in files:
            text = p.read_text(encoding="utf-8")
            r = self.upload_document(p.name, text, chunk_size=500, overlap=50)
            if r["status"] == "indexed":
                loaded += 1
            else:
                skipped += 1
            docs.append({"document_id": r["document_id"], "source": r["source"], "title": r["title"], "chunk_count": r["chunk_count"], "created_at": ""})
        # fill created_at from db list
        all_docs = self.list_documents()
        return {"loaded_count": loaded, "skipped_count": skipped, "documents": all_docs, "stats": self.stats()}

    # ------------------------- retrieval -------------------------
    def _search(self, question: str, mode: str, top_k: int, vector_weight: float) -> tuple[list[RetrievalResult], dict[str, float], dict[str, float]]:
        if self._vector_index is None or self._bm25 is None:
            raise ProductionServiceError(409, "index_not_ready", "no documents indexed yet")
        qvec = None
        if mode in ("vector", "hybrid"):
            qvec_list = self.embedding_provider.embed([question])
            if not qvec_list:
                raise ProductionServiceError(500, "embedding_failed", "embedding returned no vector")
            qvec = qvec_list[0]
        candidate_k = max(top_k * 4, top_k, 20)
        vec_results: list[RetrievalResult] = self._vector_index.search_results(qvec, top_k=candidate_k) if qvec is not None else []
        bm25_results: list[RetrievalResult] = self._bm25.search(question, top_k=candidate_k)
        vscore = {r.chunk.chunk_id: float(r.score) for r in vec_results if r.score is not None}
        bscore = {r.chunk.chunk_id: float(r.score) for r in bm25_results}
        if mode == "vector":
            return vec_results[:top_k], vscore, bscore
        if mode == "bm25":
            return bm25_results[:top_k], vscore, bscore
        # mode == hybrid: use weighted reciprocal-rank fusion (1/rank)
        fused = fuse_retrieval_results(vec_results, bm25_results, vector_weight=float(vector_weight), bm25_weight=float(1.0 - vector_weight), top_k=top_k)
        return fused, vscore, bscore

    def query_hybrid(self, question: str, mode: str, vector_weight: float, top_k: int, min_score: float, request_id: str = "") -> dict[str, Any]:
        started = time.perf_counter()
        query_id = "q-" + uuid.uuid4().hex
        # The retrieved chunks are a snapshot. Do not hold the index lock
        # (or a DB connection) across a slow external generation call.
        with self._lock:
            results, vscore, bscore = self._search(question, mode, top_k, vector_weight)
        qualified = [r for r in results if r.score >= min_score]
        if not qualified:
            answer = Answer(text=_REFUSAL_TEXT, retrieval_results=results, citations=[], refused=True, duration_ms=round((time.perf_counter() - started) * 1000, 2))
        else:
            prompt = build_grounded_prompt(question, [r.chunk for r in qualified])
            try:
                answer_text = self.llm_provider.generate(prompt)
                answer = _build_generated_answer(answer_text, results, qualified, started)
            except Exception as exc:
                with self._lock:
                    conn = self._conn()
                    try:
                        # If a source was removed during generation, do not write
                        # audit hits referring to its deleted chunk IDs.
                        live_results = results if self._hits_still_exist(conn, results) else []
                        self._record_failure(conn, query_id, question, mode, vector_weight, top_k, request_id, live_results, (time.perf_counter() - started) * 1000, exc)
                    finally:
                        conn.close()
                raise
        with self._lock:
            conn = self._conn()
            try:
                if not self._hits_still_exist(conn, results):
                    raise ProductionServiceError(409, "corpus_changed", "source document changed during generation; retry the question")
                save_query_success(conn, query_id=query_id, question=question, answer=answer)
                conn.execute("INSERT OR REPLACE INTO production_query_meta (query_id, mode, vector_weight, top_k, request_id, hit_count) VALUES (?, ?, ?, ?, ?, ?)", (query_id, mode, float(vector_weight), top_k, request_id, len(results)))
                conn.commit()
                return self._response_from_answer(query_id, request_id, mode, vector_weight, top_k, answer, results, qualified, vscore, bscore)
            finally:
                conn.close()

    @staticmethod
    def _hits_still_exist(conn: sqlite3.Connection, results: Sequence[RetrievalResult]) -> bool:
        return all(conn.execute("SELECT 1 FROM chunks WHERE chunk_id = ?", (r.chunk.chunk_id,)).fetchone() is not None for r in results)

    def _record_failure(self, conn: sqlite3.Connection, query_id: str, question: str, mode: str, vector_weight: float, top_k: int, request_id: str, results: list[RetrievalResult], duration_ms: float, exc: Exception) -> None:
        safe = "LLM provider failed" if isinstance(exc, LLMError) else "query pipeline validation failed" if isinstance(exc, QueryPipelineError) else "query execution failed"
        try:
            save_query_failure(conn, query_id=query_id, question=question, retrieval_results=results, duration_ms=round(duration_ms, 2), error_type=type(exc).__name__, safe_error_message=safe)
            conn.execute("INSERT OR REPLACE INTO production_query_meta (query_id, mode, vector_weight, top_k, request_id, hit_count) VALUES (?, ?, ?, ?, ?, ?)", (query_id, mode, float(vector_weight), top_k, request_id, len(results)))
            conn.commit()
        except Exception:
            try: conn.rollback()
            except Exception: pass

    def _response_from_answer(self, query_id: str, request_id: str, mode: str, vector_weight: float, top_k: int, answer: Answer, results: list[RetrievalResult], qualified: list[RetrievalResult], vscore: dict[str, float], bscore: dict[str, float]) -> dict[str, Any]:
        # Prompt source numbering follows the qualified list order used by build_grounded_prompt.
        qualified_rank: dict[str, int] = {r.chunk.chunk_id: i + 1 for i, r in enumerate(qualified)}
        cits = []
        for c in answer.citations:
            markers = [qualified_rank.get(cid, 0) for cid in c.chunk_ids]
            cits.append({"sentence": c.sentence, "chunk_ids": list(c.chunk_ids), "markers": markers})
        hits = []
        for r in results:
            hits.append({"rank": int(r.rank), "chunk_id": r.chunk.chunk_id, "document_id": r.chunk.document_id, "source": r.chunk.source, "position": int(r.chunk.position), "score": float(r.score), "vector_score": vscore.get(r.chunk.chunk_id), "bm25_score": bscore.get(r.chunk.chunk_id), "preview": r.chunk.content[:200]})
        return {"query_id": query_id, "request_id": request_id, "mode": mode, "vector_weight": float(vector_weight), "top_k": top_k, "answer": answer.text, "refused": answer.refused, "citations": cits, "hits": hits, "duration_ms": round(float(answer.duration_ms), 2), "token_usage": {}}

    # ------------------------- history -------------------------
    def list_history(self, limit: int = 100, status: str | None = None) -> dict[str, Any]:
        conn = self._conn()
        try:
            where = ""
            params: list[Any] = []
            if status and status != "all":
                if status in ("succeeded", "failed"):
                    where = " WHERE qr.status = ?"
                    params.append(status)
                elif status == "refused":
                    where = " WHERE qr.refused = 1"
            total = conn.execute("SELECT COUNT(*) AS c FROM query_records qr" + where, params).fetchone()["c"]
            rows = conn.execute(
                """SELECT qr.query_id, qr.question, qr.status, qr.answer_text, qr.refused, qr.duration_ms,
                          qr.error_type, qr.created_at, COALESCE(pm.mode, '') AS mode,
                          COALESCE(pm.request_id, '') AS request_id, COALESCE(pm.hit_count, 0) AS hit_count
                   FROM query_records qr LEFT JOIN production_query_meta pm ON pm.query_id = qr.query_id """ + where +
                " ORDER BY qr.rowid DESC LIMIT ?", [*params, limit],
            ).fetchall()
            items = []
            for r in rows:
                items.append({"query_id": r["query_id"], "question": r["question"], "mode": r["mode"], "hit_count": int(r["hit_count"]), "duration_ms": float(r["duration_ms"]), "refused": None if r["refused"] is None else bool(r["refused"]), "status": r["status"], "error_type": r["error_type"], "created_at": r["created_at"], "request_id": r["request_id"], "answer_preview": (r["answer_text"] or "")[:120]})
            return {"items": items, "total": int(total), "records": items}
        finally:
            conn.close()

    def export_state(self) -> dict[str, Any]:
        return {"stats": self.stats(), "documents": self.list_documents()}