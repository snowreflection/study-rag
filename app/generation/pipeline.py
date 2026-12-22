import logging
import re
from collections.abc import Callable
from functools import partial
from math import isfinite
from time import perf_counter

from pydantic import ValidationError

from app.core.external_calls import ExternalCallPolicy, call_sync_with_retry
from app.core.logging import LOGGER_NAME
from app.generation.llm import LLMProvider, LLMTimeoutError
from app.generation.models import Answer, Citation
from app.generation.prompts import build_grounded_prompt
from app.retrieval.embeddings import EmbeddingProvider
from app.retrieval.faiss_index import FaissChunkIndex
from app.retrieval.models import RetrievalResult


class QueryPipelineError(ValueError):
    """Raised when a question cannot enter the RAG query pipeline."""


_REFUSAL_TEXT = "根据现有资料无法回答"
_SOURCE_PATTERN = re.compile(r"\[来源(\d+)\]")
_SENTENCE_PATTERN = re.compile(
    r".+?(?:[。！？!?](?:\s*\[来源\d+\])*(?=\s*(?:$|[^\[]))|$)",
    re.DOTALL,
)
retrieval_logger = logging.getLogger(f"{LOGGER_NAME}.retrieval")
generation_logger = logging.getLogger(f"{LOGGER_NAME}.generation")


def _validate_query_inputs(question: str, top_k: int, min_score: float) -> str:
    normalized_question = question.strip() if question else ""
    if not normalized_question:
        raise QueryPipelineError("question cannot be empty")
    if top_k <= 0:
        raise QueryPipelineError("top_k must be greater than 0")
    if not isfinite(min_score) or not -1.0 <= min_score <= 1.0:
        raise QueryPipelineError("min_score must be between -1.0 and 1.0")
    return normalized_question


def _extract_citations(answer_text: str, chunk_ids: list[str]) -> list[Citation]:
    citations: list[Citation] = []
    for match in _SENTENCE_PATTERN.finditer(answer_text):
        cited_sentence = match.group().strip()
        source_numbers = _SOURCE_PATTERN.findall(cited_sentence)
        if not source_numbers:
            continue

        cited_chunk_ids: list[str] = []
        for source_number in source_numbers:
            source_position = int(source_number) - 1
            if source_position < 0 or source_position >= len(chunk_ids):
                raise QueryPipelineError(
                    f"answer references unknown source: 来源{source_number}"
                )
            cited_chunk_ids.append(chunk_ids[source_position])

        sentence = _SOURCE_PATTERN.sub("", cited_sentence).strip()
        try:
            citations.append(
                Citation(sentence=sentence, chunk_ids=cited_chunk_ids)
            )
        except ValidationError as error:
            raise QueryPipelineError("answer contains an invalid citation") from error
    return citations


def _retrieve_qualified_results(
    query_vectors: list[list[float]],
    index: FaissChunkIndex,
    *,
    top_k: int,
    min_score: float,
    on_retrieval: Callable[[tuple[RetrievalResult, ...]], None] | None,
) -> tuple[list[RetrievalResult], list[RetrievalResult]]:
    if len(query_vectors) != 1:
        raise QueryPipelineError("expected exactly one query vector")

    retrieval_results = index.search_results(query_vectors[0], top_k=top_k)
    if on_retrieval is not None:
        on_retrieval(tuple(retrieval_results))
    qualified_results = [
        result for result in retrieval_results if result.score >= min_score
    ]
    retrieval_logger.info(
        "retrieval.completed",
        extra={
            "result_count": len(retrieval_results),
            "qualified_count": len(qualified_results),
        },
    )
    return retrieval_results, qualified_results


def _build_refusal_answer(
    retrieval_results: list[RetrievalResult],
    started_at: float,
) -> Answer:
    duration_ms = (perf_counter() - started_at) * 1000
    generation_logger.info(
        "generation.refused",
        extra={
            "duration_ms": duration_ms,
            "refused": True,
            "citation_count": 0,
        },
    )
    return Answer(
        text=_REFUSAL_TEXT,
        retrieval_results=retrieval_results,
        citations=[],
        refused=True,
        duration_ms=duration_ms,
    )


def _build_generated_answer(
    answer_text: str,
    retrieval_results: list[RetrievalResult],
    qualified_results: list[RetrievalResult],
    started_at: float,
) -> Answer:
    normalized_answer = answer_text.strip()
    refused = normalized_answer == _REFUSAL_TEXT
    citations = _extract_citations(
        normalized_answer,
        [result.chunk.chunk_id for result in qualified_results],
    )
    if not refused and not citations:
        raise QueryPipelineError("grounded answer must contain a source citation")

    duration_ms = (perf_counter() - started_at) * 1000
    generation_logger.info(
        "generation.completed",
        extra={
            "duration_ms": duration_ms,
            "refused": refused,
            "citation_count": len(citations),
        },
    )
    return Answer(
        text=normalized_answer,
        retrieval_results=retrieval_results,
        citations=citations,
        refused=refused,
        duration_ms=duration_ms,
    )


def answer_question(
    question: str,
    index: FaissChunkIndex,
    embedding_provider: EmbeddingProvider,
    llm_provider: LLMProvider,
    *,
    top_k: int,
    min_score: float = 0.5,
    on_retrieval: Callable[[tuple[RetrievalResult, ...]], None] | None = None,
) -> Answer:
    """Retrieve evidence for one question and generate a grounded answer."""
    normalized_question = _validate_query_inputs(question, top_k, min_score)
    started_at = perf_counter()
    query_vectors = embedding_provider.embed([normalized_question])
    retrieval_results, qualified_results = _retrieve_qualified_results(
        query_vectors,
        index,
        top_k=top_k,
        min_score=min_score,
        on_retrieval=on_retrieval,
    )
    if not qualified_results:
        return _build_refusal_answer(retrieval_results, started_at)

    chunks = [result.chunk for result in qualified_results]
    prompt = build_grounded_prompt(normalized_question, chunks)
    answer_text = llm_provider.generate(prompt)
    return _build_generated_answer(
        answer_text,
        retrieval_results=retrieval_results,
        qualified_results=qualified_results,
        started_at=started_at,
    )


async def answer_question_async(
    question: str,
    index: FaissChunkIndex,
    embedding_provider: EmbeddingProvider,
    llm_provider: LLMProvider,
    *,
    top_k: int,
    min_score: float = 0.5,
    call_policy: ExternalCallPolicy,
    on_retrieval: Callable[[tuple[RetrievalResult, ...]], None] | None = None,
) -> Answer:
    """Run the query pipeline with protected external model calls."""
    normalized_question = _validate_query_inputs(question, top_k, min_score)
    started_at = perf_counter()
    query_vectors = await call_sync_with_retry(
        partial(embedding_provider.embed, [normalized_question]),
        operation_name="embedding",
        policy=call_policy,
    )
    retrieval_results, qualified_results = _retrieve_qualified_results(
        query_vectors,
        index,
        top_k=top_k,
        min_score=min_score,
        on_retrieval=on_retrieval,
    )
    if not qualified_results:
        return _build_refusal_answer(retrieval_results, started_at)

    chunks = [result.chunk for result in qualified_results]
    prompt = build_grounded_prompt(normalized_question, chunks)
    answer_text = await call_sync_with_retry(
        partial(llm_provider.generate, prompt),
        operation_name="llm",
        policy=call_policy,
        retry_exceptions=(LLMTimeoutError,),
    )
    return _build_generated_answer(
        answer_text,
        retrieval_results=retrieval_results,
        qualified_results=qualified_results,
        started_at=started_at,
    )
