from collections.abc import Sequence

import pytest

from app.evaluation.dataset import ANSWERABILITY_CASES
from app.generation.fake_llm import FakeLLM
from app.generation.pipeline import QueryPipelineError, answer_question
from app.ingestion.models import Chunk
from app.retrieval.embeddings import EmbeddingVector
from app.retrieval.faiss_index import FaissChunkIndex


class RecordingEmbedding:
    def __init__(self, vectors: list[EmbeddingVector]) -> None:
        self.vectors = vectors
        self.calls: list[list[str]] = []

    def embed(self, texts: Sequence[str]) -> list[EmbeddingVector]:
        self.calls.append(list(texts))
        return self.vectors


def _chunk(*, content: str, source: str, position: int) -> Chunk:
    return Chunk(
        chunk_id=f"chunk-{position}",
        document_id="doc-test",
        content=content,
        source=source,
        position=position,
    )


def _index() -> FaissChunkIndex:
    chunks = [
        _chunk(
            content="StudyRAG支持TXT和Markdown。",
            source="README.md",
            position=0,
        ),
        _chunk(
            content="StudyRAG暂不支持PDF。",
            source="范围说明.md",
            position=1,
        ),
    ]
    return FaissChunkIndex(chunks, [[1.0, 0.0], [0.0, 1.0]])


def test_answer_question_runs_retrieval_prompt_and_llm() -> None:
    embedding = RecordingEmbedding([[1.0, 0.0]])
    llm = FakeLLM("StudyRAG支持TXT和Markdown。[来源1]")

    answer = answer_question(
        " StudyRAG支持什么格式？ ",
        _index(),
        embedding,
        llm,
        top_k=1,
    )

    assert answer.text == "StudyRAG支持TXT和Markdown。[来源1]"
    assert answer.citations[0].sentence == "StudyRAG支持TXT和Markdown。"
    assert answer.citations[0].chunk_ids == ["chunk-0"]
    assert answer.retrieval_results[0].chunk.source == "README.md"
    assert answer.refused is False
    assert answer.duration_ms >= 0
    assert embedding.calls == [["StudyRAG支持什么格式？"]]
    assert len(llm.call_history) == 1
    assert "问题：\nStudyRAG支持什么格式？" in llm.call_history[0]
    assert "[来源1]\n文件：README.md\n位置：0" in llm.call_history[0]
    assert "根据现有资料无法回答" in llm.call_history[0]


def test_answer_question_returns_llm_refusal_unchanged() -> None:
    embedding = RecordingEmbedding([[1.0, 0.0]])
    llm = FakeLLM("根据现有资料无法回答")

    answer = answer_question(
        "资料外的问题",
        _index(),
        embedding,
        llm,
        top_k=1,
    )

    assert answer.text == "根据现有资料无法回答"
    assert len(answer.retrieval_results) == 1
    assert answer.citations == []
    assert answer.refused is True
    assert len(llm.call_history) == 1


def test_answer_question_maps_one_sentence_to_multiple_chunks() -> None:
    embedding = RecordingEmbedding([[1.0, 0.0]])
    llm = FakeLLM("支持TXT，也不支持PDF。[来源1][来源2]")

    answer = answer_question(
        "支持哪些格式？",
        _index(),
        embedding,
        llm,
        top_k=2,
        min_score=0.0,
    )

    assert len(answer.citations) == 1
    assert answer.citations[0].sentence == "支持TXT，也不支持PDF。"
    assert answer.citations[0].chunk_ids == ["chunk-0", "chunk-1"]


def test_answer_question_maps_each_sentence_to_its_chunk() -> None:
    embedding = RecordingEmbedding([[1.0, 0.0]])
    llm = FakeLLM("支持TXT。[来源1] 暂不支持PDF。[来源2]")

    answer = answer_question(
        "支持哪些格式？",
        _index(),
        embedding,
        llm,
        top_k=2,
        min_score=0.0,
    )

    assert [citation.sentence for citation in answer.citations] == [
        "支持TXT。",
        "暂不支持PDF。",
    ]
    assert [citation.chunk_ids for citation in answer.citations] == [
        ["chunk-0"],
        ["chunk-1"],
    ]


def test_answer_question_rejects_unknown_source_marker() -> None:
    embedding = RecordingEmbedding([[1.0, 0.0]])
    llm = FakeLLM("StudyRAG支持TXT。[来源2]")

    with pytest.raises(QueryPipelineError, match="unknown source: 来源2"):
        answer_question(
            "支持什么格式？",
            _index(),
            embedding,
            llm,
            top_k=1,
        )


def test_answer_question_rejects_grounded_answer_without_citation() -> None:
    embedding = RecordingEmbedding([[1.0, 0.0]])
    llm = FakeLLM("StudyRAG支持TXT和Markdown。")

    with pytest.raises(
        QueryPipelineError,
        match="grounded answer must contain a source citation",
    ):
        answer_question(
            "支持什么格式？",
            _index(),
            embedding,
            llm,
            top_k=1,
        )

    assert len(llm.call_history) == 1


def test_answer_question_rejects_citation_to_filtered_result() -> None:
    embedding = RecordingEmbedding([[0.8, 0.4]])
    llm = FakeLLM("错误引用。[来源2]")

    with pytest.raises(QueryPipelineError, match="unknown source: 来源2"):
        answer_question(
            "支持什么格式？",
            _index(),
            embedding,
            llm,
            top_k=2,
            min_score=0.5,
        )

    assert len(llm.call_history) == 1
    assert "[来源2]" not in llm.call_history[0]
    assert "范围说明.md" not in llm.call_history[0]


def test_answer_question_only_sends_qualified_chunks_to_prompt() -> None:
    embedding = RecordingEmbedding([[0.8, 0.4]])
    llm = FakeLLM("StudyRAG支持TXT和Markdown。[来源1]")

    answer = answer_question(
        "支持什么格式？",
        _index(),
        embedding,
        llm,
        top_k=2,
        min_score=0.5,
    )

    assert len(answer.retrieval_results) == 2
    assert [result.score for result in answer.retrieval_results] == pytest.approx(
        [0.8, 0.4]
    )
    assert "[来源1]" in llm.call_history[0]
    assert "README.md" in llm.call_history[0]
    assert "[来源2]" not in llm.call_history[0]
    assert "范围说明.md" not in llm.call_history[0]


def test_answer_question_includes_evidence_equal_to_min_score() -> None:
    embedding = RecordingEmbedding([[0.5, 0.0]])
    llm = FakeLLM("StudyRAG支持TXT和Markdown。[来源1]")

    answer = answer_question(
        "支持什么格式？",
        _index(),
        embedding,
        llm,
        top_k=1,
        min_score=0.5,
    )

    assert answer.refused is False
    assert answer.retrieval_results[0].score == pytest.approx(0.5)
    assert answer.citations[0].chunk_ids == ["chunk-0"]
    assert len(llm.call_history) == 1


def test_answer_question_refuses_without_calling_llm_when_no_evidence() -> None:
    embedding = RecordingEmbedding([[0.4, 0.3]])
    llm = FakeLLM("不应该生成这个回答。[来源1]")

    answer = answer_question(
        "资料外的问题",
        _index(),
        embedding,
        llm,
        top_k=2,
        min_score=0.5,
    )

    assert answer.text == "根据现有资料无法回答"
    assert len(answer.retrieval_results) == 2
    assert answer.citations == []
    assert answer.refused is True
    assert llm.call_history == []


@pytest.mark.parametrize("case", ANSWERABILITY_CASES)
def test_answerability_dataset_regresses_query_behavior(case) -> None:
    query_vectors = {
        "StudyRAG支持什么格式？": [1.0, 0.0],
        "StudyRAG支持TXT文件吗？": [1.0, 0.0],
        "Markdown文件可以导入StudyRAG吗？": [1.0, 0.0],
        "StudyRAG支持PDF吗？": [0.0, 1.0],
        "目前可以直接读取PDF文件吗？": [0.0, 1.0],
        "StudyRAG支持Excel吗？": [-1.0, 0.0],
        "StudyRAG支持数据库迁移吗？": [0.0, -1.0],
        "StudyRAG支持Word文档吗？": [-1.0, 0.0],
        "StudyRAG能识别图片中的文字吗？": [0.0, -1.0],
        "StudyRAG可以搜索互联网吗？": [-1.0, 0.0],
        "纯文本资料能导入StudyRAG吗？": [1.0, 0.0],
        "Markdown属于StudyRAG支持的格式吗？": [1.0, 0.0],
        "PDF当前能直接导入吗？": [0.0, 1.0],
        "StudyRAG支持哪些格式，同时暂不支持哪种格式？": [1.0, 1.0],
        "请概括StudyRAG已经支持和暂不支持的文件格式。": [1.0, 1.0],
        "TXT、Markdown和PDF的支持情况分别是什么？": [1.0, 1.0],
        "StudyRAG支持CSV文件吗？": [-1.0, 0.0],
        "StudyRAG支持PowerPoint吗？": [0.0, -1.0],
        "StudyRAG可以转写音频吗？": [-1.0, 0.0],
        "StudyRAG支持云端自动同步吗？": [0.0, -1.0],
    }
    embedding = RecordingEmbedding([query_vectors[case.question]])
    source_markers = "".join(
        f"[来源{position}]"
        for position in range(1, len(case.expected_chunk_ids) + 1)
    )
    llm = FakeLLM(f"有证据支持的回答。{source_markers}")

    answer = answer_question(
        case.question,
        _index(),
        embedding,
        llm,
        top_k=2,
    )

    assert answer.refused is case.should_refuse
    if case.should_refuse:
        assert answer.citations == []
        assert llm.call_history == []
    else:
        actual_chunk_ids = {
            chunk_id
            for citation in answer.citations
            for chunk_id in citation.chunk_ids
        }
        assert actual_chunk_ids == set(case.expected_chunk_ids)


@pytest.mark.parametrize("min_score", [-1.1, 1.1, float("nan"), float("inf")])
def test_answer_question_rejects_invalid_min_score_before_embedding(
    min_score: float,
) -> None:
    embedding = RecordingEmbedding([[1.0, 0.0]])
    llm = FakeLLM()

    with pytest.raises(QueryPipelineError, match="min_score must be between"):
        answer_question(
            "问题",
            _index(),
            embedding,
            llm,
            top_k=1,
            min_score=min_score,
        )

    assert embedding.calls == []
    assert llm.call_history == []


@pytest.mark.parametrize("question", ["", "   ", "\n\t"])
def test_answer_question_rejects_empty_question_before_embedding(
    question: str,
) -> None:
    embedding = RecordingEmbedding([[1.0, 0.0]])
    llm = FakeLLM()

    with pytest.raises(QueryPipelineError, match="question cannot be empty"):
        answer_question(
            question,
            _index(),
            embedding,
            llm,
            top_k=1,
        )

    assert embedding.calls == []
    assert llm.call_history == []


def test_answer_question_rejects_invalid_top_k_before_embedding() -> None:
    embedding = RecordingEmbedding([[1.0, 0.0]])
    llm = FakeLLM()

    with pytest.raises(QueryPipelineError, match="top_k must be greater than 0"):
        answer_question(
            "问题",
            _index(),
            embedding,
            llm,
            top_k=0,
        )

    assert embedding.calls == []
    assert llm.call_history == []


@pytest.mark.parametrize("vectors", [[], [[1.0, 0.0], [0.0, 1.0]]])
def test_answer_question_requires_exactly_one_query_vector(
    vectors: list[EmbeddingVector],
) -> None:
    embedding = RecordingEmbedding(vectors)
    llm = FakeLLM()

    with pytest.raises(
        QueryPipelineError,
        match="expected exactly one query vector",
    ):
        answer_question(
            "问题",
            _index(),
            embedding,
            llm,
            top_k=1,
        )

    assert llm.call_history == []
