from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
import json
import re
from typing import Any

import neo4j
from neo4j_graphrag.embeddings.openai import OpenAIEmbeddings
from neo4j_graphrag.experimental.components.text_splitters.fixed_size_splitter import (
    FixedSizeSplitter,
)
from neo4j_graphrag.experimental.pipeline.kg_builder import SimpleKGPipeline
from neo4j_graphrag.generation import GraphRAG
from neo4j_graphrag.indexes import create_vector_index
from neo4j_graphrag.llm import OpenAILLM
from neo4j_graphrag.retrievers import VectorCypherRetriever, VectorRetriever
from neo4j_graphrag.types import RetrieverResultItem

from .config import Settings
from .data import ProcessedDataset, QuestionRecord, StudentAnswerRecord
from .prompts import (
    GRADING_PROMPT_TEMPLATE,
    KNOWLEDGE_PROMPT_TEMPLATE,
    allowed_scores,
    build_grading_rag_template,
)
from .schema import NODE_LABELS, RELATIONSHIP_TYPES


GRAPH_RAG_RETRIEVAL_QUERY = """
WITH node, score
OPTIONAL MATCH (node)<-[:FROM_CHUNK]-()-[:FROM_CHUNK]->(neighbor:Chunk)
WITH
  [snippet IN collect(DISTINCT node.text)[..3] + collect(DISTINCT neighbor.text)[..2] WHERE snippet IS NOT NULL] AS snippets,
  max(score) AS score
RETURN
  reduce(text = '', snippet IN snippets | text + CASE WHEN text = '' THEN '' ELSE '\\n---\\n' END + snippet) AS info,
  score
""".strip()


def build_driver(settings: Settings) -> neo4j.Driver:
    return neo4j.GraphDatabase.driver(
        settings.neo4j_uri,
        auth=settings.neo4j_auth,
    )


def build_embedder(settings: Settings) -> OpenAIEmbeddings:
    return OpenAIEmbeddings(model=settings.embedding_model)


def build_extraction_llm(settings: Settings) -> OpenAILLM:
    return OpenAILLM(
        model_name=settings.extraction_model,
        model_params={
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
        },
    )


def build_grading_llm(settings: Settings) -> OpenAILLM:
    return OpenAILLM(
        model_name=settings.grading_model,
        model_params={
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
        },
    )


def build_kg_pipelines(
    settings: Settings,
    driver: neo4j.Driver,
) -> tuple[SimpleKGPipeline, SimpleKGPipeline]:
    embedder = build_embedder(settings)
    extraction_llm = build_extraction_llm(settings)
    common_kwargs = {
        "llm": extraction_llm,
        "driver": driver,
        "embedder": embedder,
        "entities": list(NODE_LABELS),
        "relations": list(RELATIONSHIP_TYPES),
        "text_splitter": FixedSizeSplitter(chunk_size=500, chunk_overlap=100),
        "from_pdf": False,
        "neo4j_database": settings.neo4j_database,
    }
    knowledge_pipeline = SimpleKGPipeline(
        prompt_template=KNOWLEDGE_PROMPT_TEMPLATE,
        **common_kwargs,
    )
    grading_pipeline = SimpleKGPipeline(
        prompt_template=GRADING_PROMPT_TEMPLATE,
        **common_kwargs,
    )
    return knowledge_pipeline, grading_pipeline


async def build_knowledge_graph(
    processed_data: ProcessedDataset,
    *,
    kg_builder_knowledge: SimpleKGPipeline,
    kg_builder_grading: SimpleKGPipeline,
    limit_questions: int | None = None,
) -> list[dict[str, Any]]:
    summary: list[dict[str, Any]] = []
    processed_questions = 0

    for module_name, questions in processed_data.items():
        for question_id, question in questions.items():
            if limit_questions is not None and processed_questions >= limit_questions:
                return summary
            processed_questions += 1

            for reference_answer in question.reference_answers:
                knowledge_text = build_knowledge_text(module_name, question, reference_answer)
                try:
                    await kg_builder_knowledge.run_async(
                        text=knowledge_text,
                        document_metadata={"module": module_name, "question_id": question_id},
                    )
                    summary.append(
                        {
                            "question_id": question_id,
                            "module": module_name,
                            "stage": "knowledge",
                            "status": "ok",
                        }
                    )
                except Exception as exc:  # pragma: no cover - runtime service dependency
                    summary.append(
                        {
                            "question_id": question_id,
                            "module": module_name,
                            "stage": "knowledge",
                            "status": "error",
                            "message": str(exc),
                        }
                    )

            for student_answer in question.student_answers:
                grading_text = build_grading_text(module_name, question, student_answer)
                try:
                    await kg_builder_grading.run_async(
                        text=grading_text,
                        document_metadata={
                            "module": module_name,
                            "question_id": question_id,
                            "student_id": student_answer.student_id,
                        },
                    )
                    summary.append(
                        {
                            "question_id": question_id,
                            "module": module_name,
                            "student_id": student_answer.student_id,
                            "stage": "grading",
                            "status": "ok",
                        }
                    )
                except Exception as exc:  # pragma: no cover - runtime service dependency
                    summary.append(
                        {
                            "question_id": question_id,
                            "module": module_name,
                            "student_id": student_answer.student_id,
                            "stage": "grading",
                            "status": "error",
                            "message": str(exc),
                        }
                    )
    return summary


def ensure_vector_index(
    driver: neo4j.Driver,
    settings: Settings,
    *,
    index_name: str = "text_embeddings",
) -> None:
    create_vector_index(
        driver,
        name=index_name,
        label="Chunk",
        embedding_property="embedding",
        dimensions=settings.embedding_dimensions,
        similarity_fn="cosine",
        fail_if_exists=False,
        neo4j_database=settings.neo4j_database,
    )


def build_rag_systems(
    settings: Settings,
    driver: neo4j.Driver,
    *,
    index_name: str = "text_embeddings",
    max_feedback_words: int = 50,
) -> tuple[GraphRAG, GraphRAG]:
    embedder = build_embedder(settings)
    grading_llm = build_grading_llm(settings)
    grading_template = build_grading_rag_template(
        score_increment=0.125,
        max_feedback_words=max_feedback_words,
    )

    vector_retriever = VectorRetriever(
        driver,
        index_name=index_name,
        embedder=embedder,
        return_properties=["text"],
        result_formatter=_vector_result_formatter,
        neo4j_database=settings.neo4j_database,
    )
    graph_retriever = VectorCypherRetriever(
        driver,
        index_name=index_name,
        retrieval_query=GRAPH_RAG_RETRIEVAL_QUERY,
        embedder=embedder,
        result_formatter=_graph_result_formatter,
        neo4j_database=settings.neo4j_database,
    )

    vector_rag = GraphRAG(
        retriever=vector_retriever,
        llm=grading_llm,
        prompt_template=grading_template,
    )
    graph_rag = GraphRAG(
        retriever=graph_retriever,
        llm=grading_llm,
        prompt_template=grading_template,
    )
    return vector_rag, graph_rag


def grade_processed_dataset(
    processed_data: ProcessedDataset,
    *,
    vector_rag: GraphRAG,
    graph_rag: GraphRAG,
    limit_questions: int | None = None,
    top_k: int = 5,
    effective_search_ratio: int = 2,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    processed_questions = 0

    for module_name, questions in processed_data.items():
        for question_id, question in questions.items():
            if limit_questions is not None and processed_questions >= limit_questions:
                return results
            processed_questions += 1

            reference_answer = question.reference_answers[0] if question.reference_answers else ""
            for student_answer in question.student_answers:
                query_text = build_query_text(module_name, question, reference_answer, student_answer)
                result_entry = {
                    "module": module_name,
                    "question_id": question_id,
                    "student_id": student_answer.student_id,
                    "question_text": question.question_text,
                    "reference_answer": reference_answer,
                    "student_answer": student_answer.response,
                    "original_score": student_answer.score,
                    "original_feedback": student_answer.feedback,
                    "original_verification": student_answer.verification,
                }

                result_entry["vector_rag"] = _run_rag_search(
                    vector_rag,
                    query_text=query_text,
                    top_k=top_k,
                    effective_search_ratio=effective_search_ratio,
                )
                result_entry["graph_rag"] = _run_rag_search(
                    graph_rag,
                    query_text=query_text,
                    top_k=top_k,
                    effective_search_ratio=effective_search_ratio,
                )
                results.append(result_entry)
    return results


def build_knowledge_text(
    module_name: str,
    question: QuestionRecord,
    reference_answer: str,
) -> str:
    return (
        f"Module: {module_name}\n"
        f"Question: {question.question_text}\n"
        f"Reference Answer: {reference_answer}"
    )


def build_grading_text(
    module_name: str,
    question: QuestionRecord,
    student_answer: StudentAnswerRecord,
) -> str:
    return (
        f"Module: {module_name}\n"
        f"Question: {question.question_text}\n"
        f"Student Response: {student_answer.response}\n"
        f"Feedback: {student_answer.feedback}\n"
        f"Score: {student_answer.score}\n"
        f"Verification: {student_answer.verification}"
    )


def build_query_text(
    module_name: str,
    question: QuestionRecord,
    reference_answer: str,
    student_answer: StudentAnswerRecord,
) -> str:
    return (
        f"MODULE: {module_name}\n\n"
        f"QUESTION: {question.question_text}\n\n"
        f"REFERENCE ANSWER: {reference_answer}\n\n"
        f"STUDENT ANSWER: {student_answer.response}"
    )


def _run_rag_search(
    rag: GraphRAG,
    *,
    query_text: str,
    top_k: int,
    effective_search_ratio: int,
) -> dict[str, Any]:
    try:
        rag_result = rag.search(
            query_text=query_text,
            retriever_config={
                "top_k": top_k,
                "effective_search_ratio": effective_search_ratio,
            },
        )
        parsed = parse_grading_answer(rag_result.answer)
        parsed["raw_answer"] = rag_result.answer
        return parsed
    except Exception as exc:  # pragma: no cover - runtime service dependency
        return {"error": str(exc)}


def parse_grading_answer(answer_text: str) -> dict[str, Any]:
    try:
        data = json.loads(answer_text)
    except json.JSONDecodeError:
        data = {
            "score": _extract_score(answer_text),
            "verified_feedback": _extract_value(answer_text, "verified_feedback"),
            "feedback": _extract_value(answer_text, "feedback"),
            "rationale": _extract_value(answer_text, "rationale"),
        }

    score = data.get("score")
    if score is not None:
        data["score"] = quantize_score(float(score))
    return data


def quantize_score(score: float, increment: float = 0.125) -> float:
    step = Decimal(str(increment))
    value = Decimal(str(score))
    quantized = (value / step).quantize(Decimal("1"), rounding=ROUND_HALF_UP) * step
    if quantized < Decimal("0"):
        quantized = Decimal("0")
    if quantized > Decimal("1"):
        quantized = Decimal("1")
    return float(quantized)


def _extract_score(text: str) -> float | None:
    match = re.search(r'"score"\s*:\s*"?([0-9]*\.?[0-9]+)"?', text)
    if match:
        return float(match.group(1))
    return None


def _extract_value(text: str, key: str) -> str | None:
    match = re.search(rf'"{key}"\s*:\s*"([^"]+)"', text)
    if match:
        return match.group(1)
    return None


def _vector_result_formatter(record: neo4j.Record) -> RetrieverResultItem:
    text = record.get("text")
    if text is None:
        node = record.get("node")
        text = node.get("text") if node and hasattr(node, "get") else str(node)
    return RetrieverResultItem(
        content=str(text),
        metadata={"score": record.get("score")},
    )


def _graph_result_formatter(record: neo4j.Record) -> RetrieverResultItem:
    return RetrieverResultItem(
        content=str(record.get("info")),
        metadata={"score": record.get("score")},
    )


def supported_score_values() -> list[str]:
    return allowed_scores(0.125)
