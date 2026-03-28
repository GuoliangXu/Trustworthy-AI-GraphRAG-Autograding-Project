from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from .data import dataset_summary, load_processed_dataset_json


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="graphrag-aaai",
        description="Smoke-test and demo utilities for the AAAI GraphRAG autograding project.",
    )
    parser.add_argument(
        "--data",
        default="data/sample_records.json",
        help="Path to a processed JSON sample bundle.",
    )
    parser.add_argument(
        "--env-file",
        default=".env",
        help="Path to the environment file with OpenAI and Neo4j credentials.",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    show_parser = subparsers.add_parser("show-sample", help="Print a quick sample summary.")
    show_parser.add_argument("--limit-questions", type=int, default=3)

    build_parser = subparsers.add_parser("build-graph", help="Build a KG from the sample bundle.")
    build_parser.add_argument("--limit-questions", type=int, default=1)

    grade_parser = subparsers.add_parser(
        "grade-sample",
        help="Run vector-RAG and graph-RAG grading on the sample bundle.",
    )
    grade_parser.add_argument("--limit-questions", type=int, default=1)
    grade_parser.add_argument("--top-k", type=int, default=5)
    grade_parser.add_argument("--effective-search-ratio", type=int, default=2)
    grade_parser.add_argument("--max-feedback-words", type=int, default=50)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    data_path = Path(args.data)
    processed_data = load_processed_dataset_json(data_path)

    if args.command == "show-sample":
        summary = dataset_summary(processed_data)
        print(json.dumps(summary, indent=2))
        shown = 0
        for module_name, questions in processed_data.items():
            for question_id, question in questions.items():
                print(
                    json.dumps(
                        {
                            "module": module_name,
                            "question_id": question_id,
                            "question_text": question.question_text,
                            "reference_answers": len(question.reference_answers),
                            "student_answers": len(question.student_answers),
                        },
                        indent=2,
                    )
                )
                shown += 1
                if shown >= args.limit_questions:
                    return 0
        return 0

    from .config import Settings
    from .pipeline import (
        build_driver,
        build_kg_pipelines,
        build_knowledge_graph,
        build_rag_systems,
        ensure_vector_index,
        grade_processed_dataset,
    )

    settings = Settings.from_env(args.env_file)
    driver = build_driver(settings)
    try:
        if args.command == "build-graph":
            knowledge_pipeline, grading_pipeline = build_kg_pipelines(settings, driver)
            summary = asyncio.run(
                build_knowledge_graph(
                    processed_data,
                    kg_builder_knowledge=knowledge_pipeline,
                    kg_builder_grading=grading_pipeline,
                    limit_questions=args.limit_questions,
                )
            )
            print(json.dumps(summary, indent=2))
            return 0

        if args.command == "grade-sample":
            ensure_vector_index(driver, settings)
            vector_rag, graph_rag = build_rag_systems(
                settings,
                driver,
                max_feedback_words=args.max_feedback_words,
            )
            results = grade_processed_dataset(
                processed_data,
                vector_rag=vector_rag,
                graph_rag=graph_rag,
                limit_questions=args.limit_questions,
                top_k=args.top_k,
                effective_search_ratio=args.effective_search_ratio,
            )
            print(json.dumps(results, indent=2))
            return 0

    finally:
        driver.close()

    return 0
