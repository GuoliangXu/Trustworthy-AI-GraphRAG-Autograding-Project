from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd


@dataclass(slots=True)
class StudentAnswerRecord:
    student_id: str
    response: str
    feedback: str
    score: float
    verification: str


@dataclass(slots=True)
class QuestionRecord:
    question_id: str
    question_text: str
    reference_answers: list[str]
    student_answers: list[StudentAnswerRecord]


ProcessedDataset = dict[str, dict[str, QuestionRecord]]


def filter_valid_scores(df: "pd.DataFrame") -> "pd.DataFrame":
    return df[(df["score"] >= 0) & (df["score"] <= 1) & (df["score"].notna())].copy()


def question_id_for(question_text: str) -> str:
    return hashlib.md5(question_text.encode("utf-8")).hexdigest()[:8]


def process_short_answer_dataframe(
    df: "pd.DataFrame",
    *,
    module_name: str = "communication_networks",
) -> ProcessedDataset:
    processed: ProcessedDataset = {}
    processed[module_name] = {}

    for question_text, group in df.groupby("question"):
        question_id = question_id_for(question_text)
        reference_answers = [
            str(answer) for answer in group["reference_answer"].dropna().unique().tolist()
        ]
        student_answers = [
            StudentAnswerRecord(
                student_id=str(row["id"]),
                response=str(row["provided_answer"]),
                feedback=str(row["answer_feedback"]),
                score=float(row["score"]),
                verification=str(row["verification_feedback"]),
            )
            for _, row in group.iterrows()
        ]
        processed[module_name][question_id] = QuestionRecord(
            question_id=question_id,
            question_text=str(question_text),
            reference_answers=reference_answers,
            student_answers=student_answers,
        )

    return processed


def load_hf_parquet_split(
    split_path: str,
    *,
    dataset_name: str = "Short-Answer-Feedback/saf_communication_networks_english",
) -> "pd.DataFrame":
    import pandas as pd

    return pd.read_parquet(f"hf://datasets/{dataset_name}/{split_path}")


def load_processed_dataset_json(path: str | Path) -> ProcessedDataset:
    payload = json.loads(Path(path).read_text())
    processed: ProcessedDataset = {}
    for module_name, questions in payload.items():
        processed[module_name] = {}
        for question_id, question in questions.items():
            processed[module_name][question_id] = QuestionRecord(
                question_id=question_id,
                question_text=question["question_text"],
                reference_answers=[
                    item["content"] if isinstance(item, dict) else str(item)
                    for item in question["reference_answers"]
                ],
                student_answers=[
                    StudentAnswerRecord(
                        student_id=str(answer["student_id"]),
                        response=str(answer["response"]),
                        feedback=str(answer["feedback"]),
                        score=float(answer["score"]),
                        verification=str(answer["verification"]),
                    )
                    for answer in question["student_answers"]
                ],
            )
    return processed


def dataset_summary(processed_data: ProcessedDataset) -> dict[str, int]:
    questions = 0
    student_answers = 0
    for module_questions in processed_data.values():
        questions += len(module_questions)
        for question in module_questions.values():
            student_answers += len(question.student_answers)
    return {
        "modules": len(processed_data),
        "questions": questions,
        "student_answers": student_answers,
    }
