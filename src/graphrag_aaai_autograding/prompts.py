from __future__ import annotations

from decimal import Decimal

from neo4j_graphrag.generation import RagTemplate


KNOWLEDGE_PROMPT_TEMPLATE = """
You are an educational assessment expert tasked with extracting key concepts and expected knowledge from a question and its reference answer.

Extract entities (nodes), assign their type, and extract relationships between them.
The relationship direction must go from the start node to the end node.

Return only JSON in the following format:
{{"nodes": [{{"id": "0", "label": "EntityType", "properties": {{"name": "entity name"}}}}], "relationships": [{{"type": "RELATIONSHIP_TYPE", "start_node_id": "0", "end_node_id": "1", "properties": {{"details": "relationship details"}}}}]}}

- Use only information from the input text.
- Do not invent entities or relations that are unsupported by the input.
- If the input is empty, return an empty JSON object with empty lists.
- Build a graph that helps an AI grader understand concepts, expected components, and pedagogical structure.

Use only the following nodes and relationships:
{schema}

Examples:
{examples}

Input text:
{text}
""".strip()


GRADING_PROMPT_TEMPLATE = """
You are an educational assessment expert tasked with extracting grading logic from student answers, instructor feedback, and verified labels.

Extract entities (nodes), assign their type, and extract relationships between them.
The relationship direction must go from the start node to the end node.

Return only JSON in the following format:
{{"nodes": [{{"id": "0", "label": "EntityType", "properties": {{"name": "entity name"}}}}], "relationships": [{{"type": "RELATIONSHIP_TYPE", "start_node_id": "0", "end_node_id": "1", "properties": {{"details": "relationship details"}}}}]}}

- Use only information from the input text.
- Do not invent grading criteria that are unsupported by the input.
- If the input is empty, return an empty JSON object with empty lists.
- Build a graph that helps an AI grader understand common mistakes, improvement patterns, score cues, and feedback strategies.

Use only the following nodes and relationships:
{schema}

Examples:
{examples}

Input text:
{text}
""".strip()


def allowed_scores(score_increment: float = 0.125) -> list[str]:
    step = Decimal(str(score_increment))
    value = Decimal("0.0")
    scores: list[str] = []
    while value <= Decimal("1.0"):
        normalized = value.normalize()
        scores.append(format(normalized, "f"))
        value += step
    return scores


def build_grading_rag_template(
    *,
    score_increment: float = 0.125,
    max_feedback_words: int = 50,
) -> RagTemplate:
    score_scale = ", ".join(allowed_scores(score_increment))
    template = f"""
You are an educational assessment expert evaluating a student's short answer.

Use the retrieved context as traceable evidence for your judgment.

# Question bundle
{{query_text}}

# Retrieved context
{{context}}

# Output requirements
- Return one JSON object and nothing else.
- The `score` must be one of: {score_scale}.
- The `verified_feedback` must be one of: "Correct", "Partially Correct", "Incorrect".
- The `feedback` must be concise, concrete, and no more than {max_feedback_words} words.
- The `rationale` should briefly explain which retrieved concepts or grading cues mattered most.

# JSON schema
{{
  "score": "one value from the allowed score scale",
  "verified_feedback": "Correct | Partially Correct | Incorrect",
  "feedback": "concise pedagogical feedback",
  "rationale": "brief evidence-grounded explanation"
}}
""".strip()
    return RagTemplate(template=template)
