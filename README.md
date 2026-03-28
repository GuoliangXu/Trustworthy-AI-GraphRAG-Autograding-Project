# GraphRAG for Automated Short Answer Grading with Feedback

This folder turns the original notebook experiment into a cleaner, GitHub-ready GraphRAG project for the AAAI paper on explainable automated short answer grading with feedback.

The repository packages the notebook artifact, a minimal Python implementation, sample data, and result snapshots so the project is easier to share, cite, and continue developing.

Note: the paper title in this README is based on the latest local draft, `"GraphRAG for Automated Short Answer Grading with Feedback: Bridging Pedagogical Needs and Technical Capabilities"`.

![System overview](assets/figure1.png)

## What is included

- A cleaned project structure around the original notebook.
- Reusable Python modules for data processing, knowledge-graph building, and GraphRAG grading.
- A small sample dataset for smoke testing and demos.
- Result snapshots copied from the dissertation workspace.
- A short GitHub release checklist for public publishing.

## Project structure

```text
graphrag-aaai-autograding/
├── assets/
├── data/
├── docs/
├── notebooks/
├── results/
├── scripts/
└── src/graphrag_aaai_autograding/
```

## Quick start

1. Create and activate a Python 3.10+ virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Copy `.env.example` to `.env` and add your OpenAI and Neo4j credentials.
4. Inspect the sample bundle:

```bash
python scripts/run_sample.py show-sample
```

5. Build the knowledge graph from the sample data:

```bash
python scripts/run_sample.py build-graph --limit-questions 1
```

6. Grade the sample student answers with both Vector RAG and GraphRAG:

```bash
python scripts/run_sample.py grade-sample --limit-questions 1
```

## Notebook artifact

The original working notebook is preserved at:

- [notebooks/graphrag_autograding_demo.ipynb](/Users/guoliangxu/Documents/Research-stage/Aresearch-LLM-GraphRAG-Dissertation/newcode/graphrag-aaai-autograding/notebooks/graphrag_autograding_demo.ipynb)

It is included as the direct experimental artifact that motivated this project packaging.

## Result snapshots

Representative performance snapshots are available under:

- [results/rag_performance_summary.csv](/Users/guoliangxu/Documents/Research-stage/Aresearch-LLM-GraphRAG-Dissertation/newcode/graphrag-aaai-autograding/results/rag_performance_summary.csv)
- [results/enhanced_rag_performance_summary.csv](/Users/guoliangxu/Documents/Research-stage/Aresearch-LLM-GraphRAG-Dissertation/newcode/graphrag-aaai-autograding/results/enhanced_rag_performance_summary.csv)
- [results/classification_metrics_summary.csv](/Users/guoliangxu/Documents/Research-stage/Aresearch-LLM-GraphRAG-Dissertation/newcode/graphrag-aaai-autograding/results/classification_metrics_summary.csv)

The current local summaries show GraphRAG performing competitively with vector-only RAG on the included unseen-answer and unseen-question evaluations, while the paper positions the graph approach around traceability, pedagogical alignment, and explainability.

![Performance snapshot](assets/rag_performance_aaai.png)

## Data note

This public-facing project includes only a lightweight sample bundle in [data/sample_records.json](/Users/guoliangxu/Documents/Research-stage/Aresearch-LLM-GraphRAG-Dissertation/newcode/graphrag-aaai-autograding/data/sample_records.json). The code is structured so you can swap in the full parquet-based short-answer dataset used in the experiments.


