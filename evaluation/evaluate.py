"""Run retrieval and answer-quality evaluation over the test set.

Retrieval is scored with MRR / nDCG / keyword coverage (metrics.py).
Answer quality is scored 1-5 on accuracy, completeness, and relevance by an
LLM-as-judge (the JUDGE_MODEL), comparing the generated answer to the reference.
"""

import json
import sys
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).parent.parent))

import config  # noqa: E402
from evaluation.metrics import score_retrieval  # noqa: E402
from evaluation.test import TestQuestion, load_tests  # noqa: E402
from llm import structured  # noqa: E402
from rag.answer import answer_question, fetch_context  # noqa: E402


class RetrievalResult(BaseModel):
    mrr: float
    ndcg: float
    keywords_found: int
    total_keywords: int
    coverage: float


class AnswerResult(BaseModel):
    """LLM-as-a-judge evaluation of answer quality."""

    feedback: str = Field(description="Concise feedback comparing answer to the reference")
    accuracy: float = Field(
        description="Factual correctness vs reference. 1 (wrong) to 5 (perfect). Any wrong answer scores 1."
    )
    completeness: float = Field(
        description="Coverage of all aspects from the reference. 1 (missing key info) to 5 (fully complete)."
    )
    relevance: float = Field(
        description="Directly answers the question with no extra info. 1 (off-topic) to 5 (ideal)."
    )


def evaluate_retrieval(test: TestQuestion) -> RetrievalResult:
    docs = fetch_context(test.question)
    scores = score_retrieval(test.keywords, docs, k=config.RETRIEVAL_K)
    return RetrievalResult(**scores)


def evaluate_answer(test: TestQuestion) -> tuple[AnswerResult, str]:
    generated, _docs = answer_question(test.question)
    judge_messages = [
        {
            "role": "system",
            "content": (
                "You are an expert evaluator assessing answer quality. Compare the generated "
                "answer to the reference answer. Only give 5/5 for perfect answers. If the answer "
                "is factually wrong, accuracy must be 1."
            ),
        },
        {
            "role": "user",
            "content": f"""Question:
{test.question}

Generated Answer:
{generated}

Reference Answer:
{test.reference_answer}

Score the generated answer 1 (very poor) to 5 (ideal) on:
1. Accuracy  - factual correctness vs the reference (wrong => 1).
2. Completeness - covers all info in the reference.
3. Relevance - directly answers the question, no extra info.
Provide brief feedback and the three scores.""",
        },
    ]
    result = structured(judge_messages, AnswerResult, model=config.JUDGE_MODEL)
    return result, generated


def evaluate_all_retrieval(tests=None):
    """Yield (test, RetrievalResult, progress) for each test."""
    tests = tests or load_tests()
    for i, test in enumerate(tests):
        yield test, evaluate_retrieval(test), (i + 1) / len(tests)


def evaluate_all_answers(tests=None):
    """Yield (test, AnswerResult, generated_answer, progress) for each test."""
    tests = tests or load_tests()
    for i, test in enumerate(tests):
        result, generated = evaluate_answer(test)
        yield test, result, generated, (i + 1) / len(tests)


def save_report(kind: str, rows: list[dict], aggregates: dict) -> Path:
    """Persist evaluation results to reports/ as a timestamped JSON file."""
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = config.REPORTS_DIR / f"{kind}-{ts}.json"
    payload = {
        "kind": kind,
        "timestamp": ts,
        "model": config.LLM_MODEL,
        "judge_model": config.JUDGE_MODEL,
        "rag_mode": config.RAG_MODE,
        "aggregates": aggregates,
        "rows": rows,
    }
    path.write_text(json.dumps(payload, indent=2))
    return path
