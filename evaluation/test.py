"""Test question schema and loader."""

import json
import sys
from pathlib import Path

from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).parent.parent))

import config  # noqa: E402


class TestQuestion(BaseModel):
    """A test question with expected keywords and a reference answer."""

    question: str = Field(description="The question to ask the RAG system")
    keywords: list[str] = Field(description="Keywords that should appear in retrieved context")
    reference_answer: str = Field(description="The reference answer for this question")
    category: str = Field(description="Question category, e.g. direct_fact, temporal, spanning")


def load_tests(path: Path | None = None) -> list[TestQuestion]:
    """Load test questions from the JSONL dataset."""
    path = path or config.TESTS_FILE
    tests = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                tests.append(TestQuestion(**json.loads(line)))
    return tests
