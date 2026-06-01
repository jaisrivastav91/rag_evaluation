"""Central configuration for the RAG evaluation project.

All knobs are read from environment variables (see .env.example) so the same
codebase runs against local Llama 3.2 (the default, no API key required) or a
hosted provider like OpenAI / Anthropic just by editing .env.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(override=True)

BASE_DIR = Path(__file__).parent

# --- Paths --------------------------------------------------------------------
KNOWLEDGE_BASE = Path(os.getenv("KNOWLEDGE_BASE", BASE_DIR / "knowledge-base"))
VECTOR_DB = Path(os.getenv("VECTOR_DB", BASE_DIR / "vector_db"))
TESTS_FILE = Path(os.getenv("TESTS_FILE", BASE_DIR / "evaluation" / "tests.jsonl"))
REPORTS_DIR = Path(os.getenv("REPORTS_DIR", BASE_DIR / "reports"))

# --- Models -------------------------------------------------------------------
# litellm-style model strings: "ollama/llama3.2", "openai/gpt-4.1-nano",
# "anthropic/claude-haiku-4-5", etc.
LLM_MODEL = os.getenv("LLM_MODEL", "ollama/llama3.2")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "ollama/llama3.2")
TEMPERATURE = float(os.getenv("TEMPERATURE", "0"))

# Where the local Ollama server lives (litellm reads this automatically).
OLLAMA_API_BASE = os.getenv("OLLAMA_API_BASE", "http://localhost:11434")
os.environ.setdefault("OLLAMA_API_BASE", OLLAMA_API_BASE)

# --- Embeddings ---------------------------------------------------------------
# "huggingface" -> local all-MiniLM-L6-v2 (no API key needed, the default)
# "openai"      -> OpenAI embeddings (requires OPENAI_API_KEY)
EMBEDDINGS = os.getenv("EMBEDDINGS", "huggingface").lower()
HF_EMBED_MODEL = os.getenv("HF_EMBED_MODEL", "all-MiniLM-L6-v2")
OPENAI_EMBED_MODEL = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-large")

# --- Retrieval / chunking -----------------------------------------------------
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))
RETRIEVAL_K = int(os.getenv("RETRIEVAL_K", "10"))

# RAG pipeline: "simple" (retrieve -> answer) or "advanced"
# (query rewrite -> dual retrieval -> LLM rerank -> answer).
RAG_MODE = os.getenv("RAG_MODE", "simple").lower()
# Advanced mode only: how many to retrieve before reranking down to RETRIEVAL_K.
RERANK_RETRIEVAL_K = int(os.getenv("RERANK_RETRIEVAL_K", "20"))


def get_embeddings():
    """Return a LangChain embeddings object based on the EMBEDDINGS setting."""
    if EMBEDDINGS == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model=OPENAI_EMBED_MODEL)

    # Default: fully local, no API key required.
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=HF_EMBED_MODEL)


def summary() -> str:
    """Human-readable summary of the active configuration."""
    embed = OPENAI_EMBED_MODEL if EMBEDDINGS == "openai" else HF_EMBED_MODEL
    return (
        f"RAG model     : {LLM_MODEL}\n"
        f"Judge model   : {JUDGE_MODEL}\n"
        f"Embeddings    : {EMBEDDINGS} ({embed})\n"
        f"RAG mode      : {RAG_MODE}\n"
        f"Retrieval k   : {RETRIEVAL_K}\n"
        f"Vector DB     : {VECTOR_DB}\n"
        f"Knowledge base: {KNOWLEDGE_BASE}"
    )
