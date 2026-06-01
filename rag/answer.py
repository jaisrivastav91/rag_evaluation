"""RAG answering pipeline.

Two modes, selected by config.RAG_MODE:
  - "simple"   : retrieve top-k chunks, then answer.
  - "advanced" : rewrite the query, retrieve for both original + rewritten,
                 merge, LLM-rerank, then answer with the top chunks.

Retrieval uses the local Chroma store; generation/rewrite/rerank go through
litellm so the LLM provider is fully configurable.
"""

import sys
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).parent.parent))

import config  # noqa: E402
from llm import chat, structured  # noqa: E402

SYSTEM_PROMPT = """You are a knowledgeable, friendly assistant representing the company Insurellm.
You are chatting with a user about Insurellm.
Use the given context to answer the question. Your answer is evaluated for accuracy,
relevance and completeness, so answer only what is asked and answer it fully.
If the answer is not in the context, say you don't know.

Context:
{context}
"""

_vectorstore = None


def _get_vectorstore() -> Chroma:
    global _vectorstore
    if _vectorstore is None:
        if not config.VECTOR_DB.exists():
            raise RuntimeError(
                f"No vector store at {config.VECTOR_DB}. Run `python cli.py ingest` first."
            )
        _vectorstore = Chroma(
            persist_directory=str(config.VECTOR_DB),
            embedding_function=config.get_embeddings(),
        )
    return _vectorstore


# --- Simple retrieval ---------------------------------------------------------
def _retrieve(query: str, k: int) -> list[Document]:
    return _get_vectorstore().similarity_search(query, k=k)


# --- Advanced retrieval helpers ----------------------------------------------
class RankOrder(BaseModel):
    order: list[int] = Field(
        description="Chunk ids ordered from most to least relevant to the question"
    )


def _rewrite_query(question: str, history: list[dict]) -> str:
    prompt = f"""You are about to search a knowledge base to answer a user's question about Insurellm.
Conversation so far: {history}
Current question: {question}

Respond ONLY with a short, specific search query most likely to surface relevant content."""
    return chat([{"role": "user", "content": prompt}]).strip()


def _merge(a: list[Document], b: list[Document]) -> list[Document]:
    seen = {d.page_content for d in a}
    merged = list(a)
    for d in b:
        if d.page_content not in seen:
            merged.append(d)
            seen.add(d.page_content)
    return merged


def _rerank(question: str, chunks: list[Document]) -> list[Document]:
    system = (
        "You are a document re-ranker. Given a question and numbered chunks, "
        "rank ALL chunk ids from most to least relevant to the question."
    )
    user = f"Question:\n{question}\n\nChunks:\n"
    for i, chunk in enumerate(chunks, start=1):
        user += f"# CHUNK ID {i}:\n{chunk.page_content}\n\n"
    user += "Reply only with the reranked list of all chunk ids."
    try:
        result = structured(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            RankOrder,
            model=config.LLM_MODEL,
        )
        ranked = [chunks[i - 1] for i in result.order if 1 <= i <= len(chunks)]
        # Append any chunk the model dropped so we never lose context.
        ranked += [c for c in chunks if c not in ranked]
        return ranked
    except Exception:
        return chunks  # fall back to retrieval order if reranking fails


def fetch_context(question: str, history: list[dict] | None = None) -> list[Document]:
    """Return the context documents for a question, honoring the configured mode."""
    history = history or []
    if config.RAG_MODE == "advanced":
        rewritten = _rewrite_query(question, history)
        docs_a = _retrieve(question, config.RERANK_RETRIEVAL_K)
        docs_b = _retrieve(rewritten, config.RERANK_RETRIEVAL_K)
        merged = _merge(docs_a, docs_b)
        return _rerank(question, merged)[: config.RETRIEVAL_K]
    return _retrieve(question, config.RETRIEVAL_K)


def _combined_question(question: str, history: list[dict]) -> str:
    prior = "\n".join(m["content"] for m in history if m["role"] == "user")
    return (prior + "\n" + question).strip()


def answer_question(
    question: str, history: list[dict] | None = None
) -> tuple[str, list[Document]]:
    """Answer a question with RAG; return (answer, context_documents)."""
    history = history or []
    docs = fetch_context(_combined_question(question, history), history)
    context = "\n\n".join(
        f"Source: {d.metadata.get('source', d.metadata.get('doc_type', 'unknown'))}\n{d.page_content}"
        for d in docs
    )
    messages = [{"role": "system", "content": SYSTEM_PROMPT.format(context=context)}]
    messages += history
    messages.append({"role": "user", "content": question})
    return chat(messages), docs
