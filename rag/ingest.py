"""Build the vector store from the Insurellm knowledge base.

Loads every markdown file, splits into overlapping chunks, embeds them with the
configured embeddings model, and persists them to a local Chroma database.
"""

import sys
from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Allow running as a script (`python rag/ingest.py`) as well as a module.
sys.path.insert(0, str(Path(__file__).parent.parent))

import config  # noqa: E402


def fetch_documents():
    """Load all markdown docs, tagging each with its folder name as doc_type."""
    documents = []
    for folder in config.KNOWLEDGE_BASE.iterdir():
        if not folder.is_dir():
            continue
        doc_type = folder.name
        loader = DirectoryLoader(
            str(folder),
            glob="**/*.md",
            loader_cls=TextLoader,
            loader_kwargs={"encoding": "utf-8"},
        )
        for doc in loader.load():
            doc.metadata["doc_type"] = doc_type
            documents.append(doc)
    print(f"Loaded {len(documents)} documents from {config.KNOWLEDGE_BASE}")
    return documents


def create_chunks(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP
    )
    chunks = splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunks")
    return chunks


def create_embeddings(chunks):
    embeddings = config.get_embeddings()
    db_name = str(config.VECTOR_DB)

    if config.VECTOR_DB.exists():
        Chroma(persist_directory=db_name, embedding_function=embeddings).delete_collection()

    vectorstore = Chroma.from_documents(
        documents=chunks, embedding=embeddings, persist_directory=db_name
    )

    collection = vectorstore._collection
    count = collection.count()
    sample = collection.get(limit=1, include=["embeddings"])["embeddings"][0]
    print(f"Stored {count:,} vectors with {len(sample):,} dimensions in {db_name}")
    return vectorstore


def ingest():
    documents = fetch_documents()
    chunks = create_chunks(documents)
    create_embeddings(chunks)
    print("Ingestion complete")


if __name__ == "__main__":
    ingest()
