# ana_agent/vectorstore.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional

from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings


@dataclass(frozen=True)
class VectorStoreBundle:
    """
    Holds the vectorstore and a convenience retriever.
    """
    store: Chroma
    retriever: object  # LangChain retriever interface (duck-typed)


def build_embeddings(settings) -> OpenAIEmbeddings:
    """
    Build the embedding function used by Chroma.
    IMPORTANT: When loading a persisted Chroma DB, you must pass the same
    kind of embedding function in order to query it properly.
    """
    if not settings.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is required for OpenAIEmbeddings.")

    # Keep default embedding model unless you have a reason to change it.
    # You can make this configurable later (OPENAI_EMBEDDINGS_MODEL).
    return OpenAIEmbeddings(openai_api_key=settings.openai_api_key)


def load_or_create_store(settings) -> VectorStoreBundle:
    """
    Load an existing persisted Chroma collection, or create it if missing.

    Uses:
      - settings.chroma_persist_dir
      - settings.chroma_collection
      - settings.retrieval_k
    """
    embeddings = build_embeddings(settings)

    store = Chroma(
        collection_name=settings.chroma_collection,
        embedding_function=embeddings,
        persist_directory=str(settings.chroma_persist_dir),
    )

    retriever = store.as_retriever(search_kwargs={"k": settings.retrieval_k})
    return VectorStoreBundle(store=store, retriever=retriever)


def upsert_texts(
    store: Chroma,
    texts: List[str],
    *,
    metadatas: Optional[List[dict]] = None,
    ids: Optional[List[str]] = None,
) -> None:
    """
    Add texts into the Chroma store.

    Notes:
      - For this bare-bones agent, texts are short "spec reminders" or
        "style constraints" snippets, not big documents.
      - Persistence is handled by Chroma when the process exits; if you want
        explicit persistence, you can call store.persist() (older patterns),
        but current langchain_chroma generally persists to persist_directory.
    """
    clean_texts = [t.strip() for t in texts if t and t.strip()]
    if not clean_texts:
        return

    store.add_texts(
        texts=clean_texts,
        metadatas=metadatas,
        ids=ids,
    )


def retrieve_snippets(retriever, query: str, k: Optional[int] = None) -> List[str]:
    """
    Retrieve top-k snippets as plain strings.
    Works with the retriever returned from store.as_retriever().
    """
    # If caller overrides k, rebuild search kwargs on the fly
    if k is not None:
        try:
            retriever.search_kwargs["k"] = k
        except Exception:
            pass

    docs = retriever.get_relevant_documents(query)
    return [d.page_content for d in docs if getattr(d, "page_content", None)]
