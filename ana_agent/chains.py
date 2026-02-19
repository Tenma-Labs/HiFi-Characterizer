# ana_agent/chains.py
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from .prompts import PromptBundle, format_retrieved_snippets


@dataclass(frozen=True)
class ChainDeps:
    """
    Dependencies the chain needs at runtime.
    - llm: a LangChain chat model (e.g., ChatOpenAI)
    - retriever: optional retriever with get_relevant_documents(query)
    """
    llm: Any
    retriever: Optional[Any] = None


@dataclass(frozen=True)
class ChainResult:
    final: str
    draft: str
    guardrailed: str
    retrieved_snippets: List[str]


def _safe_first_question_only(user_text: str) -> str:
    """
    If user submits multiple questions, we answer only the first.
    Keep it simple: split on '?' and common separators.
    """
    text = (user_text or "").strip()
    if not text:
        return text

    # If there's a '?', keep up to the first one.
    qpos = text.find("?")
    if qpos != -1:
        return text[: qpos + 1].strip()

    # Otherwise, split on newlines/semicolons if obvious multi-part.
    for sep in ["\n", ";"]:
        if sep in text:
            return text.split(sep, 1)[0].strip()

    return text


async def _retrieve_snippets(retriever: Any, query: str, k: int = 4) -> List[str]:
    """
    Run blocking retrieval off the event loop (safe for console + any future adapters).
    """
    def _get() -> List[str]:
        # Most retrievers accept k at creation; we keep it simple and slice.
        docs = retriever.get_relevant_documents(query)
        return [d.page_content for d in docs[:k] if getattr(d, "page_content", None)]

    return await asyncio.to_thread(_get)


def build_ana_chain(deps: ChainDeps, bundle: PromptBundle):
    """
    Returns an async function: run_turn(user_question: str) -> ChainResult

    Stage plan (4-stage):
      1) Retrieval pack (optional): create a retrieved snippets string
      2) Draft: answer as Ana, only what was asked
      3) Guardrail rewrite: enforce no diagnosis, no extra info, one-question-at-a-time
      4) Final polish: tighten voice while keeping constraints

    Uses LangChain runnable composition with `|` (RunnableSequence). :contentReference[oaicite:1]{index=1}
    """

    parser = StrOutputParser()

    # Stage 2: Draft
    stage2_prompt = ChatPromptTemplate.from_messages([
        ("system", "{patient_spec}\n\n{rules}\n\n" + bundle.stages.stage2_draft_system),
        ("user", "{user_question}")
    ])

    stage2_chain = stage2_prompt | deps.llm | parser

    # Stage 3: Guardrail rewrite
    stage3_prompt = ChatPromptTemplate.from_messages([
        ("system", "{patient_spec}\n\n{rules}\n\n" + bundle.stages.stage3_guardrail_system),
        ("user", "Question: {user_question}\n\nRetrieved (if any):\n{retrieved}\n\nDraft:\n{draft}")
    ])

    stage3_chain = stage3_prompt | deps.llm | parser

    # Stage 4: Final polish
    stage4_prompt = ChatPromptTemplate.from_messages([
        ("system", "{patient_spec}\n\n{rules}\n\n" + bundle.stages.stage4_polish_system),
        ("user", "{guardrailed}")
    ])

    stage4_chain = stage4_prompt | deps.llm | parser

    async def run_turn(user_question: str) -> ChainResult:
        # Enforce "answer only first question" at the input boundary.
        question = _safe_first_question_only(user_question)

        retrieved_snippets: List[str] = []
        if deps.retriever is not None:
            try:
                retrieved_snippets = await _retrieve_snippets(deps.retriever, question, k=4)
            except Exception:
                # Retrieval is optional; don't fail the whole turn.
                retrieved_snippets = []

        retrieved_str = format_retrieved_snippets(retrieved_snippets)

        # Stage 2
        draft = await stage2_chain.ainvoke({
            "patient_spec": bundle.patient_spec,
            "rules": bundle.rules,
            "user_question": question,
        })

        # Stage 3
        guardrailed = await stage3_chain.ainvoke({
            "patient_spec": bundle.patient_spec,
            "rules": bundle.rules,
            "user_question": question,
            "retrieved": retrieved_str,
            "draft": draft,
        })

        # Stage 4
        final = await stage4_chain.ainvoke({
            "patient_spec": bundle.patient_spec,
            "rules": bundle.rules,
            "guardrailed": guardrailed,
        })

        # Final hard trim
        final = (final or "").strip()
        return ChainResult(
            final=final,
            draft=(draft or "").strip(),
            guardrailed=(guardrailed or "").strip(),
            retrieved_snippets=retrieved_snippets,
        )

    return run_turn
