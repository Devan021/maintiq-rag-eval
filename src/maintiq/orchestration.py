from __future__ import annotations

from typing import TypedDict

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, StateGraph

from maintiq.guardrails import (
    GuardrailDecision,
    classify_query,
    evidence_is_sufficient,
    unsupported_citations,
)
from maintiq.observability import langfuse_callbacks
from maintiq.retrieval import HybridRetriever, RetrievalHit
from maintiq.settings import Settings, get_settings
from maintiq.utils import compact_text, normalize_asset_id


class RAGState(TypedDict, total=False):
    query: str
    asset_id: str | None
    decision: GuardrailDecision
    hits: list[RetrievalHit]
    answer: str
    citations: list[str]
    confidence: float
    blocked_reason: str | None


class AnswerGenerator:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def generate(self, query: str, hits: list[RetrievalHit]) -> str:
        if self.settings.chat_provider == "openai":
            return self._generate_openai(query, hits)
        return self._generate_extractive(query, hits)

    def _generate_openai(self, query: str, hits: list[RetrievalHit]) -> str:
        if not self.settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is required when CHAT_PROVIDER=openai")
        from langchain_openai import ChatOpenAI

        context = "\n\n".join(f"[{hit.citation}]\n{hit.content}" for hit in hits)
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a maintenance RAG assistant. Answer only from the supplied context. "
                    "Cite every operational claim with bracketed citations exactly as shown. "
                    "If the context is insufficient, say what is missing. "
                    "Never recommend bypassing "
                    "lockout, guards, alarms, or interlocks.",
                ),
                (
                    "human",
                    "Question: {query}\n\nRetrieved context:\n{context}\n\nAnswer:",
                ),
            ]
        )
        llm = ChatOpenAI(
            model=self.settings.openai_chat_model,
            temperature=0,
            api_key=self.settings.openai_api_key,
        )
        chain = prompt | llm | StrOutputParser()
        return chain.invoke(
            {"query": query, "context": context},
            config={"callbacks": langfuse_callbacks(self.settings)},
        )

    def _generate_extractive(self, query: str, hits: list[RetrievalHit]) -> str:
        del query
        bullets = []
        for hit in hits[:3]:
            bullets.append(f"- {compact_text(hit.content, 420)} [{hit.citation}]")
        return (
            "Based on the retrieved maintenance sources:\n"
            + "\n".join(bullets)
            + "\n\nOperational guardrail: verify the asset id, follow lockout/tagout, "
            "and escalate to a qualified technician if the source procedure does not "
            "cover the condition."
        )


class MaintIQOrchestrator:
    def __init__(
        self,
        settings: Settings | None = None,
        retriever: HybridRetriever | None = None,
        generator: AnswerGenerator | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.retriever = retriever or HybridRetriever(self.settings)
        self.generator = generator or AnswerGenerator(self.settings)
        self.graph = self._build_graph()

    def answer(self, query: str, asset_id: str | None = None) -> RAGState:
        state: RAGState = {
            "query": query,
            "asset_id": normalize_asset_id(asset_id),
        }
        return self.graph.invoke(state)

    def _build_graph(self):
        graph = StateGraph(RAGState)
        graph.add_node("route", self._route)
        graph.add_node("retrieve", self._retrieve)
        graph.add_node("generate", self._generate)
        graph.add_node("validate", self._validate)
        graph.set_entry_point("route")
        graph.add_conditional_edges(
            "route",
            self._route_next,
            {"blocked": END, "retrieve": "retrieve"},
        )
        graph.add_edge("retrieve", "generate")
        graph.add_edge("generate", "validate")
        graph.add_edge("validate", END)
        return graph.compile()

    def _route(self, state: RAGState) -> RAGState:
        decision = classify_query(state["query"], state.get("asset_id"))
        if not decision.allowed:
            state["answer"] = decision.reason
            state["blocked_reason"] = decision.reason
            state["citations"] = []
            state["confidence"] = 0.0
        state["decision"] = decision
        return state

    def _route_next(self, state: RAGState) -> str:
        return "retrieve" if state["decision"].allowed else "blocked"

    def _retrieve(self, state: RAGState) -> RAGState:
        state["hits"] = self.retriever.retrieve(
            state["query"],
            asset_id=state.get("asset_id"),
        )
        return state

    def _generate(self, state: RAGState) -> RAGState:
        hits = state.get("hits", [])
        if not evidence_is_sufficient(hits, self.settings):
            state["answer"] = (
                "I do not have enough grounded maintenance evidence to answer this. "
                "Add the relevant SOP, manual section, or asset metadata and rerun ingestion."
            )
            state["citations"] = []
            state["confidence"] = 0.0
            return state
        state["answer"] = self.generator.generate(state["query"], hits)
        state["citations"] = [hit.citation for hit in hits]
        state["confidence"] = min(0.95, round(hits[0].rrf_score * 20, 3))
        return state

    def _validate(self, state: RAGState) -> RAGState:
        hits = state.get("hits", [])
        unsupported = unsupported_citations(state.get("answer", ""), hits)
        if unsupported:
            state["answer"] = (
                "The generated answer referenced unsupported citations, so it was blocked. "
                f"Unsupported citations: {', '.join(unsupported)}"
            )
            state["blocked_reason"] = "Unsupported citation emitted by generator."
            state["confidence"] = 0.0
        return state
