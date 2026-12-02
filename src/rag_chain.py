from dataclasses import dataclass, field

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

from src.config import DEFAULT_TOP_K, MAX_HISTORY_TURNS, MIN_SIMILARITY_SCORE
from src.vector_store import retrieve_with_scores

REWRITE_PROMPT = PromptTemplate.from_template(
    "Rewrite the follow-up into a short standalone question using only words from the prior turn.\n"
    "Example:\n"
    "Prior question: What is the storage limit for Starter accounts?\n"
    "Follow-up: What about Pro accounts?\n"
    "Standalone question: What is the storage limit for Pro accounts?\n\n"
    "Prior question: {last_question}\n"
    "Follow-up: {question}\n"
    "Standalone question:"
)

QA_PROMPT = PromptTemplate.from_template(
    "Read the context carefully and answer the question in one complete, factual sentence. "
    "Include exact numbers, limits, or commands when present. "
    "If the context does not answer the question, reply: Insufficient information in the context.\n\n"
    "Context:\n{context}\n\n"
    "Question: {question}\n"
    "Answer:"
)


@dataclass
class Citation:
    index: int
    source: str
    section: str
    chunk_id: int
    similarity: float
    excerpt: str


@dataclass
class RAGResponse:
    question: str
    standalone_query: str
    answer: str
    citations: list[Citation] = field(default_factory=list)
    grounded: bool = True

    def format_with_citations(self) -> str:
        if not self.citations:
            return self.answer
        lines = [self.answer, "", "Sources:"]
        for c in self.citations:
            lines.append(
                f"[{c.index}] {c.source} | {c.section} "
                f"(chunk={c.chunk_id}, sim={c.similarity:.3f})"
            )
        return "\n".join(lines)


class ConversationalRAG:
    """
    Retrieval-Augmented Generation assistant with sliding-window conversational
    memory, history-aware query reformulation, and source citations.
    """

    def __init__(
        self,
        vector_store,
        llm,
        top_k: int = DEFAULT_TOP_K,
        min_similarity: float = MIN_SIMILARITY_SCORE,
        max_history_turns: int = MAX_HISTORY_TURNS,
    ) -> None:
        self.vector_store = vector_store
        self.llm = llm
        self.top_k = top_k
        self.min_similarity = min_similarity
        self.max_history_turns = max_history_turns
        self.history: list[tuple[str, str]] = []

        runnable_llm = llm.as_runnable()
        self.rewrite_chain = REWRITE_PROMPT | runnable_llm | StrOutputParser()
        self.qa_chain = QA_PROMPT | runnable_llm | StrOutputParser()

    def clear_memory(self) -> None:
        self.history.clear()

    def _format_history(self) -> str:
        if not self.history:
            return ""
        recent = self.history[-self.max_history_turns :]
        return "\n".join(f"User: {q}\nAssistant: {a}" for q, a in recent)

    def build_standalone_query(self, question: str) -> str:
        if not self.history:
            return question
        last_question = self.history[-1][0]
        rewritten = self.rewrite_chain.invoke(
            {"last_question": last_question, "question": question}
        ).strip()

        # Guard against small-model hallucination during query rewriting
        allowed_digits = set(ch for ch in (last_question + question) if ch.isdigit())
        rewritten_digits = set(ch for ch in rewritten if ch.isdigit())
        if (
            len(rewritten) < 6
            or len(rewritten) > len(last_question) + len(question) + 25
            or not rewritten_digits.issubset(allowed_digits)
            or rewritten.lower() == question.lower()
        ):
            return f"{last_question} {question}"

        follow_tokens = [w.strip("?.!,") for w in question.split() if len(w.strip("?.!,")) > 3]
        if any(tok.lower() not in rewritten.lower() for tok in follow_tokens):
            return f"{last_question} {question}"
        return rewritten

    def ask(self, question: str, update_memory: bool = True) -> RAGResponse:
        standalone_query = self.build_standalone_query(question)
        hits = retrieve_with_scores(
            self.vector_store,
            standalone_query,
            top_k=self.top_k,
            min_score=self.min_similarity,
        )

        if not hits:
            answer = "I could not find relevant information in the indexed documents to answer that."
            if update_memory:
                self.history.append((question, answer))
            return RAGResponse(
                question=question,
                standalone_query=standalone_query,
                answer=answer,
                citations=[],
                grounded=False,
            )

        context_blocks = []
        citations: list[Citation] = []
        for idx, (doc, sim) in enumerate(hits, start=1):
            source = str(doc.metadata.get("source", "unknown"))
            section = str(doc.metadata.get("section", "Document"))
            chunk_id = int(doc.metadata.get("chunk_id", -1))
            text = doc.page_content.strip()
            context_blocks.append(f"{section}: {text}")
            citations.append(
                Citation(
                    index=idx,
                    source=source,
                    section=section,
                    chunk_id=chunk_id,
                    similarity=sim,
                    excerpt=text[:180] + ("..." if len(text) > 180 else ""),
                )
            )

        # Keep top 2-3 chunks clean without numeric [1]/[2] tags that small T5 models echo
        context_str = "\n\n".join(context_blocks[:2])
        answer = self.qa_chain.invoke(
            {"context": context_str, "question": standalone_query}
        ).strip()

        if update_memory:
            self.history.append((question, answer))
            if len(self.history) > self.max_history_turns:
                self.history = self.history[-self.max_history_turns :]

        return RAGResponse(
            question=question,
            standalone_query=standalone_query,
            answer=answer,
            citations=citations,
            grounded=True,
        )
