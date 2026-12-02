from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

from src.evaluate import token_f1
from src.rag_chain import ConversationalRAG


class _FakeLLM:
    def as_runnable(self) -> RunnableLambda:
        def _respond(prompt_val) -> str:
            text = prompt_val.to_string() if hasattr(prompt_val, "to_string") else str(prompt_val)
            if "Rewrite the follow-up" in text:
                return "What is the rate limit for Enterprise plans?"
            return "Enterprise plans receive 10,000 requests per minute."

        return RunnableLambda(_respond)


class _FakeStore:
    def similarity_search_with_score(self, query: str, k: int = 4):
        doc = Document(
            page_content="Enterprise plans receive 10,000 requests per minute.",
            metadata={"source": "api_rate_limits.md", "section": "Token Bucket Tiers", "chunk_id": 2},
        )
        # L2 squared distance = 0.2 -> cosine sim = 1 - 0.1 = 0.9
        return [(doc, 0.2)]


def test_conversational_rag_citations_and_memory():
    rag = ConversationalRAG(vector_store=_FakeStore(), llm=_FakeLLM(), top_k=2, min_similarity=0.2)
    r1 = rag.ask("What is the rate limit for Starter plans?")
    assert r1.grounded is True
    assert len(r1.citations) == 1
    assert r1.citations[0].source == "api_rate_limits.md"
    assert "[1] api_rate_limits.md | Token Bucket Tiers" in r1.format_with_citations()

    r2 = rag.ask("What about Enterprise?")
    assert "Enterprise" in r2.standalone_query
    assert len(rag.history) == 2

    rag.clear_memory()
    assert rag.history == []


def test_token_f1_partial_overlap():
    assert token_f1("15 minute TTL", "15-minute TTL") == 1.0
    assert 0.0 < token_f1("Starter gets 120 requests", "Starter plans receive 120 requests per minute") < 1.0
    assert token_f1("completely unrelated", "15 minute TTL") == 0.0
