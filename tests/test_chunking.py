import numpy as np
from langchain_core.documents import Document

from src.chunking import SemanticTextChunker, fixed_size_chunking, split_markdown_sections


class _DummyEmbedder:
    """Deterministic unit-vector embedder that shifts direction on topic changes."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vecs = []
        for t in texts:
            if "rate limit" in t.lower() or "token bucket" in t.lower():
                v = np.array([1.0, 0.0, 0.0], dtype=float)
            elif "encryption" in t.lower() or "kms" in t.lower():
                v = np.array([0.0, 1.0, 0.0], dtype=float)
            else:
                v = np.array([0.0, 0.0, 1.0], dtype=float)
            vecs.append(v.tolist())
        return vecs

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def test_split_markdown_sections_preserves_headings():
    doc = Document(
        page_content="# Title\n\n## Alpha\nFirst body.\n\n## Beta\nSecond body.",
        metadata={"source": "guide.md"},
    )
    sections = split_markdown_sections(doc)
    assert len(sections) == 2
    assert sections[0].metadata["section"] == "Alpha"
    assert sections[1].metadata["section"] == "Beta"
    assert sections[0].metadata["doc_title"] == "Title"


def test_semantic_chunker_splits_on_topic_drop():
    long_text = (
        "Rate limit buckets reset every minute for API keys. "
        "The token bucket enforces per-workspace quotas cleanly. "
        "Encryption at rest relies on AES-256-GCM keys. "
        "KMS envelope encryption protects stored database snapshots."
    )
    doc = Document(page_content=f"## Mixed Section\n{long_text}", metadata={"source": "doc.md"})
    chunker = SemanticTextChunker(
        embedder=_DummyEmbedder(),
        breakpoint_percentile=30,
        min_chunk_chars=50,
        max_chunk_chars=140,
    )
    chunks = chunker.split_documents([doc])
    assert len(chunks) >= 2
    assert all(c.metadata["source"] == "doc.md" for c in chunks)
    assert [c.metadata["chunk_id"] for c in chunks] == list(range(len(chunks)))


def test_fixed_size_chunking_metadata():
    doc = Document(page_content="word " * 150, metadata={"source": "sample.txt"})
    chunks = fixed_size_chunking([doc], chunk_size=120, chunk_overlap=20)
    assert len(chunks) > 2
    assert chunks[0].metadata["source"] == "sample.txt"
