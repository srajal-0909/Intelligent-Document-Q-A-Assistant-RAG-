from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from sentence_transformers import SentenceTransformer

from src.config import EMBEDDING_MODEL_NAME, INDEX_DIR


class SentenceTransformerEmbeddings(Embeddings):
    """LangChain Embeddings adapter backed by a local SentenceTransformer model."""

    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME) -> None:
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vecs = self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vecs.tolist()

    def embed_query(self, text: str) -> list[float]:
        vec = self.model.encode(
            text,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vec.tolist()


def build_faiss_index(
    chunks: list[Document],
    embedder: Embeddings,
    save_dir: Path | None = INDEX_DIR,
) -> FAISS:
    """Create a FAISS index from chunked Documents and optionally persist to disk."""
    store = FAISS.from_documents(chunks, embedder)
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        store.save_local(str(save_dir))
    return store


def load_faiss_index(
    embedder: Embeddings,
    index_dir: Path = INDEX_DIR,
) -> FAISS:
    """Load a persisted FAISS index."""
    return FAISS.load_local(
        str(index_dir),
        embedder,
        allow_dangerous_deserialization=True,
    )


def retrieve_with_scores(
    store: FAISS,
    query: str,
    top_k: int = 4,
    min_score: float = 0.0,
) -> list[tuple[Document, float]]:
    """
    Search FAISS using normalized embeddings and convert L2 distance to cosine
    similarity: for unit vectors, ||u - v||^2 = 2 - 2*cos(u, v) => cos = 1 - d^2 / 2.
    """
    pairs = store.similarity_search_with_score(query, k=top_k)
    results: list[tuple[Document, float]] = []
    for doc, l2_sq in pairs:
        cosine_sim = max(0.0, min(1.0, 1.0 - float(l2_sq) / 2.0))
        if cosine_sim >= min_score:
            results.append((doc, round(cosine_sim, 4)))
    return results
