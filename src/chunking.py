import re
from pathlib import Path

import numpy as np
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import MAX_CHUNK_CHARS, MIN_CHUNK_CHARS, SEMANTIC_BREAKPOINT_PERCENTILE

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9`\"'])")
HEADING_RE = re.compile(r"^(#{1,3})\s+(.+)$", flags=re.MULTILINE)


def load_raw_documents(docs_dir: Path) -> list[Document]:
    """Load .md, .txt, and optional .pdf files from docs_dir into LangChain Documents."""
    docs: list[Document] = []
    for path in sorted(docs_dir.iterdir()):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix in (".md", ".txt"):
            text = path.read_text(encoding="utf-8").strip()
            if text:
                docs.append(Document(page_content=text, metadata={"source": path.name}))
        elif suffix == ".pdf":
            try:
                from pypdf import PdfReader
            except ImportError:
                continue
            reader = PdfReader(str(path))
            pages = [page.extract_text() or "" for page in reader.pages]
            text = "\n\n".join(p.strip() for p in pages if p.strip())
            if text:
                docs.append(Document(page_content=text, metadata={"source": path.name}))
    return docs


def split_markdown_sections(doc: Document) -> list[Document]:
    """Split a Markdown document into section-level Documents preserving header metadata."""
    text = doc.page_content
    source = doc.metadata.get("source", "unknown")
    matches = list(HEADING_RE.finditer(text))
    if not matches:
        return [Document(page_content=text, metadata={"source": source, "section": "Document"})]

    sections: list[Document] = []
    doc_title = None
    for idx, match in enumerate(matches):
        level = len(match.group(1))
        heading = match.group(2).strip()
        if level == 1 and doc_title is None:
            doc_title = heading
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if body:
            sections.append(
                Document(
                    page_content=body,
                    metadata={
                        "source": source,
                        "doc_title": doc_title or source,
                        "section": heading,
                    },
                )
            )
    return sections


def split_sentences(text: str) -> list[str]:
    """Split a paragraph/section into clean non-empty sentences."""
    normalized = re.sub(r"\s+", " ", text).strip()
    if not normalized:
        return []
    parts = [s.strip() for s in SENTENCE_SPLIT_RE.split(normalized) if s.strip()]
    return parts


class SemanticTextChunker:
    """
    Chunk documents by Markdown sections first, then locate semantic topic
    boundaries within long sections using cosine similarity drops between
    adjacent sentence embeddings.
    """

    def __init__(
        self,
        embedder,
        breakpoint_percentile: int = SEMANTIC_BREAKPOINT_PERCENTILE,
        min_chunk_chars: int = MIN_CHUNK_CHARS,
        max_chunk_chars: int = MAX_CHUNK_CHARS,
    ) -> None:
        self.embedder = embedder
        self.breakpoint_percentile = breakpoint_percentile
        self.min_chunk_chars = min_chunk_chars
        self.max_chunk_chars = max_chunk_chars

    def _chunk_section(self, section_doc: Document) -> list[Document]:
        text = section_doc.page_content.strip()
        if len(text) <= self.max_chunk_chars:
            return [section_doc]

        sentences = split_sentences(text)
        if len(sentences) <= 2:
            return [section_doc]

        vectors = np.asarray(self.embedder.embed_documents(sentences), dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        vectors = vectors / np.maximum(norms, 1e-9)

        # Cosine similarity between consecutive sentences
        sims = np.sum(vectors[:-1] * vectors[1:], axis=1)
        threshold = float(np.percentile(sims, self.breakpoint_percentile))

        chunks: list[str] = []
        current_sents: list[str] = [sentences[0]]
        current_len = len(sentences[0])

        for i in range(1, len(sentences)):
            sent = sentences[i]
            sim_to_prev = float(sims[i - 1])
            should_split = (
                (sim_to_prev < threshold and current_len >= self.min_chunk_chars)
                or (current_len + 1 + len(sent) > self.max_chunk_chars and current_len >= self.min_chunk_chars)
            )
            if should_split:
                chunks.append(" ".join(current_sents))
                current_sents = [sent]
                current_len = len(sent)
            else:
                current_sents.append(sent)
                current_len += 1 + len(sent)

        if current_sents:
            tail = " ".join(current_sents)
            if chunks and len(tail) < self.min_chunk_chars // 2:
                chunks[-1] = f"{chunks[-1]} {tail}"
            else:
                chunks.append(tail)

        return [
            Document(page_content=chunk, metadata=dict(section_doc.metadata))
            for chunk in chunks
        ]

    def split_documents(self, docs: list[Document]) -> list[Document]:
        all_chunks: list[Document] = []
        for doc in docs:
            for section in split_markdown_sections(doc):
                for sub_chunk in self._chunk_section(section):
                    meta = dict(sub_chunk.metadata)
                    meta["chunk_id"] = len(all_chunks)
                    all_chunks.append(Document(page_content=sub_chunk.page_content, metadata=meta))
        return all_chunks


def fixed_size_chunking(
    docs: list[Document],
    chunk_size: int = 380,
    chunk_overlap: int = 50,
) -> list[Document]:
    """Baseline fixed-character chunker for retrieval comparison."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(docs)
    for idx, ch in enumerate(chunks):
        ch.metadata["chunk_id"] = idx
        ch.metadata.setdefault("section", "FixedWindow")
    return chunks
