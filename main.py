import argparse

from src.chunking import SemanticTextChunker, load_raw_documents
from src.config import DOCS_DIR, INDEX_DIR
from src.evaluate import run_full_evaluation
from src.llm import LocalFlanT5LLM
from src.rag_chain import ConversationalRAG
from src.vector_store import SentenceTransformerEmbeddings, build_faiss_index, load_faiss_index


def cmd_index() -> None:
    docs = load_raw_documents(DOCS_DIR)
    embedder = SentenceTransformerEmbeddings()
    chunks = SemanticTextChunker(embedder).split_documents(docs)
    build_faiss_index(chunks, embedder, save_dir=INDEX_DIR)
    print(f"Indexed {len(chunks)} semantic chunks from {len(docs)} documents into {INDEX_DIR}.")


def cmd_ask(questions: list[str]) -> None:
    embedder = SentenceTransformerEmbeddings()
    if not INDEX_DIR.exists():
        docs = load_raw_documents(DOCS_DIR)
        chunks = SemanticTextChunker(embedder).split_documents(docs)
        store = build_faiss_index(chunks, embedder, save_dir=INDEX_DIR)
    else:
        store = load_faiss_index(embedder, INDEX_DIR)

    llm = LocalFlanT5LLM()
    rag = ConversationalRAG(vector_store=store, llm=llm)
    for q in questions:
        resp = rag.ask(q)
        print(f"\nQ: {resp.question}")
        if resp.standalone_query != resp.question:
            print(f"Rewritten Query: {resp.standalone_query}")
        print(resp.format_with_citations())


def cmd_chat() -> None:
    embedder = SentenceTransformerEmbeddings()
    if not INDEX_DIR.exists():
        cmd_index()
    store = load_faiss_index(embedder, INDEX_DIR)
    llm = LocalFlanT5LLM()
    rag = ConversationalRAG(vector_store=store, llm=llm)

    print("Document Q&A Assistant ready. Type 'clear' to reset memory or 'exit' to quit.")
    while True:
        try:
            q = input("\nQuestion: ").strip()
        except EOFError:
            break
        if not q:
            continue
        if q.lower() in {"exit", "quit"}:
            break
        if q.lower() == "clear":
            rag.clear_memory()
            print("Conversation history cleared.")
            continue
        resp = rag.ask(q)
        print(resp.format_with_citations())


def main() -> None:
    parser = argparse.ArgumentParser(description="Document Q&A Assistant (RAG) CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("index", help="Build and save semantic FAISS index from data/docs.")
    sub.add_parser("evaluate", help="Run retrieval comparison and end-to-end QA evaluation.")
    ask_p = sub.add_parser("ask", help="Ask one or more questions sequentially (with memory).")
    ask_p.add_argument("--question", nargs="+", required=True)
    sub.add_parser("chat", help="Start an interactive conversational Q&A session.")

    args = parser.parse_args()
    if args.command == "index":
        cmd_index()
    elif args.command == "evaluate":
        run_full_evaluation()
    elif args.command == "ask":
        cmd_ask(args.question)
    elif args.command == "chat":
        cmd_chat()


if __name__ == "__main__":
    main()
