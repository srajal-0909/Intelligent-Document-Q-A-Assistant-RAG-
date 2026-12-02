import json
import re
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.chunking import SemanticTextChunker, fixed_size_chunking, load_raw_documents
from src.config import DOCS_DIR, EVAL_DATA_PATH, FIGURES_DIR, INDEX_DIR, REPORTS_DIR
from src.llm import LocalFlanT5LLM
from src.rag_chain import ConversationalRAG
from src.vector_store import SentenceTransformerEmbeddings, build_faiss_index, retrieve_with_scores

TOKEN_RE = re.compile(r"[a-z0-9]+")


def token_f1(prediction: str, reference: str) -> float:
    pred_tokens = TOKEN_RE.findall(prediction.lower())
    ref_tokens = TOKEN_RE.findall(reference.lower())
    if not pred_tokens or not ref_tokens:
        return 0.0
    common: dict[str, int] = {}
    for tok in pred_tokens:
        if tok in ref_tokens:
            common[tok] = min(pred_tokens.count(tok), ref_tokens.count(tok))
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def evaluate_retrieval(
    store,
    eval_items: list[dict],
    strategy_name: str,
    ks: tuple[int, ...] = (1, 3, 4),
) -> dict:
    max_k = max(ks)
    mrr_scores = []
    hits_by_k = {k: [] for k in ks}
    prec_by_k = {k: [] for k in ks}
    latencies_ms = []

    for item in eval_items:
        q = item["question"]
        expected_src = item["expected_source"]

        t0 = time.perf_counter()
        results = retrieve_with_scores(store, q, top_k=max_k, min_score=0.0)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        retrieved_sources = [doc.metadata.get("source") for doc, _ in results]
        rr = 0.0
        for rank, src in enumerate(retrieved_sources, start=1):
            if src == expected_src:
                rr = 1.0 / rank
                break
        mrr_scores.append(rr)

        for k in ks:
            top_k_sources = retrieved_sources[:k]
            hits_by_k[k].append(1.0 if expected_src in top_k_sources else 0.0)
            prec_by_k[k].append(sum(1 for s in top_k_sources if s == expected_src) / k)

    summary = {
        "chunking_strategy": strategy_name,
        "num_queries": len(eval_items),
        "mrr": round(float(np.mean(mrr_scores)), 4),
        "avg_latency_ms": round(float(np.mean(latencies_ms)), 2),
    }
    for k in ks:
        summary[f"hit@{k}"] = round(float(np.mean(hits_by_k[k])), 4)
        summary[f"precision@{k}"] = round(float(np.mean(prec_by_k[k])), 4)
    return summary


def plot_retrieval_comparison(
    df: pd.DataFrame,
    out_path: Path = FIGURES_DIR / "retrieval_comparison.png",
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    metrics = ["hit@1", "hit@3", "hit@4", "mrr"]
    labels = ["Hit@1", "Hit@3", "Hit@4", "MRR"]

    x = np.arange(len(metrics))
    width = 0.32
    fig, ax = plt.subplots(figsize=(7.8, 4.6))

    for i, row in df.iterrows():
        vals = [row[m] for m in metrics]
        offset = (i - 0.5) * width
        bars = ax.bar(x + offset, vals, width=width, label=row["chunking_strategy"])
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("Retrieval Quality: Fixed-Size vs. Semantic Chunking")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_qa_scores(
    qa_df: pd.DataFrame,
    out_path: Path = FIGURES_DIR / "qa_evaluation.png",
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.8, 4.8))

    x = np.arange(len(qa_df))
    ax.bar(x - 0.18, qa_df["answer_cosine_sim"], width=0.36, label="Answer Cosine Similarity", color="#2c5f8a")
    ax.bar(x + 0.18, qa_df["answer_token_f1"], width=0.36, label="Answer Token F1", color="#5a9bd4")
    ax.set_xticks(x)
    ax.set_xticklabels(qa_df["id"], fontsize=8.5)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("End-to-End RAG Answer Similarity & Token F1 by Question")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def run_full_evaluation(
    docs_dir: Path = DOCS_DIR,
    eval_path: Path = EVAL_DATA_PATH,
    reports_dir: Path = REPORTS_DIR,
) -> dict:
    reports_dir.mkdir(parents=True, exist_ok=True)
    eval_items = json.loads(eval_path.read_text(encoding="utf-8"))
    raw_docs = load_raw_documents(docs_dir)
    embedder = SentenceTransformerEmbeddings()

    fixed_chunks = fixed_size_chunking(raw_docs)
    semantic_chunks = SemanticTextChunker(embedder).split_documents(raw_docs)

    fixed_store = build_faiss_index(fixed_chunks, embedder, save_dir=None)
    semantic_store = build_faiss_index(semantic_chunks, embedder, save_dir=INDEX_DIR)

    fixed_ret = evaluate_retrieval(fixed_store, eval_items, "Fixed-Size (380 chars)")
    semantic_ret = evaluate_retrieval(semantic_store, eval_items, "Semantic + Section Chunking")
    fixed_ret["num_chunks"] = len(fixed_chunks)
    semantic_ret["num_chunks"] = len(semantic_chunks)

    ret_df = pd.DataFrame([fixed_ret, semantic_ret])
    ret_df.to_csv(reports_dir / "retrieval_metrics.csv", index=False)
    plot_retrieval_comparison(ret_df, out_path=FIGURES_DIR / "retrieval_comparison.png")

    print("Retrieval Comparison:")
    print(ret_df.to_string(index=False), flush=True)

    # End-to-end RAG QA evaluation
    llm = LocalFlanT5LLM()
    rag = ConversationalRAG(vector_store=semantic_store, llm=llm)

    qa_rows = []
    for item in eval_items:
        rag.clear_memory()
        resp = rag.ask(item["question"], update_memory=False)
        ref = item["reference_answer"]

        pred_vec = np.asarray(embedder.embed_query(resp.answer), dtype=np.float32)
        ref_vec = np.asarray(embedder.embed_query(ref), dtype=np.float32)
        cos_sim = float(np.dot(pred_vec, ref_vec))

        top_src = resp.citations[0].source if resp.citations else "none"
        hit_top1 = int(top_src == item["expected_source"])
        hit_any = int(any(c.source == item["expected_source"] for c in resp.citations))

        qa_rows.append(
            {
                "id": item["id"],
                "question": item["question"],
                "expected_source": item["expected_source"],
                "top1_source": top_src,
                "citation_hit@1": hit_top1,
                "citation_hit@k": hit_any,
                "answer_token_f1": round(token_f1(resp.answer, ref), 4),
                "answer_cosine_sim": round(cos_sim, 4),
                "generated_answer": resp.answer,
                "reference_answer": ref,
            }
        )

    qa_df = pd.DataFrame(qa_rows)
    qa_df.to_csv(reports_dir / "qa_evaluation.csv", index=False)
    plot_qa_scores(qa_df, out_path=FIGURES_DIR / "qa_evaluation.png")

    # Multi-turn conversational memory verification
    rag.clear_memory()
    turn1 = rag.ask("What is the API rate limit for Starter plans?")
    turn2 = rag.ask("What about Enterprise plans?")
    memory_check = {
        "turn1_question": turn1.question,
        "turn1_answer": turn1.answer,
        "turn2_question": turn2.question,
        "turn2_standalone_query": turn2.standalone_query,
        "turn2_answer": turn2.answer,
        "turn2_top_source": turn2.citations[0].source if turn2.citations else None,
    }

    summary = {
        "num_documents": len(raw_docs),
        "fixed_chunks": len(fixed_chunks),
        "semantic_chunks": len(semantic_chunks),
        "retrieval_comparison": [fixed_ret, semantic_ret],
        "qa_averages": {
            "citation_hit@1": round(float(qa_df["citation_hit@1"].mean()), 4),
            "citation_hit@k": round(float(qa_df["citation_hit@k"].mean()), 4),
            "mean_answer_token_f1": round(float(qa_df["answer_token_f1"].mean()), 4),
            "mean_answer_cosine_sim": round(float(qa_df["answer_cosine_sim"].mean()), 4),
        },
        "conversational_memory_check": memory_check,
    }
    with open(reports_dir / "evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nEnd-to-End QA Averages:", summary["qa_averages"], flush=True)
    print("Conversational Memory Check:", memory_check, flush=True)
    return summary


if __name__ == "__main__":
    run_full_evaluation()
