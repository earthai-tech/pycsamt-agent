"""E3: retrieval ablation with a genuine embedding model (Reviewer 1, point 3).

Adds to the historical configurations (B1 static, B2 BM25, B3 hashed token
vectors, B4 BM25+hashed RRF, B5 full, B6 full+token-overlap rerank):

  D1  dense only      nomic-embed-text cosine (open weights, local Ollama)
  D2  BM25 + D1 RRF
  D3  full (B5) + D1 fused inside the deployed retriever
  A*  B5 with one structural factor of Eq. (8) neutralised at a time

Per-query outcomes are saved so that paired tests (McNemar on Hit@k) and
task-level bootstrap intervals use the same query unit. "Hit@k" is reported
under its real name: whether any relevant chunk is ranked in the top k (the
submitted paper called this Recall@k).

Usage::

    python e3_retrieval.py embed      # one-off: embed all indexed chunks
    python e3_retrieval.py evaluate
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import sys
import time
import os
from pathlib import Path

import numpy as np

REPO = Path(os.environ.get("PYCSAMT_REPO", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(REPO))
HERE = Path(__file__).resolve().parent
MODEL = "nomic-embed-text"
# nomic-embed-text task prefixes (model card); recorded in the output.
DOC_PREFIX, QUERY_PREFIX = "search_document: ", "search_query: "
MAX_CHARS = 2000

_spec = importlib.util.spec_from_file_location(
    "hist_ablation", HERE / "run_retrieval_ablation.py")
hist = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hist)


def _chunks():
    from pycsamt.assistant.rag.index_store import load_index, read_manifest
    chunks = load_index(root=REPO)
    if chunks is None:
        raise SystemExit("No RAG index; run: python -m pycsamt.assistant.rag build")
    return chunks, read_manifest(root=REPO)


def embed(args) -> None:
    from pycsamt.assistant.rag.embeddings import OllamaEmbeddingBackend
    chunks, manifest = _chunks()
    be = OllamaEmbeddingBackend(model=MODEL, batch_size=32)
    texts = [DOC_PREFIX + (c.text or "")[:MAX_CHARS] for c in chunks]
    t0, mats = time.time(), []
    for i in range(0, len(texts), 256):
        mats.append(be.embed(texts[i:i + 256]))
        print(f"{min(i + 256, len(texts))}/{len(texts)} chunks  {time.time() - t0:.0f}s", flush=True)
    mat = np.vstack(mats)
    np.save(HERE / "vectors.npy", mat)
    (HERE / "vectors_meta.json").write_text(json.dumps({
        "model": be.name, "doc_prefix": DOC_PREFIX, "query_prefix": QUERY_PREFIX,
        "max_chars": MAX_CHARS, "n": len(chunks), "dim": int(mat.shape[1]),
        "chunk_ids_sha256": hashlib.sha256("\n".join(c.id for c in chunks).encode()).hexdigest(),
        "index_manifest": manifest, "seconds": time.time() - t0}, indent=2))


class _PrefixedBackend:
    """Query-side wrapper adding the model's query prefix."""

    def __init__(self, base):
        self.base, self.name = base, base.name + "+query_prefix"

    def embed(self, texts):
        return self.base.embed([QUERY_PREFIX + t for t in texts])


class DenseRetriever:
    def __init__(self, chunks, mat, backend):
        self.chunks, self.mat, self.backend = chunks, mat, backend

    def search(self, query, *, k=10):
        from pycsamt.assistant.rag.schemas import RetrievedContext
        q = self.backend.embed([query])[0]
        s = self.mat @ q
        order = np.argsort(-s)[:k]
        return RetrievedContext(query=query, chunks=[self.chunks[i] for i in order],
                                top_score=float(s[order[0]]))


def _per_query(name, retriever, records, k=10):
    rows = []
    for rec in records:
        t0 = time.perf_counter()
        ctx = retriever.search(rec["query"], k=k)
        ms = 1000.0 * (time.perf_counter() - t0)
        rels = [hist.relevance(c, rec) for c in ctx.chunks]
        first = next((i for i, r in enumerate(rels, 1) if r), None)
        rows.append({"id": rec.get("id"), "hit1": int(any(rels[:1])), "hit5": int(any(rels[:5])),
                     "hit10": int(any(rels[:10])), "rr": 1.0 / first if first else 0.0,
                     "first_rank": first, "ndcg10": hist.ndcg(rels, k=10), "ms": ms,
                     "top1": ctx.chunks[0].id if ctx.chunks else None})
    return rows


def _boot_ci(x, n=10000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def _mcnemar(a, b):
    """Exact two-sided McNemar test on paired binary outcomes."""
    a, b = np.asarray(a), np.asarray(b)
    n01, n10 = int(((a == 0) & (b == 1)).sum()), int(((a == 1) & (b == 0)).sum())
    n = n01 + n10
    if n == 0:
        return {"b_only": n01, "a_only": n10, "p": 1.0}
    k = min(n01, n10)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return {"b_only": n01, "a_only": n10, "p": p}


def evaluate(args) -> None:
    from pycsamt.assistant.rag.embeddings import OllamaEmbeddingBackend
    from pycsamt.assistant.rag.retriever import Retriever
    chunks, manifest = _chunks()
    records = hist.target_records(hist.load_jsonl_dir(Path(args.suite)))
    meta = json.loads((HERE / "vectors_meta.json").read_text())
    if meta["n"] != len(chunks):
        raise SystemExit("vectors do not match the current index; re-run embed")
    mat = np.load(HERE / "vectors.npy")
    qbe = _PrefixedBackend(OllamaEmbeddingBackend(model=MODEL))

    bm25 = Retriever(chunks, use_expansion=False)
    full = Retriever(chunks, use_expansion=True)
    dense = DenseRetriever(chunks, mat, qbe)
    configs = {
        "B1 static context": hist.StaticContextRetriever(chunks),
        "B2 BM25": bm25,
        "B3 hashed token vectors (lexical)": hist.HashedDenseRetriever(chunks),
        "B4 BM25+hashed RRF": hist.RRFRetriever(bm25, hist.HashedDenseRetriever(chunks)),
        "B5 full": full,
        "B6 full+token-overlap rerank": hist.LocalRerankRetriever(full),
        "D1 dense (nomic-embed-text)": dense,
        "D2 BM25+dense RRF": hist.RRFRetriever(bm25, dense),
        "D3 full+dense fused": Retriever(chunks, use_expansion=True, vectors=mat, embed_backend=qbe),
    }
    neutral = {"_PRIORITY_STEP": 0.0, "_WORKFLOW_BOOST": 1.0, "_RECIPE_BOOST": 1.0, "_SYMBOL_BOOST": 1.0}
    for attr, val in neutral.items():
        cls = type(f"No{attr}", (Retriever,), {attr: val})
        configs[f"A {attr} off"] = cls(chunks, use_expansion=True)
    configs["A expansion off"] = Retriever(chunks, use_expansion=False)  # == B2 + boosts
    per = {name: _per_query(name, r, records) for name, r in configs.items()}

    summary = {}
    for name, rows in per.items():
        out = {"n": len(rows)}
        for m in ("hit1", "hit5", "hit10", "rr", "ndcg10"):
            v = [r[m] for r in rows]
            out[m] = float(np.mean(v)); out[m + "_ci95"] = _boot_ci(v)
        out["median_ms"] = float(np.median([r["ms"] for r in rows]))
        summary[name] = out
    pairs = [("B2 BM25", "B5 full"), ("B5 full", "B6 full+token-overlap rerank"),
             ("B2 BM25", "D1 dense (nomic-embed-text)"), ("B2 BM25", "D2 BM25+dense RRF"),
             ("B5 full", "D3 full+dense fused")]
    paired = {f"{a} vs {b}": {m: _mcnemar([r[m] for r in per[a]], [r[m] for r in per[b]])
                              for m in ("hit1", "hit5")} for a, b in pairs}
    # Reranker diagnosis: queries whose first relevant rank moved.
    b5, b6 = per["B5 full"], per["B6 full+token-overlap rerank"]
    moved = [{"id": x["id"], "b5_first": x["first_rank"], "b6_first": y["first_rank"]}
             for x, y in zip(b5, b6) if x["first_rank"] != y["first_rank"]]
    out = {"suite": args.suite, "n_queries": len(records), "index_manifest": manifest,
           "embedding": meta, "summary": summary, "paired_mcnemar": paired,
           "rerank_rank_changes": moved,
           "boosts": {k: getattr(Retriever, k) for k in neutral}}
    (HERE / "e3_results.json").write_text(json.dumps(out, indent=2, default=str))
    (HERE / "e3_per_query.json").write_text(json.dumps(per, default=str))
    for name, s in summary.items():
        print(f"{name:40s} Hit@1 {s['hit1']:.3f} Hit@5 {s['hit5']:.3f} MRR {s['rr']:.3f} "
              f"nDCG@10 {s['ndcg10']:.3f}  {s['median_ms']:.1f} ms")
    for k, v in paired.items():
        print(k, v)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("embed")
    e = sub.add_parser("evaluate")
    e.add_argument("--suite", default=str(REPO / "paper_repro/benchmark/v2.0.0"))
    a = ap.parse_args()
    embed(a) if a.cmd == "embed" else evaluate(a)


if __name__ == "__main__":
    main()
