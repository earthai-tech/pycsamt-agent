#!/usr/bin/env python
"""Run deterministic retrieval ablations for the CAG paper benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

# A pyCSAMT source checkout (index and benchmark suite).
ROOT = Path(os.environ.get("PYCSAMT_REPO", Path(__file__).resolve().parents[2]))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def load_jsonl_dir(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for file in sorted(path.glob("*.jsonl")):
        with file.open(encoding="utf-8") as fh:
            for line in fh:
                text = line.strip()
                if text and not text.startswith("#"):
                    rec = json.loads(text)
                    rec["_source_file"] = file.name
                    records.append(rec)
    return records


def relevance(chunk: Any, rec: dict[str, Any]) -> int:
    symbols = set(rec.get("expected_symbols") or [])
    if symbols and chunk.symbol in symbols:
        return 1
    wf = rec.get("expected_retrieval_workflow") or rec.get("expected_workflow")
    if wf and chunk.workflow == wf:
        return 1
    return 0


def target_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        r
        for r in records
        if r.get("expected_symbols")
        or r.get("expected_retrieval_workflow")
        or r.get("expected_workflow")
    ]


def ndcg(rels: list[int], k: int = 10) -> float:
    gains = rels[:k]
    dcg = sum((2**r - 1) / math.log2(i + 2) for i, r in enumerate(gains))
    ideal = sorted(rels, reverse=True)[:k]
    idcg = sum((2**r - 1) / math.log2(i + 2) for i, r in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


class StaticContextRetriever:
    """Return the same high-priority package context for every query."""

    def __init__(self, chunks: list[Any]) -> None:
        self.chunks = sorted(
            chunks,
            key=lambda c: (
                -int(getattr(c, "priority", 1)),
                0 if getattr(c, "kind", "") == "recipe" else 1,
                getattr(c, "source_path", ""),
            ),
        )

    def search(self, query: str, *, k: int = 10) -> Any:
        from pycsamt.assistant.rag.schemas import RetrievedContext

        return RetrievedContext(query=query, chunks=self.chunks[:k], top_score=0.0)


def _hash_token(token: str, dim: int) -> int:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % dim


class HashedDenseRetriever:
    """Offline dense-like retriever using hashed L2-normalised token vectors."""

    def __init__(self, chunks: list[Any], *, dim: int = 2048) -> None:
        from pycsamt.assistant.rag.retriever import tokenize

        self.chunks = chunks
        self.dim = dim
        self.vectors: list[dict[int, float]] = []
        for chunk in chunks:
            counts: dict[int, float] = {}
            for token in tokenize(chunk.text):
                idx = _hash_token(token, dim)
                counts[idx] = counts.get(idx, 0.0) + 1.0
            norm = math.sqrt(sum(v * v for v in counts.values())) or 1.0
            self.vectors.append({i: v / norm for i, v in counts.items()})

    def _query_vector(self, query: str) -> dict[int, float]:
        from pycsamt.assistant.rag.retriever import tokenize

        counts: dict[int, float] = {}
        for token in tokenize(query):
            idx = _hash_token(token, self.dim)
            counts[idx] = counts.get(idx, 0.0) + 1.0
        norm = math.sqrt(sum(v * v for v in counts.values())) or 1.0
        return {i: v / norm for i, v in counts.items()}

    @staticmethod
    def _dot(a: dict[int, float], b: dict[int, float]) -> float:
        if len(a) > len(b):
            a, b = b, a
        return sum(v * b.get(i, 0.0) for i, v in a.items())

    def search(self, query: str, *, k: int = 10) -> Any:
        from pycsamt.assistant.rag.schemas import RetrievedContext

        qv = self._query_vector(query)
        scored = [
            (self._dot(qv, vec) * (1.0 + 0.08 * (chunk.priority - 1)), i)
            for i, (vec, chunk) in enumerate(zip(self.vectors, self.chunks))
        ]
        scored = [(s, i) for s, i in scored if s > 0.0]
        scored.sort(key=lambda item: -item[0])
        order = [i for _, i in scored[:k]]
        return RetrievedContext(
            query=query,
            chunks=[self.chunks[i] for i in order],
            top_score=scored[0][0] if scored else 0.0,
        )


class RRFRetriever:
    """Reciprocal-rank fusion of two retrievers."""

    def __init__(self, left: Any, right: Any, *, depth: int = 100, rrf_k: int = 60) -> None:
        self.left = left
        self.right = right
        self.depth = depth
        self.rrf_k = rrf_k

    def search(self, query: str, *, k: int = 10) -> Any:
        from pycsamt.assistant.rag.schemas import RetrievedContext

        ctx_l = self.left.search(query, k=self.depth)
        ctx_r = self.right.search(query, k=self.depth)
        by_id: dict[str, Any] = {}
        scores: dict[str, float] = {}
        for ctx in (ctx_l, ctx_r):
            for rank, chunk in enumerate(ctx.chunks, 1):
                by_id[chunk.id] = chunk
                scores[chunk.id] = scores.get(chunk.id, 0.0) + 1.0 / (self.rrf_k + rank)
        order = sorted(scores, key=lambda cid: -scores[cid])
        return RetrievedContext(query=query, chunks=[by_id[cid] for cid in order[:k]], top_score=scores[order[0]] if order else 0.0)


class LocalRerankRetriever:
    """Rerank a candidate pool using deterministic query/chunk overlap."""

    def __init__(self, base: Any, *, depth: int = 50) -> None:
        self.base = base
        self.depth = depth

    def search(self, query: str, *, k: int = 10) -> Any:
        from pycsamt.assistant.rag.retriever import tokenize
        from pycsamt.assistant.rag.schemas import RetrievedContext

        ctx = self.base.search(query, k=self.depth)
        q_tokens = set(tokenize(query))
        q_lower = query.lower()
        scored = []
        for rank, chunk in enumerate(ctx.chunks, 1):
            text_tokens = set(tokenize(chunk.text[:3000]))
            overlap = len(q_tokens & text_tokens) / max(len(q_tokens), 1)
            symbol_bonus = 0.0
            if chunk.symbol:
                leaf = chunk.symbol.rsplit(".", 1)[-1].lower()
                symbol_bonus = 0.25 if leaf in q_lower else 0.0
            workflow_bonus = 0.15 if chunk.workflow and chunk.workflow.replace("_", " ") in q_lower else 0.0
            score = overlap + symbol_bonus + workflow_bonus + 1.0 / (100.0 + rank)
            scored.append((score, chunk))
        scored.sort(key=lambda item: -item[0])
        return RetrievedContext(query=query, chunks=[c for _, c in scored[:k]], top_score=scored[0][0] if scored else 0.0)


def run_config(name: str, retriever: Any, records: list[dict[str, Any]], k: int) -> dict[str, Any]:
    recall1: list[float] = []
    recall5: list[float] = []
    rr: list[float] = []
    ndcgs: list[float] = []
    latencies: list[float] = []
    for rec in records:
        t0 = time.perf_counter()
        ctx = retriever.search(rec["query"], k=k)
        latencies.append(1000.0 * (time.perf_counter() - t0))
        rels = [relevance(c, rec) for c in ctx.chunks]
        first = next((i for i, r in enumerate(rels, 1) if r), None)
        recall1.append(1.0 if any(rels[:1]) else 0.0)
        recall5.append(1.0 if any(rels[:5]) else 0.0)
        rr.append(1.0 / first if first else 0.0)
        ndcgs.append(ndcg(rels, k=10))
    return {
        "name": name,
        "n": len(records),
        "recall_at_1": sum(recall1) / len(recall1),
        "recall_at_5": sum(recall5) / len(recall5),
        "mrr": sum(rr) / len(rr),
        "ndcg_at_10": sum(ndcgs) / len(ndcgs),
        "median_latency_ms": sorted(latencies)[len(latencies) // 2],
    }


def pct(x: float | None) -> str:
    return r"\resTBD" if x is None else f"{100*x:.1f}\\%"


def dec(x: float | None) -> str:
    return r"\resTBD" if x is None else f"{x:.3f}"


def ms(x: float | None) -> str:
    return r"\resTBD" if x is None else f"{x:.1f} ms"


def write_macros(path: Path, metrics: dict[str, Any]) -> None:
    best = metrics["best"]
    rows = metrics["rows"]
    rerank_delta = rows["BSix"]["ndcg_at_10"] - rows["BFive"]["ndcg_at_10"]
    with path.open("w", encoding="utf-8") as fh:
        fh.write("% Auto-generated by scripts/run_retrieval_ablation.py\n")
        fh.write(rf"\renewcommand{{\BestRetriever}}{{{best['name']}}}" + "\n")
        fh.write(rf"\renewcommand{{\BestRecallOne}}{{{pct(best['recall_at_1'])}}}" + "\n")
        fh.write(rf"\renewcommand{{\BestRecallFive}}{{{pct(best['recall_at_5'])}}}" + "\n")
        fh.write(rf"\renewcommand{{\BestMRR}}{{{dec(best['mrr'])}}}" + "\n")
        fh.write(rf"\renewcommand{{\BestNDCG}}{{{dec(best['ndcg_at_10'])}}}" + "\n")
        fh.write(rf"\renewcommand{{\RerankerDelta}}{{{rerank_delta:+.3f} nDCG@10}}" + "\n")
        fh.write(rf"\renewcommand{{\MedianRetrievalLatency}}{{{ms(best['median_latency_ms'])}}}" + "\n")
        for key, row in rows.items():
            fh.write(
                rf"\renewcommand{{\RetrievalRow{key}}}{{"
                rf"{pct(row.get('recall_at_1'))} & {pct(row.get('recall_at_5'))} & "
                rf"{dec(row.get('mrr'))} & {dec(row.get('ndcg_at_10'))} & "
                rf"{ms(row.get('median_latency_ms'))}}}"
                "\n"
            )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite-dir", type=Path, default=ROOT / "paper_repro" / "benchmark" / "v2.0.0")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "paper_repro" / "retrieval_ablation" / "v2.0.0")
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()

    from pycsamt.assistant.rag.index_store import load_index, read_manifest
    from pycsamt.assistant.rag.retriever import Retriever

    chunks = load_index(root=ROOT)
    if chunks is None:
        raise SystemExit("No RAG index found. Run: python -m pycsamt.assistant.rag build")
    records = target_records(load_jsonl_dir(args.suite_dir))

    bm25 = Retriever(chunks, use_expansion=False)
    dense = HashedDenseRetriever(chunks)
    full = Retriever(chunks, use_expansion=True)
    rrf = RRFRetriever(bm25, dense)
    rerank = LocalRerankRetriever(full)
    configs = {
        "BOne": run_config("Static package context", StaticContextRetriever(chunks), records, args.k),
        "BTwo": run_config("BM25", bm25, records, args.k),
        "BThree": run_config("Hashed dense", dense, records, args.k),
        "BFour": run_config("BM25+hashed dense RRF", rrf, records, args.k),
        "BFive": run_config("Full deterministic retrieval", full, records, args.k),
        "BSix": run_config("Full deterministic retrieval+local reranking", rerank, records, args.k),
    }
    best = max(configs.values(), key=lambda r: (r["ndcg_at_10"], r["recall_at_5"], r["mrr"]))
    metrics = {
        "suite_dir": str(args.suite_dir),
        "n_records": len(records),
        "index_manifest": read_manifest(root=ROOT),
        "rows": configs,
        "best": best,
        "note": "All ablations are deterministic and offline; B3/B4 use hashed token vectors rather than an external embedding API.",
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "retrieval_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    write_macros(args.out_dir / "retrieval_results_macros.tex", metrics)
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
