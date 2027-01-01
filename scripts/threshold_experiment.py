#!/usr/bin/env python3
"""Does a score threshold before fusion help the hybrid?

BM25 and Dense each return 50 papers. Here a paper must pass a threshold in a
ranker before that ranker may vote for it in RRF.

Scopes
  each    every hit has to pass its own ranker's threshold
  single  only papers found by ONE ranker have to pass; papers found by both are kept
  query   if a ranker's best score is below its threshold, that ranker is ignored
Threshold types
  relative  score >= r * (best score of this query)
  absolute  score >= t, t taken from quantiles of the train scores
Papers that fail are either dropped ("drop") or moved below the others ("demote").

Thresholds are selected on SciFact train (nDCG@10). Every other set is only evaluated.

Usage (from the repository root):
  PYTHONPATH=src python scripts/threshold_experiment.py
  PYTHONPATH=src python scripts/threshold_experiment.py --dense lsa   # offline stand-in
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from paperlens.bm25 import BM25Retriever
from paperlens.data_loader import load_beir_dataset
from paperlens.dense import DEFAULT_MODEL, DenseRetriever
from paperlens.hybrid import reciprocal_rank_fusion
from paperlens.metrics import ndcg_at_k
from paperlens.text import tokenize

ROOT = Path.cwd()
POOL, TOP = 50, 10
REL = (0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
QUANT = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


class LSA:
    """TF-IDF + truncated SVD. A weak offline stand-in, NOT the system's dense model."""

    def __init__(self, documents, dim=300, seed=18):
        tokens = [tokenize(d.searchable_text) for d in documents]
        df: dict[str, int] = {}
        for t in tokens:
            for w in set(t):
                df[w] = df.get(w, 0) + 1
        vocab = {w: i for i, w in enumerate(sorted(w for w, c in df.items() if 2 <= c))}
        self.vocab = vocab
        self.idf = np.zeros(len(vocab), np.float32)
        for w, i in vocab.items():
            self.idf[i] = np.log(len(documents) / df[w])
        x = self._tfidf(tokens)
        rng = np.random.default_rng(seed)
        q = np.linalg.qr(x @ rng.standard_normal((x.shape[1], dim + 50), dtype=np.float32))[0]
        for _ in range(4):
            q = np.linalg.qr(x @ np.linalg.qr(x.T @ q)[0])[0]
        vt = np.linalg.svd(q.T @ x, full_matrices=False)[2]
        self.v = vt[:dim].T
        self.docs = self._norm(x @ self.v)

    @staticmethod
    def _norm(a):
        return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)

    def _tfidf(self, token_lists):
        x = np.zeros((len(token_lists), len(self.vocab)), np.float32)
        for r, t in enumerate(token_lists):
            for w in t:
                if w in self.vocab:
                    x[r, self.vocab[w]] += 1
        x = np.log1p(x) * self.idf
        return self._norm(x)

    def scores(self, texts):
        return self._norm(self._tfidf([tokenize(t) for t in texts]) @ self.v) @ self.docs.T


class Bge:
    def __init__(self, documents):
        self.r = DenseRetriever(documents, cache_dir=ROOT / "data" / "cache")
        self.docs = self.r.build_index()

    def scores(self, texts):
        q = self.r.model.encode(
            [self.r.query_prefix + t for t in texts],
            batch_size=64,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return np.asarray(q, np.float32) @ self.docs.T


def pools(bm25, dense, documents, queries):
    """{qid: ([(doc, score)] BM25, [(doc, score)] Dense)}"""
    ids = list(queries)
    out = {}
    for start in range(0, len(ids), 256):
        part = ids[start : start + 256]
        for qid, s in zip(part, dense.scores([queries[i] for i in part]), strict=True):
            lex = [(h.document.doc_id, h.score) for h in bm25.search(queries[qid], top_k=POOL)]
            order = np.argsort(-s, kind="stable")[:POOL]
            out[qid] = (lex, [(documents[int(i)].doc_id, float(s[i])) for i in order])
    return out


def fuse(pair, k, w, gate=None, policy="drop"):
    found = [dict(p) for p in pair]
    score: dict[str, float] = {}
    for m, ranking in enumerate(pair):
        if not ranking:
            continue
        cut = float("-inf")
        if gate:
            t = gate["t"][m]
            cut = t * ranking[0][1] if gate["type"] == "relative" else t
            if gate["scope"] == "query":
                if gate["type"] == "absolute" and ranking[0][1] < cut:
                    continue
                cut = float("-inf")
        for pos, (d, s) in enumerate(ranking, 1):
            if s < cut and not (gate["scope"] == "single" and d in found[1 - m]):
                continue
            score[d] = score.get(d, 0.0) + w[m] / (k + pos)
    ranked = sorted(score, key=lambda d: (-score[d], d))[:TOP]
    if gate and policy == "demote" and len(ranked) < TOP:
        ranked += [d for d in fuse(pair, k, w) if d not in ranked][: TOP - len(ranked)]
        if len(ranked) < TOP:
            full = {}
            for m, ranking in enumerate(pair):
                for pos, (d, _) in enumerate(ranking, 1):
                    full[d] = full.get(d, 0.0) + w[m] / (k + pos)
            rest = sorted(full, key=lambda d: (-full[d], d))
            ranked += [d for d in rest if d not in ranked][: TOP - len(ranked)]
    return ranked


def measure(rankings, qrels):
    nd = np.array([ndcg_at_k(r, qrels[q], TOP) for q, r in rankings.items()])
    gold = {q: {d for d, s in qrels[q].items() if s > 0} for q in rankings}
    hit = [len(gold[q] & set(r)) for q, r in rankings.items()]
    shown = sum(len(r) for r in rankings.values())
    rr5 = [
        next((1 / i for i, d in enumerate(r[:5], 1) if d in gold[q]), 0)
        for q, r in rankings.items()
    ]
    return {
        "nDCG@10": float(nd.mean()),
        "Recall@10": float(np.mean([h / len(gold[q]) for h, q in zip(hit, rankings, strict=True)])),
        "MRR@5": float(np.mean(rr5)),
        "shown_per_query": shown / len(rankings),
        "correct_shown": int(sum(hit)),
        "correct_share_of_shown": sum(hit) / max(shown, 1),
    }, nd


def bootstrap(a, b, n=10000):
    d = b - a
    rng = np.random.default_rng(18)
    means = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "diff": float(d.mean()),
        "ci95": [float(lo), float(hi)],
        "better": int((d > 1e-12).sum()),
        "worse": int((d < -1e-12).sum()),
        "same": int((abs(d) <= 1e-12).sum()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense", choices=("bge", "lsa"), default="bge")
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    make = LSA if args.dense == "lsa" else Bge

    train = load_beir_dataset(ROOT / "data/scifact", split="train")
    test = load_beir_dataset(ROOT / "data/scifact", split="test")
    bm25, dense = BM25Retriever(train.documents), make(train.documents)
    sets = {}
    for name, ds in (("train", train), ("test", test)):
        qs = {q.query_id: q.text for q in ds.queries if q.query_id in ds.qrels}
        sets[name] = (pools(bm25, dense, ds.documents, qs), ds.qrels)
    casual = json.loads((ROOT / "results/casual_queries.json").read_text("utf-8"))["per_query"]
    sets["casual50"] = (
        pools(bm25, dense, test.documents, {q: v["casual_text"] for q, v in casual.items()}),
        test.qrels,
    )
    for name in ("npl", "checkthat4b"):
        path = ROOT / "data" / name
        if (path / "corpus.jsonl").exists():
            ds = load_beir_dataset(path, split="test")
            qs = {q.query_id: q.text for q in ds.queries if q.query_id in ds.qrels}
            sets[name] = (
                pools(BM25Retriever(ds.documents), make(ds.documents), ds.documents, qs),
                ds.qrels,
            )
    tr, trq = sets["train"]

    def run(name, k, w, gate=None, policy="drop"):
        p, q = sets[name]
        return measure({i: fuse(pair, k, w, gate, policy) for i, pair in p.items()}, q)

    k, w = 1, (1.0, 3.0)
    if args.dense == "lsa":  # released weights belong to bge, so tune for the stand-in
        k, w = max(
            itertools.product(
                (1, 5, 10, 30, 60), [(1.0, x) for x in (0.1, 0.25, 0.5, 0.75, 1.0, 2.0, 3.0)]
            ),
            key=lambda c: run("train", *c)[0]["nDCG@10"],
        )

    # The fast fusion must equal the repository's own RRF.
    from paperlens.models import SearchHit

    docs = {d.doc_id: d for d in train.documents}
    for qid in list(tr)[:100]:
        hits = [
            [
                SearchHit(document=docs[d], score=s, rank=i, method=m)
                for i, (d, s) in enumerate(r, 1)
            ]
            for m, r in zip(("bm25", "dense"), tr[qid], strict=True)
        ]
        ref = reciprocal_rank_fusion(hits, top_k=TOP, k=k, weights=list(w))
        assert [h.document.doc_id for h in ref] == fuse(tr[qid], k, w)

    lex_all = [s for a, _ in tr.values() for _, s in a]
    sem_all = [s for _, b in tr.values() for _, s in b]
    lex_top = [a[0][1] for a, _ in tr.values() if a]
    sem_top = [b[0][1] for _, b in tr.values()]

    def cuts(values):
        return [float("-inf")] + [float(np.quantile(values, q)) for q in QUANT[1:]]

    gates = []
    for scope in ("each", "single"):
        gates += [{"scope": scope, "type": "relative", "t": t} for t in itertools.product(REL, REL)]
        gates += [
            {"scope": scope, "type": "absolute", "t": t}
            for t in itertools.product(cuts(lex_all), cuts(sem_all))
        ]
    gates += [
        {"scope": "query", "type": "absolute", "t": t}
        for t in itertools.product(cuts(lex_top), cuts(sem_top))
    ]

    none = {"relative": (0.0, 0.0), "absolute": (float("-inf"),) * 2}
    base = {n: run(n, k, w) for n in sets}
    grid, chosen = [], {}
    for policy in ("drop", "demote"):
        for g in gates:
            if g["t"] == none[g["type"]]:
                continue
            m = run("train", k, w, g, policy)[0]
            grid.append({"policy": policy, **g, "train": m})
        for scope, typ in (
            ("each", "relative"),
            ("each", "absolute"),
            ("single", "relative"),
            ("single", "absolute"),
            ("query", "absolute"),
        ):
            rows = [r for r in grid if (r["policy"], r["scope"], r["type"]) == (policy, scope, typ)]
            best = max(rows, key=lambda r: r["train"]["nDCG@10"])
            g = {x: best[x] for x in ("scope", "type", "t")}
            ev = {}
            for n in sets:
                m, nd = run(n, k, w, g, policy)
                ev[n] = {**m, "vs_no_threshold": bootstrap(base[n][1], nd)}
            chosen[f"{policy}/{scope}/{typ}"] = {**g, "evaluation": ev}

    single = {
        n: {
            m: measure({q: [d for d, _ in pair[i][:TOP]] for q, pair in p.items()}, qr)[0]
            for i, m in enumerate(("bm25", "dense"))
        }
        for n, (p, qr) in sets.items()
    }
    better = sum(r["train"]["nDCG@10"] > base["train"][0]["nDCG@10"] + 1e-9 for r in grid)
    # How strict a cut-off can be before correct papers are lost (each/relative, train).
    curve = [
        {"r": r, "train": run("train", k, w, {"scope": "each", "type": "relative", "t": (r, r)})[0]}
        for r in REL
    ]
    out = {
        "dense": DEFAULT_MODEL if args.dense == "bge" else "LSA stand-in (not the real model)",
        "rrf_k": k,
        "weights": w,
        "queries": {n: len(s[0]) for n, s in sets.items()},
        "no_threshold": {n: b[0] for n, b in base.items()},
        "single_rankers": single,
        "selected_on_train": chosen,
        "settings_tried": len(grid),
        "settings_above_no_threshold_on_train": better,
        "same_ratio_curve": curve,
        "grid": grid,
    }
    path = args.output or ROOT / "results" / f"threshold_experiment_{args.dense}.json"
    path.write_text(json.dumps(out, indent=1, default=str) + "\n", encoding="utf-8")

    print(f"{out['dense']}  k={k} weights={w}  settings={len(grid)}, better on train={better}")
    for n in sets:
        b = base[n][0]
        print(
            f"\n== {n} ({len(sets[n][0])})  bm25={single[n]['bm25']['nDCG@10']:.3f}"
            f" dense={single[n]['dense']['nDCG@10']:.3f}"
            f"  no threshold: nDCG={b['nDCG@10']:.4f} R={b['Recall@10']:.3f}"
            f" shown={b['shown_per_query']:.1f} correct={b['correct_shown']}"
        )
        for c, v in chosen.items():
            e = v["evaluation"][n]
            x = e["vs_no_threshold"]
            t = ",".join(f"{float(i):.2f}" for i in v["t"])
            print(
                f"{c:24s} t=({t}) nDCG={e['nDCG@10']:.4f} ({x['diff']:+.4f}"
                f" [{x['ci95'][0]:+.4f},{x['ci95'][1]:+.4f}] {x['better']}/{x['worse']})"
                f" R={e['Recall@10']:.3f} shown={e['shown_per_query']:.1f}"
                f" correct={e['correct_shown']}"
            )
    print("\nsame ratio for both, drop, train:")
    for c in curve:
        m = c["train"]
        print(
            f"  r={c['r']:.2f} nDCG={m['nDCG@10']:.4f} R={m['Recall@10']:.3f}"
            f" shown={m['shown_per_query']:.1f} correct={m['correct_shown']}"
        )


if __name__ == "__main__":
    main()
