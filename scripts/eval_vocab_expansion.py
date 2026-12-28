#!/usr/bin/env python3
"""Does vocabulary expansion help BM25 (and the hybrid) on casual claims?

Three vocabularies are compared: CHV, MedlinePlus, and both merged. Each is
run as BM25 + vocabulary and as the hybrid with that BM25, next to plain BM25,
Dense and the hybrid, on three query sets of the SciFact test split:

* casual-50: the 50 claims from eval_casual_queries.py, in casual wording;
* original-50: the same 50 claims as SciFact wrote them;
* original-300: all 300 test claims as written (does expansion hurt?).

The expansion settings in paperlens.vocab_expansion were fixed by inspecting
expansions on train claims only; nothing is tuned on these test queries. The
hybrid keeps the default RRF setting (k = 1, BM25 : Dense = 1 : 3), and only
BM25 receives the expanded query; Dense always sees the query as typed.

Usage: HF_HUB_OFFLINE=1 uv run python scripts/eval_vocab_expansion.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from download_chv import CHV_FILE  # noqa: E402
from download_chv import DEFAULT_TARGET as CHV_DIR  # noqa: E402
from download_medlineplus import DEFAULT_TARGET as MEDLINEPLUS_DIR  # noqa: E402
from download_medlineplus import TOPICS_FILE  # noqa: E402
from eval_casual_queries import CASUAL  # noqa: E402
from tune_rrf import PROJECT_ROOT, TOP_K, _service  # noqa: E402

from paperlens.hybrid import reciprocal_rank_fusion  # noqa: E402
from paperlens.metrics import ndcg_at_k  # noqa: E402
from paperlens.vocab_expansion import (  # noqa: E402
    VocabExpander,
    load_chv,
    load_medlineplus,
    merge_mappings,
)

POOL = 50
VOCABS = ("CHV", "MedlinePlus", "CHV + MedlinePlus")
SYSTEMS = (
    "BM25",
    *(f"BM25 + {v}" for v in VOCABS),
    "Dense (bge-base)",
    "Hybrid",
    *(f"Hybrid (BM25 + {v})" for v in VOCABS),
)


def main() -> None:
    svc = _service("test", "BAAI/bge-base-en-v1.5")
    chv = load_chv(CHV_DIR / CHV_FILE)
    papers = [doc.searchable_text for doc in svc.dataset.documents]
    medlineplus = load_medlineplus(MEDLINEPLUS_DIR / TOPICS_FILE, papers)
    expanders = {
        "CHV": VocabExpander(chv),
        "MedlinePlus": VocabExpander(medlineplus),
        "CHV + MedlinePlus": VocabExpander(merge_mappings(chv, medlineplus)),
    }
    svc.warm_dense_index()
    qrels = svc.dataset.qrels
    original = {q.query_id: q.text for q in svc.dataset.queries if q.query_id in qrels}
    query_sets = {
        "casual-50": dict(CASUAL),
        "original-50": {qid: original[qid] for qid in CASUAL},
        "original-300": original,
    }

    def rankings(text: str) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
        lex = svc.bm25.search(text, top_k=POOL)
        sem = svc.dense.search(text, top_k=POOL)

        def ids(hits):
            return [hit.document.doc_id for hit in hits[:TOP_K]]

        def fuse(a, b):
            return ids(reciprocal_rank_fusion([a, b], top_k=TOP_K, k=1, weights=[1.0, 3.0]))

        ranked = {"BM25": ids(lex), "Dense (bge-base)": ids(sem), "Hybrid": fuse(lex, sem)}
        added = {}
        for vocab, expander in expanders.items():
            expanded, additions = expander.expand(text)
            lex_x = svc.bm25.search(expanded, top_k=POOL) if additions else lex
            ranked[f"BM25 + {vocab}"] = ids(lex_x)
            ranked[f"Hybrid (BM25 + {vocab})"] = fuse(lex_x, sem)
            added[vocab] = additions
        return ranked, added

    source = (MEDLINEPLUS_DIR / "SOURCE.txt").read_text(encoding="utf-8").split()
    output = {
        "settings": {"pool": POOL, "rrf_k": 1, "weights": [1.0, 3.0]},
        "vocabularies": {"CHV": CHV_FILE, "MedlinePlus": source[-1]},
        "results": {},
    }
    examples = {}
    for name, queries in query_sets.items():
        totals = {s: {"nDCG@10": 0.0, "top1": 0, "top10": 0} for s in SYSTEMS}
        expanded_count = {vocab: 0 for vocab in VOCABS}
        for qid, text in queries.items():
            ranked, added = rankings(text)
            for vocab in VOCABS:
                expanded_count[vocab] += bool(added[vocab])
            rel = {d for d, s in qrels[qid].items() if s > 0}
            for system, ids in ranked.items():
                totals[system]["nDCG@10"] += ndcg_at_k(ids, qrels[qid], TOP_K)
                totals[system]["top1"] += ids[0] in rel
                totals[system]["top10"] += any(d in rel for d in ids)
            if name == "casual-50":
                examples[qid] = {"casual_text": text, "added": added}
        for system in SYSTEMS:
            totals[system]["nDCG@10"] = round(totals[system]["nDCG@10"] / len(queries), 3)
        output["results"][name] = {"queries": len(queries), "expanded": expanded_count, **totals}
        print(f"\n{name}  ({len(queries)} claims, expanded: {expanded_count})")
        for system in SYSTEMS:
            print(f"  {system:36s} {totals[system]}")
    output["casual_expansions"] = examples
    path = PROJECT_ROOT / "results" / "vocab_expansion.json"
    path.write_text(json.dumps(output, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
