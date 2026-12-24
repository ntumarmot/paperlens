#!/usr/bin/env python3
"""Frozen zero-shot benchmark: BM25, dense models and RRF on one dataset.

Every setting is fixed before the target dataset is touched: RRF parameters
come from SciFact train (results/dense_model_comparison.json) or are the RRF
paper default; no target qrels are used for any choice. Results are written
per ranker as soon as they finish, so an interrupted run resumes from there.

    uv run python scripts/run_benchmark.py scidocs --models BAAI/bge-base-en-v1.5
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import resource
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

from paperlens import benchmark as bench
from paperlens.data_loader import load_beir_dataset
from paperlens.dense import MODEL_PREFIXES
from paperlens.models import SearchHit
from paperlens.query_expansion import expand_query

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = PROJECT_ROOT / "results" / "benchmarks"
RUNS_ROOT = PROJECT_ROOT / "results" / "runs"
CACHE_ROOT = PROJECT_ROOT / "data" / "cache" / "benchmarks"

# Pinned Hugging Face revisions (resolved 2026-12-25).
MODEL_REVISIONS = {
    "BAAI/bge-base-en-v1.5": "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a",
    "BAAI/bge-small-en-v1.5": "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
    "intfloat/e5-small-v2": "ffb93f3bd4047442299a41ebb6fa998a38507c52",
    "sentence-transformers/multi-qa-MiniLM-L6-cos-v1": "b207367332321f8e44f96e224ef15bc607f4dbf0",
}
DEFAULT_MODELS = ("BAAI/bge-base-en-v1.5",)
DEPTH = 100
CUTOFF = 10
# The interactive app's default (k=1, BM25:Dense = 1:3), chosen with bge-base on SciFact train.
APP_DEFAULT_RRF = {"k": 1, "weights": [1.0, 3.0]}
PAPER_DEFAULT_RRF = {"k": 60, "weights": [1.0, 1.0]}
# SCIDOCS query ids are paper ids that also occur in the corpus; BEIR's evaluator
# drops such self-matches. Elsewhere query and document ids are unrelated
# (SciFact uses small integers for both), so nothing is removed.
EXCLUDE_SELF = {"scidocs"}


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def peak_rss_mib() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes, Linux kilobytes.
    return round(peak / (1024 * 1024 if platform.system() == "Darwin" else 1024), 1)


def scifact_train_rrf(model: str) -> dict | None:
    path = PROJECT_ROOT / "results" / "dense_model_comparison.json"
    if not path.exists():
        return None
    for row in json.loads(path.read_text())["models"]:
        if row["model"] == model:
            return dict(row["best_rrf"])
    return None


class Experiment:
    def __init__(self, dataset: str, split: str, prf: bool, force: bool):
        self.dataset_name = dataset
        self.prf = prf
        self.force = force
        started = time.perf_counter()
        self.dataset = load_beir_dataset(PROJECT_ROOT / "data" / dataset, name=dataset, split=split)
        self.load_seconds = time.perf_counter() - started
        self.split = split
        self.exclude_self = dataset in EXCLUDE_SELF
        self.qrels = self.dataset.qrels
        self.documents = self.dataset.documents
        self.doc_by_id = {document.doc_id: document for document in self.documents}
        self.queries = {
            query.query_id: query.text
            for query in self.dataset.queries
            if query.query_id in self.qrels
        }
        self.out_dir = RESULTS_ROOT / dataset
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = PROJECT_ROOT / "logs" / f"benchmark_{dataset}.log"
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._bm25 = None
        self.log(
            f"== {dataset}/{split}: {len(self.documents)} documents, {len(self.queries)} "
            f"judged queries (loaded in {self.load_seconds:.1f}s)"
        )

    def log(self, message: str) -> None:
        stamp = datetime.now().strftime("%H:%M:%S")
        print(f"[{stamp}] {message}", flush=True)
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(f"[{stamp}] {message}\n")

    @property
    def bm25(self) -> bench.SparseBM25:
        if self._bm25 is None:
            started = time.perf_counter()
            self._bm25 = bench.SparseBM25(self.documents)
            self.bm25_index_seconds = time.perf_counter() - started
            self.log(f"BM25 index: {self.bm25_index_seconds:.1f}s")
        return self._bm25

    def run_path(self, name: str) -> Path:
        return RUNS_ROOT / self.dataset_name / f"{name}.trec"

    def cached_run(self, name: str, compute) -> tuple[bench.Run, float | None]:
        path = self.run_path(name)
        if path.exists() and not self.force:
            return bench.read_trec_run(path), None
        started = time.perf_counter()
        run = compute()
        seconds = time.perf_counter() - started
        bench.write_trec_run(run, path, name)
        return run, seconds

    def evaluate(self, name: str, run: bench.Run, extra: dict | None = None) -> dict:
        table = bench.per_query_metrics(run, self.qrels, cutoff=CUTOFF)
        per_query_path = self.out_dir / "per_query" / f"{name}.csv"
        per_query_path.parent.mkdir(parents=True, exist_ok=True)
        with per_query_path.open("w", encoding="utf-8", newline="") as handle:
            keys = list(next(iter(table.values())))
            writer = csv.writer(handle)
            writer.writerow(["query-id", *keys])
            for qid, row in table.items():
                writer.writerow([qid, *(f"{row[key]:.6f}" for key in keys)])
        summary = bench.aggregate(table)
        self.log(
            f"{name:<40} nDCG@10={summary['nDCG@10']:.4f} MAP@10={summary['MAP@10']:.4f} "
            f"MRR@10={summary['MRR@10']:.4f} R@10={summary['Recall@10']:.4f} "
            f"R@100={summary['Recall@100']:.4f}"
        )
        return {"metrics": summary, **(extra or {}), "_table": table}

    def expanded_queries(self) -> dict[str, str]:
        path = self.out_dir / "prf_queries.json"
        if path.exists() and not self.force:
            return json.loads(path.read_text())
        feedback = self.bm25.search(self.queries, depth=3, exclude_self=self.exclude_self)
        expanded = {}
        for qid, text in self.queries.items():
            hits = [
                SearchHit(document=self.doc_by_id[doc_id], score=score)
                for doc_id, score in feedback[qid]
            ]
            expanded[qid], _ = expand_query(text, hits, expansion_terms=3)
        path.write_text(json.dumps(expanded, indent=1) + "\n")
        return expanded

    def common_config(self) -> dict:
        return {
            "dataset": self.dataset_name,
            "split": self.split,
            "documents": len(self.documents),
            "queries": len(self.queries),
            "depth": DEPTH,
            "cutoff": CUTOFF,
            "exclude_self_matches": self.exclude_self,
            "document_text": "title + '. ' + abstract (paperlens.models.Document.searchable_text)",
            "git_commit": git_commit(),
            "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
            "platform": f"{platform.platform()} / {platform.processor()}",
        }

    def save(self, filename: str, payload: dict) -> None:
        clean = {
            name: {key: value for key, value in result.items() if key != "_table"}
            for name, result in payload.pop("results").items()
        }
        payload["results"] = clean
        path = self.out_dir / filename
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        self.log(f"saved {path.relative_to(PROJECT_ROOT)}")

    def run_bm25(self) -> dict[str, bench.Run]:
        runs = {}
        results = {}
        variants = [("bm25", self.queries)]
        if self.prf:
            variants.append(("bm25_prf", None))
        for name, queries in variants:
            run, seconds = self.cached_run(
                name,
                lambda q=queries: self.bm25.search(
                    q if q is not None else self.expanded_queries(),
                    depth=DEPTH,
                    exclude_self=self.exclude_self,
                ),
            )
            runs[name] = run
            extra = {}
            if seconds is not None:
                extra["search_seconds"] = round(seconds, 2)
                extra["ms_per_query"] = round(1000 * seconds / len(self.queries), 2)
            results[name] = self.evaluate(name, run, extra)
        if not (self.out_dir / "bm25.json").exists() or self.force:
            self.save(
                "bm25.json",
                {
                    "config": {
                        **self.common_config(),
                        "bm25": {"k1": 1.5, "b": 0.75, "tokenizer": "paperlens.text.tokenize"},
                        "prf": "BM25 top-3 docs, +3 terms (paperlens.query_expansion)"
                        if self.prf
                        else None,
                        "bm25_index_seconds": round(getattr(self, "bm25_index_seconds", 0), 2),
                    },
                    "results": results,
                },
            )
        return runs

    def run_model(self, model_name: str, bm25_runs: dict[str, bench.Run], device: str) -> None:
        slug = model_name.replace("/", "--")
        output = self.out_dir / f"{slug}.json"
        if output.exists() and not self.force:
            self.log(f"{model_name}: already done ({output.name}); skipping")
            return
        revision = MODEL_REVISIONS.get(model_name) or bench.model_revision(model_name)
        model = bench.load_model(model_name, revision=revision, device=device)
        cache_dir = bench.embedding_cache_dir(
            CACHE_ROOT, self.dataset_name, model_name, revision, self.documents
        )
        self.log(f"{model_name}@{revision[:10]} on {device}; cache {cache_dir.name}")
        started = time.perf_counter()
        doc_embeddings, encode_info = bench.encode_corpus(
            model, model_name, self.documents, cache_dir, log=self.log
        )
        corpus_seconds = time.perf_counter() - started
        doc_ids = [document.doc_id for document in self.documents]

        results: dict[str, dict] = {}
        query_sets = [("", self.queries)]
        if self.prf:
            query_sets.append(("_prf", self.expanded_queries()))
        dense_runs = {}
        for suffix, queries in query_sets:
            qids = list(queries)
            started = time.perf_counter()
            query_embeddings = bench.encode_queries(
                model, model_name, [queries[qid] for qid in qids]
            )
            encode_seconds = time.perf_counter() - started
            started = time.perf_counter()
            run = bench.dense_search(
                qids,
                query_embeddings,
                doc_ids,
                doc_embeddings,
                depth=DEPTH,
                exclude_self=self.exclude_self,
            )
            search_seconds = time.perf_counter() - started
            name = f"dense{suffix}"
            bench.write_trec_run(run, self.run_path(f"{slug}__{name}"), name)
            dense_runs[suffix] = run
            results[name] = self.evaluate(
                f"{slug}/{name}",
                run,
                {
                    "query_encode_ms_per_query": round(1000 * encode_seconds / len(qids), 2),
                    "search_ms_per_query": round(1000 * search_seconds / len(qids), 2),
                },
            )

        fusion_settings = {"rrf_k60_w1": PAPER_DEFAULT_RRF, "rrf_k1_w3": APP_DEFAULT_RRF}
        tuned = scifact_train_rrf(model_name)
        if tuned:
            fusion_settings["rrf_scifact_train_tuned"] = tuned
        for suffix, _ in query_sets:
            lexical = bm25_runs["bm25" + suffix]
            for name, setting in fusion_settings.items():
                fused = bench.rrf(
                    [lexical, dense_runs[suffix]],
                    k=setting["k"],
                    weights=setting["weights"],
                    depth=DEPTH,
                )
                full_name = name + suffix
                bench.write_trec_run(fused, self.run_path(f"{slug}__{full_name}"), full_name)
                results[full_name] = self.evaluate(f"{slug}/{full_name}", fused, {"rrf": setting})

        bm25_table = bench.per_query_metrics(bm25_runs["bm25"], self.qrels, cutoff=CUTOFF)
        significance = {}
        for name in ("rrf_k1_w3", "rrf_k60_w1", "rrf_scifact_train_tuned"):
            if name not in results:
                continue
            significance[f"{name}_vs_bm25"] = bench.paired_bootstrap(
                results[name]["_table"], bm25_table, "nDCG@10"
            )
            significance[f"{name}_vs_dense"] = bench.paired_bootstrap(
                results[name]["_table"], results["dense"]["_table"], "nDCG@10"
            )
        significance["dense_vs_bm25"] = bench.paired_bootstrap(
            results["dense"]["_table"], bm25_table, "nDCG@10"
        )
        if self.prf:
            significance["dense_prf_vs_dense"] = bench.paired_bootstrap(
                results["dense_prf"]["_table"], results["dense"]["_table"], "nDCG@10"
            )

        self.save(
            output.name,
            {
                "config": {
                    **self.common_config(),
                    "model": model_name,
                    "model_revision": revision,
                    "device": device,
                    "prefixes": MODEL_PREFIXES.get(model_name, ("", "")),
                    "normalize_embeddings": True,
                    "rrf_settings": fusion_settings,
                    "rrf_selection": "fixed before seeing target data (SciFact train / defaults)",
                    "encode": encode_info,
                    "corpus_embedding_wall_seconds": round(corpus_seconds, 1),
                    "peak_rss_mib": peak_rss_mib(),
                    "bootstrap": {"samples": 2000, "seed": 42, "metric": "nDCG@10"},
                },
                "significance": significance,
                "results": results,
            },
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset")
    parser.add_argument("--split", default="test")
    parser.add_argument("--models", nargs="*", default=list(DEFAULT_MODELS))
    parser.add_argument("--no-prf", dest="prf", action="store_false")
    parser.add_argument("--device", default=None, help="cuda / mps / cpu (default: auto)")
    parser.add_argument("--force", action="store_true", help="Recompute finished results")
    args = parser.parse_args()

    experiment = Experiment(args.dataset, args.split, args.prf, args.force)
    bm25_runs = experiment.run_bm25()
    device = args.device or bench.select_device()
    for model_name in args.models:
        experiment.run_model(model_name, bm25_runs, device)
    experiment.log(f"done; peak RSS {peak_rss_mib()} MiB")


if __name__ == "__main__":
    main()
