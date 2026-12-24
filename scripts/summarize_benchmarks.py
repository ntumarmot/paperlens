#!/usr/bin/env python3
"""Collect results/benchmarks/<dataset>/*.json into Markdown and CSV tables.

Only numbers that exist on disk are reported; a missing model/dataset pair is
listed as NOT RUN.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT_ROOT / "results" / "benchmarks"
DATASETS = ("scifact", "scidocs", "litsearch")
TASKS = {
    "scifact": "科學主張 → 論文（BEIR test，300 queries）",
    "scidocs": "論文標題 → 被引用／共引論文（BEIR test，1,000 queries）",
    "litsearch": "文獻搜尋問題 → ML/NLP 論文（597 queries，title+abstract）",
}
DISPLAY = {"scifact": "SciFact", "scidocs": "SCIDOCS", "litsearch": "LitSearch"}
MODELS = (
    "BAAI/bge-base-en-v1.5",
    "BAAI/bge-small-en-v1.5",
    "intfloat/e5-small-v2",
    "sentence-transformers/multi-qa-MiniLM-L6-cos-v1",
)
SHORT = {
    "BAAI/bge-base-en-v1.5": "bge-base",
    "BAAI/bge-small-en-v1.5": "bge-small",
    "intfloat/e5-small-v2": "e5-small",
    "sentence-transformers/multi-qa-MiniLM-L6-cos-v1": "MiniLM",
}
METHOD_LABELS = {
    "dense": "Dense",
    "rrf_k60_w1": "RRF k=60, 1:1",
    "rrf_k1_w3": "RRF k=1, 1:3（App 預設）",
    "rrf_scifact_train_tuned": "RRF（SciFact train 調參）",
}
COLUMNS = (
    "nDCG@10",
    "MAP@10",
    "MRR@10",
    "P@10",
    "Recall@5",
    "Recall@10",
    "Recall@20",
    "Recall@100",
)


def load(dataset: str, name: str) -> dict | None:
    path = RESULTS / dataset / name
    return json.loads(path.read_text()) if path.exists() else None


def rows_for(dataset: str) -> list[dict]:
    rows = []
    bm25 = load(dataset, "bm25.json")
    if bm25:
        for key, label in (("bm25", "BM25"), ("bm25_prf", "BM25 + PRF")):
            if key in bm25["results"]:
                rows.append(
                    {
                        "dataset": dataset,
                        "model": "-",
                        "method": label,
                        "prf": "prf" in key,
                        **bm25["results"][key]["metrics"],
                    }
                )
    for model in MODELS:
        payload = load(dataset, model.replace("/", "--") + ".json")
        if not payload:
            continue
        for suffix in ("", "_prf"):
            for key, label in METHOD_LABELS.items():
                result = payload["results"].get(key + suffix)
                if not result:
                    continue
                if key == "rrf_scifact_train_tuned":
                    setting = result["rrf"]
                    if setting == {"k": 1, "weights": [1.0, 3.0]}:
                        continue  # same run as the app default row
                    label = f"RRF（SciFact train：k={setting['k']}, 1:{setting['weights'][1]:g}）"
                rows.append(
                    {
                        "dataset": dataset,
                        "model": SHORT[model],
                        "method": label + (" + PRF" if suffix else ""),
                        "prf": bool(suffix),
                        **result["metrics"],
                    }
                )
    return rows


def markdown_table(rows: list[dict]) -> str:
    header = "| 模型 | 方法 | " + " | ".join(COLUMNS) + " |"
    lines = [header, "|---|---|" + "---:|" * len(COLUMNS)]
    best = {column: max(row[column] for row in rows) for column in COLUMNS}
    for row in rows:
        cells = []
        for column in COLUMNS:
            text = f"{row[column]:.4f}"
            cells.append(f"**{text}**" if row[column] == best[column] else text)
        lines.append(f"| {row['model']} | {row['method']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def headline(datasets: list[str]) -> str:
    lines = [
        "| 資料集 | BM25 | bge-base Dense | RRF k=1, 1:3 | RRF − BM25（95% CI） | RRF − Dense（95% CI） |",  # noqa: E501
        "|---|---:|---:|---:|---|---|",
    ]
    for dataset in datasets:
        bm25 = load(dataset, "bm25.json")
        model = load(dataset, "BAAI--bge-base-en-v1.5.json")
        if not bm25 or not model:
            lines.append(f"| {dataset} | NOT RUN | NOT RUN | NOT RUN | | |")
            continue
        sig = model["significance"]

        def ci(key: str, sig: dict = sig) -> str:
            s = sig[key]
            return f"{s['diff']:+.4f} [{s['ci95_low']:+.4f}, {s['ci95_high']:+.4f}]"

        lines.append(
            f"| {dataset} | {bm25['results']['bm25']['metrics']['nDCG@10']:.4f} "
            f"| {model['results']['dense']['metrics']['nDCG@10']:.4f} "
            f"| {model['results']['rrf_k1_w3']['metrics']['nDCG@10']:.4f} "
            f"| {ci('rrf_k1_w3_vs_bm25')} | {ci('rrf_k1_w3_vs_dense')} |"
        )
    return "\n".join(lines)


def runtime_table(datasets: list[str]) -> str:
    lines = [
        "| 資料集 | 模型 | 裝置 | 文件數 | 編碼 docs/s | 語料編碼秒數 | query 編碼 ms/q | 峰值 RSS MiB |",  # noqa: E501
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for dataset in datasets:
        for model in MODELS:
            payload = load(dataset, model.replace("/", "--") + ".json")
            if not payload:
                continue
            config = payload["config"]
            encode = config["encode"]
            lines.append(
                f"| {dataset} | {SHORT[model]} | {config['device']} | {config['documents']:,} "
                f"| {encode.get('docs_per_second_this_session') or '快取'} "
                f"| {encode.get('encode_seconds_this_session') or '快取'} "
                f"| {payload['results']['dense']['query_encode_ms_per_query']} "
                f"| {config['peak_rss_mib']} |"
            )
    return "\n".join(lines)


# Reference categorical slots (dataviz palette, light mode), assigned in fixed order.
SERIES_COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")


def svg_grouped_bars(
    title: str, groups: list[str], series: list[str], values: dict, path: Path
) -> None:
    """Static grouped column chart (SVG) for slides; each bar has a hover tooltip."""

    width, height = 960, 520
    left, right, top, bottom = 64, 24, 96, 64
    plot_w, plot_h = width - left - right, height - top - bottom
    peak = max((v for v in values.values() if v is not None), default=1.0)
    y_max = max(0.1, (int(peak * 10) + 1) / 10)
    band = plot_w / len(groups)
    bar = min(24.0 + 2, (band * 0.7) / len(series))  # <= 24px mark + 2px gap
    gap = 2
    label_size = 12 if len(series) <= 3 else 10
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'font-family="Inter, -apple-system, Segoe UI, sans-serif">',
        f'<rect width="{width}" height="{height}" fill="#fcfcfb"/>',
        f'<text x="{left}" y="36" font-size="22" font-weight="600" fill="#0b0b0b">{title}</text>',
    ]
    legend_x = left
    for index, name in enumerate(series):
        parts.append(
            f'<rect x="{legend_x}" y="56" width="12" height="12" rx="2" '
            f'fill="{SERIES_COLORS[index]}"/>'
            f'<text x="{legend_x + 18}" y="66" font-size="14" fill="#52514e">{name}</text>'
        )
        legend_x += 30 + 8 * len(name)
    for step in range(int(round(y_max * 10)) + 1):
        value = step / 10
        y = top + plot_h * (1 - value / y_max)
        parts.append(
            f'<line x1="{left}" x2="{width - right}" y1="{y:.1f}" y2="{y:.1f}" '
            f'stroke="#e6e5e0" stroke-width="1"/>'
            f'<text x="{left - 8}" y="{y + 4:.1f}" font-size="12" fill="#52514e" '
            f'text-anchor="end">{value:.1f}</text>'
        )
    for g_index, group in enumerate(groups):
        center = left + band * (g_index + 0.5)
        start = center - (bar * len(series)) / 2
        for s_index, name in enumerate(series):
            value = values.get((group, name))
            x = start + s_index * bar + gap / 2
            if value is None:
                parts.append(
                    f'<text x="{x + (bar - gap) / 2:.1f}" y="{top + plot_h - 6}" '
                    f'font-size="10" fill="#8a8984" text-anchor="middle">N/A</text>'
                )
                continue
            h = plot_h * value / y_max
            y = top + plot_h - h
            r = min(4.0, h / 2)
            w = bar - gap
            parts.append(
                f'<path d="M{x:.1f},{top + plot_h} V{y + r:.1f} Q{x:.1f},{y:.1f} {x + r:.1f},'
                f"{y:.1f} H{x + w - r:.1f} Q{x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f} "
                f'V{top + plot_h} Z" fill="{SERIES_COLORS[s_index]}">'
                f"<title>{group} · {name}: {value:.4f}</title></path>"
                f'<text x="{x + w / 2:.1f}" y="{y - 6:.1f}" font-size="{label_size}" '
                f'fill="#0b0b0b" text-anchor="middle">{f"{value:.3f}".lstrip("0")}</text>'
            )
        parts.append(
            f'<text x="{center:.1f}" y="{top + plot_h + 28}" font-size="15" fill="#0b0b0b" '
            f'text-anchor="middle">{DISPLAY.get(group, group)}</text>'
        )
    parts.append(
        f'<line x1="{left}" x2="{width - right}" y1="{top + plot_h}" y2="{top + plot_h}" '
        f'stroke="#52514e" stroke-width="1"/>'
    )
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def charts(datasets: list[str]) -> list[Path]:
    present = [d for d in datasets if load(d, "bm25.json")]
    if not present:
        return []
    written = []
    methods = {"BM25": None, "Dense (bge-base)": "dense", "RRF k=1, 1:3 (bge-base)": "rrf_k1_w3"}
    values = {}
    for dataset in present:
        bm25 = load(dataset, "bm25.json")
        model = load(dataset, "BAAI--bge-base-en-v1.5.json")
        values[(dataset, "BM25")] = bm25["results"]["bm25"]["metrics"]["nDCG@10"]
        for label, key in list(methods.items())[1:]:
            values[(dataset, label)] = (
                model["results"][key]["metrics"]["nDCG@10"] if model else None
            )
    path = RESULTS / "chart_methods_ndcg10.svg"
    svg_grouped_bars("nDCG@10 by dataset and method", present, list(methods), values, path)
    written.append(path)

    values = {}
    for dataset in present:
        for model in MODELS:
            payload = load(dataset, model.replace("/", "--") + ".json")
            values[(dataset, SHORT[model])] = (
                payload["results"]["dense"]["metrics"]["nDCG@10"] if payload else None
            )
    path = RESULTS / "chart_dense_models_ndcg10.svg"
    svg_grouped_bars(
        "Dense-only nDCG@10 by embedding model", present, [SHORT[m] for m in MODELS], values, path
    )
    written.append(path)
    return written


def read_per_query(dataset: str, name: str) -> dict[str, dict[str, float]]:
    path = RESULTS / dataset / "per_query" / f"{name}.csv"
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as handle:
        return {
            row.pop("query-id"): {key: float(value) for key, value in row.items()}
            for row in csv.DictReader(handle)
        }


def complementarity(datasets: list[str]) -> str:
    """How often each ranker finds a relevant paper in the top 10 when the other does not."""

    lines = [
        "| 資料集 | queries | 兩者皆中 | 只有 BM25 中 | 只有 Dense 中 | 皆未中 | RRF k=1, 1:3 中 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    slug = "BAAI--bge-base-en-v1.5"
    for dataset in datasets:
        bm25 = read_per_query(dataset, "bm25")
        dense = read_per_query(dataset, f"{slug}/dense")
        fused = read_per_query(dataset, f"{slug}/rrf_k1_w3")
        if not (bm25 and dense and fused):
            continue
        counts = {"both": 0, "bm25": 0, "dense": 0, "none": 0}
        for qid in bm25:
            lexical, semantic = bm25[qid]["Recall@10"] > 0, dense[qid]["Recall@10"] > 0
            key = (
                "both"
                if lexical and semantic
                else "bm25"
                if lexical
                else "dense"
                if semantic
                else "none"
            )
            counts[key] += 1
        hybrid_hits = sum(row["Recall@10"] > 0 for row in fused.values())
        lines.append(
            f"| {dataset} | {len(bm25)} | {counts['both']} | {counts['bm25']} | "
            f"{counts['dense']} | {counts['none']} | {hybrid_hits} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS / "SUMMARY.md")
    args = parser.parse_args()

    all_rows = []
    sections = [
        "# 跨資料集 zero-shot 檢索結果",
        "",
        "由 `scripts/summarize_benchmarks.py` 從 `results/benchmarks/` 自動產生，只列實際跑出的數字。"  # noqa: E501
        "所有 RRF 參數都在看到目標資料之前固定（RRF 原論文預設、App 預設，或 SciFact train 調出的值），"  # noqa: E501
        "沒有用任何目標資料集的 qrels 選參數。檢索深度 100；MAP@10／MRR@10 以前 10 名計算，"
        "MAP 分母為全部相關文件數。",
        "",
        "## 重點：nDCG@10（bge-base）",
        "",
        headline(list(DATASETS)),
        "",
        "差值為 paired bootstrap（2,000 次、seed 42）的平均差與 95% 信賴區間；區間不含 0 才算顯著。",  # noqa: E501
    ]
    for dataset in DATASETS:
        rows = rows_for(dataset)
        sections += ["", f"## {dataset}：{TASKS[dataset]}", ""]
        if not rows:
            sections.append("NOT RUN")
            continue
        all_rows += rows
        sections.append(markdown_table(rows))
        missing = [SHORT[m] for m in MODELS if not load(dataset, m.replace("/", "--") + ".json")]
        if missing:
            sections += ["", "NOT RUN：" + "、".join(missing)]
    sections += [
        "",
        "## BM25 與 Dense 的互補性（bge-base，前 10 名內至少一篇相關）",
        "",
        complementarity(list(DATASETS)),
        "",
        "## 執行成本",
        "",
        runtime_table(list(DATASETS)),
        "",
    ]
    args.output.write_text("\n".join(sections), encoding="utf-8")

    with (args.output.with_suffix(".csv")).open("w", encoding="utf-8", newline="") as handle:
        keys = ["dataset", "model", "method", "prf", "queries", *COLUMNS, "Recall@50"]
        writer = csv.DictWriter(handle, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_rows)
    for path in charts(list(DATASETS)):
        print(f"Wrote {path}")
    print(f"Wrote {args.output} and {args.output.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
