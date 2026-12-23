"""Presentation helpers for the Streamlit application."""

from __future__ import annotations

import html

from paperlens.models import SearchHit

APP_CSS = """
<style>
:root {
  --pl-primary: #1E3A5F;
  --pl-secondary: #334155;
  --pl-accent: #B45309;
  --pl-bg: #F8FAFC;
  --pl-card: #FFFFFF;
  --pl-muted: #E9EEF5;
  --pl-border: #CBD5E1;
  --pl-text: #0F172A;
  --pl-subtle: #475569;
}

.stApp { background: var(--pl-bg); }
.block-container { max-width: 1120px; padding-top: 2.2rem; padding-bottom: 4rem; }

h1, h2, h3 { color: var(--pl-text); letter-spacing: -0.02em; }
h1 { font-family: Georgia, "Times New Roman", serif; font-weight: 700; }
p, li, label, [data-testid="stCaptionContainer"] { line-height: 1.55; }

.pl-header {
  border-left: 5px solid var(--pl-accent);
  padding: 0.2rem 0 0.2rem 1.1rem;
  margin: 0 0 1.6rem 0;
}
.pl-eyebrow {
  color: var(--pl-accent);
  font-size: 0.82rem;
  font-weight: 700;
  letter-spacing: 0.09em;
  text-transform: uppercase;
  margin-bottom: 0.25rem;
}
.pl-title {
  color: var(--pl-primary);
  font-family: Georgia, "Times New Roman", serif;
  font-size: clamp(2.1rem, 5vw, 3.6rem);
  font-weight: 700;
  letter-spacing: -0.045em;
  line-height: 1.05;
  margin: 0;
}
.pl-subtitle { color: var(--pl-subtle); font-size: 1.05rem; margin: 0.55rem 0 0 0; }

.pl-method-note {
  background: #EFF6FF;
  border: 1px solid #BFDBFE;
  border-radius: 10px;
  color: #1E3A5F;
  margin: 0.4rem 0 1.2rem 0;
  padding: 0.75rem 0.9rem;
}
.pl-badge {
  background: var(--pl-muted);
  border: 1px solid var(--pl-border);
  border-radius: 999px;
  color: var(--pl-secondary);
  display: inline-block;
  font-size: 0.76rem;
  font-weight: 700;
  line-height: 1;
  margin: 0 0.35rem 0.35rem 0;
  padding: 0.36rem 0.62rem;
}
.pl-badge--accent { background: #FFF7ED; border-color: #FED7AA; color: #9A3412; }
.pl-evidence {
  background: #F8FAFC;
  border-left: 3px solid var(--pl-primary);
  color: var(--pl-secondary);
  margin: 0.8rem 0;
  padding: 0.65rem 0.85rem;
}
.pl-evidence-source { color: #64748B; font-size: 0.8rem; font-weight: 400; }
.pl-rank {
  color: var(--pl-accent);
  font-size: 0.83rem;
  font-weight: 800;
  letter-spacing: 0.06em;
  text-transform: uppercase;
}
.pl-score { color: var(--pl-primary); font-variant-numeric: tabular-nums; font-weight: 800; }
.pl-score-parts { color: #475569; font-size: 0.85rem; font-variant-numeric: tabular-nums; }
.pl-step {
  background: var(--pl-card);
  border: 1px solid var(--pl-border);
  border-radius: 12px;
  min-height: 132px;
  padding: 1rem;
}
.pl-step-number { color: var(--pl-accent); font-size: 0.8rem; font-weight: 800; }
.pl-step-title { color: var(--pl-primary); font-weight: 800; margin: 0.2rem 0 0.35rem; }

div[data-testid="stForm"], div[data-testid="stVerticalBlockBorderWrapper"] {
  background: var(--pl-card);
  border-color: var(--pl-border);
}
.stButton > button, .stFormSubmitButton > button { min-height: 44px; }
:is(button, input, textarea, select, a):focus-visible {
  outline: 3px solid #B45309 !important;
  outline-offset: 2px !important;
}

@media (max-width: 640px) {
  .block-container { padding-left: 1rem; padding-right: 1rem; padding-top: 1.2rem; }
  .pl-title { font-size: 2.25rem; }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { scroll-behavior: auto !important; transition: none !important; }
}
</style>
"""

METHOD_LABELS = {
    "BM25（字面檢索）": "bm25",
    "Dense（語意檢索）": "dense",
    "Hybrid（BM25 + Dense）": "hybrid",
}

METHOD_EXPLANATIONS = {
    "bm25": "依照查詢詞在論文中出現的位置與稀有程度排序，適合精確術語。",
    "dense": "把查詢與論文轉成向量，依語意相似度排序；第一次使用需要載入模型。",
    "hybrid": "分別取得 BM25 與 Dense 名次，再用 RRF 合併，避免直接比較不同尺度的分數。",
}


def safe(value: object) -> str:
    return html.escape(str(value), quote=True)


PRIMARY_SCORE_LABELS = {"hybrid": "RRF 分數", "bm25": "BM25 分數", "dense": "Dense 相似度"}


def _component(hit: SearchHit, name: str, label: str) -> str:
    score = hit.component_scores.get(name)
    rank = hit.component_scores.get(f"{name}_rank")
    if score is None:
        pool_size = hit.component_scores.get("pool_size")
        if name == "bm25" and hit.component_scores.get("bm25_outside") == 0:
            return f"{label} —（沒有對上任何查詢詞）"
        if pool_size is not None:
            return f"{label} —（排在第 {int(pool_size)} 名之後）"
        return f"{label} —（未進候選名單）"
    rank_text = f"（第 {int(rank)} 名）" if rank is not None else ""
    return f"{label} {score:.2f}{rank_text}"


def result_header(hit: SearchHit) -> str:
    label = PRIMARY_SCORE_LABELS.get(hit.method, "分數")
    html = (
        f'<span class="pl-rank">Rank {hit.rank}</span>'
        f' &nbsp; <span class="pl-score">{label} {hit.score:.4f}</span>'
    )
    if hit.method == "hybrid":
        parts = [_component(hit, "bm25", "BM25"), _component(hit, "dense", "Dense")]
        html += f' &nbsp; <span class="pl-score-parts">{" · ".join(parts)}</span>'
    return html


def badges(values: list[str], *, accent: bool = False) -> str:
    modifier = " pl-badge--accent" if accent else ""
    return "".join(f'<span class="pl-badge{modifier}">{safe(value)}</span>' for value in values)


EVIDENCE_SOURCE_NOTE = "依查詢詞重疊選出"
NO_OVERLAP_NOTE = "摘要中沒有句子包含查詢詞；這篇可能是靠語意相似度（Dense）找到的。"


def evidence_box(sentence: str) -> str:
    heading = (
        "<strong>最可能相關的句子</strong>"
        f'<span class="pl-evidence-source"> · {EVIDENCE_SOURCE_NOTE}</span>'
    )
    body = safe(sentence) if sentence else f"<em>{NO_OVERLAP_NOTE}</em>"
    return f'<div class="pl-evidence">{heading}<br>{body}</div>'


FALLBACK_RELEVANCE_THRESHOLD = 0.60


def relevance_message(
    top_score: float | None, threshold: float | None
) -> tuple[str, str] | None:
    """Return (level, text) describing whether the corpus seems to cover the query."""

    if top_score is None or threshold is None:
        return None
    if top_score < threshold:
        return (
            "warning",
            "資料庫裡可能沒有和這句話相關的論文：最相近的一篇語意相似度只有 "
            f"{top_score:.2f}，低於門檻 {threshold:.2f}。以下結果僅供參考。",
        )
    return ("caption", f"最高語意相似度 {top_score:.2f}（門檻 {threshold:.2f}）。")


# Metric families in display order; metrics of the same family sit together.
METRIC_FAMILIES = ("nDCG", "Recall", "P", "MAP", "MRR")


def metric_family(name: str) -> str:
    return name.split("@", 1)[0]


def order_metrics(metrics: dict[str, float]) -> list[tuple[str, float]]:
    """Group metrics by family (nDCG, Recall, P, MAP, MRR), then by depth k."""

    def key(item: tuple[str, float]) -> tuple[int, int]:
        name = item[0]
        family = metric_family(name)
        rank = METRIC_FAMILIES.index(family) if family in METRIC_FAMILIES else len(METRIC_FAMILIES)
        depth = name.split("@", 1)[1] if "@" in name else ""
        return rank, int(depth) if depth.isdigit() else 0

    return sorted(((n, v) for n, v in metrics.items() if n != "queries"), key=key)

