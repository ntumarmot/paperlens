"""PaperLens Streamlit application."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from paperlens.data_loader import DatasetError, discover_datasets, load_beir_dataset
from paperlens.dense import DenseModelError
from paperlens.evaluation import evaluate_method
from paperlens.models import RetrievalMethod, SearchResponse
from paperlens.openalex import OpenAlexClient, OpenAlexError
from paperlens.service import PaperLensService
from paperlens.ui import (
    APP_CSS,
    FALLBACK_RELEVANCE_THRESHOLD,
    METHOD_EXPLANATIONS,
    METHOD_LABELS,
    badges,
    evidence_box,
    metric_family,
    order_metrics,
    relevance_message,
    result_header,
)

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_ROOT / "data"

st.set_page_config(
    page_title="PaperLens",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(APP_CSS, unsafe_allow_html=True)


DATASET_NOTES = {
    "scifact": "已載入 BEIR SciFact 正式資料：科學主張 → 相關論文。",
    "scidocs": (
        "已載入 BEIR SCIDOCS：查詢是論文標題，相關文件是它引用或共同被引用的論文。"
        "這是引用預測，不是主張查證。"
    ),
    "litsearch": (
        "已載入 LitSearch：ML/NLP 文獻搜尋問題 → 論文（只用標題與摘要）。"
        "約 6 千篇原始資料沒有標題與摘要，仍保留在語料中。"
        "「可能沒有相關論文」門檻是在 SciFact 上選的，這裡僅供參考。"
    ),
}


@st.cache_resource(show_spinner=False)
def get_service(dataset_path: str) -> PaperLensService:
    dataset = load_beir_dataset(dataset_path)
    return PaperLensService(dataset, cache_dir=DATA_ROOT / "cache")


def dataset_status(service: PaperLensService) -> None:
    dataset = service.dataset
    st.sidebar.markdown("### 資料狀態")
    st.sidebar.metric("論文數", f"{len(dataset.documents):,}")
    st.sidebar.metric("查詢數", f"{len(dataset.queries):,}")
    st.sidebar.caption(f"qrels split：{dataset.split}")
    if dataset.root.name == "demo":
        st.sidebar.warning("目前是合成 demo 資料，不能當作正式實驗結果。")
    else:
        st.sidebar.success(DATASET_NOTES.get(dataset.root.name, f"已載入 {dataset.root.name}。"))


def render_search_response(response: SearchResponse, openalex: OpenAlexClient) -> None:
    if not response.hits:
        st.info("沒有結果。請換一個較完整的科學主張。")
        return

    left, middle, right = st.columns(3)
    left.metric("結果數", len(response.hits))
    middle.metric("檢索時間", f"{response.latency_ms:.0f} ms")
    right.metric("方法", response.method.upper())

    message = relevance_message(response.top_dense_score, response.relevance_threshold)
    if message:
        level, text = message
        if level == "warning":
            st.warning(text)
        else:
            st.caption(text)

    if response.expanded_query:
        st.info(f"擴展後查詢：{response.expanded_query}")
    for notice in response.notices:
        st.caption(notice)

    st.markdown(
        f'<div class="pl-method-note">{METHOD_EXPLANATIONS[response.method]}</div>',
        unsafe_allow_html=True,
    )
    st.caption("相關性不等於真實性：PaperLens 找的是可能相關的論文，不會判定主張真假。")

    for hit in response.hits:
        with st.container(border=True):
            rank_col, id_col = st.columns([3, 1])
            rank_col.markdown(result_header(hit), unsafe_allow_html=True)
            id_col.caption(f"Document ID: {hit.document.doc_id}")
            st.markdown(f"### {hit.document.display_title}")

            metadata_badges = []
            if hit.document.metadata.get("year"):
                metadata_badges.append(str(hit.document.metadata["year"]))
            if hit.document.metadata.get("source"):
                metadata_badges.append(str(hit.document.metadata["source"]))
            if metadata_badges:
                st.markdown(badges(metadata_badges), unsafe_allow_html=True)

            st.write(hit.document.abstract or "這筆資料沒有摘要。")
            st.markdown(evidence_box(hit.best_sentence), unsafe_allow_html=True)
            if hit.matched_terms:
                st.markdown(
                    badges([f"命中詞：{term}" for term in hit.matched_terms], accent=True),
                    unsafe_allow_html=True,
                )

            with st.expander("查看排名細節與 OpenAlex 資料"):
                if hit.component_scores:
                    component_frame = pd.DataFrame(
                        {
                            "訊號": list(hit.component_scores),
                            "數值": list(hit.component_scores.values()),
                        }
                    )
                    st.dataframe(component_frame, hide_index=True, width="stretch")

                cached = openalex.get_cached(hit.document)
                if cached:
                    st.markdown("**OpenAlex 快取**")
                    st.write(cached.get("display_name", ""))
                    meta_left, meta_right = st.columns(2)
                    meta_left.metric("被引用次數", int(cached.get("cited_by_count", 0)))
                    meta_right.metric("標題比對分數", f"{float(cached.get('match_score', 0)):.2f}")
                    authors = cached.get("authors") or []
                    if authors:
                        st.caption("作者：" + "、".join(authors[:8]))
                    if cached.get("primary_location"):
                        st.link_button("開啟論文頁面", cached["primary_location"])
                elif os.getenv("OPENALEX_API_KEY"):
                    if st.button(
                        "向 OpenAlex 查詢並寫入快取",
                        key=f"openalex-{hit.document.doc_id}",
                    ):
                        try:
                            with st.spinner("正在查詢 OpenAlex…"):
                                openalex.fetch(hit.document)
                            st.success("已寫入快取，重新整理後即可查看。")
                            st.rerun()
                        except OpenAlexError as exc:
                            st.error(str(exc))
                else:
                    st.caption("尚無快取。設定 OPENALEX_API_KEY 後可在開發期間更新資料。")


def render_evaluation(service: PaperLensService) -> None:
    st.subheader("固定 qrels 評估")
    st.write(
        "這裡用資料集提供的 relevant documents 計算 MAP@k、MRR@k、Recall、Precision 與 nDCG。"
        "正式報告應在參數凍結後才記錄 test 結果。"
    )
    method_label = st.selectbox("評估方法", list(METHOD_LABELS), key="eval-method")
    top_k = st.slider("評估深度 k", min_value=5, max_value=20, value=10, key="eval-k")
    use_expansion = st.checkbox("加入 pseudo-relevance feedback", key="eval-prf")

    if st.button("開始評估", type="primary", width="stretch"):
        progress_bar = st.progress(0, text="準備評估")

        def update_progress(done: int, total: int) -> None:
            progress_bar.progress(done / max(total, 1), text=f"已完成 {done}/{total} 個查詢")

        try:
            result = evaluate_method(
                service,
                METHOD_LABELS[method_label],
                top_k=top_k,
                use_expansion=use_expansion,
                progress=update_progress,
            )
        except DenseModelError as exc:
            st.error(str(exc))
            return
        progress_bar.empty()
        st.session_state["evaluation_result"] = result

    result = st.session_state.get("evaluation_result")
    if result:
        frame = pd.DataFrame(
            [
                {"類別": metric_family(name), "指標": name, "數值": value}
                for name, value in order_metrics(result.metrics)
            ]
        )
        count = int(result.metrics.get("queries", 0))
        st.caption(f"方法：{result.method}；納入 {count} 個有 qrels 的查詢。")
        chart = px.bar(
            frame,
            x="指標",
            y="數值",
            text_auto=".3f",
            color="類別",
            color_discrete_sequence=["#1E3A5F", "#B45309", "#64748B", "#0F766E", "#334155"],
            category_orders={"指標": list(frame["指標"])},
        )
        chart.update_layout(showlegend=False, yaxis_range=[0, 1], height=390)
        st.plotly_chart(chart, width="stretch")
        st.dataframe(
            frame.style.format({"數值": "{:.4f}"}),
            hide_index=True,
            width="stretch",
        )


def render_about() -> None:
    st.subheader("資料如何流過系統")
    columns = st.columns(4)
    steps = [
        ("01", "輸入", "使用者輸入一段科學主張或研究問題。"),
        ("02", "雙路檢索", "BM25 找精確詞，Dense 找語意相近內容。"),
        ("03", "名次融合", "Hybrid 用 RRF 合併名次，不混用原始分數尺度。"),
        ("04", "解釋與評估", "顯示命中原因，並用 qrels 計算可重現指標。"),
    ]
    for column, (number, title, body) in zip(columns, steps, strict=True):
        column.markdown(
            f'<div class="pl-step"><div class="pl-step-number">{number}</div>'
            f'<div class="pl-step-title">{title}</div><div>{body}</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("### 系統邊界")
    st.markdown(
        "- PaperLens 是資訊檢索系統，不是醫療建議工具。\n"
        "- 最可能相關的句子只用 query term overlap 選出，不代表支持或反駁。\n"
        "- OpenAlex 是補充 metadata 的可選功能，核心搜尋不依賴網路。\n"
        "- Demo 資料是合成測試資料；正式數字必須使用 SciFact。"
    )


def apply_example_to_query() -> None:
    st.session_state["query_input"] = st.session_state["example_query"]


st.markdown(
    """
    <header class="pl-header">
      <div class="pl-eyebrow">NTU Text Mining · Group 18</div>
      <h1 class="pl-title">PaperLens</h1>
      <p class="pl-subtitle">用可解釋的混合檢索，快速找到與科學主張相關的論文。</p>
    </header>
    """,
    unsafe_allow_html=True,
)

available_datasets = discover_datasets(PROJECT_ROOT)
if not available_datasets:
    st.error("找不到可用資料集。請確認 data/demo 仍存在。")
    st.stop()

st.sidebar.title("搜尋設定")
dataset_label = st.sidebar.selectbox("資料集", list(available_datasets))
dataset_key = str(available_datasets[dataset_label])
dataset_changed = st.session_state.get("active_dataset") != dataset_key
if dataset_changed:
    st.session_state["active_dataset"] = dataset_key
    st.session_state.pop("search_response", None)
    st.session_state.pop("evaluation_result", None)
    st.session_state.pop("query_input", None)
    st.session_state.pop("example_query", None)
try:
    service = get_service(dataset_key)
except DatasetError as exc:
    st.error(str(exc))
    st.stop()

dataset_status(service)
openalex_client = OpenAlexClient(DATA_ROOT / "openalex_cache.json")

search_tab, evaluation_tab, about_tab = st.tabs(["搜尋", "評估", "系統說明"])

with search_tab:
    examples = [query.text for query in service.dataset.queries[:8]]
    if "query_input" not in st.session_state:
        st.session_state["query_input"] = examples[0]
    st.selectbox(
        "範例查詢",
        examples,
        key="example_query",
        on_change=apply_example_to_query,
        help="選取後會填入下方輸入框，仍可自行修改。",
    )
    with st.form("search-form"):
        query_text = st.text_area(
            "科學主張或研究問題",
            key="query_input",
            height=92,
            placeholder="例如：Vitamin D supplementation reduces respiratory infection risk",
        )
        option_left, option_middle, option_right = st.columns([2, 1, 1])
        with option_left:
            method_label = st.selectbox("檢索方法", list(METHOD_LABELS), index=2)
        with option_middle:
            top_k = st.number_input("結果數", min_value=3, max_value=20, value=8, step=1)
        with option_right:
            use_expansion = st.checkbox("查詢擴展", help="從 BM25 前三名加入少量高頻詞。")
        default_threshold = service.relevance_threshold or FALLBACK_RELEVANCE_THRESHOLD
        with st.expander("進階：「可能沒有相關論文」提示"):
            check_relevance = st.checkbox(
                "第一名的語意相似度太低時提示我",
                value=True,
                help="結果仍會照常顯示，只是在上方加上提示。",
            )
            relevance_threshold = st.slider(
                "相似度門檻",
                min_value=0.30,
                max_value=0.90,
                value=float(default_threshold),
                step=0.01,
                help=(
                    f"預設 {default_threshold:.2f}，是在 SciFact 練習卷上選的："
                    "正常的生醫問題約 3% 會被誤判，和生醫無關的問題幾乎都會被抓到。"
                    "調高會更嚴格（更常提示），調低會更寬鬆。"
                ),
            )
        submitted = st.form_submit_button("搜尋相關論文", type="primary", width="stretch")

    if submitted:
        if not query_text.strip():
            st.warning("請先輸入科學主張或研究問題。")
        else:
            method: RetrievalMethod = METHOD_LABELS[method_label]  # type: ignore[assignment]
            try:
                with st.spinner("正在建立索引並搜尋…"):
                    response = service.search(
                        query_text,
                        method=method,
                        top_k=int(top_k),
                        use_expansion=use_expansion,
                        check_relevance=check_relevance,
                        relevance_threshold=relevance_threshold,
                    )
                st.session_state["search_response"] = response
            except DenseModelError as exc:
                st.error(str(exc))

    stored_response = st.session_state.get("search_response")
    if stored_response:
        render_search_response(stored_response, openalex_client)
    else:
        st.info("選擇範例或輸入自己的科學主張，再按下「搜尋相關論文」。")

with evaluation_tab:
    render_evaluation(service)

with about_tab:
    render_about()
