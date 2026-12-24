# PaperLens

PaperLens 是第 18 組的文字探勘期末專案：輸入一段科學主張或研究問題，系統會用
BM25、Sentence Transformers 與 Reciprocal Rank Fusion（RRF）找出可能相關的論文，
並顯示排名依據與可重現的資訊檢索評估。

> PaperLens 是資訊檢索系統，不是事實查核或醫療建議工具。搜尋到「相關」論文，不代表
> 論文支持該主張，也不代表主張為真。

**第一次接觸這個專案？** 先看 [白話介紹](docs/專案白話介紹.md)（不需要任何程式背景），
要安裝和操作請看 [操作手冊](docs/操作手冊.md)。

## 目前完成的功能

- BM25 字面檢索，附查詢詞貢獻與命中詞。
- Sentence Transformers 語意檢索，embeddings 會快取在本機。
- Hybrid retrieval：用 RRF 合併 BM25 與 Dense 名次。
- Pseudo-relevance feedback：從 BM25 前幾名加入少量擴展詞。
- Streamlit 操作介面、範例查詢、結果說明與方法切換。
- SciFact qrels 評估：MAP@k、MRR@k、Recall@k、P@k、nDCG@k。
- 「可能沒有相關論文」提示：第一名的語意相似度低於門檻時提醒使用者，門檻可在介面自訂。
- OpenAlex metadata 本機快取；沒有網路或 API key 時核心搜尋仍能運作。
- 內建 12 篇合成 demo 資料，讓新環境可以先驗證流程。
- 下載正式 BEIR SciFact 資料與預先建立索引的腳本。

## 系統流程

```mermaid
flowchart LR
    Q[科學主張] --> B[BM25]
    Q --> D[Dense retrieval]
    B --> R[RRF rank fusion]
    D --> R
    R --> E[結果與排名解釋]
    E --> O[OpenAlex cache\n可選]
    T[SciFact qrels] --> M[Evaluation]
    R --> M
```

- **輸入**：一段英文科學主張或研究問題。
- **處理**：BM25 比對精確詞；Dense 比對語意；Hybrid 用 RRF 合併兩邊名次。
- **輸出**：論文排序、命中詞、可能相關句子、各方法分數與評估指標。

## 快速開始

建議使用 Python 3.12。專案已提交 `uv.lock`，可重建相同的 Python 相依環境。

```bash
git clone https://github.com/ntumarmot/paperlens.git
cd paperlens

uv sync --extra dev
uv run python scripts/prepare_demo.py
uv run streamlit run app.py
```

瀏覽器開啟 Streamlit 顯示的本機網址，預設通常是 `http://localhost:8501`。

如果電腦沒有 `uv`，也可以使用一般 virtual environment：

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python scripts/prepare_demo.py
streamlit run app.py
```

## 使用正式 SciFact

```bash
uv run python scripts/download_scifact.py
uv run python scripts/build_indexes.py scifact
uv run streamlit run app.py
```

第一個指令會下載約 2.7 MiB 的 BEIR SciFact 壓縮檔；第二個指令會下載
`BAAI/bge-base-en-v1.5`（約 440 MB）並建立 5,183 篇論文的 embeddings。
完成後重新整理網頁，系統會自動改用 SciFact；沒有下載 SciFact 時，才會使用內建的 12 篇 Demo 資料。

若展示電腦可能沒有網路，請在有網路時先執行上述三個步驟。正式資料、模型索引與虛擬環境
不會提交到 Git，因為它們都能由腳本重建。

## OpenAlex（可選）

OpenAlex 只補充作者、引用次數與論文連結，不參與核心排名。先設定環境變數：

```bash
export OPENALEX_API_KEY='your-key'
export OPENALEX_MAILTO='your-email@example.com'
uv run streamlit run app.py
```

在結果卡片展開「排名細節與 OpenAlex 資料」，再按查詢按鈕。成功配對的簡化結果會寫入
`data/openalex_cache.json`。標題相似度低於門檻時，系統寧可不配對，也不會寫入可能錯誤的結果。

## 實測結果

以下數字都是本機實際跑出的結果（BEIR SciFact test：5,183 篇論文、300 個 queries，評估深度 10，
不使用 query expansion）。所有參數與模型都**只依 train qrels 選擇**，test 只用來回報。

| 方法 | MAP@10 | MRR@10 | Recall@10 | P@10 | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| BM25 | 0.6024 | 0.6113 | 0.7712 | 0.0850 | 0.6468 |
| Dense（MiniLM） | 0.5025 | 0.5166 | 0.6584 | 0.0753 | 0.5446 |
| Hybrid（MiniLM，RRF `k = 60`，原論文預設） | 0.5902 | 0.6027 | 0.7834 | 0.0877 | 0.6405 |
| Hybrid（MiniLM，RRF `k = 1`，報告中的設定） | 0.6027 | 0.6122 | 0.7969 | 0.0890 | 0.6532 |
| Dense（bge-base） | 0.6960 | 0.7069 | 0.8709 | 0.0983 | 0.7421 |
| **Hybrid（bge-base，RRF `k = 1`、權重 1:3，目前預設）** | **0.6999** | **0.7116** | **0.8852** | **0.0997** | **0.7487** |

### RRF 調參（MiniLM）

BEIR SciFact 沒有 validation split，所以用 **train qrels（809 個 claims）** 調參。
搜尋 `k ∈ {1, 5, 10, 30, 60}`、Dense 權重 `w ∈ {0.25, 0.5, 0.75, 1.0}`（BM25 權重固定為 1），
選出 `k = 1, w = 1`。原論文預設 `k = 60` 時，兩邊都排在中段的文件會擠掉只被其中一邊排在前面的正確答案。

```bash
uv run python scripts/tune_rrf.py   # 結果：results/rrf_tuning.json
```

### Dense 模型比較

用同樣的 train-only 流程比較四個模型：每個模型各自在 train 上調 RRF
（`k ∈ {1, 5, 10, 30, 60}`，Dense 權重擴大到 `{0.25, …, 5.0}`，也把「只用 Dense」當成一個選項），
再依 train nDCG@10 選模型。BGE 與 E5 會自動加上它們訓練時使用的 query／passage 前綴。

| Dense 模型 | 選出的 RRF | train Hybrid | test Dense | test Hybrid |
|---|---|---:|---:|---:|
| `multi-qa-MiniLM-L6-cos-v1` | k=1, w=1 | 0.681 | 0.545 | 0.653 |
| `BAAI/bge-small-en-v1.5` | k=10, w=3 | 0.754 | 0.706 | 0.718 |
| `intfloat/e5-small-v2` | k=1, w=1.5 | 0.733 | 0.696 | 0.727 |
| **`BAAI/bge-base-en-v1.5`** | **k=1, w=3** | **0.774** | **0.742** | **0.749** |

（數字皆為 nDCG@10。）換成更強的模型後，Dense 單獨就贏過 BM25，所以最佳權重偏向 Dense；
BM25 仍能補回字面比對的案例，讓 Hybrid 在所有 test 指標上都是最好的。

```bash
uv run python scripts/compare_dense_models.py   # 結果：results/dense_model_comparison.json
```

預設值定義在 `src/paperlens/dense.py` 的 `DEFAULT_MODEL`，以及 `src/paperlens/service.py` 的
`DEFAULT_RRF_K`、`DEFAULT_RRF_WEIGHTS`。舊的 `k = 60` 結果保留在
[`results/scifact_test_baseline.json`](results/scifact_test_baseline.json)。
用原本的 CLI 重跑一次 SciFact，數字與上表完全相同，結果在 `results/scifact_reproduction/`。

## 跨領域 zero-shot 實驗（SCIDOCS、LitSearch）

把 SciFact 上選好的設定**原封不動**搬到兩個新領域，目標資料的 qrels 只用來回報、不用來選任何參數。
完整說明見 [跨領域實驗報告](docs/跨領域實驗報告.md)，全部表格見
[`results/benchmarks/SUMMARY.md`](results/benchmarks/SUMMARY.md)。

| 資料集（任務） | BM25 | Dense（bge-base） | Hybrid（RRF k=1, 1:3） |
|---|---:|---:|---:|
| SciFact（主張 → 論文，300 queries） | 0.6468 | 0.7421 | **0.7487** |
| SCIDOCS（標題 → 引用論文，1,000 queries） | 0.1493 | **0.2185** | 0.2176 |
| LitSearch（ML/NLP 文獻搜尋，597 queries） | 0.3681 | 0.4490 | **0.4677** |

（nDCG@10；三個資料集用同一套流程，每個 ranker 取前 100 名再融合。）

- 四個 Dense 模型的排名在三個資料集上完全一致：bge-base > bge-small > e5-small > MiniLM。
- Hybrid 在三個資料集都顯著贏 BM25；贏 Dense 的幅度在 SciFact、LitSearch 顯著，SCIDOCS 則打平。
- RRF 原論文預設（k=60, 1:1）在 dense 模型強時反而變差；RRF 參數應跟著 dense 模型一起選。
- 查詢擴展（PRF）在 48 組比較中有 45 組讓 nDCG@10 下降，所以預設維持關閉。
- 分數高低不能跨資料集比較：三者的任務定義不同，SCIDOCS 的「相關」是引用關係，不是主張證據。

```bash
uv run python scripts/download_dataset.py scidocs     # ~19 MB，HF 上的 BEIR 官方檔案，固定 revision
uv run python scripts/download_dataset.py litsearch   # 只讀標題與摘要欄位，~35 MB
scripts/run_matrix.sh                                 # 3 資料集 × 4 模型；完成的組合會跳過
uv run python scripts/summarize_benchmarks.py         # 產生 SUMMARY.md / .csv 與圖表
uv run python scripts/build_indexes.py litsearch      # 讓 App 直接重用已算好的 embeddings
```

下載後重新整理網頁，側欄的資料集選單會出現 SCIDOCS 與 LitSearch。

## 重現評估

```bash
uv run paperlens-evaluate --dataset data/scifact --method bm25 --top-k 10
uv run paperlens-evaluate --dataset data/scifact --method dense --top-k 10
uv run paperlens-evaluate --dataset data/scifact --method hybrid --top-k 10
```

若要測試 query expansion，可加上 `--expand`。互動介面也提供相同的評估頁面。

## 測試與程式檢查

```bash
uv run ruff check .
uv run pytest --cov=paperlens --cov-report=term-missing
```

目前測試涵蓋 dataset validation、BM25 排名、dense cache、RRF、query expansion、
IR metrics、OpenAlex cache 與 service integration。

## 專案結構

```text
paperlens/
├── app.py                       # Streamlit 入口
├── data/
│   ├── demo/                    # 可提交的小型合成資料
│   ├── scifact/                 # 下載後產生，不提交
│   ├── scidocs/ litsearch/      # download_dataset.py 產生（含 manifest.json），不提交
│   └── cache/                   # embeddings，不提交
├── results/                     # 可重現的 baseline 結果
│   └── benchmarks/              # 跨領域實驗：每個資料集的 JSON、per-query CSV、SUMMARY、圖表
├── scripts/
│   ├── download_scifact.py      # 下載並安全解壓縮 SciFact
│   ├── download_dataset.py      # 下載 SCIDOCS / LitSearch 並轉成 BEIR 格式
│   ├── run_benchmark.py         # 凍結設定的跨領域實驗（可中斷續跑）
│   ├── run_matrix.sh            # 全部資料集 × 模型
│   ├── summarize_benchmarks.py  # 彙整表格與圖表
│   ├── build_indexes.py         # 建立 dense embeddings
│   ├── tune_rrf.py              # 在 train 上調 RRF 參數
│   ├── compare_dense_models.py  # 比較 Dense 模型
│   └── prepare_demo.py          # demo 快速準備
├── src/paperlens/
│   ├── benchmark.py             # 大語料批次檢索、embedding 快取、bootstrap
│   ├── bm25.py                  # BM25 與詞項貢獻
│   ├── dense.py                 # Sentence Transformer 與 cache
│   ├── hybrid.py                # RRF
│   ├── metrics.py               # IR metrics
│   ├── openalex.py              # API client 與保守配對
│   └── service.py               # 搜尋流程整合
└── tests/                       # 單元與整合測試
```

## 已知限制

- SciFact 的內容與 query 都是英文，目前 tokenizer 主要針對英文設計。
- LitSearch 原始語料約 9.7% 的文件沒有標題與摘要；它們保留在語料中，App 顯示為 "Untitled document"。
- 「可能沒有相關論文」的門檻是在 SciFact 上選的，用在 SCIDOCS / LitSearch 只供參考。
- 「最可能相關的句子」用 query-term overlap 選取，不是支持／反駁分類器。
- OpenAlex 的 title matching 仍可能找不到資料；找不到比錯配更安全。
- `bge-base` 約 440 MB，第一次建立索引比 MiniLM 慢；展示前請先在有網路時跑完 `build_indexes.py`。
- Streamlit 適合課堂 MVP 與單機 demo，不是高併發服務架構。

## 組員

- B12705011 黃元翔
- B12705057 陳以倫
- R15725045 王灝融
- B10801025 劉家齊

## 資料與方法來源

- [BEIR datasets](https://github.com/beir-cellar/beir/wiki/Datasets-available)
- [SciFact paper](https://aclanthology.org/2020.emnlp-main.609/)
- [Sentence Transformers semantic search](https://www.sbert.net/examples/sentence_transformer/applications/semantic-search/README.html)
- [OpenAlex API documentation](https://docs.openalex.org/)
