# 跨領域實驗：NPL（物理與電子工程）

測試 PaperLens 的 BM25 離開生醫領域後的表現。

> 以下全部只用 BM25，**不是** PaperLens 最終混合檢索的分數。混合檢索尚未在 NPL 上測試。

## 資料集

NPL（又稱 Vaswani）是英國國家物理實驗室的檢索測試集，內容為物理與電子工程的論文摘要。

| 項目 | 數量 |
|---|---:|
| 論文摘要 | 11,429 |
| 題目 | 93 |
| 相關標註 | 2,083 |
| 每題正確論文數（中位數） | 19 |

資料來自 [PyTerrier](https://github.com/terrier-org/pyterrier) 提供的副本。執行以下指令會下載並轉成 BEIR 格式，存到 `data/npl/`：

```bash
python scripts/prepare_npl.py
```

## NPL 結果

| 方法 | nDCG@10 | Recall@10 | P@10 | MRR@10 | MAP@10 |
|---|---:|---:|---:|---:|---:|
| BM25（原本的設定） | 0.354 | 0.170 | 0.274 | 0.651 | 0.120 |
| BM25 + PRF | 0.323 | 0.165 | 0.262 | 0.559 | 0.102 |
| BM25 + 詞幹還原 | 0.428 | 0.220 | 0.353 | 0.670 | 0.155 |
| BM25 + 詞幹還原 + PRF | 0.385 | 0.199 | 0.313 | 0.617 | 0.133 |

詞幹還原讓 nDCG@10 增加 0.074（paired bootstrap，95% CI 0.039 到 0.109，p < 0.001）。虛擬相關回饋（PRF）在兩種設定下都降低 nDCG@10。

## SciFact 對照（nDCG@10，只用 BM25）

| 資料 | 原本的設定 | 加上詞幹還原 | 差距 | p |
|---|---:|---:|---:|---:|
| 訓練集（809 題） | 0.639 | 0.669 | +0.030 | < 0.001 |
| 測試集（300 題） | 0.647 | 0.673 | +0.026 | 0.004 |

## 解讀時的注意事項

- 詞幹還原是看到 NPL 的 0.354 之後才加入的，不是事先設計。NPL 沒有訓練集，也沒有拿它調整參數。
- NPL 每題的正確論文遠多於 SciFact，兩邊的分數不能直接比較。
- 詞幹還原的程式尚未併入主程式。要重現相關數字，需要另外加入該功能。

## 檔案

| 檔案 | 內容 |
|---|---|
| `results/npl/bm25.json` | NPL，原本的設定，含逐題分數 |
| `results/npl/bm25_stemming.json` | NPL，加上詞幹還原，含逐題分數 |
| `results/scifact_stemming_bm25.json` | SciFact 開關詞幹還原的比較 |
| `scripts/prepare_npl.py` | 下載並轉換 NPL |

## 參考文獻

P. K. T. Vaswani and J. B. Cameron. 1970. *The National Physical Laboratory Experiments in Statistical Word Associations and their Use in Document Indexing and Retrieval*. Publication 42, National Physical Laboratory.
