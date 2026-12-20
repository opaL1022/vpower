# 最終結果的實驗數據

這裡放 `docs/final-results.md` 每一格的原始資料，共 9 個系統 × 4 種負載，另加計分結果。
檔案是從 `results/lad/` 複製來的，原始位置保留不動。
進 git 的檔案已把帳號換成 `<user>`，其他內容與原檔相同。

| 位置 | 內容 |
|--|--|
| `goodput.csv` | 所有 SLO 的 goodput，一列一個數字 |
| `attainment.csv` | 每個到達率的達標比例（v1 k=7.5、期限 k=3、joint） |
| `tables.md` | 同一批數字的 Markdown 表 |
| `sources.csv` | 每一格來自哪個 Slurm job、原始資料夾 |
| `trace_check.txt` | 各系統在同一到達率是否用同一組請求，以及計分用的單請求延遲 |
| `ref/<負載>.solo.json` | 計分用的單請求參考 |
| `raw/<負載>/<系統>/` | 原始輸出 |
| `make_tables.py` | 從 `raw/` 重新計分，產生上面的 CSV、`tables.md` 和 `trace_check.txt`，約 4 分鐘 |

`raw/<負載>/<系統>/` 裡的檔案：

- `*.r<到達率>.json`：該到達率的逐請求結果，包括 TTFT 和每個 token 的間隔。
- `*.solo.json`、`*.warm.json`：單請求測試、暖機。
- `*.server_info.json`、`*.lp.json`、`pk_g*.out`：server 設定、logprob 檢查、執行 log。
- `*.bwa.jsonl`、`*.slo.json`、`*.adapt.csv`：控制器紀錄，只有部分系統有。

大型原始檔沒有進 git（見 `.gitignore`），只在本機。重新計分：`python3 results/final/make_tables.py`。
