# vPower：同一張 GPU 上的 prefill／decode 分離

在一張 H200 上，讓 LLM 的 prefill 和 decode 各自有自己的排程迴圈和 GPU stream，decode 優先，不切 SM；再用 BWA 依 SLO 控制兩邊的重疊。
實作是掛在原廠 SGLang 0.5.19 上的 Python hook，不用改 SGLang 原始碼。

這是課程專題。早期主題是 GPU 共享的功耗隔離，結論在 [`docs/power-cap-findings.md`](docs/power-cap-findings.md)。

## 快速開始

需要：

| 項目 | 我們用的版本 |
|--|--|
| GPU | 一張 H200（SM 數、MoE kernel 設定都是針對 H200 調的；其他 GPU 沒試過） |
| CUDA toolkit | 13.0（需要 `nvcc`） |
| Python | 3.11 |
| 套件 | `sglang==0.5.19`、`torch==2.13.0`、`triton==3.7.1`、`sgl-deep-gemm==0.1.7`、`sglang-kernel==0.4.6.post1`、`flashinfer-python==0.6.18`、`transformers==5.12.1` |
| 模型 | `Qwen/Qwen3-30B-A3B-Instruct-2507-FP8` |
| Draft 模型（只有名稱有 S 的組態要） | `lmsys/SGLang-EAGLE3-Qwen3-30B-A3B-Instruct-2507-SpecForge-Nex`，revision `d1ac703a` |

步驟：

```bash
cp run/config.example.sh run/config.sh    # 填 Python、模型、工作目錄
bash run/build.sh                         # 編譯三個小型 CUDA library
bash run/make_prompts.sh                  # 產生測試用 prompt

bash run/bench.sh B0  a "8 14 16"         # 基準
bash run/bench.sh L4S a "8 14 16"         # 最終系統
bash run/score.sh a 14 B0 L4S             # 比較 goodput
```

只要開 server：`bash run/serve.sh L4S a`。加 `--print` 只印指令，不啟動。
單獨開 server 時，BWA 用內建的 SLO 預設值；`bench.sh` 才會依參考延遲寫入 SLO。

## 組態與負載

| 組態 | 內容 |
|--|--|
| B0 | SGLang 原本的 mixed chunked prefill（chunk 4096） |
| L1 | 同卡 PD：兩個迴圈、兩條 stream、decode 優先；prefill 沒有 CUDA graph |
| L2 | L1＋prefill CUDA graph |
| L3 | L2＋短 prompt 優先＋自適應切段 |
| L4 | L3＋BWA 重疊控制 |
| B0S、L3S、**L4S** | 上面的組態＋EAGLE3 speculative decoding；**L4S 是最終系統** |

| 負載 | 輸入／輸出 token | 正式測試的 rate（req/s） |
|--|--|--|
| a | 2048／256 | 11～20 |
| b | 512／512 | 16～31 |
| c | 8192／256 | 3～5 |
| d | 80% 512＋20% 8192／256 | 5～12.5 |

結果與限制見 [`docs/2026-12-09-ladder-and-architecture-findings.md`](docs/2026-12-09-ladder-and-architecture-findings.md)。大部分數字是 n=1。

注意：

- `make_prompts.sh` 從 Python 環境裡的說明文件取文字。套件不同，文字就不同，所以請在自己的機器上比較各組態，不要直接對我們的絕對數字。
- 計分的 SLO 預設用我們 H200 的單請求延遲。換 GPU 時，把 `VP_REF_SOLO` 設成自己的 `B0.solo.json`，`bench.sh` 和 `score.sh` 都要設。
- `python3 run/check_commands.py` 不需要 GPU，會檢查 `run/serve.sh` 的參數是否和正式實驗的紀錄相同。

## 驗證狀況（2026-12-19）

- **真機**：用只含 `run/`、`src/` 和必要設定檔的乾淨副本，在一張 H200 上照上面的步驟跑完（job 1067667，約 23 分鐘；log 在 `results/run_smoke_1067667/job.out`）。
  - L4S、負載 a、14 req/s，與正式實驗同一組請求序列：輸出 3,668 tok/s（紀錄 3,672），TTFT 中位數 162 ms（161），ITL P99 25.5 ms（25.4）。
  - 16 req/s 已接近飽和，尾端延遲每次差很多：ITL P99 這次 44.5 ms，過去三趟 31～40 ms。
  - B0 可以正常跑完，但沒有相同請求序列的舊紀錄可以比。
- **離線**：`run/serve.sh` 的參數與 37 筆正式紀錄全部一致；L2 只有負載 d 有紀錄。`run/score.sh` 用舊資料算出的 goodput 與報告相同（四種負載）。
- **還沒驗證**：從零安裝 Python 環境；負載 b、c、d 用 `run/` 在真機上跑；H200 以外的 GPU。

`bench.sh` 依 rate 在清單裡的順序決定 seed 和 prompt。**要比較的組態必須用同一份 rate 清單**，否則請求序列不同，數字不能比。

## 目錄

| 路徑 | 內容 |
|--|--|
| `run/` | 給外部使用的入口，路徑都可設定 |
| `src/pyhook41`、`45`、`55` | 現行 hook：L1～L3 和 B0／L4／L4S。`pyhook43` 提供 BWA 的模組；其他編號是歷史版本 |
| `src/pd/` | BWA 控制器（最終版 `bwa_ctrl16.py`）、計分、microbench |
| `pd/` | 設計與量測紀錄：`BWA_PLAN.md`（BWA）、`LADDER_PREREG.md`／`LADDER_RESULTS.md`（正式實驗）、`MEASURE.md`（所有 microbench） |
| `docs/` | 結論、文獻比較、簡報數字索引 |
| `docs/experiment-ledger.md` | 2026-10-29 起的逐 job 紀錄，原本是根目錄的 README。舊文件寫的 `README.md:<行號>` 指的是這個檔，行號沒變 |
| `docs/wiki-notes/` | 從團隊 wiki 搬來的筆記；裡面的 `[[...]]` 連結有些指向 wiki，這裡打不開。跑實驗不需要它 |
| `jobs/` | 當時在 nano4 叢集用的 Slurm 腳本，綁定該叢集的路徑，保留作紀錄 |
| `results/`、`data/` | 原始輸出；部分大型逐請求 JSON 沒有進 git |
| `mini/`、`sim/` | AMD APU 移植、分區調頻模擬器 |
