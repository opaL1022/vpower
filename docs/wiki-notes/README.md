---
problem: 虛擬化課程 final project「vPower」：目前主線＝同一張 GPU 上效果最好的 prefill／decode 分離＋額外優化（早期主線：切開 SM 不等於功耗隔離；分 SM 調頻模擬）
contest: 虛擬化課程 final project（課程網站 nthu-scopelab.github.io/cr-virtualization；final project 題目說明尚未取得）
metric: 同卡 PD 的 DistServe 派 goodput（req/s，≥90% request 達標）＋ Sarathi 派 P99 TBT 容量；凍結在 vPower repo 的 pd/SCOREBOARD.md v1
baseline: TBD（mini 的 llama.cpp 最強 baseline 進行中；H200 的 chunked prefill／pd_prio baseline 未正式計分）
best: TBD
aliases: [vm-final-per-sm-dvfs, per-sm-dvfs, virtual-per-sm-dvfs, same-gpu-pd, vpower]
status: experimenting
updated: 2026-11-23
score_metric: TBD（計分規則已凍結在 vPower repo `pd/SCOREBOARD.md` v1：主指標 goodput k=7.5／10、90%；副指標 P99 TBT ≤5／25·T_iter；本 wiki 未建 master.csv，所以這欄維持 TBD）
score_unit: TBD（SCOREBOARD v1 主指標單位是 req/s，另報 good output tok/s）
score_direction: TBD（SCOREBOARD v1 的兩個指標都是 higher_is_better）
score_spec: TBD（對應 vPower repo `pd/SCOREBOARD.md` v1，sha256 在 `pd/SCOREBOARD.sha256`）
---

# vm-final-per-sm-dvfs（vPower）

> [!important] **2026-11-23 現況：題目已演變三次，目前在做「同卡 PD 分離」。** slug 沿用舊名不改。
> 程式、帳本、原始資料都在私有 GitHub repo **`opaL1022/vpower`**（下稱「vPower repo」）。這個資料夾只放結論與導航，**沒有 `master.csv`／`runs/`**（使用者 2026-11-13 選擇不建，11-23 維持）。

## 題目的演變

> [!superseded] **2026-11-23 起被「做效果最好的同卡 PD 分離＋額外優化」取代。**
> 起因：11-23 老師三點建議（使用者轉述，記在 vPower repo 的 `docs/2026-11-23-professor-feedback.md`）：
> 1. 用 SM 分配就能解決時，獨立調頻的優勢在哪？
> 2. 模擬要證明有意義，而且很難讓人信服。
> 3. 建議改做同卡 PD 分離。
>
> 第 1、2 點的回答見 [[2026-11-23-the-per-sm-dvfs-simulator-failed-all-three-preregistered-gates-and-its-exploratory-step-4-shows-independent-clocks-gain-a-median-of-zero-over-shared-clock-dvfs]]（中位數增益 0，模型未過閘門）。
>
> 轉向後已完成：
> - 文獻與各篇計分方式：[[2026-11-23-same-gpu-pd-papers-split-into-three-slo-camps-and-none-models-l2-power-or-tunes-chunked-prefill-per-slo]]
> - 凍結計分 v1 與架構計畫 A0～A5：[[2026-11-23-same-gpu-pd-scoreboard-v1-is-frozen-and-the-architecture-plan-runs-a0-to-a5-with-dsm-and-tma-last]]
> - H200 量測閘門 PD-M1～M4：[[2026-11-23-on-h200-mixed-batches-get-almost-no-free-prefill-tokens-so-decode-led-layer-skewed-mixing-a2-has-no-room-on-qwen3-30b-or-8b]]（A2 前提不成立）
> - mini 上的 llama.cpp baseline（**進行中**）

> [!superseded] **分 SM 調頻模擬器（mini）。2026-11-23 轉向同卡 PD 時擱下。**
> 日期：三輪閘門的紀錄標 2026-11-01，步驟 4 的更正標 2026-11-23；起始日來源未列。與下一段的功耗隔離線時間上重疊，兩者沒有先後取代關係。
> 用 Python 模擬每個分區可獨立調頻調壓的 GPU，在 mini（AMD Radeon 8060S）上校正與驗證。
> - 三輪預註冊閘門都沒有全過。
> - 探索性的步驟 4：獨立時脈相對共用時脈整顆 DVFS，36 格中只有 4 格好 4～6%，中位數 0；計入硬體代價（穩壓器、跨時脈域、調頻損失）轉負，平均 −6%～−12%。
> - 這些數字不可當定量結論。

> [!superseded] **2026-10-29～11-01：「切開 SM 不等於隔離」（功耗隔離語義與歸屬）。2026-11-23 轉向同卡 PD 時擱下。**
> - SM 切開後，功耗／溫度、同 GPC 時脈、每 GPC 頻寬、HBM、主機端排程仍共用。MPS 50／50 切開，A 的 prefill 仍慢 90%（S16c）。
> - 三種功耗隔離語義中，「份額＋可借用」最平衡（S18d）。
> - 歸屬：撞上限時暫停探測有偏，改用活動量 RLS，再改用 launch 帳本。
> - ⚠ 「歸屬讓 A 快 70 倍」已更正為「優先權 vs 全壓」。
> - 結論頁：[[2026-11-23-sm-partitioning-does-not-isolate-power-and-a-shared-plus-borrowable-power-share-is-the-most-balanced-semantics-on-one-h200]]

> [!superseded] **2026-11-13 的原始敘述（研究階段），保留作稽核。** 這段敘述沒有反映 vPower repo 內 10-29 起已做的實驗（上面兩段）。為何 11-13 的研究頁仍把「分 SM 調頻」當候選題，來源沒有說明（待確認）。

課程 final project 的候選題 A：真硬體沒有 per-SM 調頻，用軟體在真 GPU 上模擬（空間分割＋依時脈敏感度拉長 kernel＋V²·f 功耗模型），再在上面做多租戶功耗感知排程。
題目 B（GPU live migration）的調查留作附錄。

> 這題目前只有研究文件；沒有 `master.schema.yaml`、`runs/`（使用者 2026-11-13 選擇先不建完整骨架）。

## 文件

導航頁：[[vm-final-per-sm-dvfs-documents]]。

### 2026-11-23（實驗中）

| 文件 | 內容 |
|---|---|
| [[2026-11-23-vpower-ledger-every-job-from-m0-to-pd-m4-with-the-conclusions-that-were-later-corrected]] | 逐 job 總表（M0～M17、S1～S37、MP、Q1、mini、sim、PD-M1～M4 與續作）；代號撞名對照；後來被更正的結論 |
| [[2026-11-23-sm-partitioning-does-not-isolate-power-and-a-shared-plus-borrowable-power-share-is-the-most-balanced-semantics-on-one-h200]] | 功耗隔離主線：共用通道、三種語義、功耗 vs 效能訊號、launch 帳本、預算控制（含 70 倍更正）、S36 外部成本、S37 VRAM |
| [[2026-11-23-the-per-sm-dvfs-simulator-failed-all-three-preregistered-gates-and-its-exploratory-step-4-shows-independent-clocks-gain-a-median-of-zero-over-shared-clock-dvfs]] | 模擬器：方法、三輪閘門、錨點核對（最大高估 62 pp）、步驟 4 數字、為何不能當證據、對老師第 1、2 點的回答 |
| [[2026-11-23-same-gpu-pd-papers-split-into-three-slo-camps-and-none-models-l2-power-or-tunes-chunked-prefill-per-slo]] | 同卡 PD 文獻：每篇一行、架構比較表、三派 SLO、漏洞清單、Die-scaling 與我們的矛盾（待查） |
| [[2026-11-23-same-gpu-pd-scoreboard-v1-is-frozen-and-the-architecture-plan-runs-a0-to-a5-with-dsm-and-tma-last]] | SCOREBOARD v1 摘要、ARCH_PLAN A0～A5、S12 照論文 SLO 重算（未查證） |
| [[2026-11-23-on-h200-mixed-batches-get-almost-no-free-prefill-tokens-so-decode-led-layer-skewed-mixing-a2-has-no-room-on-qwen3-30b-or-8b]] | H200 量測 PD-M1～M4 與續作；A2 前提不成立；約 19.7 SU |

### 2026-11-13（研究階段）

| 文件 | 內容 |
|---|---|
| [[2026-11-13-per-sm-dvfs-beats-gpu-live-migration-as-a-final-project-because-real-hardware-cannot-do-it-and-a-virtual-dvfs-shim-already-exists]] | A／B 比較、為何沒有這種硬體、為何不直接切 MIG、per-GPU 調頻的用處、B 的備案方向、待確認事項 |
| [[2026-11-13-emulate-per-sm-dvfs-with-spatial-partitioning-plus-sensitivity-stretch-and-model-power-with-v-squared-f]] | 軟體層四層設計、實驗三組、驗證、候選方向、分階段、實作路線 |
| [[2026-11-13-gpu-capp-and-ssaga-supply-the-dvfs-control-and-sensitivity-recipe-while-muxwise-supplies-the-real-gpu-sm-partition-mechanism]] | 使用者指定的三篇精讀：GPU-CAPP（全文）、MuxWise（全文）、SSAGA（期刊版只有摘要，細節取自碩士論文版）；功耗模型、控制器、baseline 的修改建議 |
| [[2026-11-13-gpu-state-migration-pre-copy-needs-device-dirty-tracking-and-cuda-checkpoint-runs-far-below-pcie-bandwidth]] | 題目 B 前期調查（多數只到搜尋摘要等級） |
| [[2026-11-13-per-sm-dvfs-literature-only-simulators-do-per-partition-voltage-and-real-hardware-work-scales-the-whole-gpu]] | A 的文獻整理：約 28 篇、六類，每條標查證等級；必讀前 5、工具／API 現況、空白（「我們未找到」：分割＋各分區獨立 V/F＋多租戶排程） |

## 隊友怎麼接手

### repo
- 私有 GitHub repo `opaL1022/vpower`（branch `main`）。要權限請找 repo 擁有者。
- 入口：`README.md`（總帳本，逐 job 段落）→ `docs/summary.md`（功耗隔離總結）→ `pd/`（同卡 PD：`ARCH_PLAN.md`、`SCOREBOARD.md`、`MEASURE.md`、`README.md`）→ `sim/README.md`（模擬器）。
- 目錄：`src/`（shim、控制器、分析腳本）、`jobs/`（Slurm 腳本）、`results/<job id>/`（每個 job 的原始輸出）、`data/`、`mini/`（AMD 端程式與輸出）。
- 2026-11-23 檢查時，本機工作樹乾淨且已推到 `origin/main`（commit `ef91b90`）。`pd/README.md` 另一個 agent 還在寫，之後的更新要再 pull。

### 在 nano4 投 job 的慣例
- **單卡**。一律從 `jobs/` 的現成腳本改；同卡 PD 量測共用 `jobs/pq0.job.sh`，以環境變數切模式（用法見 `pd/MEASURE.md`「指令」）。
- **分割區用 `8gpus`**：dev 分割區的 QOS 從 11-17 起要求 ≥16 GPU，單卡 job 會卡在 `QOSMinGRES`。`8gpus` 收 1～8 GPU，節點相同，billing＝CPU 數。見 [[nano4-partitions-and-usage]]。
- **`#SBATCH --no-requeue`**。
- **去識別化 job 名**：用 `-J` 給中性名稱（沒給時 JobName＝腳本檔名，全叢集都看得到），或用 wiki 的 `.claude/scripts/opsec-submit.sh` 包住 `sbatch`。
- **job 開頭檢查 `clocks_event_reasons`**：閒置時 `reasons & 0x88 ≠ 0`（HW slowdown＋HW power brake）就 `exit 3`。`pq0.job.sh` 已內建。見 [[on-nano4-some-h200-nodes-sit-in-hw-slowdown-and-power-brake-at-idle-check-clock-event-reasons-before-trusting-a-slow-run]]。
- 同節點多個 job 時，`/dev/shm` 的檔名要加 job id：[[on-nano4-dev-shm-is-shared-by-all-your-jobs-on-a-node-so-fixed-shm-names-collide-across-jobs]]。
- 投之前先 `bash -n`（M14 第一版曾因截斷的腳本白投）；`--export` 遇到含逗號的參數會被切壞（846450）。
- 私有工作目錄放在 `/work` 底下自己的目錄（700）；送前看 `df -h`，`/work` 配額吃緊（續作時剩約 9.4G）。
- 記 SU：`sacct -X -j <jobid> -o JobID,Elapsed,AllocTRES%60` 的 billing × 小時 × 5。

### mini（AMD Ryzen AI MAX+ 395／Radeon 8060S，gfx1151，40 CU）
- **鎖頻**：`vp-gpuclk set <MHz>`／`vp-gpuclk reset`（使用者裝的 root 腳本，sudoers 只開這一支）。每支腳本開始與結束（含失敗、TERM）都要 reset。原始碼在 vPower repo 的 `mini/vp-gpuclk`。
- **llama.cpp ROCm**：`build-rocm/`（HIP，`GGML_HIP_GRAPHS=ON`、FA on），ROCm 函式庫用 core-7.11。同卡 PD harness 在 repo 的 `pd/`（`pdbench.py` 負載產生器、`pdscore.py` 照 SCOREBOARD v1 計分、`pdlib.sh` 起停 server），用法見 `pd/README.md`「Harness」。
- 已知坑（`pd/README.md`）：
  - 隨機 token prompt 會讓 llama-server 串流被截斷，要用 `badtok.py` 算出的 logit_bias 禁用清單。
  - 多 slot 時不要開 `-kvu`。
  - 預設 HIP 設定下雙 context 的 decode 會間歇被餓死，設 `GPU_MAX_HW_QUEUES≥8`。
- 感測器：`power1_average`（PPT）是整顆封裝，不是 GPU；電壓讀不到（見模擬器頁）。

## 依賴的既有 wiki 頁

- [[to-emulate-a-lower-gpu-clock-in-software-stretch-each-kernel-by-its-own-clock-sensitivity-a-duty-cycle-does-not-look-like-dvfs]] —— 整卡虛擬降頻（依敏感度拉長，誤差 2–10%）
- [[to-intercept-every-cuda-13-kernel-launch-with-ld-preload-hook-versioned-dlsym-and-the-cugetprocaddress-self-lookup]] —— CUDA 13 launch 攔截
- [[on-a-gpu-energy-attribution-must-subtract-a-shared-active-baseline-of-about-50-w-or-every-tenant-is-overcharged]]
- [[on-a-power-capped-gpu-pausing-a-tenant-to-measure-its-power-under-estimates-it-because-the-other-tenant-absorbs-the-freed-watts]]
- [[on-h200-tensor-core-work-slows-every-sm-in-the-same-gpc-about-9-percent-and-nvml-does-not-report-it]]
- [[on-h200-a-gemv-gets-bandwidth-per-gpc-not-per-sm-so-half-of-every-gpc-matches-the-whole-gpu]]
- [[sglang-mixed-prefill-decode-batches-call-fa3-without-scheduler-metadata-so-a-big-split-kv-combine-kernel-appears-for-mid-size-chunks]]
- [[gpu-sharing-mechanisms-cannot-reallocate-inside-a-running-kernel]]

## 待辦與待確認

- mini 的 llama.cpp 最強 baseline（`pd/README.md`，進行中）→ 之後才有 SCOREBOARD v1 的第一個計分數字。
- A1 的 green context 變體沒量；A4（DSM）、A5（TMA）是使用者要求一定要做的，排在後面。
- S12 照論文 SLO 重算的原始紀錄要補進 repo。
- Die-scaling（2609.24270）的「SM 位置影響同卡 PD」與我們 S3／S7／S10「GPC 擺放無差」的矛盾，待查。
- `vp-gpuclk` 原始碼位置。
- 11-13 研究頁與 10-29 起的實驗之間的關係（為何 11-13 仍把分 SM 調頻當候選題）。

### 2026-11-13 的待使用者確認（保留作稽核）

> [!superseded] 2026-11-23 現況：「定案 A」已被同卡 PD 取代；GPU 是 nano4 H200（無 MIG、無 root）＋ mini（AMD，有 root 鎖頻腳本）；虛擬降頻 shim 在 vPower repo 的 `src/`、`mini/`；ROCm 已在 mini 上使用。仍未取得的是 final project 題目說明、截止日、組隊人數。

- 是否最終定案 A。
- final project 題目說明、截止日、組隊人數。
- 能用的 GPU（NVIDIA？MIG？root？）。
- 舊虛擬降頻 shim 原始碼位置。
- 是否在本機試裝 ROCm（Radeon 760M，gfx1103）。
