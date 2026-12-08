---
problem: 虛擬化課程 final project「vPower」：目前主線＝同一張 GPU 上效果最好的 prefill／decode 分離＋額外優化（早期主線：切開 SM 不等於功耗隔離；分 SM 調頻模擬）
contest: 虛擬化課程 final project（課程網站 nthu-scopelab.github.io/cr-virtualization；eeclass 作業「期末專題」，規定見下方「期末專題規定」）
metric: 同卡 PD 的 DistServe 派 goodput（req/s，≥90% request 達標）＋ Sarathi 派 P99 TBT 容量；凍結在 vPower repo 的 pd/SCOREBOARD.md v1
baseline: TBD（mini 的 llama.cpp 最強 baseline 進行中；H200 的 chunked prefill／pd_prio baseline 未正式計分）
best: TBD
aliases: [vm-final-per-sm-dvfs, per-sm-dvfs, virtual-per-sm-dvfs, same-gpu-pd, vpower]
status: experimenting
updated: 2026-12-08
score_metric: TBD（計分規則已凍結在 vPower repo `pd/SCOREBOARD.md` v1：主指標 goodput k=7.5／10、90%；副指標 P99 TBT ≤5／25·T_iter；本 wiki 未建 master.csv，所以這欄維持 TBD）
score_unit: TBD（SCOREBOARD v1 主指標單位是 req/s，另報 good output tok/s）
score_direction: TBD（SCOREBOARD v1 的兩個指標都是 higher_is_better）
score_spec: TBD（對應 vPower repo `pd/SCOREBOARD.md` v1，sha256 在 `pd/SCOREBOARD.sha256`）
---

# vm-final-per-sm-dvfs（vPower）

> [!important] **2026-12-01 現況**
> - **H200 主結果 11-29 定稿（FINAL v3）**：吞吐類 SLO 由 colocate＋EAGLE3 贏，尾延遲類 SLO 同卡 PD 全勝，差別在延遲分配、不在容量。見 [[2026-12-01-on-one-h200-colocate-mixed-chunk-with-eagle3-wins-throughput-slos-while-same-gpu-pd-wins-every-tail-latency-slo-and-the-gap-is-latency-allocation-not-capacity]]；與公開版 MuxWise 的對比見 [[2026-12-01-the-public-muxwise-code-is-sglang-pdmux-and-on-one-h200-it-loses-to-colocate-and-to-our-pd-while-the-papers-gain-depends-on-a-chunked-prefill-baseline]]。
> - 11-24 收斂結論（FINAL v3 之前）：[[2026-11-24-same-gpu-pd-on-h200-beats-colocate-only-for-long-prompts-or-tbt-tail-slos-and-the-two-spend-about-the-same-energy-per-request]]。
> - 12-08 新增：Nexus 比較 [[2026-12-08-nexus-partitions-sms-and-tunes-the-ratio-while-we-share-the-whole-gpu-with-priority-and-add-eagle3-so-the-two-are-not-comparable-on-throughput]]；負載缺口與 E9 [[2026-12-08-the-h200-workloads-use-fixed-lengths-so-sjf-and-adaptive-chunk-were-validated-on-only-one-mixed-load-and-e9-adds-a-nexus-like-distribution]]。
> - **A4／A5 收掉**（11-30）：[[2026-12-01-a4-tma-multicast-weight-tile-sharing-saves-dram-bytes-only-when-decode-is-held-to-prefill-pace-so-it-equals-mixed-batching-and-a4-and-a5b-are-closed]]。
> - **階段 1（llama.cpp 移植到 mini）完成**：[[2026-12-01-ported-to-llama-cpp-on-an-amd-apu-same-gpu-pd-wins-decode-heavy-and-p99-tbt-but-loses-prefill-heavy-goodput-by-half-because-decode-steals-shared-dram-bandwidth]]。
> - **階段 2（art，V100）第二輪進行中**，目前只有凍結參數與原始資料，沒有結論。mini 的「不壓實 id」消融 rep2 已在 12-01 完成（約 +17.5%～+21%，見 TODO 頁 E1）。
> - **nano4 補實驗 E3／E7／E8 完成**（12-01 晚，713.9 SU）：MuxWise 與最終版同 job 重跑後四種負載仍最差；FINAL v3 主表 @99% 的 (c) +44%、(d) +317% 沒有重現，不要再引用；eager prefill 在 30B MoE 上 GPU 有 66.9% 時間在等 CPU，dense 8B 長 prompt 時 graph 只省 2.7 ms。見 [[2026-12-01-same-job-rerun-confirms-muxwise-loses-all-four-workloads-the-at-99-percent-pd-wins-in-c-and-d-were-grid-and-threshold-artifacts-and-eager-prefill-leaves-the-moe-gpu-idle-two-thirds-of-the-time]]。
> - 團隊待辦與截止日：[[2026-12-01-team-todo-freeze-experiments-by-12-15-slides-before-12-22-video-and-git-by-12-24]]。
> - 程式、帳本、原始資料仍在私有 GitHub repo `opaL1022/vpower`；這個資料夾沒有 `master.csv`／`runs/`。

> [!superseded] 被 2026-12-01 現況取代
> **2026-11-23 現況：題目已演變三次，目前在做「同卡 PD 分離」。** slug 沿用舊名不改。
> 程式、帳本、原始資料都在私有 GitHub repo **`opaL1022/vpower`**（下稱「vPower repo」）。這個資料夾只放結論與導航，**沒有 `master.csv`／`runs/`**（使用者 2026-11-13 選擇不建，11-23 維持）。

## 題目的演變

> [!superseded] **2026-11-23 起被「做效果最好的同卡 PD 分離＋額外優化」取代。**
> 起因：11-23 老師三點建議（使用者轉述；書面紀錄在 vPower repo `docs/2026-11-23-professor-feedback.md`，commit `9d7d55c`）：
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

> [!superseded] **2026-11-01～11-23：分 SM 調頻模擬器（mini）。被上一段取代。**
> 日期：三輪閘門的紀錄標 2026-11-01，步驟 4 的更正標 2026-11-23；起始日來源未列。與下一段的功耗隔離線時間上重疊，兩者沒有先後取代關係。
> 用 Python 模擬每個分區可獨立調頻調壓的 GPU，在 mini（AMD Radeon 8060S）上校正與驗證。
> - 三輪預註冊閘門都沒有全過。
> - 探索性的步驟 4：獨立時脈相對共用時脈整顆 DVFS，36 格中只有 4 格好 4～6%，中位數 0；計入硬體代價（穩壓器、跨時脈域、調頻損失）轉負，平均 −6%～−12%。
> - 這些數字不可當定量結論。

> [!superseded] **2026-10-29～11-01：「切開 SM 不等於隔離」（功耗隔離語義與歸屬）。被模擬器線、再被同卡 PD 取代。**
> - SM 切開後，功耗／溫度、同 GPC 時脈、每 GPC 頻寬、HBM、主機端排程仍共用。MPS 50／50 切開，A 的 prefill 仍慢 90%（S16c）。
> - 三種功耗隔離語義中，「份額＋可借用」最平衡（S18d）。
> - 歸屬：撞上限時暫停探測有偏，改用活動量 RLS，再改用 launch 帳本。
> - ⚠ 「歸屬讓 A 快 70 倍」已更正為「優先權 vs 全壓」。
> - 結論頁：[[2026-11-23-sm-partitioning-does-not-isolate-power-and-a-shared-plus-borrowable-power-share-is-the-most-balanced-semantics-on-one-h200]]

> [!superseded] **2026-11-13 的原始敘述（研究階段）。被上面三段取代，保留作稽核。** 這段敘述沒有反映 vPower repo 內 10-29 起已做的實驗；為何 11-13 的研究頁仍把「分 SM 調頻」當候選題，來源沒有說明（待確認）。

課程 final project 的候選題 A：真硬體沒有 per-SM 調頻，用軟體在真 GPU 上模擬（空間分割＋依時脈敏感度拉長 kernel＋V²·f 功耗模型），再在上面做多租戶功耗感知排程。
題目 B（GPU live migration）的調查留作附錄。

> 這題目前只有研究文件；沒有 `master.schema.yaml`、`runs/`（使用者 2026-11-13 選擇先不建完整骨架）。

## 期末專題規定（eeclass，2026-12-01 讀取）

- 佔總成績 30%。
- 每組報告 10 分鐘；本組排在 12/22（二）Accelerators 場、第 28 組。
- 投影片在報告前上傳到作業區。
- demo 影片（≤5 分鐘）與 Git 連結在 12/24 前上傳。
- 不收遲交。
- 評分：報告 50%（清晰度、時間、動機、創意）、實作 50%（完整性、難度、說明、AI 使用；鼓勵用 AI，但要說明怎麼用）。
- 時程與待辦見 [[2026-12-01-team-todo-freeze-experiments-by-12-15-slides-before-12-22-video-and-git-by-12-24]]。

## 文件

導航頁：[[vm-final-per-sm-dvfs-documents]]。

### 2026-12-01（H200 定稿、MuxWise 對比、mini 移植、A4 收掉）

| 文件 | 內容 |
|---|---|
| [[2026-12-01-on-one-h200-colocate-mixed-chunk-with-eagle3-wins-throughput-slos-while-same-gpu-pd-wins-every-tail-latency-slo-and-the-gap-is-latency-allocation-not-capacity]] | 同卡 PD 最終結果（FINAL v3）：名詞、四負載×四臂表、各 SLO 家族勝者與門檻效應警語、機制、對老師問題的回答、系統組成、並行陷阱、失敗項、限制、11-30 附屬各節（gamma、原生 PD、ngram、overlap） |
| [[2026-12-01-the-public-muxwise-code-is-sglang-pdmux-and-on-one-h200-it-loses-to-colocate-and-to-our-pd-while-the-papers-gain-depends-on-a-chunked-prefill-baseline]] | 公開版 MuxWise＝SGLang pdmux；做法差異表；round C／I／§10 同節點數字；論文設定；S12 論文 SLO 重算；為何三個公開實作沒錄 prefill graph（讀碼與推論分開；新穎性待查） |
| [[2026-12-01-ported-to-llama-cpp-on-an-amd-apu-same-gpu-pd-wins-decode-heavy-and-p99-tbt-but-loses-prefill-heavy-goodput-by-half-because-decode-steals-shared-dram-bandwidth]] | 階段 1：pdserver 設計、(a)(b)(d) 結果、不壓實消融、與 H200 結論對照、未解問題；階段 2（V100）凍結參數（無結論） |
| [[2026-12-01-a4-tma-multicast-weight-tile-sharing-saves-dram-bytes-only-when-decode-is-held-to-prefill-pace-so-it-equals-mixed-batching-and-a4-and-a5b-are-closed]] | A4（TMA multicast 共用權重 tile）可行性 microbench：省位元組只在 decode 被拖到 prefill 步調時；A4、A5 收掉的理由 |
| [[2026-12-01-prefill-cuda-graph-is-common-and-muxwise-explicitly-dismissed-it-so-only-the-concurrent-two-graph-path-and-eagle3-on-same-gpu-pd-are-unseen-while-the-three-traps-and-the-baseline-critique-are-already-documented]] | D3 四個創新點的前例查證：prefill graph 本身已普遍、MuxWise §3.2.2 明講不錄的理由；只剩並行路徑版本與卡內分離＋EAGLE3 在查到範圍內未見；三個陷阱與 baseline 批評已有文件記載 |
| [[2026-12-01-same-job-rerun-confirms-muxwise-loses-all-four-workloads-the-at-99-percent-pd-wins-in-c-and-d-were-grid-and-threshold-artifacts-and-eager-prefill-leaves-the-moe-gpu-idle-two-thirds-of-the-time]] | E3／E7／E8（nano4 補實驗）：MuxWise 同 job 重跑沒翻案；@99% 的 (c)(d) PD 大勝是網格與門檻造成的；nsys 直接量到 eager prefill 的 GPU 空檔 66.9%；dense 8B 上 prefill graph 效益小 |

### 2026-11-23（實驗中）

| 文件 | 內容 |
|---|---|
| [[2026-11-23-vpower-ledger-every-job-from-m0-to-pd-m4-with-the-conclusions-that-were-later-corrected]] | 逐 job 總表（M0～M17、S1～S37、MP、Q1、mini、sim、PD-M1～M4 與續作）；代號撞名對照；後來被更正的結論 |
| [[2026-11-23-sm-partitioning-does-not-isolate-power-and-a-shared-plus-borrowable-power-share-is-the-most-balanced-semantics-on-one-h200]] | 功耗隔離主線：共用通道、三種語義、功耗 vs 效能訊號、launch 帳本、預算控制（含 70 倍更正）、S36 外部成本、S37 VRAM |
| [[2026-11-23-the-per-sm-dvfs-simulator-failed-all-three-preregistered-gates-and-its-exploratory-step-4-shows-independent-clocks-gain-a-median-of-zero-over-shared-clock-dvfs]] | 模擬器：方法、三輪閘門、錨點核對（最大高估 62 pp）、步驟 4 數字、為何不能當證據、對老師第 1、2 點的回答 |
| [[2026-11-23-same-gpu-pd-papers-split-into-three-slo-camps-and-none-models-l2-power-or-tunes-chunked-prefill-per-slo]] | 同卡 PD 文獻：每篇一行、架構比較表、三派 SLO、漏洞清單、Die-scaling 與我們的矛盾（待查） |
| [[2026-11-23-same-gpu-pd-scoreboard-v1-is-frozen-and-the-architecture-plan-runs-a0-to-a5-with-dsm-and-tma-last]] | SCOREBOARD v1 摘要、ARCH_PLAN A0～A5、S12 照論文 SLO 重算（晚間已補原始紀錄並核對） |
| [[2026-11-23-on-h200-mixed-batches-get-almost-no-free-prefill-tokens-so-decode-led-layer-skewed-mixing-a2-has-no-room-on-qwen3-30b-or-8b]] | H200 量測 PD-M1～M4 與續作；A2 前提不成立；約 19.7 SU |
| [[2026-11-23-next-step-is-a-fair-scored-h200-baseline-then-one-per-phase-knob-tested-against-a-shared-config-control-before-any-dsm-work]] | 下一步建議（主 session 判斷）：截止日→計分版本→公平 baseline→goodput 網格→一個分開調旋鈕（三臂、含共用設定對照）→DSM 先量再做 |
| [[2026-11-23-confluxserve-co-batches-only-the-linear-layers-across-different-sp-degrees-on-4-to-8-gpus-so-on-one-h200-only-the-waterfill-budget-and-attention-overlap-ideas-remain]] | ConfluxServe（2610.37810）全文精讀：XP 機制、排程、實驗、消融；本質需多卡，單卡只剩 waterfill 式 chunk 預算、green context 注意力重疊等；計分不可與 SCOREBOARD v1 直接比 |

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
- 2026-11-23 晚再查 GitHub：`origin/main` 到 `9d7d55c`（新增老師建議紀錄、S12 重算腳本與輸出、`mini/vp-gpuclk`）。`pd/README.md` 的 baseline 欄位（`<!-- BASELINE_SUMMARY -->`／`<!-- BASELINE_SECTIONS -->`）**還是空的**。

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
- **鎖頻**：`vp-gpuclk set <MHz>`／`vp-gpuclk reset`（使用者裝的 root 腳本，sudoers 只開這一支）。每支腳本開始與結束（含失敗、TERM）都要 reset。原始碼在 repo 的 `mini/vp-gpuclk`（`9d7d55c` 補進；只改 card1 的 `power_dpm_force_performance_level` 與 `pp_od_clk_voltage`，範圍 600–2900 MHz，reset＝回到 600–2900＋auto）。
- **llama.cpp ROCm**：`build-rocm/`（HIP，`GGML_HIP_GRAPHS=ON`、FA on），ROCm 函式庫用 core-7.11。同卡 PD harness 在 repo 的 `pd/`（`pdbench.py` 負載產生器、`pdscore.py` 照 SCOREBOARD v1 計分、`pdlib.sh` 起停 server），用法見 `pd/README.md`「Harness」。
- 已知坑（`pd/README.md`）：
  - 隨機 token prompt 會讓 llama-server 串流被截斷，要用 `badtok.py` 算出的 logit_bias 禁用清單。
  - 多 slot 時不要開 `-kvu`。
  - 預設 HIP 設定下雙 context 的 decode 會間歇被餓死，設 `GPU_MAX_HW_QUEUES≥8`。
- 感測器：`power1_average`（PPT）是整顆封裝，不是 GPU；電壓讀不到（見模擬器頁）。

### art（V100）與 mini 的連線（2026-12-01）
- **art**：V100-PCIE-32GB ×4，Slurm 分割區 `gpu`，節點 art1、art2。連線用 ssh 別名 `HPC_ART`。階段 2 的參數見 repo `pd/PD_PARAMS_s2.md`。
- **mini**：經 art 跳板，ssh 別名 `MiniPC`。
- 別名的設定與金鑰向 repo 擁有者或團隊要，不要寫進 wiki。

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

- ~~mini 的 llama.cpp 最強 baseline（`pd/README.md`，進行中）→ 之後才有 SCOREBOARD v1 的第一個計分數字。~~ ✅ 2026-12-01：階段 1 已計分，見 [[2026-12-01-ported-to-llama-cpp-on-an-amd-apu-same-gpu-pd-wins-decode-heavy-and-p99-tbt-but-loses-prefill-heavy-goodput-by-half-because-decode-steals-shared-dram-bandwidth]]。
- A1 的 green context 變體沒量。~~A4（DSM）、A5（TMA）是使用者要求一定要做的，排在後面。~~ ✅ 2026-12-01：A4 可行性 microbench 做完，A4／A5 收掉，見 [[2026-12-01-a4-tma-multicast-weight-tile-sharing-saves-dram-bytes-only-when-decode-is-held-to-prefill-pace-so-it-equals-mixed-batching-and-a4-and-a5b-are-closed]]。
- ~~S12 照論文 SLO 重算的原始紀錄要補進 repo。~~ ✅ `9d7d55c` 補上，已核對（見 SCOREBOARD 頁 §3a）。
- Die-scaling（2609.24270）的「SM 位置影響同卡 PD」與我們 S3／S7／S10「GPC 擺放無差」的矛盾，待查。
- ~~`vp-gpuclk` 原始碼位置。~~ ✅ `mini/vp-gpuclk`。
- ~~final project 的題目說明、截止日、組隊人數仍未取得。~~ ✅ 2026-12-01：題目說明與截止日已取得（見「期末專題規定」）；組隊人數＝5 人。
- 未解（2026-12-01）：階段 2（V100）計分結果；mini 不壓實消融 rep2；階段 1 的未解問題清單（見階段 1 頁 §5）；Die-scaling 矛盾（上列）。
- 團隊待辦與截止日：[[2026-12-01-team-todo-freeze-experiments-by-12-15-slides-before-12-22-video-and-git-by-12-24]]。

### 2026-11-13 的待使用者確認（保留作稽核）

> [!superseded] 2026-11-23 現況：「定案 A」已被同卡 PD 取代；GPU 是 nano4 H200（無 MIG、無 root）＋ mini（AMD，有 root 鎖頻腳本）；虛擬降頻 shim 在 vPower repo 的 `src/`、`mini/`；ROCm 已在 mini 上使用。仍未取得的是 final project 題目說明、截止日、組隊人數。

- 是否最終定案 A。
- final project 題目說明、截止日、組隊人數。
- 能用的 GPU（NVIDIA？MIG？root？）。
- 舊虛擬降頻 shim 原始碼位置。
- 是否在本機試裝 ROCm（Radeon 760M，gfx1103）。

2026-12-08 從 wiki 改寫前的歷史補回 12-01～12-03 的筆記。
