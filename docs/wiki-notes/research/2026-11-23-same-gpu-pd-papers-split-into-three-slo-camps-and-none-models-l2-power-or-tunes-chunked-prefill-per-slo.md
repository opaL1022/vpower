---
id: 2026-11-23-same-gpu-pd-papers-split-into-three-slo-camps-and-none-models-l2-power-or-tunes-chunked-prefill-per-slo
problem: vm-final-per-sm-dvfs
kind: research
aliases: [same-gpu-pd-survey, same-gpu-pd-literature, intra-gpu-pd-papers]
tags: [same-gpu-pd, prefill-decode, green-context, libsmctrl, mps, slo, goodput, literature]
updated: 2026-11-23
confidence: medium
confidence_note: "文獻調查，未跑實驗。每篇的查證等級沿用來源標記：[原文]＝讀過 arXiv HTML 全文（長頁可能尾段沒讀到）、[摘要]＝只讀摘要。圖內數字讀不到。要拿來影響實作決策的主張，先回原文抽查。"
---

# 同卡 PD 論文分成三派 SLO 定義；沒有一篇建模 L2 或功耗，也沒有一篇針對每個 SLO 調好 chunked prefill 再比

出處：vPower repo（`opaL1022/vpower`）的 `docs/same-gpu-pd-survey.md`（調查）、`docs/same-gpu-pd-eval-settings.md`（八篇評估章節逐篇核對）、`pd/ARCH_PLAN.md`（架構比較）。三份都是 2026-11-23 寫的，沒有上叢集。

> 下面「每篇一行」已套用 eval-settings 第 11 節對 survey 的更正（Nexus、Bullet、semi-PD、DistServe、MuxWise、DuetServe）。

## 每篇一行

### 同卡空間切分（核心）

| 系統 | 出處 | 切分機制 | 一句話 | 查證 |
|---|---|---|---|---|
| semi-PD | arXiv 2504.19867（未列發表處） | MPS 百分比，P、D 兩個 process，CUDA IPC 共用權重與 KV | 論文寫回授調比例；**公開 repo 是啟動時固定比例**（環境變數），而且沒有 Qwen3 model 檔 | [原文]＋讀 repo |
| MuxWise（v1 名 Drift） | arXiv 2504.14489v3，ASPLOS '26 | Green Context，16 SM 一階，單 process | 摘要的 2.20× 是對多個 baseline 平均；**唯一單卡數字是 1.2×**（A100、Llama-8B、ShareGPT、TBT 50 ms） | [原文] |
| Nexus | arXiv 2507.06608v5 | Green Context，1% 一階（是否被對齊到 8 SM 未查證） | **2.2× 是雙卡 Qwen2.5-14B**；單卡 1.5～1.9×；**沒有定義 SLO**；「2.5× lower TBT」正文找不到 | [原文，尾段未讀] |
| Bullet | arXiv 2504.19516v4，ASPLOS '26 | libsmctrl stream mask＋MPS | **程式碼是 TPC 級**（論文寫 SM 級）；repo 動態切分要一個不在 repo 裡的 predictor .so；重切 4.1 µs（P99 5.9） | [原文]＋讀 repo |
| DuetServe | arXiv 2511.04791v2，ICML 2026 | libsmctrl，TPC（2 SM） | 只在預測違反 TBT 時才切；最高 1.3× 吞吐；**主實驗 Dynamo 1P1D 用 2 張 H100**（8 卡是附錄）；**沒有定義 SLO** | [原文] |
| RAPID-Serve | arXiv 2601.11822v1（AMD） | CU mask，P、D 兩個 process | MI300X；HIP graph launch 後 CU mask 不能改；跨卡分離的 p95 ITL 平均仍低約 2× | [原文] |
| AgentServe | arXiv 2603.10342v2 | Green Context（llama.cpp），10% 一階 | 消費級 GPU、工具型小模型 agent；重綁 6～40 µs | [原文，尾段未讀] |

### 時間多工、kernel 內重疊（對照組）

| 系統 | 一句話 | 查證 |
|---|---|---|
| Sarathi-Serve（OSDI '24） | chunked prefill＋stall-free batching，不切 SM；所有同卡切分論文的主要 baseline | [摘要]（eval-settings 讀過 v3 評估章節） |
| POD-Attention（ASPLOS '25） | 單一 kernel 內同時做 prefill 與 decode attention；**沒有一篇同卡論文拿它強化 chunked prefill 當 baseline** | [摘要] |
| NanoFlow（OSDI '25） | 同卡 nano-batch 讓運算／記憶體類 operator 重疊，偏吞吐 | [摘要] |

### 跨卡分離（對照組）

| 系統 | 一句話 | 查證 |
|---|---|---|
| DistServe（OSDI '24） | goodput 一詞的原始定義；**12.6× 是 SLO 嚴格度比，不是 rate 比；7.4× 是對 DeepSpeed-MII** | [原文 v3] |
| Splitwise | 1.4× 吞吐、成本 −20%；發表處依記憶是 ISCA '24（未查證） | [摘要] |
| LoongServe | 跨 GPU 的 elastic sequence parallelism，**不是同卡 PD** | [摘要] |

### 鄰近工作

| 系統 | 一句話 | 查證 |
|---|---|---|
| ConfluxServe（2610.37810） | 同一 batch 內線性層混批次、P／D attention 兩條 stream 並行；只評估多卡 SP | survey 標 [摘要]；ARCH_PLAN 說逐字讀過設計與評估章節（**兩份文件的查證等級不同**） |
| ExpertPlex（2607.18002） | MoE 專家 GPU 上的常駐 kernel，以 CTA cluster 為單位在 tile 邊界做 P／D 空間＋時間多工；批評 MPS／Green Context 在一個 kernel 期間分配固定 | [原文 v2，尾段未讀] |
| ClusterFusion（2508.18850） | 只做 decode 的 DSM 融合 | 只出現在 ARCH_PLAN，survey 沒有卡片 |
| MuxServe | 多模型共卡＋P／D 拆開共置（2024）；唯一同時做多模型＋PD 的工作 | [摘要] |
| Die-scaling（2609.24270，ASPLOS '27 標註） | H200／B200 floorsweeping、Green Context 分配順序、split L2 NUMA；PD multiplexing 中讓資料 NUMA-local，H200 decode +14.3% | [原文 v1，尾段未讀] |
| DuoPD（2610.26131） | 純模擬；Green Context 量到 B200 要 72 SM（48.6%）才拿到 80% 峰值頻寬 | [原文，尾段未讀] |
| FlowPrefill（2602.16603） | prefill 內 operator 邊界協作式搶佔，阻塞 <4.5 ms，不切 SM | [原文 v1，尾段未讀] |
| Adrenaline、GC-MoE、SpecStream、2607.28824、2501.16909 | 卸載 decode attention／MoE 內切通訊 SM／draft-target 共置／MI300X NUMA 擺放／GPU 干擾分解 | 多為 [摘要] |

## 架構在兩個軸上的位置（`pd/ARCH_PLAN.md`）

| 系統 | 線性層 | attention | decode 等不等 prefill |
|---|---|---|---|
| Sarathi（chunked） | 混在一起（權重讀一次） | 混在一起 | 等整塊 chunk |
| DuetServe | 平常混；預測違反 TBT 才整個分開 | 同左 | 每輪 max(k·t_d, t_p) |
| ConfluxServe | 混在一起 | 兩條 stream 並行，green context 切 SM | 每層 max(β·T_P, α·T_D)，層同步；需要多卡 SP，未評估單卡 |
| MuxWise | 分開 | 分開 | prefill 逐層插入，只在合併時同步；權重各讀一次 |
| Nexus | 分開 | 分開 | 未述；只建模 attention 頻寬競爭 |
| ExpertPlex | MoE 專家在常駐 kernel 內以 cluster 為單位空間＋時間多工，tile 邊界搶佔 ≤25 µs | attention 在另外的 GPU | —；不跨 phase 共用權重 tile |
| ClusterFusion | 只做 decode 的 DSM 融合 | — | — |

**ConfluxServe 消融**（8K／32K prefill，4×H100）：去掉 attention 並行 1.07／1.11×；再去掉分階段平行 1.13／1.16×；再去掉混批次 1.23／1.34×。ARCH_PLAN 由此推「混批次（權重讀一次）單獨約 +9～16%」。

## 三派 SLO 定義（`same-gpu-pd-eval-settings.md` (a)）

| 派別 | 成員 | 判定方式 | goodput／容量 |
|---|---|---|---|
| **DistServe 派** | DistServe、semi-PD、RAPID-Serve、Bullet | 逐 request：TTFT ≤ 門檻 **且** 每 request 平均 TPOT ≤ 門檻，再取 attainment 百分比 | attainment ≥90% 下的最大 rate（req/s／GPU） |
| **Sarathi 派** | Sarathi-Serve、MuxWise | 全部 token 間隔的 P99 TBT ≤ 門檻（Sarathi 另加排隊延遲中位數 <2 s）；TTFT 不設門檻 | 最大 QPS（Sarathi）／P99 TBT 達標下的 peak throughput（MuxWise，token/s） |
| **不設 SLO** | Nexus、DuetServe | 只報 throughput 與 mean／P95 延遲 | 吞吐比，不是 goodput 比 |

門檻來源也不同：
- semi-PD：單獨跑延遲的 7.5×（tight）／10×（loose）。這是唯一寫清楚、換模型能重現的規則。
- Sarathi：decode iteration 時間的 5×／25×。
- MuxWise：固定 50 ms（8B）／100 ms（70B）。
- Bullet：依資料集的 normalized TTFT（ms／輸入 token），程式碼推得，論文沒明寫。
- RAPID-Serve：TTFT 約 1 s／1k 輸入 token。

**數字本身都不能直接互比**：沒有一篇在單張 H200 上跑 Qwen3-4B 或 30B-A3B。能比的只有「相對同一台機器上的 SGLang chunked baseline 提升幾倍」。

## 漏洞清單（survey 第 4 節；標籤照原文）

| 主題 | 狀態 |
|---|---|
| SM 實體位置（GPC／NUMA） | **【有人做】** Die-scaling 已報 GPC 內 L2 Xbar 頻寬競爭與 NUMA-local 收益；撞題風險高 |
| L2 快取干擾 | **【我讀的這幾篇沒做】** 建模；L2 分割當緩解手段 **【針對性搜尋沒找到】** |
| 功耗上限與熱降頻 | 讀過的同卡 PD 論文**全部沒提**；**【針對性搜尋沒找到】**（3 次查詢） |
| 重切 SM 的代價 | 切換本身 **【有人做】**（微秒級）；「決定重切到新分區真正生效」的延遲分布 **【我讀的這幾篇沒做】** |
| KV／HBM 容量當 P、D 間可調資源 | **【針對性搜尋沒找到】** |
| 多模型共卡 | **【有人做】** MuxServe（2024）；2025～26 動態切分系統 **【我讀的這幾篇沒做】** |
| MoE | **【有人做】**（Bullet、MuxWise、semi-PD、RAPID-Serve、ExpertPlex）；MoE decode 對 SM 位置敏感 **【我讀的這幾篇沒做】** |
| 128K 以上長上下文 | **【我讀的這幾篇沒做】** |
| speculative decoding／MTP | LMSYS blog 列為 future work；**【針對性搜尋沒找到】** |
| APU／iGPU 上的同卡 PD | **【針對性搜尋沒找到】** |
| 尾延遲與時脈瞬降 | **【我讀的這幾篇沒做】** |
| 針對每個 SLO 把 chunked prefill 調到最佳再比；拿 POD-Attention 強化的 chunked 當 baseline | **【我讀的這幾篇沒做】** |
| 同一套 harness 下同卡系統彼此比較 | **【我讀的這幾篇沒做】**（只有 ExpertPlex 比了 PDMux） |

「【針對性搜尋沒找到】」只代表那幾次查詢沒找到，不等於沒人做；查詢字串在 survey 第 4、6 節。

## 可重現性與平台風險（survey 4.13、eval-settings 9～10）

- 有程式碼：Bullet、semi-PD、MuxWise（artifact branch＋Zenodo）、SGLang PD-Multiplexing PoC、MuxServe、NanoFlow。沒找到：Nexus、DuetServe。
- libsmctrl 和 driver 版本綁死：Bullet repo 的 offset 表只到 CUDA 12.8；CUDA 13 driver 上會 abort，除非重找 offset（**未驗證**）。DuetServe 說他們在 CUDA 13.0 上用 libsmctrl，但程式碼沒公開。
- Bullet repo 的 TPC 表沒有 H200（會 KeyError，**未驗證**）；`start_mps.sh` 會 `chmod 777` log 目錄，在共用節點上要改成 700。
- semi-PD repo 預設用 sudo 起 MPS；`--enable-semi-pd` 會強制關 radix cache。
- Green Context 官方文件（CUDA 13.3 §4.6）：CC 9.0 每分區至少 8 SM 且為 8 的倍數；**不保證**不同 green context 的工作真的並行；只切 SM 與 work queue。

## 待查：Die-scaling 與我們「GPC 擺放無差」的矛盾

- Die-scaling（2609.24270）報：H200 上 SM 實體位置影響同卡 PD，NUMA-local 讓 decode 吞吐 +14.3%；同一 GPC 內超過 6 個 SM 時 L2 頻寬就低於分散擺法。
- 我們的真實 serving：
  - S3（job 640030，Qwen3-4B pdmux）三種擺放 ITL 18.05／18.26／18.37 ms，範圍重疊。
  - S7（job 641006，30B）decode GPU 時間三組都是 10.73 ms。
  - S10（job 642890，30B，20 req/s）spread ≈ conc。
- microbench 層級則有差（M10／M11：分散比集中 +26～43%；M13 共置分散 −10.7%）。
- **未解釋**。可能的差別（推論，未驗證）：Die-scaling 調的是 NUMA（split L2）擺放，我們調的是 GPC 分散／集中；S7 估的 decode 實際頻寬約 2.7 TB/s，可能低於集中擺放撞得到的上限。要下結論，需要在同一個 SGLang pdmux 上照 Die-scaling 的 NUMA-local 做法重測。

## 相關

- 本題的計分與架構計畫：[[2026-11-23-same-gpu-pd-scoreboard-v1-is-frozen-and-the-architecture-plan-runs-a0-to-a5-with-dsm-and-tma-last]]
- H200 量測：[[2026-11-23-on-h200-mixed-batches-get-almost-no-free-prefill-tokens-so-decode-led-layer-skewed-mixing-a2-has-no-room-on-qwen3-30b-or-8b]]
- [[gpu-sharing-mechanisms-cannot-reallocate-inside-a-running-kernel]]
- 跨卡 PD 分離的文獻（Qwen 題建立，含 ExpertPlex 全文精讀）：[[pd-disaggregation-literature]]
