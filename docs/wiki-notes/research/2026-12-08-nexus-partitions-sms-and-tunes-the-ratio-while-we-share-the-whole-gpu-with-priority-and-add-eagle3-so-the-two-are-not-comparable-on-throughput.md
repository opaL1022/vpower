---
id: 2026-12-08-nexus-partitions-sms-and-tunes-the-ratio-while-we-share-the-whole-gpu-with-priority-and-add-eagle3-so-the-two-are-not-comparable-on-throughput
problem: vm-final-per-sm-dvfs
kind: research
updated: 2026-12-08
confidence: medium
confidence_note: "Nexus 欄位來自 vpower repo 的文獻整理（survey 標註『尾段 11k 字元未讀』）；我方欄位來自 12-01 same-job E3 與 FINAL v3。兩邊硬體、模型、計分全不同，沒有同條件數字。"
---

# Nexus 與我們的做法比較（2026-12-08）

**結論：這兩個系統的差異是結構上的，不是誰贏誰輸。** Nexus 沒有公開碼、我們沒重跑，硬體、模型、計分全不同，**不能宣稱贏 Nexus**，也不能宣稱吞吐贏它。

出處（相對於 vpower repo 根目錄）：Nexus 欄位見 `docs/same-gpu-pd-survey.md:85-103` 與 `docs/same-gpu-pd-eval-settings.md:143-160`。我方數字寫「12-01 same-job E3」，見 [[2026-12-01-same-job-rerun-confirms-muxwise-loses-all-four-workloads-the-at-99-percent-pd-wins-in-c-and-d-were-grid-and-threshold-artifacts-and-eager-prefill-leaves-the-moe-gpu-idle-two-thirds-of-the-time]]。

## 1. 逐項比較

| | Nexus（arXiv 2507.06608） | 我們 |
|--|--|--|
| 怎麼共用 GPU | 切 SM：Green Context 預建所有分區，1% 一階 | 不切 SM：兩條 stream 都能用整張卡，decode 高優先權、prefill 低 |
| 要決定什麼 | P／D 各拿多少 SM。成本模型估每個 operator 的運算與記憶體延遲＋貪婪搜尋＋遲滯，主動調比例 | 沒有比例可調。只決定 prefill 順序（短的先，含 aging）和要不要切 chunk |
| 要離線準備 | 每個模型×workload 要 profile 飽和曲線參數 | 不用 |
| 一邊沒工作時 | 那塊 SM 空著，要等重切（依 Green Context 機制推得；論文只說樸素切換會造成 bubble 與 oversubscription） | 另一邊直接用滿整張卡 |
| 記憶體頻寬干擾 | 有建模，但只算 decode attention 被 prefill 拖慢；L2 沒討論 | 不隔離，由優先權決定誰吸收：prefill 被拉長 ×1.65–2.0，decode 不受影響 |
| prefill 執行 | 論文沒寫有沒有錄 CUDA graph（vLLM 0.8.1 預設只錄 ≤512 token） | prefill 錄成 CUDA graph，和 decode graph 同時重播 |
| 投機解碼 | 沒有 | EAGLE3 能在同卡 PD 上跑 |
| 模型／硬體 | dense：Qwen2.5-3B、Llama3.1-8B（單卡）、Qwen2.5-14B（雙卡）；L20 48 GB | MoE：Qwen3-30B-A3B；單張 H200 |
| 引擎 | 改 vLLM v1 0.8.1，約 6K 行 | SGLang 0.5.19 pdmux＋我們的 scheduler |
| 比較對象 | vLLM、SGLang 0.4.4、FastServe、vLLM-P/D（兩張卡） | 同 job 比最強的同卡設定（SGLang mixed4096）與 MuxWise |
| 怎麼計分 | 沒有 SLO：mean／P95 延遲；吞吐＝不違反延遲限制的最大 rate，門檻沒給 | goodput（≥90% 請求達標）＋P99 出字間隔 |
| 結果 | 單卡吞吐 1.5–1.9×、雙卡 2.2×（對 vLLM） | P99 出字間隔 17 ms（mixed4096 32、MuxWise 51）；goodput 對 mixed4096 −15.5／−14.4／+2.8／−9.9% |
| 程式碼 | 沒找到 | 有 |

## 2. 我們的優勢（結構差異＋Nexus 沒做的東西）

- **核心論點：切 SM 也隔不開記憶體。** 固定 SM 時 prefill 仍被拉長 ×1.23–1.32，時脈只解釋 ×1.02，所以比例算得再準，干擾還在。
- **decode 尾延遲最穩：** P99 出字間隔 17 ms（mixed4096 32、MuxWise 51）。Nexus 自承 ArXiv workload 的 P95 TBT 落後。
- **SM 不會閒著：** 有工作的一邊用整張卡。
- **不用效能模型：** 只有幾個固定門檻（chunk 4096、短 prompt 2048、aging 500 ms），E3 四種負載同一組。
- **能疊投機解碼：** 查過的同卡 PD 論文全文都沒有 EAGLE；PD+EAGLE3 在 deadline k=3@90% 四種負載都第一，比第二名多 17／5／14／26%。
- **長 prefill 也錄 graph，與 decode 同時跑：** 一次 prefill 90 → 30 ms。
- **MoE、H200。**

## 3. 不能講的

- 吞吐贏 Nexus：沒有同條件數字。
- 不開 EAGLE3 時，goodput 對 mixed4096 四種負載輸三種（−15.5／−14.4／+2.8／−9.9%）。

## 相關

- 同卡 PD 論文分類與查證：[[2026-11-23-same-gpu-pd-papers-split-into-three-slo-camps-and-none-models-l2-power-or-tunes-chunked-prefill-per-slo]]
- 同 job 重跑（E3）：[[2026-12-01-same-job-rerun-confirms-muxwise-loses-all-four-workloads-the-at-99-percent-pd-wins-in-c-and-d-were-grid-and-threshold-artifacts-and-eager-prefill-leaves-the-moe-gpu-idle-two-thirds-of-the-time]]
- 負載缺口（我們只測了固定長度）：[[2026-12-08-the-h200-workloads-use-fixed-lengths-so-sjf-and-adaptive-chunk-were-validated-on-only-one-mixed-load-and-e9-adds-a-nexus-like-distribution]]
