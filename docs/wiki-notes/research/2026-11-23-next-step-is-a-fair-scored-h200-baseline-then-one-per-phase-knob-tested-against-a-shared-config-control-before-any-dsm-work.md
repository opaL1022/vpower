---
id: 2026-11-23-next-step-is-a-fair-scored-h200-baseline-then-one-per-phase-knob-tested-against-a-shared-config-control-before-any-dsm-work
problem: vm-final-per-sm-dvfs
kind: research
updated: 2026-11-23
confidence: low（排序是主 session 的判斷；依據是 wiki 現有結論與 vPower repo 11-23 21:14 的 ARCH_PLAN／IDEAS_FROM_QWEN，沒有新量測）
---

# 下一步：先做出公平、能計分的 H200 baseline，再挑一個「分開調」的旋鈕，並拿「共用同一套設定」當對照；DSM 之後再說

> 2026-11-23 主 session 應使用者要求整理（「我們應該怎麼去做下一步比較好」）。
> 依據：vPower repo `pd/ARCH_PLAN.md`（commit `be2bdf4`，11-23 晚主線改為「分開調參」）、`pd/IDEAS_FROM_QWEN.md`（`9b2af72`）、
> [[2026-11-23-same-gpu-pd-scoreboard-v1-is-frozen-and-the-architecture-plan-runs-a0-to-a5-with-dsm-and-tma-last]]、
> [[2026-11-23-on-h200-mixed-batches-get-almost-no-free-prefill-tokens-so-decode-led-layer-skewed-mixing-a2-has-no-room-on-qwen3-30b-or-8b]]。

## 現況（11-23 晚）

- 主線：同卡 PD，「把沒人分開調的分開調」（ARCH_PLAN 末段）。A1／A2 降為參考，A4 DSM 保留。
- **還沒有任何一個 SCOREBOARD 計分數字。** H200 上只有 S12 單一 rate（20 req/s、n=1）：pd_prio 的 att(2s,25ms) 是 1.00，chunk8k 是 0.20。但 pd_prio 的 TTFT p50 比較差（1,214 對 755 ms）。
- mini 的 llama.cpp baseline 還在跑；`pd/README.md` 的 baseline 欄位是空的。
- 新穎度查證 `docs/per-phase-tuning-novelty.md` 還在寫（另一個 session）。

## 建議順序

| # | 做什麼 | 為什麼 | 成本（估） |
|--:|---|---|---|
| 0 | 取得 final project 題目說明與截止日（eeclass） | 決定 A4（DSM，週級）排不排得進來 | 0 |
| 1 | **在看到 H200 結果之前**，寫定 H200 正式計分要沿用 SCOREBOARD v1 還是開 v2 | v1 的工作負載是為 mini 寫的；凍結規則要求門檻在看到結果前定案 | 0 |
| 2 | 讓 baseline 公平：兩臂都套 Triton MoE 重新調參；chunked 臂修掉混批次 FA3 的 split-KV 成本（IDEAS §5 第 1 名） | MoE 佔 decode 46～50%、prefill 57%，目前用的是 fallback 表。不修的話，量到的差距分不清是架構還是調校 | 小時級，不改 kernel |
| 3 | 跑第一張 goodput 網格：chunked（掃 chunk）對 pd_prio，每點 ≥1,000 request，重複 2 次 | 這是本題第一個能計分、能寫進報告的數字。後面每個優化都要有這個分母 | 單卡 job，SU 投遞前另報 |
| 4 | 選**一個**有實測熱點的「分開調」旋鈕：prefill attention 限 grid 或改用非 persistent kernel | PD-M3：並行時 decode attention 被拖慢 15%～1000%。prefill FA3 是 grid＝132 的 persistent kernel，stream priority 搶不到 SM（機制是推論，未驗證） | microbench 先行（repo 已有 `fafix`／`gc` 模式） |
| 5 | 同時做便宜的 pd_prio 專屬項：解耦迴圈的 host 同步審計、交接時間戳、client／server 分開綁核（IDEAS A3＋A6） | pd_prio 目前輸在 TTFT。qwen 的前例：一行 pageable H2D 讓 ITL −5.5%，綁核 +2.0% | 小時級 |
| 6 | A4 DSM：先用 Ridge phase-0 microbench 在 30B 形狀上量 ρ_MoE，有空間才實作 | qwen 最接近的前例（Ridge-fused 混列 GEMM）是 NO_GO；DSM／multicast 在 qwen 的有效項都只有 0.2～3% | 先 1 天定性 |

## 第 4 步的對照組一定要有「共用同一套設定」

老師 11-23 第 1 點的問題形式是「X 就能解決時，Y 的優勢在哪」。改成分開調參之後，同樣的問題會問「全卡調好一套給兩個 phase 用，不就好了？」所以每個旋鈕都要三臂：

1. 只做 SM 分配（MuxWise／green context 型，或 pd_prio）＋全卡調好的單一設定；
2. 同上，但每個 phase 在自己的 SM 份額下各自調；
3. chunked baseline（第 2 步修過的）。

核心數字是 2 比 1 多多少。收益小於兩次重複的差，就照 SCOREBOARD 記「無法區分」。這也是有效結論，跟分 SM 調頻模擬器的處理方式一樣（[[2026-11-23-the-per-sm-dvfs-simulator-failed-all-three-preregistered-gates-and-its-exploratory-step-4-shows-independent-clocks-gain-a-median-of-zero-over-shared-clock-dvfs]]）。

## 不建議

- 先做 A4／A5 再做 baseline：沒有分母，做完也沒辦法說贏多少。
- 再投資 A2（錯層混合）：PD-M1 的免費 prefill token 幾乎是 0，跟 S12 的需求差 5 倍以上。

## 待確認

- 截止日、題目說明、組隊人數（eeclass 登入過期，11-23 晚請使用者重新登入）。
- H200 計分沿用 v1 或開 v2。
- 第 3 步的 SU 與投遞需使用者同意。
