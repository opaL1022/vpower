---
id: 2026-11-23-same-gpu-pd-scoreboard-v1-is-frozen-and-the-architecture-plan-runs-a0-to-a5-with-dsm-and-tma-last
problem: vm-final-per-sm-dvfs
kind: research
aliases: [same-gpu-pd-scoreboard, same-gpu-pd-arch-plan, vpower-pd-plan]
tags: [same-gpu-pd, scoreboard, goodput, slo, architecture, dsm, tma, plan]
updated: 2026-11-23
confidence: medium
confidence_note: "計分規則是凍結的設計文件（sha256 在 repo）；架構計畫是計畫不是結果。S12 照論文 SLO 重算：vPower repo 的 `src/rescore_s12.py`，輸出 `results/643531/rescore_paper_slo.txt`。"
---

# 同卡 PD 計分凍結在 SCOREBOARD v1；架構計畫依序做 A0～A5，A4（DSM）與 A5（TMA）排在最後

出處：vPower repo（`opaL1022/vpower`）的 `pd/SCOREBOARD.md`（sha256 在 `pd/SCOREBOARD.sha256`）、`pd/ARCH_PLAN.md`。兩份都在 2026-11-23、看到任何同卡 PD 結果之前寫定。

## 1. 計分：SCOREBOARD v1（凍結）

規則：改動要開 v2，寫明理由與日期；**不得在看到結果後改門檻**。

**原始資料**：每個 request 存 arrival、送出、第一個 token、每個 token（或串流 chunk）的到達時間、輸入／輸出 token 數。所有指標從原始 JSONL 事後重算。各臂共用同一批 prompt、固定種子、避開 prompt cache 命中。

**主指標：DistServe 派 goodput**
- 一個 request 達標 ⇔ TTFT ≤ k·TTFT_solo(L_in) **且** 平均 TPOT ≤ k·TPOT_solo。
- 平均 TPOT＝(最後 token − 第一個 token)／(輸出 token − 1)。
- solo 值：同一組態下單一 request 單獨跑（並行 1）；TTFT_solo 依輸入長度內插。**solo 一律取「最強 baseline」組態的值，所有臂共用同一組門檻。**
- k＝7.5（tight）與 10（loose），沿用 semi-PD。
- goodput（req/s）＝Poisson 到達下，≥90% request 達標的最大 rate，相鄰兩點線性內插。另報 99% 版本與 good output tok/s。
- 每個 rate 點至少 300 個 request（mini；H200 補實驗時 ≥1000）；丟掉前 10% 與後 10% 抵達的 request。

**副指標：Sarathi 派 P99 TBT 容量**
- 全部 token 間隔的 P99 TBT ≤ m·T_iter，m＝5（strict）與 25（relaxed）。T_iter＝最強 baseline 並行 1 時的 decode 一步時間。
- 另要求排隊延遲中位數 <2 s。容量＝滿足條件的最大 rate。

**也要報（不排名）**：吞吐 output tok/s、TTFT p50／p90／p99、ITL p50／p99、每臂兩次重複的差。

**工作負載**：
- 模型：Qwen2.5-3B-Instruct Q8_0（主）；Qwen2.5-7B Q8_0（若轉得出）；Llama-3.2-1B Q8_0 只當快速對照。
- 長度：(a) prefill 重 2048／256；(b) decode 重 512／512；(c) 仿 ShareGPT 長度分布（log-normal，參數寫在 harness）。
- 到達：Poisson，固定種子。

**比較規則**：只有相同模型、工作負載、門檻、計分版本的臂可以互比；同一天、同機器、同時脈狀態。baseline＝llama-server 連續批次（時間多工 chunked prefill），掃過 ubatch／batch／slot 數／flash-attn 後取最強。**收益小於兩次重複的差，記「無法區分」。**

> v1 的工作負載是為 mini（llama.cpp）寫的。H200 上的 SGLang 量測（PD-M1～M4）是 microbench，不產生 SCOREBOARD 的計分數字。H200 上正式計分時是否沿用 v1 或開 v2，來源沒寫。

依據：[[2026-11-23-same-gpu-pd-papers-split-into-three-slo-camps-and-none-models-l2-power-or-tunes-chunked-prefill-per-slo]]。

## 2. 架構計畫：ARCH_PLAN（A0～A5）

**沒有人做的四件事**（ARCH_PLAN 的判斷）：
1. decode 完全不等 prefill attention，同時保留線性層混批次（prefill 跨層錯開、每層只帶轉折點以下的 prefill token、prefill attention 非同步）。
2. 單卡的 ConfluxServe 型架構（ConfluxServe 只評估多卡 SP）。
3. 依負載在「decode 主導混合」與「完全分開」之間切換。
4. 跨 phase 共用權重 tile（DSM／TMA multicast）。

**要做的架構（依序）**：

| 代號 | 內容 | 平台 | 狀態（11-23） |
|---|---|---|---|
| A0 | baseline：chunked prefill（chunk 512～8k 掃描，overlap 開）；pd_prio（分開＋decode 高優先權 stream＋解耦迴圈，≈MuxWise 型） | H200 | 計畫中；mini 的 llama.cpp baseline 進行中 |
| A1 | 單卡 ConfluxServe 型：線性層混批次＋P／D attention 兩條 stream 並行（層同步）。當最接近既有做法的重現 | H200 | 未實作；PD-M3 顯示一般 stream＋priority 的 attention 並行幾乎沒有收益（green context 變體未量） |
| A2 | 我們的：decode 主導錯層混合。A1 再加 prefill 跨層錯開，decode 不等 prefill attention；prefill 需求超過空閒算力時多出來的走 pd_prio（A3 切換） | H200 | **前提不成立**（見 H200 量測頁） |
| A3 | A2 與 pd_prio 之間依負載切換 | H200 | 未實作 |
| A4 | DSM 共用權重 tile：常駐 kernel，P／D 在不同 CTA、不同 SM，decode 讀的權重 tile 用 multicast／DSM 分給同 cluster 有同層工作的 prefill CTA，不等待（try-wait）。預期上限約 +9～16%（ConfluxServe 消融） | **只在 H200** | 未實作 |
| A5 | TMA：(a) prefill GEMM 用 TMA multicast／cluster 降 HBM 流量；(b) A4 的 tile 載入路徑用 TMA | **只在 H200** | 未實作；PD-M4 顯示 A5(a) 空間約 4% |

**A4、A5 是使用者 11-23 要求一定要做的，排在 A2 之後。** PD-M4 的「A5(a) 空間小」不改變這個排程，只改變預期收益。

**動手前的量測閘門**（結果見 [[2026-11-23-on-h200-mixed-batches-get-almost-no-free-prefill-tokens-so-decode-led-layer-skewed-mixing-a2-has-no-room-on-qwen3-30b-or-8b]]）：
- PD-M1 轉折點：decode 一步時間對「額外塞入的 prefill token 數」的曲線。
- PD-M2 混批次一步裡 prefill attention 佔多少。
- PD-M3 層同步的等待量 Σ_layers max(prefill attn − decode attn, 0)。
- PD-M4 prefill 各 kernel 的實際 HBM 讀寫量（ncu）。
- 判準：PD-M3 佔 decode 一步 <5% ⇒ A2 沒有空間，停在 A1；PD-M1 免費 token 太少 ⇒ A2 只在 decode 重的負載有用。

**平台分工**：主平台 H200（SGLang 0.5.19，pdmux 已有逐層 prefill 程式碼可改）。mini 只做 llama.cpp baseline 與 PD-M1 的 AMD 對照，不在 mini 實作 A1／A2（llama.cpp 每個 ubatch 建整個模型的圖，改逐層組批工程量大）。

## 3. S12 照論文 SLO 重算

> 重算腳本與輸出：vPower repo 的 `src/rescore_s12.py` → `results/643531/rescore_paper_slo.txt`（2026-11-23 補進 repo）。

### 3a. 逐臂重算表與腳本定義（2026-11-23 晚，vPower repo commit `9d7d55c`；2026-12-08 從 wiki 改寫前的歷史補回）

重算腳本和輸出已經補進 repo：`src/rescore_s12.py`（讀 SGLang `bench_serving --output-details` 的 JSON）→ `results/643531/rescore_paper_slo.txt`。下表數字是我從該輸出檔讀出來的。

腳本的定義（讀碼）：
- 每臂 n=320，**丟掉前後各 10%**，只算中間 256 個 request。
- 每 request 平均 TPOT＝該 request 所有 ITL 的平均。
- `att(T, P)`＝TTFT ≤ T **且**平均 TPOT ≤ P 的比例（DistServe／semi-PD 的寫法）。
- `deadline(T, P)`＝每個 token 都在 TTFT 期限＋(i−1)·P 之前到達的比例（逐 token 期限）。
- 門檻是寫死的絕對值（2 s／1 s、25／30／50 ms），**不是** SCOREBOARD v1 的 k·solo。

| arm | TPOT p50／p99 ms | TTFT p50／p90 ms | 全 token TBT p99 ms | att(2s,25ms) | att(2s,30ms) | att(1s,25ms) | deadline(2s,50ms) | deadline(2s,25ms) |
|---|---|---|---|---|---|---|---|---|
| chunk4k | 29.9／31.4 | 874／1737 | 258.4 | 0.19 | 0.52 | 0.06 | 0.82 | 0.59 |
| chunk8k | 29.5／31.0 | 755／1713 | 250.0 | 0.20 | 0.62 | 0.08 | 0.88 | 0.62 |
| pd_spread（分區） | 25.4／27.7 | 1393／1739 | 40.6 | 0.45 | 1.00 | 0.25 | 1.00 | 0.67 |
| pd_prio | 21.5／21.7 | 1214／1603 | 33.5 | **1.00** | 1.00 | 0.32 | 1.00 | **1.00** |

讀法：
- 下方「pd_prio 100%、chunk8k 20%」對應 `att(2s,25ms)`，與輸出一致，**原本「未查證」的數字現在已有一手出處**。
- pd_prio 的 TTFT 中位數（1214 ms）比 chunked（755～874 ms）**差**，贏在 TPOT 和 TBT 尾端。TTFT 門檻收到 1 s 時，pd_prio 也只剩 32%。
- 仍然只有**單一 rate（20 req/s）、n=1**，不是 goodput，不能當 SCOREBOARD 的計分數字。



### 3b. 摘要版

S12（job 643531，Qwen3-30B-A3B FP8，in 2048／out 256，20 req/s，**單一 rate、n=1**）照論文的每 request 平均 TPOT 重算：

| arm | 每 request 平均 TPOT | 達標比例 |
|---|---|---|
| pd_prio（解耦、不分區、decode 高優先權 stream） | 21.5 ms | 100% |
| chunk8k（無 pdmux、時間混批次） | 29.5 ms | 20% |

- 這是**每 request 平均 TPOT**，和帳本裡 chunk8k 的 ITL p50 15.3 ms 是不同指標，不矛盾。可能的解釋（推論，未驗證）：chunk8k 的 ITL p50 低，但 p99 有 219 ms 的長尾，拉高了每個 request 的平均。
- 達標＝TTFT ≤ 2 s 且每 request 平均 TPOT ≤ 25 ms（固定門檻，S12 沒跑 solo 所以不能用 SCOREBOARD 的 k 倍門檻）；另算「每個 token 都準時」（TTFT 2 s＋(i−1)×50 ms）：pd_prio 100%、chunk8k 88%。只有一個 rate 點，**不是 goodput**（goodput 要 rate 網格）。

帳本原始值（ITL，出自 repo `README.md` S12 段）：pd_prio ITL p50／p99 21.1／32.9 ms、chunk8k 15.3／219.2 ms；S12b（job 643962）ABBA 重現「優先權勝過分區」。
