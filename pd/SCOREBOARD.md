# 同卡 PD（mini）計分方式 — 凍結版 v1（2026-11-23，在看到任何同卡 PD 結果之前寫定）

依據：`docs/same-gpu-pd-eval-settings.md`（八篇評估章節）。改動本檔要開 v2，並寫明理由與日期；不得在看到結果後改門檻。

## 原始資料
每個 request 存：arrival、送出、第一個 token、每個 token（或串流 chunk）到達時間、輸入／輸出 token 數。所有指標都從原始 JSONL 事後重算；同一批 prompt 各臂共用，固定種子，避開 prompt cache 命中。

## 主指標：DistServe 派 goodput（可比 DistServe、semi-PD、Bullet、RAPID-Serve 部分）
- 每個 request 達標 ⇔ TTFT ≤ k·TTFT_solo(L_in) **且** 平均 TPOT ≤ k·TPOT_solo，其中平均 TPOT＝(最後 token − 第一個 token)／(輸出 token − 1)。
- solo 值：同一組態下單一 request 單獨跑（並行 1）量得；TTFT_solo 依輸入長度內插。**solo 一律取「最強 baseline」組態的值**，所有臂共用同一組門檻。
- k＝7.5（tight）與 10（loose），沿用 semi-PD。
- goodput（req/s）＝ Poisson 到達下，≥90% request 達標的最大 rate；以 rate 網格量測後在相鄰兩點間線性內插。另報 99% 版本與 good output tok/s（達標 request 的輸出 token／秒）。
- 每個 rate 點至少 300 個 request（mini 較慢；H200 補實驗時用 ≥1000）；丟掉前 10% 與後 10% 抵達的 request 當暖機與排空。

## 副指標：Sarathi 派 P99 TBT 容量（可比 Sarathi-Serve、MuxWise）
- 全部 token 間隔（含跨 request 合併）的 P99 TBT ≤ m·T_iter，m＝5（strict）與 25（relaxed）；T_iter＝最強 baseline 在並行 1 時的 decode 一步時間。另要求排隊延遲中位數 < 2 s。
- 容量＝滿足上述條件的最大 rate。

## 也要報（不作排名）
吞吐 output tok/s、TTFT p50/p90/p99、ITL p50/p99、每個臂兩次重複的差。Nexus／DuetServe 只能比吞吐與延遲分布。

## 工作負載
- 模型：Qwen2.5-3B-Instruct Q8_0（主）；Qwen2.5-7B-Instruct Q8_0（若轉得出）；Llama-3.2-1B Q8_0 只當快速對照。
- 長度：(a) prefill 重：輸入 2048／輸出 256；(b) decode 重：輸入 512／輸出 512；(c) 分布型：仿 ShareGPT 的輸入／輸出長度分布（無資料集時用文獻報的 log-normal 參數，參數寫在 harness）。
- 到達：Poisson，固定種子。

## 比較規則
- 只有相同模型、工作負載、門檻、計分版本的臂可以互比；同一天、同機器、同時脈狀態（reset）。
- baseline＝llama-server 連續批次（時間多工 chunked prefill），ubatch／batch／slot 數／flash-attn 掃過後取最強；同卡 PD 的每個改動都對這個最強 baseline 比。
- 收益小於兩次重複的差，記「無法區分」。
