# 讓 prefill 的 FA3 讓位，L3 serving 的 decode 會不會變快（判準，送出前寫下）

日期：2026-12-29。程式：`jobs/fa3np_build.job.sh`、`src/pd/fa3np_check.py`、`src/pyhook41n/`、`src/pd/fa3np_load.py`、`src/pd/fa3np_an.py`、`jobs/fa3np.job.sh`（新檔；`pyhook41`、`apply_yld.py` 不改）。

## 問題與背景

- job 1148415 的 trace（事後分析）：8192 輸入時，decode 每步等 prefill FA3 2.33 ms，每步約 1.8 次、每次平均 1.3 ms。上限是每步省約 2.5 ms（14%）。
- `pd/MEASURE.md` 893717 的判定是**不建議把讓位版接進 serving**，重開條件是「serving trace 顯示 decode 尾巴主要落在 prefill context ≤ 4096 的 FA3 期間，且 MoE 已不是瓶頸」。這裡 L3 每個 chunk 是 4096，context 是 0 或 4096，前半成立；後半只有 8192 輸入時勉強成立（FA3 2.52 ms／步，MoE 1.47）。所以這是有條件的重開，不是推翻原判定。

## 為什麼用 NP，不用旗標版 Y

- Y 靠 decode 舉旗讓 prefill 停下。serving 的 decode stream 幾乎沒有空檔（1148415：每步閒置 0.09 ms 以下），旗標會一直舉著，等於 prefill 暫停。`pd/MEASURE.md` 對連續受害者也記了同樣的問題。
- NP（同一個 patch 的 `VP_NP=1`）每個 CTA 只做一塊 tile 就結束，SM 每塊 tile 還一次，由硬體優先權讓 decode 先拿。不需要旗標，也不需要續跑。
- 893717 改的是 page_size 1 的編譯單元；L3 是 page_size 256、varlen q（一律開 pack_gqa），走 `flash_fwd_hdim128_bf16_packgqa_sm90.cu`，所以重編。第一次建置（1148533）套錯編譯單元，N 仍是 persistent，被建置檢查擋下，修正後重編。

## 臂（同一個 server，區塊之間切換，只影響 prefill 的 FA3）

| 臂 | 內容 | 用途 |
|--|--|--|
| S | 安裝版 FA3（persistent，grid 132） | 基準 |
| B | 自己編的原版 | 對照：排除「重編」本身的影響 |
| N | NP 版 | 主要問題 |
| M32 | 安裝版＋`sm_margin=32`（grid 100） | 對照：不改 kernel 的便宜做法 |

- 負載：8192 輸入、256 輸出、4 req/s、每區塊 120 筆，亂數 token、Poisson 到達。4 個 rep，每個 rep 四臂各一塊，順序輪換；同一個 rep 內四臂的到達時間與 prompt 完全相同，和 S 配對比較。
- 之後 S、N 各錄 4 秒 trace，看機制。

## 送出前已知（建置 job 1148549）

- 三個版本的輸出都和安裝版逐位元相同。單跑成本（4096 chunk，context 0／4096）：N 慢 11%／11%，M32 慢 21%／31%，B 差 0%／1%。

## 預測

- N 的 TPOT 中位數比 S 低 5～10%，TTFT 差 3% 以內。M32 的 TPOT 低 2～5%，TTFT 變差超過 N。

## 判準（N 為主，M32 用同一套；TPOT、TTFT 都取每塊的中位數，再取 4 個 rep 配對差的中位數）

- **值得接**：TPOT 降 ≥ 5%、每個 rep 都下降，且 TTFT 變差 ≤ 5%。
- **只是取捨**：TPOT 達標，但 TTFT 變差 > 5%。
- **關閉**：TPOT 降幅 < 2%。
- 其他：只記錄，不下結論。
- 若 M32 也「值得接」且 TPOT 不輸 N 超過 1 個百分點，採 M32（不用改 kernel）。
- 機制成立：N 的 trace 裡「等 FA3」每步至少少一半。機制不成立時，即使 TPOT 達標也要註明原因不明。

## 有效條件

- 建置檢查通過：N、B、M32 的輸出和安裝版逐位元相同，N 真的用 single-tile 排程。
- 每塊 120 筆全部完成，而且該塊的 prefill FA3 呼叫全部走指定的臂（計數器）。
- 至少 3 個完整 rep；B 和 S 的 TPOT 差 ≤ 2%、TTFT 差 ≤ 5%；server 無 Traceback。

## 先寫下的限制

- 亂數權重，expert 分布不真實，MoE 的時間會和真模型不同；FA3 的時間與權重無關。
- server 掛在 nsys session 下（量測區塊沒有在錄），四臂條件相同，但絕對值不能和正式結果比。
- 只有一種負載、一張卡、一個節點。2048 輸入時 FA3 佔比小，上限只有約 3%，這次不測。
- 只到 L3，沒有 BWA、沒有 EAGLE3。

## 跑後補記（2026-12-29，以上內容未改）

- job 1148567 已跑完：有效條件都符合。N 判「只是取捨」（TPOT −15.0%、TTFT +147.7%），M32 判「關閉」，機制成立。TTFT 的預測（差 3% 以內）錯了。詳見 `docs/experiment-ledger.md` 最後一節。
- 更正：上面「L3 每個 chunk 是 4096，context 是 0 或 4096」是錯的，純 8192 負載不切塊，context 0。見 `docs/fa3-switch-prereg.md` 最後一節。
