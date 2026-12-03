---
id: 2026-11-24-same-gpu-pd-on-h200-beats-colocate-only-for-long-prompts-or-tbt-tail-slos-and-the-two-spend-about-the-same-energy-per-request
aliases: [同卡 PD 收斂結論, vPower PD 結論 11-24]
tags: [vpower, same-gpu-pd, h200, sglang, power, result]
updated: 2026-12-01
confidence: medium
---

# 同卡 PD（H200）只在長 prompt 或 TBT 尾巴 SLO 時贏 colocate；兩邊每個 request 花的能量差不多

狀態：最終版（2026-11-29）。完整彙整在 vPower repo 的 `pd/REPORT.md` 第 0 節與 `pd/SCENARIOS.md` 的「FINAL v3」節。

## 最終結果（2026-11-29）

- **設定：**
  - 真實文本，每個 rate 用不重疊的 prompt 段。
  - 每個負載一個 4 卡 job，四臂同 job、同節點。重跑的兩個負載與上一輪差不到 0.2%。
  - PD 臂的最終版加了三項：延後釋放、新的等待方式、自適應切 chunk。
  - 自適應切 chunk：只有最近 5 秒內同時出現長、短 prompt 時，才切 4,096 的 chunk，並讓短 prompt 優先。
- **怎麼讀數字：** 成績 % 都相對同 job 的 mixed-chunk 4096，正值代表較好。v1 tight 是 7.5×solo 的 TTFT 加 mean TPOT，表中是 90% 達標的最大 rate。

| 負載 | colocate＋EAGLE3 | 同卡 PD | 同卡 PD＋EAGLE3 |
|--|--:|--:|--:|
| (a) 2048/256 | +19.2% | −16.8% | −8.5% |
| (b) 512/512 | +22.7% | −14.6% | −18.3% |
| (c) 8192/256 | +21.9% | +6.9% | +21.0% |
| (d) 80% 512＋20% 8192 | −0.8% | −5.5% | −7.5% |

- **吞吐看 v1：**
  - 短 prompt 的 (a)(b)，colocate 加 EAGLE3 最強。
  - 長 prompt 的 (c)，同卡 PD＋EAGLE3 與 colocate＋EAGLE3 打平。
  - 不加投機解碼時，PD 只在 (c) 贏。
- **TBT 尾巴與 deadline 類 SLO：同卡 PD 在四種負載全勝。**
  - joint 與 Sarathi P99 TBT ≤5·T_iter：同卡 PD 贏第二名 +39%～+98%。
  - deadline（TBT_slo＝3·T_iter）：同卡 PD＋EAGLE3 贏第二名 +5%～+26%。
- **99% 達標：**
  - (c)：PD 比 colocate +44%。
  - (d) 的表面倍數是 +300%，但大多是門檻效應。colocate 在低 rate 的達成率一直約 0.99，剛好貼著門檻；PD 到 4 req/s 都穩穩超過。
  - joint、Sarathi 這類「整點判定」的家族也都有門檻效應：倍數大，不代表分布差距一樣大。
- **投機解碼（EAGLE3）：**
  - 對兩邊都有幫助。
  - 在 colocate 上的吞吐收益比在 PD 上大，只有長 prompt 時兩邊收益差不多。
  - 所以 EAGLE3 不會改變「PD 贏在延遲怎麼分配、不贏在吞吐」這個結論。

- **附屬情境（11-30，同樣改用最終 PD 版重跑）：**
  - **爆發到達（gamma，CV4）：**
    - 長短混合負載上，PD 在每個 rate 的 TTFT＋TPOT 達標率都比 colocate 高 9～24 個百分點。舊版 PD 是略輸，換成最終版之後翻盤。原因是自適應切 chunk＋短 prompt 優先，在長 prompt 成群湧入時救回了短 prompt。
    - 短 prompt 負載跟以前一樣：colocate 的吞吐較高，PD 贏 TBT 類 SLO。
  - **SGLang 原生 PD 搬到單卡：**
    - TTFT＋TPOT 的吞吐比 colocate 低 45～59%。
    - TBT 類 SLO 在短 prompt 時由我們的 PD 贏。長 prompt 時兩邊落在門檻上，勝負會隨重跑或 TBT 計法翻轉，不算任何一方的優勢。
  - **ngram 投機解碼：** 全面輸給 EAGLE3。
  - **decode overlap：** 對吞吐的影響是平手。它讓 TPOT 變低、TTFT 變高，兩者互相抵消。

> [!superseded] 2026-11-29 被上一節取代：下表是 11-24 較早一輪的 pd_prio_go_v3，當時還沒有延後釋放、自適應 chunk，也沒比投機解碼。下方的結論、機制、能量說明仍有效。

成績 % 都相對同 job 的 mixed-chunk 4096，正值代表較好：

| 負載 | goodput（tight 90%） | good tok/s |
|--|--:|--:|
| (a) 2048/256 | −18.4% | −16.1% |
| (b) 512/512 | −8.2% | −4.0% |
| (c) 8192/256 | +2.7% | +1.2% |

## 跨平台：移植到 llama.cpp／AMD APU（2026-12-01）

- **平台：** Radeon 8060S iGPU（40 CU），與 CPU 共用約 200 GB/s 的 LPDDR5X。模型 Qwen2.5-3B Q8_0。
- **做法：** 自寫一支 server：一份權重、兩個 llama_context，KV 用 `llama_state_seq_get/set_data` 交接。
  - HIP stream priority 無效，所以改成限制 prefill 的送出量：每次 256 token，帶 output 的尾段拆 16 token。
  - 再加上和 H200 相同的自適應 chunk＋短 prompt 優先。
- **對照與計分：** 對手是最強的 llama-server 組態。SCOREBOARD v1，2 次重複，兩次差 ≤2%，正負號一致。

| 負載 | v1 goodput（tight 90%） | P99 TBT ≤5·T_iter |
|--|--:|--|
| (a) 2048/256 | −59% | 只有 PD 達得到 |
| (b) 512/512 | +47%（不壓實 decode id 時 +19%） | 只有 PD 達得到 |
| (d) 80% 512＋20% 4096 | −48% | 只有 PD 達得到 |

- **成立：**
  - TBT 尾巴類 PD 全勝。
  - prefill 重時 colocate 贏 v1，而且差距比 H200 大很多（H200：(a) −17%、(d) −6%）。
- **不成立：**
  - (b) 翻盤成 PD 贏。主因是 llama-server 自己的低效：decode 序列 id 不連續時變慢，每個 512 chunk 讓 decode 停約 400 ms。
  - H200 上「兩種排法容量相同」：過載吞吐差 −44% 到 +22%。
- **新機制（推論，未直接量頻寬）：** APU 上只要有 decode 在跑，prefill 就慢約一半，decode 只有 1 條序列時也是 ×2.18。推論是 decode 每一步都要重讀權重，和 prefill 搶共用 DRAM 頻寬。colocate 把 decode token 塞進 prefill 的 batch，權重只讀一次。
- **另一個機制（根本原因未查明）：** 帶 output 的 prefill 單元會擋住同時進行的 decode step。把尾段拆成 16 token 可以修掉，代價是 prefill 吞吐 −5～7%。
- **細節：** vpower repo 的 `pd/README.md`「階段 1：移植最終設計」。

### 同一套 llama.cpp PD 原封搬到 NVIDIA V100（2026-12-01）

- **為什麼做：** 檢驗上面「APU 上 prefill 慢一半是因為搶共用 DRAM 頻寬」的推論。V100 是獨立 GPU（HBM2 約 900 GB/s）。
- **機制：** decode 並行時 prefill 的慢化從 ×2.18 降到 ×1.43，但 decode 自己的慢化升到 ×2.2～2.9，總重疊收益反而比 APU 低（G 1.08～1.20 對 1.31～1.35）。所以頻寬歸因**沒有被證實**：干擾換了一邊承擔，沒有消失。V100 上剩下的干擾推論是兩條 stream 搶 SM，未用 trace 確認。
- **APU 特有：** 「帶 output 的 prefill 單元擋住 decode」和「KV 取出在並行時變慢」在 CUDA 上都不存在。

| 負載 | v1 goodput（tight 90%） | APU 對照 |
|--|--:|--:|
| (a) 2048/256 | −23% | −59% |
| (b) 512/512 | +51%（交叉點區間 +39～+59%） | +47% |
| (d) 80% 512＋20% 4096 | −5～−10%（刀口） | −48% |

- (b) 兩個平台都翻盤，主要來自 llama-server 的實作損失：PD 不壓實 decode id 時只剩約 +17%。所以 (b) 不能當作同卡 PD 本身的勝利。
- TBT 尾巴類在 (a)(d) 成立；(b) 不成立，因為 V100 上 PD 的 decode 在並行時本身就慢 2.6 倍。
- **細節：** vpower repo 的 `pd/README.md`「階段 2：移植到 V100（art）」。

## 結論

- **誰贏：** 比較都在同 job、同節點內做，數字是 tight 90% goodput，單位 req/s。
  - (c) 輸入 8192／輸出 256：同卡 PD 贏 colocate（mixed-chunk 4096）。
    - 最終組態是 4.12 對 4.01（+2.7%）。
    - 確認輪每點 1,000 個 request，當時還沒加 v3 和 overlap，是 +6.7%。
    - P99 TBT 約是 colocate 的一半。
  - (b) 512/512：PD −8.2%。
  - (a) 2048/256：PD −18.4%。之前兩輪結果不一致，同節點補測後確認是節點不同加上網格起點不同造成的，不是 overlap 退步。
  - 對 MuxWise 的公開實作（pdmux 加它的 SM 表）：+27%～+224%。
- **我們系統的組成：**
  - prefill CUDA graph：在分區 stream 上 capture，用獨立的 pool。
  - decode 端 overlap。
  - decode attention v3／v6：不補到 64 列；v6 依分區自動選用。
  - 修好三個 graph 並行陷阱，各自的 wiki 頁見下方。
- **能量與容量：** 同樣的到達率下，兩邊每個 request 的焦耳差 1～5%【已證】。過載時的容量：(a) PD −3.2%，(b) +0.5%【已證】。
- **所以差別在延遲怎麼分配【已證】：** PD 保護 decode，代價是 prefill 被拉長 ×1.65～2.0，所以 TTFT 先破。colocate 讓 decode 等 prefill，所以 TPOT 先破。
> [!superseded] 2026-11-24 被同一頁的下一段取代：原本的假說是「被兩個 phase 共用、綁住效能的是功耗」，依據是 microbench 裡 prefill 單獨約 680 W、並行時時脈掉 16%。在 serving 裡做時脈迴歸後，這個假說不成立。

- **serving 裡拉長 prefill 的不是功耗【已證】：**
  - 同一趟 run 裡，把 5,747 個 prefill 對 200 ms 取樣的時脈做迴歸。時脈只解釋 ×1.01～1.07，剩下的 ×1.63～1.87 隨 decode bs 增加而變大，來源是 decode 佔用的 SM 與記憶體頻寬。
  - SM 分開（40｜92）時，prefill 仍被拉長 ×1.23～1.32，時脈幾乎沒變，推論是 HBM／L2。
  - 功耗只在 microbench 那種兩邊都持續重負載的情境才是主因。serving 的 decode 只有 251～334 W，時脈中位數 1,860～1,965 MHz。
- **對老師問題的回答：** 在這組數據裡，功耗不是瓶頸，所以沒有證據支持 DVFS 比調 SM 有優勢。但調 SM 也不夠，因為 SM 分割不會分割記憶體系統。
- **decode kernel 的物理上限：** 見 [[h200-each-sm-can-ingest-only-about-158-gb-per-s-so-reading-hbm-at-80-percent-needs-at-least-24-sms-and-90-percent-needs-40]]。
  - 40 SM 時：attention v6 約 62% HBM，MoE 約 50～56%。
  - 只讀不算的上限：attention 約 72%，MoE up 接 down 約 81～83%。

## 試過沒成功的（重啟前先讀 repo 的 MEASURE／A0）

- **P5：** 多個 prefill 同時在途時會機率性 IMA，已暫停。
- **拉高 prefill 份額、依 SLO 切模式（P6）：** 都落在同一條 TTFT 換 TBT 的曲線上。P6 的 α=0 就等於 mixed，所以只能當保底。
- **NVML 功耗回饋：** 觸發從沒成立，等於**沒測到**。
- **kernel 端：** L2 prefetch、PDL（≤1%）、雙份權重排列、自寫 MoE GEMV、warp_specialize，都沒有勝過現行版。

## 相關

- [[a-cuda-graph-captured-on-an-ordinary-stream-ignores-the-green-context-sm-partition-when-replayed-into-it]]
- [[two-cuda-graphs-sharing-one-graph-memory-pool-crash-with-illegal-memory-access-when-replayed-concurrently-on-two-streams]]
- [[sglang-cuda-graph-runners-share-one-logits-output-buffer-so-running-prefill-and-decode-graphs-concurrently-corrupts-decode-sampling]]
- [[2026-11-23-sm-partitioning-does-not-isolate-power-and-a-shared-plus-borrowable-power-share-is-the-most-balanced-semantics-on-one-h200]]：在持續重負載時，功耗確實不受 SM 分割隔離。本頁的 serving 數據裡，主要的共用瓶頸是記憶體頻寬，不是功耗。
- 帳本：[[2026-11-23-vpower-ledger-every-job-from-m0-to-pd-m4-with-the-conclusions-that-were-later-corrected]] 的 H 節。
