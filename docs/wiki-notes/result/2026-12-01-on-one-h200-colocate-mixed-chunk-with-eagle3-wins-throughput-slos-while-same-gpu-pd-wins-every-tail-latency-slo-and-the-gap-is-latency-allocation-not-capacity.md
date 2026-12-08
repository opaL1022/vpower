---
id: 2026-12-01-on-one-h200-colocate-mixed-chunk-with-eagle3-wins-throughput-slos-while-same-gpu-pd-wins-every-tail-latency-slo-and-the-gap-is-latency-allocation-not-capacity
problem: vm-final-per-sm-dvfs
kind: result
aliases: [vpower-final-v3, same-gpu-pd-final-result, pd-prio-go-final]
tags: [vpower, h200, same-gpu-pd, sglang, goodput, slo, eagle3, chunked-prefill, pd-prio-go]
updated: 2026-12-01
confidence: medium
confidence_note: "一手來源是私有 repo opaL1022/vpower 的 pd/REPORT.md §0（FINAL v3，2026-11-29 定稿）與 pd/SCENARIOS.md；本頁數字都是 2026-12-01 從這些檔讀出再抄，未重跑。單一模型（Qwen3-30B-A3B-FP8）、單卡 H200、四臂同 job 同節點內互比；(a)(d) 重跑差 <0.2%，其餘多為 n=1。標【已證】＝repo 標為直接量到，【推論】＝repo 標為由數字推出。不同節點之間同一臂可差約 9%，禁止跨 job 比絕對值。"
---

# 同卡 PD 最終結果（FINAL v3）：吞吐類 SLO 由 colocate＋EAGLE3 贏，尾延遲類 SLO 由同卡 PD 全勝，差別在延遲怎麼分配、不在容量

> 取代關係：本頁的主表取代 [[2026-11-23-sm-partitioning-does-not-isolate-power-and-a-shared-plus-borrowable-power-share-is-the-most-balanced-semantics-on-one-h200]] 之後的「同卡 PD 主線」所有中間數字；repo `pd/REPORT.md` §1 的數字表（round K／851817）已被 §0 取代（`pd/REPORT.md §0` 的 `[!superseded]` 註記），§1 的機制與能量說明仍有效。舊頁不改。

## 0. 名詞（先定義）

| 名稱 | 意思 |
|---|---|
| mixed4096 | 不分離的 baseline：SGLang `--chunked-prefill-size 4096 --enable-mixed-chunk`（prefill 切 4096 token 與 decode 混批次）。`pd/REPORT.md §2` 稱它是最強 baseline（SGLang 0.5.19，max-running 256、page 256，MoE config 在本機 tune 過），colocate 臂也套用我們的 decode attention v3 以求公平 |
| pd_prio_go | 同一個 process、**整卡不切 SM**，prefill 與 decode 各自一條 stream，decode 是高優先權 stream 的卡內分離（`pd/PORT_SPEC.md §1.2`：`VP_PDMUX_PRIO` 不切 SM）；末尾 `go` 表示含 decode 端 overlap |
| pdspread40 | 對照用：decode 固定 40 SM、prefill 拿剩下的 92 SM（`pd/REPORT.md §1、§10`） |
| +EAGLE3 | 投機解碼，兩邊都能開；`pd_prio_go+EAGLE3` 是修好 cross-stream 競態後的版本 |
| 負載 | (a) 輸入 2048／輸出 256；(b) 512／512；(c) 8192／256；(d) 80% 512 ＋ 20% 8192（輸出 256）。真實文本，每個 rate 點用互不重疊的 prompt 段 |
| 到達過程 | open loop。Poisson；另有 gamma CV4（爆發）（`pd/SCENARIOS.md` 設定節） |
| v1 tight | TTFT ≤ 7.5×TTFT_solo 且 TPOT ≤ 7.5×T_iter；goodput＝達成率 ≥90%（或 99%）的最大 rate（req/s） |
| Sarathi P99 TBT ≤ m·T_iter | 全體 TBT 的 P99 ≤ m 倍 solo decode 一步，且排隊中位數 <2 s；值＝通過的最大 rate |
| deadline k | 第 i 個 token 的截止＝7.5×TTFT_solo＋(i−1)·k·T_iter，≥95% 的 token 準時才算數 |
| joint | TTFT tight 且整點 P99 TBT ≤ 5·T_iter |

模型 Qwen3-30B-A3B-Instruct-2507-FP8，SGLang 0.5.19，單張 H200。每個負載一個 4 卡 job、四臂同 job 同節點（`pd/REPORT.md §0`、`pd/SCENARIOS.md` FINAL v3 節）。

## 1. 最終表（`pd/REPORT.md §0`；原始 `results/a0/final_summary.md`）

job：(a) 883011、(b) 866941、(c) 866942、(d) 883051。PD 臂是 pyhook41（延後釋放、新的等待方式、依最近 5 秒是否同時有短與長 prompt 才切 4,096 chunk、短 prompt 優先）。% 相對同 job 的 mixed4096，正值較好。

> [!superseded] 2026-12-01 晚，nano4 同 job 稠密網格重跑（E3）：下表 **@99% 欄的 (c) pd_prio_go +44.0% 與 (d) +317% 沒有重現**，改為 (c) −10.6%、(d) +28.2%（單次量測）。(c) 的 +44% 來自 FINAL 的 mixed4096 網格在 1.75 到 3.5 req/s 之間沒有點；(d) 的 +317% 來自 mixed4096 達成率壓在 0.99 門檻上。@90% 欄的方向與量級重現（PD 對 mixed：(a) −15.5%、(b) −14.4%、(c) +2.8%、(d) −9.9%）。表格保留原值作稽核軌跡，見 [[2026-12-01-same-job-rerun-confirms-muxwise-loses-all-four-workloads-the-at-99-percent-pd-wins-in-c-and-d-were-grid-and-threshold-artifacts-and-eager-prefill-leaves-the-moe-gpu-idle-two-thirds-of-the-time]]。

| 負載 | 臂 | v1 @90% req/s | good tok/s | @90% | @99% |
|--|--|--:|--:|--:|--:|
| (a) 2048/256 | mixed4096 | 15.49 | 3,965 | 基準 | 基準 |
| | mixed4096+EAGLE3 | 18.47 | 4,728 | +19.2% | +19.7% |
| | pd_prio_go | 12.88 | 3,297 | −16.8% | −28.7% |
| | pd_prio_go+EAGLE3 | 14.17 | 3,628 | −8.5% | −42.4% |
| (b) 512/512 | mixed4096 | 24.43 | 12,508 | 基準 | 基準 |
| | mixed4096+EAGLE3 | 29.98 | 15,350 | +22.7% | +17.0% |
| | pd_prio_go | 20.87 | 10,685 | −14.6% | −29.8% |
| | pd_prio_go+EAGLE3 | 19.95 | 10,214 | −18.3% | −34.8% |
| (c) 8192/256 | mixed4096 | 3.34 | 855 | 基準 | 基準 |
| | mixed4096+EAGLE3 | 4.07 | 1,042 | +21.9% | +34.6% |
| | pd_prio_go | 3.57 | 914 | +6.9% | +44.0% |
| | pd_prio_go+EAGLE3 | 4.04 | 1,034 | +21.0% | +44.0% |
| (d) 80% 512＋20% 8192 | mixed4096 | 8.31 | 2,127 | 基準 | 基準 |
| | mixed4096+EAGLE3 | 8.24 | 2,109 | −0.8% | +0.0% |
| | pd_prio_go | 7.85 | 2,010 | −5.5% | +317%（門檻效應） |
| | pd_prio_go+EAGLE3 | 7.69 | 1,969 | −7.5% | +300%（門檻效應） |

各 SLO 家族的勝者（同 job 四臂；% 是勝者對第二名；`pd/REPORT.md §0`）：

> [!superseded] 2026-12-01 晚 E3：下表「v1 @99%」列的 (c)「PD 兩臂，比 mixed +44%」沒有重現（稠密網格下 PD −10.6%），(d)「pd_prio_go」仍是 PD 較好但只 +28.2%。其餘列不受影響。

| SLO 家族 | (a) | (b) | (c) | (d) |
|--|--|--|--|--|
| v1 @90% | mixed+E3 +19% | mixed+E3 +23% | 平手（mixed+E3 對 PD+E3 +0.7%） | 平手（mixed 對 mixed+E3 +0.8%） |
| v1 @99% | mixed+E3 +20% | mixed+E3 +17% | PD 兩臂，比 mixed +44% | pd_prio_go |
| joint @90%／@99% | pd_prio_go +57%／+60% | pd_prio_go +52%／+55% | pd_prio_go +95%／+98% | pd_prio_go +48%／+198% |
| Sarathi ≤5·T_iter | pd_prio_go +46% | pd_prio_go +39% | pd_prio_go +84% | pd_prio_go +40% |
| deadline k=3 @90% | PD+E3 +17% | PD+E3 +5% | PD+E3 +14% | PD+E3 +26% |

- **吞吐（v1）**：colocate＋EAGLE3 在 (a)(b) 最強；(c) 與 PD+EAGLE3 打平；不開 spec 時 PD 只在 (c) 贏 colocate（+6.9%）。
- **尾延遲與 deadline 類**：同卡 PD 在四種負載全勝（joint、Sarathi ≤5 由 pd_prio_go，deadline k=3 由 PD+EAGLE3）。
- **門檻效應警語**：
  - joint 與 Sarathi 是「整點」判定：該 rate 點全體 TBT 的 P99 一超過 m·T_iter，達成率整點變 0，所以倍數大不代表分布差距大（`pd/SCENARIOS.md` 開頭）。例：(c) 原生 PD＋MPS 對 pd_prio_go 曾是 1.76 對 1.07，重跑變 1.05 對 1.07，逐 request P99 TBT 中位數只差約 1 ms。
  - （12-01 晚補）E3 重跑後 (d) v1 @99% 是 PD +28.2%，確認是門檻效應；(c) v1 @99% 的 +44% 是網格稀疏造成的，也不要引用。
  - (d) v1 @99% 的 +300% 要打折：mixed4096 在 1～3 req/s 的達成率都約 0.99、剛好壓在門檻；PD 在 ≤4 req/s 穩穩過 99%。真正的差距是「PD 穩過、colocate 貼著門檻」，倍數是門檻效應。
- 重現性：(a) mixed4096 15.49（FINAL v2 15.47）、pd_prio_go 12.88（12.87）；(d) mixed4096 8.31（8.31），跨 job、跨節點差 <0.2%（`pd/SCENARIOS.md` FINAL v3）。

## 2. 機制：容量與能量相同，差在延遲怎麼分配；prefill 被拉長來自 SM 與 HBM，不是功耗

（`pd/REPORT.md §1`、`§5`、`§10`）

- **容量與能量幾乎相同【已證】**：過載 rate 的 output tok/s，(a) PD −3.2%、(b) +0.5%；同 rate 每 request 焦耳差 1～5%（`pd/ENERGY_MODEL.md` 經 `pd/REPORT.md` 引用，本頁未讀 ENERGY_MODEL 原檔）。
- **延遲怎麼分配【已證】**：PD 讓 decode 受保護，prefill 被拉長 ×1.65～2.0，TTFT 吃虧；colocate 讓 decode 等 prefill，TPOT／TBT 吃虧。哪條 SLO 先破決定勝負：(a) 16 req/s 時 PD 違反 TTFT 37.6%、mixed 0%；(c) 4.5 req/s 時 mixed 違反 TPOT 38%、PD 16%（`pd/REPORT.md §1`，屬舊輪數字，用於說明機制）。
- **prefill 被拉長不是功耗【已證】**：同一趟 run 把 5,747 個 prefill 對 200 ms 取樣的 SM 時脈做迴歸，時脈只解釋 ×1.01～1.07，剩下的 ×1.63～1.87 隨 decode batch size 增加。serving 的 decode 只有 251～334 W，忙碌時時脈中位數仍在 1,860～1,965 MHz；「功耗是主因」只在 microbench（decode 為連續 bf16 GEMM，453 W）成立。
- **SM 分開也沒用**：pdspread40（SM 已分開）prefill 仍被拉長 ×1.23～1.32，時脈只解釋 ×1.00～1.02，【推論】剩下是 HBM／L2（舊資料，旁證）。nsys（`pd/REPORT.md §10`）：pd_prio 的 prefill kernel 不與 decode 重疊時與單獨跑相同（181.9 對 186.2 µs），完全重疊時慢 1.5～1.8 倍；pdspread40 的 MoE GEMM 並行時只多 7～9%，代價主要是 prefill 只剩 92 SM（×1.38）。
- **兩 phase 並行的物理上限【已證】**（graph harness）：兩邊各慢約 30%，並行只比整卡輪流快約 5.5%（上限 1.37 倍）；限制 SM 或軟體限速只是在 decode TPOT 與 prefill 產量間移動，不增加總工作量。decode 只用 40 SM 功耗少 10～14%、每 token 焦耳多約 40%。每 SM 讀入上限約 158 GB/s；40 SM 實際可達約 98 GB/s／SM（85% HBM，以後來的 issuer bench 為準，早期 X3 的 90% 與它不一致、差在哪沒查）（`pd/REPORT.md §5`）。

### 對老師兩個問題的回答

1. 「通常調 SM 分配就好，調頻的優勢在哪」（`pd/REPORT.md §1`）：這組 serving 數據裡**功耗不是瓶頸**，我們沒有證據支持 DVFS 比調 SM 有優勢；但**調 SM 也不夠**，SM 分開後 prefill 仍被 decode 透過 HBM／L2 拉長 ×1.23～1.32，SM 分割不會分割記憶體系統。功耗只有兩邊都是持續重負載（microbench 情境）才會變主因。
2. 「模擬要證明有意義」：模擬器線的結果見 [[2026-11-23-the-per-sm-dvfs-simulator-failed-all-three-preregistered-gates-and-its-exploratory-step-4-shows-independent-clocks-gain-a-median-of-zero-over-shared-clock-dvfs]]（三輪閘門未過、中位數增益 0），已被同卡 PD 取代。

## 3. 系統組成（pd_prio_go_v3；`pd/REPORT.md §3`）

| 改動 | 解決什麼 | 效果【已證】 |
|--|--|--|
| prefill CUDA graph：在分區 stream 上 capture，獨立 graph pool | 上游 pdmux 的 prefill 走 eager，每次約 82 ms CPU | solo TTFT 96.5 → 44.7 ms；(b) 從過不了門檻變成約 21 req/s |
| decode 端 overlap（沿用 SGLang overlap） | decode 步之間 GPU 空 0.68 ms＋forward 多 0.26 ms | solo TPOT 4.51 → 3.63 ms（mixed 3.60） |
| decode attention v3（Triton，不補到 64 列，TMA） | FA3 在 GQA 8 時補到 64 列，算力浪費 8 倍 | 40 SM 217 → 159 µs，整卡 119 → 106 µs；serving (a) +8% |
| v6（自寫 CUDA，mma N=8）＋依分區自動選 kernel | 小分區時 v3 仍不夠快 | 40 SM 約 141 µs（約 62% HBM）；pdspread40 (a) +4.7% |
| 修三個並行陷阱（§4） | 兩個 graph 並行時崩潰或輸出錯 token | 輸出一致率回到與重跑相同 |

最終 PD 版另含：延後釋放、prefill 只等它依賴的配置更新（pyhook37 `fence4`）、依最近 5 秒長短混合才切 4,096 chunk＋短 prompt 優先（pyhook41）（`pd/SCENARIOS.md` FINAL v3；`pd/MEASURE.md` 的 pyhook37～41 各節，本頁未逐節核對）。

## 4. 為讓兩個 graph 並行而踩到並修掉的陷阱（`pd/REPORT.md §6`）

1. 一般 stream capture 的 CUDA graph，replay 到 green context 時不受 SM 分區限制。
2. 兩個 graph 共用 graph memory pool，並行 replay 出現 illegal memory access。
3. SGLang 所有 graph runner 共用同一塊 logits buffer，prefill 會把 logit 寫進 decode 要取樣的列。
4. （另在 mini 查到）llama.cpp：序列 id 不連續時 decode 一步成本按段數倍增，見 [[2026-12-01-ported-to-llama-cpp-on-an-amd-apu-same-gpu-pd-wins-decode-heavy-and-p99-tbt-but-loses-prefill-heavy-goodput-by-half-because-decode-steals-shared-dram-bandwidth]]。

## 5. 試過但沒成功的（`pd/REPORT.md §7`）

- **P5（多個 prefill 同時在途）**：機率性 IMA，暫停；重啟條件＝每設定重複 ≥3 次並對每個寫入點用 event 二分。
- **拉高 prefill 份額**（優先權、decode 讓出、依佇列觸發）：只在一條 TTFT 換 TBT 的曲線上移動。
- **P6 依 SLO 切模式**：α=0 等於 mixed4096（保底成立）；α>0 兩頭都拿不到，P99 TBT 被偶發的 mixed 步決定。
- **功耗回饋（NVML、650 W）：未測到，不是負結果**。原因是 pyhook17～21 的 bug（「prefill 在途」旗標在 CPU 送出時就設上，不是等 GPU 做完）；pyhook22 已改 GPU event，但功耗回饋沒重跑。（SCENARIOS 結論 9 另有 857910 單卡 C5：觸發有效、讓出 707 步，(a) 13 req/s 時 TTFT p50 174→128 ms、P99 TBT 28.4→46.9 ms，落在「decode 讓出」的取捨曲線上，時脈對照未拆。）
- **kernel 端**：fused_moe config、warp_specialize、自寫 GEMV、雙份權重排列、L2 prefetch、PDL（≤1%）、v6 尾段修正／深環／暫存器落地，都沒勝過現行版。
- **零頭配比（多卡 PD 的小數 P:D）**：現有條件下切分卡只抵約 0.85 張整卡，與零頭卡改跑 colocate 同級（repo `docs/fractional-pd-ratio-estimate.md`，本頁未讀原檔）。
- **pd_dyn**（每顆 SM 同一時間只屬一個 phase）：v1 TTFT p50 187～284 ms 比 pd_prio_go 的 160 ms 差；上限 microbench（換手成本當 0）獨佔分區的 prefill 只比共用快 −2%～+9%，沒到 15% 門檻，不做 v2。限制：該 harness 頂到約 695 W（約 1,700 MHz），serving 時多半沒頂到，上限能否推到 serving 未驗證（`pd/REPORT.md §11`）。
- **GIL**：(a) 13 req/s 下 prefill worker 約 48% 時間在等 GIL【已證】；graph bucket 加密使未走 graph 的 prefill 從 18% 降到 6%，TTFT p50 −7%，已是所有 PD 臂預設；調短交接間隔無效；不改獨立 process（空檔上限約 7 個百分點）。
- A4／A5 見 [[2026-12-01-a4-tma-multicast-weight-tile-sharing-saves-dram-bytes-only-when-decode-is-held-to-prefill-pace-so-it-equals-mixed-batching-and-a4-and-a5b-are-closed]]。

## 6. 11-30 附屬各節（全部改用最終 PD 版重跑；`pd/REPORT.md §0` 末、`pd/SCENARIOS.md` FINAL v3 附屬各節）

job：gamma (a) 885336、gamma (d) 885315；ngram (a)(b) 885416、ngram (c) 885351；overlap (c) 885371；原生 PD (a) 885393、(c) 885394（撞到時間上限，缺的 MPS50 臂 2.25／3 req/s 由單卡 885482 在另一節點補）。

- **gamma（CV4 爆發）**：
  - (d) 翻盤：PD 在每個 rate 的 v1 達成率都比 colocate 高 9～24 個百分點（fence2 版是略輸）。四臂連 0.25 req/s 都沒到 90%，所以改看達成率：0.25／0.5／1／2 req/s，mixed4096 為 0.77／0.75／0.67／0.59，pd_prio_go 為 0.88／0.88／0.91／0.68。低段每點只有 120 個 request，0.88 對 0.91 算雜訊。
  - (a) 與以前相同：v1 是 colocate 贏（mixed4096 2.56 對 PD 1.24，−52%）；TBT 類家族 PD 贏（joint 1.07 對 <0.5；Sarathi ≤5 1.50 對 <0.5）。
- **原生 SGLang PD 單卡版**（P、D 兩個 process 放同一卡，nixl KV 傳輸，時間切片或使用者 MPS 50%）：
  - v1 比 colocate 低 45～59%（(a)：mixed 15.51、PD 12.76、MPS50 8.08、timeslice 6.32）。
  - (a) 的 joint／Sarathi 由我們的 PD 贏（+3%／+6%）。
  - (c) 的 joint／Sarathi 這次由原生 PD＋MPS50 贏（1.76 對 1.07；2.00 對 1.38），但這是門檻效應：11-26 re-check 是平手（1.05 對 1.07）；逐 token 計 TBT 時是 pd_prio_go 贏（joint 1.88 對 1.76）。判為「勝負不穩定」，不當原生 PD 的優勢。
  - 記憶體代價：兩個 process 各放一份權重（29.2 GB × 2），D 的 KV 是 61 萬 token、colocate 是 89.5 萬（68%）（`pd/SCENARIOS.md` 結論 10，屬 round C 設定）。
- **ngram**：沒有低段網格，TBT 家族判不出，只當旁證；EAGLE3 在 (a)(b)(c) 都比 ngram 好。(a) chunk+ngram 15.17（對 chunk4096 +6.3%）、(c) chunk+ngram 4.12（+34%）。另：ngram 語料會跨 rate 點洩漏（同 server 內重複 prompt），舊輪 ngram 數字作廢，這輪已用不重疊 prompt 重跑（`pd/SCENARIOS.md` 結論 6；commit `0d317e7` 訊息）。
- **overlap**：(c) v1 平手（有 overlap 3.49、沒有 3.45，+1.2%），都比 mixed 高約 4～5%；overlap 讓 TPOT 變低、TTFT 變高，在 v1 抵消（`pd/REPORT.md §4` 的 851817 補表：TPOT 13.5 對 16.0 ms、TTFT 145 對 123 ms）。

## 7. 限制（`pd/REPORT.md §8`）

- 只有單一模型（30B-A3B）完整；8B 只跑了 baseline。
- (c) 的每點 request 數多數輪次只有 300，只有確認輪是 1,000。
- 不同節點間差異可達約 9%（同一 mixed4096 17.19 對 15.77），所以只在同 job 同節點內比。
- 功耗取樣每秒 1 次，會把封頂尖峰平均掉。
- 拆功耗與 HBM 時，假設 prefill 時間與時脈成反比。
- 不同 request 數的輪次之間不能直接比絕對值（排隊來不及累積使達成率偏高；`pd/SCENARIOS.md` 設定節）。

## 8. 建議的後續（`pd/REPORT.md §9`，repo 作者列的，不是已排的工作）

1. 修好功耗回饋觸發（改用瞬時功耗或時脈當訊號）後驗證。
2. MoE decode 改 DeepGEMM／CUTLASS 類 grouped GEMM（差距在計算與排程端）。
3. 換一個 prefill 不會自己撞功耗上限的模型或 GPU，驗證持續重負載下功耗何時取代頻寬成為共用瓶頸。
4. 頻寬分配：SM 分開後 prefill 仍被 HBM／L2 拉長 ×1.23～1.32，是下一個要分配的共用資源。

repo 另有 `docs/per-phase-tuning-novelty.md`（2026-11-23，只做文獻與公開程式碼搜尋，沒跑實驗）：對「逐 phase 分開調」九項各給新意與 H200 可行性。其中新意評為「高」的是 spec 解碼參數＋同卡 PD、軟體切記憶體頻寬／L2、單卡分開功耗預算（但後者註明使用者自己的分 SM 調頻模擬是負結果，風險高）；attention backend 分開已被 SGLang 自己做掉（新意低）。細節以原檔為準，本頁只讀了表。
