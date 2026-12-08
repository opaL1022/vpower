---
id: 2026-12-01-ported-to-llama-cpp-on-an-amd-apu-same-gpu-pd-wins-decode-heavy-and-p99-tbt-but-loses-prefill-heavy-goodput-by-half-because-decode-steals-shared-dram-bandwidth
problem: vm-final-per-sm-dvfs
kind: result
aliases: [vpower-stage1-llamacpp, pdserver, mini-port, vpower-stage2-v100]
tags: [vpower, llama-cpp, amd-apu, gfx1151, same-gpu-pd, pdserver, v100, cross-platform]
updated: 2026-12-01
confidence: medium
confidence_note: "一手來源是私有 repo opaL1022/vpower 的 pd/README.md「階段 1」與 pd/PD_PARAMS_s2.md，2026-12-01 讀取後抄寫。單一模型 Qwen2.5-3B Q8_0；主表 2 次重複（差 ≤2%）；不壓實消融只有 rep1。機制原因多為推論，頁內標明。階段 2（V100）只有凍結參數與原始資料，沒有計分結論。"
---

# 把同卡 PD 移植到 llama.cpp（AMD APU）：decode 重與 P99 TBT 容量 PD 贏，prefill 重的 goodput 輸一半，因為 decode 搶走共用的 DRAM 頻寬

最終 H200 結果見 [[2026-12-01-on-one-h200-colocate-mixed-chunk-with-eagle3-wins-throughput-slos-while-same-gpu-pd-wins-every-tail-latency-slo-and-the-gap-is-latency-allocation-not-capacity]]。階段 0（mini 上 llama-server 最強 baseline、上限參考）見 [[2026-11-23-same-gpu-pd-scoreboard-v1-is-frozen-and-the-architecture-plan-runs-a0-to-a5-with-dsm-and-tma-last]] 與 repo `pd/README.md` 前半。

平台：mini（AMD Ryzen AI MAX+ 395／Radeon 8060S，gfx1151，LPDDR5X 共用約 200 GB/s），模型 Qwen2.5-3B Q8_0（權重約 3.3 GB）。計分：SCOREBOARD v1，凍結未改；同機、同一天、auto 時脈；每點 300 request、計分 240。

## 1. 設計（`pd/README.md` 階段 1「設計」）

獨立 C++ 程式 `pdserver.cpp`（約 700 行，連結 libllama），不改 llama-server：它的 `update_slots` 是一個 context、一個迴圈、每輪把所有 slot 塞同一個 batch，同卡 PD 需要兩個 context、兩條執行緒各自排程，等於重寫核心迴圈。

| 項目 | H200（pyhook41） | mini（pdserver） |
|--|--|--|
| 執行體 | 同 process，兩條 stream | 1 個 process、1 份權重、2 個 llama_context、2 條執行緒（prefill／decode），各自 HIP stream；`GPU_MAX_HW_QUEUES=16` |
| decode 不等 prefill | stream priority | **HIP stream priority 在 gfx1151 無效（階段 0 機制前提 1）** ⇒ 改用 prefill **送出量控制**：每次 llama_decode 最多 `--pu 256` 個 prompt token、送完 synchronize；帶 output 的最後一段另拆成 16 token（`--tail 16`） |
| 自適應 chunk＋SJF | 5 s 視窗、4,096 chunk | 長度 ×0.5、時間 ×16：80 s 視窗、2,048 chunk、aging 8 s（依據 `PD_PARAMS.md` 第 2 節） |
| KV 交接 | 同 GPU | `llama_state_seq_get_data`（ctxP→host）→ `set_data` 進 ctxD |
| decode 批次 | — | ctxD 的活躍序列 id 保持連續：結束一條就用 `llama_memory_seq_cp` 把最大 id 搬進洞（**id 壓實**） |

參數在任何計分量測之前凍結（`PD_PARAMS.md` v1.1，sha256 在 `PD_PARAMS.sha256`，commit `a190aa6`）。凍結值：pu 256、tail 16。偏離與已知問題（`pd/README.md` 階段 1）：原規則沒有任何 pu 能滿足門檻，因此加 `--tail 16` 並記為 v1.1；pu=512 在 B20 一次重複 p99＝87.43 ms 超過 87 ms 門檻 0.4 ms；(d) 長輸入依比例換算為 4,096；計分開始後 pdserver 改過三處（SO_REUSEADDR 等），不影響排程與計算。

## 2. 結果（SCOREBOARD v1；兩次重複差 ≤2%；% 是 PD 對同一指標最強 llama-server baseline，正值＝PD 較好；`pd/README.md` 階段 1 摘要與主表）

| 負載 | goodput v1 tight @90%（rep1／rep2） | P99 TBT 容量 m=5 | P99 TBT 容量 m=25 |
|--|--|--|--|
| (a) 2048/256 | baseline `np16 -b 2048 -ub 2048` 0.348／0.354；PD 0.141／0.144；**−59.4%／−59.4%** | 只有 PD 可達（0.18 req/s） | −42%（對 TBT 最強的 np8） |
| (b) 512/512 | baseline `np32 -b 512 -ub 512` 0.553／0.553；PD 0.814／0.816；**+47.2%／+47.4%** | 只有 PD 可達（0.64，刀口值） | +69.7%／+69.4% |
| (d) 80% 512＋20% 4096／256 | baseline `np16 -b 2048 -ub 2048` 0.390／0.388；PD 0.202／0.202；**−48.1%／−47.8%** | 只有 PD 可達（0.40） | +4.2%／+14.0%（baseline 兩次差 9%，且 baseline 沒篩 np8，是下界；記「無法區分到小幅領先」） |

- v1 @99% 三種負載兩邊都不可達。
- (b) m=5：PD 在 0.65 req/s 的 P99 TBT＝86.9 ms，門檻 85 ms，交叉點落在 0.5 與 0.65 之間，是刀口值。
- 容量被哪個條件綁住：PD 的 P99 TBT 在所有 rate 都只有 27–96 ms，所以 (a)(d) 的容量其實被「排隊中位數 <2 s」綁住；兩種 server 的 `prompt_ms` 定義不同，所以「(a) m=25 對 np8 −42%」的幅度受定義影響，「m=5 只有 PD 可達」不受影響。
- 過載吞吐（最大 output tok/s）：(a) baseline 122–123、PD 69（−44%）；(b) 366 對 448（+22%）；(d) 174 對 145（−17%）。
- integrity：65 個計分 run 的 err／中途 0 長度 chunk／cache 命中／輸出不足全為 0；`pdguard.sh` 0 次觸發；server log 的 decode step >200 ms 為 0 次。
- 正確性（greedy、禁用清單同 harness）：prefill 分段相同時，PD 與 llama-server 逐 token 相同（16／16，兩種分段）；凍結組態因多拆一個 16-token 尾段，(b) 12／16、(a) 6／8 相同，與 llama-server 自己換 ub 的差異同量級（14／16、7／8）。

## 3. 機制（microbench `pdserver --bench`，皆 2 次重複）

- **A（新發現）帶 output 的 prefill 單元會擋住 decode**：(b) 型 B=16、ctx 512，pu=256 時 decode 並行 p99／max＝197／198 ms（約每個 prompt 一次）；pu=512 時 346 ms（×13.7）；prompt 最後一個 token 不要 logits 時 44 ms；`--tail 16` 時 44.8 ms；SDMA 關掉無效。B=8 幾乎不發生、B≥16 每次發生。根本原因未查明（推論：兩個 context 的輸出複製或同步在 runtime 內被串在一起）。這很可能就是階段 0 的「偶發約 310 ms 停頓」。
- **C 只要有 decode 在跑，prefill 就慢一半**（pu=256、tail16、ctx 2048、prefill 2048；量到的）：decode B＝1／2／4／8／16 時 prefill 變慢 ×2.18／2.08／2.02／1.96／1.51（單獨約 1,420 tok/s，並行 656／686／701／718／932）。【推論】decode 一步不論 batch 多小都要讀 3.3 GB 權重（B=1 也要 17 ms ≈ 3.3 GB／200 GB/s），與 prefill 共用約 200 GB/s；llama-server 的時間多工把 decode token 塞進 prefill batch，權重只讀一次。B=16 的 ×1.51 比 B=8 小，原因未查。
- **(b) 的 +47% 拆解**（消融 `--no-compact`，**只跑 rep1 的 0.65／0.8 req/s**）：不壓實 id 時 goodput 0.659（+19.1%）、m=25 容量 0.721（+31.3%）；壓實後 0.814（+47.2%）、0.931（+69.7%）。0.8 req/s 的達標率：baseline 0.22、不壓實 0.38、壓實 0.95。⇒ 約 19 個百分點來自「prefill 與 decode 分開同時跑」，約 28 個百分點來自 decode context 的序列 id 壓實；後者是 llama-server 序列 id 不連續時 decode 一步按段數倍增的實作損失（階段 0 追加 A），llama-server 改 slot 管理也拿得到。
  > [!superseded] 2026-12-01 晚 rep2 完成，下一行作廢：rep1 0.659（+19.1%），rep2 0.671（+21.3%），baseline 0.553（11-30 兩次）；兩次差 0.012 req/s（約 1.8%），主要來自接近飽和的 0.8 點；0.65 點兩次達標率都 ≥0.9，下界 +17.5%。同日漂移對照（baseline 0.65：今天 0.758、11-30 0.742，吞吐與 P99 TBT 幾乎相同）看不到漂移。報告寫「約 +17.5%～+21%」。原始輸出與 RESULTS.md 在使用者本機工作區，未進 vPower repo。
  - **第二次重複（rep2）12-01 進行中**（主 session 告知；`pd/README.md` 目前仍只有 rep1），完成前此消融只算單次。
- **(d) 關自適應 chunk＋SJF 消融**（`--no-adaptive`，rep1 的 0.2／0.3，看過主結果後追加，事後分析）：短 prompt 達標率 0.82→0.88（0.2 req/s）、0.64→0.68（0.3）；整體只多 3–5 個百分點；短 prompt TTFT p90 5.43→2.87 s（0.2 req/s），代價是長 prompt TTFT 變長。

## 4. 和 H200 結論的對照（`pd/README.md`「和 H200 結論的對照」）

| H200 結論 | mini 結果 | 成立？ | 原因（量到的／推論） |
|--|--|--|--|
| 不加 spec 時 v1：(a) PD −16.8%、(b) −14.6%、(d) −5.5%（colocate 贏） | (a) −59%、(b) **+47%**、(d) −48% | (a)(d) 方向成立、幅度大很多；(b) **翻盤** | (a)(d)：機制 C，再加 KV get 並行時約 160 ms／prompt、pu=256、tail 的成本。(b)：baseline 有 SGLang mixed-chunk 沒有的損失（id 不連續、每個 512 chunk 讓 decode 停約 400 ms）；(b) prefill 只佔小部分，頻寬稅小（推論） |
| TBT 尾巴類（Sarathi ≤5·T_iter）PD 四種負載全勝 | m=5 三種負載只有 PD 可達；m=25 (b) +70%、(d) +4～14%、(a) −42% | **成立** | 送出量控制把 decode 一步上限壓在 P99 TBT 約 31–95 ms，baseline 的 TBT 尾巴＝一整個 `-b` chunk（400–1,300 ms） |
| (d) @99% PD 贏（門檻效應） | 兩者都不可達 | 判不出 | 兩臂在最低 rate 都沒到 99% |
| 切 chunk＋短 prompt 優先救回 (d) 短 prompt（H200 實驗 B：v1 +43%） | 方向成立、幅度小很多 | 方向成立 | 一個 2,048 chunk 並行下約 3 s，已超過短 prompt 門檻 2.48 s；H200 的 4,096 chunk 並行約 120–150 ms，仍在 150 ms 門檻內（推論） |
| 容量與能量幾乎相同，只差延遲分配 | 過載吞吐 (a) −44%、(b) +22%、(d) −17% | **不成立** | mini 上兩種排法的總量不同：PD 讓 decode 另外讀權重；(b) 則是 baseline 自己的 decode 低效被拿掉 |
| 拉長 prefill 的是 decode 搶 SM 與頻寬、不是功耗 | B=1 的 decode 就讓 prefill ×2.18 | **成立且更強** | APU 共用 LPDDR5X |
| decode 用 stream priority 保護 | priority 無效，改送出量控制 | 換手段後成立 | 新機制 A（tail 拆開才乾淨） |

## 5. 未解問題（`pd/README.md`「未解問題」）

1. 機制 A 的根本原因（需 rocprofv3 的 HIP API＋kernel trace；階段 0 經驗是 profiler 下這類現象會消失）。
2. KV get 在並行時慢約 8 倍（2,048 token：約 20 ms → 約 160 ms），推論是逐 tensor 同步複製被 decode kernel 插隊。
3. 沒有「壓實過的 llama-server」對照，(b) 的 +47% 無法完全歸因。
4. pu＝256 是事先規則選的，(a) 型 prefill 並行吞吐比 512 低約 20%；pu 512 沒量計分。
5. (d) 的 chunk 換算用 solo 時間，沒算並行的 ×2.2。
6. decode 抽頻寬的設計層解法（prefill 積壓時暫停或合併 decode step）沒做。
7. serving 時 prefill 比 microbench 慢約 14%（(a) 約 563 對 656–686 tok/s），來源未查。
8. 只有 Qwen2.5-3B；7B／Llama-1B、(c) 沒做。

## 6. 階段 2：V100（art；進行中，**沒有計分結論**）

- 目的：「原封搬」，設計與規則照 v1.1，只有「由平台量測導出的數值」在 V100 重新導出；負載 (a)(b)(d) 與 APU 相同（`pd/PD_PARAMS_s2.md §0`）。硬體 V100-PCIE-32GB（使用者轉述）。
- 凍結值（2026-12-01 07:10，在任何計分與正確性量測之前，`pd/PD_PARAMS_s2.md §5`）：`--pu 256 --tail 16 --gate 0 --budget 0 --window 20 --aging 2`。
  - baseline 選法照階段 0：(a) goodput 最強 `np16 -b 2048 -ub 2048`、(b) `np32 -b 1024 -ub 1024`、(d) `np32 -b 2048 -ub 2048`。
  - solo：(a) T_iter 7.06 ms、TTFT_solo(2048) 240.7 ms；(b) TTFT_solo(512) 77.0 ms；(d) TTFT_solo(4096) 490.3 ms。門檻 5·T_iter＝35.3 ms。
  - 沒有任何 pu 能讓 decode 並行 p99 ≤35.3 ms（最低約 51.4 ms，V100 是 decode 並行時普遍 ×2.2–2.9）；budget 掃描未勝過 budget 0（三次重複最大 p99：budget 0 為 51.77，其餘 51.88／52.14）。
  - 時間比例 τ＝76.2／20.2＝3.77 取 4.0；(d) TTFT_solo(4096)／(7.5·TTFT_solo(512))＝0.86（APU 1.03、H200 0.98）。
- 狀態：repo 最新 commit（`39fed53`，12-01）只有 grid rep1 的原始資料，README 沒有階段 2 結果；所有結論**未取得**。
