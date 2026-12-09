# 同卡 PD 分離：收斂報告（H200，Qwen3-30B-A3B FP8，2026-11-24；最終結果 2026-11-29）

- 依據：`pd/A0.md`（serving）、`pd/MEASURE.md`（microbench 與機制）、`pd/ENERGY_MODEL.md`（能量）、`pd/PORT_SPEC.md`（既有系統）、`pd/ARCH_PLAN.md`（決策紀錄）。本頁只做彙整，數字以原頁為準。
- 標記：【已證】＝直接量到；【推論】＝由量到的數字推出、沒有獨立驗證。
- 單位：goodput 指 tight SLO（7.5×solo 的 TTFT 與 per-request TPOT）下 90% 達標的最大 rate，單位 req/s。比較都在同一個 job、同一個節點內做。

## 0. 最終結果（2026-11-29，FINAL v3；取代第 1 節的數字表）

- 依據：`pd/SCENARIOS.md` 的「FINAL v3」節、`results/a0/final_summary.md`。
- 設定：真實文本，每個 rate 用不重疊的 prompt 段。每個負載一個 4 卡 job，四臂同 job 同節點。PD 臂是 pyhook41（延後釋放、新等待方式、依最近 5 秒長短混合才切 4,096 chunk＋短 prompt 優先）。
- job：(a) 883011、(b) 866941、(c) 866942、(d) 883051。(a)(d) 重跑後與上一輪差 <0.2%。
- 成績 % 都相對同 job 的 mixed4096，正值代表較好。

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

| SLO 家族 | (a) | (b) | (c) | (d) |
|--|--|--|--|--|
| v1 @90% | mixed+E3 +19% | mixed+E3 +23% | 平手（mixed+E3 對 PD+E3 +0.7%） | 平手（mixed 對 mixed+E3 +0.8%） |
| v1 @99% | mixed+E3 +20% | mixed+E3 +17% | PD 兩臂，比 mixed +44% | pd_prio_go |
| joint @90%／@99% | pd_prio_go +57%／+60% | pd_prio_go +52%／+55% | pd_prio_go +95%／+98% | pd_prio_go +48%／+198% |
| Sarathi P99 TBT ≤5·T_iter | pd_prio_go +46% | pd_prio_go +39% | pd_prio_go +84% | pd_prio_go +40% |
| deadline k=3 @90% | PD+E3 +17% | PD+E3 +5% | PD+E3 +14% | PD+E3 +26% |

> [!superseded] 2026-12-09：deadline k=3 這一列是在稀疏 rate 網格上內插得到的（883011：B0+S 只跑 1/2.5/5/8/17–21，PD+E3 跑 1/2.5/5/8/14…22，90% 交叉點落在 r8 之後的空檔）。同一支 `src/pd/ladder_score.py` 重算可重現原數字，所以不是計分器問題。密網格的 ladder rep1（996956）(a) 是 L3+S 12.08 對 B0+S 12.09＝**打平**。(b)(c)(d) 這一列同樣可能受稀疏網格影響，以 `pd/LADDER_RESULTS.md` 的三次重複為準。

（勝者欄的 % 是勝者對第二名。）

- **吞吐（v1）：** colocate 加 EAGLE3 在 (a)(b) 最強。長 prompt 的 (c) 是 PD+EAGLE3 與它打平。不加 spec 時，PD 只在 (c) 贏 colocate（+6.9%）。
- **TBT 尾巴與 deadline 類 SLO：** 同卡 PD 在四種負載全勝。joint、Sarathi ≤5 由 pd_prio_go 拿下，deadline k=3 由 PD+EAGLE3 拿下。
- **(d) @99% 的 +300% 要打折看：** mixed4096 在 1～3 req/s 的達成率都約 0.99，剛好壓在門檻上。實際的差距是 PD 到 4 req/s 都穩穩過 99%，colocate 一直貼著門檻。
- joint／Sarathi 是整點判定，有門檻效應（見 SCENARIOS 開頭）：倍數大，不代表分布差距一樣大。
- 能量與容量的結論不變：同 rate 下每 request 焦耳差 1～5%，過載容量差 3% 以內。差別仍在延遲怎麼分配。

- **附屬各節（11-30，全部改用最終 PD 版重跑，詳見 SCENARIOS「FINAL v3 附屬各節」）：**
  - **gamma（爆發到達，CV4）：**
    - (d) 翻盤了。PD 在每個 rate 的 v1 達標率都比 colocate 高 9～24 個百分點；fence2 版是略輸。
    - (a) 跟以前一樣：v1 是 colocate 贏，PD −52%；TBT 類家族是 PD 贏。
  - **原生 SGLang PD 單卡版：**
    - v1 比 colocate 低 45～59%。
    - (a) 的 joint／Sarathi 由我們的 PD 贏，+3%／+6%。
    - (c) 的 joint／Sarathi 這次是原生 PD＋MPS50 贏（1.76 對 1.07）。但這是門檻效應：11-26 的 re-check 是平手；改用逐 token 計 TBT 時是我們贏（1.88 對 1.76）。
  - **ngram：** 只當旁證，因為沒有低段網格，TBT 家族都判不出。EAGLE3 都比 ngram 好。
  - **overlap：** (c) 的 v1 是平手（+1.2%）。

- **跨平台：移植到 llama.cpp（AMD APU mini PC，Radeon 8060S＋LPDDR5X，Qwen2.5-3B Q8_0；2026-12-01，詳見 pd/README「階段 1」）：**
  - 自寫 `pdserver.cpp`：一份權重、兩個 llama_context、KV 用 state_seq 交接。因為 HIP stream priority 無效，改用 prefill 送出量控制（每次 256 token、帶 output 的尾段拆 16 token），再加上自適應 chunk＋短 prompt 優先。
  - 對最強的 llama-server 組態，SCOREBOARD v1、2 次重複，兩次差 ≤2%：
    - (b) 512/512：v1 goodput +47%。其中約 28 個百分點來自 decode 序列 id 壓實，llama-server 改 slot 管理也拿得到；不壓實是 +19%。
    - (a) 2048/256：−59%。
    - (d) 長短混合：−48%。
    - P99 TBT ≤5·T_iter 三種負載都只有 PD 達得到。
  - **成立：** TBT 尾巴類 PD 全勝；prefill 重時 colocate 贏 v1。
  - **不成立：** H200 上「兩種排法容量相同、只差延遲分配」。在 APU 上，decode 只要在跑，prefill 就慢約一半（×2.18）。推論是兩者搶共用的 DRAM 頻寬，decode 每一步都要重讀一次權重。
  - **未解：** 帶 output 的 prefill 單元擋住 decode 的根本原因；KV 取出在並行時從 ~20 ms 變成 ~160 ms 的原因。
- **跨平台：同一套 llama.cpp PD 原封搬到 NVIDIA V100（art；2026-12-01，詳見 pd/README「階段 2」）：**
  - 對最強 llama-server，v1 goodput (a) −23%、(b) +51%（PD 交叉點在 1.4～1.6 req/s 之間，真正幅度 +39～+59%）、(d) −5～−10%（刀口）。兩次重複差 ≤3%，但兩次用同一個 seed。
  - 機制：decode 並行時 prefill 的慢化從 APU 的 ×2.18 降到 ×1.43；但 decode 自己的慢化從 ×1.2～1.6 升到 ×2.2～2.9，總重疊收益反而較低（G 1.08～1.20 對 1.31～1.35）。所以「APU 的慢化來自共用頻寬」這個歸因**沒有被證實**；V100 上剩下的干擾推論是搶 SM，未用 trace 確認。
  - APU 上的兩個問題（帶 output 的 prefill 單元擋住 decode、KV 取出在並行時變慢）在 CUDA 上不存在，是 HIP 平台特有的。
  - (b) 的翻盤在兩個平台都主要來自 llama-server 的實作損失（decode id 不連續）：不壓實時只剩 +17%。
  - TBT 尾巴類在 (a)(d) 成立；(b) 不成立，因為 V100 上 PD 的 decode 在並行時本身就慢 2.6 倍。

> [!superseded] 2026-11-29：第 1 節的數字表（pd_prio_go_v3，round K／851817）被第 0 節的 FINAL v3 取代。第 1 節的機制與能量說明仍有效。

## 1. 一句話結論

成績 % 都是相對同 job 的 mixed4096_v3，正值代表較好。

| 負載 | pd_prio_go_v3 goodput（tight 90%） | good tok/s | 來源 |
|--|--:|--:|--|
| (a) 2048/256 | −18.4% | −16.1% | 851817，同節點，網格 9～17，每點 1,000 個 request |
| (b) 512/512 | −8.2% | −4.0% | round K 850773，同節點 |
| (c) 8192/256 | +2.7% | +1.2% | round K 850770，同節點；確認輪（pre-v3、pre-overlap，每點 1,000 個 request）是 +6.7% |

- **長 prompt、或 SLO 看 TBT 尾巴時，同卡 PD 贏 colocate。** (c) P99 TBT 約是 colocate 的一半。
- **短 prompt、SLO 看 TTFT 時，colocate 贏。**
- **容量與能量幾乎相同【已證】。** 過載 rate 下的 output tok/s：(a) PD −3.2%（沒有 overlap 的版本是 −0.7%），(b) +0.5%。每個 request 的焦耳差 1～5%。
- **所以差別在延遲怎麼分配【已證】：** 兩邊能做的總量一樣，只是代價由誰承擔。
  - PD 讓 prefill 和 decode 同時跑，decode 受保護，prefill 被拉長 ×1.65～2.0，TTFT 吃虧。
  - colocate 讓 decode 等 prefill，TPOT／TBT 吃虧。
  - 哪條 SLO 先破就決定勝負：(a) 16 req/s 時 PD 違反 TTFT 37.6%，mixed 是 0%；(c) 4.5 req/s 時 mixed 違反 TPOT 38%，PD 是 16%。
- **serving 時拉長 prefill 的不是功耗，是 decode 搶走的 SM 與記憶體頻寬【已證】。**
  - 在同一趟 run 裡，把 5,747 個 prefill 對 200 ms 取樣的 SM 時脈做迴歸：時脈只解釋 ×1.01～1.07，剩下的 ×1.63～1.87 隨 decode bs 增加而變大。
  - pdspread40（SM 已經分開）拉長 ×1.23～1.32，時脈只解釋 ×1.00～1.02，推論剩下的是 HBM／L2（舊資料，只當旁證）。
  - 先前「功耗是主因」只在 microbench 成立。microbench 的 decode 是連續的 bf16 GEMM，功耗 453 W，把時脈壓到 1,665 MHz。serving 的 decode 只有 251～334 W，忙碌時時脈中位數仍在 1,860～1,965 MHz。
- **對老師問題（「通常調 SM 分配就好，調頻的優勢在哪」）的回答：**
  - 在這組 serving 數據裡，**調頻（功耗）不是瓶頸**，所以我們沒有證據支持 DVFS 比調 SM 有優勢。
  - 但**調 SM 也不夠**：SM 分開之後，prefill 仍被 decode 透過 HBM／L2 拉長 ×1.23～1.32。SM 分割不會分割記憶體系統。
  - 功耗只有在兩邊都是持續重負載時才會變成主因（microbench 的情境）。

## 2. 起點與原則

- **原則**（使用者定，見 `ARCH_PLAN.md`）：
  - PD 分離是為了解耦兩個 phase、各自調參；做在單卡上是為了更細的粒度。
  - 先集合既有系統的優勢（S0），至少打平最強的，再套我們的優化。
- **最強 baseline：** SGLang 0.5.19 的 mixed-chunk 4096，max-running 256、page 256，MoE config 在本機 tune 過。
  - 因為它在整卡時也快 11%，colocate 臂也一律套用我們的 decode attention v3，比較才公平。
- **既有同卡 PD：**
  - MuxWise 的公開碼，就是上游 pdmux 加上它的 SM 切分表。
  - Bullet、semi-PD 不值得照原樣跑：前者在 H200 上起不來，後者不支援 Qwen3。
  - 三家都沒有 prefill CUDA graph（`PORT_SPEC.md`）。

## 3. 我們的系統（pd_prio_go_v3）由哪些改動組成

| 改動 | 解決什麼 | 效果【已證】 |
|--|--|--|
| prefill CUDA graph：在分區 stream 上 capture，用獨立的 graph pool | 上游 pdmux 的 prefill 走 eager，每次約 82 ms CPU | solo TTFT 96.5 → 44.7 ms；(b) 從過不了門檻變成約 21 req/s |
| decode 端 overlap（沿用 SGLang 自己的 overlap 機制） | decode 步之間 GPU 空 0.68 ms＋forward 多 0.26 ms | solo TPOT 4.51 → 3.63 ms（mixed 是 3.60） |
| decode attention v3（Triton，不補到 64 列，TMA） | FA3 在 GQA 8 時補到 64 列，算力浪費 8 倍 | 40 SM 217 → 159 µs，整卡 119 → 106 µs；serving (a) +8% |
| v6（自寫 CUDA，mma N=8）＋依分區自動選 kernel | 小分區時 v3 仍不夠快 | 40 SM 約 141 µs（約 62% HBM）；pdspread40 (a) +4.7% |
| 修三個並行陷阱（見第 6 節） | 兩個 graph 並行時會崩潰或輸出錯 token | 輸出一致率回到與重跑相同 |

## 4. 主要結果

**同卡 PD 之間（round I，同 job 同節點，未加 overlap）**

| 負載 | mixed4096 | MuxWise 公開版 | 我們（pd_prio_g） | 我們對 MuxWise |
|--|--:|--:|--:|--:|
| (a) 2048/256 | 15.77 | 10.14 | 12.86 | +27% |
| (b) 512/512 | 25.27 | 6.50 | 21.05 | +224% |
| (c) 8192/256 | 4.06 | 2.82 | 4.33 | +54% |

**對 colocate 的最終狀態**

| 負載 | mixed4096_v3 | pd_prio_go_v3（round K） | 比值 | 備註 |
|--|--:|--:|--:|--|
| (a) | 16.06 | <13 | <0.81 | round J 沒有 overlap 的 pd_prio_g_v3 是 13.74（另一個節點）。兩輪不一致的原因未查 |
| (b) | 25.33 | 23.25 | 0.92 | 加 overlap 後從 0.83 升到 0.92 |
| (c) | 4.01 | 4.12 | 1.03（+2.7%） | 最終組態的數字是這一列。+6.7% 是確認輪（hgpn001，每點 1,000 個 request）的 4.16 對 3.90，那時的組態是 pd_prio_g 對 mixed4096，還沒加 v3 和 overlap |

> 已補（851817，同節點，網格 9～17，每點 1,000 個 request）：
>
> | 臂 | tight 90% | tight 99% | good tok/s |
> |--|--:|--:|--:|
> | mixed4096_v3 | 17.16 | 14.16 | 3,545 |
> | pd_prio_g_v3 | 14.17 | 9.67 | 3,027 |
> | pd_prio_go_v3 | 14.00 | 9.50 | 2,976 |
>
> g 與 go 只差約 1%。round J 的 13.74 和 round K 的 <13 不一致，是節點不同加上網格起點不同造成的，不是 overlap 退步。overlap 讓 TPOT 變低（13.5 對 16.0 ms），但 TTFT 變高（145 對 123 ms），兩者在 goodput 上抵消。

**SLO 類型決定誰贏（低 rate 網格與 (c)）**
- 平均 TPOT 很嚴（s=0.25）：加 overlap 之前 colocate 贏；加 overlap 之後兩臂每一點都 100% 達標，分不出勝負。
- P99 TBT ≤18 ms：(a) 由同卡 PD 贏。PD 到 6 req/s 都通過，mixed 在 2 req/s 就不過。
- (c) mixed 輸在 TPOT：4.5 req/s 時有 38% 的 request 違反，P99 TBT 95 ms；PD 是 16%。

## 5. 物理上限與機制（microbench）

- **每 SM 讀入上限約 158 GB/s**：L2 和 DRAM 相同，LDG、TMA、LDGSTS 也相同【已證】。
  - 40 SM 時 HBM 先到頂，每 SM 最多 115 GB/s。
  - 40 SM 實際可達約 98 GB/s／SM，也就是 85% HBM【已證，後來的 issuer bench】。
  - 早期的 X3 串流讀寫的是「40 SM 到 90%」，兩者不一致，要以後來的 85% 為準。差在哪裡沒有查。
- **單一 issuer 的 TMA「等 barrier、再發」迴圈是瓶頸**；多 issuer 或大 chunk 就能到上限【已證】。L2 prefetch 和 copy engine 都繞不過【已證】。
- **decode 在 40 SM 的現況：**
  - attention v6 約 62% HBM；只讀不算約 72%，差的部分來自計算佔住 stage 的時間。
  - MoE（Triton tuned）約 50～56%；up 接 down 只讀不算可到 81～83%，所以差距在計算與排程端。
- **兩個 phase 並行（graph harness）：**
  - 兩邊各慢約 30%，並行只比整卡輪流跑快約 5.5%（上限 1.37 倍）。
  - 限制 prefill 的 SM 或用軟體限速，只是在 decode TPOT 與 prefill 產量之間移動，不會增加總工作量。
- **decode 只用 40 SM 不省電：** 功耗少 10～14%，但每 token 的焦耳多約 40%【已證】。

## 6. 為了讓兩個 graph 能並行，踩到並修掉的陷阱（已寫進 team wiki）

1. 在一般 stream capture 的 CUDA graph，replay 到 green context 時不受 SM 分區限制。
2. 兩個 graph 共用 graph memory pool，並行 replay 時會出現 illegal memory access。
3. SGLang 所有 graph runner 共用同一塊 logits buffer，prefill 會把 logit 寫進 decode 要取樣的列。
4. 另外查到的 llama.cpp 陷阱：序列 id 不連續時，decode 一步的成本會按段數倍增（mini，AMD）。

## 7. 試過但沒有成功的（每項都有原因，細節見 MEASURE／A0）

- **P5（多個 prefill 同時在途）：** 機率性 IMA，已暫停。重啟條件：每個設定重複 3 次以上，並對每個寫入點逐一用 event 二分。
- **拉高 prefill 份額**（優先權、decode 讓出、依佇列觸發）：只在一條 TTFT 換 TBT 的曲線上移動。
- **P6 依 SLO 切模式：** α=0 就等於 mixed4096，所以保底成立。α>0 兩頭都拿不到，因為 P99 TBT 會被偶發的 mixed 步決定。
- **功耗回饋（NVML、650 W）：未測到，不是負結果。** 原因後來查出來了，是 pyhook17～21 的 bug：判斷「prefill 在途」的旗標在 CPU 送出時就設上，不是等 GPU 做完。pyhook22 已改用 GPU event，但功耗回饋沒有重跑。851325、851425 那兩條讓出曲線因為開了 PFLOG，判斷剛好正確，仍然有效。
- **kernel 端：** fused_moe 的 config、warp_specialize、自寫 GEMV、雙份權重排列、L2 prefetch、PDL（≤1%），以及 v6 的尾段修正、深環、暫存器落地，都沒有勝過現行版。
- **零頭配比（多卡 PD 的小數 P:D）：** 現有條件下切分卡只抵約 0.85 張整卡，收益和零頭卡改跑 colocate 同級（`docs/fractional-pd-ratio-estimate.md`）。

## 8. 限制

- 只有單一模型（30B-A3B）是完整的。8B 只跑了 baseline。
- (c) 的每點 request 數，大多數輪次只有 300，只有確認輪是 1,000。
- 不同節點之間差異可達約 9%（同一個 mixed4096，17.19 對 15.77），所以只在同 job 同節點內比。
- 功耗取樣是每秒 1 次，會把封頂的尖峰平均掉。
- 拆分功耗與 HBM 時，假設 prefill 時間和時脈成反比。

## 9. 建議的後續（若要繼續）

1. 修好功耗回饋的觸發（改用 `nvmlDeviceGetFieldValues` 的瞬時功耗，或用時脈當訊號），驗證它是否落在原本的取捨曲線上。
2. MoE decode 改用 DeepGEMM／CUTLASS 那類 grouped GEMM（計算端才是差距）。
3. 換一個 prefill 不會自己就撞到功耗上限的模型或 GPU，也可以用持續重負載驗證：在什麼負載下功耗會取代記憶體頻寬，成為共用瓶頸。
4. 頻寬分配：SM 分開後，prefill 仍被 HBM／L2 拉長 ×1.23～1.32，這是下一個要分配的共用資源。

## 10. 補：同節點總比較、機制、Pareto（hgpn002／hgpn027，每點 1,000 個 request）

**同節點四臂**（成績 % 的格式是 tight 90% goodput／good tok/s，正值代表較好）

| 負載 | pd_prio_go 相對 chunk8192（論文常用的 baseline） | 相對 mixed4096（最強 colocate） | muxwise_pub 相對 mixed4096 |
|--|--|--|--|
| (a) | −9.5%／−7.8% | −17.5%／−16.4% | −33.5%／−36.1% |
| (b) | −3.6%／+3.0% | −16.9%／−9.5% | −73.3%／−70.1% |
| (c) | +21.3%／+24.4% | +2.2%／+0.9%（在雜訊範圍內） | −31.9%／−33.8% |

- 拿 chunk8192 當 baseline 會高估 PD 的收益。
- 既有的同卡 PD 公開版（muxwise）在三種負載都是最差。

**干擾機制（nsys 記錄 kernel 時間軸，加上 10 kHz 的 PM 取樣）**
- **pd_prio【已證】：** 同一個 prefill kernel 不和 decode 重疊時，速度和單獨跑相同（181.9 對 186.2 µs）；完全重疊時慢 1.5～1.8 倍。
  - 重疊期間 SMs Active 幾乎沒變，Tensor pipe 掉 21%，L2 hit 掉 4 個百分點。
  - 推論是同一批 SM 被兩邊共用，每個 kernel 都變慢。
  - prefill kernel 之間的空檔從 7.6% 增加到 14.3%，推論是 CPU 端搶 GIL。
- **pdspread40：** MoE GEMM 在並行時只多 7～9%，L2 hit 沒有下降。主要的代價是 prefill 只拿到 92 個 SM（×1.38）。

**同一個 rate 下的延遲**：PD 的 TTFT 是 mixed 的 1.8～2.1 倍，P99 TBT 是 0.5～0.8 倍，TPOT 是 0.80～0.98 倍。圖在 `results/a0/latency_vs_load_*.png`。

**TTFT 對 P99 TBT 的 Pareto 前緣**（hgpn027，pyhook22）
- 兩側前緣交錯，沒有一邊全面支配。
  - 低 TBT 那一端只有 PD 到得了：P99 TBT 在 (a) 是 27 ms，在 (c) 是 50 ms。
  - 中段同樣的 TBT 下，colocate 的 TTFT 較低。
- 達標率：
  - (a) 13 req/s：PD 讓出越多越接近 100%，但只追平，沒超過。
  - (c) 4 req/s：PD 不讓出時是 91.6%，mixed 是 73.7%，高 18 個百分點。
- 圖在 `results/a0/pareto_{a,c}.png`。

**預先登記的調參空間**：寫在 A0.md，還沒跑。

## 11. 補（11-25）：CPU 端與 pd_dyn

- **GIL【已證】：** 在 (a) 13 req/s 下，prefill worker 約 48% 的時間在等 GIL。
  - 把 graph bucket 加密，讓沒走 graph 的 prefill 從 18% 降到 6%，TTFT p50 −7%。這已設為所有 PD 臂的預設。
  - 調短 GIL 交接間隔沒有效果。
  - 不改成獨立 process，因為空檔只佔約 7 個百分點，這是上限。
- **pd_dyn（每顆 SM 只屬一個 phase，切法隨負載變）：**
  - v1 serving 的 TTFT p50 是 187～284 ms，pd_prio_go 是 160 ms，比較差。
  - 上限 microbench（換手成本當作 0，同樣的 decode 步時間）：獨佔分區的 prefill 只比共用快 −2%～+9%，沒到 15% 的門檻，所以不做 v2。
  - 限制：這個 harness 和先前一樣頂到 695 W（約 1,700 MHz），但 serving 時大多沒頂到。這個上限能不能推到 serving 沒有驗證。
  - 狀態：暫停。重啟條件是在不封頂的負載下重量上限。
