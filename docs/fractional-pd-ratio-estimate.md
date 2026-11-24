# 小數 P:D 配比：零頭卡在卡內切 SM 值不值得做（推估，2026-11-24）

**本頁所有數字都是推估。** 沒有投任何 job（0 SU），只用 `pd/A0.md`、`pd/MEASURE.md` 現有的量測，加上文獻。

## 問題

多卡 PD 分離時，理想的 P:D 比例常是小數，例如 16 卡要 9.3:6.7，但整卡只能 9:7 或 10:6。
這裡的想法是：讓「零頭」那張卡（或那組 TP 卡）在卡內切 SM，同時跑 P 和 D，湊出小數配比。

這頁回答四個問題：
1. 有沒有人做過。
2. 整數取整會損失多少 goodput。
3. 零頭卡切 SM 能拿回多少，和零頭卡改做 colocate（時間分配）比起來如何。
4. 負載長度漂移時，「整卡翻轉角色」和「零頭卡重切 SM」各要付出多少延遲與損失。

## 結論

1. **文獻。** 沒有查到專門用「剩下一張卡切 SM」來補小數 P:D 比例的論文。
   - 最接近的是 semi-PD 的叢集實驗：8 卡用 `1P3D4S`（4 張卡是 SM 切分實例）對照 Dynamo 的 `2P6D`。但它的用途是吸收負載波動的 elastic buffer，而且切分的卡是 4 張，不是只有 1 張零頭卡。
   - DuetServe v2 附錄 B 明白點出整卡 PD「仍是 whole-GPU granularity」。它的解法是全部卡都切 SM（TP=8），不是整數 PD 再加一張切分卡。
2. **取整損失只在「實例數少」時才嚴重。**
   - 實例數 M＝卡數÷TP。理想 P 比例 f 在 0.15～0.65 之間時：
     - M=2：最差 41%、平均 21%。
     - M=4：最差 25%、平均 12%。
     - M=8：最差 12.5%、平均 6%。
     - M=16：最差 6%、平均 3%。
   - 套到本專案的四種情況（30B／8B × 負載 (a)／(b)）：
     - **最嚴重的是 8 卡 TP4（M=2，只能 1:1）**：(b) 損失 21%～39%。
     - 其次是 8 卡 TP2、16 卡 TP4（M=4）：最多 17%～21%。
     - 16 卡 TP1 只有 0.7%～5.7%。
3. **切 SM 拿回來的不如預期，也不比 colocate 好。**
   - 實測的「相加 1.00～1.13」是**同一個 batch size** 下的比值。可是零頭卡上的 decode 每步變慢約 2 倍，要守住 TPOT SLO 就得把 batch 縮小。
   - 改用「各自在 SLO 下能跑的容量」當分母，相加只剩約 **0.82～0.91（30B）、0.85～1.04（8B）**。換句話說，一張切分卡大約只抵 0.85 張整卡。
   - 實測的切法只有 48|84，加上外插的 64|68，零頭卡的 P 份額只能落在 0.45～0.54 之間。比例需要的零頭不在這個範圍時，切分什麼都拿不回來。照原樣計，主表 24 個情況裡有 15 個拿回 0%（其中 30B (b) 多數本來就只損失 0.7%）。
   - 就算樂觀假設任何切法的相加都一樣：
     - 切分仍可拿回大部分取整損失（例如 8 卡 TP2 的 8B (a)：17.0% → 3.0%）。
     - 零頭卡改做 colocate（時間分配，同樣扣 TPOT 懲罰）也到得了 1.1%～4.1%（8B (a)），兩者同一量級。
     - 只有在 S≥1 的情況下（8B (b)、cap 128），切分才明顯勝過 colocate。
4. **負載漂移。**
   - 「整卡翻轉」和「零頭卡」**是互補，不是二選一**。
   - 30B、16 卡 TP1、(a)↔(b) 全範圍漂移，各策略的平均損失：
     - 靜態整數：15.1%。
     - 只翻轉：3.2%。
     - 只用零頭卡：11～12%。
     - 翻轉＋零頭卡：約 1%。
   - 翻轉的成本依文獻落在毫秒（只改內部旗標，不含 drain）、數秒（drain decode）到約 40 秒（重載權重）之間：
     - 週期 10 分鐘、40 秒的翻轉：多損失約 4%。
     - 週期 1 小時：損失 <1%。
   - 零頭卡重切 SM 的延遲：文獻為微秒到 <1 ms，但前提是每種切法的 CUDA graph 都已事先在該分區 capture 好（MEASURE X3）。
5. **建議：不值得當主線做，可以當附帶項目。** 理由如下：
   - 損失大的配置（M≤4）可以先改 TP 或用異質 TP 避開。30B-A3B 與 8B 在 H200 上單卡就放得下，TP1 的 16 卡損失 ≤5.7%。
   - 剩下的損失，colocate 零頭卡或整卡翻轉就能拿回大部分，而且不需要新機制。
   - 切 SM 唯一獨有的好處是重切延遲（ms 級），只在「漂移快於 drain 時間（約 1～12 s）」時才用得上。
   - 在本模型裡，30B (a) 的 A0 colocate 每卡 17.2 req/s，已經高於理想小數 PD 的 15.7 req/s（約 +10%）。也就是說，在這個負載與 SLO 下，PD 分離本身就未必比 colocate 好，補小數比例更是次要。這個比較受模型假設影響很大，見「限制」。
   - 若還要做，最便宜的驗證是：量 64|68 與 96|36 兩個切法在**守 TPOT SLO** 時的相加值。若仍 <1，這條線就可以關。

## 任務一：文獻查證

查證方式：用 WebSearch／WebFetch 讀原文。關鍵數字另外逐字核對過：
- TetriInfer §3.5 的 5～7 ms。
- FluidPD 的 1 s／12 s。
- DuetServe v2 附錄 B 的 2P+6D 與約 40 s。
- semi-PD 的 1P3D4S，與 `docs/same-gpu-pd-eval-settings.md` §1.3 一致。

其餘項目來自原文閱讀，沒有二次核對。

| 系統 | 做了什麼 | 粒度 | 調整頻率／翻轉代價（原文） | 與本提案的差異 |
|--|--|--|--|--|
| Splitwise（ISCA'24，arXiv 2311.18677） | prompt pool 與 token pool 分開。佇列超過門檻時，從另一個 pool 借機器放進 mixed pool，做 mixed continuous batching。 | 整台機器 | "Re-purposing of machines is done infrequently"；"Switching pools does not incur any noticeable latency"，因為模型都已預載。沒有數字。 | mixed pool 是時間上混批，不是 SM 切分。pool 大小用模擬器搜尋，結果是整數台數。 |
| DistServe（OSDI'24，arXiv 2401.09670） | 列舉 P、D 各自的平行組態，求每卡最佳 goodput，再依流量複製實例。 | 實例（TP×PP 一組卡） | 偵測到 "significant pattern shift" 才重新規劃。演算法 "runs in seconds"，"reloading LLM weights can be completed within minutes"（§4.3）。 | 不處理小數比例；P、D 實例數各自取整。 |
| semi-PD（arXiv 2504.19867） | 同卡上 P worker 與 D worker 各是一個 MPS 行程，依 (x,y)% 切 SM。權重與 KV 由常駐行程共用，換比例不重載。 | 卡內 SM 百分比；支援 TP，但 P 與 D 的平行方式要相同 | 依 window 週期性調整，window 大小未查到。切換成本只寫 "negligible"，搭配 delayed／asynchronous switching，沒有毫秒數。 | **最接近。** 8×A800 用 `1P3D4S` 對照 Dynamo `2P6D`，semi-PD 實例被當成與 P、D 並列的一種實例來選。但它是 4 張切分卡、用途是 elastic buffer，不是 1 張零頭卡補小數比例。 |
| DuetServe（ICML'26，arXiv 2511.04791v2） | 預設 aggregated；預測 TBT 會超標時才在卡內切 SM。 | 1 TPC＝2 SM；可配 TP=2／8 | 每個 iteration 決定一次，CPU 排程 <1 ms。**附錄 B**："device-level PD disaggregation gains a richer partition space (e.g., 2P+6D on eight GPUs)"，但仍是 whole-GPU granularity。Dynamo planner 換一張卡的角色要 "reload and warm up the model and rebuild its KV cache, taking roughly 40 s"。Table 3：DuetServe 8.02 vs Dynamo 5.69 req/s。 | 全部卡都切 SM（TP=8），不是整數 PD 加一張零頭卡。 |
| DuoPD（arXiv 2610.26131） | 硬體架構：在 HBM logic die 上放 PNM 單元，decode 整段跑在 PNM 上，與 GPU 共用 DRAM 頻寬。 | 硬體（GPU＋PNM） | 未查到（摘要沒有談比例或切換） | 把 SM 切分當成 "fundamentally limited" 的對照方法。沒有談小數比例。 |
| Adrenaline（arXiv 2503.20552） | 把部分 decode attention 卸到 prefill 實例上跑，用 prefill 卡閒置的 HBM 容量與頻寬；prefill 本身用 MPS 限 SM。 | P 卡內 MPS SM 比例＋每個 request 的卸載比例 | 卸載比例持續更新，評估中是 70%／80%。切換成本未查到。 | 剩下的資源只拿來跑 decode 的 attention，P 卡沒有變成完整的 D 實例。沒有用來補小數比例。 |
| TetriInfer（arXiv 2401.11181） | 實例在 P／D 之間翻轉。 | 實例 | "both instance flips take roughly 5 to 7 ms, excluding the dynamic draining time"；prefill 實例 "will wait until all queued requests are drained"。觸發範例是「過去一分鐘負載 <10%」。 | 整數實例。主要成本是 drain。 |
| FluidPD（arXiv 2610.06917） | FluidRole：worker 就地換角色，不重載權重、不重啟。FluidToken：每個 request 的 prefill 尾段可以挪到 D 上跑。 | worker（評估中每實例 1 卡）；FluidToken 是 request 層級 | "A P→D transition takes approximately 1 s"；"A D→P transition takes up to 12 s, depending on the active decode requests"。同一建議要連續成立 N_persist 個 interval 才切，切完有 cooldown。 | FluidToken 是軟體版的小數比例（request 層級分流）。沒有 SM 切分。 |
| Arrow（arXiv 2505.11916） | stateless 實例，P、D、P→D、D→P 四個 elastic pool。 | 實例 | 翻轉成本沒有毫秒數字，只說省掉 flip waiting time 與 restart，舊做法 "often takes several minutes"。 | 整數實例。 |
| NVIDIA Dynamo planner（官方文件） | 依 TTFT／ITL 預測調整 P、D worker 數。 | worker | 預設 interval：v0.3.1 是 30 s；v1.1.1 的 throughput-based 是 180 s、load-based 是 5 s。約 40 s 的切換成本是 DuetServe 量的。 | 整數 worker。 |
| Crossflow（arXiv 2609.27085） | D 節點發可撤回的 lease，在本地做部分 prefill，節點角色不變。 | 節點 | 它引用的對照成本："reassigning a replica takes tens of minutes"。 | D 兼做部分 P 的軟性小數比例，沒有 SM 切分。 |
| TaiChi（2508.01989）、EcoServe（2504.18154）、BanaServe（2510.13223） | 分別用 P-heavy／D-heavy 實例比例、實例內時間片＋macro instance 分裂、層級權重與 KV 遷移來調比例。 | 實例／時間片／層 | 未查到數字 | 都不是 SM 切分。 |
| MuxWise／Drift（arXiv 2504.14489） | green context 切 SM，TP=8。 | 16 SM 一級 | 重切只要 "a stream synchronization (on the order of microseconds)"；green context 群組 44 MB；配 CUDA graph 有 6.2% 開銷。§5 說與 disaggregation "complementary"，可以取代低利用率的 D 實例。 | 只在文字上提到可以與 PD 混用，沒有實測。 |
| Nexus（arXiv 2507.06608） | 單卡每個 batch 決定 SM 比例，所有分區 layout 在初始化時預建。 | 1% SM | 有 hysteresis，"switching partition states is not free"，沒有數字。 | 只拿 1P1D 當對照。 |
| Bullet（ASPLOS'26，arXiv 2504.19516） | MPS 讓 P、D 同時跑，依 SM-scaling roofline 分配資源。 | MPS SM | 未查到 | 單實例。未查到多卡小數比例的討論。 |
| Llumnix、P/D-Serve、HexGen-2、DynaServe | live migration／動態調整 P/D 比例／異質卡 max-flow／request 拆段 | 各異 | 摘要裡沒有切換成本，未查到 | 都不是整數 PD＋SM 切分。 |
| LoongServe、WindServe、DynamoLLM、MuxServe | — | — | 未查 | — |

**翻轉代價匯總（供任務二第 5 步使用）：**
- 只改角色旗標：5～7 ms，不含 drain（TetriInfer）。
- 就地換角色含 drain：P→D 約 1 s，D→P 最多 12 s（FluidPD）。
- 重載並暖機：約 40 s（DuetServe 量 Dynamo）。
- 重新規劃加重載：數分鐘（DistServe、Arrow 引用）。
- SM 重切：微秒（MuxWise），排程 <1 ms（DuetServe）。

## 任務二：取整損失估算

### 1. 單 phase 容量（每卡，推估）

A0 沒有 prefill-only 或 decode-only 的 serving 量測，所以用 microbench 的單跑時間去推。

**prefill 容量 C_P。**
- 一個 2048-token chunk 的 GPU 時間 S：
  - 30B：30.86 ms，取 MEASURE (1)–(4) 臂 (1) 整卡單跑的 graph 時間。
  - 8B：34.5 ms，**推法**＝8B (a) 的 TTFT_solo 45.7 ms 減去 HTTP／排程開銷 11.2 ms。11.2 ms 取自 30B：TTFT_solo 42.1 − 30.86。
- (a) 每 chunk 1 個 request；(b) 把 4 個 512-token prompt 併成一個 2048 chunk，時間沿用 S。這是上限，attention 實際會更短。
- 容量＝ρ_max × (2048/in) ÷ S。ρ_max 是滿足下式的最大值：TTFT p90 ≈ S＋10 ms＋2.3·W_q＋湊批等待 ≤ tight TTFT。
  - W_q＝ρS/(2(1−ρ))，是 M/D/1 的平均等待；2.3 倍是 p90 的經驗係數（假設）。
  - 湊批等待＝(每 chunk 請求數−1)/(2λ)。

**decode 容量 C_D。**
- 30B 每步時間 t(bs, ctx)＝6.40＋bs·(0.0263＋2.46e-5·ctx) ms。
  - 擬合自 MEASURE M1 的 production graph DECODE：bs 16／64／128 是 7.24／10.56／14.66 ms，ctx 1536。
  - ctx 斜率取自 M3 的 decode attention 單跑：bs 16／64／128 是 1.37／3.16／5.60 ms。
- 8B：t＝4.16＋J(bs)＋bs·3.65e-5·ctx。
  - J 是 DeepGEMM 依 M 跳階的 FFN 增量（MEASURE「續作 A」）：bs≤64 是 0，65～128 是 2.2，129～256 是 0.9，257～384 是 2.9，385～528 是 5.2 ms。
  - 擬合點是 5.06／7.74／13.81 ms。
- ctx 取 in＋out/2。目標是 t ≤ α·tight TPOT，α=0.8（給 p90 達標留餘裕，假設）。
- bs 上限有兩種：
  - KV 上限：0.9 × max_total_num_tokens ÷ (in＋out)。30B 是 895,676，8B 是 745,990，取自 server_info。
  - 「cap 128」：比照 A0 的 `--max-running-requests 128`。
- **bs>128 是外插**（microbench 只量到 128）。

| 模型 | 負載 | C_P（req/s） | C_D 無 cap（bs） | C_D cap 128 | 理想 P 比例 f（無 cap／cap128） | 理想小數 PD 每卡 C*（無 cap／cap128） | A0 colocate 最強（每卡） |
|--|--|--:|--|--:|--|--|--:|
| 30B | (a) 2048/256 | 28.7 | 34.5（191） | 30.1 | 0.546／0.512 | 15.7／14.7 | 17.20 |
| 30B | (b) 512/512 | 93.2 | 30.2（327） | 20.5 | 0.244／0.180 | 22.8／16.8 | 17.43 |
| 8B | (a) | 25.7 | 38.9（242） | 30.3 | 0.602／0.541 | 15.5／13.9 | 13.23 |
| 8B | (b) | 73.6 | 42.5（522） | 25.1 | 0.366／0.254 | 26.9／18.7 | 17.30 |

- f＝C_D/(C_P＋C_D)，C*＝C_P·C_D/(C_P＋C_D)。
- 例子：30B (a) 16 卡的理想配比是 8.73:7.27，和題目舉的 9.3:6.7 同型。
- f 對 bs 上限很敏感：30B (b) 在 0.18 到 0.24 之間。所以「哪個配置最慘」要看下面那張「依實例數 M」的表，單點只是例子。

### 2. 平衡模型與整數取整損失

- 假設：各實例的容量與 TP 成正比，而且 P、D 的 TP 效率相同（假設），所以取整損失只看實例數 M＝N/TP。
- 有 p 個 P 實例、d 個 D 實例時，相對理想的容量為 rel＝min( p/(M·f), d/(M·(1−f)) )。
- 損失＝1 − max_p rel，且 p、d 都 ≥1。

**依實例數 M（f 均勻取 0.15～0.65）**

| M | 最差損失 | 平均損失 |
|--:|--:|--:|
| 2 | 41.2% | 20.7% |
| 3 | 33.3% | 16.8% |
| 4 | 24.9% | 11.8% |
| 5 | 20.0% | 9.3% |
| 6 | 16.7% | 8.8% |
| 8 | 12.5% | 6.2% |
| 16 | 6.2% | 3.1% |

### 3. 零頭卡切 SM 的有效互補係數

**實測（MEASURE (2)／(3) 臂，30B，decode 48 SM｜prefill 84 SM）。**
- 並行時 decode 每步比整卡慢 1.95～2.11 倍。
- prefill 吞吐是整卡的 0.54～0.55。
- 以同 bs 計，兩者相加是 1.00～1.13。

**改成 SLO 分母。** 這裡把「速度相加」改寫成「容量相加」：
- S_SLO＝(切分卡的 prefill 容量／C_P)＋(切分卡的 decode 容量／C_D)。
- 切分卡上 decode 每步取 2.0×t(bs)，同樣要 ≤ α·TPOT。它只能用更小的 bs，所以 decode 那一項遠小於 0.47。
- 64|68 是**外插點**：
  - decode 64 SM 單跑整步 +29%（S11），再乘並行干擾約 1.33，等於 1.72 倍。
  - prefill 68 SM 單跑約整卡的 0.60（gc2 表：FA3 (0,2048) 4.13→6.92，DeepGEMM 2048 4.47→7.19），再乘並行時的 0.75，約 0.45。
- 8B 沿用 30B 的干擾係數（假設）。

| 模型 | 負載 | 48\|84：P＋D＝S_SLO | 64\|68（外插） | 時間分配在 P 份額 0.54 時 | 同 bs 實測（上限） |
|--|--|--|--|--|--|
| 30B | (a) | 0.54＋0.29＝0.83 | 0.45＋0.40＝0.85 | 0.52＋0.22＝0.75 | 1.00～1.13 |
| 30B | (b) | 0.54＋0.28＝0.82 | 0.85 | 0.74 | 同上 |
| 8B | (a) | 0.54＋0.35＝0.89 | 0.85 | 0.83 | 未量 |
| 8B | (b) | 0.54＋0.47＝1.01 | 1.01 | 0.92 | 未量 |
| 30B cap128 | (a)／(b) | 0.87／0.95 | 0.91／1.03 | 0.78／0.85 | |
| 8B cap128 | (a)／(b) | 0.99／1.04 | 0.97／1.03 | 0.92／0.97 | |

**時間分配（colocate）的模型。**
- 零頭卡把 φ 的時間花在 prefill，decode 每步被拉長成 t/(1−φ)，同樣要守 TPOT，再扣 3% 切換開銷（假設）。
- 這比 A0 的 mixed-chunk 實測保守。30B (a) 的 A0 colocate 每卡 17.2 req/s，相當於 1.10·C*。所以另外把「A0 colocate 整個 request 自己吃」當成一個可選的工作點；在下表裡，它幾乎從來不是最佳選擇。

**觀察。**
- 守 TPOT 的分母下，48|84 切分比同 P 份額的時間分配多 0.06～0.09，所以切分仍略勝。
- 但兩者都 <1（8B (b) 除外）：一張切分卡抵不上一張整卡。

### 4. 取整損失、切分拿回、colocate 對照（無 bs cap；括號內是拿回的比例）

各欄的意思：
- 「切分（實測範圍）」：零頭卡只能用 48|84 到 64|68 之間的切法，P 份額 0.45～0.54。
- 「切分（任意切法）」：假設任何切法的 S 都等於該負載的最佳 S_SLO（樂觀）。
- 「colocate」：時間分配曲線，或 A0 colocate 工作點，取較好者。
- 每格都取「用或不用零頭卡」較好的那一個，所以不會比整數差。

| 模型 | 負載 | N | TP | 理想 P 卡數 | 最佳整數 | 整數損失 | 切分（實測範圍） | 切分（任意切法） | colocate |
|--|--|--:|--:|--:|--|--:|--|--:|--:|
| 30B | (a) | 8 | 1 | 4.37 | 4:4 | 8.4% | 6.3%（25%） | 1.9% | 2.0% |
| 30B | (a) | 8 | 2 | 4.37 | 4:4 | 8.4% | 8.4%（0%） | 3.7% | 2.2% |
| 30B | (a) | 8 | 4 | 4.37 | 4:4 | 8.4% | 8.4%（0%） | 7.6% | 3.1% |
| 30B | (a) | 16 | 1 | 8.73 | 9:7 | 3.7% | 2.2%（40%） | 1.0% | 1.5% |
| 30B | (a) | 16 | 2 | 8.73 | 8:8 | 8.4% | 6.3%（25%） | 1.9% | 2.0% |
| 30B | (a) | 16 | 4 | 8.73 | 8:8 | 8.4% | 8.4%（0%） | 3.7% | 2.2% |
| 30B | (b) | 8 | 1／2 | 1.96 | 2:6 | 0.7% | 0.7%（0%） | 0.7% | 0.7% |
| 30B | (b) | 8 | 4 | 1.96 | 4:4 | **33.8%** | 7.5%（78%） | 7.8% | 11.0% |
| 30B | (b) | 16 | 1／2／4 | 3.91 | 4:12 | 0.7% | 0.7%（0%） | 0.7% | 0.7% |
| 8B | (a) | 8 | 1 | 4.82 | 5:3 | 5.7% | 5.7%（0%） | 1.5% | 2.3% |
| 8B | (a) | 8 | 2 | 4.82 | 4:4 | 17.0% | 11.8%（31%） | 3.0% | 3.1% |
| 8B | (a) | 8 | 4 | 4.82 | 4:4 | 17.0% | 17.0%（0%） | 5.9% | 4.1% |
| 8B | (a) | 16 | 1 | 9.64 | 10:6 | 5.7% | 1.0%（82%） | 0.7% | 1.1% |
| 8B | (a) | 16 | 2 | 9.64 | 10:6 | 5.7% | 5.7%（0%） | 1.5% | 2.3% |
| 8B | (a) | 16 | 4 | 9.64 | 8:8 | 17.0% | 11.8%（31%） | 3.0% | 3.1% |
| 8B | (b) | 8 | 1 | 2.93 | 3:5 | 1.4% | 1.4%（0%） | −0.2% | 1.4% |
| 8B | (b) | 8 | 2 | 2.93 | 4:4 | 21.1% | −0.2%（101%） | −0.2% | 1.3% |
| 8B | (b) | 8 | 4 | 2.93 | 4:4 | **21.1%** | 21.1%（0%） | −0.4% | 9.4% |
| 8B | (b) | 16 | 1 | 5.86 | 6:10 | 1.4% | 1.4%（0%） | −0.1% | 1.2% |
| 8B | (b) | 16 | 2 | 5.86 | 6:10 | 1.4% | 1.4%（0%） | −0.2% | 1.4% |
| 8B | (b) | 16 | 4 | 5.86 | 8:8 | 21.1% | −0.2%（101%） | −0.2% | 1.3% |

- 負值不是取整拿回，是 S_SLO>1 的互補紅利（超過理想小數 PD）。只出現在 8B (b) 這種 S≈1.01 的情況，量級 ≤0.4%。
- **cap 128（比照 A0）的版本：**
  - 整數損失：30B (a) 全部是 2.3%；30B (b) 是 0.9%～8.5%，8 卡 TP4 為 **39.0%**；8B (a) 是 4.8%～7.5%；8B (b) 是 1.8%，8 卡 TP4 為 32.9%。
  - colocate 後全部 ≤1.8%，只有 30B (b) 的 8 卡 TP2 與 16 卡 TP4 仍在 8.1%。
  - 切分（實測範圍）在 30B (b) 的 8 卡 TP4 是 3.5%，在 8 卡 TP1／16 卡 TP2 是 −0.4%（S=1.03 的紅利）。其餘多數是 0% 拿回。

### 5. 輸入／輸出長度漂移

**設定。**
- 請求是 (a) 與 (b) 的混合，(a) 的比例 w 以正弦波在一個範圍內來回。理想 P 比例 f(w) 由兩者的每請求工作量加權求得。
- 中等漂移取 w∈[0.25,0.75]；全範圍取 w∈[0,1]。
- 無 bs cap。每格是一個週期內的平均損失。

**四種策略。**
- A：靜態整數，選一個平均最佳的 p。
- B：整卡翻轉，每一刻都用當下最佳的整數配比。這是理想追蹤，翻轉成本另計。
- C：靜態整數加一張零頭卡，零頭卡跟著漂移重切。分兩種：colocate（時間分配曲線），以及切分（任意切法，S＝兩負載 S_SLO 平均：30B 0.85、8B 0.95）。
- D：翻轉加零頭卡。

| 模型 | 漂移 | N | TP | 理想 P 卡數範圍 | A 靜態 | B 翻轉（每週期翻幾次） | C colocate | C 切分 | D 翻轉＋colocate | D 翻轉＋切分 |
|--|--|--:|--:|--|--:|--|--:|--:|--:|--:|
| 30B | 中 | 16 | 1 | 5.5–7.8 | 8.2% | 3.3%（4） | 4.6% | 5.6% | 1.3% | 0.9% |
| 30B | 中 | 8 | 1 | 2.7–3.9 | 11.9% | 5.2%（2） | 2.9% | 3.1% | 2.6% | 1.8% |
| 30B | 中 | 8 | 2 | 2.7–3.9 | 13.1% | 13.1%（0） | 5.3% | 4.0% | 5.3% | 3.6% |
| 30B | 全 | 16 | 1 | 3.9–8.7 | 15.1% | 3.2%（10） | 10.9% | 11.9% | 1.1% | 0.9% |
| 30B | 全 | 8 | 1 | 2.0–4.4 | 16.3% | 5.7%（4） | 7.3% | 8.9% | 1.8% | 1.7% |
| 30B | 全 | 8 | 2 | 2.0–4.4 | 16.3% | 9.5%（2） | 4.9% | 6.7% | 3.2% | 3.2% |
| 8B | 中 | 16 | 1 | 7.2–9.0 | 6.7% | 3.0%（4） | 2.8% | 2.8% | 0.7% | 0.3% |
| 8B | 中 | 8 | 1 | 3.6–4.5 | 6.7% | 6.7%（0） | 3.4% | 3.2% | 1.6% | 0.7% |
| 8B | 全 | 16 | 1 | 5.9–9.6 | 12.5% | 3.3%（8） | 8.1% | 8.1% | 0.7% | 0.3% |
| 8B | 全 | 8 | 2 | 2.9–4.8 | 12.5% | 12.5%（0） | 7.9% | 7.8% | 2.5% | 1.3% |

16 卡 TP2 的結果與 8 卡 TP1 相同（M 都是 8），所以沒有另列。

**翻轉成本。**
- 換算成 goodput 損失，用「每次翻轉讓 1 個實例離線 T_flip」近似：額外損失 ≈ 翻轉次數 × T_flip ÷ (M × 週期)。
- 以 30B 16 卡 TP1 全範圍（每週期 10 次）為例：

| T_flip（來源） | 週期 10 分鐘 | 週期 1 小時 |
|--|--:|--:|
| 5～7 ms，只改旗標（TetriInfer，不含 drain） | +0.0% | +0.0% |
| 約 1 s，P→D（FluidPD） | +0.1% | +0.02% |
| 約 12 s，D→P drain（FluidPD） | +1.25% | +0.2% |
| 約 40 s，重載＋暖機（DuetServe 量的 Dynamo） | +4.2% | +0.7% |
| 約 300 s，數分鐘級（DistServe／Arrow 引用） | +31% | +5.2% |

- 這個近似**沒有算**翻轉決策前那段時間的錯誤配比，也沒有算期間堆積的 backlog 與 SLO 違規。實際損失會比表中高。

**反應延遲（偏移發生 → 新配比生效）。**

| 做法 | 決策 | 執行 | 合計（推估） |
|--|--|--|--|
| 整卡翻轉，權重常駐 | 偵測與確認：Dynamo 預設 interval 5～180 s；FluidPD 要連續 N_persist 個 interval 成立再加 cooldown | P→D 約 1 s；D→P 要 drain decode：約 out×TPOT，(a) 256×22 ms≈5.6 s、(b) 512×21 ms≈11 s，與 FluidPD 的「最多 12 s」一致 | 數秒到數分鐘 |
| 整卡翻轉，要重載 | 同上 | 約 40 s 到數分鐘 | 40 s 以上 |
| 零頭卡重切 SM | 可以每個 iteration 決定（DuetServe <1 ms） | stream 同步，微秒級（MuxWise）。卡上正在 decode 的 request 不用 drain，只是 TPOT 改變。**前提**是每種切法的 CUDA graph 都已在該分區 stream 上 capture 好（MEASURE X3：在一般 stream capture 的 graph 不受分區限制），所以要預建 layout，代價是記憶體（MuxWise：每組 green context 44 MB，graph pool 未量） | 毫秒級 |
| 零頭卡 colocate | 不用決策，排程器每步自然分配 | 0 | 0 |

**觀察。**
- 漂移寬到跨過好幾個整數格時，只靠零頭卡不夠：一張卡最多只能補 1 個實例的量。例如 30B 16 卡全範圍是 10.9%～11.9%。這時一定要翻轉。
- 零頭卡（切分或 colocate）的價值在於補翻轉之後剩下的那個小數零頭：3.2% → 約 1%。
- 這個角色 colocate 也能做，而且反應時間是 0。切分只在 S_SLO≥colocate 時多拿約 0.4～1 個百分點。

## 假設與常數（全部列出，方便重算）

**常數。**
- α=0.8：decode 每步目標是 0.8×tight TPOT。
- KV 預留：0.9×max_total_num_tokens。
- prefill p90 的近似：TTFT＝S＋10 ms＋2.3·W_q＋湊批等待。
- 切分：decode 慢 2.0 倍、prefill 份額 0.54（48|84 實測）；64|68 外插為 1.72 倍／0.45。
- 時間分配切換開銷 3%。
- 翻轉的 goodput 損失＝次數×T_flip/(M×週期)。

**SLO 門檻。** 取 A0 tight（7.5×TTFT_solo、7.5×TPOT_solo）：
- 30B：(a) 315 ms／27.1 ms，(b) 148／26.5。
- 8B：(a) 359／30.4，(b) 134／30.0。

**模型假設。**
- 實例容量與 TP 成正比，P、D 的 TP 效率相同。所以 TP 只透過實例數 M 影響取整。
- 實際 TP 效率不同時，可以用異質 TP（例如 Arrow：P 用 TP1、D 用 TP2）把取整粒度降到 1 張卡。
- KV 傳輸成本忽略。30B (a) 每個 request 約 200 MB，NVLink 約 0.5 ms。
- KV dtype 照 A0 的 `kv_cache_dtype=auto`。容量直接取 server_info 的 max_total_num_tokens。
- 8B 的 prefill 時間（34.5 ms）是從 TTFT_solo 扣開銷推出來的，不是直接量的。
- 8B 的切分干擾沿用 30B。
- decode 在 bs>128 的時間是外插；8B 的 J(bs) 跳階在 bs>256 之後的數字也是外插。
- 長度漂移是 (a)／(b) 兩種負載的混合，沒有連續的長度分布；漂移形狀是正弦。

## 限制

- **A0 colocate 與 PD 的絕對值不能直接比。**
  - C_P、C_D 是 microbench 推的，沒有 HTTP、tokenizer、排程的開銷。A0 是端到端 serving。
  - 30B (a) 的「colocate 每卡 17.2 > 理想 PD 15.7」，可能是 PD 的 C* 被低估（α=0.8 太保守），也可能是 PD 本身在這個負載下真的不划算。要用真的 PD serving 才能分辨。
  - 30B (b) 的 A0 被 max-running 128 卡住，所以 colocate 比較吃虧（r＝0.76）。
- **切分的 S_SLO 只有一個實測點（48|84，30B）。** 64|68 是外插，「任意切法」那欄是樂觀上限。8B 完全沒量。
- 切分卡上 decode 的 TPOT 比整卡 decode 實例差約 2 倍。表中已經用縮小 bs 的方式守住 SLO，但卡內並行的尾延遲（MEASURE 的雙峰）沒有建模。
- 翻轉成本是文獻在別的硬體與模型上量的（A800、H100、H20），換到 H200＋SGLang 0.5.19 沒有驗證。
- 沒有投 job。若要驗證，最小的實驗是：30B 單卡、green context 64|68 與 96|36 兩個切法，量「守 TPOT 下的 decode 最大 bs」與並行 prefill 吞吐。約 2 SU，等使用者決定。
