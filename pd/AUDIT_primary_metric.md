# 稽核：被副指標或自訂判準否決、沒有用主指標驗過的線（2026-12-04；0 SU）

- 範圍：同卡 PD（H200 主線、mini／V100 移植）的所有「不成立／關／暫停／不做／否」項目，加上 vPower 前半段 S 系列與 M6 的簡短分類。
- 主指標：`pd/SCOREBOARD.md` v1，也就是 DistServe 派的逐 request 達標：TTFT ≤ k·TTFT_solo(L) 且 TPOT ≤ k·TPOT_solo，k＝7.5（tight）／10（loose），goodput 取 ≥90% 達標的最大 rate。副指標是 Sarathi 派的 P99 TBT 容量。FINAL v3 另有 joint、deadline 等家族（`pd/SCENARIOS.md`）。
- 本稽核沒有投 job、沒有連 nano4，只讀本機檔案、跑本機 python。行號以 commit 9c54cb8 為準；MEASURE.md 會被另一個 agent 改，行號可能位移，所以同時寫節名。
- 標記：【已證】＝本次重算，或帳本已量到；【推論】＝由數字推出，沒有獨立驗證。

## 0. 摘要

1. **方向偏誤確實存在，而且不只在 (a)。** 【已證】把 FINAL v3 四個負載的逐 request 失敗原因拆開（第 3 節）：
   - pd_prio_go 在 (a)(b)(d) 的 v1 失敗 **100% 來自 TTFT**。在交叉點附近，TPOT 的 p99 只到門檻的 70～79%。
   - (c) 不同：PD 在 4～4.5 req/s 是 TTFT 和 TPOT 一起失敗，TPOT 沒有餘裕。
   - 換句話說，在 4 個負載中的 3 個，PD 用 decode 的餘裕換到一個主指標不計分的 P99 TBT 優勢，而主指標卡在 TTFT。
   - 讓出、P6、功耗回饋是往**計分的方向**（TTFT）推，卻用**不計分的軸**（P99 TBT 變差）否決。這是判準錯位，不是方向錯。
   - 「decode 當受害者」的 microbench 系列（在途深度、著色、施壓者限流、Y 有界讓路、Orion 閘門）是往**不計分的方向**（保護 decode）優化。它們不是用 P99 TBT 否決的，判準本身合理，但對 (a)(b)(d) 的 goodput 沒有直接幫助。
2. **FINAL v3 只報了 k=7.5，SCOREBOARD v1 規定 k=10 也要報。** 【已證】補算 k=10：
   - (b) PD 24.52 對 mixed4096 24.43（+0.4%，平手）。k=7.5 是 −14.6%。
   - (c) PD ≥4.5 對 3.64（≥+24%）。**但這是刀口**：PD 在 r4 與 r4.5 都剛好 0.900（400 個裡失敗 40 個），多錯 1 個，交叉點就掉到約 4.0，也就是對 mixed 約 +10%。
   - (b) 兩臂都在同一個 24～26 的網格區間內穿過 90%，所以「平手」是網格解析度下的平手。
   - (a)(d) 的網格上限不夠，判不出。(d) @99% PD 6.71 對 5.43（+24%）也是刀口：n=600 下 4 對 6 個失敗。
   - 所以「(b) PD 輸 15%」只在 tight 成立。
3. **mini／V100 的 prefill 送出量 pu 是用副指標選的。** 選法是 decode 並行 p99 ≤ 5·T_iter，也就是 Sarathi m=5（`pd/PD_PARAMS.md:11`）。【已證】但 PD 在 APU (a) 的 TPOT p50 只有 18～23 ms，門檻是 130 ms；失敗全部是 TTFT。V100 上 pu=256 的單獨吞吐只有整個 prompt 一次送的 56～60%，tail16 再扣 7～18%，而 V100 (a) 在 k=10 只差 −6～−7%：**V100 是真正可能翻盤的平台**，又不花 nano4 SU。APU 上 pu 加大只換得到 +18～27% 的並行 prefill，救不回 −59%。
4. **A 類重算（單一 rate 的達標率，只有舊 harness 的 r13）：除了讓出族，沒有翻盤的。**讓出族在主指標下方向翻轉（k=1 從 0.925 拉到 1.000），但只有單一 rate，goodput 要等 pyhook42。 pd_dyn、GIL 交接、spread40＋overlap、功耗回饋的判定在主指標下都維持。P6 α=0.5 在主指標下比 pd_prio_go 好（0.979，pd_prio_go 跨 job 是 0.877～0.930），但不比 mixed 好（1.000），所以結論不變。
5. **最值得重開的（第 5 節）：**
   - ① pyhook42 的 SLO 餘裕讓出補做 (b)(d)，並加 (c) 當不退步檢查；
   - ② mini／V100 的 pu 改用主指標重選；
   - ③ 一個 process＋full prefill graph（TTFT 方向，上限約 −27 ms）；
   - ④ FINAL v3 的報表補上 k=10；
   - ⑤ 預先登記、但從沒跑過的對稱調參空間（A0.md:1122）。

## 1. 方法

**單一 rate 的重算（A 類）**
- 用 `src/pd/score.py` 的 `solo_vals`／`load` 語意：去頭尾各 10%，TPOT＝itls 平均。
- 先重現 cc0b154 的表：851325 pd_prio_go 0.925／0.979、kY1 1.000，數字完全相同。
- 每列另外算「只看 TTFT 的失敗數」與「只看 TPOT 的失敗數」。
- 門檻取同 job g0 的 mixed4096 solo。job 內沒有 mixed 臂的（851110、851135、852001、852957、851602、852831，共 10 臂），借 851325 g0 的 solo（42.5／3.62 ms），並用 851425 的 41.9 ms 對這 10 臂全部重算一次：達標率變動 ≤0.009，排名不變。
- P6 v2 α=0.5：帳本寫 98.4%，本表 0.979。差別在去頭尾：不去頭尾重算是 0.983，與帳本一致。
- error／空 itls 的 request 數：851325 系列 0。(c) 的 852615／852616 每臂都是同樣的 142 個 index 為空（bench 產物，各臂相同），兩種分母都算過，排名不變。

**FINAL v3 的失敗拆解與 k=10（第 3 節）**
- 用 `src/pd/score_multi.py` 的語意：不去頭尾，TTFT_solo 依 L_in 內插，ref＝同 job g0 的 mixed4096 solo。k=10 直接跑 `V1_K=10 score_multi.py`。

**mini／V100**
- 複製 `pd/pdscore.py`（凍結版）到暫存區，只多印每個 rate 的 TTFT／TPOT 失敗數，沒有改計分。

**雜訊帶**
- pd_prio_go 在 (a) 13 req/s 的 tight 達標率，跨 job、跨節點是 **0.877～0.930**：
  - 851325 0.925、851110 0.930、852950 0.880、851778 0.880、852957 0.881、852001 0.877、852615 0.880；
  - FINAL v3 883011（pyhook41，不去頭尾）0.892。
- 跨 job 比較的差距若沒有超出這個範圍，就記【推論】或「無法區分」。

## 2. 盤點與分類

### 2.1 serving 層的系統改動（優先）

| # | 項目 | 當初的判準（指標與門檻） | 出處 | 有沒有用主指標驗過 | 類 |
|--|--|--|--|--|--|
| 1 | 拉高 prefill 份額：優先權 kBeq／kBgt、讓出 k、觸發 T | TTFT p50 ≤1.2× mixed，且 P99 TBT 明顯優於 mixed，即要落在曲線外 | MEASURE:2796「prefill 排隊／在途時拉高 prefill 份額」，判準在 2832；851325、851425 | 舊版事後重算過，但只有 r13 一個 rate（cc0b154，MEASURE:5385）；最終版 (a) 網格正在跑（pyhook42，MEASURE:5419）；(b)(c)(d) 沒有 | A（已重算）→ 未完成部分轉 B1 |
| 2 | Pareto 前緣：讓出 k＝∞／4／2／1、完全暫停 | 前緣交錯；在 r13 用 tight 達標率判「追平沒超過」 | A0.md:911；852615、852616 | 單一 rate 的達標率【已證】；goodput 沒有 | A（第 4 節補 k=10 與失敗拆解） |
| 3 | P6 v1（逐步選 PD／colocate） | 崩潰、TTFT 2.5 s | MEASURE:2877；851537／566／602 | — | C（實作錯誤；重算 att 0.000，失敗兩邊都有） |
| 4 | P6 v2（整段互斥） | 「≥ mixed 且 TBT 更好」；α=0.5 的 P99 TBT 53.5 ms 等於 mixed，TTFT p50 1.79× | MEASURE:2906；851655 | 帳本有寫 98.4%，但沒拿來判 | A |
| 5 | pd_spread40＋overlap | TTFT p50 沒有改善（143 對 147 ms，跨 job） | MEASURE:2742；851135 | 沒有（smoke 只有 300 req）；同 job 對照在 852001 | A |
| 6 | 功耗回饋 650 W | 讓出只觸發 12 次，等於沒加；後來查出是 done 旗標 bug | MEASURE:3074、3232；851778 | 無效臂 | B4（重算只用來確認與 PD 重合） |
| 7 | GIL：bucket 加密 `_kE`／交接 0.5 ms `_kG500` | TTFT p50、P99 TBT | MEASURE:3243；852950 | 沒有 | A（`_kE` 已採用） |
| 8 | 兩個 process（去 GIL）／一個 process＋full prefill graph | 「空檔只佔 prefill span 7 pp，是上限」→ 不建議大改；後來改成有條件 | MEASURE:3290 段末、4967「0 SU 的結論」因素 3a／3b | 沒有；TTFT 是推估 | B3 |
| 9 | pd_dyn v1 serving | TTFT p50／P99 TBT／TPOT 都不比 pd_prio_go 好 | MEASURE:3297；852957 | 沒有 | A |
| 10 | pd_dyn v2（層間換分區） | 上限 microbench 的 prefill 只快 −2%～+9%，沒到 15%；harness 頂在 695 W | MEASURE:3340；853058；REPORT §11 | 不適用（microbench） | B5 |
| 11 | 「立刻合併」 | 最多省 6 ms，先不做 | MEASURE:2740；851110 | 沒有 | B6 |
| 12 | 干擾階段第 3 步：功耗回饋、限制 decode 頻寬、依佇列切 decode SM 數 | 判準「prefill 拉長 ≤1.15 且 TTFT 接近 mixed」；因為封頂 microbench 判「只能拿 decode 換」而沒做 | ARCH_PLAN:109-113；MEASURE:3031「干擾階段 2」；3101「缺口 1」更正了封頂結論 | 沒有 | B（併入 B1，同一族「decode 讓資源給 prefill」） |
| 13 | Orion 型閘門（decode 在跑時擋 prefill MoE） | 預先登記「要落在 TTFT–TBT 曲線外」；建議不做 | MEASURE:5150，判準 5252 | 沒有 | C（方向與主指標相反，見 2.4） |
| 14 | 有界讓路 Y（FA3 tile 級）／逐 phase L2 策略 | decode attention p99；L2 那半在封頂 harness 判 | MEASURE:4438（superseded 註記） | 不適用 | C（保護 decode，方向與 (a)(b)(d) 的瓶頸相反；只對 (c) 可能有用） |
| 15 | P5（多個 prefill 同時在途） | 機率性 IMA | MEASURE:1777、2287；A0.md:811 | — | C（正確性；方向是 TTFT，是對的方向，保留重啟條件） |
| 16 | 延後釋放第一輪 | PD＋EAGLE3 越界 | MEASURE:3740 | — | C（正確性；第二輪已採用） |
| 17 | PD 內切 chunk：只切／pyhook38／39 | v1 達標率（單點估）、(c) TTFT p50 | MEASURE:3979、4118、4161 | 主指標的單點估計；最後由 pyhook41 FINAL v2／v3 的 v1 網格定案 | C |
| 18 | overlap（go 對 g） | v1 goodput | 851817（MEASURE:3152）；SCENARIOS (c) 885371 | 已驗：(a) 14.17 對 14.00（g 略高 1.2%）、(c) +1.2% | C；註：overlap 是用 TTFT 換 TPOT，方向不利 (a)(b)，但量級在雜訊內 |
| 19 | 原生 SGLang PD、ngram、gamma | v1／joint／Sarathi／deadline | SCENARIOS:74 | 已驗 | C |
| 20 | pdspread40（分區） | v1 goodput | A0.md:827 round K | 已驗 | C |
| 21 | 不同步並行（A1 前置） | 輸出一致性 | MEASURE:721、1021 | — | C（正確性） |
| 22 | decode 當受害者的 microbench 系列：在途深度、記憶體著色、不對稱著色、施壓者限流 | 各自預先登記的 microbench 判準 | MEASURE:4485、4609、4770、5280 | 不適用 | C（判準本身合理），但優先序要降，見 2.4 |
| 22b | X3（續八）A：decode 固定 40 SM，prefill 限 SM（92／80／64）或每層 sleep | 效率 E；判「只是 decode TPOT 對 prefill 產量的旋鈕」 | MEASURE:2075；850381 | 不適用（695 W 封頂 harness） | C（方向是保護 decode；封頂的推論已被缺口 1 更正） |
| 22c | 零頭配比（多卡 PD 的小數 P:D，零頭卡切 SM） | 用「各自在 SLO 下的容量」推估，切分卡約抵 0.85 張整卡，與零頭卡改跑 colocate 同級 | `docs/fractional-pd-ratio-estimate.md`；REPORT §7 末條 | 純推估（0 SU），分母已經是 SLO 容量 | C（不是副指標否決；要重開就要真的跑多卡） |
| 22d | A1（單卡 ConfluxServe 型）、A2（decode 主導錯層混合） | M3 閘門＜5%；ARCH_PLAN 依「重新耦合」原則降為參考 | MEASURE:5-33；ARCH_PLAN「依原始出發點分類」 | 不適用（原則＋microbench 閘門） | C |
| 22e | mini 階段 0：雙行程＋HSA_CU_MASK、雙 context 對雙行程 | CU mask 讓 decode 與 prefill 都變差（被支配）；雙 context 依中位數／吞吐選定 | `pd/README.md:396-410`、`:297-313` | 不適用（機制 microbench） | C |
| 23 | mini／V100：prefill 送出量 pu／tail／gate | decode 並行 p99 ≤ 5·T_iter（Sarathi m=5），之後才取 prefill 吞吐最高者 | `pd/PD_PARAMS.md:5-14`、`pd/README.md:459`、`:720`（V100 R 節） | 沒有：pu 512／1024 的計分沒量 | B2（失敗拆解見第 4 節） |
| 24 | mini：關掉自適應切 chunk（消融） | v1 達標率 | `pd/README.md:563` | 已驗 | C |
| 25 | A0 預先登記的對稱調參空間（PD 側：分區 × 讓出 k） | — | A0.md:1122「尚未執行」 | 從沒跑過 | B1 |

### 2.2 kernel 微優化（判準是 kernel 時間，合理，C）

- X3：fused_moe config、warp_specialize、自寫 GEMV（MEASURE:2846）、雙份權重排列（2944）、L2 prefetch（2387）、PDL（2973）、v6 尾段、深環、暫存器落地（2551）；X3 小結（2645）。
- A4 共用權重 tile（MEASURE:4271；同步消費後最好只等於 M）。
- M1～M4 閘門、A2 前提（MEASURE:5-33）。
- DeepGEMM num_sms（608、2121）。
- 這些判準都是 kernel 或 microbench 時間，與 serving 計分無關，不用重開。

### 2.3 vPower 前半段（S 系列、M6）

這一段的研究對象是多租戶功耗隔離，主指標是延遲敏感租戶 A 的 E2E／ITL 與批次租戶的份額，不是 SCOREBOARD v1。只檢查判準是不是用該研究自己的主指標：

| 項目 | 判準 | 判定 | 類 |
|--|--|--|--|
| S5 prefill 准入 budget（README:530） | ITL 尾巴換 TTFT ×10、吞吐 −11% | 系統已淘汰（pdmux eager、4B）；方向是犧牲 TTFT，用主指標看只會更差 | C |
| S12 分區 vs 優先權（README:639） | ITL；`results/643531/rescore_paper_slo.txt` 已用 SLO 達標率重算（pd_prio att(2 s, 25 ms) 1.00，chunk 0.19～0.20） | 已驗 | C |
| S27 同時 vs 輪流（README:1096） | E2E ×5～×16（該研究的主指標）；「暫停，非關閉」 | 合理 | C |
| S28 反應速度 | 首次節流時間與 vf<800 | 合理 | C |
| S31 功耗額度 | E2E 無顯著差異 | 合理 | C |
| M6 通道感知回饋（README:241） | FFMA 情境沒觸發（canary 每 100 ms、門檻 2%）；triad 有效 | 「沒觸發」是靈敏度問題，不是負結果；與 SCOREBOARD 無關 | C（若要重開：canary 改用 kernel 內時脈，M6c 已示範） |

### 2.4 方向偏誤：以「保護 decode」為目標、或以「P99 TBT 變差」否決的線

| 線 | 往哪個方向推 | 主指標下的瓶頸（第 3 節） | 判讀 |
|--|--|--|--|
| 讓出 k、觸發 T、完全暫停 | TBT → TTFT | (a)(b)(d) 是 TTFT | 被否決的原因是 TBT 變差，但主指標要的正是這個方向。**這條該重開**（B1，(a) 已在跑） |
| P6 α>0 | 同上 | 同上 | 主指標下介於 PD 與 mixed 之間（第 4 節），結論不變 |
| 功耗回饋 | 同上（decode 讓出） | 同上 | 無效臂；serving 不是功耗綁（缺口 1），預期小 |
| Orion 閘門、Y 有界讓路、在途深度、著色、施壓者限流、bounded yield | TTFT → TBT（保護 decode） | 只有 (c) 是 TPOT 綁 | 12-01 以後 microbench 的主力都在這個方向；對 (a)(b)(d) 的 goodput 推論沒有直接幫助。要做也只該以 (c) 為目標 |
| overlap（go） | TTFT → TPOT | (a)(b) 是 TTFT | 已驗，量級在雜訊內（g 對 go +1.2%） |
| mini／V100 的 pu=256 | prefill 吞吐 → decode p99 | APU／V100 的 (a)(d) 全是 TTFT | **該重開**（B2） |

## 3. FINAL v3 的失敗原因拆解（0 SU，逐 request）【已證】

### 3.1 k=7.5（tight），交叉點附近

失敗數是「TTFT 超標」／「TPOT 超標」的 request 數；TPOT p99 是逐 request TPOT 的 p99，括號內是門檻 7.5·TPOT_solo。

| 負載 | 臂，rate | n | 達標 | TTFT 失敗 | TPOT 失敗 | TPOT p99（門檻） |
|--|--|--:|--:|--:|--:|--|
| (a) 883011 | pd_prio_go r12 | 1000 | 0.959 | 41 | 0 | 16.1（27.1） |
| | pd_prio_go r13 | 1000 | 0.892 | 108 | 0 | 19.7（27.1） |
| | pd_prio_go r14 | 1000 | 0.869 | 131 | 0 | 18.5（27.1） |
| | mixed4096 r16 | 1000 | 0.795 | 2 | **205** | 31.2（27.1） |
| | mixed4096 r17 | 1000 | 0.632 | 0 | **368** | 30.3（27.1） |
| | PD+E3 r16 | 1000 | 0.782 | 218 | 0 | 17.5（27.1） |
| (b) 866941 | pd_prio_go r20 | 1000 | 0.946 | 54 | 0 | 16.0（26.7） |
| | pd_prio_go r22 | 1000 | 0.840 | 160 | 0 | 18.4（26.7） |
| | mixed4096 r26 | 1000 | 0.541 | 459 | 0 | 19.7（26.7） |
| | PD+E3 r22 | 1000 | 0.830 | 170 | 0 | 16.0（26.7） |
| (c) 866942 | pd_prio_go r3.5 | 400 | 0.930 | 17 | 11 | 29.7（28.2） |
| | pd_prio_go r4 | 400 | 0.723 | 83 | 57 | 30.6（28.2） |
| | mixed4096 r3.5 | 400 | 0.890 | 0 | 44 | 31.9（28.2） |
| | mixed4096 r4 | 400 | 0.350 | 3 | 260 | 51.6（28.2） |
| (d) 883051 | pd_prio_go r8 | 600 | 0.893 | 64 | 0 | 20.5（26.0） |
| | pd_prio_go r9.5 | 600 | 0.837 | 98 | 0 | 22.1（26.0） |
| | mixed4096 r8 | 600 | 0.908 | 55 | 0 | 21.9（26.0） |

讀法：
- **(a)**：PD 只輸在 TTFT，TPOT 留有約 27% 的餘裕；mixed 反過來只輸在 TPOT。兩種排法卡在不同的約束上。
  - 【推論】一個「TPOT 有餘裕就讓 prefill」的規則（pyhook42），理論上可以落在兩者之間，甚至超過兩者。
  - 不能用「沿著 TBT 曲線移動」否決它，因為 v1 根本不計 P99 TBT。
- **(b)**：PD 與 mixed 都輸在 TTFT。PD 的 TPOT 還有約 31% 的餘裕，**完全沒有被利用**；(b) 的讓出從來沒有量過。
- **(c)**：PD 的 TTFT 和 TPOT 都在破，TPOT p99 已經超過門檻。讓出會更糟：852615 r4 的 kY1 0.726、kZ 0.558，PD 是 0.894（第 4 節）。
- **(d)**：PD 只輸在 TTFT（短 prompt 排在長 prefill 後面），TPOT 有約 15～21% 的餘裕，比 (a)(b) 少。

### 3.2 k=10（loose）的 v1 goodput：FINAL v3 沒有報【已證】

用同一批檔案，`V1_K=10 score_multi.py`：

| 負載 | mixed4096 | mixed+E3 | pd_prio_go | PD+E3 | PD 對 mixed（@90%） | @99%：mixed／PD |
|--|--:|--:|--:|--:|--|--|
| (a) | ≥18 | 20.93 | ≥15 | 16.38 | 網格上限不夠，判不出 | ≥18／12.29 |
| (b) | 24.43 | 30.07 | 24.52 | ≥28 | **+0.4%（平手，兩臂都在 24～26 區間內穿過）**；k=7.5 是 −14.6% | 24.03／21.00 |
| (c) | 3.64 | 4.13 | ≥4.5 | 4.24 | **≥+24%**（刀口：PD 在 r4、r4.5 都剛好 0.900；多錯 1 個就約 +10%） | 3.51／3.50 |
| (d) | ≥9.5 | ≥9.5 | ≥9.5 | ≥9.5 | 判不出 | 5.43／**6.71（+24%，刀口：n=600 下 4 對 6 個失敗）** |

- SCOREBOARD v1 寫的是「k＝7.5（tight）與 10（loose）」。FINAL v3 的總表（SCENARIOS:17、REPORT §0）只有 tight。
- 早期的 A0 主比較有 loose 欄（A0.md:78-92），FINAL 系列沒有延續。
- 建議 REPORT §0 補一欄 loose。要判 (a)(d)，網格要往上延伸（見 B 類第 7 項）。

## 4. A 類重算結果（單一 rate，r13 為 (a) 13 req/s、r4 為 (c) 4 req/s）【已證】

| 項目 | job | 臂 | n（計分） | 達標 k=7.5 | k=10 | TTFT／TPOT 失敗（k=7.5） | TTFT p50 | P99 TBT | 同 job 對照 | 原判定在主指標下 |
|--|--|--|--:|--:|--:|--|--:|--:|--|--|
| 讓出曲線 | 851325 | pd_prio_go | 800 | 0.925 | 0.979 | 60／0 | 158 | 26.3 | mixed 1.000 | （cc0b154 已寫） |
| | | kBeq／kBgt | 800 | 0.939／0.948 | 0.988／0.984 | 49／0、42／0 | 153／150 | 28.8／27.2 | | 優先權略有幫助，在雜訊帶邊緣 |
| | | kY4／kY2／kY1 | 800 | 0.964／0.993／**1.000** | 0.994／1.000／1.000 | 29／0、6／0、0／0 | 138／113／96 | 36.6／41.6／45.5 | | **翻轉**：主指標下讓出越多越好，直到追平 mixed |
| | 851425 | kY1＋T1／T2／T4 | 800 | 0.999／0.975／0.909 | 1.000／0.995／0.984 | 1／0、20／0、73／0 | 116／145／166 | 42.1／40.0／27.7 | mixed 1.000、kY1 1.000 | 觸發門檻越高越差；T1 ≈ kY1 |
| Pareto (a) | 852615／852616 | k＝∞ | 800 | 0.880 | 0.969 | 96／0 | 169 | 27.9 | mixed4096 1.000 | |
| | | k=4／2／1 | 800 | 0.960／0.990／1.000 | 0.993／1.000／1.000 | 32／0、8／0、0／0 | 142／115／95 | 38.3／43.2／47.8 | mixed2048 1.000、chunk8192 1.000 | 同上 |
| | | 完全暫停 kZ | 800 | 1.000 | 1.000 | 0／0 | **68** | 73.1 | | TTFT p50 比 mixed（80）還低；TPOT p50 19.8 和 chunk8192（19.9）同級 |
| Pareto (c) | 852615／852616 | k＝∞ | 679 | **0.894** | 1.000 | 9／64 | 486 | 51.1 | mixed4096 0.667、mixed2048 0.670、chunk8192 0.594 | |
| | | k=4／2／1 | 679 | 0.865／0.829／0.726 | 1.000／1.000／0.973 | 0／92、0／116、0／186 | 416／361／316 | 69.5／79.8／89.8 | | (c) 讓出是負的，與 3.1 一致 |
| | | 完全暫停 kZ | 679 | 0.558 | 0.853 | 0／300 | 226 | 265.8 | | |
| P6 v2 | 851655 | α=0.5 | 800 | **0.979** | 1.000 | 17／0 | 142 | 53.9 | mixed 1.000、α=0 1.000（同 job）；pd_prio_go 跨 job 0.877～0.930 | 比 pd_prio_go 好（超出雜訊帶，跨 job【推論】），比 mixed 差 → 「最多打平 mixed」在 v1 下仍成立 |
| P6 v1 | 851602 | α=0.5＋S1 | 240 | 0.000 | 0.125 | 202／216 | 2,504 | 81.0 | — | 維持（實作問題） |
| pd_spread40＋overlap | 851135（smoke） | spread40go | 240 | 0.921 | 0.992 | 19／0 | 148 | 26.6 | 851110 pd_prio_go 0.930（同節點、不同 job） | 平手 |
| | 852001（同 job，nsys job） | spread40go 對 pd_prio_go | 800 | 0.879 對 0.877 | 0.970 對 0.963 | 97／0 對 98／0 | 178 對 174 | 30.9 對 28.8 | 同 job | 平手，維持 |
| GIL | 852950 | pd_prio_go | 800 | 0.880 | 0.961 | 96／0 | 169 | 26.4 | mixed 1.000 | |
| | | `_kE` | 800 | **0.936** | 0.989 | 51／0 | 159 | 26.1 | | +5.6 pp；已採用 |
| | | `_kG500` | 800 | 0.884 | 0.969 | 93／0 | 169 | 27.8 | | 無效，維持 |
| | | 兩者 | 800 | 0.932 | 0.989 | 54／0 | 163 | 27.1 | | 等於 `_kE` |
| pd_dyn v1 | 852957 | pd_prio_go | 800 | 0.881 | 0.968 | 95／0 | 170 | 26.3 | 同 job | |
| | | 目標 16.2／10.8／21.7 ms | 800 | 0.825／0.509／0.819 | 0.954／0.686／0.958 | 140／0、393／0、145／0 | 196／313／206 | 30.3／22.3／38.4 | | **維持**：主指標下三個目標都更差，而且失敗全在 TTFT |
| 功耗回饋 | 851778 | pd_prio_go 對 ＋650 W | 800 | 0.880 對 0.880 | 0.968 對 0.961 | 96／0 對 96／0 | 171 對 170 | 27.9 對 28.1 | mixed 1.000 | 無效臂（done 旗標 bug），重合 → B4 |
| （參考）py-spy 扭曲 | 852831 | pd_prio_go | 800 | 0.616 | 0.725 | 307／0 | 231 | 35.1 | — | 證實該 run 不可用 |

要點：
- **讓出族（1、2）是唯一在主指標下方向翻轉的。** 但所有證據都是 pyhook17／22 的舊版、單一 rate，而且 13 req/s 下 mixed 本來就是 1.000。goodput 要等 pyhook42 的 (a) 網格，(b)(d) 還沒有人量。
- **P6 v2**：851655 沒開 PFLOG，而 pyhook19 的在途判斷沿用 pyhook17 的 done 旗標（`src/pyhook19/sitecustomize.py:346、552`），所以 DRAIN／COLO 的時機可能受 3232 那個 bug 影響【推論，未驗證】。即使如此，它在 v1 下贏不了 mixed（1.000），所以不列為重開候選。
- **pd_dyn、spread40＋overlap、GIL 交接**：主指標下判定不變。
- **(c) 的 r4 有 121 個 request 計分時被排除**：去頭尾後的 800 個裡，itls 為空的 request 每臂都是同一批 index（不去頭尾時是 142 個），是 bench 的產物。分母換成 800（把它們算失敗）時，所有臂同比例下降，排名不變。A0.md 的 (c) 表沒有去頭尾，所以絕對值和本表不同（例如 PD 91.6% 對 0.894）。

## 5. B 類：只用副指標否決、沒有可重算的資料（要新實驗）

SU 的估法依帳本：4 卡同 job、約 25～30 分鐘、每點 1,000 request，約 80～110 SU（851817 約 81 SU；SCENARIOS 的 4 卡 job 每個約 100 SU）；單卡 smoke 約 7～12 SU。

| # | 項目 | 為什麼要重開 | 最小實驗 | 粗估成本 |
|--|--|--|--|--|
| B1 | **SLO 餘裕讓出擴到 (b)(d)，加 (c) 的不退步檢查**；同時補 A0.md:1122 預先登記但沒跑過的對稱調參空間（PD 側的讓出 k） | (b)(d) 失敗 100% 是 TTFT，TPOT 有 15～31% 餘裕（3.1）；(c) 讓出會掉（第 4 節）。pyhook42 只排了 (a) | 等 pyhook42 的 (a) smoke／正式結果；若臂 4（slack）≥ 臂 3（k=1），照同一份 jsrv42 跑 (b)、(d) 各一個 4 卡 job（mixed、pd_prio_go、kY1、_ks），網格往上延伸；(c) 只跑 pd_prio_go 對 _ks 兩臂，確認 slack 規則在 TPOT 綁時不讓。**注意**：FINAL v3 的 (b)(c) PD 臂是 `_kX3`（pyhook40，(b) 100% 判成切 chunk 模式、每批上限 4,096），(b)(c) 的 job 必須有同 job 的 pyhook41（`_kX4`）pd_prio_go 對照，不能拿 866941／866942 當對照 | (b)(d) 各約 100 SU；(c) 2 卡約 40 SU；合計約 240 SU。若 (a) 沒過，先停 |
| B2 | **mini／V100 的 pu、tail 用主指標重選（以 V100 為主）** | pu 的選法是 decode p99 ≤5·T_iter。PD 在 APU (a) 的 TPOT p50 18.5～22.7 ms 對門檻 130 ms；(d) 19.5～27.7 對 128；V100 (a) 10～37 對 53，(d) 8.6～45 對 52.6。失敗幾乎全是 TTFT（第 5 節 mini 表）。V100 上 pu 加大、tail 拿掉，prefill 單獨吞吐 4,870→8,070～8,670（+66～78%），tail16 還另扣 7～18%；V100 (a) 在 k=10 只差 −6～−7%，最有機會翻正。APU 上 pu256→1024 只有 718→909 tok/s（並行 B=8，+27%），救不回 (a) 的 −59%，只當旁證 | V100：microbench 掃 pu ∈ {512, 1024, 2048}、tail ∈ {0, 16}，量「decode 並行時的平均步時」與 prefill 吞吐（V100 上整個 prompt 一個單元時 decode 最長只等 124 ms，沒有 APU 的整段擋住），再用凍結的 SCOREBOARD v1 跑 (a)(d) 的 PD 網格，1 次重複。APU：只考慮 pu 512／1024＋tail 16。APU 的 pu 2048 或 tail 0 會讓每個 prompt 擋住 decode 一整個單元（(a) 7／7 步停 1,248 ms；(b) pu 512 tail 0 是 24／24 步），prefill 飽和時 TPOT 會接近一個單元的時間，不可行 | **0 nano4 SU**；V100 art 約 1～2 小時；APU 若要做，本機約 5～6 小時 |
| B3 | 一個 process＋full prefill graph（或兩個 process） | 判斷依據是「空檔只佔 prefill span 7 pp」，不是 TTFT 達標率。但 `_kE` 只讓 TTFT p50 −7%，達標率就 +5.6 pp（第 4 節）；4967 節的推估 full graph TTFT 平均約 −27 ms（ρ 0.65），兩個 process 約 −14～−17 ms | 先做 FA full-CG prefill metadata 擴充到 page 256 的可行性（讀碼＋單卡正確性），再做 (a)(b) 各 1 個 2 卡 job（pd_prio_go 對 full-graph） | 開發 1～2 天；smoke 約 10 SU；serving 約 2 × 45 SU，合計約 100 SU |
| B4 | 功耗回饋重跑（修好 done 旗標的 pyhook22 以後版本） | 原臂無效；方向正確（decode 讓出 → TTFT）。但缺口 1 顯示 serving 不是功耗綁（時脈只解釋 ×1.01～1.07），預期就是讓出的另一種觸發條件 | 若 B1 成立，再把功耗訊號當 slack 規則的一個輸入試一臂；不單獨開 | 約 25 SU（1 卡 smoke＋1 臂）；優先序低 |
| B5 | pd_dyn v2 上限在不封頂條件下重量 | REPORT §11：上限 microbench 頂在 695 W，serving 不封頂 | 照 MEASURE:3340 的 harness 降低 decode 的持續負載（或用 ÷spin 校正），再算同 decode 步時間下的 prefill 加速；v1 在主指標下已經更差（0.825 對 0.881），所以只有上限 ≥15% 才值得做 layer-wise 換分區 | 約 2 SU；優先序低 |
| B6 | 「立刻合併」 | 合併延遲 p50 6 ms，約佔 TTFT p50 的 4%；用主指標看，`_kE` 的 −7% 就有 +5.6 pp | 單卡 smoke，(a) r13 1,000 req，pd_prio_go 對 immediate-merge | 約 10 SU；可以併進 B1 的同一個 job 當第 5 臂 |
| B7 | FINAL 網格往上延伸，讓 k=10 判得出 | 3.2 的 (a)(d) 是 ≥ 界限 | (a) mixed 到 20～22、PD 到 17～18；(d) 兩臂到 11～13。可以併進 B1 的 (a)(d) job | 併入 B1 時不額外加 job；單獨跑約 100 SU／負載 |

**mini／V100 PD 的失敗拆解（B2 的依據）【已證】**：凍結的 pdscore 加印失敗數，rep1。

| 平台、負載 | rate | 達標 k=7.5 | TTFT 失敗 | TPOT 失敗 | TPOT p50（門檻） |
|--|--|--:|--:|--:|--|
| APU (a) | 0.10／0.15／0.20 | 0.958／0.887／0.642 | 10／27／86 | 0／0／0 | 18.5～22.1（130） |
| APU (d) | 0.2／0.3／0.4 | 0.904／0.733／0.571 | 23／64／103 | 0／0／0 | 19.5～23.6（128） |
| APU (b) | 0.8／0.95 | 0.946／0.471 | 13／127 | 0／0 | 54.9～62.1（128） |
| V100 (a) | 0.8／1.0／1.2 | 0.900／0.829／0.642 | 24／41／86 | 0／0／0 | 18.5～36.8（53） |
| V100 (d) | 1.0／1.4／1.8 | 0.892／0.829／0.729 | 26／41／65 | 0／0／0 | 16.9～39.5（53） |
| V100 (b) | 1.6／2.0 | 0.838／0.329 | 39／161 | 0／0 | 31.4～33.7（52） |

連 PD 贏的 (b) 也是只輸在 TTFT。所以在 mini／V100 上，decode 端的保護（pu 小、tail 16）是用 TTFT 去買一個 v1 不計分的 decode p99。

## 6. C 類（不用重開，一句理由）

- **P6 v1**：實作崩潰與 eager 慢路徑，不是指標問題。
- **pd_dyn v1、spread40＋overlap、GIL 交接 `_kG500`**：主指標重算後判定不變（第 4 節）。
- **原生 PD、ngram、gamma、overlap、pdspread40 v6**：FINAL v3 附屬各節與 round K 已用 v1 網格驗過。
- **切 chunk 系列（只切、pyhook38／39／40）、延後釋放第一輪**：前者已由 v1 網格定案（pyhook41），後者是正確性。
- **P5、不同步並行**：正確性與機率性崩潰；P5 是 TTFT 方向的點子，重啟條件照 MEASURE:2287。
- **Orion 閘門、Y 有界讓路、L2 策略、在途深度、記憶體著色、施壓者限流**：都是 microbench 內的判準，本身合理。但它們的目標是保護 decode，對 (a)(b)(d) 的 v1 沒有直接幫助；要做只該以 (c) 為目標，或在 B1 之後再排。
- **kernel 線（X3、A4、M1～M4、DG num_sms）**：判準是 kernel 或 microbench 時間。
- **S5、S12、S27、S28、S31、M6**：用的是各自研究的主指標（S12 已有 SLO 重算），或與 SCOREBOARD 無關。

## 7. 最可能翻盤的前 5 項與建議

1. **B1：(b)(d) 的 SLO 餘裕讓出。** 【推論】(b) 的 TPOT 餘裕最大（p99 18.4 對門檻 26.7），失敗 100% 是 TTFT；(a) 的舊版 k=1 在 13 req/s 已經從 0.925 拉到 1.000。
   - 下一步：等 pyhook42 (a) 的結果；若成立，(b)(d) 各一個 4 卡 job，(c) 跑 2 臂當不退步檢查。
   - 約 240 SU。
2. **B2：V100 用主指標重選 pu、tail。** 【推論】V100 上 pu 256 讓 prefill 單獨吞吐只剩 56～60%，tail16 再扣 7～18%；V100 (a) 在 k=10 只差 −6～−7%，k=7.5 差 −23%，最有機會翻正。APU (a) 的 TPOT 雖然只用到門檻的約 15%，但 pu 加大只換得到 +18～27% 的並行 prefill，救不回 −59%。
   - 下一步：V100 microbench 掃 pu／tail（看平均 TPOT，不看 p99），再跑 (a)(d) 網格。
   - 0 nano4 SU，V100 約 1～2 小時。
3. **補報 k=10。** 【已證】(b) 由 −14.6% 變平手（網格解析度內）、(c) PD ≥+24%（刀口：PD 在 r4／r4.5 都剛好 0.900，多錯 1 個就只剩約 +10%）。這不是翻盤實驗，是報表遺漏，但會改變 REPORT §0「吞吐（v1）colocate 加 EAGLE3 最強、PD 只在 (c) 贏」的措辭。
   - 下一步：REPORT §0 與 SCENARIOS 加 loose 欄；(a)(d) 要上延網格才判得出（B7，可併進 B1）。
   - 0 SU。
4. **B3：一個 process＋full prefill graph。** 【推論】TTFT 平均約 −27 ms（上限），對應的達標率增量依 `_kE` 的經驗可能不小；但要先解決 page 256。
   - 下一步：讀碼與單卡正確性。
   - 開發 1～2 天＋約 100 SU。
5. **B6：「立刻合併」併進 B1 當一臂。**
   - 約 10 SU。量級小（約 6 ms），但方向對、成本最低。

不建議重開：P6（v1 下贏不了 mixed）、pd_dyn（主指標下更差）、Orion 型閘門（方向與瓶頸相反）、功耗回饋（除非當作 B1 的一個輸入）。

## 8. 限制

- A 類全部是舊 hook（pyhook17～24）、(a) 13 req/s 或 (c) 4 req/s 一個 rate。mixed 在 (a) r13 本來就是 1.000，所以這些數字只能說「往哪個方向動」，不能算 goodput。
- 跨 job 的比較（P6 α=0.5、851135 smoke）以 0.877～0.930 的雜訊帶判讀，結論標【推論】。
- 第 3 節的「餘裕」是逐 request TPOT 的 p99 對門檻，不代表讓出以後 TPOT 一定守得住。讓出本身會推高 TPOT，(c) 就是反例。
- B 類的 SU 是依帳本既有 job 的量級粗估，不含失敗重跑。
- mini／V100 的拆解只用 rep1；兩次重複在 README 記為差 ≤2～3%。
- k=10 的 (c)、(d) @99% 落在刀口上（見 3.2），要再多一個網格點或重複趟才能定。

## 附錄：重現

- 暫存腳本只用到 repo 內的 `src/pd/score.py`、`src/pd/score_multi.py`、`pd/pdscore.py`，沒有改這些檔。
- 單一 rate：以 `score.solo_vals(<同 job g0 mixed4096 solo>)` 為門檻，對 r13／r4 JSON 去頭尾 10%，逐 request 判 TTFT、TPOT。
- FINAL v3 的 k=10：
  `V1_K=10 python3 src/pd/score_multi.py results/a0/<job>_g0/mixed4096_p256_v3.solo.json mixed=results/a0/<job>_g0/mixed4096_p256_v3.r*.json pd=results/a0/<job>_g2/*.r*.json ...`
  其中 job 是 fra1_883011、fpb1_866941、fpc1_866942、fsm1_883051。
- mini／V100：`pdscore.py --solo data[/s2]/s{1,2}solo_<w>_*rep1.jsonl --runs data[/s2]/s{1,2}grid_<w>_pd_r*_rep1.jsonl`，並在 attain 那一行旁邊多算 TTFT／TPOT 超標數。
