# BWA 的效果是不是頻寬效應？以及更直接的頻寬控制手段（2026-12-08）

- 範圍：單卡 H200（nano4），只做 microbench，不跑 serving。
- 程式：`src/pd/bwattr.py`、`src/pd/bwattr_k.cu`、`src/pd/bwattr_nsys.py`；投遞腳本 `jobs/bwattr.job.sh`。全部是新檔，舊 harness 不動。
- 起因：`docs/bandwidth-control-novelty-check.md` 軸 C 判定 BWA 不能自稱「頻寬控制」。理由有二：pm 階是時間上的 duty pacing；也從沒量過它有沒有降低 prefill 的 DRAM 流量，decode 的收益是否經由頻寬而來也沒驗證。
- 標記：【已證】＝本 job 或引用 job 的量測；【推論】＝由量測推出、沒有直接量；【讀碼】＝讀原始碼。

---

## 0. 既有證據（引用，不重跑）

| 問題 | 結論 | 出處 |
|--|--|--|
| 受害者損失由什麼決定 | 施壓者在**重疊時實際送出**的 GB/s。token bucket 與「比較輕的 kernel」在同一個臂內速率下，落在同一條曲線上 | 962035（`MEASURE`「只切流量」第 4 點） |
| 串流施壓者限流的交換率 | 受害者多拿的 GB/s ÷ 施壓者讓出的 GB/s＝0.79～0.88（< 1），合計頻寬隨上限下降 | 962035 |
| 平滑 vs 突發（同平均速率） | 3000 GB/s 時平滑較好；2000 時 moe 受害者反而是突發較好 ⇒ 沒有單一機制 | 970823（G1b 第 2 點） |
| 施壓者 CTA 減半 | 受害者變快，但施壓者掉得更多，J 下降 | 970823 |
| 用 SM 數限 pmoe（fused_moe M＝2048） | 只有剩 16 SM、慢 5 倍時合計才上升；moe 受害者四種組合都更差 | 962527 E1 |
| pmoe 的干擾來源（分解） | s8x4｜pmoe 是 DRAM＋時脈；v6｜pmoe 是**時脈**；moe｜pmoe 是**駐留**（每 SM 2 個 110 KB block）；單一來源損失不可加（÷L＝1.1～5.5） | 971385（「干擾分解」） |
| pmoe 組合離 BW-only 上限 | 加長梯子最佳固定點仍差 30～36% ⇒ 缺口不在頻寬端 | 971569（G2b 第 3 點） |
| 不用 smem 的施壓者 | 讓用大 smem 的受害者等 carveout 重設 100～300 µs | 971385、971459 |
| 記憶體 coloring | 把施壓者關進一色，受害者更差，施壓者也掉 7～9%；單側 40 SM 只有約 2.48 TB/s | 961938、961296 |
| 逐 phase L2 策略 | 真實 prefill kernel 對 L2 策略不敏感（封頂條件下） | 893689 |
| green context 與 graph | graph 必須在該 green-context stream 上 capture 才會受限 | 971803、971857 |

所以先驗是：真實 pmoe 對真實 decode kernel 的干擾，**多半不在頻寬端**。但這些結論都來自隔離的單一 kernel（s8x4／v6_128／moe_128 對 pmoe）。本次補上：
- 完整的一層（attention＋GEMM＋MoE），prefill 2048／8192、decode bs 32／128；
- serving 用的 pacing 機制本身（層級 pace＋mark）；
- 能拆開「時間份額」與「位元組」的對照組；
- 依「是否與 prefill 重疊」分開計時的 decode 層時間。

## 1. 為什麼 pm 梯子本身判不出機制（先寫死）

在每層 duty pacing 下，prefill 的時間份額、平均 GB/s、平均功耗（時脈）三者都和 duty 一起等比例變。所以「decode 損失對 pm 階」的曲線，**任何一種機制都能擬合**，不能用它判機制。要拆開只能靠兩件事：
1. **同一個 duty 下的雙胞胎對照**（時間份額相同，位元組或計算不同）；
2. **條件化計時**：把 decode 層分成「整段落在 prefill 工作期間（on）」與「整段落在 prefill 睡眠期間（off）」。

## 2. 設計（`src/pd/bwattr.py` 檔頭有完整說明）

**一層的 kernel**：random FP8 權重、真實形狀，沒有載模型。
- prefill 層 P(T)：per-token-group fp8 quant＋DeepGEMM qkv、FA3 varlen causal T、quant＋DeepGEMM o、Triton fused_moe fp8 M＝T（均勻 top-8）。
- decode 層 D(bs)：同樣四段，M＝bs；FA3 decode ctx 2048（page 1）；fused_moe 用真實 top-k dump、tuned config。
- 兩個 phase 用各自的權重。

**decode**：8 層一個 CUDA graph，放在優先權 −1 的整卡 stream，連續 replay。每層前有 1-thread stamp kernel，把 %globaltimer 寫進 device ring。

**prefill**：每層一個 graph。host replay 後發 pace＋mark，和 pyhook43 的 layer pacing 相同；最多 4 層在途。pace／mark 會打時間戳：層開始、工作結束（＝睡眠開始）、睡眠結束。

| 施壓者 | 內容 | 拿來分什麼 |
|--|--|--|
| P2048、P8192 | 真實 prefill 層 | 主角 |
| LB2048、LB8192（低位元組雙胞胎） | 同一層，但 fused_moe 把每個 token 都路由到 expert 0～7（37.7 MB 權重，L2 放得下）：kernel、grid、smem、FLOPs 都相同，DRAM 位元組少很多 | 保留計算／駐留／時脈，拿掉位元組 |
| BT2048、BT8192（位元組雙胞胎） | 不做計算。把真實層依 ncu 時間軸切段（每段 ≥ 20 µs），每段用一個 `k_bt` 以該段的單跑速率搬同樣的 DRAM 位元組（per-warp token bucket）。每 block 保留 110 KB smem（每 SM 2 個、block 壽命短），讓 carveout 與真實 prefill 一樣 | 保留位元組與時間輪廓，拿掉計算 |
| BTc05、BTinf（T＝2048） | 位元組雙胞胎的半速版／不限速版 | 補「損失對臂內 GB/s」曲線 |
| P(T)@P92／P64s／P40 | 真實層 capture 在 92／64／40 SM 的 green context（組別同 yld_g2b）；FA3 sm_margin＝132−K；DeepGEMM num_sms＝K | Task B：SM 上限 |

**階**
- duty d＝1／0.85／0.70／0.55／0.40：相對模式，就是 BWA 的 pm 階。
- 位元組預算（Task B）：睡到 mark＋bytes_layer／R。R＝0.55、0.40 × P2048 單跑的層內 GB/s；P2048 與 P8192 用**同一個絕對 R**。

**每臂量什麼**（0.8 s；3 個 rep；順序隨機，每 12 臂插一次 decode 單跑參考）
- decode：全部層、on 層（≥ 90% 與 prefill 工作重疊）、off 層（≤ 10%）的平均／中位數層時間；暴露率＝重疊時間 ÷ decode 時間；p99。
- prefill：每秒層數、忙碌比例、實現 duty。
- nvidia-smi：SM 時脈、功耗、reasons（100 ms）。

**位元組**
- 主要：ncu 對每個 unit 單跑量每個 kernel 的 DRAM 讀／寫、時間、L2 hit、grid、smem、achieved occupancy。臂內 prefill GB/s＝每秒層數 × 每層 ncu 位元組。BT 的位元組由構造決定。
- 交叉驗證：nsys `gh100-ct` 10 kHz GPU metrics。這是全卡 PM 取樣，分不出 P 和 D，只拿來核對「全卡 DRAM 頻寬 ≈ D 的份＋P 的份」。
- **拿不到的**：並行時的 per-kernel 位元組與 L2 hit。ncu 會序列化 kernel，所以 L2 hit 只有單跑值。nano4 沒有 `dcgmi`。

## 3. 預先登記（送正式 job 前 commit，commit 時間為證）

定義
- T_v＝decode 單跑平均層時間 ÷ 臂內平均層時間（同 rep 的 D 參考取平均）；L＝1−T_v。
- L_on＝1−（單跑中位數 ÷ on 層中位數）；L_off 同理用 off 層。
- e＝暴露率；T_l＝prefill 臂內每秒層數 ÷ 同 unit 不限速單跑的每秒層數（SM 上限的 unit 改用整卡 P(T) 當分母）。
- 每格取 3 個 rep 的中位數。判定以 bs × T 四格（bs 32／128 × T 2048／8192）為單位。

**Q1：pacing 是靠減少暴露，還是降低重疊時的強度？**（P 家族）
- 「只減暴露」：對所有 d ≥ 0.40，L_on(d) 都在 L_on(1) 的 ±15%（相對）內，而且 L_off(d) ≤ 0.05。
- 「也降強度」：L_on 隨 d 下降、單調，而且在 d＝0.40 比 d＝1 低 > 15%。
- 其餘記「無判定」。
- 另報 L 對 e 的線性度：L(d) ≈ e(d)·L_on(1)＋(1−e(d))·L_off，誤差 ≤ 0.03 記「暴露模型成立」。

**Q2：重疊時的傷害走哪條通道？**（主判定，d＝1，每格各判一次）

令 r_BT＝L_on(BT)／L_on(P)、r_LB＝L_on(LB)／L_on(P)。

| 判定 | 條件 |
|--|--|
| **頻寬主導** | r_BT ≥ 0.7 且 r_LB ≤ 0.3 |
| **計算／駐留主導** | r_LB ≥ 0.7 且 r_BT ≤ 0.3 |
| 混合 | r_BT ≥ 0.3 且 r_LB ≥ 0.3 |
| 兩者都不重現 | r_BT < 0.3 且 r_LB < 0.3（交互作用或時脈） |
| 其餘 | 無判定 |

- **操弄檢查**（不過就把該格標「操弄不足」，不判）：
  - LB 的 ncu 位元組 ≤ 0.5 × P；
  - BT 單跑層時間在 P 的 0.8～1.25 倍內；
  - BT 臂內實際 GB/s 也要報出，和 P 的臂內 GB/s 比（token bucket 在競爭下守速率，P 不會，見 962035 第 4 點）。
- **時脈**：臂內 SM 時脈中位數比單跑低 > 3% 時標「時脈混淆」，另報 ×（MHz_arm／MHz_alone）校正後的值，判定以原始值為主。
- 先驗（引用 971385）：moe 部分偏駐留、v6 偏時脈，所以預期 r_LB 不小。

**Q3：損失是否跟著位元組走（跨 chunk）**
- 依形狀，P8192 層內的 GB/s 低於 P2048（attention 與 MoE 計算變 4 倍以上，MoE 權重位元組不變）。
- 頻寬通道預測：L_on(P8192)／L_on(P2048) ≈ 兩者臂內 GB/s 之比（±25%）。
- 計算通道預測：L_on(P8192) ≥ L_on(P2048)。
- 兩者都不符記「無判定」。
- 另把所有臂（P、LB、BT、BTc05、BTinf、各 d）畫成 L_on 對臂內 prefill GB/s：P 若落在 BT 曲線的 ±25% 內記「與位元組曲線一致」。

**Q4：pacing 有沒有降低 prefill 的 DRAM 流量**
- 預期【推論】：每層位元組不變（kernel 相同），平均 GB/s ∝ 實現 duty。也就是 pacing 降的是**速率**，不是**位元組**。
- 檢查：
  - prefill 單跑各 d 的每秒層數 ÷ d＝1 的值，與實現 duty 差 ≤ 0.03；
  - nsys（xcheck 跑 D、P2048、BT2048、LB2048 單跑，以及 bs128 下 P2048 d＝1／0.55、BT、LB、P2048@P40 的並行臂）：並行臂的全卡 DRAM 頻寬，與「D 單跑頻寬 × T_v＋P 單跑頻寬 × T_l」的預測差 ≤ 15%。

**Task B 判準**
- **B1 SM 上限 vs duty**：在 (T_l, T_v) 平面上，用 P 家族的 duty 點做線性內插。SM 上限點在相同 T_l 下的 T_v 比 duty 曲線高 > 0.02（3 個 rep 同號）記「SM 上限優於 duty」，低 > 0.02 記「劣於」，其餘「相當」。等權重 J＝T_v＋T_l 另報。
- **B2 位元組預算**：同一個絕對 R 下，報 P2048 與 P8192 的 T_l、L、臂內 GB/s。
  - 若兩個 chunk 的 L 差 ≤ 0.03，而且 P8192 的 T_l 明顯高於同 R 下的 P2048（> 0.05），記「位元組預算能隨形狀自動調整，保護等量」；
  - 若 L 差 > 0.03，記「位元組不是充分的設定點」。

**停止條件**
- 任何臂出錯、沒有 decode／prefill 層；0x88；smoke 中 BT 單跑時間比 P 超出 0.6～1.6 倍（exit 8）。
- 結果出乎預期（例如 D 參考在 rep 內漂移 > 5%、P 的 L_on(1) < 0.05 使比值無意義）就停下回報，不加臂。

**SU**
- smoke：`--time 00:12:00`，cpus 2（billing 2），最壞 0.4 SU。
- 正式：`--time 00:22:00`，最壞 0.73 SU。
- 本線上限 150 SU，預期合計 < 3 SU。

## 3a. smoke 991215 與正式前的修改（送正式前 commit）

- smoke 991215（hgpn005，約 3.7 分，billing 2 ⇒ 約 0.6 SU）：管線全通（ncu → 解析 → 13 臂 → nsys 匯出），沒有出錯。數字只當方向，不引用。
- **修改 1（位元組雙胞胎校準）**：BT2048 單跑時間是 P2048 的 1.35 倍，超出 0.8～1.25 的操弄檢查。原因是 ncu 的序列化時間軸（690 µs）比 graph replay（574 µs）慢，照它設的速率太低。改成依 P 的單跑時間等比放大各段速率，用阻尼不動點迭代（≤ 4 步，目標 ±5%），每步都記在 `btsegs.calib`。位元組數不變。
- **修改 2（nsys 指標集）**：`gh100-ct` 沒有 DRAM 頻寬指標，只有「L2 Bandwidth to Device Memory %」。改用 `gh100`。
- **已知、照登記處理，不修**：
  - LB8192 的 ncu 位元組是 P8192 的 0.79（> 0.5）。T＝8192 時 MoE 中間 activation 的讀寫比權重大，低位元組雙胞胎拿不掉它。所以 T＝8192 的 Q2 格會標「操弄不足」。LB2048 是 0.47，過關。
  - 時脈：smoke 的 P2048 臂 1,815～1,837 MHz（decode 單跑 1,965～1,980）。這會觸發「時脈混淆」標記，照登記另報時脈校正值。LB 與 P 的功耗等級相同（都有 tensor 計算），BT 沒有，所以 LB 那一臂同時帶著時脈通道。

## 4. Task B：更直接的頻寬控制手段（調查與可行性）

| # | 手段 | 實際控制的資源 | 粒度／生效延遲 | 開銷 | 能否由 SLO 控制器驅動 | CUDA graph／SGLang 相容 | 判定 |
|--|--|--|--|--|--|--|--|
| 1 | 現行 duty pacing（pm 階） | 時間：prefill 在每層之後空等 | 一層（0.4～2 ms）；host 超前上限 k＝4，約 1.7 ms（971857 M7） | ∞ 階 host 檢查 +0.25%（971834 M5b） | 是（現況） | 是（eager 斷點；pace 長度讀 host-mapped） | 現行基線 |
| 2 | **位元組預算 pacing**：睡到 mark＋B_layer／R | 平均 bytes/s（設定點），致動仍是時間空等 | 同 1 | 同 1；B_layer 從模型形狀算（權重位元組＋activation），不需量測 | 是：梯子改成 R 的等比數列，R 上限＝HBM 峰值、下限＝decode 單跑需求 | 同 1（P 寫在 host-mapped slot，mode 1） | 本次量（B2）。和 duty 的差別：被拉長的層會少睡（work-conserving）；形狀不同時自動給不同 duty |
| 3 | kernel 內 token bucket（yk_rl 型） | 真正的 bytes/s，平滑 | warp 級（µs）；旗標版切換延遲 p99 約 20 µs（970823） | 大上限 +0.26%（c99k）；kernel 內讀旗標 +0.6～0.8% | 是 | 要改 Triton fused_moe、DeepGEMM（JIT 原始碼）、FA3（`fa3vp` 已有改法），graph 內讀 host-mapped 上限 | 唯一真正的位元組致動器，但工程量大。既有證據：pmoe 對 moe／v6 受害者的傷害多半不在頻寬端（971385），天花板有限 |
| 4 | 限 SM 數（green context） | SM 數；頻寬是間接被限的（每 SM 約 155 GB/s，X1 847509） | 換階要換 graph：每個 SM 階各 capture 一份（+158 MB／份，971857 M6）；切換在下一層 | FA3 persistent grid 要設 sm_margin，否則 wave 量化（MEASURE 531 行）；DeepGEMM num_sms | 是（pm@40 已在梯子上） | capture 在 gc stream 上才生效（971803／971857） | 本次量（B1）：整層真實 prefill、decode 整卡 |
| 5 | 限每 SM 的 CTA 數（launch 組態、num_stages／smem） | 在途請求數 | 換 kernel 組態＝換 graph | Triton 每組態要 autotune／JIT | 可以，但每階一份 graph | 要改 kernel 組態檔 | 970823：CTA 減半讓 J 變差；不建議 |
| 6 | L2 persisting／access policy window 給 decode | L2 set-aside（最多 37.5 MB，893689 log） | stream／kernel 屬性 | 0 | 理論上可以 | graph kernel node 屬性可設 | **0 SU 判否**：decode 每步要讀約 30 GB 權重加上 KV，每個位元組一步只讀一次，重用距離是一整步，遠大於 L2 60 MB。893689 也量到真實 kernel 對 L2 策略不敏感 |
| 7 | 記憶體／page coloring（FGPU、SGDRC、Die-scaling） | DRAM channel／L2 分區（H200 只有 2 份、4 KB 粒度） | 靜態；要在 kernel 裡做 4 KB 索引重映射，或改 driver（nano4 沒有 root） | 單側頻寬減半（961296／961938） | 否（靜態） | 要改所有 kernel 的索引 | 判否（961938：受害者更差，施壓者也掉 7～9%） |
| 8 | 時脈／功耗旋鈕（`nvidia-smi -lgc`／`-pl`） | 全卡時脈 | 100 ms 級 | — | 否：全卡共用，不分 phase；nano4 沒有 root | — | 不可行 |
| 9 | MPS active thread % | SM 數（process 級） | 要開新 process／context | 兩個 process；961238 量過 MPS 架構 | 慢 | 要拆 process | 等同 4，但更粗 |
| 10 | GPU 上的 MemGuard（週期頻寬預算＋計數器中斷） | bytes/s | 需要可即時讀的 per-context 頻寬計數器與中斷，GPU 沒有提供 | — | — | — | 不可行；在 GPU 上只能用 3（合作式）或 Beaver 型 PTX 閘門（survey §9） |
| 11 | 硬體頻寬 QoS（MIG throttle、CCBP、ISPASS'21 BM） | bytes/s | — | — | — | MIG 要 root、靜態 | 不可行（只有 MIG 有頻寬 QoS，而且是靜態切分） |

結果出來前的推論：
- 能放進現行 BWA、又不需要新 kernel 的，只有 2（位元組預算）和 4（SM 上限）。
- 3 是唯一真正控制位元組的手段，但要看 Q2：如果重疊時的傷害不在頻寬端，3 的天花板就有限。

## 5. 結果

（待 job 完成後填）

## 6. 分析

（待填）

## 7. 建議

（待填）
