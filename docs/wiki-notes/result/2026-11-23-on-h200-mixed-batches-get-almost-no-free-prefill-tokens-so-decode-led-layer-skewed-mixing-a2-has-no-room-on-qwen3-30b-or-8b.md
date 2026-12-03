---
id: 2026-11-23-on-h200-mixed-batches-get-almost-no-free-prefill-tokens-so-decode-led-layer-skewed-mixing-a2-has-no-room-on-qwen3-30b-or-8b
problem: vm-final-per-sm-dvfs
kind: result
aliases: [vpower-pd-measure, pd-m1-m4, same-gpu-pd-h200-gates]
tags: [same-gpu-pd, h200, nano4, sglang, qwen3-30b-a3b, qwen3-8b, moe, fa3, deepgemm, ncu, microbench]
updated: 2026-11-23
confidence: medium
confidence_note: "nano4 H200 單卡 microbench 一手量測，每點 5 次中位數、範圍多 <1%；PD-M4 重複 3 次完全一致。只代表低 duty cycle（全程 1,980 MHz、功耗中位數 142 W），持續負載撞 690 W 時比例可能不同。PD-M3 是 attention-only 重放、一般 stream，不是完整 A1。"
---

# H200 上混批次幾乎沒有免費的 prefill token；「decode 主導錯層混合」（A2）在 Qwen3-30B 與 8B 上都沒有空間

出處：vPower repo（`opaL1022/vpower`）的 `pd/MEASURE.md`（方法、全部表格、job 一覽）與 `results/846488/`、`results/846452/`、`results/846598/`、`results/846599/`、`results/846615/` 的 `summary.md`。

> 代號注意：這裡的 PD-M1～PD-M4 是 2026-11-23 的同卡 PD 量測閘門，**不是** 10-29 的 microbench M1～M4。對照見 [[2026-11-23-vpower-ledger-every-job-from-m0-to-pd-m4-with-the-conclusions-that-were-later-corrected]]。

## 判定

| 閘門 | 判準（ARCH_PLAN） | 量到的 | 判定 |
|---|---|---|---|
| PD-M1 轉折點 | 每步時間比 n=0 增加 <5% 的最大 prefill token 數 n | bs=16／64／128 都是 **n<16**（n=16 已 +10.4%／+8.0%／+7.4%） | 免費 prefill token ≈ 0 |
| PD-M3 層同步等待 | Σmax(P−D,0) 佔 decode 一步 ≥5% 才有 A2 空間 | 短 context（c=0、n≤1024）0～0.27 ms，**0～4%**；長 context 很大，但被干擾吃掉 | 短 context 沒空間；長 context 的空間拿不到 |
| PD-M4 prefill HBM | GEMM 實際讀幾倍權重 | qkv 1.02×、o 1.16×、MoE w13 1.06×、w2 1.08× | A5(a) 省量上限約 4% |

**A2（decode 主導錯層混合）的前提不成立**，理由：
1. **免費 token 太少**。只算線性層增量（A1／A2 把 attention 拆開，不付 fused attention 的額外成本）時，+5% 預算下 bs=16 仍 <16、bs=64 是 16、bs=128 是 32。換算 prefill 吞吐約 1.2k（bs=64）～1.8k（bs=128）tok/s。
2. **需求差太多**。S12 的負載（20 req/s × 2048 token）需要約 41k tok/s，差 20 倍以上。A2 只在「幾乎沒有 prefill」的負載有意義，就算那裡每步也只能多帶十幾到三十個 token。
3. **長 context 時的等待拿不到**。兩條 stream 並行時，decode attention 被拖慢 +15%～+1000%，並行 span ≈ D 單跑＋P 單跑。原因推測是 prefill 的 FA3 kernel 是 persistent（grid＝132＝全部 SM），stream priority 不能搶占。要拿到這塊就得限制 prefill attention 的 SM，而 S11 已量到 decode 被釘在 64 SM 會慢 +29%。
4. **修正人為因素後結論不變**（續作 D 節）：30B 的免費 token 仍 <16，10% 預算下最多 64（bs=128，約 3.4k tok/s）。8B 被 DeepGEMM 的 M 跳階主導，bs=128 的 128 token 是跳階「幫忙」，不是物理上限。**兩者都差 S12 需求 5 倍以上。**

## 共同方法（摘要）

- nano4 H200 單卡，SGLang 0.5.19，Qwen3-30B-A3B-Instruct-2507-FP8（48 層、128 experts top-8）；dense 對照 Qwen3-8B-FP8（36 層）。Qwen3-4B 不在 cache，沒做。
- 不起 server：以 `sglang.benchmark.one_batch` 為底，換掉 work function。混批次是一個 EXTEND batch，形狀與 `--enable-mixed-chunk` 相同。路徑驗證：1-token extend 與 DECODE graph 的 argmax 16/16 一致。
- **計時：CUDA event＋分段 queue-ahead**。eager 一次 forward 要約 73 ms CPU 送 kernel，event 會混入 launch 空檔。forward 前放 `torch.cuda._sleep` 讓 kernel 先排進 queue。
  - 第一版只放一次 sleep，失效（846451 作廢）：量到的是約 37 ms 的 launch 下限。torch 層沒有同步 op；一次 forward 約 1,100 kernel，現象與 launch queue 背壓一致（推論，queue 深度沒量）。
  - 現行版每 6 層插一段 sleep，每段檢查 `qa_ok`；最終資料沒有 `qa_ok=0`。
- 每點 5 次、每輪打亂順序、取中位數；每 config 先暖機 2 次。量測期間 SM 全程 1,980 MHz。

## PD-M1：轉折點（job 846488）

decode bs ∈ {16, 64, 128}，每個 decode req context 1536；同一 forward 加一個 n token 的 prefill chunk（c=0）。step＝GPU 時間（ms）。

| bs | production graph DECODE | step n=0（eager） | n=16 | n=32 | n=64 | n=256 | n=2048 |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 16 | 7.24 | 9.36 | 10.33（+10.4%） | 10.67（+14.0%） | 11.42（+22.0%） | 15.03（+60.6%） | 33.47（+257.6%） |
| 64 | 10.56 | 12.84 | 13.86（+8.0%） | 14.23（+10.9%） | 14.83（+15.5%） | 18.86（+47.0%） | 36.05（+180.8%） |
| 128 | 14.66 | 17.02 | 18.28（+7.4%） | 18.86（+10.8%） | 19.66（+15.5%） | 24.63（+44.7%） | 39.64（+132.9%） |

觀察：
- 每 token 邊際成本：n≥512 時約 11～14 µs／token；n≤64 時 31～79 µs／token。
- eager n=0 比 production graph DECODE 慢 1.16～1.29×（約 2.1～2.4 ms，沒拆）。若以 production 當分母，n=16 就 +25%～+43%，只會更差。
- attention 不隨 n 單調：n=256 比 n=512 高（bs=128：10.90 vs 6.75 ms）。原因見續作 B。

**MoE expert 覆蓋（PD-M1-c）**：混批次每層實際讀的 expert 權重，比「decode、prefill 分開跑」少 **19%～45%**。這是「權重讀一次」的位元組上限，chunked prefill 已經拿到；A4 的價值只在於不做層同步也拿到它。MoE 佔 mixed step 的 41%～63%。

## PD-M2：prefill attention 佔比（job 846488，bs=64）

prefill attention 佔 mixed step 的比例隨已算 context 大幅上升：c=0 時 4%～15%，c=4k 時 16%～31%，c=16k 時 33%～57%。線性層時間與 c 無關。

## PD-M3：層同步的等待量（job 846488）

attention-only 重放；decode 用 `torch.cuda.Stream(priority=-1)`，prefill priority 0；每層兩條 stream 都等同一個 start、各自記結束、main 等兩者再進下一層。

| bs | c | n | D 單跑 | P 單跑 | solo wait Σmax(P−D,0) | 佔 decode 步 | 並行 span | D 變慢 |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 64 | 0 | 512 | 3.16 | 1.07 | 0.00 | 0% | 4.22 | +22% |
| 64 | 0 | 2048 | 3.16 | 4.02 | 0.86 | 8.1% | 7.25 | +66% |
| 64 | 4096 | 2048 | 3.16 | 13.83 | 10.68 | 101% | 17.97 | +291% |
| 128 | 16384 | 2048 | 5.60 | 43.37 | 37.77 | 258% | 52.05 | +406% |

（ms；分母是 graph DECODE 一步。全表 36×2 列在 `results/846488/summary.md`。）

觀察：
- **並行 span ≈ D 單跑＋P 單跑**（例如 bs=64、c=0、n=512：span 4.22，D＋P＝4.23）。attention 層級幾乎沒有重疊收益，長 context 時甚至更慢。
- 並行時 decode attention 變慢 +15%～+1000%，prefill 越長越嚴重。
- priority 效果不穩：逐層是雙峰（decode 要嘛接近單跑，要嘛等到 prefill 結束）；有 4 組 prio 反而比同優先權更慢。
- prefill FA3 是 `VarlenDynamicPersistentTileScheduler` 的 persistent kernel，grid＝(132,1,1)（PD-M4 的 ncu 記錄）。
- 推論（沒有拿 non-persistent kernel 或 green context 做對照驗證）：prefill CTA 不讓出 SM，priority 只決定待發 block 誰先；decode 能不能拿到 SM，取決於它的 block 是在 prefill 佔滿全卡之前還是之後送達。

## PD-M4：prefill kernel 的 HBM 流量（job 846452、846524、846525，n=3）

一次 2048-token prefill（c=0），ncu `--cache-control all`（每個 kernel 前 flush L2，位元組是上限）、`--clock-control base`。三次 DRAM read 42.34～42.35 GB，讀入倍數三次完全相同。

| GEMM | 讀入倍數（以啟用的 expert 計） |
|---|---|
| qkv | 1.02× |
| o | 1.16× |
| MoE w13 | 1.06×（1.05～1.08） |
| MoE w2 | 1.08×（1.07～1.11） |

- MoE experts 佔 prefill 時間 57.1%。
- **頻寬有兩個數字，口徑不同**：
  - repo `README.md` 寫的「MoE 讀頻寬 1.45 TB/s」是 ncu **base clock** 下的時間，只看相對大小。
  - `MEASURE.md` 結論用 PD-M1 的 **boost clock** 時間：MoE 約 1.6 TB/s，整步約 1.4 TB/s，都約為 H200 峰值 4.8 TB/s 的 1/3。
  - 兩者都說明 prefill 的 MoE 不是頻寬綁。
- 推論（A5(a)）：用 multicast／cluster 減少 prefill GEMM 的 HBM 讀取，最多只省 MoE 的 6%～8% 與 o_proj 的 16%，每層約 35 MB／870 MB ≈ **4%**。干擾本身沒有用頻寬控制實驗驗證。
- 計算節點 `RmProfilingAdminOnly: 0`，ncu 可讀計數器（登入節點是 1）。

## 續作：dense 對照與人為因素拆解（846587～846615）

### A. dense Qwen3-8B-FP8 的 PD-M1（846599）

**FFN 時間不隨總 token 數 M 單調**：M=65～128 比 M=144～256 慢約 40%（例如 M=128 4.20 ms、M=144 2.96 ms）。dense 的「轉折點」幾乎完全由這個跳階決定：
- bs=64 加 16 token 就跨進慢區，+28.7%。
- bs=128 加 16 token 反而離開慢區，整步 −4.3%。

推論（未驗證，沒做 GEMM config 掃描）：這是 DeepGEMM 依 M 選 block／SM 切法的人為因素。若照下限包絡，dense 每步可多帶約 200 token 而 FFN 只 +1.2 ms。

### B. 混批次 attention：fused vs 拆開算（846598、846599）

- 混批次的 FA3 呼叫沒有帶 scheduler metadata，n=16～256 時多出很大的 `FlashAttnFwdCombine`（30B 第 0 層 bs=128、n=256：117 µs，decode 單跑 1.7 µs）。n≥512 時沒有這支 kernel。
- 這解釋了 PD-M1 的「n=16 就 +0.81 ms」與「n=256 比 n=512 慢」。
- 拆開算時，n≤128 的 attention 增量固定約 0.7 ms／48 層（約 15 µs／層），是 prefill-only 呼叫本身的固定成本。
- 通用頁（不重寫）：[[sglang-mixed-prefill-decode-batches-call-fa3-without-scheduler-metadata-so-a-big-split-kv-combine-kernel-appears-for-mid-size-chunks]]。

### C. MoE 增量：config vs expert 覆蓋（846615）

- 846598 的 MoE 重放**作廢**：換算 >5.8 TB/s，超過 HBM 峰值，event 漏掉部分工作（原因未查）。
- 846615 在完整 forward 內，同一批 token 跑「預設 config」與「強制 decode-only config（BLOCK_SIZE_M=16）」。
- config 不變的區間：config／padding 佔 MoE 增量 **0%**，增量全部來自 expert 覆蓋與多出的 token（物理成本）。
- BLOCK_SIZE_M 跳到 64 的區間：預設 config 反而**快** 0.27～16 ms（padding 列數多 2～4 倍還是比較快）。
- 未測：用的是 triton 3.2.0 的 fallback 表，重新 tune 可能再降一些。

### D. 修正人為因素後的轉折點

估計式：A1／A2 型的一步 ≈ step(0)＋線性層增量＋拆開算的 attention 增量。

| 模型 | bs | +5% 轉折 | +10% 轉折 | 換算免費 prefill（10%） |
|--|--:|--:|--:|--:|
| 30B | 16 | <16 | <16 | 0 |
| 30B | 64 | <16 | <16 | 0 |
| 30B | 128 | <16 | 64 | 約 3.4k tok/s |
| 8B | 16 | <16 | 32 | 約 4.7k tok/s |
| 8B | 64 | <16 | <16 | 0（FFN 跳階） |
| 8B | 128 | 128 | 128 | 約 7.7k tok/s（跳階幫忙） |

## 限制

- 只代表低 duty cycle：microbench 全程 1,980 MHz、功耗中位數 142 W。S9 的持續負載會撞 690 W 而降頻，GEMM 與 attention 的比例可能不同。
- PD-M3 不是完整 A1：沒有線性層，用一般 stream，不是 green context。**A1 的 green context 變體沒有量。**
- expert 覆蓋用的是技術文件文字，與對話類的路由分布可能不同。
- PD-M4 只量一個工作點（2048-token、c=0）。

## 成本

15 個 job（含取消），全部單卡、billing=4，合計約 **19.7 SU**（sacct billing × elapsed × 5）：第一批 10.9、續作 8.8。

## 相關

- 計畫與判準：[[2026-11-23-same-gpu-pd-scoreboard-v1-is-frozen-and-the-architecture-plan-runs-a0-to-a5-with-dsm-and-tma-last]]
- [[a-cpu-traced-profile-of-an-eager-model-starves-the-gpu-so-its-kernels-look-faster-than-production]]
- [[gpu-sharing-mechanisms-cannot-reallocate-inside-a-running-kernel]]
- nano4 分割區（dev 現在要求 ≥16 卡）：[[nano4-partitions-and-usage]]
