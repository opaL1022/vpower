---
id: 2026-12-01-a4-tma-multicast-weight-tile-sharing-saves-dram-bytes-only-when-decode-is-held-to-prefill-pace-so-it-equals-mixed-batching-and-a4-and-a5b-are-closed
problem: vm-final-per-sm-dvfs
kind: result
aliases: [vpower-a4, tma-multicast-feasibility, a5-closed]
tags: [vpower, h200, tma, multicast, cluster, fused-moe, weight-sharing, microbench, a4, a5]
updated: 2026-12-01
confidence: medium
confidence_note: "一手來源是私有 repo opaL1022/vpower 的 pd/MEASURE.md「A4」節與 commit 9d8b728、e372b56 的訊息，2026-12-01 讀取後抄寫。合成 kernel（mma.sync、無 block scale、只有 w13、單一節點單一工作點），7 個單卡 job 約 7.2 SU；時間結論受「合成 kernel 沒撞功耗上限」限制，位元組與 multicast catch 結論不受影響。標【已證】【推論】沿用 repo 標記。"
---

# A4（TMA multicast 共用權重 tile）：省 DRAM 位元組的條件是 decode 被拖到 prefill 的步調，那就等於 mixed 批次；A4 不做完整版，A5(b) 隨之停

計畫背景：[[2026-11-23-same-gpu-pd-scoreboard-v1-is-frozen-and-the-architecture-plan-runs-a0-to-a5-with-dsm-and-tma-last]]（A4＝DSM 共用權重 tile，A5＝TMA；使用者 11-23 要求一定要做）。前置量測閘門：[[2026-11-23-on-h200-mixed-batches-get-almost-no-free-prefill-tokens-so-decode-led-layer-skewed-mixing-a2-has-no-room-on-qwen3-30b-or-8b]]。最終系統：[[2026-12-01-on-one-h200-colocate-mixed-chunk-with-eagle3-wins-throughput-slos-while-same-gpu-pd-wins-every-tail-latency-slo-and-the-gap-is-latency-allocation-not-capacity]]。

## 1. 問題

A4：decode 與 prefill 在不同 CTA、不同 SM，decode 讀進來的 MoE 權重 tile 用 TMA multicast 順便送給同 cluster 裡做同一個 expert 的 prefill CTA，decode 不等 prefill（try-wait）。值不值得花幾天做完整版（`pd/MEASURE.md` A4 節）。

## 2. 結論（`pd/MEASURE.md` A4「結論」；commit `9d8b728`、`e372b56`）

1. **上限存在**（真實 fused_moe，job 891167）：MoE-only，decode 40 SM（M=128，112 個 expert）與 prefill 92 SM（M=2048，128 個 expert）並行＝S；把兩邊的列接成一次 fused_moe＝M（權重讀一次）。效率 E 由 1.096 升到 1.276（**+16.5%**，3 次散布 <0.2%）；代價是 decode 每層由 0.338 ms 變 0.470 ms（**+39%**），因為 decode 要等整個混批次。【已證：M＞S；推論：原因是少讀權重，沒有「expert 不重疊」的對照】S 與 M 都貼著約 695 W 功耗上限；expert 載入次數 S 是 240、M 是 128。
2. **multicast 本身可行【已證】**：cluster 版（原型 `a4_share.cu`，FP8 mma.sync，cluster＝1 個 decode CTA＋K 個 prefill CTA）在 decode 等 prefill 時（lock）每個 W tile 都經 multicast 送到（catch 100%），DRAM 讀量 330–334 MB，與 M 的 330 MB 相同；S 是 633 MB（−48%）。輸出與單跑版逐位元相同。
3. **省下的 DRAM 位元組只由「兩邊是否同步前進」決定，與用不用 multicast 無關【已證：單次 launch 的 ncu＋無 multicast 對照，job 891717】**：
   - 對照臂 `lockL`（同樣同步節奏、不 multicast，prefill 自己再讀一次）讀量 331／334／330 MB（K＝2／3／4），與 multicast 的 lock2（334）和 M（330）相同：同步走時 L2 就把 prefill 的讀取全接住。
   - decode 自由跑、prefill 自己讀（ctl）：583–612 MB，只拿到 M 省量的 7–17%。
   - nowait（decode 不等，prefill 只在剛好對上時接 multicast）：K＝2 時 multicast 只接到 0.7%，589 MB；K＝3、4 的 nowait 因每 tile 交握被拖到接近 prefill 步調（decode 447／703 µs，ctl 250／339 µs），讀量降到 334／330 MB，但這是「被拖住」換來的。
   - 結論：同步了，L2 就把位元組省完；不同步，multicast 也接不到。multicast／DSM 相對「讓兩邊同步走、各自讀」沒有額外 DRAM 收益。multicast 只多出時間：同步節奏下 lock2 比 lockL 快 6%／7%／9%（641 對 684、688 對 738、775 對 853 µs）【推論：省的是 L2→SM 重複傳送與 TMA 發送】，仍遠不及 M（324 µs）。
4. **C 比 M 慢 1.8–2.8 倍【已證，合成 kernel】**：lock 版每次迭代 580–909 µs（lock2 639–774 µs），M 是 324 µs。分兩部分：(a) cluster 幾何：完全不同步的 ctl，prefill 就要 488–516 µs，因為能同時駐留的 cluster 只蓋到 110–120 SM，其中 1/(K+1) 是只有 16 列的 decode CTA，prefill 只剩 78–90 SM；(b) 同步本身：在 ctl 之上再加 +16%／+37%／+49%（K＝2／3／4）【推論：每 tile 都要等 cluster 內最慢的 rank，約多 0.3 µs】。在合成 kernel 裡 M 與 S 時間上打平（E 1.124 對 S_dis 1.108）。
5. **判定：不建議做完整版【推論】**：「decode 不等」與「共用 tile」互斥——要共用就得同時消費同一個 tile，兩邊速度就被綁在一起。A4 最好的情況就是 M 的位置（位元組一樣、decode 一樣被 prefill 綁住），而 M 用現成 fused_moe 把兩邊的列接成一次呼叫就做得到，不需要新 kernel。

## 3. 另外兩個發現

- **跨 proxy 的 WAR bug【已證：A/B；原因為推論】**：891244／891333 的 ctl 臂偶爾 prefill 輸出不對（永遠是 warp 0、最後幾個 m-tile）。原因【推論】：consumer 用 ldmatrix（generic proxy）讀完 slot 就 arrive empty，producer 的 TMA（async proxy）隨即覆寫；只在有 register spill 的 build 出現（與 spill 的關聯沒驗證）。修法：arrive 前加 `fence.proxy.async.shared::cta`、ldmatrix asm 加 memory clobber；891568 同 job A/B：有 fence 42 次 0 錯，沒有的 13 臂出錯。寫 TMA＋ldmatrix 的 mbarrier pipeline 要記得這一點（CUTLASS 的 wgmma 版不需要，【推論】因為 wgmma 走 async proxy）。
- **ncu 數字更正（e372b56）**：891593 的 ncu 量的是 4 次計時 launch 的第 1 次，印出的 catch 是 4 次平均，三個 pass 之間還不一致，所以當時的 376／330 MB 不能歸給 L2；891717 改成只有 1 次計時 launch、只量 `dram__bytes_read`，每臂 3 次讀量完全相同。結論 3 以 891717 為準。

## 4. 推估的 serving 收益與收掉的理由

- 上限：MoE 佔混批次一步的 41%～63%（PD-M 結論 4），乘 gate 1 的 MoE E 增益 +16.5%，整步吞吐最多約 +7%～+10%（推估，與 ConfluxServe 消融 +9%～16% 同量級）。
- A4 能拿到的：decode 不等（nowait／ctl）約 0；decode 等（lock）最多回到 M 的位置，但 decode 的 MoE 每層會跟 M 一樣慢 +39%（等於 chunked prefill 的取捨），而本原型的 lock 實際比 M 慢 1.8–2.8 倍。**相對現有 mixed（chunked prefill）基線，A4 完整版預估沒有增益（推估）。**
- **A4 收掉**：依據結論 3–5。想拿 M 的 MoE 位元組省量又保留 decode attention 的解耦，只要在層同步排程裡把 MoE 合成一次 fused_moe（gate 1 的 M 臂就是現成 kernel），這等於 A1／A2 的「線性層混批次」，ARCH_PLAN 已列為參考線。
- **A5 收掉**（兩部分的理由不同）：
  - **A5(b)**（A4 的 tile 載入改 TMA）：`pd/MEASURE.md` A4「下一步建議」寫「隨 A4 一起停」。
  - **A5(a)**（prefill GEMM 用 TMA multicast 降 HBM 流量）：PD-M4 已量到空間幾乎沒有——2048-token prefill 的 GEMM 已接近每個權重讀一次（1.02～1.16×），能省的流量上限是 MoE 的 6%～8%＋o_proj 的 16%，每層約 35 MB／870 MB ≈ 4%；prefill 不是頻寬綁，平均約用峰值 30% 的 HBM 頻寬（`pd/MEASURE.md` 開頭結論 5、PD-M4 節；省量上限為推論，干擾本身沒用頻寬控制實驗驗證）。

## 5. 限制（`pd/MEASURE.md` A4「限制」）

1. 合成 kernel 沒撞功耗上限（P132 只有 624 W、1,980 MHz；真實 fused_moe prefill 132 SM 是 694 W、1,725 MHz），S 幾乎沒有互相干擾，「少讀位元組→時脈回升」這條路徑量不到。時間結論只能說協調成本與耦合，位元組與 catch 的結論不受影響。
2. mma.sync 不是 wgmma；沒有 block scale；只有 w13（down GEMM 結構相同，沒量）；expert 重疊 100%（真實 decode 112／prefill 128，聯集 128）。
3. 位元組是單次 launch 的 ncu（application replay），S 的兩個 kernel 被序列化只能相加；持續負載下的實際讀量沒有直接量到。
4. 單一節點、單一工作點；gate 1 在另一節點。
5. serving 時 decode 與 prefill 要剛好在同一層、同一批 expert 才有得共用，兩邊各自前進時同層的機率約 1/48（推論）；要提高就得層同步（A2 的耦合）。

SU：7 個 job（891167、891244、891333、891391、891568、891593、891717），elapsed 合計 1,303 s、billing 4 ⇒ 約 7.2 SU（repo 記載，未用 sacct 重算）。
