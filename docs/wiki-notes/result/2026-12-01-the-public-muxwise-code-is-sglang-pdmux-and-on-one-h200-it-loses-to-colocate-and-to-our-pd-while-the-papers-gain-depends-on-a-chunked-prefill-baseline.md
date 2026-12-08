---
id: 2026-12-01-the-public-muxwise-code-is-sglang-pdmux-and-on-one-h200-it-loses-to-colocate-and-to-our-pd-while-the-papers-gain-depends-on-a-chunked-prefill-baseline
problem: vm-final-per-sm-dvfs
kind: result
aliases: [muxwise-comparison, muxwise-pub, pdmux-vs-pd-prio-go]
tags: [vpower, muxwise, pdmux, sglang, same-gpu-pd, baseline, cuda-graph, green-context]
updated: 2026-12-01
confidence: medium
confidence_note: "MuxWise 公開碼＝上游 pdmux 這點是 repo 讀碼確認（pd/PORT_SPEC.md §0）。同節點數字來自 pd/SCENARIOS.md round C 與 pd/REPORT.md §4、§10，是 round C／I 的數字，MuxWise 臂沒有放進最終版（FINAL v3）的同 job 重跑；公開碼不等於論文系統。S12 論文 SLO 重算是單一 rate（20 req/s）n=1。「為什麼別家沒錄 prefill graph」的後半是推論，頁內分開標。"
---

# 公開版 MuxWise 就是 SGLang pdmux：在單張 H200 上輸給 colocate 也輸給我們的 PD；論文的收益大小取決於 baseline 選 chunked prefill

背景論文：MuxWise（arXiv 2504.14489）。精讀見 [[2026-11-13-gpu-capp-and-ssaga-supply-the-dvfs-control-and-sensitivity-recipe-while-muxwise-supplies-the-real-gpu-sm-partition-mechanism]]；同卡 PD 文獻地圖見 [[2026-11-23-same-gpu-pd-papers-split-into-three-slo-camps-and-none-models-l2-power-or-tunes-chunked-prefill-per-slo]]；我們最終系統見 [[2026-12-01-on-one-h200-colocate-mixed-chunk-with-eagle3-wins-throughput-slos-while-same-gpu-pd-wins-every-tail-latency-slo-and-the-gap-is-latency-allocation-not-capacity]]。

## 1. 公開碼是什麼（`pd/PORT_SPEC.md §0、§2`，讀碼確認）

- 公開 fork：`ykcombat/sglang` 分支 `slo_config`，commit `eeac514`（2025-12-16，整個 repo 只有一個 commit「upload configuration」），基底 SGLang 0.5.3rc0。它和 SGLang 0.5.19 的 `srt/multiplex/`（上游 pdmux，PR #10692）只差機械式重構；`greenctx_stream.cu` 與 `spatial.py` 完全相同。**所以 A0 量到的「上游 pdmux」演算法上就是 MuxWise 的公開版。**
- `slo_config` 分支多出來的只有兩個設定檔：`sharegpt.yml`（8 組 `manual_divisions`，格式為 prefill SM, decode SM, decode_bs 門檻：[112,20,1] [104,28,5] [96,36,10] [80,52,15] [64,68,20] [56,76,25]）與 `loogle.yml`（5 組）。兩者都沒有 SLO 欄位。
- 論文宣稱而碼裡**沒有**（grep 確認）：TBT 預測器、SLO 驅動切換（只有 decode_bs 查表，程式自己註解 "temporary demo"）、競爭保護、16 SM 粒度動態切換（只有固定幾組預建切法）、decode 優先權（stream priority＝0，只有空間隔離加送出順序）。
- 我們量的「muxwise_pub」＝SGLang 0.5.19 pdmux 原樣＋MuxWise 分區表，**只修 bit-rot**：0.5.19 的 mixin 仍讀 `self.gpu_id`／`self.tp_size`，但已搬進 `self.ps`，原樣跑任何 pdmux 都 AttributeError，所以用 `VP_PDMUX_FIX`（`pd/PORT_SPEC.md §1.2`）。`pd/SCENARIOS.md` 臂名帶 `_v3`、門檻用 256 版；`_v3` 在該頁沒有逐字說明，依 `pd/REPORT.md §2`（colocate 臂也套用 decode attention v3）【未確認：muxwise_pub 的 `_v3` 是否也含我們的 decode attention v3】。
- 嚴格「原樣 fork」（torch 2.6、自己對 torch 重編 sgl-kernel）沒跑；成本估約半天到一天（`pd/PORT_SPEC.md §2.4`，推論）。

## 2. 兩者做法差異

| 項目 | 公開版 MuxWise（pdmux） | 我們的 pd_prio_go（最終版） |
|---|---|---|
| SM | green context 分區，依 decode_bs 查表換組（沒有 SLO 輸入） | **整卡不切 SM**，prefill／decode 兩條 stream，decode 高優先權 |
| prefill 形態 | layer-wise split prefill（每輪送 N 層，預設 budget 65536）；**同時最多一個 prefill batch**；一律 eager | prefill CUDA graph（分區 stream capture、私有 graph pool）；非同步整段送出；最終版另有自適應切 chunk＋短 prompt 優先 |
| 排程迴圈 | 單一 thread lockstep：送 decode → 送 prefill N 層 → CPU `decode_stream.synchronize()` → 合併 | 解耦迴圈、decode 端 overlap、延後釋放 |
| decode kernel | 沿用 SGLang 預設（FA3 等） | decode attention v3／v6、依分區選 kernel |
| 投機解碼 | pdmux＋spec 不支援；EAGLE3 在 draft decode graph capture 時當掉（`forward_metadata` 是 None，job 857246） | PD＋EAGLE3 可跑（修了 cross-stream 競態） |
| 強制條件 | `chunked_prefill_size==-1`、關 overlap、`pp_size==1`、無 disaggregation | 不受限 |
| 搶占 | 無（prefill 一旦建立就跑完） | 最終版有 chunk 與短優先 |

出處：`pd/PORT_SPEC.md §1.1、§1.2、§2`（機制）、`pd/SCENARIOS.md` 結論 5（EAGLE3 當掉）、`pd/REPORT.md §3`（我們的組成）。

## 3. 同節點數字

### 2026-12-01 晚：MuxWise 與最終版同 job 同節點（E3，nano4，單次量測）

三臂（mixed4096、pd_prio_go FINAL v3、muxwise_pub）同一個 job、同一節點各一張 GPU。v1 tight @90% goodput（req/s），括號相對同 job mixed4096：

| 負載 | mixed4096 | pd_prio_go | muxwise_pub |
|--|--:|--:|--:|
| (a) 2048/256 | 15.53 | 13.12（−15.5%） | 10.30（−33.7%） |
| (b) 512/512 | 24.17 | 20.69（−14.4%） | 7.50（−69.0%） |
| (c) 8192/256 | 3.27 | 3.36（+2.8%） | 2.68（−18.0%） |
| (d) 80% 512＋20% 8192 | 8.41 | 7.58（−9.9%） | 3.46（−58.9%） |

- 四種負載 MuxWise 都最差，(a)(b)(d) 與下面 round C 差 ≤2.5 個百分點，**沒有翻案**。(c) 舊表因 control 格點不足只能寫「≥3.5 → 2.56」，這次網格涵蓋交叉點，量到 −18.0%。
- MuxWise (a) 的 10、12 req/s 兩點在另一個 job 補跑（不同 server 啟動），其餘點同 job。
- 詳細（含 joint、Sarathi、@99%）見 [[2026-12-01-same-job-rerun-confirms-muxwise-loses-all-four-workloads-the-at-99-percent-pd-wins-in-c-and-d-were-grid-and-threshold-artifacts-and-eager-prefill-leaves-the-moe-gpu-idle-two-thirds-of-the-time]]。

### round C（`pd/SCENARIOS.md`；MuxWise 跑在另一個 job，括號是相對**同 job 的 mixed4096 control**）

| 負載 | v1 @90%：control → muxwise_pub | Sarathi P99 TBT ≤5·T_iter：control → muxwise_pub | job |
|--|--|--|--|
| (a) 2048/256 | 15.51 → 10.31（−33.5%） | 1.75 → <1 | 857572 |
| (b) 512/512 | 24.42 → 7.62（−68.8%） | 18.00 → <2 | 857572 |
| (c) 8192/256 | ≥3.5 → 2.56（對照格點太高，只有界，判不出）；v1 @99%：3.03 → 2.28（−24.8%） | 0.75 → 0.75（+0.0%） | 857630 |
| (d) 80% 512＋20% 8192 | 8.14 → 3.54（−56.5%） | 2.50 → 1.50（−40.0%） | 857630 |

- MuxWise 不參與 winner 判定（`pd/SCENARIOS.md` 表格記號）。兩個 job 的 mixed4096 在 (a)(b)(d) 相差 ≤0.3%（(a) 15.51／15.51、(d) 8.12／8.14），可當節點換算依據。
- 加 EAGLE3 不相容（見 §2 表）。

### round I 同 job 同節點（`pd/REPORT.md §4`，未加 overlap；tight 90% goodput req/s）

| 負載 | mixed4096 | MuxWise 公開版 | 我們（pd_prio_g） | 我們對 MuxWise |
|--|--:|--:|--:|--:|
| (a) | 15.77 | 10.14 | 12.86 | +27% |
| (b) | 25.27 | 6.50 | 21.05 | +224% |
| (c) | 4.06 | 2.82 | 4.33 | +54% |

### §10 同節點四臂總比較（`pd/REPORT.md §10`；每點 1,000 個 request；成績格式＝tight 90% goodput／good tok/s）

| 負載 | pd_prio_go 相對 chunk8192 | pd_prio_go 相對 mixed4096 | muxwise_pub 相對 mixed4096 |
|--|--|--|--|
| (a) | −9.5%／−7.8% | −17.5%／−16.4% | −33.5%／−36.1% |
| (b) | −3.6%／+3.0% | −16.9%／−9.5% | −73.3%／−70.1% |
| (c) | +21.3%／+24.4% | +2.2%／+0.9%（雜訊範圍） | −31.9%／−33.8% |

- 公開版 MuxWise 在三種負載都是同卡 PD 裡最差或接近最差（`pd/A0.md` 結論 4）。原因（`pd/A0.md` 約第 446、598 行；`pd/REPORT.md §3`）：lockstep 迴圈加 eager prefill，每次 prefill 約 82 ms CPU（8B 約 32～37 ms）【推論，強：沒用 nsys 直接看 GPU 是否在等 CPU】；13 req/s 時 TPOT 22 ms，(b) 15 req/s TTFT p50 達 9 s。
- 最終 PD 版（FINAL v3）的同 job 四臂沒有 MuxWise 臂；MuxWise 欄只到 round C／I／§10。

## 4. 論文設定與我們的差距

論文（arXiv 2504.14489，精讀頁 [[2026-11-13-gpu-capp-and-ssaga-supply-the-dvfs-control-and-sensitivity-recipe-while-muxwise-supplies-the-real-gpu-sm-partition-mechanism]]；摘要的 2.20×／3.06× 經 11-13 主 session 對 arXiv 摘要頁確認，「ASPLOS '26」未確認）：

- 硬體以 8×A100-80GB（NVLink）為主，另有 8×H100、8×H200（Qwen3-235B）；軟體 PyTorch 2.6.0、SGLang 0.4.10post2、CUDA 12.8。模型 Llama-8B／70B 與 Qwen3-235B。
- baseline：SGLang chunked-prefill、NanoFlow、LoongServe、SGLang-PD（靜態 disaggregation）。TBT SLO：8B 50 ms、70B 100 ms。
- 結論：goodput 平均 2.20×、最高 3.06×；Llama-8B 對 chunked／NanoFlow／LoongServe／SGLang-PD 為 2.6×／5.2×／2.0×／1.3×。H100／H200 對 chunked-prefill 平均 P99 TTFT 2.28×、P99 TBT 1.81×。
- 論文自述限制：SLO 寬鬆或離線時沒有優勢；contention 無法管理只能保守估計；未開源（artifact 為 SGLang fork 的 branch）。

差距：**我們的 H200 單卡（Qwen3-30B-A3B MoE）與論文（A100×8，dense 8B／70B）不同，公開碼缺論文的預測器與 SLO 驅動，所以「我們量到 MuxWise 公開版輸」不能反推論文的 MuxWise 輸。**

### baseline 選 chunked 會放大收益

- 同 H200 的 §10：拿 chunk8192（論文常用 baseline 型）當分母，pd_prio_go 在 (c) 是 +21.3%；改拿最強的 mixed4096 就只剩 +2.2%（雜訊）。`pd/REPORT.md §10`：「拿 chunk8192 當 baseline 會高估 PD 的收益」。
- S12 照論文 SLO 重算（job 643531，Qwen3-30B-A3B FP8，2048/256，20 req/s，**單一 rate、n=1**，不是 goodput；原始紀錄 `results/643531/rescore_paper_slo.txt`，commit `9d7d55c`；詳見 [[2026-11-23-same-gpu-pd-scoreboard-v1-is-frozen-and-the-architecture-plan-runs-a0-to-a5-with-dsm-and-tma-last]] §3a）：att(2 s, 25 ms)＝TTFT ≤2 s 且平均 TPOT ≤25 ms 的比例，chunk4k 0.19、chunk8k 0.20、pd_spread 0.45、**pd_prio 1.00**。但 pd_prio 的 TTFT p50（1214 ms）比 chunked（755～874 ms）差，TTFT 門檻收到 1 s 時 pd_prio 也只剩 0.32。門檻是寫死的絕對值，不是 SCOREBOARD v1 的 k·solo。→ 只要 baseline 是 chunked 且 SLO 偏向 TPOT／TBT，PD 的收益會被放大；這與論文選 chunked prefill 當主要對手的設定一致（這句是對照，不是對論文結果的驗證）。

## 5. 為什麼其他實作沒錄 prefill CUDA graph

### 讀碼確認的部分（`pd/PORT_SPEC.md §0 第 2 點、§1.1、§3、§4`）

- **MuxWise（公開碼＝0.5.19 pdmux）**：`model_runner.py:1767` 的 `is_split_prefill()` 分支排在 prefill graph runner 判斷**之前**，所以 pdmux 的 prefill 一律 eager；pdmux 還要求 `chunked_prefill_size == -1`（`validation_hook.py:110-122`）。設計上是 layer-wise 逐層送，每輪層數依 `split_forward_token_budget`／token 數決定，形狀每輪不同。
- **Bullet**：兩個 worker process＋libsmctrl stream mask；`PORT_SPEC` 記載「mask 改變後 replay 會不會套用 launch stream 的 mask，碼裡沒處理」，repo 的測試程式沒有結果（未知）。
- **semi-PD**：只有 D capture（`semi_pd_scheduler.py:409-411`），P 不呼叫 `init_cuda_graphs`，一律 eager。
- 三家的 prefill 都不錄 graph；A0 診斷出的主因（每次 prefill 約 82 ms CPU）沒有任何一家解決。

### 推論部分（沒有直接證據）

- pdmux 因 `chunked_prefill_size==-1`，prefill capture size 是空的，SGLang 因此記 "Disable prefill CUDA graph"（`cuda_graph_setup.py:364-366`）；這段因果是 PORT_SPEC 自己標的推論。
- 一個合理的解釋是：layer-wise／變長 prefill 形狀多、且 green context 上 graph 的 SM 限制行為有坑（我們自己踩到「一般 stream capture 的 graph replay 到 green context 時不受 SM 分區限制」，`pd/REPORT.md §6`），所以他們選 eager。**這是我們的猜測，沒有在任何一家的文件或論文裡找到他們的理由。**
> [!note] 2026-12-01 晚補查（見 [[2026-12-01-prefill-cuda-graph-is-common-and-muxwise-explicitly-dismissed-it-so-only-the-concurrent-two-graph-path-and-eagle3-on-same-gpu-pd-are-unseen-while-the-three-traps-and-the-baseline-critique-are-already-documented]]）：MuxWise 論文 v3 §3.2.2 明寫考慮過 piecewise prefill graph、因 prefill kernel 比約 10 ms 啟動開銷長（Llama-70B、8×A100）而不採用；SGLang v0.4.10.post2、v0.5.3rc0 都沒有 prefill graph runner，v0.5.4 才有 `piecewise_cuda_graph_runner.py`。窄版本新穎度評「中」。
- **MuxWise 論文用 SGLang 0.4.10post2，論文系統的 prefill 有沒有 graph 未查證**；公開碼是另一個基底（0.5.3rc0）。不要把「0.5.x 的 pdmux 走 eager」直接當成論文系統的行為。主 session 另查到（只查了這一個檔）：SGLang v0.4.10.post2 的 `server_args.py` 只有 decode 的 `cuda_graph_max_bs`，grep 不到 prefill／piecewise／breakable graph 選項。

### 範圍與新穎性（主 session 一手查證，2026-12-01）

- 「prefill 不錄 CUDA graph」**只限這三個公開的同卡 PD 實作**（MuxWise／pdmux、Bullet、semi-PD），不可推廣成別的結論，更不可當成新穎性。
- prefill CUDA graph 本身不是新的：SGLang v0.5.19 `python/sglang/srt/server_args.py:1854–1892` 有逐 phase 的 CUDA graph 設定，prefill 可選 full／breakable／tc_piecewise；vLLM main `vllm/config/compilation.py:758–774` 預設 FULL_AND_PIECEWISE，對 prefill 與 mixed prefill-decode batch 錄 piecewise cudagraph。
> [!note] 2026-12-01 晚補查（見 [[2026-12-01-prefill-cuda-graph-is-common-and-muxwise-explicitly-dismissed-it-so-only-the-concurrent-two-graph-path-and-eagle3-on-same-gpu-pd-are-unseen-while-the-three-traps-and-the-baseline-critique-are-already-documented]]）：MuxWise 論文 v3 §3.2.2 明寫考慮過 piecewise prefill graph、因 prefill kernel 比約 10 ms 啟動開銷長（Llama-70B、8×A100）而不採用；SGLang v0.4.10.post2、v0.5.3rc0 都沒有 prefill graph runner，v0.5.4 才有 `piecewise_cuda_graph_runner.py`。窄版本新穎度評「中」。
- 我們可能成立的窄版本是「在卡內分離、兩個 graph 並行重播的路徑上把 prefill graph 做起來」；**新穎性待查**，本頁不主張「沒人做過」或「首創」。
- 我們補上 prefill graph 的做法與代價：私有 graph pool（共用 pool 會非同步 IMA，commit `a56ae01`）、input buffer 改名避免與 decode 共用；效果見最終結果頁 §3（solo TTFT 96.5 → 44.7 ms）。

## 6. 限制

- 公開碼不等於論文系統；我們沒有論文的預測器、SLO 驅動切換，也沒在論文的硬體與模型上跑。
- MuxWise 臂只在 round C／I／§10，沒和最終版（pyhook41）放在同一個 job；最終版相對 mixed4096 的結果見最終結果頁。
- 同節點內才可比；不同節點差可達約 9%。
- `muxwise_pub` 的 `_v3` 含義未確認（見 §1）。
