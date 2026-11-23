# 從 HPCAI 2026 qwen 紀錄搬到同卡 PD 的優化候選（2026-11-23）

只讀整理，沒有新量測。來源有三個：team wiki `~/Documents/HPC/TODO_LLM_Wiki`、qwen 題目資料夾 `problems/hpcai26-qwen/`、Claude memory（`project_qwen_*`、`feedback_*`）。

**縮寫**
- `Q/` ＝ `problems/hpcai26-qwen/`
- `QP/` ＝ `Q/patches/`
- `QR/` ＝ `Q/result/`
- `WT/` ＝ `wiki/techniques/`
- `mem:` ＝ memory 檔
- 檔名太長的寫成「開頭*」，用 glob 可以唯一展開。

**數字怎麼讀**
- qwen 的數字是 16 卡、閉環 aiperf、開 speculative decoding、模型 Qwen3-235B 下量的，**只當出處，不當預期收益**。
- 預期值一律對照本專案 `MEASURE.md` 的 kernel 佔比估算：
  - prefill 每層（M4）：MoE 57.1%（`fused_moe_kernel` 48.3%、`moe_sum_reduce` 2.3%、`act_and_mul` 2.3%）、attention 14.6%（FA3 11.3%、KV copy 2.8%）、o_proj 12.5%、qkv 7.6%、norm 等 5.7%、router 1.1%。
  - decode（M1／M3，30B）：bs=64 時每步約 13.4 ms，MoE 6.72 ms（約 50%），attention 3.14 ms（約 23%）。bs=128 時每步約 17.7 ms，MoE 8.17 ms（約 46%），attention 5.58 ms（約 32%）。
- **我親自在原始檔 grep 複核過的數字標 [已複核]**；其餘來自三份子調查的摘要，標「未複核」。不確定的標「未查證」。

**SGLang 開關**
- `--enable-pdmux`、`--sm-group-num`、`--enable-mixed-chunk`、`--chunked-prefill-size`、`--cuda-graph-bs`、`--disable-overlap-schedule`、`--enable-two-batch-overlap`、`--moe-runner-backend`：在團隊 fork 的 `server_args.py` 裡有這些欄位（`HPCAI26-Team1-Qwen/engines/sglang`，tag `repro/sglang-nano4-5207-*`）。**原廠 0.5.19 沒有逐一查證。**
- 所有 `SGLANG_AP_*`、`DG_AP_*` 都是團隊自己的 overlay／patch，原廠沒有。**§1 的 B、C 兩表，除了標明的旗標（`--cuda-graph-bs`、Triton config 檔），一律沒有原廠開關。**
- 叢集上的二進位檔（FA3 farm、dgpkg）11-23 已隨 nano4 `/work` 清掉。patch 目錄裡多半還有 `apply*.py` 或 `.diff`，要從原始碼重建。

---

## 0. 先講結論

1. **qwen 的大部分 kernel 優化在這裡是「對稱」的，兩個臂都會一樣變快，不會拉開 pd_prio 對 chunked 的差距。** 例如 MoE 調參、量化融合、KV 寫入融合。做這些是為了讓兩個臂都是最強版本，而且兩個臂都要套。
2. **只有兩類東西會改變差距：**
   - **pd_prio 自己的開銷**：解耦迴圈的 host 同步、decode 被 prefill 干擾的機制、decode 批次的波數懸崖。
   - **chunked 的人為劣勢**：混批次時 FA3 沒帶 scheduler metadata、DeepGEMM 依 M 跳階。這類**必須先修進 baseline**，否則差距是假的。
3. **功耗上限下，「並行重疊」換不到吞吐。** qwen 量到 attention 和 GEMM 並行、長區塊下對依序執行是 **1.004**，焦耳 1,861 對 1,859 J（[已複核] `QR/2026-09-26-attention-cannot-borrow-slack*`:22,43）。HBM 綁的 kernel 本身就吃 650 W。
   ⇒ S9／S12 的高負載（撞 700 W）下，pd_prio 的優勢只能來自延遲分配（ITL 尾巴），不能來自「免費重疊」。能換成時間的只有三種：少焦耳、拿掉 DRAM 綁 kernel 本身的時間、拿掉 kernel 邊界空隙。
4. **TMA 分兩類。** (a) FA3 走上 TMA paged-KV 路徑（page 256＋kBlockN 128）在 qwen 是實打實的 serving 收益，但本專案 `page_size=1` 還沒用上，而且 decode 半邊要有 speculative decoding 才成立（見 B0）。(b) **DSM／cluster multicast 在 qwen 的有效項全部是靠功耗封頂兌現的小項（0.2～3% 的 kernel 時間）**，而且有兩個硬限制：
   - H200 一次只放得下 30 個 4-CTA cluster；
   - cluster 和 DeepGEMM accumulator 雙緩衝互斥。
   這和 `MEASURE.md` 的 A5(a)「HBM 省量上限約 4%」一致。A4（跨 phase 共用權重 tile）在 qwen 沒有直接前例，最接近的是 Ridge-fused（混列 GEMM），結果 NO_GO（見 §4）。

---

## 1. 排序清單

欄位說明：
- **打哪裡**：D＝decode 每步時間、P＝prefill 吞吐、I＝decode 被干擾、C＝CPU 排程、W＝功耗上限、T＝TTFT。
- **有利**：對稱／pd_prio／chunked。「chunked」代表這是 baseline 的人為劣勢，修了會讓 baseline 變強。
- **工作量**：h＝小時級，d＝天級，w＝週級。

### A. 先做（決定差距是不是真的）

| # | 手法 | 出處與 qwen 數字 | 打哪裡 | 有利 | 拉開差距？ | 工作量／風險 | 改 kernel？ | 開關 |
|--:|---|---|---|---|---|---|---|---|
| A1 | **修掉混批次 FA3 的 split-KV 人為成本（只在一步帶 16～256 個 prefill token 時出現：ShareGPT 型短輸入、chunk 的尾段；n≥512 時 fused 不比 split 慢，S12 的 2048 輸入／chunk≥512 碰不到）**。做法二選一：decode 列和 prefill 列拆兩次呼叫；或在 mixed 路徑補 scheduler_metadata、固定 num_splits。另外加 schedmeta v3（每個 forward 只算一次 `prepare_varlen_num_blocks`） | 本專案 `MEASURE.md` B：bs=128、n=256 時 fused 比 split 多 **+4.33 ms**，combine 117 µs／層；n=512／2048 時 fused−split 為 −0.18／−0.14 ms（沒有 combine）。wiki `wiki/tools/sglang-mixed-prefill-decode-batches-call-fa3-without-scheduler-metadata*`。qwen schedmeta v3 上限 0.40 ms、實測 −0.12 ms（[已複核] `QP/2026-09-19-schedmeta-v3/apply.py` docstring；數字未複核）。split 數由 GPU 端 `prepare_varlen_num_blocks_kernel` 重算，呼叫端的值會被壓掉（[已複核] `QP/2026-09-24-fa3-force-splits/apply_force_splits.py`） | D（chunked 的混批次步） | **chunked** | 會**縮小**差距，但這是公平比較的前提 | h～d／低。patch 原始碼在 `QP/2026-09-19-schedmeta-v3/`、`QP/2026-09-24-fa3-force-splits/` | 拆呼叫不用；force-splits 要重編 FA3 | 沒有原廠開關 |
| A2 [TMA] | **Triton `fused_moe` 重新調參，兩個臂都做**（TMA 是搜尋維度之一）。要點：<br>(a) 用對 triton 版本的目錄；<br>(b) down 要有自己的 `_down.json`；<br>(c) TMA 要放進搜尋空間；<br>(d) 查表鍵是**總 token 數**，tuner 預設鍵清單要涵蓋 decode bs（16～128）和 prefill／mixed 的 M（2k～8k） | qwen decode：<br>- 沒調時 kernel −7.9%（`QR/2026-08-27-the-decode-moe-kernel-is-untuned*`，未複核）<br>- down 加 config＋TMA，serving +2.4%（同 tile 不開 TMA −3.5%）（`QR/2026-09-16-the-decode-moe-down-projection*`，未複核）<br>- up 重掃加 TMA，MoE +4.7%、serving +1.13%<br>- triton 3.7.1 重調 +0.73%（未複核）<br>- 鍵是總 token、tuner 鍵最大只到 4096：`QR/2026-08-30-the-moe-config-lookup-key*`<br>本專案 `MEASURE.md` C 已觀察到「用的是 triton 3.2.0 fallback 表、down 沒有專用檔」 | D、P、W | 對稱（兩臂都要套） | 否。上限是 MoE 佔比：decode 約 46～50%、prefill 57% | h（跑 tuner）／低。要驗證生效：log 裡不能再出現 "reusing the tuned up-projection config" | 否 | 有。上游 tuner `benchmark/kernels/fused_moe_triton/tuning_fused_moe_triton.py`（在團隊 fork 看到；0.5.19 未查證） |
| A3 | **審計 pdmux 解耦迴圈的 host 同步，並在每個交接點打時間戳**。重點：<br>- pageable H2D 會讓 overlap 變同步；<br>- `.item()`、D2H；<br>- 迴圈裡的 sleep poll 與逐請求 log；<br>- prefill 完成 → merge → 送出首 token 這條路徑 | qwen：一行 pageable `torch.tensor(list, device=cuda)` 讓步間空檔 4.43→0.22 ms、GPU busy 87→95.6%、ITL −5.5%、+3.3%（[已複核] `WT/a-pageable-host-to-device-copy*`）<br>sleep poll 一比一吃吞吐，批次週期 496→526 ms（[已複核] `WT/a-poll-that-sleeps*`）<br>逐請求 log −47%（`WT/per-request-logging*`，未複核）<br>1,477 ms 延遲只有 21% 在做事（`WT/most-of-a-latency-budget*`，未複核） | C、T、D | **pd_prio** | **會**。目前 pd_prio 輸 chunked 的是 TTFT p50（1,090 對 852）和 ITL p50（21.1 對 15.3，S12）；S8 解耦後 TTFT p50 還多 18 ms（GIL） | h～d／低 | 否 | 無（自己的 pyhook4 程式碼） |
| A4 | **查清「旁邊 stream 有常駐 kernel 時 GEMM 慢 40%」這個機制**，看它是不是 S11 那 +26% 干擾的一部分 | qwen：o_proj DeepGEMM（M 23,964）在另一條 stream 掛著 `dist.recv` 時慢 **+37.9%**；換成 1 執行緒的 `torch.cuda._sleep` 慢 **+44.6～50%**。和 NCCL 無關，和 SM 數（`set_num_sms` 128／130）無關，和 cluster 無關。機制未明（[已複核] `QP/2026-10-02-pp-comm-contention/README.md`）<br>本專案 S11：高時脈時 decode 仍有 +3.7 ms 干擾，功耗相關只佔約 0.8 ms | I | **pd_prio**（如果能避開） | **會**，這是唯一可能從結構上拉開差距的項目 | d（microbench：decode GEMM 或 `fused_moe` 對上「旁邊常駐 FA3 persistent／sleep kernel」）／**高**：機制不明，可能沒解 | 未知 | 無 |
| A5 | **重算 FA3 decode 的波數懸崖**。30B 的 h_k=4，所以每請求 4 個 tile：1 CTA/SM 時每 33 請求一波，264 個駐留槽時是 66 請求。8B 的 h_k=8，分別是 16.5 和 33 請求 | qwen：tile 數超過 SM 數，attention 每次呼叫 +78%；BS_CAP 128 換到 +3.9%（[已複核] `WT/flash-attention-hopper-runs-one-tile-per-sm*`，頁內有 superseded 更正）<br>13:3 時 264 槽懸崖，BS 68 每步 +3.15 ms（`QP/2026-10-19-decode-bs-cap-above-66/`，未複核）<br>本專案 S10／S11 的 decode bs 約 80，**可能剛好在 66 之後**（未查證） | D、I | pd_prio 為主（它的 decode 是純 decode 呼叫）；chunked 的 decode 列混在 extend 裡，波數另算 | 可能會 | h（掃 D(bs) 在 30～36、62～72）／低 | 否（只是 cap）；要跨懸崖才要改 FA3 | 沒有原廠 decode cap 開關。`--max-running-requests` 同時是槽位池，不能拿來當 cap（qwen 教訓） |
| A6 | **綁核：client 與 server 分開核心** | qwen：`srun --overlap` 讓 worker、router、aiperf 擠在同一批核，CPU 空檔 63–66→9–12 ms，**+2.0%**（10,486→10,695.5，`QR/2026-10-03-13-3-reaches-10828*`:45，未複核）；aiperf 綁窄 +0.66%。本專案：vPower job 是 `--cpus-per-task=8`～`12`，`sglang.bench_serving` 和 server 跑在同一個 job、沒有綁核（[已複核] `jobs/s*.job.sh`）。pd_prio 多了 prefill worker thread，又受 GIL 影響（S8：TTFT p50 +18 ms） | C、T | pd_prio 為主（它多一條 CPU 熱執行緒） | 可能會 | h／低 | 否 | `taskset`／`numactl`，不是 SGLang 開關 |
| A7 | **把 overlap schedule 開／關列為 chunked baseline 的掃描軸** | qwen：prefill 側關掉 overlap scheduler，首 token 不再晚一個批次週期，DFlash2 6P1D 上 **+9.27%**（三趟中位，TTFT avg −30%）（`QR/2026-09-15-turning-off-the-prefill-overlap*`，未複核）。那是 PD 的 prefill worker，同卡混批次是否同號未查證 | T | chunked（baseline 調校） | 會縮小差距；屬公平性 | h／低 | 否 | `--disable-overlap-schedule` |

### B. DSM／TMA multicast（使用者要求必試）

| # | 手法 | 出處與 qwen 數字 | 打哪裡 | 有利 | 拉開差距？ | 工作量／風險 | 改 kernel？ |
|--:|---|---|---|---|---|---|---|
| B0 [TMA] | **prefill FA3 走上 TMA paged-KV 路徑：`--page-size 256` ＋ prefill kBlockN 224→128**。上游 `get_pagedkv_tma` 要兩個條件：`page_size % kBlockN == 0`，以及 `seqlen_q×(h/h_k) > kBlockM`。本專案目前 `page_size=1`（[已複核] `MEASURE.md` 共同方法），所以 prefill FA3 現在**沒有**走 TMA。**decode（無 speculative decoding）不適用**：seqlen_q=1，30B 是 1×32/4=8、8B 是 1×32/8=4，都 ≤64，第二個條件不成立。qwen 的 decode kBlockN 96→128＋放寬 `>`→`>=`（decode attention **−14.2%**，50.66→43.48 µs，[已複核] `QR/2026-09-19-relaxing-one-inequality*`:11,61）是因為 verify 寬度 4×16=64 剛好卡在等號上，這裡搬不過來 ⇒ **只剩 prefill 半邊** | page 256：+1.87%（[已複核] `Q/2026-09-18-how-to-reproduce-the-9252*`:17）；prefill TMA tile 128：再 +1.32%，microbench 預測 +1.8%（[已複核] `Q/2026-09-18-how-to-reproduce-the-9374*`:17,88）。這兩項都是 L2，輸出位元會變 | P | 對稱 | 否 | page size：h（旗標）；kBlockN：d（重建 FA3 flash_ops）／中：page 256 會改 KV 配置粒度與 prefix 行為 | page 不用；kBlockN 要 | `--page-size` 有；kBlockN 沒有 |
| B1 [DSM] | **moe_align 改用 8-CTA thread-block cluster（DSM），一個 warp 負責一個 expert**（align v3.1） | CUDA graph 內每層 5.81 → **3.31 µs**（[已複核] `Q/2026-09-20-how-to-reproduce-the-9763*`:40）<br>本專案估算：48 層 × 2.5 µs ≈ 0.12 ms/步，佔 decode 步 13.4～17.7 ms 的 **0.7～0.9%**<br>Triton `fused_moe` 路徑也要先做 `moe_align_block_size`，所以適用 | D | 對稱 | 否 | d（團隊 overlay `SGLANG_AP_MOE_ALIGN_SCATTER=3`，原始碼在 `QP/2026-09-19-moe-align-fused-scatter/`，未確認完整）／低：逐位元。注意早期三種單 kernel 版都比原本慢 | 是 |
| B2 [TMA] | **prefill FA3 的 K/V 跨相鄰 q-tile multicast（ClusterM=2）** | 封頂下 layers 0–63 **−0.69%**、64–93 **−0.93%**（CI 排除 0）；L2→SM 讀 −46%；逐位元。ncu 單次呼叫（不封頂）反而**慢 0.8%**（3.259→3.284 ms）；之後的 farm 是 −45%。**沒有 serving 結果**（交接備妥、未投遞）（[已複核] `QP/2026-10-19-fa3-kv-multicast/README.md`:20,31,33,152）<br>本專案估算：prefill FA3 佔 11.3%，整體約 0.1% | P、W | 對稱 | 否 | d（要重建 FA3 farm）／中：只在封頂兌現 | 是 |
| B3 [TMA] | **DeepGEMM 開 cluster_n=2 multicast（用 `DG_AP_LAYOUT` 覆寫），只限 prefill 的大 M**。⚠ 原廠 heuristic 在大 M 時本來就會選 cluster 2（qwen M=15,976：gate_up 128×192 cm2、o_proj 256×128 cn2，[已複核] `QP/2026-10-19-multicast-l2-bytes-sweep/README.md`:23,26）；down cn2 的收益來自拿掉團隊自己的 1:1 規則。⇒ **第一步是用 `DG_PRINT_CONFIGS` 讀回，可能已經是 no-op**；decode M 開 multicast 是輸的（§3）。對 8B dense 的 o_proj／FFN 有直接意義；30B 只有 qkv／o 走 DeepGEMM | qwen prefill down（BM256）原本根本沒開 multicast。改 cn2 後：封頂下 **−3.2% 時間、−2.0% 焦耳**，L2tex 12.2→9.2 GB，逐位元；serving ABBA +0.22%（[已複核] `QP/2026-10-19-down-cn2/README.md`）<br>8 種 layout（含 cm2／cn2）輸出都和預設逐位元相同（[已複核] `QP/2026-09-20-deepgemm-layout-override/README.md`） | P、W | 對稱 | 否 | d（patch：`QP/2026-09-20-deepgemm-layout-override/deepgemm-v0.1.7-ap-dg-layout.diff`，要對上 0.5.19 環境的 DeepGEMM 版本）／中 | 是（重編 DeepGEMM） |
| B4 [DSM/TMA] | **A4／A5(b) 的實作陷阱清單**（不是優化，是避坑） | - **`cuStreamWaitValue32` 只要靠 GPU 端寫入來滿足，就會鎖死整個 context**；從另一執行緒對閒置 stream 發的 memcpy 也回不來（[已複核] `WT/custreamwaitvalue32-wedges-the-context*`）⇒ 跨 kernel 的 try-wait 旗標不要用 stream-wait-value，要在 kernel 內輪詢。<br>- 手寫 wgmma 要兩側 fence（`WT/a-hand-written-wgmma-kernel-needs-operand-fences*`）。<br>- swapped tileM &gt;256 會在 TMA descriptor abort（`WT/a-swapped-tilem-above-256*`）。<br>- sm90 TMA 要 `sm_90a` 後綴（`WT/cuda-arch-suffix-a*`）。<br>- 4-CTA cluster 只放得下 30 個（120 SM），見 §3。 | — | — | — | — | — |

### C. 對稱的 kernel 項（兩臂都套，讓 baseline 是最強版本）

| # | 手法 | 出處與 qwen 數字 | 本專案上限（佔比） | 工作量／風險 | 改 kernel？ |
|--:|---|---|---|---|---|
| C1 | **DeepGEMM 依 M 範圍覆寫 tile（`DG_AP_LAYOUT N:K:m_lo:m_hi:bm:bn:cm:cn`），專修 8B 的 M 跳階**。8B 的 FFN 在 M=65～128 比 M=144～256 慢 40%；pd_prio 的 decode bs=65～128 正好落在這段（M=64 在快區） | - qwen qkv 在 M≤512 從 64×144 改成 128×96：microbench 14.3→11.1 µs，serving +0.69%<br>- bs129 懸崖約 60% 來自 tile 換階<br>- log 的 M 經過 page 取整，tile 排名會在 m-block 邊界翻盤<br>（`QR/2026-09-19-the-0p545-ms*`、`WT/a-batch-size-read-from-the-scheduler-log-is-page-rounded*`，未複核）<br>- 換 tile 輸出逐位元（[已複核] layout-override README） | 8B decode FFN 跳階區 −30～40%（`MEASURE.md` A 表：M=128 是 4.20 ms，M=144 是 2.96 ms）。**對 pd_prio 的 8B decode 可能是最大的單項**（未查證）；chunked 也受益 | d／中。先用 `DG_PRINT_CONFIGS` 看實際選中的 tile | 是 |
| C2 | **DeepGEMM accumulator 雙緩衝**：同一個 math WG 內，WGMMA(k) 和 promotion(k−1) 重疊 | qwen decode：qkv −2.7 µs／層、o −1.8 µs／層；16 卡步長 −0.70 ms（−1.89%）；分數只 +0.47%（因為 prefill 綁住）；逐位元。限制：BM64、cluster 1、BN≤128；**和 multicast 互斥**（`QR/2026-10-11-accum-double-buffering*`，未複核） | 30B decode 的 qkv＋o；8B 的全部 dense | d／中。patch 在 `QP/2026-10-11-firmus-handoff-decode-double-buffer*/d2c-*.diff` | 是 |
| C3 | **SiLU·quant exact 融合，並跳過 padding 列** | qwen：每層 7.41→3.98 µs，步長 −0.34 ms，serving +1.03%，逐位元。生產列約 2/3 是 padding（`QR/2026-09-19-a-bit-exact-fused-silu-quant*`，未複核） | `act_and_mul` 佔 prefill 2.3%；decode 未量 | d／低 | 是（Triton） |
| C4 | **KV 寫入融合**：一支 Triton kernel 讀 bf16、轉 fp8、直接寫 KV 池 | +1.46%（8,952→9,083，[已複核] `Q/2026-09-18-how-to-reproduce-the-9083*`:22） | KV copy 佔 prefill 2.8%（23.4 µs／層）。**只在 FP8 KV 時適用**；本專案 KV dtype 未查證 | h～d／低 | 是 |
| C5 | **qkv 的 fp8 quant 融進 add＋input_layernorm（跳過 bf16 寫入）**；prnorm（topk combine＋下一層 norm＋quant） | qkv：+1.16%，逐位元（`QR/2026-09-11-fusing-the-qkv-input-fp8-quant*`）<br>prnorm：235B prefill −45.8 µs／層，已到 roofline（`QR/2026-09-23-fusing-moe-topk-combine*`）<br>（皆未複核） | norm 等 5.7%＋`moe_sum` 2.3% | d／低；prnorm 的 `num_warps` 必須是 8 | 是 |
| C6 | **MoE 前處理三合一**（align＋count_and_sort＋gate_up 輸入 quant）；zero-bias 快取 | 前處理每層 10.8→6.3 µs，步長 −0.29～−0.62 ms；zero-bias −0.10 ms/步（`QP/2026-10-04-moe-prep-fuse/`、`QP/2026-09-19-zero-bias-cache/`，未複核） | decode 小 kernel；0.5～3%（推估） | h（zero-bias）／d（三合一） | 三合一要；zero-bias 只改 Python |
| C7 | **decode graph bucket 加密** | 生產原本只捕捉 [48,96]；attention 在 44→46 跳 +51.6%；細 bucket +1.086%（`QR/2026-09-08-the-decode-attention-cliff*`，未複核）<br>墊到下一個 bucket 本身很便宜，只佔落差 20%（`WT/a-batch-size-cap-that-is-not-a-graph-bucket*`） | pdmux 的 decode graph | h／低 | 否：`--cuda-graph-bs` |
| C8 | **最後一層只算最後一個 token**（lastattn／lastprune）。**qwen 因合規關掉，這裡可以重開**：最後一層的 attention 和 MoE 只需要最後一個 token 的輸出（K/V 在 attention 之前已經算好） | 關掉兩者約 −0.44%（472386 對 471429，`Q/README.md` 合規註記） | 約 1/48 的 prefill 計算（約 2%，推估）。chunked 只在最後一個 chunk 生效 | d／中：要確認 KV 和 logprob 路徑沒被跳掉 | 否（Python 切片） |
| C9 | 只在 qwen 因合規關掉、這裡可以重開的有損項：S32/O16（f16 累加 O）、SiLU·quant 一次捨入（1R） | S32/O16：prefill 容量 +1.2～2.1%，但全層開會溢位、accept −3.6%（`QR/2026-10-07-s32-o16*`）；1R：1 卡 −28.7 µs／層，16 卡沒兌現（mem:`project_qwen_prefill_stack_2026_10_07`） | 要跑 accuracy | d／中～高（精度） | 是 |

### D. 量測方法學（直接套用）

| # | 規則 | 出處 |
|--:|---|---|
| D1 | **封頂下的項目，microbench 要用持續負載 ≥2 s，丟掉前段，記 J／時脈，同 allocation 交錯 ABBA。** 短爆發時時脈在 1,980 MHz、沒碰到上限，看不到省焦耳的收益（M1～M4 都是 142 W 的低 duty cycle，見 `MEASURE.md` 限制） | mem:`feedback_judge_energy_items_under_sustained_load`；`WT/under-a-power-cap-re-rank-gemm-tile*` |
| D2 | **按 kernel 類別歸因，不要用「時間＝焦耳÷700 W」。** 生產 GEMM dlnT/dlnf ≈ −0.92～−0.95（時脈綁）；SiLU·量化 −0.17、prnorm −0.04（吃滿 698 W 但 DRAM 綁）；拿掉 DRAM 綁 kernel，它的時間 1:1 兌現 | [已複核] `QP/2026-10-02-power-mechanism/README.md` §1 |
| D3 | 少用 SM 會讓時脈升高，但時間仍 +7～15%（寬而慢比較省）⇒ **把 SM 切給 decode 的代價，prefill 這邊要用實際時間算** | `WT/under-a-power-cap-the-fp8-blockwise-gemm-promotion-ffma*`（未複核） |
| D4 | **同一張 GPU、同節點的配對 A/B**；用雜訊底線挑指標；符號檢定的檢定力 p^n | `WT/node-identity-moves-goodput*`、`WT/pick-the-metric-by-its-noise-floor*`、`WT/the-same-sign-rule*` |
| D5 | 每個 job 開頭檢查 `clocks_event_reasons`：0x88 的節點 GPU 只剩 1/5～1/7 速度 | mem:`reference_nano4_hw_power_brake_nodes` |
| D6 | profiler 陷阱：<br>- CUPTI 會把 Triton 的時間算到同 stream 的下一支 kernel；<br>- CPU-traced eager profile 讓 GPU 餓著；<br>- `start_profile` 後立刻 stop 只錄到一步，憑空造出步首空檔；<br>- 熱 L2 重播同一份權重會低估約 10%；<br>- 孤立 kernel 的收益要先重現生產 kernel 時間才算數。<br>**pdmux 的雙 stream 特別要查 CUPTI 歸屬** | `WT/cupti-can-attribute*`、`WT/a-cpu-traced-profile*`、`WT/a-profile-that-stops*`、`WT/a-gemm-microbench-that-replays*`、`WT/an-isolated-kernel-win*` |
| D7 | 旗標「被接受」不等於生效：逐項回讀實際生效值（例如 triton config 有沒有載到、`DG_PRINT_CONFIGS`、FA3 cluster 讀回）。掃開關時 `server_args` 以外，還要掃 `srt/environ.py`；找到開關還要查接線 | mem:`feedback_verify_execution_evidence_before_trusting_a_run`、mem:`feedback_scan_environ_not_just_server_args` |
| D9 | **token 1 的計量邊界**：TTFT 和 ITL 共用 t(token1)。把首 token 往後押 Δ，TTFT +Δ、ITL −Δ/(N−1)；qwen 曾因此把 ITL 讀成 14.04（真值 17.07）。SCOREBOARD v1 的 TPOT 從第一個 token 起算，所以 pd_prio 的 merge 時機會同時移動 TTFT 和 TPOT，比較兩臂前要先對齊 | `WT/holding-token-one-inflates-ttft*`（未複核） |
| D8 | 閉環專屬的結論在 open-loop Poisson 下**不成立**，不要搬：prefill 加速被稀釋兩次、ITL 省下的都變成 TTFT、輸出長度決定 TTFT↔ITL 的匯率、開場 burst 的階梯。open-loop 下吞吐固定是 λ，加速直接變成延遲與達標率 | `WT/in-a-closed-loop-a-prefill-speedup-is-diluted-twice*` 等 |

### E. 可能有用、但還沒定的項目

- **MoE 權重本側 L2 讀取，配合 green context 依 L2 側別切 SM**：本側效應 −7～−11%，但分成兩次啟動多花 11～27 µs，淨 +3%（S3 未過閘門）（[已複核] `QP/2026-10-19-decode-moe-l2-locality/README.md` 標題）。
  - pd_prio 已經在用 green context，這條和 vPower 的 GPC／L2 拓樸主軸相關。
  - 工作量是週級，要自己掌控權重擺放。
- **schedule：continuous batching 下 refill 的 off-by-one-step**：已結束的請求要到之後的 `filter_batch` 才被濾掉，會多佔一步空位。qwen 修掉後 decode 滿批時間 27%→66%，+0.52%（[已複核] `QR/2026-09-25-counting-only-unfinished*`:3,8）。
  - 那是 PD decode 的 prealloc 路徑；**pdmux 的 decode 有沒有同樣的問題，未查證**。
- **chunked baseline 的調參要成對**：實際批次 = min(上限筆數, token 預算 ÷ 每筆 token 數)，只調一邊等於死參數（`WT/a-batch-size-cap-and-a-token-budget-cap-are-a-pair*`）。掃 chunk size 時要一起掃 `--max-running-requests` 與 `--max-prefill-tokens`。
- **speculative decoding**：qwen 最大的單項收益。不過它是對稱的，而且會改變比較的定義（verify 寬度會改變 FA3 的 tile 數），不建議在這個專題引入。

---

## 2. 不適用（依賴多 GPU、多節點 PD 或 router）

all-reduce 系列（RSN、twoshot＋moe_sum、AR 融合、multicast gathers、NVSwitch unicast push、mnnvl）、PP（leader-admit、ppdyn、pp-jit、PP 批次空檔）、router／gateway（early-header、early-stream、early-respond、router pull、listen backlog）、NIXL／KV 傳輸、vpargmax（vocab-parallel）、AFD／ExpertPlex 跨卡、跨卡 MoE 池化、EP／DP attention、Lynx 式 expert 選擇。

其中三個**教訓**仍然適用：
- early-respond 是 TTFT↔ITL 的零和交換，+0.18% 在雜訊內（[已複核] `Q/README.md`）。
- 「每個 iteration 才檢查一次」的事件，平均要等半個 forward（`QR/2026-09-16-45-percent-of-ttft*`）。pd_prio 的 prefill 完成 → merge 有同樣的形狀，歸在 A3。
- qwen 的「colocated」指的是同節點、不同 GPU，**不能當同卡證據**。

## 3. qwen 已驗證「無效」，不要重做

分三種，只有第一種可以直接沿用結論。

**(i) 機制層的負結果（可直接沿用）**
- **persistent MoE down**：逐位元，但 69.2→111.2 µs（慢 1.6×）（`Q/2026-09-25-decode-itl-20-percent-campaign-ledger.md`，未複核）。
- **down 用 fp32 atomic 合併 8 expert**：拿 13 µs 的串流讀換 68 µs 的爭用 atomic（檔名結論）。**down-lastsum**：每層 +48～52 µs（mem:`project_qwen_13_3_handoff`）。
- **SiLU·quant 融進 gate_up epilogue**（三次嘗試）：慢 6～12%，封頂下鏈時間 +9.8%。頻寬綁 kernel 的 ALU 放進算力綁 GEMM 的 epilogue，要付兩次（`WT/moving-alu-work-from-a-bandwidth-bound-kernel*`）。
- **換 decode MoE backend**（CUTLASS、deep_gemm、masked DeepGEMM、TRT-LLM）：比調好的 Triton 慢 15～78%。BN256＋FUSE_SWIGLU 慢 2.87～9%。
- [DSM/TMA]**DeepGEMM 2×2 multicast（cluster 4）**：逐位元，gate_up L2tex −5.64 GB；但 H200 一次只放得下 30 個 4-CTA cluster（120 SM），封頂下 gate_up **+4.8%**；省 5.64 GB 只少 0.04 J（約 7 pJ/B）（[已複核] `QP/2026-10-19-dg2d-multicast/README.md`）。
- [DSM/TMA]**decode dense GEMM 開 cluster／multicast**：一開就失去 accumulator 雙緩衝，候選慢 12～44%；qkv 開 cm2 的 multicast 本身沒用（`QP/2026-10-19-decode-gemm-capped/`，未複核）。
- **prefill DeepGEMM tile 全掃**：大 M 下 heuristic 預設已是最快（M=12,288／15,977，四個形狀）。**跳階只出現在小／中 M**，見 C1。
- **promotion 重排程、ping-pong**：BM128 ping-pong 對生產慢 20～33%。
- **FA3 調校**：stages 3、3 warpgroup、軟體 exp2、暫存器瘦身、ping-pong 都無效；cuDNN fp8 SDPA 只在長度 256 對齊時快，serving −0.76%。
- **Flash-MoE**（中間結果不落地）：理想上限只有 −0.7～−0.8%。
- **PDL 加在主 stream 接縫**：ITL +0.40%（檔名結論 `QR/2026-10-03-pdl-on-the-two-main-stream-seams*`）。
- **排程**：迴圈裡 sleep 輪詢、逐請求 log、降低 poll 頻率，都會變差（見 A3 出處）。
- **two-batch-overlap 用在 prefill**：慢 29.8%（`QR/2026-09-03-two-batch-overlap*`，未複核）。
- **軟體平滑功耗**（插 spin／idle 借時脈）：2 ms 的 spin 讓鄰近 GEMM 快約 4.5%，但 spin 本身更貴；閒置要約 100 ms 才飽和（[已複核] power-mechanism §2：g=10 ms 只換 −2.3 ms）。
- **只重排、不改數值的「省能」**：上限 +0.06%。

**(ii) 因為另一側綁住、或閉環稀釋而沒兌現（同卡 open-loop 下可能不同，要重量）**
- accum 雙緩衝（C2）：−1.89% 步長只換到 +0.47%。
- prefill CPU trim：+0.371%／+0.05%。
- 1R（C9）。
- FA3 decode tail stream-K：BS72 的 decode 容量只有 −0.1%（`QP/2026-10-19-decode-fa3-tail-streamk/README.md`，13:3 專屬的 ITL 判準）。

**(iii) 因合規關掉，這裡可以重開**：lastattn／lastprune（C8）、S32/O16、1R（C9）、FP8WIRE（多卡，不適用）。

## 4. 和 A1／A4（混列共用權重）直接相關的 qwen 證據

- **Ridge-fused P+D 第 0 階段 NO_GO**（[已複核] `QR/2026-10-06-ridge-fused-pd-is-no-go*`，nano4 1×H200）：把完整 prefill 列和 verify 列放進同一次 GEMM。
  - 主形狀 P532＋V44（M=576），效率比 ρ_MoE ≈ **0.74**、ρ_dense 0.67～0.80。
  - 原因：混列讓每個 expert 的列數變零碎，補齊浪費變多。
  - 這是 235B 的形狀，而且 ρ 對照的是「卡 38 的 full-prefill 形狀」。和本專案 M1-c「混批次少讀 19～45% expert 權重」是**兩股相反的力**：省下的權重讀取 vs 零碎 group 的效率損失。
  - ⇒ A1／A4 要在 30B 形狀上量 ρ，它的程式可以直接借用：`QP/2026-10-06-ridge-phase0/bench_ridge_phase0.py`、`spec-ridge-phase0.md`。
- **chunked PP 評估**（`QP/2026-10-22-chunked-pp-eval/README.md`）：切小批次會讓 prefill 容量少 7～10%（推算），原因是每批固定成本攤不開、MoE padding 變多。這是閉環結論，只能當方向參考。

---

## 5. 前 5 名建議

1. **A2＋A1：baseline 公平性（兩臂都套）**。
   - A2：Triton MoE 重新調參。內容包括 down 自己的 config、TMA 放進搜尋空間、對的 triton 目錄、查表鍵涵蓋 decode bs 和 prefill M。
   - A1：混批次 FA3 的 split-KV 修正。
   - 理由：MoE 佔 decode 46～50%、prefill 57%，又跑在 fallback 表上（`MEASURE.md` C）。A1 只影響每步帶 16～256 個 prefill token 的情況，所以 ShareGPT 型負載要做，S12 的 2048 輸入幾乎碰不到。
   - 不先做的話，量到的差距分不清是架構還是調校。小時級，不改 kernel。
2. **A3＋A6：pdmux 解耦迴圈的 host 同步審計、交接時間戳、client／server 綁核**。
   - 理由：pd_prio 目前輸的是 TTFT p50（1,090 對 852）和 ITL p50（21.1 對 15.3）。qwen 一行 pageable H2D 值 ITL −5.5%，綁核值 +2.0%。
   - 這兩項只對 pd_prio 有利，而且便宜。
3. **A4：查「旁邊 stream 有常駐 kernel 時 GEMM 慢約 40%」是不是 S11 那 +26% 干擾的來源**。
   - 理由：S11 在高時脈下仍有 +3.7 ms 干擾，不是功耗造成的。qwen 量到的拖慢和 SM 數、NCCL、cluster 都無關（+38～50%）。
   - 這是唯一可能從結構上拉開差距的方向。風險高，先花一天做 microbench 定性。
4. **A5＋C1：decode 波數懸崖與 8B 的 DeepGEMM M 跳階**。
   - 30B 是 32 q／4 kv heads，每請求 4 個 FA3 tile，波界落在每 33／66 請求；S10 的 decode bs 約 80（是否落在懸崖上未查證）。
   - 8B 的 FFN 在 M=65～128 慢 40%，正好是 pd_prio 的 decode 區間。
   - 先做零成本的部分：掃 bs、`DG_PRINT_CONFIGS` 讀回。確認落在懸崖上，才花一天做 cap 或 tile 覆寫。
5. **TMA／DSM 組合，在封頂持續負載下量**。
   - B0：`--page-size 256`，讓 prefill FA3 走 TMA，再加 kBlockN 128。qwen 上合計約 +3.2%，是 qwen 裡最大的 TMA 項。decode 半邊在無 speculative decoding 時不成立。
   - B1：moe_align 8-CTA cluster（DSM，每層 5.81→3.31 µs）。
   - B2：prefill FA3 K/V multicast（封頂下 −0.7～−0.9%，沒有 serving 結果）。
   - B3：先讀回 DeepGEMM 實際選中的 cluster，可能已經是 no-op。
   - 理由：使用者要求必試。除了 B0，每項都是 0.1～1% 等級，而且主要靠功耗封頂兌現，不會改變 pd_prio 對 chunked 的排名。
   - 真正的 A4（跨 phase 共用權重 tile）應先用 Ridge phase-0 的 microbench（`QP/2026-10-06-ridge-phase0/`）在 30B 形狀上量 ρ_MoE，再決定要不要做。
