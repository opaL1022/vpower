# 同卡 PD「逐 phase 分開調」九項新意查證

- 調查日期：2026-11-23。只做文獻與公開程式碼搜尋，沒上叢集、沒跑實驗。
- 前情：已讀過的同卡 PD 論文（semi-PD、MuxWise、Nexus、DuetServe、Bullet、ConfluxServe、RAPID-Serve、ExpertPlex、ClusterFusion）
  整理在 `same-gpu-pd-survey.md`、`same-gpu-pd-eval-settings.md`。這些論文已經分開調 SM 份額、排程／batch、是否錄 CUDA graph、
  平行度。本文件不重複那些，只查下面九項。
- 查證等級標記：
  - **[原文]**：讀了全文 HTML／PDF。
  - **[原文前段＋摘要]**：WebFetch 對長頁只回前約 40k 字元原文，其餘是模型摘要。沿用舊 survey 的慣例，標註哪些結論出自摘要段。
  - **[摘要]**：只看 abs 頁或搜尋片段。
  - **[原始碼]**：直接讀 GitHub tag 的原始碼。
  - **【搜尋沒找到】**：列出查詢字串與次數。**這不等於沒人做。**
- 新意評分（高／中／低）只評「我們做的那個窄版本」；另外單列「單卡 H200 可行性」，兩者不混在一起。

---

## 0. 一表看完

| # | 項目 | 最接近的前例 | 新意 | H200 可行性 |
|---|---|---|---|---|
| 1 | 依「與誰並行」選 kernel 設定（限制 persistent grid、改非 persistent） | ExpertPlex（MoE 專家層的 adaptive persistent kernel，P/D 在 tile 邊界多工）；GOLDYLOC（AMD、GEMM 對 GEMM）；NanoFlow（限 GEMV thread block 數）；FLARE／Tally（改寫 BE kernel 成 PTB）；**SGLang TBO：prefill 時 DeepGEMM `num_sms = 總數 − DeepEP SM`**；FA3 `sm_margin` | 中（窄版本：green-context PD 分區內、逐 phase 的 FA3／MoE persistent kernel） | 高 |
| 2 | 每個 phase 依分到的 SM 數各自 tune MoE／GEMM tile | GOLDYLOC（GPU/2、GPU/4 限 CU 的離線 tune）；WaveTune（N_SM 是裝置常數）；C2CServe（依 MIG 大小選 kernel） | 中 | 高 |
| 3 | chunk／batch 對齊 kernel config 跳階 | Sarathi（chunk＋decode token 對齊 tile 128）；Bullet（點出 wave quantization）；C2CServe（依 MIG 大小 profile chunk） | 低～中 | 高（但 pdmux 禁用 chunked prefill，要改對齊 prefill batch token 數與 `split_forward_token_budget`） |
| 4 | 投機解碼參數依 prefill 負載／P-D 狀態調；同卡 PD＋投機解碼 | FASER（draft／target 各一個 green context，spec 長度依 batch 與 SM 份額）；**SGLang 0.5.19 `--speculative-adaptive`（依 batch 與接受長度調 num_steps，明文不支援 pdmux）**；SpecServe／AdaSpec、TurboSpec（依 batch 調長度）；LMSYS pdmux blog 把 spec 列為 future work | **高**（同卡 PD＋spec 的組合）；中（只做「依 prefill 調長度」） | 中（pdmux event loop 沒有 spec 分支；adaptive spec 明文不支援 pdmux） |
| 5 | 兩個 phase 用不同 attention／MoE backend | **SGLang 已有 `--prefill-attention-backend`／`--decode-attention-backend`**（0.5.19 有，pdmux 下讀碼看可以組起來） | attention：**低**（已存在）；MoE：中 | attention：高；MoE：中（要兩份 layout，見 6） |
| 6 | 單卡為兩個 phase 存兩份不同 layout／格式的權重 | Disaggregated Quantization（2609.26333：單裝置、兩 phase 不同精度、循序執行、prefill 權重從 SSD 串流）；DynaCore（模擬加速器）；PIM 類雙份權重 | 中高（數值相同、只差排列、同時並行的版本） | 高（依參數量推算 30B-A3B FP8 權重約 30 GB，H200 141 GB 放得下第二份） |
| 7 | 軟體切記憶體頻寬或 L2 給不同 phase | SGDRC（PPoPP '25，VRAM channel coloring，P40／A2000，CNN）；2508.08448（願景文，指令延遲節流）；Die-scaling（PD multiplexing 讓 task-private 資料 NUMA-local）；CUDA L2 set-aside（並行 kernel 共用） | 高（cache hint／access policy 逐 phase）；中（頻寬節流） | cache hint：高；頻寬節流：中；channel coloring：低 |
| 8 | 分開的 KV pool／KV 精度給不同 phase | 沒找到同卡版本；TriAxialKV（同一 pool 依 bit 寬切，不依 phase）；跨卡 PD 的 FP8 交接 | 中（但價值存疑：prefill 寫、decode 讀，分精度要轉換） | 中 |
| 9 | 單卡分開的功耗預算給不同 phase | PEACE（SoCC '26：V100＋MPS，整卡 cap 下選 SM 切法）；RAPID（2601.12241：跨卡 P／D 分功耗）；GreenLLM（分 phase DVFS） | 高（沒找到前例） | 中；**使用者自己的分 SM 調頻模擬是負結果**，價值風險高 |

> 「多卡 PD 才能分開調」的對應：跨卡 PD 天生就能讓 P、D 各用不同 backend（5）、不同權重格式（6；HMA-Serve、DQ 的 PTQ arm）、
> 各自的 KV pool 與精度（8）、各自的功耗上限（9；RAPID）。同卡要做到，就得解決共享權重、KV、功耗的問題。
> 這是一個好講的框架，但 5 已經被 SGLang 做掉一半，6 已被 DQ 佔掉「不同精度」那一半。
> （HMA-Serve：Tenstorrent，prefill BFP8、decode BF16、跨硬體分離 [搜尋片段，未讀]。）

---

## 1. 依「與誰並行」選 kernel 設定

### 有人做的
- **ExpertPlex**（arXiv 2607.18002）[原文 v2，尾段未讀；見舊 survey 2.4 節]：MoE 專家 GPU 上跑 Adaptive Persistent Kernel，
  以 CTA-cluster 為單位在 tile 邊界做 P/D 空間＋時間多工與有界搶佔。批評 MPS／Green Context「分配在一個 kernel 期間固定」。
  **這是「persistent kernel × 同卡 P/D 並行」最接近的 LLM 前例**，只是它的路線是自寫一個統一的 persistent kernel，
  不是替現成的 FA3／DeepGEMM／Triton kernel 依分區選設定。attention 仍跨卡分 P/D。
- **GOLDYLOC**（arXiv 2409.02227，AMD＋UW-Madison，cs.AR）[原文前段＋摘要]
  - 做法：離線在「GPU/2（CU 與 LLC 各減半）、GPU/4」的資源限制下 tune GEMM，模擬共享環境，產生 GO-Kernels。
    執行期由輕量 dynamic logic 選並行度與 kernel。原文：「GOLDYLOC tunes kernels offline with resource constraints, which emulates various shared resource environments」。
  - 硬體與範圍：MI100、rocBLAS／Tensile；只做 GEMM 對 GEMM（另有少量 element-wise 與 attention 的 batched GEMM）；RNN／Transformer 訓練與推論前向。
  - 不同處：不分 prefill／decode；執行期不限 grid；沒有 GEMV 或 attention kernel 對 GEMM 的並行；不是 NVIDIA persistent kernel。
  - 摘要段說「GO-Kernels 的 tile 常比 isolated 版大」。
- **NanoFlow**（OSDI '25，arXiv 2408.12757）[原文前段＋摘要]
  - 摘要段：「explores all possible kernel implementations varying the number of thread blocks」，有單獨與成對 profiling；
    GEMV 與網路 kernel 的 thread block 數限制在 8–128。
  - 不同處：同一批 nano-batch 的運算／記憶體／網路重疊，不是 SM 分區下的 PD。
- **FLARE**（Colorado School of Mines＋Huawei，PDF 未標發表處；從參考文獻年份推約 2019–20）[原文 PDF 前段]
  - 改寫 best-effort kernel，做到 SM 分區與 SM 內 thread block 分區；用 microbenchmark 引導的靜態搜尋＋線上搜尋找分區策略。TITAN V。
  - 這裡的「設定」是 SM／TB 分區，不是 tile 參數；也不是 LLM。
- **Tally**（arXiv 2410.07381）[原文前段＋摘要]
  - 用 slicing 與 PTB（persistent thread block）兩種 block 層級 primitive 改寫 best-effort kernel，線上 profile 選設定（例如 slice 數）。
    評估含 Llama-2-7B 推論與訓練共置。
  - 不同處：選擇不依共跑對象而變（依 kernel）；不是 PD。
- **POD-Attention**（ASPLOS '25）[摘要]：主張分開 tune prefill 與 decode attention kernel 在混批下不是最佳，於是融合成一個 kernel。
  這是「co-run aware」最直接的 LLM 前例，不過做法是融合而不是改設定。
- **SGLang 自己就有逐 phase 限 persistent grid** [原始碼，v0.5.19]
  - `batch_overlap/operations_strategy.py`：`_compute_moe_deepseek_blog_prefill`、`_compute_moe_qwen3_prefill` 設
    `deep_gemm_num_sms = total_num_sms - DeepEPConfig.get_instance().num_sms`；decode strategy 設 `None`。
  - 由 `two_batch_overlap.py` 經 `configure_deep_gemm_num_sms()` → `deep_gemm.set_num_sms()` 生效。
  - 意義：**「prefill 時讓 GEMM 少用 SM、把 SM 讓給並行的通訊 kernel」在 SGLang 裡已經存在**，用在跨卡 EP＋TBO。
  - **但 pdmux 沒做** [原始碼，v0.5.19 tarball 全庫 grep]：`srt/multiplex/` 兩個檔、`decode_cuda_graph_runner.py`、`eager_runner.py` 都沒有
    `num_sms`／`set_num_sms`／`sm_margin`／`deep_gemm`。引用 `enable_pdmux`／`get_stream_groups` 的地方只做 stream 與 CUDA graph 的分組，
    沒有依分區大小改 kernel 設定。`decode_attn_backend_group` 每個 stream group 各建一個 backend 實例，用的是同一組設定。
- **FA3 `sm_margin`** [原始碼，Dao-AILab/flash-attention main `hopper/flash_attn_interface.py`]：預設 0，
  註解「Can be tuned if some SMs are used for communication」。所以 FA3 persistent scheduler 能讓出 SM 的接口已經存在，目的是留給通訊。
- **DeepGEMM `set_num_sms`** [README]：「set/get the maximum SM count to use」。
- **SGLang pdmux 的並行 bug**（PR #37905，2026-11 關閉）[原文 PR]：Marlin 把 workspace 當跨 CTA lock，兩條 green-context stream 並行時死鎖。
  可見 pdmux 下的 kernel 確實沒為並行設計過，但這是正確性問題，不是設定選擇。
- 2611.13762（analytical GPU perf model）[原文前段]：FA3 decode 在 H20 的 78 SM 上，128 個 tile 分配不均，改 KV split 從 359 降到 319 µs。
  這是整卡、單 kernel 的結果，**不是分區或並行**。

### 搜尋沒找到
- 「green context／MPS 分區內，把 FA3／DeepGEMM persistent kernel 的 grid 依分區 SM 數重設」的量測或系統：【搜尋沒找到】。
  - standard 6 次：`interference-aware kernel configuration concurrent kernels GPU autotuning co-run`；
    `FlashAttention-3 persistent kernel grid size concurrent execution co-located kernel SM partition`；
    `persistent kernel occupies all SMs spatial sharing problem LLM serving non-persistent kernel green context`；
    `GOLDYLOC globally optimized GEMM kernels concurrency tuned in isolation`；
    `persistent GEMM kernel "green context" OR MPS fewer SMs num_sms grid mismatch performance co-located LLM`；
    `kernel tuned in isolation suboptimal under concurrent execution LLM serving attention GEMM co-execution configuration selection`。
  - extended 1 次：`co-location aware kernel tuning: choosing GPU kernel launch configuration (grid size, tile, persistent vs non-persistent) when the kernel shares the GPU with another concurrent kernel or reduced SM partition, LLM inference`。
  - GitHub issue 搜尋：SGLang `pdmux green context`（37 筆，只看標題）、vLLM `FA3 MPS`（0 筆）、FlashInfer `green context`／`sm_margin`（只看標題）。
  - 讀過但沒有這項的：SubGPU Pipelining（2611.14904，明言不改 kernel）、KerColle（2609.22335）、GC-MoE（2611.04222，只依分區重算自己的 ring 與 grid sync 範圍）、Bullet（只預測部分 SM 下的延遲）。
- 未查證：DeepGEMM／FA3 在 green context 內查到的 SM 數是整卡還是分區。依它們查 device property 的寫法推測是整卡，**沒有驗證**。

### 新意評估：中
- 機制（並行時限 grid、依資源限制 tune、改成 PTB、自寫 P/D 共用的 persistent kernel）都有前例：SGLang 自己的 TBO、ExpertPlex。
- 窄版本仍空著：在同卡 PD 的 green-context 分區裡，逐 phase、逐分區，給 FA3（`sm_margin`／`num_splits`）、DeepGEMM（`set_num_sms`）、
  Triton MoE 設定分區感知的值，或改走非 persistent 路徑。
- 撞題風險：GOLDYLOC（概念）、SGLang TBO（實作模式）、ExpertPlex（persistent × P/D）。寫的時候要主動引用，並說明差在
  「green-context PD 分區下替現成 kernel 選設定」，而不是自寫 kernel。
- 前提未驗證：這一項的收益取決於 FA3／DeepGEMM 在 green context 內是否仍以整卡 132 SM 定 grid。這要先用 0 SU 級的 microbench 確認，再談收益。

---

## 2. 每個 phase 在分到的 SM 數下各自 tune MoE／GEMM tile

### 有人做的
- **GOLDYLOC**（同上）：在限 CU 數的環境下離線 tune，是最接近的前例。但它的 CU 數不是執行期輸入，摘要段說 wave count 用的是硬體總 CU 數。
- **WaveTune**（arXiv 2604.10187，SJTU＋Alibaba）[原文前段＋摘要]：依 wave 數 ⌈G/N_SM⌉ 分段建模，選 GEMM、grouped GEMM（MoE）、FA 的設定。
  原文：「NSM represents the number of SMs available on the GPU」，但它是**每張裝置的常數**，沒有分區或可變 SM 預算。摘要段說主要針對 prefill／TTFT。
- **C2CServe**（arXiv 2605.19481）[原文前段＋摘要]：MIG 上的 serverless serving。摘要段說 kernel 選擇依「target MIG partition」，
  HybridGEMM 在兩種 GEMM 之間分 SM，分法依頻寬比例而不是 tile 設定。是「依分區大小選 kernel」最接近的 LLM 前例，但不是 PD，也不是 green context。
- **RaZeR**（arXiv 2501.04052）[摘要]：小 GEMM 故意少用 SM（10 SM 只用 8）以減少 reduction 階段。單卡，不是分區。
- **SGLang 現狀** [原始碼 v0.5.19]：Triton fused-MoE 設定檔以 `E=…,N=…,device_name=NVIDIA_H200,dtype=…` 命名
  （例如 `triton_3_2_0/E=128,N=768,device_name=NVIDIA_H200,dtype=fp8_w8a8,block_shape=[128, 128].json`）。**沒有 SM 數這個 key。**
  pdmux 下不論分到幾個 SM，用的都是整卡 tune 出來的設定。例如依 `divide_sm` 的預設（132 SM、CC 9.0、`sm_group_num=8`）讀碼推算，
  6 組 (prefill, decode) 是 (112,20)、(104,28)、(96,36)、(88,44)、(80,52)、(72,60)，每一組都套同一份 H200 設定檔。

### 搜尋沒找到
- 「green context 或 MPS 分區內，依分區 SM 數各自 autotune MoE／GEMM，並且逐 phase」：【搜尋沒找到】。
  - standard 3 次：`SM count aware GEMM tile configuration autotuning partitioned GPU fewer SMs MPS`；
    `LLM serving kernel selection under SM partition green context tile config retune prefill decode reduced SMs`；
    `MIG instance size kernel autotuning Triton config per GPU partition SM count retune`。
  - extended：與第 1 項共用 1 次。
- Blackwell 的 MPS 研究（2611.07535）[摘要] 提醒：MPS 50% 時驅動回報 74 SM，實際可排 88 SM。要拿實測的分區 SM 數當 key，不能信回報值。

### 新意評估：中
- 「依資源限制 tune」是 GOLDYLOC 的概念，但「同卡 PD 的 prefill 與 decode 各自在自己的 SM 份額下 tune MoE」沒找到前例。
- 和第 1 項合起來寫成一個貢獻（partition-aware kernel configuration）比分開寫有力。
- 可行性高：在 green context 內跑 SGLang 現成的 `benchmark/kernels/fused_moe_triton/tuning_fused_moe_triton.py`（v0.5.19 tarball 確認存在）即可，每個分區、每個 phase 各存一份 JSON，以 `(phase, sm_count)` 當 key。

---

## 3. chunk 大小對齊 kernel config 的跳階

### 有人做的
- **Sarathi**（arXiv 2308.16369）[原文前段＋摘要]
  - 原文：「the time to compute a prefill sequence suddenly increases when the sequence length is just higher than a multiple of 128」。
  - 摘要段：chunk＋併入的 decode token 數取 tile 大小的倍數，例如 256−(B−1)。
  - **只考慮 tile 大小，沒考慮 SM 數或 wave。**
- **Bullet**（arXiv 2504.19516v4）[原文前段]：原文「GPU kernels typically use power-of-2 grid sizes ... conflicts with non-power-of-2 SM counts」，
  點出 wave quantization，但沒有拿來定 chunk 大小。
- **C2CServe** [摘要段]：每個模型、每個 MIG 大小各自 profile chunk 大小，chunk 大小影響 C2C 權重 tile 的重用。
- Deadline-aware adaptive chunking（2609.07883）、SPEAR（2606.11244）[摘要]：用延遲預測器或延遲表選 chunk，屬於黑盒，不看 kernel 跳階。
- NVIDIA spec-decoding blog [摘要]：以 GEMM M≈128 當 attention 效率門檻，推出 draft 長度 D = 128/G − 1。這是 kernel 形狀感知調參的另一個例子。

### 搜尋沒找到
- 「chunk 或 prefill token 數依分區 SM 數對齊 wave，或對齊 MoE 設定表的 M 分段」：【搜尋沒找到】。
  - standard 2 次：`chunked prefill chunk size aligned to GEMM tile wave quantization kernel shape aware batch size LLM serving`；
    `chunked prefill token count multiple of SM count wave quantization partition dynamic chunk size GPU tile tail effect LLM`。

### 新意評估：低～中
- tile 對齊有 Sarathi。新意只剩「依分區 SM 數的 wave 對齊」與「對齊 MoE 設定表的 M 分段」，比較像工程細節，不足以當主貢獻。
- 注意 SGLang 0.5.19 pdmux 的 `validation_hook.py` 斷言 `chunked_prefill_size == -1`（pdmux 不相容 chunked prefill）。
  pdmux 的 prefill 是依 layer 切的 split prefill，每次 forward 的層數由 `split_forward_token_budget // extend_num_tokens` 決定。
  所以這一項在 pdmux 下要對齊的是 prefill batch 的 token 數與 layer split 預算，不是 chunk。

---

## 4. 投機解碼參數依 prefill 負載／P-D 狀態調整；同卡 PD＋投機解碼

### 有人做的
- **FASER**（arXiv 2604.20503，2026-04）[原文前段＋摘要]
  - draft 與 target model 各在一個 Green Context，SM 份額固定。原文：「FASER explicitly partitions GPU SM resources to co-locate the draft-target pair」。
  - spec 長度逐 request 決定，輸入是「the current batch size b and SM allocation r」。目標是每個 committed token 的延遲（Eq. 2）。
    另有 early pruning 與 frontier-based chunked verification。
  - 基於 vLLM（摘要段：v0.15.1）；摘要段說 Qwen3-0.6B／32B（1×H100）與 Llama3.2-1B／3.3-70B（2×H100，TP=2）。
    硬體描述有出入：原文 §2.2 寫「a 96GB NVIDIA H100 GPU」，摘要段 §6.1 寫兩張 96 GB H100。模型與硬體以原文為準，**未核對**。
  - **它切的是 draft／target，不是 prefill／decode**；讀到的部分沒有 prefill 負載當輸入。prefill 看起來走一般 continuous batching。
- **SpecServe／AdaSpec**（arXiv 2503.05096）[摘要]：依 batch 與接受率調 spec 長度，長度與 batch 大小反向。
- **The Synergy of Speculative Decoding and Batching**（2310.18813）[摘要]：離線 profile 一張 batch→spec 長度的查表。
- **TurboSpec／SmartSpec**（2406.14066）[摘要]：閉迴路控制 spec 長度，高負載時關掉 draft 的 prefill。
- **LMSYS PD-Multiplexing blog**（2025-09）[原文，見舊 survey]：明列 MTP／speculative decoding 為 future work。
- **SGLang 0.5.19 pdmux** [原始碼]：`multiplexing_mixin.py` 裡沒有 spec、draft、eagle 的處理；event loop 只排 split prefill 與 decode。
  所以上游 pdmux 能不能接投機解碼**未查證**，讀碼看是沒接。
- SGLang 有 `--speculative-attention-mode`（prefill／decode，預設 prefill）決定 target verify 與 draft extend 走哪個 backend [原始碼]。
- **SGLang 0.5.19 已有 adaptive spec** [原始碼 `speculative/adaptive_spec_params.py`、`server_args.py` 2270 行]：
  - `--speculative-adaptive`：「dynamically adjusts num_steps based on acceptance rate」。預設設定依 batch 大小分檔，
    bs 1 → candidate_steps [1,3,7]、bs 8 → [0,1,3]、bs 32 → [0,1]、bs 64 → [0]。
  - 只支援 EAGLE／EAGLE3、topk=1。`adaptive_unsupported_reason` 明文：
    「enable_pdmux=True is not supported (adaptive state swap does not update decode_attn_backend_group)」。
  - 意義：「依 batch 調 spec 步數」在同一個 codebase 裡已經存在；**它在 pdmux 下被擋掉**，也沒有 prefill 負載這個輸入。
- 非 adaptive 的 spec 能不能和 pdmux 一起跑：**未查證**。scheduler 的 `event_loop_pdmux` 沒有 spec 分支；
  `eagle_draft_cuda_graph_runner.py` 等把 `enable_pdmux` 寫死 False，`multi_layer_eagle_draft_extend_cuda_graph_runner.py` 則讀 server_args。

### 搜尋沒找到
- 「同卡 SM 切分 PD＋投機解碼」：【搜尋沒找到】。
  - standard 4 次：`adaptive speculative decoding draft length based on prefill load batch size serving system`；
    `speculative decoding with chunked prefill interference draft length adjust prefill co-batched`；
    `speculative decoding prefill decode spatial multiplexing same GPU SM partition EAGLE semi-PD MuxWise`；
    `FASER fine-grained phase management speculative decoding SM allocation 2604.20503`。
  - extended 1 次：`same-GPU prefill decode disaggregation with speculative decoding or MTP, SM partitioning green context, adapting draft tokens to prefill load`。
  - 加上舊 survey 的 1 次：`speculative decoding draft target model SM partition green context same GPU concurrent`。
- 「spec 長度或驗證寬度以 prefill 負載（佇列 token、prefill 拿走的 SM）為輸入」：【搜尋沒找到】。上述 4＋1 次都沒有命中。
  FASER 用的是 SM 份額 r，是最近的一個。

### 新意評估
- 同卡 PD＋投機解碼，而且 spec 參數跟 P/D 分區狀態聯動：**高**。
- 只做「依 prefill 負載調 spec 長度」：中。FASER 已經把「SM 份額」當成 spec 長度的輸入；SGLang 的 adaptive spec 已經依 batch 分檔。
  差別只是輸入多了 prefill 狀態。
- 可行性：中。pdmux event loop 沒有 spec 分支，要把 EAGLE3 的 draft／verify 接進 decode stream group。
  也可以從 SGLang adaptive spec 擋 pdmux 的原因（state swap 沒更新 `decode_attn_backend_group`）著手修。
  verify 的 token 數改變 decode 的 M，又牽動第 2 項的設定。
  Hugging Face 上有社群的 Qwen3-8B EAGLE3 drafter（例如 RedHatAI、WhiFlash、AngelSlim 版）[搜尋片段，未驗證品質與授權]。

---

## 5. 兩個 phase 用不同 attention／MoE backend（SGLang 0.5.19 原始碼查證）

### 有人做的：SGLang 本身
- **選項存在** [原始碼 v0.5.19 `python/sglang/srt/server_args.py`]
  - `decode_attention_backend`（1666 行），help：「Choose the kernels for decode attention layers (have priority over --attention-backend)」。
  - `prefill_attention_backend`（1680 行），help 同上，改成 prefill。
  - 文件稱這叫 hybrid attention，標 Experimental [docs.sglang.io attention backend 頁，摘要]。
- **其他逐 phase 選項也已存在** [原始碼]：
  - `cuda_graph_backend_decode`／`_prefill`、`cuda_graph_max_bs_decode`／`_prefill`、`disable_prefill_cuda_graph`／`disable_decode_cuda_graph`。
  - `linear_attn_decode_backend`／`_prefill_backend`、`dsa_decode_backend`／`dsa_prefill_backend`。
  - `deepep_mode=auto`：help「`low_latency` for decode batch and `normal` for prefill batch」。這已經是**依 phase 選 MoE 通訊 kernel**，用在 EP。
- **沒有的** [原始碼]：沒有逐 phase 的 `moe_runner_backend`、`fp8_gemm_runner_backend`、`kv_cache_dtype`。
  `speculative_moe_runner_backend` 是給 draft 用的，不是給 phase 用的。
- **pdmux 下能不能用** [原始碼，讀碼推論，**沒有執行驗證**]
  - `model_runner_components/attention_backend_setup.py::build_attention_backends`：
    `enable_pdmux` 時，主 `attn_backend` 與 `sm_group_num` 個 `decode_attn_backend_group` 都用 `_build_resolved_backend(resolved=...)` 建。
    `resolved.decode != resolved.prefill` 時，每一個都包成 `HybridAttnBackend(decode_backend=..., prefill_backend=...)`。
  - `hybrid_attn_backend.py::_select_backend`：`is_decode_or_idle()` → decode backend；`is_target_verify()` → 看 `speculative_attention_mode`；
    其他（含 pdmux 的 `ForwardMode.SPLIT_PREFILL`）→ prefill backend。
  - `arg_groups/validation_hook.py` 的 pdmux 檢查只擋 `pp_size != 1`、chunked prefill、disaggregation mode、overlap schedule。**沒擋 hybrid attention。**
  - 結論：在 0.5.19 讀碼看，pdmux＋不同 prefill／decode attention backend 可以組起來，validation 不擋。**能不能正確執行未驗證**
    （HybridAttnBackend 加上 green-context stream 加上每組各自的 CUDA graph，交互作用沒測過）。
- **版本注意**：`srt/multiplex/` 在 v0.5.19、v0.5.20、v0.5.21、v0.5.23 的 tree 裡都還在。
  v0.5.20 以後 `server_args.py` grep 不到 `enable_pdmux`，flag 的定義位置可能搬家了（**未查證**）。上游 main 在 PR #43898
  「[Refactor] scheduler: Remove PD multiplexing」（2026-10-30 合併）移除 pdmux，理由是「few users and no CI coverage」。
  所以以 SGLang 為底的同卡 PD 之後要自己維護 fork。

### 新意評估
- 不同 attention backend：**低**。SGLang 已經有選項，只是沒人在同卡 PD 下報告結果。可以當作「我們用了、量了」，不能當新意。
- 不同 MoE backend：中。上游沒有逐 phase 的 MoE runner 選項；`deepep_mode=auto` 是 EP 通訊層的前例。
  但不同 MoE backend 通常要不同的權重 layout（例如 FlashInfer TRT-LLM MoE 要 shuffled BlockMajorK），實際上會落到第 6 項。

---

## 6. 單卡為不同 phase 存兩份不同 layout／格式的權重

### 有人做的
- **Disaggregated Quantization: Specializing LLM Prefill and Decode**（arXiv 2609.26333，列為 NeurIPS 2026）[原文前段＋摘要]
  - 兩種做法：
    - format-disaggregated：同一份權重，prefill 用 NVFP4（含 activation 量化），decode 用 weight-only（LUT2／LUT3 或 NVFP4A16）。原文：「disabling activation quantization only on decode」。
    - fully-disaggregated：每個 decode 格式另外訓一份 prefill checkpoint。原文：「mandates storing an additional prefill checkpoint」。
  - 單裝置的記憶體處理（ODP）：prefill 權重逐 block 從 SSD 串流，借用一塊「prefill 用不到的 decode 權重」空間，生成前再還原。原文：「occupy no additional device weight memory at the cost of extra reads」。
  - 硬體：DGX Spark（GB10）量速度、llama.cpp 擴充；摘要段說準確度在 GB300 上跑，用 vLLM＋NIXL 真的跨節點分離。
  - 與我們的差別：精度不同（我們想做數值相同、只差排列）；P、D **循序**執行，沒有同卡並行；沒有 SM 分區；沒有 batched serving 評估（搜尋摘要說作者自承）。
- **DynaCore / A Shape-Adaptive Architecture with Disaggregated Quantization**（arXiv 2610.07443）[原文前段＋摘要]：
  prefill W8A8、decode W4A16，自製模擬加速器（28 nm 合成），不是 GPU。原文：「Assigning different precisions to the two phases does not imply storing two copies of the model」。
- **PIM 類**（HBM-PIM、PAISE）：PIM-SHERPA（2603.09216）引述它們「host 用一份、PIM 用一份」的雙份權重 [搜尋片段；abs 頁沒有證實這段描述]。
  PIM-SHERPA 自己用雙緩衝＋線上重排，避免第二份完整權重 [摘要]。
- **T-MAN**（2511.11248，NPU）[摘要]：反過來設計單一 layout，避免雙份。
- **WaferLLM**（2502.04563）[摘要]：decode 重新擺放部分權重，自承 P/D 之間有重擺成本。晶圓級硬體。
- **TRT-LLM「MoE as Dense GEMM」blog** [原文前段]：DenseGEMM 與 TRTLLM-Gen 各用不同 layout，依 token 數分區間比效能。**沒說有存兩份或執行期切換。**
- SGLang `flashinfer_deepgemm`（Hopper）「uses swapAB optimization for small M dimensions in decoding」[原始碼 help 字串]：小 M 的換位是 kernel 內的技巧，不是第二份權重。

### 搜尋沒找到
- 「同一張 GPU 上同時並行的 P 與 D，各用一份數值相同、layout 不同的權重（或不同 MoE backend 各自的 layout）」：【搜尋沒找到】。
  - standard 2 次：`LLM inference separate weight layout for prefill and decode duplicate weights different format single GPU`；
    `MoE weights shuffled layout low-latency kernel vs throughput kernel both copies TensorRT-LLM FlashInfer trtllm-gen decode prefill different backends`。
  - extended 1 次：`LLM serving keep two copies of weights in different layouts or precisions on one GPU for prefill and decode kernels (e.g., FP8 for prefill, W4A16 Marlin for decode), phase-specialized weight format`。

### 新意評估：中高（數值相同、layout 不同、同卡並行的版本）
- 「不同精度」那一半已被 DQ（2609.26333）佔走，而且不同精度在競賽規則與準確度上另有問題。
- 「數值相同、只差排列，讓 P、D 各用最適合自己 M 的 kernel，同時並行」沒找到前例。
- H200 可行性高：依參數量推算（FP8 每參數 1 byte，未計 scale 與 BF16 層），Qwen3-30B-A3B 權重約 30 GB、Qwen3-8B 約 8～9 GB，
  141 GB 放得下第二份 MoE 權重。
  代價是 KV 容量，要量 KV 少了以後的 goodput 淨效果。
- 撞題風險：DQ 的「phase-specialized weights」敘事很接近，必須明確引用並區分（同精度、同卡並行、為 kernel layout 而不是為量化）。

---

## 7. 單卡上用軟體切記憶體頻寬或 L2 給不同 phase

### 有人做的
- **SGDRC**（arXiv 2407.13996，PPoPP '25）[abs 頁＋HTML 前段＋摘要]
  - 用 shadow page table 做 VRAM channel 的 page coloring（2 KiB 粒度），通道對應表靠逆向工程（訓練 DNN 預測）建出來。
    約 1/3 通道給 best-effort tensor。另用 libsmctrl 做 tidal SM masking。
  - P40、RTX A2000；CNN 與小型 Transformer。**不做 LLM、不做 PD。** L2 只用來輔助逆向，沒拿來切。
- **Towards Efficient and Practical GPU Multitasking in the Era of LLM**（arXiv 2508.08448）[原文前段＋摘要]：願景文，提議在 load／store 插延遲來節流頻寬（摘要段：「potential workaround」）。**沒有實作與評估。**
- **Understanding GPU Resource Interference One Level Deeper**（arXiv 2501.16909，SoCC '25）[原文前段＋摘要]：
  - 量測型研究：LLM decode（vLLM，Gemma3-1B、Llama3.1-8B，H100 NVL）與合成 copy／compute kernel 共置。
  - 讀到的部分沒有 evict_first、access policy window 這類 cache hint。摘要段說 kernel 層級切 SM 與 DRAM channel「can mitigate」。**沒有真的 prefill。**
- **Die-scaling**（arXiv 2609.24270，ASPLOS '27）[原文，見舊 survey]：在 PD multiplexing 中讓 task-private 資料 NUMA-local，H200 decode +14.3%。
  這是「依 phase 安排 L2／記憶體區域」最接近的同卡 PD 前例，但手段是資料放置，不是 cache hint 或頻寬節流。
- **CUDA L2 persistence**（官方 programming guide §4.13）[搜尋片段，未讀全頁]：
  - `cudaLimitPersistingL2CacheSize` 設 set-aside，上限約 75% L2；`accessPolicyWindow` 加 `hitRatio` 逐 stream 或逐 kernel 設定。
  - 文件明說兩個並行 stream 的 window 會互相驅逐 set-aside 的 line；MIG 下停用；MPS 下只能在 server 啟動時設。
  - 所以它是「逐 stream 偏好」，不是硬分區。
- BWLOCK++（ECRTS '18）、MemGuard 系 [摘要]：在整合式 SoC 上節流 CPU 頻寬來保護 GPU kernel，不是 GPU 對 GPU。
- TACO '18 CTA＋頻寬分區 [摘要]：硬體或架構層的提案。

### 搜尋沒找到
- 「同卡 PD 下，用 cache hint（evict_first／no_allocate／persisting window）或頻寬節流分 L2／頻寬給 P、D」：【搜尋沒找到】。
  - standard 4 次：`cudaAccessPolicyWindow L2 persistence LLM inference prefill decode co-located cache partitioning software`；
    `software memory bandwidth throttling GPU concurrent kernels without MIG bandwidth regulation spatial sharing`；
    `L2 cache eviction policy hint evict_first streaming weights decode GEMV prefill co-run LLM inference`；
    `GPU memory bandwidth regulation concurrent kernels MemGuard-like software throttling real-time GPU`。
  - extended 1 次：`software L2 cache or memory bandwidth partitioning between prefill and decode co-located on one GPU, cache hints, access policy window, bandwidth throttling, LLM serving`。
  - 加上舊 survey 的 1 次：`L2 cache interference memory bandwidth partitioning prefill decode co-located kernels GPU characterization`。

### 新意評估
- cache hint 或 access policy 逐 phase：**高**（沒找到前例）。H200 可行性：
  - access policy window 是 stream／kernel attribute（上面的 CUDA 文件片段），不必改 kernel。但只控制 set-aside 的偏好，並行 stream 之間會互相驅逐。
  - PTX 的 `L2::evict_first`／`evict_last` 與 `createpolicy` 是依 PTX ISA 的記憶，**本次未查證**；這只能加在自寫或可改的 kernel 上
    （Triton MoE 可以，vendor 的 cuBLAS／DeepGEMM 要另外看）。
- 頻寬節流（插延遲或限 in-flight）：中。概念見於 2508.08448（只有願景），要改 kernel。
- VRAM channel coloring：新意中，但 H200 要先逆向 HBM3e 通道映射，SGDRC 只做過 P40／A2000，**可行性低**。
- 效果風險：decode 權重是串流讀取，在 L2 裡本來就很少重用。evict_first 主要保護的是 prefill 的工作集（activation、KV tile），
  收益大小要先用 microbench 確認。使用者帳本 S3 顯示真實 pdmux 下 SM 擺放差異落在雜訊內，L2 效應也可能很小。

---

## 8. 單卡上分開的 KV pool／KV 精度給不同 phase

### 有人做的
- 同卡 PD 系統一律共用 KV pool（semi-PD 常駐 process＋IPC、MuxWise in-place RadixCache、Bullet IPC＋atomic、RAPID-Serve 只由 decode 管 block）[舊 survey，原文]。
  Nexus 用 KV 使用率 >70% 觸發模式切換。
- **TriAxialKV**（2605.17170）[摘要]：INT2 與 INT4 兩個 pool 共用一段虛擬位址、各有 allocator。依 bit 寬切，不依 phase。
- 跨卡 PD 的 KV 精度交接 [HF 論壇、SpectrumKV 2606.08635，摘要]：decode 設 FP8 KV 時，prefill 端要直接寫 FP8，或 decode 端收到時量化。
  SpectrumKV 在傳輸時逐 token 用不同精度。
- vLLM FP8 KV blog（2026-04）[摘要]：FP8 KV 對 decode 有利，prefill 預設效能仍略差於 BF16。這可以當作「P、D 想要不同 KV 精度」的動機。
- SGLang 只有 `speculative_draft_kv_cache_dtype`（draft 專用）[原始碼]，沒有逐 phase 的 KV dtype。

### 搜尋沒找到
- 「同一張 GPU 上 P、D 各自的 KV pool 或 KV 精度（含容量切分）」：【搜尋沒找到】。
  - standard 2 次：`different KV cache precision for prefill and decode phase separate KV pool FP8 decode BF16 prefill`；
    `intra-GPU prefill decode KV cache memory split separate pools prefill reserved KV budget decode co-located single GPU`。
  - extended 1 次：`separate KV cache pools or different KV cache precision per phase within one GPU co-located prefill decode, FP8 KV for decode, memory capacity partition`。
  - 加上舊 survey 的 1 次：`KV cache memory capacity partition between prefill and decode same GPU co-located HBM allocation LLM serving`。

### 新意評估：中（價值存疑）
- 結構問題：同卡 PD 的 KV 由 prefill 寫、decode 讀。精度不同就得在交接時轉換（多一次讀寫，還多一道捨入），等於把跨卡 PD 的交接成本搬回單卡。
- 推測（**未查證**，要讀 SGLang FA3／FlashInfer backend 的 FP8 KV 路徑確認）：沒有 prefix 時，prefill attention 可能直接用當下算出的 BF16 K/V，
  只有寫入 cache 時才量化成 FP8。若是這樣，「prefill 高精度、decode FP8」在現行實作裡大致已經如此。有 prefix cache 時 prefill 仍要讀 FP8 KV。
- 比較有意義的版本是**容量切分**（prefill 的大批不准吃掉 decode 的 KV 而逼它 preempt），但這屬於排程與 admission，新意不在「逐 phase 分開調 kernel」這條主軸上。

---

## 9. 單卡上分開的功耗預算給不同 phase

### 有人做的
- **PEACE**（SoCC '26，Stony Brook）[PDF 前 5k 字元＋全文 grep]：在整卡功耗上限下，用 ML 預測 throughput 與功耗，選 MPS 的 SM 切分。
  V100、`CUDA_MPS_ACTIVE_THREAD_PERCENTAGE`；DL 訓練與推論共置對；LLM 只出現在 related work。
  原文：「the optimal SM partition ... shifts from 10%-90% to 90%-10% as frequency increases」。**它分的是 SM，功耗仍是整卡一個 cap。**
- **RAPID**（arXiv 2601.12241）[摘要]：一個節點內跨 GPU 的 P／D 分離，在總功耗上限下把功耗多分給 prefill GPU。是「P、D 各有功耗預算」的跨卡版本。
- **GreenLLM**（2508.16449）、VoltanaLLM、BiScale [摘要，見舊 survey]：分 phase 調 DVFS，但是跨卡或整卡分時。
- **On the Partitioning of GPU Power among Multi-Instances**（2501.17752）[abs]：在 A100 上用 ML 模型**估算**每個 MIG instance 的功耗，只做歸屬、不做執行。工作負載含 LLM 推論。
- GPU-CAPP（HiPC '18）[摘要]：系統軟體反應約 100 µs，追不上快速功耗尖峰。這是 launch pacing 的物理限制之一。
- **使用者自己的結果**（`2026-11-23-professor-feedback.md`）：分 SM 調頻模擬器三輪預註冊閘門沒過；獨立時脈相對共用時脈的整顆 DVFS 中位數 0，
  計入硬體代價後轉負。這和本項相鄰：同樣是「給不同 phase 不同的功耗／時脈」。

### 搜尋沒找到
- 「單卡 PD 下，用 launch pacing、duty cycling 等軟體手段給 P、D 各自的功耗預算」：【搜尋沒找到】。
  - standard 3 次：`per-kernel power budget software power capping kernel launch pacing GPU co-located workloads`；
    `power-aware SM partition prefill decode same GPU energy power cap colocated phases spatial sharing frequency`；
    `GPU kernel launch throttling to limit power draw software power capping without DVFS idle injection`。
  - extended 1 次：`per-tenant or per-partition GPU power budget enforced in software on a single GPU (kernel launch throttling, duty cycling, frequency) for co-located workloads, spatial sharing, LLM prefill decode`。
  - 加上舊 survey 的 3 次（見其 4.3 節）。

### 新意評估：高（新意），但價值風險高
- 沒找到前例。
- 但老師第 1 點（「調 SM 分配就能解，調頻的優勢在哪」）在這裡同樣成立：launch pacing 本質上是用時間換功耗，和少給 SM 很難分開。
  使用者的模擬已經顯示「分開的時脈」贏不了「SM 分配＋整顆 DVFS」。
- 要做的話，必須先證明有一個 SM 分配做不到、pacing 做得到的工作點，例如 prefill 撞 700 W cap、整顆降頻、拖慢 decode 的情況
  （使用者帳本 M9：decode GEMV 32 SM＋prefill GEMM 80 SM 共置撞 700 W sw cap）。

---

## 10. 新意最高、單卡 H200 可做的前 5 項

排序綜合「新意」「可行性」「效果被既有結果否定的風險」三者。

1. **同卡 PD＋投機解碼，spec 參數跟 P/D 分區狀態聯動**（第 4 項）
   - 新意：高。沒找到同卡 SM 切分 PD＋spec 的系統；LMSYS 把它列為 future work；上游 pdmux 沒有 spec 路徑。
   - 撞題風險：**FASER（2604.20503）**，用 green context 切 draft／target，spec 長度以 SM 份額為輸入；
     **SGLang 自己的 `--speculative-adaptive`**（依 batch 分檔，明文不支援 pdmux）；SpecServe／AdaSpec（依 batch 調長度）。
   - FASER 的 prefill 處理在讀到的部分沒提，關鍵差異落在沒讀到的後段，主張前要補讀它的 §4.3、§5、§7。
   - 要寫清楚的差別：我們切的是 P／D，spec 長度與驗證寬度的輸入是 prefill 佔用的 SM 與佇列，並且和第 2 項的 decode 設定一起選。
2. **分區感知的 kernel 設定：逐 phase、逐 SM 份額 tune MoE，並告訴 persistent kernel 分區大小**（第 1＋2 項合併）
   - 新意：中，但可行性最高、最便宜。上游 pdmux 用整卡的設定檔，沒呼叫 `set_num_sms`／`sm_margin`（v0.5.19 全庫 grep）。
   - 收益前提**未驗證**：FA3／DeepGEMM 在 green context 內是否仍以整卡 SM 數定 grid、MoE 設定在 60～112 SM 下是否真的換最佳解。
     先用便宜的 microbench 確認再投入。
   - 撞題風險：**GOLDYLOC（2409.02227）**，限 CU 數離線 tune GEMM；**SGLang TBO 自己的 `deep_gemm_num_sms = total − DeepEP SMs`**（prefill 限定）；
     **ExpertPlex（2607.18002）**，P/D 共用的 adaptive persistent kernel；NanoFlow。
   - 要寫清楚的差別：PD green-context 分區、attention 與 MoE 的 persistent kernel、key 是 `(phase, SM 數)`。
3. **單卡雙 layout 權重（數值相同、只差排列），讓 P、D 各用最適合自己 M 的 MoE kernel 並行**（第 6 項；也解開第 5 項 MoE backend 那一半）
   - 新意：中高。H200 的容量放得下。
   - 撞題風險：**Disaggregated Quantization（2609.26333）**。它是單裝置、逐 phase 的權重格式，但精度不同、循序執行、沒切 SM。
4. **逐 phase 的 L2 cache hint／access policy（例如 decode 串流權重 evict_first，保護 prefill 工作集）**（第 7 項）
   - 新意：高（沒找到前例），可行性高（PTX hint 或 stream attribute）。
   - 撞題風險：**Die-scaling（2609.24270）**，PD multiplexing 中的 NUMA-local 資料擺放；SGDRC（channel coloring，非 LLM）；2501.16909（量測）。
   - 效果風險：使用者的 S3 顯示擺放效應在雜訊內，L2 收益可能也小。先做 microbench 再決定投不投入。
5. **（有條件）逐 phase 功耗預算（launch pacing）**（第 9 項）
   - 新意：高，但價值風險最高。它和使用者已經得到的分 SM 調頻負結果，以及老師「SM 分配就能解」的質疑，是同一個問題。
   - 撞題風險：PEACE（整卡 cap 下選 SM 切法）、RAPID（跨卡 P／D 分功耗）。
   - 只有先找到「SM 分配做不到」的撞 cap 工作點才值得做。

**不建議當新意主張的**：
- 第 5 項 attention 部分：SGLang 已經有 `--prefill-attention-backend`／`--decode-attention-backend`，0.5.19 讀碼看在 pdmux 下組得起來。
  可以用，但要說明是現成功能。
- 第 3 項：Sarathi 已有 tile 對齊；而且 pdmux 不相容 chunked prefill。
- 第 8 項：KV 由 prefill 寫、decode 讀，分精度等於自找轉換成本。

---

## 11. 搜尋出現但未讀（之後可補）

- ECLIP（arXiv 2506.12598）：空間分區上的節能共置 ML 推論，依 kernel 群組分 CU。與第 1、9 項有關。
- GreenSpace（GitHub `prathamsingh404/-GreenSpace-Single-GPU-Spatial-Prefill-Decode-Disaggregation-Engine`）：個人的單卡空間 PD 專案，內容未看。
- EAServe（2609.31551）：多模態 encode-aware 分離；搜尋片段說 HBM 頻寬讓 decode 不適合和別的工作共置。
- SpecStream（2609.33184）：同卡 draft／target 共置（舊 survey 已列，機制未查證）。
- Deadline-aware adaptive chunking（2609.07883）、SPEAR（2606.11244）：只看到搜尋片段。
- RaZeR（2501.04052）、TurboSpec（2406.14066）、AdaSpec（2503.05096）、SpectrumKV（2606.08635）、RAPID（2601.12241）、
  2310.18813、PIM-SHERPA 的雙份權重描述：本文件引用的都是搜尋片段或 abs 頁。
- FASER、Disaggregated Quantization 的後段（評估與 related work）：只有模型摘要。

---

## 12. 主要來源

- GOLDYLOC https://arxiv.org/html/2409.02227v1
- WaveTune https://arxiv.org/html/2604.10187
- NanoFlow https://arxiv.org/html/2408.12757
- Tally https://arxiv.org/html/2410.07381v3
- FLARE https://par.nsf.gov/servlets/purl/10146627
- POD-Attention https://arxiv.org/abs/2410.18038
- Bullet https://arxiv.org/html/2504.19516v4
- SubGPU Pipelining https://arxiv.org/html/2611.14904 ・ KerColle https://arxiv.org/abs/2609.22335 ・ GC-MoE https://arxiv.org/abs/2611.04222
- 2611.13762（FA3 tile 不均）https://arxiv.org/html/2611.13762
- C2CServe https://arxiv.org/html/2605.19481 ・ RaZeR https://arxiv.org/abs/2501.04052 ・ Blackwell locality https://arxiv.org/abs/2611.07535
- Sarathi https://arxiv.org/abs/2308.16369
- FASER https://arxiv.org/html/2604.20503 ・ SpecServe/AdaSpec https://arxiv.org/abs/2503.05096 ・ TurboSpec https://arxiv.org/abs/2406.14066 ・ 2310.18813
- Disaggregated Quantization https://arxiv.org/html/2609.26333 ・ DynaCore https://arxiv.org/html/2610.07443 ・ PIM-SHERPA https://arxiv.org/abs/2603.09216
- TRT-LLM MoE as Dense GEMM https://nvidia.github.io/TensorRT-LLM/latest/blogs/tech_blog/blog24_MoE_as_Dense_GEMM.html
- SGDRC https://arxiv.org/abs/2407.13996 ・ 2508.08448 ・ 2501.16909 ・ Die-scaling 2609.24270
- CUDA L2 Cache Control https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/l2-cache-control.html
- PEACE https://www3.cs.stonybrook.edu/~anshul/socc26_peace.pdf ・ RAPID https://arxiv.org/abs/2601.12241 ・ 2501.17752
- TriAxialKV https://arxiv.org/abs/2605.17170 ・ SpectrumKV https://arxiv.org/abs/2606.08635 ・ vLLM FP8 KV blog https://vllm.ai/blog/2026-04-22-fp8-kvcache
- SGLang 原始碼（tag v0.5.19）：
  - `python/sglang/srt/server_args.py`
  - `python/sglang/srt/arg_groups/validation_hook.py`
  - `python/sglang/srt/model_executor/model_runner_components/attention_backend_setup.py`
  - `python/sglang/srt/layers/attention/hybrid_attn_backend.py`
  - `python/sglang/srt/multiplex/{multiplexing_mixin,pdmux_context}.py`
  - `python/sglang/srt/batch_overlap/operations_strategy.py`
  - `python/sglang/srt/layers/deep_gemm_wrapper/entrypoint.py`
  - Triton MoE 設定檔目錄 `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/`
- SGLang PR #43898（移除 pdmux）https://github.com/sgl-project/sglang/pull/43898 ・ PR #37905（Marlin 跨 stream 死鎖）
- FA3 `sm_margin`：https://raw.githubusercontent.com/Dao-AILab/flash-attention/main/hopper/flash_attn_interface.py
- DeepGEMM `set_num_sms`：https://github.com/deepseek-ai/DeepGEMM
