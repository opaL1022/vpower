---
id: 2026-12-01-prefill-cuda-graph-is-common-and-muxwise-explicitly-dismissed-it-so-only-the-concurrent-two-graph-path-and-eagle3-on-same-gpu-pd-are-unseen-while-the-three-traps-and-the-baseline-critique-are-already-documented
problem: vm-final-per-sm-dvfs
kind: research
updated: 2026-12-01
confidence: medium（論文原文是下載 PDF 轉文字後 grep 關鍵字並讀相關段落，不是逐頁通讀；GitHub 原始碼與 issue 是一手；「沒找到」只代表我查的範圍，不代表沒人做）
---

# 報告四個創新點的前例查證：哪些是新的、哪些只是我們踩到已知行為

> 2026-12-01 查證代理（單一代理、無再派工）寫。前置已讀：vPower repo 的 `docs/same-gpu-pd-survey.md`、`public-pd-implementations.md`、`pd/PORT_SPEC.md`、`pd/REPORT.md`，沒有重做已查過的（Nexus／DuetServe／RAPID-Serve 無公開碼、MuxWise 公開版即 SGLang pdmux 等）。
> 查證等級：**[原文]**＝讀到原文相關段落（PDF 轉文字＋關鍵字搜尋＋讀前後文，非逐頁通讀）；**[摘要]**＝只看到摘要或搜尋結果摘錄；**[原始碼]**＝讀 tag 原始碼附 `檔案:行`；**【搜尋沒找到】**＝列查詢字串，**不等於沒人做**。
> 措辭規則：不寫「首創」「沒人做過」。最多寫「在我們查到的範圍內未見」，並列範圍。

## 一表看完

新穎度只評「窄版本」（寬版本多半是低）。

| # | 主張（窄版本） | 最接近前例 | 與前例的差異 | 新穎度 | 建議措辭（保守版） |
|--|--|--|--|--|--|
| 1 | 在同一 process、同一張 GPU、兩個 graph（prefill 與 decode）**同時重播**的卡內分離路徑上，把 prefill 錄成 CUDA graph（錄在 prefill 分區 stream、用私有 pool） | **MuxWise v3（ASPLOS'26）§3.2.2 明講考慮過 prefill piecewise graph 並放棄**；ConfluxServe 在 prefill＋decode 同批的線性層用 piecewise graph、attention 另開 stream 並行（多卡）；SGLang v0.5.19／vLLM 本來就有 prefill graph | 前例不是「P 與 D 各一個 graph 並行重播」：MuxWise／DuetServe／Bullet 的 prefill 都 eager；ConfluxServe 是同一批 token 共用線性層 graph，兩 phase 的 attention 在窄的 eager 區並行 | 窄：**中**；寬（prefill graph 本身）：**低** | 「prefill CUDA graph 在 SGLang／vLLM 已有；我們把它放進卡內分離、與 decode graph 並行重播，並量到 solo TTFT 96.5→44.7 ms。MuxWise 論文曾因 prefill kernel 長而判斷不需要，我們的 30B-MoE 量測（每次 prefill 約 82 ms CPU launch）顯示在這個模型上需要。」 |
| 2 | 卡內分離**加** EAGLE3（separate draft model），draft graph 在 pdmux 路徑可錄、可跑 | **SGLang 兩組未合併、已關閉的 PR（#42414 GLM、#42514 DeepSeek-V4.1）**：pdmux＋單層 NextN／EAGLE，target 保留 per-stream graph、draft eager；PR 自述 GPU 驗證未做。FASER（arXiv 2604.20503）：draft／target 各一個 green context，但不是 P/D 分離 | 前例的 draft 是 eager、model 是 GLM／DeepSeek 的內建 MTP 層，且 GPU 上沒驗證；FASER 重疊的是同一批 decode 內的 draft 與 verify，原文沒有 prefill 分離。我們是 Qwen3-30B-A3B＋外掛 EAGLE3 draft model，draft graph 可用，並在 H200 量到 goodput | 窄：**中** | 「在我們查到的範圍內，未見有已驗證的『卡內分離＋EAGLE3』公開實作；SGLang 上有未合併 PR 做 pdmux＋MTP（draft 走 eager、未在 GPU 驗證）。我們修好 v0.5.19 上 draft graph 的崩潰並量測。注意：量測結果是 PD＋EAGLE3 沒有贏 colocate＋EAGLE3（(a)(b) 的 v1），新穎不等於有利。」 |
| 3 | 兩個 graph 並行時的 3 個陷阱 | (a) NVIDIA CUDA 程式設計指南：graph 節點的 execution context 在建立／capture 時決定，launch stream 不決定 SM 資源。(b) PyTorch CUDA 文件：共用 private pool 的 graph「never be replayed concurrently」。(c) SGLang v0.5.19 `graph_shared_output.py:17` 明寫 logits buffer 由所有 graph runner 共用 | (a)(b) 是**已文件記載的行為**，我們只是踩到。(c) 共用是設計，但原始碼沒有並行的但書，我們也沒找到 issue 記載「並行 prefill 覆蓋 decode 的列」 | (a)(b) **低**；(c) **低到中**（在我們查到的範圍內未見記載） | 「這三項中，(a)(b) 是 NVIDIA／PyTorch 文件已寫明的行為，我們在 pdmux 兩 graph 並行時踩到並修掉；(c) 是 SGLang 共用 logits buffer 的設計在並行下的後果，我們沒找到公開記載。」不要把 (a)(b) 寫成發現。 |
| 4 | 同卡 PD 論文的大倍數有一部分來自 baseline 選 chunked prefill（非 mixed chunk）與絕對 SLO 的選法 | **Agrawal 等（arXiv 2507.09019）**：把 DistServe、LoongServe 對 chunked-prefill baseline「未報告 chunk size 調校」列為 baseline 公平性反模式，並把「不看實際可用的延遲界線」列為另一反模式。TaiChi（arXiv 2508.01989）：同一個系統，SLO 一鬆一緊勝負對調（TTFT 5 s／TPOT 250 ms 時聚合 97% 對分離 42%；TTFT 16 s／TPOT 60 ms 時分離 98% 對聚合 7%） | 前例是對 DistServe 等的一般性批評，沒有針對同卡 PD 論文（MuxWise、Nexus、Bullet…）；「mixed chunk 與 chunked prefill 是不同 baseline」這個區分我們**沒找到**人寫過。我們有自己的量測：對 chunk8192 比 PD 好 8～18 個百分點，對 mixed4096 就變差 | 一般論點：**低**；套在同卡 PD 論文上並量化：**中** | 「baseline 調校與 SLO 選法會左右結論，這點已有評測方法論文指出（Agrawal 等 2025；TaiChi 2025）。我們把它具體做在同卡 PD：同一個系統對 chunk8192 與 mixed4096 兩種 baseline 的差距是 X 個百分點。我們沒有重跑那些論文的 baseline，所以只說『我們的數據顯示 baseline 選擇影響很大』，不說『那些論文的倍數是這樣來的』。」 |

## 1. prefill CUDA graph

### 1.1 已知（主 session 一手查證，這裡不重做）

- SGLang v0.5.19 `server_args.py:1854–1892`：逐 phase graph（prefill 可 full／breakable／tc_piecewise）。我抽查到 `1854`、`1867–1874`、`1880–1894` 的 `--cuda-graph-config`、`--cuda-graph-backend-prefill`、`--cuda-graph-max-bs-prefill` 參數 [原始碼]。
- vLLM `vllm/config/compilation.py:758–774` 預設 FULL_AND_PIECEWISE（主 session 查的，我沒重驗）。
- SGLang 官方部落格〈Advanced CUDA Graph Techniques in SGLang〉（2026-08-17）：「For prefill, Breakable CUDA Graph is now SGLang's default」；全 prefill 擷取仍是實驗性；該文**沒有提到 pdmux、green context 或不同 stream 並行重播** [摘要，WebFetch 摘錄]。

### 1.2 論文怎麼處理 prefill graph（本次新查）

| 系統 | 讀到什麼 | 等級 |
|--|--|--|
| **MuxWise v3**（arXiv 2504.14489v3，ASPLOS'26）§3.2.2 | 「Prefill phase can be optimized through piecewise CUDA graph [40], which splits the prefill phase into multiple layer-wise CUDA graphs. It still incurs ~10 ms launch overhead for Llama-70B on 8 A100 GPUs. Fortunately, prefill phases consists of long-duration kernels, which are typically longer than the launch time.」另寫：單一 graph 優化「feasible only for decode phase」，因 prefill 的 batch size 與 input length 都會變。**它考慮過 prefill graph，結論是不需要**，改用 layer-wise 發射。[40] 是 vLLM CUDA Graphs 設計文件。 | [原文] |
| **DuetServe**（arXiv 2511.04791，ICML'26） | 「Prefill execution, however, cannot be similarly captured because its attention kernels often exhibit dynamic tensor shapes and variable control flows (vLLM, 2025a). Consequently, prefill kernels are launched individually by the CPU」；並說 prefill 的 kernel dispatch 要「tens of milliseconds」。**明確主張 prefill 不能 capture**，與 SGLang／vLLM 現況不符。 | [原文] |
| **Bullet**（arXiv 2504.19516） | 「decode scheduler issue kernels as a single CUDA Graph」，prefill 是「layer-wise prefill kernels」。prefill 不錄 graph。 | [原文] |
| **ConfluxServe**（arXiv 2610.37810） | 「retains CUDA Graph optimization for shared linear operators」；圖 10「Piecewise CUDA-graph integration…Shared linear operators remain graph-captured, while phase-specific attention paths execute concurrently on separate CUDA streams in a narrow eager region」。這是**最接近的反例**：prefill 與 decode 的 token 同批進線性層 graph（piecewise），兩 phase 的 attention 在不同 stream 並行。差異：4～8 卡、線性層共批（一個 graph 處理兩 phase 的 token），不是兩個獨立 graph 並行重播；attention 區是 eager。 | [原文，只讀圖 10 與 5.1 的相關段落] |
| **Nexus**（arXiv 2507.06608，vLLM v1 0.8.1） | 全文搜尋 graph／eager／compile／capture 都**沒有相關段落**。靜默，不能當作「沒用」。 | [原文 grep] |
| **RAPID-Serve**（arXiv 2601.11822，vLLM v1 0.10.2rc3，AMD） | 唯一一句：「As RAPID-Serve makes use of HIP Graphs for reducing the launch overhead of GPU kernels, it is not possible to change the command queue or its associated CU mask once the graph has been launched.」**沒說哪些 phase 被錄**。見 1.3 對 vLLM V1 預設的說明。 | [原文，只有這一句] |
| **semi-PD**（arXiv 2504.19867） | 全文搜尋 graph 無命中。 | [原文 grep] |
| **ExpertPlex**（arXiv 2607.18002） | 強調自家持久 kernel「preserves CUDA Graph compatibility」，並說 green context／MPS「support graph-compatible spatial multiplexing」，但沒有說 prefill 是否錄 graph。 | [原文 grep] |
| **NanoFlow**（2408.12757）、**POD-Attention**（2410.18038） | 全文無 CUDA graph 命中（NanoFlow 只在 tile-graph 的上下文）。非 P/D 分離，與本點無關。 | [原文 grep] |
| AgentServe、Drift v1 | 本次**沒讀**（Drift v1 與 MuxWise 同一篇的舊版，v3 內容已讀）。 | 未查 |

### 1.3 vLLM V1 預設能不能當「prefill 有 graph」的反例

任務書擔心：基於 vLLM V1 的同卡 PD（Nexus、RAPID-Serve）是強反例，因為 V1 預設錄 prefill piecewise graph。我讀了兩個 tag 的預設：

- vLLM `v0.8.1` `vllm/config.py:3590–3591`（V1 分支）：capture 清單是 `[1, 2, 4] + range(8, 513, 8)`，再用 `max_num_batched_tokens` 過濾 [原始碼]。
- vLLM `v0.10.2` `vllm/config/__init__.py:3586–3615` 的說明：`max_graph_size = min(max_num_seqs * 2, 512)`；「If batch size > largest `cudagraph_capture_sizes`, cudagraph will not be used.」[原始碼]。

換句話說，**這兩個版本的預設 graph 只涵蓋 token 數 ≤512 的批次**；一個 2048 或 8192 token 的 prefill chunk 不會走 graph。所以 Nexus（0.8.1）與 RAPID-Serve（0.10.2rc3）就算沿用預設，長 prefill 也不是 graph。但兩篇論文都沒說它們有沒有改這個設定，也沒說兩個 phase 是否各自錄 graph，所以這不是「確認它們沒用」，只是「預設不涵蓋長 prefill」。任務書提到的較新 vLLM 預設（FULL_AND_PIECEWISE）我沒在較新 tag 上驗證容量上限是否放大，**這點待查**。

### 1.4 SGLang 上有沒有人在 pdmux 做過 prefill graph

- 基底版本（讀 tag 原始碼）：
  - `v0.4.10.post2`（論文用的版本）與 `v0.5.3rc0`（`86a32bb5…`）的 `python/sglang/srt/model_executor/` 目錄只有 `cuda_graph_runner.py`（decode）、`cpu_graph_runner.py`、`npu_graph_runner.py`，**沒有 `piecewise_cuda_graph_runner.py`**。該檔在 `v0.5.4` 才首次出現（`v0.5.3`、`v0.5.3.post*` 目錄列表沒有）。
  - MuxWise 公開 fork `ykcombat/sglang` 分支 `slo_config`（唯一 commit `eeac514`「upload configuration」）的 `model_executor/` 同樣只有 `cuda_graph_runner.py`，`model_runner.py` 裡沒有 piecewise／prefill graph 關鍵字；`server_args.py:2745–2751` 的 pdmux 檢查要求 `chunked_prefill_size == -1`。[原始碼]
  - 結論：**論文用的版本與公開 fork 的基底，都沒有 prefill／piecewise graph**。所以 MuxWise 沒用 prefill graph 不只是設計選擇，也是基底沒有。
- 上游 issue／PR：用 `PDMux`、`pdmux`、`PD-Multiplexing`、`split prefill`、`split-prefill`、`split prefill cuda graph`、`layerwise prefill graph`、`pdmux cuda graph` 各查一次（`gh search issues/prs --repo sgl-project/sglang`），**沒有任何關於 pdmux 加 prefill graph 的 issue 或 PR** 【搜尋沒找到】。相關的有：
  - #10692（PoC，2025-09）：「CudaGraphRunner: Record and replay a set of CUDA graphs for each sm partition」——只談 decode。
  - #42411（GLM layerwise prefill）：prefill 是可恢復的逐層 eager 執行，沒提 graph。已關閉未合併。
  - **#43898（已合併 2026-10-30）把整個 pdmux 從 SGLang main 移除**，理由是「few users and no CI coverage」。所以 v0.5.19 是最後有 pdmux 的線。
- 小結：prefill graph 本身不新；**「在 pdmux 的並行路徑上有 prefill graph」在我們查到的範圍內未見**（範圍：上述 8 組 SGLang 查詢、9 篇同卡／相關論文的 graph 關鍵字、兩個 vLLM 預設）。

### 1.5 若被問「別人做過嗎」

> 「prefill 用 CUDA graph 本身不新，SGLang 與 vLLM 都有。同卡 PD 這一支的前例裡，MuxWise 論文討論過並因 prefill kernel 夠長而不採用，DuetServe 寫 prefill 不能 capture，Bullet 也沒錄。ConfluxServe 在多卡上用 piecewise graph 處理共批的線性層。我們沒查到有人在 pdmux 的兩個 graph 並行重播路徑上錄 prefill graph；我們的貢獻是在 30B-MoE 上量到它的效益（solo TTFT 96.5→44.7 ms），並列出並行重播要避開的坑。」

**我們的版本與前例的差異點，也是該小心的地方**：MuxWise 的論證是「prefill kernel 長、launch 時間可忽略」。REPORT 的數字（每次 prefill 約 82 ms CPU）顯示在 30B-MoE（層數多、每層 launch 多）上這不成立；但這個數字是我們的模型與 eager 路徑，不能直接說它們錯，只能說「在我們的模型上」。

## 2. 卡內分離＋EAGLE3

### 2.1 FASER 到底是什麼（arXiv 2604.20503，2026-04，NTU）

[原文，PDF 轉文字後 grep＋讀摘要、§4.3 與第 1 頁]：

- 它是**投機解碼系統**，不是 P/D 分離。摘要：「FASER breaks the verification phase into frontiers, or chunks, to overlap them with the draft phase. This overlap is achieved via fine-grained spatial multiplexing」；§4.3：「Green Contexts bound compute-side interference while allowing both models to progress concurrently」。也就是 draft model 與 target model 在不同 green context 同時跑，重疊的是**同一批 decode 內的 draft 與 verify**。
- 全文 grep `prefill`、`graph`：**prefill 只出現在參考文獻（DistServe、Splitwise 的題目），graph 只出現在 "Green Context" 這個詞**。沒有 P/D 分離，也沒有 CUDA graph 的討論。
- 實作：vLLM（摘要寫「prototype in vLLM」，搜尋摘錄寫 v0.15.1，我沒在原文核對版本）。
- 所以它是「draft／target 各一個 green context」的前例，**不是「P/D 分離＋spec」**。

### 2.2 其他前例

- **SGLang PR #42414**（GLM-5.3-Flash 單層 MTP）與 **#42514**（DeepSeek-V4.1-Flash NextN／EAGLE／DSpark）：作者是外部貢獻者，**皆未合併、2026-11 被關**，屬於 GLM／DeepSeek rollout 系列（#41861、#42515 追蹤頁也關了）。內容 [原文，PR 內文]：
  - #42414：「Keep draft forwards eager while retaining target per-stream decode/verify graphs」；「Target graph replay, GPU multi-rank accuracy, stress and throughput remain unvalidated.」
  - #42514：「eager EAGLE draft execution, target/DSpark per-stream graph paths」；「GPU collective liveness, output parity, speculative acceptance and performance remain unverified.」
  - #42411（第一步）：「Speculative decoding is gated at this stage.」
  - 所以：**有人在 pdmux 上做過 spec，但是 draft 走 eager、模型是內建 MTP 層、PR 自述沒有 GPU 驗證，也沒合併**。這是最強的前例，報告要引。
- **SGLang v0.5.19 原始碼本身拒絕**：`speculative/eagle_draft_cuda_graph_runner.py:141` 寫 `self.enable_pdmux = False`；`speculative/adaptive_spec_params.py:84–88` 回傳「enable_pdmux=True is not supported」。[原始碼，抽查確認 PORT_SPEC 的行號]
- **LMSYS pdmux 部落格**（2025-09-28）「future work」：MTP 類模型「decode multiple tokens simultaneously, requiring adjustments to the scheduling policy」，多 LLM 協作的投機解碼「would call for a different resource-partitioning strategy」。**官方自己列為未做**。[摘要，WebFetch 摘錄]
- 同卡 PD 論文本身：Nexus、MuxWise、Bullet、semi-PD、RAPID-Serve、DuetServe、ConfluxServe、ExpertPlex、NanoFlow、POD 的全文，搜尋 `speculat`／`EAGLE`／`draft`，**除了參考文獻條目外都沒有命中**（Nexus 2 筆與 ConfluxServe 1 筆都在參考文獻）。[原文 grep]
- 網路搜尋 2 次（`speculative decoding combined with intra-GPU prefill-decode multiplexing…`、`"speculative decoding" "prefill-decode disaggregation" single GPU spatial multiplexing…`）、另一次 PD-Multiplexing＋EAGLE3＋draft capture 的延伸搜尋，**沒有找到同時涵蓋這三件事的論文或專案** 【搜尋沒找到】。

### 2.3 我們的版本與差異

| | 前例（SGLang #42414／#42514） | 我們 |
|--|--|--|
| 模型 | GLM／DeepSeek-V4.1，內建 NextN／MTP 單層 | Qwen3-30B-A3B＋外掛 EAGLE3 draft model |
| draft | eager | draft graph 可錄（修了公開 pdmux 錄 draft graph 會當掉的問題） |
| 驗證 | CPU 單元測試，CUDA 被 mock | H200 實測 goodput（REPORT §0） |
| 狀態 | 未合併、已關 | 在 v0.5.19 上可跑 |

### 2.4 建議措辭與答法

- 報告寫：「在我們查到的範圍內（同卡 PD 論文 10 篇全文關鍵字、SGLang issue／PR 搜尋、網路搜尋 3 次），未見已驗證的『卡內分離＋EAGLE3』實作。最接近的是 SGLang 上兩組已關閉、未合併的 pdmux＋MTP PR（draft 走 eager，PR 自述未做 GPU 驗證），以及 FASER（draft／target 各一個 green context，但不是 P/D 分離）。」
- 被問「別人做過嗎」：「有類似的：SGLang 有人嘗試過 pdmux＋MTP，draft 走 eager，沒合併；FASER 用 green context 重疊 draft 與 verify，但沒有 P/D 分離。我們是在 Qwen3-30B 加 EAGLE3 上讓它能跑並量測。」
- **要自己誠實寫的一句**：實測是 PD＋EAGLE3 在 (a)(b) 的 v1 goodput 比 colocate＋EAGLE3 差（−8.5%／−18.3% 對 mixed4096 基準，而 mixed+E3 是 +19.2%／+22.7%），只有 TBT 尾巴與 deadline 類 SLO 贏（REPORT §0）。新穎度跟好處是兩回事。
- 備註：SGLang 已在 2026-10-30 移除 pdmux（#43898），所以「修好」的是 v0.5.19 的行為，不會進上游。

## 3. 三個陷阱：哪些是已知行為

### 3(a) 一般 stream capture 的 graph 在 green context stream 重播，不受 SM 分區限制

- **已被 NVIDIA 文件記載。** CUDA Programming Guide「Green Contexts」頁 [原文，WebFetch 擷取，頁面：`docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/green-contexts.html`]：
  - 「the CUDA stream a CUDA graph is launched on does not determine the SM resources used」，launch stream 「solely used for dependency tracking」。
  - 「The execution context a kernel node … will execute on is set during node creation.」
  - stream capture 時：「the execution context(s) of the stream(s) involved in the capture will determine the execution context(s) of the relevant graph nodes.」
  - 該頁**沒有**專門討論「在一般 stream 錄、到 green stream 放」這個組合，但從以上三句可直接推出（擷取代理自己也這樣標：「inferred」）。
- 上游 pdmux 的做法與此一致：PoC PR #10692「CudaGraphRunner: Record and replay a set of CUDA graphs for each sm partition」（每個分區各錄一份）。PORT_SPEC §1.1 也記載 decode graph 每個 stream group 各一套。
- 建議寫法：「這是 NVIDIA 文件寫明的行為（graph 節點在 capture 時綁定 context），我們在 prefill graph 上踩到。」**不要寫成發現。**

### 3(b) 兩個 graph 共用 graph memory pool、並行重播時 illegal memory access

- **已被 PyTorch 文件記載** [原文，WebFetch 擷取 `docs.pytorch.org/docs/2.15/notes/cuda.html`，只讀到前 100,000 字元]：「It's safe for a set of graphs to share a private pool if you know they'll always be replayed in the same order」與「never be replayed concurrently」；另「replaying one graph can clobber another graph's outputs when they share a pool」。
- NVIDIA 的 CUDA graph 疑難排解頁（`docs.nvidia.com/dl-cuda-graph/troubleshooting/memory-issues.html`）在搜尋摘要中列出「shared pool corruption, replay order mismatch, or parallel replay conflicts」，但我直接開該網址得到 404，**只有搜尋摘要，標 [摘要]，未驗證**。
- SGLang 的設計是**刻意共用**：v0.5.19 `model_executor/runner_utils/pool.py:78–84` `get_or_create_global_graph_memory_pool` 的說明「Return the shared graph memory pool, creating it on first use so later backends reuse the same handle」[原始碼]；官方部落格也寫「One shared memory pool across segments」。這在序列重播下是對的，並行重播就違反 PyTorch 文件的條件。
- 建議寫法：「PyTorch 文件已寫明共用 pool 的 graph 不可並行重播；SGLang 預設全 process 共用單一 pool，pdmux 兩個 graph 並行時違反這個條件，我們改用私有 pool。」
- 相關但不同的已知問題（可當旁證，不是同一件事）：SGLang #37904／#37905（2026-09，已關）——pdmux 下 decode 與 split-prefill 在同層並行，Marlin kernel 共用的 per-layer workspace（當跨 CTA 鎖用）被兩個 stream 同時使用而死鎖，用「依 stream 分開的 workspace」修。PR #37905 也沒合併。所以「兩個 stream 並行時共用的可變 buffer 會出事」在 pdmux 上已有先例。

### 3(c) SGLang 所有 graph runner 共用 logits buffer，prefill 覆蓋 decode 要取樣的列

- 原始碼 [原始碼]：v0.5.19 `model_executor/graph_shared_output.py:17` 的類別說明「`(max_rows, vocab)` logits buffer, shared by every cuda-graph runner」；`:58–69` `get_logits_buffer` 回傳同一塊 buffer 的前 `rows` 列。檔內**沒有任何並行使用的但書**。
- issue：查 `shared logits buffer`（`gh search issues --repo sgl-project/sglang`），只命中 #30549（`--speculative-adaptive` 啟動崩潰：「shared logits buffer sized for active draft_tokens, not max adaptive candidate」），與並行覆蓋無關。**沒找到有人記載「並行 prefill graph 覆蓋 decode 的 logits 列」** 【搜尋沒找到：1 個查詢，結果 1 筆不相關】。
- 建議寫法：「SGLang 為省記憶體讓所有 graph runner 共用 logits buffer（設計如此）；在 prefill 與 decode 並行時，這會讓 prefill 把 logit 寫進 decode 要取樣的列。我們在公開資料裡沒找到這點的記載。」

### 3 的答法

> 「(a)(b) 是 NVIDIA 與 PyTorch 文件已寫的行為，我們只是在兩個 graph 並行時踩到，貢獻在於列出並修掉；(c) 是 SGLang 共用 buffer 的設計，在我們查到的範圍內沒看到並行情境的記載。vLLM 上也有人在問『multi stream 各 stream 錄 graph』（issue #30211，沒有結論，已因無活動關閉），可見這個問題不特別。」

## 4. baseline 與 SLO 選法的方法論批評

### 4.1 找到的前例

| 來源 | 內容 | 等級 |
|--|--|--|
| **Agrawal 等，《On Evaluating Performance of LLM Inference Systems》**（arXiv 2507.09019，2025-07；作者含 Sarathi-Serve 的人） | 在「Baseline Fairness」一節：「comparisons against DeepSpeed-MII's chunked prefill in DistServe (Zhong et al., 2024) and LoongServe (Wu et al., 2024a) did not report tuning the critical chunk size parameter for the baseline according to the workload, despite prior work showing its significant impact」，稱之為 critical fairness anti-pattern；對 DistServe 逐項打 ×：三套不同程式碼、chunk size 沒記載。另一反模式「Ignoring Practical Latency Bounds」：只報相對或正規化延遲、不放在實際可用的絕對延遲界線內；也批評 DistServe 之外的一些系統用過鬆的 SLO。 | [原文，§3.1、附錄 A 的 DistServe 條目] |
| **TaiChi**（arXiv 2508.01989，CUHK／Huawei Cloud） | §2：寬 TTFT（16 s）＋緊 TPOT（60 ms）時分離 98%、聚合 7%；緊 TTFT（5 s）＋寬 TPOT（250 ms）時聚合 97%、分離 42%。「both … excel only when one SLO metric is strictly constrained while the other is relaxed」。同一系統的勝負由 SLO 組合決定。 | [原文，§2 段落] |
| **Wang 等，《Revisiting SLOs and System Level Metrics in LLM Serving》**（arXiv 2410.14257） | 指出 TBT SLO 可被「手動延遲 token」操縱；專節討論 chunked prefill 如何被 TBT 指標「misleading」，並提出用調度與輸出延遲模仿 chunked prefill 的效果（「decode pre-pone」）。對 goodput 提出 smooth goodput。 | [原文，§3–4 相關段落] |
| **Li 等，《Revisiting Disaggregated LLM Serving for Performance and Energy》**（arXiv 2601.08833） | 指出 DistServe 的分離用 ≥2 卡、colocated baseline 只用 1 卡，改加 2 卡 colocated baseline 公平比較。這是**資源公平**，不是 chunk 或 SLO。 | [原文，段落] |
| Sarathi-Serve 與 DistServe 的方法論爭議本身 | Sarathi-Serve（arXiv 2403.02310）把 DistServe、Splitwise 歸為同一類「分離」並以 chunked prefill 反駁；全文 grep `DistServe`，只在分類註腳與引用處出現，**沒有針對 DistServe baseline 設定的專門批評**。 | [原文 grep] |
| LMSYS pdmux 部落格（2025-09-28） | 本身的設定：ITL SLO 60 ms、**不設 TTFT SLO**；chunked-prefill baseline 為了達 ITL 要把 chunk 降到 1024 以下；trace 實驗 chunk 512；「The article does not mention a 'mixed chunk' baseline」（擷取代理語）。**這是被評論的對象之一，不是評論者。** | [摘要，WebFetch 擷取] |

### 4.2 沒找到的

- 「**mixed chunk（SGLang `--enable-mixed-chunk`）與 chunked prefill 是不同 baseline，後者在同卡 PD 論文裡被選為 baseline**」這個區分：用 `SGLang "enable-mixed-chunk" chunked prefill baseline comparison PD multiplexing goodput mixed chunk vs chunked prefill` 查 1 次，結果只有 MuxWise、LMSYS 部落格本身，沒有人評論 baseline 選擇 【搜尋沒找到】。
- 專門針對同卡 PD 論文（MuxWise、Nexus、Bullet、DuetServe…）的 baseline 批評：用 `disaggregated serving benchmark unfair baselines chunk size tuned…`、`revisiting SLO and goodput…` 各查 1 次 【搜尋沒找到】。
- 另一個與我們內部文件一致的觀察：前置調查（`same-gpu-pd-eval-settings.md`）已記「Drift v1 的 TTFT 目標只套用在自己身上」，這是論文自述，不是外部批評。

### 4.3 我們的證據與推論界線

- 我們的數字（REPORT §10，同節點、每點 1,000 個 request）：pd_prio_go 相對 chunk8192 是 (a) −9.5%、(b) −3.6%、(c) +21.3%；相對 mixed4096 是 (a) −17.5%、(b) −16.9%、(c) +2.2%。**換 baseline 就改變 8～19 個百分點，(c) 從 +21% 降到 +2%**。另外 REPORT §0 顯示換 SLO 家族勝負會反轉（v1 vs joint／Sarathi／deadline）。
- 這支持「**baseline 與 SLO 選法會大幅左右結論**」。但「**那些論文的大倍數有一部分來自這兩點**」是推論：我們沒有在它們的設定下重跑，MuxWise 對 chunked prefill 的 2.6×～5.98× 與 Nexus 的 2.2× 等數字是它們自己的。
- 還要注意 REPORT §0 裡的「+317%（門檻效應）」與 §10 的比較是同一批資料的不同切法；報告引用時要連同「門檻效應」一起寫。

### 4.4 建議措辭與答法

- 報告：「baseline 調校與 SLO 選法會左右結論，這點已有評測方法論文獻指出（Agrawal 等 2025 對 DistServe／LoongServe 的 chunk size 未調校；TaiChi 展示 SLO 一鬆一緊勝負對調）。我們在同一個系統上量化了這個影響：對 chunk8192 與 mixed4096 的差距 8～19 個百分點。我們沒有重跑同卡 PD 論文的 baseline，因此不主張那些論文的倍數有多少來自這兩點。」
- 被問「別人說過嗎」：「一般性的說過，主要是 Agrawal 等人（2025）。把 mixed chunk 與 chunked prefill 分開、並套在同卡 PD 論文上，我們沒查到。」

## 5. 查不到或沒做完的項目

1. **Nexus、DuetServe 的 decode／prefill graph 之外的細節**、RAPID-Serve 哪些 phase 被錄 graph：原文沒寫，無公開碼（前置調查已確認），無法驗證。
2. **vLLM 較新版本（任務書提的 FULL_AND_PIECEWISE）的 capture 上限**：我只驗了 v0.8.1 與 v0.10.2 的預設（≤512 token）；較新版本沒驗。
3. **AgentServe**、Drift v1：沒讀全文。
4. **NVIDIA graph 疑難排解頁**：直接開網址 404，僅有搜尋摘要。
5. **PyTorch 文件**只讀到前 100,000 字元（總長約 164,700）；與 pool 共用相關的段落都在前段。
6. **FASER**：讀的是 arXiv v1 的 PDF 轉文字（含摘要、§4.3、圖表說明與關鍵字搜尋），不是逐頁通讀；vLLM 版本「v0.15.1」只來自搜尋摘錄。
7. **SGLang 以外的專案**（TensorRT-LLM、lmdeploy、Dynamo 等）有沒有同卡 PD＋graph＋spec：前置調查已盤點 50 套，我沒有逐一重查。
8. 搜尋引擎（WebSearch）回傳的摘要有時是模型生成的摘述；我只在有開原文或 `gh` 查到一手資料時才下結論，其餘標 [摘要]。

## 6. 來源清單

論文（arXiv）：2504.14489v3（MuxWise）、2511.04791（DuetServe）、2504.19516（Bullet）、2507.06608（Nexus）、2504.19867（semi-PD）、2601.11822（RAPID-Serve）、2610.37810（ConfluxServe）、2607.18002（ExpertPlex）、2604.20503（FASER）、2408.12757（NanoFlow）、2410.18038（POD-Attention）、2507.09019（Agrawal 等評測方法）、2508.01989（TaiChi）、2410.14257（SLO 與 SLM）、2601.08833（分離式服務的 colocated baseline）、2403.02310（Sarathi-Serve）。

文件：NVIDIA CUDA Programming Guide「Green Contexts」；PyTorch 2.15 `notes/cuda.html`「CUDA Graphs」；LMSYS 部落格 `2025-09-28-pdmux`、`2026-08-17-advanced-cuda-graph`。

原始碼與 issue（repo＋tag／編號）：`sgl-project/sglang` tag `v0.4.10.post2`、`v0.5.3rc0`（`86a32bb5`）、`v0.5.4`、`v0.5.19`（`server_args.py`、`speculative/eagle_draft_cuda_graph_runner.py`、`speculative/adaptive_spec_params.py`、`model_executor/graph_shared_output.py`、`model_executor/runner_utils/pool.py`）；`ykcombat/sglang` 分支 `slo_config`（`eeac514`）；`vllm-project/vllm` tag `v0.8.1`（`vllm/config.py`）、`v0.10.2`（`vllm/config/__init__.py`）；SGLang issue／PR #10692、#10813、#29958、#30549、#37904、#37905、#41861、#42411、#42414、#42514、#42515、#43898；vLLM issue #30211。
