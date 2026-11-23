# 同卡 PD 分離論文的計分方式與實驗設定（逐篇原文核對）

- 日期：2026-11-23。只讀論文原文與公開程式碼，沒有上叢集、沒有跑實驗。
- 方法：用 WebFetch 讀 arXiv HTML 最新版全文，評估章節以 offset 分段逐字讀取；兩個 repo 用 `git clone --depth 1` 讀原始碼（main 分支，semi-PD 另看了其他分支）。
- 限制：**圖表內的數字讀不到**（HTML 裡的圖是點陣圖），只記錄正文與表格裡的文字。「未讀到」代表正文與表格都沒寫，不代表論文沒做。
- 對照 `same-gpu-pd-survey.md`：發現的更正列在第 11 節。

讀的版本：

| 論文 | 版本（最新） | URL |
|---|---|---|
| semi-PD | v1（2025-04-28，唯一版本） | https://arxiv.org/html/2504.19867v1 |
| MuxWise（前名 Drift） | v3（2026-02-07） | https://arxiv.org/html/2504.14489v3 |
| Bullet | v4（2025-09-26） | https://arxiv.org/html/2504.19516v4 |
| DuetServe | v2（2026-05-30） | https://arxiv.org/html/2511.04791v2 |
| Nexus | v5（2025-08-07） | https://arxiv.org/html/2507.06608v5 |
| RAPID-Serve | v1（2026-01-16，唯一版本） | https://arxiv.org/html/2601.11822v1 |
| DistServe（OSDI'24） | v3（2024-06-06） | https://arxiv.org/html/2401.09670v3 |
| Sarathi-Serve（OSDI'24） | v3（2024-06-17） | https://arxiv.org/html/2403.02310v3 |

> 沒讀的部分：DistServe 的 §6.5 與附錄（含 99% attainment 的附錄 C）；DuetServe 的附錄 A、B 只有部分逐字讀到（標「摘要」的數字未逐字核對）；OSDI 定稿版和 arXiv 版的差異沒有比對。

---

## 1. semi-PD（arXiv 2504.19867v1）

### 1.1 SLO
- TPOT 的定義（§2.2.1）："the average duration to generate the subsequent tokens (except for the first one) of a request"；另寫 "In this work, we use the TPOT metric."，也就是**每個 request 的平均 TPOT**，不用逐 token 的 TBT。
- 門檻怎麼訂（§7.1.5 "SLOs"）："We use the approximates of 7.5× and 10× of the single request latency as the tight and loose SLOs, respectively."，也就是**單一 request 單獨跑時延遲的 7.5 倍（tight）與 10 倍（loose）**。
- Table 2 "SLO settings in evaluation (TTFT/TPOT)"：

| 模型 | ShareGPT tight | ShareGPT loose | LongBench tight | LongBench loose |
|---|---|---|---|---|
| Llama3-8B | 0.3 s / 0.15 s | 0.4 s / 0.2 s | 2.25 s / 0.13 s | 3.0 s / 0.18 s |
| Llama3-70B | 0.85 s / 0.3 s | 1.1 s / 0.4 s | 6.0 s / 0.3 s | 8.0 s / 0.4 s |

- DeepSeek 系列與 MATH-500 的 SLO 值：未讀到（DeepSeek 的結果只報平均 E2E 延遲）。
- 分位數：§7.2.1 寫 "we choose to use the P90 latency as the major metric"，但正文沒有說 SLO attainment 是逐 request 判定，還是用 P90 判定。
- SLO attainment 的公式：未讀到。Algorithm 1 有一個輸入參數 "pSLO: satisfied percentage defined in SLOs"，值沒給。標題列的條件是 "staying within latency constraints for > 90% of requests"（§1）。
- goodput：正文沒有定義（這個詞只出現在 DistServe 的參考文獻標題）。實際的指標是「attainment >90% 時能撐住的 request rate」（§7.2.2），單位 req/s，**per GPU**（§7："all request rates are per GPU in this section"）。

### 1.2 工作負載
- 模型（§7.1.2）："All parameters used for experiments are in FP16 precision"，包含 Llama3-8B、Llama3-70B、Llama3.1-405B。DeepSeek-V3 "deployed on Server C with TP=8 and FP8 precision"。DeepSeek-V2-Lite 跑在 "a single A100/A800 80GB GPU"，精度未讀到。
- GPU（§7.1.1）：Server A 是 8×A100-80GB SXM4；Server B 是 4 節點 × 8×A100-40GB；Server C 是 **8×H200-141GB SXM5**（跑 DeepSeek-V3）；Server D 是 8×A800-80GB。Llama3-8B 用 TP=1，Llama3-70B 用 TP=4。
- 資料集（§7.1.3）：ShareGPT、LongBench、MATH-500。叢集實驗用的 workload 是 "95% ... ShareGPT ... and 5% irregular requests owning long input length (∼4k compared to ShareGPT's 251 on average)"。長度分布表：未讀到（只有 ShareGPT 平均輸入 251）。
- 到達過程（§7.1.3）："generate request arrival times using the Poisson distribution"。rate 掃描範圍只在圖裡；正文提到 Llama3-8B ShareGPT "exceeds 16 request/s"（§7.2.1）。
- repo 的評估腳本（`evaluation/benchmark_deepseek_v2_lite_*.sh`）：用 `sglang.bench_serving --dataset-name sharegpt --num-prompt 1000 --request-rate 5 --request-rate-extent 10`。這兩個是 fork 裡新增的參數，語意沒有在 README 說明。

### 1.3 Baseline（§7.1.4）
- vLLM **v0.6.0**："vLLM-D"（預設）和 "vLLM-S"（SplitFuse）；"max_batch_size=512 for both ... and use chunk_size=1024 for vLLM-S"。
- SGLang **v0.4.4**：DeepSeek 模型的 baseline。
- DistServe：版本未讀到；"max_batch_size is set to 512"；用 1P1D，所以 "the occupied GPU number is doubled"。
- Dynamo **v0.1.1**（vLLM backend）：叢集實驗用 2P6D，semi-PD 這邊是 1P3D4S。
- CUDA graph：未讀到。overlap：semi-PD 自己 "incorporate the CPU-GPU overlap scheduling following SGLang"（§6）。semi-PD 自己的 chunk size：未讀到。

### 1.4 主要數字
- "1.55×, 1.72×, 1.62×, 1.11× higher request rate over vLLM-S, vLLM-D, DistServe, semi-PD (100, 100) ... while maintaining the SLO attainment larger than 90%"（§7.2.2，Llama 系列）。這是**平均值**；正文沒有說用的是 tight 還是 loose SLO。
- "1.27-2.40× and 1.49-2.58× speedups in the average end-to-end latency per request"，分別對應 DeepSeek-V2-Lite 與 DeepSeek-V3（§7.2.1）。這是平均 E2E 延遲，不是 goodput。

## 2. MuxWise（arXiv 2504.14489v3，ASPLOS'26）

### 2.1 SLO（§4.1 "Metrics"）
- "We set the TBT SLO target to 50ms for Llama3-8B and 100ms for Llama3-70B, following prior works"，引用的是 Sarathi-Serve 與 Mooncake。門檻是**固定毫秒值**，不是相對值。
- 用 TBT 不用 TPOT 的理由："TPOT is an average metric that may mask the poor performance of some tokens ... we choose TBT over TPOT for a stricter SLO metric"。
- 分位數："we use tail latency (e.g., P99) to assess SLO attainment"；§4.2.3 寫 "Under the constraint of meeting the 99%-ile SLO guarantees"。也就是**全部 token 間隔的 P99 TBT ≤ 門檻**。
- TTFT：**評估時沒有 TTFT 門檻**，只報 P99 TTFT。§1 的 "TTFT under 500 ms ... TBT under 100 ms" 只是舉例。
- Qwen3-235B 的 SLO：未讀到。
- goodput：正文沒有給公式。實際用的是「P99 TBT 達標下的 peak throughput」；Table 5 的 goodput 單位是 "Token/s"；摘要寫 "peak throughput under SLO guarantees"。

### 2.2 工作負載
- 模型：Llama-8B、Llama-70B、Qwen3-235B（"with 22B activated"）。**精度未讀到**。
- 硬體（§4.1 "Testbed"）：8×A100-80GB、8×H100-SXM5-80GB、8×H200-SXM5-141GB。Qwen-235B 跑在 H200（§4.2.4）。軟體是 PyTorch 2.6.0、SGLang **0.4.10post2**、driver 570.124.06、CUDA 12.8。
- 資料集（Table 1，min/mean/max tokens）：

| 資料集 | 輸入 | 輸出 |
|---|---|---|
| ShareGPT | 4 / 226 / 1024 | 4 / 195 / 1838 |
| LooGLE | 3380 / 30k / 81k | 2 / 15 / 326 |
| OpenThoughts | 311 / 709 / 4633 | 684 / 8374 / 32k |
| Conversation（Mooncake） | 891 / 7538 / 123k | 1 / 342 / 2000 |
| Tool&agent（Mooncake） | 891 / 8596 / 123k | 1 / 182 / 2000 |

- 到達過程：真實 trace 保留原本的 bursty 時間戳（"up to 13× spike within 1min"，§4.2.1）；§4.2.3 把 Tool&Agent 的時間戳換成 "a Poisson process at varying rates"；§4.3 是 Poisson 漸增。rate 值只在圖裡。

### 2.3 Baseline（§4.1 "Baselines"）
- chunked-prefill（SGLang）："It is offline tuned under specific TBT targets for each model"。具體 chunk 值：未讀到；§4.2.1 寫 "the token budget has to be reduced to 256 to meet TBT SLO targets"。NanoFlow 用 "the same token budget as chunked-prefill"。
- 除了 SGLang 0.4.10post2，其他 baseline 的版本都未讀到。
- SGLang-PD："The P:D ratio is 1:1, with tensor parallelism set to 4 for each instance"（推測共 8 卡）。MuxWise 自己 "fix the tensor parallelism degree to 8"。LoongServe 的設定是 SP2×TP4（70B）、SP4×TP2（8B）。
- **DistServe 沒有比**，理由是 "does not support KV-cache sharing across requests"。**vLLM 也沒有當 baseline**。
- baseline 的 CUDA graph／overlap 設定：未讀到。

### 2.4 主要數字
- 摘要的 "2.20x (up to 3.06x)" 是**對多個 baseline 平均**；正文沒有逐一列出平均的組成。
- §4.2.3（Tool&Agent，Poisson，P99 TBT）：
  - Llama-8B（50 ms）：分別是 chunked-prefill、NanoFlow、LoongServe、SGLang-PD 的 2.6×、5.2×、2.0×、1.3×。
  - Llama-70B（100 ms）：分別是 chunked-prefill、LoongServe、SGLang-PD 的 3.06×、2.62×、1.62×；NanoFlow "never meets the SLO"。**3.06× 就出自這裡。**
- §4.3.1：Llama-8B **單張 A100**、ShareGPT，對 chunked-prefill 的 goodput 是 **1.2×**。這是唯一明確的單卡數字。
- 切分機制（§3.2.1、§3.3.2）：GreenContext，"granularity of 16 SMs"。程式碼：Zenodo https://zenodo.org/records/18062118 、https://github.com/ykcombat/sglang （branch `slo_config`）。

## 3. Bullet（arXiv 2504.19516v4，ASPLOS'26）

### 3.1 SLO（§4.1）
- Table 4 "Workload latency requirements"：

| | ShareGPT | Azure-Code | arXiv-Sum |
|---|---|---|---|
| norm. TTFT | 3.0 ms | 1.5 ms | 1.5 ms |
| TPOT | 150 ms | 200 ms | 175 ms |

- 門檻**依資料集而定、不依模型**，論文說 "aligned with previous works"，沒有推導過程。
- 判定規則："prefill and decode latency satisfying both the constraints listed in Table 4"，**兩項都要過**。
- "norm. TTFT" 的定義論文沒寫。**repo 程式碼**（`python/sglang/srt/bullet/observability.py`）的算法是 `ttft_norm = ttft(ms，含排隊) / input_len`，也就是**每個輸入 token 的 TTFT 毫秒數**；TPOT 是 `decode_duration / (output_len - 1)`，也就是**每個 request 的平均值**。這兩點是讀程式碼推得，論文沒有明寫。
- SLO attainment 的公式：未讀到；"P90 SLO attainment" 只出現在 Figure 14(d) 的標籤。goodput：只出現在 Figure 19 的圖說，沒有定義。

### 3.2 工作負載
- 模型："dense model Llama3.1-8B/70B" 和 "MoE model Qwen3-235B-A22B-FP8"。Llama 的精度未讀到。
- 硬體（Table 3）：8×A100-80GB、8×H100、8×H20，"CUDA 12.4"。單卡實驗用哪種 GPU：未讀到。"All multi-GPU setups use tensor parallelism"，TP 度數未讀到。
- 資料集：ShareGPT、Azure-Code（"production code completion trace released by Azure"）、arXiv-Summary。長度分布只在 Figure 13 的 CDF 裡，正文未讀到。
- 到達過程："request arrivals follow a Poisson process"。正文提到的 rate：20 req/s（ShareGPT，Llama3.1-8B）、5.0 req/s（Azure-Code）、3.0 與 0.5 req/s（70B，8×A100）、4.0 req/s（Qwen3-235B）。

### 3.3 Baseline（§4.1 "Evaluated Schemes"）
- "vLLM v0.8.5 (1024-chunk), SGLang v0.4.6 (1024/2048-chunk), and Nanoflow (1024-chunk)"；70B 多卡實驗時 "vLLM and SGLang using a chunk size of 2048"（§4.2.3）。
- 沒有跨卡 PD baseline（DistServe 只出現在 related work）。baseline 的 CUDA graph／overlap 設定：未讀到。

### 3.4 主要數字
- 摘要的 "1.26x average throughput gains (up to 1.55x)" 沒有附模型、資料集或 rate。
- §4.2.1 單卡："1.09× average and up to 1.20× higher throughput compared to SGLang-1024"，跨三個 workload；模型與 GPU 未寫明。**這組數字和摘要對不上，論文也沒有解釋。**
- §4.2.2："mean TTFT of 0.16s and P90 ... 0.31s, which is 54.9× and 78.5× better to SGLang-1024"，資料集與 rate 未寫；SLO compliance 是 SGLang-1024 的 1.49×。
- §4.2.3 的 70B 數字用的是 "mean normalized generation latency"（ms/token），**和 Table 4 的 TPOT 不是同一個指標**。

## 4. DuetServe（arXiv 2511.04791v2，ICML'26）

- **SLO：沒有定義**。沒有 TTFT 門檻、沒有 attainment、沒有 goodput。Algorithm 1 用到的 τ_TBT 只寫成 "the predefined TBT latency bound"，值沒給。§3 引用 Sarathi 的 "a typical 100 ms TBT SLO"。
- 指標（§5.1）："mean TTFT, mean TBT, and output request throughput"；"Throughput is defined as the total number of completed requests divided by the end-to-end serving duration"（req/s）。
- 模型與硬體："Qwen3-8B (TP = 1) and Qwen3-14B (TP = 2)"，跑在 **2×H100-80GB NVLink**，driver 580.95.05、**CUDA 13.0**、PyTorch 2.8.0。精度未讀到。附錄 B（摘要，未逐字讀）另有 Qwen3-32B TP8、8×H100。
- trace（Table 1，平均值）：Azure-Code 19366 筆、ISL 2047、OSL 28；Azure-Conv 8819 筆、ISL 1155、OSL 211；Mooncake 取樣 1000 筆、ISL 12035、OSL 343。到達過程是 Poisson。
- baseline：vLLM v0.10.1（"default chunked prefill scheduler with a token budget of 8192 on H100"）、SGLang-Default v0.5.0、SGLang-Chunked（`enable-mixed-chunk`，budget 8192）、Dynamo v0.5.1（vLLM backend，**1P1D 用 2 張 GPU**，NIXL）。共同設定是 "maximum batch size of 1024, a GPU memory utilization ratio of 0.9, and FlashAttention-3"。baseline 的 CUDA graph 設定：未讀到。
- 主要數字：
  - Azure-Code、Qwen3-8B、QPS=16："13.57 req/s ... 1.1× higher throughput than SGLang-Default (12.43 req/s)"，TBT "below 150 ms"。
  - Mooncake、QPS=5：DuetServe 2.72 req/s，vLLM 2.14 req/s，即摘要的 "up to 1.3×"。
- 切分機制：libsmctrl，TPC 粒度（"Each TPC contains two SMs"）；從頭寫約 3,000 行 Python。程式碼連結：未讀到。

## 5. Nexus（arXiv 2507.06608v5）

- **SLO：沒有定義**，也沒有 goodput 和 attainment。§6.1 "Metrics" 報的是 "the mean and 95th percentile of three latency metrics: TTFT, TBT, and Normalized Latency"；"Normalized Latency is defined as the end-to-end latency divided by the number of output tokens"。
- throughput（§6.2.1）："the highest arrival rate that each system can handle without violating token latency constraints"，但**門檻值沒給**。
- 模型與硬體："Qwen2.5–3B and LLaMA3.1–8B for single-GPU experiments, and Qwen2.5–14B for dual-GPU"，GPU 是 **NVIDIA L20 48GB**，driver 570.124.04、CUDA 12.8。精度未讀到。
- 資料集（Table 1，mean/P50/P95/P99）：
  - Long Data Collections：輸入 5905/5461/9292/9817，輸出 180/159/339/454。
  - ArXiv Summarization：輸入 3832/3575/6460/6894，輸出 200/181/357/443。
  - ShareGPT：輸入 496/432/970/1367，輸出 97/37/383/474。
  - Mixed = 60% ShareGPT + 40% Long Data Collections。
  - 到達過程是 Poisson；rate 只在圖裡。
- baseline：vLLM v0.8.1、SGLang v0.4.4.post1（commit 3c09548）、FastServe（在 vLLM 上重做）、vLLM-P/D v0.8.5（LMCache，1P+1D 分在兩張卡）。chunk size：未讀到（只寫 "the same tensor parallelism, chunked prefill, and scheduling budget"）。
- 主要數字：
  - "2.2×" 出自**雙卡** Qwen2.5-14B Mixed（§6.2.2），rate 與 SLO 沒寫。
  - 單卡是 "1.5–1.8×"（Long Data／Arxiv，Qwen2.5-3B）與 "1.9×"（Mixed，LLaMA3.1-8B）。
  - 摘要的 "2.5× lower TBT" 在 §6 正文找不到；正文是 1.24–1.48×（單卡）、1.5–2×（雙卡）。
- 切分機制：Green Context（§5；但 §3 的動機實驗用 MPS），粒度 1%；以 vLLM v1-0.8.1 為基礎。程式碼連結：未讀到。

## 6. RAPID-Serve（arXiv 2601.11822v1，AMD）

- goodput（§5.2）："maximum request rate that can be served adhering to the SLO attainment goal"，引用 DistServe。
- 判定規則："A request is considered successful if it satisfies both latency constraints"。
  - ITL："its ITL must not exceed the SLO (100 ms for LlaMA-3.1 70B, 50ms for Mixtral 8x7B)"。
  - TTFT 依輸入長度而定："0–1000 tokens must complete within 1 second, those with 1000–2000 tokens within 2 seconds, and proportionally thereafter"，即約 **1 s／1k 輸入 token**。
  - ITL 取 request 平均、逐 token 判定、還是取分位數：未讀到。
  - attainment 目標百分比：未讀到。文中出現 "p95 goodput" 與 Figure 10 "ITL p95 goodput"，但沒有定義。
- 硬體與模型："8 AMD Instinct MI300X GPUs with ROCm 6.4"；LLaMA-3(.1) 70B（版本前後寫法不一）、Mixtral 8×7B。精度未讀到。
- 資料集：LMSYS（平均 prompt 2000）、arXiv（平均 8K）、LooGLE summarization（平均 20K）；LMSYS 與 arXiv 依 prompt 長度分層抽樣 10K 筆。輸出長度分布與到達過程：**未讀到**。
- baseline：vLLM v0.10.2（hybrid／chunked，三種 chunk，只寫出 512）；跨卡 PD 用 vLLM v1，"prefill and decode instances have tensor parallelism of 4 (4 GPUs each)"；Mixtral 不支援跨卡 PD，所以沒跑。
- 主要數字：
  - 摘要寫 "up to 4.1x (average 1.7x) unconstrained throughput"、"32x ... (average 4.9x) ... under SLO constraints"。
  - §5.2 把 32× 限定在 "where the baseline goodput is not negligible"，模型與資料集沒寫。
  - 對跨卡 PD 的 goodput 最高 13.7×（平均 4.7×）。
  - §5.3 也承認 "Disaggregation has on average 2x lower p95 ITL than RAPID-Serve"。

## 7. DistServe（arXiv 2401.09670v3，OSDI'24）：goodput 這個詞的原始定義

- §1 的定義："per-GPU goodput, defined as the maximum request rate that can be served adhering to the SLO attainment goal (say, 90%) for each GPU provisioned"。SLO attainment 是 "the proportion of requests that meet the SLOs"。
- TPOT 的定義（§1）："the average time taken to generate a token for each request (except for the first token)"，即**每個 request 的平均值**。
- attainment 目標：§6.1 "particularly interested in an SLO attainment of 90%"；附錄 C 有 99%（未讀）。
- Table 1（FP16）：

| 應用 | 模型 | 資料集 | TTFT SLO | TPOT SLO |
|---|---|---|---|---|
| Chatbot | OPT-13B | ShareGPT | 250 ms | 100 ms |
| Chatbot | OPT-66B | ShareGPT | 2500 ms | 150 ms |
| Chatbot | OPT-175B | ShareGPT | 4000 ms | 200 ms |
| Code completion | OPT-66B | HumanEval | 125 ms | 200 ms |
| Summarization | OPT-66B | LongBench | 15000 ms | 150 ms |

- 門檻怎麼訂："set the SLOs empirically based on their service target"，沒有用倍數規則。
- SLO Scale（§6.2）："linearly scale the two latency requirements in Table 1 simultaneously"：rate 固定，把 scale 縮小來測能撐多嚴的 SLO。
- 實驗設定：4 節點 × 8×A100-80GB；Poisson 到達；rate 用 per-GPU req/s。baseline 是 vLLM（版本未讀到）與 DeepSpeed-MII（chunked prefill，budget 值未讀到）。
- "7.4×" 是 ShareGPT 對 DeepSpeed-MII 的 rate 比（範圍 1.6–7.4× 的上界）；"12.6×" 是 OPT-66B LongBench 對 vLLM 的 **SLO 嚴格度比**，不是 rate 比。

## 8. Sarathi-Serve（arXiv 2403.02310v3，OSDI'24）：P99 TBT／capacity 這一派的原始定義

- TBT（§2.4）："measures the interval between the generation of consecutive output tokens of a request"。
- 只看 TBT 的 SLO（§5.1）："define the SLO on P99 TBT to be equal to 5× and 25× the execution time of a decode iteration for a request (with prefill length of 4k and 32 batch size)"，參考情境是 "without any prefill interference"，分 strict 與 relaxed 兩組。
- Table 3（P99 TBT，strict／relaxed）：Mistral-7B 0.1 / 0.5 s；Yi-34B 0.2 / 1 s；LLaMA2-70B 1 / 5 s；Falcon-180B 1 / 5 s。
- **TTFT 沒有 SLO**，只報中位數。
- capacity（§2.4、§5.1）："the maximum request load (queries-per-second) a system can sustain while meeting certain latency targets"，再加上排隊不能爆掉的條件："we use a limit of 2 seconds on median scheduling delay"。
- 資料集（Table 2，prompt median/P90、output median/P90）：openchat_sharegpt4 是 1730/5696、415/834；arxiv_summarization 是 7059/12985、208/371。兩者分別濾掉總長 >8192 與 >16384 的 request。到達過程是 Poisson。
- 硬體：Mistral-7B 1×A100-80GB；Yi-34B 2×A100（TP2）；LLaMA2-70B 8×A40（TP4-PP2）；Falcon-180B 2 節點 × 4×A100。精度未讀到。
- token budget："2048 and 512 for all models under the relaxed and strict settings ... except for the LLaMA2-70B relaxed configuration where we use token budget of 1536"。
- 數字對應：
  - 摘要的 "2.6×"（Mistral-7B）在 §5 正文找不到；最接近的是 §5.2 "3.5× higher capacity compared to vLLM under strict SLO (100ms, Mistral-7B) using a small token budget of 512"。
  - 摘要的 "5.6×"（Falcon-180B）在 §5 正文也找不到；正文是 4.3× 與 3.6×。

---

## 9. 開源 repo：semi-PD

- repo：https://github.com/infinigence/Semi-PD （main 分支 commit `2565f9f`，2025-12-25）。**論文正文沒有附這個連結**，是 repo 的 README 引用論文。
- 基底：`python/sglang/version.py` 是 `__version__ = "0.4.4.post1"`；依賴 `torch==2.5.1`、`flashinfer_python==0.2.3`、`sgl-kernel==0.0.5`；建議的 docker 是 `lmsysorg/sglang:v0.4.4.post1-cu124`。
- 切 SM 的方式：**MPS 的 `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE`**。`python/sglang/srt/entrypoints/engine.py` 啟動 D 與 P 兩個 scheduler process 之前各設一次這個環境變數。
  - 比例來自 `python/sglang/semi_pd/utils.py`：`SEMI_PD_PREFILL_SM_PERCENTILE`（預設 80）與 `SEMI_PD_DECODE_SM_PERCENTILE`（預設 100）兩個環境變數。
  - 權重與 KV 由 `semi-pd-ipc/ipc.cpp` 用 `cudaIpcGetMemHandle` 與 `cudaIpcOpenMemHandle` 共享。
- **動態調比例**：論文 Algorithm 1 的 window_size／step_size 線上調整，在 main、`add_8b_eval`、`evaluation_reproduce` 三個分支都 grep 不到（找 `SM_PERCENTILE|window_size|step_size|ACTIVE_THREAD`）。目前看到的公開程式碼是**啟動時固定比例**；`add_8b_eval` 的 QwQ-32B 腳本用 `SEMI_PD_PREFILL_SM_PERCENTILE=90`。其他分支（例如 `distserve_base`，這個分支裡的 MPS 設定都被註解掉）沒有逐一看完。
- 權限：README 要求 `export CUDA_MPS_ENABLE_PER_CTX_DEVICE_MULTIPROCESSOR_PARTITIONING=1; nvidia-cuda-mps-control -d`。評估腳本用 `sudo nvidia-cuda-mps-control -d`，README 的關閉指令也用 `sudo`。MPS daemon 本身不一定要 root（可以用使用者自己的 pipe 目錄），但 **repo 的腳本預設用 sudo**。叢集節點能不能自己起 MPS（compute mode、Slurm 設定）：未驗證。
- 其他限制：
  - `--enable-semi-pd` 會強制關閉 radix cache（`server_args.py`："Radix cache is disabled to avoid memory inconsistency between P and D instances"）。
  - README 寫 "does not share activations between the prefill and decode phases"，所以記憶體比原版 SGLang 多。
- **模型支援：`python/sglang/srt/models/` 沒有 `qwen3.py`／`qwen3_moe.py`**（SGLang 0.4.4.post1 早於 Qwen3 發布）。要跑 Qwen3-4B 或 Qwen3-30B-A3B-FP8 必須自己移植 model 檔。
- **CUDA 13（未驗證）**：MPS 百分比這個機制和 driver 版本無關。但 wheel 依賴固定在 torch 2.5.1 / cu124 / flashinfer 0.2.3：在 CUDA 13 driver 上用 cu124 wheel 理論上可以（driver 向下相容）；若要用 CUDA 13 toolkit 重編就得升級 torch、flashinfer、sgl-kernel，等於改版。
- repo 的計分工具：`evaluation/show_result.py` 從 `ttft_*.npy` 和 `itl_*.npy` 算 mean/P50–P99 TTFT、**每個 request 的平均 TPOT** 的 P90/P95/P99，以及 global ITL 的 P90–P99.8。**沒有 SLO attainment 或 goodput 的計算**，fork 裡的 `bench_serving.py` 也找不到 slo/goodput 字樣。

## 10. 開源 repo：Bullet

- repo：https://github.com/zejia-lin/Bullet （main 分支 commit `c4aa493`，2026-09-23）。論文 §1 有附這個連結。
- 基底：`python/sglang/version.py` 是 `"0.4.9"`，**和論文寫的 SGLang v0.4.6 不同**（repo 後來 rebase 過）；依賴 `torch==2.7.1`、`sgl-kernel==0.2.4`、`flashinfer_python==0.2.7.post1`。有 `qwen3.py` 和 `qwen3_moe.py`。
- 切 SM 的方式：**libsmctrl stream mask，同時開 MPS**。
  - prefill 與 decode 是兩個 SGLang worker process（`engines_per_gpu = 2`）。
  - 每個 process 用 `libsmctrl_set_stream_mask`（SM 數 ≥128 時用 `_ext` 版）對自己的 forward stream 設 mask（`python/sglang/srt/bullet/sm_controller.py`、`managers/tp_worker.py`）。
  - mask 以 **TPC 為單位**（`make_mask(low, high)`，1 TPC = 2 SM）；decode 從高號 TPC 往下排（`reversed`）。
  - 沒開 MPS 時，`http_server.py` 會故意 crash（除非加 `--disable-no-mps-crash`）。
- 比例怎麼調：
  - `--enable-sm-partition` 關閉時，用 `--fixed-prefill-tpcs` 和 `--fixed-decode-tpcs` 固定。
  - 開啟時呼叫 `self.lib.set_adaptive_num_tpcs(...)`，而這個 `lib` 是 `ctypes.CDLL(args.predictor_param_file)` 載入的**外部 .so**（`bullet/shared_mng.py`）。**repo 裡找不到這個 predictor 的原始碼或 .so**。沒給 `--predictor-param-file` 時 `lib=None`，一開 `--enable-sm-partition`（或 `--enable-bullet-full`）就會呼叫到 None。
  - 結論是公開程式碼**只能重現固定 TPC 切分**，論文的動態 SM 調度要另外跟作者要 predictor。這是讀程式碼的判斷，沒有實際執行。
  - 預設 SLO 參數：`ttft_norm_slo = 5`（ms／輸入 token）、`tpot_norm_slo = 150`（ms）。
- **H200 不在 TPC 表裡**：`bullet_utils.get_num_tpcs()` 寫死 `{"a100":54,"h100":66,"a800":54,"h20":39}`，從 `nvidia-smi` 的名稱取 key。H200 會得到 `"h200"`，觸發 KeyError（H200 是 132 SM = 66 TPC，要自己補一行）。未驗證。
- **libsmctrl 需要什麼**：
  - 不需要 root 或 kernel module。它在 user space 呼叫 `libcuda`，直接寫 CUDA stream 結構裡的私有欄位。`csrc/src/libsmctrl_core.c` 註解寫 "Co-opts preexisting debug logic in the CUDA driver library"。
  - TPC 數用 `libsmctrl_get_tpc_info_cuda`（cuDeviceGetAttribute），不需要 nvdebug 模組。
  - 代價是**和 driver 版本綁死**：`libsmctrl_set_stream_mask_ext` 依 `cuDriverGetVersion()` 的回傳值 switch，x86_64 的表只到 `12070/12080`（`CU_12_7_MASK_OFF`）。版本不在表內就 abort（"Stream masking unsupported on this CUDA version"），除非用 `MASK_OFF` 環境變數手動指定 offset（README 有暴力搜尋 offset 的迴圈）。
  - 文件之間互相矛盾：根目錄 README 寫 "CUDA <= 12.6, required by libsmctrl"；`csrc/README.md` 寫 "only runs with CUDA <= 12.2 with driver version <= 535"；程式碼的表則到 12.8。
- **CUDA 13（未驗證）**：`cuDriverGetVersion` 回報的是 **driver** 支援的 CUDA 版本，不是 toolkit 版本。只要 driver 是 CUDA 13 世代（例如 580 系列回報 13000），就算用 12.x toolkit 編譯，stream mask 也會因不在表內而 abort。所以「在 CUDA 13 driver 上跑」需要先找到新 offset（`MASK_OFF` 暴力搜尋），或改用上游 libsmctrl 較新的版本（上游是否已支援 13.x：未查證）。MPS 部分和 driver 版本無關。
  - 對照：DuetServe 論文說他們在 driver 580.95.05、CUDA 13.0 上用 libsmctrl（§5.1），表示**上游或他們自己的版本**能在 13.0 上用，但程式碼沒有公開。
- MPS 權限：`scripts/start_mps.sh` 用 repo 內的 `log/mps` 當 pipe 與 log 目錄，**不用 sudo**，但會 `chmod 777` log 目錄。在共用節點上這是權限外洩，用之前要改成 700。`kill_mps.sh` 註解寫 "must be performed with root privilege"。
- repo 的計分工具：README 只叫你用 `bench_serving.py --request-rate 10`，**沒有 attainment／goodput 的程式碼**（grep 不到）。

---

## 11. 對 `same-gpu-pd-survey.md` 的更正

1. semi-PD：調查說比例決策是「回授控制（Algorithm 1）」，這是論文的說法；**公開 repo 是靜態環境變數比例**（第 9 節）。
2. semi-PD：調查寫的開源連結正確，但**論文正文沒有這個連結**。
3. Bullet：調查說「SM 級 mask」，**程式碼是 TPC 級**。論文寫基於 SGLang v0.4.6，**repo 目前是 0.4.9**。repo 的動態切分需要不在 repo 裡的 predictor .so。
4. Bullet：調查把 "1.26×（最高 1.55×）" 與 "單卡 1.09×（最高 1.20×）" 並列；兩組數字的關係論文沒交代，不能當成同一組設定下的結果。
5. DuetServe：調查寫「Dynamo 0.5.1（1P1D、8 卡）」，**主實驗是 1P1D 用 2 張 H100**；8 卡是附錄的 Qwen3-32B 實驗。
6. Nexus：調查寫「2.2× 吞吐」，這是**雙卡 Qwen2.5-14B** 的結果，不是單卡；"2.5× lower TBT" 在正文找不到。Nexus **沒有定義 SLO**。
7. MuxWise：「2.2×」是對多個 baseline 的平均；正文唯一的**單卡**數字是 1.2×（A100、Llama-8B、ShareGPT、50 ms）。
8. DistServe：「12.6×」是 SLO 嚴格度比，不是 rate 比；「7.4×」是對 DeepSpeed-MII，不是對 vLLM。

---

## (a) SLO 定義並列

| 論文 | TTFT 門檻 | 逐 token 延遲門檻 | 聚合方式 | 門檻來源 | 達標判定 | goodput／容量 | 單位 |
|---|---|---|---|---|---|---|---|
| DistServe | 有，依應用：250 ms–15 s | TPOT 100–200 ms | **每個 request 的平均 TPOT** | 經驗值＋SLO Scale 掃描 | TTFT 與 TPOT 都過 | attainment ≥90% 下的最大 rate | req/s／GPU |
| semi-PD | 有，例如 8B ShareGPT 0.3/0.4 s | TPOT 0.13–0.4 s | 每個 request 的平均 TPOT；主看 P90 | **單獨跑延遲的 7.5×（tight）、10×（loose）** | >90% 的 request 達標 | 達標下的 rate（沒叫 goodput） | req/s／GPU |
| RAPID-Serve | **依輸入長度：約 1 s／1k token** | ITL 50 ms（Mixtral）、100 ms（70B） | 未讀到（有 "p95 goodput" 字樣） | 固定值 | 兩項都過 | 沿用 DistServe 定義 | req/s（推定） |
| Bullet | **normalized：ms／輸入 token**，1.5–3.0 | TPOT 150–200 ms | 每個 request 的平均（程式碼） | 依資料集，"aligned with previous works" | 兩項都過；圖上標 P90 attainment | 沒定義；主報 throughput | req/s（圖） |
| MuxWise | **無**（只報 P99 TTFT） | TBT 50 ms（8B）、100 ms（70B） | **全部 token 間隔的 P99** | 沿用 Sarathi／Mooncake | P99 TBT ≤ 門檻 | P99 TBT 達標下的 peak throughput | token/s（Table 5） |
| Sarathi-Serve | **無**（只報中位數） | P99 TBT，strict 與 relaxed | 全部 token 間隔的 P99 | **decode iteration 時間的 5×／25×** | P99 TBT ≤ 門檻，且排隊延遲中位數 <2 s | capacity = 最大 QPS | req/s |
| Nexus | 無 | 無 | 報 mean 與 P95 | 無 | 無 | 「不違反延遲限制」下的最大 rate，門檻沒給 | req/s |
| DuetServe | 無 | 無（文字提到 100 ms 是常見值） | 報 mean | 無 | 無 | 完成數 ÷ 總時間 | req/s |

可以把各篇分成三派：
- **DistServe 派**（DistServe、semi-PD、RAPID-Serve、Bullet）：逐 request 判定 TTFT 與平均 TPOT 是否都達標，再取 attainment 百分比。
- **Sarathi 派**（Sarathi-Serve、MuxWise）：P99 TBT 加上排隊約束，TTFT 不設門檻。
- **不設 SLO 的**（Nexus、DuetServe）：只報 throughput 和 mean／P95 延遲。

## (b) 建議的計分方式

核心原則是**記錄最原始的資料，計分在事後做**。每個 request 記下 arrival、first-token、每個 token 的時間戳（`bench_serving` 的 `itl` 陣列加 `ttft` 就夠），所有指標都從這份原始資料重算。這樣同一批 run 可以同時產出三派的數字，不用為了不同的指標重跑。

**主指標 G1：DistServe 式 goodput**（可比 DistServe、semi-PD、RAPID-Serve、Bullet）
- 判定：一個 request 達標，當且僅當 TTFT ≤ T_ttft **且** 平均 TPOT ≤ T_tpot。平均 TPOT =（最後一個 token 時間 − 第一個 token 時間）/（輸出 token 數 − 1）。
- 指標：attainment ≥ **90%** 時的最大 Poisson rate（req/s，單卡等於 per-GPU）。另外報 99% 版本（DistServe 附錄 C 有 99%）。
- 門檻用 **semi-PD 的相對規則**：先單獨跑 request（無並發）量出 TTFT₀ 與 TPOT₀，tight = 7.5×、loose = 10×。這是唯一寫得清楚、換模型也能重現的規則，也避免照搬別的模型的毫秒數。另外附 DistServe 式的 SLO Scale 掃描（例如 0.5–2×），看系統在哪個嚴格度掉下 90%。
- 單位：依論文慣例用 **req/s**；同時換算成 good output tok/s（即達標 request 的輸出 token 總數 ÷ 時間），符合團隊一律用 tok/s 報 goodput 的慣例。兩個數字並列。

**副指標 G2：Sarathi／MuxWise 式 P99 TBT 容量**（可比 MuxWise、Sarathi-Serve）
- 條件：全部 token 間隔的 P99 ≤ T_tbt，且排隊延遲中位數 < 2 s（Sarathi §5.1）。取符合條件的最大 rate，並報當下的 output tok/s。MuxWise 的 goodput 單位就是 token/s。
- T_tbt 取 **50 ms**（MuxWise 給 Llama-8B 的值，RAPID-Serve 給 Mixtral 的值）與 **100 ms**（MuxWise 70B、Sarathi Mistral-7B strict、DuetServe 引用的常見值）兩檔。Qwen3-4B 與 30B-A3B（3B active）都屬於 8B 以下的 decode 成本，50 ms 是對得上的嚴格檔。

**附帶報表（為了能跟 Nexus、DuetServe 放在一起）**：throughput（完成 req/s 與 output tok/s）、mean／P95／P99 的 TTFT 與 TBT、normalized latency（E2E ÷ 輸出 token，Nexus 的定義）。Bullet 的 normalized TTFT（TTFT ÷ 輸入 token）也從原始資料算出。

**可比與不可比**：
- **定義可比**（同一套公式能套用）：DistServe、semi-PD、Bullet（要用 normalized TTFT 門檻）、MuxWise、Sarathi-Serve。RAPID-Serve 部分可比（TTFT 規則清楚，ITL 聚合方式不明，只能假設是平均）。
- **沒有 SLO，只能比 throughput 和延遲分布**：Nexus、DuetServe。它們的 "2.2×"、"1.3×" 是吞吐比，不是 goodput 比。
- **數字本身都不能直接拿來比**：沒有一篇在單張 H200 上跑 Qwen3-4B 或 30B-A3B。最接近的單卡設定是 MuxWise §4.3.1（A100、Llama-8B）、semi-PD（A100、Llama3-8B TP1）、DuetServe（H100、Qwen3-8B TP1）、Bullet（單卡、Llama3.1-8B，GPU 型號沒寫）、Nexus（L20）。所以能比的只有「相對同一台機器上的 SGLang chunked baseline 提升多少倍」，不能比絕對 req/s。
- 單卡 vs 跨卡 PD：DistServe、semi-PD、DuetServe、RAPID-Serve 的跨卡 baseline 都用 ≥2 張卡。我們單卡沒有這種對照，報告時要標明「同卡 vs 同卡」。

**建議的 baseline 設定**（對齊各篇的做法）：
- SGLang chunked prefill，chunk 掃 **512／1024／2048**：Sarathi strict 用 512、relaxed 用 2048；Bullet 用 1024／2048；semi-PD 的 vLLM-S 用 1024；RAPID-Serve 用 512 加另外兩種。MuxWise 為了達標調到 256，可以加測 256。
- vLLM 預設（chunked，DuetServe 用 budget 8192）。
- 寫清楚 CUDA graph 與 overlap schedule 是開還是關。各篇幾乎都沒寫，這是我們可以做得比它們嚴謹的地方。

## (c) 建議的工作負載組合

**模型**（都放得進 141 GB）：
1. **Qwen3-30B-A3B-Instruct-2507-FP8**：主模型。MoE＋FP8 有對照：Bullet 用 Qwen3-235B-A22B-FP8，MuxWise 用 Qwen3-235B（H200）。
2. **Qwen3-4B**：dense 小模型。decode 頻寬綁、prefill 很短，最能看出切 SM 的極限。
3. **建議加一個橋接模型：Llama-3.1-8B-Instruct（BF16，約 16 GB）**。semi-PD（Llama3-8B）、MuxWise（Llama-8B）、Bullet（Llama3.1-8B）、Nexus（LLaMA3.1-8B）**四篇都用這個尺寸**，而且大多跑單卡 TP1，是唯一能跨四篇對照「相對 baseline 倍數」的模型。若要對 DuetServe，改用或加測 **Qwen3-8B**（DuetServe 唯一的 TP1 模型）。

**資料集**（依被幾篇用過排序）：
1. **ShareGPT**：semi-PD、MuxWise、Bullet、Nexus、DistServe 都用（Sarathi 用 openchat_sharegpt4 變體）。短輸入短輸出，偏 decode。
2. **arXiv summarization**：Sarathi、Bullet、Nexus、RAPID-Serve 都用。長輸入短輸出，偏 prefill，最容易出現 prefill 干擾 decode。
3. **Azure-Code／Azure-Conv trace**：Bullet（Azure-Code）、DuetServe（兩者都用）。短輸出的 code trace 是 prefill 壓力最大的情境。
4. 長上下文要選一個：LongBench（semi-PD、DistServe）、LooGLE（MuxWise、RAPID-Serve）或 Mooncake（MuxWise、DuetServe）。**Mooncake** 同時對到 MuxWise 與 DuetServe。輸入平均 7.5k–12k，30B-A3B 的 KV 放得下，但要確認 max context。

**到達過程與 rate**：全部用 **Poisson**（DistServe、semi-PD、Bullet、Nexus、DuetServe、Sarathi 都是；MuxWise 主實驗保留 trace 原本的 burst，§4.2.3 才改 Poisson）。rate 從輕載掃到 attainment 跌破 90% 之後再多兩點。每點至少 1000 個 request（semi-PD 腳本用 `--num-prompt 1000`）。

**長度處理**：
- 照 Sarathi 的作法濾掉過長的 request，並把濾除規則寫下來。Sarathi 對 sharegpt 濾總長 >8192、對 arxiv 濾 >16384。
- 報告附上實際用到的輸入／輸出 mean、P50、P90、P99（格式照 Nexus Table 1），讓別人能對照。

**最小可行組合**（先做這組）：{Qwen3-30B-A3B-FP8、Qwen3-4B、Llama-3.1-8B} × {ShareGPT、arXiv-summarization、Azure-Code} × Poisson rate 掃描。baseline 是 SGLang chunked 512／1024／2048。G1（7.5×／10× 相對 SLO，90%）與 G2（P99 TBT 50／100 ms）同時算。
