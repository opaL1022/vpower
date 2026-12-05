# 同一張 GPU 上的 prefill/decode（PD）分離：文獻調查與選題切入點

- 調查日期：2026-11-23（純文獻調查，未跑任何實驗）
- 方法：WebSearch（standard 為主，2 次 extended）＋ WebFetch 讀 arXiv HTML 全文或摘要頁。
  WebFetch 對長頁只讀前 100k 字元，Nexus v5、MuxWise v3、Bullet v4、DuoPD、ExpertPlex、AgentServe、Die-scaling、
  Multi-Partition NUMA（2607.28824）、GC-MoE、FlowPrefill 都有尾段沒讀到
  （多半是附錄與參考文獻）；這些頁的「沒提到」只代表讀到的部分沒提到。
- 標記：**[原文]**＝讀過全文 HTML 取得；**[摘要]**＝只讀 abs 頁或搜尋摘要；**未查證**＝沒有一手來源確認。
- 漏洞標籤（第 4 節用）：
  - **【有人做】**：附引用
  - **【針對性搜尋沒找到】**：列出查詢字串；不等於沒人做
  - **【我讀的這幾篇沒做】**：只是本調查讀到的論文沒有做，沒有做專門搜尋

---

## 1. 分類總覽

| 類別 | 代表 | 與「同卡 PD」的關係 |
|---|---|---|
| 時間多工（對照組） | Sarathi-Serve（chunked prefill） | 同卡、同 kernel 混批；SM 不切 |
| 跨卡分離（對照組） | DistServe、Splitwise、Dynamo | P、D 在不同 GPU，要搬 KV |
| kernel 內重疊 | POD-Attention、NanoFlow | 同卡、同一時間，用 CTA／nano-batch 交錯，不切 SM |
| **同卡空間切分（核心）** | semi-PD、Drift/MuxWise、Nexus、Bullet、DuetServe、RAPID-Serve、AgentServe | P、D 各拿一組 SM／CU，共用一份權重與 KV |
| 鄰近工作 | MuxServe（多模型）、ExpertPlex（MoE 持久 kernel）、Adrenaline（attention 卸載）、DuoPD（PNM 硬體）、Die-scaling（SM 實體位置）、GC-MoE | 不是嚴格的同卡 PD，但碰到同一組問題 |

使用者猜的名字查證結果：semi-PD、Drift、Nexus、DuetServe、Bullet、MuxServe、POD-Attention、Sarathi、NanoFlow、
DistServe、Splitwise、LoongServe **都存在**。其中：
- **Drift 和 MuxWise 是同一篇**（arXiv 2504.14489：v1 叫 Drift，v3 改名 MuxWise，ASPLOS '26）。
- **LoongServe 不是同卡 PD**，是跨 GPU 的 elastic sequence parallelism（[摘要] https://arxiv.org/abs/2404.09526 ）。
- **MuxServe 是多模型共卡**，不是單模型 PD 分離（雖然它也把 P、D 拆開共置）。
- 搜尋中額外找到的同卡 PD 新作：**RAPID-Serve**（AMD，2026-01）、**AgentServe**（消費級 GPU，2026-03）。

---

## 2. 逐篇卡片

### 2.1 同卡空間切分（核心）

#### semi-PD [原文 v1]
- **出處**：arXiv 2504.19867（2025-04），Tsinghua／Infinigence-AI／SJTU；發表處未列。https://arxiv.org/html/2504.19867v1
- **開源**：https://github.com/infinigence/Semi-PD （SGLang fork，`--enable-semi-pd`；README 自稱研究原型）
- **切分機制**：**MPS**，P、D 各一個 process，用 MPS 的 SM 百分比 (x, y)；允許 x+y > 100%。
  一個常駐 process 持有權重與 KV，用 CUDA IPC 把指標分給 P、D 兩個 process。
- **粒度／重切延遲**：SM 百分比；重切靠「延遲＋非同步切換」，論文說 overhead negligible，**沒有給數字**。
- **比例決策**：**回授控制**（Algorithm 1）：每 `window_size` 個 iteration 讀實測 TTFT／TPOT，擬合線上延遲模型
  （TTFT ≈ a1/(x−λ)+b1，取自 M/M/1；TPOT ≈ a2/y+b2），哪邊違反 SLO 就往哪邊加 `step_size`。
- **KV／記憶體**：統一儲存，paged KV（vLLM 式），配置操作做成 atomic 避免 WAR 衝突。
- **頻寬／L2 干擾**：沒有建模、沒有討論。
- **評估**：Llama3-8B（1×A100）、Llama3-70B（4×A100）、Llama3.1-405B（32×A100-40G）、DeepSeek-V2-Lite、
  DeepSeek-V3（8×H200 FP8）；ShareGPT、LongBench、MATH-500。基線：DistServe、vLLM（含 chunked 1024）、SGLang、Dynamo。
- **結果**：DeepSeek 系列平均 E2E 延遲降 1.27–2.58×；Llama 在 SLO 達成率 >90% 下多服務 1.55–1.72× 請求。
- **自承限制**：P、D 必須用相同平行模式；切換開銷未量化；沒有獨立限制章節。
- **未涉及**：speculative decoding、多模型、功耗／溫度、AMD。

#### Drift → MuxWise [原文 v1 與 v3]
- **出處**：arXiv 2504.14489，SJTU（Quan Chen 組）＋Huawei Cloud。v1（2025-04）題名
  「Optimizing SLO-oriented LLM Serving with PD-Multiplexing」，系統叫 Drift；v3（2026-02）題名
  「Towards High-Goodput LLM Serving with Prefill-decode Multiplexing」，系統改叫 MuxWise，**ASPLOS '26**
  （DOI 10.1145/3779212.3790236）。v1 用了 SOSP 範本，但 v3 寫 ASPLOS '26，以 v3 為準。
  https://arxiv.org/html/2504.14489v3 ・ https://arxiv.org/html/2504.14489v1
- **SGLang 上游**：LMSYS blog「PD-Multiplexing」（2025-09-28）https://www.lmsys.org/blog/2025-09-28-pdmux/ ，
  是同一個想法的 SGLang PoC（blog 本身沒寫和 Drift／MuxWise 的關係；作者群重疊未查證）。
- **開源**：v3 artifact 附錄列出 GitHub branch `ykcombat/sglang`（`slo_config`）與 Zenodo 18062118 [原文 v3]。
- **切分機制**：**Green Context**，單一 process 內，P、D 各一條綁 green context 的 stream；自寫 PyTorch extension。
- **粒度／重切延遲**：v1：A100 上預建 4 組 (P,D)＝(108,0)/(84,24)/(72,36)/(0,108)，作者說更細沒幫助。
  v3：**16 SM 一階**，A100 6 組、H100 7 組；重切成本「只是一個 stream synchronization（微秒級）」。
  記憶體成本：每組 green context 約 44 MB，配 CUDA Graph 在 8×A100 上約 743 MB [v1]；v3 說 CUDA Graph 整合多 6.2% 記憶體。
- **比例決策**：**模型預測＋啟發式**：給 decode「剛好滿足 TBT SLO」的 SM，其餘給 prefill；離線訓練的各分區延遲預測器
  （線性回歸，最大誤差 prefill 8.16%、decode 8.84% [v1]）＋ v3 的 contention guard（格點取樣得到 decode 最大變慢倍率）。
  prefill 切成 layer-wise 區塊以消除 bubble。
- **頻寬／L2 干擾**：**沒有直接建模頻寬**，用 contention guard 吸收；v3 自述 decode 被拖慢最多 A100 約 20%、H100 約 30%；
  v1 在 8,600+ 組合中量到 P90 <7%、最大 17%。作者明說 GPU 沒有執行期頻寬監控、頻寬是 unmanaged。
- **評估（v3）**：主平台 8×A100-80G，另有 8×H100（Llama-8B/70B）、8×H200（Qwen3-235B-A22B MoE）。
  基線：SGLang chunked prefill、NanoFlow、LoongServe、SGLang-PD（靜態跨卡分離）。
- **結果（v3）**：SLO 下 goodput 平均 2.20×、最高 3.06×（Llama-70B vs chunked）；真實 trace 上平均 P99 TTFT
  加速 3.57×／5.98×／4.65×／1.66×（vs chunked／NanoFlow／LoongServe／SGLang-PD）。
  （v1 的「平均 5.1×、最高 17.5×」是舊版數字，不要引用。）
- **自承限制**：contention guard 粗；bubble 比例 7.7% vs 4.5%；layer-wise prefill 多 ≤1.5%；只對嚴格 SLO 有效，
  離線或寬鬆 SLO 好處少；prefill 很長或 decode 共置會違反 TTFT 時效益有限；CUDA 閉源所以 CUDA Graph 記憶體開銷修不掉 [v1]；
  v1 自述 TTFT 目標（1 s／1K tokens）只套用在 Drift 身上、不套用在 baseline（原文只陳述這點，沒說對比較結果的影響方向）。
- **LMSYS blog 補充限制**：green context 不切頻寬、需一次性離線 profiling；PyTorch > 2.6 時 CUDA Graph＋NCCL 有內部問題，
  只在 PyTorch 2.6 重現；**MTP／speculative decoding 列為 future work**；MoE（Qwen-235B 初步、DeepSeek-V3 計畫中）。
- **AMD**：只在 Discussion 提 `hipExtStreamCreateWithCUMask()` 可移植，沒有實驗。

#### Nexus [原文 v5，尾段 11k 字元未讀]
- **出處**：arXiv 2507.06608（v1 2025-07，v5 2025-08-07）；v1 題名「Nexus: Taming Throughput-Latency Tradeoff in LLM
  Serving via Efficient GPU Sharing」，後改「Proactive Intra-GPU Disaggregation of Prefill and Decode in LLM Serving」；
  作者含 Zhihao Jia（CMU）；發表處未列。https://arxiv.org/html/2507.06608v5
- **開源**：搜尋（`github Nexus intra-GPU disaggregation prefill decode vLLM green context code`）沒找到。
- **切分機制**：**Green Context**（約 150 行 PyTorch extension）；MPS 只用在動機實驗。所有分區預先建立。
- **粒度／重切延遲**：整數百分比、1% 一階（實際是否被 driver 對齊到 8 SM 倍數，論文沒說；**未查證**）；
  重切延遲**沒給數字**，只說預建可避免重設開銷，並說樸素切換會造成 bubble 與 oversubscription。
- **比例決策**：**成本模型＋貪婪搜尋＋遲滯（hysteresis）**：每 operator 延遲＝max(運算, 記憶體)；運算用飽和衰減曲線
  （R_sat、λ，每個模型×workload 離線 profile）；decode 記憶體延遲用「與 prefill attention 重疊機率」×頻寬分享估計。
  KV 使用率 >70% 觸發模式切換；兩段式貪婪 2–4 次模型評估收斂；slack 1.3（P）／1.1（D）。
- **頻寬／L2**：有建模記憶體頻寬（但只對 decode attention 建 contention）；L2 沒討論。
- **評估**：NVIDIA **L20**（48 GB）；Qwen2.5-3B、Llama3.1-8B（單卡），Qwen2.5-14B（雙卡）；vLLM v1 0.8.1；
  Long Data Collections、ArXiv summarization、Mixed。基線：vLLM、FastServe（重做）、SGLang、vLLM-P/D（LMCache）。
- **結果**：vs vLLM 最高 2.2× 吞吐、TTFT 降 20×、TBT 降 2.5×；vs SGLang 2×／2×／1.7×；vs vLLM-P/D 用一半 GPU 多 1.4× 吞吐。
- **自承限制**：ArXiv workload P95 TBT 落後；Mixed 的尾端 TTFT 較差；離線 makespan 比 vLLM-P/D 慢 15–35%（但對方用較多 GPU）、
  比 SGLang 慢 8–15%（Mixed）；λ 要每個模型×workload 離線 profile。
- **未涉及**：MoE、speculative decoding、多租戶、功耗、AMD。

#### Bullet [原文 v4，尾段 2k 字元未讀]
- **出處**：arXiv 2504.19516；**ASPLOS '26**（DOI 10.1145/3779212.3790135，Sun Yat-sen University）。
  arXiv v4 題名「Boosting LLM Serving through Spatial-Temporal GPU Resource Sharing」，ASPLOS 版題名
  「Bullet: Boosting GPU Utilization for LLM Serving via Dynamic Spatial-Temporal Orchestration」。
  https://arxiv.org/html/2504.19516v4 ・ https://xianweiz.github.io/doc/papers/26asplos_bullet.pdf
- **開源**：https://github.com/zejia-lin/Bullet （README：依賴 libsmctrl 與 MPS；標籤含 SGLang）
- **切分機制**：**libsmctrl stream mask＋MPS**；每個 engine 一條 stream，執行期改 mask。
  **明確拒用 Green Context**：理由是幾個靜態分區就要 >700 MB 記憶體。
- **粒度／重切延遲**：SM 級 mask；**重設平均 4.1 µs（P90 4.2、P99 5.9 µs）**——這是本調查唯一有分位數的重切延遲。
- **比例決策**：**SM-scaling roofline 模型＋回授**：運算隨 SM 線性、頻寬在 Nd 個 SM 後飽和；量測與 prefill 共跑時的
  可得頻寬再乘校正係數。SLO-aware 排程讀 P90 TTFT/TPOT，貪婪找組態；decode 拿滿足 SLO 的最少 SM。
- **KV／記憶體**：權重與 KV 在同一區，經 CUDA IPC 分享；atomic lock 串行化配置；相容 prefix caching。
- **評估**：Llama-3.1-8B／70B、**Qwen3-235B-A22B-FP8（MoE）**；8×A100、8×H100、8×H20；ShareGPT、Azure-Code、arXiv-Summary。
  基線：vLLM 0.8.5（chunk 1024）、SGLang 0.4.6（chunk 1024／2048）、**NanoFlow**。
- **結果**：平均 1.26× 吞吐（最高 1.55×）；單卡 vs SGLang-1024 1.09×（最高 1.20×）；mean TTFT 好 54.9×、P90 好 78.5×；
  SM 使用率平均 86.2%（+11.2%）。
- **自承限制**：算力低的 GPU＋dense 模型時 decode 要更多 SM，共置效益變小；嚴格隔離可放寬成部分共享（future work）；
  DeepSeek-MLA 這類架構跨卡分離可能持平或更好；新 attention 變體／LoRA 的延遲模型待擴充。
- **AMD**：只列出 HIP 對應 API（`hipExtStreamCreateWithCUMask`、`hipIpcOpenMemHandle`），沒有實驗。

#### DuetServe [原文 v2]
- **出處**：arXiv 2511.04791（v1 2025-11，v2 2026-05）；**ICML 2026**（PMLR v306，https://proceedings.mlr.press/v306/gao26m.html ）；
  USC（Murali Annavaram）、UC Riverside、UW–Madison（Mark Hill）。https://arxiv.org/html/2511.04791v2
- **開源**：搜尋（`DuetServe github code release libsmctrl SGLang`）沒找到；論文說約 3,000 行 Python。
- **切分機制**：**libsmctrl**（單 process 內每 kernel／stream 遮 SM）；論文對比 MIG／MPS／Green Context 但都不用。
- **粒度／重切延遲**：**TPC（2 SM）**，H100 上 66 個 TPC；沒有直接量重切；CPU 端（含解分區）< 1 ms，CUDA Graph launch < 0.5 ms。
- **比例決策**：**模型預測（attention-aware roofline）＋最佳化**：先預測混批延遲，能滿足 TBT 就用時間共享（不切）；
  否則列舉 decode SM 數、剔除違反 TBT 者、挑使 token 吞吐最大的分法與 look-ahead decode 步數 k。
  各 SM 數下的運算與頻寬在啟動時 profile。
- **頻寬／L2**：每個分區大小的可得 HBM 頻寬有 profile 進模型；L2 與跨 stream 干擾沒建模
  （使用者 10-29 查核：§4.3 宣稱分區 independently without interference，未量測）。
- **評估**：Qwen3-8B（TP1）、Qwen3-14B（TP2）、Qwen3-32B（TP8，附錄）；2×H100、8 卡節點；Azure-Code、Azure-Conv、Mooncake。
  基線：vLLM 0.10.1、SGLang-Default／SGLang-Chunked 0.5.0、Dynamo 0.5.1（1P1D、8 卡）。**沒有比 Nexus、Drift**。
- **結果**：最高 1.3× 吞吐；Azure-Code QPS16 13.57 vs 12.43 req/s；Mooncake QPS5 2.72 vs 2.14；8 卡 vs Dynamo 8.02 vs 5.69 req/s；
  合成 workload 1.04–1.28×（decode 比重越大越小）。
- **自承限制**：小 TPC 配置下 decode 模型保守；多節點通訊建模、異質 GPU、規模擴展皆 future work；極端飽和會失 SLO；
  輕載 TTFT 略高（設計使然）。

#### RAPID-Serve [原文 v1]
- **出處**：arXiv 2601.11822（2026-01），**AMD Research**；發表處未列。https://arxiv.org/html/2601.11822v1
- **開源**：論文沒附連結；沒有另做 GitHub 搜尋（**未查證**）。
- **切分機制**：**CU masking**（AMD Instinct，每個 command queue 限定 CU 集合），P、D 分開 process，權重與 KV 經 IPC 共用，
  只有 decode process 管 KV block。
- **粒度／重切延遲**：CU 級；重切成本沒量；**HIP graph launch 之後 CU mask／command queue 不能改**。
- **比例決策**：**離線 profile＋啟發式**：每個 batch size 下 decode 滿足 ITL SLO 的最少 CU；decode 輕載時 overallocate
  （P、D 都給 100% CU，讓硬體排程仲裁）。
- **頻寬干擾**：有量、沒緩解：prefill attention 約 2%、decode attention 平均 2–5% 變慢，GEMM 測試中 decode 受擾較大；
  作者說 AMD GPU 不虛擬化就無法切 cache、NoC、記憶體通道。
- **評估**：8×**MI300X**、ROCm 6.4、vLLM v1 0.10.2rc3；LLaMA-3.1-70B、**Mixtral 8×7B（MoE）**；LMSYS（~2K）、arXiv（~8K）、LooGLE（~20K）。
  基線：chunked hybrid batching（三種 chunk）、4P4D 跨卡分離（Mixtral 因 vLLM 不支援 MoE 分離而未比）。
- **結果**：vs chunked：無約束吞吐最高 4.1×（平均 1.7×）、goodput 最高 32×（平均 4.9×）、p95 TTFT 平均降 53×；
  vs 分離：吞吐最高 2.9×（平均 1.5×）、goodput 平均 4.7×；**但跨卡分離的 p95 ITL 平均約低 2×**。
- **自承限制**：記憶體子系統干擾未緩解；overallocation 下高負載 decode 失 SLO；非同步排程每請求多生 1 token；graph 後 mask 不能改。

#### AgentServe [原文 v2，尾段 7k 字元未讀]
- **出處**：arXiv 2603.10342（2026-03）；發表處未列。https://arxiv.org/html/2603.10342v2
- **開源**：讀到的部分沒寫（**未查證**）。
- **切分機制**：**Green Context**，擴充 llama.cpp；預建 10 個（10%–100%，每 10% 一階），decode thread 重綁到滿足 SM 下限的最小 context。
- **粒度／重切延遲**：10% 一階；**重綁 6–40 µs**。
- **比例決策**：**回授**（TPOT 高於上門檻 → 縮 resume-prefill token 預算、提高 decode SM 下限；低於下門檻反向；有 deadband）。
- **評估**：**RTX A5000（64 SM）、RTX 5090（170 SM）**；Qwen2.5-3B／7B、LLaMA-3-8B；ToolBench agent session。
  基線：SGLang、vLLM、llama.cpp。
- **結果**：TTFT 最快 2.8×、p95 TPOT 最快 2.7×（都是 vs llama.cpp）；吞吐 vs vLLM 1.2–1.5×、vs SGLang 1.3–1.5×。
- **自承限制**：只針對單卡、本地、工具型小模型 agent；記憶體容量、長上下文、大模型是瓶頸；多卡 future work。

### 2.2 時間多工與 kernel 內重疊

#### Sarathi-Serve（chunked prefill）[摘要]
- OSDI '24（USENIX PDF：https://usenix.org/system/files/osdi24-agrawal.pdf ），arXiv 2403.02310。
- 機制：chunked prefill＋stall-free batching，把 prefill 切成固定 token 預算和 decode 混成一批；**完全不切 SM**。
- 結果：vs vLLM，Mistral-7B 單 A100 2.6×、Yi-34B 雙 A100 最高 3.7×、Falcon-180B 最高 5.6× 服務容量。
- 在本調查中它是**所有同卡切分論文的主要 baseline**（chunk 512／1024／2048 不等）。

#### POD-Attention [摘要]
- ASPLOS '25，Microsoft Research India 等；arXiv 2410.18038。https://arxiv.org/abs/2410.18038
- 機制：**單一 kernel** 內同時做 prefill 與 decode attention（CTA 平行融合＋SM-aware 的軟體 CTA 排程），只處理 attention。
- 結果：attention 最多快 59%（平均 28%）（ASPLOS 版）；整合進 Sarathi-Serve；v1 摘要說離線吞吐最多 +22%。
- FlashInfer 已有對應 API（POD attention）：https://docs.flashinfer.ai/api/pod.html
- **注意**：本調查讀過的同卡切分論文**沒有一篇拿「chunked prefill＋POD-Attention」當 baseline**（見 4.12）。

#### NanoFlow [摘要]
- OSDI '25（https://www.usenix.org/conference/osdi25/presentation/zhu-kan ），UW；開源 https://github.com/efeslab/nanoflow （依 ecosyste.ms 索引）。
- 機制：intra-device parallelism：一批切成 nano-batch、複製 operator，讓運算／記憶體／網路類 operator 在同卡重疊；
  auto-search 決定 nano-batch 數量、大小、順序與 GPU 資源分配。
- 結果：比 vLLM／DeepSpeed-FastGen／TensorRT-LLM 平均 1.91× 吞吐。
- 偏吞吐、不以 SLO 為目標；Bullet 與 MuxWise 都拿它當 baseline。

### 2.3 跨卡分離（對照組）

- **DistServe** [摘要]：OSDI '24，arXiv 2401.09670。同延遲目標下多服務 7.4× 請求、或能滿足 12.6× 更緊的 SLO。
- **Splitwise** [摘要]：arXiv 2311.18677；摘要：1.4× 吞吐且成本 −20%，或同成本與功耗預算下 2.35× 吞吐。
  發表處：依記憶是 ISCA '24，**未查證**（搜尋沒有確認）。
- **LoongServe** [摘要]：arXiv 2404.09526，跨 GPU 的 elastic sequence parallelism，不是同卡 PD；vs chunked 最高 3.85×、
  vs PD 分離最高 5.81×。發表處：依記憶是 SOSP '24，**未查證**。

### 2.4 鄰近工作

- **MuxServe** [摘要]：arXiv 2404.02015，https://github.com/hao-ai-lab/MuxServe 。多個 LLM 依熱門度共置、P 與 D 拆開後
  彈性共置以共用算力，統一資源管理；最高 1.8× 吞吐或 99% SLO 下多 2.9× 請求。搜尋摘要說它依賴 MIG＋MPS 切 SM（**未讀原文確認**）。
  發表處依記憶 ICML '24，**未查證**。**是本調查找到唯一同時做「多模型＋PD 拆開共置」的工作**（2024，早於 green context 這一波）。
- **ExpertPlex** [原文 v2，尾段未讀]：arXiv 2607.18002（2026-07）。MoE 專家 GPU 上跑 **Adaptive Persistent Kernel**，
  以 CTA-cluster 為單位在 tile 邊界做 P/D 空間＋時間多工與有界搶佔（attention 仍跨卡分 P/D）。
  **對 MPS／Green Context 的批評**：分配在一個 kernel 期間固定、沒有 kernel 內時間多工與有界搶佔；green context 重切需 CPU 協調、
  實際只能在 prefill layer 邊界生效。microbench：MPS／Green Context 讓 prefill 慢 3.33×／4.07×（相對其方法 1.12×）；
  stream priority 讓 decode 慢 13.79×。8×H800，MiniMax-M2.7、GLM-5.1-FP8；P90 goodput 最高 vs PDD 2.01×、vs PDMux 1.66×。
- **Adrenaline** [摘要]：arXiv 2503.20552。在跨卡 PD 分離下，把部分 decode attention 卸載到 prefill GPU 上跑
  （所以 prefill GPU 上變成「同卡共置 P＋D-attention」）；整體吞吐 1.68×；自承靜態卸載比例在動態負載下不好。
- **DuoPD** [原文，尾段未讀]：arXiv 2610.26131（2026-10），HBM4 logic die 上的 PNM 跑 decode，**純模擬**。
  與本題相關的是它對同卡 SM 切分的量測：用 Green Context 量到 **A6000 要 16 SM（19%）、B200 要 72 SM（48.6%）才拿到 80% 峰值頻寬**
  （原因：每個 SM 的 in-flight memory request 有限）；模擬中 5:5 切分 TTFT 升 1.93×／1.66×、9:1 切分 TPOT >5×。
  ⇒ **支持使用者 M10 的觀察**（decode 頻寬受「用了哪些／多少 SM」限制）。
- **Dissecting How Die Scaling Breaks GPU Fine-grained Scheduling** [原文 v1，尾段未讀]：arXiv 2609.24270（2026-09），
  **SJTU（MuxWise 同組）＋NUS＋NVIDIA，標註 ASPLOS 2027**。H200／B200 上：floorsweeping 讓同 SKU 的 GPC 佈局不同
  （GPC 間最多差 10 SM）；**Green Context 先配 normal SM、最後一個 context 常拿到 random SM，同 SM 數表現較差**；
  split L2 兩個 NUMA 分區（H200 遠端 HBM 延遲 +34%、遠端 L2 +51%；有效 L2 只剩 65.8%）；
  **在 LLM PD multiplexing 中讓 task-private 資料 NUMA-local，H200 decode 吞吐 +14.3%、B200 +10.4%**；
  跨應用共置時分配順序造成最多 1.18×（H200）／1.33×（B200）差異。⇒ **「SM 實體位置」這條線已被佔走一大塊**（見 4.1）。
- **Characterizing LLM Kernel Access and Memory Interaction in Multi-Partition NUMA GPUs** [原文 v1，尾段未讀]：
  arXiv 2607.28824（2026-07），UMD＋AMD。MI300X trace＋MGPUSim 模擬（4 分區）：預設 round-robin 擺放與理想零跨分區成本相比，
  decode attention 延遲差 1.64×（MHA）／1.79×（GQA），FA prefill 只差 1.09×。**沒有談 P/D 共置，也沒報「依用到哪些 CU 的頻寬上限」**。
  是 AMD 端「workgroup／資料擺放」這條線的對應工作。
- **FlowPrefill** [原文 v1，尾段未讀]：arXiv 2602.16603（2026-02），Tsinghua 等；發表處不明。在 prefill instance 內於 operator 邊界
  （qkv_proj、attn、o_proj、gate_up、down）插入**協作式搶佔檢查**＋事件驅動的 slack-aware EDF；**不切 SM**。
  搶佔阻塞時間比 layer 級少 3.5–4.2×，全部 <4.5 ms；vs DistServe 同 SLO 達成率下 4.7–5.6× 請求率；
  PD 共置變體中 TBT SLO 達成率附帶提升最多 1.6×。8×A800，Llama3-8B／70B、Qwen2.5-14B、Qwen3-30B-A3B。
  自承極長輸入時單一 operator 仍可能造成明顯延遲，建議與 chunked prefill 併用。
- **GC-MoE** [原文 v1]：arXiv 2611.04222，用 Green Context 在 MoE 層內切「dispatch 通訊 SM」與「grouped GEMM SM」，
  不是 P/D；H20 decode 平均 1.188×；green context 開銷與分區大小沒做 ablation。
- **SpecStream** [摘要]：arXiv 2609.33184，長上下文 speculative decoding，KV 傳輸空檔在同 GPU 上並行跑 draft，
  target 優先排程；搜尋摘要說用 TPC mask＋MPS，**abs 頁沒有確認（未查證）**。這是 draft／target 共置，不是 P／D。
- **ConfluxServe** [摘要]：arXiv 2610.37810（2026-10），同一 batch 內讓 P、D 用不同的 operator 層平行度；
  摘要沒提 SM 切分（**未讀全文**）。
- **Understanding GPU Resource Interference One Level Deeper** [摘要＋搜尋摘要]：arXiv 2501.16909（ETH，v3 2026-02）。
  分解 block scheduler、運算單元、L1／L2、記憶體頻寬幾種干擾；搜尋摘要稱其指出 **SM 切開後 L2 與頻寬競爭仍可造成顯著變慢**、
  decode kernel 對 L2 干擾敏感（H100、Llama-3.1-8B 的 TBT）；**具體數字未讀到**。

---

## 3. 一表看完

| 系統 | 年／發表處 | 機制 | 粒度 | 重切延遲 | 比例決策 | 頻寬模型 | 硬體 | 開源 |
|---|---|---|---|---|---|---|---|---|
| semi-PD | 2025 arXiv | MPS（多 process） | SM % | 未量化 | 回授＋線上延遲模型 | 無 | A100、H200 | 有 |
| Drift/MuxWise | ASPLOS '26 | Green Context | 16 SM | 「微秒級」 | 離線預測器＋contention guard | 無（guard 吸收） | A100、H100、H200 | artifact branch |
| Nexus | 2025 arXiv | Green Context | 1%（宣稱） | 未量化 | 成本模型＋貪婪＋遲滯 | 有（只 decode attn） | L20 | 沒找到 |
| Bullet | ASPLOS '26 | libsmctrl＋MPS | SM | 4.1 µs（P99 5.9） | roofline＋回授 | 有（校正係數） | A100、H100、H20 | 有 |
| DuetServe | ICML '26 | libsmctrl | TPC（2 SM） | 未直接量（CPU <1 ms） | roofline＋列舉；不必要就不切 | 有（per-SM 數 profile） | H100 | 沒找到 |
| RAPID-Serve | 2026 arXiv | CU mask（多 process） | CU | 未量；graph 後不能改 | 離線最少 CU＋overallocate | 量了沒建模 | MI300X | 未查證 |
| AgentServe | 2026 arXiv | Green Context（llama.cpp） | 10% | 6–40 µs | 回授（deadband） | 無 | A5000、5090 | 未查證 |
| ExpertPlex | 2026 arXiv | 持久 kernel（CTA cluster） | cluster | tile 邊界 | 離線搜尋＋啟發式 | — | H800 | 未查證 |

---

## 4. 跨論文歸納：共同假設與漏洞

### 4.1 SM 的「實體位置」（GPC／NUMA／floorsweeping）
- 五篇核心（semi-PD、MuxWise、Nexus、Bullet、DuetServe）**只看 SM 數／百分比／TPC 數**（與使用者 10-29 查核一致）。
- **【有人做】**：Die-scaling（2609.24270，SJTU＋NVIDIA，ASPLOS '27）已經指出 green context 分配順序造成同 SM 數不同效能、
  NUMA-local 讓 PD multiplexing 的 decode +14.3%（H200）。**它也直接報了 GPC 層級的頻寬競爭**：原文「SMs sharing a GPC contend on the
  GPC's L2 Xbar bandwidth」，L2 頻寬在 SM 分散於不同 GPC 時隨 SM 數線性成長，H200 上同一 GPC 內超過 6 個 SM 就低於分散擺法
  （B200 為 16 個）；數值只在 Fig. 2，文字沒給 GB/s。DuoPD 量到 decode 要很多 SM 才能吃滿頻寬。
  AMD 端：2607.28824 在 MI300X（模擬）上量 workgroup 擺放對 decode attention 的影響（1.64–1.79×），但不談 P/D 共置。
- **使用者自己的帳本**：M10／M11 量到 cuBLAS 型 GEMV／MoE kernel 有「每 GPC 頻寬上限」（分散到 8 GPC 比集中 4 GPC +26～43%），
  M13 真實組成 decode step 共置時分散比集中 −10.7%；但 **S3 在真實 SGLang pdmux 上三種擺放 ITL 18.05／18.26／18.37 ms，範圍重疊＝無差異**。
  ⇒ M10 的「每 GPC 頻寬上限」機制**【有人做】**（Die-scaling 在 L2 Xbar 頻寬層級報了同一現象，並拿來做 SM→GPC 映射）。
  Die-scaling 讀到的部分沒報 HBM 端（GEMV／MoE 實際 kernel）的 per-GPC 數字，也沒報「cuBLAS 型 kernel 明顯、一般 load 不明顯」的差異，
  這兩點可以當使用者帳本的補充，但不足以撐起獨立新穎性。另做一次搜尋
  （`per-GPC memory bandwidth limit SM placement spread across GPCs bandwidth H100 H200 microbenchmark`）只找到 UBC MICRO '24 NoC 研究
  （說遠端 L2 頻寬大致與擺放無關，與上面結論方向不同，**未讀原文**）與 NUS DGNA（A100／H100 NUMA 映射，未讀）。
  ⇒「依實體位置擺 PD」**撞題風險高**。

### 4.2 L2 快取干擾
- 有建頻寬模型的：Nexus（decode attention）、Bullet（校正係數）、DuetServe（per-SM 數 profile）；MuxWise 用 contention guard。
- **L2 沒有一篇建模**：**【我讀的這幾篇沒做】**（五篇核心＋RAPID-Serve）。
- L2 分割或頻寬節流當作 PD 共置的緩解手段：**【針對性搜尋沒找到】**（`L2 cache interference memory bandwidth partitioning prefill decode co-located kernels GPU characterization`，1 次）。
  ETH 2501.16909 有一般性的 L2 干擾分解方法；NVIDIA 官方 green context 文件只把 SM 與 work queue 列為可切資源，沒提 L2／頻寬。
- 硬體現實：NVIDIA 沒有公開的 L2 way-partition 介面（MIG 除外；本調查未查證 MIG 對 L2 的切法細節）；AMD 方面 RAPID-Serve 明說不虛擬化就切不了 cache／記憶體通道。

### 4.3 功耗上限與熱降頻
- 本調查讀過的同卡 PD 論文**全部沒提功耗或溫度**。
- **【針對性搜尋沒找到】**「同卡 SM 切分 PD × 功耗上限／溫度」的論文。查詢（3 次）：
  `LLM serving prefill decode same GPU power cap frequency DVFS SM partition`、
  `power cap energy colocated prefill decode same GPU spatial partition energy-efficient LLM serving`（extended）、
  `thermal throttling co-located prefill decode GPU temperature aware LLM serving scheduling`。
  另外，使用者 10-29 的新穎度查核（README，兩個 agent 精讀五篇核心）也記錄「功耗／溫度：五篇都沒有」。
- 最接近的：
  - 2609.11133（Phase-Decoupled Power Control，B200，跨卡分離）附錄 A：**共置（整卡、不切 SM）時單一功耗設定在 prefill 尾延遲與 decode 效率之間取捨**；
    共置 70B 上 cap＋鎖時脈 +44% tokens/J，分離後只剩 +4%。
  - 2605.11999（The Illusion of Power Capping in LLM Decode，H200，PPAM '26）：decode 功耗不到 700 W 的一半，cap 幾乎無效；鎖 SM 時脈省最多 32% decode 能量。
  - GreenLLM（2508.16449）、VoltanaLLM（2509.04827）、BiScale（2602.18755）：都是**分階段 DVFS，跨卡或整卡**。
  - TAPAS（ASPLOS '25）：叢集層熱／功耗感知排程；摘要稱 prefill 比 decode 多耗 60–70% 功耗。
- **使用者帳本**：M9 中 decode GEMV 32 SM＋prefill GEMM 80 SM 共置**都撞 700 W sw power cap**；M7b／M10 觀察到溫度主導的降頻與 ~5 ms hw thermal 瞬降。
  ⇒ 同卡 PD 下「功耗／熱預算」是 SM 切分隔離不到的第三種共享資源，這條線目前看起來空著。

### 4.4 重切 SM 的代價
- **【有人做】**：切換本身很便宜：Bullet 4.1 µs（P99 5.9）、AgentServe 6–40 µs、MuxWise「一次 stream sync，微秒級」。
- 真正的殘餘問題是**生效延遲**：分配在一個 kernel 期間固定（ExpertPlex 的批評），green context 實際只能在 prefill layer 邊界生效；
  RAPID-Serve：HIP graph launch 後 CU mask 不能改；CUDA Graph 要每個分區各 capture 一份（MuxWise 44 MB／組、8 卡約 743 MB；Bullet 嫌 Green Context >700 MB）。
- 「從決定重切 SM 到新分區真正生效」的分布（尤其長 prefill kernel 在跑時）：**【我讀的這幾篇沒做】**量測；ExpertPlex 以持久 kernel 解決，但只在 MoE 專家層。
- 「把 prefill 切細讓別人能更快拿到資源」這一半**【有人做】**：FlowPrefill（2602.16603）在 operator 邊界協作式搶佔，阻塞 <4.5 ms，
  但它的目標是 prefill 之間的 HoL blocking、不切 SM；MuxWise 用 layer-wise prefill。

### 4.5 KV cache 與記憶體容量怎麼分
- 共同做法：**一份權重＋一個共享 KV pool**（semi-PD 常駐 process＋IPC、MuxWise in-place RadixCache、Bullet IPC＋atomic lock、RAPID-Serve 只由 decode 管 block）。
  所以「容量切分」被設計成不需要。Nexus 用 KV 使用率 >70% 觸發模式切換。
- 把 HBM 容量當成 P、D 之間的可調資源（例如 prefill 大批吃掉 KV、迫使 decode preempt）並與 SM 比例聯合決策：
  **【針對性搜尋沒找到】**（`KV cache memory capacity partition between prefill and decode same GPU co-located HBM allocation LLM serving`，1 次）。
  實務重要性**未查證**（可能只在長上下文＋高負載才顯著）。

### 4.6 多租戶（多個模型共卡）
- **【有人做】**：MuxServe（2024）多模型＋P/D 拆開共置。
- 2025–26 這一波 green context／libsmctrl 動態切分的同卡 PD 系統：**【我讀的這幾篇沒做】**多模型；
  搜尋 `multi-tenant multiple LLMs prefill decode SM partitioning GPU spatial sharing 2025 2026` 1 次只回到 MuxServe。
  「兩個 tenant 各自做 PD、上面再有一層 tenant 間的 SM／功耗分配」這種階層式組合：**【針對性搜尋沒找到】**（同一查詢）。

### 4.7 MoE
- **【有人做】**：Bullet（Qwen3-235B-A22B-FP8）、MuxWise（Qwen3-235B on H200）、semi-PD（DeepSeek-V2-Lite／V3）、RAPID-Serve（Mixtral）、ExpertPlex（專門做 MoE）。
- 不是漏洞；但「MoE decode 對 SM 位置敏感」（使用者 M11：MoE +31～43%）沒在這些論文中出現：**【我讀的這幾篇沒做】**。

### 4.8 長上下文
- 部分做了：RAPID-Serve LooGLE（~20K）、MuxWise LooGLE＋Mooncake（重用約 50K KV token）、Nexus Long Data Collections（平均輸入 ~5.9K）、semi-PD LongBench、Bullet profiling 到 32K。
- 128K 以上：**【我讀的這幾篇沒做】**。

### 4.9 Speculative decoding／MTP
- LMSYS PD-Multiplexing blog **明列 MTP／speculative decoding 為 future work**（需要不同的排程與分區）。
- 同卡 PD 切分＋spec decoding：**【針對性搜尋沒找到】**（`speculative decoding draft target model SM partition green context same GPU concurrent`，1 次）。
  相近的是 SpecStream（draft／target 同卡共置，機制未查證），不是 P/D。

### 4.10 AMD 與非 NVIDIA 硬體
- **【有人做】**：RAPID-Serve 在 MI300X 上用 CU mask 做同卡 PD。Bullet、MuxWise 只提可移植 API。
- **APU／iGPU（CPU 與 GPU 共用 LPDDR 頻寬與功耗預算）上的同卡 PD**：**【針對性搜尋沒找到】**
  （`AMD APU iGPU LLM inference prefill decode concurrent CU masking Strix Halo`，1 次；只找到 NPU＋iGPU 並行時記憶體匯流排飽和的部落格觀察）。
- 消費級 NVIDIA：AgentServe（A5000、5090）。Blackwell 資料中心卡上的同卡 PD 系統：**【我讀的這幾篇沒做】**（DuoPD 只有 B200 頻寬量測；GC-MoE 在 B300 但不是 PD）。

### 4.11 SLO 尾延遲
- 大多報 P90／P99；但各自承認尾端弱點：Nexus（ArXiv P95 TBT、Mixed 尾端 TTFT）、MuxWise（prefill SLO 不直接保證）、RAPID-Serve（跨卡分離 p95 ITL 低約 2×）。
- 尾延遲與**時脈瞬降**（使用者 M6c：p99 尾巴＝時脈瞬間掉到 ~1,100 MHz）的關係：**【我讀的這幾篇沒做】**。

### 4.12 與 chunked prefill 的公平比較、彼此之間的比較
- chunk size 多半只試一到三個值（Drift 512、Bullet 1024／2048、RAPID-Serve 三種、DuetServe SGLang 預設）；LMSYS blog 有為了滿足 ITL SLO
  把 chunk 降到 1024 以下。「針對每個 SLO 把 chunked prefill 調到最佳後再比」：**【我讀的這幾篇沒做】**（沒有系統性掃描）。
- **沒有一篇拿 POD-Attention（或 FlashInfer POD API）強化過的 chunked prefill 當 baseline**：**【我讀的這幾篇沒做】**。
- Drift v1 的 TTFT 目標只套用在自己身上（論文自述）。
- 同卡切分系統之間的正面對比幾乎沒有：DuetServe 沒比 Nexus／Drift；MuxWise、Bullet 彼此沒比（讀到的部分）；只有 ExpertPlex 比了 PDMux（MuxWise）。
  ⇒ 「同一套 harness 下 semi-PD／MuxWise／Bullet／DuetServe 誰好、在什麼 workload 下」是**【我讀的這幾篇沒做】**。

### 4.13 可重現性
- 有程式碼：Bullet、semi-PD、MuxWise（artifact branch＋Zenodo）、SGLang PD-Multiplexing PoC、MuxServe、NanoFlow。
- 沒找到：Nexus、DuetServe（各搜 1 次）；RAPID-Serve、AgentServe、ExpertPlex **未查證**。
- 可用性風險：SGLang PD-Multiplexing 只在 PyTorch 2.6 重現（blog）；使用者 S2 在 nano4 上遇到 `no attribute gpu_id`，要補 fallback 才跑得通。
  libsmctrl 依賴 driver 內部結構，對 CUDA 13.0 driver 的支援**未查證**。

---

## 5. 專題切入點（3～5 個）

共同前提（**已在使用者帳本上實證**，不是推測）：H200（nano4）上 Green Context 與 MPS 都能不用 root 跑（M0／M8）；
LD_PRELOAD shim 能攔到含 cuBLAS 的 launch（M4）並做透明 vGPU（M8c，CUDA Graph 尚未重導）；SGLang pdmux 修補後可跑（S2c）。
**未查證**：H200 上調功耗上限／鎖時脈是否需要 root（一般 `nvidia-smi -pl`／`-lgc` 需要管理權限，但這台叢集的設定沒確認）；
8060S（gfx1151）的 per-stream CU mask 是否支援（使用者說已有 `HSA_CU_MASK` 工具，建議第一天先跑一個 mask 生效驗證）；
libsmctrl 對 CUDA 13.0 的支援。

### 切入點 A：功耗／熱預算感知的同卡 PD 切分（推薦度：高）
- **補的漏洞**：4.3（目前沒搜到同卡 PD × 功耗／溫度）＋ 4.11 的尾延遲與時脈瞬降。
- **做法**：P、D 分別用 SM 切開後，加上第二個控制量——對 prefill 做 launch pacing（shim 內限速，使用者 M9 已有 pace 比 pause 多 7% 的結果），
  讓整卡留在 cap 下、保住 decode 的 ITL；用 kernel 功耗帳本做每個 phase 的功耗歸屬。比較「只調 SM 比例」vs「SM 比例＋prefill 功耗額度」。
- **硬體**：H200 不用 root 可做（觀測用 NVML 讀數、執行器用 shim pacing，不需要設 cap）；若能設 cap 則多一個執行器（未查證）。
  AMD iGPU 有 root，可直接調功耗上限做對照（AMD APU 的 power limit 介面**未查證**）。
- **最接近**：2609.11133 附錄 A（共置但整卡）、GreenLLM／VoltanaLLM（分階段 DVFS，跨卡）、MuxWise／Bullet（只切 SM）。撞題風險：**低～中**。
- **注意**：這是 vPower 現有主軸（「SM 切分隔離了運算，沒有隔離功耗」）的延伸，不是新方向；好處是 M4／M5／M9 的 shim、帳本、pace 控制器可直接沿用。
- **風險**：2605.11999 說 decode 本來就不到 cap 一半，cap 主要被 prefill 撞到；要先在真實 serving（不是 microbench）上證明共置時 cap 會真的影響 ITL／TTFT。

### 切入點 B：多租戶階層式切分——「每個 vGPU 內部再做 PD」（推薦度：高，最貼虛擬化課程）
- **補的漏洞**：4.6（2025–26 的動態同卡 PD 都是單模型；多模型只有 2024 的 MuxServe）。
- **做法**：兩個（或以上）模型共卡，外層用透明 vGPU（使用者 M8c 的 shim）分配每個 tenant 的 SM／功耗額度，內層每個 tenant 做 P/D 切分；
  研究兩層控制迴路如何不打架（例如 tenant A 的 decode 與 tenant B 的 prefill 共置比同 tenant P＋D 更好？），以及 tenant 間的隔離保證（SLO、功耗）。
- **硬體**：H200 不用 root 可做（Green Context＋shim 已驗證）；AMD iGPU 可做小模型版本。
- **最接近**：MuxServe（多模型＋PD 共置，但 2024、非動態 green context）；使用者 M15（兩個頻寬型 tenant 擺放）；
  Die-scaling 的跨應用結果（green context 分配順序在 H200 造成最多 1.18× 差異、最後一個 context 常拿到 random SM）直接影響 tenant 間公平性，要納入設計。
  撞題風險：**中**（MuxServe 精神相近，需清楚區分「階層式動態切分＋隔離」）。
- **風險**：工程量大（兩個 serving engine 共卡、CUDA Graph 重導尚未完成）；可先用兩個 SGLang process＋MPS／green context 做最小版本。

### 切入點 C：重切「生效延遲」的量測與縮短（推薦度：中）
- **補的漏洞**：4.4（切換 API 很快，但新分區要等正在跑的 kernel／layer／graph 結束才生效；沒看到有人量這個分布）。
- **做法**：在 MPS、Green Context、（AMD）CU mask 三種機制上，量「控制器決定 → decode 實際拿到 SM」的延遲分布，含 CUDA Graph 與長 prefill kernel 的情況；
  再用 shim 把 prefill 的大 kernel 切小（或強制 layer 邊界讓出）來壓低生效延遲，看 TBT 尾端改善多少。
- **硬體**：H200 不用 root 可做；AMD iGPU 可做 CU mask 的對照（graph 後不能改 mask 的限制要先驗證，RAPID-Serve 是在 MI300X 上講的）。
- **最接近**：ExpertPlex（持久 kernel、有界搶佔，只在 MoE 專家層）、FlowPrefill（operator 邊界協作式搶佔 <4.5 ms，不切 SM）、
  MuxWise（layer-wise prefill）、Bullet（4.1 µs 切換）。撞題風險：**量測部分低～中；「切細 prefill」的改善部分中～高**（FlowPrefill 已做 operator 級）。
  建議把貢獻放在「SM 重切的生效延遲」這個量測與它對 TBT 尾端的影響，改善手段直接借用 FlowPrefill／MuxWise 的切法當對照。
- **優點**：量測型專題，風險低、一定有結果；可延伸成切入點 A／B 的基礎設施。

### 切入點 D：APU／iGPU 上的同卡 PD（推薦度：中，視 8060S 的 CU mask 支援而定）
- **補的漏洞**：4.10（AMD 只有 MI300X 的 RAPID-Serve；APU 上沒搜到）。APU 特有：CPU 與 GPU 共用 LPDDR 頻寬與功耗預算，
  decode 的頻寬瓶頸更嚴重、prefill 的功耗會擠壓 CPU。
- **做法**：用 `HSA_CU_MASK`／`hipExtStreamCreateWithCUMask` 在 8060S 上切 P/D，跑小模型（3B–8B），研究在統一記憶體下 SM 切分是否還有效益、
  頻寬干擾是不是比獨顯更大（RAPID-Serve 在 MI300X 只量到 2–5%）。
- **硬體**：AMD iGPU（有 root，可同時調功耗）。H200 不需要。
- **最接近**：RAPID-Serve（MI300X）、AgentServe（消費級 NVIDIA、llama.cpp）。撞題風險：**低**。
- **風險**：gfx1151 上 vLLM／SGLang 的 ROCm 支援程度與 per-queue CU mask 是否生效**未查證**；可能要退到 llama.cpp（AgentServe 就是這樣做）。

### 切入點 E：同卡 PD＋speculative decoding／MTP（推薦度：中低）
- **補的漏洞**：4.9（SGLang 團隊列為 future work；沒搜到論文）。三方分區：prefill、draft、verify，各自運算／頻寬特性不同。
- **硬體**：H200 不用 root 可做（SGLang 有 EAGLE／MTP；與 pdmux 能否同開**未查證**）。
- **最接近**：LMSYS PD-Multiplexing roadmap、SpecStream（draft／target 共置）。撞題風險：**中～高**（SGLang 上游很可能自己做，時程難預測）。

### 不建議當主題：依 GPC／實體位置擺放 PD
- 理由：Die-scaling（2609.24270，MuxWise 同組＋NVIDIA，ASPLOS '27）已涵蓋「SM 實體位置影響同卡 PD」並報 H200 decode +14.3%，
  也已報 GPC 內 L2 Xbar 頻寬競爭（M10 的機制）；
  使用者自己的 S3 在真實 SGLang pdmux 上量到擺放無差異。可以當切入點 A／B 裡的一個控制維度（M13 在 MoE 重的 decode 有 −10.7%），不宜單獨成題。

---

## 6. 搜尋紀錄（供補查）

standard：semi-PD／Drift／Nexus／DuetServe／Bullet／POD-Attention／NanoFlow／Adrenaline 各 1 次；
`intra-GPU prefill decode co-location SM partition 2026 arXiv LLM serving`；`AMD CU masking LLM inference prefill decode spatial partition MI300`；
`LLM serving prefill decode same GPU power cap frequency DVFS SM partition`；`MIG prefill decode disaggregation single GPU LLM serving`（無 MIG 結果）；
`speculative decoding draft target model SM partition green context same GPU concurrent`；`multi-tenant multiple LLMs prefill decode SM partitioning ...`；
`L2 cache interference memory bandwidth partitioning ...`；`CUDA green contexts characterization overhead SM granularity Hopper ...`；
`AMD APU iGPU LLM inference prefill decode concurrent CU masking Strix Halo`；`KV cache memory capacity partition ...`；`thermal throttling co-located ...`；
`per-GPC memory bandwidth limit SM placement spread across GPCs bandwidth H100 H200 microbenchmark`；
GitHub：semi-PD、Nexus、DuetServe；發表處：Sarathi／Splitwise／LoongServe／MuxServe。
另外直接讀了搜尋結果中出現的 2607.28824、2609.24270、2609.11133、2611.04222、2602.16603、2610.37810（摘要）。
extended：`spatial multiplexing prefill decode within one GPU SM partitioning LLM serving system 2026`；
`"prefill" "decode" "green context" OR "libsmctrl" OR "SM masking" LLM serving arXiv 2026`；`power cap energy colocated prefill decode ...`。

NVIDIA Green Context 官方文件（CUDA 13.3 programming guide §4.6）：CC 9.0 每分區最少 8 SM、須為 8 的倍數
（`CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING` 可降到 2 的倍數）；已切的 resource 不能就地重切，要重建 descriptor 與 context；
**不保證**不同 green context 的工作真的並行；只切 SM 與 work queue。
https://docs.nvidia.com/cuda/archive/13.3.1/cuda-programming-guide/04-special-topics/green-contexts.html

---

## 7. 同卡 PD 圈外：虛擬化／GPU 多租戶怎麼處理記憶體干擾（2026-12-03 補查）

> 第 1～6 節只查同卡 PD 論文。本節補「虛擬化與 GPU 多租戶」這條線，回答「頻寬干擾除了分配還能怎麼處理、記憶體能不能切」。
> 標記：【讀摘要】只讀 abstract／搜尋摘錄；【讀全文】由讀取代理讀 HTML 全文（SGDRC 的 §5 之後只讀到模型摘要，數字要回原文核對）。

### 7.1 虛擬化的標準做法（CPU 端，概念來源）
- **監測→致動器→控制器→放置**四層：
  - 監測：Intel RDT 的 MBM。
  - 致動器：硬體有 CAT／MBA、ARM MPAM；軟體有 MemGuard（RTAS'13，每週期頻寬預算＋節流、可回收）與 page coloring（PALLOC 切 DRAM bank）。
  - 控制器：Heracles（ISCA'15）、PARTIES（ASPLOS'19）——依延遲敏感服務的 SLO 餘裕收放批次工作的資源；沒有 MBA 時用核心數間接限頻寬。
  - 放置：Bubble-Up（MICRO'11）。
- 這些是記憶中的經典文獻，本輪沒有重讀。

### 7.2 GPU 上的對應

| 類別 | 系統 | 做法 | 用在 PD 嗎 |
|--|--|--|--|
| 硬體切分 | MIG | 每個 instance 有自己的 SM、L2、HBM 頻寬；靜態、最多 7 份、要 root | Die-scaling 用兩個 MIG 半卡＋改 driver 跨 instance 映射做 PD（見 7.3） |
| 軟體記憶體 coloring | FGPU（RTAS'19，CMU）【讀摘要】 | 逆向 L2／DRAM 映射＋page coloring，SM 與頻寬都切；靜態 | 否 |
| 軟體記憶體 coloring＋動態 | **SGDRC（PPoPP'25，2407.13996）**【讀全文】 | VRAM channel coloring（P40／A2000 上 1～2 KiB 粒度，DNN 學 hash，約一個月蒐集樣本）＋libsmctrl「tidal」SM mask；LS／BE 兩類；**bimodal tensor**：BE 沒跑時 LS 用全部 channel、共置時記憶體綁的 tensor 換到 LS 那份；改 nvidia-uvm 約 2K LOC（shadow page table）；kernel 陣列索引要改寫，不支援閉源 kernel（cuBLAS／cuDNN／CUTLASS） | 否；**沒評估 Hopper**，自述 A100／H100 的 L2 混合 UMA／NUMA，要改 |
| 依 kernel 類別排程 | Orion（EuroSys'24，ETH）【讀摘要】 | 攔截 kernel launch，依 operator 的計算／記憶體需求，只讓互補的 BE kernel 跟高優先權 kernel 並行；離線 profile | 否 |
| 同上＋SLO | Mosaic（2610.07504）【讀摘要】 | 建在 Orion 上，kernel 級干擾預測做 admission control，以 p99 slowdown 容忍度當 SLO | 否 |
| 搶占＋切片 | Tally（ASPLOS'25，2410.07381）【讀摘要】 | kernel slicing＋preemption，profile 導引；推論 p99 平均只多 7.2%（TGS 是 188.9%） | 否 |
| 其他 | REEF（OSDI'22）、LithOS（SOSP'25）、DetShare（2603.15042）【讀摘要】 | 搶占／thread-block 級排程／LC kernel 優先 | 否 |
| 頻寬節流 | BWLOCK++（1712.08738）【讀摘要】；ISPASS'21（Binghamton）主張在 memory controller 做頻寬保留 | CPU↔GPU SoC 的頻寬鎖；GPU 租戶之間沒有現成的軟體 MemGuard | 否 |
| 廠商現況 | NVIDIA Dynamo 文件【讀摘要】 | MPS、dmem controller 都**不切 DRAM 頻寬**；MPS thread % 是上限不是保留 | — |

### 7.3 H200 的記憶體能不能切：Die-scaling（2609.24270）【讀全文】
- H200 的 L2／HBM 分成 **2 個記憶體親和分區**（local／remote）：
  - HBM 延遲約 490 對 655 cycles。
  - L2 延遲約 309 對 466 cycles。
  - remote 資料會複製進 local L2，有效 L2 只剩物理容量的 65.8%。
- 分區由實體位址 16 個 bit 的 XOR 決定，最低是 bit 12，所以**粒度 4 KB**。用延遲探測約 10 秒就能還原，不需要 root。
- 它的 PD 實驗：
  - 做法是 MIG 半卡＋改 driver 以 64 KB 交錯映射，再加 Green Context 放 SM（64／56）。
  - 「NUMA 對齊」比「只對齊 cluster」讓 decode 吞吐 +14.3%（H200）。
  - 這是 locality 收益，**沒評估租戶之間的頻寬隔離**。
- 限制：
  - 直接由 driver 配置只支援 Blackwell 以後。
  - H200 走間接 remapping，有位址計算開銷（GroupGEMM 樣本佔比 25.96% → 35.04%）。

### 7.4 對本專題的含義（推論）
- **記憶體可以切，但在 H200 上只切得成兩份。**
  - 兩個 phase 各拿一個分區，就是各拿約一半的 HBM 頻寬，而且不是 work-conserving。
  - decode 在 40 SM 單跑就能吃約 3 TB/s（v6），超過半卡的頻寬。
  - 所以純 50／50 切分預期 decode 損失會大於現在共用時的干擾：serving 等級約 11%，真實 MoE 負載 ×1.15～1.33。
- **使用者空間做不到乾淨的 coloring。**
  - CUDA VMM 的映射粒度是 2 MB，一個 2 MB 頁裡兩種顏色各佔一半。
  - 要讓 tensor 只落在一個分區，必須在 kernel 裡做 4 KB 級的索引重映射（SGDRC／Die-scaling 的做法），或改 driver。nano4 沒有 root，所以只剩改 kernel 這條路。
  - 權重是兩邊共讀的，要隔離就得各放一份：30B FP8 約多 30 GB，KV 空間跟著減少。
- **比較可能划算的是 SGDRC 式的「部分 coloring＋bimodal」。**
  - 只把 decode 的 KV（和 decode 那份權重）放進 decode 分區，prefill 仍然交錯使用兩邊。
  - prefill 不在跑時，decode 照樣用全部頻寬（若有第二份資料）。
  - 這是**同卡 PD 圈沒人做、SGDRC 也沒在 Hopper 上做過**的空白；但工程量大，收益未知。
- **低成本閘門（建議，尚未執行）**：單卡 microbench，用 Die-scaling 的延遲探測還原 4 KB 分區位元，讓自寫串流 kernel 依顏色索引，量三件事：
  1. 單一分區的頻寬上限（是否約一半）。
  2. 兩邊分在不同分區時的干擾是否接近 0。
  3. 對照現在交錯共用時的干擾（911704 的 pstr／pmoe 臂）。
  
  若 (1) 的損失大於 (3) 的干擾，靜態切分就判否；只在 (2) 很乾淨時才考慮部分 coloring。

### 7.5 來源
- FGPU：https://www.ri.cmu.edu/publications/fractional-gpus-software-based-compute-and-memory-bandwidth-reservation-for-gpus
- SGDRC：https://arxiv.org/abs/2407.13996
- Die-scaling：https://arxiv.org/abs/2609.24270
- Orion：https://github.com/eth-easl/orion 、https://fotstrt.github.io/publication/2024-orion
- Mosaic：https://arxiv.org/pdf/2610.07504
- Tally：https://arxiv.org/abs/2410.07381
- LithOS：https://arxiv.org/html/2504.15465v1
- DetShare：https://arxiv.org/html/2603.15042v2
- BWLOCK++：https://arxiv.org/pdf/1712.08738.pdf
- ISPASS'21 頻寬保留：https://www.cs.binghamton.edu/~kang/ispass21.pdf
- NVIDIA Dynamo MPS 文件：https://docs.nvidia.com/dynamo/latest/many-model-serving/per-gpu-compute-and-memory-limits-with-mps
- 映射逆向：https://arxiv.org/pdf/2611.13860

---

## 8. 新穎度查核：同卡、不切 SM、依 SLO 餘裕動態切換 phase 優先權（2026-12-04 補查）

> 本節只上網查與讀本機文件（0 SU）。待查架構：單一 GPU、單一 process、兩條 CUDA stream，**不切 SM、整卡 work-conserving 共用**；
> 每一步依 decode 請求的 TPOT 餘裕決定誰優先：餘裕大時 decode 讓出一步／prefill 拿高優先權，逼近門檻才保護 decode。
> 動機：我們的 PD 系統未達標請求 100% 卡在 TTFT、TPOT 只用到門檻 70～79%。
>
> 標記：【全文在手，讀摘要＋命中段落】＝PDF 已用 pdftotext 轉出，但只讀摘要、前言與 grep 命中的段落；【讀前 100k 字元】＝WebFetch 只讀到 HTML 前 100k 字元（尾段多為附錄／參考文獻）；
> 【讀摘要】＝只讀 abs 頁；【搜尋摘要，未查證】＝只看到搜尋引擎摘要。「沒找到」都寫成「針對性搜尋沒找到（查詢字串）」，不等於沒人做。

### 8.1 結論先講

**撞題風險要分層判，不能給單一等級：**

| 層 | 風險 | 理由 |
|---|---|---|
| 觀察（decode 餘裕過剩、TTFT 才是瓶頸） | **高（已有人發表）** | FairBatching 原文：decode 總進度領先 TPOT 目標 ≥1,000 token，同時 prefill 週期性違反 TTFT |
| 政策（依每請求 TPOT 餘裕決定 decode 讓不讓 prefill，緊時才保護 decode） | **高** | FairBatching（每步：緊急 decode > prefill > 非緊急 decode）、EcoServe（saved TPOT 拿來中斷 decode 跑 prefill）、Festina（Slack Consumption Ratio 單一優先佇列，混批）、Bullet（TPOT 達標就把 SM 給 prefill、必要時暫停 decode） |
| 「方向相反」（偏向 prefill） | **高，不能當新穎點** | Bullet §3.3.2「prefill phase is prioritized … unless TPOT is compromised」、DuetServe「naturally favors allocating more SMs to the prefill task」、Nexus 的 prefill-prioritized 模式，都已經是偏 prefill；MuxWise 才是明確 decode 優先 |
| 「不切 SM、整卡共用」 | **中** | RAPID-Serve overallocate（P、D 都給 100% CU 讓硬體仲裁）、semi-PD 允許 x+y>100%、ExpertPlex 量過 stream priority；但都不是「以餘裕驅動」 |
| **組合**：不切 SM 的兩條並行 stream＋每步依每請求累積餘裕做 phase 讓出／優先權反轉 | **低～中** | 針對性搜尋沒找到完全相同者（見 8.9）；FluidPD 的 prefill 是夾在 decode step 之間、跨卡分離情境，也不是並行 stream；最接近的三篇各缺一塊（8.2） |

一句話：**政策本身不新，新的是「致動器」**——把已知的 slack-driven phase 讓出，從「混批內的 token 預算」（FairBatching／Festina／Niyama／SLOWEAVE）、
「整個 instance 的時段切換」（EcoServe）或「SM 比例」（Bullet／AgentServe／semi-PD）搬到「不切 SM 的並行 stream 優先權＋decode 讓出一步」。

### 8.2 最接近的三篇與差異

1. **FairBatching**（arXiv 2510.14392v1，2025-10，SJTU Haibo Chen 組；發表處未列）【讀前 100k 字元】https://arxiv.org/html/2510.14392v1
   - **觀察與我們相同**：Qwen3-14B（TTFT 500 ms、TPOT 50 ms、中負載）下「the aggregate progress of all decode tasks is at least 1,000 tokens ahead of the TPOT target」，
     同時「prefill tasks periodically fall behind their TTFT targets, even when the decode tasks have substantial headroom」。
   - **政策幾乎相同**：每個 token 的截止時間 `token_ddl_{i,j} = arrival_i + ttft_slo + tpot_slo × j`（絕對時間表；**推論**：decode 領先時餘裕會累積，論文摘錄稱之為 next-token deadline，沒明講累積）；
     餘裕 < `init_time_budget + min_tpot_slo` 為緊急；每步依序放「緊急 decode → prefill → 非緊急 decode」，非緊急 decode 放不下就**跳過這一步**。
   - **差異**：單一混批（vLLM v0.10.1.1、Sarathi 式 time budget），prefill 與 decode 在同一次 forward 裡；**沒有兩條 stream、沒有並行、沒有 GPU 優先權**；
     預算用離線線性模型估批次時間。我們的差異只在致動器與執行模型（並行 stream、work-conserving、讓出的是一次 decode launch）。
   - 硬體：A800、H20；vs vLLM-sarathi P99 TTFT 2.29× 低、單節點 goodput +20.0%（vanilla）／+90.1%（PAB）。

2. **EcoServe**（OSDI '26，SYSU Jiangsu Du 等；題名「Efficient LLM Serving on Commodity GPU Clusters with Data-Reduced Cross-Instance Orchestration」）
   【全文在手，讀摘要＋命中段落（§3.1–3.3、Algorithm 1）】https://www.usenix.org/system/files/osdi26-du.pdf ・https://github.com/MLSysU/EcoServe
   - **機制**：instance 內 *temporal disaggregation*（prefill、decode 輪流佔整個 instance 的時段）；decode 比 TPOT 快時累積 **saved TPOT**
     （Algorithm 1：`saved_tpot ← L × S_TPOT − (current_time − r.first_token_time)`，取 mean），「which can then be leveraged to interrupt decodes for prefills
     without violating TPOT requirements」；mean saved TPOT ≥ 待做 prefill 總時長才把請求派進該 instance。
   - §3.3：instance 排程器「its scheduling policy prioritizes prefills」——持續跑 decode，收到上層派來的新請求就切到 prefill；
     saved TPOT 在每次 prefill–decode 切換時於 instance 內累積、由進來的 prefill 消耗。
   - **差異**：(a) 是**時段互斥**的切換（一個 instance 同時只在 prefill 或 decode 時段），不是並行 stream；(b) 餘裕訊號（instance 內平均 saved TPOT）
     用在 macro-instance 排程器的派送檢查（Algorithm 1），instance 內的規則是「有新請求就切 prefill」，不是每一步依每請求餘裕決定 phase 優先權；(c) 目標平台是無高速互連的 L20 叢集。概念上和我們的「decode 先跑快存下餘裕，再花掉給 prefill」相同，**必引**。

3. **Bullet**（ASPLOS '26，arXiv 2504.19516v4）【讀前 100k 字元】https://arxiv.org/html/2504.19516v4
   - §3.3.2「When provisioning resources, prefill phase is prioritized and provisioned with more SMs unless TPOT is compromised」；
     「In extreme cases of high request load, the decode phase would be temporarily suspended」（條件是 TPOT SLO 仍滿足）；
     §4.3.1 burst 時「Bullet adaptively sets the number of prefill SMs to use full GPU, and may temporarily delay decode requests」。
   - Algorithm 1：`P90(tpot) ≤ Γd → ReduceDecodeSM`；**訊號是聚合 P90 TPOT，不是每請求餘裕**；致動器是 libsmctrl SM mask（重切 4.1 µs）；prefill 依 layer、decode 依 step 決策。
   - **差異**：Bullet 已經是「decode 有餘裕就偏 prefill、甚至暫停 decode」，只是用切 SM 與聚合統計；我們是不切 SM、每請求累積餘裕、stream 優先權。

**同列次近（需引用、需區分）：**
- **Festina**（arXiv 2606.30391，ATC '26 已收）【讀前 100k 字元】https://arxiv.org/html/2606.30391 ：PD 共置於**同一混批**（MPS 切的是共卡的不同模型，不是 P／D：
  「leverages MPS to allow multiple LLMs to share the same GPU」；local scheduler 有「a single priority queue containing both runnable decodes and pending prefills」）、
  Slack Consumption Ratio `Score = Latency(task) / (Slack_task − β·Age_task)`（decode β=0、prefill β=1），單一優先佇列依 Score 由高到低填批；
  「prioritizes decodes when TBT slack is tight, yet elevates prefills as their TTFT deadlines approach」。目標是省能源（頻率＋SM），不是 TTFT。
  **政策形式最像 EDF／LLF 的版本**，致動器是混批的批次組成（屬 FairBatching 同類），不是 SM 比例。
- **AgentServe**（arXiv 2603.10342）【讀前 100k 字元，見 §2.1 卡片】：TPOT 回授雙向（高於上門檻縮 prefill 預算、提高 decode SM 下限；低於下門檻反向放寬），
  有 deadband；Green Context 10% 一階。是「餘裕大就放給 prefill」的回授版，但用聚合 step TPOT＋切 SM。
- **semi-PD**（§2.1 卡片）：每 window 依實測 TTFT／TPOT 往違反方向加 SM，秒級、MPS。
- **SLOWEAVE**（arXiv 2609.07883v1，2026-09，北理工等）【全文在手，讀摘要＋§3＋Limitations】https://arxiv.org/pdf/2609.07883 ：每個 active decode 有 next-token deadline，
  預算 `B_t = max(0, min_i d_i − s_t)`，選「預測聯合迭代能在最早截止前完成」的最大 prefill chunk；**decode 從不讓出**（放不下就 decode-only）；混批。
  自承只假設共用 TPOT、每步一個 chunk。8×A100、8×H100。
- **Niyama**（arXiv 2503.22562v1，Microsoft Research India）【讀前 100k 字元】https://arxiv.org/html/2503.22562v1 ：
  「maximize the chunk size for the prefill request by exploiting any available slack in the deadlines of the requests being currently serviced」；
  每批含所有 decode＋一個 prefill chunk，**decode 不被延後**；混批。（搜尋摘要稱 QoServe 為 ASPLOS '26 版本，https://www.microsoft.com/en-us/research/wp-content/uploads/2025/10/QoServe_CC_final_v2.pdf ，未查證是否同一篇。）
- **Andes**（arXiv 2404.16283v2）【讀前 100k 字元】https://arxiv.org/html/2404.16283v2 ：QoE-aware 搶佔排程，token buffer 已領先使用者閱讀速度的請求
  （「has accumulated enough tokens for the user to consume, leading to a lower potential QoE gain」）會被搶佔讓出批次位置；vLLM 內的請求選擇，非 stream／SM。
- **TokenFlow**（arXiv 2510.02758，EuroSys '26）【搜尋摘要，未查證】https://arxiv.org/abs/2510.02758 ：依 buffer 水位與消耗速度搶佔，Andes 的後繼。
- **FlowPrefill**（arXiv 2602.16603，§2.4 卡片）：operator 邊界協作式搶佔＋slack-aware EDF；不切 SM；但在 prefill instance 內，不是 decode 讓 prefill。
- **ExpertPlex**（§2.4 卡片）：microbench 中 **stream priority 讓 decode 慢 13.79×**——這是「用 stream priority 當致動器」的直接反證據，
  我們必須正面處理（我們只在 decode 有餘裕時才把優先權給 prefill，且有逼近門檻就收回的保護）。

### 8.3 同卡 PD 系統逐篇：控制器訊號、能否偏 prefill、粒度

| 系統 | 控制訊號 | 能否偏向 prefill／讓 decode 讓出 | 致動器 | 決策粒度 | 來源 |
|---|---|---|---|---|---|
| Bullet | 聚合 P90 TPOT／TTFT＋預測延遲 | **能**：prefill 優先、TPOT 達標就減 decode SM，極端時暫停 decode | libsmctrl SM mask | prefill 每 layer、decode 每 step | 【讀前 100k 字元】https://arxiv.org/html/2504.19516v4 |
| MuxWise（Drift） | 最壞情況延遲預測 | **否**：「reserves best-fit SMs to satisfy decode SLOs based on the worst-case estimation」、「prioritizes launching the decode iteration」；slack 只出現在 prefill 搶佔 | Green Context，16 SM 一階 | 每個 prefill batch 結束與每個 decode iteration 結束 | 【讀前 100k 字元】https://arxiv.org/html/2504.14489v3 |
| Nexus | **KV 使用率**（70% 門檻切 prefill／decode 優先模式）＋成本模型 slowdown 係數 α=1.3、β=1.1 | 能（prefill-prioritized 模式），但**不看 TBT 實際餘裕**；decode FCFS | Green Context | 每 iteration（次秒級），變動 >δ 才重切 | 【讀前 100k 字元】https://arxiv.org/html/2507.06608v5 |
| DuetServe | 全域 TBT 上限＋roofline 預測 | 「naturally favors allocating more SMs to the prefill task … minimal SMs required for decode」；decode 不跳步；先試不切 | libsmctrl，TPC 一階；look-ahead k 步 decode | 每 iteration | 【讀前 100k 字元】https://arxiv.org/html/2511.04791v2 |
| semi-PD | 每 window 實測 TTFT／TPOT | 雙向（往違反方向加 SM） | MPS SM % | 每 window_size 個 iteration | 本檔 §2.1【原文 v1】 |
| AgentServe | step 級 TPOT 上下門檻（deadband） | 雙向；TPOT 低就放寬 prefill 預算、降 decode SM 下限 | Green Context 10% 一階 | 每 step 回授 | 本檔 §2.1 |
| RAPID-Serve | 離線 profile | decode 輕載時 P、D 都給 100% CU（overallocate） | CU mask | 依 batch size | 本檔 §2.1 |
| Festina | 每 task Slack Consumption Ratio | 依公式推論可以（論文未明述規則） | 混批（MPS 只切共卡模型）＋頻率 | 每 epoch | 【讀前 100k 字元】https://arxiv.org/html/2606.30391 |

**要點**：
- 以「**每請求餘裕**」為訊號、P／D 同卡的系統：Festina（混批）與 FairBatching（混批，見 8.4）；**切 SM 或並行 stream 類**的同卡 PD 系統裡沒有一個用每請求餘裕。Bullet／semi-PD／AgentServe 用聚合 TPOT；MuxWise／DuetServe 用預測值對全域門檻；Nexus 用 KV 使用率。
- 「把資源反過來偏向 prefill」：Bullet、DuetServe、Nexus、AgentServe 都做得到，**不是新點**。
- 粒度：Bullet µs 級重切、每 layer／step；MuxWise、DuetServe、Nexus 每 iteration；semi-PD 每 window；我們每 step。粒度也不是新點。

### 8.4 請求層級 SLO／deadline 排程（不限同卡 PD）

| 工作 | 與「依 slack 決定 prefill vs decode」的關係 | 來源 |
|---|---|---|
| **FairBatching** | 每步依 next-token deadline 餘裕：緊急 decode > prefill > 非緊急 decode；非緊急 decode 可被跳過（**政策最接近**） | 見 8.2 |
| **SLOWEAVE** | 依最早 decode 截止決定 prefill chunk 大小；decode 不讓出 | 見 8.2 |
| **Niyama** | 依現有請求截止餘裕放大 prefill chunk；decode 不讓出 | 見 8.2 |
| **EcoServe** | 累積 saved TPOT 換 prefill 時段 | 見 8.2 |
| **Andes**／**TokenFlow** | token buffer 領先就搶佔 decode | 見 8.2 |
| **Kairos**（arXiv 2605.02329v3，單一作者 Qipeng Wang） | 跨卡分離；decode 端「slack-guided adaptive batching」：依每步時間與 TPOT 的差，把步長短的請求塞進餘裕；prefill 端 urgency 排序。**不是 phase 讓出** | 【全文在手，讀摘要＋命中段落】https://arxiv.org/pdf/2605.02329 |
| **FluidPD**（arXiv 2610.06917，2026-10） | 跨卡分離；decode worker 有餘裕時偷一段 prefill suffix（FluidToken），「runs as its own forward pass」夾在 decode step 之間；每步上限 `S_step = max{S : T_sfx(S) ≤ η(S_TPOT − T_iter(N,C))}`，看整批迭代時間，不看每請求餘裕；decode 不跳步。A100 | 【讀前 100k 字元】https://arxiv.org/html/2610.06917v2 |
| **SLOs-Serve**（arXiv 2504.08784，CMU＋Google） | multi-SLO DP 分配每批 token（chunked prefill＋可選 spec decoding）；偵測不可達 SLO 請求並延後 | 【搜尋摘要，未查證】https://arxiv.org/abs/2504.08784 |
| **Sarathi-Serve** stall-free | decode 優先、prefill 補滿 token 預算，等於固定保護 decode | 本檔 §2.2【摘要】 |
| **2508.01989**（Unifying aggregation／disaggregation） | 「latency shifting」把資源從達標請求移到有風險的請求；看起來是異質 instance，粒度未讀到 | 【讀摘要】https://arxiv.org/abs/2508.01989 |
| **ConfluxServe**（arXiv 2610.37810） | 同批內 P、D 用不同平行度；搜尋摘要稱依 TBT 算 deadline 前可用 prefill 容量並 EDF，abs 頁未證實 | 【讀摘要】https://arxiv.org/abs/2610.37810 |
| **SCORPIO**（arXiv 2505.23022） | TTFT guard（least-deadline-first）＋TPOT guard | 【搜尋摘要，未查證】https://arxiv.org/pdf/2505.23022v1.pdf |
| **Ascendra**（arXiv 2504.20828） | 動態平衡 decode 與新 prefill 的優先權 | 【搜尋摘要，未查證】https://arxiv.org/pdf/2504.20828 |
| Llumnix | 跨 instance 遷移、區分優先權與 SLO；abs 沒提 phase 或每請求 slack | 【讀摘要】https://arxiv.org/abs/2406.03243 |
| TetriInfer | P、D 分 instance＋固定 chunk＋兩層排程；abs 沒提 slack | 【讀摘要】https://arxiv.org/abs/2401.11181 |
| Aladdin | 請求擺放與 worker 供給，非每步 phase 優先權 | 【讀摘要】https://arxiv.org/abs/2405.06856 |
| DynamoLLM | 依 SLO 調 instance 數、平行度、頻率省能源；abs 沒提 phase 優先權 | 【讀摘要】https://arxiv.org/abs/2408.00741 |
| FlexLLM | 推論與 PEFT 微調 token 級混排；是否依 slack 收微調工作 abs 未說 | 【讀摘要】https://arxiv.org/abs/2402.18789 |

**這類最可能撞題的「chunked prefill／混批內依 slack 決定 chunk 或 decode 讓步」：已經有 FairBatching（讓步）與 SLOWEAVE、Niyama（chunk 大小）。**
我們的報告必須正面承認並說明為什麼不用混批（例如：混批下 prefill chunk 與 decode 綁在同一次 forward、受 chunk 粒度限制；我們是兩條 stream 並行、讓出的粒度是一次 decode launch）。

### 8.5 GPU 多租戶的 deadline／slack 排程

| 工作 | 做法 | 是否「依 slack 反轉優先權」 | 來源 |
|---|---|---|---|
| REEF（OSDI '22） | 即時 kernel µs 級搶佔 best-effort kernel；即時 kernel 旁塞 best-effort 工作 | **否**：固定兩級優先權 | 【搜尋摘要，未查證】https://www.usenix.org/node/280915 |
| Tally（arXiv 2410.07381） | 攔截 kernel launch，高優先權推論優先，best-effort 在閒置時用 slicing／preemption 塞 | **否**：固定優先權 | 【搜尋摘要，未查證】https://arxiv.org/abs/2410.07381 |
| DEFT（NSDI '23 poster） | 依每個 DNN job 的剩餘時間決定哪個 kernel 搶佔 | **是（最接近）**：剩餘時間驅動搶佔，但是多模型 DNN，不是 LLM phase | 【讀摘要】https://research.ibm.com/publications/deft-slo-driven-preemptive-scheduling-for-containerized-dnn-serving |
| Hummingbird（arXiv 2601.04071，2026-01） | SLO 導向 µs 級搶佔、收割閒置時間片 | abs 沒說用 slack；高／低優先權 | 【讀摘要】https://arxiv.org/abs/2601.04071 |
| Mosaic（arXiv 2610.07504，2026-10） | kernel 級干擾預測＋admission control，在整卡共置與切 SM 間選 | SLO 當限制條件，abs 沒說用 slack 定優先權 | 【讀摘要】https://arxiv.org/abs/2610.07504 |
| LithOS（arXiv 2504.15465） | TPC 排程、TPC stealing、kernel atomization | abs 沒提 SLO／slack | 【讀摘要】https://arxiv.org/abs/2504.15465 |
| Clockwork（OSDI '20，arXiv 2006.02464） | 利用可預測執行時間達成請求級 SLO | abs 沒細節 | 【讀摘要】https://arxiv.org/abs/2006.02464 |
| DARIS（arXiv 2504.08795） | 週期性軟即時 DNN 的 deadline-aware 時空排程，兩級優先權 | 未確認 | 【搜尋摘要，未查證】https://arxiv.org/html/2504.08795v1 |
| Strait（arXiv 2604.28175） | 雙優先權、建模傳輸與 kernel 干擾做 deadline-aware 決策 | 未確認 | 【搜尋摘要，未查證】https://arxiv.org/pdf/2604.28175 |
| Capodieci 等（RTSS '18） | 虛擬化車用 GPU 上的搶佔式 EDF | 是 EDF，但依硬體搶佔 | 【搜尋摘要，未查證】https://iris.unimore.it/retrieve/e31e1250-1bac-987f-e053-3705fe0a095a/RTSS18.pdf |

**要點**：GPU 多租戶這條線多數用**固定**高／低優先權（REEF、Tally、Hummingbird），以剩餘時間驅動的只有 DEFT（多 DNN）與 RTSS'18 EDF；
本節只做了兩次搜尋＋abs 層級閱讀，**覆蓋率低**，不能據此說「沒人做」。

### 8.6 經典即時排程的對應（概念來源，報告要引）

- **Dual Priority Scheduling**（Davis & Wellings，RTSS 1995，DOI 10.1109/REAL.1995.495200）【搜尋摘要，未查證全文】https://www.cs.york.ac.uk/rts/publications/Davis1995.html ：
  硬即時工作先以**低優先權**執行，到 promotion time 才升到高優先權，期間讓軟工作先跑。**這是我們設計最精確的類比**
  （decode＝硬工作、prefill＝軟工作、「逼近 TPOT 門檻」＝promotion time），比 CBS 更貼切。
- **Slack Stealing**（Lehoczky & Ramos-Thuel，RTSS 1992，「An Optimal Algorithm for Scheduling Soft-Aperiodic Tasks in Fixed-Priority Preemptive Systems」）
  【搜尋摘要，未查證全文】https://typeset.io/pdf/an-optimal-algorithm-for-scheduling-soft-aperiodic-tasks-in-4806ms6pn6.pdf ：
  用週期工作的餘裕服務非週期軟工作，使其回應時間最短；我們的 prefill＝非週期工作、decode＝週期工作。
- EDF／LLF、CBS（Abeni & Buttazzo RTSS '98）、RT-Xen：使用者已列為概念來源；本次未重新查證。
- 針對性搜尋沒找到把 CBS 或 slack stealing 用在 LLM serving 的工作（`LLM serving deadline server constant bandwidth server EDF prefill decode real-time scheduling`、
  `slack stealing aperiodic LLM inference prefill decode OR GPU kernel scheduling slack stealing`）。

### 8.7 可主張的新穎點（保守版）

> 據我們查到的文獻，依 decode 請求 TPOT 餘裕讓 decode 讓步給 prefill 的**政策**已有人做（FairBatching、EcoServe、Festina、Bullet）；
> 我們的貢獻是把這個政策以 **dual-priority／slack-stealing** 的形式實作在**同卡、不切 SM 的兩條並行 CUDA stream**上——
> decode 有累積餘裕時讓出一步或降為低優先權，逼近 TPOT 門檻才升回高優先權——並量測它相對於切 SM（Bullet／MuxWise 類）與混批（FairBatching／Sarathi 類）的差異。

不要主張：「方向相反（偏 prefill）是新的」「依 SLO 動態切 phase 是新的」「不切 SM 是新的」「第一個用 slack 做 PD 排程」。
要主張的是組合，而且要附針對性搜尋的查詢字串。

**評審最可能問、報告要先答的：**
1. 和 FairBatching 差在哪？（混批 vs 並行 stream；讓出粒度；是否 work-conserving）——最好有同 harness 的 FairBatching 式混批對照。
2. ExpertPlex 量到 stream priority 讓 decode 慢 13.79×，我們怎麼避免？（只在有餘裕時反轉、promotion 保護、量 decode 尾延遲）
3. 和 Bullet「TPOT 達標就偏 prefill、必要時暫停 decode」差在哪？（每請求累積餘裕 vs 聚合 P90；不切 SM）

### 8.8 報告必引文獻

FairBatching（2510.14392）、EcoServe（OSDI '26）、Bullet（ASPLOS '26，2504.19516）、Festina（ATC '26，2606.30391）、
MuxWise／Drift（ASPLOS '26，2504.14489）、Nexus（2507.06608）、DuetServe（ICML '26，2511.04791）、semi-PD（2504.19867）、AgentServe（2603.10342）、
RAPID-Serve（2601.11822）、SLOWEAVE（2609.07883）、Niyama（2503.22562）、Sarathi-Serve（OSDI '24）、Andes（2404.16283）、
FlowPrefill（2602.16603）、ExpertPlex（2607.18002，stream priority 反證據）、DistServe（OSDI '24）、
Dual Priority Scheduling（RTSS '95）、Slack Stealing（RTSS '92）、REEF（OSDI '22）、Tally（2410.07381）。
選引：TokenFlow、Kairos、FluidPD、SLOs-Serve、DEFT、Mosaic、CBS、RT-Xen。

### 8.9 搜尋紀錄（本節）

standard：`LLM serving slack-aware scheduling decode yield prefill TPOT slack chunked prefill`；
`same GPU prefill decode CUDA stream priority dynamic SLO slack switch priority LLM serving`；`SLOs-Serve multi-SLO LLM serving dynamic programming chunked prefill`；
`TokenFlow buffer-aware preemptive scheduling LLM streaming token buffer`；
`GPU multi-tenant DNN inference deadline slack-aware priority preemption EDF kernel scheduling REEF Tally real-time`；
`LLM serving deadline server constant bandwidth server EDF prefill decode real-time scheduling`；
`"decode" "headroom" TPOT prioritize prefill when decode ahead of SLO LLM scheduler least laxity`；
`slack stealing aperiodic LLM inference prefill decode OR GPU kernel scheduling slack stealing`；
`Tally GPU sharing priority slicing preemption best-effort high-priority inference arXiv 2410.07381`；
`"stream priority" prefill decode concurrent kernels LLM serving single GPU`（沒找到測 stream priority 的 PD 論文，除 §2.4 ExpertPlex）；
`slack stealing algorithm Lehoczky Ramos-Thuel 1992 aperiodic; dual priority scheduling Davis Wellings 1995`；`"Dual priority scheduling" Davis Wellings RTSS 1995 promotion time`。
extended：`intra-GPU prefill decode colocation 2026 arXiv deadline slack priority no SM partition work-conserving`（沒找到同時滿足「同卡、不切 SM、slack 優先權」的 2026 論文）；
`LLM serving prefill decode co-located same GPU TTFT-bound decode over-served TPOT slack reallocate to prefill 2026`。
注意：一次搜尋摘要把 arXiv 2607.02043（Load-Aware Prefill Deflection）也稱為 Kairos，與本節讀全文的 Kairos（2605.02329）不是同一篇，未讀 2607.02043。
未做：TokenFlow、SLOs-Serve、Hummingbird、Mosaic 全文；Festina、Bullet、MuxWise、Nexus、FluidPD 尾段；SLOWEAVE、Kairos、EcoServe 全文已轉檔但未逐段讀完。

---

## 9. BWA 頻寬分配新穎度查核（2026-12-04）

> 待查設計見 `pd/BWA_PLAN.md`：同卡兩個租戶（P／D 或兩個 MPS client）各有一個頻寬份額 φᵢ，**只在雙方 kernel 重疊時生效、用不滿可借**；
> 致動器是合作式 kernel 內 per-warp token bucket（`%globaltimer`＋`__nanosleep`，上限與重疊旗標放 device-mapped 記憶體），閉源 kernel 只能用 SM 數／launch pacing；
> 份額依 SLO 餘裕加權的 Σ wᵢ log Tᵢ 連續調整，並把有損轉移 η 與功耗→時脈副通道納入決策。本節只上網查（0 SU）。
>
> 標記：【原文：…】＝PDF／HTML 已轉文字，讀摘要＋grep 命中段落（括號註明節次）；【只讀摘要】；【搜尋摘要，未查證】。
> §7.2 已有的條目不重寫，只補「直接控頻寬？／致動器／work-conserving／依 SLO 動態」四欄。「沒找到」一律寫成「針對性搜尋沒找到（查詢字串見 9.7）」，不等於沒人做。
> 本節的閱讀由三個子代理平行做（逐系統讀原文、即時圈＋專利、2026-11 後 arXiv＋binary instrumentation），Beaver 與 Festina 由我另外回原文核對。

### 9.1 結論先講

| BWA 主張（BWA_PLAN §8） | 判定 | 最接近 | 差異 |
|--|--|--|--|
| 1. GPU 上以合作式 kernel token bucket 做「只在重疊時生效」、可借用、原點可達的頻寬分配 | **【部分有人做】** | **Beaver**（2610.02522，2026-10）：PTX 改寫 co-tenant kernel，在 vRAN 的 HBM 關鍵階段輪詢共享 bitmap 並 back off；SGDRC bimodal tensor（共置才切 channel）；BWLOCK++（GPU kernel 執行期間才節流 CPU 核） | Beaver 是**二元閘門**（有旗標就停），沒有比例份額、沒有借用量、沒有 SLO 連續調整；它**拿固定 duty 的 uniform-throttle（跑一段、停一段）當對照並勝過它**（Fig. 9b），所以「時間平均的速率節流」不是空白；SGDRC 是 channel 空間切分、Ch_BE 固定；BWLOCK++ 被限的是 CPU。**per-warp 速率型 token bucket＋份額＋借用**：針對性搜尋沒找到（只有硬體／模擬器版：CCBP TACO'18、NVIDIA MIG throttle counter 專利） |
| 2. 把有損轉移 η 與功耗副通道納入決策 | η：**【針對性搜尋沒找到】**；功耗副通道：**【部分有人做】**（共置×功耗上限有人做，但「限頻寬→省功耗→時脈回升」當決策輸入：針對性搜尋沒找到） | Nexus 的頻寬模型（總頻寬固定為 B、按流量比例零和分配，隱含讓出多少對方就拿回多少，與 η<1 的觀察不符）；PEACE（SoCC'26，功耗上限下選 MPS SM 分區）；Jog et al. MEMSYS'15（各應用頻寬價值不同、FR-FCFS 偏斜）；Sohal et al. RTNS'22（MBA 保護效果非線性） | 沒有人量化「讓出 X 對方只拿回 ηX」並拿來做分配決策 |
| 3. 與優先權反轉共用 SLO 餘裕訊號的多通道分配 | **【部分有人做】** | Festina（slack 同時驅動 SM 分區＋GPU 頻率，目標省能源）；Beaver（SM 依每 slot 排程工作量定大小＋HBM guard 依離線 profile 的 memory-critical 階段觸發，兩個通道，但**不是餘裕訊號**）；Gpulets（SLO 驅動 SM 分區、干擾模型含 DRAM 頻寬）；Aghilinasab TCAD'20（RT GPU kernel 的進度餘裕回收 CPU 頻寬份額） | 沒有一篇是「同一個連續的每請求 SLO 餘裕訊號，同時驅動 phase 優先權（時間）與頻寬速率」；Beaver／Festina 的通道是 SM 與頻率，頻寬只有 Beaver 的開關式 |

一句話：**「GPU 租戶間的合作式頻寬節流、只在重疊時生效」已有 Beaver（2026-10）佔走概念**，BWA 能主張的是更細的部分：
**速率型份額＋work-conserving 借用＋以 SLO 價值連續調整＋有損轉移 η 進入決策**，而且要拿 Beaver 式開關閘門當對照臂。

### 9.2 指定系統逐條：是否直接控制 GPU 記憶體頻寬

| 系統 | 直接控頻寬？ | 致動器 | work-conserving | 依 SLO／價值動態 | 來源與標記 |
|--|--|--|--|--|--|
| LithOS（SOSP'25） | 否（只在利用率量測提到頻寬，§3） | TPC 空間排程＋kernel atomization（§4.4） | 是：TPC stealing「allows A1 to borrow TPCs from an idle workload」（§4.3） | 否：HP／BE 固定＋TPC quota；right-sizing 用延遲預測 | 【原文：§1、§4.1–4.5】https://arxiv.org/pdf/2504.15465 |
| TGS（NSDI'23） | 間接：回授訊號（production kernel 抵達率）能反映 GPU 利用率看不到的競爭（§4.1） | **launch rate control**：「control the dequeuing rate of the kernels in the opportunistic queue based on the kernel arrival rate」（§4.1） | 是（§3：opportunistic 用掉剩餘資源） | 否：兩級固定優先 | 【原文：§3–§4.1】https://www.usenix.org/system/files/nsdi23-wu.pdf |
| Orion（EuroSys'24） | 間接：HP 在跑時 BE 必須 `have_different_profiles`（compute／memory 互補）且 `sm_needed < SM_THRESHOLD`；分類門檻是 throughput 或頻寬利用率 >60%（§5.2）；profile 未知的 kernel 可以和任何 HP 並行 | CPU 端 admission＋stream priority＋DUR_THRESHOLD（BE 累積時間 ≤ HP 延遲 2.5%） | 是（HP 不在跑時 BE 直接送） | 否：HP／BE 固定；SM_THRESHOLD 依 HP throughput 二分搜 | 【原文：§5.1–5.2、Listing 1】https://anakli.inf.ethz.ch/papers/orion_eurosys24.pdf |
| Tally（ASPLOS'25） | 否 | PTX 轉換：slicing／PTB＋preemption flag（「workers check this flag」，§4.1） | 是（BE 只在 HP 不活動時跑，§4.2） | 否：固定優先；組態依 turnaround 上限 0.0316 ms | 【原文：§4.1–4.2】https://arxiv.org/pdf/2410.07381 |
| REEF（OSDI'22） | 否：kernel padding 只看執行時間與 CU occupancy（§5.2 Rule 1/2） | reset-based preemption＋dynamic kernel padding；code transformer 在 kernel 開頭檢查 host 寫的 preemption flag（§4） | 是（目標「real time and work conserving」） | 否：RT／BE 兩級 | 【原文：§4、§5.1–5.2】https://www.usenix.org/system/files/osdi22-han.pdf |
| SGDRC（PPoPP'25） | **是**：VRAM channel coloring | coloring＋bimodal tensor（BE tensor 存兩份：全 channel／Ch_BE；LS 佇列空時 monopolization，共置時只用 Ch_BE，§7.2）＋libsmctrl SM mask；BE kernel 用 `ld.cv` 讀 eviction flag（§7.1） | **半**：只在「有沒有共置」兩態間切換；共置時硬切，用不滿不能借 | 否：「Ch_BE is a tunable parameter」（§4） | 【原文：§6–§7.2】https://arxiv.org/pdf/2407.13996（§7.2 原有卡片補四欄） |
| FGPU（RTAS'19） | **是**：摘要「partition both the L2 cache and DRAM … page coloring」 | page coloring＋compute 分區 | 摘要沒寫；SGDRC §3.2 稱其「statically partitions」、閒置時不能用其他 CU（二手） | 摘要沒寫 | 【只讀摘要】https://www.ri.cmu.edu/publications/fractional-gpus-software-based-compute-and-memory-bandwidth-reservation-for-gpus （PDF 取不到） |
| BWLOCK++（ECRTS'18） | **是，但限的是 CPU 核**（Jetson TX2 共享 LPDDR）；GPU kernel 一次只跑一個 | MemGuard 式 per-core budget（PMU L2D_CACHE_REFILL、1 ms 週期 overflow interrupt）；lock 由 LD_PRELOAD 包住 cudaLaunch 取得、Synchronize 釋放（Table I） | **是，而且「只在重疊時生效」**：「automatically throttle CPU cores' bandwidth usage whenever real-time GPU kernels are being executed」；不持有 lock 時 budget＝MAX | 否：throttle budget 離線定（§6） | 【原文：§4–§5、Table I、Algorithm】https://arxiv.org/pdf/1712.08738 |
| Gpulets（ATC'22，題名「Serving Heterogeneous Machine Learning Models on Multi-GPU Servers with Spatio-Temporal Sharing」） | 否，只有模型：干擾＝c1·L2_m1＋c2·L2_m2＋c3·mem_m1＋c4·mem_m2＋c5（§4.4）；註腳說 2080 Ti 沒有 MIG 頻寬隔離所以只切 compute | MPS SM %＋時間分割 | 沒寫 | **是**：依 SLO 與請求率逐週期重組分區 | 【原文：§3、§4.4】https://www.usenix.org/system/files/atc22-choi-seungbeom.pdf |
| Paella（SOSP'23） | 否：只追蹤每 SM 的 register／smem／thread／block（Table 1） | 軟體 dispatcher；TVM 編譯器插樁是 **device→host**（block 開始／結束寫 notifQ），不是 kernel 讀 host 旗標（§4.1） | 沒寫 | 依剩餘時間（SRPT）＋deficit counter | 【原文：§4.1、§5、§6】https://homes.cs.washington.edu/~vincent/files/ng23paella.pdf |
| MuxServe（ICML'24，PMLR 235，已確認） | 否：全文「bandwidth」0 次 | MPS 以 SM 為單位動態指派（§3.4）＋KV token block quota | prefill 優先、剩餘給 decode；KV quota 從低利用率 LLM 移給高利用率 | 依 KV 利用率（ADBS），不看 SLO | 【原文：§3.2–3.4】https://arxiv.org/pdf/2404.02015 （更正 §2.4：發表處已查證；機制是 MPS SM 分配，未見 MIG） |
| EffiSha（PPoPP'17） | 搜尋摘要只描述軟體 preemption（CPU daemon＋GPU proxy），沒提頻寬 | — | — | — | 存在性以 DOI 10.1145/3018743.3018748 確認；內容【搜尋摘要，未查證】 |
| FLEP（ASPLOS'17） | 搜尋摘要說是編譯轉換做可搶佔 kernel（時間或部分 SM 讓出），沒提頻寬 | — | — | — | 存在性以 DOI 10.1145/3037697.3037742 確認；內容【搜尋摘要，未查證】 |

**要點**：指定的 11 個系統中，**直接控制 DRAM 頻寬的只有 SGDRC、FGPU（coloring，空間切分）與 BWLOCK++（限 CPU 核）**；
Orion、TGS 是間接（互補配對、launch 速率）；其餘只切 SM／時間。kernel 內讀 host 旗標的合作式機制早就有（REEF、Tally、SGDRC 的 eviction flag），
**用途都是搶佔，不是速率限制**。

### 9.3 最接近的三篇與差異

1. **Beaver: Elastic GPU Sharing between ML and Latency-Critical vRAN Workloads**（arXiv 2610.02522v1，2026-10-01，Duke）
   【原文：摘要、§1、§2、§5（Fig. 6 與 guard 段落）、結論】https://arxiv.org/pdf/2610.02522
   - 機制：「a cooperative HBM bandwidth guard rewrites the co-tenant's compiled kernels at the parallel thread execution (PTX) level, without requiring their source code, to poll a shared flag and back off whenever」vRAN 處於 memory-critical 階段；
     「Before an instrumented co-tenant kernel begins another HBM-intensive region, it checks the bitmap: If any bit is set, the participating threads briefly back off and poll again; otherwise, they proceed immediately」。
     離線 profile 找 HBM 密集的 basic block、插 polling gate、重組成 drop-in binary，load time 替換；shared bitmap 映射進兩個租戶的位址空間。
   - 另有 slot 級 SM sizing＋在預建的 green context 對之間切換（µs 級）。H200 上 vRAN p99.9 守住 1.5 ms，保留 Llama-3.3-70B 74% serving 吞吐。
   - 自承：guard「cannot preempt requests already in flight」；需要 PTX（fat binary 或 JIT 路徑）；future work 列「hardware support for finer-grained HBM bandwidth control」。子代理 grep 全文沒有 cuBLAS。
   - **和 BWA 的差異**：(a) 開關閘門 vs 速率份額（BWA 可以只讓出一部分頻寬）；(b) 單向保護（vRAN 永遠優先）vs 對稱、依雙方 SLO 價值連續調整；(c) 沒有借用量、沒有 η、沒有功耗副通道；(d) 情境是 vRAN＋ML，不是 PD 或 LLM 多租戶。
   - **Beaver 也比過速率式節流**：Fig. 9(b) 的「uniform-throttling frontier」是「repeatedly running the co-tenant for a fixed interval and then idling it for a configurable interval」掃 idle 長度得到的取捨曲線；
     「Even the safest uniform-throttling point remains above 0.1% miss rate」，Beaver 0% miss、保留 64.1% 吞吐，是唯一越過 frontier 的系統（23 cells、FP8 GEMM、104:28 SM）。
     ⇒ 對 hard deadline、單向保護的情境，作者的證據是**相位對齊的閘門勝過固定 duty 的速率節流**。BWA 要回答：對軟 SLO、雙向價值，連續份額＋借用為何（或何時）優於閘門。
     **概念重疊最大**：「kernel 內輪詢 device-mapped 旗標、只在對方關鍵時讓出 HBM」與 BWA 的重疊旗標＋token bucket 是同一族。**報告必須引用並當對照臂**（BWA 在 φ→0 時退化成 Beaver 式開關）。
   - 它的 Table 1 自稱其他 GPU sharing 系統都沒有「slot-granular adaptation with HBM protection」；GPCPlace（2611.24458）把既有作法歸成三類，其中「modify background kernels to limit their memory accesses」指的就是 Beaver。
2. **SGDRC**（PPoPP'25）：bimodal tensor 是「共置時才切、不共置時全用」的 coloring 版，最像 BWA 的 P1／P2（原點可達、時間上 work-conserving），但共置期間是硬切、不能借，Ch_BE 是固定參數；
   需要改 nvidia-uvm 與 kernel 索引，不支援閉源 kernel，也沒評估 Hopper（§7.2）。
3. **BWLOCK++**（ECRTS'18）＋**Aghilinasab et al.「Dynamic Memory Bandwidth Allocation for Real-Time GPU-Based SoC Platforms」**（IEEE TCAD 2020）【原文：命中段落】https://par.nsf.gov/servlets/purl/10267567
   - BWLOCK++ 就是「只在 GPU kernel 執行時才節流」的 MemGuard；Aghilinasab 進一步線上監測 RT GPU kernel 進度，「increase the bandwidth share of best-effort ones whenever it is safe」——**餘裕驅動的頻寬回收**。
   - 差異：被節流的都是 CPU 核（integrated SoC 的共享 LPDDR），致動器是 OS＋PMU interrupt；不是 GPU 租戶對 GPU 租戶，也沒有 kernel 內致動器。
   - ⇒ BWA 的控制概念（保留＋回收＋依餘裕收放）有直接的即時系統先例，**只能主張搬到 GPU 租戶之間、kernel 內速率致動器**。

### 9.4 針對性搜尋的其他發現

**(a) GPU 租戶間的軟體頻寬節流（GPU MemGuard 類）**
- 即時／嵌入式圈集中在 CPU↔iGPU 共享 LPDDR：
  - SiGAMMA（RTNS'17，Capodieci 等）【原文摘要】https://hipert.unimore.it/people/marko/papers/RTNS17.pdf ：GPU 端 memory server（persistent threads＋user-space preemption）節流 GPU，保護 PREM CPU 任務；時間仲裁，不是比例份額。
  - BandWatch（RTCSA'23，Seals／Bechtel／Yun）【只讀 slides】https://ittc.ku.edu/~heechul/papers/bandwatch-rtcsa2023-slides.pdf ：Tegra X1 記憶體控制器的**硬體** GPU 節流（32 級，11→0.1 GB/s），依 CPU 用量動態調；Bechtel & Yun arXiv 2304.13110【原文命中段】用同一個機制壓 iGPU DNN。
  - GPUguard（DATE'17）、HePREM（DATE'18／IEEE TC'21）【搜尋摘要，未查證】：PREM 式記憶體階段排程／互斥。MemPol（RTAS'23）【搜尋摘要，未查證】：只管 CPU 核，支援重分配未用頻寬。
- 資料中心 GPU 的 GPU 租戶對 GPU 租戶：只有 Beaver（開關閘門）與 SGDRC／FGPU（coloring）。
- NVIDIA 官方：MIG User Guide 比較表的「Memory Bandwidth QoS」streams／MPS 為 No、MIG 為 Yes【搜尋摘要，未查證】；Beaver 原文也說 MPS 與 green context「leave HBM shared」；SGDRC：「NVIDIA doesn't expose interfaces for VRAM bandwidth allocation」。
- **ETH 2501.16909**【原文】（更正 §2.4「具體數字未讀到」只補結論）：沒有提出節流方法；原文「green contexts … only partition SMs and not DRAM channels. Related work proposes limiting a kernel's blocks to specific DRAM channels, but they are code-intrusive and unsuitable for ML workloads with closed-source kernels」。

**(b) GPU kernel 內 token bucket／速率限制**
- 用 `%globaltimer`＋`__nanosleep` 做 per-warp token bucket 的論文：**針對性搜尋沒找到**。
- 硬體／模擬器版的「依份額控制 issue rate」：
  - Lin et al.「Coordinated CTA Combination and Bandwidth Partitioning」（TACO 2018）【原文】https://hzhou.wordpress.ncsu.edu/files/2022/12/ccbp_taco18_final.pdf ：「controlling the memory request issue rate according to a kernel's assigned bandwidth quota」＋DRF；GPGPU-Sim。
  - Dai et al. HPCA'18（issue quota＋in-flight 上限）【搜尋摘要，未查證】。
  - Ma／Wentzlaff「Hardware Mechanisms to Dynamically Throttle AI Performance」（arXiv 2607.18069）【原文命中段】：硬體 token bucket 節流 HBM，目的是 AI 安全，不是多租戶。
  - ⇒ 「依份額限 memory issue rate」在硬體提案裡已有；BWA 的差異是**軟體、合作式、在現有硬體上可跑**。

**(c) 依 SLO 餘裕或 utility 連續分配記憶體頻寬**
- CPU 端（簡短定位）：PARTIES（ASPLOS'19）【原文】slack 驅動 upsize／downsize，但「no mechanism … to partition memory bandwidth directly」，靠 CAT 間接；
  Heracles（ISCA'15）【搜尋摘要】延遲 slack 控 BE 核數、頻寬間接；CoPart【搜尋摘要；會議別未確認】LLC＋MBA、目標是公平；CLITE（HPCA'20）【二手摘要】MBA＋LLC＋Bayesian optimization。Caladan、Twig 未查。
- GPU 端：Nexus／MuxWise／DuetServe 在模型裡算頻寬競爭，致動器只有 SM（survey §4.2）；「Predictable LLM Serving on GPU Clusters」（2508.20274）【搜尋摘要，未查證】主機層看 p99＋NVML 頻寬，違反時改 MIG／MPS／I/O 配額，粗粒度；
  Realtek 專利 US11087427B2（見 9.5）是單一 GPU 的 slack→頻寬上限。
- **資料中心 GPU 租戶之間依 SLO 餘裕或 utility 連續調整頻寬份額：針對性搜尋沒找到。**

**(d) 「頻寬重新分配有損」（η）**
- **沒找到**有人量化「讓出 X 對方只拿回 ηX（η<1）」並用在分配決策。相鄰：
  - Jog et al.「Anatomy of GPU Memory System for Multi-Application Execution」（MEMSYS'15）【原文】：以 MPKI＋attained bandwidth 建效能模型，觀察 FR-FCFS／RR 因 row locality 讓份額偏斜；有「頻寬對各應用價值不同」，沒有轉移率。
  - Sohal et al.「A Closer Look at Intel RDT」（RTNS'22）【原文】：co-runner 被設 10% 時 victim 頻寬降幅只從 40% 縮到 20%，MBA 反應非線性；只顯示保護有限，沒算轉移率。
  - EMBA（ICPP'19）【搜尋摘要，未查證】宣稱輕微節流就有大收益，方向與「有損」相反。
  - SBA／IQ-MemGuard（arXiv 2611.16189，CPU）【原文 grep】：主張只看頻寬總量的隔離（如 MBA）會失效，改看 WPQ 佔用與 ToR 延遲；支持「頻寬不是可加的單一量」，但沒有 η。
  - **Nexus 的頻寬模型**【原文 §4.1.1，對照本檔 §2.1 卡片】：「Assuming full bandwidth saturation during each overlap window, we allocate effective bandwidth to decode based on its share of memory traffic」，B_decode＝m_d/(m_d+m_p)·B，總和固定為 B（零和，隱含讓出多少對方拿回多少）。
    962035 量到的 η＝0.19～0.88 來自分區 harness；**若 G1 在整卡共用組態下仍量到 η<1，則與此假設不符**，現在還不能說已反駁。
- 功耗→時脈副通道（限流降功耗、時脈回升；survey §4.3 已記同卡 PD 圈沒人做功耗）——補搜 3 組（見 9.7）：
  - **PEACE**（SoCC'26，Stony Brook）【原文：摘要＋grep】https://www3.cs.stonybrook.edu/~anshul/socc26_peace.pdf ：功耗上限下為共置工作選 MPS SM 分區；指出既有共置法在 power capping 下只拿到約 75% 可達效能，因為 cap 會動態改頻率。致動器是 SM %，沒有頻寬節流。
  - iGniter（2211.01713）【搜尋摘要，未查證】把 GPU 功耗列為共置干擾來源之一；2405.03838【搜尋摘要，未查證】聯合調 MIG 分區、擺放與功耗上限。
  - H100／H200 power-capping 比較（2604.11391）【搜尋摘要，未查證】：H200 記憶體功耗較高、壓縮 SM 的功耗預算而降低 SM 頻率——支持「記憶體流量↔SM 時脈」的機制，但是單一工作負載。
  - Festina、AdaptShift（2611.41045）【只讀摘要】做 SLO 內頻率選擇，不和頻寬節流耦合。
  - ⇒ 「共置×功耗上限」**有人做**；「把限頻寬造成的時脈回升當成分配決策的一項」**針對性搜尋沒找到**。

**(e) 2026-11 之後的新論文**（arXiv API，`submittedDate:[202611010000 TO 202612042359]`，19 組查詢見 9.7）
- 同卡 PD：SiblingAttention（2612.05716）【只讀摘要】同 SM 內 P／D attention warpgroup 分工；SubGPU Pipelining（2611.14904）【原文 grep】decode operator 綁不重疊 SM pool，DRAM 利用率 71.8%→83.6%，頻寬是結果不是致動量；
  VelServe（2611.18392）、Headway（2611.36722）、AdaptShift（2611.41045）【只讀摘要】都沒有頻寬控制。
- GPU 多租戶：GPCPlace（2611.24458）【原文命中段】green context 的 SM 散布讓 GPC crossbar port 被塞、pack 又限頻寬，改 QMD TPC mask 擇一——**間接**（擺放）；
  Berth（2611.25091）【原文命中段】明寫「does not manage … L2 and memory bandwidth」；CAFEML（2611.26840，MI300X）只分 CU；CTRL、Rose、BubbleTea、Dubot【只讀摘要】無頻寬控制。
  DetShare（2603.15042）v4 已改名 **Vitamin-E**（§7.2 仍用舊名）【v4 原文 grep】：late-bind launch 到 pooled context，全文沒有 HBM／DRAM，不處理頻寬。
  安全面：2611.23022【只讀摘要】MPS 下一個 warp 能讓共置 cuBLAS GEMM 慢 750×（A100）。
- **結論：2026-11-01 之後沒有找到直接分配或節流 GPU HBM 頻寬的論文。**

**(f) binary instrumentation 注入限流**
- 真正限流的只有 **Beaver**（PTX 層，需要 PTX；grep 不到 cuBLAS）。
- 只做搶佔／切片：Hummingbird（2601.04071）【原文 grep】PTX kernel 切分、SLO 驅動 µs 級搶佔，頻寬只用來算切分大小；Tally（PTX）。
- 只做隔離／安全：Guardian（2401.09290）、AgileOS（2606.06697）、WarpGuard（2606.11871，SASS）【只讀摘要】。只做 profiling／C/R：Xtrace（2609.28769，SASS splicing 可追閉源 cuDNN）、PhoenixOS、Concordia【只讀摘要】。
- **用 NVBit 或 SASS 改寫在閉源（SASS-only，如 cuBLAS）kernel 注入頻寬限流：針對性搜尋沒找到。**（推論）這可能是 BWA「閉源 kernel 只能用 SM 數／pacing」的突破口，也是 Beaver（需要 PTX）沒覆蓋的地方；可行性與開銷未評估。

### 9.5 專利（只列實際打開過的 Google Patents 頁，claim 全文多未讀完）

| 專利 | 內容 | 與 BWA 的關係 |
|--|--|--|
| US11663036B2（NVIDIA）「Techniques for configuring a processor to function as multiple, separate processors」 | MIG 系列；「throttle counters 840 … monitors the memory bandwidth consumed … in order to provide proportionate memory bandwidth to each PPU partition」；背景提到 subcontext 會不公平地吃頻寬 | **硬體按比例的頻寬節流已有專利**；讀到的範圍沒看到閒置借用、SLO 驅動 |
| US11087427B2（Realtek）「Bandwidth-limited system and method for dynamically limiting memory bandwidth of GPU …」 | claim 1：依影格解碼時間對照 target time 動態調 GPU 的 max grant amount，記憶體控制器據此放行 | slack 驅動的 GPU 頻寬上限，但只有單一系統級上限、不是 per-tenant |
| US11966765B2（NVIDIA）「Memory bandwidth throttling for virtual machines」 | hypervisor 強制 vCPU 閒置來節流 | 對象是 CPU |
| US12572392B2、US10496563B2（Intel） | GPU 資源分區／QoS | 讀到的範圍沒看到 per-partition 頻寬細節，**未證實** |
| US9135741「Interference-driven resource management for GPU-based heterogeneous clusters」 | CUDA 呼叫層擋 launch | 對應 BWA 閉源 kernel 的 pacing 層；【搜尋摘要，未查證】 |
| US11163705「Method and apparatus for partitioning memory bandwidth of system」 | — | PDF 下載失敗，未讀 |

GPU 上「per-context 動態頻寬份額＋work-conserving 借用＋SLO 驅動」的專利：**針對性搜尋沒找到**（只用 web search，沒查 USPTO 全文檢索）。

### 9.6 對 BWA_PLAN 的含義（可主張點，保守版）

> 據我們查到的文獻，「GPU 租戶之間、kernel 內合作式地在對方關鍵時讓出 HBM」已有 Beaver（2026-10，開關閘門、單向保護）；
> 「只在重疊時節流＋餘裕驅動回收」在 CPU↔iGPU 即時系統已有（BWLOCK++、Aghilinasab TCAD'20）；硬體按比例節流已有 NVIDIA MIG 專利與 CCBP 模擬。
> BWA 的貢獻是把它們推進到：**GPU 租戶之間的軟體速率型份額（per-warp token bucket）＋work-conserving 借用＋以雙方 SLO 價值連續、對稱地調整份額，並把實測的有損轉移 η 放進決策**；
> 以 Beaver 式開關閘門與「直接互搶」為對照。

不要主張：「第一個在 GPU 上做頻寬節流」「第一個只在重疊時節流」「第一個 kernel 內輪詢旗標讓出頻寬」「第一個依 slack 調頻寬」（CPU 側與 Realtek 專利都有）。

**評審最可能問、報告要先答的：**
1. 和 Beaver 差在哪？——要有同 harness 的開關閘門臂（φ 只取 0／1）對照連續份額；這是 G2 該加的臂。
   Beaver 已證明相位對齊的閘門勝過固定 duty 節流，所以還要答：連續份額＋借用在軟 SLO、雙向價值下為什麼不輸閘門。
2. 和 BWLOCK++／MemGuard 差在哪？——GPU 租戶對 GPU 租戶、kernel 內速率致動器、對稱價值分配。
3. η 是不是 harness 假象？——962035 的 η 來自分區 harness（BWA_PLAN §7 G1 已列要在整卡共用組態重量）。

### 9.7 搜尋紀錄（本節）

**逐系統讀原文**：以標題／arXiv id 直接取 PDF（URL 見 9.2），EffiSha、FLEP 以 Crossref DOI 確認存在。

**GPU MemGuard 類**：`GPU memory bandwidth regulation multi-tenant MemGuard GPU`；`memory bandwidth regulation integrated GPU Jetson real-time RTAS`；
`Forsberg GPUguard memory bandwidth throttling integrated GPU`；`"Dynamic Memory Bandwidth Allocation for Real-Time GPU-Based SoC Platforms"`；
`GPU PREM predictable execution model GPU kernel memory phase HePREM Forsberg`；`MemPol memory bandwidth regulation MPSoC microsecond policing`；
`MPS clients memory bandwidth isolation throttle best-effort kernel latency-critical GPU inference interference`；
`NVIDIA MIG memory bandwidth isolation per instance memory controllers documentation MPS no bandwidth isolation`。

**kernel 內 token bucket**：`in-kernel throttling CUDA nanosleep limit DRAM bandwidth co-located kernels interference`；
`self-throttling GPU kernel memory access pacing rate limit warps globaltimer co-running kernels`；
`software memory bandwidth throttling GPU kernel instrumentation token bucket QoS concurrent kernels`；`"__nanosleep" throttle memory bandwidth CUDA kernel interference co-located`；
`GPU spatial multitasking memory bandwidth partitioning QoS concurrent kernels warp scheduler throttling HPCA`。

**SLO／utility 頻寬分配**：`GPU multi-tenant memory bandwidth allocation SLO slack utility marginal benefit inference co-location`；
`prefill decode same GPU memory bandwidth contention partition SLO colocated LLM serving bandwidth allocation`；PARTIES／CLITE／Heracles／CoPart 各以標題查。

**有損轉移 η**：`throttling one application memory bandwidth does not proportionally benefit co-runner DRAM efficiency loss reallocation`；
`memory bandwidth "not fungible" OR "exchange rate" OR "transfer efficiency" bandwidth reallocation between co-located workloads`；
`Intel MBA memory bandwidth allocation throttling ineffective nonlinear benefit to other workloads marginal utility partitioning study`；
`GPU concurrent kernels DRAM bandwidth interference total achieved bandwidth drops row buffer locality destroyed co-running applications HBM efficiency`。

**專利**：`patent GPU memory bandwidth throttling virtual machine per context quality of service graphics processing unit`；
`NVIDIA patent memory bandwidth partitioning among processing contexts GPU subcontexts throttling`。

**2026-11 後 arXiv**（export.arxiv.org API，皆加 `AND submittedDate:[202611010000 TO 202612042359]`）：
`abs:prefill AND abs:decode AND (abs:"same GPU" OR abs:colocat* OR abs:multiplex*)`；`abs:prefill AND abs:decode AND (abs:"spatial" OR abs:"single GPU" OR abs:"SM" OR abs:partition*)`；
`abs:"GPU sharing"`；`abs:"multi-tenant" AND abs:GPU`；`abs:"memory bandwidth" AND abs:GPU AND (abs:interference OR abs:isolation OR abs:partition*)`；`abs:"spatial sharing"`；`abs:"green context"`；`abs:MPS AND abs:GPU`；
`abs:GPU AND abs:interference`；`abs:GPU AND (abs:colocation OR abs:co-location OR abs:colocated OR abs:co-located)`；`abs:prefill AND abs:decode AND (abs:disaggregation OR abs:disaggregated)`；
`abs:GPU AND abs:bandwidth AND (abs:throttling OR abs:throttle OR abs:"rate limiting" OR abs:regulation OR abs:contention)`；`abs:GPU AND (abs:"SM partitioning" OR abs:"spatial partitioning" OR abs:MIG OR abs:"multi-instance")`；
`abs:GPU AND (abs:"multi-tenancy" OR abs:multitenant OR abs:"shared GPU")`；`abs:LLM AND abs:serving AND abs:SLO AND abs:GPU`；
`abs:prefill AND abs:decode AND (abs:colocation OR abs:colocated OR abs:co-located OR abs:multiplexing OR abs:interference)`；`abs:"memory bandwidth" AND (abs:isolation OR abs:partitioning OR abs:contention OR abs:interference)`；
`abs:GPU AND (abs:"spatial multiplexing" OR abs:"temporal multiplexing" OR abs:"spatio-temporal")`。
注意：含萬用字元 `*` 的查詢可能沒生效（兩組回 0 筆），已用不含萬用字元的寫法重跑。

**binary instrumentation**：arXiv API（不限日期）`abs:NVBit`；`abs:"binary instrumentation" AND abs:GPU`；`abs:SASS AND (abs:rewriting OR abs:instrumentation OR abs:patching)`；
`abs:PTX AND (abs:isolation OR abs:preemption OR abs:throttling) AND abs:GPU`；`abs:"closed-source" AND abs:GPU AND (abs:kernels OR abs:libraries) AND (abs:preemption OR abs:isolation OR abs:interference)`；`ti:Guardian AND abs:GPU`；
web：`GPU binary rewriting closed-source kernels cuBLAS throttle memory bandwidth co-located workloads`；`NVBit instrumentation preemption points GPU sharing closed-source kernels`；`SASS rewriting rate limiting memory requests GPU kernel interference isolation`。

**功耗副通道**：`GPU power cap co-located kernels memory bandwidth throttling raises clock frequency multi-tenant interference`；
`power-aware GPU sharing co-location power capping frequency interference between tenants spatial sharing`；
`throttling memory traffic reduces GPU power frees power budget higher SM clock co-runner DVFS`（extended）。

**缺口（未做）**：
- 功耗副通道只搜 3 組、只讀 PEACE 原文；2604.11391、iGniter、2405.03838 未讀原文。
- 只用 web search 與 arXiv API；沒查 IEEE Xplore／ACM DL 全文索引，也沒逐一翻 RTSS、EMSOFT、ECRTS 目錄；專利沒用 USPTO 全文檢索。
- FGPU 只讀摘要；GPUguard、HePREM、MemPol、Dai HPCA'18、EMBA、2508.20274 只有搜尋摘要；Beaver 沒有逐段讀完（評估節只讀命中段）。
- Caladan、Twig 未查；Intel 兩件專利的 claim 未讀完。

### 9.8 追加查核（2026-12-05）：BWA 控制器 ≈ TCP 擁塞控制？

> 原指示稱「§9.1」，但 §9.1 已是「結論先講」，為免編號衝突改編為 9.8。
> 類比對照：token bucket＝pacing；試一檔量 J＝BBR／PCC probe；一步跳最低檔＝slow start；失敗減半＝乘法減少；w＝延遲／SLO＝delay-based 訊號；預計加 Rprop 步長與 SPRT 序貫判定。
> 標記同 §9。閱讀由兩個子代理做（GPU／CPU 記憶體的擁塞控制；泛化擁塞控制＋PCC 效用爬坡），原文 URL 照列。

#### 9.8.1 結論

「**TCP 式擁塞控制用於 GPU 多租戶記憶體頻寬、目標是 SLO 價值的效用**」：**【部分有人做】（各零件都有先例，組合針對性搜尋沒找到）**。

| 零件 | 判定 | 最接近 |
|--|--|--|
| 以擁塞控制思路分配**記憶體頻寬**（軟體） | 【有人做】，但在 CPU／host 側 | hostCC（SIGCOMM'23）用 Intel MBA 壓 host-local 記憶體流量，作為網路擁塞控制的一環 |
| 硬體 source throttling（GPU／多核，回授調注入率） | 【有人做】，而且明確自稱 congestion control | DYNCTA（PACT'13）、CM-BAL（MICRO'14）、HAT（SBAC-PAD'12）、Nychis SIGCOMM'12、FST（ASPLOS'10）、Rai & Chaudhuri HCW'17 |
| 把 **AIMD（乘法減少）** 套到記憶體頻寬 | 針對性搜尋沒找到 | 讀到的控制律全是門檻式 ±1、AIAD、多段步長或「一次全放」；Linux resctrl `mba_sc` 兩個方向都是加性 |
| **GPU 軟體層**（kernel／runtime）的速率型擁塞控制 | 針對性搜尋沒找到 | 只有 Beaver 的開關閘門（§9.3），以及 SGDRC 的空間切分 |
| 直接量效用、線上爬坡（PCC 式）用在**非網路資源** | 針對性搜尋沒找到（只有搜尋摘要級的 cache 分割先例） | GPA（Hasenplaugh，TACO'12，梯度式 cache 分割）【搜尋摘要，未查證】；CLITE（HPCA'20，Bayesian optimization） |
| 每個租戶價值不同的效用（權重／保底＋scavenger） | 【有人做】，在網路／儲存 | PCC Vivace 的 c_i、PCC Proteus 的 primary／scavenger／hybrid、PARDA 的 β_i |
| 用 SPRT 判定 probe 勝負 | 讀到的 PCC 三篇都沒有用（它們用重複配對＋一致性或多數決） | — |

一句話：**控制器的「形狀」不新**（PCC Vivace 幾乎就是「量效用＋配對 probe＋有限差分梯度＋同向加速步長」），
**記憶體頻寬的回授節流也不新**（硬體 source throttling、hostCC）；能主張的是**把 PCC 式效用爬坡搬到 GPU 租戶之間的軟體 kernel 內 pacing，效用是 SLO 價值加權的 Σ w log T**。
報告裡應該**主動**說「控制器借自 PCC Vivace／Proteus」，不要讓評審自己對上。

#### 9.8.2 最接近的三篇與差異

1. **PCC Vivace**（NSDI'18）【原文：命中段落】https://www.usenix.org/system/files/conference/nsdi18/nsdi18-dong.pdf
   - 效用（Eq. 1）：`u = x^t − b·x·dRTT/dT − c·x·L`（0<t<1，凹，有 no-regret 與收斂保證）；把各 sender 的 c_i 設成 C/x_i* 可以指定平衡點分配。
   - probe：連續兩個 MI 試 r(1+ε)、r(1−ε)，`γ = (u1 − u2)/(2εr)`，Δr = θ0·γ。
   - **confidence amplifier**：連續 τ 次同向，θ = m(τ)θ0；方向反轉 τ 歸零（Rprop 式，但反轉時是重置，不是乘縮小係數）。
   - **dynamic change boundary**：單步上限 ωr，連續撞上限時 ω = ω0 + k·δ（ω0=0.05、δ=0.1）。
   - 異常量測（送快反而 loss 低）就重跑同一對，兩次一致才平均梯度；MI 逾時就把 rate 減半（＝BWA 的「失敗減半」）。
   - **差異**：每個 sender 各自優化自己的效用（分散式），BWA 是集中式的 Σ wᵢ log Tᵢ；資源是網路鏈路，不是 GPU DRAM；沒有「轉移有損 η」。
2. **PCC Proteus**（SIGCOMM'20）【原文：命中段落】https://par.nsf.gov/servlets/purl/10309388
   - primary：`u_P = x^t − b·x·max(0, dRTT/dt) − c·x·L`；scavenger：`u_S = u_P − d·x·σ(RTT)`（RTT 標準差當競爭指標）；
     hybrid：低於門檻用 u_P、高於用 u_S，「no explicit switch in the control algorithm; it happens implicitly, simply by comparing utility values」。
   - 噪音：Vivace 每個決策「tries a pair of sending rates (in random order) twice」，Proteus 改成三次多數決。
   - **和 BWA 的對應**：hybrid 就是「低於保底當主要、高於保底讓出」——等同 BWA 的 wᵢ(SLO 餘裕)：有餘裕的租戶變成 scavenger。這是「依價值讓頻寬」最直接的網路先例，**必引**。
3. **hostCC**（SIGCOMM'23）【原文：摘要＋命中段落】https://www.cs.cornell.edu/~saksham/assets/pdf/hostcc.pdf
   - 訊號：IIO buffer occupancy 對門檻（I_T=70）＋PCIe 頻寬對目標（B_T=80 Gbps），sub-µs 取樣；四種 regime 決定 host-local 流量的 MBA level（0–4）升降，同時用 ECN 回饋給 DCTCP。
   - 致動器：「MBA alters the rate at which any CPU core can generate memory traffic by introducing additional latency to every read/write request that observes an L2 cache miss」；一次 MSR 寫入約 22 µs。
   - 原文的 AIMD 指的是網路端：「relies on the AIMD-style mechanisms used in network congestion control protocols」；MBA level 本身的步長法則**沒找到**。
   - **差異**：CPU／PCIe，目標是網路頻寬保證 B_T，不是效用也不是 SLO；門檻式控制、沒有 probe。是「記憶體頻寬是擁塞控制的一環」唯一明確的先例。

#### 9.8.3 GPU：硬體 vs 軟體

| 工作 | 硬體／軟體 | 訊號 | 控制律 | 目標／租戶 | 標記 |
|--|--|--|--|--|--|
| DYNCTA「Neither More Nor Less」（PACT'13） | 硬體，每 SM 的 CTA 數 | C_idle、C_mem（memory stall） | 門檻式 ±1：「if C_mem is low, n is incremented; if it is high, n is decremented」 | 單一 app 效能 | 【原文：摘要＋命中段落】https://okayiran.github.io/docs/pdf/NMNL-PACT2013.pdf |
| CM-CPU／CM-BAL（MICRO'14） | 硬體，active warp 上限 | stall_MC、stall_net | 雙門檻＋死區，每 1024 cycle ±2／±1 warps（AIAD 式） | CPU＋GPU 異質共同效能 | 【原文：摘要＋命中段落】https://www.pdl.cmu.edu/PDL-FTP/associated/CPUGPU-MICRO2014.pdf |
| Rai & Chaudhuri「Dynamic GPU Access Throttling」（HCW'17） | 硬體，每 W_G cycle 只准 N_G 次 LLC 存取（窗口型 pacing） | 預測 frame rate 對目標（**SLO 型**） | 達標時 W_G 每次 +2（逐步收緊 GPU），不達標時 W_G＝0 一次全放；guard band 防振盪 | GPU 剛好達 QoS、頻寬讓給 CPU（多租戶） | 【原文：摘要＋命中段落】https://www.cse.iitk.ac.in/users/mainakc/pub/hcw17.pdf |
| MoCA（arXiv 2305.05843，多租戶 DNN 加速器） | 硬體監控＋throttle engine，runtime 依 latency target 設門檻 | 時間窗內存取數 | 超門檻暫停 | SLA、多租戶 | 【只讀摘要＋少量命中段】https://arxiv.org/pdf/2305.05843 |
| SGDRC、Beaver | 軟體 | — | 空間切分／開關閘門（§9.2、§9.3） | LS／BE、vRAN | 見 §9 |

**要點**：HCW'17 結構上最像 BWA（窗口 pacing＋SLO 訊號＋讓頻寬給另一方），但是硬體、CPU↔iGPU、而且沒有引 TCP。
**GPU 軟體層（kernel 或 runtime）做 AIMD／pacing 式頻寬擁塞控制：針對性搜尋沒找到。**
未查：CCWS、Mascar、PCAL 與 GPU NoC 專用 source throttling 論文（委託清單內但子代理沒讀）。

#### 9.8.4 CPU／多核

- **FST（Fairness via Source Throttling，ASPLOS'10）**【原文：摘要＋命中段落】https://users.ece.cmu.edu/~omutlu/pub/fst_asplos10.pdf ：
  依每個 app 的 slowdown 估計（unfairness＝最大／最小 slowdown），超門檻時「Throttle down application with the smallest slowdown / Throttle up … largest」，連續達標才全部放寬；致動是 MSHR quota＋request rate 的離散級。門檻式，沒有 TCP 字樣。
- **Nychis et al.「On-Chip Networks from a Networking Perspective」（SIGCOMM'12）**【原文：摘要＋命中段落】https://www.cfallin.org/pubs/sigcomm2012_onchip.pdf ：
  bufferless NoC 的集中式 injection throttling，訊號 starvation rate，比例 R = min(β+α/IPF, γ)；明說與網路擁塞控制的差別：「it is a centrally-coordinated algorithm」。不是 AIMD。（HotNets'10 前作未讀。）
- **HAT（SBAC-PAD'12）**【原文：摘要＋命中段落】https://www.pdl.cmu.edu/PDL-FTP/associated/sbacpad2012_hat.pdf ：自稱「source-throttling congestion control」，網路 utilization 對 target，每 epoch 依非線性步長（10%／2%／1%）升降全域 throttling rate（AIAD 變體）。
- **Linux resctrl `mba_sc`**【原文：命中段落（文件＋`fs/resctrl/monitor.c` 的 `update_mba_bw`）】https://docs.kernel.org/6.18/filesystems/resctrl.html ：
  MBM 量到的 MBps 對使用者設定值，每 1 秒「Scale up/down the bandwidth linearly」，放寬前先預估是否會超標。加性雙向，目標是上限，不是 SLO。
- 其他：CBP（2102.11528）【只讀摘要】cache／頻寬分割＋prefetch throttling 的回授；Intel 專利 US11726910（PID 控制 memory controller 飽和）【搜尋摘要，未查證】；
  CoPart、EMBA【搜尋摘要，控制律未知】；1809.05921 已下載但沒有 AIMD／feedback 命中。未查：Gemini、SBA 控制律、MemGuard 後繼、PARTIES／Caladan 控制律。
- **「AIMD＋memory bandwidth」定向搜尋（web 與 arXiv API）全部無命中。**

#### 9.8.5 泛化擁塞控制到其他共用資源

| 工作 | 資源 | 訊號 | 控制律 | 是否 SLO | 標記 |
|--|--|--|--|--|--|
| **PARDA**（FAST'09） | 共享儲存陣列，每 host 的 issue queue 長度＝window | 平均 IO latency（EWMA） | 沿用 FAST TCP：`w(t+1) = (1−γ)w(t) + γ(L_thr/L(t)·w(t) + β)`；β 依 IO shares，平衡時吞吐 ∝ βᵢ；刻意不用 AIMD（「TCP-like AIMD … can cause inefficiencies」） | 近似：L_thr「corresponds to the response time that is considered acceptable」 | 【原文：摘要＋命中段落】https://www.usenix.org/legacy/event/fast09/tech/full_papers/gulati/gulati.pdf |
| hostCC（SIGCOMM'23） | PCIe／host 記憶體頻寬 | IIO occupancy、PCIe 頻寬 | 四 regime 門檻＋MBA level | 頻寬保證，非 SLO | 見 9.8.2 |
| CONCUR（arXiv 2601.22705） | agentic batch inference 的 KV cache（admission：並行 agent 數） | KV 使用率 U_t、cache 命中率 H_t | `W+α`（U<U_low）／`W×β`（U>U_high 且 H<H_thresh），α=2、β=0.5（**AIMD**） | 吞吐，非 SLO | 【原文：命中段落】https://arxiv.org/pdf/2601.22705 |
| Chiron（arXiv 2501.08090） | 每 instance 的 batch size | LBP＝observed ITL／ITL SLO；TBP＝前次／本次吞吐 | 「If local backpressure is greater than one, the batch size is divided by half. Otherwise, the batch size is increased proportionally with EWMA」（MD＋依餘裕的增量） | **是（ITL SLO）** | 【原文：命中段落；PDF 只有 6 頁】https://arxiv.org/pdf/2501.08090 |
| NVIDIA NeMo Data Designer 開發文件 | 送往 LLM API 的 client 並行數 | HTTP 429 | ×0.75、連續 25 次成功 +1、ceiling×1.1 壓鋸齒 | 否 | 【原文】https://docs.nvidia.com/nemo/datadesigner/latest/dev-notes/owning-the-model-stack （工程文件，不是論文） |
| HiveMind（arXiv 2604.17111） | LLM API 請求 | latency 對目標、429／502 | AIMD +0.5／×0.5 | 近似 | 【搜尋摘要，未查證】 |
| OmniEye（arXiv 2609.09460） | GPU 記憶體**容量**（batch） | OOM | AIMD | 否 | 【搜尋摘要，未查證】 |

⇒ **LLM serving 的 AIMD 式 batch／admission 控制已有人做**（Chiron 還是 SLO 驅動的 MD），但控制對象是 batch／並行數，不是頻寬。未查：mClock。

#### 9.8.6 效用直接爬坡（PCC 家族）與非網路資源

- **PCC Allegro**（NSDI'15）【原文：命中段落】https://www.usenix.org/system/files/conference/nsdi15/nsdi15-paper-dong.pdf ：
  效用 `u = T·Sigmoid_α(L − 0.05) − x·L`；**RCT 探測**：「takes four consecutive MIs and divides them into two pairs」，每對 r(1±ε)「in random order」，兩對一致才移動，不一致就留在 r 並把 ε 加 εmin（0.01～0.05）；
  決定方向後 `r_n = r_{n−1}·(1 + n·εmin·dir)` 加速，效用一降就退回上一檔重新決策。RCT「reduce rate variance by up to 35%」。
- **PCC Vivace／Proteus**：見 9.8.2。
- **非網路資源**：GPA（Hasenplaugh，TACO'12，梯度式 cache 分割，可優化 weighted IPC）【搜尋摘要，未查證；ACM 頁 403】；arXiv 1702.01823（LRU cache 分給 content provider，效用＋online gradient ascent）【搜尋摘要，未查證】；
  CLITE（HPCA'20，Bayesian optimization 分 LLC＋記憶體頻寬，LC 達 QoS 下最大化 BE）【搜尋摘要，未查證】；extremum seeking 只找到資料中心冷卻端的應用【搜尋摘要】。
- **PCC／Vivace 式效用爬坡用在 GPU、記憶體頻寬或 cache：針對性搜尋沒找到。**

#### 9.8.7 對 BWA 設計的含義（推論）

- **probe 判勝負**：PCC 三代都用「重複配對＋一致性」（Allegro 兩對一致、Vivace 一對＋異常重跑、Proteus 三次多數決），沒有用 SPRT。SPRT 可以當細節差異，但**不夠撐成貢獻**；報告要把 Allegro／Proteus 的配對 RCT 當基線比較。
- **步長**：Vivace 的 confidence amplifier＋dynamic boundary 已經是 Rprop 式（同向加速、反轉重置）；寫 Rprop 時要引 Vivace。
- **價值不對稱**：Proteus hybrid（保底內 primary、保底外 scavenger）＝BWA「有餘裕就讓」的網路版；PARDA 的 βᵢ＝份額權重。BWA 的 wᵢ(SLO 餘裕) 要說成「Proteus 式效用、權重由 SLO 餘裕連續決定」。
- **BWA 和網路擁塞控制不同的地方**（可主張的差異，仍需數據）：
  (1) 集中式效用 Σ wᵢ log Tᵢ（PCC 是每 sender 各自優化）；(2) 轉移有損 η<1——網路鏈路容量近似固定、讓出的頻寬別人拿得到，DRAM 不是（§9.4(d)）；(3) 功耗→時脈副通道讓「容量」本身隨分配改變；(4) 致動器是 GPU kernel 內 per-warp pacing、只在重疊時生效。
- **slow start 類比要小心**：TCP slow start 是從低處指數往上找容量，BWA「一步跳最低檔」方向相反（往限流側探），報告裡別直接叫 slow start。

#### 9.8.8 搜尋紀錄（本節）

**GPU／CPU 記憶體擁塞控制**（web）：`AIMD congestion control GPU memory bandwidth multi-tenant`；
`GPU network-on-chip source throttling memory congestion warp scheduling DYNCTA "Neither more nor less"`；
`GPU multi-tenant memory bandwidth throttling software kernel rate limiting QoS feedback controller`；
`GPU kernel memory bandwidth token bucket throttling co-located inference interference software "memory bandwidth" isolation SLO`；
`Intel MBA memory bandwidth allocation dynamic feedback controller AIMD`；`"On-chip networks from a networking perspective: congestion and scalability" source throttling`；
`memory bandwidth regulation "additive increase" "multiplicative decrease" multicore`；`Copart coordinated partitioning LLC memory bandwidth fairness EuroSys 2019 MBA feedback`；
`"congestion control" memory bandwidth multi-tenant cloud "TCP" analogy DRAM bandwidth allocation latency-based`；
`Intel MBA throttling controller latency-critical colocation memory bandwidth feedback "MBA" PARTIES OR Caladan OR "dynamic MBA"`。
arXiv API（不限日期）：`all:"memory bandwidth" AND all:"congestion control"`（1 筆無關）；`all:AIMD AND all:"memory bandwidth"`（0）；`all:"memory bandwidth" AND all:TCP AND all:multicore`（0）；`all:GPU AND all:"memory bandwidth" AND all:throttling`（4 筆無關）。

**泛化擁塞控制／效用爬坡**（web）：`hostCC host congestion control SIGCOMM 2023 host interconnect PCIe IIO occupancy`；`AIMD batch size LLM inference serving SLO congestion control`；
`"congestion control" LLM inference request rate limiting AIMD client throttling API 429`；`PCC Proteus scavenger congestion control SIGCOMM 2020 pdf`；
`online gradient ascent cache partitioning memory bandwidth allocation measured utility hill climbing multicore`；`extremum seeking control resource allocation datacenter server`；
`PCC Vivace utility congestion control applied to GPU sharing OR memory bandwidth OR cache allocation`；`"Gradient-based cache partitioning" Hasenplaugh TACO abstract`；
`CLITE Bayesian optimization multi-resource partitioning latency-critical HPCA 2020`。Allegro、Vivace、PARDA 直接以 USENIX URL 取 PDF。

**缺口**：CCWS、Mascar、PCAL、GPU NoC 專用 source throttling、Nychis HotNets'10、mClock、Gemini、SBA 控制律、PARTIES／Caladan 控制律未讀；GPA、CLITE、HiveMind、OmniEye 只有搜尋摘要；
BBR 原文沒有讀（類比只用到 probe 的概念）；只用 web search 與 arXiv API。

---

## 10. 多卡切分（TP／PP／EP）（2026-12-05 補查）

> 問題：同卡 PD 的賣點是「不像跨卡 PD 那樣浪費 GPU」，但大模型一張卡放不下。既有同卡 PD 系統遇到 TP／PP／EP 時怎麼做？
> 方法：arXiv PDF 全文以 pdftotext 轉出後 `grep -a`（關鍵字：tensor/pipeline/expert parallel、NCCL、all-reduce、NVLink、rank、TP=、communicat）＋讀命中段落；
> 程式碼：shallow clone `infinigence/Semi-PD`、`zejia-lin/Bullet`、`sgl-project/sglang`（main 與 tag v0.5.6），只讀不跑；SGLang PR 用 `gh pr view`。
> 標記：**[已證]**＝讀到原文段落或原始碼；**[摘要]**＝只看 abs／blog／搜尋摘要；**[推論]**＝我的推論，沒有直接證據。
> 關鍵字另以詞幹（`tensor|pipeline|expert|paral-|lelism|rank`）重 grep 一次，避免 pdftotext 把詞切到兩行而漏掉；「無命中」只代表 PDF 全文沒有這些詞。
> **§2 已記到多卡的系統**：semi-PD（70B 4×A100、405B 32×A100、V3 8×H200）、MuxWise（8×A100／H100／H200）、Nexus（Qwen2.5-14B 雙卡）、Bullet（8×A100／H100／H20）、DuetServe（TP2、TP8 附錄）、RAPID-Serve（8×MI300X）；AgentServe 把多卡列為 future work。§2 只記了 GPU 數，沒有記平行方式與跨 rank 行為，本節補上。

### 10.1 結論先講

1. **所有同卡 PD 系統都只做「每張卡內部切 SM＋卡間 TP」；大部分只做 TP。PP 只有 semi-PD 做過（DistServe 版的 405B，TP8×PP4）；EP 沒有任何一篇當成設計對象**，MoE 只是用 TP 跑：Bullet 明寫「All multi-GPU setups use tensor parallelism」；MuxWise 固定 TP=8。這兩篇的 Qwen3-235B 是 [已證]。RAPID-Serve 的 Mixtral 沒有寫平行方式，屬 [推論]。
2. **各 rank 的切法都是一樣的（SPMD），沒有一篇做「各 rank 切法不同」或依 rank 做協調**。實作上的一致性多半是「附帶」得到的（決策輸入是已經廣播過的 batch 內容），不是刻意設計的：
   - SGLang pdmux：用 decode batch size 選分組，prefill 完成時另做一次 CPU all-reduce 共識。[已證]
   - semi-PD：用環境變數設一組固定的 MPS%。[已證]
   - Bullet：同節點共用一塊 shared memory 狀態，但各 rank 各自呼叫決策函式，沒有 barrier。[已證；一致性是推論]
   - SGLang 社群 PR #42413（未合併）的動機段直接寫：「Uneven attention-DP ranks must use the same prefill intervals, stream selection and communication geometry」，修改項裡也有「make split decisions and stream selection consistent across ranks」。這等於實作者承認，在 DP／EP 下各 rank 一致**不是自動成立的**。[已證]
3. **通訊干擾（NCCL 佔 SM／NVLink、P 和 D 的 collective 同時跑）沒有一篇在同卡 PD 的情境下量過**。有兩篇把它寫進成本模型但沒有量干擾：
   - DuetServe 的 ring all-reduce 模型有一項 ∝ 1/Π_SM(S)，是 reduction 運算，隨分區 SM 數縮放。[已證]
   - Bullet 的 SRM 把網路頻寬當資源，並宣稱 contention 下延遲穩定（95% 在 ±6.8% 內），但沒有拆出通訊的部分。[已證]

   NanoFlow 量過 network kernel 和 GEMM／GEMV 的成對干擾，但它不是 P/D 切分。[已證]
4. **PP＋同卡 SM 切分只有 semi-PD 實際跑過**（405B TP8×PP4，每個 stage 內 P、D 各有一個 MPS 分區）。但它**完全沒有分析或量測 PP bubble 和 stage 平衡**：全文 grep `bubble` 沒有命中。「刻意用同卡共置的另一個 phase 去填 PP bubble」與「PP stage 對兩個 phase 都平衡」沒人研究。PP 線上處理 bubble 的工作都是時間多工，沒有一篇切 SM：
   - Sarathi-Serve：均勻的 chunk 讓 PP bubble 變少。
   - gLLM：Token Throttling，P、D token 數分開調。
   - TD-Pipe：時間上分批，先做一批 P 再做一批 D。

   【針對性搜尋沒找到】，查詢字串見 10.6。
5. **SGLang 上游的 pdmux 已在 2026-10-30 被移除**（PR #43898：「few users and no CI coverage」）。多卡 DP／EP 對齊的 PR（#42413、#42513）都在 2026-11 初關閉、沒有合併，而且 PR 自述「GPU multi-rank accuracy, stress and throughput remain unvalidated」。[已證] ⇒ **要在多卡 TP 下跑同卡 PD，現在沒有能直接用的上游實作**。如果要沿用，只能釘在 v0.5.x（例如 v0.5.6）。另外 #37905 指出，移除前的 main 上 pdmux 已經因為 Scheduler 欄位改名（`gpu_id`／`tp_size` 搬到 `ParallelState`）而無法啟動，所以版本要選得更早。

### 10.2 逐系統

| 系統 | 支援的平行 | 評估過的最大組態 | P/D 切法和平行的互動 | 通訊干擾 |
|---|---|---|---|---|
| **semi-PD** | **TP＋PP**（P、D 必須同一種平行）；EP 沒提 | Llama3.1-405B **TP8×PP4、32×A100-40G**（跨 4 節點）；DeepSeek-V3 TP8 8×H200 | 每卡一個 P 程序、一個 D 程序；**P 程序之間、D 程序之間各自一套 TP／PP 通訊**（§4.5、Fig. 8）。開源 SGLang fork：P、D 用不同的 NCCL port（`p_nccl_port`／`d_nccl_port`），每個 rank 用同一個環境變數 `SEMI_PD_PREFILL_SM_PERCENTILE`（預設 80）／`DECODE`（100）＝**各 rank 一樣、靜態**；「Disable custom all reduce to prevent hanging」這段只在 DP attention 分支裡，純 TP 時不會強制關，而且同一段 assert DP attention 和 semi-PD 不能同時開。論文的動態重切要殺掉並重啟 MPS 程序（§4.3），多 rank 下 NCCL group 怎麼重建沒有寫 | 沒有量。只說「資料量和 unified 系統一樣」 |
| **MuxWise / Drift** | **TP**（論文固定 TP=8）；PP 沒提；Qwen3-235B MoE 用 TP | Llama-70B、Qwen3-235B-A22B，**8×A100／8×H100／8×H200** | 論文動機一節直接假設「All GPUs are configured with the same partial compute resource」(§2)；論文本身沒有任何跨 rank 協調的描述（grep `rank` 無命中）。SGLang PoC：見下一列 | 沒有量。Contention guard 只量 P↔D 記憶體干擾 |
| **SGLang pdmux**（上游 PoC，已移除） | **TP**；`assert pp_size == 1`；不能和 chunked prefill、PD 分離、overlap schedule 一起開 | LMSYS blog：Llama3.1-70B 8×A100、Qwen-235B 初步結果（沒寫 TP 值）[摘要] | **每個 TP rank 各有一個 scheduler，各自選 stream group**。依據是 `running_batch.batch_size()`（TP 間已廣播、決定性的）⇒ 各 rank 一樣。prefill 是否完成用 `tp_cpu_group.allreduce(flags)`，等全部 rank 都完成才合併。**P 有一套複製出來的 TP group**（`_PDMUX_PREFILL_TP_GROUP`），兩套都設 `pynccl_use_current_stream=True` ⇒ **P 的 all-reduce 跑在 P 的 green-ctx stream、D 的跑在 D 的** ⇒ 各自吃自己分區的 SM。decode CUDA graph 每個 stream group 各 capture 一份。**MoE 的 EP group 在 ep==tp 時直接共用 `_TP`，沒有複製**（v0.5.6 `parallel_state.py`）。PR #42413 修改項原文：「Use matching prefill TP groups and restore the active batch's DP-buffer metadata for MoE dispatch.」可以佐證 P／D 和 MoE 的 group 對應是實際踩到的問題。custom all-reduce 在 pdmux 下沒有被關掉（v0.5.6 只在 deterministic 模式關）；它的 kernel 也在 current stream 上發，所以同樣落在各自分區，這點是 [推論]，只有 pynccl 那半是 [已證] | 沒有量。blog：PyTorch>2.6 時「CUDA Graphs＋NCCL」有 NVIDIA 內部問題；另有 #37905：同一層 P／D 並行時共用 Marlin workspace 會讓 CTA 死鎖 |
| **Nexus** | **TP**（「all configured with the same tensor parallelism」）；PP／EP 沒提 | Qwen2.5-14B **2×L20**（TP=2 是推論：只寫「same tensor parallelism」，沒有寫數值） | 沒有描述（沒開源） | 沒有量 |
| **Bullet** | **TP**（「All multi-GPU setups use tensor parallelism」§4.1）；PP／EP 沒提 | Llama3.1-70B **8×A100**；Qwen3-235B-A22B-FP8（MoE，TP）；8×H20 | 程式碼：`SharedManager` 是**同節點所有 rank 共用**的 shared memory（`shared_array_{launcher_pid}`）。只有 tp_rank 0 寫 prefill_size／decode_size，但**每個 rank 自己呼叫 `set_adaptive_*_num_tpcs` 再對自己的 stream 設 libsmctrl mask**，沒有 barrier；輸入裡的 `longest_queue_ms` 來自各 rank 自己的時間戳 ⇒ **各 rank 的 mask 可能短暫不一致**。[推論] | SRM 模型裡有網路頻寬項（§3.2.2）；contention 驗證在 8×H20 Qwen3-32B 上做，但沒有拆出通訊干擾 |
| **DuetServe** | **TP**；PP／EP 沒提 | Qwen3-32B **TP8、8×H100**（附錄 B Table 3）；正文 Qwen3-14B TP2 | 沒有描述跨 rank 協調（單一 scheduler 決定一組 (Sp,Sd,k)，各 rank 推論上用同一組）。**all-reduce 成本模型＝啟動延遲＋NVLink 傳輸項＋reduction 運算項**，最後一項 ∝ 1/Π_SM(S)，隨分區 SM 數縮放（§4.1，公式細節以原文為準；pdftotext 抽出來的公式有亂碼）＝承認通訊在分區內跑 | **有建模、沒有量干擾**。自承多節點通訊建模是 future work。TP8 對 Dynamo：吞吐 8.02 vs 5.69 req/s，但 **TBT 104.7 vs 23.1 ms** |
| **RAPID-Serve** | 論文只寫 8×MI300X；**自己的 TP 值沒寫**，只寫跨卡基線是 4P4D、各 TP4（詞幹 grep 只有這一處命中） | LLaMA-3.1-70B、Mixtral 8×7B，8×MI300X | 沒有描述 | 沒有量（只量 P↔D 記憶體干擾 2–5%） |
| **AgentServe** | 單卡；多卡列為 future work（§2 已記） | — | — | — |
| **POD-Attention** | 和 TP 正交（只改 attention kernel，每個 rank 本地）；Llama-2-7B／Llama-3-8B 用 2×A100 | 2×A100 | 不需要協調（kernel 內 CTA 排程） | 不適用 |
| **NanoFlow** | **TP8**（Llama-2-70B 8×A100 DGX；另有 Qwen2-72B、Mixtral 等）；PP 只在背景提 | 8×A100 | 不是 P/D 切分，是 nano-batch 在卡內重疊運算／記憶體／網路 | **有量**：成對 profile GEMM、GEMV、network kernel 的干擾，並掃 thread block 數（§4.1.1）。最接近「通訊佔 SM」的量測，但不是 PD 情境 |
| **Sarathi-Serve** | TP、**PP**（Falcon-180B，2-way PP×4-way TP） | Falcon-180B | 時間多工：uniform hybrid batch 讓 micro-batch 等長，PP bubble 變少 | 不適用 |
| **gLLM**（SC '25，2504.14775，和 Bullet 同一組 SYSU） | **PP**（和 TP 比較） | Qwen2.5-14B／32B、Llama-3.1-100B（由 405B 縮小）；4×L20／4×A100-40G／4×A800，含跨節點 | 時間多工：decode token 在各 micro-batch 間平均分配，prefill token 依 pending 量和 KV 使用率調，以消除 PP bubble | 不適用 |
| **TD-Pipe**（2506.10470） | **PP**（PCIe-only 4 卡） | Llama2、Qwen | 時間上分開 P、D（一批 P 接一批 D），減少換 phase 造成的 PP bubble；可以看成「PP 下的時間版 PD 分離」 | 不適用 |
| **DynaServe**（2504.09285） | 跨 instance 的 micro-request 切分（不是同卡切 SM） | Qwen-2.5 14B／32B／72B | 不是同卡 PD，只當鄰近工作 | — |
| **ExpertPlex／GC-MoE**（§2.4 已記） | EP | 8×H800／H20 | ExpertPlex：attention 仍跨卡分 P/D，只在專家 GPU 上做同卡 P/D；GC-MoE：green ctx 切的是「dispatch 通訊 SM／GEMM SM」，不是 P/D | GC-MoE 是唯一用 green ctx 給通訊專屬分區的（但沒有 P/D） |

URL：semi-PD https://arxiv.org/abs/2504.19867 ・ MuxWise https://arxiv.org/abs/2504.14489 ・ Nexus https://arxiv.org/abs/2507.06608 ・ Bullet https://arxiv.org/abs/2504.19516 ・
DuetServe https://arxiv.org/abs/2511.04791 ・ RAPID-Serve https://arxiv.org/abs/2601.11822 ・ POD https://arxiv.org/abs/2410.18038 ・ NanoFlow https://arxiv.org/abs/2408.12757 ・
Sarathi https://arxiv.org/abs/2403.02310 ・ gLLM https://arxiv.org/abs/2504.14775 ・ TD-Pipe https://arxiv.org/abs/2506.10470 ・ DynaServe https://arxiv.org/abs/2504.09285 ・
SGLang pdmux：`python/sglang/srt/multiplex/{pdmux_context,multiplexing_mixin}.py`、`distributed/parallel_state.py`（tag v0.5.6）；
移除 PR https://github.com/sgl-project/sglang/pull/43898 ；DP/EP 對齊 PR https://github.com/sgl-project/sglang/pull/42413 、https://github.com/sgl-project/sglang/pull/42513 ；Marlin 死鎖 https://github.com/sgl-project/sglang/pull/37905 。
Semi-PD 程式：`python/sglang/srt/entrypoints/engine.py`（約 590–640 行）、`python/sglang/semi_pd/utils.py`、`server_args.py`（約 290 行）。
Bullet 程式：`python/sglang/srt/managers/tp_worker.py`（約 248–268 行）、`python/sglang/srt/bullet/shared_mng.py`。

### 10.3 已解決的部分

- **TP 下同卡 PD 能跑，也有收益**：MuxWise TP8 70B、Bullet 8×A100 70B、DuetServe TP8 32B、semi-PD TP8 671B。[已證]
- **P／D 用兩套 NCCL communicator、各自在自己的分區 stream 上跑**，避免兩個 phase 搶同一個 communicator 而死鎖：semi-PD 用 P、D 分開的程序和 port；SGLang pdmux 用複製出來的 prefill TP group 加 current-stream pynccl。[已證]
- **PP＋同卡 PD 可以跑通**：semi-PD 405B TP8×PP4，P、D 各走自己的 P2P 鏈。[已證]，但只在 DistServe 版的實作上，SGLang fork 沒有 PP。

### 10.4 尚未解決（我們可以主張的缺口）

| # | 缺口 | 強度 |
|---|---|---|
| G1 | **同卡 PD 下的通訊干擾沒人量**：P 的 all-reduce（大訊息、頻寬綁）和 D 的 all-reduce（小訊息、延遲綁）同時佔 NVLink；NCCL kernel 被限制在分區內 SM 時變慢多少；D 分區很小時 all-reduce 的 reduction 會不會變成瓶頸（DuetServe 模型的 Π_SM 項暗示會，但沒驗證） | 【針對性搜尋沒找到】；本節讀過的 8 篇 [已證] 沒有量 |
| G2 | **各 rank 切法一致性與協調協定沒人研究**：現有系統都假設 SPMD 一致；Bullet 的實作可能不一致（[推論]）；SGLang PR #42413 已經碰到 DP／EP 下各 rank 必須對齊的問題，但沒合併、也沒在 GPU 上驗證（[已證]）；沒有人分析「某 rank 的 D 分區先跑完、在 all-reduce 等其他 rank」造成的跨 rank straggler，也沒人分析各 rank 切法不同時（例如 floorsweeping 讓各卡 SM 佈局不同、§2.4 Die-scaling）的影響 | 【針對性搜尋沒找到】＋[推論] |
| G3 | **EP／MoE all-to-all 與同卡 PD**：沒有系統把 EP 當設計對象；SGLang pdmux 的 EP group 沒有複製（[已證]）、對齊 PR 未合併。P、D 的 dispatch／combine 要用同一個 communicator 還是兩個？DeepEP 這類吃 SM 的通訊 kernel 要放在哪個分區？ | [已證]（沒人做）＋[推論]（問題本身） |
| G4 | **用同卡共置填 PP bubble**：semi-PD 在 PP 下跑了 SM 切分，但沒有分析 bubble（[已證]：全文無 `bubble`）；Sarathi／gLLM／TD-Pipe 都用時間多工解 PP bubble。沒有人刻意在 PP stage 內用 SM 切分讓 P 填 D 的 bubble（或反過來），也沒人量過切分後的 bubble 比例 | 【針對性搜尋沒找到】 |
| G5 | **PP stage 對兩個 phase 都平衡**：prefill 和 decode 各層的成本比例不同（attention 佔比隨上下文長度變），一種 layer 切法沒辦法同時平衡 P 和 D；semi-PD 自己也說「P、D 必須同一種平行」，並以 DistServe 的實驗主張這不重要（只測 TP vs PP，沒有測 stage 不平衡） | [已證]（限制來自原文）＋[推論]（不平衡的機制） |
| G6 | **TP 下的 TBT 代價**：DuetServe TP8 的 TBT 是 Dynamo 的 4.5×（104.7 vs 23.1 ms）。同卡 PD 在 TP 下省了 GPU，但 decode 的延遲不見得守得住，而且沒有人拆解這段 TBT 有多少來自 all-reduce | [已證]（數字）＋[推論]（原因） |
| G7 | **多 rank 下重切的成本**：semi-PD 重切要重啟 MPS 程序，多 rank 時要重建 NCCL；green ctx 重切要先讓所有 rank 對齊（pdmux 在合併點做 CPU all-reduce）。重切延遲沒有人在多卡下量過 | [已證]（機制）＋【我讀的這幾篇沒做】（量測） |

### 10.5 對本專題的含義（推論）

- 如果主張「同卡 PD 省 GPU」，一定會被問「大模型怎麼辦」。最誠實的答案是：**TP 內每卡同切，已有先例；但通訊干擾、跨 rank straggler、EP 這三點是空白**。可以把 G1／G2 做成量測型貢獻：
  - 在 TP2／TP4 下量「P、D 的 all-reduce 同時跑」對 ITL 的影響。
  - 量 all-reduce 延遲隨 D 分區 SM 數的變化。
  - 硬體需求低：nano4 上 2 卡就能做。
- 如果要動手，SGLang 上游已經沒有 pdmux，需要從 v0.5.6 起手，或用自己的 mini 實作，接 2 卡 NCCL。

### 10.6 搜尋紀錄（本節）

web：`gLLM global balanced pipeline parallelism token throttling LLM serving arXiv`；`TD-Pipe temporally disaggregated pipeline parallelism LLM inference prefill decode arXiv`；
`DynaServe LLM serving prefill decode elastic disaggregation arXiv`；
`intra-GPU prefill decode SM partition pipeline parallelism bubbles co-located prefill fill pipeline bubble LLM serving`（extended）；
`NCCL all-reduce interference concurrent kernels SM partition green context communication compute overlap LLM inference contention`（extended；只找到非 PD 的通訊／運算重疊工作：
Zero-SM NCCL 2611.18075、GCOverlap（Chalmers 論文）、ParallelKittens、GC-MoE、Mosaic，皆 [摘要]）；
`2026 arXiv prefill decode spatial multiplexing one GPU tensor parallel ranks straggler synchronization SM allocation consistent across ranks`（無符合）。
GitHub：`gh search prs -R sgl-project/sglang pdmux`。
**缺口**：gLLM、TD-Pipe 只讀了摘要與 bubble 段落，評估組態沒細讀；Nexus 沒開源；DuetServe 程式沒找到；MuxWise artifact branch（`ykcombat/sglang`）沒讀，論文版的多卡行為以 SGLang PoC 代替（兩者是否同一份程式碼未查證）。
