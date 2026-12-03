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
