# BWA 新穎度補查：執行期頻寬／流量控制（同卡 PD 與 GPU 多租戶）

- 查核日期：2026-12-08（只上網查，0 SU，沒有碰叢集）
- 查核對象：**實際上線的 BWA**（`pd/BWA_PLAN.md` §4.0′ M2b），不是 §2–§3 的 token bucket 原始計畫：
  - 致動器是 9 階梯子：Y1／Y2／Y4（decode 讓出）、pmoe（原點＝pd_prio_go，整卡共用＋stream priority）、
    pm85／pm70／pm55／pm40（prefill **每層** duty-cycle pacing，host 在每層 eager attention 斷點決定要不要發 pace／sleep）、pm@40（40 SM green context）。
  - 控制器：在已承諾的階上湊滿 N＝500 筆**完成請求**，依「只 TTFT 未達／只 TPOT 未達／兩者都未達」做符號檢定，往讓出側或限 prefill 側走一階；有 dwell 與單側穩定性保護。
  - 沒有 per-warp token bucket、沒有借用量、沒有 η 進決策；這幾項已在 survey §9 查過，本檔不重查。
- **與既有調查的關係**：委託說「只做過一次針對性搜尋」已經過期。`docs/same-gpu-pd-survey.md` §9（12-04）與 §9.8（12-05）
  已查過 Beaver、SGDRC、FGPU、BWLOCK++、Aghilinasab TCAD'20、TGS、Orion、Tally、REEF、LithOS、Paella、Gpulets、MuxServe、
  NVIDIA MIG 節流專利、CCBP（TACO'18）、PCC 家族、hostCC、硬體 source throttling。本檔**只寫新增的命中**，舊條目以節次引用。
- 標記：**[原文]**＝讀到原文段落（PDF 轉文字後 grep，或 WebFetch 要求逐字引用並附節次）；**[摘要]**＝只讀 arXiv 摘要；**[搜尋結果]**＝只有搜尋引擎摘要，未查證。
  「沒找到」一律寫成「針對性搜尋沒找到」並附查詢字串（§6），不等於沒人做。

---

## 1. 結論先講（分三個軸判定）

| 軸 | 判定 | 最接近的先例 | BWA 的差異 |
|--|--|--|--|
| **A. 致動器**：對一個 GPU kernel 串流插入 idle（duty-cycle pacing），保護共置的另一個工作 | **【有人做】** | **GPUColo**（ICDCS'24，新命中）：週期性讓 training 睡眠，睡眠長度由回授控制器依 inference 延遲對 SLO 調整，外圈再調 MPS thread %；**Beaver** Fig. 9(b) 的 uniform-throttling（跑固定時間、停可調時間）當基線；NEC 專利 US9135741：「periodically stopping JN's execution for an adjustable period of time」；Ripple（2611.01067）：LLM forward 以層為單位發 grant，budget 不夠就等 | GPUColo 是秒級（iteration 後睡 0.2–0.8 s、控制週期 4 s）、跨 process、單向保護；BWA 是**同一個 serving engine 內、每層（ms 級）**、兩個 phase 共用權重與 KV |
| **B. 控制器**：依完成請求的 SLO 結果，往「未達那一邊」移資源 | **【有人做】** | **semi-PD Algorithm 1**（2504.19867，§5）：「we increase the SM ratio step by step for the phase with the failed latency」；GPUColo 的內圈（延遲對 SLO 的差算下一期睡眠長度）；Chiron（batch size 的 MD） | semi-PD 的致動量是 MPS SM%，訊號是視窗內 TTFT／TPOT 對 SLO；BWA 用「未達類型組成」做**符號檢定**、以 duty／讓出／SM 合成的梯子為狀態、原點是不限流的整卡共用 |
| **C. 被控制的量**：記憶體頻寬本身 | **BWA 不能宣稱直接控頻寬**（自家證據也不支持：`pd/MEASURE.md` 記 pm 軸是「每次 fused_moe 後睡一段」的工作週期，且三個 pmoe 組合的損失「不在頻寬端」、限 pmoe 頻寬對 s8x4 只 +0.4%） | 直接控 GPU 頻寬的只有 SGDRC／FGPU（coloring，空間切分）、Beaver（PTX 閘門，開關式）、硬體提案（CCBP、Dai HPCA'18、ISPASS'21 BM、NVIDIA MIG 專利）；survey §9.2 | M2b 的 pm 階是**時間上的 duty pacing**，不量也不限 bytes；梯子依實測施壓者速度排序，不依名目 duty。報告要寫成「受頻寬干擾驅動的 pacing」，不要寫「頻寬分配器」 |

一句話：**三個軸各自都有先例**（GPUColo 幾乎同時佔了 A＋B，只是粒度粗、單向、不是 PD）。
BWA 能主張的只有**組合與情境**：同卡 PD、單一 engine 內、每層粒度、**雙向**梯子（同一條軸上既能限 prefill，也能讓 decode 讓出），
並以完成請求的未達類型做符號檢定來選階，原點是不限流的 stream priority 共用。

---

## 2. 本次新增命中（survey §9 沒有的）

### 2.1 GPUColo — **最接近的先例，必引**
- 出處：「Latency-guaranteed Co-location of Inference and Training for Reducing Data Center Expenses」，The Ohio State University；
  發表處 ICDCS 2024 **[搜尋結果]**（PDF 首頁沒印會議名）。PDF：https://par.nsf.gov/servlets/purl/10560010 **[原文]**
- 控制什麼：co-located training 的**睡眠長度**（內圈）＋MPS active thread %（外圈）。
  - 原文：「put the training jobs into periodic sleep … after each iteration of a training process (approximately 0.4 to 0.8s …), the training process can be put into sleep for about 0.2 to 0.8 seconds」。
  - 實作：「If the byte code of the training workload is available, a sleep function can be inserted as part of instrumentation. If the byte code is not available … pause the training process using signal SIGSTOP and resume it … using signal SIGCONT」。
- 回授：「an inner-loop inference latency controller that adjusts the sleep interval of the training jobs to dynamically control the latency of the co-located inference jobs」；
  控制週期 4 s；外圈 100 s 調 MPS；控制器依「well-established feedback control theory」＋system identification 設計。
- 機制說法：「GPU thread resources can be temporarily released」——講的是 thread／SM，不是頻寬。全文（pdftotext）grep `bandwidth` **0 次命中**。
- 自述：「GPUColo is also the first to use periodic sleep of training jobs with MPS for a two-tier control solution」；它列的最接近先例是 GSLICE（只共置 inference、動態分配 GPU 資源），沒有引更早的 sleep 式節流。
- 他們也量到「Sleep」單獨用時調整範圍小、「Sleep+MPS」範圍大 ⇒ 和 BWA 梯子「duty 軸＋SM 軸」的組合同一思路。
- **和 BWA 的差異**：(1) 粒度：iteration 級、秒級 vs 每層、ms 級；(2) 方向：只保護 inference，training 永遠是被限的一方 vs BWA 雙向（Y 階讓 decode 讓出）；
  (3) 情境：inference＋training 兩個 process vs 同一個 LLM engine 的 P／D，共用權重與 KV；(4) 訊號：平均 batch 延遲對 SLO 的差 vs 完成請求的未達類型符號檢定；
  (5) 原點：BWA 從完全不限的 stream priority 共用出發（GPUColo 的初始 MPS 設定本次沒讀到，不比較）。

### 2.2 Ripple — 層級 grant＋slack 換算成 GPU byte 預算
- 出處：「Ripple: Deadline-Aware CPU–GPU Sharing for Embodied Inference」，arXiv 2611.01067v1（MBZUAI；沒有列會議）**[原文，WebFetch 逐字引用]** https://arxiv.org/html/2611.01067v1
- 控制什麼：GPU（含 LLM prefill／decode）的發送時機。forward 切成 unit（§4.1：「transformer layers, the output head, and the attention/MLP blocks」），
  scheduler「authorizes a contiguous run of units」、「selects the longest grant that fits it, and charges its volume to every active CPU job」；
  預算不夠就「budget wait」（§5.3）。
- 回授：摘要「translates each CPU job's deadline slack into a GPU-byte budget」；interference 模型「updates it constantly by new data points collected upon PT job completion」（§4.1，least squares＋exponential forgetting）。
- 被保護的是 **CPU 即時工作**（UMA，DGX Spark GB10）：「only the CPU tasks need bandwidth protection」（§3）。prefill「at full width」，SM 縮窄只用在 decode（§4.2–4.3）。
- **和 BWA 的差異**：受害者是 CPU，不是同卡的另一個 GPU phase；UMA 平台；單向。但「LLM 每層發送閘門＋從完成工作學到的干擾模型」這兩個零件已經有人用了，
  報告**不能**把「層級 pacing」當成新點。

### 2.3 NEC 專利 US9135741（HPDC'12 對應）
- 「Interference-driven resource management for GPU-based heterogeneous clusters」**[原文：Google Patents 頁，WebFetch 逐字引用]** https://patents.google.com/patent/US9135741
- 「the thread sets a flag which causes either the next CUDA or MPI call to be blocked」；「The length of the throttling period is dynamically adjusted based on whether the interference criterion … is satisfied」；
  監測量是 kernel frequency（連續 kernel 呼叫數 ÷ 經過時間）；claim 12：「periodically stopping JN's execution for an adjustable period of time」。
- ⇒ **「週期性停一個 GPU 工作、停多久依干擾回授調整」已有專利**（申請年份未在頁面上確認；對應論文是 HPDC'12，但論文本身的節流段落沒讀）。粒度是 CUDA 呼叫、回授是干擾判準（不是 SLO）、目標是叢集內 job，不是 PD。
- survey §9.5 原本標【搜尋摘要，未查證】，本次已讀到 claim 文字，**更正為已查證**。

### 2.4 Beaver Fig. 9(b) 重讀（survey §9.3 只讀到命中段）
- 出處：arXiv 2610.02522v1 **[原文，pdftotext 全文]**
- uniform-throttling 原文：「a uniform-throttling frontier obtained by repeatedly running the co-tenant for a fixed interval and then idling it for a configurable interval … Sweeping the idle interval produces different throughput and deadline miss rate trade-offs」；
  「Even the safest uniform-throttling point remains above 0.1% miss rate」。⇒ 是**離線掃參數的靜態 duty 基線**，不是執行期回授；Beaver 自己的 guard 是開關閘門（「If any bit is set, the participating threads briefly back off and poll again」）。
- 動機段：「coarse-grained or reactive throttling cannot protect vRAN's tail latency」——對 hard deadline 他們主張反應式節流不夠；BWA 是軟 SLO，這句不直接反駁 BWA，但評審可能拿來問。
- Beaver 的 co-tenant 是整個 vLLM（含 prefill 與 decode），P／D 之間沒有分別控制。

### 2.5 其他命中（定位用，不構成新穎度威脅）

| 工作 | 控制什麼 | 機制 | 是否 LLM PD | 與 BWA 的差異 | 標記 |
|--|--|--|--|--|--|
| Mosaic（2610.07504，2026-10） | 逐 kernel admission（預測 HP 延遲後才放 BE kernel）＋離線選 SM 分區 | 預測式；「throttling」只指 BE 吞吐被壓低 | 否（LLM 只當 HP 工作負載） | 有 L2／HBM 頻寬當**預測特徵**，沒有頻寬致動；沒有依 SLO 結果的閉迴路 | [原文，WebFetch §1、§4.3、§5] |
| Predictable LLM Serving on GPU Clusters（2508.20274） | 每 1–5 s 看 p99＋PCIe／SM／頻寬計數器，違反 SLO 就節流背景租戶 I/O、換 MIG | 叢集層回授 | 否 | 粗粒度、I/O 節流，不是 kernel pacing | [搜尋結果] |
| TaiChi（2508.01989） | P-heavy／D-heavy instance 比例＋各自 chunk size（三個 slider）；flowing decode、length-aware prefill 排程 | 時間多工＋跨 instance | 是（聚合 vs 分離之間） | 不是同卡並行，沒有 pacing | [搜尋結果] |
| DynaServe／Libra（2504.09285；NSDI'26） | 每個請求切成最多兩段 micro-request，跨 GPU 平衡 | 全域排程 | 跨卡 | 沒有同卡頻寬或 pacing | [搜尋結果] |
| Adrenaline（2503.20552） | 把 decode attention 卸載到 prefill instance，load-aware 決定卸載量 | 跨卡 | 是 | 提升 prefill 卡的頻寬利用率，不節流 | [搜尋結果] |
| gLLM（SC'25，2504.14775） | Token Throttling：每個 micro-batch 的 prefill／decode token 數分開定 | batch 組成 | PP 跨卡 | 「throttling」是 token 數，不是 kernel 速率 | [搜尋結果] |
| FlowPrefill（2602.16603） | operator 邊界當搶佔點、事件驅動排程 | prefill 之間的搶佔 | 是（TTFT） | 搶佔不是 pacing，沒有 P／D 並行 | [搜尋結果] |
| SLOs-Serve（2504.08784）、PolyServe、QoServe | chunk 大小、batch、admission | 時間多工 | 混批 | 同上 | [搜尋結果] |
| Load-Aware Prefill Deflection（2607.02043） | 把 prefill 以 chunk 混進 decode 節點，選「不讓 decode 超 TBT SLO 的最大 chunk」 | 時間多工 | 是 | 依 TBT 餘裕定 chunk，不是 pacing | [摘要] |
| DepthPivot（2612.07221，2026-12） | P→D 交接層數＋decode 端依 TPOT 餘裕選剩餘 prompt 的 chunk | 跨池 | 是 | 依 TPOT margin 調 chunk，時間多工 | [摘要] |
| Reservoir「Tokens in the Bank」（2612.10091，2026-12） | 累積 deadline＋slack 儲備決定 chunk 大小 | 時間多工 | 混批 | 同上 | [摘要] |
| POD-Attention（2410.18038）、NanoFlow | 單一 kernel 內 P／D attention 交錯（POD）、nano-batch 重疊（NanoFlow） | kernel 內／operator 重疊 | 是（混批） | 不切 SM、不節流，靠重疊提升利用率（survey §1） | 見 survey §1 |
| GreenLLM（2508.16449） | SLO-aware DVFS，P／D 分開調頻 | 頻率 | 是 | 致動量是時脈 | [搜尋結果] |
| ECLIP（2506.12598）、RAPID-Serve（2601.11822） | AMD CU masking | 空間切分 | RAPID-Serve 是同卡 PD | RAPID-Serve 原文說 CU masking「cannot partition the memory subsystem」、AMD 沒有不靠虛擬化切記憶體的機制 | [搜尋結果]（RAPID-Serve 另見 survey §2） |
| NVIDIA MIG 文件 | 比較表「Memory Bandwidth QoS」一列 No／No／Yes | 硬體 memory slice | — | 欄名沒抓到，推論是 streams／MPS／MIG；Dynamo 文件說 MPS、dmem 都不切頻寬 | [搜尋結果] |
| Dai et al. HPCA'18「Accelerate GPU concurrent kernel execution by mitigating memory pipeline stalls」 | 限制並行 kernel 的 in-flight 記憶體指令數 | 硬體（模擬） | 否 | survey §9.4(b) 標的 issue quota 未證實；本次只確認題名 | [搜尋結果] |
| 2026-12-03 後 arXiv（SiblingAttention、XPool、Throughput optimal batching 等） | — | — | — | 沒有任何一篇做頻寬或 kernel 速率控制 | [摘要／題名] |

---

## 3. 最窄而誠實的新穎度陳述

> 在我們查到的範圍內（2023–2026 論文、arXiv 至 2026-12-08、少數專利與廠商文件；查詢字串見 §6），
> 「以週期性 idle（duty-cycle）節流一個 GPU 工作來保護另一個工作，並在執行期依回授調整節流強度」已有先例
> （GPUColo ICDCS'24 依推論延遲對 SLO 調睡眠長度；NEC US9135741 依干擾判準調停止時間；TGS 依 production kernel 抵達率調 launch 速率；Beaver 以固定 duty 當基線），
> 「依哪一邊 SLO 未達就往哪邊移資源」也已有先例（semi-PD Algorithm 1，致動量是 SM%）。
> **我們沒有找到**把這類執行期 pacing 用在**同一張 GPU 上同一個 LLM serving engine 的 prefill 與 decode 之間**、
> 以**每層**為粒度、且同一條梯子上**雙向**（限 prefill 的 duty 階、讓 decode 讓出的 Y 階、SM 階）並以
> 完成請求的 TTFT／TPOT 未達類型做符號檢定、從不限流的整卡共用原點出發逐階移動的工作。

**不要主張**：
- 「第一個在 GPU 上做執行期頻寬節流／pacing」（GPUColo、NEC 專利、TGS、Beaver）。
- 「第一個頻寬控制」：M2b 沒有量或限 bytes，pm 階是時間 duty；要說「受頻寬干擾驅動的 pacing」。
- 「第一個層級 pacing」（Ripple 的層級 grant；MuxWise 的層級 prefill 切分是搶佔用途）。
- 「第一個 SLO 驅動的 P／D 資源移動」（semi-PD、Bullet、Nexus、DuetServe 都依 SLO 調 SM）。
- 「控制器是新的」（semi-PD 方向法則＋survey §9.8 的 PCC 家族）。

---

## 4. 必引、要正面比較的先例

1. **GPUColo**（ICDCS'24）：致動器＋回授幾乎相同，報告要明講差異是粒度（秒 vs 層）、方向（單向 vs 雙向）、情境（訓練＋推論 vs 同 engine 的 P／D）。
2. **semi-PD**（2504.19867，Algorithm 1）：同卡 PD、依未達那一邊移 SM 的控制器；BWA 的符號檢定是它的統計化版本，致動量從 SM% 換成 duty／讓出／SM 梯子。
3. **Beaver**（2610.02522）：同卡（vRAN＋vLLM）的合作式 HBM 閘門；它的 uniform-throttling 就是固定 duty 基線，而它證明閘門勝過固定 duty（hard deadline）。BWA 應附「固定 duty 階」對照（已有：固定 Y1、固定 pm 階臂）。
4. **TGS**（NSDI'23）、**Orion**（EuroSys'24）：opportunistic 工作的 launch 速率／DUR_THRESHOLD 節流（survey §9.2）。
5. **Ripple**（2611.01067）：LLM 層級 grant＋從完成工作學干擾，受害者是 CPU。
6. **NEC US9135741**：週期性停止＋停多久依干擾回授。
7. 同卡 PD 系統群（MuxWise、Nexus、Bullet、DuetServe、RAPID-Serve）：都只控 SM，頻寬只建模或不管（survey §2、§4.2）。

## 5. 會推翻新穎度主張的情況

- 目前**沒有找到**任何一篇在同卡 PD（同一 engine、P／D 並行）上做執行期 pacing 或 decode 讓出、並依 SLO 回授選強度的工作。
- 最可能的推翻來源（未查完，見 §7）：
  - GPUColo 的後續作品：web search 沒找到 LLM／PD 版（§6 第 19–20 條），但沒用引用資料庫逐篇查。
  - SGLang／vLLM：issue／PR 標題搜尋沒找到 prefill pacing（§6），程式碼本身沒查。
  - 中文或非 arXiv 的會議論文（ACM DL／IEEE Xplore 全文索引沒查）。
- 若有人把 GPUColo 式 sleep 迴圈套到同卡 P／D，BWA 剩下的差異只有「雙向梯子＋符號檢定」，那就不足以當主要貢獻。

---

## 6. 本次查詢字串（WebSearch 都是 standard，標 extended 的例外）

1. `TaiChi prefill decode aggregation disaggregation SLO latency shifting LLM serving`
2. `DynaServe unified elastic prefill decode LLM serving micro-request split`
3. `GPU kernel duty cycle throttling idle insertion protect co-located latency-critical kernel interference`
4. `Adrenaline attention offloading prefill decode memory bandwidth utilization LLM serving`
5. `gLLM token throttling pipeline parallel prefill decode balance`
6. `Phull Interference-driven resource management GPU-based heterogeneous clusters HPDC 2012 throttling`（⚠ 含論文作者姓氏，違反「查詢不放人名」的指示；不含使用者資訊）
7. `LLM serving throttle prefill to protect decode TPOT same GPU concurrent kernels rate limit prefill launch`
8. `NVIDIA MIG user guide "memory bandwidth QoS" MPS streams comparison table`
9. `AMD CU masking memory bandwidth interference co-located kernels isolation ROCm study`
10. `"memory bandwidth" partitioning GPU concurrent kernels QoS simulation HPCA Dai "issue quota" spatial multitasking`（⚠ 同上，含論文作者姓氏）
11. `layer-wise pacing prefill sleep between layers protect decode same GPU green context stream priority LLM`
12. `FlowPrefill preemption prefill operator-level TTFT SLO LLM serving`
13. `memory bandwidth throttling best-effort GPU kernel protect latency-critical inference runtime feedback SLO 2025 2026`（extended）
14. `SLOs-Serve multi-SLO LLM serving chunked prefill dynamic programming burst`
15. `"stream priority" prefill decode same GPU decode yields prefill LLM serving SLO adaptive priority inversion`
16. `GPU co-location memory-intensive kernel throttled by delaying launches feedback controller tail latency inference "launch rate"`
17. `intra-GPU prefill decode interference mitigation throttle prefill memory bandwidth decode TPOT controller 2026 arXiv`（extended）
18. `GPUColo co-locating training inference SLO feedback MPS thread percentage`
19. `"Latency-guaranteed Co-location of Inference and Training" cited LLM serving periodic sleep`（找 GPUColo 後續：沒找到 LLM 版；同查詢冒出 LeMix、ConServe、Valve、MOLT，皆是線上／離線或訓練共置，無 P／D pacing）
20. `LLM inference co-location periodic sleep feedback control SLO GPU sharing prefill decode 2025`（命中 Berth 2611.25091，已在 survey §9.4(e)：只在沒有請求需要 GPU 時餵 BE 工作，明寫不管 L2／頻寬）
21. `sglang OR vllm prefill sleep yield decode same GPU throttle prefill kernel issue pull request pdmux`（沒有相關 PR／issue）

`gh search issues`（sgl-project/sglang、vllm-project/vllm 各查）：`prefill throttle decode interference`、`prefill sleep decode same GPU`、`pdmux yield`、`throttle prefill`（sglang）、`prefill throttling`（vllm）——都沒有「prefill pacing／sleep 保護 decode」的 issue；`pdmux` 只有 #37904 等 bug 回報。

arXiv API（export.arxiv.org，皆加 `AND submittedDate:[202612030000 TO 202612082359]`）：
`abs:prefill AND abs:decode`（21 筆）；`abs:GPU AND abs:"memory bandwidth"`（3）；`abs:GPU AND abs:sharing`（31）；
`abs:GPU AND abs:interference`（0）；`abs:GPU AND abs:throttling`（1，無關）；`abs:LLM AND abs:serving AND abs:GPU`（12）。
另以 `id_list` 取 2612.10091、2612.07221、2612.08824、2607.02043、2501.08090 的摘要。

直接讀原文：Beaver PDF（pdftotext 全文 grep `uniform-throttl`／`back off`／Related Work）；GPUColo PDF（NSF PAR，pdftotext）；
Ripple HTML、Mosaic HTML、semi-PD v1 HTML（§5）、US9135741 Google Patents 頁（WebFetch 要求逐字引用）。

## 7. 缺口（未做）

- GPUColo 只讀了內外圈設計段與相關研究段落的結尾，評估節沒逐段讀；發表處只有搜尋結果。後續作品只用 web search 找（§6 第 19–20 條），沒有用引用資料庫（Google Scholar「Cited by」）逐篇查。
- TaiChi、DynaServe、Adrenaline、gLLM、FlowPrefill、SLOs-Serve、GreenLLM、ECLIP、2508.20274 只有搜尋結果；
  HydraServe、ConfluxServe 後續、LoongServe 沒有另查（survey §1 已記 LoongServe 不是同卡 PD；ConfluxServe 見 wiki-notes 11-23 頁）。
- NVIDIA MIG 文件比較表的欄名沒有直接打開確認；Dai HPCA'18、FGPU 全文仍未讀。
- 沒查 ACM DL／IEEE Xplore 全文、沒查 SGLang／vLLM 程式碼本身（只查了 issue／PR 標題）、沒查中文文獻。
- Ripple、Mosaic 的 HTML 只讀前 100k 字元（尾段多半是附錄與參考文獻）。
