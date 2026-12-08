---
id: 2026-12-02-vpower-reading-list-every-paper-we-cited-grouped-by-same-gpu-pd-gpu-sharing-power-isolation-and-serving-baselines
problem: vm-final-per-sm-dvfs
kind: research
updated: 2026-12-02
confidence: medium
confidence_note: "來源範圍：本題 research/、result/ 底下的頁（不含 .bak 檔）加上隊上私有 repo opaL1022/vpower 的 README.md、docs/、pd/ 的文獻段落。每個條目的書目欄位（標題、作者、會議、年份、ID）只抄來源頁，或標【已核對】者經本次上網比對 arXiv 摘要頁。核心表 12 篇中 11 篇已上網核對標題、第一作者與 arXiv ID（Orion 無 arXiv 編號，改用出版資訊搜尋）；其餘各組全部沿用來源頁的說法，沒有再上網查。『讀到什麼程度』欄是來源頁自己標的等級，不是本頁重新讀的。會議欄若 arXiv 頁沒寫，一律註明『來源所述』。"
---

# vPower 參考文獻清單（2026-12-02）

這頁把專題 `vm-final-per-sm-dvfs`（vPower）寫過的論文、文件與原始碼收成一份清單，方便做報告與投影片時查出處。收法：先掃本題 research／result 各頁與隊上 repo `opaL1022/vpower`（README、docs/、pd/）裡出現的論文名、arXiv 編號、會議縮寫，再回到來源段落確認我們拿它做什麼。同一篇在多處出現的合併成一列。

**查證狀態的定義**

- 【已核對】：標題、第一作者、arXiv 編號（Orion 為出版資訊）在 2026-12-02 上網比對過 arXiv 摘要頁或出版資訊頁。會議欄另外註明是頁面上看到的，還是來源頁所述。
- 【未核對】：書目欄位只來自來源頁，本次沒上網查。來源頁自己標的查證等級（原文／摘要／搜尋）寫在最後一欄。
- 標「未確認」＝來源裡沒有，也沒查到。不憑記憶補。

**「引用它的頁」欄的代號**（wiki 頁都在本題 research／result；R 開頭是隊上 repo `opaL1022/vpower` 的檔）

| 代號 | 頁 |
|---|---|
| L1 | [[2026-11-13-per-sm-dvfs-literature-only-simulators-do-per-partition-voltage-and-real-hardware-work-scales-the-whole-gpu]] |
| L2 | [[2026-11-13-gpu-capp-and-ssaga-supply-the-dvfs-control-and-sensitivity-recipe-while-muxwise-supplies-the-real-gpu-sm-partition-mechanism]] |
| L3 | [[2026-11-13-gpu-state-migration-pre-copy-needs-device-dirty-tracking-and-cuda-checkpoint-runs-far-below-pcie-bandwidth]] |
| L4 | [[2026-11-13-per-sm-dvfs-beats-gpu-live-migration-as-a-final-project-because-real-hardware-cannot-do-it-and-a-virtual-dvfs-shim-already-exists]] |
| L5 | [[2026-11-13-emulate-per-sm-dvfs-with-spatial-partitioning-plus-sensitivity-stretch-and-model-power-with-v-squared-f]] |
| L6 | [[2026-11-23-same-gpu-pd-papers-split-into-three-slo-camps-and-none-models-l2-power-or-tunes-chunked-prefill-per-slo]] |
| L7 | [[2026-11-23-confluxserve-co-batches-only-the-linear-layers-across-different-sp-degrees-on-4-to-8-gpus-so-on-one-h200-only-the-waterfill-budget-and-attention-overlap-ideas-remain]] |
| L8 | [[2026-12-01-prefill-cuda-graph-is-common-and-muxwise-explicitly-dismissed-it-so-only-the-concurrent-two-graph-path-and-eagle3-on-same-gpu-pd-are-unseen-while-the-three-traps-and-the-baseline-critique-are-already-documented]] |
| L9 | [[2026-11-23-sm-partitioning-does-not-isolate-power-and-a-shared-plus-borrowable-power-share-is-the-most-balanced-semantics-on-one-h200]] |
| L10 | [[2026-12-01-the-public-muxwise-code-is-sglang-pdmux-and-on-one-h200-it-loses-to-colocate-and-to-our-pd-while-the-papers-gain-depends-on-a-chunked-prefill-baseline]] |
| L11 | [[2026-12-02-talk-outline-frame-prefill-and-decode-as-two-tenants-sharing-one-gpu-show-that-sm-partitioning-cannot-isolate-the-memory-system-then-introduce-work-conserving-priority]] |
| R-README | `opaL1022/vpower` 的 `README.md`（含「前例查核」各節） |
| R-summary | `opaL1022/vpower` 的 `docs/summary.md` |
| R-novelty | `opaL1022/vpower` 的 `docs/per-phase-tuning-novelty.md` |
| R-survey | `opaL1022/vpower` 的 `docs/same-gpu-pd-survey.md` |
| R-public | `opaL1022/vpower` 的 `docs/public-pd-implementations.md` |
| R-eval | `opaL1022/vpower` 的 `docs/same-gpu-pd-eval-settings.md` |
| R-arch | `opaL1022/vpower` 的 `pd/ARCH_PLAN.md` |

## 1. 報告會用到的核心文獻

用途欄照來源頁寫。EAGLE-3、SGLang、vLLM 是我們實驗用的元件，來源頁沒有把它們當論文逐篇讀過，所以最後一欄寫實況。

| 名稱 | 出處（會議／年份／arXiv 或 DOI） | 我們用它做什麼 | 引用它的頁 | 讀到什麼程度 | 查證 |
|---|---|---|---|---|---|
| Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve（Amey Agrawal 等） | OSDI '24（來源所述，arXiv 頁未載）；arXiv 2403.02310；DOI 10.48550/arXiv.2403.02310 | chunked prefill＋stall-free batching；所有同卡切分論文的主要 baseline；投影片「時間分享」那一格；Agrawal 等評測方法論文把它當 chunk size 調校的對照 | L6、L8、L7、L10、L11、R-novelty、R-survey、R-public、R-eval、R-arch | 摘要；另讀過 v3 評估章節（來源）；L8 對全文 grep 過 DistServe 字樣 | 【已核對】標題、第一作者、arXiv ID；會議為來源所述 |
| DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving（Yinmin Zhong 等） | OSDI 2024（arXiv 頁 comments 欄）；arXiv 2401.09670；DOI 10.48550/arXiv.2401.09670 | goodput 一詞的原始定義；跨卡分離的代表；投影片「空間切分」那一格；來源註記 12.6× 是 SLO 嚴格度比、7.4× 是對 DeepSpeed-MII | L6、L8、L7、L11、R-survey、R-public、R-eval | 原文 v3（來源） | 【已核對】 |
| Splitwise: Efficient generative LLM inference using phase splitting（Pratyush Patel 等） | ISCA 2024（主 session 2026-12-02 補查：Microsoft Research 出版頁與作者頁的 PDF 檔名 splitwise-isca24）；arXiv 2311.18677 | 跨卡分離的代表；來源記 1.4× 吞吐、成本 −20%；投影片「空間切分」那一格 | L6、L7、L8、L2、L11、R-survey、R-public | 摘要（來源） | 【已核對】標題、第一作者、arXiv ID、會議 |
| Towards High-Goodput LLM Serving with Prefill-decode Multiplexing（Yukang Chen 等；v1 名 Drift，簡稱 MuxWise） | arXiv 2504.14489（v1 2025-04-20，v3 2026-02-07）；來源頁寫 v3 版面為 ASPLOS '26，DOI 10.1145/37792…（來源頁截斷，完整 DOI 未確認）；arXiv 頁未載會議 | 同卡 PD 的主要對手；Green Context、16 SM 一階；我們用公開程式碼（SGLang pdmux）在單張 H200 對照，並指出它論文明講 prefill 不需錄 CUDA graph（§3.2.2）；摘要的 2.20× 是對多個 baseline 平均，唯一單卡數字是 1.2×（A100、Llama-8B） | L2、L6、L7、L8、L10、L11、R-README、R-novelty、R-survey、R-public、R-eval、R-arch | 原文（來源；精讀頁 L2） | 【已核對】標題、第一作者、arXiv ID；ASPLOS '26 為來源所述 |
| Orion: Interference-aware, Fine-grained GPU Sharing for ML Applications（Foteini Strati、Xianzhe Ma、Ana Klimovic） | EuroSys 2024，pp.1075–1092（上網搜尋的出版資訊頁）；arXiv 編號未確認 | 投影片 Q&A：29 組同場會講 Orion。它攔截多 client 的 kernel launch、以運算子為單位排程、依離線 profile 判斷 compute／memory；來源記為「按類別決定送不送」已有前例（我們的分通道節流對它的差別） | L11、R-README | 來源頁沒有讀全文；只有名稱與一句機制描述 | 【已核對】作者與會議年份；arXiv 編號【未核對】 |
| EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test（Yuhui Li 等） | arXiv 2503.01840；arXiv 頁未載會議 | 同卡 PD 加 EAGLE3 組合（SGLang 兩個未合併的 PR 分別做 GLM、DeepSeek-V4.1）在文獻裡找不到公開實作；另有 colocate＋EAGLE3 在吞吐類 SLO 勝出的實驗 | L8、L10、L11、R-novelty、R-survey、R-public、R-arch | 來源頁引的是 EAGLE3 的用法與 SGLang 的實作，沒有逐篇讀 EAGLE-3 論文本身 | 【已核對】標題、第一作者、arXiv ID |
| SGLang: Efficient Execution of Structured Language Model Programs（Lianmin Zheng 等） | arXiv 2312.07104（v2 2024-06）；arXiv 頁未載會議 | 我們所有同卡 PD 實驗的引擎；公開 MuxWise 程式碼就是 SGLang pdmux；原始碼與 PR 見第 6 節。來源頁引用的是原始碼與 tag，不是這篇論文 | L1、L2、L6–L11、R-README、R-summary、R-novelty、R-survey、R-public、R-eval、R-arch | 以讀原始碼為主（來源）；論文本身來源頁沒讀 | 【已核對】標題、第一作者、arXiv ID |
| Efficient Memory Management for Large Language Model Serving with PagedAttention（Woosuk Kwon 等） | SOSP 2023（arXiv 頁 comments 欄）；arXiv 2309.06180 | 這篇是 vLLM 的論文。來源頁只提到 vLLM 引擎（版本 tag、issue、baseline），沒有引這篇論文，也沒有寫我們拿它的哪個主張。投影片若要講 vLLM 才引 | 沒有任何來源頁引用這篇；vLLM 引擎本身出現在 L3、L4、L7、L8、L10、L11、R-novelty、R-survey、R-public、R-eval | 未讀 | 【已核對】標題、第一作者、arXiv ID、會議 |
| Nexus: Proactive Intra-GPU Disaggregation of Prefill and Decode in LLM Serving（Xiaoxiang Shi 等） | arXiv 2507.06608（v1 2025-07-09，最新 2025-08-07）；arXiv 頁未載會議 | 同卡 PD 的主要對手；Green Context、1% 一階。來源記 2.2× 是雙卡 Qwen2.5-14B、單卡 1.5～1.9×、沒有定義 SLO；全文搜尋 graph／eager／compile 無相關段落 | L6、L7、L8、R-README、R-novelty、R-survey、R-public、R-eval、R-arch | 原文（尾段未讀） | 【已核對】 |
| DuetServe: Harmonizing Prefill and Decode for LLM Serving via Adaptive GPU Multiplexing（Lei Gao 等） | arXiv 2511.04791（v1 2025-11-06，v2 2026-05-30）；來源頁寫 ICML 2026，arXiv 頁未載會議 | 同卡 PD 的主要對手；libsmctrl、TPC 一階；只在預測違反 TBT 時才切；最高 1.3× 吞吐，主實驗是 2 張 H100；沒有定義 SLO；論文稱 prefill 因 attention 形狀動態而不能錄 graph | L6、L7、L8、R-README、R-novelty、R-survey、R-public、R-eval、R-arch | 原文 | 【已核對】標題、第一作者、arXiv ID；ICML 2026 為來源所述 |
| Boosting LLM Serving through Spatial-Temporal GPU Resource Sharing（Zejia Lin 等，簡稱 Bullet） | arXiv 2504.19516（v4 2025-09-26）；來源頁寫 ASPLOS '26，arXiv 頁未載會議 | 同卡 PD 的主要對手；libsmctrl＋MPS；來源記公開程式碼是 TPC 級（論文寫 SM 級）、動態切分需要 repo 外的 predictor .so、重切 4.1 µs；decode 錄成單一 CUDA graph、prefill 不錄 | L2、L6、L7、L8、L10、R-README、R-novelty、R-survey、R-public、R-eval、R-arch | 原文＋讀 repo | 【已核對】標題、第一作者、arXiv ID；ASPLOS '26 為來源所述 |
| semi-PD: Towards Efficient LLM Serving via Phase-Wise Disaggregated Computation and Unified Storage（Ke Hong 等） | arXiv 2504.19867；arXiv 頁未載會議 | 同卡 PD 的主要對手；MPS 百分比、P 與 D 兩個 process、CUDA IPC 共用權重與 KV；來源記論文寫回授調比例，但公開 repo 是啟動時固定比例 | L2、L6、L7、L8、L10、R-README、R-novelty、R-survey、R-public、R-eval、R-arch | 原文＋讀 repo | 【已核對】標題、第一作者、arXiv ID（主 session 2026-12-02 補查 arXiv 摘要頁） |

核對結果：12 篇全部核對過標題與第一作者（semi-PD 與 Splitwise 的會議由主 session 2026-12-02 補查）。仍未核對：Orion 的 arXiv 編號；MuxWise、Bullet、DuetServe、Sarathi-Serve 的會議欄是來源所述。

## 2. 同卡 prefill／decode 分離與 LLM serving 排程

不含第 1 節已列的條目。

| 名稱 | 出處 | 我們用它做什麼 | 引用它的頁 | 讀到什麼程度 |
|---|---|---|---|---|
| RAPID-Serve（標題未確認，AMD） | arXiv 2601.11822 | 同卡 PD 對手；CU mask、P 與 D 兩個 process；MI300X 上 HIP graph launch 後 CU mask 不能改，用來說明 graph 與分區的衝突；跨卡分離的 p95 ITL 平均仍低約 2× | L6、L8、R-novelty、R-survey、R-public、R-eval | 原文 |
| AgentServe（標題未確認） | arXiv 2603.10342 | 同卡 PD 對手；llama.cpp、Green Context、10% 一階；消費級 GPU；重綁 6～40 µs | L6、L8、R-survey、R-public | 原文，尾段未讀 |
| FASER（標題未確認，NTU） | arXiv 2604.20503（2026-04） | draft 與 target 各一個 green context、spec 長度依 batch 與 SM 份額調；與我們「同卡 PD 加 EAGLE3」的差別：它切的是 draft／target，不是 prefill／decode | L8、R-novelty | 原文前段與摘要；L8 稱讀的是 v1 PDF 轉文字，不是逐頁通讀 |
| ConfluxServe（標題未確認；Wenhao Chen、Hong Zhang，University of Waterloo） | arXiv 2610.37810（2026-10-27，cs.DC，來源稱 venue 未載明） | 同一 batch 內線性層混批次、P／D attention 兩條 stream 並行；只評估 4～8 卡 SP，單卡只剩 waterfill 預算與 attention 重疊兩個想法；保留共享線性層的 CUDA graph | L6、L7、L8、R-arch | 來源兩處等級不同：L6 稱摘要，R-arch 稱逐字讀過設計與評估章節 |
| ExpertPlex（標題未確認） | arXiv 2607.18002 | MoE 專家 GPU 上的常駐 kernel，以 CTA cluster 為單位做 P／D 空間加時間多工；批評 MPS／Green Context 在一個 kernel 期間分配固定；強調 graph 相容 | L6、L8、R-novelty、R-arch | 原文 v2，尾段未讀 |
| POD-Attention（標題未確認） | ASPLOS '25（來源所述）；arXiv 2410.18038 | 單一 kernel 內同時做 prefill 與 decode attention；來源指出沒有一篇同卡論文拿它強化 chunked prefill 當 baseline（我們批評 baseline 選法的依據之一） | L6、L7、L8、R-novelty、R-survey、R-public | 摘要 |
| NanoFlow（標題未確認） | OSDI '25（來源所述）；arXiv 2408.12757 | 同卡 nano-batch 讓運算／記憶體／網路重疊，偏吞吐；與同卡 PD 的差別是同批內重疊，不是 SM 分區下的 PD | L2、L6、L7、L8、L10、R-novelty、R-survey、R-public、R-eval | 原文前段與摘要 |
| LoongServe（標題未確認） | 來源只寫名稱（2024 引用）；ID 未確認 | 跨 GPU 的 elastic sequence parallelism，不是同卡 PD；DistServe 與它都被 Agrawal 等批評沒對 baseline 的 chunk size 調校 | L2、L6、L7、L8、L10、R-survey、R-public、R-eval | 摘要 |
| MuxServe（標題未確認） | ICML '24（來源所述）；公開 repo 依賴的 MuxServe-vLLM 停在 2024-05-03 | 多模型共卡加 P／D 拆開共置；來源稱是唯一同時做多模型加 PD 的工作；MPS，每個 process 啟動時固定比例 | L6、R-survey、R-public | 摘要；另讀過公開 repo |
| On Evaluating Performance of LLM Inference Systems（Agrawal 等） | arXiv 2507.09019（2025-07） | 方法論批評：DistServe、LoongServe 沒依 workload 調 DeepSpeed-MII chunk size，稱為 critical fairness anti-pattern；支持我們「同卡 PD 的大倍數有一部分來自 baseline 選法」的論述 | L8、R-survey | 原文，段落 |
| TaiChi（標題未確認，CUHK／Huawei Cloud） | arXiv 2508.01989 | 同一系統的勝負由 SLO 組合決定：寬 TTFT＋緊 TPOT 時分離贏，反之聚合贏；支持我們「tail 類與吞吐類 SLO 勝負不同」 | L8、R-public | 原文 §2 |
| Revisiting SLOs and System Level Metrics in LLM Serving（Wang 等） | arXiv 2410.14257 | TBT SLO 可被手動延遲 token 操縱；chunked prefill 被 TBT 指標誤導；提出 smooth goodput；用於說明我們為何同時報 tail 與吞吐指標 | L8 | 原文 §3–4 |
| Revisiting Disaggregated LLM Serving for Performance and Energy Implications（作者未確認） | arXiv 2601.08833 | 指出 DistServe 分離用 ≥2 卡、colocated baseline 只用 1 卡，改加 2 卡 colocated 做資源公平比較；也歸入功耗文獻 | L1、L8 | L1 稱搜尋，L8 稱原文段落 |
| Sarathi（原版 chunked prefill 論文，標題未確認） | arXiv 2308.16369 | 與 Sarathi-Serve 的前身；chunk 加 decode token 對齊 tile 128，作為「chunk 對齊 kernel config」假說的前例 | R-novelty | 原文前段與摘要 |
| DeepSpeed-FastGen（Holmes 等，標題未確認） | arXiv 2401.08671 | chunked／SplitFuse 路線，被 DistServe 等當 baseline | L7 | 未讀（引自 ConfluxServe 的參考文獻） |
| SpecServe／AdaSpec（標題未確認） | arXiv 2503.05096 | 依 batch 與接受率調 spec 長度；對照「依 prefill 負載調 spec 長度」這個我們未做的構想 | R-novelty | 摘要 |
| The Synergy of Speculative Decoding and Batching（標題以來源為準） | arXiv 2310.18813 | 離線 profile 一張 batch→spec 長度的查表；同上對照 | R-novelty | 摘要 |
| Die-scaling（標題未確認） | arXiv 2609.24270（來源標 ASPLOS '27） | H200 floorsweeping、Green Context 分配順序、split L2 NUMA；PD multiplexing 中讓資料 NUMA-local，H200 decode +14.3%；用來提醒 SM 擺放效應 | L6、R-novelty | 原文 v1，尾段未讀 |
| DuoPD（標題未確認） | arXiv 2610.26131 | 純模擬；Green Context 量到 B200 要 72 SM（48.6%）才拿到 80% 峰值頻寬 | L6 | 原文，尾段未讀 |
| FlowPrefill（標題未確認） | arXiv 2602.16603 | prefill 內 operator 邊界協作式搶佔，阻塞 <4.5 ms，不切 SM | L6 | 原文 v1，尾段未讀 |
| Disaggregated Quantization: Specializing LLM Prefill and Decode（標題以來源為準） | arXiv 2609.26333（來源列為 NeurIPS 2026） | 與我們的差別：精度不同、P 與 D 循序、沒有同卡並行、沒有 SM 分區 | R-novelty | 原文前段與摘要 |
| DynaCore／A Shape-Adaptive Architecture with Disaggregated Quantization（標題以來源為準） | arXiv 2610.07443 | 同上，相關架構 | R-novelty | 原文前段與摘要 |
| WaveTune（SJTU＋Alibaba） | arXiv 2604.10187 | 依 wave 數 ⌈G/N_SM⌉ 分段建模選 GEMM／FA 設定；支持「SM 份額改變後 kernel 設定要重選」假說 | R-novelty | 原文前段與摘要 |
| C2CServe（標題未確認） | arXiv 2605.19481 | MIG 上 serverless serving，kernel 選擇依 MIG 大小；同上假說的前例 | R-novelty | 原文前段與摘要 |
| RaZeR（標題未確認） | arXiv 2501.04052 | 小 GEMM 故意少用 SM（10 SM 只用 8）以減少 reduction；單卡，不是分區 | R-novelty | 摘要 |

## 3. GPU 共享、干擾與隔離（MPS／MIG／時間分享相關系統）

| 名稱 | 出處 | 我們用它做什麼 | 引用它的頁 | 讀到什麼程度 |
|---|---|---|---|---|
| TGS（標題未確認） | NSDI '23（來源所述） | 控制訊號是 production kernel 到達率，AIMD 調 opportunistic 的送出率；我們的 AIMD balloon 主體已有前例，差別在訊號改為 A 的 ITL 與 MPS 空間共享；S24 結果顯示功耗優先權約等於單向 TGS | L9、R-README、R-summary | 來源只有機制描述，未讀全文 |
| FGPU（標題未確認） | RTAS '19（來源所述） | SM affinity 加 DRAM bank page coloring 硬切頻寬（要改 driver、改應用）；對比我們的黑盒做法 | R-README | 來源只有一句描述 |
| HAMi-core（開源專案） | 無論文；GitHub 專案 | launch 路徑 token bucket、依 NVML 利用率補 token；無頻寬、功耗、SLO；我們的 shim 同類 | L2、R-README | 來源只有一句描述 |
| Harli（標題未確認） | arXiv 2511.11729 | 對齊 decode step 調 SM／暫停（同程序協同設計）；對比我們跨程序黑盒 | R-README | 來源只有一句描述 |
| LLMStation（標題未確認） | ATC '25（來源所述） | 同上 | R-README | 同上 |
| FIKIT（標題未確認） | 來源只寫名稱 | 填 kernel 空隙，time-slicing，不適用 MPS | R-README | 同上 |
| Mosaic（標題未確認） | arXiv 2610.07504 | 依效能干擾限速，來源稱它明寫未建模 power throttling；我們的功耗當獨立通道的空白依據 | R-README | 同上 |
| iGniter（標題未確認） | 來源只寫名稱 | 只把功耗當預測項 | R-README | 同上 |
| Tally（標題未確認） | arXiv 2410.07381 | 改寫 best-effort kernel 做 SM 分區與 SM 內 thread block 分區，依效能干擾限速（非功耗） | R-README、R-novelty | 原文前段與摘要 |
| GPUColo（標題未確認） | ICDCS '24（來源所述） | MPS 百分比加讓 training 週期性 sleep 保推論延遲 SLO；duty cycle 保護 latency tenant 但無功耗語意；報告必引 | R-README、R-summary | 來源只有一句描述（以 OpenAlex 查得） |
| CUInterposer（標題未確認） | Middleware '24（來源所述） | CUDA 呼叫攔截，與我們 shim 同類實作手法 | R-README | 同上 |
| Heracles（標題未確認） | ISCA '15（來源所述） | CPU 上嚴格優先權前例（功耗隔離語義 1） | R-README | 來源只有名稱與會議 |
| libsmctrl（標題未確認，Bakita） | RTAS '23 論文，artifact 見 ECRTS '25（來源所述）；GitHub 位置來源多次記為 404 | TPC 級（2 SM）SM 遮罩；Bullet、DuetServe 的分區機制；L5 評估後決定不用；CUDA graph 限制的來源 | L1、L2、L4、L5、L6、L10、R-README、R-novelty、R-survey、R-public、R-eval、R-arch | RTAS '23 論文首頁已讀（L5） |
| SGDRC（標題未確認） | PPoPP '25（來源所述）；arXiv 2407.13996 | VRAM channel coloring，P40／A2000、CNN；軟體切記憶體頻寬的前例 | R-novelty | abs 頁加 HTML 前段 |
| Towards Efficient and Practical GPU Multitasking in the Era of LLM | arXiv 2508.08448 | 願景文，提議在 load／store 插延遲節流頻寬；沒有實作與評估 | R-novelty | 原文前段與摘要 |
| Understanding GPU Resource Interference One Level Deeper（標題以來源為準） | SoCC '25（來源所述）；arXiv 2501.16909 | GPU 干擾分解 | R-novelty、L6 | 原文前段與摘要（L6 稱多為摘要） |
| GOLDYLOC（標題未確認，AMD＋UW-Madison） | arXiv 2409.02227 | MI100 上 GEMM 對 GEMM 的並行調校；與我們做 PD 並行 kernel 設定的差別 | R-novelty | 原文前段與摘要 |
| Vamja（標題未確認） | arXiv 2501.17752 | GPU 功耗歸屬只歸屬不執行；功耗隔離語義 2 的最接近前例 | R-README | 來源只有一句描述 |

## 4. 功耗與 DVFS（含 per-SM DVFS 與功耗隔離語義）

| 名稱 | 出處 | 我們用它做什麼 | 引用它的頁 | 讀到什麼程度 |
|---|---|---|---|---|
| GPUWattch: Enabling Energy Optimizations in GPGPUs（Leng 等；完整作者未確認） | ISCA 2013 | 唯一量化 processor-level 對 cluster-level DVFS 差距的原文（HRTWL 13.6% 對 6.6%），並給 V/F 對照與轉換時間（500 cycle 對 10 µs），是模擬器是否建模 V/F 轉換延遲的依據 | L1、L2、L4 | 全文，只讀第 10–11 頁 |
| Improving Provisioned Power Efficiency in HPC Systems with GPU-CAPP（Straube、Lowe-Power、Nitta、Farrens、Akella） | HiPC 2018，pp.112–122；DOI 10.1109/HiPC.2018.00021 | 兩層控制（全域 PID 加 per-SM local controller）、power cap 下速度提升；per-SM 調壓調頻最完整的前例，當 baseline | L1、L2、L4、L10、R-novelty | 全文，只讀前 4 頁，評估章節未讀 |
| SSAGA: Streaming Multiprocessors Synthesized for Asymmetric GPGPU Applications（Saha 等） | TODAES Vol.22 No.3，2017；DOI 10.1145/3014163 | 敏感度配方：不同應用對頻率敏感度差異極大；4 個 V/F 域、空間多工 | L2、L10 | 期刊版只讀摘要（PDF 403）；同作者 2016 碩士論文讀過 |
| Case Study of Process Variation-based Domain Partitioning of GPGPUs（Das、LeBeane、Beckmann、Sadowski） | ASYNC 2018，pp.119–120；DOI 10.1109/ASYNC.2018.00037 | AMD gem5、24 CU、三個時脈域的 per-partition 設計 | L1 | 全文（2 頁短文） |
| CRISPIER: A CRISP-Based DVFS Implementation in gem5 for AMD GPUs（Aggarwal、Jain、Sinclair） | gem5 Workshop 2026（venue 細節未確認） | per-CU 各自時脈／電壓域的模擬實作；只有三個 microbenchmark | L1 | 全文（2 頁） |
| Harmonia: Balancing Compute and Memory Power in High-Performance GPUs（Paul、Huang、Arora、Yalamanchili） | ISCA 2015，pp.54–65 | 運算與記憶體功耗平衡；URL 未確認 | L1 | 搜尋摘要 |
| AccelWattch: A Power Modeling Framework for Modern GPUs（Kandiah 等） | MICRO 2021，pp.738–753；DOI 10.1145/3466752.3480063 | 功耗模型要借的 DVFS 形式（constant power 三次多項式、idle SM 靜態功耗） | L1 | 全文，只讀前 3 頁 |
| The CRISP Performance Model for DVFS in a GPGPU（Nath、Tullsen） | MICRO 2015，pp.281–293 | elastic／inelastic cycle＝時鐘敏感度 s 的理論版本，辯護插 spin 長度公式；使用前須讀原文 | L1 | 搜尋摘要 |
| Equalizer: Dynamic Tuning of GPU Resources for Efficient Execution（Sethia、Mahlke） | MICRO 2014，pp.647–658；DOI 10.1109/MICRO.2014.16 | 動態調整 GPU 資源的前例 | L1 | 搜尋摘要 |
| GPGPU Performance Estimation with Core and Memory Frequency Scaling（作者未確認） | arXiv 1701.05308 | 核心與記憶體頻率縮放下的效能估計 | L1 | 只見標題 |
| Zeus（You、Chung、Chowdhury） | NSDI 2023；arXiv 2208.06102 | 同步式平行中不在關鍵路徑上的 GPU 降頻；相關工作 | L1、L4 | 摘要 |
| Reducing Energy Bloat in Large Model Training（Perseus；Chung 等） | SOSP 2024（來源依 arXiv comments）；DOI 10.1145/3694715.3695970；arXiv 2312.06902 | 同上 | L1、L4 | 摘要 |
| EnvPipe（Choi 等） | USENIX ATC 2023，pp.851–864 | 訓練節能前例 | L1 | 搜尋摘要 |
| DynamoLLM: Designing LLM Inference Clusters for Performance and Energy Efficiency（Stojkovic 等） | HPCA 2025（來源所述）；arXiv 2408.00741 | PD 分離時 prefill 高頻、decode 低頻的相關工作；L4 標「未查證」 | L1、L2、L4 | 摘要 |
| POLCA（Patel 等） | arXiv 2308.12908；來源稱之後以另一標題發表於 ASPLOS 2024，來源自述未核對 | LLM 雲端功耗超額訂閱 | L1 | 摘要 |
| Characterizing LLM Inference Energy-Performance Tradeoffs across Workloads and GPU Scaling（Maliakel、Ilager、Brandic） | arXiv 2501.08219（無會議） | LLM 推論頻率縮放特性 | L1 | 摘要 |
| GreenLLM（Liu、Huang、Zapater、Atienza） | arXiv 2508.16449（無會議） | 分 phase 調 DVFS，但跨卡或整卡分時；來源稱未見單卡分功耗預算前例 | L1、R-novelty、R-survey | 摘要 |
| VoltanaLLM（Yu、Taneja、Lin、Zhang） | ISC High Performance 2026（來源所述）；arXiv 2509.04827 | 分離式服務的頻率控制，整卡 | L1、R-novelty、R-survey | 摘要 |
| LithOS: An Operating System for Efficient Machine Learning on GPUs（Coppock 等） | arXiv 2504.15465（無會議） | TPC 級空間分割加功耗管理；主 session 抽查其調頻是整卡設定，所以我們的差異點成立 | L1、R-README | 摘要，主 session 抽查過 arXiv HTML |
| ECLIP（Quach、Wang、Jahanshahi、Wong、Kim） | ISLPED 2025；arXiv 2506.12598 | AMD CU mask 的節能共置；整卡一個頻率 | L1、R-novelty | 摘要 |
| Optimizing Hardware Resource Partitioning and Job Allocations on Modern GPUs under Power Caps（Arima 等） | ICPP Workshops 2022；arXiv 2405.03838 | MIG 加 power cap，整卡上限下選切法 | L1 | 摘要 |
| Managing Multi Instance GPUs for High Throughput and Energy Savings（Saraha、Li、Porter、Pande） | arXiv 2508.18556 | MIG 能耗管理 | L1 | 摘要 |
| Energy Time Fairness（Liang、Hanafy、Bashir、Irwin、Shenoy；名字縮寫未確認） | SEC 2023 | GPU 能耗與時間的公平分配 | L1 | 搜尋摘要 |
| VirtualPower: Coordinated Power Management in Virtualized Enterprise Systems（Nathuji、Schwan） | SOSP 2007 | 功耗隔離語義的 VM 前例（soft scaling）；報告必引 | L1、L9、R-README、R-summary | 搜尋摘要（講稿） |
| System Level Analysis of Fast, Per-Core DVFS Using On-Chip Switching Regulators（Kim、Gupta、Wei、Brooks） | HPCA 2008，pp.123–134 | per-core DVFS 的硬體可行性 | L1 | 搜尋摘要（確認存在） |
| Ivory: Early-Stage Design Space Exploration Tool for Integrated Voltage Regulators（Zou 等；作者順序以 dblp 為準） | DAC 2017；DOI 10.1145/3061639.3062268 | 電壓調節器開銷 | L1 | 搜尋摘要 |
| AMD CompPow: A Case for Component-level GPU Power Management（Aga、Ibrahim） | arXiv 2605.21847（無會議） | 元件級 GPU 功耗管理 | L1 | 摘要 |
| Power Containers（標題未確認） | ASPLOS '13（來源所述） | CPU 上 duty-cycle 功耗隔離前例（靜態切分語義）；報告必引 | L9、R-README、R-summary | 來源只有名稱與會議 |
| Cinder（標題未確認） | EuroSys '11（來源所述） | 行動作業系統的 energy taps（靜態切分語義）；報告必引 | L9、R-README、R-summary | 同上 |
| 「EuroSys'19 power shares」（標題、作者未確認；來源另稱 Guliani & Swift 嚴格優先權） | EuroSys '19（來源所述） | 同一個共用時脈問題的 CPU 版：結論 power shares 隔離最差、frequency shares 最穩，而 GPU 只有一個時脈；支持「份額加可借用」語義的設計；報告必引 | L9、R-README、R-summary | 來源只有結論 |
| PEACE（標題未確認，Stony Brook） | SoCC '26（來源所述） | V100＋MPS，整卡功耗上限下用 ML 預測選 SM 切法；與我們每租戶分功耗預算不同；報告必引 | R-README、R-novelty | PDF 前 5k 字元加全文 grep |
| RAPID（標題未確認） | arXiv 2601.12241 | 單節點內跨 GPU 的 P／D 分離，總功耗上限下多分功耗給 prefill GPU；跨卡版本 | R-novelty | 摘要 |
| 2604.08451（標題未確認） | arXiv 2604.08451 | MIG 不隔離功耗的量測；報告必引；GPC 時脈耦合的最接近前例 | R-README、R-summary | 來源只有一句描述 |
| Luo 等（標題未確認） | arXiv 2402.13499 | 整卡、功耗上限觸發的降頻；GPC 時脈耦合的最接近前例 | R-README | 同上 |
| PctoDL（標題未確認） | 來源只寫名稱 | 整卡上限加選切法 | R-README | 同上 |
| EnergAt、SmartWatts、CLUSTER'20 容器功耗預算（標題未確認） | HotCarbon '23、CCGrid '20、CLUSTER '20（來源所述） | CPU 側功耗歸屬與預算對照 | R-README | 來源只有名稱與會議 |

## 5. GPU 狀態遷移與 checkpoint（專題早期考慮過的方向）

專題後來選 per-SM DVFS，遷移方向轉為附錄（L4）。L3 自己註明多數條目只到搜尋摘要等級，正文數字未經主 session 驗證。

| 名稱 | 出處 | 我們用它做什麼 | 引用它的頁 | 讀到什麼程度 |
|---|---|---|---|---|
| PhoenixOS（PhOS） | SOSP '25；arXiv 2405.12079 | OS 層 GPU 狀態 soft CoW、soft recopy、pre-copy 式 live 遷移；主 session 確認 venue 與 ID | L3、L4 | arXiv HTML 前 100000 字元；摘要未給 downtime 數字 |
| CRIUgpu（標題未確認） | arXiv 2502.16631；已進上游 CRIU 4.0（來源所述） | cuda-checkpoint 加 CRIU 的 stop 式 checkpoint，論文未評估 live、pre-copy、增量；主 session 確認存在 | L3、L4 | arXiv HTML 已讀 |
| GCR（標題未確認） | FAST '26 | OS 層含增量 checkpoint 的 C/R，非 live | L3 | 會議頁 |
| Llumnix（標題未確認） | OSDI '24 | 應用層 KV cache blocks live 遷移，downtime 約 20–30 ms（A10） | L3、L4、R-public | arXiv HTML 前 100000 字元 |
| ServerlessLLM（標題未確認） | OSDI '24 | 只搬 prompt tokens、目的端重算；數字只有二手 | L3 | 搜尋摘要 |
| CRAC（標題未確認） | SC20（來源所述）；arXiv 2008.10596 | 應用與 CUDA 輔助程式分離的 checkpoint，overhead 約 1% 以下（摘要） | L3 | 摘要 |
| Singularity（Microsoft，標題未確認） | arXiv 2202.07848 | device proxy 重放狀態變更呼叫；遷移或 resize 延遲為數十秒 | L3 | 摘要 |
| rCUDA migration／mrCUDA（Prades、Silla） | 來源引 GPU-Job Migration: The rCUDA Case（UPV 典藏庫） | API remoting 的 stop 式遷移 | L3 | 搜尋摘要 |
| Cricket（RWTH）、gVirtuS、AMD CRIU amdgpu plugin | 開源專案，無論文 | API remoting／ROCm 的 checkpoint 做法 | L3 | 搜尋摘要 |
| VFIO migration uAPI v2 與 QEMU 文件；NVIDIA vGPU live migration 文件；Intel Xe VF migration（LWN） | 官方文件與 kernel patch series | VM／裝置層遷移的機制與限制（pre-copy 加 stop-and-copy；vGPU 官方稱 without guest downtime） | L3 | 文件頁；Intel Xe 為搜尋摘要 |
| cuda-checkpoint README；NVIDIA Dynamo Snapshot 部落格；nvCOMP 部落格 | NVIDIA 官方 | driver 550 起支援、580 起 README 提 GPU migration、不支援 UVM；暖啟動約 10 秒；壓縮約 1.14–1.18×（廠商數字） | L3 | 主 session 抽查過 README；其餘為文件頁 |

## 6. 官方文件與原始碼

| 名稱 | 出處 | 我們用它做什麼 | 引用它的頁 | 讀到什麼程度 |
|---|---|---|---|---|
| NVIDIA CUDA Programming Guide「Green Contexts」頁 | NVIDIA 官方文件（CUDA 13.1 runtime 起；CC 9.0 最少 8 SM、8 的倍數） | 明寫不保證併行、記載分區行為；L8 引為「已被 NVIDIA 文件記載」的依據 | L5、L8 | 原文（WebFetch 擷取） |
| NVIDIA CUDA Programming Guide 的 CUDA graph 章節 | NVIDIA 官方文件 | 來源頁只列 graph 疑難排解頁，直接開該網址回 404；graph 章節本身是否讀過未確認 | L8 | 未讀到（404） |
| PyTorch 2.15「CUDA Graphs」（`notes/cuda.html`） | PyTorch 官方文件 | CUDA graph 與 eager prefill 的背景、私有 pool 做法 | L8 | 原文 |
| NVIDIA MIG User Guide | NVIDIA 官方文件 | 來源頁（L11）明寫「MIG 會不會連 L2 與記憶體控制器都切開」沒對原文，上投影片前要核對 | L11 | 未讀（待核對） |
| LMSYS 部落格 pdmux（2025-09-28） | LMSYS | 上游 pdmux 的設定：ITL SLO 60 ms、不設 TTFT SLO；chunked-prefill baseline 的 chunk 降到 1024 以下；沒提 mixed chunk baseline | L8、L10 | 摘要（WebFetch 擷取） |
| LMSYS 部落格 advanced-cuda-graph（2026-08-17） | LMSYS | CUDA graph 進階技巧背景 | L8 | 來源只列名稱 |
| SGLang 原始碼（`sgl-project/sglang` 的 tag v0.4.10.post2、v0.5.3rc0、v0.5.4、v0.5.19，及 `ykcombat/sglang` 分支 `slo_config`） | GitHub | 公開 MuxWise 即 SGLang pdmux；`server_args.py`、eagle_draft_cuda_graph_runner、adaptive_spec_params（`--speculative-adaptive`，明文不支援 pdmux）等檔是我們讀碼與 overlay 的依據 | L8、L10、R-novelty、R-public | 讀碼 |
| SGLang PR／issue #10692（decode 每個 sm partition 各錄一份 graph 的 PoC）、#42411（GLM layerwise prefill，已關閉）、#42414（GLM＋EAGLE3，已關閉未合併）、#42514（DeepSeek-V4.1＋EAGLE3，已關閉未合併），另列 #10813、#29958、#30549、#37904、#37905、#41861、#42515、#43898 | GitHub | 證明「同卡 PD 加 EAGLE3」只有兩組未合併的 PR；#10692 說明上游 pdmux 的 graph 做法 | L8 | 讀 PR 描述；後列編號來源只列號碼 |
| vLLM 原始碼（tag v0.8.1、v0.10.2）與 issue #30211 | GitHub | Nexus、RAPID-Serve 的評估基底；查 graph 設定 | L8 | 讀碼 |
| 各公開實作 repo（Bullet、semi-PD、MuxServe 等） | GitHub | 公開碼與論文的落差：Bullet 為 TPC 級、動態模式缺 predictor .so；semi-PD 為固定比例；MuxServe 每 process 固定 MPS 百分比 | L6、R-public | 讀 repo |

## 7. 沒查到出處的（待查）

下列在來源頁只有名字，或書目欄位不完整，本次沒有上網補查。使用前先查。

1. SMART-MIG（來源記 arXiv 2606.29775）、WattWiser（NSF PAR 10488323）：L1 建議除非讀過否則不引用；作者、venue 未確認。
2. Power Containers、Cinder、「EuroSys'19 power shares」（Guliani & Swift）、Heracles：只有會議縮寫與年份，正式標題、作者未確認，但被列為報告必引。
3. TGS、FGPU、LLMStation、GPUColo、CUInterposer、PEACE：只有名稱與會議，標題、作者未確認。
4. HAMi-core（無論文）、FIKIT、iGniter：來源只寫名稱，出處未確認。
5. Harli（arXiv 2511.11729）、Mosaic（arXiv 2610.07504）、Vamja（arXiv 2501.17752）、2604.08451、Luo 等（2402.13499）、PctoDL：只有編號或名稱，標題未確認。
6. ~~semi-PD（2504.19867）~~（12-02 主 session 已補查，見第 1 節）、RAPID-Serve（2601.11822）、AgentServe、FASER、ExpertPlex、Die-scaling、DuoPD、FlowPrefill、ConfluxServe 等 2026 年編號的預印本：標題欄只抄來源頁，未上網核對。
7. ~~Splitwise 的會議~~（12-02 已補查＝ISCA 2024）、Orion 的 arXiv 編號。
8. ClusterFusion（arXiv 2508.18850）、Adrenaline、GC-MoE、SpecStream、arXiv 2607.28824：L6 只在一格列名，沒有書目細節。
9. ConfluxServe 參考文獻的轉引（來源標「未讀」）：WindServe（ISCA 2025）、Libra（NSDI 2026）、Prefill-Decode Aggregation or Disaggregation?（SC 2026，Chao Wang 等）、Tetris（ISCA 2026）、Shift Parallelism（ASPLOS 2026）、Seesaw（MLSys 2025，arXiv 2503.06433）、Du 等 OSDI 2026（arXiv 2504.18154）、Cascade（arXiv 2608.06557）、QoServe（ASPLOS 2026，arXiv 2503.22562）、JITServe（NSDI 2026）、Helix Parallelism（arXiv 2507.07120）、Hetis（arXiv 2509.08309）。
10. Prism（OSDI '26）、其他組別的題目（29 組 Orion 以外的 27、31、32、33 組）：只是 L11 排程背景，不是我們引用的文獻，列在此避免誤收。
11. NVIDIA MIG User Guide、CUDA Programming Guide 的 graph 章節、LMSYS advanced-cuda-graph：文件已知存在或網址曾 404，內容待核對。
12. libsmctrl 的 RTAS '23／ECRTS '25 論文標題與作者：來源只寫會議，GitHub 位置 404、artifact 頁的支援版本說法互相不一致（L5）。
