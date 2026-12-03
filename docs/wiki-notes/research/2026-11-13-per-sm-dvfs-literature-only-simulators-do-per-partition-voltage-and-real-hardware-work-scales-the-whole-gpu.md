---
id: 2026-11-13-per-sm-dvfs-literature-only-simulators-do-per-partition-voltage-and-real-hardware-work-scales-the-whole-gpu
problem: vm-final-per-sm-dvfs
updated: 2026-11-13
confidence: medium（每條標了查證等級；【搜尋】等級的不可直接引用）
---

> 主 session 抽查（2026-11-13）：CRISPIER 原文第 1 頁確認「per-CU DVFS infrastructure where each CU is assigned its own clock and voltage domain」，擴充 gem5 的 DVFSHandler 與 MathExprPowerModel，只有三個 microbenchmark 的分類結果。LithOS（arXiv HTML）確認其調頻是整張 GPU 的設定：每個 kernel 有頻率目標，切換約 50 ms，實驗在 1×A100 SXM4（108 SM、40 GB）。⇒ 「空間分割＋各分區獨立 V/F」的差異點對 LithOS 成立。

**A. 總結**

- 「per-SM／per-cluster DVFS」的文獻幾乎都是模擬器上的設計研究。我讀到原文的有 GPUWattch（GPGPU-Sim，GTX 480）、GPU-CAPP（GPGPU-Sim+GPUWattch）、AMD 的 ASYNC'18 短文（gem5，24 CU，三個時脈域）和 CRISPIER（gem5 AMD GPU，每個 CU 一個時脈／電壓域，2026 workshop）。
- 真硬體上的工作（Zeus、Perseus、EnvPipe、DynamoLLM、GreenLLM、VoltanaLLM）只能整張卡調頻或設 power cap，沒有一篇做 per-SM。它們的價值在「控制策略」和「prefill 頻率敏感、decode 不敏感」的動機。
- 空間分割加功耗的交叉有 LithOS（TPC 級分割加功耗管理，arXiv）、ECLIP（CU mask、AMD GPU、ISLPED'25）、Arima 等（MIG＋power cap）。它們是整卡一個頻率，或只做節能，沒有「每個分割區各自 V/F」。
- 最接近的前人工作有兩條。一是 GPU-CAPP／GPUWattch 的「per-SM 或 per-cluster V/F」，只在模擬器、沒有多租戶。二是 LithOS／ECLIP 的「空間分割＋能源」，沒有分區獨立 V/F。
- 明顯空白：(1) 沒有找到「per-partition 獨立 V/F ＋ 多租戶功耗感知排程」的論文；(2) 沒有找到用「軟體虛擬降頻（插 spin）」去近似 per-SM DVFS 的工作；(3) Accel-Sim／GPGPU-Sim 官方是否支援多時脈域，我沒找到證據。
- 注意：以上「沒找到」只代表我這輪搜尋沒找到，不代表不存在。

---

**B. 附註書目**

**類別 1：GPU 細粒度 DVFS（多為模擬器）**

1. **GPUWattch: Enabling Energy Optimizations in GPGPUs**｜Leng 等（作者我只確認第一作者之一與 UBC Aamodt 組，完整作者未確認）｜ISCA 2013｜https://people.ece.ubc.ca/taylerh/doc/gpuwattch.isca2013.pdf｜【全文】只讀第 10–11 頁（5–7 節），其餘未讀
   - 做了什麼：把 McPAT 接進 GPGPU-Sim，並在其上評估 processor-level DVFS、cluster-level DVFS 和 lane 級 clock gating。
   - 關鍵結果（regime：GPGPU-Sim 模擬 GTX 480、7 個 P-state 700→100 MHz、電壓 1.0→0.55 V、45nm 預測模型）：
     - processor-level DVFS 搭快速 on-chip regulator（500 cycle 轉換）：平均省 14.4% 能量、性能損失 2.9%。
     - 同一個 DVFS 搭慢速 off-chip regulator（10,000 cycle，約 10 µs）：省 13.2%、損失 1.3%。
     - 只在 benchmark HRTWL（SM 負載不均）：cluster-level 省 13.6%，processor-level 只省 6.6%，理想 power gating 為 14%。
   - 更正：前一輪搜尋摘要寫「cluster 約 7% 額外」是誤讀；原文是 HRTWL 單一 benchmark 的 13.6% 對 6.6%。
   - 用處：動機（為何要 per-cluster）、功耗模型、V/F 對照表（頻率-電壓對）。

2. **Improving Provisioned Power Efficiency in HPC Systems with GPU-CAPP**｜Kramer Straube, Jason Lowe-Power, Christopher Nitta, Matthew Farrens, Venkatesh Akella｜HiPC 2018，pp.112–122｜DOI 10.1109/HiPC.2018.00021｜【全文】只讀前 4 頁（簡介、架構、controller 設計），評估章節未讀
   - 做了什麼：兩級控制。晶片級 PID 控制全域電壓；每個 SM 有 local controller 與 local VR，依 IPC／active warp／inactive warp 決定本地電壓與頻率。
   - 關鍵結果（摘要所述，regime：GPGPU-Sim+GPUWattch、Rodinia 子集）：
     - 功耗目標 23 W：比等功耗定頻平均快 26.5%。
     - 功耗目標 43 W：平均快 12%。
     - PPE（Provisioned Power Efficiency）：23 W 時 61%→88.8%，43 W 時 54.4%→65.6%。
   - 用處：控制策略。「全域 power cap＋每 SM 本地調整」的兩層架構，可直接當你的 baseline 設計。

3. **Case Study of Process Variation-based Domain Partitioning of GPGPUs**｜Shomit Das, Michael LeBeane, Bradford Beckmann, Greg Sadowski（AMD）｜ASYNC 2018，pp.119–120，DOI 10.1109/ASYNC.2018.00037｜【全文】（2 頁短文）
   - 做了什麼：把 CU 分成三個獨立時脈域（slow／typical／fast，相對頻率 1X／1.25X／1.5X），在 gem5（AMD 公開 GPU 模型，24 CU）上評估。
   - 關鍵結果：CoMD 這個計算密集 benchmark 在 (t,s,s) 組合有最佳 ED²；其餘三個 benchmark（LULESH、SNAPC、HPGMG）是記憶體密集，影響小；只做了靜態 CU-頻率映射，沒有動態控制。
   - 用處：動機與硬體成本。它說明「CU 時脈域」需要 fast LDO／oscillator 與 clock domain crossing 電路，是可引用的硬體可行性討論。

4. **CRISPIER: A CRISP-Based DVFS Implementation in gem5 for AMD GPUs**｜Nishant Aggarwal, Rutwik Jain, Matthew D. Sinclair｜gem5 Workshop 2026（venue 細節未確認；PDF 建立日 2026-06-25）｜https://research.cs.wisc.edu/hal/papers/naggarwal-crispier-gem5Workshop26.pdf｜【全文】（2 頁）
   - 做了什麼：在 gem5 的 AMD GPU 模型裡實作 per-CU 獨立時脈／電壓域，用 CRISP 風格的 elastic／inelastic cycle 分類來選 P-state（目標 EDP 或 ED²P）。
   - 關鍵結果：只有 3 個 microbenchmark 的穩態分類（MaxFlops 97% elastic、MemBandwidth 80% inelastic、Square 65%/36%），沒有能量或性能的量化結果。
   - 用處：模擬器基礎設施。這是目前找到唯一「現成 per-CU DVFS 實作在開源模擬器」的線索；要不要接 gem5 而不是 Accel-Sim，值得評估。

5. **Harmonia: Balancing Compute and Memory Power in High-Performance GPUs**｜Paul, Huang, Arora, Yalamanchili｜ISCA 2015，pp.54–65｜URL 未確認｜【搜尋】
   - 做了什麼：兩層協調式電源管理，同時調 GPU 核心與記憶體的 P-state，用 sensitivity predictor 預測。
   - 關鍵結果（搜尋結果引用摘要）：真機上 ED² 最多改善 36%、平均 12%，距 oracle 3% 以內。regime（哪張 GPU）未確認。
   - 用處：控制策略／敏感度預測（核心頻率 vs 記憶體頻率）。
   - PCSTALL：我兩輪搜尋都沒找到，無法確認是否存在，不要引用。

**類別 2：功耗模型與頻率-效能預測**

6. **AccelWattch: A Power Modeling Framework for Modern GPUs**｜Vijay Kandiah, Scott Peverelle, Mahmoud Khairy, Junrui Pan, Amogh Manjunath, Timothy G. Rogers, Tor M. Aamodt, Nikos Hardavellas｜MICRO 2021，pp.738–753｜DOI 10.1145/3466752.3480063｜【全文】只讀前 3 頁
   - 做了什麼：與 GPGPU-Sim／Accel-Sim 整合的週期級 GPU 功耗模型，把 constant／static／dynamic 功耗分開，明確支援 DVFS，並模擬 SM 與 lane 的 power gating。
   - 關鍵結果（regime：NVIDIA Volta GV100，26 個 kernel，對真機 nvidia-smi 功耗）：MAPE 7.5–9.2±2.1–3.1%（依變體），Pearson r 0.83–0.91。套到 Pascal TITAN X 與 Turing RTX 2060S，MAPE 為 11±3.8% 與 13±4.7%。
   - 重點洞察：constant power 在 V-F 縮放下要用三次多項式（缺二次項）建模；沒有 DVFS 模型時，近代 GPU 會得出負的 constant power。
   - 用處：功耗模型。它的 V-F 縮放形式是你軟體模擬器最直接可借的公式；是否支援「每個 SM 不同頻率」未確認（見未確認清單）。

7. **The CRISP Performance Model for Dynamic Voltage and Frequency Scaling in a GPGPU**｜Rajib Nath, Dean Tullsen｜MICRO 2015，pp.281–293｜https://cseweb.ucsd.edu/~tullsen/micro15.pdf｜【搜尋】
   - 做了什麼：執行期解析模型，把 cycle 分成隨核心頻率縮放的（elastic）和受片外記憶體延遲限制的（inelastic）。
   - 關鍵結果（搜尋摘要，regime 未確認）：驅動能效控制器得到 10.7% EDP 改善，最佳先前模型為 6.2%。
   - 用處：時間拉長那層的理論基礎。你的「時脈敏感度 s」其實就是 CRISP 的 elastic 比例，可直接對照、命名。

8. **Equalizer: Dynamic Tuning of GPU Resources for Efficient Execution**｜Ankit Sethia, Scott Mahlke｜MICRO 2014，pp.647–658，DOI 10.1109/MICRO.2014.16｜【搜尋】
   - 做了什麼：偵測 kernel 瓶頸資源，調整 SM 頻率、記憶體頻率與併行 thread block 數。
   - 關鍵結果（搜尋摘要，27 個 kernel）：省能模式平均省 15%，性能模式提速 22%。
   - 用處：控制策略。SM 與記憶體頻率分開調的想法。

9. **GPGPU Performance Estimation with Core and Memory Frequency Scaling**｜作者未確認｜arXiv 1701.05308｜【搜尋】（只在搜尋結果中看到標題）
   - 用處：核心與記憶體頻率的效能預測。未讀，僅列為候選，不要引用細節。

**類別 3：真機調頻／power cap（ML 訓練與 LLM 推論）**

10. **Zeus: Understanding and Optimizing GPU Energy Consumption of DNN Training**｜Jie You, Jae-Won Chung, Mosharaf Chowdhury｜NSDI 2023｜arXiv 2208.06102｜【摘要】
    - 做了什麼：對重複執行的訓練 job，用線上探索加即時 energy profiling 調 batch size 與 GPU power limit。
    - 關鍵結果：能效提升 15.3%–75.8%（regime 在摘要頁未列）。
    - 用處：baseline／控制策略。Zeus 的 power limit 就是整卡旋鈕，剛好是你的 per-SM 的「粗粒度對照組」。

11. **Reducing Energy Bloat in Large Model Training（Perseus）**｜Jae-Won Chung, Yile Gu, Insu Jang, Luoxi Meng, Nikhil Bansal, Mosharaf Chowdhury｜SOSP 2024（arXiv comments 標示），DOI 10.1145/3694715.3695970｜arXiv 2312.06902｜【摘要】
    - 做了什麼：用 graph cut 求 iteration 的時間-能量 Pareto frontier，把 pipeline 中非關鍵路徑的 stage 降頻（「energy bloat」）。
    - 關鍵結果：GPT-3、Bloom 等大模型訓練省能量最多 30%，throughput 無損、不改硬體（regime 細節未讀）。
    - 用處：控制策略。「非關鍵路徑慢一點不影響整體」的思路可直接套到多租戶（有 slack 的租戶降頻）。

12. **EnvPipe: Performance-preserving DNN Training Framework for Saving Energy**｜Sangjin Choi, Inhoe Koo, Jeongseob Ahn, Myeongjae Jeon, Youngjin Kwon｜USENIX ATC 2023，pp.851–864｜https://www.usenix.org/conference/atc23/presentation/choi｜【搜尋】
    - 做了什麼：利用 pipeline parallel 的 bubble，只在 slack 內降低各 stage 的 SM 頻率。
    - 關鍵結果（作者自報，搜尋摘要）：單節點 4 GPU 最多省 25.2%、16 GPU 多節點 28.4%，性能損失小於 1%。
    - 用處：控制策略／baseline。

13. **DynamoLLM: Designing LLM Inference Clusters for Performance and Energy Efficiency**｜Jovan Stojkovic, Chaojie Zhang, Íñigo Goiri, Josep Torrellas, Esha Choukse｜HPCA 2025（arXiv 摘要頁僅顯示 HPCA 2025 相關 DOI，會議頁為搜尋結果所述）｜arXiv 2408.00741｜【摘要】
    - 做了什麼：叢集、pool、instance 三層控制器，同時調 instance 數、並行度與 GPU 頻率，用 profile 建預測模型。
    - 關鍵結果（regime：大型 GPU 叢集、雲端業者的 production trace）：省 53% 能量、38% 營運碳排、降低 61% 客戶成本，且符合 latency SLO。
    - 用處：控制策略／動機。

14. **POLCA: Power Oversubscription in LLM Cloud Providers**｜Pratyush Patel, Esha Choukse, Chaojie Zhang, Íñigo Goiri, Brijesh Warrier, Nithish Mahalingam, Ricardo Bianchini｜arXiv 2308.12908（之後以 "Characterizing Power Management Opportunities for LLMs in the Cloud" 發表於 ASPLOS 2024，此點為搜尋結果所述，我沒有核對）｜【摘要】
    - 做了什麼：量 LLM 推論的功耗，提出在 power cap 下超賣伺服器的控制框架。
    - 關鍵結果（模擬，使用開源模型模擬 production 功耗樣式）：同一叢集可多承載約 30% 推論伺服器，性能損失極小。
    - 用處：動機。「功耗上限 shared、租戶要被節流」的敘事。

15. **Characterizing LLM Inference Energy-Performance Tradeoffs across Workloads and GPU Scaling**｜Paul Joe Maliakel, Shashikant Ilager, Ivona Brandic｜arXiv 2501.08219（v4，2026-02；無會議）｜【摘要】
    - 關鍵結果（regime：5 個 1B–32B decoder-only LLM、4 個 NLP benchmark、離線）：decode 占推論時間 77–91%，對頻率不敏感；頻率從 2842 MHz 降到 180 MHz 平均省 42% 能量，延遲只增 1–6%。
    - 用處：動機。prefill 與 decode 對頻率敏感度不同，直接支持「不同租戶／不同階段要不同 V/F」。

16. **GreenLLM: SLO-Aware Dynamic Frequency Scaling for Energy-Efficient LLM Serving**｜Qunyou Liu, Darong Huang, Marina Zapater, David Atienza｜arXiv 2508.16449（2025-08，無會議）｜【摘要】
    - 做了什麼：prefill 對 SM 頻率擬合 latency-power 模型選能量最小頻率；decode 用雙迴圈 controller 在 TBT 目標內小步調頻。
    - 關鍵結果：Alibaba／Azure trace replay 省最多 34%（相對預設 DVFS），無 throughput 損失、額外 SLO 違反小於 3.5%。GPU 型號摘要頁未列。
    - 用處：控制策略。prefill／decode 分開設頻率的代表作。

17. **VoltanaLLM: Energy-Efficient and SLO-Aware Disaggregated LLM Serving via Adaptive Frequency Control and State-Space Routing**｜Jiahuan Yu, Aryan Taneja, Junfeng Lin, Minjia Zhang｜ISC High Performance 2026（arXiv 摘要頁所述）｜arXiv 2509.04827｜【摘要】
    - 關鍵結果：比定頻最大頻率省最多 36.3% 端到端能量；觀察到能量-頻率為 U 形曲線，sweet spot 依階段與負載而變。搜尋摘要說實驗為 LLaMA-3.1-8B、A100-40G、SGLang（只在搜尋結果看到，未核對）。
    - 用處：控制策略／模型。U 形曲線可驗證你的模擬器：若插 spin 的模型沒有 U 形，代表漏了靜態功耗。

18. **Revisiting Disaggregated LLM Serving for Performance and Energy Implications**｜作者未確認｜arXiv 2601.08833｜【搜尋】
    - 搜尋摘要說獨立頻率縮放不一定省能（prefill 變慢可能讓總能量上升）。未讀，僅作反面論點候選。

**類別 4：空間分割與能源／功耗上限**

19. **LithOS: An Operating System for Efficient Machine Learning on GPUs**｜Patrick H. Coppock, Brian Zhang, Eliot H. Solomon, Vasilis Kypriotis, Leon Yang, Bikash Sharma, Dan Schatzberg, Todd C. Mowry, Dimitrios Skarlatos｜arXiv 2504.15465（無會議）｜【摘要】
    - 做了什麼：TPC scheduler（TPC 級空間排程）、kernel atomization、hardware right-sizing、依 in-flight 工作做的功耗管理；用 Rust 實作。
    - 關鍵結果（摘要，regime：NVIDIA GPU，論文未在摘要頁列型號）：inference stacking 尾延遲比 MPS 少 13 倍；right-sizing 在性能損失小於 4% 時省約 1/4 GPU 容量；功耗管理在性能損失 7% 時省約 1/4 能量。
    - 用處：最接近的前人工作，空間分割＋功耗。注意它的功耗管理是整卡頻率，不是 per-TPC 獨立 V/F，這就是你的差異點（需讀全文確認）。

20. **ECLIP: Energy-efficient and Practical Co-Location of ML Inference on Spatially Partitioned GPUs**｜Ryan Quach, Yidi Wang, Ali Jahanshahi, Daniel Wong, Hyoseung Kim｜ISLPED 2025，arXiv 2506.12598｜【摘要】
    - 做了什麼：預先配置一批 CU-masked stream，用最佳化器為 co-located 推論 kernel 分配 CU，降低 repartition 的額外開銷。
    - 關鍵結果：平均吞吐提升約 13%、能效提升約 25%（regime 未在摘要頁列；搜尋結果說是 AMD GPU，未核對）。
    - 用處：空間分割層的 baseline，且是 ROCm CU mask 的實際用例。

21. **Optimizing Hardware Resource Partitioning and Job Allocations on Modern GPUs under Power Caps**｜Eishi Arima, Minjoon Kang, Issa Saba, Josef Weidendorfer, Carsten Trinitis, Martin Schulz｜ICPP Workshops 2022（arXiv 2405.03838 於 2024-05 上傳）｜【摘要】
    - 做了什麼：在 power cap 下聯合選擇 GPU 分割（MIG）、job 配置與 power cap，用 scalability 與 interference 模型。
    - 關鍵結果：「near optimal」，摘要沒有量化數字。
    - 用處：baseline。MIG＋整卡 power cap 的聯合最佳化，與你的 per-partition V/F 最直接對照。

22. **Managing Multi Instance GPUs for High Throughput and Energy Savings**｜Abhijeet Saraha, Yuanbo Li, Chris Porter, Santosh Pande｜arXiv 2508.18556｜【摘要】
    - 關鍵結果（regime：A30／A100／H100／H200 MIG）：A100 上 ML 負載 1.59× 吞吐、1.12× 能效；LLM 負載最多 1.43× 與 1.11×。
    - 用處：baseline／動機（MIG 排程的能效上限量級）。

23. **Energy Time Fairness: Balancing Fair Allocation of Energy and Time for GPU Workloads**｜Liang, Hanafy, Bashir, Irwin, Shenoy（UMass Amherst，名字縮寫未確認）｜SEC 2023（ACM/IEEE Symposium on Edge Computing，2023-12）｜https://lass.cs.umass.edu/papers/pdf/sec2023-energytimefairness.pdf｜【搜尋】
    - 做了什麼：定義 energy-time fairness，提供在能量公平與時間公平之間可調的排程器。
    - 關鍵結果（搜尋摘要）：公平性最多改善 2×。
    - 用處：控制策略／公平性指標。多租戶功耗感知排程幾乎必須處理「降頻租戶是否吃虧」，這篇直接給出指標。

24. **SMART-MIG**（arXiv 2606.29775）、**WattWiser**（NSF PAR 10488323）｜【搜尋】｜只在搜尋結果出現；SMART-MIG 以 MARL 選 slice，宣稱比靜態分割好約 18% energy-tardiness 效率。作者、venue 未確認，建議不引用，除非讀過。

**類別 5：軟體模擬 DVFS／虛擬功耗管理**

25. **VirtualPower: Coordinated Power Management in Virtualized Enterprise Systems**｜Ripal Nathuji, Karsten Schwan｜SOSP 2007｜https://www.sigops.org/s/conferences/sosp/2007/talks/sosp111-nathuji.pdf（講稿）｜【搜尋】
    - 做了什麼：在 Xen 上對 guest VM 暴露「soft」版虛擬硬體電源狀態，由 hypervisor 把 VM 的 P-state 請求聚合成實際硬體設定。
    - 用處：你的「虛擬降頻」直接前例。它不是真的調頻，而是以 VM 視角的軟狀態。
    - 後續工作（HotPower'08）是搜尋結果所述，我沒有核對內容。

    本類別我沒有找到「GPU 上軟體虛擬降頻」的專門論文，這是空白。

**類別 6：硬體成本**

26. **System Level Analysis of Fast, Per-Core DVFS Using On-Chip Switching Regulators**｜Wonyoung Kim, Meeta Sharma Gupta, Gu-Yeon Wei, David Brooks｜HPCA 2008，pp.123–134｜https://vlsiarch.eecs.harvard.edu/resource/system-level-analysis-fast-core-dvfs-using-chip-switching-regulators｜【搜尋】（確認這篇存在，書目資訊正確）
    - 關鍵結果（搜尋摘要）：單一電源域時 on-chip regulator 損耗會抵消快速 DVFS 的收益；per-core 快速 DVFS 相對傳統單域 off-chip 慢速 DVFS 省能量超過 20%。regime（CMP 型號、benchmark）未確認。
    - 用處：硬體成本。「per-core DVFS 值得做、但 regulator 損耗要算進去」的論證結構。

27. **Ivory: Early-Stage Design Space Exploration Tool for Integrated Voltage Regulators**｜An Zou, Jingwen Leng, Yazhou Zu, Tao Tong, Vijay Janapa Reddi, David Brooks, Gu-Yeon Wei, Xuan Zhang（作者順序以 dblp 為準，我沒讀）｜DAC 2017，DOI 10.1145/3061639.3062268｜【搜尋】
    - 做了什麼：IVR 的高階模型工具，比 SPICE 快 1000×，有 GPU manycore 的案例分析（PDS 配置、面積）。
    - 關鍵結果：2 µs 是最佳 DVFS 時間尺度，CPU 能量改善 12.5%、GPU 改善 50.0%。這是延伸期刊版（2021，"System-level Early-stage Modeling and Evaluation of IVR-assisted Processor Power Delivery System"）的數字，不是 2017 DAC 原文。
    - 用處：硬體成本（IVR 效率與面積）。

28. **AMD CompPow: A Case for Component-level GPU Power Management**｜Shaizeen Aga, Mohamed Assem Ibrahim｜arXiv 2605.21847（2026-05，無會議）｜【摘要】
    - 關鍵結果：跨 ML 運算約 10% 能效、約 5% 性能提升；論點為 GPU 內部元件級功耗管理（XCD、IOD 等）。
    - 用處：動機。可與 MI300 的 XCD 分區做連結，但摘要未說 XCD 是否可獨立調頻。

    MI300 各 XCD 能否獨立調頻：我沒有找到任何一手來源，見未確認清單。

---

**C. 必讀前 5 篇**

1. **GPUWattch（ISCA'13）**第 5 節：唯一有量化「processor-level vs cluster-level DVFS」差距的原文（HRTWL 13.6% vs 6.6%），並給出 V/F 對照與轉換時間（500 cycle vs 10 µs）對收益的影響。你的模擬要不要建模 V/F 轉換延遲，這篇是依據。
2. **GPU-CAPP（HiPC'18）**：兩層控制（全域 PID＋per-SM local controller）、power cap 下速度提升的量化，是「per-SM 調壓調頻」最完整的前例，可直接當 baseline。
3. **AccelWattch（MICRO'21）**：你的功耗模型要借的 DVFS 形式（constant power 的三次多項式、idle SM 的靜態功耗、power gating），而且與 Accel-Sim 整合。
4. **LithOS（arXiv 2504.15465）**：空間分割（TPC）＋功耗管理的最近前人工作。要先讀全文確認它的功耗管理是整卡還是 per-TPC，因為這決定你的差異點是否成立。
5. **CRISP（MICRO'15）**：「elastic／inelastic cycle」就是你的時鐘敏感度 s 的理論版本，可直接引用來辯護插 spin 的長度公式。（目前只有【搜尋】等級，使用前請讀 https://cseweb.ucsd.edu/~tullsen/micro15.pdf。）

備選第 5：**Energy Time Fairness**，若你的重點在排程公平性。

---

**D. 工具／API 現況表**

| 項目 | 現況 | 查證 |
|---|---|---|
| libsmctrl 程式碼位置 | GitHub JoshuaJB/libsmctrl 回 404（我自己抓過）。ECRTS'25 artifact 頁給的 clone 指令是 `git clone http://rtsrv.cs.unc.edu/cgit/cgit.cgi/libsmctrl.git/ -b ecrts25-ae`。GitHub 上 atomicapple0/libsmctrl 自稱是 Bakita 版的 fork（搜尋結果）。我直接抓 cgit 失敗（SSL 錯誤），所以該位置是否仍可用未驗證。 | 搜尋 |
| libsmctrl 支援 | RTAS'23 artifact 頁：compute capability 3.5+、CUDA 8.0–12.1；RTAS'23 講稿：CC>3.5、CUDA>10.2，兩者不一致。ECRTS'25 artifact 用 CUDA 12.4.0 安裝器。nvtaskset（ECRTS'25）需要 nvdebug kernel module，sm_70+。A100 有 MIG，artifact 說分割測試不含 A100。CUDA 13.x 是否支援：未確認。 | 搜尋 |
| CUDA green contexts | 官方文件建議以 `cuDeviceGetDevResource` 讀 `sm.minSmPartitionSize` 與 `sm.smCoscheduledAlignment`，不要寫死。經驗值：CC 8.x 最少 4 SM（倍數 2）；CC 9.0+ 最少 8 SM（倍數 8）；CC 7.x 為 2；CC 6.x 文件版本不一致（1 或 2）。 | 搜尋（文件版本頁） |
| ROCm `hipExtStreamCreateWithCUMask` | 存在。簽名（HIP latest 文件）：`hipError_t hipExtStreamCreateWithCUMask(hipStream_t *stream, uint32_t cuMaskSize, const uint32_t *cuMask)`；mask 為位元向量，每個 bit 一個 CU，超出 CU 數的部分被忽略。對應 `hipExtStreamGetCUMask`。文件沒有標示 unsupported。實際在 gfx1103 上是否生效：未測。 | 全文（API 文件頁） |
| ROCm 官方支援 gfx1103（780M／760M） | 官方 system-requirements 頁沒有列 gfx1103，也沒有 Ryzen APU；說未列出的 GPU「可能由 TheRock nightly 社群啟用」，不屬於官方版本。社群普遍用 `HSA_OVERRIDE_GFX_VERSION=11.0.0` 讓它跑（搜尋結果；我沒有驗證）。 | 全文（官方頁）＋搜尋（社群） |
| amdgpu `pp_od_clk_voltage` 在 APU | Linux 6.15 kernel 文件的「For APUs」小節：讀取只顯示 OD_SCLK（引擎時脈 min/max）與 OD_RANGE 的有效範圍；文件沒有給 APU 專屬的寫入指令。VanGogh 另有 OD_CCLK。Phoenix（780M）實際行為文件沒提，需要在機器上 `cat` 驗證。電壓曲線調整只在特定 dGPU 世代。 | 全文（kernel doc 頁） |
| Accel-Sim／GPGPU-Sim 多時脈域 | 我沒有找到證據顯示它支援 per-SM 獨立時脈。GPGPU-Sim 本身有多個全域時脈域（core／interconnect／L2／DRAM，這是我對舊版的認知，本輪沒查到來源，標未確認）。gem5 有 ClockDomain／DVFSHandler 機制，CRISPIER 已在 gem5 AMD GPU 實作 per-CU 域。 | 搜尋 |
| AccelWattch DVFS | 支援 DVFS（constant power 隨 V-F 縮放），驗證為 Volta；是否支援每個 SM 不同頻率的功耗累加：未確認（只讀前 3 頁）。 | 全文（部分） |

---

**E. 未確認清單**

- PCSTALL：兩輪搜尋都沒找到，不確定存在。
- Harmonia 的實驗硬體型號與 URL；Equalizer、CRISP、Kim HPCA'08、Ivory 2017 的原文結果（目前都是搜尋摘要）。
- GPUWattch 完整作者名單（我只確認標題、會議年份與頁面內容）。
- libsmctrl 現行 repo 是否仍在 rtsrv.cs.unc.edu；是否支援 Hopper、CUDA 13.x。
- Accel-Sim／GPGPU-Sim 是否有多時脈域設定或可擴充為 per-SM；AccelWattch 是否支援 per-SM 頻率。
- MI300 各 XCD 是否能獨立調頻或有獨立電壓域：沒有找到任何一手來源。
- Phoenix（780M）的 `pp_od_clk_voltage` 實際輸出、`hipExtStreamCreateWithCUMask` 在 gfx1103 上是否生效：需實機驗證。
- LithOS 功耗管理是整卡還是 per-TPC：需讀全文。
- ECLIP 的實驗 GPU 型號與功耗量測方式：摘要頁沒寫，搜尋結果說是 AMD GPU，未核對。
- POLCA 與 ASPLOS 2024 論文的對應關係：搜尋結果所述，未核對。
- Energy Time Fairness 作者全名與實驗規模；SMART-MIG、WattWiser、2601.08833、1701.05308 的作者與 venue。
- 「沒有找到 per-partition 獨立 V/F＋多租戶排程」只是本輪搜尋的結果，不是文獻不存在的證明。
- 軟體虛擬降頻（插 spin 近似 DVFS）在 GPU 上的前例沒找到；若提到這一點，請寫成「我們未找到」，不要寫成「前人沒做過」。
