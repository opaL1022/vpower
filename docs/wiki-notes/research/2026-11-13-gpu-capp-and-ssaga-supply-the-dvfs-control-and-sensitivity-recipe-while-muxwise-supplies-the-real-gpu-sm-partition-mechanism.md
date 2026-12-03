---
id: 2026-11-13-gpu-capp-and-ssaga-supply-the-dvfs-control-and-sensitivity-recipe-while-muxwise-supplies-the-real-gpu-sm-partition-mechanism
problem: vm-final-per-sm-dvfs
updated: 2026-11-13
confidence: medium（GPU-CAPP 與 MuxWise 讀完全文；SSAGA 期刊版只拿到摘要與書目，細節來自同作者 2016 碩士論文版，數字可能與期刊版不同；所有「建議」是我的推論，不是論文主張）
---

> 主 session 抽查（2026-11-13）：MuxWise 標題、作者與摘要的 2.20×／3.06× 經 arXiv 摘要頁確認；摘要頁看不到 venue，「ASPLOS '26」未經主 session 確認。
> 補註 1：本文的「16 SM 粒度」是 MuxWise 為配合 thread block cluster 選的設計，**不是** green contexts 的硬性下限——官方文件寫 CC 9.0 最少 8 SM（8 的倍數），實作時以 `cuDeviceGetDevResource` 查詢為準。
> 補註 2：建議 2 的 T(f)=T0·[s·(f_max/f)+(1−s)] 與既有 [[to-emulate-a-lower-gpu-clock-in-software-stretch-each-kernel-by-its-own-clock-sensitivity-a-duty-cycle-does-not-look-like-dvfs]] 的 spin 長度 t·s·(f_max/f−1) 是同一式，不是新推導。

# 三篇論文精讀：GPU-CAPP、SSAGA、MuxWise 對「軟體模擬 per-SM-group DVFS＋多租戶功耗感知排程」的用處

查證等級圖例：【全文】讀完正文／【部分】只讀到部分／【摘要】只讀到摘要。
下文頁碼：GPU-CAPP 的 PDF 為 11 頁（IEEE PDFeXpress 版），以下用章節與圖表編號指位置，不編頁碼；MuxWise 以章節／圖表編號指位置。

---

## 論文 1：GPU-CAPP

**書目**
- 標題：Improving Provisioned Power Efficiency in HPC Systems with GPU-CAPP
- 作者：Kramer Straube, Jason Lowe-Power, Christopher Nitta, Matthew Farrens, Venkatesh Akella（UC Davis）
- venue／年份：PDF 本身未印 venue 名稱；PDF 為 IEEE PDFeXpress 2018-10 產出，URL 檔名為 hipc18，因此「HiPC 2018」是由 URL 與使用者交辦推定，**未經 PDF 內文確認**
- DOI：未確認。URL：https://arch.cs.ucdavis.edu/assets/papers/hipc18-gpucapp.pdf
- 查證等級：【全文】（11 頁，含評估、討論、相關工作、結論）

**問題與動機**
HPC 供電是按「最壞情況尖峰」配置，但 GPU 平均功耗遠低於尖峰（圖 1：GTX 480 跑 LU decomposition，700 MHz 下尖峰約為平均的近 4 倍；圖 2：多數 Rodinia 在 700 MHz 用不到 50% 的 provisioned power）。定義 PPE = Average Power / System Provisioned Power（式 1）。目標：在固定功率上限下，用晶片內細粒度 DVFS 把平均功率推近上限，換取效能。

**方法**
- 兩層式去中心化控制（圖 3）：
  - 全域控制器（Sec. II-A）：在晶片層級的 voltage regulator（VR）量電流×電壓＝功率，與目標功率相減得誤差，用 PID 決定「全域電壓」。只用 P 與 I，D 項「不需要」；加 feed-forward 項把輸出置中；積分誤差有 clipping（anti-windup）。調參法：用單一 benchmark 的 step response，P 增到最大穩定值再退一點，再加 I 直到功率限制落在 5% guardband 內；hotspot 再微調。作者明說 PID 調參與系統設計相關，換架構要重調。
  - 局部控制器（Sec. II-B）：每個 SM 一個，拿全域電壓乘上一個 ratio 當本地電壓，電壓決定可用頻率。評估了三種指標：IPC、active warps、inactive warps，各有「靜態門檻」與「動態目標」版本。
    - IPC 靜態版：IPC > 0.8 則 ratio +0.05（上限 1.0）；IPC < 0.6 則 ratio −0.05（下限 0.7）。門檻由固定頻率實驗經驗決定。
    - 動態版：讓全域電壓趨近某目標值；指標超過目標 5% 才調整；全域電壓高於目標時，指標目標上調，使功率集中到相對指標最高的 SM（不需全域通訊）。
- 控制週期與轉換延遲（Table I）：VR 36–226 ns、感測 50–60 ns、控制器 10–30 ns、供電網路 3–15 ns，合計 99–331 ns；採保守的 **1 µs** 控制週期。若改用一般整合 buck VR 則約 2 µs（Sec. V）。
- 時序風險：全域電壓可能在 SM 不知情下變動；用電壓 guardband 或 adaptive clocking 處理，本文假設 adaptive clocking（Sec. II-D）。
- 功耗模型：用 GPUWattch（內含於 GPGPU-Sim），動態＋靜態功耗由活動因子與組態決定；作者自行修改 GPUWattch 以支援 DVFS。未寫出 V/F 表的明細公式；頻率範圍 100–700 MHz，Fig. 5 以 50 MHz 為間隔取樣（Table II：最大 700 MHz、最小 100 MHz）。
- 模擬器：GPGPU-Sim，目標 GTX 480，15 SM、L1 16 kB、shared 48 kB、L2 768 kB（Table II）。

**實驗設定**
- benchmark：Rodinia 子集（由圖軸標籤可辨：backprop、bfs、b+tree、dwt2d、hotspot、lud、myocyte、nn、particlefilter、srad_v2 等）。
- baseline：「固定頻率」系統，取在所有 benchmark 都不違反功率限制的最高頻率。
- 兩個功率目標：43 W（baseline 350 MHz）、23 W（baseline 200 MHz）。
- 比較：1 Level（只有全域控制、無局部）與 2 Level（六種局部控制器）。
- 指標：相對固定頻率的 speedup、PPE、最大功率／目標。

**關鍵結果（regime：GPGPU-Sim＋GPUWattch，GTX 480 15 SM，Rodinia 子集）**
- 23 W 目標、1-Level：平均 speedup **26.5%**；PPE 61% → 88.8%；平均最大功率為目標的 96.5%（Fig. 9、10，Sec. IV-B）。此目標下**未呈現局部控制器結果**，作者說局部控制器在低功率時會與全域控制互相干擾（局部調整造成全域無法管理的電流變化），需要較小的頻率步階。
- 43 W 目標：1-Level 平均 speedup 5.0%；最佳局部控制器（dynamic target active warp）平均約 12%（Fig. 4）；該控制器取得 700 MHz 無限制效能的 85.2%；PPE 54.4%（350 MHz）→ 1-Level 61.1% → 最佳局部 65.6%（Fig. 7）。
- 功率合規：43 W 時 1-Level 平均最大功率為目標的 74.8%，最佳局部控制器 81.1%（最大 95.8%），均未超限（Fig. 8）。
- 短時超標：全域控制器反應式，可能超標 <20 µs，作者主張由晶片電容濾掉。
- 局部控制器對 particlefilter、myocyte、lud 反而比 1-Level 差（warp 行為誘使降頻）。
- 摘要宣稱的「兩個功率目標平均 26% 與 12%」要小心：26% 是 23 W 的 1-Level，12% 是 43 W 的最佳 2-Level，兩者控制器不同。

**作者自述限制**
局部控制器未充分最佳化；低功率下局部控制器未能穩定；PID 需依系統重調；不模擬熱（假設功率上限低於 TDP）；沒有與其他功率封頂方法（RAPL 類）做定量比較；僅 GTX 480 模擬。（以上皆見 Sec. IV–V）

**對本 project 的用處**
- 控制策略（可直接借）：全域功率誤差 → PI（不含 D）→ 全域「電壓縮放」；每個分割（partition）一個局部 ratio（0.7–1.0，步階 0.05）；局部指標用活躍度（SM 佔用／IPC 代理）搭動態目標。我們的「全域功率上限＋多租戶」剛好對映「全域層＝機架／晶片預算，局部層＝每租戶分割」。
- 評估設計（可直接借）：固定頻率 baseline 的選法（所有 workload 都不超限的最高頻率）、PPE 定義、「最大功率／目標」合規圖、1-Level vs 2-Level 對照、兩個功率目標看可擴展性。
- 動機：用 PPE 講「為什麼要有功率感知排程」。
- 功耗模型：只提供「活動因子×組態」的 GPUWattch 概念，不給公式；V²·f 的具體形式要另找（見 SSAGA、下方建議）。
- 差異：它是純硬體（片上 VR、1 µs 週期）、單一應用、功率上限為目標、模擬器（GPGPU-Sim，舊架構）；我們是真 GPU 上軟體模擬、多租戶、每分割 V/F，控制週期受限於 kernel 時間尺度。

**延伸閱讀（未讀）**
1. Straube et al.（CAPP 原版 CPU 版，本文 ref. [26]）——全域／局部兩層控制的原始設計。
2. GPUWattch（本文 ref. [18]，作者未在本文核對）——功耗模型細節。
3. Lee et al.（Improving throughput of power-constrained GPUs using DVFS and core scaling，SSAGA 論文 ref. [2]）——頻率與核心數同時調。

---

## 論文 2：MuxWise（arXiv 2504.14489）

**書目**
- 標題：Towards High-Goodput LLM Serving with Prefill-decode Multiplexing
- 作者：Yukang Chen, Weihao Cui, Han Zhao, Ziyi Xu, Xiaoze Fan, Xusheng Chen, Yangjie Zhou, Shixuan Sun, Bingsheng He, Quan Chen
- venue：arXiv:2504.14489（cs.OS，v1 2025-04-20，v3 2026-02-07）；v3 版面為 ASPLOS '26（Pittsburgh，2026-03-22～26），DOI 10.1145/3779212.3790236（取自 v3 PDF 內文）
- URL：https://arxiv.org/abs/2504.14489
- 查證等級：【全文】（v3 正文 18 頁含 Discussion／Related Work／Conclusion；附錄的重現步驟只掃過）。**全文無任何功率、能耗、DVFS、頻率相關內容**（已全文搜尋確認），它與本 project 的關係只在「SM 空間分割的機制與代價」。

**問題與動機**
LLM serving 要同時滿足 prefill 的 TTFT 與 decode 的 TBT SLO。disaggregation（Splitwise 等）靜態切 GPU、縮小 KV cache 池；chunked-prefill 在 SLO 與利用率間兩難。提出「GPU 內 prefill-decode 多工」：prefill 與 decode 跑在同一 GPU 的不同 SM 上，共享記憶體。

**方法**
- SM 分割機制（Sec. 3.2.1）：比較 MIG／MPS（跨 process，無法靈活調整）與 **GreenContext**（同 process，把 CUDA stream 綁到指定 SM，重新設定只需一次 stream synchronization，約微秒級），選 GreenContext。兩階段共用同一記憶體空間，所以共享單一 KV cache 池。
- bubble-less 引擎：prefill 以 transformer 層為單位（layer-wise）發射以對齊 decode 的時間；用 CUDA event 輪詢（query-based synchronization）合併請求；層切造成的額外開銷 ≤1.5%（Sec. 4.5）。
- 競爭感知估計器（Sec. 3.3）：
  - Solo-run 預測器：prefill 延遲 T = θ1·Σ n_i² + θ2·Σ n_i·r_i + θ3·Σ n_i + θ4（式 1）；decode 延遲 T = θ1·Σ r_i + θ2·bs + θ3（式 2）；n＝新 token 數、r＝重用的 context 長度、bs＝batch size。最大偏差 prefill 8.16%、decode 8.84%；離線 profiling 數小時。
  - Contention guard：分割後兩個 phase 搶共享的記憶體頻寬，GPU 不提供頻寬管理或監測。他們量到 decode 因競爭造成的 slowdown 範圍「接近 0 到約 30%」（Fig. 11，掃 8×A100 與 8×H100、Llama-8B／70B，prefill context 1,024–128K、decode reused 1,024–1,024K、分割 SM 數不同；完整 profiling 一週）。實務上取格點內最大 slowdown 作 worst-case 係數（A100 最大 20%、H100 最大 30%）；粗格點用 6–7 種分割、每 16 SM 一階，約 7K 樣本、12 小時。
  - 16 SM 粒度的原因：H100 以後 kernel 需要 16 SM（thread block cluster）；更細無明顯效益。
- 派發器（Sec. 3.4）：先保證 decode SLO，只給 decode「剛好夠」的 SM（用 worst-case 估計），其餘全給 prefill；每次 prefill 批完成或 decode iteration 結束時重新決策；發射 prefill 層數 N_PL = ⌈(T_d × N_T)/T_P⌉（T_d＝decode 估計延遲、T_P＝prefill 估計延遲、N_T＝層數）；短請求可搶占長 prefill，不允許遞迴搶占。

**實驗設定**
- 硬體：8×A100-80GB（NVLink 600 GB/s）為主；另 8×H100-SXM5-80GB、8×H200-SXM5-141GB（Qwen3-235B）。軟體：PyTorch 2.6.0、SGLang 0.4.10post2、CUDA 12.8、driver 570.124.06。
- 模型：Llama-8B、Llama-70B、Qwen3-235B（MoE）。
- workload：真實 Conversation、Tool&Agent trace（Table 1）；合成的 ShareGPT／OpenThoughts／LooGLE。
- baseline：SGLang chunked-prefill、NanoFlow、LoongServe、SGLang-PD（靜態 disaggregation）。
- 指標：P99 TTFT、P99 TBT、SLO attainment、goodput（TBT SLO：8B 50 ms、70B 100 ms）。

**關鍵結果（regime：多 GPU 伺服器、TP=8、上述 trace；不是單 GPU 多租戶）**
- 摘要：goodput 平均 2.20×、最高 3.06×（對 SOTA baseline）。Sec. 4.2.3：Llama-8B 對 chunked／NanoFlow／LoongServe／SGLang-PD 為 2.6×／5.2×／2.0×／1.3×；Llama-70B 為 3.06×／2.62×／1.62×（NanoFlow 不滿足 SLO）。
- H100／H200：對 chunked-prefill 平均 P99 TTFT 2.28×、P99 TBT 1.81×（Fig. 16）。
- Fig. 18：不同 workload 的 prefill／decode SM 分配差異大（LooGLE 多給 prefill、OpenThoughts 多給 decode）；突發時 30 秒內啟用全部 6 種分割組態。
- 開銷（Sec. 4.5）：建立一組 green context 約 4 MB；與 CUDA Graph 併用讓記憶體增加約 6.2%（8B/70B、A100/H100）；layer-wise 發射開銷 ≤1.5%。
- Fig. 3：decode 的算力需求對重用長度不敏感、prefill 隨重用長度上升——也就是「不同階段對 SM 數敏感度不同」的實證。

**作者自述限制（Sec. 5、6）**
SLO 寬鬆或無 SLO（離線）時沒有優勢；prefill 實例持續處理長請求（如 chunked pipeline parallelism）或多工使 TTFT 違反時效益有限；contention 無法被管理只能保守估計；libsmctrl 不支援 CUDA graph（Bullet 的 SM 分配實測不會改變）；未開源（「發表後開源」，artifact 有 SGLang fork 的 branch）。

**對本 project 的用處**
- 空間分割層（最重要）：這是真 GPU 上可行的分割機制清單與取捨——GreenContext（同 process、微秒級重設、可共享記憶體、其 artifact 附錄註明 driver 需 >570）、MPS（需重啟調整）、MIG（粒度粗）、libsmctrl（不支援 CUDA graph）。我們若要在多租戶下「依 SM 群分調頻」，GreenContext 或 libsmctrl 是候選分割器；分割粒度要預設 16 SM 的倍數（H100 以後），這決定 per-partition V/F 的最小單位。
- 時間拉長與敏感度：Fig. 3、Fig. 11 說明「不同 phase 對 SM 數／頻寬的敏感度不同」；contention guard 的概念（用離線 profiling 取 worst-case 係數）可借來處理「我們的拉長模型與真實 co-run 競爭疊加」問題。
- 控制策略／排程：「先保證敏感租戶 SLO、只給剛好夠的資源、剩餘給其他」的 best-fit 派發邏輯，可改寫成「保證敏感租戶不被降頻、把降頻預算給對頻率不敏感的租戶」。N_PL 的對齊思路可啟發 kernel 級時間拉長的同步。
- 模型：式 1／2 的「複雜度特徵＋少量係數線性迴歸、誤差 <9%」是可複製的離線預測手法（可替代或校正我們的 s 估計）。
- 差異：MuxWise 完全沒有功率／頻率；它只處理 SM 空間分割與競爭；租戶是同一模型的兩個 phase，而非獨立租戶；其 slowdown 來自記憶體頻寬競爭，在我們的設定裡是「真實發生」的，不需模擬。

**延伸閱讀（未讀）**
1. libsmctrl（本文 ref. [7]，SM masking 函式庫）——分割機制細節與 CUDA graph 限制的來源。
2. Semi-PD（本文 ref. [18]）與 Bullet（ref. [28]）——另兩種 PD 分割做法（MPS 常駐 process；libsmctrl）。
3. DynamoLLM（arXiv 原始碼 bib key 為 stojkovic_dynamollm_2025，只由 PDF bib key 推測，正文未見引用，**未確認**內容）——與 LLM serving 能耗有關的可能起點，需另行查證。

---

## 論文 3：SSAGA（DOI 10.1145/3014163）

**書目**
- 標題：SSAGA: Streaming Multiprocessors Synthesized for Asymmetric GPGPU Applications
- 作者：Shamik Saha, Prabal Basu, Chidhambaranathan Rajamanikkam, Aatreyi Bal, Koushik Chakraborty, Sanghamitra Roy（Crossref 紀錄）
- venue：ACM Transactions on Design Automation of Electronic Systems（TODAES），Vol. 22 No. 3，頁 1–20，2017-07-31 出版（Crossref；article 編號 49 來自搜尋結果引用 dblp，未直接驗證）
- DOI：10.1145/3014163。URL：https://dl.acm.org/doi/10.1145/3014163
- 查證等級：【摘要】（期刊版）＋【全文】（同作者 2016 年 Utah State 碩士論文，題名為 "SSAGA: Streaming Multiprocessors (SMs) Sculpted for Asymmetric GPGPU Applications"，46 頁，同主題的前身版本）。ACM PDF 回 HTTP 403，期刊全文拿不到。**以下細節與數字全部來自碩士論文版，期刊版可能有擴充或數字不同，引用前請核對期刊版。**
- 論文版 URL：https://engineering.usu.edu/ece/files/pdfs/student-papers/thesis/2016/saha-shamik-ms-thesis-2016.pdf

**問題與動機**
GPGPU 應用對頻率敏感度差異極大（Fig. 2.1：APP SDK 各 benchmark 在 525／350 MHz 相對 700 MHz 的效能衰退；Histogram、RadixSort 頻率降 50% 衰退 <5%，BitonicSort、BlackScholes 同樣降頻衰退約 50%）。作者主張：與其對一顆為高頻設計的 SM 做 DVFS（動態功耗下降有限、電壓幾乎降不下去），不如設計出「在不同 V/F 固定點最佳化」的 SM 群，再把應用依敏感度對映上去。

**方法**
- 硬體組織：GPU 切成 4 個 V/F 域（SM cluster），每域 20 SM；不做每 SM 獨立調壓，理由是電壓調節器的面積／功耗開銷與實體設計難度。空間多工（spatial multitasking）：多個應用同時在 GPU 上，各占一個域，SM 平均分配，並做記憶體隔離。
- 功耗模型：不是 GPUWattch；用 Synopsys Design Compiler 合成開源 GPU RTL（Theia GPU）、32 nm 標準元件庫、多 Vt 優化，在多個目標頻率取動態＋漏電功耗；再用 Multi2Sim 的 SM 使用率資料算工作負載相依的執行期功耗；熱用 HotSpot 6.0 grid model（只用於峰值溫度）。「DVFS」組對照則是把標稱設計的功耗依頻率縮放。
- 最佳化問題：目標 maximize Σ_i Δ(Perf/Power)(ν_i)（式 3.3，Perf 以 IPS 計、各應用對自己標稱頻率 F_n 下的 PPW 正規化），限制：平均相對效能 (1/k)Σ Perf(F_i)/Perf(F_n) ≥ P0（式 3.4），頻率界 F_l ≤ F_i ≤ F_n。解空間為 nPk·p^k（例：n=20、k=4、p=4 時 29,767,680）；用 SPSA（α=0.6、γ=0.1、最多 100 次迭代；Bernoulli ±1 擾動）而非 MILP／SA。
- 排程：ObPAS（隨機組 4 個應用，高算力密集者配高 V/F 域，記憶體密集者配低域）、EnPAS（以 MA/AI＝記憶體存取數／ALU 指令數比分算力與記憶體密集，配成「一搭一」的 workload，Algorithm 2）。特徵以 firmware 的 LUT 存。
- 求出的 V/F 域（Table 5.1，約 2000 個合成 workload 優化而得）：1.05 V／700 MHz、0.96 V／600 MHz、0.96 V／500 MHz、0.96 V／400 MHz（其中三域同為 0.96 V，說明為保證時序）。

**實驗設定**
- 模擬器：Multi2Sim 模擬 AMD Evergreen 架構「Radeon R9」，80 SM、700 MHz、L2 8×256 KB、記憶體頻寬 264 GB/s（Table 4.1）。
- benchmark：AMD APP SDK 的 17 個 GPGPU 應用；10 個代表性 workload，每個含 4 應用（Table 4.2、4.3）。
- 比較：SPAT-MT（標稱頻率空間多工）、SPAT-MT-DVFS（每應用選最佳 V/F，僅兩個電壓 0.96／1.05 V，頻率 400–700 MHz）、SSAGA、SSAGA＋核心 power gating（PG）；皆有 ObPAS／EnPAS 兩版。
- 指標：功耗、能效（IPS/W）、峰值溫度。

**關鍵結果（regime：Multi2Sim 模擬 Radeon R9、APP SDK、4 應用 workload；功耗為 32 nm 合成估計）**
- 摘要（期刊版）：相對空間多工 GPU 平均能效提升 20%。
- 碩士論文版細項：SSAGA-ObPAS／EnPAS 功耗各降 16%／16.5%（相對各自 SPAT-MT）；加 PG 降 29%／30%；能效平均提升 13%／15.62%，加 PG 為 18%／20%；峰值溫度改善 2.3–4.7%（ObPAS）、3.3–8.7%（ObPAS-PG）、3.6–8.1%（EnPAS）、4.7–10.7%（EnPAS-PG）（Fig. 5.1–5.3）。
- 失敗案例：全算力密集的 W2O，SSAGA 能效略低於 SPAT-MT：降頻的效能損失蓋過節能。
- 動機實驗：合成電路比較顯示，在 33% 標稱頻率下，DVFS 縮放的標稱設計比客製設計的能效差約 50%、動態功耗高約 32%（Fig. 2.2、2.3）；17 個應用的 PPW 對頻率曲線有三型：單調上升（Histogram、BinomialOption）、單調下降（SobelFilter、Reduction）、非單調（PrefixSum）（Fig. 3.1）。

**作者自述限制**
未與 intra-SM 多工（Warped-Slicer、Simultaneous Multikernel）比較能效；每域固定 SM 數（平均分配）；V/F 域是設計時固定；僅模擬、無實體；一旦硬體固定，應用組合要靠排程適配。

**對本 project 的用處**
- 時間拉長與敏感度 s（最直接可借）：Fig. 2.1 的兩點測量（525、350 MHz vs 700 MHz）可作為估計敏感度的程序；兩個極端值（<5% 衰退 vs 約 50% 衰退）給出 s 的實際範圍。若假設 T(f)=T0·[s·(f_max/f)+(1−s)]，則 Histogram／RadixSort 的 s≈0.1 以下、BitonicSort／BlackScholes 的 s≈1（此式與 s 解讀是我的推演，論文只給衰退百分比，未提這個公式）。
- 功耗模型：論文證明「純 V²f 縮放」在低電壓段會高估節能（因為電壓有下限，其表中三個頻率共用 0.96 V）。建議 V/F 表加電壓下限。
- 排程／控制策略：目標函數「Σ ΔPPW s.t. 平均相對效能 ≥ P0」與 MA/AI 分類、EnPAS 的「算力×記憶體」配對，可原樣搬到多租戶：把每個租戶當一個「應用」，分割當 V/F 域。SPSA 是可複用的搜尋器，但在小規模（k≤4 租戶、p≤8 檔）直接窮舉即可。
- baseline：SPAT-MT（標稱頻率空間分割）與 SPAT-MT-DVFS（每應用調頻）正是我們該有的兩個對照。
- 差異：SSAGA 的 V/F 是「設計時固定」的 4 域，不是執行期可調；功耗來自 RTL 合成而非活動因子模型；不是真 GPU；只有兩個電壓。

**延伸閱讀（未讀）**
1. Adriaens et al.（The case for GPGPU spatial multitasking，本文 ref. [5]）——空間多工的基礎論文。
2. Mei et al.（A measurement study of GPU DVFS on energy conservation，ref. [25]）——真 GPU DVFS 量測研究。
3. Lee et al.（Improving throughput of power-constrained GPUs using DVFS and core scaling，ref. [2]）——同樣談功率受限 GPU 的 DVFS 加核心數調整。

---

## 三篇的關係與比較

| 項目 | GPU-CAPP (2018) | SSAGA (TODAES 2017) | MuxWise (ASPLOS 2026) |
|---|---|---|---|
| 目標 | 固定功率上限下最大化效能（PPE） | 能效（IPS/W）最大化 | LLM serving 的 goodput（滿足 SLO） |
| 空間分割 | 每 SM 一個局部控制器（無應用分割） | 4 域×20 SM，每應用占一域 | GreenContext 把 SM 分給 prefill／decode，16 SM 粒度 |
| V/F | 執行期連續調整（0.7–1.0 ratio，100–700 MHz） | 設計時固定 4 組（1.05 V/700 … 0.96 V/400） | 無（不做 DVFS） |
| 控制／決策 | PID 全域＋門檻式局部，週期 1 µs | SPSA 離線最佳化＋ObPAS／EnPAS 排程 | worst-case 估計器＋SLO-aware 派發，每 iteration |
| 功耗模型 | GPUWattch（活動因子，動態＋靜態） | RTL 合成（32 nm）＋HotSpot | 無 |
| 敏感度概念 | active warps／IPC 當代理 | 實測頻率衰退 + MA/AI 分類 | decode vs prefill 對 SM 數敏感度不同（Fig. 3） |
| 平台 | GPGPU-Sim，GTX 480（15 SM） | Multi2Sim，Radeon R9（80 SM） | 真 GPU：A100／H100／H200 |
| 多租戶 | 否（單應用） | 是（4 應用／workload） | 兩階段（同模型），不是獨立租戶 |
| 主要數字 | 23 W：+26.5%（1-Level）；43 W：約 +12% | 能效平均 +20%（期刊摘要） | goodput 平均 2.20×（最高 3.06×） |
| 查證等級 | 全文 | 期刊僅摘要；碩士論文版全文 | 全文 |

三者拼起來剛好是我們 project 的三層：**MuxWise 提供真 GPU 上的分割機制與競爭／預測手法；SSAGA 提供敏感度、V/F 檔位、排程（誰配哪個 V/F）的設計與目標函數；GPU-CAPP 提供功率封頂下的兩層控制與評估指標。** 沒有一篇同時做「真 GPU＋per-partition V/F＋多租戶＋功率上限」，這正是我們的空位。

---

## 對本 project 設計的具體修改建議（皆為我的推論，需我們自行驗證）

1. **功耗模型加三項，不只 V²·f。**
   - 每租戶分割 i：P_dyn,i = α_i · k · N_SM,i · V_i² · f_i，α_i 為由實測使用率得到的活動因子（GPU-CAPP 用 GPUWattch 活動因子的做法）。
   - 靜態項：P_static,i ∝ N_SM,i · V_i（可再加溫度項，初期可省）。
   - 不隨 SM V/F 縮放的常數項：記憶體／uncore／HBM 功耗，另設一項。MuxWise 指出記憶體頻寬是無法被分割管理的共享資源，若把它也乘 V²f 會嚴重低估降頻時的剩餘功耗。
   - **V/F 表要有電壓下限 V_min**：V(f)=max(V_min, V_0 + β·(f−f_0))。SSAGA 的表有三個頻率共用 0.96 V，表示低頻段只剩 f 線性，節能比 V²f 小；這會直接改變「把記憶體密集租戶降到多低」的最佳點。
2. **敏感度 s 用兩點量測、並預留與真實競爭疊加的處理。**
   - 每個租戶在不同「等效頻率」下的時間用 T(f)=T_0·[s·(f_max/f)+(1−s)]，s 以兩個頻率點（如 f_max 的 75%、50%）的實測拉長比反推（SSAGA 做法）。非單調的 PPW 曲線（PrefixSum 型）提醒我們：s 不是常數，最好每個租戶按 kernel 類型（或階段）各自量。
   - 因為我們跑在真 GPU 上，真實的 co-run 競爭（MuxWise 量到的 0–30% slowdown）已經包含在量到的 T_0 內；拉長模型只該疊加「頻率」那一項，避免重複計入。如需預測別的分割組合，再借 contention guard 的 worst-case 係數法。
3. **控制器設計：兩層、全域 PI＋局部 ratio，週期放寬到 kernel 尺度。**
   - 全域：功率誤差 → PI（不要 D；加 integral clipping 與 feed-forward），輸出全域電壓縮放。
   - 局部：每個分割一個 ratio，範圍 0.7–1.0、步階 0.05；指標用活躍度（我們可得到的代理：SM active cycles／occupancy／吞吐），採動態目標版（GPU-CAPP 最佳）。
   - 控制週期：GPU-CAPP 的 1 µs 是硬體；軟體模擬至少要是「一個 epoch＝若干 kernel／iteration」（MuxWise 在每個 iteration 或 prefill 批結束時決策），建議從 1–10 ms 起掃。
   - 低功率目標時，局部步階要變小，否則會與全域迴路互相干擾（GPU-CAPP 在 23 W 沒法用局部控制器，自述原因）。
4. **加 V/F 轉換延遲參數，並掃描。** GPU-CAPP 以 99–331 ns（硬體 VR）假設近乎零延遲；我們的版本是軟體模擬，應把轉換延遲做成可設參數（例如 0、10 µs、100 µs、1 ms 幾檔）看效能對延遲是否敏感。這是我的建議，論文沒有給軟體或真實片外 VRM 的數字。
5. **分割粒度與重設成本：以 16 SM 為單位、以 GreenContext 為首選機制。** H100 以後的 kernel 需要 16 SM；重設只需 stream sync（微秒級）；libsmctrl 不能與 CUDA graph 共用，別用在要用 graph 的租戶。我們要核對手上 GPU 型號是否支援這些條件。
6. **排程目標函數與 baseline。**
   - 目標：maximize Σ_i ΔPPW_i，限制「平均相對效能 ≥ P0」與「總功率 ≤ 上限」（結合 SSAGA 式 3.3／3.4 與 GPU-CAPP 的功率目標）。租戶 k≤4、檔位 p≤8 時直接窮舉，不必用 SPSA。
   - 配對／配置規則：高 s（算力密集）的租戶配高 V/F，低 s 的租戶配低 V/F；EnPAS 的算力＋記憶體配對可用來決定「哪兩個租戶同 GPU」。
   - baseline：(a) 固定頻率（所有 workload 都不超限的最高頻率，GPU-CAPP 作法）；(b) 空間分割、全部標稱頻率（SSAGA SPAT-MT）；(c) 空間分割＋每租戶固定最佳 V/F（SPAT-MT-DVFS）；(d) 只有全域控制（1-Level）。
   - 指標：PPE（平均功率／上限）、相對固定頻率的 speedup、最大功率／上限（合規）、能效（IPS/W 或 energy-per-task）；多租戶再加每租戶 slowdown 與公平性。
7. **多租戶 SLO 保護（借 MuxWise）。** 對對頻率敏感的租戶設最低頻率，用 worst-case（係數取格點最大）估計時間；把降頻預算集中在低 s 租戶上；失敗案例（SSAGA 的全算力密集 W2O）要主動當負面測資放進評估。

## 未確認事項
- GPU-CAPP 的 venue（是否 HiPC 2018）與 DOI：PDF 內文沒寫，未確認。
- SSAGA 期刊版全文細節（尤其具體數字與是否含更多 benchmark／設定）：未讀到，需有 ACM 存取權的人核對。
- MuxWise 的 H100／A100 上 contention 數字是多 GPU TP=8 實驗，不能直接當單 GPU 多租戶的係數；我們必須自己量。
