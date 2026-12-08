---
id: 2026-11-23-confluxserve-co-batches-only-the-linear-layers-across-different-sp-degrees-on-4-to-8-gpus-so-on-one-h200-only-the-waterfill-budget-and-attention-overlap-ideas-remain
problem: vm-final-per-sm-dvfs
kind: research
aliases: [confluxserve, conflux-parallelism, xp, arxiv-2610-37810]
tags: [same-gpu-pd, goodput, slo, sequence-parallelism, co-batching, greencontext, paper-review]
updated: 2026-11-23
confidence: medium
confidence_note: "全文 20 頁（含附錄）精讀，數字逐項核對圖表。降為 medium 的理由：(1) 圖 12、16、17 的數值只能從圖上與內文讀，內文有寫的才引用；(2) 論文沒有獨立的 Limitations 段，「弱點」是我從實驗設定讀出的，標為推論；(3) 對我們的對照多為推論，沒有在 H200 上驗證。"
---

> 2026-11-23 子代理精讀（全文 20 頁）
>
> **主 session 抽查（2026-11-23）**：對 PDF p.11 原圖核對 Fig.13（8K：1.07／1.13／1.23×；32K：1.11／1.16／1.34×）、§8.2 增強排程 goodput 1.26／1.52／1.44×、Fig.14a 注意力重疊 36.5→28.0 ms（1.3×，每 GPU 32 個 decode），一致。
> **§6 表格「+9～16% 對不回」已解**：ARCH_PLAN 的數字是累進消融相鄰兩步的比值，1.23／1.13≈1.09（8K）、1.34／1.16≈1.16（32K），也就是「拿掉 co-batching」這一步單獨的代價。注意它的口徑：**4×H100、Qwen-14B、注入一個 prefill 的完成延遲**，不是 goodput；而且是整個 co-batching（線性層權重讀一次），不是 DSM 共用權重 tile。拿它當 A4 的上限要附這些條件。

# ConfluxServe 只把線性層跨不同 SP 度混批次，需要 4～8 張 GPU；單張 H200 上剩下的是 waterfill 預算與 attention 重疊兩個想法

論文：arXiv 2610.37810，Wenhao Chen、Hong Zhang（University of Waterloo），2026-10-27，cs.DC，arXiv preprint，venue 未載明（p.1）。原檔在本機 private-logs/papers/2610.37810（不進 repo）。以下頁碼是 PDF 頁碼（與論文頁碼一致，1～20）。標「推論」的是我的判斷，不是論文原文。

## 1. 一句話結論與問題設定

**原文結論**：prefill 與 decode 資源互補（compute vs HBM 頻寬／容量），但平行度偏好相反。同批共跑（chunked prefill、spatial multiplexing）要求兩階段共用同一組平行度；分開跑（DistServe、LoongServe）能各用各的平行度卻放棄互補利用。作者稱這個兩難為 **utilization–efficiency dilemma**（p.1、§3.3 p.4）。ConfluxServe 用 operator 層級的異質執行同時拿兩者，在 Mooncake-Toolagent 上比最強 baseline 高 1.26–1.62 倍 goodput（摘要 p.1、§8.2 p.10）。

兩個觀察（§3.2 p.3–4）：
- prefill 要 scale-out：Qwen3-14B／H100，32K prompt 要至少 2 張、64K 至少 4 張才守得住 2 s TTFT（Fig.4a）。SP 在 degree 8 保有 93% 並行效率，TP 只有 66%（Fig.4b，32K prompt）。
- decode 要窄：16 個 request、4K～16K context，單 GPU 一個 iteration 已在 25 ms 內完成（Fig.5a）。degree 8 時並行效率 TP 39%、SP 16%（Fig.5b，batch 16、8K context）。

「uniform-parallelism tax」＝兩階段被迫共用同一個平行度，必有一方偏離最佳點（p.4）。

## 2. Conflux Parallelism（XP）的機制

### 2a. operator 層級的拆法（§4 p.5、附錄 B p.16–17）

| operator | 處理 | 理由（原文） |
|---|---|---|
| QKV／O projection、FFN（稠密線性層） | **P 與 D co-batch**，一次 GEMM；每個 rank 把自己的 prefill token 與 decode token 串在一起 | 權重矩陣共用，批越大算術強度越高（Table 7：隨 B 上升） |
| attention | **不 co-batch**，兩條路徑分開：decode 在本 rank 本地算；prefill 走 Ulysses-SP（兩次 All-to-All） | attention 的 KV 是各 request 私有，批次變大算術強度不變（Table 7），co-batch 的收益本來就小；且不同 SP 度的 QKV 版面不同，無法在單次 kernel 內混批 |

只有 attention 之前與之後各一個同步點（Fig.7 p.5、Fig.11 p.7）。

### 2b. 平行度怎麼分

- 每個 XP instance 內，GPU 先依「固定的 base TP」分組，每組當一個邏輯 rank。base TP 依「放得下權重＋留夠 KV」選（§5 p.6）。
- **decode request 固定駐留在單一邏輯 rank**，KV 不搬、不跨 rank。
- **prefill 跨邏輯 rank 做 SP**（SP 度固定為 instance 內最大值，不在執行時調整，p.6）。
- 實驗組態：Llama-8B 與 Qwen-14B 用 base TP1＋SP4；Qwen-32B 用 base TP2＋SP4（p.10）。附錄 C（p.18、Fig.18）說明與 base TP 疊合：QKV 為 column-parallel、O 與 FFN 第二層 row-parallel，各接 All-Reduce。
- 本文只用 TP 與 SP；論文未載明 DP／EP／PP 的組合。

### 2c. 資料在平行度之間怎麼搬

- **進 attention 前**：prefill 的 Q/K/V 從 sequence 切分 All-to-All 成 head 切分（每個 rank 拿全序列的一部分 head），**attention 後**第二次 All-to-All 換回 sequence 切分（Fig.2 p.2、Fig.7）。
- **KV 版面**：prefill KV 是 head-sharded，decode KV 是 rank-local（Fig.8 p.6）。後續 chunk 直接重用歷史 KV，不用重新搬。**只有 prefill 完成、轉成 decode 的那一刻要搬一次 KV**（head-sharded → 選定的 decode rank），走 intra-node 高頻寬互連，逐層與 prefill 重疊（§7 p.9）。
- 通訊量（Table 6 p.17，每 rank 每個 Transformer block，P 為平行度）：

| 平行 | 通訊 | 每 rank 通訊量 | 隨 P 變化 |
|---|---|---|---|
| TP | 2× All-Reduce | 4((P−1)/P)·BSH | Θ(1) |
| Ring-SP | P2P KV 循環 | 2((P−1)/P)·B(C+S)H/G | Θ(1) |
| Ulysses-SP | 2× All-to-All | 2((P−1)/P²)·BSH(1+1/G) | **Θ(1/P)**，且與歷史長度 C 無關 |

  （B＝batch，S＝chunk 長，C＝歷史長，H＝hidden，G＝Q/KV head 比。）Ulysses 的代價：兩個全域同步點，且 SP 度受 head 數上限（GQA 更緊）（附錄 A p.16）。論文選 Ulysses 因為對 chunked prefill 通訊隨 P 下降（p.2）。
- 通訊成本模型：f_comm(n)＝a_comm·n＋a_comm,0，n＝各 rank 最大的 prefill 分片（附錄 D 式 11 p.18）。

### 2d. ASCII 圖（依 Fig.7、Fig.8、Fig.10、Fig.11 整理；單層、2 rank，prefill A 切在兩 rank，decode B 在 rank0、C 在 rank1）

```
            rank 0                                  rank 1
 tokens  [a3 | b4]                              [a4 | c2]
            |                                       |
   QKV ---- 一次 GEMM（P＋D co-batch）------------- QKV      <- CUDA graph（共用線性層）
            |  a3,b4                                |  a4,c2
            |   \__ All-to-All (prefill Q/K/V) __/  |
   D stream:  本地 attention(b4 | KV 在本 rank)      本地 attention(c2)
   main    :  Ulysses attention(a 的 head shard 0)   (head shard 1)   <- eager 小區間，GreenContext 分 SM
            |   /__ All-to-All (回 sequence 切分) __\ |
   O proj + FFN ---- 再次 co-batch ---------------- O proj + FFN      <- CUDA graph
```

執行方式（§6.1 p.7、Fig.10）：線性層段落用 piecewise CUDA graph；attention 區間回到 eager，prefill 路徑在 main stream（含 All-to-All 與 attention kernel）、decode attention 在另一條 D stream；用 **GreenContext**（NVIDIA CUDA driver API，p.7）切 SM：給 decode 的是「撐到它單跑峰值 HBM 頻寬 90% 所需的最少 SM 數」，其餘給 prefill。

## 3. 排程與 SLO 機制

### 3a. 排程（§5–6 p.6–9、附錄 E–G p.19–20）

- 全域 router 把新 request 送到「正規化排隊工作量」最低的 instance；instance 內每個 iteration：所有駐留 decode 各前進一個 token（stall-free），剩下的容量給 prefill（Fig.9 p.6）。
- **TBT-safe prefill budget**：在不違反 TBT SLO 下，這一步能帶多少 prefill token。
- **延遲模型**（式 2–6 p.7–8）：T_iter＝L·(T_GEMM＋T_ATTN)。T_GEMM＝f_GEMM(max_r(n_p^r＋n_d^r))（最忙 rank 決定）；T_ATTN＝max{βT_P, αT_D}，α、β≥1 是並行造成的互相拖慢係數，由離線 profiling 校準。f_GEMM(n)＝γn＋γ0、f_D(W)＝a_D·W＋a_D,0（W＝rank 上 decode context 總和）、f_P 與 prefill 的 ℓ(c＋(ℓ+1)/2) 成正比（附錄 D p.18）。
- **Waterfill dispatch**（附錄 E 式、Alg.2 p.19）：二分搜尋找最大的「共同 token 負載水位」n_target 使延遲仍滿足 TBT；每個 rank 還能多收 max{0, n_target − n_d^r − n_p^r}，加總即預算 B；把 prefill token 優先填給 decode 輕的 rank。原則：**平衡各 rank 的 n_p＋n_d**。
- **TTFT 側**：Moore–Hodgson admission（EDF 排序，超載時踢掉剩餘 prefill 最長者，附錄 G p.20），被踢的以 SJF 補位；Alg.1 p.9。
- **decode placement（dual-mode）**：KV 使用率低於門檻 η 時用 worst-fit（放進 aggregate decode context 最小的 rank，平衡 decode 負載）；全部超過 η 時改 best-fit（壓緊、保留碎片空間）。附錄 F p.19–20。
- 複雜度 O(R log R＋RN log B)；實測排程延遲 0.36±0.05 ms（佇列深 10）到 1.04±0.05 ms（深 500），非同步於 GPU 執行（Table 5 p.12）。

### 3b. SLO 與 goodput 的定義（§8.1 p.9）

- TTFT／TBT SLO：Llama-8B 為 1 s／50 ms；Qwen-14B 與 Qwen-32B 為 2 s／100 ms（沿用先前工作）。
- request 達標 ⇔ **每個輸出 token 都達標**：第 i 個 token 的期限＝TTFT_SLO＋(i−1)·TBT_SLO（相對 arrival），任一個 token 逾期即不達標。
- goodput＝**SLO attainment ≥95%** 的最大持續到達率（Poisson 或否論文未載明；做法是對 trace 的 inter-arrival 等比例縮放，p.9）。

### 3c. 與 SCOREBOARD v1 是否可比

| 項目 | ConfluxServe | SCOREBOARD v1 | 可比？ |
|---|---|---|---|
| 達標判準 | 每 token 逐 token deadline | 平均 TPOT ≤ k·solo（DistServe 派） | 否。逐 token 比平均嚴，抓得到 stall |
| SLO 門檻 | 絕對值 1s/50ms、2s/100ms | k=7.5／10 乘 solo | 否 |
| 達標比例 | 95% | 90%（另報 99%） | 否 |
| 負載 | 真實 trace（Mooncake、Qwen），prompt P50 約 1K～12K | 2048/256、512/512、ShareGPT 形 | 否 |

- **推論**：ConfluxServe 的指標最接近我們 `src/rescore_s12.py` 的 `deadline(T,P)`（逐 token 期限），而不是 `att(T,P)`。若要與之比，應在我們的 JSONL 上另加 95% 版本的 deadline 指標（不改 v1 主指標；v1 凍結，加報不算改門檻）。
- 論文**沒有**報 P99 TBT 容量（Sarathi 派），兩者無法互換。
- 論文用 TBT SLO 當調度限制（排程時就守 TBT），不是事後統計；與 v1 事後重算不同。

## 4. 實驗設定與主要數字

**硬體與軟體**（p.9）：NVIDIA H100 SXM5 80GB，NVLink；Llama-8B 與 Qwen-14B 用 4 張、Qwen-32B 用 8 張。CUDA 12.8、NCCL 2.27.5、PyTorch 2.9.1。XP 實作於 vLLM v0.15.1，約 6K 行；Ulysses-SP 改自 ArcticInference；baseline 用 vLLM v0.15.1 與 SGLang v0.5.9（p.9）。**只測單一 XP instance，沒有測全域 router**（測試床規模，p.9）。全部為稠密模型，**未測 MoE**（論文未載明 MoE）。

**模型**：Llama-3.1-8B、Qwen3-14B、Qwen3-32B（p.9）。

**Workload**（Table 3 p.9，prompt／output 的 P50/P95）：
- Mooncake-Toolagent：6,346／26,114；30／600（主實驗）。
- Mooncake-Synthetic：11,587／49,009；69／519。
- QwenA：1,046／8,809；375／1,032。

**Baseline 與調法**（p.10）：
- Chunked Prefill（vLLM）：TP4（8B、14B）、TP8（32B）；掃 token budget 取最佳。
- MuxWise（SGLang）：TP4／TP8；保留其 TBT-aware SM 分配（剛好夠 decode 達 TBT，其餘給 prefill）。
- DistServe（vLLM disaggregated，NCCL KV connector）：掃可行的 P/D GPU 分配，取最佳 1:1；TP2／TP2（8B、14B）、TP4／TP4（32B）。
- LoongServe：原實作，base TP1、最大 SP4（8B、14B）；base TP2、最大 SP4（32B）；更新 CUDA／NCCL／PyTorch 以匹配。
- 兩種排程設定：FCFS（MuxWise 關閉搶占）與「++」增強版（各 baseline 加 SRPT 式：剩餘 prefill 最少者優先）。MuxWise++ 勝過原版 MuxWise。

**主要數字**（皆 Mooncake-Toolagent、H100、95% SLO attainment）：

| 數字 | regime | 出處 |
|---|---|---|
| FCFS：7.9／6.0／4.1 req/s（Llama-8B／Qwen-14B／Qwen-32B）；比最強 baseline 高 1.33×／1.34×／1.62× | 4／4／8 GPU，FCFS | §8.2 p.10、Fig.12 上排 |
| 增強排程：9.2／7.9／5.6 req/s；高 1.26×／1.52×／1.44× | 同上，baseline 為「++」版 | §8.2 p.10–11、Fig.12 下排 |
| 增強排程比 ConfluxServe-FCFS 再高 1.16×／1.32×／1.37× | 排程器自身貢獻 | p.11 |
| Table 2：prefill 吞吐 req/s，TBT 50 ms：LoongServe 2.41／Chunked 4.17／MuxWise 4.38／XP 6.15；TBT 100 ms：5.17／5.92／5.43／8.27；XP 比最強高 1.40× | 4×H100、Qwen-14B、96 個駐留 decode，prefill 度 4，Mooncake-Toolagent | §3.3 p.4–5 |
| Fig.3c：16 個 decode、8K context，一個 iteration 約 20 ms；可共批約 1K／2.2K prefill token 滿足 50／100 ms TBT；compute 利用率 16%→75%／90% | Qwen3-14B、H100（單卡），chunked 共批 | p.3 |
| Synthetic：5.5 req/s，1.7×；QwenA：15.6 req/s，1.1× | Qwen-14B，增強排程 | §8.4 p.12、Fig.16 |
| TBT SLO 150 ms：8.3 req/s（1.4×）；50 ms：7.2 req/s（1.5×） | Qwen-14B | p.12、Fig.17 |

**估計器與開銷**（p.12）：MAPE 4.4%（Llama-8B）、4.8%（Qwen-14B）、4.1%（Qwen-32B）（Table 4，200 個隨機異質批次，prefill chunk 32～10K token、decode 批 1～128、context 1K～16K）。

## 5. Ablation、限制、是否需要多卡

### 5a. Ablation（§8.3 p.11，Qwen-14B，4 GPU，每 GPU 24 個 decode、各 8K context，100 ms TBT，注入 8K 或 32K prefill，量完成延遲，Fig.13）

逐步拿掉元件，延遲相對完整 XP：

| 配置 | 8K prefill | 32K prefill |
|---|---|---|
| w/o attention overlap | 1.07× | 1.11× |
| 再拿掉 phase-specific 平行度 | 1.13× | 1.16× |
| 再拿掉 P/D co-batching | 1.23× | 1.34× |

- 注意是**累進**（每列包含前列），不是各自獨立。論文未載明 co-batching 單獨拿掉的邊際值。
- attention 重疊（Fig.14a）：8K prefill、decode 從 8 增到 32／GPU；32 decode 時 attention 區間從序列化 36.5 ms 降到 28.0 ms（1.3×），補上「理想無爭用下限」差距的 58%；20 次重複 CV <3.5%。
- SP degree 選擇（Fig.14b）：1→2／4／8，32K prefill 完成延遲降 1.93×／4.17×／7.94×（24 decode×8K context、100 ms TBT）；作者稱近線性，因 All-to-All 被 decode attention 蓋掉。
- waterfill（Fig.15a）：一 rank 有 128 個 2K-context decode、另三 rank 為零，共跑 1K prefill；平均分配（even）讓共用線性層延遲 1.32×，attention 0.99×。
- decode placement（Fig.15b）：64 個 decode×8K context；moderately skewed [8,8,24,24] 的 attention 延遲 1.39×，severely skewed [0,0,32,32] 為 1.75×（線性層 1.03×／1.01×）。

### 5b. 限制與作者承認的弱點

論文**沒有獨立的 Limitations 段**。從原文能讀到的：
- 測試床只有單一 XP instance，沒測全域 routing（p.9，原文）。
- SP 度固定為 instance 最大值（p.6，原文設計選擇）；Ulysses 有 head 數上限，GQA 更緊（附錄 A p.16，原文）。
- 增益隨 prefill 負載縮小：QwenA（prompt 短）只有 1.1×（p.12，原文，作者的解釋是 prefill 工作少、互補空間小）。
- 並行 attention 會互相拖慢（α、β≥1；Fig.14a 只補回 58% 的差距）（原文）。
- **推論（我讀出來的，非作者承認）**：只測稠密模型與 H100/NVLink 節點內互連；消融只在一個模型（Qwen-14B）一個 TBT；prefill→decode 的 KV 搬運依賴節點內高頻寬互連；延遲模型是線性擬合，對 MoE、不同 GPU 的 L2 與功耗行為沒有涵蓋；沒有功耗或降頻的討論（論文未載明）。

### 5c. 是否需要多卡：**需要**

- XP 的本質是「prefill 跨 rank 做 SP、decode 駐留單一 rank」：沒有 ≥2 個 rank，就沒有「不同平行度」可言。所有實驗都是 4 或 8 GPU（p.9），消融的 SP degree 為 1/2/4/8（Fig.14b）。
- Table 2 與 Fig.14 的好處（prefill 近線性加速、decode 不被拖進高 SP 度）**全部來自跨卡**。**推論**：1 張 H200 上，SP 度只能是 1，XP 退化為「線性層 co-batch＋兩條 stream 的 attention」。
- **單卡上還剩下什麼（推論，逐項）**：
  1. 線性層 P/D co-batch＝chunked prefill / mixed batch，早已存在，不是新東西。
  2. waterfill 的「TBT-safe prefill budget＋二分搜尋＋延遲模型」：單卡退化成「給定 decode 批，找最大 prefill chunk 使 iteration 時間 ≤ 目標」，即 SLO 驅動的 chunk size 控制。**這個想法可搬**，且我們的 PD-M1 曲線就是它需要的 f_GEMM。
  3. attention 重疊（GreenContext 分 SM、decode 拿「達 90% 峰值 HBM 頻寬所需最少 SM」）：單卡可做，但我們的 PD-M3 顯示一般 stream 幾乎沒有重疊收益（見 6）。
  4. piecewise CUDA graph（線性層進 graph、attention eager）：單卡可做。
  5. Moore–Hodgson TTFT admission：單卡可做，與卡數無關。
  6. 不可搬：Ulysses-SP、All-to-All、KV head-shard 轉 decode-local、dual-mode decode placement、跨 rank waterfill（單卡只有一個 rank）。

## 6. 與我們的關係（ARCH_PLAN A0～A5、PD-M1～M4）

### 6a. 對照表

| ARCH_PLAN 項目 | 論文怎麼說（原文） | 對我們的意義（推論） |
|---|---|---|
| A1 單卡 ConfluxServe 型（線性層混批＋P／D attention 兩 stream 並行） | 論文自己的 attention 重疊靠 **GreenContext** 切 SM，不是靠 stream priority（p.7）；Fig.14a 在 8～32 decode／GPU 下只有 1.3×（序列化 36.5 → 28.0 ms） | 與 PD-M3 一致：一般 stream＋priority 幾乎沒有重疊（span ≈ D＋P）。論文給出的是**GreenContext 變體**，而我們沒量過。A1 的 green context 版值得量，且論文給了設計規則（decode SM 數＝達 90% 峰值頻寬的最少數）。 |
| A2 decode 主導錯層混合；前提「混批次有免費 prefill token」 | 論文不談「免費」，談的是**TBT-safe budget**＝TBT SLO 之下的餘裕。Fig.3c：16 個 decode×8K，iteration 約 20 ms，50 ms SLO 下可共批約 1K token | **不矛盾，是基準不同**。我們的 PD-M1 判準是「step 時間增加 <5%」，論文是「不超過 SLO」（20 ms 對 50 ms 有 30 ms 餘裕）。換成我們的數字：Qwen3-30B bs=64 加 2048 token 是 +180%（PD-M1），但若 decode SLO 本身寬鬆，仍可吃下一部分。**A2 的「免費」前提仍不成立，但「SLO 內可塞多少」是另一個、更接近論文的問題，我們沒用這個基準量過。** |
| A2 的需求量 | 論文 workload 的 prompt P50 達 6K～12K，卻靠 4～8 卡 SP 把 prefill 分攤（p.5 Table 2、p.9 Table 3） | 我們的 S12 需求 41k tok/s 單卡根本吃不下（PD-M1 結論）。論文把 prefill 負載攤到多卡，這是單卡沒有的槓桿。 |
| A3 依負載在混合與完全分開間切換 | 論文沒有切換：XP instance 固定用最大 SP 度（p.6）。相關工作提 Shift Parallelism、Seesaw 是「隨時間」切平行度（p.12） | A3 不是論文的內容，論文也沒否定它。 |
| A4 DSM 共用權重 tile（預期 +9～16%，來自 ConfluxServe 消融） | 論文消融的是「co-batching」的整體貢獻：累進後 1.23×（8K）／1.34×（32K）（Fig.13），並非單獨的「共用權重 tile」 | **推論，需要主 session 確認**：我無法把 ARCH_PLAN 的「+9～16%」對回這篇論文的某個數字（最接近的是 1.07×～1.34× 的累進區間）。論文的 co-batching 收益來自跨**多卡 SP** 後線性層仍共用；單卡 DSM 的上限不能直接引這個數字。 |
| A5(a) TMA multicast 降 prefill HBM 流量（PD-M4：約 4%） | 論文附錄 B 指出稠密線性層靠「共用權重」提高算術強度；沒有量 prefill 的實際 HBM 讀入倍數 | 與 PD-M4 不衝突：論文是算術強度的漸近分析（Table 7），我們是實測讀入倍數 1.02～1.16×。 |
| PD-M2（prefill attention 佔比隨 context 上升） | 附錄 B：prefill attention 算術強度隨 B 不變；decode 同；Table 3 顯示 workload 的 prompt 很長 | 一致：長 context 時 attention 是大宗，也是論文拆開 attention 路徑的理由。 |
| PD-M3（stream 並行幾乎無收益、persistent FA3 不讓位） | 論文用 GreenContext 避免「SM 爭用」，並指 concurrent kernel 會引入 SM contention（p.7） | 與我們推測的原因同向（原文只說會爭用，沒指 FA3 persistent）；論文**間接支持** green context 是必要手段。 |

### 6b. 哪些可以搬到單卡同卡 PD（推論）

1. **SLO 驅動的 chunk 預算控制**（waterfill 的單卡退化版）：用 PD-M1 的曲線當 f_GEMM，依 decode 批與 context 預測 iteration 時間，二分搜尋最大 chunk。我們的 ARCH_PLAN A0 掃固定 chunk 512～8k，論文做法是動態。這是目前最具體可搬的一項。
2. **GreenContext 切 SM、decode 只拿達 90% 峰值 HBM 頻寬的最少 SM**：可併入 A1 變體實驗。注意我們 S11 已量到 decode 釘 64 SM 慢 +29%（H200 量測頁），與論文「最少 SM」規則的 SM 數需重新標定。
3. **逐 token deadline 指標**：加報 95% 版本，便於與此論文及後續文獻對照（不動 v1 主指標）。
4. **piecewise CUDA graph**（線性層 graph、attention eager）：與我們 SGLang 的 graph 設計相容，值得評估對 PD-M1 中「eager 比 graph 慢 1.16～1.29×」的影響。
5. **Moore–Hodgson admission**：低成本，與是否多卡無關。

### 6c. 不能搬、或與我們結論的關係

- XP 的核心收益（prefill 近線性 scale、decode 不縮平行度）**單卡沒有**。
- 論文結果在 H100×4/8、稠密模型；我們在 H200×1、Qwen3-30B-A3B（MoE）與 8B。**不能把 1.26–1.62× 外推到我們**。
- **有沒有矛盾**：沒有直接矛盾。最容易誤讀的是 Fig.3c「16 decode 可共批約 1K token」對上我們 PD-M1「免費 token <16」——前者是 SLO 餘裕下的共批量（50 ms 對 20 ms），後者是 +5% 步時間內的量；兩個問題不同。另外論文的 14B 是稠密、單卡上 compute 利用率從 16% 到 75%，我們的 MoE 步時間有 41%～63% 是 MoE（PD-M1），情況不同。
- 論文把 attention 重疊的收益寫成 1.07～1.11×，是它整套設計裡最小的一塊；這與我們「A1 的 attention 並行空間小」的判斷一致（推論）。

## 7. 相關工作中、我們文獻頁沒列的同卡 PD／混合批次論文（全部「未讀」）

已比對我們的文獻頁與 wiki，以下不見於其中（MuxWise、Bullet、POD-Attention、NanoFlow、DuetServe、Nexus、semi-PD 我們已有）。出處為本論文參考文獻（p.13–15）：

- WindServe：Efficient Prefill-Disaggregated LLM Serving with Stream-based Dynamic Scheduling，ISCA 2025（未讀）。
- Libra：Flexible Request Partitioning and Scheduling for Serving Unbalanced and Dynamic LLM Workloads，NSDI 2026（未讀）。
- Prefill-Decode Aggregation or Disaggregation? Unifying Both for Goodput-Optimized LLM Serving，SC 2026（Chao Wang 等；arXiv 編號論文未載明）（未讀）。
- Tetris：Efficient Long-context LLM Serving with Chunkwise Sequence Parallelism，ISCA 2026（未讀）。
- Shift Parallelism：Low-Latency, High-Throughput LLM Inference for Dynamic Workloads，ASPLOS 2026，作者含 Hidayetoglu 等，arXiv 編號論文未載明（未讀）。
- Seesaw：High-throughput LLM Inference via Model Re-sharding，MLSys 2025，arXiv 2503.06433（未讀）。
- Efficient LLM Serving on Commodity GPU Clusters with Data-Rate-Cross-Instance Orchestration（Du 等），OSDI 2026，arXiv 2504.18154（未讀）。
- DeepSpeed-FastGen（Holmes 等），arXiv 2401.08671（未讀；chunked／SplitFuse 路線）。
- Cascade：SLO-aware latency budget 排程，arXiv 2608.06557（未讀）。
- QoServe：Breaking the Silos of LLM Inference Serving，ASPLOS 2026，arXiv 2503.22562（未讀）。
- JITServe：SLO-aware LLM Serving with Imprecise Request Information，NSDI 2026（未讀）。
- Splitwise（Patel 等，ISCA 2024，p.14 ref.33）。我們 wiki index 有提及，但文獻頁是否收錄未確認（未讀）。
- 非同卡但 operator 層級異質：Helix Parallelism（arXiv 2507.07120）、Hetis（SC 2025 相關，arXiv 2509.08309）（未讀）。

## 8. 我不確定的地方

- Fig.12、16、17 各點的數值我只引內文明寫的；曲線上其他點未讀。
- ARCH_PLAN A4 的「+9～16%」來源對不回本論文（見 6a）。
- 論文是否使用 Poisson 到達：只寫「等比例縮放 trace 的到達時間」（p.9），未明說。
- 論文沒寫 GreenContext 的實際 SM 分配數值，也沒寫 vLLM 之外的工程成本。
