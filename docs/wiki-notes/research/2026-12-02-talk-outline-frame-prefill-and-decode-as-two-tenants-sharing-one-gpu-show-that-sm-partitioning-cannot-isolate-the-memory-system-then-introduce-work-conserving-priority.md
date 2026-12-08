---
id: 2026-12-02-talk-outline-frame-prefill-and-decode-as-two-tenants-sharing-one-gpu-show-that-sm-partitioning-cannot-isolate-the-memory-system-then-introduce-work-conserving-priority
problem: vm-final-per-sm-dvfs
kind: research
updated: 2026-12-03
confidence: medium
confidence_note: "這是 10 分鐘期末報告的架構草案（TODO 頁 T1），主 session 2026-12-02 應使用者要求設計，給組內討論。數字全部引用本題既有 result 頁，沒有新量測。MIG 隔離記憶體系統那一句還沒對 NVIDIA 原文核對，上投影片前要查。"
---

# 報告架構草案：先把 prefill／decode 講成同一張 GPU 上的兩個租戶，再說明切 SM 隔離不了記憶體系統，最後帶出我們的優先權排程

> 對應 [[2026-12-01-team-todo-freeze-experiments-by-12-15-slides-before-12-22-video-and-git-by-12-24]] 的 T1。分工和誰上台由組內決定。

## 0. 限制與評分（eeclass，見題目 README「期末專題規定」）

- **報告只有 10 分鐘**，排在 12/22 的 Accelerators 場。
- 評分：報告 50%（清晰度、**時間**、動機、創意），實作 50%（完整性、難度、說明、**AI 使用**）。
- 聽眾是修虛擬化的同學，懂資源共享、隔離、排程，**不一定懂 LLM 推論**。所以 LLM 的部分要從頭教，虛擬化的部分可以直接用他們熟悉的詞。

## 1. 主軸（整場只講這一句）

**一張 GPU 上同時跑 prefill 和 decode，本質上就是兩個租戶共用一台機器的虛擬化問題。**
現有做法分成三類：時間分享、空間切分、優先權排程。我們量到切 SM 擋不住記憶體系統的干擾，所以改成整卡共用、decode 優先，再把 prefill 錄成 CUDA graph，拿掉 CPU 送 kernel 的瓶頸。
結果：尾延遲類 SLO 四種負載全勝；吞吐類 SLO 輸給最強 baseline。總容量和能耗幾乎一樣，差別在「干擾由誰承擔」。

這條主軸也接得上專題的來歷：一開始做 per-SM DVFS（功耗隔離），得到「份額＋可借用」最平衡；後來做 SM 分配，又得到同一個結論：**有保證、但閒置資源可以借用（work-conserving）的共享方式，比硬切分好**。

## 2. 投影片（11 張，括號內是建議時間）

| # | 標題（就是那一頁要講的一句話） | 內容與圖 | 出處 |
|--|--|--|--|
| 1 | 一張 GPU、兩個租戶：用虛擬化的眼光看 LLM 推論（0:20） | 題目、組別、主軸那一句 | — |
| 2 | LLM 推論分兩個階段，需要的資源相反（1:00） | **教學頁**。prefill 一次讀完整段 prompt，是算力綁；decode 一次產生一個 token，是記憶體頻寬綁。指標：TTFT（第一個 token 多久出來）、TPOT／TBT（之後每個 token 間隔）。一張示意圖 | 一般知識；SLO 定義見 [[2026-11-23-same-gpu-pd-scoreboard-v1-is-frozen-and-the-architecture-plan-runs-a0-to-a5-with-dsm-and-tma-last]] |
| 3 | 兩個租戶擠同一張卡，decode 會被 prefill 卡住（0:50） | **問題頁**。時間軸圖：長 prompt 進來時 decode 停住，TBT 出現尖峰，對應虛擬化裡的 noisy neighbor | 可用 mini demo 的 TBT 圖 |
| 4 | 現有做法就是三種經典的資源共享方式（1:30） | **教學核心頁**，用一張對照表（見第 3 節）：時間分享＝chunked prefill＋mixed batch；空間切分＝MPS／green context 切 SM（MuxWise）或跨卡分離；優先權排程＝我們。每格寫優缺點 | [[2026-11-23-same-gpu-pd-papers-split-into-three-slo-camps-and-none-models-l2-power-or-tunes-chunked-prefill-per-slo]] |
| 5 | 切開 SM 不等於隔離：記憶體頻寬、L2、功耗、時脈都還是共用的（1:00） | **我們自己量到的隔離通道**：MPS 50/50 切 SM、鄰居跑 GEMM，SGLang 那一邊 E2E 慢 90%（整卡撞 700 W 功耗上限、時脈下降）；切 SM 擋不住 HBM 頻寬干擾（MP2／S13 記為 +59～112%，這個百分比的定義上投影片前回 repo 確認）；SM 分開的 pdspread40，prefill 仍被拉長 ×1.23～1.32。類比 CPU：釘核心也擋不住共用的 LLC 和記憶體頻寬 | [[2026-11-23-sm-partitioning-does-not-isolate-power-and-a-shared-plus-borrowable-power-share-is-the-most-balanced-semantics-on-one-h200]] §1；[[2026-12-01-on-one-h200-colocate-mixed-chunk-with-eagle3-wins-throughput-slos-while-same-gpu-pd-wins-every-tail-latency-slo-and-the-gap-is-latency-allocation-not-capacity]] §2 |
| 6 | 所以我們不切：整卡共用、decode 優先（1:00） | 架構圖：同一個 process、兩條 stream，decode 高優先權，prefill 用剩下的空檔（work-conserving）。兩條迴圈解耦（舊的 lockstep 迴圈讓 ITL p99 約 73 ms，解耦後 19 ms） | 上一列的頁 §1 表「主機端排程」列 |
| 7 | 控制面的開銷：eager prefill 有三分之二時間 GPU 在等 CPU（1:00） | **E7 的 nsys 圖**：一次 2048-token prefill，eager 90 ms 裡只有 30 ms 在算；錄成 CUDA graph 後 30 ms，空檔 10%。類比 VM exit：每次 launch 都是一次控制面往返，graph 把它們合成一次。再帶 E8 一句：dense 8B 長 prompt 只省 2.7 ms，MoE 省約 50 ms，這是 MuxWise 論文沒錄 graph、而我們要錄的原因 | [[2026-12-01-same-job-rerun-confirms-muxwise-loses-all-four-workloads-the-at-99-percent-pd-wins-in-c-and-d-were-grid-and-threshold-artifacts-and-eager-prefill-leaves-the-moe-gpu-idle-two-thirds-of-the-time]] §4、§5；[[2026-12-01-prefill-cuda-graph-is-common-and-muxwise-explicitly-dismissed-it-so-only-the-concurrent-two-graph-path-and-eagle3-on-same-gpu-pd-are-unseen-while-the-three-traps-and-the-baseline-critique-are-already-documented]] |
| 8 | 結果：尾延遲四種負載全勝，吞吐輸給最強 baseline（1:20） | **一張圖兩個面板**：左邊吞吐類 SLO（v1@90%），右邊尾延遲類（joint、Sarathi P99 TBT）。主動說：事先凍結的主指標上我們在 (a)(b)(d) 輸，colocate＋EAGLE3 贏 19～23%；我們贏的是事先登記的副指標，joint +48～95%、Sarathi +39～84%。MuxWise 公開版同 job 重跑，四種負載都最差（−18～−69%） | colocate 頁 §1；E3 頁 §2 |
| 9 | 容量一樣，差在干擾由誰承擔（0:40） | 過載吞吐差 −3.2%～+0.5%、每 request 能耗差 1～5%；PD 讓 prefill 慢 ×1.65～2.0 來換 decode 穩定，colocate 剛好相反。**這是排程策略的選擇，不是誰比較快**。依 SLO 選 | colocate 頁 §2 |
| 10 | 換一台機器也一樣：AMD APU 上 decode 偷走共用 DRAM 頻寬（0:30） | mini（llama.cpp 移植）：decode 重的負載贏，prefill 重的輸一半，原因是 CPU／GPU 共用 DRAM，又是記憶體系統隔離不了。V100 階段 2 有結果的話放一行 | [[2026-12-01-ported-to-llama-cpp-on-an-amd-apu-same-gpu-pd-wins-decode-heavy-and-p99-tbt-but-loses-prefill-heavy-goodput-by-half-because-decode-steals-shared-dram-bandwidth]] |
| 11 | 我們學到的事＋AI 怎麼用（0:30） | 三點：①同卡分離是虛擬化的共享與隔離問題；②切 SM 隔離不了記憶體系統，work-conserving 優先權在 H200 上比硬切好；③控制面（CPU 送 kernel）的開銷在 MoE 上不能忽略。AI 使用一行帶過，細節放 Git README（評分要「說明」，不一定要佔報告時間） | — |

合計約 9:40，留 20 秒緩衝。**教學（2～4 頁）約 3:20，我們的東西（5～10 頁）約 5:30。**

## 3. 第 4 頁的對照表（教學核心）

| 共享方式 | 虛擬化裡的例子 | LLM 推論裡的做法 | 好處 | 代價 |
|--|--|--|--|--|
| 時間分享 | CPU 時間片排程、vGPU time-slicing | chunked prefill＋mixed batch（Sarathi-Serve；SGLang 要開 `--enable-mixed-chunk`，見下方更正）：每一步把一段 prefill 和所有 decode 合成一批 | 簡單、吞吐高 | decode 每步都要等那段 prefill 算完，TBT 隨 chunk 大小上升。chunk 大小就是時間片長度 |
| 空間切分 | CPU pinning、MIG、MPS 限制 SM 比例、green context | 同卡切 SM（MuxWise、我們的 pdspread40）；或乾脆分到不同卡（DistServe、Splitwise，要搬 KV cache） | 算力有保證 | SM 切開後記憶體系統仍共用（第 5 頁）；硬切會浪費閒置資源（non-work-conserving） |
| 優先權排程 | 即時優先權、CPU shares＋可借用 | 我們的 `pd_prio_go`：整卡共用，decode 高優先權 stream | 不浪費資源（work-conserving），decode 受保護 | prefill 變慢，TTFT 吃虧 |

> [!note] 2026-12-03 更正：原本這格寫「SGLang／vLLM 預設」，SGLang 這半句是錯的。SGLang 預設**不混批**：`enable_mixed_chunk` 預設 False；排程器 `get_next_batch_to_run` 有 prefill batch 就只跑 prefill，沒有才跑 decode（查的是本機一份 SGLang 原始碼，版本號未確認）。所以 SGLang 預設其實是「輪流」：讀 prompt 那一步，decode 整步停住；開 `--enable-mixed-chunk` 才是「一起算」，也就是我們的 Baseline mixed4096。隊上量測（`pd/A0_text.md` 同節點總比較）稱 chunk8192 為「SGLang 預設」，mixed4096 的 tight 90% goodput 比它高 10～19%；(a) 13 req/s 時 P99 TBT chunk8192 101 ms、mixed4096 53 ms。vLLM 的預設這次沒查。

- MIG 會不會把記憶體系統也切開，**上投影片前要對 NVIDIA MIG User Guide 原文**。印象中 MIG 連 L2 和記憶體控制器都分開，但這一句這次沒查。我們沒有測 MIG，若被問到可以說：MIG 的切法是靜態的，權重要每個分區各放一份。這點也要查證後才能講。
- 第 4 頁的論文名稱與分類取自 11-23 的文獻頁，引用時照那頁寫的版本。

## 4. 講的時候要注意

1. **時間是評分項目**。教學部分最容易超時，2～4 頁合計不要超過 3:30。正式報告前至少計時預演兩次（TODO T7）。
2. **主指標輸了要自己先講**（第 8 頁），不要等被問。框架是「容量相同，排程策略決定干擾由誰承擔」，這比硬說我們贏更有說服力。
3. **不要說 MuxWise 輸是因為切 SM**。它同時有 eager prefill 和 lockstep 迴圈兩個問題，原因混在一起。切 SM 擋不住干擾的證據要用 MPS 實驗和 pdspread40，不用 MuxWise。
4. **不要引用 FINAL v3 主表 @99% 的 (c)+44%、(d)+317%**，E3 重跑沒有重現。
5. **不要說「首創」**。prefill graph 本身是常見技術。我們的切入點是 MuxWise 論文明確判斷不需要錄 graph，而這個判斷在 MoE 上不成立（D3 查證頁）。
6. 一張圖只講一件事。圖的規則照 `graphing` skill（簡報模式）。

## 5. 備用投影片（被問到才翻）

- SCOREBOARD v1 的定義，以及事先凍結的經過（證明不是事後挑指標）。
- 四種負載的完整表，E3 同 job 重跑表。
- 兩條 CUDA graph 同時跑的 3 個陷阱與修法（展示實作難度）。
- 門檻效應：整點判定的家族為什麼倍數會誇大。
- 老師 11-23 的問題「調 SM 就好，為什麼要調頻」：數據顯示 serving 時功耗不是瓶頸，模擬器三輪閘門都沒過，所以轉做卡內分離（[[2026-11-23-the-per-sm-dvfs-simulator-failed-all-three-preregistered-gates-and-its-exploratory-step-4-shows-independent-clocks-gain-a-median-of-zero-over-shared-clock-dvfs]]）。
- E8：dense 8B 上 graph 的效益與 TTFT 表。

## 6. 要組內決定的事

1. 投影片用中文還是英文。
2. 誰講哪一段：建議教學（2～4 頁）和我們的東西（5～10 頁）各一人，比較好控制時間。
3. V100 階段 2 能不能在 12/15 前出結果；沒有就只放 H200 和 mini。
4. 第 1 頁要不要提專題的來歷（per-SM DVFS → 卡內分離）。建議只在第 5 頁說一句「我們一開始做功耗隔離，所以先量了切 SM 之後還有哪些東西是共用的」，其餘放備用投影片。
5. demo 影片（≤5 分鐘）和報告分開。建議拍 mini 上兩個 server 並排跑同一負載，畫面顯示 TBT 尖峰（TODO D5）。

## 7. 重點該放哪裡（2026-12-02 補，依同場其他組的題目與評分項目）

### 同場（Accelerators，組 27–35）其他組在做什麼

從組別表讀出（只列題目，不列人名）：
- **LLM serving**：27 重現 Prism（OSDI'26，多個 LLM 共用消費級 GPU 的記憶體 ballooning）；31 異質 GPU 叢集上的 SLO 感知 LLM 推論排程。27 排在我們前面，聽眾可能剛聽過 LLM serving 的基本概念。
- **GPU 共享**：29 Orion（EuroSys'24，干擾感知的細粒度 GPU 共享）；32 多使用者 3DGS 比較 time-slicing 與 MPS；33 Kubernetes 上用 eBPF 觀察 time-slicing 與 MPS。
- 其他：30 GPU 主動發起的延伸記憶體；34 Jetson 上的 GPU checkpoint；35 TPU systolic array 模擬器。
- 組別表上我們的題目仍是舊的「模擬可依不同 SM 調電壓的 GPU」，第 1 頁要用一句話交代改題（老師 11-23 建議）。

### 建議：重點放在「隔離」，不要放在「比 SOTA 快」

1. **這是虛擬化課**。共享、隔離、排程是核心概念，聽眾和老師都熟。
2. **同場只有我們量了 MPS 切開之後還剩哪些干擾通道**：功耗上限拉低全晶片時脈、同 GPC 的 tensor 時脈耦合、HBM 頻寬、溫度。29、32、33 都在比較共享機制，我們的差異是「切開以後還隔離不了什麼」，以及在一個 LLM server 內部怎麼排兩個租戶。
3. **我們的吞吐輸、尾延遲贏**。用隔離的角度講，這是「干擾由誰承擔」的取捨，誠實又完整。用「誰比較快」的角度講，主指標輸了很難收尾。
4. **實作分數（50%）靠難度與完整性**：SGLang overlay、兩條 CUDA graph 同時跑的 3 個陷阱、三個平台（H200、AMD APU、V100）。這些在報告裡只佔一頁，主要放 Git README、demo 影片和備用投影片。
5. **AI 使用是明列的評分項目**，成本低、一定要拿：寫清楚哪些是 AI 寫或跑的、人怎麼驗證（例如 E3 的 SU 用 sacct 重算、結果抽查原始檔）。

### 一定會被問、要先準備的

- **「跟 Orion 有什麼不同？」**（29 組同場會講 Orion，而且組號在我們後面）。Orion 攔截多個 client 的 kernel launch，以運算子為單位排程，一個高優先權 client、其他是 best-effort，依離線 profile 的運算／記憶體需求決定送不送。隊上 repo README 早期文獻節已記「按類別決定送不送已有」。我們的差異：在同一個 serving engine 裡、兩個 phase 共用權重與 KV cache、prefill 錄 CUDA graph 後無法逐 kernel 攔截、目標是 TTFT／TBT 的 SLO。**這段要在報告前讀 Orion 原文確認**，現在只讀過摘要與檢索結果。
- 「time-slicing 和 MPS 哪個好？」：用第 5 頁的量測回答，MPS 切 SM 擋不住記憶體系統和功耗。
- 「為什麼不用 MIG？」：見第 3 節，查證後再答。
- 老師 11-23 的問題「調 SM 就好，為什麼要調頻」：見備用投影片。

### 剩下三週的時間怎麼花

- **不再加新實驗**，只等 V100 階段 2（E2）收尾。E4、E5 不做，報告時列為未來工作。
- 依投資報酬排序：投影片與 5～6 張圖 → Git 公開交件版（現有 repo 220 MB、17,385 檔，含計畫代碼、節點名和機器帳號字串，清理工作量大，要早開始）→ demo 影片 → AI 使用說明 → 計時預演兩次。
