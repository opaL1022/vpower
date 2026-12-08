---
id: 2026-12-01-team-todo-freeze-experiments-by-12-15-slides-before-12-22-video-and-git-by-12-24
problem: vm-final-per-sm-dvfs
kind: research
updated: 2026-12-01
confidence: medium（期限與評分取自 eeclass 作業「期末專題」12-01 讀取；工作量是主 session 的估計；實驗狀態取自 vPower repo 12-01 的 commit 與 art／mini 唯讀查看）
---

# 期末專題 TODO：實驗 12/15 前收尾，投影片 12/22 報告前交，影片與 Git 12/24 前交

> 2026-12-01 主 session 應使用者要求整理，給隊友討論、分工用。「負責」欄刻意留空，由組內討論後填。
> 名詞：**不分離**＝SGLang `mixed4096`（chunked prefill＋mixed chunk）；**卡內分離**＝我們的 `pd_prio_go`（同一張 GPU、同一個 process，prefill 與 decode 兩條迴圈同時跑，不切 SM，decode 高優先權）。負載 (a) 2048/256、(b) 512/512、(c) 8192/256、(d) 80% 512＋20% 8192。
> 結果與機制見 [[vm-final-per-sm-dvfs]] 的文件表；本頁只列待辦。

## 0. 硬期限（eeclass「期末專題」，佔總成績 30%，不收遲交）

| 日期 | 事項 |
|--|--|
| 12/22（二） | 報告，Accelerators 場第 28 組，10 分鐘。**投影片要在報告前上傳** |
| 12/24 | demo 影片（≤5 分鐘）、Git 連結上傳 |

評分：報告 50%（清晰度、時間、動機、創意）；實作 50%（完整性、難度、說明、**AI 使用**——鼓勵用 AI，但要說明怎麼用）。

建議的內部期限（主 session 建議，待組內確認）：
- **12/15 實驗凍結**，之後只整理、不開新實驗。
- 12/18 投影片初稿＋影片腳本；12/20 預演；12/21 上傳投影片。

## 1. 要先一起決定的事（討論會議的議程）

| # | 問題 | 選項／主 session 建議 |
|--|--|--|
| D1 | 報告主線怎麼講 | 建議：「卡內分離在什麼情況下贏、為什麼」。看吞吐 → 不分離贏（(c) 長 prompt 例外）；看 TBT 尾巴／有期限的 SLO → 卡內分離四種負載全贏；原因是 decode 搶 SM 與 HBM 頻寬，不是功耗（同時回答老師「調頻優勢在哪」）。**不要**講成「我們比較好」，主指標（事先凍結的 goodput）我們輸 |
| D2 | 換題過程講多少 | 建議一頁帶過：分 SM 調頻模擬（中位數增益 0）→ 老師建議 → 卡內分離 |
| D3 | 創新點押哪幾個 | **12-01 晚查證完成**，詳見 [[2026-12-01-prefill-cuda-graph-is-common-and-muxwise-explicitly-dismissed-it-so-only-the-concurrent-two-graph-path-and-eagle3-on-same-gpu-pd-are-unseen-while-the-three-traps-and-the-baseline-critique-are-already-documented]]。主 session 另外抽查了 MuxWise v3 §3.2.2 原文、SGLang 與 vLLM 原始碼。一律不說「首創」，最多說「在我們查到的範圍內未見」並列出範圍。① **在卡內分離的並行路徑上把 prefill 錄成 graph**（新穎度：中）。prefill graph 本身不新：SGLang 從 v0.5.4 才有 `piecewise_cuda_graph_runner.py`（v0.5.3rc0 沒有），vLLM v0.10.2 預設最多錄到 512 token。MuxWise 論文 §3.2.2 考慮過 piecewise prefill graph，但沒有採用，理由是 prefill kernel 比啟動開銷長（Llama-70B、8×A100 上約 10 ms）。**報告切入點**：這個前提在 MoE（Qwen3-30B-A3B）＋H200 上不成立。eager prefill 每次約 80 ms CPU；錄成 graph 後 solo TTFT 從 96.5 ms 降到 44.7 ms。② **卡內分離＋EAGLE3**（新穎度：中）。SGLang 有兩個已關閉、未合併的 pdmux＋spec PR（#42414、#42514），draft 走 eager，也沒做 GPU 驗證。FASER 是 draft 和 target 各分一個 green context，不是 P／D 分離。要誠實講：(a)(b) 的吞吐仍然輸 colocate＋EAGLE3。③ **三個並行陷阱不要當創新點**。(a) 是 CUDA 文件記載的行為：graph 用哪個 context，在 capture 時就決定了。(b) PyTorch 文件明說共用 pool 的 graph 不可以並行重播。這兩項改講成「工程上必須處理的已知限制」；(c) logits buffer 被覆蓋可以當小發現。④ **baseline／SLO 選法**：一般論點已有人寫過（Agrawal 等 arXiv 2507.09019；TaiChi arXiv 2508.01989）。我們能講的是「在同卡 PD 上量化出來」：對 chunk8192 比和對 mixed4096 比，差 8–19 個百分點（REPORT §10）。「論文的倍數來自這點」是推論，措辭要限縮。 |
| ~~D3~~ | （12-01 下午版，已被上一列取代） | **12-01 更正：以下四點都還沒做完新穎性查證，不能在報告裡說「沒人做過」。** ① ~~prefill 錄成 CUDA graph（三個公開實作都沒做）~~ → prefill CUDA graph 本身**不是新的**：SGLang 0.5.19 有逐 phase 的 prefill graph（`server_args.py:1854–1892`，`full`／`breakable`／`tc_piecewise`），vLLM 預設 `FULL_AND_PIECEWISE` 也錄 prefill 與 mixed batch（`vllm/config/compilation.py:758–774`）。MuxWise **論文**用的 SGLang 0.4.10.post2 的 `server_args.py` 找不到 prefill graph 選項；但 MuxWise **公開 fork** 的基底是 0.5.3rc0（`pd/PORT_SPEC.md`），那一版有沒有 prefill graph 待查。可能還站得住的窄版本：「在卡內分離、兩個 graph 同時重播的路徑上把 prefill graph 做起來」（solo TTFT 96.5→44.7 ms）——**待查** Nexus、DuetServe、ConfluxServe、NanoFlow 等其他同卡系統。② 卡內分離＋EAGLE3 並用（公開 pdmux 會當掉；最接近的前例 FASER，待查）③ 兩個 graph 並行時的 3 個陷阱（待查 CUDA 文件與 issue 是否已記載）④ 「論文的大倍數來自 baseline／SLO 選法」（待查是否已有人指出） |
| D4 | Git 交什麼 | (a) 私有 repo 開權限給助教；(b) 另整理公開交件版。現有 repo 220 MB、17,385 檔，大量 job 原始輸出，且含計畫代碼、節點名、機器帳號字串，頂層 README 沒有重現步驟 → 建議 (b) |
| D5 | demo 影片拍什麼 | 建議：mini 上 pdserver 與 llama-server 並排跑同一負載，畫面顯示 TBT 尖峰差異；H200 結果用圖表帶過 |
| D6 | 哪些補實驗要做 | 見第 3 節。12-01 晚 E3、E7、E8 已用 nano4 跑完（713.9 SU）；還沒做的是 E4、E5（都是選做），要組內決定 |
| D7 | 分工與誰上台 | 見第 2、3 節「負責」欄 |

## 2. 交付物

| # | 工作 | 產出 | 依賴 | 估計工作量 | 負責 |
|--|--|--|--|--|--|
| T1 | 報告大綱（10 分鐘） | 頁數與每頁一句話 | D1–D3 | 半天（12-02 草案：[[2026-12-02-talk-outline-frame-prefill-and-decode-as-two-tenants-sharing-one-gpu-show-that-sm-partitioning-cannot-isolate-the-memory-system-then-introduce-work-conserving-priority]]，待組內討論） | |
| T2 | 投影片 | 投影片檔，報告前上傳 eeclass | T1、實驗凍結 | 2–3 天（12-02：v1 投影片規格已寫好（要交給 Claude Design），含 11 頁內容、HPCAI 版型、圖表資料；本機私有檔，未進 repo） | |
| T3 | 圖表 | 四負載×四臂表、Pareto 圖（TTFT 對 P99 TBT）、MuxWise 對比、prefill 被拉長的來源、三平台對照 | 實驗凍結 | 1–2 天 | |
| T4 | demo 影片（≤5 分鐘） | 影片檔，12/24 前上傳 | D5；mini 可用 | 1 天（腳本＋錄製＋剪輯） | |
| T5 | Git 交件版 | repo 連結，12/24 前上傳 | D4 | 1–2 天：挑檔、去敏感字串、寫「安裝與重現」README、附關鍵結果 | |
| T6 | AI 使用說明 | 一頁文件＋投影片 1 頁 | 無（可現在開始） | 半天：怎麼派代理、「先登記規則再看數據」（SCOREBOARD 凍結、PD_PARAMS sha256）、人工審查與更正紀錄（例：70 倍更正、功耗結論更正） | |
| T7 | 預演與時間控制 | 至少一次完整計時預演 | T2 | 半天 | |

## 3. 實驗收尾（12/15 前）

| # | 工作 | 平台／成本 | 狀態（12-01） | 為什麼要做 | 負責 |
|--|--|--|--|--|--|
| E1 | mini：卡內分離「不壓實 id」消融第二次重複 | mini，不用 SU，1–2 小時 | ✅ 12-01 完成：rep1 0.659（+19.1%）、rep2 0.671（+21.3%），對 baseline 0.553（11-30 兩次都是這個值）。兩次相差 0.012 req/s（約 1.8%），差異主要來自接近飽和的 0.8 點。0.65 點兩次達標率都 ≥0.9，所以下界是 +17.5%。同日漂移對照：baseline 在 0.65 的達標率今天 0.758，11-30 是 0.742，吞吐與 P99 TBT 幾乎相同，看不到漂移。**報告寫「約 +17.5%～+21%」，不寫單一值** | (b) 的 +47% 裡約 28 個百分點來自 id 壓實；兩邊都不壓實的 +19.1% 只有一次重複，補完才能當正式數字 | |
| E2 | V100（art）階段 2：第二輪＋計分＋寫入 README | art，不用 SU | **進行中**（另一個 session；第二輪約完成 65%） | 第三個平台，能講「哪些結論跨平台成立」 | |
| E3 | MuxWise 公開版與最終版卡內分離同 job 重跑 | nano4，E3＋E7＋E8 合計 713.9 SU（sacct 重算） | ✅ 12-01 完成，沒有翻案：v1@90% 相對同 job mixed4096，MuxWise (a) −33.7%、(b) −69.0%、(c) −18.0%、(d) −58.9%；pd_prio_go −15.5%、−14.4%、+2.8%、−9.9%。**額外發現**：FINAL v3 主表 @99% 的 (c) PD +44.0%、(d) +317% 沒有重現（稠密網格下 (c) −10.6%、(d) +28.2%），詳見 [[2026-12-01-same-job-rerun-confirms-muxwise-loses-all-four-workloads-the-at-99-percent-pd-wins-in-c-and-d-were-grid-and-threshold-artifacts-and-eager-prefill-leaves-the-moe-gpu-idle-two-thirds-of-the-time]] | 現在 MuxWise 只跟 11-25 舊版比過，且各自對自己 job 的 baseline | |
| E4 | 照 MuxWise 論文設定復刻（8B、絕對 SLO、chunked／mixed／MuxWise／我們同 job） | nano4，要 SU（未估） | 未開始，選做 | 驗證「論文的倍數來自 baseline 選 chunked prefill」；已有單一 rate 的旁證（S12 重算） | |
| E5 | llama-server 也壓實 id 的公平對照 | mini，不用 SU，半天–1 天 | 未開始，選做 | 分離出「把 P、D 分開」本身值多少 | |
| E6 | 查證 MuxWise 用的 SGLang 0.4.10 當時 prefill 有沒有 CUDA graph | 讀原始碼，不用算力 | ✅ 12-01 完成：v0.4.10.post2、v0.5.3rc0 都沒有 prefill graph runner，v0.5.4 才出現；MuxWise 論文 §3.2.2 自己說明了不錄的理由（見 D3） | 「別人為什麼沒錄 prefill graph」原本有一條是推論 | |

| E7 | H200 上用 nsys 對照 eager prefill 與 graph prefill 的 timeline（1 GPU、短 job） | nano4，20.6 SU | ✅ 12-01 完成：30B 一次 2048-token prefill，eager 時間窗 90.0 ms，其中 kernel 忙碌 29.8 ms、空檔 60.1 ms（66.9%）；graph 時間窗 30.3 ms、空檔 3.1 ms（10.4%）。「GPU 在等 CPU 送 kernel」升為【已證】（nsys 擾動未量，只有 solo 一個形狀） | D3①的切入點「MuxWise 的前提在 MoE＋H200 不成立」目前只有 TTFT 數字是【已證】；「GPU 在等 CPU 送 kernel」是推論（A0.md:446 註明沒用 nsys 看過）。補了就能變【已證】，也能直接當投影片的圖 | |
| E8 | dense 模型（nano4 已有 Qwen3-8B baseline）上量 prefill graph 的效益，必要時加卡內分離臂 | nano4（含在 E3 合計內） | ✅ 12-01 完成：solo TTFT eager−graph，8B 2048 輸入 +2.7 ms（+6.8%）、8B 512 輸入 +21.7 ms（+129%）、30B 2048 輸入 +49.8 ms。dense 8B 長 prompt 時確實接近 MuxWise 的前提，MoE 不是。goodput（v1@90%）graph 對 eager 只多 +3.0%（a）／+5.7%（b）。8B 的 GPU 空檔沒跑 nsys，是由 TTFT 反推【推論】 | 檢驗「MoE 才打破 MuxWise 前提」：若 dense 8B 的 graph 效益明顯較小，D3① 的論點更完整，也補上「只有一個模型」的限制 | |

**建議不補、報告裡當限制或未來工作講：**
- Nexus、DuetServe、RAPID-Serve 的 prefill 有沒有錄 graph：原文沒寫、沒有公開碼，查不到；報告列為查證範圍之外。
- 功耗回饋：因 bug 從沒真正測到（REPORT §7）。
- HBM／L2 頻寬分配：SM 切開後 prefill 仍被拉長 ×1.23–1.32，是下一個要分配的共用資源。
- A4（共用權重 tile）、A5（TMA）：已用可行性測試收掉。
- 只有一個模型完整、(c) 多數點 300 request、節點間差可達 9%（所以只做同 job 比較）。

## 4. 報告時要主動交代的弱點（避免被問倒）

1. 事先凍結的主指標（吞吐 goodput）上，卡內分離在 (a)(b)(d) 輸；贏的是事先登記的副指標（TBT 尾巴）。
2. 「整個 rate 點一起判過或不過」的家族有門檻效應，(d) 的 +300% 不能當重點。
   - 12-01 晚 E3 補充：v1 @99% 也有同樣問題。FINAL v3 的 (c) +44.0% 來自 mixed 網格在 1.75 到 3.5 之間沒有點，(d) +317% 來自 mixed 達成率壓在 0.99 門檻上。同 job 稠密網格重跑後是 (c) −10.6%、(d) +28.2%。**@99% 這兩格改用新值或乾脆不放**。
3. MuxWise 比的是公開碼（論文的 TBT 預測、依 SLO 調比例不在碼裡）。~~且未與最終版同 job（E3 可補）。~~ 12-01 晚 E3 已補：同 job 同節點，結論不變。
4. mini 的 (b) +47% 含 id 壓實的貢獻（E1／E5）。
5. 只有 Qwen3-30B-A3B 做完整。
   - 12-01 晚 E8 補了 dense Qwen3-8B 的 (a)(b) 三臂（mixed、PD graph、PD eager），但只量到 v1 goodput 和 solo TTFT，不算完整。
