# 同卡 PD 架構嘗試計畫（2026-11-23）

依據：逐字讀過 ConfluxServe（2610.37810）、MuxWise（2504.14489v3）、DuetServe（2511.04791v2）、Nexus（2507.06608v5）、ExpertPlex（2607.18002）、ClusterFusion（2508.18850）的設計與評估章節；部分附錄只讀到摘要（見各報告）。計分：`SCOREBOARD.md` v1。

## 既有架構在兩個軸上的位置
| | 線性層 | attention | decode 等不等 prefill |
|---|---|---|---|
| Sarathi（chunked） | 混在一起（權重讀一次） | 混在一起 | 等整塊 chunk |
| DuetServe | 平常混；預測違反 TBT 才整個分開 | 同左 | 每輪 max(k·t_d, t_p) |
| ConfluxServe | 混在一起 | 兩條 stream 並行，green context 切 SM | 每層 max(β·T_P, α·T_D)，層同步；需要多卡 SP，未評估單卡 |
| MuxWise | 分開 | 分開 | prefill 逐層插入，只在合併時同步；權重各讀一次（「每個 prefill 只多讀一次，攤在數十個 decode 迭代」） |
| Nexus | 分開 | 分開 | 未述；只建模 attention 頻寬競爭 |
| ExpertPlex | MoE 專家在常駐 kernel 內以 cluster 為單位空間＋時間多工，tile 邊界搶佔 ≤25 µs | attention 在另外的 GPU | — ；不跨 phase 共用權重 tile |
| ClusterFusion | 只做 decode 的 DSM 融合 | — | — |

ConfluxServe 消融（8K／32K prefill，4×H100）：去掉 attention 並行 1.07／1.11×；再去掉分階段平行 1.13／1.16×；再去掉混批次 1.23／1.34× ⇒ 混批次（權重讀一次）單獨約 +9～16%。

## 沒有人做的
1. decode 完全不等 prefill attention，同時保留線性層混批次：prefill 跨層錯開（skew），每層只帶轉折點以下的 prefill token，prefill attention 非同步。
2. 單卡的 ConfluxServe 型架構（它只評估多卡 SP）。
3. 依負載在「decode 主導混合」與「完全分開（MuxWise／pd_prio 型）」之間切換。
4. 跨 phase 共用權重 tile（DSM／TMA multicast）。

## 要做的架構（依序）
- **A0 baseline**：chunked prefill（chunk 512～8k 掃描，overlap 開）、pd_prio（我們的：分開＋decode 高優先權＋解耦迴圈，≈MuxWise 型）。
- **A1 單卡 ConfluxServe 型**：線性層混批次＋prefill／decode attention 兩條 stream 並行（層同步）。當作最接近的既有做法的重現。
- **A2 我們的：decode 主導錯層混合**：A1 再加 prefill 跨層錯開，decode 不等 prefill attention；prefill 需求超過空閒算力時，多出來的改走 pd_prio 路徑（A3 切換）。
- **A4（排在 A2 之後，只在 H200）DSM 共用權重 tile**：使用者 11-23 決定要做。常駐 kernel，P／D 在不同 CTA、不同 SM，decode 讀的權重 tile 用 multicast／DSM 順便分給同 cluster 有同層工作的 prefill CTA，不等待（try-wait）。預期收益上限約 +9～16%（ConfluxServe 消融），M4 用來估實際空間。
- **A5（只在 H200）TMA 嘗試**：(a) prefill GEMM 用 TMA multicast／cluster 降低 HBM 流量，減少對 decode 的頻寬干擾（用 M4 的 kernel 清單挑目標）；(b) A4 的 tile 載入路徑用 TMA。使用者 11-23 要求一定要試。

## 動手前的量測閘門（H200 單卡 microbench）
- M1 轉折點：decode 一步時間對「額外塞入的 prefill token 數」曲線（Qwen3-30B-A3B FP8；MoE 注意 expert 覆蓋率）。
- M2 混批次一步裡 prefill attention 佔多少，對 prompt 長度／已算 context 的關係。
- M3 層同步的等待量：Σ_layers [max(prefill attn, decode attn) − decode attn]，即 A2 相對 A1 理論上能省下的 decode 時間。
- M4 prefill 各 kernel 的實際 HBM 讀寫量（ncu）。
- 判準：M3 佔 decode 一步 <5% ⇒ A2 沒有空間，停在 A1；M1 的免費 token 數太少（prefill 吞吐低於負載需求）⇒ A2 只在 decode 重的負載有用。

## 平台
- 主平台 H200（SGLang 0.5.19，pdmux 已有逐層 prefill 的程式碼可改）。
- mini：llama.cpp baseline 與 M1 的 AMD 對照；不在 mini 實作 A1／A2（llama.cpp 每個 ubatch 建整個模型的圖，改逐層組批工程量大）。

## 2026-11-23 晚：主線改為「分開調參」（使用者定方向）
PD 分離的初衷是兩個 phase 特性不同、要分開調。既有同卡 PD 論文只分開調資源分配（SM 份額、排程／batch、是否錄 graph、ConfluxServe 的分階段平行度）。我們的方向：
1. **把沒人分開調的分開調**：kernel 針對「與另一 phase 同時跑」來選與調（prefill attention 限 grid／非 persistent）、每個 phase 在分到的 SM 下各自 tune MoE／GEMM config、chunk 對齊 kernel config 跳階、投機解碼參數依 P/D 狀態調。
2. **多卡才能分開調、單卡做不到的，想辦法在單卡做到**：每 phase 不同 backend、兩份不同 layout 的權重、軟體切頻寬／L2、分開的 KV pool／精度、分開的功耗預算（沿用 vPower 的 pacing＋歸屬帳本）；時脈／電壓單卡做不到（分 SM 調頻已否定），平行度在單卡無對應。
新穎度查證：`docs/per-phase-tuning-novelty.md`（進行中）。A1／A2 降為參考；A4 DSM 保留（使用者要求），屬「共用」方向的獨立貢獻點。

## 2026-11-23 晚：繞過「看似做不到」的五個想法（未驗證）
1. decode 要很多 SM 才吃到頻寬 → decode kernel 改 TMA bulk 載入，少數 SM 吃滿 HBM，切 SM 變便宜。驗證：X1（頻寬對 SM 數，LDG vs TMA）。
2. persistent kernel 不能搶占 → 改 FA3 排程器，每拿一塊 tile 前查「讓路」旗標，decode 要跑時 prefill CTA 做完手上 tile 就退出（前例 ExpertPlex 的 MoE 有界搶占）。
3. 分開跑不能共用權重 → 以 expert 為單位延後 prefill 的 MoE，等 decode 讀到該 expert（4.72 MB，L2 50 MB 放得下）時一起算；進階版用 DSM／multicast 分給 prefill CTA。驗證：X2（連續兩個 kernel 用同 expert 的 L2 命中）。
4. prefill 形狀不定錄不成 graph → chunk 限幾個固定檔位，在 prefill green context 內逐檔錄 graph（graph 節點綁擷取時的 context 反而有利）。
5. 投機解碼 drafter 吃不滿 GPU → 同卡 PD 在空檔跑 prefill。

## 2026-11-23 晚：依原始出發點分類（使用者原則：PD 分離＝解耦，單卡＝更細粒度；只加強或補足）
| 做法 | 判斷 |
|---|---|
| 分區感知 kernel 設定（sm_margin／num_sms、MoE 依 phase×SM 數） | ✓ 加強解耦 |
| decode 改 TMA，少數 SM 吃滿頻寬（X1） | ✓ 更細粒度 |
| FA3 有界讓路（tile 級搶占） | ✓ 更細粒度 |
| 每分區固定 chunk 檔位錄 prefill graph | ✓ 補足 |
| 投機參數只依 decode 調、drafter 空檔跑 prefill | ✓ 加強 |
| 雙 layout 權重 | ✓ 補足 |
| A1 單卡 ConfluxServe、A2 decode 主導錯層混合 | ✗ 違背（重新耦合）→ 只當參考 |
| 以 expert 為單位延後 prefill MoE（X2） | △ 張力：prefill 進度綁 decode 的 expert 讀取 → 排在解耦類之後 |
| A4 DSM 共用權重 tile | △ 張力；使用者要求保留，定位「非共用不可時的最小耦合（try-wait 不等待）」 |

## 2026-11-23 深夜：方向對齊（主張）
**主張**：同卡 PD 要靠空間切分（green context）才能真正解耦——priority 搶不走 persistent kernel，只有切 SM 能讓 decode 延遲不受 prefill 影響（實測並行時 decode attention 只比同分區單跑多 0.4～1.5 ms，整卡＋priority 最多慢 9 倍）。切分的代價不是物理必然，而是 kernel 都假設「整張卡是我的」：FA3／DeepGEMM 在分區內仍以 132 SM 定 grid（prefill 多跑一波），decode kernel 依整卡調（48 SM 時每 SM 在路上的資料太少；X1 顯示純串流 48 SM 已達 98% 頻寬）。所以主線＝**分區感知的逐 phase kernel 設定**，把切分變便宜，再加上動態 SM 份額、每分區 graph、decode 專屬的投機參數。
驗證關鍵路徑：(1) A0 公平 baseline 下 pd_prio 是否仍領先；(2) decode 在 48 SM 能否調到接近整卡；(3) 不同步並行量測。

## 2026-11-24：先集合既有系統的優勢，再加我們的（使用者定方向）

使用者：不要自己寫一個再輸給別人。先把既有同卡 PD 的優勢集合起來，至少跟最快的打平，再套我們的優化。

**A0 的 pd_prio 不是論文系統。** 它是 SGLang 上游的 pdmux 原樣（prefill 走 eager、每次約 82 ms CPU）。SGLang 上游已在 PR #43898 移除 pdmux。所以「輸 mixed-chunk 19%」量到的是最弱的實作，不是 MuxWise／semi-PD／Bullet／DuetServe。

**S0＝集合版（目標：每個負載、每個 SLO 嚴格度都 ≥ max(最強 colocate, 最強既有同卡 PD)）**

| 優勢 | 來源 | 公開程式碼 |
|--|--|--|
| SLO 寬時直接用 colocate（mixed-chunk）；預測 TBT 會違反才切分區 | DuetServe | 無（論文約 3,000 行 Python，libsmctrl） |
| green context、16 SM 粒度、decode 優先、layer-wise prefill、競爭保護 | MuxWise | ykcombat/sglang 分支 `slo_config`；Zenodo 18062118 |
| SLO 感知的動態 SM 比例＋預測器；prefill 與 decode 分兩個 worker | Bullet | zejia-lin/Bullet（predictor .so 缺） |
| 單 process 共用權重與 KV；MPS 固定比例 | semi-PD | infinigence/Semi-PD（公開版只有固定比例） |
| 頻寬干擾模型＋hysteresis 決定切法 | Nexus | 無 |
| 兩個 phase 都用 CUDA graph（分區 stream capture、獨立 pool） | 工程，A0 診斷得到 | 我們（pdm.py 已驗證） |

**之後才是我們的：** 分區專用 kernel 設定（fused_moe、FA3、DeepGEMM num_sms）、FA3 mixed 修補、頻寬分配。

**順序：**
1. 讀三個公開 repo，寫成「機制→SGLang 0.5.19 對應位置」的移植規格。
2. 能直接跑的 fork（MuxWise、semi-PD）在 H200＋Qwen3-8B 上照原樣跑一次，拿到「既有最快」的真實數字當打平目標。跑不起來就記原因。
3. 在 0.5.19 上組 S0，逐項加，每加一項都對 mixed-chunk 與「既有最快」同 job 同節點比。

**和解耦原則的關係。** colocate 模式會把兩個 phase 綁回去。但「需要時才解耦」本身就是時間上更細的粒度，所以列為使用者指定的起點，不違背。

## 2026-11-24：decode 目標＝40 SM 吃到每 SM 上限（使用者定）

- X3 已證：每 SM 讀入上限約 158 GB/s，無法用 L2 prefetch、copy engine 或 smem 繞過。所以 decode 的下限是 24 SM（80% 峰值）／40 SM（90%）。
- 使用者：先把 kernel 做到上限；40 SM、90% 可以接受。
- 順序：fused_moe decode GEMM → FA3 decode，目標都是 40 SM 時 DRAM ≥85%，數值一致。之後才處理 HBM 干擾。
- **不做 decode 專用量化**。理由：baseline 也能一起量化，凸顯不出我們的收益。

## 2026-11-24 深夜：P6 結論與干擾階段（使用者定）

- **P6 結論：** 互斥模式下，α=0（全走 colocate）就等於 mixed4096，所以「保底不輸 mixed」成立。α>0 則兩頭都拿不到：只要偶爾跑一步 mixed，P99 TBT 就退回 colocate 的水準；TTFT 又仍由 PD 模式決定。
- **(a)(b) 輸的根因：** 兩個 phase 同時跑時，prefill 被拖慢 1.26～1.65 倍。拖慢的來源裡功耗約佔 55～80%，其餘是 HBM／L2。
- **新主線：干擾階段（功耗＋HBM）。** 依序做：
  1. 功耗帳：decode 在 40 SM 與整卡下各自的焦耳／token。
  2. 拆干擾：功耗與 HBM 各佔多少。
  3. 軟體旋鈕：功耗回饋控制、限制 decode 的頻寬、依 prefill 佇列切換 decode 的 SM 數。
  - 判準：並行時 prefill 的拉長倍數 ≤1.15，而且 TTFT 接近 mixed。
- **並行線：雙份權重排列。** decode 改用一份專用的 MoE 權重排列，目標是 40 SM 只讀時 ≥85% HBM（現在只有 64%）。

## 2026-11-25：speculative decoding 階段（使用者選「上限最高」）

- **真實文本、同節點，相對 mixed4096 的 goodput：**
  - colocate＋EAGLE3：(a) +20%、(b) +13%、(c) +25%。
  - pd_prio_go（不開 spec）：(a) −22%、(b) −20%、(c) +11%。
  - ngram 兩臂作廢：同一個 server 依序跑多個 rate 時，prompt 會重複出現，ngram 的候選累積下來，結果被高估。
- **結構性優勢只對 ngram 成立：** 開 ngram 時 SGLang 會強制關掉 mixed-chunk；EAGLE3 則可以和 mixed-chunk 並用。
- **PD＋ngram 修好了**（pyhook26，future_map 的序列長度）。
- **下一步（使用者定）：** PD＋EAGLE3 的整卡 PRIO 版，預估 1～2 天。順序是 smoke 先過，再跑同節點比較。
