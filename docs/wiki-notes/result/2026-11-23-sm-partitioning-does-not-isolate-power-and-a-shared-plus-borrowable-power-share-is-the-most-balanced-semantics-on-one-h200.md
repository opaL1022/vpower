---
id: 2026-11-23-sm-partitioning-does-not-isolate-power-and-a-shared-plus-borrowable-power-share-is-the-most-balanced-semantics-on-one-h200
problem: vm-final-per-sm-dvfs
kind: result
aliases: [vpower-power-isolation, sm-partition-not-isolation, vpower-summary]
tags: [vpower, h200, power-isolation, multi-tenant, mps, green-context, attribution, power-budget]
updated: 2026-11-23
confidence: medium
confidence_note: "nano4 H200 一手實測，多數臂 n=1～3；SLO／延遲數字跨節點不可直接比。10-29～11-01 的主線，11-23 轉向同卡 PD 後不再推進。重現條件：同節點、健康節點（閒置 clocks_event_reasons & 0x88 = 0）。"
---

# SM 切開不等於功耗隔離；單張 H200 上「份額＋可借用」是最平衡的功耗隔離語義

> 這是 2026-10-29～11-01 的主線。2026-11-23 起題目轉向「同卡 PD 分離」（見 [[vm-final-per-sm-dvfs]]），這頁的結論保留、不再推進。

出處：vPower repo（`opaL1022/vpower`）的 `docs/summary.md`（總結）與 `README.md`（逐 job）。

**租戶代號**（各節不同，照來源）：

| 代號 | 指什麼 | 出處 |
|---|---|---|
| A、A' | SGLang Qwen3-4B serving 租戶（延遲敏感）；「A@6」＝6 req/s | 各節 |
| B | 第二個租戶：S13～S18d 是 GEMM 8192³ 或 triad microbench；S21～S25 是第二個 SGLang | 各節 |
| G | 重 GEMM（無空檔） | S25 起；`jobs/s36.job.sh` 的 `G gemm 0` |
| H | S36 的 GH／AH：triad（`H triad 0`）；S29 的 gemm＋triad 也用 H 指 triad | `jobs/s36.job.sh` |
| L（GL 組） | 輕量 GEMM（每次間隔 3000 µs），在 job 裡同樣以租戶名 H 執行 | `jobs/s36.job.sh` 的 `H gemm 3000` |
逐 job 狀態見 [[2026-11-23-vpower-ledger-every-job-from-m0-to-pd-m4-with-the-conclusions-that-were-later-corrected]]。

## 1. 問題：切開 SM 之後，還有哪些東西是共用的

**觀察（S16c，job 644507）**：兩個獨立程序，MPS 50／50 切 SM。B 跑 GEMM 8192³，A 是 SGLang Qwen3-4B（prefill 為主）。
- A 的 E2E p50 從單獨的約 215 ms 變成約 410 ms，**慢 90%**。
- 整卡 76～80% 時間撞 700 W 上限，時脈 1,980 → 1,800 MHz。A 的 prefill 是時脈綁。

切開 SM 之後仍共用的通道（M1～M17、MP1／MP2、S7～S13）：

| 通道 | 量到什麼 | 對策 | 出處 |
|---|---|---|---|
| 功耗上限 → 全晶片時脈 | 合計撞 700 W 才降頻 | 功耗額度／節流 | M1、S16c |
| 溫度 | 570～640 W 時 sw thermal 主導；約 5 ms hw thermal 瞬降，NVML 看不到 | 留溫度餘裕 | M6c、M7b |
| 同 GPC 的 tensor 時脈耦合 | 同 GPC 有 tensor 工作，另一半慢約 9%，NVML 看不到 | GPC 對齊切分（+10.1% → +0.4%） | M2d、M3 |
| 每 GPC 頻寬埠 | GEMV 頻寬看 GPC 數不看 SM 數；鄰居 >2.3 TB/s 時分散反而較差 | 依鄰居頻寬決定分散或集中 | M10、M14、M17 |
| HBM 總頻寬 | 分區擋不住頻寬（+59～112%） | 頻寬節流（未做成） | MP2、S13 |
| 主機端排程 | pdmux 單執行緒鎖步讓 ITL p99 72 ms | decode／prefill 迴圈解耦（p99 73 → 19 ms） | S7、S8 |

另外：**跨程序 MPS client priority 完全無效**（MP2 每格與不隔離相同；S13b 重現）。

相關通用頁：
- [[on-h200-tensor-core-work-slows-every-sm-in-the-same-gpc-about-9-percent-and-nvml-does-not-report-it]]
- [[on-h200-a-gemv-gets-bandwidth-per-gpc-not-per-sm-so-half-of-every-gpc-matches-the-whole-gpu]]
- [[on-a-power-capped-gpu-switching-a-co-runner-on-and-off-near-the-cap-drops-the-other-tenants-clock-to-about-half-for-5-ms-and-nvml-cannot-see-it]]
- [[gpu-sharing-mechanisms-cannot-reallocate-inside-a-running-kernel]]

## 2. 三種功耗隔離語義（S18d，job 647103）

設定：A＝SGLang 4B prefill 為主，B＝GEMM；LD_PRELOAD shim 攔 launch（租戶不改程式）、duty-cycle 致動器、活動量 RLS 歸屬。份額「每租戶 270 W 動態功耗、目標總功耗 650 W」寫在 S18b 段（job 644993）；S18d 段沒有重述，推定沿用。

| 語義 | 規則 | A（延遲） | B 拿到份額的比例 |
|---|---|---|---|
| 優先權 | 整卡撞上限 → 只壓 B | 最好（輕載 228 ms，單獨 202） | 0.84～0.87 |
| 靜態切分（兩張小 GPU） | 誰超份額就壓誰 | 中 | 0.80～0.92 |
| **份額＋可借用** | 只在整卡超標時壓超份額者 | 輕載 ≈ 優先權；重載被限在份額 | **0.95～0.97** |

- 優先權只保護一方；靜態最浪費（不能借對方閒置的份額）。
- **歸屬是關鍵**：暫停探測在撞上限時有偏（S18b 低估 A、S18c 顛倒成 A 452 W／B 44 W）；活動量 RLS 在上限下仍正確。通用版：[[on-a-power-capped-gpu-pausing-a-tenant-to-measure-its-power-under-estimates-it-because-the-other-tenant-absorbs-the-freed-watts]]。
- 前例：概念在 CPU／VM 已有（VirtualPower SOSP'07、Power Containers ASPLOS'13、Cinder EuroSys'11、EuroSys'19 power shares）。EuroSys'19 的結論是「共用時脈下 power shares 隔離最差、frequency shares 最穩」，而 GPU 只有一個時脈，frequency shares 做不到。單 GPU 多租戶的「靜態切分」與「份額＋可借用」在前例查核中沒找到。

## 3. 功耗訊號 vs 效能訊號（S20～S25）

> [!superseded] 被 S24（job 649200）取代：S20／S20b 的「TGS 型（依 A 的 TTFT SLO 調 B）保護 A 最好」來自舊控制器（launch 端 duty、事件觸發）。同致動器、同下限時，功耗優先權 ≈ 單向 TGS（A 6/s：366 vs 378 ms；12/s：8,473 vs 8,477）。

> [!superseded] 被 S23d（job 649513）取代：S23c 的「份額在兩個情境、兩個租戶上都勝過雙向 TGS」是兩邊下限不同（TGS 寫死 0.25、份額 0.88）造成的誇大。

**公平版（S23d，同一下限）**：

| 情境 | 下限 | 不控制 A／B | 雙向 TGS A／B | 功耗份額 A／B |
|---|---|---|---|---|
| A 超載、B 輕 | 0.88 | 1,280／164 | 1,477／188 | 2,281／163 |
| | 0.25 | | 2,221／532 | 8,818／169 |
| 對稱 | 0.88 | 767／711 | 998／869 | 855／782 |
| | 0.25 | | 1,498／1,569 | 930／816 |

（E2E p50，ms）

- 對稱時：份額優於雙向 TGS（不亂動），兩者都略差於不控制。
- A 自己超載時，**兩者懲罰的對象不同**：TGS 懲罰無辜的 B，份額懲罰超用的 A。
- ⇒ 功耗訊號的價值是**歸責正確**（不懲罰沒吃功耗的一方），不是總延遲較低。效能訊號只知道「誰變慢」。

其他：
- **致動器**：launch 端 duty cycle 壓不住 LLM 的功耗，因為 scheduler 先把整批 prefill 送進 GPU 佇列（S21）。改成 GPU 端在 stream 上插空轉才有效（S21b）。
- **歸屬特徵**：以租戶為特徵的 RLS，在相似、同時活躍的租戶上不可辨識（78／280、319／71 W）。改以 kernel 類別為特徵、係數跨租戶共用後對稱（184／181、126／125 W）。
- **統一控制器（S25，每組 n=2）**：混合模式＝「有人違反 SLO **且**時脈掉」才壓「超份額的非受害者」。它的價值是不亂動，不是保護力更強。A 超載時 B 仍比單獨慢約 33%，混合沒處理；S26 指出這 33% 不走功耗通道（時脈只掉 3%，頻寬最可能，未直接證明）。
- **節流下限**＝保護力道 vs 保真度：0.88（對齊真實上限的降頻幅度）只保護約 8%；0.25 保護強但另一方付約 35%。

## 4. 功耗感知該主打什麼（S25～S31）

| 主張 | 結果 | 判定 |
|---|---|---|
| 不亂動、不誤傷 | S25：A 超載與對稱時都幾乎不動作 | 成立 |
| 總功耗預算＋依歸屬分配 | S31：只壓最大用量者三輪 285／277／302 ms（不控制約 360），平均 ~539 W；平均超 8%，59～67% 的 1 秒窗口超標 | 當時判「最強」，見下方更正 |
| 反應較快 | S28：首次節流只早約 1 s，壓到有效程度沒有差別 | 不成立 |
| 計量與批次份額 | 未飽和時份額誤差多 ≤7 個百分點；飽和時不穩；P0 使絕對能量誤差達 ±40% | 飽和時不成立 |
| 功耗額度 | S31：與不用額度無顯著差異 | 未證實 |
| 輪流跑避開尖峰 | S27：時脈回升，E2E 卻 ×5～×16 | 暫停（實作折扣未排除） |

策略教訓：預算超標而沒有人明顯超份額時，**只壓最大用量者**，不要全壓。只要 LLM 租戶被插 spin，prefill 就積壓，結果不可重現（S28 vs S30 差 4 倍的來源）。

## 5. 歸屬重做：launch 帳本（S32～S34）

- **原因**：撞上限時功率被截平，A 的負載變化不再反映在功率上。線上 RLS 只把約 8% 歸給 A（S34 系列 9 趟 7.9～8.2%），真值約 35%。只用未撞上限的窗口也會偏，因為 A 的尖峰窗口都被濾掉。
- **新法**：功率份額＝launch/s × J/launch。J/launch 靠短暫 hold 或壓低批次租戶學到，延遲敏感租戶不被 hold。單獨跑時每次 launch 能量跨節流程度只差約 ±2%。
- **結果**：收斂後份額誤差平均 2.7 個百分點（最大 13.7，n=33，含三租戶）。線上 A@6＋G 為 28.5～31.8%（真值約 35%）。真值是「launch 數 × 同節點單獨 J/launch」這個選定的定義。
- **限制**：撞上限時總能量高估 13～33%，只能比份額。未收斂前落回 RLS。工作負載改變時的追蹤未測。
- **決定**：計量用帳本，預算控制留 RLS。

> [!superseded] 被 S33c 更正：「A 約佔 20%」是把 bench 啟動前的時段算進去；A 活躍期的真值約 35%。

> [!superseded] 被 S35 更正：S34c 寫的「帳本閉迴路因探測較差」**未證實**。逐窗口看，A 份額 >55% 時幾乎都變成壓 A、放寬 G，歸屬較準本身會改變壓誰；探測的影響與這點沒有拆開。

## 6. 預算控制（S35，job 655033～660822）

設定：500 W，A@6＋重 GEMM（G），A 不被壓，G 一步跳到預算剩下的額度。

> [!superseded] 11-01 更正：S35e 寫的「平均功耗相同時，歸屬讓 A 快約 70 倍（230～234 vs 16,050～16,401 ms），G 少約 25%」**不是歸屬的效果**。`--protect 1 --batch_first 1` 下被壓的永遠是 G，AIMD 版本的決策完全不用歸屬。所以這是**優先權 vs 全壓**。S35c 的 aimdp（等於沒有歸屬的優先權）A 236～237 ms、G 175～180、523～529 W，與有歸屬的版本幾乎相同。全壓是用 spin 做的，也不代表硬體功耗上限（H200 無 root，未測）。
>
> S30 的「歸屬讓 A 快 6 倍以上」、S34 的「同 job 下歸屬比不歸屬快約 55 倍」，來源沒有說明是否受同一更正影響。這裡照原樣保留，**不要引用成歸屬的效益**，要用前先重查控制器旗標。

仍成立的部分：
- 平均守住預算，但 1 秒窗口仍約 45% 超標。原因是 A 的突發比 0.5 s 迴圈快，而 A 又不被壓。要逐秒守預算就得壓 A，這是語義取捨。
- 偶發致動器失效（S35b 12 趟有 8 趟：vf 到下限，G 幾乎不慢）。推測是敏感度擬合被稀釋，**機制未證實**。

## 7. 外部成本矩陣（S36，job 661585，n=1）

固定壓一方，和同配對不壓比，看自己與鄰居：
- GH（重 GEMM＋triad）：壓 G，鄰居 +2.6%、自己 −50%、省 106 W；壓 H，鄰居 +32%、自己 −49%、省 1 W。
- GL（重 GEMM＋輕量 GEMM）：壓 G，鄰居 +7.5%、自己 −46%；壓輕量那方，鄰居 +6.5%、自己 −31%。
- AG（A@6＋重 GEMM）：壓 G，A 快 20～23%；壓 A，G 只 +1%，A 自己慢 67～78%。
- AH（A@6＋triad）：壓 H，A 快 45%，但時脈只從 1,910 升到 1,976。
- ⇒ 外部成本不對稱，GH 中最大用量者不是最值得壓的。GH、AH 的收益遠大於時脈回升（+3%），主因較可能是頻寬等非時脈通道（**未直接證明**）。
- ⚠ AH 原定當「未撞上限」的負控制，實際 74～82% 窗口觸發功耗旗標，這個控制不成立。

## 8. VRAM：預測式換頁對 LLM 沒有選擇空間（S37，job 662965）

- Qwen3-4B、`--mem-fraction-static 0.35`：配置 50.2 GiB，主要是 0.57 GiB 的區塊。
- 6 req/s 時，60 s 內被 launch 參數引用的配置佔 99.8%；100 ms 窗口中位數 49.4 GiB。2 req/s 為 99.6%。
- ⇒ 負載中幾乎每步都引用全部配置，「用佇列預測換出誰」沒有選擇空間。閒置租戶之間的換出不需要預測。
- ⚠ 粒度是配置：「引用」不等於真的讀到整塊，也沒看 memcpy 與間接指標。真實 working set 要應用層資訊，或實測縮小 mem-fraction 的影響（未做）。
- 這條線暫停。

## 9. 保真度：限功耗的效果要像一張真的小 GPU（mini）

在 mini（AMD Radeon 8060S，可鎖頻）上模擬「降到 1200 MHz」：

| 做法 | pp／tg（bench） | serving TTFT p50／ITL p50 |
|---|---|---|
| 真實鎖頻（目標） | 2,326／119.7 | 1,516／10.9 ms |
| duty cycle | +98%／−16% | 218（幾乎沒拖慢）／10.0 |
| 全部拉長 | −31%／−51% | 19,974／22.3 |
| **依敏感度拉長（runtime 校正）** | −7%／−7%（oracle 敏感度） | **1,617（+7%）／12.05（+10%）** |

- H200 沒有 root，做不了校正窗口；時脈不變的 kernel 學不到敏感度；時間拉長省的功耗也比真降頻少。所以 H200 上的功耗隔離用 duty cycle，保真度只在 mini 上驗證。
- 通用版：[[to-emulate-a-lower-gpu-clock-in-software-stretch-each-kernel-by-its-own-clock-sensitivity-a-duty-cycle-does-not-look-like-dvfs]]。

## 10. 附帶發現

- 同卡 PD（SGLang pdmux）：同程序內「不分區＋decode 高優先權 stream」勝過分區（S12／S12b：ITL p50 −15%）。這是後來轉向同卡 PD 的起點。
- nano4 部分節點閒置就 HW power brake（reasons 0x88），GPU 只剩 1/5～1/7 速度：[[on-nano4-some-h200-nodes-sit-in-hw-slowdown-and-power-brake-at-idle-check-clock-event-reasons-before-trusting-a-slow-run]]。
- 同節點兩個 job 的 `/dev/shm` 固定檔名會互相覆寫（S25 事故）：[[on-nano4-dev-shm-is-shared-by-all-your-jobs-on-a-node-so-fixed-shm-names-collide-across-jobs]]。
- 能量歸屬要先扣共用的活躍基礎功耗（M6：約 48～51 W）：[[on-a-gpu-energy-attribution-must-subtract-a-shared-active-baseline-of-about-50-w-or-every-tenant-is-overcharged]]。
