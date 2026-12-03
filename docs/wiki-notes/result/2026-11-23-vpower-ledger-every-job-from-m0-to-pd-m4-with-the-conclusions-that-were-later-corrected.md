---
id: 2026-11-23-vpower-ledger-every-job-from-m0-to-pd-m4-with-the-conclusions-that-were-later-corrected
problem: vm-final-per-sm-dvfs
kind: result
aliases: [vpower-ledger, vpower-job-ledger, vm-final-ledger]
tags: [vpower, h200, nano4, mini, ledger, power-isolation, same-gpu-pd]
updated: 2026-11-24
confidence: high
confidence_note: "逐列整理自 vPower repo（GitHub opaL1022/vpower，commit ef91b90）的 README.md 帳本、sim/README.md、pd/MEASURE.md；數字皆可在來源找到。日期欄只在來源明寫時填，其餘標「依段落位置」或「未列」。"
---

# vPower 實驗帳本：M0 到 PD-M4 的每個 job，以及後來被更正的結論

這頁是索引用的總表。細節、原始輸出與分析腳本都在 vPower repo（`opaL1022/vpower`）。
- 帳本本體：repo 的 `README.md`（逐 job 段落）
- 模擬器：`sim/README.md`
- H200 量測：`pd/MEASURE.md`
- 總結：`docs/summary.md`

結論頁：
- [[2026-11-23-sm-partitioning-does-not-isolate-power-and-a-shared-plus-borrowable-power-share-is-the-most-balanced-semantics-on-one-h200]]（功耗隔離主線）
- [[2026-11-23-the-per-sm-dvfs-simulator-failed-all-three-preregistered-gates-and-its-exploratory-step-4-shows-independent-clocks-gain-a-median-of-zero-over-shared-clock-dvfs]]（模擬器）
- [[2026-11-23-on-h200-mixed-batches-get-almost-no-free-prefill-tokens-so-decode-led-layer-skewed-mixing-a2-has-no-room-on-qwen3-30b-or-8b]]（H200 量測）

## 先看：代號撞名

同一個代號在不同時期指不同東西。下表用前綴區分。

| 代號 | 指什麼 | 時期／job 範圍 |
|---|---|---|
| M0～M17 | 早期 microbench（Green Context、MPS、功耗干擾矩陣、GPC） | 2026-10-29～10-30，638xxx～639xxx |
| 機制 S1～S5 | 早期提案的**機制名**：S1 透明計量、S2 焦耳額度、S3 時脈敏感度感知優先權、S4 前饋功耗時段、S5 GPC 對齊擺放 | 出現在 M4～M8 段落 |
| 實驗 S1～S37 | 真實 serving 的**實驗系列**（SGLang、多租戶、功耗語義、歸屬、預算） | 2026-10-30 起，639652～662965 |
| MP1、MP2、Q1 | MPS vs Green Context 對照；qwen 的 DeepGEMM 擺放 | 640845、643961、640075 |
| mini | AMD Radeon 8060S（gfx1151）上的虛擬 DVFS 保真度、共置 | 本機 APU，無 job id |
| sim PREREG1～3、步驟 4 | 分 SM 調頻模擬器的三輪預註冊閘門與探索性比較 | mini 量測，2026-11-01（閘門）、11-23（步驟 4 更正） |
| **PD-M1～PD-M4**、續作 | 同卡 PD 的 H200 量測閘門（**和 M1～M4 不是同一組**） | 2026-11-23，846431～846615 |
| pd mini baseline | mini 上 llama.cpp 的最強 baseline 與機制前提 | 2026-11-23～24，完成 |
| **PD-A0**、不同步並行 | H200 同卡 PD 對 colocate 的 serving baseline（SCOREBOARD v1）與 graph／分區修復 | 2026-11-24，847xxx～848xxx |

下文的「S1」一律指實驗 S1，機制寫成「機制 S1」。

**平台**（各節共用，不再逐列重複）：A、B、E 節＝nano4 H200 單卡（無 root、MIG 未開）；C、D 節＝mini（AMD Ryzen AI MAX+ 395／Radeon 8060S gfx1151，有 root 鎖頻腳本）；F 節＝mini。

## 狀態欄用語
- **有效**：結論以該 job 為準。
- **作廢**：資料不用（節點異常、自己的 bug、快取命中等）。
- **更正**：結論後來被修改，「更正」欄寫是誰、改成什麼。舊結論保留在原列，不刪。

## A. microbench M0～M17（H200 單卡，nano4）

| 日期 | 代號 | job | 做了什麼 | 結果一句 | 狀態 | 更正 |
|---|---|---|---|---|---|---|
| 10-29 | M0＋M1 | 638462 | Green Context 切分驗證、MPS 重疊、64 SM 受害者 × 68 SM 加害者功耗干擾矩陣 | 只有合計撞 700 W 的組合會降頻；FFMA 受害者被 GEMM 拖慢 +23.6% | 有效（MPS 重疊檢查見 M0b） | M0 重疊檢查用「等牆鐘」kernel，分不出 time-slicing → M0b 重做 |
| 10-29 | M0b＋M1b | 638510 | 固定工作量重測 MPS 重疊；cuBLAS 受限檢查；加 HMMA 純暫存器加害者與 kernel 內實際時脈 | cuBLAS 被 green ctx 限住；多程序要 MPS；tensor 活動讓實際時脈約 ×0.91，NVML 看不到 | 更正 | 「全晶片 tensor 折扣」被 M2a～M2d 改為**同 GPC** 效應 |
| 10-29 | M2 | 638576 | tensor 折扣 vs SM 數、gemmL2 加害者、單獨跑表 | A 段全部 segfault（二次切分），B／C 有效 | 部分作廢 | — |
| 10-29 | M2a | 638593 | A 段改 8-SM 小塊重做 | 32 SM 無折扣、64 SM −8% | 被 M2d 解釋 | — |
| 10-29 | M2b | 638615 | 折扣門檻與擺放 | 受害者 8 SM 時全部無折扣（與 M2a 矛盾） | 被 M2d 解釋 | — |
| 10-29 | M2c | 638659／638660 | 同一腳本在兩個節點 | 兩節點相同 ⇒ 是擺放不是節點 | 有效 | — |
| 10-29 | M2d | 638682 | 逐 SM 折扣圖（一次一個 8-SM 小塊跑 mma） | **折扣只在同 GPC**（約 9%） | 有效 | — |
| 10-29 | M3 | 638693 | GPC 交錯 vs 對齊（受害者 32、加害者 48 SM） | 對齊消除 tensor 通道：FFMA 受害者 +10.1% → +0.4% | 有效 | — |
| 10-29 | M4 前三次 | 638738／638742／638772 | 機制 S1 shim 的 launch 計數 | 三個 shim bug（cuGetProcAddress 自查、dlsym 版本、cuBLASLt 直接 dlsym） | 作廢（除錯用） | — |
| 10-29 | M4 | 638792 | 機制 S1 計量（含 cuBLAS）＋開銷＋歸屬 | 開銷 −0.12%；歸屬 −5～−14%，系統性低估（基礎功耗未扣） | 有效 | 基礎功耗由 M6 補上（約 48～51 W） |
| 10-29 | M5 | 638799 | 機制 S2／S3 控制器 | S2 250 W 讓 A 回到 +0.1%，B −43%；triad 受害者的元兇是 DRAM 頻寬 | 有效 | S2 400 W 的 p99 翻倍原因見 M6c／M7 |
| 10-29 | M6 | 638824 | 頻寬 canary＋回饋、p99 逐 iteration、基礎功耗 | 基礎功耗 ≈ 48～51 W；probe 污染 p99 | 部分有效 | 見 M6b 列 |
| 10-29 | M6b | 638842 | probe 改 side stream | 回饋把 A 的 p50 拉回 | **更正** | 10-29 23:10：side stream 其實沒建成（entry point 版本查錯拿到 NULL，退回 in-stream），「side stream 消除 p99 污染」不成立 |
| 10-29 | M6c | 638854 | kernel 內逐 iteration 實際時脈 | S2 400 W 的尾巴＝約 5 ms 時脈瞬降到約一半，NVML 看不到 | 現象有效 | 成因被 M7b 改判 |
| 10-29 | M7 | 638948 | pace vs pause（hgpn035） | 此節點無降頻、無瞬降，無法比較；CSV 兩欄錯位 | 作廢 | — |
| 10-29 | M7b | 638970（hgpn023）、638969（hgpn001） | 同上，記錄完整 clocks_event_reasons | 降頻主因是溫度（sw thermal 93%／97%），瞬降伴隨 hw thermal | 有效（p50／p99 受 probe 污染） | **M6 的「上限附近開關式節流製造瞬降」作廢**；638969 執行中被重編 binary |
| 10-29 | M8 系列 | 639015、639040、639043、639048 | 透明 vGPU（shim） | 639048（shim3）成功：應用程式看到 32／48 SM，GPC 對齊 +0.06%、交錯 +9.6% | 639048 有效，其餘除錯 | CUDA Graph 當時未重導 |
| 10-29 | M9 | 639079 | 溫度 vs 策略、同卡 PD microbench | GPC 對齊對 decode 型無益；pace 比 pause 多 7% BE | 有效 | — |
| 10-29 | M10 | 639099 | 每 GPC 頻寬上限＋HBM 溫度 | GEMV 頻寬看 GPC 數不看 SM 數；sw thermal＝60 °C 溫度目標 | 有效 | — |
| 10-29 | M11 | 639185／639186 | 三節點重現、attn／MoE、PD 擺放 | GPC 頻寬上限重現；MoE +31～43% | 有效 | — |
| 10-29 | M12、M12b | 639228、639232 | FA3／FlashInfer decode attention | FA3 GPC 效果小（+2.5%／+6.6%）；FlashInfer 不支援 group size 16 | 有效 | — |
| 10-30 | M13 | 639365 | 真實 decode step PD 擺放 | 分散單獨快 8～15%，共置後剩 −0.6～−10.7% | 有效 | — |
| 10-30 | M14 第一版 | 639405 | — | 3 秒失敗（腳本截斷，`bash -n` 沒擋住投遞） | 作廢 | 之後一律 `bash -n` 過才投 |
| 10-30 | M14 | 639410 | 共置干擾拆通道 | 主通道是 GPC 頻寬埠（triad：分散 +137% vs 集中 +77%） | 有效 | — |
| 10-30 | M15 | 639447 | 兩個頻寬型 tenant | GEMV 共用 GPC −18%；MoE 都撞 HBM 總量 | 有效 | — |
| 10-30 | M16 | 639457 | 擺放轉折點 vs prefill 記憶體強度 | 全部分散勝（−10%～−20%） | 有效 | — |
| 10-30 | M17 | 639491 | 轉折點，triad＋間隔 | 轉折點 ≈ 鄰居 2.3 TB/s | 有效 | — |

## B. 真實 serving 實驗 S1～S37、MP1／MP2、Q1（H200 單卡）

日期：S1～S4 是帳本表明寫的 10-30；S5～S24 依段落位置落在 10-30～10-31（帳本沒有逐列寫日期）；S25～S35 依 `docs/summary.md` 的節標題是 10-31，S35 的更正是 11-01；S36、S37 未列日期。

| 日期 | 代號 | job | 做了什麼 | 結果一句 | 狀態 | 更正 |
|---|---|---|---|---|---|---|
| 10-30 | S1 | 639652 | SGLang Qwen3-4B 在 shim3 下 | serving 可跑；vGPU＋graph ITL 46 ms | 有效 | — |
| 10-30 | S1b | 639663 | shim4（graph launch 重導） | ITL 11.9 ms | **更正** | S1c：重播的 graph 跑在 132 SM ⇒ S1b 其實是整卡 |
| 10-30 | S1c | 639846 | graph 是否被分區限制 | 重播的 graph 沒被限制 | 有效 | — |
| 10-30 | S1d | 639857 | shim6（在 vGPU 內擷取） | graph 限制成功（32 SM），但 SGLang＋graph 卡死 | 有效 | — |
| 10-30 | S2、S2b、S2c | 639945、639962、640023 | SGLang pdmux＋GPC 擺放 | 補兩個屬性 bug 後 pdmux 跑通 | 有效（n=1） | — |
| 10-30 | S3 | 640030 | pdmux 三種擺放 × 3 輪，in 2048／out 512 | **無差異**（ITL 18.05／18.26／18.37） | 有效 | — |
| 10-30 | S4 | 640071 | 同上，短序列 | **無差異** | 有效 | — |
| 10-30 | Q1 | 640075 | qwen 的 DeepGEMM MoE 擺放 | 硬體本來就把小 grid 分散到 8 GPC，qwen 沒有改進空間 | 有效 | — |
| 依段落 10-30 | MP1 | 640845 | MPS SM 百分比 vs Green Context | MPS 在這次配置下沒有 GPC 時脈耦合（成因未驗證）；頻寬接近分散 | 有效（一種配置、一個節點） | — |
| 依段落 10-30 | S5 | 640869 | pdmux prefill 准入控制（budget） | 真實同卡 PD 85% 時間撞 700 W；budget 不是功耗旋鈕 | 有效 | — |
| 依段落 10-30 | S6 | 640951 | — | 節點異常（hgpn010），無結果 | 作廢 | 之後排除該節點 |
| 依段落 10-30 | S7 | 641006 | 30B MoE 的 GPC 擺放＋decode step 拆解 | 擺放沒差；ITL 尾巴來自 CPU 鎖步迴圈（prefill 佔住 scheduler 約 68 ms） | 有效 | — |
| 依段落 10-30 | S8、S8b | 641994（失敗）、642022 | 解耦 pdmux 迴圈 | ITL p99 73.7 → 19.3 ms，輸出逐 token 相同 | 有效 | — |
| 依段落 10-30 | S9 | 642612 | 高負載同卡 PD | 高負載時瓶頸回到 GPU，解耦與鎖步幾乎一樣 | 有效 | — |
| 依段落 10-30 | S10 | 642890 | 高負載 decode step 拆解＋擺放 | 有 prefill 時 decode GPU 時間 +69～82%；擺放仍無差 | 有效 | 「超出」混了 SM 變少，S11 拆開 |
| 依段落 10-30 | S11 | 643271 | 分開「SM 變少」與「被干擾」（ABBA） | SM 132→64 +29%、共置干擾 +26%（主要是記憶體類） | 有效 | — |
| 依段落 10-30 | S12 | 643531 | 分區 vs 優先權共享 vs 時間混批次（n=1） | 不分區＋decode 高優先權 stream 勝過分區（ITL p50 −15%） | 有效，S12b 重現 | 照論文 SLO 重算：每請求平均 TPOT pd_prio 21.5 vs chunk8k 29.5 ms，達標 100% vs 20%（repo `results/643531/rescore_paper_slo.txt`） |
| 依段落 10-30 | S12b | 643962 | 重複 S12（ABBA） | 優先權勝過分區重現 | 有效 | — |
| 依段落 10-30 | S13 | 643938 | 真實多租戶（兩程序、MPS） | 不隔離是災難；MPS 優先權幾乎沒用；SM 切分擋不住頻寬 | ITL 有效 | **TTFT 跨 arm 比較受 prefix cache 污染**（S16 發現），以 ITL 為準；S13b 重跑重現 |
| 依段落 10-30 | MP2 | 643961 | 多租戶隔離方式 × 通道 | MPS client priority 跨程序完全無效；分區擋 SM 佔用、擋不住頻寬與功耗 | 有效 | — |
| 依段落 10-30 | S14 | 644080 | hypervisor 端頻寬／功耗 balloon | A 拉回接近單獨，B 付 41～53% | 有效（TTFT 同受快取污染） | 前例：TGS（NSDI'23） |
| 依段落 10-30 | S15 | 644240 | 依通道配對節流 | 負結果：分類別節流對 B 沒好處（同 stream 串行） | 有效（TTFT 同受快取污染） | — |
| 依段落 10-30 | S16 | 644309 | — | prefix cache 命中，A 沒做 prefill | 作廢 | — |
| 依段落 10-30 | S13b／S14b 第一次 | 644364／644365 | — | hgpn007 節點異常，TIMEOUT | 作廢 | — |
| 依段落 10-30 | S16b | 644351 | — | 請求超過 context，server 全拒但 bench 算成功 | A 側作廢（B 側有效） | job 加 `rejected_in_log` 檢查 |
| 依段落 10-30 | S16c | 644507 | 關快取、MPS 50／50，A＝prefill 為主、B＝GEMM | **SM 已切開，A 仍慢 90%**；黑盒 power balloon 把 A 拉回 +10～14%，B −58% | 有效 | — |
| 依段落 10-30 | S13b／S14b | 644508、644509 | 無 prefix cache 重跑 | 結論重現 | 有效 | — |
| 依段落 10-30 | S17 | 644597 | shim8 graph 計時 | A 本身慢 10 倍 | **撤回，改「未定」** | 同特徵（啟動 441 s）很可能是節點 HW 降頻，不是 shim8 |
| 依段落 10-30 | S18 | 644652 | per-launch pacing | 多 kernel 租戶爆炸（A 197 ms → 17 s） | 取消 | 改 duty-cycle gate |
| 10-30 17:45 | S18b 第一次 | 644701 | — | 閒置 reasons 0x88（HW slowdown＋power brake） | 作廢 | 之後每個 job 開頭健康檢查 |
| 依段落 10-30 | S18b | 644993（帳本「節點硬體降頻」段寫重送＝644961；repo `results/` 只有 644993） | 三種功耗隔離語義（暫停探測歸屬） | 輕載三種都有效，份額最好；重載時暫停探測有系統偏差 | 輕載有效 | 歸屬改為 S18d 的活動量 RLS |
| 依段落 10-30 | S19 | 646856 | shim11 虛擬 DVFS 單元測試 | runtime 敏感度只在時脈有變動時學得到；虛擬 DVFS 省的功耗比真降頻少 | 有效 | — |
| 依段落 10-30 | S18c | 646883 | H200 上虛擬 DVFS 當功耗致動器 | 歸屬顛倒（A 452 W、B 44 W） | 取消 | H200 功耗隔離改用 duty cycle |
| 依段落 | S18d | 647103 | 三種語義，活動量 RLS 歸屬 | 份額＋可借用最平衡（B 拿 95～97% 份額） | 有效 | — |
| 依段落 | S20、S20b | 647837、647886 | 和 TGS 型（效能回饋）正面比較 | TGS 型保護 A 最好 | **更正** | S24：同致動器同下限時打平，「TGS 較好」是舊控制器的假象 |
| 依段落 | S21 | 647939 | 兩個延遲敏感租戶 | launch 端 duty cycle 壓不住 LLM 功耗；RLS 在相似租戶時共線 | 有效（機制失效，不比語義） | — |
| 依段落 | S22 | 648024 | 兩個對稱 microbench 租戶 | 沒有需要保護的干擾，任何控制都只造成損失；RLS 不對稱且漂移 | 有效 | — |
| 依段落 | S21b | 648025 | GPU 端致動器 | 致動器有效，但被節流方佇列崩潰 | 有效 | 下一步改依 kernel 類別歸屬 |
| 依段落 | S23 | 648118 | 功耗歸屬 vs 效能回饋，兩者都雙向 | 依類別歸屬修好可辨識性（184／181）；雙向 TGS 冤枉 B（×2.9） | 有效 | 份額力道太強，見 S23b |
| 依段落 | S23b | 648484 | v12：超標＝時脈掉 >3%、比例份額 | 功耗訊號不碰沒吃功耗的一方（重現） | 有效 | — |
| 依段落 | S23c | 648782 | 加節流下限 0.88 | 「份額兩情境兩租戶都勝」 | **更正** | S23d：兩邊下限不同（TGS 0.25、份額 0.88）造成誇大 |
| 依段落 | S24 | 649200 | 公平的單向比較 | 功耗優先權 ≈ 單向 TGS | 有效 | — |
| 依段落 | S23d | 649513 | 公平的雙向比較（同下限） | 兩者懲罰的對象不同：TGS 懲罰無辜的 B，份額懲罰超用的 A | 有效 | — |
| 10-31 | S25 | 650586、650617、650615、650616 | 統一控制器（none／perf／power／hybrid） | hybrid 的價值是不亂動，不是保護力更強 | 有效（每組 n=2） | 650583～585 同落一節點、`/dev/shm` 撞名互相覆寫，作廢 |
| 10-31 | S26 | 650706 | B@3 那 33% 的來源 | 不是 CPU、時脈只掉 3%；頻寬最可能（未直接證明） | 有效 | — |
| 10-31 | S27 | 650722 | 同時 vs 輪流 | 輪流讓時脈回升但 E2E ×5～×16 | 暫停（實作折扣未排除） | — |
| 10-31 | S28 | 650750 | 預算 500 W | 平均守得住，1 秒窗口只守住約一半 | 有效 | 與 S30 不可重現，S31 查出是全壓策略不穩 |
| 10-31 | S29 | 650751 | 批次份額與計量 | 兩個飽和租戶下類別 RLS 不可信；P0 使絕對能量誤差 ±40% | 有效（收尾 TIMEOUT，資料完整） | — |
| 10-31 | S30 | 650821 | solo 歸屬與預算基準 | 「歸屬讓 A 快 6 倍以上」 | 有效 | 來源未說明是否受 11-01 S35 更正同型影響 |
| 10-31 | S31 | 650840 | 預算 500 W，同節點三輪 | 只壓最大用量者三輪 ±4%；全壓不穩是 S28 vs S30 差 4 倍的來源 | 有效 | — |
| 10-31 | S32 | 651997 | 單獨跑的 J/launch | 每次 launch 能量穩定；只用未撞上限窗口回歸會偏 | 有效（超時，第二輪不全） | — |
| 10-31 | S33、S34 | 652141、652142 | 帳本與閉迴路 | 控制器撞名當掉 | S33 全部、S34 ledger 臂作廢；S34 其餘臂有效 | — |
| 10-31 | S34 有效臂 | 652142 | 500 W，A@6＋重 GEMM | 同 job 下歸屬比不歸屬快約 55 倍 | 有效 | 來源未說明是否受 S35 更正同型影響 |
| 10-31 | S33b、S33c | 652320、652517 | launch 帳本 | 收斂後份額誤差平均 2.7 pp（最大 13.7，n=33） | 有效 | 「A 約佔 20%」更正為約 35% |
| 10-31 | S34b、S34c | 未列 | 帳本閉迴路 | 「帳本因探測較差」 | **更正** | S35：未證實，歸屬較準本身會改變壓誰 |
| 10-31 | S35 系列 | 655033、655705、659718、660352、660822（另 656590 節點故障） | 預算控制（A 不被壓＋一步控制律） | S35e：平均功耗相同時「A 快約 70 倍」 | **更正** | 11-01：這是**優先權 vs 全壓**，不是歸屬的效果；全壓用 spin 做，不代表硬體功耗上限 |
| 未列 | S36 | 661585 | 外部成本矩陣 | 外部成本不對稱；最大用量者不一定最值得壓（n=1） | 有效（TIMEOUT，第二輪不全） | AH 原定當負控制，實際 74～82% 窗口觸發功耗旗標，控制不成立 |
| 未列 | S37 | 661929、662302、662631、662965 | LLM 的 VRAM 追蹤 | 負載中幾乎每步引用全部配置，預測式換頁沒有選擇空間 | 只有 662965 有效 | 線暫停 |

## C. mini（AMD Radeon 8060S，gfx1151，可鎖頻）

無 job id。原始輸出在 repo 的 `mini/`。

| 日期 | 實驗 | 做了什麼 | 結果一句 | 狀態 |
|---|---|---|---|---|
| 10-30 晚 | 真實降頻基準 | 用 `vp-gpuclk` 鎖 2900／2000／1200／800 MHz | FFMA ∝ 1/f；triad 不變；llama-bench pp 降 49%、tg 降 13%（1200 MHz） | 有效 |
| 10-30 晚 | 保真度曲線 | 依敏感度拉長 vs 全部拉長 vs duty cycle | 依敏感度誤差 3～9%（一律略慢）；duty cycle 形狀完全不同 | 有效 |
| 10-30 晚 | serving 保真度 v1／v2 | key＝kernel vs kernel×grid | v1 過度拉長；v2 吞吐與 ITL 誤差 2～8% | 有效 |
| 10-30 晚 | runtime 敏感度 v3～v5 | hypervisor 端校正窗口，丟窗口邊緣 | v5：TTFT p50 +7%、ITL p50 +10% | 有效 |
| 依段落 | 保真度總表（vp_hshim6） | Llama-1B、Qwen-3B × 三個目標時脈 | 吞吐 0.3～3%；ITL 中位數偏慢 4～10%；「近似保真，不是等價」 | 有效 |
| 依段落 | 共置（HSA_CU_MASK） | GPU 租戶間、CPU→GPU | GPU 間沒有功耗干擾、頻寬干擾很重；CPU 滿載讓 GPU FFMA +68% | 現象有效；**瓦數更正**：`sim/README.md` 指出這張表的「GPU W」其實是**整顆封裝（PPT）功耗**，不是 GPU 功耗 |

## D. 分 SM 調頻模擬器（mini 量測，Python 模型）

| 日期 | 項目 | 結果一句 | 狀態 |
|---|---|---|---|
| 2026-11-01 前 | 第一輪（PREREG） | G1、G2 過；G3 方向不符 15/58＝25.9%（門檻 25%）觸發停止；G4 不過；15 格全是 gemm 類「實際變慢、模型不變慢」 | 未通過 |
| 2026-11-01 前 | 第二輪（PREREG2，Bubble-Up 式 v2） | G1～G3 過；G4 鄰居節流 12 格中 6 格超標 | 有條件（閘門形式看過第一輪資料，已知洩漏） |
| 2026-11-01 | 第三輪（PREREG3，v3，全新節流資料） | G1～G3 過；G4 每租戶時間 4/112、每格功耗 7/60 超標 | 未通過，依事前規則停 |
| 2026-11-01（計畫）、11-23（更正） | 步驟 4（探索性）＋實測錨點 | 獨立時脈 vs 共用時脈整顆 DVFS 中位數 0；計入硬體代價轉負 | 探索性，不可當定量結論 |

舊紀錄寫「步驟 4 沒做」（11-01）；11-23 的 `sim/README.md` 開頭已更正為「以探索性做了」。細節見模擬器頁。

## E. 同卡 PD 量測閘門 PD-M1～PD-M4 與續作（H200 單卡，2026-11-23）

全部單卡、billing=4、`--no-requeue`、中性 job 名，投 `8gpus` 分割區。

| job | 節點 | 做了什麼 | 狀態 |
|---|---|---|---|
| 846431 | — | 第一次 smoke（dev 分割區） | 取消：dev 的 QOS 現在要求 ≥16 GPU，單卡 job 卡在 `QOSMinGRES` |
| 846437 | hgpn004 | ncu 權限與 M4 試跑 | pdm 部分失敗（req slot 不足），已修 |
| 846450 | hgpn013 | — | 7 秒後取消（`--export` 把含逗號的參數切壞） |
| 846451 | hgpn013 | 第一次完整 PD-M1～M3 | **作廢**：單次 sleep 的 queue-ahead 失效，量到的是約 37 ms 的 launch 下限 |
| **846452** | hgpn013 | **PD-M4** ncu | 有效 |
| 846469 | hgpn001 | `set_sync_debug_mode` 找 sync | torch 層沒有同步 op，與 launch queue 背壓一致（推論） |
| 846479 | hgpn001 | 分段 queue-ahead smoke | 有效 |
| **846488** | hgpn001 | **PD-M1～M3 完整量測** | 有效，SM 全程 1,980 MHz |
| 846524、846525 | hgpn022 | PD-M4 重複 2、3 | 有效（三次讀入倍數完全相同） |
| 846587、846588 | — | 續作 smoke（30B art、8B m1art） | 通過 |
| 846598 | hgpn007 | 30B attention fused vs split；MoE 重放 | attention 部分有效；**MoE 重放作廢**（換算 >5.8 TB/s，超過 HBM 峰值，event 漏掉部分工作） |
| 846599 | hgpn007 | dense Qwen3-8B-FP8 的 M1＋attention 拆解 | 有效（hgpn007 曾有 HW brake，這兩趟閒置 reasons=0x1、量測期間 reasons=0） |
| 846615 | hgpn001 | 30B 完整 forward 內強制 MoE config | 有效 |

SU：15 個 job 合計約 19.7 SU（第一批 10.9、續作 8.8；repo `README.md` 寫的「約 8.6 SU」只算 846437～846488，兩者不矛盾）。

## F. pd mini baseline（2026-11-24 完成）

> [!superseded] 2026-11-24 取代「進行中、placeholder 空」的舊版本：計分數字已寫入 repo `pd/README.md`。

llama.cpp（llama-server）在 mini 上，SCOREBOARD v1（k=7.5、90% 達標），單位 req/s（rep1 / rep2）：

| 負載 | 最強組態 | goodput | 備註 |
|---|---|---|---|
| (a) 輸入 2048／輸出 256 | `np16 -b 2048 -ub 2048` | 0.337 / 0.370 | 下界（np 8～16 之間沒掃）；兩輪散布大於兩臂差 |
| (b) 輸入 512／輸出 512 | `np32 -b 512 -ub 512` | 0.552 / 0.552 | TBT 容量在刀口上（P99 420 ms，門檻 425 ms） |
| (c) ShareGPT 型 | 無有效 baseline | — | non-unified KV 下病態，要重掃 |

機制前提（已證）：
- **HIP stream priority：** 只排序，不搶佔，保護不了 decode。
- **雙 context、共用一份權重：** GPU 上確實同時執行（98% 重疊）。decode 慢 ×1.35，prefill 慢 ×1.7～1.8。
  - 預設設定下 decode 會間歇被餓死（一步慢約 16×）。設 `GPU_MAX_HW_QUEUES=16` 後 6/6 次正常，機制未查。
- **雙行程＋`HSA_CU_MASK`：** 比不切 CU 更差。decode 慢 ×2.4～2.9（不切是 ×2.0），主因是共用記憶體頻寬。
- **KV 跨 context 搬移：** 可行，2048 token 約 13 ms，logits 逐位元相同。

能拿回的空間只是推估：(a) +10～30%，(b) +45～60%。其中混有一段沒解釋的 llama-server 開銷，不能全算給同卡 PD。

## G. PD-A0 與不同步並行（H200 單卡，Qwen3-30B-A3B FP8，2026-11-24）

> [!superseded] 2026-11-24 深夜被 H 節取代：「pd_prio −19%」是上游 pdmux 原樣（prefill 走 eager）的數字；S0 之後的系統見 H 節與 [[2026-11-24-same-gpu-pd-on-h200-beats-colocate-only-for-long-prompts-or-tbt-tail-slos-and-the-two-spend-about-the-same-energy-per-request]]。

細節在 repo 的 `pd/A0.md` 與 `pd/MEASURE.md`「不同步並行」兩節。數字是 tight 90% 達標的最大 rate（req/s），各臂都套本機 tune 的 MoE config。

| 臂 | (a) 2048／256 | (b) 512／512 |
|---|---|---|
| chunked 8192（SGLang 預設 colocate） | 13.42 | 15.75 |
| **mixed-chunk 4096（最強 baseline）** | **17.20** | **17.43** |
| pd_prio（上游 pdmux 原樣） | 13.80～13.95（比最強 −19%） | <6（過不了 TTFT） |

- **pd_prio 輸的主因（已證）：** pdmux 的 prefill 走 eager，每次約 82 ms CPU，solo TTFT 是 chunked 的 2.3～5 倍。被 decode 優先權擠掉的 ≤12 ms（推論）。
- **(b) 的上限：** 所有臂都撞到 `--max-running-requests 128`。
- **不同步並行（已證）：** 修好 graph 的兩個陷阱後，decode 48 SM／prefill 84 SM 並行，decode 慢 28～39%，prefill 慢 19～26%。兩邊各自除以整卡單跑再相加只有 1.00～1.13，約等於整卡輪流跑。干擾來自共用的記憶體系統。
  - 陷阱一：[[a-cuda-graph-captured-on-an-ordinary-stream-ignores-the-green-context-sm-partition-when-replayed-into-it]]
  - 陷阱二：[[two-cuda-graphs-sharing-one-graph-memory-pool-crash-with-illegal-memory-access-when-replayed-concurrently-on-two-streams]]
- **方向（使用者 11-24 定）：** 先組 S0，把 MuxWise／Bullet／semi-PD／DuetServe／Nexus 的優勢集合起來，至少打平最快的，再加我們的分開調參優化。計畫在 repo 的 `pd/ARCH_PLAN.md`「S0」節。

## H. S0 之後：round H～K、decode kernel、P6、能量（H200，2026-11-24）

結論頁：[[2026-11-24-same-gpu-pd-on-h200-beats-colocate-only-for-long-prompts-or-tbt-tail-slos-and-the-two-spend-about-the-same-energy-per-request]]。彙整在 repo 的 `pd/REPORT.md`（草稿，三項補證進行中），細節在 `pd/A0.md`、`pd/MEASURE.md`、`pd/ENERGY_MODEL.md`。

## 每列數字的出處
- A、B、C：repo 的 `README.md` 對應段落（以 job id 或段落標題搜尋）。
- D：`sim/README.md`、`sim/compare3.out`、`sim/anchor.json`。
- E：`pd/MEASURE.md` 的「job 一覽」與「續作」。
- F：`pd/README.md`、`pd/data/`。
- G：`pd/A0.md`、`pd/MEASURE.md`、`results/a0/`。
- H：`pd/REPORT.md`、`pd/ENERGY_MODEL.md`。
