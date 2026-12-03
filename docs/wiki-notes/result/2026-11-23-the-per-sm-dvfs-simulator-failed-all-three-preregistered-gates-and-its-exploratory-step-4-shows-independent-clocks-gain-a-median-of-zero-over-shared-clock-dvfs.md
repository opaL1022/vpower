---
id: 2026-11-23-the-per-sm-dvfs-simulator-failed-all-three-preregistered-gates-and-its-exploratory-step-4-shows-independent-clocks-gain-a-median-of-zero-over-shared-clock-dvfs
problem: vm-final-per-sm-dvfs
kind: result
aliases: [vpower-sim, per-sm-dvfs-simulator, vpower-prereg]
tags: [vpower, mini, amd, gfx1151, dvfs, simulator, preregistration, negative-result]
updated: 2026-11-23
confidence: medium
confidence_note: "閘門判定是一手、事前凍結（sha256 核對一致）；步驟 4 的數字來自未通過驗證的模型，只能當探索性。mini 是 APU（CPU／GPU 共用功耗與 DRAM），不外推到 H200。"
---

# 分 SM 調頻模擬器三輪預註冊閘門都沒過；探索性的步驟 4 顯示獨立時脈相對共用時脈整顆 DVFS，中位數增益是 0

出處：vPower repo（`opaL1022/vpower`）的 `sim/README.md`（方法、三輪閘門）、`sim/STEP4_PLAN.md`（步驟 4 計畫）、`sim/compare3.out`、`sim/anchor.json`（步驟 4 與錨點）。

這頁回答原始題目（[[vm-final-per-sm-dvfs]] 的 11-13 版本）：「如果每個 SM 分區能獨立調頻調壓，同瓦數下比共用時脈好多少？」答案是**目前沒有可信的數字，探索性估計接近 0**。

## 方法

- 用 Python（只用標準庫）模擬一張 GPU，每個分區可獨立調頻調壓（真實硬體做不到）。
- 校正與驗證都在 mini 上量：AMD Radeon 8060S，40 CU，可用 root 腳本 `vp-gpuclk` 鎖頻。
- 三種 microbench kernel：ffma、triad、gemm（另有 g2k 變體）。CU mask（`HSA_CU_MASK`）切分區。
- 時間模型 t＝a/f＋b；功耗模型含閒置、忙碌比、頻寬項與每 CU 的動態項 c·cu·φ(f)。
- **電壓沒有量**：`vddgfx` 一律讀 0，V-f 曲線全是從功耗曲線推論（knee 2000 MHz 以下 V=0.64，往上線性到 2900 MHz 的 1.0）。
- 感測器注意：`power1_average`（PPT）是**整顆封裝**，不是 GPU；GPU 閒置、32 個 CPU 執行緒時就讀 124.6 W。階躍 t90 約 2.3 s，每格 12 s、丟前 5 s。

## 三輪預註冊閘門

每輪都先寫 PREREG、凍結校正參數與程式的 sha256，看驗證資料之後才比對。

| 輪 | 模型 | G1 時間 MAPE ≤25% | G2 功耗 MAPE ≤15% | G3 方向不符 | G4 空轉／鄰居節流 | 判定 |
|---|---|---|---|---|---|---|
| 1（PREREG） | v1 | 14.6%（過） | 9.2%（過） | **15/58＝25.9%**（門檻 25%，觸發停止） | 不過 | 未通過 |
| 2（PREREG2） | v2（Bubble-Up 式：只量敏感度與壓力） | 10.8%（過） | 8.1%（過） | 2/81＝2.5%（過） | 12 格中 6 格超過時間標準（最大 78%） | 有條件 |
| 3（PREREG3） | v3（空轉是固定微秒數） | 7.9%（過） | 8.0%（過） | 7/110＝6.4%（過） | 每租戶時間 4/112、每格功耗 7/60 超標 | **未通過，依事前規則停** |

觀察與要照實看的地方：
- **第一輪的 15 格全是同一種錯**：gemm 類共置時實際明顯變慢，模型預測幾乎不變慢（例如 gemm+gemm 實測 +107%／+109%，模型 0%）。兩個 gemm 的頻寬加起來遠低於 DRAM 容量，所以「共用頻寬總量」模型判定無競爭。共用快取（GL2）互相污染是**假設**，沒有驗證。
- **G3 只差 0.9 個百分點**。若事後剔除一個異常租戶會變成 24.6%「有條件通過」。這個剔除是看完結果才想到的，**沒有採用**。
- **第二輪閘門比第一輪容易**：模型形式是看過第一輪資料和診斷才定的（已知洩漏）。G4 失敗後，事後把空轉改成「週期＝被拖慢的 kernel 時間＋固定空檔」，同一批 12 格 MAPE 從 25.1% 降到 6.4%，但這是看過結果才改的，所以第三輪用全新資料重驗，結果仍未通過。
- 第三輪沒有放寬標準，也沒有重調參數。

**三輪都驗不到的東西**：獨立時脈本身。共置的校正與驗證都是同頻；跨頻組合、穩壓器效率、跨時脈域代價全是外推或假設。

## 不靠模型的實測：整顆 DVFS 是否比空轉省電（單租戶）

同 kernel，2900 MHz＋空轉 vs 吞吐不低於它的最低鎖頻格：ffma 省 19.5%、triad 省 23.3%、gemm 省 9.4%（整顆 PPT）。低工作比時空轉看起來較省，但**這個比較不公平**（鎖頻格吞吐高很多、host 全程輪詢多約 15 W），不能解讀成空轉比較好。這是**共用時脈的整顆 DVFS**，不是分區 DVFS。

## 步驟 4（探索性，2026-11-23 更正）

> [!superseded] 2026-11-23 的 `sim/README.md` 開頭更正：11-01 的「步驟 4 沒做、`compare.py` 沒跑、沒有分區 DVFS 多好的數字」已過時。之後以「探索性」做了步驟 4（`compare3.py`），先用實測錨點核對，再用殘差估誤差帶。模型仍未通過驗證。

### 實測錨點核對（`sim/anchor.json`，`data/diag/a1`）

錨點量的是兩種**都能在真硬體上做**的策略：共用時脈整顆 DVFS（鎖頻、不空轉）vs 2900 MHz＋空轉。6 組 kernel 對 × 4 個預算（0.9／0.75／0.6／0.45 × 該組合不空轉時的功耗），每格 3 趟、順序打亂。

| 組合 | 預算 0.9 | 0.75 | 0.6 | 0.45 |
|---|---|---|---|---|
| ffma+triad（實測／模型增益，%） | 10.0／14.0 | 31.8／41.6 | 63.3／81.5 | 89.9／122.8 |
| ffma+gemm | 10.2／11.3 | 31.8／34.0 | 57.5／66.3 | 96.1／110.7 |
| triad+gemm | 5.5／8.2 | 23.8／32.4 | — | — |
| gemm+gemm | 16.3／10.0 | 35.9／31.2 | — | — |
| triad+triad | 10.1／10.4 | 33.3／39.3 | — | — |
| ffma+ffma | 5.6／12.2 | 17.0／36.5 | 29.8／71.6 | 58.5／120.5 |

- 計入的 18 格**沒有方向相反**（依事前規則不必停）。
- 模型多半**偏樂觀**：18 格中 16 格模型增益大於實測，只有 gemm+gemm 兩格偏低（−6.3、−4.7 pp）。
- **最大高估 62 個百分點**（ffma+ffma 預算 0.45：實測 58.5%、模型 120.5%）。

### 獨立時脈 vs 共用時脈（`sim/compare3.out`）

- 36 格（9 組合 × 4 預算）中，只有 4 格判「較好」，增益 4～6%：ffma+triad 預算 0.9（4.2%）、0.75（5.2%）、0.6（6.3%），以及 ffma+gemm 0.9（4.9%）。其餘「無法區分」或「無法判定」。
- 敏感度基準（n=18 格）：平均 +0.9%、**中位數 0**、最大 5.2%。（來源寫「全部 18 格」，哪 18 格的篩選在 `compare3.py`，這裡照引。）
- 只看 f≥2000 MHz：只剩 ffma+gemm 0.9 一格「較好」。
- **計入硬體代價就轉負**：穩壓器 82%＋跨時脈域 5%＋調頻損失 1% 時平均 −6.1%（中位數 −4.9%）；76%／10%／5% 時平均 −11.8%（中位數 −10.8%）。這些代價值多為假設或二手來源（穩壓器 76～82% 出自二手報導，可信度低）。
- 大的增益（中位數約 +50%）只出現在「獨立時脈 vs 空轉」，但這部分**共用時脈整顆 DVFS 就已經拿到**（錨點表）。

## 為什麼不能當證據

1. 模型沒通過任何一輪的逐格閘門。
2. 錨點核對的是「共用時脈 DVFS vs 空轉」，**獨立時脈本身完全沒有實測錨點**。模型在有錨點的地方就已高估最多 62 pp。
3. 僅有的正增益（4～6%）小於模型在同類格子的誤差，而且一計入任何硬體代價就消失。
4. mini 是 APU，CPU 與 GPU 共用功耗與 DRAM；只有三種 microbench、沒有真實 LLM；時間模型是穩態、不含調頻暫態。

## 對老師 11-23 第 1、2 點的回答

（老師三點建議是使用者轉述，記在 vPower repo 的 `docs/2026-11-23-professor-feedback.md`。）

- **第 1 點：只用 SM 分配就能解決時，獨立調頻的優勢在哪？** 依這份探索性結果，**幾乎沒有**。中位數 0；能分辨的增益只有 4～6%，且只在 ffma（時脈綁）配 triad／gemm 的組合；計入硬體代價後平均轉負。大部分「省電」來自「降頻 vs 空轉」，共用時脈的整顆 DVFS 就拿得到。
- **第 2 點：模擬要證明有意義，而且難以讓人信服。** 同意。三輪預註冊閘門都沒過；獨立時脈沒有任何硬體錨點；有錨點的地方模型偏樂觀。在現有條件下（沒有可獨立調頻的硬體），這個模擬撐不起定量主張。
- 第 3 點（建議改做同卡 PD 分離）見 [[vm-final-per-sm-dvfs]] 的轉向說明與 [[2026-11-23-same-gpu-pd-scoreboard-v1-is-frozen-and-the-architecture-plan-runs-a0-to-a5-with-dsm-and-tma-last]]。

## 相關

- 方法源頭（11-13 設計）：[[2026-11-13-emulate-per-sm-dvfs-with-spatial-partitioning-plus-sensitivity-stretch-and-model-power-with-v-squared-f]]
- 文獻（只有模擬器做分區電壓）：[[2026-11-13-per-sm-dvfs-literature-only-simulators-do-per-partition-voltage-and-real-hardware-work-scales-the-whole-gpu]]
- 虛擬降頻（整卡）：[[to-emulate-a-lower-gpu-clock-in-software-stretch-each-kernel-by-its-own-clock-sensitivity-a-duty-cycle-does-not-look-like-dvfs]]
