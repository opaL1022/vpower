---
id: 2026-11-13-emulate-per-sm-dvfs-with-spatial-partitioning-plus-sensitivity-stretch-and-model-power-with-v-squared-f
problem: vm-final-per-sm-dvfs
updated: 2026-11-13
confidence: low（設計草案，尚未實作；API 細節標了未查證的要先驗）
---

# 模擬 per-SM 調頻：空間分割決定 SM 歸屬、依敏感度拉長模擬變慢、功耗用 V²·f 模型算

> 2026-11-13 主 session 草擬。延續 [[to-emulate-a-lower-gpu-clock-in-software-stretch-each-kernel-by-its-own-clock-sensitivity-a-duty-cycle-does-not-look-like-dvfs]]（整卡虛擬降頻，誤差 2–10%），改成每個 SM 群各自一個頻率。
> 選題理由見 [[2026-11-13-per-sm-dvfs-beats-gpu-live-migration-as-a-final-project-because-real-hardware-cannot-do-it-and-a-virtual-dvfs-shim-already-exists]]。

## 核心研究問題

在固定功耗上限下，per-SM 調頻比「只做空間分割」多帶來多少效能或節能？哪種負載組合受益最大？

根據：降頻只拖慢運算綁 kernel。敏感度 s：量化 matmul 0.75、flash attention 0.78、decode matvec 0.05～0.25（上述 wiki 頁 `:35`）。整卡只能一個頻率；per-SM 可讓記憶體綁那群跑低頻，把功耗讓給運算綁那群。

## 四層架構

```
 租戶 A（例如 prefill）       租戶 B（例如 decode）
      │ LD_PRELOAD shim            │ LD_PRELOAD shim
      ▼                            ▼
 ┌──────────────────────────────────────────────┐
 │ 2. 時間層：每個 kernel 後插 spin，模擬 f_i     │
 │ 1. 空間層：stream 綁到某一群 SM（TPC／CU mask）│
 └──────────────────────────────────────────────┘
      ▲ 每個 epoch 下發 (SM 分配, f_i)    │ 回報 kernel 時間、吞吐
 ┌──────────────────────────────────────────────┐
 │ 4. 控制層（虛擬 governor／hypervisor）         │
 │ 3. 功耗模型：各群 (f_i, V_i, 活動量) → 虛擬功耗 │
 └──────────────────────────────────────────────┘
          真實 GPU（實體時脈鎖在固定 f_max）
```

### 第 1 層：空間分割

| 工具 | 平台 | 粒度 | root | 狀態 |
|---|---|---|---|---|
| libsmctrl | NVIDIA 2013 年後 | TPC（2 SM） | 不用 | RTAS'23 論文首頁已讀；GitHub `JoshuaJB/libsmctrl` 回 404，程式碼位置待找 |
| CUDA green contexts | NVIDIA，CUDA 13.1 runtime | CC 9.0 最少 8 SM、8 的倍數 | 不用 | 官方文件已讀；明寫不保證併行 |
| MIG | A100／H100／H200 | GPC，固定組合；連 L2 與記憶體頻寬一起切 | 設定要管理員 | 各 instance 共用時脈（論壇回覆，非官方） |
| `hipExtStreamCreateWithCUMask` | AMD ROCm | CU | 不用 | 未查證 |
| MPS active thread % | NVIDIA | 只限數量 | — | 不能指定 SM，不適用 |

### 第 2 層：時間拉長

```
攔截 cuLaunchKernel（三個坑見 [[to-intercept-every-cuda-13-kernel-launch-with-ld-preload-hook-versioned-dlsym-and-the-cugetprocaddress-self-lookup]]）
  1. 原樣送出 kernel
  2. t = T[kernel 名稱 × grid]  ← 在「該分區、原生頻率」下量
     s = S[kernel 名稱]
  3. 同 stream、同 mask 送 spin：長度 = t × s × (f_max / f_i − 1)
```

- t 要在分區內量，不能用全卡時間。
- spin 必須綁同一個 mask，否則佔用別人的 SM。
- 同一分區有多個 stream 時，spin 要佔滿分區才符合「整群變慢」。
- s 的來源：離線真實鎖頻（root）／執行時校正窗口（原 wiki 頁 `:37-41`，要丟窗口邊緣樣本）／roofline 推估（粗）。
- 記憶體時脈不降：s 只反映運算部分，自動處理。

### 第 3 層：功耗模型

```
P = P_static + Σ_i n_i × [ P_idle(V_i) + a_i × k × V_i² × f_i ] / η_IVR + P_mem(頻寬)
```

| 符號 | 來源 |
|---|---|
| n_i（SM 數） | 控制層決定 |
| a_i（忙碌比例） | kernel 時間佔比或 DCGM SM activity |
| V(f) | 假設曲線 → 必做形狀敏感度分析 |
| k、P_static、P_mem | 全卡同頻、對真卡各鎖頻點的功耗讀數擬合 |
| η_IVR | 參數掃描，求損益平衡點 |

對外提供虛擬 NVML 式介面（每群虛擬時脈與功耗）。

### 第 4 層：控制層

每個 epoch（10–100 ms）：讀吞吐、SLO、各 kernel 的 s → 在 P ≤ P_cap 下決定 (n_i, f_i) → 寫共享記憶體，shim 下一個 kernel 起套用。
策略對照：靜態平分／整卡同頻（baseline）／只分割不調頻／貪婪（低 s 先降頻）／最佳化／回授（功耗 PI 控制）。可另模擬 DVFS 切換延遲。

## 必處理的坑

真實 GPU 自己會 boost：插 spin 造成空檔時時脈被拉高（H200：1,423 → 1,925 MHz，原 wiki 頁 `:45`），會抵銷模擬的降頻 ⇒ 實體時脈要鎖在 f_max（需 root）。

## 實驗三組

1. 整卡同頻（今天的做法）
2. 只空間分割（MIG／green contexts／libsmctrl，今天做得到）
3. 空間分割＋各區調頻（模擬）

核心是 3 比 2 多多少。差距小 ⇒「做好分割就夠，不值得 per-SM 調頻的硬體成本」，這也是有效結論。

## 驗證

| 驗證 | 做法 | 驗什麼 |
|---|---|---|
| V1 | 全群同頻、不分區，對真實鎖頻 | 時間層與功耗模型在整卡情況的誤差 |
| V2 | 只分區不拉長，對原生 | 分區本身的干擾 |
| V3 | 同 kernel 在分區內 vs 全卡量 s | s 能否沿用（最大風險，階段 1 第一件事） |
| V4 | 換 V(f) 曲線形狀 | 結論是否反轉 |

## 候選方向（依推薦）

1. 同卡共置 LLM prefill（運算綁）與 decode（記憶體綁），各自不同頻率；以 SLO 達標或吞吐為目標。
2. 同功耗下「少 SM 高頻」對「多 SM 低頻」：每種 kernel 的最佳 (n, f)，適合階段 0。
3. 功耗感知排程器：執行時以 s 判斷綁定類型、動態重配。
4. 加分：各租戶不同頻率下的能量計費與公平性，見 [[on-a-gpu-energy-attribution-must-subtract-a-shared-active-baseline-of-about-50-w-or-every-tenant-is-overcharged]]。

## 分階段

| 階段 | 內容 | 需要 | 成果 |
|---|---|---|---|
| 0 | 分析模型：s＋V(f)＋功耗模型，算方向 2 與方向 1 的理論收益 | 本機 | what-if 曲線 |
| 1 | 模擬器：分割＋依敏感度拉長 | 1 張 GPU（鎖頻要 root） | 虛擬 per-SM 調頻 GPU |
| 2 | 排程器實驗，對三組比較 | 同上 | 主要結果 |

## 實作路線

| 路線 | 空間層 | 時間層 | root | 狀態 |
|---|---|---|---|---|
| NVIDIA | libsmctrl／green contexts／MIG | CUDA 13 攔截 | 課程機器待確認 | 待確認有無 GPU |
| AMD 本機 | CU mask | 原 ROCm shim | 自己筆電有；`pp_od_clk_voltage` sysfs 存在（11-13 檢查） | ROCm 未安裝；gfx1103 不在官方支援名單（主 session 認知，未查證） |
| 純模擬 | 離散事件模擬 | kernel trace (t, s) | 不需要 | 需先有 trace |
