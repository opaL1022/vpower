---
id: 2026-11-13-per-sm-dvfs-beats-gpu-live-migration-as-a-final-project-because-real-hardware-cannot-do-it-and-a-virtual-dvfs-shim-already-exists
problem: vm-final-per-sm-dvfs
updated: 2026-11-13
confidence: medium（選題理由是推論；引用的研究多數只到搜尋摘要等級，見各段標記）
---

# 選 A（模擬 per-SM 調頻＋功耗感知）不選 B（GPU live migration）：真硬體做不到 A，而且使用者已有虛擬降頻 shim

> 2026-11-13 主 session 與使用者討論的結論。使用者把題目資料夾命名為 `vm-final-per-sm-dvfs`（以 A 為主、B 當附錄）；**是否最終定案 A 待使用者確認**。
> 兩份前期調查：B 見 [[2026-11-13-gpu-state-migration-pre-copy-needs-device-dirty-tracking-and-cuda-checkpoint-runs-far-below-pcie-bandwidth]]；
> A 的文獻整理另頁（進行中）。軟體層設計見 [[2026-11-13-emulate-per-sm-dvfs-with-spatial-partitioning-plus-sensitivity-stretch-and-model-power-with-v-squared-f]]。

## 1. 兩題比較

| | A. 模擬 per-SM 調頻 GPU＋功耗感知 | B. GPU live migration |
|---|---|---|
| 研究現況 | 前例幾乎都在模擬器上做（GPUWattch、GPU-CAPP 等，搜尋摘要等級）；真硬體不能 per-SM 調頻 | 很擁擠：PhoenixOS（SOSP'25，已確認存在）、GCR（FAST'26）、CRIUgpu、Llumnix |
| 既有基礎 | [[to-emulate-a-lower-gpu-clock-in-software-stretch-each-kernel-by-its-own-clock-sensitivity-a-duty-cycle-does-not-look-like-dvfs]]：誤差 2–10% 的軟體虛擬降頻；[[to-intercept-every-cuda-13-kernel-launch-with-ld-preload-hook-versioned-dlsym-and-the-cugetprocaddress-self-lookup]] | 只有攔截技術可共用 |
| 硬體 | 階段 0 不需要 GPU；階段 1–2 要 1 張 GPU，鎖頻與校正要 root | NVIDIA GPU＋driver ≥580；CRIU 通常要 root（未查證） |
| 最大難點 | per-SM 結果沒有地面真值 | 權限與硬體門檻；難以超越現有系統 |
| 沒有 GPU 時 | 還能交分析模型 | 幾乎做不了 |

## 2. 為什麼真硬體沒有 per-SM 調頻（主 session 推論，未逐條查證）

1. 省電主要靠降電壓（P ∝ V²·f）。per-SM 調壓要每群 SM 各一個電壓域與調節器；板上調節器拉不出那麼多電源軌，晶片內建調節器（IVR，例如 Intel Haswell 的 FIVR）有面積、轉換損失與發熱。只調頻不調壓，省電有限。
2. CUDA 假設 SM 同速；同一 kernel 平均分到所有 SM，慢的 SM 造成 tail effect。per-SM 調頻要「不同 SM 群跑不同工作」才有用，而 GPU 的空間分割（MPS、MIG、green contexts）近幾年才普及，需求小。CPU 核心跑獨立 thread，所以 per-core DVFS 早就普遍。
3. SM 與 L2 之間每個交界都要非同步 FIFO，每次記憶體存取多一點延遲與面積。
4. kernel 是微秒到毫秒級，板上調節器改電壓要數十微秒以上（未查證）。
5. 每個電壓域都要各自做時序收斂與篩選；切換時的電壓擾動會影響鄰區。
6. 替代方案已拿走大部分好處：閒置 SM 的 clock／power gating、整晶片 boost。

可能改變的地方：chiplet（MI300 多顆 XCD、B200 兩顆 die）以 die 為單位調頻較容易（MI300 XCD 能否各自調頻未確認）；AMD 有 CU 電壓頻率域的專利。

⇒ 這正好是 A 的研究動機：「硬體很貴；如果做了，對多租戶共置能多帶來多少？」把 IVR 損失 η 放進功耗模型，求損益平衡點。

## 3. 為什麼不直接用 GPU 虛擬化切區塊就好

現有分割技術只切「哪些 SM 給誰」，不能各區不同頻：

| 技術 | 切什麼 | 粒度 | 各區不同頻 |
|---|---|---|---|
| MIG | SM＋L2＋記憶體頻寬 | GPC，固定組合 | 不能（只有論壇回覆，非官方文件） |
| vGPU 時間切片 | 時間 | 整卡 | 不能 |
| MPS | SM 數量 | 百分比 | 不能 |
| green contexts／libsmctrl | 指定 SM | 8 SM／1 TPC | 不能 |
| AMD MI300 CPX | XCD | XCD | 未確認 |

⇒ 分割當第 1 層直接用；調頻只能模擬。而且「只做空間分割」必須當對照組：decode 這類記憶體綁負載少給 SM 可能已拿到大部分好處。實驗三組：整卡同頻／只分割／分割＋各區調頻。核心問題是第三組比第二組多多少。

## 4. 對不同 GPU 調頻（per-GPU）的用處

per-GPU 是 per-SM 的粗粒度版本，而且真硬體做得到（每卡 `nvidia-smi -lgc`，需 root），可以當 A 的真實驗證層：

1. 同步式平行：不在關鍵路徑上的 GPU 降頻（all-reduce 等最慢的卡、pipeline stage 不平均）。相關：Zeus（NSDI'23）、Perseus（SOSP'24）——主 session 記憶，未查證。
2. 角色不同：PD 分離時 prefill 高頻、decode 低頻。相關：DynamoLLM（HPCA'25）——未查證。wiki 相關：[[2026-10-08-firmus-21664-scores-11044-and-firmus-is-decode-bound-too-so-prefill-gains-do-not-convert]]（Qwen 題，decode 綁）。
3. 機櫃功耗上限下把瓦數挪給瓶頸卡：[[a-hotter-cluster-is-a-slower-cluster-when-both-are-power-capped]]。
4. 個體差異與溫度。
5. 多租戶 SLA 與計費：[[on-a-gpu-energy-attribution-must-subtract-a-shared-active-baseline-of-about-50-w-or-every-tenant-is-overcharged]]。

## 5. B 若要做，可行方向（留作備案）

1. （最推薦）量測各類 GPU 負載的 buffer 粒度髒頁率，判斷哪些能 pre-copy：LD_PRELOAD 攔截 launch 與配置、從 kernel 參數推測寫入（PhoenixOS 簡化版）；不需 CRIU／root，延續課程 HW1 的 pre-copy 分析。難點：從參數推測會高估寫入。
2. 推論服務遷移不搬權重（目的端已載同模型；用內容 hash 確認一致）。前一輪沒找到專門論文（可能只是沒搜到）。難點：還原後權重指標要對（CUDA VMM 固定虛擬位址）。
3. 搬 KV cache 或在目的端重算的交叉點（Llumnix vs ServerlessLLM）：分析模型＋vLLM 實測。
4. 拆解 cuda-checkpoint＋CRIU 各階段時間並針對瓶頸加速（CRIUgpu 換算約 0.7 GB/s，二手）。需 root、driver ≥580，創新性低。

不建議：VFIO／vGPU 層（授權、SR-IOV）、完整 pre-copy 系統（就是 PhoenixOS）、壓縮（權重幾乎壓不下，nvCOMP 約 1.14–1.18x，廠商數字）。

## 6. 待使用者確認

- 課程能用什麼 GPU、有沒有 root、有沒有 MIG。
- 舊虛擬降頻 shim 的原始碼在哪台機器（wiki 頁只有結論；本機搜不到）。
- 截止日、組隊人數。
- 是否在本機（Radeon 760M，gfx1103）試裝 ROCm 驗證 CU mask——要裝系統套件，未獲同意前不動。
