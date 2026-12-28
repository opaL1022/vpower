# vPower — 虛擬化課程專題

SM 切分隔離了運算，沒有隔離功耗：在 GPU 虛擬化層做每個 vGPU 的功耗計量、額度強制與優先權。
提案：Obsidian `Virtualization/gpu-sm-partitioning-does-not-isolate-power-proposal.md`。

## 目錄

- `src/vp_probe.cu` — M0／M1 microbench（Green Context 切分驗證、MPS 重疊檢查、功耗干擾矩陣）
- `jobs/` — Slurm job 腳本（nano4，經 opsec-submit 去識別化投遞）
- `results/` — 每個 job 的原始輸出與分析

## nano4 環境（2026-10-29 唯讀偵察）

- CUDA 13.0（`/usr/local/cuda`），`cuda.h` 有 Green Context 全套 API（`cuGreenCtxCreate`、`cuDevSmResourceSplitByCount`…）
- `/usr/bin/nvidia-cuda-mps-control` 存在
- 私有工作目錄 `/work/$USER/vp`（700）；`/work` 配額剩約 11G
- 建置：登入節點 `nvcc -O3 -arch=sm_90 -std=c++17 vp_probe.cu -L/usr/local/cuda/lib64/stubs -lcuda -lcublas -lnvidia-ml -lpthread`

## 實驗帳本

| 日期 | job | 內容 | 狀態 | 結果 |
|---|---|---|---|---|
| 2026-10-29 | 638462 | M0（split 64／16、MPS 重疊）＋M1 矩陣（64 SM 受害者 × 68 SM 加害者，2 輪 × 19 格 × 10 s） | 完成 6:39，≈1.1 SU | 見下 M1 |
| 2026-10-29 | 638576 | M2：A 段（tensor 折扣 vs SM 數）＋B（gemmL2 加害者）＋C（單獨跑 S1 表） | 完成 3:53，≈0.6 SU；**A 段全部 segfault**（二次切分），B／C 有效 | 見下 M2 |
| 2026-10-29 | 638593 | M2a：A 段重做（改成 8-SM 小塊組合） | 完成 4:02 | 32 SM 無折扣、64 SM −8%；112 SM 格因小塊不夠未跑 |
| 2026-10-29 | 638615 | M2b：折扣門檻（加害者 32–112 SM）＋擺放 | 完成 5:26 | 受害者 8 SM 時**全部無折扣**（與 M2a 矛盾） |
| 2026-10-29 | 638659／638660 | M2c：同一鑑別腳本在 hgpn025／hgpn001 | 完成 2:28 ×2 | 兩節點相同 ⇒ 是擺放不是節點 |
| 2026-10-29 | 638738／638742／638772 | M4（S1 shim）前三次：launch 計數 0 → 只計到自寫 kernel → cuBLAS 仍漏 | 完成 | 三個 shim bug，見下 |
| 2026-10-29 | 638792 | M4 第四次：S1 計量（含 cuBLAS）＋開銷＋歸屬 | 完成 1:33 | 見下 M4 |
| 2026-10-29 | 638799 | M5：S2／S3 控制器（B=GEMM 背景；A=FFMA／triad） | 完成 2:08 | 見下 M5 |
| 2026-10-29 | 638824 | M6：頻寬 canary＋回饋控制、p99 逐 iteration、S1 基礎功耗 | 完成 2:53 | 見下 M6（頻寬 probe 放在 tenant stream 內污染 p99） |
| 2026-10-29 | 638842 | M6b：probe 改 side stream＋kernel 內起訖時間 | 完成 2:54 | 見下 |
| 2026-10-29 | 638854 | M6c：逐 iteration 的 kernel 內實際時脈（S2 400 W 尾巴） | 完成 0:47 | **尾巴＝時脈瞬間掉到 ~1,100 MHz** |
| 2026-10-29 | 638948 | M7：pace vs pause（hgpn035） | 完成 2:09 | 此節點無降頻也無瞬降 ⇒ 無法比較；CSV 兩欄錯位（格式字串漏改） |
| 2026-10-29 | 638970 | M7b @hgpn023（乾淨） | 完成 2:09 | **降頻主因是溫度（sw thermal 93%）**；瞬降伴隨 hw thermal |
| 2026-10-29 | 638969 | M7b @hgpn001（⚠ 23:03 起 binary 被我重編，後段 phase 用新版） | 完成 | 同上；sw thermal 97% @571 W |
| 2026-10-29 | 639015 | M8：透明 vGPU 驗證 | 完成 0:39 | SM 數虛擬化成功（32／48）；重導路徑全部 segfault（`cuGreenCtxStreamCreate` 用 ver 12040 查到 NULL） |
| 2026-10-29 | 639040 | M8dbg：gdb backtrace | 完成 | 定位到 vgpu_enter 呼叫 NULL 函式指標 |
| 2026-10-29 | 639043 | M8b（shim2：全部用 CUDA_VERSION 查） | 完成 | vgpu_init 當掉：`cuCtxGetDevice` 在 13000 解析成 `_v2(CUdevice*, CUcontext)` |
| 2026-10-29 | 639048 | M8c（shim3：逐符號指定 ABI 版本） | 完成 1:12 | **透明 vGPU 成功**，見下 M8 |
| 2026-10-29 | 639079 | M9：溫度 vs 策略（三輪打亂）＋同卡 PD microbench（GPC 對齊／交錯） | 完成 5:02 | GPC 對齊對 decode 型無益；pace 比 pause 多 7% BE |
| 2026-10-29 | 639099 | M10：每 GPC 頻寬上限＋HBM 溫度 | 完成 5:20 | **GEMV 頻寬看 GPC 數不看 SM 數**；sw thermal＝60 °C 溫度目標 |
| 2026-10-29 | 639185／639186 | M11 @hgpn004／hgpn040：溫度設定、GEMV 重現、attn／MoE、PD 擺放 | 完成 | GPC 頻寬上限 3 節點重現；MoE +31～43%；自寫 attn 無效果；PD 不具代表性 |
| 2026-10-29 | 639228 | M12：FA3／FlashInfer decode attention（Python tenant、透明 vGPU） | 完成 | FA3 GPC 效果小（+2.5%／+6.6%）；FlashInfer 缺 ninja |
| 2026-10-29 | 639232 | M12b：FlashInfer（PATH 修正） | 完成 | FlashInfer decode 不支援 group size 16（64q/4kv），未量 |
| 2026-10-30 | 639365 | M13：真實 decode step（FA3＋MoE bmm，E=0/8/32）PD 擺放，Python tenant＋透明 vGPU＋MPS | 完成 6:36 | 分散單獨快 8–15%，共置後剩 −0.6～−10.7% |
| 2026-10-30 | 639405 | M14 第一版 | 3 s 失敗 | **自己的錯**：截 M13 前 30 行切在 for 迴圈中間，`bash -n` 失敗卻沒擋住投遞 → 已 scancel；之後一律 `bash -n` 過才投 |
| 2026-10-30 | 639410 | M14：共置干擾拆通道（hmma／triad／prefill） | 完成 3:48 | **主通道是 GPC 頻寬埠**（triad：分散 +137% vs 集中 +77%） |
| 2026-10-30 | 639447 | M15：兩個頻寬型 tenant，獨佔 GPC vs 共用 GPC | 完成 2:26 | GEMV 共用 GPC −18%；MoE 都撞 HBM 總量 |
| 2026-10-30 | 639457 | M16：擺放轉折點 vs prefill 記憶體強度（K=8192..128） | 完成 6:36 | 全部分散勝（−10%～−20%） |
| 2026-10-30 | 639491 | M17：轉折點，triad＋間隔（0..3200 µs） | 完成 8:00 | **轉折點 ≈ 鄰居 2.3 TB/s** |
| 2026-10-30 | 639652 | S1：SGLang Qwen3-4B 在 shim3 下（原生／vGPU graph／vGPU 無 graph） | 完成 4:46 | serving 可跑；vGPU＋graph ITL 46 ms（壞） |
| 2026-10-30 | 639663 | S1b：shim4（擷取時不重導、graph launch 重導） | 完成 5:52 | ITL 11.9 ms，但見 S1c |
| 2026-10-30 | 639846 | S1c：graph 是否被分區限制 | 完成 | **重播的 graph 跑在 132 SM**（節點帶擷取時的 context）⇒ S1b 是整卡 |
| 2026-10-30 | 639857 | S1d：shim6（在 vGPU 內擷取：begin fork／end join） | 完成 10:47 | graph 限制成功（32 SM）；**SGLang＋graph 卡死**；無 graph 輸出正確 |
| 2026-10-30 | 639945 | S2：SGLang pdmux 三種擺放＋base | 完成 4:10 | base 可跑；pdmux 全部 `no attribute gpu_id`（SGLang bug） |
| 2026-10-30 | 639962 | S2b：import hook 補 gpu_id | 完成 5:39 | 擺放驗證成功；跑負載時 `no attribute tp_size` |
| 2026-10-30 | 640023 | S2c：mixin 缺的屬性 fallback 到 self.ps | 完成 5:28 | **pdmux 跑通**；分散 ITL 最低（n=1） |
| 2026-10-30 | 640030 | S3：pdmux 三種擺放 × 3 輪，in 2048／out 512 | 完成 17:21 | **無差異**（ITL 18.05／18.26／18.37，範圍重疊） |
| 2026-10-30 | 640071 | S4：同上，短序列 in 128／out 128（讀權重為主） | 完成 | **無差異**（ITL 16.13／15.44／15.69，範圍重疊） |
| 2026-10-30 | 640075 | Q1（qwen）：DeepGEMM MoE `set_num_sms(64)` 硬體擺放 vs 分散 vs 集中；小 grid 的 GPC 分布 | 完成 0:24 | **硬體本來就分散** ⇒ qwen 無改進空間 |
| 2026-10-29 | 638693 | M3：GPC 交錯 vs 對齊（受害者 32、加害者 48 SM），hgpn023 | 完成 3:13 | **對齊消除 tensor 通道**：FFMA 受害者 +10.1% → +0.4% |
| 2026-10-29 | 638682 | M2d：逐 SM 折扣圖（一次一個 8-SM 小塊跑 mma） | 完成 1:05 | **折扣只在同 GPC** |
| 2026-10-29 | 638510 | M0b（固定工作量重做 MPS 重疊）＋cuBLAS 受限檢查＋M1b 矩陣（加 HMMA 純暫存器加害者、kernel 內實際時脈） | 完成 10:08，≈1.7 SU | 見下 M1b |

## 文獻查核（M0，2026-10-29）

- LithOS（SOSP'25）：§5.6 有每顆 kernel 的時脈敏感度模型，用於「降頻省能」（單一全卡頻率、~50 ms 切換）；
  不處理 tenant 間的功耗／時脈干擾，不保護 LS tenant 不被功耗拖慢；A100、未封頂。
- Arima 等（ICPP'22 workshops）：離線擬合、批次吞吐＋公平性、整卡功耗上限（§5.1.1 提到 GPC 級封頂硬體不支援）；
  干擾項是 cache 類，不是功耗耦合；A100 PCIe MIG。
- 判定：S1（每 kernel 焦耳計量歸屬）、S2（每 vGPU 焦耳額度）、S4（前饋功耗時段）未見前例；
  S3 的敏感度模型 LithOS 已有（要引用），但拿來做封頂下的 tenant 功耗隔離是新的。

## M1 結果（job 638462，`results/638462/`）

- Green Context 切分：64／68、16／116 皆 overlap=0（PASS）；切分粒度 8 SM；重切（建＋毀兩個 green ctx＋stream）中位數 2.2 ms。
- MPS daemon 一般帳號可自起、可關。⚠ M0 的重疊檢查用「等牆鐘」kernel，分不出 time-slicing → M0b 改固定工作量重測。
- 矩陣（兩輪差 <1%；slow% 對受害者獨佔；MHz 為 NVML 取樣平均）：

| 受害者 | 加害者 | 受害者變慢 | NVML 時脈 | 功耗 | 封頂 |
|---|---|--:|--:|--:|--:|
| FFMA | sleep／FFMA／triad | ≤0.5% | 1980 | ≤576 W | 0 |
| FFMA | GEMM | **+23.6%** | 1769（−10.7%） | 693 W | 100% |
| 小 GEMM | FFMA | +4.1% | 1916（−3.3%） | 692 W | 100% |
| 小 GEMM | GEMM | **+36.5%** | 1442（−27.1%） | 692 W | 100% |
| 小 GEMM | triad | +79.8% | 1858 | 695 W | 100% |
| triad | FFMA | +0.2% | 1980 | 590 W | 0 |
| triad | triad | +105%（頻寬） | 1980 | 485 W | 0 |
| triad | GEMM | +37.5% | 1842（−7.0%） | 695 W | 100% |

- 觀察：只有「合計功耗撞到 700 W」的組合會降頻；低功耗加害者（sleep／FFMA／triad）對 FFMA 受害者幾乎無影響。
- 待釐清：(a) 唯一會封頂的加害者（cuBLAS GEMM）同時吃記憶體，triad 受害者的 +37.5% 分不出功耗或頻寬；
  (b) FFMA 慢 23.6% 大於 NVML 時脈降幅 10.7% —— cuBLAS 可能沒被 green ctx 限住，或 NVML 時脈 ≠ 實際時脈。→ M1b。

## M0b／M1b 結果（job 638510，`results/638510/`）

- **cuBLAS 被 Green Context 限住**：GEMM 8192³ 時間 × SM 數在 16／64／68／116／132 SM 都是 164–191 ⇒ 時間 ∝ 1/SM。
- **HMMA 加害者留在自己的 SM 內**（confine PASS）。
- **多程序要 MPS**：固定工作量 FFMA，單獨 4.64 s；兩程序不開 MPS 各 10.0 s（輪流用 GPU）；開 MPS 各 4.64 s（真並行）。
- 矩陣（實際時脈＝kernel 內 clock64/globaltimer；散布 ≤1.5%）：

| 受害者 | 加害者 | NVML 時脈 | 實際時脈 | 功耗／封頂 | 受害者變慢 |
|---|---|--:|--:|--:|--:|
| FFMA | HMMA（mma.sync，純暫存器） | 1980 | 1808（−8.6%） | 450 W／0 | +9.7% |
| FFMA | cuBLAS GEMM | 1750 | 1586（−19.8%） | 693 W／100% | +25.0% |
| HMMA | cuBLAS GEMM | 1668 | 1514（−16.2%） | 692 W／100% | +20.0% |
| triad | HMMA | 1980 | 1803（−8.9%） | 693 W／6% | **+0.4%** |
| triad | cuBLAS GEMM | 1785 | 1612（−18.6%） | 696 W／100% | +37.6%（含頻寬競爭） |
| 小 GEMM | cuBLAS GEMM | 1426 | — | 694 W／100% | +38.8% |
| 小 GEMM | HMMA | 1802 | — | 685 W／100% | +11.9% |

### 結論

1. **兩條干擾通道**：
   - 功耗封頂：合計撞 700 W ⇒ 全卡降頻（NVML 看得到，`sw_power_cap`）。
   - **tensor 活動折扣**：只要任何 SM 在跑 tensor core，全卡實際時脈 ≈ NVML × 0.91，**未封頂也會發生**，NVML 看不到。
     （已寫進團隊 wiki：`wiki/hardware/on-h200-tensor-core-activity-lowers-the-effective-sm-clock-*`）
2. **時脈綁受害者的變慢量 = 實際時脈降幅**：FFMA 1/(1−0.198)=+24.7% vs 實測 +25.0%；1/(1−0.086)=+9.4% vs +9.7%。
3. **H2 的受害者不對稱性成立**：同樣被 HMMA 壓掉約 9% 實際時脈，FFMA 慢 9.7%、triad 只慢 0.4%（敏感度 ≈ −1.1 vs −0.04）。
4. **mma.sync 不夠耗電**（單獨 344 W），封頂型的純暫存器加害者還沒有；cuBLAS GEMM 是封頂型但帶記憶體流量。

### 對設計的影響

- S1 計量不能用 NVML 時脈；要有 kernel 內的實際時脈探針（canary：每 N ms 在 LS 分區跑一顆極短的 clock64/globaltimer kernel，或在 shim 裡量 LS kernel 的實際時脈）。
- S3 要處理兩條通道：功耗通道靠功耗額度（S2）；tensor 折扣通道**不是功耗問題**，只能在時間上錯開背景的 tensor 工作（併入 S4）。
- 多程序 tenant 要跑在 MPS 下（一般帳號可起）。

### 下一步（M2）

- 折扣是否隨跑 tensor 的 SM 數變化（16／68／116），以及 wgmma（cuBLAS）與 mma.sync 是否相同。
- 寫一個封頂型、不碰記憶體的加害者（wgmma 純暫存器或小 GEMM 常駐 L2），把功耗通道與記憶體通道完全拆開。
- S1：kernel 身分 → 焦耳／時脈敏感度表；實際時脈 canary。

## M2 結果（job 638576，`results/638576/`）

⚠ A 段四個 SM 數全部無輸出：`make_parts2` 對 `cuDevSmResourceSplitByCount` 的剩餘資源再切一次 → 程序 segfault；
`timeout` 包住的子程序被訊號殺掉時 bash 不印訊息、stdout 緩衝也丟了。修法：先切成 8-SM 小塊再用
`cuDevResourceGenerateDesc` 組合多塊；stdout 改行緩衝。重做 = 638593。

**B：64／68，gemmL2（2048³，運算元常駐 L2）當加害者**

| 受害者 | 加害者 | NVML | 實際 | 實際/NVML | 功耗／封頂 | 受害者變慢 |
|---|---|--:|--:|--:|--:|--:|
| FFMA | gemmL2 | 1980 | 1842 | 0.931 | 584 W／0 | +8.4% |
| FFMA | HMMA | 1980 | 1817 | 0.918 | 437 W／0 | +9.3% |
| triad | gemmL2 | 1924 | 1786 | 0.929 | 695 W／99% | +15.8% |
| triad | HMMA | 1980 | 1816 | 0.917 | 674 W／0 | +0.2% |

- wgmma（cuBLAS）也有 tensor 折扣，約 0.93；mma.sync 約 0.92（M1b 的 gemm 8192 是 0.906）。
- gemmL2 配 triad 時封頂、triad 慢 15.8%，但 triad 對時脈不敏感 ⇒ 多出來的是 L2 被 triad 沖掉、gemmL2 改讀 DRAM 的頻寬競爭。
  **「L2 常駐」只在對方不是串流型 kernel 時成立**；乾淨的封頂型純暫存器加害者仍然缺。

**C：每種 kernel 單獨跑（S1 表第一版）**

| kernel | 132 SM：功耗 | 實際時脈 | 時間 | 64 SM：功耗 | 時間 |
|---|--:|--:|--:|--:|--:|
| FFMA | 348 W | 1980 | 0.778 ms | 229 W | 0.778 ms（工作量隨 SM 數縮） |
| HMMA | 536 W | 1810（0.914） | 0.311 ms | 312 W | 0.311 ms（同上） |
| triad（2 GB） | 456 W | 1980 | 0.396 ms | 453 W | **0.385 ms** |
| GEMM 8192³ | 690 W，封頂 | NVML 1585 | 0.207 ms | 637 W | 0.356 ms |
| gemmL2 2048³ | 581 W | NVML 1980 | 0.031 ms | 451 W | 0.051 ms |

- **DRAM 綁 kernel 縮 SM：時間不變（64 SM 甚至快 3%），功耗也不變（453 vs 456 W）** ⇒ 對 triad 做 right-sizing 不省電，
  但可以把 68 SM 讓給別人而不付時間 —— S4 擺放可以利用這點（DRAM 綁 tenant 給少 SM）。
- 只要有 tensor core 在跑，實際/NVML 就落在 0.91–0.93，與 SM 數（64 或 132）無明顯關係（A 段會直接掃）。

## M2a–M2d：tensor 折扣是「同 GPC」效應（`results/638593`、`638615`、`638659_638660`、`638682`）

- 逐 SM 圖：一次只讓一個 8-SM 小塊跑 mma.sync（約 30 W），**恰好**拖慢另一組 8 顆 SM 到 ~1,800 MHz，關係對稱；其他 SM 1,980。
- `%smid` 規律：小塊 0–7 = 8 個 GPC 的 TPC 0–3（SM 0–63，步長 16），小塊 8–14 = GPC 1–7 的 TPC 4–7（SM 64–119，步長 14），
  剩餘 120–131 = GPC 0 的 TPC 4–7（124–131）＋GPC 6、7 的第 9 個 TPC（120–123）。被拖慢的就是**同 GPC 的另一半**。
- 先前的矛盾全部解釋得通：折扣與 tensor SM 總數、總功耗無關，只看「受害者所在 GPC 有沒有 tensor 工作」。
- 團隊 wiki：新頁 `wiki/hardware/on-h200-tensor-core-work-slows-every-sm-in-the-same-gpc-*`，舊的「全晶片」頁已標 superseded。

### 對 vPower 設計的影響（新機制 S5：GPC 對齊擺放）

- Green Context 預設 8-SM 小塊 = 半個 GPC。**同 GPC 的兩半若分給不同 tenant，一方跑 tensor 另一方就慢 9%**，功耗額度擋不住、NVML 看不到。
- **GPC 對齊分配**（同 GPC 兩個小塊一定給同一 tenant；切分粒度改為 1 GPC）⇒ 這條通道歸零。成本：粒度從 8 SM 變 16–18 SM。
- 剩下的跨 tenant 通道只有功耗封頂（全晶片）→ 由 S2／S3 處理。

### 下一步

- M3：在同一個實驗裡比較「GPC 交錯」與「GPC 對齊」兩種 64／68 切法（受害者 FFMA／HMMA，加害者 HMMA／GEMM），量 S5 的實際效益。
- 封頂型的純暫存器加害者（讓功耗通道和記憶體通道完全分開）。
- S1：kernel → 功耗／敏感度表（C 段已有第一版）。

## M3：GPC 對齊切分（S5）的效益（job 638693，hgpn023，`results/638693/`）

| 切法 | 受害者 | 加害者 | 受害者變慢 | NVML | 實際 | 功耗／封頂 |
|---|---|---|--:|--:|--:|--:|
| 交錯 | FFMA | HMMA | **+10.1%** | 1980 | 1803 | 315 W／0 |
| 對齊 | FFMA | HMMA | **+0.4%** | 1980 | 1979 | 320 W／0 |
| 交錯 | FFMA | GEMM | +9.6% | 1980 | 1813 | 667 W／0 |
| 對齊 | FFMA | GEMM | +3.9% | 1914 | 1914 | 611 W／0 |
| 交錯 | 小 GEMM | GEMM | +14.5% | 1750 | — | 693 W／100% |
| 對齊 | 小 GEMM | GEMM | +12.9% | 1776 | — | 697 W／100% |

- 第三個節點上 GPC 對應（小塊 g ↔ 7+g）仍成立 ⇒ 至少在 nano4 這批 H200 上是固定的。
- **非 tensor 受害者**：對齊把隱形通道完全消掉（+10.1% → +0.4%）；剩下的是 NVML 看得到的功耗相關降頻（GEMM 加害者時 +3.9%）。
- **兩邊都跑 tensor**：受害者自己的 GPC 本來就有折扣，交錯／對齊差別小（+14.5% vs +12.9%）；主導的是功耗封頂 ⇒ 要靠 S2／S3。
- ⇒ vPower 的機制分工：**S5（GPC 對齊）處理 tensor 通道，S2／S3 處理功耗通道**。

M0–M3 合計 vpower 約 6.6 SU（9 個 job，全部單卡 billing=2）。

## M4：S1 透明計量（job 638792，`results/638792/`；分析 `src/analyze_s1.py`）

shim 的三個坑（依序修掉）：
1. cudart 先用 `cuGetProcAddress` 去要 **`cuGetProcAddress` 自己**（ver 11030 → v1、12000 → v2），之後都用那個指標 ⇒ 要回傳包裝版。
2. cuBLAS／cuBLASLt 引用的是 **`dlsym@GLIBC_2.2.5`**，不帶版本的 `dlsym` 接不住 ⇒ 用 `.symver` 同時匯出 `@GLIBC_2.2.5` 與 `@@GLIBC_2.34`（version script `vp_shim.map`）。
3. cuBLASLt **直接 `dlsym(handle,"cuLaunchKernel")`**，不走 cuGetProcAddress ⇒ dlsym hook 裡也要包 `cuLaunchKernel{,Ex}{,_ptsz}`。
   （試過 hook `dlvsym` 會自我遞迴卡死：shim 內部呼叫的 dlvsym 綁回自己 —— 已拿掉。）

- 攔截：自寫 kernel 與 cuBLAS `nvjet_tst_*` 都計到，名稱正確。
- 開銷：gemmL2（73 µs，12.3k launch/s）12,342 → 12,327 it/s（−0.12%）。
- canary 實際時脈：A 單獨 1981；B 跑 GEMM 時 1840（抓到功耗通道）。
- MPS＋green context 跨程序可同時跑；GPC 對齊時 tensor 加害者對 A +0.0%。
- 歸屬（A 的 J/launch，單獨＝76.1 mJ）：ours 72.3／65.5／69.1（−5／−14／−9%）vs SM 比例 164.9／77.4／127.4（+117／+2／+67%）。
  ours 系統性低估：單獨量時「GPU 有在跑的基礎功耗」（約 25–40 W，由三組差值推得）各算一次、並行只付一次 → 下一版要獨立量這項。

## M5：S2／S3 控制器（job 638799，`results/638799/`）

A=FFMA（時脈敏感）：不控制 A p50 +7.4%／p99 +9.4%；**S2 250 W → A +0.1%／+0.4%，代價 B −43%**；150 W → B −66%。
S2 400 W：p50 +4.9% 但 **p99 +99.7%**（原因未查，不要先編機制：可能是 pause／resume 造成的功耗暫態，待逐 iteration 記錄驗證）。

A=triad（時脈不敏感、頻寬綁）：不控制 A +14.8%、B −15%（雙向的記憶體頻寬競爭，功耗 700 W 封頂）。
S3 依設計**不節流**（B −15.3%，與不控制同），A 仍 +14.7% —— 傷 A 的是**第三條通道：DRAM 頻寬**，不是時脈。
S2 150 W 把 A p50 拉回 +0.2%（B 少跑 GEMM＝少用頻寬），但 p99 仍 +16%、B −66%。

### 結論

- **三條跨 tenant 干擾通道**：tensor→同 GPC 時脈（S5 對齊可消）、功耗封頂→全晶片時脈（S2／S3 可擋，代價大）、DRAM 頻寬（目前沒有機制，MemGuard 類的頻寬額度是下一步）。
- S3 的價值：受害者對時脈不敏感時不去白白節流背景；但它只該處理時脈通道，頻寬通道要另外的控制器。
- 保護的價格很高：A 完全恢復要讓 B 少跑 43%。下一步可試「只在 A 的 kernel 執行期間節流」（目前 A 一直在跑，所以 S2＝S3）。

### 未解

- S2 400 W 的 p99 翻倍。
- S1 的基礎功耗項。

## M6／M6b／M6c（`results/638824`、`638842`、`638854`；分析 `src/analyze_m6.py`）

### (3) S1 基礎功耗：解決
- 「GPU 有在工作」的共用基礎功耗：sleep tenant 約 128–131 W vs 閒置 80 W ⇒ **base ≈ 48–51 W**（兩次量測）。
- v2 模型（單獨量時先扣 idle＋base）：並行能量預測誤差 9.7／17.4／11.0% → **1.5／−2.3／−1.0%**；
  A 的歸屬 J/launch 誤差 −0.5～+4%（v1 −8～−15%）。base 本身要另外分攤（例如依各 tenant 活躍時間）。

### (1) 通道感知回饋控制器（M6b，probe 已移到 side stream）
| 情況 | A p50 | A p99 | B 吞吐 | 平均額度 |
|---|--:|--:|--:|--:|
| FFMA＋GEMM 不控制 | +3.1% | +3.7% | −1.5% | — |
| FFMA＋GEMM 回饋 | +3.8% | +4.3% | −1.9% | 600（沒觸發） |
| triad＋GEMM 不控制 → 回饋 | +14.5% → **+0.1%** | +25.3% → +16.2% | −71% | 222 W |
| triad＋triad 不控制 → 回饋 | +100.9% → **0.0%** | +112.8% → +107.9% | −89% | 458 W |

- **頻寬 canary 有效**：偵測到頻寬通道的干擾，回饋把 A 的 p50 拉回；p99 仍高（見下：尾巴是時脈瞬降，開關式節流本身會製造）。
- FFMA 那組沒觸發：時脈 canary 每 100 ms 只量一次、門檻 2%，而這次 B 的 GEMM 只讓 A 慢 3%（GPC 對齊後主要剩功耗通道）；回饋的靈敏度要調。
- M6 第一版把頻寬 probe（8×2 MB）放在 tenant 自己的 stream 裡，每 100 ms 拖慢一次 iteration，p99 全被污染 → 移到 tenant green context 內另開的 stream（`cuStreamGetCtx_v2` 取 green ctx 再 `cuGreenCtxStreamCreate`），沒控制時的異常 iteration 48 → 4。

### (2) S2 400 W 的 p99 翻倍：找到了
- 異常 iteration 成串出現（**連續 4 個，約 5 ms 一段**），與 B 被放行的時間點無關。
- M6c 在 A 的 kernel 內逐次記錄 clock64／globaltimer：

| 情況 | 正常 iteration 實際時脈 | 異常 iteration 實際時脈 | 異常數 |
|---|--:|--:|--:|
| A 單獨 | 1,980 | — | 0 |
| 不控制 | 1,866 | **1,153**（最低 967） | 15 |
| S2 400 W | 1,900 | **~1,100**（最低 885） | 183–252 |
| S2 250 W | 1,979 | — | 0 |

- ⇒ **尾巴是 ~5 ms 的時脈瞬降到約一半**，NVML 10 ms 取樣與 100 ms canary 都看不到。
  S2 400 W 讓 B 在「完全暫停」與「全速 GEMM」間切換，總功耗在上限邊緣反覆跳動；250 W 時離上限夠遠、不撞；不控制時 B 穩定、跳動少。
  （「控制器修正過頭」是推論，直接證據只有時脈瞬降與它出現的條件。）
- **設計教訓：在功耗上限附近用開／關方式節流背景 tenant 有害。** 節流要平滑（`pace_us` 拉開 launch 間隔、或縮 SM），或留足餘裕。

### 下一步
- 平滑節流（pace 取代 pause）重跑 S2 400 W 與回饋控制，看尾巴是否消失；
- 時脈 canary 提高頻率／改用 tenant kernel 內的時脈（M6c 的做法）當回饋訊號；
- 基礎功耗的分攤規則。

## M7／M7b：瞬降是溫度事件，不是功耗上限（`results/638948`、`638969`、`638970`；`src/analyze_m7.py`）

- 記錄完整 `clocks_event_reasons`：hgpn023 在 FFMA＋GEMM 636 W 時 **sw thermal 93%**；hgpn001 571 W 時 **97%**；`sw_power_cap` 只在 triad＋GEMM（~700 W）時出現。
- 深度瞬降（~900–990 MHz）當下伴隨 **hw thermal／hw slowdown**；在**完全沒節流**的 phase 也大量出現（hgpn001 fbp 103 次、hgpn023 fbp 15 次）。
- 平滑（pace）比暫停（pause）瞬降少（hgpn001：25／6 vs 181；p99 +5.4% vs +69.5%），但 phase 依序執行、溫度一路上升，**兩者分不開** → vp_ctl2 已加溫度欄位。
- 總功耗壓到 ~435 W（250 W 額度）時兩節點都完全不降頻。
- ⇒ M6 的「上限附近的開關式節流製造瞬降」解讀**作廢**；現象（~5 ms、NVML 看不到）成立，成因較可能是硬體溫度保護，且依 GPU／散熱而異。
- 自己的 bug：FFMA kernel 加參數後 mangled 名稱改成 `_Z6k_ffmaPfiPy`，敏感度表對不上 → FFMA 的回饋控制在 M7／M7b 都沒觸發。vp_ctl2 改用子字串比對。
- 自己的疏失：638969 執行中重編了 vp_shim.so／vp_tenant（違反「別覆寫執行中的程式」）。之後的 binary 一律用新檔名。

### 對「功耗隔離」的意義
- 現行 S2／回饋＝**不對稱的優先權**（只壓背景），不是隔離。
- GPU 只有一個共用時脈（tensor 效應是每 GPC 一個），無法像 CPU 那樣給每個 tenant 獨立頻率 ⇒ 隔離只能靠**准入控制**：每個 tenant 都有額度、總和低於可持續上限，而且**上限要考慮溫度**（慢變、跨 tenant 共用的狀態）。
- 驗證要用對稱指標：每個 tenant 共置表現 ÷ 「單獨跑、套用自己額度」的表現。

> [!warning] 2026-10-29 23:10 更正：M6b／M6c／M7／M7b 的 probe **其實都留在 tenant 自己的 stream**
> `side_stream()` 用 cudaVersion 12040 查 `cuGreenCtxStreamCreate`（12.5 才有）、12050 查 `cuStreamGetCtx`，拿到 NULL → 退回 in-stream
> （113 個輸出檔都印了 fallback 訊息，我當時沒檢查）。所以「改 side stream 消除 p99 污染」**不成立**；M6b 異常變少較可能是頻寬 probe 縮成 1 MB。
> M7／M7b 用 VP_PROBE_MS=10，每 10 ms 在 tenant stream 插一次 probe ⇒ 這兩次的 **p50／p99 都受污染**。
> 不受影響的：kernel 內逐次時脈（k_mhz、瞬降計數）、clocks_event_reasons、功耗、S1 能量。修法：一律用 `CUDA_VERSION` 查 entry point 並檢查 NULL。

## M8：透明 vGPU（job 639048，shim3；`results/639048/`）

未修改的應用程式（一般 stream、依裝置回報 SM 數開 grid）在 shim 底下，以 `VP_GROUPS` 指定分區：

| 項目 | 結果 |
|---|---|
| 應用程式看到的 SM 數（`cuDeviceGetAttribute`） | 32／48（實體 132） |
| kernel 用到的 SM | 恰好 32／48 個（MPS 下 `%smid` 變成 0..N−1 的相對編號，實體位置改由干擾實驗佐證） |
| cuBLAS | GEMM 8192³：3.32 ms（直接用 green ctx 3.37 ms） |
| 重導＋event 串接開銷 | FFMA +0.03%；gemmL2（12.5k launch/s）量不到 |
| 透明的 GPC 對齊隔離（A FFMA vs B mma.sync） | 對齊 **+0.06%**；交錯 **+9.6%** |

做法：shim 在第一次 launch 時用 `VP_GROUPS` 建 green context；app 的每條 stream s 對應一條 vGPU stream vs，
每次 launch：`record(e1,s); wait(vs,e1); launch(vs); record(e2,vs); wait(s,e2)` ⇒ app 的同步／計時／memcpy 語意不變。
`cuDeviceGetAttribute(MULTIPROCESSOR_COUNT)` 回報分區 SM 數（cudart 與 cuBLAS 都會看）。

ABI 版本的坑（M8／M8b）：`cuGetProcAddress` 依 cudaVersion 回傳不同簽名的變體。
- ver 12040 查 `cuGreenCtxStreamCreate`／12050 查 `cuStreamGetCtx` → NULL（要 ≥12.5）；
- ver 13000 查 `cuCtxGetDevice` → `cuCtxGetDevice_v2(CUdevice*, CUcontext)`（多一個參數，照舊簽名呼叫就當掉）。
⇒ 每個符號都要用「與自己 typedef 相符」的版本查，並檢查 NULL。

限制：CUDA Graph（`cuGraphLaunch`）尚未重導；cooperative launch 未處理。

## 新穎度查核（2026-10-29，兩個 agent 精讀全文）

- 同卡 PD（Nexus、semi-PD、Bullet、DuetServe、MuxWise）：全部依 SM 數／百分比／TPC 切，**沒有 GPC 概念**；DuetServe 宣稱分區「independently without interference」（§4.3，未量測）。
  頻寬建模：Nexus、Bullet、DuetServe 有；**時脈維度（decode 對時脈不敏感）沒有人做**。功耗／溫度：五篇都沒有。
- GPC 時脈耦合：**沒找到前例**；最接近的是整卡、功耗上限觸發的降頻（Luo et al. 2402.13499；2604.08451）。
- 溫度主導（570–640 W）與 ~5 ms 瞬降：部分（共置會降頻、熱感知排程有前例：Mosaic §7.1、TAPAS、InferCool），但「遠低於上限時溫度主導」與毫秒級 hw thermal 瞬降沒找到。

## M9：同卡 PD microbench 與溫度／策略（job 639079，hgpn015；`src/analyze_m9.py`）

- **A（三輪打亂）**：此節點無瞬降。同樣把 LT 保護到 ~0.781 ms，**pace 比 pause 讓 BE 多跑 7%**（277 vs 259 it/s，三輪一致）。不控制時 sw thermal 隨輪次 43→76→85%（GPU 58.6→61.3 °C）。
- **B（decode GEMV 32 SM，prefill GEMM 80 SM，共置都撞 700 W sw power cap）**：
  - GEMV b=32 單獨：對齊（2 個完整 GPC）0.0712 ms vs 交錯（4 個半 GPC）**0.0499 ms**（−30%，兩輪一致）。共置後 0.0787 vs 0.0610。
  - GEMV b=128（32 SM 上接近運算綁）：對齊／交錯相同（0.087 → 0.110，+26%）。
  - ⇒ **「同卡 PD 依 GPC 對齊」不成立**：decode 型對 tensor 的 GPC 耦合不敏感（頻寬綁的不看時脈；用 tensor 的自己 GPC 本來就有折扣），共置的主耦合是功耗上限。

## M10：每 GPC 頻寬上限與溫度目標（job 639099，hgpn058；`src/analyze_m10.py`）

| SM | GEMV b=32 集中 → 分散 | triad 集中 → 分散 |
|--:|--|--|
| 16 | 1.13 → 1.48 TB/s（+31%） | 1.70 → 1.85（+9%） |
| 32 | 1.87 → 2.54（+36%） | 3.36 → 3.41（+1.5%） |
| 48 | 2.47 → 3.11（+26%） | 3.66 → 3.99（+9%） |
| 64 | 2.51 → **3.21**（+28%） | 4.00 → 4.17（+4%） |
| 132 | 3.28 | 4.05 |

- **GEMV 的頻寬取決於用到幾個 GPC**：64 SM 在 4 個 GPC ≈ 32 SM 在 4 個 GPC；64 SM 分散到 8 個 GPC＝整卡 GEMV 頻寬的 98%。triad 主要看 SM 數。成因未查（存取模式相關的 GPC 層級上限）。
- ⇒ **PD 擺放規則**：decode 拿每個 GPC 的一半 → 用一半 SM 拿到接近整卡頻寬；依 SM 數切（集中在少數 GPC）會損失 25–35% decode 頻寬。
- **溫度**：升溫 2 s 後 GPU 一到 ~59 °C 即 sw thermal 100%，並把 GPU **鎖在 60.0 °C**（功耗 618 → ~575 W、1,908 MHz）；HBM 只有 42–45 °C ⇒ 不是 HBM。像是設在 60 °C 的 GPU 溫度目標（待用 `nvidia-smi -q -d TEMPERATURE` 確認 Target Temperature）。共用資源實際上是「熱預算」。

## M11（`results/639185`、`639186`；`src/analyze_m11.py`）

- **GEMV 每 GPC 頻寬上限：第 2、3 個節點重現**（1.87／2.58／2.56／3.24／3.30 TB/s，與 hgpn058 幾乎相同）。
- **MoE 小 batch（cuBLAS strided batched，32 expert × 8 token、400 MB 權重）效果更強**：32 SM 2→4 GPC 2.13→3.04 TB/s（+43%）；64 SM 4→8 GPC 3.09→**4.04**（+31%）。
- **自寫 decode attention 無 GPC 效果**（1.23 vs 1.23；64 SM 1.31／1.30），但它只跑到 1.3 TB/s、沒撞頻寬上限 ⇒ 不能拿來否定；triad（一般 load、撞到上限）效果也小。
  目前能說的：**cuBLAS 型 kernel 有明顯的 GPC 頻寬上限，一般 load 的 kernel 不明顯**；成因未查。
- **PD microbench 不具代表性**：decode 一步 0.92 ms 中 0.82 ms 是自寫 attention ⇒ 分散 vs 集中只差 3%；共置 decode 都 +11～12%，prefill −10～−16%（兩節點互有勝負）。
- **溫度設定**：`GPU Target Temperature: N/A`，T.Limit 門檻都是相對值（slowdown −2 °C、max operating 0 °C）⇒「鎖 60 °C」成因未查到，不寫進 wiki。

### 下一步
- 用**實際的 decode kernel**（FlashInfer／FA3 decode attention、SGLang 的 MoE kernel）量 GPC 效果，取代自寫 attention；
- 確認那些 kernel 有效果後，重做 PD 擺放實驗。

## M12：實際的 decode attention（`results/639228`；`src/vp_pytenant.py`）

- **PyTorch＋sgl_kernel FA3 在透明 vGPU 下正常**（看到 32／64 SM、shim 重導、cuBLAS／torch kernel 都計到）。
- FA3 `flash_attn_with_kvcache`（Qwen3-235B 形狀：64 q／4 kv head、d=128、batch 64、ctx 4096、page 16，KV 512 MB）：

| 擺放 | p50 | 頻寬 |
|---|--:|--:|
| 32 SM／2 GPC → 4 GPC | 0.3345 → 0.3272 ms | 1.60 → 1.64 TB/s（+2.5%） |
| 64 SM／4 GPC → 8 GPC | 0.1970 → 0.1847 ms | 2.73 → 2.91 TB/s（+6.6%） |
| 132 SM | 0.1557 ms | 3.45 TB/s |

- ⇒ **attention 主要看 SM 數，GPC 分散只多 3–7%**；GEMV／MoE 則多 26–43%。
- FlashInfer 0.6.18 decode：`Unsupported group_size: 16`（kernel 限制）。
- 對 PD 擺放的含意：分散的收益落在 decode 裡的 **MoE／GEMV 部分**；整步收益取決於 MoE 佔 decode 時間的比例 → 下一步用「FA3＋MoE」組成的 decode step 實測。

## M13：真實組成的 decode step 擺放（job 639365，hgpn023；`src/analyze_m13.py`）

decode step＝FA3 decode attention＋MoE（torch.bmm，gate_up＋down，E 個 expert × 8 token），64 SM；prefill＝8192³ matmul，68 SM。

| E | decode 單獨：分散 vs 集中 | decode 共置：分散 vs 集中 | decode 共置變慢（分散／集中） | prefill 共置（分散／集中） |
|--:|--:|--:|--:|--:|
| 0 | −8.2% | +0.6% | +24.5% ／ +13.6% | −18.0% ／ −14.4% |
| 8 | −10.9% | −6.8% | +18.5% ／ +13.4% | −18.7% ／ −15.4% |
| 32 | −14.8% | −10.7%（p99 −14%） | +18.3% ／ +12.9% | −22.0% ／ −17.8% |

## M14：共置時的干擾拆通道（job 639410，hgpn035；decode E=32）

| 加害者（另 68 SM） | decode 分散 | decode 集中 |
|---|--:|--:|
| hmma（只有 tensor→GPC 時脈） | +3.6% | +0.8% |
| triad（只有記憶體） | **+137%** | **+77%** |
| prefill matmul | +19.5% | +15.4% |

- ⇒ 共置時吃掉分散收益的主要是**每 GPC 頻寬埠被共用**，時脈通道只佔 ~3 個百分點。
- 擺放是取捨：**分散＝用更多埠但共用；集中＝埠少但獨享**；最佳解取決於共置者的記憶體流量。prefill（流量小）時分散仍勝（0.595 vs 0.673 ms）。

## M15：兩個頻寬型 tenant（job 639447，hgpn037）

| 兩者都是 | 擺法 | A 單獨 | 共置 A／B／合計 |
|---|---|--:|--:|
| MoE | 各 3 個完整 GPC | 2.37 TB/s | 2.14／2.14／4.28 |
| MoE | 共用 6 個 GPC | 3.89 | 2.19／2.19／4.39 |
| GEMV | 各 3 個完整 GPC | 2.47 | 2.28／2.27／4.55 |
| GEMV | 共用 6 個 GPC | 3.08 | 1.87／1.88／3.75（−18%） |

⇒ 兩個都吃頻寬時，獨佔 GPC 較好（或相同：MoE 兩種都撞 HBM 總量 ~4.3–4.4 TB/s）。

## M16：轉折點 vs prefill 記憶體強度（job 639457，hgpn003）

decode 單獨：分散 0.4965 vs 集中 0.5834（−14.9%）。

| prefill K（單獨頻寬，粗估） | decode 共置 分散 | 集中 | 分散 vs 集中 | prefill it/s（分散／集中） |
|--:|--:|--:|--:|--:|
| 8192（0.14 TB/s） | 0.5975 | 0.6664 | −10.3% | 260.7／267.0 |
| 2048（0.26） | 0.6033 | 0.6742 | −10.5% | 963.0／1016.5 |
| 512（0.59） | 0.6097 | 0.7102 | −14.2% | 3020／3146 |
| 128（1.20） | 0.6679 | 0.8302 | −19.6% | 6746／6926 |

- 實際 prefill 範圍內**分散都勝**（decode −10～−20%），prefill 付 2–5%。
- 對照 M14 triad（純串流）：集中勝 12%（1.034 vs 1.177 ms）⇒ 轉折點在鄰居需求 1.2 TB/s 與 triad 之間 → M17 量準。

## M17：擺放規則的轉折點（job 639491，hgpn003）

decode step（FA3＋MoE E=32，64 SM）vs 68 SM 上的 triad（每次之間插間隔調頻寬需求）：

| triad 需求 | decode 分散 | decode 集中 | 分散 vs 集中 |
|--:|--:|--:|--:|
| 0.45 TB/s | 0.5005 | 0.5846 | −14.4% |
| 0.80 | 0.5012 | 0.5870 | −14.6% |
| 1.33 | 0.6405 | 0.7313 | −12.4% |
| 2.27 | 0.8248 | 0.8224 | +0.3% |
| 3.93 | 1.1753 | 1.0347 | +13.6% |

**擺放規則**：鄰居頻寬需求 < ~2.3 TB/s（約 HBM 峰值一半）→ 頻寬型 tenant 分散到所有 GPC；> ~2.3 TB/s → 各自獨佔 GPC。
實際 prefill（0.1–1.2 TB/s）落在「分散」區 ⇒ 同卡 PD 分散 decode：decode step −10～−15%，prefill −2～−5%。
鄰居 ≤0.8 TB/s 時分散的 decode 幾乎不受影響（0.5012 vs 單獨 0.4976）。

## S1 系列：SGLang 在透明 vGPU 下（Qwen3-4B bf16，單 server；`results/639652`、`639663`、`639846`、`639857`）

| 組態 | 輸出 tok/s | median ITL | median TTFT |
|---|--:|--:|--:|
| 原生、graph | 4,853–4,902 | 9.6 ms | 1,638–1,796 |
| 原生、無 graph | 3,372 | 17.2 | 1,674 |
| vGPU 64 SM 分散、無 graph | 2,694–2,727 | 18.4–18.9 | 2,528–2,551 |
| vGPU＋graph（shim3：擷取時逐 kernel fork/join） | 1,580 | 46.5 | 2,578 |
| vGPU＋graph（shim4：graph launch 重導） | 3,494 | 11.9 | 2,514 ⚠ 其實跑在整卡 |
| vGPU＋graph（shim6：在 vGPU 內擷取） | — | 卡死 | — |

- **graph 節點帶著擷取當下的 context**：送到 green-context stream 重播也不受限制（S1c：132 SM）。`CUDA_KERNEL_NODE_PARAMS_v2.ctx` 只對 `kern` 節點有效、對 `func` 節點忽略，且沒有 CUfunction→CUkernel 的 API。
- 在 vGPU 內擷取（shim6）能讓 graph 受限（32 SM），但 SGLang 會卡死：擷取期間只有 kernel 被搬到 vGPU stream，app 在 s 上的 event／memcpy 沒跟著搬，跨 stream 順序壞掉（推論）。
- 擷取期間 shim 做 lazy init（host alloc、載 probe、建 event）會讓 global-mode capture 失效 → shim5 起擷取期間只計數。
- 正確性：vGPU 無 graph 的 temperature-0 輸出，3 題中 2 題與原生逐字相同、1 題 ~15 token 後分岔（SM 數不同 → kernel 切分／加總順序不同），文字正常。
- ⇒ 改走 SGLang 內建的 **pdmux**（同程序、green context）＋ sitecustomize 換掉 `create_greenctx_stream_by_value`，用 `vp_gc.so` 依 GPC 小塊建 stream（S2）。

## S2 系列：SGLang pdmux（同程序、green context 的同卡 PD）＋ GPC 擺放（`results/639945`、`639962`、`640023`）

做法：`src/pyhook/sitecustomize.py`（PYTHONPATH 注入）
- 換掉 `sgl_kernel.spatial.create_greenctx_stream_by_value`：用 `src/vp_gc.cu`（`vp_gc.so`）依指定 8-SM 小塊建兩條 green-ctx stream；`VP_PDMUX_SMIDS=1` 印出 stream 實際的 SM。
- 修 SGLang 0.5.19 pdmux 的 bit-rot：mixin 讀 `self.gpu_id`／`self.tp_size`，Scheduler 已搬到 `self.ps` → import hook 給 mixin 加 `__getattr__` fallback 到 `self.ps`（`VP_PDMUX_FIX=1`）。
- pdmux 前提：`--chunked-prefill-size -1 --disable-overlap-schedule`；設定檔一組切法 `[68, 64, 0]`（prefill／decode 並行時固定用它）。

實際 SM（smid 探針）：
- **default（依 SM 數）**：要 68／64，實得 prefill 72、decode 60；decode＝GPC1–7 的後半＋剩餘 ⇒ 碰巧接近「分散」。
- spread：decode＝SM 0–63（8 個 GPC 的前半）；conc：decode＝小塊 1,8,2,9,3,10,4,11。

S2c（hgpn001，Qwen3-4B，in 2048／out 256、400 req @16/s，n=1）：

| 擺放 | tok/s | TTFT p50 | ITL p50 | ITL p99 |
|---|--:|--:|--:|--:|
| 無 pdmux（S2） | 3,420 | 76 | 12.08 | 202 |
| default | 3,461 | 383 | 15.41 | 34.1 |
| spread | 3,432 | 469 | **14.40** | **30.0** |
| conc | 3,417 | 442 | 15.18 | 31.5 |

方向與 microbench 一致（分散 ITL −5%），但 n=1、差距小 → S3 重複三輪。

## S3／S4：真實 serving 上 GPC 擺放沒有可量測效果（`results/640030`、`640071`）

| 工作負載 | 擺放 | tok/s | TTFT p50 | ITL p50（範圍） | ITL p99 | 每步 decode（log 推算） |
|---|---|--:|--:|--:|--:|--:|
| in 2048／out 512 | default | 4,626 | 286 | 18.05（17.97–18.14） | 42.4 | 21.45 |
| | spread | 4,673 | 300 | 18.26（18.05–18.41） | 39.9 | 21.25 |
| | conc | 4,642 | 296 | 18.37（18.13–18.77） | 40.5 | 21.14 |
| in 128／out 128 | default | 7,228 | 36 | 16.13（15.24–16.70） | 27.7 | 13.99 |
| | spread | 7,197 | 37 | 15.44（14.55–16.34） | 27.3 | 14.02 |
| | conc | 7,189 | 37 | 15.69（14.80–16.38） | 27.0 | 14.13 |

- S2c 的「分散 −5%」是雜訊（n=1）。
- 長序列時 decode 以 KV 讀取為主（~40 GB／步 vs 權重 8 GB），attention 本來就不吃 GPC 分散（M12）；
  短序列時每步 ~14 ms，但 4B 模型的 decode kernel 本身只要 ~3 ms ⇒ **pdmux 每步大部分時間不在 decode kernel**（推論：與 prefill 切塊的同步、排程），GPU 端差異被稀釋。
- SGLang 預設切法碰巧已近似分散（decode 60 SM 分布在 7 個 GPC）。
- ⇒ 真實 serving 的驗證需要「decode kernel 主導每一步」的情境（更大的 MoE 模型）；目前磁碟不夠（/home 3.9 GB、/work 11 GB）。

## Q1（qwen）：硬體會把小 grid 分散到所有 GPC（job 640075，hgpn042；`results/640075/vp_qwen_moe.py`）

| DeepGEMM masked grouped GEMM（bf16 fallback；E=32、gate_up＋down、1.2 GB 權重） | T=8 | T=32 |
|---|--:|--:|
| 整卡 132 SM | 3.71 TB/s | 3.71 |
| `set_num_sms(64)`，硬體擺放 | 3.57 | 3.56 |
| green ctx 64 SM 分散（8 GPC） | 3.60 | 3.60 |
| green ctx 64 SM 集中（4 GPC） | 2.93 | 2.94 |

- 每 SM 一個 block 的 grid 分布（每 GPC block 數）：32 → [11,3,3,3,3,3,3,3]；64 → [12,8,8,8,7,7,7,7]；108 → [16,13,13,13,13,13,14,13]；120 → [16,15,…]。（GPC0 偏多是因為剩餘的 SM 編號被歸到 GPC0／6／7 的推定。）
- ⇒ **qwen 的 `set_num_sms`、drafter 108-CTA GEMM、decode FA3 105–120 tile 都已經被硬體分散到 8 個 GPC**，GPC 擺放沒有改進空間；只有明確分區（green ctx／MIG／libsmctrl）擺錯才會損失（集中 −18%）。
- DeepGEMM 這版 `per_token_cast_to_fp8` 需要 `use_ue8m0` 參數，FP8 路徑沒跑；擺放結論不受影響。

## MP1：MPS SM 百分比 vs Green Context（job 640845，hgpn040，2 輪；`results/640845/mp1.out`）

- **MIG**：nano4 H200 `mig.mode.current=Disabled`，要管理員權限才能開 ⇒ 無法實測，只能引用文獻。
- MPS 百分比：A 25% → 32 SM、B 36% → 46 SM；48% → 62 SM（`sms_seen`）。

| 測項 | Green 分散／交錯 | Green 集中／對齊 | MPS 百分比 |
|---|--:|--:|--:|
| FFMA 受害者 vs HMMA 加害者（單獨 0.778 ms） | 交錯 **+8.8%** | 對齊 0.0% | **+0.06%**（p99 r2 0.845） |
| GEMV b=32 單獨，it/s | 分散 19.1k（64 SM） | 集中 15.7k | 18.5k（62 SM） |
| MoE 單獨，it/s（整卡 9.25k） | 分散 9.14k | 集中 7.15k | 8.42k（62 SM） |
| MoE＋GEMM 共置：A it/s／p99 | 7.04k／0.146 ms（B 56 SM） | 6.17k／0.168 | 6.00k／0.20（B **68 SM**） |

- MPS 百分比在這次的配置下**沒有 GPC 時脈耦合**（推測 MPS 給的 SM 集合沒有和對方共用 GPC；只有一種配置、一個節點，未驗證成因）。
- 頻寬：MPS 接近「分散」（GEMV −3%、MoE −8%，且少 2 SM），遠好於集中 ⇒ 硬體自己分散。
- 共置：MPS 下 MoE 比單獨慢 29%、p99 最差；但 B 拿到 68 SM（Green 只有 56），不是同條件比較。
- ⇒ MPS 百分比「碰巧」避開 GPC 的兩條通道，但功耗／頻寬共置干擾仍在，而且不能指定 SM、不能在執行中調整比例。

## S5：pdmux 的 prefill 准入控制，第一版（job 640869，hgpn022；`results/640869/`，控制器 `src/pyhook2/sitecustomize.py`）

控制旋鈕：pdmux 的 `split_forward_token_budget`（每個 decode 迭代送出的 prefill 層數 = budget // prefill token 數，至少 1 層）。
控制器在 scheduler 程序內：量 decode 結果之間的間隔（decode step）＋ NVML，每 100 ms 記一列。Qwen3-4B、in 2048／out 512、12 req/s。

| arm | tok/s | TTFT p50 | ITL p50 | p90 | p99 | ≤25 ms | 功耗中位數 | 撞上限% | SM MHz 中位數 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| base（無 pdmux） | 4,732 | 61 | 16.3 | 45.6 | 111.6 | 86% | — | — | — |
| budget 65536（預設） | 4,707 | 234 | 17.5 | 31.1 | 37.9 | 66% | 688 W | 86% | 1,718 |
| 8192 | 4,202 | 2,987 | 21.8 | 23.2 | 30.3 | 94% | 682 | 85% | 1,950 |
| 2048 | 4,214 | 3,015 | 21.8 | 23.2 | 30.5 | 93% | 681 | 83% | 1,950 |
| itl（SLO 20 ms） | 4,237 | 2,592 | 21.8 | 23.5 | 33.5 | 93% | 679 | 87% | 1,950 |
| therm（SLO 20 ms） | 4,209 | 2,992 | 21.8 | 23.3 | 30.7 | 93% | 680 | 87% | 1,950 |

- **P0：真實同卡 PD serving 有 85% 的時間撞 700 W 功耗上限**（sw power cap），溫度 ≤62 °C、沒有 thermal 事件 ⇒ 這個節點上是功耗通道，不是溫度。
- budget 是 ITL 尾巴 ↔ TTFT／吞吐的取捨：小 budget 讓 prefill 每步只跑 1 層，prefill 幾乎一直和 decode 並行 ⇒ decode step 穩定在 21.6 ms（p50 變差、p90／p99 變好），prefill 進度變慢、佇列堆積 ⇒ TTFT 10 倍、吞吐 −11%。
- SLO 20 ms 達不到 ⇒ 控制器把 budget 壓到最小，和固定小 budget 一樣。therm 模式在功耗上限時也砍（PCAP 位元），同樣壓到最小。
- 功耗幾乎不隨 budget 變（679–688 W）：budget 只改 prefill 的切法，不改 prefill 的總工作量 ⇒ **budget 不是功耗旋鈕**。要動功耗得改 prefill 的 SM 數或插間隔（下一步）。

## S6（job 640951，hgpn010）：節點異常，無結果
- server 啟動 312–348 s（正常 ~48 s）、生成吞吐 ~1,000 tok/s（正常 ~4,700）⇒ 每個 arm 被 600 s 上限砍掉，bench 沒跑完，22 分鐘 TIMEOUT。之後排除 25a-hgpn010。
- 沒重跑：第一性原理檢討（見下）認為 budget 准入控制打錯目標，改先拆解 decode step（S7）。

## 第一性原理檢討（2026-10-30）
- decode 吃頻寬、對時脈不敏感；prefill 吃運算與功耗 ⇒ 功耗上限主要傷 prefill，用功耗控制保護 decode ITL 打錯目標。
- pdmux 是單執行緒鎖步迴圈（decode 送出 → prefill 幾層送出 → 等 decode）；4B 的 decode kernel ~3 ms、每步 14–21 ms ⇒ 推論瓶頸在 CPU／排程。S5 小 budget 讓 ITL p50 變差也符合。
- 更好的設計假說：decode 分區依「吃滿 HBM 的最少 SM＋分散所有 GPC」切，其餘 SM 與功耗給 prefill；decode／prefill 兩迴圈解耦。先用 pyhook3 拆解 decode step（GPU span／CPU 時間／prefill 送出時間）驗證。

## S7：30B MoE 真實 serving 的 GPC 擺放＋decode step 拆解（job 641006，hgpn001；`results/641006/`）

Qwen3-30B-A3B-Instruct-2507-FP8，in 512／out 512，320 req @10/s；pdmux 預設 budget；pyhook3 計時。

| arm | ITL p50 | p90 | p99 | 每步 p50 | decode GPU | decode CPU | prefill 每次 CPU | 功耗 | 撞上限 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| base（無 pdmux） | 12.03 | 14.2 | 235.8 | — | — | — | — | — | — |
| conc | 12.68 | 72.5 | 74.8 | 12.27 | 10.73 | 0.60 | 68.2 ms | 398 W | 0% |
| default | 12.68 | 72.6 | 75.0 | 12.27 | 10.73 | 0.61 | 68.3 | 398 | 0% |
| spread | 12.75 | 73.3 | 77.1 | 12.35 | 10.73 | 0.60 | 68.9 | 394 | 0% |

- **GPC 擺放在 30B 上也沒差**：decode GPU 時間三組都是 10.73 ms。推估 decode 實際頻寬約 2.7 TB/s，低於集中擺放的上限（約 2.9–3.1 TB/s），撞不到 GPC 埠。
- 這個負載下功耗只有 ~400 W，沒有功耗通道。
- **ITL 尾巴（p90／p99 ≈ 72 ms）來自 CPU 鎖步迴圈**：每次 prefill 的 `run_batch` 佔住 scheduler 執行緒約 68 ms（每秒約 7.7 次）；這段時間 decode 送不出去 ⇒ 約 10% 的 decode step 拉長到 ~72 ms，而 decode GPU 時間的 q90 只有 12 ms。
  （68 ms 是純 Python 送出 48 層 eager MoE，還是 run_batch 內有同步在等 prefill GPU 跑完，還沒分開。）
- ⇒ 同卡 PD 的 ITL 尾巴主因不是 GPU 干擾（頻寬、時脈、功耗），而是**單執行緒鎖步排程**。解法是 decode／prefill 兩迴圈解耦，不是功耗或准入控制。

## S8／S8b：解耦 pdmux 迴圈（job 641994 失敗、642022 成功，hgpn015；`src/pyhook4/sitecustomize.py`）

- py-spy（S8 sync_r0）：prefill 的 CPU 時間散在 MoE／FP8 量化／attention 的 Python op wrapper，沒有集中在同步點 ⇒ 68 ms 是 Python 逐顆送 kernel。
- 解耦版：整個 prefill forward 由 worker thread 在 prefill green-ctx stream 送出；scheduler 執行緒持續推 decode，prefill 完成事件觸發後才 merge。
  S8 失敗原因：`forward_context._current` 是模組全域（原始碼註解要求多執行緒時改 ContextVar）⇒ 以 `__code__` 替換成 thread-local。`sys.setswitchinterval(0.0005)`。

Qwen3-30B-A3B FP8，in 512／out 512，320 req @10/s，ABBA：

| arm | tok/s | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 |
|---|--:|--:|--:|--:|--:|
| sync r0 | 4,148 | 93 | 176 | 12.21 | 73.0 |
| async r0 | 4,204 | 112 | 183 | 11.55 | **19.3** |
| async r1 | 4,205 | 114 | 182 | 11.70 | **19.3** |
| sync r1 | 4,138 | 97 | 368 | 12.44 | 74.3 |

- **ITL p99 −74%（73.7 → 19.3 ms）**，p50 −5%，吞吐 +1.5%，TTFT p50 +18 ms（GIL：prefill 執行緒送 kernel 時讓出給 decode）。temperature 0 輸出逐 token 相同。

## 主軸定案（2026-10-30，使用者選 A）：「切開 SM 不等於隔離」
vGPU 只切 SM；效能還取決於四條共用通道（功耗／溫度、同 GPC 時脈、每 GPC 頻寬埠、主機端排程）。逐條量化、何時誰主導、各自對策；同卡 PD 當案例（microbench 以為的 GPU 干擾在真實 serving 不是主因）。
待補：(1) 高負載 PD（撞功耗上限）時四通道各佔多少；(2) 「哪條通道在什麼條件主導」總表；(3) 各對策效果驗證。

## S9：高負載同卡 PD（job 642612，hgpn004；30B，in 2048／out 256，320 req）

| arm | ITL p50／p90／p99 | 每步 | decode GPU | decode CPU | 功耗 | 撞上限 | MHz |
|---|---|--:|--:|--:|--:|--:|--:|
| 解耦 8 req/s | 10.1／15.3／21.5 | 9.7 | 8.8 | 0.58 | 531 W | 26% | 1,980 |
| 解耦 14 | 17.5／23.5／32.5 | 17.0 | 15.8 | 0.97 | 649 | 68% | 1,965 |
| 解耦 20 | 26.0／32.4／45.3 | 27.2 | 25.1 | 0.72 | 687 | 78% | 1,800 |
| 鎖步 20 | 26.6／31.7／42.9 | 26.6 | 25.0 | 0.63 | 688 | 77% | 1,815 |

- 高負載時瓶頸回到 GPU：decode GPU 佔每步 92%，解耦與鎖步幾乎一樣（通道 ④ 不再主導）。
- decode GPU 8.8 → 25 ms 混了三個因素：batch 變大（應有）、與 prefill 爭頻寬（③）、功耗上限降頻 −9%（①）。→ S10 逐步記錄 batch／prefill 是否在跑／時脈來拆。

## S10：高負載 decode step 拆解＋擺放（job 642890，30B，20 req/s，解耦；`src/analyze_steps.py`）

逐步記錄（pyhook5）：沒有 prefill 在跑的 step 擬合 `gpu = a + b·bs + c·seq_sum`，有 prefill 時的超出量 = 干擾＋SM 變少。

| arm | ITL p50／p99 | prefill 在跑的比例 | decode GPU 無 prefill／有 prefill | 超出（中位數） | 超出：時脈 <1,900／≥1,900 |
|---|---|--:|--:|--:|--:|
| default a | 27.2／43.3 | 66% | 12.1／24.7 | +11.1 ms（+82%） | +11.5／+5.5 |
| spread | 25.4／44.5 | 72% | 11.2／22.4 | +9.0（+69%） | +9.3／+4.6 |
| conc | 25.4／46.1 | 71% | 11.1／22.5 | +9.1（+69%） | +9.4／+4.3 |
| default b | 26.2／43.4 | 67% | 13.0／24.4 | +11.1（+82%） | +11.6／+5.1 |

- 高負載時 decode 有 prefill 同時在跑時 GPU 時間近乎翻倍（+69～82%）。
- spread ≈ conc（GPC 擺放仍無差）；default 多 2 ms（decode 60 SM vs 64 SM）。
- 超出量在低時脈（撞功耗上限、prefill 重）時是高時脈時的 2 倍；無 prefill 的 step 在低時脈下殘差 ≈0（decode 本身對時脈不敏感）⇒ 低時脈時的額外超出較可能是同時段 prefill 更重的頻寬競爭，而非時脈本身（相關性，未證因果）。
- 「超出」混了 SM 變少（132→64）與干擾 → S11 把 decode-only 也釘在 64 SM。

## S11：分開「SM 變少」與「被 prefill 干擾」（job 643271，30B，20 req/s，解耦＋spread，ABBA）

| arm | tok/s | ITL p50／p99 | decode GPU 無 prefill | 有 prefill | 超出 | 超出：低時脈／高時脈 |
|---|--:|---|--:|--:|--:|--:|
| full a（無 prefill 時用 132 SM） | 3,781 | 25.0／43.1 | 11.1 | 22.2 | +9.0（+69%） | +9.5／+4.9 |
| pin a（一直 64 SM） | 3,615 | 25.3／40.9 | 14.3 | 22.0 | +4.4（+27%） | +4.6／+3.8 |
| pin b | 3,612 | 25.5／48.1 | 14.4 | 22.7 | +4.3（+25%） | +4.5／+3.6 |
| full b | 3,780 | 24.7／41.4 | 11.0 | 22.0 | +8.9（+70%） | +9.3／+4.6 |

**高負載 decode 變慢的拆解（相對整卡單獨 11.1 ms → 有 prefill 22.1 ms）**：
- SM 變少（132 → 64）：+3.3 ms（+29%）——分區本身的代價，不是干擾。bs≈80 的 MoE decode 不是純頻寬綁，SM 少就慢。
- 和 prefill 共置的干擾：+4.4 ms（+26%）；其中時脈／功耗相關的部分（低時脈 − 高時脈）只有 ~0.8 ms，主要是記憶體／頻寬類競爭（高時脈時也有 +3.7 ms）。
- 時脈：無 prefill 的 step 在低時脈下殘差 +0.2～0.7 ms，小。
- pin 讓吞吐 −4.4%（沒 prefill 時也只用 64 SM），ITL 不變 ⇒ 單純釘住不划算。

## S12：分區 vs 優先權共享 vs 時間混批次（job 643531，30B，in 2048／out 256，20 req/s，n=1）

| arm | tok/s | TTFT p50 | ITL p50 | ITL p99 |
|---|--:|--:|--:|--:|
| chunk4k（無 pdmux、時間混批次） | 3,778 | 852 | 15.3 | 227.0 |
| pd_spread（解耦＋分區 68／64） | 3,792 | 1,262 | 24.9 | 39.5 |
| **pd_prio（解耦、不分區、decode 高優先權 stream）** | **3,842** | 1,090 | **21.1** | **32.9** |
| chunk8k | 3,817 | 731 | 15.3 | 219.2 |

- **不分區＋優先權勝過分區**：ITL p50 −15%、p99 −17%、吞吐 +1.3%、TTFT −14%（work-conserving：decode 用不完的 SM 給 prefill，反之亦然）。n=1，待重複。
- 時間混批次 ITL p50 最低（15 ms，權重只讀一次）但 p99 220 ms；不過「共用權重」不符合虛擬化的租戶前提（租戶是不同程式），只當參考，不進主論述。
- 2026-10-30 使用者提醒：重點是虛擬化，PD 是場景 → 建議主場景改為兩個獨立程序的多租戶（待確認）。

## S13：真實多租戶（兩個獨立程序，MPS；job 643938，hgpn001）

租戶 A：SGLang Qwen3-4B（CUDA graph），in 1024／out 256，8 req/s。租戶 B：vp_tenant5 gemm（8192³，吃運算＋功耗）或 triad（吃頻寬），60 s。

| 隔離 | B | A ITL p50／p99 | A TTFT p50／p99 | B it/s（單獨：全卡／50%） |
|---|---|---|---|--:|
| A 單獨（全卡） | — | 4.6／19.0 | 30／66 | — |
| 不隔離 | gemm | 10.6／226 | **3,341／23,229** | 566（598／384） |
| 不隔離 | triad | **43.1**／224 | 175／2,830 | 2,164（2,465／2,476） |
| A 單獨（50%） | — | 5.1／31.9 | 42／116 | — |
| MPS 50／50 切分 | gemm | 8.0／75 | 65／185 | 337 |
| MPS 50／50 切分 | triad | 16.2／113 | 82／239 | 2,101 |
| MPS 優先權（B 低） | gemm | 10.5／141 | 4,208／23,235 | 567 |
| MPS 優先權（B 低） | triad | 36.1／236 | 162／2,369 | 2,149 |

- **不隔離：災難**。GEMM 讓 A 的 TTFT 從 30 ms 變 3.3 s（B 的長 kernel 佔住 SM，A 的 prefill 排不進去）；triad 讓 A 的 ITL p50 變 9 倍。
- **MPS 優先權幾乎沒用**（跨程序）：priority 只決定「待發的 block 誰先」，B 的 kernel 一旦佔住 SM 就不會讓（無搶占）；頻寬競爭也不受 priority 管。對比 S12：同程序內 stream 優先權有效（prefill kernel 短、混合）。
- **SM 切分擋掉大部分 SM 搶占，但擋不住頻寬**：A＋triad 仍 ITL p50 3.2×（16.2 vs 5.1）、p99 3.5×；A＋gemm p50 +57%（功耗／頻寬／L2）。
- B=triad 用 50% SM 就拿到全卡頻寬（2,476 vs 2,465 it/s）⇒ 對頻寬型租戶，SM 切分根本限不住它的頻寬（與 M10 一致）。

## S12b：重複 S12（job 643962，hgpn003，ABBA）
prio a／b：ITL p50 21.11／21.12、p99 32.6／38.5、3,846 tok/s；part a／b：24.70／25.32、39.4／41.7、3,777 ⇒ **同程序內優先權勝過分區重現**（p50 −15%、吞吐 +1.8%、TTFT −18%）。

## MP2：多租戶隔離方式 × 通道（job 643961，hgpn015，兩個獨立程序＋MPS，2 輪）

受害者 A p50 變慢（相對 A 單獨；pct 相對 A 單獨 50%）／B it/s：

| A ＼ B | 機制 | hmma（tensor／同 GPC 時脈） | gemm（SM 佔用＋功耗） | triad（頻寬） |
|---|---|--:|--:|--:|
| ffma（時脈綁） | 不隔離 | +32% | +206% | +27% |
| | MPS 優先權 | +32% | +207% | +27% |
| | MPS 50% | +9% | +17% | +1% |
| | green（A 每 GPC 一半） | +9% | +17% | 0% |
| gemv32（頻寬綁） | 不隔離 | +14%（p99 +721%） | +81%（p99 +4,080%） | +906% |
| | MPS 優先權 | 同不隔離 | 同不隔離 | 同不隔離 |
| | MPS 50% | +19% | +27% | +78% |
| | green | 0% | +22% | +97% |
| moe（頻寬綁） | 不隔離 | +9%（p99 +299%） | +1,562% | +296% |
| | MPS 優先權 | 同不隔離 | 同不隔離 | 同不隔離 |
| | MPS 50% | +24% | +29% | +59% |
| | green | +1% | +34% | +112% |

單獨跑的分區代價：MPS 50% 讓 gemv／moe 慢 16～20%，green「每 GPC 一半」只慢 1～8%（GPC 分散）。
- **MPS client priority 跨程序完全無效**（每格與不隔離相同）。
- **分區擋掉 SM 佔用**（moe＋gemm +1,562% → +29～34%），**擋不住頻寬**（+59～112%）與功耗／運算（+17～34%）。
- 同 GPC 時脈（ffma＋hmma）分區後仍 +9%（A、B 共用 GPC）⇒ 要 GPC 對齊。
- 頻寬型鄰居很重（triad ~4 TB/s）時，green 分散比 MPS 差（+97～112% vs +59～78%）⇒ M17 的轉折點在多租戶重現。

## S14：hypervisor 端頻寬／功耗 balloon（job 644080，hgpn040；MPS 50／50 ＋ `src/vp_balloon.py`）

B 在 shim 下（VP_TENANT=B）；balloon 讀 A 的 SGLang ITL histogram，p90 > 10 ms 就把 B 的 pace 加倍、< 8 ms 乘 0.8（每 0.25 s）。

| arm | A ITL p50／p99 | A TTFT p50／p99 | B it/s | 平均 pace |
|---|---|---|--:|--:|
| A 單獨（50%） | 5.03／32.4 | 41／120 | — | — |
| ＋triad，無 balloon（兩次） | 16.3～16.4／112～113 | 81／246～252 | 2,067～2,071 | 0 |
| ＋triad，balloon（兩次） | **5.56～5.63／37.3～37.9** | 44～45／121～123 | 966～971（−53%） | 11.8～12.3 ms |
| ＋gemm，無 balloon | 8.0／74 | 65／190 | 342 | 0 |
| ＋gemm，balloon | **5.61／44** | 46／123 | 203（−41%） | 13.8 ms |

- balloon 把 A 拉回接近單獨（ITL p50 +11%、p99 +15～36%），B 付 41～53% 吞吐。兩次重複一致。
- 已知缺點：A 沒有流量時（histogram 沒有新 token），balloon 不會放氣 → B 白白被壓。之後加「A 閒置就放氣」。
- 這類「依高優先權租戶表現調低優先權租戶送出速率」有前例（TGS，NSDI'23），要比較。

## 前例查核（2026-10-30 晚，多租戶隔離機制）
- **TGS（NSDI'23）**：控制訊號＝production kernel 到達率，AIMD 調 opportunistic 的 kernel 送出率，container／time-slicing ⇒ **我們的 AIMD balloon 主體已有**；差別只在訊號（A 的 ITL vs SLO）與 MPS 空間共享。
- **FGPU（RTAS'19）**：SM affinity＋DRAM bank page coloring 硬切頻寬（改 driver、改應用）。
- **HAMi-core**：launch 路徑 token bucket，依 NVML 利用率補 token；無頻寬／功耗、無 SLO。
- **Orion（EuroSys'24）**：離線分 compute／memory，BE kernel 只在 profile 相反時送 ⇒ **「按類別決定送不送」已有**（同程序）。
- **Harli（arXiv 2511.11729）**、**LLMStation（ATC'25）**：對齊 decode step 調 SM／暫停（同程序協同設計）。FIKIT：填 kernel 空隙（time-slicing、不適用 MPS）。
- **Mosaic（2610.07504）**明寫未建模 power throttling；iGniter 只把功耗當預測項。persisting L2 做多租戶隔離：沒找到（MPS 下 set-aside 共用，效果可能有限）。MPS client priority：官方只說是 hint，沒找到正式量化。
- ⇒ **最清楚的空白：跨程序、黑盒下，「SM 切分擋不住功耗干擾」＋主動控制器**；分通道節流的新意只剩「功耗當獨立通道、依 A 的通道敏感度節流對應類別」。

## S15：依通道配對節流（job 644240；shim7 依 kernel 名稱分類、balloon2 只 pace 指定類別、A 閒置放氣）

B = mix（每輪 4×triad＋1×GEMM 8192³，單一 stream、每輪同步），MPS 50／50。

| arm | A ITL p50／p99 | B it/s | 平均 pace |
|---|---|--:|--:|
| A 單獨 | 5.03／32.0 | — | — |
| 無控制 | 9.48／94.7 | 214（單獨 50%：246） | 0 |
| 全部節流（兩次） | 5.52／40.0、5.26／35.4 | 106、99 | 12.8、17.5 ms |
| 只節流頻寬類（兩次） | 5.57／39.7、5.55／39.7 | 107、110 | 14.5、16.6 ms |
| 只節流運算類 | 5.61／42.8 | 110 | 25.4 ms |
| triad＋全部節流（v2） | 5.36／35.5 | 936（S14：966） | 15.7 ms |

- **負結果：分類別節流對 B 沒有好處**（B 都是 ~100–110 it/s，−50%）。原因是結構性的：B 的兩類 kernel 在同一條 stream 串行、每輪同步，延遲任何一類都等於延遲整輪；控制器自動補償（只節流運算類時 pace 拉到 25 ms，因為每輪只有 1 次 GEMM launch）。
  ⇒ 分類別節流只對「各類工作彼此獨立（不同 stream／執行緒）」的租戶有意義；Orion 的做法有效也是因為它決定的是哪些 kernel 送出，而非延遲序列中的某一顆。
- A 閒置放氣在這個負載下沒差（A 一直有流量）。

## S16（job 644309）：作廢——prefix cache 命中
- 每個 arm 用同一批 random-ids prompt，SGLang radix cache 命中 ⇒ 4096-token 請求 E2E 只有 16 ms，A 沒有做 prefill。
- ⚠ **S13–S15 同樣問題**：同一 server 上後面的 arm 會命中前面 arm 的 prompt ⇒ 這些表裡的 **TTFT 跨 arm 比較受快取污染**；ITL（decode）不受影響，結論以 ITL 為準。之後一律 `--disable-radix-cache`。
- 意外觀察：B=GEMM（66 SM）＋輕載 A 時功耗只有 ~525 W，但 **sw thermal 降頻 70% 時間**（reason 0x20）；黑盒 power balloon（B −18%：394 → 321 it/s）把功耗壓到 ~465 W，thermal 降頻降到 3%、時脈回到 1,979 MHz。
- → S16b（job 644351）：關 radix cache、A 6 req/s、balloon4 power 模式也對 thermal／hw slowdown 觸發。

## S13b／S14b（644364／644365）：hgpn007 節點異常，TIMEOUT
- 兩個都排到 hgpn007：B gemm 只有 122 it/s（正常 598）、server 啟動 ~340 s、A ITL 49 ms（正常 4.6）⇒ 節點異常，作廢。之後排除 25a-hgpn007、25a-hgpn010。

## S16b（644351）：A 側無效——請求超過 context
- `--random-input-len 4096` 加模板 → 4,164～4,260 tokens > `--context-length 4096`，**server 全部拒絕**，但 bench 仍算 Successful ⇒ A 沒做 prefill（A 單獨 142 W、E2E 15 ms）。S16 同樣問題。
- B 側仍有效：B=GEMM（66 SM）＋A 幾乎閒置時 ~600 W、**sw thermal 76～78%**、1,930 MHz；黑盒 power balloon（B −24%：394 → ~300 it/s）→ ~505 W、thermal 0%、1,974 MHz。
- 修正 → S16c（input 3072、context 8192）；job 腳本加 `rejected_in_log` 檢查。重送 S13b／S14b／S16c = 644508／644509／644507。

## S16c：**SM 切分擋不住功耗干擾；黑盒功耗 balloon 擋得住**（job 644507，hgpn015，無 prefix cache）

A = SGLang Qwen3-4B，prefill 為主（in 3072／out 8，6 req/s）；B = GEMM 8192³（shim7）；每個 arm 都是 MPS 50／50。

| arm | A E2E p50／p99 | A TTFT p50 | 功耗 | 撞上限 | MHz | B it/s |
|---|---|--:|--:|--:|--:|--:|
| A 單獨（前／後） | 216／1,434、214／1,428 | 104、102 | 318 W | 0% | 1,980 | — |
| 切分、不控制（兩次） | **411／1,807、410／1,816** | 193、191 | 640 | 76～80% | 1,800 | 357 |
| 切分＋A 的 TTFT SLO（兩次） | 413、404 | 189、194 | 640 | 81% | 1,804 | 357（SLO 432 ms 太鬆，沒觸發） |
| **切分＋黑盒 power balloon（兩次）** | **238／1,435、246／1,429** | 108、107 | 487 | 14% | 1,976 | 150（−58%） |

- **SM 已經切開，A 的 prefill 仍慢 90%**：B 的 GEMM 把整卡推到 700 W 上限（76～80% 時間），全晶片時脈 1,980 → 1,800 MHz，A 的 prefill 是時脈綁。
- **黑盒 power balloon（只讀 NVML 功耗與降頻原因，不看 A 的任何指標）**把 A 拉回 +10～14%（TTFT +4%），代價 B −58%。
- SLO 控制器沒觸發：SLO 取「單獨中位數 ×2」，比干擾後的 p90 還鬆 ⇒ 依應用指標的控制器要調參，黑盒功耗控制不用。

## S13b／S14b：無 prefix cache 重跑（644508 hgpn018、644509 hgpn029）——結論重現
- S13b：不隔離＋gemm A TTFT p50 3,258 ms（單獨 31）；**MPS 優先權與不隔離相同**（3,206 ms、ITL 10.49 vs 10.51）；切分＋triad ITL 16.65（單獨 4.88）；切分＋gemm 7.85。不隔離＋triad ITL 29.0（S13 為 43.1）。
- S14b：切分＋triad ITL 16.3 → balloon 5.40／5.36（B 2,090 → 984／1,034，−51%）；切分＋gemm 7.88 → 5.55（B 348 → 196，−44%）。

## 前例查核：三種功耗隔離語義（2026-10-30 晚）
| 語義 | CPU／VM | 單 GPU 多租戶 | 最接近 |
|---|---|---|---|
| 1 優先權（撞上限只壓低優先） | 已有（Heracles ISCA'15；Guliani & Swift EuroSys'19 嚴格優先權） | 部分（TGS／Tally／Mosaic 依效能干擾限速，非功耗；Mosaic 自承不建模 power throttling） | 新穎度中：觸發＝整卡功耗／溫度，致動器＝launch pacing |
| 2 靜態切分（每租戶固定瓦數） | 已有（Cinder taps EuroSys'11、Power Containers duty-cycle ASPLOS'13、VirtualPower soft scaling SOSP'07、VPM tokens） | **沒找到**（Vamja 2501.17752 只歸屬不執行；PEACE／Arima／PctoDL 是整卡上限＋選切法；2604.08451 只量測「MIG 不隔離功耗」） | 致動器概念（時間域節流代替分開調頻）CPU 已有；新在 GPU 上的組合 |
| 3 份額＋可借用 | 已有（EuroSys'19：power／frequency／performance shares，min-funding revocation；**結論 power shares 隔離最差、frequency shares 最穩**） | **沒找到** | GPU 只有一個時脈，frequency shares 做不到 ⇒ 正面處理「借用者把時脈拉低、被保證者也降頻」是可辯護的貢獻 |
- 報告必引：EuroSys'19（同一個共用時脈問題的 CPU 版）、2604.08451（MIG 不隔離功耗的量測）、Vamja、PEACE、Power Containers、Cinder、VirtualPower。

## S17（job 644597，hgpn039）：失敗——shim8 的 graph 計時讓 A 本身慢 10 倍
- A（SGLang）掛 shim8＋VP_GTIME=1：單獨 ITL 48 ms（正常 ~5）、TTFT 6 s、server 啟動 441 s；B 數字正常 ⇒ 是 graph 計時路徑（每次 cuGraphLaunch 前後 cuEventRecord＋drain，持 g_mu）的開銷，未查明。
- 對照：S18 的 shim9（VP_GGATE、不計時）掛在 A 上正常（E2E 197 ms）。黑盒 graph 計時先擱置，功耗語義不依賴它。

## S18（644652）取消：per-launch pacing 對多 kernel 租戶爆炸
- 「A 單獨＋靜態切分」A E2E 197 ms → 17 s（A 平均動態功耗 162 W < 份額 270 W，但 prefill 突發超標 → AIMD ×2 卡高；pace 1.6 ms × 上千個 kernel）。
- 修正：shim10 duty-cycle gate（每 10 ms 窗只在前 X% 放行 launch）＋ vp_power7（功耗 EWMA ~1 s、duty ×0.85／+5）→ S18b（644701）。

## 前例查核：APSys／SYSTOR／HotOS／HotCarbon／Middleware／CLUSTER／CCGrid／ICDCS／IEEE CLOUD 等（OpenAlex；DBLP 被擋）
- 共置 tenant 間功耗隔離、GPU per-tenant 能耗歸因：**沒找到**。
- 最接近：**GPUColo（ICDCS'24）**——MPS 百分比＋讓 training 週期性 sleep 保推論延遲 SLO（duty cycle 保護 latency tenant，但無功耗語意）→ 必引；**CUInterposer（Middleware'24）**——CUDA 呼叫攔截，同類實作手法。
- CPU 對照：EnergAt（HotCarbon'23）、CLUSTER'20 容器功耗預算、SmartWatts（CCGrid'20）。
- 沒涵蓋：ChinaSys、台灣研討會（未被索引）、HotCloud／HotEdge 逐篇。

## ⚠ 節點硬體降頻（2026-10-30 17:45 發現）
- S18b 第一次（644701，hgpn009）：閒置時 clock event reasons = **0x88（HW slowdown＋HW power brake）**，B gemm 58 it/s（正常 ~390）、server 啟動 417 s ⇒ 節點本身被硬體煞車，已 scancel。
- hgpn007（S13b／S14b）、hgpn010（S6）症狀相同；**S17（hgpn039）的「shim8 graph 計時讓 A 慢 10 倍」很可能也是節點問題，不是 shim8**（啟動 441 s 同一特徵）→ 結論撤回，改「未定」，要在健康節點重測。
- 之後每個 job 開頭做健康檢查：閒置 reasons & 0x88 ≠ 0 就 exit 3。排除 007／009／010／039。重送 S18b = 644961。

## S18b：三種功耗隔離語義（job 644993，hgpn013 健康節點；shim10 duty-cycle＋vp_power7，MPS 50／50）

A = SGLang 4B prefill 為主（in 3072／out 8）；B = GEMM 8192³。份額：每租戶 270 W 動態功耗；目標總功耗 650 W。

| 負載 | 語義 | A E2E p50 | B it/s | MHz | 平均 duty A／B |
|---|---|--:|--:|--:|---|
| A 6/s | A 單獨 | 198 | — | 1,980 | — |
| | A 單獨＋靜態 | **411（2.1×）** | — | 1,980 | 52 |
| | 不控制 | 348（+75%） | 344 | 1,759 | — |
| | 優先權 | 230（+16%） | 167 | 1,968 | 100／32 |
| | 靜態 | 245（+24%） | 197 | 1,944 | 91／43 |
| | **份額** | **226（+14%）** | **184** | 1,960 | 92／41 |
| A 12/s | A 單獨（已排隊） | 1,408 | — | 1,979 | — |
| | A 單獨＋靜態 | **6,765（4.8×）** | — | 1,980 | 40 |
| | 不控制 | 8,427 | 331 | 1,731 | — |
| | 優先權 | 3,206 | 174 | 1,948 | 100／25 |
| | 靜態 | 2,682 | 161 | 1,944 | 83／22 |
| | 份額 | 3,482 | 185 | 1,942 | 86／38 |
| — | B 單獨（50%） | — | 379 | 1,881 | — |
| — | B 單獨＋靜態 | — | 174（動態 258 W ≈ 份額） | 1,977 | 30 |

- 輕負載：三種都把 A 從 +75% 拉回 +14～24%；**份額取捨最好**（A ≈ 優先權，B 多保留 10%）。
- 重負載：語義差異沒照設計出現 ⇒ **暫停探測歸屬在功耗上限下有系統偏差**：暫停 A 時時脈回升、B 吃掉空出的功耗，ΔP_A 被低估（A 單獨 ~290 W，混合時估 ~150–165 W）⇒ 靜態沒壓到 A。邊際 ≠ 平均；探測只能在未撞上限時做，撞上限時要用模型（線上學 per-kernel 功耗）。
- **保真度問題**：A 單獨＋靜態切分 2.1×／4.8× 變慢，遠大於真實降頻（撞上限時時脈只掉 ~10%）⇒ duty cycle 對記憶體綁 kernel 與突發過度懲罰 → 下一步「虛擬 DVFS」＋加熱器量真實降頻基準。
- B 的份額執行準確（單獨時 258 W ≈ 270 W）。

## mini（AMD Ryzen AI MAX+ 395／Radeon 8060S gfx1151，40 CU，ROCm 7.2／7.11）：虛擬 DVFS 的保真度（2026-10-30 晚）

**真實降頻基準**：`/usr/local/sbin/vp-gpuclk set <MHz>`（使用者裝的 root 腳本，sudoers 只開這一支；`mini/` 有原始碼）。
- microbench：FFMA 時間 ∝ 1/f（2900→1200：0.803→1.911 ms，理論 1.941），triad 不變（~203 GB/s）。
- llama.cpp ROCm，Llama-3.2-1B Q8，llama-bench：2900 MHz pp512 4,490／tg128 144.0；2000：3,516／137.9；1200：2,307（−49%）／125.5（−13%）；800：1,627／111.4。

**HIP shim**（`mini/vp_hshim.hip`）：攔截 `hipLaunchKernel`／`hipLaunchCooperativeKernel`／`hipExtModuleLaunchKernel`（@hip_4.2，版本化匯出）；每 kernel 每 8 次抽一次 event 量 GPU 時間；拉長＝在同 stream 上排 GPU 端 spin kernel（延遲按 stream 累積到 VP_MIN_US 才送）。`GGML_CUDA_DISABLE_GRAPHS=1`。shim 開銷：pp 0%、tg −3%（比較一律以「掛 shim、不拉長」為基準）。
- 敏感度 s＝(t1200/t2900 − 1)/(2900/1200 − 1)（`mini/sens.tsv`）：mul_mat_q 0.75、flash_attn_ext 0.78、mul_mat_vec_q 0.05～0.25、SiLU 0.02、小 kernel ~0.5～0.6。

**保真度**（在 2900 MHz 模擬 1200 MHz，vf=0.414；目標＝真實 1200 掛 shim：pp 2,332／tg 119.6）：

| 模擬 | pp512 | 誤差 | tg128 | 誤差 |
|---|--:|--:|--:|--:|
| 全部拉長（s=1） | 1,488 | −36% | 53.9 | −55% |
| 依敏感度拉長（MIN_US 20） | 2,074 | −11% | 105.0 | −12% |
| 依敏感度拉長（MIN_US 100／300／1000） | 2,056／2,040／2,144 | −8～−12% | 109.7／111.1／111.8 | −7～−8% |
| duty cycle（H200 上的做法） | 4,636 | **+99%** | 100.0 | −16% |

- duty cycle 兩邊都錯且方向相反：pp 完全沒被拖慢（CPU 早把整批 kernel 送進 GPU 佇列，host 端擋 launch 來不及），tg 卻拖太多。
- 依敏感度拉長最接近（誤差 ~7～12%，都是略慢）；pp 的 ±300 散布偏大待查（可能是學習期 rep）。
- 敏感度目前來自兩個鎖頻點的 profile（評估用的上限）；下一步要改成 runtime 自動估。

### mini 保真度曲線（llama-bench，r=5，VP_MIN_US=300；誤差＝模擬／真實 − 1；`mini/fid_curve.txt`）

| 目標 | 真實 pp／tg | 依敏感度 | 全部拉長 | duty cycle |
|---|---|---|---|---|
| 2000 MHz（vf 0.690） | 3,563／132.6 | 3,318（−7%）／128.7（−3%） | −22%／−27% | +30%／−25% |
| 1200 MHz（vf 0.414） | 2,326／119.7 | 2,164（−7%）／110.9（−7%） | −31%／−51% | +98%／−16% |
| 800 MHz（vf 0.276） | 1,637／104.7 | 1,514（−8%）／95.0（−9%） | −36%／−63% | +182%／−4% |

- 依敏感度拉長：所有時脈誤差 3～9%，一律略慢（系統性）。duty cycle：pp 拖不動、tg 卡在 ~100 tok/s，形狀和降頻完全不同。
- 依敏感度的 pp 每輪散布大，第一輪偏低（kernel 時間仍在學習）→ 之後丟暖機輪。

## S19：shim11 虛擬 DVFS 單元測試（job 646856，hgpn004）
| kernel | vf 1000 | vf 700 | vf 500 |
|---|---|---|---|
| GEMM（撞上限） | 599 it/s、645 W、1,423 MHz | 549（−8%）、669 W、1,625 MHz | 447（−25%）、629 W、1,925 MHz |
| FFMA | 1,270、353 W | 1,010（−20%）、300 W | 795（−37%）、261 W |
| triad | 2,458、428 W | 1,962（−20%）、371 W | 1,547（−37%）、320 W |
- **runtime 敏感度只在時脈有變動時學得到**：GEMM 撞上限時脈在變 → 學到；FFMA／triad 時脈固定 1,980 → 用預設 0.6 ⇒ FFMA 拉太少（理想 −30%／−50%）、triad 拉太多（理想 ~0）。mini 用鎖頻量的敏感度才準。
- **虛擬 DVFS 省的功耗比真實降頻少**：插入空檔後 GPU 自己的 DVFS 把時脈拉回（GEMM 1,423 → 1,925 MHz），且時間拉長只線性降平均功耗（真實降頻有電壓平方項）⇒ 軟體模擬降頻在功耗面的根本限制。功耗隔離仍靠實際功耗回饋。

### mini serving 保真度（llama-server -np 4，80 req @1.5/s，prompt 600 詞，輸出 128；`mini/vp_serve_bench.py`）

| | tok/s | ITL p50／p90／p99 | TTFT p50／p90 |
|---|--:|---|---|
| 真實 2900 | 174.9 | 8.79／15.0／182 | 203／1,277 |
| **真實 1200（目標）** | 173.3、173.1 | 10.78～10.91／11.0～11.1／357 | 1,487～1,516／5,369 |
| duty cycle | 174.3 | 10.01／14.8／190 | 218／1,600（幾乎沒拖慢） |
| 全部拉長 | 100.7、110.5 | 20.9～22.3 | 19,974～24,463 |
| 依敏感度（v1：key＝kernel） | 111.2 | 19.1／58.8／419 | 19,582 |
| **依敏感度（v2：key＝kernel×grid）** | **170.3（−2%）** | **11.65／11.97／383（+7～8%）** | 2,528／6,488（+67%／+21%） |

- v1 在 serving 嚴重過度拉長：同一 kernel 在 prefill／decode 用不同 grid，單一平均時間套到小 grid 上。**v2 以 kernel×grid 為 key（`mini/vp_hshim2.hip`）**，敏感度表混合 bench＋serving profile（`mini/sens2.tsv`，以名稱聚合）。
- v2：吞吐與 ITL 分布誤差 2～8%；TTFT 中位數 +67%（接近飽和，排隊放大小誤差）。llama-bench：pp −13%／tg −5%。
- 同樣修正已做進 H200 版 shim12（未用於 S18c）。

## S18c（646883，取消）：H200 上虛擬 DVFS 當功耗致動器失敗
- 「只在未撞上限時探測」在混合負載下幾乎沒機會探測（84% 時間撞上限），偶發探測點偏向 B 的空檔 ⇒ 歸屬顛倒（A 452 W、B 44 W），靜態／份額反而壓 A，A E2E 20～25 s。
- A 單獨＋靜態：A E2E 447 ms（6/s）、27.6 s（12/s）——H200 上 A 的 kernel 時脈不變、學不到敏感度，預設 0.6 讓記憶體綁 decode 過度拉長，AIMD 把 vf 壓低後恢復太慢。
- 結論：H200（無 root）上虛擬 DVFS 缺兩樣東西：可靠的 runtime 敏感度（需要時脈變動 → 需要 hypervisor 特權做校正窗口，mini 上可以）與撞上限時不偏的歸屬。功耗隔離語義的比較以 S18b（duty cycle）為準；虛擬 DVFS 的保真度以 mini 為準。

### mini：敏感度 runtime 自動估（hypervisor 端校正窗口；`mini/vp_hshim5.hip`、`mini/calib5.sh`）
- 主機端（有特權）每 6 s 把時脈降到 1,450 MHz 0.6 s；在 `/dev/shm/vp_calib` 發階段旗標（3 即將開始／1 低時脈／2 即將結束／0 正常）。shim 依旗標標記樣本，**丟掉窗口邊緣**（開始後 0.15 s 內、即將開始與即將結束階段），因為 launch 時間 ≠ 執行時間（prefill 一次送出整個 forward，晚 ~100 ms 才跑）。每 key 有高／低時脈 EWMA 時間後算 s，併入**同名 kernel** 的 EWMA。
- v3（看瞬間 sysfs 時脈）：時脈 ramp 造成幾乎不拉長；v4（旗標、不丟邊緣）：mul_mat_q 學到 0.02（答案 0.74），TTFT −52%。
- **v5 serving 保真度**（目標＝真實 1200）：tok/s 169.8（−2%）、TTFT p50／p90／p99 1,617／5,187／6,267（+7%／−3%／−3%）、ITL p50／p90／p99 12.05／12.58／355（+10%／+14%／−1%）。學到的 s：mul_mat_q 0.56～0.76（答案 0.74～0.79）、mul_mat_vec_q 0.12～0.16（0.06～0.09）、flash_attn_tile 0.00（0.39，佔 3.9%）。
- 校正代價（只開窗口不模擬）：TTFT p50 222 vs 203（+9%）、ITL 8.90 vs 8.79（+1%）。

## S18d：三種功耗隔離語義，活動量 RLS 歸屬（job 647103，hgpn001；shim13＋vp_power9；duty-cycle 致動器）
歸屬：每租戶 busy_us（每次 launch 加該 kernel×grid 的 EWMA 時間），RLS（λ 0.98）擬合 P−P0 ≈ Σ c_i·x_i；不再暫停探測。
不控制時歸屬 A 57～130 W、B 380～475 W（正確：B 是耗電大戶；S18c 顛倒）。

對稱指標：B 相對「B 單獨＋靜態份額」202 it/s；A 參考「A 單獨」與「A 單獨＋靜態」。

| 負載 | 語義 | A E2E p50 | B it/s（相對 202） | MHz | duty A／B |
|---|---|--:|--:|--:|---|
| A 6/s | A 單獨／＋靜態 | 202／441 | — | 1,980 | —／49 |
| | 不控制 | 355 | 346 | 1,761 | — |
| | 優先權 | **228** | 169（0.84） | 1,962 | 100／30 |
| | 靜態 | 252 | 185（0.92） | 1,925 | 97／43 |
| | **份額** | **231** | **192（0.95）** | 1,948 | 99／44 |
| A 12/s | A 單獨／＋靜態 | 1,349／5,408 | — | — | —／41 |
| | 不控制 | 8,540 | 332 | 1,731 | — |
| | 優先權 | **2,791** | 175（0.87） | 1,930 | 100／24 |
| | 靜態 | 4,204 | 162（0.80） | 1,905 | 51／41 |
| | **份額** | 4,226 | **197（0.97）** | 1,900 | 47／48 |
| — | B 單獨／＋靜態 | — | 382／202 | 1,879／1,979 | —／35 |

- 優先權：A 永遠最好，B 拿不到份額（0.84～0.87）——只保護一方。
- 份額＋可借用：B 拿到 95～97% 份額；A 輕負載 ≈ 優先權、重負載（A 自己超標）被限在份額。兩種負載都最平衡 ⇒ 「兩張小 GPU＋可借用」語義成立。
- 靜態：最浪費（B 0.80～0.92，不能借對方閒置的份額）。
- 歸屬修正是關鍵：暫停探測在撞上限時有偏（S18b 低估 A、S18c 顛倒），活動量 RLS 在上限下仍正確。

## S20／S20b：和「依效能干擾調整」的方案正面比較（647837 hgpn016、647886 hgpn004；同 S18d 設定）
TGS 型＝依 A 的 TTFT p90 vs SLO（A 單獨中位數 ×1.3），AIMD 拉開 B 的 launch（vp_balloon6，1 s 窗、≥3 樣本；S20 用 4 版要求每 0.25 s ≥20 樣本，從未動作）。HAMi 型＝B 的 duty 固定 50%。

| 方式 | A6 A E2E | A6 B it/s | A12 A E2E | A12 B it/s |
|---|--:|--:|--:|--:|
| A 單獨 | 194／198 | — | 1,347／1,330 | — |
| 不控制 | 353／349 | 352／354 | 8,611／8,662 | 336 |
| **TGS 型（需 A 的指標與 SLO）** | **224** | **195** | **2,028** | **199**（B p99 52.9 ms） |
| HAMi 型（B 固定 50%） | 256 | 230 | 5,136 | 236 |
| 份額＋可借用 | 243 | 218 | 4,072 | 183 |
| 優先權（功耗） | 223 | 168 | 3,398 | 172 |
| B 單獨＋份額 | — | 186 | — | — |

- **保護單一租戶的延遲：TGS 型最好**（重負載 A 2.0 s vs 我們 3.4～4.1 s）——它直接看 A 的延遲，連頻寬等非功耗干擾一起處理；我們只看功耗。
- TGS 型的前提／代價：要 A 的應用指標與 SLO（非黑盒）、只保護 A（B 沒有保障，這次 195～199 是因為 SLO 剛好用中度節流就達成；B p99 被卡 53 ms）。
- 份額語義是黑盒、對雙方都有保障；重負載時把超標的 A 限在份額內，A 比較慢是語義取捨。
- ⇒ 定位：兩者回答不同問題（「保護已知 SLO 的租戶」vs「不知道應用時給每個租戶一張小 GPU 的功耗保障」）；不能宣稱我們優於效能干擾導向的方案。

### mini 保真度總表（vp_hshim6：kernel×grid key、扣 spin 開銷 13 µs、暖機時校正學敏感度後凍結；`mini/fid_run.sh`、`mini/fid6_*.txt`）
誤差＝虛擬 DVFS（2900 MHz 下模擬）／真實鎖頻 − 1。Llama-3.2-1B Q8：80 req @1.5/s、prompt 600 詞、輸出 128；Qwen2.5-3B Q8：@0.6/s、prompt 400 詞。

| 模型 | 目標 | 吞吐 | TTFT p50／p90／p99 | ITL p50／p90／p99 |
|---|---|--:|---|---|
| Llama-1B | 2000 | −0.3% | +23／+15／+10% | +4／+10／+4% |
| | 1200 | −2% | +55／+17／+19% | +9／+9／+2% |
| | 800 | −1% | +3／+4／+3% | +5／+5／−1% |
| Qwen-3B | 2000 | −0.4% | −0.4／+9／+9% | +7／+12／−1% |
| | 1200 | −1.4% | +14／+27／+11% | +10／**−31**／−2% |
| | 800 | −3% | +13／+16／+15% | +10／+12／−6% |

- 吞吐 0.3～3%；ITL 中位數一致偏慢 4～10%；TTFT 多數 3～27%（Llama 1200 的 p50 +55% 是接近飽和時排隊放大）。
- Qwen 1200 的 ITL p90：真實 40.9 vs 模擬 28.4——真實降頻下 decode 被插隊的 prefill 卡住形成第二群慢 token，模擬沒完全重現（分布形狀差異）。
- 結論：**近似保真，不是等價**；方法跨兩個模型成立，誤差同量級。Q4_K_M 版 Qwen 在這份 llama.cpp ROCm 編譯缺 kernel（device kernel image invalid），改用 Q8_0。

## mini 共置（AMD APU，HSA_CU_MASK 切 CU：A 0–19、B 20–39，兩個獨立程序；`mini/coloc.sh`、`mini/coloc.txt`）
| A ＼ B | 單獨 | GEMM | triad | FFMA |
|---|---|---|---|---|
| FFMA（時脈敏感） | 0.309 ms、69 W、2,658 MHz | **0%**（114 W、2,685 MHz） | +0.6% | +1.3% |
| triad（頻寬） | 2.00 ms、64 W | **+53%** | **+98%** | 0% |
- GPU 租戶之間**沒有功耗干擾**（GPU 最多 114 W、時脈不掉）；**頻寬干擾很重**（CPU／GPU 共用 LPDDR5X ~200 GB/s）。⇒ mini 上比三種 GPU 功耗語義沒有意義。
- **CPU→GPU 的功耗干擾**（共用封裝預算）：A=GPU FFMA 單獨 0.309 ms、封裝 65 W、2,541 MHz；+32 個 CPU 執行緒滿載 → **0.518 ms（+68%）、127 W、1,508 MHz（−41%）**；+GEMM 不加 CPU → 0%。
  ⇒ APU 上「切分不隔離功耗」以 CPU↔GPU 的形式出現：把 GPU 整顆分給 A 也擋不住 CPU 上的工作。對策需要節流 CPU（cgroup cpu.max／RAPL）——只量到現象，未做對策。powercap 有 intel-rapl package-0（root 才能設）。

## S21：兩個延遲敏感租戶（兩個 SGLang Qwen3-4B，prefill 為主，8 req/s 各一；job 647939，hgpn004）——機制失效，無法比較語義
| 方式 | A E2E | A' E2E |
|---|--:|--:|
| 各自單獨（MPS 50%） | 274 | 271 |
| 不控制（兩次） | 743／768 | 676／696 |
| TGS 保護 A | 750（沒改善） | 1,793 |
| TGS 保護 A' | 1,520 | 651 |
| 份額 | 765 | **2,220（應對稱）** |
| 優先權（保 A） | 695 | 1,681 |
- 共置：458 W、1,806 MHz、SW power cap（0x4）60% 時間（200 ms 平均看不出 700 W，瞬間撞上限）；接近飽和 → 服務時間小變化被排隊放大 ~2.6×。
- **duty cycle 壓不住 LLM 租戶的功耗**：A' duty 43% 時整卡仍 452 W、撞上限 62%、時脈不回升——SGLang 先把整批 prefill kernel 送進 GPU 佇列，launch 端擋只延後下一批（同 mini 上 duty 拖不慢 pp）。S18d 也一致：A 單獨＋靜態 duty 49% 時功耗 298 vs 302 W。⇒ TGS 型也失效（同一致動器），這組不能比語義優劣。
- **活動量 RLS 歸屬在相似租戶時共線**：兩個相同負載卻歸成 A 78 W／A' 280 W ⇒ 份額壓錯人。
- 修正方向：致動器移到 GPU 端（stream 上插 spin 讓 GPU 真的閒）、歸屬加未撞上限時的暫停探測校正。

## S22：兩個對稱、低 CPU 的 microbench 租戶（648024，hgpn002；gemm＋2.5 ms 空檔，GPU 端致動器 vp_power10）
| 方式 | A p50 | B p50 | 整卡 |
|---|--:|--:|---|
| 各自單獨 | 2.478 | 2.478 | 410 W |
| 不控制（兩次） | 2.48 | 2.49 | 685 W、撞上限 71～74%，**時脈只到 1,970** |
| 靜態 | 2.75 | 3.44 | 596 W |
| 份額 | **6.00** | 2.55 | 557 W（歸屬 A 319／B 71） |
| 優先權 | 2.54 | **5.86** | 555 W |
- 這組沒有需要保護的干擾（撞上限但時脈只掉 0.5%），任何控制都只造成損失。
- **正則化 RLS 仍不對稱且會漂移**（兩次不控制：284／307 → 100／492）：同時活躍的相同租戶，總功耗原理上無法辨識各自功耗。

## S21b：兩個 SGLang，GPU 端致動器（648025，hgpn040，12 CPU）
| 方式 | A E2E | A' E2E |
|---|--:|--:|
| 各自單獨 | 267 | 268 |
| 不控制（兩次） | 791／822 | 787／824 |
| TGS 保 A | **390** | 15,893 |
| TGS 保 A' | 17,164 | **421** |
| 優先權（保 A） | **356** | 21,543 |
| 份額 | 12,054 | 6,228 |
- **GPU 端致動器有效**（被保護方 791 → 356～421 ms）；但被節流方低於服務能力 → 佇列崩潰（15～21 s）。
- 兩個都接近飽和時，「不控制」本身近似公平（各 ~3×）；只保護一方的方案都讓另一方崩潰。份額因歸屬錯誤兩邊都變差。
- CPU 不是主因（S21 平均只用 2.1／8 顆）。
- 下一步：**依 kernel 類別歸屬**（類別係數跨租戶共用；類別在租戶內交錯 → 可辨識；相同租戶自然對稱）。

## S23：功耗歸屬 vs 效能回饋，兩者都雙向（job 648118，hgpn040；shim14 依類別歸屬、vp_power11；vp_tgs2 雙向 TGS；同一 GPU 端致動器）
情境一「A 自己超載」（A 11/s、B 3/s，兩個 SGLang）；SLO＝各自單獨在名目負載時 TTFT ×1.3（A 121 ms、B 114 ms）。

| 方式 | A E2E | B E2E | 備註 |
|---|--:|--:|---|
| A 單獨 11/s／B 單獨 3/s | 689 | 120 | |
| 不控制 | 1,293 | 162 | |
| **雙向 TGS** | 1,623 | **462（B ×2.9，被冤枉）** | 平均 vf A 946／B 664 |
| **份額（類別歸屬）** | 12,604 | **156（不受影響）** | 歸屬 A 183／B 84；vf A 670 |

情境二「對稱」（各 8/s）：不控制 850／804；雙向 TGS 866／880（幾乎不動作）；份額 9,609／6,140（**歸屬 184／181 對稱 ✅**，但兩邊都被壓垮）。

- **功耗訊號的亮點有實證**：A 的變慢不是 B 造成時，雙向 TGS 只看「A 違反 SLO」就壓 B（B ×2.9、A 也沒變好）；功耗歸屬知道 B 只吃 84 W，不碰它。
- **依類別歸屬修好了相似租戶的可辨識性**（184／181；之前 78／280、319／71）。
- 份額語義力道太強：(1) 份額＝(目標 − P0)/2，兩個 server 閒置 P0 ~300 W → 每份 ~175 W，小於一個 LLM 的需求；(2) prefill 功耗突發，平均 450 W 就有 66% 時間撞瞬間上限 → 一直判定「超標」；(3) 對接近飽和的 LLM，vf 0.67 讓服務率低於需求 → 佇列崩潰（真實小 GPU 只會慢 ~10%）。
- 下一步：超標判斷改看實際降頻幅度；份額扣閒置後分；節流只壓到整卡回到上限以下，不一路壓到份額。

## S23b：v12（超標＝時脈掉 >3%、比例份額、溫和節流）（job 648484，hgpn019）
| 情境 | 方式 | A E2E | B E2E | 備註 |
|---|---|--:|--:|---|
| 一：A 自己超載（11/s）、B 輕（3/s） | 單獨 | 692 | 127 | |
| | 不控制 | 1,293 | 171 | |
| | 雙向 TGS | 2,423 | **420（B ×2.5，被冤枉）** | vf A 924／B 750 |
| | **份額 v12** | 5,847（S23 為 12,604） | **174（不受影響）** | 歸屬 A 199／B 80；vf A 811 |
| 二：對稱（各 8/s） | 不控制 | 742 | 771 | |
| | 雙向 TGS | **1,861** | **1,571** | 互相節流震盪，兩邊 ×2 以上 |
| | **份額 v12** | 873 | 781 | 歸屬 126／125、vf 983／994 ≈ 不控制 ✅ |

- **功耗訊號的亮點（兩次重現）**：效能回饋只知道誰變慢、不知道誰造成——A 自己超載時冤枉 B，對稱時互相拉扯；功耗歸屬不碰沒吃功耗的一方，對稱時不動作。
- 弱點：自己超載又超份額的租戶被壓得比不控制慢（5.8 s vs 1.3 s）。語義上說得通（它在自己的「小 GPU」上也會超載），但對接近滿載的 LLM，節流代價被排隊放大，遠比真實降頻 ~4% 嚴重。改進方向：被壓方接近飽和時放寬、或設最大變慢上限。

## S23c：v12＋節流下限 vf ≥ 0.88（對齊真實上限的降頻幅度 1,750／1,980）（job 648782）
| 情境 | 方式 | A E2E | B E2E |
|---|---|--:|--:|
| 一：A 超載 11/s、B 3/s | 單獨 | 697 | 123 |
| | 不控制 | 1,332 | 162 |
| | 雙向 TGS | 2,465 | 469（×2.9 冤枉） |
| | **份額（floor 0.88）** | **1,925**（+45%；floor 0.5 時 5,847） | **166** |
| 二：對稱各 8/s | 不控制 | 826 | 798 |
| | 雙向 TGS | 3,688 | 2,922（各 ×4） |
| | **份額（floor 0.88）** | **833** | **852**（歸屬 175／175） |
- **份額在兩個情境、兩個租戶上都勝過雙向 TGS**；B 在兩個情境都不受影響。超載的 A 付 +45%（超份額的代價），不再崩潰。
- 力道對齊真實硬體（保真度原則）讓結果更合理。

## S24：公平的單向比較（job 649200，hgpn021；同一 GPU 端致動器、同一下限；TGS＝vp_balloon9、功耗優先權＝vp_power13）
| 情境 | 下限 | 單向 TGS A／B | 功耗優先權 A／B | 不控制 A／B |
|---|---|---|---|---|
| A 6/s＋重 GEMM | 0.88 | 378／333 | 366／327 | 396／355 |
| | 0.25 | 263／221 | 268／232 | |
| A 12/s＋重 GEMM | 0.88 | 8,477／311 | 8,473／305 | 9,280／334 |
| | 0.25 | 3,923／212 | 3,538／198 | |
| A 11/s 自己超載＋輕 GEMM | 0.88 | 1,188／91.1 | 1,188／91.2 | 1,227／93.2 |
（A 單獨 6/s 198、12/s 1,346、11/s 667；B 輕單獨 95.4 it/s）
- **單向時兩者打平** ⇒ S20 的「TGS 較好」是舊控制器（launch 端 duty、事件觸發）造成的假象。
- 下限＝保護力道 vs 保真度的取捨：0.88 只保護 ~8%；0.25 保護強（396 → 263）但 B 付 ~35%。
- ⚠ **S23c 的雙向比較不公平**：vp_tgs2 的下限寫死 0.25、份額用 0.88 ⇒「雙向 TGS 冤枉 B／對稱各 ×4」可能部分來自下限較低。→ S23d：雙向 TGS 加 --floor，兩邊同為 0.88 與同為 0.25 各跑一次。

## S23d：公平的雙向比較（同一下限；job 649513）
| 情境 | 下限 | 方式 | A E2E | B E2E |
|---|---|---|--:|--:|
| 一：A 超載 11/s、B 3/s（單獨 677／120） | — | 不控制 | 1,280 | 164 |
| | 0.88 | 雙向 TGS | 1,477 | 188（+15%） |
| | 0.88 | 功耗份額 | 2,281（+78%） | 163 |
| | 0.25 | 雙向 TGS | 2,221 | 532（×3.3） |
| | 0.25 | 功耗份額 | 8,818 | 169 |
| 二：對稱各 8/s | — | 不控制 | 767 | 711 |
| | 0.88 | 雙向 TGS | 998 | 869 |
| | 0.88 | 功耗份額 | 855 | 782 |
| | 0.25 | 雙向 TGS | 1,498 | 1,569 |
| | 0.25 | 功耗份額 | 930 | 816 |
- ⚠ **更正 S23c**：「份額兩情境兩租戶都勝」是下限不同（TGS 0.25 vs 份額 0.88）造成的誇大。
- 對稱：份額在兩種下限都比雙向 TGS 好（歸屬對稱、幾乎不動作；TGS 互相節流），但兩者都略差於不控制。
- A 自己超載：**兩者懲罰的對象不同**——TGS 懲罰無辜的 B（+15%／×3.3），份額懲罰超用的 A（+78%／崩潰）。份額符合「誰超用誰負責」的隔離語義；但只看延遲，TGS 在 0.88 時對 A 較好。
- ⇒ 功耗訊號的價值＝**歸責正確**（不懲罰沒吃功耗的一方），不保證總延遲較低。

## S25：統一控制器（vp_unified.py；650586 hgpn059 下限 250、650617 hgpn002 下限 250、650615／650616 hgpn002 下限 880）
三種模式同週期（0.5 s）、同 AIMD（×0.95／+30）、同下限、同致動器與歸屬，只有決策訊號不同。E2E p50 ms，兩次重複：
| 情境 | 下限 | none | perf | power | hybrid |
|---|---|---|---|---|---|
| s1 A 超載（A/B） | 250 | 1309/173、1317/166 | 2083/684、2266/736 | 9285/164、7177/163 | 1322/163、1324/167 |
| | 880 | 1349/162、1291/164 | 1469/188、1397/196 | 2210/165、2412/165 | 1304/163、1337/161 |
| s2 對稱（A/B） | 250 | 880/875、892/889 | 959/948、1992/1546 | 876/875、869/882 | 870/866、861/814 |
| | 880 | 827/861、850/871 | 1022/915、962/1096 | 830/792、836/866 | 784/834、846/824 |
| s3 A＋GEMM（A／G it/s） | 250 | 404/341、382/349 | 285/235、262/231 | 297/237、305/260 | 303/256、283/263 |
| | 880 | 384/347、379/350 | 350/330、357/332 | 364/325、358/330 | 365/329、375/330 |
- hybrid 在 s1、s2 幾乎不動作（平均 vf ≥997），與 none 的差距是雜訊（none 自身重複差 1～4%）。s3 下限 250 落在 perf 與 power 同一條取捨線上（A 比 perf 慢 6～8%、G 快 9～14%），不是嚴格較優。
- 與 S23d 一致：perf 880 1,477/188 → 1,397～1,469/188～196；power 880 2,281/163 → 2,210～2,412/165。
- 限制：s1 的 B 仍比單獨慢 ~33%（163 vs 123），hybrid 沒救（B TTFT 約 115 ms，剛好沒破 SLO 118；且 decide() 只保護 v 最大者，A 超載時 B 就算違反也不會輪到）。power 模式壓 A 也沒讓 B 變好（165）。
- ⚠ 事故：650583／584／585 同落 hgpn002，/dev/shm/vp_A、vp_B 同 inode（跨 job 共用），互相覆寫控制值，砍掉作廢。修法：tenant 名加 job id。回查歷史 job 無其他受影響（只有 S13b/S14b 重疊，該輪早已作廢重跑）。

## S26（650706 hgpn026）：B@3 那 33% 的來源
E2E／ITL：單獨 125、124／4.07；A@11 164、168／5.6；A@11＋CPU 分開 165、165／5.7；CPU 負載 134、146／4.1；triad 204、201／9.1；輕 GEMM 130、134／4.2。CPU 分開無效→不是 CPU 搶占；時脈只掉 3%；triad（時脈不變）足以造成，但是滿劑量，A 造成的是否就是頻寬未直接證明。功耗節流因此救不了。

## S27（650722 hgpn042）：同時 vs 輪流（shim15＋vp_inter.py，quantum 10 ms，佇列界 1.5 ms）
8/8 E2E／平均時脈：50% 同時 ~770／1,680；50% 輪流 10,500～13,250／1,980；100% 同時 ~640／1,680；100% 輪流 3,425～5,555／1,875。5/5：50% 同時 ~270、輪流 ~1,430；100% 同時 ~253、輪流 ~645。仲裁器空載開銷 TTFT 120→181（50%）。輪流讓撞上限比例 95%→4%（50%）、~93%→~79%（100%），但失去平行的代價遠大於時脈收益。暫停，非關閉：實作折扣未排除（ITL ×5～8）。重啟方向＝只錯開高功耗 prefill kernel。另：不切 SM 比切 50% E2E 好 17%；100% SM 單租戶平均 392 W 就 92% 撞上限（1,884 MHz）。

## S28（650750 hgpn026）：預算 500 W，A@6＋重 GEMM，下限 250，兩輪
none 317、322 ms，691 W，超標窗 100%；perf 250、251，~645 W，87～90%；budget 462、498，~513 W，44～46%（超 5% 以上 21～33%）；budget＋額度 399、360，~509 W，49%。平均守得住，但 1 秒窗口只守住約一半，且 A 比不控制慢。額度讓 A 快約 20%。
反應速度（A@6、A@2，各兩輪；G 實際起跑時間不受控，以「時脈開始掉」為 0）：首次節流 power 0、perf 1.05～1.07 s、hybrid 1.04～1.59 s；vf<800 三者差不多（A@6 約 2.6～4.2 s，A@2 約 8～11 s）⇒ 無實質優勢。

## S29（650751 hgpn002，資料完整，收尾時 TIMEOUT）：批次份額與計量
- 批次：gemm＋gemm 不控制／power 都 ~703 W、1,506 MHz、歸屬 275/275 正確；gemm＋triad power 把 G 歸 80、H 430，還壓 H 到 vf 402 ⇒ **兩個飽和租戶下類別 RLS 不可信**；gemm＋輕 gemm（gap 3 ms）344/184 合理。
- 計量：P0 每臂只量一次且受佇列污染（同負載 Hg 兩趟 4.03 vs 6.52 kJ，相當於 P0 101～164 W）⇒ **絕對能量誤差可達 ±40%**。用 P0≈145 W 算單獨真值後比份額：A4＋Hg A 47.5%／36.7%（真值 44%）；A4＋Ht 20%／21%（24%）；A4＋B4 51%／52%（51%）；A8＋B8 ~50%（50%）。⇒ 未飽和時份額誤差多在 ≤7 個百分點，但 S28 重 GEMM 下 A 僅得 2.5%（單獨時約佔 20%）明顯偏低。

## S30（650821 hgpn002）：solo 歸屬與預算基準
- 批次 gemm＋triad 真值（單獨 548／340 W ⇒ G 62%）：RLS 54%、60%；solo 45%、22%。**solo 反而較差且不穩**（短窗口的 busy 與能量對不上，推論），放棄。
- 預算 500 W，A@6＋重 GEMM（E2E／平均 W）：none 361；rls 2,328、1,795／~520；solo 6,765、6,276／~521；**uniform（不歸屬）12,899、14,039／~510**；solo＋額度 736、7,718（不穩）。三者超標窗都 50～59%。G 每 58 s launches：none ~20,300；rls ~10,700；solo ~11,060；uniform ~11,600（G 都掉 ~45%）。⇒ 歸屬讓 A 快 6 倍以上、G 只差 ~8%，是目前功耗感知最強的證據。
- ⚠ 同設定 S28 budget A 只有 462、498（vf_A 982～986），S30 是 1,795～2,328（vf_A 851～873）：不可重現，節點與 P0 探測等待（0.08→0.15 s）不同 → S31 同節點查。
- S28～S30 的 tout 有 awk 換行 bug，G 的 it/s 沒印出（資料在 .G.out）。

## S31（650840 hgpn002）：預算 500 W，同節點三輪（A@6＋重 GEMM，RLS）
E2E／G it/s／平均 W：none 362、364、356／~354／~695；all（無人超份額就全壓）1,467、7,229、5,695／~185／~520；**largest（只壓最大用量者）285、277、302／~198／~539**；largest＋額度 283、300、272／~197／~536；A 單獨 206。
- 全壓的不穩定就是 S28 vs S30 差 4 倍的來源：只要 A 被插 spin，prefill 就積壓。largest 三輪只差 ±4%，A 比不控制快 ~20%，G −44%。
- 額度在 largest 下無顯著差異（S28 的 +20% 是全壓策略下才有）。
- 預算遵守：平均超 8%，59～67% 的 1 秒窗口超標，未達「守住預算」，尚未調緊。
- 不歸屬基準 uniform 只在 S30（同節點、不同時段）跑過：12,899、14,039。

## S32～S34：歸屬重做（launch 帳本）
原始資料與重算腳本：`data/s32`、`s33b`、`s33c`、`s34`、`s34b`、`s34c`；`src/vp_trace.py`、`src/analyze_attr*.py`、`src/vp_unified2.py --attr ledger`。7 個 job 約 162 SU。
- **S32（651997 hgpn021，超時，第二輪只跑到 A4L）**：單獨跑的 J/launch：G 不同節流程度 1,385～1,447 mJ；H 128～130；A 隨 req/s 168～188。⇒ 每次 launch 能量穩定。未撞上限時 launch 帳本預測總功耗誤差 −2～+7%，busy×W 為 +11～+13%；撞上限 G+H：+6% vs +55%（busy 在爭用下被拉長）。「只用未撞上限窗口回歸」會偏：A 的尖峰窗口都被濾掉，c_A→0。bench 啟動約 15 s，S32 的 A 臂有一半時間 A 沒在跑。
- **S33／S34（652141、652142）**：控制器撞名當掉，且 S33 上一臂 bench 沒殺乾淨 ⇒ S33 全部與 S34 的 ledger 臂作廢；S34 none／unif／rls／perf 有效（bench 前景跑、未用 ledger）。
- **S34 有效臂（同 job，500 W，A@6＋重 GEMM；E2E ms、G it/s、W）**：none 370、367、368／~350／~700；**uniform 17,879、17,579、15,368／~203／~511**；rls largest 306、302、295／~189／~540；perf（無預算）263、261、255／~242／~638。⇒ 同 job 下歸屬比不歸屬快約 55 倍；S30 的跨時段比較已補上。
- **S33b（652320）／S33c（652517 hgpn013）帳本**：真值＝launch 數×同節點單獨 J/launch（是選定的定義）。S33c 收斂 J（hold 4 s、dip 5 s）份額誤差平均 2.7 個百分點，最大 13.7（GH_1，H 的 J 學到 181 vs 130），n=33，含三租戶。⚠ 比的是 J，launch 數兩邊相同。未撞上限總和 −7～+4%；撞上限高估 +13～+33%（時脈降，每次能量變少），可以比份額，不能當絕對能量。
- **未收斂的線上份額較差**：控制器 log 的三租戶 A 12～13%（真值 ~41%），在學到 J 之前落回 RLS。只看收斂後的 2.7 不代表開機就準。
- **線上 RLS 對照（A@6＋G 不控制，A 活躍期）**：A 僅 7.9～8.2%（S34 系列 9 趟），真值 ~35%；線上帳本（S33c log）28.5～31.8%。之前估的「A 約佔 20%」是把 bench 啟動前算進去，更正。
- **閉迴路（S34b／S34c，同 job）**：rls 292、286、286／303、283、296（532～540 W）；ledger 371、268、313／371、311、313（539～580 W，P99 TTFT 較差）。⇒ 帳本**沒有**改善預算控制，反而因探測較差。500 W 下功率未被上限截斷，RLS 的 A 份額本來就與帳本一致（44～48% vs 45～49%）。
- 決定：**計量用帳本、預算控制留 RLS**。探測成本：批次租戶每 60 s 約 9 s 被 hold 或壓低（未單獨量吞吐損失）。
- 未解決：G 的 J 單次可差 −20～+7%；工作負載改變時的追蹤未測；預算仍超標（S34 rls 窗口 ~60%）。

## S35：預算控制（A 不被壓＋一步到位控制律）
資料：`data/s35`、`s35b`、`s35c`、`s35d`、`s35e`；`src/vp_unified2.py --law model --batch_first 1 --protect 1`、`src/vp_shim16.cpp`（`VP_SENS_MIN`）、`src/analyze_attr6.py`。6 個 job 約 110 SU（含 656590 節點故障 6 分）。皆 500 W，A@6＋重 GEMM，3 趟（不歸屬 2 趟）。
- **離線（不用探測，launch 率回歸 J）**：負面結果。S33c 誤差平均 6.4 pp、最大 24.1（探測帳本 2.7／13.7）；沒撞上限且有變化時可用（A4H、A6G_b），撞上限或 launch 率共線時無法分辨（GH／GL、A6GH）。
- **更正 S34c 的「帳本因探測較差」**：未證實。逐窗口看，A 份額 >55% 時幾乎都變成壓 A、放寬 G（如 ledger_1 11/11），歸屬較準本身會改變壓誰；探測與此的比重沒有拆開。
- **S35（655033 hgpn016）**：舊 AIMD E2E 291～302 ms、533～548 W。一步控制律平均 499～505 W，但 A 5,659～7,256 ms：G 到下限後 A 的 vf 被一步砍半。批次優先 532～1,122 ms 仍不夠。
- **S35b（655705 hgpn001）**：12 趟有 8 趟致動器幾乎失效：vf_G 降到下限，G 仍 ~260 it/s、~600 W。反推敏感度 0.11～0.17（正常約 0.7～0.8）。S32 的 soloG500 兩趟差異（202 vs 265 it/s）可能同型。推測是線上擬合被稀釋，**機制未證實**。
- **S35c（659718 hgpn020，乾淨對照）**：A 不被壓：一步律 E2E 234～237、G 167～171、517～522 W、超標窗 46～49%；AIMD 236～237、175～180、523～529 W、54～62%；不歸屬（下限 250）12,179～13,119、187～190、495 W、31～33%。失效未重現，敏感度下限 0.5 **未驗證**（只確認無害）。A 活躍期一步律 46 個超標窗有 44 個 G 已在下限。
- **S35d（660352 hgpn002，下限）**：250：E2E 237～240、G 157～160、513～519 W；100：233～235、145～149、501～503 W；50：231～232、136～140、492～494 W。G 的 p99 13 → 21～26 → 40～43 ms。超標窗 100：33～49%，50：28～49%，沒有隨下限穩定改善。
- **S35e（660822 hgpn014，同下限 100、同控制律、同 job）**：歸屬 230、234 ms／G 145、146／494～495 W／超標窗 44～46%；不歸屬 16,401、16,050 ms／G 191、195／493～496 W／36%。⇒ 平均功耗相同時 A 快約 70 倍，G 少約 25%。A 的 E2E 接近單獨跑（~200 ms）。
- 未解決：1 秒窗口仍 ~45% 超標（平均超約 70～100 W），是 A 的突發比 0.5 s 迴圈快、A 又不被壓；這是「保 A」語義的代價，若要嚴格逐秒守預算就得壓 A。A 不被壓也表示 A 可以自己把預算用完。致動器失效未解。
- ⚠ 更正（11-01）：`--protect 1 --batch_first 1` 下被壓的永遠是 G，AIMD 版本的決策完全不用歸屬。所以「快約 70 倍」是**優先權 vs 全壓**，不是歸屬的效果；S35c 的 aimdp（等於無歸屬的優先權）A 236～237 ms、G 175～180、523～529 W，與 mp 幾乎相同。全壓是用 spin 做的，也不代表硬體功耗上限（H200 無 root，未測）。

## S36：外部成本矩陣（661585 hgpn016，TIMEOUT，第二輪只完成 AH、AG；GH、GL 各 n=1）
固定壓一方（批次 vf 500、A vf 800），和同配對不壓比，看自己與鄰居（批次 launch/s、A E2E）。數據 `data/s36`，`src/analyze_ext.py`。約 29 SU。
- GH：壓 G 鄰居 +2.6%、自己 −50%、省 106 W；壓 H 鄰居 +32%、自己 −49%、省 1 W。
- GL：壓 G +7.5%／−46%；壓輕量 G +6.5%／−31%。
- AG：壓 G，A 406→314、397→316 ms（+20～23%），時脈 1,633→1,875；壓 A，G +1%，A 自己 67～78% 變慢。
- AH：壓 H，A 583→319、589→319 ms（+45%），時脈只 1,910→1,976；壓 A，H −1%，A 自己變慢 124～129%。
- ⚠ 原定 AH 當未撞上限的負控制，實際 74～82% 窗口觸發功耗旗標，控制不成立。⇒ 外部成本確實不對稱，且 GH 中最大用量者不是最值得壓的（n=1）；但 GH、AH 的收益遠大於時脈回升（+3%），主因較可能是頻寬等非時脈通道，未直接證明。

## S37：LLM 的 VRAM 追蹤，預測式換頁線暫停
661929（Func 查詢，只抓到 1% 指標，作廢）、662302（符號版本過低，launch 沒記到，作廢）、662631（hgpn014 卡在啟動，超時無輸出）、**662965（hgpn019，有效；到尾端才被我取消，資料完整）**。約 54 SU。`src/vp_shim17.cpp`、`src/analyze_vram.py`、`data/s37c`。
- Qwen3-4B，`--mem-fraction-static 0.35`：配置 50.2 GiB，主要是 0.57 GiB 的區塊。指標擷取：launch 94%，GEMM 2,421/2,421。
- 6 req/s：60 s 內引用的配置佔 99.8%；100 ms 窗口中位數 49.4 GiB，10 ms 窗口中位數 48.9 GiB。2 req/s 為 99.6%。
- 空檔：>1 s 佔 6 req/s 2%、2 req/s 15%；>100 ms 佔 32%、45%。
- ⚠ 粒度是配置：「引用」不等於真的讀到整塊，每塊指標的基底中位數只有 1 個，看不出區塊內實際碰到多少。未看 memcpy 和參數後面的間接指標。
- ⇒ 只看 launch 參數，負載中幾乎每步都引用全部配置，「用佇列預測換出誰」在這個工作負載上沒有選擇空間。閒置租戶之間的換出不需要預測。與「忙時整個模型都會碰到」一致。要知道真實 working set 需要應用層資訊，或實測縮小 mem-fraction 的影響（未做）。

## PD 量測閘門 M1～M4（2026-11-23；846437～846488，約 8.6 SU；詳見 `pd/MEASURE.md`）
- dev 分割區 QOS 現在要求 ≥16 GPU（QOSMinGRES）；單卡 job 改投 `8gpus`（1～8 GPU，同節點、billing＝CPU 數）。
- M1：bs=16／64／128 加 16 個 prefill token 就 +10.4%／+8.0%／+7.4% ⇒ 轉折點 <16，免費 token ≈0。混批次比分開跑少讀 19%～45% 的 expert 權重。
- M3：短 context 的 Σmax(P−D,0) 佔 decode 步 0%～4%；長 context 很大，但 prefill FA3 是 persistent（grid 132），並行 span ≈ D＋P，decode attention 被拖慢 +15%～+1000%。
- M4：2048-token prefill 的 GEMM 讀權重 1.02～1.16×，MoE 讀頻寬 1.45 TB/s（不是頻寬綁）⇒ A5(a) 空間約 4%。
- 方法坑：單次 sleep 的 queue-ahead 失效（846451 作廢）。torch 層沒有 sync，與一次 forward 約 1,100 kernel 造成的 launch queue 背壓一致（推論）；改成每 6 層一段。
- 續作（846587～846615，約 8.8 SU，合計約 19.7 SU）：
  - Qwen3-8B-FP8 dense 的轉折點，被 DeepGEMM 依 M 選 config 的跳階主導：M=65～128 比 M=144 慢約 40%。
  - 混批次 attention 在 n=16～256 時多出 split-KV combine（人為因素）；拆開算後每層固定約 15 µs。
  - 30B MoE 的增量在 config 不變區間全是 expert 覆蓋（物理）；換成 BLOCK_M=64 反而比較快。
  - 30B 修正後免費 token 仍 <16（10% 預算下 bs=128 最多 64）。詳見 `pd/MEASURE.md`「續作」。

## A0 baseline＋A1 前置 microbench（2026-11-23 晚～11-24；126 job，約 1,471 SU；詳見 `pd/A0.md`、`pd/MEASURE.md` 後段）
- 30B 最強 chunked baseline 是 chunk8192≈chunk4096，overlap 關掉一律較差。
  - mixed-chunk：(b) 高 11.6%，(a) 高約 1%。
  - pd_prio：(a) 低 1.5%（TPOT／TBT 最好、TTFT 尾巴差），(b) 的 tight 門檻因 TTFT 不過。
  - 本機 tune 的 fused_moe config（up＋獨立 down、TMA）兩臂 +1%～6%。
- FA3 混批次修補：microbench 逐位元相同，serving 逐 token 相同。對 A0 負載影響 ≤0.2 req/s（prefill chunk 都 ≥512 token）。
- 已證陷阱：在一般 stream capture 的 CUDA graph replay 到 green-context stream 時不受 SM 分區限制（x3，job 847812）。不同步並行量測因此暫停，另一個原因是並行時有 illegal access。
- decode 在少 SM 上變慢的原因：fused_moe 是在路上資料不足（occupancy 24%、DRAM 58%）；FA3 decode 是 grid 不縮造成的 wave 量化加在路上資料不足。分區內 tune 讓 MoE −18%。
- DeepGEMM 在 o_proj M=2048 時，num_sms=132 選到 256×128／3 段／無 multicast，比 num_sms=104 那組慢 2.3 倍。
- 打包多卡 job（`jobs/pack4.job.sh`）帶每卡健康檢查；hgpn012 gpu2 GEMM 慢 18%，已排除（`results/node_health.csv`）。

## A0 主比較改含 mixed-chunk＋不同步並行恢復（2026-11-24 02:54～04:00；9 個 job，約 235 SU；詳見 `pd/A0.md` 主比較、`pd/MEASURE.md`「不同步並行（續）」）
- 依 coordinator 決定，最強 baseline 含 mixed-chunk，並套 tune 過的 MoE config。
  - (a) 是 mixed4096，17.20 req/s，比 chunk8192 的 13.42 高 28%；mixed2048 只有 13.68，因為 2048+ token 的 prompt 要切兩個 chunk。
  - (b) 是 mixed4096≈mixed2048≈mixed8192，17.43，比 chunk8192 的 15.75 高 11%。
  - FA3 修補版與原版相同。pd_prio 在 (a) 低 19%，(b) <6。
- pd_prio 的 TTFT 尾巴（只用現有 log）：
  - 根本原因是 prefill 本身慢。eager prefill 每次呼叫 CPU 約 82 ms，與 token 數無關；solo TTFT 是 chunk 臂的 2.3～5 倍。
  - 單一 prefill 槽因此在 13 req/s 時已忙 87%，造成排隊。
  - 被 decode 優先權餓到的部分 ≤12 ms。
- 不同步並行：
  - IMA 的元凶是 SGLang 讓 decode 與 prefill graph 共用同一個 CUDA graph memory pool：兩者在同一條 stream 上 capture 時，中間 tensor 會重疊。整卡不切 SM 也會崩潰（848604）。
  - 改在各自的分區 stream 上 capture，或讓 prefill 用自己的 pool，就不會出錯。`num_token_non_padded` 也一併隔離。
  - sanitizer 在跑到並行之前，自己在主機端的 cuGraphLaunch 崩潰了，沒有派上用場。
  - 分區 48｜84 SM 時，並行 decode 慢 28%～39%：MoE 與 attention 各約 +30%，干擾來自記憶體系統。prefill 慢 19%～26%。
  - 整卡臂 (1) 有 1 個 token 的 argmax 與單跑不同，依關卡沒有量，待決定。

## Demo 影片用：B0 與 L4S 並排實跑（2026-12-23；job 1104939，已投遞、結果待回填）

- 目的：課程 demo 影片的實跑畫面。不是新實驗，不改任何正式數字。
- 設定：nano4 一節點 2 張 H200，GPU 0 跑 B0、GPU 1 跑 L4S，同時進行；負載 (a)，rate 8／14／16，每點 1,000 個請求；rate 清單與 job 1067667 相同，所以請求序列相同。
- 程式：本 repo `cdea442c` 的 `run/`、`src/`、`results/lad/ref`、`results/moecfg_tuned` 乾淨副本；job 腳本與設定在 nano4 的私有工作目錄（不進 repo）。
- 啟動前檢查：`run/check_commands.py` 37 筆紀錄 0 差異；兩臂 `serve.sh --print` 正常。
- 預估：約 20 分鐘、約 33 SU（--time 35 分，最壞約 58 SU）。
- 1104939：COMPLETED 但 4 分 08 秒就停（billing 20，約 7 SU）。兩臂 server 都沒起來：SGLang 啟動時 JIT 編譯 kernel 找不到 `ninja`（在 venv 的 `bin/`，但 `run/` 只呼叫 `$VP_PY`，沒把該目錄加進 PATH）。修法：`run/common.sh` 把 `VP_PY` 所在目錄加進 PATH。
- 重送 1104997（使用者同意）：設定相同，只差上述修正。
- 結果：COMPLETED，elapsed 11:34，billing=20 ⇒ 約 19.3 SU（另 1104939 失敗約 7 SU）。trace 雜湊三個 rate 都 OK。
  - 負載 (a)、rate 8／14／16（只有 3 個點，goodput 線性內插，n=1）：v1 k=7.5 @90 B0 14.88、L4S 15.77；@99 B0 14.09、L4S 8.97。
  - r14：TTFT P50 B0 79／L4S 161 ms；TPOT 中位 18.90／6.74 ms；TBT P99（step）55.9／30.2 ms；accept len 2.51。
  - 用途只是 demo 影片畫面；不取代 12-09 正式表（rate 網格較密）。
- 12-23 晚重跑（影片 v2：畫面改用 SGLang 原生 log＋bench_serving＋nvidia-smi dmon 的 tmux 分割畫面；job 腳本只多加 `nvidia-smi dmon`）：
  - 1105403：4 秒失敗（約 0.1 SU）。監看腳本先建了 `work/out/<arm>_a`，bench.sh 拒絕覆寫既有目錄。監看腳本改成只等待目錄出現。
  - 1105458：COMPLETED，elapsed 11:16，billing=20 ⇒ 約 18.8 SU；trace 雜湊三個 rate 都 OK。v1 k=7.5 @90 B0 15.27、L4S ≥16（超出網格上緣）；@99 B0 14.13、L4S 8.98。r14：TTFT P50 76／158 ms，TBT P99（step）54.5／29.8 ms，bench_serving Median TPOT 18.42／6.64 ms、P99 ITL 54.48／24.78 ms。L4S 比 B0 晚約 2.5 分鐘開始測量（載入較久），兩臂不是同時刻跑同一個 rate。
  - 與 1104997 一致（同 trace，差異在雜訊內）。
- 12-23 深夜第三版（影片 v3）：負載 d、rate 8／9.5／11；run/bench.sh 加了預設關閉的同步點 `VP_BARRIER`（兩臂每個階段同時開始，逾時 900 秒；不設時行為不變，check_commands 37／37 一致）；probe.py 在每個 rate 開始 25 秒後對兩邊同時送同一個串流 chat 請求（temperature 0、max_tokens 320），每個 rate 多 1 個請求。
  - 1105658：COMPLETED，elapsed 12:47，billing=20 ⇒ 約 21.3 SU；trace 雜湊三個 rate 都 OK；兩臂各階段開始時間相差 ≤1 秒。
  - v1 k=7.5 @90：B0 <8、L4S 9.97（12-09 正式表 B0 8.20、L4S 10.82，同方向）。r9.5：bench_serving Median TPOT 19.47／6.74 ms、P99 ITL 79.02／35.61 ms、Median TTFT 54.73／83.20 ms。
  - 串流探針完成時間（B0／L4S）：r8 5.8／4.0 s、r9.5 5.9／4.0 s、r11 7.4／6.0 s。兩臂輸出文字不完全相同（批次組成與浮點差異）。

## 換 prefill MoE 的 smem 佔用，讓 decode block 同時駐留（2026-12-27；job 1135025，負結果）

- **結論：不值得跑 serving。** 5 個替代設定在 4 格（T × bs）裡沒有一格贏現行設定；三個 80 KB 設定 4 格全輸。
- 起因：現行 prefill MoE 每 SM 3 個 72 KB block，只剩約 11 KB smem，decode MoE（54 KB）進不來。想知道縮小或改變 prefill 的佔用，能不能讓兩邊同時駐留。
- 做法：不改 kernel，只換 prefill `fused_moe` 的 Triton 設定。每 block smem＝`num_stages × BLOCK_K × (BLOCK_M + BLOCK_N)`，和 ncu 相符（C80a 多 1 KB）。單層連續滿載 microbench，harness 沿用 `bwattr.py`。
- 檔案：判準 `docs/smem-footprint-prereg.md`；程式 `src/pd/smemfit.py`、`smemfit_an.py`、`smemfit_pairs.py`、`jobs/smemfit.job.sh`；資料 `results/smemfit/1135025/`。
- 執行：hgpn003，COMPLETED，5:29，billing 2 ⇒ 約 0.91 SU；3 個 rep 都完整。prefill 輸出和 C72 比，相對誤差 ≤ 1.6e-4。
- 判準在送出前寫好（檔案時間 02:05，送出 02:08），但**當時沒有先 commit**，和本 repo 的慣例不同。`smemfit.py`、`smemfit_an.py`、job 腳本和 job 內的副本 md5 相同。`smemfit_pairs.py` 是跑完才寫的。

### 主表（3 rep 中位數；J＝T_v＋T_l，1.0＝輪流跑）

| 設定 | BM／BN／stages | 每 block | 每 SM | prefill 單跑（2048／8192） | J：2048 bs32 | 2048 bs128 | 8192 bs32 | 8192 bs128 |
|--|--|--:|--:|--|--:|--:|--:|--:|
| C72（現行） | 64／128／3 | 72 KB | 3 | 1.000／1.000 | 1.096 | 1.049 | 1.052 | 1.036 |
| C48 | 64／128／2 | 48 KB | 3 | 0.910／0.948 | 1.045 | 1.018 | 1.012 | 1.001 |
| C96（對照） | 64／128／4 | 96 KB | 2 | 0.966／0.972 | 1.077 | 1.037 | 1.041 | 1.020 |
| C80a | 64／256／2 | 81 KB | 2 | 0.708／0.768 | 0.895 | 0.915 | 0.864 | 0.875 |
| C80b | 64／64／5 | 80 KB | 2 | 0.825／0.838 | 0.975 | 0.963 | 0.920 | 0.926 |
| C80c | 32／128／4 | 80 KB | 2 | 0.817／0.805 | 0.972 | 0.961 | 0.890 | 0.906 |
| C72＋duty 0.85 | 同 C72 | 72 KB | 3 | — | 1.094 | 1.045 | 1.061 | 1.033 |

### 為什麼沒用

1. **C48：卡在暫存器，不是 smem。【已證，ncu】** C72 和 C48 都用 165 個暫存器（配置 168）× 128 執行緒 × 3 個 block＝64,512，佔每 SM 65,536 的 98%。縮到 48 KB 空出約 83 KB smem，decode 還是沒有暫存器可用。
   - 判準檔預測「每 SM 4 個，空位被 prefill 自己填滿」，**這個預測是錯的**，實際仍是 3 個。
   - 混淆：Triton 只對 > 48 KB 的 kernel 設大 smem 偏好（`pd/MEASURE.md`「真實 serving kernel 的 smem／carveout 設定」），所以 C48 可能連 carveout 偏好也變了。
2. **C80b／C80c：放得下，但 prefill 慢 16～20%。【已證】** 靜態容量算起來 decode MoE 8／8 都放得下。沒有直接量到兩邊的 block 真的同時在一個 SM 上。
   - C80a 每 thread 用 255 個暫存器，2 個 block 就用滿，decode 放不下。
3. **機制判準不成立。** decode MoE 完全落在 prefill MoE 期間的損失（中位數）：

   | 設定 | 2048 bs32 | 2048 bs128 | 8192 bs32 | 8192 bs128 |
   |--|--:|--:|--:|--:|
   | C72 | 0.196 | 0.168 | 0.242 | 0.222 |
   | C96 | 0.160 | 0.143 | 0.210 | 0.196 |
   | C80b | 0.160 | 0.133 | 0.213 | 0.180 |
   | C80c | 0.154 | 0.131 | 0.209 | 0.176 |

   - bs128 是乾淨的對照（C96 旁邊放不下 54 KB）：C96 已拿到 C80b／C80c 降幅的 57～71%。所以好處多半來自 prefill block 變少，不是 decode 放得下。
   - bs32 的對照不乾淨：decode 的 up 只要 30 KB，C96 剩的 35 KB 放得下。這是設計時漏掉的。
4. 和 970823「施壓者 CTA 減半，受害者變快但 J 下降」同方向。

> [!superseded] 2026-12-29 更正（job 1147905，見下一節）：下面的 G2 段包含測試框架自己加的 `xm.copy_`，它會等 prefill 的 kernel 跑完，還會連帶拉長 DeepGEMM 的等待。拿掉 copy 後，MoE 是最大的單一項（35～45%），G2 段降到 22～28%。下表的 G2 佔比不能引用，數字保留供對照。

### 事後拆解（不在判準內）：decode 多花的時間在哪一段

`smemfit_pairs.py`，C72，每個 decode 層比單跑多出的 µs：

| 格 | G1（qkv） | ATT（FA3） | G2（o_proj 段） | MoE | 合計 | G2 佔比 | MoE 佔比 |
|--|--:|--:|--:|--:|--:|--:|--:|
| 2048 bs32 | 14 | 36 | 79 | 39 | 169 | 47% | 23% |
| 2048 bs128 | 34 | 22 | 78 | 45 | 180 | 44% | 25% |
| 8192 bs32 | 34 | 15 | 364 | 46 | 458 | 79% | 10% |
| 8192 bs128 | 30 | 18 | 361 | 52 | 461 | 78% | 11% |

- **【觀察】** G2 段單跑只有約 13 µs，和 prefill MoE 重疊時變成 7～17 倍。G2 段包含 fp8 量化、DeepGEMM、一個 copy 和時間戳，沒有再細分是哪一個在等。
- **【觀察】** serving 也不是 MoE 為主：attention＋GEMM 佔 kernel 拉長量六成以上，decode MoE 約四分之一（`pd/MEASURE.md`「decode 的上限」一節）。但那裡 fp8 GEMM 只有 ×1.57，所以本 microbench 的倍數不能搬到 serving。
- **【推論，未驗證】** 兩個候選原因：
  - decode 的 DeepGEMM 每 block 要 99～211 KB，要等 SM 上的 prefill block 走光才進得去；
  - SM 的 carveout 要重設（971385、971459 量過 100～300 µs 的等待）。
  - 反例：G1 的佔用一樣大，在 prefill MoE 下只有 2.5～2.9 倍，所以單看佔用大小解釋不了。

### 功耗

> 2026-12-29 補充（job 1147905）：拿掉 copy 後，decode 層速率掉 27～48%，時脈掉 9～15%。「時脈不是主因」不變。

- 一起跑時 `sw_power_cap` 幾乎一直是真，約 700 W。prefill 單跑就已經封頂。
- 時脈中位數：decode 單跑 1,974／1,980 MHz（bs32／128），prefill 單跑 1,712／1,562 MHz（2048／8192），一起跑 1,600～1,752 MHz。
- decode 的時脈掉 11～19%，層速率掉 35～70%。所以在這個 harness 裡，時脈不是 decode 損失的主因。`clocks.sm` 在有 tensor 工作時約高估 9%。

### 限制

- 單一節點、單一行程。T＝2048 的絕對值在本 harness 會跨 job 跳動（`docs/bandwidth-attribution-and-direct-control.md` 5.3 之後各節），只看同一個 job 內的相對比較。
- decode 路由是合成的：bs128 143 個 tile、bs32 96 個，真實約 185／137。
- decode attention 用 FA3 page 1，不是 serving 的 v3／v6。沒有載模型，權重是隨機的；`SF_MODEL` 只需要一份 `config.json`（附在結果目錄）。

### 下一步

> 2026-12-29：第一點在沒有 copy 的情況下重驗，仍成立。第二點已查，見下一節。

- 關閉「調 prefill MoE 的 smem／stages」這條線。重開條件：暫存器用量明顯變少、速度又不輸現行設定的 prefill MoE kernel。
- 先查 G2 段是哪一個 kernel 在等、等什麼，再決定要不要改 decode 的 GEMM。

## decode 的 G2 段是誰在等；拿掉測試框架的 copy 重驗 smemfit（2026-12-29；job 1147905）

- **結論 1（登記判準：混合）。** G2 段多花的時間，copy 佔 43～50%，DeepGEMM 佔 42～51%，兩者都沒到 70%。
- **結論 2：smemfit 的負結果成立。** 沒有 copy 時，C80b 在 3／4 格較差、C80c 在 4／4 格較差，C96 和現行設定打平，沒有一個設定較好。
- **結論 3：上一節「多花的時間以 G2 段最多」主要是測試框架造成的，要更正。** 沒有 copy 時，MoE 是最大的單一項（35～45%），兩段 GEMM 合計 36～49%，attention 14～24%。
- 檔案：判準 `docs/g2-split-prereg.md`（送出前 commit：`36c26a52`）；程式 `src/pd/g2split.py`、`g2split_an.py`、`jobs/g2split.job.sh`；跑完才寫的 `g2split_post.py`、`g2split_trace.py`；資料 `results/g2split/1147905/`（sqlite 不進 repo）。
- 執行：hgpn020，COMPLETED，6:02，billing 2 ⇒ 約 1.0 SU；4 個 rep 都完整。所有設定、以及「輸出到另一塊記憶體」的寫法，輸出都和原寫法相同（相對誤差 0）。
- 重現：1135025 的 4 格 T_v 是 0.534／0.645／0.298／0.415，這次 0.537／0.650／0.299／0.420（不同節點）。

### 誰在等（C72；每個 decode 層比同變體單跑多出的 µs，4 rep 中位數）

| 格 | 變體 | qkv 段 | attention | o_proj 量化 | o_proj DeepGEMM | copy | MoE | 合計 | T_v | T_l |
|--|--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 2048 bs32 | 有 copy | 13 | 33 | 4 | 34 | 37 | 37 | 160 | 0.545 | 0.567 |
| 2048 bs32 | 無 copy | 23 | 17 | 6 | 19 | — | 52 | 117 | 0.629 | 0.490 |
| 2048 bs128 | 有 copy | 37 | 19 | 8 | 33 | 38 | 41 | 175 | 0.656 | 0.408 |
| 2048 bs128 | 無 copy | 22 | 22 | 6 | 23 | — | 50 | 123 | 0.728 | 0.341 |
| 8192 bs32 | 有 copy | 31 | 14 | 28 | 171 | 162 | 41 | 451 | 0.307 | 0.759 |
| 8192 bs32 | 無 copy | 24 | 44 | 8 | 33 | — | 73 | 183 | 0.519 | 0.575 |
| 8192 bs128 | 有 copy | 24 | 22 | 25 | 175 | 155 | 56 | 457 | 0.423 | 0.624 |
| 8192 bs128 | 無 copy | 43 | 36 | 11 | 49 | — | 73 | 211 | 0.611 | 0.446 |

1. **copy 是在等，不是在跑。【已證，現象】**
   - nsys（8192 bs128，只有 0.12 s，含追蹤開銷）：copy 本身 2.6 µs，前面平均空等 215 µs，p90 770 µs。2048 bs128 是等 34 µs。
   - 時間戳：copy 若在 prefill MoE 的 down kernel 執行中發出，幾乎都在該 kernel 結束的 20 µs 內才完成。
   - 改用一般 kernel 做同樣的 copy，多花的時間只剩 3～10 µs。所以問題出在 `cudaMemcpyAsync` 這個 op，不是搬資料。
   - 和 `pd/MEASURE.md`「copy engine」一致：同卡 memcpy 要用 SM，SM 被佔滿時不前進。【推論】它沒有吃到 decode stream 的優先權。
2. **DeepGEMM 的長等待來自 prefill 的 FA3，不是 prefill MoE。【觀察】** T＝8192 有 copy 時，o_proj 的 DeepGEMM 若在 prefill 的 qkv 段發出，平均要 830 µs，接近整個 FA3 prefill（約 910 µs）。在 prefill MoE 期間發出只要 15～33 µs。
   - FA3 prefill 每 SM 佔 163 KB、整段不讓位，DeepGEMM 要 99～211 KB，放不進去。
   - 無 copy 時這種撞期仍會發生，單次平均一樣要 640～810 µs，只是次數變少。【推論】copy 把 decode 的節奏對齊到 prefill 的 kernel 邊界，撞期才變多。
3. **登記的「灌水」判準是 2／4 格，沒過 3／4。** T＝8192 整層多花時間降到 40～47%，兩格都過；T＝2048 降到 68～79%，沒過。

### smemfit 重判（沒有 copy）

| 設定 | J 差：2048 bs32 | 2048 bs128 | 8192 bs32 | 8192 bs128 | 贏 duty 曲線 |
|--|--:|--:|--:|--:|--:|
| C96 | +0.001 | −0.004 | +0.002 | −0.005 | 0／4 |
| C80b | −0.031 | −0.031 | −0.026 | −0.031 | 0／4 |
| C80c | −0.042 | −0.036 | −0.049 | −0.043 | 0／4 |

- C72 的 J 是 1.119／1.070／1.093／1.056，仍然只比輪流跑快 6～12%。
- C80b 讓 decode 變快（2048 bs32：T_v 0.629 → 0.785），但 prefill 掉更多（T_l 0.490 → 0.298）。效果等同把 prefill 放慢，比直接用 duty pacing 差。
- 差距比 1135025（−0.07～−0.16）小，因為那次 prefill MoE 變長會讓 copy 等更久。

### 影響範圍

- **T_v 受影響大，J 受影響小。** 8192 bs32 的 T_v 從 0.30 變 0.52，J 只從 1.06 變 1.09。等待的時間是讓給 prefill，不是憑空消失。
- **`bwattr.py` 有同樣的 copy**（decode、prefill 都有），所以 `docs/bandwidth-attribution-and-direct-control.md` 裡 T＝8192 的 decode 損失絕對值很可能偏高。相對結論有沒有變，**沒有重驗**。
> [!superseded] 2026-12-29 更正（job 1148415，見下一節）：下面這條推論不成立。實測每步的同卡 memcpy 只等 0.003～0.013 ms；`input_ids` 等 buffer 用的是一般 kernel。

- **serving 可能也會遇到。【推論，沒有量】** SGLang 的 decode 每一步在重播 graph 前，會用同卡 `copy_` 更新 `input_ids`、`positions` 等 buffer（`decode_cuda_graph_runner.py`）。若此時 prefill MoE 在跑，每步可能多等一次。`pd/MEASURE.md` 估的每步 1.0～1.4 ms 只算 kernel 執行時間，不含這種等待。

### 下一步

> 2026-12-29：第一點已量，結果是不用改，見下一節。

- 在 serving 量 decode 每步開頭的 copy 等多久。若明顯，改成一般 kernel 做 copy，不用動模型 kernel。
- 決定 bwattr 的 T＝8192 要不要在沒有 copy 的情況下重驗。

## serving 的 decode 每步同卡 copy 會不會等 prefill（2026-12-29；job 1148415）

- **結論（登記判準：關閉）：幾乎不等。** 每步只有 1 個同卡 memcpy，等 0.003 ms（2048 輸入）／0.013 ms（8192 輸入），遠低於 0.05 ms。和送出前的預測一致。
- **上一節「serving 可能也會遇到」的推論不成立。** `input_ids` 等 buffer 走 `torch._foreach_copy_`，是一般 kernel，不是 memcpy。
- **事後發現：每 1 ms 的 prefill 裡，傷 decode 最多的是 FA3 attention，不是 MoE。** 這也回答了 `pd/MEASURE.md` 閘門那節一直沒跑的「第 0 步」。
- 檔案：判準 `docs/step-copy-prereg.md`（送出前 commit：`8d94ff05`）；程式 `src/pd/stepcopy_an.py`、`stepcopy_load.py`、`jobs/stepcopy.job.sh`；跑完才寫的 `stepcopy_post.py`、`stepcopy_s49.py`；資料 `results/stepcopy/1148415/`（trace 不進 repo）。
- 執行：hgpn015，COMPLETED，4:35，billing 10 ⇒ 約 3.8 SU。L3 臂（pyhook41）、亂數權重、nsys 逐節點追蹤，兩段各 4 秒。
- 有效條件都符合：209／229 個 decode 步，prefill 佔窗口 57%／69%，沒有 Traceback，請求全部完成。

### 同卡 memcpy

| 負載 | 每步幾個 | 每次等 | 每步等 | 每步時間 |
|--|--:|--:|--:|--:|
| 2048／256 @ 14 req/s | 1.00 | 3.3 µs | 0.003 ms | 19.30 ms |
| 8192／256 @ 4 req/s | 1.00 | 13.0 µs | 0.013 ms | 17.71 ms |

- 排程用的 stream 每步也有 1 個同卡 memcpy，它確實會等（平均 46／159 µs，最久 1.7 ms）。但 decode 的工作早就排在前面，沒有觀察到 decode 因此變慢（0.000 ms／步）。

### 事後拆解（不在判準內）：decode 每步多花的時間來自哪一類 prefill kernel

等待＝輪到它卻還不能開始的時間；變慢＝比同視窗內沒和 prefill 重疊的同形狀 kernel 多跑的時間。單位 ms／步。

| 負載 | prefill kernel | 等待 | 變慢 | 合計 | 該類 prefill 時間 | **每 1 ms prefill 的傷害** |
|--|--|--:|--:|--:|--:|--:|
| 2048 | fused_moe | 0.48 | 1.32 | 1.81 | 5.84 | 0.31 |
| 2048 | FA3 attention | 0.52 | 0.11 | 0.63 | 0.71 | **0.89** |
| 2048 | DeepGEMM | 0.28 | 0.19 | 0.47 | 0.80 | 0.59 |
| 2048 | 小 kernel | 0.26 | 0.89 | 1.15 | 3.61 | 0.32 |
| 8192 | fused_moe | 0.44 | 1.03 | 1.47 | 5.71 | 0.26 |
| 8192 | FA3 attention | 2.33 | 0.18 | 2.52 | 2.58 | **0.98** |
| 8192 | DeepGEMM | 0.58 | 0.05 | 0.63 | 0.74 | 0.86 |
| 8192 | 小 kernel | 0.37 | 0.69 | 1.06 | 3.16 | 0.34 |

1. **FA3 每 1 ms 的傷害約是 MoE 的 3～4 倍。** 閘門那節登記的條件是「MoE 要 ≥ FA3 與 GEMM 的 2 倍才往下做」，這裡方向相反，所以只擋 MoE 的閘門擋錯對象。
2. **傷害的方式不同。** FA3 讓 decode 完全停住：8192 時每步約 1.8 次、每次平均 1.3 ms、最久 2.0 ms。MoE 讓 decode 跑得慢一點，很少讓它停住。
3. 停住的多半是 decode 的小 kernel（量化、norm），因為它們數量最多，剛好輪到誰就是誰。
4. 和既有紀錄一致：FA3 prefill 是 persistent、grid 132，stream priority 不能搶占（`pd/MEASURE.md` M3，原本標為推測）。
5. **若 FA3 能完全讓位，上限是每步省 0.6 ms（3%，2048）／2.5 ms（14%，8192）。** 這是上限，不是預期收益；prefill 也會因此變慢。

### 限制

- 亂數權重、兩段各 4 秒、只跑一次。nsys 逐節點追蹤會拉長步時間，絕對值不能和正式結果比。
- 8192 負載的 decode 批次小，部分步低於 32，attention 會退回 FA3，和 v3 的行為不同。
- 沒有 BWA、沒有 EAGLE3，不是最終系統 L4S。
- 等待裡可能混有等其他 stream event 的時間；在 graph 外的 op 加上 graph 第一個 op，合計上限是 0.08／0.14 ms／步。

### 下一步

- 同卡 copy 這條線關閉。
> 2026-12-29：下面這點已試（job 1148567，見下一節）：TPOT 降 15%，但 TTFT 變 2.5 倍，只是取捨。

- 值得試的是讓 FA3 prefill 讓位：microbench 已經有兩種做法（`fa3vp` 的讓位版、切片，`pd/MEASURE.md` 893717、962527），但 `run/` 的系統裡沒有用到。先看長輸入的負載，那裡上限最大。

## L3 serving 裡讓 prefill 的 FA3 讓位：decode 變快，但 TTFT 變差更多（2026-12-29；job 1148567）

- **結論（登記判準：只是取捨）：不要一直開。** 8192／256 @ 4 req/s 時，非 persistent 的 prefill FA3（N）讓 TPOT 中位數降 15%、ITL p99 降 43%，但 TTFT 中位數變成 2.5 倍（507 → 1,255 ms）。
- **照 vPower 的 (c) SLO（TTFT 1,090 ms、TPOT 28.2 ms），達標率從 64% 掉到 41%。【事後】** N 的 TPOT 沒有一筆超標（S 有 150 筆），但 TTFT 超標從 92 筆變 284 筆（各 480 筆）。
- **不改 kernel 的便宜做法（`sm_margin=32`，M32）：關閉。** TPOT 只降 1.3%，TTFT 變差 32%。
- 和 `pd/MEASURE.md` 893717「不建議把讓位版接進 serving」的判定方向一致。那次只有 attention microbench，這次補上端到端。
- 檔案：判準 `docs/fa3-np-prereg.md`（送出前 commit：`636403cf`）；程式 `jobs/fa3np_build.job.sh`、`jobs/fa3np.job.sh`、`src/pyhook41n/`、`src/pd/fa3np_{check,load,an}.py`；跑完才寫的 `src/pd/fa3np_post.py`；資料 `results/fa3np/1148567/`（trace、`.so` 不進 repo）。

### 做法

- N 是 `src/pd/fa3vp/apply_yld.py` 裡的 `VP_NP=1`：每個 CTA 只做一塊 tile，SM 每塊還一次，由硬體優先權讓 decode 先拿。
- 沒有用旗標版 Y：serving 的 decode stream 幾乎沒有空檔，旗標會一直舉著，等於 prefill 暫停。
- L3 的 prefill 走 `pack_gqa` 編譯單元（page_size 256、varlen q），893717 只改了 page_size 1 那個，所以重編。
- 建置檢查（1148549）：N、B 的輸出和安裝版逐位元相同。單跑時 N 慢 11%（4096 chunk），M32 慢 21～31%。
  - 更正（同日）：這裡量的是 4096 token 的形狀，但純 8192 負載不切塊（`VP_PD_ADAPT=4` 只在長短 prompt 混合時才切），實際是整個 8192、每批最多 2 筆、context 0。真實形狀的單跑成本見下一節。
- 四個臂在同一個 server 裡切換，4 個 rep，每個 rep 四臂的到達時間與 prompt 相同。
- 有效條件都符合：16 塊各 120 筆全部完成、每塊只走指定的臂、沒有 Traceback；自編原版 B 和 S 差 TPOT +0.7%、TTFT +1.2%。

### 結果（每塊取中位數或 p99，再取 4 個 rep 的中位數；括號是和 S 配對的變化）

| 臂 | TPOT p50 | TPOT p99 | ITL p99 | TTFT p50 | TTFT p99 |
|--|--:|--:|--:|--:|--:|
| S 安裝版 | 24.48 ms | 32.42 | 39.91 | 507 ms | 1,796 |
| B 自編原版 | 24.44（+0.7%） | 32.23（−0.2%） | 40.06（+0.2%） | 512（+1.2%） | 1,778（−0.1%） |
| **N 讓位版** | **20.73（−15.0%）** | 21.02（−35.2%） | 22.84（−42.5%） | **1,255（+147.7%）** | 2,668（+43.4%） |
| M32 | 24.14（−1.3%） | 31.20（−3.6%） | 37.82（−4.6%） | 669（+32.0%） | 2,071（+20.9%） |

- N 的 TPOT 四個 rep 都下降（−5.5%～−25.5%），TTFT 四個 rep 都變差（+115%～+244%）。
- 【事後】每筆請求的總時間（TTFT＋其餘 token）：N 的平均少 6.6%，四個 rep 都下降（−5.0%～−9.8%）；中位數少 2.8%，但有 rep 是變差的（−13.7%～+1.7%）。

### 機制（S、N 各 4 秒 trace；登記條件：等 FA3 至少少一半，成立）

| 每步，ms | S | N |
|--|--:|--:|
| decode 等 prefill FA3 | 2.83 | 0.72 |
| decode kernel 被 FA3 拖慢 | 0.19 | 1.15 |
| 一步總長 | 19.35 | 16.08 |

- 停住幾乎消失了：等 FA3 超過 50 µs 的次數從每步 2.35 次（平均 1.2 ms）變成 0.92 次（平均 68 µs）。代價是兩邊同時跑，decode 的 kernel 變慢，拿回約 1 ms。
- **TTFT 變差的原因：prefill 變慢，加上負載已接近滿載。【推論】** 重疊時 FA3 平均從 1.23 變 1.77 ms（+44%），換算每次 FA3 呼叫的 prefill kernel 總時間 +8%。prefill 本來就佔視窗 76%，少一點容量，佇列就長很多。每批合併的 chunk 也從 2.87 增到 3.50，和排隊變長一致。
  - 更正（同日）：「2.87 → 3.50」的單位是 4096 token，不是 chunk 數；換成每批請求數是 1.43 → 1.75。
- 上一節寫「上限每步省 2.5 ms（14%）」，這次 TPOT 降 15%，超過了。原因是區塊的負載比那段 trace 重，而且 N 讓同時在跑的 decode 變少（平均 22.6 → 17.7 個），步也跟著變短。那個上限只適用當時的 trace。

### 限制

- 亂數權重，MoE 的 expert 分布不真實；server 掛在 nsys session 下。絕對值與達標率不能和正式結果比，只看臂之間的差。
- 一種負載、一張卡、一個節點。這個到達率接近 prefill 滿載，負載低一點時 TTFT 的代價會比較小（錄 trace 的那兩塊只差 +27%，但各只有一塊）。
- 四臂都有 94% 以上的取樣撞功耗上限。
- 只到 L3，沒有 BWA、沒有 EAGLE3。沒有和 BWA 的節流階比過：不知道 N 是不是比「用節流換 TPOT」更划算。

### 下一步

> 2026-12-29：下面這點已測（job 1148677，見下一節）：達標率 +5.8 個百分點，剛過門檻，還不穩。

- **依佇列切換 N／S。【未測】** 沒有請求在排隊時用 N，有排隊時用 S。N 的好處（沒有 TPOT 超標）和壞處（排隊）發生在不同時候，而且 prefill 的 FA3 在 graph 外，每次呼叫都能換，不用重新錄 graph。判準應該用達標率，不是 TPOT。
- 若成立，再和 BWA 的節流階放在同一個 job 比。

## 沒人排隊才讓 prefill 的 FA3 讓位：達標率小幅提高，剛過門檻（2026-12-29；job 1148677）

> [!superseded] 被 job 1148780 取代（同日，見最後一節）：換 8 組新的到達序列後沒有重現（+0.7 個百分點，3/8 rep），規則 Q 關閉。這裡的 +5.8 來自偏快的到達序列。

- **結論（登記判準：值得接，但剛過門檻）。** 8192／256 @ 4 req/s：規則 Q（等待佇列是空的才用讓位版 N，否則用現行版 S）達標率 76.0%，S 70.2%，N 44.2%。比最好的固定臂高 5.8 個百分點（門檻 5），4/4 個 rep 不輸 S。
- **這個差距還不穩。【事後】** 各 rep 是 +5.0、0.0、+15.0、+3.3；拿掉最好的那個 rep 只剩 +2.8。區塊重抽的 95% 區間是 +1.9～+14.2。
- **只在 TPOT 目標接近 S 的實際 TPOT 時有用。【事後】** TPOT 目標 24～30 ms 時多 3.3～7.1 個百分點，32 ms 以上反而少 1.7；目標整體 ×1.25 時沒有差別（87.9% 對 88.1%）。
- **3.5 req/s 沒有好處**（只記錄，2 個 rep）：Q 91.0%，S 91.9%。
- W（等最久的請求不到 300 ms 就用 N）：只記錄，74.6%，+4.4。
- 檔案：判準 `docs/fa3-switch-prereg.md`（送出前 commit：`5410ac3e`，重送前補記：`24182e56`）；程式 `src/pyhook41n/`、`src/pd/fa3np_load.py`、`src/pd/fa3sw_an.py`、`jobs/fa3sw.job.sh`；跑完才寫的 `src/pd/fa3sw_post.py`；資料 `results/fa3sw/1148677/`。

### 結果（4 req/s，4 個 rep、每臂 480 筆；達標＝TTFT ≤ 1,090 ms 且 TPOT ≤ 28.2 ms）

| 臂 | 達標率 | 只有 TTFT 超標 | 只有 TPOT 超標 | 兩者都超標 | TTFT p50 | TPOT p50 | 用 N 的呼叫 |
|--|--:|--:|--:|--:|--:|--:|--:|
| S 固定用現行版 | 70.2% | 30 | 60 | 53 | 504 ms | 23.69 ms | 0% |
| N 固定用讓位版 | 44.2% | 268 | 0 | 0 | 1,262 ms | 20.00 ms | 100% |
| **Q 沒人排隊才用 N** | **76.0%** | 40 | 24 | 51 | 588 ms | 22.69 ms | 65% |
| W 等不到 300 ms 就用 N | 74.6% | 68 | 13 | 41 | 639 ms | 22.19 ms | 79% |

- 和預期的機制一致：Q 救回的是「只有 TPOT 超標」的請求（60 → 24），代價是「只有 TTFT 超標」多 10 筆。「兩者都超標」的幾乎沒動（53 → 51），那些是真的排長隊，換 kernel 幫不上。
- 同一筆請求比較，Q 比 S 多達標 33 筆、少 5 筆。
- 規則成本可忽略：每次呼叫不到 2 µs，不重錄 graph，也不加新的執行緒。
- 真實形狀的單跑成本：N 在 1×8192 慢 11～16%，2×8192 慢 5～8%（1148627、1148677）。

### 無效的第一次送出（job 1148627）

- Q、W 的規則沒有啟動，全部走 S。SGLang 暖機後凍結 GC，hook 用 `gc.get_objects()` 找不到 scheduler。計數器擋下了結果，不列入判定。
- 修正後從 scheduler 迴圈取得物件，暖機後若有臂沒生效就停。
- 它剛好量到雜訊：三個實際相同的臂是 64.2%、63.3%、63.1%。換節點的差別比較大（S 在三個 job 是 63.5%、64.2%、70.2%），所以只能同 job 比。

### 限制

- 亂數權重、單一負載形狀、單一節點。達標率不是正式成績。
- 四個 rep 是四組到達時間，同一塊內的請求互相影響，480 筆不是 480 個獨立樣本。
- 只到 L3。BWA（L4）也在用 prefill 換 decode，Q 可能和它重疊，沒有比過。

### 下一步

- **決定要不要接之前，先和 L4 比。** 在同一個 job 比 L3、L3＋Q、L4。L3＋Q 若不勝過 L4，就沒有單獨接的理由。
- 正式結論要用真權重重跑（31 GB，還沒下載）。

## 「沒人排隊才讓位」沒有重現，關閉；L4 在這個負載等於 L3（2026-12-29；job 1148780）

- **結論（登記判準：沒重現，Q 關閉）。** 8192／256 @ 4 req/s、8 組新的到達序列：規則 Q 達標率 86.5%，S（L3 現行版）85.7%，平均只多 0.7 個百分點，95% 區間 −5.8～+7.2，8 個 rep 只有 3 個不輸 S（門檻：≥ +2 且 6/8）。
- **上一節的 +5.8 是到達序列偏快造成的。【事後】** 兩個 job 合計 12 個 rep，Q 的好壞跟著該塊的實際到達速率走（等級相關 0.86）：每秒 4.4 個以上平均 +12.8（3 個 rep），4.0～4.4 平均 +1.7（4 個），4 個以下平均 −3.2（5 個）。1148677 的四組全在 4.1～4.5。
- **對「達標率 90% 的最高負載」這種計分沒有好處。【事後】** S 到 90% 的 5 個 rep，Q 有 2 個掉到 90% 以下；S 不到 90% 的 7 個 rep，Q 沒有一個救回 90%。
- **L4 和 L3 沒有差別**：85.8% 對 85.7%，每個 rep 差 0.8 個百分點以內。L4 全程停在原點檔位（pmoe）。
- 檔案：判準 `docs/fa3-l4-prereg.md`（送出前 commit：`3c20e605`）；程式 `jobs/fa3l4.job.sh`、`src/pd/fa3l4_an.py`；跑完才寫的 `src/pd/fa3l4_post.py`、`src/pd/fa3l4_tref.py`；資料 `results/fa3l4/1148780/`。

### 結果（8 個 rep、每臂 960 筆；達標＝TTFT ≤ 1,090 ms 且 TPOT ≤ 28.2 ms）

| 臂 | 達標率 | 只有 TTFT 超標 | 只有 TPOT 超標 | 兩者都超標 | TTFT p50 | TPOT p50 |
|--|--:|--:|--:|--:|--:|--:|
| S＝L3 現行版 | 85.7% | 51 | 64 | 22 | 479 ms | 19.18 ms |
| Q＝L3＋沒人排隊才讓位 | 86.5% | 103 | 20 | 7 | 554 ms | 17.60 ms |
| L4＝L3＋BWA | 85.8% | 50 | 63 | 23 | 478 ms | 19.10 ms |

- 機制沒變：Q 用 TTFT 換 TPOT。負載鬆的時候 S 沒有 TPOT 超標可救，Q 只剩代價。
- S 和 L4 在不同 server 程序，差距仍在 0.8 以內，所以這個設定的量測雜訊約 1 個百分點。Q 對 S 的起伏（−5.8～+17.5）是到達序列造成的，不是量測雜訊。

### L4 這一臂能說到哪裡

- 控制器有在運作（SLO 有載入，3,930 個窗口兩邊速度都有值）。但它每收滿 500 筆才決定一次，960 筆只決定了一次，結果是留在原點。所以這是「L4 在這段負載沒有動」，不是 L4 的完整評估。
- 留在原點和帳上 M2b 在 (c) 的紀錄同方向（真權重：(c) @90 為 −6.1%）。
- 參考表 `tref.json` 在大批次不準：decode 批次 17～32 時，實際一步是表的 1.75 倍。亂數權重和 8192 長上下文都可能是原因，沒有分開。
- **更正**：上一節寫「BWA（L4）也在用 prefill 換 decode」，不完整。它的階梯是雙向的，也有 decode 讓 prefill 的 Y1／Y2／Y4。

### 關閉與重開條件

- 讓位版 FA3 這條線（固定用、依佇列切換）關閉。
- 重開條件：計分看的是過載時的達標率（這個負載約每秒 4.4 個以上），而且切換規則要先看 decode 有沒有快超標，不能只看佇列。

### 限制

- 亂數權重、單一負載形狀、單一節點。達標率不是正式成績。
- 到達速率的分析是事後做的，每組只有 3～5 個 rep。
