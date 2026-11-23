# 切開 SM 不等於隔離：四條共用通道總表（草稿，2026-10-30）

H200 SXM（132 SM、8 GPC、700 W），nano4。數字出處見 `README.md` 帳本的 job。

## 1. 每條通道：誰會被傷、多嚴重、什麼條件下出現

| 通道 | 受害者（敏感） | 加害者 | 觸發條件 | 量到的傷害 | 可觀測性 | 出處 |
|---|---|---|---|---|---|---|
| ① 功耗上限 → 全晶片降頻 | 時脈綁（FFMA、GEMM、prefill） | 高功耗（cuBLAS GEMM、prefill） | 合計 ≥700 W | FFMA +23.6～25%，小 GEMM +36～39%；真實 PD（4B、12 req/s）85% 時間撞上限、時脈中位數 −13% | NVML 看得到（`sw_power_cap`） | M1、M1b、S5 |
| ① 溫度目標 → 降頻／~5 ms 瞬降 | 同上；瞬降傷 p99 | 持續高功耗 | GPU ≈60 °C（依節點） | sw thermal 93–97%；瞬降到 ~900–1,100 MHz、p99 +70% | 平均看得到，瞬降看不到（<NVML 取樣） | M6c、M7b、M10 |
| ② 同 GPC 時脈耦合 | 時脈綁、和加害者共用 GPC | tensor core（mma／wgmma） | 共用 GPC，與功耗無關 | 受害者 +9～10%（實際時脈 1,980 → ~1,800） | **NVML 看不到** | M1b、M2d、M3、MP1 |
| ③ 每 GPC 頻寬埠 | 頻寬綁（GEMV、小 batch MoE） | 同 GPC 的頻寬型鄰居 | 單獨：分區只涵蓋少數 GPC；共置：鄰居 >~2.3 TB/s | 單獨 −18～43%（集中 vs 分散）；共用埠 −18% | 看不到（要 kernel 內量） | M10、M11、M14–M17、Q1 |
| ③' HBM 總頻寬 | 頻寬綁 | 任何頻寬型 | 合計接近 ~4.3 TB/s | triad×triad +105% | 看得到（DCGM） | M1、M15 |
| ④ 主機端排程 | 延遲敏感（decode ITL） | 同程序內 CPU 重的工作（prefill Python 送 kernel） | 單執行緒鎖步迴圈 | ITL p99 73 ms（vs decode GPU 12 ms） | 看不到 GPU 指標，要 CPU profile | S7、S8、S8b |

## 2. 在什麼條件下誰主導

| 情境 | 主導通道 | 次要 | 證據 |
|---|---|---|---|
| microbench：時脈綁受害者＋tensor 鄰居，交錯擺放 | ② | ① | M3 |
| microbench：頻寬綁受害者單獨跑在少數 GPC | ③ | — | M10、M11 |
| microbench：兩個頻寬型 tenant | ③／③' | ① | M14、M15 |
| 真實同卡 PD，中負載（30B，~400 W） | **④** | ③、①皆不顯著 | S7、S8b |
| 真實同卡 PD，高負載（4B prefill 重，~690 W） | ① 撞上限（但 decode 頻寬綁、對時脈不敏感） | ④ | S5 |
| 真實同卡 PD，高負載（30B，20 req/s，~690 W）＋解耦 | **③' 共置記憶體競爭**（干擾 +26%）＋分區本身（SM 少 +29%） | ①（~0.8 ms，占干擾 ~20%）；② ③ GPC 擺放無差；④ 已解掉 | S9、S10、S11 |

## 3. 對策與效果

| 通道 | 對策（OS 類比） | 效果 | 出處 |
|---|---|---|---|
| ① | 每租戶焦耳額度／pacing（cgroup `cpu.max`、balloon） | FFMA 受害者 +7.4% → +0.1%（代價 BE −43%）；pace 比 pause 多 7% BE | M5、M9 |
| ① 計量 | 扣共用基礎功耗（~50 W）的歸屬 | 誤差 ±2% | M6 |
| ② | GPC 對齊（NUMA bind） | +10.1% → +0.4% | M3、M8 |
| ③ | 頻寬型分散（NUMA interleave），鄰居 >2.3 TB/s 時改獨佔 | +14～43% 頻寬 | M10–M17 |
| ④ | decode／prefill 解耦（top half／bottom half） | ITL p99 −74%（中負載）；高負載時無差（瓶頸回到 GPU） | S8b、S9 |
