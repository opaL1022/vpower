# SCENARIOS：四臂在不同負載、到達過程、SLO 定義下的勝負（2026-11-25）

由 `src/pd/scenarios_table.py` 從 `results/a0/scen_*.md` 產生；後者由 `src/pd/score_multi.py`（多臂目錄用 `src/pd/score_multi_dirs.py`）重新計分逐請求資料（0 SU 重算＋新跑的 (d)、gamma 兩輪）。

## 設定

- 模型 Qwen3-30B-A3B-Instruct-2507-FP8，H200 單卡，SGLang 0.5.19。所有臂開 dense graph buckets（_kE）。真實文本 prompt，每個 rate 點用互不重疊的 1,000 個 prompt（TEXTPOOL）。
- 四臂：`mixed4096`（基準）、`mixed4096+EAGLE3`、`pd_prio_go`、`pd_prio_go+EAGLE3_sync`。
  - **PD＋EAGLE3 一律是每步 synchronize 的保守下界**（pyhook33＋`VP_SPEC_SYNC=1`；solo TPOT 2.34 ms，不 sync 時是 1.96 ms）。
  - EAGLE3 是 3 步、topk 1。
- 負載：
  - (a) in 2048／out 256；(b) in 512／out 512；(c) in 8192／out 256。
  - **(d) 新**：80% 512＋20% 8192 token（真實文本），out 256。
- 到達過程：Poisson；**gamma CV 4（新）**，shape k＝1/16，由 client 端 `src/clienthook/sitecustomize.py` 把 `np.random.exponential` 換成 gamma。
- 門檻：同一 job 的 `mixed4096` solo（並行 1，不開 spec）。TTFT_solo 依輸入長度內插，T_iter＝solo TPOT 中位數。
- SLO 家族：
  - **v1 tight**：TTFT ≤ 7.5×TTFT_solo 且 TPOT ≤ 7.5×T_iter，goodput＝達成率 ≥ 90%／99% 的最大 rate（內插）。
  - **Sarathi**：全體 token 的 P99（另附 P90）TBT ≤ m·T_iter（m＝2、3、5、10），且 queueing 中位數 median(TTFT−TTFT_solo) < 2 s。結果是通過的最大 rate：取最後一個通過點與第一個失敗點的中點，所以**解析度是半個網格間距**，小於一格的差距不算數。
  - **deadline（ConfluxServe 式）**：第 i 個 token 的截止時間是 TTFT_slo＋(i−1)·TBT_slo，TTFT_slo＝7.5×TTFT_solo，TBT_slo＝2、3、5×T_iter；一個 request 要有 ≥95% 的 token 準時才算數。
  - **joint**：TTFT tight，且該 rate 點全體 P99 TBT ≤ 5·T_iter。
- 表格記號：
  - `<x`：網格最低點 x 已經不及格，真值在 0 和 x 之間。`>=x`：網格最高點 x 仍及格。
  - 括號內是相對 `mixed4096` 的百分比；兩邊有一邊是界時寫成不等式或 n/a。
  - winner 欄只在勝者確定高於其他所有臂（含界）時才判，margin 是對次佳臂。差距 < 2% 記為 tie（節點內散布約 1～2%）。
- v1 數字和 A0.md 稍有出入（≤0.5%），因為這裡的 TTFT 門檻依長度內插。
- **TBT 的兩種算法（2026-11-25 晚改）**：bench_serving 收到一個含多個 token 的 SSE chunk 時，把間隔平均分給這幾個 token（同一 chunk 的 ITL 是完全相同的浮點數）。spec 臂一步吐約 2.5 個 token，所以 per-token ITL 低估了使用者看到的停頓。
  - **主算法＝步間隔**（`TBT=step`）：連續完全相同的 ITL 合併成一次送達，TBT 樣本是送達間隔（每步一個）。deadline 家族裡，同一 chunk 的 token 都在 chunk 到達時才算到。
  - 舊算法（`TBT=token`，bench_serving 的分攤）放在格子裡的 `[token: x]`，只在兩者不同時列出。非 spec 臂兩種算法相同；v1（TPOT 平均）也不受影響。
- 「判定」欄：winner 欄確定（含 tie）記「已判出」，否則「判不出」。

## 結論

1. **v1 tight（原始計分）**：
   - (a)(b)：`mixed4096+EAGLE3` 勝，兩個節點一致。(a) hgpn075 對 PD＋E3 下界 +3.1%；(b) 對 mixed +18.5%。
   - (c) 8192 in：`pd_prio_go+EAGLE3_sync` 勝，@90% +7.2%、@99% +2.7%（對 mixed+E3，hgpn075）。hgpn008 沒有 PD＋E3 臂，由 mixed+E3 勝。
   - (d) Poisson：`mixed4096` 與 `mixed4096+EAGLE3` **打平**（7.66 對 7.61）；PD 兩臂明顯落後（4.68、5.81）。
2. **更嚴的家族（Sarathi m≤5、deadline、joint）在 Poisson (a)(b)(c) 幾乎全部無法判定**：
   - 網格是對著 v1 交叉點排的，所有臂在最低 rate 就已經不及格，例如 (a) 的 joint 在 mixed 11～18 req/s 達成率都是 0。
   - 少數能判的格子：
     - (b) hgpn008 deadline 5T @90%：mixed+E3 勝（+27.1%）。
     - (c) hgpn008 Sarathi P90 5T：mixed+E3 勝。
     - (b) hgpn008 Sarathi P99 10T：PD 比 mixed 高 +1.8%，小於一格解析度，不算。
   - 要判這些家族，需要另跑「rate 從 v1 交叉點的 0.2～0.6 倍」的低 rate 網格（未跑，需另行核准）。
3. **(d) Poisson，嚴格家族**：
   - `pd_prio_go` 在 3～4 req/s 是唯一 joint 及格的臂（joint 達成率 0.94／0.93；colocate 在最低的 6 req/s 都是 0），deadline 3T 也 ≥0.94。
   - colocate 在 6 以下沒有資料，所以勝負仍判不了，只能說 **PD 的 TBT 隔離在長短混合負載上有可見的效果**。
   - Sarathi P99 10T：PD ≥6，mixed <6（步間隔算法下 PD＋E3 <4；token 算法是 5.5）。
   - joint 那一格：**判不出：colocate 沒量 <6 req/s**（待 C1 低 rate 網格補）。
4. **gamma CV 4**：
   - (a)：v1 tight @90% `mixed4096` 勝（1.92 req/s，對 mixed+E3 +27.2%）；deadline 5T @90% 也是 mixed 勝（+4.4%）；PD 兩臂在 1 req/s 就不及 90%。
   - (a) Sarathi P99 10T：**pd_prio_go 勝**（≥4 req/s，mixed <1、mixed+E3 <1）。用舊的 token 分攤算法時 PD＋E3 也是 ≥4、mixed+E3 是 1.5；改用步間隔後兩個 spec 臂在 1 req/s 就不及格。
   - (d)：**所有家族、所有臂在 1 req/s 都不及 90%**，達成率對 rate 幾乎是平的：v1 mixed 0.65／0.59／0.62／0.60，PD 0.58／0.49／0.52／0.51。
     - 推論（未證）：k＝1/16 時 65% 的間隔小於平均的 1%，一個 request 平均落在約 6 個「幾乎同時到」的群裡（模擬）。所以排隊由群的大小決定，不太隨 rate 變；短 prompt 卡在 8192 的 prefill 後面就超過 7.5×TTFT_solo。
     - 這個情境下 goodput（rate 交叉點）沒有意義，應比較固定 rate 的達成率：v1 達成率 mixed 在 1～4 req/s 都比 PD 高 6～10 個百分點，mixed+E3 和 mixed 差不多；deadline 3T 達成率 EAGLE3 兩臂較高。
5. **整體**：
   - v1 tight 下 colocate＋EAGLE3 是預設最佳；PD＋E3 只在 (c) 長 prompt 勝，而且是保守下界。
   - PD 的優勢只出現在以 TBT 尾端為主的家族（joint、Sarathi m=10），以及 (d)、gamma 這種有長 prefill 干擾的情境；而且都受限於網格，只拿得到「不比較差」等級的證據。

## 855449 的 TIMEOUT（30:26）

- 超時的是 g0 的 `mixed4096`（(c) 負載）。四個 rate 點（2.75／3／3.25／3.5）都完成了：r3.5 的 1,000 個 request 全部完成，耗時 288 s。
- 撞到 30 分鐘時，job 正在跑結尾的 echo／清理，**沒有缺點**。其他三個 GPU 上的臂也都完整。

## 表格

### (a) Poisson, hgpn075

job ids: mixed4096 855448; mixed4096+EAGLE3 855448; pd_prio_go 855448; pd_prio_go+EAGLE3_sync 855448

| SLO family | mixed4096 | mixed4096+EAGLE3 | pd_prio_go | pd_prio_go+EAGLE3_sync | winner (margin vs runner-up) | 判定 |
|--|--:|--:|--:|--:|--|--|
| v1 tight @90% | 15.52 | 18.35 (+18.2%) | 13.02 (-16.1%) | 17.79 (+14.6%) | **mixed4096+EAGLE3** by +3.1% over pd_prio_go+EAGLE3_sync | 已判出 |
| v1 tight @99% | 15.05 | 17.77 (+18.1%) | <11 (<-26.9%) | <16 (n/a) | **mixed4096+EAGLE3** by >+11.1% over pd_prio_go+EAGLE3_sync | 已判出 |
| Sarathi P99 TBT<=2T_iter | <14 | <17 (n/a) | <11 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P90 TBT<=2T_iter (extra) | <14 | <17 (n/a) | <11 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P99 TBT<=3T_iter | <14 | <17 (n/a) | <11 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P90 TBT<=3T_iter (extra) | <14 | <17 (n/a) | <11 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P99 TBT<=5T_iter | <14 | <17 (n/a) | <11 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P90 TBT<=5T_iter (extra) | <14 | <17 (n/a) | 11.50 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P99 TBT<=10T_iter | <14 | <17 (n/a) | >=15 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P90 TBT<=10T_iter (extra) | 14.50 | <17 (n/a) [token: 17.50] | >=15 (>=+3.4%) | <16 (n/a) [token: >=20] | undetermined (bounds overlap / grid too high) | 判不出 |
| deadline TBT_slo=2T_iter @90% | <14 | <17 (n/a) | <11 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| deadline TBT_slo=2T_iter @99% | <14 | <17 (n/a) | <11 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| deadline TBT_slo=3T_iter @90% | <14 | <17 (n/a) | <11 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| deadline TBT_slo=3T_iter @99% | <14 | <17 (n/a) | <11 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| deadline TBT_slo=5T_iter @90% | <14 | <17 (n/a) | 12.50 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| deadline TBT_slo=5T_iter @99% | <14 | <17 (n/a) | 11.20 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| joint @90% | <14 | <17 (n/a) | <11 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| joint @99% | <14 | <17 (n/a) | <11 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |

attainment per offered rate (req/s), v1 tight / deadline k=3 / joint:

- mixed4096 (855448): r14: 1.00 / 0.01 / 0.00; r15: 1.00 / 0.00 / 0.00; r16: 0.81 / 0.00 / 0.00; r17: 0.76 / 0.00 / 0.00; r18: 0.39 / 0.00 / 0.00
- mixed4096+EAGLE3 (855448): r17: 1.00 / 0.14 / 0.00; r18: 0.99 / 0.04 / 0.00; r19: 0.74 / 0.02 / 0.00; r20: 0.60 / 0.01 / 0.00; r21: 0.22 / 0.00 / 0.00
- pd_prio_go (855448): r11: 0.98 / 0.10 / 0.00; r12: 0.96 / 0.03 / 0.00; r13: 0.90 / 0.02 / 0.00; r14: 0.86 / 0.01 / 0.00; r15: 0.75 / 0.01 / 0.00
- pd_prio_go+EAGLE3_sync (855448): r16: 0.97 / 0.29 / 0.00; r17: 0.94 / 0.12 / 0.00; r18: 0.89 / 0.08 / 0.00; r19: 0.91 / 0.07 / 0.00; r20: 0.80 / 0.02 / 0.00

### (b) Poisson, hgpn075

job ids: mixed4096 855448; mixed4096+EAGLE3 855448; pd_prio_go 855448; pd_prio_go+EAGLE3_sync 855448

| SLO family | mixed4096 | mixed4096+EAGLE3 | pd_prio_go | pd_prio_go+EAGLE3_sync | winner (margin vs runner-up) | 判定 |
|--|--:|--:|--:|--:|--|--|
| v1 tight @90% | 24.44 | 28.96 (+18.5%) | 20.58 (-15.8%) | 19.64 (-19.6%) | **mixed4096+EAGLE3** by +18.5% over mixed4096 | 已判出 |
| v1 tight @99% | 24.03 | 28.06 (+16.8%) | <18 (<-25.1%) | <16 (<-33.4%) | **mixed4096+EAGLE3** by +16.8% over mixed4096 | 已判出 |
| Sarathi P99 TBT<=2T_iter | <22 | <26 (n/a) | <18 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P90 TBT<=2T_iter (extra) | <22 | <26 (n/a) | <18 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P99 TBT<=3T_iter | <22 | <26 (n/a) | <18 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P90 TBT<=3T_iter (extra) | <22 | <26 (n/a) | <18 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P99 TBT<=5T_iter | <22 | <26 (n/a) | <18 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P90 TBT<=5T_iter (extra) | <22 | <26 (n/a) | 19.00 (n/a) | <16 (n/a) [token: 17.00] | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P99 TBT<=10T_iter | 25.00 | <26 (n/a) [token: 27.00] | >=26 (>=+4.0%) | 23.00 (-8.0%) [token: >=24] | **pd_prio_go** by >+0.0% over mixed4096+EAGLE3 | 已判出 |
| Sarathi P90 TBT<=10T_iter (extra) | >=30 | 27.00 (n/a) [token: >=34] | >=26 (n/a) | >=24 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| deadline TBT_slo=2T_iter @90% | <22 | <26 (n/a) | <18 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| deadline TBT_slo=2T_iter @99% | <22 | <26 (n/a) | <18 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| deadline TBT_slo=3T_iter @90% | <22 | <26 (n/a) | <18 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| deadline TBT_slo=3T_iter @99% | <22 | <26 (n/a) | <18 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| deadline TBT_slo=5T_iter @90% | 22.26 | <26 (n/a) | 20.31 (-8.8%) | 19.81 (-11.0%) [token: 19.95] | undetermined (bounds overlap / grid too high) | 判不出 |
| deadline TBT_slo=5T_iter @99% | 22.03 | <26 (n/a) | 19.33 (-12.3%) | 16.83 (-23.6%) [token: 16.91] | undetermined (bounds overlap / grid too high) | 判不出 |
| joint @90% | <22 | <26 (n/a) | <18 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| joint @99% | <22 | <26 (n/a) | <18 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |

attainment per offered rate (req/s), v1 tight / deadline k=3 / joint:

- mixed4096 (855448): r22: 1.00 / 0.00 / 0.00; r24: 1.00 / 0.00 / 0.00; r26: 0.56 / 0.00 / 0.00; r28: 0.39 / 0.00 / 0.00; r30: 0.29 / 0.00 / 0.00
- mixed4096+EAGLE3 (855448): r26: 1.00 / 0.11 / 0.00; r28: 1.00 / 0.09 / 0.00; r30: 0.80 / 0.07 / 0.00; r32: 0.71 / 0.06 / 0.00; r34: 0.33 / 0.03 / 0.00
- pd_prio_go (855448): r18: 0.98 / 0.01 / 0.00; r20: 0.93 / 0.00 / 0.00; r22: 0.82 / 0.00 / 0.00; r24: 0.74 / 0.00 / 0.00; r26: 0.52 / 0.00 / 0.00
- pd_prio_go+EAGLE3_sync (855448): r16: 0.99 / 0.41 / 0.00; r18: 0.95 / 0.23 / 0.00; r20: 0.89 / 0.15 / 0.00; r22: 0.80 / 0.10 / 0.00; r24: 0.67 / 0.05 / 0.00

### (c) Poisson, hgpn075

job ids: mixed4096 855449; mixed4096+EAGLE3 855449; pd_prio_go 855449; pd_prio_go+EAGLE3_sync 855449

| SLO family | mixed4096 | mixed4096+EAGLE3 | pd_prio_go | pd_prio_go+EAGLE3_sync | winner (margin vs runner-up) | 判定 |
|--|--:|--:|--:|--:|--|--|
| v1 tight @90% | 3.17 | 3.90 (+23.0%) | 3.39 (+6.9%) | 4.18 (+31.9%) | **pd_prio_go+EAGLE3_sync** by +7.2% over mixed4096+EAGLE3 | 已判出 |
| v1 tight @99% | 3.02 | 3.76 (+24.5%) | <3 (<-0.7%) | 3.86 (+27.8%) | **pd_prio_go+EAGLE3_sync** by +2.7% over mixed4096+EAGLE3 | 已判出 |
| Sarathi P99 TBT<=2T_iter | <2.75 | <3.5 (n/a) | <3 (n/a) | <3.75 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P90 TBT<=2T_iter (extra) | <2.75 | <3.5 (n/a) | <3 (n/a) | <3.75 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P99 TBT<=3T_iter | <2.75 | <3.5 (n/a) | <3 (n/a) | <3.75 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P90 TBT<=3T_iter (extra) | <2.75 | <3.5 (n/a) | <3 (n/a) | <3.75 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P99 TBT<=5T_iter | <2.75 | <3.5 (n/a) | <3 (n/a) | <3.75 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P90 TBT<=5T_iter (extra) | 2.88 | <3.5 (n/a) [token: 3.62] | <3 (n/a) | <3.75 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P99 TBT<=10T_iter | <2.75 | <3.5 (n/a) | 3.12 (>+13.5%) | <3.75 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P90 TBT<=10T_iter (extra) | 2.88 | <3.5 (n/a) [token: 3.62] | >=3.75 (>=+30.2%) | <3.75 (n/a) [token: 4.12] | **pd_prio_go** by >+0.0% over pd_prio_go+EAGLE3_sync | 已判出 |
| deadline TBT_slo=2T_iter @90% | <2.75 | <3.5 (n/a) | <3 (n/a) | <3.75 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| deadline TBT_slo=2T_iter @99% | <2.75 | <3.5 (n/a) | <3 (n/a) | <3.75 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| deadline TBT_slo=3T_iter @90% | <2.75 | <3.5 (n/a) | <3 (n/a) | <3.75 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| deadline TBT_slo=3T_iter @99% | <2.75 | <3.5 (n/a) | <3 (n/a) | <3.75 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| deadline TBT_slo=5T_iter @90% | 2.76 | <3.5 (n/a) | 3.07 (+11.2%) | <3.75 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| deadline TBT_slo=5T_iter @99% | <2.75 | <3.5 (n/a) | <3 (n/a) | <3.75 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| joint @90% | <2.75 | <3.5 (n/a) | <3 (n/a) | <3.75 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| joint @99% | <2.75 | <3.5 (n/a) | <3 (n/a) | <3.75 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |

attainment per offered rate (req/s), v1 tight / deadline k=3 / joint:

- mixed4096 (855449): r2.75: 1.00 / 0.64 / 0.00; r3: 1.00 / 0.33 / 0.00; r3.25: 0.85 / 0.27 / 0.00; r3.5: 0.91 / 0.18 / 0.00
- mixed4096+EAGLE3 (855449): r3.5: 1.00 / 0.72 / 0.00; r3.75: 0.99 / 0.49 / 0.00; r4: 0.84 / 0.44 / 0.00; r4.25: 0.93 / 0.35 / 0.00
- pd_prio_go (855449): r3: 0.98 / 0.64 / 0.00; r3.25: 0.98 / 0.31 / 0.00; r3.5: 0.84 / 0.27 / 0.00; r3.75: 0.92 / 0.19 / 0.00
- pd_prio_go+EAGLE3_sync (855449): r3.75: 1.00 / 0.65 / 0.00; r4: 0.98 / 0.41 / 0.00; r4.25: 0.87 / 0.40 / 0.00; r4.5: 0.94 / 0.30 / 0.00

### (a) Poisson, hgpn008 (replicate, 3 arms)

job ids: mixed4096 853997; mixed4096+EAGLE3 854010; pd_prio_go 853997+854092

| SLO family | mixed4096 | mixed4096+EAGLE3 | pd_prio_go | winner (margin vs runner-up) | 判定 |
|--|--:|--:|--:|--|--|
| v1 tight @90% | 16.21 | 19.48 (+20.2%) | 12.81 (-21.0%) | **mixed4096+EAGLE3** by +20.2% over mixed4096 | 已判出 |
| v1 tight @99% | 16.02 | 17.14 (+7.0%) | 10.00 (-37.6%) | **mixed4096+EAGLE3** by +7.0% over mixed4096 | 已判出 |
| Sarathi P99 TBT<=2T_iter | <16 | <16 (n/a) | <9 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P90 TBT<=2T_iter (extra) | <16 | <16 (n/a) | <9 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P99 TBT<=3T_iter | <16 | <16 (n/a) | <9 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P90 TBT<=3T_iter (extra) | <16 | <16 (n/a) | <9 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P99 TBT<=5T_iter | <16 | <16 (n/a) | <9 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P90 TBT<=5T_iter (extra) | <16 | <16 (n/a) | 11.50 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P99 TBT<=10T_iter | <16 | <16 (n/a) | >=15 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P90 TBT<=10T_iter (extra) | <16 | <16 (n/a) [token: 16.50] | >=15 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| deadline TBT_slo=2T_iter @90% | <16 | <16 (n/a) | <9 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| deadline TBT_slo=2T_iter @99% | <16 | <16 (n/a) | <9 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| deadline TBT_slo=3T_iter @90% | <16 | <16 (n/a) | <9 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| deadline TBT_slo=3T_iter @99% | <16 | <16 (n/a) | <9 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| deadline TBT_slo=5T_iter @90% | <16 | <16 (n/a) | 12.44 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| deadline TBT_slo=5T_iter @99% | <16 | <16 (n/a) | 11.17 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| joint @90% | <16 | <16 (n/a) | <9 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| joint @99% | <16 | <16 (n/a) | <9 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |

attainment per offered rate (req/s), v1 tight / deadline k=3 / joint:

- mixed4096 (853997): r16: 1.00 / 0.01 / 0.00; r17: 0.53 / 0.00 / 0.00; r18: 0.45 / 0.00 / 0.00; r19: 0.27 / 0.00 / 0.00; r20: 0.12 / 0.00 / 0.00
- mixed4096+EAGLE3 (854010): r16: 1.00 / 0.35 / 0.00; r17: 1.00 / 0.10 / 0.00; r18: 0.94 / 0.06 / 0.00; r19: 0.99 / 0.07 / 0.00; r20: 0.80 / 0.01 / 0.00
- pd_prio_go (853997+854092): r9: 1.00 / 0.57 / 0.00; r10: 0.99 / 0.17 / 0.00; r11: 0.98 / 0.09 / 0.00; r12: 0.97 / 0.04 / 0.00; r13: 0.88 / 0.02 / 0.00; r14: 0.85 / 0.01 / 0.00; r15: 0.73 / 0.01 / 0.00

### (b) Poisson, hgpn008 (replicate, 3 arms)

job ids: mixed4096 853997+854092; mixed4096+EAGLE3 854010; pd_prio_go 853997+854092

| SLO family | mixed4096 | mixed4096+EAGLE3 | pd_prio_go | winner (margin vs runner-up) | 判定 |
|--|--:|--:|--:|--|--|
| v1 tight @90% | 26.27 | 29.78 (+13.4%) | 20.90 (-20.4%) | **mixed4096+EAGLE3** by +13.4% over mixed4096 | 已判出 |
| v1 tight @99% | 22.08 | 29.05 (+31.6%) | 16.78 (-24.0%) | **mixed4096+EAGLE3** by +31.6% over mixed4096 | 已判出 |
| Sarathi P99 TBT<=2T_iter | <20 | <26 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P90 TBT<=2T_iter (extra) | <20 | <26 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P99 TBT<=3T_iter | <20 | <26 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P90 TBT<=3T_iter (extra) | <20 | <26 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P99 TBT<=5T_iter | <20 | <26 (n/a) | 17.00 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P90 TBT<=5T_iter (extra) | <20 | <26 (n/a) | 19.00 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P99 TBT<=10T_iter | 27.50 | <26 (<-5.5%) [token: 27.50] | >=28 (>=+1.8%) | tie (<2%): pd_prio_go +1.8% over mixed4096 | 已判出 |
| Sarathi P90 TBT<=10T_iter (extra) | 30.50 | 27.50 (-9.8%) [token: >=38] | >=28 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| deadline TBT_slo=2T_iter @90% | <20 | <26 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| deadline TBT_slo=2T_iter @99% | <20 | <26 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| deadline TBT_slo=3T_iter @90% | <20 | <26 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| deadline TBT_slo=3T_iter @99% | <20 | <26 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| deadline TBT_slo=5T_iter @90% | 20.77 | 26.37 (+27.0%) [token: 26.39] | 20.46 (-1.5%) | **mixed4096+EAGLE3** by +27.0% over mixed4096 | 已判出 |
| deadline TBT_slo=5T_iter @99% | 20.08 | <26 (n/a) | 20.04 (-0.2%) | undetermined (bounds overlap / grid too high) | 判不出 |
| joint @90% | <20 | <26 (n/a) | 16.20 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| joint @99% | <20 | <26 (n/a) | 16.02 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |

attainment per offered rate (req/s), v1 tight / deadline k=3 / joint:

- mixed4096 (853997+854092): r20: 1.00 / 0.01 / 0.00; r22: 0.99 / 0.00 / 0.00; r24: 0.92 / 0.00 / 0.00; r26: 0.95 / 0.00 / 0.00; r29: 0.34 / 0.00 / 0.00; r32: 0.34 / 0.00 / 0.00; r35: 0.26 / 0.00 / 0.00; r38: 0.26 / 0.00 / 0.00
- mixed4096+EAGLE3 (854010): r26: 1.00 / 0.11 / 0.00; r29: 1.00 / 0.09 / 0.00; r32: 0.62 / 0.06 / 0.00; r35: 0.42 / 0.06 / 0.00; r38: 0.28 / 0.01 / 0.00
- pd_prio_go (853997+854092): r16: 1.00 / 0.02 / 1.00; r18: 0.98 / 0.01 / 0.00; r20: 0.96 / 0.00 / 0.00; r22: 0.83 / 0.00 / 0.00; r24: 0.70 / 0.00 / 0.00; r26: 0.46 / 0.00 / 0.00; r28: 0.27 / 0.00 / 0.00

### (c) Poisson, hgpn008 (replicate, 3 arms)

job ids: mixed4096 853998; mixed4096+EAGLE3 854010; pd_prio_go 853998

| SLO family | mixed4096 | mixed4096+EAGLE3 | pd_prio_go | winner (margin vs runner-up) | 判定 |
|--|--:|--:|--:|--|--|
| v1 tight @90% | 3.25 | 4.04 (+24.3%) | 3.58 (+10.2%) | **mixed4096+EAGLE3** by +12.8% over pd_prio_go | 已判出 |
| v1 tight @99% | 3.02 | 3.57 (+18.2%) | <3 (<-0.7%) | **mixed4096+EAGLE3** by +18.2% over mixed4096 | 已判出 |
| Sarathi P99 TBT<=2T_iter | <3 | <3.5 (n/a) | <3 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P90 TBT<=2T_iter (extra) | <3 | <3.5 (n/a) | <3 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P99 TBT<=3T_iter | <3 | <3.5 (n/a) | <3 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P90 TBT<=3T_iter (extra) | <3 | <3.5 (n/a) | <3 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P99 TBT<=5T_iter | <3 | <3.5 (n/a) | <3 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P90 TBT<=5T_iter (extra) | <3 | <3.5 (n/a) [token: 3.75] | <3 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P99 TBT<=10T_iter | <3 | <3.5 (n/a) | 3.25 (>+8.3%) | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P90 TBT<=10T_iter (extra) | 3.25 | <3.5 (n/a) [token: 3.75] | 3.75 (+15.4%) | **pd_prio_go** by >+7.1% over mixed4096+EAGLE3 | 已判出 |
| deadline TBT_slo=2T_iter @90% | <3 | <3.5 (n/a) | <3 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| deadline TBT_slo=2T_iter @99% | <3 | <3.5 (n/a) | <3 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| deadline TBT_slo=3T_iter @90% | <3 | <3.5 (n/a) | <3 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| deadline TBT_slo=3T_iter @99% | <3 | <3.5 (n/a) | <3 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| deadline TBT_slo=5T_iter @90% | <3 | <3.5 (n/a) | 3.08 (>+2.7%) | undetermined (bounds overlap / grid too high) | 判不出 |
| deadline TBT_slo=5T_iter @99% | <3 | <3.5 (n/a) | <3 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| joint @90% | <3 | <3.5 (n/a) | <3 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| joint @99% | <3 | <3.5 (n/a) | <3 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |

attainment per offered rate (req/s), v1 tight / deadline k=3 / joint:

- mixed4096 (853998): r3: 1.00 / 0.47 / 0.00; r3.5: 0.80 / 0.10 / 0.00; r4: 0.45 / 0.02 / 0.00; r4.5: 0.17 / 0.00 / 0.00
- mixed4096+EAGLE3 (854010): r3.5: 1.00 / 0.69 / 0.00; r4: 0.93 / 0.30 / 0.00; r4.5: 0.48 / 0.14 / 0.00; r5: 0.12 / 0.02 / 0.00
- pd_prio_go (853998): r3: 0.98 / 0.66 / 0.00; r3.5: 0.96 / 0.20 / 0.00; r4: 0.61 / 0.06 / 0.00; r4.5: 0.36 / 0.03 / 0.00

### (d) Poisson, hgpn027

job ids: mixed4096 856513; mixed4096+EAGLE3 856513; pd_prio_go 856513; pd_prio_go+EAGLE3_sync 856513

| SLO family | mixed4096 | mixed4096+EAGLE3 | pd_prio_go | pd_prio_go+EAGLE3_sync | winner (margin vs runner-up) | 判定 |
|--|--:|--:|--:|--:|--|--|
| v1 tight @90% | 7.66 | 7.61 (-0.7%) | 4.68 (-38.9%) | 5.81 (-24.2%) | tie (<2%): mixed4096 +0.7% over mixed4096+EAGLE3 | 已判出 |
| v1 tight @99% | <6 | <6 (n/a) | <3 (n/a) | <4 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P99 TBT<=2T_iter | <6 | <6 (n/a) | <3 (n/a) | <4 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P90 TBT<=2T_iter (extra) | <6 | <6 (n/a) | <3 (n/a) | <4 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P99 TBT<=3T_iter | <6 | <6 (n/a) | <3 (n/a) | <4 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P90 TBT<=3T_iter (extra) | <6 | <6 (n/a) [token: 7.50] | 4.50 (n/a) | <4 (n/a) [token: 4.50] | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P99 TBT<=5T_iter | <6 | <6 (n/a) | 4.50 (n/a) | <4 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P90 TBT<=5T_iter (extra) | 6.50 | 6.50 (+0.0%) [token: >=10] | >=6 (n/a) | 6.50 (+0.0%) [token: >=8] | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P99 TBT<=10T_iter | <6 | <6 (n/a) | >=6 (n/a) | <4 (n/a) [token: 5.50] | **pd_prio_go** by >+0.0% over mixed4096 | 已判出 |
| Sarathi P90 TBT<=10T_iter (extra) | >=10 | >=10 (n/a) | >=6 (n/a) | >=8 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| deadline TBT_slo=2T_iter @90% | <6 | <6 (n/a) | <3 (n/a) | <4 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| deadline TBT_slo=2T_iter @99% | <6 | <6 (n/a) | <3 (n/a) | <4 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| deadline TBT_slo=3T_iter @90% | <6 | <6 (n/a) | 4.19 (n/a) | 4.54 (n/a) [token: 4.57] | undetermined (bounds overlap / grid too high) | 判不出 |
| deadline TBT_slo=3T_iter @99% | <6 | <6 (n/a) | <3 (n/a) | <4 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| deadline TBT_slo=5T_iter @90% | 6.10 | 7.72 (+26.6%) [token: 7.76] | >=6 (n/a) | 7.85 (+28.7%) [token: 7.93] | undetermined (bounds overlap / grid too high) | 判不出 |
| deadline TBT_slo=5T_iter @99% | <6 | <6 (n/a) | 3.25 (n/a) | <4 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| joint @90% | <6 | <6 (n/a) | 4.04 (n/a) | <4 (n/a) | 判不出：colocate 沒量 <6 req/s | 判不出 |
| joint @99% | <6 | <6 (n/a) | <3 (n/a) | <4 (n/a) | 判不出：colocate 沒量 <6 req/s | 判不出 |

attainment per offered rate (req/s), v1 tight / deadline k=3 / joint:

- mixed4096 (856513): r6: 0.93 / 0.51 / 0.00; r7: 0.92 / 0.12 / 0.00; r8: 0.89 / 0.02 / 0.00; r9: 0.91 / 0.03 / 0.00; r10: 0.85 / 0.01 / 0.00
- mixed4096+EAGLE3 (856513): r6: 0.92 / 0.88 / 0.00; r7: 0.92 / 0.80 / 0.00; r8: 0.89 / 0.70 / 0.00; r9: 0.91 / 0.66 / 0.00; r10: 0.85 / 0.58 / 0.00
- pd_prio_go (856513): r3: 0.94 / 0.96 / 0.94; r4: 0.93 / 0.94 / 0.93; r5: 0.88 / 0.75 / 0.00; r6: 0.88 / 0.75 / 0.00
- pd_prio_go+EAGLE3_sync (856513): r4: 0.93 / 0.94 / 0.00; r5: 0.93 / 0.87 / 0.00; r6: 0.89 / 0.76 / 0.00; r7: 0.89 / 0.74 / 0.00; r8: 0.85 / 0.63 / 0.00

### (a) gamma CV4, hgpn072

job ids: mixed4096 856572; mixed4096+EAGLE3 856572; pd_prio_go 856576; pd_prio_go+EAGLE3_sync 856576

| SLO family | mixed4096 | mixed4096+EAGLE3 | pd_prio_go | pd_prio_go+EAGLE3_sync | winner (margin vs runner-up) | 判定 |
|--|--:|--:|--:|--:|--|--|
| v1 tight @90% | 1.92 | 1.51 (-21.4%) | <1 (<-47.9%) | <1 (<-47.9%) | **mixed4096** by +27.2% over mixed4096+EAGLE3 | 已判出 |
| v1 tight @99% | <1 | <1 (n/a) | <1 (n/a) | <1 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P99 TBT<=2T_iter | <1 | <1 (n/a) | <1 (n/a) | <1 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P90 TBT<=2T_iter (extra) | <1 | <1 (n/a) | <1 (n/a) | <1 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P99 TBT<=3T_iter | <1 | <1 (n/a) | <1 (n/a) | <1 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P90 TBT<=3T_iter (extra) | 1.50 | <1 (<-33.3%) [token: >=4] | 1.50 (+0.0%) | <1 (<-33.3%) [token: 2.50] | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P99 TBT<=5T_iter | <1 | <1 (n/a) | <1 (n/a) | <1 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P90 TBT<=5T_iter (extra) | >=4 | >=4 (n/a) | >=4 (n/a) | 3.50 (n/a) [token: >=4] | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P99 TBT<=10T_iter | <1 | <1 (n/a) [token: 1.50] | >=4 (n/a) | <1 (n/a) [token: >=4] | **pd_prio_go** by >+300.0% over mixed4096 | 已判出 |
| Sarathi P90 TBT<=10T_iter (extra) | >=4 | >=4 (n/a) | >=4 (n/a) | >=4 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| deadline TBT_slo=2T_iter @90% | <1 | <1 (n/a) | <1 (n/a) | <1 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| deadline TBT_slo=2T_iter @99% | <1 | <1 (n/a) | <1 (n/a) | <1 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| deadline TBT_slo=3T_iter @90% | <1 | <1 (n/a) | <1 (n/a) | <1 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| deadline TBT_slo=3T_iter @99% | <1 | <1 (n/a) | <1 (n/a) | <1 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| deadline TBT_slo=5T_iter @90% | 1.43 | 1.36 (-4.9%) [token: 1.37] | 1.02 (-28.7%) | 1.22 (-14.7%) [token: 1.26] | **mixed4096** by +5.1% over mixed4096+EAGLE3 | 已判出 |
| deadline TBT_slo=5T_iter @99% | <1 | <1 (n/a) | <1 (n/a) | <1 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| joint @90% | <1 | <1 (n/a) | <1 (n/a) | <1 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| joint @99% | <1 | <1 (n/a) | <1 (n/a) | <1 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |

attainment per offered rate (req/s), v1 tight / deadline k=3 / joint:

- mixed4096 (856572): r1: 0.96 / 0.82 / 0.00; r2: 0.90 / 0.63 / 0.00; r3: 0.84 / 0.47 / 0.00; r4: 0.82 / 0.52 / 0.00
- mixed4096+EAGLE3 (856572): r1: 0.94 / 0.83 / 0.00; r2: 0.86 / 0.70 / 0.00; r3: 0.81 / 0.56 / 0.00; r4: 0.80 / 0.59 / 0.00
- pd_prio_go (856576): r1: 0.79 / 0.76 / 0.00; r2: 0.64 / 0.60 / 0.00; r3: 0.54 / 0.47 / 0.00; r4: 0.59 / 0.52 / 0.00
- pd_prio_go+EAGLE3_sync (856576): r1: 0.90 / 0.81 / 0.00; r2: 0.80 / 0.66 / 0.00; r3: 0.71 / 0.53 / 0.00; r4: 0.74 / 0.57 / 0.00

### (d) gamma CV4, hgpn072

job ids: mixed4096 856654; mixed4096+EAGLE3 856654; pd_prio_go 856752; pd_prio_go+EAGLE3_sync 856752

| SLO family | mixed4096 | mixed4096+EAGLE3 | pd_prio_go | pd_prio_go+EAGLE3_sync | winner (margin vs runner-up) | 判定 |
|--|--:|--:|--:|--:|--|--|
| v1 tight @90% | <1 | <1 (n/a) | <1 (n/a) | <1 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| v1 tight @99% | <1 | <1 (n/a) | <1 (n/a) | <1 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P99 TBT<=2T_iter | <1 | <1 (n/a) | <1 (n/a) | <1 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P90 TBT<=2T_iter (extra) | <1 | <1 (n/a) | <1 (n/a) | <1 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P99 TBT<=3T_iter | <1 | <1 (n/a) | <1 (n/a) | <1 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P90 TBT<=3T_iter (extra) | <1 | <1 (n/a) [token: 2.50] | <1 (n/a) | <1 (n/a) [token: 1.50] | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P99 TBT<=5T_iter | <1 | <1 (n/a) | <1 (n/a) | <1 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P90 TBT<=5T_iter (extra) | >=4 | >=4 (n/a) | >=4 (n/a) | 2.50 (n/a) [token: >=4] | undetermined (bounds overlap / grid too high) | 判不出 |
| Sarathi P99 TBT<=10T_iter | <1 | <1 (n/a) | 1.50 (>+50.0%) | <1 (n/a) [token: 1.50] | **pd_prio_go** by >+50.0% over mixed4096 | 已判出 |
| Sarathi P90 TBT<=10T_iter (extra) | >=4 | >=4 (n/a) | >=4 (n/a) | >=4 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| deadline TBT_slo=2T_iter @90% | <1 | <1 (n/a) | <1 (n/a) | <1 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| deadline TBT_slo=2T_iter @99% | <1 | <1 (n/a) | <1 (n/a) | <1 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| deadline TBT_slo=3T_iter @90% | <1 | <1 (n/a) | <1 (n/a) | <1 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| deadline TBT_slo=3T_iter @99% | <1 | <1 (n/a) | <1 (n/a) | <1 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| deadline TBT_slo=5T_iter @90% | <1 | <1 (n/a) | <1 (n/a) | <1 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| deadline TBT_slo=5T_iter @99% | <1 | <1 (n/a) | <1 (n/a) | <1 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| joint @90% | <1 | <1 (n/a) | <1 (n/a) | <1 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |
| joint @99% | <1 | <1 (n/a) | <1 (n/a) | <1 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 |

attainment per offered rate (req/s), v1 tight / deadline k=3 / joint:

- mixed4096 (856654): r1: 0.65 / 0.51 / 0.00; r2: 0.59 / 0.37 / 0.00; r3: 0.62 / 0.28 / 0.00; r4: 0.60 / 0.29 / 0.00
- mixed4096+EAGLE3 (856654): r1: 0.64 / 0.57 / 0.00; r2: 0.58 / 0.46 / 0.00; r3: 0.61 / 0.43 / 0.00; r4: 0.57 / 0.41 / 0.00
- pd_prio_go (856752): r1: 0.58 / 0.51 / 0.00; r2: 0.49 / 0.38 / 0.00; r3: 0.52 / 0.30 / 0.00; r4: 0.51 / 0.30 / 0.00
- pd_prio_go+EAGLE3_sync (856752): r1: 0.59 / 0.51 / 0.00; r2: 0.53 / 0.42 / 0.00; r3: 0.55 / 0.39 / 0.00; r4: 0.52 / 0.37 / 0.00
