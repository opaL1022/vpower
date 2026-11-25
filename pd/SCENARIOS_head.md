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
