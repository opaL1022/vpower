# 單卡 ladder campaign 結果（2026-12-09 起；登記見 `pd/LADDER_PREREG.md`）

- 每個 job：job id、臂→卡、節點、時長、SU（sacct billing×h×5）、錨點判定、主要數字。
- 計分：`score_multi.py`，`TBT=step`，ref 固定為 972794（(a)(c)）／974967（(b)(d)）的 mixed solo。括號內是同 job B0 solo 當 ref 的值。
- % 一律寫明公式與基準 run；n＝3 之後報中位數（min–max）。

## job 紀錄

| job | 內容 | 節點 | 時長 | SU | 錨點／判定 |
|--|--|--|--|--|--|
| 997067 | rep1 (b)：g0 B0、g1 B0+S、g2 L1、g3 M2048、g4 L3（≡L2）、g5 L3+S、g6 L4、g7 GC40 | hgpn033 | 24:54 | 166（billing 80） | (b) 無預登錨點；L3 chunk 決策 0／4,463；trace hash 10／10 一致；rc 全 0；g6 Traceback 1 筆是 SIGTERM 後 uvicorn 關機，非失敗 |
| 996989 | rep1 (c)：g0 B0、g1 B0+S、g2 L1、g3 M2048、g4 L3（≡L2）、g5 L3+S、g6 L4、g7 GC40 | hgpn032 | 30:18 | 202（billing 80） | 錨點過：L3 3.53 ∈ [3.30, 3.70]；L3 chunk 決策 0／1,911；trace hash 8／8 一致；rc 全 0、Traceback 0 |
| 996956 | rep1 (a)：g0 B0、g1 B0+S、g2 L1、g3 M2048、g4 L3（≡L2）、g5 L3+S、g6 L4、g7 GC40 | hgpn032 | 32:14 | 215（billing 80） | 錨點全過：B0 15.85、L3 12.93、L4 15.33；L3 chunk 決策 0／5,136；trace hash 12／12 一致 |
| 996959 | re-smoke（2 卡，(a)）：g0 L4+S（pyhook55）r8／14／16、g1 L4+S 固定 Y1 r14 | hgpn005 | 14:38 | 24（billing 20） | **通過** → A2：rep2、rep3 跑 L4+S |
| 996936 | smoke（3 卡，(a) r8／14／16）：g0 L1、g1 L4+S（M2b）、g2 L4+S 固定 Y1 | hgpn017 | 14:02 | 35（billing 30） | **L1 過；L4+S 不過 → 停** |

## 附註：jsrv46 誤蓋事件的核對（12-09）

- 結論：**沒有遺失**【推論，證據強】。
- 沒有凍結副本：opsec-submit 只複製外層 job 腳本，不複製它呼叫的 jsrv46。所以沒有逐位元的對照物。
- 用過 jsrv46 的 job：977128、977167、977414、977535、977605，都在 12-06 09:32–12:00。
  - git HEAD 最後一次改 jsrv46 是 5761890b（12-06 11:02）。
  - 977414（11:02:21）是同一分鐘送出的，977535、977605 在這之後。
- jsrv47（nano4 上 12-06 12:41 建立，最後一個 jsrv46 job 之後）是從 jsrv46 複製出來的。
  - 它和 HEAD 的 jsrv46 比，只差 jsrv47 自己標註的三處（`_pn`、`_fuse` 與 SRV_XARGS 的接法）。
  - 所以當時遠端的 jsrv46 內容＝HEAD。之後沒有任何 job 再用 jsrv46。
- 遠端已用 HEAD 版還原（md5 7f76c28759882e50ce00ce76f6fbf730）。

## smoke 996936（12-09 07:08–07:23，hgpn017）【已證，`results/lad/smoke_996936/`】

- 計分：固定 ref 972794，TBT=step；n＝1，只有 3 個 rate 點，數字只當方向。

| 臂 | v1 @90／@99 | deadline k=3 @90／@99 | r14 TTFT P50／P99 | r14 TBT P50／P99 | accept len r8／r14／r16 |
|--|--|--|--|--|--|
| L1（eager PD） | 10.00／8.00 | <8／<8 | 218／491 ms | 16.9／26.3 ms | — |
| L4+S（M2b） | 14.02／8.61 | 9.95／8.16 | 171／353 ms | 17.6／28.5 ms | 2.51／2.52／2.50 |
| L4+S 固定 Y1 | 13.50／8.55 | 9.79／8.16 | 172／363 ms | 17.9／28.9 ms | 2.52／2.52／2.47 |

**L1：通過**
- server log：0 個 Traceback、0 個 Errno 98。
- 0 行 `[vp_pgraph]`，表示確實是 eager prefill。
- `decoupled loop WITH decode-side overlap` 有出現。
- bench rc 全為 0，重用計數 0。
- lp 探針 8／8 逐位元相同（對 975988 g0 mixed4096）。
- solo 的 TTFT p50 是 91 ms（graph 版 pdgo 約 36–46 ms）。
- pk 檔裡的 Traceback 來自 bench 後的比較小工具 `x3_srv_cmp.py`：它讀到 `lp.json` 這個 list 時出錯。975988 的每個 pk 檔都有同一行。這不是 server 的錯誤。

**L4+S：不通過（BWA 在 EAGLE3 下沒有啟動）**
- 通過的部分：
  - lp 探針 8／8 逐位元相同；
  - accept length 2.47–2.52，在登記的 2.40–2.70 內；
  - 沒有 Traceback。
- 不通過的部分：
  - 控制器從沒啟動。g1、g2 都沒有 `pacing at … controller M2b` 這行，沒有 `windows …`／`per-length SLO`／`evidence cleared` 的 log，也沒有 `bwa.jsonl`。
  - g2 固定 Y1 的 `decode yields 0`。
  - 對照：975988 g2（無 spec 的 M2b）以上這些都有。
- 機制：
  - pyhook45 的控制器由 `_start()` 啟動，而 `_start()` 只掛在 `TpModelWorker.forward_batch_split_prefill`（`src/pyhook45/sitecustomize.py:416-421`）。
  - EAGLE3 的 PD prefill 走 spec worker 的路徑（pyhook27 起），這個掛點從沒被呼叫【已證：控制器沒有出現；推論：路徑本身沒有逐行追】。
  - 所以 L4+S 實際上就是 L3+S。v1 14.02 和 FINAL v3 的 PD+E3（14.17）相同，固定 Y1 也一樣（13.50），可以佐證。
- 這不是要重推常數，而是 BWA 的 hook 還沒接到 EAGLE 路徑上。要讓 L4+S 成立，需要改碼：把啟動與 prefill 的 rung stream／計時掛到 spec prefill 路徑，decode 計時掛到 EAGLE 的 verify／draft runner。改完要重新 smoke。
- 依停止規則，rep1 沒有送出，等協調者決定。

## re-smoke 996959（pyhook55，12-09 08:0x–08:2x，hgpn005）【已證，`results/lad/sm2_996959/`】

| 條件 | g0 L4+S（M2b） | g1 L4+S 固定 Y1 |
|--|--|--|
| 控制器那一行 | `controller M2b (k 2.0, …) origin 3, fixed None` | 同一行，`fixed Y1` |
| window／決策 log | `windows 6000, observed 6000`；`X2: accepts 1, population 166`；`evidence cleared at the SLO load: 130` | `per-length SLO` 等都有 |
| bwa.jsonl | 8,179 窗，contended 3,974，rung 分布 pmoe 5,764／Y4 1,175／Y2 666／Y1 574（有移動） | 2,540 窗，全在 Y1 |
| decode yield 數 | 662 | **185（>0）** |
| lp 探針 | 8／8 逐位元相同 | 8／8 |
| accept length | 2.51／2.52／2.51 | 2.53 |
| Traceback／Errno 98 | 0／0 | 0／0 |

- g0 的 v1 @90 是 ≥16（網格頂在 16），@99 是 8.92；deadline k=3 是 10.27／8.21。
  - 對照：smoke 996936 裡 BWA 沒啟動的 L4+S 是 14.02／8.61。只有 3 個 rate 點、n＝1，只當方向看。
- 判定：**通過**。依 A2，L4+S 在 rep2、rep3 用 pyhook55；rep1 的 L4+S 放在 X1 補跑。

## rep1 (a) 996956（07:25–07:58，hgpn032，8 臂同節點）【已證，`results/lad/a1_996956/check.txt`】

- ref 固定為 972794。括號是同 job B0 solo 當 ref。TBT=step。報告 rate＝11。

| 標籤 | v1 @90 | v1 @99 | dl k=3 @90 | dl k=3 @99 | r11 TTFT P50／P99 ms | r11 TBT P50／P99 ms |
|--|--:|--:|--:|--:|--|--|
| B0 | 15.85 | 15.08 | 7.09 | 5.21 | 59／134 | 10.4／51.0 |
| B0+S | ≥20 | 18.49 | 12.09 | 8.60 | 64／147 | 11.5／53.2 |
| L1 | 12.21 | 8.58 | 7.31 | 5.23 | 160／322 | 12.6／20.7 |
| L2≡L3 | 12.93 | 10.50 | 8.28 | 6.80 | 114／279 | 11.0／20.7 |
| L3+S | 14.51 | 10.31 | 12.08 | 8.61 | 120／287 | 11.9／23.8 |
| L4 | 15.33 | 11.50 | 8.27 | 6.50 | 107／272 | 11.0／22.0 |
| M2048（架構） | 15.38 | 15.03 | 6.96 | 5.20 | 77／152 | 10.5／32.0 |
| GC40（架構） | 14.36 | 12.22 | 5.21 | 3.00 | 99／237 | 13.2／26.9 |

- 錨點全過（界線見 PREREG §5）。L3 的 chunk 決策數是 0，所以 L2≡L3 成立。12 個 rate 點的 trace hash 在 8 臂間都一致。
- **注意：B0+S 的 v1 @90 是 ≥20，超出網格**。FINAL v3 是 18.47，這次在 20 仍及格。
  - 網格是事先登記的，rep 之間要一樣，所以不在 rep2、rep3 中途改。
  - 表上照實報「≥20」。這是下界，不是交叉點。
- 各階 % 待 n＝3 之後再算。

## rep1 (c) 996989（12-09 08:02–08:32，hgpn032，8 臂同節點）【已證，`results/lad/c1_996989/check.txt`】

- 公式：v1@90／@99 = 合格率 ≥90%／99% 的最高 rate（req/s，格點間線性內插）；pinned ref 972794 g4 solo，括號為同 job B0 solo。報告 rate r3。
- v1@90／@99（req/s）：B0 3.15／3.02；B0+S 4.05／3.55；L1 3.54／3.00；M2048 3.13／3.01；L3 3.53／3.00；L3+S 3.80／3.33；L4 3.34／2.58；GC40 3.64／3.06。
- deadline k=3 @90／@99：B0 1.91／1.23；B0+S 2.35／1.77；L1 2.06／1.78；L3 2.05／1.78；L3+S 2.94／1.87；L4 2.04／1.78；GC40 1.93／1.28；M2048 1.88／1.19。
- r3：TTFT P50／P99（ms）B0 220／545、L3 323／1129、L3+S 255／883、L4 329／1156；TBT P99 B0 80.2、L3 30.4、L4 31.5。accept len B0+S 2.34、L3+S 2.18。
- 觀察（n=1，不下結論）：L4 的 v1@99 2.58 低於 L3 3.00，方向和 M2b v2 在 (c) 的已知弱點一致（§4.0⁗ (c) −6%）；等 rep2／3。
- **格點上限檢查（A3 規則）**：(c) 格點頂 5 req/s，各臂 v1@90 最高 4.05（B0+S）→ **未撞上限，(c) 不延伸**。
- 監看事故：舊 Monitor（30 分到期、事件式）沒有回報 job 結束，996989 08:32 結束後閒置到 b1 投遞。已改為 sacct 終態輪詢（ssh 失敗＝未知、重試），見 job 997067 起。

## 評分補充（12-09，協調者要求；只重算、不加 job）

- `ladder_score.py` 加上 joint @90／@99 與 Sarathi m=5（p90／p99 TBT ≤5·T_iter、排隊中位數 <2 s；REPORT §0 用的是 p99 版），同一份 raw、TBT=step。rep1 (a)(c) 的 check.txt 已重產。
- rep1 (a)：joint @90／@99：L1 8.29／8.02、L3 8.30／8.03、L4 8.30／8.03、L3+S 5.30／5.03、GC40 2.75／2.52、B0／B0+S／M2048 1.15／1.02。Sarathi p99≤5：L1／L3／L4 9.50、L3+S 6.50、GC40 3.75、B0／B0+S／M2048 1.75。
- rep1 (c)：joint @90／@99：L1／L3／L4／GC40 1.07／1.01、B0 0.55／0.51、B0+S／M2048／L3+S <0.5。Sarathi p99≤5：L1／L3／L4／GC40 1.38、B0 0.75、其他 <0.5。deadline k=3 @90／@99：B0 1.91／1.23、B0+S 2.35／1.77、L1 2.06／1.78、L3 2.05／1.78、L3+S 2.94／1.87、L4 2.04／1.78、GC40 1.93／1.28、M2048 1.88／1.19。

### 差異核對：FINAL v3 (a) deadline k=3 @90「PD+E3 +17%」對 rep1 的平手【已證，`results/lad/rescore_883011/score.txt`】

- 用 `ladder_score.py`＋pinned ref 972794 重算 883011：括號（同 job ref）完全重現 SCENARIOS 的數字（B0+S 9.11、PD+E3 10.61、v1@90 18.47）→ **不是評分器或 ref 的差別**。
- 原因是**格點**：883011 的 B0+S 格點是 1／2.5／5／8／17–21，PD+E3 是 1／2.5／5／8／14／16／18／20／22；k=3 的 90% 交叉點落在 8 和 17（或 14）之間的空洞，線性內插壓低了數字。
  - 共同 rate 上逐點達成率兩邊幾乎一樣：B0+S r18 0.05 對 0.06；PD+E3 r14 0.77 對 0.79、r16 0.43 對 0.44、r18 0.20 對 0.19。
  - rep1 的密格點（11–20）在交叉處有點：B0+S r11 0.95、r12 0.92 → 12.09；L3+S r11 0.95、r12 0.91 → 12.08。
- **結論**：(a) k=3 @90 兩臂實際上平手（約 12.1）；FINAL v3 的 +17% 是內插假象（B0+S 被低估得比 PD+E3 多）。REPORT §0 該格需要修正（交由協調者決定）；FINAL v3 其他用稀疏格點判出的 deadline 數字可能有同樣問題。
- B0+S v1@90 18.47 → rep1 ≥20：883011 r19 0.79、r20 0.76；rep1 r18 1.00、r20 0.96。r20 在兩邊是不同 seed／slice 的 trace（格點位置不同），n=1，暫不判定；rep2／3 的 22／24 點會補上。

## rep1 (b) 997067（12-09 08:37–09:02，hgpn033，8 臂同節點）【已證，`results/lad/b1_997067/check.txt`】

- 公式同 (a)(c)；pinned ref 974967 g0 solo；括號為同 job B0 ref；報告 rate r16。
- v1@90／@99：B0 24.15／22.20；B0+S 28.84／28.05；L1 <2／<2；M2048 24.88／22.26；L3 20.30／16.83；L3+S 20.04／16.05；L4 22.24／16.94；GC40 16.41／16.04。
- deadline k=3 @90／@99：B0 9.85／9.08；B0+S 16.48／11.50；L1 5.08／2.32；M2048 9.85／9.08；L3 9.57／9.06；L3+S 15.83／10.11；L4 9.55／9.04；GC40 4.90／2.29。
- joint @90／@99：L3 14.20／14.02（同 job ref 16.30／16.03）；L4 14.20／14.02；B0、M2048、L3+S 9.50／9.05；B0+S 5.40／5.04；GC40 2.30／2.03；L1 <2。
- Sarathi p99 ≤5·T_iter：L1 17.50；L3、L4 15.00；B0、M2048、L3+S 11.50；B0+S 7.00；GC40 3.50。
- r16：TTFT P50／P99 B0 42／59、L1 160／221、L3 70／126、L4 71／126；TBT P99 B0 22.6、L3 17.7、L4 17.9；accept len B0+S 2.43、L3+S 2.41。飽和 out tok/s：B0+S 14,033、L3+S 14,237、B0 11,727、L4 10,924、GC40 9,030。
- **L1 v1 <2 的機制**：L1 沒有 prefill graph（那是 L2 的一階），(b) 512 token 的 eager prefill solo TTFT 87 ms（其他臂 19–29 ms），r2 時 TTFT P50 112 ms、r16 時 160 ms，貼著 v1 門檻 7.5×19 = 143 ms，所以從最低格點就過不了 90%。L3 的 v1 20.30 即「+prefill graph」的效果；L1 的 TBT 類（Sarathi p99 17.50）反而最好。
- B0+S v1@90 28.84，對 FINAL v3 (b) mixed+E3 29.98 為 −3.8%（n=1）。
- **格點上限檢查（A3 規則）**：(b) 頂 31，各臂 v1@90 最高 28.84（B0+S）、其他家族最高 20.50 → **未撞上限，(b) 不延伸**。
