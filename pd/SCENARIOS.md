# SCENARIOS：各臂在不同負載、到達過程、SLO 定義下的勝負（2026-11-30，FINAL v3 最終版，含附屬各節）

由 `src/pd/scenarios_table.py` 從 `results/a0/scen_*.md` 產生。後者由 `src/pd/scen_all.py` 呼叫 `src/pd/score_multi.py` 產生，情境定義在 `src/pd/scen_defs.py`。

**本頁以 FINAL 為主（見下一節），其次是 round D、round C**：
- round D（2026-11-26）：PD 臂改用「延後釋放」取代 fence2。
  - pd_prio_go 用 `_kL`；pd_prio_go+EAGLE3 用 `_kL_kJ`：延後釋放＋prefill 只等 schedule stream，不 sync、不開 coarse WAR。
  - 四臂同 job：mixed4096、mixed4096+EAGLE3、pd_prio_go、pd_prio_go+EAGLE3，網格與 round C 相同。
  - round C (a)～(d) 的兩個 PD 欄標為 superseded，保留不刪。gamma、ngram、overlap A/B、原生 PD 各節的 PD 臂仍是 fence2 版（未重跑），各節開頭有註記。
- 每個情境的主要臂都在同一個 job（同一個節點）。
- rate 網格同時含低段（約 v1 交叉點的 0.05～0.6 倍）與 v1 段，所以嚴格家族能判出勝負。
- 舊的幾輪（hgpn075、hgpn008、hgpn027、hgpn072）放在表格後半，當作先前證據。


> **joint 與 Sarathi 的門檻效應（讀表必看）**：這兩個家族是「整點」判定，該 rate 點全體 TBT 的 P99 一超過 m·T_iter，整點達成率就是 0。所以兩臂在門檻附近只差一點點，交叉點就可能差很多。例如 (c) 原生 PD＋MPS 與 pd_prio_go 的 1.76 對 1.07，重跑後變成 1.05 對 1.07；兩臂逐 request 的 P99 TBT 中位數只差約 1 ms。數值差距大，不代表分布差距大。

## FINAL v3（2026-11-29，最終版；pyhook41；(a) job 883011、(d) job 883051；(b)(c) 沿用 FINAL 的 866941／866942）

- 為什麼重跑：FINAL v2 有兩格因跨 job port 碰撞無效。這次 (a)(d) 各一個 4 卡 job，四臂同 job 同節點，設定與 FINAL v2 相同。
  - (a) 用 `jobs/jsrv40.job.sh`（port 由 job ID＋GPU 序號決定，用前檢查是否空著）。
  - (d) 第一次送 883017 時，g0 的 base port 被佔、往上跳到 g1 的 base，g1 綁不上（Errno 98），它的 bench 打到 g0 的 server，6.5 分鐘後取消。改用 `jobs/jsrv41.job.sh` 重跑：base 在 ephemeral 範圍以下、用 mkdir 鎖保留 port、bench 前確認自己的 server 活著且沒有 Errno 98。
  - 驗證：8 臂的 port 各不相同（(a) 40220～40235、(d) 11020～11035），server log 0 個 Errno 98。
- **重現性**：(a) mixed4096 15.49（v2 15.47）、pd_prio_go 12.88（v2 12.87）；(d) mixed4096 8.31（v2 8.31）。跨 job、跨節點差 <0.2%。
- **(d) v1 @99% 的 +300% 要打折看**：mixed4096 在 1～3 req/s 的 v1 達成率都約 0.99，剛好壓在 99% 門檻上，只有 1.0 過；PD 在 1～3 req/s 是 1.00、4 req/s 0.99。所以真正的差距是「PD 在 ≤4 req/s 穩穩過 99%，colocate 一直貼著門檻」，倍數本身是門檻效應。
- **最終總表**（`results/a0/final_summary.md`）：

| 負載 | 臂 | v1 @90% req/s | good tok/s | vs mixed4096 | v1 @99% req/s | vs mixed4096 |
|--|--|--:|--:|--:|--:|--:|
| (a) | mixed4096 | 15.49 | 3965 | 基準 | 15.05 | 基準 |
| (a) | mixed4096+EAGLE3 | 18.47 | 4728 | +19.2% | 18.02 | +19.7% |
| (a) | pd_prio_go | 12.88 | 3297 | -16.8% | 10.73 | -28.7% |
| (a) | pd_prio_go+EAGLE3 | 14.17 | 3628 | -8.5% | 8.67 | -42.4% |
| (b) | mixed4096 | 24.43 | 12508 | 基準 | 24.03 | 基準 |
| (b) | mixed4096+EAGLE3 | 29.98 | 15350 | +22.7% | 28.12 | +17.0% |
| (b) | pd_prio_go | 20.87 | 10685 | -14.6% | 16.86 | -29.8% |
| (b) | pd_prio_go+EAGLE3 | 19.95 | 10214 | -18.3% | 15.67 | -34.8% |
| (c) | mixed4096 | 3.34 | 855 | 基準 | 1.91 | 基準 |
| (c) | mixed4096+EAGLE3 | 4.07 | 1042 | +21.9% | 2.57 | +34.6% |
| (c) | pd_prio_go | 3.57 | 914 | +6.9% | 2.75 | +44.0% |
| (c) | pd_prio_go+EAGLE3 | 4.04 | 1034 | +21.0% | 2.75 | +44.0% |
| (d) | mixed4096 | 8.31 | 2127 | 基準 | 1.00 | 基準 |
| (d) | mixed4096+EAGLE3 | 8.24 | 2109 | -0.8% | 1.00 | +0.0% |
| (d) | pd_prio_go | 7.85 | 2010 | -5.5% | 4.17 | +317.0% |
| (d) | pd_prio_go+EAGLE3 | 7.69 | 1969 | -7.5% | 4.00 | +300.0% |

- **各家族勝者**（同 job 四臂）：

| SLO | (a) | (b) | (c) | (d) |
|--|--|--|--|--|
| v1 tight @90% | mixed4096+EAGLE3 by +19.2% over mixed4096 | mixed4096+EAGLE3 by +22.7% over mixed4096 | tie (<2%): mixed4096+EAGLE3 +0.7% over pd_prio_go+EAGLE3 | tie (<2%): mixed4096 +0.8% over mixed4096+EAGLE3 |
| v1 tight @99% | mixed4096+EAGLE3 by +19.7% over mixed4096 | mixed4096+EAGLE3 by +17.0% over mixed4096 | tie (<2%): pd_prio_go+EAGLE3 +0.0% over pd_prio_go | pd_prio_go by +4.2% over pd_prio_go+EAGLE3 |
| Sarathi P99 TBT<=3T_iter | pd_prio_go by +114.3% over mixed4096 | pd_prio_go by >+75.0% over mixed4096 | mixed4096 by >+50.0% over mixed4096+EAGLE3 | tie (<2%): pd_prio_go +0.0% over mixed4096 |
| Sarathi P99 TBT<=5T_iter | pd_prio_go by +46.2% over pd_prio_go+EAGLE3 | pd_prio_go by +39.1% over mixed4096 | pd_prio_go by +84.0% over mixed4096 | pd_prio_go by +40.0% over mixed4096 |
| Sarathi P99 TBT<=10T_iter | 判不出 | 判不出 | pd_prio_go by +24.0% over pd_prio_go+EAGLE3 | pd_prio_go by +20.7% over pd_prio_go+EAGLE3 |
| deadline TBT_slo=2T_iter @90% | pd_prio_go+EAGLE3 by +2.8% over mixed4096+EAGLE3 | mixed4096+EAGLE3 by +11.4% over pd_prio_go+EAGLE3 | pd_prio_go+EAGLE3 by +6.0% over mixed4096+EAGLE3 | pd_prio_go+EAGLE3 by +10.3% over mixed4096+EAGLE3 |
| deadline TBT_slo=3T_iter @90% | pd_prio_go+EAGLE3 by +16.5% over mixed4096+EAGLE3 | pd_prio_go+EAGLE3 by +4.9% over mixed4096+EAGLE3 | pd_prio_go+EAGLE3 by +14.4% over mixed4096+EAGLE3 | pd_prio_go+EAGLE3 by +26.2% over mixed4096+EAGLE3 |
| deadline TBT_slo=5T_iter @90% | pd_prio_go+EAGLE3 by +17.8% over pd_prio_go | tie (<2%): pd_prio_go+EAGLE3 +0.5% over mixed4096+EAGLE3 | pd_prio_go+EAGLE3 by +18.0% over pd_prio_go | pd_prio_go+EAGLE3 by +23.4% over mixed4096+EAGLE3 |
| joint @90% | pd_prio_go by +56.6% over pd_prio_go+EAGLE3 | pd_prio_go by +51.6% over mixed4096 | pd_prio_go by +94.5% over mixed4096 | pd_prio_go by +48.3% over mixed4096 |
| joint @99% | pd_prio_go by +59.6% over pd_prio_go+EAGLE3 | pd_prio_go by +55.1% over mixed4096 | pd_prio_go by +98.0% over mixed4096 | pd_prio_go by +198.0% over pd_prio_go+EAGLE3 |

- **切 chunk 的比例**：

- (a) pd_prio_go (job 883011): chunk-mode decisions 0/4331 (0.0%); server log: 0 of 4200 prefill launches contained a chunk, 0 pipelined middle chunks, reuse while the step was running = 0
- (a) pd_prio_go+EAGLE3 (job 883011): chunk-mode decisions 0/3065 (0.0%); server log: 0 of 3000 prefill launches contained a chunk, 0 pipelined middle chunks, reuse while the step was running = 0
- (b) pd_prio_go (job 866941): chunk-mode decisions 4016/4016 (100.0%); server log: 0 of 4000 prefill launches contained a chunk, 0 pipelined middle chunks, reuse while the step was running = 0
- (b) pd_prio_go+EAGLE3 (job 866941): chunk-mode decisions 4145/4145 (100.0%); server log: 0 of 4000 prefill launches contained a chunk, 0 pipelined middle chunks, reuse while the step was running = 0
- (c) pd_prio_go (job 866942): chunk-mode decisions 2/1696 (0.1%); server log: 0 of 1600 prefill launches contained a chunk, 0 pipelined middle chunks, reuse while the step was running = 0
- (c) pd_prio_go+EAGLE3 (job 866942): chunk-mode decisions 3/1625 (0.2%); server log: 0 of 1600 prefill launches contained a chunk, 0 pipelined middle chunks, reuse while the step was running = 0
- (d) pd_prio_go (job 883051): chunk-mode decisions 3872/4074 (95.0%); server log: 886 of 4000 prefill launches contained a chunk, 471 pipelined middle chunks, reuse while the step was running = 0
- (d) pd_prio_go+EAGLE3 (job 883051): chunk-mode decisions 3927/4114 (95.5%); server log: 868 of 4000 prefill launches contained a chunk, 485 pipelined middle chunks, reuse while the step was running = 0

> [!superseded] 下一節 FINAL v2 的 (a)(d) 列被本節取代；(b)(c) 列（沿用 FINAL）仍是最終值。

## FINAL v3 附屬各節（2026-11-30；gamma、ngram、overlap、原生 PD 全部改用最終 PD 版 pyhook41＋jsrv41）

- 舊的 round C／C2／C3／E 各節標為 superseded，保留作稽核。
- job：
  - gamma (a) 885336、gamma (d) 885315。
  - ngram (a)(b) 885416（885349 落在 hgpn009 健康檢查不過，已重送）、ngram (c) 885351。
  - overlap (c) 885371。
  - 原生 PD (a) 885393、原生 PD (c) 885394。885394 撞到時間上限，只缺 MPS50 臂的 2.25 與 3 req/s，由 1 卡的 885482 在另一節點補上。
  - hgpn009 有 HW power brake（reasons 0x88），已加入排除清單。
- 每節都是同 job 的各臂互比（原生 PD (c) 的 MPS50 臂例外，見上）。勝者欄的 % 是勝者對第二名。

| 節 | v1 @90% | joint @90% | Sarathi ≤5·T_iter | deadline k=3 |
|--|--|--|--|--|
| gamma (a) | mixed4096 2.56，PD 1.24（−52%） | PD 1.07，colocate <0.5 | PD 1.50，colocate <0.5 | PD 1.29，colocate <0.5 |
| gamma (d) | 全部 <0.25（判不出） | 判不出 | PD 0.75，colocate <0.25 | 判不出 |
| ngram (a) | chunk+ngram 15.17（對 chunk4096 +6.3%）；PD+ngram 12.04 | 判不出（沒有低段網格） | 判不出 | 判不出 |
| ngram (b) | PD+ngram 23.61（對 chunk4096 +5.8%）；chunk+ngram <20（網格太高） | 判不出 | 判不出 | 判不出 |
| ngram (c) | chunk+ngram 4.12（+34%）、PD+ngram 4.03（+31%），差 2% | 判不出 | 判不出 | PD+ngram 3.30 勝 |
| overlap (c) | 平手：有 overlap 3.49、沒有 3.45（+1.2%），都比 mixed 高約 4～5% | 判不出 | 判不出 | 判不出 |
| 原生 PD (a) | mixed 15.51；PD 12.76；原生 MPS50 8.08（−48%）、timeslice 6.32（−59%） | PD 8.30，勝原生 MPS50 8.04（+3%） | PD 9.50，勝 MPS50 9.00（+6%） | PD 8.29 勝 |
| 原生 PD (c) | PD 3.57（對 mixed +9.8%）；原生兩臂約 1.78（−45%） | **原生 MPS50 1.76，勝 PD 1.07** | **原生 MPS50 2.00，勝 PD 1.38** | PD 2.05 勝 |

- **gamma (d) 要看同 rate 的達標率**，因為四臂連 0.25 req/s 都沒到 90%（爆發到達時長 prompt 成群湧入）。v1 達標率：

| rate (req/s) | 0.25 | 0.5 | 1 | 2 |
|--|--:|--:|--:|--:|
| mixed4096 | 0.77 | 0.75 | 0.67 | 0.59 |
| mixed4096+EAGLE3 | 0.77 | 0.75 | 0.66 | 0.58 |
| pd_prio_go | 0.88 | 0.88 | 0.91 | 0.68 |
| pd_prio_go+EAGLE3 | 0.88 | 0.86 | 0.86 | 0.68 |

  - fence2 版（round C）的 PD 在每個 rate 都略輸 colocate（例如 0.25 req/s：0.78 對 0.81）。最終版每個 rate 都贏 9～24 個百分點：切 chunk＋短 prompt 優先在爆發時救回了短 prompt。
  - 低段每點只有 120 個 request，0.88 對 0.91 這種差距算雜訊。
- **gamma (a)** 與 round C 幾乎相同：最終版在 (a) 不切 chunk，只差延後釋放。
- **原生 PD (c) 的 joint／Sarathi：** 原生 PD＋MPS50 這次贏。但這是門檻附近的整點判定。
  - 11-26 的 re-check（J_c_joint）是 1.05 對 1.07，平手。
  - 改用逐 token 的 TBT 計法時，pd_prio_go 是 joint 1.88、Sarathi 2.38，反而勝過原生 PD＋MPS50 的 1.76／2.00。
  - 所以這兩格判為「門檻效應、勝負不穩定」，不當作原生 PD 的優勢。原生 PD 的 v1 在兩種負載都低 45～59%。
- **ngram：** 沒有低段網格，所以 TBT 家族都判不出，只當投機解碼的旁證。EAGLE3（FINAL v3 主表）在 (a)(b)(c) 都比 ngram 高。
- **overlap：** 在 (c) 是平手（+1.2%），與 round C 的 C3（−1.4%）一致。overlap 讓 TPOT 變低、TTFT 變高，兩者在 v1 上抵消（見 REPORT 第 4 節）。

## FINAL v2（2026-11-27，pyhook41；(a) job 869840、(d) job 869841；(b)(c) 沿用 FINAL 的 866941／866942）

- 為什麼 (b)(c) 沿用 pyhook40 的結果：
  - (c) 在 pyhook40 下沒有切 chunk。
  - (b) 在 pyhook40 下判成切 chunk 模式（每批上限 4,096），但沒有任何 request 被切；pd_prio_go 與 round D 只差 0.5%。
  - pyhook41 會把 (b) 改回每批 16,384，預期差異很小，**未重跑**。

- **PD 臂的最終預設**：pyhook41。
  - 最近 5 秒內同時出現過 ≤2048 與 >4096 token 的 prompt，且等待中的 prefill token < 32,768 時，才切 4,096 的 chunk 並開短 prompt 優先。
  - 中間 chunk 只有在 GPU 已做完、且沒有短 prompt 在等時才提早送。
  - 另外加上延後釋放與新等待方式。
- **兩格無效（已從表中移除，標在各節開頭）**：(a) 的 mixed4096＋EAGLE3、(d) 的 pd_prio_go。
  - 原因：兩個 job 落在同一節點，隨機選到同一個 port 31383。(a) 的 mixed4096＋EAGLE3 server 沒綁上，它的 bench 流量打到 (d) 的 pd_prio_go server。
  - 已改成依 job 與 GPU 選 port，並檢查是否空著（`jobs/jsrv40.job.sh`）。這兩格還沒重跑。
  - (a) 的 mixed4096＋EAGLE3 可以參考 FINAL 866940 的 18.36（+18.5%）；colocate 臂不受 PD 改動影響，但那是不同 job。
- 正確性：
  - (a) logprob 與延後釋放版逐位元相同（smoke 869706）；PD 臂 solo 輸出與 colocate 臂相同。
  - 偵測器 0 重用。
  - (a) 的 PD 臂切 chunk 模式 0%；(d) 的 PD＋E3 95%（865／4000 批含 chunk）。
- **最終總表**（`results/a0/final_summary.md`）：

| 負載 | 臂 | v1 @90% req/s | good tok/s | vs mixed4096 | v1 @99% req/s | vs mixed4096 |
|--|--|--:|--:|--:|--:|--:|
| (a) | mixed4096 | 15.47 | 3960 | 基準 | 15.05 | 基準 |
| (a) | pd_prio_go | 12.87 | 3295 | -16.8% | 10.73 | -28.7% |
| (a) | pd_prio_go+EAGLE3 | 13.83 | 3540 | -10.6% | 8.58 | -43.0% |
| (b) | mixed4096 | 24.43 | 12508 | 基準 | 24.03 | 基準 |
| (b) | mixed4096+EAGLE3 | 29.98 | 15350 | +22.7% | 28.12 | +17.0% |
| (b) | pd_prio_go | 20.87 | 10685 | -14.6% | 16.86 | -29.8% |
| (b) | pd_prio_go+EAGLE3 | 19.95 | 10214 | -18.3% | 15.67 | -34.8% |
| (c) | mixed4096 | 3.34 | 855 | 基準 | 1.91 | 基準 |
| (c) | mixed4096+EAGLE3 | 4.07 | 1042 | +21.9% | 2.57 | +34.6% |
| (c) | pd_prio_go | 3.57 | 914 | +6.9% | 2.75 | +44.0% |
| (c) | pd_prio_go+EAGLE3 | 4.04 | 1034 | +21.0% | 2.75 | +44.0% |
| (d) | mixed4096 | 8.31 | 2127 | 基準 | 1.00 | 基準 |
| (d) | mixed4096+EAGLE3 | 7.94 | 2033 | -4.5% | 1.00 | +0.0% |
| (d) | pd_prio_go+EAGLE3 | 7.72 | 1976 | -7.1% | 3.60 | +260.0% |

- **各家族勝者**（同 job 有效臂）：

| SLO| (a) | (b) | (c) | (d) |
|--|--|--|--|--|
| v1 tight @90% | mixed4096 by +11.9% over pd_prio_go+EAGLE3 | mixed4096+EAGLE3 by +22.7% over mixed4096 | tie (<2%): mixed4096+EAGLE3 +0.7% over pd_prio_go+EAGLE3 | mixed4096 by +4.7% over mixed4096+EAGLE3 |
| v1 tight @99% | mixed4096 by +40.3% over pd_prio_go | mixed4096+EAGLE3 by +17.0% over mixed4096 | tie (<2%): pd_prio_go+EAGLE3 +0.0% over pd_prio_go | pd_prio_go+EAGLE3 by +260.0% over mixed4096 |
| Sarathi P99 TBT<=3T_iter | pd_prio_go by +114.3% over mixed4096 | pd_prio_go by >+75.0% over mixed4096 | mixed4096 by >+50.0% over mixed4096+EAGLE3 | mixed4096 by >+150.0% over mixed4096+EAGLE3 |
| Sarathi P99 TBT<=5T_iter | pd_prio_go by +46.2% over pd_prio_go+EAGLE3 | pd_prio_go by +39.1% over mixed4096 | pd_prio_go by +84.0% over mixed4096 | tie (<2%): mixed4096+EAGLE3 +0.0% over mixed4096 |
| Sarathi P99 TBT<=10T_iter | 判不出 | 判不出 | pd_prio_go by +24.0% over pd_prio_go+EAGLE3 | pd_prio_go+EAGLE3 by +150.0% over mixed4096 |
| deadline TBT_slo=2T_iter @90% | pd_prio_go+EAGLE3 by +173.1% over pd_prio_go | mixed4096+EAGLE3 by +11.4% over pd_prio_go+EAGLE3 | pd_prio_go+EAGLE3 by +6.0% over mixed4096+EAGLE3 | pd_prio_go+EAGLE3 by +9.7% over mixed4096+EAGLE3 |
| deadline TBT_slo=3T_iter @90% | pd_prio_go+EAGLE3 by +24.3% over pd_prio_go | pd_prio_go+EAGLE3 by +4.9% over mixed4096+EAGLE3 | pd_prio_go+EAGLE3 by +14.4% over mixed4096+EAGLE3 | pd_prio_go+EAGLE3 by +29.0% over mixed4096+EAGLE3 |
| deadline TBT_slo=5T_iter @90% | pd_prio_go+EAGLE3 by +15.0% over pd_prio_go | tie (<2%): pd_prio_go+EAGLE3 +0.5% over mixed4096+EAGLE3 | pd_prio_go+EAGLE3 by +18.0% over pd_prio_go | pd_prio_go+EAGLE3 by +22.9% over mixed4096+EAGLE3 |
| joint @90% | pd_prio_go by +56.6% over pd_prio_go+EAGLE3 | pd_prio_go by +51.6% over mixed4096 | pd_prio_go by +94.5% over mixed4096 | tie (<2%): mixed4096 +0.5% over mixed4096+EAGLE3 |
| joint @99% | pd_prio_go by +59.6% over pd_prio_go+EAGLE3 | pd_prio_go by +55.1% over mixed4096 | pd_prio_go by +98.0% over mixed4096 | tie (<2%): pd_prio_go+EAGLE3 +1.0% over mixed4096 |

- **切 chunk 的比例**：

- (a) pd_prio_go (job 869840): chunk-mode decisions 0/4332 (0.0%); server log: 0 of 4200 prefill launches contained a chunk, 0 pipelined middle chunks, reuse while the step was running = 0
- (a) pd_prio_go+EAGLE3 (job 869840): chunk-mode decisions 0/2968 (0.0%); server log: 0 of 2800 prefill launches contained a chunk, 0 pipelined middle chunks, reuse while the step was running = 0
- (b) pd_prio_go (job 866941): chunk-mode decisions 4016/4016 (100.0%); server log: 0 of 4000 prefill launches contained a chunk, 0 pipelined middle chunks, reuse while the step was running = 0
- (b) pd_prio_go+EAGLE3 (job 866941): chunk-mode decisions 4145/4145 (100.0%); server log: 0 of 4000 prefill launches contained a chunk, 0 pipelined middle chunks, reuse while the step was running = 0
- (c) pd_prio_go (job 866942): chunk-mode decisions 2/1696 (0.1%); server log: 0 of 1600 prefill launches contained a chunk, 0 pipelined middle chunks, reuse while the step was running = 0
- (c) pd_prio_go+EAGLE3 (job 866942): chunk-mode decisions 3/1625 (0.2%); server log: 0 of 1600 prefill launches contained a chunk, 0 pipelined middle chunks, reuse while the step was running = 0
- (d) pd_prio_go+EAGLE3 (job 869841): chunk-mode decisions 3920/4109 (95.4%); server log: 865 of 4000 prefill launches contained a chunk, 486 pipelined middle chunks, reuse while the step was running = 0

> [!superseded] 本節的 (a)(d) 列被上面的 FINAL v2 取代；(b)(c) 列仍是最終值。

## FINAL（2026-11-27，job 866940／866941／866942／866970；每個負載一個 4 卡 job，四臂同 job 同節點，每個 rate 用不重疊的 prompt 段）

- **PD 臂的最終預設**：pyhook40（最近 5 秒內有 ≤2048 token 的 prompt 到達、且等待中的 prefill token < 32,768 時，才切 4,096 的 chunk 並開短 prompt 優先；否則每批 16,384 合批），加上延後釋放、新等待方式（只等配置更新的 event）、中間 chunk 不等合併。
- **正確性**：
  - 四種負載的 PD 臂 solo 64 個輸出，都與同 job 的 mixed4096（或 mixed4096＋EAGLE3）完全相同；generate 檢查的 greedy 輸出四臂相同。
  - 偵測器：decode 步還在跑時重用 0 次。
  - 這輪沒有跑 logprob 探針；同版本的 smoke 866873 已驗過。
- **v1 tight 與 good tok/s**（good tok/s＝goodput × 每個 request 的輸出 token；`results/a0/final_summary.md`）：

| 負載 | 臂 | v1 @90% req/s | good tok/s | vs mixed4096 | v1 @99% req/s | vs mixed4096 |
|--|--|--:|--:|--:|--:|--:|
| (a) | mixed4096 | 15.49 | 3965 | 基準 | 15.05 | 基準 |
| (a) | mixed4096+EAGLE3 | 18.36 | 4700 | +18.5% | 18.01 | +19.7% |
| (a) | pd_prio_go | 12.08 | 3092 | -22.0% | 8.62 | -42.7% |
| (a) | pd_prio_go+EAGLE3 | 11.31 | 2895 | -27.0% | 8.33 | -44.7% |
| (b) | mixed4096 | 24.43 | 12508 | 基準 | 24.03 | 基準 |
| (b) | mixed4096+EAGLE3 | 29.98 | 15350 | +22.7% | 28.12 | +17.0% |
| (b) | pd_prio_go | 20.87 | 10685 | -14.6% | 16.86 | -29.8% |
| (b) | pd_prio_go+EAGLE3 | 19.95 | 10214 | -18.3% | 15.67 | -34.8% |
| (c) | mixed4096 | 3.34 | 855 | 基準 | 1.91 | 基準 |
| (c) | mixed4096+EAGLE3 | 4.07 | 1042 | +21.9% | 2.57 | +34.6% |
| (c) | pd_prio_go | 3.57 | 914 | +6.9% | 2.75 | +44.0% |
| (c) | pd_prio_go+EAGLE3 | 4.04 | 1034 | +21.0% | 2.75 | +44.0% |
| (d) | mixed4096 | 8.31 | 2127 | 基準 | 1.50 | 基準 |
| (d) | mixed4096+EAGLE3 | 8.18 | 2094 | -1.6% | 1.00 | -33.3% |
| (d) | pd_prio_go | 6.88 | 1761 | -17.2% | 1.29 | -14.0% |
| (d) | pd_prio_go+EAGLE3 | 6.50 | 1664 | -21.8% | 1.75 | +16.7% |

- **各家族勝者**（同 job 四臂）：

| SLO| (a) | (b) | (c) | (d) |
|--|--|--|--|--|
| v1 tight @90% | mixed4096+EAGLE3 by +18.5% over mixed4096 | mixed4096+EAGLE3 by +22.7% over mixed4096 | tie (<2%): mixed4096+EAGLE3 +0.7% over pd_prio_go+EAGLE3 | tie (<2%): mixed4096 +1.6% over mixed4096+EAGLE3 |
| v1 tight @99% | mixed4096+EAGLE3 by +19.7% over mixed4096 | mixed4096+EAGLE3 by +17.0% over mixed4096 | tie (<2%): pd_prio_go+EAGLE3 +0.0% over pd_prio_go | pd_prio_go+EAGLE3 by +16.7% over mixed4096 |
| Sarathi P99 TBT<=3T_iter | pd_prio_go by +114.3% over mixed4096 | pd_prio_go by >+75.0% over mixed4096 | mixed4096 by >+50.0% over mixed4096+EAGLE3 | tie (<2%): pd_prio_go +0.0% over mixed4096 |
| Sarathi P99 TBT<=5T_iter | pd_prio_go by +46.2% over pd_prio_go+EAGLE3 | pd_prio_go by +39.1% over mixed4096 | pd_prio_go by +84.0% over mixed4096 | pd_prio_go by +80.0% over mixed4096 |
| Sarathi P99 TBT<=10T_iter | 判不出 | 判不出 | pd_prio_go by +24.0% over pd_prio_go+EAGLE3 | pd_prio_go by +65.2% over pd_prio_go+EAGLE3 |
| deadline TBT_slo=2T_iter @90% | pd_prio_go+EAGLE3 by +2.4% over mixed4096+EAGLE3 | mixed4096+EAGLE3 by +11.4% over pd_prio_go+EAGLE3 | pd_prio_go+EAGLE3 by +6.0% over mixed4096+EAGLE3 | pd_prio_go+EAGLE3 by +5.6% over mixed4096+EAGLE3 |
| deadline TBT_slo=3T_iter @90% | pd_prio_go+EAGLE3 by +14.0% over mixed4096+EAGLE3 | pd_prio_go+EAGLE3 by +4.9% over mixed4096+EAGLE3 | pd_prio_go+EAGLE3 by +14.4% over mixed4096+EAGLE3 | pd_prio_go+EAGLE3 by +8.8% over mixed4096+EAGLE3 |
| deadline TBT_slo=5T_iter @90% | pd_prio_go+EAGLE3 by +2.4% over pd_prio_go | tie (<2%): pd_prio_go+EAGLE3 +0.5% over mixed4096+EAGLE3 | pd_prio_go+EAGLE3 by +18.0% over pd_prio_go | pd_prio_go+EAGLE3 by +14.9% over mixed4096+EAGLE3 |
| joint @90% | pd_prio_go by +56.6% over pd_prio_go+EAGLE3 | pd_prio_go by +51.6% over mixed4096 | pd_prio_go by +94.5% over mixed4096 | pd_prio_go by +94.7% over mixed4096 |
| joint @99% | pd_prio_go by +59.6% over pd_prio_go+EAGLE3 | pd_prio_go by +55.1% over mixed4096 | pd_prio_go by +98.0% over mixed4096 | mixed4096 by +16.3% over pd_prio_go |

- **PD 臂切 chunk 的比例**（adapt.csv：每個形成的 prefill batch 記一筆判斷；server log：實際含 chunk 的 batch）：

- (a) pd_prio_go (job 866940): chunk-mode decisions 4538/4547 (99.8%); server log: 0 of 4400 prefill launches contained a chunk, 0 pipelined middle chunks, reuse while the step was running = 0
- (a) pd_prio_go+EAGLE3 (job 866940): chunk-mode decisions 3070/3299 (93.1%); server log: 0 of 3200 prefill launches contained a chunk, 0 pipelined middle chunks, reuse while the step was running = 0
- (b) pd_prio_go (job 866941): chunk-mode decisions 4016/4016 (100.0%); server log: 0 of 4000 prefill launches contained a chunk, 0 pipelined middle chunks, reuse while the step was running = 0
- (b) pd_prio_go+EAGLE3 (job 866941): chunk-mode decisions 4145/4145 (100.0%); server log: 0 of 4000 prefill launches contained a chunk, 0 pipelined middle chunks, reuse while the step was running = 0
- (c) pd_prio_go (job 866942): chunk-mode decisions 2/1696 (0.1%); server log: 0 of 1600 prefill launches contained a chunk, 0 pipelined middle chunks, reuse while the step was running = 0
- (c) pd_prio_go+EAGLE3 (job 866942): chunk-mode decisions 3/1625 (0.2%); server log: 0 of 1600 prefill launches contained a chunk, 0 pipelined middle chunks, reuse while the step was running = 0
- (d) pd_prio_go (job 866970): chunk-mode decisions 4060/4075 (99.6%); server log: 893 of 4000 prefill launches contained a chunk, 719 pipelined middle chunks, reuse while the step was running = 0
- (d) pd_prio_go+EAGLE3 (job 866970): chunk-mode decisions 4078/4093 (99.6%); server log: 871 of 4000 prefill launches contained a chunk, 717 pipelined middle chunks, reuse while the step was running = 0

- **兩個不符預期的地方（已停下回報，未修）**：
  1. **(d) 的短 prompt 救回比 smoke 少**：pd_prio_go 6.5 req/s 不及格 58／486。smoke 866873 是 31，B 是 26；v1 @90% 6.88，B 是 7.69。
     - 推論：「中間 chunk 不等合併」讓下一塊在上一塊送出後立刻組批。短 prompt 還沒到，長 prompt 的下一塊就已排上 stream，短 prompt 不能插在兩塊之間，和短 prompt 優先互相衝突。
     - smoke 開了 PFLOG，worker 要等 GPU 做完才算完成，等於沒有管線化，所以那次沒有出現。
  2. **(a)(b) 幾乎每批都判成切 chunk 模式**（99.8%、100%）：(a) 的 prompt 約 2,045 token，(b) 是 512，都算「短」。雖然沒有任何 request 被切，每批上限卻從 16,384 降到 4,096。
     - (a) pd_prio_go 12.08，round D 是 12.70（−4.9%；mixed 兩輪 15.49／15.48）；(b) 20.87 對 20.97，沒有差別。
     - 推論：「長短混合」應該同時要求最近也有長 prompt（例如 >4,096），而不是只看短 prompt。
- 這輪約 344 SU，含被取消的 3 個 job，各約 1 分鐘。

## 設定

- 模型 Qwen3-30B-A3B-Instruct-2507-FP8，H200 單卡，SGLang 0.5.19；所有 PD 臂開 dense graph buckets（_kE）。
- 真實文本，每個 rate 點用互不重疊的 prompt 段（TEXTPOOL，slice k0～k11）。
- 負載：
  - (a) in 2048／out 256；(b) in 512／out 512；(c) in 8192／out 256；
  - (d) 80% 512＋20% 8192 token，out 256。
- 到達過程：Poisson；gamma CV 4（shape 1/16，client 端 `src/clienthook`）。
- 臂：
  - `mixed4096`（基準）、`mixed4096+EAGLE3`；
  - `pd_prio_go`（round C 起帶 fence2 `_kH`，見 MEASURE「PD＋EAGLE3 不開每步 sync 的競態」）；
  - `pd_prio_go+EAGLE3`：round C 是**不開每步 sync 的修好版**（`_kH_kK`）；舊輪的 `pd_prio_go+EAGLE3_sync` 是每步 sync 的保守下界；
  - `muxwise_pub`：SGLang pdmux 原樣＋MuxWise 分區，`_v3`，256 版門檻；
  - native SGLang PD 臂：見下方「E」。
- 門檻：同一 job 的 `mixed4096` solo（ngram 情境用 `chunk4096` solo）。TTFT_solo 依輸入長度內插，T_iter＝solo TPOT 中位數。
- request 數：
  - 低段每點 150～300 個，v1 段 400～1,000 個，gamma 200～350 個（見各 job 的 pack 檔）。
  - 同一 job 內各臂的 request 數相同，所以比較公平。
  - 但 request 少時排隊來不及累積，達成率偏高，**不同 request 數的輪次之間不能直接比絕對值**。例如 round C (c) 的 v1 @90%，所有臂的格點都還不夠高。

## SLO 家族

- **v1 tight**：TTFT ≤ 7.5×TTFT_solo 且 TPOT ≤ 7.5×T_iter；goodput＝達成率 ≥90%／99% 的最大 rate（線性內插）。
- **Sarathi m**：全體 TBT 樣本的 P99（另附 P90）≤ m·T_iter（m＝2、3、5、10），且 queueing 中位數 median(TTFT−TTFT_solo) < 2 s。
  - 值是通過的最大 rate，取「最後通過點」與「第一個失敗點」的中點，解析度是半個網格間距。
- **deadline（ConfluxServe 式）**：第 i 個 token 的截止時間是 7.5×TTFT_solo＋(i−1)·k·T_iter（k＝2、3、5）；一個 request 要有 ≥95% 的 token 準時才算數。
- **joint**：TTFT tight，且該 rate 點全體 P99 TBT ≤ 5·T_iter。
- **TBT 以步間隔為主**（`TBT=step`）：bench_serving 把多 token 的 SSE chunk 平均攤到每個 token，spec 臂因此低估停頓。
  - 這裡把同一 chunk 合回一次送達。舊算法的值附在格子裡 `[token: x]`，只在兩者不同時列出。

## 表格記號

- `<x`：網格最低點 x 已經不及格。`>=x`：網格最高點仍及格。括號是相對同 job 第一欄（基準臂）的百分比。
- **winner** 只在同一 job 的臂裡判。勝者必須確定高於其他所有臂（含界）才算；margin 是對次佳臂。差距 < 2% 記 tie（同節點散布約 1～2%）。
- **判定**：winner 確定（含 tie）記「已判出」，否則記「判不出」。
- **jobs** 欄是該列所有格子的 job ID：主要臂的 job／MuxWise 的 job。
- **MuxWise 欄**：MuxWise 跑在另一個 job，裡面附一個同 job 的 `mixed4096 (control)`，括號是相對那個 control 的百分比。
  - 兩個 job 的 mixed4096 在 (a)(b)(d) 相差 ≤0.3%（例如 (a) 15.51／15.51、(d) 8.12／8.14），可以拿來當節點換算的依據。
  - MuxWise 不參與 winner 判定。

## joint／Sarathi 的門檻效應（(c) 原生 PD＋MPS 對 pd_prio_go 的拆解，0 SU；MEASURE 同名節）

- joint 與 Sarathi 是**整點**判定：該 rate 點全體 TBT 的 P99 > 5·T_iter，整點達成率就是 0。
- (c) 1.75 req/s 時兩臂都貼著這條線：
  - 原生 PD＋MPS 的整點 P99 TBT 是 4.9×T_iter，剛好過；pd_prio_go 是 5.4×，剛好超（858281、858208，同節點）。
  - 所以 joint 交叉點是 1.76 對 1.07，Sarathi P99 ≤5·T_iter 是 2.00 對 1.38。
- **逐 request 的 P99 TBT 中位數兩臂差不多**：17.2 對 18.0 ms。
  - pd_prio_go 的 TTFT 還比較好（p90 334 對 899 ms），沒有任何 request 因 TTFT 不及格。
- 真正的差別是長停頓的多寡：>5·T_iter 的樣本 pd_prio_go 1.68%、MPS 0.93%。
  - pd_prio_go 的長停頓有 44% 落在別的 request 做 prefill 的時段，基準是 26%；MPS 沒有這種集中。
- **讀這兩個家族的勝負時要注意**：數值差距大不代表分布差距大。接近門檻的格子，差一點點就會整點翻轉。
- **重跑確認（job 860346，同 job 同節點，(c) 低網格）**：
  - 這次 1.75 req/s 時三個 PD 型臂都剛好超過門檻：原生 PD＋MPS 5.0×（18.8 ms，正好落在線上）、pd_prio_go（延後釋放）5.3×、pd_spread40_go（延後釋放）5.3×。
  - joint @90% 變成**打平**：pd_spread40_go 1.07、pd_prio_go 1.07、MPS 1.05；mixed4096 只有 0.55。
  - 所以上一輪 MPS 的 1.76 是門檻翻轉，不是穩定的勝出。
  - Sarathi P99 ≤3·T_iter：MPS 勝（1.38 對 mixed 0.75，pd_prio_go <0.5）；≤5·T_iter 四臂中三個 PD 型臂打平（1.38）。
  - 原生 PD 的 v1 仍只有 1.81，其他三臂 ≥2.75。
- **長停頓與 prefill 的關係**（1.75 req/s，落在別人 prefill 期間的比例／基準）：pd_prio_go 41%／26%、pd_spread40_go 43%／25%、MPS 21%／24%。
  - 我們自己用 green context 硬切 SM 的 pd_spread40_go，長停頓仍集中在 prefill 時段。所以「優先權擋不住 prefill kernel 佔滿 SM」**不是唯一原因**。
  - 推論（未證）：同一個 process 內還共用 CPU launch／GIL 與記憶體頻寬；MPS 版是兩個 process，這些都分開。要用 nsys／py-spy 對照才能確認。

## 實驗 B：PD prefill 切 chunk＋短 prompt 優先（(d)，job 863923，同 job 四臂）

- 只切 chunk（4096）會變差：v1 @90% 4.79，原版 pd_prio_go 是 5.39。長 request 的 chunk 優先接續，短 prompt 還是排在它後面。
- **切 chunk＋短 prompt 優先（aging 500 ms）**：
  - v1 @90% 7.69（比原版 +43%，比 mixed4096 −7.3%）；v1 @99% 4.00（**比 mixed 的 3.12 +28%**）。
  - joint @90% 4.09 與 Sarathi P99 ≤5·T_iter 4.50 保持 PD 的優勢。
- 代價：8192 token prompt 的 TTFT 變長。6.5 req/s 時 p50／p90／p99 是 271／509／892 ms，原版是 210／394／573。8 req/s 時開始有 3／114 個超過 1.1 s 的上限。
- 是否改成預設、是否全面重跑，等另行交代。

## 結論（round D：延後釋放）

- **pd_prio_go 拿回 fence2 的代價**。v1 tight，round D 對 round C（fence2）：
  - (a) @90% 12.70 對 12.33（+3.0%）；
  - (b) @90% 20.97 對 19.39（+8.1%），fence2 之前的舊值是 20.58；
  - (c) @99% 2.58 對 2.25（+14.7%）；
  - (d) @90% 5.45 對 5.14（+6.0%）（859387）。
  - (a) 11／13 req/s 的 TTFT p50 回到 116／157 ms（fence2：127／173；fence2 之前：112／153，smoke 858934）。
  - KV 可用量少了最多 18,432 token（pool 的 2.1%）。
- **PD＋EAGLE3（不 sync，`_kL_kJ`）的 v1 和 fence2 版差不多，仍低於 sync 下界**：(a) 10.85（fence2 11.00）、(b) 16.92（17.06）、(c) @99% 2.06（2.06）、(d) 5.10（5.35）。
  - smoke 859306 在 16 req/s 的 TTFT 比 fence2 版少 40 ms，但 v1 交叉點附近沒有改善。
  - 所以 v1 低的主因不是 fence，是不 sync 時 prefill 拿到的 GPU 份額（見 MEASURE 推論）。
- 勝負與 round C 相同：
  - v1 由 mixed4096+EAGLE3 勝：(a) +18.6%（859347）、(b) +22.5%（859348）、(c) @99% +24.1%（859349）；(d) mixed 與 mixed+E3 打平（8.31／8.21，859387）；
  - joint @90% 與 Sarathi P99 ≤5·T_iter 由 pd_prio_go 勝：(a)(b)(c)(d)；
  - deadline 家族多由 pd_prio_go+EAGLE3 勝或打平，(c) 勝 7～38%。

## 結論（round C）

1. **v1 tight（原始計分）：colocate＋EAGLE3 最強，與先前一致。**
   - (a) mixed+E3 18.55，比 mixed 高 +19.6%（857477）；(b) 29.47，+20.6%（857478）；(c) @99% 3.70，+22.1%（857578）；(d) 與 mixed 打平（8.14／8.12，857523）。
   - gamma (a)：mixed 勝，比 mixed+E3 高 +11.3%（857665）。
   - PD 臂在 v1 都落後 20～57%。
2. **嚴格的 TBT 家族，低 rate 網格判出來了：PD 的 TBT 隔離在這裡贏。**
   - **joint**：pd_prio_go 在所有負載都勝。
     - (a) 8.30 對 mixed 1.15；(b) 14.4 對 9.5，+52%；(c) 1.07 對 0.55，+95%；(d) 4.02 對 2.09，+92%；gamma (a) 1.03 對 <0.5。
     - 例外是 (d) @99%：mixed 2.00，勝過 PD 的 1.00。
   - **Sarathi P99 ≤5·T_iter**：pd_prio_go 在 (a)(b)(c)(d) 都勝，+39%～+443%。
   - **Sarathi P99 ≤3·T_iter**：(a)(b) 由 pd_prio_go 勝；(c)(d) 由 mixed 勝。
   - **Sarathi m＝2**：所有臂在最低點就不及格，判不出。
   - 舊輪 (d) joint 那格「判不出：colocate 沒量 <6 req/s」已由 round C 補上，pd_prio_go 勝 +92%。
3. **deadline 家族：EAGLE3 兩臂勝，彼此多在 2% 內。**
   - (c) 長 prompt 是 pd_prio_go+E3 勝：k＝2 @90% +6.9%、@99% +21.9%；k＝3 @90% +15.2%；k＝5 @90% +18.8%（857578）。
   - (b)(d) 的 k＝3、5 多半是 mixed+E3 勝或打平。
4. **PD＋EAGLE3 修好了，但不 sync 版的 v1 反而比 sync 下界差**（不符預期，已記入 MEASURE）。
   - 它的 TPOT 比 sync 版好 25%，TTFT 卻多 50% 以上。(a) v1：11.00（857477），sync 版 17.79（855448，另一節點）。
   - 推論：每步 sync 時 decode 會留下 GPU 空檔，低優先權的 prefill 可以用；不 sync 時這些空檔沒了。另外 fence2 本身讓 PD prefill 多等約一個 decode 步，pd_prio_go 的 TTFT 因此多 9～16 ms。
   - 更便宜的修法是「延後釋放」，未做，要另外核准 smoke。
5. **MuxWise**（同 job 有 mixed control）：
   - v1 都比 control 差：(a) −33.5%（857572）、(b) −68.8%（857572）、(c) 2.56 對 ≥3.5（857630）、(d) −56.5%（857630）、gamma (a) <−80%（857687）。
   - **加 EAGLE3 不相容**：原生 pdmux 在 draft decode CUDA graph capture 時當掉（`forward_metadata` 是 None，`swa_out_cache_loc`），job 857246。
6. **ngram 公平重跑**（每個 rate 用不重疊的 prompt；857380、857849）：
   - chunk4096＋ngram 對 chunk4096：(a) @90% +7.0%（@99% 輸 3.4%）、(b) −12.9%、(c) +34.2%。
   - pd_prio_go＋ngram 對 pd_prio_go：(a) −6.1%、(b) ≥ 持平、(c) 持平。
7. **(c) overlap A/B**（857687，同 job）：pd_prio_g 3.45 對 pd_prio_go(H) 3.40，tie（−1.4%）。嚴格家族兩臂都在最低點不及格。
8. **gamma (d) 改報固定 rate 的達成率曲線**（857810＋857811，同節點，0.25～2 req/s）：
   - v1 達成率：mixed 0.81／0.81／0.71／0.70，mixed+E3 0.81／0.80／0.71／0.70，pd_prio_go 0.78／0.78／0.68／0.57，PD+E3 0.78／0.74／0.66／0.53。
   - 0.25 req/s 時仍只有 0.8 左右，代表排隊由「同時到達的群」決定，不隨 rate 改善（模擬：一個 request 平均落在約 6 個近乎同時到的群裡）。
   - joint 只有 pd_prio_go 在 ≤1 req/s 有非零達成率（0.78／0.78／0.68）。
   - 每點只有 200～300 個 request，在 CV 4 下有效樣本約幾十個群，誤差約 ±0.08。
9. **功耗回饋臂（C5，857910，單卡）：觸發有效。**
   - 600 次 prefill 讓出 707 步；舊的 851778 只讓出 12 步（當時是在途判斷的 bug）。
   - (a) 13 req/s，對同卡同 job 的 pd_prio_go(H)：TTFT p50 174→128 ms（−26%）、p90 307→211；TPOT p50 14.30→16.27 ms（+14%）；P99 TBT 28.4→46.9 ms（+65%）。
   - 也就是落在「decode 讓出」的 TTFT 對 TBT 取捨上。時脈對照未拆。
10. **E：SGLang 0.5.19 原生 PD，P、D 兩個 process 放在同一張卡**（`jobs/jsrv32.job.sh`）：
    - 架構：`--disaggregation-mode prefill／decode`，KV 用 **nixl**（venv 內有 nixl 1.4.0，走 UCX）；前面接 `sglang_router --pd-disaggregation`。
    - 兩個子臂：
      - 不開 MPS（時間切片）；
      - 開使用者 MPS（pipe 目錄在私有的 `/tmp/$USER/mps.*`，沒有用 sudo），P、D 各設 `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=50`。
    - smoke（857919、858028）：
      - 時間切片版與 mixed4096 的輸出**逐位元相同**：solo 64／64 文字相同，8 個 prompt 的 logprob 前 16 token 完全相同。KV 傳輸正常（decode log 有 transfer 佇列，沒有錯誤）。
      - EAGLE3 版也是 64／64 相同。
      - MPS 版 solo 只有 9／64 相同，|Δlogprob| 最大 0.11。推論：MPS 下裝置只回報一半 SM，DeepGEMM／attention 的切分不同，數值順序跟著變。時間切片版（同一條 KV 傳輸路徑）逐位元相同，所以不是 KV 傳輸錯。
    - **記憶體代價（照實記錄）**：兩個 process 各放一份權重（29.2 GB × 2）。
      - SGLang 的 KV pool＝frac ×（啟動時的可用記憶體）− 權重，D 後啟動，看得到 P 佔的量。
      - 用 0.28／0.88：P 的 KV 是 10.5 萬 token，**D 的 KV 是 61 萬 token，colocate 是 89.5 萬（68%）**。
      - 第一次用 0.38／0.42 時 D 只有 5.8 萬 token，8 req/s 就塞住（TTFT 4.6 s，857919）。
    - 兩個 bug 已修，第一輪 (a)(c) 的原生臂因此作廢重跑：
      - 同節點兩個 router 的 Prometheus port 衝突；
      - MPS client 要用 `CUDA_VISIBLE_DEVICES=0`，即相對於 daemon 的裝置編號。
    - (a) 結果（858105＋858106＋858211，同節點 hgpn087）：
      - v1 tight @90%：時間切片 6.38、MPS 6.42，**比 mixed4096 的 15.43 低 58%**；＋EAGLE3：時間切片 8.67、MPS 6.28。
      - joint @90%：MPS 6.42、時間切片 3.62，都勝過 mixed 的 1.15，但輸給 pd_prio_go 的 8.30（pd_prio_go 多 +29%）。
      - Sarathi P99 ≤5·T_iter：MPS 9.00，與 pd_prio_go 的 9.50 接近（pd_prio_go 多 +5.6%）。
      - 解讀：原生 PD 的 TBT 隔離有效（MPS 尤其明顯），但 v1 被兩件事拖累：時間切片或固定一半 SM 讓 prefill 變慢，以及 KV 傳輸。
    - (c) 結果（858208＋858210＋858281，同節點 hgpn086）：
      - v1 tight @90%：四個原生臂都約 1.8，mixed ≥3.5（−49% 以上）；@99%：0.58～0.65，mixed 3.03。
      - **joint @90%：MPS 1.76（＋EAGLE3 也是 1.76）勝過 pd_prio_go 的 1.07（+64%）**，時間切片 1.28。@99% 仍是 pd_prio_go 勝（1.01 對 0.65）。
      - Sarathi P99 ≤5·T_iter：MPS 2.00，勝過 pd_prio_go 的 1.38。
      - 長 prompt 時，原生 PD＋MPS 的固定 SM 切分給 decode 的保護比 stream priority 更完整，但代價是 v1 只剩一半。
    - 結論：原生 PD 搬到單卡，v1 都比 colocate 低 44～80%；在 TBT 為主的家族，(a) 輸給 pd_prio_go，(c) 的 joint／Sarathi 勝過 pd_prio_go。

## 表格

### (a) Poisson, FINAL v3 (pyhook41, jsrv40 ports; job 883011, low+v1 grid)

job ids: mixed4096 883011; mixed4096+EAGLE3 883011; pd_prio_go 883011; pd_prio_go+EAGLE3 883011

| SLO family | mixed4096 | mixed4096+EAGLE3 | pd_prio_go | pd_prio_go+EAGLE3 | winner among the same-job arms (margin vs runner-up) | 判定 | jobs |
|--|--:|--:|--:|--:|--|--|--|
| v1 tight @90% | 15.49 | 18.47 (+19.2%) | 12.88 (-16.8%) | 14.17 (-8.5%) | **mixed4096+EAGLE3** by +19.2% over mixed4096 | 已判出 | 883011 |
| v1 tight @99% | 15.05 | 18.02 (+19.7%) | 10.73 (-28.7%) | 8.67 (-42.4%) | **mixed4096+EAGLE3** by +19.7% over mixed4096 | 已判出 | 883011 |
| Sarathi P99 TBT<=2T_iter | <1 | <1 (n/a) [token: 1.75] | <1 (n/a) | <1 (n/a) [token: 1.75] | undetermined (bounds overlap / grid too high) | 判不出 | 883011 |
| Sarathi P90 TBT<=2T_iter (extra) | 3.75 | 1.75 (-53.3%) [token: 3.75] | 3.75 (+0.0%) | 1.75 (-53.3%) [token: 6.50] | tie (<2%): pd_prio_go +0.0% over mixed4096 | 已判出 | 883011 |
| Sarathi P99 TBT<=3T_iter | 1.75 | <1 (<-42.9%) [token: 3.75] | 3.75 (+114.3%) | 1.75 (+0.0%) [token: 3.75] | **pd_prio_go** by +114.3% over mixed4096 | 已判出 | 883011 |
| Sarathi P90 TBT<=3T_iter (extra) | 6.50 | 6.50 (+0.0%) [token: 12.50] | 3.75 (-42.3%) | 3.75 (-42.3%) [token: 11.00] | tie (<2%): mixed4096+EAGLE3 +0.0% over mixed4096 | 已判出 | 883011 |
| Sarathi P99 TBT<=5T_iter | 1.75 | 1.75 (+0.0%) [token: 3.75] | 9.50 (+442.9%) | 6.50 (+271.4%) [token: 11.00] | **pd_prio_go** by +46.2% over pd_prio_go+EAGLE3 | 已判出 | 883011 |
| Sarathi P90 TBT<=5T_iter (extra) | 11.00 | 6.50 (-40.9%) [token: 12.50] | 11.50 (+4.5%) | 11.00 (+0.0%) [token: 17.00] | **pd_prio_go** by +4.5% over mixed4096 | 已判出 | 883011 |
| Sarathi P99 TBT<=10T_iter | 11.00 | 12.50 (+13.6%) | >=15 (>=+36.4%) | 17.00 (+54.5%) | undetermined (bounds overlap / grid too high) | 判不出 | 883011 |
| Sarathi P90 TBT<=10T_iter (extra) | 14.50 | 12.50 (-13.8%) [token: 17.50] | >=15 (>=+3.4%) | 19.00 (+31.0%) [token: >=22] | undetermined (bounds overlap / grid too high) | 判不出 | 883011 |
| deadline TBT_slo=2T_iter @90% | 3.01 | 8.67 (+188.0%) | 3.26 (+8.3%) | 8.91 (+196.0%) [token: 8.94] | **pd_prio_go+EAGLE3** by +2.8% over mixed4096+EAGLE3 | 已判出 | 883011 |
| deadline TBT_slo=2T_iter @99% | 2.55 | 6.00 (+135.3%) | 2.58 (+1.2%) | 6.50 (+154.9%) | **pd_prio_go+EAGLE3** by +8.3% over mixed4096+EAGLE3 | 已判出 | 883011 |
| deadline TBT_slo=3T_iter @90% | 7.14 | 9.11 (+27.6%) [token: 9.12] | 8.32 (+16.5%) | 10.61 (+48.6%) [token: 10.68] | **pd_prio_go+EAGLE3** by +16.5% over mixed4096+EAGLE3 | 已判出 | 883011 |
| deadline TBT_slo=3T_iter @99% | 5.21 | 8.11 (+55.7%) | 8.02 (+53.9%) | 8.26 (+58.5%) [token: 8.27] | tie (<2%): pd_prio_go+EAGLE3 +1.8% over mixed4096+EAGLE3 | 已判出 | 883011 |
| deadline TBT_slo=5T_iter @90% | 10.21 | 11.96 (+17.1%) [token: 12.00] | 12.48 (+22.2%) | 14.70 (+44.0%) [token: 14.77] | **pd_prio_go+EAGLE3** by +17.8% over pd_prio_go | 已判出 | 883011 |
| deadline TBT_slo=5T_iter @99% | 8.22 | 8.40 (+2.2%) | 11.10 (+35.0%) | 9.18 (+11.7%) [token: 9.22] | **pd_prio_go** by +20.9% over pd_prio_go+EAGLE3 | 已判出 | 883011 |
| joint @90% | 1.15 | 1.15 (+0.0%) [token: 2.75] | 8.30 (+621.7%) | 5.30 (+360.9%) [token: 8.60] | **pd_prio_go** by +56.6% over pd_prio_go+EAGLE3 | 已判出 | 883011 |
| joint @99% | 1.02 | 1.02 (+0.0%) [token: 2.52] | 8.03 (+687.3%) | 5.03 (+393.1%) [token: 8.06] | **pd_prio_go** by +59.6% over pd_prio_go+EAGLE3 | 已判出 | 883011 |

attainment per offered rate (req/s), v1 tight / deadline k=3 / joint:

- mixed4096 (883011): r1: 1.00 / 1.00 / 1.00; r2.5: 1.00 / 1.00 / 0.00; r5: 1.00 / 1.00 / 0.00; r8: 1.00 / 0.86 / 0.00; r14: 1.00 / 0.01 / 0.00; r15: 1.00 / 0.00 / 0.00; r16: 0.80 / 0.00 / 0.00; r17: 0.63 / 0.00 / 0.00; r18: 0.28 / 0.00 / 0.00
- mixed4096+EAGLE3 (883011): r1: 1.00 / 1.00 / 1.00; r2.5: 1.00 / 1.00 / 0.00; r5: 1.00 / 1.00 / 0.00; r8: 1.00 / 1.00 / 0.00; r17: 1.00 / 0.19 / 0.00; r18: 0.99 / 0.05 / 0.00; r19: 0.79 / 0.03 / 0.00; r20: 0.76 / 0.01 / 0.00; r21: 0.33 / 0.01 / 0.00
- pd_prio_go (883011): r1: 1.00 / 1.00 / 1.00; r2.5: 1.00 / 1.00 / 1.00; r5: 1.00 / 1.00 / 1.00; r8: 1.00 / 1.00 / 1.00; r11: 0.99 / 0.10 / 0.00; r12: 0.96 / 0.04 / 0.00; r13: 0.89 / 0.02 / 0.00; r14: 0.87 / 0.01 / 0.00; r15: 0.75 / 0.01 / 0.00
- pd_prio_go+EAGLE3 (883011): r1: 1.00 / 1.00 / 1.00; r2.5: 1.00 / 1.00 / 1.00; r5: 1.00 / 1.00 / 1.00; r8: 1.00 / 1.00 / 0.00; r14: 0.91 / 0.77 / 0.00; r16: 0.78 / 0.44 / 0.00; r18: 0.49 / 0.20 / 0.00; r20: 0.27 / 0.10 / 0.00; r22: 0.04 / 0.02 / 0.00

### (d) Poisson, FINAL v3 (pyhook41, jsrv41 ports; job 883051, low+v1 grid)

job ids: mixed4096 883051; mixed4096+EAGLE3 883051; pd_prio_go 883051; pd_prio_go+EAGLE3 883051

| SLO family | mixed4096 | mixed4096+EAGLE3 | pd_prio_go | pd_prio_go+EAGLE3 | winner among the same-job arms (margin vs runner-up) | 判定 | jobs |
|--|--:|--:|--:|--:|--|--|--|
| v1 tight @90% | 8.31 | 8.24 (-0.8%) | 7.85 (-5.5%) | 7.69 (-7.5%) | tie (<2%): mixed4096 +0.8% over mixed4096+EAGLE3 | 已判出 | 883051 |
| v1 tight @99% | 1.00 | 1.00 (+0.0%) | 4.17 (+317.0%) | 4.00 (+300.0%) | **pd_prio_go** by +4.2% over pd_prio_go+EAGLE3 | 已判出 | 883051 |
| Sarathi P99 TBT<=2T_iter | <1 | <1 (n/a) | <1 (n/a) | <1 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 883051 |
| Sarathi P90 TBT<=2T_iter (extra) | 2.50 | <1 (<-60.0%) [token: 2.50] | 2.50 (+0.0%) | <1 (<-60.0%) [token: 2.50] | tie (<2%): pd_prio_go +0.0% over mixed4096 | 已判出 | 883051 |
| Sarathi P99 TBT<=3T_iter | 1.50 | <1 (<-33.3%) [token: 2.50] | 1.50 (+0.0%) | <1 (<-33.3%) [token: 2.50] | tie (<2%): pd_prio_go +0.0% over mixed4096 | 已判出 | 883051 |
| Sarathi P90 TBT<=3T_iter (extra) | 5.75 | 4.50 (-21.7%) [token: 7.25] | 4.50 (-21.7%) | 3.50 (-39.1%) [token: 7.25] | **mixed4096** by +27.8% over mixed4096+EAGLE3 | 已判出 | 883051 |
| Sarathi P99 TBT<=5T_iter | 2.50 | 2.50 (+0.0%) [token: 4.50] | 3.50 (+40.0%) [token: 4.50] | 1.50 (-40.0%) [token: 4.50] | **pd_prio_go** by +40.0% over mixed4096 | 已判出 | 883051 |
| Sarathi P90 TBT<=5T_iter (extra) | 5.75 [token: 7.25] | 7.25 (+26.1%) [token: >=9.5] | 5.75 (+0.0%) | 5.75 (+0.0%) [token: >=9.5] | **mixed4096+EAGLE3** by +26.1% over mixed4096 | 已判出 | 883051 |
| Sarathi P99 TBT<=10T_iter | 3.50 | 2.50 (-28.6%) [token: 4.50] | 8.75 (+150.0%) | 7.25 (+107.1%) [token: >=9.5] | **pd_prio_go** by +20.7% over pd_prio_go+EAGLE3 | 已判出 | 883051 |
| Sarathi P90 TBT<=10T_iter (extra) | >=9.5 | >=9.5 (n/a) | >=9.5 (n/a) | >=9.5 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 883051 |
| deadline TBT_slo=2T_iter @90% | 2.37 | 3.80 (+60.3%) [token: 3.81] | 2.53 (+6.8%) | 4.19 (+76.8%) | **pd_prio_go+EAGLE3** by +10.3% over mixed4096+EAGLE3 | 已判出 | 883051 |
| deadline TBT_slo=2T_iter @99% | 1.15 | 1.14 (-0.9%) [token: 1.17] | 1.25 (+8.7%) | 1.43 (+24.3%) | **pd_prio_go+EAGLE3** by +14.4% over pd_prio_go | 已判出 | 883051 |
| deadline TBT_slo=3T_iter @90% | 4.38 | 5.30 (+21.0%) [token: 5.33] | 4.58 (+4.6%) | 6.69 (+52.7%) [token: 6.72] | **pd_prio_go+EAGLE3** by +26.2% over mixed4096+EAGLE3 | 已判出 | 883051 |
| deadline TBT_slo=3T_iter @99% | 2.50 | 3.00 (+20.0%) | 3.14 (+25.6%) | 3.50 (+40.0%) | **pd_prio_go+EAGLE3** by +11.5% over pd_prio_go | 已判出 | 883051 |
| deadline TBT_slo=5T_iter @90% | 5.82 | 7.70 (+32.3%) | 6.20 (+6.5%) | >=9.5 (>=+63.2%) | **pd_prio_go+EAGLE3** by +23.4% over mixed4096+EAGLE3 | 已判出 | 883051 |
| deadline TBT_slo=5T_iter @99% | 4.33 | 4.29 (-0.9%) [token: 4.31] | 5.02 (+15.9%) | 6.63 (+53.1%) [token: 6.69] | **pd_prio_go+EAGLE3** by +32.1% over pd_prio_go | 已判出 | 883051 |
| joint @90% | 2.09 | 2.08 (-0.5%) [token: 4.07] | 3.10 (+48.3%) [token: 4.09] | 1.10 (-47.4%) [token: 4.09] | **pd_prio_go** by +48.3% over mixed4096 | 已判出 | 883051 |
| joint @99% | 1.00 | 1.00 (+0.0%) | 3.01 (+201.0%) [token: 4.00] | 1.01 (+1.0%) [token: 4.00] | **pd_prio_go** by +198.0% over pd_prio_go+EAGLE3 | 已判出 | 883051 |

attainment per offered rate (req/s), v1 tight / deadline k=3 / joint:

- mixed4096 (883051): r1: 0.99 / 1.00 / 0.99; r2: 0.99 / 0.99 / 0.99; r3: 0.99 / 0.99 / 0.00; r4: 0.97 / 0.95 / 0.00; r5: 0.97 / 0.82 / 0.00; r6.5: 0.95 / 0.36 / 0.00; r8: 0.91 / 0.04 / 0.00; r9.5: 0.87 / 0.01 / 0.00
- mixed4096+EAGLE3 (883051): r1: 0.99 / 1.00 / 0.99; r2: 0.98 / 1.00 / 0.98; r3: 0.99 / 0.99 / 0.00; r4: 0.97 / 0.96 / 0.00; r5: 0.96 / 0.91 / 0.00; r6.5: 0.94 / 0.87 / 0.00; r8: 0.91 / 0.71 / 0.00; r9.5: 0.86 / 0.56 / 0.00
- pd_prio_go (883051): r1: 1.00 / 1.00 / 1.00; r2: 1.00 / 1.00 / 1.00; r3: 1.00 / 0.99 / 1.00; r4: 0.99 / 0.97 / 0.00; r5: 0.97 / 0.85 / 0.00; r6.5: 0.96 / 0.45 / 0.00; r8: 0.89 / 0.04 / 0.00; r9.5: 0.84 / 0.01 / 0.00
- pd_prio_go+EAGLE3 (883051): r1: 1.00 / 1.00 / 1.00; r2: 1.00 / 0.99 / 0.00; r3: 1.00 / 0.99 / 0.00; r4: 0.99 / 0.99 / 0.00; r5: 0.98 / 0.95 / 0.00; r6.5: 0.96 / 0.92 / 0.00; r8: 0.88 / 0.76 / 0.00; r9.5: 0.82 / 0.64 / 0.00

### (a) gamma CV4, FINAL v3 (pyhook41; job 885336)

job ids: mixed4096 885336; mixed4096+EAGLE3 885336; pd_prio_go 885336; pd_prio_go+EAGLE3 885336

| SLO family | mixed4096 | mixed4096+EAGLE3 | pd_prio_go | pd_prio_go+EAGLE3 | winner among the same-job arms (margin vs runner-up) | 判定 | jobs |
|--|--:|--:|--:|--:|--|--|--|
| v1 tight @90% | 2.56 | 2.32 (-9.4%) | 1.24 (-51.6%) | <0.5 (<-80.5%) | **mixed4096** by +10.3% over mixed4096+EAGLE3 | 已判出 | 885336 |
| v1 tight @99% | <0.5 | <0.5 (n/a) | <0.5 (n/a) | <0.5 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885336 |
| Sarathi P99 TBT<=2T_iter | <0.5 | <0.5 (n/a) | <0.5 (n/a) | <0.5 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885336 |
| Sarathi P90 TBT<=2T_iter (extra) | <0.5 | <0.5 (n/a) [token: 1.50] | <0.5 (n/a) | <0.5 (n/a) [token: 1.50] | undetermined (bounds overlap / grid too high) | 判不出 | 885336 |
| Sarathi P99 TBT<=3T_iter | <0.5 | <0.5 (n/a) | <0.5 (n/a) | <0.5 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885336 |
| Sarathi P90 TBT<=3T_iter (extra) | 3.50 | <0.5 (<-85.7%) [token: >=4] | 1.50 (-57.1%) | <0.5 (<-85.7%) [token: 3.50] | **mixed4096** by +133.3% over pd_prio_go | 已判出 | 885336 |
| Sarathi P99 TBT<=5T_iter | <0.5 | <0.5 (n/a) | 1.50 (>+200.0%) | <0.5 (n/a) [token: 1.50] | **pd_prio_go** by >+200.0% over mixed4096 | 已判出 | 885336 |
| Sarathi P90 TBT<=5T_iter (extra) | >=4 | >=4 (n/a) | >=4 (n/a) | 3.50 (n/a) [token: >=4] | undetermined (bounds overlap / grid too high) | 判不出 | 885336 |
| Sarathi P99 TBT<=10T_iter | 1.50 | <0.5 (<-66.7%) [token: 1.50] | >=4 (>=+166.7%) | >=4 (>=+166.7%) | undetermined (bounds overlap / grid too high) | 判不出 | 885336 |
| Sarathi P90 TBT<=10T_iter (extra) | >=4 | >=4 (n/a) | >=4 (n/a) | >=4 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885336 |
| deadline TBT_slo=2T_iter @90% | <0.5 | <0.5 (n/a) | <0.5 (n/a) | <0.5 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885336 |
| deadline TBT_slo=2T_iter @99% | <0.5 | <0.5 (n/a) | <0.5 (n/a) | <0.5 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885336 |
| deadline TBT_slo=3T_iter @90% | <0.5 | <0.5 (n/a) | 1.29 (>+158.0%) | <0.5 (n/a) | **pd_prio_go** by >+158.0% over mixed4096 | 已判出 | 885336 |
| deadline TBT_slo=3T_iter @99% | <0.5 | <0.5 (n/a) | <0.5 (n/a) | <0.5 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885336 |
| deadline TBT_slo=5T_iter @90% | 2.25 | 2.16 (-4.0%) [token: 2.17] | 1.57 (-30.2%) | 1.83 (-18.7%) [token: 1.85] | **mixed4096** by +4.2% over mixed4096+EAGLE3 | 已判出 | 885336 |
| deadline TBT_slo=5T_iter @99% | 1.12 | <0.5 (<-55.4%) | <0.5 (<-55.4%) | <0.5 (<-55.4%) | **mixed4096** by >+124.0% over mixed4096+EAGLE3 | 已判出 | 885336 |
| joint @90% | <0.5 | <0.5 (n/a) | 1.07 (>+114.0%) | <0.5 (n/a) | **pd_prio_go** by >+114.0% over mixed4096 | 已判出 | 885336 |
| joint @99% | <0.5 | <0.5 (n/a) | <0.5 (n/a) | <0.5 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885336 |

attainment per offered rate (req/s), v1 tight / deadline k=3 / joint:

- mixed4096 (885336): r0.5: 0.98 / 0.87 / 0.00; r1: 1.00 / 1.00 / 0.00; r2: 0.95 / 0.71 / 0.00; r3: 0.86 / 0.61 / 0.00; r4: 0.78 / 0.42 / 0.00
- mixed4096+EAGLE3 (885336): r0.5: 0.96 / 0.87 / 0.00; r1: 1.00 / 1.00 / 0.00; r2: 0.93 / 0.80 / 0.00; r3: 0.84 / 0.68 / 0.00; r4: 0.76 / 0.49 / 0.00
- pd_prio_go (885336): r0.5: 0.92 / 0.90 / 0.92; r1: 0.97 / 1.00 / 0.97; r2: 0.67 / 0.66 / 0.00; r3: 0.65 / 0.63 / 0.00; r4: 0.55 / 0.46 / 0.00
- pd_prio_go+EAGLE3 (885336): r0.5: 0.90 / 0.89 / 0.00; r1: 1.00 / 1.00 / 1.00; r2: 0.75 / 0.75 / 0.00; r3: 0.69 / 0.65 / 0.00; r4: 0.57 / 0.53 / 0.00

### (d) gamma CV4, FINAL v3 (pyhook41; job 885315)

job ids: mixed4096 885315; mixed4096+EAGLE3 885315; pd_prio_go 885315; pd_prio_go+EAGLE3 885315

| SLO family | mixed4096 | mixed4096+EAGLE3 | pd_prio_go | pd_prio_go+EAGLE3 | winner among the same-job arms (margin vs runner-up) | 判定 | jobs |
|--|--:|--:|--:|--:|--|--|--|
| v1 tight @90% | <0.25 | <0.25 (n/a) | <0.25 (n/a) | <0.25 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885315 |
| v1 tight @99% | <0.25 | <0.25 (n/a) | <0.25 (n/a) | <0.25 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885315 |
| Sarathi P99 TBT<=2T_iter | <0.25 | <0.25 (n/a) | <0.25 (n/a) | <0.25 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885315 |
| Sarathi P90 TBT<=2T_iter (extra) | <0.25 | <0.25 (n/a) | <0.25 (n/a) | <0.25 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885315 |
| Sarathi P99 TBT<=3T_iter | <0.25 | <0.25 (n/a) | <0.25 (n/a) | <0.25 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885315 |
| Sarathi P90 TBT<=3T_iter (extra) | 0.75 | 0.75 (+0.0%) [token: >=2] | 0.75 (+0.0%) | <0.25 (<-66.7%) [token: 1.50] | tie (<2%): pd_prio_go +0.0% over mixed4096 | 已判出 | 885315 |
| Sarathi P99 TBT<=5T_iter | <0.25 | <0.25 (n/a) [token: 0.75] | 0.75 (>+200.0%) | <0.25 (n/a) | **pd_prio_go** by >+200.0% over mixed4096 | 已判出 | 885315 |
| Sarathi P90 TBT<=5T_iter (extra) | >=2 | >=2 (n/a) | >=2 (n/a) | 1.50 (n/a) [token: >=2] | undetermined (bounds overlap / grid too high) | 判不出 | 885315 |
| Sarathi P99 TBT<=10T_iter | 0.75 | <0.25 (<-66.7%) [token: 1.50] | >=2 (>=+166.7%) | 1.50 (+100.0%) [token: >=2] | **pd_prio_go** by +33.3% over pd_prio_go+EAGLE3 | 已判出 | 885315 |
| Sarathi P90 TBT<=10T_iter (extra) | >=2 | >=2 (n/a) | >=2 (n/a) | >=2 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885315 |
| deadline TBT_slo=2T_iter @90% | <0.25 | <0.25 (n/a) | <0.25 (n/a) | <0.25 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885315 |
| deadline TBT_slo=2T_iter @99% | <0.25 | <0.25 (n/a) | <0.25 (n/a) | <0.25 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885315 |
| deadline TBT_slo=3T_iter @90% | <0.25 | <0.25 (n/a) | <0.25 (n/a) | <0.25 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885315 |
| deadline TBT_slo=3T_iter @99% | <0.25 | <0.25 (n/a) | <0.25 (n/a) | <0.25 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885315 |
| deadline TBT_slo=5T_iter @90% | <0.25 | <0.25 (n/a) | 1.21 (>+384.0%) | 1.25 (>+400.0%) [token: 1.28] | **pd_prio_go+EAGLE3** by +3.3% over pd_prio_go | 已判出 | 885315 |
| deadline TBT_slo=5T_iter @99% | <0.25 | <0.25 (n/a) | 0.57 (>+128.0%) | <0.25 (n/a) | **pd_prio_go** by >+128.0% over mixed4096 | 已判出 | 885315 |
| joint @90% | <0.25 | <0.25 (n/a) | <0.25 (n/a) | <0.25 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885315 |
| joint @99% | <0.25 | <0.25 (n/a) | <0.25 (n/a) | <0.25 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885315 |

attainment per offered rate (req/s), v1 tight / deadline k=3 / joint:

- mixed4096 (885315): r0.25: 0.77 / 0.78 / 0.00; r0.5: 0.75 / 0.86 / 0.75; r1: 0.67 / 0.58 / 0.00; r2: 0.59 / 0.38 / 0.00
- mixed4096+EAGLE3 (885315): r0.25: 0.77 / 0.78 / 0.00; r0.5: 0.75 / 0.85 / 0.00; r1: 0.66 / 0.63 / 0.00; r2: 0.58 / 0.41 / 0.00
- pd_prio_go (885315): r0.25: 0.88 / 0.84 / 0.88; r0.5: 0.88 / 0.95 / 0.88; r1: 0.91 / 0.69 / 0.00; r2: 0.68 / 0.39 / 0.00
- pd_prio_go+EAGLE3 (885315): r0.25: 0.88 / 0.85 / 0.00; r0.5: 0.86 / 0.88 / 0.00; r1: 0.86 / 0.76 / 0.00; r2: 0.68 / 0.54 / 0.00

### (a) Poisson ngram, FINAL v3 (pyhook41; job 885416)

job ids: chunk4096 885416; pd_prio_go 885416; chunk4096+ngram 885416; pd_prio_go+ngram 885416

| SLO family | chunk4096 | pd_prio_go | chunk4096+ngram | pd_prio_go+ngram | winner among the same-job arms (margin vs runner-up) | 判定 | jobs |
|--|--:|--:|--:|--:|--|--|--|
| v1 tight @90% | 14.27 | 13.00 (-8.9%) | 15.17 (+6.3%) | 12.04 (-15.6%) | **chunk4096+ngram** by +6.3% over chunk4096 | 已判出 | 885416 |
| v1 tight @99% | 14.03 | <11 (<-21.6%) | 13.05 (-7.0%) | 9.39 (-33.1%) | **chunk4096** by +7.5% over chunk4096+ngram | 已判出 | 885416 |
| Sarathi P99 TBT<=2T_iter | <14 | <11 (n/a) | <12 (n/a) | <9 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885416 |
| Sarathi P90 TBT<=2T_iter (extra) | <14 | <11 (n/a) | <12 (n/a) | <9 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885416 |
| Sarathi P99 TBT<=3T_iter | <14 | <11 (n/a) | <12 (n/a) | <9 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885416 |
| Sarathi P90 TBT<=3T_iter (extra) | <14 | <11 (n/a) | <12 (n/a) | <9 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885416 |
| Sarathi P99 TBT<=5T_iter | <14 | <11 (n/a) | <12 (n/a) | <9 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885416 |
| Sarathi P90 TBT<=5T_iter (extra) | <14 | 11.50 (n/a) | <12 (n/a) | <9 (n/a) [token: 12.00] | undetermined (bounds overlap / grid too high) | 判不出 | 885416 |
| Sarathi P99 TBT<=10T_iter | <14 | >=15 (n/a) | <12 (n/a) | 16.00 (>+14.3%) [token: >=17] | undetermined (bounds overlap / grid too high) | 判不出 | 885416 |
| Sarathi P90 TBT<=10T_iter (extra) | <14 | >=15 (n/a) | <12 (n/a) [token: 15.00] | >=17 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885416 |
| deadline TBT_slo=2T_iter @90% | <14 | <11 (n/a) | <12 (n/a) | <9 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885416 |
| deadline TBT_slo=2T_iter @99% | <14 | <11 (n/a) | <12 (n/a) | <9 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885416 |
| deadline TBT_slo=3T_iter @90% | <14 | <11 (n/a) | <12 (n/a) | 9.50 (n/a) [token: 9.53] | undetermined (bounds overlap / grid too high) | 判不出 | 885416 |
| deadline TBT_slo=3T_iter @99% | <14 | <11 (n/a) | <12 (n/a) | <9 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885416 |
| deadline TBT_slo=5T_iter @90% | <14 | 12.51 (n/a) | <12 (n/a) [token: 12.00] | 11.96 (n/a) [token: 12.02] | undetermined (bounds overlap / grid too high) | 判不出 | 885416 |
| deadline TBT_slo=5T_iter @99% | <14 | 11.21 (n/a) | <12 (n/a) | 9.80 (n/a) [token: 10.00] | undetermined (bounds overlap / grid too high) | 判不出 | 885416 |
| joint @90% | <14 | <11 (n/a) | <12 (n/a) | <9 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885416 |
| joint @99% | <14 | <11 (n/a) | <12 (n/a) | <9 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885416 |

attainment per offered rate (req/s), v1 tight / deadline k=3 / joint:

- chunk4096 (885416): r14: 1.00 / 0.01 / 0.00; r15: 0.63 / 0.00 / 0.00; r16: 0.43 / 0.00 / 0.00; r17: 0.27 / 0.00 / 0.00; r18: 0.11 / 0.00 / 0.00
- pd_prio_go (885416): r11: 0.99 / 0.10 / 0.00; r12: 0.96 / 0.04 / 0.00; r13: 0.90 / 0.02 / 0.00; r14: 0.86 / 0.01 / 0.00; r15: 0.76 / 0.01 / 0.00
- chunk4096+ngram (885416): r12: 1.00 / 0.49 / 0.00; r14: 0.98 / 0.14 / 0.00; r16: 0.84 / 0.02 / 0.00; r18: 0.53 / 0.01 / 0.00; r20: 0.11 / 0.00 / 0.00
- pd_prio_go+ngram (885416): r9: 1.00 / 0.95 / 0.00; r11: 0.96 / 0.76 / 0.00; r13: 0.84 / 0.55 / 0.00; r15: 0.71 / 0.40 / 0.00; r17: 0.48 / 0.17 / 0.00

### (b) Poisson ngram, FINAL v3 (pyhook41; job 885416)

job ids: chunk4096 885416; pd_prio_go 885416; chunk4096+ngram 885416; pd_prio_go+ngram 885416

| SLO family | chunk4096 | pd_prio_go | chunk4096+ngram | pd_prio_go+ngram | winner among the same-job arms (margin vs runner-up) | 判定 | jobs |
|--|--:|--:|--:|--:|--|--|--|
| v1 tight @90% | 22.32 | 20.53 (-8.0%) | <20 (<-10.4%) | 23.61 (+5.8%) | **pd_prio_go+ngram** by +5.8% over chunk4096 | 已判出 | 885416 |
| v1 tight @99% | 22.02 | <18 (<-18.3%) | <20 (<-9.2%) | <16 (<-27.3%) | **chunk4096** by >+10.1% over chunk4096+ngram | 已判出 | 885416 |
| Sarathi P99 TBT<=2T_iter | <22 | <18 (n/a) | <20 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885416 |
| Sarathi P90 TBT<=2T_iter (extra) | <22 | <18 (n/a) | <20 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885416 |
| Sarathi P99 TBT<=3T_iter | <22 | <18 (n/a) | <20 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885416 |
| Sarathi P90 TBT<=3T_iter (extra) | <22 | <18 (n/a) | <20 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885416 |
| Sarathi P99 TBT<=5T_iter | <22 | <18 (n/a) | <20 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885416 |
| Sarathi P90 TBT<=5T_iter (extra) | <22 | 19.00 (n/a) | <20 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885416 |
| Sarathi P99 TBT<=10T_iter | <22 | >=26 (n/a) | <20 (n/a) | 20.50 (n/a) [token: >=28] | **pd_prio_go** by >+18.2% over chunk4096 | 已判出 | 885416 |
| Sarathi P90 TBT<=10T_iter (extra) | 29.00 | >=26 (n/a) | <20 (<-31.0%) | >=28 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885416 |
| deadline TBT_slo=2T_iter @90% | <22 | <18 (n/a) | <20 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885416 |
| deadline TBT_slo=2T_iter @99% | <22 | <18 (n/a) | <20 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885416 |
| deadline TBT_slo=3T_iter @90% | <22 | <18 (n/a) | <20 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885416 |
| deadline TBT_slo=3T_iter @99% | <22 | <18 (n/a) | <20 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885416 |
| deadline TBT_slo=5T_iter @90% | <22 | 20.38 (n/a) | <20 (n/a) | >=28 (n/a) | **pd_prio_go+ngram** by >+27.3% over chunk4096 | 已判出 | 885416 |
| deadline TBT_slo=5T_iter @99% | <22 | 20.02 (n/a) | <20 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885416 |
| joint @90% | <22 | <18 (n/a) | <20 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885416 |
| joint @99% | <22 | <18 (n/a) | <20 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885416 |

attainment per offered rate (req/s), v1 tight / deadline k=3 / joint:

- chunk4096 (885416): r22: 1.00 / 0.00 / 0.00; r24: 0.39 / 0.00 / 0.00; r26: 0.36 / 0.00 / 0.00; r28: 0.29 / 0.00 / 0.00; r30: 0.26 / 0.00 / 0.00
- pd_prio_go (885416): r18: 0.99 / 0.01 / 0.00; r20: 0.93 / 0.01 / 0.00; r22: 0.82 / 0.00 / 0.00; r24: 0.77 / 0.00 / 0.00; r26: 0.56 / 0.00 / 0.00
- chunk4096+ngram (885416): r20: 0.65 / 0.03 / 0.00; r24: 0.32 / 0.04 / 0.00; r28: 0.28 / 0.02 / 0.00; r32: 0.25 / 0.01 / 0.00; r36: 0.20 / 0.01 / 0.00
- pd_prio_go+ngram (885416): r16: 0.99 / 0.60 / 0.00; r19: 0.97 / 0.84 / 0.00; r22: 0.92 / 0.83 / 0.00; r25: 0.88 / 0.83 / 0.00; r28: 0.82 / 0.78 / 0.00

### (c) Poisson ngram, FINAL v3 (pyhook41; job 885351)

job ids: chunk4096 885351; pd_prio_go 885351; chunk4096+ngram 885351; pd_prio_go+ngram 885351

| SLO family | chunk4096 | pd_prio_go | chunk4096+ngram | pd_prio_go+ngram | winner among the same-job arms (margin vs runner-up) | 判定 | jobs |
|--|--:|--:|--:|--:|--|--|--|
| v1 tight @90% | 3.07 | 3.40 (+10.7%) | 4.12 (+34.2%) | 4.03 (+31.3%) | **chunk4096+ngram** by +2.2% over pd_prio_go+ngram | 已判出 | 885351 |
| v1 tight @99% | 2.79 | <3 (n/a) | 3.28 (+17.6%) | 3.00 (+7.5%) | **chunk4096+ngram** by >+9.3% over pd_prio_go | 已判出 | 885351 |
| Sarathi P99 TBT<=2T_iter | <2.75 | <3 (n/a) | <2.5 (n/a) | <2.5 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885351 |
| Sarathi P90 TBT<=2T_iter (extra) | <2.75 | <3 (n/a) | <2.5 (n/a) | <2.5 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885351 |
| Sarathi P99 TBT<=3T_iter | <2.75 | <3 (n/a) | <2.5 (n/a) | <2.5 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885351 |
| Sarathi P90 TBT<=3T_iter (extra) | <2.75 | <3 (n/a) | <2.5 (n/a) [token: 2.75] | <2.5 (n/a) [token: 2.75] | undetermined (bounds overlap / grid too high) | 判不出 | 885351 |
| Sarathi P99 TBT<=5T_iter | <2.75 | <3 (n/a) | <2.5 (n/a) | <2.5 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885351 |
| Sarathi P90 TBT<=5T_iter (extra) | >=3.5 | <3 (n/a) | 3.25 (n/a) [token: 4.25] | <2.5 (n/a) [token: 3.75] | **chunk4096** by +7.7% over chunk4096+ngram | 已判出 | 885351 |
| Sarathi P99 TBT<=10T_iter | <2.75 | 3.12 (>+13.5%) | <2.5 (n/a) | 3.75 (>+36.4%) [token: >=4.5] | **pd_prio_go+ngram** by +20.2% over pd_prio_go | 已判出 | 885351 |
| Sarathi P90 TBT<=10T_iter (extra) | >=3.5 | >=3.75 (n/a) | 4.25 (n/a) [token: >=4.5] | >=4.5 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885351 |
| deadline TBT_slo=2T_iter @90% | <2.75 | <3 (n/a) | <2.5 (n/a) | 3.09 (>+12.4%) | **pd_prio_go+ngram** by >+3.0% over pd_prio_go | 已判出 | 885351 |
| deadline TBT_slo=2T_iter @99% | <2.75 | <3 (n/a) | <2.5 (n/a) | <2.5 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885351 |
| deadline TBT_slo=3T_iter @90% | <2.75 | <3 (n/a) | 2.82 (>+2.5%) [token: 2.85] | 3.30 (>+20.0%) [token: 3.31] | **pd_prio_go+ngram** by >+10.0% over pd_prio_go | 已判出 | 885351 |
| deadline TBT_slo=3T_iter @99% | <2.75 | <3 (n/a) | <2.5 (n/a) | 2.67 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885351 |
| deadline TBT_slo=5T_iter @90% | <2.75 | <3 (n/a) | 3.17 (>+15.3%) | 4.02 (>+46.2%) | **pd_prio_go+ngram** by +26.8% over chunk4096+ngram | 已判出 | 885351 |
| deadline TBT_slo=5T_iter @99% | <2.75 | <3 (n/a) | <2.5 (n/a) | 3.00 (>+9.1%) | **pd_prio_go+ngram** by >+0.0% over pd_prio_go | 已判出 | 885351 |
| joint @90% | <2.75 | <3 (n/a) | <2.5 (n/a) | <2.5 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885351 |
| joint @99% | <2.75 | <3 (n/a) | <2.5 (n/a) | <2.5 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885351 |

attainment per offered rate (req/s), v1 tight / deadline k=3 / joint:

- chunk4096 (885351): r2.75: 1.00 / 0.58 / 0.00; r3: 0.94 / 0.28 / 0.00; r3.25: 0.80 / 0.23 / 0.00; r3.5: 0.65 / 0.11 / 0.00
- pd_prio_go (885351): r3: 0.98 / 0.60 / 0.00; r3.25: 0.97 / 0.29 / 0.00; r3.5: 0.86 / 0.25 / 0.00; r3.75: 0.88 / 0.14 / 0.00
- chunk4096+ngram (885351): r2.5: 1.00 / 0.95 / 0.00; r3: 1.00 / 0.87 / 0.00; r3.5: 0.98 / 0.67 / 0.00; r4: 0.98 / 0.48 / 0.00; r4.5: 0.65 / 0.24 / 0.00
- pd_prio_go+ngram (885351): r2.5: 1.00 / 1.00 / 0.00; r3: 0.99 / 0.98 / 0.00; r3.5: 0.92 / 0.85 / 0.00; r4: 0.92 / 0.84 / 0.00; r4.5: 0.48 / 0.41 / 0.00

### (c) Poisson overlap A/B, FINAL v3 (pyhook41; job 885371)

job ids: mixed4096 885371; pd_prio_g 885371; pd_prio_go 885371

| SLO family | mixed4096 | pd_prio_g | pd_prio_go | winner among the same-job arms (margin vs runner-up) | 判定 | jobs |
|--|--:|--:|--:|--|--|--|
| v1 tight @90% | 3.33 | 3.45 (+3.6%) | 3.49 (+4.8%) | tie (<2%): pd_prio_go +1.2% over pd_prio_g | 已判出 | 885371 |
| v1 tight @99% | 3.04 | 3.06 (+0.7%) | <3 (<-1.3%) | tie (<2%): pd_prio_g +0.7% over mixed4096 | 已判出 | 885371 |
| Sarathi P99 TBT<=2T_iter | <3 | <3 (n/a) | <3 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885371 |
| Sarathi P90 TBT<=2T_iter (extra) | <3 | <3 (n/a) | <3 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885371 |
| Sarathi P99 TBT<=3T_iter | <3 | <3 (n/a) | <3 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885371 |
| Sarathi P90 TBT<=3T_iter (extra) | <3 | <3 (n/a) | <3 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885371 |
| Sarathi P99 TBT<=5T_iter | <3 | <3 (n/a) | <3 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885371 |
| Sarathi P90 TBT<=5T_iter (extra) | <3 | <3 (n/a) | <3 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885371 |
| Sarathi P99 TBT<=10T_iter | <3 | 3.12 (>+4.0%) | 3.12 (>+4.0%) | tie (<2%): pd_prio_go +0.0% over pd_prio_g | 已判出 | 885371 |
| Sarathi P90 TBT<=10T_iter (extra) | 3.12 | 3.62 (+16.0%) | >=3.75 (>=+20.2%) | **pd_prio_go** by +3.6% over pd_prio_g | 已判出 | 885371 |
| deadline TBT_slo=2T_iter @90% | <3 | <3 (n/a) | <3 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885371 |
| deadline TBT_slo=2T_iter @99% | <3 | <3 (n/a) | <3 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885371 |
| deadline TBT_slo=3T_iter @90% | <3 | <3 (n/a) | <3 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885371 |
| deadline TBT_slo=3T_iter @99% | <3 | <3 (n/a) | <3 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885371 |
| deadline TBT_slo=5T_iter @90% | <3 | <3 (n/a) | 3.07 (>+2.3%) | **pd_prio_go** by >+2.3% over mixed4096 | 已判出 | 885371 |
| deadline TBT_slo=5T_iter @99% | <3 | <3 (n/a) | <3 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885371 |
| joint @90% | <3 | <3 (n/a) | <3 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885371 |
| joint @99% | <3 | <3 (n/a) | <3 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885371 |

attainment per offered rate (req/s), v1 tight / deadline k=3 / joint:

- mixed4096 (885371): r3: 1.00 / 0.53 / 0.00; r3.25: 0.94 / 0.26 / 0.00; r3.5: 0.82 / 0.17 / 0.00; r3.75: 0.68 / 0.07 / 0.00
- pd_prio_g (885371): r3: 0.99 / 0.53 / 0.00; r3.25: 0.98 / 0.25 / 0.00; r3.5: 0.88 / 0.18 / 0.00; r3.75: 0.86 / 0.08 / 0.00
- pd_prio_go (885371): r3: 0.99 / 0.65 / 0.00; r3.25: 0.98 / 0.33 / 0.00; r3.5: 0.90 / 0.30 / 0.00; r3.75: 0.91 / 0.18 / 0.00

### (a) Poisson, native SGLang PD on one GPU, FINAL v3 (pyhook41; job 885393)

job ids: mixed4096 885393; pd_prio_go 885393; native_pd_timeslice 885393; native_pd_mps50 885393

| SLO family | mixed4096 | pd_prio_go | native_pd_timeslice | native_pd_mps50 | winner among the same-job arms (margin vs runner-up) | 判定 | jobs |
|--|--:|--:|--:|--:|--|--|--|
| v1 tight @90% | 15.51 | 12.76 (-17.7%) | 6.32 (-59.3%) | 8.08 (-47.9%) | **mixed4096** by +21.6% over pd_prio_go | 已判出 | 885393 |
| v1 tight @99% | 15.05 | 10.50 (-30.2%) | 2.50 (-83.4%) | 3.36 (-77.7%) | **mixed4096** by +43.3% over pd_prio_go | 已判出 | 885393 |
| Sarathi P99 TBT<=2T_iter | <1 [token: 1.75] | <1 (n/a) | <1 (n/a) | <1 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885393 |
| Sarathi P90 TBT<=2T_iter (extra) | 3.75 | 3.75 (+0.0%) | 3.00 (-20.0%) | 1.75 (-53.3%) | tie (<2%): pd_prio_go +0.0% over mixed4096 | 已判出 | 885393 |
| Sarathi P99 TBT<=3T_iter | 1.75 | 3.75 (+114.3%) | 1.75 (+0.0%) | 3.00 (+71.4%) | **pd_prio_go** by +25.0% over native_pd_mps50 | 已判出 | 885393 |
| Sarathi P90 TBT<=3T_iter (extra) | 11.00 | 3.75 (-65.9%) | 4.25 (-61.4%) | 4.25 (-61.4%) | **mixed4096** by +158.8% over native_pd_timeslice | 已判出 | 885393 |
| Sarathi P99 TBT<=5T_iter | 1.75 | 9.50 (+442.9%) | 4.25 (+142.9%) | 9.00 (+414.3%) | **pd_prio_go** by +5.6% over native_pd_mps50 | 已判出 | 885393 |
| Sarathi P90 TBT<=5T_iter (extra) | 11.00 | 11.50 (+4.5%) | 5.75 (-47.7%) | 11.00 (+0.0%) | **pd_prio_go** by +4.5% over mixed4096 | 已判出 | 885393 |
| Sarathi P99 TBT<=10T_iter | 11.00 | >=15 (>=+36.4%) | >=12 (>=+9.1%) | >=12 (>=+9.1%) | undetermined (bounds overlap / grid too high) | 判不出 | 885393 |
| Sarathi P90 TBT<=10T_iter (extra) | 14.50 | >=15 (>=+3.4%) | >=12 (n/a) | >=12 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 885393 |
| deadline TBT_slo=2T_iter @90% | 3.03 | 3.24 (+6.9%) | 2.73 (-9.9%) | 2.50 (-17.5%) | **pd_prio_go** by +6.9% over mixed4096 | 已判出 | 885393 |
| deadline TBT_slo=2T_iter @99% | 2.55 | 2.57 (+0.8%) | 1.50 (-41.2%) | 1.15 (-54.9%) | tie (<2%): pd_prio_go +0.8% over mixed4096 | 已判出 | 885393 |
| deadline TBT_slo=3T_iter @90% | 7.20 | 8.29 (+15.1%) | 5.07 (-29.6%) | 5.17 (-28.2%) | **pd_prio_go** by +15.1% over mixed4096 | 已判出 | 885393 |
| deadline TBT_slo=3T_iter @99% | 5.22 | 7.25 (+38.9%) | 2.79 (-46.6%) | 3.76 (-28.0%) | **pd_prio_go** by +38.9% over mixed4096 | 已判出 | 885393 |
| deadline TBT_slo=5T_iter @90% | 10.54 | 12.41 (+17.7%) | 8.34 (-20.9%) | 8.36 (-20.7%) | **pd_prio_go** by +17.7% over mixed4096 | 已判出 | 885393 |
| deadline TBT_slo=5T_iter @99% | 8.25 | 11.11 (+34.7%) | 5.41 (-34.4%) | 4.63 (-43.9%) | **pd_prio_go** by +34.7% over mixed4096 | 已判出 | 885393 |
| joint @90% | 1.15 | 8.30 (+621.7%) | 3.60 (+213.0%) | 8.04 (+599.1%) | **pd_prio_go** by +3.2% over native_pd_mps50 | 已判出 | 885393 |
| joint @99% | 1.02 | 8.03 (+687.3%) | 2.50 (+145.1%) | 3.36 (+229.4%) | **pd_prio_go** by +139.0% over native_pd_mps50 | 已判出 | 885393 |

attainment per offered rate (req/s), v1 tight / deadline k=3 / joint:

- mixed4096 (885393): r1: 1.00 / 1.00 / 1.00; r2.5: 1.00 / 1.00 / 0.00; r5: 1.00 / 1.00 / 0.00; r8: 1.00 / 0.86 / 0.00; r14: 1.00 / 0.01 / 0.00; r15: 1.00 / 0.00 / 0.00; r16: 0.81 / 0.00 / 0.00; r17: 0.69 / 0.00 / 0.00; r18: 0.39 / 0.00 / 0.00
- pd_prio_go (885393): r1: 1.00 / 1.00 / 1.00; r2.5: 1.00 / 1.00 / 1.00; r5: 1.00 / 1.00 / 1.00; r8: 1.00 / 0.99 / 1.00; r11: 0.99 / 0.09 / 0.00; r12: 0.96 / 0.04 / 0.00; r13: 0.88 / 0.02 / 0.00; r14: 0.85 / 0.01 / 0.00; r15: 0.73 / 0.01 / 0.00
- native_pd_timeslice (885393): r1: 1.00 / 1.00 / 1.00; r2.5: 0.99 / 0.99 / 0.99; r3.5: 0.96 / 0.98 / 0.96; r5: 0.96 / 0.93 / 0.00; r6.5: 0.89 / 0.32 / 0.00; r8: 0.89 / 0.16 / 0.00; r10: 0.70 / 0.02 / 0.00; r12: 0.55 / 0.00 / 0.00
- native_pd_mps50 (885393): r1: 1.00 / 1.00 / 1.00; r2.5: 1.00 / 1.00 / 1.00; r3.5: 0.99 / 1.00 / 0.99; r5: 0.95 / 0.95 / 0.95; r6.5: 0.93 / 0.50 / 0.93; r8: 0.92 / 0.40 / 0.92; r10: 0.49 / 0.03 / 0.00; r12: 0.29 / 0.01 / 0.00

### (c) Poisson, native SGLang PD on one GPU, FINAL v3 (pyhook41; job 885394)

job ids: mixed4096 885394; pd_prio_go 885394; native_pd_timeslice 885394; native_pd_mps50 885394+885482

| SLO family | mixed4096 | pd_prio_go | native_pd_timeslice | native_pd_mps50 | winner among the same-job arms (margin vs runner-up) | 判定 | jobs |
|--|--:|--:|--:|--:|--|--|--|
| v1 tight @90% | 3.25 | 3.57 (+9.8%) | 1.79 (-44.9%) | 1.78 (-45.2%) | **pd_prio_go** by +9.8% over mixed4096 | 已判出 | 885394／885394+885482 |
| v1 tight @99% | 3.03 | 2.17 (-28.4%) | 0.65 (-78.5%) | 0.62 (-79.5%) | **mixed4096** by +39.6% over pd_prio_go | 已判出 | 885394／885394+885482 |
| Sarathi P99 TBT<=2T_iter | 0.75 [token: <0.5] | <0.5 (<-33.3%) | <0.5 (<-33.3%) | <0.5 (<-33.3%) | **mixed4096** by >+50.0% over pd_prio_go | 已判出 | 885394／885394+885482 |
| Sarathi P90 TBT<=2T_iter (extra) | 1.38 | 0.75 (-45.7%) | 0.75 (-45.7%) | 0.75 (-45.7%) | **mixed4096** by +84.0% over pd_prio_go | 已判出 | 885394／885394+885482 |
| Sarathi P99 TBT<=3T_iter | 0.75 | <0.5 (<-33.3%) | <0.5 (<-33.3%) [token: 0.75] | 1.12 (+49.3%) | **native_pd_mps50** by +49.3% over mixed4096 | 已判出 | 885394／885394+885482 |
| Sarathi P90 TBT<=3T_iter (extra) | 2.38 | 1.38 (-42.0%) | 1.50 (-37.0%) | 2.00 (-16.0%) | **mixed4096** by +19.0% over native_pd_mps50 | 已判出 | 885394／885394+885482 |
| Sarathi P99 TBT<=5T_iter | 0.75 | 1.38 (+84.0%) [token: 2.38] | 1.50 (+100.0%) | 2.00 (+166.7%) | **native_pd_mps50** by +33.3% over native_pd_timeslice | 已判出 | 885394／885394+885482 |
| Sarathi P90 TBT<=5T_iter (extra) | 2.38 | 2.38 (+0.0%) | 2.62 (+10.1%) | 2.62 (+10.1%) | tie (<2%): native_pd_mps50 +0.0% over native_pd_timeslice | 已判出 | 885394／885394+885482 |
| Sarathi P99 TBT<=10T_iter | 0.75 | 3.25 (+333.3%) | 2.62 (+249.3%) [token: >=3] | 2.62 (+249.3%) | **pd_prio_go** by +24.0% over native_pd_timeslice | 已判出 | 885394／885394+885482 |
| Sarathi P90 TBT<=10T_iter (extra) | 2.38 | 3.75 (+57.6%) | >=3 (>=+26.1%) | 2.62 (+10.1%) | undetermined (bounds overlap / grid too high) | 判不出 | 885394／885394+885482 |
| deadline TBT_slo=2T_iter @90% | 1.80 | 1.83 (+1.7%) | 1.21 (-32.8%) | 1.14 (-36.7%) | tie (<2%): pd_prio_go +1.7% over mixed4096 | 已判出 | 885394／885394+885482 |
| deadline TBT_slo=2T_iter @99% | 1.10 | 1.12 (+1.8%) | 0.59 (-46.4%) | 0.57 (-48.2%) | tie (<2%): pd_prio_go +1.8% over mixed4096 | 已判出 | 885394／885394+885482 |
| deadline TBT_slo=3T_iter @90% | 1.91 | 2.05 (+7.3%) | 1.76 (-7.9%) | 1.78 (-6.8%) | **pd_prio_go** by +7.3% over mixed4096 | 已判出 | 885394／885394+885482 |
| deadline TBT_slo=3T_iter @99% | 1.23 | 1.78 (+44.7%) | 0.65 (-47.2%) | 0.62 (-49.6%) | **pd_prio_go** by +44.7% over mixed4096 | 已判出 | 885394／885394+885482 |
| deadline TBT_slo=5T_iter @90% | 2.22 | 2.92 (+31.5%) | 1.81 (-18.5%) | 1.79 (-19.4%) | **pd_prio_go** by +31.5% over mixed4096 | 已判出 | 885394／885394+885482 |
| deadline TBT_slo=5T_iter @99% | 1.80 | 1.87 (+3.9%) | 0.75 (-58.3%) | 0.69 (-61.7%) | **pd_prio_go** by +3.9% over mixed4096 | 已判出 | 885394／885394+885482 |
| joint @90% | 0.55 | 1.07 (+94.5%) [token: 1.88] | 1.28 (+132.7%) | 1.76 (+220.0%) | **native_pd_mps50** by +37.5% over native_pd_timeslice | 已判出 | 885394／885394+885482 |
| joint @99% | 0.51 | 1.01 (+98.0%) [token: 1.76] | 0.65 (+27.5%) | 0.62 (+21.6%) | **pd_prio_go** by +55.4% over native_pd_timeslice | 已判出 | 885394／885394+885482 |

attainment per offered rate (req/s), v1 tight / deadline k=3 / joint:

- mixed4096 (885394): r0.5: 1.00 / 1.00 / 1.00; r1: 1.00 / 1.00 / 0.00; r1.75: 1.00 / 0.97 / 0.00; r3: 1.00 / 0.45 / 0.00; r3.5: 0.80 / 0.24 / 0.00; r4: 0.58 / 0.01 / 0.00
- pd_prio_go (885394): r0.5: 1.00 / 1.00 / 1.00; r1: 1.00 / 1.00 / 1.00; r1.75: 1.00 / 1.00 / 0.00; r3: 0.97 / 0.58 / 0.00; r3.5: 0.94 / 0.29 / 0.00; r4: 0.67 / 0.04 / 0.00
- native_pd_timeslice (885394): r0.5: 1.00 / 1.00 / 1.00; r1: 0.97 / 0.97 / 0.97; r1.25: 0.97 / 0.98 / 0.97; r1.75: 0.91 / 0.91 / 0.00; r2.25: 0.72 / 0.60 / 0.00; r3: 0.47 / 0.14 / 0.00
- native_pd_mps50 (885394+885482): r0.5: 1.00 / 1.00 / 1.00; r1: 0.96 / 0.96 / 0.96; r1.25: 0.99 / 0.99 / 0.99; r1.75: 0.92 / 0.93 / 0.92; r2.25: 0.53 / 0.49 / 0.00; r3: 0.13 / 0.10 / 0.00

### (a) Poisson, FINAL v2 (pyhook41; job 869840, low+v1 grid)

> [!warning] 本節的 mixed4096+EAGLE3 臂無效、已移除：兩個 job 落在同一節點，隨機選到同一個 port 31383，(a) 的 mixed4096+EAGLE3 server 沒綁上，它的 bench 流量打到 (d) 的 pd_prio_go server。其餘三臂有效。

> [!superseded] 本節被 FINAL v3 (a) 取代（同組態、同節點四臂重跑，job ID＋GPU 序號決定且先檢查／保留的 port）。保留作稽核。

job ids: mixed4096 869840; pd_prio_go 869840; pd_prio_go+EAGLE3 869840

| SLO family | mixed4096 | pd_prio_go | pd_prio_go+EAGLE3 | winner among the same-job arms (margin vs runner-up) | 判定 | jobs |
|--|--:|--:|--:|--|--|--|
| v1 tight @90% | 15.47 | 12.87 (-16.8%) | 13.83 (-10.6%) | **mixed4096** by +11.9% over pd_prio_go+EAGLE3 | 已判出 | 869840 |
| v1 tight @99% | 15.05 | 10.73 (-28.7%) | 8.58 (-43.0%) | **mixed4096** by +40.3% over pd_prio_go | 已判出 | 869840 |
| Sarathi P99 TBT<=2T_iter | <1 [token: 1.75] | <1 (n/a) | <1 (n/a) [token: 1.75] | undetermined (bounds overlap / grid too high) | 判不出 | 869840 |
| Sarathi P90 TBT<=2T_iter (extra) | 3.75 | 3.75 (+0.0%) | 1.75 (-53.3%) [token: 6.50] | tie (<2%): pd_prio_go +0.0% over mixed4096 | 已判出 | 869840 |
| Sarathi P99 TBT<=3T_iter | 1.75 | 3.75 (+114.3%) | 1.75 (+0.0%) [token: 3.75] | **pd_prio_go** by +114.3% over mixed4096 | 已判出 | 869840 |
| Sarathi P90 TBT<=3T_iter (extra) | 11.00 | 3.75 (-65.9%) | 3.75 (-65.9%) [token: 11.00] | **mixed4096** by +193.3% over pd_prio_go | 已判出 | 869840 |
| Sarathi P99 TBT<=5T_iter | 1.75 | 9.50 (+442.9%) | 6.50 (+271.4%) [token: 11.00] | **pd_prio_go** by +46.2% over pd_prio_go+EAGLE3 | 已判出 | 869840 |
| Sarathi P90 TBT<=5T_iter (extra) | 11.00 | 11.50 (+4.5%) | 11.00 (+0.0%) [token: 17.00] | **pd_prio_go** by +4.5% over mixed4096 | 已判出 | 869840 |
| Sarathi P99 TBT<=10T_iter | 11.00 | >=15 (>=+36.4%) | 17.00 (+54.5%) | undetermined (bounds overlap / grid too high) | 判不出 | 869840 |
| Sarathi P90 TBT<=10T_iter (extra) | 14.50 | >=15 (>=+3.4%) | 19.00 (+31.0%) | undetermined (bounds overlap / grid too high) | 判不出 | 869840 |
| deadline TBT_slo=2T_iter @90% | 3.01 | 3.24 (+7.6%) | 8.85 (+194.0%) [token: 8.88] | **pd_prio_go+EAGLE3** by +173.1% over pd_prio_go | 已判出 | 869840 |
| deadline TBT_slo=2T_iter @99% | 2.55 | 2.57 (+0.8%) | 6.50 (+154.9%) | **pd_prio_go+EAGLE3** by +152.9% over pd_prio_go | 已判出 | 869840 |
| deadline TBT_slo=3T_iter @90% | 7.43 | 8.32 (+12.0%) | 10.34 (+39.2%) [token: 10.41] | **pd_prio_go+EAGLE3** by +24.3% over pd_prio_go | 已判出 | 869840 |
| deadline TBT_slo=3T_iter @99% | 5.24 | 8.02 (+53.1%) | 8.23 (+57.1%) [token: 8.24] | **pd_prio_go+EAGLE3** by +2.6% over pd_prio_go | 已判出 | 869840 |
| deadline TBT_slo=5T_iter @90% | 10.56 | 12.49 (+18.3%) | 14.36 (+36.0%) [token: 14.39] | **pd_prio_go+EAGLE3** by +15.0% over pd_prio_go | 已判出 | 869840 |
| deadline TBT_slo=5T_iter @99% | 8.26 | 11.13 (+34.7%) | 8.92 (+8.0%) [token: 8.94] | **pd_prio_go** by +24.8% over pd_prio_go+EAGLE3 | 已判出 | 869840 |
| joint @90% | 1.15 | 8.30 (+621.7%) | 5.30 (+360.9%) [token: 8.60] | **pd_prio_go** by +56.6% over pd_prio_go+EAGLE3 | 已判出 | 869840 |
| joint @99% | 1.02 | 8.03 (+687.3%) | 5.03 (+393.1%) [token: 8.06] | **pd_prio_go** by +59.6% over pd_prio_go+EAGLE3 | 已判出 | 869840 |

attainment per offered rate (req/s), v1 tight / deadline k=3 / joint:

- mixed4096 (869840): r1: 1.00 / 1.00 / 1.00; r2.5: 1.00 / 1.00 / 0.00; r5: 1.00 / 1.00 / 0.00; r8: 1.00 / 0.88 / 0.00; r14: 1.00 / 0.01 / 0.00; r15: 1.00 / 0.00 / 0.00; r16: 0.79 / 0.00 / 0.00; r17: 0.69 / 0.00 / 0.00; r18: 0.35 / 0.00 / 0.00
- pd_prio_go (869840): r1: 1.00 / 1.00 / 1.00; r2.5: 1.00 / 1.00 / 1.00; r5: 1.00 / 1.00 / 1.00; r8: 1.00 / 1.00 / 1.00; r11: 0.99 / 0.10 / 0.00; r12: 0.96 / 0.04 / 0.00; r13: 0.89 / 0.02 / 0.00; r14: 0.86 / 0.01 / 0.00; r15: 0.74 / 0.01 / 0.00
- pd_prio_go+EAGLE3 (869840): r1: 1.00 / 1.00 / 1.00; r2.5: 1.00 / 1.00 / 1.00; r5: 1.00 / 1.00 / 1.00; r8: 1.00 / 1.00 / 0.00; r14: 0.90 / 0.74 / 0.00; r16: 0.71 / 0.36 / 0.00; r18: 0.41 / 0.13 / 0.00; r20: 0.13 / 0.04 / 0.00; r22: 0.04 / 0.02 / 0.00

### (d) Poisson, FINAL v2 (pyhook41; job 869841, low+v1 grid)

> [!warning] 本節的 pd_prio_go 臂無效、已移除：兩個 job 落在同一節點，隨機選到同一個 port 31383，(a) 的 mixed4096+EAGLE3 server 沒綁上，它的 bench 流量打到 (d) 的 pd_prio_go server。其餘三臂有效。

> [!superseded] 本節被 FINAL v3 (d) 取代（同組態、同節點四臂重跑，job ID＋GPU 序號決定且先檢查／保留的 port）。保留作稽核。

job ids: mixed4096 869841; mixed4096+EAGLE3 869841; pd_prio_go+EAGLE3 869841

| SLO family | mixed4096 | mixed4096+EAGLE3 | pd_prio_go+EAGLE3 | winner among the same-job arms (margin vs runner-up) | 判定 | jobs |
|--|--:|--:|--:|--|--|--|
| v1 tight @90% | 8.31 | 7.94 (-4.5%) | 7.72 (-7.1%) | **mixed4096** by +4.7% over mixed4096+EAGLE3 | 已判出 | 869841 |
| v1 tight @99% | 1.00 | 1.00 (+0.0%) | 3.60 (+260.0%) | **pd_prio_go+EAGLE3** by +260.0% over mixed4096 | 已判出 | 869841 |
| Sarathi P99 TBT<=2T_iter | <1 | <1 (n/a) | <1 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 869841 |
| Sarathi P90 TBT<=2T_iter (extra) | 2.50 | <1 (<-60.0%) [token: 3.50] | <1 (<-60.0%) [token: 2.50] | **mixed4096** by >+150.0% over mixed4096+EAGLE3 | 已判出 | 869841 |
| Sarathi P99 TBT<=3T_iter | 2.50 | <1 (<-60.0%) [token: 2.50] | <1 (<-60.0%) [token: 2.50] | **mixed4096** by >+150.0% over mixed4096+EAGLE3 | 已判出 | 869841 |
| Sarathi P90 TBT<=3T_iter (extra) | 5.75 | 4.50 (-21.7%) [token: 7.25] | 3.50 (-39.1%) [token: 7.25] | **mixed4096** by +27.8% over mixed4096+EAGLE3 | 已判出 | 869841 |
| Sarathi P99 TBT<=5T_iter | 2.50 | 2.50 (+0.0%) [token: 4.50] | 1.50 (-40.0%) [token: 4.50] | tie (<2%): mixed4096+EAGLE3 +0.0% over mixed4096 | 已判出 | 869841 |
| Sarathi P90 TBT<=5T_iter (extra) | 7.25 | 7.25 (+0.0%) [token: >=9.5] | 5.75 (-20.7%) [token: >=9.5] | tie (<2%): mixed4096+EAGLE3 +0.0% over mixed4096 | 已判出 | 869841 |
| Sarathi P99 TBT<=10T_iter | 3.50 | 2.50 (-28.6%) [token: 4.50] | 8.75 (+150.0%) [token: >=9.5] | **pd_prio_go+EAGLE3** by +150.0% over mixed4096 | 已判出 | 869841 |
| Sarathi P90 TBT<=10T_iter (extra) | >=9.5 | >=9.5 (n/a) | >=9.5 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 869841 |
| deadline TBT_slo=2T_iter @90% | 2.53 | 3.82 (+51.0%) [token: 3.83] | 4.19 (+65.6%) [token: 4.21] | **pd_prio_go+EAGLE3** by +9.7% over mixed4096+EAGLE3 | 已判出 | 869841 |
| deadline TBT_slo=2T_iter @99% | 1.30 | 1.20 (-7.7%) | 1.43 (+10.0%) [token: 1.50] | **pd_prio_go+EAGLE3** by +10.0% over mixed4096 | 已判出 | 869841 |
| deadline TBT_slo=3T_iter @90% | 4.45 | 5.20 (+16.9%) [token: 5.29] | 6.71 (+50.8%) | **pd_prio_go+EAGLE3** by +29.0% over mixed4096+EAGLE3 | 已判出 | 869841 |
| deadline TBT_slo=3T_iter @99% | 2.50 | 3.00 (+20.0%) | 3.75 (+50.0%) | **pd_prio_go+EAGLE3** by +25.0% over mixed4096+EAGLE3 | 已判出 | 869841 |
| deadline TBT_slo=5T_iter @90% | 5.93 | 7.73 (+30.4%) | >=9.5 (>=+60.2%) | **pd_prio_go+EAGLE3** by +22.9% over mixed4096+EAGLE3 | 已判出 | 869841 |
| deadline TBT_slo=5T_iter @99% | 4.36 | 4.31 (-1.1%) | 6.77 (+55.3%) | **pd_prio_go+EAGLE3** by +55.3% over mixed4096 | 已判出 | 869841 |
| joint @90% | 2.09 | 2.08 (-0.5%) [token: 4.07] | 1.10 (-47.4%) [token: 4.08] | tie (<2%): mixed4096 +0.5% over mixed4096+EAGLE3 | 已判出 | 869841 |
| joint @99% | 1.00 | 1.00 (+0.0%) | 1.01 (+1.0%) [token: 3.60] | tie (<2%): pd_prio_go+EAGLE3 +1.0% over mixed4096 | 已判出 | 869841 |

attainment per offered rate (req/s), v1 tight / deadline k=3 / joint:

- mixed4096 (869841): r1: 0.99 / 1.00 / 0.99; r2: 0.99 / 0.99 / 0.99; r3: 0.99 / 0.99 / 0.00; r4: 0.97 / 0.95 / 0.00; r5: 0.97 / 0.83 / 0.00; r6.5: 0.95 / 0.39 / 0.00; r8: 0.91 / 0.04 / 0.00; r9.5: 0.87 / 0.01 / 0.00
- mixed4096+EAGLE3 (869841): r1: 0.99 / 1.00 / 0.99; r2: 0.98 / 0.99 / 0.98; r3: 0.99 / 0.99 / 0.00; r4: 0.96 / 0.96 / 0.00; r5: 0.96 / 0.91 / 0.00; r6.5: 0.94 / 0.87 / 0.00; r8: 0.90 / 0.71 / 0.00; r9.5: 0.86 / 0.56 / 0.00
- pd_prio_go+EAGLE3 (869841): r1: 1.00 / 1.00 / 1.00; r2: 1.00 / 1.00 / 0.00; r3: 1.00 / 1.00 / 0.00; r4: 0.98 / 0.99 / 0.00; r5: 0.98 / 0.96 / 0.00; r6.5: 0.96 / 0.92 / 0.00; r8: 0.89 / 0.78 / 0.00; r9.5: 0.82 / 0.65 / 0.00

### (a) Poisson, FINAL (job 866940, low+v1 grid)

> [!superseded] 本節（除 FINAL v2 無效的那一臂外）被 FINAL v2 (a)（pyhook41）取代：pyhook40 在 (a) 有兩個問題（只有短 prompt 也判成切 chunk 模式；中間 chunk 提早送出擋住短 prompt）。保留作稽核。

job ids: mixed4096 866940; mixed4096+EAGLE3 866940; pd_prio_go 866940; pd_prio_go+EAGLE3 866940

| SLO family | mixed4096 | mixed4096+EAGLE3 | pd_prio_go | pd_prio_go+EAGLE3 | winner among the same-job arms (margin vs runner-up) | 判定 | jobs |
|--|--:|--:|--:|--:|--|--|--|
| v1 tight @90% | 15.49 | 18.36 (+18.5%) | 12.08 (-22.0%) | 11.31 (-27.0%) | **mixed4096+EAGLE3** by +18.5% over mixed4096 | 已判出 | 866940 |
| v1 tight @99% | 15.05 | 18.01 (+19.7%) | 8.62 (-42.7%) | 8.33 (-44.7%) | **mixed4096+EAGLE3** by +19.7% over mixed4096 | 已判出 | 866940 |
| Sarathi P99 TBT<=2T_iter | <1 [token: 1.75] | <1 (n/a) [token: 1.75] | <1 (n/a) | <1 (n/a) [token: 1.75] | undetermined (bounds overlap / grid too high) | 判不出 | 866940 |
| Sarathi P90 TBT<=2T_iter (extra) | 3.75 | 1.75 (-53.3%) [token: 3.75] | 3.75 (+0.0%) | 1.75 (-53.3%) [token: 6.50] | tie (<2%): pd_prio_go +0.0% over mixed4096 | 已判出 | 866940 |
| Sarathi P99 TBT<=3T_iter | 1.75 | <1 (<-42.9%) [token: 3.75] | 3.75 (+114.3%) | 1.75 (+0.0%) [token: 3.75] | **pd_prio_go** by +114.3% over mixed4096 | 已判出 | 866940 |
| Sarathi P90 TBT<=3T_iter (extra) | 11.00 | 6.50 (-40.9%) [token: 12.50] | 3.75 (-65.9%) | 3.75 (-65.9%) [token: 11.00] | **mixed4096** by +69.2% over mixed4096+EAGLE3 | 已判出 | 866940 |
| Sarathi P99 TBT<=5T_iter | 1.75 | 1.75 (+0.0%) [token: 3.75] | 9.50 (+442.9%) | 6.50 (+271.4%) [token: 11.00] | **pd_prio_go** by +46.2% over pd_prio_go+EAGLE3 | 已判出 | 866940 |
| Sarathi P90 TBT<=5T_iter (extra) | 11.00 | 6.50 (-40.9%) [token: 12.50] | 11.50 (+4.5%) | 11.00 (+0.0%) [token: 17.00] | **pd_prio_go** by +4.5% over mixed4096 | 已判出 | 866940 |
| Sarathi P99 TBT<=10T_iter | 11.00 | 12.50 (+13.6%) | >=15 (>=+36.4%) | 17.00 (+54.5%) | undetermined (bounds overlap / grid too high) | 判不出 | 866940 |
| Sarathi P90 TBT<=10T_iter (extra) | 14.50 | 12.50 (-13.8%) [token: 17.50] | >=15 (>=+3.4%) | 19.00 (+31.0%) [token: 21.00] | undetermined (bounds overlap / grid too high) | 判不出 | 866940 |
| deadline TBT_slo=2T_iter @90% | 3.01 | 8.70 (+189.0%) | 3.26 (+8.3%) | 8.91 (+196.0%) [token: 8.94] | **pd_prio_go+EAGLE3** by +2.4% over mixed4096+EAGLE3 | 已判出 | 866940 |
| deadline TBT_slo=2T_iter @99% | 2.55 | 5.86 (+129.8%) | 2.58 (+1.2%) | 7.25 (+184.3%) | **pd_prio_go+EAGLE3** by +23.7% over mixed4096+EAGLE3 | 已判出 | 866940 |
| deadline TBT_slo=3T_iter @90% | 7.09 | 9.09 (+28.2%) | 8.31 (+17.2%) | 10.36 (+46.1%) [token: 10.42] | **pd_prio_go+EAGLE3** by +14.0% over mixed4096+EAGLE3 | 已判出 | 866940 |
| deadline TBT_slo=3T_iter @99% | 5.21 | 8.11 (+55.7%) | 8.01 (+53.7%) | 8.24 (+58.2%) | tie (<2%): pd_prio_go+EAGLE3 +1.6% over mixed4096+EAGLE3 | 已判出 | 866940 |
| deadline TBT_slo=5T_iter @90% | 10.20 | 11.63 (+14.0%) [token: 11.69] | 12.12 (+18.8%) | 12.41 (+21.7%) [token: 12.48] | **pd_prio_go+EAGLE3** by +2.4% over pd_prio_go | 已判出 | 866940 |
| deadline TBT_slo=5T_iter @99% | 8.22 | 8.36 (+1.7%) [token: 8.37] | 8.77 (+6.7%) | 8.44 (+2.7%) [token: 8.45] | **pd_prio_go** by +3.9% over pd_prio_go+EAGLE3 | 已判出 | 866940 |
| joint @90% | 1.15 | 1.15 (+0.0%) [token: 2.75] | 8.30 (+621.7%) | 5.30 (+360.9%) [token: 8.60] | **pd_prio_go** by +56.6% over pd_prio_go+EAGLE3 | 已判出 | 866940 |
| joint @99% | 1.02 | 1.02 (+0.0%) [token: 2.52] | 8.03 (+687.3%) | 5.03 (+393.1%) [token: 8.06] | **pd_prio_go** by +59.6% over pd_prio_go+EAGLE3 | 已判出 | 866940 |

attainment per offered rate (req/s), v1 tight / deadline k=3 / joint:

- mixed4096 (866940): r1: 1.00 / 1.00 / 1.00; r2.5: 1.00 / 1.00 / 0.00; r5: 1.00 / 1.00 / 0.00; r8: 1.00 / 0.86 / 0.00; r14: 1.00 / 0.01 / 0.00; r15: 1.00 / 0.00 / 0.00; r16: 0.80 / 0.00 / 0.00; r17: 0.64 / 0.00 / 0.00; r18: 0.32 / 0.00 / 0.00
- mixed4096+EAGLE3 (866940): r1: 1.00 / 1.00 / 1.00; r2.5: 1.00 / 1.00 / 0.00; r5: 1.00 / 1.00 / 0.00; r8: 1.00 / 1.00 / 0.00; r17: 1.00 / 0.17 / 0.00; r18: 0.99 / 0.05 / 0.00; r19: 0.73 / 0.02 / 0.00; r20: 0.62 / 0.01 / 0.00; r21: 0.26 / 0.00 / 0.00
- pd_prio_go (866940): r1: 1.00 / 1.00 / 1.00; r2.5: 1.00 / 1.00 / 1.00; r5: 1.00 / 1.00 / 1.00; r8: 1.00 / 0.99 / 1.00; r11: 0.95 / 0.09 / 0.00; r12: 0.92 / 0.04 / 0.00; r13: 0.72 / 0.02 / 0.00; r14: 0.74 / 0.01 / 0.00; r15: 0.47 / 0.01 / 0.00
- pd_prio_go+EAGLE3 (866940): r1: 1.00 / 1.00 / 1.00; r2.5: 1.00 / 1.00 / 1.00; r5: 1.00 / 1.00 / 1.00; r8: 1.00 / 1.00 / 0.00; r14: 0.82 / 0.75 / 0.00; r16: 0.53 / 0.35 / 0.00; r18: 0.14 / 0.07 / 0.00; r20: 0.05 / 0.04 / 0.00; r22: 0.03 / 0.02 / 0.00

### (b) Poisson, FINAL (job 866941, low+v1 grid)

job ids: mixed4096 866941; mixed4096+EAGLE3 866941; pd_prio_go 866941; pd_prio_go+EAGLE3 866941

| SLO family | mixed4096 | mixed4096+EAGLE3 | pd_prio_go | pd_prio_go+EAGLE3 | winner among the same-job arms (margin vs runner-up) | 判定 | jobs |
|--|--:|--:|--:|--:|--|--|--|
| v1 tight @90% | 24.43 | 29.98 (+22.7%) | 20.87 (-14.6%) | 19.95 (-18.3%) | **mixed4096+EAGLE3** by +22.7% over mixed4096 | 已判出 | 866941 |
| v1 tight @99% | 24.03 | 28.12 (+17.0%) | 16.86 (-29.8%) | 15.67 (-34.8%) | **mixed4096+EAGLE3** by +17.0% over mixed4096 | 已判出 | 866941 |
| Sarathi P99 TBT<=2T_iter | <2 | <2 (n/a) | <2 (n/a) | <2 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 866941 |
| Sarathi P90 TBT<=2T_iter (extra) | 3.50 | <2 (<-42.9%) [token: 3.50] | 3.50 (+0.0%) | <2 (<-42.9%) [token: 3.50] | tie (<2%): pd_prio_go +0.0% over mixed4096 | 已判出 | 866941 |
| Sarathi P99 TBT<=3T_iter | <2 | <2 (n/a) [token: 7.00] | 3.50 (>+75.0%) | <2 (n/a) [token: 3.50] | **pd_prio_go** by >+75.0% over mixed4096 | 已判出 | 866941 |
| Sarathi P90 TBT<=3T_iter (extra) | 11.50 | 7.00 (-39.1%) [token: 11.50] | 7.00 (-39.1%) | 7.00 (-39.1%) | **mixed4096** by +64.3% over mixed4096+EAGLE3 | 已判出 | 866941 |
| Sarathi P99 TBT<=5T_iter | 11.50 | 7.00 (-39.1%) | 16.00 (+39.1%) | 11.50 (+0.0%) [token: 15.00] | **pd_prio_go** by +39.1% over mixed4096 | 已判出 | 866941 |
| Sarathi P90 TBT<=5T_iter (extra) | 18.00 | 11.50 (-36.1%) [token: 20.00] | 19.00 (+5.6%) | 15.00 (-16.7%) [token: 26.50] | **pd_prio_go** by +5.6% over mixed4096 | 已判出 | 866941 |
| Sarathi P99 TBT<=10T_iter | 27.00 | 20.00 (-25.9%) [token: 27.00] | >=26 (n/a) | 20.50 (-24.1%) [token: >=28] | undetermined (bounds overlap / grid too high) | 判不出 | 866941 |
| Sarathi P90 TBT<=10T_iter (extra) | >=30 | 29.00 (n/a) [token: >=34] | >=26 (n/a) | >=28 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 866941 |
| deadline TBT_slo=2T_iter @90% | 2.32 | 7.05 (+203.9%) [token: 7.10] | 2.31 (-0.4%) | 6.33 (+172.8%) [token: 6.36] | **mixed4096+EAGLE3** by +11.4% over pd_prio_go+EAGLE3 | 已判出 | 866941 |
| deadline TBT_slo=2T_iter @99% | 2.03 | 3.00 (+47.8%) | 2.03 (+0.0%) | 2.60 (+28.1%) | **mixed4096+EAGLE3** by +15.4% over pd_prio_go+EAGLE3 | 已判出 | 866941 |
| deadline TBT_slo=3T_iter @90% | 9.85 | 15.20 (+54.3%) [token: 15.21] | 9.57 (-2.8%) | 15.94 (+61.8%) [token: 16.01] | **pd_prio_go+EAGLE3** by +4.9% over mixed4096+EAGLE3 | 已判出 | 866941 |
| deadline TBT_slo=3T_iter @99% | 9.08 | 12.75 (+40.4%) | 9.06 (-0.2%) | 10.36 (+14.1%) | **mixed4096+EAGLE3** by +23.1% over pd_prio_go+EAGLE3 | 已判出 | 866941 |
| deadline TBT_slo=5T_iter @90% | 22.27 | 26.18 (+17.6%) [token: 26.21] | 20.41 (-8.4%) | 26.32 (+18.2%) [token: 26.45] | tie (<2%): pd_prio_go+EAGLE3 +0.5% over mixed4096+EAGLE3 | 已判出 | 866941 |
| deadline TBT_slo=5T_iter @99% | 22.03 | 15.64 (-29.0%) [token: 15.71] | 20.03 (-9.1%) | 20.58 (-6.6%) [token: 20.67] | **mixed4096** by +7.0% over pd_prio_go+EAGLE3 | 已判出 | 866941 |
| joint @90% | 9.50 | 5.40 (-43.2%) | 14.40 (+51.6%) | 9.50 (+0.0%) [token: 14.20] | **pd_prio_go** by +51.6% over mixed4096 | 已判出 | 866941 |
| joint @99% | 9.05 | 5.04 (-44.3%) | 14.04 (+55.1%) | 9.05 (+0.0%) [token: 14.02] | **pd_prio_go** by +55.1% over mixed4096 | 已判出 | 866941 |

attainment per offered rate (req/s), v1 tight / deadline k=3 / joint:

- mixed4096 (866941): r2: 1.00 / 1.00 / 1.00; r5: 1.00 / 1.00 / 1.00; r9: 1.00 / 1.00 / 1.00; r14: 1.00 / 0.41 / 0.00; r22: 1.00 / 0.00 / 0.00; r24: 1.00 / 0.00 / 0.00; r26: 0.54 / 0.00 / 0.00; r28: 0.37 / 0.00 / 0.00; r30: 0.29 / 0.00 / 0.00
- mixed4096+EAGLE3 (866941): r2: 1.00 / 1.00 / 1.00; r5: 1.00 / 1.00 / 1.00; r9: 1.00 / 1.00 / 0.00; r14: 1.00 / 0.99 / 0.00; r26: 1.00 / 0.12 / 0.00; r28: 1.00 / 0.09 / 0.00; r30: 0.90 / 0.08 / 0.00; r32: 0.69 / 0.07 / 0.00; r34: 0.34 / 0.03 / 0.00
- pd_prio_go (866941): r2: 1.00 / 1.00 / 1.00; r5: 1.00 / 1.00 / 1.00; r9: 1.00 / 1.00 / 1.00; r14: 1.00 / 0.12 / 1.00; r18: 0.99 / 0.01 / 0.00; r20: 0.95 / 0.01 / 0.00; r22: 0.84 / 0.00 / 0.00; r24: 0.77 / 0.00 / 0.00; r26: 0.49 / 0.00 / 0.00
- pd_prio_go+EAGLE3 (866941): r2: 1.00 / 1.00 / 1.00; r5: 1.00 / 1.00 / 1.00; r9: 1.00 / 1.00 / 1.00; r14: 1.00 / 0.96 / 0.00; r16: 0.99 / 0.90 / 0.00; r19: 0.93 / 0.60 / 0.00; r22: 0.83 / 0.40 / 0.00; r25: 0.77 / 0.28 / 0.00; r28: 0.59 / 0.10 / 0.00

### (c) Poisson, FINAL (job 866942, low+v1 grid)

job ids: mixed4096 866942; mixed4096+EAGLE3 866942; pd_prio_go 866942; pd_prio_go+EAGLE3 866942

| SLO family | mixed4096 | mixed4096+EAGLE3 | pd_prio_go | pd_prio_go+EAGLE3 | winner among the same-job arms (margin vs runner-up) | 判定 | jobs |
|--|--:|--:|--:|--:|--|--|--|
| v1 tight @90% | 3.34 | 4.07 (+21.9%) | 3.57 (+6.9%) | 4.04 (+21.0%) | tie (<2%): mixed4096+EAGLE3 +0.7% over pd_prio_go+EAGLE3 | 已判出 | 866942 |
| v1 tight @99% | 1.91 | 2.57 (+34.6%) | 2.75 (+44.0%) | 2.75 (+44.0%) | tie (<2%): pd_prio_go+EAGLE3 +0.0% over pd_prio_go | 已判出 | 866942 |
| Sarathi P99 TBT<=2T_iter | 0.75 [token: <0.5] | <0.5 (<-33.3%) | <0.5 (<-33.3%) | <0.5 (<-33.3%) | **mixed4096** by >+50.0% over mixed4096+EAGLE3 | 已判出 | 866942 |
| Sarathi P90 TBT<=2T_iter (extra) | 1.38 | 0.75 (-45.7%) [token: 2.88] | 1.38 (+0.0%) [token: 0.75] | 0.75 (-45.7%) [token: 1.38] | tie (<2%): pd_prio_go +0.0% over mixed4096 | 已判出 | 866942 |
| Sarathi P99 TBT<=3T_iter | 0.75 | <0.5 (<-33.3%) [token: 1.38] | <0.5 (<-33.3%) | <0.5 (<-33.3%) [token: 0.75] | **mixed4096** by >+50.0% over mixed4096+EAGLE3 | 已判出 | 866942 |
| Sarathi P90 TBT<=3T_iter (extra) | 2.62 | 2.88 (+9.9%) | 1.38 (-47.3%) | 1.38 (-47.3%) [token: 2.62] | **mixed4096+EAGLE3** by +9.9% over mixed4096 | 已判出 | 866942 |
| Sarathi P99 TBT<=5T_iter | 0.75 | <0.5 (<-33.3%) [token: 1.38] | 1.38 (+84.0%) [token: 2.38] | <0.5 (<-33.3%) [token: 1.38] | **pd_prio_go** by +84.0% over mixed4096 | 已判出 | 866942 |
| Sarathi P90 TBT<=5T_iter (extra) | 2.62 | 2.88 (+9.9%) | 2.38 (-9.2%) | 1.38 (-47.3%) [token: 2.62] | **mixed4096+EAGLE3** by +9.9% over mixed4096 | 已判出 | 866942 |
| Sarathi P99 TBT<=10T_iter | 0.75 | 0.75 (+0.0%) [token: 1.38] | 3.25 (+333.3%) | 2.62 (+249.3%) [token: 3.75] | **pd_prio_go** by +24.0% over pd_prio_go+EAGLE3 | 已判出 | 866942 |
| Sarathi P90 TBT<=10T_iter (extra) | 2.62 | 2.88 (+9.9%) | 3.75 (+43.1%) | 3.75 (+43.1%) [token: >=5] | tie (<2%): pd_prio_go+EAGLE3 +0.0% over pd_prio_go | 已判出 | 866942 |
| deadline TBT_slo=2T_iter @90% | 1.80 | 2.00 (+11.1%) | 1.82 (+1.1%) | 2.12 (+17.8%) | **pd_prio_go+EAGLE3** by +6.0% over mixed4096+EAGLE3 | 已判出 | 866942 |
| deadline TBT_slo=2T_iter @99% | 1.10 | 1.28 (+16.4%) | 1.12 (+1.8%) | 1.56 (+41.8%) | **pd_prio_go+EAGLE3** by +21.9% over mixed4096+EAGLE3 | 已判出 | 866942 |
| deadline TBT_slo=3T_iter @90% | 1.89 | 2.15 (+13.8%) | 2.06 (+9.0%) | 2.46 (+30.2%) | **pd_prio_go+EAGLE3** by +14.4% over mixed4096+EAGLE3 | 已判出 | 866942 |
| deadline TBT_slo=3T_iter @99% | 1.23 | 1.76 (+43.1%) | 1.78 (+44.7%) | 1.82 (+48.0%) | **pd_prio_go+EAGLE3** by +2.2% over pd_prio_go | 已判出 | 866942 |
| deadline TBT_slo=5T_iter @90% | 2.14 | 2.36 (+10.3%) | 3.05 (+42.5%) | 3.60 (+68.2%) [token: 3.61] | **pd_prio_go+EAGLE3** by +18.0% over pd_prio_go | 已判出 | 866942 |
| deadline TBT_slo=5T_iter @99% | 1.79 | 1.81 (+1.1%) | 1.94 (+8.4%) | 1.99 (+11.2%) [token: 2.00] | **pd_prio_go+EAGLE3** by +2.6% over pd_prio_go | 已判出 | 866942 |
| joint @90% | 0.55 | <0.5 (<-9.1%) [token: 1.07] | 1.07 (+94.5%) [token: 1.88] | <0.5 (<-9.1%) [token: 1.07] | **pd_prio_go** by +94.5% over mixed4096 | 已判出 | 866942 |
| joint @99% | 0.51 | <0.5 (<-2.0%) [token: 1.01] | 1.01 (+98.0%) [token: 1.76] | <0.5 (<-2.0%) [token: 1.01] | **pd_prio_go** by +98.0% over mixed4096 | 已判出 | 866942 |

attainment per offered rate (req/s), v1 tight / deadline k=3 / joint:

- mixed4096 (866942): r0.5: 1.00 / 1.00 / 1.00; r1: 1.00 / 1.00 / 0.00; r1.75: 1.00 / 0.97 / 0.00; r3.5: 0.89 / 0.13 / 0.00; r4: 0.35 / 0.06 / 0.00; r4.5: 0.17 / 0.02 / 0.00; r5: 0.05 / 0.00 / 0.00
- mixed4096+EAGLE3 (866942): r0.5: 1.00 / 1.00 / 0.00; r1: 1.00 / 1.00 / 0.00; r1.75: 1.00 / 0.99 / 0.00; r4: 0.97 / 0.47 / 0.00; r4.5: 0.44 / 0.14 / 0.00; r5: 0.46 / 0.05 / 0.00; r5.5: 0.06 / 0.00 / 0.00
- pd_prio_go (866942): r0.5: 1.00 / 1.00 / 1.00; r1: 1.00 / 1.00 / 1.00; r1.75: 1.00 / 1.00 / 0.00; r3: 0.99 / 0.60 / 0.00; r3.5: 0.93 / 0.23 / 0.00; r4: 0.72 / 0.10 / 0.00; r4.5: 0.49 / 0.01 / 0.00
- pd_prio_go+EAGLE3 (866942): r0.5: 1.00 / 1.00 / 0.00; r1: 1.00 / 1.00 / 0.00; r1.75: 1.00 / 1.00 / 0.00; r3.5: 0.98 / 0.75 / 0.00; r4: 0.92 / 0.55 / 0.00; r4.5: 0.67 / 0.39 / 0.00; r5: 0.37 / 0.15 / 0.00

### (d) Poisson, FINAL (job 866970, low+v1 grid)

> [!superseded] 本節（除 FINAL v2 無效的那一臂外）被 FINAL v2 (d)（pyhook41）取代：pyhook40 在 (d) 有兩個問題（只有短 prompt 也判成切 chunk 模式；中間 chunk 提早送出擋住短 prompt）。保留作稽核。

job ids: mixed4096 866970; mixed4096+EAGLE3 866970; pd_prio_go 866970; pd_prio_go+EAGLE3 866970

| SLO family | mixed4096 | mixed4096+EAGLE3 | pd_prio_go | pd_prio_go+EAGLE3 | winner among the same-job arms (margin vs runner-up) | 判定 | jobs |
|--|--:|--:|--:|--:|--|--|--|
| v1 tight @90% | 8.31 | 8.18 (-1.6%) | 6.88 (-17.2%) | 6.50 (-21.8%) | tie (<2%): mixed4096 +1.6% over mixed4096+EAGLE3 | 已判出 | 866970 |
| v1 tight @99% | 1.50 | 1.00 (-33.3%) | 1.29 (-14.0%) | 1.75 (+16.7%) | **pd_prio_go+EAGLE3** by +16.7% over mixed4096 | 已判出 | 866970 |
| Sarathi P99 TBT<=2T_iter | <1 | <1 (n/a) | <1 (n/a) | <1 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 866970 |
| Sarathi P90 TBT<=2T_iter (extra) | 2.50 | <1 (<-60.0%) [token: 3.50] | 2.50 (+0.0%) | <1 (<-60.0%) [token: 3.50] | tie (<2%): pd_prio_go +0.0% over mixed4096 | 已判出 | 866970 |
| Sarathi P99 TBT<=3T_iter | 1.50 [token: 2.50] | <1 (<-33.3%) [token: 2.50] | 1.50 (+0.0%) | <1 (<-33.3%) [token: 2.50] | tie (<2%): pd_prio_go +0.0% over mixed4096 | 已判出 | 866970 |
| Sarathi P90 TBT<=3T_iter (extra) | 5.75 | 4.50 (-21.7%) [token: 7.25] | 4.50 (-21.7%) | 3.50 (-39.1%) [token: 7.25] | **mixed4096** by +27.8% over mixed4096+EAGLE3 | 已判出 | 866970 |
| Sarathi P99 TBT<=5T_iter | 2.50 | 2.50 (+0.0%) [token: 4.50] | 4.50 (+80.0%) | 1.50 (-40.0%) [token: 4.50] | **pd_prio_go** by +80.0% over mixed4096 | 已判出 | 866970 |
| Sarathi P90 TBT<=5T_iter (extra) | 5.75 | 7.25 (+26.1%) [token: >=9.5] | 5.75 (+0.0%) | 5.75 (+0.0%) [token: >=9.5] | **mixed4096+EAGLE3** by +26.1% over mixed4096 | 已判出 | 866970 |
| Sarathi P99 TBT<=10T_iter | 3.50 | 2.50 (-28.6%) [token: 4.50] | >=9.5 (>=+171.4%) | 5.75 (+64.3%) [token: >=9.5] | **pd_prio_go** by +65.2% over pd_prio_go+EAGLE3 | 已判出 | 866970 |
| Sarathi P90 TBT<=10T_iter (extra) | >=9.5 | >=9.5 (n/a) | >=9.5 (n/a) | >=9.5 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 866970 |
| deadline TBT_slo=2T_iter @90% | 2.39 | 3.90 (+63.2%) [token: 3.95] | 2.52 (+5.4%) | 4.12 (+72.4%) [token: 4.15] | **pd_prio_go+EAGLE3** by +5.6% over mixed4096+EAGLE3 | 已判出 | 866970 |
| deadline TBT_slo=2T_iter @99% | 1.18 | 1.20 (+1.7%) | 1.21 (+2.5%) | 1.43 (+21.2%) | **pd_prio_go+EAGLE3** by +18.2% over pd_prio_go | 已判出 | 866970 |
| deadline TBT_slo=3T_iter @90% | 4.36 | 5.56 (+27.5%) [token: 5.60] | 4.48 (+2.8%) | 6.05 (+38.8%) [token: 6.08] | **pd_prio_go+EAGLE3** by +8.8% over mixed4096+EAGLE3 | 已判出 | 866970 |
| deadline TBT_slo=3T_iter @99% | 2.50 | 3.00 (+20.0%) | 3.00 (+20.0%) | 3.33 (+33.2%) | **pd_prio_go+EAGLE3** by +11.0% over mixed4096+EAGLE3 | 已判出 | 866970 |
| deadline TBT_slo=5T_iter @90% | 5.81 | 7.83 (+34.8%) [token: 7.87] | 6.03 (+3.8%) | 9.00 (+54.9%) [token: 9.09] | **pd_prio_go+EAGLE3** by +14.9% over mixed4096+EAGLE3 | 已判出 | 866970 |
| deadline TBT_slo=5T_iter @99% | 4.20 | 4.31 (+2.6%) | 4.00 (-4.8%) | 5.00 (+19.0%) | **pd_prio_go+EAGLE3** by +16.0% over mixed4096+EAGLE3 | 已判出 | 866970 |
| joint @90% | 2.09 | 2.08 (-0.5%) [token: 4.07] | 4.07 (+94.7%) | 1.10 (-47.4%) [token: 4.07] | **pd_prio_go** by +94.7% over mixed4096 | 已判出 | 866970 |
| joint @99% | 1.50 | 1.00 (-33.3%) | 1.29 (-14.0%) | 1.01 (-32.7%) [token: 1.75] | **mixed4096** by +16.3% over pd_prio_go | 已判出 | 866970 |

attainment per offered rate (req/s), v1 tight / deadline k=3 / joint:

- mixed4096 (866970): r1: 0.99 / 1.00 / 0.99; r2: 0.99 / 0.99 / 0.99; r3: 0.99 / 0.99 / 0.00; r4: 0.97 / 0.95 / 0.00; r5: 0.97 / 0.82 / 0.00; r6.5: 0.95 / 0.35 / 0.00; r8: 0.91 / 0.04 / 0.00; r9.5: 0.87 / 0.00 / 0.00
- mixed4096+EAGLE3 (866970): r1: 0.99 / 1.00 / 0.99; r2: 0.98 / 1.00 / 0.98; r3: 0.99 / 0.99 / 0.00; r4: 0.96 / 0.96 / 0.00; r5: 0.96 / 0.91 / 0.00; r6.5: 0.94 / 0.88 / 0.00; r8: 0.91 / 0.72 / 0.00; r9.5: 0.86 / 0.59 / 0.00
- pd_prio_go (866970): r1: 1.00 / 1.00 / 1.00; r2: 0.97 / 0.99 / 0.97; r3: 0.98 / 0.99 / 0.98; r4: 0.97 / 0.96 / 0.97; r5: 0.93 / 0.84 / 0.00; r6.5: 0.91 / 0.45 / 0.00; r8: 0.89 / 0.04 / 0.00; r9.5: 0.82 / 0.01 / 0.00
- pd_prio_go+EAGLE3 (866970): r1: 1.00 / 1.00 / 1.00; r2: 0.99 / 0.99 / 0.00; r3: 0.97 / 0.99 / 0.00; r4: 0.97 / 0.98 / 0.00; r5: 0.94 / 0.94 / 0.00; r6.5: 0.90 / 0.88 / 0.00; r8: 0.86 / 0.75 / 0.00; r9.5: 0.78 / 0.63 / 0.00

### (a) Poisson, round D: deferred free (job 859347, low+v1 grid)

> [!superseded] 本節 pd_prio_go 與 pd_prio_go+EAGLE3 兩欄被 FINAL (a) 取代（PD 預設改為 pyhook40）；mixed4096／mixed4096+EAGLE3 欄仍有效。

job ids: mixed4096 859347; mixed4096+EAGLE3 859347; pd_prio_go 859347; pd_prio_go+EAGLE3 859347

| SLO family | mixed4096 | mixed4096+EAGLE3 | pd_prio_go | pd_prio_go+EAGLE3 | winner among the same-job arms (margin vs runner-up) | 判定 | jobs |
|--|--:|--:|--:|--:|--|--|--|
| v1 tight @90% | 15.48 | 18.36 (+18.6%) | 12.70 (-18.0%) | 10.85 (-29.9%) | **mixed4096+EAGLE3** by +18.6% over mixed4096 | 已判出 | 859347 |
| v1 tight @99% | 15.05 | 18.00 (+19.6%) | 10.31 (-31.5%) | 8.28 (-45.0%) | **mixed4096+EAGLE3** by +19.6% over mixed4096 | 已判出 | 859347 |
| Sarathi P99 TBT<=2T_iter | <1 | <1 (n/a) [token: 1.75] | <1 (n/a) | <1 (n/a) [token: 1.75] | undetermined (bounds overlap / grid too high) | 判不出 | 859347 |
| Sarathi P90 TBT<=2T_iter (extra) | 3.75 | 1.75 (-53.3%) [token: 3.75] | 3.75 (+0.0%) | 1.75 (-53.3%) [token: 6.50] | tie (<2%): pd_prio_go +0.0% over mixed4096 | 已判出 | 859347 |
| Sarathi P99 TBT<=3T_iter | 1.75 | <1 (<-42.9%) [token: 3.75] | 3.75 (+114.3%) | 1.75 (+0.0%) [token: 3.75] | **pd_prio_go** by +114.3% over mixed4096 | 已判出 | 859347 |
| Sarathi P90 TBT<=3T_iter (extra) | 6.50 | 6.50 (+0.0%) [token: 12.50] | 3.75 (-42.3%) | 3.75 (-42.3%) [token: 12.00] | tie (<2%): mixed4096+EAGLE3 +0.0% over mixed4096 | 已判出 | 859347 |
| Sarathi P99 TBT<=5T_iter | 1.75 | 1.75 (+0.0%) [token: 3.75] | 9.50 (+442.9%) | 6.50 (+271.4%) [token: 12.00] | **pd_prio_go** by +46.2% over pd_prio_go+EAGLE3 | 已判出 | 859347 |
| Sarathi P90 TBT<=5T_iter (extra) | 11.00 | 6.50 (-40.9%) [token: 12.50] | 11.50 (+4.5%) | 12.00 (+9.1%) [token: 18.25] | **pd_prio_go+EAGLE3** by +4.3% over pd_prio_go | 已判出 | 859347 |
| Sarathi P99 TBT<=10T_iter | 11.00 | 12.50 (+13.6%) | >=15 (>=+36.4%) | 16.75 (+52.3%) [token: 18.25] | undetermined (bounds overlap / grid too high) | 判不出 | 859347 |
| Sarathi P90 TBT<=10T_iter (extra) | 14.50 | 12.50 (-13.8%) [token: 17.50] | >=15 (>=+3.4%) | 19.75 (+36.2%) [token: >=22] | undetermined (bounds overlap / grid too high) | 判不出 | 859347 |
| deadline TBT_slo=2T_iter @90% | 3.01 | 8.73 (+190.0%) | 3.21 (+6.6%) | 8.73 (+190.0%) [token: 8.74] | tie (<2%): pd_prio_go+EAGLE3 +0.0% over mixed4096+EAGLE3 | 已判出 | 859347 |
| deadline TBT_slo=2T_iter @99% | 2.55 | 6.00 (+135.3%) | 2.57 (+0.8%) | 5.86 (+129.8%) | **mixed4096+EAGLE3** by +2.4% over pd_prio_go+EAGLE3 | 已判出 | 859347 |
| deadline TBT_slo=3T_iter @90% | 7.09 | 9.08 (+28.1%) [token: 9.09] | 8.29 (+16.9%) | 9.61 (+35.5%) [token: 9.65] | **pd_prio_go+EAGLE3** by +5.8% over mixed4096+EAGLE3 | 已判出 | 859347 |
| deadline TBT_slo=3T_iter @99% | 5.21 | 8.11 (+55.7%) | 7.25 (+39.2%) | 8.16 (+56.6%) | tie (<2%): pd_prio_go+EAGLE3 +0.6% over mixed4096+EAGLE3 | 已判出 | 859347 |
| deadline TBT_slo=5T_iter @90% | 10.43 | 11.50 (+10.3%) [token: 11.53] | 12.38 (+18.7%) | 12.26 (+17.5%) [token: 12.30] | tie (<2%): pd_prio_go +1.0% over pd_prio_go+EAGLE3 | 已判出 | 859347 |
| deadline TBT_slo=5T_iter @99% | 8.24 | 8.35 (+1.3%) | 11.00 (+33.5%) | 8.43 (+2.3%) | **pd_prio_go** by +30.5% over pd_prio_go+EAGLE3 | 已判出 | 859347 |
| joint @90% | 1.15 | 1.15 (+0.0%) [token: 2.75] | 8.30 (+621.7%) | 5.30 (+360.9%) [token: 8.80] | **pd_prio_go** by +56.6% over pd_prio_go+EAGLE3 | 已判出 | 859347 |
| joint @99% | 1.02 | 1.02 (+0.0%) [token: 2.52] | 8.03 (+687.3%) | 5.03 (+393.1%) [token: 8.08] | **pd_prio_go** by +59.6% over pd_prio_go+EAGLE3 | 已判出 | 859347 |

attainment per offered rate (req/s), v1 tight / deadline k=3 / joint:

- mixed4096 (859347): r1: 1.00 / 1.00 / 1.00; r2.5: 1.00 / 1.00 / 0.00; r5: 1.00 / 1.00 / 0.00; r8: 1.00 / 0.86 / 0.00; r14: 1.00 / 0.01 / 0.00; r15: 1.00 / 0.00 / 0.00; r16: 0.79 / 0.00 / 0.00; r17: 0.64 / 0.00 / 0.00; r18: 0.31 / 0.00 / 0.00
- mixed4096+EAGLE3 (859347): r1: 1.00 / 1.00 / 1.00; r2.5: 1.00 / 1.00 / 0.00; r5: 1.00 / 1.00 / 0.00; r8: 1.00 / 1.00 / 0.00; r17: 1.00 / 0.17 / 0.00; r18: 0.99 / 0.05 / 0.00; r19: 0.73 / 0.02 / 0.00; r20: 0.68 / 0.01 / 0.00; r21: 0.28 / 0.01 / 0.00
- pd_prio_go (859347): r1: 1.00 / 1.00 / 1.00; r2.5: 1.00 / 1.00 / 1.00; r5: 1.00 / 1.00 / 1.00; r8: 1.00 / 0.99 / 1.00; r11: 0.99 / 0.08 / 0.00; r12: 0.96 / 0.04 / 0.00; r13: 0.88 / 0.02 / 0.00; r14: 0.85 / 0.01 / 0.00; r15: 0.72 / 0.01 / 0.00
- pd_prio_go+EAGLE3 (859347): r1: 1.00 / 1.00 / 1.00; r2.5: 1.00 / 1.00 / 1.00; r5: 1.00 / 1.00 / 1.00; r8: 1.00 / 1.00 / 0.00; r16: 0.72 / 0.50 / 0.00; r17.5: 0.43 / 0.18 / 0.00; r19: 0.27 / 0.09 / 0.00; r20.5: 0.16 / 0.07 / 0.00; r22: 0.03 / 0.02 / 0.00

### (b) Poisson, round D: deferred free (job 859348, low+v1 grid)

> [!superseded] 本節 pd_prio_go 與 pd_prio_go+EAGLE3 兩欄被 FINAL (b) 取代（PD 預設改為 pyhook40）；mixed4096／mixed4096+EAGLE3 欄仍有效。

job ids: mixed4096 859348; mixed4096+EAGLE3 859348; pd_prio_go 859348; pd_prio_go+EAGLE3 859348

| SLO family | mixed4096 | mixed4096+EAGLE3 | pd_prio_go | pd_prio_go+EAGLE3 | winner among the same-job arms (margin vs runner-up) | 判定 | jobs |
|--|--:|--:|--:|--:|--|--|--|
| v1 tight @90% | 24.43 | 29.92 (+22.5%) | 20.97 (-14.2%) | 16.92 (-30.7%) | **mixed4096+EAGLE3** by +22.5% over mixed4096 | 已判出 | 859348 |
| v1 tight @99% | 24.03 | 28.12 (+17.0%) | 16.86 (-29.8%) | 14.29 (-40.5%) | **mixed4096+EAGLE3** by +17.0% over mixed4096 | 已判出 | 859348 |
| Sarathi P99 TBT<=2T_iter | <2 | <2 (n/a) | <2 (n/a) | <2 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 859348 |
| Sarathi P90 TBT<=2T_iter (extra) | 3.50 | <2 (<-42.9%) [token: 3.50] | 3.50 (+0.0%) | <2 (<-42.9%) [token: 3.50] | tie (<2%): pd_prio_go +0.0% over mixed4096 | 已判出 | 859348 |
| Sarathi P99 TBT<=3T_iter | <2 | <2 (n/a) [token: 7.00] | 3.50 (>+75.0%) | <2 (n/a) [token: 3.50] | **pd_prio_go** by >+75.0% over mixed4096 | 已判出 | 859348 |
| Sarathi P90 TBT<=3T_iter (extra) | 11.50 | 7.00 (-39.1%) [token: 11.50] | 7.00 (-39.1%) | 7.00 (-39.1%) [token: 11.50] | **mixed4096** by +64.3% over mixed4096+EAGLE3 | 已判出 | 859348 |
| Sarathi P99 TBT<=5T_iter | 11.50 | 7.00 (-39.1%) | 16.00 (+39.1%) | 11.50 (+0.0%) [token: 15.00] | **pd_prio_go** by +39.1% over mixed4096 | 已判出 | 859348 |
| Sarathi P90 TBT<=5T_iter (extra) | 18.00 | 11.50 (-36.1%) [token: 20.00] | 19.00 (+5.6%) | 15.00 (-16.7%) [token: 26.50] | **pd_prio_go** by +5.6% over mixed4096 | 已判出 | 859348 |
| Sarathi P99 TBT<=10T_iter | 27.00 | 20.00 (-25.9%) [token: 27.00] | >=26 (n/a) | >=28 (>=+3.7%) | undetermined (bounds overlap / grid too high) | 判不出 | 859348 |
| Sarathi P90 TBT<=10T_iter (extra) | >=30 | 29.00 (n/a) [token: >=34] | >=26 (n/a) | >=28 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 859348 |
| deadline TBT_slo=2T_iter @90% | 2.32 | 6.90 (+197.4%) | 2.32 (+0.0%) | 6.31 (+172.0%) [token: 6.39] | **mixed4096+EAGLE3** by +9.4% over pd_prio_go+EAGLE3 | 已判出 | 859348 |
| deadline TBT_slo=2T_iter @99% | 2.03 | 2.67 (+31.5%) | 2.03 (+0.0%) | 2.69 (+32.5%) | tie (<2%): pd_prio_go+EAGLE3 +0.7% over mixed4096+EAGLE3 | 已判出 | 859348 |
| deadline TBT_slo=3T_iter @90% | 9.86 | 15.22 (+54.4%) [token: 15.23] | 9.58 (-2.8%) | 15.24 (+54.6%) [token: 15.34] | tie (<2%): pd_prio_go+EAGLE3 +0.1% over mixed4096+EAGLE3 | 已判出 | 859348 |
| deadline TBT_slo=3T_iter @99% | 9.09 | 12.75 (+40.3%) | 9.06 (-0.3%) | 10.36 (+14.0%) | **mixed4096+EAGLE3** by +23.1% over pd_prio_go+EAGLE3 | 已判出 | 859348 |
| deadline TBT_slo=5T_iter @90% | 22.27 | 26.45 (+18.8%) [token: 26.49] | 20.45 (-8.2%) | 25.68 (+15.3%) [token: 25.75] | **mixed4096+EAGLE3** by +3.0% over pd_prio_go+EAGLE3 | 已判出 | 859348 |
| deadline TBT_slo=5T_iter @99% | 22.03 | 17.00 (-22.8%) [token: 17.24] | 20.04 (-9.0%) | 19.62 (-10.9%) [token: 19.75] | **mixed4096** by +9.9% over pd_prio_go | 已判出 | 859348 |
| joint @90% | 9.50 | 5.40 (-43.2%) | 14.40 (+51.6%) | 9.50 (+0.0%) [token: 14.19] | **pd_prio_go** by +51.6% over mixed4096 | 已判出 | 859348 |
| joint @99% | 9.05 | 5.04 (-44.3%) | 14.04 (+55.1%) | 9.05 (+0.0%) [token: 14.01] | **pd_prio_go** by +55.1% over mixed4096 | 已判出 | 859348 |

attainment per offered rate (req/s), v1 tight / deadline k=3 / joint:

- mixed4096 (859348): r2: 1.00 / 1.00 / 1.00; r5: 1.00 / 1.00 / 1.00; r9: 1.00 / 1.00 / 1.00; r14: 1.00 / 0.42 / 0.00; r22: 1.00 / 0.00 / 0.00; r24: 1.00 / 0.00 / 0.00; r26: 0.54 / 0.00 / 0.00; r28: 0.37 / 0.00 / 0.00; r30: 0.29 / 0.00 / 0.00
- mixed4096+EAGLE3 (859348): r2: 1.00 / 1.00 / 1.00; r5: 1.00 / 1.00 / 1.00; r9: 1.00 / 1.00 / 0.00; r14: 1.00 / 0.99 / 0.00; r26: 1.00 / 0.13 / 0.00; r28: 1.00 / 0.09 / 0.00; r30: 0.90 / 0.08 / 0.00; r32: 0.75 / 0.08 / 0.00; r34: 0.44 / 0.02 / 0.00
- pd_prio_go (859348): r2: 1.00 / 1.00 / 1.00; r5: 1.00 / 1.00 / 1.00; r9: 1.00 / 1.00 / 1.00; r14: 1.00 / 0.14 / 1.00; r18: 0.99 / 0.01 / 0.00; r20: 0.94 / 0.01 / 0.00; r22: 0.85 / 0.00 / 0.00; r24: 0.78 / 0.00 / 0.00; r26: 0.58 / 0.00 / 0.00
- pd_prio_go+EAGLE3 (859348): r2: 1.00 / 1.00 / 1.00; r5: 1.00 / 1.00 / 1.00; r9: 1.00 / 1.00 / 1.00; r14: 1.00 / 0.96 / 0.00; r16: 0.95 / 0.86 / 0.00; r19: 0.79 / 0.50 / 0.00; r22: 0.66 / 0.34 / 0.00; r25: 0.51 / 0.20 / 0.00; r28: 0.33 / 0.08 / 0.00

### (c) Poisson, round D: deferred free (job 859349, low+v1 grid)

> [!superseded] 本節 pd_prio_go 與 pd_prio_go+EAGLE3 兩欄被 FINAL (c) 取代（PD 預設改為 pyhook40）；mixed4096／mixed4096+EAGLE3 欄仍有效。

job ids: mixed4096 859349; mixed4096+EAGLE3 859349; pd_prio_go 859349; pd_prio_go+EAGLE3 859349

| SLO family | mixed4096 | mixed4096+EAGLE3 | pd_prio_go | pd_prio_go+EAGLE3 | winner among the same-job arms (margin vs runner-up) | 判定 | jobs |
|--|--:|--:|--:|--:|--|--|--|
| v1 tight @90% | >=3.5 | >=4.25 (n/a) | 3.48 (n/a) | 3.86 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 859349 |
| v1 tight @99% | 3.03 | 3.76 (+24.1%) | 2.58 (-14.9%) | 2.06 (-32.0%) | **mixed4096+EAGLE3** by +24.1% over mixed4096 | 已判出 | 859349 |
| Sarathi P99 TBT<=2T_iter | 0.75 [token: <0.5] | <0.5 (<-33.3%) [token: 0.75] | <0.5 (<-33.3%) | <0.5 (<-33.3%) | **mixed4096** by >+50.0% over mixed4096+EAGLE3 | 已判出 | 859349 |
| Sarathi P90 TBT<=2T_iter (extra) | 1.38 | 0.75 (-45.7%) [token: 2.62] | 0.75 (-45.7%) | 0.75 (-45.7%) [token: 1.38] | **mixed4096** by +84.0% over mixed4096+EAGLE3 | 已判出 | 859349 |
| Sarathi P99 TBT<=3T_iter | 0.75 | <0.5 (<-33.3%) [token: 1.38] | <0.5 (<-33.3%) | <0.5 (<-33.3%) [token: 0.75] | **mixed4096** by >+50.0% over mixed4096+EAGLE3 | 已判出 | 859349 |
| Sarathi P90 TBT<=3T_iter (extra) | 2.25 | 2.62 (+16.4%) | 1.38 (-38.7%) | 1.38 (-38.7%) [token: 2.75] | **mixed4096+EAGLE3** by +16.4% over mixed4096 | 已判出 | 859349 |
| Sarathi P99 TBT<=5T_iter | 0.75 | <0.5 (<-33.3%) [token: 1.38] | 1.38 (+84.0%) [token: 2.38] | <0.5 (<-33.3%) [token: 1.38] | **pd_prio_go** by +84.0% over mixed4096 | 已判出 | 859349 |
| Sarathi P90 TBT<=5T_iter (extra) | 2.25 [token: 2.88] | 2.62 (+16.4%) [token: 3.62] | 2.38 (+5.8%) | 1.38 (-38.7%) [token: 3.92] | **mixed4096+EAGLE3** by +10.1% over pd_prio_go | 已判出 | 859349 |
| Sarathi P99 TBT<=10T_iter | 0.75 | 0.75 (+0.0%) [token: 1.38] | 3.12 (+316.0%) | 2.75 (+266.7%) [token: 3.92] | **pd_prio_go** by +13.5% over pd_prio_go+EAGLE3 | 已判出 | 859349 |
| Sarathi P90 TBT<=10T_iter (extra) | 2.88 | 2.62 (-9.0%) [token: 3.62] | >=3.75 (>=+30.2%) | 4.62 (+60.4%) [token: >=4.8] | undetermined (bounds overlap / grid too high) | 判不出 | 859349 |
| deadline TBT_slo=2T_iter @90% | 1.79 | 2.05 (+14.5%) | 1.83 (+2.2%) | 2.20 (+22.9%) | **pd_prio_go+EAGLE3** by +7.3% over mixed4096+EAGLE3 | 已判出 | 859349 |
| deadline TBT_slo=2T_iter @99% | 1.10 | 1.28 (+16.4%) | 1.12 (+1.8%) | 1.77 (+60.9%) | **pd_prio_go+EAGLE3** by +38.3% over mixed4096+EAGLE3 | 已判出 | 859349 |
| deadline TBT_slo=3T_iter @90% | 1.93 | 2.23 (+15.5%) | 2.05 (+6.2%) | 2.56 (+32.6%) [token: 2.57] | **pd_prio_go+EAGLE3** by +14.8% over mixed4096+EAGLE3 | 已判出 | 859349 |
| deadline TBT_slo=3T_iter @99% | 1.23 | 1.77 (+43.9%) | 1.78 (+44.7%) | 1.83 (+48.8%) | **pd_prio_go+EAGLE3** by +2.8% over pd_prio_go | 已判出 | 859349 |
| deadline TBT_slo=5T_iter @90% | 2.55 | 2.60 (+2.0%) | 3.04 (+19.2%) | 3.57 (+40.0%) [token: 3.61] | **pd_prio_go+EAGLE3** by +17.4% over pd_prio_go | 已判出 | 859349 |
| deadline TBT_slo=5T_iter @99% | 1.83 | 1.84 (+0.5%) | 1.92 (+4.9%) | 1.93 (+5.5%) [token: 1.94] | tie (<2%): pd_prio_go+EAGLE3 +0.5% over pd_prio_go | 已判出 | 859349 |
| joint @90% | 0.55 | <0.5 (<-9.1%) [token: 1.07] | 1.07 (+94.5%) [token: 1.88] | <0.5 (<-9.1%) [token: 1.07] | **pd_prio_go** by +94.5% over mixed4096 | 已判出 | 859349 |
| joint @99% | 0.51 | <0.5 (<-2.0%) [token: 1.01] | 1.01 (+98.0%) [token: 1.76] | <0.5 (<-2.0%) [token: 1.01] | **pd_prio_go** by +98.0% over mixed4096 | 已判出 | 859349 |

attainment per offered rate (req/s), v1 tight / deadline k=3 / joint:

- mixed4096 (859349): r0.5: 1.00 / 1.00 / 1.00; r1: 1.00 / 1.00 / 0.00; r1.75: 1.00 / 0.97 / 0.00; r2.75: 1.00 / 0.60 / 0.00; r3: 1.00 / 0.30 / 0.00; r3.25: 0.92 / 0.33 / 0.00; r3.5: 0.91 / 0.20 / 0.00
- mixed4096+EAGLE3 (859349): r0.5: 1.00 / 1.00 / 0.00; r1: 1.00 / 1.00 / 0.00; r1.75: 1.00 / 0.99 / 0.00; r3.5: 1.00 / 0.65 / 0.00; r3.75: 0.99 / 0.45 / 0.00; r4: 0.93 / 0.51 / 0.00; r4.25: 0.94 / 0.41 / 0.00
- pd_prio_go (859349): r0.5: 1.00 / 1.00 / 1.00; r1: 1.00 / 1.00 / 1.00; r1.75: 1.00 / 1.00 / 0.00; r3: 0.98 / 0.59 / 0.00; r3.25: 0.98 / 0.30 / 0.00; r3.5: 0.90 / 0.34 / 0.00; r3.75: 0.92 / 0.24 / 0.00
- pd_prio_go+EAGLE3 (859349): r0.5: 1.00 / 1.00 / 0.00; r1: 1.00 / 1.00 / 0.00; r1.75: 1.00 / 1.00 / 0.00; r3.75: 0.94 / 0.75 / 0.00; r4.1: 0.82 / 0.58 / 0.00; r4.45: 0.70 / 0.50 / 0.00; r4.8: 0.53 / 0.33 / 0.00

### (d) Poisson, round D: deferred free (job 859387, low+v1 grid)

> [!superseded] 本節 pd_prio_go 與 pd_prio_go+EAGLE3 兩欄被 FINAL (d) 取代（PD 預設改為 pyhook40）；mixed4096／mixed4096+EAGLE3 欄仍有效。

job ids: mixed4096 859387; mixed4096+EAGLE3 859387; pd_prio_go 859387; pd_prio_go+EAGLE3 859387

| SLO family | mixed4096 | mixed4096+EAGLE3 | pd_prio_go | pd_prio_go+EAGLE3 | winner among the same-job arms (margin vs runner-up) | 判定 | jobs |
|--|--:|--:|--:|--:|--|--|--|
| v1 tight @90% | 8.31 | 8.21 (-1.2%) | 5.45 (-34.4%) | 5.10 (-38.6%) | tie (<2%): mixed4096 +1.2% over mixed4096+EAGLE3 | 已判出 | 859387 |
| v1 tight @99% | 1.00 | 1.00 (+0.0%) | 1.00 (+0.0%) | 1.00 (+0.0%) | tie (<2%): pd_prio_go+EAGLE3 +0.0% over mixed4096 | 已判出 | 859387 |
| Sarathi P99 TBT<=2T_iter | <1 | <1 (n/a) | <1 (n/a) | <1 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 859387 |
| Sarathi P90 TBT<=2T_iter (extra) | 2.50 | <1 (<-60.0%) [token: 2.50] | 2.50 (+0.0%) | <1 (<-60.0%) [token: 3.50] | tie (<2%): pd_prio_go +0.0% over mixed4096 | 已判出 | 859387 |
| Sarathi P99 TBT<=3T_iter | 1.50 [token: 2.50] | <1 (<-33.3%) [token: 2.50] | <1 (<-33.3%) [token: 1.50] | <1 (<-33.3%) [token: 2.50] | **mixed4096** by >+50.0% over mixed4096+EAGLE3 | 已判出 | 859387 |
| Sarathi P90 TBT<=3T_iter (extra) | 5.75 | 4.50 (-21.7%) [token: 7.25] | 4.25 (-26.1%) | 3.50 (-39.1%) [token: 7.50] | **mixed4096** by +27.8% over mixed4096+EAGLE3 | 已判出 | 859387 |
| Sarathi P99 TBT<=5T_iter | 2.50 | 2.50 (+0.0%) [token: 4.50] | 4.25 (+70.0%) | <1 (<-60.0%) [token: 4.50] | **pd_prio_go** by +70.0% over mixed4096 | 已判出 | 859387 |
| Sarathi P90 TBT<=5T_iter (extra) | 5.75 | 7.25 (+26.1%) [token: >=9.5] | 6.00 (+4.3%) | 6.50 (+13.0%) [token: >=8] | **mixed4096+EAGLE3** by +11.5% over pd_prio_go+EAGLE3 | 已判出 | 859387 |
| Sarathi P99 TBT<=10T_iter | 3.50 | 2.50 (-28.6%) [token: 4.50] | >=7.5 (>=+114.3%) | >=8 (>=+128.6%) | undetermined (bounds overlap / grid too high) | 判不出 | 859387 |
| Sarathi P90 TBT<=10T_iter (extra) | >=9.5 | >=9.5 (n/a) | >=7.5 (n/a) | >=8 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 859387 |
| deadline TBT_slo=2T_iter @90% | 2.39 | 3.90 (+63.2%) | 2.61 (+9.2%) | 4.10 (+71.5%) | **pd_prio_go+EAGLE3** by +5.1% over mixed4096+EAGLE3 | 已判出 | 859387 |
| deadline TBT_slo=2T_iter @99% | 1.17 | 1.20 (+2.6%) | 1.27 (+8.5%) | 1.22 (+4.3%) | **pd_prio_go** by +4.1% over pd_prio_go+EAGLE3 | 已判出 | 859387 |
| deadline TBT_slo=3T_iter @90% | 4.35 | 5.48 (+26.0%) [token: 5.50] | 4.55 (+4.6%) | 5.73 (+31.7%) [token: 5.75] | **pd_prio_go+EAGLE3** by +4.6% over mixed4096+EAGLE3 | 已判出 | 859387 |
| deadline TBT_slo=3T_iter @99% | 2.50 | 3.00 (+20.0%) | 2.00 (-20.0%) | 1.60 (-36.0%) | **mixed4096+EAGLE3** by +20.0% over mixed4096 | 已判出 | 859387 |
| deadline TBT_slo=5T_iter @90% | 5.77 | 7.84 (+35.9%) | 6.01 (+4.2%) | 7.06 (+22.4%) [token: 7.18] | **mixed4096+EAGLE3** by +11.0% over pd_prio_go+EAGLE3 | 已判出 | 859387 |
| deadline TBT_slo=5T_iter @99% | 4.17 | 4.33 (+3.8%) | 3.67 (-12.0%) | 4.00 (-4.1%) | **mixed4096+EAGLE3** by +3.8% over mixed4096 | 已判出 | 859387 |
| joint @90% | 2.09 | 2.08 (-0.5%) [token: 4.07] | 4.02 (+92.3%) | <1 (<-52.2%) [token: 4.04] | **pd_prio_go** by +92.3% over mixed4096 | 已判出 | 859387 |
| joint @99% | 1.00 | 1.00 (+0.0%) | 1.00 (+0.0%) | <1 (<+0.0%) [token: 1.00] | tie (<2%): pd_prio_go +0.0% over mixed4096 | 已判出 | 859387 |

attainment per offered rate (req/s), v1 tight / deadline k=3 / joint:

- mixed4096 (859387): r1: 0.99 / 1.00 / 0.99; r2: 0.99 / 0.99 / 0.99; r3: 0.99 / 0.99 / 0.00; r4: 0.97 / 0.95 / 0.00; r5: 0.97 / 0.81 / 0.00; r6.5: 0.95 / 0.34 / 0.00; r8: 0.91 / 0.04 / 0.00; r9.5: 0.87 / 0.00 / 0.00
- mixed4096+EAGLE3 (859387): r1: 0.99 / 1.00 / 0.99; r2: 0.98 / 1.00 / 0.98; r3: 0.99 / 0.99 / 0.00; r4: 0.96 / 0.96 / 0.00; r5: 0.96 / 0.91 / 0.00; r6.5: 0.94 / 0.88 / 0.00; r8: 0.91 / 0.73 / 0.00; r9.5: 0.87 / 0.59 / 0.00
- pd_prio_go (859387): r1: 0.99 / 1.00 / 0.99; r2: 0.97 / 0.99 / 0.97; r3: 0.96 / 0.98 / 0.96; r4: 0.94 / 0.94 / 0.94; r4.5: 0.93 / 0.91 / 0.00; r5.5: 0.90 / 0.81 / 0.00; r6.5: 0.86 / 0.44 / 0.00; r7.5: 0.81 / 0.14 / 0.00
- pd_prio_go+EAGLE3 (859387): r1: 0.99 / 1.00 / 0.00; r2: 0.96 / 0.98 / 0.00; r3: 0.96 / 0.99 / 0.00; r4: 0.93 / 0.95 / 0.00; r5: 0.90 / 0.92 / 0.00; r6: 0.87 / 0.89 / 0.00; r7: 0.83 / 0.78 / 0.00; r8: 0.77 / 0.75 / 0.00

### (c) Poisson, joint re-check (job 860346, low grid)

job ids: mixed4096 860346; pd_prio_go 860346; pd_spread40_go 860346; native_pd_mps50 860346

| SLO family | mixed4096 | pd_prio_go | pd_spread40_go | native_pd_mps50 | winner among the same-job arms (margin vs runner-up) | 判定 | jobs |
|--|--:|--:|--:|--:|--|--|--|
| v1 tight @90% | >=2.75 | >=2.75 (n/a) | >=2.75 (n/a) | 1.81 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 860346 |
| v1 tight @99% | >=2.75 | >=2.75 (n/a) | 2.50 (n/a) | 0.62 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 860346 |
| Sarathi P99 TBT<=2T_iter | 0.75 [token: <0.5] | <0.5 (<-33.3%) | <0.5 (<-33.3%) | <0.5 (<-33.3%) | **mixed4096** by >+50.0% over pd_prio_go | 已判出 | 860346 |
| Sarathi P90 TBT<=2T_iter (extra) | 1.38 | 1.38 (+0.0%) [token: 0.75] | 0.75 (-45.7%) | 0.75 (-45.7%) | tie (<2%): pd_prio_go +0.0% over mixed4096 | 已判出 | 860346 |
| Sarathi P99 TBT<=3T_iter | 0.75 | <0.5 (<-33.3%) | 0.75 (+0.0%) | 1.38 (+84.0%) | **native_pd_mps50** by +84.0% over mixed4096 | 已判出 | 860346 |
| Sarathi P90 TBT<=3T_iter (extra) | 2.00 | 1.38 (-31.0%) | 2.00 (+0.0%) | 2.00 (+0.0%) | tie (<2%): native_pd_mps50 +0.0% over mixed4096 | 已判出 | 860346 |
| Sarathi P99 TBT<=5T_iter | 0.75 | 1.38 (+84.0%) [token: 2.00] | 1.38 (+84.0%) | 1.38 (+84.0%) [token: 2.50] | tie (<2%): native_pd_mps50 +0.0% over pd_prio_go | 已判出 | 860346 |
| Sarathi P90 TBT<=5T_iter (extra) | >=2.75 | 2.50 (n/a) | 2.50 (n/a) | 2.50 (n/a) | **mixed4096** by +10.0% over pd_prio_go | 已判出 | 860346 |
| Sarathi P99 TBT<=10T_iter | 0.75 | >=2.75 (>=+266.7%) | >=2.75 (>=+266.7%) | 2.50 (+233.3%) | undetermined (bounds overlap / grid too high) | 判不出 | 860346 |
| Sarathi P90 TBT<=10T_iter (extra) | >=2.75 | >=2.75 (n/a) | >=2.75 (n/a) | 2.50 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 860346 |
| deadline TBT_slo=2T_iter @90% | 1.79 | 1.82 (+1.7%) | 1.81 (+1.1%) | 1.23 (-31.3%) | tie (<2%): pd_prio_go +0.6% over pd_spread40_go | 已判出 | 860346 |
| deadline TBT_slo=2T_iter @99% | 1.10 | 1.12 (+1.8%) | 1.12 (+1.8%) | 0.57 (-48.2%) | tie (<2%): pd_spread40_go +0.0% over pd_prio_go | 已判出 | 860346 |
| deadline TBT_slo=3T_iter @90% | 1.97 | 2.26 (+14.7%) | 2.06 (+4.6%) | 1.80 (-8.6%) | **pd_prio_go** by +9.7% over pd_spread40_go | 已判出 | 860346 |
| deadline TBT_slo=3T_iter @99% | 1.28 | 1.80 (+40.6%) | 1.56 (+21.9%) | 0.62 (-51.6%) | **pd_prio_go** by +15.4% over pd_spread40_go | 已判出 | 860346 |
| deadline TBT_slo=5T_iter @90% | >=2.75 | >=2.75 (n/a) | >=2.75 (n/a) | 1.81 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 860346 |
| deadline TBT_slo=5T_iter @99% | 2.55 | >=2.75 (>=+7.8%) | 2.46 (-3.5%) | 0.69 (-72.9%) | **pd_prio_go** by +7.8% over mixed4096 | 已判出 | 860346 |
| joint @90% | 0.55 | 1.07 (+94.5%) [token: 1.80] | 1.07 (+94.5%) | 1.05 (+90.9%) [token: 1.81] | tie (<2%): pd_spread40_go +0.0% over pd_prio_go | 已判出 | 860346 |
| joint @99% | 0.51 | 1.01 (+98.0%) [token: 1.75] | 1.01 (+98.0%) | 0.62 (+21.6%) | tie (<2%): pd_spread40_go +0.0% over pd_prio_go | 已判出 | 860346 |

attainment per offered rate (req/s), v1 tight / deadline k=3 / joint:

- mixed4096 (860346): r0.5: 1.00 / 1.00 / 1.00; r1: 1.00 / 1.00 / 0.00; r1.75: 1.00 / 0.97 / 0.00; r2.25: 1.00 / 0.81 / 0.00; r2.75: 1.00 / 0.52 / 0.00
- pd_prio_go (860346): r0.5: 1.00 / 1.00 / 1.00; r1: 1.00 / 1.00 / 1.00; r1.75: 1.00 / 1.00 / 0.00; r2.25: 1.00 / 0.90 / 0.00; r2.75: 0.99 / 0.73 / 0.00
- pd_spread40_go (860346): r0.5: 1.00 / 1.00 / 1.00; r1: 1.00 / 1.00 / 1.00; r1.75: 1.00 / 0.99 / 0.00; r2.25: 1.00 / 0.85 / 0.00; r2.75: 0.98 / 0.66 / 0.00
- native_pd_mps50 (860346): r0.5: 1.00 / 1.00 / 1.00; r1: 0.96 / 0.96 / 0.96; r1.75: 0.93 / 0.93 / 0.00; r2.25: 0.69 / 0.67 / 0.00; r2.75: 0.31 / 0.30 / 0.00

### (d) Poisson, PD prefill chunking (job 863923, low+v1 grid)

job ids: mixed4096 863923; pd_prio_go 863923; pd_prio_go+chunk4096 863923; pd_prio_go+chunk4096+SJF 863923

| SLO family | mixed4096 | pd_prio_go | pd_prio_go+chunk4096 | pd_prio_go+chunk4096+SJF | winner among the same-job arms (margin vs runner-up) | 判定 | jobs |
|--|--:|--:|--:|--:|--|--|--|
| v1 tight @90% | 8.30 | 5.39 (-35.1%) | 4.79 (-42.3%) | 7.69 (-7.3%) | **mixed4096** by +7.9% over pd_prio_go+chunk4096+SJF | 已判出 | 863923 |
| v1 tight @99% | 3.12 | 1.00 (-67.9%) | <1 (<-67.9%) | 4.00 (+28.2%) | **pd_prio_go+chunk4096+SJF** by +28.2% over mixed4096 | 已判出 | 863923 |
| Sarathi P99 TBT<=2T_iter | <1 | <1 (n/a) | <1 (n/a) | <1 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 863923 |
| Sarathi P90 TBT<=2T_iter (extra) | 2.50 | 2.50 (+0.0%) | 2.50 (+0.0%) | 2.50 (+0.0%) | tie (<2%): pd_prio_go+chunk4096+SJF +0.0% over mixed4096 | 已判出 | 863923 |
| Sarathi P99 TBT<=3T_iter | 2.50 | <1 (<-60.0%) | 1.50 (-40.0%) | 1.50 (-40.0%) | **mixed4096** by +66.7% over pd_prio_go+chunk4096 | 已判出 | 863923 |
| Sarathi P90 TBT<=3T_iter (extra) | 5.75 | 4.25 (-26.1%) | 4.50 (-21.7%) | 4.50 (-21.7%) | **mixed4096** by +27.8% over pd_prio_go+chunk4096 | 已判出 | 863923 |
| Sarathi P99 TBT<=5T_iter | 2.50 | 4.25 (+70.0%) | 4.50 (+80.0%) | 4.50 (+80.0%) | tie (<2%): pd_prio_go+chunk4096+SJF +0.0% over pd_prio_go+chunk4096 | 已判出 | 863923 |
| Sarathi P90 TBT<=5T_iter (extra) | 7.25 | 6.00 (-17.2%) | 5.75 (-20.7%) | 5.75 (-20.7%) | **mixed4096** by +20.8% over pd_prio_go | 已判出 | 863923 |
| Sarathi P99 TBT<=10T_iter | 3.50 | >=7.5 (>=+114.3%) | >=9.5 (>=+171.4%) | >=9.5 (>=+171.4%) | undetermined (bounds overlap / grid too high) | 判不出 | 863923 |
| Sarathi P90 TBT<=10T_iter (extra) | >=9.5 | >=7.5 (n/a) | >=9.5 (n/a) | >=9.5 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 863923 |
| deadline TBT_slo=2T_iter @90% | 2.49 | 2.58 (+3.6%) | 2.55 (+2.4%) | 2.62 (+5.2%) | tie (<2%): pd_prio_go+chunk4096+SJF +1.6% over pd_prio_go | 已判出 | 863923 |
| deadline TBT_slo=2T_iter @99% | 1.20 | 1.25 (+4.2%) | 1.15 (-4.2%) | 1.25 (+4.2%) | tie (<2%): pd_prio_go+chunk4096+SJF +0.0% over pd_prio_go | 已判出 | 863923 |
| deadline TBT_slo=3T_iter @90% | 4.42 | 4.52 (+2.3%) | 4.29 (-2.9%) | 4.63 (+4.8%) | **pd_prio_go+chunk4096+SJF** by +2.4% over pd_prio_go | 已判出 | 863923 |
| deadline TBT_slo=3T_iter @99% | 3.00 | 1.75 (-41.7%) | 1.75 (-41.7%) | 3.11 (+3.7%) | **pd_prio_go+chunk4096+SJF** by +3.7% over mixed4096 | 已判出 | 863923 |
| deadline TBT_slo=5T_iter @90% | 5.93 | 6.01 (+1.3%) | 5.62 (-5.2%) | 6.34 (+6.9%) | **pd_prio_go+chunk4096+SJF** by +5.5% over pd_prio_go | 已判出 | 863923 |
| deadline TBT_slo=5T_iter @99% | 4.22 | 3.67 (-13.0%) | 3.33 (-21.1%) | 5.11 (+21.1%) | **pd_prio_go+chunk4096+SJF** by +21.1% over mixed4096 | 已判出 | 863923 |
| joint @90% | 2.09 | 4.02 (+92.3%) | 4.04 (+93.3%) | 4.09 (+95.7%) | tie (<2%): pd_prio_go+chunk4096+SJF +1.2% over pd_prio_go+chunk4096 | 已判出 | 863923 |
| joint @99% | 2.00 | 1.00 (-50.0%) | <1 (<-50.0%) | 4.00 (+100.0%) | **pd_prio_go+chunk4096+SJF** by +100.0% over mixed4096 | 已判出 | 863923 |

attainment per offered rate (req/s), v1 tight / deadline k=3 / joint:

- mixed4096 (863923): r1: 0.99 / 1.00 / 0.99; r2: 0.99 / 0.99 / 0.99; r3: 0.99 / 0.99 / 0.00; r4: 0.97 / 0.95 / 0.00; r5: 0.97 / 0.82 / 0.00; r6.5: 0.95 / 0.39 / 0.00; r8: 0.91 / 0.04 / 0.00; r9.5: 0.87 / 0.01 / 0.00
- pd_prio_go (863923): r1: 0.99 / 1.00 / 0.99; r2: 0.97 / 0.99 / 0.97; r3: 0.96 / 0.98 / 0.96; r4: 0.94 / 0.94 / 0.94; r4.5: 0.93 / 0.90 / 0.00; r5.5: 0.90 / 0.81 / 0.00; r6.5: 0.86 / 0.43 / 0.00; r7.5: 0.81 / 0.14 / 0.00
- pd_prio_go+chunk4096 (863923): r1: 0.99 / 1.00 / 0.99; r2: 0.96 / 0.99 / 0.96; r3: 0.95 / 0.96 / 0.95; r4: 0.94 / 0.93 / 0.94; r5: 0.89 / 0.83 / 0.00; r6.5: 0.83 / 0.46 / 0.00; r8: 0.73 / 0.03 / 0.00; r9.5: 0.62 / 0.01 / 0.00
- pd_prio_go+chunk4096+SJF (863923): r1: 1.00 / 1.00 / 1.00; r2: 1.00 / 1.00 / 1.00; r3: 1.00 / 0.99 / 1.00; r4: 0.99 / 0.96 / 0.99; r5: 0.99 / 0.86 / 0.00; r6.5: 0.96 / 0.48 / 0.00; r8: 0.88 / 0.04 / 0.00; r9.5: 0.83 / 0.01 / 0.00

### (a) Poisson, round C (job 857477, low+v1 grid)

> [!superseded] pd_prio_go 與 pd_prio_go+EAGLE3 兩欄被 round D (延後釋放，a 見上) 取代：這裡是 fence2 版（prefill 多等一個 decode 步）。mixed4096／mixed4096+EAGLE3／MuxWise 欄仍有效。

job ids: mixed4096 857477; mixed4096+EAGLE3 857477; pd_prio_go 857477; pd_prio_go+EAGLE3 857477; mixed4096 (control) 857572; muxwise_pub 857572

| SLO family | mixed4096 | mixed4096+EAGLE3 | pd_prio_go | pd_prio_go+EAGLE3 | mixed4096 (control) | muxwise_pub | winner among the same-job arms (margin vs runner-up) | 判定 | jobs |
|--|--:|--:|--:|--:|--:|--:|--|--|--|
| v1 tight @90% | 15.51 | 18.55 (+19.6%) | 12.33 (-20.5%) | 11.00 (-29.1%) | 15.51 | 10.31 (-33.5% vs control) | **mixed4096+EAGLE3** by +19.6% over mixed4096 | 已判出 | 857477／857572 |
| v1 tight @99% | 15.05 | 18.05 (+19.9%) | 8.83 (-41.3%) | 8.30 (-44.9%) | 15.05 | 9.00 (-40.2% vs control) | **mixed4096+EAGLE3** by +19.9% over mixed4096 | 已判出 | 857477／857572 |
| Sarathi P99 TBT<=2T_iter | <1 | <1 (n/a) [token: 1.75] | <1 (n/a) | <1 (n/a) [token: 1.75] | <1 | <1 (n/a vs control) | undetermined (bounds overlap / grid too high) | 判不出 | 857477／857572 |
| Sarathi P90 TBT<=2T_iter (extra) | 3.75 | 1.75 (-53.3%) [token: 3.75] | 3.75 (+0.0%) | 1.75 (-53.3%) [token: 6.50] | 3.75 | 1.75 (-53.3% vs control) | tie (<2%): pd_prio_go +0.0% over mixed4096 | 已判出 | 857477／857572 |
| Sarathi P99 TBT<=3T_iter | 1.75 | <1 (<-42.9%) [token: 3.75] | 3.75 (+114.3%) | 1.75 (+0.0%) [token: 3.75] | 1.75 | <1 (<-42.9% vs control) | **pd_prio_go** by +114.3% over mixed4096 | 已判出 | 857477／857572 |
| Sarathi P90 TBT<=3T_iter (extra) | 11.00 | 6.50 (-40.9%) [token: 12.50] | 3.75 (-65.9%) | 3.75 (-65.9%) [token: 12.00] | 11.00 | 3.75 (-65.9% vs control) | **mixed4096** by +69.2% over mixed4096+EAGLE3 | 已判出 | 857477／857572 |
| Sarathi P99 TBT<=5T_iter | 1.75 | 1.75 (+0.0%) [token: 3.75] | 9.50 (+442.9%) | 6.50 (+271.4%) [token: 12.00] | 1.75 | <1 (<-42.9% vs control) | **pd_prio_go** by +46.2% over pd_prio_go+EAGLE3 | 已判出 | 857477／857572 |
| Sarathi P90 TBT<=5T_iter (extra) | 11.00 | 12.50 (+13.6%) | 11.50 (+4.5%) | 12.00 (+9.1%) [token: 18.25] | 11.00 | 3.75 (-65.9% vs control) | **mixed4096+EAGLE3** by +4.2% over pd_prio_go+EAGLE3 | 已判出 | 857477／857572 |
| Sarathi P99 TBT<=10T_iter | 11.00 | 12.50 (+13.6%) | >=15 (>=+36.4%) | 18.25 (+65.9%) | 11.00 | 1.75 (-84.1% vs control) | undetermined (bounds overlap / grid too high) | 判不出 | 857477／857572 |
| Sarathi P90 TBT<=10T_iter (extra) | 14.50 | 12.50 (-13.8%) [token: 17.50] | >=15 (>=+3.4%) | 21.25 (+46.6%) [token: >=22] | 14.50 | 9.00 (-37.9% vs control) | undetermined (bounds overlap / grid too high) | 判不出 | 857477／857572 |
| deadline TBT_slo=2T_iter @90% | 3.02 | 8.76 (+190.1%) | 3.21 (+6.3%) | 8.77 (+190.4%) [token: 8.78] | 3.01 | 1.38 (-54.2% vs control) | tie (<2%): pd_prio_go+EAGLE3 +0.1% over mixed4096+EAGLE3 | 已判出 | 857477／857572 |
| deadline TBT_slo=2T_iter @99% | 2.55 | 6.20 (+143.1%) | 2.57 (+0.8%) | 6.29 (+146.7%) | 2.55 | <1 (<-60.8% vs control) | tie (<2%): pd_prio_go+EAGLE3 +1.5% over mixed4096+EAGLE3 | 已判出 | 857477／857572 |
| deadline TBT_slo=3T_iter @90% | 7.37 | 9.15 (+24.2%) [token: 9.16] | 8.31 (+12.8%) | 9.67 (+31.2%) [token: 9.69] | 7.05 | 2.79 (-60.4% vs control) | **pd_prio_go+EAGLE3** by +5.7% over mixed4096+EAGLE3 | 已判出 | 857477／857572 |
| deadline TBT_slo=3T_iter @99% | 5.24 | 8.12 (+55.0%) | 8.01 (+52.9%) | 8.17 (+55.9%) | 5.20 | 2.13 (-59.0% vs control) | tie (<2%): pd_prio_go+EAGLE3 +0.6% over mixed4096+EAGLE3 | 已判出 | 857477／857572 |
| deadline TBT_slo=5T_iter @90% | 10.52 | 12.84 (+22.1%) [token: 12.97] | 12.29 (+16.8%) | 12.37 (+17.6%) [token: 12.40] | 10.37 | 5.60 (-46.0% vs control) | **mixed4096+EAGLE3** by +3.8% over pd_prio_go+EAGLE3 | 已判出 | 857477／857572 |
| deadline TBT_slo=5T_iter @99% | 8.25 | 8.48 (+2.8%) [token: 8.50] | 9.25 (+12.1%) | 8.44 (+2.3%) | 8.24 | 5.06 (-38.6% vs control) | **pd_prio_go** by +9.1% over mixed4096+EAGLE3 | 已判出 | 857477／857572 |
| joint @90% | 1.15 | 1.15 (+0.0%) [token: 2.75] | 8.30 (+621.7%) | 5.30 (+360.9%) [token: 8.80] | 1.15 | <1 (<-13.0% vs control) | **pd_prio_go** by +56.6% over pd_prio_go+EAGLE3 | 已判出 | 857477／857572 |
| joint @99% | 1.02 | 1.02 (+0.0%) [token: 2.52] | 8.03 (+687.3%) | 5.03 (+393.1%) [token: 8.08] | 1.02 | <1 (<-2.0% vs control) | **pd_prio_go** by +59.6% over pd_prio_go+EAGLE3 | 已判出 | 857477／857572 |

attainment per offered rate (req/s), v1 tight / deadline k=3 / joint:

- mixed4096 (857477): r1: 1.00 / 1.00 / 1.00; r2.5: 1.00 / 1.00 / 0.00; r5: 1.00 / 1.00 / 0.00; r8: 1.00 / 0.87 / 0.00; r14: 1.00 / 0.01 / 0.00; r15: 1.00 / 0.00 / 0.00; r16: 0.81 / 0.00 / 0.00; r17: 0.69 / 0.00 / 0.00; r18: 0.35 / 0.00 / 0.00
- mixed4096+EAGLE3 (857477): r1: 1.00 / 1.00 / 1.00; r2.5: 1.00 / 1.00 / 0.00; r5: 1.00 / 1.00 / 0.00; r8: 1.00 / 1.00 / 0.00; r17: 1.00 / 0.22 / 0.00; r18: 1.00 / 0.06 / 0.00; r19: 0.82 / 0.03 / 0.00; r20: 0.94 / 0.03 / 0.00; r21: 0.55 / 0.01 / 0.00
- pd_prio_go (857477): r1: 1.00 / 1.00 / 1.00; r2.5: 1.00 / 1.00 / 1.00; r5: 1.00 / 1.00 / 1.00; r8: 1.00 / 0.99 / 1.00; r11: 0.96 / 0.09 / 0.00; r12: 0.94 / 0.04 / 0.00; r13: 0.82 / 0.02 / 0.00; r14: 0.80 / 0.01 / 0.00; r15: 0.66 / 0.01 / 0.00
- pd_prio_go+EAGLE3 (857477): r1: 1.00 / 1.00 / 1.00; r2.5: 1.00 / 1.00 / 1.00; r5: 1.00 / 1.00 / 1.00; r8: 1.00 / 1.00 / 0.00; r16: 0.73 / 0.52 / 0.00; r17.5: 0.44 / 0.20 / 0.00; r19: 0.29 / 0.10 / 0.00; r20.5: 0.17 / 0.08 / 0.00; r22: 0.03 / 0.02 / 0.00
- mixed4096 (control) (857572): r1: 1.00 / 1.00 / 1.00; r2.5: 1.00 / 1.00 / 0.00; r5: 1.00 / 1.00 / 0.00; r8: 1.00 / 0.85 / 0.00; r14: 1.00 / 0.01 / 0.00; r15: 1.00 / 0.00 / 0.00; r16: 0.80 / 0.00 / 0.00; r17: 0.68 / 0.00 / 0.00; r18: 0.35 / 0.00 / 0.00
- muxwise_pub (857572): r1: 1.00 / 1.00 / 0.00; r2.5: 1.00 / 0.99 / 0.00; r5: 1.00 / 0.24 / 0.00; r8: 1.00 / 0.01 / 0.00; r10: 0.98 / 0.00 / 0.00; r12: 0.46 / 0.00 / 0.00

### (b) Poisson, round C (job 857478, low+v1 grid)

> [!superseded] pd_prio_go 與 pd_prio_go+EAGLE3 兩欄被 round D (延後釋放，b 見上) 取代：這裡是 fence2 版（prefill 多等一個 decode 步）。mixed4096／mixed4096+EAGLE3／MuxWise 欄仍有效。

job ids: mixed4096 857478; mixed4096+EAGLE3 857478; pd_prio_go 857478; pd_prio_go+EAGLE3 857478; mixed4096 (control) 857572; muxwise_pub 857572

| SLO family | mixed4096 | mixed4096+EAGLE3 | pd_prio_go | pd_prio_go+EAGLE3 | mixed4096 (control) | muxwise_pub | winner among the same-job arms (margin vs runner-up) | 判定 | jobs |
|--|--:|--:|--:|--:|--:|--:|--|--|--|
| v1 tight @90% | 24.43 | 29.47 (+20.6%) | 19.39 (-20.6%) | 17.06 (-30.2%) | 24.42 | 7.62 (-68.8% vs control) | **mixed4096+EAGLE3** by +20.6% over mixed4096 | 已判出 | 857478／857572 |
| v1 tight @99% | 24.03 | 28.03 (+16.6%) | 15.03 (-37.5%) | 14.33 (-40.4%) | 24.03 | <2 (<-91.7% vs control) | **mixed4096+EAGLE3** by +16.6% over mixed4096 | 已判出 | 857478／857572 |
| Sarathi P99 TBT<=2T_iter | <2 | <2 (n/a) | <2 (n/a) | <2 (n/a) | <2 | <2 (n/a vs control) | undetermined (bounds overlap / grid too high) | 判不出 | 857478／857572 |
| Sarathi P90 TBT<=2T_iter (extra) | 3.50 | <2 (<-42.9%) [token: 3.50] | 3.50 (+0.0%) | <2 (<-42.9%) [token: 3.50] | 3.50 | <2 (<-42.9% vs control) | tie (<2%): pd_prio_go +0.0% over mixed4096 | 已判出 | 857478／857572 |
| Sarathi P99 TBT<=3T_iter | <2 | <2 (n/a) [token: 7.00] | 3.50 (>+75.0%) | <2 (n/a) [token: 3.50] | <2 | <2 (n/a vs control) | **pd_prio_go** by >+75.0% over mixed4096 | 已判出 | 857478／857572 |
| Sarathi P90 TBT<=3T_iter (extra) | 11.50 | 7.00 (-39.1%) [token: 11.50] | 7.00 (-39.1%) | 7.00 (-39.1%) [token: 11.50] | 11.50 | 3.50 (-69.6% vs control) | **mixed4096** by +64.3% over mixed4096+EAGLE3 | 已判出 | 857478／857572 |
| Sarathi P99 TBT<=5T_iter | 11.50 | 3.50 (-69.6%) [token: 7.00] | 16.00 (+39.1%) | 11.50 (+0.0%) [token: 15.00] | 18.00 | <2 (<-88.9% vs control) | **pd_prio_go** by +39.1% over mixed4096 | 已判出 | 857478／857572 |
| Sarathi P90 TBT<=5T_iter (extra) | 18.00 | 11.50 (-36.1%) [token: 20.00] | 19.00 (+5.6%) | 15.00 (-16.7%) [token: 26.50] | 18.00 | 6.75 (-62.5% vs control) | **pd_prio_go** by +5.6% over mixed4096 | 已判出 | 857478／857572 |
| Sarathi P99 TBT<=10T_iter | 25.00 | 20.00 (-20.0%) [token: 27.00] | >=26 (>=+4.0%) | >=28 (>=+12.0%) | 25.00 | <2 (<-92.0% vs control) | undetermined (bounds overlap / grid too high) | 判不出 | 857478／857572 |
| Sarathi P90 TBT<=10T_iter (extra) | >=30 | 29.00 (n/a) [token: >=34] | >=26 (n/a) | >=28 (n/a) | >=30 | 6.75 (n/a vs control) | undetermined (bounds overlap / grid too high) | 判不出 | 857478／857572 |
| deadline TBT_slo=2T_iter @90% | 2.33 | 7.05 (+202.6%) [token: 7.11] | 2.31 (-0.9%) | 6.38 (+173.8%) | 2.31 | <2 (<-13.4% vs control) | **mixed4096+EAGLE3** by +10.5% over pd_prio_go+EAGLE3 | 已判出 | 857478／857572 |
| deadline TBT_slo=2T_iter @99% | 2.03 | 2.67 (+31.5%) | 2.03 (+0.0%) | 2.75 (+35.5%) | 2.03 | <2 (<-1.5% vs control) | **pd_prio_go+EAGLE3** by +3.0% over mixed4096+EAGLE3 | 已判出 | 857478／857572 |
| deadline TBT_slo=3T_iter @90% | 9.85 | 15.16 (+53.9%) [token: 15.17] | 9.57 (-2.8%) | 15.46 (+57.0%) [token: 15.52] | 9.79 | <2 (<-79.6% vs control) | tie (<2%): pd_prio_go+EAGLE3 +2.0% over mixed4096+EAGLE3 | 已判出 | 857478／857572 |
| deadline TBT_slo=3T_iter @99% | 9.08 | 12.00 (+32.2%) | 9.06 (-0.2%) | 9.83 (+8.3%) | 9.08 | <2 (<-78.0% vs control) | **mixed4096+EAGLE3** by +22.1% over pd_prio_go+EAGLE3 | 已判出 | 857478／857572 |
| deadline TBT_slo=5T_iter @90% | 22.27 | 26.23 (+17.8%) [token: 26.26] | 20.35 (-8.6%) | 25.74 (+15.6%) [token: 25.83] | 22.26 | 5.04 (-77.4% vs control) | tie (<2%): mixed4096+EAGLE3 +1.9% over pd_prio_go+EAGLE3 | 已判出 | 857478／857572 |
| deadline TBT_slo=5T_iter @99% | 22.03 | 15.88 (-27.9%) [token: 15.94] | 19.67 (-10.7%) | 19.93 (-9.5%) [token: 19.96] | 22.03 | 2.39 (-89.2% vs control) | **mixed4096** by +10.5% over pd_prio_go+EAGLE3 | 已判出 | 857478／857572 |
| joint @90% | 9.50 | 2.30 (-75.8%) [token: 5.40] | 14.40 (+51.6%) | 9.50 (+0.0%) [token: 14.19] | 14.80 | <2 (<-86.5% vs control) | **pd_prio_go** by +51.6% over mixed4096 | 已判出 | 857478／857572 |
| joint @99% | 9.05 | 2.03 (-77.6%) [token: 5.04] | 14.04 (+55.1%) | 9.05 (+0.0%) [token: 14.01] | 14.08 | <2 (<-85.8% vs control) | **pd_prio_go** by +55.1% over mixed4096 | 已判出 | 857478／857572 |

attainment per offered rate (req/s), v1 tight / deadline k=3 / joint:

- mixed4096 (857478): r2: 1.00 / 1.00 / 1.00; r5: 1.00 / 1.00 / 1.00; r9: 1.00 / 1.00 / 1.00; r14: 1.00 / 0.41 / 0.00; r22: 1.00 / 0.00 / 0.00; r24: 1.00 / 0.00 / 0.00; r26: 0.54 / 0.00 / 0.00; r28: 0.38 / 0.00 / 0.00; r30: 0.29 / 0.00 / 0.00
- mixed4096+EAGLE3 (857478): r2: 1.00 / 1.00 / 1.00; r5: 1.00 / 1.00 / 0.00; r9: 1.00 / 1.00 / 0.00; r14: 1.00 / 0.98 / 0.00; r26: 1.00 / 0.12 / 0.00; r28: 0.99 / 0.09 / 0.00; r30: 0.87 / 0.08 / 0.00; r32: 0.72 / 0.07 / 0.00; r34: 0.40 / 0.02 / 0.00
- pd_prio_go (857478): r2: 1.00 / 1.00 / 1.00; r5: 1.00 / 1.00 / 1.00; r9: 1.00 / 1.00 / 1.00; r14: 1.00 / 0.12 / 1.00; r18: 0.96 / 0.01 / 0.00; r20: 0.87 / 0.01 / 0.00; r22: 0.73 / 0.00 / 0.00; r24: 0.65 / 0.00 / 0.00; r26: 0.36 / 0.00 / 0.00
- pd_prio_go+EAGLE3 (857478): r2: 1.00 / 1.00 / 1.00; r5: 1.00 / 1.00 / 1.00; r9: 1.00 / 1.00 / 1.00; r14: 1.00 / 0.96 / 0.00; r16: 0.96 / 0.88 / 0.00; r19: 0.80 / 0.52 / 0.00; r22: 0.65 / 0.35 / 0.00; r25: 0.54 / 0.23 / 0.00; r28: 0.35 / 0.08 / 0.00
- mixed4096 (control) (857572): r2: 1.00 / 1.00 / 1.00; r5: 1.00 / 1.00 / 1.00; r9: 1.00 / 1.00 / 1.00; r14: 1.00 / 0.37 / 1.00; r22: 1.00 / 0.00 / 0.00; r24: 1.00 / 0.00 / 0.00; r26: 0.54 / 0.00 / 0.00; r28: 0.36 / 0.00 / 0.00; r30: 0.29 / 0.00 / 0.00
- muxwise_pub (857572): r2: 0.98 / 0.79 / 0.00; r5: 0.93 / 0.01 / 0.00; r6: 0.93 / 0.00 / 0.00; r7.5: 0.90 / 0.00 / 0.00; r9: 0.86 / 0.00 / 0.00; r14: 0.19 / 0.00 / 0.00

### (c) Poisson, round C (job 857578, low+v1 grid)

> [!superseded] pd_prio_go 與 pd_prio_go+EAGLE3 兩欄被 round D (延後釋放，c 見上) 取代：這裡是 fence2 版（prefill 多等一個 decode 步）。mixed4096／mixed4096+EAGLE3／MuxWise 欄仍有效。

job ids: mixed4096 857578; mixed4096+EAGLE3 857578; pd_prio_go 857578; pd_prio_go+EAGLE3 857578; mixed4096 (control) 857630; muxwise_pub 857630

| SLO family | mixed4096 | mixed4096+EAGLE3 | pd_prio_go | pd_prio_go+EAGLE3 | mixed4096 (control) | muxwise_pub | winner among the same-job arms (margin vs runner-up) | 判定 | jobs |
|--|--:|--:|--:|--:|--:|--:|--|--|--|
| v1 tight @90% | >=3.5 | >=4.25 (n/a) | 3.46 (n/a) | 3.86 (n/a) | >=3.5 | 2.56 (n/a vs control) | undetermined (bounds overlap / grid too high) | 判不出 | 857578／857630 |
| v1 tight @99% | 3.03 | 3.70 (+22.1%) | 2.25 (-25.7%) | 2.06 (-32.0%) | 3.03 | 2.28 (-24.8% vs control) | **mixed4096+EAGLE3** by +22.1% over mixed4096 | 已判出 | 857578／857630 |
| Sarathi P99 TBT<=2T_iter | <0.5 | <0.5 (n/a) | <0.5 (n/a) | <0.5 (n/a) | 0.75 [token: <0.5] | <0.5 (<-33.3% vs control) | undetermined (bounds overlap / grid too high) | 判不出 | 857578／857630 |
| Sarathi P90 TBT<=2T_iter (extra) | 1.38 | 0.75 (-45.7%) [token: 2.62] | 0.75 (-45.7%) | 0.75 (-45.7%) [token: 1.38] | 1.38 | 0.75 (-45.7% vs control) | **mixed4096** by +84.0% over mixed4096+EAGLE3 | 已判出 | 857578／857630 |
| Sarathi P99 TBT<=3T_iter | 0.75 | <0.5 (<-33.3%) [token: 0.75] | <0.5 (<-33.3%) | <0.5 (<-33.3%) [token: 0.75] | 0.75 | <0.5 (<-33.3% vs control) | **mixed4096** by >+50.0% over mixed4096+EAGLE3 | 已判出 | 857578／857630 |
| Sarathi P90 TBT<=3T_iter (extra) | 2.25 | 2.62 (+16.4%) | 1.38 (-38.7%) | 1.38 (-38.7%) [token: 2.75] | 2.25 | 1.38 (-38.7% vs control) | **mixed4096+EAGLE3** by +16.4% over mixed4096 | 已判出 | 857578／857630 |
| Sarathi P99 TBT<=5T_iter | 0.75 | <0.5 (<-33.3%) [token: 1.38] | 1.38 (+84.0%) [token: 2.38] | <0.5 (<-33.3%) [token: 1.38] | 0.75 | 0.75 (+0.0% vs control) | **pd_prio_go** by +84.0% over mixed4096 | 已判出 | 857578／857630 |
| Sarathi P90 TBT<=5T_iter (extra) | 2.25 [token: 2.88] | 2.62 (+16.4%) [token: 3.62] | 2.38 (+5.8%) | 1.38 (-38.7%) [token: 3.92] | 2.25 [token: 2.88] | 2.00 (-11.1% vs control) | **mixed4096+EAGLE3** by +10.1% over pd_prio_go | 已判出 | 857578／857630 |
| Sarathi P99 TBT<=10T_iter | 0.75 | 0.75 (+0.0%) [token: 1.38] | 3.12 (+316.0%) | 2.75 (+266.7%) [token: 3.92] | 0.75 | 2.00 (+166.7% vs control) | **pd_prio_go** by +13.5% over pd_prio_go+EAGLE3 | 已判出 | 857578／857630 |
| Sarathi P90 TBT<=10T_iter (extra) | 2.88 | 2.62 (-9.0%) [token: 3.62] | >=3.75 (>=+30.2%) | 4.28 (+48.6%) [token: >=4.8] | 2.88 | 2.50 (-13.2% vs control) | undetermined (bounds overlap / grid too high) | 判不出 | 857578／857630 |
| deadline TBT_slo=2T_iter @90% | 1.79 | 2.04 (+14.0%) [token: 2.05] | 1.82 (+1.7%) | 2.18 (+21.8%) | 1.79 | 1.40 (-21.8% vs control) | **pd_prio_go+EAGLE3** by +6.9% over mixed4096+EAGLE3 | 已判出 | 857578／857630 |
| deadline TBT_slo=2T_iter @99% | 1.10 | 1.28 (+16.4%) | 1.12 (+1.8%) | 1.56 (+41.8%) | 1.10 | 1.04 (-5.5% vs control) | **pd_prio_go+EAGLE3** by +21.9% over mixed4096+EAGLE3 | 已判出 | 857578／857630 |
| deadline TBT_slo=3T_iter @90% | 1.97 | 2.24 (+13.7%) | 2.06 (+4.6%) | 2.58 (+31.0%) [token: 2.59] | 1.97 | 1.82 (-7.6% vs control) | **pd_prio_go+EAGLE3** by +15.2% over mixed4096+EAGLE3 | 已判出 | 857578／857630 |
| deadline TBT_slo=3T_iter @99% | 1.38 | 1.80 (+30.4%) | 1.78 (+29.0%) | 1.83 (+32.6%) | 1.38 | 1.14 (-17.4% vs control) | tie (<2%): pd_prio_go+EAGLE3 +1.7% over mixed4096+EAGLE3 | 已判出 | 857578／857630 |
| deadline TBT_slo=5T_iter @90% | 2.58 | 2.59 (+0.4%) | 3.04 (+17.8%) | 3.61 (+39.9%) | 2.77 | 2.08 (-24.9% vs control) | **pd_prio_go+EAGLE3** by +18.8% over pd_prio_go | 已判出 | 857578／857630 |
| deadline TBT_slo=5T_iter @99% | 1.83 | 1.83 (+0.0%) | 1.92 (+4.9%) | 1.94 (+6.0%) | 1.86 | 1.78 (-4.3% vs control) | tie (<2%): pd_prio_go+EAGLE3 +1.0% over pd_prio_go | 已判出 | 857578／857630 |
| joint @90% | 0.55 | <0.5 (<-9.1%) [token: 1.07] | 1.07 (+94.5%) [token: 1.88] | <0.5 (<-9.1%) [token: 1.07] | 0.55 | 0.55 (+0.0% vs control) | **pd_prio_go** by +94.5% over mixed4096 | 已判出 | 857578／857630 |
| joint @99% | 0.51 | <0.5 (<-2.0%) [token: 1.01] | 1.01 (+98.0%) [token: 1.76] | <0.5 (<-2.0%) [token: 1.01] | 0.51 | 0.51 (+0.0% vs control) | **pd_prio_go** by +98.0% over mixed4096 | 已判出 | 857578／857630 |

attainment per offered rate (req/s), v1 tight / deadline k=3 / joint:

- mixed4096 (857578): r0.5: 1.00 / 1.00 / 1.00; r1: 1.00 / 1.00 / 0.00; r1.75: 1.00 / 0.98 / 0.00; r2.75: 1.00 / 0.61 / 0.00; r3: 1.00 / 0.31 / 0.00; r3.25: 0.92 / 0.33 / 0.00; r3.5: 0.91 / 0.21 / 0.00
- mixed4096+EAGLE3 (857578): r0.5: 1.00 / 1.00 / 0.00; r1: 1.00 / 1.00 / 0.00; r1.75: 1.00 / 1.00 / 0.00; r3.5: 1.00 / 0.64 / 0.00; r3.75: 0.99 / 0.44 / 0.00; r4: 0.91 / 0.49 / 0.00; r4.25: 0.94 / 0.40 / 0.00
- pd_prio_go (857578): r0.5: 1.00 / 1.00 / 1.00; r1: 1.00 / 1.00 / 1.00; r1.75: 1.00 / 1.00 / 0.00; r3: 0.97 / 0.59 / 0.00; r3.25: 0.97 / 0.30 / 0.00; r3.5: 0.89 / 0.33 / 0.00; r3.75: 0.91 / 0.24 / 0.00
- pd_prio_go+EAGLE3 (857578): r0.5: 1.00 / 1.00 / 0.00; r1: 1.00 / 1.00 / 0.00; r1.75: 1.00 / 1.00 / 0.00; r3.75: 0.94 / 0.76 / 0.00; r4.1: 0.82 / 0.55 / 0.00; r4.45: 0.69 / 0.49 / 0.00; r4.8: 0.53 / 0.35 / 0.00
- mixed4096 (control) (857630): r0.5: 1.00 / 1.00 / 1.00; r1: 1.00 / 1.00 / 0.00; r1.75: 1.00 / 0.98 / 0.00; r2.75: 1.00 / 0.61 / 0.00; r3: 1.00 / 0.32 / 0.00; r3.25: 0.93 / 0.35 / 0.00; r3.5: 0.93 / 0.21 / 0.00
- muxwise_pub (857630): r0.5: 1.00 / 1.00 / 1.00; r1: 1.00 / 1.00 / 0.00; r1.75: 1.00 / 0.95 / 0.00; r2.25: 1.00 / 0.63 / 0.00; r2.75: 0.84 / 0.28 / 0.00; r3.25: 0.59 / 0.02 / 0.00

### (d) Poisson, round C (job 857523, low+v1 grid)

> [!superseded] pd_prio_go 與 pd_prio_go+EAGLE3 兩欄被 round D (延後釋放，d 見上) 取代：這裡是 fence2 版（prefill 多等一個 decode 步）。mixed4096／mixed4096+EAGLE3／MuxWise 欄仍有效。

job ids: mixed4096 857523; mixed4096+EAGLE3 857523; pd_prio_go 857523; pd_prio_go+EAGLE3 857523; mixed4096 (control) 857630; muxwise_pub 857630

| SLO family | mixed4096 | mixed4096+EAGLE3 | pd_prio_go | pd_prio_go+EAGLE3 | mixed4096 (control) | muxwise_pub | winner among the same-job arms (margin vs runner-up) | 判定 | jobs |
|--|--:|--:|--:|--:|--:|--:|--|--|--|
| v1 tight @90% | 8.12 | 8.14 (+0.2%) | 5.14 (-36.7%) | 5.35 (-34.1%) | 8.14 | 3.54 (-56.5% vs control) | tie (<2%): mixed4096+EAGLE3 +0.2% over mixed4096 | 已判出 | 857523／857630 |
| v1 tight @99% | 3.12 | 1.00 (-67.9%) | 1.00 (-67.9%) | 1.00 (-67.9%) | 1.00 | <1 (<+0.0% vs control) | **mixed4096** by +212.0% over mixed4096+EAGLE3 | 已判出 | 857523／857630 |
| Sarathi P99 TBT<=2T_iter | <1 | <1 (n/a) | <1 (n/a) | <1 (n/a) | <1 | <1 (n/a vs control) | undetermined (bounds overlap / grid too high) | 判不出 | 857523／857630 |
| Sarathi P90 TBT<=2T_iter (extra) | 2.50 | <1 (<-60.0%) [token: 3.50] | 2.50 (+0.0%) | <1 (<-60.0%) [token: 3.50] | 2.50 | 1.50 (-40.0% vs control) | tie (<2%): pd_prio_go +0.0% over mixed4096 | 已判出 | 857523／857630 |
| Sarathi P99 TBT<=3T_iter | 1.50 [token: 2.50] | <1 (<-33.3%) [token: 2.50] | <1 (<-33.3%) | <1 (<-33.3%) [token: 2.50] | 1.50 [token: 2.50] | <1 (<-33.3% vs control) | **mixed4096** by >+50.0% over mixed4096+EAGLE3 | 已判出 | 857523／857630 |
| Sarathi P90 TBT<=3T_iter (extra) | 5.75 | 4.50 (-21.7%) [token: 7.25] | 4.25 (-26.1%) | 3.50 (-39.1%) [token: 7.50] | 5.75 | 3.50 (-39.1% vs control) | **mixed4096** by +27.8% over mixed4096+EAGLE3 | 已判出 | 857523／857630 |
| Sarathi P99 TBT<=5T_iter | 2.50 | 2.50 (+0.0%) [token: 4.50] | 4.25 (+70.0%) | <1 (<-60.0%) [token: 4.50] | 2.50 | 1.50 (-40.0% vs control) | **pd_prio_go** by +70.0% over mixed4096 | 已判出 | 857523／857630 |
| Sarathi P90 TBT<=5T_iter (extra) | 5.75 | 7.25 (+26.1%) [token: >=9.5] | 6.00 (+4.3%) | 6.50 (+13.0%) [token: >=8] | 7.25 | 3.50 (-51.7% vs control) [token: 4.50] | **mixed4096+EAGLE3** by +11.5% over pd_prio_go+EAGLE3 | 已判出 | 857523／857630 |
| Sarathi P99 TBT<=10T_iter | 3.50 | 2.50 (-28.6%) [token: 4.50] | >=7.5 (>=+114.3%) | >=8 (>=+128.6%) | 3.50 | 2.50 (-28.6% vs control) | undetermined (bounds overlap / grid too high) | 判不出 | 857523／857630 |
| Sarathi P90 TBT<=10T_iter (extra) | >=9.5 | >=9.5 (n/a) | >=7.5 (n/a) | >=8 (n/a) | >=9.5 | >=5 (n/a vs control) | undetermined (bounds overlap / grid too high) | 判不出 | 857523／857630 |
| deadline TBT_slo=2T_iter @90% | 2.39 | 3.91 (+63.6%) | 2.54 (+6.3%) | 4.07 (+70.3%) [token: 4.10] | 2.39 | <1 (<-58.2% vs control) | **pd_prio_go+EAGLE3** by +4.1% over mixed4096+EAGLE3 | 已判出 | 857523／857630 |
| deadline TBT_slo=2T_iter @99% | 1.18 | 1.20 (+1.7%) | 1.20 (+1.7%) | 1.20 (+1.7%) [token: 1.22] | 1.18 | <1 (<-15.3% vs control) | tie (<2%): pd_prio_go+EAGLE3 +0.0% over mixed4096+EAGLE3 | 已判出 | 857523／857630 |
| deadline TBT_slo=3T_iter @90% | 4.33 | 5.67 (+30.9%) [token: 5.71] | 4.36 (+0.7%) | 5.67 (+30.9%) | 4.35 | 1.72 (-60.5% vs control) | tie (<2%): pd_prio_go+EAGLE3 +0.0% over mixed4096+EAGLE3 | 已判出 | 857523／857630 |
| deadline TBT_slo=3T_iter @99% | 2.50 | 3.00 (+20.0%) | 1.75 (-30.0%) | 1.60 (-36.0%) | 2.50 | <1 (<-60.0% vs control) | **mixed4096+EAGLE3** by +20.0% over mixed4096 | 已判出 | 857523／857630 |
| deadline TBT_slo=5T_iter @90% | 5.82 | 8.09 (+39.0%) [token: 8.17] | 5.93 (+1.9%) | 7.29 (+25.3%) [token: 7.31] | 5.84 | 3.56 (-39.0% vs control) | **mixed4096+EAGLE3** by +11.0% over pd_prio_go+EAGLE3 | 已判出 | 857523／857630 |
| deadline TBT_slo=5T_iter @99% | 4.18 | 4.36 (+4.3%) [token: 4.40] | 3.67 (-12.2%) | 4.00 (-4.3%) | 4.20 | 1.43 (-66.0% vs control) | **mixed4096+EAGLE3** by +4.3% over mixed4096 | 已判出 | 857523／857630 |
| joint @90% | 2.09 | 2.08 (-0.5%) [token: 4.07] | 4.02 (+92.3%) | <1 (<-52.2%) [token: 4.05] | 2.09 | 1.08 (-48.3% vs control) | **pd_prio_go** by +92.3% over mixed4096 | 已判出 | 857523／857630 |
| joint @99% | 2.00 | 1.00 (-50.0%) | 1.00 (-50.0%) | <1 (<-50.0%) [token: 1.00] | 1.00 | <1 (<+0.0% vs control) | **mixed4096** by +100.0% over mixed4096+EAGLE3 | 已判出 | 857523／857630 |

attainment per offered rate (req/s), v1 tight / deadline k=3 / joint:

- mixed4096 (857523): r1: 0.99 / 1.00 / 0.99; r2: 0.99 / 0.99 / 0.99; r3: 0.99 / 0.99 / 0.00; r4: 0.97 / 0.94 / 0.00; r5: 0.97 / 0.81 / 0.00; r6.5: 0.95 / 0.35 / 0.00; r8: 0.90 / 0.04 / 0.00; r9.5: 0.86 / 0.00 / 0.00
- mixed4096+EAGLE3 (857523): r1: 0.99 / 1.00 / 0.99; r2: 0.98 / 1.00 / 0.98; r3: 0.99 / 0.99 / 0.00; r4: 0.96 / 0.97 / 0.00; r5: 0.96 / 0.91 / 0.00; r6.5: 0.94 / 0.88 / 0.00; r8: 0.90 / 0.73 / 0.00; r9.5: 0.87 / 0.60 / 0.00
- pd_prio_go (857523): r1: 0.99 / 1.00 / 0.99; r2: 0.96 / 0.99 / 0.96; r3: 0.96 / 0.97 / 0.96; r4: 0.94 / 0.93 / 0.94; r4.5: 0.92 / 0.89 / 0.00; r5.5: 0.89 / 0.79 / 0.00; r6.5: 0.85 / 0.43 / 0.00; r7.5: 0.79 / 0.13 / 0.00
- pd_prio_go+EAGLE3 (857523): r1: 0.99 / 1.00 / 0.00; r2: 0.96 / 0.98 / 0.00; r3: 0.96 / 0.99 / 0.00; r4: 0.94 / 0.95 / 0.00; r5: 0.91 / 0.92 / 0.00; r6: 0.88 / 0.89 / 0.00; r7: 0.84 / 0.79 / 0.00; r8: 0.77 / 0.74 / 0.00
- mixed4096 (control) (857630): r1: 0.99 / 1.00 / 0.99; r2: 0.99 / 0.99 / 0.99; r3: 0.99 / 0.99 / 0.00; r4: 0.97 / 0.94 / 0.00; r5: 0.97 / 0.82 / 0.00; r6.5: 0.95 / 0.36 / 0.00; r8: 0.90 / 0.04 / 0.00; r9.5: 0.87 / 0.01 / 0.00
- muxwise_pub (857630): r1: 0.97 / 0.99 / 0.97; r2: 0.93 / 0.87 / 0.00; r3: 0.92 / 0.58 / 0.00; r4: 0.88 / 0.30 / 0.00; r5: 0.81 / 0.05 / 0.00

### (a) gamma CV4, round C (job 857665)

> [!superseded] 本節被 F3_a_gamma（FINAL v3，最終 PD 版 pyhook41）取代；這裡的 PD 臂是 fence2 版。保留作稽核。

job ids: mixed4096 857665; mixed4096+EAGLE3 857665; pd_prio_go 857665; pd_prio_go+EAGLE3 857665; mixed4096 (control) 857687; muxwise_pub 857687

| SLO family | mixed4096 | mixed4096+EAGLE3 | pd_prio_go | pd_prio_go+EAGLE3 | mixed4096 (control) | muxwise_pub | winner among the same-job arms (margin vs runner-up) | 判定 | jobs |
|--|--:|--:|--:|--:|--:|--:|--|--|--|
| v1 tight @90% | 2.56 | 2.30 (-10.2%) | 1.11 (-56.6%) | 1.35 (-47.3%) | 2.60 | <0.5 (<-80.8% vs control) | **mixed4096** by +11.3% over mixed4096+EAGLE3 | 已判出 | 857665／857687 |
| v1 tight @99% | <0.5 | <0.5 (n/a) | <0.5 (n/a) | <0.5 (n/a) | <0.5 | <0.5 (n/a vs control) | undetermined (bounds overlap / grid too high) | 判不出 | 857665／857687 |
| Sarathi P99 TBT<=2T_iter | <0.5 | <0.5 (n/a) | <0.5 (n/a) | <0.5 (n/a) | <0.5 | <0.5 (n/a vs control) | undetermined (bounds overlap / grid too high) | 判不出 | 857665／857687 |
| Sarathi P90 TBT<=2T_iter (extra) | <0.5 | <0.5 (n/a) [token: 1.50] | <0.5 (n/a) | <0.5 (n/a) [token: 1.50] | <0.5 | <0.5 (n/a vs control) | undetermined (bounds overlap / grid too high) | 判不出 | 857665／857687 |
| Sarathi P99 TBT<=3T_iter | <0.5 | <0.5 (n/a) | <0.5 (n/a) | <0.5 (n/a) | <0.5 | <0.5 (n/a vs control) | undetermined (bounds overlap / grid too high) | 判不出 | 857665／857687 |
| Sarathi P90 TBT<=3T_iter (extra) | 3.50 | <0.5 (<-85.7%) [token: >=4] | 3.50 (+0.0%) | <0.5 (<-85.7%) [token: >=4] | 3.50 | 1.50 (-57.1% vs control) | tie (<2%): pd_prio_go +0.0% over mixed4096 | 已判出 | 857665／857687 |
| Sarathi P99 TBT<=5T_iter | <0.5 | <0.5 (n/a) | 1.50 (>+200.0%) | <0.5 (n/a) [token: 1.50] | <0.5 | <0.5 (n/a vs control) | **pd_prio_go** by >+200.0% over mixed4096 | 已判出 | 857665／857687 |
| Sarathi P90 TBT<=5T_iter (extra) | >=4 | >=4 (n/a) | >=4 (n/a) | 3.50 (n/a) [token: >=4] | >=4 | 3.50 (n/a vs control) | undetermined (bounds overlap / grid too high) | 判不出 | 857665／857687 |
| Sarathi P99 TBT<=10T_iter | 1.50 | <0.5 (<-66.7%) [token: 1.50] | >=4 (>=+166.7%) | >=4 (>=+166.7%) | 1.50 | >=4 (>=+166.7% vs control) | undetermined (bounds overlap / grid too high) | 判不出 | 857665／857687 |
| Sarathi P90 TBT<=10T_iter (extra) | >=4 | >=4 (n/a) | >=4 (n/a) | >=4 (n/a) | >=4 | >=4 (n/a vs control) | undetermined (bounds overlap / grid too high) | 判不出 | 857665／857687 |
| deadline TBT_slo=2T_iter @90% | <0.5 | <0.5 (n/a) | <0.5 (n/a) | <0.5 (n/a) | <0.5 | <0.5 (n/a vs control) | undetermined (bounds overlap / grid too high) | 判不出 | 857665／857687 |
| deadline TBT_slo=2T_iter @99% | <0.5 | <0.5 (n/a) | <0.5 (n/a) | <0.5 (n/a) | <0.5 | <0.5 (n/a vs control) | undetermined (bounds overlap / grid too high) | 判不出 | 857665／857687 |
| deadline TBT_slo=3T_iter @90% | <0.5 | <0.5 (n/a) | 1.28 (>+156.0%) | <0.5 (n/a) | <0.5 | <0.5 (n/a vs control) | **pd_prio_go** by >+156.0% over mixed4096 | 已判出 | 857665／857687 |
| deadline TBT_slo=3T_iter @99% | <0.5 | <0.5 (n/a) | <0.5 (n/a) | <0.5 (n/a) | <0.5 | <0.5 (n/a vs control) | undetermined (bounds overlap / grid too high) | 判不出 | 857665／857687 |
| deadline TBT_slo=5T_iter @90% | 2.23 | 1.97 (-11.7%) | 1.49 (-33.2%) | 1.85 (-17.0%) [token: 1.87] | 2.25 | <0.5 (<-77.8% vs control) | **mixed4096** by +13.2% over mixed4096+EAGLE3 | 已判出 | 857665／857687 |
| deadline TBT_slo=5T_iter @99% | 1.12 | <0.5 (<-55.4%) | <0.5 (<-55.4%) | <0.5 (<-55.4%) | 1.12 | <0.5 (<-55.4% vs control) | **mixed4096** by >+124.0% over mixed4096+EAGLE3 | 已判出 | 857665／857687 |
| joint @90% | <0.5 | <0.5 (n/a) | 1.03 (>+106.0%) | <0.5 (n/a) [token: 1.07] | <0.5 | <0.5 (n/a vs control) | **pd_prio_go** by >+106.0% over mixed4096 | 已判出 | 857665／857687 |
| joint @99% | <0.5 | <0.5 (n/a) | <0.5 (n/a) | <0.5 (n/a) | <0.5 | <0.5 (n/a vs control) | undetermined (bounds overlap / grid too high) | 判不出 | 857665／857687 |

attainment per offered rate (req/s), v1 tight / deadline k=3 / joint:

- mixed4096 (857665): r0.5: 0.98 / 0.87 / 0.00; r1: 1.00 / 1.00 / 0.00; r2: 0.95 / 0.71 / 0.00; r3: 0.86 / 0.63 / 0.00; r4: 0.78 / 0.43 / 0.00
- mixed4096+EAGLE3 (857665): r0.5: 0.96 / 0.86 / 0.00; r1: 1.00 / 1.00 / 0.00; r2: 0.93 / 0.79 / 0.00; r3: 0.83 / 0.67 / 0.00; r4: 0.75 / 0.49 / 0.00
- pd_prio_go (857665): r0.5: 0.92 / 0.90 / 0.92; r1: 0.93 / 1.00 / 0.93; r2: 0.65 / 0.64 / 0.00; r3: 0.63 / 0.63 / 0.00; r4: 0.55 / 0.46 / 0.00
- pd_prio_go+EAGLE3 (857665): r0.5: 0.90 / 0.86 / 0.00; r1: 0.97 / 1.00 / 0.97; r2: 0.77 / 0.76 / 0.00; r3: 0.69 / 0.66 / 0.00; r4: 0.55 / 0.51 / 0.00
- mixed4096 (control) (857687): r0.5: 0.98 / 0.87 / 0.00; r1: 1.00 / 1.00 / 0.00; r2: 0.96 / 0.71 / 0.00; r3: 0.86 / 0.61 / 0.00; r4: 0.78 / 0.43 / 0.00
- muxwise_pub (857687): r0.5: 0.80 / 0.76 / 0.00; r1: 0.89 / 0.87 / 0.00; r2: 0.60 / 0.43 / 0.00; r3: 0.51 / 0.37 / 0.00; r4: 0.46 / 0.25 / 0.00

### (d) gamma CV4, round C (jobs 857810+857811, same node)

> [!superseded] 本節被 F3_d_gamma（FINAL v3，最終 PD 版 pyhook41）取代；這裡的 PD 臂是 fence2 版。保留作稽核。

job ids: mixed4096 857810; mixed4096+EAGLE3 857810; pd_prio_go 857811; pd_prio_go+EAGLE3 857811

| SLO family | mixed4096 | mixed4096+EAGLE3 | pd_prio_go | pd_prio_go+EAGLE3 | winner among the same-job arms (margin vs runner-up) | 判定 | jobs |
|--|--:|--:|--:|--:|--|--|--|
| v1 tight @90% | <0.25 | <0.25 (n/a) | <0.25 (n/a) | <0.25 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857810／857811 |
| v1 tight @99% | <0.25 | <0.25 (n/a) | <0.25 (n/a) | <0.25 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857810／857811 |
| Sarathi P99 TBT<=2T_iter | <0.25 | <0.25 (n/a) | <0.25 (n/a) | <0.25 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857810／857811 |
| Sarathi P90 TBT<=2T_iter (extra) | <0.25 | <0.25 (n/a) | <0.25 (n/a) | <0.25 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857810／857811 |
| Sarathi P99 TBT<=3T_iter | <0.25 | <0.25 (n/a) | <0.25 (n/a) | <0.25 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857810／857811 |
| Sarathi P90 TBT<=3T_iter (extra) | 1.50 | 0.38 (-74.7%) [token: >=2] | 0.75 (-50.0%) | 0.38 (-74.7%) [token: >=2] | **mixed4096** by +100.0% over pd_prio_go | 已判出 | 857810／857811 |
| Sarathi P99 TBT<=5T_iter | <0.25 | <0.25 (n/a) [token: 0.75] | 1.50 (>+500.0%) | <0.25 (n/a) [token: 0.38] | **pd_prio_go** by >+500.0% over mixed4096 | 已判出 | 857810／857811 |
| Sarathi P90 TBT<=5T_iter (extra) | >=2 | >=2 (n/a) | >=2 (n/a) | >=2 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857810／857811 |
| Sarathi P99 TBT<=10T_iter | 0.75 | <0.25 (<-66.7%) [token: 1.50] | >=2 (>=+166.7%) | >=2 (>=+166.7%) | undetermined (bounds overlap / grid too high) | 判不出 | 857810／857811 |
| Sarathi P90 TBT<=10T_iter (extra) | >=2 | >=2 (n/a) | >=2 (n/a) | >=2 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857810／857811 |
| deadline TBT_slo=2T_iter @90% | <0.25 | <0.25 (n/a) | <0.25 (n/a) | <0.25 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857810／857811 |
| deadline TBT_slo=2T_iter @99% | <0.25 | <0.25 (n/a) | <0.25 (n/a) | <0.25 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857810／857811 |
| deadline TBT_slo=3T_iter @90% | <0.25 | <0.25 (n/a) | <0.25 (n/a) | <0.25 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857810／857811 |
| deadline TBT_slo=3T_iter @99% | <0.25 | <0.25 (n/a) | <0.25 (n/a) | <0.25 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857810／857811 |
| deadline TBT_slo=5T_iter @90% | <0.25 | <0.25 (n/a) | <0.25 (n/a) | <0.25 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857810／857811 |
| deadline TBT_slo=5T_iter @99% | <0.25 | <0.25 (n/a) | <0.25 (n/a) | <0.25 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857810／857811 |
| joint @90% | <0.25 | <0.25 (n/a) | <0.25 (n/a) | <0.25 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857810／857811 |
| joint @99% | <0.25 | <0.25 (n/a) | <0.25 (n/a) | <0.25 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857810／857811 |

attainment per offered rate (req/s), v1 tight / deadline k=3 / joint:

- mixed4096 (857810): r0.25: 0.81 / 0.84 / 0.00; r0.5: 0.81 / 0.80 / 0.00; r1: 0.71 / 0.58 / 0.00; r2: 0.70 / 0.41 / 0.00
- mixed4096+EAGLE3 (857810): r0.25: 0.81 / 0.83 / 0.00; r0.5: 0.80 / 0.79 / 0.00; r1: 0.71 / 0.66 / 0.00; r2: 0.70 / 0.54 / 0.00
- pd_prio_go (857811): r0.25: 0.78 / 0.85 / 0.78; r0.5: 0.78 / 0.79 / 0.78; r1: 0.68 / 0.58 / 0.68; r2: 0.57 / 0.49 / 0.00
- pd_prio_go+EAGLE3 (857811): r0.25: 0.78 / 0.82 / 0.00; r0.5: 0.74 / 0.79 / 0.00; r1: 0.66 / 0.67 / 0.00; r2: 0.53 / 0.54 / 0.00

### (a) Poisson ngram fair rerun (job 857380)

> [!superseded] 本節被 F3_a_ngram（FINAL v3，最終 PD 版 pyhook41）取代；這裡的 PD 臂是 fence2 版。保留作稽核。

job ids: chunk4096 857380; pd_prio_go 857380; chunk4096+ngram 857380; pd_prio_go+ngram 857380

| SLO family | chunk4096 | pd_prio_go | chunk4096+ngram | pd_prio_go+ngram | winner among the same-job arms (margin vs runner-up) | 判定 | jobs |
|--|--:|--:|--:|--:|--|--|--|
| v1 tight @90% | 14.22 | 12.31 (-13.4%) | 15.21 (+7.0%) | 11.56 (-18.7%) | **chunk4096+ngram** by +7.0% over chunk4096 | 已判出 | 857380 |
| v1 tight @99% | 14.02 | <11 (<-21.5%) | 13.54 (-3.4%) | 9.15 (-34.7%) | **chunk4096** by +3.5% over chunk4096+ngram | 已判出 | 857380 |
| Sarathi P99 TBT<=2T_iter | <14 | <11 (n/a) | <12 (n/a) | <9 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857380 |
| Sarathi P90 TBT<=2T_iter (extra) | <14 | <11 (n/a) | <12 (n/a) | <9 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857380 |
| Sarathi P99 TBT<=3T_iter | <14 | <11 (n/a) | <12 (n/a) | <9 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857380 |
| Sarathi P90 TBT<=3T_iter (extra) | <14 | <11 (n/a) | <12 (n/a) | <9 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857380 |
| Sarathi P99 TBT<=5T_iter | <14 | <11 (n/a) | <12 (n/a) | <9 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857380 |
| Sarathi P90 TBT<=5T_iter (extra) | <14 | 11.50 (n/a) | <12 (n/a) | <9 (n/a) [token: 12.00] | undetermined (bounds overlap / grid too high) | 判不出 | 857380 |
| Sarathi P99 TBT<=10T_iter | <14 | >=15 (n/a) | <12 (n/a) | 16.00 (>+14.3%) [token: >=17] | undetermined (bounds overlap / grid too high) | 判不出 | 857380 |
| Sarathi P90 TBT<=10T_iter (extra) | <14 | >=15 (n/a) | <12 (n/a) [token: 15.00] | >=17 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857380 |
| deadline TBT_slo=2T_iter @90% | <14 | <11 (n/a) | <12 (n/a) | <9 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857380 |
| deadline TBT_slo=2T_iter @99% | <14 | <11 (n/a) | <12 (n/a) | <9 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857380 |
| deadline TBT_slo=3T_iter @90% | <14 | <11 (n/a) | <12 (n/a) | 9.47 (n/a) [token: 9.51] | undetermined (bounds overlap / grid too high) | 判不出 | 857380 |
| deadline TBT_slo=3T_iter @99% | <14 | <11 (n/a) | <12 (n/a) | <9 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857380 |
| deadline TBT_slo=5T_iter @90% | <14 | 12.29 (n/a) | 12.02 (n/a) [token: 12.04] | 11.78 (n/a) [token: 11.83] | undetermined (bounds overlap / grid too high) | 判不出 | 857380 |
| deadline TBT_slo=5T_iter @99% | <14 | <11 (n/a) | <12 (n/a) | 9.67 (n/a) [token: 9.88] | undetermined (bounds overlap / grid too high) | 判不出 | 857380 |
| joint @90% | <14 | <11 (n/a) | <12 (n/a) | <9 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857380 |
| joint @99% | <14 | <11 (n/a) | <12 (n/a) | <9 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857380 |

attainment per offered rate (req/s), v1 tight / deadline k=3 / joint:

- chunk4096 (857380): r14: 1.00 / 0.01 / 0.00; r15: 0.55 / 0.00 / 0.00; r16: 0.42 / 0.00 / 0.00; r17: 0.26 / 0.00 / 0.00; r18: 0.11 / 0.00 / 0.00
- pd_prio_go (857380): r11: 0.97 / 0.09 / 0.00; r12: 0.93 / 0.03 / 0.00; r13: 0.83 / 0.02 / 0.00; r14: 0.80 / 0.01 / 0.00; r15: 0.66 / 0.01 / 0.00
- chunk4096+ngram (857380): r12: 1.00 / 0.50 / 0.00; r14: 0.99 / 0.15 / 0.00; r16: 0.84 / 0.03 / 0.00; r18: 0.51 / 0.01 / 0.00; r20: 0.12 / 0.00 / 0.00
- pd_prio_go+ngram (857380): r9: 0.99 / 0.93 / 0.00; r11: 0.95 / 0.79 / 0.00; r13: 0.77 / 0.53 / 0.00; r15: 0.65 / 0.38 / 0.00; r17: 0.37 / 0.13 / 0.00

### (b) Poisson ngram fair rerun (job 857380)

> [!superseded] 本節被 F3_b_ngram（FINAL v3，最終 PD 版 pyhook41）取代；這裡的 PD 臂是 fence2 版。保留作稽核。

job ids: chunk4096 857380; pd_prio_go 857380; chunk4096+ngram 857380; pd_prio_go+ngram 857380

| SLO family | chunk4096 | pd_prio_go | chunk4096+ngram | pd_prio_go+ngram | winner among the same-job arms (margin vs runner-up) | 判定 | jobs |
|--|--:|--:|--:|--:|--|--|--|
| v1 tight @90% | 22.32 | 19.43 (-12.9%) | <20 (<-10.4%) | 20.04 (-10.2%) | **chunk4096** by +11.4% over pd_prio_go+ngram | 已判出 | 857380 |
| v1 tight @99% | 22.03 | <18 (<-18.3%) | <20 (<-9.2%) | <16 (<-27.4%) | **chunk4096** by >+10.2% over chunk4096+ngram | 已判出 | 857380 |
| Sarathi P99 TBT<=2T_iter | <22 | <18 (n/a) | <20 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857380 |
| Sarathi P90 TBT<=2T_iter (extra) | <22 | <18 (n/a) | <20 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857380 |
| Sarathi P99 TBT<=3T_iter | <22 | <18 (n/a) | <20 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857380 |
| Sarathi P90 TBT<=3T_iter (extra) | <22 | <18 (n/a) | <20 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857380 |
| Sarathi P99 TBT<=5T_iter | <22 | <18 (n/a) | <20 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857380 |
| Sarathi P90 TBT<=5T_iter (extra) | <22 | 19.00 (n/a) | <20 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857380 |
| Sarathi P99 TBT<=10T_iter | <22 | >=26 (n/a) | <20 (n/a) | 20.50 (n/a) [token: >=28] | **pd_prio_go** by >+18.2% over chunk4096 | 已判出 | 857380 |
| Sarathi P90 TBT<=10T_iter (extra) | 29.00 | >=26 (n/a) | <20 (<-31.0%) | >=28 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857380 |
| deadline TBT_slo=2T_iter @90% | <22 | <18 (n/a) | <20 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857380 |
| deadline TBT_slo=2T_iter @99% | <22 | <18 (n/a) | <20 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857380 |
| deadline TBT_slo=3T_iter @90% | <22 | <18 (n/a) | <20 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857380 |
| deadline TBT_slo=3T_iter @99% | <22 | <18 (n/a) | <20 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857380 |
| deadline TBT_slo=5T_iter @90% | <22 | 20.23 (n/a) | <20 (n/a) | >=28 (n/a) | **pd_prio_go+ngram** by >+27.3% over chunk4096 | 已判出 | 857380 |
| deadline TBT_slo=5T_iter @99% | <22 | 18.54 (n/a) | <20 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857380 |
| joint @90% | <22 | <18 (n/a) | <20 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857380 |
| joint @99% | <22 | <18 (n/a) | <20 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857380 |

attainment per offered rate (req/s), v1 tight / deadline k=3 / joint:

- chunk4096 (857380): r22: 1.00 / 0.00 / 0.00; r24: 0.38 / 0.00 / 0.00; r26: 0.36 / 0.00 / 0.00; r28: 0.30 / 0.00 / 0.00; r30: 0.26 / 0.00 / 0.00
- pd_prio_go (857380): r18: 0.96 / 0.01 / 0.00; r20: 0.87 / 0.00 / 0.00; r22: 0.72 / 0.00 / 0.00; r24: 0.62 / 0.00 / 0.00; r26: 0.40 / 0.00 / 0.00
- chunk4096+ngram (857380): r20: 0.64 / 0.04 / 0.00; r24: 0.31 / 0.04 / 0.00; r28: 0.27 / 0.02 / 0.00; r32: 0.23 / 0.01 / 0.00; r36: 0.19 / 0.00 / 0.00
- pd_prio_go+ngram (857380): r16: 0.97 / 0.60 / 0.00; r19: 0.92 / 0.83 / 0.00; r22: 0.85 / 0.83 / 0.00; r25: 0.83 / 0.85 / 0.00; r28: 0.69 / 0.75 / 0.00

### (c) Poisson ngram fair rerun (job 857849)

> [!superseded] 本節被 F3_c_ngram（FINAL v3，最終 PD 版 pyhook41）取代；這裡的 PD 臂是 fence2 版。保留作稽核。

job ids: chunk4096 857849; pd_prio_go 857849; chunk4096+ngram 857849; pd_prio_go+ngram 857849

| SLO family | chunk4096 | pd_prio_go | chunk4096+ngram | pd_prio_go+ngram | winner among the same-job arms (margin vs runner-up) | 判定 | jobs |
|--|--:|--:|--:|--:|--|--|--|
| v1 tight @90% | 3.07 | 3.42 (+11.4%) | 4.12 (+34.2%) | 3.42 (+11.4%) | **chunk4096+ngram** by +20.5% over pd_prio_go | 已判出 | 857849 |
| v1 tight @99% | 2.79 | <3 (n/a) | 3.31 (+18.6%) | 3.01 (+7.9%) | **chunk4096+ngram** by +10.0% over pd_prio_go+ngram | 已判出 | 857849 |
| Sarathi P99 TBT<=2T_iter | <2.75 | <3 (n/a) | <2.5 (n/a) | <2.5 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857849 |
| Sarathi P90 TBT<=2T_iter (extra) | <2.75 | <3 (n/a) | <2.5 (n/a) | <2.5 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857849 |
| Sarathi P99 TBT<=3T_iter | <2.75 | <3 (n/a) | <2.5 (n/a) | <2.5 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857849 |
| Sarathi P90 TBT<=3T_iter (extra) | <2.75 | <3 (n/a) | <2.5 (n/a) [token: 2.75] | <2.5 (n/a) [token: 2.75] | undetermined (bounds overlap / grid too high) | 判不出 | 857849 |
| Sarathi P99 TBT<=5T_iter | <2.75 | <3 (n/a) | <2.5 (n/a) | <2.5 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857849 |
| Sarathi P90 TBT<=5T_iter (extra) | >=3.5 | <3 (n/a) | 3.25 (n/a) [token: 4.25] | <2.5 (n/a) [token: 3.75] | **chunk4096** by +7.7% over chunk4096+ngram | 已判出 | 857849 |
| Sarathi P99 TBT<=10T_iter | <2.75 | 3.12 (>+13.5%) | <2.5 (n/a) | 3.25 (>+18.2%) [token: >=4.5] | **pd_prio_go+ngram** by +4.2% over pd_prio_go | 已判出 | 857849 |
| Sarathi P90 TBT<=10T_iter (extra) | >=3.5 | >=3.75 (n/a) | 4.25 (n/a) [token: >=4.5] | >=4.5 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857849 |
| deadline TBT_slo=2T_iter @90% | <2.75 | <3 (n/a) | <2.5 (n/a) | 3.07 (>+11.6%) | **pd_prio_go+ngram** by >+2.3% over pd_prio_go | 已判出 | 857849 |
| deadline TBT_slo=2T_iter @99% | <2.75 | <3 (n/a) | <2.5 (n/a) | <2.5 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857849 |
| deadline TBT_slo=3T_iter @90% | <2.75 | <3 (n/a) | 2.95 (>+7.3%) [token: 2.97] | 3.26 (>+18.5%) | **pd_prio_go+ngram** by >+8.7% over pd_prio_go | 已判出 | 857849 |
| deadline TBT_slo=3T_iter @99% | <2.75 | <3 (n/a) | <2.5 (n/a) | 2.61 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857849 |
| deadline TBT_slo=5T_iter @90% | <2.75 | 3.05 (>+10.9%) | 3.18 (>+15.6%) [token: 3.19] | 3.40 (>+23.6%) [token: 3.41] | **pd_prio_go+ngram** by +6.9% over chunk4096+ngram | 已判出 | 857849 |
| deadline TBT_slo=5T_iter @99% | <2.75 | <3 (n/a) | <2.5 (n/a) [token: 2.50] | 3.00 (>+9.1%) | **pd_prio_go+ngram** by >+0.0% over pd_prio_go | 已判出 | 857849 |
| joint @90% | <2.75 | <3 (n/a) | <2.5 (n/a) | <2.5 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857849 |
| joint @99% | <2.75 | <3 (n/a) | <2.5 (n/a) | <2.5 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857849 |

attainment per offered rate (req/s), v1 tight / deadline k=3 / joint:

- chunk4096 (857849): r2.75: 1.00 / 0.58 / 0.00; r3: 0.94 / 0.28 / 0.00; r3.25: 0.79 / 0.22 / 0.00; r3.5: 0.63 / 0.10 / 0.00
- pd_prio_go (857849): r3: 0.98 / 0.65 / 0.00; r3.25: 0.97 / 0.31 / 0.00; r3.5: 0.87 / 0.30 / 0.00; r3.75: 0.91 / 0.17 / 0.00
- chunk4096+ngram (857849): r2.5: 1.00 / 0.95 / 0.00; r3: 1.00 / 0.89 / 0.00; r3.5: 0.98 / 0.67 / 0.00; r4: 0.98 / 0.50 / 0.00; r4.5: 0.64 / 0.25 / 0.00
- pd_prio_go+ngram (857849): r2.5: 1.00 / 0.99 / 0.00; r3: 0.99 / 0.98 / 0.00; r3.5: 0.88 / 0.83 / 0.00; r4: 0.90 / 0.82 / 0.00; r4.5: 0.40 / 0.33 / 0.00

### (c) Poisson overlap A/B (job 857687; thresholds from mixed4096 solo of job 857578)

> [!superseded] 本節被 F3_c_overlap（FINAL v3，最終 PD 版 pyhook41）取代；這裡的 PD 臂是 fence2 版。保留作稽核。

job ids: pd_prio_g 857687; pd_prio_go 857687

| SLO family | pd_prio_g | pd_prio_go | winner among the same-job arms (margin vs runner-up) | 判定 | jobs |
|--|--:|--:|--|--|--|
| v1 tight @90% | 3.45 | 3.40 (-1.4%) | tie (<2%): pd_prio_g +1.5% over pd_prio_go | 已判出 | 857687 |
| v1 tight @99% | 3.05 | <3 (<-1.6%) | **pd_prio_g** by >+1.7% over pd_prio_go | 已判出 | 857687 |
| Sarathi P99 TBT<=2T_iter | <3 | <3 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857687 |
| Sarathi P90 TBT<=2T_iter (extra) | <3 | <3 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857687 |
| Sarathi P99 TBT<=3T_iter | <3 | <3 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857687 |
| Sarathi P90 TBT<=3T_iter (extra) | <3 | <3 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857687 |
| Sarathi P99 TBT<=5T_iter | <3 | <3 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857687 |
| Sarathi P90 TBT<=5T_iter (extra) | <3 | <3 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857687 |
| Sarathi P99 TBT<=10T_iter | 3.12 | 3.12 (+0.0%) | tie (<2%): pd_prio_go +0.0% over pd_prio_g | 已判出 | 857687 |
| Sarathi P90 TBT<=10T_iter (extra) | 3.62 | >=3.75 (>=+3.6%) | **pd_prio_go** by +3.6% over pd_prio_g | 已判出 | 857687 |
| deadline TBT_slo=2T_iter @90% | <3 | <3 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857687 |
| deadline TBT_slo=2T_iter @99% | <3 | <3 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857687 |
| deadline TBT_slo=3T_iter @90% | <3 | <3 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857687 |
| deadline TBT_slo=3T_iter @99% | <3 | <3 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857687 |
| deadline TBT_slo=5T_iter @90% | <3 | 3.05 (>+1.7%) | **pd_prio_go** by >+1.7% over pd_prio_g | 已判出 | 857687 |
| deadline TBT_slo=5T_iter @99% | <3 | <3 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857687 |
| joint @90% | <3 | <3 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857687 |
| joint @99% | <3 | <3 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 857687 |

attainment per offered rate (req/s), v1 tight / deadline k=3 / joint:

- pd_prio_g (857687): r3: 0.99 / 0.52 / 0.00; r3.25: 0.97 / 0.24 / 0.00; r3.5: 0.88 / 0.17 / 0.00; r3.75: 0.84 / 0.08 / 0.00
- pd_prio_go (857687): r3: 0.97 / 0.63 / 0.00; r3.25: 0.97 / 0.31 / 0.00; r3.5: 0.86 / 0.28 / 0.00; r3.75: 0.89 / 0.16 / 0.00

### (a) Poisson, native SGLang PD on one GPU (jobs 858105+858106+858211, same node)

> [!superseded] 本節被 F3_a_native（FINAL v3，最終 PD 版 pyhook41）取代；這裡的 PD 臂是 fence2 版。保留作稽核。

job ids: mixed4096 858105; mixed4096+EAGLE3 858106; pd_prio_go 858105; pd_prio_go+EAGLE3 858106; native_pd_timeslice 858211; native_pd_mps50 858211; native_pd_timeslice+EAGLE3 858211; native_pd_mps50+EAGLE3 858211

| SLO family | mixed4096 | mixed4096+EAGLE3 | pd_prio_go | pd_prio_go+EAGLE3 | native_pd_timeslice | native_pd_mps50 | native_pd_timeslice+EAGLE3 | native_pd_mps50+EAGLE3 | winner among the same-job arms (margin vs runner-up) | 判定 | jobs |
|--|--:|--:|--:|--:|--:|--:|--:|--:|--|--|--|
| v1 tight @90% | 15.43 | 18.42 (+19.4%) | 12.35 (-20.0%) | 10.71 (-30.6%) | 6.38 (-58.7%) | 6.42 (-58.4%) | 8.67 (-43.8%) | 6.28 (-59.3%) | **mixed4096+EAGLE3** by +19.4% over mixed4096 | 已判出 | 858105／858106／858211 |
| v1 tight @99% | 15.04 | 18.01 (+19.7%) | 8.94 (-40.6%) | 8.27 (-45.0%) | 2.50 (-83.4%) | 2.94 (-80.5%) | 5.25 (-65.1%) | 2.96 (-80.3%) | **mixed4096+EAGLE3** by +19.7% over mixed4096 | 已判出 | 858105／858106／858211 |
| Sarathi P99 TBT<=2T_iter | <1 [token: 1.75] | <1 (n/a) [token: 1.75] | <1 (n/a) | <1 (n/a) [token: 1.75] | <1 (n/a) | <1 (n/a) | <1 (n/a) | <1 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 858105／858106／858211 |
| Sarathi P90 TBT<=2T_iter (extra) | 3.75 | 1.75 (-53.3%) [token: 3.75] | 3.75 (+0.0%) | 1.75 (-53.3%) [token: 6.50] | 3.00 (-20.0%) | 1.75 (-53.3%) | 1.75 (-53.3%) [token: 4.25] | <1 (<-73.3%) [token: 4.25] | tie (<2%): pd_prio_go +0.0% over mixed4096 | 已判出 | 858105／858106／858211 |
| Sarathi P99 TBT<=3T_iter | 1.75 | <1 (<-42.9%) [token: 3.75] | 3.75 (+114.3%) | 1.75 (+0.0%) [token: 3.75] | 1.75 (+0.0%) | 3.00 (+71.4%) | <1 (<-42.9%) [token: 3.00] | 1.75 (+0.0%) [token: 3.00] | **pd_prio_go** by +25.0% over native_pd_mps50 | 已判出 | 858105／858106／858211 |
| Sarathi P90 TBT<=3T_iter (extra) | 11.00 | 6.50 (-40.9%) [token: 12.50] | 3.75 (-65.9%) | 3.75 (-65.9%) [token: 12.00] | 4.25 (-61.4%) | 4.25 (-61.4%) | 3.00 (-72.7%) [token: 9.00] | 3.00 (-72.7%) [token: 9.00] | **mixed4096** by +69.2% over mixed4096+EAGLE3 | 已判出 | 858105／858106／858211 |
| Sarathi P99 TBT<=5T_iter | 1.75 | 1.75 (+0.0%) [token: 3.75] | 9.50 (+442.9%) | 6.50 (+271.4%) [token: 12.00] | 4.25 (+142.9%) | 9.00 (+414.3%) | 3.00 (+71.4%) [token: 5.75] | 7.25 (+314.3%) [token: 9.00] | **pd_prio_go** by +5.6% over native_pd_mps50 | 已判出 | 858105／858106／858211 |
| Sarathi P90 TBT<=5T_iter (extra) | 11.00 | 12.50 (+13.6%) | 11.50 (+4.5%) | 12.00 (+9.1%) [token: 18.25] | 5.75 (-47.7%) | >=12 (>=+9.1%) | 5.75 (-47.7%) [token: >=12] | 9.00 (-18.2%) [token: >=12] | undetermined (bounds overlap / grid too high) | 判不出 | 858105／858106／858211 |
| Sarathi P99 TBT<=10T_iter | 11.00 | 12.50 (+13.6%) | >=15 (>=+36.4%) | 18.25 (+65.9%) | >=12 (>=+9.1%) | >=12 (>=+9.1%) | 4.25 (-61.4%) [token: 9.00] | >=12 (>=+9.1%) | undetermined (bounds overlap / grid too high) | 判不出 | 858105／858106／858211 |
| Sarathi P90 TBT<=10T_iter (extra) | 14.50 | 12.50 (-13.8%) [token: 17.50] | >=15 (>=+3.4%) | 19.75 (+36.2%) [token: >=22] | >=12 (n/a) | >=12 (n/a) | 9.00 (-37.9%) [token: >=12] | >=12 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 858105／858106／858211 |
| deadline TBT_slo=2T_iter @90% | 2.99 | 8.76 (+193.0%) | 3.24 (+8.4%) | 8.75 (+192.6%) [token: 8.76] | 2.77 (-7.4%) | 2.50 (-16.4%) | 5.29 (+76.9%) [token: 5.33] | 5.72 (+91.3%) [token: 5.81] | tie (<2%): mixed4096+EAGLE3 +0.1% over pd_prio_go+EAGLE3 | 已判出 | 858105／858106／858211 |
| deadline TBT_slo=2T_iter @99% | 2.55 | 6.50 (+154.9%) | 2.57 (+0.8%) | 6.29 (+146.7%) | 1.56 (-38.8%) | 1.15 (-54.9%) | 3.07 (+20.4%) [token: 3.17] | 3.50 (+37.3%) [token: 3.59] | **mixed4096+EAGLE3** by +3.3% over pd_prio_go+EAGLE3 | 已判出 | 858105／858106／858211 |
| deadline TBT_slo=3T_iter @90% | 6.91 | 9.08 (+31.4%) | 8.31 (+20.3%) | 9.50 (+37.5%) [token: 9.53] | 5.11 (-26.0%) | 5.17 (-25.2%) | 7.64 (+10.6%) [token: 7.80] | 7.06 (+2.2%) | **pd_prio_go+EAGLE3** by +4.6% over mixed4096+EAGLE3 | 已判出 | 858105／858106／858211 |
| deadline TBT_slo=3T_iter @99% | 5.19 | 8.11 (+56.3%) | 8.01 (+54.3%) | 8.15 (+57.0%) | 3.69 (-28.9%) | 3.78 (-27.2%) | 5.00 (-3.7%) | 5.00 (-3.7%) | tie (<2%): pd_prio_go+EAGLE3 +0.5% over mixed4096+EAGLE3 | 已判出 | 858105／858106／858211 |
| deadline TBT_slo=5T_iter @90% | 9.73 | 11.42 (+17.4%) [token: 11.49] | 12.31 (+26.5%) | 11.83 (+21.6%) [token: 11.92] | 8.28 (-14.9%) | 8.26 (-15.1%) | 8.93 (-8.2%) [token: 8.96] | 8.40 (-13.7%) [token: 8.41] | **pd_prio_go** by +4.1% over pd_prio_go+EAGLE3 | 已判出 | 858105／858106／858211 |
| deadline TBT_slo=5T_iter @99% | 8.17 | 8.34 (+2.1%) [token: 8.35] | 9.43 (+15.4%) | 8.38 (+2.6%) [token: 8.39] | 5.16 (-36.8%) | 5.41 (-33.8%) | 6.71 (-17.9%) | 5.56 (-31.9%) | **pd_prio_go** by +12.5% over pd_prio_go+EAGLE3 | 已判出 | 858105／858106／858211 |
| joint @90% | 1.15 | 1.15 (+0.0%) [token: 2.75] | 8.30 (+621.7%) | 5.30 (+360.9%) [token: 8.80] | 3.62 (+214.8%) | 6.42 (+458.3%) | 2.59 (+125.2%) [token: 5.15] | 6.28 (+446.1%) | **pd_prio_go** by +29.3% over native_pd_mps50 | 已判出 | 858105／858106／858211 |
| joint @99% | 1.02 | 1.02 (+0.0%) [token: 2.52] | 8.03 (+687.3%) | 5.03 (+393.1%) [token: 8.08] | 2.50 (+145.1%) | 2.94 (+188.2%) | 2.50 (+145.1%) [token: 5.01] | 2.96 (+190.2%) | **pd_prio_go** by +59.6% over pd_prio_go+EAGLE3 | 已判出 | 858105／858106／858211 |

attainment per offered rate (req/s), v1 tight / deadline k=3 / joint:

- mixed4096 (858105): r1: 1.00 / 1.00 / 1.00; r2.5: 1.00 / 1.00 / 0.00; r5: 1.00 / 1.00 / 0.00; r8: 1.00 / 0.84 / 0.00; r14: 1.00 / 0.01 / 0.00; r15: 1.00 / 0.00 / 0.00; r16: 0.77 / 0.00 / 0.00; r17: 0.61 / 0.00 / 0.00; r18: 0.17 / 0.00 / 0.00
- mixed4096+EAGLE3 (858106): r1: 1.00 / 1.00 / 1.00; r2.5: 1.00 / 1.00 / 0.00; r5: 1.00 / 1.00 / 0.00; r8: 1.00 / 1.00 / 0.00; r17: 1.00 / 0.17 / 0.00; r18: 0.99 / 0.06 / 0.00; r19: 0.77 / 0.02 / 0.00; r20: 0.78 / 0.01 / 0.00; r21: 0.29 / 0.01 / 0.00
- pd_prio_go (858105): r1: 1.00 / 1.00 / 1.00; r2.5: 1.00 / 1.00 / 1.00; r5: 1.00 / 1.00 / 1.00; r8: 1.00 / 0.99 / 1.00; r11: 0.97 / 0.09 / 0.00; r12: 0.94 / 0.04 / 0.00; r13: 0.83 / 0.02 / 0.00; r14: 0.80 / 0.01 / 0.00; r15: 0.65 / 0.01 / 0.00
- pd_prio_go+EAGLE3 (858106): r1: 1.00 / 1.00 / 1.00; r2.5: 1.00 / 1.00 / 1.00; r5: 1.00 / 1.00 / 1.00; r8: 1.00 / 1.00 / 0.00; r16: 0.70 / 0.47 / 0.00; r17.5: 0.43 / 0.19 / 0.00; r19: 0.26 / 0.08 / 0.00; r20.5: 0.14 / 0.06 / 0.00; r22: 0.03 / 0.02 / 0.00
- native_pd_timeslice (858211): r1: 1.00 / 1.00 / 1.00; r2.5: 0.99 / 1.00 / 0.99; r3.5: 0.98 / 1.00 / 0.98; r5: 0.98 / 0.94 / 0.00; r6.5: 0.89 / 0.36 / 0.00; r8: 0.88 / 0.21 / 0.00; r10: 0.68 / 0.02 / 0.00; r12: 0.57 / 0.00 / 0.00
- native_pd_mps50 (858211): r1: 1.00 / 1.00 / 1.00; r2.5: 1.00 / 1.00 / 1.00; r3.5: 0.98 / 1.00 / 0.98; r5: 0.96 / 0.95 / 0.96; r6.5: 0.90 / 0.49 / 0.90; r8: 0.88 / 0.40 / 0.88; r10: 0.51 / 0.03 / 0.00; r12: 0.30 / 0.01 / 0.00
- native_pd_timeslice+EAGLE3 (858211): r1: 1.00 / 1.00 / 1.00; r2.5: 0.99 / 1.00 / 0.99; r3.5: 0.99 / 0.99 / 0.00; r5: 1.00 / 0.99 / 0.00; r6.5: 0.96 / 0.94 / 0.00; r8: 0.94 / 0.89 / 0.00; r10: 0.83 / 0.52 / 0.00; r12: 0.69 / 0.26 / 0.00
- native_pd_mps50+EAGLE3 (858211): r1: 1.00 / 1.00 / 1.00; r2.5: 1.00 / 1.00 / 1.00; r3.5: 0.98 / 1.00 / 0.98; r5: 0.98 / 0.99 / 0.98; r6.5: 0.89 / 0.92 / 0.89; r8: 0.83 / 0.86 / 0.00; r10: 0.52 / 0.54 / 0.00; r12: 0.32 / 0.30 / 0.00

### (c) Poisson, native SGLang PD on one GPU (jobs 858208+858210+858281, same node)

> [!superseded] 本節被 F3_c_native（FINAL v3，最終 PD 版 pyhook41）取代；這裡的 PD 臂是 fence2 版。保留作稽核。

job ids: mixed4096 858208; mixed4096+EAGLE3 858210; pd_prio_go 858208; pd_prio_go+EAGLE3 858210; native_pd_timeslice 858281; native_pd_mps50 858281; native_pd_timeslice+EAGLE3 858281; native_pd_mps50+EAGLE3 858281

| SLO family | mixed4096 | mixed4096+EAGLE3 | pd_prio_go | pd_prio_go+EAGLE3 | native_pd_timeslice | native_pd_mps50 | native_pd_timeslice+EAGLE3 | native_pd_mps50+EAGLE3 | winner among the same-job arms (margin vs runner-up) | 判定 | jobs |
|--|--:|--:|--:|--:|--:|--:|--:|--:|--|--|--|
| v1 tight @90% | >=3.5 | >=4.25 (n/a) | 3.45 (n/a) | 3.89 (n/a) | 1.79 (n/a) | 1.80 (n/a) | 1.79 (n/a) | 1.79 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 858208／858210／858281 |
| v1 tight @99% | 3.03 | 3.61 (+19.1%) | 2.17 (-28.4%) | 2.11 (-30.4%) | 0.62 (-79.5%) | 0.62 (-79.5%) | 0.65 (-78.5%) | 0.58 (-80.9%) | **mixed4096+EAGLE3** by +19.1% over mixed4096 | 已判出 | 858208／858210／858281 |
| Sarathi P99 TBT<=2T_iter | 0.75 | <0.5 (<-33.3%) | <0.5 (<-33.3%) | <0.5 (<-33.3%) | <0.5 (<-33.3%) | <0.5 (<-33.3%) | <0.5 (<-33.3%) | <0.5 (<-33.3%) | **mixed4096** by >+50.0% over mixed4096+EAGLE3 | 已判出 | 858208／858210／858281 |
| Sarathi P90 TBT<=2T_iter (extra) | 1.38 | 0.75 (-45.7%) [token: 2.62] | 0.75 (-45.7%) | 0.75 (-45.7%) [token: 1.38] | 0.75 (-45.7%) | 0.75 (-45.7%) | <0.5 (<-63.8%) [token: 2.00] | <0.5 (<-63.8%) [token: 2.00] | **mixed4096** by +84.0% over mixed4096+EAGLE3 | 已判出 | 858208／858210／858281 |
| Sarathi P99 TBT<=3T_iter | 0.75 | <0.5 (<-33.3%) [token: 1.38] | <0.5 (<-33.3%) | <0.5 (<-33.3%) [token: 0.75] | 0.75 (+0.0%) | 1.12 (+49.3%) | <0.5 (<-33.3%) [token: 0.75] | 0.75 (+0.0%) [token: 2.00] | **native_pd_mps50** by +49.3% over mixed4096 | 已判出 | 858208／858210／858281 |
| Sarathi P90 TBT<=3T_iter (extra) | 2.25 | 2.62 (+16.4%) | 1.38 (-38.7%) | 1.38 (-38.7%) [token: 2.75] | 1.50 (-33.3%) | 2.00 (-11.1%) | 0.75 (-66.7%) [token: 2.62] | 2.00 (-11.1%) [token: 2.62] | **mixed4096+EAGLE3** by +16.4% over mixed4096 | 已判出 | 858208／858210／858281 |
| Sarathi P99 TBT<=5T_iter | 0.75 | <0.5 (<-33.3%) [token: 1.38] | 1.38 (+84.0%) | <0.5 (<-33.3%) [token: 1.38] | 1.50 (+100.0%) | 2.00 (+166.7%) [token: 2.62] | 1.12 (+49.3%) [token: 2.00] | 2.00 (+166.7%) [token: 2.62] | tie (<2%): native_pd_mps50+EAGLE3 +0.0% over native_pd_mps50 | 已判出 | 858208／858210／858281 |
| Sarathi P90 TBT<=5T_iter (extra) | 2.25 [token: 2.88] | 2.62 (+16.4%) [token: 3.62] | 2.38 (+5.8%) | 1.38 (-38.7%) [token: 3.92] | 2.62 (+16.4%) | 2.62 (+16.4%) | 2.00 (-11.1%) [token: >=3] | 2.62 (+16.4%) | tie (<2%): native_pd_mps50+EAGLE3 +0.0% over mixed4096+EAGLE3 | 已判出 | 858208／858210／858281 |
| Sarathi P99 TBT<=10T_iter | 0.75 | 0.75 (+0.0%) [token: 1.38] | 3.12 (+316.0%) | 2.75 (+266.7%) [token: 3.92] | >=3 (>=+300.0%) | 2.62 (+249.3%) | 2.62 (+249.3%) [token: >=3] | 2.62 (+249.3%) | undetermined (bounds overlap / grid too high) | 判不出 | 858208／858210／858281 |
| Sarathi P90 TBT<=10T_iter (extra) | 2.88 | 2.62 (-9.0%) [token: 3.62] | >=3.75 (>=+30.2%) | 3.92 (+36.1%) [token: >=4.8] | >=3 (>=+4.2%) | 2.62 (-9.0%) | >=3 (>=+4.2%) | 2.62 (-9.0%) | undetermined (bounds overlap / grid too high) | 判不出 | 858208／858210／858281 |
| deadline TBT_slo=2T_iter @90% | 1.79 | 2.03 (+13.4%) | 1.82 (+1.7%) | 2.22 (+24.0%) | 1.17 (-34.6%) | 1.15 (-35.8%) | 1.79 (+0.0%) | 1.79 (+0.0%) | **pd_prio_go+EAGLE3** by +9.4% over mixed4096+EAGLE3 | 已判出 | 858208／858210／858281 |
| deadline TBT_slo=2T_iter @99% | 1.10 | 1.28 (+16.4%) | 1.12 (+1.8%) | 1.56 (+41.8%) | 0.59 (-46.4%) | 0.57 (-48.2%) | 0.62 (-43.6%) | 0.58 (-47.3%) [token: 0.59] | **pd_prio_go+EAGLE3** by +21.9% over mixed4096+EAGLE3 | 已判出 | 858208／858210／858281 |
| deadline TBT_slo=3T_iter @90% | 1.93 | 2.23 (+15.5%) | 2.04 (+5.7%) | 2.66 (+37.8%) [token: 2.67] | 1.76 (-8.8%) | 1.80 (-6.7%) | 1.81 (-6.2%) | 1.79 (-7.3%) | **pd_prio_go+EAGLE3** by +19.3% over mixed4096+EAGLE3 | 已判出 | 858208／858210／858281 |
| deadline TBT_slo=3T_iter @99% | 1.23 | 1.80 (+46.3%) | 1.78 (+44.7%) | 1.84 (+49.6%) | 0.65 (-47.2%) | 0.62 (-49.6%) | 0.69 (-43.9%) | 0.59 (-52.0%) | **pd_prio_go+EAGLE3** by +2.2% over mixed4096+EAGLE3 | 已判出 | 858208／858210／858281 |
| deadline TBT_slo=5T_iter @90% | 2.64 | 2.52 (-4.5%) [token: 2.54] | 3.02 (+14.4%) | 3.77 (+42.8%) | 1.79 (-32.2%) | 1.81 (-31.4%) | 1.86 (-29.5%) | 1.81 (-31.4%) | **pd_prio_go+EAGLE3** by +24.8% over pd_prio_go | 已判出 | 858208／858210／858281 |
| deadline TBT_slo=5T_iter @99% | 1.84 | 1.83 (-0.5%) | 1.90 (+3.3%) | 1.97 (+7.1%) | 0.75 (-59.2%) | 0.69 (-62.5%) | 1.27 (-31.0%) | 0.62 (-66.3%) | **pd_prio_go+EAGLE3** by +3.7% over pd_prio_go | 已判出 | 858208／858210／858281 |
| joint @90% | 0.55 | <0.5 (<-9.1%) [token: 1.07] | 1.07 (+94.5%) | <0.5 (<-9.1%) [token: 1.07] | 1.28 (+132.7%) | 1.76 (+220.0%) [token: 1.80] | 1.02 (+85.5%) [token: 1.76] | 1.76 (+220.0%) [token: 1.79] | tie (<2%): native_pd_mps50+EAGLE3 +0.0% over native_pd_mps50 | 已判出 | 858208／858210／858281 |
| joint @99% | 0.51 | <0.5 (<-2.0%) [token: 1.01] | 1.01 (+98.0%) | <0.5 (<-2.0%) [token: 1.01] | 0.62 (+21.6%) | 0.62 (+21.6%) | 0.65 (+27.5%) | 0.58 (+13.7%) | **pd_prio_go** by +55.4% over native_pd_timeslice+EAGLE3 | 已判出 | 858208／858210／858281 |

attainment per offered rate (req/s), v1 tight / deadline k=3 / joint:

- mixed4096 (858208): r0.5: 1.00 / 1.00 / 1.00; r1: 1.00 / 1.00 / 0.00; r1.75: 1.00 / 0.97 / 0.00; r2.75: 1.00 / 0.60 / 0.00; r3: 1.00 / 0.30 / 0.00; r3.25: 0.92 / 0.33 / 0.00; r3.5: 0.91 / 0.21 / 0.00
- mixed4096+EAGLE3 (858210): r0.5: 1.00 / 1.00 / 0.00; r1: 1.00 / 1.00 / 0.00; r1.75: 1.00 / 1.00 / 0.00; r3.5: 1.00 / 0.63 / 0.00; r3.75: 0.98 / 0.42 / 0.00; r4: 0.91 / 0.47 / 0.00; r4.25: 0.93 / 0.37 / 0.00
- pd_prio_go (858208): r0.5: 1.00 / 1.00 / 1.00; r1: 1.00 / 1.00 / 1.00; r1.75: 1.00 / 1.00 / 0.00; r3: 0.97 / 0.57 / 0.00; r3.25: 0.96 / 0.30 / 0.00; r3.5: 0.88 / 0.32 / 0.00; r3.75: 0.91 / 0.23 / 0.00
- pd_prio_go+EAGLE3 (858210): r0.5: 1.00 / 1.00 / 0.00; r1: 1.00 / 1.00 / 0.00; r1.75: 1.00 / 1.00 / 0.00; r3.75: 0.94 / 0.78 / 0.00; r4.1: 0.83 / 0.55 / 0.00; r4.45: 0.69 / 0.47 / 0.00; r4.8: 0.54 / 0.35 / 0.00
- native_pd_timeslice (858281): r0.5: 1.00 / 1.00 / 1.00; r1: 0.96 / 0.97 / 0.96; r1.25: 0.96 / 0.98 / 0.96; r1.75: 0.91 / 0.91 / 0.00; r2.25: 0.72 / 0.60 / 0.00; r3: 0.46 / 0.13 / 0.00
- native_pd_mps50 (858281): r0.5: 1.00 / 1.00 / 1.00; r1: 0.96 / 0.96 / 0.96; r1.25: 0.99 / 0.99 / 0.99; r1.75: 0.93 / 0.93 / 0.93; r2.25: 0.68 / 0.67 / 0.00; r3: 0.22 / 0.18 / 0.00
- native_pd_timeslice+EAGLE3 (858281): r0.5: 1.00 / 1.00 / 1.00; r1: 0.97 / 0.97 / 0.97; r1.25: 0.98 / 0.99 / 0.00; r1.75: 0.91 / 0.91 / 0.00; r2.25: 0.75 / 0.80 / 0.00; r3: 0.48 / 0.49 / 0.00
- native_pd_mps50+EAGLE3 (858281): r0.5: 1.00 / 1.00 / 1.00; r1: 0.94 / 0.95 / 0.94; r1.25: 0.98 / 0.99 / 0.98; r1.75: 0.92 / 0.92 / 0.92; r2.25: 0.66 / 0.67 / 0.00; r3: 0.18 / 0.18 / 0.00

### (a) Poisson, hgpn075

job ids: mixed4096 855448; mixed4096+EAGLE3 855448; pd_prio_go 855448; pd_prio_go+EAGLE3_sync 855448

| SLO family | mixed4096 | mixed4096+EAGLE3 | pd_prio_go | pd_prio_go+EAGLE3_sync | winner among the same-job arms (margin vs runner-up) | 判定 | jobs |
|--|--:|--:|--:|--:|--|--|--|
| v1 tight @90% | 15.52 | 18.35 (+18.2%) | 13.02 (-16.1%) | 17.79 (+14.6%) | **mixed4096+EAGLE3** by +3.1% over pd_prio_go+EAGLE3_sync | 已判出 | 855448 |
| v1 tight @99% | 15.05 | 17.77 (+18.1%) | <11 (<-26.9%) | <16 (n/a) | **mixed4096+EAGLE3** by >+11.1% over pd_prio_go+EAGLE3_sync | 已判出 | 855448 |
| Sarathi P99 TBT<=2T_iter | <14 | <17 (n/a) | <11 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 855448 |
| Sarathi P90 TBT<=2T_iter (extra) | <14 | <17 (n/a) | <11 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 855448 |
| Sarathi P99 TBT<=3T_iter | <14 | <17 (n/a) | <11 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 855448 |
| Sarathi P90 TBT<=3T_iter (extra) | <14 | <17 (n/a) | <11 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 855448 |
| Sarathi P99 TBT<=5T_iter | <14 | <17 (n/a) | <11 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 855448 |
| Sarathi P90 TBT<=5T_iter (extra) | <14 | <17 (n/a) | 11.50 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 855448 |
| Sarathi P99 TBT<=10T_iter | <14 | <17 (n/a) | >=15 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 855448 |
| Sarathi P90 TBT<=10T_iter (extra) | 14.50 | <17 (n/a) [token: 17.50] | >=15 (>=+3.4%) | <16 (n/a) [token: >=20] | undetermined (bounds overlap / grid too high) | 判不出 | 855448 |
| deadline TBT_slo=2T_iter @90% | <14 | <17 (n/a) | <11 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 855448 |
| deadline TBT_slo=2T_iter @99% | <14 | <17 (n/a) | <11 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 855448 |
| deadline TBT_slo=3T_iter @90% | <14 | <17 (n/a) | <11 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 855448 |
| deadline TBT_slo=3T_iter @99% | <14 | <17 (n/a) | <11 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 855448 |
| deadline TBT_slo=5T_iter @90% | <14 | <17 (n/a) | 12.50 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 855448 |
| deadline TBT_slo=5T_iter @99% | <14 | <17 (n/a) | 11.20 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 855448 |
| joint @90% | <14 | <17 (n/a) | <11 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 855448 |
| joint @99% | <14 | <17 (n/a) | <11 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 855448 |

attainment per offered rate (req/s), v1 tight / deadline k=3 / joint:

- mixed4096 (855448): r14: 1.00 / 0.01 / 0.00; r15: 1.00 / 0.00 / 0.00; r16: 0.81 / 0.00 / 0.00; r17: 0.76 / 0.00 / 0.00; r18: 0.39 / 0.00 / 0.00
- mixed4096+EAGLE3 (855448): r17: 1.00 / 0.14 / 0.00; r18: 0.99 / 0.04 / 0.00; r19: 0.74 / 0.02 / 0.00; r20: 0.60 / 0.01 / 0.00; r21: 0.22 / 0.00 / 0.00
- pd_prio_go (855448): r11: 0.98 / 0.10 / 0.00; r12: 0.96 / 0.03 / 0.00; r13: 0.90 / 0.02 / 0.00; r14: 0.86 / 0.01 / 0.00; r15: 0.75 / 0.01 / 0.00
- pd_prio_go+EAGLE3_sync (855448): r16: 0.97 / 0.29 / 0.00; r17: 0.94 / 0.12 / 0.00; r18: 0.89 / 0.08 / 0.00; r19: 0.91 / 0.07 / 0.00; r20: 0.80 / 0.02 / 0.00

### (b) Poisson, hgpn075

job ids: mixed4096 855448; mixed4096+EAGLE3 855448; pd_prio_go 855448; pd_prio_go+EAGLE3_sync 855448

| SLO family | mixed4096 | mixed4096+EAGLE3 | pd_prio_go | pd_prio_go+EAGLE3_sync | winner among the same-job arms (margin vs runner-up) | 判定 | jobs |
|--|--:|--:|--:|--:|--|--|--|
| v1 tight @90% | 24.44 | 28.96 (+18.5%) | 20.58 (-15.8%) | 19.64 (-19.6%) | **mixed4096+EAGLE3** by +18.5% over mixed4096 | 已判出 | 855448 |
| v1 tight @99% | 24.03 | 28.06 (+16.8%) | <18 (<-25.1%) | <16 (<-33.4%) | **mixed4096+EAGLE3** by +16.8% over mixed4096 | 已判出 | 855448 |
| Sarathi P99 TBT<=2T_iter | <22 | <26 (n/a) | <18 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 855448 |
| Sarathi P90 TBT<=2T_iter (extra) | <22 | <26 (n/a) | <18 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 855448 |
| Sarathi P99 TBT<=3T_iter | <22 | <26 (n/a) | <18 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 855448 |
| Sarathi P90 TBT<=3T_iter (extra) | <22 | <26 (n/a) | <18 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 855448 |
| Sarathi P99 TBT<=5T_iter | <22 | <26 (n/a) | <18 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 855448 |
| Sarathi P90 TBT<=5T_iter (extra) | <22 | <26 (n/a) | 19.00 (n/a) | <16 (n/a) [token: 17.00] | undetermined (bounds overlap / grid too high) | 判不出 | 855448 |
| Sarathi P99 TBT<=10T_iter | 25.00 | <26 (n/a) [token: 27.00] | >=26 (>=+4.0%) | 23.00 (-8.0%) [token: >=24] | **pd_prio_go** by >+0.0% over mixed4096+EAGLE3 | 已判出 | 855448 |
| Sarathi P90 TBT<=10T_iter (extra) | >=30 | 27.00 (n/a) [token: >=34] | >=26 (n/a) | >=24 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 855448 |
| deadline TBT_slo=2T_iter @90% | <22 | <26 (n/a) | <18 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 855448 |
| deadline TBT_slo=2T_iter @99% | <22 | <26 (n/a) | <18 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 855448 |
| deadline TBT_slo=3T_iter @90% | <22 | <26 (n/a) | <18 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 855448 |
| deadline TBT_slo=3T_iter @99% | <22 | <26 (n/a) | <18 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 855448 |
| deadline TBT_slo=5T_iter @90% | 22.26 | <26 (n/a) | 20.31 (-8.8%) | 19.81 (-11.0%) [token: 19.95] | undetermined (bounds overlap / grid too high) | 判不出 | 855448 |
| deadline TBT_slo=5T_iter @99% | 22.03 | <26 (n/a) | 19.33 (-12.3%) | 16.83 (-23.6%) [token: 16.91] | undetermined (bounds overlap / grid too high) | 判不出 | 855448 |
| joint @90% | <22 | <26 (n/a) | <18 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 855448 |
| joint @99% | <22 | <26 (n/a) | <18 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 855448 |

attainment per offered rate (req/s), v1 tight / deadline k=3 / joint:

- mixed4096 (855448): r22: 1.00 / 0.00 / 0.00; r24: 1.00 / 0.00 / 0.00; r26: 0.56 / 0.00 / 0.00; r28: 0.39 / 0.00 / 0.00; r30: 0.29 / 0.00 / 0.00
- mixed4096+EAGLE3 (855448): r26: 1.00 / 0.11 / 0.00; r28: 1.00 / 0.09 / 0.00; r30: 0.80 / 0.07 / 0.00; r32: 0.71 / 0.06 / 0.00; r34: 0.33 / 0.03 / 0.00
- pd_prio_go (855448): r18: 0.98 / 0.01 / 0.00; r20: 0.93 / 0.00 / 0.00; r22: 0.82 / 0.00 / 0.00; r24: 0.74 / 0.00 / 0.00; r26: 0.52 / 0.00 / 0.00
- pd_prio_go+EAGLE3_sync (855448): r16: 0.99 / 0.41 / 0.00; r18: 0.95 / 0.23 / 0.00; r20: 0.89 / 0.15 / 0.00; r22: 0.80 / 0.10 / 0.00; r24: 0.67 / 0.05 / 0.00

### (c) Poisson, hgpn075

job ids: mixed4096 855449; mixed4096+EAGLE3 855449; pd_prio_go 855449; pd_prio_go+EAGLE3_sync 855449

| SLO family | mixed4096 | mixed4096+EAGLE3 | pd_prio_go | pd_prio_go+EAGLE3_sync | winner among the same-job arms (margin vs runner-up) | 判定 | jobs |
|--|--:|--:|--:|--:|--|--|--|
| v1 tight @90% | 3.17 | 3.90 (+23.0%) | 3.39 (+6.9%) | 4.18 (+31.9%) | **pd_prio_go+EAGLE3_sync** by +7.2% over mixed4096+EAGLE3 | 已判出 | 855449 |
| v1 tight @99% | 3.02 | 3.76 (+24.5%) | <3 (<-0.7%) | 3.86 (+27.8%) | **pd_prio_go+EAGLE3_sync** by +2.7% over mixed4096+EAGLE3 | 已判出 | 855449 |
| Sarathi P99 TBT<=2T_iter | <2.75 | <3.5 (n/a) | <3 (n/a) | <3.75 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 855449 |
| Sarathi P90 TBT<=2T_iter (extra) | <2.75 | <3.5 (n/a) | <3 (n/a) | <3.75 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 855449 |
| Sarathi P99 TBT<=3T_iter | <2.75 | <3.5 (n/a) | <3 (n/a) | <3.75 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 855449 |
| Sarathi P90 TBT<=3T_iter (extra) | <2.75 | <3.5 (n/a) | <3 (n/a) | <3.75 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 855449 |
| Sarathi P99 TBT<=5T_iter | <2.75 | <3.5 (n/a) | <3 (n/a) | <3.75 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 855449 |
| Sarathi P90 TBT<=5T_iter (extra) | 2.88 | <3.5 (n/a) [token: 3.62] | <3 (n/a) | <3.75 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 855449 |
| Sarathi P99 TBT<=10T_iter | <2.75 | <3.5 (n/a) | 3.12 (>+13.5%) | <3.75 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 855449 |
| Sarathi P90 TBT<=10T_iter (extra) | 2.88 | <3.5 (n/a) [token: 3.62] | >=3.75 (>=+30.2%) | <3.75 (n/a) [token: 4.12] | **pd_prio_go** by >+0.0% over pd_prio_go+EAGLE3_sync | 已判出 | 855449 |
| deadline TBT_slo=2T_iter @90% | <2.75 | <3.5 (n/a) | <3 (n/a) | <3.75 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 855449 |
| deadline TBT_slo=2T_iter @99% | <2.75 | <3.5 (n/a) | <3 (n/a) | <3.75 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 855449 |
| deadline TBT_slo=3T_iter @90% | <2.75 | <3.5 (n/a) | <3 (n/a) | <3.75 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 855449 |
| deadline TBT_slo=3T_iter @99% | <2.75 | <3.5 (n/a) | <3 (n/a) | <3.75 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 855449 |
| deadline TBT_slo=5T_iter @90% | 2.76 | <3.5 (n/a) | 3.07 (+11.2%) | <3.75 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 855449 |
| deadline TBT_slo=5T_iter @99% | <2.75 | <3.5 (n/a) | <3 (n/a) | <3.75 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 855449 |
| joint @90% | <2.75 | <3.5 (n/a) | <3 (n/a) | <3.75 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 855449 |
| joint @99% | <2.75 | <3.5 (n/a) | <3 (n/a) | <3.75 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 855449 |

attainment per offered rate (req/s), v1 tight / deadline k=3 / joint:

- mixed4096 (855449): r2.75: 1.00 / 0.64 / 0.00; r3: 1.00 / 0.33 / 0.00; r3.25: 0.85 / 0.27 / 0.00; r3.5: 0.91 / 0.18 / 0.00
- mixed4096+EAGLE3 (855449): r3.5: 1.00 / 0.72 / 0.00; r3.75: 0.99 / 0.49 / 0.00; r4: 0.84 / 0.44 / 0.00; r4.25: 0.93 / 0.35 / 0.00
- pd_prio_go (855449): r3: 0.98 / 0.64 / 0.00; r3.25: 0.98 / 0.31 / 0.00; r3.5: 0.84 / 0.27 / 0.00; r3.75: 0.92 / 0.19 / 0.00
- pd_prio_go+EAGLE3_sync (855449): r3.75: 1.00 / 0.65 / 0.00; r4: 0.98 / 0.41 / 0.00; r4.25: 0.87 / 0.40 / 0.00; r4.5: 0.94 / 0.30 / 0.00

### (a) Poisson, hgpn008 (replicate, 3 arms)

job ids: mixed4096 853997; mixed4096+EAGLE3 854010; pd_prio_go 853997+854092

| SLO family | mixed4096 | mixed4096+EAGLE3 | pd_prio_go | winner among the same-job arms (margin vs runner-up) | 判定 | jobs |
|--|--:|--:|--:|--|--|--|
| v1 tight @90% | 16.21 | 19.48 (+20.2%) | 12.81 (-21.0%) | **mixed4096+EAGLE3** by +20.2% over mixed4096 | 已判出 | 853997／854010／853997+854092 |
| v1 tight @99% | 16.02 | 17.14 (+7.0%) | 10.00 (-37.6%) | **mixed4096+EAGLE3** by +7.0% over mixed4096 | 已判出 | 853997／854010／853997+854092 |
| Sarathi P99 TBT<=2T_iter | <16 | <16 (n/a) | <9 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 853997／854010／853997+854092 |
| Sarathi P90 TBT<=2T_iter (extra) | <16 | <16 (n/a) | <9 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 853997／854010／853997+854092 |
| Sarathi P99 TBT<=3T_iter | <16 | <16 (n/a) | <9 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 853997／854010／853997+854092 |
| Sarathi P90 TBT<=3T_iter (extra) | <16 | <16 (n/a) | <9 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 853997／854010／853997+854092 |
| Sarathi P99 TBT<=5T_iter | <16 | <16 (n/a) | <9 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 853997／854010／853997+854092 |
| Sarathi P90 TBT<=5T_iter (extra) | <16 | <16 (n/a) | 11.50 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 853997／854010／853997+854092 |
| Sarathi P99 TBT<=10T_iter | <16 | <16 (n/a) | >=15 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 853997／854010／853997+854092 |
| Sarathi P90 TBT<=10T_iter (extra) | <16 | <16 (n/a) [token: 16.50] | >=15 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 853997／854010／853997+854092 |
| deadline TBT_slo=2T_iter @90% | <16 | <16 (n/a) | <9 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 853997／854010／853997+854092 |
| deadline TBT_slo=2T_iter @99% | <16 | <16 (n/a) | <9 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 853997／854010／853997+854092 |
| deadline TBT_slo=3T_iter @90% | <16 | <16 (n/a) | <9 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 853997／854010／853997+854092 |
| deadline TBT_slo=3T_iter @99% | <16 | <16 (n/a) | <9 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 853997／854010／853997+854092 |
| deadline TBT_slo=5T_iter @90% | <16 | <16 (n/a) | 12.44 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 853997／854010／853997+854092 |
| deadline TBT_slo=5T_iter @99% | <16 | <16 (n/a) | 11.17 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 853997／854010／853997+854092 |
| joint @90% | <16 | <16 (n/a) | <9 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 853997／854010／853997+854092 |
| joint @99% | <16 | <16 (n/a) | <9 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 853997／854010／853997+854092 |

attainment per offered rate (req/s), v1 tight / deadline k=3 / joint:

- mixed4096 (853997): r16: 1.00 / 0.01 / 0.00; r17: 0.53 / 0.00 / 0.00; r18: 0.45 / 0.00 / 0.00; r19: 0.27 / 0.00 / 0.00; r20: 0.12 / 0.00 / 0.00
- mixed4096+EAGLE3 (854010): r16: 1.00 / 0.35 / 0.00; r17: 1.00 / 0.10 / 0.00; r18: 0.94 / 0.06 / 0.00; r19: 0.99 / 0.07 / 0.00; r20: 0.80 / 0.01 / 0.00
- pd_prio_go (853997+854092): r9: 1.00 / 0.57 / 0.00; r10: 0.99 / 0.17 / 0.00; r11: 0.98 / 0.09 / 0.00; r12: 0.97 / 0.04 / 0.00; r13: 0.88 / 0.02 / 0.00; r14: 0.85 / 0.01 / 0.00; r15: 0.73 / 0.01 / 0.00

### (b) Poisson, hgpn008 (replicate, 3 arms)

job ids: mixed4096 853997+854092; mixed4096+EAGLE3 854010; pd_prio_go 853997+854092

| SLO family | mixed4096 | mixed4096+EAGLE3 | pd_prio_go | winner among the same-job arms (margin vs runner-up) | 判定 | jobs |
|--|--:|--:|--:|--|--|--|
| v1 tight @90% | 26.27 | 29.78 (+13.4%) | 20.90 (-20.4%) | **mixed4096+EAGLE3** by +13.4% over mixed4096 | 已判出 | 853997+854092／854010 |
| v1 tight @99% | 22.08 | 29.05 (+31.6%) | 16.78 (-24.0%) | **mixed4096+EAGLE3** by +31.6% over mixed4096 | 已判出 | 853997+854092／854010 |
| Sarathi P99 TBT<=2T_iter | <20 | <26 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 853997+854092／854010 |
| Sarathi P90 TBT<=2T_iter (extra) | <20 | <26 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 853997+854092／854010 |
| Sarathi P99 TBT<=3T_iter | <20 | <26 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 853997+854092／854010 |
| Sarathi P90 TBT<=3T_iter (extra) | <20 | <26 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 853997+854092／854010 |
| Sarathi P99 TBT<=5T_iter | <20 | <26 (n/a) | 17.00 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 853997+854092／854010 |
| Sarathi P90 TBT<=5T_iter (extra) | <20 | <26 (n/a) | 19.00 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 853997+854092／854010 |
| Sarathi P99 TBT<=10T_iter | 27.50 | <26 (<-5.5%) [token: 27.50] | >=28 (>=+1.8%) | tie (<2%): pd_prio_go +1.8% over mixed4096 | 已判出 | 853997+854092／854010 |
| Sarathi P90 TBT<=10T_iter (extra) | 30.50 | 27.50 (-9.8%) [token: >=38] | >=28 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 853997+854092／854010 |
| deadline TBT_slo=2T_iter @90% | <20 | <26 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 853997+854092／854010 |
| deadline TBT_slo=2T_iter @99% | <20 | <26 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 853997+854092／854010 |
| deadline TBT_slo=3T_iter @90% | <20 | <26 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 853997+854092／854010 |
| deadline TBT_slo=3T_iter @99% | <20 | <26 (n/a) | <16 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 853997+854092／854010 |
| deadline TBT_slo=5T_iter @90% | 20.77 | 26.37 (+27.0%) [token: 26.39] | 20.46 (-1.5%) | **mixed4096+EAGLE3** by +27.0% over mixed4096 | 已判出 | 853997+854092／854010 |
| deadline TBT_slo=5T_iter @99% | 20.08 | <26 (n/a) | 20.04 (-0.2%) | undetermined (bounds overlap / grid too high) | 判不出 | 853997+854092／854010 |
| joint @90% | <20 | <26 (n/a) | 16.20 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 853997+854092／854010 |
| joint @99% | <20 | <26 (n/a) | 16.02 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 853997+854092／854010 |

attainment per offered rate (req/s), v1 tight / deadline k=3 / joint:

- mixed4096 (853997+854092): r20: 1.00 / 0.01 / 0.00; r22: 0.99 / 0.00 / 0.00; r24: 0.92 / 0.00 / 0.00; r26: 0.95 / 0.00 / 0.00; r29: 0.34 / 0.00 / 0.00; r32: 0.34 / 0.00 / 0.00; r35: 0.26 / 0.00 / 0.00; r38: 0.26 / 0.00 / 0.00
- mixed4096+EAGLE3 (854010): r26: 1.00 / 0.11 / 0.00; r29: 1.00 / 0.09 / 0.00; r32: 0.62 / 0.06 / 0.00; r35: 0.42 / 0.06 / 0.00; r38: 0.28 / 0.01 / 0.00
- pd_prio_go (853997+854092): r16: 1.00 / 0.02 / 1.00; r18: 0.98 / 0.01 / 0.00; r20: 0.96 / 0.00 / 0.00; r22: 0.83 / 0.00 / 0.00; r24: 0.70 / 0.00 / 0.00; r26: 0.46 / 0.00 / 0.00; r28: 0.27 / 0.00 / 0.00

### (c) Poisson, hgpn008 (replicate, 3 arms)

job ids: mixed4096 853998; mixed4096+EAGLE3 854010; pd_prio_go 853998

| SLO family | mixed4096 | mixed4096+EAGLE3 | pd_prio_go | winner among the same-job arms (margin vs runner-up) | 判定 | jobs |
|--|--:|--:|--:|--|--|--|
| v1 tight @90% | 3.25 | 4.04 (+24.3%) | 3.58 (+10.2%) | **mixed4096+EAGLE3** by +12.8% over pd_prio_go | 已判出 | 853998／854010 |
| v1 tight @99% | 3.02 | 3.57 (+18.2%) | <3 (<-0.7%) | **mixed4096+EAGLE3** by +18.2% over mixed4096 | 已判出 | 853998／854010 |
| Sarathi P99 TBT<=2T_iter | <3 | <3.5 (n/a) | <3 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 853998／854010 |
| Sarathi P90 TBT<=2T_iter (extra) | <3 | <3.5 (n/a) | <3 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 853998／854010 |
| Sarathi P99 TBT<=3T_iter | <3 | <3.5 (n/a) | <3 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 853998／854010 |
| Sarathi P90 TBT<=3T_iter (extra) | <3 | <3.5 (n/a) | <3 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 853998／854010 |
| Sarathi P99 TBT<=5T_iter | <3 | <3.5 (n/a) | <3 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 853998／854010 |
| Sarathi P90 TBT<=5T_iter (extra) | <3 | <3.5 (n/a) [token: 3.75] | <3 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 853998／854010 |
| Sarathi P99 TBT<=10T_iter | <3 | <3.5 (n/a) | 3.25 (>+8.3%) | undetermined (bounds overlap / grid too high) | 判不出 | 853998／854010 |
| Sarathi P90 TBT<=10T_iter (extra) | 3.25 | <3.5 (n/a) [token: 3.75] | 3.75 (+15.4%) | **pd_prio_go** by >+7.1% over mixed4096+EAGLE3 | 已判出 | 853998／854010 |
| deadline TBT_slo=2T_iter @90% | <3 | <3.5 (n/a) | <3 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 853998／854010 |
| deadline TBT_slo=2T_iter @99% | <3 | <3.5 (n/a) | <3 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 853998／854010 |
| deadline TBT_slo=3T_iter @90% | <3 | <3.5 (n/a) | <3 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 853998／854010 |
| deadline TBT_slo=3T_iter @99% | <3 | <3.5 (n/a) | <3 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 853998／854010 |
| deadline TBT_slo=5T_iter @90% | <3 | <3.5 (n/a) | 3.08 (>+2.7%) | undetermined (bounds overlap / grid too high) | 判不出 | 853998／854010 |
| deadline TBT_slo=5T_iter @99% | <3 | <3.5 (n/a) | <3 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 853998／854010 |
| joint @90% | <3 | <3.5 (n/a) | <3 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 853998／854010 |
| joint @99% | <3 | <3.5 (n/a) | <3 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 853998／854010 |

attainment per offered rate (req/s), v1 tight / deadline k=3 / joint:

- mixed4096 (853998): r3: 1.00 / 0.47 / 0.00; r3.5: 0.80 / 0.10 / 0.00; r4: 0.45 / 0.02 / 0.00; r4.5: 0.17 / 0.00 / 0.00
- mixed4096+EAGLE3 (854010): r3.5: 1.00 / 0.69 / 0.00; r4: 0.93 / 0.30 / 0.00; r4.5: 0.48 / 0.14 / 0.00; r5: 0.12 / 0.02 / 0.00
- pd_prio_go (853998): r3: 0.98 / 0.66 / 0.00; r3.5: 0.96 / 0.20 / 0.00; r4: 0.61 / 0.06 / 0.00; r4.5: 0.36 / 0.03 / 0.00

### (d) Poisson, hgpn027

job ids: mixed4096 856513; mixed4096+EAGLE3 856513; pd_prio_go 856513; pd_prio_go+EAGLE3_sync 856513

| SLO family | mixed4096 | mixed4096+EAGLE3 | pd_prio_go | pd_prio_go+EAGLE3_sync | winner among the same-job arms (margin vs runner-up) | 判定 | jobs |
|--|--:|--:|--:|--:|--|--|--|
| v1 tight @90% | 7.66 | 7.61 (-0.7%) | 4.68 (-38.9%) | 5.81 (-24.2%) | tie (<2%): mixed4096 +0.7% over mixed4096+EAGLE3 | 已判出 | 856513 |
| v1 tight @99% | <6 | <6 (n/a) | <3 (n/a) | <4 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 856513 |
| Sarathi P99 TBT<=2T_iter | <6 | <6 (n/a) | <3 (n/a) | <4 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 856513 |
| Sarathi P90 TBT<=2T_iter (extra) | <6 | <6 (n/a) | <3 (n/a) | <4 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 856513 |
| Sarathi P99 TBT<=3T_iter | <6 | <6 (n/a) | <3 (n/a) | <4 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 856513 |
| Sarathi P90 TBT<=3T_iter (extra) | <6 | <6 (n/a) [token: 7.50] | 4.50 (n/a) | <4 (n/a) [token: 4.50] | undetermined (bounds overlap / grid too high) | 判不出 | 856513 |
| Sarathi P99 TBT<=5T_iter | <6 | <6 (n/a) | 4.50 (n/a) | <4 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 856513 |
| Sarathi P90 TBT<=5T_iter (extra) | 6.50 | 6.50 (+0.0%) [token: >=10] | >=6 (n/a) | 6.50 (+0.0%) [token: >=8] | undetermined (bounds overlap / grid too high) | 判不出 | 856513 |
| Sarathi P99 TBT<=10T_iter | <6 | <6 (n/a) | >=6 (n/a) | <4 (n/a) [token: 5.50] | **pd_prio_go** by >+0.0% over mixed4096 | 已判出 | 856513 |
| Sarathi P90 TBT<=10T_iter (extra) | >=10 | >=10 (n/a) | >=6 (n/a) | >=8 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 856513 |
| deadline TBT_slo=2T_iter @90% | <6 | <6 (n/a) | <3 (n/a) | <4 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 856513 |
| deadline TBT_slo=2T_iter @99% | <6 | <6 (n/a) | <3 (n/a) | <4 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 856513 |
| deadline TBT_slo=3T_iter @90% | <6 | <6 (n/a) | 4.19 (n/a) | 4.54 (n/a) [token: 4.57] | undetermined (bounds overlap / grid too high) | 判不出 | 856513 |
| deadline TBT_slo=3T_iter @99% | <6 | <6 (n/a) | <3 (n/a) | <4 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 856513 |
| deadline TBT_slo=5T_iter @90% | 6.10 | 7.72 (+26.6%) [token: 7.76] | >=6 (n/a) | 7.85 (+28.7%) [token: 7.93] | undetermined (bounds overlap / grid too high) | 判不出 | 856513 |
| deadline TBT_slo=5T_iter @99% | <6 | <6 (n/a) | 3.25 (n/a) | <4 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 856513 |
| joint @90% | <6 | <6 (n/a) | 4.04 (n/a) | <4 (n/a) | 判不出：colocate 沒量 <6 req/s（已由 round C (d) 補上，見該節：pd_prio_go 勝） | 判不出 | 856513 |
| joint @99% | <6 | <6 (n/a) | <3 (n/a) | <4 (n/a) | 判不出：colocate 沒量 <6 req/s（已由 round C (d) 補上，見該節：pd_prio_go 勝） | 判不出 | 856513 |

attainment per offered rate (req/s), v1 tight / deadline k=3 / joint:

- mixed4096 (856513): r6: 0.93 / 0.51 / 0.00; r7: 0.92 / 0.12 / 0.00; r8: 0.89 / 0.02 / 0.00; r9: 0.91 / 0.03 / 0.00; r10: 0.85 / 0.01 / 0.00
- mixed4096+EAGLE3 (856513): r6: 0.92 / 0.88 / 0.00; r7: 0.92 / 0.80 / 0.00; r8: 0.89 / 0.70 / 0.00; r9: 0.91 / 0.66 / 0.00; r10: 0.85 / 0.58 / 0.00
- pd_prio_go (856513): r3: 0.94 / 0.96 / 0.94; r4: 0.93 / 0.94 / 0.93; r5: 0.88 / 0.75 / 0.00; r6: 0.88 / 0.75 / 0.00
- pd_prio_go+EAGLE3_sync (856513): r4: 0.93 / 0.94 / 0.00; r5: 0.93 / 0.87 / 0.00; r6: 0.89 / 0.76 / 0.00; r7: 0.89 / 0.74 / 0.00; r8: 0.85 / 0.63 / 0.00

### (a) gamma CV4, hgpn072

job ids: mixed4096 856572; mixed4096+EAGLE3 856572; pd_prio_go 856576; pd_prio_go+EAGLE3_sync 856576

| SLO family | mixed4096 | mixed4096+EAGLE3 | pd_prio_go | pd_prio_go+EAGLE3_sync | winner among the same-job arms (margin vs runner-up) | 判定 | jobs |
|--|--:|--:|--:|--:|--|--|--|
| v1 tight @90% | 1.92 | 1.51 (-21.4%) | <1 (<-47.9%) | <1 (<-47.9%) | **mixed4096** by +27.2% over mixed4096+EAGLE3 | 已判出 | 856572／856576 |
| v1 tight @99% | <1 | <1 (n/a) | <1 (n/a) | <1 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 856572／856576 |
| Sarathi P99 TBT<=2T_iter | <1 | <1 (n/a) | <1 (n/a) | <1 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 856572／856576 |
| Sarathi P90 TBT<=2T_iter (extra) | <1 | <1 (n/a) | <1 (n/a) | <1 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 856572／856576 |
| Sarathi P99 TBT<=3T_iter | <1 | <1 (n/a) | <1 (n/a) | <1 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 856572／856576 |
| Sarathi P90 TBT<=3T_iter (extra) | 1.50 | <1 (<-33.3%) [token: >=4] | 1.50 (+0.0%) | <1 (<-33.3%) [token: 2.50] | tie (<2%): pd_prio_go +0.0% over mixed4096 | 已判出 | 856572／856576 |
| Sarathi P99 TBT<=5T_iter | <1 | <1 (n/a) | <1 (n/a) | <1 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 856572／856576 |
| Sarathi P90 TBT<=5T_iter (extra) | >=4 | >=4 (n/a) | >=4 (n/a) | 3.50 (n/a) [token: >=4] | undetermined (bounds overlap / grid too high) | 判不出 | 856572／856576 |
| Sarathi P99 TBT<=10T_iter | <1 | <1 (n/a) [token: 1.50] | >=4 (n/a) | <1 (n/a) [token: >=4] | **pd_prio_go** by >+300.0% over mixed4096 | 已判出 | 856572／856576 |
| Sarathi P90 TBT<=10T_iter (extra) | >=4 | >=4 (n/a) | >=4 (n/a) | >=4 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 856572／856576 |
| deadline TBT_slo=2T_iter @90% | <1 | <1 (n/a) | <1 (n/a) | <1 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 856572／856576 |
| deadline TBT_slo=2T_iter @99% | <1 | <1 (n/a) | <1 (n/a) | <1 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 856572／856576 |
| deadline TBT_slo=3T_iter @90% | <1 | <1 (n/a) | <1 (n/a) | <1 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 856572／856576 |
| deadline TBT_slo=3T_iter @99% | <1 | <1 (n/a) | <1 (n/a) | <1 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 856572／856576 |
| deadline TBT_slo=5T_iter @90% | 1.43 | 1.36 (-4.9%) [token: 1.37] | 1.02 (-28.7%) | 1.22 (-14.7%) [token: 1.26] | **mixed4096** by +5.1% over mixed4096+EAGLE3 | 已判出 | 856572／856576 |
| deadline TBT_slo=5T_iter @99% | <1 | <1 (n/a) | <1 (n/a) | <1 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 856572／856576 |
| joint @90% | <1 | <1 (n/a) | <1 (n/a) | <1 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 856572／856576 |
| joint @99% | <1 | <1 (n/a) | <1 (n/a) | <1 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 856572／856576 |

attainment per offered rate (req/s), v1 tight / deadline k=3 / joint:

- mixed4096 (856572): r1: 0.96 / 0.82 / 0.00; r2: 0.90 / 0.63 / 0.00; r3: 0.84 / 0.47 / 0.00; r4: 0.82 / 0.52 / 0.00
- mixed4096+EAGLE3 (856572): r1: 0.94 / 0.83 / 0.00; r2: 0.86 / 0.70 / 0.00; r3: 0.81 / 0.56 / 0.00; r4: 0.80 / 0.59 / 0.00
- pd_prio_go (856576): r1: 0.79 / 0.76 / 0.00; r2: 0.64 / 0.60 / 0.00; r3: 0.54 / 0.47 / 0.00; r4: 0.59 / 0.52 / 0.00
- pd_prio_go+EAGLE3_sync (856576): r1: 0.90 / 0.81 / 0.00; r2: 0.80 / 0.66 / 0.00; r3: 0.71 / 0.53 / 0.00; r4: 0.74 / 0.57 / 0.00

### (d) gamma CV4, hgpn072

job ids: mixed4096 856654; mixed4096+EAGLE3 856654; pd_prio_go 856752; pd_prio_go+EAGLE3_sync 856752

| SLO family | mixed4096 | mixed4096+EAGLE3 | pd_prio_go | pd_prio_go+EAGLE3_sync | winner among the same-job arms (margin vs runner-up) | 判定 | jobs |
|--|--:|--:|--:|--:|--|--|--|
| v1 tight @90% | <1 | <1 (n/a) | <1 (n/a) | <1 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 856654／856752 |
| v1 tight @99% | <1 | <1 (n/a) | <1 (n/a) | <1 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 856654／856752 |
| Sarathi P99 TBT<=2T_iter | <1 | <1 (n/a) | <1 (n/a) | <1 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 856654／856752 |
| Sarathi P90 TBT<=2T_iter (extra) | <1 | <1 (n/a) | <1 (n/a) | <1 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 856654／856752 |
| Sarathi P99 TBT<=3T_iter | <1 | <1 (n/a) | <1 (n/a) | <1 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 856654／856752 |
| Sarathi P90 TBT<=3T_iter (extra) | <1 | <1 (n/a) [token: 2.50] | <1 (n/a) | <1 (n/a) [token: 1.50] | undetermined (bounds overlap / grid too high) | 判不出 | 856654／856752 |
| Sarathi P99 TBT<=5T_iter | <1 | <1 (n/a) | <1 (n/a) | <1 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 856654／856752 |
| Sarathi P90 TBT<=5T_iter (extra) | >=4 | >=4 (n/a) | >=4 (n/a) | 2.50 (n/a) [token: >=4] | undetermined (bounds overlap / grid too high) | 判不出 | 856654／856752 |
| Sarathi P99 TBT<=10T_iter | <1 | <1 (n/a) | 1.50 (>+50.0%) | <1 (n/a) [token: 1.50] | **pd_prio_go** by >+50.0% over mixed4096 | 已判出 | 856654／856752 |
| Sarathi P90 TBT<=10T_iter (extra) | >=4 | >=4 (n/a) | >=4 (n/a) | >=4 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 856654／856752 |
| deadline TBT_slo=2T_iter @90% | <1 | <1 (n/a) | <1 (n/a) | <1 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 856654／856752 |
| deadline TBT_slo=2T_iter @99% | <1 | <1 (n/a) | <1 (n/a) | <1 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 856654／856752 |
| deadline TBT_slo=3T_iter @90% | <1 | <1 (n/a) | <1 (n/a) | <1 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 856654／856752 |
| deadline TBT_slo=3T_iter @99% | <1 | <1 (n/a) | <1 (n/a) | <1 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 856654／856752 |
| deadline TBT_slo=5T_iter @90% | <1 | <1 (n/a) | <1 (n/a) | <1 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 856654／856752 |
| deadline TBT_slo=5T_iter @99% | <1 | <1 (n/a) | <1 (n/a) | <1 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 856654／856752 |
| joint @90% | <1 | <1 (n/a) | <1 (n/a) | <1 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 856654／856752 |
| joint @99% | <1 | <1 (n/a) | <1 (n/a) | <1 (n/a) | undetermined (bounds overlap / grid too high) | 判不出 | 856654／856752 |

attainment per offered rate (req/s), v1 tight / deadline k=3 / joint:

- mixed4096 (856654): r1: 0.65 / 0.51 / 0.00; r2: 0.59 / 0.37 / 0.00; r3: 0.62 / 0.28 / 0.00; r4: 0.60 / 0.29 / 0.00
- mixed4096+EAGLE3 (856654): r1: 0.64 / 0.57 / 0.00; r2: 0.58 / 0.46 / 0.00; r3: 0.61 / 0.43 / 0.00; r4: 0.57 / 0.41 / 0.00
- pd_prio_go (856752): r1: 0.58 / 0.51 / 0.00; r2: 0.49 / 0.38 / 0.00; r3: 0.52 / 0.30 / 0.00; r4: 0.51 / 0.30 / 0.00
- pd_prio_go+EAGLE3_sync (856752): r1: 0.59 / 0.51 / 0.00; r2: 0.53 / 0.42 / 0.00; r3: 0.55 / 0.39 / 0.00; r4: 0.52 / 0.37 / 0.00
