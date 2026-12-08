---
id: 2026-12-08-the-h200-workloads-use-fixed-lengths-so-sjf-and-adaptive-chunk-were-validated-on-only-one-mixed-load-and-e9-adds-a-nexus-like-distribution
problem: vm-final-per-sm-dvfs
kind: research
updated: 2026-12-08
confidence: medium
confidence_note: "負載定義與 Nexus 資料集數字是讀來源檔；第 2 節是依旋鈕定義的推論；第 4 節 E9 是 2026-12-08 實測（單次、同 job 同節點）。"
---

# 負載缺口：H200 的四種負載長度都是固定的（2026-12-08）

**結論：scheduler 為長短混合設計的部分（SJF、adaptive chunk），只在 (d) 一種負載上驗證過；輸出長短不一造成的 decode batch 進出完全沒測。** 補救是 E9（仿 Nexus Mixed 的分布型負載），結果待補。

## 1. 現況

- H200 的負載：(a) 2048/256、(b) 512/512、(c) 8192/256、(d) 80%×512＋20%×8192、輸出 256。輸出全部固定（bench_serving 忽略 EOS、用 `--sharegpt-output-len`）。來源：vpower repo 的 `pd/SCOREBOARD_v2_draft.md:16-20`、`pd/SCENARIOS.md:249`。
- 凍結的計分 v1（`pd/SCOREBOARD.md:24`）原本的 (c) 是分布型：仿 ShareGPT 的輸入／輸出長度分布（log-normal）。H200 的 v2 草案把 (c) 改成固定 8192/256，分布型因此消失。
- Nexus 用真實資料集的長度分布：Long Data Collections、ArXiv Summarization、ShareGPT，以及 Mixed＝60% ShareGPT＋40% Long Data（見 [[2026-12-08-nexus-partitions-sms-and-tunes-the-ratio-while-we-share-the-whole-gpu-with-priority-and-add-eagle3-so-the-two-are-not-comparable-on-throughput]]）。

## 2. 影響【推論：依旋鈕定義】

旋鈕定義讀自 vpower repo 的 `src/pyhook41/sitecustomize.py`（2026-12-08 版）：

- SJF：`VP_PD_SJF`、aging 預設 500 ms、短 prompt 門檻預設 2048 token，定義在 608–610 行；排序在 799–801 行（超過 aging 的排前面，其餘依 `len(origin_input_ids)` 升冪）。
- adaptive chunk：`VP_PD_ADAPT` 模式 1–4，定義在 592–596 行（長 prompt 門檻 `VP_PD_ADAPT_LONG` 預設 4096）；模式 4（759–761 行）要求「近 T 秒內同時到過短 prompt 與長 prompt」，且等待中的 token 數低於門檻，才開 chunk 與短優先。FINAL v3 的臂字串含 `_kX4`，`jobs/jsrv41.job.sh` 把 `_kX<n>` 轉成 `VP_PD_ADAPT=<n>`，所以用的是**模式 4**（E3 另設 `VP_PD_ADAPT_T=5`）。

由此推得：

- **SJF 在 (a)(b)(c) 等於 FCFS**，因為每個請求一樣長（排序鍵相同）。
- **adaptive chunk 只有 (d) 會觸發**：模式 4 要同時有 ≤2048 與 >4096 的 prompt，四種負載裡只有 (d) 符合。
- **輸出長短不一造成的 decode batch 進出完全沒測過**（輸出全固定 256 或 512）。
- 所以 scheduler 為長短混合設計的部分，只在 (d) 一種負載上驗證過。

## 3. 補救：E9

2026-12-08 使用者核准補實驗 E9（nano4，200 SU）。負載為「仿 Nexus Mixed」：

| 成分 | 比例 | 輸入 median／σ | 輸出 median／σ |
|---|---|---|---|
| ShareGPT 型 | 60% | 432／0.49 | 37／1.42 |
| Long-Data 型 | 40% | 5461／0.32 | 159／0.46 |

由 Nexus Table 1 的 P50／P95 擬合 log-normal（Table 1 數字見 vpower repo `docs/same-gpu-pd-eval-settings.md:143-160`）。

臂：mixed4096、pd_prio_go（FINAL v3）、拿掉 SJF 與 adaptive chunk 的消融（實際行為＝FIFO＋永遠切 4096，`VP_PD_PIPE` 也一起拿掉）。

## 4. E9 結果（2026-12-08，nano4 job 990971，三臂同 job 同節點，單次）

合併後實測長度（16,000 筆）：輸入 mean 2533／P50 681／P95 7774；輸出 mean 122／P50 95／P95 344。輸出長度靠 ignore EOS 精確遵守，三條線所有請求都驗過（完成 100%、長度與池一致）。網格：solo 160；rate 2、3、4（各 300 req）＋6、8、10、11、12、13、14、16（各 600 req）。計分 SCOREBOARD v1，參考＝同 job mixed4096 的 solo（TPOT_solo 3.54 ms；連續長度的 TTFT_solo 用每 8 個 solo 一箱分段內插，E3 四張表用新版重算逐字相同）。

| SLO 家族 | 欄 | mixed4096 | pd_prio_go | 拿掉 SJF＋adaptive |
|--|--|--:|--:|--:|
| v1 tight | @90% | 8.58 | 8.16 (−4.9%) | 6.23 (−27.4%) |
| v1 tight | @99% | 4.00 | 6.00 (+50.0%) | 2.40 (−40.0%) |
| joint | @90% | 2.10 | 6.18 (+194.3%) | 6.03 (+187.1%) |
| sarathi m=5 | @99% | 2.50 | 7.00 (+180.0%) | 7.00 (+180.0%) |
| deadline k=3 | @90% | 6.06 | 6.53 (+7.8%) | 6.00 (−1.0%) |
| deadline k=3 | @99% | 3.25 | 4.15 (+27.7%) | 2.50 (−23.1%) |

按 prompt 長度拆開的 TTFT 中位數（ms）與全 token ITL p99（ms）：

| rate | 臂 | 短（≤2048） | 長（>4096） | ITL p99 |
|--|--|--:|--:|--:|
| 10 | mixed4096 | 46 | 156 | 71.2 |
| 10 | pd_prio_go | 105 | 503 | 35.1 |
| 10 | 消融 | 265 | 461 | 30.2 |
| 12 | mixed4096 | 70 | 175 | 77.6 |
| 12 | pd_prio_go | 140 | 842 | 40.0 |
| 12 | 消融 | 626 | 742 | 35.4 |

- 【已證】adaptive chunk 在這個負載真的有在動作（smoke 的 pd 臂 378 次決策中 360 次切 chunk），第 2 節「只在 (d) 驗證過」的缺口補上了。
- 【已證】SJF＋adaptive 的效果落在短 prompt 的 TTFT（10 req/s：265→105 ms；12 req/s：626→140 ms），長 prompt 付一點代價（461→503、742→842 ms）；拿掉後 v1 @90% 從 −4.9% 掉到 −27.4%。
- 【已證】出字尾延遲仍是 PD 的強項：ITL p99 約是 mixed4096 的一半；尾延遲類 SLO（v1 @99%、joint、deadline k=3）PD 都贏。
- 【已證】mixed4096 的 TTFT 在各長度都最低，PD 在 v1 @90% 的 −4.9% 來自 TTFT。
- 【推論】PD 在這個負載的 v1 @90% 差距比 E3 的 (a) −15.5%、(d) −9.9% 小，可能因為平均輸出只有 122 token；沒有另外拆。
- 限制：單次量測；消融同時拿掉 SJF、adaptive、PIPE；沒有 EAGLE3 臂（工作區沒有 drafter 權重）；ShareGPT 型輸出 P99 678（Nexus 474），log-normal 尾巴所致。
- 花費：smoke 16.1＋正式 65.1＝81.2 SU（授權 200）。
