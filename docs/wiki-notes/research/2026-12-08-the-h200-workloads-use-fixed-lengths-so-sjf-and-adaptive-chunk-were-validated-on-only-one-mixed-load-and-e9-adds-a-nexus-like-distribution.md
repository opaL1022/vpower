---
id: 2026-12-08-the-h200-workloads-use-fixed-lengths-so-sjf-and-adaptive-chunk-were-validated-on-only-one-mixed-load-and-e9-adds-a-nexus-like-distribution
problem: vm-final-per-sm-dvfs
kind: research
updated: 2026-12-08
confidence: medium
confidence_note: "負載定義與 Nexus 資料集數字是讀來源檔；對 scheduler 的影響是依旋鈕定義的推論，沒有實測；E9 尚未跑。"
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

臂：mixed4096、pd_prio_go（FINAL v3）、拿掉 SJF 與 adaptive chunk 的消融。

**結果：待補。**
