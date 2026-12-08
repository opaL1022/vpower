---
id: 2026-12-01-same-job-rerun-confirms-muxwise-loses-all-four-workloads-the-at-99-percent-pd-wins-in-c-and-d-were-grid-and-threshold-artifacts-and-eager-prefill-leaves-the-moe-gpu-idle-two-thirds-of-the-time
problem: vm-final-per-sm-dvfs
kind: result
aliases: [vpower-e3-e7-e8, muxwise-same-job-rerun, prefill-graph-dense-vs-moe]
tags: [vpower, h200, nano4, same-gpu-pd, muxwise, cuda-graph, prefill, nsys, goodput]
updated: 2026-12-01
confidence: medium
confidence_note: "nano4 H200、SGLang 0.5.19、Qwen3-30B-A3B-FP8（E3、E7）與 Qwen3-8B-FP8（E8）。全部單次量測，沒有重複。E8 的曲線合併自多個 job（同一臂的低段與高段是不同 server 啟動、不同節點）。E7 的 nsys 對 eager 臂有擾動，沒有量大小。text pool 用同一支腳本在新環境重建，內容逐字不同於原作者的 pool，絕對 goodput 與 FINAL v3 差數個百分點；三臂比較用同一份 pool，不受影響。標【已證】＝這次直接量到，【推論】＝由數字反推。"
---

# 同 job 重跑：MuxWise 四種負載都最差；主表 @99% 的 (c)(d) PD 優勢是格點與門檻造成的；eager prefill 讓 MoE 的 GPU 三分之二時間閒著

## 0. 這頁回答什麼

[[2026-12-01-team-todo-freeze-experiments-by-12-15-slides-before-12-22-video-and-git-by-12-24]] 列了三個補實驗，這頁是它們在 nano4 上的結果：

- **E3**：MuxWise 公開版與 FINAL v3 同 job、同節點重跑，補上「MuxWise 未與最終版同 job 比」的缺口。
- **E7**：用 nsys 看 eager 與 graph 的 prefill，GPU 有多少時間在等 CPU 送 kernel。
- **E8**：dense 模型（Qwen3-8B-FP8）上 prefill graph 還有多少效益，對照 30B MoE。

## 1. 名詞

完整名詞表見 [[2026-12-01-on-one-h200-colocate-mixed-chunk-with-eagle3-wins-throughput-slos-while-same-gpu-pd-wins-every-tail-latency-slo-and-the-gap-is-latency-allocation-not-capacity]] §0，這裡只列本頁新增或需要重申的：

| 名稱 | 意思 |
|---|---|
| mixed4096 | 不分離的 baseline（chunk 4096、mixed-chunk） |
| pd_prio_go | FINAL v3 的同卡 PD，**prefill graph 開** |
| pd eager | 同臂加後綴 `_nopg`：不錄 prefill graph（server log 有 `Disable prefill CUDA graph`、沒有 `[vp_pgraph]`），其餘旋鈕完全相同 |
| muxwise_pub | MuxWise 公開版（上游 pdmux 原樣＋修正＋八組分區），見 [[2026-12-01-the-public-muxwise-code-is-sglang-pdmux-and-on-one-h200-it-loses-to-colocate-and-to-our-pd-while-the-papers-gain-depends-on-a-chunked-prefill-baseline]] |
| 負載 | (a) 2048/256；(b) 512/512；(c) 8192/256；(d) 80% 512＋20% 8192 |
| v1 tight @90%／@99% | TTFT ≤ 7.5×solo 且 TPOT ≤ 7.5×solo，達成率 ≥90%（或 99%）的最大 rate（req/s），內插 |

## 2. E3：MuxWise 同 job 重跑（30B）

三臂同 job、同節點、各一張 GPU；計分用 repo 的 `pd/score_multi.py`，參考臂是同 job mixed4096 的 solo。括號是相對同 job mixed4096。

| 負載 | 指標 | mixed4096 | pd_prio_go | muxwise_pub |
|--|--|--:|--:|--:|
| (a) | v1 @90% | 15.53 | 13.12 (−15.5%) | 10.30 (−33.7%) |
| (a) | v1 @99% | 15.05 | 10.00 (−33.6%) | 9.20 (−38.9%) |
| (a) | joint @90% | 1.15 | 8.30 (+621.7%) | <1 |
| (a) | Sarathi m=5 @90% | 11.00 | 11.50 (+4.5%) | 3.75 (−65.9%) |
| (b) | v1 @90% | 24.17 | 20.69 (−14.4%) | 7.50 (−69.0%) |
| (b) | v1 @99% | 22.31 | 16.86 (−24.4%) | <2 |
| (b) | joint @90% | 9.50 | 14.40 (+51.6%) | <2 |
| (b) | Sarathi m=5 @90% | 18.00 | 19.00 (+5.6%) | 6.75 (−62.5%) |
| (c) | v1 @90% | 3.27 | 3.36 (+2.8%) | 2.68 (−18.0%) |
| (c) | v1 @99% | 3.03 | 2.71 (−10.6%) | 2.29 (−24.4%) |
| (c) | joint @90% | 0.55 | 1.07 (+94.5%) | 0.55 (+0.0%) |
| (c) | Sarathi m=5 @90% | 2.75 | 2.12 (−22.9%) | 2.00 (−27.3%) |
| (d) | v1 @90% | 8.41 | 7.58 (−9.9%) | 3.46 (−58.9%) |
| (d) | v1 @99% | 3.12 | 4.00 (+28.2%) | <1 |
| (d) | joint @90% | 2.09 | 4.09 (+95.7%) | 1.07 (−48.8%) |
| (d) | Sarathi m=5 @90% | 7.25 | 5.75 (−20.7%) | 4.50 (−37.9%) |

**結論【已證】**：v1 @90% 四種負載都是 MuxWise 最差，與 round C 一致，沒有翻案。其他家族（Sarathi m=2/3/10、deadline）方向相同，MuxWise 幾乎都最低或低於網格下界。

### 與舊值對照

| 比較 | 舊值 | 這次 |
|--|--|--|
| MuxWise v1@90，(a)／(b)／(d)（round C） | 10.31／7.62／3.54 | 10.30／7.50／3.46（一致） |
| MuxWise v1@90，(c) | 2.56（舊表 control 被格點截斷成 ≥3.5） | 2.68，mixed 3.27，−18.0%（網格涵蓋交叉點） |
| mixed4096 v1@90（a/b/c/d），FINAL v3 | 15.49／24.43／3.34／8.31 | 15.53／24.17／3.27／8.41（差 ≤2.3%） |
| pd_prio_go v1@90（a/b/c/d），FINAL v3 | 12.88／20.87／3.57／7.85 | 13.12／20.69／3.36／7.58（差 ≤5.9%，(c) 最大） |
| pd_prio_go v1@99（a/b/c/d），FINAL v3 | 10.73／16.86／2.75／4.17 | 10.00／16.86／2.71／4.00 |

## 3. E3 的額外發現：FINAL v3 主表 @99% 的 (c) +44.0% 與 (d) +317% 沒有重現

| 格 | FINAL v3 | 這次 | 原因 |
|--|--|--|--|
| (c) @99%，pd_prio_go 對 mixed | **+44.0%**（mixed 1.91） | **−10.6%**（mixed 3.03） | 【已證】FINAL 的 mixed 網格在 1.75 與 3.5 之間沒有點，99% 交叉點是在稀疏網格內插；這次 2.5–4.5 的稠密網格量到 3.03 |
| (d) @99%，pd_prio_go 對 mixed | **+317%**（mixed 1.00） | **+28.2%**（mixed 3.12） | 【已證】FINAL 的 mixed 在 1–3 req/s 的達成率都壓在 0.99 門檻上；這次同一組 rate 點上 mixed 的達成率落在門檻另一側。不是網格稀疏，是門檻附近的雜訊 |

- (d) 「PD 在 99% 較穩」的方向仍在，幅度大幅縮小；(c) @99% 的 PD 優勢不成立。
- **報告不要再引用 +44%／+317%。**
- 單次量測（同 job 同節點、沒有重複）；@99% 對格點與門檻附近的雜訊敏感，這兩格也不要當精確值。

## 4. E7：nsys 看 eager 與 graph 的 prefill（30B，solo 2048/256）

nsys 只錄 CUDA（`--trace=cuda --cuda-graph-trace=node`）；solo 階段開始後 10 s 起錄 25 s。以載著最大 `fused_moe` grid 的 stream 當 prefill stream，kernel 間隔 >5 ms 切成一次 prefill；表中只計 kernel 數 >100 的 burst。數字是每次 prefill 的中位數。

| 臂 | burst 數 | 時間窗 ms | kernel 忙碌 ms | 空檔 ms | 空檔占比 | kernel 數／次 | 在 graph 內 |
|--|--:|--:|--:|--:|--:|--:|--:|
| pd_prio_go，prefill graph 開 | 15 | 30.3 | 27.1 | 3.1 | 10.4% | 1137 | 80% |
| pd_prio_go，eager（`_nopg`） | 14 | 90.0 | 29.8 | 60.1 | 66.9% | 1081 | 0% |

- **【已證】eager 下一次 2048-token prefill 的 GPU 時間窗 90.0 ms，kernel 只忙 29.8 ms，66.9% 是 GPU 在等 CPU 送 kernel。** 這把 A0 原本只是推論的「prefill 慢在 CPU 送出」變成直接量測。
- **【已證】兩臂 GPU 忙碌時間幾乎一樣**（27.1 對 29.8 ms）：要算的東西沒變，變的只有 kernel 之間的空檔。
- 約 55–60% 的 kernel 單顆短於 10 µs（graph 60%、eager 56%），每次 prefill 約 1,100 顆。
- 不開 nsys 的 solo TTFT（job 903951）：mixed4096 35.88、pd graph 36.70、pd eager 86.54 ms。nsys 的 90.0 ms 時間窗與 86.54 ms 同一量級，所以 eager 的時間窗沒有被明顯放大，但這是間接比較。
- 限制：
  - 只有 solo 2048/256 一個形狀，沒有 decode 併發。
  - nsys 對 eager 臂（每次 prefill 約 1,000 次 launch）的擾動比 graph 臂大，**沒有量擾動大小**，66.9% 應視為「接近」而非精確值。
  - eager 臂的 solo bench 在 nsys 結束後卡住、被 timeout 殺掉（rc=124），所以 TTFT 改引用 903951；原因沒查，猜測是 nsys 結束與 client 連線互相干擾，未確認。

## 5. E8：dense 8B 上 prefill graph 的效益

### solo TTFT（64 個 solo 請求中位數，ms）

| 模型／輸入 | mixed4096 | pd graph | pd eager | eager − graph |
|--|--:|--:|--:|--:|
| 8B，2048 | 37.57 | 38.92 | 41.57 | +2.65（+6.8%） |
| 8B，512 | 15.98 | 16.88 | 38.58 | +21.70（+129%） |
| 30B，2048（job 903951） | 35.88 | 36.70 | 86.54 | +49.84（+136%） |
| 30B，2048，舊值（repo `pd/REPORT.md` §3，較早版本） | － | 44.7 | 96.5 | +51.8 |

### goodput（v1 tight，req/s；括號相對同負載 mixed4096）

| 負載 | 指標 | mixed4096 | pd graph | pd eager | graph 相對 eager |
|--|--|--:|--:|--:|--:|
| (a) 8B 2048/256 | @90% | 15.01 | 14.11 (−6.0%) | 13.70 (−8.7%) | +3.0% |
| (a) | @99% | 13.21 | 12.20 (−7.6%) | 11.33 (−14.2%) | +7.7% |
| (b) 8B 512/512 | @90% | 24.52 | 26.16 (+6.7%) | 24.74 (+0.9%) | +5.7% |
| (b) | @99% | 22.25 | 22.48 (+1.0%) | 21.67 (−2.6%) | +3.7% |

### 低 rate 的 TTFT p50（ms）

| 負載 | rate | mixed4096 | pd graph | pd eager |
|--|--:|--:|--:|--:|
| (a) | 2 | 45.9 | 51.8 | 52.8 |
| (a) | 9 | 53.0 | 61.3 | 56.8 |
| (b) | 2 | 20.5 | 24.8 | 56.2 |
| (b) | 15 | 25.9 | 36.3 | 64.1 |
| (b) | 22 | 49.4 | 58.3 | 81.1 |

**結論**

- **【已證】8B 兩種輸入長度的 eager solo TTFT 都落在約 39–42 ms，與 prompt 長度無關**；30B 約 86 ms；graph 版隨 prompt 長度縮放。【推論】這是 CPU 送 kernel 的下限（30B 由 E7 的 nsys 直接證實，8B 沒跑 nsys）。
- **【已證】graph 對 eager 的 solo TTFT 差：8B 2048 輸入只省 2.7 ms，8B 512 輸入省 21.7 ms，30B MoE 2048 輸入省約 50 ms。**【推論】8B 2048 輸入的 prefill GPU 時間（以 graph 版 TTFT 約 38 ms 估）剛好蓋住 eager 的下限，512 輸入蓋不住。
- **【推論】8B 的 GPU 空檔沒有用 nsys 量**，上面的解釋是由 TTFT 反推：MoE 每層 kernel 多而小（E7：約 1,100 顆／prefill），CPU 下限遠高於 GPU 時間；dense 8B 的 CPU 下限只有約 40 ms。
- goodput（v1）上 graph 的效益只有 +3.0%（(a)）與 +5.7%（(b)）@90%，因為 v1 的 TTFT 門檻是 7.5×solo，很鬆（8B (b) 約 120 ms），eager 的 56 ms 遠在門檻內。graph 的優勢出現在 TTFT 本身（(b) 低 rate 下 p50 24.8 對 56.2 ms），不是在 v1 達成率。
- 其他家族（joint、Sarathi、deadline）對網格點很敏感（間距 2–4 req/s），差距多在一個格點內，不能解讀成 graph 較差或較好。

## 6. 對報告的意義

1. **MuxWise 對比可以寫「同 job、同節點」了**：三臂同 job 各一張 GPU，v1 @90% 四種負載 MuxWise 都最差。
2. **主表 @99% 的 (c)(d) 兩格要改用這次的數字或刪掉**：(c) 改為 PD −10.6%、(d) 改為 PD +28.2%，並註明單次量測；不再引用 +44%／+317%。
3. **D3① 的切入點現在有直接量測**：「MuxWise v3 §3.2.2 認為 prefill graph 啟動開銷小於 kernel 時間，這在 MoE 上不成立」，E7 的空檔 66.9% 與 E8 的 30B 省約 50 ms 是直接證據。同時 dense 8B 在 2048 輸入下確實接近 MuxWise 的前提（只省 2.7 ms）；短 prompt（512）時 dense 也受益（省 21.7 ms）。所以這個論點要限定在「kernel 多而小的 MoE，或 prompt 短」。
4. prefill graph 與 MuxWise 的取捨見 [[2026-12-01-prefill-cuda-graph-is-common-and-muxwise-explicitly-dismissed-it-so-only-the-concurrent-two-graph-path-and-eagle3-on-same-gpu-pd-are-unseen-while-the-three-traps-and-the-baseline-critique-are-already-documented]]。

## 7. 怎麼跑與異常

- 環境：SGLang 0.5.19、torch 2.13.0+cu130、flashinfer 0.6.18、triton 3.7.1；overlay 用 repo 的 pyhook41；MoE 設定用 `moecfg_tuned`（server log 確認載入）。模型為 HF 公開的 Qwen3-30B-A3B-Instruct-2507-FP8 與 Qwen3-8B-FP8。
- 三臂同 job 同節點、各一張 GPU；每個 rate 點用互不重疊的 prompt 切片；Poisson；radix cache 關。
- 帳本（job id／實驗／elapsed／SU，SU＝sacct billing×小時×5）：

| job | 實驗 | elapsed | SU |
|--|--|--|--:|
| 901274 | smoke-1（pool＋30B） | 00:22:05 | 18.4 |
| 901407 | smoke-2（8B） | 00:33:59 | 28.3 |
| 901409 | E3-a（落到壞節點，未跑） | 00:00:57 | 2.4 |
| 901480 | E3-a 重送 | 00:26:16 | 65.7 |
| 902076 | E3-c＋MuxWise (a) 高段補跑 | 00:29:04 | 96.9 |
| 902157 | E8-a | 00:35:56 | 89.8 |
| 902655 | E3-d | 00:27:10 | 67.9 |
| 902900 | E8-b（起跑 42 秒 scancel） | 00:00:42 | 2.3 |
| 902920 | E8-b＋E8-a 高段補跑（6 線） | 00:37:25 | 187.1 |
| 903185 | E3-b | 00:20:31 | 51.3 |
| 903395 | E8-b eager 重跑 | 00:30:12 | 25.2 |
| 903479 | E7 | 00:24:41 | 20.6 |
| 903951 | E8 補：30B solo TTFT | 00:07:47 | 19.5 |
| 904007 | E8-b 高 rate 延伸（第三臂前 scancel） | 00:27:44 | 23.1 |
| 904455 | E8-b eager 高 rate | 00:18:34 | 15.5 |

  合計 713.9 SU（LEDGER 以 sacct 重算），低於 1,000 上限與 900 收尾線。
- 異常：
  - 901409 漏了 `--exclude`，落到一個閒置 clock_event_reasons=0x88、GEMM 8 ms 的壞節點，三臂都沒跑（約 2.4 SU）；補上後重送 901480。
  - 8B 冷 DeepGEMM 暖機被快取鎖序列化（三臂併行約 17 分），超過 `SRV_TO=1720 s`，server 被殺、高 rate 點 bench 失敗；改 `SRV_TO=3000` 補跑。六線版 902920 的 (b) eager 臂等滿 `HWAIT=1500 s` 仍未 healthy 被跳過，另送 903395。
  - MuxWise (a) 高段 10／12 在另一個 job（902076 的第 4 條線）補跑；兩段是不同 server 啟動、不同 seed 與切片，合併計分。
  - E8 同一臂的低段與高段來自不同 job（見 frontmatter 的 confidence_note）；高段延伸 job 的 `NSOLO=0`，計分一律用主網格 job 的 mixed solo 當參考。
  - E7 eager 臂的 solo bench 被 timeout 殺掉（見 §4）。
  - **可重用的坑**：SGLang 0.5.19 把 DeepGEMM／JIT 快取預設寫進使用者家目錄下的 sglang 快取目錄；`XDG_CACHE_HOME` 與 `DG_JIT_CACHE_DIR` 都蓋不掉，**要設 `SGLANG_CACHE_DIR`**。前三個 job（smoke、E3-a、8B smoke）因此寫了約 450 個快取檔進家目錄快取（一個指向別處的 symlink）；發現後改設 `SGLANG_CACHE_DIR` 指進工作區，其後的 job 不再寫，已把當日新增的檔複製進工作區、沒有刪原處。
  - text pool 在新環境重建（見 frontmatter）；沒有重現 EAGLE3 臂；高併發下三臂輸出不逐位元相同（solo 時 16/16 逐 token 一致）。

## 8. 原始資料位置

私有工作區，未進 repo。
