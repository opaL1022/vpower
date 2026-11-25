# A0：H200 serving 最強 baseline（SCOREBOARD v1；2026-11-23～24）

計分照 `pd/SCOREBOARD.md` v1（未修改）；計分程式是 `src/pd/score.py`，由 `src/rescore_s12.py` 擴充；彙整用 `src/pd/a0_report.py`，本頁由 `src/pd/build_a0.py` 產生表格。原始逐請求資料（bench_serving `--output-details`，每臂約 70 MB）留在本機 `results/a0/<TAG>_<job>[_g<i>]/` 與 nano4 `/work/<user>/vp/`，不進 git。git 收的是各臂的 server_info、bench log、計分表，以及本頁。

## 怎麼量的

**模型與負載。**
- 模型：Qwen3-30B-A3B-Instruct-2507-FP8（主）；Qwen3-8B-FP8（次，只跑 6 個臂）。SGLang 0.5.19，H200 單卡。
- 共同 server 參數：`--mem-fraction-static 0.80 --context-length 4096 --max-running-requests 128 --disable-radix-cache`。
- 負載 (a)：in 2048／out 256。負載 (b)：in 512／out 512。都是 `random-ids`、`--random-range-ratio 1.0`、Poisson 到達。

**rate 網格與種子。**
- rate 網格：30B (a) 6／9／11／13／15／17，(b) 6／10／13／15／17／20；8B (a) 同 30B，(b) 8／12／15／17／19／22。網格依偵察 job（846785、846786、846942、846943）定，涵蓋 goodput 交叉點。
- 每個 rate 點 1,000 個 request，計分時丟掉前後各 10%。
- solo（並行 1）：每臂 64 個 request。
- **避開 radix 命中**：所有臂都 `--disable-radix-cache`。每個 rate 點用自己的種子（1000＋i），各臂之間相同；solo 用種子 7，warmup（64 個）用種子 3。
- 各臂實際生效的 server 參數記在 `<arm>.server_info.json`（`/get_server_info`）。

**臂。**
- `chunk{512,1024,2048,4096,8192}`：overlap 開、decode CUDA graph 開、prefill breakable graph 開。
- `chunk*_noov`：同上加 `--disable-overlap-schedule`。
- `mixed2048`：`--chunked-prefill-size 2048 --enable-mixed-chunk`。
- `mixfix2048`：mixed2048 加 FA3 混批次 split-KV 修補（見下）。
- `pdprio`：S12 的解耦 pdmux＋decode 高優先權 stream（pyhook7：`VP_PDMUX_ASYNC=1 VP_PDMUX_PRIO=1`）。

**公平性設定（各臂一致）。**
- server 與 bench client 分核：job 配到的 CPU 中，最後 2 個給 client，其餘給 server（`taskset`）；實際核號印在每臂的 `.out` 開頭。
- MoE config 現況：triton 3.7.1 沒有對應檔，fallback 到 3.2.0 的表，down 沒有專用檔（server log 的 `moecfg:` 行）。A0 先照現狀跑完，另開一輪「兩臂都用本機 tune 過的 config」（見下）。

**重複與節點。**
- 每臂兩次重複（rep 1／rep 2）。
- 前期是單卡 job；後期依使用者同意改成**打包 job**（`jobs/pack4.job.sh`）：每 job 最多 4 張卡、每卡一個獨立臂，各自有 `CUDA_VISIBLE_DEVICES`、port、綁核與輸出目錄。同一組比較（相同 TAG＝同負載同 rep）盡量同包同節點；每臂用哪個節點列在表中。
- 打包 job 開頭做每卡健康檢查：idle clocks_event_reasons、溫度、功耗，以及 bf16 8192³ GEMM 10 次中位數。reasons 含 0x8／0x80，或 GEMM 比參考 1.40 ms 慢 >5% 的卡不用，該臂自動重排。紀錄在 `results/node_health.csv`，之後投遞排除名單上的節點。
- 這次抓到 **hgpn012 gpu2** 的 GEMM 1.644 ms（慢 18%），已排除。
- 第 1 輪的單卡 job 一開始沒有綁核，發現後全部取消重跑（目錄改名 `void_unpinned_*`，不計分）。

**計分規則的解讀。**
- SCOREBOARD 說「solo 一律取最強 baseline 組態的值」，但最強 baseline 本身要靠計分才選得出來。
- 若各臂用自己的 solo 計分，overlap 關掉的臂 solo 較慢、門檻較寬，反而會被選中。
- 所以做法是：先用最嚴的門檻替候選臂排名，第一名當最強 baseline，再用它的 rep-1 solo 計分全部臂。
  - 主比較與 8B：候選＝chunk*＋mixed*；最嚴門檻＝各候選 solo 的 TTFT_solo、TPOT_solo 分別取最小（見「主比較」的規則）。
  - 30B 預設 MoE config 那張表：候選只有 chunk*（coordinator 決定納入 mixed-chunk 之前的規則，保留為紀錄）。
- 副指標的排隊延遲中位數 <2 s，因 bench_serving 沒有逐請求排隊時間，用 median(TTFT − TTFT_solo) 近似。

## FA3 混批次 split-KV 修補（mixfix）

- **SGLang 的混批次只在 `--enable-mixed-chunk` 時發生。** 預設 chunked prefill 的 prefill chunk 與 decode 是分開的 forward（`scheduler.py:1237`、`3820`）。所以 MEASURE「續作 B」那個人為因素，只有 mixed 臂會碰到。
- **修補內容。** `src/pd/fa3fix/sitecustomize.py`：混批次（至少 32 個 1-token 列）的 FA3 extend 改用 `num_splits=1`。
  - microbench（846871）：bs≥64 時每步 attention 省 0.18～4.5 ms，而且**逐位元相同**。
  - bs=16、n≤64 時反而慢、數值也不同，所以設 32 列門檻。
- **serving 層逐 token 驗證（a0id_846886，temperature 0）。** mixed2048、mixfix2048、mixed2048 重跑三者：
  - warmup：64 個同時送出的 request，會產生混批次；log 確認修補有作用（`num_splits 0 -> 1`）。
  - solo：64 個逐一送出。
  - 兩組輸出文字全部相同（64/64）。

## 本機 tune 的 fused_moe config（兩臂一致）

- **tuner 與資料。** SGLang v0.5.19 原始碼的 `benchmark/kernels/fused_moe_triton/tuning_fused_moe_triton_sep.py`，由 `src/pd/moetune/tune_moe.py` 驅動：ray 用 stub、不改 venv、開 up TMA 搜尋、down 有獨立 config。路由用真實文字 8192 token 的 topk dump（`pdm.py --vp-mode dumptopk`）。
- **搜尋範圍。** M＝1～8192 共 19 點；BLOCK_M 依 M 修剪。
- **結果。** 合併成 `results/moecfg_tuned/configs/triton_3_7_1/`（up＋`_down`），以 `SGLANG_MOE_CONFIG_DIR` 給兩臂用；server log 確認載入的是這兩個檔。
- **這一輪的臂。**
  - TAG `a0ta*`／`a0tb*`：chunk4096、chunk8192、pdprio、mixfix2048，兩種負載各 2 輪。
  - TAG `a0tm*`（coordinator 決定把 mixed-chunk 算進最強 baseline 之後補跑）：mixed2048 與 mixfix2048 同 job 同節點各 2 輪；(a) 再加 mixed4096、mixfix4096 各 2 輪（rate 網格延伸到 23）；(b) 加 mixed4096、mixed8192 各 1 輪。
  - (a) 第一次跑的 mixed4096／mixed8192（848415）在 17 req/s 時仍 ≥98.9% 達標，網格不夠高，改名為 `scout_a0tmxa1_*`，不計分。

## 主比較：Qwen3-30B-A3B，兩臂都用本機 tune 的 MoE config，最強 baseline 含 mixed-chunk

**規則（coordinator 決定，使用者可推翻）。**
- 最強 baseline 的候選是 SGLang 原生設定：chunked（`chunk*`）與 mixed-chunk（`mixed*`）。
- 帶 FA3 修補的 `mixfix*` 是「修過人為因素」的版本，單獨列出，不參加最強 baseline 的評選。pd_prio 是我們的 patch，也不參加。
- 排名先用最嚴的門檻（各候選 solo 的 TTFT_solo 與 TPOT_solo 分別取最小）排，第一名就是最強 baseline。
- 主表依 SCOREBOARD 的字面規定，用最強 baseline 自己的 rep-1 solo 當門檻。若它不是最嚴的那組，表下另附「最嚴門檻」的版本。
- 同一 TAG 裡同名的臂，第二份標成 `<arm>@a0tm`（例如與 mixed2048 同 job 的 mixfix2048）。

{{A0_MAIN}}

## 結果：Qwen3-30B-A3B，預設 MoE config（只比 chunked；mixed-chunk 決定之前的紀錄）

{{A0_30B}}

## 結果：Qwen3-8B-FP8（dense 對照；候選含 mixed2048）

{{A0_8B}}

各 rate 點的完整表（tok/s、達標率、TTFT p50／p99、TPOT p50／p99、P99 TBT）在 `results/a0/A0_<a0t_a0tm|a0|a8>_detail.md`。

## 觀察（數字取自上表；goodput 單位 req/s，tight＝k 7.5、90% 達標）

**30B 預設 MoE config，負載 (a)（in 2048／out 256；只比 chunked 的舊規則，這裡的「最強 baseline」不是主比較的結論）**
- **最強 baseline。** chunk8192（13.31／13.30），chunk4096（13.29／13.30）實質打平。chunk ≤2048 明顯較差，例如 chunk2048 是 11.45／11.52。
- **overlap 關掉（`_noov`）一律較差。** 同 chunk 大小低 7%～31%，例如 chunk8192_noov 12.37／11.59。所以 overlap 開是 baseline 的必要條件。
- **mixed2048／mixfix2048 比 chunk8192 高 1%～1.5%**（13.48／13.34、13.50／13.51），與兩輪差（≤0.14）同量級，記「無法區分到小幅領先」。
  - 在參考負載 13 req/s 下：TPOT p50 19.0 vs 20.4 ms，P99 TBT 45 vs 112～139 ms，明顯較好；TTFT p50 較差（110 vs 74 ms）。
- **pd_prio 的 tight 90% goodput 是 13.12／13.06，比最強 baseline 低 1.5%。**
  - tight 99% 只有 7.50／7.26（chunk8192 是 13.03），問題在 TTFT 尾巴：13 req/s 時 TTFT p99 471～499 ms，chunk8192 是 161～166 ms。
  - 換來的是最低的 TPOT（16.4～17.5 ms）與 P99 TBT（30～35 ms）。副指標 P99 TBT ≤25·T_iter 的容量 ≥17（網格上限），chunk8192 只有 11。

**30B 預設 MoE config，負載 (b)（in 512／out 512；同上）**
- **最強 baseline。** chunk8192（15.46／15.45），chunk4096（15.45／15.37）、chunk2048、chunk1024 差 <0.6%。
- **mixed2048／mixfix2048 高 11.6%（17.25／17.25）**，兩輪幾乎完全相同。TPOT p50 11.2 vs 12.9 ms，P99 TBT 22 vs 38～40 ms。decode 重的負載下，把 prefill 併進 decode 步明顯勝出。
- **pd_prio 的 tight 90% goodput 低於網格下限（<6）。**
  - 原因是 TTFT：TTFT_solo 只有 20 ms，tight 門檻 152 ms；pd_prio 在 15 req/s 的 TTFT p50 已到 181／819 ms。
  - loose 90% 是 13.42／11.13，兩輪差很大（第 2 輪 TTFT p50 819 ms）。
- **(b) 第 2 輪的三個 `_noov` 臂低約 18%（13.3→10.9），與第 1 輪不一致。**
  - 這三個臂同在打包 job 847689（hgpn028）。同一包裡 overlap 開的 mixed2048 第 2 輪與第 1 輪完全相同（17.25）。
  - 推論：overlap 關掉時每一步 GPU 都要等 CPU 排程，對 CPU 速度或爭用最敏感。未驗證。這三格兩個值都保留，結論只用「noov 一律較差」，不用它們的確切值。

**主比較（30B，tuned MoE，最強 baseline 含 mixed-chunk）**
- **(a) 最強 baseline 是 mixed4096：tight 90% goodput 17.20／17.20。**
  - chunk8192 是 13.42／13.47，mixed4096 高 28%。mixed2048 只有 13.68／13.69。
  - 原因：(a) 的輸入超過 2048 token，mixed2048 每個 prompt 要分兩個 chunk，TTFT 多一步（TTFT_solo 51 對 42 ms）。chunk 4096 時一個 prompt 一次併進 decode 步。
  - 13 req/s 時，mixed4096 的 TPOT p50 15.0 ms、P99 TBT 53 ms；chunk8192 是 18.7 ms、101 ms。
  - mixed4096 在 17 req/s 時仍 99.9% 達標，19 req/s 時 0%（TTFT 3.3 s）。這時輸出吞吐約 4,300 tok/s，約 16.8 req/s，已到吞吐上限。所以 goodput 等於飽和吞吐，17.20 是 17 與 19 之間的線性內插，實際交叉點在這兩點之間。
  - mixed4096 兩輪同 job 同節點（hgpn003），所以 Δ 0.00 不代表跨節點的散布。
- **(b) 最強 baseline 是 mixed4096≈mixed2048≈mixed8192（17.43／17.43／17.42）**，比 chunk8192（15.78／15.71）高 11%。主表用 mixed4096 的 solo；三者的 solo 幾乎相同（TTFT_solo 19.7～20.9 ms）。
- **門檻。**
  - (a)：最強 baseline mixed4096 的 solo（TTFT_solo 42.1 ms、TPOT_solo 3.61 ms）正好就是各候選中最嚴的，所以只有一組門檻。
  - (b)：mixed4096 的 solo（19.7 ms、3.54 ms）也是最嚴的。
  - 先前擔心「若以 mixed2048 為 baseline，(a) 的 TTFT 門檻會鬆 18%」，因為最強的是 mixed4096，這件事不成立。
- **修過人為因素的版本（FA3 修補）。**
  - (a)：mixfix4096 17.20／17.20，與 mixed4096 完全相同。
  - (b)：mixfix2048 17.47～17.49，mixed2048 17.39～17.47，差 ≤0.1（同 job 同節點那一對是 17.47／17.49 對 17.39／17.47）。
  - 這兩種負載的 prefill chunk 都 ≥512 token，修補只影響 16～256 token 的 chunk，所以沒有差別。
- **pd_prio 對最強 baseline。**
  - (a)：13.80／13.95，低 19%。tight 99% 只有 9.00／8.40。
  - (b)：<6（TTFT）。
  - 原因見下面「pd_prio 的 TTFT 尾巴拆解」。
- **tune 過的 MoE config 的效果**（都用 chunk8192 的門檻，tuned 對預設）：chunk8192 (a) 13.31→13.42（+1%）、(b) 15.46→15.75（+2%）；pd_prio (a) 13.12→13.86（+6%）。

**8B dense（a8；候選含 mixed*，與主比較同規則，表是重新計分、沒有新 job）**
- 依主比較的規則，8B 兩種負載的最強 baseline 都是 mixed2048：(a) 13.23，(b) 17.30。8B 只跑了 mixed2048 一種 chunk 大小。
- (a)：最強 chunk 是 chunk2048≈chunk4096（12.20／12.43、12.20／12.11）；mixed2048 13.23（+8%）；pd_prio 12.58／12.56（+3%）。
- (b)：chunk2048≈chunk4096（17.15／17.27）；mixed2048 17.29（+0.5%，在兩輪差內）；pd_prio 12.59／13.40（−24%），一樣是 TTFT 過不了 tight。
- 8B pd_prio 第一次啟動失敗：pdmux 關掉 chunked prefill，DeepGEMM warmup 要 JIT 65,536 個 M，超過 600 s 健康等待。DeepGEMM 快取建好後，以 1,200 s 等待重跑成功。
- (b) 第 1 輪 pd_prio 最後一個 rate 點（22）被 29 分鐘上限截斷，不影響 goodput 交叉點（在 15 以下）。

**FA3 修補（mixfix vs mixed）**
- 30B 與 8B、兩種負載，mixfix 與 mixed 的 goodput 差都 ≤0.2（在兩輪差內），逐 token 輸出也相同。
- 這與 microbench 一致：這兩種負載的混批次 prefill chunk 多半 ≥512 token（in 2048／512、chunk 2048），split-KV 的人為成本只在 16～256 token 的 chunk 出現。
- 修補對 A0 的排名沒有影響，但對 ShareGPT 型短輸入會有影響（未量）。

**對 SCOREBOARD 的意義**
- 依 coordinator 的決定，最強 baseline 含 mixed-chunk，並套 tune 過的 MoE config：
  - (a)：mixed4096，17.20 req/s。
  - (b)：mixed4096（≈mixed2048／8192），17.43 req/s。
  - 兩者的 solo 都是各候選中最嚴的，門檻就取它們的 solo。
- 「修過人為因素」的版本（FA3 修補）在這兩種負載下與原版相同，所以不改變排名。
- 只看 chunked 的舊結論（chunk8192≈chunk4096）保留在「預設 MoE config」那張表，作為歷史紀錄。
- 還沒處理、兩臂對稱的人為因素：DeepGEMM 在 M≈2048 的 o_proj 選錯設定（MEASURE「DeepGEMM num_sms 掃描」）。
- mixed-chunk 只試了 2048／4096／8192，沒有試 1024 以下，也沒有搭配 overlap 關閉。

## pd_prio 的 TTFT 尾巴拆解（只用現有 log，沒有新 job）

**問題。** pd_prio 在 A0 輸給 chunked，輸在 TTFT 尾巴。要分開三種可能：排隊、prefill 被 decode 的優先權餓到、prefill 本身就慢。

**方法。** `src/pd/a0_pdprio_ttft.py`，全表在 `results/a0/A0_pdprio_ttft.md`。
- pd_prio（pyhook7 的解耦 pdmux）同一時間**最多只有一個 prefill batch 在跑**，前一個合併回 running batch 之後，才組下一個。
- SGLang 每組一個 prefill batch 就記一行 log，其中 `input throughput` 是 `#new-token ÷ 距上一個 prefill batch 的時間`（`metrics_reporter.report_prefill_stats`）。所以兩次 prefill 啟動的間隔可以算到亞毫秒。
- 前一個 batch 組成時佇列裡還有人（`#queue-req`>0），下一個 batch 就會在它一結束時立刻組成。這時的間隔＝前一個 batch 在負載下的服務時間 S。只取「前一個 batch 只有 1 條序列」的情況，不做每序列平均。
- P0＝pd_prio 自己的 TTFT_solo，也就是沒有 decode 時的 prefill，含幾 ms 的 HTTP。chunk solo＝同 TAG 的 chunk8192 TTFT_solo。
- 每次 prefill `run_batch` 的 CPU 時間取自 pyhook7 的 `ctl.csv`。
- log 依 >3 s 的空檔切段：SGLang 啟動 warmup、bench warmup、solo，接著依序是各 rate 點。每段只取中間 80%。

**30B，tuned MoE（a0ta*／a0tb*，兩輪；預設 config 的 a0a*／a0b* 結論相同）**

| 負載 | rate | P0 pd_prio／chunk solo（ms） | S（1 條序列，ms） | 忙碌率 ρ | TTFT 平均／p99（ms） | 等待＝TTFT−S（ms） |
|--|--:|--|--|--:|--|--:|
| (a) 2048/256 | 13 | 97／42 | 110／109 | 0.87 | 178／359、176／349 | 68／67 |
| (a) | 15 | 同上 | 117／115 | 0.97／0.96 | 236／564、231／543 | 119／117 |
| (b) 512/512 | 13 | 101／21、91／20 | 116／93 | 0.89／0.80 | 242／952、142／201 | 126／49 |
| (b) | 15 | 同上 | 129／99 | 0.95／0.89 | 1323／3630、413／1499 | 1194／314 |

- prefill `run_batch` 的 CPU 時間每次 82～85 ms（a0tb1 是 104 ms），從 rate 6 到 20 都不變，(a) 的 2048 token 與 (b) 的 512 token 也一樣。server log 的 prefill 行都是 `cuda graph: False`。

**觀察。【已證】**
1. **prefill 本身就慢。**
   - pd_prio 的 solo TTFT：(a) 97 ms、(b) 91～101 ms。chunk8192 是 42 ms、20 ms，pd_prio 高 2.3 倍（a）與 4.5～5 倍（b）。
   - 這個時間幾乎不隨輸入長度變（512 對 2048 token 都約 90～100 ms），而每次 prefill 呼叫的 CPU 送出時間就有 82～85 ms。
2. **只有一個 prefill 槽、每個 batch 要 90～140 ms，所以排隊。**
   - (a) 13 req/s 時，prefill 槽有 87% 的時間在忙。等待 67～68 ms，佔 TTFT 平均的 38%。
   - 到 15 req/s 時 ρ 0.96～0.97，等待 117～119 ms。
   - (b) 的序列較短，但每次呼叫的成本一樣，所以 15 req/s 時 ρ 0.89～0.95，佇列失控（等待 0.3～1.2 s）。
3. **跟 decode 一起跑時，S 比 P0 多出來的部分隨負載增加。**
   - (a)：rate 6 時 −7 ms，13 時 +12 ms，17 時 +25 ms。(b)：+2～+15 ms（13 req/s）。
   - 這個增量的量級與 decode 一步的時間（TPOT 16～27 ms）相當。

**推論。**
- **prefill 慢在 CPU 送出。【推論，強】** pdmux 會關掉 chunked prefill 與 prefill CUDA graph（log：`Disable prefill CUDA graph`），所以 prefill 走 eager。48 層 MoE 的 kernel 一個一個從 Python 送出，每次約 80 ms，與 token 數無關。chunk 臂用 breakable prefill graph，GPU 上 2048 token 只要約 40 ms。沒有用 nsys 直接看 GPU 是否在等 CPU。
- **「被 decode 餓到」不是主因。【推論】**
  - pyhook7 的排程 thread 只在每個 decode 步結束後才檢查 prefill 是否完成，所以 S 最多會多算一個 decode 步的合併延遲。
  - 第 3 點那 +10～+25 ms 與一個 decode 步同量級。GPU 端真正被 decode 高優先權擠掉的時間 ≤ S−P0，在 (a) 13 req/s 時 ≤12 ms，佔 TTFT 平均不到 7%。
  - 只用 log 分不開「合併輪詢延遲」與「GPU 被擠」這兩者。
- **TTFT 尾巴怎麼來的。** 以 (a) 13 req/s 的平均為例，pd_prio 比 chunk8192 多約 110 ms（178 對約 64）：
  - prefill 本身較慢約 55 ms（P0 差）。
  - 負載下額外變慢 ≤12 ms。
  - 排隊多約 45 ms（pd_prio 等待 67 ms，chunk 的 TTFT−TTFT_solo 約 22 ms）。
  - 排隊又是「單一 prefill 槽＋每個 batch 很慢」造成的。所以三項裡，根本原因是 prefill 本身慢，排隊是它的後果，餓到只佔小部分。
- **(b) 為什麼過不了 tight。**
  - tight 門檻是 7.5×20.2＝152 ms，pd_prio 光 solo 就用掉 60%～66%，再排一次隊就超過。
  - (b) 還有第四個原因：decode 槽位上限。≥15 req/s 時 running 平均 115～125，`--max-running-requests 128` 有 55%～70% 的時間是滿的（a0tb1 的 decode log）。此時就算有 36～115 個請求在排隊，每個 prefill batch 也只能收 1～2 條。
  - 由 Little's law，running ≈ rate × 512 × TPOT。pd_prio 的 TPOT 16～17 ms，比 chunk8192 的 12.5 ms 高，所以在較低的 rate 就撞到上限。chunk8192 要到 17 req/s 才撞到（39% 的時間）。【已證：running 數；推論：因果】
  - (a) 的拆解不受影響：(a) 在 13～15 req/s 時 running 只有 41～78。
- **8B（a8*）也一樣。** CPU 每次 32～37 ms，S−P0 在高負載時 +25～+44 ms（佔比高於 30B）。8B 的 prefill GPU 時間短，被 decode 擠的比例較大。(a) 的 solo TTFT 與 chunk 相同（47 對 48 ms），(b) 是 44 對 18 ms。
- **這只是診斷，沒有開新的調參 sweep。** 可能的改法（讓 pd_prio 的 prefill 走 graph、允許多個 prefill 在路上、prefill 完成改事件驅動）都還沒有做。

## SLO 嚴格度 vs 誰贏（DistServe 式 SLO Scale；只用現有逐 request 資料，0 SU）

**方法。** `src/pd/a0_sloscale.py`，全表在 `results/a0/A0_sloscale.md`。
- TTFT 與 TPOT 門檻同乘 s（0.25／0.4／0.5／0.75／1.0）。s=1 就是主比較的 tight 門檻（7.5×最強 baseline 的 solo）。
- 每個 s 取 90% 達標的最大 rate，在網格上線性內插。網格最低點就不達標時寫「<最低點」，不外插。
- Sarathi 規則另算：P99 TBT ≤ m·T_iter（m＝2、3、5），而且排隊中位數 <2 s。這是逐點判斷，寫最後一個通過的網格點，不內插。
- 三組資料分開算，各自用自己的最強 baseline solo（候選含 mixed）：
  - 30B tuned MoE（主比較，a0t＋a0tm）。
  - 30B 預設 MoE（a0）：唯一有 chunk512／1024 與 `_noov` 臂的那組。
  - 8B（a8）。

**30B tuned（主比較），goodput req/s，rep1／rep2**

| 臂 | s=0.25 | 0.4 | 0.5 | 0.75 | 1.0 | TBT m=2 | m=3 | m=5 |
|--|--|--|--|--|--|--|--|--|
| (a) chunk8192 | <6 | 6.36／6.36 | 7.92／8.00 | 11.31／11.37 | 13.42／13.46 | <6 | <6 | <6 |
| (a) mixed2048 | <6 | 6.52／6.53 | 9.13／9.15 | 13.08／13.09 | 13.68／13.69 | <6 | <6 | <6 |
| (a) **mixed4096** | <6 | **6.78／6.76** | **9.61／9.57** | **13.46／13.44** | **17.20／17.20** | <6 | <6 | <6 |
| (a) pd_prio | <6 | <6 | <6 | 11.12／11.56 | 13.80／13.95 | <6 | <6 | **6／6** |
| (b) chunk8192 | <6 | 10.33／10.25 | 13.83／13.60 | 15.74／15.66 | 15.78／15.71 | <6 | <6 | <6 |
| (b) mixed2048 | <6 | 11.69／13.08 | 17.28／17.40 | 17.38／17.44 | 17.39／17.47 | <6 | <6 | 10／10 |
| (b) mixed4096 | <6 | 11.97 | 17.38 | 17.40 | 17.43 | <6 | <6 | 10 |
| (b) pd_prio | <6 | <6 | <6 | <6 | <6 | <6 | <6 | 6／10 |

**觀察。【已證，在 A0 的網格範圍內】**
- **30B 在每一個量得到的 s（0.4～1.0），最強的都是 mixed-chunk**：(a) 是 mixed4096，(b) 是 mixed2048／4096／8192。chunked 與 pd_prio 都沒有贏過。
- **pd_prio 唯一贏的地方是 (a) 的 Sarathi TBT m=5**：P99 TBT ≤18 ms 時，它在 6 req/s 通過，其餘臂在 6 就不通過。這是「decode 高優先權保住 TBT」的直接證據。(b) 的 m=5 則是 mixed 較好（10 對 6／10）。
- **s=0.25 與 TBT m=2、3 時，每個臂都在網格最低點（30B 是 6 req/s）以下。** A0 的網格太高，這幾欄的勝負無法判斷。要知道 SLO 很嚴時誰贏，需要 1～5 req/s 的網格。
- **找到的交叉點只有兩個：**
  - 8B (b) s=0.25（TTFT ≤34 ms、TPOT ≤7.5 ms）：不混批次的 chunk2048／4096（約 12.1）**贏過** mixed2048（9.36／<8）。在很嚴的 TPOT 下，把 prefill 併進 decode 步會撐長 TPOT，colocate 混批次因此輸。
  - 30B 預設 MoE (a) s=1：pd_prio 13.58／13.48 與 mixfix2048 13.52 打平；s≤0.75 時 mixed 領先。這組沒有 mixed4096。
- 30B 預設 MoE 的小 chunk 臂（chunk512／1024）在每個 s 都比大 chunk 差，`_noov` 臂也一樣，沒有出現「SLO 嚴時小 chunk 反而贏」的情形。全表見 `results/a0/A0_sloscale.md`。

**推論。**
- 在這兩種負載、這組網格內，「同卡 PD 贏 colocate」的區間只有「TBT 尾巴很嚴」這一種（pd_prio 的 m=5）。goodput 的 TTFT＋TPOT 門檻下，同卡 PD 都沒贏。原因是 prefill 本身慢（見 pd_prio 的拆解），這正是 prefill graph（pd_prio_g）要修的。
- 嚴 SLO 那一端還沒量，結論不能延伸到網格以下。

## (b) 的 `--max-running-requests` 256（job 849013 hgpn001，兩臂同 job 同節點）

依 coordinator 指示，只對 (b) 的最強 baseline mixed4096 與 pd_prio 各加一組 256，rate 網格延伸到 26。門檻同主比較（mixed4096 128 的 solo：TTFT 148 ms、TPOT 26.5 ms）。

| 臂 | max-running | tight 90% | loose 90% | tight 99% | cap m=25 |
|--|--:|--:|--:|--:|--:|
| mixed4096 | 128（848415，hgpn040） | 17.43 | 17.46 | 17.00 | ≥20 |
| mixed4096 | **256** | **23.78** | 23.85 | 23.08 | ≥26 |
| pd_prio | 128（848049，hgpn028） | <6 | <6 | <6 | 15 |
| pd_prio | 256 | <6 | 19.42 | <6 | 23 |

- **mixed4096 從 17.43 升到 23.78（+36%）。** 128 時在 20 req/s 已有 63% 的時間槽位全滿，TTFT 隨之暴增；256 時到 23 req/s 仍 100% 達標，26 req/s 才掉到 61.5%。所以 (b) 先前的 17.43 是被槽位上限截住的。【已證】
- **pd_prio 在 256 下 tight 仍 <6，但 loose 90% 從 <6 升到 19.42。** TTFT 本身的下限（solo 約 100 ms，加上排隊）仍然過不了 148 ms 的 tight 門檻。【已證】
- 128 與 256 的數字來自不同 job、不同節點。從 chunk 臂看，跨節點散布 ≤0.2 req/s，遠小於這裡的差距。
- **待決定：** (b) 的主比較要不要改成 256（SCOREBOARD 沒有規定這個旗標）。目前主表仍是 128。

## pd_prio_g／pd_spread_g：把 prefill CUDA graph 接進 pdmux serving（smoke：job 849018、849056）

**做法（`src/pyhook8/sitecustomize.py`，`VP_PDMUX_PGRAPH=1`；pdm.py 驗證過的三項全部帶上）。**
- pdmux 把每次 prefill 當成 SPLIT_PREFILL，走 `tp_worker.forward_batch_split_prefill` → `forward_split_prefill`，是 eager、逐層送出。
  - 解耦迴圈（pyhook7 ASYNC）本來就是一次送完整個 prefill。這裡把那次呼叫的 ForwardBatch 改標成 EXTEND，`model_runner.forward` 就會走 breakable prefill graph。
  - token 數超過最大錄製檔位（16384）時退回 eager。
- pdmux 會把 prefill graph 的錄製檔位清空（log：`Disable prefill CUDA graph because the capture size is not set`），所以用 `--cuda-graph-bs-prefill` 明列 26 個檔位（128～16384）。
- breakable prefill graph 改用私有的 graph memory pool。
- prefill runner 的 graph input buffer 改用自己的名字，不再與 decode 共用 `num_token_non_padded`。
- prefill graph 在 prefill stream 上錄製：
  - pd_prio_g：stream group 0 的 prefill stream，整卡。
  - pd_spread_g：group 1，也就是 68／64 切分組的 68 SM prefill stream，讓 graph 遵守分區。
  - decode graph 本來就是在各組的 decode stream 上錄。
- decode 本來就用 pdmux 每組各自的 decode attention backend，prefill 用 `model_runner.attn_backend`，兩者不共用。

**smoke：逐 token 對照（temperature 0；warm＝64 個同時送出，solo＝64 個逐一送出；(a) 負載）**

| 對照 | solo 相同 | warm 相同 | solo TTFT 中位數（ms） |
|--|--|--|--|
| pd_prio vs pd_prio_g | **64/64** | 60/64 | 96.5 → **44.7** |
| pd_prio vs pd_prio（重跑） | 64/64 | 62/64 | 96.5／97.4 |
| pd_spread vs pd_spread_g | **64/64** | 59/64 | 96.9 → **56.6** |
| pd_spread vs pd_spread（重跑） | 64/64 | 63/64 | 96.9／99.0 |

- **solo 逐 token 完全相同，而且 prefill 確實走 graph**（log：`cuda graph: True`）。solo TTFT 減半，pd_prio_g 已和 mixed4096 的 42 ms 同一量級。【已證】
- **warm 有 4～5 條不同，原版自己重跑也有 1～2 條不同。** 差異的原因是批次組成不同：graph 版的 prefill 比較快，同時送出的 64 個請求被分成不同的 batch。【已證】
  - pd_spread 與它的重跑：前 12 個 prefill batch 的 (#seq:#token) 完全一樣（1:2151、1:2151、8:16900、8:17442…）。
  - pd_spread_g：分組是 4:8534、8:16900、8:17482…，3:6325。
  - MoE／GEMM 的 kernel 設定依 batch 的 token 數而定，batch 不同，數值就不同。
  - 判定為「非錯誤」並進入全套；這是我的判斷，依據是 solo 逐 token 相同，以及 warm 的差異可以由批次組成解釋。

> [!warning] 2026-11-24 10:00：pd_prio_g、pd_spread_g 的 prefill graph 與 decode graph 共用 SGLang 的 `GraphSharedOutput` logits buffer。並行時 decode 第 0～k 列可能拿到 prefill 的 logit，輸出 token 可能有錯（見 MEASURE「共用狀態損壞的區分」）。下面兩輪這兩臂的延遲與 goodput 數字仍有效，因為 kernel 工作量相同；輸出正確性要等修正版（pyhook8 已改成 prefill 用 eager logits）重新 smoke。

> [!superseded] 被 round I（2026-11-24 10:30～11:55）取代：pd_prio_g、pd_spread_g 的 prefill graph 改用 eager logits，不再共用 decode 的 logits buffer。muxwise_pub 改用 256 版門檻，網格改為兩段式。本節數字保留作稽核軌跡。

## 同卡 PD 之間的比較（job 849099 (a)、849100 (b)、849101＋849147 (c)；每 job 四臂同節點，一卡一臂；tuned MoE；max-running 128）

**臂。**
- mixed4096：最強的 colocate。
- **muxwise_pub**：既有最快同卡 PD 的打平目標。
  - 用 0.5.19 pdmux 原樣（lockstep 迴圈、prefill 走 eager、逐層 split），只加 `VP_PDMUX_FIX` 修 bit-rot，`--sm-group-num 8`。
  - 分區用 MuxWise `slo_config/sharegpt.yml` 的六組 (prefill SM, decode SM)：112/20、104/28、96/36、80/52、64/68、56/76。實測 SM 數與表相同（`VP_PDMUX_SMIDS`）。
  - **門檻換算**：MuxWise 的 decode_bs 門檻是 1、5、10、15、20、25，它的自動切分在 `decode_bs_divisor`＝36 時飽和。我把 36 對應到我們的 `--max-running-requests` 128，第 2～6 個門檻乘以 128/36，得到 1、18、36、53、71、89。
  - 第一個門檻必須留 1：上游 `adjust_stream_groups` 在 decode_bs 小於第一個門檻時不會設定 stream_idx。
  - **max-running 256 版（coordinator 決定，下一個 serving round 起用）**：依同一規則乘以 256/36，門檻是 1、36、71、107、142、178。round H 仍用 128 的那一版（1、18、36、53、71、89）。
- **pd_spread_g**：解耦迴圈＋green ctx 固定 68｜64 spread layout＋prefill graph（P1＋P2＋P4 的固定切分版）。
  - 沒有用 MuxWise 的查表換組：prefill graph 只錄在 68 SM 那組，換到別組就會碰到 graph 陷阱。
- **pd_prio_g**：解耦迴圈＋整卡＋decode 高優先權＋prefill graph（P1＋P2＋P3）。
- 對照：舊的 pd_prio（A0 主比較，不同 job、不同節點）。

**(c) 的設定。**
- in 8192／out 256，context length 9216。
- 每個 rate 點只送 300 個 request，不是 SCOREBOARD 的 1,000，否則 1 req/s 一點就要 1,000 秒。
- muxwise 的 4、5 req/s 兩點，因 849101 撞到 29 分鐘上限，另在 849147 補跑（不同節點，solo 仍用 849101 的；本機把兩點的 JSON 併進 `a0gc1_849101_g1/`）。補上之後 muxwise (c) 的 loose 90% 是 4.13，tight 不變（3.10，交叉點在 3～3.5 之間）。

**goodput（tight 90%，req/s；門檻＝同 job mixed4096 的 solo）**

| 負載 | mixed4096 | muxwise_pub | pd_spread_g | pd_prio_g | 舊 pd_prio（別的 job） |
|--|--:|--:|--:|--:|--:|
| (a) 2048/256 | **17.20** | 11.49 | 10.80 | 13.28 | 13.80／13.95 |
| (b) 512/512 | **17.42** | 6.25 | 13.43 | 15.02 | <6 |
| (c) 8192/256 | 4.11 | 3.10 | 2.81 | **4.25** | （沒跑） |

| 負載 | 指標 | mixed4096 | muxwise_pub | pd_spread_g | pd_prio_g |
|--|--|--:|--:|--:|--:|
| (a) | tight 99% | 17.02 | 8.00 | 6.89 | 8.18 |
| (a) | Sarathi cap m=5（P99 TBT ≤18 ms） | <6 | <6 | 6 | 6 |
| (b) | tight 99% | 16.45 | <6 | 13.04 | 13.22 |
| (c) | tight 99% | 4.01 | 2.68 | 2.52 | 4.03 |
| (c) | Sarathi cap m=5（≤19 ms） | <1 | <1 | 2.5 | 1.5 |
| (c) | P99 TBT @ 2 req/s（ms） | 78.0 | 29.3 | 17.2 | 21.1 |

**觀察。【已證】**
1. **(c) 長 prompt：pd_prio_g 4.25，比最強 colocate mixed4096 的 4.11 高 3%。** 這是同卡 PD 第一次在 goodput 上贏 colocate。
   - 兩臂的交叉點都落在 4 與 5 req/s 之間，網格太粗，所以 3% 的差距在內插誤差之內。
   - TBT 差很多：2 req/s 時 P99 TBT 是 21 對 78 ms。mixed4096 每一步都併進 4,096 token 的 prefill chunk，decode 步因此被撐長。
2. **(b)：prefill graph 讓 pd_prio 從 <6 變成 15.02**，但仍低於 mixed4096 的 17.42（−14%）。
3. **(a)：pd_prio_g 13.28，沒有比舊 pd_prio（13.80／13.95，不同節點）好。** 雖然 solo TTFT 減半（43 對 97 ms），負載下的 prefill 服務時間卻跟著負載上升：
   - 1 條序列的 batch，6 req/s 時 62 ms，13 req/s 時 91 ms，17 req/s 時 118 ms。舊 pd_prio 是 90～122 ms，幾乎不變。
   - 所以 13 req/s 以上兩者的 prefill 時間差不多，忙碌率也差不多（0.86 對 0.87）。
   - 逐點拆解用的是 `a0_pdprio_ttft.py` 的同一套方法。
4. **muxwise_pub 在三種負載都是同卡 PD 裡最差或接近最差**（(b) 只有 6.25）。lockstep 迴圈加上 eager prefill，13 req/s 時 TPOT 22 ms；(b) 15 req/s 時 TTFT p50 達 9 s。
5. **pd_spread_g 在 (a)(c) 輸給 pd_prio_g**，但 P99 TBT 最低（(c) 的 Sarathi m=5 到 2.5 req/s）。固定切分的代價是 prefill 只有 68 SM。

**推論。**
- (a) 去掉 CPU launch 之後，瓶頸換成 GPU 上的爭用：prefill 是低優先權 stream，與高優先權的 decode 共用整張卡；負載越高 decode 越重，prefill 被擠得越多。這與 3. 的服務時間隨負載上升一致，但沒有另外的直接量測。
- 所以下一個瓶頸仍是「單一 prefill 槽」（P5）與 prefill 被 decode 擠的程度。
- 同卡 PD 只有在 prefill 重、需要壓 TBT 的長 prompt 負載贏；短 prompt 仍是 mixed-chunk 勝。

**8B mixed4096（849102 hgpn018）。** (a) 13.21，與 mixed2048 的 13.23 打平，8B 的最強 baseline 仍是 mixed2048。

## `--page-size 256` smoke（job 849147 hgpn？，(a) 負載，同一卡上依序跑 page 1 與 page 256）

| 臂 | warm 相同 | solo 相同 | solo TTFT（ms） | 13 req/s（300 個 request）TPOT p50（ms） |
|--|--|--|--|--|
| mixed4096 vs mixed4096_p256 | **64/64** | **64/64** | 42.1 → 42.3 | 14.37 → 13.96 |
| pd_prio_g vs pd_prio_g_p256 | 61/64 | **64/64** | 42.9 → 43.2 | 15.31 → 15.32 |

- **pdmux 支援 page 256。** server_args 生效值是 `page_size: 256`，prefill 仍走 graph（`cuda graph: True`）。
- solo 都逐 token 相同。pd_prio_g 的 warm 3 條不同，與先前「prefill 速度變了、batch 分組跟著變」是同一類現象。
- 依 coordinator 決定，下一輪（round H）所有臂都套 page 256 與 max-running 256。

> [!superseded] 被 round I（2026-11-24 10:30～11:55）取代：pd_prio_g、pd_spread_g 的 prefill graph 改用 eager logits，不再共用 decode 的 logits buffer。muxwise_pub 改用 256 版門檻，網格改為兩段式。本節數字保留作稽核軌跡。

## 同卡 PD round H：page 256＋max-running 256（job 849161 (a)、849162 (b)、849163＋849228 (c)；每 job 四臂同節點）

coordinator 決定：
- 主表改用 max-running 256，所有臂一律重設。128 的結果保留在上一節。
- 所有臂加 `--page-size 256`。
- pd_spread_g 的 MoE 改用「只換 decode M」的 TMA config（`moecfg_gc6b_dec`）。
- (c) 拆成兩個 job：rate 1～2.5 在 849163（hgpn003），3～5 在 849228（hgpn052），solo 用 849163 的。

**goodput tight 90%（req/s；門檻＝同 job mixed4096_p256 的 solo）**

| 負載 | mixed4096 | muxwise_pub | pd_spread_g | pd_prio_g |
|--|--:|--:|--:|--:|
| (a) 2048/256 | **17.19** | 11.42 | 10.86 | 13.43 |
| (b) 512/512 | **24.30** | 6.31 | 20.39 | 20.41 |
| (c) 8192/256 | 3.64 | 3.56 | 3.57 | **4.32** |

| 負載 | 指標 | mixed4096 | muxwise_pub | pd_spread_g | pd_prio_g |
|--|--|--:|--:|--:|--:|
| (a) | tight 99% | 17.01 | 7.84 | 6.89 | 7.85 |
| (b) | tight 99% | 23.13 | <6 | 20.03 | 20.03 |
| (c) | tight 99% | 3.51 | 3.50 | 2.75 | 3.57 |
| (c) | loose 90% | 3.78 | 3.65 | 3.64 | ≥5 |
| (c) | 4 req/s：TPOT p50／p99（ms） | 21.9／45.8 | 32.4／36.1 | 13.9／14.5 | 19.4／25.7 |
| (c) | 4 req/s：P99 TBT（ms） | 90.6 | 61.4 | 29.4 | 49.3 |

**觀察。【已證】**
1. **(c) 長 prompt：pd_prio_g 4.32，比 mixed4096 的 3.64 高 19%**，loose 90% 是 ≥5 對 3.78。
   - mixed4096 在 4 req/s 時只有 65% 達標，原因是 TPOT p99 45.8 ms，超過 28.3 ms 的門檻。
   - max-running 256 時，(c) 的 mixed4096 從 4.11（128）掉到 3.64：同時在跑的請求變多，每個 decode 步都併進 4,096 token 的 prefill chunk，TPOT 尾巴被撐長。這兩個數字來自不同 job、不同節點。
2. **(b)：max-running 256 讓每臂都上升。** mixed4096 17.42→24.30，pd_prio_g 15.02→20.41，pd_spread_g 13.43→20.39。PD 臂仍比 mixed4096 低 16%。
3. **(a)：與 128／page 1 那輪幾乎相同**（17.19／13.43／10.86／11.42 對 17.20／13.28／10.80／11.49）。page 256 與 max-running 256 對 (a) 沒有影響，因為 (a) 在 17 req/s 時 running 本來就沒撞到 128。
4. **muxwise_pub 在 (a)(b) 都是最差。** (c) 時與 pd_spread_g 打平，約 3.56。

**輸出逐 token 的檢查（serving 層，避免 pdm.py 那種共用狀態損壞漏到 serving）。**

| 對照 | (a) 13 req/s | (b) 15 req/s |
|--|--|--|
| 各臂兩兩相同（mixed4096、muxwise_pub、pd_prio_g 之間） | 984～992 / 1000 | 994～997 / 1000 |
| pd_spread_g vs 其他三臂 | 912～920 / 1000 | 891～893 / 1000 |

- 128 那輪 pd_spread_g 與其他臂是 991～996／1000。這一輪掉到約 90%。
- 這一輪 pd_spread_g 只差在 MoE config：M=64、128 改用 BLOCK_K 64 的 TMA 設定，K 方向的累加順序因此改變。solo（decode bs=1，用不到改過的鍵）與 mixed4096 是 64/64 相同。
- 判斷為數值差異（kernel 設定不同）的可能性高，但**沒有驗證**。

**推論。**
- 同卡 PD（pd_prio_g）贏 colocate 的條件愈來愈清楚：prompt 長、prefill 重，而 colocate 的混批次會把 TPOT 尾巴撐過門檻時。(c) 在 max-running 256 下贏 19%。
- 短 prompt（a）與 decode 重（b）仍輸 14%～22%。在這兩種負載，瓶頸是單一 prefill 槽，以及 prefill 在低優先權 stream 上被 decode 擠（P5 的範圍）。

## 修正後 pyhook8（prefill 用 eager logits）的 smoke（job 849625，單卡依序跑三臂；(a) 負載，page 256，max-running 256）

| 對照 | solo | warm | 13 req/s，300 個 request |
|--|--|--|--|
| pd_prio vs pd_prio_g（修正後） | 64/64 | 60/64 | **292/300** |
| pd_prio vs pd_prio（重跑） | 64/64 | 64/64 | **292/300** |
| pd_prio_g vs pd_prio 重跑 | 64/64 | 60/64 | 293/300 |

- 在負載下，修正後的 pd_prio_g 與 pd_prio 的一致程度，和 pd_prio 自己重跑一樣（292/300）。warm 的 4 條差異是先前已接受的「批次分組不同」。判定通過，進 round I。
- log 確認 prefill 改用 eager logits（`[vp_pgraph] prefill graph: private (eager) logits`）。

## 同卡 PD round I（修正後 pyhook8；page 256；max-running 256；兩段式網格）

**job。**
- 第一段（粗網格，每點 300 個 request，不計分）：
  - 849677 (a) hgpn026。
  - 849678 (b)。
- 第二段（交叉點兩側，每點 1,000 個 request）：
  - (a) 849818，hgpn027。849741 被 Slurm 排到 hgpn141，作廢（見下）。
  - (b) 849742，hgpn026。pd_spread_g 補點在 849851，hgpn001。
- (c) 每點都只有 300 個 request：
  - 849679，hgpn078，rate 1～5。
  - 849789，hgpn027，rate 2～4.75，補在交叉點附近；兩個 job 都有的點，用第二段的值。
- 門檻＝同 job 的 mixed4096 solo。muxwise_pub 用 256 版門檻（1、36、71、107、142、178）。pd_spread_g 用 decode-only TMA MoE config。

**goodput tight 90%（req/s）**

| 負載 | mixed4096 | muxwise_pub | pd_spread_g | pd_prio_g | pd_prio_g ÷ mixed4096 |
|--|--:|--:|--:|--:|--:|
| (a) 2048/256 | **15.77** | 10.14 | 12.33 | 12.86 | 0.82 |
| (b) 512/512 | **25.27** | 6.50 | 18～19（見下） | 21.05 | 0.83 |
| (c) 8192/256 | 4.06 | 2.82 | 3.56 | **4.33** | **1.07** |

**觀察。【已證】**
1. **(c) pd_prio_g 仍贏 mixed4096，但幅度從 round H 的 +19% 縮成 +7%（4.33 對 4.06）。**
   - 每點只有 300 個 request，而且不單調：pd_prio_g 在 4.5 req/s 是 70%，4.75 反而回到 99%。
   - mixed4096 在 4 req/s 時 100% 達標，round H 只有 65%，兩輪不同節點。
   - 所以 (c) 的勝負幅度在雜訊範圍內，只能說「打平到小勝」。
2. **(a)(b) 的 PD 臂仍是 mixed4096 的 0.82～0.83 倍**，與 round H 的比例（0.78、0.84）相近。
3. **跨節點的絕對值差很多。**
   - (a) mixed4096：round H 在 hgpn001 是 17.19，round I 在 hgpn027 是 15.77。
   - 849741 被排到 hgpn141：busy 時 SM clock 中位數 1,725 MHz，hgpn001 是 1,920，持續撞功耗上限（reason 0x4）。mixed4096 在 16 req/s 就只剩 72.8%，交叉點落在第二段的點以下，整個 job 作廢（目錄改名 `slow_a0ia1_849741_*`）。之後投遞排除 hgpn101～177。
   - 健康檢查的閒置 GEMM 測不出這種「滿載才降頻」的節點。
4. **pd_spread_g (b)**：849742（hgpn026）在 19 req/s 只有 70.7%。補點 849851（hgpn001，單卡另一個 job）在 15～18 req/s 都 ≥99.6%。所以交叉點在 18～19 之間，兩點來自不同節點，沒有內插。
5. **muxwise_pub (b) 的達標率不單調**：5→8 req/s 是 95.9%、92.7%、87.2%、89.9%。交叉點約 6.5。
6. **第一段粗網格（300 個 request）在 (b) 不能用來定位。** 每臂在 32 req/s 都還 ≥92% 達標，因為 300 個 request 在 32 req/s 只送 9 秒，系統還沒到穩態（每個 request 要跑 512 個 token）。(b) 第二段的點因此改用 round H 的交叉點來放。這一點已記在「限制」。

**推論。**
- 修正共用 logits buffer 之後，PD 臂的延遲與 goodput 與 round H 同量級。這符合「修正只改正確性、不改工作量」。
- 同卡 PD 只有在長 prompt 負載 (c) 打平到小勝；短 prompt 仍輸約 17%。

## (c) 確認輪：同卡 PD 贏 colocate 的證據（job 849989、849993，**同一台 hgpn001**，每點 1,000 個 request）

- 臂：mixed4096、pd_prio_g（849989），以及 mixed2048、mixed1024（849993，coordinator 要求補 chunk 大小，用 -w 指定同一台節點）。
- rate 3.5、4、4.5。page 256，max-running 256。
- 門檻＝mixed4096 的 solo（TTFT_solo 174.8 ms、TPOT_solo 3.77 ms → tight 1,311 ms／28.2 ms）。

| 臂 | 3.5 req/s 達標 | 4 req/s | 4.5 req/s | goodput tight 90% | tight 99% | loose 90% |
|--|--:|--:|--:|--:|--:|--:|
| **pd_prio_g** | 100.0% | 95.8% | 77.4% | **4.16** | 3.62 | 4.25 |
| mixed4096 | 97.3% | 88.2% | 57.6% | 3.90 | <3.5 | 4.19 |
| mixed2048 | 86.5% | 73.0% | 16.3% | <3.5 | <3.5 | 4.04 |
| mixed1024 | 93.1% | 75.0% | 8.4% | 3.59 | <3.5 | 3.94 |

**觀察。【已證，同節點、每點 1,000 個 request】**
- **pd_prio_g 比最強 colocate（mixed4096）高 6.7%（4.16 對 3.90）**，而且三個 rate 點的達標率都比較高（100／95.8／77.4 對 97.3／88.2／57.6）。
- **較小的 chunk 沒有讓 colocate 變強。** mixed2048、mixed1024 都比 mixed4096 差：chunk 小，TTFT 要多走幾步；TPOT p99 也沒有比較好（4 req/s 時是 44.6、29.3 對 35.1 ms）。
- 4 req/s 時 P99 TBT：pd_prio_g 44.5 ms，mixed 系列 56～86 ms。
- 與 round H（+19%）、round I（+7%，每點 300 個）方向一致，這一輪的量級是 +7%。

**推論。** 在長 prompt（8192 in／256 out）、TPOT 尾巴吃緊時，解耦的 pd_prio_g（prefill 走 graph，decode 高優先權）贏過 colocate 的所有 chunk 大小，約 +7%。這是目前唯一的贏面。

## 同卡 PD round J：v3 decode attention、decode 40 SM（job 850466／850570／850571 (a)、850382／850383 (b)、850464／850465 (c)；同一個負載的 v3 臂與關 v3 對照臂同節點）

**每一臂回答的問題。**
- mixed4096_v3 vs mixed4096：v3 對 colocate 貢獻多少。colocate 只有純 decode 步會換 kernel。
- pd_prio_g_v3 vs pd_prio_g：v3 對同卡 PD 貢獻多少。
- pd_spread40_v3：decode 只留 40 SM、prefill 92 SM（prefill graph 錄在 92 SM 那組），是「decode 只留需要的 SM」主線的第一個 serving 數字。
- pd_spread_g_v3：沿用 68｜64，當作分區大小的對照。

**設定。**
- page 256，max-running 256，tuned MoE（pd_spread_g 用 decode-only TMA config）。
- (a)：兩段式網格。第一段 850466，每點 300 個 request；第二段 850570＋850571，每點 1,000 個。
- (b)：第二段的 rate 依 round I 的交叉點放，每點 1,000 個。
- (c)：交叉點附近 3～4 點，每點 1,000 個。
- 節點：(a) hgpn021，(b) hgpn003，(c) hgpn078，都排除 1xx 段。
- 門檻＝同 job 的最強 colocate solo。

**goodput tight 90%（req/s）**

| 負載 | mixed4096 | mixed4096_v3 | pd_prio_g | pd_prio_g_v3 | pd_spread40_v3 | pd_spread_g_v3 |
|--|--:|--:|--:|--:|--:|--:|
| (a) 2048/256 | **15.89** | 15.53 | 12.67 | 13.74 | 13.36 | 11.11 |
| (b) 512/512 | 25.24 | **25.33** | 21.39 | 21.46 | 18.53 | ≥21 |
| (c) 8192/256 | 3.88 | 3.91 | **4.16** | 4.10 | 4.06 | 3.31 |

**觀察。【已證，同節點】**
1. **v3 只幫到同卡 PD 的 (a)：pd_prio_g 從 12.67 升到 13.74（+8%）。**
   - colocate 在 (a)(b)(c) 都在雜訊內（−2%～+0.4%），因為 mixed-chunk 的步大多是混批次，走 `forward_extend`，不會用到 v3。
   - pd_prio_g 在 (b)(c) 也在雜訊內。
2. **pd_spread40_v3 是分區版裡最好的。** (a) 13.36（68｜64 版是 11.11），(c) 4.06（3.31）。(b) 是 18.53，低於 68｜64 版的 ≥21。
   - decode 只有 40 SM 時，TPOT 隨負載上升得較快：(a) 15 req/s 時 p50 25.3 ms，pd_prio_g_v3 是 19.7 ms。
   - 但 prefill 有 92 SM，所以 TTFT 較低：p50 150 對 167 ms。
3. **(c) 同卡 PD 再次贏最強 colocate**：pd_prio_g 4.16、pd_prio_g_v3 4.10、pd_spread40_v3 4.06，對 mixed4096_v3 的 3.91，高 4%～6%。
   - 這是第三個獨立節點得到同方向的結果。前兩次：(c) 確認輪 hgpn001 +6.7%；round I hgpn078 +7%，每點 300 個。
4. **(a)(b) colocate 仍贏**：PD 最好的臂是 mixed4096 的 0.86 倍（(a)）與 0.85 倍（(b)）。

## 嚴格 SLO 的低 rate 網格：誰贏、交叉點在哪（job 850518 hgpn003；(a)(b) 各兩臂同 job；每點 300 個 request，rate 1～6）

**回答的問題。** SLO-scale 掃描在 s≤0.4 與 TBT m=2／3 時，每一臂都落在網格（6 req/s）以下，判不出勝負。這裡補 1～6 req/s，只比 mixed4096_v3 與 pd_prio_g_v3。全表用 `src/pd/a0_sloscale.py results/a0 a0jl` 產生。

| 負載 | 指標 | mixed4096_v3 | pd_prio_g_v3 | 誰贏 |
|--|--|--:|--:|--|
| (a) | s=0.25（TTFT ≤79 ms、TPOT ≤6.7 ms） | **2.85** | 1.43 | colocate |
| (a) | s=0.4～1.0 | ≥6 | ≥6 | 6 以下分不出 |
| (a) | TBT m=2（≤7.2 ms） | 1 | <1 | colocate（都在網格底） |
| (a) | TBT m=3（≤10.8 ms） | 1 | 1 | 平手 |
| (a) | **TBT m=5（≤18.0 ms）** | 1 | **≥6** | **同卡 PD** |
| (b) | s=0.25（TTFT ≤37 ms、TPOT ≤6.6 ms） | **3.09** | 1.07 | colocate |
| (b) | TBT m=3（≤10.6 ms） | **2** | 1 | colocate |
| (b) | TBT m=5（≤17.7 ms） | ≥6 | ≥6 | 6 以下分不出 |

逐點的 TPOT（p50，ms）：

| rate | (a) mixed4096_v3 | (a) pd_prio_g_v3 | (b) mixed4096_v3 | (b) pd_prio_g_v3 |
|--:|--:|--:|--:|--:|
| solo | 3.59 | 4.49 | 3.52 | 4.42 |
| 1 | 4.08 | 5.19 | 4.36 | 5.51 |
| 3 | 5.75 | 6.82 | 5.79 | 7.10 |
| 6 | 7.86 | 9.29 | 7.14 | 8.93 |

(a) 的 P99 TBT：mixed4096_v3 在 2～6 req/s 是 25～31 ms，pd_prio_g_v3 是 12～17 ms。

**觀察。【已證】**
- **嚴格的 TTFT＋TPOT（s=0.25）時，colocate 贏，交叉點在 6 req/s 以下**：(a) 2.85 對 1.43，(b) 3.09 對 1.07。
  - 原因是 pd_prio_g 的 TPOT 底線就比較高：solo 4.45 對 3.55 ms，多 25%。每一個 rate 都多約 1 ms。
- **嚴格的 TBT 尾巴（m=5）時，(a) 同卡 PD 贏**：pd_prio_g_v3 到 6 req/s 都通過，mixed4096_v3 在 2 req/s 就不過。
  - colocate 每步混進 4,096 token 的 prefill chunk，P99 TBT 是 25～31 ms。
- 所以「同卡 PD 理論上該贏的區域」只有 **TBT 尾巴嚴格** 這一種成立；TPOT 平均嚴格時反而輸。

**推論。** pd_prio_g 的 TPOT 底線高，最可能的原因是 pdmux 必須 `--disable-overlap-schedule`：沒有 CPU／GPU overlap，每個 decode 步都多出排程的 CPU 時間；colocate 的 mixed4096 有開 overlap。沒有直接量，下一步可以用 nsys 看 decode 步之間的空檔。

## P5（多個 prefill 同時在途）smoke：失敗，停下（job 849763 hgpn005）

- **實作**：`src/pyhook8` 複製成 `src/pyhook9`，加 `VP_PDMUX_INFLIGHT=N`。
  - 最多 N 個 prefill batch 同時在途，全部送到同一條 prefill stream，依序跑在 GPU 上。
  - CPU 送出用 lock 串起來，合併依先進先出。只在沒有東西在途時才換 stream group。
  - N=1 時與 pyhook8 行為相同。
- **結果**：

| 對照 | solo | warm | 13／15 req/s（a）、4 req/s（c） |
|--|--|--|--|
| pd_prio_g vs pd_prio_g2（N=2） | 64/64、32/32 | 58/64、59/64 | **pd_prio_g2 崩潰**：`illegal memory access`，(a)(c) 兩張卡都是 |

- 依規則停下，沒有進下一輪。
- 推論：第二個 prefill batch 是在第一個還沒合併前就組好的。可能與 req_to_token／KV 配置、ForwardBatch 的建立，或 prefill graph runner 的靜態 buffer 有交互。還沒查。
- 後續（MEASURE「P5 的 IMA」）：短輸出、低 rate，以及加 `CUDA_LAUNCH_BLOCKING` 時都不會出錯。讀碼找到一個競爭（merge 後 running-batch tensor 排在下一個 prefill 後面），修了之後在 (a) 13 req/s 仍然 IMA，停下。

## 同卡 PD round K：pd_prio_g 加 decode 端 overlap、pdspread40 的 v6 對 v3（job 850772／850879 (a)、850773／850879 (b)、850770／850880 (c)、850842 低 rate；DG 表兩邊都開）

**pd_prio_go_v3**：pd_prio_g_v3 加上 decode 端 SGLang overlap schedule（`VP_PDMUX_OVERLAP=1`）。同 job、同節點與 mixed4096_v3 對比，嚴格門檻、goodput tight 90%，單位 req/s：

| 負載 | mixed4096_v3 | pd_prio_go_v3 | 差 |
|--|--:|--:|--:|
| (a) 2048/256（hgpn013） | **16.06** | <13 | 約 −20% 以上 |
| (b) 512/512（hgpn011） | **25.33** | 23.25 | −8.2% |
| (c) 8192/256（hgpn003） | 4.01 | **4.12** | +2.7% |

- solo TPOT 已經和 mixed 相同（smoke：3.63 對 3.60 ms）。在負載下 TPOT p50 也與 mixed 相近或略低，例如 (b) 22 req/s 是 15.0 對 15.3 ms。【已證】
- 輸掉的原因已經不是 TPOT，而是 TTFT：
  - (a) 13 req/s 的 TTFT p50 是 176 對 79 ms，(b) 22 req/s 是 97 對 51 ms。
  - 推論：prefill 在低優先權 stream 上，要和 decode 搶整卡，又只在兩次 decode 送出之間合併。這一點未證。
- (c) 長 prompt 的 P99 TBT 是 40 對 82 ms，PD 臂的優勢還在。
- 嚴格 SLO 的低 rate 網格（1～6 req/s，(a)(b) 兩臂同 job）：兩臂在每一點都 100% 達標。
  - TPOT p50 兩臂差 0.1 ms 以內。
  - P99 TBT：pd_prio_go 是 8～14 ms，mixed 是 7～31 ms（rate 2 起 mixed 有 chunk 停頓）。
  - 以 tight 90% 來說，這個範圍分不出勝負。

**pdspread40：v6（`VP_DEC_ATTN=auto`）對 v3，同 job、同節點（850879 hgpn003、850880 hgpn004）**

| 負載 | v3 | auto（40 SM 走 v6） |
|--|--:|--:|
| (a) goodput tight 90% | 14.21 | 14.88（+4.7%） |
| (a) 13 req/s TPOT p50 | 18.9 ms | 17.9 ms（−5%） |
| (a) 15 req/s TPOT p50 | 25.8 ms | 23.0 ms（−11%） |
| (b) goodput tight 90% | 18.42 | 18.48（持平） |
| (c) goodput tight 90% | 4.13 | 4.16（持平） |

- 先前 smoke 的「r13 TPOT 24.7→19.7 ms（−20%）」沒有被複現。
  - 同節點對照下，(a) 13 req/s 只有 −5%，到 15 req/s 才到 −11%。
  - (b)(c) 沒有差別。
- 推論：先前的 −20% 是跨節點、跨 job 的差。未證。
- 850772／850773／850770 裡的 auto 臂作廢。jsrv3 沒有設 `VP_V6_LIB`，40 SM 實際走的是 FA3（見 MEASURE.md）。上表只用重跑的 850879／850880。

## 同節點總比較：chunk8192／mixed4096／muxwise_pub／pd_prio_go（job 851984 第一段、852071 第二段、852238 補點；全部在 hgpn002）

**設定。**
- 四臂都用 page 256、max-running 256、tuned MoE、v3 decode attention、DG 表開，同 job 同節點，一卡一臂，依序跑 (a)(b)(c)。
  - muxwise_pub 開 v3 相容：v3 kernel 在它的 8 組綠色分區上都有被呼叫。
- 兩段式網格：
  - 第一段：chunk8192 與 muxwise 每點 300 個 request，只定位，不計分。mixed4096 與 pd_prio_go 的交叉點沿用 851817／round K。
  - 第二段：每臂在自己的交叉點兩側取點，每點 1,000 個 request。
- 補點（852238，同台 hgpn002）：
  - chunk8192 (b) 18～24：第一段的 300 request 在 (b) 高 rate 沒有到穩態，把交叉點放得太高，第二段最低點 26 已經 < 90%。
  - pd_prio_go (a) 10～11、mixed4096 (c) 2.5～3：補 tight 99% 的交叉點。
- 門檻：同 job candidate solo 的最小值（SCOREBOARD tight，k＝7.5）。

**goodput（req/s）與 good tok/s（tight 90%）**

| 負載 | 指標 | chunk8192 | mixed4096 | muxwise_pub | pd_prio_go |
|--|--|--:|--:|--:|--:|
| (a) 2048/256 | tight 90% | 14.16 | **15.53** | 10.33 | 12.82 |
| | tight 99% | 13.24 | **15.05** | 8.40 | 10.36 |
| | good tok/s | 3,223 | **3,556** | 2,273 | 2,973 |
| (b) 512/512 | tight 90% | 22.52 | **26.13** | 6.97 | 21.72 |
| | tight 99% | 22.05 | **24.26** | < 5 | < 20 |
| | good tok/s | 9,007 | **10,255** | 3,070 | 9,281 |
| (c) 8192/256 | tight 90% | 3.38 | 4.01 | 2.73 | **4.10** |
| | tight 99% | 3.04 | 3～3.5 | 2.51 | **3.58** |
| | good tok/s | 769 | 948 | 628 | **957** |

**成績 %（正值＝較好；tight 90% goodput／good tok/s）**

| 負載 | 臂 | 相對 chunk8192 | 相對 mixed4096 |
|--|--|--|--|
| (a) | mixed4096 | +9.7%／+10.3% | — |
| | muxwise_pub | −27.0%／−29.5% | −33.5%／−36.1% |
| | pd_prio_go | −9.5%／−7.8% | −17.5%／−16.4% |
| (b) | mixed4096 | +16.0%／+13.9% | — |
| | muxwise_pub | −69.0%／−65.9% | −73.3%／−70.1% |
| | pd_prio_go | −3.6%／+3.0% | −16.9%／−9.5% |
| (c) | mixed4096 | +18.6%／+23.3% | — |
| | muxwise_pub | −19.2%／−18.3% | −31.9%／−33.8% |
| | pd_prio_go | **+21.3%／+24.4%** | **+2.2%／+0.9%** |

**觀察。【已證】**
- 最強 colocate 是 mixed4096，三個負載都比 SGLang 預設的 chunk8192 好 10～19%。
  - 只拿 chunk8192 當 baseline 會高估 PD：pd_prio_go 相對 chunk8192 在 (b) 已接近打平（good tok/s ＋3.0%），(c) ＋21%。
  - 相對 mixed4096，(a)(b) 仍輸 17%，(c) ＋2%（雜訊級）。
- muxwise_pub（既有同卡 PD 的公開版）在三個負載都是最差，(b) 只有 mixed 的 27%。
- pd_prio_go (a) 的 12.82，與 851817（hgpn004）的 14.00 不同節點，差 8%；相對 mixed 的比例相近（−17.5% 對 −18.4%）。

## TTFT–P99 TBT 的 Pareto 前緣（固定 rate，每點 1,000 個 request；`src/pd/pareto.py`）

**job。**
- colocate 一側 852072（hgpn011）：mixed 1024／2048／4096／8192、chunk8192。
- PD 一側 852074（同台 hgpn011）的讓出與暫停臂作廢（見 MEASURE「錯誤更正」）。
- 改在閒置的 hgpn027 重跑兩個 job（852615、852616，各 4 GPU、≤ 30 分鐘）：
  - PD 側：pd_prio_go，k＝∞／4／2／1，以及 prefill 在途時 decode 完全暫停。
  - colocate 參照：mixed2048、mixed4096、chunk8192。
- 下表與圖都只用 hgpn027 的資料。hgpn011 的 mixed1024／8192 只列為旁證。
- 圖：`results/a0/pareto_a.png`、`results/a0/pareto_c.png`。
- 達標率門檻：7.5 × 同 job mixed4096 solo。

**(a) 13 req/s（hgpn027）**

| 側 | 設定 | TTFT p50 | TTFT p90 | P99 TBT | TPOT p50 | tight 達標率 |
|--|--|--:|--:|--:|--:|--:|
| colocate | mixed2048 | 97 | 143 | 37.4 | 17.1 | 100.0% |
| colocate | mixed4096 | 78 | 123 | 55.5 | 16.7 | 100.0% |
| colocate | chunk8192 | 64 | 101 | 96.2 | 19.5 | 100.0% |
| PD | k＝∞ | 157 | 319 | 27.4 | 14.5 | 89.8% |
| PD | k＝4 | 135 | 250 | 37.6 | 14.8 | 96.8% |
| PD | k＝2 | 109 | 204 | 42.5 | 15.8 | 99.2% |
| PD | k＝1 | 92 | 170 | 46.8 | 17.2 | 100.0% |
| PD | 完全暫停 | 65 | 114 | 71.2 | 19.4 | 100.0% |

**(c) 4 req/s（hgpn027）**

| 側 | 設定 | TTFT p50 | TTFT p90 | P99 TBT | TPOT p50 | tight 達標率 |
|--|--|--:|--:|--:|--:|--:|
| colocate | mixed2048 | 332 | 737 | 66.5 | 21.8 | 73.7% |
| colocate | mixed4096 | 278 | 524 | 90.8 | 21.9 | 73.7% |
| colocate | chunk8192 | 199 | 424 | 309.7 | 23.2 | 64.1% |
| PD | k＝∞ | 472 | 922 | 49.6 | 16.5 | **91.6%** |
| PD | k＝4 | 395 | 768 | 66.5 | 18.3 | 89.3% |
| PD | k＝2 | 348 | 658 | 78.5 | 19.0 | 86.5% |
| PD | k＝1 | 298 | 568 | 89.5 | 21.2 | 78.3% |
| PD | 完全暫停 | 215 | 440 | 264.5 | 24.4 | 60.2% |

**觀察。【已證】**
- 兩側的前緣交錯，不是一邊全面支配另一邊。
  - **低 TBT 端**：PD 有 colocate 到不了的點。(a) k＝∞ 的 P99 TBT 27 ms，colocate 最低是 37 ms（mixed2048；hgpn011 的 mixed1024 是 30 ms）。(c) k＝∞ 是 50 ms，colocate 最低是 66 ms（hgpn011 的 mixed1024 是 54 ms）。
  - **中段**：同 TBT 下 colocate 的 TTFT 較低或相同。
    - (a) TBT ≈ 37～38 ms：mixed2048 97 ms 對 PD k＝4 135 ms。
    - (a) TBT ≈ 47 ms：PD k＝1 92 ms，colocate 內插約 88 ms。
    - (c) TBT 66.5 ms：mixed2048 332 對 PD k＝4 395。
  - **高 TBT 端**：PD 的「完全暫停」在 (a) 是 65 ms／71 ms，比 colocate 在同 TBT 的內插（約 73 ms）略好；在 (c) 和 chunk8192 相近（215／265 對 199／310）。
- **達標率（tight 門檻）**：
  - (a) 13 req/s：mixed 已經 100%。PD 讓出越多越高，k＝∞ 89.8% → k＝1 與暫停 100%，追平但沒有超過。
  - (c) 4 req/s：PD k＝∞ 91.6% 最高，比 mixed4096 的 73.7% 高 18 個百分點；讓出越多，TPOT 越接近門檻、達標率越低（暫停 60.2%）。
  - 所以把 TPOT 推近門檻不會讓 PD 超過 mixed。PD 的優勢在 (c) 這種 TPOT 先破的負載，不讓出最好。


## Speculative decoding：真實文本同節點比較（第一段 853946／853947／853961，第二段 853997／853998／854010，補點 854092；全部第二段與補點在 hgpn008）

**設定。**
- 真實文本 (a)(b)(c)（SCOREBOARD v2 草案），page 256、max-running 256、tuned MoE、v3、DG 表。
- PD 臂開 bucket 加密；EAGLE3 用 fa3、3 步、topk 1。
- 門檻：同 job 不開 spec 的 mixed4096 solo（`A0_NOKNOB=1`：spec／旋鈕臂不當門檻候選）。
- 第二段每點 1,000 個 request。合併第二段與補點的方式：用 symlink 把同一臂的點放在同一目錄，交給 `a0_report.py`。

> [!warning] 2026-11-25 發現：**ngram 臂在第二段的成績被高估，作廢待重跑**（見下方「ngram 語料跨 rate 洩漏」）。mixed4096、pd_prio_go、mixed4096＋EAGLE3 三臂不受影響。

| 負載 | 臂 | tight 90% | tight 99% | good tok/s | 相對 mixed4096（tight 90%／good tok/s） |
|--|--|--:|--:|--:|--|
| (a) | mixed4096 | 16.17 | 16.02 | 3,538 | — |
| (a) | chunk4096+ngram | 17.00 | < 16 | 3,902 | +5.1%／+10.3% |
| (a) | pd_prio_go | 12.61 | 9.88 | 2,911 | -22.0%／-17.7% |
| (a) | pd_prio_go+ngram | 12.62 | 9.78 | 2,957 | -22.0%／-16.4% |
| (a) | mixed4096+EAGLE3 | 19.43 | 17.11 | 4,301 | +20.2%／+21.6% |
| (b) | mixed4096 | 26.20 | 22.20 | 10,121 | — |
| (b) | chunk4096+ngram | 18.73 | < 18 | 7,767 | -28.5%／-23.3% |
| (b) | pd_prio_go | 20.84 | 17.07 | 8,643 | -20.5%／-14.6% |
| (b) | pd_prio_go+ngram | 26.82 | < 16 | 11,335 | +2.4%／+12.0% |
| (b) | mixed4096+EAGLE3 | 29.72 | 29.07 | 12,061 | +13.4%／+19.2% |
| (c) | mixed4096 | 3.22 | 3.02 | 745 | — |
| (c) | chunk4096+ngram | 4.21 | 3.90 | 1,000 | +30.7%／+34.2% |
| (c) | pd_prio_go | 3.56 | < 3 | 848 | +10.6%／+13.8% |
| (c) | pd_prio_go+ngram | 3.65 | 3.11 | 869 | +13.4%／+16.6% |
| (c) | mixed4096+EAGLE3 | 4.02 | 3.56 | 963 | +24.8%／+29.3% |

**各臂在交叉點附近的延遲（第二段）**

| 負載／rate | 臂 | TTFT p50／p99 | TPOT p50／p99 | P99 TBT | tight 達標率 |
|--|--|--|--|--:|--:|
| (a) 16 | mixed4096 | 85／193 | 20.7／24.3 | 56.9 | 100% |
| (a) 16 | mixed4096＋EAGLE3 | 88／198 | 10.1／17.7 | 56.8 | 100% |
| (b) 24 | mixed4096 | 57／714 | 18.3／19.8 | 34.6 | 90.1% |
| (b) 24 | pd_prio_go | 119／676 | 18.2／19.5 | 27.9 | 66.2% |
| (c) 3.5 | mixed4096 | 249／746 | 24.0／36.2 | 85.2 | 77.9% |
| (c) 3.5 | pd_prio_go | 443／1333 | 18.3／29.1 | 41.3 | 94.6% |
| (c) 3.5 | mixed4096＋EAGLE3 | 243／723 | 9.5／24.4 | 83.9 | 100% |

**接受長度（decode log 平均；bs 1／bs ≥ 4）**
- EAGLE3（上限 4）：(a) 2.52／2.61、(b) 2.48／2.38、**(c) 2.28／2.34**。
  - (c) 的 8192 token context 超出 drafter 訓練的 2048 位置範圍，接受長度比 (a) 低約 10%。照指示照跑，這個限制要一併標註。
- ngram 臂的數字見下節，第二段的值被高估。

**觀察（只列不受洩漏影響的三臂）【已證】**
- **mixed4096＋EAGLE3**（colocate，和 mixed-chunk 並用）：三個負載都是最強，相對 mixed4096 分別 +20.2%、+13.4%、+24.8%（good tok/s +22%、+19%、+29%）。tight 99% 也最高。
- **pd_prio_go（不開 spec）** 相對 mixed4096：(a) −22%、(b) −20.5%、(c) +10.6%。和 random-ids 時的方向相同。
- EAGLE3 在 colocate 上不需要放棄 mixed-chunk，所以「只有 PD 能同時用 prefill graph 和 spec」這個結構性優勢對 EAGLE3 不存在（呼應讀碼結果）。

### ngram 語料跨 rate 洩漏（2026-11-25 晚發現，step 4 的掃描揭露）

- **現象**：草稿長度掃描（854114）只在單一 rate 上跑，server 剛啟動、只跑過 warm 與 solo。
  - pd_prio_go＋ngram（8 token）在 (b) 26 req/s：達標率 49.3%、TPOT p50 11.2 ms、接受長度 2.85。
  - 第二段同一臂同一 rate：93.5%、4.1 ms、接受長度 3.6～4.2。
- **原因（推論，有強證據）**：
  - 第二段在同一個 server 上依序跑 16→28 req/s，每個 rate 都從同一份 1,200 個 prompt 的檔案抽樣，所以後面的 rate 會重複遇到前面跑過的 prompt。
  - ngram 語料在 server 生命週期內持續累積前面各 rate 的輸出。greedy 下同一個 prompt 會產生同樣的輸出，ngram 幾乎可以整段照抄，接受長度與 TPOT 因此被嚴重高估。
  - chunk4096＋ngram 也有同樣的洩漏，但比較輕：(a) 的接受長度 2.87 對掃描時的 2.49，(c) 3.11 對 2.71。
  - EAGLE3（drafter 沒有跨 request 記憶）和不開 spec 的臂不受影響。
- **step 2 的「互不重疊 prompt 沒有高估」結論要限定**：那個檢查只比了同一個 server 的 solo→8 req/s 兩段，不涵蓋跨多個 rate 的累積。
- **處置**：
  - ngram 兩臂第二段的 goodput 作廢，包括 PD＋ngram 在 (b) 的「＋2.4%」與 chunk＋ngram 的值。
  - 重跑要讓每個 rate 點用不重疊的 prompt 子集，例如每個負載產生 6,000 個 prompt、每個 rate 用自己的一段；或每個 rate 重啟 server。

**草稿長度掃描（854114，單一 rate、server 新啟動，不受洩漏影響；hgpn008）**

| 負載／rate | 臂 | 草稿 4 | 草稿 8 | 草稿 12 |
|--|--|--|--|--|
| (a) 17 | chunk4096＋ngram：達標率／TPOT p50／P99 TBT／接受長度 | 76.6%／23.8／143／1.98 | **85.2%**／20.3／145／2.49 | 27.7%／33.7／234／2.58 |
| (b) 26 | pd_prio_go＋ngram：同上 | **77.7%**／10.4／41／2.44 | 49.3%／11.2／57／2.85 | 16.5%／15.9／81／2.94 |
| (c) 4.5 | chunk4096＋ngram：同上 | 79.3%／19.2／279／2.20 | **85.5%**／16.3／274／2.71 | 80.5%／17.9／287／2.85 |

- 草稿 8 在 (a)(c) 最好，(b) 是草稿 4 最好。草稿 12 雖然接受長度最長，但每步 verify 的成本太高，三個負載都最差。【已證】
- 以這些新啟動 server 的點來看，(b) 26 req/s 時 PD＋ngram（草稿 4）的 77.7% 低於 mixed4096 在 24 req/s 的 90.1%。PD＋ngram 是否勝過 mixed，要等不洩漏的重跑。

## PD＋EAGLE3 四臂同節點比較（真實文本；job 855349 第一段、855448／855449 第二段，hgpn075）

**設定。**
- 真實文本 (a)(b)(c)。**每個 rate 點用不重疊的 prompt 段**：`x3/x3_pool_{wl}_k{0..7}.json`，每段 1,000 個，server 的每個階段依序用 k0、k1、…，所以同一個 server 不會重複遇到同一個 prompt。
- page 256、max-running 256、tuned MoE、v3、DG 表；PD 臂開 bucket 加密；EAGLE3 用 fa3、3 步、topk 1。
- 門檻：同 job 不開 spec 的 mixed4096 solo（`A0_NOKNOB=1`）。
- 兩段式網格：
  - mixed4096、mixed4096＋EAGLE3、pd_prio_go 的交叉點沿用先前同文本的第二段。
  - pd_prio_go＋EAGLE3 另跑第一段（855349，300 個 request）。
  - 第二段每點 1,000 個 request。
- **pd_prio_go＋EAGLE3 是保守下界**：沒有每步 synchronize 的版本在 8 req/s 會出現 illegal memory access（MEASURE，855276、855312），所以用每個 decode 步都 synchronize 的版本（pyhook33＋`VP_SPEC_SYNC=1`）。這個 sync 讓 solo TPOT 從 1.95～1.96 ms 變成 2.34 ms，所以 PD＋EAGLE3 的數字偏低。

| 負載 | 臂 | tight 90% | tight 99% | good tok/s | 相對 mixed4096＋EAGLE3（tight 90%／good tok/s） |
|--|--|--:|--:|--:|--|
| (a) | mixed4096+EAGLE3 | 18.27 | 17.62 | 4,202 | — |
| (a) | pd_prio_go+EAGLE3（每步 sync，下界） | 17.56 | < 16 | 4,038 | -3.9%／-3.9% |
| (a) | mixed4096 | 15.41 | 15.04 | 3,512 | -15.7%／-16.4% |
| (a) | pd_prio_go | 12.72 | < 11 | 2,932 | -30.4%／-30.2% |
| (b) | mixed4096+EAGLE3 | 28.86 | 28.05 | 11,738 | — |
| (b) | pd_prio_go+EAGLE3（每步 sync，下界） | 19.34 | < 16 | 8,454 | -33.0%／-28.0% |
| (b) | mixed4096 | 24.47 | 24.05 | 9,945 | -15.2%／-15.3% |
| (b) | pd_prio_go | 20.47 | < 18 | 8,709 | -29.1%／-25.8% |
| (c) | mixed4096+EAGLE3 | 3.89 | 3.76 | 926 | — |
| (c) | pd_prio_go+EAGLE3（每步 sync，下界） | 4.15 | 3.84 | 987 | +6.7%／+6.6% |
| (c) | mixed4096 | 3.15 | 3.02 | 749 | -19.0%／-19.1% |
| (c) | pd_prio_go | 3.37 | < 3 | 801 | -13.4%／-13.5% |

**交叉點附近的延遲（第二段）**

| 負載／rate | 臂 | tight 達標率 | TTFT p50／p99 | TPOT p50／p99 | P99 TBT |
|--|--|--:|--|--|--:|
| (a) 17 | mixed4096＋EAGLE3 | 100% | 99／224 | 12.0／18.8 | 59.8 |
| (a) 17 | pd_prio_go＋EAGLE3（sync） | 94.6% | 161／322 | 11.5／23.1 | 53.8 |
| (a) 17 | mixed4096 | 69.6% | 95／195 | 25.6／28.7 | 59.4 |
| (b) 24 | mixed4096 | 100% | 57／83 | 18.6／18.9 | 32.1 |
| (b) 24 | pd_prio_go | 70.5% | 116／200 | 18.2／19.0 | 26.7 |
| (b) 24 | pd_prio_go＋EAGLE3（sync） | 62.5% | 126／183 | 9.6／20.5 | 31.8 |
| (c) 3.75 | mixed4096＋EAGLE3 | 99.4% | 267／793 | 12.9／27.8 | 85.6 |
| (c) 3.75 | pd_prio_go＋EAGLE3（sync） | 99.6% | 247／852 | 10.4／24.2 | 86.5 |
| (c) 3.75 | pd_prio_go | 91.8% | 472／1281 | 20.0／30.5 | 43.0 |
| (c) 4 | mixed4096＋EAGLE3 | 82.9% | 306／1039 | 14.2／63.0 | 96.5 |
| (c) 4 | pd_prio_go＋EAGLE3（sync） | 97.9% | 313／894 | 13.9／30.9 | 113.1 |

**接受長度（bs 1／bs ≥ 4）**：

| | (a) | (b) | (c) |
|--|--|--|--|
| mixed4096＋EAGLE3 | 2.44／2.61 | 2.30／2.34 | 2.33／2.33 |
| pd_prio_go＋EAGLE3 | 2.43／2.53 | 2.30／2.36 | 2.32／2.30 |

兩者相同。(c) 超出 drafter 的 2048 位置範圍，比 (a) 低。

**觀察。【已證】**
- **(c) 長 prompt**：即使帶著每步 sync 的成本，pd_prio_go＋EAGLE3 仍比 mixed4096＋EAGLE3 高 6.7%（good tok/s +6.6%），tight 99% 也較高（3.84 對 3.76）。這是 PD 在 spec 開啟下仍然領先的負載。
- **(a)**：pd_prio_go＋EAGLE3 比 mixed4096＋EAGLE3 低 3.9%。不開 spec 時是低 17.5%，差距縮小很多，但仍落後。這個數字是下界。
- **(b) decode 重**：pd_prio_go＋EAGLE3 比 mixed4096＋EAGLE3 低 33%，甚至低於不開 spec 的 pd_prio_go（19.34 對 20.47）。推論：每步 synchronize 在 decode 步多、bs 大的 (b) 成本最高，讓 overlap 失效。這一格最不能代表無 sync 的真實表現。
- **P99 TBT**：PD＋EAGLE3 的 TBT 優勢消失了，(a) 54 對 60 ms，(c) 87～113 對 86～97 ms。推論有兩個原因：
  - drafter 的 prefill 在 decode stream 上執行，p50 1.9 ms、最長 35 ms，直接加進 TBT（MEASURE 已記錄，待評估切塊或移到空檔）。
  - 每步 sync。
- 總結：PD＋EAGLE3 在 (c) 已經勝過最強的 colocate＋spec；(a) 接近；(b) 受 sync 下界拖累。要得到真實數字，必須先修好不 sync 時的競態。

## 同負載下比延遲：延遲對負載曲線（0 SU；重讀同節點資料；`src/pd/latency_vs_load.py`）

- 資料：
  - (a) job 851817 hgpn004。
  - (b) round K 850773 hgpn011。
  - (c) round K 850770 hgpn003。
  - 每個負載的臂都在同 job、同節點，每點 1,000 個 request。
- 圖：`results/a0/latency_vs_load_a.png`、`_b.png`、`_c.png`。三格分別是 TTFT（p50 實線、p99 虛線，對數軸）、TPOT（p50／p99）、P99 TBT，橫軸是 offered rate。
- 四臂版（chunk8192、mixed4096、muxwise_pub、pd_prio_go，job 852071 hgpn002 同節點，各臂只在自己交叉點附近有點）：`results/a0/latency_vs_load_a_4arms.png`、`_b_4arms.png`、`_c_4arms.png`。

**每個負載挑一個代表點（數字＝PD ÷ mixed，>1 代表 PD 較高、較差）【已證】**

| 負載／rate | TTFT p50 | TTFT p99 | TPOT p50 | TPOT p99 | P99 TBT |
|--|--:|--:|--:|--:|--:|
| (a) 13 req/s | 145／69＝2.10 | 468／173＝2.71 | 13.5／14.3＝0.94 | 17.2／18.0＝0.96 | 26.2／52.0＝0.50 |
| (b) 24 req/s | 101／53＝1.91 | 199／83＝2.40 | 16.1／16.6＝0.97 | 17.0／17.3＝0.98 | 23.9／30.3＝0.79 |
| (c) 4 req/s | 457／251＝1.82 | 2016／1267＝1.59 | 14.9／18.6＝0.80 | 28.1／32.7＝0.86 | 43.2／83.2＝0.52 |

- **觀察**：在同一個負載下，PD 的 TTFT 約是 mixed 的 1.8～2.1 倍（p99 為 1.6～2.7 倍），P99 TBT 約是 mixed 的 0.5～0.8 倍，TPOT 持平或略好（0.80～0.98）。
  - 這個取捨在每個 rate 都成立（見圖），只是兩邊延遲都隨 rate 上升。
  - 在 (a) 22 req/s 過載時，mixed 的 P99 TBT 82 ms、TPOT p50 50 ms，PD 是 44 ms、27 ms。

## Preregistered knob space（對稱調參的規則；2026-11-24 訂定，尚未執行）

之後若要報「調好的最強 colocate vs 調好的最強 PD」，就照這份規則跑，不事後增減旋鈕或網格。

**共同設定（兩邊相同、不調）**
- Qwen3-30B-A3B-FP8、page 256、`--max-running-requests 256`、tuned MoE config、v3 decode attention、DG 表開。
- 同一個 job、同一個節點；排除 hgpn007、010、012、101～177；pack5 健康檢查。
- 負載 (a)(b)(c)。網格兩段式：第一段每點 300 個 request（只定位），第二段在交叉點兩側每點 1,000 個 request（計分）。
- 計分：SCOREBOARD tight 90%（主）、tight 99%、good tok/s。門檻用同 job mixed4096 的 solo。

**colocate 側的旋鈕與網格**

| 旋鈕 | 網格 |
|--|--|
| chunked prefill size | 1024、2048、4096、8192 |
| mixed-chunk | 開、關 |

共 8 個設定。

**PD 側的旋鈕與網格**（以 pd_prio_go_v3 為底）

| 旋鈕 | 網格 |
|--|--|
| 分區 | 整卡＋priority（PRIO）、spread40（decode 40 SM，v6） |
| decode 讓出（prefill 在途時每 k 步讓一步） | k＝∞、4、2、1、完全暫停 |

共 10 個設定。

**選最強的規則**
- 每一側、每個負載，取 tight 90% goodput 最高的設定為該側的「調好的最強」。平手（差 < 2%）時取 good tok/s 較高者。
- 兩側都用同樣的網格點數與 request 數。
- 報告兩個數字：每側最強之間的成績 %（正值代表 PD 較好），以及每側最強的設定名稱。

## 多情境計分（2026-11-25；詳見 `pd/SCENARIOS.md`）

- 四臂（mixed4096、mixed4096+EAGLE3、pd_prio_go、pd_prio_go+EAGLE3_sync 下界）在 (a)(b)(c)(d)×Poisson／gamma CV4×v1／Sarathi／deadline／joint 下的 goodput。新跑：(d) 長短混合 Poisson 856513，gamma (a) 856572／856576，gamma (d) 856654／856752。
- v1 tight：(a)(b) mixed+E3 勝；(c) PD+E3 下界勝 +7.2%；(d) mixed 與 mixed+E3 打平，PD 落後。
- 嚴格家族在 Poisson 下網格太高，多數判不了；(d) 只有 pd_prio_go 在 3～4 req/s 通過 joint。
- gamma (d) 達成率對 rate 是平的（約 0.5～0.65），goodput 沒有意義，改比固定 rate 的達成率：mixed 最高。

## round C：低 rate 網格、修好的 PD＋EAGLE3、MuxWise、ngram 公平重跑（2026-11-25 晚；詳見 `pd/SCENARIOS.md`、MEASURE）

- v1 tight 仍是 mixed4096+EAGLE3 最強：(a) +19.6%、(b) +20.6%（857477／857478）。
- 嚴格 TBT 家族（joint、Sarathi P99 ≤5·T_iter）由 pd_prio_go 勝，(a)～(d) 都是。
- PD＋EAGLE3 不 sync 版（fence2，`_kH_kK`）不再當掉。但它的 TTFT 變差，v1 反而低於每步 sync 的下界。
- MuxWise 在 v1 都比同 job 的 mixed control 差 33～81%；加 EAGLE3 不相容。

## 限制

- **兩段式網格的第一段在 decode 重的負載會高估。** 每點 300 個 request 太短：(b) 在 32 req/s 只送 9 秒，系統還沒穩態，每臂都 ≥92% 達標。round I (b) 的第二段因此改用 round H 的交叉點來放。
- **rate 網格（round H 之後）。** coordinator 決定改成兩段：先用粗網格、每點 300 個 request 找交叉點的大致位置（不計分），再只在交叉點兩側各 1～2 點跑正式的 1,000 個 request，計分只用這幾點。CPU 數與綁核不變。round H 本身還是整條網格都跑 1,000 個。(c) 每點 300 個 request 不變。

- 每個 rate 點 1,000 request，丟前後 10% 後各 800 筆；goodput 是 rate 網格上線性內插，網格間距 2～4 req/s。標「>=」或「<」的是落在網格外。
- 兩輪重複多在不同節點（表中列出）。打包 job 讓同一比較的臂同節點，但第 1 輪是單卡 job，分散在多個節點。
- 排隊延遲是用 TTFT − TTFT_solo 近似。
- 8B 只跑 6 個臂；MoE tune 只做 30B（8B 是 dense）。8B 的 mixed 只有 mixed2048，沒有 mixed4096，所以 8B 的「最強」只在 chunk1024～4096 與 mixed2048 之中選。
- **(b) 的所有臂在高負載都撞到 `--max-running-requests 128`。** server log 的 decode batch：chunk8192 在 17 req/s 時 running 平均 117、39% 的時間 ≥126，20 req/s 時 124（83%）；mixed4096 在 20 req/s 時 120（63%）。撞到上限之後新請求只能排隊，TTFT 才開始暴增，TPOT 反而還在門檻內（chunk8192 20 req/s：TPOT p50 14.0 ms，門檻 26.5 ms；TTFT p50 1.4 s）。所以 (b) 的 goodput（含最強 baseline 的 17.43）是在這個旗標下的值。SCOREBOARD 沒有規定這個旗標；要不要掃（例如 256）待決定，沒有自行跑。
- 主比較裡 mixed2048／mixfix2048（a0tm）與 mixed4096／mixfix4096 的兩輪都在同一個 job、同一節點，同時跑。它們的 Δ 反映的是同機重複，不是跨節點散布；跨節點散布請看 chunk 臂（≤0.2）。

## SU

- 本頁與同期 microbench（MEASURE「A1 前置」、X1、X2、第 4 臂前置）合計：126 個 job，**約 1,471 SU**（sacct billing × elapsed × 5，2026-11-23 20:30 起）。
- 主要是打包 job（約 848）與第 1 輪單卡 serving job（約 549）。
- 第 1 輪最初沒有綁核的 job 已取消，沒有計入結果。
- **coordinator 決定之後的續作（2026-11-24 02:54～03:44）：8 個 job，約 233 SU。**
  - mixed-chunk 主比較：848394、848395、848415、848468，約 222 SU。
  - 不同步並行的二分、sanitizer 與 (1)–(4) 臂：848419、848427、848436、848437，約 11 SU（見 MEASURE「不同步並行（續）」）。
  - pd_prio 的 TTFT 拆解只用現有 log，沒有花 SU。
- **同卡 PD 兩輪＋smoke＋診斷（2026-11-24 07:40～09:45）：約 600 SU。**
  - 128 那輪：849099 74、849100 76、849101 98。8B mixed4096：849102 31。
  - round H：849161 84、849162 75、849163 78、849228 50。
  - smoke 與診斷：849013 33、849018 11、849056 11、849088 5、849147 26、849012 3.5、849159 1.8。
- **round I＋smoke（10:20～11:55）：約 440 SU。**
  - 849625 13、849677 37、849678 52、849679 77、849741（作廢）44、849742 75、849763 23、849789 52、849818 55、849851 11、849747（我取消）1。
  - 849747 是我送出後才發現會超過 3 個並行 job，立刻取消，跑了 25 秒。
- **round J＋低 rate 網格＋P5 二分（13:00～15:10）：約 463 SU。**
  - 850293（spread40 smoke）17、850466 53、850570 55、850571 27、850382 57、850383 27、850464 92、850465 39、850518 76、850379 10、850603 11。
  - 今天累計約 2,920 SU（使用者已同意可超過 2,900）。
- **(c) 確認輪＋P5 診斷＋健康檢查校準（11:40～12:15）：約 87 SU。** 849989 33、849993 32、849968 8、849990 3、850012 11、849976 0.2。

- **decode 空檔量測＋overlap＋round K（2026-11-24 14:59～16:30）：9 個 job，約 457 SU。**
  - 空檔量測與 smoke：850655、850710、850746，約 26 SU。
  - round K：850770、850772、850773、850842，約 312 SU。其中 auto 臂作廢（約 1/4 的 GPU 時間，約 60 SU 白跑）。
  - v6 重跑：850879、850880，約 119 SU。
- **總比較、機制量測、Pareto（2026-11-24 20:20～23:50）：9 個 job，約 736 SU。**
  - 總比較：851984（第一段，75）、852071（第二段，247）、852238（補點，46）。
    - 852071 跑了 74 分鐘。muxwise 那張卡依序跑 (a)(b)(c)、每點 1,000 個 request，而 muxwise 的交叉點低（(b) 5～9、(c) 2～3.5 req/s），每點要 2～8 分鐘；每個負載還要重啟 server、錄 8 組 graph。其他三張卡早就跑完，但 job 要等最後一張卡。
    - 違反了「> 30 分鐘先問」的規則，之後每個 job 上限 ≤ 30 分鐘，跑不完就拆成同節點的多個 job。
  - 機制量測：851991（hgpn007 GPU 降速，健康檢查擋下，1）、852001（17）。
  - Pareto：852072（100）、852074（112，其中 PD 讓出臂作廢）、852615、852616（各約 68）。852263 排隊時取消，沒有花 SU。
