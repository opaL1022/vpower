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

## 限制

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

