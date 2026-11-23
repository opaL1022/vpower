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
- 所以做法是：先用所有 chunk 臂中 solo TPOT 最快（門檻最嚴）的那組門檻替 chunk 臂排名，第一名當最強 baseline，再用它的 rep-1 solo 計分全部臂。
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
- **這一輪的臂。** chunk4096、chunk8192、pdprio、mixfix2048，兩種負載各 2 輪（TAG `a0ta*`／`a0tb*`）。

## 結果：Qwen3-30B-A3B（預設 MoE config）

{{A0_30B}}

## 結果：Qwen3-30B-A3B，兩臂都用本機 tune 的 MoE config

{{A0_30B_TUNED}}

## 結果：Qwen3-8B-FP8（dense 對照）

{{A0_8B}}

各 rate 點的完整表（tok/s、達標率、TTFT p50／p99、TPOT p50／p99、P99 TBT）在 `results/a0/A0_<a0|a0t|a8>_detail.md`。

## 觀察（數字取自上表；goodput 單位 req/s，tight＝k 7.5、90% 達標）

**30B，負載 (a)（in 2048／out 256）**
- **最強 baseline。** chunk8192（13.31／13.30），chunk4096（13.29／13.30）實質打平。chunk ≤2048 明顯較差，例如 chunk2048 是 11.45／11.52。
- **overlap 關掉（`_noov`）一律較差。** 同 chunk 大小低 7%～31%，例如 chunk8192_noov 12.37／11.59。所以 overlap 開是 baseline 的必要條件。
- **mixed2048／mixfix2048 比 chunk8192 高 1%～1.5%**（13.48／13.34、13.50／13.51），與兩輪差（≤0.14）同量級，記「無法區分到小幅領先」。
  - 在參考負載 13 req/s 下：TPOT p50 19.0 vs 20.4 ms，P99 TBT 45 vs 112～139 ms，明顯較好；TTFT p50 較差（110 vs 74 ms）。
- **pd_prio 的 tight 90% goodput 是 13.12／13.06，比最強 baseline 低 1.5%。**
  - tight 99% 只有 7.50／7.26（chunk8192 是 13.03），問題在 TTFT 尾巴：13 req/s 時 TTFT p99 471～499 ms，chunk8192 是 161～166 ms。
  - 換來的是最低的 TPOT（16.4～17.5 ms）與 P99 TBT（30～35 ms）。副指標 P99 TBT ≤25·T_iter 的容量 ≥17（網格上限），chunk8192 只有 11。

**30B，負載 (b)（in 512／out 512）**
- **最強 baseline。** chunk8192（15.46／15.45），chunk4096（15.45／15.37）、chunk2048、chunk1024 差 <0.6%。
- **mixed2048／mixfix2048 高 11.6%（17.25／17.25）**，兩輪幾乎完全相同。TPOT p50 11.2 vs 12.9 ms，P99 TBT 22 vs 38～40 ms。decode 重的負載下，把 prefill 併進 decode 步明顯勝出。
- **pd_prio 的 tight 90% goodput 低於網格下限（<6）。**
  - 原因是 TTFT：TTFT_solo 只有 20 ms，tight 門檻 152 ms；pd_prio 在 15 req/s 的 TTFT p50 已到 181／819 ms。
  - loose 90% 是 13.42／11.13，兩輪差很大（第 2 輪 TTFT p50 819 ms）。
- **(b) 第 2 輪的三個 `_noov` 臂低約 18%（13.3→10.9），與第 1 輪不一致。**
  - 這三個臂同在打包 job 847689（hgpn028）。同一包裡 overlap 開的 mixed2048 第 2 輪與第 1 輪完全相同（17.25）。
  - 推論：overlap 關掉時每一步 GPU 都要等 CPU 排程，對 CPU 速度或爭用最敏感。未驗證。這三格兩個值都保留，結論只用「noov 一律較差」，不用它們的確切值。

**30B，兩臂都用本機 tune 的 MoE config（a0t）**
- (a)：chunk8192 13.31→13.42／13.46（+1%），loose 90% 15.1→16.7（+10%）。pd_prio 13.12→13.86／13.98（+6%），變成比 chunk8192 高 3%。mixfix 13.50→14.06／13.85（+3%）。
- (b)：chunk8192 15.46→15.79／15.72（+2%）；mixfix 17.25→17.48／17.43（+1%）；pd_prio 仍 <6（TTFT）。
- 推論：tune 主要改善 decode 步（M=bs 的 MoE），在 decode 時間佔比高、TPOT 決定 loose 門檻的情況收益較大。pd_prio 的 decode 是純 decode 呼叫，吃到的好處比 chunked 臂多。

**8B dense（a8）**
- (a)：最強 chunk 是 chunk2048≈chunk4096（12.20／12.43、12.20／12.11）；mixed2048 13.23（+8%）；pd_prio 12.58／12.56（+3%）。
- (b)：chunk2048≈chunk4096（17.15／17.27）；mixed2048 17.29（+0.5%，在兩輪差內）；pd_prio 12.59／13.40（−24%），一樣是 TTFT 過不了 tight。
- 8B pd_prio 第一次啟動失敗：pdmux 關掉 chunked prefill，DeepGEMM warmup 要 JIT 65,536 個 M，超過 600 s 健康等待。DeepGEMM 快取建好後，以 1,200 s 等待重跑成功。
- (b) 第 1 輪 pd_prio 最後一個 rate 點（22）被 29 分鐘上限截斷，不影響 goodput 交叉點（在 15 以下）。

**FA3 修補（mixfix vs mixed）**
- 30B 與 8B、兩種負載，mixfix 與 mixed 的 goodput 差都 ≤0.2（在兩輪差內），逐 token 輸出也相同。
- 這與 microbench 一致：這兩種負載的混批次 prefill chunk 多半 ≥512 token（in 2048／512、chunk 2048），split-KV 的人為成本只在 16～256 token 的 chunk 出現。
- 修補對 A0 的排名沒有影響，但對 ShareGPT 型短輸入會有影響（未量）。

**對 SCOREBOARD 的意義**
- 「最強 baseline」若只算 chunked（不混批次）：(a)、(b) 都是 chunk8192（與 chunk4096 打平），本頁門檻即取它的 solo。
- 若把 `--enable-mixed-chunk` 也算成 baseline 的一種設定：(b) 的最強 baseline 是 mixed2048，高 11.6%；(a) 也略高。它的 solo 與 chunk8192 幾乎相同（decode-only 的單一 request 路徑一樣），門檻不變，但被比較的對象應換成 mixed2048。
- 這需要使用者決定，本頁兩種都列。
- **本機 tune 的 MoE config 應該兩臂都套**（+1%～6%），之後的比較建議都以 a0t 這組為基準。
- 還沒處理、兩臂對稱的人為因素：DeepGEMM 在 M≈2048 的 o_proj 選錯設定（MEASURE「DeepGEMM num_sms 掃描」）。(a) 的 2048-token prefill 正好落在這個點，修正後 (a) 的所有臂都可能再快。

## 限制

- 每個 rate 點 1,000 request，丟前後 10% 後各 800 筆；goodput 是 rate 網格上線性內插，網格間距 2～4 req/s。標「>=」或「<」的是落在網格外。
- 兩輪重複多在不同節點（表中列出）。打包 job 讓同一比較的臂同節點，但第 1 輪是單卡 job，分散在多個節點。
- 排隊延遲是用 TTFT − TTFT_solo 近似。
- 8B 只跑 6 個臂；MoE tune 只做 30B（8B 是 dense）。

## SU

- 本頁與同期 microbench（MEASURE「A1 前置」、X1、X2、第 4 臂前置）合計：126 個 job，**約 1,471 SU**（sacct billing × elapsed × 5，2026-11-23 20:30 起）。
- 主要是打包 job（約 848）與第 1 輪單卡 serving job（約 549）。
- 第 1 輪最初沒有綁核的 job 已取消，沒有計入結果。

