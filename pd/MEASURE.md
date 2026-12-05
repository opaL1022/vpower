# 同卡 PD 量測閘門 M1～M4（H200，2026-11-23）

判準來源：`pd/ARCH_PLAN.md`「動手前的量測閘門」。只量測，沒有實作新架構。計分規則 `pd/SCOREBOARD.md` 未動（這裡都是 microbench，不產生 SCOREBOARD 的計分數字）。

## 結論（對照 ARCH_PLAN 判準）

| 閘門 | 判準 | 量到的 | 判定 |
|---|---|---|---|
| M1 轉折點 | 每步時間比 n=0 增加 <5% 的最大 n | bs=16／64／128 都是 **n<16**（n=16 已 +10.4%／+8.0%／+7.4%） | 免費 prefill token ≈ 0；只算線性層增量則 bs=16 <16、bs=64 16、bs=128 32 |
| M3 層同步等待 | Σmax(P−D,0) 佔 decode 一步 ≥5% 才有 A2 空間 | 短 context（c=0、n≤1024）：0～0.27 ms，**0～4%**；c=0、n=2048（bs≤64）或 c≥4k、n≥1024：7.6%～580% | 只在長 context／大 chunk 才有空間，但被干擾吃掉（見下） |
| M4 prefill HBM | GEMM 實際讀幾倍權重 | qkv 1.02×、o 1.16×、MoE w13 1.06×、w2 1.08×（以啟用的 expert 計） | A5(a) 的 HBM 省量上限 ≤2%～16% |

1. **A2（decode 主導錯層混合）的前提不成立。**
   - 照任務定義，轉折點是 n<16：整步時間在 n=16 已超過 +5%。
   - 但整步增量裡有一塊是 fused extend kernel 讓 decode row 的 attention 變慢（M1 觀察 2），A1／A2 把 attention 拆開，不付這筆。所以 A2 能免費帶多少 token，要用「線性層增量 ÷ step(0)」來算。
   - 用這個算法：bs=16 仍 <16（n=16 已 +8.7%）；bs=64 是 16（n=16 +4.7%、n=32 +6.2%）；bs=128 是 32（n=32 +4.1%、n=64 +5.3%）。
   - 換算 prefill 吞吐：bs=64 約 16 token ÷ 13.4 ms ≈ 1.2k tok/s，bs=128 約 32 token ÷ 17.7 ms ≈ 1.8k tok/s。
   - S12 的負載（20 req/s × 2048）需要約 41k tok/s，差 20 倍以上 ⇒ A2 只在「幾乎沒有 prefill」的負載有意義，就算在那裡每步也只能多帶十幾到三十個 token。
2. **M3 有兩面。**
   - 短 context 時，solo 的 Σmax(P−D,0) 幾乎是 0（P 比 D 短），層同步沒有等待可省 ⇒ 依判準 A2 沒有空間，停在 A1。
   - 長 context（c=4k、16k）時等待很大，但兩條 stream 並行時 decode attention 被拖慢（長 context 時 +59%～+1000%）。推測原因：prefill 的 FA3 kernel 是 persistent（grid=132＝全部 SM），stream priority 不能搶占。逐層看是雙峰：decode 要嘛接近單跑，要嘛等到 prefill 結束；priority 只讓部分層落在快的一邊，而且不穩定。
   - 結果：並行的 span ≈ D 單跑＋P 單跑，attention 層級幾乎沒有重疊收益。A2「decode 不等 prefill」省下的量＝span − D(並行)，遠小於 solo 預估的 Σmax(P−D,0)。
   - 要真的拿到這塊，必須限制 prefill attention 的 SM（green context／非 persistent kernel），而 S11 已量到 decode 被釘在 64 SM 會慢 +29%。
3. **A1 的 attention 並行，在「一般 stream＋priority、attention-only 重放」下幾乎沒有收益**（M3 觀察 1）。ARCH_PLAN 的 A1 是用 green context 切 SM，那個變體沒有量。剩下的收益只來自線性層混批次，也就是 Sarathi／chunked prefill 本來就有的部分。
4. **A4 的上限要從 MoE 權重共用看，不是從 dense GEMM。**
   - 混批次每層實際讀的 expert 權重，比「decode、prefill 分開跑」少 19%～45%（表 M1-c）。這就是「權重讀一次」的位元組上限，chunked prefill 已拿到。
   - A4 的價值只在於不要層同步也拿到這塊。換成時間：MoE 佔 mixed step 的 41%～63%。
5. **A5(a)（prefill GEMM 用 TMA multicast 降 HBM 流量）幾乎沒有空間。**
   - 2048-token prefill 的 GEMM 已經接近每個權重讀一次（1.02～1.16×）。
   - 用 ncu 的位元組配 M1 的 boost-clock 時間：MoE 約 1.6 TB/s（峰值約 4.8 TB/s 的 1/3），不是頻寬綁。
   - prefill 整體平均約 1.4 TB/s（約峰值 30%）⇒ 降低它對 decode 的頻寬干擾，能省的流量上限是 MoE 的 6%～8%＋o_proj 的 16%，合計每層約 35 MB／870 MB ≈ 4%。
   - A5(b)（A4 的 tile 載入用 TMA）不受此影響。

## 共同方法

- **平台與組態。** nano4 H200 單卡。SGLang 0.5.19（`$HOME/q?ub/root/venv/sglang`）。Qwen3-30B-A3B-Instruct-2507-FP8（48 層，128 experts top-8，hidden 2048，32 q／4 kv heads，head_dim 128）。attention backend＝fa3，page_size=1，`--mem-fraction-static 0.85`。
- **Qwen3-4B 沒有做。** `$HOME/hfh/hub/models--Qwen--Qwen3-4B` 只有 `refs`、沒有 snapshot，依指示只做 30B，沒有 dense 對照。
- **程式碼。** `src/pd/pdm.py`（microbench）、`src/pd/pdm_an.py`（M1～M3 表格）、`src/pd/pdm_m4.py`（M4 表格）、`jobs/pq0.job.sh`（所有 job 共用，以環境變數切模式）。
- **不起 server。** 以 `sglang.benchmark.one_batch` 為底：`pdm.py` 把 `one_batch.latency_test` 換成自己的 work function，沿用 `load_model`、`ScheduleBatch`、`ForwardBatch`。
- **混批次路徑。** 一個 EXTEND `ScheduleBatch`，reqs＝[prefill chunk req]＋bs 個 decode req。
  - 每個 decode req 是對已算 context 的 1-token extend：`prefix_indices`＝它的 KV slot，`extend_range=(L, L+1)`。
  - prefill req：prefix＝已算 context c 的 slot，`extend_range=(c, c+n)`。
  - 這就是 `ScheduleBatch.mix_with_running` 產生的形狀（MIXED）。`eager_runner.execute` 在非 NPU 會把 MIXED 改寫成 EXTEND（`model_executor/runner/eager_runner.py:216`），所以 kernel 與 `--enable-mixed-chunk` 相同：attention 是每層一個 FA3 extend kernel，同時處理 decode 與 prefill 的 query。
  - 沒有直接呼叫 `mix_with_running`，因為它靠 scheduler 的 future_map 補 decode token。
- **路徑驗證。** 同一批 16 個 decode req，用 1-token extend（eager）與 DECODE batch（decode CUDA graph）算出的 argmax 一致：每個 job 都是 16/16。
- **context 與 token。**
  - decode context L=1536：128 個 req，每組 16 個做真實 prefill 建 KV。
  - prefill 已算 context：一個 16384-token req 做真實 prefill；c=4096 取它的前 4096 個 slot。
  - token 是真實文字：venv site-packages 與 `/usr/share/doc` 的 md／rst／txt 經 tokenizer，技術文件為主。expert 覆蓋另有 random-ids 對照列。
- **計時：CUDA event＋分段 queue-ahead。**
  - forward pre／post hook 掛在 decoder layer、`qkv_proj`、`attn`（RadixAttention）、`o_proj`、`mlp`、`mlp.gate`、`mlp.experts`，記 `torch.cuda.Event`。
  - eager 一次 forward 要約 73 ms CPU 送 kernel（表中「eager wall」），event 區間會混入 launch 空檔。所以 forward 前先放 `torch.cuda._sleep`，讓 CPU 先把 kernel 排進 queue，event 區間就等於 GPU 執行時間。
  - 第一版（job 846451）只在 forward 前放一次 sleep，結果失效：每次 forward 的 CPU 時間都等於 sleep 長度，量到的是約 37 ms 的 launch 下限，已作廢。
  - 846469 用 `torch.cuda.set_sync_debug_mode` 在 torch 層找不到任何同步 op。一次 forward 約 1,100 kernel＋670 event，現象與 CUDA launch queue 背壓（queue 滿了 CPU 就被擋）一致。queue 的實際深度沒有量。
  - 現行版每 6 層插一段 sleep。前後各記一個 pause event，總時間扣掉 pause；pause 放在 layer 的 begin event 之前，不落在任何區段內。
  - 每段都檢查「GPU 到達該段前，CPU 已排完」（該段起點 event 在 CPU 排完時仍未完成）；不符者標 `qa_ok=0` 並丟棄。最終資料（m1m2 217 筆＋m3 435 筆）沒有任何 `qa_ok=0`。
- **production 基準。** 同一批 decode req 改 DECODE 模式，走 SGLang 的 decode CUDA graph，不掛 hook、不 queue-ahead，event 包住 `model_runner.forward`（含 CPU 端 replay 準備）。
- **cuda graph 設定。** `--disable-prefill-cuda-graph`：mixed／extend 走 eager 才能掛 hook。production 的 prefill 是 breakable graph，GPU kernel 相同，差在 launch 空檔，而 queue-ahead 已排除空檔。
- **重複與暖機。** 每個點 5 次，每輪打亂順序（`random.Random(100+rep)`），取中位數並列 min–max。每個 config 先暖機 2 次（JIT／autotune）。
- **時脈與功耗。** 每筆記 pynvml 的 SM clock，量測期間全是 1,980 MHz。1 Hz nvidia-smi 採樣：功耗最高 686 W、中位數 142 W；522 個樣本中 8 個是 0x4（SW power cap）。
- **指令。**
  1. M1～M3（job 846488）：在 `/work/$USER/vp` 執行
     `TAG=pq5 DO_NCU_PERM=0 DO_M4=0 CTXLEN=32768 GBS=128 PDM_TO=1560 PDM_ARGS="--vp-bs 16,64,128 --vp-n 0,16,32,64,128,256,512,1024,2048 --vp-ctx 1536 --vp-reps 5 --vp-m2 64,4096,256;64,4096,512;64,4096,1024;64,4096,2048;64,16384,256;64,16384,512;64,16384,1024;64,16384,2048 --vp-cmax 16384 --vp-p 0,256;0,512;0,1024;0,2048;4096,256;4096,512;4096,1024;4096,2048;16384,256;16384,512;16384,1024;16384,2048" sbatch -J mb5 --export=ALL pq0.job.sh`。
     實際執行的是 `pdm.py <server args> --vp-mode smoke ...`，smoke 模式＝M1＋M2＋M3 全做。
  2. M4（job 846452、846524、846525）：`TAG=pq2 DO_NCU_PERM=0 DO_PDM=0 DO_M4=1 M4N=2048 M4_TO=1300 NCU_EXTRA="-c 3000" sbatch -J mb2 --export=ALL pq0.job.sh`。job 內實際執行：
     `ncu --nvtx --nvtx-include "vpm4/" --metrics dram__bytes_read.sum,dram__bytes_write.sum,gpu__time_duration.sum -c 3000 --csv --page raw --print-nvtx-rename none --log-file $OUT/ncu.log $PY $VP_DIR/pd/pdm.py --model-path $M --mem-fraction-static 0.85 --context-length 8192 --max-running-requests 512 --disable-prefill-cuda-graph --batch-size 64 --log-level warning --disable-cuda-graph --vp-mode m4 --vp-out $OUT/m4 --vp-bs 1 --vp-ctx 64 --vp-m4n 2048`
  3. M1～M3 的 server args 同上，`--context-length 32768 --batch-size 128`，不加 `--disable-cuda-graph`。
  4. 分析：`python3 src/pd/pdm_an.py results/846488`、`python3 src/pd/pdm_m4.py results/846452`。

### job 一覽（全部單卡、billing=4、`--no-requeue`、`-J` 中性名）

| job | 節點 | 內容 | 狀態 |
|---|---|---|---|
| 846431 | — | 第一次 smoke（partition dev） | 取消：dev 的 QOS `p_dev` 現在 MinTRES gres/gpu=16，單卡 job 一律 `QOSMinGRES` 卡住（11-17 起其他人的單卡 dev job 也全卡）。改用 `8gpus` 分割區：p_8gpus 收 1～8 GPU，節點相同，billing＝CPU 數 |
| 846437 | hgpn004 | smoke：ncu 權限（計算節點 `RmProfilingAdminOnly: 0`，可讀計數器）、M4 ncu 試跑 | pdm 部分因 req slot 不足失敗，已修 |
| 846450 | hgpn013 | — | 7 秒後取消（`--export` 把含逗號的參數切壞） |
| 846451 | hgpn013 | 第一次完整 M1～M3 | 5 分鐘取消：queue-ahead 失效（上述），資料作廢 |
| **846452** | hgpn013 | **M4** ncu | 有效；與 846451 同節點不同 GPU，ncu 位元組不受影響 |
| 846469 | hgpn001 | `set_sync_debug_mode` 找 sync | torch 層沒有同步 op；與 launch queue 背壓一致（推論） |
| 846479 | hgpn001 | 分段 queue-ahead smoke | 有效，全部 qa_ok=1 |
| **846488** | hgpn001 | **M1～M3 完整量測** | 有效；無 qa_ok=0；SM 1,980 MHz |
| 846524、846525 | hgpn022 | M4 重複 2、3 | 有效 |

結果檔：`results/846488/`（`m1m2.jsonl`、`experts.jsonl`、`m3.jsonl`、`gpu.csv`、`summary.md`）、`results/846452/`（`ncu.log`＝ncu CSV、`m4/`、`summary.md`）、`results/846479/`（smoke）。

---

## M1 轉折點（job 846488，hgpn001）

設定：decode bs ∈ {16, 64, 128}，每個 decode req 的 context 為 1536。同一個 forward 加入一個 n token 的 prefill chunk（c=0）。step＝queue-ahead 下的 GPU 時間（ms），中位數 [min–max]，n=5。linear＝qkv_proj＋o_proj＋MoE block（gate＋topk＋experts）。other＝layer 內其餘（norm、rope、KV store、residual）。

### M1-a 每步時間

**bs=16**（production graph DECODE 7.24 [7.16–7.44]）

| n | step | 範圍 | Δ vs n=0 | linear | Δlinear | MoE | attn | other | eager wall |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 0 | 9.36 | 9.35–9.36 | — | 6.26 | — | 5.11 | 1.51 | 1.22 | 75.1 |
| 16 | 10.33 | 10.31–10.34 | +10.4% | 7.07 | +13.1% | 5.90 | 1.65 | 1.24 | 74.4 |
| 32 | 10.67 | 10.66–10.69 | +14.0% | 7.36 | +17.7% | 6.22 | 1.67 | 1.26 | 72.6 |
| 64 | 11.42 | 11.40–11.44 | +22.0% | 7.93 | +26.8% | 6.65 | 1.83 | 1.29 | 72.5 |
| 128 | 12.83 | 12.82–12.86 | +37.1% | 9.04 | +44.5% | 7.70 | 2.06 | 1.35 | 72.3 |
| 256 | 15.03 | 15.01–15.05 | +60.6% | 10.64 | +70.1% | 8.83 | 2.55 | 1.46 | 72.7 |
| 512 | 16.42 | 16.40–16.47 | +75.5% | 12.32 | +96.9% | 10.06 | 2.15 | 1.58 | 72.1 |
| 1024 | 21.97 | 21.94–22.02 | +134.8% | 17.06 | +172.7% | 13.86 | 2.70 | 1.83 | 72.2 |
| 2048 | 33.47 | 33.45–33.50 | +257.6% | 25.24 | +303.6% | 20.59 | 5.35 | 2.48 | 72.3 |

**bs=64**（production graph DECODE 10.56 [10.55–10.66]）

| n | step | 範圍 | Δ vs n=0 | linear | Δlinear | MoE | attn | other |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 0 | 12.84 | 12.82–12.85 | — | 7.83 | — | 6.68 | 3.34 | 1.28 |
| 16 | 13.86 | 13.85–13.87 | +8.0% | 8.43 | +7.6% | 7.13 | 3.75 | 1.29 |
| 32 | 14.23 | 14.19–14.25 | +10.9% | 8.62 | +10.1% | 7.35 | 3.91 | 1.30 |
| 64 | 14.83 | 14.81–14.83 | +15.5% | 8.85 | +12.9% | 7.59 | 4.24 | 1.34 |
| 128 | 16.44 | 16.43–16.46 | +28.1% | 9.79 | +25.0% | 8.47 | 4.86 | 1.39 |
| 256 | 18.86 | 18.86–18.91 | +47.0% | 10.89 | +39.0% | 9.07 | 6.10 | 1.49 |
| 512 | 19.26 | 19.21–19.30 | +50.1% | 13.14 | +67.7% | 10.81 | 4.09 | 1.63 |
| 1024 | 24.39 | 24.36–24.45 | +90.0% | 17.12 | +118.6% | 13.97 | 5.00 | 1.86 |
| 2048 | 36.05 | 36.02–36.06 | +180.8% | 25.51 | +225.6% | 20.83 | 7.62 | 2.51 |

**bs=128**（production graph DECODE 14.66 [14.54–14.81]）

| n | step | 範圍 | Δ vs n=0 | linear | Δlinear | MoE | attn | other |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 0 | 17.02 | 17.00–17.04 | — | 9.39 | — | 8.13 | 5.86 | 1.34 |
| 16 | 18.28 | 18.28–18.30 | +7.4% | 9.82 | +4.7% | 8.45 | 6.67 | 1.35 |
| 32 | 18.86 | 18.81–18.86 | +10.8% | 10.08 | +7.3% | 8.70 | 6.98 | 1.36 |
| 64 | 19.66 | 19.63–19.68 | +15.5% | 10.29 | +9.7% | 8.95 | 7.55 | 1.39 |
| 128 | 21.33 | 21.32–21.35 | +25.3% | 10.78 | +14.9% | 9.44 | 8.67 | 1.44 |
| 256 | 24.63 | 24.62–24.67 | +44.7% | 11.76 | +25.3% | 10.13 | 10.90 | 1.52 |
| 512 | 22.68 | 22.63–22.80 | +33.2% | 13.84 | +47.4% | 11.55 | 6.75 | 1.66 |
| 1024 | 28.23 | 28.22–28.29 | +65.9% | 18.28 | +94.7% | 15.08 | 7.61 | 1.91 |
| 2048 | 39.64 | 39.61–39.67 | +132.9% | 26.29 | +180.1% | 21.58 | 10.25 | 2.65 |

各 bs 的 outside-layer（embedding、final norm、logits）都是 0.37～0.45 ms，未列。

### M1-b 每個 prefill token 的邊際成本、相對 production

| bs | n=0 eager／graph | 16 | 32 | 64 | 128 | 256 | 512 | 1024 | 2048 |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 16 | 1.29× | 61 µs/tok（+43%） | 41（+47%） | 32（+58%） | 27（+77%） | 22（+108%） | 13.8（+127%） | 12.3（+204%） | 11.8（+363%） |
| 64 | 1.22× | 64（+31%） | 44（+35%） | 31（+40%） | 28（+56%） | 24（+79%） | 12.6（+82%） | 11.3（+131%） | 11.3（+241%） |
| 128 | 1.16× | 79（+25%） | 57（+29%） | 41（+34%） | 34（+46%） | 30（+68%） | 11.1（+55%） | 11.0（+93%） | 11.0（+170%） |

µs/tok＝(step(n) − step(0))／n；括號＝step(n) 相對 production graph DECODE。

### M1-c MoE expert 覆蓋（每層 unique expert 數，48 層平均，共 128 個；text corpus）

| bs | n | decode rows | prefill rows | 聯集 | 新增 expert | 分開跑要讀的 expert 權重 (d+p)×4.72 MB | 混批次 聯集×4.72 MB | 混批次省下 |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 16 | 16 | 50.0 | 30.4 | 65.5 | +15.5（+31%） | 379 | 309 | 19% |
| 16 | 64 | 50.0 | 40.4 | 71.5 | +21.5（+43%） | 426 | 338 | 21% |
| 16 | 512 | 49.9 | 88.0 | 90.6 | +40.7（+82%） | 651 | 427 | 34% |
| 16 | 2048 | 49.9 | 111.8 | 112.0 | +62.1（+124%） | 763 | 528 | 31% |
| 64 | 16 | 76.5 | 45.1 | 82.2 | +5.8（+8%） | 574 | 388 | 32% |
| 64 | 64 | 76.5 | 62.3 | 85.3 | +8.8（+11%） | 655 | 402 | 39% |
| 64 | 512 | 76.5 | 96.7 | 100.6 | +24.1（+31%） | 817 | 475 | 42% |
| 64 | 2048 | 76.5 | 104.6 | 106.9 | +30.5（+40%） | 855 | 505 | 41% |
| 128 | 16 | 98.2 | 34.1 | 100.9 | +2.7（+3%） | 624 | 476 | 24% |
| 128 | 64 | 98.2 | 59.1 | 100.9 | +2.7（+3%） | 742 | 476 | 36% |
| 128 | 512 | 98.2 | 96.5 | 108.0 | +9.8（+10%） | 919 | 510 | 45% |
| 128 | 2048 | 98.2 | 108.2 | 113.2 | +15.0（+15%） | 974 | 534 | 45% |

- 每個 expert 4.72 MB（w13 1536×2048＋w2 2048×768，FP8）。
- 全部 n 點見 `results/846488/summary.md`。
- random-ids 的 prefill（對照）在小 n 啟用更多 expert：n=64 是 63 個，文字是 40～62 個。聯集也較大，例如 bs=64、n=64：94.2 vs 85.3。

### 觀察（只陳述量到的）

1. 三個 bs 在 n=16 都已超過 +5%：+10.4%、+8.0%、+7.4% ⇒ 依判準，轉折點 <16。只看線性層，bs=128、n=16 是 +4.7%，bs=64、n=16 是 +7.6%。
2. 小 n 的增量有兩個來源。
   - MoE：新增 expert 的比例與 MoE 時間增量同向。bs=16、n=16：expert +31%、MoE +15%；bs=128、n=16：expert +3%、MoE +4%。
   - 混批次 attention：bs=128 在 n=16 時 attn +0.81 ms（+14%），而 prefill 16 token 本身的 attention 很小（M3：c=0、n=256 單跑也只有 0.90 ms／48 層）。
3. attn 不隨 n 單調：n=256 比 n=512 高。bs=128：10.90 vs 6.75 ms；bs=64：6.10 vs 4.09 ms。5 次重複範圍都很窄。
4. eager 1-token extend 的 n=0，比 production graph DECODE 慢 1.16～1.29×（2.1～2.4 ms）。其中 attention 只差 0.15～0.26 ms：M3 的 DECODE 模式 attention 是 1.37／3.16／5.60 ms，extend-1 是 1.51／3.34／5.86 ms。
5. n≥512 時邊際成本穩定在約 11～14 µs／token；n≤64 時是 31～79 µs／token。

### 推論（未直接驗證）

- 觀察 2：混入 prefill 後，fused extend kernel 對 decode row 的處理變慢，推測是 FA3 依 `max_seqlen_q` 選了不同的 tile／split 設定。觀察 3 的非單調也可能是同一原因。兩者都沒有用 kernel 參數驗證。
- 觀察 4 剩下約 2 ms 的差，可能來自 decode graph 路徑的 MoE／norm kernel 設定不同、hook event 本身，或 graph 計時含 CPU 端 replay。沒有拆。因為有這個差，「免費 token」若以 production decode 當分母只會更差：n=16 就 +25%～+43%。
- 吞吐換算：5% 預算下每步 0 token。10% 預算下 bs=64／128 每步 16 token，即 prefill 約 1.15k／0.9k tok/s。混批次大 chunk（n≥512）的邊際 prefill 速率約 70～90k tok/s，但每步是 +33%～+257%，不是「免費」。

---

## M2 prefill attention 佔比（job 846488）

c＝prefill chunk 的已算 context。「prefill attn 增量」＝mixed 的 attn − 同 bs n=0 的 attn（3.34 ms）。mixed step 裡 attention 是一個 fused kernel，只能用增量估 prefill 那份。「P 單跑」是 M3 的 prefill-only attention，48 層合計。bs=64。

| c | n | step | 範圍 | attn | prefill attn 增量 | 佔 step | P 單跑（M3） | linear |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 0 | 256 | 18.86 | 18.86–18.91 | 6.10 | 2.76 | 14.6% | 0.90 | 10.89 |
| 0 | 512 | 19.26 | 19.21–19.30 | 4.09 | 0.75 | 3.9% | 1.07 | 13.14 |
| 0 | 1024 | 24.39 | 24.36–24.45 | 5.00 | 1.66 | 6.8% | 1.64 | 17.12 |
| 0 | 2048 | 36.05 | 36.02–36.06 | 7.62 | 4.28 | 11.9% | 4.02 | 25.51 |
| 4096 | 256 | 19.85 | 19.84–19.87 | 7.26 | 3.92 | 19.8% | 2.44 | 10.71 |
| 4096 | 512 | 21.55 | 21.48–21.61 | 6.74 | 3.40 | 15.8% | 3.57 | 12.78 |
| 4096 | 1024 | 29.27 | 29.21–29.30 | 9.88 | 6.55 | 22.4% | 6.70 | 17.12 |
| 4096 | 2048 | 45.68 | 45.67–45.70 | 17.25 | 13.91 | 30.5% | 13.83 | 25.51 |
| 16384 | 256 | 24.09 | 24.00–24.10 | 11.33 | 7.99 | 33.2% | 6.28 | 10.87 |
| 16384 | 512 | 28.63 | 28.62–28.67 | 13.72 | 10.38 | 36.3% | 11.07 | 12.87 |
| 16384 | 1024 | 43.51 | 43.49–43.52 | 24.12 | 20.78 | 47.8% | 21.58 | 17.12 |
| 16384 | 2048 | 74.15 | 74.11–74.15 | 45.49 | 42.15 | 56.8% | 43.37 | 25.73 |

觀察：
- prefill attention 佔 mixed step 的比例，隨已算 context 大幅上升：c=0 時 4%～15%，c=4k 時 16%～31%，c=16k 時 33%～57%。
- c≥4k、n≥512 時，fused 增量與 P 單跑相差 <7%。
- c=0、n=256 的增量（2.76 ms）遠大於 P 單跑（0.90 ms），與 M1 觀察 3 是同一現象：混入後 decode row 變慢，被算進「增量」。小 chunk 的佔比因此是上限，不是 prefill 本身的成本。
- 線性層時間與 c 無關（同 n 時 10.7～25.7 ms，與 c=0 相同）。

---

## M3 層同步等待量（job 846488）

- **方法：attention-only 重放。**
  - 用真實的 decode batch（DECODE 模式，bs 個 req，context 1536）與 prefill batch（c, n）各自建 ForwardBatch，`attn_backend.init_forward_metadata` 後存下 metadata 物件。
  - 每層呼叫 `attn_backend.forward(q,k,v, layer_i, fb, save_kv_cache=True)`。q／k／v 是隨機 bf16，attention 時間與數值無關。
  - 每次呼叫前把 `backend.forward_metadata` 換成該 batch 的。48 層用各自的 layer（各自的 KV）。
- **stream。** 一般 CUDA stream，不是 green context：decode 用 `torch.cuda.Stream(priority=-1)`（prio），對照組 decode 用 priority 0（same）；prefill 一律 priority 0。
- **每層的層同步順序。**
  1. main stream 記 start。
  2. D、P stream 都 wait start；先 launch D 再 launch P（單一 CPU thread、非同步 launch 即可重疊）。
  3. 各自記結束 event。
  4. main wait 兩者後記 join，再進下一層。
- **計時。** 同樣用分段 queue-ahead（每 8 層一段，sleep 在 layer span 外）。
- **量的東西。**
  - D／P 單跑（逐層）。
  - solo wait＝Σ_layer max(P_i − D_i, 0)，即 ARCH_PLAN 的 M3 定義，用單跑時間。
  - 並行 span＝Σ(join − start)；D(並行)＝Σ(D_end − start)。
  - wait＝span − D(並行)：A2「decode 不等 prefill attention」實際能省的量。
  - span − D 單跑：A1 層同步相對 decode 單跑的代價。
- **規模。** 5 次中位數，435 筆全部 qa_ok=1。

### attention 單跑（48 層合計，ms，中位數 [範圍]）

- decode（DECODE 模式）：bs=16 1.369 [1.364–1.381]、bs=64 3.160 [3.148–3.165]、bs=128 5.596 [5.582–5.607]
- prefill：

| c＼n | 256 | 512 | 1024 | 2048 |
|--:|--:|--:|--:|--:|
| 0 | 0.898 | 1.067 | 1.641 | 4.020 |
| 4096 | 2.435 | 3.568 | 6.696 | 13.835 |
| 16384 | 6.279 | 11.068 | 21.580 | 43.373 |

（範圍都在中位數 ±0.4% 內）

### 並行（decode 高優先權，prio）

分母：graph DECODE 一步（7.24／10.56／14.66 ms）。

| bs | c | n | D 單跑 | P 單跑 | **solo wait Σmax(P−D,0)** | **solo wait／decode 步** | 並行 span | D(並行) | D 變慢 | wait＝span−D(並行) | wait 範圍 | wait／decode 步 | span − D 單跑 |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 16 | 0 | 256 | 1.37 | 0.90 | 0.00 | 0% | 2.27 | 2.10 | +53% | 0.18 | 0.16–0.39 | 2.4% | 0.90 |
| 16 | 0 | 512 | 1.37 | 1.07 | 0.00 | 0% | 2.46 | 2.11 | +54% | 0.34 | 0.16–0.41 | 4.7% | 1.09 |
| 16 | 0 | 1024 | 1.37 | 1.64 | 0.27 | 3.7% | 3.16 | 2.73 | +99% | 0.43 | 0.18–0.54 | 6.0% | 1.79 |
| 16 | 0 | 2048 | 1.37 | 4.02 | 2.65 | 36.6% | 5.42 | 3.43 | +151% | 1.98 | 0.79–2.32 | 27.4% | 4.05 |
| 16 | 4096 | 512 | 1.37 | 3.57 | 2.20 | 30.4% | 4.92 | 4.71 | +244% | 0.21 | 0.21–1.96 | 3.0% | 3.55 |
| 16 | 4096 | 2048 | 1.37 | 13.83 | 12.46 | 172% | 16.53 | 9.97 | +628% | 6.57 | 4.85–10.31 | 90.7% | 15.16 |
| 16 | 16384 | 2048 | 1.37 | 43.37 | 42.00 | 580% | 45.63 | 14.70 | +974% | 30.93 | 26.91–35.45 | 427% | 44.26 |
| 64 | 0 | 256 | 3.16 | 0.90 | 0.00 | 0% | 4.00 | 3.66 | +16% | 0.35 | 0.32–0.45 | 3.3% | 0.84 |
| 64 | 0 | 512 | 3.16 | 1.07 | 0.00 | 0% | 4.22 | 3.85 | +22% | 0.36 | 0.16–0.51 | 3.4% | 1.06 |
| 64 | 0 | 1024 | 3.16 | 1.64 | 0.00 | 0% | 4.97 | 4.58 | +45% | 0.38 | 0.15–0.65 | 3.6% | 1.81 |
| 64 | 0 | 2048 | 3.16 | 4.02 | 0.86 | 8.1% | 7.25 | 5.24 | +66% | 2.01 | 1.41–2.05 | 19.0% | 4.09 |
| 64 | 4096 | 256 | 3.16 | 2.44 | 0.00 | 0% | 5.68 | 5.04 | +59% | 0.64 | 0.47–1.26 | 6.0% | 2.52 |
| 64 | 4096 | 512 | 3.16 | 3.57 | 0.41 | 3.9% | 6.63 | 5.13 | +63% | 1.49 | 0.21–2.35 | 14.1% | 3.47 |
| 64 | 4096 | 1024 | 3.16 | 6.70 | 3.54 | 33.5% | 11.71 | 9.24 | +193% | 2.47 | 2.18–4.73 | 23.4% | 8.55 |
| 64 | 4096 | 2048 | 3.16 | 13.83 | 10.68 | 101% | 17.97 | 12.36 | +291% | 5.45 | 4.74–10.01 | 51.6% | 14.81 |
| 64 | 16384 | 512 | 3.16 | 11.07 | 7.91 | 74.9% | 13.90 | 12.86 | +307% | 1.00 | 0.37–7.53 | 9.5% | 10.74 |
| 64 | 16384 | 2048 | 3.16 | 43.37 | 40.21 | 381% | 49.50 | 25.03 | +692% | 25.55 | 18.35–32.42 | 242% | 46.34 |
| 128 | 0 | 512 | 5.60 | 1.07 | 0.00 | 0% | 6.58 | 6.41 | +15% | 0.17 | 0.16–0.47 | 1.1% | 0.98 |
| 128 | 0 | 2048 | 5.60 | 4.02 | 0.00 | 0% | 9.76 | 8.63 | +54% | 1.12 | 0.81–1.35 | 7.7% | 4.16 |
| 128 | 4096 | 512 | 5.60 | 3.57 | 0.00 | 0% | 8.98 | 8.14 | +45% | 0.85 | 0.16–1.86 | 5.8% | 3.39 |
| 128 | 4096 | 1024 | 5.60 | 6.70 | 1.11 | 7.6% | 13.19 | 10.15 | +81% | 3.04 | 2.08–4.14 | 20.8% | 7.60 |
| 128 | 4096 | 2048 | 5.60 | 13.83 | 8.24 | 56.2% | 19.72 | 11.11 | +99% | 8.61 | 5.78–9.49 | 58.7% | 14.12 |
| 128 | 16384 | 2048 | 5.60 | 43.37 | 37.77 | 258% | 52.05 | 28.31 | +406% | 23.69 | 21.91–25.98 | 162% | 46.46 |

- 完整 36×2 列（含 same-priority 與全部格點）在 `results/846488/summary.md`。
- same-priority 時 D(並行) 更大（decode 被延後到 prefill 之後），wait 相對較小。例如 bs=64、c=4096、n=2048：D(並行) 15.14、wait 1.59。

### 觀察

1. **並行 span ≈ D 單跑＋P 單跑**。例如 bs=64、c=0、n=512：span 4.22，D＋P＝4.23；bs=128、c=16k、n=2048：span 52.05，D＋P＝48.97。兩條 stream 並行在 attention 層級幾乎沒有重疊收益，長 context 時甚至更慢。
2. **並行時 decode attention 變慢 +15%～+1000%**，prefill 越長越嚴重。
   - priority 的效果不穩定：多數長 prefill 組 prio 比 same 輕（bs=64、c=4k、n=2048：+291% vs +379%），但有 4 組 prio 反而更慢。例如 bs=16、c=4096、n=512：4.71 vs 3.96；bs=64、c=16384、n=512：12.86 vs 9.59；bs=128、c=16384、n=512：15.88 vs 12.73。
   - 逐層是雙峰（`summary.md` 末表）：每層的並行 decode 要嘛接近單跑，要嘛接近 P_i（等 prefill 跑完）。n≥1024 時，same 的快層比例是 0%；prio 是 4%～50%，但 5 次重複間範圍很大（例如 0–77%）。
   - 所以並行 wait／D(並行) 的中位數不適合拿來排序 prio 與 same。判準用的 solo wait 很穩（±0.4%），不受影響。
3. **prefill FA3 kernel 是 `VarlenDynamicPersistentTileScheduler` 的 persistent kernel，grid＝(132,1,1)**（M4 的 ncu 記錄），即一個 CTA 佔一個 SM，佔滿全卡。
4. **短 context（c=0、n≤1024）時 solo wait 是 0～0.27 ms**，佔 decode 步 0%～3.7%。並行 wait 是 0.17～0.43 ms，佔 1%～6%。
5. **wait 的散布在 prio 下很大**（例如 0.21–1.96），same priority 窄得多，與觀察 2 的雙峰一致。

### 推論

- 觀察 2 的成因（推測）：觀察 3 指出 prefill CTA 不會讓出 SM，stream priority 只決定「待發 block 誰先」（S13 已看過跨程序版本）。decode 能不能在某一層拿到 SM，取決於它的 block 在 prefill CTA 佔滿全卡之前還是之後送達，這和雙峰一致。沒有拿 non-persistent prefill kernel 或 green context 做對照驗證。
- ARCH_PLAN 的 M3 判準（solo Σmax(P−D,0) ≥5%）在短 context 不成立，在長 context 成立。但長 context 下 A2 實際能省的是「wait」，不是 solo 值，而且 decode 本身被拖慢的量（D(並行) − D 單跑）比 wait 更大。
- 要讓 A2 有正收益，必須同時讓 prefill attention 讓出 SM（限 SM 或非 persistent）。這會把 S11 的「SM 變少」代價帶回來，所以沒有實作與量測就不能說有空間。

---

## M4 prefill kernel 的 HBM 流量（job 846452 hgpn013、846524／846525 hgpn022，n=3）

**重複。** 三次的 DRAM read 42.34～42.35 GB、write 5.59 GB、kernel 時間 40.10～40.34 ms（散布 0.6%）；四個讀入倍數三次完全相同（qkv 1.02、o 1.16、w13 1.06、w2 1.08）；三次的 expert 啟用相同（輸入相同、決定性）。下表取 846452。

- **權限。** 計算節點 `RmProfilingAdminOnly: 0`（登入節點是 1），ncu 可讀計數器（846437 先驗過）。
- **方法。**
  - 一次 2048-token prefill，c=0，只有一個 req，eager，`--disable-cuda-graph`。
  - 暖機 2 次後，第 3 次包在 NVTX range `vpm4` 內；每個模組另包 NVTX `L<i>:<module>`，ncu CSV 的 thread push/pop 欄位直接給出每個 kernel 屬於哪一層、哪個模組。
  - 量 `dram__bytes_read.sum`、`dram__bytes_write.sum`、`gpu__time_duration.sum`，48 層共 1,072 個 kernel。
- **ncu 預設。** `--cache-control all`：每個 kernel 前 flush L2，位元組是單一 kernel 的上限。`--clock-control base`：時間是 base clock 下的，只拿來看佔比，不和 M1 的毫秒比。
- **權重大小（layer 0，含 scale）。** qkv 10.49 MB、o 8.39 MB、gate 0.52 MB、experts 604.1 MB（128 個，每個 4.72 MB）。這次 prefill 每層平均啟用 106.7 個 expert（82～128）。

### 依模組（每層平均）

| 模組 | kernels | DRAM read MB | DRAM write MB | 時間 µs（base clk） | 時間佔比 | read BW GB/s |
|--|--:|--:|--:|--:|--:|--:|
| MoE experts | 8 | 688.9 | 110.3 | 476.9 | 57.1% | 1,445 |
| attention | 3 | 37.9 | 0.3 | 121.8 | 14.6% | 311 |
| o_proj | 2 | 34.9 | 5.2 | 104.0 | 12.5% | 336 |
| qkv_proj | 2 | 23.3 | 0.6 | 63.1 | 7.6% | 369 |
| 其他（norm、qk-norm、rope／KV store） | 4 | 74.4 | 0.1 | 47.6 | 5.7% | 1,562 |
| router gate | 1 | 8.9 | 0.0 | 9.6 | 1.1% | 934 |
| 合計 48 層 | 1,072 | 42.35 GB | 5.59 GB | 40.10 ms | | 平均約 1.06 TB/s |

### 前幾大 kernel（每層）

| 模組 | kernel | read MB | write MB | µs | 佔比 |
|--|--|--:|--:|--:|--:|
| experts | `fused_moe_kernel`（w13＋w2 各一） | 537.7 | 99.9 | 403.2 | 48.3% |
| o | `deep_gemm::sm90_fp8_gemm_1d2d_impl` | 18.1 | 5.2 | 95.0 | 11.4% |
| attn | FA3 `FlashAttnFwdSm90`（persistent，grid 132） | 21.1 | 0.2 | 94.1 | 11.3% |
| qkv | `deep_gemm::sm90_fp8_gemm_1d2d_impl` | 14.9 | 0.6 | 57.1 | 6.8% |
| attn | `at::elementwise_kernel`（KV copy） | 16.8 | 0.2 | 23.4 | 2.8% |
| 其他 | `fused_add_rmsnorm` ×2 | 33.2 | 0.0 | 19.8 | 2.4% |
| experts | `moe_sum_reduce` | 67.1 | 1.4 | 19.5 | 2.3% |
| experts | `act_and_mul` | 50.3 | 8.9 | 19.0 | 2.3% |

### GEMM 實際讀了幾倍權重

| GEMM | DRAM read | 權重（以啟用的 expert 計） | 讀入倍數 |
|--|--:|--:|--:|
| qkv（扣 FP8 activation 4.19 MB） | 14.88 MB | 10.49 MB | **1.02×** |
| o（扣 FP8 activation 8.39 MB） | 18.12 MB | 8.39 MB | **1.16×** |
| MoE w13（含 gather 的 activation） | 中位數 1.06 × 啟用 expert 的 w13 | 106.7 × 3.15 MB | **1.06×**（1.05～1.08） |
| MoE w2 | | 106.7 × 1.57 MB | **1.08×**（1.07～1.11） |

### 觀察與推論

- **觀察。** 2048-token prefill 的 GEMM 幾乎每個權重只讀一次。
- **頻寬。** 上表「read BW」用的是 ncu base clock 下的時間，只看相對大小。改用 boost clock 下的 M1 時間：bs=16、n=2048 的 MoE 是 20.59 ms，即 429 µs／層，配 ncu 每層 689 MB 讀，約 1.6 TB/s。整步 33.47 ms 配全部 47.9 GB 讀寫，約 1.4 TB/s。兩者都約為 H200 峰值 4.8 TB/s 的 1/3；decode 只有 16 個 req，可忽略。位元組是 L2 flush 後的上限。
- **推論（A5(a)）。** 以 multicast／cluster 減少 prefill GEMM 的 HBM 讀取，最多只省 MoE 的 6%～8% 與 o_proj 的 16%，即每層約 35 MB／870 MB ≈ 4%。prefill 不是頻寬綁，平均約用峰值 30% 的 HBM 頻寬。依這兩點，A5(a) 對「降低 prefill 對 decode 的干擾」空間很小。這是推論，干擾本身沒有用頻寬控制實驗驗證；S11 的 +4.4 ms 干擾在這次量測中沒有拆到頻寬層級。
- **推論（A4）。** A4 的位元組空間在 MoE：M1-c 的「混批次省下」19%～45% 的 expert 權重讀取，是「分開跑」與「混批次」的差。chunked prefill 已拿到這塊，A4 的增量價值只在於不做層同步也拿到它。dense GEMM（qkv／o）每層只有 19 MB，可忽略。

---

## 限制

- **只代表低 duty cycle。** microbench 全程 SM 1,980 MHz、功耗中位數 142 W。S9 的持續負載會撞 690 W 而降頻，屆時 GEMM 與 attention 的比例可能不同。

- **dense 對照用 Qwen3-8B-FP8**（Qwen3-4B 不在 cache）。只做了 M1 與 attention 拆解，沒做 M2～M4。
- **production 基準。** graph DECODE 的計時含 CPU 端 replay 準備，eager extend-1 與它的 2 ms 差沒有拆（M1 觀察 4）。
- **M3 不是完整 A1 實作。** M3 是 attention-only 重放：沒有線性層，層與層之間沒有其他工作。用一般 stream，不是 green context。
- **expert 覆蓋。** 用的是技術文件文字，與 ShareGPT 類對話的路由分布可能不同；random-ids 對照的覆蓋較高。
- **M4 只量一個工作點**（2048-token、c=0 的 prefill），重複 3 次。
- **node。** 846452（M4）與作廢的 846451 同時在 hgpn013 的不同 GPU 上；846488 在 hgpn001 單獨跑。

## SU

15 個 job（含取消），全部 billing=4。用 sacct 的 billing × elapsed × 5 計算，合計 **約 19.7 SU**：
- 第一批 10.9：846437 1.33、846451 1.70、846452 1.10、846469 0.33、846479 1.24、846488 2.91、846524 1.14、846525 1.13，其餘 <0.05。
- 續作 8.8：846587 0.63、846588 0.82、846598 2.77、846599 2.03、846615 2.51。

---

## 續作：dense 對照與 M1 人為因素拆解（2026-11-23 晚）

- **環境。** /work 在下載 Qwen3-8B-FP8（8.9 GB，`/work/$USER/models/Qwen3-8B-FP8`，36 層，hidden 4096，32 q／8 kv heads，block FP8）後是 9.4G，coordinator 准許照投；每個 job 寫入 <3 MB，量測期間維持 9.4G。
- **新模式。** `pdm.py --vp-mode art／m1art／moecfg`；分析 `src/pd/pdm_art.py`。
- **smoke。** 846587（30B art）、846588（8B m1art）兩個都通過。

| job | 節點 | 內容 |
|---|---|---|
| 846598 | hgpn007 | 30B `art`：attention fused vs split；MoE 重放（作廢，見 C） |
| 846599 | hgpn007 | 8B `m1art`：M1＋graph DECODE 基準＋attention fused vs split |
| 846615 | hgpn001 | 30B `moecfg`：完整 forward 內強制 MoE config（未另跑 smoke，與 M1 共用已驗證的計時路徑） |

- hgpn007 在 10-30 曾有 HW power brake，這兩趟閒置 reasons=0x1，量測期間 SM 全為 1,980 MHz、reasons=0，判定健康。
- 30B 的 D 單跑（bs=128 5.58 ms）與 hgpn001 上的 M3（5.60）一致。
- 各點 5 次中位數，範圍都 <1%（下列例外會標出）。

### A. dense Qwen3-8B-FP8 的 M1（846599）

| bs | graph DECODE（production） | eager n=0 | +5%（整步） | +10%（整步） | +5%（只算線性） | +10%（只算線性） | 換算免費 prefill（只算線性，5%／10%） |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 16 | 5.06 | 6.17 | 32 | 32 | 32 | 32 | 5.2k／5.2k tok/s |
| 64 | 7.74 | 9.02 | <16 | <16 | <16 | <16 | 0 |
| 128 | 13.81 | 15.05 | 64 | 64 | 128 | 256 | 9.0k／15.9k tok/s |

FFN（gate_up＋down，36 層）依總 token 數 M＝bs＋n 的時間（ms）：

| M | 16–64 | 80 | 96 | 128 | 144 | 160 | 192 | 256 | 272 | 320 | 384 | 528 | 1040 | 2064 |
|--|--|--|--|--|--|--|--|--|--|--|--|--|--|--|
| FFN | 2.02–2.03 | 4.33 | 4.22 | 4.20 | 2.96 | 2.93 | 2.91 | 3.20 | 5.22 | 4.98 | 4.45 | 7.20 | 11.65 | 20.17 |

**觀察。**
- dense 的 FFN 時間不隨 M 單調：M=65～128 比 M=144～256 慢約 40%。dense 的「轉折點」幾乎完全由這個跳階決定。
  - bs=64（M=64）只要加 16 token，就跨進慢區：+28.7%。
  - bs=128（M=128）加 16 token 反而離開慢區，整步 −4.3%。
- 每 token 邊際成本：n≥512 約 11～15 µs，與 30B 相同量級。

**推論（未驗證）。** 這是 DeepGEMM 依 M 選 block／SM 切法的人為因素，不是物理：同一個權重讀量下，M=144 比 M=128 快 30%。若照下限包絡（約 2.0→3.2 ms，M 16→256），dense 每步可多帶約 200 個 token 而 FFN 只 +1.2 ms。這要用 GEMM config 掃描確認，沒有做。

### B. 混批次 attention：fused vs 拆開算（30B 846598、8B 846599）

- **fused。** 混批次的一個 FA3 extend 呼叫：`max_seqlen_q`＝n，沒有 scheduler_metadata，`num_splits=0` 交給 runtime。
- **split。** decode 列走 DECODE 路徑（`max_seqlen_q=1`，帶 scheduler_metadata）＋prefill 列走 prefill-only extend，同一 stream 先後執行。
- **D。** decode 單跑。

30B（48 層，ms）：

| bs | n | D | fused | fused−D | split | **split−D（拆開後的混批次 attention 增量）** | fused−split |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 16 | 16 | 1.36 | 1.59 | +0.22 | 2.04 | **+0.68** | −0.46 |
| 16 | 256 | 1.37 | 2.39 | +1.02 | 2.18 | **+0.82** | +0.20 |
| 16 | 512 | 1.36 | 1.96 | +0.60 | 2.41 | **+1.05** | −0.45 |
| 16 | 2048 | 1.38 | 4.74 | +3.36 | 5.34 | **+3.96** | −0.60 |
| 64 | 16 | 3.14 | 3.69 | +0.55 | 3.85 | **+0.71** | −0.16 |
| 64 | 128 | 3.14 | 4.79 | +1.65 | 3.92 | **+0.78** | +0.87 |
| 64 | 256 | 3.15 | 5.97 | +2.83 | 4.02 | **+0.87** | +1.95 |
| 64 | 512 | 3.16 | 3.86 | +0.71 | 4.26 | **+1.10** | −0.40 |
| 64 | 2048 | 3.15 | 6.92 | +3.77 | 7.20 | **+4.05** | −0.28 |
| 128 | 16 | 5.58 | 6.60 | +1.02 | 6.29 | **+0.72** | +0.31 |
| 128 | 64 | 5.57 | 7.50 | +1.93 | 6.32 | **+0.75** | +1.17 |
| 128 | 128 | 5.58 | 8.62 | +3.03 | 6.35 | **+0.77** | +2.26 |
| 128 | 256 | 5.59 | 10.80 | +5.21 | 6.47 | **+0.88** | +4.33 |
| 128 | 512 | 5.58 | 6.50 | +0.92 | 6.68 | **+1.10** | −0.18 |
| 128 | 2048 | 5.58 | 9.49 | +3.91 | 9.63 | **+4.05** | −0.14 |

8B（36 層）同型。split−D：n≤128 時 +0.46～0.59，n=2048 時 +3.13。fused−split 最大 +3.60（bs=128、n=256），n≥512 時在 ±0.35 以內。全表見 `results/846599/summary.md`、`results/846598/summary.md`。

**觀察。**
- 混批次確實把 decode 列當 extend 算，但 kernel 是同一支 `FlashAttnFwdSm90`。差別在 split-KV 的 combine。
  - fused 在 n=16～256 時多出很大的 `FlashAttnFwdCombine`。30B 第 0 層：bs=128、n=256 是 117 µs（D 是 1.7 µs），bs=64、n=256 是 63 µs。
  - n≥512 時 fused 完全沒有 combine kernel，時間回到 ≤ split。
  - 這解釋了 M1 的「n=16 就 +0.81 ms」（bs=128 fused−D 為 +1.02）與「n=256 比 n=512 慢」。
- 拆開算時，n≤128 的 attention 增量是固定約 0.7 ms／48 層（約 15 µs／層）。這是 prefill-only 呼叫本身的 store＋prepare＋kernel，不是 decode 列變慢；n=2048 時是 4 ms。
- bs=16 且 n 小時，fused 反而比 split 便宜（−0.46）：少一次呼叫的固定成本。

**推論。**
- M1 小 n 的 attention 增量大多是可調的實作人為因素：mixed 路徑沒有帶 scheduler_metadata，num_splits 依 `max_seqlen_q` 決定。拆開算或把 num_splits 修正後即可消除。
- 原始碼層面是哪個 heuristic 造成，沒有追。

### C. MoE 增量：config／padding vs expert 覆蓋（30B 846615）

- **846598 的 MoE 重放作廢。** decode-only bs=128 重放只量到 3.82 ms，但 48 層要讀約 22 GB 的 expert 權重，換算 >5.8 TB/s，超過 HBM 峰值。M1 同段是 8.13 ms。重放的 event 漏掉了部分工作，原因未查。
- **改用 846615。** 在完整 forward 內量 MoE 段（M1 的路徑），同一批 token 跑兩次：預設 config（依 M＝bs＋n 選），以及用 `override_config` 強制成 decode-only（M＝bs）時選的 config。三個 bs 的 decode-only 都是 BLOCK_SIZE_M=16。

| bs | n | BLOCK_M（預設） | MoE 預設 | MoE 強制 decode config | MoE n=0 | 覆蓋＋token 增量（強制 − n=0） | config 增量（預設 − 強制） |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 16 | 16 | 16 | 5.93 | 5.95 | 5.13 | +0.82 | −0.03 |
| 16 | 128 | 16 | 7.41 | 7.39 | 5.13 | +2.26 | +0.03 |
| 16 | 256 | 64 | 8.80 | 9.38 | 5.13 | +4.25 | −0.57 |
| 16 | 2048 | 64 | 20.45 | 34.14 | 5.13 | +29.01 | −13.68 |
| 64 | 16 | 16 | 7.28 | 7.28 | 6.72 | +0.56 | +0.00 |
| 64 | 128 | 16 | 8.53 | 8.47 | 6.72 | +1.76 | +0.06 |
| 64 | 256 | 64 | 9.25 | 10.01 | 6.72 | +3.29 | −0.76 |
| 64 | 2048 | 64 | 20.75 | 35.18 | 6.72 | +28.47 | −14.43 |
| 128 | 16 | 16 | 8.49 | 8.50 | 8.17 | +0.33 | −0.01 |
| 128 | 64 | 16 | 9.03 | 9.01 | 8.17 | +0.84 | +0.02 |
| 128 | 128 | 64 | 9.54 | 9.81 | 8.17 | +1.64 | −0.27 |
| 128 | 512 | 64 | 11.50 | 14.77 | 8.17 | +6.60 | −3.27 |
| 128 | 2048 | 64 | 21.56 | 37.79 | 8.17 | +29.62 | −16.23 |

完整 21 點見 `results/846615/moecfg.jsonl`，5 次範圍 <0.3%。

**觀察。**
- **config 不變的區間**（bs=128 n≤64，bs=16／64 n≤128）：config／padding 佔 MoE 增量的 **0%**（±0.06 ms）。增量全部來自 expert 覆蓋與多出的 token，即物理成本。
  - bs=128、n=16：新增 expert +3%、token +12.5%，MoE +0.33 ms（+4%）。
- **BLOCK_SIZE_M 跳到 64 的區間**：預設 config 比強制用 decode config 快 0.27～16 ms。換 config 是在幫忙，不是人為加成本。
  - 雖然 BLOCK_M=64 的 padding 列數多 2～4 倍（例如 bs=128、n=128：7,313 vs 3,057 列，實際 2,048），還是比較快。

**推論。** MoE 的增量是物理的，不是可調的 config 人為因素。仍有一個未測的可能：用的是 triton 3.2.0 的 fallback 表，沒有 3.7.1 的 tuned 檔、down 也沒有專用檔，重新 tune 可能再降一些。

### D. 修正人為因素後的轉折點估計

估計式：A1／A2 型的一步 ≈ step(0)＋線性層增量（M1）＋拆開算的 attention 增量（split−D）。

| 模型 | bs | n=16 | 32 | 64 | 128 | 256 | +5% 轉折 | +10% 轉折 | 換算免費 prefill（10%） |
|--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 30B | 16 | +16.0% | +19.1% | +25.4% | +37.4% | +55.6% | <16 | <16 | 0 |
| 30B | 64 | +10.2% | +11.7% | +13.7% | +21.3% | +30.6% | <16 | <16 | 0 |
| 30B | 128 | +6.8% | +8.2% | +9.8% | +12.7% | +19.1% | <16 | 64 | 約 3.4k tok/s |
| 8B | 16 | +7.9% | +8.4% | +48.7% | +31.8% | +79.9% | <16 | 32 | 約 4.7k tok/s |
| 8B | 64 | +32.5% | +31.7% | +31.8% | +21.6% | +52.0% | <16 | <16 | 0（FFN 跳階） |
| 8B | 128 | −3.0% | −2.8% | −2.4% | −1.2% | +11.4% | 128 | 128 | 約 7.7k tok/s |

**結論。**
- **30B：** 去掉 attention 人為因素後，免費 token 仍然 <16，10% 預算下最多 64（bs=128）。拆開算時 prefill attention 每層約 15 µs 的固定成本，在小 n 時就佔掉 4%（bs=128）到 8%（bs=16）。原結論「A2 前提不成立」不變。
- **8B：** 轉折點被 DeepGEMM 的 M 跳階主導。bs=128 的 128 token（7.7～8.1k tok/s）是跳階「幫忙」的結果，不能當物理上限。
- **兩者都差 S12 負載需求的 41k tok/s 5 倍以上。**

---

## A1 前置：green context 切 SM 的 attention 並行（job 846870 hgpn018，2026-11-23）

方法沿用 M3 的 attention 重放（30B，decode context 1536，48 層，分段 queue-ahead，5 次中位數；span 的重複散布中位數 0.7%）。

- **SM 切法。** prefill 與 decode 各放一條 green-context stream（`vp_gc.so`：H200 切成 15 組 8-SM＋剩餘 12 SM）。
  - decode 取 0..K-1 組，K=4／6／8，即 32／48／64 SM；prefill 取其餘，即 100／84／68 SM。
  - SM 探針確認 stream 確實只跑在那些 SM 上。
- **對照。** 整卡（full）：decode 高優先權 stream＋prefill 一般 stream。
- **量的東西。** 層同步 span、並行時的 decode attention，以及相對「D 單跑＋P 單跑（整卡）」省下的時間。

| bs | c | n | D＋P 單跑（整卡） | span 整卡 | span gc32／gc48／gc64 | 最佳節省 | 並行時 D：整卡／gc32／gc48／gc64（D 整卡單跑） |
|--:|--:|--:|--:|--:|--|--:|--|
| 16 | 0 | 512 | 2.60 | 2.26 | 3.33／2.70／2.23 | +0.37（14%） | 1.83／3.09／2.47／2.02（1.39） |
| 16 | 4096 | 2048 | 15.30 | 14.89 | 19.79／22.65／26.04 | +0.41（3%） | 7.11／3.27／2.65／2.22（1.39） |
| 16 | 16384 | 2048 | 44.52 | 44.10 | 62.47／72.75／82.73 | +0.43（1%） | 19.83／3.23／2.59／2.15（1.39） |
| 64 | 0 | 512 | 4.39 | 4.07 | 8.14／6.22／4.95 | +0.32（7%） | 3.53／7.94／5.98／4.77（3.17） |
| 64 | 0 | 2048 | 7.30 | 7.03 | 8.56／6.91／7.71 | +0.38（5%） | 5.63／8.34／6.42／5.16（3.17） |
| 64 | 4096 | 2048 | 17.08 | 16.67 | 20.02／22.96／26.35 | +0.42（2%） | 9.76／8.62／6.55／5.11（3.17） |
| 128 | 0 | 2048 | 9.73 | 9.58 | 15.10／10.87／9.04 | +0.69（7%） | 8.76／14.92／10.63／8.82（5.61） |
| 128 | 16384 | 2048 | 48.75 | 48.28 | 62.91／73.21／83.32 | +0.46（1%） | 26.62／15.37／10.88／8.87（5.61） |

完整 15 組與單跑表見 `results/a0/pqd_846870/summary.md`（`src/pd/pdm_gc.py`）。

單跑，在 green context 裡：
- decode：bs=128 在 32／48／64 SM 上是 14.19／9.90／8.03 ms，整卡 5.61。
- prefill：c=4096、n=2048 在 100／84／68 SM 上是 19.22／22.26／25.60 ms，整卡 13.91。

**觀察。**
1. **FA3 persistent kernel 在 green context 下 grid 不跟著縮。** prefill 與 decode 都仍是 `grid=(132,1,1)`（profiler 記錄）。prefill 在 100 SM 上慢 38%（SM 比 1.32），在 84 與 68 SM 上幾乎一樣慢（c=4096、n=1024：12.46 vs 12.58 ms），與 132 個 CTA 在少於 132 個 SM 上要跑兩波的 wave 量化一致。
2. **green context 給了 decode 隔離。** 並行時 decode attention 等於它在 K 個 SM 上單跑的時間，例如 bs=16、c=16k：gc64 是 2.15 ms，整卡是 19.83 ms。但 decode 本身因 SM 變少慢 1.4～2.5 倍。
3. **層同步 span 永遠是整卡最好。** 所有 15 組中，「最佳節省」都來自整卡；相對兩邊單跑相加只省 0.3～0.7 ms（1%～14%）。green context 的 span 比整卡長 0%～90%（大多是 prefill 在少 SM 上的 wave 量化）。

**推論。**
- 單卡上，A1（層同步＋attention 兩 stream 並行）用 green context 沒有收益，用整卡 priority 只省約 1%～7%。
- green context 的價值只在 A2 這種「decode 不等 prefill」的結構：decode attention 可穩定在 K SM 上的時間（bs=128、gc64 是 8.9 ms vs 整卡並行 9～27 ms），代價是 decode 本身變慢。
- 要讓 prefill 在少 SM 上不吃 wave 量化，需要讓 FA3 的 persistent grid 依可用 SM 數設定（目前取整卡 SM 數），這要改 kernel 呼叫端，沒有做。

## A1 前置：FA3 混批次修補的正確性與速度（job 846871 hgpn022）

- **修補內容。** 混批次的 attention 改用 `num_splits=1`，即 `src/pd/fa3fix/sitecustomize.py`。
- **比較方式。** 30B、同一個混批次 batch（decode context 1536），比較預設與 `num_splits=1`：attention 48 層的時間、layer 0 的 attention 輸出差，以及整個 forward 的 logits 差。5 次中位數。

| bs | n | 預設 | num_splits=1 | Δ | attn 輸出 maxabs | argmax 一致 | logit maxabs |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 16 | 16 | 1.61 | 1.83 | +0.23 | 9.8e-4 | 17/17 | 1.31 |
| 16 | 256 | 2.39 | 1.90 | −0.49 | 2.0e-3 | 17/17 | 1.31 |
| 16 | 512 | 1.94 | 1.94 | 0.00 | 0 | 17/17 | 0 |
| 64 | 16 | 3.70 | 3.53 | −0.18 | 0 | 65/65 | 0 |
| 64 | 256 | 5.99 | 3.66 | −2.34 | 0 | 65/65 | 0 |
| 128 | 16 | 6.61 | 6.25 | −0.36 | 0 | 129/129 | 0 |
| 128 | 128 | 8.62 | 6.29 | −2.33 | 0 | 129/129 | 0 |
| 128 | 256 | 10.81 | 6.31 | −4.50 | 0 | 129/129 | 0 |
| 128 | 2048 | 9.51 | 9.51 | 0.00 | 0 | 129/129 | 0 |

全 21 點見 `results/a0/pqe_846871/summary.md`。

**觀察。**
- bs≥64 時修補省 0.18～4.5 ms（n=16～256），而且輸出**逐位元相同**（maxabs 0）。
- bs=16 時 n≤64 反而慢 0.1～0.23 ms，logits 也不是逐位元相同（maxabs 1.31，argmax 仍一致）。
- n≥512 時預設本來就不 split，修補前後相同。

**處置。** serving 臂 `mixfix2048` 的修補改成只在 batch 至少有 32 個 1-token 列時套用（`VP_FA3_MIN_DEC=32`），落在已驗證逐位元相同的區間；bs=16 的情況不套用。serving 層的逐 token 驗證見 `pd/A0.md`（a0id job）。

## A1 前置（續）：分區感知的 launch 大小（job 847077 hgpn003；smoke 846967）

coordinator 要求的兩件事：green context 內 FA3 prefill（persistent）與 DeepGEMM 實際 launch 的 grid；以及把 prefill 側 grid 限到分區大小的臂。

- **限制方式。** FA3 用 `sm_margin = 132 − 分區 SM 數`，wrapper 注入到 `flash_attn_with_kvcache`（SGLang backend 本身不傳這個參數）。DeepGEMM 用 `deep_gemm.set_num_sms(分區 SM 數)`，即 SGLang TBO 在 prefill 用的同一個接口（`configure_deep_gemm_num_sms`）。
- **prefill 側工作。** FA3 prefill attention，(c, n) ∈ {(0,512), (0,2048), (4096,2048)}；或 DeepGEMM FP8 GEMM（layer o_proj，n ∈ {512, 2048} token）。
- **decode 側。** FA3 decode attention，bs 16／64／128。
- **測量。** 48 層層同步，分段 queue-ahead，5 次中位數；760 筆全部有效。
- **工具。** `src/pd/pdm.py --vp-mode gc2`、`src/pd/pdm_gc2.py`；全表見 `results/a0/pqg_847077/summary.md`。

**(1) grid 是否仍以整卡 132 計（profiler 記錄，layer 0）。**
- 是。預設時 FA3 prefill 與 DeepGEMM 在 100／84／68 SM 的分區裡都 launch `grid=132`。
- 限制後分別變成 100／84／68。兩個接口都確實生效。

**(2) prefill 側單跑（48 層，ms）：不限 → 限到分區。**

| 工作 | 整卡 | prefill 100 SM | prefill 84 SM | prefill 68 SM |
|--|--:|--|--|--|
| FA3 prefill (0, 512) | 1.24 | 1.38 → 1.32（−4%） | 1.45 → 1.36（−6%） | 1.49 → 1.25（−16%） |
| FA3 prefill (0, 2048) | 4.13 | 5.87 → 5.16（−12%） | 6.33 → 5.89（−7%） | 6.86 → 6.92（+1%） |
| FA3 prefill (4096, 2048) | 13.77 | 19.37 → 19.10（−1%） | 22.24 → 22.28（0%） | 25.37 → 25.27（0%） |
| DeepGEMM o_proj 512 | 0.94 | 1.39 → 0.99（−29%） | 1.40 → 1.15（−17%） | 1.40 → 1.08（−23%） |
| DeepGEMM o_proj 2048 | 4.47 | 7.33 → **2.40（−67%）** | 7.20 → 6.51（−10%） | 7.11 → 7.19（+1%） |

**(3) 並行（層同步）時 decode attention 與 span（ms）。** 以 bs=64 為例；D 是並行時的 decode attention，[ ] 內是 decode 在該分區單跑。

| prefill 工作 | 整卡 span／D | gc32：span 不限→限／D 不限→限 [單跑] | gc48 | gc64 |
|--|--|--|--|--|
| FA3 (0, 2048) | 7.08／5.72 | 8.61→8.56／8.38→8.37 [7.62] | 6.98→6.74／6.46→6.49 [5.74] | 7.72→7.61／5.18→5.15 [4.49] |
| FA3 (4096, 2048) | 16.51／9.53 | 20.05→19.79／8.56→8.55 [7.62] | 22.97→23.00／6.56→6.58 [5.74] | 26.33→26.18／5.18→5.10 [4.49] |
| GEMM 2048 | 7.51／5.32 | 9.24→8.56／9.06→8.38 [7.62] | 8.12→7.29／6.78→6.68 [5.74] | 8.48→8.45／5.49→5.39 [4.49] |

**觀察。**
- **限制 grid 對 decode 幾乎沒影響。** 限與不限的並行 D 相差 ≤0.7 ms。decode 本來就被 green context 隔離，比它在該分區單跑只多 0.4～1.5 ms（共用頻寬與 L2）。
- **span 的改善只來自 prefill 側自己變快**（最多 −0.85 ms，gc48、GEMM 2048）。所有 15×3 組裡，span 仍以整卡（不切 SM）最短或打平。
- **限制 grid 對 prefill 的效果不單調。** FA3 −16%～+1%；DeepGEMM −67%～+1%。

**推論。**
- 限制 persistent grid 能消掉 green context 下的部分 wave 量化，但 prefill 在較少 SM 上本來就慢（例如 FA3 (4096,2048) 在 100 SM 上是 19.1 vs 整卡 13.8）。
- 單卡層同步的 A1 仍沒有正收益；這個接口的價值在「prefill 必須讓出 SM」的設計（A2）裡讓 prefill 少損失一點。
- 「DeepGEMM 2048 在 100 SM 上比整卡快」引出下一節。

## DeepGEMM num_sms 掃描：整卡預設會挑到很差的設定（job 847203 hgpn002）

- **方法。** 整卡，不用 green context。對 48 層的 qkv_proj（N=5120, K=2048）與 o_proj（N=2048, K=4096），在 M＝128～8192 token 下用 `deep_gemm.set_num_sms` 掃 132～66（5 次中位數）。
- **工具。** `--vp-mode dgsms`；全表見 `results/a0/pqi_847203/summary.md`。

| M | o_proj 132（預設） | o_proj 最佳 | qkv 132（預設） | qkv 最佳 |
|--:|--:|--|--:|--|
| 512 | 0.62 | 0.62（128） | 0.75 | 0.73（128） |
| 1024 | 0.85 | 0.85（128） | 1.02 | 1.02（128） |
| **2048** | **4.15** | **1.83（104，−56%）** | 2.25 | 2.06（112，−8%） |
| 4096 | 3.10 | 3.09（128） | 3.55 | 3.54（128） |
| 8192 | 5.91 | 5.89（128） | 6.97 | 6.95（128） |

**觀察。**
- o_proj 在 M=2048 時，預設設定比 M=4096 還慢（4.15 vs 3.10 ms）；設 num_sms=104 降到 1.83 ms。
- num_sms ≤96 時大多數 M 都慢 2～4 倍，是另一個跳階。

**推論與影響。**
- 這是 DeepGEMM 依 M 與 num_sms 選 block 設定的人為因素，與 8B dense FFN 的 M 跳階（「續作 A」）同類。
- A0 的負載 (a) 是 2048-token prompt；chunk≥2048 時 prefill 的 o_proj 正好落在 M≈2048。chunked 與 pd_prio 兩種臂都受影響（對稱）。
- 若要讓 baseline 最強，應該兩臂一起套一個依 M 覆寫 num_sms 的修補，再跑一輪。這次沒做，列為待辦。

## X1：HBM 頻寬對 SM 數，一般 load vs TMA（job 847237 hgpn002；smoke 847155）

- **工具。** `src/pd/x1bw.cu`（sm_90a）。
- **SM 限制。** green context 從 8-SM 組（`cuDevSmResourceSplitByCount`）組出 8～120 SM；132 是整卡。
- **兩種 kernel。**
  - (a) 一般 128-bit LDG（`__ldcs`）：掃 blocks/SM 1～8、threads 256～1024、每 thread 1～8 筆獨立 load。
  - (b) TMA bulk：一個 thread 發 `cp.async.bulk` global→shared（mbarrier complete_tx），掃 chunk 8～32 KB、2～8 段 pipeline、blocks/SM 1～2；消費端每 thread 只讀一個 word。
- **測量。** 每個 SM 數先用 512 MB 搜最佳設定，再用 4 GB 對最佳設定量 3 次（L2 50 MB，不影響）。
- **分析。** `src/pd/x1_an.py`；全表見 `results/a0/x1_847237/summary.md`。

| SM | LDG GB/s | TMA GB/s | LDG／TMA 佔峰值 |
|--:|--:|--:|--:|
| 8 | 1,244 | 1,280 | 27%／28% |
| 16 | 2,464 | 2,538 | 54%／55% |
| 24 | 3,592 | 3,750 | 78%／82% |
| 32 | 3,387 | 3,389 | 74%／74% |
| 48 | 4,503 | 4,555 | 98%／99% |
| 64 | 4,511 | 4,570 | 98%／100% |
| 96 | 4,252 | 4,303 | 93%／94% |
| 120 | 4,404 | 4,443 | 96%／97% |
| 132 | 4,538 | 4,585 | 99%／100% |

- 峰值 4,585 GB/s。3 次重複範圍 <1%。
- 達 80% 峰值所需最少 SM：LDG 48，TMA 24。達 90%：兩者都是 48。

**同樣 SM 限制下的真實 decode kernel。** 30B、DECODE 路徑 eager、context 1536、48 層、5 次中位數（job 847238 hgpn002；smoke 847167）。

| SM | bs=128 fused_moe | vs 整卡 | bs=128 FA3 decode | vs 整卡 | bs=64 fused_moe | bs=64 FA3 decode |
|--:|--:|--:|--:|--:|--:|--:|
| 32 | 16.30 | +92% | 14.57 | +154% | 13.55（+74%） | 7.76（+139%） |
| 48 | 12.12 | +43% | 10.05 | +75% | 10.43（+34%） | 5.83（+80%） |
| 64 | 10.43 | **+23%** | 8.18 | **+43%** | 9.16（+17%） | 4.55（+40%） |
| 96 | 9.09 | +7% | 6.75 | +18% | 8.10（+4%） | 3.77（+16%） |
| 132 | 8.50 | — | 5.74 | — | 7.81 | 3.24 |

**觀察。**
1. 純串流讀在 48 SM 就到峰值 98%～99%。TMA 在少 SM 時略高（24 SM 時 82% vs 78%），48 SM 以上兩者相同（差 ≤1.5%）。
2. 曲線不單調：32 SM 低於 24 SM，96 SM 低於 64 SM，3 次重複一致。8-SM 組的編號與 GPC 的對應不均勻，與 M10 的「每 GPC 頻寬上限」一致（推論，沒有逐 GPC 拆）。
3. 真實 decode kernel 在 64 SM 上仍慢 23%（MoE）／43%（FA3 decode），96 SM 時還有 +7%／+18%。這與 S11 的「decode 釘在 64 SM 慢 +29%」同量級；S11 是整步，MoE 與 attention 混合。

**推論。**
- decode 變慢不是因為 64 SM 拉不到 HBM 頻寬（串流讀 48 SM 就飽和），而是 kernel 本身在少 SM 上延遲與並行度不夠：FA3 decode 的 tile 數、fused_moe 的 block 數，以及每 SM 能同時掛的 outstanding load。
- 所以「給 decode 一半 SM 就夠吃滿頻寬」對真實 kernel 不成立。
- TMA 對純頻寬沒有額外上限；它的價值只在少 SM 時用較少 thread 撐住頻寬（24 SM 時 +4%）。

## X2：同一個 expert 被兩個 fused_moe kernel 連續使用時，第二次會不會吃到 L2（job 847406 hgpn008；先前 847214／847296）

- **工具。** `src/pd/x2_l2.py`：Qwen3-30B-A3B 的 MoE 形狀，E=128、hidden 2048、intermediate 768、FP8 block 128、top-8，隨機 FP8 權重；直接呼叫 SGLang 的 `fused_moe`（triton）。
- **kernel 1（decode 列）。** 128 token，top-8 路由到 expert 0..97，共 98 個，與實測 bs=128 decode 相同。
- **kernel 2（prefill 列）。** P token 只路由到 kernel 1 用過的子集 S，|S| ∈ {1, 4, 8, 16}，每個 expert 的 w13＋w2 是 4.72 MB。S 取 kernel 1 處理順序的最後（last）或最前（first）。
- **情境。** 都先 flush L2（寫 256 MB）：
  - cold：只跑 kernel 2。
  - after_dec：kernel 1 → kernel 2。
  - after_gemm：kernel 1 → bf16 GEMM [2048×4096]×[4096×2048]（模擬 prefill GEMM）→ kernel 2。
  - after_stream：kernel 1 → 256 MB device copy（模擬 prefill attention 的串流）→ kernel 2。
  - repeat_k2：kernel 2 → kernel 2，**正對照**。

**量法驗證。**
- 第一版用 ncu 預設的 kernel replay（加 `--cache-control none`）。連正對照（k=1，只有 4.7 MB）都顯示第二次照樣從 DRAM 讀滿，表示 kernel replay 會在 kernel 之間弄髒 L2，那組數據作廢。
- 改用 `--replay-mode application`（每個 pass 重跑整個程式，L2 狀態自然）。正對照 k≤4 時 DRAM 讀 0 MB，量法成立。
- 另用 torch.profiler 量 kernel 時間，不會干擾 L2。

**ncu（application replay，P=16），kernel 2 的 DRAM 讀量（MB）。** 預期的權重量：up 為 k×3.15，down 為 k×1.57。

| k | 位置 | cold up／down | after_dec up／down | after_gemm up／down | after_stream up／down | repeat_k2 up／down |
|--:|--|--|--|--|--|--|
| 1 | last | 3.16／1.59 | 3.15／**0.00** | 3.16／1.59 | 3.15／1.58 | 0.00／0.00 |
| 1 | first | 3.16／1.59 | 3.15／1.58 | 3.16／1.58 | 3.15／1.58 | 0.00／0.00 |
| 4 | last | 12.60／6.31 | 12.59／**0.47** | 12.60／6.30 | 12.59／6.30 | 0.00／0.05 |
| 4 | first | 12.60／6.31 | 12.59／6.30 | 12.60／6.30 | 12.59／6.30 | 0.00／0.00 |
| 8 | last | 25.19／12.60 | 25.18／**8.76** | 25.18／12.60 | 25.18／12.59 | 6.37／3.74 |
| 8 | first | 25.19／12.60 | 25.18／12.59 | 25.18／12.59 | 25.18／12.59 | 7.92／3.53 |
| 16 | last | 50.36／25.19 | 50.35／25.18 | 50.35／25.18 | 50.35／25.18 | 50.35／25.17 |

**kernel 時間（torch.profiler，P=16，10 次中位數，µs）。** k=8、last：
- up：cold 16.6，after_dec 13.4，after_gemm 13.9，after_stream 17.7，repeat 13.4。
- down：cold 10.5，after_dec 8.7，after_gemm 9.7，after_stream 10.2，repeat 7.7。
- P=512 時 kernel 2 是運算綁（up 約 38 µs、down 約 31～33 µs），各情境差 ≤3%。
- 全表見 `results/a0/x1_847406/` 的 `x2prof_P16.log`、`x2prof_P512.log`、`x2app.csv`。

**觀察。**
1. 緊接在 decode 的 fused_moe 之後，prefill 的 **up（w13）一律吃不到 L2**：DRAM 讀量與 cold 完全相同。fused_moe 是先 up 後 down，kernel 1 的 down 階段又讀了 98×1.57≈154 MB 的 w2，L2 只有 50 MB。
2. **down（w2）只有 kernel 1 最後處理的那幾個 expert 吃得到**：k=1、4 幾乎全命中，k=8 省 30%，k=16 為 0。最前面的 expert 一律吃不到。
3. 中間插任何東西就失效：一個約 32 MB 輸入的 GEMM 或一段 256 MB 的串流，DRAM 讀量就回到 cold 的值。
4. 正對照證明 kernel 2 本身的權重若在 L2，確實能 0 DRAM 讀取；限制來自 kernel 1 與中間工作的流量。

**推論（對「以 expert 為單位延後 prefill MoE、靠 L2 共用 decode 讀進來的權重」）。**
- 以 kernel 為單位串接（decode fused_moe 跑完再跑 prefill fused_moe）**物理上不可行**。up 權重 100% 被擋掉，down 權重只剩最後約 10 個 expert（≈L2÷1.57 MB）的機會，而且並行的 prefill attention／GEMM 會把這點也擠掉。
- 要靠 L2 共用，必須把粒度降到「同一個 expert 的 tile 在 decode 讀完後立刻給 prefill 用」：在同一個 kernel 或同一個 CTA 內交錯，例如 A4 的 DSM／multicast 共用 tile，或 decode 與 prefill 合在同一個 fused_moe 呼叫，也就是混批次本來就做到的事。
- L2 延後重用最多讓 prefill 的 MoE 少讀約 1/3（只有 down、而且只有最近的 expert），P=512 這種運算綁的 chunk 換算到時間幾乎為 0。

## 不同步並行：暫停（兩個不符預期的結果，2026-11-24 00:40）

> [!superseded] 2026-11-24 03:40：已依 coordinator 決定走 (a)＋(b) 診斷，見文末「不同步並行（續）」。IMA 的原因是 decode 與 prefill graph 在同一條 capture stream 上 capture、又共用同一個 graph memory pool；改在各自的分區 stream 上 capture，或讓 prefill graph 用自己的 pool，就會消失。本節保留原紀錄。

依 coordinator 的原則（PD 分離＝解耦、層同步只當參考），設計了 `pdm.py --vp-mode async`：
- 單一 CPU thread 交錯送出 decode 與 prefill，兩條 stream 之間不放任何 event 柵欄，只用 `event.query()` 讓各自的佇列保持領先。
- decode 用 SGLang 的 decode CUDA graph（DECODE batch、bs=128、ctx 1536），在自己的 stream 或 green context 上連續跑 N 步。
- prefill 用 SGLang 的 breakable prefill graph（chunk 2048，attention 仍是 eager），在另一條 stream 或 green context 上連續跑。

Smoke 有兩個不符預期的結果，所以停下，沒有繞道：

1. **在一般 stream capture 的 CUDA graph，replay 到 green-context stream 時不受 SM 分區限制。【已證】** job 847812 hgpn036，`src/pd/x3_graphgc.py`，bf16 matmul 8192³，各 4 次中位數，ms：

   | 分區 | eager 整卡 | eager 在分區 | graph（一般 stream capture）在分區 replay | graph（在分區 stream capture）在分區 replay |
   |--:|--:|--:|--:|--:|
   | 8 SM | 1.403 | 19.632 | **1.393** | 19.624 |
   | 64 SM | 1.401 | 2.565 | **1.396** | 2.752 |

   - **後果：**
     - async smoke（847575）裡，decode 在 64 SM 分區用 graph 單跑每步 15.75 ms，等於整卡的 15.89 ms；eager 在 64 SM 上是 22.4 ms。prefill 在分區內也與整卡一樣快。
     - 在 green context 內做的 fused_moe tune（847513／847514）時間與整卡 tune 完全相同（M=128：up 67.1、down 39.3 µs）。tuner 計時用的是 graph replay，**這兩組 tune 結果作廢**，已改成在 green-context stream 上 capture 後重跑。
   - **不受影響的。** 先前在 green context 上的量測都走 eager：gc（846870）、gc2（847077）、x1dec（847238）、fa3dec（847517）、X1，結果仍有效。
   - **SGLang pdmux 不受影響。** 原始碼 `decode_cuda_graph_runner.py` 的 `capture` 在 pdmux 時對每個 stream group 用 `graph_capture(stream=sg[1])`，也就是在該組的 decode stream 上 capture。S 系列 pdmux 的 decode graph 因此有遵守分區。這點是讀碼結論，沒有另外實驗。
2. **兩條 stream 並行（不加 `CUDA_LAUNCH_BLOCKING`）時出現 `illegal memory access`。【已證：現象；原因未查】**
   - 第一次 async smoke（847498）在 warmup 時就出錯。加 `CUDA_LAUNCH_BLOCKING=1` 後（847575）不再出錯，但所有 kernel 都被序列化，量到的數字不代表並行，作廢。
   - 推論：decode graph 的 replay 準備與 prefill（breakable graph 或 eager attention）在 SGLang 內部共用某些 GPU buffer（attention metadata 或 page table 類），兩條 stream 之間沒有排序就會競爭。沒有用 compute-sanitizer 驗證。

**要恢復這條線需要的決定（待 coordinator／使用者）。**
- (a) decode 與 prefill 的 graph 都改在各自的分區 stream 上 capture：要 patch SGLang 兩個 graph runner 的 capture stream。
- (b) 找出並隔離共用的 buffer，或兩個 phase 各用一個 attention backend 實例。
- (c) 改成兩個 process＋MPS 限 SM。不是 green context，量的東西不同。

在決定之前不再投這條線。

## X1（續）：每 SM 約 155 GB/s 封頂是哪一層（job 847509 hgpn008）

- **方法。** ncu 量 `x1bw` 的單次執行（512 MB；LDG 為 bps2_th1024_U4，TMA 為 bps2_chunk16384_S6）。
- **工具。** `results/a0/x1_847509/x1ncu_*.csv`。

| SM | 種類 | DRAM GB/s | DRAM % | L2 % | L1tex % | xbar→L1 % | warp 活躍 % | long-scoreboard stall |
|--:|--|--:|--:|--:|--:|--:|--:|--:|
| 8 | LDG | 1,232 | 26 | 35 | 62 | 61 | 96 | 22.3 |
| 8 | TMA | 1,274 | 27 | 36 | 63 | 63 | 12 | 2.8 |
| 16 | LDG | 2,429 | 51 | 63 | 61 | 60 | 95 | 22.2 |
| 24 | LDG | 3,507 | 73 | 83 | 59 | 58 | 95 | 22.9 |
| 48 | LDG | 4,387 | 92 | 93 | 37 | 36 | 97 | 43.1 |
| 132 | LDG | 4,421 | 92 | 93 | 14 | 13 | 98 | 120.2 |

**觀察。【已證】**
- 8～24 SM 時，每個 SM 約 155 GB/s，此時沒有任何一層到頂：L1tex／xbar→L1 約 60%，L2 35%～83%，DRAM 26%～73%。
- LDG 的 warp 幾乎全開（95%+），主要 stall 是 long scoreboard（等記憶體回來）。
- TMA 只用 12% 的 warp 卻拿到同樣甚至略高的頻寬。

**推論。**
- 每 SM 的上限不是某條通道的頻寬，而是每個 SM（或其 L1／TMA 單元）能同時在路上的未完成請求數。由 Little's law 估：155 GB/s × 約 0.7 µs 延遲 ≈ 每 SM 100 KB 在路上。
- TMA 用更少 warp 就達到同一上限，表示限制在 SM 的記憶體子系統，與 issue 端無關。
- 48 SM 以上，限制轉為 DRAM／L2（92%～93%）。

## A1 前置（續）：FA3 decode 在少 SM 下的 num_splits 掃描（job 847517 hgpn013）

- **方法。** DECODE 路徑，ctx 1536，48 層，時間包含 combine kernel（整個 backend 呼叫），5 次中位數。
- **num_splits 注入。** 用 wrapper 注入 `flash_attn_with_kvcache`。
- **工具。** `pdm.py --vp-mode fa3dec`；全表見 `results/a0/pqk_847517/summary.md`。

| bs | SM | auto | 1 | 2 | 4 | 8 | 16 | 最佳 vs auto |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 128 | 48 | 9.80 | 9.65 | 9.81 | 9.81 | 9.81 | 9.81 | −2%（1） |
| 128 | 64 | 7.95 | 7.88 | 7.95 | 7.95 | 7.94 | 7.96 | −1%（1） |
| 128 | 132 | 5.66 | 5.64 | 5.66 | 5.67 | 5.66 | 5.66 | 0% |
| 64 | 48 | 5.65 | 5.58 | 5.65 | 5.65 | 5.65 | 5.65 | −1%（1） |

**觀察。**
- num_splits 2～16 的時間與 auto 完全相同（差 ≤0.02 ms）；只有 1 略快（1%～2%）。

**推論。**
- 呼叫端給的 num_splits 在 decode 路徑大概沒有生效。decode 帶了預先算好的 scheduler_metadata，split 數由 GPU 端的 `prepare_varlen_num_blocks` 重算；這與 IDEAS_FROM_QWEN 引用的 qwen 紀錄一致。
- 要真的改 split 數，必須連 scheduler_metadata 一起重算。decode 少 SM 變慢的拆解等 x4 的 ncu 結果。

## 第 4 臂前置：decode kernel 在少 SM 下為什麼變慢（ncu；tune 前 job 847931 hgpn013，tune 後 847945 hgpn013；tune 847886 hgpn012）

- **方法。** `src/pd/x4_decncu.py`，不載模型；分析用 `src/pd/x4_an.py`。
- **fused_moe。** M=128 token，路由取自 topk dump（第 3 層前 128 列，共 112 個 expert），隨機 FP8 權重，直接呼叫 SGLang 的 fused_moe。
- **FA3 decode。** `flash_attn_with_kvcache`，bs=128、ctx 1536、32／4 heads、page_size 1，page table 打散。
- **SM 分區。** green context 48／64 SM 與整卡，都走 eager（沒有 graph 陷阱）。ncu 用 `--cache-control all`，DRAM 讀量即權重／KV 讀量；`--clock-control none`。
- **全表。** `results/a0/x1_847931_g0/summary.md`（tune 前）、`results/a0/x1_847945_g{0,1}/`（tune 後）。

**主要 kernel（單層、單次）**

| kernel | SM | grid | waves/SM | 每 SM 可駐留 block（reg/smem 限制） | achieved occ | DRAM % 峰值 | 時間 µs |
|--|--:|--:|--:|--|--:|--:|--:|
| fused_moe up（預設） | 48 | 2,220 | 11.6 | 6／4 | 24.6% | 58.6 | 127.3 |
| fused_moe up（預設） | 64 | 2,220 | 8.7 | 6／4 | 24.2% | 68.9 | 108.4 |
| fused_moe up（預設） | 132 | 2,220 | 4.2 | 6／4 | 24.0% | 81.1 | 91.8 |
| fused_moe down（預設） | 48 | 2,960 | 15.4 | 6／4 | 24.2% | 41.4 | 91.9 |
| fused_moe down（預設） | 132 | 2,960 | 5.6 | 6／4 | 24.3% | 70.8 | 53.5 |
| FA3 decode | 48 | **132** | 2.75 | **1／1** | 12.5% | 44.9 | 189.2 |
| FA3 decode | 64 | **132** | 2.06 | 1／1 | 12.5% | 57.3 | 148.1 |
| FA3 decode | 132 | 132 | 1.0 | 1／1 | 12.6% | 78.1 | 108.6 |

- 參考：X1 純串流讀在 48 SM 時 DRAM 是峰值的 92%（ncu 847509）。
- FA3 的 combine kernel 每次只有 3.2～3.6 µs，佔 FA3 decode 總時間不到 2.5%。

**判斷。**
- **fused_moe 是「在路上資料不足」。【已證：指標；推論：因果】**
  - 已證：kernel 不是 persistent（2,220 個 CTA，48 SM 上 11.6 波），不是 wave 量化，也不是小 kernel。
  - 已證：shared memory 限制每 SM 只能放 4 個 block，achieved occupancy 只有約 24%。
  - 已證：DRAM 吞吐在 48 SM 時只到峰值 58.6%（down 41.4%），而同樣 48 SM 的串流讀可到 92%。
  - 推論：SM 數少時，每 SM 的未完成請求數撐不起頻寬。這與 X1 的「每 SM 約 155 GB/s 封頂」一致；fused_moe 在 48 SM 上平均每 SM 只有 58 GB/s。
- **FA3 decode 是「wave 量化＋在路上資料不足」。【已證：指標；推論：比例】**
  - 已證：在 green context 內 grid 仍是 132（不跟著分區縮）；48 SM 上要跑 2.75 波（最後一波 75% 滿），64 SM 上 2.06 波。
  - 已證：每 SM 只能駐留 1 個 CTA（occupancy 12.5%），48 SM 時 DRAM 只到 44.9%。
  - 推論：48 SM 時約 9% 的時間損在 wave 量化（3 波中最後一波只滿 75%），其餘是每 SM 只有一個 CTA、在路上的 KV 不夠。
  - 前一節顯示 num_splits 注入沒有效果；要改善需要依分區大小設定 persistent grid（sm_margin 類），並讓每個 CTA 有更多 outstanding load。這些沒有實作。
- **不是「延遲鏈／小 kernel」。【已證】** 小 kernel 合計每層約 20 µs（align、sort、quant、act、sum），只佔 MoE 的 8%～10%，而且不隨 SM 數明顯變化。

**tune 後（green context 內 tune 的 fused_moe config，graph 已改在分區 stream 上 capture；tune 結果見 `results/moetune_gc6b`、`moetune_gc8b`）**

| kernel | SM | 預設 µs → tune 後 | DRAM % 峰值 | occupancy | tune 後設定 |
|--|--:|--|--|--|--|
| up | 48 | 127.3 → 112.8（−11%） | 58.6 → 66.2 | 24.6 → 24.4% | BM16 BN128 BK128 w4 s3，**TMA** |
| down | 48 | 91.9 → 66.9（**−27%**） | 41.4 → 57.2 | 24.2 → **46.8%** | BM16 BN128 **BK64** w4 s3，**TMA** |
| up | 64 | 108.4 → 98.3～100.5 | 68.9 → 74～76 | 24% | 同上 |
| down | 64 | 73.1 → 55.2～55.8（−24%） | 52.0 → 68～70 | 24 → 48% | 同上 |
| up／down | 132 | 91.8 → 90.2；53.5 → 49.4 | 81 → 83；71 → 77 | — | 同上 |

- 兩組 tune（48 SM 與 64 SM 各自 tune）在三種 SM 數下的結果相同。

**觀察與推論。**
- **已證。** 依 coordinator 的優先順序「先增加在路上的資料」：TMA 載入，加上 down 用較小的 BLOCK_K 讓每 SM 可駐留的 block 加倍。48 SM 時 MoE 兩個 GEMM 合計 219.2→179.7 µs（−18%），DRAM 吞吐提高 8～16 個百分點。
- **已證。** tune 後 MoE 在 48 SM 的 DRAM 吞吐為峰值的 57%～66%，約是 X1 同 SM 上限（92%）的 62%～72%；64 SM 時約 75%～83%。
- **推論：decode 一步的比例（48 SM vs 整卡，bs=128）。**
  - tune 前（x1dec 847238 實測）：26.43 vs 17.37 ms，即 1.52 倍。其中 MoE 12.12 vs 8.50、FA3 10.05 vs 5.74。
  - 把 tune 後的 GEMM 節省（每層 39.5 µs × 48）套進 x1dec 的 MoE 時間，估計 48 SM 時 MoE 約 10.2 ms、整步約 24.5 ms，即整卡的 **約 1.41～1.43 倍**。這是估計，沒有用 tune 後的設定重跑 x1dec。
  - 剩下的差距主要在 FA3 decode：+75%，num_splits 無效，grid 不跟分區縮。
- **對照 S11。** S11 是「decode 釘在 64 SM 慢 +29%」（整步、serving 中）；x1dec 在 64 SM 是 +29%（22.37 vs 17.37），吻合。

### DeepGEMM 挑錯設定的機制（job 847886 hgpn012 gpu3，`DG_PRINT_CONFIGS=1`；設定原文見 `results/a0/pqm_847886_g3/dg_configs.txt`）

o_proj 形狀（M=2048、N=2048、K=4096），48 層，3 次中位數：

| 要求 num_sms | block_m×block_n | 段數 | multicast | 波數（最後一波使用率） | DeepGEMM 自估 cycles | 實測 48 層 ms |
|--:|--|--:|--|--|--:|--:|
| 132（預設） | 256×128 | 3 | 無（cluster 1） | 1（128/132） | 35,148 | **4.14** |
| 128 | 256×128 | 3 | 無 | 1（128/128） | 34,083 | 4.14 |
| 112 | 128×160 | 5 | cluster_n=2 | 2（96） | 38,143 | **1.82** |
| 104 | 128×160 | 5 | cluster_n=2 | 2（104） | 38,144 | **1.83** |
| 100 | 128×192 | 4 | cluster_n=2 | 2（76） | 42,495 | 2.01 |

- **【已證】選到的設定。** num_sms=132／128 時，DeepGEMM 選 block 256×128、只有 3 段 pipeline、沒有 TMA multicast、一波 128 個 tile。它自己的 cycle 模型認為這組最快（35k），但實測慢 2.3 倍：每次約 86 µs，對比 104／112 SM 那組的約 38 µs。
- **【已證】改善的那組。** num_sms 104／112 時改選 128×160、5 段、cluster 2 multicast、兩波；實測與自估一致（約 38k cycles ≈ 19 µs 純運算，再加上載入）。
- **【推論】原因。** K=4096 很長，256×128 的 tile 在 216 KB shared memory 下只放得下 3 段 pipeline，載入延遲藏不住；又沒有 multicast，每個 CTA 各自讀 A／B。DeepGEMM 的 cycle 模型只算 tensor-core 週期與波數，沒有算 pipeline 深度不足造成的停頓，所以排錯。沒有用 ncu 的 stall 指標驗證（847688 的 ncu 版因整個模型在 ncu 下太慢而逾時）。
- **qkv（M=2048、N=5120、K=2048）。** 132 與 112 都選 256 寬的 tile 搭配 multicast；只有 112 時快 8%（2.25→2.05 ms）。差距小，機制同類。

## 不同步並行（續）：graph 改在分區 stream 上 capture＋共用 buffer 診斷，(1)–(4) 臂（2026-11-24 03:00～03:40）

依 coordinator 決定走 (a)，同時做 (b) 的診斷，(c) 不做。程式在 `src/pd/pdm.py --vp-mode async`。

**改了什麼（`async_preload`，在載模型之前裝上）**
- **(a) 在分區 stream 上 capture（`VP_ASYNC_GCCAP=1`）。** 載模型前先建好 green-context stream。decode 與 prefill 兩個 graph runner 都是用名字 import `get_or_create_global_graph_capture_stream`，所以分別 patch 兩個模組裡的這個名字：decode graph 在 sD 上 capture，prefill breakable graph 在 sP 上 capture。每個 graph 只在自己 capture 的那條 stream 上 replay。整卡的對照另外用 `VP_ASYNC_SPLIT=0` 的 process 量。
- **(b) 共用 buffer 的記錄與隔離（`VP_ASYNC_ISO`）。**
  - 記錄：包住 `input_buffers.share_input_buffer`，以及 decode／prefill 兩個 runner 的 `__init__`／`capture`。每次註冊都記下屬於哪個 runner、是否與先前的註冊共用同一塊記憶體。
  - 也記下兩個 graph backend 拿到的 graph memory pool，以及 runner 與 FA3 backend 所有 GPU tensor 的位址範圍（`async_ptrmap.jsonl`），供解讀 sanitizer 的位址用。
  - `pool`：breakable prefill graph 改用自己的 `graph_pool_handle()`。
  - `inbuf`：prefill runner 註冊的 input buffer 加上前綴，不再與 decode 共用。
  - 沒有加任何跨 stream 柵欄，也沒有用 launch blocking。
- **harness 修正。** warmup 只在各自的 stream 上跑，每一次都 synchronize。舊版的 warmup 會把同一個 graph 也丟到第三條 stream，而且只有第一次 synchronize。
- **驗證關卡（同一個 process 內，沒過就不量並行）。**
  1. 時間：graph 在分區內單跑的時間，要與同一條 stream 上 eager 的時間（分段 queue-ahead 量 GPU 時間）同一個量級，而不是整卡的時間。
  2. 輸出：每個 bs × prefill 組合先單跑一次，記下 argmax 當參考。再並行跑 60 個 decode 步（期間有 15～98 個 prefill），每一步的 decode argmax 與每一次 prefill 的 argmax 都要與參考逐一相同。每一步餵的是同一個 batch，所以輸出不該變。

### 共用了什麼【已證】（job 848419 hgpn042，`results/a0/pqa_848419_g*/async_sharing.jsonl`）

- **graph memory pool。** decode full graph 與 prefill breakable graph 拿到同一個 pool（`(0, 1)`）。SGLang 兩個 backend 都呼叫 `get_or_create_global_graph_memory_pool`。
- **input buffer。** 兩個 runner 共用一個：`num_token_non_padded`（1 個 int32）。decode 每次 replay 前寫入 bs，prefill 寫入 token 數。其餘名字因大小不同（decode 128、prefill 8192）沒有共用。
- **graph pool borrow 沒有開。** `SGLANG_ENABLE_GRAPH_POOL_BORROW` 預設為 False。

### IMA 的觸發條件：二分（job 848419 hgpn042、848427 hgpn042、848604 hgpn003；K=8，decode 64 SM／prefill 68 SM；bs=128，prefill 2048）

| GPU | harness | graph capture 在哪 | ISO | 結果 |
|--|--|--|--|--|
| 848427 g0 | 舊版（commit 0a7cd14，重現 847498） | 一般 capture stream | 無 | **IMA**（warmup） |
| 848427 g1 | 新版 | 一般 capture stream | 無 | **IMA**（並行驗證時） |
| 848427 g2 | 新版＋舊 warmup | 一般 capture stream | 無 | **IMA**（舊 warmup 時） |
| 848427 g3 | 新版＋舊 warmup | **分區 stream** | 無 | 通過：argmax 全部相同，量完 |
| 848419 g0 | 新版 | 分區 stream | 無 | 通過 |
| 848419 g1 | 新版，prefill eager（`--disable-prefill-cuda-graph`） | 分區 stream（只有 decode graph） | 無 | 通過 |
| 848419 g2 | 新版 | 分區 stream | pool | 通過 |
| 848419 g3 | 新版 | 分區 stream | pool＋inbuf | 通過 |
| 848604 g0 | 新版 | 一般 capture stream | **pool** | **通過**：argmax 全部相同（graph 仍是整卡速度 14.5 ms，陷阱還在） |
| 848604 g1 | 新版，prefill eager（沒有 prefill graph） | 一般 capture stream（只有 decode graph） | 無 | **通過** |
| 848604 g2 | 新版，**K=0（沒有 green context）** | 一般 capture stream | 無 | **崩潰**：`cudaErrorInvalidAddressSpace`（並行驗證時） |

**觀察。【已證】**
- 會出錯的組合，條件都是：decode graph 與 prefill breakable graph **在同一條 capture stream 上 capture、又共用同一個 graph memory pool**，之後在兩條 stream 上並行 replay。
  - 有沒有 green context 都會出錯：848604 g2 沒有 green context，整卡兩條一般 stream，一樣崩潰。
  - 只要拿掉其中一個條件就不出錯：
    - prefill graph 改用自己的 pool（848604 g0）。
    - 沒有 prefill graph（848419 g1、848604 g1）。
    - 兩個 graph 在不同的 stream 上 capture（848419 g0～g3、848427 g3）。
  - 跨 context 的 replay 本身不會出錯。848604 g0 的 graph 照樣跑在整卡速度（陷阱還在），但 argmax 全部相同。
- 改在分區 stream 上 capture 之後，四種組合（含完全不隔離）都沒有 IMA。並行時每一步的 argmax 都與單跑相同（60 步 × 128 列，20 個 prefill 與 decode 重疊）。
- 848427 g1 的時間也再次證實 graph 陷阱：graph 在「64 SM」分區上 decode 只要 14.7 ms（＝整卡），eager 22.3 ms；prefill 35.9 ms 對 55.9 ms。

**結論（回答 coordinator 的 (b)）。**
- **出問題的共用 buffer 是 SGLang 給 decode full graph 與 prefill breakable graph 的同一個 CUDA graph memory pool。**【已證：組合對照；推論：機制】
- 推論的機制：兩個 graph 在同一條 stream 上依序 capture 時，PyTorch 的 caching allocator 會把前一個 graph 用完的區塊，再分給後一個 graph 的中間 tensor。依序 replay 時沒問題；並行 replay 時，兩個 graph 寫的是同一塊記憶體，index 類的中間結果（例如 topk id）被改掉，就變成非法位址。
- 在不同 stream 上 capture 時，allocator 的空閒區塊是依 stream 分開的，所以就算共用 pool 也不會重疊。這點與 848419 g0（共用 pool，但在 sD／sP 上 capture）通過一致。
- `num_token_non_padded`（共用的 1 個 int32）在這些組合裡沒有顯示出影響，但讀碼看並行時確實會互相覆寫，所以仍然隔離。
- 之後的量測一律同時開 GCCAP（讓 graph 遵守分區）與 `pool,inbuf`（隔離共用 buffer）。

### compute-sanitizer（memcheck）：沒有定位到 kernel【已證：結果；推論：原因】（job 848437 hgpn001）

- **設定。** 跑失敗的組態（848427 g1：一般 stream capture、無 ISO）。為了在 28 分鐘內跑完，改用 dummy 權重、只 capture decode bs 128 與 prefill 2048 各一個、關掉 DeepGEMM 預編譯。指令：`compute-sanitizer --tool memcheck --print-limit 20 --show-backtrace device`。
- **結果。**
  - memcheck 下 decode graph 一步要 958 ms，prefill 2881 ms。
  - 進入並行驗證後，process 在**主機端的 `cuGraphLaunch` 裡 segfault**（rc 11，backtrace：`CUDAGraph::replay → cudaGraphLaunch → cuGraphLaunch`）。
  - memcheck 沒有報出任何 device 端的非法存取（`Invalid __global__` 為 0）。33,769 個 error 全是 API 回傳值，大多是 `cuGetProcAddress_v2` 的 INVALID_VALUE。
  - 紀錄：`results/a0/pqs_848437_g0/`。
- **推論。**
  - sanitizer 這次沒有派上用場：在跑到並行之前，它自己在主機端的 `cuGraphLaunch` 崩潰了。可能與 graph 跨 context launch 在 sanitizer 底下不受支援有關，這點沒有查證。
  - 共用 buffer 的定位改由上一節的組合對照完成（848604）。


### (1)–(4) 臂（job 848436 hgpn002，每卡一臂；GCCAP＋ISO pool,inbuf；兩臂都用 tune 過的 MoE config）

臂的定義：
- (1) 整卡，decode 高優先權 stream、prefill 低優先權（`VP_ASYNC_SPLIT=0`）。
- (2) green context：decode 48 SM（6 組）、prefill 84 SM。
- (3) 同 (2)，prefill 依分區限 grid（FA3 `sm_margin`、DeepGEMM `num_sms`=84）。
- (4) 同 (3)，「增加每 SM 在路上的資料」：MoE 改用在 48 SM 分區內 tune 的 config（`moecfg_gc6b`：TMA 載入，down 用 BLOCK_K 64）。

這是我對「(1)–(4) 照原計畫」的具體化，原始的臂定義沒有找到逐字紀錄。

decode：DECODE batch、ctx 1536、decode CUDA graph。prefill：chunk 512 或 2048 token、breakable prefill graph。每格 60 個 decode 步，取 p50。

**驗證 1（單跑時間，ms；graph／eager）**

| 臂 | decode bs64 | decode bs128 | prefill 512 | prefill 2048 |
|--|--|--|--|--|
| (1) 整卡 | 11.37／13.95 | 14.57／17.22 | 12.80／15.28 | 30.86／32.50 |
| (2) 48｜84 SM | 16.73／19.30 | 22.71／25.26 | 15.36／17.95 | 42.52／45.45 |
| (3) ＋限 grid | 16.67／19.29 | 22.65／25.26 | 15.79／18.47 | 45.08／47.83 |
| (4) ＋gc6b MoE | 16.32／18.82 | 22.41／24.94 | 19.27／21.94 | 67.15／69.88 |

- (2)～(4) 的 graph 時間與分區內的 eager 同一量級（graph 快 10%～15%，是少了 launch 間隙），比整卡慢 1.47～1.56 倍。所以 graph 確實遵守分區。【已證】

**驗證 2（argmax）。**
- (2)～(4) 全部通過。
- **(1) 整卡沒有通過。** bs=64、prefill 512 那組，60 步裡有 1 步、1 個 token 與單跑不同；其他三組全部相同。依關卡設計，(1) 沒有量並行。【已證：現象；原因未查】
- 推論：可能是整卡共用 SM 時，某個 kernel 的結果與排程有關（例如用 atomic 的歸約），近乎平手的 logit 因此翻轉；也可能還有沒隔離到的共用狀態。目前的驗證沒有「單跑對單跑」的決定性對照，所以分不出這兩者。這是不符預期的結果，所以停下，沒有繼續追。

**並行結果（(2)～(4)；decode 每步 p50 ms，prefill 吞吐 tok/s）**

| 臂 | bs | prefill | decode 單跑 → 並行 | prefill 單跑 → 並行 | 整卡單跑（臂 1）decode／prefill |
|--|--:|--:|--|--|--|
| (2) | 128 | 2048 | 22.71 → 30.75（+35%） | 47,880 → 35,619（−26%） | 14.57／66,360 |
| (2) | 128 | 512 | 22.71 → 31.57（+39%） | 32,876 → 25,499（−22%） | 14.57／40,000 |
| (2) | 64 | 2048 | 16.80 → 22.14（+32%） | 47,873 → 36,694（−23%） | 11.37／66,360 |
| (2) | 64 | 512 | 16.73 → 23.02（+38%） | 32,859 → 25,273（−23%） | 11.37／40,000 |
| (3) | 128 | 2048 | 22.58 → 29.97（+33%） | 45,374 → 34,157（−25%） | |
| (3) | 128 | 512 | 22.59 → 30.98（+37%） | 32,170 → 25,029（−22%） | |
| (4) | 128 | 2048 | 22.40 → 28.65（+28%） | 30,417 → 24,678（−19%） | |
| (4) | 128 | 512 | 22.39 → 29.81（+33%） | 26,316 → 20,707（−21%） | |

整卡 prefill 吞吐是用臂 (1) 的單跑 graph 時間換算的（2048÷30.86 ms、512÷12.80 ms）。

**decode 每步拆帳（ms／步，profiler 只取 decode stream；bs=128、prefill 2048）**

| 臂 | MoE 單跑 → 並行 | attention 單跑 → 並行 | 其餘 單跑 → 並行 |
|--|--|--|--|
| (2) | 10.17 → 13.49（+33%） | 10.00 → 12.94（+29%） | 2.82 → 3.38（+20%） |
| (3) | 10.08 → 13.00（+29%） | 9.92 → 12.63（+27%） | 2.82 → 3.36（+19%） |
| (4) | 9.81 → 12.38（+26%） | 9.91 → 12.35（+25%） | 2.82 → 3.40（+21%） |

bs=64 與 prefill 512 的拆帳同樣是 MoE 與 attention 各 +25%～+40%（全表：`results/a0/pqc_848436_g*/async.jsonl`）。

**觀察。【已證】**
1. **SM 切開之後，decode 在並行時仍慢 28%～39%。** MoE 與 attention 兩類都慢了約 25%～33%，「其餘」約 20%。兩邊用的是不同的 SM，所以干擾來自共用的記憶體系統（L2／HBM）。
2. **並行時 prefill 吞吐也掉 19%～26%。**
3. **(3) 限 grid 對 decode 幾乎沒有影響**（30.75→29.97 ms）。prefill 單跑反而慢 5%：2048 token 時，132 的 grid 在 84 SM 上跑得比 84 的 grid 快，與先前 gc2 的結果一致。
4. **(4) 增加在路上的資料：decode 單跑只快 1%（22.58→22.40），並行時快 4%（29.97→28.65）。** MoE 並行時間 13.00→12.38。
   - 但 prefill 單跑掉 33%（45,374→30,417）。gc6b 這組 config 涵蓋所有 M，所以 prefill 的大 M（512、2048）也用了在 48 SM 上 tune 的設定。這是臂設計的瑕疵，prefill 的數字不能拿來比；正確做法是只把 decode 的 M（≤128）換成 gc6b。
5. **整體。** bs=128、prefill 2048 時，(2) 的 decode 30.75 ms 是整卡單跑（14.57 ms）的 2.1 倍；prefill 35.6k tok/s 是整卡單跑（66.4k）的 54%。

**推論。**
- 切 SM 只隔離了算力，沒有隔離頻寬。decode 的 MoE 與 attention 都是讀權重／KV 為主的記憶體綁 kernel，prefill 一起跑時把 L2／HBM 吃掉一部分，所以兩者都慢。這與「切開 SM 不等於隔離」的主軸一致。
- **與時間切分相比大約打平。** 把並行時的兩邊速度各自除以整卡單跑的速度（decode：整卡每步時間 ÷ 並行每步時間；prefill：並行吞吐 ÷ 整卡吞吐）再相加。這個和 >1 才表示比「整卡輪流跑」划算：
  - (2)：bs128／2048 是 0.47＋0.54＝1.01，bs128／512 是 1.10，bs64／2048 是 1.07，bs64／512 是 1.13。
  - (3)：1.00～1.12。
  - (4)：0.88～1.05，因為 prefill 的 config 有瑕疵。
  - 也就是說，48｜84 切分最多比時間切分多出 0%～13% 的總工作量，而且 decode 每步變成整卡的約 2 倍。這是用單跑數字換算的，沒有量時間切分本身，也沒有算 TPOT 的限制。
  - 並行時 decode 的佇列從未乾掉：步與步之間的間隔 p99 ≤0.007 ms，所以 p50 沒有漏掉空等的時間。
- (4) 證明「在路上的資料多一點」對並行時的 decode 有幫助（MoE −5%），但量不大。要對 prefill 公平，下一步要用只換 decode M 的合併 config 重跑 (4)。

**待決定（停在這裡）。**
- (1) 的 argmax 不一致要不要追：加「單跑對單跑」的決定性對照，並記下不一致那一步的 logit 差。約 1 SU。
- (4) 要不要用只換 decode M 的合併 config 重跑。約 1 SU。

**SU。** 848419 2.5、848427 2.2、848436 4.0、848437 2.6、848604 1.4，合計約 13 SU（sacct billing × elapsed × 5）。

### 決定性對照（coordinator 決定 1、2；job 849012 hgpn001，每卡一臂；每組 300 步）

**做法。** `VP_ASYNC_DETCHECK=1 VP_ASYNC_VSTEPS=300`。每個 bs × prefill 組合：
- 先單跑一次，記下 argmax 當參考。
- 再「單跑對單跑」兩次：decode 只在自己的 stream 跑 300 步、prefill 只跑 41 次，每一步都與參考比。
- 最後並行跑 300 步，同樣逐步比。
- 關卡改成「並行的不一致率 ≤ 單跑對單跑的不一致率」；若單跑完全一致，並行只要有一步不同就不通過。

**臂。**
- (1) 整卡。
- (3) 48｜84 SM＋限 grid（同節點對照）。
- (4') 同 (3)，MoE config 只把 decode 的 M（64、128）換成 48 SM 分區內 tune 的值；prefill 的 M 用原本的 tuned config（`results/moecfg_gc6b_dec/`）。

| 臂 | bs／prefill | 單跑對單跑（2×300 步） | 並行（300 步）decode 不一致的步數 | prefill 不一致 |
|--|--|--|--|--|
| (1) 整卡 | 64／512 | 0、0 | 0 | 0 |
| (1) | 64／2048 | 0、0 | 0 | 0 |
| (1) | 128／512 | 0、0 | **1**（第 161 步） | 0 |
| (1) | 128／2048 | 0、0 | 0 | 0 |
| (3) 48｜84 限 grid | 64／512 | 0、0 | **1** | 0 |
| (3) | 64／2048 | 0、0 | 0 | 0 |
| (3) | 128／512 | 0、0 | **2** | 0 |
| (3) | 128／2048 | 0、0 | 0 | 0 |
| (4') ＋decode-only gc6b | 64／512 | 0、0 | **2** | 0 |
| (4') | 64／2048 | 0、0 | **1** | 0 |
| (4') | 128／512 | 0、0 | **3** | 0 |
| (4') | 128／2048 | 0、0 | 0 | 0 |

每一個不一致的步都只差 1 個 token（`dec_tokens_mismatch` 等於步數），全表見 `results/a0/pqe_849012_g*/async_validation.jsonl`。

**觀察。【已證】**
- 單跑對單跑在所有組合下都完全一致（每組 2×300 步、2×41 次 prefill）。
- 並行時 decode 偶爾有 1 個 token 不同：每 300 步 0～3 次，約每 1.3～4 萬個 token 一次。prefill 從未不同。prefill 512 時（同時在途的 prefill 多 2～3 倍）比較常見。
- 先前 (2)～(4) 只跑 60 步就「通過」，是因為步數不夠多，剛好沒碰上。那幾組並行數字（848436）的輸出也可能有同樣的偶發差異。

**結論：不一致是並行引起的，不是原本的非決定性。依 coordinator 的規則，在這裡停下回報。** (4') 因關卡不過，沒有量並行時間。
- 推論：可能還有一個 decode 與 prefill 都會碰到、但沒被隔離的狀態，例如某個全域 workspace 或計數器。也可能是某個 kernel 的結果會隨同時在跑的 kernel 而變（例如以 atomic 搶工作的 persistent kernel）。
- 這兩種假設都還沒查。量級是每 1～4 萬個 token 差 1 個，數值上可能只是平手 logit 翻轉，但單跑完全一致，所以不能直接當作雜訊。

**SU。** 849012：billing 12 × 3.5 分 × 5 ≈ 3.5 SU。

### top-2 logit 差診斷（coordinator 決定 3；job 849159 hgpn001；`VP_ASYNC_TOP2=1`，每一步在 decode stream 上另做 `topk(2)` 並把結果留在 list 裡）

| 臂 | bs／prefill | 單跑對單跑（2×300 步） | 並行 300 步裡不一致的步數 | 每個不一致步裡不一致的列數 |
|--|--|--|--|--|
| (1) 整卡 | 64／512 | 0、0 | **81** | 幾乎都是 64/64 |
| (1) | 64／2048 | 0、0 | **79** | 64/64 |
| (1) | 128／512 | 0、0 | **25** | 128/128 |
| (1) | 128／2048 | 0、0 | **26** | 128/128 |

另一張卡（48｜84 SM 限 grid）的結果相同量級，全表見 `results/a0/pqf_849159_g*/async_validation.jsonl`。

**觀察。【已證】**
- 開了 top-2 記錄之後，並行時不一致從「每 300 步 0～3 步、每步 1 個 token」，變成「每 300 步 25～81 步、整個 batch 每一列都不同」，而且連續好幾步。
- 單跑對單跑仍然 0 不一致。prefill 也仍然 0 不一致。
- 記下的 top-2 值本身就不合理：gap 中位數 0、有負值（top1 < top2，`topk` 不可能這樣輸出），ref token 從不在 top-2 裡。代表**在 decode stream 上、graph 之外新配置的 tensor（topk 的輸出）在並行時被別的寫入蓋掉**。
- 依 coordinator 的判準：差很大，而且會延續，屬於**共用狀態損壞**，不是數值不決定性。**停下回報。**

**推論。**
- 先前那每 300 步 0～3 個 token 的不一致，可能是同一個損壞，只是命中的機會小：graph 外的配置只有 argmax 的輸出。
- 最可疑的是 caching allocator 跨 stream 的重用。例如 breakable prefill graph 的 eager 段（attention）配置的暫存 tensor，與 decode stream 上剛配置的 tensor 落在同一塊記憶體：區塊在一條 stream 上被釋放、又被另一條 stream 拿去用，中間沒有 `record_stream`。
- 這只在 pdm.py 這個單執行緒、兩條 stream 交錯送出的 harness 裡驗到，沒有查到是哪一塊。
- **serving 端（pyhook8）目前沒有看到損壞的跡象。** 849099 (a) 13 req/s 的 1,000 個輸出，pd_prio_g 與舊 chunk8192 有 997/1000 相同，與 mixed4096 有 989/1000 相同，和任兩個非 PD 臂之間的一致程度（988～999）同一量級。但這不是決定性的證明。

**SU。** 849159：billing 8 × 2.7 分 × 5 ≈ 1.8 SU。

## X3：SM 與在途請求的綁定機制與繞法（job 849172 hgpn001、849202 hgpn005、849220／849221 hgpn008；2026-11-24）

- **工具。** `src/pd/x3bw.cu`（sm_90a）、`src/pd/x3_an.py`（表格）、`src/pd/x3_phase.py`（順便做的 phase 量測）；job script `jobs/x3.job.sh`、`jobs/x3b.job.sh`。原始資料在 `results/a0/x3_<job>/`。
  - 849172 用 `x3bw all`，849202 用 `x3bw job2`，849220／849221 用 `x3bw tpc2`。四個 binary 編自同一份原始碼的不同階段；後一版只新增模式，849221 只改了 `tpc2` 的熱迴圈（把每次 load 的計數移出迴圈）。repo 裡是最後一版。
- **SM 限制。** green context 由前 k 個 8-SM 組組成。三個節點都是 15 組＋剩 12 SM。全部 eager launch，不用 graph（避開 X1 記錄的 graph 陷阱）。
  - 每一組是 8 個 smid：{2k, 2k+1, 16+2k, 17+2k, 32+2k, …}。所以 8 SM 是 4 對相鄰 smid，分散在 4 個 16-smid 區段。
- **資料。** DRAM 模式每次讀一段沒讀過的區域（L2 裡不會有）。L2 模式反覆讀同一段 16 MB，ncu 量到 L2 hit 100%、DRAM 讀量約 0。
- **峰值。** 849202 中，132 SM、TMA、4 GB × 3 的中位數是 **4,591 GB/s**。下面的「% 峰值」都以它為分母。
- **數字性質。** 以下都是 microbench 推估，單位是 GB/s（讀進來的 byte ÷ kernel 時間）；「每 SM」是總頻寬 ÷ 分區 SM 數。健康檢查：四個 job（三個節點，hgpn008 跑兩次）的 GEMM 都在各節點參考值 +0.4%～+3.3% 內，`clocks_event_reasons` 都沒有 0x8／0x80。x3bw 量測期間時脈都是 1,980 MHz；順便做的並行臂有降頻，見該節。

### 結論

1. **上限是每 SM 的讀入速率，不是在途窗。【已證】**
   - 每 SM 讀入最多約 155～158 GB/s，換算約 80 B／SM-cycle（1.977 GHz）。
   - 資料在 L2 或在 DRAM，上限都一樣。
   - LDG.128、TMA bulk（chunk ≥8 KB）、LDGSTS 撞的是同一個值。
   - X1 的「每 SM 約 100 KB 在途」只說明了爬坡段：在途量決定多快到上限，但上限本身是速率。
2. **卡在 L2→SM 的回程交付，不在請求端。【推論】**
   - ncu 看到 SM 的請求介面只忙 31%、沒有 stall。
   - 回程 LRC→xbar 的 stall 是 active 的 1.8～2.8 倍。
   - xbar→L1 讀入 78～80 B/clk，ncu 只標成它自己峰值的約 60%。
   - 上限大部分是每 SM 自己的：一個 TPC 只用一顆 SM 時，該 SM 只多 10%。
3. **繞法。**
   - (a) L2 prefetch：預取本身不帶資料回 SM，所以不受這個上限，8 SM 就能把 HBM 推到 1.85 TB/s。但計算端要把資料讀進 SM，仍受每 SM 158 GB/s 限制（L2 常駐讀也一樣）。**因此任何 L2 預取或 L2 暫存的做法，都不能讓「讀取＋計算」的 SM 變少。**
   - (b) copy engine：同卡 D2D 的 `cudaMemcpyAsync` 與 `cudaMemcpyBatchAsync` 都要用 SM。copy engine 路徑沒有找到。
   - (c) 加大 shared memory 落地 buffer：不突破上限。
   - (d) `L2::256B` hint：沒有幫助。
4. **對 decode 的下限。【推論，由 1 推得】**
   - 讀滿 HBM 的 80% 至少要 0.8 × 4,591 ÷ 158 ≈ 23 SM，實測要 24（TMA）。
   - 90% 要 40 SM：32 SM 有一個拓樸凹陷，只有 74%。
   - 「個位數到十幾個 SM」只能拿到峰值的 27%～55%。
5. **真正可以做的是讓真實 kernel 接近每 SM 上限。** 真實 decode kernel 離上限還很遠：fused_moe 在 48 SM 時每 SM 只有 52～58 GB/s。48 SM × 158 GB/s 足以讀滿 HBM，所以 decode 在 48 SM 變慢是 kernel 自己的在途窗不夠，不是硬體上限。預取能不能補窗，microbench 只在 5 個臂中的 2 個有效（見 (a)）。

### 第一階段：上限是哪一種

**延遲（pointer chase，單 thread，1 跳一條 128 B line）。** L2 常駐（8 MB）145 ns，DRAM（1 GB 隨機）341 ns。

**LDG：每 SM GB/s 對每 SM 在途 byte（8 SM；各 (blocks/SM, threads) 取最佳；W＝每個 thread 一次 load 的 byte 數）**

| 在途 KB/SM | DRAM W4 | DRAM W8 | DRAM W16 | L2 W4 | L2 W8 | L2 W16 |
|--:|--:|--:|--:|--:|--:|--:|
| 4 | 11 | 10 | 11 | 25 | 21 | 24 |
| 16 | 39 | 44 | 42 | 71 | 94 | 91 |
| 32 | 61 | 70 | 83 | 80 | 123 | 152 |
| 64 | 71 | 110 | 130 | 81 | 127 | 156 |
| 128 | — | 116 | **155** | — | 127 | **157** |
| 256 | — | — | 119 | — | — | 156 |

**TMA（最小消費端：每 CTA 一個 thread 等 mbarrier、補發下一段、不讀資料）：每 SM GB/s，[每段實測延遲 ns]（8 SM；列＝每 SM 在途 KB，欄＝chunk）**

| 在途 KB/SM | DRAM 8K | DRAM 16K | DRAM 32K | L2 8K | L2 16K | L2 32K |
|--:|--:|--:|--:|--:|--:|--:|
| 32 | 57 [489] | 53 [536] | 50 [571] | 122 [186] | 107 [225] | 78 [336] |
| 64 | 108 [518] | 103 [542] | 94 [609] | 157 [334] | 157 [335] | 148 [358] |
| 128 | 157 [744] | 156 [748] | 153 [767] | 157 [742] | 158 [742] | 158 [742] |
| 192 | 158 [1148] | 158 [1148] | 158 [1148] | 158 [1150] | 158 [1150] | 158 [1151] |
| 208 | 122 [1646] | 122 [1646] | — | 122 [1646] | 122 [1646] | — |

16／24／48 SM 的全表見 `x3_an.py results/a0/x3_849172` 的輸出。每 SM 上限：16 SM 155、24 SM 151、48 SM 91，因為 48 SM 時已經是 DRAM 綁。

**判讀。**
- **在途 byte 數：決定爬坡，不是上限。【已證】**
  - L2 延遲只有 DRAM 的 43%，所以 L2 在 32～64 KB 就到上限，DRAM 要 128 KB。
  - 但兩邊的上限相同（157～158）。
  - 到上限以後再加在途量，延遲線性變長：128 KB→742 ns、192 KB→1,150 ns，L2 與 DRAM 一模一樣。表示請求在 SM 端排隊，等的是同一個速率有限的出口。
  - 如果上限是在途窗，L2 的上限應該是 DRAM 的約 2.3 倍（延遲比）。實際是 1 倍。
- **在途請求個數：不是上限。【已證】**
  - TMA chunk 1～4 KB 時，頻寬與每 SM 的 CTA 數成正比（每 CTA 約 7.7 M op/s），與在途量無關。這是 harness 單執行緒發送迴圈的上限，不是硬體。
  - ≥8 KB 時與 chunk 無關（8K／16K／32K 同為 158）。
  - LDG 另有每個請求的成本：W4 最多約 80、W8 約 125、W16 約 157 GB/s/SM，在 L2 模式也一樣。所以小寬度 load 撞的是請求率（約 6.3 億個 warp-LDG/s/SM），W16 才撞到與 TMA 相同的共同上限。
- **shared memory 落地容量：不是上限。【已證】**
  - TMA 每 SM 落地 64～192 KB、LDGSTS 128 KB（152 GB/s/SM）都到同一值。
  - 例外：TMA 每 SM 208 KB 時一律掉到 122。推論與 L1 carve-out 剩太少有關，沒查。
- **TMA 單元的 outstanding 數：不是上限。【已證】** 每 CTA 只用 1 個 thread 的 TMA 也到 158。
- **暫存器／warp 數：不是上限。【已證】**
  - TMA 版只用 1 個 warp。
  - X1 ncu 的 TMA 只有 12% warp 活躍，同樣到上限。

**ncu（application replay，`--cache-control none`；8 SM，512 MB）**

| 點 | DRAM 讀 | L2 hit | xbar→L1 每 SM | L1→xbar 請求介面忙（active+stall ÷ SM cycle） | 每請求 byte | LRC→xbar stall／active | long scoreboard |
|--|--:|--:|--:|--:|--:|--:|--:|
| LDG DRAM | 537 MB | 0% | 155.5 GB/s（78.7 B/clk） | 31% | 256 | 2.07 | 26.1 |
| LDG L2 | 0.02 MB | 100% | 158.4（80.1） | 32% | 256 | 2.40 | 25.6 |
| TMA DRAM | 537 MB | 0% | 158.9（80.4） | 32% | 256 | 2.75 | 3.3 |
| TMA L2 | 0.03 MB | 100% | 158.9（80.4） | 32% | 256 | 1.80 | 3.3 |
| 只發 bulk prefetch（1 GB） | 1,074 MB | — | 0 | **100%** | 128 | 0（沒有回程資料） | — |

- 「每請求 byte」＝ L2 讀 sector × 32 ÷ 請求 cycle 數。DRAM 列的 L2 sector 數另含 DRAM fill，所以算出 384，以 L2 列的 256 為準。
- 24 SM 時 LRC stall／active 降到 1.2～1.3，xbar→L1 每 SM 143～150 GB/s。

**一個 TPC 只用一顆 SM（849221；L2 模式，W16 U4，2×1024 thread/SM，3 次中位數）**

| 分區 SM | 實際工作的 SM | 總 GB/s | 每 SM |
|--:|--|--:|--:|
| 8 | 8（每 TPC 2 顆） | 1,262 | 158 |
| 16 | 8（只用偶數 smid，每 TPC 1 顆） | 1,389 | 174 |
| 16 | 8（只用奇數 smid） | 1,389 | 174 |
| 16 | 16 | 2,483 | 155 |
| 32 | 16（每 TPC 1 顆） | 2,751 | 172 |
| 32 | 32 | 4,753 | 149 |

- **上限大部分是每 SM 自己的：同 TPC 的另一顆 SM 閒著，只多 10%。【已證，L2 模式】** 相鄰 smid 是同一個 TPC，這點是假設，沒有驗證。
- DRAM 模式這個 kernel 沒到上限（每 SM 112～115，兩種都一樣），所以不能拿來判斷。849220 那一版熱迴圈多了計數，L2 也沒到上限，作廢。

**推論（位置）。**
- 請求端沒滿：請求介面約 31% 忙、0 stall。回程端有背壓：LRC→xbar 的 stall 大於 active。
- 每 SM 的上限約 80 B/clk，大部分不與同 TPC 共用。所以卡在「L2 把讀回的資料交付進 SM（GPC 內 xbar→SM／L1 入口）」這一段。這是一個速率上限，與 SM 能掛多少在途請求無關。
- 沒有任何 ncu 指標直接到 100%。ncu 標 xbar→L1 只用到約 60%，所以這個入口的實際上限低於 ncu 用的標稱峰值。

### 第二階段：繞法

**有效 DRAM 讀頻寬對 SM 數（849202；plain 4 GB × 3、其他 2 GB × 3 的中位數；各點取最佳設定；3 次範圍都 <2.5%）**

| SM | LDG | TMA | LDG＋L2::256B | LDG＋prefetch.global.L2 領先 | TMA＋bulk prefetch 領先（同 SM） | TMA 讀者＋8 個專用預取 SM（以總 SM 計） |
|--:|--:|--:|--:|--:|--:|--:|
| 8 | 1,254（27%） | 1,282（28%） | 1,252（27%） | 799（17%） | 822（18%） | — |
| 16 | 2,483（54%） | 2,542（55%） | 2,471（54%） | 1,592（35%） | 1,640（36%） | 1,280（28%） |
| 24 | 3,625（79%） | 3,751（82%） | 3,490（76%） | 2,338（51%） | 2,449（53%） | 2,528（55%） |
| 32 | 3,390（74%） | 3,402（74%） | 3,235（70%） | 3,121（68%） | 3,111（68%） | 3,369（73%） |
| 40 | 4,184（91%） | 4,202（92%） | 3,840（84%） | 2,934（64%） | 2,644（58%） | 2,937（64%） |
| 48 | 4,509（98%） | 4,567（99%） | 4,226（92%） | 3,542（77%） | 3,227（70%） | 3,625（79%） |
| 56 | 4,118（90%） | 4,136（90%） | 3,981（87%） | 2,942（64%） | 2,803（61%） | 4,018（88%） |
| 64 | 4,515（98%） | 4,564（99%） | 4,154（90%） | 3,892（85%） | 3,856（84%） | 3,784（82%） |
| 72 | — | — | — | — | — | 4,058（88%） |
| 132 | 4,519（98%） | 4,591（100%） | 4,265（93%） | 3,188（69%） | 3,314（72%） | — |

**達到峰值 80%／90% 所需最少 SM 數**

| 做法 | 80% | 90% | 備註 |
|--|--:|--:|--|
| LDG（基準） | 40（24 SM 為 79%） | 40 | |
| TMA（基準） | **24** | **40** | 32 SM 凹陷到 74%；56 SM 也凹 |
| LDG＋L2::256B | 40 | 48 | 一律略差 |
| LDG＋prefetch.global.L2 | 64 | 未達 | 預取請求和讀取共用 SM，反而更慢 |
| TMA＋bulk prefetch（同 SM） | 64 | 未達 | 同上；harness 一個 thread 每段發兩個 op，已知會被發送迴圈限制，標為 harness 限制 |
| TMA 讀者＋專用預取 SM | 56（總 SM） | 未達 | 讀者已在每 SM 上限，預取 SM 只是多花的 SM |
| (c) smem 落地 buffer | 24 | 40 | 就是 TMA 基準（每 SM 192 KB 落地） |
| copy engine 暫存環 | — | — | 作廢，見 (b) |
| **只發 prefetch（不消費）** | **16**（3.72 TB/s，81%） | **24**（kernel 期間 DRAM 94%） | 只是把資料推進 L2，SM 沒拿到資料 |

**(a) L2 prefetch。**
- **語意。** PTX ISA 文件這次抓不到（網頁截斷、PDF 404），語意以編譯與實測確認：
  - `cp.async.bulk.prefetch.L2.global [addr], size` 與 `prefetch.global.L2 [addr]` 在 sm_90a 編得過，SASS 分別是 `UBLKPF` 與 `CCTL.E.PF2`。
  - CUDA 13 的 CUB（`cub/device/dispatch/kernels/transform.cuh`）在 Hopper 串流讀時就用 `prefetch.global.L2`，註解寫「prefetch does not stall」。
  - 有沒有完成通知、會不會被丟：文件沒查到【未確認】。
- **預取會不會算進每 SM 的上限：不會。【已證】**
  - 8 SM 只發 bulk prefetch：ncu 量到 DRAM 實讀 1.000 GiB／580 µs＝1.85 TB/s，即每 SM 231 GB/s，高於讀取上限 158。
  - 16 SM：1.000 GiB／289 µs＝3.72 TB/s（81%）。
  - 24 SM：kernel 期間 DRAM 94%，但 kernel 結束時只讀了 0.865 GiB；剩下是 kernel 結束後才讀，還是被丟掉，沒有分辨。
  - 預取時 SM 的請求介面是 100% 忙（每 cycle 1 個 128 B 請求，上限約 253 GB/s/SM），而讀取時只有 31%。所以預取受請求端限制，讀取受回程限制。【推論】
- **預取確實會留在 L2，但只是部分。** 16 MB 預取後，整卡讀取 9.3 µs，冷讀 11.9 µs、熱讀 7.7 µs（launch 時間佔大半，只能看方向）。`tma_pf4_8` 的 L2 hit 是 66%。
- **但計算端照樣受限。【已證】** L2 常駐的讀取上限和 DRAM 一樣（第一階段）。所以 k 個 SM 預取、其他 SM 從 L2 讀，讀取的那些 SM 每顆還是只有 158 GB/s。上表「專用預取」與「同 SM 預取」兩欄都沒有比基準好。
- **對「在途窗不夠」的讀者：5 個臂中 2 個有效，不穩定。【已證：現象；單次 512 MB，沒有重複】**
  - 讀者固定用每 SM 64 KB 在途（`c16384_S2_bps2`，模擬窗不夠的 kernel），849172，各取最佳領先量（4～24 MB）：

    | 讀者 SM | 只讀 DRAM | ＋8 個專用預取 SM | ＋16 個專用預取 SM | 同樣窗、資料已在 L2 |
    |--:|--:|--:|--:|--:|
    | 8 | 812 | **1,154（+42%）** | 1,151（+42%） | 1,253 |
    | 16 | 1,561 | 1,515（−3%） | **2,226（+43%）** | 2,463 |
    | 24 | 2,223 | 2,080（−6%） | 2,053（−8%） | 3,472 |

  - 有效的兩臂裡，預取把讀者的有效延遲拉近 L2，同樣的窗多出約 40%，接近 L2 常駐值。其他三臂沒有收益或變差，原因沒查（可能是預取 SM 落在哪幾組、領先量與 L2 容量的關係）。
  - 代價是另外佔了預取用的 SM。每個預取 CTA 只有 1 個 warp、沒有 smem，原則上可以寄放在別的 phase 的 SM 上，這點沒有量。

**(b) copy engine。**
- **同卡 D2D 在 SM 全被佔住時不前進。【已證：現象；推論：它用 SM 的 copy kernel】** 沒有做正對照（例如同樣條件下 pinned H2D 會不會照常完成），所以「copy engine 本身被擋」的可能沒有完全排除。
  - 用純計算 spinner 佔滿每顆 SM 的 thread 槽（每 SM 2×1024 thread、只讀 globaltimer）。這時 `cudaMemcpyAsync` D2D（1 或 4 條 stream）完全不前進，spinner 結束後 0.25～1.0 ms 才完成。
  - `cudaMemcpyBatchAsync` 加 `cudaMemcpyFlagPreferOverlapWithCompute` 也一樣（0.25 ms）。header 註解說這個 flag「是 hint，可能被忽略」。
- 單獨跑時讀 2.0～2.1 TB/s，另外寫同樣的量，合計約 4.1～4.2 TB/s 的 HBM 流量。複製完的目的端會在 L2 裡（複製後讀 16 MB 是 7.8 µs，與熱讀相同）。
- 這版 driver 下，同卡 D2D 走 copy engine 的方法沒找到【未確認】。`ce_ring`（stream mem-op 旗標＋環形 buffer）的數字其實是 copy kernel 和讀者搶 SM，**作廢**。
- `cudaAccessPolicyWindow` 對 memcpy 或 green-context stream 是否生效，沒有測【未確認】。

**(c) 每 SM 用滿 shared memory 當落地 buffer。【已證】** 就是 TMA 掃描：每 SM 落地 128～192 KB 都到 158，再大（208 KB）反而掉到 122。smem 只決定爬坡，不突破上限。

**(d) 其他。**
- `ld.global.L2::256B`（L2 一次抓 256 B）：8～16 SM 與一般 LDG 相同，24 SM 以上低 3～8 個百分點。沒有幫助。
- TMA multicast／DSMEM 只是讓同一份資料進多顆 SM，不會增加每顆 SM 的讀入速率。這是推論，沒有量。

### 順便做：decode 48 SM 與 prefill 84 SM 各自的資源使用（849202 hgpn005）

- **方法。** `x3_phase.py`，不載模型，跑一層的主要 kernel：
  - decode：bs=128、ctx 1536。qkv／o 是 bf16 `torch.matmul`，近似 FP8 block GEMM。FA3 decode。fused_moe M=128，用真實路由。up 用 tune 過的 config；down 沿用 up 的 config（SGLang 印出「reusing the tuned up-projection config without TMA」）。
  - prefill：chunk 2048、causal。qkv／o 同上。FA3 varlen。fused_moe M=2048，隨機 top-8 路由，預設 config。
- **時間的可信度。** 單跑臂的持續時間與 ncu 的 kernel 時間和相比：decode@48 456 vs 465 µs、prefill@84 880 vs 886 µs，相符；**decode@132 是 412 vs 約 305 µs，多 35%，表示這一臂被 CPU launch 綁住**（Python 每層約 10 個 kernel）。下面的時間比較改用 ncu 的 305 µs。
- **ncu。** kernel replay；% 是相對分區內 SM 的峰值（核對：同一個 decode attention，132 與 48 SM 的「tensor % × SM 數 × 時間」差 2%）。DRAM % 是整卡 HBM 峰值。功耗用 nvidia-smi 每 100 ms 取樣，每臂持續 12 秒。

| 部分 | SM | µs | SM throughput % | tensor pipe % | DRAM %（整卡） |
|--|--:|--:|--:|--:|--:|
| decode attn | 48 | 196 | 38 | 37 | 43 |
| decode MoE | 48 | 225 | 37 | 12 | 51 |
| decode qkv＋o | 48 | 44 | 38 | 32 | 20 |
| prefill attn | 84 | 113 | 54 | 54 | 4 |
| prefill MoE | 84 | 581 | 35 | 28 | 33 |
| prefill qkv＋o | 84 | 193 | 65 | 65 | 12 |

| 臂（持續 12 s） | 每層 ms | 平均功耗 W | SM 時脈 MHz | clocks_event_reasons |
|--|--:|--:|--:|--|
| decode @48 單跑 | 0.456 | 512 | 1,980 | 0 |
| prefill @84 單跑 | 0.880 | 658 | 1,980 | 0 |
| decode @48 ＋ prefill @84 同時 | 0.824／1.353 | **692** | **1,785** | 0x4（SW power cap） |
| decode @132 | 0.412 | 537 | 1,980 | 0 |
| prefill @132 | 0.649 | 693 | 1,710 | 0x4 |

**觀察。**
- 依時間加權，decode 在 48 SM 時用掉約 45% 的 HBM，分區內 tensor 約 25%。prefill 在 84 SM 時約 25% 的 HBM，分區內 tensor 約 39%。HBM 相加約 70%；算力因兩邊的分母不同不能直接相加，但都遠低於 100%。
- **同時跑時功耗頂到 692 W（SW power cap 0x4），時脈掉到 1,785 MHz。【已證】** prefill@132 單跑也會封頂（693 W、1,710 MHz）；decode@48 單跑 512 W、prefill@84 單跑 658 W 都沒有封頂。
- 同時跑時 decode 每層 +81%、prefill +54%，遠多於時脈的 −10%。但「同時」這一臂是兩個 Python thread 共用一個 GIL 送 kernel，沒有做 queue-ahead 檢查，**CPU launch 不足沒有排除**，所以這個變慢不能歸因到功耗或 HBM 干擾。HBM 相加只有約 70%。
- **互補能賺多少。【推論；時間收益沒有成立】**
  - 上限：分區單跑的時間都能保住時，1 個 prefill 層的時間（0.880 ms）內可以跑 1.93 個 decode 層。整卡時間分享要 0.649＋1.93×0.305＝1.24 ms，所以最多約 **1.4 倍**。
  - 這次的並行臂：1.353 ms 跑 1 個 prefill 層＋1.64 個 decode 層，時間分享只要 0.649＋1.64×0.305＝1.15 ms，並行反而慢約 18%。但如上所述，這一臂可能是 launch 綁，不能當結論。
  - 要量真的互補，下一次要用 graph（分區 stream capture）或 queue-ahead，排除 CPU 端。

### 限制
- 「每 SM 上限」只在這三個節點量過，8～48 SM 都是前 k 組。32／56 SM 的凹陷原因沒查。推論與組到 GPC 的對應有關。
- copy engine 路徑沒有找到；`cudaAccessPolicyWindow` 沒測。
- 第三階段（套到真實 MoE down）**沒有做**。第二階段在任務定義的指標上是負面的：沒有一種繞法讓 80%／90% 所需的 SM 數低於 TMA 基準的 24／40。唯一的正面結果（預取能幫窗不夠的讀者）是新的假設，要先問。

### 下一步建議
1. decode 能縮到的下限是約 24 SM（80% HBM）／40 SM（90%）。要再少，只能讓每步讀的 byte 變少，SM 端沒有繞法。
2. 真正的空間在 kernel：fused_moe 在 48 SM 每 SM 只有 52～58 GB/s，上限是 158。建議第三階段改題（需同意）：
   - (i) 加大每 CTA 在途：TMA stage 數或 smem，down 的 BLOCK_K 再小、更多 CTA／SM。
   - (ii) 在 fused_moe 內對「後面第 L 個 CTA 的權重 tile」發 `prefetch.global.L2`，或用寄放在 prefill SM 上的 1-warp 預取 CTA。
   - 目標：40 SM 時 MoE 的 DRAM 吞吐從約 50%～60% 到 ≥85%（24 SM 時到 ≥75%），並以 bitwise 一致驗證。32 SM 有拓樸凹陷（串流讀也只有 74%），不要拿它當目標點。
3. 並行時功耗會封頂。互補的上限約 1.4 倍，但這次的並行臂可能被 CPU launch 綁住，要先用 graph／queue-ahead 重量，才能分出功耗、HBM 干擾、launch 各佔多少。

### SU
849172 1:29、849202 2:07、849220 0:06、849221 0:04，billing 都是 4。合計 4 × 226 s ÷ 3600 × 5 ≈ **1.3 SU**。

## X3（續）：把 decode kernel 推向每 SM 上限（fused_moe、FA3 decode），以及用 graph 重量 decode48／prefill84 互補（2026-11-24 上午）

- **job。**
  - kernel：849504 hgpn018（FA3 掃描＋fused_moe 掃描）、849510 hgpn008（up 的遮罩後數值比對＋fused_moe ncu）。
  - graph 並行：849471 hgpn024（第一版 burner）、849485 hgpn022（burner 加強＋只讀記憶體的干擾臂）。
  - 作廢：849454 是 harness NameError；849458 的 `CUDAGraph.replay()` 送到 current stream 而不是分區 stream，並行臂量到的是序列化結果，已 scancel；849484 是 .so 沒換到，已 scancel。
- **健康檢查。** 每個 job 開頭都過關：GEMM 與各節點參考值相差 ≤5%（看到的最大是 +2.0%），沒有 0x8／0x80。
- **工具。** `src/pd/x3_moe.py`、`src/pd/x3_fa3.py`、`src/pd/x3_graphpd.py`、`src/pd/x3_burn.cu`、`jobs/x3c.job.sh`。原始資料在 `results/a0/x3c_<job>/`。
- **頻寬的算法。** 以 X3 的 4,591 GB/s 為峰值。
  - 「有效 %」＝這個 kernel 必須讀的 byte ÷ 時間 ÷ 峰值。up 是 112 個 expert 的 w13，352 MB；down 是 w2，176 MB；FA3 是 KV，403 MB。
  - 「DRAM %」是 ncu 的 `dram__throughput`。
  - 時間是 L2 flush＋queue-ahead 後的 CUDA event 中位數，microbench 推估。

### 結論

| kernel（bs=128） | 40 SM 時間 | 相對整卡 | 40 SM 有效 % | 40 SM DRAM %（ncu） | 數值 |
|--|--:|--:|--:|--:|--|
| fused_moe up，對照 tuned config | 137.6 µs | 1.45 倍（ncu 129／89 µs） | 55.8% | 57.7% | — |
| fused_moe up，Triton 層級最佳 | ＝對照 | 1.45 倍 | 55.8% | 57.7% | 逐位元一致 |
| fused_moe down，對照 | 84.5 µs | 1.54 倍（ncu 76／49 µs） | 45.4% | 50.0% | — |
| fused_moe down，Triton 層級最佳 | ＝對照 | 1.54 倍 | 45.4% | 50.0% | 逐位元一致 |
| FA3 decode，預設 | 231.2 µs | 1.89 倍（整卡 122.2） | 37.9% | ncu 失敗 | — |
| FA3 decode，`sm_margin=92` | 217.2 µs | **1.78 倍** | 40.4% | ncu 失敗 | 逐位元一致 |

1. **不改 kernel 原始碼，兩個 kernel 在 40 SM 都到不了 85%。【已證，microbench】**
   - fused_moe：所有掃過的 config 都不比現有 tuned config 快。
   - kernel 內 L2 預取讓 L2 命中變高，但 kernel 反而變慢 23%～30%。
   - FA3 只有 `sm_margin` 有用：把 grid 縮到分區大小（40），快 6%。
2. **限制在 kernel 本身每 SM 的在途量，離每 SM 上限還很遠。【已證：指標；推論：因果】**
   - up 在 40 SM 每 SM 只讀 64～68 GB/s，down 約 52 GB/s，FA3 約 46 GB/s。每 SM 上限是 158。
   - up 每 SM 只放 4 個 CTA（smem 限制），warp 活躍 24%。down 8 個 CTA，48%。
   - 這些都是 Triton config 與 FA3 參數動不到的。
3. **graph 重量互補：並行只比輪流用整卡快約 5%，上限是 1.37 倍。【已證】**
   - decode 與 prefill 同時跑時，兩邊各慢約 30%。
   - 同時功耗封頂（695 W），時脈中位數掉到 1,590～1,620 MHz。
   - 拆分【推論】：功耗約佔這 30% 的 55%～80%，其餘是 HBM／L2 干擾（見後）。

### fused_moe（Triton 層級）

- **方法。** 直接呼叫 SGLang 的 `invoke_fused_moe_kernel`，A 先量化好，所以只量 Triton kernel 本身。路由是真實 topk dump（112 個 expert），BLOCK_M 固定 16（與對照相同）。
- **掃描。** 在 40 SM 掃 BLOCK_N {32,64,128,256} × BLOCK_K {64,128} × num_warps {4,8} × num_stages {2,3,4,6,8}，TMA 開。up 另掃不開 TMA 的版本。
  - down 不掃不開 TMA 的版本：harness 準備的 A 是 TMA 用的排序 layout。
  - BLOCK_K 上限 128，因為 FP8 block 是 128。
  - 有 2 個 config 超過 smem 而跳過。
- **L2 預取。** 用 SGLang 原本的 `fused_moe_kernel` 原始碼，只插一段：CTA `pid` 開始時，用 `tl.inline_asm_elementwise` 發 `cp.async.bulk.prefetch.L2`，預取 CTA `pid+PF` 要讀的整塊權重 tile。B[e, n-tile, :] 是連續的，每個 thread 發一段。
  - 產生的 kernel 存在 `results/a0/x3c_849504/x3_moe_pfkernel.py`。
  - 只有 `GROUP_SIZE_M=1` 的排序（對照就是）時這樣寫才對。
- **數值。** 和整卡對照 config 比。up 的輸出是 sorted＋padding layout，padding 列 kernel 不寫，所以只比有效列（849510）。
  - 849504 的 up 比對把未初始化的 padding 列也算進去，結果作廢。down 的比對不受影響。

**40 SM 的前幾名，與 24／48 SM（849510，各 25 次中位數，µs，有效 %）**

| GEMM | config | 24 SM | 40 SM | 48 SM | 對整卡對照 |
|--|--|--:|--:|--:|--|
| up | **對照** N128 K128 w4 s3 TMA | 198.4（38.7%） | **137.6（55.8%）** | 121.7（63.1%） | 逐位元 |
| up | stages 4 | 209.4 | 139.9 | 125.6 | 逐位元 |
| up | N256 | 214.4 | 148.5 | 129.0 | max rel 1.7e-3 |
| up | K64 | 245.9 | 157.5 | 137.8 | 3.4e-3 |
| up | 對照＋預取 PF=16 | 240.2 | 173.5（44.2%） | 148.5 | 逐位元 |
| up | 對照＋預取 PF=32 | 242.3 | 176.1 | 149.5 | 逐位元 |
| down | **對照** N128 K64 w4 s3 TMA | 124.3（30.9%） | **84.5（45.4%）** | 75.0（51.1%） | 逐位元 |
| down | stages 4 | 129.6 | 85.4 | 75.9 | 逐位元 |
| down | N256 | 128.5 | 89.7 | 79.8 | 1.1e-3 |
| down | K128 | 130.6 | 89.1 | 79.1 | 4.5e-3 |
| down | 對照＋預取 PF=16 | 151.0 | 103.6（37.0%） | 92.2 | 逐位元 |
| down | 對照＋預取 PF=32 | 151.0 | 103.4 | 92.6 | 逐位元 |

- 849504 的 40 SM 全掃描裡，up 前三名是對照、stages 4、N256；down 前三名是對照、stages 4、K128。預取掃 PF ∈ {16,32,64,128,256}，越遠越慢。
- 不同 config 的 max rel 在 1e-3 量級，是 FP32 累加順序不同，數值等價。BLOCK_N 32 慢 3 倍，不列。

**ncu（849510，40 SM，`--cache-control all`）**

| | 時間 µs | DRAM % | DRAM 讀 MB | grid | 每 SM CTA（smem 限制） | warp 活躍 | L2 hit |
|--|--:|--:|--:|--:|--:|--:|--:|
| up 對照 | 129.2 | 57.7 | 353.5 | 2,220 | 4 | 24.0% | 10.3% |
| up＋預取 PF=16 | 168.5 | 48.4 | 387.5 | 2,220 | 4 | 24.3% | **46.2%** |
| down 對照 | 76.2 | 50.0 | 177.8 | 2,960 | 8 | 47.7% | 43.1% |
| down＋預取 PF=16 | 98.0 | 39.7 | 181.6 | 2,960 | 8 | 47.7% | **81.4%** |

同一對照在 24／48／132 SM：up 是 190.5／112.7／89.1 µs（DRAM 39／66／84%），down 是 118.7／66.7／49.5 µs（32／57／77%）。

**觀察。**
- 預取確實讓資料先進了 L2：L2 hit up 10%→46%、down 43%→81%。DRAM 讀量只多 2%～10%，所以預取沒有被大量丟掉，也沒有大量被擠掉。
- 但 kernel 變慢 23%～30%（event 計時 +23%～26%、ncu +29%～30%）。推論：每個 CTA 一開始要發一整塊 tile 的預取（up 256 KB＝2,048 個 128 B line），占用 SM 的請求介面。X3 量過預取時這個介面是 100% 忙、每 cycle 1 個請求，所以 CTA 自己的 TMA 載入被延後。這點沒有用 ncu 直接驗證。
- 每 SM 的 CTA 數由 smem 決定（up 4、down 8），stages 加大反而更慢。要讓每 SM 在途量變多，必須改 kernel 結構（見下一步），Triton config 做不到。

### FA3 decode（不改原始碼）

- **方法。** `flash_attn_with_kvcache`，bs=128、ctx 1536、32／4 heads、page_size 1、page table 打散。在 40 與 48 SM 掃：
  - `sm_margin` ∈ {0, 132−n, 132−n/2, 132−2n}；
  - `num_splits` ∈ {0,1,2,3,4,6,8}；
  - `pack_gqa` ∈ {None, True, False}；
  - 有沒有傳用同一組參數算的 `scheduler_metadata`。
- 共 345 組，849504。每組 7 次，前三名再量 15 次。

| SM | 預設 | 最佳 | 最佳設定 | 有效 % | 整卡 122.2 µs 的幾倍 |
|--:|--:|--:|--|--:|--:|
| 40 | 231.2 | **217.2** | `sm_margin=92`（＝grid 40），splits 0 或 1 | 40.4% | 1.78 |
| 48 | 200.4 | 188.0 | `sm_margin=84` | 46.7% | 1.54 |

**觀察。**
- `sm_margin=132−n` 讓 FA3 以為只有 n 顆 SM，grid 跟著分區縮。這樣比預設快 6%，和 X3 估的「最後一波只半滿」量級相同。margin 再大（只剩一半 SM 數的 grid）時，時間翻倍。
- num_splits、pack_gqa、scheduler_metadata 都只差 0～2%。
- 每組都和整卡預設逐位元一致：decode 路徑本來就不切 KV。
- ncu 在這個 harness 回報 `LaunchFailed`，沒有拿到 DRAM %。有效 % 用 KV byte 算；X3 的 ncu 量過 KV 讀量是 0.405 GB，相符。
- 每 SM 只放 1 個 CTA（X3 的 ncu）。不改原始碼沒有辦法提高，**要改 kernel，依指示先回報，沒有動手**。

### 互補重量：graph＋分區 stream（849485；849471 是同樣的設計，主臂數字差 <1%）

- **方法。** 自寫的最小 harness `x3_graphpd.py`，不用 SGLang 的 graph runner。
  - 每層的 kernel 與 X3 順便做的 `x3_phase.py` 相同。
  - decode 20 層、prefill 10 層，各自在自己的 green-context stream 上 capture，各用自己的 graph pool，輸入與 buffer 都不共用，權重唯讀。
  - CPU 每條 stream 最多排 3 個 replay。replay 之間的 GPU 空檔中位數是 3.3 µs，所以 GPU 沒有在等 CPU。
  - 每臂 12 秒，nvidia-smi 每 100 ms 取樣。
- **兩種干擾臂。**
  - burn：只做暫存器內的 bf16 `mma.sync`，沒有記憶體流量，用來單獨產生功耗。
  - stream：每 SM 128 KB 在途的串流讀，用來單獨產生 HBM 流量。

| 臂 | decode 每層 ms | prefill 每層 ms | 功耗 W | SM MHz 中位數 | reasons |
|--|--:|--:|--:|--:|--|
| decode 48 單跑（兩次） | 0.451／0.446 | — | 511／517 | 1,980 | 0 |
| prefill 84 單跑 | — | 0.868 | 658 | 1,980 | 0 |
| **同時（兩次）** | **0.586／0.581** | **1.129／1.128** | **695** | **1,605／1,590** | 0x4 |
| decode 132 | 0.290 | — | 695 | 1,920 | 部分 0x4 |
| prefill 132 | — | 0.634 | 692 | 1,725 | 0x4 |
| decode 48＋burn 84 | 0.457（+1.8%） | — | 693 | 1,950 | 部分 0x4 |
| prefill 84＋burn 48 | — | 0.896（+3.2%） | 691 | 1,890 | 0x4 |
| decode 48＋stream 84 | 1.132（+152%） | — | 592 | 1,980 | 0 |
| prefill 84＋stream 48 | — | 1.538（+77%） | 696 | 1,890 | 部分 0x4 |

（burn 單跑：84 SM 304 W、48 SM 227 W。stream 單跑：84 SM 480 W、48 SM 498 W。）

**互補。【已證】**
- 同時跑時，1.129 ms 內完成 1 個 prefill 層＋1.93 個 decode 層。整卡輪流做同樣的量要 0.634＋1.93×0.290＝1.19 ms，所以並行**快約 5.6%**（849471：5.4%）。
- 上限：如果兩邊都能保住分區單跑的速度，0.868 ms 內完成同樣的量，是**1.37 倍**。實際只拿到上限的約 15%。
- 前一節 X3 的「並行慢 18%」是 CPU launch 造成的，作廢。

**拆分。【推論】**
- 只產生功耗的 burn 臂也會封頂，但時脈只掉到 1,890～1,950 MHz，造成 decode +1.8%、prefill +3.2%。由此估的時脈敏感度約 0.7～1.0。
- 真正並行時時脈掉到約 1,600 MHz（−19%），用同樣的敏感度外推，功耗約造成 +16%～23%。
- 觀測到的是 +30%，所以功耗約佔 55%～80%，其餘是 HBM／L2 干擾。
- 這是線性外推：burn 沒能把時脈壓到 1,600，所以沒有直接驗證。
- 只讀記憶體的 stream 臂顯示 decode 對 HBM 干擾非常敏感：另一邊全速串流時 +152%，而且沒有封頂。prefill 實際的 HBM 用量只有約 25%（X3），所以真實並行時的干擾比這個小。

### 限制
- fused_moe 與 FA3 只用隨機權重／KV 加一層的真實路由，不是 serving 中的整步。
- 預取變慢的原因（請求介面被佔）是推論。
- FA3 沒有 ncu 數字。
- 功耗佔比是外推。

### 下一步（要改 kernel，先回報）
1. **fused_moe。** 要在 40 SM 到 85%，每 SM 在途量要約 2.4 倍。Triton config 動不到，要改 kernel 結構，候選如下：
   - 每個 CTA 處理多個 N-tile 或做 split-K，讓 smem 裡同時有更多 TMA 在途；
   - warp specialization：1 個 producer warp 帶深的 TMA pipeline；
   - 預取改成分散在 K 迴圈裡、每次一小段，不要在 CTA 開頭一次發完。
2. **FA3 decode。** 已用 `sm_margin=132−n` 拿到 grid 對齊（−6%）。剩下要改 kernel：
   - 每 SM 放 2 個 CTA（減少 smem stage，或改用小一點的 tile）；
   - 或讓 decode 每個 CTA 有更多 outstanding 的 KV 載入。
3. **互補。** 真實並行時，功耗是主要瓶頸。值得量 prefill 降 SM 或降功耗，看能不能換回 decode 的時脈。

### SU
849454 0:30、849458 4:16、849471 2:48、849484 0:06、849485 3:37、849504 1:23、849510 0:45，billing 都是 4。合計 4 × 805 s ÷ 3600 × 5 ≈ **4.5 SU**，其中作廢的 job 約 1.3 SU。

### 共用狀態損壞的區分（coordinator 決定 1；job 849505 hgpn013、849521；整卡臂，每組 300 步）

| 組態 | decode 不一致步數／300（四組 bs×prefill） | 特徵 |
|--|--|--|
| top-2 結果每步新配置（849159，上一節） | 81、79、25、26 | 整個 batch 都錯，連續好幾步 |
| `PYTORCH_NO_CUDA_MEMORY_CACHING=1`（849505 g0） | — | **跑不起來**：CUDA graph capture 需要 caching allocator（`operation failed due to a previous error during capture`） |
| top-2 寫進迴圈前預先配置的固定 buffer（849505 g1） | 6、4、6、5 | **幾乎都是第 0 列**：logit 全為 0，或固定是 33.5／28.0（就是 prefill 那條序列的 logit） |
| ＋prefill 不用共用 logits buffer（`ISO=logits`），固定 buffer（849521 g0） | 1、2、0、0 | 不同的列；ref token 都是第二名，差 0～0.25 |
| ＋`ISO=logits`，每步新配置（849521 g1） | 2、2、0、0 | 同上，另有一例差 0.625、ref 不在前二 |

單跑對單跑在每一組都是 0 不一致。prefill 在每一組也都是 0 不一致。

**找到的共用狀態。【已證：讀碼＋上表】**
- SGLang 0.5.19 的 `GraphSharedOutput` 是「每個 cuda-graph runner 共用的 (max_rows, vocab) logits buffer」（`model_executor/graph_shared_output.py:17`）。
  - decode graph runner 用它當 `next_token_logits_buffer`（`decode_cuda_graph_runner.py:416`）。
  - prefill graph runner 的 `_next_token_logits_buffer` 也從同一個 buffer 取（`prefill_cuda_graph_runner.py:611-620`）。
- 兩者並行時，prefill 把自己那幾列 logit 寫進第 0 列起的位置，decode 從同一塊 sample，第 0 列就被蓋掉。固定 buffer 那組看到的「第 0 列是 prefill 的 logit」就是這件事。
- **修法**：prefill graph runner 改用 eager logits（`_next_token_logits_buffer` 回傳 None，這是 SGLang 原本就有的退路）。pdm.py 是 `VP_ASYNC_ISO=...,logits`，pyhook8 在 `VP_PDMUX_PGRAPH=1` 時一律套用。
- 修完之後，第 0 列的錯誤消失，剩下每 300 步 0～2 步。

**剩下的不一致。**
- 【已證】在不同的列、不會延續，ref token 幾乎都是第二名，差 0～0.25。bf16 在 logit≈28 附近的解析度是 0.125，所以這是 0～2 個 ulp 的近平手。
  - coordinator 判準是差 <1e-2，比 bf16 能表示的最小差還小，用在這裡不太合適。這些個案依實質判為數值不決定性：並行時某個 kernel 的結果不是逐位元固定。
- 【推論】每步新配置那組多一例差 0.625、ref 不在前二，同一列在別的步 logit 差到 3.5。這仍像 caching allocator 跨 stream 重用造成的損壞，只出現在 pdm.py「每步在 decode stream 上配置 graph 外 tensor」的寫法。no-caching 對照因 graph capture 跑不起來，無法直接證明。

**serving（pyhook8）會不會中招。**
- **共用 logits buffer：會。【推論，強；機制已證】**
  - pd_prio_g 與 pd_spread_g 的 prefill graph，與 decode graph 走同一個 `GraphSharedOutput`。serving 的 decode 是「replay → sample → synchronize」，prefill 同時在另一個 thread、另一條 stream 上 replay。
  - prefill 寫入的時間點只要落在 decode replay 與 sample 之間，第 0～k 列 decode 請求的 token 就會錯。
  - 所以 round G／H 的 pd_prio_g、pd_spread_g 輸出可能有錯 token。延遲數字不受影響，因為 kernel 工作量相同。
  - pd_prio、muxwise_pub 沒有 prefill graph，不受影響。mixed、chunk 不並行，也不受影響。
  - 修正已放進 `src/pyhook8/sitecustomize.py`，還沒跑 serving 驗證。
- **caching allocator 跨 stream 重用：機會低。【推論】**
  - serving 的解耦迴圈每個 decode 步之後都 `decode_stream.synchronize()`；prefill 結果只在 completion event 完成後才合併，合併後兩條 stream 都 synchronize。
  - prefill 在 prefill stream 上配置、交給 decode 用的 tensor（新 token id、合併後的 batch 欄位），等到被釋放時，decode stream 上已沒有排隊的工作。
  - 這是讀碼結論。逐一檢查每個 tensor 有沒有 `record_stream` 沒有做。

### 同一個 decode-only config 套在 mixed4096（coordinator 決定 2；job 849505 g2／g3，hgpn013）

| 對照（warm＝64 個同時送出） | solo 相同 | warm 相同 |
|--|--|--|
| mixed4096_p256 預設 tuned vs 套 `moecfg_gc6b_dec` | 64/64 | **55/64** |
| 參考：mixed4096 page 1 vs page 256（849147） | 64/64 | 64/64 |

- 不分 PD、單純換 config，batch 跑起來的輸出就有 14% 不同，與 pd_spread_g 的 89%～92% 同一量級。所以主要是 config 的數值差異，K 方向的累加順序（BLOCK_K 64 對 128）不同。**依決定留用。**【已證】
- pd_spread_g 同時也受共用 logits buffer 影響，round H 那約 10% 裡兩個原因都有，分不開。

**SU。** 849505：billing 28 × 3.4 分 × 5 ≈ 7.9。849521：billing 8 × 2.4 分 × 5 ≈ 1.6。合計約 9.5 SU。

## X3（續二）：改 kernel 原始碼，目標 40 SM DRAM ≥85%（2026-11-24 10:25～10:50）

- **job。** 849645 hgpn005 編 FA3、849676 hgpn001 測 FA3 變體、849680 hgpn001 加編加測、849697 hgpn005（fused_moe v2＋FA3 ncu sections）、849720 hgpn021（stall 原因 ncu；量完就 scancel 後面多跑的部分）。
- **健康檢查。** 量測 job 都過關：GEMM 與參考值相差 ≤5%，看到的最大是 +2.1%，沒有 0x8／0x80。編譯 job 849645 沒有做健康檢查，這違反規則；它只編譯、不產生量測數字。
- **SU。** 4 × 988 s ÷ 3600 × 5 ≈ **5.5 SU**。送出前查過：今天全帳號約 1,875～1,995 SU，上限 2,900。
- **整卡不能變慢。** 每一步都另外量了整卡（132 SM）。整卡變慢的改法，colocate baseline 不會想用，下表都有標。

### 結論
- **兩個 kernel 都沒有到 85%。**
  - FA3 decode 最好的是 2 CTA/SM（變體 D）：40 SM 213.9 µs，DRAM 41%（stock 217.3 µs、40%）。整卡 114.6 µs，比 stock 119.2 **快 4%**。BLOCK_N 改了，所以不逐位元，max rel 3.7e-3。
  - fused_moe 沒有任何改法勝過對照：up 137 µs（56%）、down 85 µs（45%）。
- **結論【已證：現象；推論：原因】。** 這兩個 kernel 在 40 SM 的上限不是 occupancy，也不是 stage 數。改這些參數都動不了每 SM 的速率。要到 85% 需要換 kernel 結構，見「下一步」。

### FA3 decode：自編 stock sgl-attn＋`src/pd/fa3vp/apply_vp.py`

- **怎麼建。**
  - 用 qwen 線用過的公開 tarball（sgl-attn f89bc23、CUTLASS 57e3cfb、SGLang 0.5.19 的 `flash_extension.cc`），在計算節點上編（`jobs/x3fb.job.sh`，4 CPU、約 8 分鐘）。
  - op namespace 改成 `sgl_kernel_vp`。
  - 只重編 bf16 paged decode 那一個 TU（page_size 1、1 個 MMA warpgroup、不切 split），其他 TU 共用。
  - 改法都用巨集控制：`VP_FA3_STAGES`、`VP_FA3_BLOCKN`、`VP_FA3_MINB=2`（`__launch_bounds__(256,2)`、grid＝2×SM 數、setmaxnreg 重新分配）。
  - 這台的 lmod 在 batch 裡載不到 gcc/13.2，實際用 g++ 11.5。我的巨集只是一般的 constexpr bool，不受 qwen 記錄的 gcc 11 問題影響；ncu 也確認 2-CTA 真的生效。
- **驗證工具鏈。** 不加巨集編出的 A，在 40／48／132 SM、sm_margin 0／132−n 下都與 venv 的 stock 逐位元一致，時間差 <0.5%。
- **測法。** `src/pd/x3_fa3k.py`，每個 process 只載一個 .so。輸出存檔後與 stock 整卡的輸出比對。`num_splits=1`，40 SM 用 `sm_margin=92`。時間是 15 次中位數。

| 變體 | 改法 | 40 SM µs | 40 SM 有效 % | 整卡 µs | 整卡是否變慢 | 數值（vs stock） |
|--|--|--:|--:|--:|--|--|
| stock | — | 217.3 | 40.3 | 119.2 | — | — |
| A | 自編、不改 | 217.3 | 40.4 | 119.2 | 否 | 逐位元 |
| B | stages 3 | 216.9 | 40.4 | 119.9 | +0.6% | 逐位元 |
| H | BLOCK_N 192 | 215.7 | 40.7 | 120.1 | +0.8% | 3.7e-3 |
| K | BLOCK_N 160 | 225.7 | 38.9 | 120.8 | +1.3% | 3.7e-3 |
| C | stages 4＋BLOCK_N 64 | 324.1 | 27.1 | 130.2 | +9% | 3.7e-3 |
| G | stages 3＋BLOCK_N 64 | 324.0 | 27.1 | 130.8 | +10% | 3.7e-3 |
| **D** | **2 CTA/SM＋BLOCK_N 64**（reg 64/184） | **213.9** | **41.0** | **114.6** | **快 4%** | 3.7e-3 |
| F | 2 CTA/SM＋BLOCK_N 64（reg 56/192） | 214.5 | 40.9 | 114.6 | 快 4% | 3.7e-3 |
| E | 2 CTA/SM＋BLOCK_N 64＋stages 3 | 324.7 | 27.0 | 133.2 | +12% | 3.7e-3 |
| I | 2 CTA/SM＋BLOCK_N 96 | 255.4 | 34.3 | 124.8 | +5% | 3.7e-3 |
| J | 2 CTA/SM＋BLOCK_N 96（reg 56/192） | 261.1 | 33.6 | 124.6 | +5% | 3.7e-3 |

- 3.7e-3 的差是 BLOCK_N 改變了 online softmax 的分塊（rescale 順序），沒有 NaN，屬於數值等價。
- **ncu（application replay；`results/a0/x3k_849680/`、`x3c_849720/`）。**
  - stock 40 SM：grid 40、每 SM 1 CTA、255 reg、warp 活躍 12.5%、DRAM 40.5%。
  - D 40 SM：grid 80、**每 SM 2 CTA**（smem 與 reg 都限 2）、128 reg、warp 活躍 24%，但 DRAM 只有 40.9%。
  - stock 40 SM 的使用率：tensor pipe 43%、XU（exp）22%、issue 32%。主要 stall（每個 issue）：long scoreboard 1.73、wait 1.59、barrier 1.04。
  - stock 整卡：DRAM 77%，long scoreboard 5.59，這時是 DRAM 綁。
- **觀察。**
  - 改 stage 數、BLOCK_N（64～192）、每 SM 的 CTA 數（1→2），40 SM 時每 SM 的速率都停在約 46～47 GB/s。
  - BLOCK_N 64 的單 CTA 版本反而變慢 50%。
- **推論。**
  - 上限不是在途量，也不是 occupancy，而是 consumer 每處理一個 KV byte 的固定成本。
  - decode 的 PackGQA tile 是 M=64，但只有 8 列有效（seqlen_q 1 × 8 個 q head）。所以 wgmma 與 softmax 做了 8 倍的工，加上 1 個 MMA warpgroup 的 wgmma→softmax→wgmma 依賴鏈。
  - 2 CTA 雖然多了一條鏈，但每條鏈的 tile 也減半，總量相同。這點和「每 byte 固定成本」一致，但沒有直接證明。

### fused_moe：Triton kernel 改版（`src/pd/x3_moe.py --v2`；產生的 kernel 在 `results/a0/x3c_849697/x3_moe_v2kernel.py`）

- **兩種改法。**
  - `NT`：每個 CTA 依序處理 NT 個相鄰 N-tile。用 SGLang 原始碼包一層 `tl.static_range` 外迴圈，grid 除以 NT，expert／token 的 metadata 只讀一次。
  - `LPF`：K 迴圈裡每一步用 `cp.async.bulk.prefetch.L2` 預取「下一個 tile」的一小段，整塊 tile 分散在整個 K 迴圈裡發完。目標是同 CTA 的下一個 N-tile；最後一個 N-tile 時，改成 CTA pid+LPF 的第一個 N-tile。
- **數值。** 全部與整卡對照逐位元一致（up 只比有效列）。

| GEMM | 設定 | 40 SM µs（有效 %） | 整卡 µs | 整卡是否變慢 |
|--|--|--:|--:|--|
| up | 對照（moecfg_gc6b_dec） | 137.1（56.0%） | 99.1 | — |
| up | NT 2 | 137.3（55.9%） | 105.2 | **+6%** |
| up | NT 4 | 155.8（49.3%） | 102.9 | +4% |
| up | LPF 4／16／64 | 277～283（27～28%） | 138 | +39% |
| up | NT 2＋LPF 4 | 272.6 | 171.7 | +73% |
| up | NT 2＋stages 4 | 143.9 | 101.4 | +2% |
| down | 對照 | 84.6（45.3%） | 59.4 | — |
| down | NT 2 | 93.2 | 66.0 | +11% |
| down | NT 4 | 103.4 | 63.1 | +6% |
| down | LPF 4／16／64 | 235～238（16%） | 91 | +54% |
| down | NT 2＋stages 4 | 84.1（45.6%） | 65.8 | +11% |

（24／48 SM 的趨勢相同，全表在 `results/a0/x3c_849697/x3m_v2.jsonl`。）

- **ncu stall（40 SM 對照）。**
  - up：long scoreboard 3.78、barrier 1.45，warp 活躍 3.9／SMSP-cycle，xbar→L1 每 SM 82 GB/s。
  - down：long scoreboard 2.71、not selected 2.42，xbar→L1 每 SM 73 GB/s。
- **觀察。**
  - NT 沒有在 40 SM 變快，整卡反而變慢 6%～11%。
  - K 迴圈內預取讓 kernel 慢 2～3 倍。推論：迴圈裡有 `is_pure=False` 的 inline asm，Triton 的軟體 pipeline 沒辦法再把 TMA 載入提前，載入變成序列化。沒有看 TTGIR 確認。
  - 上一節 CTA 開頭一次預取的版本也是變慢。
- **推論。** 每 SM 讀入速率只有上限 158 GB/s 的一半左右，主要 stall 是 long scoreboard（等 scale 與 metadata 的 global load）。Triton 這個 kernel 的結構（每個 CTA 一個小 tile、沒有 warp specialization）在少 SM 時撐不起在途量。

### 下一步
1. **FA3 decode。** 要拿掉 8 倍的 padding 浪費，有兩個方向：
   - swap-AB decode kernel：S^T＝K·Q^T，M＝key（128），N＝8 個 q head；PV 一樣處理。這樣 wgmma 的 M 都是有效列；
   - 或改用 FlashDecoding 式的 split-KV CUDA-core decode。
   - 兩者都是新 kernel，不是改參數。D（2 CTA/SM）的整卡已經快 4%，可以先留著當備案。
2. **fused_moe。** 改用有 warp specialization 的 persistent kernel：Triton 3.7 有 `tl.range(..., warp_specialize=True)`，這次沒試；或用 DeepGEMM／CUTLASS 的 grouped GEMM。讓 producer warp 獨立帶深的 TMA pipeline，並把 scale 與 metadata 的 load 移出依賴鏈。
3. **（記錄，先不做）互補與功耗。** 功耗約佔並行干擾的 55%～80%（X3（續）），呼應 vPower 原題。kernel 做完後要量：prefill 限 SM（84→72→60）或限功耗（降 prefill 的 SM 時脈／功耗上限）時，decode 的時脈與每層時間能換回多少。

## X3（續三）：先試現成的替代 kernel（decode attention、decode MoE；2026-11-24 10:50～）

- **job。** 849744 hgpn001（attention 主表；MoE 那段因為沒有初始化 TP group 而失敗）、849748 hgpn001（HND layout、MoE 主表、attention ncu）、849808 hgpn001 與 849960 hgpn005（flashinfer CUTLASS MoE 的 JIT 編譯，都沒有編完；849960 已 scancel）。
- **健康檢查。** 每個 job 開頭都有做，都過關：GEMM 與參考值相差 ≤5%（看到的最大 +3.2%），沒有 0x8／0x80。
- **送出前查 SU。** 全帳號今天 2,049～2,188 SU，低於上限 2,900。
- **工具。** `src/pd/x3_attn_alt.py`、`src/pd/x3_moe_alt.py`、`jobs/x3alt.job.sh`。原始資料在 `results/a0/x3alt_<job>/`。
- **與 SGLang 參數的對應。** decode 與 prefill 可以用不同 backend（`--decode-attention-backend`、`--moe-runner-backend`）。這一節的每個候選，都是那些參數背後實際會呼叫的 kernel，用同一份輸入直接呼叫。

### decode attention（bs=128、ctx 1536、32／4 heads、d=128、bf16 KV）

- **方法。** 所有 page size 用同一份邏輯 KV：把 page 1 的池子依 page table 收集成 page P，物理 page 順序再打散。所以每個 backend 都應該得到同一個輸出。
- **參考。** FA3 page 1 整卡的輸出。page 1 時 FA3 用 `sm_margin=132−n`。
- **時間與有效 %。** 有效 %＝403 MB ÷ 時間 ÷ 4,591 GB/s。L2 flush＋queue-ahead，`plan()` 不計時，15 次中位數。

| backend | page | 40 SM µs（有效 %） | 48 SM µs | 整卡 µs | 對 FA3 page 1 |
|--|--:|--:|--:|--:|--|
| FA3（現行） | 1 | 218.2（40.2%） | 190.6 | 119.7 | 參考 |
| FA3 | 256 | 207.5（42.3%） | 178.7 | 116.7 | **逐位元一致** |
| FlashInfer CUDA-core decode | 1 | 817.6（10.7%） | 694.8 | 274.3 | max rel 3.7e-3 |
| FlashInfer CUDA-core decode | 256（NHD／HND） | 816.1／817.2 | 693.2／694.3 | 271.6／272.5 | 3.7e-3 |
| FlashInfer tensor-core decode | 1 | 235.8（37.2%） | 207.9 | 118.9 | 3.7e-3 |
| FlashInfer tensor-core decode | 64 | 200.4（43.8%） | 175.9 | 115.4 | 3.7e-3 |
| **FlashInfer tensor-core decode** | **256** | **199.2（44.0%）** | **175.4** | **114.7** | 3.7e-3 |
| FlashInfer tensor-core decode，HND | 256 | 197.5（44.4%） | 176.8 | 114.7 | 3.7e-3 |
| FlashInfer tensor-core decode，HND | 64 | 40 SM 時錯誤（`PrefillSplitQOKVIndptr`） | 174.5 | 114.9 | 3.7e-3 |
| XQA（`sm_count`＝分區大小） | 64 | 230.0（38.1%） | 196.0 | 116.6 | 3.7e-3 |
| XQA | 128（NHD／HND） | 232.2／232.0 | 197.8／197.5 | 117.1／116.4 | 3.7e-3 |

- **ncu（40 SM，application replay）。** DRAM%：FA3 page 1 39.4%、FA3 page 256 41.0%、FlashInfer tensor-core page 256 44.0%（grid 512）、XQA page 64 35.8%（grid 512）。每個 backend 的 DRAM 讀量都是 404～405 MB，與 KV 大小相同。
- **沒有試到的。**
  - FlashInfer 的 trtllm-gen decode 只支援 Blackwell。
  - cuDNN decode 沒有試。
  - XQA 只接受 page 16～128，所以 page 1／256 不能用。

**觀察。【已證，microbench】**
- 現成的 decode attention 在 40 SM 都停在有效 36%～44%。最好的是 FlashInfer tensor-core decode 加大 page（64 或 256）：199 µs，比現行 FA3 page 1 快 9%，整卡 114.7 µs 也快 4%，所以整卡沒有變慢。
- FA3 只把 page 1 換成 256（TMA 路徑），就快 5%，而且逐位元一致。
- FlashInfer 的 CUDA-core decode 對 GQA 8 不浪費 MMA 列，但慢 3.7 倍。
- 換 HND layout 沒有差別，所以存取 pattern（每個 head 256 B／列、間隔 1 KB）不是原因。

**推論。**
- 不同實作（FA3、FlashInfer、XQA）都停在同一個每 SM 速率，CUDA-core 版更慢。這表示 40 SM 時 decode attention 是算力綁：GQA 8 的 tile 補到 64 列（或 MMA 的 16 列），wgmma／mma 與 exp 都做了多倍的工。
- 估算：不補列時 40 SM 約 11 µs 的 tensor 工作，補成 64 列約 86 µs，加上 exp 約 40 µs，量級和實測相符。
- 要再快，需要不補列的 kernel（swap-AB，讓 key 當 M 維），現成的裡面沒有。

### decode MoE（整層：給定路由 → 輸出，含各自的前後處理）

- **方法。** 隨機 FP8 block-128 權重，真實 topk（112 個 expert），隨機路由權重。用 1-rank 的 TP group 初始化（out-of-place 的 fused_moe 需要）。
- **參考與有效 %。** 參考是 Triton 整卡的輸出。有效 %＝528 MB 權重 ÷ 時間 ÷ 4,591 GB/s。
- **SGLang 現成可用的 backend。**
  - `hpc_ops` 沒有安裝。
  - `flashinfer_trtllm` 只支援 Blackwell。
  - SGLang 的 `flashinfer_cutlass` 只接 per-tensor FP8，所以用 flashinfer API 直接測 block-scale（`use_deepseek_fp8_block_scale`，SM90 專用）。
  - Marlin 是 W8A16，數學不同，沒有測。

| backend | 40 SM µs（有效 %） | 48 SM µs | 整卡 µs | 前／GEMM／後（40 SM，µs） | 對 Triton |
|--|--:|--:|--:|--|--|
| **Triton fused_moe（tuned，現行）** | **235.9（48.8%）** | **209.1** | **167.6** | 整個 fused（含 align、quant、act、sum） | 參考 |
| DeepGEMM masked（`set_num_sms(n)`） | 334.7（34.4%） | 290.6 | 196.9 | 18.7／312.5／10.0 | max rel 1.7e-2 |
| DeepGEMM compact（contiguous） | 468.3（24.6%） | 412.3 | 317.7 | 63.0／399.7／10.7 | 5.2e-3 |
| SGLang CUTLASS（`cutlass_fused_experts_fp8`） | 395.6（29.1%） | 318.1 | 200.4 | 整個 fused | 5.2e-3 |
| flashinfer CUTLASS block-scale | **沒有量到**：JIT 要編 247 個 object，4 CPU 下 33 分鐘只編了 54 個 | | | | |

**觀察。【已證，microbench】**
- 已量完的現成 MoE backend，在 40／48 SM 和整卡都比 tuned Triton 慢。
- DeepGEMM masked 光 GEMM 部分（312 µs）就比 Triton 整層（236 µs）慢。前後處理另加約 29 µs。
- DeepGEMM 是為 DeepEP low-latency 的大 M 情境設計的。這裡每個 expert 只有約 9 個 token，masked layout 每個 expert 補到一個 block。
- DeepGEMM masked 的 max rel 1.7e-2 比其他高。推論是 masked 路徑中間結果的量化方式不同（SiLU 後直接量化成 FP8），沒有查證。

- **flashinfer CUTLASS block-scale MoE 沒有量。** 這條在 SGLang 裡也沒有接到 FP8 block-scale 模型（SGLang 的 flashinfer_cutlass 只接 per-tensor FP8）。JIT 要 247 個 object，照 4 CPU 的速度估計還要約 2 小時，也就是約 5 個 job、約 45 SU，所以停下。要測的話，應該在一個允許多 CPU 的編譯 job 裡先把 JIT cache 編好，cache 位置設 `FLASHINFER_WORKSPACE_BASE=/work/$USER/vp/fi_ws`，目前已編 54 個。

### 結論（續三）
1. **decode attention。** 現成的候選裡最好的是 FlashInfer tensor-core decode 配 page ≥64：40 SM 199 µs（有效 44%），比現行 FA3 page 1 快 9%，整卡也快 4%。FA3 只換 page 256 就快 5%，而且逐位元一致。兩者都離 85% 很遠。不同實作都停在同一個速率，所以判斷是「補列造成的算力浪費」，不是記憶體路徑。
2. **decode MoE。** DeepGEMM masked／compact、SGLang CUTLASS 都比 tuned Triton 慢（40 SM：335／468／396 µs 對 236 µs），整卡也比較慢。DeepGEMM 的前後處理約 29 µs（masked）～74 µs（compact）。flashinfer CUTLASS 沒有量到。
3. **能直接用的改進。** decode 用 page 256（FA3），或換 FlashInfer tensor-core decode。後者要 SGLang 的 decode attention backend 支援這個 page size，在 serving 裡沒有驗證。兩者在 40 SM 只省 5%～9%。

### 下一步（要寫新 kernel，先回報）
1. **swap-AB 的 FA3 decode。** S^T＝K·Q^T，讓 key 當 wgmma 的 M 維（128），8 個 q head 當 N 維；PV 同理。目標是去掉約 8 倍的 tensor／exp 浪費。現成的 kernel 裡沒有不補列的 tensor-core decode。
2. **fused_moe。** Triton `tl.range(..., warp_specialize=True)` 的 persistent 版本。現成的 grouped GEMM 在 bs=128 decode 都輸給 tuned Triton。
3. **（記錄）** kernel 做完後，量 prefill 限 SM／限功耗能換回多少 decode 時脈與速度。

### SU（續三）
849744 1:39、849748 11:58、849808 26:04、849960 7:05，billing 都是 4。合計 4 × 2,806 s ÷ 3600 × 5 ≈ **15.6 SU**，其中 flashinfer JIT 約 11 SU 沒有產生數字。送出前全帳號今天 2,049～2,327 SU。

## X3（續四）：不補 64 列的 GQA split-KV decode attention，Triton 原型（2026-11-24 11:45～）

- **coordinator 的估算核對過了。** KV＝128 × 1536 token × 4 kv head × 128 × 2 B ×（K＋V）＝402.7 MB。FA3 整卡 119.7 µs 換算 3.36 TB/s，是峰值 4,591 的 73%。所以整卡已接近頻寬上限，新 kernel 主要幫的是小分區。
- **工具。** `src/pd/x3_swap.py`、`jobs/x3swap.job.sh`。
- **job。** 849984 hgpn001（smoke）、849987 hgpn005（全掃描）。健康檢查都過關（GEMM +2.0%、+2.3%）。送出前查過：全帳號今天 2,337 SU。SU 是 4 ×（13＋107）s ÷ 3600 × 5 ≈ **0.7 SU**。
- **kernel。**
  - stage 1 的 grid＝（batch, kv head, split）。每個 program 處理一個 kv head 的 8 個 q head，一個 split 的 key。迴圈裡依 page table 載入 K／V tile，online softmax（fp32、exp2），P 轉 bf16 再做第二個 GEMM，最後寫出該 split 的正規化 O 與 lse。
  - stage 2 依 lse 合併所有 split。**計時包含 stage 2。**
  - 介面與 FA3 page 256 相同：NHD `[pages, 256, kv_heads, 128]`＋page table `[batch, 6]`。
- **Triton 的限制。** `tl.dot` 每一維都要 ≥16，所以 q head 那一維只能是 16，8 列有效，浪費 2 倍。FA3 是 64 列裡 8 列有效，浪費 8 倍。wgmma N＝8 的版本要用 CuTe 寫，還沒做。
- **兩種排法。**
  - SWAP=1：S^T＝K·Q^T（M＝key）、O^T＝V^T·P^T（M＝128）。
  - SWAP=0：S＝Q·K^T（M＝16 個 head）、O＝P·V。
- **掃描。** BLOCK_N {32,64,128} × split {1,2,3,4,6,8,12} × warps {4,8} × stages {2,3,4} × SWAP，共 240 組，每個 SM 數各掃一次。前三名再量 15 次。

| kernel | 40 SM µs（有效 %） | 48 SM µs | 整卡 µs（有效 %） | 對 FA3 page 1 |
|--|--:|--:|--:|--|
| FA3 page 1（現行） | 217.9（40.3%） | 189.5 | 119.5（73.4%） | 參考 |
| FA3 page 256 | 207.0（42.4%） | 178.4 | 117.0（75.0%） | 逐位元 |
| **x3_swap**（40／48 SM：BLOCK_N 128、split 1～2、w4、st3～4、SWAP=0；整卡：BLOCK_N 64、split 1） | **186.9（46.9%）** | **162.7（53.9%）** | **112.2（78.2%）** | max rel 3.7e-3 |

（其他 kernel 對 FA3 也都是 3.7e-3：bf16 輸出加上不同的累加順序，沒有 NaN。）

- **觀察。【已證，microbench】**
  - 40 SM 時比 FA3 page 1 快 14%、比 page 256 快 10%。48 SM 快 14%／9%。
  - 整卡 112.2 µs，比 FA3 快 4%～6%，所以整卡沒有變慢。整卡已經 78%，接近頻寬上限，收益本來就小，與 coordinator 的估算一致。
  - Triton 裡 SWAP=1 反而比較慢（40 SM 最佳 231.7 vs 186.6 µs）。M＝key 的 tl.dot 搭配 trans(V) 時 layout 轉換比較貴（推論）。
  - split 超過 2 就變慢（split 4：228 µs），因為 stage 2 與 partial O 的流量加上去了。
  - 40 SM 還是只有 47%，離 85% 很遠。
- **下一步。**
  1. ncu 看這個版本在 40 SM 被什麼卡住（tensor／exp／long scoreboard）。
  2. 用 CuTe 寫 wgmma N＝8 版本，連 2 倍的浪費也拿掉，K／V 改 TMA（page 256 時每個 tile 是連續的）。
  3. 如果 ncu 顯示瓶頸不在算力，就要回頭看每 SM 的在途量（每個 program 只有一個 KV stream）。

### x3_swap v1 的 ncu（job 850001 hgpn001，kernel replay；850000 用 application replay 失敗，作廢）

| 設定 | kernel | µs | DRAM % | grid | 每 SM CTA 上限（smem/reg） | warp 活躍 | tensor % | XU（exp）% | issue % | xbar→L1 每 SM | 主要 stall（每 issue） |
|--|--|--:|--:|--:|--|--:|--:|--:|--:|--:|--|
| 40 SM，N128 S2 st3 | stage 1 | 171.3 | 49.9 | 1,024 | 3／4 | 18.2% | 20.2 | 7.7 | 29.8 | 59 GB/s | long sb 3.19、short sb 2.26、wait 1.54、barrier 0.71 |
| 40 SM，N128 S2 st3 | stage 2（combine） | 11.0 | 8.0 | 4,096 | — | 86% | 0 | 13.6 | 63.4 | — | short sb 6.55、long sb 3.98 |
| 40 SM，N128 S1 st3 | stage 1 | 172.4 | 49.1 | 512 | 3／4 | 17.8% | 21.0 | 8.0 | 28.3 | 59 GB/s | long sb 3.24、short sb 2.40、wait 1.62 |
| 40 SM，N128 S1 st3 | stage 2 | 10.7 | 4.1 | 4,096 | — | 86% | 0 | 14.1 | 70.2 | — | short sb 5.54 |
| 整卡，N64 S1 st4 | stage 1 | 96.6 | **87.4** | 512 | 5／6 | 24.3% | 11.3 | 4.7 | 19.1 | 32 GB/s | long sb 12.4 |
| 整卡，N64 S1 st4 | stage 2 | 5.1 | 8.7 | 4,096 | — | 70% | 0 | 11.8 | 54.6 | — | — |

**判讀。**
- **40 SM 不是算力綁。【已證】** tensor 20%、XU 8%、issue 30%，都遠低於上限。主要 stall 是 long scoreboard（等 global load）、short scoreboard（shared memory／layout 轉換），以及 wait。每 SM 讀入只有 59 GB/s，每 SM 上限是 158。
- **推論。**
  - 每 SM 只駐留 3 個 program（smem 限制），每個 program 一次只有一條 KV 流。
  - 迴圈裡的 page id 是相依的 global load（先讀 page table 才能算 K／V 位址），Triton 的軟體 pipeline 可能沒有把它提前。
  - 依 coordinator 的規則，下一步是先在 Triton 版加大在途量，不寫 CuTe。
- **combine 白花時間。【已證】** split 1 時 stage 2 純屬多餘，40 SM 時約 11 µs（佔 6%）。
- **整卡。** stage 1 已到 DRAM 87%。

### v2 的改動
- page id 在迴圈前一次讀進暫存器，迴圈內用 `tl.where` 選，不再有相依 load。
- split 1 時 stage 1 直接寫 bf16 輸出，不跑 combine。
- 掃描 stages 到 6、BLOCK_N {64,128}、split {1,2,3,6}。

### colocate 公平性（記錄）
新 kernel 在整卡也比 FA3 快（v1：119.5→112.2 µs，約 6%），所以 colocate baseline 也能用它。之後比 serving 時，colocate 臂的 decode attention 也要換成同一個 kernel，否則 PD 分離臂的收益會被高估。

### 健康檢查加「滿載 SM 時脈」：照設計沒有鑑別力（coordinator 決定 3；job 849968 hgpn001、849976 hgpn141）

- **做法。** `src/pd/health2.py`（pack5 用）：閒置 GEMM 之外，再讓每張卡連續跑 60 秒 bf16 8192³ GEMM，取後半段 SM 時脈的中位數，記成 `load_mhz`。
- **結果。**
  - hgpn001（serving 時約 1,920 MHz，正常）：1,440 MHz，reason 0x4（撞功耗上限）。
  - hgpn141（serving 時 1,725 MHz，慢節點）：1,470 MHz，同樣 0x4。
  - 連續 GEMM 會讓每張 H200 都撞到 700 W 上限，好壞兩台的時脈幾乎相同，差異反而落在 serving 時的功耗效率上。【已證】
- **結論。** coordinator 提的「<1,850 MHz 就排除」在這個負載下會排除所有節點，所以 `MIN_LOAD_MHZ` 預設為 0：只記錄，不排除。手動維持排除 hgpn101～177。
  - 要能鑑別，需要接近 serving 的負載（記憶體綁、功耗約 600～650 W），再看時脈或「每瓦時脈」。還沒做。

### P5（多個 prefill 同時在途）的 IMA（coordinator 決定 2）

| job | 負載 | 結果 |
|--|--|--|
| 849763（上一輪） | (a) 2048/256，13 req/s | IMA，server 崩潰在 decode 步後的 `decode_stream.synchronize()` |
| 849968 g0／g1 | (d) 512/32，4／8／16 req/s，有／無 `CUDA_LAUNCH_BLOCKING` | 都沒有出錯 |
| 849990 | (a) 13 req/s，`CUDA_LAUNCH_BLOCKING=1` | 沒有出錯（launch blocking 把競爭藏掉了） |

**讀碼找到的競爭。【推論，強】**
- N=1 的解耦迴圈，每次把 prefill 合併進 running batch 之後，會 `prefill_stream.synchronize(); decode_stream.synchronize()`。
- 我的 N>1 版只在「沒有東西在途」時才同步。所以 batch 1 合併時，`merge_batch` 產生的 running-batch tensor（`seq_lens`、`req_pool_indices` 等的 torch.cat）是排在 prefill stream 上、batch 2 的 prefill 後面。下一個 decode 步卻馬上在 decode stream 上讀它們，讀到的是還沒寫好的記憶體，於是 IMA。
- 這也說明了三件事：launch blocking 讓一切變同步，所以不會出錯；短輸出、低 rate 時很少有兩個 prefill 同時在途；只有長 prompt 在負載下才撞得到。
- 這不是 prefill graph 的靜態輸入 buffer 被覆寫：兩個 batch 都在同一條 stream 上依序跑。

**修法（`src/pyhook9`）。**
- N>1 時，合併與 `process_batch_result` 改在 decode stream 上做。合併前 batch 1 的 completion event 已經完成，所以合併的結果按順序排在下一個 decode 步之前，不必等 batch 2。
- 沒有加等待 batch 2 的柵欄。
- **smoke 失敗（job 850012 hgpn？，(a) 13／15 req/s）**：pd_prio_g 正常；pd_prio_g2 在 13 req/s 又出現 IMA，位置相同（decode 步後的 `decode_stream.synchronize()`）。**上面的推論至少不是唯一原因。停下回報。**
  - 其他候選，都沒查：
    - batch 2 組裝時，從 running batch 釋放的 KV slot 被重新分配給 batch 2。decode stream 上前一步的 kernel 若還沒完成，就和 prefill stream 上的寫入衝突。
    - `update_running_batch` 在 decode stream 上改 running batch，同時 worker 2 的 ForwardBatch 正在讀 req_to_token。
- **SU。** 849968 7.7、849990 3.1、849976 0.2、850012 11.4，合計約 22 SU（≤30）。

### v2 結果（job 850006 hgpn001 掃描；850010 hgpn004 ncu）

| kernel | 40 SM µs（有效 %） | 48 SM µs | 整卡 µs（有效 %） | 數值 |
|--|--:|--:|--:|--|
| FA3 page 1 | 217.5（40.3%） | 189.2 | 119.2（73.6%） | 參考 |
| FA3 page 256 | 206.5（42.5%） | 177.4 | 117.2（74.9%） | 逐位元 |
| x3_swap v1 | 186.9（46.9%） | 162.7 | 112.2（78.2%） | 3.7e-3 |
| **x3_swap v2**（40／48：N128 S1 w4 st2；整卡：N64 S1 w4 st2） | **173.6（50.5%）** | **150.2（58.4%）** | **106.5（82.4%）** | 3.7e-3 |

- v2 在 40 SM 比 FA3 page 1 快 20%、比 page 256 快 16%；整卡快 11%／9%。
- ncu（40 SM，N128 S1 st2）：stage 1 169.1 µs、DRAM 50.0%、tensor 21%、XU 8%、issue 29%、每 SM 讀入 60 GB/s。主要 stall：long scoreboard 3.14、short scoreboard 2.67、wait 1.47。
- 每 SM 的讀入速率和 v1 一樣，v2 的收益幾乎全來自拿掉 combine。也就是說「page id 提前讀」對 stall 沒有作用。【已證：數字；推論：原因】
- 仍然卡在 long scoreboard，不是算力。

### 整卡為什麼比 FA3 快（FA3 page 256 vs x3_swap v2，132 SM）

- **job。** FA3 的 ncu 用 x3_attn_alt harness 的 application replay：850018 hgpn013 成功。850014、850016、850017 失敗（LaunchFailed／Unknown Error；指標多、或與 green context 混在同一個 process 時會出現；hgpn004 另有一次 prepare kernel 無法 profile）。
- x3_swap 用 kernel replay：850010 hgpn004。

| | FA3 page 256 | x3_swap v2（N64 S1 st2） |
|--|--|--|
| 額外 kernel | `prepare_varlen_num_blocks` 5.8 µs（grid 1，0 byte），在主 kernel 前序列執行；**沒有 combine**（num_splits=1） | 沒有（split 1 直接寫輸出） |
| 主 kernel | 102.8 µs，DRAM 81.9% | 96.9 µs，DRAM 87.3% |
| DRAM 讀／寫 | 403.8 MB／0.86 MB | 403.7 MB／2.72 MB |
| grid／wave | 132 個 persistent CTA，每 SM 1 個；512 個 tile 平均每 CTA 3.88 個，最後一輪約 88% 滿 | 512 個 CTA 不 persistent，每 SM 最多 5 個（smem），0.78 wave，全部同時駐留 |
| 主要 stall | （page 1，849720）long sb 5.59、wait 1.55、barrier 1.14 | long sb 13.25、short sb 2.61、barrier 2.06 |

**結論。**
- **【已證】** 兩邊讀的 KV 量相同（403.7～403.8 MB），所以快不是因為少讀。
> [!superseded] 850045 更正：帶預先算好 `scheduler_metadata` 的 FA3（不跑 prepare kernel），整卡 116.7 µs，只比 117.0 快 0.3 µs。所以 prepare kernel 在 event 時間裡幾乎都被重疊掉了（推論是 PDL），**不是**差距的來源。下面兩點保留原紀錄。
- **【已證】** event 時間差 10.7 µs（117.2→106.5）裡：
  - 約 5.8 µs 是 FA3 在沒有 `scheduler_metadata` 時另外跑的 `prepare_varlen_num_blocks` kernel；
  - 約 5.9 µs 是主 kernel 本身（DRAM 81.9%→87.3%）。
- **【更正後】**
  - 【已證】ncu 的主 kernel 差 5.9 µs，FA3 是 102.8，x3_swap 是 96.9。
  - 【推論，未驗證】event 差距其餘約 4.6 µs，可能來自 FA3 呼叫本身的額外開銷（PDL 等待、launch）。
- **【推論】** 主 kernel 的差距來自 FA3 的 persistent 排程：每 CTA 3.88 個 tile，最後一輪不滿，加上每個 tile 的起動成本。x3_swap 是一次駐留完的單一 wave。
- **注意。**
  - 帶 `scheduler_metadata` 的 FA3 量過了（850045）：40／48／132 SM 分別是 206.0／177.7／116.7 µs，與不帶幾乎相同。所以 serving 裡整卡的收益應該與這裡量到的相近（約 9%），不會因為預先算 metadata 而消失。
  - colocate 臂也應該換成這個 kernel（見前面「colocate 公平性」）。

### v3：K／V 改用 TMA（Triton tensor descriptor；job 850045 hgpn013）

- **改法。** page 256 時，一個 kv head 在一頁裡的 BLOCK_N 列，正好是 `[pages×256, kv_heads×128]` 這個 view 的一個 2-D box。所以 K／V 改成 `TensorDescriptor.load`，讓 TMA＋mbarrier 載入，其餘不變。
- **掃描。** BLOCK_N {64,128} × split {1,2} × warps {4,8} × stages {2～5} × TMA {0,1}。stages ≥4（BLOCK_N 128）會超過 smem，共 24 組跳過。健康檢查 GEMM +1.2%。

| kernel | 40 SM µs（有效 %） | 48 SM µs | 整卡 µs（有效 %） | 數值 |
|--|--:|--:|--:|--|
| FA3 page 1 | 217.1（40.4%） | 188.9 | 119.3（73.5%） | 參考 |
| FA3 page 256 | 206.1（42.6%） | 177.6 | 117.0（75.0%） | 逐位元 |
| FA3 page 256＋scheduler_metadata | 206.0（42.6%） | 177.7 | 116.7（75.1%） | 逐位元 |
| x3_swap v2（pointer load） | 173.8（50.5%） | 149.5 | 107.3（81.7%） | 3.7e-3 |
| **x3_swap v3（TMA；N128 S1 w4 st2，整卡 N64）** | **159.5（55.0%）** | **137.5（63.8%）** | **106.2（82.6%）** | 3.7e-3 |

- **40 SM。** 比 FA3 page 1 快 27%、比 page 256 快 23%。TMA 比 pointer load 快 8%。
- **整卡。** 比 FA3 快 9%～11%，所以整卡沒有變慢。整卡時 TMA 與 pointer load 只差 1%，因為已經是頻寬綁。
- **距目標。** 40 SM 還差很多（55% 對 85%）。
- **下一步。**
  1. Triton `tl.range(..., warp_specialize=True)`，讓 producer warp 獨立地提前發 TMA。
  2. 如果不夠，CuTe 版的 wgmma N=8＋warp-specialized TMA pipeline。

### v4：Triton warp specialization（job 850067 hgpn013）

- **改法。** 迴圈改成 `tl.range(..., warp_specialize=True)`（Triton 3.7），其餘同 v3（TMA）。在 sm_90a 編得過，數值相同（3.7e-3）。健康檢查 GEMM +1.5%。

| 設定 | 40 SM µs（有效 %） | 48 SM µs | 整卡 µs |
|--|--:|--:|--:|
| v3 TMA，不做 WS（N128 S1 w4 st2） | **158.9（55.2%）** | **137.5（63.8%）** | 106.3（82.5%，N64） |
| v4 TMA＋WS（最佳） | 178.3 | 148.3 | **105.8（82.9%，N128 st3～4）** |

- **ncu（40 SM）。**
  - v3：153.3 µs，DRAM 55.2%，每 SM 3 個 CTA（smem 與 reg 都限 3～4），warp 活躍 18%，tensor 24%、XU 9%、issue 23%，每 SM 讀入 66 GB/s。主要 stall：long scoreboard 5.19、short scoreboard 3.03、wait 1.95。
  - v4：168.0 µs，DRAM 50.4%，long scoreboard 9.67。
- **觀察。【已證】**
  - WS 在 40 SM 反而慢 12%。整卡差 <0.5%。
  - TMA 版仍然是 long scoreboard 為主（等 TMA 完成的 mbarrier），算力只用了 1/4。每 SM 只有 3 個 CTA、每個 CTA 一條 KV 流。
- **推論。**
  - Triton 這個結構能用的旋鈕（stages、BLOCK_N、split、TMA、WS）都試過了。40 SM 的上限約在 55%。
  - 要再往上，需要每 SM 同時有更多 KV 在途，而不是更多 CTA：
    - 一個 CTA 同時處理多個 kv head 或多個 batch row，多條 TMA 流共用一個 pipeline；
    - 或用 CuTe 寫 producer warp 帶深 pipeline（stage 數不受 Triton 的 smem 配置限制），配合 wgmma N=8。
- **到這裡的結果（Triton v3）。**
  - 40 SM：158.9 µs、有效 55.2%（FA3 page 1 是 217.1 µs、40.4%）。
  - 整卡：106.3 µs（FA3 119.3 µs）。
  - 數值 max rel 3.7e-3。

### v5：一個 CTA 同時處理多條 KV 流（job 850080 hgpn013；850078 有 constexpr 錯誤，作廢）

- **做法。** 一個 CTA 負責同一個 batch row 的 NS 個相鄰 kv head。這 NS×8 個 q 列對 `[BLOCK_N, NS×128]` 的 K／V tile 排成 block-diagonal（非自己 head 的欄位填 0）：
  - S＝Q_bd·K^T 直接得到每列自己 head 的分數。NS＝2 時 16 列全部有效，沒有補列。
  - O＝P·V 只取對角區塊。
  - TMA box 一次讀 NS 個 head 的連續 512 B 列。
- **代價。** NS=2 時每個 KV byte 的 MAC 數與 v3 相同（補列換成零區塊）；NS=4 時是 2 倍。
- **掃描。** NS {2,4} × BLOCK_N {32,64,128} × split {1,2} × warps {4,8} × stages {2,3,4} × TMA {0,1}（NS=4 的 TMA 寬度超過 256，不允許），v3 的最佳設定也在同一個 job 重跑。超過 smem 的組合有 108 組。健康檢查 GEMM +1.5%。

| kernel | 40 SM µs（有效 %） | 48 SM µs | 整卡 µs（有效 %） | 數值 |
|--|--:|--:|--:|--|
| v3（同 job 重跑；N128 S1 w4 st2 TMA） | **158.5（55.3%）** | **137.0（64.0%）** | 116.9（N128；整卡最佳仍是 N64：106.3） | 3.7e-3 |
| v5 NS=2（最佳：N64、40 SM S2／其他 S1、w4、st2、TMA） | 174.0（50.4%） | 138.2（63.4%） | 106.9（82.0%） | 3.7e-3 |
| v5 NS=4（最佳） | 320.4 | 263.4 | 115.4 | 3.7e-3 |

- **觀察。【已證】**
  - 多條流沒有幫助：NS=2 在 40 SM 慢 10%，48 SM 打平，整卡打平。NS=4 因為 MAC 加倍而大幅變慢。
  - 每 SM 能駐留的 CTA 數由 smem 決定。NS=2 的 tile 大一倍，駐留的 CTA 就少一半，每 SM 的在途量沒有增加。
- **結論。** v5 停在 <70%，依指示下一步是 CuTe 版。**v3 仍是目前的 decode attention 候選。**
- **推論（為什麼 Triton 停在約 55%）。**
  - v2～v5 換了 tile 大小、stage 數、TMA、WS、多條流，40 SM 時每 SM 讀入都在 60～66 GB/s 之間。
  - 卡住的不是在途 byte 的上限，而是每個 tile 的串行成本：等 TMA、dot、softmax、dot，一個 warpgroup 依序做完，下一個 tile 的 TMA 要等這一輪的 consumer 釋放 buffer。
  - Triton 沒辦法讓 producer 不受 consumer 牽制，而且提前好幾個 tile（WS 版在 Hopper 上反而慢）。

### CuTe 版的計畫（排在 serving 接入之後；使用者 11-24 決定先接 v3）
- 從 FA3 的 Hopper 骨架（`hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp`）改，編譯沿用 `jobs/x3fb.job.sh`，在計算節點並行編。
- **producer warp。** TMA 一次讀一頁裡的 K／V tile（page 256 時連續），stage 數依 smem 設到 4～6，不受 consumer 牽制。
- **swap-AB 的 wgmma。**
  - S^T＝K·Q^T：M＝64 個 key、N＝8 個 q head、K＝128。
  - O^T＝V^T·P^T：M＝128、N＝8、K＝key。
  - V 用 MN-major 運算元；P^T 每輪寫 smem（wgmma 的 B 只能從 smem 讀）。
- **softmax。** 沿 M（key）歸約，要寫跨 warp 的 smem 歸約（FA3 原本沿 N、在 thread 內歸約）。
- **輸出。** epilogue 轉置寫回。
- **其他。** split-KV 只在需要時用，combine 計時。介面沿用 FA3 page 256。
- **成本。** 不是改參數，是重寫 mainloop 的 MMA／softmax，預計要多個工作階段。

## X3（續五）：v3 decode attention 接進 serving，smoke（job 850114 hgpn008；先前 850100 hgpn004、850104 hgpn013 被 load clock 規則擋下）

### 用法（給接手的 agent）
- **hook。** `src/pyhook10/`（nano4：`$VP_DIR/pyhook10/`），是 pyhook8 的超集。新增的 `vp_dec_attn.py` 是 kernel，`sitecustomize.py` 最後一段是替換邏輯。
- **開關。**
  - `PYTHONPATH=$VP_DIR/pyhook10 VP_DEC_ATTN=v3` 打開。
  - `VP_DEC_ATTN_LOG=1` 印呼叫次數與 fallback 原因。
  - `VP_DEC_ATTN_BN`／`_WARPS`／`_STAGES` 預設 128／4／2。
- **範圍。**
  - 只替換 `FlashAttentionBackend.forward_decode` 裡的 `flash_attn_with_kvcache`：純 DECODE batch，含 decode CUDA graph 的 capture。
  - extend、prefill、mixed-chunk（mixed batch 走 `forward_extend`）不動。所以 mixed4096 只有純 decode 的步會換到。
  - 不支援的情況自動退回 FA3：page size 不是 128 的倍數、非 bf16 KV、sinks、descale、softcap、sliding window、cascade、q_len>1。
- **page size。** 需要 `--page-size 256`（job 的 arm 名後綴 `_p256`）。
- **job。** `jobs/x3srv.job.sh` 由 a0srv8 改來：arm 名加 `_v3` 就打開，所有 arm（開或關）都用 pyhook10，所以 X 與 X_v3 只差 `VP_DEC_ATTN`。第一步是 kernel 閘門 `src/pd/x3_decattn_test.py`：可變長度 1～4096、page 256、eager 與 CUDA graph replay 都對 FA3 比。比較用 `src/pd/x3_srv_cmp.py`。
- **健康檢查。** 用 `pd/health2.py`。60 秒 bf16 GEMM 滿載時，**每個節點都功耗封頂在 1,440～1,470 MHz（0x4）**，hgpn004／013／008 與另一個 agent 的 pack 紀錄都一樣，所以 1,850 MHz 的門檻沒辦法套在這個負載上。這裡和 pack5.job.sh 一樣只記錄不擋（`MIN_LOAD_MHZ` 可以設門檻）。850100／850104 就是被這條擋下的，節點本身沒有異常。

### smoke 結果（mixed4096、page 256、workload a：in 2048 / out 256、temperature 0、random-ids）

- **kernel 閘門。** PASS：bs 1／7／64／128，可變長度，max rel ≤1.2e-3（eager 與 graph replay）。
- **server log。** `[vp_dec_attn] installed`，capture 時 v3 被呼叫，0 次 fallback。

| phase | 關（FA3） | 關，重跑 | v3 開 | 關 vs 關重跑 | 關 vs v3 |
|--|--|--|--|--|--|
| warm（64 個同時送） | TPOT p50 13.83 ms | 13.84 | 13.71 | 一致 64/64 | **57/64**（第一個不同字元的中位數：第 50 字） |
| solo（64 個逐一送，bs=1） | TPOT p50 3.76 ms | 3.76 | **4.92（+31%）** | 64/64 | **52/64**（第 7 字） |
| r13（13 req/s、300 個） | TPOT p50 15.11 ms、TTFT p50 80.9 | 15.17、76.6 | 14.90、77.4 | 300/300 | **262/300（87%）**（第 5 字） |

**依指示停在這裡（一致率明顯偏低）。**
- 關 vs 關重跑是 100% 一致，v3 只有 81%～89%，而且常在前幾個字元就分岔。先前不同 kernel 的臂之間是 988～999/1000（例如 pd_prio_g vs chunk）。
- 可能原因：
  - (a) 數值差異造成 greedy 平手翻轉：單層 max rel 約 1e-3，random-ids prompt 的分布很平，容易平手。
  - (b) serving 路徑上有 bug：閘門沒測到的 layout 或 metadata 情況。
  - 目前分不出是哪一個。
- **建議的下一個 smoke（約 5 SU）。** 加一個對照臂 `--decode-attention-backend flashinfer`（另一個與 FA3 不逐位元的 kernel）：
  - 如果它對 FA3 的一致率也是約 87%，就是 (a)；
  - 如果接近 100%，就是 (b)，要查 v3。
  - 另外再加一個真實文字 prompt 的 workload，random-ids 太容易平手。
- **bs=1 變慢。【已證】** solo 的 TPOT +31%：bs=1 時 grid 只有 4 個 CTA（1 × 4 個 kv head）。FA3 會切 split-KV 來填滿 SM。v3 要對小 bs 加 split-KV（combine 也要計時），或小 bs 時退回 FA3。
- **SU。** 850100 與 850104 被健康檢查擋下，各約 1～2 分鐘；850114 跑 13.6 分。billing 4（4 CPU、200G），合計約 5 SU。

### teacher-forced logit 比對（job 850175 hgpn008）

- **方法。** `src/pd/x3_tf.py`：不起 server，用 one_batch 的 load_model／extend／decode。
  - bs=64：32 條真實文字（`x3/x3_textset.json`，由 `src/pd/x3_textset.py` 從 venv 內的英文文本切出）＋32 條 random ids，各 1,024 token。page 256，decode 走 CUDA graph。
  - FA3 先用 greedy 生成 32 步，存下 token 串。FA3 重跑、v3、FlashInfer decode 三個都餵同一串 token，記錄每一步的完整 logits。prefill 一律是 FA3。
  - 比較用 `src/pd/x3_tf_cmp.py`。
- **健康檢查。** GEMM +0%，load clock 1,485 MHz（只記錄）。

| 對 FA3 | prefill logits | 每步每列 max\|Δlogit\| 中位數 | p90 | p99 | 最大 | argmax 一致 | 最差的列 |
|--|--|--:|--:|--:|--:|--:|--|
| FA3 重跑 | 逐位元 | 0 | 0 | 0 | 0 | 100% | — |
| **v3** | 逐位元 | **0.375** | 0.94 | 1.53 | 8.05 | **99.95%** | 10, 62, 29, 44, 33 |
| FlashInfer decode | 逐位元 | **0.375** | 0.94 | 1.79 | 8.52 | **99.95%** | 10, 18, 29, 36, 35 |

- FA3 的 top-1 margin：中位數 4.75、p10 1.63、p1 0.25，<0.1 的佔 0.2%。
- v3 與 FlashInfer 的差異是**同一量級**，逐步看都在 0.30～0.44 之間，沒有特定步驟偏大。最差的列一樣是第 10 列（兩者都約 8）。文字列與 random 列的中位數相同。
- 兩者的 argmax 不一致都是 0.05%（2048 個位置裡 1 個），而且都是在 margin 小於差值的地方翻轉（`flips_with_margin_gt_diff`＝0）。
- **判定（依 coordinator 的判準）。【已證】** v3 的差和另一個正規 backend（FlashInfer）同一量級，**是平手翻轉，不是 bug，v3 可以用**。
- 先前 smoke 的 87% greedy 一致率，是 random-ids 長輸出上的翻轉累積：只要翻一次，後面整串都不同。
- **小 bs 處理。** hook 加了 `VP_DEC_ATTN_MIN_BS`（預設 32）：bs<32 的 decode 退回 FA3（log：`fallback to FA3: bs<32`）。

### serving smoke 第二輪（job 850200 hgpn005，20.9 分；mixed4096、page 256）

- **arm。** FA3（關）、FA3 重跑、v3（`VP_DEC_ATTN_MIN_BS=32`）、`--decode-attention-backend flashinfer`（prefill 仍是 FA3）。
- **workload。**
  - random-ids：warm 64 個、solo 64 個、r13（13 req/s、300 個）。
  - 真實文字 t13：13 req/s、300 個，`x3_textset.json`，輸出 256。
- **健康檢查。** GEMM +1.9%，load clock 1,462 MHz（只記錄）。

| phase | TPOT p50（關／重跑／v3／FlashInfer） | 一致：關 vs 重跑 | 關 vs v3 | 關 vs FlashInfer | v3 vs FlashInfer |
|--|--|--:|--:|--:|--:|
| warm | 13.85／13.86／**13.75**／14.16 ms | 64/64 | 57/64 | 57/64 | 57/64 |
| solo（bs=1，v3 退回 FA3） | 3.76／3.76／3.76／3.85 | 64/64 | **64/64** | 46/64 | 46/64 |
| r13 random-ids | 15.22／15.21／**15.11**／15.90 | 299/300 | 266/300 | 259/300 | 254/300 |
| t13 真實文字 | 9.54／9.54／**9.48**／9.77 | **213/300** | 52/300 | 37/300 | 46/300 |

**觀察。【已證】**
- v3 的一致率和 FlashInfer 同一量級（r13：266 vs 259；warm：同為 57），與 teacher-forced 的結論一致：差異是平手翻轉。
- 真實文字 t13 連「關 vs 重跑」都只有 213/300。文字長度不一，mixed batch 的組成每次不同，FA3 的 extend 也不逐位元，所以這個 workload 本來就不適合看 greedy 一致率。
- bs<32 退回 FA3 之後，solo 64/64 一致，TPOT 3.76 ms 與 FA3 相同，bs=1 變慢的問題解決了。
- **TPOT。** v3 比 FA3 低 0.6%～0.7%（r13、t13、warm），FlashInfer 高 2.4%～4.5%。mixed4096 的 decode 只有純 decode 的步才換到 v3，所以收益小。PD 臂的 decode 全部走 forward_decode，預期收益比較大，但這次沒有量。
- `VP_DEC_ATTN_MIN_BS` 只量了 32。16／64 沒有掃，可以在大輪裡加臂。
- **結論。** smoke 過關，v3 可以交給大輪使用（用法見上面）。colocate 臂（mixed4096）也要加 `_v3`，見「colocate 公平性」。
- **SU。** 850175（teacher-forced）約 5 分、850200 20.9 分，billing 4，合計約 9 SU。

## X3（續六）：fused_moe 的 Triton warp_specialize（job 850265 hgpn003）

- **做法。** 在 SGLang `fused_moe_kernel` 原始碼產生的 v2 kernel 上（`x3_moe.py --ws`），把 K 迴圈改成 `tl.range(0, K, BLOCK_SIZE_K, warp_specialize=True)`。
- **掃描。** num_stages {2,3,4,5} × num_warps {4,8} × N_TILES {1,2}，其餘同對照（moecfg_gc6b_dec：up N128 K128、down N128 K64、TMA）。
- **健康檢查。** GEMM +0.5%，load clock 1,470 MHz（只記錄）。
- **num_warps=4 編不過。** 16 組在 Triton 編譯時 `PassManager::run failed`。

| GEMM | 設定 | 24 SM µs | 40 SM µs（有效 %） | 48 SM µs | 整卡 µs | 數值 |
|--|--|--:|--:|--:|--:|--|
| up | 對照 | 197.3 | **137.1（56.0%）** | 121.6 | 99.0 | — |
| up | WS 最佳（w8 st3） | 241.9 | 155.0（49.5%） | 135.3 | 100.0 | 逐位元 |
| down | 對照 | 123.7 | **84.3（45.5%）** | 75.0 | 59.1 | — |
| down | WS 最佳（w8 st3～4） | 205.0 | 127.8（30.0%） | 109.7 | 61.9 | 逐位元 |

- **觀察。【已證】**
  - warp specialization 在每個 SM 數都更慢：40 SM 時 up +13%、down +52%；整卡 +1%～5%。輸出逐位元一致。
  - 與 decode attention 的 Triton WS（X3 續四 v4）結果相同：在 Hopper＋Triton 3.7 上，自動 WS 沒有讓 producer 提前到有用的程度。
- **persistent 版沒有做。**
  - SGLang kernel 有多處 early return（padding block、filter 的 expert），改成 persistent 迴圈要改成條件區塊；Triton 迴圈裡也不能用 `continue`。
  - 而且 WS 本身就是負的。
  - 要做的話，建議直接用 DeepGEMM／CUTLASS 的 persistent grouped GEMM。不過 X3（續三）量到現成的 DeepGEMM masked 在 decode bs=128 時比 tuned Triton 慢。
- **SU。** 1.6 分 × billing 4 ≈ 0.5 SU。

## X3（續七）：CUDA swap-AB decode attention v6

### 里程碑 1：能編、數值對（job 850306 hgpn005；850303 是測試腳本呼叫 FA3 的參數錯，作廢）
- **檔案。** `src/pd/x3_v6.cu`（kernel）、`x3_v6py.py`（ctypes）、`x3_v6_test.py`（正確性）。在計算節點用 nvcc 編（`jobs/x3swap.job.sh` 的 `BUILD_V6=1`）。
- **與計畫的差異。** 計畫寫的是改 FA3 的 CuTe 骨架。實作時改成獨立的 CUDA kernel，原因如下：
  - swap-AB 要重寫 mainloop 的兩個 GEMM、softmax（沿 M 歸約）與 epilogue，FA3 的模板能留的只有 TMA／pipeline 類別。
  - wgmma 的 M 至少 64、B 只能從 smem 讀；`mma.sync.m16n8k16` 的 N 本來就是 8，K／Q／V／P 都可以直接用 ldmatrix 與暫存器。
  - producer／consumer 的 mbarrier pipeline 沿用 X3 microbench（x3bw）已驗證的寫法。
- **kernel 結構。**
  - 一個 CTA 對應（request, kv head, split）。warp 0 是 producer：每個 tile 查一次 page，再用每列 256 B 的 `cp.async.bulk` 把 K／V 列送進 STAGES 層的 smem 環（列距 272 B，ldmatrix 不衝突）。
  - NW 個 consumer warp 各負責 tile 裡的 16 個 key：
    - S^T＝K·Q^T：8 個 m16n8k16，Q^T 放在暫存器；
    - 每個 head 欄的 online softmax 用 warp shuffle；
    - O^T＋＝V^T·P^T：V 用 ldmatrix.trans，P^T 由 S^T 的累加器經 `movmatrix.trans` 得到。
  - 結束時 NW 份部分結果經 smem 合併。split＞1 時寫出 lse，再由 combine kernel 合併。
  - **沒有任何補列**：8 個 q head 就是 MMA 的 N＝8。
- **ptxas。** 78 個暫存器，0 spill。
- **正確性（對 FA3）。** 可變長度 1～4096、page 256、page 打散、bs 1／7／64／128，8 組 cfg × split {1,2,4}：
  - 全部 max rel ≤1.2e-3，沒有 NaN；
  - CUDA graph replay（改過長度後）≤1.1e-3；
  - **PASS**。
- **健康檢查。** GEMM +1.0%～3.3%，load clock 1,425 MHz（只記錄）。

### 里程碑 2：40 SM 時間與 DRAM%（jobs 850318、850331、850340；同一個 job 內附 v3 當參照）
- **量法。** 跟 X3(續四) 一樣：x3_swap，bs 128、ctx 1536、page 256、HQ 32／HK 4、D 128，每次前 flush L2。DRAM% = KV 位元組 ÷ 時間 ÷ 4,591 GB/s（實測峰值），由時間換算，沒有用 ncu 計數器量（推估）。
- **三個版本的演進。**

| 版本（job） | loader | 40 SM 最佳 | 48 SM 最佳 | 整卡最佳 |
|--|--|--:|--:|--:|
| v6a（850318） | 每列 256 B 的 `cp.async.bulk`（BN×2 個指令／tile） | 710.0 µs（12.4%） | 598.3 | 210.9 |
| v6b（850331） | 2-D tensor TMA，box 64 列×64 維、SWIZZLE_128B，每 tile 4 個指令 | 171.8（51.0%） | 145.7 | 112.4 |
| **v6c（850340）** | v6b 加上「合併區借用 K/V 環」，smem 83→66.5 KB，1402 變成每 SM 3 個 CTA | **143.6（61.1%）** | **127.9（68.6%）** | 111.7（78.5%） |
| v3（同 job 850340） | Triton TMA | 156.7（56.0%） | 137.3（63.9%） | **105.9（82.8%）** |
| FA3 page 256（850318） | — | 206.1（42.5%） | 178.0 | 116.9 |

- **觀察。**
  - v6a 每列一個 bulk copy 時，producer 一個 tile 要發 128 個指令，完全被 issue 綁住。改成 tensor TMA 後才進到 v3 的量級。
  - 40 SM 下，v6c 比 v3 快 8.4%（143.6 vs 156.7 µs），比 FA3 快 30%。48 SM 快 6.8%。
  - 最佳設定是 cfg 1402：4 個 consumer warp、BN 64、2 stages、不 split。split 2 以上全部變慢（40 SM split 2：165.7 µs）。
  - **整卡比 v3 慢 5.5%**（111.7 vs 105.9 µs）。最佳的是 1403（每 SM 2 個 CTA）。
- **推論（未驗證）。**
  - 40 SM 的增益來自「每 SM 在途量」：smem 降下來後從每 SM 2 個 CTA 變 3 個。2→3 CTA 這一步就從 171.8 µs 降到 143.6 µs。
  - 整卡時 512 個 CTA 對上 396 個 slot（3/SM），等於 1.29 個 wave，第二個 wave 只有 29% 滿。2 CTA/SM 時是 1.94 個 wave，但每 SM 在途量又少了。整卡的落差是不是 wave 尾端造成的，要看 ncu，還沒量。
- **目標對照。** 40 SM 的 61.1% 還沒到 ≥85%。

## X3（續八）A：功耗干擾能拿回多少——decode 固定 40 SM，prefill 給 92／80／64 SM 與軟體限速（job 850381 hgpn001；850348 的 p80／p64 結果相同，差 ≤0.5%，p92 臂因該節點只有 15 組＋餘數而建 partition 失敗）

- **量法。** `x3_graphpd.py`：每個 phase 的 layer 都在自己 partition 的 green-context stream 上錄成 CUDA graph，各自有 graph pool。
  - 一個 layer = qkv／o bf16 matmul、FA3、fused_moe。decode 是 bs 128、ctx 1536；prefill 是 chunk 2048。
  - 每臂跑 12 s，nvidia-smi 每 100 ms 取樣一次功耗與 SM 時脈。
  - 新增 `X3G_ARMS`（指定臂）、`X3P_DEC_G`／`X3P_PRE_G`（指定 group，`5,R` 代表第 5 組一直到餘數），以及 `X3G_PRE_SLEEP_US`（prefill 每層後插一個 `torch.cuda._sleep`，也錄進 graph）。
  - 沿用 X3(續) 的 harness：FA3 decode 沒有設 sm_margin。
- **效率的定義。** E = t_dec132／span_dec + t_pre132／span_pre，其中 span 是並行時每層的實際間隔。E 是同一段時間內兩邊完成的工作量，換算成「整卡輪流跑」所需時間的比例。E＞1 代表並行比輪流跑划算。整卡參照的兩臂本身也撞到功耗上限（695 W）。

| 臂 | decode ms／層 | 相對單獨 40 SM | prefill ms／層 | SM MHz（中位） | 功耗 W | E |
|--|--:|--:|--:|--:|--:|--:|
| decode 40 SM 單獨 | 0.520 | — | — | 1,980 | 486 | — |
| prefill 92 單獨 | — | — | 0.839 | 1,942 | 689 | — |
| prefill 80 單獨 | — | — | 0.888 | 1,980 | 679 | — |
| prefill 64 單獨 | — | — | 1.073 | 1,980 | 585 | — |
| 整卡 decode（輪流參照） | 0.293 | — | — | 1,860 | 695 | — |
| 整卡 prefill（輪流參照） | — | — | 0.649 | 1,650 | 693 | — |
| **40＋92 並行** | 0.691 | +32.8% | 1.061 | 1,575 | 695 | **1.036** |
| 40＋80 並行 | 0.666 | +29.6% | 1.133 | 1,605 | 695 | 1.012 |
| 40＋64 並行 | 0.630 | +22.5% | 1.310 | 1,695 | 695 | 0.960 |
| 40＋92，prefill 每層 sleep 200 µs | 0.645 | +24.1% | 1.268 | 1,702 | 695 | 0.966 |
| 40＋92，prefill 每層 sleep 600 µs | 0.593 | +14.0% | 1.648 | 1,898 | 694 | 0.888 |

- **問題 1：prefill 少給 SM，時脈能不能回升、把 decode 的速度換回來？** 只能換回一部分。
  - prefill 從 92 降到 64 SM：時脈 1,575→1,695 MHz，decode 從 +32.8% 降到 +22.5%。
  - 但功耗一直貼在約 695 W 的上限，時脈沒有回到 1,980。
  - 軟體限速也一樣。600 µs 時時脈回到 1,898 MHz，decode 只剩 +14%，但 prefill 的產量掉了 36%（1.061→1.648 ms／層）。
- **問題 2：整體是賺還是賠？** 只有 prefill 拿 92 SM 時小賺（E 1.036）；80 SM 打平（1.012）；64 SM 與兩種 sleep 都賠（0.96、0.97、0.89）。
  - decode 換回來的時間比 prefill 損失的少。
  - 限 SM 與限速兩條路在同一條取捨線上：64 SM 和 sleep 200 µs 的 decode／prefill 速度幾乎一樣（0.630／1.310 vs 0.645／1.268），E 也差不多。
- **推論。**
  - 這兩種手段只是一個「decode TPOT 對 prefill 產量」的旋鈕，不會讓整體變多。功耗上限之下，總功耗不變，總工作量也大致不變。
  - 只有在 decode 的 TPOT SLO 緊、而 prefill 有餘裕時才值得用。用的話，兩種手段裡 SM 數比較好調（不用改 prefill 的程式），sleep 的優點是可以在執行中動態調整。
  - 數字來自單一節點、單一工作點（推估），沒有重複趟。

#### P5 二分，第一輪（job 850379，3 卡各一個設定；(a) 13 req/s，300 個 request；N=2）
- 在三個候選點各加一次整卡 `torch.cuda.synchronize()`（只用來診斷，不是修法）：
  - `form`：在途時組下一個 prefill batch 的前後。
  - `worker`：worker 的 run_batch 前後。
  - `merge`：合併之後。
- 三者**都不再出錯**（rc=0，log 裡 0 個 illegal）。
- 整卡同步同時把 CPU 與 GPU 都串起來，這一輪分不出問題在哪一邊。
- 下一輪（`pack_p5bis2`）改用兩種只動一邊的等待，並加一臂不同步，確認同一台節點上真的會重現：
  - `formcpu`：組 batch 前只等在途 worker 的 CPU 送出完成。
  - `formgpu`：再加上等 prefill stream 的 GPU 工作完成。

## X3（續八）B：DeepGEMM num_sms 依 M 選，不能全域用 104（job 850405 hgpn001）

- **量法。** 整卡，Qwen3-30B-A3B FP8 的真實權重。
  - 形狀：48 層 qkv_proj（N 5120、K 2048）與 o_proj（N 2048、K 4096）。表中是 48 層加總的毫秒數，7 次取中位數。
  - 工具：`pdm.py --vp-mode dgsms`，`VP_DG_SMS=132,128,120,112,104`。預設值（`deep_gemm.get_num_sms()`）＝132，一定會量到。
  - 單位是 ms／48 層。重複 7 次的散布在 ±0.5% 以內（132 欄的 min–max 見 `results/a0/x3dg_850405`）。
  - 與 847203 重疊的格子差 ≤2%（例如 o_proj M=2048：132 是 4.135 vs 4.15，104 是 1.835 vs 1.83）。

| M | qkv 132（預設） | qkv 104 | qkv 最佳 | o 132（預設） | o 104 | o 最佳 |
|--:|--:|--:|--|--:|--:|--|
| 16 | 0.365 | 0.361（−1.1%） | 112，−1.3% | 0.399 | 0.422（+5.8%） | 132 |
| 32 | 0.366 | 0.361（−1.2%） | 104，−1.2% | 0.404 | 0.425（+5.1%） | 132 |
| 64 | 0.339 | 0.341（+0.8%） | 112，−1.0% | 0.379 | 0.402（+6.1%） | 128，−0.1% |
| 128 | 0.389 | 0.448（+15.2%） | 120，−2.1% | 0.409 | 0.428（+4.5%） | 132 |
| 256 | 0.463 | 0.527（+13.8%） | 112，−2.6% | 0.462 | 0.550（+19.0%） | 132 |
| 512 | 0.743 | 1.726（+132%） | 128，0% | 0.622 | 0.693（+11.4%） | 128，0% |
| 1024 | 1.025 | 1.474（+43.8%） | 128，−0.2% | 0.846 | 1.215（+43.6%） | 132 |
| 1536 | 1.488 | 2.138（+43.7%） | 120，0% | **3.737** | 3.781（+1.2%） | **128，−54.9%（1.685）** |
| 2048 | 2.263 | 2.246（−0.7%） | **112，−8.4%（2.072）** | **4.135** | **1.835（−55.6%）** | **104，−55.6%** |
| 3072 | 2.836 | 3.255（+14.8%） | 128，−1.0% | 2.374 | 2.749（+15.8%） | 132 |
| 4096 | 3.565 | 4.444（+24.6%） | 128，−0.5% | 3.127 | 4.212（+34.7%） | 128，−0.2% |
| 6144 | 5.534 | 6.273（+13.4%） | 120，−2.1% | 4.523 | 5.243（+15.9%） | 128，−0.4% |
| 8192 | 6.952 | 8.064（+16.0%） | 128，−0.3% | 5.943 | 6.598（+11.0%） | 128，−0.4% |

- **觀察。**
  - 預設只在兩個點出問題，兩個都是 o_proj：M=1536（3.737 ms，比 M=3072 還慢）與 M=2048（4.135 ms）。這兩點最佳值可省 55%，但最佳的 num_sms 不同：1536 要 128，2048 要 104／112。
  - 反過來交換就是壞的：1536 用 104 是 3.781，2048 用 128 是 4.132。
  - 其他所有 (形狀, M) 下，最佳值相對預設都在 ±2.6% 以內。只有 qkv M=2048 用 112 有 −8.4%。
  - 104 在 qkv M 512 時 +132%，M 1024～1536 時約 +44%，M≥3072 時 +13～35%。
  - decode 的小 M（16～64）：qkv 用 104 打平（−1.2%～+0.8%）；o_proj 用 104 慢 5～6%。
- **建議（兩邊 baseline 一起套）。**
  1. **不要全域設 104。** 它在大多數 M 下慢 11～132%，decode 的 o_proj 也慢約 5%。
  2. **依 (形狀, M) 精確查表覆寫**，其他維持預設：
     - o_proj：M=1536 → 128，M=2048 → 104；
     - qkv_proj：M=2048 → 112。
     - 覆寫只能對完全相同的 M 生效，不能用範圍：1536 與 2048 的最佳值互斥。
  3. **serving 的 prefill chunk 建議固定成 2048 或 4096**，讓 full chunk 的 M 落在已量過的點上。最後一個 chunk 的 M 不固定，可能撞上沒量到的病態點。若要涵蓋這種情況，可以改成執行期在 {132,128,120,112,104} 裡自動挑：每個 (形狀, M) 第一次出現時試一輪，結果快取起來。這個做法還沒實作。
  4. **位元一致（job 850481）。** 換 num_sms 不會改變輸出位元。
     - 方法：M ∈ {16, 64, 512, 1536, 2048, 4096}，兩種形狀，num_sms ∈ {128, 112, 104}，每個組合的第 0 層輸出都和預設（132）做 `torch.equal`。
     - 結果：48 組全部相等。
     - 同一個 job 也重現了兩個病態點：o M=1536 用 128 是 1.673 ms（預設 3.768）；o M=2048 用 104 是 1.825 ms（預設 4.165）。
     - 所以這個覆寫可以直接套到兩邊 baseline，不影響數值。

### 里程碑 3：整卡不慢於 v3——kernel 本身還沒達標，差 2.5%（jobs 850371、850435、850449、850470、850499）
- **試過的改動。**
  - **NW＝2 的淺 ring（1202／1203，每 SM 4～6 個 CTA，整卡只有 0.97 個 wave）**：整卡 112.2～112.9 µs，沒有改善。所以整卡的落差不是 wave 尾端造成的（推翻里程碑 2 的推論）。
  - **每個 consumer warp 處理 2×16 個 key**（J＝2，cfg 11xxx，每 32 個 key 做一次 softmax 與 rescale）：40 SM 是 140.7～144.0 µs，跟 1402 一樣；整卡 113～117 µs。consumer 的指令量不是瓶頸。
  - **grid 改成 head 優先**（同一個 request 的 4 個 kv head 並排跑）：沒有差別（850449：40 SM 143.3、整卡 111.9）。
  - **TMA 的 L2 promotion 256 B 改成 none／128 B（850499）**：整卡從 111.7 降到 108.5 µs（1202／1203）；40 SM 不變（143～147）。
- **ncu（850470，kernel replay，clock 不鎖，只看 kernel 本身）。**

| | 時間 µs | DRAM % | L2 hit % | wave | 每 SM CTA 數（smem 限制） |
|--|--:|--:|--:|--:|--:|
| v6 1403 整卡 | 102.6 | 82.5 | 25.3 | 1.94 | 2 |
| v3 N64 整卡 | 94.6 | 89.3 | 1.5 | 0.78 | 5 |
| v6 1402，40 SM | 135.0 | 62.7 | 25.4 | 4.27 | 3 |
| v3 N128，40 SM | 149.7 | 56.5 | 2.1 | 4.27 | 3 |

  - v6 的 L2 hit 是 25%，v3 只有約 2%，但兩邊的 DRAM 讀取量一樣（403 MB＝KV 位元組）。
  - 推論（未驗證）：box 寬 128 B、列距 1 KB，256 B promotion 會把同一列的另一半提早拉進來，變成重複的 L2 請求。這跟關掉 promotion 後整卡變快是一致的。
  - event 計時比 ncu 多約 8～9 µs，v3 也一樣多（106 vs 94.6），兩邊都包含 launch 與 tail。
- **結論。**

| | 40 SM | 48 SM | 整卡 |
|--|--:|--:|--:|
| v6 最佳（promotion 3） | **141.4～143.6 µs（−9～−10% vs v3）** | **122.9（−10.5%）** | 111.7（+6%） |
| v6 最佳（promotion none） | 144.4 | 124.7 | **108.5（+2.5%）** |
| v3（同 job） | 156.1～158.0 | 136.4～137.3 | 105.3～106.1 |

  - 在 decode 目標的 40／48 SM 上，v6 比 v3 快 9～10%。整卡最好還是慢 2.5%，**里程碑 3 單靠 kernel 沒有過**。
  - 實務上可以依 partition 大小分派：≤64 SM 用 v6，整卡用 v3。這樣兩個工作點都不會比 v3 慢，但這是分派，不是 v6 本身達標。
  - 40 SM 的 DRAM 是 61～63%，離 ≥85% 還遠。
- **還沒試、可能有用的方向。**
  - persistent grid：producer 在 work item 之間不停，消除每個 CTA 一開始填 pipeline 的延遲。split 2 變慢（143→165 µs）指出每個 CTA 的固定成本很高。
  - K 與 V 分開用兩個 mbarrier：S 可以先算，不用等 V 到。
  - 整卡時 promotion 用 none、40 SM 時用 256 B（目前是全域 env 開關）。

## X3（續九）：v6 依分區分派接進 serving（`VP_DEC_ATTN=auto`），K／V 分開 mbarrier，persistent grid

### 1. `VP_DEC_ATTN=auto`（pyhook10）
- **檔案。**
  - `src/pyhook10/sitecustomize.py`：`VP_DEC_ATTN=v3|v6|auto`，並加入 `spread40` layout（等同 pyhook11，所以 pyhook10 現在涵蓋 pyhook11）。
  - `src/pyhook10/vp_dec_attn.py`：`decode_v6`／`supported_v6`。用 ctypes 呼叫 `VP_V6_LIB`（`x3_v6.so`，在計算節點編）。設定：`VP_V6_CFG` 預設 1402，`VP_V6_FLAGS` 預設 1＝K／V 分開 mbarrier。
- **分派規則。**
  - 每次呼叫時看「當下 stream」的 SM 數：≤`VP_DEC_ATTN_V6_MAX_SM`（預設 64）用 v6，否則用 v3。
  - decode graph 是在各 group 自己的 decode stream 上 capture 的，所以 capture 時的當下 stream 就是那條 stream 的分區，graph 裡記下的就是該分區的 kernel。
  - SM 數的來源，依序：
    1. `create_greenctx_stream_by_value` 建 stream 時記下的數字（`VP_STREAM_SMS`，layout 路徑與預設路徑都會記）；
    2. pdmux 的 `STREAM_GROUPS`／`SM_COUNTS`（其中 0 SM 的是一般 stream，視為整卡）；
    3. 都沒有就視為整卡。
  - bs<32 照舊走 FA3。
- **teacher-forced（job 850519 hgpn003；強制 `VP_DEC_ATTN=v6`，bs 64，graph 開，page 256，32 步）。**

| | prefill 逐位元 | max\|Δlogit\| 中位數 | p90 | p99 | 最大值 | argmax 一致率 |
|--|--|--:|--:|--:|--:|--:|
| v3 | 是 | 0.375 | 0.9375 | 1.53 | 8.05 | 99.95% |
| **v6** | 是 | **0.375** | **0.9375** | **1.69** | **9.25** | **99.95%** |
| FlashInfer | 是 | 0.375 | 0.9375 | 1.79 | 8.52 | 99.95% |

  - log 確認 v6 真的有被呼叫：`calls v3 0 v6 1`，在 graph capture 期間。最大值出在同一列（row 10）。三者同量級。
- **serving smoke（job 850563 hgpn078；pdspread40＝decode 40／prefill 92，page 256；兩臂都開 `_dgm` 記 M）。**

| 負載 | 指標 | off（FA3） | auto（v6 on 40 SM） | 輸出完全相同 |
|--|--|--:|--:|--:|
| r13（random-ids，300） | TPOT p50 | 24.66 ms | **19.67 ms** | 258/300 |
| | TTFT p50 | 170.6 ms | 161.7 ms | |
| | 輸出 tok/s | 2,938 | 2,961 | |
| t13（實際文字，300） | TPOT p50 | 13.70 ms | 13.22 ms | 33/300 |
| | TTFT p50 | 53.1 ms | 51.0 ms | |
| warm（64） | TPOT p50 | 15.61 ms | 15.19 ms | 52/64 |
| solo（64，bs 1 → FA3） | TPOT p50 | 5.11 ms | 5.13 ms | 64/64 |

  - **分派確實照分區走。** server log 顯示：兩條 132 SM 的一般 stream → v3，40 SM 的 green decode stream → v6。呼叫計數 v3 1,872、v6 ≥1,000，數量等於各 stream 上 decode graph 的 capture 次數。之後 graph replay 不會回到 Python。
  - 生成探針（"List the first five prime numbers"）兩臂輸出相同；solo 與 warm 都正常。
  - **輸出相同的比例只能當參考。**
    - 對照組：mixed4096 的 off-vs-off 是 r13 299/300、t13 213/300；換 kernel（v3、FlashInfer）是 r13 259～266/300、t13 37～52/300。
    - 這次 r13 258/300、t13 33/300，與「換 kernel」同量級。
    - 但 pdspread40 自己的 off-vs-off 重跑沒有量（pdmux 並行排程本來就可能不決定），所以不能拿來判斷。數值正確性以 teacher-forced 結果為準。
  - **r13 TPOT −20%** 是單趟、沒有重跑的結果，可能含排程雜訊。v6 在 40 SM 只快 9～14%，attention 也只是 decode step 的一部分，−20% 偏大。要等 serving agent 用正式輪次（多趟、同節點）確認。
- **給 serving agent。**
  - 開法：`PYTHONPATH=<pyhook10> VP_DEC_ATTN=auto VP_V6_LIB=<x3_v6.so>`。x3_v6.so 的編法見 `jobs/x3srv2.job.sh` 的「build + gate」段（nvcc，約 20 s）。
  - smoke 用的 job 是 `jobs/x3srv2.job.sh`：pdspread40 臂，後綴 `_auto`／`_dgt`／`_dgm`。
  - nano4 上的新版 hook 目前放在 `/work/$USER/vp/pyhook10b`（＝repo 的 `src/pyhook10`）。舊的 `pyhook10` 目錄沒有覆寫，以免影響正在跑的 job。

### 2. v6：K／V 分開 mbarrier 與 persistent grid（job 850549 hgpn；同 job 有 v3 參照；40 SM，bs 128，ctx 1536）
- **新增 `vp6_decode2`。** 參數 flags：1＝KVS（K 和 V 各自一個 full barrier，S＝K·Q^T 不用等 V 到）；2＝PERSIST（grid＝每 SM CTA 數 × 分區 SM 數，每個 CTA 依序處理多個 work item，producer 跨 item 不停）。
  - persistent 時合併區不能借用 ring。
  - 正確性 gate（`x3_v6_test.py`，所有 flags／pgrid 5～120）PASS。

| 設定 | 40 SM µs | DRAM % | 相對原本 1402 |
|--|--:|--:|--:|
| 1402（原本） | 143.9 | 60.9 | — |
| **1402 ＋ KVS** | **137.3** | **63.9** | **−4.6%** |
| 1202 ＋ KVS ＋ PERSIST（每 SM 5 個 CTA） | 139.2 | 63.0 | −3.3% |
| 11202 ＋ KVS ＋ PERSIST（每 SM 3 個） | 142.1 | 61.7 | −1.3% |
| 11202 ＋ PERSIST | 150.3 | 58.3 | +4.4% |
| 1402 ＋ KVS ＋ PERSIST（每 SM 2 個） | 156.7 | 56.0 | +8.9% |
| v3（同 job） | 159.7 | 54.9 | +11.0% |

  - 48 SM：1402＋KVS 124.8 µs（v3 138.2）。整卡：1402＋KVS＋PERSIST 110.4、1402＋KVS 115.7、v3 106.5。整卡仍然是 v3 最快，分派規則不變。
  - **觀察。**
    - KVS 有效：−4.6%。serving 預設已改成 KVS（`VP_V6_FLAGS=1`）。
    - persistent 單獨用是負的；和 KVS 一起用也沒有比單用 KVS 好。
    - 推論：每個 CTA 的固定成本（填 pipeline、epilogue）不是主要瓶頸。persistent 版因為合併區不能借用 ring，每 SM 的 CTA 數變少（1402 從 3 降到 2），在途量反而少了。
  - **目前 40 SM 最佳：137.3 µs、DRAM 63.9%**，離 85% 還差很多。

#### P5 二分，第二輪（job 850603 hgpn003，3 卡；(a) 13／15 req/s，各 300 個 request；N=2）

| 設定 | 13 req/s | 15 req/s | prefill batch 數 |
|--|--|--|--:|
| 不加同步 | 正常 | 正常 | 502 |
| `formcpu`（組下一個 batch 前，等在途 worker 的 CPU 送出完成） | 正常 | **IMA** | 338 |
| `formgpu`（再等 prefill stream 的 GPU 完成） | 正常 | 正常 | 517 |

**觀察。【已證】**
- **錯誤是機率性的**：同一個設定，這次「不加同步」兩點都沒錯，前幾次 (a) 13 req/s 卻都錯（849763、850012）。每格只有一個樣本，「沒出錯」不能當證據。
- `formcpu` 仍會出錯，所以不是單純「主執行緒組 batch 與 worker 送出 kernel 在 CPU 上互搶」。

**推論。**
- 剩下的嫌疑是 GPU 端的順序：組 batch 2 時寫入的某些 GPU 狀態（req_to_token／KV 配置，或 H2D copy），與仍在跑的 batch 1 或下一個 decode 步交錯。
- 只有 `form`／`formgpu`（等 batch 1 的 GPU 工作完成）兩次都沒錯，但樣本太少。
- 依上限（約 30 SU）停下。P5 至今用了約 42 SU：849968、849990、850012、850379、850603，超過了上限。
- 要繼續的話，下一步應該是：
  - 每個設定重複 3 次以上。
  - 對 batch 2 組裝時的每個 GPU 寫入，改成記錄 event、讓 decode stream 與 prefill stream 各自等待，逐一二分。

#### P5 狀態：**暫停**（不是關閉；coordinator 2026-11-24 15:20）
- 重啟條件：
  - 每個同步設定重複 ≥3 次（錯誤是機率性的，單一樣本的「沒出錯」不算數）。
  - 對 batch 2 組裝時的每個 GPU 寫入點（KV／req_to_token 配置、H2D copy、merge），各自用 event 讓 decode stream 與 prefill stream 等待，逐一二分。
- 程式在 `src/pyhook9`（`VP_PDMUX_INFLIGHT`、`VP_P5_SYNC`）。

### 3. DeepGEMM 依 M 精確查表（`VP_DG_SMS_TABLE`）與 serving 的 M 分布（jobs 850563、850616 hgpn078）
- **實作（pyhook10）。**
  - `VP_DG_SMS_TABLE=1` 包住 `deep_gemm.fp8_gemm_nt`，(N,K,M) 命中表就在該次呼叫時切換 num_sms：
    - (2048, 4096, 1536)→128
    - (2048, 4096, 2048)→104
    - (5120, 2048, 2048)→112
  - 只在目前 num_sms＝整卡（132）時生效，別人設定過的分區 num_sms 不動。
  - `VP_DG_MLOG` 記錄：每次 forward 的 token 數（依 forward mode 分）、DeepGEMM 每個 (N,K,M) 的呼叫數，以及表的命中數。
- **關鍵發現：prefill 也走 CUDA graph。【已證】**
  - SGLang 0.5.19 預設會 capture prefill graph：`Capturing num tokens`，42 種大小，最大 2048（…1024、1280、1536、1792、2048）。
  - 所以 serving 時，M≤2048 的 extend 會被補到下一個 capture 大小；o_proj 實際跑的 M 是補齊後的值，表的覆寫在 capture 時就寫進 graph。
  - 證據：
    - 每個 capture 大小的 DeepGEMM 呼叫數都是 145，四個臂完全一樣（replay 不會回到 Python）；
    - 命中數 145 只出現在 1536／2048 這兩個 capture 點；
    - 只有 M>2048 的 batch 會走 eager。
- **命中率。** 以「補齊後的 M」計，分母是 M≥256 的 forward（extend 或 mixed）。

| 臂 | M≥256 forward 數 | 補到 1536 | 補到 2048 | M>2048（eager，不命中） | 命中比例 |
|--|--:|--:|--:|--:|--:|
| chunk2048 | 755 | 7～10 | 393～394 | 0 | **53%** |
| mixed4096 | 634 | 9～11（mixed） | 9～10 | 316～320 | **3～4%** |
| pdspread40（prefill graph 是另一組大小，128～16384） | ~520 | 22～23 | 22～23 | — | 8～9% |

  - mixed4096：一個 chunk 會把 prompt 2048＋其他 token 合成約 2,190～2,220，正好超過 2048，所以幾乎不命中。
  - 命中比例中「MIXED forward 也會補齊到 capture 大小」這一點是推論；EXTEND 的部分已證。
- **效益（單趟，同 job 同節點，table 開 vs 關）。**

| 臂 | 負載 | 關 | 開 | 差 |
|--|--|--:|--:|--:|
| chunk2048 | r13 TPOT p50 | 24.06 ms | 21.88 ms | −9% |
| | r13 TTFT p50 | 92.0 ms | 85.2 ms | −7% |
| | warm TTFT p50 | 1,306 ms | 1,201 ms | −8% |
| | warm 輸出 tok/s | 3,132 | 3,249 | +3.7% |
| | t13 TPOT | 10.86 | 10.84 | 0 |
| mixed4096 | r13 TPOT | 15.15 | 15.20 | 0 |
| | warm TTFT | 1,125 | 1,105 | −2% |

  - 輸出位元：mixed4096 開 vs 關 r13 299/300、warm 64/64。chunk2048 開 vs 關 r13 289/300、t13 238/300，和 mixed4096 off-vs-off 的 t13 213/300 同級，所以這個差是 batch 時序造成的。DeepGEMM 本身已證逐位元相同（850481）。
- **結論。**
  - 這張表**只對 chunk2048 這種 baseline 有實效**：一半的大 batch 命中，TTFT 和 TPOT 約 −7～−9%（單趟，推估）。
  - 對 mixed4096 和 pdspread40 **效益有限**（命中 3～9%）。
  - 若要涵蓋 mixed4096，需要量 M≈2,190～2,220 這一段的 num_sms（目前沒量）。另一個做法是把 mixed 的 M 也補到固定大小，但 mixed 的 M>2048 時沒有 graph。
  - **建議：** 兩邊 baseline 都開 `VP_DG_SMS_TABLE=1`，它無害且逐位元相同。但只有 chunk2048 這類 baseline 會因此變快，比較臂與臂時要記得這一點。

### 4. L2 promotion 是否造成重複請求：是【已證】（ncu job 850676，kernel replay，bs 128 ctx 1536，KV 403 MB）

| kernel | SM | promotion | 時間 µs | DRAM % | DRAM 讀 MB | L2 讀 sector（tex 來源） | L2 hit sector | L2 hit % |
|--|--:|--|--:|--:|--:|--:|--:|--:|
| v6 1402＋KVS | 40 | 256 B | 129.5 | 65.3 | 403.7 | 15.76 M | 6.31 M | 25.4 |
| v6 1402＋KVS | 40 | none | **127.0** | **66.6** | 403.7 | **12.62 M** | 0.02 M | 1.2 |
| v6 1402＋KVS | 40 | 128 B | 126.8 | 66.8 | 403.7 | 12.62 M | 0.02 M | 1.2 |
| v3 N128 | 40 | — | 152.9 | 55.3 | 403.7 | 12.62 M | 0 | 2.0 |
| v6 1202 | 132 | 256 B | 102.1 | 82.8 | 403.7 | 15.76 M | 6.24 M | 25.8 |
| v6 1202 | 132 | none | **97.4** | **86.7** | 403.7 | 12.62 M | 0.01 M | 1.9 |
| v3 N64 | 132 | — | 93.8 | 90.1 | 403.7 | 12.62 M | 0 | 1.5 |

- **機制。** 12.62 M sector × 32 B＝404 MB，正好等於 KV 位元組。256 B promotion 多出 3.15 M sector（+25%），而且全部命中 L2，DRAM 讀取量完全沒變。
  - 每列 128 B 的 box 觸發 256 B promotion 時，會把同一列另一半一起拉進來；但另一半本來就由第二個 box 去讀。所以這是「重複的 L2 請求」，不是多讀 DRAM。
- **效果。** 關掉 promotion：40 SM −1.9%（ncu 時間），整卡 −4.6%。`x3_v6.cu` 的預設已改成 none（`VP_V6_L2PROMO` 預設 0）。整卡 ncu 時間是 v6 97.4 vs v3 93.8 µs，v6 仍慢 3.8%，分派規則不變。
- **每 SM GB/s 對 158 的比例。** 40 SM 時 v6 是 403.7 MB／127.0 µs／40＝79.5 GB/s（50% of 158），v3 是 66 GB/s（42%）。

## pd_prio_g 的 TPOT 底線：decode 步之間的 GPU 空檔（job 850655 hgpn？，單卡兩臂；(a) solo＋13 req/s）

**方法。**
- `src/pyhook12`（＝pyhook11＋兩種紀錄）：
  - `VP_FWDLOG`：每次 `ModelRunner.forward` 前後在當前 stream 記 CUDA event，可算出同一條 stream 上兩次 forward 之間的 GPU 空檔。overlap 與否都適用。
  - `VP_LOOPLOG`：解耦迴圈每個 decode 步各段的 CPU 時間，以及 decode stream 上 event 量到的 GPU 時間與空檔。
- 紀錄在 `results/a0/gaplog_850655/`。

| | decode→decode GPU 空檔 中位數／p90（ms） | forward 跨度（ms） | TPOT p50（bench） |
|--|--|--|--|
| pd_prio_g_v3，solo（bs=1） | **0.68／0.77** | 3.85 | 4.55 |
| pd_prio_g_v3，bs 30～60 | 1.17／1.47 | 9.84 | — |
| mixed4096_v3（overlap 開），solo | **0.027／0.031** | 3.59 | 3.60 |
| mixed4096_v3，bs 30～60 | 0.032／0.047 | 9.47 | — |

pd_prio_g_v3 解耦迴圈一步的 CPU 分段（中位數，ms）：

| 情況 | recv | 組 prefill | update_running_batch | run_batch 送出 | 等 GPU | process_batch_result | GPU 空檔 |
|--|--:|--:|--:|--:|--:|--:|--:|
| solo，沒有 prefill 在途 | 0.055 | 0.018 | 0.239 | 0.548 | 3.46 | 0.172 | 0.53 |
| bs 30～60，沒有 prefill 在途 | 0.062 | 0.019 | 0.295 | 0.633 | 9.40 | 0.575 | 1.03 |
| bs 30～60，prefill 在途 | 0.067 | 0 | 0.315 | 0.653 | 16.2 | 0.601 | 1.16（p90 2.96） |

**觀察。【已證】**
- solo 的 TPOT 差是 4.55 − 3.60 = 0.95 ms，可以這樣拆：
  - decode 步之間的 GPU 空檔 0.68 ms：前一步 sync 回來到下一步開始之間，update_running_batch＋送出前段＋process_batch_result 的 CPU 時間。
  - forward 跨度多出 0.26 ms（3.85 對 3.59）：forward 內部 graph replay 之前的 CPU 準備。overlap 時這段藏在前一步的 GPU 時間裡。
  - 兩者相加 0.94 ms，等於 TPOT 差。
- mixed4096（overlap 開）的空檔只有 0.03 ms：CPU 工作完全藏在 GPU 後面。
- bs 30～60 時空檔變成 1.0～1.2 ms。prefill 在途時 p90 到 3 ms，推論是 prefill worker thread 搶 GIL。

**結論。** pd_prio_g 的 TPOT 底線高，全部來自 decode 端沒有 CPU／GPU overlap。下一步：在解耦迴圈的 decode 端接上 SGLang 的 overlap schedule。

## X3（續十）第 1 項：L2 prefetch 路徑系統掃描（`src/pd/x3pf.cu`，jobs 850692、850715 hgpn022）

- **方法。** 單一 kernel，跑在 NSM 個 SM 的 green context 上。
  - CTA 依 `%smid` 決定角色：
    - **讀取者**：一個 thread 用 TMA bulk copy 依序讀自己的段落，S 層 smem 環，最小 consumer（只等 mbarrier 再重發）；
    - **專用預取者**（mode 3）：每個讀取者有自己的 done 計數，預取者據此保持領先。
  - 預取模式：
    - mode 1：讀取者的同一個 thread 自己發；
    - mode 2：讀取者 CTA 內另開一個 producer warp，依 smem 進度領先；
    - mode 3：k 個專用 SM。
  - 領先距離 L（窗口之後再多 L 個 chunk）＝1～16；每次 prefetch 大小 P＝4／16／64 KB。
  - 資料配置：`il0` 是每個讀取者一個連續 16 MB 段（＝decode attention 的情形）；`il1` 是所有讀取者交錯走同一塊區域（＝X1 的 x3bw）。
  - 干擾：另一個 8-SM green context 跑 16 B 串流讀，單獨時 1.27 TB/s（27.7% HBM）。
  - 每點 3 次取中位數，跑前先 flush L2，所有臂的覆蓋檢查都 ok。
  - 每 SM GB/s＝總位元組 ÷ 時間 ÷ 讀取者 SM 數；百分比是相對每 SM 上限 158。

**基準（不預取）：每 SM 讀取 GB/s（佔 158 的 %），40 SM，il0**

| 每 SM CTA 數 bps | chunk 8 KB（S＝2／4／8） | 16 KB（S＝2／4／8） | 32 KB（S＝2／4） |
|--:|--|--|--|
| 1 | 25／29／29（16～19%） | 44／57／58（28～37%） | 71／96（45%／61%） |
| 2 | 46／57／58 | 74／96 | 96 |
| 3 | 63／78／80 | 90／95 | 96 |
| 4 | 75／96 | 96 | — |

- 40 SM 最高約 **96 GB/s/SM（61% of 158），等於 3.84 TB/s（84% HBM）**；48 SM 是 87 GB/s/SM（55%，91% HBM）；整卡 34 GB/s/SM（97% HBM）。il1 和 il0 一樣或略差。
- **最重要的觀察【已證】：** 單一 CTA 的讀取速率幾乎只取決於 chunk 大小，和在途 chunk 數 S 無關。
  - 8 KB chunk 時，S 從 4 加到 8，速率都是 29 GB/s；16 KB 時 S 4→8 是 57→58。
  - 換算下來，每個 CTA 每秒大約只完成 3.5～3.6 M 個 bulk op（8 KB：29 GB/s；16 KB：58 GB/s）。
  - 每 SM 多放 CTA 則線性變快（bps 1→2→3→4：29→57→78→96）。
  - 所以在 40 SM 時，限制讀取的不是「落地空間 ÷ 延遲」，而是**每個發 op 的 CTA 每秒能完成多少個 TMA bulk op**。同一個 CTA 發的 bulk op 實際上近乎依序完成。這個機制是推論；「與 S 無關」這個現象已證。
- **這解釋了 v6 的上限。【推論，數字吻合】** v6 每個 64-key tile 發 4 個 8 KB 的 box（K、V 各 2 個），每 SM 3 個 CTA。預估 29×3≈88 GB/s/SM，實測 79.5 GB/s/SM（850676）。

**預取各模式（40 SM，讀取者 bps 1、c16K、S4，基準 57 GB/s/SM）**

| 模式 | 讀取者每 SM GB/s（範圍，L 1～16、P 4～64 KB） | 對 L 的敏感度 | 判讀 |
|--|--|--|--|
| 1 同一個 thread 發 | 25～48（最佳也比基準 −16%） | 無（48.1／48.1／48.2／48.0／47.7） | prefetch op 和讀取的 bulk op 排同一條佇列，直接吃掉讀取者的 op 速率 |
| 2 同 CTA 的 producer warp | 49～58（最佳等於基準） | 無 | 讀取者沒有變快，因為它的限制不是延遲 |
| 3 專用 k 個 SM（總數 40） | k＝8：58（等於基準），總頻寬 40.5% HBM（只剩 32 個讀取者）；k＝2／4：總頻寬 11%／21% | — | k 小時預取者發不完（每 SM 約 231 GB/s），而且 harness 落後時沒有跳過已讀資料，把 kernel 時間拉長（harness 缺陷，k＝2／4 的總頻寬數字不採用）。讀取者自己的速率從來沒有超過基準 |

- 48 SM 結果相同：mode 2 最佳 58，mode 1 最佳 48。整卡時 prefetch 讓 HBM 從 97% 降到 87～90%。
- **干擾。** 加上 8-SM 串流讀之後：
  - bps 1 讀取者從 57 掉到 55.5 GB/s/SM，干擾端拿到 1.14 TB/s；
  - bps 3 讀取者從 95 掉到 75 GB/s/SM，干擾端降到 0.63 TB/s。
  - 有預取的各模式在干擾下都沒有比基準好（mode 2 是 50 vs 58）。
  - 「預取資料在用到前被擠出 L2」這件事沒有單獨驗證，因為預取在沒有干擾時就已經沒有效益。
- **先前三次失敗的解釋。**
  - (a) 自己發 prefetch，64 SM 才到 80%：預取 op 和讀取 op 共用同一個 CTA 的 bulk op 速率。這是**請求介面（op 速率）被佔**，不是距離問題，因為 L 怎麼調都一樣。【已證：現象】
  - (b) 8 個專用 SM，56 SM 才到 80%：讀取者速率不受預取影響，專用 SM 只是少了讀取者。另外 8 個預取 SM 最多約 1.85 TB/s，讀取者一多就跟不上。【已證】
  - (c) fused_moe 一次發一大塊，變慢 23～30%：和 (a) 同一個機制，大塊 prefetch 佔住了發 op 的 thread／佇列。【推論】
- **結論。**
  - 在這台機器的讀取路徑上，L2 prefetch 不能提高讀取者的每 SM 速率。【已證，40／48 SM】
  - 要提高 40 SM 的速率，**槓桿是「每 CTA 每秒的 op 數 × 每個 op 的大小」**：用更大的 TMA op（一個 3-D box 取完一個 16～32 KB 的 tile），並讓每 SM 有更多發 op 的 CTA。
  - 天花板：40 SM 約 96 GB/s/SM（61% of 158，84% HBM）。158 是少數 SM 時的每 SM 上限，40 SM 時 HBM 本身就先到頂（40×158＞峰值）；以 4,591 GB/s 換算，40 SM 的極限是 115 GB/s/SM（73% of 158）。
- **下一步：** 把 v6 的每個 tile 從 4 個 8 KB box 改成 2 個 16 KB（或 32 KB）的 3-D box（K、V 各一個），每 SM 3～4 個 CTA。預期每 CTA 速率約翻倍，40 SM 可接近 96 GB/s/SM。

### 第 1 項延伸：把結論套回 v6——3-D box、loader 上限、共用深環（jobs 850729、850743；850729 的 promotion 是 256 B，850743 是 none）
- **3-D box（B3）。** 每個 tile 的 K、V 各用 1 個 3-D box 取（dims＝64 elem／rows／2·hk 半個 head，box＝64×BN×2）。smem 配置和兩個 2-D box 完全一樣，但 bulk op 數減半。
  - 正確性 gate PASS。
  - 40 SM 下 1402＋KVS：B3 139.1 µs，2-D 139.1 µs（850729），**沒有差別**。所以 v6 現在的限制不是每 CTA 的 op 速率。【已證】
- **loader 上限（診斷用 flags&8＝consumer 不計算，只等 barrier 就釋放，輸出不正確）。**

| 設定（40 SM） | 不計算（NC） | 有計算 | NC 每 SM GB/s（% of 158） | 有計算每 SM GB/s（% of 158） |
|--|--:|--:|--:|--:|
| 1402 KVS（每 SM 3 個 CTA，2 stage） | 120.6 µs | 140.4 µs | 83.7（53%） | **71.9（46%）** |
| 1402 KVS B3 | 121.4 | 140.5 | 83.1 | 71.8 |
| 1203 KVS B3（每 SM 4 個 CTA，3 stage） | 122.0 | 152.7 | 82.7 | 66.1 |
| 1803 KVS B3 PERSIST（每 SM 1 個 CTA、3×64 KB 深環、8 個 consumer warp） | **116.0** | 153.3 | **87.0（55%）** | 65.8 |
| 11403 KVS B3 PERSIST（同上，每 warp 32 key） | **114.8** | 176.7 | **87.9（56%）** | 57.1 |
| 1803 KVS B3（非 persistent） | 136.1 | 160.9 | 74.1 | 62.7 |
| v3（同 job） | — | 157.2 | — | 64.2（41%） |

  - 48 SM：NC 最佳是 11403／1803 persistent，約 109 µs（77 GB/s/SM）；有計算時最佳是 1402 KVS 125.0（67.3）。
  - 整卡（promotion none）：1203 KVS B3 106.7 µs，v3 104.5（v6 慢 2.1%）。
- **判讀。**
  - **(i) loader 本身的上限是 83～88 GB/s/SM（53～56% of 158）【已證】**，低於 x3pf 連續段讀的 96。差別是存取型態：v6 每個 CTA 只讀每個 1 KB token 列裡自己 head 的 256 B（4 個 kv head 交錯）。【推論】
  - **(ii) 計算再吃掉 15%**（1402：120.6→140.4 µs）。共用深環的 persistent 版 loader 最好（116 µs），但每 SM 只有 8 個 consumer warp，計算跟不上（153 µs）。
  - 所以第 3 項（共用 pool）要成立，consumer warp 必須夠多。每 SM 單一 CTA 時，consumer 至少要 12～16 個 warp，才能和現在 3 CTA×4 warp 的計算吞吐打平。【推論】
- **下一步（第 3 項）。**
  - persistent、每 SM 1 個 CTA。producer 一個 warp，consumer 16 個 warp 分成 4 組，每組獨立處理一個 work item（各自的 m／l／acc），共用同一個深環。
  - 每組各自占用環上的 slot（環上 slot 依 work item 輪流分配），這樣既保有深環的在途量（loader 87 GB/s/SM），又有 16 個 warp 的計算吞吐。
  - 存取型態造成的 loader 上限（i）另外處理：可以一個 CTA 讀整個 1 KB token 列（同一個 request 的 4 個 kv head 一起做）。

## X3（續十一）：讀整條 1 KB token 列（vp7）、共用深環、16 個 consumer warp（job 850754 hgpn；promotion none；同 job 有 v6 與 v3 參照）
- **vp7 設計。** 一個 work item＝(request, split)，CTA 一次處理 4 個 kv head。
  - 每個 tile 的 K、V 各用一個 3-D box 取整條 token 列：box＝64 elem×BN 列×8 個半 head，等於 BN×1 KB 的連續列。
  - consumer 分成 4 組（每組一個 kv head）×NWG 個 warp；producer 一個 warp。K、V 分開 barrier，可選 persistent，可選 skip-rescale。
  - split＞1 時接 combine kernel。正確性 gate PASS（max rel ≤1.2e-3）。
- **結果。** 括號內是每 SM GB/s／% of HBM（HBM 峰值 4,591 GB/s，40 SM 時每 SM 極限 115 GB/s）。

| 設定 | 40 SM | 48 SM | 整卡 |
|--|--|--|--|
| v6 1402＋KVS（參照） | **142.1 µs（71.0／61.9%）** | **127.8（65.8／68.8%）** | 114.2（77.0%） |
| vp7 NWG1 S2，split 2（每 SM 3 個 CTA） | 168.4（59.9／52.2%） | 137.5 | 118.5 |
| vp7 NWG1 S2，split 4 | 172.6（58.5／51.0%） | 155.4 | 128.1 |
| vp7 NWG1 S2，split 4，不計算（只量 loader） | 149.7（67.4／58.7%） | 139.9 | 123.0 |
| vp7 persistent NWG2 S3（每 SM 1 個 CTA、8 個 consumer warp） | 192.1（52.5／45.8%） | 171.3 | 127.0 |
| 同上，不計算 | 143.9（70.1／61.1%） | 135.5 | 121.2 |
| vp7 persistent NWG1 S6（1 個 CTA、4 個 consumer warp） | 264.4（38.2／33.3%） | 225.7 | 134.5 |
| v3 N128（同 job） | 158.6（63.7／55.5%） | 138.1 | 117.4 |

- **判讀。**
  - **讀整條連續列沒有比較快，連 loader 本身都比較慢。**【已證】v6 的 loader 上限（1402 不計算）是 83.7 GB/s/SM（850743）；vp7 不計算最好只有 67～70。所以 v6 的 loader 上限不是「每列只讀 256 B 的交錯存取」造成的，續十的推論 (i) 不成立。
  - split 愈多愈慢：40 SM 下 split 2→4→8 是 168→173→203 µs。每個 item 的固定成本（填 pipeline、合併、combine）很明顯。
  - 每 SM 1 個 CTA 的設計，計算一直跟不上：8 個 consumer warp 是 192 µs、4 個是 264 µs。沒有做 16 個 consumer warp 的版本：每個 head 4 個 warp 時一個 stage 要 128 KB，smem 只放得下 1 個 stage。
- **結論。** 第 1 項（整列讀取）與第 2 項（共用深環）都沒有勝過 v6 1402＋KVS（每 SM 3 個 CTA、每 CTA 2 stage）。目前最佳仍是 v6：40 SM 下 71 GB/s/SM，約 62% HBM。

### 第 3 項：降低計算成本——最大值沒變就跳過 rescale（job 850762）
- **做法。** 若一個 warp 裡所有 head 欄的最大值都沒變（`__all_sync`），本 tile 就不做 l 與 O 的 rescale。這時 al0＝al1＝1.0f，所以數值完全等價；結果 max rel 3.7e-3，和不跳過相同。開關是 `vp6_decode2` 的 flags&16。

| 設定 | 40 SM | 48 SM | 整卡 |
|--|--|--|--|
| 1402＋KVS | 140.5～141.0 µs（71.8／62.6%） | 126.7～126.9 | 113.7～113.9 |
| ＋skip-rescale | 141.2（71.5／62.3%） | 126.7 | 113.4 |
| 1402＋KVS＋B3＋skip | 141.1 | 126.4 | 113.0 |
| 1203＋KVS＋B3＋skip | 150.3 | 126.5 | **109.1（80.6%）** |
| 1402 不計算（loader 上限） | 122.9（82.1／71.5%） | 115.1 | 110.0 |

- **判讀。** skip-rescale 沒有效果（差 <0.5%）。所以計算造成的 15% 差距（122.9→140.5）不是指令數，而是 consumer 持有 stage 的時間（延遲）。省 softmax 指令的方向就此停止。【已證：沒有效果；推論：原因是延遲】
- 整卡時 1203＋KVS＋B3 是 109.1 µs，v3 是 106.1，v6 慢 2.8%。

### 解耦迴圈的 decode 端接上 SGLang overlap schedule（`VP_PDMUX_OVERLAP=1`，`src/pyhook13`，之後併進 `src/pyhook14`）

**做法（盡量重用 SGLang 的程式）。**
- decode 端照 `Scheduler.event_loop_overlap` 的順序：
  - 先在 forward_stream 上送出第 i 步（SGLang 自己的 overlap `run_batch`：future_map、forward isolation、batch.copy()）。
  - 再處理第 i−1 步的結果（`process_batch_result`，等它的 copy_done）。
  - 最後 `launch_batch_sample_if_needed`。
  - 第 i+1 步的 CPU 準備因此藏在第 i 步的 GPU 時間裡。
- forward_stream 設成 PRIO 的 decode stream（高優先權）。開 overlap 時，PRIO 的所有 stream group 共用同一對 stream，讓 forward_stream 固定。
- prefill worker thread 看到 `enable_overlap=False`：Scheduler.enable_overlap 改成依 thread 判斷的 property，所以 worker 仍走原本 pdmux 的 split-prefill 路徑，跑在低優先權的 prefill stream 上。
  - 結果另外做 `copy_to_cpu` 並記 copy_done，和 overlap 的結果格式一致。
  - prefill 完成後，在兩次 decode 送出之間合併進 running batch。
- server 不加 `--disable-overlap-schedule`。0.5.19 的 `check_server_args` 有一條「PD-Multiplexing is not compatible with overlap schedule」：server_args 解析後是唯讀，所以從原始碼重建這個函式、只拿掉這一條 assertion。

**smoke（job 850746 hgpn001；對照 pd_prio_g_v3 是 850710 hgpn008；(a) 負載）**

| | pd_prio_g_v3（無 overlap） | **pd_prio_go_v3（overlap）** | mixed4096_v3（參考，850655） |
|--|--:|--:|--:|
| solo TPOT p50（ms） | 4.51 | **3.63** | 3.60 |
| 13 req/s TPOT p50（ms） | 15.28 | **12.92** | 13.71 |
| 13 req/s TTFT p50（ms） | 113 | 130 | 69 |
| 輸出：solo／warm／13 req/s 與 pd_prio_g_v3 相同 | — | 64/64、62/64、291/300 | — |

- solo TPOT 降到 3.63 ms，與 mixed4096 的 3.60 相同，0.9 ms 的底線差消失。【已證】
- 13 req/s 時 TPOT −15%。TTFT p50 多 17 ms，推論是 prefill 的合併要等目前的 decode 步送出。
- 輸出一致率與「同一臂重跑」同一量級（先前是 292～294/300）。
- 只做了 PRIO（整卡）版。分區版（spread／spread40）的 decode stream 隨 group 變，還沒接 overlap。

### 第 4 項：kernel 交界的空窗（nsys，job 850774 hgpn；x3_graphpd 的 decode layer graph：bs 128、ctx 1536，FA3 decode＋fused_moe＋qkv／o bf16 GEMM；`--cuda-graph-trace=node`，前後各去掉 10% 的 kernel）

| 分區 | 每層時間 | kernel 數 | 交界空窗總和佔 span | 空窗 p10／中位數／p90 | 相鄰 kernel 重疊（負空窗） |
|--|--:|--:|--:|--|--:|
| 40 SM（只跑 decode） | 0.520 ms | 65,432 | **0.7%** | −3.8／−0.03／0.29 µs | 53 ms／2,432 ms |
| 整卡 | 0.289 ms | 116,952 | **1.0%** | −4.0／−0.03／0.29 µs | 188 ms／2,417 ms |

- 40 SM 下各 kernel 佔每層時間：fused_moe 44.4%（2 個／層，各 116 µs）、FA3 decode attention 43.0%（112 µs）、兩個 nvjet GEMM 共 7.8%，其餘都 ≤1.8%。
  - 空窗最大的是 `splitKreduce_kernel` 之後，平均 2.4 µs／次（每層一次，約佔每層 0.5%）；其他 kernel 之後的空窗都 ≤0.4 µs。
  - 另一條 stream（stream 7）是 harness 在 host 端的 randperm／sort，不屬於 layer，已排除。
- **判讀。【已證】** graph 內 kernel 交界的閒置只佔 0.7～1.0%。p10 是負的，表示下一個 kernel 的頭已經和上一個 kernel 的尾重疊在跑。
  - 這次沒有量的是「kernel 內部的爬升與排空」，例如最後一個 wave 只剩少數 CTA 時。nsys 看不到這段，要靠每 CTA 的時間戳或 DRAM 時間線才能量。
- **結論。** 用 PDL＋在 attention 尾段預取 MoE 開頭權重，能拿回的上限約 1%（空窗部分）。kernel 內部的 tail 還沒量，可能更大。若要做，下一步是在 attention 與 fused_moe 裡記 `%globaltimer`，看每個 kernel 最後 10% 時間內的 CTA 佔用率。目前先不動 kernel。

### 第 2 項（排最後）：暫存器當落地空間——vp8：K 由 consumer warp 用 LDG 直接讀進 MMA 暫存器（job 850796）
- **做法。** 每個 consumer warp 用 16 B LDG，把自己 16 個 key 的 K 直接讀成 m16n8k16 的 A fragment 暫存器，領先一個 tile、雙緩衝。V 仍走 TMA 進 smem；smem 只放 V，所以環可以深一倍。
  - 為了讓每個 lane 的 K 資料是同一列裡連續的 64 B（4×LDG.128），K 與 Q 用同一個 head dim 置換：lane t 的邏輯 k 對應實體 dim 32t＋4kk＋j。內積對 dim 置換不變，只差 MMA 內部的加總順序。
  - 正確性 gate PASS；對 FA3 的 max rel ≤2.5e-3，max rel 對 FA3 同樣是 3.7e-3（sweep）。
- **結果。** 括號內是每 SM GB/s／% of HBM。

| 設定（cfg＝MINB·1000＋NW·100＋STAGES） | 暫存器／spill | 40 SM | 48 SM | 整卡 |
|--|--|--|--|--|
| v6 1402＋KVS（參照） | 80／0 | **142.2 µs（71.0／61.8%）** | **127.0（66.2／69.3%）** | 113.2 |
| vp8 3403（每 SM 3 個 CTA、3 stage V） | 128／24 B | 213.0（47.4／41.3%） | 181.5 | 129.5 |
| vp8 1402（不限 CTA 數） | 140／0 | 248.9（40.5／35.3%） | 217.3 | 113.0 |
| vp8 5204（NW 2） | 128／24 B | 230.0 | 225.2 | 116.7 |
| vp8 1204 | 140／0 | 267.8 | 212.1 | **112.9** |
| v3 N128 | — | 158.9（63.5／55.3%） | 137.7 | 116.1 |

- **判讀。【已證：變慢】**
  - 40 SM 下最好的 vp8 比 v6 慢 50%（213 vs 142 µs）。整卡打平（113）。
  - 推論：K 要 32 個暫存器，雙緩衝就是 64 個。每個 thread 140 個暫存器，或限縮到 128 而 spill，結果每 SM 只能放 1～3 個 CTA。每個 warp 也只領先一個 tile，所以 LDG 的延遲沒有被藏住。
  - 「多條獨立請求流」的好處，被「在途量變少、occupancy 變低」完全抵消。
- **這輪（續九～續十一）的總結。** 每 SM GB/s 以 40 SM 時的極限 115 GB/s 為準。

| 嘗試 | 40 SM 結果 | 狀態 |
|--|--|--|
| v6 1402＋KVS（K、V 分開 mbarrier） | **140～142 µs，71～72 GB/s/SM，62～63% HBM** | **目前最佳** |
| L2 prefetch（3 種發法、L 1～16、P 4～64 KB） | 讀取者每 SM 速率不會提高 | 已證無效 |
| 3-D box（op 數減半） | 不變 | 已證無效 |
| 讀整條 1 KB token 列（vp7） | 更慢 | 已證無效 |
| 每 SM 1 CTA 共用深環（8／4 個 consumer warp） | 更慢（計算跟不上） | 已證無效 |
| skip-rescale | 不變 | 已證無效 |
| PDL／跨 kernel 空窗 | 上限約 1% | 量完，沒有做 |
| LDG 進暫存器（vp8） | 慢 50% | 已證無效 |

  - v6 的 loader 上限（consumer 不計算）是 82～84 GB/s/SM，約 72% HBM；計算再佔約 15%，原因是 consumer 持有 stage 的延遲。
  - 若要再往 90% HBM（103 GB/s/SM）推，剩下的方向是同時提高 loader 上限與縮短持有 stage 的時間，兩者都還沒有找到有效手段。

## X3（續十二）：每 CTA op 速率上限綁在哪個單位、kernel 內部排空（jobs 850815、850829 hgpn；40 SM；promotion none）

### 發 op 的單位（`x3pf iss`：每 SM 1 個 CTA，純讀取，每 SM 落地空間固定 192 KB；對照組同 job 重跑）
- **TMA 每個 issuer 一條獨立流。** W 個 warp × 每 warp T 個 thread 發 op，每條流讀自己的連續段；mbarrier 分「每條流各自一組」（own）與「全 CTA 共用一組」（shared）。

| chunk | W×T（流數） | own：每 SM GB/s（% HBM） | shared |
|--|--|--:|--:|
| 8 KB | 1×1（1 條，S＝24） | 49.1（42.8%） | 49.1 |
| 8 KB | 1×4（4 條，S＝6） | 70.3（61.3%） | **97.3（84.7%）** |
| 8 KB | 2×1（2 條） | 92.2（80.3%） | 92.5 |
| 8 KB | 4×1 | 95.5 | 97.4 |
| 8 KB | 8×1 | 94.3 | **97.9（85.3%）** |
| 16 KB | 1×1（S＝12） | 92.5（80.6%） | 92.4 |
| 16 KB | 1×4／2×1／4×1 | 95.9～96.7 | 96.8～97.4 |
| 32 KB | 1×1（S＝6） | 97.0（84.5%） | 97.2 |
| 32 KB | 2×1 | 96.5 | 97.7（85.1%） |

- **對照組（每 SM 多個 CTA、每 CTA 1 個 issuer，k_pf 同 job）。**

| 每 SM CTA 數 | 8 KB，S＝8 | 16 KB，S＝4 | 32 KB，S＝2～4 |
|--:|--:|--:|--:|
| 1 | 29.6 | 57.1 | 96.1 |
| 2 | 58.2 | 95.7 | 96.0 |
| 3 | 79.9 | 95.1 | 95.7 |
| 4 | 95.4（S4） | 95.2（S2） | — |

- **LDGSTS（每個 thread 都發 16 B cp.async）。** 最高只有 31 GB/s/SM（27% HBM），8 個 warp 以上就飽和。每個 CTA 約 1.95 G 個 16 B op/s，等於 31 GB/s，是發 op 速率的上限。
- **回答。**
  1. **上限不是綁在 CTA，也不是綁在 mbarrier。【已證】** 一個 CTA 內只要 2 個以上 issuer，或單一 issuer 用 16～32 KB 的 chunk 加上深窗，就能到 92～98 GB/s/SM（80～85% HBM）。shared 和 own barrier 一樣好，有時 shared 還更好（1×4：97 vs 70；own 組每條流只有 6 個 stage）。
  2. **綁在單一 issuer 的「等 barrier、再發」迴圈。【推論】** 單一 issuer、8 KB chunk 時，深窗（S＝24）是 49 GB/s，約 6 M op/s；淺窗（S≤8）約 29 GB/s，約 3.6 M op/s（續十的數字）。所以續十說的「每 CTA 3.5 M op/s」，其實是「單一 issuer、淺窗」這個條件下的速率。
  3. **一個 CTA 內多 issuer，最多到 97～98 GB/s/SM（85% HBM），到不了 115。【已證】** 40 SM 的實際天花板，各種做法都在 97～98 GB/s/SM（85% HBM）附近，這是 40 SM 能從 HBM 拿到的總頻寬（3.9 TB/s），不是單一 SM 的 issue 上限。【推論】
- **套回 v6（850829）。** producer warp 改成每個 box 由不同 lane 發（2-D 用 4 個 lane，B3 用 2 個 lane，flags&32）。

| 設定 | 40 SM | 48 SM | 整卡 |
|--|--|--|--|
| 1402＋KVS | 143.0 µs（70.6／61.5%） | 133.3 | 116.1 |
| ＋多 issuer（2-D） | 149.3（67.6／58.9%） | 135.2 | 115.8 |
| ＋B3＋多 issuer | 142.9（70.6／61.5%） | 133.6 | 115.2 |
| 不計算（loader）：單 issuer → 多 issuer | 123.8 → 125.4 | 121.7 → 122.7 | — |

  - **沒有效果。【已證】** v6 每 SM 本來就有 3 個 producer（3 個 CTA），所以 v6 不是被 issuer 卡住。

### kernel 內部排空（`x3_drain.py`：每個 CTA 用 %globaltimer 記起訖，3 次取最後一次）
- 定義：D＝最後結束減最早開始；排空＝最後一個 CTA 開始之後到結束的時間；尾段佔用率＝最後 10% D 內平均在跑的 CTA 數 ÷ 中段 80% 的平均；損失＝1 − 全程平均佔用 ÷ 中段佔用。

| kernel | 分區 | D µs | CTA 數 | 同時最多 | 尾段佔用率 | 排空 µs（佔 D） | 損失 |
|--|--|--:|--:|--:|--:|--:|--:|
| v6 1402＋KVS | 40 SM | 139.3 | 512 | 120 | **0.20** | 25.1（**18.0%**） | **7.1%** |
| fused_moe up | 40 SM | 132.4 | 2,220 | 160 | 0.53 | 5.4（4.1%） | 4.5% |
| fused_moe down | 40 SM | 78.6 | 2,960 | 320 | 0.37 | 3.3（4.2%） | 5.5% |
| v6 1402＋KVS | 整卡 | 110.8 | 512 | 396 | 0.12 | 27.1（24.5%） | 7.4% |
| fused_moe up | 整卡 | 93.7 | 2,220 | 528 | 0.49 | 16.9（18.0%） | 4.9% |
| fused_moe down | 整卡 | 53.2 | 2,960 | 1,056 | 0.39 | 13.3（25.0%） | 5.9% |

- **判讀。**
  - v6 的 512 個 CTA 在 40 SM 上是 4.27 個 wave（每 SM 3 個）。最後一個 wave 只有 27% 滿，每個 CTA 又長（約 33 µs），所以尾段只剩兩成佔用，排空佔 18%。【已證】
  - 以「中段佔用」為準，損失約 7%（40 SM）。這是 v6 還能拿回的時間上限。做法是讓工作切得更細、更平均：persistent＋固定大小的 key chunk＋combine，或讓 CTA 數剛好是 wave 的整數倍。【推論】
  - fused_moe 在 40 SM 的損失約 5%，整卡的排空佔比較高（18～25%）。

## X3 小結（kernel 線暫停，2026-11-24）

### 各層上限
| 上限 | 數值 | 狀態 | 依據 |
|--|--|--|--|
| 每 SM 讀取上限（少數 SM 時） | 約 158 GB/s（約 80 B/clk），從 L2 讀或從 DRAM 讀都一樣 | 已證 | X3 第一階段（8 SM：1,282 GB/s；L2 常駐讀同值） |
| 40 SM 時 HBM 平分給每 SM | 4,591 ÷ 40＝115 GB/s（100% HBM） | 定義 | HBM 峰值是實測 TMA 整卡 4,591 GB/s |
| 40 SM 實際可達 | **97～98 GB/s/SM（85% HBM）**；微基準的 TMA 與多 issuer 都停在這裡 | 已證（現象）；原因推論是 40 SM 的總頻寬上限 | 續十二 iss、續十基準 |
| 單一 issuer 的 op 速率 | 淺窗（S≤8）約 3.5 M op/s，深窗約 6 M op/s。這是 issuer「等 barrier、再發」的迴圈，不是 CTA 或 mbarrier 的硬上限 | 已證：2 個以上 issuer 就能到 97；機制為推論 | 續十、續十二 |
| LDGSTS 全 thread 發 | 31 GB/s/SM（27% HBM） | 已證 | 續十二 |
| v6 loader 上限（consumer 不計算） | 82～84 GB/s/SM（71～72% HBM），低於微基準的 97 | 已證（數值）；原因不明 | 續十、十二。不是交錯存取（vp7 已排除），也不是 issuer（多 issuer 已排除） |
| v6 計算再扣掉 | 約 15%（123→141 µs） | 已證；原因推論是 consumer 持有 stage 的延遲 | skip-rescale 沒有效果 |
| v6 kernel 內部排空 | 40 SM 尾段佔用 20%、排空 18%，可拿回約 7% | 已證（量測）；可回收量為推論 | 續十二 drain |
| kernel 交界空窗 | 0.7%（40 SM）、1.0%（整卡） | 已證 | 續十一 nsys |

### 現在最好的 decode 組態
- **`VP_DEC_ATTN=auto`（pyhook10）**：分區 ≤64 SM 用 v6，整卡用 v3。分派依 capture stream 的分區決定。
  - v6 設定：cfg 1402（4 個 consumer warp、BN 64、2 stage、每 SM 3 個 CTA）＋K／V 分開 mbarrier（`VP_V6_FLAGS=1`）＋L2 promotion none（預設）。
- **40 SM：約 141 µs，71 GB/s/SM，約 62% HBM。** 對照 v3 是 157～160 µs（約 55%），FA3 page 256 是 206 µs（42.5%）。
  - 48 SM：約 127 µs（約 69% HBM）。整卡用 v3：約 106 µs（約 83%）。
  - bs 128、ctx 1536、page 256 的微基準。
- teacher-forced logit 差與 v3／FlashInfer 同量級；pdspread40 serving smoke 通過。
- DeepGEMM `VP_DG_SMS_TABLE=1`：逐位元相同，只有 chunk2048 類 baseline 命中（53%）。

### 試過但失敗的做法
| 做法 | 結果 | 原因 |
|--|--|--|
| FA3 調參、從原始碼改 FA3（stages、BLOCK_N、2 CTA/SM、暫存器分配） | 無效或略差 | PackGQA 把 8 列補成 64 列；kernel 被延遲綁住（續一～續二） |
| 現成替代（FlashInfer、trtllm／XQA、DeepGEMM MoE 等） | 沒有勝過自寫 kernel | 續三 |
| Triton v1～v5、多 stream v5 | v3 最好（40 SM 158 µs） | 續四 |
| MoE warp_specialize、N-tile、in-loop prefetch | 負或打平 | 續六 |
| v6 persistent grid | 負 | 合併區不能借用 ring，每 SM 的 CTA 數變少 |
| L2 prefetch（同一個 thread、producer warp、k 個專用 SM） | 讀取者速率沒有提高 | 預取 op 和讀取 op 共用 issuer；讀取者的限制不是延遲（續十） |
| 3-D box（op 數減半） | 不變 | v6 不是 op 速率限制 |
| 讀整條 1 KB token 列（vp7） | 更慢（loader 67～70） | 存取型態不是 v6 loader 的瓶頸（續十一） |
| 每 SM 1 CTA 深環（8／4 個 consumer warp） | 更慢 | 計算跟不上；16 個 warp 時 smem 只放得下 1 個 stage |
| skip-rescale | 不變 | 計算成本是延遲，不是指令數 |
| LDG 進暫存器（vp8） | 40 SM 慢 50% | 暫存器壓力讓 occupancy 下降，LDG 延遲沒被藏住 |
| v6 多 issuer | 不變 | v6 不是 issuer 限制 |
| PDL／跨 kernel 預取 | 沒有做 | 交界空窗只有 1% |
| 依功耗少給 prefill SM、軟體限速 | 整體沒有賺（E 0.89～1.04） | 功耗上限下總工作量不變（續八 A） |

### 重啟條件與候選方向
- **重啟條件。** 符合任一項就重啟：
  - serving 正式輪次顯示 decode attention 佔 TPOT 的比例仍然很大，而且 40 SM 是確定的工作點；
  - 出現新的 kernel 技術，例如 CUTLASS／CuTe 提供 GQA decode 的 swap-AB 範本；
  - 要改用不同的模型形狀，例如 GQA 4／16，或 head dim 不是 128。
- **候選方向（依預估收益）。**
  1. **v6 消除尾段（約 7%）。** 用 persistent＋固定 key chunk＋combine，讓工作量平均；或在 bs 已知時選 split，讓 CTA 數是每 SM CTA 數 × SM 數的整數倍。須注意 split 的固定成本，續四／續七已見 split 2 變慢。
  2. **查明 v6 loader 84 對比微基準 97 的落差。** 差在 2-D 分頁 box（每 tile 查一次 page）、consumer 釋放 stage 的時序，還是多個 CTA 共用 SM 的排程。可以從微基準往 v6 一步一步加條件，找出掉速的那一步。
  3. **縮短 consumer 持有 stage 的時間。** 例如 K 計算完就先釋放 K buffer（K、V 分開 empty barrier），讓 K 的 slot 早一點重新填。
  4. **MoE。** 等 DeepGEMM／CUTLASS 的 grouped GEMM 版本，40 SM 時的尾段損失約 5%。

### round K（2026-11-24）：pdspread40 `_auto` 臂作廢（實際跑的是 FA3，不是 v6）

- 850770／850772／850773 的 `pdspread40_p256_auto` server log 有 `fallback to FA3: v6 no VP_V6_LIB`。原因是 jsrv3 沒有建 `x3_v6.so`、也沒有設 `VP_V6_LIB`（kernel agent 的 x3srv2 在 job 開頭建置並跑閘門）。
- 所以這三個 job 的 auto 臂量到的是「40 SM 用 FA3」，不是 v6，不能拿來判斷 v6。它在 (a)(b) 比 v3 差（goodput tight 90%：(a) 12.34 對 14.18、(b) 16.37 對 18.50），只說明 v3 在 40 SM 比 FA3 好。
- 已修：jsrv4 在 ARMS 含 `_auto` 時，於 job 開頭建置 x3_v6.so、跑 `x3_v6_test.py` 閘門，並把 `VP_V6_LIB` 傳給 auto 臂。重跑 850879（(a)(b)，auto＋v3 同節點）、850880（(c)）。
- 同 job 的 mixed4096_v3、pdpriogo_v3、pdspread40_v3 臂不受影響，照常計分。

### round K 結果摘要（詳見 A0.md「同卡 PD round K」）
- 重跑的 auto 臂（850879／850880）：server log 有 `-> v6` 與 `v6 1000` 次呼叫，`x3_v6_test.py` 閘門 PASS。
- v6 對 v3 同節點：(a) +4.7% goodput（TPOT −5～−11%），(b)(c) 持平。先前單趟 smoke 的 −20% 沒有被複現。
- pd_prio_go_v3 對 mixed4096_v3：(a) 輸 20% 以上、(b) −8.2%、(c) +2.7%。TPOT 底線已解決，剩下的差距在 TTFT（(a) p50 176 對 79 ms）。
- 下一個可問的問題：prefill 在 overlap 迴圈裡的合併時機，以及低優先權 stream 讓 prefill 拖長多少。可以拿 `VP_FWDLOG` 量 prefill forward 的時間跨度，對照 mixed 的 extend 段。還沒做。

## pd_prio_go_v3 的 TTFT 組成（job 851110 hgpn011，單卡；(a) 13 req/s，1000 個 request；`VP_PFLOG`，`src/pyhook15`，分析 `src/pd/ttft_breakdown.py`）

**方法。**
- overlap 迴圈對每個被 prefill 的 request 記 perf_counter 時間戳（與 SGLang 的 `SchedulerReqTimeStats` 同一個時鐘）：
  - wq：進入 scheduler 等待佇列
  - form0／form1：開始／完成組 prefill batch
  - wstart：worker thread 開始
  - gdone：prefill 的 GPU 工作完成（worker 自己 sync）
  - merge：結果處理完，first token 交給 detokenizer
- 另記 prefill stream 上的 CUDA event 時間。
- 限制：
  - `created_time` 在 scheduler 端是 0，所以 tokenize＋送進 scheduler 這段量不到。用 client TTFT 減 server 端總和推估。
  - 這一版 log 有 64 KB 緩衝，server 被 kill 時最後約 180 列沒有寫出。之後的 pyhook16 改成逐行寫。

| 段（ms） | 平均 | p50 | p90 | p99 |
|--|--:|--:|--:|--:|
| 排隊等 prefill 槽（wq→form0） | 37.4 | 23.7 | 94.0 | 178 |
| 組 batch＋啟動 worker | 1.0 | 1.0 | 1.1 | 1.3 |
| prefill 執行（wstart→gdone） | 96.5 | 85.7 | 179 | 287 |
| 完成到合併（gdone→merge） | 6.1 | 6.2 | 9.0 | 10.0 |
| server 端合計（wq→merge） | 141 | 124 | 247 | 416 |
| client TTFT | — | 147 | 288 | — |

- **prefill 被 decode 擠【已證】**：
  - 每 1k token 的 prefill GPU 時間，solo 是 14.3 ms，13 req/s（decode bs p50 47）是 23.5 ms，拉長 1.65 倍。
  - 換算成同 token 數的 solo 執行時間，平均 64.7 ms，實際 96.5 ms。
- **排隊是執行拉長的連帶結果【推論】**：只有一個 prefill 在途，prefill 槽有 65% 的時間在執行。
- **合併延遲小【已證】**：p50 6 ms，約半個 decode 步。
- client 與 server 端 p50 相差約 23 ms，是 tokenize、送進 scheduler 與 detokenize／HTTP，兩臂都有。
- **結論**：主因是低優先權的 prefill 被高優先權 decode 擠慢。依 coordinator 的分支，下一步試 pd_spread40＋overlap（`pdspread40go_auto`）。「立刻合併」最多只能省約 6 ms，先不做。

### pd_spread40＋overlap（`pdspread40go_p256_auto`）smoke：TTFT 沒有改善，停下回報（job 851135 hgpn011，單卡；(a)；`src/pyhook16`）

**做法。** pyhook16 讓 overlap 的 forward_stream 跟著 stream group 切換：
- 沒有 prefill 時用 decode-only group（132 SM，走 v3）；有 prefill 時用分區 group 的 40 SM（走 v6）。
- 兩個 decode stream 之間用 `wait_stream` 保證第 i+1 步在第 i 步之後。

**正確性。**
- job log 顯示生效的 kernel：`132 SM -> v3`、`40 SM -> v6`，v6 被呼叫 1000 次以上。
- 輸出與 pdspread40_auto（850879）相比：solo 64/64 相同，warm 49/64 相同。
  - warm 的不同點都是早期分岔、內容通順的另一種寫法。
  - 推論：overlap 改變了每一步落在 v3（整卡）還是 v6（40 SM）。對照組 v3 對 v6 的 warm 也只有 52/64 相同。

**結果（13 req/s，300 個 request；與 pd_prio_go_v3 的 851110 不同 job，但同一台 hgpn011）**

| | pd_prio_go_v3（851110，1000 req） | pdspread40go_auto（851135，300 req） |
|--|--:|--:|
| client TTFT p50 | 147 ms | 143 ms（pd_prio_go 的 300 req smoke 是 130） |
| TPOT p50 | 13.86 ms | 14.38 ms |
| solo TPOT | 3.60 ms | 3.63 ms |
| 排隊 平均／p50 | 37.4／23.7 ms | 39.2／30.8 ms |
| prefill 執行 平均／p50 | 96.5／85.7 ms | 93.6／85.8 ms |
| 完成到合併 p50 | 6.2 ms | 11.0 ms |
| 每 1k token prefill GPU 時間：solo → 負載下 | 14.3 → 23.5 ms（132 SM，1.65 倍） | 18.0 → 22.7 ms（92 SM，1.26 倍） |

- **prefill 有自己的 92 SM，負載下仍被拉長 1.26 倍【已證】**。green context 分開了 SM，但 DRAM 與 L2 仍然共用（拉長的原因是推論）。
- 92 SM 本身又比整卡慢 26%（solo 18.0 對 14.3）。兩者相乘，負載下的 prefill 速度和 PRIO 版幾乎一樣，所以 TTFT 沒有改善。
- 合併延遲變大（11 對 6 ms），因為 decode 在 40 SM 上一步更久。
- 依「結果不符預期就停」：沒有跑 (a)(b)(c) 全網格，先回報。

## X3（續十三）：修 v6 尾段、追 loader 差距（kernel 線依使用者核准重啟）

### 1. 尾段：split 與 persistent＋atomic 動態領工作（vp9；job 851326；promotion none）
- **vp9 設計。** v6 改成 persistent，producer 用 `atomicAdd` 領 work item（kv head, request, split）。
  - 每個 ring stage 在 smem 標上 (item, tile, ntile)，consumer 照 producer 的順序走，ring 跨 item 不停。
  - 沒有 tile 的 item 由 producer 自己寫結果（輸出 0、lse＝−inf）。
  - 計數器每次 launch 前用 `cudaMemsetAsync` 歸零，可放進 graph。
  - 正確性 gate PASS（max rel 4e-3）。
- **結果。** 括號內是每 SM GB/s／% HBM；p＝vp9，cfg＝J·10000＋NW·100＋STAGES，最後一欄是每 SM CTA 數。

| 設定 | 40 SM | 48 SM | 整卡 |
|--|--|--|--|
| v6 1402＋KVS，split 1（參照） | **145.2 µs（69.5／60.6%）** | **129.5** | 115.1 |
| v6 1402＋KVS，split 2 | 167.5（60.2／52.5%） | 155.9 | 121.0 |
| v6 1402＋KVS，split 3 | 186.3（54.2／47.2%） | 166.0 | 123.2 |
| vp9 20202，split 1，每 SM 3 個 | 160.4（62.9／54.8%） | 138.8 | 122.4 |
| vp9 10202，split 2，每 SM 5 個 | 172.4（58.6／51.0%） | 155.8 | 126.4 |
| vp9 20202，split 2／3／4／6 | 183.0／200.2／215.3／252.7 | 166.9～216.6 | 124.0～129.6 |
| v3 N128 | 159.8（63.2／55.0%） | 138.0 | 117.2 |

- **判讀。【已證：全部變慢】**
  - **split 愈多愈慢，persistent 與否都一樣。** 1402 split 2 就慢 15%，比尾段能拿回的 7% 還多。所以每個 item 的固定成本（換 item 時載入 Q、結束時的合併 epilogue、split＞1 的 combine）比尾段損失大。【推論】
  - vp9 不 split 也慢了 10%（160 vs 145）。原因是合併區不能借用 ring，而 1402 形狀在 persistent 時每 SM 只能放 2 個 CTA，只好改用 20202 形狀，再加上動態領工作的成本。
  - 尾段 7% 目前拿不回來。要先把每個 item 的固定成本降下來（例如 epilogue 不經 smem、Q 預先載入），split 才划算。

## prefill 排隊／在途時拉高 prefill 份額：(a) 13 req/s 取捨曲線（job 851325 hgpn038、851425 hgpn024；各 4 GPU，對照臂同 job 同節點；`src/pyhook17`，曲線 `src/pd/share_curve.py`）

**旋鈕**（都建立在 pd_prio_go_v3 上）：
- (i) `VP_PF_BOOST`：prefill 改在事先建好的高優先權 stream 上送出。
  - eq：與 decode 同優先權（−3）。
  - gt：decode 降到 −2，prefill 用 −3。
  - 回答：只靠優先權能換回多少 TTFT。
- (ii) `VP_PF_YIELD_K=k`：prefill 在途時，每送 k 個 decode 步就讓出一步。讓出的那一步不送 decode，等約一個 decode 步，或等到 prefill 完成。
  - 回答：讓出頻率對應的 TTFT 與 TPOT／TBT 曲線。
- (iii) `VP_PF_TRIG=q`：只在等待 prefill 的 request ≥ q 時才讓出（套在 k=1）。
  - 回答：把讓出集中在排隊時，能不能落到 (ii) 曲線之外，也就是同 TTFT 下 TBT 更好。
- 每個臂的 server log 都印出實際的 boost 次數與讓出次數，確認旋鈕有生效。

**第 1 輪（851325）**
|--|--:|--:|--:|--:|--:|--:|--:|
| mixed4096_p256_v3 | 73 | 116 | 15.42 | 52.8 | 3379 | 1.00 | 1.00 |
| pdpriogo_p256_v3 | 149 | 294 | 13.92 | 26.2 | 3383 | 2.04 | 0.50 |
| pdpriogo_p256_v3_kBeq | 144 | 277 | 14.15 | 28.4 | 3381 | 1.97 | 0.54 |
| pdpriogo_p256_v3_kBgt | 143 | 275 | 14.14 | 27.1 | 3382 | 1.95 | 0.51 |
| pdpriogo_p256_v3_kY1 | 92 | 165 | 16.71 | 45.2 | 3378 | 1.26 | 0.86 |
| pdpriogo_p256_v3_kY2 | 107 | 199 | 15.31 | 40.8 | 3381 | 1.47 | 0.77 |
| pdpriogo_p256_v3_kY4 | 133 | 243 | 14.42 | 36.3 | 3383 | 1.82 | 0.69 |

**第 2 輪（851425）**
|--|--:|--:|--:|--:|--:|--:|--:|
| mixed4096_p256_v3 | 76 | 121 | 16.32 | 54.4 | 3378 | 1.00 | 1.00 |
| pdpriogo_p256_v3_kY1 | 94 | 169 | 17.55 | 47.5 | 3377 | 1.24 | 0.87 |
| pdpriogo_p256_v3_kY1_kT1 | 112 | 190 | 15.32 | 41.3 | 3381 | 1.48 | 0.76 |
| pdpriogo_p256_v3_kY1_kT2 | 139 | 232 | 14.99 | 38.0 | 3382 | 1.84 | 0.70 |
| pdpriogo_p256_v3_kY1_kT4 | 157 | 302 | 14.51 | 27.0 | 3382 | 2.07 | 0.50 |

**觀察。**
- **(i) 優先權幾乎沒用【已證】**：TTFT p50 149 → 143～144 ms。推論是 prefill 變慢不是排程順序的問題，而是兩者同時在 GPU 上跑時搶資源。
- **(ii) 讓出可以換 TTFT，但 TBT 一起變差【已證】**：
  - 換算成對 mixed 的比值（TTFT p50、P99 TBT）：k=4 是 1.82／0.69，k=2 是 1.47／0.77，k=1 是 1.26／0.86（第 2 輪重跑 1.24／0.87）。
- **(iii) 觸發門檻沒有落到曲線外【已證】**：T1 是 1.48／0.76、T2 是 1.84／0.70、T4 是 2.07／0.50，都落在 (ii) 的曲線上。例如 T1 ≈ k=2、T2 ≈ k=4。
- **判準不成立**：要求 TTFT p50 ≤ 1.2 倍 mixed，同時 P99 TBT 明顯優於 mixed。
  - 最接近的點是 k=1：TTFT 1.24～1.26 倍、TBT 0.86～0.87 倍。
  - 照曲線外推，TTFT 到 1.2 倍時 TBT 約 0.9 倍，已經不算明顯優於。
- **結論**：「拉高 prefill 份額」這條線不成立。依 coordinator 的指示停下，改做 P6（依 SLO 自動切模式）。沒有跑 (a)(b)(c) 全網格。

### 2. v6 loader 84 對比微基準 97 的差距（jobs 851335、851340、851346）
| 假設 | 測法 | 結果 | 結論 |
|--|--|--|--|
| page id 間接讀取是串行依賴 | producer 一次把整個 item 的 page id 讀進暫存器（flags&64），之後 tile 不再等 global load | 40 SM 不計算：125.0→125.7 µs；有計算：146.4→146.7 | **不是**【已證】 |
| 每列只讀 256 B 的交錯存取（4 個 kv head 交錯） | HK＝1（每列 256 B 連續），bs 512，總位元組相同 | 不計算 125.3 µs（80.4 GB/s/SM），和 HK＝4 一樣 | **不是**【已證】。ncu：DRAM 讀＝KV 位元組，沒有多讀 |
| 最後一個 wave 的尾段 | bs 120（480 個 CTA＝每 SM 3 個時剛好 4 個 wave） | 有計算：**74.8 GB/s/SM（65.1% HBM）**，bs 128 是 69.5（60.6%），每位元組快 7.6%。不計算：82.1 vs 80.4，只快 2% | 尾段解釋了有計算時約 7% 的損失【已證】，但 loader 的落差不是它造成的 |
| op 大小與在途量 | 對照 x3pf：v6 1402 每 CTA 8 個 8 KB op 在途、每 SM 3 個 CTA | 對應的微基準組態（每 SM 3 個 CTA、8 KB、S＝8）正好是 79.9 GB/s/SM，等於 v6 不計算的 80～82 | **v6 的 loader 和同樣 op 大小、同樣在途量的微基準一致**【已證，數字吻合】。微基準的 97 要用 16～32 KB 的 op，或每 SM 4 個 CTA |
| 換成 16 KB op（B3）為什麼沒有變快 | 850743／850829 | B3 不計算 121～126 µs，和 2-D 相同 | 推論：v6 每個 CTA 的生命週期短（768 KB，約 28 µs），每 SM 要輪 4 個 CTA，每個 CTA 開頭都有 pipeline 填充的延遲。微基準是每 SM 1 個 CTA 連續讀 5 MB。這是剩下的差距，尚未直接驗證 |

### 3. decode MoE up：grouped GEMV kernel（`src/pd/x3_moegemv.cu`；jobs 851355、851403、851479、851483、851522）
- **問題設定（與 x3_moe 相同）。** bs 128，top-8，第 3 層路由；1,024 個有效 slot，排在 2,959 個 sorted 列中；權重唯一位元組 352.3 MB；FP8 W8A8，block scale 128。參照是 Triton tuned 版（BLOCK_M 16、N 128、K 128、w4、s3、TMA）。
- **三版設計（swap-AB：權重列當 MMA M，expert block 的 16 個 slot 當 N；用 `mma.sync.m16n8k32.e4m3`）。**
  - moe_up：每個 2-D box 是 128 B×BN 列，producer 由兩個 lane 發 op。
  - moe_up2：一個 3-D box 取 16 列完整的 2 KB 列（32 KB 連續）；consumer warp 切 K，每個 unit 結束時經 smem 做 reduction。
  - moe_up3：每個 warp 獨自處理一個 unit，沒有 split-K、也沒有每 unit 的 barrier；activation 雙緩衝。
- **數值。** 對 Triton 的 max |Δ|／max |ref| 是 3.4e-3；|Δ|／|ref| 的 99.9 百分位是 2.0e-2（FP8 block-scale 的累加順序不同），沒有 NaN。
- **結果（40 SM）。** 括號內是每 SM GB/s／% HBM。

| kernel | 有計算 | 只量 loader（不計算） |
|--|--|--|
| **Triton tuned** | **137 µs（64.3／56.0%）** | — |
| moe_up NW4 S3，每 SM 2 個 CTA | 264～274 µs（32～33／28～29%） | 145 µs（60.9／53.0%） |
| moe_up NW8 S3，每 SM 1 個 CTA | 263～275 µs（32～33） | 149 µs（59.0） |
| moe_up2 NW4 S2，每 SM 2 個 CTA | 352 µs（25.0） | **121 µs（73.0／63.6%）** |
| moe_up2 NW8 S5 | 452 µs（19.5） | 146 µs（60.3） |
| moe_up3 NW4 S5，每 SM 2 個 CTA | 887 µs（9.9） | launch failure（沒追） |

  - 48 SM 與整卡結論相同：Triton 120／99 µs，最佳 GEMV 220～229／111～125 µs。
- **判讀。【已證】**
  - (a) 這個權重配置下，loader 本身最好只到 73 GB/s/SM（63.6% HBM）。即使計算完全免費，也只比 Triton 的總時間快約 14%，達不到 ≥15% 的門檻。
  - (b) 有計算時都慢了 2 倍以上：每個 warp 的 FP8 mma 鏈只有 1～2 個 warp 在跑、被延遲綁住；moe_up2 每個 unit 的 reduction 加 barrier 等固定成本更重。
- **依門檻，這一項到此停止**，不做 down，也不接 serving。
- **若要重啟。** 需要能讓 loader 接近 97 GB/s/SM 的權重讀法，例如每 SM 4 個以上 issuer 的長串流、每個 CTA 一次領多個 expert，再搭配 wgmma（M≥64，把多個 expert 的權重列併成一個 warpgroup tile）。這比較像 DeepGEMM 或 CUTLASS 的 grouped GEMM，不是 GEMV 小 kernel。

### X3 小結補充（續十三之後）
- v6 尾段【已證】：CTA 數剛好是 wave 的整數倍時（bs 120），每位元組快 7.6%（40 SM：65.1% vs 60.6% HBM）。但用 split 或 persistent 動態領工作去湊整數 wave，每個 item 的固定成本更高，反而更慢。所以 serving 時的尾段損失會隨 bs 在 0～7% 之間變動。
- v6 loader 的落差：不是 page 間接讀取，也不是交錯存取。它和同樣 op 大小、同樣在途量的微基準一致；剩下的推論是短命 CTA 的填充延遲。
- decode MoE grouped GEMV：數值正確，但比 Triton 慢 2 倍。loader 上限 73 GB/s/SM，不足以達到 ≥15% 的門檻，所以停止。
- kernel 線再次暫停，重啟條件同上節。

## P6（依 SLO 逐步選 PD 或 colocate）smoke：三次都沒有過，停下回報（job 851537、851566、851602，hgpn011，單卡；(a) 13 req/s 300 個 request；`src/pyhook18`）

**做法（`VP_P6=1`，建立在 pd_prio_go_v3 的 overlap 迴圈上）。**
- 每一步都走 SGLang 自己的 `get_next_batch_to_run`。
  - PD 步：暫時把 `get_new_batch_prefill` 換成「不組 prefill」。
  - colocate 步：暫時設 `chunked_prefill_size`＝chunk、`is_mixed_chunk`＝True，組出 MIXED batch，由 overlap 的 `run_batch` 在 decode stream 上執行。
- 決策規則：
  - 估「head request 走 PD 的 TTFT」＝已等時間＋在途 PD prefill 的剩餘時間＋自己的 prefill 時間 × 1.65（solo 14.3 ms／1k token）。
  - 超過 α × TTFT 門檻（tight：7.5 × solo TTFT＝319 ms）就考慮 colocate。
  - 再估 colocate 那一步的時間（decode 步 EMA＋chunk prefill 時間）；超過 TBT 門檻（7.5 × TPOT_solo＝27.1 ms）就仍走 PD。
  - smoke 用 α＝0.5，加 `_kS1`：chunk 太大時縮到預估放得進 TBT 門檻、且 ≥ 256 token 的大小。

**第 1 次（851537）**：colocate 的 MIXED batch 被送進 pdmux 的 prefill graph runner，在 decode stream 上 replay，崩潰（`'NoneType' object has no attribute 'forward_batch'`）。
- 修法：colocate 步在 scheduler thread 上設旗標，讓 `prefill_cuda_graph_runner.can_run_graph` 回 False，改走 eager。

**第 2 次（851566）**：同一個錯誤，改從 eager runner 發生。
- 原因：breakable prefill graph 在 `execute()` 期間會把共用的 `layer_model.forward` 換成 replay 函式。PD worker thread 正在執行 prefill graph 時，scheduler thread 的 eager forward 會呼叫到被換掉的 forward。
- 修法：PD worker 的 `run_batch` 與 colocate 的 `run_batch` 共用一把鎖，讓兩者的 CPU 段不交錯。

**第 3 次（851602）**：沒有崩潰，但結果遠差於預期。
- 輸出：solo 64/64 與 pd_prio_go_v3（851110）相同，warm 49/64。
- 13 req/s：TTFT p50 2,477 ms、TPOT p50 34.3 ms、P99 ITL 80 ms、throughput 2,391 tok/s，跟不上到達率。對照 pd_prio_go_v3 是 147 ms／13.9 ms，mixed4096 是 73～76 ms／15.4～16.3 ms。
- 決策統計：colocate 201 步（202 個 request）、PD 345 個 request、TBT 擋下 367 次。
- 推論（未證）：
  - 那把鎖會讓 decode 步等 PD prefill 的 `run_batch` 整段 CPU 段，其中可能含同步。
  - colocate 走 eager 而不是 graph，本身也慢。
  - 兩者可能讓 decode 停頓，進而造成排隊。
- **依 coordinator 的指示停下，不再重試。**

## P6 v2：整段時間互斥的模式切換（job 851655 hgpn058，3 GPU 同 job；(a) 13 req/s 1000 個 request；`src/pyhook19`）

**做法（`VP_P6=1`）。**
- 同一時間只有一種模式，拿掉了 v1 的鎖與強制 eager。
  - **PD 模式**：pd_prio_go_v3 原樣。
  - **COLO 模式**：完全走 SGLang mixed-chunk 的路徑。decode 迴圈用 `get_next_batch_to_run` 組 MIXED batch，chunk 4096，prefill CUDA graph 的用法和 mixed4096 相同；這段時間不會有 PD prefill 在途。
- **切換**：
  - 預估 head request 走 PD 的 TTFT 超過 α × 319 ms（tight 門檻）時，先停派 PD prefill（DRAIN）；在途的合併完才進 COLO。
  - 佇列清空，或預估值連續 N＝32 步低於 β＝0.25 × 門檻，才回 PD。chunk 到一半的 request 不切。
- 臂與它們回答的問題：
  - α＝0.5：實際規則下兩種模式各佔多少時間、切換幾次、效果如何。
  - α＝0（強制 colocate）：COLO 模式在這個 server 裡是否等同 mixed4096、有沒有額外停頓。
  - mixed4096_v3：同節點基準。

| arm | TTFT p50 | TTFT p90 | TPOT p50 | P99 TBT | tok/s | TTFT p50 / mixed | P99 TBT / mixed |
|--|--:|--:|--:|--:|--:|--:|--:|
| pdpriogo_p256_v3_kP_kA0.5 | 137 | 240 | 14.96 | 53.5 | 3380 | 1.79 | 0.96 |
| pdpriogo_p256_v3_kP_kA0 | 75 | 121 | 16.00 | 53.8 | 3379 | 0.98 | 0.97 |
| mixed4096_p256_v3 | 76 | 124 | 16.46 | 55.6 | 3377 | 1.00 | 1.00 |

| | 模式時間 PD／DRAIN／COLO | 切換次數 | tight 達標率 | 輸出相同 |
|--|--|--:|--:|--|
| α＝0.5 | 94.4%／2.1%／3.5% | 105 | 98.4% | 與 pd_prio_go_v3 相比 solo 64/64、warm 48/64 |
| α＝0（強制 colocate） | 89.3%／0／10.7%（PD 時間＝佇列空、只有 decode 的步） | 2,163 | 100% | **與 mixed4096 相比 solo 64/64、warm 64/64** |
| mixed4096_v3 | — | — | 100% | 與 851325 的 mixed4096 相比 64/64 |

**觀察。**
- **COLO 模式＝mixed4096，smoke 判準通過【已證】**：
  - α＝0 的 TTFT p50 75 對 76 ms、TPOT p50 16.0 對 16.5 ms、P99 TBT 53.8 對 55.6 ms。
  - 輸出逐字相同，沒有額外停頓。
- **α＝0.5 兩頭都沒拿到【已證】**：
  - COLO 只佔 3.5% 的時間，但 P99 TBT 已經升到 53.5 ms，與 mixed 同級（pd_prio_go_v3 是 26 ms）。
  - TTFT p50 137 ms 仍是 PD 的水準（mixed 的 1.79 倍）。
  - 推論：P99 TBT 由 COLO 期間的 mixed 步決定，只要偶爾進 COLO，PD 在 TBT 上的優勢就沒了。TTFT 則由佔 94% 時間的 PD 模式決定。
- **對判準的意義（推論）**：α＝0 就是 mixed4096，goodput 只會打平；α＝0.5 在 TTFT 與 TBT 上都不比 mixed 好。所以 P6 的模式切換在 (a) 最多只能「打平 mixed」，做不到「≥ mixed 且 TBT 更好」。依「結果不符預期就停」，沒有接著跑同 job 對照與全網格。

**P6 結論（coordinator 定稿，2026-11-24）**：P6 在 α＝0 時等於 mixed4096，可當保底；α＞0 時 TTFT 和 TBT 兩頭都拿不到，P99 TBT 由偶發的 mixed 步決定。不跑全網格。

## X3（續十四）：雙份權重排列（decode 專用 MoE 權重）——先量讀取天花板（`x3pf moe`，job 851699 hgpn；只讀不算）
- **方法。**
  - 隨機選 117 個 expert（和 decode 第 3 層的 distinct expert 數相同），讀它們的 FP8 權重：up [E][1536][2048] 共 368 MB，down [E][2048][768] 共 184 MB。
  - 每 SM 1 個 CTA、W 個 issuer warp，每個 warp 有 S 層 ring，chunk 16／32 KB；串流各自讀 chunk 清單中連續的一段。
  - 兩種讀取順序：
    - **order 0（decode 順序）**：expert 一個接一個，每個 op 讀連續的 16～32 KB。現行排列本來就是每個 expert 連續的 [N][K] 區塊，所以「同一 N-tile 跨 K 連續存」的重排，在讀取上就等於這個順序，不需要另外搬權重。
    - **order 2（Triton 式）**：每個 op 讀 128 B×(chunk÷128) 列，也就是每 K-byte 列只取 128 B。
  - 每點 4 次取最小值，跑前先 flush L2。

| GEMM | 順序 | 40 SM 最佳：每 SM GB/s（% HBM） | 48 SM | 整卡 |
|--|--|--:|--:|--:|
| up | 0 decode 連續 | **86.9（75.7%）**（W4、16 KB、S2） | 77.3（80.8%） | 29.0（83.3%） |
| up | 2 Triton 式 | 83.9（73.1%） | 75.3（78.7%） | 28.3（81.4%） |
| down | 0 decode 連續 | **76.6（66.8%）** | 67.3（70.4%） | 24.9（71.6%） |
| down | 2 Triton 式 | 75.4（65.7%） | 65.4（68.4%） | 24.5（70.5%） |

- **判讀。**
  - **兩種順序只差 1～3%。【已證】** 改排列（連續大塊）不會明顯提高讀取上限。
  - 40 SM 上限：up 76%、down 67%，**都到不了 85%**。
  - 和 x3pf iss 連續讀 640 MB 時的 85% 相比，差在總量太小：up 368 MB 在 40 SM 約 250 µs，down 184 MB 約 125 µs。kernel 開頭的爬升與結尾的排空佔比變大；整卡時 down 只有 40 µs，也只到 72%。【推論】
  - 這是「單一 MoE GEMM 的大小」造成的上限，和權重排列無關。要突破，得讓讀取串流跨 kernel 不中斷，例如把 up、down、甚至多層融合成一條長串流，或用 PDL 讓下一個 kernel 的讀取提前開始。
- **依指示到此停止。** 沒有排列能過 85% 門檻，所以不寫 kernel（第 2 步）。
- **第 3 步：記憶體成本（計算）。**
  - 多存的 decode 權重＝48 層×128 expert×(1536×2048＋2048×768) B＝**29.0 GB**。
  - KV cache 每 token＝48 層×2（K、V）×4 kv head×128×2 B＝96 KB。所以 29 GB 約等於 **294,912 個 token**。
  - 目前 serving（mem-fraction 0.80）的 `max_total_num_tokens` 是 895,488，扣掉後剩約 600,576（**−33%**）。
  - 負載 (b)（輸入 512、輸出 512，max-running 128）最多同時需要 128×1,024＝131,072 token，遠低於 600 k，所以**容量不會成為限制**。負載 (a)（2048／256）需要 294,912，也還在 600 k 以內。
  - 只有在加大 max-running 或用長 context 時才會先撞到上限。

## X3（續十五）：PDL＋權重先讀能不能補回「單一 GEMM 太短」的損失（`x3pf pdl`，job 851716 hgpn；只讀）
- **方法。** 兩個只讀 kernel 串接：up 大小 368 MB，接著 down 大小 184 MB。每 SM 1 個 CTA，W 個 issuer warp，2 層 ring。
  - (i) **一般串接**。
  - (ii) **PDL**：up 一開頭就 `griddepcontrol.launch_dependents`；down 用 programmatic stream serialization 啟動，所有讀取前先 `griddepcontrol.wait`。
  - (iii) **PDL＋權重先讀**：down 先發前 S 個權重 chunk 的 TMA，再 `griddepcontrol.wait`，之後讀一小塊「activation」（0 或 4 KB），再繼續讀權重。
  - 每點 4 次取最小值，跑前先 flush L2。上限參照是 640 MB 連續讀的 85%。

| 分區 | 組態（up W／down W，chunk） | up 單獨 | down 單獨 | (i) 串接 | (ii) PDL | (iii) PDL＋權重先讀 |
|--|--|--:|--:|--:|--:|--:|
| 40 SM | 4／4，16 KB | 101.1 µs | 57.5 µs | 148.6 µs（**80.9%**） | 146.2（82.3%） | **145.0（82.9%）** |
| 40 SM | 2／2，32 KB | 101.0 | 57.3 | 148.7（80.8%） | 146.3（82.2%） | 145.4（82.7%） |
| 40 SM | 4／2，16 KB（down 的 CTA 能和 up 同 SM 並存） | 101.0 | 73.9 | 160.9（74.8%） | 179.4（67.0%） | 176.9（68.0%） |
| 48 SM | 4／4，16 KB | 94.8 | 55.7 | 139.0（86.5%） | 136.2（88.3%） | 135.0（89.1%） |
| 整卡 | 4／4，16 KB | 94.9 | 54.9 | 138.6（86.8%） | 135.0（89.0%） | 133.3（90.2%） |

- 百分比是合計 552 MB ÷ 串接時間 ÷ 4,591 GB/s。40 SM 最佳的 (iii) 是 95 GB/s/SM。
- **判讀。【已證】**
  - **(i) 一般串接本身已經有 81%**（40 SM）。續十四量的單一 GEMM 偏低（up 76%、down 67%），在兩個 kernel 接著跑時已經被同一條 stream 的連續 launch 吃掉大半：串接時間 148.6 µs，小於單獨相加的 158.6 µs。
  - **PDL 再多 1.4 個百分點，權重先讀再多 0.6 個點**，40 SM 到 82.9%，離 85% 上限只差約 2 個點。48 SM 與整卡也是同一個走向（+2.6、+3.4 個點）。
  - **反例：** 讓 down 的 CTA 能和 up 的 CTA 同 SM 並存（smem 夠小）時，PDL 反而變差（74.8%→67%）。提早放進來的 CTA 搶到 SM，down 自己又因為 issuer 少（W＝2）而慢。所以 PDL 要搭配「下一個 kernel 的每 CTA 讀取能力不比上一個差」。【推論】
- **套到真實 decode 一層 kernel 鏈的評估（不實作）。**
  - **SGLang 現況：**
    - `fused_moe_kernel` 已支援 PDL。Hopper 上 `is_arch_support_pdl()` 為真時會帶 `USE_GDC＝True`、`launch_pdl＝True`；M≤512 時再加 `GDC_EARLY＝True`，也就是 kernel 一開頭先 `gdc_wait()`，再立刻 `gdc_launch_dependents()`。
    - DeepGEMM 的 dense GEMM 有 `SGLANG_DEEPGEMM_PDL`（預設 True）。
    - sgl_kernel 的 norm 類 kernel 有 `enable_pdl`。
    - **FA3 decode（`flash_attn_with_kvcache`）沒有 PDL 參數**；v6／v3 也都沒有。
  - **所以現有的 decode 鏈大部分已經是 (ii)。** 缺的是兩點：
    - attention 這一環不放行也不等待：要在 v6 開頭加 `griddepcontrol.launch_dependents`，在讀 Q 之前加 `griddepcontrol.wait`，KV 的 TMA 可以排在 wait 之前發；launch 時加 programmatic serialization 屬性；
    - fused_moe 的 `gdc_wait()` 在 kernel 最開頭，權重沒有先讀。
  - **要改成 (iii) 的地方：**
    1. fused_moe（Triton，SGLang 原始碼）：把第一個 k 迭代的 B（權重）tile 的 descriptor load 或 `cp.async.bulk.prefetch.L2` 移到 `gdc_wait()` 之前；A（activation）與 `sorted_ids`／`expert_ids` 的讀取留在 wait 之後。
       - 注意：`expert_ids` 由上一個 kernel（moe_align）產生，**權重要讀哪一塊取決於 expert_ids**，所以 wait 前其實不知道要讀哪個 expert。
       - 只有 down GEMM 例外：它的 `expert_ids` 和 up 是同一份，在 up 開始前就已經算好。所以 (iii) 對 down 可行，對 up 要先把 moe_align 移到更早（例如 attention 之前）。
    2. v6（自寫）：加上面說的兩個 griddepcontrol，並用 `cudaLaunchKernelEx` 帶 programmatic serialization 屬性。在 CUDA graph 內也有效（graph 的 kernel node 支援 programmatic dependency）。
    3. 預估效益：用這個 microbench 換算，40 SM 一層內每個交界約省 2～3 µs，在 0.52 ms 的 decode 一層裡約 1%，和續十一 nsys 量到的交界空窗 0.7% 同量級。
  - **建議：** 效益約 1%，而且 up 的權重先讀會被 expert_ids 依賴擋住。**列為低優先，暫不實作。**

## 干擾階段 1：功耗帳（job 851697 hgpn011，2 GPU 同 job；decode-only 波次，in 256／out 1024，並行 64、128；`src/pd/power_ledger.py`）

- 臂與它們回答的問題：
  - `pdspread40go_p256_auto_kD`：decode 固定在 40 SM（`VP_PDMUX_DEC_PIN`，v6＋tuned MoE）。
  - `pdpriogo_p256_v3`：decode 用整卡（v3）。
  - 回答：decode 只用 40 SM 會不會明顯省電、留下多少功耗餘裕給 prefill。
- 方法：nvidia-smi 每 200 ms 取樣；每個波次跳過前 3 秒（prefill）與最後 1 秒。
- 卡是 H200，power limit 700 W，最高 SM 時脈 1,980 MHz。

| arm | C | power W mean | SM MHz p50 | mem util % p50 | reasons | TPOT p50 ms | decode tok/s | J/token |
|--|--:|--:|--:|--:|--|--:|--:|--:|
| pdspread40go_p256_auto_kD | 64 | 251 | 1980 | 5 | 0x0000000000000000/0x0000000000000004 | 12.97 | 4936 | 0.051 |
| pdspread40go_p256_auto_kD | 128 | 288 | 1980 | 43 | 0x0000000000000000/0x0000000000000004 | 18.20 | 7031 | 0.041 |
| pdpriogo_p256_v3 | 64 | 278 | 1980 | 0 | 0x0000000000000000/0x0000000000000004 | 8.30 | 7709 | 0.036 |
| pdpriogo_p256_v3 | 128 | 334 | 1980 | 0 | 0x0000000000000000/0x0000000000000004 | 11.36 | 11269 | 0.030 |

- decode 單獨跑時遠低於 700 W 的上限，時脈維持在 1,980 MHz。【已證】
- 40 SM 比整卡少 27～46 W（約 10～14%）。但每步慢 1.56～1.60 倍，所以每 token 焦耳反而多 37～42%（bs 64：0.051 對 0.036 J；bs 128：0.041 對 0.030 J）。【已證】
- 「decode 只用 40 SM 會明顯省電」不成立。換算下來，40 SM 的 decode 留給 prefill 的餘裕約 410～450 W，整卡 decode 約 370～420 W。
- mem util 欄是 nvidia-smi 的粗略取樣指標，不可靠，不拿來判讀。

## 干擾階段 2：拆干擾（job 851709 hgpn011，單卡；`src/pd/x3_graphpd.py`，`jobs/xint.job.sh`）

**方法。**
- kernel agent 的 x3_graphpd：一層 Qwen3-30B-A3B 的主要 kernel，GEMM 用 bf16 近似，decode bs 128 ctx 1536（FA3），prefill chunk 2048。
- 每個 phase 在自己的 green context 上 replay CUDA graph，沒有 CPU 干擾。
- 每臂 12 秒，nvidia-smi 每 100 ms 取樣。
- 干擾臂：
  - burn：只用暫存器的 MMA 迴圈，只吃功耗。
  - strm：串流讀取，只吃頻寬。
- decode 40／48／64 SM 各一組，prefill 用剩下的 SM。表內數字是每層 ms。

| decode／prefill SM | prefill 單獨 | ＋decode | ＋burn | ＋strm | decode 單獨 | ＋decode 時：總 W／SM MHz p50（min） | prefill 單獨時：W／MHz |
|--|--:|--:|--:|--:|--:|--|--|
| 40／92 | 0.831 | 1.018（×1.22） | 0.861（×1.04） | 1.258（×1.51） | 0.520（453 W） | 694 W／1,665（1,455） | 681 W／1,965 |
| 48／84 | 0.871 | 1.107（×1.27） | 0.905（×1.04） | 1.497（×1.72） | 0.450（498 W） | 695 W／1,650（1,455） | 666 W／1,980 |
| 64／68 | 0.991 | 1.331（×1.34） | 1.025（×1.03） | 2.232（×2.25） | 0.366（575 W） | 694 W／1,635（1,215） | 599 W／1,980 |

- 重跑一致：pre_again 與 both_again 的差距在 1% 以內。
- 「＋decode」時 decode 自己也從 0.520 變成 0.669 ms（40 SM，×1.29）。

**觀察。**
- **prefill 單獨跑就已經接近功耗上限【已證】**：92 SM 的 prefill 單獨 681 W，偶爾觸發 SW power cap。
  - 只要 decode 同時跑，總功耗就頂在 694～695 W，時脈從約 1,970 掉到約 1,650 MHz（−16%）。
- **拆分（推論）**：假設 prefill 時間與 SM 時脈成反比，時脈下降可以解釋：
  - 40 SM：×1.18（共 ×1.22），剩下約 ×1.03 推論是 HBM／L2。
  - 48 SM：×1.20（共 ×1.27），剩下約 ×1.06。
  - 64 SM：×1.21（共 ×1.34），剩下約 ×1.11。
  - **decode 只占 40 SM 時，prefill 變慢的主要原因是功耗封頂**；decode 拿越多 SM，頻寬那一份越大。
- **burn 與 strm 臂只能當上下界**：
  - burn 在 40 SM 只吃 223 W，遠低於 decode 的 453 W，所以只拉下 5% 時脈。它不是「與 decode 同功耗」的純功耗對照。
  - strm 的頻寬用量遠大於 decode，所以 ×1.5～2.2 是頻寬干擾的上界。
- **serving 現場佐證（0 SU，重讀既有 gpu.csv，每秒 1 次取樣）**：
  - (a) 13 req/s 時，pd_prio_go_v3、pdspread40go、mixed4096 的功耗峰值都到 695～701 W。
  - 66～87% 的取樣帶 SW power cap 旗標，時脈 p10 在 1,650～1,815 MHz。
  - **mixed4096 也一樣頂在功耗上限。**
- **對主線的意義（推論，未證）**：
  - prefill 單獨就接近 700 W，兩個 phase 並行時，總工作量能多快完成取決於總能量 ÷ 700 W。並行沒辦法讓兩者都維持單獨跑的速度，給 prefill 的功耗只能從 decode 拿。
  - 所以第 3 步的 (a) 功耗回饋（限制 decode 讓時脈不掉）應該會重現先前讓出旋鈕的同一條 TTFT 對 TBT 曲線。
  - (b) 頻寬限制只能動 40 SM 時約 3% 的那一份。
  - (c) 40／48 SM 切換：40 SM 對 prefill 已經是最好的。
  - 要把拉長倍數壓到 ≤ 1.15 並讓 TTFT 接近 mixed，看起來只能拿 decode 的速度去換。
- 依「結果不符預期就停」：先回報，沒有做第 3 步。

## 干擾階段 3(a)：功耗回饋一臂（job 851778 hgpn003，3 GPU 同 job；(a) 13 req/s 1000 個 request；`src/pyhook20`）

**做法。**
- `VP_PF_PWR_W=650`：一條 thread 每 10 ms 讀 NVML 的瞬時功耗（`NVML_FI_DEV_POWER_INSTANT`）。
- 當 PD prefill 在途、且最近一次讀數 ≥ 650 W 時，decode 讓出一步。用的是 pyhook17 的讓出機制，最多隔一步讓一次。
- 目標：把功耗留給 prefill，讓時脈不掉。
- 回答：功耗回饋能不能讓時脈不掉；它在「decode 讓出」的 TTFT 對 TBT 曲線上落在哪裡。

| 臂 | TTFT p50／p90 | TPOT p50 | P99 TBT | TTFT／mixed | P99 TBT／mixed | 忙碌時 SM MHz p10／p50（gpu.csv） | J/req |
|--|--:|--:|--:|--:|--:|--|--:|
| mixed4096_v3 | 74／120 | 15.96 | 53.5 | 1.00 | 1.00 | — | 44.0 |
| pd_prio_go_v3 | 159／325 | 14.55 | 27.3 | 2.14 | 0.51 | 1,680／1,875 | 45.4 |
| pd_prio_go_v3＋功耗回饋 650 W | 161／322 | 14.66 | 27.6 | 2.17 | 0.52 | 1,680／1,860 | 45.8 |

**觀察。**
- **回饋幾乎沒有觸發【已證】**：整趟只讓出 12 步，而且全在前 200 次 prefill 內，之後不再增加。
  - 時脈與原版相同（p10 1,680 MHz），結果點與 pd_prio_go_v3 重合，等於沒加。
  - 這一臂沒有測到「功耗回饋」本身。
- **原因未查明（推論）**，候選有兩個：
  - NVML 瞬時功耗的更新有延遲。(a) 的 prefill 只有 50～90 ms，讀到 ≥ 650 W 時 prefill 往往已經結束。
  - 讀值在執行中變成無效（程式沒檢查 `nvmlReturn`）。
  - 登入節點上連續 3000 次讀取都正常，但那是閒置卡，不能排除。
- **預期（推論）**：即使回饋正常觸發，它也只是「decode 讓出」的另一種觸發條件。依能量模型（`pd/ENERGY_MODEL.md`），兩個 phase 共用 700 W，總焦耳不變，所以應該落在既有的讓出曲線上。
- 依指示，兩件做完就停，沒有重跑。

## 收斂報告前的三個缺口（job 851817 hgpn004，4 GPU 同 job；0 SU 分析＋1 個 job 約 81 SU）

### 缺口 1：serving 裡 prefill 被拉長是不是功耗（時脈）？（`src/pd/clock_regress.py`）

**方法。**
- 同一趟 run 裡，用 VP_PFLOG 算每個 prefill 的 ms/1k token。
- 對上同一趟 gpu.csv 在這個 prefill 的 GPU 執行區間內取到的 SM 時脈。
- 只取單一 request、1.5k～2.7k token 的 prefill，固定 token 數；依 decode bs 分區間。
- 基準是同一趟裡 solo 的 prefill。
- 主要資料：851817 的 pd_prio_go_v3，(a) 9～22 req/s，200 ms 取樣，5,747 個 prefill，其中 2,249 個區間內有時脈取樣。
- 時鐘對齊：PFLOG 用 monotonic、gpu.csv 用 wall time。用 solo 結束時間粗對齊。
  - 把偏移改 ±3 秒，結果幾乎不變（下表的數字差異 < 0.02×），因為時脈在 serving 中很少大幅下降。

pd_prio_go_v3（共用 SM）：

| decode bs | n | ms/1k p50 | SM MHz p50 | observed stretch | clock-predicted | unexplained (obs/pred) |
|--|--:|--:|--:|--:|--:|--:|
| 1-23 | 224 | 23.71 | 1965 | x1.66 | x1.01 | x1.65 |
| 24-39 | 410 | 23.64 | 1950 | x1.65 | x1.02 | x1.63 |
| 40-55 | 218 | 25.70 | 1905 | x1.80 | x1.04 | x1.73 |
| 56-299 | 122 | 28.66 | 1845 | x2.00 | x1.07 | x1.87 |
per-batch fit on load one-request prefills (n=974): ms/1k = 15.64 + 16.99 x (1000/MHz), r = 0.28; pure 1/clock scaling from the solo reference would be 0 + 28.31 x (1000/MHz)

**pdspread40go_auto**：只有 851135 的舊資料（1 秒取樣，300 個 request）。用最近取樣（±0.5 s）的版本：
- decode bs 1～23 → 拉長 ×1.23（時脈預測 ×1.00）
- 24～39 → ×1.29（×1.02）
- 40～55 → ×1.30（×1.00）
- 56 以上 → ×1.32（×1.00）
- 樣本少，只當旁證。

**結論【已證】**：在 serving 裡，prefill 的拉長和 1/時脈不成正比。
- pd_prio_go：拉長 ×1.65～2.0，時脈只解釋 ×1.01～1.07。
  - 剩下的 ×1.63～1.87 隨 decode bs 增大。逐筆擬合 ms/1k＝15.6＋17.0 ×（1000/MHz），r＝0.28；若是純時脈效應，應為 0＋28.3 ×（1000/MHz）。
  - 所以大部分是 decode 佔用 SM 與記憶體頻寬，不是功耗。
- pdspread40：×1.26 幾乎全部不是時脈能解釋的，推論是 HBM／L2。

**修正**：「干擾階段 2」裡「功耗封頂是主因」的推論，只對 microbench 成立。那裡 decode 是連續、不間斷的 bf16 GEMM，功耗 453 W，總功耗被壓在 695 W、時脈掉到 1,665 MHz。
- serving 的 decode 功耗較低（251～334 W），prefill 也是 50～90 ms 的短爆發。200 ms 取樣下，忙碌時的時脈 p50 是 1,860～1,965 MHz。
- 那一節的結論改為：microbench 下功耗是主因；serving 下不是。

### 缺口 2：飽和容量是否真的相同（明顯超過交叉點的過載 rate，1000 個 request）

| 負載／rate | 臂 | 完成 req/s | output tok/s | 相對 mixed | 平均功耗 | J/req |
|--|--|--:|--:|--:|--:|--:|
| (a) 22 | mixed4096_v3 | 18.90 | 4,839 | — | 580 W | 30.7 |
| (a) 22 | pd_prio_g_v3 | 18.76 | 4,803 | −0.7% | 583 W | 31.1 |
| (a) 22 | pd_prio_go_v3 | 18.29 | 4,683 | −3.2% | 591 W | 32.3 |
| (b) 32 | mixed4096_v3 | 23.53 | 12,047 | — | 558 W | 23.7 |
| (b) 32 | pd_prio_go_v3 | 23.65 | 12,111 | +0.5% | 568 W | 24.0 |

- 過載下的完成率：pd_prio_go 在 (a) 比 mixed 低 3.2%，在 (b) 持平。
- ENERGY_MODEL 裡「容量相同」改寫為：(a) 相差 ≤ 3%，(b) 相同。

### 缺口 3：(a) 的不一致（同 job 同節點，9～17 req/s，每點 1000 個 request）

| 臂 | tight 90% goodput | tight 99% | good tok/s（tight 90%） | 相對 mixed（goodput／good tok/s） |
|--|--:|--:|--:|--|
| mixed4096_v3 | 17.16 | 14.16 | 3,545 | — |
| pd_prio_g_v3 | 14.17 | 9.67 | 3,027 | −17.4%／−14.6% |
| pd_prio_go_v3 | 14.00 | 9.50 | 2,976 | −18.4%／−16.1% |

- 在同一個節點上，g_v3 和 go_v3 幾乎相同（差 1.2%）。
- round J 的 13.74 和 round K 的「<13」，差在節點與網格。round K 的網格從 13 起，而 hgpn013 上 13 req/s 只有 86.8% 達標。不是 overlap 造成的退步。
- overlap 讓 TPOT 變低（例如 13 req/s 時 13.5 對 16.0 ms），但 TTFT 變高（145 對 123 ms）。兩者在 goodput 上抵消。

## 干擾機制的直接量測（job 852001 hgpn008，單卡；(a) 13 req/s；`jobs/jsrv12.job.sh`、`src/pd/nsys_mech.py`、`src/pd/kernel_cmp.py`、`src/pd/prefill_gaps.py`）

**方法與選擇理由。**
- 沒有用 ncu。ncu 會把 kernel 序列化（replay），量不到並行時的干擾。
- 改用 nsys：
  - **CUPTI kernel activity**：不序列化，每個 kernel 都有實際的起訖時間與 stream。CUDA graph 內的 kernel 用 `--cuda-graph-trace=node` 展開。
  - **PM sampling**：`--gpu-metrics-set=gh100-ct`，10 kHz，全卡指標，包括 L2 hit rate、DRAM 頻寬、SMs Active、Tensor pipe、warp 佔用。
- server 掛在 `nsys launch` 下；每個階段開始 15 秒後取 8 秒的視窗：
  - solo：prefill 單獨跑。
  - r13：並行。
  - c48e：decode 單獨跑，in 256／out 1024，並行 48，對應 r13 的 decode bs 中位數 47。
- 限制：
  - 拿不到每個 CTA 的 %smid。要拿到得改 Triton／CUTLASS kernel 原始碼，這次沒做。所以「分到幾個 SM」只能從全卡指標間接判斷。
  - nsys 的 GPU metrics 匯入有 ChronologicalOrderError（非致命），PM 取樣與 kernel 時間對齊的精度有限。
  - nsys 本身有額外負擔：r13 的 TTFT p50 164 ms（不掛 nsys 時約 145～160 ms）。
  - pdspread40go 的 solo 視窗沒有抓到完整的 prefill forward，所以它的基準改用 r13 視窗裡「完全沒有和 decode 重疊」的 prefill kernel，每種只有 3 個樣本。

**(i) pd_prio_go（共用 SM）：同一個 prefill kernel，solo 對 r13，依它和 decode kernel 的重疊比例分組（中位數 µs）**

| prefill kernel（grid） | solo | r13，重疊 0% | r13，重疊 ≥ 90% | ≥90% ÷ solo |
|--|--:|--:|--:|--:|
| fused_moe（4980，MoE 第一個 GEMM） | 186.2 | 181.9 | 279.1 | ×1.50 |
| fused_moe（6640，MoE 第二個 GEMM） | 106.7 | 103.2 | 189.8 | ×1.78 |
| act_and_mul（9960） | 27.3 | 27.5 | 41.0 | ×1.50 |
| fused_qknorm（2112） | 11.2 | 11.3 | 28.6 | ×2.54 |

- **在負載下，只要沒有和 decode 重疊，prefill kernel 就和 solo 一樣快**（181.9 對 186.2、103.2 對 106.7）。【已證】
  - 所以拉長不是時脈或任何持續性的狀態（功耗、溫度），而是「和 decode kernel 同時在 GPU 上」造成的。這和缺口 1 的時脈迴歸一致。
- 一次 prefill forward：solo 的 span 32.6 ms、kernel 忙碌 29.3 ms；r13 是 52.3／44.6 ms。【已證】
  - kernel 忙碌時間 ×1.52，kernel 之間的空檔從 7.6% 增加到 14.3%。
  - 空檔推論來自 breakable prefill graph 斷點處的 CPU 送出，和 decode 迴圈搶 GIL。
- **全卡 PM 取樣**（r13 視窗，「prefill＋decode 同時」對「只有 prefill」）：

| | prefill＋decode | 只有 prefill |
|--|--:|--:|
| SMs Active | 95.4% | 93.5% |
| SM Warps Active | 39.2% | 36.5% |
| Tensor pipe | 24.2% | 30.8% |
| L2 hit rate | 24.9% | 29.0% |
| DRAM 頻寬（L2→device） | 66.3% | 60.9% |

- **推論（未證）**：
  - SM 並沒有閒下來（SMs Active 都在 93～95%），所以不是 SM 被讓出來空著。
  - 高優先權的 decode CTA 插進 prefill 的 wave 之間，和 prefill CTA 在同一批 SM 上分享 issue slot、L1 與 L2。L2 hit 降 4 個百分點，DRAM 多 5 個百分點。
  - 結果是每個 prefill kernel 變慢，Tensor pipe 從 30.8% 掉到 24.2%（−21%）。
  - 沒有 %smid，無法精確拆成「分到的 SM 變少」和「同一個 SM 上每個 CTA 變慢」；從 SMs Active 不變來看，比較像後者，也就是同一批 SM 被兩邊共用。
- decode kernel 和 prefill 重疊時也變慢 ×1.1～1.9：v3 attention ×1.62、fp8 GEMM ×1.57。【已證】

**(ii) pdspread40go（prefill 固定 92 SM）**

| prefill kernel（grid） | r13，重疊 0%（n＝3） | r13，重疊 ≥ 90% | 比 | 參考：pd_prio solo（132 SM） |
|--|--:|--:|--:|--:|
| fused_moe（4980） | 256.4 | 279.3 | ×1.09 | 186.2 |
| fused_moe（6640） | 146.2 | 156.9 | ×1.07 | 106.7 |
| act_and_mul（9960） | 29.4 | 36.4 | ×1.24 | 27.3 |
| fused_qknorm（2112） | 15.2 | 22.7 | ×1.49 | 11.2 |

- **MoE GEMM 在 92 SM 上和 decode 並行，只多 7～9%**。主要的慢在「只有 92 SM」本身：256.4 ÷ 186.2＝×1.38，接近 132／92＝×1.43。【已證，樣本少】
- PM 取樣（prefill＋decode 對只有 prefill）：L2 hit 25.0% 對 24.8%、DRAM 65.7% 對 65.1%、L1 stall 11.8% 對 12.5%。**L2 hit 沒有下降**；但「只有 prefill」只有 980 個取樣。【已證，樣本少】
- **推論**：pdspread40 下 prefill 的拉長，MoE GEMM 這部分不是 L2 hit 下降，量級也小（×1.07～1.09）。比較大的是頻寬型的小 kernel（qknorm、act_and_mul，×1.24～1.49）。這和「每個 load 的延遲變長」的方向一致，但沒有直接量到延遲。
- **反方向的干擾比較大【已證】**：decode 在 40 SM 上和 prefill 重疊時，fp8 GEMM ×2.82、MoE ×1.84、FA3 ×2.01、v6 attention ×1.33。

**兩個問題的回答。**
- **(i)** pd_prio 下 prefill 被拉長，是因為和 decode kernel 同時在同一批 SM 上。【已證】
  - 不重疊時就是 solo 速度。
  - SMs Active 不變，Tensor pipe 降 21%，比較像「同樣的 SM 但被兩邊共用、每個 kernel 變慢」。這一點是推論，沒有 %smid 不能完全排除「分到的 SM 變少」。
- **(ii)** pdspread40 下 prefill 的 MoE GEMM 只慢 7～9%，L2 hit 沒有下降。主要代價是 92 SM 本身（×1.38）。並行干擾集中在頻寬型小 kernel 和 decode 那一側。

### 錯誤更正：pyhook17～21 的「prefill 在途」判斷（2026-11-24 晚發現）

- **錯誤**：decode 讓出、暫停、功耗回饋這幾個旋鈕都用 worker 的 `done` 旗標判斷「prefill 在途」，但這個旗標在 worker 送出 prefill（CPU 端）後就立即設上，不是 GPU 跑完才設。
  - 只有開 `VP_PFLOG` 時，worker 會先 sync 自己的 event，`done` 才剛好等於 GPU 完成。
- **影響**：
  - **有效**：「decode 讓出」取捨曲線（851325、851425）兩個 job 都開了 PFLOG，數字有效。
  - **作廢**：
    - 功耗回饋一臂（851778）沒開 PFLOG，只讓出 12 步。這是本錯誤造成的，不是 NVML 延遲；先前寫的兩個候選原因作廢，那一臂沒有測到機制。
    - Pareto 的 PD 側（852074）k＝4／2／1 與「完全暫停」也沒開 PFLOG：k＝1 只讓出 18 步，暫停雖然讓出 548 次，但每次都只發生在 CPU 送出期間。這幾臂作廢，k＝∞ 不受影響（不讓出）。
- **修正**：pyhook22 改用「`done` 已設且 prefill stream 的 event 已完成」判斷。讓出的那一步改成輪詢 GPU event，最多等一個 decode 步。PD 側在同一台節點重跑（852263）。

## CPU 端（GIL）(i)：誰持有、誰在等（job 852831 hgpn？，單卡；pd_prio_go_v3，(a)；`src/pd/gil_split.py`）

**方法。**
- `py-spy record` 掛在 scheduler process 上，每秒取樣 200 次，各 12 秒，分 solo 與 13 req/s 兩個階段。
  - A：`--threads --idle --native`，每條 thread 都記，含 native frame。
  - B：`--threads --gil`，只記當下持有 GIL 的 thread。
- 依 Python frame 把 thread 分成 prefill worker（解耦迴圈的 `worker`）、decode 迴圈、其他。
- 等 GIL 的判斷：native stack 是 `gil_scoped_release::~gil_scoped_release`、或 C 函式在釋放後重新取得 GIL 時的 `pthread_cond_timedwait → futex`。CPython 3.11 的 `take_gil` 被 inline，看不到符號，所以用這個路徑判斷。

| | solo | 13 req/s |
|--|--:|--:|
| prefill worker 持有 GIL（占牆鐘時間） | 0.3% | 8.2% |
| decode 迴圈持有 GIL（占牆鐘時間） | 27.7% | 10.9% |
| prefill worker 存活時間裡在 futex 等待（大多是重新取得 GIL） | 3/29 個樣本 | **381/801＝47.6%** |
| decode 迴圈在 futex 等待 | 1.2%（多半是 `threading.Event.wait`） | **15.0%**（多半是 event record、kernel launch、tensor 建立之後重新取得 GIL） |

**觀察。【已證】**
- 13 req/s 時，prefill worker 存活期間有將近一半的時間在等 GIL；decode 迴圈也有 15% 的時間在等。solo 時兩者幾乎都不等。
- worker 持有 GIL 時，在做 eager 的 kernel 送出：`deep_gemm.fp8_fp4_gemm_nt`、`per_token_group_quant`、triton `jit.run`、FA3 `forward_extend`。
- **推論**：有兩種 CPU 工作。
  - breakable prefill graph 每層都要回到 Python 送 attention，48 層就 48 次。
  - 有一部分 prefill 完全沒走 graph：整趟統計 graph 83 次、eager 17 次。0.5.19 的 `can_replay_locally` 在 token 數補齊到 bucket 後超過 1.25 倍時，就改走 eager；我們的 bucket 在 8192 以上只有 10240、12288、16384，間距太大。
  - 這兩段都要搶 GIL，和 decode 迴圈互相等待，造成 prefill kernel 之間的空檔，也讓 decode 迴圈慢下來。

**(ii) 先試便宜的修法（job 852887，同 job 同節點）。**
- `_kE`：prefill graph bucket 加密（128～1024 每 128、到 4096 每 256、到 16384 每 512，共 44 個），讓每個 prefill 都走 graph。
- `_kG500`：`sys.setswitchinterval(0.0005)`，把 GIL 交接間隔從 5 ms 縮短到 0.5 ms。
- 兩者合用。
- 對照：pd_prio_go_v3 與 mixed4096_v3。

**(ii)／(iii) 便宜修法的結果（852887 作廢，852950 重跑，同 job 同節點 hgpn024，(a) 13 req/s）**
- 852887 的延遲不可用。py-spy 預設每次取樣都會暫停整個 process：
  - 852831（只掛 py-spy）的 r13 TTFT p50 是 236 ms，不掛時約 150～160 ms；solo 的 P99 ITL 也從 3.8 ms 變成 15 ms。
  - 852887 各臂受影響程度不一（例如兩種修法合用那臂 TTFT 5.8 s）。
  - 已改成 `--nonblocking`。852831 的 GIL 等待比例是在被暫停的情況下量的，只能看相對大小。
- 852950（不掛 py-spy，開 PFLOG）：

| 臂 | TTFT p50／p90 | TPOT p50 | P99 TBT | 單一 request prefill ms/1k | 排隊 平均 | 相對 mixed（TTFT p50） |
|--|--:|--:|--:|--:|--:|--:|
| mixed4096_v3 | 75／121 | 16.31 | 54.4 | — | — | 1.00 |
| pd_prio_go_v3 | 159／320 | 14.70 | 26.0 | 25.06 | 44.8 | 2.12 |
| ＋bucket 加密（`_kE`） | **148**／277 | 14.19 | 25.8 | 25.04 | 37.8 | 1.96 |
| ＋GIL 交接 0.5 ms（`_kG500`） | 158／316 | 14.39 | 27.3 | 24.99 | 42.0 | 2.10 |
| 兩者 | 152／283 | 14.12 | 26.8 | 25.09 | 38.9 | 2.03 |

- **觀察【已證】**：
  - bucket 加密讓 eager prefill 從約 18% 降到 6%，平均排隊少 7 ms，TTFT p50 −7%（159 → 148）。
  - GIL 交接間隔沒有效果。
  - 每個 prefill 的 GPU 跨度（ms/1k）都沒有變（約 25），也就是並行時 prefill kernel 之間的空檔沒有回到 solo 的水準。
- **推論**：
  - nsys 量到空檔只占 prefill span 的 7.6%（solo）到 14.3%（並行），而 kernel 本身被拉長 ×1.5（和 decode 重疊）才是大頭。
  - 即使把 prefill 搬到獨立 process（semi-PD 式）完全消除 GIL 等待，上限也只是那 7 個百分點的空檔；kernel 重疊造成的拉長不會變。
  - 所以不建議投入大改。`_kE`（bucket 加密）值得保留，成本只有多錄幾個 graph。

## pd_dyn：每顆 SM 同一時間只屬於一個 phase，分配隨負載變（`src/pyhook24`，layout `dyn`）

**實作（v1）。**
- stream group：
  - 0：整卡 prefill。
  - 1～4：decode 用 24、40、64、88 SM，prefill 用剩下的 108、92、68、44 SM，巢狀，decode 用的是前 d/8 個 8-SM 組。
  - 5：整卡 decode。
  - 92 SM 不是 8 的倍數，改用 88。
- 每組各自 capture：decode graph 由 pdmux 在每組的 decode stream 上錄；prefill graph 由 pyhook24 在每組的 prefill stream 上各錄一份，各用獨立 pool，共 5 份。
  - 記憶體夠用，沒有減少組數。server 啟動多 1～3 分鐘。
- decode attention 依分區自動選：≤ 64 SM 用 v6，其他用 v3。
- **選擇規則（v1 的簡化）**：
  - 每次送出 PD prefill 時選一次 d，整個 prefill 期間不變：取讓查表的 decode 步時間 ≤ 目標的最小 d。
  - 表是實測的（852903，decode 固定在各分區，bs 16／32／64／128；`results/a0/a0dt_852903_g0/dyn_table.json`）。
  - prefill 合併後，decode 回到整卡；沒有 decode 時，prefill 用整卡。
  - 和指示的差別：指示要「每個 decode 步選 d、prefill 在層與層之間換分區」，v1 是每個 prefill 換一次。
- **互斥保證**：
  - 各組的 decode 與 prefill SM 集合互斥、合起來剛好 132。SM 探針印出的清單已檢查：重疊 0，聯集 132。【已證】
  - 換組時，新的 prefill stream 先等舊的 decode stream 跑完，新的 decode stream 也等舊的 decode stream，所以不同分區的 kernel 不會在同一顆 SM 上重疊。
  - 這部分是靠 stream 等待的建構來保證，沒有用 %smid 直接驗證。
  - 每次換手等待的 GPU 時間用 timed event 記錄。

**smoke（852957，同 job 同節點 hgpn016；(a) 13 req/s，1000 個 request）**

| 臂 | TTFT p50／p90 | TPOT p50 | P99 TBT | d 分布（每個 prefill 用的 decode SM 數） | 換手等待 p50／p90 |
|--|--:|--:|--:|--|--|
| pd_prio_go_v3（參照） | **160**／323 | 14.58 | **26.1** | — | — |
| pd_dyn，目標 16.2 ms（0.6×TPOT 門檻） | 187／361 | 17.37 | 30.0 | 0:69、24:100、40:431 | 8.6／10.4 ms |
| pd_dyn，目標 10.8 ms（0.4×） | 284／615 | 12.84 | 22.2 | 0:69、40:92、64:239 | 7.8／8.8 ms |
| pd_dyn，目標 21.7 ms（0.8×） | 195／350 | 21.77 | 38.0 | 0:69、24:375、40:156 | 10.0／11.3 ms |

- 輸出與 pd_prio_go_v3 相比：solo 64/64 相同；warm 56～57/64、13 req/s 879～883/1000 相同。差異來自 decode 在 v6 與 v3 之間切換，和先前 spread40 auto 的情形一致。
- 群組切換：每個 prefill 2 次（進、出）。
- **結果不符預期，停下【已證】**：
  - 三個目標都不比 pd_prio_go 好。目標 0.6 時，TTFT +17%、P99 TBT +15%、TPOT +19%。
  - 目標 0.4 的 TPOT 與 TBT 較低，但 TTFT 是 1.8 倍。
- **推論（未證）**：
  - 每次換手，prefill 平均要等 8～10 ms，也就是舊分區上整卡 decode 那一步跑完，直接加在每個 prefill 前面。
  - prefill 只拿到 92～108 SM，solo 時就比整卡慢 26% 以上（干擾階段的 ×1.38）。
  - decode 被擠到 24～40 SM，步時間變長，追不上目標。
  - 要改善需要指示裡的「prefill 層邊界換分區」與「decode 每步換 d」，讓換手不必等一整個 decode 步。這需要 layer-wise 的 prefill graph，改動大，先回報。
- 沒有跑 (a)(b)(c) 全網格。

## pd_dyn 的上限 microbench（job 853058 hgpn008，單卡，約 2 SU；`src/pd/x3_graphpd2.py`、`src/pd/x3_phase2.py`、`jobs/xub.job.sh`）

**方法。**
- 沿用 graph harness：一層 Qwen3-30B-A3B 的主要 kernel，GEMM 用 bf16 近似；decode 用 FA3、tuned MoE，prefill 2048 token。
- 每個 phase 在自己的 stream 上 capture CUDA graph 並 replay，沒有 CPU 干擾，換手成本為 0。
- decode bs 32／48／64，ctx 2176（(a) 的輸入 2048 加上輸出一半）。
- 三種配置：
  - (A) 獨佔分區：decode 24 SM＋prefill 108 SM，或 40＋92，同時跑。
  - (B) pd_prio 式：兩邊都用 132 SM，decode 在高優先權 stream、prefill 在低優先權 stream，同時跑。
  - (C) 各自單獨用整卡。
- 每臂 10 秒，nvidia-smi 每 100 ms 取樣。數字是每層 ms。

| bs | (C) decode 單獨 | (C) prefill 單獨 | (B) decode／prefill | (A24) decode／prefill | (A40) decode／prefill | 並行時 SM MHz p50（B／A24／A40） |
|--|--:|--:|--|--|--|--|
| 32 | 0.172 | 0.632 | 0.348／1.045 | 0.522／0.884 | 0.352／1.019 | 1,740／1,732／1,688 |
| 48 | 0.213 | 0.632 | 0.486／0.973 | 0.637／0.890 | 0.423／1.038 | 1,702／1,710／1,650 |
| 64 | 0.233 | 0.632 | 0.417／1.195 | 0.743／0.889 | 0.498／1.036 | 1,718／1,695／1,635 |

- A24 重跑一次，差距在 0.3% 以內。(B) bs 64 的 decode（0.417）比 bs 48（0.486）還快，這是優先權共用的排程雜訊，判讀時要保守。
- 並行時三種配置的總功耗都在 694～695 W，時脈都在 1,650～1,740 MHz，撞上限的程度相同。

**相同 decode 步時間下比 prefill（推估）。**
- 換算方法：對 (A) 在 d＝24 與 d＝40 之間，對 decode 步時間與 prefill 時間做線性內插，找出 decode 步時間等於 (B) 的那個 d，讀它的 prefill 時間。bs 64 時 (B) 的 decode 比 A40 還快，所以外插到 d≈45。

| bs | (B) decode 每層 | (A) 對應的 d | (A) prefill 每層 | (B) prefill 每層 | (A) 比 (B) 的 prefill 快 |
|--|--:|--:|--:|--:|--:|
| 32 | 0.348 | ≈ 40 | 1.019 | 1.045 | +2.5% |
| 48 | 0.486 | ≈ 35 | 0.994 | 0.973 | −2.1% |
| 64 | 0.417 | ≈ 45（外插） | ≈ 1.085 | 1.195 | ≈ +9% |

- 換算到 (a) 13 req/s（decode bs p50 約 47）的 prefill 執行時間：每 2048 token 的 prefill 約 48 層 × 每層時間。
  - (B) 約 46.7 ms，(A) 約 47.7 ms，兩者在 ±2% 以內。
  - TPOT 在兩種配置下相同（換算前提就是讓 decode 步時間相同）。
  - harness 的絕對值和 serving 不同（bf16 GEMM、無 CPU 端），只看比值。

**結論（推估）**：
- 換手成本為 0 時，獨佔分區（pd_dyn 的上限）在相同 decode 步時間下，prefill 只比 pd_prio 式共用快 −2%～+9%，沒有達到「快 ≥ 15%」的門檻。
- 原因是兩種配置都被 700 W 功耗上限壓在同樣的時脈（約 1,700 MHz）。獨佔分區雖然免去 SM 共用，但 prefill 的 SM 少了 18～32%，兩者大致抵消。
- 依此判準，不做 pd_dyn v2。

## Speculative decoding 第一階段：可行性（讀碼＋單卡 smoke，job 853742 hgpn？）

**1. SGLang 0.5.19 支援矩陣**（路徑相對於 `site-packages/sglang/srt/`）

| 演算法 | `--enable-mixed-chunk` | overlap schedule | pdmux |
|--|--|--|--|
| EAGLE／EAGLE3 | **可以並用**。讀碼確認：`speculative/spec_info.py:132-143` 的 `supports_mixed_chunk` 包含 EAGLE、EAGLE3、DFLASH、DSPARK；`arg_groups/speculative_hook.py:675-683` 只對不支援的演算法關掉 mixed-chunk | 可以，預設就是 overlap 的 spec v2。讀碼確認：`speculative_hook.py:660-665`，只有關掉 overlap 時才改用同步 v2 | 沒有明確擋，但推論不能用。讀碼：`speculative/eagle_draft_cuda_graph_runner.py:141` 把 draft graph 的 `enable_pdmux` 寫死 False；`speculative/adaptive_spec_params.py:84-87` 直接拒絕 pdmux；pdmux 的 split prefill（`multiplex/multiplexing_mixin.py`）沒有 draft-extend。未實測 |
| NGRAM | **不能**。讀碼確認：`speculative_hook.py:839-843` 強制 `enable_mixed_chunk=False`；`spec_info.py:135` 註明 ngram 的 overlap relay 會跳過 mixed batch 需要的 `output_tokens_buf`。實測：mixed4096 開 ngram 時 log 印出「mixed chunked prefill are disabled」 | 可以。讀碼：`speculative_hook.py:827` 只在 CPU 上關 overlap。實測：mixed4096＋ngram 在 overlap 開啟下正常跑完 | 我們的解耦迴圈實測失敗：`speculative/ngram_worker.py:271` `_prepare_draft_tokens` 出現 `AttributeError: 'NoneType' object has no attribute 'accept_tokens'`。推論：prefill 走 `tp_worker.forward_batch_split_prefill`，繞過了 ngram worker 對新 request 的初始化 |
| STANDALONE | 不能，不在 `supports_mixed_chunk` 清單內（讀碼確認，同上） | 可以，屬於 eagle 系（讀碼確認） | 同 EAGLE，推論不能用；未實測 |

- coordinator 的推測「colocate 不能同時開 mixed-chunk 和 spec」：
  - 對 ngram 與 standalone 成立。
  - 對 EAGLE／EAGLE3 不成立，它們在 colocate 下可以和 mixed-chunk 並用。
  - 所以「同卡 PD 能 prefill 走 graph、decode 走 spec」的結構性優勢，只在 ngram／standalone 上存在。EAGLE3 時 colocate 也能兩者並用。

**2. drafter 盤點（沒有下載任何東西）**
- `/work/$USER/models`：只有 Qwen3-30B-A3B-Instruct-2507-FP8 與 Qwen3-8B-FP8。
- HF cache `~/hfh/hub`：只有一個空的 Qwen3-4B 目錄（4 KB）。
- `~/rel0523-models/eagle3-lmsys-7f8040f`：EAGLE3 drafter，但 config 的 hidden_size 4096、aux layer ids [1, 46, 90]，是給 94 層、hidden 4096 的目標模型（推論是 Qwen3-235B-A22B 系），**不適用於 Qwen3-30B-A3B**（hidden 2048、48 層）。
- Qwen3-8B-FP8 可以當 STANDALONE drafter（同 tokenizer），但它是 dense 8B，每 token 的計算量比目標模型的 3B 啟動參數還大，沒有意義。
- 結論：沒有可用的 30B-A3B drafter，第一階段只能用 ngram。

**3. SCOREBOARD v2 草案**：`pd/SCOREBOARD_v2_draft.md`
- 本地技術散文（943 段、約 64 萬 token）組成真實文本 prompt，保留 (a)(b)(c) 的長度，輸出固定長度。
- 檔案在 nano4 `/work/$USER/vp/x3/x3_text_{a,b,c}.json`。

**4. smoke（真實文本 (a)；ngram，draft 8 token，bfs breadth 1；page 256 的 FA3 不能用 topk > 1）**

| 臂 | solo TPOT p50 | 8 req/s TPOT p50 | 8 req/s TTFT p50 | 8 req/s P99 TBT | 接受長度（decode log） | 與不開 spec 的 greedy 輸出相同 |
|--|--:|--:|--:|--:|--|--|
| mixed4096_v3（不開 spec） | 3.62 | 10.67 | 53 | 32.5 | — | — |
| mixed4096＋ngram（mixed-chunk 被強制關掉，等於 chunk4096＋ngram） | **1.94** | **5.10** | 52 | 42.8 | bs 1：平均 2.91；bs ≥ 8：平均 2.74 | solo 54/64、warm 14/64、8 req/s 39/300 |
| pd_prio_go_v3＋bucket 加密（不開 spec） | 3.58 | 10.29 | 84 | 17.3 | — | — |
| pd_prio_go_v3＋ngram | 起不來（見上表 pdmux 欄） | — | — | — | — | — |

- **ngram 在真實文本上效果很大【已證】**：solo TPOT −46%，8 req/s 時 TPOT −52%。
  - warm（一次湧入 64 個 request）時 TPOT 41 ms、P99 ITL 553 ms，明顯變差，原因未查。
- **輸出不完全一致【已證】**：8 req/s 時只有 13% 逐字相同，分岔點中位數在第 44 個字元。
  - 例子：兩邊在同一句後走向不同但通順的續寫。
  - 推論：verify 一次算 9 個 token，GEMM 形狀、批次組成都不同，FP8 MoE 的數值順序跟著變，greedy 在接近平手的位置分岔。不是錯誤，但「輸出一致」這個判準要改成「品質相當」，或改用 accuracy 評估。

**第二階段建議**（尚未執行）
1. **修 pd_prio_go＋ngram**：讓解耦迴圈的 prefill 完成後補上 ngram worker 對新 request 的初始化（`accept_tokens` 等）。單卡 smoke 約 7 SU。
2. **同 job 同節點比較**，真實文本 (a)(b)(c)，兩段式網格：
   - 臂：mixed4096（不開 spec）、chunk4096＋ngram（colocate 能開的最強 spec）、pd_prio_go（不開 spec）、pd_prio_go＋ngram。
   - 每個 job ≤ 30 分鐘、4 卡；第一段 1 個 job，第二段 3 個 job（每個負載一個）。合計約 300～350 SU。
3. ngram draft 長度掃描（4／8／12）：只在第 2 步勝出的組合上做，約 70 SU。
4. EAGLE3：需要 30B-A3B 的 drafter，目前沒有，也不能下載，所以先不做。

## Speculative decoding 第二階段 step 1～2（job 853910 hgpn？，3 GPU 同 job；真實文本 (a)；`src/pyhook25`）

**step 1：pd_prio_go＋ngram 的修補。**
- 做法：PD 的 split prefill 繞過 NGRAMWorker，所以在 `forward_batch_split_prefill` 裡照 NGRAMWorker 處理 extend batch 的方式補上 next_draft_input：
  - `accept_tokens[:, 0]` 填 prefill 取樣出的 token，`accept_lens` 填 1，`new_seq_lens` 照抄。
  - `future_indices` 填 `req_pool_indices`，並設成 batch 的 spec_info。
- 結果：能跑完，沒有 Traceback；但**輸出有錯，判定失敗，停下【已證】**。

| 臂（同一張卡依序跑） | solo TPOT | 8 req/s TPOT | 8 req/s TTFT p50 | 8 req/s P99 TBT | 接受長度 bs 1／bs 4～40 |
|--|--:|--:|--:|--:|--|
| pd_prio_go_v3＋bucket 加密 | 3.62 | 10.41 | 86 | 17.9 | — |
| ＋ngram（修補後） | 4.60 | 6.68 | 97 | 28.0 | 1.39／2.08 |
| 參照：mixed4096＋ngram（另一張卡） | 1.94～1.95 | 4.72～5.10 | 54 | 42～43 | 2.93～3.00／2.84～3.02 |

- 與不開 spec 的 PD 相比，solo、warm、8 req/s 都是 0 條相同，分岔點中位數在**第 3～4 個字元**，也就是第一個 decode token 就不同。
  - mixed＋ngram 對 mixed 是 54/64 相同，分岔點中位數在第 168 個字元。
  - 例子：同一個 prompt，不開 spec 續寫「 that carries cargo n02932650 …」，開 ngram 續寫「 that is used to hold a computer disk …」。
  - 開 ngram 時，PD 的接受長度也只有 mixed 的一半。
- **推論**：第一個 decode 步讀到的 token 錯了。最可能的原因是 `future_indices` 用了 `req_pool_indices`，而 overlap 的 spec decode 用 `future_map` 自己配的索引；兩種索引混在合併後的 batch 裡，讀到別的 slot。這需要讀 `managers/overlap_utils.py`，對齊 future index 的配法，還沒做。
- 依「不符預期就停」：PD＋ngram 的比較（step 3 的 PD＋ngram 臂）先不跑。

**step 1 附帶：64 個 request 同時湧入時 ngram 變差的原因。**
- 853742 的 mixed4096＋ngram warm 是 TPOT 41 ms、P99 ITL 553 ms；853910 在同設定下的兩次 warm 是 11.0 ms／33～35 ms，沒有重現。
- 推論：第一次遇到大 batch × 9 token 的 verify 形狀時，Triton／CUDA graph 要 JIT 編譯與 autotune，cache 存在共用目錄，第二次就沒有了。沒有修，只記錄。

**step 2：ngram 接受率會不會被段落重複使用高估。**
- 用 `src/pd/x3_textdisj.py` 產生互不重疊的 (a) prompt：272 個，每段在整個檔案只出現一次。
- 和現有那組（段落會重複使用）各跑一次，都在 mixed4096＋ngram 上，solo＋8 req/s×200，兩張卡同時跑。

| prompt 組 | solo TPOT | 接受長度 bs 1 | 8 req/s TPOT | 接受長度 bs 4～40 |
|--|--:|--:|--:|--:|
| 互不重疊 | 1.95 | 3.00 | 4.72 | 3.02 |
| 現有（段落重複使用） | 1.94 | 2.93 | 5.10 | 2.84 |

- **沒有高估【已證】**：互不重疊組的接受長度反而略高。推論：ngram 的候選主要來自 request 自己的 prompt，不是其他 request。
- 決定繼續用現有那組，並把這個檢查寫進 SCOREBOARD_v2_draft 的限制。

**step 5：EAGLE3 drafter 已下載**（登入節點，沒有用 token、沒有上傳）。
- repo：`lmsys/SGLang-EAGLE3-Qwen3-30B-A3B-Instruct-2507-SpecForge-Nex`，commit `d1ac703a537d2b8a5b748d4f5f8ca7e97efe9214`，不是 gated。
- 位置：`/work/$USER/models/eagle3-qwen3-30b-a3b-2507-specforge-nex`。
  - `model.safetensors` 366 MB，sha256 `2615281348ed0b331ca14406c48cb4a05f372052d9ede286a86906543cd13972`。
  - 下載前 /work 剩 44 G。
- config：hidden 2048、1 層、draft vocab 32000，對應 Qwen3-30B-A3B。
  - 但 `max_position_embeddings`＝2048，(c) 的 8192 token context 可能超出它訓練過的長度。
- 還沒跑。

### PD＋ngram 修補第二版（`src/pyhook26`，job 853948 hgpn008，單卡；真實文本 (a)）

- **根因【已證】**：SGLang 的 `FutureMap` 本來就以 req_pool_idx 為索引（`managers/overlap_utils.py:250-260`），所以第一版用 `req_pool_indices` 當 future index 是對的。
  - 真正漏掉的是 seq_lens：spec v2 的 decode 在第一步用 `resolve_seq_lens_cpu` 從 `future_map.new_seq_lens_buf[future_indices]` 讀 seq_lens（`overlap_utils.py:515-560`）。
  - 這一列平常由 spec worker 的 `on_publish` 寫入，但 PD 的 split prefill 繞過了它，所以第一個 decode 步讀到舊值，位置與 attention 長度錯誤，第一個 token 就錯。
- **修法**：PD prefill 跑完後，在 prefill stream 上直接寫 `new_seq_lens_buf[req_pool_indices] = seq_lens`。
  - 不呼叫 `publish()`，因為它會重新 record decode stream 在等的共用 `publish_ready` event。
  - 合併只發生在 prefill stream 的 event 完成之後，所以 decode stream 一定看得到這次寫入。

| 臂 | solo TPOT | 8 req/s TPOT | 8 req/s TTFT p50 | 8 req/s P99 TBT | 接受長度 bs 1／bs 4～40 | 與不開 spec 的分岔點 p50 |
|--|--:|--:|--:|--:|--|--|
| pd_prio_go_v3（bucket 加密） | 3.61 | 10.39 | 83 | 17.9 | — | — |
| pd_prio_go_v3＋ngram（第二版） | **1.97** | **4.38** | 90 | **19.3** | 2.95／2.85 | solo 第 138 個字元、8 req/s 第 44 個字元 |
| 參照：mixed4096＋ngram（853910） | 1.95 | 4.72～5.10 | 54 | 42～43 | 2.93～3.00／2.84～3.02 | 54/64 相同；8 req/s 第 44 個字元 |

- **判定通過【已證】**：
  - 分岔點不在前幾個 token，和 colocate＋ngram 對 colocate 的分岔位置相同。
  - 接受長度和 colocate 相同。
  - PD＋ngram 的 TPOT 比 colocate＋ngram 略好；P99 TBT 是 19 ms 對 42 ms（chunk 不再混進 decode 步）；TTFT 較高（90 對 54 ms）。
- 已補進四臂比較（第一段 853961）。

### EAGLE3 在 PD 上的修補工作量評估（只評估，沒做）

需要的改動：
1. **prefill 要產生 drafter 需要的 hidden state**：EAGLE3 要目標模型第 [1, 23, 44] 之類 aux 層的 hidden state（`model_runner_components/spec_aux_hidden_state.py`）。
   - PD 的 prefill 走我們錄的 prefill graph，capture 時要開 aux hidden 輸出（`capture_hidden_mode`），而且每個 bucket 都要重錄。
2. **prefill 後要跑 drafter 的 draft-extend**：一般路徑由 EAGLE worker 在 extend 後呼叫，PD 的 split prefill 沒有這一步。
   - 要在 worker thread 的 prefill stream 上補呼叫，並處理 draft 模型自己的 KV 配置。
3. **relay**：EAGLE 的 next_draft_input 帶 `topk_p`、`topk_index`、`hidden_states`、`bonus_tokens`，要照 ngram 的方式填進 `future_map`（`stash` 和 `new_seq_lens_buf`）。欄位比 ngram 多。
4. **draft decode graph**：`eagle_draft_cuda_graph_runner.py:141` 把 `enable_pdmux` 寫死 False，draft graph 只錄在預設 attention backend 上。
   - PRIO（整卡、共用 stream）時這可能不影響；分區版（spread／dyn）就必須為每組重錄。
5. **風險**：EAGLE3 的 draft 與 verify 和 prefill 在同一個 process 的兩條 thread 上，都要搶 GIL（見 GIL 那節）。

**估計**：以 PRIO 為限，第 1～3 項約 1～2 天（含 debug 與正確性驗證），第 4 項另計。建議先看 colocate＋EAGLE3 對 ngram 的差距，再決定要不要做。

### EAGLE3 smoke（colocate，job 853996 hgpn008，單卡；真實文本 (a)）
- 第一次（853961）server 起不來，有兩個原因：
  - drafter 的 `max_position_embeddings`＝2048 小於 context 4096，SGLang 拒絕啟動。改設 `SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1`。
  - 開 EAGLE3 時 SGLang 自動把 attention backend 換成 flashinfer，錄 graph 時 workspace 溢出（668 MB > 402 MB）。改明確指定 `--attention-backend fa3`，和其他臂一致，v3 decode attention 也照常生效。
- 結果（mixed4096＋EAGLE3，3 步、topk 1、draft 4 token；mixed-chunk 確認仍開著）：
  - solo TPOT 1.94 ms（不開 spec 是 3.62）。
  - 8 req/s：TPOT 4.78 ms、TTFT p50 56 ms、P99 TBT 32.0 ms。
  - 接受長度：bs 1 是 2.54、bs 4～40 是 2.57（上限 4）。
  - 輸出：solo 與不開 spec 的 PD 64/64 相同；8 req/s 57/300 相同，分岔點中位數第 45 個字元。
- 已加進第二段（854010，同台 hgpn008）。(c) 的 8192 token context 超出 drafter 訓練長度，接受長度會另外報。

## PD＋EAGLE3（整卡 PRIO）實作進度：三次 smoke（job 854805、854839、854869，單卡；真實文本 (a)；合計約 22 SU）

**做法（`src/pyhook27` → `src/pyhook28`）。**
- PD 的 prefill 改走 spec worker 的 extend 路徑（`EAGLEWorkerV2.forward_batch_generation`）：先跑目標模型 prefill 並擷取 hidden state，再跑 drafter 的 draft-extend。
- 照 SGLang overlap `run_batch` 的作法接 draft 狀態：
  - `_relay_forward_payload(b, req_pool_indices, …)` 把 bonus token、topk_p／topk_index、hidden state stash 進 future_map。
  - `new_seq_lens_buf` 寫入 seq_lens。
  - `b.spec_info`＝next_draft_input，future_indices＝req_pool_indices。

| 次 | 結果 | 原因 | 修法 |
|--|--|--|--|
| 1（854805） | server 起不來：錄 draft decode graph 時 `forward_metadata` 是 None | drafter 的 ModelRunner 也繼承了 `enable_pdmux`，eager runner 去查 pdmux 的分組 decode attention backend；但 draft graph runner（`eagle_draft_cuda_graph_runner.py:141` 寫死 enable_pdmux=False）只在 drafter 自己的 attn_backend 上準備 metadata | pyhook28：drafter 的 ModelRunner 一律不走 pdmux，也就是 attention backend 不分組，且它的每個 runner 都 `enable_pdmux=False` |
| 2（854839） | 第一個 prefill 成功（log：next_draft_input 為 EagleDraftInput、topk_p (1,1)、hidden (1,2048)），處理結果時 `_record_step_counters` 出現 TypeError | prefill batch 不經過 `run_batch`，所以沒有 `forward_iter`／`launch_ts` | 在 PD prefill 路徑補上 `run_batch` 原本會蓋的這幾個欄位 |
| 3（854869） | **solo 通過；8 req/s 時 CUDA illegal memory access**（非同步回報，回報位置在 decode 迴圈 `run_batch` 的 `wait_stream`） | 推論（未證）：prefill worker thread 跑 drafter 的 draft-extend（eager），同時 decode 迴圈在 decode stream 上跑 drafter 的 draft／verify graph，兩邊共用 drafter 的 runner 狀態（attention metadata、輸入 buffer、forward context）。warm（64 個同時湧入）沒有出事，推論是那時幾乎沒有 prefill 和 decode 重疊 | 沒修，照指示停下 |

**smoke 3 的 solo 結果【已證】**
- solo TPOT 1.98 ms；colocate＋EAGLE3 是 1.94，不開 spec 的 PD 是 3.61。
- 接受長度 bs 1 平均 2.54（165 筆），與 colocate＋EAGLE3 的 2.52～2.54 相同。
- solo 的 64 條輸出與 PD（不開 spec）、colocate＋EAGLE3 都是 64/64 逐字相同。
- 表示第一個 decode 步讀到的 draft 狀態都寫對了：seq_lens、bonus token、topk、hidden。
- logprob 探針（lp_probe）因為 8 req/s 時當掉而沒有跑到。

**下一步建議（尚未做）**：讓 drafter 只在 decode 迴圈的 thread 與 stream 上跑。
- prefill worker 只做目標模型 prefill，並擷取 hidden state。
- 合併進 running batch 時，由 decode 迴圈在 decode stream 上補跑 `_draft_extend_for_prefill`，再 relay。
- 這樣就不會有兩條 thread 同時使用 drafter。代價是 draft-extend 的時間會落在 decode 步之間（drafter 只有 1 層，預估每次 < 1 ms）。
- 比較便宜的替代方案：用一把鎖讓兩條 thread 的 drafter 呼叫互斥。但鎖的範圍要涵蓋 decode 迴圈的整個 draft／verify，會拖慢 decode。

### PD＋EAGLE3 smoke 4：drafter 的 prefill 移到 decode 迴圈（`src/pyhook29`，job 854910 hgpn？，2 GPU 同 job；真實文本 (a)）

**做法。**
- prefill worker 只跑目標模型的 prefill（`target_worker.forward_batch_generation(..., capture_hidden_mode=FULL)`），把 hidden state 與取樣出的 token 留給合併時用。
- 合併時，decode 迴圈在 decode stream 上依序做三件事：
  - 補跑 `draft_worker._draft_extend_for_prefill`。
  - relay：`_relay_forward_payload` 與 spec_info，future_indices＝req_pool_indices。
  - 處理 prefill 結果，然後併入 running batch。
- 跨 stream 讀的 tensor 有 `record_stream`。沒有用鎖。

**結果。**
- solo：TPOT 1.99 ms（同 job 的 colocate＋EAGLE3 是 1.94）。warm 的 P99 ITL 32 ms，smoke 3 是 99 ms。
- 8 req/s：**又當掉**，這次是 device-side assert：`kvcache.cuh:209` `store_kvcache` 的 `index >= 0 && index < size_limit`，也就是 KV 寫入位置的 slot id 越界。回報位置在 `process_batch_result_decode` 的 synchronize。
- drafter 補跑 prefill 的 GPU 時間（decode stream 上，前 100 次合併）：p50 1.88 ms、p90 2.55 ms、最大 35 ms；每次約 2,047 token。
- logprob 探針：PD 臂在 8 req/s 當掉，沒跑到；colocate 臂有存檔（`a0pf2_854910_g1/mixed4096_p256_v3_kQ3.lp.json`）。

**判讀。**
- smoke 3 的 illegal memory access 和這次的 slot 越界，都只在「prefill 合併進一個非空的 running batch」時出現。solo（合併進空 batch）兩次都正確。
- 這次 drafter 只在一條 thread 上跑仍然出錯，所以 smoke 3「兩條 thread 同時用 drafter」的推論不足以解釋，或者至少不是唯一原因。
- **新的推論（未證）**：合併後的 batch 裡，新 request 某些逐 request 的 KV slot 狀態沒有對齊 spec v2 的配置，使 draft 或 verify 的 KV 寫入位置越界。這類狀態包括：EagleDraftInput 合併時的欄位、spec v2 decode 依 seq_lens 為 draft token 預先配置的 KV slot（`out_cache_loc`）、`req_to_token` 中為 draft 步保留的列。
- 要查清楚，需要先在合併前後印出新、舊 request 的 seq_lens／`req_to_token` 尾端／`out_cache_loc`，和 SGLang 原生 overlap 路徑（colocate＋EAGLE3）同樣時點的值對照。
- 依指示：沒過，停下回報；沒有送四臂比較。

### PD＋EAGLE3 定位（兩次 smoke 用完，job 854970、854986，各 2 GPU 同 job；合計約 27 SU）——沒有找到根因，停下

**方法（`src/pyhook30`，`VP_SPEC_TRACE=1`）。**
- 包住 `ScheduleBatch.merge_batch` 與 `eagle_utils.eagle_prepare_for_decode`。
- 新 request 第一次併入非空 decode batch 時，印出新、舊 request 的以下欄位：
  - prompt／output 長度、`kv_committed_len`／`kv_allocated_len`、req_pool_idx、seq_lens。
  - `req_to_token` 在 kv_allocated_len 前後 4 格。
  - spec_info 的型別與 future_indices。
  - 第一次 spec decode prep 之後的同一組欄位。
- 原生參照用 chunk4096＋EAGLE3：新 request 經 `merge_batch` 併入，mixed-chunk 則走 mix_with_running，不經過這個 hook。

**smoke 1（854970）作廢**：我的 trace 讀了不存在的 `Req.req_pool_idx`，兩臂都在第一次合併時當掉。已改成從 batch 讀，並把 trace 包在 try 裡。

**smoke 2（854986）的對照【已證】**

| 欄位 | 原生 chunk4096＋EAGLE3，合併時 | PD＋EAGLE3，合併時 |
|--|--|--|
| other.forward_mode | EXTEND | EXTEND（這次改成照原生設定；原本是 SPLIT_PREFILL） |
| spec_info／future_indices | EagleDraftInput／＝req_pool_idx | 同 |
| 新 request 的 kv_committed／kv_allocated | 2047／2047（＝prompt 長度） | 同 |
| 新 request 的 output 長度 | **0**（prefill 結果還沒處理） | **1**（我們在合併前就處理了 prefill 結果） |
| req_to_token 在 kv_allocated 前後 | 連續，之後為 0 | 同 |
| 第一次 spec prep 之後 | kv_allocated 對齊到 2304，row 延伸 | 同 |
| 每次合併的新 request 數 | 2（chunk 4096＝2 個 prompt） | 6～8（PD 一次 prefill 多個） |

- 我看得到的 KV 與 spec 欄位都和原生一致。唯一的差別是合併當下新 request 已經有 1 個 output token，原生是 0。
- PD 臂在 8 req/s 照樣當掉：704 次 `store_kvcache` 的 `index >= 0 && index < size_limit` assert。前 4 次合併時的 `synchronize` 都沒出錯，所以越界發生在之後的某一步。
- 原生臂 8 req/s 正常（TPOT p50 4.84 ms），logprob 探針有存檔（`a0tr2_854986_g1/chunk4096_p256_v3_kQ3.lp.json`）。PD 臂的探針沒跑到。

**推論（未證，留待下次）**
- (i)「合併前先處理 prefill 結果」和原生的順序相反。spec v2 的結果處理可能依 output 長度推算 committed 長度或 KV 釋放位置，第二次 decode 時才出現越界。
- (ii) PD 一次合併 6～8 個新 request，原生每次 2 個，越界可能和 batch 組成有關。
- 下一步可以照原生的順序：先合併、下一輪再處理 prefill 結果，也就是把 prefill 結果放進 overlap 的 result queue。另外在每個 decode 步之後 synchronize，抓出第一個出錯的步驟與 kernel。

依指示：核准的兩次已用完，停下回報，沒有送四臂比較。

### PD＋EAGLE3 再試兩次（`src/pyhook31`，job 855111、855154，各 2 GPU：g0 不限、g1 每次最多併入 2 個新 request；合計約 30 SU）

**改動**
- 照原生的 overlap 順序：先合併（新 request 此時 output 長度為 0），prefill 結果放進 overlap 的 result queue，在下一次 decode 送出之後才處理。pop 迴圈改成處理到只剩最新的 decode 結果為止。
- `VP_SPEC_SYNC=1`：每個 decode 步送出後強制 synchronize，失敗時印出步數、batch 大小、自上個成功步以來併入的新 request 數。
- `VP_PD_MAXNEW=2`：限制每個 PD prefill batch 最多 2 個 request，把「順序」和「併入數量」兩個因素分開。

**855111（第 1 次）**
- 兩臂在 warm 一開始就出現 `AttributeError`（`_resolve_spec_v2_tokens`）。
- 原因：放進 queue 的是 batch 物件本身。running batch 為空時它直接變成 running batch，被 `prepare_for_decode` 改成 DECODE，之後就被當成 decode 結果處理。
- 修法：放進 queue 的改成 `b.copy()`，保留 EXTEND 狀態的快照，原生也是在送出時 `batch.copy()`。

**855154（第 2 次）：8 req/s 通過，KV slot 越界消失【已證】**

| | g0 不限併入數 | g1 每次最多 2 個 | 參照：colocate＋EAGLE3（854910） |
|--|--|--|--|
| solo TPOT p50（每步 sync） | 2.34 | 2.33 | 1.94 |
| 8 req/s TPOT p50 | 5.38 | 5.37 | 4.86 |
| 8 req/s TTFT p50 | 77 | 77 | 59 |
| 8 req/s P99 TBT | **24.0** | **23.9** | 32.8 |
| 接受長度 bs 1／bs ≥ 4 | 2.54／2.53 | 2.54／2.53 | 2.52～2.54／2.57 |
| 與 PD 不開 spec 的輸出：solo／8 req/s 分岔點 p50 | 64/64 相同／第 46 字元 | 64/64／第 50 字元 | colocate 對 PD 不開 spec：第 45 字元 |

- **根因**：合併前就先處理 prefill 結果（新 request 的 output 長度變成 1），順序和原生相反。照原生順序之後，兩臂都沒有出現越界，所以和併入數量無關。【已證，兩臂對照】
- solo 與 8 req/s 的 TPOT 都包含每步 synchronize 的額外成本，比較時要關掉 `VP_SPEC_SYNC`。
- **logprob 探針沒過**：探針送的是 `return_logprob=True` 的請求，處理 prefill 結果時 `_apply_prefill_logprobs` 出現 AssertionError（`batch_result_processor.py:511`）。
  - 推論：PD＋EAGLE 的 prefill 不經過 `run_batch`，少了它在 `return_logprob` 時補上的 `extend_input_len_per_req`／`extend_logprob_start_len_per_req`（`scheduler.py` 約 4188～4204 行）。
  - 這是 logprob 的配線，和 KV／spec 的正確性無關。修法很小，但核准的兩次已用完，沒有再送。
- 狀態：**8 req/s 通過；logprob 探針與四臂比較待下一次核准**。不記成「暫停」，因為主要的正確性問題已經找到並修好。

### PD＋EAGLE3 最後一次 smoke（`src/pyhook32`，job 855276，單卡；不開每步 sync）——沒過，停下

- 改動：補上 `extend_input_len_per_req`／`extend_logprob_start_len_per_req`；關掉 `VP_SPEC_SYNC`。
- 結果：
  - solo 通過：TPOT 1.96 ms，colocate＋EAGLE3 是 1.94。
  - 8 req/s 當掉：**CUDA illegal memory access**，回報位置在 `process_batch_result_decode`。沒有 KV slot assert。
  - logprob 探針沒跑到。
- **判讀【已證＋推論】**：
  - 855154（開每步 sync）8 req/s 兩臂都通過；855276（不開）當掉。所以「先合併、再處理 prefill 結果」修掉了 slot 越界，但還有一個要靠每步 synchronize 才不會發生的 **GPU stream 順序／記憶體重用競態**。
  - 推論的嫌疑（未證）：PD prefill batch 的 tensor 在 prefill stream（worker thread）上配置，合併後在 decode stream 上被 drafter 的 prefill、合併後的 decode 讀取，卻沒有 `record_stream`。例如 `out_cache_loc`、`input_ids`、`req_pool_indices`、`seq_lens`、logits／hidden 之外的結果 tensor。被釋放時，caching allocator 會把它們立刻還給 prefill stream 重用，而 decode stream 上的 kernel 可能還在讀。
  - 目前只對 hidden state 與 next_token_ids 做了 `record_stream`。
- **已排除**：
  - drafter 被兩條 thread 同時使用：smoke 4 起 drafter 只在 decode thread 上跑，仍會出錯。
  - 合併數量：855154 不限與限 2 個都通過。
  - 合併時的 KV／spec 欄位不一致：逐格對照與原生相同（854986）。
  - 合併順序：改成原生順序後 slot 越界消失（855154）。
- **剩下的嫌疑**：跨 stream 的 tensor 生命週期（上面的 record_stream），以及 drafter prefill 和 decode stream 上前一步 verify 之間的順序。
- 依指示：smoke 沒過，停下回報；沒有送四臂比較。
- 四臂比較需要的「每個 rate 用不重疊 prompt 段」已經準備好：nano4 `x3/x3_pool_{a,b,c}_k{0..7}.json`，每段 1,000 個 prompt，用 jsrv25 的 `TEXTPOOL=1`。

### PD＋EAGLE3 修法的最後一次 smoke（`src/pyhook33`，job 855312）——沒過，改用每步 sync 版當保守下界

- 改動：
  - 合併時讓 decode stream 先 `wait_stream(prefill stream)` 並 `wait_event(上一個 decode／verify 送出的 event)`。
  - 對 PD prefill batch 與結果物件上能找到的所有 CUDA tensor 做 `record_stream(decode stream)`，包括 out_cache_loc、input_ids、req_pool_indices、seq_lens、positions、sampling 與 logits 相關 tensor。
- 結果：solo 正常（TPOT 1.95 ms）；**8 req/s 仍然 illegal memory access**。
- 結論：跨 stream 的 tensor 生命週期與 drafter prefill 前的順序都不是（唯一的）原因。剩下的嫌疑是不開每步 sync 時，SGLang spec v2 的 overlap 機制（schedule stream、`_apply_war_barrier`、future_map 的 publish／resolve event）和我們解耦迴圈的時序不相容。依指示不再修。
- **PD＋EAGLE3 改用每步 sync 版跑四臂比較，作為保守下界**：`VP_SPEC_SYNC=1`，用 pyhook33，比 855154 多了 record_stream 與 logprob 欄位。這一版每個 decode 步多一次 synchronize，solo TPOT 是 2.34 ms，不 sync 時是 1.95～1.96 ms，所以 PD＋EAGLE3 的數字偏低。

### 多情境計分（2026-11-25）→ `pd/SCENARIOS.md`

- 計分：`src/pd/score_multi.py`（v1／Sarathi m=2,3,5,10／deadline k=2,3,5／joint；`ATT=1` 另印每個 rate 的達成率）。多目錄合併用 `src/pd/score_multi_dirs.py`；總表用 `src/pd/scenarios_table.py`＋`pd/SCENARIOS_head.md`。
- gamma 到達：`BURST=<shape>`（jsrv27），由 `src/clienthook/sitecustomize.py` 把 client 的 `np.random.exponential` 換成 gamma(k, scale/k)；CV 4 ⇒ k＝0.0625。bench_serving 0.5.19 沒有 `--burstiness`。
- 陷阱：等待迴圈用 `squeue | grep -q .` 時，ssh 失敗會被當成「job 已結束」。要改用 `sacct` State 非空且不是 RUNNING／PENDING。

## PD＋EAGLE3 不開每步 sync 的競態：定位與修正（2026-11-25 晚；smoke 857197／857243／857339，單卡；`src/pyhook34`）

**定位的證據。**
- 加了偵測器（`VP_PD_REUSECHK=1`）：PD prefill 拿到的 req-pool row，正被「還在飛」的 decode step 使用。857197 一開始就命中，例如 row 202、256。
  - 原因：overlap 迴圈先送出 decode step i，再處理 step i−1 的結果，並釋放已完成 request 的 row／KV slot；下一輪組 prefill batch 時，這些 row／slot 馬上被分給新 request。
  - SGLang 原生 overlap 只有一條 forward stream，重用天然有順序。我們的 prefill 在另一條 stream，所以 prefill 的 KV／`req_to_token`／`new_seq_lens_buf` 寫入會和 decode 端的讀寫並行。
- SGLang 0.5.19 的排程端 GPU 操作在 `schedule_stream` 上（整個 event loop 在 `StreamContext(schedule_stream)` 裡）。另外有 WAR barrier（`_apply_war_barrier`），EAGLE 版用 draft runner 的 `shared_read_done_event` 當信箱。

**四個變體的結果**（同一負載：(a) 真實文本 8／16 req/s，每點 300 個 request；最後一列另跑 (a) 20 req/s 1,000 個 request）：

| 變體 | 做法 | 結果 |
|--|--|--|
| fence1（`_kR`） | prefill stream 等「上一次 decode launch 之後記錄的 event」 | 8 req/s 當掉（illegal memory access，857197） |
| 只開 coarse WAR（`_kK`） | `SGLANG_FORCE_COARSE_WAR_BARRIER=1`：schedule stream 等整條 forward stream | 8 req/s 當掉（857243） |
| fence2（`_kH`） | 組 prefill batch 前，在 decode stream 的**當下**記一個 event 給 prefill stream 等，也等 schedule stream。範圍涵蓋 delayed sample、合併時的 drafter prefill 等，launch event 之後才排進去的工作 | 8／16 通過，logprob 探針通過，greedy 輸出正常（857339） |
| fence2＋coarse WAR（`_kH_kK`） | 兩者都開 | 8／16 通過（857243）；20 req/s 1,000 個也通過，(c) 4.5 req/s 300 個也通過（857339，logprob 探針都通過） |

**判讀。**
- 【已證】競態是「prefill stream 的工作」與「decode 端在 launch event 之後才排進去的工作」對**被重用的 row／slot** 的並行讀寫；只靠 WAR barrier 修不好。
- 【未分開】是 forward stream 上 launch 之後的工作（delayed sample、relay），還是 schedule stream 上的寫入。fence2 兩者都等。
- 【未定位】第一個出錯的 kernel：lightweight coredump 一個 19 GB，又因 server 中途被殺而不完整，cuda-gdb 讀不出來。為了不把 /work 配額吃滿，沒有再開。
- 代價：prefill 晚一個 decode 步（數 ms）才開始。solo TPOT 1.95 ms，與不 sync 時相同；每步 sync 的版本是 2.34 ms。

**採用的設定（C 輪起）。**
- PD＋EAGLE3：`_kH_kK`（不開每步 sync）。
- 非 spec 的 PD 臂（pd_prio_go、pd_prio_go＋ngram）也加 `_kH`：偵測器顯示同一個 row／slot 重用也會發生在非 spec 迴圈。
  - 推論：舊 pd_prio_go 可能有極少數 token 的 KV 被正在飛的 decode 覆寫。這只影響正確性，不影響延遲。舊數字保留，C 輪改用 `_kH` 重跑。
- 非 overlap 的 pd_prio_g 迴圈會先同步處理完 decode 結果才組下一個 batch，沒有這個問題，不加。

**fence2 的代價（C 輪 (b)，job 857478 對 855448，同一 prompt 段設計、不同節點）。**
- mixed4096 兩輪幾乎相同：22 req/s 時 TTFT p50 50／51 ms、TPOT 15.8／16.1 ms；v1 goodput 24.44／24.43。所以節點差異很小。
- pd_prio_go 加 `_kH` 之後：
  - TPOT 不變（20 req/s：15.3→15.5 ms）；
  - **TTFT p50 多 9～16 ms、p90 多 13～26 ms**（18～24 req/s），約一個 decode 步。
  - v1 tight goodput 從 20.58 掉到 19.39（−5.8%）。
- 原因【推論，與數字一致】：fence2 讓每個 PD prefill 等「正在跑的 decode 步」做完才開始。
- 更便宜的修法（未做，要另外核准 smoke）：**延後釋放**。完成的 request 的 req-pool row／KV slot 先標上「釋放當下 decode stream 的 event」，等該 event 完成才還給 allocator。這樣 prefill 拿不到還在飛的資源，就不必等 decode 步。原生 SGLang 單 stream 等於隱含做了這件事。
- 在那之前，C 輪所有 PD 臂的數字都含這個代價，是「正確但偏保守」的版本。

**不符預期：PD＋EAGLE3 不 sync 版（`_kH_kK`）的 v1 goodput 反而低於每步 sync 的下界（C 輪 (a)，job 857477）。**
- v1 tight @90%：11.00 req/s。hgpn075 上的 sync 版（855448）是 17.79。16 req/s 的達成率 0.73，sync 版是 0.97。
- 16 req/s 細看，不 sync 對 sync（855448）：
  - **TPOT p50 7.12 對 9.45 ms**，好 25%，這是預期的；
  - **TTFT p50 213 對 138 ms、p90 366 對 211 ms**，差很多。v1 的 TTFT 門檻約 270 ms，所以 goodput 掉了。
- 只開 H（857339）與 H＋K（857243）在 16 req/s 的 TTFT 相同（207／206 ms），所以不是 coarse WAR 造成的。
- 非 spec 的 pd_prio_go 加 H 只多約 15 ms TTFT（11 req/s：112→127 ms）。
- 推論（未證）：每步 sync 時 decode 步之間有 GPU 空檔，低優先權的 prefill 可以用；不 sync 時 decode 把 GPU 佔滿，prefill 拿到的份額變少。也就是同一個 TTFT 對 TBT 取捨往 TBT 那邊移。
- 另一個可能的成分（未分開）：spec v2 下 CPU 跑得更前面，fence2 要等的 decode 工作可能不只一步。
- 因此 SCENARIOS 裡 PD＋E3 兩個版本都列：sync 版（hgpn075）是 v1 的較佳點；不 sync 版在 TBT 為主的家族較佳。

## E：SGLang 原生 PD，同卡兩個 process（2026-11-25 深夜；`jobs/jsrv30～32.job.sh`；詳見 SCENARIOS 結論 10）

- 環境：venv 內有 nixl 1.4.0、mooncake-transfer-engine 0.3.12、sglang_router 0.3.2，沒有安裝或下載任何東西。
  - KV 傳輸用 nixl（UCX backend）；MPS 用使用者 daemon（`nvidia-cuda-mps-control -d`，pipe 目錄私有）。
- smoke 1（857919）：
  - 時間切片版輸出與 mixed4096 逐位元相同。
  - 但 D 的 KV 只有 5.8 萬 token：SGLang 的 KV＝frac×啟動時可用記憶體−權重，D 後啟動，看得到 P 佔的量。
  - MPS 版啟動就當掉：DeepGEMM `new_num_sms <= multiProcessorCount`。MPS 下裝置只回報 50% 的 SM，而我們的 DG SM 表寫死 104～128 個 SM。
- smoke 2（858028）：
  - 改用 0.28／0.88 後，D 的 KV 是 61.2 萬 token；MPS 臂關掉 DG 表後可以跑。
  - MPS 版 solo 只有 9／64 相同（數值順序不同，見 SCENARIOS）。
  - 時間切片＋EAGLE3 是 64／64 相同。
- 第一輪比較（858105／858106／858208／858210）的原生臂全部作廢，原因有兩個：
  - 同節點多個 router 搶預設的 Prometheus port；
  - MPS client 的 `CUDA_VISIBLE_DEVICES` 必須是相對於 daemon 的 0，否則看不到 GPU。
- jsrv32 修好後重跑：(a) 858211（hgpn087）、(c) 858281（hgpn086），與同節點前一輪的 mixed／pd_prio_go 臂比較。

## 「延後釋放」取代 fence2：沒過，維持 fence2（2026-11-26 凌晨；`src/pyhook35`，`_kL`；smoke 858863、858934，另有一個誤送的重複 job 858862）

**做法。**
- `VP_PD_DEFER=1`：已完成 request 的 req-pool row（`free_rows`）與 KV page 先不還給 allocator。
  - 每次釋放時在 decode stream 記一個 event，下一輪迴圈 `query()` 完成後才真正 free；idle 前全部強制釋放。
  - KV page 攔截的是 paged allocator 的 `_release_page_ids`。`free()`、`free_segments()`、`free_group_end()` 最後都走這裡，而 0.5.19 的 ChunkCache 用的是 `free_segments`。
- 偵測器改成「只在上一個 decode 步還在 GPU 上跑時才算重用」。

**結果。**
- smoke 1（858863）只延後了 row：KV 攔截點放錯，攔了 `free`，KV 被延後的呼叫次數是 0。
  - pd_prio_go 通過，PD＋EAGLE3 在 8 req/s 當掉（illegal memory access）。
- smoke 2（858934）row 與 KV 都延後：
  - **pd_prio_go（非 spec）通過**：
    - 偵測器顯示 decode 步還在跑時重用 0 次；步做完之後才重用的有 70～72 次，這些是安全的。
    - logprob 探針、greedy 輸出正常。
    - **TTFT 回到加 fence2 之前的水準**：見下表。
    - **KV 可用量**：延後中的 KV 最多 18,432 token，佔 pool 89.5 萬的 2.1%；延後中的 row 最多 8 個。
  - **PD＋EAGLE3（不 sync，`_kL_kK`）在 8 req/s 當掉**。
    - 這次是 `store_kvcache`（`kvcache.cuh:209`）的 assert `index >= 0 && index < size_limit`：**寫入 KV 時用到超出範圍的 slot 編號**。
    - 誤送的 858862 第 3 步（(c)，換成新版 hook 後才啟動）也在 warm 就當掉。

| (a) pd_prio_go | 11 req/s TTFT p50／p90 | 13 req/s TTFT p50／p90 | 13 req/s TPOT p50 |
|--|--|--|--|
| 不加 fence（855448，另一節點） | 112／195 | 153／270 | 14.78 |
| fence2（857477） | 127／222 | 173／323 | 14.76 |
| 延後釋放，只延 row（858863） | 112／198 | 150／254 | 14.68 |
| 延後釋放，row＋KV（858934） | 116／198 | 157／266 | 15.43 |

**判讀。**
- 【已證】對 PD＋EAGLE3 來說，row 與 KV page 的重用不是唯一的競態：兩者都延後之後，仍有一個 kernel 拿到超出範圍的 slot。
- 【推論，未證】fence2 有效的成分可能是它也讓 prefill stream 等 schedule stream（`prefill_stream.wait_stream(current_stream)`）。
  - prefill 在自己的 stream 上配置 KV 時，會讀 allocator 的 `free_pages`。這個 tensor 是 schedule stream 上的 `torch.cat` 產生的，兩條 stream 之間沒有依賴，可能讀到還沒寫好的內容，結果就是超出範圍的 slot。
  - 非 spec 迴圈的時序較鬆，所以沒有觸發。
- 下一個候選（未做，要另外核准 smoke）：延後釋放，加上 prefill 只等 schedule stream（不等 decode stream）。
  - 開 coarse WAR 時 schedule stream 會等整條 forward stream，等於又變回 fence2，所以這個候選要不開 K。
- 依指示：**沒過，維持 fence2**，不重跑 C 輪。非 spec 臂改用延後釋放可以拿回 9～16 ms 的 TTFT，但這次只核准「過了才整組取代」，所以也沒有單獨換。

### 第二輪：延後釋放＋prefill 只等 schedule stream（`_kL_kJ`，不開 coarse WAR；smoke 859306，單卡）——通過，PD＋EAGLE3 改用這版

- 改動：
  - `VP_PD_FENCE=3`：組 PD prefill batch 前，prefill stream 只 `wait_stream(schedule stream)`，不等 decode stream。
  - allocator 的 `free_pages`／`release_pages` 對 prefill stream 做 `record_stream`。prefill 配置 KV 時會讀它們，之後 release 的 `torch.cat` 會換成新 tensor、丟掉舊的；不做 record_stream，舊的 storage 可能在讀完之前就被 caching allocator 回收。
  - 再加上延後釋放（row＋KV page）。
- 結果：
  - (a) 8／16 req/s（各 300 個）、20 req/s（1,000 個）、(c) 4.5 req/s（300 個）全部通過。
  - 偵測器：decode 步還在跑時重用 0 次。
  - logprob 探針：8 個 prompt × 2 個負載，前 16 token 與 fence2 版**完全相同**。
- PD＋E3 的 TTFT p50 對 fence2 版（857339）：
  - 8 req/s：92 對 99 ms；16 req/s：**167 對 207 ms**。
  - 20 req/s：403 對 351 ms（接近飽和，散布大）；(c) 4.5 req/s：660 對 584 ms。
  - TPOT：16 req/s 5.97 對 7.32 ms；20 req/s 10.0 對 9.37 ms。
- 判讀【已證＋推論】：
  - 延後釋放處理了 row／slot 重用；剩下的競態是 prefill stream 讀 schedule stream 產生的 allocator tensor。只等 schedule stream 就夠，不必等整個 decode 步。
  - 第一輪 PD＋E3 只延後釋放仍出現 `store_kvcache` 越界，與這個解釋一致；但沒有做「只等 schedule stream、不延後釋放」的對照，不能排除兩者都需要。
- 依核准：round D 重跑 (a)(b)(c)(d)。同 job 四臂：mixed4096、mixed4096＋E3、pd_prio_go（`_kL`）、pd_prio_go＋E3（`_kL_kJ`，不 sync）。job 859347／859348／859349＋(d)。

## 為什麼 (c) joint 原生 PD＋MPS（1.76）勝過 pd_prio_go（1.07）（0 SU；`src/pd/joint_breakdown.py`，送出時間由 `src/pd/arrivals.py` 依 bench 的 seed 重建）

- 資料：(c) 原生 PD＋MPS 50/50（858281 g1）、同節點的 pd_prio_go fence2 版（858208 g1，hgpn086），以及另一節點的延後釋放版（859349 g2）。
  - 門檻用同節點 mixed4096 solo：T_iter 3.76 ms、TTFT_solo 147 ms。TTFT 上限 1,100 ms，TBT 上限 5·T_iter＝18.8 ms。
- 送出時間重建的驗證：重建後最後一個 request 的結束時間與 bench 的 duration 差 ≤1 s（159.2／159.9 s、82.7／82.8 s）。

| 臂、rate | joint 達成率 | 整點 P99 TBT | 不及格 request：只有 TTFT／只有每 request P99 TBT／兩者 | TTFT p50／p90 | 每 request P99 TBT p50／p90 | TBT > 5·T_iter 的樣本 | 其中落在別人 prefill 期間的比例（基準：decode 時間中落在 prefill 期間的比例） |
|--|--:|--:|--|--|--|--:|--|
| 原生 PD＋MPS，1.0 | 0.96 | 10.1 ms（2.7×） | 3／13／3 | 313／855 | 6.8／19.0 | 0.38% | 14%（12%） |
| pd_prio_go fence2，1.0 | 1.00 | 15.8 ms（4.2×） | 0／7／0 | 166／337 | 12.6／17.4 | 0.26% | 31%（14%） |
| 原生 PD＋MPS，1.75 | 0.93 | **18.4 ms（4.9×，剛好過）** | 4／50／7 | 350／899 | 18.0／21.8 | 0.93% | 22%（24%） |
| pd_prio_go fence2，1.75 | **0.00** | **20.5 ms（5.4×，超過）** | 0／46／0 | 185／334 | 17.2／21.8 | 1.68% | **44%（26%）** |
| pd_prio_go 延後釋放，1.75（他節點） | 0.00 | 20.4 ms（5.4×） | 0／52／0 | 185／324 | 17.4／22.0 | 1.49% | 38%（26%） |

**判讀。**
- 【已證】joint 的差別來自**整點 P99 TBT 的門檻效應**，不是 TTFT。
  - 1.75 req/s 時兩臂都貼著 5·T_iter：MPS 4.9× 剛好過、pd_prio_go 5.4× 剛好超。
  - pd_prio_go 的 TTFT 其實好很多（p90 334 對 899 ms），沒有任何 request 的 TTFT 超標。
  - 因為 joint 是「整點 P99 TBT ≤5·T_iter」才算分，pd_prio_go 整點歸零，交叉點內插成 1.07；MPS 在 2.25 req/s 才失敗，所以是 1.76。
- 【已證】pd_prio_go 的長停頓（>5·T_iter）比 MPS 多（1.68% 對 0.93%），而且集中在別的 request 做 prefill 的時段：44% 落在 prefill 期間，基準是 26%，約 1.7 倍。
  - MPS 的長停頓沒有這種集中（22% 對 24%）。
  - 所以「prefill 進行時 decode 偶爾被卡住」這部分**成立**，硬切 SM 確實擋住了它。
- 【未證】「卡住的原因是 FA3 persistent grid＝132 佔滿所有 SM」這一段，這份資料驗不到，要 nsys 看 kernel 的 grid 與時間軸。
  - 停頓的大小（pd_prio_go 最大 35～43 ms，約 9～11×T_iter）比單一 kernel 長得多，比較像多個 prefill kernel 連續佔滿 SM，或整個 prefill layer 期間 decode 只拿到很少 SM。
- 【限制】
  - prefill 期間是用「第一個 token 之前的 147 ms（solo prefill 時間）」近似的；並行時 prefill 會更久，所以低估。
  - MPS 下 decode 只有一半 SM，基礎 TBT 本來就較高（每 request P99 TBT 中位數 18.0 對 17.2），只是尖峰較少。
  - 兩臂在 Sarathi P99 ≤5·T_iter 也是同樣的門檻效應（2.00 對 1.38）。
- **重跑（860346，同 job 同節點）**：
  - 1.75 req/s 的整點 P99 TBT：MPS 18.8 ms＝5.0×（剛好不過）、pd_prio_go 5.3×、pd_spread40_go 5.3×、mixed 19.7×。
  - joint @90%：1.05／1.07／1.07／0.55，PD 型三臂打平。上一輪 MPS 的 1.76 是門檻翻轉。
  - pd_spread40_go（green context 硬切 92／40 SM，延後釋放）的長停頓仍有 43% 落在 prefill 期間（基準 25%），與 pd_prio_go 的 41% 相同；MPS 是 21%（基準 24%）。
  - 所以「prefill kernel 佔滿 SM」不足以解釋 pd_prio_go 的尖峰：SM 已經硬切的單 process 版本也有同樣的集中。
  - 推論（未證）：單 process 內共用的 CPU launch／GIL 或記憶體頻寬，在 prefill 期間拖慢 decode；兩個 process 的 MPS 版沒有這個耦合。

## 未解問題 1：推論與現有證據——同 process 的 PD（pd_prio_go、pd_spread40_go），TBT 長停頓為什麼集中在 prefill 期間（0 SU；`src/pd/stall_timing.py`）

**方法。**
- (c) 1.75 req/s，job 860346（同 job 同節點），bench 輸出只有相對時間。
- 用 seed 重建每個 request 的送出時間（`arrivals.py`，已用 duration 驗證）。由此得到 client 端的完整時間軸：request j 的首 token＝送出＋TTFT。PD 迴圈在合併 prefill 結果時吐出首 token，所以首 token 就是「prefill 完成／合併」的時刻。
- 每段送達間隔（步間隔）依位置分三類：
  - **合併**：該間隔包含（±5 ms）別的 request 的首 token；
  - **執行中**：沒有包含合併，但在接下來 150 ms 內有別人的首 token，也就是落在那個 prefill 的執行期間；
  - **無 prefill**：其他。
- 缺的資料：server 端每個 prefill 的開始與 GPU 跨度。這次的 job 沒開 PFLOG，所以「執行中」用「合併前 150 ms」近似。
  - (c) solo prefill 約 147 ms，並行時更長，所以會低估執行期間。

**結果（`results/a0/stall_timing_c_860346.txt`）。**

| 臂 | 長停頓（>5·T_iter）：合併／執行中／無 prefill | decode 時間的占比：合併／執行中／無 prefill | 步間隔 p50：執行中／合併／無 prefill（ms） | 執行中÷無 prefill |
|--|--|--|--|--:|
| pd_prio_go | 3.1%／**45.5%**／51.4% | 3.2%／25.7%／71.1% | **13.8**／7.4／5.5 | **×2.52** |
| pd_spread40_go | **11.8%**／36.8%／51.4% | 3.9%／24.9%／71.2% | **10.5**／10.3／5.5 | **×1.92** |
| 原生 PD＋MPS | 5.7%／16.2%／78.1% | 3.0%／23.3%／73.6% | 7.8／7.3／7.3 | ×1.07 |
| mixed4096（對照） | 21.2%／75.4%／3.4% | 8.1%／19.8%／72.1% | 17.1／8.2／5.5 | ×3.08 |

**逐一判斷候選原因。**
- **(iv) 記憶體系統干擾（L2／DRAM）是主因**【已證：現象；推論：機制】。
  - prefill 執行期間，**整個 decode 都變慢**：步間隔中位數 pd_prio_go ×2.5、pd_spread40_go ×1.9。長停頓只是這個分布的尾端越過 5·T_iter。
  - pd_spread40_go 已經用 green context 硬切 SM（decode 40、prefill 92），仍有 ×1.9。所以 SM 被佔走不是唯一原因。
  - 852001 的 nsys 已直接量到同一件事：硬切下 decode 和 prefill 重疊時，fp8 GEMM ×2.82、MoE ×1.84、FA3 ×2.01；prefill 那側的 MoE 只慢 7～9%。先前「HBM 干擾只有 7～9%」說的是 prefill 這側；**decode 這側是 ×1.3～2.8**，干擾不對稱。
  - pd_prio_go 的 ×2.5 比硬切的 ×1.9 大，多出來的是 SM 共用（852001：decode kernel 與 prefill 重疊時 ×1.1～1.9）。
- **(ii) 合併**：對 pd_prio_go **排除**，合併類的長停頓 3.1% 等於時間占比 3.2%。
  - 對 pd_spread40_go **部分成立**：合併類占 11.8%，時間占比只有 3.9%，約 3 倍；合併處步間隔 p99 是 30.9 ms。
  - 推論：spread 版合併時要換 stream group（`adjust_stream_groups`／`set_dec`），多一次跨 stream 等待。
- **(iii) 合併後 bs 變大**：排除。pd_prio_go 合併處的步間隔中位數是 7.4 ms，只比無 prefill 的 5.5 ms 多一點，遠小於執行中的 13.8 ms。
- **(i) GIL／CPU 送出**：不是主因（推論）。
  - 852950 把 GIL 交接間隔從 5 ms 縮到 0.5 ms（`_kG500`），P99 TBT 沒有改善（26.0→27.3 ms）。
  - 852831 的 py-spy 雖然量到 decode 迴圈 15% 在等 GIL，但那次 py-spy 會暫停 process，只能看相對大小。
  - 若 GIL 是主因，硬切與否應該差不多。實際上硬切後 ×2.5 變 ×1.9，主要成分跟著 GPU 資源走。不能完全排除它是小成分。
- **為什麼 MPS 沒有（推論）**：MPS 的 prefill process 只有 50% thread，prefill 本身慢很多（TTFT p50 348 對 184 ms），單位時間打出的記憶體流量少，對 decode 的干擾就小。它的 decode 也一直只有 50%，所以基準步間隔是 7.3 ms，比 5.5 ms 慢。
  - 換句話說，MPS 是用 TTFT 換 decode 穩定，不是隔離得比較好。
- **(v) 其他**：mixed4096 在「執行中」的停頓 p90 是 75 ms，就是 chunk prefill 與 decode 同批。這是 colocate 的根本差別，PD 型三臂都沒有這個。

**還缺什麼、要不要做實驗。**
- 主結論用現有資料就夠了。
- 若要直接證實「decode 在 prefill 期間被記憶體頻寬拖慢」，最小實驗是：(c) 1.75 req/s，pd_spread40_go 與原生 PD＋MPS 各一臂，nsys＋PM 取樣（DRAM 頻寬、decode kernel 時間），同 job 2 卡約 15 分鐘，約 25 SU。
  - 它回答：decode kernel 在 prefill 期間變慢的倍數，以及 MPS 版的 prefill 是不是因為慢而流量低。這次沒有做。

## 未解問題 2：推論與現有證據——PD＋EAGLE3 不 sync 版的 TTFT 為什麼比 sync 版高 50% 以上（0 SU）

**資料。**
- (a) 真實文本：sync 版 855448 g3（hgpn075）；不 sync 版 859347 g3（延後釋放＋只等 schedule stream）與 857477 g3（fence2）。
- 同節點的 mixed＋E3 當作節點對照：r19 時兩節點 TTFT 129／134 ms、step 31.8／30.3 ms，節點差異小。

| (a) | TTFT p50／p90 | TPOT p50 | 每步送達間隔 p50 | 每步 token | PD prefill 每批 request 數（server log，r16 那 62 s） | drafter prefill（decode stream 上）每次 token 數 p50／GPU ms p50 |
|--|--|--:|--:|--:|--|--|
| sync，r16 | **138／211** | 9.45 | 19.5 ms | 2.51 | 548 批，**1.67** 個／批，3,423 token／批 | 4,094／2.7 |
| 不 sync（延後釋放），r16 | **220／371** | 7.21 | 18.8 ms | 2.53 | 422 批，**2.21** 個／批，4,518 token／批 | 8,185～16,373／3.5～6.9 |
| sync，r19 | 174／265 | 12.45 | 27.1 ms | 2.56 | | |
| 不 sync，r19 | 395／862 | 9.86 | 26.8 ms | 2.52 | | |
| solo | 51 對 48 | 2.39 對 2.02 | 6.3 對 5.3 | 2.43 對 2.44 | | |

**觀察【已證】。**
- 兩版在負載下的 **decode 步間隔與接受長度幾乎相同**（19.5 對 18.8 ms、2.51 對 2.53）。sync 版 TPOT 較高，是因為每步都要 synchronize。
- 兩版的 prefill 輸送量相同（約 3 萬 token/s，就是到達率）。但不 sync 版的 prefill 批數少 23%、每批大 32%，batch 由較多 request 組成。
  - PD 迴圈一次只跑一個 prefill，每次組 batch 時把當下排隊的 request 全收進來（上限 16,384 token）。batch 變大，代表 **每個 prefill 的週期變長，排隊也變長**。TTFT＝等前一批＋自己這一批，所以 TTFT 上升。
- drafter 的 prefill 在 decode stream 上補跑，每 token 成本兩版一樣：4,094 token 2.7 ms，16,373 token 6.9 ms。這不是差異來源。
  - 但 batch 變大以後，每次合併卡住 decode stream 的時間也變長（最多 7 ms），是會自我放大的次要因素。

**推論（未證）：差異在 prefill 拿到的 GPU 份額。**
- sync 版每一步結束都 synchronize，CPU 再花幾 ms 組下一步。這段時間 decode stream 是空的，低優先權的 prefill 可以用整張卡。
- 不 sync 時 decode 步一個接一個送出，高優先權 stream 一直有工作，prefill 只能分到 decode 用剩的部分。所以同樣到達率下 prefill 週期變長，排隊與 batch 跟著變大。
- 這和 solo 時 sync 的空檔（每步約多 1 ms）方向一致，但負載下的 GPU 空檔沒有量到。

**還缺什麼、最小實驗（未做，等核准）。**
- 缺的資料：每個 PD prefill 的 `form／wstart／gdone／merge` 與 GPU 跨度（PFLOG），以及 decode stream 的忙碌比例。
- 實驗：(a) 16 req/s，sync 與不 sync 兩臂，開 `PFLOG=1`，每臂 1,000 個 request，同 job 2 卡約 12 分鐘，約 20 SU。
  - 它回答：TTFT 多出來的那段是排隊（等前一個 prefill）還是 prefill 本身的 GPU 跨度變長。
  - 若是後者，就證實「prefill 份額變小」；還可以直接測修法，例如 prefill 期間每 k 步讓出一步。
  - 注意：PFLOG 會讓 worker 同步自己的 event，對時序有一點影響。

## 未解問題 3：推論與現有證據——(d) 長短混合在 v1 下 PD 大輸（0 SU）

**資料：(d) round D，job 859387，同 job 四臂。**
- 門檻：512 token 的 TTFT 上限 139 ms（solo 19 ms × 7.5）；8192 token 的上限 1,102 ms（solo 147 ms × 7.5）；TPOT 上限 26.5 ms。

| 臂，rate | 512：TTFT p50／p90，不及格數 | 8192：TTFT p50／p90，不及格數 | TPOT 不及格 |
|--|--|--|--:|
| mixed4096，r6.5 | 39／114，**30**／486 | 181／263，0／114 | 0 |
| pd_prio_go，r6.5 | 47／**220**，**86**／486 | 209／382，0／114 | 0 |
| mixed4096＋E3，r5 | 35／87，22／474 | 180／244，0 | 0 |
| pd_prio_go＋E3，r5 | 50／159，58／474 | 202／336，0 | 0 |

**觀察【已證】。**
- **v1 不及格的全部是 512 token 的短 request 的 TTFT**。8192 的 request 一個都沒有不及格，TPOT 也沒有任何不及格。
- **短 request 是排在長 prefill 後面才不及格的**：
  - pd_prio_go 在 r6.5：不及格的短 request 有 **86% 在等待期間碰到某個 8192 request 完成**（也就是排在它的 prefill 後面）；及格的短 request 只有 12%。
  - mixed4096：50% 對 12%。
  - 送出時間用 seed 重建，duration 驗證差 ≤0.4 s。
- **讀碼【已證】**：
  - PD worker 用 SGLang 的 `get_new_batch_prefill` 組 batch（`multiplexing_mixin.update_split_prefill_batch`）。PD 臂是 `--chunked-prefill-size -1`，**8192 一次做完，不切 chunk**。
  - 每批上限 `max_prefill_tokens` 16,384，排序 `schedule_policy=fcfs`。
  - 我們的 PD 迴圈一次只允許一個 prefill 在途（`job is None` 才組新的）。
  - 所以短 prompt 一到，若前面正在做 8192（約 150～250 ms），就得等它整個做完，再加上自己這批。
  - mixed4096 每批只做 4,096 token 的 chunk，短 prompt 最多等一個 chunk。

**可行修法與預期效益（推論）。**
- **PD worker 內切 chunk**：例如每批最多 4,096 token，長 prompt 分多批做，每批之間重新排隊，讓短 prompt 插進來。
  - 預期：短 request 的等待上限從「整個 8192」降到「一個 chunk」，接近 mixed4096 的行為。
  - 若 86 個不及格裡的 74 個（排在長 prefill 後面的那些）大部分救回，r6.5 的 v1 達成率會從 0.86 升到約 0.95～0.98。交叉點可能從 5.45 移到 mixed 的 8.3 附近。
  - 代價：長 prompt 的 TTFT 變長，多幾次 kernel 啟動與合併；0.5.19 的 split prefill 要支援 chunked request，要讀碼確認。
- **短 prompt 優先**：組 batch 時依輸入長度排序（SJF），加 aging 上限避免長 prompt 餓死。
  - 預期效益和切 chunk 相近，但對「已經在跑的 8192」無效。所以只能縮短「排在長 prompt 後面的佇列」，不能縮短「長 prompt 正在執行」的那段。
- **雙 prefill 通道**（例如 P5 一類）：短 prompt 走另一條 stream，和長 prefill 並行。
  - 預期：短 prompt 幾乎不排隊；代價是兩個 prefill 互相干擾，實作最複雜。
- 建議先做切 chunk（加 SJF 很容易）。
- 最小實驗（未做，等核准）：
  - 先單卡 smoke：(d) 4／6.5 req/s，確認正確性與短 request TTFT。
  - 再做同 job 比較：pd_prio_go 原版、切 chunk 版、切 chunk＋SJF、mixed4096，(d) low＋v1 網格，4 卡約 25 分鐘。
  - 合計約 10＋85＝95 SU；另外要先寫碼（PD worker 的 chunk 上限與排序）。

### 實驗 A（job 863795，2 卡同 job，(a) 16 req/s 1,000 個 request，開 PFLOG）：TTFT 多出的那段是什麼

- 兩臂：sync 版（`VP_SPEC_SYNC=1`，不加 fence）與不 sync 版（延後釋放＋只等 schedule stream，`_kL_kJ`）。
- client 端 TTFT p50：sync 146 ms，不 sync 222 ms。
- server 端拆解（ms，mean／p50）：

| 段 | sync | 不 sync | 差 |
|--|--|--|--:|
| server TTFT（wq→merge） | 108.3／101.8 | 205.1／193.6 | +97 |
| 排隊（等唯一的 prefill 槽） | 24.8／19.4 | 57.8／48.0 | **+33** |
| 組 batch＋啟動 | 1.3 | 1.3 | 0 |
| 執行（worker 開始→GPU 做完，牆鐘） | 78.8／72.5 | 137.0／130.5 | **+58** |
| ├ 其中 prefill 的 GPU 跨度（CUDA event，每批） | 65.8 | 94.1 | +28 |
| └ 其中 GPU 開始前／完成後的等待（牆鐘−GPU 跨度） | 約 13 | 約 43 | **+30** |
| 合併等待（GPU 做完→合併） | 3.3 | 9.0 | +6 |
| 每批 token 數 | 3,451 | 4,528 | +31% |
| **prefill GPU 每 1k token** | **19.1** | **20.8** | **+9%** |

**判讀。**
- 【已證】**prefill kernel 本身只慢 9%**（19.1 對 20.8 ms／1k token）。「不 sync 時 prefill 分到的 GPU 份額大幅變少」這個推論**大致被推翻**。
- 【已證】多出來的約 97 ms 由三段組成：
  1. **prefill 在 GPU 上開始之前多等約 30 ms／批**（已證：牆鐘−GPU 跨度）。原因是推論：worker 記第一個 event 時，prefill stream 前面還排著「等 schedule stream」，這是 `_kJ` 的必要順序。
     - 不 sync 時 CPU 會跑在 GPU 前面，schedule stream 上累積了好幾步 decode 的 WAR 等待，所以 prefill 要等 decode 的整段 backlog。
     - sync 版每步都把 stream 清空，沒有 backlog。
  2. 每個 prefill 週期因此變長，**排隊 +33 ms**，batch 變大 31%，GPU 跨度跟著 +28 ms（其中 9% 是 kernel 變慢）。這是一個會自我放大的迴圈。
  3. 合併等待 +6 ms：decode 迴圈在 drafter prefill 與 decode 步之間比較晚才處理合併。
- fence2 版（857477）的 TTFT 和這版差不多（213 對 220 ms），因為它同樣讓 prefill 等 decode 端的 backlog。
- 【推論】要降低這段，不是把 prefill 份額調高，而是**讓 prefill 只等它真正依賴的那一點**。
  - 例如把延後釋放的 `torch.cat` 與 PD 的 KV 配置放到不帶 decode WAR 等待的 stream 上，或在產生 `free_pages` 的位置記一個只依賴那一筆 `cat` 的 event。
  - 這要再改碼、再做 smoke，這次沒做。

### 實驗 B：PD worker 內切 chunk＋短 prompt 優先（`src/pyhook36`；`_kV4096` 切 chunk、`_kO` 短 prompt 優先）

**實作。**
- `VP_PD_CHUNK=4096`：PD 迴圈開始時設 `scheduler.chunked_prefill_size=4096`。SGLang 的 `get_new_batch_prefill` 會把超過的 request 切成 chunk（`chunked_req`），下一次組 batch 時接續。
  - 合併時照原生 `get_next_batch_to_run` 的做法：`stash_chunked_request`（把已算好的 KV 記成 prefix），再 `filter_batch` 把還沒做完的 request 濾掉，不併進 decode。
  - result 處理在濾掉之前，所以 `inflight_middle_chunks` 的計數照原生走。
- `VP_PD_SJF=1`（短 prompt 優先，帶 aging）：
  - 組 batch 前，把等待佇列裡等超過 `VP_PD_SJF_AGE_MS`（500 ms）的 request 依 FCFS 放最前面，其餘依輸入長度由短到長排。
  - 若有長 request 的 chunk 還沒做完，而佇列裡有短 prompt（≤2048 token）：先把那個長 request「停放」，用一個 chunk 的 token 預算、不切 chunk，組一批只有短 prompt 的 batch，組完再接回去。
  - 長 request 累計停放超過 500 ms 就不再停放。

**smoke（job 863819，單卡）。**
- (c) 8192 token 的 prompt（每個切成 2 個 chunk）：logprob 探針 8 個 prompt、前 16 token，**與 mixed4096（同樣 4096 的 chunk）逐位元相同**（|Δlogprob|＝0）；solo 64／64 文字相同。**chunk 接續正確**。
- (c) 1 req/s：150 個 request 跑完（TTFT p50 187 ms，TPOT 5.21 ms）；solo TTFT 152 ms。
- (d) 4 req/s 開短 prompt 優先：300 個跑完，TTFT p50 39 ms。log：200 次 prefill 中有 39 批含 chunk、停放 10 次。
- 偵測器：decode 步還在跑時，row 重用 0 次。

**4 卡同 job（863923，(d) low＋v1 網格）。**

| SLO | mixed4096 | pd_prio_go | ＋chunk4096 | ＋chunk4096＋短 prompt 優先 |
|--|--:|--:|--:|--:|
| v1 @90% | **8.30** | 5.39 | 4.79 | 7.69（比 pd_prio_go +43%，比 mixed −7.3%） |
| v1 @99% | 3.12 | 1.00 | <1 | **4.00**（比 mixed +28%） |
| joint @90% | 2.09 | 4.02 | 4.04 | 4.09（三個 PD 臂打平） |
| joint @99% | 2.00 | 1.00 | <1 | **4.00** |
| Sarathi P99 ≤3·T_iter | **2.50** | <1 | 1.50 | 1.50 |
| Sarathi P99 ≤5·T_iter | 2.50 | 4.25 | 4.50 | 4.50 |

依輸入長度拆 TTFT（ms，p50／p90／p99；不及格數；`results/a0/ckd_by_length_863923.txt`）：

| 6.5 req/s | 512 token | 8192 token |
|--|--|--|
| mixed4096 | 38／111／280，31／486 | 177／257／391，0 |
| pd_prio_go | 47／214／549，86／486 | 210／394／573，0 |
| ＋chunk4096 | 48／254／576，101／486 | 247／436／639，0 |
| ＋chunk4096＋短 prompt 優先 | **48／117／187，26／486** | **271／509／892**，0 |

**判讀。**
- 【已證】**只切 chunk 反而變差**：v1 從 5.39 掉到 4.79，短 prompt 的 p90 從 214 升到 254 ms。
  - 原因（讀碼＋數據）：SGLang 組 batch 時會先接續還沒做完的長 request，再看佇列。所以短 prompt 還是要等長 request 的所有 chunk 做完，只是多了每個 chunk 的合併與啟動成本。
- 【已證】**切 chunk＋短 prompt 優先有效**：
  - v1 @90% 7.69，比原版 +43%，和 mixed4096 只差 7%；v1 @99% 是 4.00，**勝過 mixed 的 3.12**。
  - 6.5 req/s 時短 prompt 不及格從 86 降到 26 個，比 mixed 的 31 還少；短 prompt 的 p99 從 549 ms 降到 187 ms。
  - joint 與 Sarathi P99 ≤5·T_iter 維持 PD 的優勢（4.09、4.50），沒有被拉下來。
- 【已證】**長 prompt 的 TTFT 代價**：6.5 req/s 時 8192 token 的 p50／p90／p99 從 210／394／573 變成 271／509／892 ms（+29%／+29%／+56%）。
  - 6.5 req/s 以下都還在上限 1,102 ms 內。8 req/s 時 p99 1,127 ms，開始有 3／114 個不及格。
  - aging 500 ms 讓長 prompt 不會餓死，但高負載時尾端會逼近上限。
- 剩下的差距（v1 @90% 比 mixed 低 7%）推論來自 PD 一次只跑一個 prefill，以及問題 1 的 decode 干擾。

## 修 A：prefill 只等它依賴的配置更新（`src/pyhook37`，`_kI`＝`VP_PD_FENCE=4`；smoke 864209，單卡）

**做法。**
- 延後釋放的 KV page 改在一條 side stream 上做 `torch.cat`。輸入的 page-id tensor 都已完成：釋放時的 decode event 與 schedule stream 上的 event 兩者都完成才釋放，並對 side stream 做 `record_stream`。
- 做完記一個 event，schedule stream 與 PD prefill stream 都只等這個 event，不等整條 schedule stream。
- `free_pages`／`release_pages` 對兩邊 `record_stream`。切 chunk 時的 `stash_chunked_request` 改在 prefill stream 上做，因為下一個 chunk 在 prefill stream 上讀它。

**驗收。**
- (a) 8／16／20 req/s 與 (c) 4.5 req/s 都沒當掉；偵測器顯示 decode 步還在跑時重用 0 次。
- logprob：(a)(c) 各 8 個 prompt、前 16 token，與 `_kJ` 版逐位元相同。
- **GPU 開跑前的等待**（PFLOG，(a) 16 req/s，牆鐘−GPU 跨度）：**約 43 ms → 0.1 ms**。
- 但 GPU 跨度從 94 增加到 117 ms／批（每 1k token 20.8→21.9 ms）。prefill 提早開始，和更多 decode 重疊，kernel 跟著變慢。
- 淨效果：server 端 TTFT 平均 205→175 ms，client TTFT p50 222→191 ms（16 req/s）。
  - 20 req/s 反而是 497 對 403 ms（接近飽和，散布大；單次）。
- 判定：**通過**（開跑前等待明顯下降，正確性不變），收益中等。

**不符預期，停下：(c) 開「切 chunk＋短 prompt 優先」後 PD＋EAGLE3 的 TTFT 暴增。**
- (c) 4.5 req/s：TTFT p50／p90 是 **4,040／5,916 ms**，不切 chunk 的版本（859306）是 660／1,653 ms。輸出輸送量 1,046 對 1,117 tok/s，表示 prefill 容量不夠、佇列堆積。
- server log：切 chunk 後每個 prefill batch 只有 1 個 request、4,096 token；每個 8192 prompt 要兩輪。不切 chunk 時，一批最多可到 16,384 token。
- 推論：
  - chunk 預算 4,096 讓 PD prefill 的每一輪只能做 4,096 token，而每輪都有固定成本：合併、drafter prefill、event 等待、啟動。
  - (c) 全是 8192 prompt，這些成本變兩倍，又失去多 request 合批的效率，所以 prefill 容量下降。
  - B 在 (d) 也看到「只切 chunk」使 v1 從 5.39 掉到 4.79，方向一致。
- 因此「切 chunk 4096＋短 prompt 優先」**不適合直接設成所有 PD 臂的預設**，至少 (c) 會變差。全面重跑先不送，等決定。

## (c) 切 chunk 後 TTFT 暴增：推論與現有證據（0 SU）

**資料。**
- 864209 第 2 步：(c)，PD＋EAGLE3，`_kL_kI_kV4096_kO`。這一步沒開 PFLOG，只有 server log。
- 對照 859306：(c)，PD＋EAGLE3，`_kL_kJ`，不切 chunk。
- 兩者都是 4.5 req/s、300 個 request，取 r4.5 那段 69 s 的 server log（`Prefill batch`、`Decode batch`、drafter prefill 統計）。
- (a) 的 PFLOG（864209 第 1 步，`_kL_kI`，不切 chunk）拿來看每輪固定成本的組成。

**1. prefill 容量少了多少。**

| (c) 4.5 req/s | prefill 輪數 | 每輪 token | 每輪 request | prefill token/s | 需求 4.5×8,192 | 開始組批時佇列長度 p50／max |
|--|--:|--:|--:|--:|--:|--|
| 不切 chunk（859306） | 184（2.7／s） | 13,089 | 1.60 | **35,074（需求的 95%）** | 36,864 | 2／9 |
| 切 chunk 4096（864209） | 551（8.0／s） | 4,096 | 1.00 | **32,867（需求的 89%）** | 36,864 | 17／29 |

- 【已證】兩個版本的 prefill 輸送量**都低於需求**。不切 chunk 也只有 95%，所以那時 TTFT 已經在爬升（p50 660 ms、p90 1.65 s）。
- 切 chunk 後再少約 6%，缺口從每秒 1.8k token 變成 4.0k token。69 秒累積約 27 萬 token，約 33 個 request 的積壓，所以 TTFT 到好幾秒。
- 【推論】**4.5 req/s 已經貼在 (c) 的 prefill 容量上**。容量少幾個百分點，排隊就會非線性暴增。「0.66 → 4 秒」的倍數主要來自這個排隊效應，不是 chunk 本身慢了 6 倍。
- **每輪時間模型**（假設兩版每 token 的 GPU 成本相同，prefill 一直有工作）：每輪 T＝f＋c·n。
  - 不切 chunk：375 ms／13,089 token；切 chunk：125 ms／4,096 token。
  - 解得 **c≈27.8 µs／token、f≈11 ms／輪**。
  - 切 chunk 後每秒 8 輪，固定成本占 9%；不切時每秒 2.7 輪，只占 3%。容量差約 6%，與實測一致。

**2. 固定成本哪一段最大。**
- 【已證，(a) PFLOG，同一個 hook】每輪的固定部分：
  - 組批＋啟動 1.3 ms；GPU 開跑前等待 0.1 ms；
  - **GPU 做完到合併的等待 9.1 ms**，最大。
  - 合計約 10.5 ms，和上面解出的 f≈11 ms 相符。
- 【已證】drafter 在 decode stream 上的 prefill **與 token 數成正比，不隨 chunk 數倍增**：4,096 token 2.35 ms，16,375 token 7.65 ms。
  - 每個 8192 prompt 切兩輪，總共約 4.7 ms；不切時約 3.8 ms，只多約 20%。
  - 它是合併等待的一部分，但不是主因。

**3. 第二個 chunk 有沒有額外空窗。**
- 【已證，讀碼】我們的 PD 迴圈一次只允許一個 prefill 在途：`job is None` 才組新的 batch。`job` 要等上一個 batch 的 GPU 完成、decode 迴圈在下一輪注意到、做完合併，才會清空。
  - 合併包含 drafter prefill、relay、`stash_chunked_request`、`filter_batch`。
- 所以**第二個 chunk 一定要等第一個 chunk 合併完才會組批、送出**。兩輪之間的空窗就是上面的「做完到合併 9 ms＋組批啟動 1.3 ms」。這段時間 prefill stream 是空的。
  - 【推論】decode 迴圈每輪只檢查一次 prefill 是否完成，所以空窗最長可到一個 decode 步。
- chunk 越多，這段空窗越多：每個 8192 prompt 從 1 次變 2 次；多 request 合批時原本每批只付一次，現在每個 request 都要付。

**4. 為什麼每批只有 1 個 request、4,096 token。**
- 【已證，讀碼＋log】這是 **chunk 預算本身**造成的，和短 prompt 優先或 aging 無關。
  - SGLang 的 `PrefillAdder` 用 `chunked_prefill_size=4096` 當每批的 token 上限（`rem_chunk_tokens`）。
  - (c) 的每個 prompt 都是 8192：第一輪被截成 4096 就把預算用完；下一輪先接續這個 request 的剩下 4096（`add_chunked_req`），預算又用完。
  - 所以每批固定只有 1 個 request。
  - 短 prompt 優先在 (c) 沒有作用：log 的停放次數 parks＝0，佇列裡沒有 ≤2048 的 prompt。
- 不切 chunk 時，每批上限是 `max_prefill_tokens`＝16,384，平均 1.6 個 request 合批（每批 13,089 token）。**切 chunk 讓 PD 每批的 token 上限從 16,384 降到 4,096**，這是固定成本被放大的直接原因。

**5. 能不能把「新等待方式」和「切 chunk」分開。**
- 現有資料**不能完全分開**。(c) 的兩次分別是「J＋不切」與「I＋切」，同時換了兩樣，也不在同一個節點。
- 間接證據【推論】：
  - (a) 只換等待方式（J→I，不切 chunk），server 端 TTFT 從 205 降到 175 ms，GPU 開跑前等待從 43 降到 0.1 ms。等待方式本身是改善。
  - 每 1k token 的 GPU 時間多 5%（20.8→21.9 ms）。如果 (c) 也一樣，會讓 c 變大，但這對兩種切法是同一個方向的影響。
  - 所以 (c) 容量少的 6%，主要來源推論是切 chunk 的每輪固定成本。
- **最小對照實驗（未做，等核准）**：(c)，同 job 同節點，全部用 `_kL_kI`，開 PFLOG，4／4.5 req/s 各 300 個 request：
  - 臂 1：不切 chunk；臂 2：切 chunk 4096。
  - 臂 3（可選）：chunk 上限 8192，並讓每批上限維持 16,384。在 (c) 等於不切，但長短混合時可以切掉超過 8192 的部分。這是要驗證「選項 2」不會傷 (c)。
  - 2 臂約 2 卡×15 分鐘，約 25 SU；3 臂約 38 SU。
  - 它回答：(c) 容量差多少是切 chunk、多少是等待方式；PFLOG 直接給每輪的合併等待與空窗。

**對預設的含意（推論）。**
- 切 chunk 會把 PD 每批的上限從 16,384 降到 chunk 大小，還增加每輪 10～11 ms 的固定成本。在接近容量的單一長度負載（(c)）會傷容量。
- 比較安全的做法有兩個：
  - chunk 只用來「讓位給短 prompt」：只有佇列裡真的有短 prompt 在等時才切，否則照 16,384 的預算合批（選項 3）；
  - 或先把每輪的固定成本降下來：decode 迴圈更早注意到 prefill 完成，或允許下一個 chunk 不必等上一個合併完就先送出。

## pyhook38：自適應切 chunk＋中間 chunk 不等合併（smoke＋對照 866365，4 卡同 job；(d) 新版臂重跑 866397，單卡）——沒過，停下

**實作。**
- `VP_PD_ADAPT=1`：組批時，若佇列裡有 ≤2048 token 的 request 在等（等待門檻 0 ms），才用 chunk 4096 並開短 prompt 優先；否則照每批 16,384 token 合批、不切。
  - 修過一個 bug（866365 g3）：有還沒做完的 chunked request 時，chunk 上限不能設成 None，要用 16,384。
- `VP_PD_PIPE=1`：如果某一批只有那個還沒做完的 chunked request（純中間 chunk），worker 送完它的 kernel 之後，立刻 stash，並組下一塊放上同一條 prefill stream。
  - 那一批移到 `mid_q`，等 GPU 做完才依序處理（含 EAGLE 的 drafter prefill），不併入 decode。
  - 一般 batch 的合併要等 `mid_q` 清空，順序不亂。

**(c) PD＋EAGLE3（同 job，開 PFLOG，300 個 request）。**

| TTFT p50 | 4 req/s | 4.5 req/s |
|--|--:|--:|
| 新等待方式＋不切 | 426 | 631 |
| 新等待方式＋切 4096 | 1,242 | 2,386 |
| 新版（自適應＋不等合併） | 442 | 709 |

- 【已證】新版在 (c) 不會切：log 顯示 chunk 批數 0，自適應 on／off＝2／80 萬次，所以等於不切。
  - TTFT 比「不切」高 4%／12%。兩臂程式路徑相同，只差每次組批掃描佇列與偵測器（`_kC`）的 CPU 成本；推論屬於接近容量時的散布，但沒有重複趟可以確認。
- 【已證】正確性：logprob 8 個 prompt、前 16 token，與「不切」逐位元相同；solo 64／64 相同；偵測器在 decode 步還在跑時重用 0 次。

**(d) 6.5 req/s（新版 866397，與 B 的 863923 不同 job、不同節點）。**

| | 512：TTFT p50／p90／p99，不及格 | 8192：p50／p90／p99 | v1 達成率（估） |
|--|--|--|--:|
| B：pd_prio_go 原版 | 47／214／549，86／486 | 210／394／573 | 0.857 |
| B：切 chunk＋短 prompt 優先 | 48／117／187，**26**／486 | 271／509／892 | 0.957 |
| B：mixed4096 | 38／111／280，31／486 | 177／257／391 | 0.948 |
| **新版（自適應＋不等合併）** | 47／143／280，**54**／485 | 217／452／616 | **0.910** |

- 【已證】新版救回原版與 B 之間約一半的差距（不及格 86→54，B 是 26），但**沒有接近 B**。驗收不過。
- log：600 次 prefill 中 chunk 批 41、停放 16、管線化的中間 chunk 只有 1 次。
- 推論原因：
  - 自適應只看「組批當下」佇列裡有沒有短 prompt。8192 的 request 開始 prefill 時若剛好沒有短 prompt 在等，就整個不切。之後才到的短 prompt 只能等它做完（約 200 ms），不能插隊。
  - B 是長 prompt 一律切，所以短 prompt 最多等一個 chunk。
  - 短 prompt 的到達無法預知，這是規則本身的限制，不是實作錯誤。
  - 新版臂另外開了 PFLOG（worker 每批同步一次）與偵測器，B 的臂沒有；也不是同 job。對短 prompt TTFT 的影響推論是小的，但沒有分開。
- 依指示：**沒過，停下，不送全面重跑**。
- 可行的下一步（未做）：
  - 長 prompt 一律切，但只在 prefill 佇列短（容量沒吃滿）時才切：(c) 在容量邊緣時佇列長、不切；(d) 平常佇列短、照切。
  - 或依「最近 N 秒有沒有短 prompt 到達」決定。
  - 或把 chunk 加大（例如 6,144）來減少每輪固定成本。

## pyhook39：長 prompt 預設切 chunk，佇列長時改回整批（smoke 866805 2 卡＋(c) 重跑 866824 單卡）——(d) 過、(c) 沒過，停下

**規則（`VP_PD_ADAPT=2`）。**
- 組批時算等待中的 prefill token 總數（輸入長度減去 prefix）。
  - < 32,768（2×16,384）：chunk 4096＋短 prompt 優先（aging 500 ms）；
  - ≥ 32,768：不切，每批 16,384 token 合批。
- 每批記錄是哪一種模式。保留「中間 chunk 不等合併」。
- 選這個門檻而不是「最近 2 秒忙碌率」，是因為它在組批當下就能算，不需要另外量時間，比較穩。

**修了一個 bug（866805 g0，(c) 暖機就當掉）。**
- 中間 chunk 的 EAGLE drafter prefill 在主 thread 上以 eager 跑，用的是全域 forward context。
- 中間 chunk 不等合併之後，它可能和下一個 chunk 的 prefill worker 同時執行。worker 的 breakable prefill graph 裡，radix attention 讀到的 `forward_batch` 變成 None。
- 修法：只有在沒有 worker 正在送 kernel 時，才處理 `mid_q` 的 entry。(c) 用 866824 重跑。

**結果（都開 PFLOG）。**

| | 結果 | 對照 |
|--|--|--|
| (d) 6.5 req/s，pd_prio_go（866805 g1） | 512 token：TTFT p50／p90／p99 47／121／242，**不及格 25／485**；8192：288／569／738，不及格 0；v1 達成率約 0.958 | B 的切 chunk＋短 prompt 優先：26／486，0.957 |
| (c) PD＋E3，TTFT p50（866824） | 4 req/s **785 ms**；4.5 req/s **1,225 ms** | 866365 不切：426／631；866365 一律切：1,242／2,386 |

- 【已證】(d) **過**：短 prompt 不及格數與 B 相同（25 對 26），v1 達成率 0.958 對 0.957。
  - log：600 批中 593 批切 chunk 模式、7 批整批模式；中間 chunk 有 107 次管線化。
  - 長 prompt 的 TTFT 代價與 B 相近：p50 288 對 271 ms，p99 738 對 892 ms。
- 【已證】(c) **沒過**：比「不切」差約 1.8～1.9 倍（不同 job、不同節點的對照），只比一律切好。
  - log：800 批中 **711 批切 chunk 模式、89 批整批模式**。門檻 32,768 token（4 個 8192 request）太高，大部分時間佇列沒那麼長，所以還是在切。
  - 推論：(c) 在 4～4.5 req/s 時，佇列平常約 2～4 個 request。容量已經受限，但還沒到門檻，切 chunk 的固定成本照樣吃掉容量。
- 【已證】正確性：(c) logprob 與不切逐位元相同；solo 64／64 相同；兩臂偵測器 0 重用。
- 依指示：停下，不送全面重跑。
- 可調的下一步（未做）：
  - 門檻降到 16,384（2 個 8192）或 8,192；
  - 改用「最近 2 秒 prefill 忙碌率 ≥ 90%」；
  - 或兩個條件取或：任一成立就不切。
  - (d) 在 6.5 req/s 的佇列是否也會越過較低的門檻、因而失去切 chunk 的好處，要一起測。

## pyhook40：最近 2 秒有短 prompt 到達、且佇列 < 32,768 token 時才切 chunk（smoke 866873，2 卡同 job，開 PFLOG）——(c) 過，(d) 接近

**規則（`VP_PD_ADAPT=3`）。**
- 組批時，從等待佇列更新「最近一個 ≤2048 token 的 request 進入佇列的時間」。
- 若它在 2 秒內，而且等待中的 prefill token < 32,768：切 4096＋短 prompt 優先；否則每批 16,384 合批、不切。
- 這只用來判斷「現在是不是長短混合的負載」，不用來預測下一個 request。
- 每批的判斷依據記在 `<arm>.adapt.csv`：模式、最近短 prompt 距今幾秒、佇列 token 數、批大小。
- 保留中間 chunk 不等合併，以及 drafter 全域狀態的修正。

**(c) PD＋EAGLE3（g0：同一張卡先跑「不切」再跑新版；各 300 個 request）。**

| TTFT p50／p90／p99（ms） | 4 req/s | 4.5 req/s |
|--|--|--|
| 不切 | 462／1,159／1,630 | 847／1,999／2,707 |
| pyhook40 | 461／1,148／1,642 | 809／1,984／2,797 |

- 【已證】**不比不切差**。差距都在 ±5% 內，p99 4.5 req/s 是 +3%。
- **切 chunk 的批數＝0**：log 顯示 400 次 prefill 中 chunk 批 0，判斷記錄 510 次中 507 次是整批。另外 3 次判成切 chunk，但都是 logprob 探針與 generate 檢查的短 prompt，沒有真的切。
- 正確性：logprob 前 16 token 與「不切」逐位元相同；solo 64／64 相同；偵測器 0 重用。

**(d) 6.5 req/s，pd_prio_go（g1）。**
- 512 token：TTFT p50／p90／p99 48／129／226，**不及格 31／485**。8192 token：295／577／783，不及格 0。v1 達成率約 0.948。
- 對照（不同 job）：B 的切 chunk＋短 prompt 優先 26／486（0.957）、pyhook39 25／485（0.958）、mixed4096 31／486、原版 86／486。
- log：600 批中 584 批切 chunk 模式、16 批整批；中間 chunk 管線化 100 次；停放 53 次；0 重用。
- 【推論】比 B 多 5 個不及格。可能是「2 秒內沒有短 prompt」時判成整批，那段期間到的 8192 不切，之後到的短 prompt 得等它做完。這個量級在單次量測的散布內，沒有重複趟可以確認。
- 判定：(c) 過；(d) 接近 B，比原版好很多，與 mixed4096 相同。

**SU**：866873 約 33 SU。

## FINAL 輪（866940／866941／866942／866970，pyhook40 T＝5 s）：結果與兩個不符預期處

- 總表與各家族勝者見 `pd/SCENARIOS.md` 的 FINAL 節，以及 `results/a0/final_summary.md`。
- 正確性：PD 臂 solo 64／64 與同 job 的 colocate 臂相同；偵測器 0 重用。
- **不符預期 1：(d) 的短 prompt 救回比 smoke 少。**
  - 6.5 req/s pd_prio_go 不及格 58／486（smoke 866873 是 31，B 是 26），v1 @90% 6.88（B 7.69）。
  - 【推論】中間 chunk 不等合併時，下一塊在上一塊的 CPU 送出完就立刻組批（沒開 PFLOG，worker 不等 GPU）。長 prompt 的兩塊因此連續排上 prefill stream，之後才到的短 prompt 插不進去，抵銷了短 prompt 優先。
  - smoke 開了 PFLOG，worker 要等 GPU 完成才算 done，等於沒有管線化，所以沒有出現。
  - 可驗證的修法：佇列有短 prompt 時不管線化，或乾脆關掉「中間 chunk 不等合併」。在 pyhook40 下，(c) 本來就不切，管線化在 (c) 沒有用。
- **不符預期 2：(a)(b) 幾乎每批都判成切 chunk 模式。**
  - (a) 99.8%、(b) 100%，因為 2,045 與 512 token 都算「短」。沒有 request 真的被切，但每批上限從 16,384 降到 4,096。
  - (a) pd_prio_go 12.08，round D 是 12.70（−4.9%；mixed 兩輪 15.49／15.48）；(b) 沒有差別。
  - 【推論】「長短混合」的判斷應同時要求最近有長 prompt（例如 >4,096），只有短 prompt 時不該進切 chunk 模式。
- 依指示：這兩點停下回報，沒有修，也沒有重跑。

## pyhook41：兩個修正（smoke 869706，單卡，關 PFLOG，開偵測器與 logprob 探針）——通過

**修正。**
- (ii) 「長短混合」要求最近 5 秒內**同時**出現過 ≤2048 與 >4096 token 的 prompt（`VP_PD_ADAPT=4`）。只有短 prompt 時不進切 chunk 模式，維持每批 16,384。
- (i) 中間 chunk 提早送出的條件改成：**該 chunk 的 GPU 已做完**，且佇列裡**沒有**短 prompt 在等。
  - 否則走一般合併，讓短 prompt 在下一塊之前停放進來。
  - 這樣執行期間到達的短 prompt 也看得到；仍然省掉合併本身（drafter prefill、結果處理）的等待。
  - 選擇理由：只在送出當下檢查佇列（不等 GPU）時，執行期間才到的短 prompt 一樣插不進去，等於沒修。

**結果。**
- (d) 6.5 req/s，pd_prio_go：512 token 不及格 **28／485**（目標 25～31），p50／p90／p99 48／124／208 ms；8192 token 300／570／796 ms，不及格 0；v1 達成率約 0.953。
  - 600 次 prefill 中 143 批含 chunk、停放 57 次、提早送出 71 次。判斷 694 次切 chunk 模式、62 次整批。
- (a) 13 req/s，pd_prio_go：判斷 **724 次全部整批**（切 chunk 模式 0%）。
  - TTFT p50／p90 是 146／259 ms：round D（859347）161／302；pyhook40 FINAL（866940）166／682。**回到 round D 以上的水準**。
- (c) 4.5 req/s，PD＋E3：TTFT p50 597 ms；同版不切的對照 866873 是 847（866365 是 631）。**沒有退步**，切 chunk 批數 0。
- 正確性：
  - (a) logprob 與延後釋放版（858934）逐位元相同；(c) logprob 與不切版（866873）逐位元相同，solo 64／64 相同。
  - 三段偵測器都是 0 重用。
- 依核准：重跑 (a)(d) 四臂同 job（869840／869841）。

## FINAL v2（869840 (a)、869841 (d)，pyhook41）

- 結果見 SCENARIOS 的 FINAL v2 節。
  - (a)：pd_prio_go 12.87（FINAL 是 12.08，round D 12.70）；PD＋E3 13.83（FINAL 11.31）。切 chunk 模式 0%。
  - (d)：PD＋E3 7.72（FINAL 6.50），v1 @99% 3.60，mixed 是 1.00。
- **意外**：兩個 job 被排到同一節點，伺服器 port 是 `31000+RANDOM%2000`，剛好都選到 31383。
  - (a) g1 的 mixed4096＋EAGLE3 綁 port 失敗（server log `Errno 98`）；它的 bench 一直打到 (d) g2 的 pd_prio_go server（server_info 是 pdmux 設定，可證）。
  - 兩格作廢。全庫搜過 `Errno 98`，只有這一次。
- 修正：`jsrv40.job.sh` 的 port＝20000＋(job id mod 2000)×20＋GPU slot×5，並確認 PORT..PORT+4 都空著才用。
- 待補：(a) mixed4096＋EAGLE3 與 (d) pd_prio_go 兩格，最好在同 job 同節點重跑。

## A4：跨 phase 共用權重 tile 可行性 microbench（2026-12-01；job 891167、891244、891333、891391、891568、891593、891717；單卡、billing=4，合計約 7.2 SU）

**問題。** ARCH_PLAN 的 A4：decode 與 prefill 在不同 CTA、不同 SM，decode 讀進來的 MoE 權重 tile 用 TMA multicast 順便送給同 cluster 裡做同一個 expert 的 prefill CTA，decode 不等 prefill（try-wait）。值不值得花幾天做完整版。

### 結論

1. **上限存在，用真實 fused_moe 量。【已證：M＞S；推論：原因是少讀權重（沒有「expert 不重疊的混批次」對照）】** MoE-only，decode 40 SM（M=128，真實路由，112 個 expert）與 prefill 92 SM（M=2048，128 個 expert）並行＝S，對照把兩邊的列接成一次 fused_moe＝M（權重讀一次）。效率 E 由 1.096 升到 1.276（**+16.5%**），3 次散布 <0.2%。代價是 decode 每層由 0.338 ms 變成 0.470 ms（**+39%**），因為 decode 要等整個混批次做完。
2. **multicast 本身可行。【已證】** cluster 版在 decode 等 prefill 時（lock），每個 W tile 都經 multicast 送到（catch 100%），DRAM 讀量 330–334 MB，與 M 的 330 MB 相同；S 是 633 MB（−48%）。輸出與單跑版逐位元相同。
3. **但省下的 DRAM 位元組只由「兩邊是否同步前進」決定，與用不用 multicast 無關。【已證：單次 launch 的 ncu＋無 multicast 對照（891717）】**
   - 對照臂 `lockL`：與 lock2 同樣的同步節奏，但不 multicast，decode 送出每個 tile 後 prefill 自己再讀一次。讀量 331／334／330 MB（K＝2／3／4），與 multicast 的 lock2（334）和 M（330）相同。同步走時，L2 就把 prefill 的讀取全接住了。
   - decode 自由跑、prefill 自己讀（ctl）：583–612 MB，只拿到 M 省量的 7–17%。decode 跑得比 prefill 快，兩者很快就不在同一個 tile 上，L2 也接不到。
   - nowait（decode 不等，prefill 只在 decode 剛好走到它要的 tile 時接 multicast）：K＝2 時 multicast 只接到 0.7%，589 MB。
   - K＝3、4 的 nowait，decode 被每 tile 的交握拖慢到接近 prefill 的步調（decode 447／703 µs，ctl 是 250／339 µs）。891717 的 ncu 只量一次計時 launch，印出的 catch 就是被量的那次：C3_nowait catch 0.5%～0.6%，讀量 334 MB；C4_nowait catch 21%，330 MB。
   - 換句話說：同步了，L2 就把位元組省完；不同步，multicast 也接不到。multicast／DSM 相對「讓兩邊同步走、各自讀」沒有額外的 DRAM 收益。
   - multicast 唯一多出的是時間：同步節奏下 lock2 比 lockL 快 6%／7%／9%（641 vs 684、688 vs 738、775 vs 853 µs）。【推論】省的是 L2→SM 的重複傳送與 TMA 發送。這仍遠不及 M（324 µs）。
4. **C 比 M 慢，分兩部分。【已證：本 microbench 的合成 kernel】**
   - lock 版每次迭代 580–909 µs（lock2，CUTLASS 式 pipeline：639–774 µs），M 是 324 µs，慢 1.8–2.8 倍。decode 的完成時間＝整個迭代，比 S 慢 +169%～+323%；prefill 也比 S 慢 +52%～+138%。
   - (a) cluster 幾何：完全不同步的 ctl，prefill 就已經要 488–516 µs（M 324）。原因是能同時駐留的 cluster 只蓋到 110–120 SM，其中 1/(K+1) 是只有 16 列的 decode CTA，prefill 只剩 78–90 SM。
   - (b) 同步本身：在 ctl 之上再加 +16%／+37%／+49%（K＝2／3／4，取 lock 與 lock2 較快者的迭代時間對 ctl）。【推論】每個 tile 都要等 cluster 內最慢的 rank 放出 slot，multicast 也要等最慢的目的端，每 tile 約多 0.3 µs。
5. **判定：不建議做完整版。** A4 最好的情況就是 M 的位置：位元組一樣、decode 一樣被 prefill 綁住。而 M 用現成的 fused_moe 把 decode 與 prefill 的列接成一次呼叫就做得到（gate 1 的 M 臂），不需要新 kernel。【推論】「decode 不等」與「共用 tile」互斥：要共用就得同時消費同一個 tile，兩邊的速度就被綁在一起。

### 方法

**gate 1（891167 hgpn021）：真實 kernel 的 M 對 S 空間。**
- `src/pd/x3_graphpd.py` 新增 `X3G_MOE_ONLY=1`（每個 phase 的「layer」只剩 fused_moe）與 `mix132` 臂（prefill 2048 列＋decode 128 列一次 fused_moe，路由直接接起來）。預設行為不變。
- 沿用 X3（續八）A 的 graph-per-partition 量法：decode 0–4 組（40 SM）、prefill 5 組到餘數（92 SM），各自在分區 stream 上 capture；每臂 8 s，6 臂交錯 3 輪。job script `jobs/zk1.job.sh`。
- E 的定義同續八 A：S 是 t_dec132／span_dec＋t_pre132／span_pre；M 是 (t_dec132＋t_pre132)／span_mix。

**A4 原型（`src/pd/a4_share.cu`，sm_90a）。**
- 一層 MoE 的 w13 GEMM：96 個 expert，每個 W 是 [1536×2048] FP8 e4m3（3.15 MB），共 302 MB，遠大於 L2。
- decode 每個 expert 8 列（補到 16），prefill 每個 expert 128 列，兩邊用同一批 expert（重疊 100%，是共用的上限）。
- 工作單位＝(expert, 128 欄)，16 個 [128×128] FP8 tile，TMA 2D、128B swizzle、6 段 ring。
- 計算是真的 FP8 tensor core：`mma.sync.m16n8k32.e4m3`、fp32 累加、bf16 輸出。沒有 block scale（簡化；每個 k-tile 多一次乘法，不影響位元組）。
- 臂：
  - `D132`／`P132`：decode／prefill 單跑整卡。
  - `M132`：一個 CTA 做 128＋8 列（補到 144），權重讀一次。
  - `Dg`／`Pg`：各自在 green context 單跑。DG＝4 是 decode 32 SM、prefill 100 SM；DG＝5 是 40／92。
  - `S_dis`：兩個分區並行，prefill 讀另一份權重，等於不同層，L2 不會共用，代表現況。
  - `S_ali`：兩個分區並行，讀同一份權重、同時開始。
  - `C<K>_*`：cluster＝1 個 decode CTA＋K 個 prefill CTA，prefill 列平分給 K 個 CTA（K＝2／3／4 時每個 64／48／32 列），三者在同一批單位上同順序前進。
    - `ctl`：不 multicast，prefill 自己讀。
    - `nowait`：prefill 以 slot 為單位預先登記「我要第 seq 個 tile」；decode 送到 seq 時用 CAS 認領，multicast 給有登記的 rank。decode 已經過了，prefill 就自己讀；decode 永遠不等。
    - `lock`：decode 等所有 prefill rank 登記才送。
    - `lock2`：CUTLASS 式，每個 rank 的 consumer warp 直接 remote arrive 到 decode CTA 的 empty barrier。
- 量法：
  - 每臂連續 launch 1.5 s，讓功耗到穩態。每次 launch 每個 CTA 記 globaltimer 起訖，取中間 60% 時間窗內各次的中位數。3 輪交錯，同一 job 同一節點（891593 hgpn041）。
  - nvidia-smi 每 200 ms 取樣時脈與功耗。
  - 位元組：ncu `--replay-mode application --cache-control none`，每臂量一次 launch（跳過暖機兩次）。S 是兩個 kernel 各量一次再相加（ncu 會序列化），所以 `S_ali` 的 L2 共用量不出來。
- 正確性：
  - 主機端逐元素驗 400 個樣本（FP8 解碼後 fp64 加總），相對誤差 ≤3.8e-3。
  - 每臂最後一次 launch 的輸出與整卡單跑版逐位元比較（k 順序相同，應完全一致），全部通過（891593：0 個 BAD）。

**途中修掉的 bug：跨 proxy 的 WAR。【已證】**
- 891244／891333 的 `ctl` 臂偶爾有 prefill 輸出不對。診斷（891391）：永遠是 warp 0、最後幾個 m-tile、差值不是整個 k-tile 的貢獻。
- 原因【推論】：consumer 用 ldmatrix（generic proxy）讀完 slot 就 arrive empty，producer 的 TMA（async proxy）隨即覆寫，最後幾個 ldmatrix 讀到新資料。只在有 register spill 的 build（k_clu<3>／<4>）出現，與 spill 的關聯沒有驗證。
- 修法：arrive 前加 `fence.proxy.async.shared::cta`，ldmatrix 的 asm 加 memory clobber。891568 同 job A/B：有 fence 的 build 42 次 0 錯；沒有的 13 臂出錯。
- 寫 TMA＋ldmatrix 的 mbarrier pipeline 時要記得這一點。【推論】CUTLASS 的 wgmma 版不需要，因為 wgmma 本身走 async proxy。

**交握的演進。**
- v1：prefill 每個 tile 用 remote atomic 同步等 decode。
- v2：只拿掉 release。
- v3：每 slot 一個登記字；decode 端用本地 CAS 認領，用 remote store 回信與發進度；prefill 落後時不登記、直接自己讀；只有 race 時才用 remote CAS 取消。
- v1／v2 的 nowait 被交握序列化（prefill 每 tile 約 1.5 µs）；v3 的 prefill 回到自己的計算節奏。下表是 v3＋fence。

### gate 1：真實 fused_moe（891167 hgpn021，每臂 8 s，3 輪）

| 臂 | decode ms／層 | prefill ms／層 | E | SM MHz（中位） | 功耗 W |
|--|--:|--:|--:|--:|--:|
| decode 40 SM 單跑 | 0.250 | — | — | 1,980 | 480 |
| prefill 92 SM 單跑 | — | 0.537 | — | 1,965 | 692 |
| **S**：40＋92 並行 | 0.338 | 0.700 | **1.096** | 1,590 | 695 |
| decode 132 單跑 | 0.155 | — | — | 1,980 | 673 |
| prefill 132 單跑 | — | 0.444 | — | 1,725 | 694 |
| **M**：一次 fused_moe（2048＋128 列） | 0.470（＝混批次一次） | 0.470 | **1.276** | 1,710 | 694 |

- expert 載入次數：S 是 112＋128＝240 個，M 是 128 個（聯集）。
- S 與 M 都貼著約 695 W 的功耗上限；M 的時脈較高（1,710 vs 1,590 MHz）。

### A4 原型（891593 hgpn041；每臂 1.5 s × 3 輪的中位數；括號是 3 輪的全距）

| 臂 | decode 完成 µs | prefill 完成 µs | 迭代 µs | E | DRAM 讀 MB | multicast catch | SM MHz | W |
|--|--:|--:|--:|--:|--:|--:|--:|--:|
| D132 | 78.0 (0.2) | — | 81.0 | — | 305 | | 1,980 | 611 |
| P132 | — | 280.1 (0.1) | 283.2 | — | 327 | | 1,980 | 624 |
| **M132** | 320.8 (0.2) | ＝ | 323.9 | **1.124** | **330** | | 1,980 | 593 |
| Dg（32 SM） | 207.8 (0.3) | — | 210.9 | — | 305 | | 1,980 | 427 |
| Pg（100 SM） | — | 370.4 (0.4) | 373.5 | — | 327 | | 1,980 | 475 |
| **S_dis** | 213.7 (0.6) | 379.7 (6.9) | 218.7／383.9 | **1.108** | **633**（兩個單跑相加） | | 1,965 | 656 |
| S_ali | 214.0 (2.0) | 379.7 (7.8) | 218.8／384.3 | 1.107 | — | | 1,950 | 690 |
| C2_ctl | 186.0 (0.1) | 496.8 (0.1) | 500.9 | 0.727 | 612 | 0% | 1,980 | 489 |
| C2_nowait | 300.9 (0.2) | 495.8 (0.2) | 500.0 | 0.728 | 589 | 0.7% | 1,980 | 534 |
| C2_lock | 574.0 (0.0) | 576.0 (0.0) | 580.5 | 0.627 | 331 | 100% | 1,980 | 449 |
| C2_lock2 | 628.9 (0.2) | 634.9 (0.2) | 639.1 | 0.570 | 331 | 100% | 1,980 | 452 |
| C3_ctl | 250.1 (0.3) | 487.9 (0.2) | 491.8 | 0.741 | 603 | 0% | 1,980 | 548 |
| C3_nowait | 446.9 (0.6) | 488.5 (0.3) | 492.5 | 0.739 | 376 | 1.0% | 1,980 | 550 |
| C3_lock | 668.5 (1.1) | 669.6 (1.1) | 674.1 | 0.540 | 334 | 100% | 1,980 | 427 |
| C3_lock2 | 678.1 (1.5) | 682.6 (1.4) | 686.7 | 0.530 | 334 | 100% | 1,980 | 395 |
| C4_ctl | 338.8 (0.7) | 515.8 (1.1) | 520.1 | 0.700 | 583 | 0% | 1,980 | 510 |
| C4_nowait | 702.6 (0.1) | 707.0 (0.1) | 711.2 | 0.512 | 330 | 19% | 1,980 | 447 |
| C4_lock | 903.6 (0.1) | 905.2 (0.0) | 909.3 | 0.400 | 330 | 100% | 1,980 | 355 |
| C4_lock2 | 766.6 (0.3) | 770.0 (0.3) | 774.1 | 0.470 | 330 | 100% | 1,980 | 374 |

- DG＝5（decode 40／prefill 92）的 S：S_dis decode 174.8、prefill 412.4 µs，E 1.129；S_ali 1.132。
- cluster 能同時駐留的數量：1＋2 是 39 個（117 SM），1＋3 是 30 個（120 SM），1＋4 是 22 個（110 SM）。所以 C 的 decode 分到 39／30／22 SM，prefill 分到 78／90／88 SM。
- catch＝prefill tile 中經 multicast 收到的比例（其餘自己讀）。
- 檔案：`results/a4/zk6_891593/`（full_dg4.csv、s_dg5.csv、ncu_*.csv、gpu.csv）；表由 `src/pd/a4_an.py` 產生。

**無 multicast 對照（891717 hgpn043；持續負載 3 輪；ncu 只量 1 次計時 launch、3 次）。**

| 臂 | decode 完成 µs | prefill 完成 µs | 迭代 µs | DRAM 讀 MB（3 次） | multicast catch（被量的那次） |
|--|--:|--:|--:|--:|--:|
| M132 | 320.8 | ＝ | 324.0 | 330／330／330 | — |
| S_dis | 215.8 | 381.2 | 219.3／384.9 | （891593：633） | — |
| C3_ctl | 267.3 | 491.2 | 495.3 | 600／600／600 | 0% |
| C2_nowait | 317.9 | 502.6 | 506.7 | 586／586／586 | 0.5% |
| C3_nowait | 464.7 | 488.4 | 492.4 | 334／334／334 | 0.5%～0.6% |
| C4_nowait | 731.7 | 736.3 | 740.5 | 330／330／330 | 21% |
| C2／C3／C4_lock2（multicast） | 630.8／679.8／767.3 | 637.0／684.3／770.7 | 641.2／688.3／774.9 | C3：334／334／334 | 100% |
| C2／C3／C4_lockL（同步、不 multicast） | 673.1／728.9／845.0 | 679.4／733.6／848.6 | 683.6／737.7／852.9 | 331／334／330 | 0% |

- 891717 的 50 列持續負載輸出全部逐位元正確；檔案在 `results/a4/zk7_891717/`。

**C 相對 S_dis（任務要求的三個數）。**

| 臂 | decode 一步 | prefill | DRAM 讀 | 拿到 M 位元組省量的幾成 |
|--|--:|--:|--:|--:|
| C2／C3／C4_ctl | −13%／+17%／+59% | +31%／+28%／+36% | −3%／−5%／−8% | 7%／10%／17% |
| C2／C3／C4_nowait | +41%／+109%／+229% | +31%／+29%／+86% | −7%／−41%／−48% | 15%／85%／100% |
| C2／C3／C4_lock | +169%／+213%／+323% | +52%／+76%／+138% | −48%／−47%／−48% | 100%／99%／100% |
| C2／C3／C4_lock2 | +194%／+217%／+259% | +67%／+80%／+103% | −48%／−47%／−48% | 100% |

- 時間上，本 microbench 的 M 與 S 打平（E 1.124 vs S_dis 1.108；decode 40／prefill 92 分割時 S 是 1.129），正負取決於分割；C 全部低於兩者。所以「拿到 M 時間上限的幾成」在這裡沒有意義。原因見限制 1。
- 位元組的比例有意義：只有 decode 被拖到 prefill 步調的臂（lock、lock2、K≥3 的 nowait）才拿到 85%～100%。

### 觀察與推論

- 【已證】位元組省量與 decode 是否「被拖住」一一對應：decode 完成時間接近 prefill 的臂，讀量都在 330–376 MB；decode 明顯先完成的臂（ctl、C2_nowait）都在 583–612 MB。multicast catch 從 0.7% 到 100% 都有，但讀量不跟著 catch 走（C3_nowait 1% catch 也只有 376 MB）。
- 【已證】decode 不等時，prefill 根本跟不上：同一個 tile，prefill CTA 有 32–64 列，decode 只有 16 列，prefill 每 tile 的時間是 decode 的 1.5–3 倍。
- 【推論】要讓 prefill 跟得上 decode，就得把 prefill 列切得跟 decode 一樣細（每 CTA 16 列，cluster 9），prefill 的 tensor core 效率就降到 decode 那種延遲綁的水準。總時間不會比 M 好，decode 照樣被綁到整層。
- 【推論】serving 時還有一層：decode 與 prefill 要剛好在同一層、同一批 expert 上才有得共用。兩邊各自前進時，同層的機率約為 1/48；要提高就得讓 prefill 跟著 decode 的層前進，也就是層同步（A2 的耦合）。
- 【已證：gate 1】真實 fused_moe 在 S 時撞功耗上限（695 W、1,590 MHz），M 少讀約 47% 的 expert，時脈較高，E +16.5%。【推論】「少讀權重」是這個增益的主因，但拿到它的唯一方式是一起消費，也就是 M。

### 推估的 serving 收益（推估）

- 上限：MoE 佔混批次一步的 41%～63%（本檔開頭結論 4），乘 gate 1 的 MoE E 增益 +16.5%，整步吞吐最多約 +7%～+10%（推估，與 ConfluxServe 消融 +9%～16% 同量級）。
- A4 能拿到的：
  - decode 不等（nowait／ctl）：約 0。
  - decode 等（lock）：最多回到 M 的位置，也就是上限的 +7%～+10%。但 decode 的 MoE 每層會跟 M 一樣慢 +39%，等於 chunked prefill 的取捨。本原型的 lock 實際比 M 慢 1.8–2.8 倍，連這個位置都還拿不到。
- 相對於現有的 mixed（chunked prefill）基線，A4 完整版預估沒有增益（推估）。

### 限制

1. **合成 kernel 沒有撞功耗上限。** P132 只有 624 W、1,980 MHz；真實 fused_moe 的 prefill 132 SM 是 694 W、1,725 MHz。所以本 microbench 的 S 幾乎沒有互相干擾（decode 207.8→213.7 µs、prefill 370.4→379.7 µs），「少讀位元組→時脈回升」這條路徑在這裡量不到。時間上的結論只能說「協調成本與耦合」，位元組與 catch 的結論不受影響。
2. mma.sync 不是 wgmma；沒有 block scale；只有 w13（down GEMM 結構相同，沒量）；expert 重疊 100%（真實 decode 112／prefill 128，聯集 128）。
3. 位元組是單次 launch 的 ncu（application replay），S 的兩個 kernel 被序列化，只能相加；持續負載下的實際讀量沒有直接量到。891593 的 ncu 量的是 4 次計時 launch 中的第 1 次，而它印出的 catch 是 4 次的平均，三個 pass 之間還不一致（例如 C4_nowait 一個 pass 是 28,933，另兩個約 14,000），所以那次的 376／330 MB 不能歸給 L2。891717 改成只有 1 次計時 launch、只量 dram__bytes_read（1 個 pass），每臂 3 次，讀量 3 次完全相同，catch 也與持續負載一致（C3 約 1%、C4 約 21%）。結論 3 以 891717 為準。
4. 單一節點（hgpn041）、單一工作點；gate 1 在另一節點（hgpn021）。

### 下一步建議

- **A4 不做完整版。** 依據：結論 3–5，共用必須同步消費，同步後最好只等於 M。
- 想拿到 M 的 MoE 位元組省量又保留 decode attention 的解耦：可以在層同步的排程裡只把 MoE 合成一次 fused_moe（gate 1 的 M 臂就是現成 kernel，不需要寫新的）。這等於 A1／A2 的「線性層混批次」，ARCH_PLAN 已經列為參考線，M3 也已經量過層同步的等待。
- A5(b)（A4 的 tile 載入改用 TMA）隨 A4 一起停。

### SU

7 個 job，elapsed 合計 1,303 s，billing 4 ⇒ 1,303／3,600 × 4 × 5 ≈ **7.2 SU**（891167 4:05、891244 1:11、891333 4:24、891391 1:27、891568 1:54、891593 4:57、891717 3:45）。

## 有界讓路與逐 phase L2 策略可行性 microbench（2026-12-01；job 893676（腳本錯誤，0 臂）、893689、893717；全在 hgpn018 單卡、billing=4，合計約 4.6 SU）

**問題。** A2 的 M3 gate 指出 persistent FA3 prefill 搶不下來，decode attention 變雙峰。兩個方向各問一件事：
① 讓 persistent prefill FA3 每領一個 tile 就檢查旗標、decode 來時有界退出（Y），能不能讓 decode attention 的尾巴收斂，而且比單純讓 SM（sm_margin／green context）或改成非 persistent（NP）划算；
② SM 分開之後 prefill 還剩的變慢，是不是 L2 互相汙染，能不能用逐 phase 的 L2 策略（access policy window、evict_first／evict_last、.cs）拿回來。

### 結論

> [!superseded] 2026-12-01 晚自我更正：「關」只對本 harness 成立。本節 decode 端是連續不斷的負載，整卡撞功耗上限（prefill 單跑就 594 W，加負載後時脈掉到 1590–1785 MHz），跟「干擾階段 2」同一個陷阱。serving 裡時脈幾乎不掉（缺口 1：時脈只解釋 ×1.01–1.07），而且 852001 量到分區下真正的受害者是 decode（40 SM 上 fp8 GEMM ×2.82、MoE ×1.84、FA3 ×2.01、v6 ×1.33），本節只量了 prefill 當受害者。要在不封頂、decode 當受害者的條件下重量，才能判 L2／記憶體干擾。

1. **方向 ②（本 harness 內）：剩下的變慢是時脈，不是 L2。【已證，僅限封頂條件】** green context 分成 decode 40 SM／prefill 92 SM。真實 prefill kernel（FA3 prefill c4096+n2048、cuBLAS GEMM）在 decode 端有負載時變慢 ×1.11～×1.23，但用 SM 時脈校正後全部是 ×0.99～×1.01（時脈從 1950–1980 掉到 1590–1785 MHz，功耗 590–617 W，撞功耗上限）。所有 L2 策略（window、evict_first、.cs）對真實 kernel 都沒有可量到的差別。
   - 正對照有效：L2 常駐的 reuse kernel 被一般串流讀取汙染到 ×1.80（時脈不變），decode 端改 evict_first／.cs 後只剩 ×1.03。所以量法看得到 L2 汙染，只是真實 prefill kernel 對它不敏感。
   - 真實的 decode attention（fa3d）沒辦法加 hint，對 reuse 照樣汙染（×1.85，window 只救到 ×1.50）；但對真實 prefill kernel 一樣只是時脈效應（校正後 ×1.005／×0.99）。
2. **方向 ①：Y 正確，短／中 context 下 decode 尾巴最好，但不是全面勝出。【已證：attention-only microbench】**
   - 正確性：Y 與 NP 的輸出與 stock 逐位元相同（3 種 c 各自比 fp32 參考；強制讓路 36 次＋graph 內強制讓路，0 筆錯）；所有臂側取樣 0 筆錯。
   - 單跑成本：Y 比 stock 慢 +27%（c0）、+5%（c4096）、+2%（c16384）；只有旗標檢查、不發續跑 launch 的 Ymain 只多 +3%／+1%／+1%，所以成本來自續跑 launch，短 chunk 最傷。NP 單跑 +5%／+6%／+1%。
   - 反應時間：Y 的 react p50 7–12 µs、p99 約 70 µs（c≤4096）；c16384 時 react p50 54–68 µs、p99 約 220–228 µs。【推論】tile 長度隨 context 變長，有界讓路的粒度就是一個 tile 的時間。
   - 下表每格是「decode attention p99 ÷ 單跑全卡 p50」／「prefill 每次呼叫 ÷ 單跑 stock m0」（兩個都越小越好；3 輪中位數，p99 的 3 輪散布多數 <10 µs）：

| prefill c:n | decode bs:ctx | stock0 | stock16 | stock32 | gc40 | gc64 | Y0 | NP0 |
|--|--|--|--|--|--|--|--|--|
| 0:2048 | 128:2048 | 1.80/1.21 | 1.47/1.33 | 1.39/1.42 | 1.97/1.32 | 1.41/1.67 | 1.08/1.73 | 1.16/1.31 |
| 0:2048 | 128:8192 | 1.28/1.85 | 1.16/2.02 | 1.15/2.12 | 2.18/1.40 | 1.43/1.79 | 1.03/2.65 | 1.06/1.96 |
| 0:2048 | 32:2048 | 2.79/1.04 | 2.04/1.15 | 1.95/1.22 | 1.92/1.29 | 1.39/1.64 | 1.16/1.47 | 1.41/1.11 |
| 4096:2048 | 128:2048 | 4.07/1.10 | 2.62/1.27 | 2.43/1.38 | 1.97/1.35 | 1.35/1.71 | 1.29/1.36 | 1.70/1.27 |
| 4096:2048 | 128:8192 | 2.01/1.54 | 1.55/1.88 | 1.49/1.99 | 2.24/1.47 | 1.41/1.89 | 1.10/2.23 | 1.23/1.97 |
| 4096:2048 | 32:2048 | 7.99/1.00 | 3.28/1.15 | 1.98/1.28 | 1.85/1.30 | 1.32/1.68 | 1.65/1.18 | 2.43/1.09 |
| 16384:2048 | 128:2048 | 10.95/1.05 | 4.65/1.20 | 2.47/1.40 | 1.95/1.38 | 1.31/1.73 | 2.18/1.27 | 3.59/1.17 |
| 16384:2048 | 128:8192 | 4.62/1.26 | 2.25/1.46 | 2.38/1.49 | 2.26/1.49 | 1.39/1.93 | 1.40/1.92 | 1.88/1.65 |
| 16384:2048 | 32:2048 | 11.07/1.00 | 3.24/1.16 | 1.92/1.30 | 1.78/1.31 | 1.26/1.69 | 3.79/1.10 | 6.87/1.03 |

   - c≤4096：Y 多數格的尾巴最低（1.03–1.65），prefill 代價與讓 16–32 SM 或 green context 同級。c4096／128:2048 一格 Y 同時勝過 gc64（1.29／1.36 對 1.35／1.71）。c0 的 NP 不用任何自訂協定就接近 Y（1.06–1.41），prefill 代價更低。
   - c16384：Y 的尾巴退化到 1.40–3.79，NP 到 1.88–6.87；固定分區 gc64 仍是 1.26–1.39（prefill 代價 1.69–1.93）。長 context 下最穩的還是固定 SM 分區。
3. **判定：兩個方向都不建議接進 serving。**
   - ② 在封頂 harness 裡沒有槓桿（見上方更正：serving 條件、decode 當受害者未量）。
   - ① 沒有單一策略全面勝出，Y 只在 c≤4096 擴展 Pareto 前緣；而且這只是 attention，decode 一步裡 MoE 佔大半，端到端收益會再被稀釋（未量）。Y 還要改 FA3 的 tile 迴圈與續跑協定，c0 單跑就慢 27%。
   - 重開條件：若 serving trace 顯示 decode 尾巴主要落在 prefill c≤4096 的 FA3 期間，且 MoE 那段已不是瓶頸，再把 NP（最便宜）或 Y 做端到端 A/B。

### 方法

- ①：`src/pd/yld_bench.py`（設計見檔頭），FA3 改造 `src/pd/fa3vp/apply_yld.py`（疊在 apply_vp.py 上，只重編 bf16 paged TU；`VP_YIELD=1`→vp_Y.so，`VP_NP=1`→vp_NP.so），旗標／探針 kernel `src/pd/yld_k.cu`。無模型，Qwen3-30B-A3B 的 attention 形狀（32 q／4 kv head、d128、page 1）。decode 在高優先 stream、由 host 間隔觸發；prefill 在優先度 0 的 stream 連續送（每次是一次 graph replay）。Y 程序 288 臂、NP 程序 81 臂，各 3 輪交錯。job script `jobs/yk1.job.sh`，結果 `results/yld/yk1_893717/`（893676 是同一腳本第一趟，solo_D 臂 `next_dec` 未初始化即崩潰，修正後重送 893717）。
- ②：`src/pd/yld_l2.py`（設計見檔頭），117 臂、3 輪交錯，job `jobs/yk2.job.sh`，結果 `results/yld/yk2_893689/`（含 ncu 前置量測）。
- 分析：`python src/pd/yld_an.py results/yld/yk1_893717 results/yld/yk2_893689`。
- 注意：
  - 方向 ① 期間 683 個 GPU 取樣中 458 個 reasons=0x4（SW 功耗上限），各臂時脈 1628–1980 MHz 不等，已逐臂記在表中（yld_an 的 MHz 欄）；prefill 比值未做時脈校正。
  - subagent 在跑完後、分析前中斷，本節由主線依原始 jsonl 重算寫成；yld_an.py 未改。

## decode 在分區下的干擾耐受度：在途深度 microbench（2026-12-01；job 911421 hgpn008、911704 hgpn005；單卡 billing=4，合計約 3.1 SU）

**問題。** 分區（decode 40 SM／prefill 92 SM）下，serving（852001）量到 decode kernel 和 prefill 重疊時大幅變慢（fp8 GEMM ×2.82、MoE ×1.84、FA3 ×2.01、v6 ×1.33），但 DRAM 只有約 66% 忙、時脈幾乎不掉。假設：decode kernel 在 40 SM 上是延遲綁（每個 SM 在途的 byte 太少），prefill 的流量把記憶體延遲拉長，所以它們的頻寬掉下來；在途深的 kernel（v6、8 blocks/SM 的串流）應該受影響小得多。上一節（yld_l2）對這個問題無效：連續負載撞功耗上限，而且只量了 prefill 當受害者。

### 預先登記的判準（送 job 前寫下，commit 時間為證）

- **量法。** `src/pd/yld_lat.py`。decode 端受害者一次一個呼叫，前後用 %globaltimer 探針夾住；prefill 負載錄成約 8 ms 的 CUDA graph，在 ON 視窗內連續重播、OFF 視窗閒置（預設 60／40 ms）。受害者呼叫完全落在 burst 內算「on」，完全落在所有 burst 外算「off」。比值＝on 時間 ÷ 同一輪 load none 的單跑時間。
- **功耗控制（預先登記）。** 先跑 pilot（spin 單跑＋spin 在每種負載下）。任何 pilot 臂出現 reasons & 0x4，或 spin on/alone > 1.03，就一次性改成 40／60，不再調。正式臂中 spin on/alone > 1.03 的負載，或 nvidia-smi 時脈 < 1850 MHz／出現 0x4 的臂，標記並另列 norm＝比值 ÷ spin 比值。off/alone 應約 1；若不是，代表有持續性因素（時脈），該臂另外標記。
- **主要負載＝pmoe**（prefill fused_moe M=2048，自己一份約 600 MB 權重，DRAM 冷）。fa3p、gemm 的工作集約 13／25 MB、接近 L2 常駐，DRAM 流量可能很小；它們下面沒有變慢不算否定假設，只當旁證。pstr（92 SM 串流）是已知 GB/s 的記憶體負載。
- **支持假設，要三條都成立：**
  - (i) **延遲探針**：chase1 的 ns/hop 在 pmoe 或 pstr 下 on/alone ≥ 1.15。
  - (ii) **串流比值隨在途深度單調改善**（s1x4 → s2x4 → s4x4 → s8x4，GB/s on/alone 單調不降，容許 0.02），且 s8x4 ≥ 0.95、s1x4 與 s2x4 ≤ 0.85（以 pmoe 為主，pstr 為輔）。s1x1（每 SM 4 KB 在途）應最差；s2x16（每 SM 128 KB，與 s8x4 同）應接近 s8x4，用來分辨「在途 byte」與「occupancy」。
  - (iii) **真實 kernel 的受影響順序**：v6 的時間比值最小（受影響最輕）。serving 的順序是 fp8 GEMM > FA3 > MoE > v6；假設預測 v6 最輕，其餘依在途深度。
- **否定／部分：**
  - 若 s8x4 受傷最重（或高在途串流的絕對 GB/s 掉最多）→ 是頻寬分享，不是延遲，判否定。
  - s4x4 或 s8x4 落在 0.85–0.95、或 (i)～(iii) 只成立一部分 → 判部分支持。
  - 若真實 kernel 在 microbench 裡完全重現不出 serving 的變慢（GEMM、MoE 都 < ×1.15），結論只限於「本 microbench 的負載不足以代表 serving」，不據以否定。
  - 結果出乎預期就停下回報，不加臂。

**預先登記的修正（2026-12-01 23:13（更正：原寫 23:20；以 commit b1b525b 的時間 23:13:11 為準，job 911704 於 23:13:18 開始），job 911421 跑完、送 job 2 之前；原文不改）。** job 911421 有三個量具錯誤，加上主要負載 pmoe 沒跑起來：
- chase 每次呼叫都從同一個節點出發，重走同 4000 個節點，基準落在 L2（151 ns/hop ≈ 300 cycles）。改成以全程呼叫計數決定起點。(i) 只用 job 2 判。
- part B（真實 kernel）每個樣本是單次 eager 呼叫，e0→e1 含 host 送出空檔（dg_48 與 dg_128 都約 58 µs，與 M 無關）。job 2 每個受害者（chase 以外）錄成約 1.5 ms 的 CUDA graph（K 次呼叫，dg 在 graph 內輪換 16 份權重），e0 前加約 20 µs 的 GPU 端 `_sleep` 蓋住送出空檔。(iii) 只用 job 2 判。
- fused_moe 用 `inplace=False` 會要求 TP group（AssertionError），pmoe 負載與 moe 受害者都沒跑；改 `inplace=True`＋每次先 copy 輸入。
- pstr 單跑約 4.0 TB/s，等於把匯流排塞滿，不像 serving 的 66%；job 2 依校正挑最接近 1.8 TB/s 的（blocks/SM, U），標為探索性。
- 時脈：job 1 的 pilot 在 fa3p／gemm 下 spin ×1.10–1.12 並出現 0x4，已依規則改 40／60；改了之後 spin 比值不變，chase 的 clock64／globaltimer 顯示 burst 內 SM 時脈 fa3p 約 1800、gemm 約 1830 MHz（nvidia-smi 100 ms 看不到）。所以 duty 不是槓桿，job 2 固定 40／60、不再跑 pilot；判讀時 raw 與「÷ spin」都列，視為上下界。
- 判準 (i)～(iii) 與數值門檻不變；(ii) 以 pmoe 為主。job 2 的比值只用 job 2 自己的單跑臂，不跨 job 相除。

### 結論

**假設被否定（「在途深度能擋掉干擾」這個版本）。** 三條判準：(i) 勉強成立（只在 pmoe 下）、(ii) 不成立、(iii) 不成立。判定只依 job 911704，比值只除以同 job 的單跑臂。

1. **延遲確實變長，但只在 pmoe 下明顯。【已證】**
   - chase1（1 lane、512 MB 單一環、DRAM 冷）單跑 333.8 ns/hop，約 660 cycles。
   - pmoe 下 ×1.289（raw）／×1.178（÷spin）。gemm 下 chase 幾乎 1:1 跟著 spin 走（×1.154 對 spin ×1.116），所以 raw 含時脈，以 ÷spin 的 ×1.178 對門檻 1.15，**只是勉強過、而且只在 pmoe 下成立**。
   - pstr（純串流、單跑 1.8 TB/s）下只有 ×1.048；gemm 下 ÷spin 後 ×1.034。
   - 【推論】把延遲拉長的不只是 DRAM 佔用率：pmoe 估計只讀約 1.07 TB/s 的權重，延遲卻比 1.8 TB/s 的 pstr 拉長得多。比較像 L2／crossbar 的流量（activation、寫回）或時脈，沒有直接量到。
2. **在途越深，並沒有越不受影響；反而損失得更多。【已證：比值】【推論：機制】**（(ii) 不成立）
   - pmoe 下，GB/s on/alone 在 s1x1→s8x4 是 0.73、0.67、0.64、0.63、0.68，不單調；s8x4 是 0.68，遠低於 0.95。
   - pstr 下沒有時脈混淆（burst 內 1979 MHz、spin ×1.002），是最乾淨的一組：0.93、0.89、0.86、0.82、0.86，深的反而較差。
   - s2x16 的「每 SM 128 KB」只是名目：它單跑 2,405 GB/s、與 s2x4 的 2,327 幾乎一樣，各負載下比值也相同，所以 U=16 沒有真的增加在途深度（推測受限於每 thread 的位址產生或暫存器）。不能拿它和 s8x4 比來分辨「在途 byte」與「occupancy」。
   - **絕對 GB/s 掉最多的是在途最深的兩個**：pmoe 下 s4x4 掉 1,350 GB/s（3,612→2,262）、s8x4 掉 1,306 GB/s（4,044→2,738）；s1x1 只掉 112 GB/s（418→306）。
   - 依預先登記的否定條件，判否定。【推論】機制是共用路徑上的頻寬分享，而不是延遲。
   - **pstr 下總匯流排負載**（受害者 on GB/s＋pstr 單跑 1,812 GB/s ÷ 它在該臂被拉長的倍數）：s1x1 2.2、s1x4 2.8、s2x4 3.5、s4x4 4.2、s8x4 4.2 TB/s，對應受害者損失 6.5%、11%、15%、18%、14%。損失跟著總匯流排負載走。總負載在 2.8 TB/s（約 serving 的 66% 忙碌）時只損失約 11%。【推論】
   - **pmoe 不是單純的匯流排分享**：同樣算法（pmoe 只計 expert 權重 603 MB／次），s8x4 臂的總量只有約 3.4 TB/s，低於 s8x4 自己單跑的 4.04 TB/s，但 s8x4 仍掉 32%。pmoe 的 activation 讀寫沒算進去，L2／crossbar 也可能是瓶頸；沒有拆開。
   - 淺的 s1x1 損失（×1.37）和 chase1 的延遲增幅（×1.29）同級，所以延遲機制對淺 kernel 存在；只是加深在途之後，換成撞頻寬分享，損失沒有變小。
   - 另外，40 SM 單跑 s8x4 就有 4,044 GB/s：**40 個 SM 本身並不缺在途深度**，寫得好的 kernel 單跑就能吃到 HBM 上限的大部分。
3. **真實 kernel：v6 受影響最重，不是最輕。【已證】**（(iii) 不成立）
   - 以 pstr 判（沒有時脈混淆）：v6_128 ×1.135、v6_48 ×1.108 ＞ moe ×1.079–1.085 ＞ dg ×1.03–1.04 ＞ fa3d ×1.015。
   - pmoe 下（raw／÷spin；÷spin 在 part B 低估了時脈修正，見第 5 點）：v6_48 ×1.33／1.22、v6_128 ×1.33／1.21、moe_48 ×1.26／1.15、moe_128 ×1.25／1.15、dg_128 ×1.19／1.09、dg_48 ×1.15／1.05、fa3d_128 ×1.14／1.04。
   - 【推論】順序大致跟各 kernel 單跑時自己吃的頻寬走（v6 2.9–3.2 TB/s ＞ moe_128 約 1.9 ＞ dg 1.2–1.4），fa3d（2.1 TB/s、受影響最輕）是例外。這與「頻寬分享」一致，與「延遲綁」不一致。
4. **microbench 沒有重現 serving 的量級。【已證】**
   - serving（852001）是 fp8 GEMM ×2.82、FA3 ×2.01、MoE ×1.84、v6 ×1.33；這裡最大只有 ×1.33，GEMM 與 MoE 也不是都 < ×1.15（dg_128 ×1.19、moe ×1.25），所以預先登記的「重現不出」條款沒觸發。
   - 只有 v6 的量級吻合。GEMM、FA3、MoE 在 serving 裡多出來的部分，**不是本 microbench 的記憶體干擾能解釋的**，來源未知（未量）。
   - **與 serving 的組態差異（偏離）**：本量測的 DeepGEMM 用 `set_num_sms(40)`。serving（pyhook41 的 `_DG_TAB`）只對 prefill 的 M=2048 形狀改 num_sms，decode 形狀維持裝置的 132，也就是 132 個 CTA 的 grid 跑在 40 SM 上。fp8 GEMM 的 ×2.82 是最大的未重現數字，這個差異是首要候選。其他候選：prefill 的負載組成不同、nsys 下的重疊分組方式。
5. **功耗上限沒有避開，要照實說。【已證】**
   - burst 內的 SM 時脈由 chase 的 clock64／globaltimer 量得：pmoe 1815、gemm 1784（job 1：fa3p 1800、gemm 1828）、pstr 1979 MHz。nvidia-smi 100 ms 的中位數一直是 1965–1980，看不到這個下降。
   - 多數臂出現 0x4。part B 的臂平均功耗 530–625 W，受害者本身（v6 3 TB/s）就很耗電。改 40／60 沒有改變 spin 比值（×1.09–1.12），duty 不是槓桿。
   - 表中 raw 與 ÷spin 都列。對 part A，兩者可當上下界。
   - **對 part B 不是上下界**：spin 是在低功耗的 part A 臂量的，part B 的臂 nvidia-smi p50 只有 1729–1871 MHz，off/alone 也有 1.02–1.10（fa3d 1.09–1.10、v6_128 1.04–1.08），時脈下降延續到 burst 之外。所以 ÷spin 對 part B 修正不足。(iii) 改以不受時脈影響的 pstr 判，順序相同。
6. **prefill 也是受害者。【已證：比值】**（「對稱的頻寬分享」是【推論】）
   - pmoe 每次呼叫被 s8x4 拉長 ×1.64、v6_128 ×1.42、moe_128 ×1.20、dg ×1.12–1.16；被 chase／spin 拉長 ×1.00。
   - 被 pstr 拉長最多的是 s8x4 ×2.40。
7. **對「延遲容忍的 decode kernel」這條線：不建議重開。【推論】**
   - 加深在途（更多 blocks/SM、更深 unroll／TMA stage）在本量測裡換不到干擾耐受度。
   - v6 這種已經深在途、吃到 3 TB/s 的 kernel，受影響反而最重。
   - 分區下 decode 的干擾主要是兩邊在共用的 HBM／L2 路徑上分頻寬，加上 burst 內約 −8～−10% 的時脈。
   - 可能有用的槓桿是**減少 decode 要搬的 byte**（KV／權重壓縮、跨 phase 共用權重 tile，見 A4），或**在時間上錯開**，而不是「更能容忍延遲」。
   - 例外：真正淺的 kernel（像 s1x1，每 SM 4 KB 在途）損失和延遲增幅同級，把這類 kernel 加深仍會讓單跑變快，但那是單跑優化，不是干擾耐受度。

**job 911704 主表**（2 輪中位數；每格 2 輪散布 ≤ 0.01；t_alone 單位 µs，chase 為 ns/hop；norm＝on/alone ÷ spin；burst 內時脈 pmoe 1815、gemm 1784、pstr 1979 MHz）：

| 受害者 | 每 SM 在途 | t_alone | pmoe on/alone（norm） | pstr on/alone（norm） | gemm on/alone（norm） | GB/s 單跑 → pmoe 下 |
|--|--:|--:|--:|--:|--:|--:|
| spin | — | 194.2 | 1.094（1.000） | 1.002（1.000） | 1.116（1.000） | — |
| chase1 | 1 load | 333.8 ns | 1.289（1.178） | 1.048（1.046） | 1.154（1.034） | — |
| chase32 | 32 loads | 563.5 ns | 1.343（1.227） | 1.054（1.052） | 1.132（1.015） | — |
| s1x1 | 4 KB | 642.2 | 1.366（1.249） | 1.070（1.068） | 1.207（1.082） | 418 → 306 |
| s1x4 | 16 KB | 208.6 | 1.491（1.362） | 1.126（1.124） | 1.283（1.150） | 1,287 → 863 |
| s2x4 | 32 KB | 115.3 | 1.572（1.437） | 1.169（1.167） | 1.355（1.215） | 2,327 → 1,480 |
| s4x4 | 64 KB | 74.3 | 1.597（1.459） | 1.214（1.212） | 1.463（1.312） | 3,612 → 2,262 |
| s8x4 | 128 KB | 66.4 | 1.477（1.350） | 1.165（1.163） | 1.455（1.304） | 4,044 → 2,738 |
| s2x16 | 128 KB（名目） | 111.6 | 1.587（1.450） | 1.175（1.173） | 1.363（1.222） | 2,405 → 1,515 |
| v6_48 | TMA 2 stage | 70.1 | 1.332（1.217） | 1.108（1.106） | 1.279（1.146） | 約 2,870 → 2,160 |
| v6_128 | TMA 2 stage | 169.6 | 1.327（1.212） | 1.135（1.132） | 1.299（1.165） | 約 3,170 → 2,390 |
| fa3d_128 | — | 257.4 | 1.138（1.040） | 1.015（1.013） | 1.122（1.006） | 約 2,090 → 1,840 |
| moe_48 | — | 196.0 | 1.257（1.148） | 1.085（1.083） | 1.194（1.070） | — |
| moe_128 | — | 271.9 | 1.253（1.145） | 1.079（1.077） | 1.186（1.064） | 約 1,940 → 1,550 |
| dg_48 | — | 7.4 | 1.152（1.053） | 1.032（1.030） | 1.118（1.002） | 約 1,420 → 1,230 |
| dg_128 | — | 9.0 | 1.194（1.091） | 1.042（1.040） | 1.144（1.026） | 約 1,170 → 980 |

- 真實 kernel 的 GB/s 是估算：v6／fa3d＝KV byte（bs×2048×4×128×2 B×2）÷時間；moe_128＝112 個不同 expert × 4.72 MB；dg＝一份 qkv 權重 10.5 MB。
- prefill 負載單跑：pmoe 521.5 µs／次（約 1.07–1.16 TB/s 的 expert 權重）、gemm 106.2 µs、pstr 590.4 µs（1.8 TB/s）。

**job 911421（第一趟）**：
- 只有串流與 spin 有效（串流是單次 eager 呼叫，送出空檔造成的偏差小於 graph 版的差異：s8x4 單跑 3,733 對 4,044 GB/s）。
- fa3p（L2 常駐）下串流 on/alone 1.05–1.09、÷spin 0.95–0.99：除了時脈沒有干擾。
- 舊 pstr（4.0 TB/s，把匯流排塞滿）下 s1x1 0.68、s8x4 0.65：同樣不隨在途改善。
- chase（L2 常駐路徑）與 part B（含送出空檔）**作廢**，數字保留在 `results/yld/yk4_911421/` 但不引用。
- pmoe 與 moe 沒跑（TP group 錯誤）。

### 方法

- `src/pd/yld_lat.py`（設計見檔頭）。新 kernel 加在 `src/pd/yld_k.cu` 檔尾：`yk_stream_u`、`yk_chase`、`yk_spin`，原有 kernel 未動。分析 `src/pd/yld_lat_an.py`。
- job script `jobs/yk4.job.sh`（911421）、`jobs/yk5.job.sh`（911704，env：`YT_LOADS=pmoe,gemm,pstr YT_PSTR_GBS=1800 YT_PILOT=0 YT_DUTY=40,60 YT_SECS=1.0 YT_SECS_ALONE=0.6 YT_REPS=2`）。
- 結果在 `results/yld/yk4_911421/`、`results/yld/yk5_911704/`（ylat.jsonl、ylat.log、ylat_an.txt、gpu.csv、slurm.out；.so 已刪）。
- 重現：`python src/pd/yld_lat_an.py results/yld/yk5_911704`。
- 分區：green context，decode 40 SM／prefill 92 SM（vp_gc.so）。
- prefill 負載錄成約 7–8 ms 的 CUDA graph，ON 視窗連續重播（911704：40 ms on／60 ms off）。
- 受害者（chase 以外）錄成約 1.5 ms 的 graph（K 次呼叫），前後用 %globaltimer 探針判定 on／off，e0 前加 `torch.cuda._sleep` 蓋住送出空檔。
- chase 以 kernel 內的 globaltimer／clock64 計時，起點由全程呼叫計數決定。
- DeepGEMM `set_num_sms(40)`，16 份 qkv 權重輪換（160 MB）。fused_moe 用 fp8 w8a8 block 128，decode routing 取真實 top-8 dump（128 列 112 個 expert），config 是 SGLang 的 triton_3_2_0 H200 檔。v6 用 pyhook41 預設（cfg 1402、flags 1、splits 1、page 256），與 FA3 的 max_rel 3.6e-3。
- SU：911421 317 s、911704 248 s，billing=4 → 1.76＋1.38＝3.14 SU。

### 注意

- 偏離指示：
  - 用了 2 個 job，第二個是修量具＋補 pmoe。修正在 job 2 送出前已 commit 在預先登記下方。
  - DeepGEMM 用 `set_num_sms(40)`，serving 的 decode 形狀是 132（見結論 4）。
  - 總 SU 3.14，略超過 3 SU 目標。
  - 功耗上限沒避開；以 burst 內時脈與 spin 比值做上下界。
- 兩個 job 在不同節點（hgpn008、hgpn005），比值都只在同 job 內相除。
- 沒有直接量 DRAM／L2 的使用率（ncu 會序列化，量不到並行）。「頻寬分享」是由 GB/s 損失的型態推論，L2／crossbar 與 DRAM 之間沒有拆開。
- 沒有回答 serving 的 GEMM ×2.82／FA3 ×2.01 從哪來，只排除了「純記憶體延遲」這個解釋。

## 記憶體分區（L2／HBM 親和分區）能不能取代共用頻寬（2026-12-03；smoke 961292 hgpn034、961294 hgpn008（0x88 退出）、961296 hgpn005；單卡 billing=2，合計約 0.83 SU）

**問題。** survey 7.3（Die-scaling 2609.24270）說 H200 的 L2／HBM 有 2 個記憶體親和分區：由實體位址的 XOR 決定、粒度 4 KB，延遲探測就能還原、不需 root。上一節（911704）顯示分區下 decode 的干擾主要是共用路徑上的頻寬分享。這裡問：把兩個 phase 的資料放在不同分區（「顏色」），能不能用「各拿一半頻寬」取代「共用頻寬＋互相干擾」？

### 預先登記的判準（送 job 前寫下，commit 時間為證）

- **量法。**
  - 程式：`src/pd/yld_mp.py`（新）、`src/pd/yld_mp_an.py`（新）。新 kernel 加在 `src/pd/yld_k.cu` 檔尾：`yk_mp_lat`、`yk_smids`、`yk_ctab`，舊 kernel 未動。
  - 投遞：`jobs/yk7.job.sh`，`-J yk7`，cpus-per-task=2。
  - 量具沿用 911704：受害者在 decode green context，錄成約 1.5 ms 的 graph，前後用 %globaltimer 探針判定 on／off。負載在 prefill green context，錄成約 8 ms 的 graph，40 ms ON／60 ms OFF。比值只除以同 job、同分區、同一輪的單跑臂。
- **Q1：還原分區。**
  - pool 8 GB（torch／cudaMalloc，2 MB 頁），切成 4 KB chunk。
  - **SM A**（smid 0）對每個 chunk 量 3 次 DRAM 冷的 `ld.global.cg`，各打不同的 128 B line，取最小值（單位 cycles，去掉 2 MB 頁第一次的 TLB miss）。
    - 量法：一個 block 以 `%smid`＋atomicCAS 認領該 SM，其餘 block 直接退出；32 個 warp 各用 lane 0 量，clock64 之間夾一個 volatile shared store，強迫等 load 回來。SASS 已確認順序是 CS2R → LDG → STS → CS2R。
    - 門檻用 Otsu 從資料自己的雙峰取，不套 490／655 的絕對值。
  - **SM 側別**：每個 SM 量自己的 128 個 chunk（改用別的 line）。gap＝該 SM 在 A 判為遠的 chunk 上的延遲中位數 − 在 A 判為近的 chunk 上的中位數。gap > 0 表示與 A 同側，否則在對側。
  - **SM B**＝gap 最負的那顆 SM。用第三組 line 再量一次全 pool。
  - 一個 chunk 若 A、B 判定相反（A 近 ⇔ B 遠），算「一致」。顏色 0＝A 那側近，顏色 1＝B 那側近；後面的表只用一致的 chunk。
  - 報告：兩群的中位數與門檻、模糊比例（距門檻 < 0.25 gap）、A／B 一致率、smid → 側別、每個 2 MB 頁（以位址 >> 21 分頁，不假設 base 對齊）的顏色 0 比例、頁內 bit 12～20 的 XOR 遮罩，以及各頁是否符合「頁內 pattern 只差一個常數位元」。
  - **Q1 過關**：A 的雙峰 gap ≥ 50 cycles，且 A／B 一致率 ≥ 0.95。不過關，程式就停（Q2／Q3 不跑），屬於「出乎預期，停」。找不到對側 SM 也停。
- **分區選法（寫死）。**
  - 依 8-SM 組逐組查 smid（`vp_gc_streams` 每組建 green context，再跑 `yk_smids`）。
  - P0＝A 那側 SM 最多的 5 個完整組（40 SM），prefill＝其餘全部組（含餘數組，約 92 SM）；P1 對 B 那側照做。
  - 40 SM 裡有 ≥ 38 顆在同側，算「純」。不純時，另外加 SM 遮罩版受害者（`_m`）：動態分工，只有多數側的 SM 做事。
  - green context 建立失敗，退回組 0–4。實際組成照實回報。
- **受害者**：都在 decode 分區上跑，每次讀 256 MB。
  - `a8x4`：原 `yk_stream_u` s8x4 讀連續 buffer，是與 911704 的錨點。
  - `yk_ctab` 8 blk/SM × U4 依 chunk 表讀，四種表：
    - `vI`：連續 64 Ki chunk，兩色交錯。
    - `vX`：128 Ki 連續 chunk 裡隨機取一半。稀疏度與單色表相同、兩色各半，用來分開「單色」與「隔格索引」的效果。
    - `vN`：只讀分區那側的近色。
    - `vF`：只讀遠色。
  - 另有 `spin` 與 `clk`。`clk` 是 1 個 CTA 的 FMA 鏈，用 kernel 內 clock64／globaltimer 量 burst 內的 SM 時脈。
- **負載**：在 prefill 分區，讀另一個區域的 1 GB。
  - lo＝(blocks/SM, U) 中，pI 單跑最接近 1.8 TB/s 的那組；hi＝8×4。
  - `pI`：交錯。`pN`：與受害者 vN 同色。`pF`：遠色，即「分開放」。
  - `pFo`：遠色，而且只用 prefill 裡位在遠側的 SM（動態分工），也就是顏色和 SM 側別都分開。這是探索臂，因為 92 SM 必然含近側 SM，它們讀遠色時依 7.3 會把資料複製進近側 L2，「顏色分開」不等於「路徑分開」。
  - `lo_pstr`：原 `yk_stream_u` 校正到約 1.8 TB/s，是錨點。
  - 每臂都列負載在該臂 burst 內的實際 GB/s，與它單跑的 GB/s 並列。分開放的比值若變好，要先排除「負載自己變小」。
- **pmoe 不做**：權重要放色 B 的副本，必須讓連續 tensor 落在單一顏色；但一個 2 MB 頁裡兩色以 4 KB 交錯，使用者空間做不到（要改 kernel 索引或 driver）。所以 Q3 只用 pstr 型負載。
- **Q2 定義**：單色損失 L1＝1 − GB/s(vN 單跑) ÷ GB/s(vI 單跑)，以 P0 為主；vF、P1 是輔助。預期約 0.4～0.5（單側約一半 HBM），vF 可能更低。
- **Q3 定義**：交錯共用的干擾損失 Ls＝1 − (vI 在 pI 下的 GB/s on/alone)，以 lo 為主；分開放的比值＝vN 在 pF 下的 GB/s on/alone。
- **Q4 判讀（照指示，寫死）。**
  - 若 L1（P0、vN、raw）> Ls（P0、lo）→ **靜態 50／50 切分判否**。hi 檔只輔助；兩檔方向不一致時，以 lo 為準並註明。
  - **只有**分開放的比值（P0、vN|lo_pF）÷spin ≥ 0.97、且 raw ≥ 0.95，才建議下一步「部分 coloring（只把 decode KV 放 decode 那色）」。
    - hi 檔 < 0.97 時，建議附註「高負載時隔離失效」。
    - 若 vN|pF 沒過、只有 vN|pFo 過，結論寫成「需要連 SM 側別一起分」，不直接建議部分 coloring。
  - 出乎預期就停下回報，不加臂。包括：Q1 不過關；a8x4 單跑與 911704 的 4,044 GB/s 差 > 15%；vI 單跑比 a8x4 低 > 15%（代表查表 kernel 本身有問題）。
- **smoke**：先投一個 `YM_SMOKE=1` 的小 job（2 GB pool、0.15 s 臂、1 輪、只跑 P0），只驗管線，數字不引用。

**smoke 後的量具修正（2026-12-03，smoke 961292 跑完、正式 job 送出前；判準與門檻不變）。** smoke 管線全通（65 臂、Q1 過關、P0 是純的）。只修兩個量具錯誤：
- 頁內 XOR 遮罩原本從第一頁的單一 offset 推，會被一個誤判的 chunk 帶歪（得到 175，各頁吻合率只有 0.5）。改成在前 16 個完整頁上對 512 種遮罩暴力配適。
- `clk` 的 MHz 多除了 1000（cycles ÷ µs 本身就是 MHz）。

### 結論

**觸發了預先登記的停止條件，本節停在這裡回報，沒有加臂。**
- 觸發的條件：a8x4 單跑 2,393 GB/s，比 911704 的 4,044 低 41%，超過登記的 15%。911704 也在 hgpn005，所以這是同節點、跨 job 的比較。
- 查表 kernel 本身沒問題：同 job 的 vI 2,484、a8x4 2,393，只差 4%。
- 【推論】原因是分區的側別組成變了：
  - 本次 decode 是 40 顆同側 SM（純單側）。
  - 911704 的組 0–4 是混合分區（組 0、4 在 A 側，組 1、2、3 在對側，16／24）。
  - 純單側的 40 SM 讀交錯資料時，有一半 chunk 在遠側。下面第 2 點的數字顯示，這一半被遠側路徑配速。
- Q4 照登記的規則判，但要加上這個前提。是否進下一步，留給使用者決定。

1. **Q1：分區還原得很乾淨。【已證】**
   - SM A（smid 0）：近群中位數 518 cycles（p5–p95 502–543），遠群 693（658–727），門檻 606，gap 175，模糊比例 0.8%。
   - SM B（smid 82）：517 對 696，gap 179，模糊 5.8%。
   - A／B 判定相反的一致率 **0.9992**（8 GB、2,097,152 個 chunk；全 pool 一次 0.09 s）。
   - **SM 側別**：66／66。同側 |gap| 162–196、對側 167–188 cycles，沒有中間值。
     - 側 0（A 側）：組 0、4、5、6、11、12、13，以及餘數組的 120、121、124–131。
     - 側 1：組 1、2、3、7、8、9、10、14，以及 122、123。
     - 每個完整的 8-SM 組都是純單側；餘數組 12 顆是 10／2。
   - **每個 2 MB 頁兩色各半**：4,096 頁的顏色 0 比例 p1–p99 是 0.498–0.502，全部落在 0.45–0.55。
   - **頁內 pattern 是 XOR 線性**：顏色＝parity(位址 bit 12..20 & 遮罩 171) ⊕ 每頁常數。遮罩 171 是 bit 12、13、15、17、19。4,096 頁全部吻合（≥ 0.99）。
   - 絕對值和 Die-scaling 的 490／655 不同（約 518／693，差 175 對 165），但結構相同。
2. **Q2：單色的頻寬約 2.25～2.3 TB/s，和用哪批 SM、多少顆 SM 幾乎無關。【已證：數字】【推論：「每色上限」】**
   - 純單側 40 SM（P0、P1 幾乎一樣）：
     - vI 2,484／2,476 GB/s。
     - vN（近色）2,249／2,245，vN/vI **0.905／0.907**。登記的 L1＝9.5%。
     - vF（遠色）1,264／1,263，vF/vI 0.509／0.510。
     - vX（稀疏度同單色、兩色各半）2,398／2,316，所以「隔格索引」本身只少 3.5～6.5%。P0 的 9.5% 裡約 3.5% 是它，其餘是近色本身。
   - 同 job 的負載單跑也一樣停在這個值：
     - hi_pF（92 SM 混合）2,298。
     - hi_pFo（66 顆 SM 都讀自己那側的近色）2,293。
     - 92 SM 混合讀交錯 hi_pI 是 3,524，所以**混合分區上單色 ÷ 交錯 ≈ 0.65**。這是同 job、同一組 SM 的「單色代價」，確實大於一半。
   - 【推論】一個顏色（一側的 HBM／L2）大約只供得出 2.3 TB/s。
     - 純單側 SM 讀交錯資料時，近的那一半很快，遠的那一半被跨側路徑配速：vI 2,484 ≈ 2 × vF 1,264。
     - 所以 vN/vI＝0.905 的分母本身被壓低了。對混合分區的 decode，單色的實際代價比較接近 0.65。用同 job 的 92 SM 推估，跨 job 對 911704 的 4,044 則約 −44%。
3. **Q3：分開放時 decode 受保護，但 prefill 負載本身仍被拖慢。【已證：比值】【推論：機制】**
   - 數字是 P0 的 raw（÷spin），後面附負載在該臂實際的 GB/s（單跑值）。P1 與 P0 差 ≤ 0.01，例外是含 pFo 的臂，見第 4 點。
   - lo 檔（負載單跑約 1.6～1.8 TB/s，1 blk/SM × U4）：
     - 交錯共用 vI|pI 0.927（0.929），負載 754（1,757）。
     - 分開放 vN|pF **0.994（0.996）**，負載 895（1,628）。
     - 同色 vN|pN 0.768（0.771），負載 587（1,535），最差。
     - 顏色與 SM 側別都分開 vN|pFo 0.995（0.995），負載 725（942）。
     - **lo 檔過關時，負載實際只有約 0.9 TB/s，不是 1.8**。lo 負載是延遲綁的，旁邊有任何受害者都掉 45～75%：例如 vF|lo_pI 只剩 440。分開放的負載仍比共用時大（895 對 754），所以 decode 比值變好不是因為負載變小。但 **prefill 端沒有被隔離**，和 911704 結論 6 一致。
   - hi 檔（8×4）：
     - 交錯共用 vI|pI 0.572（0.577），負載 3,179（3,524）。
     - 分開放 vN|pF 0.788（0.800），負載 2,284（2,298）。
     - 同色 vN|pN 0.398（0.404）。
     - 都分開 vN|pFo **0.978（0.982）**，負載 2,279（2,293）。
     - hi 檔的負載幾乎沒被拖慢。讀單色的負載單跑本來就比交錯小（2,298 對 3,524）。
   - 【推論】hi 檔下「只分顏色」不夠，可能是因為 prefill 分區裡近側的 26 顆 SM 讀遠色時，仍會用到近側的路徑或 L2（7.3 的複製）。沒有直接量。
   - 時脈沒有混淆：
     - 沒有任何臂出現 0x4，nvidia-smi 最低 1,980 MHz。
     - clk 在 burst 內 1,979–1,980 MHz，spin on/alone 1.001–1.024。
     - 所以 raw 與 ÷spin 幾乎相同。2 輪散布都 ≤ 0.002。
   - 錨點 a8x4 在 lo_pstr 下 0.933（911704 的 s8x4|pstr 是 0.86）。分區組成不同，只當參考。
4. **P1 的例外。** vI|lo_pFo P0 0.921、P1 0.995；vI|hi_pFo 0.735 對 0.724；lo_pFo 單跑 942 對 1,022（兩邊遠側 SM 的組成不同）。其餘差 ≤ 0.01。
5. **Q4 判讀（照登記的規則）。**
   - **靜態 50／50：照規則判否，但差距很小。**
     - L1＝9.5%（P0、vN、raw）大於 Ls＝7.3%（lo）。
     - hi 檔方向相反：Ls＝42.8% ≫ L1。照登記，兩檔不一致時以 lo 為準。
     - 第 2 點的前提會讓判否更穩：L1 是相對於純單側分區的交錯讀取。對混合分區，單色的代價約 0.65（同 job 92 SM）到 −44%（跨 job、同節點推估），都遠大於 Ls。【推論】
   - **部分 coloring 的閘門：lo 過；hi 只有連 SM 側別一起分才過。**
     - vN|lo_pF 0.996（÷spin）／0.994（raw），通過 ≥ 0.97 與 ≥ 0.95；但當時負載實際約 0.9 TB/s。
     - vN|hi_pF 0.80 沒過，vN|hi_pFo 0.982 過。照登記，結論寫成「高負載時要連 SM 側別一起分」。
     - 代價：decode 只讀近色就要用純單側 SM，單跑頻寬約 2.25 TB/s；prefill 端也沒被隔離。因為已觸發停止條件，是否做部分 coloring 留給使用者決定。
6. **未量的部分。** 同 job 裡沒有「40 SM 混合 decode 分區」（例如組 0–4）的 vI／a8x4 錨點。92 SM 的負載可以當混合分區的同 job 參考，但它不是 40 SM 的 decode 分區。要定案需要這個錨點（未執行，需另外核准）。

**job 961296 主表**（P0＝decode 側 0 的組 0、4、5、6、11；prefill 92 SM，其中 66 顆在遠側；2 輪中位數；受害者 GB/s on/alone raw（÷spin））：

| 受害者 | 單跑 GB/s | lo_pI | lo_pN | lo_pF | lo_pFo | lo_pstr | hi_pI | hi_pN | hi_pF | hi_pFo |
|--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| spin（時間比） | — | 1.003 | 1.003 | 1.003 | 1.001 | 1.003 | 1.009 | 1.016 | 1.015 | 1.004 |
| a8x4 | 2,393 | 0.941（0.944） | — | — | — | 0.933（0.936） | — | — | — | — |
| vI | 2,484 | 0.927（0.929） | 0.990（0.993） | 0.865（0.867） | 0.921（0.922） | 0.917（0.920） | 0.572（0.577） | 0.451（0.458） | 0.377（0.383） | 0.735（0.738） |
| vN | 2,249 | 0.866（0.868） | 0.768（0.771） | **0.994（0.996）** | 0.995（0.995） | 0.864（0.867） | 0.453（0.457） | 0.398（0.404） | 0.788（0.800） | **0.978（0.982）** |
| vF | 1,264 | 0.958（0.961） | 0.998（1.002） | 0.921（0.924） | 0.970（0.971） | 0.955（0.958） | 0.747（0.754） | 0.887（0.901） | 0.488（0.495） | 0.780（0.783） |
| vX | 2,398 | — | — | — | — | — | — | — | — | — |
| 負載單跑 GB/s | — | 1,757 | 1,535 | 1,628 | 942 | 1,824 | 3,524 | 1,664 | 2,298 | 2,293 |
| 負載在 vI 臂 | — | 754 | 992 | 686 | 589 | — | 3,179 | 1,690 | 1,841 | 1,420 |
| 負載在 vN 臂 | — | 678 | 587 | 895 | 725 | 678 | 2,606 | 1,410 | 2,284 | 2,279 |
| 負載在 vF 臂 | — | 440 | 598 | 415 | 479 | — | 2,408 | 1,751 | 1,565 | 1,344 |

- P1（decode 側 1 的組 1、2、3、7、8）的完整表在 `results/yld/yk7_961296/ymp_an.txt`。
- 「交錯共用」以 vI|pI 為準；「分開」＝vN|pF；「同色」＝vN|pN。

### 方法

- `src/pd/yld_mp.py`（設計見檔頭）、`src/pd/yld_mp_an.py`。新 kernel 在 `src/pd/yld_k.cu` 檔尾：`yk_mp_lat`、`yk_smids`、`yk_ctab`。
- job script `jobs/yk7.job.sh`（`-J yk7`，cpus 2，billing 2）。
- 結果在 `results/yld/yk7s_961292/`（smoke，不引用）與 `results/yld/yk7_961296/`：mp_q1.json、ymp.jsonl、ymp.log、ymp_an.txt、gpu.csv、slurm.out。
  - 原始延遲 mp_lat.npz 是二進位，不進 repo，留在 nano4 `/work/$USER/vp/yk7_961296/`。
  - .so 已刪。
- 重現：`python src/pd/yld_mp_an.py results/yld/yk7_961296`。
- 「負載在 vI／vF 臂」兩列由 `ymp.jsonl` 的 `load_GBs_in_arm` 取中位數，分析腳本只印 vN 那列。
- 節點 hgpn005：開頭 reasons 0x1，health2 GEMM 1.413 ms（參考 1.389，+1.7%）。

### 注意與偏離

- **觸發了預先登記的停止條件**（a8x4 與 911704 差 > 15%）。【推論】原因是分區組成（純對混合），不是量具錯誤。照規定停下回報，沒有加臂。
- 第一次正式投遞 961294 落在 hgpn008，開頭健康檢查看到 0x88（HW power brake），0 秒退出。重投 961296 時另外 exclude hgpn008。
- pmoe 型負載沒做（使用者空間無法讓連續 tensor 落在單一顏色），只用 pstr 型。
- smoke 後修了兩個量具錯誤（遮罩推導、clk 單位），已在送正式 job 前 commit 在登記下方。
- 離線編譯檢查時，曾用 `scp` 把 `yld_k.cu` 放到 nano4 的 `/tmp` 數秒，隨即刪除並確認不在。這違反「不散放 /tmp」，之後改用 ssh cat 串流到私有目錄。
- 沒有量 L2 複製與 crossbar 使用率。「每色上限約 2.3 TB/s」與「近側 SM 讀遠色會吃近側路徑」都是從 GB/s 型態推論。
- 比值都只在同 job、同分區內相除。與 911704 的比較都標為跨 job（同節點 hgpn005）。
- **SU**：961292 19 s、961294 0 s、961296 279 s，billing 2 → 約 0.83 SU。

## 不對稱分區：只把施壓者關進一色，受害者照讀兩色（2026-12-04；`jobs/yk8.job.sh`；smoke 961934 hgpn026、961938 hgpn037；單卡 billing=2，合計約 0.59 SU）——判否

**問題。** 上一節（961296）判「靜態 50／50」否，因為讀單色的受害者被卡在每色約 2.3 TB/s。但 prefill 的主要記憶體流量（fused_moe 讀權重）只需要約 1.07～1.16 TB/s，低於單色上限。這裡問反過來的切法：**只把施壓者（prefill 型負載）的資料放在一色，受害者（decode 型）照常讀兩色交錯**。受害者在另一色那一半沒有競爭，只在施壓者那色的一半跟它分；施壓者需求低於單色上限，關進一色應該幾乎不損失。也看中間比例：施壓者資料以比例 f 放色 0、1−f 放色 1（f＝0 全在色 1，f＝0.5 交錯）。

### 預先登記（送 job 前寫下，commit 時間為證）

- **程式。**
  - `src/pd/yld_mp2.py`（新）。Q1（還原顏色）原樣複製自 `yld_mp.py`；顏色是每次配置各自的，所以要重跑。Q1 的過關條件與停止條件不變。
  - `src/pd/yld_mp2_an.py`（新）。`src/pd/yld_k.cu` 不改（`yk_ctab` 本來就吃任意 chunk 表）。`yld_mp.py`／`yld_mp_an.py` 不動，上一節照舊可重現。
  - 投遞 `jobs/yk8.job.sh`（`-J yk8`，cpus 2，`--time` 20 分，exclude 與健康檢查照 yk7）。
- **分區（寫死，不依側別挑）。**
  - decode＝8-SM 組 0–4，與 911704 相同。依 961296 的組對照，預期是兩側混合 16／24；prefill＝其餘 92 SM，預期 50／42。
  - 實際組成照實記錄。綠色 context 建不起來就停，不退回別的組。
- **錨點閘門（程式內，任何負載臂之前）。**
  - 先跑 a8x4 與 vI 單跑各一次。
  - 若 a8x4 與 911704 的 4,044 GB/s（組 0–4 的 s8x4）差 > 15%，或 vI 比 a8x4 低 > 15%，就 exit 5，不跑負載臂。這是「出乎預期，停下回報」。
  - 正式 3 輪裡的單跑臂另外記，比值只除以同輪的單跑。
  - 911704 在 hgpn005。若這次不在 hgpn005，錨點比較就同時是跨 job、跨節點，回報時註明。
- **施壓者的表（f 是唯一變數）。**
  - 從負載區（pool 後 3/4）同一段 2.2·NL 個 chunk 裡取，只用 A／B 一致的 chunk。
  - 色 0 取 round(f·NL) 個、色 1 取其餘，各自在這段裡**等距抽樣**，合併後依位址排序。所以每個 f 的稀疏度相同（約 0.45），兩色細粒度混合，靜態分工下顏色比例不會隨進度漂移。
  - NL＝262,144 chunk（1 GB）。f ∈ {0, 0.25, 0.5, 1}，表名 p000、p025、p050、p100。
  - **f＝0（全在色 1）是主臂，即指示裡的「色 B」**。f＝1（全在色 0）是輔助：受害者 16／24、施壓者 50／42，兩色並不對稱。
  - pI＝連續 NL 個 chunk（自然交錯、不稀疏），只當參考。施壓者掉多少的分母是**同稀疏度的 p050**，不是 pI。因為 961296 的稀疏效應本身就有 3.5～6.5%（vX），拿 pI 當分母可能只因稀疏就超過 5%。
  - 每張表實際的色 0 比例都記錄下來。
- **負載兩檔。**
  - 在 p050 單跑上校正一次 (blocks/SM, U)，候選為 (1,1)(2,1)(3,1)(4,1)(1,4)(2,4)(3,4)。
  - lo＝最接近 1.1 TB/s（仿 pmoe 權重流量），hi＝最接近 1.8 TB/s（不可與 lo 相同）。
  - 同一組 (B, U) 用在所有 f。檔名以實際單跑 GB/s 標示。
- **受害者**（decode 分區，每次 256 MB，graph 約 1.5 ms）：
  - `vI`：yk_ctab 8 blk/SM × U4，讀連續 64 Ki chunk，即兩色交錯。這是主受害者。
  - `a8x4`：yk_stream_u，連續 256 MB，911704 的錨點。
  - `spin`、`clk`：clk 量 burst 內時脈。
- **臂（每輪）。**
  - 受害者 {spin, clk, vI, a8x4} 各自單跑。
  - 受害者 × 負載 {lo, hi} × {p000, p025, p050, p100, pI}。
  - 每個負載單跑（victim none），即問題 4「施壓者在各 f 的 GB/s」。
  - 共 54 臂；3 輪，每輪順序隨機。負載 40 ms ON／60 ms OFF、%globaltimer 探針判 on／off，都和 961296 相同。
- **判準（寫死；主檔 lo，raw 決定，÷spin 並列，方向不同時註明）。** 下面 R 都是 vI 的 GB/s on/alone。
  - R_sh＝vI|p050，R_f＝vI|p{f}。
  - 改善比例 imp(f)＝(R_f − R_sh) ÷ (1 − R_sh)。若 1 − R_sh < 0.02，代表沒有干擾可改善，該檔「無判定」。
  - 施壓者單跑掉幅 drop(f)＝1 − GB/s(p{f} 單跑) ÷ GB/s(p050 單跑)。
  - 在臂內防呆 guard(f)＝施壓者在 vI 臂內的 GB/s(p{f}) ÷ GB/s(p050)。若 < 0.95，表示受害者變好可能只是施壓者自己變小，該 f 的改善不算。
  - **值得往真實 kernel 做**：主檔 lo 的 imp(0) ≥ 0.5、drop(0) ≤ 0.05、guard(0) ≥ 0.95，三條同時成立。例如共用 0.93 → 不對稱 ≥ 0.965。
  - 否則判否：改善不到一半，或施壓者掉 > 5%，或 guard 不過。
  - hi 檔照同樣公式報，與 lo 方向不同時註明，不改判定。
  - f＝0.25 報 imp 與 drop，看是不是連續變化。f＝1 報同樣的數字；若 f＝0 不過但 f＝1 過（或反之），判定仍以 f＝0 為準，並註明「取決於顏色與側別組成」。
- **先驗（961296，純單側受害者，只當參考）**：交錯受害者 vI 在單色負載下，lo 是 0.990（同色 pN）、0.865（遠色 pF），共用 pI 是 0.927；hi 兩個單色都比共用差（0.451、0.377 對 0.572）。所以方向可能取決於施壓者那色相對於受害者 SM 的側別。這次受害者是混合分區，不能直接套。
- **時脈**：每臂記 burst 內的 clk MHz、nvidia-smi 的 0x4 與最低 MHz；raw 與 ÷spin 並列。
- **出乎預期就停下回報，不加臂。** 包括錨點閘門不過、Q1 不過、表的色 0 比例偏離 f 超過 0.02。
- **範圍。** 這裡的施壓者是合成的串流讀取，只代表「權重串流」那一部分。911704 已看到真實 pmoe 不只是匯流排分享（activation、寫回、L2／crossbar），所以就算判「值得做」，推到真實 kernel 也是【推論】。另外，真實權重要落在單色，得改 kernel 的索引或 driver（961296 已說明），這裡不處理。
- **smoke**：先投 `YM_SMOKE=1`（2 GB pool、0.15 s 臂、1 輪；錨點閘門只記錄不退出），只驗管線，數字不引用。量具若要修，寫在本登記下方、送正式 job 前 commit。

**smoke 961934（hgpn026，19 s）。** 管線全通：58 臂、Q1 過關、表的色 0 比例正好是 0／0.25／0.5／1、分區 16／24。量具沒有改，只把分析腳本輸出的小數四捨五入（commit 6e50973，送正式 job 後才 commit，純外觀）。smoke 數字不引用。

### 結論（job 961938，hgpn037，3 輪）

**判否。兩檔都不過，而且方向相反：把施壓者關進一色，受害者變得更差，施壓者自己也掉 7～9%。** 結果與登記的假設方向相反，屬於「出乎預期」，照規定停下回報，沒有加臂。

1. **錨點過關，也補上了 961296 缺的那個錨點。【已證】**
   - 組 0–4 實際是 16／24（混合）。施壓者 92 SM 是 50／42。
   - a8x4 單跑 **4,045 GB/s**（3 輪 4,039／4,045／4,046），與 911704 的 4,044 差 +0.0%。vI 3,877（a8x4 的 0.958）。
   - 這次在 hgpn037，所以與 911704 是跨 job、跨節點的比較。
   - 961296 的純單側 40 SM 只有 2,393～2,484。【推論，跨 job 跨節點】混合分區就是 961296 錨點偏低的原因，支持該節第 2 點的推論。
2. **主檔 lo（施壓者單跑約 1.1～1.2 TB/s）：f＝0 比共用差。【已證】**
   - 共用 R_sh＝vI|p050 **0.877**（÷spin 0.879）。
   - 不對稱 f＝0 是 **0.846**（0.849），imp＝**−0.25**。f＝0.25 是 0.871，imp −0.05。f＝1 是 0.813，imp −0.52。
   - 施壓者單跑：p050 1,195、p000 1,085（drop **9.2%**）、p025 1,184（0.9%）、p100 1,084（9.3%）。
   - 在臂內防呆 guard(0)＝634 ÷ 825＝0.77，也不過。
   - 三條判準全部不過。
3. **hi 檔（約 1.75 TB/s）方向相同。【已證】**
   - R_sh 0.821。f＝0 是 0.758（imp −0.36），f＝0.25 是 0.810（−0.06），f＝1 是 0.731（−0.51）。
   - 施壓者單跑掉幅：f＝0 7.4%、f＝0.25 1.5%、f＝1 7.2%。
4. **f 的效果是連續的，而且離 0.5 越遠越差。【已證】**
   - vI：lo 0.877 → 0.871 → 0.846（f＝0.5 → 0.25 → 0），hi 0.821 → 0.810 → 0.758。
   - a8x4 方向相同：lo 0.907 → 0.891 → 0.874。
   - f＝0 與 f＝1 不對稱（f＝1 更差），符合受害者 16／24、施壓者 50／42 的側別組成不對稱，但沒有拆開原因。
   - 同稀疏度的 p050 與連續的 pI 幾乎相同（lo 0.877 對 0.877、hi 0.821 對 0.821），所以表的稀疏本身不是因素。
5. **【推論】機制：交錯讀取的受害者被「較擠的那一色」卡住，空出來的那一色它用不上。**
   - 受害者以固定 50／50 讀兩色，所以它的 GB/s 最多是較擠那一色可用頻寬的 2 倍。色 A 那一半沒有競爭，但它的進度不會因此變快。
   - 施壓者全放一色時，那一色的總需求＝受害者的一半＋施壓者全部。用 on 時的實際 GB/s 算，被擠那一色在各臂的總量是：
     - lo f＝0：3,877 × 0.846 ÷ 2＋634 ≈ 2,274 GB/s。
     - hi f＝0：1,469＋860 ≈ 2,329。
     - lo f＝1：1,576＋600 ≈ 2,176。hi f＝1：1,417＋816 ≈ 2,233。
   - 全部 8 格（主表最後一列）都落在 **2.11～2.33 TB/s** 這一窄帶，接近 961296 量到的每色上限約 2.25～2.3 TB/s。共用 f＝0.5 也在帶內（lo 2,112、hi 2,170），所以這個加總**不能分辨**「共用沒撞到上限、不對稱才撞到」。能說的只是：每一臂較擠那一色的總量都差不多，與「較擠那色有上限、f 只決定上限裡施壓者分走多少」一致。
   - 照這個帳，施壓者集中到一色時，它在那一色分走的量從約一半變成全部，受害者在那一色能拿的就變少，另一半空著也救不回來。
   - 照同一個帳，不對稱要有效，受害者每色的需求加上施壓者要低於約 2.3 TB/s。以 lo 施壓者約 1.1 TB/s 來說，受害者總需求要低於約 2.4 TB/s。這次的受害者是 3.9～4.0 TB/s（混合 40 SM 單跑），遠高於這個值。這只是從數字型態推的，沒有直接量 per-color 的佔用率或 L2／crossbar 計數器。
6. **施壓者關進一色本身就會掉 7～9%。【已證：數字】【推論：原因】**
   - 這裡的施壓者是 U＝1 的延遲綁負載（lo＝2 blk/SM×U1，hi＝3×U1），校正時自動選到的。
   - `yk_ctab` 在這裡是靜態分工，一次呼叫要等最慢的 block 做完。f＝0 時，施壓者裡 50 顆側 0 的 SM 讀的全是遠色。
   - 用本 job 的 Q1 估算：遠色延遲 714 cycles 對交錯平均 627（(540＋714)÷2），是 1.14 倍，預估掉約 12%。實測掉 9.2%（lo）／7.4%（hi），同一量級。f＝1 時換成 42 顆側 1 的 SM 讀遠色，掉幅也相近（9.3%／7.2%）。
   - 所以這 7～9% 比較像**這個載具**（靜態分工＋延遲綁）的性質，**既不證實也不否定**「1.1 TB/s 的需求放得進單色」。真實 fused_moe 若是需求綁，掉幅可能小很多。
   - 判否不依賴這一點：只看第 2、3 點的受害者比值（imp 是負的），就已經不過。
7. **時脈沒有混淆。【已證】**
   - 30 個 vI／a8x4 臂都沒有 0x4，nvidia-smi 最低 1,980 MHz。clk 在 burst 內 1,979 MHz，spin on/alone 1.003。raw 與 ÷spin 差 ≤ 0.003。
   - 3 輪散布：vI 每格 ≤ 0.003，a8x4 ≤ 0.002。
8. **範圍。** 施壓者是合成串流，只代表權重串流那一部分。
   - 對**高需求**的受害者（像這次 3.9～4.0 TB/s），【推論】真實 kernel 也不會比較好：真實 pmoe 只會再多 activation／寫回流量，讓較擠那一色更擠。
   - **沒有回答的是低需求受害者**：照第 5 點的帳，受害者總需求低於約 2.4 TB/s 時，不對稱切法可能有用。這次沒有量真實 decode kernel 落在哪個需求，也沒有低需求受害者的臂（照規定不加臂），留給使用者決定要不要另外登記。

**job 961938 主表**（受害者在組 0–4，16／24；施壓者 92 SM；3 輪中位數；受害者 GB/s on/alone raw（÷spin））：

| 受害者 | 單跑 GB/s | lo_p000 | lo_p025 | lo_p050 | lo_p100 | lo_pI | hi_p000 | hi_p025 | hi_p050 | hi_p100 | hi_pI |
|--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| spin（時間比） | — | 1.003 | 1.003 | 1.003 | 1.003 | 1.003 | 1.003 | 1.003 | 1.003 | 1.003 | 1.003 |
| vI | 3,877 | **0.846（0.849）** | 0.871（0.873） | **0.877（0.879）** | 0.813（0.815） | 0.877（0.880） | **0.758（0.760）** | 0.810（0.813） | **0.821（0.824）** | 0.731（0.733） | 0.821（0.824） |
| a8x4 | 4,045 | 0.874（0.877） | 0.891（0.893） | 0.907（0.909） | 0.847（0.849） | 0.909（0.911） | 0.788（0.791） | 0.821（0.824） | 0.854（0.856） | 0.780（0.783） | 0.864（0.867） |
| 施壓者單跑 GB/s | — | 1,085 | 1,184 | 1,195 | 1,084 | 1,189 | 1,636 | 1,740 | 1,767 | 1,639 | 1,763 |
| 施壓者在 vI 臂 | — | 634 | 769 | 825 | 600 | 819 | 860 | 947 | 1,155 | 816 | 1,159 |
| 施壓者在 a8x4 臂 | — | 533 | 586 | 526 | 444 | 536 | 755 | 815 | 801 | 631 | 779 |
| 較擠那色總量（推算） | — | 2,274 | 2,265 | 2,112 | 2,176 | — | 2,329 | 2,280 | 2,170 | 2,233 | — |

- p000＝全在色 1（「色 B」，主臂）；p050＝同稀疏度交錯（共用）；p100＝全在色 0；pI＝連續交錯（參考）。
- 判定數字：lo imp(0) −0.25、drop(0) 9.2%、guard(0) 0.77；hi imp(0) −0.36、drop(0) 7.4%、guard(0) 0.74。
- 「較擠那色總量」＝vI 單跑 3,877 × 比值 ÷ 2＋max(f, 1−f) × 施壓者在 vI 臂的 GB/s（單位 GB/s）。是推算，不是量測。

### 方法

- `src/pd/yld_mp2.py`（設計見檔頭）、`src/pd/yld_mp2_an.py`；kernel 沿用 `src/pd/yld_k.cu`（未改）。job script `jobs/yk8.job.sh`（`-J yk8`，cpus 2，billing 2）。
- 結果在 `results/yld/yk8s_961934/`（smoke，不引用）與 `results/yld/yk8_961938/`：mp_q1.json、ymp.jsonl、ymp.log、ymp_an.txt、gpu.csv、slurm.out。原始延遲 mp_lat.npz 是二進位，不進 repo，留在 nano4 `/work/$USER/vp/yk8_961938/`。
- 重現：`python src/pd/yld_mp2_an.py results/yld/yk8_961938`。
- Q1：一致率 0.9995，SM A gap 174 cycles（近 540／遠 714），側別 66／66，遮罩 171，與 961296 相同。
- 負載校正（p050 單跑）：(1,1) 608、(2,1) 1,197、(3,1) 1,764、(4,1) 2,151、(1,4) 1,721、(2,4) 3,085、(3,4) 3,961 GB/s → lo＝(2,1)、hi＝(3,1)。
- 節點 hgpn037：開頭 reasons 0x1，health2 GEMM 1.361 ms（參考 1.394）。

### 注意與偏離

- 沒有偏離登記。分析腳本的小數四捨五入在正式 job 送出後才 commit（純外觀，不影響數字）。
- 錨點比較（對 911704）是跨 job、跨節點（hgpn037 對 hgpn005）。
- 第 5 點的「被擠那一色撞到上限」是用 GB/s 加總推的，沒有量 per-color 佔用率或 L2／crossbar 計數器。
- 施壓者是延遲綁的 U＝1 形狀（校正自動選出），第 6 點的掉幅可能高估了需求綁負載的掉幅。
- **SU**：961934 19 s、961938 195 s，billing 2 → 約 0.59 SU。


## 一個 process 對兩個 process（MPS）：PD 架構比較（2026-12-02 登記；2026-12-03 job 961238；SU 1.51）

**問題。** Bullet 式的同卡 PD 是兩個 process（prefill process P＋decode process D，跑在 MPS 下，D 的 stream priority −1，權重與 KV 用 CUDA IPC 共用）。我們的 pd_prio_go 是一個 process、兩條 stream、整卡、不切 SM，decode stream priority −1，prefill 由 worker thread 送出。要回答：兩個 process 是比較好還是比較壞，各因素的收益與損失各多大。立場中立，兩個方向都可能。

**狀態（2026-12-03）。** 實驗已跑完（job 961238，25a-hgpn002，4 分 31 秒，1.51 SU），結果見下方「結果（job 961238）」。判準照 7b79f2f 登記的原樣套用，沒有修正。

> [!superseded] 被 2026-12-03 job 961238 取代：以下是 12-02 送不出 job 時的狀態，保留作稽核軌跡。

**狀態（2026-12-02）。**
- 預先登記、microbench 腳本、job script、0 SU 的因素分析都已完成，放在本節。
- **實驗沒有跑**：`ssh nano4` 回 `Permission denied (keyboard-interactive)`，表示 ControlMaster 不在了；`nano4-via-home` 連線逾時。依規則停下，不重試，要使用者先執行 `! ssh nano4` 重新認證。
- 所以因素 1、2（跨 client 的 priority、MPS 本身的開銷）目前是【待量】。因素 3、4 的結論來自讀碼與既有量測，不依賴這個 job。

### 預先登記的判準（送 job 前寫下，commit 時間為證）

- **量法。** `src/pd/mps_bench.py`（設計見檔頭）。和 `yld_bench.py` stock m0 用同樣的 kernel 與節奏：
  - decode：stock FA3 decode bs128 ctx2048（頁面打散），由 host 控制間隔（前一個呼叫完成後等 U(100, 500) µs）。lat＝ev1−ev0，react＝evp−ev0（1 個 CTA 的探針，量「decode stream 拿到第一個 SM 要多久」）。
  - prefill：在 priority 0 的 stream 上連續送 CUDA graph replay（最多排 2 個）。種類：
    - persistent FA3 prefill c4096+n2048、c16384+n2048；
    - **非 persistent 的 Triton fused_moe**（fp8 w8a8 block 128，M=2048，128 expert top-8，自己一份約 600 MB 權重）。
  - 每個 decode 呼叫與每個 prefill 呼叫前後都有 %globaltimer 探針。globaltimer 是全卡共用的時間，跨 process 可以比，用來證明兩個 process 的工作真的重疊（overlap）。
  - 每 16 個 decode 呼叫後（在 ev0..ev1 之外）跑 1 個 CTA 的時脈探針（clock64÷globaltimer），量 burst 內的 SM 時脈；只有 prefill 的臂改在旁邊一條 stream 上每 2 ms 跑一次。nvidia-smi 100 ms 的數字只當輔助。
- **臂。** 每個 rep 有兩個 session，順序每個 rep 對調。worker 是長駐 process，各自綁在不同的 core。
  - session「one」（不開 MPS）：
    - soloD、soloP:k（單跑）
    - **C1**：一個 process，decode −1＋prefill 0（＝yld_bench stock m0，對照）
    - **C0**：一個 process，decode 0＋prefill 0（控制組：這種負載下 priority 本身有沒有作用）
    - **T1**：兩個 process、不開 MPS（時間切片），只當參考，每臂上限 1.5 s。
  - session「mps」（使用者 MPS daemon，不設 `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE`）：
    - soloD、soloP:k（MPS 開銷）
    - **C1m**：一個 process 在 MPS 下（把「MPS」和「兩個 process」分開）
    - **M1**：W1 decode −1、W2 prefill（Bullet 式）
    - **M0**：W1 decode 0、W2 prefill（priority 能不能跨 MPS client）
    - **M1lo**：W1 decode −1、W3 prefill，W3 設 `CUDA_MPS_CLIENT_PRIORITY=1`（MPS 層級的 client priority；探索性，driver 不支援就等同 M1）
  - 3 個 rep；每臂 800 個 decode 呼叫或 3 s 上限。C0 與 C1m 是送出前就決定的控制組，不是看到結果才加的臂。
- **判定負載＝fused_moe（非 persistent）。** persistent FA3 的 grid 等於 SM 數，佔住之後高優先權也搶不到（yk1 893717：一個 process 裡 stock0 的 decode p99 就已是單跑的 1.8～11 倍）。所以 FA3 兩種只當次要，不用來判。
- 指標＝decode 的 react p99 與 lat p99，取 3 個 rep 的中位數。
  - **P0（priority 在一個 process 內有作用）**：C0／C1 的 react p99 ≥ 1.5，或 lat p99 ≥ 1.3。P0 不成立時，因素 1 在該負載上判為「無法判定（priority 本來就沒作用）」。
  - **P1（priority 能跨 MPS client）**：兩個條件都要成立：
    - M1 的 react p99 與 lat p99 都 ≤ 1.10×C1m＋10 µs（主比較是 C1m；也列 M1／C1）；
    - M0／M1 的 react p99 ≥ 1.5，或 lat p99 ≥ 1.3。
  - **P2（priority 不能跨 client）**：P0 成立，而且 M1 和 M0 的 react p99、lat p99 差距都在 ±10% 內。⇒ 兩個 process 失去 decode 保護，對 Bullet 式設計是決定性的負面結果。
  - 介於兩者之間判「部分」，列出比值。
- **MPS 開銷（因素 2）。**
  - soloD 的 lat p50 與 soloP 的每次呼叫時間，MPS 對 one 在 ±3% 內，判可忽略。
  - C1m 對 C1 的 react／lat p99 在 ±10% 內，判可忽略。
- **prefill 側。** M1 對 C1（以及對 C1m）的 prefill 每次呼叫時間在 ±5% 內判相同，否則列出方向。
- **有效性（不成立就作廢該臂；整體不成立就停下回報，不加臂）：**
  - 兩個 process 的臂 overlap ≥ 0.8；
  - FA3 側取樣 n_bad＝0，decode 輸出與參考逐位元相同；
  - MPS 的 `get_client_list` 包含 worker 的 pid；
  - 每個 worker 記錄的 stream priority 是 −1／0（`priority_range` 也記下來；如果 MPS 下 range 塌掉，這本身就回答了因素 1）；
  - soloD 在兩個 session 間差距 ≤ 10%。
- **時脈。** 每臂列 in-kernel 時脈 p50。M1 對 C1m 的比較，時脈差距 > 3% 時標為混淆。
- **出乎預期就停下回報，不加臂、不追加 job**（例如 MPS daemon 起不來、client 看不到 GPU、priority range 塌掉、數值改變）。

**送出前的量具修正（2026-12-02，判準與門檻不變）。**
- 讀 stream priority 改用 `getattr`，避免舊版 torch 沒有這個屬性時整個 session 掛掉。
- 兩個 process 的臂裡，P process 不再在 priority −1 的 stream 上跑時脈探針，讓 M1／M0 的 P 端全部都是 priority 0（時脈改由 D 端探針量）。
- coordinator 與 nvidia-smi 取樣綁在第 4 個 core（worker 用前 3 個）。
- 等 worker ready 的上限從 600 s 改成 240 s；coordinator 預算 330 s、外層 timeout 450 s，最壞約 9.5 分鐘 ≈ 3.2 SU。
- 送出前要在登入節點用 venv 的 Python 跑一次 `MB_FAKE=1` 乾跑；本機乾跑用的是 Python 3.14。

### 0 SU 的結論（因素 3、4；實驗前就能下的部分）

1. **GIL 不是兩個 process 才有的優勢。【推論，讀碼】**
   - SGLang 0.5.19 已經有 **full prefill CUDA graph**：`cuda_graph_config.py:55-63` 允許 prefill 用 `full`，每個 num_tokens bucket 錄一整個 forward；FA backend 的 `_init_full_cg_prefill_metadata`（`flashattention_backend.py:601`）把 max_seqlen_q／k 寫死成 bucket 的上限，實際長度從 device 上的 cu_seqlens／cache_seqlens 讀。
   - 限制是 FA backend 只支援 `page_size == 1`（`_init_full_cg_prefill_metadata` 遇到其他 page size 直接 raise）。**正式的 pd_prio_go 臂是 `pdpriogo_p256_v3`（page 256，v6 decode attention 需要它，見 ~1934、~2812），所以不能直接用。**
     - 要用就得二選一：把 FA 的 full-CG prefill metadata 擴充到 page 256（page table 改成以 page 為單位，工作量中等、未評估），或退回 page 1 而失去 v6。
     - pdmux 路徑能不能選到 `full` backend（例如 `supports_full_cuda_graph_chunked_prefix` 的 assert）也沒有驗證。
   - breakable graph 會斷，是因為 attention 的 metadata 每次 replay 都要在 graph 外重算（`breakable_cuda_graph_backend.py` 檔頭）。full backend 改成把 metadata 放在固定 buffer 裡、replay 前原地更新，所以 48 個斷點都不需要了。
   - 代價：
     - 要補到 bucket 的 padding；
     - 每個 graph 的 request 槽數固定（`full_prefill_max_req`，超過就退回 eager）；
     - 上游標成 experimental；
     - pyhook41 的私有 pool 與 capture stream 修補是寫在 breakable backend 模組上的，要移植到 full backend；
     - 沒有測過。
   - 如果能用，一個 process 就能同時去掉並行時多出來的空檔（GIL 搶奪）和 solo 時就有的空檔（斷點本身）。兩個 process 只能去掉前者，因為 P process 自己的 breakable graph 還是有 48 個斷點。
   - 所以「GIL 是兩個 process 才有的優勢」**在 page 256 下目前成立**，除非先完成上述擴充。這一點把原本的判斷改成有條件的。
2. **兩個 process 去掉 GIL 的上限很小。【推估】**
   - 852001：prefill span 32.6 ms（solo）對 52.3 ms（13 req/s），其中 kernel 忙碌 ×1.52 是大頭。空檔：
     - 以占比算，只多 6.7 個百分點（7.6%→14.3%）。
     - 以絕對時間算，solo 3.3 ms（32.6−29.3）、並行 7.7 ms（52.3−44.6）。斷點的 CPU 成本是絕對時間，所以兩個 process 能拿掉的是 4.4 ms，等於 r13 span 的 8.4%。
     - 兩種算法當成範圍：S −6.7%～−8.4%。
   - 852950：每次 prefill 約 51 ms（25.06 ms/1k × 2,048），平均排隊 44.8 ms。用 Wq ∝ ρ/(1−ρ)·S（CV 不變）換算：

| ρ（prefill 槽忙碌率） | 兩個 process 的上限（S −6.7%～−8.4%） | 一個 process＋full graph 的上限（S −14.7%，要先解決 page 256） |
|--|--|--|
| 0.65（851110 的執行占比） | 排隊 ×0.77～×0.72（−10～−13 ms）＋執行 −3.4～−4.3 ms → TTFT 平均約 **−14～−17 ms** | ×0.57（−19 ms）＋−7.5 ms → 約 **−27 ms** |
| 0.87（敏感度；A0 eager 時代） | ×0.60～×0.53 → 約 −21～−25 ms | ×0.37 → 約 −36 ms |
| 0.97（敏感度） | ×0.28～×0.22 → 約 −36～−39 ms | ×0.13 → 約 −46 ms |

   - 驗證模型：`_kE`（bucket 加密，eager 從 18% 降到 6%）實測排隊 44.8→37.8 ms（×0.84）。在 ρ＝0.65 下，這等於 S 減少約 4.5%，量級合理。
   - 「並行時多出來的空檔都來自 GIL」本身是推論（852001／852831）。如果有一部分是斷點處 eager attention 在 GPU 上被 decode 擠，兩個 process 連這 6.7 pp 也拿不全。
   - full graph 那欄是上限：graph 內的 kernel 之間仍有小空檔。
   - decode 迴圈在 13 req/s 時有 15% 的時間在等 GIL（852831，被 py-spy 暫停扭曲過，只能看相對大小）。但 `_kG500` 把交接間隔縮短 10 倍，P99 TBT 沒有改善（26.0→27.3 ms），860346 的停頓分析也把 GIL 判為次要。所以兩個 process 在 decode 側的 GIL 收益推論是小的（未量）。
3. **KV／權重共用。**
   - 有 IPC 時不重複放權重。多出來的是第二個 CUDA context、MPS server，以及 P process 自己的 allocator 快取。【推估】0.5～1.5 GiB。Qwen3-30B-A3B 的 KV 是 48 層×4 kv head×128×2×2 B＝96 KiB／token，所以約 0.6～1.6 萬 token，是 colocate KV（89.5 萬）的 0.6～1.8%。這次 job 會記錄每個 worker 的 `mem_get_info`。
   - 沒有 IPC 的原生 PD（E）兩份權重，D 的 KV 只剩 61 萬（68%）。【已證】
4. **KV 交接。**
   - 一個 process：合併只是 Python 物件，gdone→merge p50 6 ms，主要是等 decode 步結束（851110）。
   - 兩個 process：Bullet 用 ZMQ 送 rid、ids、`req_pool_idx`（`bullet/req_rpc.py`），每批多一次序列化與 socket，【推估】數十到數百 µs，相對 50 ms 的 prefill 不到 0.5%。
   - 但跨 process 的 KV「寫完才讀」需要 IPC event 或 host 同步。semi-PD 是靠 `.tolist()` 的隱含同步（PORT_SPEC §4.1），Bullet 沒有明確處理。這是新的正確性風險，不是速度問題。
5. **allocator 協調。** Bullet 的 free list 每次配置／釋放都用 `fcntl.flock`（`bullet/smem_mutex.py:44`），【推估】每次幾 µs。decode 每步配置一次，可忽略。風險在正確性（兩邊同時改 `req_to_token`）。
6. **radix／prefix cache。** semi-PD 公開版關掉 radix（`server_args.py:326-331`），移植評估也列「要放棄 radix 與 mixed」（PORT_SPEC §4.3、§5）。
   - 我們的 (a)～(d) 幾乎沒有共用 prefix，所以對現有分數影響約 0。【推論】
   - 有共用 system prompt 的真實負載會損失。這是設計上的成本，不是我們 benchmark 量得到的。
   - P6（依 SLO 退回 colocate／mixed-chunk）跨兩個 process 也更難做。
7. **穩健性。【推論】**
   - 一個 process 吃過的一類 bug 會因為 process 隔離而消失：
     - decode 與 prefill graph 共用 graph pool 的競爭（MEASURE ~914）；
     - GraphSharedOutput；
     - fence2／延後釋放的 allocator 跨 stream 重用；
     - breakable graph 在執行時換掉共用的 `layer_model.forward`（~2893）；
     - EAGLE3 不 sync 的競態。
   - 但會換來另一類：
     - 跨 process 的 KV 寫讀順序；
     - 共用 allocator 的鎖；
     - IPC handle 的生命週期；
     - 一個 process 掛掉時另一個怎麼辦。
   - 不是淨消除，是換一類 bug。工程成本「大」（PORT_SPEC §4.3：0.5.19 要改七處核心檔）。
8. **既有證據裡偏向兩個 process 的一筆（有混淆）。**
   - 860346 的停頓分析：原生 PD＋MPS 的長停頓沒有集中在 prefill 期間（×1.07），pd_prio_go 是 ×2.52。
   - 但那一臂 P、D 各被限制在 50% thread，prefill 慢很多（TTFT p50 348 對 184 ms），單位時間打出的記憶體流量少，decode 的基準步間隔也比較慢。
   - 所以它分不出「兩個 process」和「各 50%」，不能當成兩個 process 的證據。本節的 microbench 刻意不設百分比，就是要把這兩件事分開。

### 因素表

| 因素 | 對「兩個 process」的方向 | 量級 | 證據狀態 |
|--|--|--|--|
| 1 跨 MPS client 的 stream priority | **打平**：priority 能跨 MPS client（P1），兩個 process 保有 decode 保護 | fused_moe：M1／C1m react p99 1.11（+1.4 µs）、lat p99 1.01；M0／M1 react ×14.5、lat ×2.02。persistent FA3 下 P0 不成立（兩種設計都擋不住，同 yk1） | 【已證】961238（microbench） |
| 2 MPS 本身的開銷（不設百分比） | 0 | soloD lat p50 mps/one 1.006；soloP 0.999～1.004；C1m／C1 p99 0.98～1.03 | 【已證】961238 |
| 3a prefill 的 GIL 空檔 | ＋ | prefill span −6.7%～−8.4% → TTFT 平均約 −14～−17 ms（ρ 0.65）、−21～−25 ms（ρ 0.87） | 【推估】依 852001／852950 |
| 3b 同一件事用一個 process＋full prefill graph | 若可用，一個 process 也拿得到，而且更多 | S −14.7%（上限）→ 約 −27～−36 ms；**但 FA full-CG 只支援 page 1，正式臂是 page 256**，要先擴充（或放棄 v6），還要移植私有 pool／capture stream，上游標 experimental | 【推論：讀碼】未測；目前不可直接用 |
| 3c decode 迴圈的 GIL | ＋，小 | 未量；`_kG500` 對 P99 TBT 無效 | 【推論】 |
| 4a 記憶體（有 IPC） | − 小 | 每個 process 的非 torch 開銷（context 等）約 0.55～0.7 GiB；MPS server 量不出額外佔用 → 多一個 process ≈ 0.5～0.7 GiB ≈ KV 0.6～0.85%（P 端 allocator 快取另計） | context 部分【已證】961238；serving 時 P 端快取【推估】 |
| 4a' 記憶體（沒有 IPC，原生 PD） | − 大 | D 的 KV 只剩 68% | 【已證】E |
| 4b KV 交接 | − 很小（速度）；− 風險（寫讀順序） | ZMQ 每批約數十～數百 µs，小於 prefill 的 0.5% | 【推估】 |
| 4c allocator 協調 | − 很小（速度）；− 風險 | flock 每次約數 µs | 【推估】 |
| 4d radix／prefix cache | −（真實負載）；0（我們的 benchmark） | 依 prefix 命中率 | 【推論：讀碼】 |
| 4e 穩健性 | ±（換一類 bug） | — | 【推論】 |
| 4f 工程成本 | − 大 | 改七處核心檔 | 【推論：讀碼】PORT_SPEC |

### 結果（job 961238，2026-12-03）

- 節點 25a-hgpn002，H200，driver 580.65.06，compute mode Default，開頭 clocks_event_reasons 0x1（idle），health2 GEMM 1.384 ms（參考 1.389）。
- 4 分 31 秒，`billing=4` → **1.51 SU**（4 × 271/3600 × 5）。預估 6～8 分，實際 worker 起得比預估快。
- session 順序 one0、mps0、mps1、one1、one2、mps2，每臂 3 個 rep，共 89 臂，沒有 SESSION ERROR。
- 原始資料：`results/yld/yk6_961238/`（mb.log、mb_an.txt、slurm.out、worker log、MPS log）。`mb.jsonl`（9 MB，逐呼叫原始值）不進 repo，留在本機與 nano4 `/work/$USER/vp/yk6_961238/`。

**有效性（逐條核對，全部成立）。**
- 兩個 process 的臂 overlap 0.985～0.995（≥ 0.8）。T1 0.965～0.993。
- 所有臂 n_bad＝0、decode 逐位元相同；參考輸出 hash（3 種 prefill＋decode）在 one 與 mps 兩種 session 完全一致 → MPS 沒有改變數值。
- 三個 MPS session 的 `get_client_list` 都含三個 worker 的 pid。
- 每個 worker 的 `priority_range` 在 MPS 下仍是 [0, −3]（沒有塌掉）；每臂記錄的 decode stream priority：C1／C1m／M1／M1lo／T1／soloD＝−1，C0／M0＝0。prefill stream 的 priority 不是逐臂記錄，而是每個 worker ready 時記一筆 `prio_pre: 0`（全部 worker 都是 0）。
- soloD lat p50 one 173.1 µs、mps 174.2 µs（差 0.6%，≤ 10%）。
- 時脈：fused_moe 的 M1 對 C1m in-kernel 時脈 p50 1,683.9 對 1,692.0 MHz（差 0.5%，≤ 3%），不混淆。FA3 兩種差 < 0.1%。
- MPS daemon 每個 session 結束都 `quit`，三個 session 的 control.log 都有「Exit with status 0」；job 結尾沒有 leftover MPS process。

**主表（decode p99，µs；3 個 rep 的中位數）。**

| prefill 負載 | 指標 | C1（一個 process） | C0（一個 process，無 prio） | C1m（一個 process＋MPS） | **M1（兩個 process＋MPS，Bullet 式）** | M0（兩個 process，無 prio） | M1lo（client prio 1） | T1（兩個 process，時間切片，參考） | soloD one／mps |
|--|--|--|--|--|--|--|--|--|--|
| **fused_moe（判定）** | react p99 | 12.4 | 175.8 | 12.3 | **13.6** | 197.4 | 12.4 | 5.2 | 8.4／8.2 |
| | lat p99 | 196.6 | 473.3 | 196.9 | **199.3** | 401.8 | 197.2 | 162.3 | 178.4／179.2 |
| | prefill µs/call | 559.2 | 548.3 | 561.1 | **568.0** | 551.3 | 568.7 | 547.2 | soloP 448.1／447.6 |
| FA3 c4096+n2048 | react p99 | 245.3 | 243.7 | 244.9 | 242.2 | 244.1 | 244.5 | 5.2 | |
| | lat p99 | 708.0 | 725.3 | 727.9 | 721.0 | 721.9 | 721.2 | 163.3 | |
| | prefill µs/call | 362.8 | 362.8 | 365.0 | 364.5 | 363.8 | 367.7 | 383.8 | soloP 316.9／318.1 |
| FA3 c16384+n2048 | react p99 | 786.3 | 798.9 | 785.2 | 799.4 | 831.8 | 806.0 | 5.2 | |
| | lat p99 | 2,077.2 | 2,115.5 | 2,030.3 | 2,058.7 | 2,159.5 | 2,040.5 | 164.2 | |
| | prefill µs/call | 1,078.6 | 1,077.4 | 1,081.2 | 1,078.8 | 1,077.8 | 1,078.6 | 1,221.9 | soloP 1,006.7／1,005.2 |

**依預先登記的判準。**
1. **P0（priority 在一個 process 內有作用）。【已證】**
   - fused_moe：C0／C1 react p99 ×14.2、lat p99 ×2.41 → 成立。
   - FA3 兩種：C0／C1 都在 0.99～1.02 → 不成立，因素 1 在 FA3 上「無法判定」，和 yk1 一致（persistent grid 佔滿 SM，高優先權也搶不到）。
2. **P1（priority 能跨 MPS client）在判定負載 fused_moe 上成立。【已證】**
   - P1a：M1 react p99 13.6 µs ≤ 1.10×12.3＋10＝23.5 µs；lat p99 199.3 ≤ 226.6 µs。成立。
     - 註：react 的相對比值是 1.11，略超過 1.10，是靠登記的 +10 µs 絕對寬限才過的（差 1.4 µs）。lat 只差 1.2%。
   - P1b：M0／M1 react p99 ×14.5、lat p99 ×2.02 → 成立。
   - P2 不成立（M1 與 M0 差遠超過 ±10%）。
   - ⇒ **Bullet 式設計在 MPS 下保有 decode 的 stream priority 保護，程度和一個 process（C1）幾乎一樣。**
3. **MPS 本身的開銷可忽略。【已證】**
   - soloD lat p50 mps/one 1.006、react p50 0.98；soloP 每次呼叫 mps/one 0.999（moe）、1.004（FA3 4k）、0.999（FA3 16k），全在 ±3% 內。
   - C1m／C1：react p99 0.99～1.00、lat p99 0.98～1.03，全在 ±10% 內。
4. **prefill 側相同。【已證】**
   - fused_moe：M1／C1 1.016、M1／C1m 1.012（±5% 內）。FA3：M1／C1 1.000～1.005。
   - 附帶觀察：decode 用 −1 時 prefill 慢約 2～3%（moe C1 559.2 對 C0 548.3；M1 568.0 對 M0 551.3），是 decode 搶先的正常代價，一個 process 與兩個 process 一樣。
5. **一個 process 對兩個 process，在判定負載下的 decode 延遲與 prefill 拉長。【已證，microbench】**
   - decode：M1 對 C1 react p99 +1.3 µs（1.10）、lat p99 +2.7 µs（1.014）。
   - prefill：M1 對 C1 +1.6%（568.0 對 559.2 µs/call）。
   - 兩者都在登記門檻內，判「相同」。
6. **M1lo（MPS client priority 1，探索性）。【已證：無可量效果】** M1lo／M1 react 0.91、lat 0.99，prefill 568.7 對 568.0。MPS log 沒有顯示 client priority 被套用的訊息，所以分不出「driver 沒套用」和「stream priority 已經夠了」。
7. **CUDA IPC。【已證】** 64 MB 匯出／開啟兩種 session 都成功，開啟 0.57～0.76 ms，第一次讀 7.9～9.2 ms。
8. **記憶體（因素 4a）。【已證：microbench 的 context 部分】**
   - one session：兩個 worker 都 ready 後已用 9.68 GiB，扣掉 torch reserved 2×4.17 → 非 torch 1.34 GiB，每個 process 約 0.67 GiB。
   - mps session：三個 client ready 後已用 14.1～14.6 GiB，扣掉 3×4.17 → 非 torch 1.6～2.1 GiB（含 MPS server），每個 client 約 0.54～0.69 GiB，MPS server 量不出額外佔用。
   - ⇒ 多一個 process 約 0.5～0.7 GiB ≈ 0.55～0.76 萬 token ≈ colocate KV 的 0.6～0.85%。serving 時 P process 自己的 allocator 快取不在此內【推估】。
9. **T1（不開 MPS 的時間切片，參考）：未解釋的觀察。** decode lat p99 160～164 µs、react p99 5.2 µs，比 soloD（178／8.4）還低；prefill 在 FA3 16k 下慢 13%（1,221.9 對 1,078.6）。這可能是時間切片下 event 計時的語意不同（decode 呼叫只落在自己的時間片內），**沒有驗證，不採用**；T1 只是參考臂，不影響判準。

**更新後的判斷（取代下方「暫定判斷」裡依因素 1 分支的部分）。【推論，依上列已證結果】**
- 因素 1 判 P1、因素 2 可忽略，走的是「暫定判斷」第二個分支：**兩個 process 在 GPU 排程上和一個 process 打平**，沒有決定性的優劣。
- 剩下的差別全在因素 3、4：兩個 process 的速度收益只有 GIL（上限 TTFT 平均約 −14～−17 ms，ρ 0.65，【推估】），代價是記憶體約 0.6～0.85%（已證）＋radix／mixed 退回、跨 process 的寫讀順序風險、大量工程（【推論】）。
- 一個 process 想拿到同樣收益要先把 FA full-CG prefill metadata 擴充到 page 256（3b）；那是決定方向的下一個量測，仍未做（需要 serving job）。
- 限制：這是單卡 microbench（C1 沒有 GIL 競爭、prefill 用固定 graph replay），只回答「GPU 排程層面兩個 process 有沒有吃虧」，不回答 serving 端的 TTFT／TBT。

**偏離。**
- `cpus-per-task` 用 4（job script 原樣），不是一般規則的 2。原因：預先登記的量法要求 worker 各綁一顆 core、coordinator 與 nvidia-smi 取樣綁第 4 顆（`mps_bench.py` 只在 ≥ 4 顆時綁 coordinator；2 顆時 W3 會和 W1 共用 core，直接污染 M1lo 與所有臂的 decode p99）。代價約多 0.75 SU。
- 登入節點乾跑：第一次沒帶 `MPS_BASE` 在 mps session 失敗（環境問題，不是 harness 的 bug）；第二次帶 `MPS_BASE` 並用假的 `nvidia-cuda-mps-control`（不在登入節點起真 daemon），2 rep 跑完 rc 0。venv 的 Python 3.11.15、torch 2.13.0+cu130，`torch.cuda.Stream(priority=…)` 與 `priority_range()`（[0, −3]）都存在。
- `mps help` 回「Unknown command」（只是記錄用的指令，無影響）。
- `mb.jsonl`（9 MB 逐呼叫原始值）沒有 commit，留在本機與 nano4；repo 裡有 `mb_an.txt` 摘要與所有 log。
- 判準、臂、門檻都沒有改動。
- 【已證】的適用範圍：H200、driver 580.65.06、單卡、n＝3 rep。

> [!superseded] 被上方「結果（job 961238）」與「更新後的判斷」取代：因素 1 已判 P1、因素 2 已判可忽略；下面的分支保留作稽核軌跡。

**暫定判斷：有條件，取決於因素 1、2 與 page 256 的 full graph。【推論】**
- **若因素 1 判 P2**（priority 不能跨 client）：兩個 process 明確變差。只能退回 MPS 百分比硬切，也就是 E 那種用 TTFT 換 decode 穩定的取捨。這是決定性的。
- **若因素 1 判 P1、且因素 2 可忽略**：
  - 兩個 process 的速度收益只有 GIL 這一項，上限約 TTFT 平均 −14～−17 ms（ρ 0.65）。要付 4a～4f 的成本：記憶體約 1%、radix 與 mixed 退回、跨 process 的正確性風險、大量工程。
  - 一個 process 要拿到同樣（或更多）的收益，前提是 full prefill graph 能在 page 256 下用。目前不能直接用，要先擴充 FA 的 full-CG metadata。
  - 所以那時候的比較是「擴充 page 256 的 full-CG」對「整套雙 process＋IPC」。前者工作量小得多，這是傾向一個 process 的理由，但未經量測。
- **若因素 1 判「無法判定」（P0 不成立）**：priority 對該負載本來就沒用，兩種設計的 decode 保護一樣差，結論退回到因素 3、4 的比較（同上一點）。

### 方法

- `src/pd/mps_bench.py`：coordinator＋worker 同一個檔案。`coord` 負責起停 MPS daemon、spawn worker、跑 rep；`worker` 從 stdin 收 JSON 指令。`MB_FAKE=1` 是只跑協定、不碰 CUDA 的乾跑，本機已用它驗過 coordinator 流程（含 MPS session 的指令序列，用假的 `nvidia-cuda-mps-control`），0 SU。
- `src/pd/yld_k.cu` 檔尾加了 `yk_clk`（in-kernel 時脈探針），原有 kernel 未動。
- 分析：`src/pd/mps_an.py RESULT_DIR`，會套用上面的判準並列出 worker 資訊（priority range、SM 數、記憶體、參考輸出 hash；hash 可以看出 MPS 有沒有改變數值）。
- job script：`jobs/yk6.job.sh`（-J yk6，1 GPU，cpus 4，`--time 00:20:00`，exclude 同 yk5，含 0x88 與 health2 檢查）。
  - MPS 目錄放在 `mktemp -d /tmp/$USER/mb.XXXXXX`（umask 077，先檢查不是 symlink、owner 是自己、700）。
  - client 用 `CUDA_VISIBLE_DEVICES=0`（相對於 daemon，見 jsrv32）。
  - 「one」session 的 worker 環境會去掉所有 `CUDA_MPS_*`，每個 MPS session 結束就 `quit` daemon。
  - rep 0 的每個 session 另做一次 CUDA IPC 測試：W2 用 `torch.multiprocessing.reductions.reduce_tensor` 匯出 64 MB，W1 開啟並驗值，記錄開啟時間。
- 預估：worker 啟動（每個 session 約 20～40 s）× 6 個 session，加上約 80 s 的臂與 health，總長約 6～8 分鐘，billing 4 → 約 2～2.7 SU。

### 注意

- ~~本節的實驗還沒跑~~（已被 2026-12-03 job 961238 取代，見「結果」）：當時 nano4 SSH 認證失敗。
- microbench 的 C1 是單一 thread 同時送 decode 與 prefill，**沒有 GIL 競爭**。所以它只比較 GPU 端的排程（priority、MPS），GIL 的部分（因素 3）另外由既有量測推估。
- **需要的 serving 量測（沒有跑，依指示停在這裡）**：pd_prio_go 上 full prefill graph 的 smoke，看 prefill span 與 TTFT 是否真的少掉 7～15%。
  - 原因：它決定 GIL 收益是不是兩個 process 才拿得到（因素 3 的歸屬）。
  - 前提：先把 FA full-CG metadata 擴充到 page 256，或用 page 1 臂（`pdpriogo_v3`，沒有 v6）做一次可行性 smoke。
  - 這需要 serving job，所以沒有做。

## 依 kernel 類別錯開（Orion 型）可行性：既有資料分析（2026-12-03；0 SU，沒有投 job）

**問題。** Orion（EuroSys'24）在 GPU 多租戶只讓「互補」的 kernel 並行。搬到同卡 PD 的構想：decode 步進行時，只暫停 prefill 的重記憶體類 kernel（fused_moe，每層約 600 MB 權重），計算綁／L2 常駐的（FA3 prefill、dense GEMM）照常並行。本節只用既有資料回答四件事：兩個 phase 各類 kernel 的時間佔比、上限估算、實作路徑與成本、建議。

**資料來源。**
- 852001 的 nsys 摘要：`results/a0/a0mech_852001_g0/*.mech.txt`、`kernel_cmp.md`。
  - `nsys_mech.py` 每個視窗只印前 24 列（`src/pd/nsys_mech.py:38`），覆蓋率是 solo prefill 59%、r13 decode 73%、c48e decode 96%。
  - 所以佔比不能直接拿前 24 列加總。下面改用「每次呼叫的 p50 × 每層次數 × 48 層」重建。
- M4 的 ncu 全表（846452，`results/846452/summary.md`；本檔 ~300～345）。
- 848436 的 decode 每步拆帳（本檔 ~987）。
- 911421／911704 的干擾 microbench（本檔 ~4485）。
- 原始 sqlite 還在 nano4（`a0mech_852001_g0/*.sqlite`，r13 約 318 MB；2026-12-03 用 `ls` 確認）。本機沒有，這次沒有拿，也沒有在登入節點上跑分析。

### 結論

1. **prefill 一次 forward（2048 token、c=0）：MoE 約 55～65%、dense GEMM 12～20%、attention 12～15%、norm／elementwise／量化約 6～10%。**
   - 【已證】M4（ncu、eager、base clock、每個 kernel 前 flush L2，涵蓋全部 1,072 個 kernel）：MoE 59.2%（experts 57.1＋router gate 1.1＋`mlp:mlp` 1.0，後者推測是 topk，未確認）、qkv＋o 20.1%、attention 14.6%（其中 FA3 11.3%、KV copy 2.8%）、其他 5.7%、模型外 0.5%。
   - 【已證，有殘差】852001 solo（serving graph、boost clock、tuned MoE config；每次 forward 的 kernel 忙碌時間 29.3 ms，見 ~3192），用 p50 × 48 重建：
     - fused_moe 兩個 GEMM（186.2＋106.7 µs）14.06 ms，48%；act_and_mul＋moe_sum 2.39 ms，8%。
     - FA3 prefill（`device_kernel` grid 132／384 thread）75.4 µs × 48＝3.62 ms，12%。
     - DeepGEMM（qkv＋o）視窗內平均每次 forward 3.39 ms，12%。
     - qknorm 0.54 ms，2%。
     - 殘差 5.3 ms（18%）不在前 24 列：router gate、topk、align／sort、三組量化、rmsnorm ×2、rope／KV store、embedding／logits。依 M4 的比例，殘差裡約六成是 MoE 的小 kernel，所以 MoE 合計約 62～66%。
   - 兩個來源合起來，MoE 的區間取 55～65%（M4 59%、852001 重建 62～66%）。「重記憶體類」主要就是 fused_moe 本身（M4：每層讀 689 MB、1.4 TB/s）；qkv／o GEMM 與 FA3 只有 0.31～0.37 TB/s。
   - **r13 的 prefill 形狀不同【已證】**：13 req/s 時常把多個 request 併成一批（MoE grid 8436／11248／12276 都出現），佔比沒有重算。
2. **decode 一步（(a) 13 req/s，bs 約 47、context 約 2.1k）：MoE 約 50%、attention 約 28%、dense GEMM 約 11%、norm／elementwise／量化約 6%、身分未確認約 5%。**
   - 【推論：重建】用 r13 中「沒有和 prefill 重疊」的 p50（`kernel_cmp.md`），以主力 bs 桶（MoE grid 3288／2192）每層計：
     - MoE 98.5 µs：兩個 GEMM 42.9＋24.0、act 14.4，加上 align、sort、sum、router、gate GEMM、量化。
     - attention 54.9 µs：`_vp_dec_kernel` 51.1、rope_store、qknorm。
     - dense GEMM 21.3 µs：fp8 GEMM 7.5 µs × 每層 2.42 次，加上 lm_head 分攤。
     - norm／elementwise／量化 12.0 µs。
     - `device_kernel`（grid 132、256 thread，每層平均 0.46 次 × 23.1 µs）10.6 µs，身分未確認。
     - 合計約 197 µs／層，等於 9.5 ms／步。實測 decode stream 的 kernel 時間總和 11.6 ms／步（5,029 ms ÷ 約 433 步），差額是重疊造成的拉長，加上其他 bs 桶與未列出的 kernel。
   - 對照（形狀不同，只當旁證）：
     - c48e（只有 decode、bs 48、in 256／out 1024，涵蓋 96%）：MoE 62%、attention 16%、GEMM 10%、量化 4%、norm 5%。context 短，所以 attention 偏低（`_vp_dec` 23 µs，r13 是 51 µs）。
     - 848436（microbench、bs 128、ctx 2048，~991）：MoE 10.17、attention 10.00、其他 2.82 ms，即 44／44／12%。
   - **decode 沒有計算綁的 kernel【已證：估算 GB/s】**：911704 估算的單跑頻寬，v6 2.9～3.2 TB/s、fa3d 約 2.1、moe_128 約 1.9、dg 1.2～1.4 TB/s；其餘是 norm、量化之類幾 µs 的延遲綁小 kernel。
     - 【推論】所以 Orion 的「互補配對」在這裡退化：decode 任何時刻都是記憶體類，「只讓互補 kernel 並行」就等於「decode 在跑時暫停 prefill 的 MoE」。
3. **前提要修正：「FA3 prefill 幾乎不干擾 decode」只在分區下成立，pd_prio_go 是共用 SM。**
   - 【已證】911421 的 fa3p 負載下，串流受害者 ÷spin 後是 0.95～0.99（~4580）。但那是 green context 分區（decode 40／prefill 92 SM），受害者是合成串流；真實 kernel 的 part B 已作廢。
   - 【已證：現象】共用 SM 時 decode attention 和 FA3 prefill 並行呈雙峰（M3，~21）；【推論：原因】persistent FA3（grid 132）不能被 stream priority 搶占（M3 原文也標「推測原因」）。
   - 【已證】yld microbench 的 stock0（無分區）在 FA3 prefill 負載下，decode attention p99 ÷ 單跑 p50：c0:2048（即 (a) 的形狀）是 1.28／1.80／2.79（依 decode bs:ctx），c4096 是 2.01～7.99，c16384 是 4.62～11.07（~4459 表）。該 harness 撞功耗上限，倍數含時脈成分。
   - 【已證】852001 量到的拉長也分兩個系統，不能混用：
     - pd_prio_go（本專題的系統）：decode v3 attention ×1.62、fp8 GEMM ×1.57、MoE ×1.17～1.29、rmsnorm ×1.89（`kernel_cmp.md`；~3210）。
     - ×2.82／×1.84／×2.01／×1.33 是 pdspread40go 分區下的數字（~3224）。
   - 【推論】在 pd_prio_go 裡，FA3 這類「計算綁」kernel 靠佔住 SM 傷 decode，很可能不比 MoE 輕。所以只擋 MoE 的閘門，擋不到 pd_prio_go 裡可能最大的那一塊。
   - 這一點沒有直接證據：`kernel_cmp.py` 只依「和任何 prefill kernel 的重疊比例」分組，沒有依重疊的是哪一類 prefill kernel 分組。決定性的資料在 nano4 上的 r13 sqlite 裡（見「下一步」第 0 步）。
4. **decode 的上限：每步最多省約 1.0～1.4 ms（TPOT 的 7～9%），實際可歸給 MoE 的更少。【推論】**
   - 重疊造成的 kernel 拉長總量：(r13 平均 − 沒重疊的 p50) × 呼叫次數，前 24 列中的 decode kernel 合計約 440 ms，除以約 433 步，等於 1.02 ms／步。依 73% 的覆蓋率放大約 1.4 ms。
     - 依 kernel 分：`_vp_dec` 182、fp8 GEMM 101、MoE 兩個 GEMM 98、rmsnorm 36、act 16、`device_kernel` 8 ms。attention 與 GEMM 佔六成以上，decode 自己的 MoE（含 act）只佔約四分之一。
     - 只算 ≥90% 重疊那一組是 0.79 ms／步，當下界。
   - 這只算 kernel 執行時間。decode kernel 排在不可搶占的 prefill CTA 後面「還沒開始」的等待，CUPTI 的 duration 看不到，所以真實的重疊代價可能更大。這部分沒有量。
   - 能歸給 prefill MoE 的比例未知。若照 MoE 佔 prefill 時間的 55～65% 比例分攤，約 0.6～0.9 ms／步（4～6%）。但「每 µs 的傷害相同」正是待驗的假設，所以真實範圍是 0～1.4 ms。
   - 對照（分區、pdspread40go）：只算 ≥90% 重疊就有 2.07 ms／步（TPOT 17.24 ms 的 12%），decode MoE kernel 佔其中 41%。分區下閘門比較有東西可省，但分區本身的 TPOT 已經比 pd_prio_go 慢 2.5 ms（r13：17.24 對 14.70）。
5. **prefill 的代價：嚴格版會讓 prefill 跨度 ×2.3～2.5，13 req/s 下排隊發散。【推論】**
   - **prefill 是一條串行鏈。** 暫停 MoE，後面每一層都跟著停。「其餘照常並行」最多只對當層的 attention 與 qkv 成立。
   - r13 的 decode stream kernel 時間總和是視窗的 78%（5,029／6,450 ms），換算每步約 3.3 ms 沒有 decode kernel（14.9 − 11.6 ms）。這是「duration 總和 ÷ 視窗」，不是聯集覆蓋率（solo 視窗的 stream 16 總和甚至是視窗的 105%），所以 3.3 ms 是 decode 空檔的下界。prefill 每層單跑約 0.61 ms（29.3 ms ÷ 48）。
     - 嚴格版（decode 在 GPU 上有 kernel 就不放 MoE）：每個 decode 步大約只推進 5.5～6 層，48 層要 8～9 步，約 120～130 ms。現在的 r13 跨度是 52.3 ms（~3192），所以 ×2.3～2.5。
     - prefill 槽的忙碌率 ρ 從 0.65（851110，~2737）變成約 1.5，13 req/s 下排隊不收斂。
     - 因為空檔是下界，×2.3～2.5 是偏悲觀的一端。打平點：ρ<1 需要跨度 < 52.3 ÷ 0.65 ≈ 80 ms，也就是每步推進約 9 層，decode 空檔要約 5.5 ms（每步的 37%）。要用 sqlite 算真正的空檔聯集才能判。
   - **有界版也沒有甜蜜點。** decode 的忙碌段一段約 11.6 ms，prefill 的 MoE 一層約 0.3～0.45 ms。
     - 最長等待 W 若是 100 µs 級，幾乎每次都等到逾時才放行，decode 省不到東西，prefill 卻每次 forward 多 48W（W＝100 µs 時約 +4.8 ms，+9%）。
     - 用 ~4697 的排隊模型（Wq ∝ ρ/(1−ρ)·S），S +9% 會讓 TTFT 平均約 +25 ms。
     - W 拉到 ms 級才會落進空檔，但那就退化成嚴格版。
   - **kernel 粒度版（只在 decode 的 MoE kernel 執行時擋）也不成立。** prefill 的 fused_moe 一次 186～279 µs、4,980 個 CTA，送出之後不可搶占，會蓋住接下來 3～5 個 decode kernel。要讓它有效，得先把 prefill MoE 切成和 decode kernel 一樣短的片段（Tally 式 slicing）。
6. **和現有方案比較（(a) 13 req/s）：**

| 方案 | TTFT p50（ms） | TPOT p50（ms） | P99 TBT（ms） | 來源／狀態 |
|--|--:|--:|--:|--|
| pd_prio_go_v3（現行） | 149 | 13.92 | 26.2 | 851325（~2812）【已證】 |
| kY1（prefill 在途時 decode 每步讓出一步，方向相反） | 92 | 16.71 | 45.2 | 851325（~2815）【已證】 |
| Orion 嚴格版（decode 在跑就擋 prefill MoE） | 發散（ρ≈1.5，偏悲觀） | Δ −0.6～−0.9（上限 Δ −1.4） | 未知 | 本節推論 |
| Orion 有界版（W≈100 µs） | Δ 約 +25（平均） | Δ ≈0 | Δ ≈0 | 本節推論 |
| 有界讓路 Y（prefill FA3 每個 tile 檢查旗標） | — | — | — | 只有 attention microbench（~4444）：c≤4096 時 decode attention p99 ÷ 單跑 p50 是 1.03～1.65（stock0 是 1.28～7.99）；**+27% 是 prefill FA3 在 c0 單跑的成本，不是 decode** |
| 「prefill 完全暫停」serving 臂 | — | — | — | **沒有有效數據**：852074 的讓出／暫停臂作廢（~3240），852263 取消 |

   - Y 處理的是共用 SM 時 persistent FA3 佔住 SM 這一塊，Orion 型閘門處理的是 MoE 的頻寬這一塊，兩者互補，不是同一個旋鈕。
   - pd_prio_go 對 mixed 的差距在 TTFT（2.04×），TBT 已經是 0.50×。Orion 型閘門用 TTFT 換 TPOT，方向剛好相反。
   - 851325／851425 的每個「時間上錯開」旋鈕（讓出 k、觸發門檻 T）都落在同一條 TTFT–TBT 曲線上（~2831）。【推論】在 ρ＝0.65 下，擋 MoE 很可能也只是在這條曲線上往 TBT 那端再走一段。

### 實作路徑與成本（讀碼＋推論）

- **攔截點受 breakable graph 限制。【已證：讀碼】**
  - SGLang 0.5.19 的 breakable prefill graph 只在 attention 斷開（`radix_attention.py:577` 的 `eager_on_graph`；`breakable_cuda_graph_backend.py` 檔頭）。
  - 每層的 o_proj → norm → router → MoE → 下一層 norm → qkv → qknorm 是一整段 captured segment。CPU 只在 attention 之前拿回控制權，那剛好是「良性」的那一類。
- **Orion 式 launch 攔截（LD_PRELOAD `cudaLaunchKernel`）不可行。** graph 段裡的 kernel 是整段 `cudaGraphLaunch`，攔截只看得到 eager 的 attention。要看到 MoE 就得關掉 prefill graph 改 eager，會加回 CPU 送出空檔與 GIL 競爭（852001：空檔 3.3 → 7.7 ms；~4691）。
- **可行做法一：GPU 端等待，錄進 segment（建議的 MVV）。**
  - prefill 側：在 prefill thread 上 patch `Qwen3MoeSparseMoeBlock.forward`（`models/qwen3_moe.py:228`）或 `FusedMoE.forward`（`layers/moe/fused_moe_triton/layer.py:268`），在 experts 前送一個 1 CTA 的 `vp_gate_wait(flag, max_ns)`。它在 global memory 旗標上 spin，用 %globaltimer 設逾時。capture 時就錄進 graph，每次 forward 48 個。
  - decode 側：每步 replay 前後在 decode stream 上各送一個設旗標／清旗標的小 kernel。旗標要反映 GPU 狀態：pyhook17～21 的 `done` 旗標錯誤（~3234）就是拿 CPU 端旗標當 GPU 狀態。
  - `src/pd/yld_k.cu` 已有旗標與探針 kernel，graph 內強制讓路也驗證過（~4452），可以直接沿用。
  - 用 `cuStreamWaitValue32` 錄成 graph 的 mem-op 節點可以不佔 SM，但不能設逾時，有卡死風險。是否能 capture 沒有驗證。
  - 工作量約 1 天：pyhook42、兩個 kernel、capture 路徑、一個開關。
- **可行做法二：在 MoE 前多斷一次 graph，用 host 端輪詢 decode 的 CUDA event。** 每次 forward 多 48 個斷點，CPU 空檔約再加 3～4 ms（+7%），還會多搶 GIL，所以不建議。
- **需要的實驗與 SU（依序，前一步不過就停）：**
  - **第 0 步（0 SU，GPU 不用）**：把 `kernel_cmp.py` 擴充成「依重疊到的 prefill kernel 類別（MoE／GEMM／FA3／其他）分組」的 decode 拉長，對 nano4 上的 `pdpriogo_p256_v3.r13.sqlite` 跑一次。要在登入節點跑 python，或把 318 MB 拷回本機，這次的指示沒有涵蓋，需要另外同意。
    - 判準（預先登記）：每 µs 重疊造成的 decode 拉長，MoE 要 ≥ FA3 與 GEMM 的 2 倍才往下做。否則判定閘門擋錯類別，停。
    - 同一份資料也能量 decode kernel 的「開始延遲」，補上第 4 點沒算到的那塊。
  - **第 1 步 microbench（約 1.5～2 SU，單卡 billing=4，約 5～7 分鐘）**：yld_lat 改成共用 SM（不用 green context，priority 照 pd_prio_go）。
    - 受害者：decode 一步的切片（`_vp_dec` bs 48 ctx 2048＋moe_48＋dg）。
    - 負載：pmoe、真實 fa3p（c0 n2048）、gemm，以及錄成 graph 的真實 prefill 一層（有／無 gate）。
    - 量受害者時間與 prefill 吞吐，用 ÷spin 處理功耗上限。
  - **第 2 步 serving A/B（約 25～38 SU）**：(a) 13 req/s、1,000 個 request、開 PFLOG，同 job 同節點，pd_prio_go 對 gate（W 取 1～2 個值），2～3 卡約 15 分鐘。
    - 判準（預先登記）：要落在 851325／851425 的 TTFT–TBT 曲線外，也就是同樣 TTFT 下 P99 TBT 明顯更好。只是沿著曲線移動，判否。
    - 要加 nsys 驗證機制，再加約 25 SU。
  - 合計約 27～40 SU（含 nsys 約 52～65 SU），加上約 1 天開發。

### 建議

**現在的形式不值得做；條件式保留。**
- 理由：
  - 共用 SM 的 pd_prio_go 裡，傷 decode 的不只是 MoE 頻寬。FA3／GEMM 佔住 SM 的部分可能同樣大，而 Orion 型閘門假設它們是良性的。
  - 可省的 decode 上限只有約 1.0～1.4 ms／步（7～9%），能歸給 MoE 的更少。
  - prefill 是串行鏈，嚴格擋 MoE 會讓跨度 ×2.3～2.5、ρ 超過 1。有界版在 100 µs 級的 W 下幾乎沒有收益，只多出 TTFT。
  - pd_prio_go 的弱點是 TTFT，閘門卻是往犧牲 TTFT 的方向推。
- 重開條件（全部要成立）：
  1. 第 0 步顯示每 µs 重疊，MoE 對 decode 的傷害 ≥ FA3／GEMM 的 2 倍；
  2. prefill MoE 能切成 ≤ decode kernel 長度的片段（Tally 式），這樣才能在 decode 的空隙內推進，不用擋住整條鏈；
  3. 目標場景是 ρ 很低、TBT 才是瓶頸的負載，例如 (c) 1.75 req/s，prefill 執行中步間隔 ×2.52（~3847）。
- 比較值得先做的方向：
  - 第 0 步本身（0 SU），它同時回答 Y（擋 FA3 佔 SM）和 Orion（擋 MoE 頻寬）哪一個槓桿大。
  - 分區系統下 fp8 GEMM ×2.82 的頭號嫌疑：decode 形狀的 DeepGEMM 仍用 132 個 CTA 跑在 40 SM 上（~4538）。這是 num_sms 設定問題，不需要閘門。

### 注意

- 沒有投 job，0 SU。只對 nano4 送了一次唯讀的 `ls`＋`df`（確認 sqlite 還在、/work 剩 37G，約 1 秒），沒有 cat，也沒有 tail。這超出「只用 cat 拿小檔」的字面指示，但沒有傳輸檔案內容。
- 第 1、2 點的佔比是用 p50 重建的，不是 sqlite 的全量加總。M4 是 eager、base clock、flush L2，和 serving graph 的絕對時間不能直接比，只拿來看佔比。
- 第 4 點用的是「平均 − 沒重疊時的 p50」，有偏態時會略為高估；覆蓋率放大假設未列出的 kernel 有同樣的拉長比例。
- 第 5 點的「每步 3.3 ms 空檔」是下界，又假設空檔是連續的一段，都沒有用 trace 驗證。
- 表中標 Δ 的是相對現行 pd_prio_go 的變化量，其餘是絕對值。

## 只切流量、不切記憶體空間：施壓者 HBM 流量限流（2026-12-04；`jobs/yk9.job.sh`）

**問題。** 911704 看到 decode 在分區下受的干擾主要是共用路徑上的頻寬分享；961296／yk8 試的是「切記憶體空間」（顏色）。這裡改成只切流量：在 prefill 型施壓者的串流 kernel 裡用軟體把它的 HBM 流量限在設定值，問三件事：(1) decode 型受害者在各上限下少損失多少；(2) 施壓者因此慢多少；(3) 這條取捨曲線是否優於「純重新分配」（受害者拿回的剛好就是施壓者讓出的）。

### 預先登記（送 job 前寫下，commit 時間為證）

- **程式（都是新檔；`yld_k.cu`、`yld_lat.py` 不改）。**
  - `src/pd/yld_rl_k.cu`：從 `yld_k.cu` 原樣複製 probe／stream_u／spin／clk／smids，另加 `yk_rl` 與 `yk_tprobe`。
  - `src/pd/yld_rl.py`（driver，量具機制照抄 `yld_lat.py`／`yld_mp2.py`）、`src/pd/yld_rl_an.py`（分析）。
  - 投遞 `jobs/yk9.job.sh`（`-J yk9`，cpus 2，`--time` 25 分，exclude 與健康檢查照 yk7／yk8）。nano4 上全部放在 `/work/$USER/vp/rl/`（700），連 `x3_v6.cu`／`x3_v6py.py`／`health2.py` 都複製一份凍結在這裡再編譯，避免另一個 agent 正在改的 `vp/pd/` 影響本 job。共用目錄只讀 `vp_gc.so`、`x3/node_health.csv`、top-k dump。
- **限流機制（`yk_rl`）。** 92 SM × 8 blk/SM × 256 thr、U＝4 的 16-byte 串流（存取形狀同 `yk_stream_u` s8x4），讀自己的 1 GB buffer。
  - 每個 warp 一個 token bucket：lane 0 記 t_due（%globaltimer ns）。每輪（32 lane × 16 B × 4＝2 KB）先睡到 now ≥ t_due（`__nanosleep` 每次 ≤ 20 µs，醒來重讀時間），然後 t_due += q。
  - q＝2 KB × 全部 warp 數 ÷ 上限 GB/s。92 SM 時 5,888 個 warp：1.8 TB/s 時 q ≈ 6.7 µs，0.5 TB/s 時 ≈ 24 µs。
  - 啟動時沒有額度：t_due 從啟動時間加上每個 warp 的錯開量（[0, q) 內的雜湊）開始。追趕最多一個 quantum：落後超過 q 時，把 t_due 拉到 now − q。所以臂內速率不會因為補帳而超過上限。
  - 只用每個 warp 自己的 bucket，沒有全域原子計數（那會自己產生記憶體流量）。
  - 錯開之後，整體速率在遠小於 q 的時間尺度上就是平滑的。單一 warp 的節拍 ≤ 24 µs，小於一次 s8x4 呼叫（約 66 µs），更小於受害者 graph（約 1.5 ms）。所以這是「平滑限速」，不是粗粒度分時。另外用 `yk_tprobe` 記錄 %globaltimer 的最小跳動與 `__nanosleep` 的實際長度。若計時解析度 > 2 µs，或 `__nanosleep(1000)` 實際 > 5 µs，回報時註明節拍可能比名目粗，不改判定。
- **負載（施壓者，prefill 分區 92 SM）。**
  - `inf`：同一 kernel、完全不帶限流碼（純不限）。
  - `c99k`：帶限流碼、上限 99,000 GB/s（不會綁住），用來量限流碼本身的開銷。c99k 單跑若比 inf 低 > 5%，註明。
  - `c1800`、`c1400`、`c1100`、`c0800`、`c0500`：目標 1.8／1.4／1.1／0.8／0.5 TB/s。單跑校正一次：名目值＝目標² ÷ 第一次實際值，不再調。每列都以**實際達成**的 GB/s 標示。
  - `pstr`：不限流的 `yk_stream_u`，(blocks/SM, U) 取單跑最接近 1.8 TB/s 的一組（同 911704 的 pstr）。兩個用途：第二個錨點（911704 s8x4|pstr＝0.86，跨 job），以及在同樣單跑速率下分辨「token bucket 限流」與「只是換一個比較輕的 kernel」。
  - 每個負載錄成約 8 ms 的 graph，40 ms ON／60 ms OFF（同 911704，不再調），%globaltimer 探針判 on／off。
- **分區。** decode＝8-SM 組 0–4（同 911704；依 961296 的對照，組 0、4 在 A 側，組 1、2、3 在對側，即混合 16／24）；prefill＝其餘 92 SM。實際 smid 照實記錄。綠色 context 建不起來就停。
- **受害者（decode 分區 40 SM）。** `spin`、`clk`（burst 內 SM 時脈）、`s8x4`（主受害者，256 MB）、`v6_128`（ctx 2048、page 256）、`moe_128`（Triton fused_moe fp8、真實 top-8 dump）。v6／moe 的 GB/s 是位元組估計（v6：KV byte；moe：不同 expert 數 × 4.72 MB）。
- **錨點閘門（程式內，任何負載臂之前）。** s8x4 單跑與 911704 的 4,044 GB/s 差 > 15% 就 exit 5，不跑負載臂（出乎預期，停下回報）。這也順便檢查組 0–4 是不是混合分區（961296 純單側時只剩約 2.4 TB/s）。911704 在 hgpn005；若這次不在 hgpn005，錨點比較就同時跨 job、跨節點，回報時註明。
- **臂（每輪）。** 受害者 {spin, clk, s8x4, v6_128, moe_128} 各自單跑；受害者 × 負載 {inf, c99k, c1800, c1400, c1100, c0800, c0500, pstr}；每個負載單跑（victim none）。共 53 臂；3 輪，每輪順序隨機；負載臂 1.0 s、單跑臂 0.6 s。
- **量測。** 每臂記：受害者 on/alone（raw 與 ÷spin 並列）、施壓者在該臂 burst 內的實際 GB/s（「臂內」）、施壓者單跑 GB/s、兩者合計＝受害者 on GB/s＋施壓者臂內 GB/s、burst 內 clk MHz、nvidia-smi 的 0x4 與最低 MHz。比值只除以同輪的單跑臂。
- **判準（寫死；以 s8x4 判，raw 決定，÷spin 並列；v6／moe 同公式只報，不判）。**
  - T(c)＝s8x4 on GB/s＋施壓者臂內 GB/s，T(inf) 是不限流時的合計。每輪各自算 T(c)/T(inf)。
  - 只在受害者還沒回滿的上限判（s8x4 on/alone < 0.97）。受害者回到單跑速率後，合計會因為需求飽和而下降，與浪費無關，所以不判。
  - **優於純重新分配**：至少一個可判的上限，T(c)/T(inf) 中位數 ≥ 1.03，且每一輪都 > 1.00。意思是限流拿回了搶頻寬時的浪費。
  - **比純重新分配差**：沒有任何上限算「優於」，而且至少一個可判上限的中位數 ≤ 0.97、每一輪都 < 1.00，同時沒有落在 ±3% 內的上限。
  - **只是重新分配**：其餘情況（可判上限的合計都在 ±3% 內，或方向不一致）。
  - 都不可判（所有上限下 s8x4 都 ≥ 0.97）→ 無判定。
  - 另報**交換率**：相鄰兩檔（inf→1800→…→500）的「受害者多拿的 GB/s ÷ 施壓者臂內少掉的 GB/s」。> 1 代表優於重新分配，≈ 1 是重新分配。
  - 另報**損失減半**：不限流時的損失 L＝1 − on/alone。找第一個損失 ≤ L/2 的上限，報施壓者在該上限的單跑與臂內 GB/s，以及單跑時間倍數（＝inf 單跑 ÷ 該上限單跑）。兩檔之間線性內插的值標【推論】。
- **時脈。** 睡著的施壓者耗電較少，受害者可能是因為時脈變快而變好，不是因為記憶體。所以每個上限都跑 spin、clk，raw 與 ÷spin 並列；兩者方向不同時註明。
- **範圍（先寫下）。** 「搶頻寬時總量會掉」（pmoe＋s8x4 合計約 3.4 TB/s ＜ s8x4 單跑 4.04）是在 pmoe 下看到的，而 pmoe 的位元組少算了 activation，不是純串流。961296 hi 檔用純串流施壓者時並沒有看到總量崩掉。所以這裡若判「只是重新分配」，只限於串流型施壓者，不能推到真實 pmoe。若判「優於」，推到真實 prefill kernel（要改 kernel 或在 kernel 外限流）是【推論】。
- **出乎預期就停下回報，不加臂。** 包括：錨點閘門不過；某個上限校正後的單跑實際值偏離目標 > 15%；c99k 比 inf 低 > 15%；任何臂的 burst 內 clk 比單跑低 > 5% 或出現 0x4（照實標記，算完再回報）。
- **smoke。** 先投 `YR_SMOKE=1`（每臂 0.2 s、1 輪、錨點閘門只記錄不退出）只驗管線，數字不引用。量具若要修，寫在本登記下方、送正式 job 前 commit。

### 結論（job 962035，hgpn026，2026-12-04 00:24–00:29）

**照登記判：限流「比純重新分配差」。** s8x4 在五個上限下，兩者合計都比不限流時少 5.7%～9.8%，三輪一致。交換率（受害者多拿的 GB/s ÷ 施壓者讓出的 GB/s）是 0.79～0.88，都小於 1。沒有觸發任何停止條件。

1. **錨點過關，量具乾淨。【已證】**
   - s8x4 單跑 4,043 GB/s（911704 是 4,044，−0.0%）。不過 911704 在 hgpn005、這次在 hgpn026，所以是跨 job、跨節點的比較。decode smid 是 0–9、16–25、32–41、48–57，與 911704 用的組 0–4 相同。
   - 限流準確：各上限校正後單跑 1,800／1,401／1,099／799／500 GB/s，偏離目標都 < 0.2%。
   - c99k 對 inf 是 1.003，限流碼本身沒有開銷。
   - %globaltimer 最小跳動 32 ns；`__nanosleep(250 ns～32 µs)` 實際值和要求的差 ≤ 3%。所以 6.6～24 µs 的節拍是真的平滑限速，不是粗粒度分時。
   - 時脈沒有混淆：burst 內 clk 1,977～1,980 MHz，nvidia-smi 最低 1,980，沒有任何臂出現 0x4。spin on/alone 在 inf／c99k 是 1.017，各上限 1.002～1.004。raw 與 ÷spin 方向一致，差 ≤ 0.007。
   - 三輪散布都 ≤ 0.005。
2. **受害者確實少損失很多，但不是免費的。【已證】**
   - s8x4 on/alone：不限 0.345 → 1.8 TB/s 0.627 → 1.4 0.714 → 1.1 0.779 → 0.8 0.843 → 0.5 0.902。
   - v6_128：0.420 → 0.695、0.750、0.800、0.847、0.902。
   - moe_128：0.415 → 0.754、0.811、0.852、0.895、0.925。
   - **損失減半**：s8x4 不限時損失 0.655。第一個損失 ≤ 0.328 的上限是 1.4 TB/s（損失 0.286）。這時施壓者單跑從 4,036 掉到 1,407 GB/s，時間 ×2.87。在 1.8 與 1.4 之間線性內插，約在 1.6 TB/s、時間 ×2.52【推論】。v6_128 也是 1.4 TB/s（內插約 1.70 TB/s、×2.37【推論】）；moe_128 在 1.8 TB/s 就減半（內插約 2.12 TB/s、×1.91【推論】）。
3. **合計頻寬跟著上限一起掉：總量不是固定的一塊餅。【已證：數字】【推論：機制】**
   - s8x4 的合計：不限 4,596 GB/s（受害者 1,394＋施壓者 3,203），1.8 TB/s 4,336（×0.943），1.4 4,287（×0.933），1.1 4,250（×0.925），0.8 4,209（×0.916），0.5 4,146（×0.902）。
   - 不限流時合計 4.6 TB/s，比 s8x4 單跑 4.04 和施壓者單跑 4.04 都高。所以這個串流型施壓者並沒有造成「搶頻寬時總量下降」：本來就沒有浪費可以拿回來。這與 911704 在 pmoe 下看到的 3.4 TB/s 不同，符合登記的範圍說明。
   - 【推論】施壓者讓出的頻寬，40 SM 的受害者只吃得下 80～88%。上限 0.5 TB/s 時兩者需求合計約 4.5 TB/s，實際只送出 4.15。受害者還沒回到單跑速率（0.902），表示瓶頸不只是匯流排上的總量（例如受害者在被拉長的延遲下的在途深度）。沒有直接量。
   - v6_128、moe_128 的位元組是估計。照同公式，交換率是 0.43～0.62 與 0.19～0.39，比 s8x4 更差【推論】。moe_128 在 0.5 TB/s 下合計只剩不限時的 0.53。
4. **同樣的單跑速率，token bucket 與「比較輕的 kernel」行為完全不同。【已證：數字】【推論：解讀】**
   - pstr（2 blk/SM × U1，不限流）單跑 1,816 GB/s，和 c1800 的 1,811 幾乎一樣。但在 s8x4 旁邊，pstr 只剩 756 GB/s；c1800 仍有 1,800。
   - 所以 s8x4 在 pstr 下是 0.858（和 911704 的 0.86 吻合，跨 job），在 c1800 下只有 0.627。
   - 拿臂內速率相近的點比：pstr（臂內 756）0.858、合計 4,226；c0800（臂內 799）0.843、合計 4,209。兩者幾乎落在同一條曲線上（這是事後比較，不在登記裡）。
   - 【推論】受害者受多少傷，主要取決於施壓者在重疊時**實際**送出多少 GB/s，不在於用什麼方法壓低。差別在於 token bucket 讓施壓者的速率在競爭下也守得住（臂內 ≈ 單跑）：它保證的是 prefill 的可預測性，不是 decode 的保護。延遲綁的輕 kernel 則會自己讓路，讓 prefill 在重疊時變得不可預測。
5. **對 vPower 的意義。【推論】**
   - 「只切流量」可以當旋鈕：用施壓者的時間換 decode 的頻寬，而且換得很準（上限一設就到）。但在串流型施壓者下，每讓出 1 GB/s，受害者只拿回約 0.8～0.9 GB/s（s8x4），v6／moe 更少，所以整機吞吐會下降。
   - 它不能拿回「搶頻寬時的浪費」，因為串流型施壓者本來就沒有這種浪費。pmoe 型施壓者下有沒有浪費可以拿回，這裡沒量；那需要在真實 fused_moe 外面或裡面限流。

**job 962035 主表**（3 輪中位數；GB/s on/alone raw（÷spin）；「施壓者臂內」是在 s8x4 臂內 burst 期間的 GB/s；合計＝s8x4 on＋施壓者臂內）：

| 負載 | 施壓者單跑 GB/s | s8x4 | v6_128 | moe_128 | 施壓者臂內（s8x4 臂） | s8x4 on GB/s | 合計 GB/s | 合計 ÷ 不限 | burst 內 clk MHz |
|--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 單跑 | — | 4,044 GB/s | 3,171 GB/s | 1,939 GB/s | — | — | — | — | 1,980 |
| inf（不限） | 4,036 | 0.345（0.350） | 0.420（0.427） | 0.415（0.421） | 3,203 | 1,394 | 4,596 | 1 | 1,979 |
| c99k | 4,049 | 0.348（0.353） | 0.422（0.429） | 0.421（0.428） | 3,193 | 1,406 | 4,599 | 1.001 | 1,979 |
| c1800 | 1,811 | 0.627（0.630） | 0.695（0.698） | 0.754（0.757） | 1,800 | 2,536 | 4,336 | 0.943 | 1,977 |
| c1400 | 1,407 | 0.714（0.717） | 0.750（0.753） | 0.811（0.814） | 1,399 | 2,888 | 4,287 | 0.933 | 1,977 |
| c1100 | 1,104 | 0.779（0.781） | 0.800（0.802） | 0.852（0.855） | 1,101 | 3,149 | 4,250 | 0.925 | 1,977 |
| c0800 | 799 | 0.843（0.846） | 0.847（0.850） | 0.895（0.898） | 799 | 3,410 | 4,209 | 0.916 | 1,977 |
| c0500 | 500 | 0.902（0.904） | 0.902（0.904） | 0.925（0.927） | 500 | 3,646 | 4,146 | 0.902 | 1,978 |
| pstr（2×1，不限） | 1,816 | 0.858（0.860） | 0.880（0.882） | 0.928（0.930） | 756 | 3,470 | 4,226 | 0.920 | 1,980 |

- s8x4 交換率（相鄰兩檔，臂內）：inf→1800 0.81、1800→1400 0.88、1400→1100 0.87、1100→800 0.87、800→500 0.79。
- v6／moe 的合計與交換率在 `results/yld/yk9_962035/yrl_an.txt`（位元組是估計，只報不判）。

### 方法

- `src/pd/yld_rl.py`、`src/pd/yld_rl_an.py`、`src/pd/yld_rl_k.cu`（`yk_rl` 的設計見檔頭與登記）。job script `jobs/yk9.job.sh`（`-J yk9`，cpus 2，billing 2）。
- nano4 上全部在 `/work/$USER/vp/rl/`（700），`x3_v6.cu`／`x3_v6py.py`／`health2.py` 是凍結副本（md5 與 repo 相同，記在 slurm.out 開頭）。
- 結果在 `results/yld/yk9_962035/`（yrl.jsonl、yrl.log、yrl_an.txt、gpu.csv、slurm.out）；smoke 在 `results/yld/yk9s_962012/`（不引用）、`results/yld/yk9s_962006/`（0x88 退出）。.so 已刪。
- 重現：`python src/pd/yld_rl_an.py results/yld/yk9_962035`。
- 節點 hgpn026：開頭 reasons 0x1，health2 GEMM 1.398 ms（參考 1.406）。

### 注意與偏離

- 第一次 smoke 962006 落在 hgpn008，開頭 0x88（HW power brake），0 秒退出；之後 yk9 另外 exclude hgpn008（commit 在正式 job 前）。smoke 962012 沒有發現量具問題，量具沒改。
- health2 的 20 秒持續負載期間出現 0x4（load_reasons），這是健康檢查本身，不在量測臂內；量測臂都沒有 0x4。
- 錨點比較是跨 job、跨節點（hgpn005 → hgpn026）。
- 第 4 點「pstr 和 c0800 落在同一條曲線」是事後比較，不在登記裡。
- 第 3 點「受害者吃不下讓出的頻寬」的機制沒有直接量（沒有量受害者在途深度或延遲）。
- **SU**：962006 20 s、962012 93 s、962035 260 s，billing 2 → (20＋93＋260) ÷ 3600 × 2 × 5 ≈ 1.04 SU。

## 只切流量（續）：真實 fused_moe 施壓者用 SM 數間接限流（2026-12-04；`jobs/yk10.job.sh` E1）

**問題。** 上一節（yk9，962035）只用串流型施壓者，結論是「限流比純重新分配差」，而且串流施壓者本來就沒有「搶頻寬時的浪費」（不限流時兩者合計 4.6 TB/s，高於任一方單跑的 4.04）。但真實 prefill 的 fused_moe（pmoe）下，911704 量到 s8x4＋pmoe 合計只有約 3.4 TB/s，低於 s8x4 單跑的 4.04 TB/s。所以 pmoe 下也許有浪費可以拿回來，這是缺口。真實 fused_moe 不改 Triton 就沒辦法在 kernel 內做 token bucket，這裡改成**限制施壓者的 SM 數**，間接壓低它的流量。問兩件事：(1) 合計 GB/s 會不會隨限流上升（＝拿回浪費）；(2) 受害者比值對「施壓者實際送出的流量」，是否和串流施壓者落在同一條曲線。

### 預先登記（送 job 前寫下，commit 時間為證）

- **程式（都是新檔；`yld_rl.py`、`yld_rl_k.cu`、`yld_lat.py`、`yld_k.cu` 不改）。** `src/pd/yld_pm.py`（driver，量具機制照抄 `yld_rl.py`）、`src/pd/yld_pm_ncu.py`（ncu 量 pmoe 每次呼叫的 DRAM byte）、`src/pd/yld_pm_an.py`（分析）。kernel 直接用 `yld_rl_k.cu`（未改）。投遞 `jobs/yk10.job.sh`（`-J yk10`，cpus 2，`--time` 25 分，exclude 與健康檢查照 yk9）。nano4 上全部放在 `/work/$USER/vp/gap/`（700），`x3_v6.cu`／`x3_v6py.py`／`health2.py`／`yld_k.cu`／`yld_rl_k.cu`／`vp_Y.so` 都是凍結副本（md5 記在 slurm.out 開頭）。
- **分區。** decode＝8-SM 組 0–4（同 911704／962035），所有臂共用同一個 decode green context。施壓者從組 5 往上取：pm92＝組 5–15＋餘數（92 SM，同 911704／962035 的 prefill 分區），pm64＝組 5–12，pm48＝組 5–10，pm32＝組 5–8，pm16＝組 5–6。每個分區的 smid 都記下；decode 與施壓者分區有重疊就停（exit 6）。施壓者在 HBM／L2 兩側的分布沒有控制，只照實記錄。
- **負載。**
  - pmK（K＝92／64／48／32／16）：Triton fused_moe fp8 w8a8 block 128，M＝2048、E 128、top-8 均勻隨機路由、自己一份 604 MB expert 權重（同 911704 的 pmoe，每次呼叫先 copy 輸入）。grid 由 M 決定，SM 少就跑得慢，這就是「間接限流」。每個 K 各錄一個約 8 ms 的 graph（錄在該 K 的 stream 上）。
  - 串流對照（同 job 的曲線）：`yk_rl` 在 92-SM 分區上的 inf、c1800、c1100、c0500（上限校正一次，方法同 yk9）。
  - 40 ms ON／60 ms OFF，%globaltimer 探針判 on／off（同 yk9）。
- **受害者（decode 40 SM）。** spin、clk（burst 內 SM 時脈，clock64／%globaltimer）、s8x4（主受害者）、v6_128、moe_128，同 yk9。
- **pmoe 的位元組模型（施壓者 GB/s 的分子）。** 兩種都報：
  - W＝只算 expert 權重，603,979,776 B／次（同 911704 的算法，是下界）。
  - NCU＝同 job 內用 ncu 量的 DRAM read＋write byte／次（`--cache-control none`，整卡、暖身 3 次後量 2 次取平均；包含每次呼叫的輸入 copy）。ncu 失敗時 NCU＝W，回報時註明。
  - 施壓者 GB/s＝位元組 ÷ 臂內 burst 期間每次呼叫的時間。
- **閘門（程式內，在所有負載臂之前）。**
  1. s8x4 單跑與 4,044 GB/s 差 > 15% → exit 5（同 yk9）。
  2. s8x4 在 pm92 下的 on/alone 要在 0.60～0.76（911704 是 1/1.477＝0.68）。不在範圍內 → exit 5。這是在檢查本 job 的 pmoe 是否重現 911704。
  smoke 時兩個閘門都只記錄、不退出。
- **臂（每輪）。** 受害者 {spin, clk, s8x4, v6_128, moe_128} 各自單跑；受害者 × 負載 {pm92, pm64, pm48, pm32, pm16, inf, c1800, c1100, c0500}；每個負載單跑。共 59 臂；3 輪，每輪順序隨機；負載臂 1.0 s、單跑臂 0.6 s；整體 wall 預算 420 s，超過的臂跳過並計數。
- **判準 1（主問題；以 s8x4 判，W／NCU 兩種位元組、raw／÷spin 兩種時脈都算）。**
  - T(K)＝s8x4 on GB/s＋施壓者臂內 GB/s。每輪各自算 T(K)/T(92)。÷spin 版只把受害者 GB/s 乘上 spin 的 on/alone 時間比（施壓者不校正）。
  - 只在 s8x4 on/alone < 0.97 的 K 判。
  - **優於純重新分配**：至少一個可判的 K，中位數 ≥ 1.03 且每一輪都 > 1.00。
  - **比純重新分配差**：沒有 K 算「優於」，至少一個可判 K 的中位數 ≤ 0.97 且每一輪都 < 1.00，同時沒有落在 ±3% 內的 K。
  - **只是重新分配**：其餘（可判 K 都在 ±3% 內，或方向不一致）。都不可判 → 無判定。
  - 四種組合（W／NCU × raw／÷spin）判定一致才下結論。只有位元組模型不一致 → 「依位元組模型而定，無判定」；只有時脈校正不一致 → 「時脈混淆，無判定」。
  - 另報**損益兩平的位元組倍數 k**＝(V_K − V_92) ÷ (P_92,W − P_K,W)：pmoe 真實位元組是 W 的 k 倍時合計剛好不變。ncu 量到的倍數 α＝NCU/W；α < k 才是真的「拿回」。
  - 另報交換率（相鄰兩檔：受害者多拿的 GB/s ÷ 施壓者讓出的 GB/s，W 與 NCU 各一）。
- **判準 2（同一條曲線？以 s8x4、NCU 位元組判，W 只報）。** 串流曲線＝同 job 的 inf／c1800／c1100／c0500 四點（x＝施壓者臂內 GB/s，y＝s8x4 on/alone），相鄰兩點線性內插。只判 x 落在串流曲線範圍內的 pmK。
  - 每個可判 pmK 的 d＝y_pm − y_內插。全部 |d| ≤ 0.05 → **同一條曲線**。
  - 至少一半的可判點 d < −0.05、且沒有 d > +0.05 → **pmoe 每 GB/s 傷害較大**；反之 → **較小**；其餘 → **混合**。沒有可判點 → 無判定。
- **時脈。** pmoe 在 911704 讓 burst 內時脈掉到約 1815 MHz，SM 少了可能比較不會撞功耗上限，受害者可能只是因為時脈回升而變好。所以每個負載都跑 spin、clk，raw 與 ÷spin 並列（判準 1 已把兩者都納入）。
- **範圍（先寫下）。**
  - 「少給 SM」同時改變了 pmoe 的在途 CTA 數與存取型態，不等於 token bucket。這裡回答的是「用 SM 數限 pmoe 的流量」這個實際可用的旋鈕，不是「pmoe 在任意限流法下」的性質。
  - pmoe 的 NCU 位元組是整卡量的。SM 少的時候 L2 命中率可能不同，同一個 NCU 值套到所有 K 是近似。
- **停下回報的條件（不加臂）。** 閘門 1 或 2 不過；ncu 量到的 NCU < W（不合理）；pmK 單跑時間不隨 SM 數單調變長；任何臂的 burst 內 clk 比單跑低 > 5% 或出現 0x4（照實標記，算完再回報）。
- **smoke。** 先投 `GP_SMOKE=1`（每臂 0.2 s、1 輪、閘門只記錄），只驗管線，數字不引用。量具若要修，寫在本登記下方、送正式 job 前 commit。
- **SU 預估。** E1＋E2 同一個 job，billing 2：smoke 約 6～7 分（約 1.1 SU），正式約 12～14 分（約 2.2 SU）。

**smoke 紀錄（正式 job 前補記；量具與判準都沒改）。**
- 962489 落在 hgpn007，開頭 reasons 0x88（HW power brake），0 秒退出。yk10 另外 exclude hgpn007。
- 962495（hgpn005，2 分 50 秒）管線全通：兩個閘門都過（s8x4 單跑 4,044 GB/s；pm92 下 on/alone 0.678），ncu 有值（16 個 kernel），E2 的切片 eager／graph 都與 stock 逐位元相同、Y 強制讓路 0 筆錯，bench 內 2,407 次抽查 0 筆錯。數字不引用。
- 唯一修改：job script 印分析結果時的 `head -90` 截掉了判準 2，改成 `head -160`（只影響 slurm.out 的顯示，分析檔本身完整）。

### 結論（job 962527，hgpn037，2026-12-04 02:01–02:10；2026-12-04 補登記）

**判準 1（主問題）照登記判：無判定。** 四種組合不一致：W／raw、W／÷spin、NCU／raw 判「優於」，NCU／÷spin 判「只是重新分配」。**判準 2：pmoe 每 GB/s 傷害較大**（s8x4、NCU 位元組，三個可判點 d 都 < −0.05）。兩個閘門都過；停止條件中「burst 內 clk 比單跑低 > 5%」在 pm92 觸發（1,815 對 1,980 MHz，−8.3%），0x4 出現在 6 個負載（見第 4 點）。照登記：照實標記、算完、回報，不加臂。

1. **閘門與量具。【已證】**
   - 閘門 1：s8x4 單跑 4,042 GB/s（錨點 4,044，−0.0%）。閘門 2：s8x4｜pm92 on/alone 0.679（登記範圍 0.60～0.76；911704 是 0.68，跨 job）。
   - ncu：pmoe 每次呼叫 DRAM 讀 764 MB＋寫 175 MB＝939 MB，α＝NCU/W＝1.554（≥ 1，合理）。
   - pmK 單跑時間隨 SM 數單調變長：pm92 530 µs → pm64 ×1.36 → pm48 ×1.76 → pm32 ×2.59 → pm16 ×5.05（burst 內）。
   - 串流上限校正後單跑 1,814／1,104／500 GB/s，偏離目標 < 1%。
2. **判準 1：四種組合不一致，照登記無判定。【已證】**
   - s8x4 的 T(K)/T(92) 中位數（三輪都同方向，散布 ≤ 0.011）：

     | 組合 | pm64 | pm48 | pm32 | pm16 | 判 |
     |--|--:|--:|--:|--:|--|
     | W／raw | 1.013 | 0.997 | **1.058** | **1.138** | 優於 |
     | W／÷spin | 1.021 | 1.006 | **1.070** | **1.059** | 優於 |
     | NCU／raw | 0.986 | 0.954 | 0.991 | **1.044** | 優於 |
     | NCU／÷spin | 0.995 | 0.964 | 1.006 | 0.979 | 只是重新分配 |

   - 不一致只出現在 NCU×÷spin 這一格：固定 raw 時兩種位元組模型一致，固定 W 時兩種時脈處理一致。登記只寫了「只有位元組模型不一致」與「只有時脈校正不一致」兩個子類，這個交互情形兩個都不完全符合；分析程式（依 raw 列判子類）印的是「時脈校正前後不一致」。兩個子類的結論都是無判定，所以判定不受影響。
   - 「優於」主要來自 pm32／pm16：受害者已接近回滿（0.834／0.934），施壓者每次呼叫慢 2.6～5.1 倍。
   - **損益兩平的位元組倍數 k**（s8x4）：pm64 1.25、pm48 0.97、pm32 1.47、pm16 1.86；量到的 α＝1.554。只有 pm16 的 k > α，也就是只有 pmoe 只剩 16 SM（慢 5 倍）時合計才真的上升。
   - v6_128 判「只是重新分配」（四種一致），moe_128 判「比純重新分配差」（四種一致；NCU／raw 下 pm16 合計只剩 pm92 的 0.715）。這兩個只報不判。
3. **判準 2：pmoe 每 GB/s 傷害較大（s8x4、NCU）。【已證：數字】**
   - 同 job 串流曲線（x＝施壓者臂內 GB/s，y＝s8x4 on/alone）：c0500 (500, 0.905)、c1100 (1,100, 0.791)、c1800 (1,803, 0.644)、inf (3,281, 0.350)。
   - pm92 x＝1,097、y＝0.679、d＝−0.113；pm64 x＝816、d＝−0.110；pm48 x＝625、d＝−0.129；pm32、pm16 在曲線範圍外。
   - W 位元組下同判（d＝−0.19／−0.17）。v6_128、moe_128 在 NCU 下都是「同一條曲線」（|d| ≤ 0.02），只報。
   - **事後（不在登記裡）**：若 y 改用 ÷spin，s8x4 的 d 只剩約 −0.04～−0.06，落在容差邊界上。原因見第 4 點：spin 在 pm64～pm32 慢約 9～10%，但那時 SM 時脈沒掉。
4. **時脈與功耗。【已證：數字】【推論：解讀】**
   - pm92：burst 內 clk 1,815 MHz（單跑 1,980，−8.3%，**觸發登記的停止條件**），spin on/alone 1.096，平均功耗 386 W。所以 pm92 那一點受害者的損失有一部分是時脈；這也是 ÷spin 版本 pm92 的受害者比值較高（0.744 對 raw 0.679）的原因。
   - pm64／pm48／pm32：clk 1,976～1,979 MHz（沒掉），但 spin 仍慢 1.090～1.101。【推論】這段的 spin 變慢不是時脈，可能是同 GPC 的共用資源（施壓者從組 5 開始取，和組 0–4 共用 GPC）；沒有直接量。所以在這三點，÷spin 不是純時脈校正，會高估受害者的改善。
   - 0x4（nvidia-smi）在 pm92、pm48、pm16、inf、c1800、c1100 的某些臂出現；nvidia-smi 最低 MHz 1,905～1,980。只有 pm92 的 burst 內 clk 低於單跑 5% 以上。
5. **對 vPower／BWA 的意義。【推論】**
   - 「pmoe 下有浪費可以拿回」只在 pmoe 只剩 16 SM、慢 5 倍時才成立，而且只在 s8x4 受害者、只在三個組合下成立。真實的 decode 受害者 moe_128 四種組合都更差。所以用 SM 數限 pmoe，不能當作「免費拿回頻寬」的旋鈕。
   - pmoe 對 s8x4 的每 GB/s 傷害比串流大（NCU 下），v6／moe 則落在同一條曲線上。BWA 的響應曲線因此要按受害者 × 施壓者類別分開建。改用 ÷spin 後 s8x4 的差距縮到容差邊界；但在 pm64／pm48 這兩個判定點時脈沒掉，所以這個縮小不能歸因於時脈（只有 pm92 一點有時脈下降）。

**job 962527 E1 主表**（3 輪中位數；on/alone raw（÷spin）；施壓者 GB/s 是 s8x4 臂內，W｜NCU；合計＝s8x4 on＋施壓者臂內）：

| 負載 | 施壓者單跑 µs/次 | s8x4 | v6_128 | moe_128 | 施壓者臂內 W｜NCU | s8x4 on GB/s | 合計 W｜NCU | burst clk MHz | spin on/alone |
|--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 單跑 | — | 4,043 GB/s | 3,185 GB/s | 1,946 GB/s | — | — | — | 1,980 | 1 |
| pm92 | 530 | 0.679（0.744） | 0.765（0.838） | 0.807（0.885） | 706｜1,097 | 2,746 | 3,452｜3,843 | **1,815** | 1.096 |
| pm64 | 720 | 0.735（0.808） | 0.827（0.910） | 0.864（0.951） | 525｜816 | 2,972 | 3,497｜3,788 | 1,976 | 1.101 |
| pm48 | 932 | 0.753（0.825） | 0.862（0.944） | 0.893（0.981） | 402｜625 | 3,040 | 3,442｜3,665 | 1,977 | 1.097 |
| pm32 | 1,371 | 0.834（0.910） | 0.883（0.962） | 0.924（1.008） | 281｜437 | 3,371 | 3,653｜3,809 | 1,979 | 1.090 |
| pm16 | 2,674 | 0.934（0.935） | 0.930（0.931） | 0.958（0.960） | 153｜238 | 3,775 | 3,929｜4,014 | 1,980 | 1.002 |
| inf | 261 | 0.350（0.356） | 0.437（0.444） | 0.422（0.429） | 3,281 | 1,415 | 4,695 | 1,979 | 1.016 |
| c1800 | 592 | 0.644（0.647） | 0.704（0.707） | 0.758（0.761） | 1,803 | 2,604 | 4,407 | 1,978 | 1.004 |
| c1100 | 973 | 0.791（0.794） | 0.809（0.812） | 0.853（0.856） | 1,100 | 3,199 | 4,299 | 1,979 | 1.003 |
| c0500 | 2,147 | 0.905（0.908） | 0.906（0.908） | 0.929（0.931） | 500 | 3,660 | 4,160 | 1,979 | 1.002 |

- 交換率（相鄰兩檔，W｜NCU）：s8x4 pm92→64 1.25｜0.81、64→48 0.56｜0.36、48→32 2.74｜1.77、32→16 3.15｜2.03；moe_128 全部 0.32～0.48｜0.20～0.31。
- 串流列（inf～c0500）與 962035 同一個量具，跨 job、跨節點（hgpn026 → hgpn037）吻合到 ±0.02（例：s8x4｜inf 0.345 → 0.350，c1800 0.627 → 0.644）。

### 方法

- `src/pd/yld_pm.py`、`src/pd/yld_pm_ncu.py`、`src/pd/yld_pm_an.py`，kernel 用未改的 `src/pd/yld_rl_k.cu`。job script `jobs/yk10.job.sh`（`-J yk10`，cpus 2，billing 2）。nano4 上全部在 `/work/$USER/vp/gap/`（700），凍結副本的 md5 記在 slurm.out 開頭。
- 結果在 `results/yld/yk10_962527/`（ypm.jsonl、ypm.log、ypm_an.txt、ncu_pm.csv、gpu.csv、slurm.out；E2 的 ys.jsonl、bench_S.log、check_S.log、ys_an.txt）。.so 已在 job 內刪除，未拷回。
- 重現：`python src/pd/yld_pm_an.py results/yld/yk10_962527`。
- 節點 hgpn037：開頭 reasons 0x1，health2 GEMM 1.386 ms（參考 1.394）。

### 注意與偏離

- 判準 1 的不一致是「位元組 × 時脈」的交互，登記的兩個子類都不完全符合（見第 2 點）；判定照登記都是無判定。交辦摘要寫的「依位元組模型而定」與分析程式印的「時脈校正前後不一致」各只對一半。
- ÷spin 在 pm64～pm32 不是純時脈校正（spin 慢 9～10% 時 clk 沒掉）。登記把 ÷spin 當時脈校正，這點是事後發現。
- pmoe 的 NCU 位元組是整卡量的單一值，套到所有 K 是近似（登記已寫）。
- 判準 2 的 ÷spin 版本是事後計算，不在登記裡。
- **SU**：962489 0 s、962495 170 s、962527 558 s，billing 2 → (0＋170＋558) ÷ 3600 × 2 × 5 ≈ 2.02 SU（E1＋E2 合計；962527 單獨 1.55 SU）。

## 只切時間：Tally 型 prefill kernel 切片 vs 有界讓路 Y（2026-12-04；`jobs/yk10.job.sh` E2）

**問題。** 共用 SM 時，persistent 的 FA3 prefill（grid＝SM 數）佔滿 SM，decode kernel 插不進去（M3 的雙峰）。有界讓路 Y（2026-12-01，893717）讓 prefill kernel 自己在每個 tile 檢查旗標、decode 來時退出，decode 尾巴最好、逐位元正確，但 c0 單跑時 prefill FA3 慢 +27%（續跑 launch 的成本），c16384 時尾巴退化。Tally（ASPLOS'25）的另一種做法是把長 kernel 切成固定的小片依序送，片與片之間 decode 就能插入，不需要 kernel 內輪詢。問：切片能不能用比 Y 低的 prefill 單跑代價，換到接近 Y 的 decode 尾巴。

### 預先登記（送 job 前寫下，commit 時間為證）

- **程式（新檔；`yld_bench.py`、`yld_k.cu`、`apply_yld.py` 不改）。** `src/pd/yld_slice.py`：從 `yld_bench.py` 複製，加上切片臂 S<N>、clk 受害者、solo 臂加長並隨機排序、wall 預算。分析 `src/pd/yld_slice_an.py`。Y 用 893717 編好的 `fa3vp/lib/vp_Y.so`（凍結副本，不重編），所以 **Y 與切片在同一個 job、同一個 process 裡比**。
- **切片方法（S<N>，N＝2／4／8）。** stock FA3 prefill 沿 query 維度切成 N 段依序呼叫：第 j 段是第 [j·n/N, (j+1)·n/N) 列，cache_seqlens＝c＋(j+1)·n/N，causal 是右下對齊，所以每一列看到的 key 與不切時完全相同；`num_splits=1`；輸出寫進同一個 out 的列視圖。n/N（1024／512／256）都是 FA3 hdim128 query tile（128）的倍數。N 段錄在同一個 CUDA graph 裡、送在 prefill stream 上；段與段之間 SM 空出來時，高優先權的 decode stream 先拿到。
- **正確性閘門。** `--check` 時，每個 prefill 形狀、每個 N，eager 與 graph 兩種都要與 stock 輸出逐位元相同；Y 的強制讓路檢查照 893717。任何一項不過 → 不跑 E2 bench（pre-registered stop），回報。bench 中每第 16 次 prefill 呼叫也逐位元比對。
- **形狀與臂（同 893717，去掉 sm_margin、green context、NP 臂）。** prefill c:n＝0:2048、4096:2048、16384:2048；decode（stock FA3，高優先權 stream，host 端間隔 U(100, 500) µs 觸發，每臂 400 次）bs:ctx＝32:2048、128:2048、128:8192，另加 clk（1 warp 的 clock64／%globaltimer kernel，量 burst 內 SM 時脈與極小 kernel 的反應時間）。
  - PD 臂：prefill kind {stock0, Y0, S2, S4, S8} × 3 形狀 × 4 個 decode。
  - solo prefill 臂：{stock0, Y0, Ymain0, S2, S4, S8} × 3 形狀，每臂 1.5 s（893717 是 1.0 s），每輪隨機順序。
  - 3 輪；wall 預算 420 s。
- **量測。** decode：lat p50／p99（ev0→ev1）、react p50／p99（ev0→探針）；比值＝lat p99 ÷ 同一輪 solo_D 的 lat p50（同 893717 的表）。prefill：solo 每次呼叫時間（steady window 的 span ÷ 次數）；o_K＝solo_K ÷ solo_stock0 − 1。雜訊底＝stock0 solo 三輪的全距 ÷ 中位數。
- **判準（寫死；只在 c0:2048 判，即 (a) 的形狀，也是 Y 代價 +27% 的地方）。**
  - **切片優於 Y**：存在某個 N，同時滿足
    (a) o_S ≤ 0.5 × o_Y（兩者都用本 job 的 solo）；
    (b) 三個 decode 組態都滿足 S 的 lat p99（µs，3 輪中位數）≤ 1.10 × Y 的 lat p99；
    (c) S 的所有逐位元檢查都過。
  - 否則判**否**。
  - c4096、c16384 用同一個公式報，但不判：那裡 Y 的代價只有 +5%／+2%，一半是 2.5%／1%，在雜訊底以下。
  - 時脈：判定用 raw p99。另列以 clk 校正的比值（比值 × 該 kind 的 burst 內 MHz ÷ solo MHz）；校正後判定翻轉就註明「時脈混淆」。
- **預期（只是紀錄，不影響判定）。** c0 時 prefill 一次約 85～95 µs，S4 每段約 20～25 µs，反應時間大約是半段到一段，可能接近 Y（react p99 約 23 µs）。但 causal 下前幾段很短、每段只有 128 個 tile（< 132 SM），波形量化與段間空檔會讓單跑變慢，o_S 是否 ≤ 13.5% 不確定。
- **出乎預期就停下回報，不加臂。** 包括：本 job 的 o_Y（c0）不在 0.15～0.40（893717 是約 +27%，跨 job）；逐位元檢查失敗；stock0 的 decode p99 比值和 893717 差一倍以上。
- **注意（先寫下）。** 這個 harness 的 prefill 是連續送的，會撞功耗上限（893717 的更正：prefill 單跑就 594 W，PD 臂時脈 1650～1980 MHz），而且 decode 只有 attention，沒有 MoE。所以這裡只比較 Y 與切片這兩種讓路機制的相對位置，不推 serving 的絕對收益。cpus 2（893717 是 4），host 端觸發節奏可能略有不同，所以 Y 的比較以同 job 為準，893717 的數字只當跨 job 參考。
- **SU。** 見上一節（E1、E2 同一個 job）。

### 結論（job 962527，hgpn037，2026-12-04 02:06–02:10；2026-12-04 補登記）

**照登記判：否。** 在 c0:2048 沒有任何 N 同時滿足成本與尾巴兩個條件：S2 成本夠低但尾巴差，S4／S8 尾巴接近 Y 但成本更高。沒有觸發停止條件。

1. **正確性與錨點。【已證】**
   - `--check`：三個形狀 × N＝2／4／8，eager 與 graph 都與 stock 逐位元相同（max_abs 0）；Y 強制讓路 36 次＋graph 內 0 筆錯。bench 內逐位元抽查 32,633 次，0 筆錯（S2 6,690、S4 5,603、S8 3,314）。
   - o_Y（c0）＝0.202，在登記範圍 0.15～0.40 內（893717 約 +27%，跨 job）。
   - stock0 的 decode p99 比值和 893717 相比，9 格都在 ×1.00～×1.06（例：c0／32:2048 2.89 對 2.79，c16384／32:2048 11.16 對 11.07），沒有差一倍。
2. **c0:2048 的判定。【已證】**

   | kind | solo µs/次 | o_K | ≤ 0.5·o_Y＝0.101？ | p99 S/Y：32:2048 | 128:2048 | 128:8192 | 都 ≤ 1.10？ |
   |--|--:|--:|--|--:|--:|--:|--|
   | stock0 | 91.3 | 0 | — | — | — | — | — |
   | Y0 | 109.8 | 0.202 | — | 1 | 1 | 1 | — |
   | S2 | 95.5 | 0.046 | 是（在雜訊底 0.087 內） | 1.586 | 1.272 | 1.091 | 否 |
   | S4 | 120.8 | 0.323 | 否 | 1.332 | 1.139 | 1.058 | 否 |
   | S8 | 190.5 | 1.086 | 否 | 1.173 | 1.047 | 1.031 | 否 |

   - 時脈校正後的判定相同（三個 N 的 p99 條件仍不過），沒有時脈混淆。
   - 本 job c0 的 stock0 雜訊底是 0.087（三輪 85.5～93.5 µs），S2 的 o＝0.046 在雜訊底內。
3. **只報、不判的觀察。【已證：數字】【推論：解讀】**
   - **切片的反應時間與 context 無關**：S4／S8 的 react p99 在三個形狀都是 9～12 µs；Y 是 24／68～72／220～230 µs（c0／c4096／c16384）。【推論】切片的讓路點是段邊界，與 tile 長度無關；Y 的讓路粒度是一個 tile，隨 context 變長。
   - **長 context 時 S8 的尾巴遠低於 Y，但代價很大**：c16384／32:2048 的 lat p99 S8 100 µs 對 Y 285 µs（S/Y＝0.35），但 S8 單跑慢 72%，Y 只慢 1.8%。c4096 的 S8 也在三個 decode 都 ≤ 1.10 × Y，但成本 +84%。
   - S2 在 c16384 幾乎沒有效果（32:2048 p99 810 µs ≈ stock0 815 µs）。
   - 切片臂的 burst 內時脈比 Y 低：c0 時 S2～S8 1,808～1,835 MHz，Y0 1,964 MHz（solo 1,981）。
4. **對 vPower 的意義。【推論】** Tally 型切片在 (a) 的短 prefill 形狀上贏不了 Y：段數少就插不進去，段數多就因 causal 前段很短、每段只有 128 個 tile（< 132 SM）而浪費 SM。它的優點是反應時間固定（約 10 µs）而且不改 kernel，所以在長 context（Y 退化的地方）可以當 Y 的補充；但那裡的成本（+72～84%）也還沒有在登記的判準下驗過。

**job 962527 E2：各形狀 solo 成本 o_K（3 輪中位數）與 decode lat p99 比值（p99 ÷ solo_D p50；括號是時脈校正）**

| prefill | stock0 | Y0 | S2 | S4 | S8 | 32:2048 p99 比 stock0／Y0／S2／S4／S8 |
|--|--:|--:|--:|--:|--:|--|
| c0:2048 | 0 | +0.202 | +0.046 | +0.323 | +1.086 | 2.89／1.19／1.90／1.58／1.41 |
| c4096:2048 | 0 | +0.055 | +0.013 | +0.062 | +0.838 | 8.33／1.68／4.22／2.23／1.39 |
| c16384:2048 | 0 | +0.018 | +0.016 | +0.023 | +0.722 | 11.16／3.89／11.10／4.45／1.35 |

其餘 decode 組態與時脈校正值在 `results/yld/yk10_962527/ys_an.txt`。

### 方法

- `src/pd/yld_slice.py`、`src/pd/yld_slice_an.py`，Y 用凍結的 `vp_Y.so`（md5 77c2cd76…，893717 編）。job script `jobs/yk10.job.sh`（E2 部分）。
- 結果在 `results/yld/yk10_962527/`（ys.jsonl、bench_S.log、check_S.log、ys_an.txt）。重現：`python src/pd/yld_slice_an.py results/yld/yk10_962527`。

### 注意與偏離

- 這個 harness 的 prefill 是連續送的，c4096／c16384 的 stock0 PD 臂時脈掉到 1,515～1,547 MHz（登記已寫：只比較相對位置，不推 serving）。
- c0 的 stock0 雜訊底 0.087 偏大（三輪 85.5～93.5 µs）。S2 成本條件「過」落在雜訊底內；不影響判定（S2 在尾巴條件不過）。
- SU 見 E1 節（同一個 job）。

## 讓出曲線改用 SLO 達標率重讀（2026-12-04；0 SU，既有資料 851325、851425）

**問題。** 「拉高 prefill 份額」那節（851325／851425）只用 TTFT p50 與 P99 TBT 判讀，結論是「落在同一條取捨曲線上」。但主指標是 DistServe 派達標率（SCOREBOARD v1：TTFT ≤ k·TTFT_solo 且 TPOT ≤ k·TPOT_solo）。這裡改用達標率重讀，看用 TBT 的餘裕去換 TTFT 對主指標是否划算。

**方法。**
- 每個臂的 r13.json，取逐請求的 `ttfts`、`itls`、`errors`，去掉頭尾各 10%。
- TPOT＝itls 的平均。
- solo 門檻取同 job g0 的 mixed4096_p256_v3.solo：
  - 851325：TTFT 42.5 ms、TPOT 3.62 ms。
  - 851425：TTFT 41.9 ms、TPOT 3.61 ms。
- 只有 (a) 13 req/s 一個 rate，所以**不是 goodput，只是單一 rate 的達標率**。

| 臂 | 達標 k=7.5 | 達標 k=10 | 只看 TTFT 達標 k=7.5 |
|--|--:|--:|--:|
| mixed4096（851325） | 1.000 | 1.000 | 1.000 |
| pd_prio_go | 0.925 | 0.979 | 0.925 |
| kBeq／kBgt | 0.939／0.948 | 0.988／0.984 | 同左 |
| 讓出 k=1 | **1.000** | 1.000 | 1.000 |
| 讓出 k=2 | 0.993 | 1.000 | 0.993 |
| 讓出 k=4 | 0.964 | 0.994 | 0.964 |
| mixed4096（851425） | 1.000 | 1.000 | 1.000 |
| k=1（851425 重跑） | 1.000 | 1.000 | 1.000 |
| k=1＋T1／T2／T4 | 0.999／0.975／0.909 | 1.000／0.995／0.984 | 同左 |

**結論。**
- 【已證】pd_prio_go 在 (a) 13 req/s 沒達標的請求**全部來自 TTFT**；所有臂的 TPOT 都 100% 達標。也就是 decode 在主指標上有大量餘裕。
- 【已證】讓出 k=1 把達標率從 0.925 拉到 1.000，和 mixed 相同。用 P99 TBT 看它是「沿曲線移動」，但對主指標來說是划算的交換。
- 【推論】pd_prio_go 在 (a) 輸給 mixed 的 goodput（FINAL v3：−16.8%），很可能可以靠「decode 有餘裕時讓 prefill」收回一部分。代價是 Sarathi 派 P99 TBT 容量會變差（k=1 的 P99 TBT 是 mixed 的 0.86～0.87，原本是 0.50）。
- 限制：
  - 單一 rate、mixed 也是 100%，分不出 goodput 高低。
  - pyhook17 是舊版，最終版是 pyhook41。
  - 要判 goodput，必須用最終版跑 rate 網格。
- 含義：依 SLO 餘裕輪流（decode 餘裕大就讓 prefill，接近 TBT 門檻才保護 decode）是值得用 serving 驗證的方向；固定的 k=1 是它的靜態下界。

## 依 SLO 餘裕讓 prefill：最終版 PD 上能不能收回 (a) 的 goodput（2026-12-04 登記；`src/pyhook42`、`jobs/jsrv42.job.sh`）

**問題。** 上一節用達標率重讀舊的讓出曲線（pyhook17，(a) 13 req/s）：pd_prio_go 的失敗全來自 TTFT，TPOT 全部達標，讓出 k=1 達標 1.000。這裡在最終版 PD（pyhook41）上跑完整 rate 網格，回答兩件事：
1. 固定讓出 k=1，能不能收回 pd_prio_go 在 (a) 對 mixed4096 的 v1 goodput 差距（FINAL v3：−16.8%）？
2. 依 SLO 餘裕決定讓不讓（decode 有餘裕才讓），能不能比固定 k=1 更好，或至少在高 rate 不讓 TPOT 失守？

### 預先登記（送 smoke 之前寫下，commit 時間為證）

**旋鈕狀態。**
- 【已證，讀碼】`VP_PF_YIELD_K`／`VP_PF_TRIG` 從 pyhook17 一路繼承到 pyhook41。pyhook41 的「prefill 在途」條件是 `job["done"].is_set() and job["ev"].query()`，也就是 GPU event（pyhook22 的修正），不需要開 PFLOG。
- 讓出次數：server log 每 200 次 prefill launch 印一行 `[vp_pdmux] ... decode yields N`。這是累計值，含 warm 與 solo。
- 新增 pyhook42＝pyhook41＋`VP_PF_SLACK=1`（不設時完全不動作）。jsrv42＝jsrv41＋arm 後綴 `_ks`（設 `VP_PF_SLACK=1`），並把最後幾行讓出計數印進 .out。

**臂 4 的規則（參數一次定好，看到結果後不調）。** 只在 PD prefill 的 GPU 工作還在途、decode batch 非空時才判斷。
- W＝最近 32 個 decode launch 間隔，含讓出造成的空檔、不含閒置空檔，是 TBT 的代理量。
- G＝這一步若讓出時的開口空檔：距上次 launch 的時間＋decode 步 EMA。
- 常數：T_solo＝3.61 ms（883011 mixed4096 solo 的 TPOT p50，即 score_multi 的 T_iter）；TPOT_SLO＝7.5·T_solo＝27.1 ms；TAIL＝0.5·25·T_solo＝45.1 ms。
- 第 1 級（餘裕大）：mean(W) ≤ 0.5·TPOT_SLO＝13.5 ms 且 G ≤ TAIL，就讓出，可以連續讓。
- 第 2 級：mean(W) ≤ 0.7·TPOT_SLO＝19.0 ms、max(W) ≤ TAIL、G ≤ TAIL、上一步沒讓，就讓出（等於 k=1）。
- 其他情況不讓。
- 讓出本身的動作與 k=1 相同：等約一個 decode 步，或等到 prefill 做完。
- 設計理由：TPOT 是逐 request 的平均，W 的平均是它的即時估計，留 30% 給不同 request 間的差異與之後的步數。連續讓出時，開口空檔不超過 Sarathi m=25 門檻的一半。
- 已知性質：第 2 級最多和 k=1 一樣多，只有第 1 級能讓得比 k=1 多。

**四個臂（同 job、同節點、各 1 GPU、10 CPU）。**

| GPU | 臂 | hook | 說明 |
|--|--|--|--|
| g0 | mixed4096_p256_v3 | pyhook41 | 最強 baseline，同 FINAL v3 |
| g1 | pdpriogo_p256_v3_kE_kL_kI_kV4096_kO_kX4_kC | pyhook41 | pd_prio_go，同 FINAL v3 |
| g2 | 同上＋`_kY1` | pyhook41 | 固定讓出 k=1 |
| g3 | 同上＋`_ks` | pyhook42 | SLO 餘裕讓出 |

- 其餘設定與 883011 相同：TEXTPOOL 真實文本、每段不重疊、MAXRUN 256、moecfg_tuned、LPCHECK、NSOLO 64、低段 1／2.5／5／8（各 300 個 request）。
- 包檔：`results/a0q/packfiles/yield/pack_yfa.lst`（正式）、`pack_ysm.lst`（smoke）。

**偏離 FINAL v3。**
- rate 網格：883011 是逐臂不同（mixed 14～18，PD 11～15）。這次四臂一律用 **11 12 13 14 15 16**，每點 1,000 個 request。
  - 理由：同一個網格，四臂在同一個 rate 用同一段 prompt、同一個 seed。讓出臂可能落在 mixed 的 15.49 附近，上限要高於它。pool 只有 k0～k11 段，最多 6 個 v1 點。
  - 對既有交叉點的影響：mixed 15→16（15.49 落在其中）、PD 12→13（12.88 落在其中）的區段都還在。
- 時間：883011 是 25:39，這次多一個點（約 +1.5 分鐘），`--time=00:33:00`。
- 臂 1～3 仍用 pyhook41（遠端 md5 與 repo 相同），只有臂 4 用 pyhook42。

**指標。**
- 主指標：SCOREBOARD v1 @90% goodput（k=7.5，`src/pd/score_multi.py`，ref＝同 job g0 的 mixed4096 solo）。
- 也報：v1 k=10（`V1_K=10`）與 @99%；Sarathi P99 TBT 容量 m=5、25（`SARATHI_MS="5 25"`）；逐 rate 的 TTFT p50／p99、P99 TBT、TPOT p50、throughput、v1 達標率與失敗原因（`src/pd/yield_rates.py`）；good output tok/s＝goodput×256。
- 成績用 %，正值代表較好。

**判準。**
- 雜訊：FINAL v3 對 v2 的重複差 <0.2%（mixed 15.49 對 15.47，pd 12.88 對 12.87）。本 job 的 pd_prio_go 對 12.88 的差另外列出，當作這次的重複檢查。
- 臂 3 或臂 4 對臂 2 的 v1 @90% 改善 >0.2%，才算有效。若在 0.2%～2% 之間，另外標「在 SCENARIOS 的 2% 平手線內」。
- 另報臂 3、臂 4 對 mixed 的差距。
- 預期（寫下，不是判準）：k=1 與臂 4 在 11～13 的 TTFT 下降，v1 交叉點上移。高 rate 時 k=1 的 TPOT 可能逼近 27.1 ms。Sarathi m=5 容量會下降。k=10 與 m=25 很可能落在網格之外（883011：mixed ≥18、PD ≥15），只能報界限。

**smoke（單卡，正式 job 之前）。**
- `pack_ysm.lst`：pyhook42，臂＝_kY1 與 _ks，warm、solo、(a) 13 req/s 600 個 request，KEEPTEXT=1，LPCHECK。
- 通過條件，任一不符就停下回報，不投正式 job：
  - 兩臂讓出次數都 >0，且 `[vp_slack]` 的 tier／deny 計數合理；
  - 13 req/s 的 TTFT p50 低於 883011 pd_prio_go r13 的 155 ms（跨節點，只看方向）；
  - 沒有 Traceback；`req-pool reuse hits`（step 還在跑）＝0；
  - solo 64 條輸出前 64 字元與 883011 pd_prio_go 的 solo 相同，兩臂之間 solo 也相同；LPCHECK 正常。

### smoke 結果（job 962263，hgpn052，01:04–01:18，billing 10 × 13:37 ⇒ 11.4 SU）——通過
| 臂 | 13 req/s TTFT p50 | TPOT p50 | P99 ITL | 讓出次數（400 次 launch 時，累計） |
|--|--:|--:|--:|--|
| 883011 pd_prio_go（參考，別的節點） | 155 ms | 14.7 | 24.7 | 0 |
| _kY1 | 83.6 ms | 16.8 | 43.3 | 475 |
| _ks | 118.0 ms | 15.4 | 34.7 | 281（第 1 級 165、第 2 級 116；擋下：mean 105、tail 718、open-gap 102、連續 240） |
- 【已證】兩個旋鈕都生效，讓出次數 >0、TTFT 往下；`[vp_slack]` 的兩級都有觸發。
- 【已證】server log 0 個 Traceback；req-pool reuse hits（step 還在跑）＝0。
- 【已證】輸出：solo 64/64 兩臂互相相同，前 64 字元與 883011 pd_prio_go 的 solo 64/64 相同；LPCHECK 8 個 prompt 的 token 與 logprob 和 883011 完全一樣（max |Δlogprob| 0）。warm 兩臂 44/64、13 req/s 558/600 相同（排程不同造成批次組成不同，與既有的「不同臂」一致率同級）。
- 收尾的 `x3_srv_cmp.py` 有 Traceback（KEEPTEXT=1 時 JSON 欄位是 list），是比較腳本的問題，不影響 server 與 bench。

## BWA G0：離線回放（2026-12-04；0 SU；`src/pd/bwa_model.py`、`src/pd/bwa_replay.py`）

**問題。** BWA_PLAN §7 G0：用 962035／962527 的表建響應曲線，實作 §4 的 v2 連續份額控制器與 §4b 的 v1 門檻版，用合成的權重軌跡離線回放，看決策邏輯是否滿足閘門「等價值時 100% 選 ∞；回放的 J 不低於 ∞」。另依協調者要求（新穎度查核：最接近的先例是 Beaver，arXiv 2610.02522，開關式、單向保護 decode）加一臂 **Beaver 型開關閘門**。**這裡只驗決策邏輯：曲線來自分區 harness（40／92 green context），不是整卡 pd_prio_go；反方向（限 decode）沒有量過，是假設的曲線。**

### 結論

**G0 閘門：照計畫原文（§4 v2＝log 目標）不過，停在 G0 回報。** 不需要任何參數就成立的問題只有第 1 點；第 2 點是依參數而定的設計警告：

1. **log 目標與 §5 P3 矛盾：等權重時不停在 φ_free。【已證：在模型內】【推論：真實是否如此取決於 1.8～3.3 TB/s 這段沒量過的曲線】**
   - §2 寫「兩方都是 1 時停在 ∞（η<1）」，這是**線性**加總 J＝Σwᵢ·Tᵢ 的性質。§4 v2 改成 J＝Σwᵢ·log Tᵢ（比例公平）之後，平衡條件變成 w_D·T_D′/T_D＝w_P·T_P′/T_P：受害者的相對進度（0.35）遠低於施壓者（0.80），log 目標會**主動**限施壓者。
   - 直接核對資料點（不靠內插）：s8x4｜串流，962035 的 ln(0.627/0.345)＋ln(1800/3203)＝+0.597−0.576＝**+0.021 > 0**，c1800 的 log-J 已經高於不限。v6、moe 在 c1800 是負的（−0.07），但在 1.8～3.3 TB/s 之間（線性內插）有內部最佳點。
   - 回放：等權重、log 目標下，串流三對的 oracle（事後最佳固定份額）都離開 φ_free：s8x4 φ 0.699→0.555（J +4.9%）、v6 0.701→0.630（+1.2%）、moe 0.813→0.730（+2.8%）。v2 跟著過去（Δφ −0.14／−0.07／−0.08；γ＝1 或關掉擾動回饋時 κ＝0 與 κ＝4 都一樣），所以不是 κ 太小造成的。pmoe 三對（SM 數只有離散檔）停在 φ_free。
   - 線性目標：所有 v1／v2 變體在等權重格 100% 的窗口都不限，Δφ＝0。**閘門的「等價值時 100% 選 ∞」只有線性目標過。**
2. **設計警告：只要 κσ² 大到會縮步長，「不確定性縮步長」（γ_eff＝γ/(1+κσ²)）在權重翻轉時就會追蹤落後、輸給不限。【已證：在模型內，方向】【推論：輸多少取決於我選的 γ、κ 與 σ 的正規化，沒有掃 κ】**
   - BWA_PLAN §4 沒有給 γ、κ 的值。下面的 γ＝0.3、κ＝4、σ 以 0.05 正規化都是我選的；γ＝1、κ＝0 也是計畫公式的合法設定，而它 60 格都不輸，所以閘門的「回放的 J 不低於 ∞」**有一組合法參數能過**。
   - 縮步長在**起點是 φ_free** 時確實讓 φ 留在原點附近；但一旦離開，它也同樣拖慢**回來**的速度。權重翻轉（D 高 → P 高）時，φ 卡在錯的一側好幾個窗口。
   - γ＝0.3＋κ＝4：sw50 的 12 格（6 對 × 2 目標）有 8 格輸給不限（例：線性 moe｜串流 −19.8%、v6｜pmoe −17.2%），sw200 有 4 格輸。κ＝0 時剩 sw50 2 格、sw200 1 格，全是 moe｜pmoe（離散致動：γ＝0.3 時逐檔經過中間的 SM 檔位，每一檔在新權重下都比不限差）。
   - **不是擾動回饋造成的**：把擾動回饋關掉（fb0，只剩前饋＋縮步長）後，輸的格數與數值完全相同（γ0.3 κ4：sw50 8 格、sw200 4 格；γ1 κ4：sw50 3 格）。第一版回放的擾動梯度估計有兩個缺陷（φ 移動中仍做差分、權重翻轉後沒清掉舊梯度），已修正後重跑，本節數字都是修正後的。
   - **純前饋（γ＝1，每窗口直接跳到 φ*）＋κ＝0：60 格（6 對 × 5 軌跡 × 2 目標）全部不輸給不限**（每格 3 個 seed 的最小值都 ≥ −0.5%），與 oracle 的差 ≤ 0.4%（固定權重格）。γ＝1＋κ＝4 仍在 sw50 輸 3 格（線性 v6｜串流 −6.6%、moe｜串流 −13.3%、v6｜pmoe −2.6%）。
   - 事後變體（不在計畫裡）v2t：不確定性改成把**目標**往 φ_free 縮（φ_target＝φ_free＋(φ*−φ_free)/(1+κσ²)），步長不縮：60 格不輸，但在反方向（沒量過、σ 大）的 P 高格只拿到 oracle 的一小部分（例：線性 s8x4｜串流 Phi +1.4%，oracle +14.7%）。
   - 另見：log 目標、γ0.3 κ4 **開著**擾動回饋時，等權重的 moe｜串流 −4.9%、v6｜串流有 seed 低於不限（fb0 版不輸）。機制沒拆；log 目標本身已經在第 1 點不過，這裡只記錄。
3. **v1 門檻版：60 格全部不輸，等權重兩種目標都 100% 不限。【已證：在模型內】** 代價是在不確定的一側不動：線性 Phi 格的串流三對都是 +0.0%（oracle +4～15%），因為反方向的 σ 讓 LCB ≤ 0。
4. **Beaver 型開關閘門（重疊時把施壓者壓到最低檔或停、方向固定保護 decode）：等權重、P 高、切換格全輸；D 高格多數贏（log 目標下 pmoe 對的 D 高格也輸：bvmin 2 格、bvstop 4 格）。【已證：在模型內】**
   - 等權重：線性 −10.6%～−30.9%，log −37%～−96%（停）。P 高格：線性 −58%～−78%。
   - D 高格：線性下 bvstop 打平 oracle（s8x4｜串流 +95.0%），bvmin 是 +82%；log 下 bvstop 在串流三對變成 +8%／−18%／−39%（把 prefill 壓到 0 在 log 下代價無限大）。
   - 【推論】Beaver 型開關在「decode 永遠比較值錢」的前提下最好，但它沒有原點：等價值或 prefill 有急迫性時它固定往錯的方向推。回放裡所有臂都假設全時重疊，所以 Beaver「不重疊時不限」的好處、與 BWA 的 work-conserving 在這裡都沒有體現（兩者同樣受益）。

**依「查清機制才能關線」：帳寫「暫停在 G0」。** 兩個問題都是目標函數／更新律的設計選擇，不是調參數能蓋過的：
- 選項 A：§4 的 J 改回線性加權（§2 原意，P3 成立），log 只當「防餓死」的下限約束。
- 選項 B：保留 log，但承認等權重時的平衡點不是 φ_free，P3 與 G0 閘門要改寫（需使用者決定）。
- 更新律：前饋為主（γ＝1），不確定性用來縮目標或當 v1 式的門檻，不縮步長。

### 回放主表（3 個 seed 的中位數；J 相對不限的變化 %；* ＝ 有 seed 低於不限超過 0.5%）

- 線性：J＝Σwᵢ·Tᵢ，報 ΣJ_ctrl/ΣJ_free − 1。log：J＝Σwᵢ·ln Tᵢ，報 exp(ΔΣJ/Σw) − 1（加權幾何平均進度的變化）。
- 軌跡（2 s、400 個 5 ms 窗口，全時重疊）：eq (1,1)、Dhi (w_D,w_P)＝(1,0.2)、Phi (0.2,1)、sw50／sw200（Dhi↔Phi 每 50／200 ms 切換）。
- 欄：oracle＝事後最佳固定份額；v2 γ0.3＝計畫公式（前饋目標＋縮步長＋擾動回饋）配 γ＝0.3（我選的值），γ1＝純前饋；fb0＝關掉擾動回饋；v2t＝事後變體；bvmin／bvstop＝Beaver 型（最低檔／停）。每個控制器 × 軌跡輸了幾格的統計在 `summary.txt` 末尾。
- sw 格的 oracle 是固定份額，所以動態控制器可以高於它。完整表（含與 oracle 的差、不限窗口比例、Δφ）在 `results/yld/bwa_g0/replay.txt`，矩陣在 `summary.txt`。

**線性目標**（全部 30 格）

| pair | 軌跡 | oracle | v2 γ0.3 κ0 | v2 γ0.3 κ4 | 同左 fb0 | v2 γ1 κ0 | v2 γ1 κ4 | v2t γ1 κ4 | v1 | bvmin | bvstop |
|--|--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| s8x4｜串流 | eq | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | −10.6* | −12.7* |
| s8x4｜串流 | Dhi | +95.0 | +93.8 | +92.9 | +92.9 | +94.3 | +94.0 | +47.7 | +82.3 | +82.3 | +95.0 |
| s8x4｜串流 | Phi | +14.7 | +14.4 | +12.9 | +12.7 | +14.5 | +14.0 | +1.4 | +0.0 | −65.2* | −76.0* |
| s8x4｜串流 | sw50 | +0.0 | +25.2 | −8.9* | −8.9* | +44.0 | +1.7 | +17.5 | +30.5 | −10.6* | −12.7* |
| s8x4｜串流 | sw200 | +0.0 | +39.1 | +1.4 | +1.6 | +44.0 | +25.9 | +18.3 | +30.5 | −10.6* | −12.7* |
| s8x4｜pmoe | eq | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | −17.7* | −17.7* |
| s8x4｜pmoe | Dhi | +19.6 | +19.4 | +19.4 | +19.4 | +19.6 | +19.6 | +19.6 | +19.6 | +19.6 | +19.6 |
| s8x4｜pmoe | Phi | +32.3 | +32.0 | +29.1 | +29.1 | +32.1 | +31.3 | +4.5 | +23.0 | −57.5* | −57.5* |
| s8x4｜pmoe | sw50 | +0.0 | +9.8 | −10.6* | −10.6* | +25.7 | +6.7 | +11.5 | +21.3 | −17.7* | −17.7* |
| s8x4｜pmoe | sw200 | +0.0 | +21.8 | +5.8 | +5.7 | +25.7 | +18.4 | +12.2 | +21.3 | −17.7* | −17.7* |
| v6_128｜串流 | eq | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | −16.5* | −18.6* |
| v6_128｜串流 | Dhi | +67.1 | +66.6 | +66.0 | +66.1 | +66.9 | +66.8 | +37.9 | +56.1 | +56.1 | +67.1 |
| v6_128｜串流 | Phi | +13.0 | +12.7 | +11.4 | +11.1 | +12.7 | +12.3 | +1.2 | +0.0 | −65.7* | −76.5* |
| v6_128｜串流 | sw50 | +0.0 | +18.9 | −15.7* | −15.7* | +34.6 | −6.6* | +15.5 | +22.6 | −16.5* | −18.6* |
| v6_128｜串流 | sw200 | +0.0 | +30.5 | −6.3* | −6.3* | +34.6 | +17.3 | +15.9 | +22.6 | −16.5* | −18.6* |
| v6_128｜pmoe | eq | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | −25.6* | −25.6* |
| v6_128｜pmoe | Dhi | +6.2 | +6.2 | +6.2 | +6.2 | +6.2 | +6.2 | +6.2 | +6.2 | +6.2 | +6.2 |
| v6_128｜pmoe | Phi | +15.2 | +15.1 | +13.7 | +13.6 | +15.1 | +14.7 | +1.9 | +0.0 | −58.9* | −58.9* |
| v6_128｜pmoe | sw50 | +0.0 | +2.4 | −17.2* | −17.2* | +10.6 | −2.6* | +4.0 | +3.2 | −25.6* | −25.6* |
| v6_128｜pmoe | sw200 | +0.0 | +8.7 | −2.7* | −2.8* | +10.6 | +6.1 | +4.1 | +3.2 | −25.6* | −25.6* |
| moe_128｜串流 | eq | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | −18.8* | −22.5* |
| moe_128｜串流 | Dhi | +67.3 | +67.0 | +66.6 | +66.7 | +67.2 | +67.1 | +49.9 | +59.8 | +59.8 | +67.3 |
| moe_128｜串流 | Phi | +4.3 | +4.2 | +3.8 | +3.7 | +4.2 | +4.1 | +0.4 | +0.0 | −67.8* | −78.5* |
| moe_128｜串流 | sw50 | +0.0 | +14.6 | −19.8* | −19.8* | +28.4 | −13.3* | +19.2 | +23.0 | −18.8* | −22.5* |
| moe_128｜串流 | sw200 | +0.0 | +24.8 | −12.8* | −12.8* | +28.4 | +10.3 | +19.4 | +23.0 | −18.8* | −22.5* |
| moe_128｜pmoe | eq | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | −30.9* | −30.9* |
| moe_128｜pmoe | Dhi | +1.9 | +1.9 | +1.9 | +1.9 | +1.9 | +1.9 | +1.9 | +1.9 | +1.9 | +1.9 |
| moe_128｜pmoe | Phi | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | −62.7* | −62.7* |
| moe_128｜pmoe | sw50 | +0.0 | −6.0* | −7.6* | −7.6* | +0.9 | +0.9 | +0.9 | +0.9 | −30.9* | −30.9* |
| moe_128｜pmoe | sw200 | +0.0 | −1.0* | −1.2* | −1.2* | +0.9 | +0.9 | +0.9 | +0.9 | −30.9* | −30.9* |

**log 目標**（全部 30 格）

| pair | 軌跡 | oracle | v2 γ0.3 κ0 | v2 γ0.3 κ4 | 同左 fb0 | v2 γ1 κ0 | v2 γ1 κ4 | v2t γ1 κ4 | v1 | bvmin | bvstop |
|--|--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| s8x4｜串流 | eq | +4.9 | +4.7 | +3.6 | +4.8 | +4.8 | +4.8 | +2.9 | +0.0 | −37.3* | −84.3* |
| s8x4｜串流 | Dhi | +65.3 | +64.9 | +64.9 | +64.9 | +65.2 | +65.2 | +65.2 | +65.2 | +61.2 | +8.0 |
| s8x4｜串流 | Phi | +0.4 | +0.3 | +0.3 | +0.3 | +0.3 | +0.3 | +0.3 | +0.0 | −75.6* | −97.7* |
| s8x4｜串流 | sw50 | +4.9 | +19.2 | +10.9 | +10.9 | +28.7 | +26.4 | +28.8 | +28.5 | −37.4* | −84.7* |
| s8x4｜串流 | sw200 | +4.9 | +26.2 | +23.7 | +23.4 | +28.8 | +28.1 | +28.8 | +28.5 | −37.3* | −84.2* |
| s8x4｜pmoe | eq | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | −45.4* | −45.4* |
| s8x4｜pmoe | Dhi | +1.8 | +1.5 | +1.5 | +1.7 | +1.7 | +1.7 | +1.7 | +1.7 | +1.1 | +1.1 |
| s8x4｜pmoe | Phi | +11.7 | +11.6 | +11.5 | +11.5 | +11.6 | +11.6 | +6.4 | +9.4 | −70.5* | −70.5* |
| s8x4｜pmoe | sw50 | +0.0 | +1.9 | +0.4* | +0.4* | +6.5 | +5.6 | +3.7 | +5.5 | −45.4* | −45.4* |
| s8x4｜pmoe | sw200 | +0.0 | +5.4 | +4.3 | +4.5 | +6.5 | +6.3 | +4.0 | +5.5 | −45.4* | −45.4* |
| v6_128｜串流 | eq | +1.2 | +1.0 | +0.9* | +1.2 | +1.2 | +1.2 | +0.9 | +0.0 | −43.7* | −89.2* |
| v6_128｜串流 | Dhi | +39.4 | +39.3 | +39.3 | +39.3 | +39.4 | +39.4 | +39.3 | +39.3 | +34.2 | −17.6* |
| v6_128｜串流 | Phi | +0.5 | +0.4 | +0.5 | +0.5 | +0.5 | +0.5 | +0.4 | +0.0 | −76.4* | −98.6* |
| v6_128｜串流 | sw50 | +1.2 | +11.3 | +3.4 | +3.4 | +18.3 | +16.1 | +18.2 | +18.1 | −43.7* | −89.8* |
| v6_128｜串流 | sw200 | +1.2 | +16.5 | +13.9 | +13.9 | +18.4 | +17.8 | +18.2 | +18.1 | −43.7* | −89.2* |
| v6_128｜pmoe | eq | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | −46.1* | −46.1* |
| v6_128｜pmoe | Dhi | +2.3 | +2.2 | +2.2 | +2.2 | +2.3 | +2.3 | +2.3 | +2.3 | −7.3* | −7.3* |
| v6_128｜pmoe | Phi | +3.9 | +3.9 | +3.9 | +3.9 | +3.9 | +3.9 | +2.8 | +0.0 | −68.7* | −68.7* |
| v6_128｜pmoe | sw50 | +0.0 | +0.4 | −0.1 | −0.1 | +3.1 | +2.9 | +2.5 | +1.1 | −46.1* | −46.1* |
| v6_128｜pmoe | sw200 | +0.0 | +2.5 | +2.1 | +2.2 | +3.1 | +3.0 | +2.5 | +1.1 | −46.1* | −46.1* |
| moe_128｜串流 | eq | +2.8 | +2.5 | −4.9* | +2.8 | +2.8 | +2.8 | +2.0 | +0.0 | −44.5* | −96.0* |
| moe_128｜串流 | Dhi | +47.8 | +47.6 | +47.6 | +47.6 | +47.8 | +47.8 | +47.1 | +47.6 | +38.9 | −39.2* |
| moe_128｜串流 | Phi | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | −77.9* | −99.7* |
| moe_128｜串流 | sw50 | +2.8 | +12.0 | +11.4 | +11.4 | +21.6 | +21.5 | +21.2 | +21.5 | −44.6* | −96.0* |
| moe_128｜串流 | sw200 | +2.8 | +18.9 | +18.6 | +18.6 | +21.6 | +21.6 | +21.3 | +21.5 | −44.5* | −95.7* |
| moe_128｜pmoe | eq | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | −49.2* | −49.2* |
| moe_128｜pmoe | Dhi | +1.1 | +1.1 | +1.1 | +1.1 | +1.1 | +1.1 | +1.1 | +0.0 | −10.6* | −10.6* |
| moe_128｜pmoe | Phi | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | −71.1* | −71.1* |
| moe_128｜pmoe | sw50 | +0.0 | −0.6* | −1.7* | −1.7* | +0.6 | +0.6 | +0.6 | +0.0 | −49.2* | −49.2* |
| moe_128｜pmoe | sw200 | +0.0 | +0.3 | −0.0 | −0.0 | +0.6 | +0.6 | +0.6 | +0.0 | −49.2* | −49.2* |

### 方法

- **曲線（`bwa_model.py`）**：每對（受害者 s8x4／v6_128／moe_128 × 施壓者 串流／pmoe）從受害者**自己那一臂**取 3 輪中位數：T_D＝受害者 on/alone、x＝施壓者臂內 GB/s（串流精確；pmoe 用 NCU 位元組，α＝1.554）、T_P＝施壓者進度（串流：x ÷ 不限單跑 GB/s；pmoe：pm92 單跑時間 ÷ pmK 臂內時間）。正方向（限施壓者）在 x 上分段線性，加錨點 (0, 1, 0)。**反方向（限 decode）沒有資料**：假設施壓者進度在「decode 不限（量到）」與「decode 速率 0 → 施壓者單跑」兩端之間線性【推論】。
- 份額 φ＝施壓者 GB/s ÷ 兩者合計；φ_free＝不限時的份額（串流約 0.70，即受害者約 0.30，同 BWA_PLAN §4）。φ < φ_free 限施壓者（可借用：上限是實際合計的份額，二分求解），φ > φ_free 限 decode。pmoe 的施壓者側只有 SM 數的離散檔。
- **世界與模型**：真值＝962527（串流與 pmoe 同一個 job），每窗口加觀測雜訊（各對的輪間散布，0.005～0.008）。控制器的模型＝962035 的串流曲線（跨 job、跨節點），pmoe 對用 962527 本身；模型錨定在觀察到的不限點，只預測相對變化（§3.3）。
- **σ**：雜訊底＋與最近量測點的距離項（0.08 × 距離／半個 x_free）；反方向整段 0.10 × 相對距離。κσ² 中的 σ 以 0.05 正規化（κ＝4 時，σ＝0.05 讓步長減到 1/5）。這個尺度是任意選的，所以 κ＝0 與 κ＝4 並列。
- **v2**：每窗口前饋 φ*＝argmax 模型 J（等價於邊際價值相等），φ ← φ＋γ·shrink·(φ*−φ)；再加 ±0.01 的擾動（extremum seeking，觀測的兩側差分當梯度，步長 0.02），擾動只在累計盈餘（觀測 J − 模型估的不限 J）> 0 時做（§4 的保守預算）；梯度只在 ± 這一對窗口之間 φ 沒動（< 0.25 × 擾動幅度）且權重相同時取，權重一變就清空。**v1**：上限階梯 3.2／2.4／1.8／1.4／1.1／0.8／0.5 TB/s 兩側都試，LCB＝ΔĴ − 2σ_J，取最大正值，否則不限；pmoe 側試所有 SM 檔。**Beaver 型**：bvmin＝施壓者壓到最低檔（串流 0.5 TB/s；pmoe 16 SM），bvstop＝φ 取格點最小（0.01，近乎停），全時重疊所以全時生效。**oracle**：用真值、無雜訊，在格點上選最佳固定 φ。
- 重現：`cd src/pd && python bwa_replay.py --seeds 3 > ../../results/yld/bwa_g0/replay.txt`（約 25 分鐘，純 Python）；`python bwa_model.py` 印出每對的曲線（`results/yld/bwa_g0/model.txt`）。

### 注意與偏離

- 這裡的 J 是「模型 J」，不是 goodput。Dhi 格的 +95% 是因為權重 5:1 時把施壓者幾乎壓到 0 在模型 J 裡很值錢，不代表 serving 收益。
- 曲線來自分區 harness；整卡 pd_prio_go 的曲線（G1）可能不同。第 1 點的 log 目標偏離 φ_free 依賴 1.8～3.3 TB/s 的線性內插，正是 G1 要補量的區段（c2400、c3000）。
- 反方向曲線是假設的；所有 Phi 格與 v2 往 φ > φ_free 的移動都是【推論】。
- 全時重疊：P2（時間上 work-conserving）與 Beaver 的「不重疊不限」在這裡都沒有被測到。
- 計畫沒有指定 γ、κ；γ＝0.3／1、κ＝0／4 都是我選的值，全部照實並列。v2t 不在計畫裡，用來定位問題，不是調參數讓它過關。
- 回放用 3 個 seed；輪間差異很小（多數格 seed 間 < 0.3 個百分點）。

### v2.1 重跑（2026-12-04 傍晚；已被下面的 v3 取代，保留紀錄）

- **設定**：線性 J、防餓死約束 Tᵢ ≥ 0.5·Tᵢ(φ_free)（模型預測值），γ＝1、κ＝0，擾動回饋增益 0.02。
  - 種子 3 個；只跑線性目標，所以是 6 對 × 5 種軌跡＝**30 格**，不是 60 格。
  - 指令：`bwa_replay.py --v21 --seeds 3`，輸出在 `results/yld/bwa_g0/replay_v21.txt`。
- 【已證】**v2.1 0/30 輸**（任一種子低於不限超過 0.5% 才算輸）。fb0、不設約束的 γ1、v1(ρ)、oracle 也都 0/30。bvmin、bvstop 各 24/30 輸。
- 【已證】**等權重格 6/6 全程不限**（不限窗口比例 1.00，Δφ 0.000），約束一次都沒生效。
- 【已證】約束（bind＝前饋目標因約束而改變的窗口比例）：
  - 除了等權重格與 moe｜pmoe 的 Phi 格，**其餘 23 格的 bind 都是 1.00**。只要決定要限，就一路限到約束邊界（被限方 T 的最小值是 0.48～0.50 倍互搶時）。所以 D 高格的收益（例如 s8x4｜stream +48.5%）是由 ρ 決定的。
  - moe｜pmoe 的 sw50／sw200 是 0.50。
  - 【推論】線性目標下的前饋解是角點解，約束就是實際的操作點。
- 不限（oracle 無約束）的 D 高格，s8x4｜stream 是 +95.0%，ρ＝0.5 拿到的是 +48.5%。

### v3：單參數控制器重跑（2026-12-04 晚；BWA_PLAN §4 v3；`bwa_replay.py --simple --seeds 3`，輸出 `replay_simple.txt`）

- **控制器**：
  - Tᵢ＝min(1, cᵢ/dᵢ)(1−βᵢBⱼ)。
  - 比值 rⱼ＝(wⱼ/dⱼ)/(wᵢβᵢ)，更新 cⱼ ← clip(cⱼ·rⱼ, floor, ∞)，g＝1。
  - floor＝j 不限時送出速率的 0.5 倍；另跑 0.25 倍看敏感度。
  - β_D 的先驗取 962035 的點，線上做過原點迴歸，只在 D 沒被限的窗口取樣。
  - β_P（D 的流量對 P 的傷害）在 G0 沒有量測，取假設的反方向線端點【推論】。G1 才有實測。
- **格數**：6 對 × 5 種軌跡 × 2 種計分（lin 主、log 參考）＝60 格。控制器一律用線性價值決策。

【已證】結果（中位數，相對不限）：

| | 線性計分輸的格數 | log 計分輸的格數 |
|--|--|--|
| v3（floor 0.5） | **0/30** | 8/30 |
| v3（floor 0.25） | 0/30 | 10/30 |
| v1 | 0/30 | 0/30 |
| bvmin（Beaver 型） | 24/30 | 26/30 |
| bvstop（Beaver 型） | 24/30 | 28/30 |

- **等權重格**：6 對全部 100% 窗口不限（兩種計分都是），Δφ 0.000。原因是每對的 β_D·d_P 都 < 1（0.22～0.83），β_P·d_D 也 < 1（0.19～0.60）。這裡用的是分區 harness 的數字，整卡共用時的數字見 G1。
- **線性計分的增益**：

  | 對 | D 高 | P 高 | 每 50 ms 切換 |
  |--|--|--|--|
  | s8x4｜stream | +48.5% | +7.5% | +22.7% |
  | v6｜stream | +35.8% | +6.7% | +18.5% |
  | moe｜stream | +42.1% | +2.3% | +17.6% |
  | s8x4｜pmoe | +2.5% | +16.2% | +9.2% |
  | moe｜pmoe | +1.9% | 0 | +0.9% |

  - 和 v2.1 幾乎相同。【推論】v2.1 的 ρ＝0.5 和 v3 的 floor 0.5 落在同一個角點。
  - **floor 0.25 在線性計分下每格都更高**，例如 s8x4｜stream D 高 +73.6%，s8x4｜pmoe D 高 +19.6%。
- **v3 是開關式的**：r 持續 < 1 時一步就到 floor，所以 D 高格的收益幾乎全由 floor 決定，而 floor 是我們選的參數。
- **v3 輸 v1 的地方**：s8x4｜pmoe D 高，v3 +2.5%、v1 +19.6%。
  - 【推論】v3 的 c_P floor 是對 P 的送出速率算，pmoe 只送約 1.8 TB/s，限到 floor 的位置不同。
  - v1 直接對真值表選候選。
- **log 計分下 v3 會輸 8 格**，例如 moe｜stream P 高 −5.5%、moe｜pmoe D 高 −3.3%。v3 用的是線性價值，這些格是線性與 log 判斷不同的地方，不是 bug。v1 在 log 格用 log 決策，所以 0 輸。
- **Beaver 型（bvmin／bvstop）**在等權重與 P 高格都輸（−10%～−78%），理由和第一輪相同：只看自己、不看對方的損失。
- **oracle 欄不是同口徑**：oracle 是「不設 floor 的最佳固定 φ」。在切換格，固定 φ 的最佳值就是不限（0%），v3 能贏它是因為 v3 會隨權重動。
- **沒驗到的**：
  - 權重是外生軌跡，w＝L/SLO 這條回饋迴路（連續性的來源）沒有被這個回放驗到。
  - 真值仍是分區 harness（962527）的曲線。

## BWA G1：整卡共用組態下的響應曲線、token bucket 開銷與重疊旗標（2026-12-04 登記；`jobs/yk11.job.sh`）——已放行（smoke 970627、970655；正式 970667）

> 狀態：程式與登記都已完成（kernel 在 nano4 登入節點試編譯通過，0 SU）。**因為 G0 閘門照計畫原文不過（上一節），依 BWA_PLAN §7「不過閘門就停下回報」，G1 的 job 暫不送**，等使用者決定 G0 的目標函數問題後再放行。G1 量的是曲線，不依賴控制器選哪個目標，任一選項都需要它（尤其 c2400／c3000 正好補 G0 第 1 點依賴的 1.8～3.3 TB/s 區段）。

**問題。** G0 的曲線來自 40／92 green context 分區 harness，不是要打敗的 baseline（pd_prio_go：不分 SM，decode 高優先權 stream、prefill 低優先權 stream，兩邊都可用全部 132 SM）。在整卡共用組態重量四件事：
- (a) 受害者（s8x4、v6_128、moe_128，高優先權 stream）對施壓者**實際送出**的 GB/s 的響應曲線，施壓者是 token bucket 串流（inf 與多個上限）及真實 pmoe；
- (b) **反方向**：限 decode 型 kernel 時，prefill 型 kernel 拿回多少；
- (c) token bucket 在「上限＝∞」時的開銷（要 ≤ 0.5%）；
- (d) 重疊旗標：每個 quantum 讀一個旗標，旗標＝0 時不限速；量「對方開始／結束 → 限速生效／解除」的反應延遲，以及旗標關閉時的開銷。

### 預先登記（送 job 前寫下，commit 時間為證）

- **程式（都是新檔；`yld_rl_k.cu`、`yld_rl.py`、`yld_pm.py` 不改）。** `src/pd/yld_bwa_k.cu`（從 `yld_rl_k.cu` 原樣複製 probe／stream_u／spin／clk／smids／rl，另加 `yk_rlf` 與 `yk_flag`）、`src/pd/yld_bwa.py`（driver，量具機制照抄 `yld_pm.py`）、`src/pd/yld_bwa_an.py`（分析）。job script `jobs/yk11.job.sh`（`-J yk11`，cpus 2，`--no-requeue`，exclude 與健康檢查照 yk10）。nano4 上全部放在 `/work/$USER/vp/bwa/`（700），`x3_v6.cu`／`x3_v6py.py`／`health2.py` 是凍結副本（md5 570329…／4fbf5b…／833259…，與 repo 及 962527 相同）；共用目錄只讀 `vp_gc.so`、`x3/node_health.csv`、top-k dump。
- **組態。**
  - 整卡：`S_DEC＝torch.cuda.Stream(priority=-1)`、`S_PRE＝priority 0`（同 `yld_bench.py`／`yld_slice.py`），不建 green context。
  - **固定 grid**：decode 型串流 kernel 320 blocks（＝分區 harness 的 40 SM × 8），prefill 型 736 blocks（＝92 × 8）。320＋736＝1,056＝132 × 8 個常駐槽位，所以兩個串流 kernel 不會因為 grid 大小互相排隊等 SM 槽位；量到的是頻寬，不是佔用。pmoe、v6、moe 用它們自己的 grid（照實記錄，可能有佔用效應）。spin（40 blocks × 128 threads，純 FMA）當佔用與時脈的對照。
  - **同 job 分區參照**：green context decode＝組 0–4、prefill＝組 5–15，同樣的 kernel：s8x4 單跑、｜rinf、｜rc1800。用來在同一個 job 內單一因素比較「整卡 vs 分區」。
- **(a) 臂。** 受害者 {spin, clk, s8x4, v6_128, moe_128}（S_DEC）× 負載 {inf, c3000, c2400, c1800, c1100, c0500（`yk_rl` 736 blocks，上限單跑校正一次，同 yk9）, pmoe（Triton fused_moe fp8 M＝2048，同 911704／962527）}（S_PRE）；受害者單跑；負載單跑。c3000、c2400 是新加的，補 1.8 TB/s 與不限之間（G0 第 1 點的梯度就在這段）。
- **重疊旗標的閘控臂（(d) 的 work-conserving 部分）。** g1800、g0500：`yk_rlf`，只在受害者 stream 寫入旗標＝1（緊接在受害者 graph 前）到旗標＝0（緊接在後）之間限速。受害者 {s8x4, clk}；也跑負載單跑（旗標從不設 → 應等於不限）。
- **(b) 反方向臂。** prefill 型受害者 {pmoe, pstr（`yk_rl` inf、736 blocks）, clk}（S_PRE）× decode 型負載 {dinf, d1800, d1100, d0800, d0500}（`yk_rl` 320 blocks、S_DEC 高優先權，上限在 S_DEC 單跑校正）。**上限只在 decode 型速率低於它的不限速率時才綁**：某個 d 上限下 decode 型臂內速率 ≥ 0.97 × dinf 臂內速率，標「不綁」，只報不解讀。
- **(c) 開銷。** S_PRE 單跑，每輪 40 回合，每回合隨機順序跑 {plain（`yk_rl` 無限速碼）、c99k（`yk_rl` 上限 99,000）、f0（`yk_rlf` 旗標 0）、f1（`yk_rlf` 旗標 1、上限 99,000）} 各一個 30 次呼叫的 graph；每回合內與 plain 配對算比值。o＝配對比值 −1 的中位數，95% CI 半寬＝1.96 × 1.4826 × MAD／√n（n＝120，3 輪合併）。
- **(d) 反應延遲。** `yk_rlf` 在 S_PRE 連續跑（上限 c1800 與 c0500 的名目值），S_DEC 發 120 對 set／clear（`yk_flag`，間隔約 150 µs）。每 64 個 warp 抽 1 個（92 個）記第一次看到旗標改變的 %globaltimer；延遲＝觀察時間 − 寫入時間（setter 寫旗標前記的 %globaltimer）。`yk_rlf` 睡眠切成 ≤ min(q/4, 20 µs) 的小段、每段醒來重讀旗標；0→1 與啟動時都加每個 warp 的錯開量（同 `yk_rl` 的雜湊），所以閘控版和 c 臂一樣平滑。setter 是 1 個 CTA 的 kernel（需要一個 SM 槽位；736 blocks 之外還有 320 個空槽）。
- **量測。** 每臂：受害者 on/alone（raw 與 ÷spin 並列；prefill 型受害者是時間比）、負載臂內 GB/s（串流精確位元組；pmoe 用 962527 量的 NCU 位元組 α＝1.554，跨 job 常數）、合計、burst 內 clk、nvidia-smi 0x4 與最低 MHz。40 ms ON／60 ms OFF、%globaltimer 探針判 on／off、3 輪、每輪順序隨機、負載臂 1.0 s、單跑臂 0.6 s，wall 預算 420 s（同 yk9／yk10）。
- **閘門（程式內，任何負載臂之前）。** 同 job 分區參照的 s8x4 單跑與 4,044 GB/s 差 > 15% → exit 5。整卡的 s8x4 單跑只報不判（組態不同）。
- **判準（寫死）。**
  - **A（主問題：整卡 η 與分區 harness 不同嗎？）** 以 s8x4、inf→c1800 判，每輪各算：d_y＝y_整卡(c1800) − y_分區(rc1800)（y＝on/alone raw），d_η＝η_整卡 − η_分區（η＝受害者多拿的 GB/s ÷ 施壓者臂內少掉的 GB/s）。
    - **不同**：|中位數 d_y| > 0.05 且三輪同號，或 |中位數 d_η| > 0.10 且三輪同號。
    - **相同**：|d_y| ≤ 0.03 且 |d_η| ≤ 0.05。
    - 其餘 **無判定**。v6／moe、其他上限、pmoe 同公式只報。
  - **B（反方向）**：只報 prefill 型受害者的進度比對 decode 型臂內 GB/s，以及相鄰檔的反向交換率；並和 G0 假設的反方向曲線（兩端點線性）比較，|差| ≤ 0.05 記「與假設一致」，否則「不一致」（只報）。
  - **C（∞ 開銷）**：對 c99k、f0、f1 各判：CI 半寬 > 0.25% → **無法分辨**；中位數＋半寬 ≤ 0.5% → **過**；中位數 − 半寬 > 0.5% → **不過**；其餘 **邊界**。
  - **D（旗標反應）**：set 與 clear 各自、c1800 與 c0500 各自，三輪 p99 的中位數 < 該上限的 q（c1800 約 6.7 µs、c0500 約 24 µs，依校正後名目值）→ **過**。另報 p50、max、負值數（應為 0）與覆蓋率（每個事件有多少抽樣 warp 看到）。
  - 另報（不判）：閘控臂 g1800 的受害者 on/alone 與 c1800 的差、施壓者臂內 GB/s 落在 c1800 與 inf 之間的哪裡（work-conserving 的直接證據）；log 目標檢查 ln y＋ln(x/x_alone) 在 c3000／c2400 相對 inf 的符號。
- **出乎預期就停下回報，不加臂。** 閘門不過；0x88 節點（開頭就退出並 exclude）；c 上限校正後的單跑偏離目標 > 15%；任何開銷 > 5%；clk 比單跑低 > 5% 或出現 0x4（照實標記，算完再回報）；旗標延遲出現負值（時鐘或量法錯）。
- **smoke。** 先送 `BW_SMOKE=1`（`--time=00:06:00`，每臂 0.2 s、1 輪、5 回合、40 個事件、閘門只記錄），只驗管線，數字不引用。量具若要修，寫在本登記下方、送正式 job 前 commit。
- **SU 預估。** billing 2：smoke 約 3 分（約 0.5 SU，上限 6 分＝1.0 SU），正式約 7～8 分（約 1.3 SU，上限 11 分＝1.83 SU）。最壞合計 2.83 SU ≤ 預算 3 SU。
- **範圍（先寫下）。** 這仍是 microbench：受害者是單一 kernel 類別，不是 decode 一整步；pmoe 的位元組用跨 job 的 α。整卡下受害者與施壓者的 SM 分布由硬體排程決定，不受控（照實記錄 grid）。

**登記補記（2026-12-04，job 送出前；driver 未改）。** 閘控臂的受害者是背靠背取樣（每次只隔 `_sleep` 約 20 µs），旗標在臂內約 95% 的時間是 1，所以 g1800 **依構造會接近 c1800**，不是「落在 c1800 與 inf 之間」。work-conserving 的證據改看兩處：(1) g1800／g0500 的負載單跑臂（旗標從不設）應等於 inf；(2) g1800 的受害者 on/alone 與 c1800 的差（應 ≤ 輪間散布），表示閘控版在重疊時和常時限速一樣有效。原登記中「施壓者臂內 GB/s 落在 c1800 與 inf 之間」那句作廢（只報，不判）。另：driver 只做過語法檢查與 kernel 試編譯，smoke 是它第一次執行。

**smoke 紀錄 1（job 970627，hgpn058，2026-12-04 22:40–22:42；數字不引用）與量具修正（正式 job 前補記）。**
- 管線全通：閘門過（分區 s8x4 單跑 4,029 GB/s，−0.4%），87 臂、0 臂失敗，(c)、(d) 都有產出；串流上限校正偏離 < 1%。
- **量具問題：旗標版 token bucket 的開銷遠超 5%。** f0（旗標 0）比 plain 慢 +10.9%、f1（旗標 1、上限 99,000）+53.9%，c99k 只有 +0.3%（n＝5 回合，只當診斷）。【推論，機制】第一版讓 5,888 個 warp 每 2 KB 都對**同一個 4 byte 位址**做 volatile 讀（f1 還多讀一個 q），約每秒 20 億次讀集中在一條 L2 line 上（同位址熱點）；c99k 沒有這個讀，所以沒有開銷。【推論，待 smoke 2 驗】若修正版開銷降到 5% 以下，就表示重疊旗標不能做成單一位址。複製只把讀分散到 64 條 line，讀的次數不變（仍約每秒 20 億次）；若成本來自 L2 請求本身，f0 會仍在 +11% 附近。
- **修正（`yld_bwa_k.cu`，其餘不改）**：控制字改成一個 32 位元值 v＝q（ns，0＝不限），複製 64 份、彼此相隔 128 byte；warp w 讀第 w mod 64 份；setter（1 個 warp）寫全部 64 份並記寫入時間與序號。第一次觀察時間改在**偵測到改變之後**才讀計時器（smoke 1 有 44～54 筆負延遲，是先讀計時器、後讀旗標造成的）。driver 隨之改成以 v 傳 q（`set_q` 變成空函式）。(c) 的 f0／f1 定義不變（f1＝v 是 99,000 對應的 q）。
- 因為 kernel 改了，先再送一次 smoke 驗管線，再送正式。
- **smoke 2 規則（寫死）**：`--time=00:04:00`（smoke 1 實際 1:38；最壞 SU 合計 0.27＋0.67＋1.83＝2.77 ≤ 3）。若 smoke 2 的 f0 或 f1 仍 > 5%，**停下回報兩版 kernel 的數字，不寫第三版**，也不送正式。其他停止條件照原登記。
- **診斷行（登記補記 3，只加輸出）**：smoke 1 的 v6_128、moe_128 在最小 B（c0500，約 500 GB/s）時 on/alone 仍只有 0.70／0.69，而 s8x4 是 0.89；與 B 無關的損失不是頻寬效應。【推論】v6／moe 的 grid 由引擎決定、大於整卡上可用的 320 個空 slot，load 的 736 個 block 在 `__nanosleep` 時仍佔著 slot，所以「單跑」用 132 SM、「同跑」被擠。分析多印：每個受害者 c0500 的 on/alone、以及每個 rep 各自擬合的 β·d_P（最小～最大），因為中位數 0.95 離 1 太近，不能只看中位數下判斷。線性判準不變（殘差 > 0.05 照報「不成立」，不做多段擬合）。

**登記補記 2（使用者／協調者 2026-12-04 要求，正式 job 前；只加分析、不加臂）：單參數模型檢查。**
- 模型 Tᵢ＝min(1, cᵢ/dᵢ)·(1 − βᵢ·Bⱼ)。分析多報（`yld_bwa_an.py` 最後一段）：
  - 正方向：每個受害者用串流六點（inf、c3000、c2400、c1800、c1100、c0500）做 (1−T) 對 B（施壓者臂內 GB/s）過原點最小平方，報 β、最大殘差、β·d_P（d_P＝inf 單跑 GB/s）。pmoe 只有一點，報單點 β。
  - 反方向：pmoe、pstr 對 decode 型負載五點（dinf、d1800、d1100、d0800、d0500）同法，報 β、最大殘差、β·d_D（d_D＝dinf 單跑）。
  - 同 job 分區參照：s8x4 用 rinf、rc1800 兩點。
- **判準（寫死）**：最大殘差 ≤ 0.05 記「線性成立」，否則「線性不成立」照實報，不換成多段擬合；β·d < 1 記「等價值時永遠不限（結構性下限成立）」，≥ 1 照實報。

**結論（正式 job 970667，25a-hgpn034，2026-12-04 22:50–22:56，3 reps；閘門過：分區 s8x4 單跑 4,045 GB/s，+0.0%；health2 1.397 ms 對參照 1.394 ms）**

- **smoke 2（970655，hgpn052）**：換成複製控制字之後，f0 +4.79%、f1 +4.91%，都低於 5% 的停止線，依補記 3 送正式。
  - 【已證】開銷從 +10.9%／+53.9% 降到約 +4.8%，同位址熱點是大部分原因。
  - 剩下約 4% 來自每 2 KB 一次的讀本身，無法消除（見 C）。

**A. 整卡共用和分區 harness 的差（s8x4，inf→c1800）——無判定。**
- 【已證】d_y(c1800)＝−0.006（≤ 0.03，符合「相同」）。d_η＝+0.083（> 0.05 但 < 0.10）。依寫死的判準，兩者都不落在「不同」也不落在「相同」，所以是無判定。3 個 rep 完全一致。
  - 分區：η 0.82，inf 0.342，c1800 0.628。
  - 整卡：η 0.90，inf 0.315，c1800 0.622。
- 【已證】整卡下單跑 s8x4 是 4,282 GB/s，分區（40 SM）是 4,045。
- 整卡相鄰上限的交換率：s8x4 是 0.81～0.97。v6、moe 不單調（−0.05～+5.55），見下面的單參數檢查。

**B. 反方向（decode 型負載在高優先權 S_DEC，prefill 型受害者在 S_PRE），只報告。**

| 受害者 | dinf | d1800 | d1100 | d0800 | d0500 |
|--|--|--|--|--|--|
| pmoe | 0.534 | 0.610 | 0.704 | 0.766 | 0.825 |
| pstr | 0.686 | 0.719 | 0.768 | 0.827 | 0.894 |

- dinf 時 decode 型負載的臂內速率：對 pmoe 是 1,847 GB/s，對 pstr 是 1,503 GB/s；單跑是 4,439。所以 decode 雖然是高優先權，在重疊時也只拿到 0.34～0.42 倍，上限在 dinf 以外的每一格都有作用（binds）。
- 【推論】高優先權 stream 不等於拿到頻寬：priority 只決定 block 排程，不決定 DRAM 的仲裁。
- 和 G0 假設的反方向線比：G0 的 β_P（由假設線端點推出）是 0.99～1.61e-4，實測 β 是 2.13～2.73e-4，也就是**反方向實際上傷得更重**，是 G0 假設的 1.3～2.8 倍。G0 v3 回放的 β_P 因此偏低。

**C. token bucket 在 ∞ 的開銷（n＝120 回合）。**

| 版本 | 開銷 | 判定 |
|--|--|--|
| c99k（不帶旗標） | +0.244%（CI 半寬 0.011%） | **過** |
| f0（旗標版，旗標 0） | +3.99%（±0.07%） | **不過** |
| f1（旗標版，旗標設、上限 99,000） | +4.34%（±0.07%） | **不過** |

- 兩版旗標版都 < 5%，沒有觸發停止條件。
- 【推論】每 2 KB 一次的 volatile 讀即使分散到 64 條 line 仍要約 4%。要過 0.5%，得把讀的頻率降一個數量級以上，例如每 32 KB 讀一次，或只由每個 block 的一個 warp 讀，再透過 shared memory 廣播。這會拉長反應延遲，要和 D 一起權衡。

**D. 旗標反應延遲：過。** 數字是「寫入→取樣 warp 第一次看到」，每組約 3 萬個觀察。

| 上限 | q | 設 p50 | 設 p99 | 清 p50 | 清 p99 | p99 < q |
|--|--|--|--|--|--|--|
| c1800 | 6.6 µs | 3.2 µs | 5.7 µs | 1.1 µs | 2.5 µs | 是 |
| c0500 | 24 µs | 3.1 µs | 5.6 µs | 3.8 µs | 8.5 µs | 是 |

- 每個 rep 240 個事件，92 個取樣 warp 全部都看到。
- **有 2 筆負延遲**（每組 30,502 與 27,840 筆中各 2 筆，都在「設」）。這碰到登記的停止條件「負延遲」，但 job 已經結束。【推論】globaltimer 在不同 SM 之間的解析度或偏移，約 1 µs 級；2/30,000 不影響 p99。照實記錄，沒有因此重跑。

**單參數模型檢查（登記補記 2；1−T＝β·B 過原點；殘差 > 0.05 記「線性不成立」，不做多段擬合）**

| 方向 | 受害者｜施壓者 | β（每 GB/s） | 最大殘差 | 判定 | β·d |
|--|--|--|--|--|--|
| 正 | s8x4｜stream | 2.12e-4 | 0.006 | 成立 | **0.95**（每 rep 0.95～0.96） |
| 正 | v6_128｜stream | 2.34e-4 | 0.134 | **不成立** | 1.05（擬合不成立，只供參考） |
| 正 | moe_128｜stream | 2.48e-4 | 0.194 | **不成立** | 1.11（同上） |
| 正 | s8x4｜pmoe（單點，NCU 位元組） | 4.42e-4 | — | — | **1.01** |
| 正 | v6｜pmoe（單點） | 1.91e-4 | — | — | 0.44 |
| 正 | moe｜pmoe（單點） | 3.79e-4 | — | — | 0.87 |
| 反 | pmoe｜decode 串流 | 2.73e-4 | 0.038 | 成立 | **1.21** |
| 反 | pstr｜decode 串流 | 2.13e-4 | 0.006 | 成立 | 0.94 |
| 參照 | 同 job 分區 s8x4（兩點） | 2.05e-4 | 0.003 | — | 0.83 |

- 【已證】**v6、moe 在整卡下線性不成立**。在最小的 B（c0500，約 490 GB/s）時，on/alone 只有 0.751 和 0.684；s8x4 同一點是 0.891。也就是說，有一塊約 0.25～0.32 的損失和 B 無關。
  - 【推論，未驗】v6、moe 的 grid 由引擎決定，大於整卡上空著的 320 個 slot。load 的 736 個 block 在 `__nanosleep` 時仍佔著 slot，所以受害者單跑時能用 132 個 SM，同跑時被擠到較少的 SM。這是 SM 佔用，不是頻寬，token bucket 限不掉這部分。
- 【已證】**整卡下 β·d 不再全部 < 1**：s8x4｜pmoe 是 1.01（單點），反方向 pmoe 是 1.21；s8x4｜stream 是 0.95，比分區的 0.83 更靠近 1。
  - 【推論】在整卡組態下，「等價值時永遠不限」的結構性下限不再對每一對都成立。對 pmoe 這一對，v3 等權重時會開始限。這要不要算違反 P3，取決於 G2 實機的主指標。
  - 分區 harness 證據（962527）的 βd 是 0.33～0.82，整卡下的數字整體往上移。

**閘門式限制器（g1800／g0500）：出乎預期，未解。**
- 【已證】登記時預期 g1800 ≈ c1800（受害者背靠背跑，旗標設的時間約 95%）。實測不是這樣：

  | 上限 | g 版受害者 on/alone | g 版負載臂內 | c 版受害者 on/alone | c 版負載臂內 |
  |--|--|--|--|--|
  | 1800 | 0.367 | 1,730 GB/s | 0.622 | 1,796 GB/s |
  | 500 | 0.447 | 545 GB/s | 0.891 | 500 GB/s |

  - 負載的平均速率確實被限住了，但受害者受到的傷害接近不限時（inf 0.315）。
  - smoke 2 一樣（0.366）。smoke 1（舊 kernel）是 0.618。
- 【已證】每次呼叫多出的時間（中位數，3 個 rep 一致）：
  - c1800 是 100.9 µs，g1800 是 170.7 µs；c0500 是 70.3 µs，g0500 是 141 µs。受害者單跑 62.7 µs。
  - 也就是 1/0.367 − 1/0.622 ＝ 1.12，1/0.447 − 1/0.891 ＝ 1.11（smoke 2：1.09、1.10）。
  - **閘門版每次呼叫固定多 ≈70 µs（≈1.1 倍單跑），和上限無關**。
- 【推論，未驗】「旗標錯位、限速只發生在受害者不在跑的時段」不能解釋和上限無關的固定差，負載的臂內速率也已經接近上限，所以撤回這個推論。輪詢頻率差別也不像：兩個上限的清除延遲顯示喚醒節奏差約 3 倍，額外時間卻相同。機制未知。
- 依「出乎預期就停」，**沒有再送 job 診斷**。
  - 下一步（0 SU）：讀 `k_rlf` 與 driver 的旗標時序。
  - 下一步（約 0.3 SU）：每個樣本記錄 µs，看分布是否單峰；再在受害者 graph 期間取樣負載 warp 的旗標值。
  - 目前的 per-sample 檔只存中位數，看不到分布。
- C 的補充：f1 用上限 99,000，從來不會進入睡眠，所以 +4.3% **沒有涵蓋「真的在限速」那條路徑**的開銷。

**事後計算（沒有登記）：等權重下直接比 J＝T_受害者＋T_負載**
- T_負載＝負載臂內 GB/s ÷ 負載單跑（inf 或 dinf），每個 rep 各算一次。腳本是 `src/pd/yld_bwa_eqsum.py`。
- 表中是 3 rep 的中位數［最小～最大］，括號內是相對不限：

| 對 | 不限 | 最好的有上限臂 | 其他 |
|--|--|--|--|
| s8x4｜stream | 1.039 | c3000 1.027（−1.1%） | 單調下降到 c0500 −3.5% |
| v6｜stream | 0.977 | **c3000 1.035（+5.9%，每 rep 1.034～1.037）** | c2400 +4.1%、c1800 +0.5%、c0500 −11.9% |
| moe｜stream | 0.966 | **c3000 1.028（+6.4%，1.027～1.031）** | c2400 +0.2%、c0500 −17.8% |
| 反方向 pmoe｜decode | 0.950 | d1100 0.952（+0.1%，持平） | d1800 −4.3% |
| 反方向 pstr｜decode | 1.024 | d1800 1.013（−1.1%） | 單調下降 |

- 【已證，事後】**整卡下 v6、moe 這兩對，在等價值時溫和的上限（c3000）比互搶好 +5.9%／+6.4%，3 個 rep 都是**。這不靠任何模型，直接違反 P3「等價值時互搶是平衡點」。
  - 分區 harness 沒有這個現象。
  - 【推論】這和上面「與 B 無關的損失」是同一件事：上限讓負載 block 更常睡，受害者拿回 SM。
- 【已證，事後】反方向 pmoe 的 β·d＝1.21 說「該限」，但 J 沒有變好（最好只有 +0.1%）。
  - 從 dinf 到 d0500 的邊際斜率算出的 β·d 約 0.96，過原點擬合高估了。
  - 【推論】單參數規則在這一對會限，但限了沒有收益。
- 【已證】模型裡被限方的 min(1, c/d) 項在整卡下也不成立：
  - 負載在 c3000 對 v6、moe 實際只送 1,569／1,950 GB/s，c2400 對 v6 只送 1,489。
  - 反方向 d1800 只送 1,309（pmoe）、1,303（pstr）。
  - 也就是說，上限沒有綁住時，被限方的速率仍被對方壓低，不是 min(1, c/d)＝1。

**時脈／功耗旗標**
- 【已證】0x4（SW power cap）幾乎在每個負載的臂都出現過，health2 結束時也是 0x4。
- 受害者的時脈在臂內是 1,976～1,980 MHz，沒有 > 5% 的下降。pmoe 臂是 1,779 MHz，smi 最低到 1,395，是 pmoe 本身的功耗。
- 依登記標記：這一輪的整卡數字是在 0x4 出現過的條件下量的。

**SU（sacct billing × h × 5）**：970627 0:01:38 → 0.27；970655 0:01:44 → 0.29；970667 0:05:31 → 0.92；**合計 1.48 SU**（預算 3）。

**方法**
- `src/pd/yld_bwa.py`、`yld_bwa_k.cu`、`yld_bwa_an.py`、`jobs/yk11.job.sh`。投遞時 md5 和 repo 相同（f4056d6b…／882c4d9b…／63035720…／b94e4f41…）。
- 結果在 `results/yld/yk11s_970627/`、`yk11s_970655/`、`yk11_970667/`，不含 .so。

**注意與偏離**
- 旗標 kernel 在 smoke 1 之後改版（補記 1），判準不變。
- 分析多了補記 2、3 兩段，都在正式 job 之前登記並 commit（a35021c、01c6bba）。
- 負延遲 2 筆照實記錄，沒有因此重跑。
- 閘門式限制器出乎預期，停下回報，沒有診斷。

**補充：c3000 等價值收益的機制（2026-12-04 夜，0 SU，只用 970667 的資料；`src/pd/yld_bwa2_an.py` 對 970667 的輸出同上）**

【已證】施壓者在 inf 臂裡**不是**只送 1,569。v6、moe 兩對的數字如下：

| 對 | inf：受害者 T_v | inf：施壓者臂內 | c3000：受害者 T_v | c3000：施壓者臂內 | 受害者多拿 | 施壓者少送 | 交換率 |
|--|--|--|--|--|--|--|--|
| v6 | 0.356 | 2,798 GB/s | 0.686 | 1,569 GB/s | +1,323 GB/s | −1,229 GB/s | 1.08 |
| moe | 0.339 | 2,823 GB/s | 0.595 | 1,950 GB/s | +855 GB/s | −873 GB/s | 0.98 |

- 所以**收益確實來自施壓者的平均流量變少**，而且是以約 1:1 的 GB/s 換給受害者。s8x4 同一步只換到 0.81。
- 以單跑速率正規化之後，受害者的分母小：v6 單跑 4,008、moe 3,338，施壓者單跑 4,500。所以 1:1 的 GB/s 交換在 T 的加總上是淨正：
  - v6：+0.330 − 0.273 ＝ **+0.057**
  - moe：+0.256 − 0.194 ＝ **+0.062**
  - 這就是 +5.8%／+6.6%。
- 【已證】上限 3000 本身並沒有綁住：inf 時施壓者只送 2,798／2,823，低於 3000。但加了 token bucket 之後，施壓者實際只送出 1,569／1,950，**遠低於名目上限**。對 s8x4 受害者時，c3000 的施壓者送 2,903，接近上限。也就是說，同一個 c3000，**對 v6／moe 的實際效果比名目強得多**。
- **(c) 時脈：排除。**【已證】v6、moe、s8x4 在 inf 與 c3000 臂的 nvidia-smi 時脈中位數都是 1,980 MHz，這些臂中位數沒有出現 0x4（100 ms 取樣）。
- **(a)／(b)：用現有資料分不開。**
  - 【已證】純計算的 spin 受害者在 inf 是 0.772，c3000 是 0.938，c0500 是 0.990。施壓者的 warp 在同一個 SM 上和受害者搶 issue／LSU，token bucket 讓它們睡著，就把這部分還給受害者。這是 SM 端的效應，不只是 DRAM。
  - 【推論】有兩種候選：
    - (a′) token bucket 讓施壓者同時在途的請求數變少，DRAM 佇列的份額跟著變小。
    - (b′) 睡著的 warp 讓出 issue slot／LSU 給受害者。睡著的 warp 仍佔著 SM slot（block 沒離開），所以不是 slot 數本身。
  - 【推論】v6、moe 比 s8x4 受益多，可能是因為它們的 grid 大、和施壓者在同一批 SM 上重疊多（呼應 c0500 時和 B 無關的 0.25～0.32 損失），而且它們的在途請求數比純串流的 s8x4 低。
  - 要分開需要對照臂：同平均速率的平滑（token bucket）對突發（整個 kernel 跑完再空等，block 會離開 SM）；同上限但 CTA 減半。這些放進 G1b 登記。

## BWA G1b：整卡等價值最佳上限、機制對照、原點開銷修正（2026-12-04 夜登記；`jobs/yk12.job.sh`，`src/pd/yld_bwa2.py`，分析 `src/pd/yld_bwa2_an.py`）

**動機**：使用者更正方向。「不比互搶差」只是下限約束，目標是把上限盡量拉高。970667 顯示整卡等價值時 c3000 比互搶好 +5.8%／+6.6%（v6／moe），v3 的 βd 規則看不到這個收益。

**預先登記（commit 後才送；單卡；一次一個 job；本輪預算 ≤ 3 SU）**

- **組態**：同 970667，整卡共用。受害者在 S_DEC（高優先權），施壓者在 S_PRE；40／60 ms 的負載突發；3 個 rep；閘門是分區 s8x4 單跑，和 4,044 差 15% 以內。
- **受害者**：s8x4、v6_128、moe_128，另有 spin（純計算，只跑部分臂）。
- **施壓者**：
  - 串流 token bucket（736 block）：inf、c4000、c3500、c3000、c2500、c2000、c1500。上限都是單跑校正後的名目值。
  - 突發對照 z3000、z2000：不限速的串流 kernel，加上 `_sleep` 空等，單跑平均速率校正到 3000／2000。空等時 block 會離開 SM。
  - CTA 減半對照 hinf、h3000：368 block 的串流 kernel，不限速／限 3000。
  - pmoe 家族：pmoe 本身沒有 token bucket，用 kernel 之間的空等把平均速率降到單跑的 85／70／55／40%（pm85～pm40）。這是突發型的上限。
  - 閘門版（只配 s8x4）：g1800（k_rlf，同 970667）、gb1800（新 k_rlb）。
- **主指標**：等價值 J＝T_受害者＋T_施壓者。
  - T_受害者＝同一個 rep 的單跑時間 ÷ 同跑時間。
  - T_施壓者＝臂內 GB/s ÷ 同家族不限速版本的單跑 GB/s（串流家族用 inf，pmoe 家族用 pmoe；pmoe 用 NCU 位元組，α 1.554）。
  - 收益＝J ÷ 同一個 rep 互搶（inf 或 pmoe）的 J − 1。

**判準（寫死）**
1. **收益**：最佳上限的收益在 3 個 rep 都 > +1%，記「有收益」；否則記「無可分辨收益」。
2. **單峰**：依上限排序的收益中位數曲線上，比兩側鄰點都高 0.5% 以上的點最多一個，記「單峰」；否則記「非單峰」。
3. **機制**：差值以 J 計，3 個 rep 同號且 |中位數| > 0.02 記「有作用」，|中位數| ≤ 0.01 記「無作用」，其餘記「無判定」。
   - (a) 平滑對突發：J(c3000)−J(z3000)、J(c2000)−J(z2000)。
     - 注意：突發臂的空等也會讓 block 離開 SM，所以它同時改變 (a) 與 (b)。
   - (b) CTA 數：J(hinf)−J(inf)、J(h3000)−J(c3000)。
   - (c) 時脈：inf 與 c3000 的 smi 時脈中位數相差 > 2%，記「時脈有作用」。
   - spin 受害者只報告，代表 SM issue 端的爭用。
4. **原點開銷（P1）**：
   - 變體：
     - k_rlb poll 8，旗標 0（b8）是主要候選。
     - b1：每次迭代都讀。
     - b8on：旗標設、上限 99,000，只是診斷，從不睡。
     - 對照組：plain、c99k、f0（舊版 k_rlf）。
   - 判準和 G1 C 相同：中位數 + CI 半寬 ≤ 0.5% 記「過」；中位數 − 半寬 > 0.5% 記「不過」；半寬 > 0.25% 記「無法分辨」。
   - 另報 k_rlb poll 8 在 c1800 的反應延遲 p99，和 q（約 6.6 µs）比；這只報告，不設判準。
5. **閘門版 anomaly（只報告）**：s8x4 在 g1800、gb1800 的 on/alone 對 c1800。

**停止條件**：沿用 G1，包括閘門失敗、0x88、校正偏離 > 15%、任何開銷 > 5%、時脈降 > 5% 或出現 0x4（標記）、負延遲（標記）。smoke 先跑：`BW_SMOKE=1`，`--time 00:05:00`。

**SU 估計**：smoke 約 0.3（上限 0.83）；正式約 1（`--time 00:12:00`，上限 2.0）。最壞合計 2.83 ≤ 3。

**G1b smoke（970806，hgpn037，23:22–23:24；1 rep，數字不引用）與正式前的補記**
- 管線全通：閘門過（4,026，−0.4%），82 個臂，0 個失敗。
- **c4000 校正偏離 22%**：單步校正給出單跑 3,116 GB/s，但 graph 內實測是 4,288。上限接近 bucket 的天花板時，單步公式不穩。如果原樣送正式，會碰到「校正 > 15%」的停止條件。
  - 修正：`calib` 改成阻尼不動點迭代，最多 8 步，直到偏離 ≤ 2%。分析在任一臂偏離 > 15% 時印出停止條件。
- **k_rlb 的原點開銷沒有降到 0.5%**：b1 +3.3%、b8 +1.5%、b8on +1.8%。f0（舊版）+4.9%，c99k +0.31%。
  - 【推論】開銷跟著讀的次數走，不是因為讀擋在關鍵路徑上；b8 剩下的約 1.5% 機制不明。
  - 正式 job 加一個 b64 變體（每 64 次迭代讀一次）。
  - **P1 的主方案改成「launch 時選版本」**：不重疊、或控制器在 ∞ 時，launch 不帶限流碼的 plain kernel，開銷為 0；要限時才 launch `yk_rl(cap)`，在大上限時的開銷就是 c99k，G1 量到 +0.24%，判定過。代價是新上限要等下一個 kernel 才生效，約一個 kernel 的時間（串流約 240 µs）。旗標版留作 kernel 內部即時切換的選項，報開銷但不當 P1 判準。
- **閘門版 anomaly 只出現在 k_rlf**：s8x4 在 gb1800（k_rlb）的 on/alone 是 0.630，接近 970667 的 c1800 0.622；g1800（k_rlf）是 0.362。正式 job 加一個 s8x4｜c1800 的同 job 對照。
- k_rlb poll 8 的「設」延遲 p99 約 19 µs，大於 q 6.6 µs；這是每 8 次迭代才讀一次的代價，只報告。
- 正式 job：`--time 00:12:00`，其餘照登記。

**G1b 結論（正式 job 970823，25a-hgpn023，2026-12-04 23:26–23:31，3 個 rep）**
- 閘門過：分區 s8x4 4,042 GB/s，−0.1%。health2 1.394 ms，參照 1.394 ms。
- 上限校正全部在 2% 以內，例如 c4000 → 單跑 4,056。246 個臂，0 個失敗。
- 0x4 在多數臂出現過。smi 時脈中位數在串流臂都是 1,980 MHz，pmoe 臂是 1,890～1,965 MHz，已標記。

**1. 等價值收益與最佳上限（J＝T_v＋T_load，相對互搶；中位數［3 個 rep 的最小～最大］）**

| 受害者｜施壓者 | 最佳 | 收益 | 判定 | 曲線形狀 |
|--|--|--|--|--|
| s8x4｜串流 | inf | 0 | 無可分辨收益 | 單峰：互搶最好，c4000 −0.4% 到 c1500 −2.2% 單調下降 |
| v6｜串流 | **c3000** | **+5.6%［+5.5, +5.6］** | **有收益** | 單峰：c4000 +2.8、c3500 +3.9、c3000 +5.6、c2500 +4.3、c2000 +0.3、c1500 +0.3 |
| moe｜串流 | **c3000／c3500** | **+6.5%／+6.4%** | **有收益** | **非單峰**：c4000 −0.9、c3500 +6.4、c3000 +6.5、c2500 −6.1、c2000 −3.7、c1500 −10.7 |
| s8x4｜pmoe（突發型上限） | pm40 | +1.2%［+0.7, +1.3］ | 無可分辨收益 | |
| v6｜pmoe | pmoe | 0 | 無可分辨收益 | 單調下降，pm40 −2.6% |
| moe｜pmoe | pm70 | +2.8%［+2.0, +2.9］ | 有收益 | 非單峰：pm85 −1.9、pm70 +2.8、pm55 −4.9 |

- 【已證】v6、moe 的 c3000 收益和 970667 一致（970667 是 +5.8%／+6.6%），跨 job 重現。
- 【已證】**moe 的曲線鋸齒狀**：c4000 比互搶差，c3500～c3000 是 +6.4～6.5%，c2500 又掉到 −6.1%。所以「從互搶小步往下」的爬坡會卡在 c4000。

**2. 機制（判準見登記；差值是 J 的絕對差）**
- **(c) 時脈：排除。**【已證】三個受害者在 inf 與 c3000 的 smi 時脈中位數都是 1,980 MHz。
- **(a) 平滑對突發，平均速率相同：結果和速率有關，不是單一機制。**
  - 3000 時平滑明顯較好：v6 +0.064、moe +0.100，都是「有作用」。
  - 2000 時 v6 −0.007（無作用）；**moe −0.102，突發反而較好**（z2000 +6.9%，c2000 −3.7%）。
  - 突發臂空等時 block 會離開 SM，所以它同時改變了 SM 佔用（見 (b)）。
- **(b) CTA 數：施壓者 CTA 減半會讓 J 變差。**
  - hinf：v6 −0.049、moe −0.047。h3000：v6 −0.045、moe −0.148。都是「有作用」。
  - 【已證】減半後受害者確實變快（v6 T_v 0.356→0.488），但施壓者掉得更多（v6 2,797→1,986 GB/s），所以 J 下降。
  - s8x4 在 (a)(b) 全部無作用（差值 ≤ 0.014）。
- **spin 受害者**（純計算，代表 SM issue 端的爭用）：inf 0.778、c3000 0.937、z3000 0.912、hinf 0.869、h3000 0.855。token bucket 讓施壓者的 warp 睡著，對 issue 端的釋放比減半 CTA 更多。
- 【推論】v6、moe 的收益來自兩件事疊加：
  - 施壓者的 warp 在 SM 上睡著，受害者拿回 issue／LSU。spin 證明了這個效應存在。
  - 施壓者在途的請求數變少。
  - 兩者的比重會隨上限改變（3000 時平滑勝，moe 在 2000 時突發勝），所以**收益曲線沒有可以由單一機制推出的簡單形狀**。這支持用量測到的 J 直接爬坡，而不是用模型預測最佳點。

**3. 閘門版限制器：k_rlb 正常，anomaly 只出現在 k_rlf。**【已證】同一個 job 裡：

| 限制器 | s8x4 on/alone | 施壓者臂內 |
|--|--|--|
| c1800 | 0.621 | 1,775 GB/s |
| **gb1800（k_rlb）** | **0.632** | 1,832 GB/s |
| g1800（k_rlf） | 0.381 | 1,688 GB/s |

- 所以「重疊時才限」的 work-conserving 做法（P2）用 k_rlb 成立，受害者拿到的好處和一直限一樣。
- 【推論】k_rlf 的問題出在每次迭代讀旗標時的同步／等待行為。我沒有再追。

**4. 原點開銷（P1；n＝120 回合）**

| 變體 | 開銷 | 判定 |
|--|--|--|
| c99k | +0.263%（±0.012） | **過** |
| f0（舊版 k_rlf） | +4.61% | 不過 |
| b1（k_rlb，每次迭代讀） | +2.55% | 不過 |
| b8（每 8 次讀） | +0.79% | 不過 |
| b8on（旗標設） | +1.12% | 不過 |
| b64（每 64 次讀） | +0.57%（±0.017） | 不過 |

- **旗標版在 kernel 內讀旗標，每 64 次迭代讀一次仍超過 0.5%**。
- 【已證】依補記，P1 改用 launch 時選版本：不限時 launch plain（開銷 0），要限時 launch `yk_rl(cap)`。大上限時的開銷就是 c99k，+0.26%，**過**。
- 旗標版只在需要 kernel 內即時切換時使用，代價約 0.6～0.8%。
- k_rlb poll 8 的反應延遲：設 p99 20.3 µs（大於 q 6.7 µs），清 p99 3.4 µs；沒有負延遲。

**SU**：970806 0:01:38 → 0.27；970823 0:05:32 → 0.92；**本輪合計 1.19 SU**（預算 3）。

**方法**
- `src/pd/yld_bwa2.py`、`yld_bwa2_an.py`、`yld_bwa_k.cu`、`jobs/yk12.job.sh`。投遞時 md5 和 repo 相同（fda70278…／fb498024…／1f7e770f…／298150df…）。
- 結果在 `results/yld/yk12s_970806/`、`yk12_970823/`，其中 `jcurves.json` 給回放用。

**注意與偏離**
- smoke 之後改了校正方式、加了 b64 與 s8x4｜c1800 兩個臂，都在送正式之前登記並 commit（e828912）。
- moe 的非單峰是 3 個 rep 都一致的結果，不是雜訊（c2500 的範圍是 −7.9～−3.9%）。

### BWA v4 回放：最大化 J、以互搶為下限的爬坡控制器（2026-12-04 夜；`src/pd/bwa_es_replay.py`；輸出 `results/yld/bwa_g0/replay_es_v4.txt`、`replay_es_v4_nw2000.txt`）

- **真值**：970667 與 970823 量到的 (T_v, T_load) 表，在 log(上限) 上線性內插，只當真值。共 9 對（兩個 job 的串流家族各算一次，pmoe 家族只在 970823）× 5 種權重軌跡＝45 格。
  - 只做單邊：只限施壓者。
- **控制器**：
  - 從 inf（互搶）出發。每次在候選上限停 P＝4 個窗口，用控制器自己當下的權重算 J，和目前設定最近 4 個窗口比。
  - 上坡超過 margin（＝3σ/√P）才接受。持平（|差| ≤ margin）就步長加倍，同方向再試。下坡就退回、換方向、步長回 1，連兩次失敗就等 backoff 次（倍增，最多 128）。
  - 權重變了就重設，並由 β 線性模型給第一個方向。在 inf 時，模型認為差兩倍以上（w_v·βd < w_l/2）就不試。
  - 每個窗口的量測雜訊 σ＝0.02。
- 【已證，回放】400 個窗口（2 秒）：
  - **等權重格**：v6 +3.7%／+4.6%（兩個 job），moe +4.6%／+5.2%，moe｜pmoe +1.5%。和 oracle（事後最佳固定上限）差 −1.1%～−1.9%。
  - **D 高格**：+2.6%（v6｜pmoe）～+93%，和 oracle 差 −0.6%～−7.9%。
  - **P 高格**：全部 0（模型閘門讓它不試）。
  - 切換格：每 200 ms 切換的格子有幾格比 oracle 高，因為 oracle 只能選固定上限。
- 【已證，回放】**低於互搶超過 0.5% 的格子：400 窗時 4/45，2000 窗時 2/45**。都出現在互搶本來就是最佳的格子（s8x4｜串流、v6｜pmoe），是探索成本：
  - 400 窗：s8x4 eq −0.60%／−0.92%、v6｜pmoe eq −0.63%、v6｜pmoe sw200 −1.05%。
  - 2000 窗：s8x4 eq −0.73%、v6｜pmoe sw200 −0.82%。
  - backoff 倍增讓這個成本隨時間攤薄，但每次權重翻轉都會重設，所以 sw200 格攤不掉。
  - **所以「不比互搶差」在回放裡是近似成立（最差 −1.05%），不是嚴格成立。**
- **持平時步長加倍**這一條是為 moe 的鋸齒曲線加的：沒有它時，moe（970823）等權重只有 −0.09%（卡在 c4000 前面），加了之後是 +4.6%。它對應的機制是 §2 的「非單峰」。
- **沒驗到的**：
  - σ＝0.02 與 P＝4 是假設值。
  - 權重仍是外生軌跡。
  - 只限施壓者一邊，沒有限 decode 一邊。
  - 真值是 microbench 的穩態表，沒有模擬 kernel 邊界才生效的延遲（launch 時選版本的代價）。

### BWA v4.1 回放：讓下限自然成立（保守預算），2026-12-05；`src/pd/bwa_ctrl.py`（控制器）、`bwa_es_replay.py --eps 0.001`；輸出 `results/yld/bwa_g0/replay_es_v41.txt`、`replay_es_v41_nw2000.txt`

- **修正**：在 v4 上加一個「保守預算」。
  - B＝Σ_窗口 [J(w, T_量測) − J(w, T_inf)]＋ε·J(w, T_inf)。T_inf 是控制器在 inf（互搶）時量到的 T 的移動平均，至少 2P 個窗口，再用**當下**權重重算 J。
  - B ≥ 0 才可以開始探索。探索中一旦 B < 0 立刻中止（記為下坡），所以探索窗口的長度會依實際損失自動縮短。
  - 停在有上限的設定時，B < 0 就退回 inf，這一條抓的是雜訊造成的誤判上坡。
  - 【推論，構造上】累計 J ≥ (1−ε)×累計互搶 J，誤差只剩一個窗口加上 T_inf 的估計誤差。ε＝0.001。
  - 控制器搬進 `bwa_ctrl.ES41`，replay 和 GPU 實跑共用同一份。回放用的 `run()` 和這個 class 在 135 個（格子 × 種子）上逐窗口相同。
- 【已證，回放；45 格 × 10 個種子】

  | | 低於互搶 > 0.5% 的格子 | 最差的一格 | 對 oracle 收益的保留率中位數 |
  |--|--|--|--|
  | v4，2 秒 | 4/45 | −1.05% | 0.86 |
  | v4，10 秒 | 3/45 | −0.82% | 0.93 |
  | **v4.1（ε 0.001），2 秒** | **0/45** | **−0.44%** | **0.83** |
  | **v4.1（ε 0.001），10 秒** | **0/45** | **−0.24%** | **0.91** |

  - 保留率只算 oracle 收益 > 1% 的 24 格。
  - 等權重格（10 秒）：v6 +5.3%／+4.9%（oracle +5.9／+5.6），moe +5.8%／+5.4%（oracle +6.4／+6.6）。
  - **代價**：moe｜pmoe 等權重的 +2.7% 拿不到（v4.1 是 −0.05%）。它的第一階 pm85 是 −1.9%，預算不夠付這一步的探索。
  - 中間版本的結果也記下來：T_inf 只用 P 個窗口估時，10 個種子裡有 1 格是 −0.54%。改成 2P 之後是 0。

## BWA G2：v4.1 控制器在 GPU 上實跑（2026-12-05 登記；`jobs/yk13.job.sh`，`src/pd/yld_g2.py`，控制器 `src/pd/bwa_ctrl.py`，分析 `src/pd/yld_g2_an.py`）

**預先登記（commit 後才送；單卡；一次一個 job；本輪 ≤ 3 SU）**
- **組態**：整卡共用。受害者 graph（s8x4、v6_128、moe_128，每段約 1.5 ms）在 S_DEC 上連續跑。施壓者是一段段 chunk graph（單跑約 1 ms），在 S_PRE 上連續跑。兩邊各保持 2 段在途，所以全程重疊。
- **控制**：
  - 每 WIN＝10 ms（host 時間）一個窗口。控制器拿到該窗口的 T_v（單跑段時間 ÷ 平均段時間）與 T_l（該窗口施壓者段的位元組 ÷ 時間 ÷ 同家族不限速的單跑速率），再決定**之後 launch 的段**用哪一階。
  - 這就是 launch 時選版本：第 0 階是不帶限流碼的 plain kernel；串流家族用 `yk_rl(cap)`；pmoe 家族用空等。
  - 上限梯子：串流 inf、4000、3500、3000、2500、2000、1500；pmoe 是 pmoe、85、70、55、40%。
- **格子**：6 對（3 個受害者 × 串流／pmoe）× 5 種價值，每格 2 秒。
  - 價值：等（1,1）、D 高（1,0.2）、P 高（0.2,1）、每 200 ms 切換、**fb**。
  - fb 是真實回饋：w_v＝受害者延遲 EMA ÷ SLO，SLO＝2×單跑段時間；w_l＝1。w 變動 > 25% 才算權重改變。
- **控制器**：v4.1（`ES41`，ε 0.001，P 4，σ 取同 rep 互搶固定臂的窗口標準差），以及 Beaver 型開關（w_v ≥ w_l 就限到最低一階，否則不限）。
- **對照**：每對每個 rep 先跑每一階固定上限各 0.6 秒。互搶＝第 0 階；oracle＝事後最佳固定階（同樣的權重序列）。2 個 rep。
- **判準（寫死）**：
  - 每格 gain＝J_控制器 ÷ J_互搶 − 1。J 用控制器實際用的權重序列計算；fb 格三者都用互搶狀態下的權重 (L_inf/SLO, 1) 當共同尺度，另報受害者 SLO 達成率與 T_l。
  - 雜訊底 nf＝2·√(se_控制器²＋se_互搶²)／J_互搶，se 是每窗口的標準差 ÷ √窗口數。
  - **每格在每個 rep 都 gain ≥ −nf 記「過」。**
  - 另報 oracle 收益的保留率（oracle 收益 > 0.5% 的格子）。
  - Beaver 只報告，不要求過。
- **另外照 G1b 報原點開銷**（plain／c99k／b8／b64 …），作為 launch 時選版本的佐證。
- **停止條件**：沿用 G1／G1b；另加「任一對的固定臂或控制器跑失敗」。
- **smoke**：`BW_SMOKE=1`，每格 0.4 s、固定 0.15 s、1 個 rep，`--time 00:04:00`。
- **SU 估計**：smoke 約 0.4（上限 0.67）；正式約 1.3（`--time 00:13:00`，上限 2.17）。合計最壞 2.84 ≤ 3。
- 【已知限制】
  - 窗口是 host 時間；在途 2 段造成約 2～4 ms 的切換延遲，改上限後的第一個窗口會混到舊設定。
  - 受害者全程重疊，所以「只在重疊時探索」在這組態下總是成立。

**G2 smoke（970927，hgpn025，23:40–23:42；每格 0.4 s，1 個 rep，數字不引用）與正式前的補記**
- 管線全通：閘門過（4,047，+0.1%），6 對 × 10 個控制器格 × 每對的固定階都有輸出，0 個失敗。原點開銷和 G1b 一致：c99k +0.21%、b64 +0.60%。
- **量尺問題**：有幾格 v4.1 全程停在互搶（capped 0.00、probes 0），卻比「互搶固定臂」低 1～2%，例如 v6｜pmoe P 高 −2.06%。
  - 【推論】固定臂只有 0.15 s，又是在不同時間跑的；兩次獨立的互搶量測本身就差這麼多，判準用的「互搶」量尺不夠準。
  - **修正（只改量尺，不改控制器）**：每對每個 rep 在控制器格之前、之後各跑一次**和控制器格同樣長**的互搶（`g2cont`）。
    - J_互搶用這兩次的平均 T。
    - 雜訊底改成 max(2·√(se_控制器²＋se_互搶²), |J_互搶(前)−J_互搶(後)|)／J_互搶。
    - oracle 收益只用固定臂內部比（最佳階 ÷ 第 0 階），保留率＝gain ÷ oracle 收益。
  - 其餘判準不變。正式 job `--time 00:13:00`，`BW_BUDGET_S` 480。

**G2 結論（970963，hgpn025，2026-12-04 23:45–23:52，閘門 4,045 GB/s，+0.0%；2 個 rep；結果 `results/yld/yk13_970963/`，smoke `results/yld/yk13s_970927/`）**
- 【已證】**v4.1：30 格中 29 格兩個 rep 都 ≥ 互搶 − 雜訊底。** 唯一不過的是 v6｜pmoe fb 的 rep 1：−0.27%，雜訊底 0.13%（rep 0 是 +0.04%）。該格 oracle 就是互搶（收益 0），控制器探索 9 次、中止 5 次，損失是探索成本。照預先登記算「不過」。
- 【已證】**Beaver 型開關：30 格中 5 格不過。** 都是等權重或 P 高，最差 moe｜串流等權重 −9.0%／−8.4%。D 高與每 200 ms 切換時 Beaver 很大（+20～61%）。
- **收益（兩個 rep）**
  - D 高、串流：v6 +46.7%／+44.2%（oracle +50.9／+52.4，保留 0.92／0.84）；s8x4 +49.8%／+50.0%（0.81／0.85）；moe +30.7%／+27.8%（0.77／0.69）。
  - D 高、pmoe：s8x4 +33.9%／+38.1%（0.79／0.89）。
  - fb（延遲/SLO 真實回饋）、串流：moe +9.2%／+9.6%（oracle +13.4／+13.6，保留約 0.7），SLO 達成率 0.71（互搶時較低）；v6 +5.1%／+2.1%；s8x4 +2.0%／+1.4%。
  - 等權重：moe｜串流 +2.7%／+0.9%（oracle +5.5%，保留 0.49／0.17）。其餘接近 0，和回放一致：等權重的增益要付探索成本，預算讓它很保守。
  - 每 200 ms 切換：v6｜串流 +4.6%／+2.1%，moe｜串流 +6.3%／+6.6%（超過固定 oracle，因為隨權重換階）。
  - v4.1 全部 60 個（格×rep）的保留率中位數 0.49（n 35，oracle 收益 > 0.5% 的），收益中位數 +0.24%。
- 【已證，離線重跑紀錄的窗口】**預算鎖死缺陷**：moe｜pmoe 的 D 高、fb、每 200 ms 切換（兩個 rep）以及 s8x4｜pmoe 等權重 rep 0 全程 0 次探索。
  - 用 `bwa_ctrl.ES41` 在這些格的實測窗口上重放：B 在 96% 的窗口是負的（最低 −0.08～−0.43）。
  - 原因：在 ∞ 時 B 累加「量測 J − 到目前為止的平均 J」，這是零均值隨機漫步；受害者 T 又有慢漂移（0.443→0.437），B 一負就靠 ε·J（每窗口約 0.0006）爬不回來。
  - 回放裡雜訊是 iid、沒有漂移，所以沒看到。
  - 代價：moe｜pmoe D 高的 oracle 收益 +41～48%，v4.1 拿到 0（Beaver +47%）。
  - **修法（未實測，下一輪）**：在 ∞ 時不累加 B（互搶就是量尺，偏差全是量測雜訊），或 B 只從第一次離開 ∞ 開始算。下限的論證不變，因為下限只需要「離開 ∞ 的那些窗口」的累計損失 ≤ ε 倍。
- 原點開銷（launch 時選版本的佐證，和 G1b 一致）：c99k +0.24%，b64 +0.66%，b8 +0.89%，f0 +4.6%。
- SU：smoke 1:55＋正式 7:25，billing 2 ⇒ 0.32＋1.24＝**1.56 SU**（本輪上限 3）。

## BWA v4.2：預算卡死修法＋跳躍初值＋同階冷卻（2026-12-05；控制器 `src/pd/bwa_ctrl.py` 的選項，回放 `src/pd/bwa_v42_replay.py`，輸出 `results/yld/bwa_g0/replay_v42.txt`）

- **選項**（預設全關，所以 v4.1 和 970963 都可重現；`ES41()` 預設值和舊回放在 135 個格子×種子上仍逐窗口相同）
  - `bmode="capped"`（卡死修法）：B 只計**限速窗口**的 [J − J_inf]；不限速的窗口只加 ε·J_inf。下限論證只需要限速窗口，所以不變。
  - `lag`：離開限速後回到不限速的**第一個窗口**仍帶著舊上限（在途的 chunk），照限速窗口記帳，也不進 T_inf 平均。
  - `lossmem`（第一步損失上界，用經驗定）：記住每一階探索失敗時的最大單窗口損失；B 要蓋得住才再探索那一階。
  - `cool`：同一階失敗後冷卻 cd[r] 個窗口，每失敗一次加倍。第 0 階不冷卻，權重改變時重置。
  - `jump=3`：β 線性模型下 J 對上限是線性的，最佳值在端點。所以 w_v·β ≥ 3·w_l 時，第一步直接探最低一階；w_l ≥ 3·w_v·β 時直接回不限速。
- **兩種回放**
  - synthetic：45 格 × 10 個種子，iid 雜訊。
  - trace-driven（新）：用 970963 每對的整段互搶 trace（含漂移）當雜訊來源，第 r 階＝trace＋同 rep 固定臂的平均差。
    - gpu_like 模式另外加兩件 GPU 上有的事：換階後一個窗口 30% 混舊階，以及 fb 權重照 970963 harness 從 1.43 起跳。
  - nf 檢查：預測收益和 970963 同一格的雜訊底比，看會不會不過。
- 【已證，回放】

| 版本 | ε | synthetic 400 窗口：不過／最差／保留率 | synthetic 2000 窗口 | trace：不過／保留率 | 預測不過 nf 的格子 |
|--|--|--|--|--|--|
| v4.1 | 0.001 | 0/45，−0.44%，0.83 | 0/45，−0.24%，0.91 | 0/120，0.72 | 5/60 |
| v4.2e | 0.001 | 0/45，−0.43%，0.97 | 0/45，−0.19%，0.99 | 0/120，0.78 | 4/60 |
| **v4.2e** | **0.0005** | **0/45，−0.27%，0.97** | **0/45，−0.10%，0.99** | **0/120，0.78** | **0/60** |

- **moe｜pmoe 會探索了**：在 970963 那 7 個 0 次探索的 run 的實測窗口上，v4.2e 第一次探索都在第 8 個窗口（NI0）。trace 回放的 D 高格是 +43.9%（oracle +47.7%）；v4.1 trace 回放有 1 個 trace 只拿到 +11%。
- **D 高保留率不足的原因**【已證，回放】
  - 逐階爬坡：v4.1 從 inf 一階一階往下，每階至少 P＝4 個窗口。jump 之後，synthetic 保留率 0.83→0.97。
  - 剩下約 2 個百分點是 T_inf 的暖機（NI0＝8 個窗口，佔 198 的 4%，這段在 inf）。【推論】每 200 ms 切換格和 Beaver 的差距，主要是每次權重改變後還要在 inf 等 P 個窗口才能比較。這次沒改。
- **v6｜pmoe fb 的 −0.27%**
  - gpu_like 回放只重現 −0.10%／−0.16%（v4.1）。
  - 【已證】970963 的那格有 3～8 個窗口 T_l 是 None：換階後的窗口裡沒有新階的 chunk 完成。這些窗口不進預算，也不進判準，損失藏在別處。
  - 另有 3 個 run 被 host 停頓 340～444 ms 截掉窗口（165、159、155／198）。
  - 所以這格的修正一半在控制器（ε 0.0005、lag、lossmem），一半在 harness（見下）。【推論】回放無法分辨 cool 與 lossmem 的效果，兩者都留著；G2 重跑才是檢驗。

## BWA G2 重跑（2026-12-05 登記；`yk13.job.sh`，`G2_CTRL=v42e G2_EPS=0.0005 G2_V2=1`）

**預先登記（commit 後才送）**
- 格子、量尺、判準、對照（互搶前後兩次、固定階 oracle、Beaver）、2 個 rep、每格 2 s，**全部和 970963 相同**。分析用同一支 `yld_g2_an.py`；只多了一件事：排除 stall 窗口。
- 控制器：v4.2e（bmode capped、jump 3、cool、lag、lossmem），ε 0.0005。
- **harness v2（`G2_V2=1`）**
  - T_l 用窗口內所有完成的施壓者 chunk（各按自己那階的位元組），換階窗口不再是 None。
  - fb 的延遲 EMA 用第一個量到的窗口當初值，不再從 1.43 起跳。
  - host 窗口 > 3×WIN（停頓）的窗口和下一個標成 stall，不給控制器，也不進判準。互搶臂和 Beaver 同樣處理。
- **判準**：每格每個 rep gain ≥ −nf。另報保留率，以及 moe｜pmoe 各格的探索次數（要 > 0）。
- smoke：`BW_SMOKE=1`，`--time 00:04:00`；正式 `--time 00:13:00`。估計合計約 1.6 SU，最壞 2.84 SU。

**G2 重跑 smoke（971048，hgpn025，1:55，每格 0.4 s，數字不引用）**
- 管線全通：設定回音 v42e、ε 0.0005、harness v2；閘門 4,046（+0.0%）。stall 0 個，None 窗口 0 個（windows 39/39）。
- moe｜pmoe 的 D 高、等權重、fb、切換各格都有探索（1～5 次）。
- 2 格低於雜訊底。v6｜串流 P 高沒有任何探索，所以 −0.75% 是量尺雜訊。s8x4｜pmoe 等權重只探了 1 次（中止）。【推論】0.4 s 只有 39 個窗口，一個窗口的超支就佔 2.5%，smoke 長度下本來就看不出來。正式照登記送。

**G2 重跑結論（971077，hgpn025，2026-12-05 00:06–00:13，閘門 4,046；設定回音 v42e／ε 0.0005／harness v2；結果 `results/yld/yk13_971077/`）**
- 【已證】**v4.2e：30 格中 29 格兩個 rep 都 ≥ 互搶 − 雜訊底，和 970963 一樣不過同一格**：v6｜pmoe fb 的 rep 1。
  - 損失從 −0.27% 降到 **−0.07%**，但這格的雜訊底只有 0.05%（rep 0 是 +0.02%，雜訊底 0.18%）。照登記記「不過」。
  - 【推論】這是構造上的上限碰到量尺：ε＝0.0005 本身就允許 0.05%，加上 5 次中止各超支約一個窗口，大約 0.07%。這格互搶就是最佳（oracle 0），雜訊底又是全表最小的之一。
  - 要讓「≥ −nf」在這種格子也成立，ε 要再降，或在 oracle 收益接近 0 的格子讓 lossmem 更早停止探索。這兩條和保留率互相拉扯，沒有再試。
- 【已證】**moe｜pmoe 會探索了**：D 高 +44.8%／+44.3%（oracle +48.8／+40.8，保留 0.92／1.09）。970963 是 0 次探索、+0.0%。
- 【已證】**D 高保留率**（跳到最低一階再爬回）
  - s8x4｜串流 0.90／0.90，s8x4｜pmoe 0.94／0.92，v6｜串流 0.89／0.91，moe｜串流 0.78／0.76。
  - 970963 是 0.81～0.92，moe｜串流 0.77／0.69。
  - 剩下的差距【推論】主要是 T_inf 暖機的 8 個窗口（4%），moe｜串流則是 oracle 在 c3000，從最低一階爬回要多步。
- **其他收益（兩個 rep）**
  - 等權重 moe｜串流 +4.8%／+4.7%（970963：+2.7／+0.9）；v6｜串流 +1.8%／−0.5%（rep 1 只探 2 次、皆中止）。
  - fb：v6｜串流 +10.3%／+10.2%（970963：+5.1／+2.1），SLO 達成率 0.90；moe｜串流 +9.1%／+9.1%；s8x4｜pmoe +1.8%／+2.1%。
  - 每 200 ms 切換：+9～15%（970963：+0.5～+6.6%），各格都超過固定 oracle。Beaver 在這種格子是 +14～22%，差距縮小但還在。
- 全部 60 個（格×rep）：保留率中位數 **0.76**（970963：0.49），收益中位數 **+1.93%**（970963：+0.24%）。
- **對照**
  - Beaver 型開關仍然 5 格不過（等權重 4 格、s8x4｜串流 P 高 1 格），保留率中位數 0.95（它在 D 高與切換格拿滿）。
  - 原點開銷和前兩次一致：c99k +0.23%，b64 +0.55%。
- **SU**：smoke 971048 1:55＋正式 971077 7:21，billing 2 ⇒ **1.54 SU**（本輪上限 3）。

## 判準對齊（使用者 2026-12-05 決定；事後改判準，舊判準結果照列）
- **下限**改為：累計 J ≥ (1−ε)×互搶的累計 J，ε＝0.0005（和量測雜訊同級）。
- **G2 判準**改為：每格每個 rep gain ≥ −max(雜訊底, ε)。舊判準是 ≥ −雜訊底。`yld_g2_an.py` 現在兩種都印。
- 用新判準重算舊結果【已證】
  - 970963（v4.1）：不過 1 格，v6｜pmoe fb rep 1，−0.272%，雜訊底 0.131%。
  - 971077（v4.2e）：不過 1 格，同一格 rep 1，**−0.068%，雜訊底 0.050%，ε 0.05% ⇒ 仍不過**。
  - 【推論】超出 ε 的 0.018% 就是 (1−ε) 論證裡「最多差一個窗口」那一項：探索中止前最後一個窗口的損失。構造上的保證本來就是 (1−ε) 再減一個窗口。
  - Beaver：兩次都是 5 格不過。

## BWA 消融（2026-12-05；`src/pd/bwa_ablate.py`；輸出 `results/yld/bwa_g0/ablate_v42.txt`、`ablate_v5.txt`）
- **核心（不拿掉）**：目標 J、從互搶出發只接受上坡、持平時步長加倍、保守預算（bmode capped）。ε 0.0005。
- **判準**（使用者）：拿掉之後，下限照新判準不破（每格每種子 gain ≥ −max(nf, ε)），而且保留率中位數掉不到 0.02 ⇒ 砍。
  - 三種回放都要過：synthetic 400 窗口、synthetic 2000 窗口（45 格 × 10 種子）、gpu_like trace（970963 的漂移＋換階延遲；nf 用 970963 同格）。
  - synthetic 的 nf＝2√2·σ_J/√窗口數 ÷ J_互搶，和 GPU 的定義同形。
- 【已證，回放】**第一輪：從全開 v4.2e 逐條拿掉**

| 拿掉 | 下限 | 保留率變化（syn400／syn2000／trace） | 判定 |
|--|--|--|--|
| cool | 不破 | −0.005／−0.005／+0.005 | **砍** |
| lossmem | trace 破 1 格（v6｜pmoe 等權重 −0.06%，nf 0.06%） | 0／0／0 | 留（邊緣，上 GPU） |
| jump | 不破 | −0.114／−0.032／−0.007 | 留 |
| lag | 不破 | 0／0／0 | **砍**（回放的 lag 模型很粗，上 GPU） |
| backoff | syn400 破 1 格（s8x4｜串流等權重 −0.53%，nf 0.39%）＋trace 1 格 | 0／0／−0.008 | 留 |
| 模型閘門 | trace 破 1 格（s8x4｜串流 P 高 −0.06%，nf 0.03%） | −0.036／−0.001／0 | 留 |
| β 第一步方向 | 不破 | 0／0／0 | **砍** |
| 只留核心 | syn400 1 格＋trace 6 格 | −0.61／−0.63／−0.20 | — |

- 【已證，回放】**第二輪：v5＝全開 − {cool, lag, β 方向}**
  - 下限不破；保留率 0.961／0.987／0.784（全開 0.965／0.992／0.779）。
  - 再從 v5 拿掉一條：jump −0.19／−0.07／−0.12，backoff −0.15／−0.15／−0.08 且破 1 格，閘門 −0.04／−0.01／−0.05 且破 2 格 ⇒ 三條都留。
  - lossmem 拿掉後保留率不變，只有 trace 1 格破（−0.07%，nf 0.06%），是邊緣情形；v5＋lag 和 v5 完全一樣。
  - ⇒ **回放分不出來的只剩 lossmem 和 lag**，上 GPU。

## BWA G2 消融（2026-12-05 登記；`G2_ARMS=v5,v5-lossmem,v5+lag G2_EPS=0.0005 G2_V2=1 G2_NO_OVH=1 BW_BUDGET_S=560`）
- 格子、量尺、harness v2 都和 971077 相同。三個控制器臂取代原本的 {控制器, Beaver}；不跑原點開銷（已量過三次）。2 個 rep，每格 2 s。
- **判準（新判準）**：每格每個 rep gain ≥ −max(nf, ε)。另報保留率中位數。
- **決定規則（寫死）**
  - lossmem：如果 v5−lossmem 下限不破，而且保留率中位數比 v5 掉不到 0.02 ⇒ 砍；否則留。
  - lag：如果 v5 下限不破，而且保留率比 v5＋lag 掉不到 0.02 ⇒ 不加；否則加回。
- 【已知限制】GPU 上兩臂保留率中位數的差（n≈33）本身的雜訊可能 > 0.02；差距 < 0.05 時一併標【推論】。
- smoke `BW_SMOKE=1 --time 00:04:00`；正式 `--time 00:13:00`。估計約 1.9 SU，最壞約 2.8 SU。

## BWA 消融加臂 A／B（協調者 12-05，只在回放；`bwa_ctrl.ES41` 的 rprop／seq／sig_online 選項；輸出 `results/yld/bwa_g0/ablate_AB.txt`、`ablate_B_h.txt`）
- **A，Rprop 式步長**：上坡成功步長 ×1.5（取整，至少 1 階）；失敗或持平就換方向、步長 ×0.5（至少 1）。取代「持平步長加倍」和 backoff。
- **B，序貫判定**：S＝Σ[J(候選) − 目前 J 的平均]，S > h 接受，S < −h 退回，到 pmax＝8 個窗口仍未決就當持平。h＝hk·σ_J。
- **σ 線上估**（sig_online）：σ_J＝√(w_v²·var T_v＋w_l²·var T_l)，var 取不限速窗口的散布（Welford），不再由 harness 先量。A、B 兩臂都開。
- 都疊在 v5 上，ε 0.0005，判準同消融。
- 收斂窗口數：只算 synthetic 400、權重固定、oracle 收益 > 1% 的格子；定義是持有設定第一次等於 oracle 那一階的窗口；沒到就記 400。
- 【已證，回放】

| 臂 | 下限（新判準）違反：syn400／syn2000／trace | 最差（syn400） | 保留率 syn400／syn2000／trace | 每次判定的窗口數 | 收斂：平均／中位數（未收斂） |
|--|--|--|--|--|--|
| 全開 v4.2e | 0／0／0 | −0.27% | 0.965／0.992／0.779 | 3.94 | 136／12（36） |
| v5 | 0／0／0 | −0.27% | 0.961／0.987／0.784 | 3.95 | 117／12（31） |
| v5＋線上 σ | 1／0／0 | −0.41%（nf 0.39%） | 0.961／0.987／0.790 | 3.95 | 128／12（36） |
| v5＋A | 0／0／1 | −0.36% | **0.834／0.847／0.725** | 3.98 | 136／12（37） |
| v5＋B（h 4σ） | 1／0／0 | **−0.53%** | 0.972／0.992／**0.820** | **2.45** | 122／10（34） |
| v5＋B（h 6σ） | 0／0／1（−0.07%，nf 0.07%） | −0.31% | 0.969／0.991／0.810 | 2.90 | 117／11（33） |
| v5＋B（h 4σ，σ 用 harness 的） | 0／0／2（邊緣） | −0.25% | 0.971／0.992／**0.868** | 2.32 | 116／10（34） |
| v5＋A＋B（h 4σ） | 0／0／1 | −0.28% | 0.866／0.878／0.762 | 2.28 | **97**／10（27） |
| v5＋A＋B（h 6σ） | 2／1／1 | −0.50% | 0.849／0.862／0.751 | 2.93 | 109／11（31） |

- **A 不採用**：保留率掉 0.13～0.15。
  - 【推論】A 把「持平」當失敗（換方向、步長減半），就跨不過 moe 這種非單峰曲線的坑（G1b：c4000 −0.9%、c3000 +6.5%）。原本「持平步長加倍」正是為了這個。
  - backoff 被拿掉後，探索靠預算擋，但等不到。
- **B 有效但不夠穩**：判定從約 4 個窗口降到 2.3～2.9 個，trace 保留率 +0.03～+0.09。代價是假接受變多：h＝4σ 時 synthetic 有一格 −0.53%（舊的 0.5% 判準也不過）；h＝6σ 時只剩一個 trace 格在雜訊底邊緣。
  - 【推論】B 和 jump 是互補的：jump 解決「一開始離最佳值多遠」，B 解決「每一步要等多久」。
  - 下一步要拿 h 6σ 版本上 GPU 才能判，回放分不出來。**這次沒有併進 v5。**
- **線上 σ**：保留率不變，但 synthetic 多一格邊緣違反（−0.41%，nf 0.39%）。【推論】只用不限速窗口估，前幾十個窗口的 σ 偏小，margin 跟著偏小。v5 先維持 harness 給 σ；要改成線上估，得先加一段最少樣本數。
- **「平均收斂窗口數」偏大**：主要來自 27～37 個（格×種子）在 400 個窗口內從沒停在 oracle 那一階。這些大多是 oracle 和次佳階相差 < margin 的格子，保留率仍高；中位數 10～12 個窗口比較有代表性。

**G2 消融結論（971170，hgpn011，2026-12-05 00:25–00:34，閘門 4,043（−0.0%），每格 2 s，2 個 rep；結果 `results/yld/yk13_971170/`，smoke 971161 在 hgpn005）**
- 臂的名稱：971170 裡的「v5」是**不帶 lag** 的版本（＝`VERSIONS["v5"]`）。
- 【已證】照新判準 −max(nf, ε)：

| 臂 | 不過的格子 | 保留率中位數 | 收益中位數 |
|--|--|--|--|
| v5（無 lag） | 1：v6｜pmoe fb rep 1，−0.06%（nf 0.05%） | 0.74 | +1.56% |
| **v5＋lag** | **0** | **0.76** | **+1.69%** |
| v5−lossmem | 3：v6｜pmoe fb rep 0 −1.53%（nf 1.08%）、v6｜pmoe 等權重、moe｜串流 P 高 −0.59%（nf 0.48%） | 0.73 | +1.61% |

  - 舊判準（−nf）下，v5 不過 2 格，v5＋lag 0 格，v5−lossmem 3 格。
  - 各權重的平均收益三臂幾乎相同：D 高 +36.2%、切換 +10.7～10.8%、fb +3.0～3.2%、等權重 +0.9～1.0%。差別只在 oracle＝互搶的格子。
- **照登記的決定規則**：lossmem 留（拿掉後下限破）；lag 加回（不帶 lag 下限破 1 格）。⇒ **v5.1＝v5＋lag**（`VERSIONS["v5.1"]`）。
  - 【推論】lag 的證據只有一格，−0.06% 對上邊界 −0.05%，兩臂差距在單格雜訊附近。照規則加回；它的成本是零（保留率反而 +0.02）。
- SU：smoke 971161 2:08＋正式 971170 9:20，billing 2 ⇒ **1.91 SU**（本輪上限 3）。另有一個 smoke 971160 因 `--export` 的逗號把 G2_ARMS 切斷，在開跑前 scancel（0 秒，0 SU）。

## BWA 上限分析（2026-12-05，0 SU；`src/pd/bwa_bound.py`；輸出 `results/yld/bwa_g0/bound_971170.txt`（主表）、`bound_971077.txt`（重算核對）、`bound_yk13_971170.json`）

**方法**
- 等價值 J＝T_v＋T_l。T 是相對各自整卡單跑速率的進度比，和 G2 一樣。資料用 971170 的固定階、互搶 run 與 BWA v5.1 臂（v5＋lag，等權重格，2 個 rep 平均）。
- **970667／970823 不用來定 C_max**：G1／G1b 的受害者是 40/60 duty cycle，同一臂裡的受害者 GB/s 和施壓者 GB/s 不是同時的，相加不是 DRAM 合計。
- **每單位 T 的 DRAM**【已證，同 job 的單跑 chunk】
  - 受害者：s8x4 4,352、v6 4,008、moe 3,378 GB/s（graph；串流、KV、權重讀取，model bytes 就是實際 bytes）。
  - 施壓者：串流 4,592；pmoe 1,461 × α 1.554＝2,270 GB/s（ncu 實際 byte ÷ model byte，962527）。
- **(i) 頻寬**：Σ T_i·B_i ≤ C_max。C_max＝同 job 實測最高合計＝**4,662 GB/s**（s8x4｜串流 c4000 固定階；高於串流單跑 4,592）。
- **(ii) SM**：這些 kernel 沒有 ncu 的 issue active／achieved occupancy 資料，所以用兩個代理，都標【推論】。
  - P1「每 SM 交付上限」：一個 kernel 以 T·B 的速率跑，至少要 T·B／b 顆 SM。b 是 SM 受限時實測的每 SM GB/s：
    - LDG 串流 155（X1 847237）；
    - v6 decode attention 79.5（850676，40 SM）；
    - fused_moe 58（X2，48 SM）；
    - pmoe 也用 58（prefill 形狀沒量過）。
    - 約束為 Σ T_i·B_i／(132·b_i) ≤ 1。
  - P2「駐留槽」：每個 kernel 單跑時 grid 都蓋滿 132 SM，所以 Σ T_i ≤ 1（整卡時間分享）。
- **(iii)** T_i ≤ 1。兩變數 LP，取可行多邊形的頂點。

**上限表（971170）**

| 組合 | 互搶 | BWA v5.1 | 最佳固定上限 | 純頻寬上限 | 頻寬＋SM（P1） | P2（ΣT≤1） | 最佳固定階的 DRAM／C_max、SM（P1） |
|--|--|--|--|--|--|--|--|
| s8x4｜串流 | 1.029 | 1.028 | 1.034（c4000） | 1.068 | 1.068 | 1.000 | **1.00**、0.23 |
| v6｜串流 | 0.983 | 0.994 | 1.017（c3000） | 1.143 | 1.143 | 1.000 | 0.92、0.34 |
| moe｜串流 | 0.937 | 0.980 | 0.996（c4000） | 1.280 | 1.280 | 1.000 | 0.83、0.35 |
| s8x4｜pmoe | 0.988 | 0.988 | 0.992（pm40） | 1.550 | 1.550 | 1.000 | 0.80、0.23 |
| v6｜pmoe | 1.130 | 1.129 | 1.131（pmoe＝互搶） | 1.597 | 1.597 | 1.000 | 0.89、0.41 |
| moe｜pmoe | 1.035 | 1.036 | 1.050（pmoe＝互搶） | 1.708 | 1.708 | 1.000 | 0.62、0.38 |

- 971077 重算：C_max 4,593，各對的互搶、最佳固定與上限都在 ±0.03 內。
- **BWA v5.1 對最佳固定上限**：等權重下差 0～0.016。控制器已經拿到這條梯子上大部分的值，剩下的缺口在梯子本身與物理上限之間。

**讀法與缺口歸因**
- 【已證，代理 P1 下】**SM 交付上限在任何一對都不綁**：最佳固定階的 SM 用量只有 0.23～0.41，所以「頻寬＋SM」上限和純頻寬上限相同。
- 【已證】**P2 不是有效上限**：互搶本身在 4 對就已經 > 1（最高 v6｜pmoe 1.130）。兩個 kernel 確實同時有進度，單跑時並不需要整張卡。所以真正的 SM 端容量落在 P1 與 P2 之間，現有資料定不出來。
- **逐對判斷**

| 組合 | 剩餘缺口主要在 | 根據 |
|--|--|--|
| s8x4｜串流 | **頻寬端** | 最佳固定階已用到 C_max 的 100%。剩下 3% 是兩邊每單位 T 的 byte 數幾乎相同，換來換去 J 不動 |
| v6｜串流 | 頻寬端為主（DRAM 0.92） | 和上限差 12%，其中約 8% 是 DRAM 還沒用滿的部分。【推論】v6 在互搶下拿不到它要的頻寬份額，因為每 SM 只有 79.5 GB/s 的交付率，搶不過串流 |
| moe｜串流 | 兩者都有（DRAM 0.83） | 和上限差 28%。【推論】moe 受害者是延遲／在途量綁（48 SM 每 SM 58 GB/s，離上限 158 很遠），被串流擠的是排隊位置，不是頻寬本身 |
| 三個 pmoe 組合 | **不在頻寬端** | DRAM 只用到 0.62～0.89、P1 的 SM 只用到 0.23～0.41，兩種物理資源都沒滿，但和上限差 35～65%。【推論】損失在 SM 端的駐留／排程：pmoe（fused_moe）每 CTA 佔大量 smem／暫存器（每 SM 只駐留 2 個 block），受害者 CTA 排不進去。頻寬上限對這種干擾無能為力，限 pmoe 的頻寬也救不了（pm40 對 s8x4 只 +0.4%） |

- 【推論】**這就是 G2b 要加 CTA／SM 階與有界讓路 Y 的理由**：只調頻寬上限的梯子，在 pmoe 組合和 moe｜串流上已經碰頂，剩下的缺口要靠讓出 SM 駐留槽才拿得到。

## BWA G2b 預先登記草案（2026-12-05，**只寫，不送**；需要協調者核可）

**問題**：控制器邏輯不變（v5.1），只在同一條梯子上加「階」：限 CTA／SM 的階和有界讓路，能不能拿到上限分析裡 SM 端的那部分缺口？

**梯子**
- 串流家族（施壓者 `yk_rl`，grid 可改）：cap × CTA 組合。
  - CTA：736（現行）、368（G1b 的 hinf／h3000 已驗證可用）、184、92。cap：inf、c4000、c3000、c2000。
  - 共 16 個組合裡取 8～10 個。**排序在 job 內決定**：先用固定階量每個組合在等權重下的 T_v，依 T_v 由小到大排成一條梯子（第 0 階永遠是 inf／736＝互搶）。
  - 最末階＝**有界讓路 Y**。893717 的 vp_Y 是 FA3 prefill 的改造，對我們的串流施壓者不能直接用，所以寫一個 microbench 等價物 `k_yrl`：
    - persistent grid，用 atomic 工作索引；每個 chunk 開頭讀旗標（用 G1 已驗證的「複製控制字」避免熱點）。
    - 旗標立起就整個 CTA 退出，host 下一段再從索引續跑。
    - 受害者 graph 在頭尾各掛一個 set／clear 旗標的 kernel（G1 latency 臂已量過 set p50 3.2～11 µs、clear 1.1～1.3 µs）。
- pmoe 家族（Triton fused_moe，grid 不能改，也沒有讓路點）：
  - 用 green context 給施壓者限 SM：132、92、66、40 × pm 階，組成同樣依 T_v 排序的梯子。
  - **沒有 Y**，報告裡標明。
- 「launch 時選版本」照舊：每一階都是一個預先 capture 的 chunk graph（不同 grid 或不同 green context stream）。

**對照臂**
- 互搶：前後各一次全長。
- BWA v5.1（原梯子，只調頻寬上限）。
- **BWA v5.1（加長梯子）**：本實驗的主角。
- 靜態 green context 分區 40/92：受害者在 40 SM、施壓者在 92 SM，就是 gate 用的參考分區。全長固定臂。
- Y 單獨：串流家族一直開 Y。全長固定臂。
- Beaver 型開關（D 高時限到最末階）。

**格子與量尺**
- 和 G2 相同：6 對 × 5 種價值 × 2 個 rep，每格 2 s，harness v2。
- 判準：−max(nf, ε)，ε 0.0005。另報保留率；oracle 改成**加長梯子上**的最佳固定階。
- 另報每對「加長梯子 oracle 與 BWA 拿到的部分」，佔上限分析缺口的比例。

**正確性閘門（smoke 就要過，不過就停）**
- `k_yrl` 在不讓路、強制每段讓路、隨機讓路三種情況下，寫出的 bytes 計數與單次跑完相同（覆蓋每個工作索引恰好一次）。
- 所有 CTA／green context 階單跑時，GB/s 和預期一致（CTA 階和 G1b 的 hinf 一樣在 ±5% 內）。

**估計**
- 每對每個 rep：固定階（串流約 11 階、pmoe 約 15 階，各 0.6 s）約 6～9 s，互搶 2×2 s，分區＋Y 4 s，控制器臂 3×5×2 s＝30 s。合計約 45 s。
- 6 對 × 2 rep ≈ 540 s，加上建置與校準約 60 s ⇒ python 約 10 分鐘。job script 要另開 `yk14.job.sh`（timeout 改 780、`--time 00:15:00`）。
- SU：smoke 約 0.4（4 分鐘上限 0.67）；正式約 2.0（15 分鐘上限 2.5）。**合計約 2.4 SU，最壞 3.2 SU**。
  - 要壓在 3 以內，有兩個選項：(1) 正式只跑 1 個 rep，約 1.1 SU；(2) 拿掉 P 高格（v5.1 在 P 高本來就不探索），約 1.7 SU。
- 新程式（不改舊檔）：`src/pd/yld_bwa_k2.cu`（`k_yrl`＋set／clear 旗標 kernel）、`src/pd/yld_g2b.py`（從 yld_g2.py 複製）、`yld_g2b_an.py`、`jobs/yk14.job.sh`。

## 干擾分解（2026-12-05 登記；`jobs/yk15.job.sh`，`src/pd/yld_dec.py`，kernel `src/pd/yld_dec_k.cu`，分析 `src/pd/yld_dec_an.py`）

**既有證據（0 SU 整理）**
- (e) 時脈：G1b、G1 補充【已證】串流臂受害者時脈 1,980 MHz 不變。pmoe 臂 smi 1,779～1,965 MHz（0x4），是 pmoe 本身的功耗。
- (b) issue：G1b【已證】純計算的 spin 受害者在 inf 0.778、c3000 0.937、hinf（半 CTA）0.869。施壓者的 warp 在同一個 SM 上搶 issue／LSU，限速讓它們睡著就還回來。
- (a) 頻寬：上限分析【已證】s8x4｜串流在最佳固定階用到 C_max 的 100%；pmoe 組合只用到 62～89%。
- (c) 駐留：沒有直接量過。pmoe（fused_moe）每 SM 只能駐留 2 個 block（ncu launch 限制：暫存器與 smem），持續佔住駐留槽。
- (d) 延遲：X1【已證】每 SM 交付上限約 155～158 GB/s，在 L2→SM 入口（GPC 內 xbar）。受害者 moe／v6 在 40～48 SM 只用到其 37～50%，是在途量／延遲綁。
- 擺放：記憶體分區節【已證】兩個 L2 側各 66 SM。單側 40 SM 只有約 2.48 TB/s，混合 4.04。分散到多個 GPC 比集中快 26～43%。

**設計（寫死）**
- 整卡共用：受害者在 S_DEC（優先權 −1），施壓者在 S_PRE（0），兩邊各保持 2 個 graph 在途。
- 受害者：s8x4、v6_128、moe_128（graph 約 1.5 ms，和 G2 相同）。
- **施壓者**（chunk graph 約 1 ms）

| 名稱 | 做什麼 | 吃哪些資源 |
|--|--|--|
| none | 不施壓 | — |
| inf | 串流施壓者本身（yk_rl 736×256，不限速） | 全部 |
| pmoe | pmoe 本身 | 全部 |
| occ_str | 串流的駐留足跡（736×256，不用 smem，block 活 237 µs），只 nanosleep | 駐留 |
| alu_str | 同足跡，FMA 迴圈 | 駐留＋issue |
| l2_str | 同足跡，讀 16 MB（L2 內）的循環 | 駐留＋issue＋LSU／L2／xbar |
| occ_pm、alu_pm、l2_pm | pmoe 的足跡：4600×128，110 KB smem（每 SM 2 個），block 活 12 µs | 同上 |
| meml | yk_rl 只用 132 或 264 個 block（取最少、能到 inf 單跑 85% 的） | DRAM，駐留很少 |
| meml_pm | yk_rl 132 個 block，限速到 pmoe 的實際 DRAM 速率 2,270 GB/s | DRAM，駐留很少 |

- **受害者側的量測**
  - (1) T_v＝單跑 chunk 時間 ÷ 平均 chunk 時間。
  - (2) **時間戳探針**：每次先發 stamp kernel，再發和受害者同足跡的 probe kernel，每個 block 記 %globaltimer 開始／結束與 %smid。足跡分別為：
    - s8x4：320×256、0 smem、73 µs；
    - v6：512×160、66.5 KB、100 µs（cfg 1402：NW 4、每 SM 3 個）；
    - moe：264×128、110 KB、20 µs。moe 的 decode grid 沒量過，用 fused_moe 每 SM 2 個的足跡近似，標【推論】。
    - 量的是從 launch 到第一／中位數／最後一個 block 開始的等待，也就是「等著被排進 SM」的部分。probe 的 block 只睡覺，所以它變慢只來自排程。
  - (3) 延遲：1-thread pointer chase，256 MB、每跳一個 128 B line，記 ns／跳。
  - (4) 時脈：yk_clk。
- 每個施壓者每個 rep 做：3 個受害者各 0.4 s、3 種探針各 40 次、chase 5 次、clk 5 次。3 個 rep，順序隨機。
- **分解（寫死）**：L＝1−T_v；all＝inf（或 pmoe）。
  - (a) DRAM＝1−T(meml)
  - (c) 駐留＝1−T(occ)
  - (b) issue＝T(occ)−T(alu)
  - (d) L2／xbar＝T(occ)−T(l2)
  - (e) 時脈＝1−MHz(all)／MHz(none)
  - 報 a＋b＋c＋d 對 L(all) 的比例；不可加時照實報交互作用。
  - 另報探針等待的增量（中位數／最後一個 block）與延遲倍數。
- **擺放（協調者補充）**
  - 這次只有一部分 SM 的施壓者都是「整卡 launch、每 SM 很少 block」。job 會用同 grid 的 smid kernel 記下硬體把 132／NBM 個 block 放到幾顆 SM、範圍多少，不用 green context 選 SM。
  - 「同側／同 GPC 集中 vs 分散」的擺放因子 (f) 需要逐 SM 側別表（961xxx 的延遲 gap 法），**這輪放不下，記為下一輪**。
- **停止條件**：閘門（分區 s8x4 偏離 > 15%）、0x88、meml 達不到 85%（標記照跑）、meml_pm 校準偏離 > 3%（標記）、任何施壓者失敗、探針在 none 下最後一個 block 等待 > 50 µs（標記）。
- **SU**：smoke `BW_SMOKE=1 --time 00:05:00` 約 0.35；正式 `--time 00:09:00` 約 0.8（python 預算 300 s）。合計約 1.15 SU，最壞 2.3 SU。正式時間 9 分鐘只是上限，預期 5～6 分鐘。

**過去 E1／G1／G2 可能混進的擺放效應（協調者要求寫明）**
- **G2（970963、971077、971170）的施壓者是整卡 S_PRE，沒有分區**，所以控制器結果和 BWA 上限分析不受「施壓者分區側別」影響。
- **會受影響的**是所有用 green context「組 0–4 給受害者（40 SM）、組 5 起給施壓者（92 SM）」的地方：
  - G1／G1b／G2 的閘門參考（s8x4 在 40 SM 約 4,044 GB/s）；
  - E1 的靜態分區臂；
  - 5462 行的 pm64／48／32（spin 變慢 9～10% 而時脈沒掉，當時已推論可能是同 GPC 共用資源）。
- 這些都沒有控制側別或 GPC。「分區 vs 共用」的比較裡，分區那一邊可能因為側別組成吃虧或佔便宜（單側 40 SM 只有 2.48 TB/s，混合 4.04）。
- **需要保留的結論**：「靜態分區輸給互搶」那一類，在擺放因子 (f) 量完之前都標「可能含擺放效應」。閘門本身是同一個分區每次重量，只當健康檢查，不受影響。

**smoke 971373（hgpn018，1:29）：失敗，已修**
- 校準和閘門都正常：閘門 4,044；meml 用 264 個 block，4,286 GB/s（inf 單跑 4,455 的 96%）；meml_pm 2,246（目標 2,270，−1%）。132／264 個 block 都分到全部 132 顆 SM。
- 第一個施壓者的量測一開始就出現 illegal memory access，之後全部臂失敗。
- 【已證，讀碼】原因是 `k_tprobe` 寫了 `dsm[0]`（動態 shared memory），但 s8x4 足跡的 probe 動態 smem 是 0，這個 kernel 也沒有靜態 shared，等於越界寫入。校準階段沒有跑過 probe，所以沒抓到。
- **修正**：刪掉所有 `dsm[0]` 寫入。動態 smem 的佔用由 launch 參數決定，不需要碰它。另外在量測迴圈前加一次儀器自檢（三種 probe＋chase＋clk 各跑一次並同步），不過就 `exit 7`。量測設計不變。

**smoke 971381（hgpn025，1:27；1 個 rep、每臂 0.15 s，數字不引用）**
- 自檢過，閘門 4,040（−0.1%），11 個施壓者都有輸出。
- 標記：v6 足跡的 probe 在 none 下最後一個 block 要等 105 µs，超過登記的 50 µs。原因是設計本身：512 個 block 大於每 SM 3 個 × 132＝396，所以有第二波，等的就是第一波 100 µs 的 block 長度。分析一律用「on − none」的增量，所以不影響。照跑。
- 正式改用 `--time 00:06:00`、`BW_BUDGET_S=200`，讓本輪最壞 SU ≤ 1.5（兩個 smoke 已用 0.49）。

**正式 971385（hgpn018，2:28；閘門 4,034（−0.2%），自檢過，3 個 rep × 11 個施壓者全部有輸出，rep 間標準差 ≤ 0.017；分析 `results/yld/yk15_971385/ybw_an.txt`）**
- 校準：inf 單跑 4,453 GB/s。meml 用 264 個 block，4,303（97%）；132 個 block 只有 3,360。meml_pm 2,243（目標 2,270，−1%）。132／264 個 block 都分散到全部 132 顆 SM（smid 0～131）。
- SU：三個 job 合計 324 s × billing 2 ⇒ **0.90 SU**（smoke 0.25＋0.24，正式 0.41），上限 1.5。

**1. 各施壓者的 T_v、探針等待增量（on − none，µs，中位數 block 開始）、延遲倍數、時脈**

| 施壓者 | T s8x4 | T v6 | T moe | 等待 s8x4 | 等待 v6 | 等待 moe | DRAM 延遲 × | clk MHz |
|--|--|--|--|--|--|--|--|--|
| none | 1.003 | 1.002 | 1.004 | 0 | 0 | 0 | 1.00（143 ns） | 1,980 |
| inf | 0.316 | 0.372 | 0.327 | +4.9 | +120 | +127 | 10.3 | 1,977 |
| meml | 0.567 | 0.525 | 0.366 | +0.2 | +123 | +98 | 4.1 | 1,980 |
| occ_str | 0.919 | 0.962 | **0.292** | 0 | +109 | +126 | 1.02 | 1,978 |
| alu_str | **0.252** | 0.466 | 0.187 | +1.5 | +136 | +124 | 1.30 | 1,977 |
| l2_str | 0.559 | 0.561 | 0.519 | +0.1 | +132 | +108 | 2.63 | 1,979 |
| pmoe | 0.421 | 0.905 | 0.422 | +0.2 | +5.6 | +3.8 | 3.69 | **1,777** |
| meml_pm | 0.745 | 0.592 | 0.619 | +0.7 | **+297** | +55 | 2.48 | 1,979 |
| occ_pm | 0.891 | 0.998 | **0.457** | +0.1 | +8.2 | +6.1 | 1.00 | 1,980 |
| alu_pm | 0.785 | 0.991 | 0.401 | +0.1 | +7.5 | +6.8 | 1.00 | 1,980 |
| l2_pm | 0.726 | 0.889 | 0.206 | 0 | +20 | +17 | 1.02 | 1,980 |

**2. 照登記公式的分解（L＝1−T_v）**

| 組合 | L | (a) DRAM | (b) issue | (c) 駐留 | (d) L2／xbar | (e) 時脈 | a＋b＋c＋d | ÷L |
|--|--|--|--|--|--|--|--|--|
| s8x4｜串流 | 0.684 | 0.433 | 0.667 | 0.081 | 0.360 | 0.001 | 1.54 | 2.25 |
| v6｜串流 | 0.628 | 0.475 | 0.497 | 0.038 | 0.401 | 0.001 | 1.41 | 2.25 |
| moe｜串流 | 0.673 | 0.634 | 0.105 | 0.708 | −0.227 | 0.001 | 1.22 | 1.81 |
| s8x4｜pmoe | 0.579 | 0.255 | 0.106 | 0.109 | 0.165 | 0.103 | 0.63 | 1.10 |
| v6｜pmoe | 0.095 | 0.408 | 0.007 | 0.002 | 0.109 | 0.103 | 0.53 | 5.52 |
| moe｜pmoe | 0.578 | 0.381 | 0.056 | 0.543 | 0.251 | 0.103 | 1.23 | 2.13 |

**3. 判讀**
- **不可加。**【已證】六對裡五對的單一來源損失加起來是 L 的 1.8～5.5 倍。有的單一施壓者單獨就比「全部」更傷，例如 alu_str 對 s8x4 是 0.252，inf 是 0.316；occ_str 對 moe 是 0.292，inf 是 0.327。
  - 【推論】原因是單一施壓者把該資源用到滿劑量，而真的施壓者沒有。例如 inf 的 warp 大多卡在記憶體上，不會像 FMA 迴圈那樣每拍都搶 issue。
  - 所以這張表量到的是**受害者對各資源的敏感度**，不是損失的歸因份額。下面「主要來源」是用「哪個單一來源單獨就重現大部分 L」來判斷，不是用份額。
- **新發現：沒用 smem 的施壓者會讓用 smem 的受害者等排程，和佔了多少槽無關。**
  - 【已證】v6（66.5 KB smem）和 moe（110 KB）的探針，在所有沒用 smem 的施壓者下，第一波 block 都要多等約 100～300 µs。這些施壓者包括 inf、meml、occ_str、alu_str、l2_str、meml_pm。
  - 即使只有每 SM 2 個 block 的 meml（264 個 block）、或 132 個 block 的 meml_pm，也會這樣。
  - s8x4 不用 smem，同樣條件下只多等 0～5 µs。pmoe 系列的施壓者本身用 110 KB smem，受害者也只多等 4～20 µs，約等於施壓者 block 壽命 12 µs 的一半。
  - 【推論】每 SM 只有 2 個 256 執行緒 block，不可能用光執行緒、暫存器或 smem 容量。所以最可能的解釋是 **SM 的 L1／smem carveout 要重新設定**：施壓者的 kernel 不用 smem，SM 被設成小 smem；用大 smem 的受害者 block 要等該 SM 上的施壓者 block 走光才能換 carveout。等待時間約等於施壓者 block 的剩餘壽命（occ_str 237 µs → 約 110～130 µs）。這輪沒有直接驗證，下一輪可以讓施壓者設 `cudaFuncAttributePreferredSharedMemoryCarveout` 為最大，或掛一點 dummy smem，0.3 SU 內就能驗。
  - 所以登記的「mem-lite＝只吃 DRAM」對 v6／moe **不成立**：meml、meml_pm 的損失裡混了這個排程等待。meml_pm 對 v6 是 0.592，pmoe 在同樣 DRAM 速率下卻是 0.905，差距大多來自這裡（v6 多等 297 µs 對 5.6 µs）。
- **DRAM 延遲**：【已證】inf 讓 1-warp chase 的延遲變 10.3 倍（143 → 1,473 ns），meml 4.1 倍，pmoe 3.7 倍，meml_pm 2.5 倍。只在 L2 內讀的 l2_str 也有 2.6 倍，所以 L2／crossbar 的排隊本身就有約 2.6 倍，不需要碰 DRAM。

**4. 各對的主要來源**

| 組合 | 主要來源 | 證據 |
|--|--|--|
| s8x4｜串流 | **SM issue／LSU**，其次 DRAM | 【已證】alu_str 單獨 0.252（比全部更傷）；meml 用到 97% 的頻寬也只到 0.567；駐留 0.919、探針不等待 |
| v6｜串流 | **混合**：issue、DRAM、L2 各自都約佔一半 L | 【已證】alu 0.466、meml 0.525、l2 0.561；occ 只有 0.962 ⇒ 不是駐留 |
| moe｜串流 | **駐留／排程**（carveout 等待） | 【已證】occ_str 單獨 0.292，比 inf 0.327 更傷；探針等待 occ_str +126 µs ≈ inf +127 µs。carveout 機制為【推論】 |
| s8x4｜pmoe | **DRAM** 為主，加上時脈（−10%）、L2、駐留各一小塊 | 【已證】meml_pm 0.745、clk 1,777 MHz、occ_pm 0.891、alu_pm 0.785；只有這一對近似可加（÷L 1.10） |
| v6｜pmoe | **時脈** | 【已證】L 只有 0.095，pmoe 臂的 clk 降 10.3%；occ／alu／l2 都 ≥ 0.889。【推論】時脈可以解釋全部 L；meml_pm 的 0.408 是 carveout 等待造成的假象，不代表 pmoe 本身 |
| moe｜pmoe | **駐留**（真的駐留槽：每 SM 2 個 110 KB block） | 【已證】occ_pm 單獨 0.457 ≈ pmoe 0.422；alu_pm、l2_pm 沒有更多單獨效應 |

**5. 對 BWA 的意涵**
- **頻寬上限能救的**：s8x4｜串流與 v6｜串流的 DRAM 部分；也能救一部分 issue（G1b：token bucket 讓施壓者的 warp 睡著，spin 受害者 0.778 → 0.937）。s8x4｜pmoe 的 DRAM 部分也可以，但 pmoe 沒有 token bucket，只能靠間隔限速。
- **頻寬上限救不了、要 SM／駐留旋鈕的**：
  - (1) moe｜串流的 carveout 等待：限速的施壓者 block 照樣駐留、照樣是小 carveout。要改施壓者的 carveout 或 smem 設定，或減少長壽命的 block。若 carveout 推論成立，這是最便宜的修法：改一個 kernel 屬性就好，不需要分區。
  - (2) moe｜pmoe 的真駐留：要限制 pmoe 每 SM 的 block 數，或幫受害者保留 SM（green context／分區）。
  - (3) pmoe 系列的時脈：是 pmoe 的功耗，頻寬上限只能間接救（間隔限速時功耗會降）。
- 這也解釋了上限分析的結論：pmoe 組合用不到 C_max，缺口不在頻寬。這次【已證】moe｜pmoe 是駐留、v6｜pmoe 是時脈；s8x4｜pmoe 是 DRAM 加時脈。
- 對 BWA 控制器本身：J 爬坡是直接量收益，不需要知道來源，所以結論不變。但「頻寬上限」這個旋鈕的天花板已經很清楚。要往上推，要加 carveout／駐留這類旋鈕，而這需要新的施壓者端改動，不是控制器參數。

**6. 擺放（協調者補充 1–3）**
- 1：已記錄。部分施壓者（meml 264、meml_pm 132 個 block）都是整卡 launch，硬體把它們分散到全部 132 顆 SM（兩側都有、跨所有 GPC），沒有集中。
- 2：「同側／同 GPC 集中 vs 分散」的 (f) 因子**記為下一輪**。需要 green context 依側別表選 SM（961xxx 的 smid → 側別），加上受害者 block 的 %smid 交叉表。這次探針有記 smid，但施壓者是分散的，所以不能分出側別效應。
- 3：過去用組 0–4／組 5 起分區的結論（G1／G1b／G2 的閘門參考、E1 靜態分區臂、5462 行 pm64／48／32 的 spin 變慢）都標「可能含擺放效應」，寫在本節登記段。G2 的施壓者是整卡，不受影響。

**下一輪建議（未送）**
- (i) carveout 驗證：occ_str／meml 設最大 smem carveout（或掛 dummy smem），看 v6／moe 的探針等待與 T 是否回到 occ_pm 的水準。約 0.3 SU。
- (ii) 擺放因子 (f)。
- (iii) 把「單一來源滿劑量」改成「與真施壓者同劑量」，例如 alu 改成限 issue 率，才能做份額歸因。

## carveout 驗證（2026-12-05 登記；`jobs/yk16.job.sh`，`src/pd/yld_cv.py`（複製自 yld_dec.py，舊檔不動），kernel `src/pd/yld_cv_k.cu`，分析 `src/pd/yld_cv_an.py`）

**要驗的推論**（干擾分解節）：不用 smem 的施壓者讓 SM 設成小 smem carveout。用大 smem 的受害者 block（v6 66.5 KB、moe 110 KB）要等該 SM 上的施壓者 block 走光，SM 才能重設 carveout，所以多等 100～300 µs。

**設計（寫死）**
- 和干擾分解相同：整卡、受害者 s8x4／v6_128／moe_128、時間戳探針、chase、clk。
- 施壓者共 10 個：none，以及 {occ_str, meml（yk_rl 264 個 block）, inf（yk_rl 736）} × {base, max, dsm}。
  - **base**：舊 kernel 不改（yk_rl、yd_occ）。
  - **max**：另一個 kernel 實例，設 `cudaFuncAttributePreferredSharedMemoryCarveout＝100`，不用動態 smem。
  - **dsm**：另一個 kernel 實例，不設屬性，掛 8 KB 動態 smem（不使用）。
  - max／dsm 是 base 程式碼的複製，另開實例，避免影響 base 臂和 graph 擷取。屬性在任何 launch／擷取之前設定一次，並讀回確認。
- **smoke 放在同一個 job 裡當第 1 段**：每臂 0.15 s、探針 10 次。自動停止條件（任一成立就 `exit 8`、不跑正式段）：
  - setAttribute／getAttributes 失敗；
  - 讀回的 carveout ≠ 100；
  - 有施壓者沒跑完；
  - max／dsm 版本的 inf／meml 單跑速率和 base 差 > 5%。
  - 另外照舊：閘門、0x88。
- 正式段 2 個 rep（上一輪 rep 間標準差 ≤ 0.017），每臂 0.4 s、探針 40 次。
- **判準（寫死）**：等待＝探針中位數 block 開始時間，on − none。
  - 對 v6、moe：max 版本收回 base 等待的 ≥ 70% ⇒ 推論**成立**；< 30% ⇒ **否定**；其餘為部分。
  - 另報 T 收回比例＝(T_var − T_base)／(1 − T_base)。dsm 只報告。
  - 對照：s8x4 的 |T_var − T_base| ≤ 0.02。
- **SU**：本輪上限 0.5。smoke 和正式合成一個 job，是為了省掉第二次約 100 s 的建置與健康檢查。預期約 150 s ≈ 0.42 SU；`--time 00:04:00`，最壞 0.67 SU。
- **出乎預期就停下回報**：例如 s8x4 對照動了、max 版本反而更差、或讀回值正確但完全沒作用。

**結果 971459（hgpn003，1:55，0.32 SU）：第 1 段 smoke 觸發登記的停止條件，沒有跑正式段**
- 屬性設定與讀回都正常：max 實例 carveout＝100，dsm／base 是 −1（沒有偏好）。閘門 4,040（−0.1%）。10 個施壓者都跑完。
- **停止原因**：【已證】inf_max 單跑速率只有 base 的 0.936（> 5%）。把 carveout 設成最大 smem，L1 只剩很少，純串流讀取就變慢 6.4%。meml_max、dsm 都在 5% 以內。照登記停下。本輪剩 0.18 SU，不夠再送一個 job（約 0.3），所以沒有重跑。
- **smoke 段的觀察**（1 個 pass、每臂 0.15 s、探針 10 次。只能當方向，不當正式結論，標【smoke】）：

| 施壓者 | T s8x4 | T v6 | T moe | 等待 v6（µs） | 等待 moe（µs） |
|--|--|--|--|--|--|
| none | 0.999 | 1.002 | 1.001 | 4 | 4 |
| occ_str／_max／_dsm | 0.896／0.746／0.775 | 0.962／0.962／0.906 | **0.290／0.770／0.866** | 153／**4**／134 | 147／**4**／117 |
| meml／_max／_dsm | 0.566／0.637／0.546 | 0.538／0.517／0.522 | 0.366／0.369／0.433 | 164／**4**／134 | 87／**4**／29 |
| inf／_max／_dsm | 0.316／0.378／0.354 | 0.361／0.460／0.364 | 0.325／0.324／0.335 | 153／**7**／132 | 131／**11**／138 |

- 判讀【smoke】
  - (1) **等排程的現象確實是 carveout**：三種施壓者設成最大 carveout 後，v6／moe 探針的等待都從 87～164 µs 掉到 4～11 µs，和 none 一樣。
  - (2) **但只有 occ_str 時，等待才是 moe 的主要損失**：occ_str 下 moe 從 0.290 回到 0.770。inf／meml 下等待消失了，moe 的 T 卻沒變（0.324／0.369）。所以 moe｜串流的損失主要是 DRAM／排隊，不是 carveout。干擾分解節「moe｜串流＝駐留」的判斷，**只適用於 occ_str 這個單一施壓者**；把它推到真的串流施壓者上要撤回。真串流下的主要來源改為 DRAM＋延遲（meml 單獨 0.366）。
  - (3) **副作用**：最大 carveout 讓 L1 變小，不用 smem 的工作會變慢。施壓者自己變慢（inf −6.4%）。和它同 SM 的 s8x4 也變慢：occ_str 下 s8x4 從 0.896 變 0.746，s8x4 對照「動了」。inf 系列 s8x4 的 T 上升（0.316 → 0.378），可能只是施壓者自己變慢、搶得比較少。
  - (4) dsm（8 KB）沒有消除探針等待，但 occ_str_dsm 下 moe 是 0.866【smoke】。探針用的是近似足跡（110 KB），和真的 moe kernel 不一定一樣，這一格不解讀。

**真實 serving kernel 的 smem／carveout 設定（0 SU 讀碼，nano4 上的 sglang venv）**
- **Triton（fused_moe 等）**：【已證，讀碼 `triton/backends/nvidia/driver.c` 約 197～208 行】kernel 的 shared > 48 KB 時，會呼叫 `cuFuncSetCacheConfig(CU_FUNC_CACHE_PREFER_SHARED)`，也就是偏好大 smem，並把 max dynamic smem 設到上限。≤ 48 KB 的 Triton kernel 不設偏好。所以 pmoe（每 SM 2 個、約 100 KB）本身就是大 carveout。這和干擾分解裡 pmoe 系列施壓者幾乎不讓受害者等排程（+4～20 µs）一致。
- **FlashInfer**（prefill_sm90、batch_pod、decode）：【已證，讀碼】只設 `cudaFuncAttributeMaxDynamicSharedMemorySize`，沒有設 carveout 偏好。
- **FA3**（`sgl_kernel/flash_ops`）、**DeepGEMM**（`deep_gemm/_C.so`）：只有二進位。符號裡看得到 `cudaFuncSetAttribute`／`cuFuncSetAttribute`＋`cuLaunchKernelEx`，但看不到設的是哪個屬性。【推論】依上游原始碼，兩者都只設 max dynamic smem，不設 carveout。
- **sglang 本身**：沒有設定 carveout。只有 `cuda_graph_dedup_mixin.py` 在比較 graph 節點時讀 launch 屬性 `sharedMemCarveout`。
- **smem 用量**：只有 v6 66.5 KB、fused_moe 每 SM 2 個（約 100 KB 級，舊 ncu）是量過的。FA3／DeepGEMM 的 Hopper TMA 管線通常是 150～227 KB【推論，未量】。要精確值要用 ncu 的 launch 屬性，這次沒有花 SU。
- **對 serving 的推估**【推論】
  - 大 smem 的 kernel（attention、GEMM、MoE）launch 時，driver 會配大 carveout。不用 smem 的小 kernel（RMSNorm、activation、量化、rope、elementwise，以及 ≤ 48 KB 的 Triton kernel）不設偏好。
  - 所以 decode 的大 smem kernel 落到被 prefill 的小 kernel 佔著的 SM 時，會發生重設等待。等待約等於那些 block 的剩餘壽命，在 serving 裡通常是 µs 級，比 microbench 的 100～300 µs 小很多。
  - microbench 的等待那麼大，是因為 yk_rl／occ 的 block 活 240 µs 而且不用 smem。**真正會讓等待變大的是長壽命、不用 smem 的 kernel**，例如 custom all-reduce 這類在等對方的通訊 kernel，或 persistent kernel。單卡 PD 用不到 all-reduce。
- **對過去結果的意涵**：G1／G1b／G2 的串流施壓者 yk_rl 正是長壽命、不用 smem，所以 v6／moe 受害者的數字裡含有一點 serving 不一定有的 carveout 等待。依 (2)，對 T 的影響主要只在 occ 類施壓者身上。inf／meml 下等待消失了 T 也幾乎不變，只有 v6｜inf 從 0.361 到 0.460【smoke】，可能有一部分。

**下一輪建議（未送）**
- 若要正式數字：放寬或移除「max 版本速率差 ≤ 5%」這條停止條件。改成同時用 _max 的單跑速率重算 T_l，或另加一臂 inf_max 限速到 base 速率，讓劑量相同。約 0.35 SU。
- 給 BWA 的旋鈕：不要用「施壓者設最大 carveout」，因為 L1 縮小會傷不用 smem 的工作。比較好的是讓施壓者的 block 壽命變短（切小 grid），等待就跟著變短。

## BWA G2b（縮小版，2026-12-05 登記；`jobs/yk17.job.sh`，`src/pd/yld_g2b.py`（setup 照抄 yld_g2.py，舊檔不動），kernel `src/pd/yld_bwa_k2.cu`，分析 `src/pd/yld_g2b_an.py`）

使用者決定（12-05）：不做 carveout 正式量測。依 G2b 草案縮小：控制器 v5.1 不改，只把梯子加長，而且只加對應已證干擾來源的階。

**梯子**
- **串流家族**：inf、c4000…c1500（同 G2），最後加 **Y**（`k_yrl` 有界讓路）。
  - `k_yrl` 是 persistent grid（736×256）。用全域 ticket 取 64 KB 的工作項；每個 CTA 取工作項前讀讓路旗標（64 份複本，相隔 128 B），旗標立起就整個 CTA 退出，所以每個 CTA 最多再做完一個工作項。下一次 launch 從 ticket 續跑。
  - 每個 launch 最多 1 GB（和 yk_rl 一次呼叫相同）；chunk graph 約 1 ms。
  - 施壓者 bytes 由裝置計數器讀出（非同步拷到 pinned memory），T_l 照常算。
- **pmoe 家族**：pmoe、pm85…pm40（同 G2），加上 pmoe 放在 green context 的 **92／64／40 SM**。
  - pm@92＝組 5–15（參考分區的施壓者側）：兩側 50／42，8 個 GPC。
  - pm@64s＝組 0–7：每個 GPC 一組，兩側 32／32。
  - pm@40＝組 0–4：兩側 16／24，5 個 GPC。
  - **擺放對照 pm@64c**＝組 1、2、3、7、8、9、10、14：全在側 1、4 個完整 GPC。只當固定臂，不進梯子。(f)＝pm@64c 減 pm@64s。
  - 側別依「記憶體分區」Q1，GPC 依 wiki 的 GPC 頁：組 g<8 是 GPC g；組 8+j 是 GPC j+1；124–131 是 GPC 0。
  - job 內用 `vp_gc_smids` 實量每個 green context 的 SM 集合，和表比對，**不符就停**。
- **串流家族不加 CTA 數的階**：干擾分解顯示串流組合主要是 DRAM／issue，頻寬上限已經涵蓋。
- **加長梯子的順序**：每對每個 rep，第 0 階固定是互搶，其餘依同 rep 固定階量到的 T_v 由小到大排。原梯子照 G2 的順序。

**臂（每對每個 rep）**
- 固定階：加長梯子的每一階＋pm@64c，各 0.6 s。
- 互搶：前、後各 2 s。
- **v51o**：v5.1、原梯子。
- **v51L**：v5.1、加長梯子。
- **beaverL**：Beaver、加長梯子。
- **part**：靜態分區 40／92。受害者在組 0–4（16／24、5 個 GPC），施壓者在組 5–15（50／42、8 個 GPC）。受害者 graph 的呼叫數和整卡相同，T_v 用整卡單跑當分母，是同一把尺。
- **Yalone**：只有串流家族，全程固定 Y。
- 控制器臂各跑 4 種權重：eq、Dhi、sw200、fb（拿掉 P 高）。每格 2 s，2 個 rep。
- 每個臂、每個受害者 graph 前後都掛 `yy_flag(1)`／`yy_flag(0)`。所以旗標的成本也算在單跑基準裡，所有臂一致。

**判準（寫死）**
- 量尺同 G2：gain＝J／J_互搶−1，nf 同 G2。**過關條件：gain ≥ −max(nf, ε)**，ε 0.0005。
- 固定臂（part、Yalone）用各權重軌跡逐窗重算 J：sw200 依窗口時間，fb 用互搶狀態的權重。
- 保留率對兩個 oracle 分別報：**oracle_L**（加長梯子上的最佳固定階，主判）、oracle_O（原梯子）。
- 報告內容：
  - 每對的 v51o 對 v51L；
  - 各臂在同一把尺下的排名；
  - J_eq 與上限分析表 BW-only 上限（971170）的差距；
  - 擺放效應 (f)。

**停止條件（smoke 就檢查，任一不過就 `exit 9`）**
1. green context 實量 SM 集合和側別／GPC 表不符。
2. graph 在 green context stream 上重播時跑出它的 SM 集合。
3. green context stream 和 S_DEC 不能同時跑：兩個 2 ms 的 kernel 合計超過 3.2 ms。
4. **Y 正確性閘門**：不讓路、強制讓路（每次 launch 都被 S_DEC 上的旗標從 kernel 中途打斷）、隨機（隨機 quota、隨機預設旗標或中途旗標）三種模式，都要每個工作項恰好被做一次（coverage 全是 1）、bytes 計數正確、checksum 和 torch 參考值相同。
5. Y 不讓路時的單跑速率 < 0.85 × inf。
6. 照舊：閘門偏離 > 15%（正式才擋）、0x88、GEMM 健康檢查。

**預期（先寫下，不影響判定）**
- 這個 harness 的受害者是連續的（2 個 graph 在途），旗標幾乎一直是 1，所以 Y 階大約等於「施壓者暫停」。
- Y 在這裡量的是「最末階能不能把受害者還原到接近單跑」。它不是 serving 裡間歇式 decode 的有界讓路效果。

**SU**
- smoke：`BW_SMOKE=1`，`--time 00:04:00`，預期約 0.4、最壞 0.67。
- 正式：python 預算 520 s、timeout 640 s、`--time 00:13:00`，預期約 1.9、最壞 2.17。
- 合計預期約 2.3，最壞 2.83（上限 3）。
- 預算用完時，剩下的對照照實報為未跑。

**附：過去參考分區的擺放（由上表推得，補協調者第 3 點）**：參考分區受害者組 0–4 是 16／24、5 個 GPC；施壓者組 5–15 是 50／42、8 個 GPC。兩邊都是兩側混合，所以 G1／G1b／G2 閘門分區與 E1 分區**不是**單側集中。擺放效應最多來自 GPC 數不同（5 對 8），不是側別。
- 控制器檔：nano4 凍結目錄裡的 `bwa_ctrl.py` 是 971170 實跑的版本（md5 8151bf…），裡面沒有 "v5.1" 這個鍵，但有相同設定的 "v5+lag"。v5.1 就是 v5+lag。這次沿用凍結版不重傳，程式取 `VERSIONS.get("v5.1", VERSIONS["v5+lag"])`。

**smoke 971507（hgpn003，1:23）：檢查都過，臂沒跑（程式錯誤，已修）**
- 停止條件 1–5 全過：
  - green context 四組實量的 SM 集合都和表相符：P92 50／42、8 個 GPC；P64s 32／32、8 個 GPC；P64c 0／64、4 個 GPC；P40 16／24、5 個 GPC。
  - graph 在 P64c 重播只用到那 64 顆 SM。
  - 並行檢查：兩個 2 ms kernel 合計 2.52 ms，確實同時跑。
  - Y 三種模式的 coverage 全是 1、bytes 與 checksum 都對（強制 5 次、隨機 8 次讓路）。
  - Y 單跑 4,495 GB/s，是 inf 的 1.005 倍。閘門 +0.0%。
- 所有對都在第一個固定臂失敗：`g2run` 對固定臂算 `len(None)`。已改成 `len(ladder) if ladder else 0`，其他不變，重送 smoke。

**smoke 971540（hgpn003，2:02）：全部檢查通過，6 對 × 所有臂都有輸出，進入正式。**
- 依登記，smoke 數字不引用（每格 0.4 s，1 個 rep）。
- 擺放對照在 smoke 裡 |ΔJ_eq| ≤ 0.010。

### G2b 結論（正式 971569，hgpn025，8:59；健康檢查 GEMM 1.386 ms；閘門 +0.0%；停止條件 1–5 全過；6 對 × 2 rep 全跑完，python 455 s）

**SU**：971507＋971540＋971569＝744 s × billing 2 ⇒ **2.07 SU**（上限 3）。

**1. 各對：所有權重與 rep 的中位數（gain，retL／retO＝對 oracle_L／oracle_O 的保留率；fail＝不過 −max(nf, ε) 的格數／8）**

| 組合 | oracle_O | oracle_L | v51o | v51L | beaverL | part | Yalone |
|--|--|--|--|--|--|--|--|
| s8x4｜串流 | +6.7% | +14.4% | +9.2%（0.32／0.62；1） | +15.1%（0.54／1.03；1） | +26.3%（0.67；2） | +0.3%（0） | +12.4%（2） |
| s8x4｜pmoe | +3.0% | +8.0% | +6.5%（0.36／0.92；0） | +10.2%（0.68／1.28；0） | +14.7%（0.82；0） | +13.3%（0） | — |
| v6｜串流 | +8.2% | +13.0% | +8.5%（0.46／0.69；0） | +16.0%（0.78／1.20；0） | +24.6%（0.81；0） | +5.6%（2） | +12.2%（0） |
| v6｜pmoe | 0.0% | 0.0% | +0.6%（—；0） | +1.2%（—；0） | +1.7%（2） | −2.0%（6） | — |
| moe｜串流 | +10.1% | +21.2% | +9.2%（0.38／0.70；0） | +13.8%（0.56／1.31；0） | +30.4%（0.98；0） | +4.7%（2） | +18.9%（0） |
| moe｜pmoe | +0.9% | +8.1% | +6.7%（0.29／0.88；0） | +12.0%（0.45／1.45；0） | +17.6%（0.76；0） | +1.6%（2） | — |

- 【已證】**v51L 在 6 對都高於 v51o**：中位數多 +0.6～+7.5 pp。
- 下限（過關條件）：v51L 和 v51o 各有 1 格不過，都在同一格 s8x4｜串流 eq rep 1：v51o −0.05%、v51L −0.08%，對 −max(nf 0.04%, ε 0.05%)。這是已知的「小 nf 格差一個窗口」，971077 也出現過 −0.068%。其餘 23 格兩個 rep 都過。
- beaverL 的中位數最高，但它在 eq 下就是固定最末階：s8x4｜串流 −3.8%、v6｜pmoe −6.2%，**沒有下限保證**。它的高中位數來自偏重受害者的權重格（Dhi、sw200、fb），在那些格裡 Y 或 pm@40 幾乎把受害者還原到單跑。

**2. 只看等權重（eq）時的另一面：v5.1 幾乎拿不到新階的收益**

| 組合 | oracle_O | oracle_L | v51o | v51L | part（靜態 40/92） |
|--|--|--|--|--|--|
| s8x4｜pmoe | +0.2～0.5% | **+5.3～5.6%** | +0.1～0.2% | +0.4～2.3% | **+11.8%** |
| moe｜pmoe | 0～0.9% | **+4.0～6.9%** | +0.0～0.2% | +0.1% | +1.7% |
| moe｜串流 | +4.5～5.0% | +4.5～6.5% | +3.1% | −0.0～+2.1% | **+7.2%** |
| v6｜串流 | +3.0～3.2% | 同左 | +1.5～1.8% | +1.5～2.2% | **+5.6～7.2%** |
| s8x4｜串流 | 0 | 0 | −0.05% | −0.08% | +0.0% |
| v6｜pmoe | 0 | 0 | +0.0～0.2% | −0.1～+0.2% | −2.1～−2.3% |

- 【已證】pmoe 家族在 eq 下的新收益（pm@64s／pm@40 階）在 oracle 裡有 +4～7%，但 v5.1 在 2 s 內只拿到 0～2.3%。
- 【推論】原因是 v5.1 只往上坡走，加上預算上限：新階排在梯子末端，要連續好幾步上坡才走得到，2 s（約 200 個窗口）不夠。
- moe｜串流的加長梯子依 T_v 重新排序之後，cap 階的順序被打亂了（例如 inf、c1500、c2500…），v51L 在 eq 反而比 v51o 差（−0.0～+2.1% 對 +3.1%）。依 T_v 排序對控制器不一定是好順序。
- **【已證，出乎預期】靜態分區 40/92 在 eq 下在 3 對超過加長梯子的 oracle**：s8x4｜pmoe +11.8%、moe｜串流 +7.2%、v6｜串流 +5.6～7.2%。
  - 分區不在梯子上，所以控制器拿不到。
  - 這和過去「分區輸給互搶」的印象（E1）方向不同。這裡的量尺是整卡單跑當分母，受害者 graph 呼叫數也相同，同一把尺。
  - 但 v6｜pmoe 分區是 −2%，6／8 格不過。

**3. 與上限分析表的物理上限（BW-only，971170）距離，用 eq 的 J**

| 組合 | 本 job 加長梯子最佳固定 J_eq | BW-only 上限 | 差距 |
|--|--|--|--|
| s8x4｜串流 | 1.040 | 1.068 | 0.028（3%） |
| v6｜串流 | 1.010 | 1.143 | 0.133（12%） |
| moe｜串流 | 1.017 | 1.280 | 0.263（21%） |
| s8x4｜pmoe | 1.046 | 1.550 | 0.504（33%） |
| v6｜pmoe | 1.120 | 1.597 | 0.477（30%） |
| moe｜pmoe | 1.096 | 1.708 | 0.612（36%） |

- 和 971170 原梯子最佳固定（跨 job）相比：s8x4｜pmoe 0.992 → 1.046、moe｜pmoe 1.050 → 1.096。pmoe 家族的缺口縮小一部分，但仍有 30～36%。
- 靜態分區在 eq 的 J 更高（s8x4｜pmoe 約 1.10），還是遠低於上限。

**4. 擺放效應 (f)：pm@64c（單側、4 個 GPC）減 pm@64s（兩側、8 個 GPC），正式 2 個 rep 一致**
- s8x4：T_v 0.720 → **0.558（−0.162）**，T_l 0.326 → 0.416（+0.089），J_eq −0.072。
- v6：T_v −0.029，T_l −0.011，J_eq −0.040。
- moe：+0.002、+0.002，J_eq +0.004（無作用）。
- 【已證】集中擺放傷受害者，對 s8x4 最大。【推論】機制：施壓者集中在單側時，受害者在該側的 SM 和該側 L2／GPC 一起被擠；分散時每側只分到一半。
- **【出乎預期，未解】smoke 971540（hgpn003，每格 0.15 s）的同一組對照是 s8x4 0.719 對 0.724，沒有效應。** 兩個節點的 green context 實量 SM 集合都和表相符。
  - 可能是不同晶片的 floorsweep 讓 smid 到側別／GPC 的對應不同：表只驗證了 smid 集合，沒有逐節點驗側別。
  - 也可能是 smoke 格太短。
  - **在逐節點驗證側別之前，(f) 只能說「在 hgpn025 上有」**。

**5. 對 BWA 的意涵**
- 【已證】加長梯子＋v5.1 的中位數收益比原梯子高、下限照舊（同一個小 nf 格），可以保留。
- 但 eq 下 pmoe 的新收益和靜態分區都拿不到。下一步有兩個選項：
  - (a) 把「分區 40/92」當一階放進梯子；
  - (b) 梯子不依 T_v 排序，改成雙軸（cap／SM 數）讓控制器選方向。
  - 兩者都要先在回放裡驗。
- Y 在連續受害者的 harness 裡就等於「施壓者暫停」，T_l≈0，不是 serving 的間歇讓路。只在偏重受害者的權重有用。

## BWA 梯子末端走不到：三種最小改動的回放（2026-12-05，0 SU；`src/pd/bwa_g2b_replay.py`、`src/pd/bwa_ctrl2.py`；輸出 `results/yld/bwa_g2b_replay/`）

**方法**
- 真值是 971569 每對每個 rep 的固定階平均，加上靜態分區臂 part。雜訊與漂移用同一對同一 rep 的兩條互搶全長軌跡（約 198 窗）。
- 設定 r 在第 k 窗讀到的是 cont[k]＋(fix[r]−fix[互搶])。換設定後那一窗讀 0.3×舊＋0.7×新。
- 控制器 v5.1、ε 0.0005。下限用 971569 同格的 nf（v51L 列）。
- 保留率對兩種 oracle 報：「所有設定」（加長梯子＋part），以及該方案自己梯子上的最佳階。
- 收斂＝第一次停在離自己最佳階 0.5% 以內的窗口數。
- 另跑 4 條軌跡串成約 800 窗的長回合（`--long`），用來分開「太慢」和「走不到」。

**方案**（控制器其他規則都不動）
- **a**：正規順序的加長梯子（不排序），part 接在最後一階。
- **a_s**：a 的梯子依固定 T_v 排序。用來看 moe｜串流的順序被打亂是不是排序造成的。
- **b**：以互搶為中心的兩個方向。
  - 低側是 SM 軸（pmoe：pm@92、pm@64s、pm@40、part；串流：part），高側是頻寬軸（cap，串流最後接 Y）。
  - 實作只有一個改動：`ES5(origin=o)`，把「互搶＝第 0 階」改成「互搶＝第 o 階」，其餘照抄 ES41。
  - 原本「失敗就翻方向試一步」的規則，自動變成在兩個軸各試一步。
- **b2**：b 但 pmoe 的兩軸對調：SM 軸放高側，也就是保護受害者的跳躍端。
- **c**：a 的梯子＋遠跳（`ES5(far=True)`）。
  - 控制器判定自己在局部最佳時（原本的 backoff 分支），下一次探測改成「離目前最遠、還沒遠跳過的階」，都試過之後改試「量過最好的階」。
  - 預算、等待、lossmem 這些既有閘門照常，失敗照常退回。
- 檢查：`ES5(origin 0, far off)` 在同一條軌跡上和 ES41 的決策完全相同【已證】。

**結果：每格 198 窗（同 GPU 的 2 s）。數字是 gain，括號是對「所有設定」的保留率**

| 組合（eq） | oracle | v51o | v51L | a | a_s | **b** | b2 | c |
|--|--|--|--|--|--|--|--|--|
| s8x4｜pmoe | +11.5% | +0.0% | +0.9%（0.08） | +2.2%（0.19） | +0.9% | **+8.0%（0.69）** | +8.8%（0.77） | +8.2%（0.71） |
| v6｜串流 | +6.4% | +1.6% | +1.5% | +3.6% | +4.6% | **+5.1%（0.79）** | +5.1% | +4.8% |
| moe｜串流 | +7.2% | +3.1% | +1.0% | +3.1% | +2.7% | **+5.7%（0.79）** | +5.7% | +5.4% |
| moe｜pmoe | +5.5% | +0.1% | +1.1% | +0.9% | +1.7% | **+3.7%（0.67）** | +2.1% | +1.3% |
| s8x4｜串流、v6｜pmoe | 0 | −0.05～−0.08% | 同 | 同 | 同 | −0.02～−0.08% | 同 | 同 |

| 組合（Dhi） | oracle | v51o | v51L | a | a_s | **b** | b2 | c |
|--|--|--|--|--|--|--|--|--|
| s8x4｜串流 | +117% | +56% | +103% | +74% | +103% | **+102%** | +102% | +75% |
| s8x4｜pmoe | +58% | +39% | +54% | +51% | +54% | **+39%** | +50% | +48% |
| v6｜串流 | +104% | +47% | +92% | +34% | +92% | **+91%** | +91% | +51% |
| v6｜pmoe | +5.1% | +0.5% | +3.1% | −0.2% | +3.1% | **+0.5%** | −0.2% | −0.2% |
| moe｜串流 | +121% | +31% | +103% | −0.1% | +103% | **+100%** | +100% | −0.1% |
| moe｜pmoe | +71% | +39% | +68% | +17% | +68% | **+39%** | +16% | +16% |

- **下限（新判準，6 對 × 4 種權重 × 2 rep＝48 格）**：b 0／48、a_s 0／48；v51o、v51L、a 各 1／48，都是 v6｜pmoe fb −0.06% 對 nf 0.05%；c 1／48（s8x4｜串流 eq −0.05%）。長回合裡 b 1／48（v6｜pmoe fb −0.05% 對 0.05%）、c 0。不過的都是「差一個窗口」那種格。
- **所有設定的保留率中位數**（全部權重；括號是只看 eq＋Dhi）：v51o 0.29（0.34）、v51L 0.39（0.84）、a 0.28（0.37）、a_s 0.73（0.84）、**b 0.70（0.79）**、b2 0.68（0.79）、c 0.31（0.64）。長回合：b 0.86（0.93）、a_s 0.90（0.95）、v51L 0.80（0.95）、c 0.59（0.87）。
- **收斂（eq，中位數窗口數）**：b 13～23；a 32～139，常常沒收斂；c 36～150；v51L 12～143。
- **moe｜串流 eq 的順序打亂**：v51L −0.09%／+1.99%、a_s −0.05%／+5.39%，在兩個 rep 間不穩。原因是依 T_v 排序後，part 和 cap 的位置隨 rep 跳動。**b、b2、c 都沒有這個問題**（+5.4～5.7%，兩個 rep 一致），因為它們用正規順序。

**判讀**
1. 【已證，回放】只改 origin 的 **b** 在 eq 拿到靜態分區那部分收益的大部分：s8x4｜pmoe +8.0%（oracle +11.5%）、moe｜串流 +5.7%（+7.2%）、v6｜串流 +5.1%（+6.4%）。下限 0 格不過，收斂最快，也沒有排序打亂的問題。規則數不變，只多一個參數。
2. b 的弱點在 **pmoe 的 Dhi**：s8x4｜pmoe +39% 對 v51L +54%，moe｜pmoe +39% 對 +68%。原因是既有的跳躍規則（受害者權重高就直接跳最末階）跳到頻寬軸末端 pm40，而 Dhi 的最佳階在 SM 軸末端（pm@40）。b2 把兩軸對調，s8x4｜pmoe 好轉，但 moe｜pmoe 的 eq 和 Dhi 都變差，所以不是通解。
3. **c（遠跳）** 在 eq 和 b 差不多，但 Dhi、sw200 差很多：遠跳把預算花在錯的一端。長回合才追上，規則也多一條。**不建議。**
4. **a（只接上 part）** 單獨沒用：part 在梯子最末端，上坡規則走不到。
5. **a_s（排序）** 在 Dhi 最好，但 eq 不穩，而且就是排序打亂的來源。

**建議上 GPU：b（ES5 origin）**
- 可選的小補丁：跳躍目標改成「兩軸末端中，同 rep 固定階 T_v 較高的那一端」，可以補 pmoe Dhi。這是多一條規則，要再回放才能定。
- 下一輪草案（未送，等確認）：G2c，v51L 對 b，6 對 × {eq, Dhi, fb} × 2 rep。
  - harness 要加：part 階時受害者改送到 S_Dg（受害者 stream 切換時用 event 串接），施壓者送到 S_Pg。
  - 開頭跑逐節點側別驗證（下一節）。
  - 估計 smoke 約 0.4 SU＋正式約 1.4 SU，合計約 1.8 SU（≤ 2）。

## 逐節點側別驗證（2026-12-05 登記，本輪只寫程式，不送；`src/pd/yld_side.py`、`src/pd/yld_side_k.cu`）

- **起因**：G2b 的擺放效應 (f) 在 hgpn025 有（s8x4 的 T_v −0.16），在 hgpn003 的 smoke 沒有。現在的側別表只驗了「組 → smid」，沒有逐節點驗「smid → L2 側」。
- **方法**：記憶體分區 Q1 的 SM 側別步驟縮短版，約 0.1 s。
  1. SM A（smid 0）在 512 MB pool 的 NSM×64 個隨機 4 KB chunk 上量 DRAM 冷的 `ld.global.cg` 延遲（3 條 line 取最小）。先寫 256 MB 把 pool 擠出 L2。用 Otsu 分近／遠，gap_A＝遠中位數−近中位數。
  2. 每顆 SM 用另外 3 條 line 量自己分到的 64 個 chunk。gap_s＝它在 A 判為遠的 chunk 上的中位數−在 A 判為近的 chunk 上的中位數。>0 表示和 A 同側。|gap_s| < 0.25 gap_A 算模糊。
  3. 和 yld_g2b.py 用的表比對（A 所在側＝表的側 0）。
- kernel `k_side_lat` 照抄 yld_k.cu 的 `k_mp_lat`，舊檔不動。登入節點 nvcc 編譯通過。
- **過關（寫死）**：gap_A ≥ 50 cycles、模糊 SM ≤ 2、和表一致的 SM ≥ 130／132。
- **使用規則**：之後任何用部分 SM 的 job（green context、SM 遮罩），開頭先跑 `side_check()`，結果寫進 jsonl。
  - 不過關時，該 job 的擺放結論（側別、(f)）一律標「側別未驗證」。
  - 若擺放是該 job 的主問題，就停。
- G2b 的 (f) 在補做這個驗證之前，維持「只在 hgpn025 觀察到」。

## BWA G2c（2026-12-05 登記，使用者核可；`jobs/yk18.job.sh`，`src/pd/yld_g2c.py`（setup 照抄 yld_g2b.py，舊檔不動），控制器 `src/pd/bwa_ctrl2.py`，側別 `src/pd/yld_side.py`，分析 `src/pd/yld_g2c_an.py`）

**問題**：回放推薦的方案 (b)，在 GPU 上能不能重現等權重的收益，而且下限 0 格不過？pmoe 在 Dhi 下的弱點有多大？逐節點側別驗證的結果如何，hgpn025 的擺放效應能不能重現？

**設計（寫死）**
- **part 是一個設定**：受害者 graph 送到 S_Dg（組 0–4），施壓者送到 S_Pg（組 5–15；串流用 inf@P92，pmoe 用 pm@92）。
  - 受害者換 stream 時，新 stream 先等舊 stream 上最後一個受害者 event，所以 graph 不會重疊。施壓者也一樣。
  - T_v 一律用整卡單跑當分母。
- **臂**
  - **v51L**：v5.1、G2b 的依 T_v 排序加長梯子，沒有 part。
  - **b**：`ES5(origin=o)`。低側是 SM 軸（pmoe：pm@92、pm@64s、pm@40、part；串流：part），高側是頻寬軸（cap，串流最後接 Y）。
  - 權重 eq、Dhi、fb；每格 2 s；6 對 × 2 rep。
  - 固定臂：加長梯子每一階＋pm@64c＋part，各 0.6 s。互搶前後各 2 s。
- **判準**：同 G2b。過關條件是 gain ≥ −max(nf, ε)，ε 0.0005。保留率主報對「加長梯子＋part」的 oracle。
- **和回放比對**：b 在 eq 的回放預測是 s8x4｜pmoe +8.0%、v6｜串流 +5.1%、moe｜串流 +5.7%、moe｜pmoe +3.7%，下限 0／48。
  - 「重現」的定義：GPU 上 b 在這 4 對 eq 的收益，至少是回放預測的一半，而且 0 格不過。
- **側別驗證**：開頭跑 `side_check()`。過關條件見「逐節點側別驗證」。
  - 不過關時其餘照跑，但擺放 (f) 結論標「側別未驗證」。
  - 會另外報 (f)（pm@64c 減 pm@64s），看是否重現 hgpn025 的 s8x4 −0.16。
- **停止條件**（smoke 就檢查）
  - G2b 的 1–5 照舊。
  - **stream 切換檢查**：s8x4｜串流與 moe｜pmoe 各跑 0.3 s 的「每窗在互搶和 part 間切換」，要切換 ≥ 5 次，而且連續兩個受害者 graph、連續兩個施壓者 chunk 都不重疊（gap ≥ −5 µs）。不過就 `exit 9`。
  - 閘門、0x88、GEMM 健康檢查照舊。
- **SU**
  - smoke `BW_SMOKE=1`、`--time 00:03:00`，預期約 0.35、最壞 0.5。
  - 正式 python 預算 370 s、`--time 00:09:00`，預期約 1.1、最壞 1.5。
  - 合計最壞 2.0。

### G2c 結果（2026-12-05；smoke 971663 hgpn025 1:49，正式 971669 hgpn005 6:09；合計約 1.33 SU）
- **停止條件全過**【已證】
  - 閘門 −0.0%。
  - 側別驗證 ok（gap_A 181、模糊 0、132/132 一致、side0 66 個）。
  - stream 切換檢查兩對各切換 28 次，最小 gap：受害者 +2.0 µs、施壓者 +2.3 µs。
  - 72 格控制器跑完 6 對 × 2 rep × 6 格。
- **b 是否重現回放（eq，2 rep 平均）**【已證】：重現了。4 對都 ≥ 回放預測的一半，b 的 36 格 0 格不過。

  | 對 | GPU 實測 | 回放預測 | oracle |
  |--|--|--|--|
  | s8x4｜pmoe | +6.60% | +8.0 | +12.1 |
  | v6｜串流 | +5.46% | +5.1 | +7.0 |
  | moe｜串流 | +5.61% | +5.7 | +7.0 |
  | moe｜pmoe | +5.31% | +3.7 | +5.5 |

  - 同條件下 v51L 是 +0.11、+1.59、−0.10、+0.00（moe｜pmoe 1 格不過）。
- **Dhi 下 pmoe 的弱點**【已證】：方向和回放一致，大小也接近。b 在 Dhi 的保留率約 0.6–0.7，v51L 約 0.9。

  | 對 | b | v51L | oracle |
  |--|--|--|--|
  | s8x4｜pmoe | +39.2% | +54.5 | +58.4 |
  | moe｜pmoe | +41.8% | +65.5 | +70.9 |
  | v6｜pmoe | +1.9% | +4.5 | |

  - Dhi 串流兩者相當（b 低 0.7–4 pp）。
  - 【推論】原因同回放：跳躍規則只跳到 n−1（頻寬軸末端），pmoe 的 cap 階走得太慢。
- **fb**
  - b 勝 s8x4｜pmoe（+6.0 對 +1.0）和 moe｜串流（+9.1 對 +0.4）。
  - b 輸 v6｜串流（+4.0 對 +8.8）。
  - 兩者保留率都低（≤ 0.4），回授權重還有很大空間。
- **擺放 (f)**【已證，側別驗證通過】：hgpn005 重現了 hgpn025 的效應。
  - s8x4 的 T_v：spread 0.721 → conc 0.558（d −0.163），J_eq −0.073。
  - v6 的 J_eq −0.037；moe 約 0（+0.003）。
  - 兩個 rep 一致（0.722／0.558、0.721／0.559）。
  - 所以 hgpn025 的效應不是單一節點的現象。G2b 時 hgpn003 smoke 沒看到，可能只是因為 smoke 的臂太短。
- **建議**【推論】
  - b 當作 eq／fb 的預設。
  - 補 Dhi pmoe：讓跳躍落點依權重方向選軸端（Dhi 時跳到 SM 軸以外的頻寬端最深階，或加一個從 origin 直接到 n−1 的 cap 中段）。下一輪先用回放驗證，不必上 GPU。

## BWA Dhi pmoe 回放（2026-12-05，0 SU；`src/pd/bwa_g2c_replay.py`，控制器選項 `src/pd/bwa_ctrl3.py`（ES6），舊檔不動；輸出 `results/yld/bwa_g2c_replay/replay{,_long}.txt`）

**真值**：971569＋971669 的固定階，每對 4 份；雜訊＋漂移＝同對同 rep 的兩條互搶 trace，做法同 G2b 回放。
- 校準：b 在 971669 上回放和 GPU 的比較（回放｜GPU）。
  - eq：s8x4｜pmoe +8.3｜+6.6、v6｜串流 +5.5｜+5.5、moe｜串流 +5.5｜+5.6、moe｜pmoe +4.0｜+5.3。
  - Dhi：pmoe 三對 +39.2｜+39.2、−0.1｜+1.9、+39.0｜+41.8，串流三對差 ≤ 0.6 pp。
  - fb：s8x4｜pmoe +2.6｜+6.0，其餘差 ≤ 0.5 pp。
  - 結論：回放可以拿來比較方案。
- `ES6(jt end, alt off)` 和 ES5 在有權重切換的 trace 上決策逐窗相同。

**弱點的機制**【已證，固定階表】
- Dhi 下 pmoe 的最佳階是 pm@40（SM 軸）：s8x4 J_Dhi 0.85、moe 0.98、v6 0.98。
- 但 (b) 梯子 SM 軸的末端是 part，part 在 Dhi 很弱（s8x4 0.74、moe 0.55、v6 0.66）。
- jump 落到 n−1，也就是 pm40（頻寬軸末端），只有 0.77／0.81／0.95。之後要從 n−1 一路走回 SM 軸，在 200 窗內走不到（收斂 never）。

**比較**：4 份真值的平均。r＝對全部設定 oracle 的保留率，f＝下限不過格數，c＝收斂窗口中位數；括號內是 4 條 trace 的長回合。

| 方案 | 多了什麼 | eq r | Dhi r | fb r | 全部 r | 不過 | s8x4｜pmoe Dhi | moe｜pmoe Dhi | v6｜pmoe Dhi | Dhi c |
|--|--|--|--|--|--|--|--|--|--|--|
| v51L（參考） | — | 0.14（0.33） | 0.88（0.96） | 0.06 | 0.23（0.36） | 5（4） | +54.1% | +67.8% | +3.3% | 12 |
| b | — | 0.79（0.93） | 0.74（0.83） | 0.15 | 0.56（0.71） | 1（5） | +38.9% | +39.0% | +0.2% | never |
| (1) j1：b 梯子＋先驗選端 | 1 條規則＋先驗表 | 同 b | 同 b | 同 b | 同 b | 同 b | +38.9% | +39.0% | +0.2% | never |
| (1) j1s：SM 軸重排＋先驗選端 | 1 條規則＋先驗表 | 0.74（0.92） | 0.87（0.96） | 0.21 | 0.69（0.90） | 1（2） | +53.8% | +67.6% | +3.3% | 13 |
| (2a) s：SM 軸重排（part 貼互搶） | 0 | 0.74 | 0.74 | 0.21 | 0.66（0.79） | 1（2） | +38.9% | +39.0% | +0.1% | never |
| (2b) sw：兩軸互換 | 0 | 0.73（0.91） | 0.87（0.96） | 0.19 | 0.66（0.89） | 1（2） | +53.8% | +67.6% | +3.3% | 13 |
| **(2c) end：頻寬軸末端接 pm@40** | **0** | **0.79（0.93）** | **0.87（0.96）** | 0.16 | **0.79（0.93）** | 1（5） | +53.2% | +64.0% | +3.3% | 13 |
| (3) alt：b 梯子＋失敗試另一端 | 1 條規則 | 同 b | 0.74 | 0.15 | 0.55 | 1（5） | +39.0% | +38.3% | −0.1% | never |
| (3) alts：SM 軸重排＋失敗試另一端 | 1 條規則 | 0.74 | 0.86 | 0.21 | 0.69（0.90） | 1（2） | +52.7% | +65.5% | +3.1% | 24 |

- **(1) 和 (3) 在 b 梯子上完全沒有作用**【已證】。另一端是 part，先驗判它比 pm40 差，所以不選；試了也是失敗。要先把 SM 軸重排到末端是 pm@40 才有用，而這時起作用的其實是梯子。
- **(2a) 單獨重排沒修到 Dhi**，因為 jump 仍落在 pm40。另外 part 貼著互搶，讓 moe｜pmoe 的 eq 從 +3.8% 掉到 +2.4%。
- **(2b) 互換軸**修到 Dhi，但 eq 變差：s8x4｜pmoe +6.6%（b +8.1%）、moe｜pmoe +2.0%（b +3.8%），收斂 38～48 窗。
- **(2c) end** 修到 Dhi，eq 不輸 b（s8x4｜pmoe +9.3%，長回合 +11.2%；moe｜pmoe +3.8%），fb s8x4｜pmoe +12.4%（b +2.5%）。
  - 弱點：fb v6｜pmoe 仍是 −0.1%（oracle +15.3%）。(2a)／j1s 有 +5.3%，因為 part 貼著互搶。
- **下限**【已證，回放】：所有方案的「不過」都在 oracle≈0 的兩格（s8x4｜串流 eq、v6｜pmoe eq／fb），損失 −0.05%，雜訊底 0.03～0.05%，剛好在 ε 邊上。b 和 v51L 也一樣，不是新方案造成的。這兩格在 GPU 971669 上 b 是 0 格不過。
- **推薦 (2c)**：不加任何控制器規則。梯子的建構約定改成「jump 端（n−1）＝所有設定中受害者保護最強的那一階（固定量測 T_v 最高）」，也就是把 pm@40 從 SM 軸搬到頻寬軸末端。
  - 這和 G2b 的 v51L 依 T_v 排序、使末端＝T_v 最高是同一個想法，只是保留了互搶兩側的軸結構。
  - 串流的梯子不變，因為 Y 已經是串流的保護最強階。
- 【推論】fb 的低保留率（0.15～0.2）是剩下最大的缺口，和 jump 無關。fb 權重在窗口間漂移，wtol 0.25 讓控制器常重置。下一步看這裡。

## BWA fb 診斷（2026-12-05，0 SU；`src/pd/bwa_fb_replay.py`、`src/pd/bwa_fb_jump_replay.py`；輸出 `results/yld/bwa_g2c_replay/fb_replay.txt`、`fb_jump_replay{,_long}.txt`）

**(1) 971669 fb 格的窗口紀錄**【已證】
- 每 198 窗因權重變動（wtol 0.25）重置的次數：b 0～12，v51L 1～12。v6｜pmoe 1、v6｜串流（b）0。
- 每段走 0.4～17 步（中位約 3～4）。
- w_v 範圍 0.56～1.9，變異係數 0.03～0.21。
- **關鍵**：每個窗口的 **w_v·T_v＝0.500**，各格平均 0.500～0.520，標準差 0.001～0.10。
  - 原因：fb 權重 w_v＝L_v／SLO＝(alone／T_v)／(SLO_X·alone)＝1／(SLO_X·T_v)，所以對任何設定 w_v·T_v 都恆等於 1／SLO_X。
  - 結果：控制器用即時權重爬的 J＝0.5＋w_l·T_l，**受害者那一項不隨設定變化**，保護受害者永遠拿不到分。
  - 重置頻率是次要的。

**(2) 量尺**【已證，讀碼】
- G2／G2b／G2c 的分析和回放，對控制器臂與固定階**都用同一組固定權重**：互搶狀態的 (1／(SLO_X·T_v,cont), 1)，整段不變。
- 所以 oracle（最佳固定階）和控制器收益是可比的，量尺本身一致。
- 問題在**控制器吃的權重和量尺不是同一個**。控制器吃的是依賴自身動作的即時權重。
  - 若改用「自洽」量尺（每個設定用它自己狀態下的權重），J_r＝0.5＋T_l,r，最佳永遠是 T_l 最高的互搶，fb 根本沒有收益可言。
- 【推論】serving 的語意是「受害者在不受控（互搶）時離 SLO 多近」，也就是反事實的急迫度。互搶狀態權重是對的量尺，控制器應該吃同一個量。
  - 這是定義選擇，請使用者確認。

**(3) 權重餵入方式比較**：(2c) 梯子，回放 4 份真值。fb 欄是保留率（中位／平均），括號內是長回合。

| 餵入 | 多／少的規則 | fb | 不過 | 說明 |
|--|--|--|--|--|
| live（GPU 現行） | — | 0.16／0.25（0.16） | 0（2） | |
| noreset（不重置、即時權重當係數） | 少 1 條 | 0.07／0.10 | 0 | 更差：完全沒有受害者項 |
| ema 0.05 | ＋1 濾波 | 0.23／0.30 | 2 | EMA 讓權重暫時偏離自洽點才有用 |
| wtol 0.5 | 參數 | 0.06／0.22 | 0 | |
| wtol 1.0 | 參數 | 0.36／0.42 | 4（最差 −0.62%） | 權重凍結在舊值，靠運氣 |
| **origw：權重只在互搶窗口更新（暖啟動）** | 換掉餵入定義 | **0.47／0.44（0.64）** | 0（1，ε 邊緣） | 控制器吃的＝量尺 |
| **origw_nr：同上＋不因權重變動重置** | **少 1 條（wtol 重置）** | 0.46／0.44（0.64） | 0（1） | 和 origw 逐格相同 |
| origw＋jump 門檻 1.5 | 參數 | 0.58（0.91） | 0（1） | |
| origw＋jump 門檻 1.2 | 參數 | **0.78／0.68（0.93／0.77）** | 0（1） | s8x4｜串流 +25.2%、v6｜串流 +19.6%、moe｜串流 +26.8%（oracle +28.8／+22.7／+35.1） |

- eq 和 Dhi 不受餵入方式或 jump 門檻（3→1.2）影響：eq 0.79（長 0.93）、Dhi 0.87（長 0.96），逐格相同。eq 的長回合不過 3 格，都是既有的 ε 邊緣格。
- 為什麼 jump 門檻有用：fb 的權重比 w_v／w_l 在 1.1～1.6，串流三對的 fb 最佳是 Y（n−1）。中間的 cap 不單峰（v6 c2500 +13%、Y +22.6%），一階一階走會卡在局部最佳，jump 直接跳到 Y。
- 未暖啟動時第一窗權重是種子值 1.43（va／0.35），門檻 1.5 永遠觸發不到。所以暖啟動是必要的（serving 本來就知道上一刻的延遲）。
- 【推論，同資料調參】門檻 1.2 是在這份資料上選的，有過擬合風險。比較有原則的說法是「門檻只要 >1，eq 就不受影響」，1.2 是離 eq 最近的保守值。上 GPU 再定。
- 剩下的缺口：v6｜pmoe fb 仍是 0（最佳是梯子最低端的 part，+15%；w_v 0.57，被模型閘門 w_v·β < w_l／2 擋住或走不到）。moe｜pmoe 0.7～0.9。
- **建議**：fb 權重改為「只在互搶窗口更新」，同時拿掉 wtol 重置。規則數減 1，fb 中位保留率 0.16 → 0.46（長 0.64）。jump 門檻 3 → 1.2 只是參數，可再到 0.78（長 0.93），建議連同 (2c) 一起上 GPU 驗證。

## BWA 最終版消融（2026-12-05，0 SU；`src/pd/bwa_final_ablate.py`；輸出 `results/yld/bwa_g2c_replay/final_ablate{,_long}.txt`）

**背景**：使用者確認權重定義 (A)：只在互搶窗口更新、暖啟動、拿掉 wtol 重置。舊的 fb 權重下 J≡0.5＋T_l，v6｜pmoe fb 那格在舊權重下探索必虧，而這格推動過好幾個決定。
- **lag 的唯一證據就是這格**【已證，971170 ybw_an】：v5（無 lag）在 12-05 判準下唯一不過的格是 v6｜pmoe fb（−0.06%，雜訊底 0.05%）。
- **lossmem 另有非 fb 的證據**：v5-lossmem 在 moe｜串流 Phi 不過（−0.59%，雜訊底 0.48%），v6｜pmoe eq 也不過。

**基準**＝(2c) 梯子＋(A) 權重＋jump 1.2（同資料選的參數）＋ε 0.0005＋v5.1 其餘規則。
- 回放 4 份真值 × eq／Dhi／fb，另加 Phi＝(0.2, 1.0) 只用來判模型閘門。
- 判準：每格 gain ≥ −max(nf, 0.0005)。
- 規則：拿掉後下限不破、保留率掉 < 0.02 就砍；新增則要 ≥ +0.02 且不破下限。

| 變體 | 全部 r（短／長） | eq | Dhi | fb | 不過格數 eq/Dhi/fb/Phi（短；長） | 判定 |
|--|--|--|--|--|--|--|
| 基準 | 0.83／0.95 | 0.79 | 0.87 | 0.78 | 1/0/0/0；3/0/1/0 | |
| −lossmem | 0.83／0.95 | 0.79 | 0.87 | 0.78 | 2/0/1/0；4/0/0/0 | 多破（v6｜pmoe eq、fb −0.06%）→ **保留**（不翻盤） |
| −lag | 0.83／0.95 | 0.80 | 0.88 | 0.79 | 3/0/1/0；6/0/3/0 | 多破 → **保留**；修正權重後仍有非 fb 證據（s8x4｜串流 eq、v6｜pmoe eq） |
| ε 0.001 | 0.83／0.95 | 0.79 | 0.87 | 0.78 | 7/0/3/0；6/0/3/0 | 多破 → **維持 0.0005**（不翻盤） |
| **＋SPRT h＝6σ** | **0.90／0.97** | 0.87 | 0.93 | 0.90 | **0/0/0/0；1/0/1/0** | 保留率 +0.07 且下限更好 → **採用（翻盤）** |
| ＋Rprop | 0.45／0.52 | 0.21 | 0.58 | 0.51 | 2/0/0/0；4/0/1/0 | 掉 0.38 → 不採用（不翻盤） |
| ＋cool | 0.85／0.96 | 0.79 | 0.89 | 0.81 | 1/0/0/0；3/0/1/0 | +0.02／+0.01，邊緣 → 不加 |
| −backoff | 0.47／0.47 | 0.21 | 0.58 | 0.49 | 0/0/0/0；3/0/1/0 | 掉 0.36 → 保留 |
| −gate | 0.83／0.95 | 0.79 | 0.87 | 0.78 | 1/0/0/**8**；3/0/1/**2** | Phi 破 8 格 → 保留 |
| 以 SPRT 為基準 −lossmem | 0.90／0.97 | | | | 2/0/1/0；1/0/0/0 | 短回合多破 → 保留 |
| 以 SPRT 為基準 −lag | 0.91／0.97 | | | | 2/0/1/0；2/0/3/0 | 多破 → 保留 |
| 以 SPRT 為基準 ＋cool | 0.92／0.98 | | | | 0/0/0/0；1/0/1/0 | +0.02／+0.01 → 不加 |
| b（GPU 現行） | 0.56／0.71 | 0.79 | 0.74 | 0.15 | 1/0/0/0；3/0/2/0 | |
| Beaver（(A) 權重） | 1.00（只計 Dhi、fb 有收益的格）／— | 0.28 | 1.00 | 0.83（長 0.83） | **10**/0/0/0 | eq 傷到 −1.1～−7.5%；fb 短回合比基準高、長回合比基準低（0.83 對 0.93） |
| Beaver（即時權重） | | 0.28 | 1.00 | 0.27 | 10/0/3/0 | |

- 所有基準和 SPRT 版的「不過」都是 ε 邊緣格（−0.05～−0.06%，雜訊底 0.03～0.05%），出在 oracle≈0 的 s8x4｜串流 eq 和 v6｜pmoe eq／fb。
- 【推論】SPRT 以前沒採用，是因為「假接受讓下限變邊緣」（舊權重、舊梯子下的回放）。在 (2c)＋(A) 下它不再傷下限，收斂也更快（eq／Dhi 11／10 窗，原本 13／13）。

## BWA G2d（2026-12-05 登記，使用者核可；`jobs/yk19.job.sh`，`src/pd/yld_g2d.py`（照抄 yld_g2c.py，舊檔不動），分析 `src/pd/yld_g2d_an.py`）

**問題**：最終版在 GPU 上是否勝過現行 b，以及 eq 有沒有格受傷（jump 1.2 是同資料選的參數）？

**設計（寫死）**
- 臂（6 對 × 2 rep）：
  - **final**：ES5（不因權重變動重置），(2c) 梯子，jump 1.2，SPRT h＝6σ（pmax 8），fb 用 (A) 權重。暖啟動值＝同對同 rep 第一段互搶的受害者 chunk 時間平均。
  - **b**：G2c 原樣（即時 fb 權重、wtol 0.25、jump 3）。
  - **beaverA**：Beaver 用 T_v 排序的加長梯子＋(A) 權重，只跑 fb。它在 eq／Dhi 的設定是固定的（梯子最後一階），由固定臂計分。
- 權重 eq、Dhi、fb，每格 2 s。固定臂與互搶前後同 G2c。開頭跑側別驗證。
- 量尺同 G2c：fb 一律用互搶狀態的權重計分。

**回放預測**（短回合中位保留率）：final eq 0.87、Dhi 0.93、fb 0.90；b 0.79、0.74、0.15。

**判讀**
- (i) final 對 b 的各權重保留率與下限。
- (ii) **eq 受傷**：final 在任一對的 eq 收益比 b 低超過該格雜訊底，或不過下限，就回報（jump 1.2 標「同資料選的參數」）。
- (iii) beaverA 的 fb。

**停止條件**（smoke 就檢查）
- G2c 的全部照舊：閘門、側別、stream 切換、Y 閘、0x88、GEMM。
- (A) 權重只能在乾淨的互搶窗口之後改變：`a_viol` > 0 就 `exit 9`。

**SU**
- 編譯改用 md5 快取：smoke 編譯，正式跑重用。
- smoke `--time 00:02:30`：預期約 0.32，最壞 0.42。
- 正式 `--time 00:06:30`、python 預算 300 s：預期約 0.95，最壞 1.08。
- 合計最壞 1.5。

### G2d 結果（2026-12-05；smoke 971732 hgpn003 1:56，正式 971754 hgpn012 5:37；合計約 1.26 SU）
- **停止條件全過**【已證】：閘門 −0.0%～+0.0%，stream 切換 28 次無重疊，所有 (A) 權重格的 `a_viol`＝0，12 個 pair-rep 全部跑完。
- **側別驗證**
  - hgpn012：通過，132/132。擺放 (f) 第三個節點重現：s8x4 T_v 0.720 → 0.557、J_eq −0.072；v6 −0.037；moe ≈ 0。
  - **hgpn003（smoke）不過**：gap_A 179、0 個模糊，分界很乾淨，但只有 68/132 和表格一致。這個節點的 SM→L2 側別對應和 hgpn025／005／012 不同。
  - 【推論】這解釋了 G2b 時 hgpn003 smoke 為什麼看不到擺放效應：那裡的「集中」其實不是同一側。側別表不能假設所有節點相同，逐節點驗證有必要。
- **final 對 b**（2 rep 平均；r＝對全部設定 oracle 的保留率；36 格中 final 0 格不過、b 1 格不過）【已證】

  | 對 | eq final／b | Dhi final／b | fb final／b／beaverA | fb oracle |
  |--|--|--|--|--|
  | s8x4｜串流 | −0.02%／−0.07% | +108.9%／+101.5% | +26.7%／+1.3%／+28.7% | +28.8% |
  | s8x4｜pmoe | **+5.11%／+9.36%** | +55.4%／+39.9% | +13.1%／+3.9%／+10.2% | +15.0% |
  | v6｜串流 | +6.19%／+5.60% | +97.0%／+90.5% | +20.9%／+4.4%／+22.7% | +22.9% |
  | v6｜pmoe | −0.03%／−0.04% | +4.75%／+1.94% | −0.02%／−0.04%／+0.02% | +14.3% |
  | moe｜串流 | +6.29%／+5.67% | +110.2%／+98.3% | +31.7%／+9.5%／+35.3% | +35.3% |
  | moe｜pmoe | +5.87%／+5.53% | +68.9%／+42.2% | +10.3%／+1.0%／+8.2% | +10.5% |

  - 保留率（final）：eq 0.43～1.08，Dhi 0.91～1.06，fb 0.88～0.99（v6｜pmoe 除外）。回放預測是 eq 0.87、Dhi 0.93、fb 0.90；Dhi 和 fb 重現。
  - b 的 fb 保留率只有 0.05～0.27。
- **eq 受傷：s8x4｜pmoe**【已證，觸發預先登記的回報條件】
  - rep 0：final −0.11%，b +9.42%。rep 1：final +10.33%，b +9.29%。
  - 機制（rep 0 窗口紀錄）：
    - 前 9 窗在互搶上。第一個探測 pm@92 在第 1 窗就被預算中止：剛開始 B≈ε·J，J 0.984 對互搶 0.986，B<0。
    - 失敗後方向翻到高側 pm85，6 窗後又中止。B 掉到約 −0.06，以每窗 ε·J 的速度要 120 多窗才回正，於是在互搶停了 169 窗。共 3 次中止；rep 1 和 b 都是 0 次。
  - **不是 jump 1.2 造成的**：eq 權重比 1，jump 不觸發。**也不是 SPRT 的判定**：三次都是預算中止。
  - 【推論】這是「開場預算≈0」時的隨機中止連鎖，只有 1/4 趟，n 太小，看不出 final 是否比 b 容易發生。回放的 lag 模型（0.3 混合）沒有產生這種連鎖。
- **beaverA（(A) 權重）**
  - fb 在串流三對打平或略勝 final（+28.7／+22.7／+35.3，對 +26.7／+20.9／+31.7）；在 pmoe 輸（+10.2／+8.2，對 +13.1／+10.3）。
  - eq 有 5 格不過（s8x4｜串流 −3.75%、v6｜pmoe −7.32%）。
  - 舊的即時權重下 Beaver 的 fb 看起來弱，是同一個權重錯誤造成的。
- **v6｜pmoe fb** 在 (A) 下 oracle 是 +14.3%（part），所有臂都沒拿到。這格從「互搶最佳、探索必虧」變成真正的缺口。

**舊決定的翻盤情況**（是否受錯誤 fb 權重影響）
| 決定 | 原證據 | (A) 下 | 結論 |
|--|--|--|--|
| ε 0.001 → 0.0005 | v6｜pmoe fb 等 ε 邊緣格 | 回放 ε 0.001 仍多破 6～9 格（eq 和 fb 都有） | 不翻盤 |
| cool 砍掉 | 回放保留率差 ≤ 0.005 | ＋cool 只有 +0.01～0.02 | 不翻盤（仍不加） |
| lossmem 保留 | 971170 三格：moe｜串流 Phi、v6｜pmoe eq、v6｜pmoe fb | 回放拿掉多破 eq／fb 格；Phi 那格不是 fb | 不翻盤，但證據裡的 fb 格作廢 |
| lag 保留 | **唯一的 GPU 證據就是 v6｜pmoe fb（971170）** | 回放拿掉後在 eq（s8x4｜串流、v6｜pmoe）和 fb 都多破 | 不翻盤，但 GPU 證據作廢，現在只剩回放的 ε 邊緣證據 |
| SPRT 不採用 | 「假接受讓下限變邊緣」 | 回放保留率 +0.07、下限更好；GPU 0/36 格不過 | **翻盤：採用** |
| Rprop 不採用 | 跨不過坑 | 保留率 −0.38 | 不翻盤 |
| wtol 重置 | — | 被 (A) 取代 | **砍掉** |
| Beaver 在 fb 弱 | 即時權重 | (A) 下串流 fb ≈ oracle | **翻盤**（對照的結論要改寫） |

## BWA 開場中止連鎖（2026-12-05，0 SU；`src/pd/bwa_trans_replay.py`，控制器選項 `src/pd/bwa_ctrl4.py`（ES7）；輸出 `results/yld/bwa_g2c_replay/trans_replay.txt`）

**換階暫態**【已證，971754 所有控制器臂中的換階，n＝1421／1088／927】
- 換階後第 1 窗：混入舊設定 λ＝0.28（T_v）／0.29（T_l），舊回放用 0.3，相近。但殘差標準差是穩態的 4.6 倍（J_eq 0.039 對 0.0084），平均 −0.004。
- 第 2、3 窗：λ≈0，殘差約 2 倍、1.5 倍。
- 舊回放沒有這個額外雜訊，所以重現不出連鎖。
- 新模型：第 1～3 窗 = 互搶 trace＋新階差＋λ·(舊−新)＋自助抽樣的額外殘差。真值加入 971754，每對 6 份，每條 trace 8 次抽樣。

**結果**（保留率取中位；下限不過率＝不過的趟次比例；連鎖率＝收益低於 oracle 一半的趟次比例，只計 oracle > 2% 的格）

| 變體 | eq | Dhi | fb | 全部（中位／平均） | 下限不過率 eq/Dhi/Phi/fb | 連鎖率 eq/Dhi/fb | s8x4｜pmoe eq 連鎖率 |
|--|--|--|--|--|--|--|--|
| final（舊暫態模型） | 0.87 | 0.93 | 0.91 | 0.91／0.83 | 1.4/0/0/0% | 4.2/1.4/16.7% | 8.3% |
| **final（GPU 暫態）** | 0.87 | 0.93 | 0.90 | 0.90／0.78 | 11.8/0.2/0/6.9% | 18.2/4.9/19.8% | **32.3%** |
| (a) 開場累積 ⌈margin／ε⌉ 窗 | 0.76 | 0.82 | 0.79 | 0.79／0.68 | 9.5/0.2/0/5.4% | 16.4/6.1/21.7% | 30.2% |
| (b) 探測中不因 B<0 中止（SPRT 決定） | 0.87 | 0.93 | 0.90 | 0.90／0.81 | **17.0**/0.2/0/**9.9**% | 7.6/2.8/18.4% | **5.2%** |
| (b2) 探測中只在 B < −h 時中止 | 0.87 | 0.93 | 0.90 | 0.90／0.81 | 17.5/0.2/0/9.9% | 7.6/2.8/18.6% | 5.2% |

- **連鎖重現了**：GPU 暫態下 s8x4｜pmoe eq 有 32% 的趟次掉到 oracle 一半以下，平均 +7.1%（舊模型 +10.0%）。GPU 上是 1/2 rep。
- **(a) 無效而且有害**：開場要累積約 30 窗，保留率 −0.11，連鎖率幾乎不變（30%）。原因是連鎖的成本主要來自第二次（失敗後翻向）的探測，不在開場。
- **(b) 修好連鎖**：s8x4｜pmoe eq 平均 +9.8%，連鎖率 32% → 5%，平均保留率 +0.03，而且少一條規則（中止併入 R1 的 SPRT）。
  - 代價：oracle≈0 的格（s8x4｜串流 eq、v6｜pmoe eq／fb）下限不過率上升，eq 11.8% → 17%、fb 6.9% → 9.9%。最差損失和 final 相近（−0.22～−0.35% 對 −0.26～−0.33%）。
- 【推論】GPU 暫態模型在下限上偏悲觀：同一模型下 final 的 s8x4｜串流 eq 有 42% 不過，GPU 上 final 是 0/2（−0.02%）。下限不過率的絕對值不可信，只能比較相對差。
- **建議**：(b) 是候選，因為規則更少、收益更高。但它用下限換收益，而下限是使用者的硬約束，所以**不直接採用**。若要上 GPU，以 oracle≈0 的三格為主，量 (b) 的實際下限。

## BWA v6｜pmoe fb 缺口（2026-12-05，0 SU；分析 971754 窗口紀錄＋`src/pd/bwa_v6fb_replay.py`，候選 C2 的控制器 `src/pd/bwa_ctrl5.py`（ES8）；輸出 `results/yld/bwa_g2c_replay/v6fb_replay.txt`）

**為什麼走不到 part**【已證，971754】

| 因素 | 狀況 | 是否卡住 |
|--|--|--|
| 權重比 | (A) 下 w_v＝0.566、w_l＝1，r＝0.57 | 過模型閘門（> 0.5），但遠低於 jump 門檻 1.2；而且 R3 的 jump 只往受害者保護端（n−1） |
| 梯子位置 | (2c) 梯子 [part, pm@64s, pm@92, **pmoe**, pm85…]。fb J 相對互搶：part +14.5%、pm@64s −11.2%、pm@92 −5.2%、pm85 −4.3% | **主因**：互搶是嚴格局部最佳，part 在 3 步外，中間是谷底。只接受上坡的爬坡過不去 |
| 預算 | 兩次探測（pm@92、pm85）都在第 1 窗被中止。每次 B 掉約 0.036，以每窗 ε·J 回補要約 150 窗（實測停 148～169 窗） | 放大：每次失敗的冷卻約 1.5 s |
| Beaver | w_v < w_l，停在互搶；它的梯子沒有 part | — |

**最小修法候選**（回放，GPU 暫態模型，6 份真值 × 8 次抽樣；分析用，未採用）

| 候選 | 改什麼 | v6｜pmoe fb（oracle +14.9%） | 走到 part | 其他格 | 下限不過率 fb |
|--|--|--|--|--|--|
| final | — | +0.03% | 1% | — | 7.8% |
| C1 只改梯子 | part 移到互搶旁 [pm@64s, pm@92, part, pmoe, …] | +11.8% | 100% | **moe｜pmoe eq +3.84 → +1.70、fb +8.31 → +3.26** | 1.0% |
| **C2 R3 對稱** | w_l ≥ 1.2·w_v·β 時，第一步跳到 index 0（對施壓者最有利的一端；(2c) 梯子已是 part） | **+12.4%** | 100% | **逐格不變** | **0.5%** |
| C1＋C2 | 兩者都做 | +0.2% | 9% | 同 C1 | 9.7% |

- **C2 沒有新增規則**，只是把 R3 的分段函數補成對稱：原本 r ≥ 1.2 → n−1；r ≤ 1/1.2 只「回互搶」，改成「跳 index 0」。另外需要一個梯子約定：index 0＝對施壓者最有利（T_l 最高）的設定，(2c) 梯子已經滿足。
- 限制：r < 1/2 時模型閘門先擋（在互搶不探），C2 不會觸發。v6｜pmoe 的 r＝0.57 剛好在閘門之上。
- 【推論】模型閘門的前提是「所有離開互搶的設定都犧牲施壓者」，但 part 對施壓者是加分的，這個前提不成立。若要涵蓋 r < 1/2，閘門要改成只擋「保護受害者方向」的探測，這部分沒有測。
- C1＋C2 互相抵消：C1 讓 index 0 變成 pm@64s，C2 就跳錯地方。兩者只能選一。

## BWA 側別生成擺放（2026-12-05，0 SU；`src/pd/yld_place.py`，harness `src/pd/yld_g2e.py`（照抄 yld_g2d.py，未上 GPU））

- **觀察**【已證，971732／971754 的側別圖】：兩個節點上 15 個 8-SM group 都是單側的（只有 group 15 混兩側），所以擺放可以用整個 group 為單位生成。
- **hgpn003**（側別和表格只有 68/132 一致）上，表格的 P64c 其實是 32/32 分散、P64s 也是 32/32。兩者沒有差別，這正是 G2b 時 hgpn003 smoke 看不到擺放效應的原因【已證，由側別圖直接算出】。
- **生成規則**：
  - P64s：每側各 n/2 個 group，GPC 盡量不重複（GPC 用表格的代理值，沒有逐節點驗證）。
  - P64c：同一側 n 個 group。選 group 較多的一側；平手時選不含 group 0 的一側。
  - dummy：取不在集合中的 group。
- 自我測試：在 hgpn012 上生成結果和固定表完全相同；在 hgpn003 上 P64c 變成 [2,3,4,6,9,10,11,13]（0/64），P64s 不變（32/32）。
- **harness（yld_g2e.py）**：
  - 側別檢查移到建立 green context 之前。
  - 可用判準（rc 0、gap_A ≥ 50、模糊 ≤ 2）不再要求和表格一致。可用時，SIDE0、P64s、P64c 都來自實測；不可用時退回固定表，並標「側別未驗證」。
  - 只做了編譯測試，還沒上 GPU。

## BWA G2f（2026-12-05 登記，使用者核可；`jobs/yk20.job.sh`，`src/pd/yld_g2f.py`（照抄 yld_g2e.py，舊檔不動），控制器 `src/pd/bwa_ctrl5.py`（ES8），擺放 `src/pd/yld_place.py`，分析 `src/pd/yld_g2f_an.py`）

**問題**
1. 側別生成擺放的 harness 第一次實跑。
2. C2（已採用）在 GPU 上的表現。
3. 候選 (b) 是否採用。

**臂**（兩臂都是 G2d final＋C2，也就是 ES8 jlow；梯子 (2c)；fb 用 (A) 權重）
- final：中止方式 B0（現行）。
- finalb：候選 (b)，探測中不因預算中止，只由 SPRT 決定。

**排程**
- rep 0～1：6 對 × {eq、Dhi、fb} × 兩臂。
- 之後的重點 rep 用完 python 預算為止（預算 490 s，預估再 4 個左右），只跑 s8x4｜串流 eq、v6｜pmoe eq、v6｜pmoe fb、s8x4｜pmoe eq × 兩臂。
- 預估重點格共約 6 rep（≥ 4）。
- 每個（對 × rep）區塊都有自己的固定臂和前後兩段互搶，同 G2b～G2d。

**預先登記判準（使用者訂）**
- 若 (b) 在三個 oracle≈0 格合計的下限不過次數 ≤ final＋1，**而且** s8x4｜pmoe eq 平均收益高於 final，就採用 (b)；否則不採用。
- 另報 s8x4｜pmoe eq 的連鎖率：收益 < oracle 的一半，只計 oracle > 2%。

**停止條件**（smoke 就檢查）
- G2d 的全部照舊。
- finalb 臂出現任何預算中止（aborts > 0）就 `exit 9`，因為它代表 (b) 沒接上。
- 擺放來源（measured 或 table）與 P64s／P64c 要列印出來。側別不可用時退回固定表、標「側別未驗證」，但不停。

**SU**
- 編譯快取沿用 yk19（.cu 沒改）。
- smoke `--time 00:02:30`（1 個完整 rep＋2 個重點 rep，短臂）：最壞 0.42。
- 正式 `--time 00:09:30`：預期約 1.5，最壞 1.58。
- 合計最壞 2.0。
- **G2f smoke 971785**（hgpn020，1:18）：
  - 側別可用，132/132；擺放來源 measured，P64s／P64c 和固定表相同，兩者是 32/32 對 0/64。
  - 閘門 −0.1%，切換檢查過，a_viol 都是 0。
  - **發現 bug**：ES8 不是 ES5 的子類別，extra 沒有收到 aborts，所以「finalb 有中止就停」的檢查實際上沒有作用。正式跑前已修正（`isinstance(ctrl, (ES41, ES5, ES8))`），只改記錄，不改控制行為。

## G3 M1：serving 限流碼的單卡 microbench（2026-12-05 登記；`jobs/yk21.job.sh`，`src/pyhook43/{vp_pace.cu,pace.py,mb_pace.py}`；使用者授權 ≤ 2 SU 直接做）

**設計轉向（相對 BWA_PLAN §7a 草案）**
- microbench 的 pmoe 頻寬軸（pm85／pm70／pm55／pm40）本來就是「每次 fused_moe 後睡一段」的工作週期，不是 kernel 內的 token bucket。
- 所以 serving 版不改 Triton 原始碼，改在 MoE 區塊前後各插一個 1-thread kernel：
  - `k_mark` 記錄 globaltimer。
  - `k_pace_rel` 睡 (now − mark) × f，f＝(1/duty − 1)，從 host-mapped 記憶體讀。
  - 效果：duty 和 prefill 大小無關，換階不用重新 capture。
- FA3 extend 用同一組 kernel（slot 1）。
- 另有絕對模式 `k_pace`：睡固定 ns，host 要先知道單次呼叫時間，留作對照。

**量什麼**（Qwen3-30B-A3B FP8 形狀，2048 token，24 次呼叫 capture 成一個 graph）
- **M1**：在 ∞（f＝0）時，B（＋pace）、C（＋mark＋pace_rel）相對 A（原版）的開銷。三者輪替，各 45 次，取中位數。
- **M2**：duty 0.85／0.70／0.55／0.40 的實際 duty（B、C）。另跑 C 在 512 token 的情況，驗證 duty 和大小無關。
- **M3**：eager 呼叫加 pace 的開銷。
- **M4**：graph 在 P92／P40 green-context stream 上 replay 的時間，對照整卡。

**預先登記判準**
- M1 的 C 開銷 ≤ 0.3%：serving 用單一 graph（∞ 階也帶 pace 節點）。
- M1 的 C 開銷 > 0.3%：∞ 階用原版 graph，限流階另外 capture 一份（BWA_PLAN §7a）。
- M2：各 duty 的誤差 ≤ 0.03（絕對值）才可以直接當梯子用；否則先校準。
- M4：P40 要明顯慢於整卡（> 1.5×）才算 green context 在 graph replay 下有效。

**流程與 SU**
- 同一個 job 裡先跑 smoke 階段，不過就 exit 8。
- `--time 00:06:00`，最壞 1.0 SU。

### BWA G2f 結果（971790，hgpn020，8:40；smoke 971785 1:18；合計 1.66 SU）
- **側別**：132/132 一致，擺放來源 measured，P64s [0..7]、P64c [1,2,3,7,8,9,10,14]。生成擺放的 harness 首次實跑正常。
- **健全性**：a_viol 0；finalb 預算中止 0 次（final 57 次）；沒有觸發任何停止條件。
- **rep 數**：重點格 6～7 rep（s8x4｜串流 eq 6，其餘三格 7），其他格 2 rep。
- **預先登記判準**（下限不過 ＝ 收益 < −max(nf, 0.0005)）

| 格 | final 不過 | finalb 不過 | final 平均（最差） | finalb 平均（最差） |
|--|--|--|--|--|
| s8x4｜串流 eq | 1/6 | 5/6 | −0.052%（−0.085%） | −0.059%（−0.079%） |
| v6｜pmoe eq | 1/7 | 2/7 | −0.036%（−0.078%） | −0.052%（−0.105%） |
| v6｜pmoe fb | 0/7 | 0/7 | +14.50%（+14.46%） | +14.50%（+14.39%） |
| 合計 | 2/20 | 7/20 | | |
| s8x4｜pmoe eq（連鎖） | 連鎖 1/7 | 連鎖 0/7 | +8.92% | +10.20% |

- **結論：(b) 不採用**。不過次數 7 > 2＋1；s8x4｜pmoe eq 的收益條件過了，但判準要兩者都過。
- **C2 在 GPU 上**：v6｜pmoe fb +14.50%（oracle +15.50%，保留率 0.94），7/7 趟跳到 part。其他格：eq 保留率 0.75～1.07，Dhi 0.93～1.08，fb 0.88～1.01。
- **注意**：final 在 oracle≈0 格有 2/20 不過，量級 −0.08%，是 ε（0.05%）的 1.7 倍以內。G2d 是 0/36，那時重點格只有 2 rep。這是 rep 加多後才看到的尾巴，不是 C2 造成的（s8x4｜串流 eq 的梯子 C2 不影響：串流 index 0 是 part，eq 權重下 R3 不觸發）。【推論】要在 serving 前決定：是否接受約 10% 趟次有 ≤ 0.1% 的小幅下限不過。
- **placement**：s8x4 的集中 vs 分散 J_eq 差 −0.073、v6 差 −0.040，同 G2d 方向。

### G3 M1 結果（971803，hgpn005，0:25，0.07 SU；smoke 階段通過）

**M1 ∞ 開銷**（24 次呼叫的 graph，各 45 次中位數）

| 版本 | 時間 | 開銷 |
|--|--|--|
| A（原版） | 10.36 ms | — |
| B（＋pace） | | +0.68%，每節點 2.9 µs |
| C（＋mark＋pace_rel） | | **+1.11%**，每次呼叫 4.8 µs |

- 單次 MoE 呼叫 432 µs；replay 的 sd 約 0.38 ms，所以中位數的誤差約 ±0.7%。
- 判準 > 0.3%：**不用單一 graph 帶 pace 節點**。
- 改用**層級 pacing**：只在 eager attention 斷點發 pace，∞ 階什麼都不發，開銷為 0（設計推論；serving 時要確認）。

**M2 duty 準確度**（2048 token，C 版本）

| 目標 duty | 實際 duty |
|--|--|
| 0.85 | 0.873 |
| 0.70 | 0.717 |
| 0.55 | 0.566 |
| 0.40 | 0.412 |

- 2048 token 時誤差 ≤ 0.023，過判準。B 版本（絕對 ns）誤差 ≤ 0.012。
- **512 token 時：0.85 → 0.796（−0.054，不過判準）**；0.55 → 0.531，0.40 → 0.390。小 prefill 要校準，或梯子改用實測 T_l 排序（serving 本來就要重量）。

**M3 eager**：每次呼叫後發 pace，開銷 +0.80%。

**M4 green context：判準不過，graph 不受 SM 集合限制。**
- graph 在 P40 上 replay 10.36 ms，P92 10.25 ms，整卡 10.40 ms。
- 這重現了已知的 847812：在一般 stream capture 的 graph 不遵守 green context。BWA_PLAN §7a 原本寫「G2b 已驗證」是錯的，已加 superseded 更正。
- SM 軸要在 serving 成立，需要每個 SM 階各 capture 一份 prefill graph。pyhook43 預設關閉 SM 軸。

**對 pyhook43 的影響**
- 預設梯子改成純頻寬軸：[pmoe, pm85, pm70, pm55, pm40]，origin 0。
- 層級 pacing；SM 軸只在 `VP_BWA_SMAXIS=1` 時開，只限實驗用。

## G3 M5：層級 pacing 的單卡 microbench（2026-12-05 登記；`jobs/yk22.job.sh`，`src/pyhook43/mb_layer.py`；仍在 ≤ 2 SU 授權內，G2f＋M1 已用 1.73）
- **為什麼要量**：pyhook43 預設改用層級 pacing，但 M1 量的是 graph 內節點版。預設路徑還沒量過。
- **模擬方式**：一層＝一次 fused_moe graph 片段 replay＋一個 eager 斷點；48 層算一次 prefill。
- **M5a**：duty 0.85／0.70／0.55／0.40 在 2048 和 512 token 時的實際 duty。
- **M5b**：f＝0 時三種做法相對原版的開銷：
  - host 檢查、不發 kernel（預設）；
  - 每層都發 pace＋mark（「總是發」）。
- **M5c**：host 發完一次 prefill 的時間對 GPU 執行時間，看 host 超前多少。另在 host 發到第 24 層時把 f 從 0 切到 0.55，看 GPU 從哪一層開始變慢。
- **判準**
  - duty 誤差 ≤ 0.03。
  - host 檢查版的開銷在雜訊內（≤ 0.3%）。
  - 「總是發」版的開銷照實記錄，供換階延遲的取捨用。
- **SU**：`--time 00:05:00`，最壞 0.83 SU。實際預期約 0.1。
- **0 SU 前置（已做）**：在登入節點做 import 乾跑，設 `VP_BWA=1`、不用 GPU。
  - pyhook41 的 `[vp_pgraph]` patch 先套，pyhook43 的三個 `[vp_bwa]` patch 後套，鏈接正確。
  - pyhook41 的 md5 和 repo 相同（e7bfc484…），沒有被改動。

### G3 M5 結果（971834，hgpn012，0:24；第一趟 971830 因 microbench 本身的 bug 失敗：graph 的輸入張量在函式返回後被釋放，造成 illegal access，已修正；兩趟合計 0.065 SU）

**M5a duty 準確度**（層級 pacing，48 層）

| 目標 duty | 2048 token 實際 | 512 token 實際 |
|--|--|--|
| 0.85 | 0.853 | 0.815 |
| 0.70 | 0.703 | 0.652 |
| 0.55 | 0.557 | 0.523 |
| 0.40 | 0.406 | 0.383 |

- 2048 token：誤差 ≤ 0.007，過。
- **512 token：系統性偏低，誤差最多 0.048，不過。** 【推論】每層多出兩個小 kernel 的 launch 間隙（約 5 µs，相對一層 213 µs 約 2%）被算進睡眠的基準。修法是依實測校準 f，或梯子直接用實測 T_l 排序。

**M5b ∞ 開銷**（中位數，各 30 次）
- host 檢查版：+0.25%，過判準（≤ 0.3%）。sd 約 1 ms／21 ms，這個數字在雜訊內。
- 每層都發 pace＋mark：**+1.88%**。

**M5c host 超前**
- host 發完 48 層只要 0.14 ms，GPU 要 22.2 ms，所以 host 幾乎整次 prefill 都在前面。
- 在第 24 層發出時切換，GPU 從第 25 層開始變慢（5/5 趟），也就是切換只對**之後才發出**的層有效。
- **後果**：serving 裡換階最多延遲一整次 prefill，視 host 超前多少而定。M5c 的 host 迴圈比 serving 輕，serving 的 Python 開銷會讓 host 超前少一些，要在 serving smoke 量。
- 若延遲太大，有兩個選項：
  - 「總是發」，用 host-mapped 讀，切換立即生效，代價 +1.88%；
  - 限制 host 超前，例如每 k 層同步一次。

**M1 標記更正**：M1 的 +1.11% 約只有 1.5 個標準誤（A 本身在 smoke 與正式之間從 10.02 漂到 10.36 ms），列為「未定」，不算【已證】。M5b 的 +1.88% 方向一致。設計選擇不依賴這個數字：反正都避開了 graph 內節點。

## G3 M6～M8（2026-12-05 登記；使用者 12-05 決定 1～3；`jobs/yk23.job.sh`，`src/pyhook43/{mb_sm.py,sm_place.py,pace.py,vp_pace.cu}`）

**M6 SM 軸**
- 擺放：先跑側別驗證，再由 `sm_place.split` 生成兩階。
  - pm@40：5 組、兩側分散。
  - part：其餘 11 組（92 SM）。
- 模擬 prefill graph：48 次 fused_moe（2048 token），graph 頭尾各有一個 smid 記錄 kernel。分別在整卡、part、pm@40 三條 stream 上 capture。
- 驗證是在 **replay 時**記錄 smid，要求屬於該 green context 的 SM 集合；集合用 eager `vp_gc_smids` 和組表兩邊交叉確認。整卡 graph 要 > 92 SM。
- **停止條件**：任何一份越界；或 pm@40 沒有慢於整卡 1.5 倍。
- 記錄每份額外 capture 的記憶體增量（cudaMemGetInfo）與 capture 時間，分兩種：自有 pool、和整卡共用 pool。

**M7 host 超前上限 k**
- 每層發出前用事件同步，確保未完成的層 ≤ k−1。
- k ∈ {1, 2, 4, 8, 16, ∞}，報兩個量：
  - 一次 pass 的時間開銷；
  - 換階延遲：host 看到 ≥ 16 層完成時把 duty 從 1 切到 0.55，量從 GPU 當時的位置到第一個變慢的層，相隔幾層、幾 ms。

**M8 線上校準**
- k_mark2／k_pace_rel2 在 host-mapped 記憶體累計 W（工作）與 T（週期）。`pace.Calib` 每次 pass 後依實現 duty W/T 修正 f 的倍率（乘法、gain 0.5、限制在 0.5～2）。
- 這是作用器的修正，不是控制規則。
- 目標 0.85／0.70／0.55／0.40 × 512／2048 token：校準 6 次 pass 後量 5 次，報實際 duty（原版 pass 時間 ÷ 限流 pass 時間）的誤差，並和未校準的比。
- 判準：誤差 ≤ 0.03。

**流程與 SU**：同一個 job 裡先跑 smoke（`--smoke 1`），不過就 exit 8。`--time 00:07:00`，最壞 1.17 SU。G3 microbench 至今已用約 0.14 SU。

### G3 M6～M8 結果（971857，hgpn025，1:00，0.17 SU；smoke 階段過；G3 microbench 合計約 0.30 SU）
**側別**：可用，132/132 一致。分散擺放：pm@40＝組 0～4（兩側 2/3 組），part＝組 5～15。

**M6 SM 軸：過判準。**
- 各 graph **replay 時**的 smid：

| graph | 用到的 SM 數 | 是否在該 context 的集合內 | 時間（48 層） | 對整卡 |
|--|--|--|--|--|
| 整卡 | 132 | —（要 > 92：是） | 20.59 ms | 1 |
| part | 92 | 是（eager 集合與組表兩邊都符合） | 25.83 ms | 1.25× |
| pm@40 | 40 | 是 | 53.21 ms | **2.58×** |

- 與整卡 graph 共用 pool 的版本結果相同（92／40 個 SM，25.62／53.20 ms）。
- 每份額外 capture：記憶體 +158～160 MB，capture 0.02 s。這是 48 次 fused_moe 的模擬 graph，共用 pool 在這裡沒有省到記憶體。**serving 的真實 prefill graph 要看 smoke 的 server log**（pyhook43 會印每份 capture 的 GiB 與秒數）。

**M7 host 超前上限 k：換階延遲＝k 層**（2048 token，一層 0.43 ms；5/5 趟一致）

| k | 開銷（對不限制，各 12 次中位數） | 換階延遲 |
|--|--|--|
| 1 | +0.96% | 1 層，0.43 ms |
| 2 | +0.30% | 2 層，0.84 ms |
| 4 | −0.41% | 4 層，1.69 ms |
| 8 | −0.31% | 8 層，3.35 ms |
| 16 | +0.98% | 16 層，6.96 ms |
| ∞ | +1.83%（重做的 ref 與同一設定） | 這次 prefill 內 0/5 生效，要等下一次 |

- 不限制和 k ≥ 2 的差距都在雜訊內（sd 約 1 ms／21 ms，k＝16 和 ∞ 的 +1～2% 也是雜訊量級）。
- **選 k＝4**：延遲 1.7 ms，遠小於 50 ms 的窗口，開銷量不出來。pyhook43 預設 `VP_BWA_LEAD_K=4`。
- 【推論】serving 的 host 每層有 Python 開銷，若 host 本來就比 GPU 慢，這個上限不會觸發，延遲自然很小。

**M8 線上校準：未過預先登記判準（0.85 那兩格），停下回報。**

| token | 目標 | 未校準 | 校準後 | 校準後的 W/T |
|--|--|--|--|--|
| 2048 | 0.85 | 0.883（+0.033） | **0.922（+0.072）** | 0.850 |
| 2048 | 0.70 | 0.694 | 0.711 | 0.701 |
| 2048 | 0.55 | 0.551 | 0.556 | 0.548 |
| 2048 | 0.40 | 0.402 | 0.406 | 0.401 |
| 512 | 0.85 | 0.818（−0.032） | **0.818（−0.032）** | 0.836（不再動，c 已降到 0.73） |
| 512 | 0.70 | 0.659（−0.041） | 0.687（−0.013） | 0.701 |
| 512 | 0.55 | 0.533 | 0.540 | 0.550 |
| 512 | 0.40 | 0.389 | 0.393 | 0.402 |

- 校準器在它自己的量（W/T）上收斂到目標，誤差 ≤ 0.002；512／0.85 除外。
- 512 token 在 0.70 以下，校準有幫助：最大誤差從 0.041 降到 0.013。
- **0.85 不過，原因有兩個，都是【推論】：**
  1. W/T 和真正的 duty（吞吐比）不一樣。2048／0.85 時 W/T＝0.85，實際卻是 0.922：睡完之後下一段工作變慢（例如時脈或快取狀態），W 被撐大。
  2. 512／0.85 要求的睡眠只有約 30 µs，`__nanosleep` 的過睡成了下限，c 再降也沒有反應。
- **修法選項**（尚未做）：
  - (i) 最後幾 µs 改成自旋，處理 2。
  - (ii) 用吞吐量當校準目標：同 token 數下，未限流的層時間做參考（∞ 階的完成事件），處理 1。
  - (iii) 梯子不依賴名目 duty，由控制器依實測 T_l 排序（G2 本來就如此）。
- pyhook43 預設 `VP_BWA_CALIB=0`。

## G3 serving smoke（2026-12-05 登記，使用者核可；`jobs/jsrv43.job.sh`，包檔 `results/a0q/packfiles/bwa/pack_bsm.lst`，`src/pyhook43`）
**內容**
- 單卡，兩臂依序跑：
  - 臂 1：`pdpriogo_p256_v3_kE_kL_kI_kV4096_kO_kX4_kC`。HOOK＝pyhook43 但不設 VP_BWA，等同 pyhook41。
  - 臂 2：同上＋`_kb`：BWA 開、SM 軸開（part／pm@40）、k＝4、不校準、eq 權重、名目梯子順序。
- 其餘同 962263：(a) 真實文本，warm、solo 64、13 req/s × 600、LPCHECK、MAXRUN 256、moecfg_tuned。
- 投遞：pack5.job.sh，經 opsec-submit 去語意化，`--time 00:20:00`，10 CPU。

**通過條件**（任一不符就停下回報，不送 4 卡）
1. 臂 2 的兩份額外 prefill graph（part、pm@40）都 capture 成功，記憶體增量與時間都有印出。
2. 兩臂 server log 都是 0 個 Traceback。
3. 臂 2 的 bwa.jsonl 有互搶窗口，且 observed > 0。換階紀錄照實報；沒換階不算失敗，但要說明原因。
4. solo 64 條輸出：兩臂相同，也和 962263／883011 的 pd_prio_go 相同；LPCHECK 正常。

**只報方向的**：13 req/s 的 TTFT／TPOT／P99 ITL，臂 2 對臂 1。

**監看**：背景監看。
- 2～3 分鐘內要看到模型載入或 graph capture 完成，否則就去檢查。
- 出現 Traceback 或該有的里程碑沒出現，就 scancel。

**SU**：預估約 15 分鐘、約 12.5 SU，最壞 16.7 SU。今日先前已用 11.36 SU。

### G3 serving smoke 第一趟（971922，hgpn002，3:31 後 scancel，billing 10 ⇒ 2.93 SU）：**harness 錯誤，沒有數據**
- 臂 1 載完模型（Load weight end 14.9 s）後，scheduler 在建 FA3 backend 時出現 Traceback：`ModuleNotFoundError: No module named 'vp_dec_attn'`。
  - 原因：pyhook41 用模組名 import 同目錄的 `vp_dec_attn.py`。HOOK＝pyhook43 時，pyhook41 的目錄不在 sys.path 上。
  - 先前的登入節點乾跑沒有設 `VP_DEC_ATTN`，所以沒抓到。
- 依監看規則 scancel。臂 2 剛開始載入，log 裡沒有 Traceback。
- **修正**：pyhook43 在 exec pyhook41 之前，先把 pyhook41 的目錄加進 sys.path。
- **重做的乾跑（0 SU，登入節點，無 GPU）**：用 job 印出的兩臂**完整 env**，import 13 個 pyhook41／43 會 patch 的模組，兩臂都是 0 失敗，`vp_dec_attn` 可以 import；臂 2 的 6 行 `[vp_bwa]` patch 訊息都在。對照組 HOOK＝pyhook41 同樣 0 失敗。
- 未重送，等核可。

### G3 serving smoke 重送結果（971953，hgpn005，14:16，billing 10 ⇒ 11.89 SU；今日合計約 26.2 SU）：**機制都跑通，但控制器的 T_l 估計壞掉，判為不過**
- 結束方式：臂 2 的所有 bench 都跑完後，關 server 時出現 SIGTERM 的 shutdown Traceback（uvicorn `SystemExit: 0`，正常關機）。監看程式把它當成錯誤而 scancel，這時離 pack 自然結束只差幾秒（只少了 compare 那一步）。

**通過條件逐條**
1. **【過】額外 graph**：
   - 側別驗證可用（measured）。pm@40＝組 0～4（兩側 2/3），part＝組 5～15。
   - part（92 SM）：capture 16.3 s，記憶體 **+4.64 GiB**。
   - pm@40（40 SM）：capture 24.5 s，記憶體 **+4.65 GiB**。
   - 兩份合計 +9.3 GiB，臂 2 的 healthy 比臂 1 晚 33 s（195 對 162 s）。
2. **【過，附註】Traceback**：臂 1 是 0 個。臂 2 只有上述的關機 Traceback，服務期間 0 個。
3. **【機制過，內容不過】控制器**：
   - 執行緒啟動：layer pacing、k＝4、calib 關、runners [part, pm@40]、ES8 C2。
   - 3,542 個窗口（中位 50.1 ms），互搶 962 個，observe 962 次，換階 58 次。六個階都走過：pmoe 2,350、pm40 476、pm55 263、pm70 257、pm85 161、part 33、pm@40 2。
   - **但 r_pre（prefill 單跑速率）≈ 1.6e7～5.2e7 tok/s**，實際約 5e4 量級，所以 T_l 中位數只有 0.0017。控制器看不到 prefill 的收益，一路往保護 decode 的方向走。T_v 中位 0.74。
   - 【推論，有佐證】graph capture／warm-up 時 forward_extend 也會被呼叫，記錄的層事件大量堆進佇列。控制器第一個窗口全部 drain 掉，把 r_pre 的 EMA 初值灌到 5.2e7。之後只有 14 個 prefill 單獨的窗口，5.2e7 × 0.9^14 ≈ 1.2e7，和最後的 1.6e7 吻合。
4. **【過】輸出**：
   - solo 64/64 兩臂相同，也和 962263 的 pd_prio_go＋_kY1 solo 相同。
   - LPCHECK 的 token 與 logprob 兩臂相同，也和 962263 相同。
   - r13 600 條中 591 條相同（批次組成不同，同既有的不同臂一致率）。

**方向**（13 req/s，臂 2 對臂 1；控制器失準，不代表 BWA 本身）
- TTFT p50 144.1 對 142.2 ms（+1.3%），p99 369.0 對 365.5。
- TPOT p50 14.45 對 14.43。P99 ITL 23.05 對 23.26。throughput 3,143 對 3,144 tok/s。
- warm 段（64 個 inf）的 TTFT p50 1,767 對 1,388 ms（+27%），throughput −10%。【推論】控制器把 prefill 限流了。

**修正（0 SU，未重送）**
- graph capture 中（`torch.cuda.is_current_stream_capturing()`）不記錄層事件。
- 控制器啟動時清空三個佇列與在途計數。
- 單側速率改用前 5 個樣本的中位數當初值，之後才用 EMA；兩側速率都有初值後才形成 T_v／T_l。

## G3 SM 階 graph 記憶體與共用 pool（2026-12-05 登記；使用者決定；`jobs/yk24.job.sh`，pyhook43 `VP_BWA_SELFTEST`）

**讀碼結論【已證，讀碼】**
- breakable 後端在 `capture_session` 用 `get_or_create_global_graph_memory_pool` 取 pool。pyhook41 已把這個函式（在 breakable 後端模組裡）改成回傳**同一個**私有 prefill pool。所以整卡、part、pm@40 三份 prefill graph 本來就共用一個 pool；這次會把 pool handle 印出來確認。
- 共用 pool 的風險：後一份 graph 可能重用前一份 graph 的中間值或輸出所在的記憶體。serving 裡安全的前提是先後順序：
  - SM 階呼叫一開始 `gs.wait_stream(cur)`，結束時 `cur.wait_stream(gs)`；
  - 取樣在同一次 split-prefill 呼叫內、在下一次 prefill 之前完成。
  - 所以一份 graph 的輸出被讀完之前，另一份不會開始 replay。
  - 這次也直接量「replay part 之後，整卡 graph 的輸出 buffer 有沒有被改寫」。
- 【推論】971953 的 +4.6 GiB／份，主要可能不是 graph pool，而是 capture 前的 eager warm-up（每個 shape 跑 2 次，最大 16,384 token）。warm-up 在 green-context stream 上跑，激活值留在 caching allocator 的**分 stream 快取**裡。整卡 prefill graph 本身只有 2.62 GB。
- 處理：每份額外 capture 後做 `torch.cuda.empty_cache()`，前後各量一次。另外提供 `VP_BWA_SM_BS`，讓 SM 階只 capture 指定的 token 數。是否要用，看 log 中逐 shape 的 avail_mem 軌跡。

**單卡驗證**（不送流量；server 初始化完跑 selftest 就退出；2 CPU，`--time 6`，最壞 1.0 SU）
1. 記憶體：每份額外 capture 的增量（empty_cache 前、後），以及 pool handle 是否相同。
2. 三份 graph 交替 replay（整卡、part、pm@40、整卡、pm@40、part），取 3 個 shape（最小、中間、最大），用共用的靜態輸入，輸出要**逐位元一致**。另報整卡 graph 重複 replay 是否一致，以及「replay part 後整卡的輸出 buffer 是否被改寫」。
3. smid：只在驗證時開 `VP_BWA_SMIDCHK`，在每個被 capture 的 MoE 呼叫前插一個 smid 探針節點。整卡要 > 92 SM；part、pm@40 要在各自的集合內。

**判準**
- 第 2、3 項任一不符：停下回報，不送 smoke。
- 第 1 項 empty_cache 後的增量照實報。若仍大，先回報 `VP_BWA_SM_BS` 的評估，不擅自改 smoke 內容。
- 「輸出被改寫」若成立，只要 serving 的先後順序保證成立就不算失敗，但要記錄。

### 結果 v1（971970，hgpn012，3 分 36 秒，billing 2 ⇒ 0.60 SU）

**記憶體**
- pool handle：三份都是 `(0, 1)`，本來就共用【已證】。
- 「讓三份共用 pool」這件事其實已經在做，但幾乎沒有省到記憶體。

| | capture 時間 | 增量（empty_cache 前） | 增量（empty_cache 後） |
|---|---|---|---|
| 整卡（SGLang 原生，含 empty_cache） | 75.8 s | — | 2.62 GB |
| part（92 SM） | 16.5 s | 4.64 GiB | 1.85 GiB* |
| pm@40（40 SM） | 24.8 s | 4.65 GiB | 2.61 GiB |

\* part 的 empty_cache 可能也釋放了 f0 之前就有的快取，所以以 pm@40 的 2.61 GiB 當「每階」的代表值。v2 已改為量 f0 之前先 empty_cache。

- 預登記的【推論】要更正：4.6 GiB 裡約 2.0～2.8 GiB 是 warm-up 快取（empty_cache 拿得回來），不是全部。
- 剩下約 2.6 GiB／階，和整卡 graph 一樣大，代表共用 pool 沒有重用到整卡 graph 釋放的 block。
- 【推論】原因：caching allocator 的 free block 依 stream 分開，各階在不同的 green-context stream 上 capture，所以拿不到彼此的 block。v2 用 `mb_pool.py`（同一 pool、同 stream 與異 stream）直接驗。
- 「大部分在最大 shape」**未證**：逐 shape 軌跡的 16384 那列混了 warm-up 快取。

**輸出與 smid：沒有跑到**
- selftest 直接呼叫 `backend.replay()`，attention 的 eager break 讀 forward context，得到 `None`，結果是 `AttributeError: 'NoneType' object has no attribute 'forward_batch'`。
- 這是驗證腳本本身的錯，不代表共用有問題。
- v2 改成在真實 prefill 走 `PrefillCudaGraphRunner.execute()`：同一個 forward batch 依序跑整卡 → part → pm@40 → 整卡，逐位元比對；再查整卡輸出 buffer 是否被改寫。
- job 會送 300／1500／3500／4×3500 併批／700／2600 token 的請求。

**prefill 大小分布**
- 來源：971953 臂 2 的 adapt.csv，479 次；batch_tokens 欄是否等於每次 prefill 的 token 數屬【推論】。

| token 數 | 呼叫比例 | token 比例 |
|---|---|---|
| ≤512 | 0.6% | 0.0% |
| 513–2048 | 68.5% | 44.4% |
| 2049–4096 | 19.0% | 24.6% |
| 4097–8192 | 9.0% | 18.3% |
| >8192 | 2.9% | 12.7% |

- 若 SM 階只 capture ≤4096，約 31% 的 token 在 SM 階上必須走 eager 或整卡 graph。

### 結果 v2（971981，hgpn012，3 分 29 秒，billing 2 ⇒ 0.58 SU）

**stream 重用探針（mb_pool.py）【已證】**
- 同一個 pool、同一條 stream 上 capture 第二份 graph：增量 0 MiB。
- 同一個 pool、不同 stream：增量 +276 MiB，和第一份的 278 MiB 一樣。
- 所以 pool 內釋放的 block 只會在同一條 stream 上重用，v1 的【推論】成立。各 SM 階在自己的 green-context stream 上 capture，因此共用 pool 省不到記憶體。

**記憶體**（f0 前先 empty_cache）

| graph | capture 時間 | 增量（empty_cache 前） | 增量（empty_cache 後） |
|---|---|---|---|
| part | 16.4 s | 4.64 GiB | 2.60 GiB |
| pm@40 | 24.7 s | 4.65 GiB | 2.61 GiB |

- 兩階合計約 5.2 GiB（使用者已接受）。

**輸出：通過【已證】**
- 6 次真實 prefill：300、1500、3500、3500、10500（併批）、700 token。
- 每次都是：part 與 pm@40 的輸出和整卡逐位元一致；整卡重跑一致；整卡的輸出 buffer 沒有被另外兩份 replay 改寫。

**smid：沒有驗到**
- 三份的探針都記錄到 0 筆（整卡也是 0）。
- 原因：探針掛在 `TritonRunnerCore.run`，但 FP8 MoE 不走這條路，所以 graph 裡根本沒有探針節點。這是驗證工具的錯，不是 SM 集合有問題；但第 3 項仍然算未通過，依判準不送 smoke。
- 已改成在每個被 capture 的 decoder layer 開頭插探針，並記錄插了幾個節點，待下一趟驗證。

### 結果 v3（971987，hgpn012，3 分 32 秒，0.59 SU）：全部通過

- **探針**：插入 11,520 個探針節點。整卡 graph 記錄到 132 顆 SM；part 記錄到 92 顆、全在其 92 顆集合內；pm@40 記錄到 40 顆、全在其 40 顆集合內【已證】。
- **輸出**：6 次 prefill（300／1500／3500／3500／10500／700 token）。part、pm@40 都與整卡逐位元一致；整卡重跑一致；整卡的輸出 buffer 沒有被改寫【已證】。
- **記憶體**：part 增量 2.61 GiB、pm@40 增量 2.62 GiB（empty_cache 後；之前分別是 4.65／4.66）。stream 探針結果與 v2 相同。
- **處置**：依使用者核可，重送 serving smoke（971990）。

### 重送 smoke 971990（hgpn012，12 分 12 秒，billing 10 ⇒ 10.17 SU）：T_l 超出範圍，已 scancel

**里程碑**：模型載入、側別驗證、兩份額外 graph（part 2.60、pm@40 2.61 GiB，empty_cache 後）、控制器啟動全部出現。沒有任何非 SystemExit 的 Traceback。臂 1 跑完 warm／solo／r13（r13：3,144 tok/s，TTFT p50 143 ms）；臂 2 跑完 warm。

**停止原因**：控制器前 5 個 observe 的 T_v 在 0.008～0.28（中位數 0.19，在範圍內），**T_l 卻在 19～45**（中位數 24.5，遠超過約 0.1～1）。依核可條件 scancel。

**診斷【已證，jsonl】**
- 單側 prefill 速率的種子 r_pre 只有 903～1,665 tok/s。但被混跑的窗口裡，prefill 每 50 ms 完成約 2,046 token，也就是約 41k tok/s，所以 T_l 約 25。
- 只有 prefill 在跑的窗口只有 7 個，速率中位數 62 tok/s。這些窗口只碰到一次短 prefill 的頭或尾幾層，窗口大部分時間是閒置的。
- 根本問題是設計：「單側速率」被定義成「只有該側在跑的窗口內的觀測吞吐」。在 serving 低負載時，這個量受需求限制，不代表該側的產能。
  - decode 也有同樣的問題：種子 280 tok/s 來自 solo（bs=1）窗口。T_v 這次落在範圍內只是剛好。
  - 971953 的情況剛好相反：capture 期間的事件把速率灌到 5e7 tok/s。
- 微基準 G2 的單側速率是在飽和條件下量的，所以沒有這個問題。

**修法候選（尚未實作，待使用者決定）**
1. 改用「忙碌時間」當分母：每個窗口的進度除以該側實際有工作在跑的時間，而不是除以整個窗口 dt。這可以解決「只碰到頭尾」的問題，但仍然測不到不同 batch 大小下的產能。
2. 改用離線量好的參考速率：decode 用各 batch size 的單步時間，prefill 用各 token 數的單獨速率（整卡、無干擾）。T 定義成「實際進度 ÷ 同組成下的單獨速率」，最符合 G2 的定義。代價是要先做一次 0 SU 讀檔或約 1 SU 的單卡量表。
3. 兩者並用：用 2 當參考，用 1 當分母。

## G3 忙碌時間 T 與參考表（2026-12-05 使用者決定；`jobs/yk25.job.sh`，`src/pyhook43/bwa_tref.py`／`tref_drive.py`／`tref_tool.py`）

**定義**
- 每窗每側：T ＝ Σ單跑參考 ms ÷ Σ實際 GPU 忙碌 ms。這等於「完成的工作 ÷ 忙碌時間」再除以「同組成的單跑速率」。
  - decode：每個 step 的 start／end event 夾出 GPU 時間，參考值是同 bs 單跑的單步時間。
  - prefill：同一次呼叫內相鄰兩個 attention break event 的間隔，即一整層，參考值是同 token 數單跑的每層時間。
- 兩側重疊時，兩邊都算忙碌。
- 該側閒置（沒有 item）或忙碌時間 < 5 ms：不形成 T。`ES8.observe` 需要兩側都有值，所以只在兩側都有 T 的窗口 observe。權重 (A) 不變。
- 表外的大小不夾到邊界：直接丟掉並計數。
- server 與離線回放呼叫同一個函式（`bwa_tref.window_T`），回放驗證的就是 smoke 實際跑的程式碼。

**參考表來源**
- 舊數據（MEASURE 的 M1／IDEAS 的 bs=64／128 單步、PD_PARAMS 的 prefill 速率）都不是同一份 graph／kernel 設定（pdmux＋pyhook41＋DEC_ATTN v3＋context 4096），所以不用。
- 改為新量：用 smoke 臂 2 的完整環境，固定整卡、不限流（`VP_BWA_FIXED=pmoe`）。
  - prefill：256～4000 token 各 3 次，再加 2×4000、4×4000 併批。
  - decode：bs 1～128（2048-token 提示，48 個輸出 token）。
  - 以上兩段各做 A、B 兩遍，提示用真實文字。
  - 最後一段混跑，形狀類似 smoke：45 條長 decode，加上每 120 ms 一個 2048-token prefill，持續 8 s。
- 只用 A 遍建表；B 遍是保留下來的驗證資料。

**離線驗證（判準，送 smoke 前）**
1. B 遍的單跑窗口：T_v、T_l 中位數約 1（0.9～1.1）。
2. 混跑窗口：T_v、T_l 落在約 0.3～1.1。
3. decode 的「忙碌時間 ÷ 窗口時間」：混跑若比單跑大幅下降，代表 GPU-only 的忙碌時間把干擾藏起來了（例如 host 卡住、fence 等待），要停下回報。
4. 對照 971990 solo：參考表 bs=1 的單步應 ≤ 3.61 ms，2048 token 的 prefill 應 ≥ 約 54k tok/s。
5. 舊的逐窗 log（971990、971953）沒有忙碌時間。因為忙碌時間 ≤ dt，回放只能得到 T 的**下界**，報告時標成下界，不能拿來證明 T ≤ 1.1。

使用者給的判準是「用舊 log 回放」，這裡換成「用新 log 回放」，報告開頭會註明。混跑段若沒量到，就停下回報。

### 結果 v1（972131，hgpn037，4 分 38 秒，0.77 SU）：decode 表只量到 bs 15，重做

- **交叉核對通過**：bs=1 單步 3.592 ms（≤ 3.61）；2048 token 的 prefill 為 75,960 tok/s（≥ 54k）。
- **prefill 表**：256→26k、512→41k、1024→62k、2048→76k、3072→79k、4000→76k、12000→79k tok/s。
- **保留遍（B）單跑**：T_v 中位數 1.009、T_l 中位數 0.985。混跑段 T_l 中位數 0.41（p10 0.34、p90 0.51），在範圍內。
- **問題（我的驅動設計錯誤）**：每個請求只要 48 個輸出 token。prefill 進場要好幾秒（128×2048 token 約 3.4 s），前面的請求在最後幾個進場前就已經解完，所以 bs=N 的穩態從來沒有出現。decode 表只到 bs 15，混跑段（bs≈45）幾乎全在表外（452 步被丟掉，T_v 只有 5 個值）。
- 混跑段「decode 忙碌／窗口時間」0.034 不能用：它只把查得到表的 step 算進忙碌時間。v2 改成不論表覆蓋，忙碌時間全部計入。
- **v2**：每個請求 300 個輸出 token（N=128 也有約 150 個穩態 step），只跑一遍，用偶數窗口建表、奇數窗口驗證；關掉 SM 軸，因為整卡階本來就 replay 同一份 base graph，這樣省 41 s。`--time 5`，最壞 0.83 SU；量表合計預估約 1.4 SU，最壞約 1.6 SU。

### 結果 v2（972148，hgpn037，3 分 40 秒，0.61 SU）：離線驗證通過

**參考表**（偶數單跑窗口；放在 `src/pyhook43/tref.json`）
- decode 單步：bs 1→3.60、8→5.88、16→7.33、32→9.42、48→10.29、64→11.33、96→13.51、127→16.31 ms，共 25 點。
- prefill 每層：256→0.207、2048→0.563、4000→1.095 ms，即 26k、76k、76k tok/s。
- 表外大小：12000 token（只有 16 個樣本）以及只在 decode 進場時才出現的 14336／16384，都不進表；smoke 中遇到時丟掉並計數。

**判準逐條**

| # | 判準 | 結果 | 判定 |
|---|---|---|---|
| 1 | 保留的單跑窗口 T ≈ 1 | T_v 中位數 1.000（p10 0.978、p90 1.012，n=225）；T_l 中位數 0.99（n=7） | 通過 |
| 2 | 混跑段（smoke 形狀）在約 0.3～1.1 | T_v 中位數 0.80（p10 0.71、p90 0.92）；T_l 中位數 0.41（p10 0.34、p90 0.51），n=121／114 | 通過 |
| 3 | decode 忙碌時間沒有藏住干擾 | 忙碌／窗口時間：單跑 0.981、混跑 0.992，沒有下降 | 通過 |
| 4 | 交叉核對 | bs=1 為 3.600 ms（≤ 3.61）；2048 token 為 75.8k tok/s（≥ 54k） | 通過 |
| 5 | 舊 log 下界 | 971990：T_l ≥ 0.54、T_v ≥ 0.09（中位數）；971953：T_l ≥ 0.40、T_v ≥ 0.65（中位數）。都不超過新定義的值域 | 一致 |

- 另外：decode 進場、併批 prefill 同時在跑的窗口，T_v 中位數 0.52，而 T_l 中位數 0.99。也就是 prefill 幾乎不受影響，decode 被拖慢約一半。
- 量表合計 1.38 SU（0.77＋0.61），在 1.5 SU 內。
- 處置：依核可重送 smoke。_kb 臂帶 `VP_BWA_TREF` 與 `VP_BWA_STEPLOG`；監看門檻改為前 5 個 observe 的 T 中位數在 0.1～1.2，並另報表外（miss）計數。

### 重送 smoke 972150（hgpn037，14 分 06 秒，billing 10 ⇒ 11.75 SU）：通過，並發現一個缺口

**通過條件逐條**
- 里程碑：側別驗證、兩份額外 graph（2.60／2.61 GiB，empty_cache 後）、控制器啟動、observe 全部出現。沒有任何非 SystemExit 的 Traceback；job COMPLETED。
- 前 5 個 observe：T_v 為 0.994、0.555、0.981、0.98、0.998；T_l 為 0.994、0.985、0.978、0.985、0.964。都在 0.1～1.2 內。
- 輸出：solo 兩臂一致 64/64，且與 962263 一致；LP 兩臂一致，也與 962263 一致；r13 兩臂 596/600 相同（971953 是 591/600）。

**控制器**
- 3,500 窗；兩側都忙（contended）939 窗；有 observe 的 521 窗。
- 有 observe 的窗口：T_v 的 p10／中位數／p90 為 0.66／0.75／1.00，T_l 為 0.48／0.50／0.98。
- 單側窗口（離線同一函式計算）：T_v 中位數 1.00、T_l 中位數 0.98。
- 換階只有 4 次（pmoe→part→pmoe，pmoe→pm85→pmoe），3,480 窗停在原點 pmoe。

**TTFT／TPOT 方向**（n=1，_kb 對 _kC，同 job 同節點）

| 指標 | _kC | _kb | 差異 |
|---|---|---|---|
| TTFT p50 | 135.1 ms | 137.8 ms | +2.0% |
| TTFT p99 | 344.0 ms | 340.5 ms | −1.0% |
| TPOT p50 | 13.99 ms | 14.01 ms | +0.1% |
| P99 ITL | 21.68 ms | 22.98 ms | +6.0% |
| 吞吐 | 3,147.4 tok/s | 3,146.7 tok/s | −0.02% |

**缺口【已證】**
- smoke 裡 prefill 的 GPU 時間有 52.6% 落在參考表外：4001～8192 token 佔 42.5%，>8192 佔 9.3%。這些都是併批的 prefill，表只量到 4000。
- 所以 contended 窗口中有 416 窗（44%）沒有 T_l，其中 379 窗是因為表外而沒有。控制器只在其餘窗口 observe。
- 要補：量表需要加上單跑 4000～16384 token 的併批 prefill。v1 量到 12000 token 是 79k tok/s，3072 token 以上大致持平。

## G3 參考表補量與 972150 離線回放（2026-12-05 使用者核可；`jobs/yk26.job.sh`，`src/pyhook43/tref_replay_smoke.py`）

**補量 972191**（hgpn017，3 分 15 秒，0.54 SU；單跑併批 prefill，每種 3 次）
- k×2048 的每層 ms：4096→0.990、6144→1.442、8192→1.878、10240→2.390、12288→2.868、14336→3.334。換算速率約 86k～91k tok/s，6144 以上大致持平。
- k×4000 的每層 ms：8000→2.087、12000→3.157，約 79k tok/s。同樣的總 token 數，2×4000 比 4×2048 每 token 慢約 10%。所以「只用總 token 數查表」在組成不同時有誤差。
- 保留窗口回放：T_l 中位數 0.997（k×4000 的 points 也在表內時）。
- **16384 沒量到**：8×2048 = 16384 被排程拆成 14336＋2048 兩次 prefill。smoke 裡實際是 8×2046～2047 = 16372～16375，可以一次跑完。
- 合併後的表（`src/pyhook43/tref.json`）：
  - decode 和 ≤4000 的 prefill 用 972148；
  - 4096～14336 用 972191 的 k×2048；
  - k×4000 那兩點不放，因為 (a) 的請求是 2048 token，k×4000 的組成和 serving 不同；
  - 兩趟在不同節點量，2048 這一點相差 0.6%（0.5626 對 0.5662）。

**972150 回放（新表）**：回放程式和 server 用同一個函式。拿舊表跑時，完全重現線上結果（521 個 observe、同樣 4 次換階），代表回放與線上一致。

| 判準 | 結果 | 判定 |
|---|---|---|
| 兩側都忙的窗口中沒有 T_l 的比例 ≤ 5% | **8.6%**（81/939）：表外 42（16372～16375 > 14336），忙碌 < 5 ms 27，無 item 12 | **不過** |
| 單跑 ≈ 1 | T_v 中位數 1.000（n=1,391）；T_l 在 smoke 裡幾乎沒有單跑窗口（n=3，中位數 0.98）；972191 保留窗口 0.992 | 過 |
| 混跑在 0.3～1.1 | T_v 中位數 0.71（p10 0.55、p90 0.99）；T_l 中位數 0.54（p10 0.49、p90 0.97） | 過 |

- **ES8 在回放 T 上模擬（僅參考；回放的 T 不會隨換階而改變）**：換階 124 次。各階窗口數：pmoe 1,773、pm40 685、pm85 311、pm70 304、part 203、pm@40 131、pm55 93。舊表下則只換 4 次，主要差在 observe 從 521 增加到 856。
- **假設情境（不採用，只供決定）**：若用 14336 的速率等速外推到 16384，沒有 T_l 的比例會降到 4.2%（39/939：忙碌 < 5 ms 27，無 item 12）。
- **處置**：判準不過，依指示停下，不送 (a)。補量 16372 需要約 0.55 SU（用 2046-token 請求），會超過這次核可的最壞 0.8 SU（已用 0.54），所以先回報。

**補量 2：972203**（hgpn017，2 分 58 秒，0.49 SU；k×2046，k＝6、7、8，各 4 次）：**16368 仍然沒量到，停下**
- 【已證，steplog】同時送出的 k 個請求，每次都被排成「1 個單獨＋(k−1) 個併批」：12 次 burst 都各有一個 2046 的單獨呼叫（564 個區間 = 12×47）。實際量到的是 10230（5 個）、12276（6 個）、14322（7 個）。972191 的 k×2048 也是同一個樣子（24 個單獨的 2048），所以那次「16384 被拆」的原因是第一個請求先到、先單獨跑，不是 token 上限。
- smoke 裡的 8 併批（16372～16375）是因為請求在前一次 prefill 進行時排進了佇列。單跑量表要做到這件事，可以先送一個阻擋用的 prefill（例如 4000 token），然後在它執行期間送出 8×2046。
- 與 k×2048 的一致性：10230 對 10240 是 2.389 對 2.390 ms（0.0%）；12276 對 12288 是 2.839 對 2.868（−1.0%）；14322 對 14336 是 3.213 對 3.334（**−3.6%**，同一節點）。
- 補量合計 0.54＋0.49＝1.03 SU。再加一趟（約 0.5 SU）會超過這輪核可的最壞約 0.8 SU，所以先回報，不送 (a)。

**補量 3：972205**（hgpn023，3 分 20 秒，0.56 SU；先送 4000-token 的阻擋請求，再送 k×2046）：**8 個請求併成一批，量到了**
- 每層 ms：12276→2.923、14322→3.373、16368→3.841，即 87.5k、88.5k、88.8k tok/s。14322 在 hgpn017 是 3.213，這次 3.373；972203 量到的那 −3.6% 是節點／重複間的差異。
- 併入 `tref.json`：加入 16368 這一點。另外加一個 **16384 外推點**：用 16368 的速率等速外推，只多 16 個 token（0.1%），因為 smoke 實際的 8 併批是 16372～16375，比 16368 略大。meta 裡標明「外推」。
- **972150 回放（最終表）**：

| 判準 | 結果 | 判定 |
|---|---|---|
| 兩側都忙的窗口中沒有 T_l 的比例 ≤ 5% | **4.2%**（39/939：忙碌 < 5 ms 27，無 item 12，表外 0） | 過 |
| 單跑 ≈ 1 | T_v 中位數 1.000；各量表 job 保留窗口的 T_l 中位數 0.981～1.003 | 過 |
| 混跑在 0.3～1.1 | T_v 中位數 0.71（p10 0.55、p90 0.99）；T_l 中位數 0.54（p10 0.49、p90 0.97）；972148 的混跑段 T_v 0.80、T_l 0.41 | 過 |

- ES8 在回放 T 上模擬（僅參考）：observe 898 次，換階 4 次（pmoe→part→pmoe、pmoe→pm85→pmoe）。上一版表有 856 次 observe、124 次換階。換階次數對表的細節很敏感，這只能當參考。
- 補量三趟合計 0.54＋0.49＋0.56＝1.59 SU。

## G3 (a)（2026-12-05 使用者核可；`jobs/bwa_a_pack.job.sh`，`results/a0q/packfiles/bwa/pack_bwa_a.lst`）

**設計**
- 4 卡、同 job、同節點，負載點和 pack_yfa 一樣：低段 1／2.5／5／8 各 300 個 request；11～16 各 1,000 個；真實文字（TEXTPOOL）、LPCHECK、MAXRUN 256、moecfg_tuned。
- 四個臂：

| GPU | 臂 | 用途 |
|---|---|---|
| g0 | mixed4096 | SCOREBOARD v1 的 solo 門檻參考 |
| g1 | pd_prio_go | 對照組 |
| g2 | pd_prio_go＋`_kbA` | BWA：SM 軸、k=4、不校準、權重 (A)（SLO：TPOT 27.1 ms、TTFT 281 ms，都是 7.5 倍 solo）、忙碌時間 T 加 tref.json |
| g3 | pd_prio_go | 重複一次，當同 job 的雜訊底 |

- **主指標**：v1 @90% goodput（k=7.5，`score_multi.py`，ref＝g0 的 solo）。也報 good output tok/s、throughput、TTFT／TPOT／P99 ITL、各負載點的達標率。
- **判準**：g2 對 g1 的差要大於 |g1−g3| 才算有效，否則記「無法區分」。
- `--time 34`，billing 40，最壞約 113 SU。

### (a) 結果：job 972208（hgpn002，26 分 57 秒，billing 40 ⇒ 89.8 SU）

**監看誤殺（我的錯）**
- g3 跑完最後一點 r16 之後關機，uvicorn 在關機時拋出 `asyncio.CancelledError` 的 Traceback。這是正常關機的產物，和 `SystemExit` 同類，但我的監看只把 `SystemExit` 排除在外，於是觸發 scancel。
- 結果 g0／g1／g2 少了 r16 這一點。各臂 1～15 的負載點都完整。
- 下次監看會改成「所有 bench 都已 rc=0 之後的 Traceback 不算」。

**健康與資料完整性**
- 4 張 GPU 健康檢查都通過，沒有 0x88（gemm 1.386～1.422 ms）。
- g2 的里程碑都有：參考表載入、兩份額外 graph、控制器啟動。前 5 個 observe：T_v 0.40～1.00、T_l 0.72～1.00。

**主指標：SCOREBOARD v1 @90% goodput（k=7.5，ref＝g0 mixed solo：TPOT 3.60 ms、TTFT 36 ms）**

| 臂 | @90% req/s | good output tok/s | @99% | k=10 @90% |
|---|---|---|---|---|
| mixed（g0） | ≥ 15 | ≥ 3,840 | ≥ 15 | ≥ 15 |
| g1 pd_prio_go | 12.75 | 3,264 | 9.67 | 14.90 |
| g2 ＋BWA | 12.88 | 3,297 | 10.00 | ≥ 15 |
| g3 pd_prio_go 重複 | 12.92 | 3,308 | 10.73 | 14.90 |

- **雜訊底**：|g1−g3| ＝ 0.17 req/s（1.3%）。歷史值 12.88／12.87。
- **g2 對 g1**：+1.0%；g2 對 g3：−0.3%。兩者都在雜訊底內，判定 **無法區分**。
- Sarathi m=5：三個 PD 臂都是 11.5（p90）／9.5（p99）；mixed 是 9.5／1.75。m=25 全部 ≥ 15。

**逐負載點（g1／g2／g3）**

| rate | TTFT p50（ms） | TTFT p99（ms） | TPOT p50（ms） | P99 ITL（ms） | throughput（tok/s） | v1 達標率 |
|---|---|---|---|---|---|---|
| 11 | 114／114／115 | 281／277／275 | 12.79／12.71／12.74 | 20.9／20.9／20.5 | 2,734（三臂相同） | 0.982／0.985／0.989 |
| 12 | 135／137／137 | 324／318／330 | 14.23／14.13／14.16 | 22.5／22.3／22.2 | 3,121（三臂相同） | 0.963／0.956／0.959 |
| 13 | 156／153／156 | 480／455／445 | 14.98／14.81／14.79 | 24.1／24.6／24.8 | 3,316（三臂相同） | 0.879／0.892／0.895 |
| 14 | 168／168／169 | 403／391／398 | 16.13／15.87／15.89 | 24.2／24.2／24.5 | 3,442／3,441／3,440 | 0.860／0.866／0.869 |
| 15 | 207／204／205 | 562／544／537 | 17.45／17.21／17.18 | 26.3／26.3／25.5 | 3,716／3,716／3,719 | 0.712／0.734／0.727 |

- 1～8 req/s 三臂達標率都是 1.000，延遲差 ≤ 1 ms。
- 所有失敗都是 TTFT，沒有 TPOT 失敗。
- g3 另外跑完 r16：TTFT p50 285 ms、TPOT p50 19.73 ms、throughput 4,073 tok/s。

**控制器（g2）**
- 24,535 窗；兩側都忙的 8,590 窗；有 observe 的 8,165 窗。兩側都忙但沒有 T_l 的窗口 4.7%（表外只有 47 個 item，都在暖機期）。
- T_v 的 p10／中位數／p90 為 0.55／0.69／0.86；T_l 為 0.47／0.52／0.68。
- 換階 30 次。各階窗口數：pmoe 24,496（99.8%）、pm85 19、part 14、pm70 6。
- 權重 (A) 的中位數：w_v 0.62、w_l 0.32。
- **控制器幾乎一直停在 ∞（不限流）**，所以 g2 ≈ g1 是預期中的結果，不代表限流本身沒有效果。為什麼不探索（預算 B、價值估計）還沒查。

**KV【已證，server log】**
- g1、g2、g3 的 max_total_num_tokens 都是 895,488。額外的 SM 階 graph 是在 KV pool 配置**之後**才 capture，用的是 mem-fraction 剩下的餘裕，所以 **KV 容量沒有少 5 GiB**。
- KV 用量峰值 0.26／0.26／0.29，從未用滿；佇列最長 50～51。
- BWA_PLAN §7a 所寫的「KV 少約 5 GiB、結論偏保守」並不成立，需要更正。

## G3 參考表「缺的就補」（2026-12-05 使用者決定；0 SU；`bwa_tref.FillTable`、`src/pyhook43/tref_fill_replay.py`）

**設計**
- 查表：
  - 在格與格之間：線性內插；
  - 超過最大格：照最大格的速率等速外推；
  - 小於最小格：用最小格的時間，因為小批量的時間主要是固定開銷；
  - 以上三種都標成估計值並計數。
- 更新：只用「另一側閒置」的窗口。每個 key 取該窗中位數，用 EMA α 0.2 併入；新大小直接開新格。兩側同時忙的窗口絕不更新。
- key：decode 用 bs；prefill 用四捨五入到 64 的 token 數（2045～2047 都歸到 2048），未滿 64 token 的保留原值。
- server 端預設仍是 static 模式（`VP_BWA_TREF_MODE=fill` 才開），不改變 972150／972208 的重現性。

**離線驗證：用 (a) 972208 g2 的 log 回放**。每窗先用當時的表算 T，之後才更新，所以單側窗口的 T 是「預測」，不是事後擬合。

| 指標 | static | fill（α 0.2） |
|---|---|---|
| 兩側都忙卻沒有 T_l | 4.7% | 4.7%（剩下的都是忙碌 < 5 ms 或沒有 item，沒有表外） |
| 兩側都忙卻沒有 T_v | 0.2% | 0.2% |
| 單側 T_v（n=9,094） | p10 0.928、中位數 1.003、p90 1.038 | p10 **0.990**、中位數 1.000、p90 1.021 |
| 單側 T_l（n≈70） | 中位數 0.979 | 中位數 0.996（p10 0.979、p90 1.047） |
| 兩側都忙 T_v | 中位數 0.694（0.56～0.89） | 中位數 0.728（0.58～0.93） |
| 兩側都忙 T_l | 中位數 0.523（0.47～0.69） | 中位數 0.544（0.48～0.70） |

- **漂移**（原有格相對初始值的絕對變化）：decode 在 25／50／75／100% 時，中位數為 0／0／1.1／0.7%，最大為 2.4／3.1／4.1／5.8%；prefill 中位數 0，最大 1.4～7.6%。
- 新開格：decode 66 格（bs 2、5、6、9…，都是原表沒量的 bs），prefill 1 格（6 token：1.71 ms／層，暖機期只量到一次，偏高；之後會被 EMA 修正）。
- α 0.1／0.4 的結果幾乎相同（單側 T_v 中位數 1.000～1.001，兩側都忙的 T_v 中位數 0.727～0.728）。
- 判定：無 T 的比例沒有變差、單跑 ≈ 1、混跑在範圍內，表的漂移小，通過。

## G3 (a) 診斷：控制器為什麼停在 pmoe（2026-12-05；0 SU；`src/pyhook43/ctrl_diag.py`，輸出 `results/g3/a_972208/ctrl_diag.txt`）

**方法**
- 用 g2 自己的 bwa.jsonl，把記錄下來的 (w, T_v, T_l) 依原順序餵給同一個 ES8n。
- 【已證】回放與線上逐窗完全一致：8,165 個 observe 窗中，回放的階和記錄的階不一致的窗數為 0。
- 每個「可以開始探測」的時點，都記下是哪一條檢查擋住。

**協調者假說的逐點檢查**

| 假說 | 結果 |
|---|---|
| 模型閘門（r＝w_v·β/w_l < 1/2）擋住探測 | **推翻**。r < 1/2 的窗口只有 0.45%，閘門總共只擋了 32 次。r 的中位數 1.54，72% 的窗口 r ≥ 1.2。 |
| w_l 高、w_v 低 | **推翻（量測值相反）**。w_v 中位數 0.62，w_l 中位數 0.32。 |
| 所有失敗都是 TTFT，TPOT 從未超標 | 【已證】成立（見上節）。 |
| 梯子的所有階都在限 prefill、保護 decode | 【已證，log】在這個負載下成立。15 次探測裡有 13 次 T_l 下降，連設計上「對施壓者最有利」的 part 也一樣：配對差 T_v +0.088、T_l −0.109。pm85 是 +0.060／−0.074。 |
| 停在 ∞ 是對的 | 結論對，但理由不是閘門（見下）。 |

**實際原因【已證，回放】**
- 可以開始探測的時點共 8,126 個，被擋下的原因分布：

  | 原因 | 次數 |
  |---|---|
  | 預算 B < 0 | 3,533 |
  | lossmem（B 不夠蓋住該階記錄過的最差單窗損失） | 4,141 |
  | backoff 等待 | 400 |
  | 閘門 | 32 |
  | 暖機 | 5 |
  | 實際開始探測 | 15 |

- 44.7% 的 observe 窗 B < 0，B 最低到 −0.485。
> [!superseded] 被下一節「G3 權重 (A) 修正」（2026-12-05）更正：17 s 那次探測是負載換階段，不是 part 的效果。探測之後回到 pmoe 的窗口，T 一樣是 (0.76, 0.44)，w_l 也維持 1.08。下面「part 讓 prefill 呼叫變慢、w_l 跟著變大」的說法不成立；B 被打穿仍是事實。
- **第一次探測**（17 s，pmoe→part）只用一個窗口就把 B 打到 −0.25，加上 lag 窗口再 −0.24。
  - 但這一窗的 J（0.752）其實高於探測前（0.597）。B 下降的原因是同一窗 w_l 從 0.54 跳到 1.08（part 讓 prefill 呼叫變慢，w_l 跟著變大），使 J_inf（用當窗權重乘互搶平均 T）跳到 1.00。
  - 每窗只靠 ε·J ≈ 0.0003 回補，要約 970 個 observe 窗才補得回來，對應 17 s → 747 s 完全沒有探測。
- **權重 (A) 的兩個量測缺陷【已證，讀碼＋log】**
  1. **w_v 被量化**：w_v＝窗長 50 ms ÷（窗內完成的 decode 步數 × 27.1 ms），只能取 0.924／0.616／0.462／0.369／0.308… 這幾個值。所以 J 在相鄰窗口間就會跳 ±0.3，遠大於 SPRT 的 h（6σ＝0.12）。15 次探測裡有 10 次在 1～2 窗內就判定，判定主要由權重雜訊決定。
  2. **w_l 沒有包含排隊**：w_l 用的是 prefill 呼叫從 CPU 送出到 GPU 完成的時間 ÷ 281 ms，不含請求在佇列裡等待的時間。(a) 的 TTFT 失敗是排隊造成的（r15 TTFT p50 205 ms，solo 36 ms），w_l 看不到。而且 w_l 會隨階改變（限 prefill 時 prefill 呼叫變慢，w_l 變大），是內生的。

**「停在 ∞ 是不是最佳」的估算【推論；配對差只有 7＋7 次探測、每次 1～4 窗】**
> [!superseded] 被下一節更正：參考窗改成「探測前 4 個＋探測後 4 個 pmoe 窗」，並排除 17 s 那次以後，part 是 (+0.037, −0.070)、pm85 是 (+0.033, −0.079)，兩者分不出來。照 (A) 中位數權重算，ΔJ 是 +0.001／−0.005，約等於 0，不是 +3.6%／+2.4%。用 bench 的 SLO 餘裕（r15）算，是 −0.028／−0.037。「照實作的權重限 prefill 會讓 J 上升」的說法要降級為「約等於 0」。
- 用配對差（探測窗 − 探測前 4 個 pmoe 窗）乘上三組權重：

  | 權重 | part ΔJ | pm85 ΔJ |
  |---|---|---|
  | (A) 量到的中位數（0.62, 0.32） | +0.020（+3.6%） | +0.014（+2.4%） |
  | 用 bench 的 SLO 餘裕，r15：TPOT 17.2/27.1＝0.63、TTFT p50 205/281＝0.73 | −0.023（−2.8%） | −0.016（−1.9%） |
  | 同上，r11：0.47、0.41 | −0.003（≈ 0） | −0.002（≈ 0） |

- 換句話說，**照實作的權重 (A)，限 prefill 會讓 J 上升**。控制器沒走過去只是預算記帳擋住了。如果權重正確反映 TTFT（含排隊），限 prefill 在高 rate 會讓 J 下降，停在 ∞ 才對。
- 主指標的方向：(a) 的失敗全是 TTFT，再限 prefill 只會讓 TTFT 更長、達成率更低。反方向的證據見下一節（讓 decode 讓出時，達成率上升）。
- 結論：**在 (a) 停在 ∞ 確實是現有梯子裡最好的選擇，但控制器是因為記帳的副作用才停在那裡，不是因為它判斷正確**。修正權重後，梯子本身在 (a) 也沒有能幫上忙的階。

## G3 decode 綁定的場景與「反方向階」評估（2026-12-05；0 SU；只評估，不實作）

**(i) 各場景在 pd_prio_go 下的失敗原因**（v1 k=7.5，`yield_rates.py`，既有 FINAL 資料）

| 負載 | job | @90% 附近 | 失敗類型 |
|---|---|---|---|
| (a) 2048/256 | 972208 | 12.9 | 全部 TTFT（11～15 req/s：TPOT 0） |
| (b) 512/512 | 866941 | 20.9 | 全部 TTFT（18～26 req/s：TPOT 0） |
| (c) 8192/256 | 866942 | 3.57 | **混合，越高越偏 TPOT**：3 req/s 是 5/0/0（TTFT／TPOT／兩者），3.5 是 17/11/0，4 是 54/28/29，4.5 是 24/112/66 |
| (d) 80% 512＋20% 8192 | 883051 | 7.85 | 全部 TTFT（5～9.5 req/s：TPOT 0） |

- 只有 **(c)** 的 decode 是共同瓶頸。在 @90% 交叉點（3.5～4）附近，有 TPOT 參與的失敗佔 40～50%，再往上就由 TPOT 主導。
- (c) 也是 pd_prio_go 唯一贏 mixed 的負載（+6.9%）。mixed 在 (c) 的失敗全是 TPOT（4 req/s：0/257/3）。
- 現有梯子（限 prefill、保護 decode）的方向符合 (c)。
- **(c) 的 serving 成本估計**：
  - 866942（同樣 4 臂、4 卡）跑了 27 分 41 秒，billing 40 ⇒ 92 SU。
  - 972208 比 883011 多了約 1.3 分鐘（多 capture 兩份 SM 階 graph）。
  - 所以預估約 97 SU；`--time 34` 撞滿的最壞值是 113 SU。
- **建議**：先修好權重 (A)（w_l 含排隊、w_v 去量化，見下），再送 (c)。不然 (c) 的結果仍會被記帳雜訊主導。

**(ii) 反方向階（限 decode、讓 prefill）**

既有證據【已證，同節點】：
- 852615（hgpn027，(a) 13 req/s）：pd_prio_go 的達成率 0.829，讓出 k=1 是 0.998。TPOT p50 從 14.5 變成 17.2 ms，仍遠低於 27.1；P99 ITL 從 27.4 變成 46.8 ms。
- 962263 smoke（pyhook42，(a) 13 req/s，600 個 request）：k=1 的達成率 1.000，TTFT p50 84 ms。依 SLO 餘裕讓出的 `_ks` 是 0.935。
- 反例：(c) 4 req/s 時讓出越多越差（k=∞ 91.6%、k=1 78.3%、完全暫停 60.2%；A0「Pareto 前緣」）。
- 所以反方向在 (a)(b)(d) 有收益，在 (c) 有害。正好需要一個依權重判斷方向的控制器。
- 正式的 rate 網格（pack_yfa）一直沒跑。

作法選項：

| 選項 | 內容 | 成本 | 評估 |
|---|---|---|---|
| R1 decode 讓出 k | `VP_PF_YIELD_K`：prefill 在途時，每 k 個 decode 步讓出一步。pyhook41 已有。 | 不需要新 graph、不佔記憶體。但 pyhook41 只在啟動時讀一次 k，要做成 runtime 可切換，需要新的 pyhook44（不改 pyhook41／42）。 | **首選**。階可以是 Y4、Y2、Y1（暫停在 (c) 太傷，不放）。 |
| R2 decode 限 SM | decode 放到 SM 較少的 green context | 每個 bs 的 decode graph 都要再 capture 一份，記憶體是 prefill 階 graph 的好幾倍 | 不建議。decode 是頻寬綁定，少給 SM 不一定能把資源讓給 prefill。 |
| R3 decode batch 上限／pacing | 限制 running 數或送 decode 的頻率 | 要改 scheduler，會影響 admission 與 KV | 不建議。行為比 R1 難預測。 |
| R4 prefill boost | `VP_PF_BOOST`（已有） | 低 | 可以當作 R1 的補充，沒有證據顯示比 R1 好。 |

對 C2 的延伸：
- 梯子變成 `[Y1, Y2, Y4, (part), pmoe＝origin, pm85, pm70, pm55, pm40, pm@40]`。index 0 仍是「對施壓者最有利」的設定。C2（r ≤ 1/1.2 時跳到 index 0）不必改，就會跳到 Y1。
- **閘門要改成有方向**：現在的閘門在 w_v·β < w_l/2 時完全不探，擋住的正好是反方向階要用的情況。要改成「r < 1/2 時不探保護 decode 的那一側；r > 2 時不探讓 prefill 的那一側」。
- 反方向的 β 要另外量，現在只有保護 decode 那一側的 β。

風險：
1. **busy-time T 看不到讓出的代價**【推論，讀碼】。T_v＝Σ參考 ms ÷ Σ GPU 忙碌 ms。讓出時 decode 沒送 GPU 工作，忙碌時間不增加，所以 T_v 看起來幾乎不變，T_l 卻上升，J 會一直說「讓出比較好」。要用反方向階，T_v 的分母必須包含「decode 有工作卻被讓出」的時間，或者改用 decode 有工作時每單位牆鐘時間完成的步數。這是最重要的設計點。
2. **權重 (A) 現在不會選反方向**：w_l 不含排隊，r 的中位數 1.54，代表權重認為 decode 比較急，和實際的失敗類型相反。不修 w_l，加了反方向階也用不到。
3. **TBT 類 SLO 會變差**：k=1 的 P99 ITL 是 47 ms，pd_prio_go 是 27 ms。PD 在 Sarathi／joint 家族的優勢會縮小，報告必須把這些家族一起列出來。
4. **(c) 會受傷**：必須靠預算 B 擋下來。但 B 的記帳現在被權重雜訊主導（見上節），下限保證在修好權重前不可信。

**建議的順序（都是 0 SU，送 job 前請使用者決定）**
1. 修權重 (A)：
   - w_l 改用「排隊＋prefill」的時間（請求入佇列到第一個 token）÷ TTFT SLO；
   - w_v 改用 decode 步時間的 EMA ÷ TPOT SLO，不再用窗長 ÷ 步數；
   - 權重改成慢速 EMA，避免每窗跳動。
   - 修完後用 972208 的 log 回放，看 B 與探測是否改善。只能部分回放，因為新的 w_l 需要 log 裡沒有的排隊時間。
2. 做 R1 反方向階的回放可行性評估：busy-time T 的修正、方向閘門。
3. 再決定 serving：(c) 的 BWA 臂，或 (a) 加反方向階。

## G3 權重 (A) 修正（2026-12-05；0 SU；`src/pd/bwa_ctrl6.py`、`src/pyhook44/wfix_replay.py`，輸出 `results/g3/a_972208/wfix_replay.txt`）

**做了什麼**
- **w_v 去量化**：改用窗內 decode 步的實測時間 ÷ TPOT SLO。online 是 decode 送出的間隔（含讓出）；離線用每步的 GPU 時間代替。
- **w_l 包含排隊**：改用「該窗進入 running batch 的請求」的 TTFT（從 wait_queue_entry_time 算到第一個 token）÷ TTFT SLO；沒有新請求時用佇列頭的等待時間。
  - 離線時，請求依累計 prompt token 對到窗口：6,328/6,328 個請求都對上，log 與 bench 的 token 總數差 0.2%。
  - online：SGLang 的 `wait_queue_entry_time` 用的是 perf_counter 時鐘（讀碼確認，pyhook41 也這樣用）。
- **慢速 EMA，常數由雜訊推出**：條件是「EMA 後權重的雜訊讓 J 移動的量，不超過 T 的雜訊的 1/3」（3 取自 3σ margin），也就是 √(α/(2−α))·sd_w·T̄ ≤ w̄·sd_T/3。用前 200 個乾淨的 origin 窗估計：
  - w_v：α 0.098（τ ≈ 10 窗）；
  - w_l：α 0.0099（τ ≈ 101 窗）。
- **權重只在乾淨的互搶窗口、不在探測時更新**，所以探測移動不了權重。
- **記帳**：ES9＝ES8，但參考窗與探測窗都存 (T_v, T_l)，所有 J 差值用同一組 w 計算。
  - 【已證】權重固定時，ES9 與 ES8 的決策逐窗相同（三組權重測試，都是 identical）。
  - 不算新規則。

**回放結果**（972208 g2）
- 反事實的 T 用「探測窗 − 前 4＋後 4 個 pmoe 窗」：part (+0.037, −0.070)，pm85 (+0.033, −0.079)；pm70 以後沿用 pm85，這是假設。

| 臂 | 相鄰窗 J 標準差 | 探測次數 | 擋下原因（預算／lossmem／等待／閘門） | B 最低值 | B<0 的比例 | 停留在 pmoe |
|---|---|---|---|---|---|---|
| 舊 w＋ES8（實際上線的） | 0.083 | 15 | 3,528／4,133／414／31 | −0.485 | 44.7% | 99.6% |
| 舊 w＋ES9 | 0.083 | 12 | 4,315／3,612／135／33 | −0.485 | 54.0% | 99.6% |
| 新 w（A2）＋ES8 | 0.057 | 10 | 3,973／3,315／258／574 | −0.273 | 51.8% | 99.6% |
| 新 w（A2）＋ES9 | 0.057 | 10 | 同上（權重在探測時凍結，ES9＝ES8） | −0.273 | 51.8% | 99.6% |
| D 權重＋ES9 | 0.026 | 0 | 閘門 8,162 | 0 | 0% | 100% |

**判讀（更正上一節）**
- 【已證，回放】權重修正讓相鄰窗 J 的雜訊降了 32%（0.083 → 0.057），B 的最低值從 −0.49 變成 −0.27。**但被擋下的情況幾乎不變**：B<0 仍有 52%，被擋的原因仍以預算／lossmem 為主。
- 所以上一節「根源是權重 (A) 的量測缺陷」**說得太重了**。權重修正後還是擋，是因為在 (a) 裡每一次探測都是真實的損失：限 prefill 讓 T_l 下降 0.07～0.08，乘上含排隊的 w_l（約 0.7），每窗損失約 0.05。B 每窗只回補 ε·J ≈ 0.0004，所以要約 150 窗才補得回來。這是 B 的保守設計在正常運作。
- ES9 不是預算的修正。ES8 的預算本來就是每窗用同一組 w 算的，所以舊 w＋ES9 的 B 最低值仍是 −0.485。真正讓權重無法打穿 B 的，是「探測時凍結權重」。
- D 權重在 (a) 裡 w_v ≈ 0（沒有請求接近 TPOT 門檻），閘門擋下所有往保護 decode 方向的探測，留在 ∞。這是對的，但現有梯子在 (a) 沒有任何可用的階。

## G3 反方向階：設計與離線評估（2026-12-05；0 SU；`src/pyhook44/`、`src/pyhook44/rev_eval.py`，輸出 `results/g3/a_972208/rev_eval.txt`）

**pyhook44（寫好、沒跑過；不改 pyhook41／43）**
- `make_ph41y.py` 從 pyhook41 產生 `ph41y.py`。做三處文字替換，每處都斷言只出現一次：
  - 讓出的 k 改成可以 runtime 切換（`_VP_YK[0]`）；
  - 累計每次讓出的牆鐘時間（`_VP_YK[1]`）；
  - 公開 scheduler 物件（`_VP_YK[2]`）。
  - k 固定時行為與 pyhook41 相同。來源 md5 e7bfc484，輸出 md5 ed1b0927。
- `sitecustomize.py` 是 pyhook43 的副本，改了這些地方：
  - 反方向階 Y1／Y2／Y4 放在 index < origin。預設梯子是 `[Y1, Y2, Y4, pmoe, pm85, pm70, pm55, pm40, pm@40]`。part 拿掉了，因為它和 pm85 分不出來，側別與位置都沒有根據。
  - T_v 的分母加上讓出的空檔：T_v ＝ Σ ref ÷ (decode 忙碌 ms ＋ 讓出 ms)。
  - 權重有 A2 與 D 兩種：
    - 在乾淨的互搶窗口、不探測時更新；**在 origin 或停在其他階時都會更新**（見下方切換測試）；
    - SLO 在該臂的 solo 跑完後，改用 7.5 × 該臂自己的 solo 中位數（jsrv44 寫 `<arm>.slo.json`）。pd_prio_go 的 solo 和 mixed 的 solo 差 1～3.5%。
  - 控制器用 ES9，加上方向閘門（dgate）：從 origin 往保護 decode 那側探測時，要 w_v·β ≥ w_l/2；往讓 prefill 那側，要 w_l ≥ w_v·β/2。
  - `VP_BWA_FIXED` 可以釘任何一階，包含 Y 階。

**方向檢查【推論】**
- 這裡的 T 是 bench 層級的代理量，不是控制器的 T：T_v＝solo TPOT ÷ 平均 TPOT；T_l＝solo TTFT ÷ 平均 TTFT（含排隊，會高估 busy-time T_l 的增益，所以另外列出增益減半的版本）。
- 資料是 852615／852616（hgpn027，同節點）：k=∞、Y4、Y2、Y1、完全暫停，(a) 13 req/s 與 (c) 4 req/s。
- 權重固定在 k=∞ 臂上：
  - W1＝平均延遲 ÷ SLO，也就是 A2；
  - D＝「通過的請求中，延遲落在 SLO 下方 20% 內的比例 ÷ ln 1.2，再加一個請求的量」÷ origin 的 T，也就是主指標的局部敏感度。

| 負載 | 臂 | 達成率 | ΔJ W1 | ΔJ D（新 T_v） | ΔJ D（舊 busy T_v） | ΔJ D（T_l 增益減半） |
|---|---|---|---|---|---|---|
| (a) | k=∞ | 0.880 | 0 | 0 | 0 | 0 |
| (a) | Y4 | 0.960 | +0.025 | +0.100 | +0.100 | +0.047 |
| (a) | Y2 | 0.990 | +0.054 | +0.232 | +0.232 | +0.104 |
| (a) | Y1 | 1.000 | +0.084 | +0.374 | +0.375 | +0.160 |
| (c) | k=∞ | 0.895 | 0 | 0 | 0 | 0 |
| (c) | Y4 | 0.866 | **+0.013** | −0.017 | **+0.030** | −0.033 |
| (c) | Y2 | 0.831 | **+0.030** | −0.010 | **+0.058** | −0.041 |
| (c) | Y1 | 0.729 | **+0.041** | −0.031 | **+0.087** | −0.079 |
| (c) | 暫停 | 0.555 | **+0.081** | −0.023 | **+0.156** | −0.113 |

- **協調者要求的 A2（W1）在 (c) 方向錯誤**：每個讓出臂的 ΔJ 都是正的，但達成率從 0.895 一路掉到 0.555。模擬控制器時，A2 在 (c) 有 54% 的時間停在 Y 階。
- **D 在兩個負載的方向都對**：(a) 偏好讓出，(c) 偏好不讓出。但前提是**同時**換成新的 T_v 分母；用舊的 busy-time T_v，D 在 (c) 也會是正的。
- 帶寬敏感度（REV_H 0.1／0.2／0.3）：D 的符號在兩個負載都不變。但 (c) 的差距很小，而且不單調，例如 H=0.3 時 Y2 只有 −0.003。
- D 是**新的權重定義**，有手選的常數：20% 的帶寬、500 個請求的窗口、加一個請求的量。這需要使用者決定，不是預設。
- 模擬（6 階玩具梯子，加噪聲）：D 在 (a) 有 94% 的時間停在 Y1。(c) 的保護 decode 那側用的是 (a) 的 pm85／part 差值當佔位，所以那部分的停留分布**不能當證據**。實際上 D 在 (c) 的 r ≈ 5，第一步會直接跳到 pm@40。
- **切換測試**（前 3,000 窗像 (a)，後 3,000 窗像 (c)，D 權重，5 個 seed）：
  - 權重只在 origin 更新時：停在 Y1 的控制器**永遠回不來**，(c) 階段 95～98% 的時間仍在 Y1。
  - 停在其他階時也更新權重：切換後 0～46 窗就離開 Y 階。
  - pyhook44 已經改成後者。

## G3 v2 serving 草案（2026-12-05；沒有送出）

**檔案**
- `jobs/jsrv44.job.sh`：在 jsrv43 上加 `_kc<W>` 旋鈕，並在 solo 之後寫出 SLO 檔。
- `jobs/bwa_ac_pack.job.sh`＋`results/a0q/packfiles/bwa/pack_bwa_ac.lst`：8 GPU、一個 job。
- 前置的 smoke：`jobs/bwa_c2sm.job.sh`＋`pack_bwa_c2sm.lst`，2 GPU。

**8 個臂**

| GPU | 負載 | 臂 |
|---|---|---|
| g0 | (a) | mixed4096（v1 solo 參考） |
| g1 | (a) | pd_prio_go |
| g2 | (a) | pd_prio_go＋BWA v2（`_kcD`） |
| g3 | (a) | pd_prio_go 重複（雜訊底） |
| g4～g7 | (c) | 同上四臂 |

- (a) 的負載點：1／2.5／5／8（300 個）＋11～16（1,000 個），與 972208 相同。
- (c) 的負載點：0.5／1／1.75（150 個）＋3／3.5／4／4.5／5（400 個），所有臂同一個網格。prompt 段用到 k0～k9，pool 有 k0～k11。
- (c) 的 pd_prio_go 是 kX4／pyhook41，FINAL (c) 是 kX3／pyhook40，**只能在同 job 內比較**。

**時間與 SU【推論】**
- (a)：972208 是 26 分 57 秒。
- (c)：866942 的 4 個點是 27 分 41 秒，多一個點約 +2 分鐘，BWA 臂 capture 再 +1.3 分鐘，約 31 分鐘。SRV_TO 1720 s（28.7 分）是 server 的 timeout，要提高到 2000。
- 建議 `--time 36`。8 GPU 的 billing 是 80：預估 80 × 31/60 × 5 ≈ 207 SU，最壞 80 × 36/60 × 5 = 240 SU。
- 也可以拆成兩個 4 GPU 的 job，總 SU 相同、比較好排。
- smoke：2 GPU、billing 20、約 14 分鐘，約 23 SU，最壞 30 SU。
- **超過先前核可的 ≤150 SU，需要重新核可。**

**送出前要使用者決定**
1. 權重用 D（方向檢查通過，但有手選的常數），還是用 A2（協調者原本的版本，在 (c) 方向錯）。草案用的是 D。
2. 是否先跑 smoke：一臂讓控制器自由跑，一臂釘在 Y1，用控制器自己的 log 驗證 Y1 和 pmoe 的 T、讓出的時間、時鐘是否正常、SLO 檔是否讀到。

## G3 v2 smoke ×2 與正式 (a)+(c)（12-05，972328／972380／972415）

**smoke 972328（2 GPU，15.8 SU）**
- 未過：讓出時間和時鐘對不上。Y1 讓出窗的 Σ(bd+yield)/Σdt＝1.16–1.37，有 41／70 窗 yield 比窗還長。
- 原因：overlap schedule 下讓出開始時上一步 decode 還在 GPU 上，兩段時間重疊。
- 修正（`make_ph41y.py`）：等最後一筆 decode event 完成才開始計時，透過 `_VP_YK[3]` 探針。
- `smoke_check.py` 原本的 T_v 檢查只是把公式代回去，一定接近 1，已換成「不相交」不變式：Σ(bd+yield)/Σdt ≤ 1.05。
- 輸出逐位元相同；Traceback 只有關機時的 CancelledError。

**smoke 972380（重跑，約 15.7 SU）**
- 不變式 0.97–1.02，PASS；無非關機 Traceback；logprob 和 883011 等逐位元相同。
- Y1 的 T_v 0.50 → 0.59–0.62（重疊扣掉後）【已證】。
- r13 的 D 權重 w_v≈0.016，等於「+1 request」的下限（band 內沒有 request）。所以權重比其實是平滑項決定的，不是量到的密度。

**正式 972415（8 GPU，hgpn069，33:16，80×33.27/60×5＝221.8 SU；今日合計約 396 SU）**

v1 @90%／@99% goodput（req/s；k=7.5，ref＝同 job mixed solo）：

| | pd_prio_go g1／g5 | _kcD（ES9-D） | pd_prio_go g3／g7 | 雜訊（兩臂 pdgo 差） |
|--|--:|--:|--:|--:|
| (a) @90% | 12.67 | 12.49 | 12.92 | ±1.0% |
| (a) @99% | 10.31 | 11.39 | 10.73 | ±2.0% |
| (c) @90% | 3.59 | 3.50 | 3.47 | ±1.7% |
| (c) @99% | 3.00 | 0.56 | 2.38 | ±11.5% |

各負載點的明細見 `results/g3/ac_972415/rates.txt`（TTFT／TPOT／P99 TBT／tok/s／達標率）和 `score_v1.txt`。

**判讀**【已證】
- **(a)**
  - @90% 輸給兩臂 pdgo：−2.4%，雜訊 ±1%。
  - @99% 贏：+8%。r11 0.999 vs 0.987／0.989，r12 0.976 vs 0.960／0.958。
  - 但 r13 只有 0.822（vs 0.871／0.895），TTFT p99 3,083 ms，output 3,219 vs 3,316 tok/s。
  - 控制器在 r13 落到 pm40 約 11%，之後 r14–r16 卡在 pmoe／pm40（B 用完）。
- **(c) 守不住下限**
  - r4：達標 0.040（vs 0.733／0.698），TTFT p50 26.7 s，output 681 vs 987 tok/s。
  - r4.5：0.013（vs 0.540／0.458），TTFT p50 35.6 s，651 vs 1,111 tok/s。
  - r1 0.913、r3 0.935 也低於 pdgo（1.000／0.990–0.980）。
  - v1 @90% 看起來還在雜訊內，只是因為 3.0–3.5 還沒崩，內插掩蓋了 r4 的崩潰。
- **換階方向**
  - (a)：低中負載偏 Y2，r12–r13 偏 Y1。符合預期。
  - (c)：r1–r3 落在 pm85–pm40，r4／r4.5 卡在 pm40 有 61–72%。方向是限 prefill，但做過頭。
- **(c) 崩潰機制**
  - D 權重在 r4 變成 (1.07, 0.10)：TTFT 全部遠超 SLO，SLO 下方 band 裡沒有 request，w_l 掉到地板。
  - 結果是越限 prefill 佇列越長，w_l 越小，形成正回饋失控。
  - 同時 B 漲到 724：busy-time T 看不到排隊，所以控制器把 pm40 當成大贏。
  - 這是 D（band 密度）加上 busy-time T 的結構缺陷，不是雜訊。
- **不變式**
  - g2 PASS（1.01）。
  - g6 末段讓出窗 n=112 為 1.13（約占 g6 contended 窗的 0.8%）。【推論】該段 decode 不經 graph runner，探針看不到。未修，記錄。

**結論**
- ES9-D 不能出貨。(a) 有 +8% @99% 的訊號，但 (c) 高負載時佇列失控。
- X1 改寫要擋住這件事。反事實計數必須看得到佇列，busy-time T 不能單獨決定 TTFT 的反事實。這是 X1 上 GPU 前的阻擋項（見下節）。

## G3 X1 改寫：單一變數 x＋反事實計數（12-05，0 SU 草稿，`src/pd/bwa_ctrl7.py`，`src/pd/x1_eval.py`）

**設計**
- x＝prefill 份額在有序階梯上的位置：V2 < V1 < pmoe（原點）< Y4 < Y2 < Y1。
- 方向：用最近完成的 request 族群做反事實。TTFT×T_l/(T_l+dT_l)、TPOT×T_v/(T_v+dT_v)，dPass＝兩個 SLO 都過的 request 數變化。
- 判定：成對探測（區塊 2 窗，丟第 1 窗），corner test，LCB＝dPass(dT−kSE)>0 才移動，UCB≤0 拒絕。
- 拒絕後等待加倍，上限是讓探測只佔 eps 時間；偵測到負載變化（多尺度雙樣本檢定，誤報率＝eps）就回到原點重爬。
- 取代 ES9 的閘門、跳躍、C2、budget B 和 D 的 band。

**常數表**

| 類別 | 常數 |
|--|--|
| 使用者原則 | k＝2（信心）、eps＝0.0005（探測／誤報預算） |
| 實測 | 區塊 2／丟 1（換階一窗內生效，【推論】未單獨量） |
| 推導 | 停止條件（kSE 小於翻轉最近一個 request 所需的 dT）、t 分位數、負載檢定門檻 z(eps)、等待上限 |
| 手選（技術） | pmax_tech＝400 窗（x1_eval 中會撞到）、pop_cap 4000 |

**離線比較（新 seeds 100–104，模擬）**【推論】
- (a)：X1 0.990（0.986–0.996）vs ES9-D 0.934（0.902–0.953）。下限 0.880，上界 1.000。
- (c)：X1 0.905（0.890–0.913）vs ES9-D 0.895。下限 0.895，上界 0.932（V1 是重新計時得來的，推論）。
- (a)→(c) 切換：X1 離開 Y 階花 6–25 窗，其中一個 seed 花了 1,052 窗。
- k／eps 敏感度見 `results/g3/x1_eval.txt`。
- 規則改了 5 版才凍結：corner、per-pair、delta 法、Bonferroni looks。凍結版是 corner＋負載變化回原點。

**限制：上 GPU 前要先處理**
1. **模型檢查是循環的。** x1_eval 的 T_l＝solo TTFT/平均 TTFT（含排隊），再用同一個比例重新計時 TTFT，只能證明分布形狀不變。
   - 972415 (c) 正好顯示 busy-time T_l 看不到排隊。
   - 必須用 hook 實際量到的 dT（r13 內 Y1 vs pmoe）和 972380 g1 釘 Y1 臂的實測（TTFT p50 79.6 ms、TPOT 16.45 ms）對照。
2. **雜訊尺度錯了。** 模擬把 hook T 的 sd（0.085／0.054，T 量級約 0.6–0.8）加在 bench 代理 T（0.2–0.3）上，相對雜訊約 3 倍。應改成從 972380／972415 的分階窗抽樣。
3. **族群沒有延遲。** 實際 request 活約 4 s（約 80 窗），模擬裡卻是瞬間切換。
4. **ES9-D 基線和 rev_eval 不同。** (a) Y1 46–75% vs 94%，要對帳，或改用 972415 的 kcD 實測做基線。
5. **反事實要納入佇列。** TTFT 的反事實不能只用 busy-time T_l 縮放；佇列發散（到達率 > prefill 容量）時 x 不得再降。

**狀態**
- X1 不上 GPU，直到第 1、5 項有離線證據。
- 第 2–4 項做完後重跑 x1_eval。

### X1 阻擋項 1／5 的離線檢查（12-05，0 SU）

**資料**
- 972380 g0 r13 段（最後 70 s），各階的 contended 窗。
- 972415 g2 全程的同類統計，見 commit 內的分析指令輸出。

**發現**【已證】：busy-time T_l 的比例低估了 Y1 的 TTFT 收益。
- r13 Y1 vs pmoe：T_l 0.730 vs 0.635（+15%），prefill progress rate（ref ms／wall ms）0.513 vs 0.469（+9%）。
- 實測 TTFT p50：Y1 釘住臂 79.6 ms，pd_prio_go 150–157 ms（−47%）。
- 用 T 比例做反事實（TTFT×T_l/T_l'），只預測得到約 −13%。

**修正方向**【推論】：用 hook 自己量到的 prefill 忙碌比例 ρ 做排隊縮放，沒有新常數。
- r13 的 ρ：pmoe 0.663、Y1 0.460、Y2 0.540、Y4 0.540。
- 依 M/M/1，等待時間 ∝ ρ/(1−ρ)。Y1 相對 pmoe 的等待倍率是 0.43。
- 預測：TTFT_Y1 ≈ solo 36 ms＋(150−36)×0.43 ≈ 85 ms，實測 79.6 ms。只有一個點，pmoe 也只有 36 窗。
- 同一個式子在 ρ→1 時等待發散，也能說明 (c) pm40 的失控（第 5 項）。
- 下一步：在 X1 的 dpass 裡把 TTFT 拆成 solo 服務時間（用 T_l 比例縮放）加上等待（用 ρ/(1−ρ) 的比值縮放），探測時同時量 ρ 的成對差。
- 然後用 972415 的分階窗抽樣當雜訊（第 2 項），加上族群延遲（第 3 項），重跑 x1_eval。
- 驗證再用 972415 (c) 的 r4 段做回放，看會不會拒絕往 pm40 走。

## G3 X2：看得到排隊的反事實＋穩定性保護（12-05，`src/pd/bwa_ctrl8.py`，`src/pyhook45`）

**選 (i) ρ 排隊縮放，不選 (ii) 直接量達成率**
- 理由一：(ii) 每階要停約 4 s 以上（請求延遲）。依二項雜訊，判一個 5% 的差要約 30 s，探測代價大，追不上負載變化。
- 理由二：現有 log 沒有逐窗的完成請求，(ii) 無法離線驗證。
- X2 沒有權重：族群本身就是目標。族群只收在原點（不探測時）完成的請求，在其他階凍結，即 (A) 原則。

**模型與保護**
- TTFT′ = solo×T_l/T_l′ ＋ wait×f(ρ′)/f(ρ)，其中 f(r)=r/(1−r)，ρ′ = ρ×T_l/T_l′。ρ 只在承諾階量（候選階的 ρ 是積壓殘留）。
- 保護：被當前 x 餓的那一側，佇列訊號（prefill 看佇列頭等待，decode 看 decode 間隔）呈上升趨勢時，退一階並封鎖遠離方向。檢定門檻 z(eps) 來自雜訊估計。
- 接受移動後停留 ≥ 族群平均 TTFT＋16 窗，停留期間不探測。

**回放（`x2_replay.py`，972415 實窗，`results/g3/x2_replay.txt`）**
- (c) r4／r4.5：pm40 停留 0%（ES9-D 為 61–72%）【已證，回放】。
- (a) r14–r16：限 prefill 側 ≤13%（ES9-D r14 為 pm40 23%）。
- (a) r13：讓出側 51–54%，ES9-D 是 Y1 75%。

**smoke 972516**（2 GPU，10:30，約 17.5 SU）
- 無 Traceback；logprob 和 883011 逐位元相同；SLO 檔讀到。
- (a) r13：TTFT p50 137.8 ms，TPOT 14.44 ms，3,144 tok/s。
- (c) r4：TTFT p50 583 ms，TPOT 22.6 ms，1,007 tok/s。沒有崩潰（972415 的 ES9-D 在此點 TTFT p50 為 26.7 s）。

**但 X2 兩臂都沒離開原點**（accepts 0）【已證】
- 探測回放（`results/g3/sm_972516/x2_probe_replay_g0.txt`）：往 Y4 的成對探測量到 dT_l ≈ −0.02～−0.08，所以全部拒絕。
- busy-time T_l 在 2 窗一組的成對探測裡看不到讓出對 prefill 的好處。
- 各次資料不一致：972380 r13 Y1 +15%；972415 r13 Y4 −1%；972516 Y4 與 pmoe 持平（0.535 vs 0.528）。
- 但固定 Y1 在 (a) 的 TTFT 實測是 −47%。

**正式 (a)+(c) 先不送**
- X2 目前等於 pd_prio_go，正式跑只會確認這點（約 220 SU）。

**下一步候選**
- (1) 探測區塊拉長到推導出的排隊效應時間，並改看 ρ 與佇列頭等待的成對差（直接量 prefill 的牆鐘進度），不只看 busy-time T_l。
- (2) 改用 (ii)：直接量雙 SLO 達成率，停留時間由延遲加雜訊推出。
- 兩者都先用 972516／972415 的窗做 0 SU 檢查。

> [!superseded] 上節「正式 (a)+(c) 先不送」已被取代：11:2x 仍送了 972546（pack_x2_ac：每個場景 mixed／pdgo／X2／固定 Y1，36 分，最壞約 240 SU）。
> 這是刻意送的，不是誤送，理由有二：
> (1) 協調者要求加的固定 Y1 對照臂，在 (a)(c) 全負載點都還沒有同 job 的數據。它是 X3 回放的真值，也是新合格標準「(a) 接近固定 Y1」的分母。
> (2) 確認 X2 在全負載都不崩，特別是 (c) r4–r5（smoke 只測了 r4 一點）。
> pyhook45／bwa_ctrl8 和 smoke 用的一樣（md5 785d91d2／b81593f5），所以 X2 臂預期約等於 pdgo。

### X3 候選 (1) 的 0 SU 檢查（進行中）：探測改用牆鐘進度率
- 輸入改為 ref ms／wall ms：T_v×(bd+yield)/dt、T_l×bp/dt，取代 busy-time T。
- 972516 g0 r13 探測回放：pmoe→Y4 被接受（dT_l +0.048，LCB +3），busy-time 版是全部拒絕。
- 972415 回放（`results/g3/x2_replay_prog.txt`，連續模式）：(c) r4／r4.5 的 pm40 仍為 0%；(a) 讓出側 41–66%，還不夠強。
- 候選 (2)（直接量達成率）：現有 log 沒有逐窗的完成請求，無法回放，只能模擬。
- 等 972546 的固定 Y1 臂當真值後，再判斷哪一個值得上 GPU。

## G3 X2 正式 (a)+(c)（972546，hgpn021，30:59，80×30.98/60×5＝206.6 SU；今日合計約 620 SU）

v1 goodput（req/s；k=7.5，ref＝同 job mixed solo；雜訊底取 972208／972415 的兩臂 pdgo：(a) ±1%、(c) ±1.7%）：

| | pd_prio_go | X2 | 固定 Y1 | mixed |
|--|--:|--:|--:|--:|
| (a) @90% | 12.93 | **15.61** | 15.31 | 15.78 |
| (a) @99% | 10.31 | 9.67 | 15.00 | 15.08 |
| (c) @90% | 3.56 | **3.39** | 3.22 | 3.15 |
| (c) @99% | 3.00 | 2.25 | 3.02 | 3.02 |

明細見 `results/g3/ac_972546/rates.txt`、`score_v1.txt`、`rung_by_rate.txt`。

**判讀**【已證】
- **(a) 達標。** X2 @90% 比 pdgo +20.7%，比固定 Y1 +2.0%。
  - X2 在 r13–r16 有 Y1 40–52%、Y2 13–27%（smoke 的 r13 只跑 70 s，還沒爬上去）。
  - r13：達標率 0.971（pdgo 0.895、Y1 0.996），TTFT p50 100 ms（pdgo 155）。
  - @99% 輸 Y1 很多（9.67 vs 15.00）：r11–r12 還停在原點，r16 掉到 0.862。
- **(c) 未達標。** X2 @90% 比 pdgo −4.8%，超出雜訊。
  - r3.5／r4／r4.5 達標率 0.880／0.675／0.425，pdgo 為 0.927／0.710／0.480。
  - 多掉的主要是 TPOT：TPOT 未達 34／72／163（pdgo 12／28／113）。
  - 原因：X2 在 r4–r5 漂到 Y4／Y2（40–47％、25–30%），decode 保護沒觸發（g6 guards 0）。
- **沒有崩潰。** (c) r4／r4.5 的 TTFT p50 491／581 ms，ES9-D 是 26.7／35.6 s；pm40 為 0%。
- 固定 Y1 在 (c) 比 pdgo −9.6%，符合預期，主要掉 TPOT。
- 不變式：g2 1.02 PASS；g6 1.06 剛好超出 1.05（同 972415 g6 的末段現象）。

**結論**
- X2 在 (a) 等於「學到固定 Y1」；在 (c) 小輸 pdgo，因為往讓出側漂、TPOT 受損。
- (c) 的問題在反事實：busy-time T_v 低估了讓出對 TPOT 的傷害（TPOT 接近 SLO 時，累積在邊緣的請求被推過線），加上 decode 保護的訊號不夠靈敏。
- 下一步（X3，0 SU）：
  - TPOT 反事實改用 decode 的牆鐘進度率。
  - decode 保護改看 TPOT 未達的趨勢。
  - 用 972546 的 Y1／pdgo 臂當真值回放：(c) 不得往 Y 漂，(a) 保持 r13+ 偏 Y。

## G3 X3：decode 側直接量 decode 間隔（12-05，`src/pd/bwa_ctrl9.py`，972794 已送）

**動機**【已證】
- 972546 (c) 的 X2 在 r4.5–r5 承諾到 Y 側：r4.5 Y4 20%＋Y2 23%，r5 Y4 60%。
- busy-time T_v 低估了讓出對 TPOT 的傷害。r4.5 Y4 vs pmoe：T_v 只差 16%，decode 間隔差 22%；Y2 為 20% vs 33%。

**改法**
- 成對探測改記 decode 間隔（log 裡 raw[0]＝間隔／TPOT SLO）：TPOT′＝TPOT×mean(gap′)/mean(gap)。這是直接量結果，不是模型。
- SE 用 delta 法。不用逐窗 1/gap：重尾，曾因離群值接受 Y4。

**回放**（972546 實窗，`results/g3/x3_replay_972546*.txt`）
- 以時間最近的窗配對（`X2_TNEAR=1`）。原本的循環取窗會把不同時刻的窗配成對，混入非穩態，假接受。
- 承諾階停留：
  - (c)：X3 在 Y 側 0–20%（X2 回放 6–29%）。pm40 全部 0%。
  - (a) r13+：X3 只有 0–25%（X2 回放 11–59%）。
- **回放對 (a) 不可信。** 同一份回放裡 X2 在 (a) r13+ 是 11–59%，GPU 實測卻是 56–86%；(c) r5 回放 29% vs 實測 69%。
- 所以回放只用來檢查安全性：(c) 不往 Y 漂、不進 pm40，這兩項都通過。(a) 交給 GPU 判定。

**(c) 讓出時間 1.06 的成因**
- 「decode 沒走 graph runner」的假設不成立：超標窗的 decode bs 分布（中位數 14，最大 64）和正常窗一樣，都在 graph 範圍內。
- 逐窗超標在 (a) 也常見（788 窗），屬於時間歸窗的問題。只有 ρ_d≈1 的重度互搶時，各段加總才超過 1.05。
- 成因未查清，未修。X3 的 decode 側不再用 T_v，所以這個問題不影響 X3 的決策。

**GPU**
- 跳過 smoke：hook 只多了類別切換（`VP_BWA_W=X3`），observe 介面不變，已做離線單元測試。
- 正式 972794（pack_x3_ac：每個場景 mixed／pdgo／X3／固定 Y1，36 分，最壞約 240 SU）。
- 監看：X3 臂在跑完前出現 Traceback 就 scancel。

## G3 X3 正式 (a)+(c) 結果（972794，hgpn056，31:20，80×31.33/60×5＝208.9 SU；本帳號今日合計約 829 SU）

v1 goodput（req/s；k=7.5，ref＝同 job mixed solo）。注意：每個場景只有**一個** pdgo 臂（mixed 臂沒換掉）。

| | pd_prio_go | X3 | 固定 Y1 | mixed |
|--|--:|--:|--:|--:|
| (a) @90% | 12.88 | **15.39** | 15.37 | 15.54 |
| (a) @99% | 10.00 | 10.50 | 15.02 | 15.05 |
| (c) @90% | 3.30 | **3.53** | 3.22 | 3.15 |
| (c) @99% | 2.58 | 2.46 | 3.02 | 3.01 |

good output tok/s（out tok/s × 達標率）：
- (a) r13／r14／r15：pdgo 2951／2988／2736，X3 3081／3378／3608，Y1 3305／3440／3690。
- (c) r3.5／r4／r4.5：pdgo 783／673／492，X3 844／714／536，Y1 720／586／397。
- throughput 三臂相同（(a) r13 約 3316，(c) r4 約 988 tok/s）。

明細：`results/g3/ac_972794/`（`rates.txt`、`score_v1.txt`、`rung_by_rate.txt`、`committed_by_rate.txt`、`invariant_g2/g6.txt`）。
承諾 rung 依 `x.i` 用 `src/pd/committed_by_rate.py` 算。

**判讀**
- (a)【已證，n=1】X3 @90% 比 pdgo +19.5%，和固定 Y1 打平（+0.1%）。保住 X2 的 +20%（972546 X2 +20.7%）。
  - r14／r15 達標 0.982／0.972（pdgo 0.868／0.736）。
- (a) @99% 輸 Y1 很多（10.50 vs 15.02）。
  - r5–r13 承諾 rung 100% 在原點 pmoe，r13 達標 0.929。X2 在 972546 的 r13 已離開原點。
  - X3 在 r2.5–r13 共 reject 24 次、accept 0 次（`x.r` 1→25）；r14–r16 才 accept 7 次。
  - 哪一側讓檢定否決（TPOT' 還是 TTFT'，或 flip 規則）沒有記錄（`self.last` 沒寫進 log），待補。
- (c)【已證，n=1】下限守住：X3 3.53，同 job pdgo 3.30，972546 pdgo 3.56。
  - 增益【未證】。同 job 是 +7.0%，對 972546 的 pdgo 是 −0.8%。
  - pdgo 在兩個 job 間差 −7.3%，同時 Y1（3.22／3.22）和 mixed（3.15／3.15）都重現。差異來自 pdgo 的 r3.5（0.927→0.845）。
  - 統一用 972546 的 ref 重算，仍是 pdgo 3.33 vs 3.56，所以不是 ref 漂移。單臂 pdgo 的跨 job 散布遠大於先前以為的 ±1.7%。
- (c) 機制：X3 仍往 Y 側承諾。
  - r3.5 Y4 34%、r4.5 Y4 39%、r5 Y2 22%＋Y4 19%＋Y1 5%。
  - 實際 rung 時間（含 probe）在 Y 側更多，例如 r3.5 Y4 46%＋Y2 12%。
  - 但達標率在 r3.5–r4.5 都高於同 job pdgo（0.910／0.723／0.482 vs 0.845／0.682／0.443）。TTFT 未達少很多（5／21／7 vs 25／34／23），TPOT 未達多一些。
  - 所以「X2 在 (c) 輸是因為往 Y 漂」這個先前的歸因要存疑：X3 漂得差不多，卻沒有輸。
- 不變式：g2 worst 1.01 PASS；g6 worst 1.07 FAIL（ph2 讓出段 1.06）。和 972546 g6 一樣，成因未查清，仍待查。
  - 全窗加總的臨時算法是 0.974／0.951，但那不是 smoke_check 的指標，不能拿來說已解決。
- 4 個臂（g0／g1／g3／g6）的 server log 各有一次 Traceback，都是收尾時的 starlette lifespan `CancelledError`，不是錯誤。

**下一步**：確認趟 973004（`jobs/bwa_x3ac2_pack.job.sh`，`pack_x3_ac2.lst`，TAG=b3b）。
- 規格同 972794，但每個場景的 mixed 改成第二個 pdgo 臂，用來量同 job 內的 pdgo 散布。
- v1 ref 固定用 972794 的 mixed solo。
- 最壞 240 SU，送出後本帳號今日累計最壞約 1,070 SU。
- 控制器不改：X3 @90% 在兩個場景都已不輸任何固定臂，先確認這個資料點。

## G3 X3 確認趟（973004，hgpn070，31:37，80×31.62/60×5＝210.8 SU）＋與 972794 合併

規格同 972794，每個場景的 mixed 換成第二個 pdgo 臂。v1 ref 固定用 972794 的 mixed solo。

| v1 goodput（req/s） | pdgo A | pdgo B | X3 | 固定 Y1 |
|--|--:|--:|--:|--:|
| (a) @90% | 12.98 | 12.96 | **15.42** | 15.37 |
| (a) @99% | 10.31 | 10.73 | 11.00 | 15.02 |
| (c) @90% | 3.54 | 3.29 | 3.45 | 3.24 |
| (c) @99% | 3.00 | 2.25 | 2.75 | 3.02 |

合併三個 job（972546／972794／973004）的 pdgo，(a) 4 臂、(c) 4 臂：
- (a) @90%：pdgo 12.93／12.88／12.98／12.96，散布 ±0.4%。X3 15.39／15.42，比 pdgo 平均 12.94 高 **+19.1%**，遠超雜訊【已證，n=2】。
  - X3 和固定 Y1（15.37／15.37）打平。
- (a) @99%：pdgo 10.31／10.00／10.31／10.73（平均 10.34）。X3 10.50／11.00（平均 10.75，+4%，在 pdgo 散布邊緣）。Y1 15.02。
- (c) @90%：pdgo 是**雙峰**，3.56／3.30／3.54／3.29。
  - 同峰內的各負載點未達數幾乎一模一樣：B 峰兩次 r3.5 都是 25/36/1，r5 都是 27/45/316；A 峰 r5 是 29/49/308 與 29/53/304。
  - 所以 pdgo 單臂的「雜訊」其實是落到哪一條軌跡【推論：近乎決定性的兩種排程軌跡；同一 pack 行、同一 g 槽位都出現過兩種】。
  - X3 3.53／3.45，平均 3.49，比 pdgo 四臂平均 3.42 高 +2%，在雙峰範圍內 → **下限守住【已證，n=2】，增益不顯著**。
- (c) @99%：pdgo 3.00／2.58／3.00／2.25；X3 2.46／2.75，在範圍內偏低。

**機制**
- 973004 (c) 的 X3 幾乎不動：只有 r4 有 12% 時間停在 Y4，其他都 100% 在原點。972794 那次在 r3.5／r4.5 漂到 Y4 34–39%。
  - 兩次 (c) 分數差不多，所以 (c) 的 Y4 漂移對分數影響不大。
- (a) 兩次都在 r1–r13 承諾 100% 原點、accept 0 次，r14 起才出手。@99% 輸 Y1 的原因就在這段。
- **更正（972794 節）**：`x.r` 是負載偵測器的 reset 次數，不是 reject 次數。「reject 24 次」應為「reset 24 次」，reject 次數沒有記錄。
- 新線索：負載偵測器在固定負載下也頻繁 reset。
  - 973004 (a) r11 一段（約 2,300 窗）reset 10 次，r5 5 次，r13 4 次；r14–r16 每段只 1 次，而 accept 都發生在 r14 之後。(c) r3 7 次、r3.5 9 次。
  - 設計上的誤報率是每次檢定 eps＝0.0005，實測遠高於此【推論：窗間 T 自相關（排隊動態），獨立樣本的 SE 低估】。
  - reset 會讓 waits 歸零、清掉 guard 狀態。它和「不出手」的因果還沒證。
- 不變式：g2 1.01 PASS；g6 1.06 FAIL（ph2 讓出段），第三次重現，仍待查。

**下一步**：973185（2 GPU，`jobs/bwa_x3l.job.sh`，`pack_x3l.lst`，TAG=b3l，最壞 60 SU）。
- 跑 X3L（`src/pd/bwa_ctrl10.py`），行為和 X3 相同，但每個 probe 的決策都寫進 log 的 `xd` 欄。
- 記錄內容：r／why（lcb>0、ucb<=0、flip、pmax、rho>=1、nopop），以及 n、dv、sv、dl、sl、lcb、ucb、fv、fl、rho。
- pyhook45 新增 `VP_BWA_W=X3L` 和 `xd` 欄位；X2／X3 的行為不變。

## G3 X3L 診斷（973185，2 GPU，28:14，20×28.23/60×5＝47.1 SU）與 X4

X3L＝X3＋每個 probe 的決策記錄（log 頂層欄位 `xd`，`src/pd/x3l_decisions.py` 彙整），行為與 X3 相同。

**第三個 X3 複本**（ref 固定用 972794 的 mixed solo）：
- (a) @90% **14.01**／@99% 10.50。前兩次是 15.39／15.42。
  - 這次到 r15 才第一次 accept，r14 以前 100% 在原點；前兩次是 r14 就出手。
  - 所以 (a) 的 +19% 實際是 3 次中 2 次。離開原點的時點落在 r13–r14 附近，直接決定 @90%。
- (c) @90% 3.37／@99% 2.58，在 pdgo 雙峰 3.29–3.56 之內。

**xd 判讀【已證】**（`results/g3/x3l_973185/decisions_a.txt`、`decisions_c.txt`）
- (a) r1–r11 往 Y 的 probe 全部以 `ucb<=0` 被拒，而且 UCB 剛好是 0：母體裡沒有任何一個請求可能翻轉。
- (a) r12–r14 的拒絕是 `pmax`：n＝100 時 LCB 0、UCB 1–4（母體約 1,000–1,400）。這時 prefill 側增益已經量得出來（dl ＋0.015～＋0.028，SE 0.005–0.009）。
- TPOT 側沒有否決（被拒的不是 LCB<0 的情形）；負載偵測器的 reset 不在拒絕路徑上。
- **原因是證據過期**：
  - 母體 POP（4,000 筆，只在原點非 probe 時餵）到 r11–r13 時大多還是 r1–r8 的請求，而那些請求都遠低於 SLO。
  - ρ 是最近 4,000 個非 probe 窗的平均：r13 決策用 0.22，同時段窗口實測 0.47（`rho_staleness.txt`）。
- 0 SU 換輸入回放（`src/pd/x3l_swap_replay.py`，`swap_replay_a/c.txt`）：
  - 只把母體換成當前負載的請求（A），r12／r13／r14 各有一個 n＝100 的 probe 變成 accept（LCB 4／5／5）。r11 也有一個 n＝2 的 probe 翻成 accept。
  - 再換成當前 ρ（B）結果一樣；換成由母體等待反推的 ρ_eff（C）時增益放大 2–4 倍。
  - (c) 在三種換法下都沒有多出往 Y 的 accept。
- ρ 的尺度：母體實測的平均等待／s_l 約 2.4–4.3，而 ρ/(1−ρ) 只有 0.7–1.1（M/M/1 低估約 3 倍）。這次先不換模型。
- 自相關修正的 SE（`src/pd/detector_replay.py`）兩種估法都不能用：
  - 用 reset 以來的序列估 VIF，序列本身含負載階躍，VIF 被灌大，(a) 11 個真實階躍只偵測到 4 個；
  - 改用區塊去均值的殘差，VIF≈1，結果和原版完全相同。
  - 偵測器維持原樣，reset 和「不出手」無因果。
- **TPOT 趨勢保護沒有做**：xd 顯示 TPOT 側沒有否決，(c) 也沒有因 TPOT 往 Y 漂而輸，目前沒有需要它的證據。

**X4**（`src/pd/bwa_ctrl11.py`，pyhook45 `VP_BWA_W=X4`）只加一條規則，沒有常數：反事實的證據取自和配對 T 測量同一段時間。
- 母體＝這次 probe 的原點區塊裡完成的原點請求。hook 新增 `pop_in_probe` 與累計計數 `popn`。
- ρ＝probe 期間各窗的平均。
- 母體為空時 probe 繼續，直到既有的 probe 長度上限。
- 其餘（X3 的 decode 側、guard、dwell、偵測器）不變，決策記錄照開。
- 離線單元測試通過。
- 測試趟 973423（2 GPU，`jobs/bwa_x4.job.sh`，`pack_x4.lst`，TAG=b4x，最壞 60 SU）。

## G3 X4 測試（973423，2 GPU，28:23，約 47 SU）—— 未通過，不送 8 GPU 正式

v1 goodput（ref＝972794 mixed solo），n=1：
- (a) @90% **14.05**／@99% **9.50**。X3L 14.01／10.50，X3 前兩次 15.39／15.42。
- (c) @90% 3.53（pdgo 雙峰 3.29–3.56 內）／@99% **2.20**。
- @99% 在兩個場景都低於每一個 pdgo 臂：(a) 9.50 vs 10.00–10.73，(c) 2.20 vs 2.25–3.00。

判讀【已證】（`results/g3/x4_973423/`）
- (a) 有更早離開原點：r13 承諾 Y4 29%、r14 66%。X3L 是 r15 才離開。
- **但永遠停在 Y4，到不了 Y2／Y1。** 只停在 Y4 沒有收益：
  - r14 時 X4（Y4 66%）0.902，X3L（100% 原點）0.901；
  - X3 那兩次好的趟，r14–r15 走到 Y2／Y1，是 0.939–0.982。
- 原因是設計缺陷：hook 只在 `i == o` 時餵母體。離開原點後，probe 期間的母體永遠是空的，probe 只能跑到上限再被拒。
  - 這條路徑在 logger 之前就 return，所以 `xd` 沒有任何 i≠5 的記錄。
- 中低負載變差：r11–r13 承諾在原點時達標 0.980／0.954／0.902，X3 是 0.988–0.990／0.965–0.977／0.918–0.932。
  - 往 Y 的拒絕幾乎都是 n=2、母體 1–12 筆的 `ucb<=0`。
  - probe 期間的母體太小，短 probe 一律被拒，等待時間跟著加倍。
- (c) 完全沒離開原點，沒有多出往 Y 的移動。
- 實際大小的母體回放（`src/pd/popsize_replay.py`，`popsize_replay.txt`）：
  - 「reset 以來」或「probe 以來」兩種規則，都只有 n=100 的長 probe（母體 170–220）在 r12–r14 被接受（10 個種子中 6–8 個）；(c) 都沒有。
  - 但在 GPU 上，短 probe 先被拒、等待加倍，長 probe 變少，所以實際只有 r13、r15 各 accept 一次。

結論：X4 不升級。X3 仍是紀錄上最好的控制器：(a) @90% 三次中兩次 +19%，(c) 下限守住。

## G3 X5（協調者 12-05 同意：母體在任何已承諾的 rung 都收集）

`src/pd/bwa_ctrl12.py`，pyhook45 `VP_BWA_W=X5`；以 X3 為基底，加 X3L 的決策記錄。兩部分如下，0 SU 證據顯示兩者都需要。

1. **母體來源與重啟**
   - 母體＝在已承諾的 rung、非 probe 時完成的請求。
   - 承諾點一變（accept 或負載偵測 reset），母體就重啟：hook 在 (i, resets) 改變時清空 POP。
   - 只放寬 rung、不重啟的話，r11–r13 的母體仍是 r1–r8 的舊請求（`swap_replay_a.txt`：LCB 0 → pmax 拒；換成當前負載的請求是 LCB 4–5）。
   - 這和 X4 的「probe 期間母體」不同。
2. **缺證據視為未決，不拒絕**
   - 條件：UCB≤0，而且母體一個 SLO 未達都沒有、筆數又少到排除不了 1% 的未達率。這種情況繼續量，直到既有的 probe 長度上限。
   - 門檻：N < ln(1/α)/0.01，α＝1−Φ(k)。這是 rule of three 的推廣，0.99 是 v1 @99% 的計分定義；k＝2 時 N<378。
   - 空母體同樣處理。
   - 來由：X4 973423 的短 probe（母體 1–12 筆）被拒，等待時間跟著加倍。

保留三層防護：全部未達時雙向翻轉數為 0 → 停住；穩定性保護；負載偵測 reset → 回原點。

**0 SU 回放**（`src/pd/popsize_replay.py` 的 reset 規則＋未決規則，`results/g3/x5_replay.txt`；真值取自有 `xd` 的 973185／973423）
- 973185 (a)：長 probe 在 r12／r13／r14 各接受一次（10 個種子中 6／8／8 個）。r8–r12 的短 probe 拒絕有 11＋30＋9 個改判未決，會讓 probe 拉長。
- 973185 (c)：沒有任何往 Y 的 accept。r1.75–r3.5 有 33 個改判未決；r4 以後母體已有未達，不改判。
- 973423 沒有長 probe，所以沒有 accept；(c) 同樣沒有。
- 回放的限制：
  - 972546／972794／973004 沒有決策記錄，只能比分數；
  - 離開原點後的決策（i≠5）沒有真值記錄；
  - 未決規則拉長 probe 之後的動態，無法從 log 重放。
- 單元測試：離開原點後也有決策（i=6），會來回移動。

2 GPU 測試 973574（`jobs/bwa_x5.job.sh`，`pack_x5.lst`，TAG=b5x，最壞 60 SU；送出前今日約 1,134 SU）。
合格（協調者）：(a) @90% 兩趟都 ≥ 固定 Y1 −2%（≥15.06）；(c) @90% ≥ pdgo 雙峰下緣 3.29；@99% 不低於 pdgo 範圍下緣（(a) 10.00、(c) 2.25）。

### X5 測試結果（973574，2 GPU，28:58，約 48 SU）—— 未通過

- (a) @90% **12.75**／@99% 10.31。12.75 低於 pdgo 的 12.88–12.98，破下限 −1.2%。
- (c) @90% 3.52（守住）／@99% **2.20**，低於 pdgo 下緣 2.25。
- 兩個場景都沒有離開原點（committed pmoe 100%）；整趟 (a) 只有 17 次 probe、3 筆決策。
- **原因【已證】：母體斷炊。**
  - 25,884 窗中有 25,561 窗母體是 0；log 末尾「population 0／1」。
  - hook 只在非 probe 時餵母體，而「未決」的 probe 結束不了。
  - probe 長度上限算的是完整配對（兩側都忙的窗），低負載時累積很慢；空母體被判未決 → probe 一直不結束 → 母體一直沒有。
  - 結果 92–100% 的窗都在 probe，鄰階佔了一半時間，所以 (a) 破下限。
- 這條路徑在 logger 之前就 return，所以 `xd` 幾乎是空的。

**X5b**（`src/pd/bwa_ctrl13.py`，`VP_BWA_W=X5b`）：GPU 證明以下兩件事都需要。
1. probe 期間在已承諾 rung 的區塊裡也餵母體（沿用 X4 的餵法），但不在 probe 開始時截斷：母體仍是承諾點上次改變以來的全部請求。
2. probe 長度上限改算 probe 的窗數（pos），數值同 pmax_tech，時間有界。

另外，到上限而沒有可用母體或配對的 probe 也寫進決策記錄（`cap-nopop`／`cap-nopairs`）。
- 單元測試：低負載 probing 20%，中負載 46%、會 accept。
- 2 GPU 測試 973658（`jobs/bwa_x5b.job.sh`，`pack_x5b.lst`，TAG=b5y，最壞 60 SU）。

## G3 M：極簡對照控制器（協調者 12-05：X2→X5b 每版補一條規則，違反「函數簡單、規則少」）

`src/pd/bwa_ctrl14.py`，`VP_BWA_W=M`，不做 probe、不用反事實模型。
- **決策**：在已承諾點，用承諾點上次改變以來完成的請求計數：a＝只有 TTFT 未達，b＝只有 TPOT 未達，c＝兩者都未達。
  - a−(b+c) > k√(a+b+c) → 往讓出側（Y）走一階；
  - b−(a+c) > k√(a+b+c) → 往限 prefill 側走一階；
  - 其他情況（沒有未達，或兩種都有）不動。
  - 這是用控制器原本的 k（2.0）做的符號檢定，沒有新常數。「TPOT 有餘裕」的意思是：牽涉 TPOT 的未達只是少數。
- **沿用 X2 不變**：穩定性保護、負載 reset → 回原點、移動後的 dwell（證據的平均 TTFT 換算成窗數＋16）。dwell 期間不做決策。

**0 SU 回放**（`src/pd/m_replay.py`，`results/g3/m_replay.txt`；用 972546／972794／973004 固定臂（pdgo＝原點、Y1）的各負載點未達類型）
- (a)：
  - 在原點時 r11–r16 全部判「往 Y」：未達全是 TTFT，例如 r13 是 101–110/0/0。
  - 在 Y1 時 r11–r15「不動」（0–6 筆未達）；r16 判「往限 prefill」（1–3/257–295/0），退到 Y2。
  - 預測 r11–r15 停在 Y1、r16 在 Y1／Y2 之間 → 接近固定 Y1（@90% 15.37／@99% 15.02）。r16 有機會比 Y1 好（X3 在 Y2 76% 時是 0.864，Y1 是 0.74）。
- (c)：
  - 在原點時 r3.5–r5 都「不動」：兩類都有未達，或差距不顯著。
  - r3 有 2/4 個複本判「往 Y」（Y1 在 r3 是 1.000，比 pdgo 好）。
  - 973004 A 臂在 r4.5 判「往限 prefill」。限 prefill 側沒有固定臂真值，靠穩定性保護兜底。
  - 在 Y1 時 r3.5–r4.5 都判「往限 prefill」，會退回原點。
  - 預測 (c) ≈ pdgo（落在雙峰內），r3 可能更好。
- **風險（@99%）**：
  - 原點在 r11 的達標只有 0.985–0.989（<0.99），所以 M 必須在 r11 就離開原點。
  - 預估需要約 270–360 筆請求（約 25–33 秒），但 X3L 在 r11 平均每約 7.7 秒（約 85 筆）reset 一次。
  - 所以 r11 可能常被 reset 拉回原點，@99% 可能卡在 r11；@90%（r13 以上只需約 40 筆）不受影響。
- **和 X3／X5b 比**：預測的 (a) @90% 不輸 X3（≈Y1），@99% 可能明顯較好；(c) ≈ pdgo。符合協調者「不輸就測 M」的條件。
- 已備妥 2 GPU 測試：`jobs/bwa_m.job.sh`、`pack_m.lst`，TAG=b6m，等 973658 結束才上傳 hook 並送出。

### X5b 測試結果（973658，2 GPU，28:55，約 48 SU）—— 未通過

- (a) @90% **14.50**／@99% 10.73。合格線是 ≥15.06；X3 為 15.39／15.42／14.01。
- (c) @90% 3.37（守住，在雙峰內）／@99% **2.13**，低於 pdgo 下緣 2.25。
- (a) 第一次真的走到 Y2：r14 承諾 Y2 94%，達標 0.978（pdgo 0.86–0.88）。r11 Y4 40%，0.989。
- 但 r15／r16 被負載 reset 拉回原點：r15 原點 60%（6 次 reset），r16 原點 100%。達標只有 0.821／0.580，Y1 是 0.99／0.74。
  - **現在綁住表現的是 reset → 回原點**：控制器一旦走得動，固定負載下的誤 reset（每段 3–6 次）就把它拉回來。
- (c) r4 有 4% 時間在 pm85，達標 0.605，低於 pdgo 的 0.675–0.710。@99% 未過。
- M 也保留了 reset → 回原點，同樣會受這個影響。
- 監看事故：第一版監看在 ssh 暫時沒回應時，把 squeue 的空輸出當成 job 已消失，提早報結束。已改成以 sacct 狀態為準（scratchpad jwait5）。

M 的 2 GPU 測試 973751 已送出（最壞 60 SU）。

## G3 M2（M′）：M 拿掉負載偵測／reset（協調者 12-05 自主授權：若 M 被 reset 拉回原點就直接做）

`src/pd/bwa_ctrl15.py`，`VP_BWA_W=M2`，比 M 少一條規則。
- 證據：dwell 之後，在已承諾點完成的請求，每湊滿 N 筆做一次符號檢定，然後換一個新區塊；移動時清空。
  - N ＝ (⌊k²⌋＋1)/(1−0.99) ＝ 500（k＝2）。意思是：符號檢定要判得出結果，最少要 5 筆同一類的未達；在 v1 @99% 的 1% 未達率下，這需要 500 筆請求。沒有手挑的數。
- 穩定性保護保留。負載改變時，下一個區塊的未達類型會反映出來，M2 會自己走回去。
- **每 N 筆只檢定一次，不是每來一筆就檢定**：每筆都檢定是多次檢視，會灌高誤移動率。
  - 0 SU 時間線回放中，逐筆版在 (c) r3.5–r4 走進限 prefill 側 4/4 次；區塊版 0/7。

**0 SU 時間線回放**（`src/pd/m2_sim.py`；`results/g3/m2_sim.txt` 是逐筆版、`m2_sim_full.txt` 是區塊版）
- 方法：用 972546／972794／973004 固定臂的請求依到達順序重放。承諾在原點時取 pdgo 的同序號請求，在 Y1 取固定 Y1 的。
- 【假設】Y4／Y2 沒有這個組態的固定臂，分別以 1/3、2/3 的機率取 Y1 的請求，其餘取原點的；限 prefill 側沒有數據，只計步數。
- 不模擬 guard。rate 階梯照順序跑、不 reset，狀態會帶到下一段，和 GPU 上一樣。
- (a) 區塊版（三個 job 幾乎一致）：
  - r11 原點 80%／Y4 20%，0.988–0.990；
  - r12 Y2 69%／Y4 31%，0.984–0.988；
  - r13 Y1 68%，0.990–0.992；
  - r14／r15 Y1 100%，1.000／0.992–0.999；
  - r16 Y1 83%／Y2 17%，0.68–0.72。
  - → **r15／r16 不會再被拉回原點**。@90% 預測 ≈ 固定 Y1；@99% 取決於 r11–r12 能不能 ≥0.99，在邊界上。
- (c) 區塊版：
  - 不進限 prefill 側（0/7 次）；
  - pdgo A 峰那臂一直在原點（r3.5 0.925、r4 0.710）；
  - B 峰的兩臂在 r3.5–r4 有約 63% 時間停 Y4，達標 0.838–0.843／0.680–0.685，和 pdgo B 峰的 0.845／0.675–0.682 持平。
  - → **(c) r4 不進限 prefill 側，達標不比 pdgo 差**（Y4 的成績是假設內插出來的）。
- 2 GPU 測試已備妥（`jobs/bwa_m2.job.sh`，`pack_m2.lst`，TAG=b7m）。等 973751（M）結束：如果 M 被 reset 卡住就送 M2；如果 M 本身就過，直接送正式。

### M 測試結果（973751，2 GPU，29:15，約 49 SU）

- (a) @90% **15.05**／@99% **9.67**：
  - @90% 比合格線 15.06（Y1−2%）只差 0.01；
  - @99% 低於 pdgo 下緣 10.00（r11 只有 0.982）。
- (c) @90% **3.58**／@99% **3.00**：@90% 高於 pdgo 雙峰上緣（3.56），@99% 和 pdgo 範圍上緣持平。
- **被 reset 卡住【已證】**：
  - (a) 各段 reset 次數：r11 31 次、r12 23、r13 24、r14 19。
  - r13 承諾原點 75%、r14 61%，r15 才有 Y1 59%。
  - (c) r3 有 52 次 reset。
  - M 每個窗都跑偵測器，沒有 probe 中斷，所以 reset 比 X3 多很多。
- (c) 只有零星幾步進限 prefill 側（r4.5 pm85 5%／pm70 2%），沒有造成達標下降：r4.5 0.487 vs pdgo 0.430–0.480。
- 依協調者授權直接送 M2：973863（2 GPU，`jobs/bwa_m2.job.sh`，TAG=b7m，最壞 60 SU）。

### M2 測試結果（973863，2 GPU，28:54，約 48 SU）—— 未通過

- (a) @90% **12.92**（＝pdgo）／@99% 10.14。
- (c) @90% 3.53／@99% **3.00**，守住，@99% 和 pdgo 範圍上緣持平。
- **原因【已證】：穩定性保護把每一步都退回去。**
  - (a) 6 次往 Y 的移動，全部在 0.8–14 秒後被 guard 退回原點。
  - 往 Y 方向被封鎖的窗佔 38%（10,116／26,341），r12 是 82%。
  - X2 的 guard 用 decode gap 做趨勢檢定，有兩個機制出問題：
    1. 移動後 guard 照樣在 dwell 期間跑，把讓出本身造成的 gap 階躍讀成上升趨勢 → 退回；
    2. 在原點時，只要 gap 有上升趨勢就封鎖往 Y。gap 序列自相關，誤判頻繁，和負載偵測器是同一類問題。
  - M 測試時 reset 頻繁，每次都把 blk 清掉，反而讓它沒被鎖住；M2 拿掉 reset 之後，這個問題才浮現。
- (c) 全程停在原點，每 500 筆一次的決策全是「不動」。

**M2b**（`src/pd/bwa_ctrl16.py`，`VP_BWA_W=M2b`）：guard 只留它的本職，又少一條規則。
- 留下的：在限 prefill 側時，prefill 佇列上升 → 退一階（防 972415 ES9-D 在 pm40 的崩潰，TTFT p50 26.7 s）。
- 拿掉的：
  1. decode 側的 guard：decode 側不會失控（batch 有上限；固定 Y1 在 r16 是 TPOT 未達，但沒有崩潰），而 TPOT 有沒有餘裕本來就是決策規則的條件；
  2. 原點的封鎖：理由同上；
  3. dwell 期間的 guard；dwell 結束時清空序列。
- 單元測試：decode gap 自相關、而且每換一階就有階躍時，不再把往 Y 的移動退回（guards 0）。
- 2 GPU 測試 973946（`jobs/bwa_m2b.job.sh`，TAG=b7n，最壞 60 SU）。

### M2b 測試結果（973946，2 GPU，29:02，約 48 SU）—— 通過

| | (a) @90% | (a) @99% | (c) @90% | (c) @99% |
|--|--:|--:|--:|--:|
| M2b | **15.32** | **11.75** | **3.41** | **2.75** |
| 合格線 | ≥15.06 | ≥10.00 | ≥3.29 | ≥2.25 |

- (a) 走法和 0 SU 回放一致：
  - r2.5 就走到 Y4，r11 還在 Y4，達標 0.996；
  - r12 Y4 79%／Y2 21%（0.988），r13 Y2 78%／Y1 22%（0.987），r14 Y1 100%（1.000）；
  - r15 Y1 64%／Y2 36%（0.973），r16 Y1 87%（0.748，Y1 是 0.74）。
  - 沒有被拉回原點，guard 0 次。
  - @99% 11.75，是所有控制器裡最高的（X3 是 10.5–11.0），但仍低於固定 Y1 的 15.0：r12–r13 的 0.987–0.988 差一點到 0.99。
- (c)：
  - r3.5 Y4 74%（0.880），r4 原點 55%／Y4 45%（0.695，有一次因 TPOT 多數退回）；
  - r4.5–r5 停在原點；沒有進限 prefill 側。
- 規則數：決策 1 條（未達類型符號檢定）＋區塊 N（由 k 與計分定義推出）＋dwell＋只在限 prefill 側的 prefill 佇列 guard。
- 依協調者指示送 8 GPU 正式＋重複：第 1 趟 974049（`jobs/bwa_m2b_ac.job.sh`，`pack_m2b_ac.lst`，TAG=b8a，pdgo×2／M2b／Y1，最壞 240 SU）；第 2 趟等第 1 趟結束再送。

## G3 M2b 正式第 1 趟（974049，hgpn012，31:44，80×31.73/60×5＝211.6 SU）

v1 goodput（ref＝972794 mixed solo）：

| | pdgo A | pdgo B | M2b | 固定 Y1 |
|--|--:|--:|--:|--:|
| (a) @90% | 12.71 | 12.71 | **15.40** | 15.37 |
| (a) @99% | 9.76 | 11.00 | **11.57** | 15.03 |
| (c) @90% | 3.52 | 3.51 | **3.57** | 3.24 |
| (c) @99% | 3.00 | 3.00 | **3.00** | 3.02 |

- 合格（協調者）：(a) @90% ≥ Y1−2%（15.06）✓；(c) @90% ≥ pdgo 雙峰下緣 3.29 ✓；@99% ≥ pdgo 範圍下緣 ✓（(a) 11.57 ≥ 9.76–11.00，(c) 3.00）。
- 增益：(a) @90% 比同 job pdgo（12.71）高 **+21.2%**，和固定 Y1 打平（+0.2%）；@99% +5.2%（對 pdgo B）～+18.5%（對 pdgo A）。
- (c) 這趟兩個 pdgo 臂都在 A 峰（3.52／3.51），M2b 比同 job pdgo 高 +1.6%，比固定 Y1 高 +10%。
- (a) 走法和 973946 幾乎一樣：r2.5 到 Y4，r12 Y2 23%，r13 Y2 78%／Y1 22%，r14–r15 Y1 100%，r16 Y1 86%。
  - r11 0.998、r12 0.984、r13 0.983、r14 1.000、r15 0.994、r16 0.758（Y1 0.732）。
- (c) 全程在原點（兩個 pdgo 都在 A 峰；r3.5 M2b 0.932 vs pdgo 0.905–0.910）。
- 沒有 Traceback。

第 2 趟：974172 被排到 hgpn016，8 張 GPU 都被健檢判定不健康，8 秒結束（約 1 SU）。已把 hgpn016 加進 exclude，重送為 974176。

## G3 M2b 正式第 2 趟（974176，hgpn025，32:17，80×32.28/60×5＝215.2 SU）與兩趟定案

| v1 goodput | pdgo A | pdgo B | M2b | 固定 Y1 |
|--|--:|--:|--:|--:|
| (a) @90% | 12.78 | 13.09 | **15.41** | 15.37 |
| (a) @99% | 10.14 | 10.73 | **11.69** | 15.02 |
| (c) @90% | 3.47 | 3.51 | **3.30** | 3.23 |
| (c) @99% | 2.58 | 3.00 | **2.31** | 3.02 |

**合格判定（協調者條件）：兩趟都過。**

| 條件 | 974049 | 974176 |
|--|--|--|
| (a) @90% ≥ 固定 Y1 −2%（15.06） | 15.40 ✓ | 15.41 ✓ |
| (c) @90% ≥ pdgo 雙峰下緣（3.29） | 3.57 ✓ | 3.30 ✓（只高 0.01） |
| @99% ≥ pdgo 範圍下緣（(a) 9.76／(c) 2.25） | 11.57／3.00 ✓ | 11.69／2.31 ✓ |

- (a)【已證，n=2，加 2 GPU 共 3 次】：@90% 15.32／15.40／15.41，比同 job pdgo 高 +17.7%～+21.2%，和固定 Y1 打平。
  - @99% 11.57–11.75，比 pdgo 高 +5～+18%。
  - 三次走法幾乎一樣：r2.5 到 Y4 → r12 Y2 約 23% → r13 Y2 約 77%／Y1 約 23% → r14–r15 Y1 100% → r16 Y1 85–87%。
- (c)：兩趟都過線，但第 2 趟只是剛好。
  - 974176 在 r3.5 停 Y4 77%，達標 0.850（pdgo 0.895–0.905），多掉的是 TPOT（未達 54 vs 21–23）。
  - (c) @90% 比同 job pdgo 低 −5.1%，超出同 job 散布（3.47／3.51）。
  - 974049 全程在原點，+1.6%；973946 在 r3.5 也停 Y4 74%（0.880）。
  - 所以 3 次中有 2 次在 r3.5 走到 Y4，並為此付出 TPOT 代價【推論：r3 段累積的 TTFT-only 未達區塊延續到 r3.5 才判定】。
- 這趟沒有 Traceback。974172 撞到 GPU 健檢失敗的 hgpn016，已排除。

## G3 BWA 控制器演進總結（ES9-D → M2b，2026-12-05）

最終規則表見 `pd/BWA_PLAN.md` §4.0′。每版一句話：

| 版本 | 做法 | 結果／失敗原因 | 依據 |
|--|--|--|--|
| ES9-D | v5.1 規則＋反向讓出階＋權重 D | (a) 12.49；(c) r4 進 pm40 佇列失控（TTFT p50 26.7 s） | 972415 |
| X1 | 單一變數 x、配對 probe、反事實計數、corner test | 只做離線，沒上 GPU；權重已拿掉 | x1_eval |
| X2 | 反事實加排隊模型（ρ）＋穩定性保護＋dwell | (a) 15.61；(c) 掉 4.8%（TPOT），guard 沒觸發 | 972546 |
| X3 | decode 側改直接量 decode gap | (a) 3 次中 2 次 +19%，第 3 次只 +8%：r11–r14 不出手 | 972794／973004／973185 |
| X3L | X3＋決策記錄 | 查出原因是證據過期：母體還是 r1–r8 的請求、ρ 落後，所以 UCB＝0 或撞 pmax | 973185 `xd` |
| X4 | 證據只取 probe 期間 | 卡在 Y4：離開原點後母體是空的 | 973423 |
| X5 | 母體在任何承諾點都收集＋缺證據視為未決 | 母體斷炊：probe 期間不餵、未決的 probe 結束不了 | 973574 |
| X5b | probe 期間也餵、上限改算窗數 | 走到 Y2，但被誤 reset 拉回原點；(a) 14.50，(c) @99% 2.13 | 973658 |
| M | 極簡：只看未達類型做符號檢定，不 probe | (c) 3.58／3.00；(a) 15.05／9.67，被 reset 卡住（每段 19–31 次） | 973751 |
| M2 | M 拿掉偵測器與 reset，每 500 筆判一次 | (a)＝pdgo：decode-gap guard 把每一步都退回，38% 的窗被封鎖 | 973863 |
| **M2b** | M2 的 guard 只留限 prefill 側，dwell 期間不跑 | **正式兩趟都過**：(a) 15.40／15.41，(c) 3.57／3.30 | 973946／974049／974176 |

**共同教訓**
- 窗口時間序列（T、decode gap、佇列頭）在中負載有強自相關（lag-1 0.5–0.76）。所有拿它做「趨勢／變化」檢定的機制（負載偵測、decode guard、原點封鎖）都會頻繁誤判。
- 最後留下來的決策依據是「完成請求的 SLO 結果」本身：以請求為單位、近似獨立，直接對應計分。

**剩餘弱點**
1. (a) @99%：r12–r13 只有 0.983–0.988。原因是要走 Y4→Y2→Y1 三步，每步要等 dwell＋一個 500 筆區塊。@99% 11.6–11.7，固定 Y1 是 15.0。
2. (c) r3.5 會走到 Y4：3 次中 2 次，付出 TPOT 代價，974176 (c) @90% 比同 job pdgo −5%。
3. (c) 不變式 1.06–1.07（讓出段）：已重現 5 次以上，成因未查清。不影響 M2b 的決策（M2b 不用 T），但讓出記帳有問題。

**下一步候選（不送 job）**
- 針對 1：一次判斷跨多階。
  - 未達量遠超門檻時，按 (a−(b+c))/(k√n) 的倍數決定步數，或縮短 Y 側連續同向移動的 dwell。
  - 要先 0 SU 用 m2_sim 驗證 r12–r13 能不能 ≥0.99，同時 (c) 不惡化。
- 針對 2：負載改變時，區塊不跨段延續。
  - 不加偵測器的做法：區塊內前後半的未達類型比例不一致時，丟掉前半。這仍是同一個符號檢定、同一個 k。
  - 要先回放 973946／974176 (c) r3.5 確認效果。
- 針對 3：比對 smoke_check 的 ph2 讓出段與 steplog，查是不是 yield 時鐘和 decode idle 探針的時間對齊問題。只讀碼、0 SU。
- 今日 SU 約 1,810，接近協調者上限，不再送大 job。

## G3 M2b 剩餘弱點：三個候選的 0 SU 評估（12-05 夜；沒有送 job）

**(1) (a) r12–r13 走到 Y1 的速度 —— 沒有找到通過的版本，M2b 維持原樣**
- 試的版本（不加常數）：區塊改成「湊滿 ⌊k²⌋＋1 筆未達就判斷（或滿 N＝500 筆）」，每區塊只看一次。
  - 時間線回放（`src/pd/m2_sim.py` `M2_MODE=miss`，12 個複本，含 974049／974176 的固定臂；`results/g3/m2_sim_miss*.txt`）：
    (a) r12 0.986–0.992、r13 0.986–0.996，比原區塊版的 0.976–0.988／0.989–0.992 快。
  - 但 (c) 在 7/12 個複本走進限 prefill 側（2–5 次）。改用精確二項檢定也一樣（`m2_sim_miss_exact.txt`）。
  - 原因：區塊小，就在時間上做很多次檢定；未達類型混雜的負載（(c) r3.5–r4.5）每段會誤觸發幾次。
- 結論：速度和誤移動是同一件事的兩面。500 筆區塊是目前回放中 (c) 0/12 進限 prefill 側的版本。
- 在 1–1.5% 的未達率下，要累積到能判斷，資訊量本身就需要約 300–500 筆，沒有不加規則的捷徑。

**(2) (c) r3.5 誤走 Y4 —— 機制已證，沒有不加規則的修法**
- 決策記錄（`xd`）：
  - 973946 和 974176 的往 Y 移動，都發生在 r3.5 開始後約 16 秒。
  - 判斷用的 500 筆區塊幾乎全是 r3 的請求：a＝5 和 a＝10，b＝c＝0（r3 只有約 1% 的 TTFT 未達）。
  - 974049 那個區塊 a＝4，未過門檻 4.47，所以留在原點。
  - 走到 Y4 之後，要等下一個 500 筆區塊（r3.5 約 140 秒）才因 TPOT 多數退回，所以 r3.5 有 74–77% 時間在 Y4。
- 這是遞增階梯負載的副作用：區塊跨過了負載的階。如果 r3 是穩態，往 Y 是對的（Y1 在 r3 達標 1.000）。
- 檢查過的修法：
  - 精確二項檢定取代常態近似：常態近似在小 n 偏寬鬆，n＝5 全同類時 p＝0.031 > α＝0.023。這是修正，不是新規則。
    會擋下 a＝5（973946），擋不下 a＝10（974176）；(a) r12 在回放中略降（0.976–0.988）。不值得單獨上 GPU。
  - 區塊內前後半的完成速率齊一性檢定（Poisson 計數是獨立的，沒有自相關問題）：要多一條規則，而且 3→3.5 的差距在 500 筆區塊內只有 z≈1.6，偵測不到。不採用。

**(3) 不變式 1.06–1.07 —— 是記帳歸窗的假象，不是重複計時【已證】**（`src/pd/inv_attrib.py`，`results/g3/inv_attrib.txt`）
- 讀碼：
  - ph41y 的讓出迴圈每次最多睡 min(50 ms, decode step)，結束時把整段時間一次加進 `_VP_YK[1]`。
  - hook 每 50 ms 窗取差值。所以一次在窗 i−1 開始的讓出，會整段記到窗 i。
  - smoke_check 依「yms>0」分組，選到的正是這些多帶了上一窗時間的窗。
- 實測：
  - 同一批窗的三種算法（ph2）：只看有讓出的窗 1.029–1.064；把每個讓出窗和它前一窗合算 0.997–1.017；全部 contended 窗合算 0.985–0.994。
  - 每一份 log、每一個 phase，合算都 ≤0.994，所以總量沒有重複計時。
- 結論：讓出記帳沒有問題，判定方法有偏。之後改用合算或「讓出窗＋前一窗」來判。
  - smoke_check 屬 pyhook44 工具，不改；新判法在 `inv_attrib.py`。

**今日不送 job**：沒有候選在回放中明確過關。今日 SU 約 1,803。

### 更正與補充（同晚；複查上一節的三個結論）

**(1) 更正**
- 基準數字有誤：上一節寫的「原區塊版 0.976–0.988／0.989–0.992」其實是精確檢定版。
  正確基準（常態近似、500 筆區塊，12 個複本，`results/g3/m2_sim_full12.txt`）：
  - (a) r12 0.984–0.988、r13 0.989–0.992；
  - (c) 0/7 進限 prefill 側。
- 未達計數版的範圍要分開寫：
  - 常態近似：(a) r12 0.989–0.992、r13 0.993–0.996，(c) 7/7 個複本都進限 prefill 側；
  - 精確檢定：(a) r12 0.986–0.991、r13 0.986–0.995，(c) 7/7。
  - 上一節寫的「7/12」應為 7/7（(a) 5 個複本都是 0）。
- 原因改寫【已證】（`M2_DBG=1` 印出每次往 pm85 的位置）：
  - 每個 (c) 複本都在 r3.5 第 328–337 筆（共 400 筆）往 pm85 移動，區塊都是 a=0、b=5、c=0，而且這 5 筆 TPOT 未達落在連續 5–13 筆請求內。
  - 各複本用同一條到達序列，所以每次都在同一個位置。
  - 這不是「檢定次數多」造成的隨機誤觸發，而是同一批並行 decode 的請求共用 TPOT，未達會成串出現。符號檢定假設請求彼此獨立，小區塊會把一串未達當成 5 個獨立證據。
  - 500 筆區塊會跨過好幾串，所以不受影響。
- 回放的限制：模擬器沒有限 prefill 側的 guard，pm85 也用原點的結果計分。所以「進限 prefill 側」只是次數，不是量到的損失。
  - 未達計數版 r3.5 的達標率 0.83–0.90，和 500 筆版的 0.84–0.93 差不多。
  - 但這個移動的依據違反獨立性假設，不算「明確過關」，所以不送 GPU。
- 補測多步移動（步數＝⌊超出量／(k√n)⌋，沿用檢定本身的尺度，不加常數；`M2_MULTI=1`，`results/g3/m2_sim_full_multi.txt`）：
  - (a) r12／r13 和基準完全相同；
  - 多出 6 次進限 prefill 側（5 個 (a) 複本各 1 次，加上 972546 (c) r4）。
  - 不採用。
- 縮短連續同向移動的 dwell：沒有回放，原因是 dwell 只有 (⌈TTFT/50⌉＋16)×50 ms，約 1 秒（r12 約 12 筆請求），和 500 筆區塊相比可以忽略。
- 結構性事實：每個速率段只有 400 筆請求，少於 N=500。所以每段最多做一次判斷，r12 → r13 的速度上限由此決定。
- 結論改寫：測過的兩個不加常數的變體都不過關。要加快，就得先處理未達成串（不獨立）的問題，例如以「並行批」而不是以請求為檢定單位。這需要新規則，留給明天討論。

**(2) 補出處、刪無據數字**
- 「Y1 在 r3 達標 1.000」已核對：974176／974049／973004 的固定 Y1 臂在 (c) r3 都是 1.000；r3.5 則是 0.787／0.795／0.805。
- 「3→3.5 在 500 筆區塊內 z≈1.6」沒有計算出處，刪除。前後半齊一性檢定照樣不採用（理由是要多一條規則）。

**(3) 撤回【已證】，改為：歸窗只解釋一部分，其餘未定【推論】**
- 兩個方向的檢查（`inv_attrib.py`，結果附在 `results/g3/inv_attrib.txt`）：
  - 歸窗假說預期讓出窗的前一窗或後一窗會短少，短少量和讓出窗的超出量相當。
  - X3 兩份 log（ph2）的讓出窗超出 +3,909／+2,112 ms，前一窗只短少 157／189 ms，後一窗只短少 745／246 ms。
  - 讓出窗＋後一窗合算仍有 1.013／1.018。
  - 所以只有約 20–30% 是歸窗造成，其餘約 70% 是同一窗內 bd 和 yms 真的重疊。
- 補讀碼：
  - bd 也是在 decode step 完成、被 `_drain` 取出的那一窗整段記入（elapsed 沒有切到窗內）。
  - 讓出窗結束時沒有 decode 在跑，不會把時間帶到下一窗；這部分已經量進「後一窗」的數字。
- 剩下的重疊來源還沒找到。下一步要在 pyhook45 記錄每次讓出的起訖時間，以及每個 step 的 e0／ev 換算成 CPU 時鐘的時間，再逐筆比對。這只改記錄，不影響控制。
- 影響範圍：M2b 只用請求層級的未達和 prefill 佇列頭判斷，不用 T_v，所以這個不變式不影響 M2b 的決策。

**今日仍不送 job**（今日 SU 約 1,803）。

## G3 M2c：符號檢定的獨立單位改為並行群組（12-05 夜，0 SU 回放）—— 不過關；改送 M2b 同 job 乾淨表（974399）

**做法**（`src/pd/m2c_sim.py`，修正統計假設，不加常數）：
- 未達的區間在時間上重疊，就視為同一個原因、算一個證據：
  - TTFT 未達的區間＝[到達, 到達＋TTFT]；
  - TPOT 未達的區間＝[到達＋TTFT, 結束]；
  - 兩者都未達＝[到達, 結束]。
- 每一類把重疊區間合併後數群數 a′、b′、c′，檢定不變：a′−(b′+c′) > k√n′。
- 到達時間用「段起點＋q／速率」近似（result json 沒有實際到達時間；誤差約 √q／速率，遠小於約 5 秒的 decode 壽命）。
- 檢查：`M2C_UNIT=request` 和 `m2_sim.py` 的 500 筆區塊版 12 個複本逐位相同。

**結果**（12 個複本，`results/g3/m2c_sim_{full_request,full_cluster,miss_cluster}.txt`）：

| 版本 | (a) r12 | (a) r13 | (c) 進限 prefill 側 | (c) r3.5 |
|--|--|--|--|--|
| M2b（請求為單位，500 筆） | 0.984–0.988 | 0.989–0.992 | 0/7 | 4/7 走 Y4 62%，0.838–0.925 |
| 群組為單位，500 筆 | 0.973–0.976 | 0.958–0.992 | 0/7 | **0/7 走 Y4**，0.853–0.925 |
| 群組為單位，5 群就判斷 | 0.976–0.979 | 0.987–0.995 | 0/7 | 7/7 走 Y4 36–44%，0.833–0.885 |

- **(c) 改善**：500 筆區塊加群組計數後，r3.5 不再誤走 Y4（每個複本的達標率持平或高 1–3 個百分點），也從不進限 prefill 側。
  前一節那串 5 筆 TPOT 未達，合併後只算 1 群。
- **(a) 變慢**：r11 的 TTFT 未達合併後只剩 2–3 群，不再提早走 Y4。
  - r12 從 0.984–0.988 降到 0.973–0.976；
  - 973004 r13 降到 0.958；
  - r16 停在 Y1，0.743–0.745（M2b 0.744–0.783）。
- **解讀【推論】**：M2b 在 (a) 的「速度」有一部分來自把成串未達當成獨立證據。依正確的獨立單位，r11–r12 的證據其實不足以移動。
  所以「(a) r12–r13 ≥0.99」和「證據要獨立」在這份到達序列下互相衝突。要兩者兼得，需要的是其他資訊（例如佇列狀態），不是改檢定。
- **更正前一節**：「每個速率段只有 400 筆」只對 (c) 成立；(a) 每段 1,000 筆，N=500 時每段最多判斷兩次。
- **判定**：不過 (a) 的門檻，不改控制器。依協調者指示 4，送 M2b 同 job 乾淨表。

**974399**（`jobs/bwa_m2b_fin.job.sh`，`pack_m2b_fin.lst`，TAG=b9f，8 GPU，36 分）：
- 臂：(a) g0 mixed、g1 pdgo、g2 M2b、g3 Y1；(c) g4 mixed、g5 pdgo、g6 M2b、g7 Y1。
- 最壞 SU＝80×0.6×5＝240；今日已用 1,803（sacct），送後最壞 2,043 < 2,400。
- 檔案 md5（本機＝遠端）：pack ad6c1f5b、job d51b8551、pyhook45 e798c377、bwa_ctrl16 8cd96b1c。
- pyhook45 只加了記錄、不影響控制：
  - steplog 每列多 `dl`（各 decode step 的 launch CPU 時間，順序同 `d`）和 `ye`（每次讓出的結束 CPU 時間、毫秒數；開始＝結束−毫秒數）。
  - 讓出事件是用 float 子類別攔下 ph41y 的 `_VP_YK[1] += dur` 得到的（ph41y 不改）。
  - 窗口的 yms 計算不變。

## G3 M2b 乾淨表（974399，hgpn069，31:50，80×31.83/60×5＝212.2 SU；今日合計約 2,015 SU）

- 每個場景 mixed／pdgo／M2b／Y1，同一 job。表格與解讀寫在 BWA_PLAN §4.0″。
- 明細：`results/g3/ac_974399/`（`score_v1.txt` 含 pinned 與同 job 兩種 ref、`rates.txt`、`committed_by_rate.txt`、`invariant.txt`）。

**M2b 三趟（v1 @90%／@99%）**

| 場景 | 974049 | 974176 | 974399 |
|--|--|--|--|
| (a) | 15.40／11.57 | 15.41／11.69 | 15.43／11.82 |
| (c) | 3.57／3.00 | 3.30／2.31 | 3.40／2.58 |

- 同 job 的 pdgo：(a) 12.73／10.14，(c) 3.59／3.00（這趟是高的那一峰）。

**(c) 本趟走法**
- r3.5 有 77% 時間在 Y4，r4 有 45%，其餘都在原點。
- r3 在原點 100%，達標 0.985；pdgo 是 0.990，只差 2 筆。所以 @99% 的落差來自同一組態的雜訊。

**(a) 本趟走法**
- r2.5 → Y4，r12 有 23% 在 Y2，r13 是 Y2 78%／Y1 22%，r14–15 全在 Y1，r16 有 86% 在 Y1。和前兩趟一樣。

**新發現：mixed 在 (a) 很強**
- v1 15.78／15.08，是四臂最高；但 deadline k=3 只有 7.25／5.23（M2b 8.32／8.02）。
- 原因：mixed 的 P99 TBT 是 52–58 ms，v1 只看平均 TPOT，所以不受影響。

### 不變式 1.06–1.07：逐筆時間戳定案 —— 是區間整段記入完成那一窗的假象，沒有重疊【已證，本趟】

- 用 pyhook45 新加的 steplog `dl`／`ye`，工具是 `src/pd/yield_overlap.py` 和 `src/pd/inv_clip.py`，結果在 `results/g3/ac_974399/invariant.txt`。
- **逐筆檢查**：
  - g6 有 586 次讓出（9.45 s）、110,432 個 decode step。讓出期間啟動的 step 有 0 個；讓出和前一個 step 的 GPU 區間重疊 0 ms。
  - g2 有 3,969 次讓出，重疊 0.01 s（0.0%）。
- **把區間切到窗內重算**：decode step 的開始取 max(launch, 前一 step 結束)（stream 是序列的），結束＝開始＋GPU ms。
  - (c) g6 讓出窗：記錄值 1.046，切窗後 0.963，decode 和讓出的重疊 0 ms。
  - (a) g2：記錄值 0.985，切窗後 0.951。
- **機制**：`bd`（`_drain` 時整段記 elapsed）和 `yms`（讓出結束時整段記）都記到完成的那一窗，不切窗。
  本趟 g6 的讓出窗超出 +1,147 ms，前一窗短少 613 ms、後一窗短少 608 ms，加起來正好抵銷。
- **前兩次 X3 log 為什麼沒抵銷**：一個 decode step 加一段讓出可以跨兩個以上的窗，只看前後各一窗不夠。逐筆切窗才是正確的檢查方法。
- **影響**：只影響 smoke_check 的分組判法，記帳本身正確；M2b 也不用 T_v。這個議題結案。
- 限制：用 launch 時間當 GPU 開始的下界，是近似。

## G3 公式重新審視：S（餘裕平衡）／T（尾端平衡）／M3（未達＋近未達補位）（12-05 夜）

**M2b 的根本限制**：證據只有已完成請求的 SLO 未達。在 @99% 目標下未達只佔約 1%，所以要 500 筆才湊得到 5 個證據；未達又成串出現、彼此不獨立。結果是快和準互斥（見「三個候選」「M2c」）。

**S（兩側在途餘裕取平衡）：不可行【已證，靜態資料】**（`src/pd/slack_static.py`，`results/g3/slack_static_974399.txt`）
- 定義：s_p＝1−(佇列頭等待＋solo prefill)/SLO_TTFT，s_d＝1−decode 間隔/SLO_TPOT。用 974399 M2b 臂各負載點、各階的窗口統計。
- 問題一：在途的佇列狀態不帶 TTFT 訊號。
  - (a) 從 r1 到 r16，s_p 平均都是 +0.84～+0.87，因為佇列頭幾乎不等。
  - (a) 的 TTFT 未達來自 prefill 執行時被 decode 拖慢，不是排隊。佇列等待到 (c) r4.5–r5 才出現（s_p 降到 +0.58／−2.32）。
- 問題二：平均餘裕的平衡點不是 @90%／@99% 的最佳點。
  - (a) r12：s_d 平均 +0.40，遠小於 s_p +0.85，S 會往限 prefill 側走；但同 job 實測 Y1 最好（1.000，pdgo 0.963）。
  - 原因：達標率由尾端決定。(a) 的 TTFT p99 278 ms 幾乎等於 SLO 281 ms，平均 TPOT 卻還有一半餘裕。平均值相等不代表未達機率相等。
- 平滑的時間尺度、「兩側都 >0 往哪走」都還沒處理，但上面兩點已足以否決 S。

**T（尾端平衡：取區塊中 max(TTFT/SLO, TPOT/SLO) 最大的 5 筆投票）**（`src/pd/t_sim.py`；q 來自計分定義）
- q＝0.9（N＝50）：移動 21–77 次，在兩階間來回抖。(a) r13 0.974–0.988、r16 0.68–0.72，(c) r3.5 Y4 66–78%。全部比 M2b 差。
- q＝0.99（N＝500）：(a) r11–r13 0.996–1.000，比 M2b 快。但 (c) 在 r3.5–r5 一路往 Y 走、回不來（974399 r4.5／r5 停在 Y2 100%）。
  - 原因：拿兩側的比值互相比，TTFT 尾巴比 TPOT 重，超過 SLO 的部分 TTFT 比值可到 2–3 倍，所以最差 5 筆總是投給 TTFT。但達標率只看有沒有未達，不看超過多少。
- T2（未達照 M2b 計，不足 5 個時用近未達補到 5）：(a) 和 T 一樣快，(c) 和 M2b 相同。但 r15 有 3/6 掉到 0.96：r14 沒有任何未達時，近未達把控制器推離 Y1。

**M3＝T2＋「區塊裡沒有任何未達就不動」**（`src/pd/bwa_ctrl17.py`；回放 `results/g3/t3_sim_q0.99.txt`，14 個複本）
- 規則：
  - 沒有未達：區塊已達標，不動（和 M2b 相同）。
  - 有 ≥5 個未達：M2b 原檢定。
  - 有 1–4 個未達：用近未達補到 5，近未達算在比值較大的那一側。
- 沒有新常數，兩側對稱；高負載時退化成 M2b，所以不會像 T 那樣往 Y 漂。
- 機制：近未達來自同一條尾巴，指出哪一側離違約較近。未達還不夠 5 個時，靠它補上資訊量。

| 負載點 | M2b 回放 | M3 回放 |
|--|--|--|
| (a) r11 | 0.988–0.990 | 0.989–0.993 |
| (a) r12 | 0.984–0.988 | **0.996–0.999** |
| (a) r13 | 0.989–0.992 | **0.996–0.999** |
| (a) r14／r15／r16 | 相同 | 相同 |
| (c) r3／r4／r4.5 | 相同 | 相同 |
| (c) r3.5 | 0.838–0.925 | 0.838–0.892（2/8 個複本較差：r3 區塊有 4 個 TTFT 未達，補 1 個近未達後湊滿 5 個而移動） |

- (c) 進限 prefill 側 0 次。
- 預估 (a) @99%：多數複本 r11–r15 都 ≥0.99，所以 @99% 約 15（M2b 11.8）。【推論】回放用的是混合假設。
- 弱點不變：(c) r3.5 的跨階區塊，M3 沒有修，在回放裡還略多一點。
- 判定：(a) 明確改善、(c) 大致持平，符合協調者「回放過關 → 2 GPU」的條件。送 2 GPU 測試 974585（`jobs/bwa_m3.job.sh`，`pack_m3.lst`，TAG=bAm）。
  - 最壞 SU＝20×0.6×5＝60；送前今日 2,015 SU。
  - md5：pack 60f264d8、job d530f3bd、pyhook45 29a50731、bwa_ctrl17 09a18bda。
  - 遠端可以 import M3（N＝500）；離線冒煙測試在合成的 TTFT 未達下會往 Y 走，`pad` 欄有記錄。
- 明日四場景正式的草稿（0 SU，未送）：
  - `jobs/bwa_m3_ac.job.sh`＋`pack_m3_ac.lst`（TAG bAc）；
  - `jobs/bwa_m3_bd.job.sh`＋`pack_m3_bd.lst`（TAG bBd）：(b) 512/512，LRATES 2 5 9 14，RATES 16–28；(d)＝WL m，LRATES 1–4，RATES 5 6.5 8 9.5，NREQ 600。
  - 檢查過：遠端 x3_pool_b／m 的 k0–k11 都在，每個伺服器的 phase 數 ≤12，bash -n 通過。
  - 控制器的 SLO 由各臂自己的 solo 推出（VP_BWA_SLO_FILE）。

## G3 M3 2 GPU 測試（974585，hgpn017，29:16，20×29.27/60×5＝48.8 SU；今日合計約 2,064 SU）—— 不過關

明細：`results/g3/m3_974585/`（`score_v1.txt`，對照 974399 的 M2b／Y1／pdgo 和 973946 的 M2b；`committed_by_rate.txt`）。

| 場景 | M3 974585 | M2b 974399 | M2b 973946（2 GPU） | 協調者門檻 |
|--|--|--|--|--|
| (a) v1 @90%／@99% | 15.14／11.50 | 15.43／11.82 | 15.32／11.75 | @90 ≥15.4；@99 明顯 >11.8 |
| (c) v1 @90%／@99% | 3.22／2.17 | 3.40／2.58 | 3.41／2.75 | 不低於 pdgo 散布；r3.5 不誤走 |

**(a) 沒有變快【已證，決策記錄】**
- 走法和 M2b 974399 逐段幾乎一樣：r12 Y4 77%／Y2 23%，r13 Y2 78%／Y1 22%。
- 決策記錄顯示，r11 和 r12 前段在 Y4 的區塊未達數是 **0／0／0**，所以補位根本沒有觸發（M3 只在有 1–4 個未達時補）。
  只在 r12 末段（a＝3＋補 2）觸發一次，和 M2b 在同一時點移動。
- 回放預測（r12／r13 0.996–0.999）落空的原因：回放把 Y4 當成「1/3 Y1＋2/3 原點」的混合（m2_sim 的標記假設），所以 r11 在 Y4 每 500 筆約有 3 個未達，補位會觸發。
  實際 Y4 在 r11 是 1.000、區塊裡 0 個未達。未達到 r12 段內才出現，M2b 和 M3 都只能等一個區塊（約 40 秒）。
  所以 (a) 的速度上限是反應式設計本身：每升一階負載，都要先付出一個區塊的未達才移動。
- r15 掉到 0.92：r15 前段在 Y1 出現 b＝42 的 TPOT 多數，移到 Y2，再因 TTFT 多數回 Y1。這次決策沒有補位（pad 0），是 M2b 原規則的行為；973946 的 M2b 在 r15 也掉到 0.97。

**(c)**
- 走法和 M2b 974399 完全相同：r3.5 Y4 76%，r4 原點 55%／Y4 45%，其餘原點；這次也沒有補位決策。
- 但每個速率的達標率都較低（r3 0.97、r3.5 0.81、r4.5 0.35；M2b 是 0.98／0.88／0.47）。走法一樣、數字較低，判斷是節點或趟次差異（hgpn017；(c) 本來就是雙峰），不是控制器造成的。沒有同 job 的 pdgo 可以確認。

**判定**
- M3 不採用。M2b 仍是定案。
- 回放器在中間階的混合假設會高估未達數，以後凡是預測「中間階提早移動」的回放都不可信。
- 要改善 (a) @99%，就得在出現未達之前移動。這必須預測負載上升：T 的近未達（沒有未達也投票）可以做到，但在回放中會造成抖動；S 的在途佇列在 (a) 又沒有訊號。目前沒有既簡單又不加常數的解。
- 明日四場景正式：既然 M3 不過，協調者原本的「過了才跑四場景」條件不成立。四場景草稿（`bwa_m3_ac`／`bwa_m3_bd`）把 `kcM3` 換成 `kcM2b` 就是 M2b 四場景正式。要不要跑由協調者決定。

## G3 M2b 四場景正式（974809 (a)(c)，hgpn025，30:01，200.1 SU；974967 (b)(d)，hgpn025，29:20，195.6 SU；今日合計約 2,461 SU）

- 依協調者指示（使用者說繼續，上限放寬到 3,000），兩趟依序送出：先 (a)(c) 再 (b)(d)，一次只跑一趟 serving。
- 送前核對：pack 用 `kcM2b`（bwa_ctrl16，md5 8cd96b1c）；pyhook45 29a50731；exclude 有 hgpn016；job 名稱已去語意化（jed48ead58054…）。
- 送前用 sacct 核今日用量：974809 送前 2,064＋最壞 240；974967 送前 2,265＋最壞 240，都 <3,000。
- 四場景表與解讀寫在 BWA_PLAN §4.0‴。
- M2b 走法：
  - (a)(c) 和前三趟一樣：(a) r12 Y4 78%／Y2 22%、r13 Y2 78%、r14 起 Y1；(c) r3.5 Y4 77%。
  - (b)：r5 → Y4，r22 才往 Y2，r25 往 Y1。
  - (d)：r2 → Y4，r4 Y2，r5 起 Y1。
- **(b) 弱點**：r19 在 Y4 時，客戶端算到 39 個 TTFT 未達（0.961），控制器兩個區塊只數到 0 和 1 個（決策記錄）。
  【推論】hook 的 TTFT 不含前端時間，加上 SLO 只有 148 ms，所以量法不一致；下一步要讓 SLO 和 TTFT 用同一種量法。
- 新的 pack 與 job：`pack_m2b4_ac.lst`／`pack_m2b4_bd.lst`、`jobs/bwa_m2b4_ac.job.sh`／`bwa_m2b4_bd.job.sh`（TAG bCa／bCb）。

## G3 控制器的 TTFT 基準（12-05 夜）：0 SU 證據＋修法＋2 GPU 測試 975159

**0 SU 證據**（`src/pd/ttft_basis.py`，`results/g3/ttft_basis.txt`；用 974967／974809 的窗口 log）
- hook 的 TTFT＝prefill_finished_time − wait_queue_entry_time。從 raw[1]×s_ttft 取回只含 1 個請求的窗口，和客戶端 TTFT 比較。
- **差距隨負載變大，不是固定的前端成本【已證】。** 客戶端 p50 − hook p50：
  - (b)：solo 4.0 ms → r16 24.9 → r19 38.3 → r22 44.2 ms；
  - (a)：solo 7.0 → r11–r16 41–63 ms；
  - (c)：solo 19.2 → r4 306 ms。
- 原因（讀碼）：請求在 tokenizer 之後、進入 scheduler 等待佇列之前的排隊時間（scheduler 迴圈忙時，請求留在 IPC 裡還沒被讀）不在 hook 的量測範圍內。
- **用控制器自己的 SLO 定義（客戶端 TTFT > 7.5×solo 中位數）比較未達數**（客戶端／目前 hook）：
  - (b) r19 21／0、r22 122／9；
  - (a) r12 12／5、r13 15／5、r16 8／0；
  - (c) r3 11／4、r4 85／74；
  - (d) 大致相同（例如 r1 61／42、r9.5 147／142）。
  - 所以 (a)(c) 也少算了，只是 (b) 的 SLO 短（148 ms），少算最嚴重。
  - 前面寫的「39」是計分器用的 v1 定義（SLO 依輸入長度內插，ref 為同 job solo）；控制器定義下 r19 是 21。
- **兩個候選修法都不對：**
  - (A) SLO 改成 7.5×hook solo TTFT（118 ms）：(b)(d) 的計數接近客戶端，但 (a)(c) 會多算（(a) r13 29 對 15、(c) r4.5 151 對 115）。原因是把差距乘了 7.5 倍。
  - (B) hook TTFT 加上 solo 時量到的差距（4 ms）：幾乎沒有改變，因為差距是隨負載長出來的。

**修法：補上前段時間，用真正的起點（pyhook45 `_p_rts`）**
- SGLang 的 API server 在請求到達時記下 created_time（perf_counter，CLOCK_MONOTONIC，全機共用）。
- `APIServerReqTimeStats.__getstate__` 原本刻意不傳給 scheduler，原始碼裡留了註解的擴充點。hook 在這個擴充點把 created_time 加進去；scheduler 端的 `SchedulerReqTimeStats.new_from_obj` 本來就有這個欄位，會照抄，`__setstate__` 也會做跨行程時鐘換算。
- hook 的 TTFT 改從 created_time 起算（需 0 < created_time ≤ wait_queue_entry）。
- 這是量法修正：沒有新常數、不改任何規則，起點和客戶端以及 SLO（7.5×客戶端 solo）一致；剩下的只有網路往返與串流回傳約數 ms。
- 窗口 log 加了 `pre`＝[本窗新請求的平均前段 ms, 筆數]，用來驗證。
- 登入節點 0 SU 測試：在 sglang venv 裡 pickle 後再 `new_from_obj`，created_time 原樣傳到（差 0.02 µs）；沒有 patch 時是 0。
- **預期對 (a)(c)(d) 的影響**：計數會往客戶端定義移動（(a)(c) 多算到正確值），不是「不變」。
  (a) 是提早往 Y，屬於有利方向；(c) r3.5–r4.5 多出的 TTFT 計數可能把控制器推向 Y，風險最大。
  所以 2 GPU 測試選 (b)＋(c)，而不是協調者列的 (b)＋(d) 或 (b)＋(a)：(d) 的計數本來就幾乎正確，(a) 的變化方向有利，(c) 才需要驗證。
- **975159**（`jobs/bwa_m2b_ct.job.sh`，`pack_m2b_ct.lst`，TAG bDt，g0 (b)、g1 (c)）：
  - 送前今日 2,460 SU（sacct），加最壞 60 SU 是 2,520 < 3,000。
  - md5：pack a8cd0571、job 1ec20120、pyhook45 38566412；遠端 py_compile 通過。

### 975159（2 GPU，hgpn?，29:14，約 49 SU）：補上前段時間後 (b) 仍然不動；差距主要在輸出端

明細：`results/g3/ct_975159/`（`score_v1.txt`，對照 974967／974809／974399；`committed_by_rate.txt`）。

- **(b)**：v1 20.45／16.79（974967 M2b 20.48／16.77，Y1 22.24）。走法和 974967 完全相同：Y4 撐到 r19，r22 才移動。
- **(c)**：3.30／2.38（974809 M2b 3.28／2.31）。走法相同（r3.5 Y4 77%），沒有被多出的 TTFT 計數推壞。
- **為什麼 (b) 沒變【已證，窗口 log `pre`】**：
  - 新加的前段時間（wait_queue_entry − created_time）在 r19 平均只有 8.3 ms（solo 2.0 ms、r25 10.2 ms）。
  - hook TTFT 中位數 59.5 ms，客戶端是 86.8 ms，還差約 27 ms，r19 的決策區塊仍只數到 0 和 1 個未達。
  - 剩下的差距在終點：hook 以 scheduler 的 prefill_finished_time 當第一個 token 的時間，客戶端則要等首 token 經過輸出處理、detokenizer、tokenizer manager 再串流出去。
  - (b) r19 的輸出約 9,700 tok/s，這段輸出路徑在高負載下會變慢。
- **修法第二步（pyhook45 `_p_tm`）**：
  - 在 API server 行程包住 `TokenizerManager._handle_batch_output`，請求第一次拿到 first_token_time 時，送出 (rid, first_token_time − created_time)。兩個時間都在 API server 行程內，起點和終點都和客戶端一致，只差網路與 HTTP 寫出。
  - 用本機 datagram socket 傳（TMPDIR 底下的 socket 檔；jsrv44 把 TMPDIR 設成各臂私有的 OUT/tmp；路徑太長時改用 abstract 名稱）。
  - scheduler hook 每個窗口收一次，用 rid 對上請求，覆寫族群用的 TTFT。窗口 log 加了 `tt`＝[API server TTFT − hook TTFT 的平均差, 筆數]。
  - 只改量法，沒有新常數。
  - 本機模擬：兩個請求各送一次（21.4 ms），第二批不重送。
- **975301**（`jobs/bwa_m2b_tt.job.sh`，`pack_m2b_tt.lst`，TAG bEt，(b)＋(c)）：
  - 送前今日 2,509 SU，加最壞 60 SU 是 2,569 < 3,000。
  - md5：pack 9a0ac92a、job e5757419、pyhook45 ab228bd4。

### 975301（2 GPU，hgpn052，28:59，約 48 SU；今日合計 2,557 SU）：(b) 沒修好；查出另外兩個量法問題

**成績（v1 @90%／@99%，tok/s 以請求率表示，同 SCOREBOARD）**【已證】

| 場景 | 975301 M2b（API TTFT 通道） | 975159 M2b | 974967／974809 M2b | pdgo | Y1 |
|--|--|--|--|--|--|
| (b) | 20.64 / 16.63 | 20.45 / 16.79 | 20.48 / 16.77 | 20.56 / 16.91 | 22.24 / 19.48 |
| (c) | 3.39 / 2.58 | 3.30 / 2.38 | 3.28 / 2.31（974399：3.40 / 2.58） | 3.40 / 2.75 | 3.22 / 3.02 |

- (b) 路徑和前兩趟一樣：r5 進 Y4，Y4 停到 r19，r22 才到 Y2，r25 到 Y1（`tt_975301/committed_by_rate.txt`）。
  分數在前幾趟 M2b 的散布內。
- (c) 在前幾趟 M2b 散布內（3.28–3.40 / 2.31–2.58），算「不受影響」，不算進步。

**一、API TTFT 通道只補到一部分**【12-06 降級為未證：見「12-06 對齊重算」，21 ms 是負載下 1 筆窗取樣的偏差；r22 例子比的是不同請求範圍】
- 通道有生效：每個請求都被覆寫（r19 1,001 筆）。
- 但 API 端 TTFT 只比 hook 多 6 ms（r19），而 client 與 hook 的 p50 差 27 ms（`ttft_basis.py`：r16 15、r19 27、r22 35 ms）。
- 所以 r19 剩約 21 ms 落在 `TokenizerManager` 記下 `first_token_time` 之後：HTTP 串流、SSE 送出、client 收到。
  伺服器端目前沒有點量得到。
- 例：r22 控制器第二塊 a=40，同一段 client 用自己的 SLO（154 ms）算是 69。

**二、(a)(b)(d) 的第一步是暖機造成的，不是負載**【已證】
- 暖機 64 個請求，有 59–64 個超過 SLO（冷啟動，p50 0.35–6 s）。
- 證據在載入 SLO 檔時沒有清掉。第一個決策塊的 a 值和暖機未達數幾乎一樣：

  | 場景 | 第一塊 a | 暖機未達 |
  |--|--|--|
  | (b) 975301 | 61 | 60 |
  | (b) 975159 | 60 | 59 |
  | (b) 974967 | 59 | 59 |
  | (a) 974809 | 58 | 64 |
  | (d) 974967 | 117 | 64＋solo 12＋長請求 |

- 結果：(a) 在 r2.5、(b) 在 r5、(d) 在 r2 從 pmoe 移到 Y4。
- (c) 的暖機同時有 TPOT 未達（a 31～35、c 22～26），符號檢定判不出方向，所以不動。
- 影響：§4.0‴ 四場景表裡 M2b 在 (a)(b) 停在 Y4，起點是暖機造成的。
  (a) 在 r12–13 由負載推到 Y2→Y1（區塊未達 11、7／8），這段是真的。
- 修法不需要新常數：載入 SLO 檔時清空證據（暖機請求不進母體）。

**三、SLO 參考基準不同**【已證，`results/g3/slo_def_check.txt`，`src/pd/slo_def_check.py`】
- 控制器用自己這臂 solo 的中位數 ×7.5。
- 計分器用 mixed solo 的 TTFT_solo(L) ×7.5，依輸入長度內插。
- 每趟的 client TTFT 未達數，三種基準並列（own-med／ref-med／ref-L）：

  | 場景 | own solo → ref solo（ms） | 各 rate 未達數 | 判讀 |
  |--|--|--|--|
  | (b) | 20.57 → 18.73（+9.8%） | r19：7 / 40 / 40；500 塊：4/17/17、3/23/23 | 決定 (b) 的就是這個差。換成 ref，r19 兩塊都 ≥5 且全是 a 型，會從 Y4 往 Y2 走【推論】。own solo 這三趟漂移 19.7→20.0→20.6 ms，和效應同一量級。 |
  | (a) | 36.97 → 36.44 | r12–16 差 0–2 | 決策不翻 |
  | (c) | 142.99 → 146.22 | r3–4.5 差 0–9，方向是更少 | 決策不翻 |
  | (d) | 中位數 SLO 對 per-L SLO | r4：62 / 63 / 2；r6.5：116 / 118 / 4；r9.5：147 / 155 / 34 | 中位數 SLO 把 8192 長請求整批判成 TTFT 未達，計分器不算這些。 |

- (d) 的 M2b 從 r2 一路走到 r5 的 Y1，靠的是計分器不計的訊號。
  結果剛好好（≥9.5 / 6.93 ≈ Y1），但 §4.0‴ 這格要加註。
- 所以「SLO 對齊計分器」對 (d) 不是不變的，和「(a)(c)(d) 不變」的條件衝突，要協調者決定。

**下一步（未送 job）**
- 候選修法：SLO＝計分器的 SLO（ref solo，per-L）＋載入 SLO 時清空證據。兩者都沒有新常數。
- 剩下的輸出端約 21 ms 還沒解：伺服器端量不到，只能靠 SLO 對齊吸收，或接受。
- 若要驗證：
  - 先用 0 SU 重算 (a)(c) 的 500 塊，確認不翻（上表已顯示 (a)(c) 差 ≤9，方向無害）。
  - 再送 2 GPU 的 (b)＋(d)，不送 (c)，因為 (d) 是會變的那個。
  - 以路徑判讀（`committed_by_rate` 與 `xd` 對 client 同門檻的計數），不以 goodput。
    這趟同 job 沒有 mixed，ref 是跨 job 的。

## G3 M2b 計分器 SLO＋載入時清空證據（12-06，協調者採用；4 GPU 975525）

**決定**（協調者）：控制量＝計分量。SLO 是營運方給的規格，所以控制器用計分器那一份：
mixed solo 為參考，TTFT 依輸入長度內插，TPOT 用 T_iter。載入 SLO 時清空證據（含暖機與 solo）。兩項都沒有新常數。

**實作**（控制器 `bwa_ctrl16.py` M2b 一行未改，只改量法）
- `src/pd/slo_ref.py`（遠端 `g3/slo_ref.py`）＋`jobs/jsrv45.job.sh`（＝jsrv44＋`BWA_SLO_REF`）：
  - solo 階段結束時寫 `$arm.slo.json`：`ttft_ms`＝7.5×參考 solo 中位數，`tpot_ms`＝7.5×參考 T_iter（`score_multi.py` 同一個 pct .5）。
  - `ttft_L`＝[[L, 7.5×該長度參考 solo 中位數]]。
- `src/pyhook45/sitecustomize.py`：
  - RT 多記輸入長度（`len(origin_input_ids)`）。
  - 有 `ttft_L` 時，完成請求的 TTFT 以 `_TF` float 進母體。它的 `>` 比的是自己長度的 SLO（線性內插、兩端夾住，同 v1），
    數值仍是 TTFT 本身，所以 dwell 不變。
  - 載入 SLO 時 `POP.clear()`，並把 `ctrl.mark` 設成目前累計數：之後要重新收滿 500 筆才判斷。
  - 前 8 筆印出「長度→SLO」供核對。
- 參考 solo（固定，和 score_v1 的 ref 一致）：
  - (a) 972794 g0、(c) 972794 g4（pinned）；
  - (b) 974967 g0、(d) 974967 g4（同 job mixed）。
  - 上傳到 `g3/ref/`。
- 0 SU 檢查：本機單元測試 `_TF` 比較與內插；遠端 venv `py_compile` 過；`slo_ref.py` 對 (d) 參考產出 511: 140、8187–8191: 1089–1104 ms。
  確認 sglang 的 Req 有 `origin_input_ids`。

**job 975525**（`jobs/bwa_m2b_ref.job.sh`，`pack_m2b_ref.lst`，TAG bGr）
- g0 (a)、g1 (b)、g2 (c)、g3 (d)，各一臂 M2b。rate 格點同 974809／974967。
- 送前今日 2,557.2 SU，最壞 40×0.6 h×5＝120，合計 2,677 < 3,000。
- md5（本機＝遠端）：
  - pyhook45 8fe6359d、jsrv45 40efb605、slo_ref 713e15f4；
  - pack 5919c4e2、job 7809e290。

### 975525 結果（hgpn037，30:04，billing 40 → 100.2 SU）—— 精簡判讀（協調者：用量近上限，不再送 job）

**健康檢查**【已證】
- 四臂都載入參考 SLO。
- 載入時各丟掉 130 筆證據（暖機 64＋solo 64＋2）。
- 伺服器端輸入長度和 client 一致（(a) 2047、(b)(d) 511）。
- 唯一的 Traceback 是收尾時的 `x3_srv_cmp.py` 摘要和 uvicorn 關閉時的 CancelledError，不影響數據。

**v1 @90%／@99%（ref 同 score_v1；同臂對照 974809／974967）**【已證，`results/g3/ref_975525/score_v1.txt`】

| 場景 | M2b 新量法 975525 | M2b 舊（974809／974967） | 變化 | pdgo | Y1 | mixed |
|--|--|--|--|--|--|--|
| (a) | 15.67 / 11.14 | 15.42 / 11.83 | +1.6% / −5.8% | 12.90 / 11.00 | 15.37 / 15.02 | 15.69 / 15.07 |
| (b) | 22.48 / 17.36 | 20.48 / 16.77 | +9.8% / +3.5% | 20.56 / 16.91 | 22.24 / 19.48 | 23.86 / 22.19 |
| (c) | 3.64 / 3.03 | 3.28 / 2.31 | +11.0% / +31.2% | 3.40 / 2.75 | 3.22 / 3.02 | 3.14 / 3.01 |
| (d) | ≥9.5 / 4.00 | ≥9.5 / 6.93 | 持平 / −42% | 7.92 / 4.00 | ≥9.5 / 6.88 | 8.07 / 1.50 |

**路徑**（`committed_by_rate.txt`）【已證】
- **暖機造成的第一步全部消失**：(a)(b)(d) 低負載都停在原點 pmoe，不再一開始就進 Y4。
- (a)：r11 以前停在 pmoe；r12 進 Y4，r13 經 Y2，r14 到 Y1。和舊版 r12–14 由負載推動的那段相同。
- (b)：r16 以前停在 pmoe；r19 開始移動（Y4 11%），r22 經 Y4／Y2，r25 到 Y1。
  舊版是 Y4 停到 r22 才動，現在 r19 就移動，r22 達標從 0.84～0.85 升到 0.98。
  @90% 追平 Y1（22.48 對 22.24）。
- (c)：全程停在 pmoe。舊版 r3.5／r4 的 Y4 跨階區塊沒了，等於純 pdgo。
  - 這趟 3.64 / 3.03 落在 pdgo 的高峰（974399 pdgo 3.59 / 3.00）。
  - +31% 主要是不再誤移，不是新的收益【推論】。
- (d)：r4 以前停在 pmoe，r5 開始移動（Y4 41%），r6.5 是 Y4／Y2，r8 才到 Y1。舊版 r2 起就移動、r5 已有 59% 在 Y1。
  - r4 達標 0.99、r5 0.97，所以 @99% 落在 4.00（＝pdgo）。
  - 舊版的 6.93 是靠計分器不計的中位數 SLO 訊號提早移動得來的（MEASURE 975301 三）。
  - 照計分器 SLO，控制器要累積到 500 筆、未達 ≥5 才動，在 r4–r5 的 1–3% 未達率下動得比計分器的 @99% 門檻晚【推論，未逐塊核對 xd】。

**結論**
- 量法對齊後，(b)(c) 明顯改善，(a) @99% 小降，(d) @99% 退回 pdgo 水準。
- 這是控制器在計分量下的真實表現；(d) 舊收益來自計分器看不到的訊號，現在確認了這點。
- 剩下的缺口：
  - (a)(d) @99%：移動太晚。區塊要 500 筆，在 1–3% 未達率下慢。
  - (b) @99% 仍低於 Y1（17.36 對 19.48）。
- 是否重跑四場景正式，由協調者明天決定。

**未做**（用量）
- xd 決策塊對 client 同門檻的逐塊核對。
- (d) 長請求的伺服器端長度核對：前 8 筆都是 511。

## G3 12-06：M2b v2 四場景正式送出＋975525 逐塊核對（0 SU）

**正式表**（取代 §4.0‴）
- 協調者指示，同 job、同節點，mixed／pdgo／M2b v2／Y1。
- (a)(c)：975988（`jobs/bwa_m2r4_ac.job.sh`，`pack_m2r4_ac.lst`，TAG bHa）。
- (b)(d)：等 975988 結束再送（`bwa_m2r4_bd`，TAG bHb）。serving 一次一個。
- M2b 的 SLO 參考 solo 固定：(a)(c) 972794，(b)(d) 974967，和 975525 相同。
- 送前今日 100.2 SU，最壞 240，合計 < 2,400。
- md5（本機＝遠端）：pack ac 8578a61f／bd 5ef2add0，job ac f240b0e0／bd 0ee44268。

**975525 決策塊 vs client 同門檻**【已證，`src/pd/xd_blocks.py`，`results/g3/ref_975525/xd_blocks.txt`】
- 量法對齊成立。控制器每塊的 a 數，和同段 client 依長度 SLO 換算到每 500 筆的未達數相當：
  - (a)：r12 13 對 8.0；r13 11 和 7 對 9.0。
  - (b)：r19 11 對 11.5；r22 12 和 6 對 10.0。
  - (d)：r5 10 對 12.5；r6.5 9 對 15.0；r8 15 對 13.3。
- 舊量法在 r19 的兩塊只數到 4 和 3。
- (d) 長請求的伺服器端長度：間接證實。
  - (d) 塊的 a 數（9–20）跟依長度 SLO 的 client 計數一致，遠低於中位數 SLO 會給的約 100／500（974967）。
  - 所以 8191 長請求是以約 1.09 s 的 SLO 判斷的。

**「移動太晚」的機制**【已證】
- 不是 500 筆裡湊不到 5 個未達。未達率一超過 1%，第一個完整的區塊就會動：(d) r5、(a) r12、(b) r19 都是。
- 真正原因是**每塊的時間和每個負載階一樣長，而且要走三階**：
  - (d) 每塊 85–229 秒，每個負載階 600 筆約 120–150 秒，所以一階大約只能判斷一次。
  - 從原點到 Y1 要 Y4→Y2→Y1 三步，Y1 在 r8 才到。
  - r4 的塊 a＝1：這一塊大部分是 r3 的請求，r3 是 0 未達。r4 本身的 client 未達率剛好是 1.0%（5／500），就是門檻。
- 照規格，r4 停在原點是對的。但要贏 @99%，必須在 r5 開始前已經在 Y1，而 r4 的未達率還沒超過 1%。
- 所以在遞增階梯負載上，反應式控制器每升一階都要付一段過渡期的未達，@99% 才是 4.00【推論】。

**不加常數的加速：評估後不採用，不送 2 GPU**
- 依 @90% 推出 N：(⌊k²⌋＋1)/(1−0.90)＝50。
- 兩層檢定（N＝50 和 N＝500 並行）。
- 二項計算：在觀察到的 1.8–3% 未達率下，一個 500 筆窗內 N＝50 那層先觸發的機率：

  | 未達率 | N＝50 層先觸發 |
  |--|--|
  | 1.8% | 2% |
  | 2.5% | 8% |
  | 3% | 16% |
  | 10% 起 | 才可靠 |

- 結論：
  - 這些情況幾乎都是 N＝500 那層先判，兩層檢定帶來的提早可以忽略。
  - 小區塊多次檢定會讓 (c) 誤移動（已知：M2_MODE=miss 回放 7/12）。
  - 不用回放也能確定沒有收益（回放在中間階本來就不可信）。
- 真正能縮短過渡期的是少走幾階，例如證據強時一次跨多階，但那要多一條規則，先不做。

### 975988 (a)(c) 正式 v2（hgpn079，30:43，約 205 SU；今日 305 SU）【已證，`results/g3/ac_975988/`】

**v1 @90%／@99%，同 job、同節點**

| 場景 | mixed | pdgo | **M2b v2** | Y1 | M2b v1（974809，參考） |
|--|--|--|--|--|--|
| (a) | 15.72 / 15.07 | 12.97 / 10.73 | **15.40 / 10.50** | 15.43 / 15.04 | 15.42 / 11.83 |
| (c) | 3.15 / 3.01 | 3.58 / 3.00 | **3.36 / 2.75** | 3.24 / 3.02 | 3.28 / 2.31 |

deadline k=3：(a) M2b v2 8.32 / 8.02，等於 pdgo，Y1 是 6.50 / 5.15；(c) M2b v2 2.05 / 1.78，和 pdgo 2.06 / 1.78 一樣。

**(a)**
- @90%：M2b 比 pdgo 高 18.7%，和 Y1 打平（−0.2%）。
- @99%：10.50，比 pdgo 低 2.1%，比 Y1 低 30%。
- 路徑：r8 以前停在原點；r11 第二塊（a＝7）進 Y4，r12（a＝10）到 Y2，r13（a＝7）到 Y1。
  r11–r13 各段達標約 0.99，略低於門檻，就是三步過渡期的未達。
  - client 這三段每 500 筆有 5.5–6 個未達，控制器各塊數到 4–10 個。
- r16 退回 Y2：b＝243，TPOT 多數，是對的。
- 和 975525 同樣的「三步過渡」機制，見 12-06 逐塊核對那節。

**(c)**
- @90%：M2b 3.36，比 pdgo 3.58 低 6.1%。
- 原因：r3.5 開始後的第一塊（188 s）a＝5／b＝0／c＝0，剛好在門檻上，而這一塊裡大多是 r3 的請求（r3 每 500 筆 6.2 個未達）。所以移到 Y4。
- r4 那塊 b＝106 → 退回原點。r3.5 有 46%、r4 有 70% 時間在 Y4，r3.5 達標 0.87，pdgo 是 0.94。
- 和 12-05 已記錄的「區塊跨過負載階」機制相同（MEASURE「G3 M2b 剩餘弱點 (2)」）。
  這次 a＝5 剛好過門檻，975525 那趟沒過，所以全程停在原點。
- @99%：M2b 2.75，pdgo 3.00，Y1 3.02。

**小結**
- (a) @90% 拿到 Y 側收益。(a) @99% 和 (c) 的損失，都來自已知的兩個機制：
  - 遞增階梯上的多步過渡；
  - 區塊跨負載階。
- 兩者都不是量法問題：控制器計數和 client 相符。

### 976076 (b)(d) 正式 v2（hgpn018，28:24，約 189 SU；今日 494 SU）【已證，`results/g3/bd_976076/`】

- **g3 (b) 固定 Y1 沒跑成**：
  - 伺服器啟動時 torch.distributed 的埠被占用（EADDRINUSE，port 46107），57 秒後判不健康，跳過全部 bench。
  - 這是基礎設施問題，不是這一臂本身的問題。
  - 已用單卡補跑：976242（`jobs/bwa_m2r4_by1.job.sh`，TAG bHy，最壞 30 SU）。不同 job、不同節點，表上要註明。
- v1 @90%／@99%（ref＝974967 固定 solo，和 M2b 控制器同一份；括號是同 job mixed solo 當 ref）：

| 場景 | mixed | pdgo | **M2b v2** | Y1 |
|--|--|--|--|--|
| (b) | 23.69 / 22.15 | 20.92 / 17.20（20.80 / 17.07） | **22.23 / 16.96**（22.22 / 16.92） | 補跑中 |
| (d) | 8.30 / 1.50 | 7.76 / 4.00 | **≥9.5 / 4.17** | ≥9.5 / 7.00（6.95） |

deadline k=3：(b) M2b 9.56 / 9.06、pdgo 9.57 / 9.06；(d) M2b 4.59 / 3.20、pdgo 4.59 / 3.12、Y1 4.36 / 3.08。

**(b)**
- @90%：M2b 比 pdgo 高 6.3%。@99%：低 1.4%。
- 路徑：r16 以前停在原點；r19 依序到 Y4、Y2；r22 有 93% 在 Y2；r25 起在 Y1。
- r22 達標 0.94，pdgo 是 0.86，這是 @90% 收益的來源。
- r25 是 0.42，pdgo 是 0.67。在全面過載時，Y1 的 TTFT 比原點更差。
  - 但這已在兩邊 @90% 交叉點之外，不影響 goodput。
- 975525 的 22.48 / 17.36 在可重複範圍內。

**(d)**
- @90%：M2b ≥9.5，和 Y1 一樣，比 pdgo 高 ≥22%。
- @99%：4.17，pdgo 4.00，Y1 7.00。
- 路徑和 975525 幾乎一樣（r5 才移動，r8 到 Y1），所以可重複。
- 機制見 12-06 逐塊核對：每塊的時間約等於一個負載階，要走三階。

### 976242 (b) 固定 Y1 補跑（hgpn003，20:14，約 17 SU；今日約 511 SU）【已證，`results/g3/by1_976242/`】
- v1 22.25 / 19.26，deadline k=3 7.73 / 5.27。974967 的 Y1 是 22.24 / 19.48 / 7.67 / 5.27，一致。
- 四場景 v2 正式表已寫進 BWA_PLAN §4.0⁗，取代 §4.0‴（§4.0‴ 加了 superseded 標記）。

### 12-06 對齊重算：決策塊和 client 用同一批 500 筆比（0 SU）【已證，`src/pd/xd_aligned.py`，`results/g3/xd_aligned_v2.txt`】

**為什麼重算**
- 前面「逐塊核對」用的是各段平均的每 500 筆未達率，但區塊會跨段，比不準。
- 975301「一」說還剩約 21 ms，那是 `ttft_basis` 在負載下用 1 筆窗取樣得來的，有偏差。

**做法**
- 由 window log 的 `x.np` 重建每個決策塊用的請求序號：母體在 SLO 載入和每次移動時都會清空，把每次清空前的大小累加。
- 取 solo 之後依序串接的 client 請求中同一段 500 筆。
- 分別在 SLO(L) 和 SLO(L)＋10 ms（solo 時 client 和控制器差約 10 ms）兩個門檻計 client 未達。

**結果**（控制器 a ／ client a @SLO(L) ／ client a @SLO(L)＋10）

| 場景 | 塊 | 數字 | 判讀 |
|--|--|--|--|
| (a) 975988 | r11–r16 各塊 | 4／6／3、7／5／5、10／12／5、4／4／4、7／7／6 | 貼 SLO(L) |
| (d) 976076 | r4–r9.5 各塊 | 10／12／7、11／10／6、14／15／6、10／13／5、23／26／17 | 貼 SLO(L) |
| (c) 975988 | 第一個移動塊 | 5／12／12 | 控制器偏少 |
| (b) 976076 | r16→r19 | 6／13／4 | 落在中間 |
| (b) 976076 | r19 | 11／13／3 | 貼 SLO(L) |
| (b) 976076 | r22 | 54／58／46 | 貼 SLO(L) |

- (c) 那一塊 client 是 12 個 a 型未達加 5 個 b 型。
- 過載後（r25 起）完成順序和到達順序差很多，序號對不上，不判讀。

**結論**
- (a)(d) 控制器計數貼著 client @SLO(L)，明顯不是 SLO(L)＋10 ms。所以 975301「一」的「約 21 ms 殘差」降級為**未證**：那是取樣偏差。
- (b) 大致相符，有一塊偏少，不能完全排除短 prompt 有幾 ms 的殘差。
- (c) 第一個移動塊控制器偏少：用序號對齊在這裡誤差較大，完成順序和到達順序在 r3.5 混了 TPOT 長尾。
- 975301「一」舉的 r22 例子（40 對 69）比的是不同的請求範圍，作廢。
- BWA_PLAN §4.0⁗ 的「不是量法問題」改成：主因不是量法，(b) 可能還有殘差。

**其他核對**
- 976076 g2／g6 的 `slo.json` 都是參考 solo，含 `ttft_L`。
- 975988 與 976076 四個 M2b 臂都有「evidence cleared」（130–131 筆）。

## G3 泛化測試：M2b v2 不改，換負載形狀（12-06，預先登記；2 GPU）

**目的**：驗證協調者的判斷——(c) r3.5 誤移是打平點附近的雜訊加上階梯剛好上跳，(a)(d) @99% 落後是階梯負載的過渡期；兩者都是負載形狀，不是演算法缺資訊。這不是調參。

**設計**（`jobs/bwa_m2r_gen.job.sh`，`pack_m2r_gen.lst`，TAG bJg）
- 只放 M2b v2，不跑低 rate 格點；暖機與 solo 照常。
- (a)：13 → 16 → 13.0 → 11，每段 2,000 筆（每段約 125–180 s，約 3–4 個決策塊）。
- (c)：3.5 → 4.5 → 3.50 → 3，每段 1,000 筆（每段約 220–330 s，約 2 塊）。
- 13.0／3.50 是同一個 rate 再跑一次，只是輸出檔名不同。
- 這個設計同時有平穩長段（第一段從原點開始）、往上跳、往下降（回到同一個 rate），可以看遲滯。
- 不放 pdgo／Y1 對照臂：固定臂沒有狀態，同 rate 的達標可以直接拿 975988 同節點型號的數字當參考。省下約 60 SU。
- 參考達標（975988，每段 1,000 筆，v1 依長度 SLO）：

  | rate | pdgo（原點） | Y1 | 較好的固定臂 |
  |--|--|--|--|
  | (a) r13 | 0.90 | 0.99 | Y1 |
  | (a) r16 | 0.49 | 0.77 | Y1（mixed 0.86） |
  | (a) r11 | 0.99 | 1.00 | 打平 |
  | (c) r3.5 | 0.94 | 0.80 | 原點 |
  | (c) r4.5 | 0.47 | 0.38 | 原點 |
  | (c) r3 | 0.99 | 1.00 | 打平 |

**若是負載形狀問題，預期如下**（每段看後半的承諾階與達標）
- P1 (a) 第一段 r13：段內到達 Y1，後半達標 ≥0.98。
- P2 (a) r16：大多停在 Y1；若 TPOT 多數而退到 Y2，那是有資訊支持的移動。達標 ≥0.74（Y1 −0.03）。
- P3 (a) r13.0（從 r16 降下來）：停在 Y1 附近，達標 ≥0.98。
- P4 (a) r11：哪一階都可以，達標 ≥0.98。
- P5 (c) r3.5（從原點開始，平穩）：後半 Y4 時間 <30%，達標 ≥0.92（pdgo 0.94）。
- P6 (c) r3.50（從 r4.5 降下來）：不系統性地往 Y 走（Y4 <30%），達標 ≥0.92；r3 達標 ≥0.97。

**判定「缺資訊」的條件**
- 任一平穩段的後半，超過 50% 時間停在較差的固定臂那一階，而且達標比較好的固定臂低 >0.03。
- 中間階（Y4／Y2）沒有固定臂數據，只能用時間占比和達標判讀。
- 送前今日約 511 SU，最壞 20×0.6 h×5＝60。

### 976544 泛化測試結果（hgpn013，29:32，billing 20 → 約 49 SU；今日約 560 SU）【已證，`results/g3/gen_976544/`（`gen_seg.txt`、`xd_blocks.txt`）】

**和登記的設計有一處不同**：(a) 每段只跑了 1,000 筆，不是 2,000。log 有傳 nreq＝2000，但 client 每段只有 1,000 筆，推測是 in＝2048 的文字池只有 1,000 條（未查證）。所以 (a) 每段只有約 60–90 s，大約 2 塊，不算「長平穩段」。(c) 照登記跑了 1,000 筆。

**每段結果**（承諾階占比：前半 → 後半；v1：全段／後半；括號是 975988 同 rate 固定臂的全段達標）

| 段 | 承諾階 | v1 | 預期 | 判讀 |
|--|--|--|--|--|
| (a) r13（從原點） | pmoe 100 → Y4 71 | 0.937／0.958（pdgo 0.90，Y1 0.99） | P1 ≥0.98 | 未達，但段太短：第一塊 a＝40 就移動，第二塊之前段已結束。只能說方向對、步數不夠，無法判斷平穩值。 |
| (a) r16（往上） | Y4／Y2 → Y1 58、Y2 41 | 0.845／0.774（pdgo 0.49，Y1 0.77） | P2 ≥0.74 | 過，全段比最好的固定臂還高。 |
| (a) r13.0（往下） | Y1 57／Y2 42 → Y1 61／Y2 38 | 0.984／0.980 | P3 ≥0.98 | 過，≈Y1 0.99。 |
| (a) r11 | Y1 100 | 1.000 | P4 ≥0.98 | 過 |
| (c) r3.5（從原點，平穩） | pmoe 100 → Y4 89 | 0.946／0.968（pdgo 0.94，Y1 0.80） | P5 Y4 <30%、≥0.92 | 達標過，Y4 占比不符預期，見下。 |
| (c) r4.5（往上，過載） | Y4 100 → pmoe 80 | 0.170／0.120（pdgo 0.47，Y1 0.38） | — | 見下 |
| (c) r3.50（往下） | pmoe 90 → pmoe 100 | 0.843／0.844（pdgo 0.94） | P6 不往 Y 走 ✓、≥0.92 ✗ | 見下 |
| (c) r3 | Y4 67 → Y4 100 | 1.000 | ≥0.97 | 過 |

**(c) r3.5 往 Y4 走，是有資訊支持的**
- 這一塊全部是 r3.5 的請求：a＝38／b＝0／c＝0；client 同段每 500 筆是 23／4／0。
- 走到 Y4 後，後半達標 0.968，比 pdgo 的 0.94 還高。
- 所以 975988 那次 r3.5 往 Y4，不能一概當作「誤走」：在 r3.5 平穩負載下，Y4 至少不比原點差。
- 975988 的損失是那一塊跨了 r3／r3.5，而且 Y4 停留期間正好接上 r4。
- 預登記的「Y4 <30%」是錯的預期：我當時假設 r3.5 的最佳階是原點，但那只是 pdgo 和 Y1 兩個固定臂的比較，沒有 Y4 的固定臂數據。

**(c) r4.5 → r3.50：過載的積壓，不是選錯階**
- r4.5 超過容量。從 Y4 進入這一段，下一塊因 TPOT 多數（b＝246、c＝150）退回原點，和 pdgo 較好一致。
- 但 r4.5 前半在 Y4 累積了積壓，全段只有 0.17。
- r3.50 後半 100% 在原點，也就是 pdgo 的設定，達標卻只有 0.844（pdgo 在遞增 trace 的 r3.5 是 0.94）。
- 階和 pdgo 一樣，差的是從 r4.5 帶過來的積壓與排空【推論：沒放同 trace 的固定臂，無法直接對照，這是設計的缺口】。
- 期間有一次往限 prefill 側的移動（pm85）：證據塊是 r4.5 排空的 b 多數。guard 15 s 就拉回。

**對照預先登記的判定**
- 沒有任何一段在後半「超過 50% 時間停在較差的固定臂那一階，且達標低 >0.03」。
  - (a) r13 段太短，不算；(c) r3.50 停在較好的那一階（原點）。
- 所以**沒有缺資訊的證據**。所有偏差都對得上兩個機制：
  - 階梯過渡（每塊時間約等於一段）；
  - 過載積壓帶到下一段。
- 結論和協調者的判斷一致：負載形狀，不加規則【推論；限制見下】。

**限制**
- (a) 段長不足，所以「平穩下會收斂到 Y1」這點，(a) 沒有直接驗證。只有 r13.0 段（從上往下）做到 0.98。
- (c) 的往下段沒有同 trace 固定臂，積壓的歸因是推論。
- 若要補，可在同一趟放同 trace 的 pdgo／Y1，(a) 改用文字池夠長的設定。我先不送。

## G3 泛化測試 2：同 trace 固定臂＋真正的平穩段（12-06，預先登記；4 GPU）

**0 SU 查明**：976544 的 (a) 每段只有 1,000 筆，因為 TEXTPOOL 每段用一片 1,000 條的 prompt（`x3/x3_pool_<wl>_k<k>.json`）。
- 每個 bench 依序用 k0、k1、…；bench_serving 對 sharegpt 資料最多取資料量那麼多筆，所以 nreq＝2000 也只送 1,000 筆。
- 12 片共 12,000 條，跨片重複 0（a、c 都驗過），所以不會有快取作弊。
- 改法（協調者的備案）：每段 1,000 筆，平穩段用兩段同 rate 連續（13→13.0），各用自己那一片 prompt。

**設計**（`jobs/bwa_m2r_gen2.job.sh`，`pack_m2r_gen2.lst`，TAG bKg；M2b v2 不改）
- (a)，g0 M2b、g1 Y1：13 → 13.0 → 16 → 13.00 → 13.000 → 11，每段 1,000 筆。
  - 從原點開始的平穩段約 154 s，約 4 塊。往下降之後也有兩段 13。
- (c)，g2 M2b、g3 pdgo：3.5 → 4.5 → 3.50 → 3，每段 1,000 筆（和 976544 同一個 trace）。
- 為什麼這樣選對照臂（最省、又能判讀）：
  - (a) 要問的是「平穩下會不會收斂到 Y1」，所以對照 Y1。pdgo 在 r13 已知較差（0.90）。
  - (c) 要問的是「降回 r3.50 時的損失是不是積壓」：M2b 那時停在原點，所以對照同 trace 的 pdgo（原點設定）。
- --time 36 min，最壞 40×0.6×5＝120 SU；送前今日約 560。

**預期（若是負載形狀問題）**
- Q1 (a) 第二段 13.0（平穩段後半）：M2b 多數時間在 Y1，達標和同 trace Y1 差 ≤0.02。
- Q2 (a) r16：M2b ≥ 同 trace Y1 −0.03。
- Q3 (a) 13.00／13.000（往下降之後）：M2b 和同 trace Y1 差 ≤0.02。
- Q4 (c) r3.50（從 r4.5 降下來）：同 trace pdgo 也明顯低於它在 r3.5 第一段的值（積壓也傷到 pdgo）。
  M2b 和同 trace pdgo 差 ≤0.03。
- Q5 (c) r3.5 第一段：M2b ≥ 同 trace pdgo −0.02（976544 是 0.946 對 975988 pdgo 0.94）。

**判定「缺資訊」**
- 平穩段（Q1、Q3）的 M2b 後半，大多時間停在非 Y1 的階，而且比同 trace Y1 低 >0.03。
- 或 Q4 的 pdgo 在 r3.50 沒有掉下來（≥0.92），而 M2b 低 >0.03，代表損失來自 M2b 的選擇而不是積壓。

### 976632 泛化測試 2 結果（hgpn003，30:40，billing 40 → 約 102 SU；今日約 663 SU）【已證，`results/g3/gen2_976632/`（`gen_seg.txt`、`xd_blocks.txt`）】

**每段達標（v1 全段／後半）**，M2b 和同 trace 固定臂同節點：

| 段 | M2b 承諾階（前半 → 後半） | M2b | 同 trace 固定臂 | 差（全段） |
|--|--|--|--|--|
| (a) r13（從原點） | pmoe 100 → Y4 72 | 0.937／0.956 | Y1 1.000／1.000 | −0.063（過渡） |
| (a) r13.0（平穩第二段） | Y4／Y2 → Y1 66、Y2 33 | 0.993／1.000 | Y1 0.998／1.000 | −0.005 |
| (a) r16 | Y1 100 → Y2 50／Y1 49 | 0.748／0.692 | Y1 0.756／0.700 | −0.008 |
| (a) r13.00（往下） | Y2 58／Y4 41 → Y2 64／Y4 35 | 0.985／0.994 | Y1 1.000／1.000 | −0.015 |
| (a) r13.000 | Y2 100 → Y1 63 | 0.994／1.000 | Y1 1.000／1.000 | −0.006 |
| (a) r11 | Y1 100 | 1.000 | Y1 1.000 | 0 |
| (c) r3.5（從原點） | pmoe 100 → Y4 89 | 0.951／0.974 | pdgo 0.922／0.920 | +0.029 |
| (c) r4.5（過載） | Y4 100 → pmoe 80 | 0.178／0.132 | pdgo 0.165／0.124 | +0.013 |
| (c) r3.50（往下） | pmoe 91 → pmoe 100 | 0.851／0.846 | pdgo 0.838／0.832 | +0.013 |
| (c) r3 | Y4 69 → Y4 100 | 1.000 | pdgo 0.994 | +0.006 |

**逐條對答案**
- Q1（平穩段後半 M2b 多數在 Y1，和 Y1 差 ≤0.02）：**過**。13.0 段後半 Y1 66%，達標 1.000 對 1.000，全段差 −0.005。
- Q2（r16 ≥ Y1 −0.03）：**過**，−0.008。
- Q3（往下後兩段 13 和 Y1 差 ≤0.02）：**過**，−0.015 和 −0.006。
  - 13.00 段停在 Y2／Y4：r16 的 TPOT 多數塊（b＝114）先把它推回 Y2；下一塊又因跨了 r16→r13 段（a＝22／b＝72）退到 Y4。這是區塊跨段，第三塊就回到往 Y 的方向。
- Q4（積壓：同 trace pdgo 在 r3.50 也掉，M2b 和 pdgo 差 ≤0.03）：**過**。
  - pdgo 從第一段 r3.5 的 0.922 掉到 r3.50 的 0.838；M2b 0.851，還略高。
  - 所以 976544 那段的損失是 r4.5 過載的積壓，兩臂都一樣，**不是 M2b 選錯階**【已證】。
- Q5（r3.5 M2b ≥ pdgo −0.02）：**過**，+0.029。整塊都是 r3.5 時，往 Y4 的移動有收益。
- 「缺資訊」判定兩條都沒有觸發。

**結論**
- 協調者的判斷得到證實：
  - (c) r3.5 的誤移：整塊是 r3.5 時往 Y4 反而贏（+0.029），975988 的損失來自區塊跨了 r3／r3.5，而且 Y4 停留時正好接上 r4。
  - (a)(d) @99% 落後：是遞增階梯上的過渡。平穩段第二段就和最好的固定臂打平，差 ≤0.015。唯一的明顯差距是第一段從原點起步的 −0.063。
  - 往下降的損失：過載積壓，同 trace pdgo 一樣受影響。
- 依使用者原則（些微誤差、負載形狀造成的走錯不加規則），M2b v2 維持不變。
