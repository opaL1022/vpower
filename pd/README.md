# 同卡 PD 分離 — 階段 0（mini：量測 harness、最強 baseline、上限參考、機制前提）

日期：2026-11-23。機器：mini（Ryzen AI MAX+ 395／Radeon 8060S gfx1151，40 CU，LPDDR5X ~200 GB/s 共用）。
llama.cpp `5157172`（2026-06-16），`build-rocm/`（HIP，GGML_HIP_GRAPHS=ON，FA=ON，rocWMMA FA=OFF）。ROCm 函式庫用 `/opt/rocm/core-7.11/lib`。
時脈：全程 `vp-gpuclk reset`（auto，600–2900 MHz）；每支腳本開始與結束（含失敗、TERM）都 reset。
mini 上的檔案：`~/vpower/pd/`（umask 077）；本機副本：本目錄，原始資料：`data/`。
計分：`SCOREBOARD.md` v1（凍結，未改；sha256 見 `SCOREBOARD.sha256`）。

> **階段 1（2026-12-01）**：同卡 PD 移植到 llama.cpp 的結果在文末「階段 1：移植最終設計」——(b) goodput +47%（其中約 19 個百分點來自 P/D 分開，其餘來自 decode id 壓實）、(a) −59%、(d) −48%，P99 TBT ≤5·T_iter 只有 PD 做得到。

> **階段 2（2026-12-01）**：同一套 PD 原封搬到 NVIDIA V100（art）的結果在文末「階段 2：移植到 V100（art）」——decode 並行時 prefill 的慢化從 APU 的 ×2.18 降到 ×1.43（B=1），但 decode 的慢化從 ×1.2 升到 ×2.2–2.9，總重疊收益 G 反而較低（1.08–1.20 對 APU 1.31–1.35）——「APU 的慢化來自共用頻寬」這個歸因沒有被證實。計分：(a) −23%、(b) +51%（PD 交叉點在 1.4–1.6 req/s 之間，+39～+59%）、(d) −5%～−10%（刀口）（APU −59%／+47%／−48%）；(b) 的 P99 TBT ≤5·T_iter 在網格內兩者都沒達到。

## 摘要（2026-11-24）

**最強 baseline（llama-server 連續批次＝時間多工 chunked prefill；SCOREBOARD v1，k=7.5、90% 達標，req/s；rep1 / rep2）**

| 工作負載 | goodput 最強組態 | goodput q90 k7.5 | q99 k7.5 | q90 k10 | P99 TBT 容量 m=25 最強 | 容量 | m=5 容量 |
|---|---|---|---|---|---|---|---|
| (a) 2048/256 | `np16 -b 2048 -ub 2048`（下界：np 8–16 之間沒掃） | 0.337 / 0.370 | <0.25 / <0.30 | 0.426 / 0.405 | `np8 -b 512 -ub 512` | 0.314 / 0.313 | 所有臂 <0.25 |
| (b) 512/512 | `np32 -b 512 -ub 512` | 0.552 / 0.552 | 0.501 / <0.50 | 0.572 / 0.578 | `np32 -b 512`（0.552 / 0.563）≈ `np16 -b 256`（0.565，只 rep1）：無法區分；np32 的 P99 TBT 420 ms 對門檻 425 ms 是刀口，由 chunk 大小決定而非 rate，0.55 主要是排隊條件 | ≈0.55–0.57 | 所有臂 <0.45 |
| (c) ShareGPT 型 | **無有效 baseline**（non-unified KV 在混合長度下病態，見 (c) 節） | — | — | — | — | — | — |

（goodput 換算 good output tok/s：(a) 0.3 req/s 時 69–75、(b) 0.5 req/s 時 234–235。）

**上限與可拿回的空間（推論，用量到的 decode 單獨、prefill 單獨、雙 context 並行係數估算，不是量測）**
- (a) 在 0.3 req/s：baseline TPOT p50 90–92 ms、ITL p50 53 ms、P99 TBT 1.34 s；同時 decode 中的 request 平均 6.8 個，decode 單獨在 C≈7 是 ~26 ms/step，雙 context 並行時 ×1.35 ⇒ ~35 ms。⇒ TPOT 可降 ~2.5 倍、P99 TBT 可從 1.3 s 降到數十 ms（m=5 容量從 <0.25 變成可達）。
  但 (a) 是 prefill 綁：prefill 需求 0.3×2048/1,610 ≈ 38% GPU，並行時 prefill 變慢 ×1.75 ⇒ 有效 prefill 容量約 920 tok/s（0.45 req/s）。goodput 上限估 ~0.40–0.45 req/s，對 0.34–0.37 是 **+10–30%**（與兩次重複的差同量級）；越接近飽和越少。
- (b) 在 0.5 req/s：baseline TPOT p50 87 ms、ITL p50 65 ms；decode 中平均 19.5 個，decode 單獨在 C≈20 約 35 ms；prefill 只佔 ~17% GPU ⇒ TPOT 可降到 ~38 ms（~2.3 倍）。goodput 現在卡在 TTFT（0.65 時 TTFT p90 4.8–5.0 s > 2.45 s），decode 單獨容量 C=32 約 622 tok/s（≈1.2 req/s）⇒ 上限估 0.8–0.9 req/s，**+45–60%**。
- 兩邊共同：baseline 的 TBT 尾巴＝一個 `-b` chunk；chunk 越小 TBT 越好但吞吐與 TTFT 變差（篩選表）。
- **（2026-11-25 已查明，見「階段 0 追加」）上面的空間是上限，含一個 llama-server 額外開銷**：decode step 在 slot 部分佔用時比全滿時慢（(a) np16 ITL p50 在 0.25–0.35 是 52 ms、≥0.45 是 34 ms；(b) np32 在 0.5 是 65 ms、≥0.65 是 49–50 ms；decode 單獨 C=8 只要 27 ms），帶 prefill 的輪次只佔少數，撐不起 p50。(c) 用 `-kvu` 消掉了同樣的症狀。這部分可能用組態就拿回，不是同卡 PD 的功勞——見「追加檢查」。

**機制前提**
| 前提 | 結論 | 主要證據 |
|---|---|---|
| HIP stream priority（gfx1151） | **無效（對保護 decode）**：調高優先權拿不到任何好處；只能把對方往後排；無搶佔，下限是佔用中 WG 退場 | `prio_run1..4`：探測 high vs 同優先權無法區分（alu 0.43–0.52 vs 0.43–0.45 ms）；探測 low 時 ×3 |
| 雙 llama_context 共用權重、雙執行緒 | **有效但不穩定**：kernel 真的在 GPU 上重疊（rocprof：decode kernel 時間 ≥98% 與 prefill 重疊；G=1.30–1.36），decode ×1.35、prefill ×1.7–1.8；**預設 ROCclr 設定下間歇性 decode 被餓死（×16）**，`GPU_MAX_HW_QUEUES=16` 6/6 次正常 | `dualctx_*`、`rocprof_*_overlap.txt`、`dualctx_starve.txt`、`dualctx_hwq16.txt` |
| KV 跨 context 搬移 | **可行**：2,048 token（72 MiB）get ~7 ms＋set ~6 ms，下一 token logits 逐位元相同；條件是兩邊 KV stream 數相同；ON_DEVICE 旗標跨 context 會 abort | `dualctx_kv2*.txt` |
| 雙 server 行程＋HSA_CU_MASK | **無效（反而更差）**：decode 在對方 prefill 時 ×2.4（24/16）／×2.9（20/20），不切 ×2.0；prefill 吞吐也降 15–28% | `cumask_summary.txt` |

**建議下一階段設計**（共用一份權重不違背解耦：解耦指兩個 phase 各自排程、各自調設定、不互等；2026-11-25 協調者釐清）：單行程、兩個 llama_context 共用一份權重（prefill ctx／decode ctx 各自執行緒與 stream，**不要單執行緒鎖步**），
`GPU_MAX_HW_QUEUES≥8` 並在啟動時驗證兩個 context 落在不同 HSA queue；**不依賴 stream priority**，改用「prefill 端送出量控制」（限制每次送出的 ubatch 大小／每個 decode step 期間允許的 prefill token 數）來界定 decode 的膨脹；
KV 交接用 `llama_state_seq_get/set_data`（兩個 context 同 n_stream 配置），序列在 prefill 完成後搬到 decode ctx。**不做** CU mask。
同一負載的雙 context vs 雙行程對照已做（「階段 0 追加」B）：中位數相近（雙 context 略好），但雙 context 有偶發 ~310 ms 單步停頓、雙行程沒有。

**風險**
1. 餓死的雙穩態現象機制未明（只有 HW queue 數的對照證據）；若下一階段在真實 server 迴圈裡再現，整個設計會失效。
2. (a) 這種 prefill 綁的負載，並行讓 prefill 變慢 ×1.75，接近飽和時可能讓 goodput 變差；收益主要在 TBT／TPOT 與 (b) 類負載。
3. 共用頻寬（APU，CPU/GPU 同一塊 LPDDR5X）是主要干擾源；結論不一定能搬到 H200（HBM、MPS/green context 都不同）。
4. KV 需要兩份池（prefill ctx 與 decode ctx），搬移每 2k token ~13 ms 且經 host buffer。
5. llama.cpp 本身的兩個坑會污染比較：串流非法 UTF-8 截斷（harness 用 logit_bias 繞過）、non-unified KV 在混合長度下的病態（(c)）。
6. (a) 的跨越點附近兩次重複差 0.06–0.10（達標率），收益要大於這個才算數。
7. 沒做：Qwen2.5-7B（權重不在）、Llama-1B 對照（完全沒跑）、(c) 的有效 baseline、篩選的輕負載 rate、`-fa off`（crash）、np4；rep2 只在跨越點兩側。

## 偏離與已知問題（先讀）

1. **Qwen2.5-7B 沒有做**：HF cache 的 `models--Qwen--Qwen2.5-7B-Instruct` 與 `-GGUF` 都只有 `refs/`（12 KB），沒有權重。依指示不下載、不硬做。
2. **llama-server 串流被截斷的 bug（已繞過，影響所有臂相同）**：隨機 token 的 prompt 會讓模型輸出亂碼；某些輸出含「單獨不是合法 UTF-8」的 byte-level token，
   server 在把 chunk 轉 JSON 時丟例外（log 出現 `common_chat_peg_parse: unparsed Content-only output` 後緊接 `srv stop: cancel task`），串流被切斷、task 被取消。
   機制是推論（nlohmann::json 對非法 UTF-8 丟例外），證據：(i) 被切的 request 都在這兩行之後結束；(ii) 用 logit_bias 禁掉 1,448 個（Qwen；Llama 1,352 個）單獨不是合法 UTF-8 的 token 後，
   A/B 96 個 request 0 次 vs 不禁 2 次（`data/t3_*`），之後所有正式資料 0 次（見各表 integrity 欄）。禁用清單由 `badtok.py` 從 GGUF 詞表算出（`badtok_q3b.json`），只改取樣、不改任何 GPU 工作。
   早期（禁用前）的探測資料移到 `data/old_preban/`，只作定 rate 範圍參考。
3. **mini 開工前時脈狀態是 `high`（2900/2900 鎖定）**，不是 reset 狀態；第一支腳本起就 reset 成 auto，全部資料都在 auto 下量。
4. **篩選（screening）每臂只有 60 個 request**（丟前後 10% 後 48 個），不是計分等級；計分等級（≥300 request）只對篩出的組態做 rate 網格。
5. `-kvu`（unified KV）在多 slot 時 attention 會掃過所有 slot 的 KV，3B、np16 下 TPOT 變成 ~3 倍（早期探測，`data/old_kvu/`）；正式 baseline 一律不用 `-kvu`，`-c` = np × 3072。

## Harness

| 檔 | 用途 |
|---|---|
| `pdbench.py` | 負載產生器（只用標準庫）。open-loop Poisson（`--mode open --rate R --n N`）、closed-loop（`--mode closed --conc C`）、burst（C 個同時送）。逐 request 寫原始 JSONL：`arrival`（排定的 Poisson 到達）、`send`、每個串流 chunk 的到達時間與 token 數、`final`（server 回報的 `tokens_predicted`、`tokens_evaluated`、`timings` 含 `prompt_ms`、`cache_n`）、`err`、`n_zero_chunks`。header 記 argv、host、wall clock。 |
| `pdscore.py` | 照 SCOREBOARD v1 從原始資料計分（主指標 goodput k=7.5／10、90%／99%，內插；good tok/s；副指標 P99 TBT ≤ 5／25·T_iter 且排隊中位數 < 2 s 的容量；也報吞吐、TTFT p50/p90/p99、ITL p50/p99、TPOT），並印 integrity 欄（err／中途 0 長度 chunk／prompt cache 命中／輸出不足）。 |
| `pdsum.py` | 篩選用的描述性摘要（不是計分）。 |
| `pdref.py` | 上限參考：decode 單獨（burst 視窗內）、prefill 單獨。 |
| `pdlib.sh`／`campaign.sh`／`mkplan.py` | server 啟停（`--cache-ram 0 --no-cache-prompt -t 4 -ngl 99`）、GPU 監看（功耗／sclk／溫度／busy% 每 200 ms）、plan 檔批次執行（可用 `PAUSE` 檔暫停、可續跑）。跑之前都複製成 `run_*.frozen.sh`。 |
| `cumask.sh`／`pdcumask.py` | 雙 server 行程 HSA_CU_MASK 干擾實驗。 |
| `prio.hip`／`dualctx.cpp`／`pdoverlap.py` | 機制前提的 HIP／libllama 測試，與 rocprofv3 kernel trace 的重疊分析。 |
| `badtok.py` | 從 GGUF 算出要禁的 token（見偏離 2）。 |

用法（在 mini 上）：
```
source ~/vpower/pd/pdlib.sh
srv_start NAME q3b -c 49152 -np 16 -b 512 -ub 512 -fa on -cb
warm fixed:2048:256 4 8                                     # 暖機，用 skip=900000 的 prompt（不會和量測重疊）
bench --wl fixed:2048:256 --mode open --rate 0.4 --n 300 --seed 1 --tag rep1 --out $DATA/x.jsonl
srv_stop
python3 pdscore.py --solo data/solo_*.jsonl --runs data/grid_*.jsonl --json score.json
```

設計要點：
- **prompt**：每個 request 是 seeded RNG 抽出的隨機 token id 序列（id 1000–29999），長度精確等於 L_in；request i 的 prompt 與長度只由 (seed, wl, i) 決定，與 rate、模式、臂無關 ⇒ 各臂共用同一批 prompt。
- **避開 prompt cache**：(1) 每個 request 的 token 序列都不同（隨機，無共同前綴）；(2) 每個 request 帶 `cache_prompt: false`；(3) server 用 `--no-cache-prompt --cache-ram 0`。驗證：server 回報的 `timings.cache_n` 在所有計分資料都是 0（integrity 欄）。
- **固定輸出長度**：`n_predict = L_out`、`ignore_eos: true`、`stop: []`、`temperature: 0`；驗證 `tokens_predicted == L_out`（integrity 欄）。
- **到達**：seeded unit-exponential 間隔 ÷ rate（同 seed 下各 rate 是同一串間隔縮放）。
- **工作負載**：(a) `fixed:2048:256`；(b) `fixed:512:512`；(c) `sharegpt`＝自訂 log-normal，擬合 Nexus（arXiv 2507.06608，Table 1）報的 ShareGPT 長度統計（輸入 mean/P50/P95/P99 496/432/970/1367；輸出 97/37/383/474）：輸入 LogNormal(ln 432, 0.525) 截在 [16, 2048]、輸出 LogNormal(ln 37, 1.388) 截在 [4, 1024]（σ 由 mean/median 算；擬合的輸入 P95/P99＝1023/1467，輸出 362/933（截斷前））。
- **HTTP client**：自寫 raw-socket HTTP/1.1＋容錯 chunked 解析（`Connection: close`、`TCP_NODELAY`）。最早用 `http.client`，有 2–5% request 中途結束，原因就是偏離 2 的 server bug；容錯解析會記 `n_zero_chunks`，所有正式資料都是 0。
- **token 計時**：以串流 chunk 為單位。server 遇到不完整 UTF-8 會把 token 扣住與下一個合併送出（`held` 欄）；禁用清單之後 held＝0%。TPOT 用 server 的 `tokens_predicted` 當分母。
- **排隊延遲**＝第一個 token − arrival − server `prompt_ms`。

## llama-server 的排程（讀碼，`tools/server/server-context.cpp`）
每一輪 `update_slots` 把所有 decode 中 slot 的 1 個 token 加上待處理 prompt 的 token 塞進同一個 batch，上限 `-b`（n_batch）；
`llama_decode` 內部再切成 `-ub`（n_ubatch）大小的 ubatch 依序算完才 sample。⇒ **decode token 的間隔下限就是「一整個 `-b` chunk 的 prefill」**；`-ub` 只影響 kernel 效率。
這就是「時間多工的 chunked prefill」：chunk size＝`-b`。

## Baseline 篩選（Qwen2.5-3B Q8_0；每臂 60 request、丟前後 10%、2 次重複；`data/scr_*`）

計分門檻暫用 `solo_np16_b2048_ub2048_*`（TTFT_solo(2048)=1,236 ms、(512)=329 ms；TPOT_solo ≈ 17.0–17.4 ms）。每格「rep1/rep2」。integrity＝err＋中途 0 長度 chunk＋cache 命中＋輸出不足（全 0）。
所有臂共同：`-ngl 99 -t 4 --cache-ram 0 --no-cache-prompt -c np×3072`（non-unified KV），`-fa on`。

### (a) prefill 重：輸入 2048／輸出 256（rate 0.38 ≈ 70% 飽和、0.5 ≈ 飽和附近；飽和點來自探測 `data/old_preban/sat0_*`：0.6 req/s 起排隊發散）
| arm | rate | att k7.5 | att k10 | out tok/s | TTFT p50/p90 ms | TPOT p50/p90 ms | ITL p50/p99 ms | P99 TBT ms | queue p50 s | integrity |
|---|--:|---|---|---|---|---|---|---|---|---|
| np16_b2048_ub2048 | 0.38 | 1.00/1.00 | 1.00/1.00 | 83/82 | 1473/1515 / 2973/2984 | 91/90 / 108/114 | 49.0/48.7 / 1334/1335 | 1334/1335 | 0.03/0.03 | 0/0 |
| np16_b2048_ub2048 | 0.5 | 1.00/1.00 | 1.00/1.00 | 103/103 | 2445/2572 / 4739/5115 | 114/114 / 121/122 | 46.7/37.9 / 1342/1348 | 1342/1348 | 0.19/0.23 | 0/0 |
| np16_b2048_ub512 | 0.38 | 1.00/1.00 | 1.00/1.00 | 83/82 | 1539/1541 / 3126/3135 | 88/95 / 110/109 | 46.3/47.4 / 1379/1381 | 1379/1381 | 0.03/0.04 | 0/0 |
| np16_b2048_ub512 | 0.5 | 0.98/0.98 | 1.00/1.00 | 104/103 | 2810/2412 / 5324/4605 | 117/115 / 124/121 | 35.8/33.5 / 1415/1396 | 1415/1396 | 0.84/0.43 | 0/0 |
| np16_b1024_ub1024 | 0.38 | 1.00/1.00 | 1.00/1.00 | 82/82 | 1715/1700 / 3211/3205 | 98/98 / 115/115 | 49.2/49.1 / 732/735 | 732/735 | 0.04/0.03 | 0/0 |
| np16_b1024_ub1024 | 0.5 | 0.96/0.96 | 1.00/1.00 | 104/104 | 2697/2698 / 5512/5569 | 118/118 / 124/124 | 37.0/37.0 / 732/734 | 732/734 | 1.07/1.08 | 0/0 |
| np16_b1024_ub512 | 0.38 | 1.00/1.00 | 1.00/1.00 | 82/82 | 2100/1755 / 3320/3230 | 100/98 / 118/114 | 49.1/48.1 / 746/742 | 746/742 | 0.03/0.03 | 0/0 |
| np16_b1024_ub512 | 0.5 | 0.96/0.96 | 1.00/1.00 | 102/104 | 4017/3012 / 6969/5847 | 119/120 / 123/123 | 34.1/36.0 / 753/751 | 753/751 | 2.04/1.38 | 0/0 |
| np16_b512_ub512 | 0.38 | 0.94/0.98 | 1.00/1.00 | 80/81 | 1972/1982 / 3640/3690 | 107/101 / 129/127 | 51.0/50.8 / 437/423 | 437/423 | 0.04/0.04 | 0/0 |
| np16_b512_ub512 | 0.5 | 0.90/0.90 | 1.00/1.00 | 96/101 | 6762/5541 / 9002/7758 | 123/124 / 124/125 | 34.4/35.1 / 489/449 | 489/449 | 4.69/3.80 | 0/0 |
| np8_b2048_ub512 | 0.38 | 1.00/1.00 | 1.00/1.00 | 83/83 | 2298/2343 / 5614/5637 | 65/64 / 72/72 | 27.0/27.0 / 1398/1399 | 1398/1399 | 0.21/0.21 | 0/0 |
| np8_b2048_ub512 | 0.5 | 0.52/0.52 | 0.65/0.65 | 96/96 | 8774/8745 / 15490/15339 | 66/65 / 66/66 | 27.0/27.0 / 1406/1404 | 1406/1404 | 7.32/7.29 | 0/0 |
| np8_b512_ub512 | 0.38 | 1.00/1.00 | 1.00/1.00 | 84/83 | 2068/2088 / 5902/6093 | 67/67 / 72/74 | 27.0/27.0 / 390/390 | 390/390 | 0.07/0.10 | 0/0 |
| np8_b512_ub512 | 0.5 | 0.46/0.46 | 0.54/0.54 | 93/93 | 9886/9906 / 18066/17931 | 67/67 / 68/68 | 27.0/27.0 / 399/399 | 399/399 | 8.23/8.25 | 0/0 |
| np8_b256_ub256 | 0.38 | 0.98/0.96 | 1.00/1.00 | 83/83 | 3317/3306 / 7702/7730 | 72/73 / 75/75 | 27.0/27.0 / 239/238 | 239/238 | 1.30/1.30 | 0/0 |
| np8_b256_ub256 | 0.5 | 0.27/0.27 | 0.46/0.46 | 87/87 | 13097/13134 / 25210/25377 | 72/72 / 73/73 | 27.0/27.0 / 241/242 | 241/242 | 11.19/11.23 | 0/0 |
| np16_b256_ub256 | 0.38 | 0.71/0.71 | 0.94/0.94 | 80/80 | 2510/2551 / 6498/6759 | 114/119 / 139/137 | 51.7/53.1 / 306/310 | 306/310 | 0.13/0.07 | 0/0 |
| np16_b256_ub256 | 0.5 | 0.15/0.00 | 0.48/0.60 | 91/91 | 12635/10190 / 17597/15224 | 133/135 / 143/138 | 51.2/66.0 / 313/307 | 313/307 | 8.95/8.10 | 0/0 |
| np16_b128_ub128 | 0.38 | 0.10/0.10 | 0.31/0.31 | 66/65 | 15524/15842 / 24684/24686 | 169/169 / 175/175 | 165.9/165.8 / 213/213 | 213/213 | 10.24/10.23 | 0/0 |
| np16_b128_ub128 | 0.5 | 0.00/0.00 | 0.23/0.23 | 67/67 | 30236/28894 / 51203/50588 | 167/168 / 173/173 | 167.1/165.6 / 213/213 | 213/213 | 23.76/21.76 | 0/0 |

### (b) decode 重：輸入 512／輸出 512（rate 0.4、0.55）
| arm | rate | att k7.5 | att k10 | out tok/s | TTFT p50/p90 ms | TPOT p50/p90 ms | ITL p50/p99 ms | P99 TBT ms | queue p50 s | integrity |
|---|--:|---|---|---|---|---|---|---|---|---|
| np16_b1024_ub1024 | 0.4 | 1.00/1.00 | 1.00/1.00 | 170/176 | 389/404 / 424/430 | 43/49 / 53/52 | 41.1/44.0 / 370/374 | 370/374 | 0.02/0.02 | 0/0 |
| np16_b1024_ub1024 | 0.55 | 1.00/1.00 | 1.00/1.00 | 223/221 | 408/408 / 648/1019 | 51/51 / 56/55 | 46.3/46.0 / 387/385 | 387/385 | 0.02/0.02 | 0/0 |
| np16_b2048_ub512 | 0.4 | 1.00/1.00 | 1.00/1.00 | 172/170 | 408/398 / 433/430 | 47/44 / 55/54 | 43.4/43.2 / 373/371 | 373/371 | 0.03/0.02 | 0/0 |
| np16_b2048_ub512 | 0.55 | 1.00/1.00 | 1.00/1.00 | 220/222 | 413/415 / 863/694 | 51/51 / 56/57 | 46.3/46.4 / 384/389 | 384/389 | 0.03/0.03 | 0/0 |
| np16_b512_ub512 | 0.4 | 1.00/1.00 | 1.00/1.00 | 171/171 | 466/462 / 567/581 | 48/48 / 56/56 | 43.7/43.7 / 369/372 | 369/372 | 0.02/0.02 | 0/0 |
| np16_b512_ub512 | 0.55 | 1.00/1.00 | 1.00/1.00 | 218/218 | 492/488 / 1157/1152 | 52/52 / 58/58 | 46.5/46.6 / 380/381 | 380/381 | 0.03/0.03 | 0/0 |
| np32_b512_ub512 | 0.4 | 1.00/1.00 | 1.00/1.00 | 180/179 | 420/420 / 523/524 | 28/28 / 44/47 | 24.6/24.5 / 348/350 | 348/350 | 0.02/0.01 | 0/0 |
| np32_b512_ub512 | 0.55 | 1.00/1.00 | 1.00/1.00 | 231/231 | 463/460 / 788/778 | 44/45 / 63/64 | 31.3/31.2 / 376/374 | 376/374 | 0.02/0.02 | 0/0 |
| np16_b256_ub256 | 0.4 | 1.00/1.00 | 1.00/1.00 | 169/169 | 539/547 / 755/773 | 50/51 / 57/57 | 44.0/44.9 / 222/224 | 222/224 | 0.02/0.03 | 0/0 |
| np16_b256_ub256 | 0.55 | 0.98/0.98 | 1.00/1.00 | 211/210 | 598/602 / 1635/1701 | 53/53 / 61/61 | 47.9/47.8 / 239/239 | 239/239 | 0.04/0.04 | 0/0 |
| np16_b128_ub128 | 0.4 | 1.00/1.00 | 1.00/1.00 | 166/165 | 780/806 / 1267/1358 | 57/57 / 64/62 | 45.9/45.3 / 178/177 | 178/177 | 0.03/0.03 | 0/0 |
| np16_b128_ub128 | 0.55 | 0.79/0.79 | 0.90/0.90 | 208/209 | 965/904 / 3209/3039 | 54/55 / 63/62 | 34.0/34.1 / 180/179 | 180/179 | 0.06/0.07 | 0/0 |
| np8_b512_ub512 | 0.4 | 0.85/0.85 | 0.92/0.92 | 171/171 | 478/476 / 3049/3030 | 35/35 / 40/40 | 25.1/25.0 / 365/364 | 365/364 | 0.03/0.04 | 0/0 |
| np8_b512_ub512 | 0.55 | 0.23/0.23 | 0.23/0.23 | 213/213 | 6602/6602 / 11437/11383 | 31/30 / 34/34 | 25.1/25.1 / 374/372 | 374/372 | 6.18/6.18 | 0/0 |
| np16_b512_ub512_nocb | 0.4 | 0.02/0.02 | 0.04/0.04 | 47/46 | 135219/136197 / 458306/460254 | 17/17 / 17/17 | 17.0/17.1 / 18/18 | 18/18 | 134.89/135.87 | 0/0 |
| np16_b512_ub512_nocb | 0.55 | 0.00 | 0.00 | 46 | 163751 / 467094 | 17 / 17 | 17.0 / 18 | 18 | 163.42 | 0 |

未跑／不可用：
- `-fa off`：這份編譯一處理 request 就 crash（`CUBLAS_STATUS_INTERNAL_ERROR`，`srv_srv_scr_a_np16_b512_ub512_faoff_r0.38_rep1.log`），無法比較。
- `-nocb`（關連續批次）：只做 (b)；一次只服務一個 request（TPOT 17 ms＝單獨 decode，但 TTFT 135–460 s），退化，rep2 的 0.55 省略。
- np4 的兩臂：為省時間略過（預期並行數 5–13 > 4）。
- 輕負載 rate（例如 0.2）沒有在篩選裡跑：兩個 rate 下所有臂 2 次重複的差都很小，篩選已能分出高下；輕負載點在計分網格裡涵蓋。

觀察：
- **chunk（`-b`）決定 token 間隔的尾巴**：P99 TBT ≈ 一個 `-b` chunk 的 prefill 時間（b2048 ≈ 1.33–1.42 s、b1024 ≈ 0.73–0.75 s、b512 ≈ 0.39–0.49 s、b256 ≈ 0.24–0.31 s、b128 ≈ 0.18–0.21 s），與 rate 幾乎無關。
- **chunk 越小，吞吐越低、排隊越早發散**：(a) 在 0.5 req/s，b128 只剩 67 tok/s（b2048 103），排隊中位數 22–24 s。`-ub` 在相同 `-b` 下影響很小（ub2048 比 ub512 的 TTFT 略好）。
- **slot 數的非單調效應（未解釋）**：同樣 b512，(a) np8 的 TPOT p50 67 ms、np16 101–107 ms；(b) np8 35 ms、np16 48 ms、**np32 28 ms**。np8 在高 rate 是因為 slot 不夠而排隊（TTFT 暴增）。np32 優於 np16 的原因未查（推測與 non-unified KV 下 ubatch 依序列切分的方式有關，下一階段要看 server 每輪實際送出的 ubatch 數）。
- 2 次重複的差：多數格 < 2–5%（TTFT p90 在接近飽和時差到 ~20%）。

暫定最強 baseline（照 SCOREBOARD 的兩種指標分開挑，計分網格兩者都跑）：
| 工作負載 | goodput（主指標）最強 | P99 TBT 容量（副指標）最強 | 理由 |
|---|---|---|---|
| (a) | `np16 -b 2048 -ub 2048` | `np8 -b 512 -ub 512` | goodput：唯一在 0.5 仍 100% 達標；TBT：25·T_iter≈433 ms 內且排隊最少（b256 雖 TBT 更低但 0.38 時排隊已 1.3 s） |
| (b) | `np32 -b 512 -ub 512` | `np32 -b 512`（P99 TBT 348–376 ms 已在 25·T_iter 內）；另跑 `np16 -b 256` 當 TBT 餘裕較大的對照 | goodput 與 TPOT 都最好 |
| (c) | `np32 -b 512 -ub 512`（未另外篩選，沿用 (b)） | 同左 | 時間 |

## 上限參考（`data/refD_*`、`data/refP_*`，`pdref.py`；server 組態同各自的最強 baseline）

**decode 單獨**：C 個 request 在 t=0 同時送（burst），只取「C 條都已在 decode、還沒有任何一條結束」的視窗（視窗內沒有任何 prefill）。輸出拉長（(a) 960、(b) 1,536）讓視窗夠長；視窗內 context 會從 L_in 長到 L_in＋輸出。

| 組態 | L_in | C=1 | C=4 | C=8 | C=16 | C=32 |
|---|--:|---|---|---|---|---|
| np16 b2048 ub2048 | 2048 | 17.35 / 17.72 | 21.87 / 22.45 | 27.13 / 28.16 | 34.59 / 36.81 | — |
| np32 b512 ub512 | 512 | 17.14 / 17.47 | — | 25.91 / 26.99 | 30.87 / 33.12 | 51.58 / 55.48 |

（ITL p50 / p99 ms；decode 吞吐 C=16：462 tok/s（L2048）、520 tok/s（L512）；C=32：622 tok/s）

**prefill 單獨**（n_predict=1，closed loop）：
| 組態 | L_in | 並行 1：TTFT p50 | 吞吐 | 並行 2／4：吞吐 |
|---|--:|---|---|---|
| np16 b2048 ub2048 | 2048 | 1,266 ms | 1,607 tok/s | 1,619 tok/s（並行 2，TTFT 2,526 ms） |
| np32 b512 ub512 | 512 | 342 ms | 1,480 tok/s | 1,522 tok/s（並行 4，TTFT 1,342 ms） |

prefill 是算力綁：並行不會提高吞吐，只會把每個 request 的 TTFT 拉長（≈ 並行數 × 單獨 TTFT）。

## 計分網格（SCOREBOARD v1；每點 300 request、丟前後 10%（計分 240 個）；`data/grid_*`、`data/score_grid_*.json`、`final_tables.sh`）

門檻：(a) 用 `solo_np16_b2048_ub2048_*`（TTFT_solo(2048)=1,236 ms，TPOT_solo(2048)=17.39 ms，T_iter=17.33 ms）；(b)(c) 用 `solo_np32_b512_ub512_*`（TTFT_solo(512)=327 ms，TPOT_solo(512)=17.04 ms，T_iter(512)=17.02 ms；(c) 依各 request 的輸入長度在 128–2048 之間內插）。
k=7.5 ⇒ (a) TTFT ≤ 9.27 s 且 TPOT ≤ 130 ms；(b) TTFT ≤ 2.45 s 且 TPOT ≤ 128 ms。m=25 ⇒ P99 TBT ≤ 433 ms（a）／425 ms（b）；m=5 ⇒ 87／85 ms。
rep2 只在跨越點兩側的 rate 補跑（時間）；格內「rep1/rep2」。

### (a) `np16 -b 2048 -ub 2048`（goodput 最強）
| rate | n | att k7.5 | att k10 | good tok/s k7.5 | out tok/s | TTFT p50/p90/p99 ms | TPOT p50/p90 ms | ITL p50/p99 ms | P99 TBT ms | queue p50 s | integrity |
|--:|--:|---|---|---|---|---|---|---|---|---|---|
| 0.25 | 240 | 0.95 | 1.00 | 61 | 63 | 1796 / 3352 / 7826 | 82 / 119 | 51.9 / 1310 | 1310 | 0.04 | 0 |
| 0.3 | 240/240 | 0.98/0.92 | 1.00/0.99 | 75/69 | 76/76 | 2591/2564 / 4289/4404 / 8276/9897 | 92/90 / 117/126 | 52.6/53.1 / 1338/1340 | 1338/1340 | 0.05/0.06 | 0/0 |
| 0.35 | 240/240 | 0.87/0.97 | 0.99/1.00 | 77/86 | 88/88 | 2746/2681 / 6935/5445 / 11456/10283 | 101/96 / 130/120 | 50.7/50.0 / 1356/1341 | 1356/1341 | 0.30/0.22 | 0/0 |
| 0.45 | 240/240 | 0.73/0.62 | 0.87/0.82 | 82/69 | 112/112 | 5368/5653 / 13263/14546 / 20308/20626 | 108/108 / 115/114 | 34.0/33.7 / 1373/1356 | 1373/1356 | 2.69/3.09 | 0/0 |
| 0.55 | 240 | 0.28 | 0.33 | 34 | 122 | 24432 / 40529 / 50937 | 108 / 113 | 34.0 / 1383 | 1383 | 21.72 | 0 |
| 0.65 | 240 | 0.02 | 0.09 | 2 | 125 | 45012 / 87577 / 103662 | 111 / 114 | 34.4 / 1372 | 1372 | 42.98 | 0 |

- rep1: goodput_q90_k7.5 =0.337; goodput_q99_k7.5 <0.250; goodput_q90_k10 =0.426; goodput_q99_k10 =0.351; capacity_m5 <0.250; capacity_m25 <0.250
- rep2: goodput_q90_k7.5 =0.370; goodput_q99_k7.5 <0.300; goodput_q90_k10 =0.405; goodput_q99_k10 =0.355; capacity_m5 <0.300; capacity_m25 <0.300

rep2 在 0.3／0.35／0.45 補跑（0.45 是審查後追加，`plan4.txt`）。rep1 0.337、rep2 0.370 req/s；**兩次重複在 0.3／0.35／0.45 的達標率差 0.06／0.10／0.11，跨越點附近的散布大於與 np8 臂的差**（兩次重複用同一個 seed，到達時間與 prompt 完全相同 ⇒ 這個差是 run-to-run 的不決定性（排程時序、GPU 時脈），不同到達序列之間的變異只會更大）。
### (a) `np8 -b 512 -ub 512`（P99 TBT 容量最強）
| rate | n | att k7.5 | att k10 | good tok/s k7.5 | out tok/s | TTFT p50/p90/p99 ms | TPOT p50/p90 ms | ITL p50/p99 ms | P99 TBT ms | queue p50 s | integrity |
|--:|--:|---|---|---|---|---|---|---|---|---|---|
| 0.25 | 240 | 0.98 | 1.00 | 63 | 65 | 1953 / 5333 / 10598 | 60 / 73 | 36.2 / 387 | 387 | 0.04 | 0 |
| 0.3 | 240/240 | 0.95/0.94 | 0.98/0.98 | 74/73 | 77/77 | 2266/2333 / 8076/8252 / 13142/13294 | 62/63 / 71/71 | 27.0/27.0 / 390/392 | 390/392 | 0.27/0.34 | 0/0 |
| 0.38 | 240/240 | 0.40/0.40 | 0.50/0.50 | 39/38 | 96/95 | 12112/12329 / 22084/22221 / 34634/34821 | 67/67 / 68/68 | 27.0/27.0 / 409/410 | 409/410 | 10.30/10.52 | 0/0 |

- rep1: goodput_q90_k7.5 =0.308; goodput_q99_k7.5 <0.250; goodput_q90_k10 =0.313; goodput_q99_k10 =0.268; capacity_m5 <0.250; capacity_m25 =0.314
- rep2: goodput_q90_k7.5 =0.306; goodput_q99_k7.5 <0.300; goodput_q90_k10 =0.313; goodput_q99_k10 <0.300; capacity_m5 <0.300; capacity_m25 =0.313

### (a) `np8 -b 2048 -ub 512`（只跑 0.3 一點，對照）
| rate | n | att k7.5 | att k10 | good tok/s k7.5 | out tok/s | TTFT p50/p90/p99 ms | TPOT p50/p90 ms | ITL p50/p99 ms | P99 TBT ms | queue p50 s | integrity |
|--:|--:|---|---|---|---|---|---|---|---|---|---|
| 0.3 | 240 | 0.95 | 0.99 | 73 | 77 | 2804 / 7691 / 12183 | 59 / 70 | 27.0 / 1386 | 1386 | 0.45 | 0 |

- rep1: goodput_q90_k7.5 >=0.300; goodput_q99_k7.5 <0.300; goodput_q90_k10 >=0.300; goodput_q99_k10 >=0.300; capacity_m5 <0.300; capacity_m25 <0.300

- 篩選（60 request）在 (a) 嚴重高估：0.38／0.5 在篩選時 100% 達標，300 request 時 0.35 只有 87–97%。篩選只拿來排序與定 rate 範圍。
- (a) 的不達標主要來自 TPOT（rep1 0.35：TTFT 超標 7 個、TPOT 超標 27 個、兩者皆 0 個，k=7.5）：每個 2048 chunk 讓所有 decode 停 ~1.3 s。
- 0.45 起排隊發散（飽和 ≈ 122–125 output tok/s ≈ 0.48 req/s）。


### (b) `np32 -b 512 -ub 512`（goodput 最強）
| rate | n | att k7.5 | att k10 | good tok/s k7.5 | out tok/s | TTFT p50/p90/p99 ms | TPOT p50/p90 ms | ITL p50/p99 ms | P99 TBT ms | queue p50 s | integrity |
|--:|--:|---|---|---|---|---|---|---|---|---|---|
| 0.5 | 240/240 | 0.99/0.99 | 1.00/1.00 | 235/234 | 237/237 | 600/596 / 1234/1206 / 2376/2615 | 87/87 / 98/98 | 65.3/65.0 / 420/421 | 420/421 | 0.04/0.04 | 0/0 |
| 0.65 | 240/240 | 0.73/0.74 | 0.80/0.81 | 224/226 | 307/307 | 1041/1012 / 5007/4831 / 9805/9388 | 83/83 / 96/96 | 50.0/49.6 / 435/432 | 435/432 | 0.30/0.28 | 0/0 |
| 0.8 | 240 | 0.20 | 0.24 | 71 | 354 | 10578 / 18206 / 23745 | 74 / 84 | 49.0 / 481 | 481 | 10.09 | 0 |
| 0.95 | 240 | 0.05 | 0.05 | 17 | 365 | 22979 / 42840 / 54816 | 74 / 76 | 49.4 / 443 | 443 | 22.27 | 0 |

- rep1: goodput_q90_k7.5 =0.552; goodput_q99_k7.5 =0.501; goodput_q90_k10 =0.572; goodput_q99_k10 =0.504; capacity_m5 <0.500; capacity_m25 =0.552
- rep2: goodput_q90_k7.5 =0.552; goodput_q99_k7.5 <0.500; goodput_q90_k10 =0.578; goodput_q99_k10 =0.508; capacity_m5 <0.500; capacity_m25 =0.563

### (b) `np16 -b 256 -ub 256`（TBT 餘裕較大的對照）
| rate | n | att k7.5 | att k10 | good tok/s k7.5 | out tok/s | TTFT p50/p90/p99 ms | TPOT p50/p90 ms | ITL p50/p99 ms | P99 TBT ms | queue p50 s | integrity |
|--:|--:|---|---|---|---|---|---|---|---|---|---|
| 0.45 | 240 | 0.87 | 0.91 | 198 | 227 | 740 / 3230 / 5914 | 53 / 63 | 45.7 / 243 | 243 | 0.04 | 0 |
| 0.55 | 240 | 0.63 | 0.71 | 173 | 275 | 1255 / 6801 / 9377 | 47 / 64 | 30.0 / 244 | 244 | 0.60 | 0 |
| 0.65 | 240 | 0.22 | 0.26 | 68 | 309 | 10457 / 17084 / 22181 | 44 / 50 | 29.9 / 230 | 230 | 9.93 | 0 |
| 0.75 | 240 | 0.08 | 0.10 | 27 | 324 | 21568 / 38637 / 47200 | 44 / 48 | 30.1 / 242 | 242 | 20.89 | 0 |

- rep1: goodput_q90_k7.5 <0.450; goodput_q99_k7.5 <0.450; goodput_q90_k10 =0.454; goodput_q99_k10 <0.450; capacity_m5 <0.450; capacity_m25 =0.565

### (c) ShareGPT 型（自訂 log-normal）`np32 -b 512 -ub 512`——**不是有效的 baseline**
| rate | n | att k7.5 | att k10 | good tok/s k7.5 | out tok/s | TTFT p50/p90/p99 ms | TPOT p50/p90 ms | ITL p50/p99 ms | P99 TBT ms | queue p50 s | integrity |
|--:|--:|---|---|---|---|---|---|---|---|---|---|
| 1.0 | 240 | 0.05 | 0.15 | 1 | 70 | 893 / 2381 / 5776 | 225 / 350 | 152.7 / 587 | 587 | 0.15 | 0 |
| 1.5 | 240 | 0.02 | 0.10 | 0 | 89 | 1739 / 5983 / 10450 | 222 / 413 | 143.9 / 588 | 588 | 0.68 | 0 |
| 2.0 | 240 | 0.00 | 0.01 | 0 | 102 | 9936 / 15275 / 18479 | 213 / 343 | 124.4 / 529 | 529 | 9.31 | 0 |
| 2.5 | 240 | 0.00 | 0.00 | 0 | 102 | 22440 / 36564 / 41329 | 213 / 354 | 123.7 / 534 | 534 | 21.93 | 0 |

- rep1: goodput_q90_k7.5 <1.000; goodput_q99_k7.5 <1.000; goodput_q90_k10 <1.000; goodput_q99_k10 <1.000; capacity_m5 <1.000; capacity_m25 <1.000

這組在最低 rate（1.0 req/s，約 70 output tok/s）就幾乎全部不達標：server 端每 token 220–450 ms（`timings.predicted_per_token_ms`）。不符預期，未在網格內繞道，只補了兩個 100-request 的診斷點（`data/diag_c_*`，rate 1.0）：

| 組態 | ITL p50 / p99 ms | TPOT p50 / p90 ms | att k7.5 / k10 |
|---|---|---|---|
| np32 b512（non-unified KV，網格本身） | 152.7 / 587 | 225 / 350 | 0.05 / 0.15 |
| np16 b512（non-unified） | 76.6 / 504 | 122 / 224 | 0.53 / 0.75 |
| np32 b512 **`-kvu`（unified KV）** | 27.4 / 534 | 63 / 249 | 0.69 / 0.79 |

推論（未證實）：長度不一的多個 prompt 同時在一個 batch 裡、且 KV 是 non-unified（每個 slot 一條 stream）時，llama.cpp 的 ubatch 切分（各序列 token 數要相等）會把一輪切成很多個小 ubatch，每個都要讀一次完整權重；slot 越多越糟。unified KV 下 ITL 回到正常，但 (a) 那種長 context 下 unified 會讓 attention 掃全部 slot 的 KV（偏離 5）。
⇒ (c) 的最強 baseline 要重掃（至少 `-kvu` × np × b），本階段沒做完；(c) 的數字不能拿來比。

## 階段 0 追加（2026-11-25）：decode 額外開銷的來源、雙 context vs 雙行程

### A. 多序列 context 只 decode 部分序列（`dualctx … subset`，`data/dualctx_subset.txt`，2 次重複）
同一個 ctx 先把 16 條序列各 prefill 512 token，之後每步只 decode 其中一個子集（每步 `llama_synchronize`）。

| KV | n_seq_max | decode 的序列 | B | step p50（r1 / r2）ms |
|---|--:|---|--:|---|
| non-unified | 6 | {0..5} | 6 | 19.23 / 19.33 |
| non-unified | 16 | {0..5}（連續） | 6 | 19.26 / 19.39 |
| non-unified | 16 | {0,3,6,9,12,15}（6 段不連續） | 6 | **100.76 / 101.34** |
| non-unified | 16 | {1,4,7,8,13,14}（4 段） | 6 | **69.42 / 69.70** |
| non-unified | 16 | {0..11} | 12 | 24.20 / 24.22 |
| non-unified | 16 | 全部 16 | 16 | 24.85 / 24.78 |
| unified | 6 | {0..5} | 6 | 21.56 / 21.55 |
| unified | 16 | {0..5}／{0,3,..}／{1,4,7,8,13,14} | 6 | 22.46–22.80（三種無差） |
| unified | 16 | {0..11}／全部 | 12／16 | 28.49–28.53 |

觀察：non-unified KV 下，step 時間 ≈ 「序列 id 的連續段數 × 一次完整 forward（~17 ms）」（6 段 → 101 ms、4 段 → 69 ms），連續子集則沒有額外成本。unified KV 不受影響，但每步貴 10–15%。
結論：**額外開銷在 libllama 本身**（non-unified KV 的 ubatch 依連續的序列 id／stream 段切分，每段各跑一次 forward；機制是從計時推出來的，沒讀碼確認）。
這解釋了 llama-server 在 slot 部分佔用時 decode 變慢（佔用的 slot 不連續）、全滿時反而快，以及 (c) 混合長度的病態。
對下一階段：decode context 必須讓活躍序列的 id 保持連續（KV 搬入時重新編號／壓實），或改用 unified KV（多 10–15%）。這也代表 baseline 有一部分損失是組態／實作造成的，同卡 PD 的收益要扣掉這塊才公平——下一階段若 decode ctx 做了壓實，baseline 也應該有一個「壓實過的」對照（例如 slot 選擇改成最低空閒 id），否則比較會偏向 PD。

### B. 同一負載：雙 context 共用權重 vs 雙行程各持權重（不切 CU）（`matched.sh`、`pdmatched.py`，`data/mt_b_*`、`data/matched_b_summary.txt`）
負載（仿 (b)）：decode 16 條序列、context 512（每步 16 token），prefill 512-token prompt 一個接一個；decode 跑 30 s，prefill 在中間 10 s。兩種排法跑同一份 `dualctx` 程式碼路徑，都設 `GPU_MAX_HW_QUEUES=16`；prefill 單獨用另一個獨立行程量。3 次重複（交錯）。

| 排法 | decode step p50：單獨 → prefill 時 | decode p99：單獨 → prefill 時 | decode step >200 ms 的次數（每 10 s） | prefill 512 p50：單獨 → 並行 | G |
|---|---|---|---|---|---|
| 雙 context（1 份權重） | 24.70–24.78 → 56.6–57.5 ms（**×2.29–2.32**） | 25.1 → **310–313 ms** | 14 / 6 / 5 | 323.7 → 364–440 ms（×1.13–1.36） | 1.17–1.32 |
| 雙行程（2 份權重） | 24.79–24.88 → 58.0–71.2 ms（**×2.34–2.86**） | 26.4–26.7 → 62–74 ms | 0 / 0 / 0 | 323.7 → 415–431 ms（×1.28–1.33） | 1.13–1.18 |

觀察：
- 中位數：雙 context 的 decode 膨脹略小（×2.3 vs ×2.3–2.9，3 次中 1 次無法區分），prefill 膨脹兩者同量級（×1.13–1.36 vs ×1.28–1.33）；整體重疊增益 G 雙 context 略高。
- **尾巴：雙 context 每 10 s 有 5–14 個 decode step 等了一整個 prefill forward（~310 ms），雙行程一次都沒有。** 這是 2b 那個「餓死」現象的殘留：`GPU_MAX_HW_QUEUES=16` 消掉了持續性的餓死，但沒有消掉偶發的單步停頓。原因未查（同行程內兩個 context 共用 HIP runtime／device 狀態，某處把 decode 排到 prefill 之後）。
- 這個負載（prefill chunk 512、decode B=16）下 decode 的膨脹（×2.3）比先前 B=8、prefill 2048 的 ×1.35 大很多：prefill 的 kernel 比較短而頻繁，decode 每步更常撞上。並行時 decode 的代價跟 prefill 的 kernel 粒度有關，下一階段要掃。
推論：以 P99 TBT 為目標時，雙行程目前比較安全；以中位數／吞吐為目標，雙 context 略好且只要一份權重（3B 只有 3.3 GB，在 mini 上記憶體不是瓶頸）。

### C. 對下一階段設計的影響
- 單行程雙 context 方向可行（協調者確認共用權重不違背解耦）。但進入 server 迴圈前要先處理兩件事：(1) decode ctx 的序列 id 壓實（或 unified KV）；(2) 同行程偶發的 ~310 ms 單步停頓——先找出是哪個 runtime 呼叫把兩條 stream 串在一起（rocprof + hip API trace），找不到就以雙行程為後備。
- 雙行程（不切 CU）的 decode 中位數膨脹相近、尾巴乾淨，是合理的後備；KV 搬移要跨行程（IPC／共享記憶體），成本未量。

## 追加檢查（審查後，`plan4.txt`）
- (b) `np32 -b 512 -kvu`（unified KV）在 0.5 req/s：達標 0.88（k7.5），比 non-unified 的 0.99 差，P99 TBT 631 ms（non-unified 420）。⇒ unified KV 不是 (b) 的解；「部分佔用時 decode 變慢」的額外開銷仍未解釋。0.65 點略過。
- (a) np12（np 8 與 16 之間）沒跑（時間）⇒ (a) 的最強 baseline 是**下界**。
- 已做（2026-11-25）：`dualctx` 不連續序列子集 decode ⇒ 開銷在 libllama（見「階段 0 追加」A）。

## 檔案
- 原始資料：`data/*.jsonl`（每 request 一行；header 有 argv），GPU 監看 `data/*.mon`，server log `data/srv_*.log`，campaign 紀錄 `data/campaign.log`／`campaign.sum`，計分 JSON `data/score_*.json`，表 `data/table_*.md`。
- 被略過的臂留有 placeholder（`{"skipped": ...}`），計分會跳過。fa off crash 的原始資料在 `data/faoff_crash/`。
- rocprofv3 trace（~620 MB）只留在 mini `~/vpower/pd/data/rocprof_*`，本機只有分析結果 `data/rocprof_*_overlap.txt`。
- 執行過的 plan：`plan_scr_ab.txt`（篩選＋solo）、`plan2.txt`（solo／上限參考／網格／rep2／診斷）；凍結副本 `run_*.frozen.sh`。


## 機制前提 1：HIP stream priority 在 gfx1151 有沒有效（`prio.hip`，`data/prio_run1..4.txt`）

設定：背景 stream 連續丟長 kernel（每次最多 4 個排隊）——`alu`＝1,280 個 WG×256 thread 的 FMA 迴圈（單獨 35 ms，WG 壽命短、數量多，像 GEMM）；
`bw`＝grid-stride copy 1 GiB（單獨 10.2 ms，211 GB/s，WG 壽命＝整個 kernel）。探測 stream 每 1–3 ms 丟一個小 kernel（4 WG，單獨 25 µs），量 host 端「launch → hipStreamSynchronize 回來」延遲（300 次）。
`hipDeviceGetStreamPriorityRange`：least=1、greatest=−1（0＝預設）。4 次重複（run1–2 有前 5 格，run3–4 有全 8 格）。

| 背景 prio / 探測 prio | alu 背景：探測 host p50 / p99 µs（4 次範圍） | bw 背景：探測 host p50 / p99 µs |
|---|---|---|
| 探測單獨 | 144–230 / 291–394 | 145–204 / 329–416 |
| 0 / 0（同優先權） | 434–453 / 3,782–3,829 | 1,016–1,026 / 2,518–2,538 |
| 1（low）/ −1（high） | 456–487 / 3,523–3,662 | 1,012–1,024 / 2,527–2,529 |
| 0 / −1（high） | 460–515 / 3,400–3,727 | 1,009–1,028 / 2,528–2,535 |
| 1（low）/ 0 | 390–477 / 3,705（run3–4） | 1,030–1,036 / 2,534–2,550 |
| −1（high）/ 0 | 1,257–1,300 / 3,734–3,750 | 3,112–3,153 / 5,119–5,145 |
| 0 / 1（low） | 1,283–1,304 / 3,746–3,836 | 3,063–3,101 / 5,140–5,162 |
| −1 / 1（對照） | 1,231–1,323 / 3,744–3,861 | 3,057–3,200 / 5,130–5,177 |

觀察：
- 把探測 stream 調**高**（或把背景調低）：探測延遲與同優先權**無法區分**（差 < 4 次重複的範圍）。
- 把探測調**低**、或背景調**高**：探測延遲變 ~3 倍（alu 1.3 ms、bw 3.1 ms）。
- 有背景時探測 p50 ~0.43 ms（alu）／~1.0 ms（bw），遠大於單獨的 ~0.15 ms，p99 ~2.5–3.8 ms。
推論：priority **有排序作用（低優先權的會被往後排），但沒有搶佔**；預設（同優先權）時小 kernel 已經拿到「等佔用中的 WG 退場」這個下限，調高優先權不能再更好。
結論：**對「保護 decode」無效**——調高 decode 的 priority 拿不到任何好處；只能用「把 prefill 調低」來表達順序，而那也量不到收益（1/0 格與 0/0 無法區分）。

## 機制前提 2：同一份權重、兩個 llama_context、兩條執行緒（`dualctx.cpp`）

設定：Qwen2.5-3B Q8_0 只載一次；ctxP（n_ctx 2112、n_batch 2048、n_ubatch 512、FA on）在 prefill 執行緒反覆 prefill 2,048 token；
ctxD（B=8 條序列、各 512 token context、n_batch／ubatch 512、FA on、non-unified KV）在 decode 執行緒做 batch=8 的 decode step（每步 `llama_synchronize`）。
每個 context 有自己的 ggml-hip backend ⇒ 自己的 HIP stream（以可執行檔內的 `hipStreamCreateWithFlags` interposer 確認，並可指定 priority）。
G＝D_alone/D_conc＋P_alone/P_conc（時間多工的上限是 1）。

### 2a. GPU 上真的重疊嗎
| run | decode step p50 / p99 ms：單獨 → 並行 | prefill 2048 ms：單獨 → 並行 | G | 檔 |
|---|---|---|---|---|
| run1（6 s） | 20.55 / 20.78 → 27.82 / 31.76 | 1,312 → 2,259 | 1.32 | `dualctx_run1.txt` |
| run2（6 s） | 20.58 / 20.83 → 27.63 / 31.69 | 1,309 → 2,220 | 1.34 | `dualctx_run2.txt` |
| no-graph（6 s） | 20.89 / 21.07 → 27.65 / 38.58 | 1,317 → 2,178 | 1.36 | `dualctx_nograph1.txt` |
| long1（20 s，prefill n=9） | 20.70 / 21.04 → 27.89 / 31.76 | 1,317 → 2,352 | 1.30 | `dualctx_long1.txt` |
| GPU_MAX_HW_QUEUES=16 ×6（6 s） | ~20.7 → 27.8–28.6 / 31.7–31.9 | 1,31x → 2,250–2,290 | 1.31–1.33 | `dualctx_hwq16.txt` |
| 同執行緒鎖步（1 prefill＋20 decode 交替） | decode 20.6，但每 20 步有一次 1.31 s 的空檔 | 1,315 | — | 同上各檔 |

rocprofv3 kernel trace（`data/rocprof_dualctx2/`、`rocprof_st1/2`，`pdoverlap.py`；GRAPHS 關、T=4 s；profiler 會讓 decode 單獨變 22.6 ms、並行變 65–67 ms，數字只拿來看重疊）：
並行階段 4.0 s 內 decode 執行緒的 kernel 共忙 1.44–1.57 s，其中 **1.42–1.55 s（≥98%）與 prefill 執行緒的 kernel 時間區間重疊**；兩者在不同 HSA queue（Queue_Id 3／4）。

結論：**有效**——兩個 context 的 kernel 在 GPU 上真的同時執行（區間交集直接證明；G>1 只是旁證，因為 decode 執行緒本身每步有 host 端空檔）。
並行時 decode 一步 ×1.35（20.7 → 27.9 ms），prefill ×1.7–1.8（1.31 → 2.2–2.35 s）——共用頻寬下 decode 的延遲有界，代價是 prefill 變慢。

### 2b. 不穩定：decode 間歇性被餓死（不符預期，只觀察、未查明機制）
預設 HIP 設定下，並行階段的 decode step 有時變成 **330–360 ms（×16）**，約等於 prefill 一個 512-token ubatch 的時間，prefill 幾乎不受影響（×1.07–1.09）：
- 最早看到是在「decode HIGH／prefill normal」變體（2/2 次），以為是 priority 造成；之後預設 priority 也出現（`dualctx_long2.txt`、`dualctx_starve.txt`：graphs 4/4 次部分或全部餓死、no-graph 4/4 次；`dualctx_hwq16.txt` 預設 3 次中 1 次中途開始餓死）。
- 同一時段的對照：`GPU_MAX_HW_QUEUES=16`（ROCclr 環境變數）**6/6 次**都正常（27.8–28.6 ms），與預設交錯跑（ABAB）。
- 在 rocprofv3 底下 0/3 次餓死。
推測（未證實）：ROCclr 預設只開 4 條 HW queue，多條 stream 會共用；decode 的 stream 若被排到和 prefill 同一條 HW queue，就得排在 prefill 已送出的 kernel 後面。下一階段一律設 `GPU_MAX_HW_QUEUES≥8` 並在 log 裡驗證兩個 context 的 queue 不同。

### 2c. Priority 在雙 context 下
「decode HIGH／prefill LOW」與預設無法區分（G 1.33 vs 1.32；no-graph 1.35 vs 1.36）。與前提 1 一致：沒有收益。

### 2d. KV 搬移（`llama_state_seq_get_data`／`set_data`，2,048 token，3B）
| 組合 | 大小 | get | set | 正確性 | 檔 |
|---|---|---|---|---|---|
| ctxP（n_seq 1）→ ctxD（n_seq 2，non-unified） | 72.0 MiB | 7.2 ms | **失敗**：`n_stream mismatch`（set 回傳 0） | — | `dualctx_run1.err` |
| ctxP（n_seq 1）→ ctxD（n_seq 2，**unified**） | 72.0 MiB | 6.6–7.4 ms | 5.8–6.2 ms | 下一個 token 的 logits 與來源 **逐位元相同**（max diff 0），4 次 | `dualctx_kv2.txt` |
| ctxP、ctxD 都 non-unified 且 **n_seq 相同**（2 或 9） | 72.0 MiB | 6.4–7.4 ms | 6.0–6.2 ms | 逐位元相同，6 次 | `dualctx_kv2b.txt` |
| `LLAMA_STATE_SEQ_FLAGS_ON_DEVICE` 跨 context | — | — | **abort**（`GGML_ASSERT(mem_storage.find(seq_id_read))`） | — | `dualctx_kv1.err` |

- 搬一條 2,048 token 序列 ≈ **13 ms**（經 host buffer；APU 上就是同一塊 DRAM 的兩次拷貝，~11 GB/s，遠低於 200 GB/s，是 per-tensor 拷貝開銷）。相對 prefill 2,048 的 1.31 s 是 1%。
- 條件：兩個 context 的 KV stream 數要相同（non-unified 時＝n_seq_max）。unified KV 雖然可接收，但 decode 會變慢：B=8、同 n_ctx，unified 22.95／30.32 ms（p50／p99）vs non-unified 20.76／21.00 ms（`dualctx_kv2b.txt`）。
- ON_DEVICE 旗標只能在同一個 context 內用。

## 機制前提 3：兩個 llama-server 行程、HSA_CU_MASK 切 CU（`cumask.sh`，`data/cm_*`，`data/cumask_summary.txt`）

設定：D server（np 8、b/ub 512）跑 8 條同時開始的 decode（輸入 512、輸出 1,536）；12 s 後 P server（np 1、b 2048、ub 512）開始連續做 10 個 2,048-token prefill（n_predict=1，一次一個）。
D 的 token 間隔依「P 是否有 request 在處理」分兩組（只取 8 條都在 decode 的視窗）。2 次重複。

| 切法 | D 間隔（P 閒）p50 / p99 ms | D 間隔（P 忙）p50 / p99 ms | 忙/閒 | P prefill tok/s（2048） |
|---|---|---|---|---|
| 不切（兩行程都 40 CU） | 25.75–25.96 / 26.58–26.76 | 52.13–53.21 / 58.11–58.23 | ×2.0 | 1,072–1,095 |
| P 24 CU／D 16 CU | 33.00–33.67 / 34.06–34.80 | 78.95–79.04 / 84.49–85.13 | ×2.4 | 916–918 |
| P 20 CU／D 20 CU | 31.01–31.09 / 32.14–32.40 | 91.11–91.58 / 97.72–99.94 | ×2.9 | 788–789 |

（參考：prefill 單獨 1 個行程 40 CU 約 1,560 tok/s，見上限參考。）
觀察：切 CU 讓兩邊都變差——decode 在 P 閒時就慢 20–30%（少了 CU），P 忙時被拖慢更多（×2.4–2.9，比不切的 ×2.0 還糟）；prefill 吞吐也比不切低 15–28%。
推論：干擾主因是共用的記憶體頻寬，CU 不相交擋不住；切 CU 只是讓各自的算力變少。與 `README.md`（vPower）「mini 共置」一節（triad 對 GEMM +53%）一致。
結論：**雙行程 CU mask 不是好的隔離手段**；而且雙行程本身（不切）decode ×2.0，比同行程雙 context 的 ×1.35 差（兩者負載不完全相同：D server 的 context 會長到 2,048，dualctx 固定 512–768；方向可信，倍數不能直接比）。


---

## 階段 1：移植最終設計（2026-11-30～12-01）

**摘要**（Qwen2.5-3B Q8_0；SCOREBOARD v1；每臂 2 次重複，兩次的差 ≤2%；% 是 PD 相對同一指標的最強 llama-server baseline，正值＝PD 較好）
| 負載 | goodput v1 tight @90% | P99 TBT 容量 m=5 | P99 TBT 容量 m=25 |
|--|--|--|--|
| (a) 2048/256 | **−59.4% / −59.4%** | 只有 PD 可達（0.18 req/s） | −42%（對 TBT 最強的 np8） |
| (b) 512/512 | **+47.2% / +47.4%**（不壓實 id 的消融：+19.1%，只 rep1） | 只有 PD 可達（0.64，刀口） | +70% / +69%（消融 +31%） |
| (d) 80% 512＋20% 4096 / 256 | **−48.1% / −47.8%** | 只有 PD 可達（0.40） | +4% / +14%（baseline 兩次差 9%；baseline 沒篩 np8，是下界） |

- **正確性**：prefill 分段相同時，PD 與 llama-server 的 greedy 輸出逐 token 相同（16／16，兩種分段）；凍結組態因為多拆一個 16-token 尾段而有 25% 的 request 在前幾個 token 分歧，與 llama-server 自己換 ub 的差異同量級。65 個計分 run 的 integrity 全部乾淨。
- **TBT 尾巴的結論在 mini 成立**（H200：PD 在 Sarathi ≤5·T_iter 全勝；mini：三種負載都只有 PD 能做到 P99 TBT ≤5·T_iter）。
- **吞吐的結論只有方向部分成立**：prefill 重的 (a)(d) PD 輸得比 H200 大很多（H200 −17%／−6%），decode 重的 (b) 反而贏（H200 −15%）。
  主因是 mini 上「只要有 decode 在跑，prefill 就慢一半（×2.1–2.2），與 decode batch 大小幾乎無關」（量到的）；原因推論是 decode 每步都要把 3.3 GB 權重讀一次、與 prefill 共用 ~200 GB/s，而 llama-server 的時間多工把 decode token 塞在 prefill batch 裡、權重只讀一次。
  (b) 的勝利裡約 28 個百分點來自 decode context 的序列 id 壓實（消融），那是 llama-server 自己的實作損失。
- **新發現的機制**：帶 output 的 prefill 單元會讓 decode（B≥16）等它整個做完；把 output 拆到一個 16 token 的尾段（`--tail 16`）就消失。很可能就是階段 0「偶發 ~310 ms 停頓」的來源。


程式：`pdserver.cpp`（獨立 C++ 程式，連結 libllama＋llama.cpp 內附的 cpp-httplib／nlohmann），`build_pdserver.sh`。
參數凍結檔：`PD_PARAMS.md`（sha256 在 `PD_PARAMS.sha256`，在任何計分量測之前 commit，a190aa6）。
量測：`campaign_pd.sh`（= `campaign.sh`＋`@pd` 啟動 pdserver＋`pdguard.sh` 自動停機規則）、`mkplan_pd.py`、`s1tables.py`；
harness／計分沒改，只在 `pdbench.py` 加了 (d) 用的 `mix:` 負載與選用的 `--save_tokens`（預設行為不變）。SCOREBOARD v1 未動。

### 為什麼寫獨立程式、不改 llama-server
llama-server 的 `update_slots` 是「一個 context、一個迴圈、每輪把所有 slot 的 token 塞進同一個 batch」的鎖步設計（階段 0 讀碼）。
同卡 PD 需要兩個 context、兩條執行緒各自排程，等於重寫它的核心迴圈；而 harness 只用到 `/completion` 串流與幾個欄位，
獨立程式（~700 行）比在 llama-server 裡拆迴圈小且好驗證。代價是沒有 llama-server 的其他功能（chat template、取樣器鏈、prompt cache 等），本階段都用不到。

### 設計（對照 H200 最終設計）
| 項目 | H200（pyhook41） | mini（pdserver） |
|--|--|--|
| 執行體 | SGLang，prefill／decode 各自的排程與 stream，同 process | 1 個 process、1 份權重（llama_model）、2 個 llama_context、2 條執行緒（prefill／decode），各自 HIP stream；`GPU_MAX_HW_QUEUES=16` |
| decode 不等 prefill | stream priority（decode 高） | priority 在 gfx1151 無效（階段 0）⇒ **prefill 送出量控制**：每次 llama_decode 最多 `--pu` 個 prompt token、送完 synchronize（GPU 上同時只有一個 prefill 單元）；帶 output 的最後一段另拆成 16 token（`--tail 16`，見「偏離 2」） |
| 自適應 chunk＋SJF | 最近 5 s 有 ≤2048 與 >4096、等待 prefill <32,768 ⇒ 4,096 chunk＋剩餘最少者先、aging 500 ms | 長度 ×0.5、時間 ×16：最近 80 s 有 ≤1024 與 >2048、等待 <16,384 ⇒ 2,048 chunk＋SJF、aging 8 s（依據見 `PD_PARAMS.md` 第 2 節） |
| KV 交接 | 同 GPU 內 | prefill 執行緒 `llama_state_seq_get_data`（ctxP→host buffer）；decode 執行緒在兩個 step 之間 `set_data` 進 ctxD。兩個 context 都 non-unified、n_seq_max 32（n_stream 相同） |
| decode 批次 | — | ctxD 的活躍序列 id 保持連續 0..n−1：結束一條就用 `llama_memory_seq_cp`（裝置內整條 stream 複製，下一次 llama_decode 開頭執行）把最大的 id 搬進洞；有搬移的那一步延後收新序列一步（避免寫進還沒複製走的 stream） |
| 座位 | — | `--nd 32`：系統內（prefill＋交接＋decode）最多 32 個 request，相當於 `-np` |
| 第一個 token | prefill 端 | ctxP 的最後一個 prompt token 的 logits，greedy＋logit_bias 後立刻串流，再交接 |
| 取樣 | — | greedy（temperature 0）；`logit_bias` `[[tok,false]]`＝−∞（相容 badtok 禁用清單）；`ignore_eos` 把 6 個 EOG token 設 −∞（與 llama-server 相同做法） |
| 啟動檢查 | — | 自我測試：decode B=4 單獨 vs 與 prefill 並行，並行中位數 ≥ 0.6×(prefill 單元＋單獨 decode) 就拒絕服務；log 每 10 s 記 decode step p50/p99/max、>200 ms 次數、chunk 模式比例、搶先次數、搬移次數、KV get/set 時間 |
| HTTP | — | 與 llama-server 同：thread pool max(np+4, 核心數−1)＋1,024 動態、TCP_NODELAY、SSE 每個 token 一則、最後一則 `stop`/`tokens_predicted`/`timings`（`prompt_ms`＝第一次送 prefill 到第一個 token，含 SJF 讓出的時間；`cache_n`＝0） |

### 偏離與已知問題（先讀）
1. **送出量控制的參數由機制 microbench 決定，規則事先寫定（`PD_PARAMS.md` 第 1 節），但原規則沒有任何 pu 能滿足**，因此加了一個機制（`--tail 16`）並記為 v1.1（第 1b 節），仍在任何計分量測之前。
2. **新發現的機制：帶 output 的 prefill 單元會讓 decode 等它整個做完。** 見下面「機制」。`--tail 16` 把 output 移到一個 16 token 的小單元，代價是每個 prompt 多一次 16-token forward（prefill 單獨吞吐 −5～−7%）。這也是 tail 讓輸出與 llama-server 不逐位元相同的原因（見正確性）。
3. **pu=256 是規則選出的**（pu=512 在 B20 的一次重複 p99＝87.43 ms，超過 87 ms 門檻 0.4 ms）。pu=256 讓 (a) 型 prefill 並行吞吐比 512 低 ~20%（microbench）；512 的計分沒量（看過計分結果後不再改參數）。
4. **計分開始後 pdserver 改過三處，都不影響排程與計算**：SO_REUSEADDR（同一 port 上一個 server 留下 TIME_WAIT 時 bind 失敗）、bind 失敗印 errno、過濾 ggml 的 DEBUG log（"CUDA Graph id … reused" 洗版）。改動前沒有任何計分資料（那時的 PD 臂都沒啟動成功）。
5. **(d) 的長度依比例換算**（`PD_PARAMS.md` 第 2 節）：長輸入 4,096。量到 TTFT_solo(4096)＝2,556 ms＝短 prompt TTFT 門檻（7.5×330 ms＝2.48 s）的 1.03 倍；H200 是 0.98 倍。
6. **baseline 與 PD 的 GPU_MAX_HW_QUEUES 不同**：baseline 維持預設（階段 0 篩選時的設定；單一 context），PD 設 16（雙 context 需要）。
7. **KV 取出（get_data）在 decode 並行時很慢**：2,048 token 單獨 ~20 ms，decode 同時在跑時常到 ~160 ms（server log 的 `kv get` 呈雙峰）；512 token 約 3 ms／30–80 ms。這段時間 prefill 執行緒不能做下一個 prompt。原因未查（推論：逐 tensor 的同步 D2H 複製每次都排在 decode kernel 後面）。

### 機制（microbench，`pdserver --bench`，與 server 同一個程式路徑；`data/mb*`，皆 2 次重複）

**A. 帶 output 的 prefill 單元會擋住 decode（新發現）**
| 條件 | decode 並行 p99 / max ms | >200 ms 次數 | 檔 |
|--|--|--|--|
| (b) 型 B=16、ctx 512、prefill 512，pu=256 | 197 / 198 | 0（>87 ms：18／123 步，≈每個 prompt 一次，每次 ~197 ms） | `mb_b_B16_g0_r*` |
| 同上，pu=512（＝整個 prompt 一個單元） | 346 / 346（每一步都等整個 prompt，×13.7） | 24／24 | 同上 |
| 同上，prompt 最後一個 token 不要 logits（診斷） | 44 / 45 | 0 | `mbd_B16_L512_LP512_nolog_r*` |
| 同上，`HSA_ENABLE_SDMA=0` | 197–205 / 206 | 3–5 | `mbf_sdma0_*` |
| 同上，`--tail 16` | 44.8 / 44.9 | 0 | `mbt_b_B16_r*` |
| (a) 型 B=8、ctx 2048、prefill 2048，pu ≤1024 | 32–37 | 0 | `mb_a_B8_*` |
| 同上，pu=2048（整個 prompt） | 1,248（×55） | 7／7 | 同上 |
| decode B=16、ctx 512 或 2048、prefill 2048、pu=512 | 357–363 | 4（≈每個 prompt 一次） | `mbd_B16_*` |

- 停頓的次數≈prompt 數、長度≈一個 prefill 單元；把 output 拿掉就消失 ⇒ 是帶 output 的那個單元造成的。B=8 幾乎不發生、B≥16 每次都發生；與 decode context 長度、prefill 長度無關。SDMA 關掉無效。根本原因未查明（推論：兩個 context 的輸出複製或其同步在 runtime 內被串在一起）。
- 這很可能就是階段 0「偶發 ~310 ms 單步停頓」（B=16、prefill 512）的來源。

**B. 送出量（pu）的取捨（tail16）**
| 組態 | pu | prefill 單獨 tok/s | 並行 tok/s | decode 單獨 → 並行 p50 ms | 並行 p99 ms |
|--|--:|--:|--:|--|--:|
| (a) 型 B=8、ctx 2048 | 256 | 1,406 | 718 | 24.0 → 28.6 | 29.5 |
| | 512 | 1,486 | 894 | 24.0 → 31.4 | 32.0 |
| | 1024 | 1,533 | 909 | 24.0 → 31.5 | 32.5 |
| (a) 型 B=16、ctx 2048 | 256 | 1,407 | 932 | 30.5 → 47.3 | 48.6 |
| | 512 | 1,477 | 1,096 | 30.5 → 59.0 | 61.4 |
| (b) 型 B=20、ctx 512 | 128 | 1,035 | 718 | 40.2 → 50.4 | 52.3 |
| | 256 | 1,389 | 1,012 | 40.2 → 73.3 | 76.7 |
| | 512 | 1,441 | 1,071 | 40.2 → 84.5 | 85.8–87.4 |
（兩次重複的平均或範圍。gate=1 沒有好處：decode p99 不變、prefill 吞吐 −3～−9%。）

**C. 只要有 decode 在跑，prefill 就慢一半（B=1–8 幾乎與 batch 無關）**（`mbs_*`，pu=256、tail16、ctx 2048、prefill 2048）
| decode B | 1 | 2 | 4 | 8 | 16 |
|--|--:|--:|--:|--:|--:|
| decode 單獨 ms／step | 17.2 | 18.5 | 19.9 | 24.0 | 30.5 |
| prefill 並行 tok/s（單獨 ~1,420） | 656 | 686 | 701 | 718 | 932 |
| prefill 變慢 | ×2.18 | ×2.08 | ×2.02 | ×1.96 | ×1.51 |
- decode 一步不論 batch 多小都要把 3.3 GB 權重讀一遍（B=1 也要 17 ms ≈ 3.3 GB／200 GB/s），連續 decode 就佔掉大約一半的共用頻寬。
- B=16 的 ×1.51 比 B=8 小，原因未查（推論：decode 一步變長、host 端空檔的比例改變）。
- baseline（時間多工）把 decode token 塞在 prefill 的 batch 裡，權重只讀一次，decode 幾乎不額外花頻寬 ⇒ **在 mini 上，prefill 綁的負載 PD 天生吃虧**（推論，由 B=1 也 ×2.2 推出）。

### 正確性（greedy、禁用清單同 harness；`data/cor_*`，`pdcmp.py` 逐 request 比 token id）
random-token prompt 的 logits 常常接近平手，所以除了「完全相同」也報第一個分歧的位置。

| 比較 | 相同／總數 | 第一個分歧位置 | 說明 |
|--|--|--|--|
| **PD（pu512, tail 0）vs llama-server ub512**，(b) solo | **16／16** | — | prefill 分段相同 ⇒ 逐 token 相同：KV 交接、id 壓實、取樣、logit_bias 都沒有誤差 |
| **PD（pu256, tail 0）vs llama-server `-b 512 -ub 256`**，(b) solo | **16／16** | — | 同上，另一種分段 |
| PD（pu256, tail16，凍結組態）vs PD（pu256, tail 0），(b) solo | 12／16 | 1, 2, 3, 65 | 只差最後 16 token 另外送 ⇒ 分歧全部來自 prefill 分段的數值差 |
| llama-server ub512 vs ub256，(b) solo（參考：llama-server 自己的分段差） | 14／16 | 2, 3 | 同一種數值效應 |
| PD（凍結）vs llama-server ub512，(b) solo | 12／16 | 1, 2, 2, 23 | |
| PD（凍結）vs llama-server ub2048（最強 baseline），(a) solo | 6／8 | 0, 5 | |
| llama-server ub2048 vs ub256，(a) solo | 7／8 | 5 | |
| PD solo vs PD 0.8 req/s 負載，(b) | 12／16 | 1, 3, 3, 4 | decode batch 組成改變的數值差 |
| llama-server solo vs 0.8 req/s 負載，(b) | 15／16 | 2 | |
| PD solo vs PD 0.4 req/s 負載，(d)（切 chunk＋SJF 搶先都有發生） | **12／12** | — | 第 0 個 token 12／12 相同 ⇒ 被搶先、暫停在 ctxP slot 裡的 prompt 續做沒有錯 |
| PD vs llama-server `-ub 256`，(d) solo | 9／12 | 0, 0, 3 | 長 prompt 分段不同（chunk＋tail） |

- 結論：分段相同時 PD 與 llama-server 逐位元相同；凍結組態的差異只來自 prefill 分段（tail、chunk）與 decode batch 組成，和 llama-server 自己換 ub、換負載時的差異同量級。
- harness integrity（err／中途 0 長度 chunk／cache 命中／輸出不足）：stage 1 所有計分資料都是 0（見各表 integrity 欄）。`pdguard.sh` 在每個 run 之後檢查 err／0 長度 chunk 與 server log 的 >200 ms 停頓、自我測試失敗，整個 campaign 沒有觸發過。
- 自我測試：每次啟動 3 次，全部 PASS（decode B=4 單獨 ~18.3 ms，並行 ~22.2 ms，prefill 單元 ~400 ms）。

### 比較（SCOREBOARD v1，凍結未改；同機、同一天、auto 時脈；每點 300 request、計分 240；rep1 全部跑完才跑 rep2，兩臂交錯）
門檻（今天重量的最強 baseline solo，`s1solo_*`）：(a) TTFT_solo(2048)＝1,250 ms、TPOT_solo＝17.34 ms ⇒ k7.5：TTFT ≤ 9.38 s、TPOT ≤ 130 ms；m=5／25 ⇒ P99 TBT ≤ 87／433 ms。
(b) TTFT_solo(512)＝329 ms、TPOT_solo 17.05 ms ⇒ TTFT ≤ 2.47 s；m=5／25 ⇒ 85／426 ms。(d) 另加 TTFT_solo(4096)＝2,556 ms（依輸入長度內插），T_iter 取 L=512。
完整的每個 rate 的表在 `data/s1table_{a,b,d}.md`（由 `s1tables.py` 產生，含 TTFT／TPOT／ITL 分布與 integrity 欄）。

**主表（每格 rep1 / rep2；% 是 PD 相對同一指標的最強 baseline，正值＝PD 較好）**
| 負載 | 指標 | 最強 baseline | 值 | PD | PD 相對 baseline |
|--|--|--|--|--|--|
| (a) 2048/256 | goodput v1 tight @90%（req/s） | `np16 -b 2048 -ub 2048` | 0.348 / 0.354 | 0.141 / 0.144 | **−59.4% / −59.4%** |
| | goodput v1 tight @99% | 同上 | <0.25 / <0.25 | <0.10 / <0.10 | 兩者皆不可達 |
| | P99 TBT 容量 m=5（≤87 ms） | 所有 baseline | 不可達（<0.25） | 0.179 / 0.180 | 只有 PD 可達 |
| | P99 TBT 容量 m=25（≤433 ms） | `np8 -b 512 -ub 512` | 0.311 / 0.313 | 0.179 / 0.180 | −42.4% / −42.5% |
| (b) 512/512 | goodput v1 tight @90% | `np32 -b 512 -ub 512` | 0.553 / 0.553 | 0.814 / 0.816 | **+47.2% / +47.4%** |
| | goodput v1 tight @99% | 同上 | <0.50 / <0.50 | <0.50 / <0.50 | 兩者皆不可達 |
| | P99 TBT 容量 m=5（≤85 ms） | 同上 | 不可達（<0.50） | 0.643 / 0.643 | 只有 PD 可達（刀口，見下） |
| | P99 TBT 容量 m=25（≤426 ms） | 同上 | 0.549 / 0.555 | 0.931 / 0.940 | **+69.7% / +69.4%** |
| (d) 80% 512＋20% 4096 / 256 | goodput v1 tight @90% | `np16 -b 2048 -ub 2048` | 0.390 / 0.388 | 0.202 / 0.202 | **−48.1% / −47.8%** |
| | goodput v1 tight @99% | 同上 | <0.30 / <0.30 | <0.20 / <0.15 | 兩者皆不可達 |
| | P99 TBT 容量 m=5（≤85 ms） | 同上 | 不可達（<0.30） | 0.401 / 0.402 | 只有 PD 可達 |
| | P99 TBT 容量 m=25 | 同上 | 0.385 / 0.352 | 0.401 / 0.402 | +4.2% / +14.0% |

- goodput 換成 good output tok/s（× 輸出長度，近似）：(a) baseline ~90、PD ~36；(b) baseline ~283、PD ~417；(d) baseline ~100、PD ~52。各 rate 實測的 good tok/s 在下表與 `data/s1table_*.md`。
- 兩次重複的差：goodput 都 ≤ 0.006 req/s（≤2%），所有正負號兩次一致；(d) baseline 的 m=25 容量 0.385 對 0.352（差 9%），所以 (d) m=25 的 +4%／+14% 記「無法區分到小幅領先」。
- **容量的哪個條件綁住**：PD 的 P99 TBT 在所有 rate 都只有 27–96 ms，所以 PD 在 (a)(d) 的 m=5／m=25 容量其實是被「排隊中位數 < 2 s」綁住，不是 TBT。這個排隊用 server 回報的 `prompt_ms` 扣除，兩種 server 的定義不同：llama-server 的 `prompt_ms` 含 prompt 在 slot 內等其他 chunk 的時間（階段 0 的 (a) 0.35 req/s 約 2.4 s，solo 1.24 s），PD 的 FIFO 等待（尚未開始 prefill）算進排隊。所以「(a) m=25 對 np8 −42%」的幅度受這個定義影響；「m=5 只有 PD 可達」不受影響（baseline 是被 TBT 擋住）。計分照凍結規則，不改。
- (d) baseline 的篩選沒有 np8 臂（(a) 的 TBT 最強是 np8），所以 (d) 的 m=25 baseline 值是下界。
- (b) 的 m=5：PD 在 0.65 req/s 的 P99 TBT＝86.9 ms，門檻 5·T_iter(512)＝85 ms ⇒ 交叉點落在 0.5（49 ms）與 0.65 之間，是刀口值（凍結參數時用的 87 ms 是 (a) 的門檻）。
- integrity：65 個計分 run 全部 0／0／0／0（err／中途 0 長度 chunk／cache 命中／輸出不足）；`pdguard.sh` 0 次觸發；PD server 8 次啟動共 24 次自我測試全部 PASS；server log 裡 decode step >200 ms 0 次。

**消融：decode context 不壓實序列 id（`--no-compact`，(b)，只跑 rep1 的 0.65／0.8）**
| | goodput v1 @90% | m=25 容量 | 0.65：att／ITL p50／P99 TBT | 0.8：att |
|--|--|--|--|--|
| baseline `np32 -b 512` | 0.553 | 0.549 | 0.74 ／ 49 ms ／ 434 ms | 0.22 |
| PD 不壓實 | 0.659（+19.1%） | 0.721（+31.3%） | 0.93 ／ 59 ms ／ 128 ms | 0.38 |
| PD（凍結，壓實） | 0.814（+47.2%） | 0.931（+69.7%） | 0.97 ／ 31 ms ／ 87 ms | 0.95 |
- ⇒ (b) 的 +47% 裡，大約 19 個百分點來自「prefill 與 decode 分開、同時跑」，其餘來自 decode context 的 id 壓實（只 1 次重複；壓實拿掉後 0.8 的達標率從 0.95 掉到 0.38）。
- 這也表示 baseline 有一部分損失是 llama-server 的實作（序列 id 不連續時 decode 一步按段數倍增，階段 0 追加 A），不是時間多工本身。依階段 0 的建議，公平的比較應該再加一個「壓實過的 llama-server」對照；本階段沒做（要改 llama-server 的 slot 管理），見未解問題。

**消融：關掉自適應切 chunk＋SJF（`--no-adaptive`，(d)，只跑 rep1 的 0.2／0.3；看過主結果後追加，事後分析）**
| rate | 臂 | 整體 att k7.5 | 短 512：att／TTFT p50／p90 s | 長 4096：att／TTFT p50／p90 s |
|--|--|--:|--|--|
| 0.2 | PD 不切 chunk（FIFO） | 0.854 | 0.82 ／ 0.96 ／ 5.43 | 1.00 ／ 4.93 ／ 10.93 |
| 0.2 | PD（凍結：chunk 2048＋SJF） | 0.904 | 0.88 ／ 0.97 ／ 2.87 | 1.00 ／ 5.77 ／ 13.57 |
| 0.3 | PD 不切 chunk | 0.700 | 0.64 ／ 1.18 ／ 9.20 | 1.00 ／ 6.42 ／ 12.77 |
| 0.3 | PD（凍結） | 0.733 | 0.68 ／ 1.22 ／ 6.01 | 1.00 ／ 8.47 ／ 15.75 |
- 切 chunk＋SJF 在 mini 上照預期把短 prompt 的 TTFT 尾巴壓下來（0.2 req/s：p90 5.4 → 2.9 s），代價是長 prompt 的 TTFT 變長；但短 prompt 的 p90 仍在門檻附近，整體只多 3–5 個百分點。不切 chunk 時 0.2 req/s 已 <90%（goodput <0.20）。
- 這個臂在 0.2／0.3 的 chunk 模式判定 0／607（確認關掉）。integrity 0、guard 0。

**同 rate 下的分布（每格一次重複；兩次重複都列）**
| 負載 | rate | 臂 | rep | att k7.5 | good tok/s | out tok/s | TTFT p50/p90/p99 ms | TPOT p50/p90 ms | ITL p50/p99 ms | P99 TBT ms |
|--|--:|--|--|--:|--:|--:|--|--|--|--:|
| (a) | 0.25 | np16_b2048_ub2048 | rep1 | 0.95 | 61 | 63 | 1890/3362/7826 | 82/119 | 52.0/1308 | 1308 |
| (a) | 0.25 | np16_b2048_ub2048 | rep2 | 0.95 | 61 | 63 | 1936/3360/7777 | 81/116 | 51.8/1301 | 1301 |
| (a) | 0.25 | np8_b512_ub512 | rep1 | 0.98 | 63 | 65 | 1961/5363/10677 | 60/73 | 36.2/387 | 387 |
| (a) | 0.25 | np8_b512_ub512 | rep2 | 0.99 | 64 | 64 | 1875/4787/9349 | 51/66 | 26.7/380 | 380 |
| (a) | 0.25 | pd | rep1 | 0.20 | 13 | 64 | 23800/39202/56834 | 23/23 | 22.4/31 | 31 |
| (a) | 0.25 | pd | rep2 | 0.22 | 14 | 64 | 22124/38401/55925 | 23/23 | 22.4/31 | 31 |
| (b) | 0.5 | np32_b512_ub512 | rep1 | 0.99 | 234 | 237 | 596/1254/2676 | 87/98 | 65.1/422 | 422 |
| (b) | 0.5 | np32_b512_ub512 | rep2 | 0.99 | 234 | 237 | 602/1183/2581 | 87/98 | 65.0/420 | 420 |
| (b) | 0.5 | pd | rep1 | 0.97 | 248 | 254 | 808/1589/2934 | 27/31 | 25.7/49 | 49 |
| (b) | 0.5 | pd | rep2 | 0.97 | 248 | 254 | 811/1588/2919 | 27/32 | 25.8/49 | 49 |
| (b) | 0.65 | np32_b512_ub512 | rep1 | 0.74 | 227 | 307 | 1027/4790/9336 | 83/96 | 49.3/434 | 434 |
| (b) | 0.65 | np32_b512_ub512 | rep2 | 0.74 | 227 | 307 | 998/4836/9383 | 83/96 | 49.5/435 | 435 |
| (b) | 0.65 | pd | rep1 | 0.97 | 311 | 319 | 709/1394/3337 | 34/53 | 31.0/87 | 87 |
| (b) | 0.65 | pd | rep2 | 0.97 | 311 | 319 | 711/1359/3323 | 34/53 | 31.1/87 | 87 |
| (b) | 0.8 | np32_b512_ub512 | rep1 | 0.22 | 77 | 355 | 10915/18731/23118 | 74/88 | 49.0/481 | 481 |
| (b) | 0.8 | np32_b512_ub512 | rep2 | 0.22 | 77 | 355 | 10874/18377/22739 | 74/88 | 49.0/444 | 444 |
| (b) | 0.8 | pd | rep1 | 0.95 | 361 | 381 | 721/1879/3122 | 55/61 | 46.1/95 | 95 |
| (b) | 0.8 | pd | rep2 | 0.95 | 362 | 381 | 727/1860/3106 | 55/61 | 45.8/95 | 95 |
| (d) | 0.3 | np16_b2048_ub2048 | rep1 | 0.94 | 72 | 76 | 426/3156/6641 | 67/93 | 52.7/406 | 406 |
| (d) | 0.3 | np16_b2048_ub2048 | rep2 | 0.96 | 73 | 76 | 419/3153/6521 | 52/88 | 40.0/401 | 401 |
| (d) | 0.3 | pd | rep1 | 0.73 | 57 | 78 | 1753/9570/17185 | 21/24 | 20.7/30 | 30 |
| (d) | 0.3 | pd | rep2 | 0.73 | 57 | 78 | 1731/9485/17162 | 21/24 | 20.6/30 | 30 |
| (d) | 0.4 | np16_b2048_ub2048 | rep1 | 0.90 | 93 | 103 | 450/4045/6688 | 60/86 | 36.8/428 | 428 |
| (d) | 0.4 | np16_b2048_ub2048 | rep2 | 0.89 | 92 | 103 | 453/4077/6591 | 63/89 | 43.6/447 | 447 |
| (d) | 0.4 | pd | rep1 | 0.57 | 59 | 103 | 3555/13939/18358 | 24/26 | 22.8/33 | 33 |
| (d) | 0.4 | pd | rep2 | 0.57 | 59 | 103 | 3455/13891/18314 | 24/26 | 22.9/33 | 33 |

- PD 的 TPOT／TBT 全面大幅較好（(b) 0.65：TPOT p50 34 對 83 ms、P99 TBT 87 對 434 ms），TTFT 在 prefill 重的負載大幅較差（(a) 0.25：22–24 s 對 1.9 s）。
- (d) 依輸入長度拆開（rep1，`k7.5` 達標率）：baseline 短 prompt 0.92／0.87／0.85（0.3／0.4／0.5 req/s）、長 prompt 都 1.00；PD 短 prompt 0.88（0.2）／0.68（0.3）／0.49（0.4）、長 prompt 1.00／1.00／0.95。**PD 輸在短 prompt 的 TTFT**（PD 短 prompt TTFT p50 0.97–2.5 s，門檻 2.48 s）。
  推論：切 chunk＋SJF 讓短 prompt 最多等一個 chunk，但 decode 並行時一個 2,048 chunk 要 ~3 s（×2.2），已超過短 prompt 的門檻；換算 chunk 時用的是 solo 時間（1.3 s），沒有算進並行的變慢。
- 過載吞吐（各臂最大 output tok/s）：(a) baseline 122–123、PD 69（−44%）；(b) baseline 366、PD 448（+22%）；(d) baseline 174、PD 145（−17%）。

### 和 H200 結論的對照
| H200 結論（REPORT 第 0、1 節） | mini 結果 | 成立？ | 原因（量到的／推論） |
|--|--|--|--|
| 不加 spec 時 v1 goodput：(a) PD −16.8%、(b) −14.6%、(d) −5.5%（colocate 贏） | (a) −59%、(b) **+47%**、(d) −48% | (a)(d) 方向成立、幅度大很多；(b) **不成立（翻盤）** | (a)(d)：機制 C（decode 一步不論 batch 多小都讀一次權重，共用頻寬下 prefill ×2.1–2.2），再加上 KV get 在並行時 ~160 ms／prompt、pu=256、tail 的成本。(b)：baseline（llama-server）有 H200 的 SGLang mixed-chunk 沒有的損失——序列 id 不連續時 decode 一步按段數倍增、每個 512 chunk 讓所有 decode 停 ~400 ms；消融顯示 PD 不壓實也 +19%，壓實再加 ~28 個百分點。(b) prefill 只佔 GPU 小部分，PD 的頻寬稅小（推論）。 |
| TBT 尾巴類（Sarathi P99 ≤5·T_iter）PD 四種負載全勝 | m=5：三種負載只有 PD 可達（0.18／0.64／0.40）；m=25：(b) +70%、(d) +4～14%，(a) 輸給 TBT 最強的 np8（−42%） | **成立** | 送出量控制（pu 256＋tail 16）把 decode 一步的上限壓在 ~31–95 ms（P99 TBT），baseline 的 TBT 尾巴＝一整個 `-b` chunk（400–1,300 ms）。 |
| (d) @99% PD 贏（門檻效應） | (d) @99% 兩者都不可達 | 判不出 | mini 上兩臂在最低 rate 都沒到 99%。 |
| 切 chunk＋短 prompt 優先在 (d) 救回短 prompt（實驗 B：v1 +43%） | 消融（`--no-adaptive`，rep1）：短 prompt 達標率 0.82→0.88（0.2 req/s）、0.64→0.68（0.3）；整體 +5／+3 個百分點；goodput <0.20 → 0.202 | **方向成立、幅度小很多** | 一個 chunk 在並行下要 ~3 s，已超過短 prompt 的 TTFT 門檻（2.48 s），SJF 最多只能把短 prompt 的等待壓到一個 chunk；H200 的 4,096 chunk 並行時約 73 ms ×1.65–2.0 ≈ 120–150 ms，仍在門檻（150 ms）內（推論）。 |
| 容量與能量幾乎相同，差別只在延遲怎麼分配 | 過載吞吐 (a) −44%、(b) +22%、(d) −17% | **不成立** | mini 上兩種排法能做的總量不同：PD 讓 decode 另外讀權重（prefill 綁時吃虧）；(b) 則是 baseline 自己的 decode 低效（id 不連續、chunk 停頓）被 PD 拿掉。 |
| 拉長 prefill 的是 decode 搶走的 SM 與頻寬（不是功耗） | 機制 C：B=1 的 decode 就讓 prefill ×2.18 | **成立，且更強** | APU 共用 LPDDR5X ~200 GB/s；decode 每步讀 3.3 GB。 |
| decode 用 stream priority 保護 | priority 在 gfx1151 無效（階段 0）；改用送出量控制 | 換手段後成立 | 但發現新機制：帶 output 的 prefill 單元會擋住 B≥16 的 decode 一整個單元（機制 A），要 tail 拆開才乾淨。 |

### 未解問題
1. **機制 A 的根本原因**：帶 output 的 prefill 單元為什麼讓 decode（B≥16）等它整個做完？SDMA 關掉無效；需要 rocprofv3 的 HIP API＋kernel trace 對照（階段 0 的經驗是 profiler 下這類現象會消失）。
2. **KV get 在並行時慢 ~8 倍**（2,048 token：20 ms → 160 ms）：逐 tensor 同步複製被 decode kernel 插隊（推論）。可以試：改在 decode 執行緒的空檔做、或一次性的大 buffer 複製；ON_DEVICE 旗標跨 context 不能用。
3. **沒有「壓實過的 llama-server」對照**：(b) 的 +47% 裡約 28 個百分點來自 id 壓實，這部分 llama-server 改 slot 管理也拿得到。要公平分離，需改 llama-server（另建 build 目錄）。
4. **pu＝256 是事先規則選的**，(a) 型 prefill 並行吞吐比 512 低 ~20%（microbench）。(a)(d) 的差距大部分來自機制 C，pu 512 不會翻盤（推論），但沒量。
5. **(d) 的 chunk 換算**用 solo 時間，沒算並行的 ×2.2；消融顯示 chunk 2048＋SJF 只多 3–5 個百分點。若照「並行下 chunk 時間 ≈ H200 的比例」重新換算（chunk ~1,024 或更小），短 prompt 可能再救回一部分——這是看過結果後的想法，要另開參數版本與對照才能量。
6. **decode 抽頻寬這件事的設計層解法**沒做：例如 prefill 有積壓時暫停或合併 decode step（等於部分回到時間多工），已超出「移植最終設計」的範圍。
7. **serving 時 prefill 比 microbench 慢 ~14%**：(a) 的 PD 在 prefill 忙 ~100% 時只有 ~563 tok/s，microbench（B=1–2、同 pu／tail）是 656–686 tok/s。KV get 不計入 busy，差距的來源未查（候選：HTTP／取樣執行緒的 CPU 競爭、decode 的 set_data／搬移、時脈）。
8. 只有 Qwen2.5-3B；7B／Llama-1B、(c) 都沒做。

### 檔案（階段 1）
- 消融 plan：`plan_p4.txt`（`pd_noadapt`）。
- 程式：`pdserver.cpp`、`build_pdserver.sh`、`mb.sh`／`mbsweep.sh`／`mbdiag.sh`／`mbfix.sh`／`mbtail.sh`／`mbsmallb.sh`（microbench）、`campaign_pd.sh`、`pdlib_pd.sh`、`pdguard.sh`、`chain.sh`、`mkplan_pd.py`、`s1tables.py`、`pdcmp.py`；`pdbench.py` 加了 `mix:` 與 `--save_tokens`。
- 參數：`PD_PARAMS.md`（＋`.sha256`）。plan：`plan_cor*.txt`、`plan_smoke_d.txt`、`plan_scr_d.txt`、`plan_p2r1.txt`、`plan_p2d.txt`、`plan_p3r2.txt`、`plan_p3d.txt`。
- 資料：`data/mb*`（microbench）、`data/cor_*`（正確性，含 token id）、`data/s1scr_*`（(d) baseline 篩選）、`data/s1solo_*`、`data/s1grid_*`（計分）、`data/srv_srv_s1*`／`srv_srv_cor*`（server log，PD 的每 10 s stats）、`data/s1score_*.json`、`data/s1table_*.md`。

## 階段 2：移植到 V100（art）（2026-12-01）

**問題**：階段 1 推論「decode 並行時 prefill 慢約一半（×2.18）是因為 APU 共用 DRAM 頻寬被 decode 每步重讀權重搶走」。V100 是獨立 GPU（HBM2 ~900 GB/s），若推論對，慢化應明顯變小，PD 在 (a)(d) 的劣勢也應縮小。
做法：把階段 1 的 pdserver、harness、計分規則原封搬到 V100，在本平台重新搜最強 llama-server、重新導出 PD 參數（`PD_PARAMS_s2.md`，規則在任何 V100 資料之前寫定），先量機制，再計分。

**摘要**
（Qwen2.5-3B Q8_0；SCOREBOARD v1；每臂 2 次重複，兩次 goodput 差 ≤3%；% 是 PD 相對同一指標的最強 llama-server baseline，正值＝PD 較好；括號內是 APU 階段 1）
| 負載 | goodput v1 tight @90% | good output tok/s（goodput×輸出長度）baseline → PD | P99 TBT 容量 m=5（≤5·T_iter≈35 ms） | m=25（≈175 ms） |
|--|--|--|--|--|
| (a) 2048/256 | **−24.4% / −22.5%**（APU −59%） | 271 → 205／268 → 208 | 只有 PD 可達（0.42／0.43 req/s）（APU 同）；刀口：PD 在 0.4 req/s 的 P99 TBT 33.7／34 ms 對門檻 35.3 ms | PD 1.38／1.39 對 TBT 最強的 np16-b1024 1.01／1.02：**+37% / +36%**（APU −42%） |
| (b) 512/512 | **+50.5% / +50.9%**（APU +47%）；PD 的交叉點在 1.4（0.99）與 1.6（0.84）之間 ⇒ 對 baseline 內插值的範圍 +39～+59%；不壓實 id 的消融：<1.2（1.2 時達標 0.87 對 PD 1.00、baseline 0.65；loose k10 +17% 對 PD +48%） | 517 → 778／515 → 778 | 網格內兩者都沒達到（PD 在最低的 0.8 req/s 是 46 ms > 34.8 ms；APU：只有 PD 可達） | **+37.5% / +37.5%**（APU +70%） |
| (d) 80%×512＋20%×4096 / 256 | **−5.0% / −5.4%**（對凍結選的 np32-b2048）～ **−10.3% / −7.8%**（對網格裡實際最強的 np16-b1024）（APU −48%）；刀口：PD 在 1.0–1.6 req/s 的達標率都在 0.80–0.89，交叉點只差 2–3 個 request，兩次重複用同一個 seed | 261 → 248／262 → 248 | 只有 PD 可達（0.66／0.65）（APU 同） | PD ≥2.0（最高 rate 仍達標）對 0.90 / 對 np16-b1024 1.14／1.02：≥+75%（APU +4～14%） |

- **核心問題的答案：量到的事實是三件，歸因沒有被證實。** (1) decode 並行時 prefill 的慢化從 APU 的 ×2.18（B=1）降到 V100 的 ×1.43（B=1）／×1.28–1.52（B=1–32）；(2) 但 decode 端的慢化從 APU 的 ×1.17–1.20（B≤8）升到 ×2.2–2.9；(3) 兩邊加總的重疊收益 G 在 V100 反而較低（1.08–1.20 對 APU 同組態 1.31–1.35）。
  ⇒ 干擾沒有變小，只是從 prefill 轉到 decode。這無法區分「頻寬壓力解除」與「兩種 runtime 對一張被搶的 GPU 切法不同」，所以「APU 的 ×2.18 是共用頻寬造成的」**仍是推論**（V100 上 B=1 decode 只用 ~54% HBM 頻寬、APU ~97%，方向一致，但不足以證明）。
  計分上 PD 在 prefill 重的負載劣勢確實縮小：(a) −59% → −23%、(d) −48% → −5%～−10%，接近 H200 的 −17%／−6%。(a) 剩下的劣勢，推論主要來自送出量控制本身（pu=256 的 prefill 只有整個 prompt 一次送的 56–60%，APU 92%）與 KV 取出（每個 2,048 prompt ~55 ms）——這是從 microbench 推的分解，沒有做 serving 消融。
- **機制 A（帶 output 的 prefill 單元擋住 decode）在 CUDA 上不存在**；KV 取出在並行時也不會變慢（APU ×8），但絕對值慢（1.3 GB/s）。
- **TBT 尾巴的結論仍成立**：(a)(d) 只有 PD 做得到 P99 TBT ≤5·T_iter；(b) 在 V100 上兩者都做不到（PD 的 decode 在 prefill 並行時本身就 ×2.6，P99 TBT 46–67 ms > 35 ms）。m=25 三種負載 PD 都贏。
- **(b) 的勝利照舊大部分來自 llama-server 的實作損失**：不壓實 id 的 PD 只剩 loose +17%／m=25 +17%（壓實版 +48%／+38%）。另外 baseline 的 32 個 slot 在穩態下會被填滿（TPOT ~46 ms × 512 token），np48 的敏感度檢查更差（−18%），所以 np32-b1024 確實是最強可用的 baseline。
- 正確性：分段相同時 PD 與 llama-server 逐 token 相同（16／16，兩種分段）；所有計分 run integrity 全 0、guard 0 次、自我測試全 PASS。

### 平台差異
| 項目 | mini（階段 0／1） | art（階段 2） |
|--|--|--|
| GPU | Radeon 8060S（gfx1151，40 CU），與 CPU 共用 LPDDR5X ~200 GB/s | Tesla V100-PCIE-32GB（sm70，80 SM），HBM2 ~900 GB/s，獨立 |
| 時脈 | `vp-gpuclk reset`（auto，600–2900 MHz） | 沒有 root、不鎖頻；application clock 1230 MHz（max 1380），每個 job 開頭／結尾記錄 SM／mem 時脈、功耗、溫度、throttle reasons（`data/s2/jobs.log`，全部 0x0）、每個 run 200 ms 監看（`*.mon`） |
| 軟體 | llama.cpp `5157172`，HIP（ROCm 7.11），GGML_HIP_GRAPHS=ON | 同一個 commit（從 mini `git archive`），CUDA 12.9，`-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 -DGGML_CUDA_GRAPHS=ON`，Release，`GGML_CUDA_NCCL=OFF`，`LLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF`（見偏離 1） |
| 模型 | Qwen2.5-3B-Instruct Q8_0（sha256 `6dcc2269…`） | 同一個檔案（從 mini 串流複製，sha256 兩端相同） |
| 執行 | 直接在 mini 上 | 全部走 Slurm（`-p gpu -w art1 --gres=gpu:1 -c 16`），同一張 GPU（UUID `GPU-0c44f222…`，PCI 3B:00.0）跑完所有 job |
| T_iter（decode 一步，solo） | 17.3 ms | 7.06 ms |
| TTFT_solo(2048)／(512) | 1,250／329 ms | 241／77 ms |

### 移植改動
- **pdserver.cpp 本身沒有改任何排程或計算路徑**。只在 `--bench` 模式加了兩項量測（階段 1 的 server 行為完全不變）：(1) 平台無關的停頓指標：門檻 `PD_BENCH_THR`（預設 87 ms＝mini 的 5·T_iter；V100 設 35.3）、decode 期間完成的 prompt 數、「decode step > 0.5×單獨 prefill 單元時間」的次數；(2) `PD_BENCH_KV=1`：KV 取出（`llama_state_seq_get_data`）在 decode 不跑／在跑時的時間，以及 `set_data` 的時間。
- **HIP 專屬設定的 CUDA 對應**：`GPU_MAX_HW_QUEUES=16` 是 ROCclr 的設定，CUDA 沒有對應物也不需要：ggml-cuda 的每個 backend 實例（＝每個 llama_context）用自己的 `cudaStreamCreateWithFlags(..., cudaStreamNonBlocking)` stream（`ggml-cuda/common.cuh`），CUDA graph capture 用 `cudaStreamCaptureModeRelaxed`（另一條執行緒的 API 呼叫不會讓 capture 失敗）。`CUDA_DEVICE_MAX_CONNECTIONS` 維持預設（8）。
  **自我測試確認兩個 context 真的並行**：每次啟動 3 次全部 PASS（decode B=4 單獨 10.4 ms、prefill 單元（256 token）進行中 25.1–25.4 ms、單元本身 74–75 ms；序列化的話會是 ~85 ms）。
- harness：`pdlib_art.sh`／`campaign_art.sh`（= `pdlib.sh`＋`pdlib_pd.sh`／`campaign_pd.sh` 的 art 版）：不調時脈、GPU 監看改 `nvidia-smi -lms 200`、PORT 用空閒的高位埠（art1 同時是登入節點）、guard 觸發時**停 server 並結束 job**（不在 batch job 裡無限等 PAUSE）。`job.sh`：每個 Slurm job 開頭記 job id／GPU UUID／時脈／throttle，有 HW slowdown／thermal／power brake 位元就不量。`pdbench.py`、`pdscore.py`、`pdguard.sh`、`pdcmp.py`、SCOREBOARD v1 都沒改。`mkplan_s2.py`／`s2tables.py`／`s2scr.py`／`s2mbsum.py`／`mkcor_s2.py`／`mkgrid_s2.sh` 是 s2 前綴的對應版本。

### 偏離與已知問題（先讀）
1. **建置時意外從網路下載了 llama.cpp 的 Web UI 靜態檔（~15 MB）**：第二次建置（job 15384）時 `-DLLAMA_BUILD_UI=OFF` 不夠，`LLAMA_USE_PREBUILT_UI` 預設 ON，CMake 從 Hugging Face 抓了 `dist.tar.gz`。發現後整個 build 目錄刪掉，改用 `-DLLAMA_USE_PREBUILT_UI=OFF` 重建（job 15385，log 確認「no assets available - building without an embedded UI」）；最後使用的 binary 不含這些檔案。除了經使用者同意的 `pip install --user cmake`（裝在 `~/vpower/pyuser`，`PYTHONUSERBASE`，沒有動到共用的 `~/.local`）外沒有其他下載。另外建置時 ggml 的 ccache 寫進了共用的 `~/.cache/ccache`（52 MB，目錄是 03:00 由本次建置建立，865 個檔全部 03:00–03:06），pip 在 `~/.cache/pip` 留了 2 個快取檔；收尾時都已刪除（只刪今天這段時間由本工作產生的檔案）。
2. **送出量控制的規則在 V100 上沒有任何 pu 滿足**（照規則取 p99 最大值最低者）；budget 的第一次 sweep 沒有 budget 0 對照、差異 0.02 ms，在任何計分之前修訂成有對照的 3 次重複 sweep（`PD_PARAMS_s2.md` 第 1 節有完整紀錄）。最後凍結值與 APU 相同。
3. **篩選（60 request）在穩態下會誤判**：(b) baseline 在篩選時 1.3 req/s 全部達標，300 request 的網格在 1.2 就只有 0.65（32 個 slot 被填滿）；(d) 的 np16-b1024 在網格裡比凍結選的 np32-b2048 高 3–6%。照凍結規則不換 baseline，主表另列對 np16-b1024 的數字；(b) 另做 np48 敏感度檢查（更差）。
4. **網格往下／往上延伸**（全部只加 rate）：rep1 跑到一半（09:25）發現 (b) baseline 在最低 rate 就不達標，於是 (b) baseline 加 0.8／1.0、(d) 兩個 baseline 臂加 0.6／0.8（附加在 rep1 與 rep2 的最後）；rep1 結束後又為 (b) PD 的 m=5 加 0.8／1.0、為 (d) PD 的 m=25 加 1.8／2.0（rep2 附在最後；rep1 的這四點在 rep2 之後的 job 15410 才跑）；最後為了縮小 (b) PD 交叉點的範圍補了 1.4 req/s（job 15411，rep1 再 rep2）。15410／15411 的 rep1 點違反「rep1 全跑完再跑 rep2」的順序。沒改任何規則或參數；(b) PD 的 goodput 因 1.4 這一點從 1.446（+43%）修正為 1.519（+51%）。
5. **沒有鎖頻**（沒有 root）：閒置時 application clock 1230 MHz，負載下 boost 到 1380 MHz（計分 run 的 200 ms 監看 155,617 筆中 91% 是 1380 MHz）、mem 877 MHz；每個 job 開頭與結尾的 throttle reasons 都是 0x0。但監看資料裡 **3.3% 的取樣有 SW power cap（0x4，250 W）**，全部出現在 baseline：(a) np16-b2048 18%、np16-b1024 15%、(d) np32-b2048 5%、np16-b1024 3%、(b) 0.1%，PD 臂 0%（大 ubatch 的 GEMM 撞功耗上限，PD 的 256-token 單元不會）。沒有 HW slowdown／thermal／power brake。這對 (a) baseline 略微不利（時脈在撞上限時降到 1230–1350 MHz），影響的幅度沒有量。所有量測都在同一張 GPU（PCI 3B:00.0）。
6. pdguard 的 >200 ms 規則在 V100 上幾乎不會觸發；PD server log（18 次啟動，含 smoke／正確性／計分）的 decode step 最大值是 119 ms，>200 ms 0 次；54 次自我測試全部 PASS。
7. 消融與敏感度只有 1 次重複，且是看過主結果後追加的。

### 機制（microbench，`pdserver --bench`，與 server 同一個程式路徑；`data/s2/s2mb*`，彙整 `data/s2/s2mb_summary.md`；皆 2 次重複，兩次差 ≤1%）

**C. decode 並行時 prefill 慢多少（核心問題）**（ctx 2048、prefill 2048、`--tail 16`，與階段 1 `mbs_*` 同組態；APU 欄取自階段 1）
| decode B | decode 單獨 ms/step V100 ／ APU | **prefill 變慢 pu256：V100 ／ APU** | decode 變慢 pu256：V100 ／ APU | 重疊收益 G pu256：V100 ／ APU | V100 prefill 變慢 pu512 ／ 1024 |
|--:|--|--|--|--|--|
| 1 | 6.76 ／ 17.2 | **×1.43 ／ ×2.18** | ×2.58 ／ ×1.17 | 1.08 ／ 1.32 | ×1.34 ／ ×1.23 |
| 2 | 7.89 ／ 18.5 | ×1.35 ／ ×2.08 | ×2.88 ／ ×1.19 | 1.09 ／ 1.32 | ×1.28 ／ ×1.19 |
| 4 | 11.00 ／ 19.9 | ×1.45 ／ ×2.02 | ×2.38 ／ ×1.20 | 1.11 ／ 1.33 | ×1.34 ／ ×1.24 |
| 8 | 14.73 ／ 24.0 | ×1.52 ／ ×1.96 | ×2.16 ／ ×1.19 | 1.12 ／ 1.35 | ×1.41 ／ ×1.28 |
| 16 | 17.73 ／ 30.5 | ×1.28 ／ ×1.51 | ×2.63 ／ ×1.55 | 1.16 ／ 1.31 | ×1.24 ／ ×1.17 |
| 32 | 24.49 ／ — | ×1.30 ／ — | ×2.34 ／ — | 1.20 ／ — | ×1.28 ／ ×1.19 |
（prefill 單獨：pu256 4,870 tok/s、pu512 6,560、pu1024 7,575、整個 prompt 一次（pu2048）8,070–8,670；APU pu256 1,406、pu1024 1,533。）

- **慢化變小了，但沒有消失**：B=1 從 ×2.18 降到 ×1.43、B=8 從 ×1.96 降到 ×1.52；B≥16 兩平台都比較小（×1.28–1.30 對 ×1.51）。
- **代價轉到 decode**：V100 上 decode 在 prefill 並行時一步變成 ×2.2–2.9（APU 同組態 ×1.17–1.55）。兩邊加總的重疊收益 G＝decode 單獨/並行 ＋ prefill 並行/單獨 只有 1.08–1.20（APU 同組態 1.31–1.35，取自 `data/mbs_*`／`mbt_*`）——**總重疊在 V100 上較差**。
- 頻寬解讀（推論，未證實）：B=1 decode 6.76 ms 讀 ~3.3 GB 權重 ≈ 490 GB/s，約 V100 峰值的 54%（APU 的 17.2 ms ≈ 194 GB/s，約共用頻寬的 97%）。⇒ APU 上 decode 幾乎吃滿頻寬，方向與「頻寬被搶」的推論一致，但因為 V100 上 G 反而較低、干擾只是轉到 decode，這不能證明 APU 的慢化是頻寬造成的；V100 上 decode 只用一半頻寬，prefill（compute 綁，~8k tok/s）仍慢 ×1.3–1.5，剩下的干擾不是頻寬，而是兩條 stream 的 kernel 搶 SM：prefill 的 GEMM 佔滿 SM 時 decode 的小 kernel 要等 block 空出來（decode ×2.2–2.9），decode kernel 佔著 SM 的時間 prefill 也做不了（推論：沒有 nsys trace；「SM 時間分享」是由 B=1 decode 只用一半頻寬、prefill 卻仍慢 ×1.43 推出）。
- **送出量控制本身在 V100 上貴很多**：pu=256 的 prefill 單獨只有整個 prompt 一次送的 56–60%（4,870 對 8,070–8,670 tok/s；APU 是 92%）。V100 的 GEMM 需要大 batch 才吃得滿；tail 16 另外再扣 (b) 型 −18%（pu512：7,236 → 5,954；APU −5～−7%）。這對 prefill 綁的 (a)(d) 直接是吞吐損失，與並行干擾無關。

**A. 帶 output 的 prefill 單元是否擋住 decode（APU 的機制 A）**——**在 CUDA 上不存在**
| 條件（V100） | decode 並行 p99 ／ max ms（r1；r2） | 一個 prefill 單元（單獨） | APU 同條件 |
|--|--|--|--|
| (b) 型 B=16、ctx 512、prefill 512、pu=512（整個 prompt 一個單元）、tail 0 | 56.3／57.6；56.4／56.9 | 71 ms | 346／346（每一步都等整個 prompt，×13.7） |
| 同上，pu=256、tail 0 | 48.5／48.6 | 49 ms | 197／198（每個 prompt 一次） |
| 同上，最後一個 token 不要 logits（診斷） | 48.5／48.9（pu256） | 49 ms | 44／45 |
| 同上，tail 16 | 47.8／49.0（pu256） | 57 ms | 44.8／44.9 |
| (b) 型 B=32、pu=512、tail 0 | 65.2／66.5 | 71 ms | — |
| (a) 型 B=16、ctx 2048、prefill 2048、pu=2048（整個 prompt）、tail 0 | 124.2／124.4 | 236 ms | 1,248（×55） |
- tail 0、tail 16、no-logits 三者的 decode p99／max 在每個 B 都相同（差 <1 ms），沒有「每個 prompt 一次、長度≈一個單元」的停頓；就算整個 2048 prompt 一個單元，decode 最長也只等 124 ms（單元 236 ms），沒有被整個擋住。
- ⇒ APU 上的機制 A 是 HIP runtime／gfx1151 特有的（推論：輸出複製或其同步在 ROCclr 裡與另一條 stream 串在一起）。V100 上 `--tail 16` 沒有必要，但照 v1.1「原封搬」保留，代價是 prefill −7～−18%（見 C）。

**K. KV 取出（`llama_state_seq_get_data`）**
| LP | 大小 | get：decode 不跑 ／ decode 在跑（B=1／16） | set（decode 不跑） | APU（階段 1） |
|--:|--:|--|--:|--|
| 2,048 | 72 MiB | 54.9–55.7 ／ 55.1–56.3 ms | 22.4 ms | get 單獨 ~20 ms、並行時常到 ~160 ms |
| 512 | 18 MiB | 7.2–7.4 ／ 8.2–8.4 ms | 6.0 ms | 3 ms ／ 30–80 ms |
- **並行時不變慢**（APU 慢 ~8 倍的現象在 CUDA 上不存在）；serving 的 server log 也一樣（每 10 s 的 `kv get p50` 在負載下 54.6–55.9 ms）。
- 但**絕對值很慢**：72 MiB／55 ms ≈ 1.3 GB/s（PCIe 3.0 x16 的 ~10%）；512 token 2.4 GB/s。推論：逐層逐 tensor、每段一次 `cudaMemcpyAsync`＋`cudaStreamSynchronize` 到 pageable 的 host buffer（`ggml-cuda.cu` 的 `get_tensor` 走 `cudaStreamPerThread` 並同步），沒有讀 `llama-kv-cache` 的 state 寫出碼確認段數。這段時間 prefill 執行緒不能做下一個 prompt：(a) 每個 2,048 prompt 多 ~55 ms（pu256 的 prefill 本身 ~420 ms，+13%）。

**R. 送出量控制參數（`PD_PARAMS_s2.md` 第 1 節，`s2mbR_*`、`s2mbU_*`、`s2mbV_*`）**
- 門檻 5·T_iter＝35.3 ms：(b) 型 B=16／20 在任何 pu、gate、budget 下 decode 並行 p99 都 ≥47 ms ⇒ 沒有 pu 滿足（APU 是靠 tail 16 才滿足）；照規則取 p99 最大值最低者 ⇒ pu=256、gate=0。
  budget 照規則要掃：第一次 sweep 沒有對照、差異 0.02 ms 在雜訊內，修訂後再跑有 budget 0 對照的 3 次重複 sweep，沒有任何 budget 比 0 好 ⇒ budget=0。最後凍結值與 APU 相同（pu 256、tail 16、gate 0、budget 0），只有 window／aging 依 τ 換算成 20 s／2 s。

### 正確性（greedy、禁用清單同 harness；`data/s2/s2cor_*`，`pdcmp.py` 逐 request 比 token id）
| 比較 | 相同／總數 | 第一個分歧位置 | 說明 |
|--|--|--|--|
| **PD（pu512, tail 0）vs llama-server `-b 512 -ub 512`**，(b) solo | **16／16** | — | prefill 分段相同 ⇒ 逐 token 相同（KV 交接、id 壓實、取樣、logit_bias 在 CUDA 上也沒有誤差） |
| **PD（pu256, tail 0）vs llama-server `-b 512 -ub 256`**，(b) solo | **16／16** | — | 同上，另一種分段 |
| llama-server ub512 vs ub1024（(b) 最強 baseline），(b) solo | 16／16 | — | 512 token 的 prompt 在兩者都是一個 ubatch |
| PD（凍結：pu256、tail16）vs PD（pu256, tail 0），(b) solo | 11／16 | 0, 0, 1, 3, 6 | 只差最後 16 token 另外送 ⇒ 分歧全部來自 prefill 分段的數值差 |
| llama-server ub512 vs ub256，(b) solo（參考） | 13／16 | 3, 7, 8 | llama-server 自己換分段的差 |
| PD（凍結）vs llama-server ub512／ub1024，(b) solo | 10／16 | 0, 0, 1, 3, 3, 6 | |
| PD（凍結）vs llama-server ub2048（(a) 最強 baseline），(a) solo | 7／8 | 5 | |
| llama-server ub2048 vs ub256，(a) solo（參考） | 7／8 | 5 | |
| PD solo vs PD 2.0 req/s 負載，(b) | 14／16 | 3, 3 | decode batch 組成改變的數值差 |
| llama-server（ub1024）solo vs 2.0 req/s 負載，(b) | 15／16 | 3 | |
| PD solo vs PD 1.0 req/s 負載，(a) | 7／8 | 5 | |
| llama-server ub2048 solo vs 1.2 req/s 負載，(a) | 6／8 | 4, 5 | |
| PD solo vs PD 1.2 req/s 負載，(d)（切 chunk＋SJF 搶先都有發生） | 11／12 | 3 | 第 0 個 token 12／12 相同 ⇒ 被搶先、暫停在 ctxP slot 的 prompt 續做沒有錯 |
| PD vs llama-server `-ub 256`，(d) solo | 11／12 | 0 | 長 prompt 分段不同（chunk＋tail） |

- 結論與 APU 相同：分段相同時 PD 與 llama-server 逐位元相同；凍結組態的差異只來自 prefill 分段（tail、chunk）與 decode batch 組成，和 llama-server 自己換 ub、換負載時同量級。
- harness integrity（err／中途 0 長度 chunk／cache 命中／輸出不足）：stage 2 所有計分資料都是 0（各表 integrity 欄）。`pdguard.sh` 照用、0 次觸發（注意：它的 >200 ms 停頓規則在 V100 上幾乎不會綁住——server log 的 decode step 最大值見下）。
- 自我測試：18 次啟動、54 次全部 PASS。所有計分 run 的 integrity 欄全是 0/0/0/0。

### 比較（SCOREBOARD v1，凍結未改；同機（art1）、同一張 GPU（UUID `GPU-0c44f222…`，`jobs.log` 裡所有 GPU job 開頭／結尾都是它）、同一天、auto 時脈（見偏離 5）；每點 300 request、計分 240；rep1 全部跑完才跑 rep2（job 15394 → 15409），臂交錯）
門檻（當天量的最強 baseline solo，`s2solo_*`）：(a) TTFT_solo(2048)＝240.7 ms、TPOT_solo＝7.07 ms ⇒ k7.5：TTFT ≤ 1.81 s、TPOT ≤ 53.0 ms；m=5／25 ⇒ P99 TBT ≤ 35.3／176 ms。
(b) TTFT_solo(512)＝77.0 ms、TPOT_solo 6.98 ms ⇒ TTFT ≤ 578 ms、TPOT ≤ 52.3 ms；m=5／25 ⇒ 34.8／174 ms。(d) 另加 TTFT_solo(4096)＝490.3 ms（依輸入長度內插），T_iter 取 L=512（7.01 ms）。
完整每個 rate 的表在 `data/s2/s2table_{a,b,d}.md`（`s2tables.py` 產生，含 TTFT／TPOT／ITL 分布與 integrity 欄）。

**主表（每格 rep1 / rep2；% 是 PD 相對同一指標的最強 baseline，正值＝PD 較好）**
| 負載 | 指標 | 最強 baseline | 值 | PD | PD 相對 baseline |
|--|--|--|--|--|--|
| (a) 2048/256 | goodput v1 tight @90%（req/s） | `np16 -b 2048 -ub 2048` | 1.058 / 1.048 | 0.800 / 0.812 | **−24.4% / −22.5%** |
| | goodput v1 tight @99% | 同上 | <1.0 / <1.0 | <0.4 / <0.4 | 兩者皆不可達 |
| | goodput loose（k10）@90% | 同上 | 1.105 / 1.095 | 1.028 / 1.030 | −7.0% / −5.9% |
| | P99 TBT 容量 m=5（≤35.3 ms） | 所有 baseline | 不可達（<1.0） | 0.420 / 0.434 | 只有 PD 可達 |
| | P99 TBT 容量 m=25（≤176 ms） | `np16 -b 1024 -ub 1024` | 1.010 / 1.023 | 1.379 / 1.394 | **+36.5% / +36.3%** |
| (b) 512/512 | goodput v1 tight @90% | `np32 -b 1024 -ub 1024` | 1.009 / 1.006 | 1.519 / 1.519 | **+50.5% / +50.9%** |
| | goodput v1 tight @99% | 同上 | 0.823 / 0.822 | 1.402 / 1.402 | +70.4% / +70.6% |
| | goodput loose @90% | 同上 | 1.029 / 1.030 | 1.524 / 1.524 | +48.1% / +48.0% |
| | P99 TBT 容量 m=5（≤34.8 ms） | 同上 | 不可達（<0.8） | 不可達（<0.8） | 兩者皆不可達 |
| | P99 TBT 容量 m=25（≤174 ms） | 同上 | 1.268 / 1.267 | 1.743 / 1.742 | **+37.5% / +37.5%** |
| (d) 80% 512＋20% 4096 / 256 | goodput v1 tight @90% | `np32 -b 2048 -ub 2048`（凍結選法） | 1.021 / 1.022 | 0.969 / 0.967 | **−5.0% / −5.4%** |
| | 同上，對網格裡實際較強的 `np16 -b 1024 -ub 1024` | | 1.080 / 1.049 | | −10.3% / −7.8% |
| | goodput v1 tight @99% | `np32 -b 2048` | 0.670 / 0.627 | <0.4 / <0.4 | PD 不可達 |
| | goodput loose @90% | 同上 | 1.051 / 1.054 | 1.520 / 1.550 | +44.6% / +47.1% |
| | P99 TBT 容量 m=5（≤35 ms） | 所有 baseline | 不可達（<0.6） | 0.663 / 0.650 | 只有 PD 可達 |
| | P99 TBT 容量 m=25 | `np16 -b 1024 -ub 1024` | 1.143 / 1.019 | ≥2.0 / ≥2.0 | ≥+75% / ≥+96% |

- good output tok/s（goodput × 輸出長度）：(a) baseline 271／268、PD 205／208；(b) baseline 517／515、PD 778／778；(d) baseline 261／262（np16-b1024 276／269）、PD 248／248。實測的每個 rate 的 good tok/s 與 output tok/s 在 `data/s2/s2table_*.md`。
- 兩次重複的差：goodput ≤3%（(d) np16-b1024 的 1.080 對 1.049 最大），所有正負號兩次一致。注意兩次重複用同一個 seed（到達時間與 prompt 完全相同），一致只代表 run-to-run 的決定性，不涵蓋不同到達序列的變異。
- **serving 與 microbench 的一致性**：(a) PD 在 prefill busy ≥85% 的 10 s 視窗（39 個，平均 decode batch 18）裡 prefill 是 3,320 tok/s（不含 KV get），microbench 同 pu／tail、B=16 是 3,790 tok/s ⇒ serving 慢 ~12%（APU 階段 1 是 ~14%），沒有大到要停下來查的程度。
- **容量的哪個條件綁住**：PD 的 P99 TBT 在所有 rate 都只有 28–97 ms，所以 PD 的 m=25 容量是被「排隊中位數 < 2 s」綁住（(a) 1.4 req/s 時 2.1 s）；(d) 到 2.0 req/s 都還沒綁住。baseline 的 m=25 在 (a)(b) 是被 TBT（一個 `-b` chunk）或排隊綁住。排隊用 server 回報的 `prompt_ms` 扣除，兩種 server 定義不同（同階段 1 的說明）。
- **(b) 的 m=5**：PD 在 0.8 req/s 的 P99 TBT 就是 46 ms（> 34.8 ms）——V100 上 decode 在 prefill 並行時本身 ×2.6（microbench C），比 5·T_iter 鬆不了；APU 上同一個比值是 ×1.2–1.6，所以 APU 的 PD 在 (b) 做得到 m=5。
- **(d) 的 baseline 選法**：凍結的篩選（60 request）選了 `np32 -b 2048`（1.7 req/s 時與 np16-b2048 平手，以 1.2 的 0.979 對 0.969 決定），但 300 request 的網格裡 m=25 對照臂 `np16 -b 1024` 的 goodput 反而高 3–6%（TPOT 較低：b1024 的 chunk 讓 decode 等得少）。主表照凍結規則用 np32-b2048，另列對 np16-b1024 的數字（−10.3%／−7.8%）。
- 過載吞吐（各臂量到的最大 output tok/s）：(a) baseline 345、PD 337（PD 在最高 rate 1.4 仍在上升）；(b) baseline 608、PD 827（+36%）；(d) baseline 418（1.8 req/s，仍在上升）、np16-b1024 382、PD 474（2.0，仍在上升）。

**同 rate 下的分布（rep1 / rep2）**
| 負載 | rate | 臂 | att k7.5 | good tok/s | out tok/s | TTFT p50/p90/p99 ms | TPOT p50/p90 ms | ITL p50/p99 ms | P99 TBT ms |
|--|--:|--|--|--|--|--|--|--|--:|
| (a) | 1.0 | np16_b2048_ub2048 | 0.95 / 0.95 | 240 / 238 | 252 / 252 | 466/1345/2830 ／ 448/1385/2941 | 42/47 | 30.3/275 | 275 |
| (a) | 1.0 | np16_b1024_ub1024 | 0.92 / — | 232 | 252 | 515/1619/3220 | 43/48 | 29.8/176 | 176 |
| (a) | 1.0 | pd | 0.83 / — | 210 | 254 | 1006/2284/3882 | 27/37 | 20.3/77 | 77 |
| (a) | 0.8 | pd | 0.90 / — | 185 | 206 | 683/1763/3377 | 18/30 | 16.1/58 | 58 |
| (b) | 1.2 | np32_b1024_ub1024 | 0.65 / — | 365 | 565 | 169/3080/4200 | 46/48 | 39.6/124 | 124 |
| (b) | 1.2 | pd | 1.00 / 1.00 | 593 / 593 | 593 / 593 | 165/269/412 ／ 166/271/413 | 23/27 | 21.8/55 | 55 |
| (b) | 1.2 | pd 不壓實（消融） | 0.87 | 485 | 560 | 171/445/5869 | 36/48 | 29.4/87 | 87 |
| (b) | 1.2 | np48_b512（敏感度） | 0.00 | 0 | 535 | 428/6176/8902 | 72/80 | 61.4/168 | 168 |
| (d) | 1.0 | np32_b2048_ub2048 | 0.97 | 244 | 251 | 131/694/1402 | 35/49 | 28.8/240 | 240 |
| (d) | 1.0 | np16_b1024_ub1024 | 0.97 | 244 | 252 | 132/819/1728 | 36/41 | 29.8/170 | 170 |
| (d) | 1.0 | pd | 0.89 / 0.89 | 229 / 229 | 257 / 257 | 191/1316/2919 ／ 191/1313/2921 | 17/25 | 15.2/51 | 51 |
（未列 rep2 的格與 rep1 相差 ≤2%；完整見 `data/s2/s2table_*.md`。）
- PD 的 TPOT／TBT 全面大幅較好（(b) 1.2：TPOT p50 23 對 46 ms、P99 TBT 55 對 124 ms），TTFT 在 (a) 較差（1.0 req/s：p50 1.0 s 對 0.47 s）——與 APU 方向相同，但 APU 的 (a) TTFT 差了一個數量級（22 s 對 1.9 s），V100 只差 2 倍。
- (d) PD 不達標的主要是短 prompt 的 TTFT（短 prompt 門檻 571 ms、長 prompt 3.7 s）：chunk 2,048 在並行下約 2048/3,300 tok/s ≈ 0.6 s，正好在短 prompt 門檻附近（APU 是 ~3 s ≫ 2.5 s）。⇒ APU 上「chunk 換算沒算並行變慢」的問題在 V100 上變小，SJF 能救回大部分短 prompt。

**消融：decode context 不壓實序列 id（`--no-compact`，(b)，只跑 rep1 的 1.2／1.4／1.6；看過主結果後追加）**
| | goodput v1 @90% | loose k10 @90% | m=25 容量 | 1.2：att ／ TPOT p50 ／ P99 TBT |
|--|--|--|--|--|
| baseline `np32 -b 1024` | 1.009 | 1.029 | 1.268 | 0.65 ／ 46 ms ／ 124 ms |
| PD 不壓實 | <1.2（1.2 時 0.87） | 1.203（+16.9%） | 1.478（+16.6%） | 0.87 ／ 36 ms ／ 87 ms |
| PD（凍結，壓實） | 1.519（+50.5%） | 1.524（+48.1%） | 1.743（+37.5%） | 1.00 ／ 23 ms ／ 55 ms |
- ⇒ (b) 的優勢裡，大約 4 成來自「prefill 與 decode 分開、同時跑」，6 成來自 decode context 的 id 壓實（以 loose：+17%／+48%、m=25：+17%／+38% 估；tight goodput 因為消融臂最低 rate 就不到 90% 無法內插）。APU 是 19／47 個百分點，比例相近。

**敏感度：(b) baseline 加開 slot（`np48 -b 512 -ub 512`，rep1，0.8–1.4；看過主結果後追加）**：goodput 0.829（對凍結 baseline −17.9%）、m=25 1.278（+0.8%）。48 個 slot 讓 decode batch 變大、TPOT 在 1.0 req/s 就 73 ms（> 52 ms 門檻）⇒ slot 數不是 baseline 的瓶頸，np32-b1024 仍是最強。

### 和 H200、APU 結論的對照
| 結論（H200：REPORT 第 0、1 節；APU：階段 1） | V100（階段 2） | 成立？ | 原因（量到的／推論） |
|--|--|--|--|
| H200 v1 goodput：(a) −16.8%、(b) −14.6%、(d) −5.5%；APU (a) −59%、(b) +47%、(d) −48% | (a) −23%、(b) +51%、(d) −5%～−10% | (a)：接近 H200（−23% 對 −17%）；(d)：−5%～−10%，在刀口、與 H200 −6% 同量級；(b)：與 APU 相同（翻盤） | (a)(d)：prefill 並行慢化 ×1.3–1.5（APU ×2.0–2.2），剩下的 (a) 劣勢推論主要是 pu=256 的小 batch 在 V100 上只有 56–60% 效率、KV 取出 ~55 ms。(b)：llama-server 的 id 不連續與 chunk 停頓（消融，loose k10：分開本身 +17%、壓實再 +31 個百分點）。 |
| 階段 1 推論：APU 上 prefill ×2.18 是共用 DRAM 頻寬被 decode 搶走 | prefill：B=1 ×1.43；decode：×1.17 → ×2.2–2.9；G：1.31–1.35 → 1.08–1.20 | **未證實** | prefill 端的慢化降了約 6 成，方向與頻寬推論一致；但 decode 端慢化變大、總重疊變差，干擾只是換邊。無法區分「頻寬解除」與「兩種 runtime 切 GPU 的方式不同」。V100 剩下的干擾推論是 SM 時間分享（沒有 nsys trace）。 |
| TBT 尾巴類（Sarathi P99 ≤5·T_iter）PD 全勝（H200 四種、APU 三種） | m=5：(a)(d) 只有 PD 可達、(b) 兩者皆不可達；m=25：三種 PD 都贏（+36～+122%） | **大致成立**，(b) m=5 不成立 | V100 的 T_iter 只有 7 ms，5·T_iter＝35 ms；PD 的 decode 在 prefill 並行時一步 46–67 ms（×2.6），APU 上同比值小得多。 |
| 帶 output 的 prefill 單元擋住 decode（APU 機制 A） | 不存在 | **不成立（平台特有）** | tail 0／tail 16／no-logits 三者相同；整個 2048 prompt 一個單元時 decode 最長 124 ms（單元 236 ms）。 |
| KV get 在並行時慢 ~8 倍（APU） | 不變慢；但 2,048 token 要 55 ms（1.3 GB/s） | **不成立**（慢化），**新問題**（絕對值） | 推論：逐 tensor 同步 D2H 到 pageable 記憶體。 |
| 送出量控制的代價小（APU：pu256 prefill −8%） | pu256 −40～−44%、tail16 再 −7～−18% | **不成立** | V100 的 GEMM 要大 batch 才吃滿；同一套凍結規則在 V100 上選出的 pu 對 prefill 吞吐很不利，但規則（decode p99）本身在 V100 上沒有任何 pu 滿足。 |
| 切 chunk＋SJF 救短 prompt（H200 +43%；APU 只多 3–5 個百分點） | (d) PD −5%（APU −48%），PD 短 prompt 的 TTFT p50 ~0.19 s | 方向成立（沒做 V100 的不切 chunk 消融） | 並行下一個 2,048 chunk ~0.6 s，接近短 prompt 門檻 0.57 s（APU 3 s ≫ 2.5 s）。 |
| H200：容量與能量幾乎相同，差在延遲怎麼分配；APU：不成立 | 過載吞吐 (a) −2%、(b) +36%、(d) ≥+13% | (a) 成立；(b)(d) 不成立 | (b) 是 baseline 自己的 decode 低效；(d) 的 baseline 在 1.8 req/s 以上 TPOT 爆掉（b2048 chunk 讓 decode 等）。功耗沒有量（nvidia-smi 的 power.draw 在 `*.mon`，未分析）。 |

### 未解問題
1. **V100 上 decode 端 ×2.2–2.9 的機制**：推論是 SM 時間分享（prefill GEMM 佔滿 SM，decode 的小 kernel 等 block 空出來）；要 nsys 的 kernel 重疊 trace 確認。若是這樣，stream priority（CUDA 有效，HIP 無效）或 CUDA MPS／green context 切 SM 可能直接解決，這是 V100 上最值得試的下一步（會改設計，超出「原封搬」）。
2. **送出量控制在 V100 上的代價**：pu 256 的 prefill 只有 56–60% 效率。凍結規則是 decode p99 導向的；在 V100 上 p99 本來就超標，等於白付代價。若改用 priority 保護 decode，pu 可以放大（pu=2048 時 prefill 並行 6,830 tok/s 對 pu=256 的 3,190）。
3. **KV 取出 1.3 GB/s**：應該能用 pinned buffer、一次性大複製或裝置內 `seq_cp`（兩個 context 不能共用 KV 池）改善；2,048 token 現在佔 prefill 時間 ~13%。
4. **(b) 的大部分優勢仍是 llama-server 的實作損失**（id 不連續）；「壓實過的 llama-server」對照照舊沒做。
5. (d) 的 baseline 選法受 60 request 篩選的雜訊影響（見偏離 3）；PD (d) 的 m=25 是下界（2.0 仍達標）。
6. 只有 Qwen2.5-3B；功耗／能量沒分析。

### 檔案（階段 2）
- 參數：`PD_PARAMS_s2.md`（＋`.sha256`，在任何 `s2cor_*`／`s2grid_*` 之前 commit，e3089a4）。
- art 用的程式：`s2/`（`pdlib_art.sh`、`campaign_art.sh`、`job.sh`、`chain_art.sh`、`build_cuda.sh`、`build_pdserver_art.sh`、`mb_art.sh`、`mbmech.sh`、`mbbudget.sh`、`mbbudget2.sh`、`smoke.sh`、`mkplan_s2.py`、`mkgrid_s2.sh`、`mkcor_s2.py`、`s2tables.py`、`s2scr.py`、`s2mbsum.py`、`plan_s2*.txt`）。`pdserver.cpp` 只多了 bench 模式的兩項量測。
- 資料：`data/s2/`——`s2mb*`（microbench，彙整 `s2mb_summary.md`）、`s2sat_*`（飽和探測）、`s2scr_*`＋`s2scr_table_{a,b,d}.md`（篩選）、`s2psolo_*`／`s2solo_*`、`s2cor_*`（正確性，含 token id）、`s2grid_*`（計分）＋`s2table_{a,b,d}.md`＋`s2score_*.json`、`srv_srv_s2*.log`（server log，PD 的每 10 s stats）、`jobs.log`（每個 Slurm job 的 GPU UUID／時脈／throttle）、`campaign.log`／`campaign.sum`、`j_*.out`。
- Slurm job（全部在 art1、1 張 V100）：15383／15384（建置失敗，CPU）、15385（建置，CPU）、15386（smoke）、15387（機制 microbench）、15388（飽和探測）、15389（篩選）、15390（solo）、15391／15392（budget sweep）、15393（正確性）、15394（rep1）、15409（rep2）、15410（消融／敏感度／延伸點）、15411（(b) PD 1.4 req/s）。GPU 時數合計約 13.6 h（每個 job 由 `jobs.log` 的 START／END 計；建置 job 只用 CPU 不計）。
