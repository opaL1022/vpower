# 同卡 PD 分離 — 階段 0（mini：量測 harness、最強 baseline、上限參考、機制前提）

日期：2026-11-23。機器：mini（Ryzen AI MAX+ 395／Radeon 8060S gfx1151，40 CU，LPDDR5X ~200 GB/s 共用）。
llama.cpp `5157172`（2026-06-16），`build-rocm/`（HIP，GGML_HIP_GRAPHS=ON，FA=ON，rocWMMA FA=OFF）。ROCm 函式庫用 `/opt/rocm/core-7.11/lib`。
時脈：全程 `vp-gpuclk reset`（auto，600–2900 MHz）；每支腳本開始與結束（含失敗、TERM）都 reset。
mini 上的檔案：`~/vpower/pd/`（umask 077）；本機副本：本目錄，原始資料：`data/`。
計分：`SCOREBOARD.md` v1（凍結，未改；sha256 見 `SCOREBOARD.sha256`）。

<!-- BASELINE_SUMMARY -->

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

<!-- BASELINE_SECTIONS -->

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

