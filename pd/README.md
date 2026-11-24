# 同卡 PD 分離 — 階段 0（mini：量測 harness、最強 baseline、上限參考、機制前提）

日期：2026-11-23。機器：mini（Ryzen AI MAX+ 395／Radeon 8060S gfx1151，40 CU，LPDDR5X ~200 GB/s 共用）。
llama.cpp `5157172`（2026-06-16），`build-rocm/`（HIP，GGML_HIP_GRAPHS=ON，FA=ON，rocWMMA FA=OFF）。ROCm 函式庫用 `/opt/rocm/core-7.11/lib`。
時脈：全程 `vp-gpuclk reset`（auto，600–2900 MHz）；每支腳本開始與結束（含失敗、TERM）都 reset。
mini 上的檔案：`~/vpower/pd/`（umask 077）；本機副本：本目錄，原始資料：`data/`。
計分：`SCOREBOARD.md` v1（凍結，未改；sha256 見 `SCOREBOARD.sha256`）。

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

