# pdserver 參數凍結檔（階段 1）

本檔在任何計分量測（pdbench 計分網格）之前寫定。改動要另開版本並寫明理由與日期。

## 1. 送出量控制（prefill 端）——由機制 microbench 決定（不是計分負載）

規則（2026-11-30，在看 microbench 結果之前寫定）：
- microbench：`pdserver --bench`（與 server 同一個 prefill／decode 程式路徑），GPU_MAX_HW_QUEUES=16，auto 時脈，2 次重複。
  組態：(a) 型 decode B=8、context 2048、prefill 2048；(b) 型 decode B=16 與 B=20、context 512、prefill 512。
  掃 `--pu`（每次 llama_decode 送出的 prefill token 上限，送完就 synchronize）∈ {128, 256, 512, 1024, 2048}（≤ prefill 長度），gate ∈ {0, 1}。
- 選法：在「所有組態、兩次重複都滿足 decode 並行 p99 ≤ 87 ms（5·T_iter）且 >200 ms 停頓 0 次」的 pu 中，取並行 prefill 吞吐最高者。
  沒有任何 pu 滿足時，取 decode p99 最低、且 >200 ms 停頓 0 次者，並在 README 記為偏離。
  gate=1 只有在它讓 decode p99 變好、且 prefill 吞吐掉不到 3% 時才採用。budget（每個 decode step 允許的 prefill token）只在 pu 下限 128 仍不滿足時才掃。

## 2. 自適應切 chunk＋短 prompt 優先、(d) 負載、其他（2026-11-30，任何計分量測之前寫定）

H200 最終設計（pyhook41）：最近 5 s 內同時出現 ≤2048 與 >4096 token 的 prompt、且等待中的 prefill token < 32,768 時，
才把 prefill 切成 4,096 的 chunk 並讓剩餘 token 最少的 request 先做（aging 500 ms）；H200 的 (d)＝80% 512＋20% 8192、輸出 256。

mini 的換算用兩個比例，依據都是量到的 solo 值：
- **長度比例 s＝0.5（長 prompt 8192 → 4096）。** 依據：H200 上長 prompt 的 solo prefill（7.5·TTFT_solo(8192)＝1.1 s ⇒ TTFT_solo(8192)≈147 ms）
  約等於短 prompt 的 TTFT 門檻（7.5·TTFT_solo(512)＝7.5×20 ms≈150 ms），比值≈1.0。mini 上 7.5·TTFT_solo(512)＝7.5×327 ms＝2.45 s，
  prefill 約 1,500–1,600 tok/s ⇒ 等價的長度約 3,700–3,900 token，取 4,096（2 的冪；實際 TTFT_solo(4096) 由 (d) 的 solo 量，README 會報實際比值）。
  token 類門檻全部乘 s：短 ≤1024、長 >2048、chunk 2048、等待中 prefill token 上限 16,384（＝4 個長 prompt，H200 也是 32,768／8,192＝4 個）。
  檢查：(a)（全部 2048）不是短也不是長、(b)（全部 512）沒有長 ⇒ 兩者都不會進切 chunk 模式，與 H200 相同；(d) 會進。
- **時間比例 τ＝16（TTFT_solo(512)：mini 327 ms／H200 20.2 ms＝16.2）。** 視窗 5 s → 80 s，aging 500 ms → 8 s。
  依據：視窗是用來判斷「最近有沒有長短混合」，mini 的到達率約是 H200 的 1/16（(d) goodput H200 8.3 req/s，mini 預期 0.5 左右），
  視窗內的 request 數維持同量級；aging 是相對短 prompt TTFT 門檻的保護時間，跟著 TTFT 尺度放大。

(d) 工作負載：`mix:512:4096:0.2:256`（pdbench 新增；每個 request 以 seeded RNG 決定是否為長輸入，與 rate／臂無關）。
兩臂的每 slot context 都設 4,608（≥4096＋256）；(a)(b) 維持 3,072（與階段 0 baseline 相同）。

pdserver 其他固定值：decode 座位 `--nd 32`（＝同時在系統內的 request 上限，相當於 -np；預期並行數 (a) 5–13、(b) ~20，不會綁住）；
兩個 context 都是 non-unified KV、n_seq_max 32、FA on、`-t 4`；GPU_MAX_HW_QUEUES=16；decode context 序列 id 壓實（`--no-compact` 只用在消融臂）。
HTTP thread pool 與 llama-server 相同（max(np+4, 核心數−1)，另可再開 1,024 個動態 thread），TCP_NODELAY。

## 1b. 結果與修訂 v1.1（2026-12-01，仍在任何計分量測之前）

- 第 1 節的掃描（`data/mb_*`）：**沒有任何 pu 滿足規則**。(b) 型（decode B=16／20）每做完一個 prompt，就有一個 decode step 等完整個 prefill 單元
  （pu=128：~140 ms、pu=256：~200 ms、pu=prompt 長度：每步都等整個 prompt，×9–×14）；(a) 型 B=8 在 pu≤1024 乾淨，pu=2048（＝整個 prompt）每步等 1.25 s。
- 機制隔離（`data/mbd_*`、`data/mbf_*`，各 2 次）：
  - 把 prompt 最後一個 token 的 logits 關掉（`PD_DIAG_NOLOGITS`，只供診斷）⇒ 停頓 0 次（B16：p99 32–56 ms）。⇒ 停頓來自「帶 output 的那個 prefill 單元」。
  - 與 decode B 有關（B16 每個 prompt 都停、B8 幾乎不停），與 decode context 長度、prefill 長度無關。
  - `HSA_ENABLE_SDMA=0` 無效（(a) 型反而多出停頓）⇒ 不是 SDMA 複製引擎排隊。根本原因未查明（推論：輸出複製或其同步與另一條 stream 的工作有某種串接）。
- **修訂（加一個機制，不是調計分）**：`--tail 16`：帶 output 的最後一個單元拆開，只讓最後 16 個 token 帶 output 單獨送出。
  代價：每個 prompt 多一次 16-token forward（prefill 單獨吞吐約 −5～−7%）。結果（`data/mbt_*`，2 次）：所有組態 >200 ms 停頓 0 次。
- 依規則選 pu（tail16 下）：pu=256 在四種組態、兩次重複都滿足（decode p99 ≤ 76.9 ms）；pu=512 在 B20 的 rep1 p99＝87.43 ms > 87（rep2 85.77）⇒ 不滿足；
  pu=1024 對 (b) 等同 512。⇒ **pu＝256**。gate=1 只讓 prefill 吞吐變低、decode p99 沒有變好（`mb_*_g1`）⇒ **gate＝0**。budget 不需要。
- 代價記錄：(a) 型 B8 並行 prefill 吞吐 pu256 719 tok/s 對 pu512 894 tok/s（−20%）。規則事先寫定，照規則用 256；512 的結果不在本階段量。

**凍結值（v1.1）：`--pu 256 --tail 16 --gate 0 --budget 0`＋第 2 節的值。**
