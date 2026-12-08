# P2 設計：TP2 下的同卡 PD（pdgo）——待協調者核准後實作

背景與 P0／P1 結果見 [MULTIGPU_PLAN.md](MULTIGPU_PLAN.md)。本檔只寫「要改什麼、怎麼驗」，**還沒寫任何程式碼、沒送 job**。
程式碼位置都是 SGLang 0.5.19 site-packages 下的 `sglang/srt/...`（本機對照副本 `third_party/sglang-0.5.19/`）。

## 0. 範圍

- 比較 TP2 mixed（原生 SGLang，`--tp 2`，不需要 pyhook）和 TP2 pdgo（pyhook41 的 decoupled overlap loop：
  `--enable-pdmux` ＋ `VP_PDMUX_ASYNC/PRIO/PGRAPH/OVERLAP` ＋ `_kE_kL_kI_kV4096_kO_kX4_kC`），場景 (a)(c)。
- 協調者裁定（12-06）：D 走 CA、D 分區 ≥32 SM（pdgo 本來就是 P68／D64）。
  - P1b 顯示 P 同時通訊時 D 的增量（+13～18 µs）和 D 後端、D 分區都無關，所以這兩個選擇不是為了壓低干擾，而是 CA 在小訊息、小分區時本來就不比 NCCL 慢。
  - D 訊息（bs ≤256 ⇒ ≤1 MB）在 SGLang 預設就走 CA（≤8 MB）；P 的 4096 chunk（16 MB）超過 CA 上限，自動走 pynccl。**不需要改 all-reduce 選擇邏輯**，只在 log 裡驗證。
- 不碰 pyhook41／42／43／44（只讀）。新檔：`src/pyhook46/`。

## 1. 要改的東西（全部在新的 pyhook46）

pyhook46 的結構照 pyhook44 的先例：**用產生器把 pyhook41 的原始碼做帶斷言的文字替換**，產生 `src/pyhook46/ph41t.py`（每個替換點斷言命中次數，不符就產生失敗），再由 `sitecustomize.py` 載入。pyhook41 本身不動。

### 1.1 缺口 A：pdmux 旗標改成依執行緒（`tp2_route.py`）

- 現況：`parallel_state.set_pdmux_status(b)` 寫全域 `_ENABLE_PDMUX_P_TP`；`get_tp_group()` 讀它。
  pyhook41 的 prefill worker 執行緒進去時 `set_status(True)`、scheduler 執行緒每圈 `set_status(False)`，兩者同時改同一個全域值。
- 改法：`set_pdmux_status` 改寫 `threading.local()` 的 `p`；`get_tp_group()` 依 `_tl.p` 回傳 P 或 D group。執行緒預設是 D。
- **必須就地換掉這兩個函式的 `__code__`，不能只重新指定 `parallel_state` 上的名字**：
  - `multiplexing_mixin.py:14` 用 `from ...parallel_state import set_pdmux_status` 按名字綁定；pyhook41 第 252 行再存成 `set_status = mod.set_pdmux_status`。
  - `layers/communicator.py` 等處也是按名字 import `get_tp_group`。
  - 只改模組屬性的話，這些舊引用仍會寫／讀全域 `_ENABLE_PDMUX_P_TP`，scheduler 執行緒就可能拿到真的 P group，缺口 A 原樣重現。
  - pyhook41 已經用同樣手法（換 `__code__`）把 `forward_context`、`enable_overlap` 改成 thread-local，風格一致。
- 驗證：新的 `set_pdmux_status` 不再碰全域值；smoke 時每 10 s 斷言 `_ENABLE_PDMUX_P_TP` 仍是 False（初始值）。

### 1.2 缺口 B：`_TP` 物件依執行緒轉給 P group（`tp2_route.py`）

- 現況：`_ATTN_TP = _TP`（`parallel_state.py:2580`）、`_MOE_TP = _TP`（`:2676`，ep＝1）、`_MOE_EP = _TP`（`:2647`）都是靜態別名，
  不經過 `get_tp_group()`。Qwen3-MoE 每層的 MoE all-reduce 走 `get_moe_tp_group()` ⇒ prefill 會落在 D 的 communicator。
- 改法：包住 `parallel_state.initialize_model_parallel`。它返回後（此時 `_TP` 與 `_PDMUX_PREFILL_TP_GROUP` 都已建好、模型還沒載入）：
  - 建一個 router 物件 `R`：GroupCoordinator 的子類別，不呼叫 `__init__`，`__getattribute__` 把所有屬性轉給
    `_PDMUX_PREFILL_TP_GROUP if _tl.p else _TP_real`。方法是從真的 group 物件取的 bound method，內部的 `self` 是真的 group。
  - 把 `_TP`、以及**目前和 `_TP` 是同一物件的** `_ATTN_TP`／`_MOE_TP`／`_MOE_EP` 全部換成 `R`。
  - `get_tp_group()` 一律回傳 `R`（不再看全域旗標）。
- 為什麼用物件代理、而不是只改 getter：
  - 模型初始化時有程式把 group 存起來（例：`model_runner.tp_group`、`sampler.tp_sync_group = get_tp_group().device_group`），只改 getter 蓋不到。
  - custom op 依 `group.unique_name` 查 `_groups[...]`：經過 R 取到的 `unique_name` 就是當下執行緒那個真 group 的名字，所以也正確。
  - `graph_capture()` 用 `id(_TP)` 去重；換成 R 之後，`_TP`／`_ATTN_TP`／`_MOE_TP` 都是同一個 R，一樣只進一次。
- 例外：`sampler.tp_sync_group` 存的是 `device_group`（torch.distributed 的 group 物件），只在 `SYNC_TOKEN_IDS_ACROSS_TP` 或 grammar 時用。我們兩個都不開；smoke 時斷言沒有被呼叫。

### 1.3 prefill CUDA graph 在 P 執行緒＋P group 下 capture

- pyhook41 的 `VP_PDMUX_PGRAPH` 在 init（主執行緒）capture `PrefillCudaGraphRunner`；它已經包住 `__init__`／`capture`（設 `_PG_OWNER`）。
- 改法：在同一個包裝裡設 `_tl.p = True`，結束時還原。這樣 `graph_capture()` 進的是 P group 的 `graph_capture()`：
  - P 的 CA 用 `ca_comm.capture()` 註冊 graph buffer（P 自己的 IPC buffer），P 的 pynccl 進 graph 狀態；
  - graph 裡烙進的是 P 的 communicator。replay 時（在 prefill worker 執行緒）就不會碰到 D 的 CA buffer。
- decode graph 在主執行緒、`_tl.p = False` 下 capture ⇒ D group，不用改。
- eager fallback（token 數超過最大 capture 大小）在 worker 執行緒跑，`_tl.p` 已是 True ⇒ P group。

### 1.4 跨 rank 一致性（G2）：兩個 rank 必須做出一樣的排程決定

TP2 下兩個 rank 各跑一份 scheduler。**SGLang 只保證「輸入一樣」**：每圈的 `recv_requests()` 由 rank 0 收、`broadcast_pyobj` 給其他 rank，
所以每圈本身就是一個 CPU 同步點、兩邊的圈數對齊。但 pyhook41 的 loop 在圈內有**依本機狀態做的決定**，兩個 rank 可能做出不同決定，
導致 decode batch 組成不同 ⇒ 兩邊的 all-reduce 大小／次數不一致 ⇒ 錯配或卡死。

pdgo 組態（`_kE_kL_kI_kV4096_kO_kX4_kC`）裡會改變「batch 組成或 collective 次序」的本機決定（pyhook41 行號）：

| 決定 | 依據 | 位置 |
|--|--|--|
| prefill 結果合併進 decode batch（merge） | `job["ev"].query()`（本機 GPU event） | 914、909、887 |
| deferred free 何時真的釋放 req-pool row／KV slot（影響之後的准入） | `ev.query()` | 650–652 |
| adaptive chunking（`_kX4`）、short-first aging（`_kO`）、adapt wait | `time.perf_counter()` 與每個 request 的本機時間戳 | 約 780–830 |
| decode yield（`VP_PF_YIELD_K`／`PWR`／`PAUSE`） | 本機計數、NVML 功率 | 1009–1021（pdgo 組態沒開，但一樣要涵蓋） |

**做法（兩個原語，沒有可調常數）**：
1. **事件類決定 → 全體都好了才算好**：`_agree_done(local_bool)` ＝ 在 `tp_cpu_group`（gloo）上做 MIN all-reduce。
   兩個 rank 都完成才 merge／釋放。沒有人要等別人的 GPU，只是晚一圈合併；對稱、沒有主從。
2. **時間類決定 → 共用時鐘**：每圈由 rank 0 廣播一個 `now`（1 個 float，gloo broadcast），loop 裡所有用於決策的 `time.perf_counter()` 改用這個值；
   request 的「進 wait queue 時間」改記成「收到它那一圈的共用 now」。這樣兩個 rank 的決策輸入完全一樣，決策就一樣。
   - 只量測、不影響決策的 perf_counter（log 用）不換。
- **共識呼叫的次數兩個 rank 必須完全相同，否則 gloo 本身就會卡死。** pyhook41 的決策式前面常有只看本機狀態的短路，例如
  `job["done"].is_set() and job["ev"].query()`（`done` 由 worker 執行緒設，兩個 rank 時機不同）、`mid_q[0]["ev"].query() and _free`、`job is not None and ...`。
  若只把 `ev.query()` 包起來，一邊短路跳過、另一邊進入 collective ⇒ 死鎖。規則：
  1. **先算完整個本機判斷式**（含 `done`、`_free`、`ev.query()`），得到一個本機布林，**再做一次共識**：`_agree_done(local_whole_expr)`。
  2. 是否到達共識點，只能取決於已經共識過的狀態（例：`job is not None` 本身由先前已共識的 launch 決定，兩邊一致）。
  3. 產生器替換的是整個條件式，不是其中的 `query()`；每個替換點斷言命中次數，並在產生的程式碼旁註明它依賴哪些已共識狀態。
- 共用時間另存在 request 的新屬性（例 `req._vp_t0`），**不覆寫 `wait_queue_entry_time`**：後者也是 TTFT 拆解統計的來源。
- TP1（`tp_size == 1`）時兩個原語直接回傳本機值，行為和 pyhook41 相同。
- 成本：每圈約 2–4 次 gloo 小訊息（同節點，數十 µs 等級）。每圈記錄這些呼叫的累計時間；若明顯（>2% step）才考慮把同一圈的多個決定合成一次呼叫。
- gloo 的 `tp_cpu_group` 只給 scheduler 執行緒用。prefill worker 執行緒若需要 CPU collective，會經過 R 拿到 P group 的 `cpu_group`，不會和 scheduler 搶同一個 gloo group。

### 1.5 量測埋點（P2 判準要用的）

- **每 rank 每步 decode 時間**：用 CUDA event 包住 decode graph replay（pyhook43 已有 `DecodeCudaGraphRunner.execute` 計時的寫法），
  記錄 `(step_idx, bs, gpu_ms, cpu_launch_ms, p_in_flight)`。兩個 rank 用 `step_idx` 對齊，差值就是 straggler（G2）。
- **D all-reduce 的現場增量**：每 200 步（用 `step_idx % 200`，兩個 rank 一致）在 D stream 上、decode 之後補一個 eager 探針 all-reduce（`bs × 2048 × 2 B`，走 D group 的 CA），
  CUDA event 計時，並記錄當下有沒有 prefill 在飛。比較「有 P／沒有 P」兩組的分布，就是 serving 下實際的 D all-reduce 增量（協調者要求的直接量）。
  - 成本：每 200 步 1 次約 10–20 µs，可忽略。
- **共識等待**：記錄 `_agree_done` 回傳 False、但本機已是 True 的次數與持續圈數（＝等另一個 rank 的時間）。
- **mixed 臂也要有同樣的量測**（只量、不改行為）：每 rank 每步 decode 時間（同樣包 decode graph replay）＋同樣每 200 步的 D 探針。
  否則 straggler 和每步時間只有 pdgo 有，分不出是 TP2 本身的代價還是同卡 PD 造成的。mixed 臂的 PYTHONPATH 指一個只載入 `tp2_probe` 的小 hook。

## 2. 改哪些檔

| 檔案 | 內容 |
|--|--|
| `src/pyhook46/make_ph41t.py` | 讀 `src/pyhook41/sitecustomize.py`，做 1.3、1.4 的帶斷言替換，產生 `ph41t.py` |
| `src/pyhook46/tp2_route.py` | 1.1、1.2：thread-local 旗標、router R、包 `initialize_model_parallel`；1.4 的 `_agree_done`／`_shared_now` |
| `src/pyhook46/tp2_probe.py` | 1.5 的埋點、group 使用紀錄（見 3.1） |
| `src/pyhook46/sitecustomize.py` | 依序載入 `tp2_route`、`ph41t.py`、`tp2_probe` |
| `src/pyhook46m/sitecustomize.py` | mixed 臂用：只載入 `tp2_probe`（不改任何行為） |
| `jobs/jsrv46.job.sh` | 由 jsrv45 複製：每臂 2 GPU（`CUDA_VISIBLE_DEVICES` 成對）、`--tp 2`、多 port；臂 `mixed4096`、`pdpriogo…`（PYTHONPATH 指 pyhook46） |
| `results/a0q/packfiles/bwa/pack_mg_p2_*` | P2 的 pack（smoke 一份、正式一份） |

## 3. 怎麼驗證（不死鎖、不錯配、數值正確）

依序做；前一關不過就停下來回報，不送下一關。

### 3.1 0 SU：離線檢查
- 產生器斷言全部命中；`py_compile` 通過。
- 本機用 2 行程 gloo 模擬 router＋共識（不需 GPU）：
  - 兩個執行緒各自設 `_tl.p`，斷言拿到的 group 名稱（含透過舊的按名字引用呼叫 `set_pdmux_status`／`get_tp_group` 的路徑）；
  - 故意讓兩個 rank 的 `ev.query()` 不同，斷言 `_agree_done` 兩邊回傳一樣；
  - **故意讓兩個 rank 的 `done` 在不同圈變成 True**，跑幾千圈，斷言兩邊的共識呼叫次數相同、不卡住。

### 3.2 smoke（2 GPU，約 15 分，≤10 SU）：不死鎖、不錯配
- **group 對應**：每個 rank、每個執行緒，前 N 次 collective 印 `(rank, thread, group.unique_name, op, bytes, backend)`，
  之後每 10 s 印 `(thread, group) → 次數` 的累計表。
  - 判準：prefill worker 執行緒只出現 `pdmux_prefill_tp`；scheduler 執行緒只出現 `tp`。出現交叉 ⇒ 失敗。
  - D 的 all-reduce backend 是 CA，P 的 16 MB 是 pynccl。
- **兩 rank 一致**：每步記錄 `(step_idx, bs, hash(rids))`、每個 prefill batch 記錄 `(job_idx, hash(rids), n_tok)`。
  - 線上：每 100 步在 `tp_cpu_group` 上比對 hash（MIN 對 MAX），不一致立刻印出兩邊的值並中止（smoke 時開）。
  - 離線：兩 rank 的序列逐筆比對，必須完全相同。
- **不死鎖**：`faulthandler.dump_traceback_later` 心跳；有待處理 request 但 60 s 沒有 decode step ⇒ 印所有執行緒堆疊並讓 job 失敗。
  smoke 負載含 prefill 與 decode 重疊的時段（(c) 的長 prompt，rate 讓 P 幾乎一直在飛）。

### 3.3 數值
- TP2 和 TP1 **不會逐位元相同**（all-reduce 的加法順序不同），所以不拿 TP1 當逐 token 的標準答案。
- 做法：同一組 prompt、greedy（temperature 0），低負載，比較輸出 token 序列：
  1. TP2 pdgo 對 TP2 mixed：逐 request 完全相同的比例、第一個分歧位置的分布；
  2. 雜訊基準：TP2 mixed 對 TP2 mixed（同 job 重跑一次）；
  3. 參考：TP2 對 TP1（只報，不當判準）。
- 判準：(1) 的一致比例落在 (2) 的雜訊散布之內（不另挑常數）；而且不能出現亂碼型的分歧（例：分歧後整段重複 token 或空白，這是 group 錯配的典型症狀）。
- ⚠ 這是對協調者原指示（「對照 TP1 輸出逐 token 一致性」）的偏離：TP2 與 TP1 的加法順序不同，逐 token 不可能完全一致，所以改以 TP2 mixed 為對照、TP1 只報。請協調者確認。

### 3.4 正式（P2 判準，協調者 12-06 裁定）
- TP2 pdgo 對 TP2 mixed：(a)(c) 的 goodput（v1 @90／@99、deadline k=3）、TPOT／ITL 分布。
- 1.5 的現場量測：D all-reduce 有 P／沒有 P 的增量；各 rank 每步時間差（straggler）；共識等待。
- 每步時間的分母就是這次 TP2 實測（不再用 P1 的換算）。
- 預期與判讀條件在設計核准後、送正式 job 之前補登記到 MULTIGPU_PLAN。

## 4. 已知風險

- router 用 `__getattribute__` 代理：若有程式做 `type(g) is GroupCoordinator` 或依物件身分比較，可能會走錯。smoke 的 group 對應表會抓到。
- 共識讓 merge 晚到「兩個 rank 都完成」那一圈：等於把較慢 rank 的 prefill 完成時間加到兩邊。這本身就是 G2 的代價，會被 1.5 的共識等待量到。
- `VP_PDMUX_LAYOUT` 走 `vp_gc_streams`（不吃 device_id，用當下 context 的裝置）。每個 rank 的行程只綁一張卡，應該沒事；smoke 開 `VP_PDMUX_SMIDS=1` 確認兩個 rank 都切成 68／64。
- 記憶體：多一份 P group 的 CA buffer（約 8 MB×2）與 P 的 pynccl buffer，可忽略。

---

## 5. 核准後的實作補充與四關過關條件（12-06 協調者核准；預先登記，送 job 前寫下）

協調者核准設計，並要求：(1) 每圈共識與 rank 0 時間廣播的成本要量（每圈 µs、佔 decode step 比例），和 mixed 對照；
(2) 四關各自先寫過關條件，任一關不過就停並回報。數值對照照 §3.3：以「TP2 mixed 自身重跑的差異範圍」為判準，TP1 只報。

**實作與設計的差異（照實寫）**
- 不另做 pyhook46m：pyhook46 對 mixed 臂是惰性的（沒有 `--enable-pdmux` ⇒ 不裝 router、loop 不會被呼叫、不做任何共識呼叫），只跑量測。兩臂同一個 hook，量測完全對稱。
- 共識原語實作為 `tp2_route.tick / agree / agree_min / now / stamp / t0`；產生器 `make_ph41t.py` 共 17 個替換點（S1–S12），全部斷言命中一次。
  - S3（deferred free）：兩個 rank 先各自算「已完成的前綴長度」，取 MIN，兩邊都釋放同樣的數量。
  - S11：decode yield 旋鈕（`VP_PF_YIELD_K／PWR_W／PAUSE`）和非 overlap 的 decoupled loop 在 tp>1 時直接拒絕啟動（決策依賴本機計數或功率，這版不涵蓋；pdgo 組態都沒用到）。
- rank check 每個 scheduler 執行緒 batch 都算一次 crc（rids、輸出長度、最後一個 token），兩臂都算，CPU 成本對稱；其 gloo 比對每 100 batch 一次，時間另計，不算進共識成本。
- D 探針每 200 步一次，兩臂都做（mixed 的探針就是「沒有 P 同時跑」的基準）。
- 成本報告（每 30 s 一筆，`<arm>.r<rank>.agree.jsonl`）：每圈共識 µs 的 p50／p90／平均、每圈呼叫數、每個 decode step 分攤的共識 µs、佔平均 decode step 間隔的比例。mixed 沒有共識呼叫，對照的是兩臂的 decode step 間隔與 TPOT。

### 第 1 關（0 SU，CPU）：離線檢查 —— 過關條件
1. `make_ph41t.py` 17 個替換點全部斷言通過；`ph41t.py`、`tp2_route.py`、`tp2_probe.py`、`sitecustomize.py` 都能編譯。
2. `sim_gate1.py`（真 sglang `parallel_state`、gloo 2 行程）全部 PASS：
   - A：patch 之前就按名字取得的 `set_pdmux_status`／`get_tp_group`，在 P 執行緒回 P group、在 D 執行緒回 D group；全域 `_ENABLE_PDMUX_P_TP` 一直是 False。
   - B：`_TP`、`_ATTN_TP`、`_MOE_TP`、`_MOE_EP` 都換成 router；`isinstance(router, GroupCoordinator)`；兩個執行緒同時透過 `get_moe_tp_group()` 拿到各自的 group。
   - C：3 個 seed、各 3000 圈，兩個 rank 的「完成」在不同圈翻轉：決策序列完全相同、共識呼叫次數相同、沒有卡住。
- 每圈共識成本在登入節點 CPU 上的數字只當資訊。

### 第 2 關（smoke，2 GPU，(c) 一個 rate）—— 過關條件（全部要成立）
臂：TP2 `mixed4096_p256`、TP2 pdgo（`pdpriogo_p256_v3_kE_kL_kI_kV4096_kO_kX4_kC`）；階段 warm 64、solo 16、r3.5 × 300 request。
1. 兩臂都 healthy；所有 bench rc＝0，完成數＝送出數。
2. server log 沒有 `Traceback`、`HANG`、`RANK MISMATCH`、`FLAG:`、`CROSS`。
3. pdgo 兩個 rank 都印出「router installed: ['_TP', '_ATTN_TP', '_MOE_TP', '_MOE_EP']」；mixed 印「router not installed」。
4. group 使用表（pdgo）：
   - `worker` 執行緒的每一筆都是 P flag 1 ＋ `pdmux_prefill_tp`；
   - `main` 執行緒是 P flag 0 ＋ `tp`，唯一例外是 prefill graph capture（P flag 1 ＋ `pdmux_prefill_tp`、capturing）；
   - `tp` 上 ≤1 MB 的 all-reduce 走 CA（`ca`）；`pdmux_prefill_tp` 上 >8 MB 的走 pynccl。
5. rank check：每個 rank ≥10 次比對、0 次不一致；離線：兩個 rank 的 `steps.csv`（`dec` 列的 idx、bs）和 `pf.csv`（bs、crc）序列完全相同。
6. prefill graph 有被用到（`[vp_pgraph] prefill calls: graph N`，N>0）；兩個 rank 的 green ctx 都是 68／64。
7. flashinfer allreduce fusion 沒開（`server_info` 的 `enable_flashinfer_allreduce_fusion` 為 false 或不存在），否則 group 使用表看不到那條路徑。
- 只報不判：每圈共識成本與佔比、兩臂 decode step 時間、探針。

### 第 3 關（數值，2 GPU）—— 過關條件
臂：TP2 mixed、TP2 mixed 重跑（`_r2`）、TP2 pdgo、TP1 mixed（`_t1`，只報）；(a) r4 × 300 request，`KEEPTEXT=1`；每臂同一組 prompt（同 slice、同 seed、greedy）。
- 指標：逐 request 輸出文字完全相同的比例 f。
- 過關：f(pdgo, mixed) 與 f(pdgo, mixed_r2) 都 ≥ f(mixed, mixed_r2) − 1.96·√(f(1−f)/n)（雜訊基準的 95% 二項區間下緣，n＝300）；
  而且 pdgo 的退化輸出數（文字的 zlib 壓縮比 <0.15，代表大段重複）≤ 兩個 mixed 臂中較多的那個。
- 只報：TP2 對 TP1 的 f、第一個分歧位置的分布。

### 第 4 關（正式，(a)(c)）—— 有效條件與預期
臂與 GPU：一個 4 GPU job，兩個 TP2 槽位同時跑：GPU 0–1 跑 TP2 mixed、GPU 2–3 跑 TP2 pdgo，各自依序做 (a) 再做 (c)。
- rate：(a) 8 12 16 20 24 28 32，(c) 2 3 4 5 6 7 8；每個 rate 用自己不重疊的 prompt slice（TEXTPOOL），(a) 1000、(c) 600 request。
- 計分：`score_multi.py` v1 @90／@99、deadline k=3；SLO 取 TP2 mixed 自己的 solo（規則同 TP1）。
- **有效條件**（不成立就整趟作廢、回報）：所有階段完成；第 2 關的第 2、4、5 條在整趟都成立；每個場景 pdgo 每個 rank 的探針「有 P 在跑」與「沒有 P 在跑」各 ≥30 筆。
- **預期**（判讀用，不是過關條件）：
  - E5：serving 中 D all-reduce 的探針增量（有 P − 沒 P 的 p50）≤ microbench 最差值 +14.5 µs。
  - E6：每個 decode step 分攤的共識成本 ≤ 平均 decode step 間隔的 2%。
  - E7：兩個 rank 同一步的 GPU 時間差 p50 ≤ 該步時間的 5%。
  - E8：方向和 TP1 一樣，(a) mixed 的 goodput 高於 pdgo、(c) pdgo 高於 mixed（TP1 v1 @90：(a) 15.72 對 12.97，(c) 3.15 對 3.58）。

## §6 第 2 關結果（smoke 976964，2026-12-06）—— **FAIL，停在這裡**

job 976964（25a-hgpn013，2 GPU，billing 10，15:07 → 約 12.6 SU）。結果：`results/mg/p2s_976964/`；檢查器 `src/pd/mg_gate2.py` 輸出 `GATE2 FAIL 6 failed`。

### 實質失敗（不是登記問題）
- **第 2 條：pdgo 在 r3.5 中途 `RANK MISMATCH at scheduler batch 12200`**（兩個 rank 同時印，crc min 347387635／max 2584070580）。
  在這之前有 121 次比對全部一致（≤ batch 12100），所以分歧發生在 batch 12100–12200 之間。`VP_TP2_CHECK_EXIT=1` 讓 server 自己退出，
  r3.5 的 bench 因此 connection refused、rc=1（第 1 條的失敗是這條的後果）。mixed 的 133 次比對全部一致。
- 【未定】這是真的 rank 分歧（兩個 rank 的 token 或批次成員不同），還是探針本身的競態，**目前的資料分不出來**：
  - 離線 `steps.csv`（12143 行）與 `pf.csv`（221 行）兩 rank 一致，但 `os._exit(9)` 不會 flush CSV 緩衝，最後那段（正好是分歧所在）很可能沒寫進去，所以這個一致**不能**當作沒分歧的證據。
  - crc 混了「批次成員（rid）」與「token（len、最後一個 token）」兩種資訊，看不出是哪一種先分歧。

### 登記錯誤與探針覆蓋缺口（照實記，不改已登記條件）
- **第 3 條**：router 別名是 `['_TP', '_ATTN_TP', '_MOE_TP']`。ep=1 時 `_MOE_EP` 不是 `_TP`，本來就不該被別名；登記寫 4 個名字是我的錯。實質意圖（所有 `_TP` 別名都轉向）成立。
- **第 6 條**：pdgo 臂帶 `VP_PDMUX_PRIO`，這個模式**沒有 SM 分區**（全 GPU stream＋priority；pyhook41 第 1180 行註解；TP1 的 976632 也是 132/132）。
  登記的「green ctx 68／64」是錯的前提；P1b→P2 推論裡引用「P68/D64」的地方要一併修正（P1b 的機制結論本身是在 microbench 裡用 green ctx 量的，與此無關，但「D 分區 ≥32 SM」這條 P2 建議在 PRIO 模式下沒有對應物）。
- **第 4 條（a）**：main 執行緒出現 P flag 1＋`pdmux_prefill_tp`、capturing False 的呼叫。cap0 計數剛好是 cap1 的 2 倍（6256 對 3128），符合「prefill graph capture 前的 warm-up 也在 capture wrapper 裡」，最後一張表與第一張表相同（沒有在服務中增加）。屬於登記時沒把 warm-up 算進例外。
- **第 4 條（b）**：`pdmux_prefill_tp` 上 >8 MB 的 all-reduce 有兩種路徑：in-place（pynccl）2328 次 capture 與 `ca` 776 次 capture。
  比例推得出 2304–4096 token 這 8 個尺寸走 CA，也就是**服務用的 4096 chunk 落在 CA 上**；設計文件「P 大訊息走 pynccl」在這個工作點不成立（【推論】，待確認 CA max size 設定）。
- **探針覆蓋缺口**：group 使用表只看得到 Python 層的呼叫。服務中的 decode 與 prefill 都是 CUDA graph replay，wrapper 看不到；
  而且 **decode graph capture 的 all-reduce 一筆都沒有出現**（mixed 也一樣：tp ≤1 MB 只有 60–62 次，正好是探針自己的呼叫）。
  所以第 4 條「D 側全部走 tp/ca、cross 0」實際上只驗到探針自己，**不能**當作 D 側路由正確的證據。

### 只報不判
| 量 | TP2 mixed | TP2 pdgo |
|---|---|---|
| warm 64：output tok/s／TPOT p50／P99 ITL | 1701.0／22.77 ms／56.98 ms | 1544.9／18.31 ms／28.73 ms |
| solo 16：TTFT p50／TPOT p50 | 114.49／3.74 ms | 114.46／3.76 ms |
| r3.5：output tok/s／TTFT／TPOT／P99 ITL | 888.8／148.9／9.08／53.15 ms | 中斷（mismatch） |
| decode step GPU 時間 p50（steps.csv） | 4.6 ms | 5.2 ms |
| D 探針 all-reduce p50（沒 P／有 P） | 6.8–7.1 µs／（n=0） | 6.9–7.0 µs／10.3–10.6 µs（n=5，太少） |

- **每圈共識成本（協調者要求 1）**：兩種口徑差很多，先都列出。
  - server 自己在負載窗內的統計（cost 行，r3.5 中段）：每圈 2.6–2.7 次 gloo 呼叫，每 decode step 分攤 **534–738 µs**，約為平均 iter 牆鐘（6.97–7.47 ms）的 **7.7–9.9%**（r0 較低、r1 較高）；agree p50 285–386 µs、p90 0.78–1.06 ms。
  - 檢查器的全程統計：117,576 圈對 12,143 個 decode step（大部分是等 P 時的空轉圈），每 decode step 2.7–3.6 ms、43–60%；這個口徑把空轉圈算進來，偏高，**以負載窗口徑為準**。
  - mixed 不需要這些呼叫（0）。不論哪個口徑都**已經超過預期 E6（≤2%）**。【已證】gloo 單次呼叫 p50 約 0.3 ms 是主要來源。
  - rank check 本身（每 100 批一次）：每次約 0.2 ms，總共 18–27 ms，可忽略。

### 建議的下一步（**未投遞，等裁定**）
1. 修探針後重跑 gate 2 smoke（同組態，≤40 分，最壞約 33 SU）：
   - crc 拆成「成員流（forward mode＋rid 序列）」與「token 流（len＋最後 token）」兩條，分別比對；
   - 每個 rank 保留最近 100 批的明細環形緩衝，mismatch 時先 dump 再退出；CSV 改成每行 flush；
   - 補 decode graph capture 的 all-reduce 覆蓋（查它走哪條路徑沒經過被包的方法），並在 capture 時記錄 CA 通訊物件的 id，確認 D／P 用的是不同的 CA buffer。
2. 共識成本 7.7–9.9% 本身就是 TP2 同卡 PD 的大額固有開銷；若要降，方向是減少每圈呼叫次數（把一圈內的多個 agree 合成一次 all-reduce）或改用 GPU 端／共享記憶體旗標——屬於設計變更，需另外核准。

## §7 設計：每圈最多一次共識（0 SU，協調者 12-06 裁定 2）

**現況**（ph41t，第 2 關 976964）：一圈裡有 1 次 `tick()`（rank0 時間）＋視情況 0–3 次 `agree()`／`agree_min()`
（`flush_deferred` 的可釋放數、pipe 交接、mid_q、merge），每次都是一次獨立的 gloo all-reduce；負載窗每圈 2.6–2.7 次、
每 decode step 分攤 537–699 µs（7.4–9.7%）。單次 gloo 呼叫約 110 µs，次數是主因。

**改法（簡化，不加規則）**：把「這一圈要用到的非同步就緒資訊」在圈頭一次收齊，打包成一個 float64 向量做**一次** gloo MIN，
之後這一圈的所有決策都讀這份共識快照，不再各自呼叫。

1. 向量內容（固定長度，兩個 rank 版面相同）：
   - `t`：rank0 放 `perf_counter()`，其他 rank 放 +inf → MIN 後就是 rank0 時間（取代 `tick()`）。
   - `job_done`：in-flight prefill 的 `done.is_set() and ("err" in job or ev.query())`，沒有 job 時放 0。
   - `job_gpu`：in-flight 那個 job 的 `ev.query()`（pipe 條件用）。
   - `mid_ready`：`mid_q[0]["ev"].query()`，沒有時放 0。
   - `dfr_n`：`flush_deferred` 的本地可釋放前綴長度（MIN 就是兩邊都可釋放的數量）。
   布林以 1.0／0.0 表示，MIN＝AND。
2. 決策點改讀快照：`agree(X)` 換成「把 X 裡的非同步讀取換成快照欄位、其餘的確定性條件照本地算」。
   確定性條件（`job is not None`、`chunked_req`、`waiting_queue` 內容、`pd_pipe` 等）本來就由已同步的歷史決定，
   兩個 rank 本地算出來一定相同，不需要再共識。
3. 語意差別：一個事件如果在圈頭之後才完成，要到下一圈才會被看到（最多晚一圈，約一個 decode step）。
   這和現在「每個決策點各自查詢」相比只是把觀察時間統一提前到圈頭，**不改決策規則本身**。
   同一圈內被本圈動作改變的狀態（例如本圈剛 merge 完、本圈剛啟動新 job），快照裡對應欄位在這一圈內不再使用
   （新 job 的就緒等下一圈再看）。
4. `force`（關機、flush 全部）路徑照舊不共識（兩邊都是同一個確定性觸發）。
5. 成本預期【推論】：每圈 1 次呼叫，負載窗每 decode step 約 0.11–0.15 ms，約 1.5–2.5%（現在 7.4–9.7%）。
   如果還是超過 E6（≤2%），下一步是把傳輸從 gloo（TCP）換成同節點共享記憶體交換（SGLang 自帶 `shm_broadcast`），
   這屬於傳輸層替換，到時另外提。
6. 驗證：沿用第 1 關的 2 行程 gloo 模擬（sim_gate1 C：3 個 seed、兩 rank 決策序列與呼叫次數完全相同），
   外加檢查每圈呼叫次數恆為 1。

**排程**：照裁定，先用第 8 節的探針 v2 單獨找分歧點。若分歧點正好落在共識缺漏上（例如某個未共識的非同步讀取），
合併版和修正一起上同一趟 smoke；否則先單獨修分歧，下一趟再上合併版，分開歸因。

【已查，0 SU】ph41t 中還沒共識的非同步讀取：`_pre_done = _ev0.query()`（第 748 行）只影響 `reuse_done` 計數，
不進決策；第 361、1018–1028 行在 tp>1 已被 `forbid_tp` 擋掉。所以目前**沒有已知**未共識、會影響決策的讀取。

## §8 第 2 關重跑（探針 v2）—— 重新登記的過關條件（投遞前寫下）

改動只有探針（`src/pyhook46/tp2_probe.py` v2、`sitecustomize.py` 多掛一個 hook），排程碼 ph41t、tp2_route 不變。
遠端放在 `pyhook46v2/`（976964 用的 `pyhook46/` 保留不動），job `jobs/mg_p2s2.job.sh`（TAG mgs2，其餘同 mg_p2s）。

探針 v2 新增：
- rank check 拆兩條流：成員（forward mode＋rid 順序）與 token（每個 request 的輸出長度＋最後 token），各自比對；
- 每個 rank 保留最近 200 批主執行緒批次與 200 批 prefill worker 批次的明細（rid、輸出長度、最後 token、extend 長度、
  waiting queue 前 16 個 rid、可用 KV、prefill in-flight、共識圈數與呼叫數、decode 步序、D cpu_group 呼叫累計數），
  不一致時兩個 rank 都寫出 `<arm>.r<k>.mism.json` 再退出；
- CSV 改成逐行寫出；
- 通訊器層級（CA `custom_all_reduce`、pynccl `all_reduce`／`outplace_all_reduce`）也計數，每個通訊器對應到擁有它的 group；
- `torch.distributed` 在 D／P 的 cpu_group 上的呼叫依執行緒計數；非主執行緒碰 D 的 cpu_group 是 `CPU CROSS`。

過關條件（第 5 節的 1–7 條，依 §6 的登記錯誤修正；**修正只放寬已證明是登記錯誤的部分，新增的覆蓋檢查是收緊**）：
1. 同第 5 節。
2. 同第 5 節（`CROSS` 也涵蓋 `CPU CROSS` 與通訊器層級的 CROSS）。
3. pdgo 兩個 rank 都是 `['_TP', '_ATTN_TP', '_MOE_TP']`（ep=1 時 `_MOE_EP` 不是 `_TP`）；mixed 印「router not installed」。
4. - worker 執行緒每一筆（含通訊器層級）都是 P flag 1＋prefill group；
   - main 執行緒帶 P flag 的呼叫只能在 prefill group 上，且從第一張到最後一張使用表都不變（只出現在 capture 與其 warm-up，服務中不增加）；
   - **新增**：兩個 rank 都看得到 decode graph capture 的通訊器層級呼叫（main、P flag 0、擁有者 `tp:0`、capturing True）；
   - **新增**：通訊器層級看得到 prefill worker 的呼叫；
   - decode group ≤1 MB all-reduce 走 `ca`；prefill group 大訊息的路徑只報不判。
5. 同第 5 節（成員流與 token 流都 0 次不一致）。
6. prefill graph 有用到；green ctx 只報不判（PRIO 模式沒有 SM 分區）。
7. 同第 5 節。

只報：共識成本（負載窗口徑：每圈 ≤2 iter／decode step 的視窗）、兩臂 decode step 時間、D 探針。
**若再出現 mismatch**：讀兩個 rank 的 `mism.json`，找第一個成員或 token 不同的批次，對照該批前後的 merge（rid 首次出現在主執行緒批次）、
KV 釋放（可用 KV）、adaptive chunk（extend 長度）、aging（waiting queue 順序），定位是哪一個排程決定先分歧；照規則停下回報。

## §9 第 2 關重跑結果（探針 v2，job 977037，2026-12-06）—— **FAIL 1 條（覆蓋檢查），停下回報**

job 977037（2 GPU，billing 10，11:08 → 約 9.3 SU）。結果 `results/mg/p2s2_977037/`；`mg_gate2.py` v2：`GATE2 FAIL 1 failed`。

- **過**：第 1 條（兩臂所有階段 rc=0、完成數＝送出數，pdgo r3.5 300／300）；第 2 條（0 Traceback／HANG／RANK MISMATCH／FLAG／CROSS，
  含通訊器層級與 CPU group）；第 3 條；第 4 條的執行緒／旗標／group 一致性（50 種組合，0 錯）、main 帶 P 旗標的項目從第 1 到第 9 張表都不變、
  worker 在通訊器層級可見（P group 的 CA）、decode group ≤1 MB 走 CA；第 5 條（pdgo 每 rank 176 次、mixed 132 次比對，**成員流與 token 流都 0 不一致**；
  decode step 17629 行、prefill worker 批次 319 行兩 rank 完全相同）；第 6 條（prefill graph 有用）；第 7 條。
- **不過：第 4 條新增的覆蓋檢查——decode graph capture 的 collective 在通訊器層級仍然看不到**（mixed 也一樣）。
  兩個臂裡 `tp:0` 上被看到的只有：piecewise prefill graph 的 capture／warm-up（mixed）、D 探針本身（pdgo 88 次＝72＋16 筆探針），
  以及 1 次無主 pynccl 呼叫。也就是 decode graph capture（36 個 bs）期間，`GroupCoordinator` 的 6 個方法與 `CustomAllReduceV2.custom_all_reduce`、
  `PyNcclCommunicator.all_reduce／outplace_all_reduce` **一次都沒被呼叫**。沒有 `rec failed`；`enable_torch_compile`＝false、flashinfer allreduce fusion＝false；
  `_can_use_flashinfer_allreduce` 需要 `_ENABLE_FLASHINFER_ALLREDUCE_ONLY` 才會走（未確認是否開啟）。【未定】decode 的 all-reduce 走的是哪條路徑。
- 這條不過的意義：服務中的 pdgo 沒有任何異常（無 mismatch、無 hang、無 cross），但我們**還不能證明** decode graph 裡的 all-reduce 用的是 D group 的通訊資源
  （P 執行緒那邊已證實只用 P group 的 CA／pynccl）。這是第 4 關前必須補上的證據。
- 976964 的 RANK MISMATCH **這趟沒有重現**（176 次比對都一致），所以 `mism.json` 沒產生；分歧點仍未定位。不能把「沒重現」當成「已解決」。

只報：
| 量 | TP2 mixed | TP2 pdgo |
|---|---|---|
| warm 64：output tok/s／TPOT p50／P99 ITL | 1707.7／22.72／57.05 ms | 1554.6／18.19／27.72 ms |
| solo 16：TTFT／TPOT | 116.12／3.74 ms | 110.51／3.76 ms |
| r3.5：output tok/s／TTFT／TPOT／P99 ITL | 888.8／147.9／9.05／52.82 ms | 888.9／161.8／7.48／21.02 ms |
| decode step GPU p50 | 4.6 ms | 5.2 ms |
| D 探針 p50（沒 P／有 P） | 6.8–7.5 µs／— | 7.1 µs／11.8–12.7 µs（n=16） |
| 共識成本（負載窗） | 0 | 515–646 µs／decode step，7.5–9.4% |

建議下一步（**未投遞，等裁定**）：
1. 0 SU：讀 SGLang decode graph capture 路徑（DecodeCudaGraphRunner.capture → model forward → Qwen3MoE 的 attention／MoE 輸出歸約），找出不經被包方法的那條。
2. 若讀碼找不到：一趟診斷 job（2 GPU，只啟動到 decode capture 結束就退出，約 5 分鐘、約 4 SU），在 capture 期間用 `sys.setprofile` 記錄所有名稱含
   `reduce`／`all_gather` 的 Python 呼叫與其所屬模組，直接定位。
3. 找到後把該路徑加入通訊器層級計數，重跑本關（同 mg_p2s2，最壞約 33 SU）。976964 的分歧在這一趟一併繼續監看（ring dump 已就位）。
4. 共識合併版（§7）照裁定等分歧點定位後再決定是否同趟上。

## §10 找到 decode all-reduce 的路徑：FlashInfer AllReduce Fusion 被自動開啟（0 SU 讀碼，2026-12-06）

【已證】兩趟（976964、977037）兩臂的 server log 都有：
`Auto-enabling FlashInfer AllReduce Fusion on SM90/SM10X for Qwen3MoeForCausalLM` 與
`FlashInfer AllReduce Fusion enabled and workspace initialized: backend=trtllm, rank=k, world_size=2, max_token_num=2048, hidden_dim=2048`。
`server_info` 裡的 `enable_flashinfer_allreduce_fusion` 仍是 false（`flashinfer_allreduce_fusion_backend`＝"auto"），
所以**第 7 條原本檢查的是錯的欄位，兩趟都誤判為通過**。這是我的登記／檢查錯誤；檢查器已改成讀 log，兩趟回溯都判 FAIL。

機制（讀 SGLang 0.5.19 原始碼）：
- `layers/communicator.py`：token 數 ≤2048（`FUSE_ALLREDUCE_MAX_BATCH_SIZE`）時，層間 all-reduce 走 `input_layernorm.forward_with_allreduce_fusion`
  （fused AR＋RMSNorm），**不經過** `GroupCoordinator` 的任何方法，也不經過 CA／pynccl 通訊器 → 探針看不到 decode 的 all-reduce（解釋了 §9 的覆蓋缺口，
  以及 prefill graph ≤2048 token 的尺寸在 GC 層只出現約 2 次的現象）。
- `layers/flashinfer_comm_fusion.py` `_get_workspace_manager(use_attn_tp_group)`：workspace 依「角色」（attention／MoE）取一份**行程全域**的 buffer，
  **不看執行緒、也不看 group**。router（缺口 B）只改了 `get_tp_group()` 系列，碰不到這條。

後果【推論，強】：pdgo 下 P 執行緒的短 prefill（≤2048 token：adaptive chunk 的短 prompt、prefill graph 的小尺寸）與 D 執行緒的 decode
**同時使用同一份 trtllm all-reduce workspace**，跨 GPU 的 one-shot/two-shot 同步旗標與資料 buffer 會互相踩到。
這能直接解釋 976964 的 RANK MISMATCH（某一步的歸約結果錯 → 兩個 rank 取到不同 token）；977037 沒重現只代表那趟沒撞上，
也可能有**沒造成 token 分歧但數值已經錯**的情況（第 3 關的文字比對會看到）。

修正提案（簡單、對稱、無新常數；**未實作，等裁定**）：
- 兩臂都加 `--enforce-disable-flashinfer-allreduce-fusion`（SGLang 現成參數），all-reduce 全部回到 `GroupCoordinator` → router 管得到、探針看得到。
  代價：兩臂 decode 都改走 CA 非融合（多一個 RMSNorm kernel），mixed 與 pdgo 同時受影響，比較仍公平；TP2 絕對數字會和自動融合時不同，要註明。
- 不採用「給 P group 另建一份 workspace」：要改 SGLang 的資源管理與 router，屬新機制。
- 第 7 條改為「兩臂 log 都沒有 `FlashInfer AllReduce Fusion enabled`」，然後重跑第 2 關（同 mg_p2s2＋上述參數，最壞約 33 SU）；
  若 976964 型的 mismatch 從此不再出現且覆蓋檢查通過，才進第 3 關。

## §11 協調者裁定（12-06）與第 2 關重跑 2 的登記

裁定：兩臂都加 `--enforce-disable-flashinfer-allreduce-fusion`（共用 workspace 是正確性風險，兩臂同關保持公平）。
過第 2 關 → 照計畫進第 3 關（數值對照）→ 再下一趟上 §7 單次共識版。任何一關不過就停下回報。

**待辦（記錄，不在本階段做）：替 P group 另建 FlashInfer AR fusion workspace。** 這是 TP2 同卡 PD 要拿回融合收益的前提：
fusion 的 workspace 是行程全域、依角色取用（§10），P 與 D 兩個執行緒要各有一份（或 P 一律不走 fusion、只有 D 走），且要讓 router 決定用哪份。
正式量測（第 4 關）時順便跑一個「TP2 mixed＋fusion（預設自動開啟）」參考臂，量 fusion 開／關對 mixed 的影響，用來估這個待辦的價值。
目前已有的參考：fusion 開（976964／977037）的 TP2 mixed r3.5 為 888.8 tok/s、TPOT 9.05–9.08 ms、P99 ITL 52.8–53.2 ms；關閉後的數字由本趟提供。

實作：`jsrv46.job.sh` 新增 `SRV_XARGS`（附加到每個臂的 server 參數），`jobs/mg_p2s3.job.sh`（TAG mgs3）＝mg_p2s2＋`SRV_XARGS="--enforce-disable-flashinfer-allreduce-fusion"`；
第 3 關的 `mg_p2n.job.sh` 同樣加上，並改用 `pyhook46v2`。

**過關條件**＝§8 的 1–7 條，其中第 7 條改為：兩臂 log 都**沒有** `FlashInfer AllReduce Fusion enabled`（並應出現 `forcibly disabled`）。
加上這個參數後，§8 第 4 條的「decode graph capture 的通訊器層級呼叫可見」應該成立；若仍不成立，代表還有別的旁路，停下回報。

## §12 第 2 關重跑 2（fusion 關閉，job 977065）—— **FAIL：RANK MISMATCH 重現，ring dump 定位到 logits all-gather**

job 977065（billing 10，11:02 → 約 9.2 SU）。結果 `results/mg/p2s3_977065/`（含兩個 rank 的 `mism.json`）。`mg_gate2.py`：FAIL 2 條（第 1、2 條）。
- 已解決的部分：fusion 已確實關閉（log `forcibly disabled`）；**第 4 條覆蓋檢查這次通過**（decode graph capture 的 collective 在通訊器層級可見、擁有者 `tp:0`、P flag 0），第 7 條通過。
- **pdgo r3.5 中途 `RANK MISMATCH at scheduler batch 12100: membership same, tokens DIFF`**。

### ring dump 分析【已證】
- 第一個不一致的主執行緒批次是 **12010**（decode，兩 rank 的 `iters`、`calls`、`dec_idx`、D cpu_group 呼叫數、可用 KV 全部相同 → 排程完全同步）。
- 8 個 request 中只有 1 個不同：rid `49d7…`，輸出長度 1（剛 merge 進來的第一個 token），**rank0 的第一個 token＝12、rank1＝264**。
  這個 token 是 prefill（worker 批次 11998，單一 request）產生的。
- 之後的 token 兩 rank 相同（16、14、17、…）。這符合 TP 的行為：decode 時兩個 rank 的 logits 經 all-reduce／all-gather 後必然相同，
  所以「第一個 token 不同」不會傳成後續 token 不同，但兩個 rank 餵進 embedding 的 token 不同，模型狀態已經錯了。
- 所以不是合併時機、KV 釋放、adaptive chunk、aging 這類排程決定（成員流相同、排程計數相同），而是 **prefill 那一步產生的 token 在兩個 rank 不同**。

### 機制（讀 SGLang 原始碼）【已證路徑，因果為強推論】
- `layers/logits_processor.py`：TP 的 logits all-gather 走 `self._logits_gatherer`＝`triton_symm_mem_ag.MultimemAllGatherer`。
  它在第一次 eager 呼叫時用**當時的** `get_tp_group().device_group` 建一份 symmetric-memory buffer，**之後整個行程共用**；
  單節點時一律啟用，沒有開關。docstring 明寫 `skip_entry_sync=True` 只有在「兩次呼叫之間有跨 rank 同步」時才安全。
- prefill 只 gather 每個 request 最後一個位置的 logits（列數＝request 數，遠小於 max_tokens），所以 P 執行緒的 prefill 也走這個 multimem 路徑，
  和 D 執行緒的 decode **同時寫同一份 symmetric buffer**，而且 entry sync 被跳過 → gather 回來的 logits 錯 → 兩 rank argmax 不同。
- 這和 §10 是同一類問題：**router 只管 `GroupCoordinator`，SGLang 裡還有在初始化時綁定、行程全域的通訊資源**。
  已查過的其他候選：sampler 的 `tp_sync_group`（init 時綁 D，只有 `SYNC_TOKEN_IDS_ACROSS_TP` 或 grammar 時才用，本組態不用）；
  fused MoE 層每次呼叫都取 `get_tp_group()`（經 router，沒問題）。

### 修正提案（**未實作，等裁定**）
- **A（建議）**：pyhook46 包 `MultimemAllGatherer.__call__`，P 執行緒（`is_p()`）直接走它自己的 NCCL fallback
  `tensor_model_parallel_all_gather(x, dim=-1)`（經 router → P group）；D 執行緒照舊。mixed 沒有 P 執行緒，完全不受影響。
  這是 SGLang 自帶的 fallback，不是新機制；成本是 prefill 的 logits gather 改走 NCCL（每次 prefill 一次、資料很小）。
- B：兩臂都停用 multimem gatherer（和 fusion 的處理一樣對稱）。SGLang 沒有開關，要 monkeypatch，且會讓 mixed 的 decode 也變慢；不建議。
- 同理，fusion 也可以用 A 的方式只讓 P 執行緒不走 fusion、D 照舊（拿回 D 的融合收益），可在之後評估取代 §11 的「兩臂都關」。
- 探針補一條：`MultimemAllGatherer.__call__` 與 fusion 入口也依執行緒計數，P 執行緒走到就是 CROSS（防止日後再有同類旁路）。
- 修完重跑第 2 關（同 mg_p2s3，最壞約 33 SU）。

只報：r3.5 mixed 888.8 tok/s、TTFT 147.1、TPOT 9.04、P99 ITL 52.35 ms（fusion 關閉，與開啟時 888.8／147.9／9.05／52.82 幾乎相同）。
共識成本負載窗 5.6–7.3%（只有 1 個負載視窗，樣本少）。

## §13 系統性盤點：繞過 router 的通訊資源（0 SU，協調者 12-06 裁定）

範圍：本機 SGLang 0.5.19（nano4 venv）`sglang/srt` 全部 `.py`；先用關鍵字粗篩（symm_mem／multimem／rendezvous／CustomAllreduce(V2)／QuickAllReduce／
mscclpp／DeepEP／all_to_all／workspace／IPC buffer／`device_group`／`cpu_group`／`tp_sync_group`／init 時存成屬性或模組變數的 group 引用），
再逐一讀 Qwen3-MoE TP2 實際會走到的檔案（qwen3_moe、linear、vocab embedding、layernorm、communicator、logits_processor、sampler、fused MoE、topk、
standard dispatcher、fp8、dp_attention、communication_op、parallel_state、tp_worker、model_runner、scheduler、兩個 graph runner、multiplex）。
「P 會不會走到」依本組態的 server_info 判定（dp attention／dp lm head／tp lm head a2a／symm mem／mscclpp／torch symm mem 都關，
`moe_a2a_backend`＝none，`speculative_algorithm`＝null）。

| # | 資源 | 建在哪 | 呼叫點 | P 執行緒會走到？ | 處理 |
|---|---|---|---|---|---|
| 1 | GroupCoordinator 內的 CA（CustomAllReduceV2）、pynccl、QR、torch symm mem、mscclpp 通訊器 | 每個 group 各一份（`GroupCoordinator.__init__`） | `all_reduce`／`_all_reduce_out_place`／`_in_place`、custom op 依 group 名稱查表 | 會 | router 轉 P group（已證：977037 通訊器層級 P 只用 P 的 CA／pynccl）；探針通訊器層級 CROSS（v2） |
| 2 | **FlashInfer AR fusion workspace**（trtllm，attn／moe 各一份） | 行程全域，`_get_workspace_manager` 依角色取 | communicator 4 處 `apply_flashinfer_allreduce_fusion`、layernorm `forward_with_allreduce_fusion`、`flashinfer_allreduce` | 會（≤2048 token） | **兩臂都關**（§11）；探針包 `_get_workspace_manager`，P 或 worker 呼叫＝SHARED CROSS |
| 3 | **MultimemAllGatherer**（logits all-gather 的 symmetric buffer，跳過 entry sync） | 每個 LogitsProcessor 一份，第一次 eager 呼叫時用當下的 TP group 建 | `logits_processor` 的 `_logits_gatherer(logits)` | 會（prefill 只 gather 最後位置，必進快路徑） | **P 走 SGLang 自帶 fallback `tensor_model_parallel_all_gather`**（經 router → P group），D 照舊；探針包 `all_gather_inner`，P 或 worker 進到＝SHARED CROSS |
| 4 | sampler `tp_sync_group` | init 時綁 D 的 device_group | `_sync_token_ids_across_tp` | 不會（只有 `SYNC_TOKEN_IDS_ACROSS_TP` 或 grammar 才用；本組態沒有） | 不適用；探針計數，且 `torch.distributed` 在 D／P device_group 的呼叫依執行緒計數，worker 或 P flag 碰 D＝CPU CROSS |
| 5 | scheduler 的 `tp_group`／`tp_cpu_group`／`world_group`、`recv_requests` 的 broadcast | init 綁 D | 主執行緒排程迴圈 | 不會（977037 `cpu group use`：worker 只碰 P.cpu） | 不適用；探針 CPU CROSS（v2） |
| 6 | tp_worker `world_group`、model_runner 的 barrier／elastic 同步 | init | 只在初始化、elastic EP | 不會 | 不適用 |
| 7 | pynccl allocator 的 symmetric memory pool（`use_symmetric_memory`） | 每 group | linear／embedding／MoE／topk／fp8 的輸出配置 | 停用（`is_allocation_symmetric()`＝false、`enable_symm_mem`＝false） | 不適用 |
| 8 | DeepEP／pplx／mooncake／flashinfer A2A dispatcher 與其 buffer | `create_moe_dispatcher` init 綁 group | MoE dispatch／combine | 不會（a2a backend＝none → StandardDispatcher，每次呼叫取 `get_tp_group()`） | 不適用 |
| 9 | lm head all-to-all、dp lm head 的 attn-TP gather | — | logits_processor | 不會（兩個開關都關） | 不適用 |
| 10 | spec／drafter 的 gatherer（`kimi_k25_eagle3` 也有一份 MultimemAllGatherer） | — | drafter | 不會（沒開 spec） | 不適用；若之後開 EAGLE，同 #3 處理 |
| 11 | multiplexing_mixin 原生 pdmux 迴圈的 `tp_cpu_group.allreduce` | init | 原生 pdmux event loop | 不會（pdgo 用 ph41t 的迴圈取代） | 不適用 |
| 12 | `_groups` 名稱表（custom op 依名稱找 group） | 每 group 註冊 | `inplace/outplace_all_reduce`、`flashinfer_allreduce` | 會 | router 回傳的 `unique_name` 依執行緒，查到的是對的 group（已涵蓋在 #1） |
| 13 | **ForwardFlags 的 plain-slot 旗標**（`fuse_mlp_allreduce`、`mlp_reduce_scatter`、`is_extend_in_batch`、`attn_input_scattered`…） | 行程全域 dict（SGLang 註明「每行程單執行緒」） | qwen3_moe 每層 `scoped(fuse_mlp_allreduce=…)`、MoE 是否跳過 all-reduce、communicator | 會寫也會讀 | fusion 關閉時兩個執行緒寫的都是 False，`attn_input_scattered` 在本組態恆 False，`is_extend_in_batch` 只有 EP dispatcher／aiter 讀（本組態不走）→ **目前無害**；但它擋住了下面的「只讓 P 不走 fusion」 |

### 「只讓 P 不走 fusion、D 拿回融合」的評估 → **不安全，維持兩臂都關**
1. fusion 的決策分散在 communicator 4 處＋qwen3_moe 每層的 `get_forward().scoped(fuse_mlp_allreduce=…)`，MoE 層再讀這個旗標決定要不要跳過自己的 all-reduce。
   這個旗標是行程全域的 plain slot（#13）：D 設 True 的同時 P 讀到 True，P 的 MoE 會跳過 all-reduce，而 P 自己的 postprocess 又沒做融合 → P 少一次歸約；反之 D 可能多做一次。
2. layernorm 的 fusion 入口在 workspace 不可用時直接回傳**沒有 all-reduce 的 norm**（只有 aiter 路徑會補 all-reduce），所以不能用「讓 P 拿不到 workspace」的方式讓它退回。
3. D 在服務中是 graph replay、不跑 Python，旗標競爭理論上只發生在 eager 路徑，但這需要逐一證明，不確定 → 依裁定維持兩臂都關，下一階段若要做，前提是把 #13 的相關旗標改成執行緒區域（或 P 的 eager forward 完全不經過這些旗標）。

### 處理後的探針 v3（`src/pyhook46/`）與第 2 關重跑 3 的登記
- 行為改動只有一處：`tp2_route.patch_multimem`（#3 的 P bypass）。其餘都是計數／CROSS：`patch_fi_fusion`（#2）、`patch_multimem_probe`（#3）、`patch_sampler`（#4）、
  `torch.distributed` 在 D／P device_group 的計數（#4）。每 20 s 印一行 `shared resource use`。
- job `jobs/mg_p2s4.job.sh`（TAG mgs4）＝mg_p2s3（fusion 兩臂都關）＋探針 v3。
- 過關條件＝§8＋§11，加：
  - 第 2 條的 `CROSS` 涵蓋 `SHARED CROSS`；
  - 第 4 條新增：pdgo 兩個 rank 的 `multimem p_bypass` > 0（證明 P 的 logits gather 確實走了 fallback），且 `shared resource use` 裡沒有任何 P flag 或 worker 的項目、沒有 `fi_workspace`。

## §14 第 2 關重跑 3（探針 v3＋P 的 multimem bypass，job 977128）—— 實質全部成立；字面上 2 條因**檢查器缺陷**判 FAIL

job 977128（COMPLETED，10:48 → 約 9.0 SU）。結果 `results/mg/p2s4_977128/`。

**原登記檢查器（e8a91d90 版）輸出 `GATE2 FAIL 4 failed`，四筆都是我自己的檢查器／探針字串問題，不是系統行為**：
- 第 2 條 `'CROSS' lines: 8`（兩臂）：8 行全是探針 v3 的**安裝訊息**本身（「… counted (prefill-thread use = CROSS)」），不是事件；
  事件行（`CROSS:`、`CPU CROSS:`、`SHARED CROSS:`）0 行。
- 第 4 條「沒有 P 的共享資源使用」（兩個 rank）：被判違規的是 `sampler_sync/worker/p1=274`。探針 v3 在 `_sync_token_ids_across_tp` 的**入口**計數，
  但這個函式在沒有 `SYNC_TOKEN_IDS_ACROSS_TP`／grammar 時什麼都不做；真正會用到 D device_group 的那次 `torch.distributed.all_reduce`
  在 `cpu group use table` 裡**一次都沒出現**（表中沒有任何 `D.dev` 項目，cpu cross 0）。
修正（v3b，事後，不改變任何系統行為）：安裝訊息改字、檢查器的第 2 條改成比對 `CROSS:` 事件行、sampler 只在真的會同步時才計數。
用修正後的檢查器重算同一份資料：`GATE2 PASS 0 failed`。**這是事後修正檢查器後的結果，依規則仍需協調者裁定是否視為過關。**

實質結果【已證】：
- 兩臂所有階段 rc=0、完成數＝送出數；pdgo 每 rank 152 次、mixed 134 次比對，**成員流與 token 流都 0 不一致**；decode step 17639 行、prefill 批次 320 行兩 rank 相同。
- P 的 logits all-gather 走 fallback **274 次**（兩個 rank 相同），symmetric buffer 只有 D 主執行緒用（324 次、P flag 0）；FlashInfer fusion workspace 完全沒被碰。
- decode graph capture 在通訊器層級可見（D 的 CA）；worker 只用 P group；CPU group 上 worker 0 次。
- 976964、977065 兩次的 token 分歧在修掉 #3 後沒有出現（單趟 300 request，不能證明機率為 0；第 3 關的文字比對會再檢一次）。

只報：
| r3.5 | output tok/s | TTFT p50 | TPOT p50 | P99 ITL |
|---|---|---|---|---|
| TP2 mixed（fusion 關） | 888.8 | 145.6 ms | 9.05 ms | 52.47 ms |
| TP2 pdgo（fusion 關＋P bypass） | 888.9 | 158.5 ms | 7.53 ms | 21.53 ms |
- warm 64：mixed 1713.5 tok/s／TPOT 22.64／P99 ITL 56.48；pdgo 1565.3／17.95／27.26 ms。decode step GPU p50：mixed 4.6、pdgo 5.3 ms。
- D 探針 p50：沒 P 6.7–7.3 µs、有 P 9.9–11.0 µs（n=23）。共識成本負載窗 6.3–8.2%（mixed 0）。

**協調者裁定（12-06）**：第 2 關算過關。兩個缺陷是檢查器本身的 bug（安裝訊息含關鍵字、在空操作函式入口計數），不是放寬條件；
實質證據成立（0 不一致、17,639 步超過前兩次失敗點約第 12,010 批、P 只走 fallback、共享資源 0 碰觸）。本節的 PASS 是**事後修正檢查器**後的結果。
→ 進第 3 關（§5 登記判準：pdgo 落在 TP2 mixed 自身重跑差異範圍內，TP1 只報），job `jobs/mg_p2n.job.sh`（fusion 兩臂關、pyhook46v2 v3b）。

## §15 第 3 關（數值，job 977167）—— **依登記判準 FAIL，停下回報**

job 977167（COMPLETED，18:02 → 約 15 SU）。結果 `results/mg/p2n_977167/`。四臂所有階段 rc=0；四臂 server log 0 行 RANK MISMATCH／CROSS:／Traceback／HANG。

登記判準（§5，`mg_gate3.py`，(a) r4 × 300、greedy、同一組 prompt）：
| 比較 | 逐 request 文字完全相同比例 f |
|---|---|
| TP2 mixed vs TP2 mixed 重跑（雜訊基準） | 0.623 → 95% 下緣 0.569 |
| TP2 pdgo vs TP2 mixed | **0.367** |
| TP2 pdgo vs TP2 mixed 重跑 | **0.363** |
| 退化輸出數（zlib 比 <0.15）mixed／mixed_r2／pdgo | 122／119／124（pdgo ≤ max＋0 不成立：124 > 122） |
| 只報：TP2 mixed vs TP1 mixed；TP2 pdgo vs TP1 mixed | 0.123；0.127 |
第一個分歧位置中位數：mixed vs 重跑 160 字元；pdgo vs mixed 87 字元。→ **GATE3 FAIL**（兩條都不成立；退化數差 2 筆，在 n=300 的二項雜訊內，但登記寫的是 ≤，字面不成立）。

補充判讀（同一 job 已有的 solo／warm 文字，0 SU，**不是登記判準**）【已證】：
| 階段 | mixed vs 重跑 | pdgo vs mixed | TP1 vs mixed |
|---|---|---|---|
| solo（16 個 request 依序單獨送，bs=1） | 16/16 | **16/16 完全相同** | 2/16 |
| warm（64 個同時送，批次組成由排程器決定、與到達時間無關） | 64/64 | 10/64 | 7/64 |
| r4（Poisson 到達） | 0.623 | 0.367 | 0.123 |

解讀【推論】：
- **沒有批次組成差異時（solo），pdgo 和 mixed 逐字相同**：P 執行緒的計算路徑（P group 的通訊、prefill graph、router、multimem bypass）在數值上和 mixed 一致，沒有看到錯誤計算的跡象。
- warm 階段 mixed 自己重跑 64/64 相同，但 pdgo 只有 10/64：64 個 request 同時到達時，兩種排程器**確定性地**組出不同的批次（mixed 把 prefill chunk 和 decode 混在同一批，pdgo 分開跑），
  不同批次大小走不同的 GEMM／attention 分塊，捨入不同，greedy 文字就分岔。這是排程器改變批次組成的固有效果，不是雜訊、也不是錯誤。
- 所以登記判準「pdgo 落在 mixed 自身重跑差異範圍內」把「排程器改變批次組成」和「數值錯誤」混在一起：mixed 重跑的差異只來自到達時間的抖動，
  pdgo 另外多了一個確定性的批次組成差異，即使計算完全正確也預期會低於雜訊基準。這是我登記判準時的設計錯誤（§3.3 當時只想到加法順序）。

建議（**未投遞，等裁定**）：
1. 把第 3 關改成兩部分（重新登記，然後重跑或沿用本趟資料）：
   - **計算正確性**：bs=1 的逐字一致（solo，n 擴大到例如 64 個 request，兩臂必須 100% 相同）——本趟 16/16 已成立；
   - **批次組成效應的參照**：TP1 下 pdgo vs TP1 mixed 的 f（同 workload、同 prompt）。TP1 沒有任何 TP 通訊問題，它的 f 就是「排程器不同」本身造成的分岔程度；
     判準改成 TP2 的 f(pdgo, mixed) ≥ TP1 的 f(pdgo, mixed) − 1.96·SE（兩者的批次組成效應應同量級）。需要補一臂 TP1 pdgo（約 5 分鐘、約 5 SU）。
   - **輸出品質**：退化輸出數改成二項檢定（差異在 95% 區間內），或另加一個有標準答案的小型準確率測驗（例如 GSM8K 200 題）兩臂對照。
2. 照規則先不上單次共識版。

## §16 第 3 關重新登記（**看過資料後重新登記**，協調者 12-06 裁定）—— 投遞前寫下

理由（照實）：§5 的判準「pdgo 落在 TP2 mixed 自身重跑差異範圍內」漏了排程器造成的**確定性批次組成差異**。
mixed 重跑的差異只來自到達時間抖動；pdgo 的排程器確定性地組出不同批次（977167 warm：mixed 重跑 64/64 相同、pdgo 10/64），
不同批次走不同 kernel 分塊與捨入，即使計算完全正確 greedy 文字也會分岔。本判準是在看過 977167 的資料後重新訂的。

job `jobs/mg_p2n2.job.sh`（TAG mgn2，2 GPU，上限 60 分，最壞約 50 SU）：四臂 TP2 mixed、TP2 pdgo、TP1 mixed（`_t1`）、TP1 pdgo（`_t1`，新增）；
fusion 兩臂關、pyhook46v2（v3b）；每臂 warm 64 → solo 64（一次送一個，bs=1，seed 7）→ (a) r4 × 300（KEEPTEXT）→ GSM8K 200。
GSM8K：官方 test split（openai/grade-school-math `test.jsonl`，1319 題，md5 6493e22f…，放在 nano4 `/work/$USER/vp/data/`）前 200 題，
兩臂同 prompt、zero-shot chat、greedy、最多 1024 token、同時 32 個在跑（新 request 在舊的結束時補上，讓 prefill 與 decode 重疊）；
答案取最後一個 `####` 後的數字，否則取最後一個數字（`src/pd/gsm8k_eval.py`）。檢查器 `src/pd/mg_gate3b.py`。

過關條件（三條都要成立；任一不成立就停下回報）：
- **C1（計算正確性，主判準）**：solo 64 個 request 的輸出文字，TP2 pdgo 與 TP2 mixed **100% 相同**（64/64）。
- **C2（批次組成效應的參照）**：r4 × 300 的 f2＝f(TP2 pdgo, TP2 mixed)、f1＝f(TP1 pdgo, TP1 mixed)；
  f2 ≥ f1 − 1.96·√(f1(1−f1)/n＋f2(1−f2)/n)，n＝300。
- **C3（輸出品質）**：GSM8K 200 題正確率 |acc(TP2 pdgo) − acc(TP2 mixed)| ≤ 1.96·√(2p(1−p)/n)，p＝兩臂平均正確率、n＝200；
  r4 退化輸出數（zlib 壓縮比 <0.15）用同樣的兩比例界限比較 TP2 pdgo 與 TP2 mixed。
- 有效條件：四臂所有階段完成數＝送出數（solo 64、r4 300）、GSM8K 0 個請求錯誤；四臂 server log 沒有 `RANK MISMATCH`／`CROSS:`／`Traceback`／`HANG:`。
- 只報：TP1 的 solo 一致率、TP2 vs TP1 的 f、TP1 兩臂的 GSM8K 正確率、兩臂答對答錯不一致的題數。

## §17 第 3 關 v2 結果（job 977414）—— **PASS（三條判準＋有效條件全部成立）**

job 977414（COMPLETED，23:58 → 約 20 SU）。結果 `results/mg/p2n2_977414/`；`mg_gate3b.py`：`GATE3b PASS 0 failed`。四臂所有階段完成、GSM8K 0 錯誤、四臂 server log 無 RANK MISMATCH／CROSS:／Traceback／HANG:。

| 判準 | 結果 |
|---|---|
| C1 solo 64（bs=1）TP2 pdgo＝TP2 mixed | **64/64 完全相同**（TP1 pdgo＝TP1 mixed 也 64/64；TP2 vs TP1 只有 8/64） |
| C2 r4 × 300：f(pdgo, mixed) TP2 ≥ TP1 − 1.96·SE | TP2 **0.397** ≥ TP1 0.347 − 1.96×0.039＝0.269 |
| C3 GSM8K 200 正確率 | TP2 pdgo **0.965**＝TP2 mixed **0.965**（界限 ±0.036）；**逐題答對答錯完全一致（不一致 0 題）** |
| C3 r4 退化輸出（二項） | pdgo 127 vs mixed 119／300，差 0.027 ≤ 0.079 |
只報：TP1 mixed GSM8K 0.975、TP1 pdgo 0.970；r4 f(mixed TP2, mixed TP1)＝0.14、f(pdgo TP2, pdgo TP1)＝0.123；退化 TP1 mixed 123、TP1 pdgo 121。

解讀【已證】：bs=1 時 TP2 pdgo 與 mixed 逐字相同（計算路徑正確）；有批次時的文字分岔程度和 TP1 下「換排程器」本身造成的一樣（TP2 0.397 vs TP1 0.347），
不是 TP2 特有的；有標準答案的品質完全一樣。→ 依計畫下一步：§7 單次共識版。

只報（性能，r4 × 300，fusion 兩臂關）：TP2 mixed 1015.5 tok/s、TTFT 39.6、TPOT 5.56、P99 ITL 21.68 ms；TP2 pdgo 1015.6、50.5、5.42、10.24 ms；
TP1 mixed 1015.7、47.8、7.15、29.53 ms；TP1 pdgo 1015.5、60.0、6.93、13.06 ms。

## §18 單次共識版（§7 實作）與 smoke 的過關條件（投遞前寫下）

實作（0 SU）：
- `tp2_route.snap(job, mid_head, dfr_fn)` 取代 `tick()`：圈頭一次 gloo MIN，向量＝[rank0 時鐘, in-flight job 的 done／done 且無錯／GPU 完成／可 merge, mid_q 頭就緒, 延後釋放的就緒前綴長度]；
  `sg(kind, obj)` 讀快照（物件不是快照當時那個就一律 False，兩 rank 一致）、`take_dfr()` 每圈只取一次。tp=1 時全部即時讀取（＝pyhook41 語意，TP1 不變）。
- `make_ph41t.py` 改成 20 條代換（S2／S3／S8／S9／S10 改用快照，新增 S13：兩個分支都有 `_vp_dfr_n`），並斷言產物裡不再有 `_t2.agree(`／`agree_min(`／`tick()`。
  ph41t.py md5 6005a62f。
- 0 SU 模擬 `src/pyhook46/sim_snap.py`（真正的 `snap／sg／take_dfr`，2 行程 gloo、各 rank 自己的隨機完成時間、3 seed × 3000 圈）：
  **3/3 seed 決策序列完全相同（約 300 次 merge、約 100 次 pipe 交接）、每圈恰好 1 次共識（3000/3000）、無 hang**；
  **負對照**（`VP_SIM_LIVE=1`，改讀未共識的即時值）3/3 seed 決策序列不同 → 模擬確實能抓到分歧。登入節點上單次共識 p50 177–241 µs（僅供參考）。

smoke：`jobs/mg_p2s5.job.sh`（TAG mgs5，遠端 `pyhook46v3/`；其餘同 mg_p2s4：fusion 兩臂關、(c) r3.5 × 300；改成 solo 64＋KEEPTEXT），2 GPU、上限 40 分、最壞約 33 SU。
過關條件（任一不成立就停）：
1. `mg_gate2.py`（v3b，warm=64、solo=64、r3.5=300）全部通過（＝第 2 關所有條件，含 0 不一致、0 CROSS、P 走 bypass、不碰 fusion workspace）。
2. `mg_snap.py` S1：pdgo 兩個 rank 每個 agree 視窗的每圈共識次數都 = 1.000。
3. `mg_snap.py` S2：solo 64（bs=1）pdgo 與 mixed 文字 64/64 相同（快照只改觀察時間，不得改變計算）。
預期（只報、不判）：負載窗共識成本降到 ≤2.5% decode step 間隔（現行版本 6.3–8.2%）；pdgo 的 r3.5 TPOT／P99 ITL 不比現行版本差。

## §19 單次共識版 smoke 結果（job 977535，13 分，約 11 SU）—— **過關條件 1–3 全部成立；共識成本未達預期（只報項）**

| 過關條件 | 結果 |
|---|---|
| 1 `mg_gate2.py` v3b（warm=64、solo=64、r3.5=300） | **GATE2 PASS，0 failed**（0 不一致、0 CROSS、P 走 multimem bypass、不碰 fusion workspace） |
| 2 `mg_snap.py` S1 每圈共識次數 | **r0／r1 全部 11 個視窗 = 1.000** |
| 3 `mg_snap.py` S2 solo 64 bs=1 pdgo＝mixed | **64/64 相同** |

只報（性能，(c) r3.5 × 300，n=1）：pdgo TPOT 7.49 ms、P99 ITL 20.68 ms（前一版 977128：7.53／21.53）→ **不比前一版差**（差距在 n=1 雜訊內，不寫「變好」）。
mixed 對照 9.06／52.53（977128：9.05／52.47），兩趟 mixed 幾乎相同 → 節點狀態可比。

**共識成本：預期 ≤2.5%，實測 checker 總計 6.81%（r0）／8.62%（r1），表面上和前一版 6.3–8.2% 一樣 → 預期落空。** 0 SU 拆帳（兩趟的 agree.jsonl）：
- checker 的「負載窗」是「每 decode step ≤2 圈」的視窗，**兩趟挑到的視窗不同**（977128 2/8 個、step 7.1 ms；977535 4/11 個、含 3 個 step 4.1 ms 的視窗），百分比的分母不同，**不能直接比**。
- 用**同一階段的對齊視窗**比（r3.5 負載段，step 6.5–7.4 ms、每 step 1 圈；977128 第 5–6 窗 vs 977535 第 8–9 窗）【已證】：

  | | 977128（2 次/圈） | 977535（1 次/圈） | 變化 |
  |---|---|---|---|
  | r0 每 decode step 共識 µs | 455／441 | 316／293 | −32% |
  | r1 每 decode step 共識 µs | 607／571 | 427／404 | −30% |
  | r0 佔 step 間隔 | 6.1–6.4% | 4.4–4.5% | |
  | r1 佔 step 間隔 | 8.2–8.3% | 6.0–6.3% | |

- 閒置視窗（兩 rank 都在空轉）每圈共識：977128 138／189 µs（2 次）、977535 128／173 µs（1 次）→ **第二次呼叫本來就只要 10–20 µs，單次 gloo MIN 的地板約 110–130 µs**【已證】。
  負載窗每次 290–430 µs，是地板的 2.5–3 倍：多出來的是**等待**（rank 間到達時間差，或 P 執行緒持有 GIL 時 gloo 返回後拿不回 GIL）【推論，未拆】。
  r1 一致比 r0 高約 30%（每個視窗都是）【已證】，原因未拆。
- 結論：單次共識交付的是「每圈 1 次共識＋正確性」與**對齊視窗 −30% 的共識時間**，**不是預期的 ≤2.5%**；剩下的主要是等待而非呼叫次數。
  共識時間是 CPU 端時間，與 GPU 執行重疊多少未量；r3.5 TPOT 沒有變化（7.53→7.49，n=1），所以它對服務指標的增量未證實【推論】。
  要再降需要換機制（例如把共識移出關鍵路徑、改用 GPU 端 flag 或共享記憶體取代 gloo），不在本關範圍。
- 覆蓋缺口：這趟 smoke 沒有記錄 `mid`（pipeline 中段）與 `dfr_n > 0`（延後釋放）是否真的觸發過；第 4 關的高負載是它們第一次在 GPU 上被大量走到（S1／0 不一致仍要在第 4 關每臂檢查）。

### 第 4 關計畫（草案，**未投遞**：green ctx 臂需要裁定）
- 臂（全部 TP2、fusion 依臂設定）：
  1. `mixed4096_p256`（fusion 關）
  2. `pdpriogo_…`（PRIO、單次共識版 pyhook46v3、fusion 關）
  3. `mixed4096_p256`＋fusion 開（參考臂；`SRV_XARGS` 在 jsrv46 是 job 全域，要改成逐臂設定，dry-run 後 grep 每臂 `args:` 行：此臂有 "FlashInfer AllReduce Fusion enabled"、其他三臂沒有）
  4. 真切 green ctx 的 PD 臂（對上 P1 的 `pdspread40go`）—— 見下方可行性
- 負載：(a) 8 12 16 20 24 28 32 × 1000、(c) 2 3 4 5 6 7 8 × 600；score_multi v1 @90／@99，k=3。
- 量測：每 rank step 時間差（E7）、D all-reduce probe 增量（E5，P in-flight vs no-P）。
- 有效條件（每臂）：0 rank 不一致、pdgo 類每圈共識 = 1.000、0 CROSS；任一不成立該臂作廢。
- 槽位：4 GPU 兩個 TP2 槽並行前要確認 `taskset` 切出的 CPU 不重疊且核數 ≥ smoke 時的核數；否則四臂串行（CPU 競爭會污染要量的 E7）。
- SU：每臂每 rep 約 25 分（(a) 約 430 s＋(c) 約 730 s＋啟動／排空），4 臂 × 3 rep ≈ 5 h × billing 10 ≈ **250 SU**；上限給 6.5 h ⇒ 最壞約 325 SU。今日已用約 750 ⇒ 最壞約 1,075 < 2,400。
- **green ctx 臂可行性**：pyhook41 註解寫「OVERLAP requires PRIO」，但 P1 的 `pdspread40go`／`pddyn`（pyhook8）就是 `VP_PDMUX_LAYOUT`＋`OVERLAP=1`、**沒有 PRIO** 在跑，且 pyhook16 起 overlap 迴圈有 `set_dec`（forward_stream 跟著 stream group 切換，專為分區 layout 設計）→ 這句註解看起來只是指 PRIO 的串流建立分支，**不是硬限制**【推論，未在 TP2 跑過】。
  缺口：`adjust_stream_groups` 的選擇沒有進共識快照（PRIO 下所有 group 都是 132／132，無影響；green ctx 下兩 rank 可能在同一圈選到不同分區 —— 只影響 SM 分配與時間，不改 collective 次序與數值【推論】），以及 custom all-reduce 在 decode 分區內跨 GPU 自旋等待的 hang 風險未驗。
  建議：先跑一個 TP2 `pdspread40go`（pyhook46v3）的 gate2 型 smoke（約 15 SU，條件同 §18 的 1–3＋該臂 green ctx 分區確實生效），過了再把它和另外三臂放進同一個第 4 關 job（不要拆開投，免得 green ctx 臂落在不同節點／時段而要重跑對照）。

## §20 協調者裁定（12-06）＋ green ctx TP2 smoke 的過關條件（投遞前寫下）

裁定：共識成本接受（−30%、每圈 1 次、正確）；剩下的「等待」是 G2（跨 rank 到達時間差）的量測對象，第 4 關要拆成「對方 rank 晚到」與「本 rank GIL／本地延遲」兩部分，不換機制。
先跑 TP2 `pdspread40go` smoke；stream group 選擇若需一致，併進同一次共識向量（不加新呼叫）。

hook v4（遠端 `pyhook46v4/`，ph41t.py／sitecustomize.py 與 v3 相同；只改 tp2_route.py、tp2_probe.py）：
- **等待拆帳**（同一次 gloo MIN，向量多兩格：−到達時間、到達時間；perf_counter＝CLOCK_MONOTONIC，同節點跨行程可比）：
  `peer_late`＝最後到達時間 − 本 rank 到達時間（本 rank 最後到時為 0）＝**等對方**；`post`＝返回 − 最後到達＝**gloo 來回＋GIL 取回＋本地喚醒**；另記本 rank 最後到的比例、圈頭到共識前的本地時間。寫進 agree.jsonl（`peer_late_us_*`、`post_us_*`、`last_arrival_share`、`pre_us_mean`）。
  0 SU 驗證（nano4 登入節點，`src/pyhook46/sim_wd.py`：rank 1 每圈先睡 2 ms）：rank 0 peer_late p50 2059 µs、rank 1 0 µs，last-arrival 0.00／1.00，post 約 115 µs（＝閒置地板）→ PASS。
  `sim_snap.py` 用 v4 重跑：PASS（每圈 1 次共識、決策相同）；負對照 3/3 FAIL（照預期）。
- **stream group 紀錄**：包 `Scheduler.adjust_stream_groups`，每次呼叫寫 `<arm>.r<k>.sidx.csv`（n, thread, sidx, decode bs, split_prefill_batch 有無）。
  讀碼【已證】：SGLang 的選擇只看 `running_batch` 是否空、其 batch size、`split_prefill_batch` 是否存在；pyhook41 只在「建立 prefill」與「merge」兩處呼叫，這兩個決策點已由快照決定 → 輸入本來就兩 rank 一致，**先不加進共識向量**，改用 sidx.csv 逐筆比對證實；若不一致（G2 FAIL）就停下，下一版把 sidx 併進同一次 MIN。

smoke：`jobs/mg_p2g1.job.sh`（TAG mgg1，臂 `mixed4096_p256`＋`pdspread40go_p256_v3_kE_kL_kI_kV4096_kO_kX4_kC`；與 mg_p2s5 同設定：fusion 兩臂關、(c) r3.5 × 300、solo 64、KEEPTEXT、VP_TP2_CHECK_EXIT／HANG_EXIT＝不一致或 60 s 停滯即殺），2 GPU、上限 45 分、最壞約 38 SU。
過關條件（任一不成立就停；臂名代入 green ctx 臂）：
1. `mg_gate2.py`（warm=64、solo=64、r3.5=300）全部通過。
2. `mg_snap.py` S1：每圈共識 = 1.000（兩 rank 全部視窗）。
3. `mg_snap.py` S2：solo 64（bs=1）green ctx 臂與 mixed 文字 64/64 相同。
4. `mg_gc.py` G1 分區生效：兩 rank 都建出 spread40（decode 40 SM）、實測 decode stream 跑在 40 個與 prefill 不重疊的 SM、sm_counts 含 (92, 40)。
5. `mg_gc.py` G2：sidx 序列兩 rank 逐筆相同（每個 thread），且 split group（sidx 1）有被用到。
6. `mg_gc.py` G3（CA 不 hang 守門）：所有 bench 階段 rc=0、無 HANG 行（60 s watchdog＋SRV_TO／BTO timeout 已開）。
只報：等待拆帳（peer_late／post，兩 rank、負載窗）；r3.5 TPOT／P99 ITL 對照 TP2 pdgo（977535：7.49／20.68）。

## §21 green ctx TP2 smoke 結果（job 977605，13 分，約 11 SU）—— **過關條件 1–6 全部成立** ＋ 第 4 關登記（投遞前寫下）

| 條件 | 結果 |
|---|---|
| 1 `mg_gate2.py` | **GATE2 PASS，0 failed**（0 不一致、0 CROSS、P 走 bypass、fusion 關） |
| 2 S1 每圈共識 | r0／r1 全部 11 窗 = 1.000 |
| 3 S2 solo 64 bs=1 green ctx 臂＝mixed | **64/64** |
| 4 G1 分區生效 | 兩 rank 都是 spread40：prefill 92 SM／decode 40 SM，實測 SM id 不重疊；sm_counts [(132,0),(92,40),(0,132)] |
| 5 G2 stream group 一致 | main 執行緒 728／728 筆逐筆相同；sidx 分布 {0: 72, 1: 292, 2: 364}（split group 有用到） |
| 6 G3 CA 不 hang | 三階段 rc=0、無 HANG |

→ stream group 選擇的輸入本來就兩 rank 一致（實證），**不需要**併進共識向量【已證，限本 smoke 的負載】。

只報（r3.5 × 300，n=1）：green ctx TPOT 8.10 ms、P99 ITL 22.06 ms；同一 job 的 mixed 9.08／52.83；977535 的 PRIO pdgo 7.49／20.68（不同節點）。

**等待拆帳（v4 第一次實測）**【已證】：
| | peer_late（等對方） | post（兩邊到齊後：gloo＋GIL＋喚醒） | 本 rank 最後到的比例 |
|---|---|---|---|
| r0 全部窗 | 5 µs | 122 µs | 0.88 |
| r0 負載窗 | 46 µs | 181 µs | 0.92 |
| r1 全部窗 | 45 µs | 125 µs | 0.12 |
| r1 負載窗 | 144 µs | 183 µs | 0.08 |
- **r1 比 r0 高的原因找到了：r0 幾乎每圈都比 r1 晚到（約 90%），r1 在等 r0**（負載窗 r1 多出的約 100 µs 全在 peer_late）。r0 晚到的原因（rank 0 多做的工作，例如 request 接收／廣播）未拆【推論】。
- post 在閒置時約 122 µs（＝gloo 地板，與 sim_wd 的 115 µs 相符），負載時約 182 µs → 負載下多出約 60 µs 是本地延遲（GIL／CPU 爭用）【推論：未區分 GIL 與排程】。

### 第 4 關登記（四臂同一 job，投遞前寫下）
- job `jobs/mg_p2g4.job.sh`：4 GPU、20 CPU；兩個 TP2 槽同時跑，各自 10 顆**不重疊**的 CPU（job 開頭不足 20 顆就退出）：
  - 槽 A（GPU 0–1）：TP2 `mixed4096_p256`（fusion 關）→ TP2 `mixed4096_p256_fuse`（fusion 照 SGLang 預設＝開；`jsrv47` 的 `_fuse` 後綴＝該臂不加 SRV_XARGS）
  - 槽 B（GPU 2–3）：TP2 `pdpriogo_p256_v3_kE_kL_kI_kV4096_kO_kX4_kC`（PRIO）→ TP2 `pdspread40go_p256_v3_kE_kL_kI_kV4096_kO_kX4_kC`（green ctx）
  - 每槽依序 (a) 8 12 16 20 24 28 32 × 1000，再 (c) 2 3 4 5 6 7 8 × 600；每個 (workload, 臂) 一次 server：warm 64、solo 64、各 rate；TEXTPOOL 不重疊 prompt slice。hook v4 全部臂。
  - 已知混淆：pdgo／green ctx 與 mixed 在不同 GPU 對上（§5 原計畫即如此）；mixed 對 mixed+fusion、pdgo 對 green ctx 是同槽可比。
- 計分：`score_multi.py` v1 @90／@99、deadline k=3；SLO＝該 workload 的 TP2 mixed 自己的 solo。（更正 §19 草案：k=3 是 deadline 參數不是重複次數；每臂各一趟。）
- **有效條件**（`src/pd/mg_gate4.py`，任一不成立該 workload 作廢、回報）：
  1. pdgo、green ctx 各自對 mixed 跑 `mg_gate2.py` 全部通過（完成數、無 Traceback／HANG／MISMATCH／FLAG／CROSS、router、group 表、rank check 0 不一致、steps／pf 序列相同、prefill graph、fusion 關）。
  2. 兩個 pd 臂 S1：每圈共識 = 1.000。
  3. green ctx 臂 G1（分區生效）＋G2（stream group 兩 rank 一致）。
  4. fusion 參考臂：全部完成、無 Traceback／HANG／MISMATCH，且 log 有 "FlashInfer AllReduce Fusion enabled"。
  5. 兩個 pd 臂每個 workload 的 D 探針「有 P」「沒 P」各 ≥30 筆。
- 只報：E5（D 探針增量，有 P − 沒 P 的 p50）、E6（每 step 分攤共識佔比）、E7（兩 rank 同一步 GPU 時間差 p50／p90）、等待拆帳（peer_late／post／誰晚到）、S2（跨槽 solo 文字，不同 GPU 對）、E8 方向。
- 時間／SU：每槽約 65–75 分（2 臂 ×〔(a) 約 430 s＋(c) 約 730 s＋兩次啟動／warm／solo〕），上限 1 h 50 m；billing 20 ⇒ 預估約 110–125 SU，最壞約 183 SU。今日已用 761 SU（sacct）⇒ 最壞約 944 < 2,400。

### 第 4 關第一次投遞 977632 —— 作廢（腳本缺陷），已修正重投
- 槽 B 兩個 pd 臂 server 啟動即失敗（`unrecognized arguments: 4`）：jsrv47 新加的逐臂變數 `xa` 與既有 `_kX<n>` 旋鈕處理的 `xa=${t#X}` 同名，pd 臂的 server 參數尾巴變成 "4"（同時也漏掉 fusion 關閉旗標）。mixed 臂（無 `_kX`）不受影響。
- 約 4 分鐘就 scancel（約 7 SU）；變數改名 `fzx`，並以離線 dry-run（抽出 jsrv47 的臂解析段落、印出四臂實際 server 參數）確認：mixed／pdgo／green ctx 三臂帶 `--enforce-disable-flashinfer-allreduce-fusion`、`_fuse` 臂不帶、沒有殘留數字參數。登記內容不變，重投。

## §22 第 4 關重投 977658 —— **槽 B 的 TP2 pdgo 在 (a) r28 卡死（兩 rank 同時），我於 12:36 scancel（15 分 33 秒，約 26 SU）；第 4 關未完成，未重送**
時間線（job 12:21:01 開始）：
- 槽 A TP2 mixed (a)：warm／solo／r8–r32 全部 rc=0（12:35:54 完成 r32），接著才要開 mixed+fusion 臂。
- 槽 B TP2 pdgo (a)：warm／solo／r8–r24 rc=0；**r28 於 12:35:52 rc=1**。server log：`[vp_tp2p r0] HANG` 與 `[vp_tp2p r1] HANG: pending work and no scheduler batch for 62 s`，watchdog（VP_TP2_HANG_EXIT）把 server 殺掉 → bench 連線失敗。
- 卡死前 rank check 594 次比對、**0 不一致**；每圈共識 1.000 → 不是兩 rank 決策分岔【已證】。
- 卡死當下的 stack（兩 rank 一樣）【已證】：P 執行緒停在 prefill CUDA graph 的 `graph.replay()`（`forward_batch_split_prefill`）；主執行緒（decode）停在 `torch.cuda.Event.record()`（探針的 decode 計時）。兩個執行緒都卡在 CUDA API 呼叫裡、沒有在 gloo 共識裡等。
- 判讀【推論，未證】：GPU 端跨卡死結 —— P group 與 D group 的 all-reduce（兩者 ≤32 MB 都走 custom all-reduce，自旋等待對方 GPU）在兩張卡上以不同順序被排上 GPU；PRIO 模式沒有 SM 分區，高負載時（r28：prefill 大批、decode bs 大）一邊的自旋 kernel 佔住 SM，另一邊等的 kernel 排不上去 → 兩卡互等。r24 以下沒發生、smoke（r3.5）與第 3 關（r4）沒發生，符合「負載夠高才觸發」。
  green ctx 臂的 P、D kernel 在不重疊的 SM 上，結構上不會互搶 SM【推論】；但它在 (a) 高負載還沒跑到。
- 我取消 job 的理由：死結是正確性問題（§20「任何一條不過就停」），剩下的臂繼續跑要再花約 150 SU，而 pdgo 這個 workload 已作廢。
- 保留的資料（`results/mg/p2g4_977658/`）：槽 A mixed (a) 完整；槽 B pdgo (a) r8–r24。
- 待決：要不要（1）先做 0–少量 SU 的死結重現／確認（例如 P group 改走 NCCL 不走 CA、或 PRIO 下限制 P 的 CA blocks），（2）只用 green ctx 臂做第 4 關，（3）其他。未重送。

## §23 死結機制診斷（協調者 12-06 裁定）—— 投遞前寫下
裁定：下次 rc≠0 先回報再取消（除非在燒 SU 且確定無救；977658 的取消本身合理）。先查清機制再排第 4 關。

hook v5（遠端 `pyhook46v5/`；ph41t.py／sitecustomize.py 同 v3／v4）：
- `VP_TP2_P_NCCL=1`：router 裝好後把 prefill group 的 `ca_comm` 設成 None ⇒ P 的 all-reduce 全走 pynccl；D 保留 custom AR。jsrv47 臂後綴 `_pn`。
- `VP_TP2_HANG_DIAG=<script>`：watchdog 偵測到 HANG 時，在 `os._exit` 前跑 `g3/hang_diag.sh <pid>`（`src/pd/hang_diag.sh`）：nvidia-smi（GPU 使用率、時脈、功耗）→ `py-spy dump --native`（含 C 堆疊）→ `cuda-gdb -p <pid> -batch`：`info cuda devices／kernels／sms`（**GPU 上正在跑的 kernel 名稱與佔用的 SM**），各段有 timeout，總長 <230 s。登入節點以假行程測過（ptrace_scope 0、cuda-gdb 能 attach／detach）。

job `jobs/mg_p2dl.job.sh`（TAG mgdl，2 GPU 同一對、10 CPU，上限 50 分，最壞約 42 SU）：三臂依序，各自 warm 64 後跑 (a) r24、r28、r32 × 1000（NSOLO=0、KEEPTEXT=0），watchdog 照舊（60 s 停滯即診斷後殺 server）：
- A：`pdpriogo_…`（PRIO 原樣）
- B：`pdpriogo_…_pn`（PRIO＋P 組走 NCCL）
- C：`pdspread40go_…`（green ctx spread40）
注意：TEXTPOOL 的 prompt slice 依階段序號分配，這裡 r28 用的 prompt 和 977658 的 r28 不同（負載水準相同）。

判讀（預先寫好）：
- 「卡」＝該臂任一 rate 出現 HANG（兩 rank）；「不卡」＝三個 rate 全部 rc=0、無 HANG。
- **A 卡＋C 不卡** ⇒ 機制＝無 SM 分區時跨組自旋搶 SM；PRIO 在 TP 下不成立，第 4 關 PD 臂改用 green ctx，PRIO 降為參考並記錄限制。cuda-gdb 若顯示兩卡上 P／D 兩組 custom AR kernel 各自佔著 SM ⇒ 直接證據；沒抓到就標【推論】。
- **A 不重現** ⇒ 先回報，不推論。
- **C 卡** ⇒ green ctx 也不安全，先回報。
- B 的結果只記錄（NCCL 跨 communicator 並行本身也有官方警告的死結風險，過了不等於修好）。
- 有效性：B 臂 group 使用表裡 prefill group（`pdmux_prefill_tp`）沒有任何 `ca` 後端；C 臂 G1 分區生效。

## §24 死結診斷結果（job 977704，22 分，約 18 SU）—— **A 卡＋C 不卡**
| 臂 | warm | r24 | r28 | r32 | HANG | rank 不一致 |
|---|---|---|---|---|---|---|
| A PRIO 原樣 | rc=0 | rc=0 | **rc=1（HANG，兩 rank）** | rc=1（server 已被 watchdog 殺） | 2 | 0 |
| B PRIO＋P 組走 NCCL | rc=0 | rc=0 | **rc=1（HANG，兩 rank）** | rc=1（同上） | 2 | 0 |
| C green ctx spread40 | rc=0 | rc=0 | **rc=0** | **rc=0** | 0 | 0 |
- 有效性：B 的 prefill group 使用表**沒有任何 `ca` 後端**（全部 pynccl `_all_reduce_in_place`）；C 的 G1 分區生效、G2 stream group 兩 rank 1530／1530 相同。
- **A 在 r28 重現**（977658 之後第二次，prompt slice 不同）→ 可重現【已證】。

**GPU 端證據（cuda-gdb `info cuda kernels`，卡死當下）**【已證】，A 與 B 完全同型：
- GPU0（rank 0）：只有一個 kernel 在跑：`sglang::all_reduce_1shot_push_kernel`（custom AR，grid 132 blocks，佔滿約全部 132 SM，每 SM 8 warps）。B 臂 P 組沒有 CA ⇒ 這是 **D（decode）組**的 all-reduce。
- GPU1（rank 1）：只有一個 kernel 在跑：`ncclDevKernel_AllReduce_Sum_bf16_RING_LL`（pc 在 `…RING_SIMPLE`，24 blocks／24 SM）＝ **P（prefill）組**的 pynccl all-reduce。
- 兩卡使用率 100%；GPU0 335 W、GPU1 127 W（兩邊都在自旋等對方）。
- CPU 端（`py-spy --native`）：P 執行緒卡在 `cuGraphLaunch`（driver 內 `pthread_cond_timedwait`）；D 主執行緒卡在 `cuEventCreate` 的 driver `pthread_rwlock_wrlock`（被 P 執行緒持有的 driver 鎖擋住），所以兩 rank 都發不出對方在等的那個 collective。

判讀（依 §23 規則）：
- 規則「A 卡＋C 不卡」成立 ⇒ **PRIO 在 TP2 下不成立；第 4 關 PD 臂改用 green ctx，PRIO 降為參考並記錄限制**。
- 但機制要照證據改寫：**不是「P、D 兩組 custom AR 互搶」**（B 的 P 組沒有 CA 也照卡），而是**兩張卡在跑不同組的 collective**：GPU0 卡在 D 組的 all-reduce（等 GPU1），GPU1 卡在 P 組的 all-reduce（等 GPU0），各自配對的那個 kernel 沒在跑 —— 跨組 collective 順序在兩卡上顛倒。
  沒在跑的原因【推論】：GPU0 上 D 的 CA kernel 以 132 blocks 佔滿所有 SM 自旋，P 的 NCCL kernel 排不上（無 SM 分區）；加上 driver 鎖讓 D 執行緒連下一個 launch 都發不出去。green ctx 把 D 限在 40 SM、P 在另外 92 SM，P 的 collective 一定有 SM 能跑 ⇒ 循環被打斷，與 C 不卡一致。
  未證的部分：NCCL kernel 是否「已 launch 但排不上 SM」還是「還沒 launch」（cuda-gdb 只列出 active kernel）。
- B 只記錄：P 組改 NCCL 不能解（也符合 NCCL 跨 communicator 並行的官方警告）。
- 限制：C 只跑了一趟、三個 rate 不卡，是「此負載下安全」的證據，不是保證；第 4 關 green ctx 臂照舊帶 watchdog＋HANG 診斷。
- 等待拆帳（C，負載窗）：r1 peer_late 561 µs、post 350 µs；r0 最後到 87%（rank 0 晚到的模式在高負載更明顯）。

### 第 4 關重排（依裁定，§21 登記沿用，改動如下）
- 槽 B 改為：TP2 `pdspread40go_…`（**PD 臂**）→ TP2 `pdpriogo_…`（**PRIO 參考臂**；已知 (a) r28 以上會卡，watchdog＋診斷照開；它的檢查一律只報，不影響有效性）。槽 A 不變（mixed → mixed+fusion）。hook v5、`VP_TP2_HANG_DIAG` 開。
- 有效條件（`mg_gate4.py` v2）：§21 的 1–5 條改成只對 green ctx 臂與 fusion 參考臂判；PRIO 臂的對應項印成 REF-FAIL／ok 只報。
- SU 估計不變（約 110–125，最壞約 183）；今日約 810 SU。

## §25 第 4 關結果（job 978755，1 h 21 m，billing 20 ⇒ 約 136 SU）
全部階段跑完（槽 A 17:41–18:58、槽 B 17:41–19:03）。完整 checker 輸出：`results/mg/p2g4_978755/mg_gate4.txt`。

### 有效條件 —— `mg_gate4.py` 字面上 **FAIL 1 條**，交由協調者裁定
- 唯一的 FAIL：(a) green ctx 臂 server log 有 2 行 `Traceback`。內容是 **r32 結束後 server 收到 SIGTERM 關機時**，uvicorn lifespan 的 `asyncio.CancelledError`（17:57:38 SIGTERM → 17:57:39 Traceback；最後一筆 bench 17:57:38 已完成）。不是服務期間的錯誤；全 job 只有這一個 log 出現（其他 7 個 server log 0 行）。照規則字面是 FAIL，我不自行改判。
- 其餘全部成立【已證】：
  - green ctx (a)(c)：mg_gate2 其他條件全過（(c) 0 failed）；完成數全對；0 HANG、0 RANK MISMATCH、0 CROSS；S1 每圈共識 1.000（35／66 窗）；G1 分區生效；G2 stream group 兩 rank 7478／7478、6412／6412 相同；D 探針有 P／沒 P 各 83／198、195／506 筆。
  - fusion 參考臂 (a)(c)：全部完成、無 Traceback／HANG／MISMATCH、log 確有 "FlashInfer AllReduce Fusion enabled"。
- PRIO 參考臂（只報）：(a) r8–r28 rc=0，**r32 卡死（HANG 兩 rank）**；(c) 全部 rc=0、mg_gate2 0 failed。→ 第三次在 (a) 高負載卡（977658 r28、977704 r28、這次 r32），觸發點不固定。

### goodput（rate，req/s；SLO＝各 workload 的 TP2 mixed 自己的 solo）
| (a) | v1 @90 | v1 @99 | deadline k=3 @90 | k=3 @99 |
|---|--:|--:|--:|--:|
| TP2 mixed | 25.34 | 24.13 | 12.60 | 12.00 |
| TP2 mixed＋fusion | 25.44 | 24.14 | 12.72 | 12.07 |
| TP2 PRIO pdgo（參考，r32 卡） | 22.36 | 16.73 | 13.32 | 12.13 |
| **TP2 green ctx（PD 臂）** | **22.06** | **15.33** | **9.22** | **8.12** |

| (c) | v1 @90 | v1 @99 | deadline k=3 @90 | k=3 @99 |
|---|--:|--:|--:|--:|
| TP2 mixed | 5.67 | 5.07 | 3.28 | 3.03 |
| TP2 mixed＋fusion | 5.66 | 5.07 | 3.28 | 3.03 |
| TP2 PRIO pdgo（參考） | 6.04 | 5.09 | 4.14 | 3.11 |
| **TP2 green ctx（PD 臂）** | **5.37** | **5.01** | **3.33** | **3.03** |

- green ctx 對 mixed：(a) v1@90 −12.9%、@99 −36.5%、k=3@90 −26.8%；(c) v1@90 −5.3%、@99 −1.2%、k=3@90 +1.5%、@99 0%。
- PRIO 對 mixed（參考）：(a) v1@90 −11.8%、k=3@90 +5.7%；(c) v1@90 +6.5%、k=3@90 +26.2%。
- **E8（方向同 TP1）**：(a) mixed＞PD ✔（兩個 PD 臂都是）；(c) PD＞mixed：PRIO ✔，**green ctx ✘（v1@90 −5.3%，k=3 打平）**。TP1 的 (c) PD 優勢是 PRIO 帶來的；改成 40/92 SM 固定分區後，TP2 下沒保住【已證：本趟一次】。
- fusion 開／關：(a) +0.4%、(c) −0.2% → **雜訊內，關掉 fusion 幾乎沒有代價**（P 另建 workspace 的待辦價值低）。
- 單趟（n=1）、PD 臂與 mixed 在不同 GPU 對（已登記的混淆）；mixed 對 mixed＋fusion 同槽可比。

### E5／E6／E7、等待拆帳
| | E5 D 探針 p50 沒 P → 有 P | E6 負載窗共識佔 step（r0／r1） | E7 兩 rank GPU step 差 p50／p90 |
|---|---|---|---|
| green ctx (a) | 7.1 → 8.5 µs（+1.4） | 2.43% ／ 3.79% | 0.02% ／ 0.05% |
| green ctx (c) | 7.0 → 8.5 µs（+1.5） | 2.55% ／ 4.09% | 0.02% ／ 0.06% |
| PRIO (a) | 7.0 → 10.2 µs（+3.2） | 2.79% ／ 4.39% | 0.02% ／ 0.06% |
| PRIO (c) | 7.0 → 10.4 µs（+3.4） | 3.05% ／ 4.82% | 0.02% ／ 0.07% |
| mixed (a)(c) | 6.9–7.1 µs（無 P） | — | 0.01–0.02% ／ 0.03–0.04% |
- E5 ≤ microbench 最差 +14.5 µs ✔；E6 ≤2% ✘（r0 2.4–3.1%、r1 3.8–4.8%）；E7 ≤5% ✔（遠低於）。
- 等待拆帳（負載窗、每次共識）：green ctx r1 等對方 106 µs (a)／160 µs (c)、兩邊到齊後 175–180 µs；rank 0 最後到 86–91%。PRIO 同型（r1 118／174 µs）。
- 解讀【已證＋推論】：兩 rank 的 **GPU** 步長幾乎一樣（E7 0.02%），等待來自 **CPU 端**：rank 0 幾乎每圈晚到（rank 0 多做 request 接收／廣播是推論），加上 gloo 約 115 µs 的地板與負載下約 60 µs 的本地延遲。

### 對照 survey §10.4 的缺口（哪些現在有數據）
- **G1 通訊干擾**：有數據了。
  - P 同時在跑時 D 的小 all-reduce 變慢：green ctx +1.4–1.5 µs（約 +20%），PRIO +3.2–3.4 µs（約 +47%）【已證】；分區把干擾減半以上。
  - D 只有 40 SM 時，小 all-reduce 本身沒變慢（沒 P 時 7.0–7.1 µs，與整卡相同）【已證，限探針大小】。
  - **新發現（缺口外）**：無 SM 分區時，兩組 collective 在兩卡上順序顛倒會**死結**（§24 cuda-gdb 證據），高負載可重現；分區後未再出現。這是同卡 PD＋TP 的正確性問題，不只是效能干擾。
  - 還沒量：NVLink 頻寬爭用本身、P 的大 all-reduce 被分區限制後慢多少。
- **G2 跨 rank 一致性與 straggler**：有數據了。
  - 一致性：單次共識協定下兩 rank 決策、批次組成、stream group 選擇全程逐筆相同（0 不一致；第 3 關文字／GSM8K 也一致）【已證】。
  - straggler：GPU 端幾乎沒有（E7 p50 0.02%）；實際的 straggler 在 CPU 端，rank 0 晚到、r1 每次共識等 106–174 µs【已證】，協定成本佔 decode step 2.4–4.8%（E6 預期 2% 未達）。
  - 還沒量：各卡 SM 佈局不同（floorsweeping）的影響。
- **G6 TP 下的 TBT 代價**：部分有數據。
  - TP2 green ctx 的 P99 ITL 比 TP2 mixed 低：(a) r24 29.7 vs 44.1 ms、(c) r4 25.6 vs 53.2 ms；TPOT 在 (a) 高 rate 較高（r24 19.1 vs 17.8 ms）【已證】。同卡 PD 在 TP2 守得住 ITL 尾巴，代價是 TTFT 與 (a) 的 TPOT。
  - all-reduce 對 TBT 的佔比：只有探針延遲（約 7–8.5 µs／次）；乘上每步呼叫次數換算成佔比**尚未做**（需要每步 all-reduce 次數的計數，不在本次資料）。

### 有效條件裁定（協調者 12-06，事後裁定）
- green ctx (a) 的 2 行 `Traceback` 是 server 收到 SIGTERM 後 uvicorn 關機的 `CancelledError`，發生在最後一個 bench 結束之後，不影響任何量測 ⇒ **檢查器誤報，事後裁定該臂有效**。
- 檢查器**事後修正**：`mg_gate2.py` 的 `log()` 與 `mg_gate4.py` 的 fusion 臂檢查只看 `SIGTERM received` 之前的 log。重跑：`mg_gate4.txt`（原始，FAIL 1）→ `mg_gate4_v2.txt`（修正後，**GATE4 VALIDITY PASS 0 failed**）；PRIO 參考臂的 HANG 仍被抓到（HANG 發生在 SIGTERM 之前）；977535、977605 用修正版重跑仍 PASS。
- ⇒ **第 4 關有效、結束**。

### 多卡量測階段總結（P2：TP2 同卡 PD）
**做成了什麼**【已證】
- TP2 同卡 PD 可以做到正確：每執行緒 router（P／D 各用自己的 group）＋繞過 router 的程序全域資源逐項處理（FlashInfer fusion 兩臂關、multimem logits all-gather 讓 P 走 fallback）＋每圈一次 gloo 共識的快照協定。兩 rank 的決策、批次組成、stream group 選擇全程逐筆相同；bs=1 文字與 mixed 逐字相同；GSM8K 200 題答對答錯逐題一致。
- 可用的組態是 **green ctx 分區（spread40：D 40 SM／P 92 SM）**。

**G1 通訊干擾（有數據）**
- P 同時在跑時，D 的小 all-reduce：green ctx +1.4–1.5 µs（約 +20%），PRIO +3.2–3.4 µs（約 +47%）；D 只有 40 SM 時小 all-reduce 本身不變慢。
- FlashInfer AR fusion 開／關對 mixed 的 goodput 影響在雜訊內（+0.4%／−0.2%）。

**死結（新發現，正確性問題）**
- PRIO（無 SM 分區）在 TP2 高負載會死結：三次（977658 r28、977704 r28、978755 r32），兩 rank 同時；cuda-gdb 證據：GPU0 卡在 D 組的 custom all-reduce（佔滿 132 SM 自旋）、GPU1 卡在 P 組的 NCCL all-reduce，兩卡的跨組 collective 順序顛倒、各自等不到對方；P 組改 NCCL 也照卡。green ctx 在三個高負載 job 裡都沒卡（只是「此負載下安全」的證據）。
- ⇒ 無分區的同卡 PD 在 TP 下不成立；PRIO 只能當參考。

**G2 跨 rank 一致性與 straggler（有數據）**
- 一致性：單次共識協定下 0 不一致（第 2–4 關全程）。
- straggler：GPU 端兩 rank 步長差 p50 0.02%（幾乎沒有）；實際的等待在 CPU 端 —— rank 0 86–98% 的圈最後到，r1 每次共識等 106–174 µs（負載窗）；共識成本佔 decode step 2.4–4.8%（預期的 2% 未達）。

**G6 TP 下的 TBT（部分有數據）**
- TP2 green ctx 的 P99 ITL 遠低於 TP2 mixed（(a) r24 29.7 vs 44.1 ms、(c) r4 25.6 vs 53.2 ms），代價是 TTFT 與 (a) 高 rate 的 TPOT。
- goodput：green ctx 對 mixed (a) v1@90 −12.9%、(c) −5.3%（k=3 打平）；TP1 時 (c) 的 PD 優勢（來自 PRIO）在 TP2＋固定分區下沒保住。

**未量／未解**
- all-reduce 佔 TBT 的比例（需要每步 all-reduce 次數計數）。
- NVLink 頻寬爭用本身、P 的大 all-reduce 被限制在 92 SM 後慢多少。
- 各卡 SM 佈局不同（floorsweeping）時的影響（G2 的另一半）。
- rank 0 為什麼總是晚到（推論：request 接收／廣播），以及把共識移出關鍵路徑（例如 GPU 端 flag）能省多少。
- green ctx 的分區比例只試了 40/92；動態分區（BWA）在 TP2 下還沒接。
- 死結機制的最後一步（P 的 NCCL kernel 是已 launch 但排不上 SM，還是沒 launch）未證；PRIO 能否靠「P 組 collective 限 SM／改序」救回未試。
- 只有 TP2、單節點、n=1；PP／EP 都沒做。

**狀態**：多卡量測階段收尾；不投新 job，等使用者決定方向。

## §26 PRIO 死結：機制最後一環（0 SU，讀碼＋§24／§25 現有證據；12-07）
使用者方向：先修 PRIO 死結，再上 BWA。本節只用既有資料。

### 三次卡死的共同快照（977704 A、977704 B、978755 PRIO）【已證】
- GPU0（rank 0）：唯一 active kernel＝D 組 custom AR `all_reduce_1shot_push_kernel`（grid 132×256），**active SM 128／132**（SM 31、93、106、107 全空）。
- GPU1（rank 1）：唯一 active kernel＝P 組 `ncclDevKernel_AllReduce_Sum_bf16_RING_LL`（24×544），active SM 24／132。
- 三次都是 rank 0＝D 的 CA、rank 1＝P 的 NCCL。
- CPU：兩 rank 的 P 執行緒都在 `cuGraphLaunch` 內 `pthread_cond_timedwait`；兩 rank 的 D 主執行緒都在 `cuEventCreate` 內等 driver 的 `pthread_rwlock_wrlock`。

### 核心問題：GPU0 上 P 的 NCCL 為什麼沒在跑？—— **不是 SM 被佔滿**
- 資源【已證】（cuobjdump）：執行中這支 CA kernel（`custom_all_reduce_bf16_t_2`）每 thread 35 registers、0 shared memory ⇒ 每 block 約 10K registers（上限 64K）；P 的 NCCL kernel 每 thread 96 registers、shared 最多 37.8 KB ⇒ 每 block 約 52K。一個 CA block 加一個 NCCL block 放得進同一個 SM，而且還有 4 個 SM 完全空著。
- ⇒ 若 GPU0 上 P 有任何 kernel 已排到 GPU 上可以跑，它會跑。**GPU0 的 P 沒有可跑的工作**：不是被 D 的 CA 擠掉 SM，而是根本沒送到 GPU，或卡在某個非 SM 的依賴後面。
- 讀碼排除 GPU 端的跨 stream 等待【已證】：VP_PD_FENCE=4 時 prefill stream 只等 `alloc_ev`（side stream 上的 release，而 release 只有在 CPU 端 `ev.query()` 看到 decode 那一步已經完成後才 enqueue）；merge 也是 CPU 端 `query()` 判定。P stream 在 GPU 上不等 D 進行中的工作。

### 等待環（目前能寫出的版本）
```
GPU0: D-CA 自旋（等 GPU1 的 D-CA）
   └─▶ GPU1 的 D-CA 沒發出：rank1 D 執行緒卡在 cuEventCreate（driver rwlock 寫鎖）
          └─▶ 鎖被持有：rank1 P 執行緒在 cuGraphLaunch 內 cond-wait（持鎖者是 P 執行緒＝推論；NCCL proxy 執行緒 py-spy 看不到）
                 └─▶ rank1 P 的 graph launch 在等：GPU1 上 P 的工作佇列塞滿（佇列頭＝P-NCCL 自旋）〔推論〕
                        └─▶ GPU1 P-NCCL 等 GPU0 的 P-NCCL
                               └─▶ GPU0 P-NCCL 沒在跑，SM 是空的 ⇒ 卡在「送上 GPU」這段：
                                      rank0 P 執行緒同樣卡在 cuGraphLaunch〔已證〕
                                      └─▶ 為什麼？最一致的假設 H1：P 與 D 的工作落在同一條硬體工作佇列（CUDA 把 stream 多工到有限的
                                          hardware connection，預設 CUDA_DEVICE_MAX_CONNECTIONS=8；graph launch 的內部 stream 也在其中），
                                          GPU0 那條佇列卡在 D-CA 後面 ⇒ P 的 kernel 在佇列裡排在自旋的 D-CA 之後，launch 端則因佇列滿而阻塞〔推論〕
                                             └─▶ 回到 GPU0: D-CA 自旋
```
- 環上**已證**的節點：兩卡各自在跑的 kernel、兩卡 SM 有空、CPU 各執行緒停在哪個 driver 呼叫、P stream 沒有 GPU 端等 D。
- **未證**：(1) driver 鎖的持有者是 P 執行緒；(2) P 的 graph launch 阻塞的原因是佇列滿；(3) H1「P 與 D 共用硬體佇列造成假依賴」。替代假設 H2：driver 在 graph launch 內等某個跟 D 共用的內部資源（不是佇列）。
- green ctx 不卡也與 H1 一致：P、D 在兩個 green context 裡，各有自己的 SM 與工作佇列〔推論〕。

### 修法候選與它打斷環的哪一邊
| 候選 | 打斷哪裡 | 依 §26 證據的預期 | 成本 |
|---|---|---|---|
| (a) 共駐保證：限 collective CTA 數 | GPU0「P-NCCL 排不進 SM」 | **預期無效**：卡死當下 SM 本來就有空（4 個全空＋每 SM 都還塞得下一個 NCCL block） | 低（環境變數／kernel 參數） |
| (b) 全序：共識決定兩組 collective 的發出順序 | 兩卡跑不同 collective | **只排 CPU 發出順序不夠**：GPU 上兩個 stream 的執行先後仍可能不同；要保證得在 GPU 上序列化 P 與 D 的 collective ⇒ 失去重疊 | 高（效能） |
| (c) CPU 端：D 的計時／copy event 預先建立，熱路徑不呼叫 cuEventCreate | rank1「D 執行緒拿不到 driver 寫鎖」 | **只在 H1 不成立時有效**：若 GPU1 上 D 的工作也排在 P-NCCL 同一條佇列後，D-CA 發出了也跑不到 | 中（要找出 D 路徑所有建 event／malloc 的地方） |
| (d) 新增：保證 P、D 各自的硬體佇列不共用（例如提高 CUDA_DEVICE_MAX_CONNECTIONS、或用兩個「不切 SM」的 green context 各放 P、D 的 stream） | GPU0「P 排在 D-CA 後面」 | **H1 成立時直接打斷環**，且保留 PRIO 的整卡共用 | 低～中 |

### 下一步提案（先分辨 H1／H2，再挑修法）
單卡 microbench（不需 SGLang、不需第二張卡，約 1–2 SU）：
- D stream（高優先）launch 一個模仿 CA 的自旋 kernel（128 blocks，等一個 host-mapped 旗標）；P stream（低優先）在另一個執行緒反覆 launch 一個 CUDA graph（多個小 kernel，每個寫一個 host-mapped 計數器）；同時第三個執行緒反覆 `cuEventCreate`。
- 量：自旋期間 P 的 kernel 有沒有在跑（計數器有沒有前進）、P 的 graph launch 在第幾次開始阻塞、`cuEventCreate` 會不會跟著卡住；最後放旗標收尾。
- 變因：CUDA_DEVICE_MAX_CONNECTIONS 預設／32；P 用 graph launch／直接 launch；有／無 stream 優先權；P、D 放在兩個不切 SM 的 green context。
- 判讀（預先寫）：預設組態下 P 計數器不前進且 launch 阻塞、而提高 connection 數或分 green context 後前進 ⇒ H1 成立，選 (d)；P 計數器照常前進 ⇒ H1 不成立，改查 H2／(c)。

## §27 H1／H2 microbench：事前登記（2026-12-07，協調者裁定：先投 microbench；加 connection=1 最壞情況正對照）

### 27.1 server 實際的 CUDA_DEVICE_MAX_CONNECTIONS（協調者第 1 點）
- SGLang 0.5.19 `sglang/srt/entrypoints/engine.py:1673`，在 `_set_envs_and_config()` 裡**無條件**寫 `os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] = "8"`（不是 setdefault）；此函式在 `_launch_subprocesses()` 第 1066 行、spawn scheduler 子行程之前執行 ⇒ 每個 rank 行程繼承 8。【已證，讀碼】
  - torch、sgl_kernel 其他 site-packages 沒有設這個變數；job 腳本、`~/.bashrc` 也沒有。【已證，grep】
  - 推論：**從 job env 設別的值會被 SGLang 蓋掉**；要改只能在 rank 行程裡、CUDA context 建立之前（hook 的 sitecustomize）。
  - 「rank 行程裡實際生效的是 8」尚未直接觀測：`/proc/<pid>/environ` 只反映 exec 當下的環境，不能當證據。第 3 步 smoke 會在 hook 安裝時印出 `os.environ` 的值並斷言 CUDA 尚未初始化。
- 值是 8 不是 1 ⇒ H1 不能直接確立，靠 microbench 判。

### 27.2 §24 證據補讀：D 執行緒的 cuEventCreate 是誰呼叫的
- 兩個 rank 的 D 執行緒 py-spy 堆疊：`cuEventCreate ← cudaEventCreateWithFlags ← c10::cuda::CUDAEvent::createEvent ← THCPEvent_record ← tp2_probe.py execute`。【已證】
  - 這是**我們自己的 probe** 每步新建的計時 event：`torch.cuda.Event(enable_timing=True); e.record()` 會在第一次 record 時才 cuEventCreate。
  - rank1 停在 tp2_probe.py:193（decode graph **之前**的 e0）⇒ GPU1 的 D graph（含 D-CA）根本沒 launch。【已證】
  - rank0 停在 :195（decode graph **之後**的 e1）⇒ GPU0 的 D-CA 已 launch、正在自旋。【已證】
- 所以環上的 CPU 端那一邊，是量測工具（probe）引入的；(c) 的成本因此很低（probe 的 event 預先建立、重用）。但光修 (c) 仍不夠：GPU0 上 P 送不上 GPU 的原因沒有解釋（見 27.3）。

### 27.3 讀碼推論：server 的 P、D stream 在 8 條 connection 下會不會共用
- PRIO（pdpriogo，`VP_PDMUX_OVERLAP=1`）：prefill = `torch.cuda.Stream(priority=lo)`，decode = `torch.cuda.Stream(priority=hi)`。server log 印 prefill 0、decode −3 ⇒ torch 有 4 個優先權層級。之後還有 fence 4 的 `alloc_side = torch.cuda.Stream()`。
- 據我記得的 torch stream pool：第一次使用時一次建好每個層級 32 條，建立順序是 slot 外圈、優先權內圈 ⇒ 第 i 條 lo 的建立序號 4i，第 j 條 hi 是 4j+3。〔記憶，未查原始碼〕
  - 若 driver 用「建立序號 mod connection 數」輪流分配，lo 與 hi 的序號差永遠是奇數 ⇒ 在 8 條（任何 2 的冪）下**永遠不會共用**。〔推論〕
  - 這個推論若成立，會**否定**「server 的 P、D stream 共用硬體佇列」這個版本的 H1；剩下可能是 graph launch 的內部 stream。
- 分配規則沒有公開文件，所以不靠推論，由 microbench 的建立間隔掃描與 server 佈局重播直接量。

### 27.4 microbench 設計（單卡、無 SGLang；`src/pd/vp_pq.cu`、`src/pd/pq_bench.py`、`jobs/mg_pq.job.sh`）
- **D**：自旋 kernel 132×256（跟 CA 同形狀，無 shared memory），依 globaltimer 在 3 s 後自行結束（不會真的卡死）；從 CUDA graph replay 發出（跟 decode graph 一樣）。
- **P 執行緒**：每約 0.3 ms replay 一個含 8 個 tick kernel 的 CUDA graph（或直接 launch 8 個），每個 tick 對 host-pinned 計數器 +1。
- **E 執行緒**：每約 1 ms `torch.cuda.Event(enable_timing=True).record()`（每次新建 event，跟 probe 一樣）。
- **stall 量測**：
  - base = 自旋前 0.5 s 的 tick 速率；win = 自旋窗中段 60%（0.2–0.8×3 s）的 tick 速率；
  - 自旋窗內開始的最長 P launch 呼叫時間、最長 E 建 event 時間；D stream 何時排空。
  - 分類：`stall` = 窗內 tick 數 0；`progress` = win/base ≥ 0.5；其餘 `partial`。
  - `full_signature` = stall，且最長 P launch ≥ 自旋時間的一半，且最長 E ≥ 自旋時間的一半（跟 hang 完整同型：P 卡在 launch、event 建立跟著卡）。門檻相對於自旋長度，不是手挑的絕對值。
- **prio 量測**（priority 有沒有保住）：
  - D probe = 132×256、每 block 自旋 20 µs，量「launch → stream 閒置」的延遲（C 迴圈，不吃 GIL）；
  - 單獨 50 次 vs P 負載（每個 kernel 4 波、每 block 100 µs）下 50 次；`prio_ratio` = 負載下 p50 ／單獨 p50。
- **stream 佈局**：
  - `raw:G:PR`：先建 D、再建 G 條填充、最後建 P。PR=1 是 server 的組合（D 最高、P 為 0）；PR=0 全部 0。
  - `torch:K`：server 佈局重播：K 次 `Stream()`、prefill `Stream(lo)`、decode `Stream(hi)`、side `Stream()`。K 掃 0–7，涵蓋 SGLang 之前建過幾條的不確定性。
  - `gctx:PR`：兩個 green context，各自涵蓋**全部 SM**（不切），P、D 各一個。
- connection 數由 job 在 python 啟動前設定；腳本記錄讀到的值，並記錄讀之前 CUDA 是否已初始化。

| 臂 | connection | 內容 | 用途 |
|---|---|---|---|
| c1_pos ×3 | 1 | raw:0:1（server 的優先權組合），graph | **協調者指定的正對照**（最壞情況） |
| c1_torch | 1 | torch:0 | server 佈局在 1 條下（第二個正對照） |
| c1_direct | 1 | raw:0:1，P 直接 launch | graph 與否 |
| c8_sweep_prio | 8 | raw:G:1，G = 0–16 | 分配規則（有優先權） |
| c8_sweep_noprio | 8 | raw:G:0，G = 0–16 | 分配規則（無優先權）；優先權會不會影響分配 |
| c8_torch ×8 | 8 | torch:K，K = 0–7 | **server 佈局在實際的 8 條下**（判 H1 的主臂） |
| c32_raw／c32_torch | 32 | raw:{0,7,15,31}:1、torch:0–3 | (d) 候選「調高 connection」 |
| c1_gctx ×3、c8_gctx | 1／8 | gctx:1 | (d) 候選「兩個不切 SM 的 green ctx」 |
| q_* | 8／1／32 | prio 模式：torch:0（有優先權參考）、raw:1:0（無優先權參考）、raw:1:1、gctx:1（1 與 8 條）、torch:0 在 32 條 | (d) 候選有沒有保住 priority |

### 27.5 判讀規則（事前寫定）
- **R0 正對照**：c1_pos 3/3 為 stall。否則正對照失敗 ⇒ **停下回報**（連 1 條都不共用佇列就談不上 H1）。
- **H1（server 版）**：
  - R0 過，且 c8_torch 任一 K 為 stall ⇒ H1 對 server 佈局成立 ⇒ 做 (d)，進第 3 步。
  - R0 過，但 c8_torch 全部 progress ⇒ **H1 對 server 佈局不成立** ⇒ **停下回報**，不進 (d)（c8 掃描的結果仍記錄分配規則）。
  - 混合（partial）⇒ 回報。
- **(d) 選哪個**（只在 H1 成立時）：
  - green ctx 版需要兩點都過：c1_gctx 3/3 progress（不切 SM 的兩個 green ctx 連 1 條下都不共用佇列 ⇒ 結構性保證，不依賴分配規則）；q_c1_gctx 的 prio_ratio 比較接近有優先權參考（q_c8_torch），不接近無優先權參考（q_c8_noprio），以兩者中點為界 ⇒ priority 保住。兩點都過就選 green ctx 版。
  - 否則，c32_torch 全 progress 且 q_c32_torch 保住 priority ⇒ 選 connection = 32（硬體上限，不是手挑），並記錄「不是結構性保證」。
  - 都不過 ⇒ 回報。
- **priority 量測有效條件**：q_c8_noprio 的 prio_ratio > q_c8_torch 的 prio_ratio（兩個參考分得開）；否則 priority 比較視為無資訊、回報。
- **純記錄**（不影響判讀）：c8 掃描（分配規則）、c1_direct（graph 與否）、full_signature（CPU 端那一邊能否在單卡重現）、每次 gctx 是否被 driver 接受（gc_rc）、graph capture 是否退回直接 launch。
- **成本**：1 GPU、4 CPU，預估約 10 分鐘，上限 30 分；約 3–8 SU。

## §28 981924 結果：R0 正對照沒重現 ⇒ 停（2026-12-07）

- job 981924，1 GPU（25a-hgpn005），5 分 44 秒，billing 4 ⇒ **1.9 SU**。30 個 arm 全部 rc=0；pq.err 是空的；沒有任何一次 graph capture 退回直接 launch。
- 開頭的 nvidia-smi 是閒置降頻（345 MHz，原因 0x1 = GPU idle），結尾 1980 MHz、原因 0 ⇒ 沒有 HW power brake。
- R0 在前 5 個 arm 就失敗了，我仍讓 job 跑完：剩下的 arm 只是描述性，約 2 SU。結果在 `results/mg/pq_981924/`。

### 28.1 結果【已證】
| 臂 | 結果 |
|---|---|
| c1_pos ×3（connection 1，server 的優先權組合） | 3/3 **progress**：win/base = 0.9997、1.0001、1.0016 |
| c1_torch、c1_direct | progress |
| c8 掃描（G = 0–16，有優先權與無優先權各一遍） | 34/34 progress |
| c8_torch（K = 0–7） | 8/8 progress |
| c32_raw、c32_torch | 8/8 progress |
| c1_gctx ×3、c8_gctx | 4/4 progress；driver 接受「兩個 green context 都涵蓋全部 132 SM」 |

- 每個 stall 模式的 arm：最長 P launch ≤ 0.18 ms，最長建 event ≤ 0.18 ms，D stream 在 3000 ms 準時排空。
- ⇒ 沒有任何一次 P 被卡、launch 被卡或 event 建立被卡。

prio 模式（D probe 延遲 p50，單獨約 29–30 µs）：

| 臂 | 負載下 p50 (µs) | prio_ratio |
|---|---|---|
| q_c8_torch（server 佈局，有優先權參考） | 82.2 | 2.81 |
| q_c8_noprio（無優先權參考） | 385.6 | 13.0 |
| q_c8_rawprio | 81.8 | 2.79 |
| q_c8_gctx | 80.0 | 2.70 |
| q_c32_torch | 82.3 | 2.73 |
| q_c1_gctx | 1195.8 | **40.8** |

- 兩個參考分得開（13.0 對 2.81），priority 量測有效。
- 觀察，n=1，不影響判讀：兩個全 SM 的 green context 在 connection 8 下保住優先權，在 connection 1 下延遲變成 40 倍，比無優先權還差。

### 28.2 判讀（照 §27.5）
- **R0 失敗 ⇒ 停**：不做 (d)、不進第 3 步。
- **被否定的**【已證】：「已經在 SM 上自旋的 D kernel，會讓同一條硬體佇列裡 P 的 kernel 跑不到」。在 connection 1／8／32 都不成立，有無優先權、graph 或直接 launch 都一樣。
  - 推論：硬體佇列只擋到前一個 grid 的 block 全部派發上 SM 為止，不是擋到它跑完。自旋的 CA 132 個 block 全部已在 SM 上，所以後面的工作照派。
- **沒辦法從這次觀察到的**：P、D 到底有沒有共用佇列。因為沒有任何一次卡住，掃描與 c8_torch 對分配規則沒有資訊；§27.3 的 pool 順序推論仍未驗證。
- **跟真實情況差在哪**（協調者的四個候選）：
  1. **跨卡夥伴**：bench 沒有。夥伴只讓自旋變成無限期，不改變「自旋 grid 已全部派發」這件事。單靠它不足以讓佇列擋住。〔推論〕
  2. **NCCL proxy 執行緒**：bench 沒有。py-spy 看不到，hang_diag 也沒抓非 Python 執行緒 ⇒ 未知。
  3. **graph 裡含 collective**：bench 的 graph 沒有 collective。真實 P 卡在 breakable cuda graph 的逐層 replay（`prefill_cuda_graph_runner.replay_layer_forward` → `CUDAGraph.replay` → `cuGraphLaunch`，兩個 rank、兩個 arm 都一樣）【已證】。graph 裡的 P all-reduce 在 GPU1 上以 NCCL RING_LL 在跑。
  4. **pinned host 同步**：bench 有用 pinned 計數器，但沒有任何會讓 GPU 等 host 的機制（沒有 host node、沒有 stream 等 host 寫的旗標）⇒ 等於沒涵蓋。
  5. **最關鍵的差別：P 自己 stream 的頭有沒有卡住的東西**。
     - bench：P stream 頭從來沒有卡住，所以 P launch 從來沒被擋，「launch 被擋 → 建 event 被擋」這段 CPU 環根本沒被測到。
     - 真實 rank1：P stream 頭就是自己那顆在自旋的 P-NCCL，P 執行緒還在後面一直 launch。這是普通的同 stream 順序，不需要 H1。
- **GPU0 那一邊仍未解釋**：GPU0 SM 有空、沒有任何 P kernel，rank0 P 卻卡在 cuGraphLaunch。
  - ⇒ GPU0 上 P stream 的頭若有東西，必然是「等待」，不是 kernel；或者 P stream 是空的，而 launch 因為別的原因（H2）被擋。
  - 重讀 fence 4：P 只在 prefill 開始前等 `alloc_ev`；`alloc_ev` 記錄在 side stream 上的 release 之後，那些 release 只在 CPU 端確認輸入事件都完成後才送出。卡死時 P 在 prefill 的中間層，不在開頭 ⇒ fence 4 不是 GPU0 P 的頭。
  - ph41t 其他跨 stream 等待（`set_dec` 的 `ds.wait_stream`、merge 時 `_dsx.wait_stream(job["stream"])`）都是 **D 等 P**，不是 P 等 D【已證，讀碼】。
- **server 的 CUDA_DEVICE_MAX_CONNECTIONS**：8。由 SGLang `engine.py:1673` 在 `_set_envs_and_config()` 無條件寫入，在 spawn rank 行程之前【已證，讀碼】。rank 行程內的直接觀測仍待做。

### 28.3 下一個最小區分實驗（提案，未投）
**E-bp（單卡、同一套 bench、約 2 SU）：先證 CPU 那一段能不能在沒有 H1 的情況下成立。**
- **做法**：
  - P stream 頭放一個長自旋（模仿 rank1 自己的 P-NCCL），P 執行緒在後面**不節流**地一直 replay 小 graph；
  - 量 launch 在累積多少次之後開始被擋；
  - 同時另一執行緒（模仿 D）做 `torch.cuda.Event(enable_timing=True).record()`，看它會不會跟著被擋。
- **變因**：graph launch 或直接 launch；被 replay 的 graph 大小（1 或 8 個 kernel）。
- **事前判讀**：
  - launch 被擋且建 event 也被擋 ⇒ CPU 環「P 的 launch 被擋住時持有 driver 鎖，擋住 D 建 event」在沒有 H1 的情況下重現。修法首選 (c)：event 來自我們自己的 probe，預先建立、重用即可。
  - launch 從來不被擋 ⇒ 真實的 launch 阻塞不是 backpressure ⇒ H2。
  - launch 被擋但建 event 不被擋 ⇒ 「持鎖者是 P 執行緒」這個推論錯誤，改查其他持鎖者（NCCL 等執行緒）。
- **有效條件**：要擋住所需的累積量，不超過一次 prefill 在一個 all-reduce 後面能累積的量（48 層 × 每層 graph／kernel 數），否則與真實情況無關。
- **另外（0 SU，下次重現時一定要有）**：`hang_diag.sh` 加入「所有執行緒的 native backtrace」（`gdb -p <pid> -batch -ex "thread apply all bt"`），直接看 driver 鎖的持有者與 NCCL 執行緒，不再用推論。
- **E-bp 之後**：若 (c) 成立，GPU0 那一邊仍要解釋。下一步是 2 卡重現：兩個行程、兩個 communicator，故意讓兩個 rank 以相反順序發出 D 與 P 的 collective，P 用含 NCCL 的 graph、D 用 sglang custom AR；再逐一關掉 probe 建 event／graph／`NCCL_GRAPH_MIXING_SUPPORT`。

## §29 在真實系統上分辨：死結是不是 probe 在熱路徑建 event 觸發的（事前登記，2026-12-07，協調者裁定）

### 29.1 臂（2 卡 TP2 serving、同 job 同 GPU 對、依序；每次重複各自重啟 server、各自檔名）
| 臂 | 內容 | 次數 |
|---|---|---|
| A（`…_kC_s1`、`…_kC_s2`） | PRIO 原版：probe 每個 decode 步新建計時 event（v5 行為） | 2（第一個與最後一個） |
| B（`…_kC_poff_s1..5`） | PRIO，probe 完全關掉（`VP_TP2_PROBE_MODE=off`）＝出貨組態 | 5 |
| C（`…_kC_ppool_s1..5`） | PRIO，probe 開著，但計時 event 取自預建的 512 個 event 池（`VP_TP2_PROBE_MODE=pool`）＝修法 (c) | 5 |

- **順序**：A1, B1, C1, B2, C2, B3, C3, B4, C4, B5, C5, A2。B、C 交錯，抵消節點漂移。
- **每次的暴露量**：跟前四次完全相同：warm，然後 (a) r24、r28、r32 各 1000 個請求。
- **probe off 的範圍**：
  - 關掉：decode 步計時與 D probe；collective 計數（它每次呼叫 `is_current_stream_capturing`）；torch.distributed、shared-resource 計數。
  - 保留：rank check（gloo，只用 CPU）、sidx 記錄、watchdog＋hang 診斷（只用 CPU）。
  - 所以 B 沒有 E5，只看有沒有死結與 goodput。
- **pool 的做法**：第一個 decode 步（warm-up 期間）一次建好 512 個 event；量完（query 為真）就還回池子；池子空時才新建一個並計數（pool_miss，記入 agree.jsonl）。
- **hook**：pyhook46v6 = v5 加上 `VP_TP2_PROBE_MODE`；另外在 `patch_scheduler` 印出 rank 行程看到的 `CUDA_DEVICE_MAX_CONNECTIONS` 與當下 CUDA 是否已初始化（補 27.1 的直接觀測）。
- **job**：`jsrv48` = jsrv47 加上 `_poff`、`_ppool`、`_s<k>` 後綴。
- **hang_diag v2**：
  - 加入 `gdb -p <pid> -batch "info threads" "thread apply all bt 40"`，看所有執行緒（含 NCCL proxy、driver 內部執行緒）的 native 堆疊，直接看鎖持有者；
  - 順序：nvidia-smi → py-spy（40 s）→ gdb（60 s）→ cuda-gdb（120 s），總長小於 watchdog 的 230 s。
- **0 SU 驗證**（登入節點、假 event）：
  - 3000 個 decode 步：on 建 6000 個 event，pool 只建 512 個、0 miss，off 建 0 個、不計數；
  - gdb attach＋all-thread bt 在 nano4 可用。

### 29.2 暴露量（依前四次推算）
- 前四次 PRIO 序列（977658、977704 A、977704 B(_pn)、978755），每次都是 warm＋(a) r24→r28→r32 各 1000，**4/4 都卡**。
  - r24：0/4 卡；r28：3/4 卡；r32：唯一跑到的那次卡。
- 單一序列卡住的機率 p：點估計 1；95% 單側下界 = 0.05^(1/4) = **0.47**。
- 若 B（或 C）跟 A 一樣容易卡（p ≥ 0.47），連續 5 個序列都不卡的機率 ≤ 0.53^5 = **4.2%**。所以 B、C 各 5 次；「5/5 不卡」就足以在 5% 水準拒絕「跟原版一樣會卡」。
- A 跑 2 次：兩次都不卡的機率 ≤ 0.53² ≈ 28%（用點估計則接近 0）。

### 29.3 事前判讀（協調者裁定）
- **A 至少 1 次卡、B 5/5 不卡、C 5/5 不卡**：
  - 死結由我們的量測 probe 在熱路徑建 event 觸發；出貨組態的 PRIO 在 TP2 可用；修法 = (c)。
  - GPU0 那一邊的機制照記「未解釋」，附上 gdb backtrace（A 卡住時抓到的）。
- **B 有任何 1 次卡**：死結與 probe 無關 ⇒ **停下回報**，附 backtrace。
- **A 兩次都不卡**：暴露量不足 ⇒ 回報。
- **A 卡、B 不卡、C 卡**：probe 的影響不只是建 event（例如 probe 那次 eager D all-reduce）⇒ 回報。
- **事前預測（只記錄，不改判讀）**：
  - ph41t 本身在 decode 熱路徑也會建 event：`rb()` 每個 decode 步在 run_batch 前後各新建一個計時 event（ph41t.py:219、223），還有 `last_dec_ev = forward_stream.record_event()`（:1051）和延遲釋放的 tag event（:626、:648、:688）。這些在 B、C 裡都還在。
  - 若「P 的 launch 被擋住時持有 driver 鎖、D 建 event 就被擋」是一般機制，B、C 也可能卡，只是 D 會停在 ph41t 的建 event 位置，不在 probe。gdb／py-spy 會指出位置。
  - 若真的如此，(c) 必須涵蓋 D 路徑上所有建 event 的地方，不只 probe。
- **有效條件**：
  - 每次 rank check 0 不一致；
  - 卡死時 hang_diag 的 gdb 檔有內容；
  - C 的 pool_miss = 0，否則 C 熱路徑仍有建 event，不算乾淨的 (c)，回報。
- **成本**：12 次 server 啟動，約 90 分鐘，上限 2 小時；2 GPU、billing 10 ⇒ 約 75 SU，最壞 100 SU。
- **E-bp**（單卡 backpressure）可以並行，但不是主判據；這次先不投，以主實驗為準。

## §30 981951 結果：**B（probe 關掉）也卡 ⇒ 死結與 probe 無關 ⇒ 停**（2026-12-07）
- job 981951，2 GPU，1 小時 14 分 09 秒，billing 10 ⇒ **約 62 SU**。
- 結果在 `results/mg/p2pf_981951/`（已去個人路徑）；goodput 在 `score.txt`。

### 30.1 結果【已證】
| 臂 | warm | r24 | r28 | r32 | 卡 |
|---|---|---|---|---|---|
| A1（原版） | ok | ok | ok | **HANG** | 是 |
| B1、B2、B3、B5（probe off） | ok | ok | ok | ok | 否 |
| **B4（probe off）** | ok | ok | ok | **HANG** | **是** |
| C1–C5（event 池） | ok | ok | ok | ok | 否 |
| A2（原版） | ok | ok | **HANG** | （server 已停） | 是 |

- **結果**：A 2/2 卡；**B 1/5 卡**；C 0/5 卡。
- **有效條件**：
  - 每一臂的 rank check 都是 0 不一致（每臂 77–82 次比對）；
  - C 的 pool_miss 全部是 0；
  - 三次卡死的 hang_diag 都有 gdb 全執行緒 backtrace（每個 rank 79–84 條執行緒）。
- **rank 行程看到的 CUDA_DEVICE_MAX_CONNECTIONS = 8**【已證，直接觀測】：兩個 scheduler 行程都印 8，是 exec 時繼承的，比 cuInit 早。只有 launcher 行程印 None。

### 30.2 判讀（照 §29.3）
- **B 有 1 次卡 ⇒ 死結與 probe 無關 ⇒ 停下回報**。出貨組態的 PRIO 在 TP2 仍會死結；(c)「只把 probe 的 event 預先建好」不夠。
- C 0/5 只是記錄：C 跟 B 一樣還有 SGLang／ph41t 熱路徑的建 event。B 的卡死率約 1/5，連續 5 次不卡的機率 (4/5)^5 ≈ 33%，所以 C 0/5 跟 B 沒有可分辨的差別，不能說 (c) 有效。

### 30.3 三次卡死的 backtrace 結論
| 卡死 | GPU0 在跑 | GPU1 在跑 | rank0 D 執行緒停在 | rank1 D 執行緒停在 |
|---|---|---|---|---|
| A1 r32 | P-NCCL（24 SM） | D-CA（132 blocks） | probe e0（decode graph **前**） | probe e1（decode graph **後**） |
| B4 r32 | D-CA | P-NCCL | SGLang `scheduler.py:4124` `copy_stream.wait_stream(forward_stream)`（forward **後**） | SGLang `scheduler.py:4053` `forward_stream.wait_stream(schedule_stream)`（forward **前**） |
| A2 r28 | P-NCCL | D-CA | probe e0（前） | probe e1（後） |

- **同一個結構**【已證】，連同 977704、978755 一共五次：
  - D 執行緒停在 decode graph **之前**的那個 rank：它的 GPU 上只有 P-NCCL；
  - D 執行緒停在 **之後**的那個 rank：它的 GPU 上只有 D-CA。
  - 兩個 rank 的 D 執行緒都在 `cuEventCreate` 等 driver 的 rwlock 寫鎖；兩個 rank 的 P 執行緒都在 breakable cuda graph 逐層 replay 的 `cuGraphLaunch` 裡 `pthread_cond_timedwait`。
- **建 event 的不只是 probe**【已證】：torch 的 `Stream.wait_stream()` 每次呼叫都 `record_event()` → 新建 event → `cuEventCreate`。SGLang 自己的 run_batch 每個 decode 步至少兩次（4053、4124）。所以 probe 不是必要條件，只是多了建 event 的次數（A 卡得比 B 頻繁：A 2/2＋前四次 4/4，B 1/5）。
- **gdb 全執行緒（新證據）**【已證】：每個行程只有兩條執行緒在 CUDA API 裡，就是上面的 P（cuGraphLaunch）與 D（cuEventCreate）。
  - NCCL proxy 執行緒閒置：`ncclProxyGetPostedOps` 在 cond_wait、`ncclProxyService(UDS)` 在 poll、`ncclIbAsyncThreadMain` 在 read。
  - CUDA driver 自己的執行緒（`cuda-EvtHandlr`、`cuda0000…`）在 poll。
  - c10d 的 watchdog／heartbeat 在 cond_timedwait。
  - ⇒ 「driver 鎖的持有者是 P 執行緒（在 cuGraphLaunch 裡持讀鎖、等待時不放）」由排除法成立：沒有別的執行緒在 libcuda 裡。從「推論」升為「強推論」；gdb 拿不到 libcuda 的符號，不能直接讀鎖。
- **等待環（更新）**：
  1. 「D 在 graph 前被擋」的那個 rank：P 的 graph launch 在等，因為它自己的 P stream 頭是自旋中的 P-NCCL，佇列塞滿，這是普通 backpressure〔推論〕。等待期間持有讀鎖，所以 D 的 `cuEventCreate` 拿不到寫鎖，D graph（含 D-CA）沒有發出。
  2. 另一個 rank 的 D-CA 因此永遠等不到夥伴，一直自旋。
  3. 那個 rank 的 P 執行緒也卡在 `cuGraphLaunch`，GPU 上卻沒有任何 P kernel，所以它的 P-NCCL 沒有發出 → 第 1 步那個 rank 的 P-NCCL 等不到夥伴。
  - **未解釋**：第 3 步的 P launch 為什麼被擋。SM 有空、P stream 上沒有 kernel；microbench（§28）已排除「自旋 kernel 擋住共用佇列」。
- **goodput（B 臂）**：所有 PRIO 臂在 (a) 的格點 24／28／32 上 v1 達成率都不到 90%（r24：B 0.78–0.80、C 0.78–0.80、A 0.78–0.80），goodput 都是 <24 req/s，三種 probe 模式沒有差別。
  - 對照 978755：PRIO v1@90 = 22.36；同一 job 的 mixed r24 = 1.00、r28 = 0.70。
  - output throughput r24：B 5,770–5,775 tok/s，A 5,774 tok/s。probe 不影響效能。

### 30.4 這代表的修法方向（提案，未做）
環上「CPU 那一邊」的機制已經清楚：**D 執行緒在熱路徑上任何一次 `cuEventCreate`（或其他要寫鎖的 driver 呼叫），撞上 P 執行緒卡在 `cuGraphLaunch` 裡持讀鎖**。打斷環有三種做法：
- **(c+) D 執行緒熱路徑上完全不呼叫要寫鎖的 driver API**：
  - 包含 SGLang 的 `wait_stream`（改成用預建 event 的 record＋wait；wait_stream 的 event 用完即丟，重用是安全的）、ph41t 的 rb 計時與 `last_dec_ev`、延遲釋放的 tag、probe；
  - 需要先找齊所有要寫鎖的呼叫（cudaMalloc、cudaFree、cudaEventCreate/Destroy、graph instantiate 等）。成本：中。風險：漏一個就還是會卡，只是頻率變低。
- **(f) P 執行緒不在 launch 裡阻塞**：
  - P 每層 launch 之前先確認上一層的 collective 已經完成或已發出，用 query 而不是 sync，讓 P 的佇列永遠不會塞滿到 launch 阻塞；
  - 會削弱 P 的 CPU 前置。成本：中；P 的 throughput 損失要量。
- **(g) 兩個 rank 的 D 與 P collective 全序**（§26 的 (b)）。成本：高。
- 建議下一步：先用 0 SU 讀碼列出 D 執行緒熱路徑上所有會拿寫鎖的 driver 呼叫，評估 (c+) 的完整性；同時想清楚第 3 步（D-CA 那一側 P launch 被擋）的機制。

## §31 0 SU 讀碼結果＋下一步登記（2026-12-07，協調者裁定：先讀碼，再挑 (h)／(c+)／(f)）

### 31.1 協調者線索 1：P 的 wait_stream 等的是誰
- P 執行緒的 `run_batch` 走 `enable_pdmux and is_split_prefill()` 分支（py-spy：`scheduler.py:4144`）【已證】：
  - `resolve_forward_inputs`：prefill 只做 pinned H2D，沒有 wait；
  - `tp_worker.forward_batch_split_prefill`：ph41t PGRAPH 版，直接呼叫 `model_runner.forward`；
  - `_copy_auxiliary_output_to_cpu`。
  - 這一支**沒有** `wait_stream`。協調者指的那兩處（4053、4124）在 overlap 分支，只有 D 走。另外 P 執行緒設了 thread-local `no_overlap`。
- P 的 forward 路徑：breakable cuda graph 的 replay 只是「segment replay＋break 函式」，沒有 wait_stream。
  - 它的 wait_stream hook 只在 capture 期間作用；
  - qwen3 的 alt_stream 只在 capture 模式（graph 內）使用，replay 時不碰共用的 alt stream。
- ph41t 的 P worker：除了 prefill 開頭的 fence 4 `prefill_stream.wait_event(alloc_ev)`，沒有其他 P 等別的 stream。`alloc_ev` 記錄在 side stream，side stream 上沒有任何等 D 的程式碼。
- **修正 §28.2 的一個論證**：§28.2 說「P 在中間層、不在開頭 ⇒ fence 4 不是 GPU0 P 的頭」不成立。launch 是非同步的，P 執行緒在 launch 中間層，不代表 GPU 上 P stream 已經越過開頭的 wait。撤回這條，改為「side stream 上沒有等 D 的程式碼」。
- **結論**：沒找到顯式的「P 等 D」。「D-CA 那一側 GPU 上 P stream 的頭是一個等不到的 wait」仍是開放問題，wait 是什麼未識別。

### 31.2 最符合證據的機制 H1'（推論，用 microbench v2 測）
- §28 的 microbench 裡，D stream 上自旋 kernel 之後**沒有東西**。真實的 decode graph 在 CA 之後還有大量 kernel，每一個都依 stream 順序等 CA 完成。
- 若 D 的工作與 P 的工作共用一條硬體佇列，排在佇列頭的是「CA 之後、等 CA 完成的 D kernel」（不是已全部派發的 CA 本身），P 的工作在它後面就派不出去。
  - 結果：SM 有空卻沒有 P kernel，P 的佇列塞滿，cuGraphLaunch 持鎖阻塞。
  - 這能同時解釋 D-CA 那一側的每一個觀察。
  - green ctx（spread40）在三個高負載 job 都沒卡，也符合：P、D 在不同 context。
- **microbench v2（單卡、約 2 SU，不是 serving，可並行）**：同一套 bench，D graph = 自旋＋**64 個依序等它的小 kernel**（`--dsucc 64`）。

| 臂 | connection | 佈局 | 用途 |
|---|---|---|---|
| c1_pos2 ×3 | 1 | raw:0:1 | 新正對照：D 有後繼時，同一條佇列會不會擋住 P |
| c1_torch2 | 1 | torch:0 | server 佈局 |
| c8_nosucc_ctrl | 8 | raw:0:1、無後繼 | 重現 §28（預期 progress） |
| c8_sweep2 | 8 | raw:G:1，G = 0–16 | 分配規則（現在有機會看到 stall） |
| c8_torch2 ×8 | 8 | torch:K，K = 0–7 | server 的 stream 佈局 |
| c32_torch2 ×4 | 32 | torch:0–3 | 調高 connection |
| c1_gctx2 ×3、c8_gctx2 ×3 | 1／8 | 兩個全 SM green ctx | (h) 是否分開佇列 |

- **事前判讀（只做描述，不卡住 (h) 的真實系統測試）**：
  - c1_pos2 3/3 stall ⇒ 「依賴後繼造成同一佇列的隊頭阻塞」重現【可證】；否則 H1' 在佇列層級不成立，回報。
  - c8_torch2 有 stall ⇒ server 的 stream 佈局本身就會共用。全 progress ⇒ 共用若存在，只能來自 graph launch 的內部 stream，bench 測不到。
  - c8_gctx2 3/3 progress ⇒ (h) 的兩個 context 在有後繼時也分開佇列。

### 31.3 選 (h)
- **為什麼選它**：
  - 唯一有真實系統支持的候選：分開 context 的 green ctx 在 977704 C、978755 (a)(c) 的高負載都沒卡；
  - §28 顯示兩個全 SM green ctx 在 connection 8 下保住優先權（2.70，有優先權參考 2.81）；
  - 改動小，只換 PRIO 建 stream 的方式。
- **(c+) 與 (f) 的問題**：(c+) 要找齊 D 路徑上所有要寫鎖的呼叫，漏一個就還是會卡；(f) 的 P 效能代價要另外量。兩者先保留。
- **(h) 的實作與事前登記**寫在 §32，投之前完成。

## §32 修法 (h)：PRIO 的 P、D 各放一個全 SM 的 green context（事前登記，2026-12-07）

### 32.1 實作
- **make_ph41t S13**：`VP_PRIO_GCTX=1` 時，PRIO overlap 分支的 prefill／decode stream 改由 `VP_PQ_LIB` 的 `pq_gc_full_dev(gpu_id, lo, dprio)` 建立。
  - 在 rank 自己的 device 上（明確用 `cuDeviceGet(gpu_id)`，不用 current context）建兩個 green context，各涵蓋全部 SM、不切；
  - prefill stream（優先權 0）在 context A，decode stream（優先權 −3）在 context B；用 torch `ExternalStream` 包起來。
  - 每個 rank 印出 `[vp_pdmux] PRIO green ctx (h): device … sms …`。
- **S14**：把 `xstate`、`alloc_side` 的參考交給 watchdog（不在熱路徑加任何 driver 呼叫）。
- **pyhook46v7**：
  - ph41t 重新生成（md5 85c6d21e）。**A 臂的 hook md5 也因此改變**；沒有 `VP_PRIO_GCTX` 時，邏輯與 v6 完全相同（diff 只有 S13 的 if／else 與 S14 的一行）。
  - tp2_probe v7：卡死時，在 hang_diag 之後，用一條 join 20 s 的輔助執行緒逐一 query：prefill／decode／side／schedule／forward／copy stream 是否閒置，`alloc_ev`、`last_dec_ev` 是否完成。每個結果一回來就記錄，所以若某個 query 卡住，看得出是哪一個。這是協調者線索 1 的直接觀測。
- **其他**：jsrv49 = jsrv48 加 `_gx` 後綴（設 `VP_PRIO_GCTX=1 VP_PQ_LIB=$VP_DIR/vp_pq_h.so`，凍結的 .so 副本）。job：`jobs/mg_p2h.job.sh`。

### 32.2 臂與統計設計（協調者第 3 點：用 probe 開當壓力組態）
- **順序**：A1, H1, H2, H3, H4, H5, A2；每次各自重啟 server，暴露量同前：warm＋(a) r24／r28／r32 各 1000 個請求。
- **probe 全部開著（v5 行為）**：
  - A = PRIO 原版；
  - H = PRIO＋(h)。
- **A 的 probe 開歷史**：前四次 4/4、981951 的 2/2，共 6/6 卡。單序列卡住機率的 95% 單側下界 = 0.05^(1/6) = **0.61**。
  - 若 H 跟 A 一樣容易卡，5 次都不卡的機率 ≤ 0.39^5 ≈ **0.9%**。
- **之後的出貨組態確認**（probe 關，另一個 job，這次不投）：B 的卡死率約 1/5。要在 5% 水準拒絕「跟 B 一樣」，需要連續 n 次不卡，(4/5)^n ≤ 0.05 ⇒ **n = 14**。

### 32.3 事前判讀
- **H 5/5 不卡、A 至少 1 次卡、優先權保住** ⇒ (h) 打斷了死結（壓力組態）。下一步是出貨組態的 14 次確認，再進 TP2 正式量測。
- **H 有任何 1 次卡** ⇒ **停下回報**。這也代表 spread40 不卡的原因不只是「分開 context」（它同時切了 SM）。
- **A 兩次都不卡** ⇒ 暴露量不足，回報。
- **優先權保住的條件**（沒保住就算死結消失，也只能回報，不算通過）：
  - H 在 r24 的 median TPOT ≤ 今天 12 個同節點 PRIO 臂的最大值＋全距 = 13.71＋0.11 = **13.82 ms**；
  - H 在 r24 的 P99 ITL ≤ 23.88＋1.71 = **25.59 ms**。
  - 「全距」取自 981951 的 12 臂（TPOT 13.60–13.71、P99 ITL 22.17–23.88）。
  - 若優先權沒保住，D 會被 P 擠（§28 的 q_c1_gctx 是 40 倍），TPOT 會明顯跳高。
  - E5（D probe 增量）只記錄。
- **有效條件**：
  - 每臂的 rank check 0 不一致；
  - 兩個 rank 都印出 green ctx 那一行，device 等於該 rank 自己的 GPU，SM = 132；
  - 投遞後在第一個 H 臂的 server log 確認。若不符，取消並回報。
- **成本**：7 次 server 啟動，約 50 分鐘，上限 1.5 小時；2 GPU、billing 10 ⇒ 約 45 SU，最壞 75 SU。
- **投遞前先 squeue**：PP 評估 agent 的 serving job 在跑時不投，serving 一次一個。

## §33 microbench v2（982526）結果：**加了依賴後繼也不擋 ⇒ H1' 在佇列層級不成立**（2026-12-07）
- job 982526，1 GPU，3 分 58 秒，billing 4 ⇒ **約 1.3 SU**。40 個子項全部 rc=0。結果在 `results/mg/pq2_982526/`。
- **結果**【已證】：D graph = 自旋＋64 個依序等它的小 kernel，所有組態下 P 都照常前進（win/base 0.997–1.005）：
  - connection 1 的正對照 c1_pos2 3/3、c1_torch2；
  - connection 8 掃描 G = 0–16、server 佈局 torch:0–7；
  - connection 32；
  - 兩個全 SM green ctx（connection 1 與 8 各 3 次）。
  - 最長 P launch ≤ 0.14 ms，最長建 event ≤ 0.12 ms；D 在 3000 ms 準時排空。
- **判讀**：
  - 「同一條硬體佇列裡，等 CA 完成的後繼 kernel 擋住 P」在 H200 上不成立。連 connection 1 都不擋，代表 stream 之間的依賴不是靠硬體佇列的隊頭阻塞實現的【推論】。
  - D-CA 那一側「SM 有空、沒有 P kernel、P 卡在 cuGraphLaunch」的原因仍然**未解釋**；單卡 bench 兩次都沒重現。
  - 剩下的差別：真實的 P graph 裡有 collective、有兩張卡、有 NCCL、有 breakable graph 的 eager break。
- **對 (h) 的影響**：(h) 的理由只剩真實系統的經驗證據（分開 context 的 green ctx 在高負載沒卡過），沒有機制支持。§32 的登記不變；卡死時 v7 的 stream／event 狀態 query 會直接看 P stream 是否閒置。

## §34 983918 結果：**H（修法 (h)）5 次卡 1 次 ⇒ (h) 不成立 ⇒ 停**（2026-12-07）
- job 983918，2 GPU，46 分 03 秒，billing 10 ⇒ **約 38 SU**。job 沒有提早停：7 臂照順序全部跑完，卡死的那一臂由 watchdog 結束。
- 結果在 `results/mg/p2h_983918/`（已去個人路徑）。

| 臂 | warm | r24 | r28 | r32 |
|---|---|---|---|---|
| A1（原版，probe 開） | ok | ok | **HANG** | （server 已停） |
| H1、H2、H4、H5（(h)，probe 開） | ok | ok | ok | ok |
| **H3** | ok | ok | ok | **HANG** |
| A2 | ok | ok | **HANG** | （server 已停） |

- **卡死次數**：A 2/2（probe 開的歷史累計 8/8）；**H 1/5**。
- **有效條件**【已證】：
  - 每臂的 rank check 都是 0 不一致；
  - 5 個 H 臂兩個 rank 都印出 green ctx 那一行（device 0／1 各自對應、132 SM）；
  - 三次卡死都有 gdb、cuda-gdb 與 v7 狀態 query。
- **優先權保住**【已證，照 §32.3】：H 在 r24 的 median TPOT 為 13.41–13.48 ms（門檻 ≤ 13.82），P99 ITL 22.56–23.51 ms（門檻 ≤ 25.59）。H 在 r28／r32 的 throughput 也與 A 相同（r28 6,826–6,841 tok/s）。
- **判讀**：H 有 1 次卡 ⇒ **停下回報**。(h)（分開 context、不切 SM）沒有打斷死結，只可能降低頻率（A 8/8 對 H 1/5，差別在統計上成立，但不是修好）。
  - 照 §32.3，這也代表 spread40 不卡的原因不只是「分開 context」，而是**切了 SM**。

### 34.1 v7 狀態 query（協調者線索 1 的直接觀測，三次卡死都一樣）【已證】
| 卡死 | 只有 D-CA 在跑的那一側 | 只有 P-NCCL 在跑的那一側 |
|---|---|---|
| A1 r28 | rank0：P stream **未閒置**、D stream 未閒置、alloc_ev 完成、last_dec_ev 完成 | rank1：P 未閒置、D 閒置 |
| H3 r32 | rank1：同上（P 未閒置、D 未閒置、兩個 event 都完成） | rank0：P 未閒置、D 閒置 |
| A2 r28 | rank0：同上 | rank1：同上 |

- side、schedule、copy stream 在兩側都是閒置的；query 本身沒有被卡住（20 s 內全部回來）。
- **⇒ D-CA 那一側，P stream 上有待執行的工作，SM 上卻沒有任何 P kernel，而已知的 event 依賴（fence 4 的 alloc_ev、last_dec_ev）都已完成。** P 不是在等我們程式碼裡任何已知的 event。
- **新的最可能解釋（推論，未證）**：P stream 頭的下一個 kernel 是「排不上去」的形狀，例如佔滿整個 SM 暫存器（每 SM 1 個 CTA）的 FP8 GEMM／MoE kernel，或要求同一 GPC 內多個 SM 同時空出的 thread-block cluster。
  - D-CA 每個 SM 放 1 個 block，佔了 128/132 個 SM；剩下 4 個空 SM 分散在不同 GPC，也不夠放一個 cluster。
  - 所以 P 的 kernel 永遠排不進去：SM「有空」是指數量，不是指形狀。§26 只檢查了 NCCL kernel 能不能共駐，沒有檢查 P stream 上其他 kernel。
  - 這也解釋：(h) 不切 SM 所以照卡；spread40 切了 SM（P 有自己的 92 個 SM）所以不卡；單卡 microbench 的 P kernel 太小所以重現不了。
- **下一步提案（未做，等裁定）**：
  1. 0 SU：查 prefill graph 中 all-reduce 之後的第一個 kernel 的資源需求（cuobjdump／ncu 的 regs、smem、cluster dim）。
  2. 單卡 microbench v3（約 1 SU）：D 自旋佔每個 SM 1 個 block，P 換成「全 SM 暫存器」或 cluster kernel，預期 connection 與 context 不論怎麼設都會卡，作為這個機制的正對照。
  3. 修法方向回到「保證 P 有可用的 SM」：要嘛限制 D-CA 的 CTA 數，讓出整個 GPC（協調者原本的 (a)，但約束是形狀而不是數量）；要嘛就是 green ctx 切 SM（spread40）。

## §35 0 SU 檢查結果與 microbench v3 預先登記（2026-12-07）

### 35.1 0 SU 檢查：九次卡死的 SM 佔用（cuda-gdb dump 全部重新解碼）【已證】
| 卡死 | D-CA 側：CA 所在 SM 數 | D-CA 側：完全空著的 SM | P-NCCL 側 |
|---|---|---|---|
| 977704 pn | 128 | 112, 113, 124, 126 | NCCL 24×544，SM 0–11、16–27，**cluster dim (4,1,1)** |
| 977704 | 128 | 31, 93, 106, 107 | 同上 |
| 978755 B | 128 | 106, 107, 124, 126 | 同上 |
| 981951 A s1／s2 | 125／123 | 96, 110, 111, 117, 119, 121, 123／96, 97, 110, 113, 115, 117, 119, 121, 123 | 同上 |
| 981951 B s4（probe 關） | 128 | 106, 107, 124, 125 | 同上 |
| 983918 A1 s1 | 128 | 108, 109, 124, 126 | 同上 |
| 983918 A2 s2 | 126 | 6, 10, 11, 17, 22, 23 | 同上 |
| 983918 H3 gx_s3 | 127 | 98, 99, 113, 121, 123 | 同上 |

- 修正 §34 的說法：CA（grid 132）不是「每個 SM 1 個、佔 128 個」。實際放在 123–128 個 SM 上，有的 SM 放了 2 個 CTA，**每次都留 4–9 個完全空的 SM**。
- **所以只要 P 下一個 kernel 能用單一 SM，它就會慢慢前進，不會零進度。** 「整 SM 暫存器的 GEMM 排不上」這個解釋不成立（例如 168 reg × 384 thread、約 216 KB smem 的 FP8 GEMM：空 SM 上照樣能跑）。
- 能解釋「SM 有空卻零進度」的只有：**需要同一 GPC 內好幾個 SM 同時空出的 kernel**，也就是 thread-block cluster。
- 九次卡死中，P-NCCL 側跑的 NCCL all-reduce 都是 `cluster dim (4,1,1)`。NCCL 2.29.7 在 sm90 預設 CGA cluster 4。
  - 對側的 P stream 上，同一個 all-reduce 要放 6 個 4-SM cluster。
  - 空出的 SM 數量雖然有 4–9 個，但分散在不同區段，**看起來湊不出 4 個在同一 GPC**。這要靠下面的 GPC 對照表確認；九次卡死發生在不同的卡上，所以這只是近似檢查。
- 其他 kernel 的資源：
  - NCCL `AllReduce_Sum_bf16_RING_LL`：REG 96、static smem 14,144 B（cuobjdump）；
  - DeepGEMM `sm90_fp8_gemm_1d2d_impl`：有 TMA multicast，cluster ≤ 2。
  - 每次卡死的空 SM 裡幾乎都有相鄰的一對（98/99、106/107、108/109、10/11），所以 cluster-2 kernel 多半排得上，**最可能的擋點是 NCCL 的 cluster-4**【推論】。
- NCCL 有 `NCCL_CGA_CLUSTER_SIZE` 這個 env（`strings libnccl.so.2` 有 `NCCL_CGA_CLUSTER_SIZE` 與 `Comm config CGA cluster size set to %d`）【已證】。
- **更新後的循環（推論）**，形狀是 D-CA 側那一環，driver lock 是 P-NCCL 側那一環：
  1. D-CA 側：CA 在等對側 D 的 CA；
  2. 對側 D 卡在 `cuEventCreate`，在等 driver lock；
  3. 對側 P 的 `cuGraphLaunch` 持有該 lock、阻塞，在等 NCCL 完成；
  4. 對側 NCCL 在等 D-CA 側的 NCCL；
  5. D-CA 側的 NCCL（cluster 4）因為 CA 佔著 SM，放不進任何 GPC。
  - 這也解釋：spread40（P 有 92 個專屬 SM）不卡；(h)（不切 SM）照卡；v1／v2 microbench 的 P kernel 不是 cluster，所以重現不了。

### 35.2 microbench v3（job `mg_pq3`，1 GPU，獨立二進位 `src/pd/pq3.cu`，不經 SGLang）
- **GPC 對照表**：cluster K = 16／8／4／2 的 kernel 各跑 3 次，每個 SM 1 個 CTA，記下每個 cluster 的 `%smid`。用 union-find 合併成 GPC 分組（`pq3_plan.py`）。同一個 job 拿這張表定出兩個空 SM 集合：
  - **SCAT**：5 個 SM，分散在 4 組，沒有一組有 4 個（模仿真實卡死）；
  - **GRP4**：一個實際觀察到的 cluster-4 的 4 個 SM。
- **D**：仿 CA 的自旋 kernel，grid 132 × 256 thread，38 reg（實際 CA 35 → 兩者都進位成 40），無 smem，最高優先權。落在「空 SM 集合」上的 CTA 立刻退出，其餘自旋 2,000 ms。先確認 132 個 CTA 都啟動、再等 20 ms，才發 P。
- **P**：仿 NCCL 的 kernel，24 × 544 thread，95 reg，smem 15,168 B（cuobjdump 確認，與真的 NCCL kernel 相同），在最低優先權的另一條 stream。
  - cluster 4（`nccl4`）或不用 cluster（`nccl1`）；
  - 負對照是 1×128 的小 kernel（`small`）。
- **判讀量**：`lead_first_ms` = 自旋結束時間 − P 第一個 CTA 開始時間（兩者都是 globaltimer）。
  - **stall**：< 1 ms，P 等到 D 結束才開始；
  - **progress**：> 100 ms；
  - 其餘是 partial。
  - 同時記下實際空著的 SM（`free_actual`），確認佈局如設計。
- **lock 環節**：stream S 上先放一個 3,000 ms 的自旋 kernel。P 執行緒不停對 S 做 `cudaGraphLaunch`（每張 graph 32 個小 kernel，上限 10 萬次），E 執行緒每 1 ms 做 `cudaEventCreate`／`Destroy`（DisableTiming，跟 torch 一樣），記錄兩邊的最長延遲。connection = 8（與 server 相同）。

### 35.3 預先登記的預期與判讀
| 臂 | 空 SM | P | 次數 | 預期（機制成立時） |
|---|---|---|---|---|
| S1 正對照 | SCAT | nccl4 | 3 | **stall** 3/3 |
| S2 | SCAT | nccl1 | 3 | progress 3/3（不用 cluster 就排得上） |
| S3 | GRP4 | nccl4 | 3 | progress 3/3（空出整組就排得上，等於「讓出整個 GPC」修法的預測） |
| S4 負對照 | 無 | small | 3 | progress 3/3（共駐沒問題） |
| S5 資訊 | 無 | nccl1 | 3 | 不登記方向：NCCL-like CTA 能否與 CA-like CTA 共駐同一 SM（決定只把 cluster 設成 1 夠不夠） |
| S6 資訊 | 無 | nccl4 | 1 | 不登記 |
| S7 資訊 | 九組實際卡死的空 SM | nccl4 | 各 1 | 用本卡的 GPC 表判斷：組內 < 4 個的預期 stall，≥ 4 個的預期 progress（不同卡的 floorsweeping 不同，只當參考） |
| L1 | — | 32-kernel graph | 3 | 若 lock 環節成立：`cudaGraphLaunch` 某次之後阻塞到自旋結束，且同一時間 `cudaEventCreate` 也阻塞（> 10 ms） |
| L2 | — | 1-kernel graph | 1 | 同上 |

- **形狀機制【已證】的條件**：S1 3/3 stall，且 S2、S3、S4 全部 progress，且 `free_actual` 與設計相符。
  - S1 不 stall ⇒ cluster 假說不成立，停下回報。
  - S1 stall 但 S2 或 S3 也 stall ⇒ 擋點不只 cluster（可能是共駐限制），停下回報。
- **lock 環節**只用來決定死結的另一環是否也在單卡重現：
  - L 成立 ⇒ 兩環都有單卡證據，整個循環仍標【推論】，要等修法在真實系統打斷它才算證實；
  - L 不成立 ⇒ 另一環照記「未解釋」。修法只要打斷形狀那一環就夠，不受影響。
- **成本**：約 3–5 分鐘，billing 4 ⇒ < 0.5 SU。

### 35.4 修法候選（照一般性排序；microbench 結果出來再定，之後先登記壓力測試才投 serving）
1. **`NCCL_CGA_CLUSTER_SIZE=1`**：NCCL 原生開關，沒有調過的常數，不依賴 workload 或 GPC 拓樸。前提是只要有任一 SM 能放 NCCL CTA 就能前進：
   - 九次卡死都有 ≥ 4 個空 SM；
   - S5 決定「完全沒有空 SM 時能否共駐」。若 S5 stall，這個修法對「CA 剛好佔滿 132 個 SM」的情況沒有保證，要和第 2 項並用。
   - 代價：NCCL prefill all-reduce 可能變慢，需要量測。
2. **限制 custom AR 的 grid，讓出至少一整個 GPC**：要依 GPC 表決定數字，屬於硬體拓樸常數，一般性較低。
3. **green ctx 切 SM（spread40 型）**：已知不卡，但 D 失去整卡、吞吐較低。
4. 不採用：只消除 probe 的 event（§30 已證不夠）。

## §36 microbench v3（987998）結果：**負對照失效 ⇒ shape 部分無效，停下回報**；lock 環節在單卡重現（2026-12-07）
- job 987998，1 GPU（25a-hgpn022），2 分 03 秒，billing 4 ⇒ **約 0.14 SU**。33 個子項全部 rc=0。結果在 `results/mg/pq3_987998/`。
- **shape 臂：24/24 全部 stall**，包含：
  - 負對照 S4（1×128 小 kernel、無 cluster）3/3 stall；
  - S2（無 cluster）、S3（空出實測 cluster-4 的 4 個 SM）也都 stall。
  - 每一臂 P 的第一個 CTA 都在自旋結束後 0.01 ms 才開始。
  - 佈局本身符合設計：132 個 CTA 全部啟動，`free_actual` 等於要求的集合，沒有 SM 放 2 個。
- **判讀**：照 §35.3，S4 失效 ⇒ 這個 harness 下「P 在自旋期間完全不能啟動」，跟 kernel 形狀無關。**S1 的 stall 不能當作 cluster 機制的證據**。
  - 與 v1／v2 的差別：這次 P kernel 在該行程中**第一次**發射時，自旋 kernel 已經在跑；v1／v2 的 P kernel 都先跑過或先 capture 過。
  - 最可能是 CUDA lazy module loading（CUDA 12.2+ 預設 LAZY）在第一次發射時載入 kernel，要等裝置上的工作完成【推論，未驗】。
  - 修正版：發射前先把每個 kernel 都暖身一次，或設 `CUDA_MODULE_LOADING=EAGER`。約 0.15 SU，等裁定。
  - 真實 server 的 kernel 都已在 graph capture 時載入，所以這個 artifact 不代表真實機制。
- **GPC 對照表**（這張卡）【已證】：
  - cluster 以 SM「對」為單位，同組的對以 16 為間隔，例如 {2,3,18,19,34,35,…,106,107}；共 7 組 16 個 SM、1 組 8 個（0,1,16,17,32,33,48,49）。
  - SM 120–131 的 6 對沒有跟任何組合併（只出現在 cluster-2）。
  - 用這張表看九組實際卡死的空 SM：同一組內最多 2–3 個，**沒有一組湊到 4 個**。這與 cluster-4 假說一致；但卡死發生在別張卡上，只當參考。
- **lock 環節：在單卡重現**【已證，microbench】：
  - stream S 被 3,000 ms 的 kernel 擋住時，`cudaGraphLaunch` 到第 1,021 次（2.2–3.6 ms 時）開始阻塞，一次卡 ≈ 2,998 ms，直到 kernel 結束。
  - 同一時間另一個執行緒的 `cudaEventCreate` 也阻塞 ≈ 2,992–2,997 ms。
  - 32-kernel graph 3/3、1-kernel graph 1/1 都一樣。
  - ⇒ 「P 對被擋住的 stream 持續 launch graph → launch 佇列滿 → `cuGraphLaunch` 阻塞並持有 driver lock → D 的 `cuEventCreate` 跟著阻塞」這一環，在無 NCCL、無 SGLang 的單卡上成立。
  - 死結的 P-NCCL 側正是這個狀態：P 執行緒在 `cuGraphLaunch`，D 執行緒在 `cuEventCreate`。
- **對修法的意義（推論）**：lock 環節是 driver 行為，任何「P 執行緒對被擋住的 stream 不停 launch」都會觸發。所以除了形狀那一環，**限制 P 的 launch 深度**（例如 per-layer replay 之間等前一層的 event，不讓 P 超前排太多）也是一個一般性的修法候選：它打斷的是 lock 這一環，與 GPC 拓樸無關。

## §37 microbench v3b 預先登記（協調者裁定：重跑修正版）（2026-12-07）
- 與 §35 完全相同，只改兩點：
  - `pq3 shape` 在量測前，先在閒置的 GPU 上把 4 種 kernel（spinner、small、nccl1、nccl4）各發射一次並同步；
  - job 設 `CUDA_MODULE_LOADING=EAGER`。
  - lock 臂只留 1 次（§36 已重現）。job `mg_pq3b`。
- 預期與判讀照 §35.3。**新增的有效條件：S4 負對照必須 3/3 progress，否則整個 run 不算，停下回報，不投 serving。**

### 37.1 v3b（988019）結果：**負對照通過，形狀機制在單卡成立**【已證，microbench】
- job 988019，1 GPU，1 分 10 秒，billing 4 ⇒ **約 0.1 SU**。所有子項 rc=0，`free_actual` 每次都等於要求的集合，沒有 SM 放 2 個。結果在 `results/mg/pq3b_988019/`。

| 臂 | 空 SM | P | 結果 | 預登記 |
|---|---|---|---|---|
| S1 正對照 | SCAT 106,107,109,111,113（4 組，每組 ≤ 2 個） | nccl4 | **stall 3/3** | ✔ |
| S2 | SCAT | nccl1 | progress 3/3（lead 1,980 ms） | ✔ |
| S3 | GRP4 0,1,16,17 | nccl4 | progress 3/3 | ✔ |
| S4 負對照 | 無 | small | progress 3/3 | ✔ |
| S5 資訊 | 無 | nccl1 | **stall 3/3** | 不登記 |
| S6 資訊 | 無 | nccl4 | stall 1/1 | 不登記 |
| S7 資訊 | 九組實際卡死的空 SM | nccl4 | **stall 9/9**（本卡 GPC 表下每組最多 2–3 個） | ✔（參考） |
| L1 | — | 32-kernel graph | launch 第 1,021 次起阻塞 2,998 ms，同時 `cudaEventCreate` 阻塞 2,998 ms | 同 §36 |

- **判讀**：
  - 仿 CA 的自旋 kernel 留下分散的空 SM 時，cluster-4 的仿 NCCL kernel 一個 CTA 都排不上，直到 D 結束。
  - 改成不用 cluster、或空出同組 4 個 SM，就立刻排上。
  - 九組真實卡死的空 SM 佈局全部重現 stall。
  - 依 §35.3 的條件，**形狀機制【已證，單卡】**。
  - 整個跨卡死結循環仍是【推論】，要等修法在真實系統打斷它才算證實。
- **S5 的意義**：仿 NCCL 的 CTA（17 warps × 96 reg）**不能**和仿 CA 的 CTA（8 warps × 40 reg）共駐同一 SM。
  - 所以 `NCCL_CGA_CLUSTER_SIZE=1` 能前進的前提是「至少有 1 個完全空的 SM」。
  - 九次真實卡死都有 4–9 個空 SM，這次滿足。
  - 但若 CA 剛好鋪滿 132 個 SM，仍會卡。這是第 1 名修法的已知殘餘風險，第 2 候選（限制 launch 深度）可補。

## §38 修法 `NCCL_CGA_CLUSTER_SIZE=1` 壓力測試預先登記（協調者裁定）（2026-12-07）
- **job `mg_p2c`**，2 GPU，與 983918 完全相同的設計：
  - pyhook46v7（probe 開＝壓力組態）、(a) r24／r28／r32 × 1000、每次重複都重啟 server；
  - 臂依序 A_s1、C_s1…C_s5、A_s2。
  - C = PRIO 原版加 `NCCL_CGA_CLUSTER_SIZE=1`。驗證用另設 `NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=ENV,INIT`，只在 C 臂。
  - wrapper `jsrv50` = jsrv49 加上 `_cg1` 後綴；離線 dry-run 解析正確。
- **前置量測（成本）**：同一 job 先跑 2 GPU NCCL all-reduce 延遲（`src/pd/nccl_ar_bench.py`）。
  - bf16、4 KB 與 64–8,192 token × hidden 2048 的 payload；
  - 預設與 cluster 1 照 ABBA 順序各 2 次，每個大小取 5 組 × 200 次的中位數。
- **判讀規則**：
  - **C 0/5 卡** ⇒ 修法通過壓力測試，下一步登記出貨組態（probe 關）的 n=14 確認。
  - **C ≥ 1 卡** ⇒ 修法不成立，停下回報；照裁定才進第 2 候選（限制 launch 深度）。
  - **A 0/2 卡** ⇒ 暴露量不足，C 的 0 次不算數，回報。probe 開的 A 歷史是 10/10 卡。
- **有效條件**：
  - 每臂 rank check 0 不一致；
  - C 臂 server log 兩個 rank 都有 `NCCL_CGA_CLUSTER_SIZE set by environment to 1`；
  - 卡死時有 gdb、cuda-gdb 與 v7 狀態 query。
- **成本報告（只報，不設門檻）**：
  - NCCL AR 延遲 cluster 1 對預設（各大小，%）；
  - E5（D 探針 p50，有 P 減沒 P）C 對 A；
  - r24 median TPOT、P99 ITL、goodput 的 C 對 A。
  - 優先權門檻沿用 §32.3（r24 TPOT ≤ 13.82 ms、P99 ITL ≤ 25.59 ms）。
- **成本**：約 50 分鐘，上限 1.5 小時，billing 10 ⇒ 約 40 SU，最壞 75 SU。今日已用約 104.6 SU。
- 投遞前 squeue，serving 一次一個。

## §39 988061 結果：**C（`NCCL_CGA_CLUSTER_SIZE=1`）5 次 0 卡、A 2 次卡 1 次 ⇒ 修法通過壓力測試**（2026-12-07）
- job 988061，2 GPU（25a-hgpn038），43 分 53 秒，billing 10 ⇒ **約 36.6 SU**。7 臂照順序全部跑完，沒有提早停。結果在 `results/mg/p2c_988061/`（已去個人路徑，`score.txt` 由 `src/pd/mg_p2c_score.py` 產生）。

| 臂 | 卡死 | r24 TPOT／P99 ITL（ms） | r28 TPOT／P99 ITL | r32 TPOT／P99 ITL | r32 out tok/s | E5 增量 |
|---|---|---|---|---|---|---|
| A_s1（原版） | 無 | 13.20／22.19 | 16.61／31.38 | 17.42／32.20 | 7,176 | +2.5 µs |
| C_s1–C_s5 | **0/5** | 13.17–13.24／22.65–23.74 | 16.42–16.86／31.81–33.02 | 17.52–18.13／35.33–37.71 | 7,178–7,209 | +2.3～+4.5 µs |
| A_s2（原版） | **r28 卡** | 13.21／23.69 | — | — | — | +3.5 µs |

- **有效條件**【已證】：
  - 每臂 rank check 0 不一致；
  - 5 個 C 臂的 server log 都有 2 行 `NCCL_CGA_CLUSTER_SIZE set by environment to 1`（兩個 rank），並有 `cgaClusterSize reset to NCCL_MAX_CGA_CLUSTER_SIZE=1`；
  - A 有 1 次卡，暴露量足夠。
- **A_s2 卡死的簽名與前九次相同**【已證】：
  - rank0 跑 NCCL（24×544、cluster dim (4,1,1)）；
  - rank1 跑 CA（127 個 SM，空 SM 4, 9, 19, 22, 23 分散）；
  - v7 狀態 query 同 §34.1。
  - probe 開的 A 累計 11/12 個序列卡。
- **判讀（照 §38）**：C 0/5 ⇒ 修法通過壓力測試。
  - 若修法無效，以本 job A 的 1/2 估計，0/5 的機率約 3%；以歷史 11/12 估計，約 10⁻⁵。
  - 機制方面，cluster-4 的 NCCL 排不上分散空 SM 的那一環，已在單卡（§37.1）與真實系統兩邊被打斷。整個跨卡循環的解釋升為【已證：修法打斷它】。lock 那一環仍在，只是不再被觸發。
- **優先權（§32.3 門檻）**【已證】：C 在 r24 的 TPOT 13.17–13.24 ms（≤ 13.82 ✔）、P99 ITL 22.65–23.74 ms（≤ 25.59 ✔）。
- **成本**：
  - NCCL AR 延遲（ABBA 各 2 次）：≤ 2,048 token 的 payload −1.0%～+2.5%（雜訊內）；4,096 token +7.7%（74.0 → 79.7 µs）；8,192 token +11.2%（135.5 → 150.7 µs）。
  - serving 端：r24 無差別；throughput 各負載無差別（r32 7,178–7,209 對 7,176 tok/s）。
  - **高負載的尾巴較差**：r32 P99 ITL 35.3–37.7 對 A_s1 32.2 ms（+10%～+17%），r32 TPOT 17.5–18.1 對 17.4 ms（+0.6%～+4%）；r28 P99 ITL +1%～+5%。
  - A 只有 1 個完整的 r28／r32 樣本（另一個卡死），所以這個差距的誤差未知【只報】。
  - E5 C +2.3～+4.5 µs 對 A +2.5／+3.5 µs，雜訊內。
- **已知殘餘風險**（§37.1 S5）：若 CA 剛好鋪滿全部 132 個 SM、沒有任何空 SM，cluster 1 的 NCCL CTA 仍無法與 CA 共駐。本次與歷來九次卡死都留有 4–9 個空 SM。第 2 候選（限制 P 的 launch 深度）可補這個情況，照裁定先不跑。
- **下一步（等裁定）**：
  1. 出貨組態（probe 關）加 cluster 1 的 n=14 確認；
  2. r32 尾巴的成本若要定量，需要同 job 的 A 完整樣本，但 A 會卡，所以要用 probe 關的 A 當對照。

## §40 出貨組態確認預先登記：probe 關 + `NCCL_CGA_CLUSTER_SIZE=1`，n=14（協調者裁定）（2026-12-07）
- **job `mg_p2pc`**，2 GPU，與 988061 相同的 server 與負載設定：(a) r24／r28／r32 × 1000，每次重複都重啟 server。
  - **probe 關**（`VP_TP2_PROBE_MODE=off`，出貨組態）。
  - wrapper `jsrv51` = jsrv50 加上兩位數的重複後綴 `_s<kk>`；離線 dry-run 解析正確。
- **臂的順序**（18 臂）：A1、C1–C5、A2、C6–C10、A3、C11–C14、A4。
  - A = PRIO、probe 關：危險對照，放在開頭、中段 ×2、結尾；
  - C = A 再加 cluster 1。
- **判讀規則**：
  - **C 0/14 卡** ⇒ 出貨組態確認通過，直接進正式 TP2 量測（§41，先登記）。
    - 若修法無效（probe 關的歷史卡死率 1/5），0/14 的機率是 0.8¹⁴ ≈ 4.4%。
  - **C ≥ 1 卡** ⇒ 修法在出貨組態不成立，停下回報（第 2 候選：限制 launch 深度）。
  - **A 的卡死次數**只用來表示「這一趟確實有危險」。
    - A 4 次，以 1/5 估計，至少卡 1 次的機率約 59%。
    - 若 A 0/4，C 的 0/14 仍照記，但標明「本趟沒觀察到危險，證據只靠歷史卡死率」。
- **r32 尾巴成本**（只報，不設門檻）：
  - C 與 A 在 r24／r28／r32 的 median TPOT、P99 ITL、輸出 tok/s，各取所有完整樣本的中位數與全距，報 C 對 A 的 %。
  - A 的完整 r32 樣本若少於 3 個，標「樣本不足」。
- **有效條件**：
  - 每臂 rank check 0 不一致；
  - 每個 C 臂 server log 有 2 行 `NCCL_CGA_CLUSTER_SIZE set by environment to 1`；A 臂 0 行。
- **成本**：約 2 小時，上限 2 小時 45 分，billing 10 ⇒ 約 100 SU，最壞約 138 SU。今日已用約 141 SU。
- 投遞前 squeue，serving 一次一個。

## §41 正式 TP2 量測預先登記：PRIO＋cluster 1 對 mixed 對 green ctx（(a)(c)）（2026-12-08；只在 §40 通過時投遞）
- **job `mg_p2g5`**，4 GPU，與 978755（gate 4）完全相同的設計：
  - 槽 A（GPU 0–1）：mixed、mixed＋fusion；
  - 槽 B（GPU 2–3）：green ctx（spread40）、PRIO；
  - 各跑 (a) 8–32 × 1000、(c) 2–8 × 600；NSOLO=64。
- **只改三點**：
  - PRIO 臂改成 `_cg1`（PRIO＋`NCCL_CGA_CLUSTER_SIZE=1`）；
  - hook 由 pyhook46v5 換成 pyhook46v7（probe 開，與 978755 同為 probe 開；v7 只多了 probe 模式開關、v7 狀態 query、(h) 的 env 閘門，預設路徑相同）；
  - wrapper 由 jsrv47 換成 jsrv51。
- **計分**：同一個 gate-4 計分器 `src/pd/mg_gate4.py`（v1 @90／@99、deadline k=3；SLO＝各 workload 的 TP2 mixed 自己的 solo）。
  - 唯一改動：可選的第 3 個參數，指定 PRIO 臂名稱。指定時 PRIO 的檢查計入有效條件（978755 時因已知會卡，PRIO 只報）。
  - 不帶第 3 個參數時，對 978755 重跑的輸出與 `mg_gate4_v2.txt` 逐行相同【已證】。
- **有效條件**：
  - `GATE4 VALIDITY PASS`，PRIO 也算在內：完成數全對、0 HANG、0 RANK MISMATCH、S1 共識、D 探針有 P／沒 P 各 ≥ 30；
  - PRIO 臂 server log 有 cluster 1 的 env 行。
  - PRIO 卡死 ⇒ 修法在 4 GPU 的 job 裡失效，停下回報。
- **要回答的問題（只報，n=1，PD 臂與 mixed 在不同 GPU 對，是已登記的混淆）**：
  - (c) PRIO 對 mixed 的優勢是否保住。978755 的參考值：(c) v1@90 +6.5%、k=3@90 +26.2%；
  - (a) 各臂的 v1／k=3；
  - green ctx 與 978755 是否一致（重現性）；
  - E5／E6／E7。
- **成本**：約 1 小時 25 分，上限 1 小時 50 分，billing 20 ⇒ 約 140 SU，最壞約 183 SU。

## §42 988253 結果：**出貨組態（probe 關）＋cluster 1：C 14 次 0 卡、A 4 次卡 1 次 ⇒ 確認通過**（2026-12-08）
- job 988253，2 GPU（25a-hgpn013），1 小時 47 分 57 秒，billing 10 ⇒ **約 90 SU**。18 臂照順序全部跑完。結果在 `results/mg/p2pc_988253/`（已去個人路徑；`score.txt`、`tail_cost.txt`）。
- **卡死**【已證】：
  - **C 0/14**；
  - A 1/4（A2 在 r28 卡；A1、A3、A4 跑完）。
  - A2 的簽名與前十次相同：一側 CA 在 128 個 SM 上、空 SM 33, 48, 49, 124；另一側 NCCL 24×544、cluster dim (4,1,1)。
  - ⇒ 這一趟確實有危險，修法臂 14 次都沒卡。
  - 若修法無效（以 probe 關的歷史 1/5 估計），0/14 的機率約 4.4%；把 988253 的 A 1/4 併入，probe 關的 A 累計 2/9。
- **有效條件**【已證】：
  - 每臂 0 RANK MISMATCH；
  - 14 個 C 臂 server log 都有 2 行 `NCCL_CGA_CLUSTER_SIZE set by environment to 1`，A 臂 0 行。
- **成本：C 對 A（probe 關，A 的完整樣本 r24 4 個、r28／r32 各 3 個；C 14 個；中位數〔全距〕）**

| | median TPOT | P99 ITL | 輸出 tok/s |
|---|---|---|---|
| r24 | +0.1%（A 13.47〔13.45–13.50〕；C 13.49〔13.43–13.54〕ms） | −0.9%（23.22 → 23.01 ms，全距重疊） | 0.0% |
| r28 | +0.3% | −1.7%（30.97 → 30.44 ms） | 0.0% |
| r32 | −0.3%（17.13 → 17.07 ms） | +3.7%（A 28.00〔27.77–29.30〕；C 29.02〔27.08–30.83〕ms，全距重疊） | 0.0% |

- **判讀**：
  - 出貨組態下 cluster 1 的 serving 成本在雜訊內。r32 P99 ITL 的 +3.7% 只有 A 3 個樣本，C 的全距涵蓋 A。
  - §39 在 probe 開時看到的 r32 P99 ITL +10%～+17% 只有 A 1 個樣本，不再採信。
  - NCCL AR 延遲在 4,096／8,192 token 的大 payload 上 +7.7%／+11.2%（§39），但沒有反映在 serving 指標上。
- **結論**：修法 `NCCL_CGA_CLUSTER_SIZE=1` 在出貨組態確認通過（§40 規則）。照協調者裁定，直接進 §41 的正式 TP2 量測。

## §43 BWA M2b v2 上 TP2：設計草案（2026-12-08；0 SU 讀碼，未實作、未登記）
讀碼結果（由 Explore agent 讀，主線抽查 `tp2_route.snap` 與 ph41t 的 yield 條件）：
- ph41t（TP2 hook）只有 pyhook41 加上共識點，**沒有任何 BWA 機制**（沒有 `_VP_YK`、pacer、`VP_BWA`、控制器）。S11 在 TP>1 時明確拒絕 decode-yield 類開關。
- M2b 的階梯（pyhook45 `_apply`）：

| 階 | 做什麼 |
|---|---|
| Y1／Y2／Y4 | P 在跑時，每 k = 1／2／4 個 decode step 讓出一步（ph41y 的 yield 條件） |
| pmoe（原點） | 什麼都不做 |
| pm85／70／55／40 | 在 prefill 的 attention break 插入 GPU sleep kernel，做 duty pacing |
| pm@40 | SM 軸：40 SM 的 green ctx 加上另外 capture 的 prefill graph |

  - 所有階都有 host lead limit（≤ LEAD_K−1 個已 launch 未完成的層）。
- 控制器輸入只有完成請求的 TTFT／TPOT 區塊檢定（`pop`），加上限 prefill 側的 prefill 佇列頭等待（`head`）。
  - TTFT 來自 API server 的 datagram socket；TPOT 是本地計時。
  - 兩個 rank 的批次內容相同，但計時、socket 綁定與 log 路徑會互撞。

**設計（候選，最小改動）**
1. **控制器只在 rank 0 跑**：`_scan`、TTFT socket、SLO 檔、log 都只在 rank 0。rank 1 不建控制器執行緒。
2. **階的廣播**：在 `tp2_route.snap()` 的那一次 gloo MIN 裡多放一格。
   - rank 0 放「要求的階」（hook 的階梯 index），其他 rank 放 inf。
   - 兩個 rank 在同一迭代的迴圈頂端套用同一個階。
   - 不新增 collective，控制器執行緒不碰 gloo（否則會觸發 CROSS 檢查）。
3. **yield 必須共識**：讓出會跳過一個含 decode-group collective 的 step。兩 rank 不一致會配錯批次，可能卡死或算錯。
   - 新 generator（ph41t 加上 ph41y 的替換）把 yield 條件改成只讀共識值：
     - 「P 的 GPU 工作未完成」用 `SN` 的 `jgpu`；
     - 等待佇列長度在 snap 多放一格取 MIN；
     - `since` 計數由共識過的 decode step 推進。
   - 只在這條路徑解除 S11。
4. **pacing／lead limit** 是各 rank 本地的 GPU sleep 與 host 等待，不是 collective。兩 rank 用同一個 duty（來自共識的階）；短暫錯開一迭代只損吞吐，不影響正確性。
5. **原點 = PRIO＋`NCCL_CGA_CLUSTER_SIZE=1`**（§42）。
6. **SM 軸（pm@40）先不做**：8 階（Y1, Y2, Y4, pmoe, pm85, pm70, pm55, pm40）。
   - 理由：每 rank 要各自做 side check、green ctx、多 capture 一份 graph；prefill group 的 NCCL 在 40 SM green ctx 裡沒測過；而且 cluster 1 修法對「SM 被切」的情況沒有驗證。
   - 這是與單卡 M2b 的差異，**待裁定**。
- **驗證順序（每步過了才下一步，實作後再逐步登記）**：
  1. 0 SU 離線模擬兩 rank 的 snap 與 yield 決策序列一致（仿 sim_gate1）；
  2. 每一階固定（`VP_BWA_FIXED`）在 TP2 各跑一次短 smoke：rank check 0 不一致、0 CROSS、兩 rank 的階序列逐筆相同、無 HANG；
  3. serving：M2b-TP2 對 PRIO＋cg1 對 mixed，(a)(c)，用 gate-4 計分器。

## §44 988825 正式 TP2 量測結果：**PRIO＋cluster 1 全程不卡；(c) 優勢保住但縮小（v1@90 +3.8%、k=3@90 +10.1%）**（2026-12-08）
- job 988825，4 GPU（25a-hgpn050），1 小時 19 分 50 秒，billing 20 ⇒ **約 133 SU**。結果在 `results/mg/p2g5_988825/`（已去個人路徑），計分輸出 `mg_gate4.txt`（`mg_gate4.py . 988825 <PRIO_cg1 臂>`，PRIO 計入有效條件）。
- **有效條件**：**GATE4 VALIDITY PASS 0 failed**（PRIO 也計入）【已證】。
  - PRIO＋cg1 在 (a) r8–r32 與 (c) r2–r8 全部完成，0 HANG、0 RANK MISMATCH；
  - S1 每迭代 1 次共識（(a) 34 窗、(c) 66 窗）；
  - 兩個 workload 的 server log 各有 2 行 cluster 1 的 env 行。
  - 這是 PRIO 在 TP2 第一次跑完整個 (a) 而沒卡（之前 977658、977704、978755 三次都卡）。

**goodput（req/s；SLO＝各 workload 的 TP2 mixed 自己的 solo；n=1；PD 臂與 mixed 在不同 GPU 對，為已登記的混淆）**

| (a) | v1 @90 | v1 @99 | k=3 @90 | k=3 @99 |
|---|--:|--:|--:|--:|
| mixed | 24.83 | 24.08 | 12.41 | 9.21 |
| mixed＋fusion | 24.89 | 24.09 | 12.41 | 9.18 |
| **PRIO＋cg1** | 21.51（−13.4%） | 15.33（−36.3%） | **13.02（+4.9%）** | **12.09（+31.3%）** |
| green ctx | 21.56（−13.2%） | 15.33（−36.3%） | 8.99（−27.6%） | 8.10（−12.1%） |

| (c) | v1 @90 | v1 @99 | k=3 @90 | k=3 @99 |
|---|--:|--:|--:|--:|
| mixed | 5.46 | 5.05 | 3.27 | 3.03 |
| mixed＋fusion | 5.45 | 5.05 | 3.27 | 3.03 |
| **PRIO＋cg1** | **5.67（+3.8%）** | 5.06（+0.2%） | **3.60（+10.1%）** | 3.06（+1.0%） |
| green ctx | 5.28（−3.3%） | 4.33（−14.3%） | 3.28（+0.3%） | 3.03（0%） |

- **(c) 的 PRIO 優勢**：保住了方向（v1@90 +3.8%、k=3@90 +10.1%），但比 978755 的參考值（+6.5%、+26.2%）小【已證：本趟一次】。
  - 同一份 mixed 兩趟之間也差 −3.7%（5.67 → 5.46），PRIO 的絕對值 6.04 → 5.67（−6.1%）。
  - n=1、不同 GPU 對，分不出這是 cluster 1 的成本、節點差異，還是趟間變異【推論：§42 同節點 n=14 的 serving 成本在雜訊內，所以 cluster 1 不是主因的可能性較高，但沒證】。
- **(a)**：
  - PRIO 與 green ctx 的 v1 一樣（−13%、@99 −36%），都輸 mixed；
  - k=3（deadline）PRIO 贏 mixed（@90 +4.9%、@99 +31.3%），green ctx 輸。
  - 和 978755 同型：PRIO k=3 +5.7%；green ctx v1@90 −12.9%、k=3@90 −26.8%。
- **E5**：PRIO +3.3／+3.5 µs，green ctx +1.5／+1.7 µs，與 978755 相同。E7 ≤ 0.08%。
- **判讀**：在 TP2 上能用的 PD 臂是 **PRIO＋cluster 1**。它在 (c) 與 (a) 的 deadline 指標都贏 mixed；green ctx（40/92 固定分區）在 (c) 不贏、在 (a) 的 deadline 指標也輸。所以 BWA 在 TP2 的原點用 PRIO＋cluster 1（§43）。

### 43.1 去掉 pm@40 損失什麼（協調者要求，0 SU，2026-12-08）【已證】
- 掃描 `results/g3/` 底下所有 M2b serving 的 `*kcM2b*.bwa.jsonl`（每 50 ms 一窗，`rung` 欄位）：28 個臂，共約 64 萬窗。
  - 包含 M2b v2 四場景表（975988 (a)(c)、976076 (b)(d)）、974049／974176／974399／974809／974967、973946、975159、975301、975525、976544、976632。
  - 這些 job 都帶 `VP_BWA_SMAXIS=1`，也就是 pm@40 確實在階梯上。
- **pm@40：0 窗**（所有場景、所有負載，含 (c)）。
- 限 prefill 側（pm85／70／55／40／pm@40）合計只有 567 窗：976544 g1 292 窗、976632 g2 275 窗，都不是 pm@40。其餘 26 臂 0 窗。
- M2b v2 四場景表的逐率分佈（`committed_by_rate.txt`）只有 pmoe、Y4、Y2、Y1：
  - (a) r11 起走向 Y 側，r14–r16 到 Y1；
  - (c) 只有 r3.5–r4 到 Y4，其餘在原點；
  - (b)(d) 同型。
- **結論**：單卡 M2b 的 goodput 全部來自讓出側（Y1／Y2／Y4）與原點，pm@40 從未被選過，貢獻為 0。TP2 v1 去掉 pm@40 不損失任何已觀察到的行為，**不列為優先的後續項目**。
  - 限 prefill 側的 pacing 階也幾乎沒被用到，但仍保留在 8 階裡，與單卡一致。

## §45 BWA-TP2 v1 實作與第 1 步預先登記：離線兩 rank 決策序列一致性模擬（2026-12-08，0 SU）
- **實作**：新目錄 `src/pyhook47/`（不改 pyhook41–46）。
  - `make_ph41tb.py` 由 ph41t 產生 `ph41tb.py`。替換方式比照 make_ph41y：
    - 執行期 yield k 放在 `_VP_YK`；
    - yield 條件裡「P 還在跑」改讀共識快照 `_t2.sg("jm", job)`；
    - 只對 BWA 來源的 yield k 解除 S11；VP_PF_TRIG 在 TP>1 必須是 0。
  - `tp2_route.py`：snap 的那一次 gloo MIN 多一格「rank 0 要求的階」，共識後兩 rank 在同一迭代套用。
  - `bwa_tp2.py`：由 pyhook45 的 BWA 區塊改寫：8 階、無 SM 軸，控制器、完成請求掃描、TTFT socket、SLO、log 都只在 rank 0。
- **第 1 步：`src/pyhook47/sim_rung.py`**，2 行程、gloo、只用 CPU，每 rank 20,000 迭代：
  - rank 0 的假控制器在任意時刻改要求的階，包括 snap 進行中、同一迭代改多次；
  - 假的 in-flight prefill 在兩 rank 不同時刻完成。
- **預期與判讀**：
  - 正向：兩 rank 每迭代的（共識階、yield k、yield 決策）序列逐筆相同，rank 1 沒有控制器。
  - 負對照：yield 條件改讀本地即時旗標時，至少出現 1 次不一致，證明模擬抓得到分歧。
  - 兩者都成立才進第 2 步（固定階短跑）；否則停下回報。

### §45.1 第 1 步結果（離線模擬，0 SU）
- 【已證】正向通過：
  - 兩 rank 各 20,000 迭代，（共識階、yield k、yield 決策）逐筆相同。
  - 每迭代只有 1 次 collective；共識階變更 6,108 次，k 值出現 {0,1,2,4}，yield 843 次。
  - rank 0 寫 slot 約 270 萬次，其中約 182 萬次發生在 snap 的 collective 進行中，3,836 個迭代內寫入 ≥2 次。
  - rank 1 沒有控制器，寫 slot 0 次。
- 【已證】負對照：yield 條件改讀本地即時旗標時有 91–107 個迭代不一致（兩次執行），模擬抓得到分歧。
- 【已證】tp 1 路徑直接套用，snap 沒有 collective，行為同 pyhook45。
- 產生檔 `ph41tb.py`：md5 ce70f8e6…，來源 ph41t md5 85c6d21e…，共 8 處替換。
- 與 §43 不同的地方：
  - SM 階在任何 tp 都拒絕；
  - TP>1 時初始階在第一次 snap 套用（pyhook45 是在第一次 prefill）；
  - TP>1 但沒有 CPU group 時直接 raise。
- 尚未做：`ph41tb.py` 還沒接 sglang 實跑過，由第 2 步驗證。
- 判定：通過，進第 2 步。

## §46 第 2 步預先登記：固定階 TP2 短跑（`jobs/mg_bwa2s.job.sh`，pyhook47 + jsrv52 `_kd`）
- **配置**：1 節點 4 GPU，兩個 TP2 slot 並行（各自的 GPU 對與 10 CPU）。
  - origin＝PRIO + `NCCL_CGA_CLUSTER_SIZE=1`；probe 開（rank check、CROSS、hang 診斷）。
  - slot A（wl a）：Y1、Y4、pm85、pm55 固定階，加 M2b 控制器。
  - slot B（wl a）：Y2、pmoe、pm70、pm40 固定階；之後 wl c 跑 M2b。
  - 短跑：(a) rate 16、24 各 300 req；(c) rate 4、6 各 150 req；solo 16。
  - 控制器 SLO＝988825 TP2 mixed solo：(a) TTFT 245 ms、TPOT 26.1 ms；(c) 831 ms、27.2 ms。
- **SU**：今日已用 223；本 job 預估約 45 分≈75 SU，`--time` 1:15 撞滿最壞 125 SU。合計 <2,400。
- **通過條件**（全部要成立；任一不成立就停下回報，不進第 3 步）：
  1. 每個 arm 完成，沒有 HANG、RANK MISMATCH、CROSS，也沒有 `Error in sitecustomize`。
  2. 每個 arm 兩個 rank 的 `bwa rung -> i at iteration n (agreed)` 序列逐筆相同；固定階 arm 只有 1 次套用，且 index 正確。
  3. `[vp_pdmux] prefill launches N … decode yields Y`：同一個 N，兩 rank 的 Y 相同。
  4. rank 1 印出 no controller；rank 0 只有 1 個控制器。
  5. M2b arm 至少換階 1 次。如果整段都沒換階，就判定「一致性已證但動態路徑未實測」，回報後再決定。
- **只報告、不當閘門**：各階的 TTFT 與 TPOT 方向。
  - 預期 Y 階 TTFT 下降、TPOT 上升；duty 越低 TTFT 越高、TPOT 越低，與單卡相同。
  - n=1、300 req，只看方向。

### §46.1 第 2 步結果：989646（25a-hgpn042，28 分，約 47 SU）——**不通過（pm40 掛住），停在第 2 步**
- 【已證】條件 2–4 在 9 個 arm 全部成立：
  - 兩 rank 的共識階序列逐筆相同；固定階 arm 只套用 1 次，index 正確；
  - 同一個 prefill launches N 下，兩 rank 的 decode yields 相同（Y1 522/522、Y2 450/450、Y4 79/79）；
  - 每個 arm 都是 rank 1 無控制器、rank 0 只有 1 個控制器；
  - 0 RANK MISMATCH、0 CROSS、0 sitecustomize 錯誤。
- 【已證】條件 1 失敗：**pm40 在 warmup 掛住**，兩 rank 都觸發 HANG，該 arm 的 bench 全部 rc=1。其餘 8 個 arm 都完成。
  - r1 的 prefill stream 正在跑 `k_pace_rel`（sleep kernel，1 block）。
  - r0 的 prefill stream 正在跑 `all_reduce_1shot_push_kernel`，在等 r1。
  - 兩 rank 的 prefill worker 都卡在 `_layer_ev` 的 lead-limit `synchronize`；decode stream 都是 idle。
- 【推論】機制：相對 pacing 在 TP2 下會放大兩 rank 之間的偏差。
  - 每層睡 f×（距上一個 mark 的時間），f = 1/duty − 1。這段時間包含 all-reduce 等對方的時間。
  - 所以 rank 間的 sleep 差每層乘上 f，48 層下來，f>1 時發散。
  - 八階中只有 pm40 的 f = 1.5 > 1；pm55 是 0.82、pm70 0.43、pm85 0.18。
  - 單卡沒有等對方這一段，所以 M2b 單卡不會出這個問題。
  - 離線模型 `src/pd/pace_tp2_sim.py`（每層 host 啟動延遲 10–50 µs）的結果：
    - duty 0.40：2 rank 的 prefill 是單 rank 的 10⁵–10⁶ 倍（≈ 掛住）；
    - duty 0.55：1.04–1.18 倍；duty ≥0.70：≤1.09 倍。
- 【已證】M2b 動態階：(a) 換階 1 次，兩 rank 一致；(c) 整段停在原點。動態路徑在實機只測到 1 次換階。
- **只報告、不當閘門**：(a) r16 / r24 的 median TTFT（ms）與 TPOT（ms），n=1，各 300 req。
  - Y1 66/86、12.3/16.8
  - Y2 72/102、11.5/15.2
  - Y4 92/136、10.8/13.9
  - pmoe 98/160、10.6/12.8
  - pm85 117/232、10.4/12.6
  - pm70 165/553、10.4/12.1
  - pm55 274/1027、10.3/11.0
  - M2b 97/157、10.5/13.0
  - 方向與單卡相同：Y 階 TTFT 降、TPOT 升；duty 越低 TTFT 越高、TPOT 越低。
  - pm55／pm70 在 r24 的 TTFT 膨脹很大，可能有部分來自上述偏差放大（f<1 會收斂，但有殘量）。【推論】，未分離。
- **待決（不自行選）**：
  1. TP2 階梯拿掉 pm40（7 階）。最簡單，但 pm55 仍有部分放大。
  2. 把 sleep 改成依兩 rank 一致的量，例如以本 rank 不含 all-reduce 等待的工作時間計 f×W；要改 pace 的 mark 位置。
  3. 改成絕對 pacing：用參考表（prefill ntok→每層時間）算每層睡多久，與 rank 無關。

## §47 修正（協調者 12-08 選選項 2）：每層 sleep 只依本 rank 自己的計算時間，八階都保留
- **新 mark 的定義**：W 的計時規則：
  - 從上一次 pace 之後開始累計；
  - 每次 all-reduce 前停表、做完後重新起表；
  - pace 時 sleep f×W，然後歸零。
  - 停表與起表都是 GPU 上的 timestamp kernel（%globaltimer），排在 prefill stream 上 all-reduce 的前後，不用 CPU 的 launch 時間。
  - 代價：all-reduce 本身的傳輸時間也不計入 W。這對兩 rank 對稱；duty 的意思變成「自身計算的佔比」。
- **第 1 步預先登記：離線模型** `src/pd/pace_tp2_sim.py`
  - 每層模擬：host 延遲 → pace → attention → all-reduce → MoE → all-reduce；48 層；host 延遲平均 10 µs 與 50 µs 兩種；每種 50 個 seed。
  - 通過條件：新 mark 在所有 duty（含 0.40）下，2 rank／1 rank 的 prefill 時間比 ≤1.1×（取 50 seed 的最大值）。
  - 負對照：舊 mark 在 0.40 必須發散（中位數比 ≥100×）。
  - 兩者都成立才進實作。

### §47.1 第 1 步結果（離線模型，0 SU）：照登記的寫法判定是 **FAIL**；但沒過的是沒有 pacing 時本來就有的底，不是放大
- 【已證】負對照成立：舊 mark 在 duty 0.40 時，2/1 比的中位數在 host 延遲 10 µs 下是 2.5×10⁵，50 µs 下是 1.1×10⁶（發散）。
- 【已證】新 mark 在 host 延遲 10 µs 下，所有 duty 的最大比都是 1.02，通過。
- 【已證】新 mark 在 host 延遲 50 µs 下，最大比 1.10–1.11，**duty 1.00、0.85、0.70 超過 1.1**，所以照字面判定 FAIL。
  - 但 duty 1.00 根本沒有 pacing，1.11 是兩 rank 各自的 host 延遲在 barrier 取最大值造成的固有底。
  - 新 mark 在每個 duty 的比值都和 duty 1.00 相同：中位數 1.05、最大 1.10–1.11。也就是 pacing 本身沒有加任何放大。
  - 舊 mark 則隨 duty 降低而升高：1.11 → 1.12 → 1.15 → 1.32 → 發散。
- 登記的門檻沒有扣掉「不 pacing 時的底」，這是登記本身的缺陷。**事後解讀（未預先登記）**：相對 duty 1.00 的底，新 mark 在所有 duty 都是 1.00×。
- 輸出存於 `results/mg/pace_tp2_sim_47.txt`。實作與離線檢查都是 0 SU，照做；GPU 重跑要等協調者確認接受這個解讀。

### §47.2 實作（0 SU）
- `src/pyhook47/vp_pace47.cu`：新增 `k_wstop`、`k_wstart`、`k_pace_own`、`k_wreset`，全部用 %globaltimer，在 GPU 上計時。
- `src/pyhook47/pace47.py`：Pacer47。
- `bwa_tp2.py`：
  - 新開關 `VP_BWA_MARK=own|old`，預設 own；old 與 989646 逐呼叫相同，作為負對照。
  - 在 `GroupCoordinator.all_reduce` 加 hook，只對 tp2_route 的 P 旗標執行緒生效（prefill worker 與 prefill graph capture），前後各發 stop／start kernel。
  - capture 時這兩個 kernel 會成為 graph 節點。buffer 在 `PrefillCudaGraphRunner.__init__` 建立，早於任何 capture；若 capture 時 pacer 還沒建好就 raise。
  - 每次 prefill 的第一個 break 用 reset，不 pace。
- `jsrv52`：`_kd` 加編 `vp_pace47.so`，並帶 `VP_PACE47_LIB`、`VP_BWA_MARK=${BWA_MARK:-own}`。
- 檢查：
  - 【已證】`test_own_mark.py` 四種模式全過：own、old × 記錄型與真 Pacer 加假 ctypes；launcher 參數順序比對 `.cu` 簽章。
  - 【已證】`sim_rung.py` 仍 PASS。
  - 【已證】nano4 上 nvcc 13.0 編譯通過，匯出 14 個 vpp 符號。
- 未證：stop／start 是否真的進了 graph。代價：own 每次 prefill 多 192 個 graph 節點，duty 1.0 的階也有。

## §48 預先登記：修正後固定階短跑（等協調者接受 §47.1 的解讀後才送）
- **配置**：同 §46（`mg_bwa2s.job.sh`，9 arm，兩個 slot），唯一差別是 `VP_BWA_MARK=own`。
- **通過條件**：
  - §46 的條件 1–5 全部成立。
  - 另加兩條：
    6. 每個 rank 的 `pacer ready (own mark` 只出現 1 次，且在 prefill capture 之前。
    7. `own mark ... hit capture=X` 的 X 等於 96 × capture 的大小數；tp2_probe 記到的 P 旗標 capture all-reduce 數不超過 X。
- **只報告**（n=1）：(a) r16／r24 的 TTFT 對 989646。
  - pm55、pm70：TTFT 下降的部分視為 989646 中「放大」的貢獻。
  - pmoe、Y 階：差異視為 own 多出 graph 節點的代價。

### §47.3 協調者裁定（12-08）：§47.1 的門檻是**誤設**，事後更正並公開揭露
- 門檻的本意是「pacing 不增加放大」，正確的參考點是同一次模擬裡 duty 1.00 的底。
- 新 mark 在每個 duty 都是這個底的 1.00×，舊 mark 發散。所以第 1 步判定通過，並註明這是**事後更正**，不是當初登記的判準。
- 往後的模擬檢查一律用：「相對同次模擬 duty 1.00 底的比 ≤1.05×」。
- §48 照登記內容送出。

### §48.1 結果：989789（25a-hgpn033，26 分，約 44 SU）——**通過**（條件 7 的「96×」寫錯，見下）
- 【已證】條件 1：9 個 arm 全部完成，**pm40 不再掛住**（warmup、solo、r16、r24 都是 rc=0）；0 HANG、0 RANK MISMATCH、0 CROSS、0 sitecustomize 錯誤。
- 【已證】條件 2–4：
  - 共識階序列在兩 rank 逐筆相同；
  - 同一個 launch 檢查點的 yield 數相同（Y1 528/528、Y2 456/456、Y4 94/94）；
  - rank 1 無控制器、rank 0 只有 1 個。
- 【已證】條件 5：M2b 在 (a) 換階 1 次，兩 rank 一致；(c) 停在原點。和 989646 相同，所以動態換階在實機仍只驗到 1 次。
- 【已證】條件 6：pacer 在每個 process 的 prefill capture 之前就建立（log 第 22–77 行），`pacer ready (own mark` 每個 rank 各 1 次，都在 `Capturing num tokens` 之前。
- 條件 7：
  - 【已證】hook 在 capture 時命中 4268 次，等於 44 個大小 × **97**，不是登記的 96。多出的那一次是每次 prefill 開頭 embedding（vocab-parallel）的 all-reduce，排在第一個 break 之前，被第一層的 reset 清掉，不影響 W。
  - 【已證】tp2_probe 記到的 P 旗標 all-reduce 數與 hook 完全相等：capture 4268，eager 也相等（各 arm 8536–8730）。所以沒有任何 prefill all-reduce 繞過 hook。
  - 登記的「96×」寫錯了，照實揭露；本意（沒有漏網的 prefill all-reduce）成立。
- **只報告**（n=1，節點不同：989646 在 hgpn042，989789 在 hgpn033）。(a) median TTFT，own 對 989646 old：
  - pm55：r16 274→232 ms（−15%）；r24 1027→796 ms（−22%）
  - pm70：r16 −6%；r24 553→439 ms（−21%）
  - pm85：r16 −1%；r24 −5%
  - pmoe（duty 1.0，多出的 graph 節點代價）：r16 −0.6%；r24 −1.9%
  - Y1／Y2／Y4（duty 1.0）：+1% 到 +4%
  - M2b：+0.3% 到 +2%
  - pm40（989646 掛住）：r16 534 ms、r24 2259 ms
  - TPOT 各階差異 ≤ +3.3%。
- 【推論】989646 的 pm55／pm70 在 r24 的 TTFT 約有 1/5 來自 rank 間偏差放大。多出 graph 節點的代價在雜訊內，沒有看到可量測的損失（n=1）。
- 判定：通過，進第 3 步。

## §49 第 3 步預先登記：BWA-TP2 v1 serving（`jobs/mg_bwa3.job.sh`，計分 `src/pd/mg_gate5.py`）
- **配置**：
  - 1 個 TP2 slot（2 GPU、10 CPU），**三個 arm 依序在同一組 GPU 上跑**，避開 988825 的跨 GPU 對混淆：
    1. mixed4096_p256（參考，也是 SLO 來源）；
    2. PRIO + `NCCL_CGA_CLUSTER_SIZE=1`；
    3. BWA-TP2（M2b，own mark，8 階）。
  - workload 同 gate 4：(a) rate 8..32 × 1000 req；(c) rate 2..8 × 600 req；solo 64。
  - 三個 arm 都用 pyhook47 hook，probe 開。
  - 控制器 SLO＝本 job 的 TP2 mixed solo，與計分器相同。
- **有效性條件**（每個 workload，PRIO 與 BWA 都要過）：
  - mg_gate2 對 mixed：完成率、log 乾淨、文字一致；
  - S1：每迭代 1 次共識；
  - D probe：有 P 與無 P 各 ≥30 筆。
  - BWA 另需通過 §46 的一致性檢查：兩 rank 的共識階序列相同、yield 計數相同、rank 1 無控制器、rank 0 只有 1 個控制器；0 HANG、0 RANK MISMATCH、0 CROSS、0 sitecustomize 錯誤。
- **主指標**：score_multi v1 @90／@99 與 deadline k=3，報 BWA 與 PRIO 相對 mixed 的 %，以及 BWA 相對 PRIO 的 %。
- **判讀**：
  - n=1，同一組 GPU；不先設勝負門檻，只報方向與幅度。
  - 單卡 M2b v2 的預期是 (a)(b)(d) @90 追平 Y1、(c) −6%；這裡 origin 是 PRIO，所以「追平 PRIO 並在 (a) 補回 PRIO 對 mixed 的落後」是有利方向。
  - 若 BWA 在任何 workload 低於 PRIO 超過 5%，回報後先查換階紀錄，不為這次負載另加規則（避免過擬合）。
- **SU**：billing 10；預估約 2 小時 ≈ 100 SU，`--time` 2:50 撞滿最壞 142 SU。

### §49.1 期中（989904，25a-hgpn005，job 仍在跑）：**BWA arm 在 (a) r16 掛住**
- 【已證】(a) 的 mixed、PRIO+cg1 全部 rate（8–32）都 rc=0；PRIO arm 0 HANG。
- 【已證】BWA arm：warm、solo、r8、r12 rc=0；r16 在 05:37:45 起 63 s 沒有 scheduler batch，觸發 HANG 後 server 退出，r16 rc=1。之後 (a) r20–r32 會全部失敗。
  - 整段停在原點 pmoe（duty 1.0，不 sleep），沒有換過階；yield 0。
  - 當下 GPU：
    - r0 上只有一個 kernel 在跑：custom all-reduce `all_reduce_1shot_push_kernel`，132×**1024** threads，占滿 132 SM；
    - r1 上也只有一個：同一種 kernel，132×**128** threads；
    - 兩 rank 的 prefill 與 decode stream 都未完成。
  - host 端：兩 rank 的 main thread 都在等 decode 結果；prefill worker 都卡在 `_layer_ev` 的 lead-limit `synchronize`。
- 【推論】這是跨 rank 的 custom all-reduce 順序倒置：
  - r0 在跑 prefill group 的 CA，等 r1；r1 在跑 decode group 的 CA，等 r0。
  - 雙方的另一個 CA 都排不上 SM，所以互等。block 大小 1024 vs 128 推定分屬 P 與 D，**未直接證實**哪個 kernel 屬哪個 group。
  - 這和 cluster-4 NCCL 死結是不同的類型：沒有 NCCL kernel 在場，也就是 §38 所記 S5 殘餘風險的一種（CA 占滿 SM）。
- 【未知】為什麼 PRIO+cg1 至今沒有出現（988253 n=14、988825、本 job (a) 全部 rate）而 BWA 會。
  - 在 duty 1.0 下，BWA arm 和 PRIO 的差別只有：lead-limit host 同步（每層等第 k−4 層的 event）、own mark 的 stop／start kernel（graph 內）、rank 0 的控制器執行緒。
  - n=1，還不能歸因。
- job 繼續跑 (c)（mixed、PRIO、BWA），沒有取消。

### §49.2 協調者線索查核（0 SU）：P group 的後端**沒有**被改掉，不是 harness bug
- 【已證】989904 中 PRIO+cg1 與 BWA 的 probe 表，P 旗標 `pdmux_prefill_tp:0` all_reduce 的組成逐筆相同：
  - capture：CA ≤1MB 194、≤8MB 970、≤32MB 776；NCCL `_all_reduce_in_place` ≤32MB 776、>32MB 1552。
  - eager：CA 388／1940／1552；NCCL 1552／3104。
- 【已證】988825 的 PRIO+cg1（pyhook46v7）也是同樣的組成，各計數完全相同。
- 三者的 env 都沒有 `VP_TP2_P_NCCL`（`_pn`）；`disable_custom_all_reduce` 在 988253、988825、989904 都是 False。mixed 沒有 pdmux，也就沒有 P group。
- 所以 P 走 CA 是 PRIO 一直以來的組態，不是 pyhook47／jsrv52 掉了開關：
  - ≤32MB 的 prefill 走 CA，其中一部分同時走 NCCL in-place；>32MB 走 NCCL。
  - cluster-4 死結裡的 NCCL kernel 就來自 NCCL 那部分。
- 結論：BWA 與 PRIO 在 duty 1.0 下仍只差 §49.1 所列三項（lead-limit host 同步、own mark kernel、rank 0 控制器執行緒）。§49.1 的 CA 互等不是 harness 差異造成的；機制仍未歸因（n=1）。

## §50 通用修法（協調者 12-08）：P group 全走 NCCL（`_pn`＋`_cg1`），D 的 CA grid 上限 = SM 數 − NCCL CTA 上限（`_dcap`）
### 50.1 為什麼這樣能從結構上切斷循環
- **前提**：自旋 kernel 互等能形成循環，必須是某 rank 上一個 group 的自旋 kernel 占住了 SM，讓另一個 group 的自旋 kernel 排不進去。
- **P 全走 NCCL**：
  - `_pn` 之後，P 的 all-reduce 和 all-gather 都走 NCCL。
  - NCCL 2.29.7 `graph/connect.cc`：nChannels = min(NCCL_MAX_NCHANNELS, maxCTAs)；`NCCL_MAX_CTAS` 會覆蓋每個 communicator 的設定，torch PG 和 pynccl 共用同一份 libnccl。所以 P kernel 的 grid ≤ B = 24。
  - `_cg1` 讓每個 CTA 只需要 1 個 SM。
  - 989904 那種 CA 對 CA 的互等因此不可能出現。
- **D 的自旋 kernel**：
  - 只有 CA 和 multimem AG，兩者在同一條 stream 上依序執行，所以同一時間 D 占用 ≤ max(CA grid, 4)。
  - CA v2 的 1shot_push grid 等於 push 計數陣列列數，sm90 上預設是 132，建構後不能改；建構子有 `max_push_blocks`。
  - 實際只用到 1shot_push（16 MiB 上限把其他門檻都壓到 16 MiB）。
  - 上限 = 132 − B = 108。
- **合起來**：每個 rank 上 D 占用 + P 占用 ≤ 108 + 24 = 132。有限的 kernel 跑完之後，兩邊的自旋 kernel 都能完整常駐，各自等到對側。
  - §35.1 循環裡「NCCL 放不上去」那一環被切斷。
  - host 端 driver lock 和發射深度那一環還在，但湊不成循環。
  - 若 D 改走 NCCL，也受 B 限制：2B = 48 ≤ 132。
- **B = 24 的依據**：NCCL 每次 init 都記錄 `24 coll channels`，§35.1 dump 的 grid 也是 24×544。B 等於 NCCL 原本的預設，所以 P 延遲不變。這是推導出來的，不是調出來的。
- **依賴的前提**：
  - FlashInfer fusion 關閉（不可加 `_fuse`）；symm-mem AR、mscclpp、NVLS、CUMEM 都關閉；
  - TP group 只用 collective；
  - 一個空的 SM 一定放得下一個 NCCL CTA（§37.1 S5）；
  - 其他 kernel 都會結束，包括 cluster-2 DeepGEMM 與 pace／mark 這類 1×32 的 sleep kernel；
  - 兩個 rank 的 env 與 SM 數相同。
  - 【未證】CA 用 PDL 發射，D stream 上的後繼 kernel 可能提前常駐、多占 SM。dump 裡每個 rank 只看到一個 kernel，但這仍是假設。
- 989904 中 1024 thread 的 kernel 屬於 P：CA v2 依 payload 選 thread 數，≤66 token 用 128、≤132 用 256、≤264 用 512，再大用 1024。MAXRUN=256 時 D 最多到 512。這由算術推得【推論】，未直接證實。

### 50.2 microbench 預先登記（`jobs/mg_parb.job.sh`、`src/pd/p_ar_bench.py`；2 GPU、2 CPU、≤20 分）
- **配置**：prefill payload N×2048×bf16，N = 256..16384：
  - P 現況的 CA v2（>16 MiB 時走 NCCL fallback）；
  - NCCL 預設 CTA，與 `NCCL_MAX_CTAS=24`，用 ABBA 順序 n0 n24 n24 n0；
  - 資訊項：NCCL_MAX_CTAS=16、8；D 的 decode 尺寸 1..256 token，CA 預設 grid 對上限 108。
  - 全部帶 `_cg1`。
- **判讀**：
  - n24 應與 n0 相同：channel 數本來就是 24，NCCL log 要顯示 `24 coll channels`。
  - 報 NCCL 相對 CA 的延遲差（%），作為 `_pn` 的代價。
  - cad108 必須數值正確，並記下實際 grid＝108。這是加上限的 kernel 第一次在真卡上執行；不過就不送 `_dcap` serving。

- 989992（hgpn003，3.5 分）：NCCL 各項完成；**ca、cad、cad108 三項 rc=1**，原因是 bench 沒有初始化 SGLang world group（CA v2 的 NVLink 檢查會讀它），屬 bench 本身的錯，不是 CA 的結果。已補 `init_distributed_environment`，同一登記內容重送。

### §50.3 microbench 結果：989998（hgpn003，約 4 分，<1 SU）
- 【已證】全部 9 項 rc=0，數值全部正確（ok True）。
- 【已證】`NCCL_MAX_CTAS=24` 與預設一致：kernel grid 都是 24（512 token 時是 22），ABBA 兩次延遲差 ≤1.5%。所以 B=24 就是 NCCL 原本的上限，加上它不改變 P 的延遲。
  - 資訊項：上限 16 時，≥2048 token 慢 +8～12%；上限 8 時慢 +50～58%。
- 【已證】**`_pn` 的代價**（graph 模式，每次 all-reduce 的中位數 µs，CA → NCCL）：
  - 256 token：5.3 → 17.3（+12 µs）
  - 512：8.3 → 28.7（+20 µs）
  - 1024：15.0 → 33.9（+19 µs）
  - 2048：29.0 → 46.0（+17 µs）
  - 4096：58.7 → 81.5（+23 µs）
  - ≥8192：CA 本來就退回 NCCL，相同。
  - 【推論】一次 prefill 有 97 次 all-reduce。2048 token 時多約 1.6 ms，約占 prefill 的 +8%；4096 token 時約 +5%。這個代價不小，要在 serving 裡看 TTFT 與 goodput。
- 【已證】**D 上限 108**：grid 確實是 108，數值正確。
  - decode 尺寸 1–32 token：與 132 相差 ≤0.04 µs。
  - 64–256 token：每次 all-reduce 慢 +0.3 µs（+6～11%）。
  - 【推論】每個 decode step 97 次，合計約 +30 µs，約占 step 的 0.3%。
- 判定：cad108 正確且 grid＝108，可以送 `_dcap` serving。

## §51 預先登記：結構修法 serving 重測（`jobs/mg_bwa4.job.sh`；989904 結束後送）
- **配置**：1 個 TP2 slot（2 GPU、10 CPU），所有 arm 依序在同一組 GPU 上跑。
  - **第 1 部分**：(a) rate 8..32 × 1000 req、(c) rate 2..8 × 600 req、solo 64，同 gate 4。三個 arm：
    1. mixed4096_p256；
    2. PRIO + fix（`_pn_dcap_cg1`）；
    3. BWA-TP2 M2b + fix（`_kdM2b_pn_dcap_cg1`）。
  - **第 2 部分（hang 壓力，probe 開）**：兩個 PD arm 各重啟一次，(a) r28、r32 交替各 3 次 × 1000 req。
  - 控制器 SLO＝本 job 的 mixed solo。
- **有效性條件**：
  1. 兩部分共 12 次負載、兩個 PD arm **0 HANG**。
  2. 第 1 部分照 `mg_gate5.py <dir> <job> bw4s _pn_dcap_cg1` 全部 PASS：gate2、S1、D probe，以及 BWA 的 §46 一致性檢查。
  3. 每個 PD arm 的 log 都要有：
     - 「D 的 CA grid 上限 108」的生效行（`dcap group tp: CA v2 grids capped: 1shot_push 108`）；
     - `NCCL_MAX_CTAS set by environment to 24`；
     - P group 的 all-reduce 在 probe 表中**沒有 ca 後端**。
- **報告**：
  - v1 @90／@99、deadline k=3：PRIO+fix、BWA+fix 各相對 mixed 的 %，以及 BWA 相對 PRIO 的 %。
  - 與 989904 同節點以外的跨 job 比較（989904 PRIO+cg1 未修）只當參考：節點不同，n=1。
  - E5（D probe 增量）。
  - `_pn` 的代價：以 TTFT 呈現；microbench 推估每次 prefill +5～8%。
- **判讀**：
  - 有任何 HANG 就停下回報，附 stack 與 GPU 上 kernel 的 grid。
  - 不預設勝負門檻。
- **SU**：billing 10；預估約 2 小時 20 分 ≈ 117 SU，`--time` 3:20 撞滿最壞 167 SU。今日已用約 375（含 989904 估計）。

### §49.3 989904 最終結果（25a-hgpn005，1 小時 58 分，約 98 SU）：**GATE5 VALIDITY FAIL（2 項，都是 (a) BWA 掛住造成的）**
- 計分 `mg_gate5.py . 989904 bw3s _cg1`，輸出在 `results/mg/bw3s_989904/mg_gate5.txt`。
- 【已證】失敗只有兩項：
  - (a) BWA 的 mg_gate2：r16–r32 未完成；
  - (a) BWA 有 HANG（§49.1）。
- 【已證】其餘全部 PASS：
  - (a)(c) PRIO+cg1 的 gate2、S1、D probe 全過，0 HANG；
  - (c) BWA 的 gate2、S1、S2（64/64）、D probe，以及 §46 一致性檢查全過。
- 【已證】(c) BWA 換階 4 次，兩 rank 一致：3（pmoe）→ 2（Y4）→ 1（Y2）→ 2。**控制器動態換階在實機首次驗到多次。**
- 主指標（n=1，同一組 GPU；(a) 的 BWA 無效）：

| | v1 @90 | v1 @99 | k=3 @90 | k=3 @99 |
|---|--:|--:|--:|--:|
| (a) PRIO+cg1 對 mixed | −11.5% | −26.5% | +5.3% | +1.1% |
| (c) PRIO+cg1 對 mixed | +5.1% | +0.4% | +14.9% | +1.7% |
| (c) BWA 對 mixed | **+12.1%** | +0.4% | **+22.6%** | +2.3% |
| (c) BWA 對 PRIO | +6.7% | 0.0% | +6.6% | +0.6% |

- E5（D probe 增量）：PRIO +3.5～3.9 µs，BWA +3.5～3.8 µs。E7 |r0−r1| 是 0.02%。
- 判讀：
  - (c) 中 BWA 在 @90 比 PRIO 高約 +7%，方向符合預期（yield 階讓 P 推進）；@99 持平。
  - (a) 要等 §51 的結構修法才有有效的 BWA 數據。

### §51.1 結果：990023（25a-hgpn003，2 小時 15 分，約 112 SU）——**GATE5 VALIDITY PASS，0 HANG**
- 【已證】hang：第 1 部分兩個 PD arm 在 (a)(c) 共 28 次負載，加第 2 部分 r28／r32 壓力 12 次，**全部 rc=0，0 HANG**。
  - 參考：989904 未修的 BWA 在 (a) r16 掛住；歷來未修的 PRIO 在 r28／r32 4/4 掛住（cluster-4 時期）。
- 【已證】修法生效，每個 PD arm 的 log（6 個 server，兩 rank）都有：
  - `CA v2 grids capped: 1shot_push 108 | 1shot_pull/2shot_pull 64`；
  - `NCCL_MAX_CTAS set by environment to 24`；
  - `prefill group custom all-reduce disabled`；
  - probe 表中 P group 的 all-reduce 只有 `_all_reduce_in_place`（NCCL），沒有 ca。
- 【已證】gate5 全過：(a)(c) PRIO 與 BWA 的 gate2、S1、S2、D probe，以及 BWA 的一致性檢查。
- 【已證】BWA 換階：(a) 6 次（3→2→1→0→1→2，含 Y1）、(c) 4 次，兩 rank 都一致。
- 主指標（n=1，同一組 GPU）：

| | v1 @90 | v1 @99 | k=3 @90 | k=3 @99 |
|---|--:|--:|--:|--:|
| (a) PRIO+fix 對 mixed | −13.1% | −31.3% | +13.2% | +20.9% |
| (a) BWA+fix 對 mixed | −3.6% | −16.2% | +12.4% | +20.8% |
| (a) **BWA 對 PRIO** | **+11.0%** | **+21.9%** | −0.7% | −0.1% |
| (c) PRIO+fix 對 mixed | +6.3% | +0.4% | +14.9% | +1.7% |
| (c) BWA+fix 對 mixed | +11.3% | 0.0% | +22.6% | +2.3% |
| (c) **BWA 對 PRIO** | **+4.7%** | −0.4% | +6.6% | +0.6% |

- E5：PRIO +3.7～3.9 µs，BWA +3.5～3.9 µs，與修法前（989904：+3.5～3.9）相同。
- `_pn` 的代價（跨 job，989904 PRIO+cg1 對本 job PRIO+fix，節點不同，只當參考）：
  - (a) v1 @90 −1.6%、@99 −6.4%；(c) @90 +1.7%、@99 +0.2%。
  - 在 n=1 的跨節點雜訊範圍內看不出明確代價；microbench 推估每次 prefill +5～8%。【推論】
- 判讀：
  - 結構修法下 12 次壓力趟與 28 次 gate 趟都沒有掛住。
  - BWA 在 (a) 補回 PRIO 對 mixed 的大部分 v1 落差：@90 從 −13.1% 縮到 −3.6%。在 (c) 的 @90 再多 +4.7%。@99 與 k=3 大致持平或更好。
  - 但 (a) v1 @99 仍落後 mixed −16%。
- mixed 在本 job 的 (a) k=3 @99 是 10.11，989904 是 12.00（相差 −16%）。跨 job 的 mixed 本身變動很大，所以只比同 job 內的數字。
