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
