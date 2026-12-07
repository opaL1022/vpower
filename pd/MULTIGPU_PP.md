# 同卡 PD 在 PP（pipeline parallel）下值不值得做（2026-12-07）

範圍：SGLang 0.5.19（本 repo `third_party/sglang-0.5.19` 與 nano4 venv 安裝版逐檔 md5 相同：`scheduler_pp_mixin.py`、`scheduler.py`、
`validation_hook.py`、`parallel_state.py`、`overrides.py`、`cuda_graph_hook.py`）＋ Qwen3-30B-A3B-FP8、H200。對照組是 TP2（`pd/MULTIGPU_P2_DESIGN.md` §25）。
標記：【已證】＝讀碼或量測直接看到；【推論】＝由已證事實推得、未直接量。

## 1. 讀碼（0 SU）

### 1.1 PP 的 scheduler：`event_loop_pp`（`managers/scheduler_pp_mixin.py:75`）【已證】
- 選 loop：`dispatch_event_loop`（`scheduler.py:5435`）先看 `enable_pdmux`，再看 `pp_size > 1`。也就是 pdmux 與 PP 是二選一的 loop。
- microbatch：`pp_loop_size = pp_size + pp_async_batch_depth`（預設 depth 0 ⇒ PP2 是 2 個 microbatch）。每個 microbatch 有自己的
  `running_mbs[mb]`／`last_mbs[mb]`，`get_next_batch_to_run` 對每個 mb 各自排一次批次（含 mixed chunk：`_pp_prep_batch_result` 有處理
  mixed-chunk 的 decode 部分，`scheduler_pp_mixin.py:1196`）。
- 每個 microbatch 的上限：`pp_max_micro_batch_size` 未設時＝`max_running_requests // pp_size`（`scheduler.py:1110`）；我們的 MAXRUN=256 ⇒ 每 mb 128。
- 每一圈（每個 mb）的順序：收新請求 → （非最後一段）把同一批請求 pyobj 非同步轉給下一段 → 排批次 → **同步** recv 上一段的 proxy
  hidden states → 跑本段的層 → recv／處理 (mb+1) 的輸出（第一段要等最後一段把 next_token_ids 傳回來）→ 非同步把 proxy 送給下一段。
  註解原文：「async send but sync recv to avoid desynchronization」。
- 各段的排程決策靠「每段收到同一串請求、用同樣的確定性排程」保持一致（請求由第一段沿管線轉發），沒有額外共識。
- PP 強制關 overlap schedule（`overrides.py:1617` `_pipeline_parallel_overlap_disable`，加上 `validation_hook.py:51` assert）；
  也不能開 speculative、`--min-free-slots-delay`。

### 1.2 段間通訊【已證】
- hidden states／residual（proxy tensors）與回傳的 next_token_ids：`GroupCoordinator.send_tensor_dict`／`recv_tensor_dict`
  （`parallel_state.py:1693/1748`），tensor 走 `pp_group.device_group`（NCCL）的 `torch.distributed.isend`／`recv`，metadata 走 `pp_group.cpu_group`（gloo）。
- 請求物件：`point_to_point_pyobj`（`utils/common.py:2467`）走 `world_group.cpu_group`（gloo）。
- PP2 單節點：兩段之間每個 microbatch 一次 NCCL p2p（hidden 2048 × tokens × bf16 ×2（含 residual））＋一次 next_token 回傳。

### 1.3 pdmux 與 PP：互斥【已證】
- `validation_hook.py:110`：`enable_pdmux` ⇒ assert `pp_size == 1`（以及 `chunked_prefill_size == -1`、非 disagg、`disable_overlap_schedule`）。
- dispatch 也先走 `event_loop_pdmux`，就算拿掉 assert 也不會進 PP loop。
- pdmux 只複製 TP group（`bootstrap.py:268` `duplicate_tp_group=enable_pdmux` → `pdmux_prefill_tp`，`parallel_state.py:2470`），**沒有複製 PP group**。
- pdmux 的 split prefill（`forward_split_prefill`，`models/qwen3_moe.py:1029`）**不懂 PP**：`start == 0` 時做 embedding、
  `end == num_hidden_layers` 時做 norm＋logits，層索引是全域的；沒有 proxy tensors 的進出。PP 第二段沒有 embedding、
  前段的層是 `PPMissingLayer`。

### 1.4 PP 下的 chunked prefill、mixed chunk、CUDA graph【已證】
- chunked prefill 可用（`chunked_prefill_size % page_size` 照常檢查）；另有 PP 專用的 dynamic chunking（`--enable-dynamic-chunking`，預設關）。
- mixed chunk 可用（`is_mixed_chunk` 不看 PP；PP 路徑有 mixed-chunk 的 relay 處理）。
- decode CUDA graph 可用：`decode_cuda_graph_runner.py:932` 為 PP 建 proxy-tensor buffer。
- prefill CUDA graph：PP 下 **breakable prefill graph 預設關**（`cuda_graph_hook.py:122`，要 `--cuda-graph-backend-prefill=breakable` 才開，
  且預設只抓到 8192 tokens）；piecewise CUDA graph 在 PP 下一律關（`cuda_graph_hook.py:183`）。
  對照：978755 的 TP2 mixed 有抓 breakable prefill graph（4–4096 tokens，server log），所以 PP2 mixed 預設與 TP2 mixed 有兩個差異：
  overlap 關、prefill graph 關。

### 1.5 我們的 pyhook 同卡 PD 要接到 PP，要改什麼（工作量估計）【推論，依讀碼】
現行 TP2 同卡 PD（pyhook46）＝ pdmux 的 green ctx／stream groups ＋ 我們自己的 P／D 兩執行緒 loop（取代 `event_loop_pdmux`）＋
thread-local group router（P 用 `pdmux_prefill_tp`）＋ 每圈一次 gloo 共識。接到 PP 至少要：
1. **解開互斥**：hook 掉 `validation_hook` 的 assert 與 `dispatch_event_loop`；`init_pdmux` 在 PP 下要能跑（green ctx 與 PP 無衝突，應可直接用）。
2. **複製 PP group**（P 專用 `pdmux_prefill_pp`，NCCL＋gloo 各一）＋把 router 從 TP 擴到 PP：P 的 proxy send/recv 不能和 D 共用
   communicator（同一個 NCCL comm 兩執行緒交錯 p2p 會錯配或死結，TP2 §12–§14 已遇過同型問題）。
3. **PP 版 split prefill**：模型 forward 的層範圍改成本段的 `[start_layer, end_layer)`，第一段之外從 proxy 取 hidden／residual，
   最後一段之外輸出 proxy；這要碰模型層（或在 hook 內包一個 PP-aware 的 split forward）。
4. **兩條管線的 loop**：D 執行緒＝只跑 decode microbatch 的 `event_loop_pp`；P 執行緒＝每段收上一段 P 的 hidden、跑本段的層、送下一段，
   最後一段把第一個 token 傳回第一段。P 的完成與「併入 D 的 running batch」必須在所有段的同一個 D 邏輯步發生（
   PP 版的單次共識：由第一段決定、沿請求 pyobj 串流傳下去，取代 TP2 的 gloo all-reduce）。
5. KV／req-pool 配置：各段只配自己層的 KV，req_to_token 列靠確定性排程鏡像；P 執行緒配置要納入同一套鏡像規則。
6. 驗證：與 TP2 相同的四關（不死鎖、不錯配、數值逐字、goodput），加上 PP 特有的「段間 P／D 兩條 p2p 不互卡」。
- 規模估計：新 hook 約 800–1,200 行（loop 400–600、PP split forward 100–150、PP router 150、共識 150–200），
  驗證比照 TP2 的 4 關（TP2 實際花約 2 天、約 250 SU）⇒ **約 3–5 個工作天、300–500 SU**。風險最大的是第 3、4 項（碰模型 forward 與兩條管線的一致性）。
