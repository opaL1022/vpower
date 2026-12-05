# 多卡拓展計畫（同卡 PD × TP）——預先登記

2026-12-06 起草。使用者決定：先量測，再決定；沿用我們的 SGLang 版本（0.5.19）與 pyhook。
背景：`docs/same-gpu-pd-survey.md` §10。這份文件只引用 survey，不改它。
- G1：同卡 PD 下的通訊干擾沒有人量過。
- G2：跨 rank 一致性與 straggler。
- G6：TP 下的 TBT 代價。

證據等級：
- 【已證】＝讀到原始碼，或是我們自己的量測；
- 【推論】＝沒有直接證據；
- 【未測】＝還沒做。

固定事實：
- 模型 Qwen3-30B-A3B-Instruct-2507-FP8：48 層，hidden 2048，32 q／4 kv heads，128 experts，moe_intermediate 768。
- 單卡的 pdgo 組態切成 P 68 SM／D 64 SM（`pdmux.yaml`）；H200 共 132 SM，green ctx 的粒度是 8 SM。
- **每個 decode step 有 96 次 all-reduce**：每層 attention o_proj 1 次＋MoE 輸出 1 次，共 48 層。
  - 每次的訊息大小＝bs×2048×2 B（bs 64 時 256 KB）。
  - 所以每次 all-reduce 多 10 µs，每步就多約 1 ms。H200 TP1 的 decode step 約 15–20 ms，這相當於 5–7%。

---

## P0（0 SU）：TP2 下同卡 PD 需要什麼

**問題**
- Q0.1：我們這版 SGLang 的 TP 路徑和 pyhook41 的 green ctx 部署，在 TP2 下會不會讓 P、D 搶同一個 communicator？
- Q0.2：custom all-reduce 跑在哪個 stream？
- Q0.3：EP／MoE 的 group 怎麼對應？
- Q0.4：節點的 GPU 互連拓樸是什麼？
- Q0.5：模型能不能用 TP2 跑？

**量法**
- 讀原始碼：`parallel_state.py`、`pynccl.py`、`custom_all_reduce.py`、`communication_op.py`、`multiplex/`、`qwen3_moe.py`，以及 pyhook41 的 `_install_async`。
- 拓樸：P1 job 開頭跑 `nvidia-smi topo -m` 和 `nvidia-smi nvlink -s`。
- TP2 可跑：先算維度能不能整除，再在 P2 之前用 smoke 驗證。

**預期**：上游 pdmux 複製了一份 prefill TP group（`_PDMUX_PREFILL_TP_GROUP`），用 `set_pdmux_status` 切換。
但我們的 prefill 是在 worker thread 跑的，和 decode 同時進行，所以全域旗標會互相覆寫；而且 `_MOE_TP`、`_ATTN_TP` 是靜態的 `_TP` 別名，不經過切換。
預期需要一個「依執行緒決定用哪個 group」的修補。

**判讀**：列出需要的改動清單和風險，寫進本檔「P0 結果」。

## P1（microbench，2 GPU，便宜）：green ctx 分區上的 all-reduce

**做法**
- 2 個行程，每卡一個。用 SGLang 自己的 `PyNcclCommunicator`（在 current stream 發）和 `CustomAllreduce`，不用 torch.distributed 的 NCCL：後者跑在自己的內部 stream，不受 green ctx 限制。
- 分區用 `sgl_kernel.spatial.create_greenctx_stream_by_value(p, d, gpu)`。
- 每點先 warmup，再用 CUDA event 計時 200 次，取 p50／p90。兩個 rank 都記，取兩者的較大值。

**(i) all-reduce 延遲對分區 SM 數**
- 分區 S ∈ {8, 16, 32, 64, 128（綠色上限）} 加上一般 stream（132）。
- 訊息大小：
  - D 典型：bs ∈ {1, 8, 32, 64, 128, 256} × 2048 × 2 B（4 KB–1 MB）；
  - P 典型：chunk ∈ {2048, 4096, 8192} × 2048 × 2 B（8–32 MB）。
- 後端：pynccl，以及 CA（≤ CA 上限時）。

**(ii) 兩個 communicator、兩個分區同時跑**
- comm_P 在 P 分區連續發大訊息（chunk 4096＝16 MB），comm_D 在 D 分區發小訊息（bs 64＝256 KB，pynccl 和 CA 各測一次）。
- 切法 (P, D) ∈ {(112, 16), (96, 32), (64, 64)}。
- 記錄：D 的延遲和 P 的有效頻寬，各自對照單獨跑的值。

**(iii) GEMM 佔滿 P 分區時對 D all-reduce 的影響**
- P 分區連續跑 bf16 GEMM（8192²），D 分區跑 bs 64 的 all-reduce。
- 切法同 (ii)。

**預期**
- E1：D 訊息是延遲綁的。S ≥ 16 時延遲大致持平；S＝8 可能上升。CA 比 pynccl 快（約 10 µs 對 20 µs 的量級）。
- E2：P 訊息是頻寬綁的。分區 SM 少於 NCCL 用的 channel（CTA）數時，延遲會明顯上升（DuetServe 的 1/Π_SM 項）。
- E3：P 大訊息和 D 小訊息同時跑，D 延遲上升 <2×；NVLink 頻寬遠大於 D 的需求。
- E4：P 分區 GEMM 讓 D all-reduce 變慢 <30%（只共用記憶體／L2，不共用 SM）。
- 沒有死鎖。兩個 communicator 跑在兩個 stream，pdmux 和 semi-PD 都這樣做。

**判讀**（P2 可行的條件，預先登記）
- 條件 1：(ii)(iii) 所有組合都沒有 hang（每點有 timeout）。
- 條件 2：D 分區 ≥ 32 SM 時，在最差的同時跑情況下，D all-reduce 的 p50 ≤ 單獨在整卡上的 2 倍。
  - 換算成每步：96 × 增量 ≤ TP1 decode step 的 10%。
- 兩條都過 → 進 P2 設計。
- 有一條不過 → 回報數字，和協調者討論：要不要專門給通訊一個分區、改用 CA、或放棄 TP 同卡 PD。

## P2（serving，TP2）：只在 P0／P1 顯示可行之後做

- 比較 mixed 和 pdgo（TP2），場景 (a)(c)：goodput（v1、deadline k=3）、ITL 拆解，以及各 rank 的 decode step 時間差（straggler）。
- **要改 pyhook，所以先把設計回報給協調者，再動手。**
  - 預期改動：依執行緒選 TP group（P 執行緒用複製的 group，涵蓋 `_TP` 的所有別名）。
  - TP2 下 green ctx 每個 rank 一樣切。
  - 各 rank 記錄 step 時間，用來量 straggler。
- 預期與判讀條件在設計核准後補登記。

---

## P0 結果（12-06，讀原始碼，0 SU）

SGLang 0.5.19 這版**還保留 `multiplex/`**（上游移除前的版本）。pyhook41 已修補 0.5.19 的 pdmux 腐壞：`gpu_id`／`tp_size` 已搬到 `self.ps`。
程式碼位置都是 site-packages 下的 `sglang/srt/...`。

**Q0.1 P、D 會不會搶同一個 communicator：會，有兩個缺口**【已證】
1. 上游做法：
   - `initialize_model_parallel(duplicate_tp_group=enable_pdmux)` 會多建一份 `_PDMUX_PREFILL_TP_GROUP`（`distributed/bootstrap.py:268`、`parallel_state.py:2472`），兩份的 pynccl 都設 `disabled=False`。
   - `get_tp_group()` 依全域旗標 `_ENABLE_PDMUX_P_TP` 回傳 P 或 D 的 group（`parallel_state.py:1949`），`set_pdmux_status` 切換這個旗標。
   - 上游的 `event_loop_pdmux` 是單執行緒交錯執行，所以全域旗標沒問題。
2. **缺口 A（我們特有）**：
   - pyhook41 的 decoupled loop 讓 prefill 在 worker thread 跑（`_install_async`）。worker 進去時 `set_status(True)`，scheduler 執行緒每一圈 `set_status(False)`，兩者**同時**改同一個全域旗標。
   - TP1 沒有 all-reduce，所以不出事。TP2 下，P 的 all-reduce 可能拿到 D 的 group（或反過來），兩個 rank 拿到的還可能不一樣 → 錯配或死鎖。
   - 修法：把旗標改成依執行緒（thread-local）。pyhook41 已經用同樣手法改過 `forward_context` 和 `enable_overlap`。
3. **缺口 B（上游也有）**：
   - Qwen3-MoE 的 MoE 輸出 all-reduce 走 `moe_tensor_model_parallel_all_reduce` → `get_moe_tp_group()` → `_MOE_TP`（`communication_op.py:111`、`qwen3_moe.py:340`）。
   - ep_size＝1 時 `_MOE_TP = _TP`（靜態別名，`parallel_state.py:2675`）；`_ATTN_TP = _TP` 也是靜態（`:2580`）。
   - 這些都**不經過** `get_tp_group()` 的切換，所以 prefill 的 MoE all-reduce 會落在 D 的 communicator 上，和 decode 同時用同一個 NCCL comm。
   - 每層兩次 all-reduce，只有 attention o_proj 那一次（`tensor_model_parallel_all_reduce` → `get_tp_group()`）會切換。
   - 修法：在 `_TP` 這個 GroupCoordinator 物件上包一層，所有 collective 依執行緒轉給 P 的 group。這樣 `_ATTN_TP`、`_MOE_TP`、`_MOE_EP`（ep＝tp 時也是 `_TP`）都一起涵蓋。
4. survey §10 說 MoE EP 在 ep＝tp 時共用 `_TP`；這版另外確認 **MoE TP（ep＝1，我們的設定）也是共用 `_TP`**。PR #42413 說的「matching prefill TP groups for MoE dispatch」就是這個問題。

**Q0.2 all-reduce 跑在哪個 stream**
- pynccl：一律用 current stream（`pynccl.py:140` `_resolve_stream` → `get_current_device_stream_fast()` → `torch.cuda.current_stream`）。0.5.19 已經沒有 `pynccl_use_current_stream` 這個開關，預設就是 current stream【已證】。
  所以 P 執行緒在 P 的 green ctx stream 上發的 all-reduce，NCCL kernel 就跑在 P 的分區。
- in-place 路徑：pynccl 沒有 disabled 時用 pynccl，否則**退回 torch.distributed**。torch.distributed 走自己的內部 stream，**不受 green ctx 限制**（`parallel_state.py:1021`）。pdmux 把兩個 group 的 pynccl 都強制打開，所以不會退回【已證】。
- custom all-reduce（CA）：`ops.all_reduce` 是 torch op，在 current stream 上發【推論；P1 用「延遲隨分區 SM 數變化」來實證】。
  - 每個 GroupCoordinator 有自己的 CA 和 IPC buffer，複製出來的 P group 也一樣【已證：建構式在 `init_model_parallel_group`】。
  - TP2 時 CA 一律可用（`world_size == 2`，不必 full NVLink）。上限 8 MB（`_MAX_CAR_SIZE`），所以 P 的 chunk ≥2048 token（8 MB）會落到 pynccl。
- CUDA graph：decode graph 在 D 的 group 上 capture。pyhook41 的 prefill graph（`VP_PDMUX_PGRAPH`）必須在「P 執行緒＋P group」下 capture，CA 才會把 graph buffer 註冊到 P 的 CA【推論，P2 實作時要驗證】。

**Q0.3 EP／MoE**：見缺口 B。我們用 ep＝1（MoE 走 TP），不需要 all-to-all。EP（G3）先不碰。

**Q0.4 拓樸**：P1 job 開頭量（`nvidia-smi topo -m`、`nvlink -s`），結果見 P1。

**Q0.5 TP2 可跑**【已證：維度可整除；實跑待 P2 smoke】
- 32 q heads／2、4 kv heads／2＝2、128 experts 每卡全放（ep＝1）、moe_intermediate 768／2＝384（FP8 block 128 的倍數）、hidden 2048。
- 單卡記憶體約 15 GB 權重，TP2 下每卡減半。

**TP2 同卡 PD 需要的改動清單**（P2 設計時回報）
1. 依執行緒的 pdmux 旗標（缺口 A）。
2. `_TP` 物件的 collective 依執行緒轉給 P group（缺口 B），涵蓋所有別名。
3. green ctx 在每個 rank 用同一個切法。我們目前是靜態切（P68／D64），各 rank 天然一致。
   - 有 stream group 切換時（`adjust_stream_groups`），依據是 TP 間已廣播的 `running_batch.batch_size()`。
   - pdmux 原本在合併點有 `tp_cpu_group` 共識；pyhook41 的 decoupled loop 要確認合併點兩個 rank 一致：prefill 完成以 event 判斷，兩個 rank 完成時間可能不同。
4. prefill CUDA graph 在 P group 下 capture。
5. 各 rank 記錄 step 時間，用來量 straggler（G2）。
