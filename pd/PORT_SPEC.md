# 既有同卡 PD 系統 → SGLang 0.5.19 移植規格（S0 用）

2026-11-24。對應 `ARCH_PLAN.md` 最後一節「先集合既有系統的優勢」的第 1 步。

**範圍與方法**
- 只讀碼，沒有執行任何 repo 的腳本，也沒有上叢集。
- 原始碼用 `git clone --depth 1` 放在 `third_party/`，已加進 `.gitignore`，不 commit：

| 目錄 | 來源 | commit | 基底 SGLang |
|--|--|--|--|
| `third_party/muxwise` | ykcombat/sglang 分支 `slo_config` | `eeac514`（2025-12-16，整個 repo 只有一個 commit「upload configuration」） | 0.5.3rc0 |
| `third_party/bullet` | zejia-lin/Bullet main | `c4aa493`（2026-09-23） | 0.4.9（論文寫 0.4.6） |
| `third_party/semipd` | infinigence/Semi-PD main | `2565f9f`（2025-12-25） | 0.4.4.post1 |
| `third_party/sglang-0.5.19` | sgl-project/sglang tag `v0.5.19` | `0bcd822` | 0.5.19（對照用） |

- 下文路徑以各 repo 根目錄為起點；`U/` 代表 `third_party/sglang-0.5.19/python/sglang/`。
- 「已讀碼確認」＝讀到程式碼。「推論」＝沒讀到直接證據，或需要執行才能確定。
- 三個 fork 的細讀由三個唯讀 subagent 完成。關鍵點（MuxWise 與上游的 diff、Bullet 的 overlap／mask／TPC 表、0.5.19 pdmux 全部）我自己重讀過。

## 0. 先講結論

1. **MuxWise 的公開碼就是 SGLang 上游的 pdmux（PR #10692）。** 它和 0.5.19 的 `srt/multiplex/` 只差機械式重構；`greenctx_stream.cu` 與 `spatial.py` 完全相同。【已讀碼確認】
   - 所以 A0 的 pd_prio 量到的「上游 pdmux」，演算法上就是 MuxWise 的公開版。
   - 論文的 TBT 預測、SLO 驅動調比例、競爭保護都不在碼裡。
2. **三個 fork 的 prefill 都不錄 CUDA graph**：MuxWise 走 eager 的逐層 split prefill，Bullet 與 semi-PD 的 P process 不 capture。A0 診斷出的主因（每次 prefill 約 82 ms CPU；8B 約 32～37 ms），沒有任何一家解決。【已讀碼確認】
3. **論文的「動態」在公開碼裡都缺或壞掉。**
   - MuxWise：用 decode batch size 查表（程式自稱 "temporary demo"）。
   - Bullet：predictor .so 不在 repo；動態模式在 decode 端會先因 `int(None)` 丟 TypeError。
   - semi-PD：啟動時用環境變數固定 MPS 百分比。
4. **原樣在 H200＋Qwen3-8B 上跑：**
   - MuxWise 可行，但等於重跑一次較舊的 pdmux。
   - Bullet 在 import 階段就會因 H200 KeyError 掛掉；libsmctrl 在我們的 driver（`cuDriverGetVersion`＝13000）上會 abort。
   - semi-PD 沒有 Qwen3 model 檔。
   - 細節見各節第 4 小節。

---

## 1. 對照基準：SGLang 0.5.19 的 pdmux（現存程式碼）

上游之後在 PR #43898 移除了 pdmux，但 0.5.19 還有。

### 1.1 機制位置【全部已讀碼確認】

| 機制 | 位置 | 內容 |
|--|--|--|
| green context 建立 | `U/kernels/aot/csrc/spatial/greenctx_stream.cu:55` `create_greenctx_stream_by_value(smA, smB, device)` | 兩次 `cuDevSmResourceSplitByCount`：先切出 smA+smB，再切出 smA，剩下的給 B。stream 用 `cuGreenCtxStreamCreate(&s, gctx, CU_STREAM_NON_BLOCKING, 0)`（:49-50），**priority 寫死 0**。CUDA <12.5 時退回 `cuCtxFromGreenCtx`＋`cuStreamCreate`。 |
| Python 包裝 | `U/kernels/aot/python/sgl_kernel/spatial.py:16` | 包成兩條 `ExternalStream`；驅動回報的實際 SM 數被丟掉，`SM_COUNTS` 存的是設定值。 |
| 粒度 | `U/srt/multiplex/pdmux_context.py:55` `get_arch_constraints` | sm_90：最少 8、以 8 為倍數。`divide_sm`（:70）另限 decode ≥16 SM，且 prefill ≥ decode。手動切法（yml `manual_divisions`）不經 `divide_sm` 檢查。 |
| 切法集合 | `pdmux_context.py:104` `initialize_stream_groups` | 共 `sm_group_num` 組。idx 0＝(全卡, 0)、最後一組＝(0, 全卡)，兩者都是一般 stream；中間 `sm_group_num−2` 組是 green ctx。 |
| 比例決策 | `U/srt/multiplex/multiplexing_mixin.py:214` `adjust_stream_groups` | 唯一輸入是 `decode_bs`。有 `manual_divisions` 時取最後一個 `decode_bs ≥ threshold` 的組；否則 `decode_bs·(G−2)//decode_bs_divisor`。只有 decode 時用最後一組，全空時用 idx 0。只在三個時機觸發：建新 prefill、running 變空、prefill 合併。切換前兩條 stream 都 `synchronize()`（:306-308）。 |
| decode 優先 | 無 stream priority | 靠空間隔離，加上每輪先送 decode 再送 prefill。 |
| layer-wise prefill | `multiplexing_mixin.py:335-357` | 每輪送 `forward_count = max(1, split_forward_token_budget // extend_num_tokens)` 層（預設 budget 65536）。`ForwardMode.SPLIT_PREFILL`（`U/srt/model_executor/forward_batch_info.py:125`）→ `tp_worker.forward_batch_split_prefill`（`U/srt/managers/tp_worker.py:705`）→ `model_runner.forward_split_prefill`（`U/srt/model_executor/model_runner.py:1546`）→ 模型的 `forward_split_prefill`（`U/srt/models/qwen3.py:548`，`qwen3_moe.py` 也有）。 |
| 搶占 | 無 | prefill 一旦建立就跑完；只有原生的 decode OOM retract。 |
| decode CUDA graph | `U/srt/model_executor/runner/decode_cuda_graph_runner.py:1066-1086` | pdmux 時對**每個 stream group 的 decode stream**（`sg[1]`）各 capture 一套全部 bs：`graph_capture(stream=sg[1])`→`_capture_one_stream(i)`。graph key 帶 `stream_idx`（`ShapeKey`，`runner/shape_key.py:29`；:709、:1319、:1439）。每組有自己的 decode attention backend（`model_runner_components/attention_backend_setup.py:85-97`；`maybe_init_pdmux` :558；replay 時 `_replay_attn_backend` :512 用 `get_current_stream_idx()` 選）。 |
| graph pool | `U/srt/model_executor/runner_utils/pool.py:78` `get_or_create_global_graph_memory_pool` | 整個 process 只有一個 pool。full／breakable backend（`runner_backend/full_cuda_graph_backend.py:75`、`breakable_cuda_graph_backend.py:95`）都用它，所以所有 stream group 的 decode graph 共用同一個 pool。 |
| prefill CUDA graph | `model_runner.py:1767` | `is_split_prefill()` 分支排在 prefill graph runner 判斷**之前**，所以 pdmux 的 prefill 一律 eager。另外 pdmux 要求 `chunked_prefill_size == -1`（`U/srt/arg_groups/validation_hook.py:110-122`），prefill capture size 會是空的，SGLang 因此記 "Disable prefill CUDA graph"（`model_runner_components/cuda_graph_setup.py:364-366`；這段因果是推論）。 |
| KV／權重 | 同一個 process | 同一份權重、同一個 KV pool。pdmux 關掉 KV pool 的 alt stream（`mem_cache/kv_cache_configurator.py:1791,1826`）。TP>1 時另建 `pdmux_prefill_tp` group（`distributed/parallel_state.py:2472-2488`；`bootstrap.py:268`），用 `set_pdmux_status` 切換。 |
| scheduler 派工 | `multiplexing_mixin.py:265` `event_loop_pdmux`（`U/srt/managers/scheduler.py:5439` 啟動） | 單一 thread，lockstep：收請求 → 若沒有 prefill 在跑就建一個 split prefill → 送 decode → 送 prefill 的 N 層 → **CPU `decode_stream.synchronize()`**（:366）→ prefill 跑完時用 event query 加 TP CPU allreduce 確認 → `running_batch.merge_batch`（:387）。**同時最多一個 prefill batch**。 |
| 強制條件 | `validation_hook.py:110-122` | `pp_size==1`、`chunked_prefill_size==-1`、無 disaggregation、`disable_overlap_schedule`。torch ≥2.7 時警告 green ctx＋CUDA graph 會掉效能（0.5.19 釘 `torch==2.13.0`）。 |

### 1.2 我們在 0.5.19 上已經有的修補（`src/pyhook7`、`src/pyhook8`）
- `VP_PDMUX_FIX`：0.5.19 的 mixin 仍讀 `self.gpu_id`／`self.tp_size`，但這兩個已經搬進 `self.ps`，所以原樣跑任何 pdmux 都會 AttributeError。0.5.19 pdmux 本身已經 bit-rot。
- `VP_PDMUX_ASYNC`：整個 prefill 從 worker thread 一次送出，decode 不再被 prefill 的 launch 卡住；只在 prefill 完成 event 觸發後才合併。
- `VP_PDMUX_PRIO`：**不切 SM**。每組都換成整卡的（低優先 prefill stream, 高優先 decode stream）。A0 的 pd_prio 就是這個設定，所以 A0 沒有量到 green ctx 分區版。
- `VP_PDMUX_CTL=fixed|itl|therm`：調 `split_forward_token_budget`（itl 用 AIMD）。
- `VP_PDMUX_LAYOUT=spread|conc`：GPC 感知的 8-SM 群組（`vp_gc.so`）。
- pyhook8 的 `VP_PDMUX_PGRAPH`：把 split prefill 改標成 EXTEND，送進 breakable prefill graph。
  - prefill graph 用**私有 pool**（共用 pool 會非同步 IMA，見 commit a56ae01）。
  - prefill runner 的 graph input buffer 改名，避免和 decode 共用 `num_token_non_padded`。
  - capture 在 `VP_PGRAPH_GROUP` 那組的 prefill stream 上。
  - 工作區的 `jobs/a0srv.job.sh` 已有 `pdpriog`／`pdspreadg` 臂（未 commit，不是本頁的工作）。

---

## 2. MuxWise（ykcombat/sglang `slo_config`）

### 2.1 機制位置【已讀碼確認】
- **和 0.5.19 的差異**：
  - `python/sglang/srt/multiplex/multiplexing.py` 對應 0.5.19 的 `multiplexing_mixin.py`。差別只有 `running_batch` 改用參數傳、`get_new_batch_prefill` 回傳 plan、`recv_requests`／`on_idle` 改名。
  - `pdmux_context.py` 只差延遲 import 與一行錯誤訊息。
  - `sgl-kernel/csrc/spatial/greenctx_stream.cu`、`spatial.py` 與 0.5.19 相同。
  - 所以第 1.1 節的每一列都適用。fork 內的對應位置：
    - `adjust_stream_groups`：`multiplexing.py:25`（註解 `# TODO(jason-fxz): This is a temporary demo`，:24）
    - `event_loop_pdmux`：`multiplexing.py:70`
    - decode graph per stream group：`python/sglang/srt/model_executor/cuda_graph_runner.py:492-544`，key 是 `f"{stream_idx}_{bs}"`
    - 共用 `global_graph_memory_pool`：同檔 :231、:725-730
    - split prefill：`model_runner.py:1933/2024`、`tp_worker.py:287`、`models/qwen3.py:389`
- **`slo_config` 分支多出來的只有兩個設定檔**：
  - `sharegpt.yml`：8 組，`manual_divisions` = [112,20,1] [104,28,5] [96,36,10] [80,52,15] [64,68,20] [56,76,25]（prefill SM, decode SM, decode_bs 門檻）。
  - `loogle.yml`：5 組，[80,52,1] [64,68,5] [56,76,10]。
  - 兩者都用 `split_forward_token_budget: 65536`、`decode_bs_divisor: 36`。
  - 裡面沒有任何 SLO 欄位。分支名的意思是「每個負載各調一張表」（推論）。
- **小風險**：decode attention backend 組數用的是 CLI 的 `--sm-group-num`（預設 8），不是 yml 的 `sm_group_num`。yml 超過 8 組會 IndexError（fork `model_runner.py:1710`；0.5.19 的 `attention_backend_setup.py:94` 也一樣）。

### 2.2 論文宣稱、程式碼缺少的【已讀碼確認，grep 結果】

| 論文 | 碼 | grep |
|--|--|--|
| TBT 預測器 | 無 | `tbt`、`predict.*latency` 都沒有命中 |
| SLO 驅動切換 | 無；只有 decode_bs 查表 | `\bslo\b`、`slo_` 只命中 metrics 說明 |
| 競爭保護 | 無 | `contention`、`interfer` 沒有相關命中 |
| 16 SM 粒度動態切換 | 固定幾組預建切法；16 只是自動切分時 decode 的下限 | — |
| decode 優先 | 只有空間隔離＋送出順序，stream priority＝0 | `priority=` 沒有命中 |

### 2.3 移植到 0.5.19
- **難度：無（已在 0.5.19）＋小（補足）。**
- 要補的：
  - `VP_PDMUX_FIX` 改成正式 patch：`multiplexing_mixin.py` 的 `self.gpu_id`→`self.ps.gpu_id` 等。
  - 把 MuxWise 的 yml 搬過來，換成 Qwen3-8B 的門檻。
  - `--sm-group-num` 要和 yml 一致。
- 值得一提的是：MuxWise 的分區版（green ctx＋查表）在 A0 **沒有量過**，因為 A0 的 pd_prio 用 `VP_PDMUX_PRIO`，是整卡加優先權。

### 2.4 原樣在 H200＋Qwen3-8B 上跑
- **依賴有衝突【已讀碼確認】**：
  - `python/pyproject.toml` 釘 `torch==2.8.0`、`sgl-kernel==0.3.12`、`flashinfer_python==0.4.0rc1`。
  - `pdmux_readme.md` 要求 torch 2.6.0+cu126、CUDA 12.6、driver ≥570（作者用 580.65.06、H200 NVL），而且要自己對 torch 2.6 重編 sgl-kernel。
  - 作者另有 docker image `combathhhhhh/pdmux:sglpr_torch2.6_bench`。我們的叢集能否跑 docker／apptainer 沒查（推論：需要確認）。
- **Qwen3**：有 `models/qwen3.py`，也有 `forward_split_prefill`【已讀碼確認】。
- **root**：不需要。green ctx 是一般 driver API；碼與腳本裡 grep `sudo|MPS|nvidia-smi -c` 都沒有命中【已讀碼確認】。我們在 nano4 上已經實證 green ctx 不用 root（`docs/same-gpu-pd-survey.md` 第 5 節的 M0／M8）。
- **driver**：green ctx 需要 ≥12.4，`cuGreenCtxStreamCreate` 需要 ≥12.5。我們的 13000 符合（推論：沒在 fork 版本上實跑）。
- **結論**：可行，但演算法和 0.5.19 pdmux 相同，又較舊（沒有我們的 0.5.19 kernel 修補與 DeepGEMM／FA3 設定）。比較划算的做法是在 0.5.19 上以 `VP_PDMUX_FIX` 單獨開啟、不加 ASYNC／PRIO，搭配 MuxWise 的分區查表，當作「MuxWise 公開版」的數字。若要嚴格標示「原樣 fork」，需要另建 torch 2.6 環境，成本約半天到一天（推論）。

---

## 3. Bullet（zejia-lin/Bullet）

### 3.1 機制位置【已讀碼確認，除非另註】
以下以 `python/sglang/srt/` 為起點。

- **兩個 worker process 加上 MPS**：`entrypoints/engine.py:719-760` 在同一個 gpu_id 上 spawn prefill 與 decode 兩個 process（`engines_per_gpu=2`，`server_args.py:336`），:742 設 `CUDA_MPS_PIPE_DIRECTORY`。MPS 只負責讓兩個 process 同時上卡，全 repo 沒有 `ACTIVE_THREAD_PERCENTAGE`。
- **SM 切分（libsmctrl stream mask）**：
  - 每個 worker 有自己的 `forward_stream`（`managers/tp_worker.py:169`）。
  - 每次 forward 前呼叫 `update_bullet_before_forward`（:221），TPC 數改變時才重設 mask（:261-268）。
  - 粒度是 TPC（1 TPC = 2 SM）：`libsmctrl_make_mask` 產生 `[low, high)`（`csrc/src/libsmctrl_core.c:531-542`）。
  - decode 用 `reversed=True` 從高號 TPC 排（`bullet/sm_controller.py:122-130`）。
  - **兩邊可以重疊**：沒有檢查 P+D ≤ 總數；對方 size 為 0 時自己拿全卡（`bullet/shared_mng.py:192-194, 212-214`）。
  - **≥128 SM 的 bug**：走 `libsmctrl_set_stream_mask_ext(c_uint128(mask))`（`sm_controller.py:79-83`），但 mask 來自 64-bit 的 `make_mask`（:96-99），高 64 位是 0，也就是「啟用」。推論：H100／H200 的 TPC 64、65 兩邊永遠都開著。
- **比例決策**：
  - 固定模式：`--fixed-prefill-tpcs`／`--fixed-decode-tpcs`，旗標**沒開** `--enable-sm-partition` 時生效。只在對方 size≠0 的那一刻套用；每次 forward 完 size 歸零（`tp_worker.py:308-314`）。
  - 動態模式（`--enable-sm-partition`）：`self.lib.set_adaptive_num_tpcs(queue_ms, role, prefill_tpcs, prefill_size, decode_size, decode_total_context, decode_tpcs, rem_layers)`（`shared_mng.py:191-229`）。每次 forward 呼叫一次，layer-wise 時每段呼叫一次。輸入不含 SLO。
  - `self.lib = ctypes.CDLL(args.predictor_param_file)`。
  - 兩個 process 用 `multiprocessing.shared_memory` 的 int32 陣列交換狀態（`bullet/shared_nparray.py`、`shared_mng.py:102-120`）。
- **decode 優先**：`torch.cuda.Stream(priority=-1 if is_bullet_decode else 0)`（`tp_worker.py:169`）。推論：兩者在不同 process，經 MPS 後跨 process 的 priority 是否有效，碼裡沒處理。
- **prefill 切塊／layer-wise**：
  - 開 bullet engine 時強制 `chunked_prefill_size=-1`（`server_args.py:337`）。
  - 另有 `bullet_max_prefill_tokens=1664`，在加入請求後才檢查，實際可能超過（`managers/scheduler.py:1695-1698`）。
  - layer-wise 用 `--num-prefill-layers`，由 `bullet/model_monkey_patch.py:34-86` 改寫 forward。**只在 overlap 路徑**（`managers/tp_worker_overlap_thread.py:182-194`）。
- **搶占**：無。只能在下一次 forward 或下一段 layer 改 mask 時收回 SM。
- **CUDA graph**：
  - 只有 decode process capture（`model_executor/model_runner.py:1429-1432`）。
  - capture 在 `graph_capture()` 新開的 stream 上做，replay 在 `forward_stream` 上。
  - mask 改變後 replay 會不會套用 launch stream 的 mask，碼裡沒處理。`csrc/test/test_cudagraph.cu:36-45` 有測試程式，但沒有結果（推論：未知）。
  - graph pool 每個 process 各一份。
- **KV／權重共用**：
  - 權重：prefill 用 `torch.multiprocessing.reductions.reduce_tensor`（`bullet/rpc_server.py:32-37`）經 ZMQ 送出，decode 用 `param.data = cuda_tensor` 接上，並清掉自己的權重（`model_runner.py:369-391`、`utils.py:449-457`）。
  - KV：`bullet/memory_pool_rpc_v2.py`。prefill 建 pool 後把 `req_to_token`、K/V buffer、allocator 的 `mem_state` 送出；decode 以 RemoteClient 重建。free list 的鎖用 `fcntl.flock`（`bullet/smem_mutex.py:44`）。
- **scheduler 派工**：
  - tokenizer 只送給 prefill（`scheduler.py:286-289`）。
  - prefill 只做 extend；完成後 `pd_client.send_batch_v2`（:1894-1904；`bullet/req_rpc.py:21-60, 133-140`）用 ZMQ 送 rid、ids、`req_pool_idx`。
  - decode 在 `recv_requests`（:995-1001）收下，轉成 DECODE batch 後 merge 進 running（:1059-1084）。KV 不搬。
- **重要矛盾**：README 的預設是 overlap 開啟。這條路徑傳 `create_entry=enable_record_timing`（`tp_worker_overlap_thread.py:160-162`，我重讀確認過），而 `enable_record_timing` 預設 False 且**沒有 CLI 旗標**。所以 size 永遠不會寫進共享陣列，`set_adaptive_*` 一律回傳全部 TPC。
  - 結果：照 README 跑，SM 根本沒有切分，只有 MPS 共卡。
  - 固定切分要 `--disable-overlap-schedule` 才生效（`tp_worker.py:173-174`），但 layer-wise 只在 overlap 路徑。兩者無法同時用。

### 3.2 論文宣稱、程式碼缺少的
- **predictor .so**：不存在。grep 過 `*.so`、`*.joblib`、`*.pkl`、`*predict*`、`*profil*`；`server_args.py:356-357` 有一行被註解掉的 `profile/data.joblib`。
- **predictor 介面只接了一半**：
  - `_setup_function_signatures`（`shared_mng.py:135`）沒有任何地方呼叫，所以回傳型別 double 沒有宣告。
  - `predict_duration` 傳 6 個參數，宣告是 7 個。
  - decode 端 `queue_ms=None` 會讓 `int(None)` 丟 TypeError（`schedule_batch.py:1845-1855` → `shared_mng.py:201`）。
- **SLO 參數沒人用**：`ttft_norm_slo`、`tpot_norm_slo`、`sleep_factor`、`dont_decode_when_queueing` 只出現在 `server_args.py`。排程策略 `bullet` 等於 FCFS（`schedule_policy.py:111-112`）。
- profiling 與評測腳本：沒有。

### 3.3 移植到 0.5.19
可移植的概念只有兩個：
1. TPC 級 mask，可以在 forward 前隨時改。
2. decode stream 用 priority −1。

- 0.5.19 已經沒有 `tp_worker_overlap_thread.py` 與 `model_executor/cuda_graph_runner.py`（runner 改成 `runner/` 目錄），所以 Bullet 的碼不能直接搬。
- **難度**：
  - decode priority：**小**，一行；見 S0 的 P3。
  - 雙 process＋IPC 共用 KV：**大**。0.5.19 的 KV pool／allocator 與 Bullet 的 RemoteClient 介面差很多，還要補 Qwen3 的權重清除（`models/qwen3_moe.py:589-595` 是註解掉的）。
  - libsmctrl：**中到大**。要找 CUDA 13 的 stream 結構 offset（`MASK_OFF` 暴力搜尋），還要修 128-bit mask。而且它是寫 driver 私有欄位，每次升 driver 都可能壞。
  - green ctx 已經提供同等能力（且以 8 SM 為單位），沒有理由換成 libsmctrl。真正的差別是：libsmctrl 改 mask 不必換 stream，green ctx 要換 stream 並為每組各錄一份 graph。這只在需要很多種比例時才有影響（推論）。

### 3.4 原樣在 H200＋Qwen3-8B 上跑
- **依賴**：`torch==2.7.1`、`sgl-kernel==0.2.4`、`flashinfer_python==0.2.7.post1`、`transformers==4.53.0`；README 要求 Python ≥3.12.9、CUDA ≤12.6【已讀碼確認】。
- **Qwen3**：有 `qwen3.py`、`qwen3_moe.py`【已讀碼確認】。
- **H200 在 import 階段就掛**：`bullet/bullet_utils.py` 的 `get_num_tpcs()` 只有 a100/h100/a800/h20，H200 解析成 `h200` 後 KeyError。`TOTAL_TPCS = get_num_tpcs()` 在模組層執行，被 `server_args.py:27` import，所以**沒開 bullet 也會掛**【已讀碼確認】。
- **libsmctrl 一定會載入**：`SMController()` 包在 `if True:` 裡（`tp_worker.py:163-164`），必須先編好 `csrc/build/libsmctrl.so`。
  - `libsmctrl_set_stream_mask_ext` 的表在 x86_64 只到 12070／12080（`libsmctrl_core.c:276-409`），其他值會 `abort()`。
  - 我們 nano4 的 `cuDriverGetVersion`＝13000（`README.md` M8b 一列），所以一設 mask 就 abort，除非用 `MASK_OFF` 找到 offset【已讀碼確認＋我們的 driver 實測值】。
- **MPS**：`scripts/start_mps.sh` 不用 sudo，但會 `chmod 777` log 目錄；共用節點上要改成 700。`http_server.py:938-951` 找不到 MPS client 就殺掉 server（`--disable-no-mps-crash` 可跳過）【已讀碼確認】。
  - 以使用者身分起 MPS：nano4 上已實證可行（M0／M8）。
  - 推論：Slurm 共卡時，同節點其他使用者的 job 不能連上我們的 daemon，對我們自己沒有影響。
- **最少要改的地方**（才能讓「固定 TPC 切分」真的生效）：
  1. 補 `"h200": 66`。
  2. 用 `MASK_OFF` 找 CUDA 13 的 offset。
  3. 修 128-bit mask。
  4. 加 `--enable-bullet-engine --disable-overlap-schedule --fixed-prefill-tpcs P --fixed-decode-tpcs D`。
  5. MPS pipe 目錄改成私有。
- 這已經不是「原樣」了，而且得到的只是「兩個 process＋固定 TPC＋eager prefill」。
- **結論：不值得原樣跑。**

---

## 4. semi-PD（infinigence/Semi-PD）

### 4.1 機制位置【已讀碼確認，除非另註】
以下以 `python/sglang/srt/` 為起點。

- **不是單一 process**：P、D 是兩個 OS process，用 cudaIpc 共用權重、KV 與 `req_to_token`。只有 DP 路徑多一個 standalone process，它的 event loop 只是 `sleep(1)`（`managers/semi_pd_scheduler.py:218-245`）。
- **SM 切分**：`entrypoints/engine.py:540` 的 `_launch_semi_pd_subprocesses`。
  - :591 先設 `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=DECODE`，再啟動 D；等 D ready 後，:632 改成 PREFILL，再啟動 P。spawn 時子 process 繼承環境變數（:416）。
  - 比例來自 `python/sglang/semi_pd/utils.py:10-11`：P=80、D=100（重疊的上限，不是互斥切割；推論）。
  - 沒有 green ctx。執行期不能改比例：沒有重啟或切換 resident process 的碼。
- **decode 優先**：
  - 沒有 stream priority。
  - tokenizer 先送 D 再送 P（`managers/tokenizer_manager.py:157-160`）。
  - D 只跑 decode，但 prefill 的 KV 配置由 D 在自己的 event loop 裡代為處理（見下面的派工）。
- **prefill 切塊**：
  - 保留 chunked prefill：D 端 `PrefillAdder` 用 `chunked_prefill_size` 切（`managers/semi_pd_decode_scheduler.py:197-209`）。
  - mixed chunk 被禁用（:301-304）。
  - 沒有 layer-wise。
- **搶占**：只有原生 decode OOM retract；被退回的請求會送回 P（`semi_pd_decode_scheduler.py:90-151`）。
- **CUDA graph**：
  - 只有 D capture（`semi_pd_scheduler.py:409-411`）。P 不呼叫 `init_cuda_graphs`，所以一律 eager。
  - 各 process 各一個 `global_graph_memory_pool`。
  - P 強制關 overlap（`semi_pd_prefill_scheduler.py:59`）；D 可以用 overlap。
- **KV／權重**：
  - D 載入權重並配置 KV。`model_runner.py:346` 的 `get_ipc_info` 把所有 parameter、buffer、K/V、`req_to_token` 的 handle 交給 P。
  - P 的模型建在 meta device 上，`share_params_from_ipc`（:481-626）把 handle 映射回 tensor。底層是 `semi-pd-ipc/ipc.cpp:60-85`：`cudaIpcGetMemHandle`／`cudaIpcOpenMemHandle`。
  - **KV 由 D 分配**：D 呼叫 `prepare_for_extend` 配 slot 並寫進共享的 `req_to_token`；P 用 `pre_allocated_req_pool_indices` 直接讀（`managers/schedule_batch.py:923-935`）。page_size>1 會 NotImplementedError（:937）。
  - activation 不共享：`server_args.py:225-226` 把 `mem_fraction_static` 乘 0.9。
- **scheduler 派工**：
  - tokenizer 用 `AggregatedSocket` 把每個請求同時送給 D 和 P。
  - 每輪 prefill 的握手：
    1. P 送候選 rid，然後阻塞在 `bridge_socket.recv_pyobj()`（`semi_pd_prefill_scheduler.py:134`）。
    2. D 在 `recv_requests` 裡呼叫 `get_next_prefill_batch`（`semi_pd_decode_scheduler.py:310-337`），配好 KV 後回傳。
    3. P 跑 extend。
    4. P 送 `BatchProcessPrefillResultReq`。
    5. D 執行 `process_prefill_result`（:339-377），merge 進 running batch。
  - 推論：P 每一輪都要等 D 的 decode step 結束才拿得到回應，所以 prefill 派工被 decode step 長度拖住。
  - 推論：「通知時 KV 已寫完」靠 `.tolist()` 隱含同步，沒有明確的 event。
- **其他被關掉的**：radix cache（`server_args.py:326-331`）、mixed chunk、DP attention、grammar、EAGLE、logprob。

### 4.2 論文宣稱、程式碼缺少的
- Algorithm 1（window／step 的 SLO 回授調比例）、執行期改 MPS 比例、resident process 切換：**main 都沒有**。grep 了 `window|step_size|adjust|switch|slo|ttft|tpot|resident|ratio`，只命中事後統計（`evaluation/show_result.py`、`bench_serving.py`）。
- 論文說單一 process；實作是多 process 加 IPC。
- 遠端分支（`git ls-remote`）有 `add_8b_eval`、`distserve_base`、`evaluation_reproduce`、`fix_dp_attn`、`fix_ipc`、`fix_retract`、`init`、`remove_standalone`、`update_readme`。
  - `eval-settings` 第 9 節之前已 grep 過 `add_8b_eval`、`evaluation_reproduce`，也沒有 Algorithm 1。
  - 其餘分支沒讀（推論：不能排除）。
- 兩支評測腳本都沒設 SM 百分比，所以跑的是預設 80／100。

### 4.3 移植到 0.5.19
- 值得移植的概念：
  - **D 統一分配 KV，P 只寫**：避免兩邊的 allocator 衝突。0.5.19 單 process 本來就不需要。
  - **P 端保留 chunked prefill**：pdmux 強制 `chunked_prefill_size=-1`，semi-PD 證明分離架構下 chunk 仍然可用。
- 雙 process＋cudaIpc 移植難度：**大**。理由：
  - 0.5.19 的 model_runner、KV configurator、allocator 與 0.4.4 差很多。
  - semi-PD 改了 `model_runner.py`、`memory_pool.py`、`schedule_batch.py`、`scheduler.py`、`tokenizer_manager.py`、`engine.py`、`data_parallel_controller.py` 共七處核心檔。
  - 還要放棄 radix cache 與 mixed chunk。
- 換來的唯一新能力，是兩個 phase 各有自己的 Python process，CPU launch 不互搶 GIL。這點用 prefill CUDA graph 也能解決（見 S0 的 P1），而且成本小得多。

### 4.4 原樣在 H200＋Qwen3-8B 上跑
- **依賴**：`torch==2.5.1`、`flashinfer_python==0.2.3`、`sgl-kernel==0.0.5`、`vllm>=0.6.4.post1,<=0.7.2`、`transformers==4.48.3`；另需 `pip install -e semi-pd-ipc`（CUDAExtension）。docker 以 cu124 為底【已讀碼確認】。
- **Qwen3**：不支援。`models/` 只有 qwen／qwen2／qwen2_moe 系列，grep `qwen3` 零命中【已讀碼確認】。transformers 4.48.3 應該也不認得 Qwen3 config（推論）。要跑就得自己移植 `qwen3.py`（推論：qwen2 加上 q/k norm，規模和 qwen2.py 相近）並升級 transformers；後者可能又和 vllm 0.7.2 衝突（推論）。
- **root**：README 起 MPS 沒用 sudo，但關閉時用 sudo；評測腳本用 `sudo nvidia-cuda-mps-control -d`【已讀碼確認】。以使用者身分起 MPS 要自己設 `CUDA_MPS_PIPE_DIRECTORY`／`CUDA_MPS_LOG_DIRECTORY`，repo 裡沒有這兩個變數。nano4 上 MPS 不用 root 已實證（M0／M8）。
- **`CUDA_MPS_ENABLE_PER_CTX_DEVICE_MULTIPROCESSOR_PARTITIONING=1`**：要在起 daemon 的 shell 裡設，讓每個 client 能各自套用百分比。推論：腳本若用 sudo 起 daemon，這個變數可能被 sudo 清掉而沒有生效。
- **CUDA 13 driver**：cu124 wheel 理論上可以在新 driver 上跑（向下相容；推論）。
- **H200 的 P2P 檢查**：`ipc.cpp:75-80` 要求 P2P，否則 `exit(1)`。同一張卡對自己通常會回報可以，但沒驗證（推論）。
- **結論**：原樣不能跑 Qwen3-8B。要跑就得移植 model 檔並處理 transformers 版本，換來的是「MPS 80／100＋eager prefill＋關掉 radix」。**不值得。**

---

## 5. 機制總表

| | 0.5.19 pdmux（＝MuxWise 公開版） | Bullet 公開版 | semi-PD 公開版 | 我們已有（pyhook7/8） |
|--|--|--|--|--|
| SM 切分 | green ctx，8 SM 倍數，預建 G 組 | libsmctrl TPC mask＋MPS；預設路徑實際上沒切 | MPS 百分比（P80／D100，重疊） | green ctx＋GPC 感知 layout；或不切＋priority |
| 比例決策 | decode_bs 查表，事件觸發 | 固定（要關 overlap）；動態需要缺少的 .so | 啟動時固定 | 固定；budget AIMD |
| decode 優先 | 空間隔離＋送出順序 | stream priority −1（跨 process） | 送出順序＋SM 上限 | stream priority（`VP_PDMUX_PRIO`） |
| prefill 切法 | layer-wise（token 預算） | layer-wise（只在 overlap 路徑） | chunked prefill | 整段送（ASYNC）或 layer-wise |
| 搶占 | 無 | 無 | 無 | 無 |
| decode graph | 每組 stream 各一套，共用 pool | 有，process 私有 pool | 有，process 私有 pool | 同 pdmux |
| prefill graph | **無**（eager） | **無** | **無** | **有**（pyhook8，私有 pool，分區 stream capture） |
| KV／權重 | 單 process 共用 | 兩 process，torch IPC＋flock | 兩 process，cudaIpc，D 分配 | 單 process |
| 同時幾個 prefill | 1 | 1（prefill process 內排隊） | 1（握手串行） | 1 |
| 派工 | 單 thread lockstep，CPU 等 decode | ZMQ 轉交 batch | ZMQ 握手，P 等 D | prefill 改 worker thread，事件驅動合併 |

---

## 6. S0 組裝建議

- **目標**：在每個負載、每個 SLO 嚴格度下都 ≥ 最強 baseline，也就是 **SGLang 0.5.19 mixed-chunk 4096**。
  - 注意：A0 的 8B 只跑了 mixed2048，沒有 mixed4096（`A0.md`「限制」）。8B 的打平目標要先補一個 mixed4096 臂。
- **排序依據**：對打平的預期貢獻 ÷ 移植成本。
- **原則欄**：「PD 分離＝解耦兩個 phase、單卡＝更細粒度」。✓＝符合；△＝有張力；✗＝違背。

| 序 | 項目 | 來源 | 預期貢獻（推論，依 A0） | 成本 | 原則 |
|--|--|--|--|--|--|
| P1 | **pdmux prefill 走 CUDA graph**（私有 pool、在 prefill 分區 stream capture、buffer 不和 decode 共用） | 我們（pyhook8），三家都沒有 | **最大**。30B：A0 的 pd_prio solo TTFT 是 chunk 的 2.3～5 倍，幾乎全是 eager launch（每次 82～85 ms CPU）；去掉後排隊也會跟著縮（排隊是 prefill 慢的後果）。8B 較小：CPU 每次 32～37 ms，(a) 的 solo TTFT 已和 chunk 相同（47 對 48 ms），(b) 是 44 對 18 ms。 | 小：碼已存在，只差 serving 驗證與正式 patch | ✓ 補足（每個 phase 都有 graph） |
| P2 | **解耦迴圈**：prefill 不和 decode lockstep，完成改事件驅動合併；修好 0.5.19 bit-rot | 我們（pyhook7 ASYNC＋FIX） | 大。上游 lockstep 讓約 10% 的 token 碰到 70 ms 空檔（pyhook7 註解）。和 P1 合起來才是乾淨的 baseline。 | 小：已有 | ✓ 解耦 |
| P3 | **decode stream 高優先權** | Bullet 的 priority −1；我們的 PRIO | 中。在不分區或分區有重疊時保住 TBT。green ctx stream 的 priority 寫死 0（`greenctx_stream.cu:50`），改成參數只要一行。 | 小 | ✓ |
| P4 | **green ctx 分區＋依 decode_bs 查表換組**（MuxWise 的 yml 機制），換 Qwen3-8B 門檻，搭配 GPC 感知 layout | MuxWise／0.5.19 | 中，視負載而定。A0 沒量過分區版。decode 重的負載可能需要它；也可能輸給 P3 的「整卡＋priority」（work-conserving）。要和 P3 對比後二選一，或分區時也加 priority。 | 小：只是設定檔＋`--sm-group-num`；但每組要多錄一套 decode graph（顯存） | ✓ 空間解耦 |
| P5 | **允許多個 prefill 同時在途，或在 prefill 分區內保留 chunk**（解除 `chunked_prefill_size==-1` 限制） | semi-PD 的 P 端 chunked prefill | 中。A0 證實「單一 prefill 槽」本身會排隊（ρ 0.87～0.97）。P1 之後若 prefill 槽仍然忙，下一個瓶頸就是這裡。 | 中：要改 `update_split_prefill_batch` 的單槽假設、chunked req 的狀態、merge 邏輯；prefill graph 要按 chunk 檔位錄 | ✓ chunk 是 prefill 自己的粒度，不綁 decode |
| P6 | **SLO 寬時退回 colocate（mixed-chunk），預測 TBT 會違反才切分區** | DuetServe（無公開碼） | **對「每個 SLO 都 ≥ mixed-chunk」是保底**：寬 SLO 下 mixed-chunk 本來就強，切換可以保證不輸。但 P1～P5 做完後差距多大未知。 | 中到大：pdmux 要求關 overlap，mixed-chunk 4096 是開 overlap 的。執行中切換 event loop（`event_loop_pdmux` ↔ `event_loop_overlap`）要處理 running batch、future_map、graph 集合的交接；還要 TBT 預測（可以先用 decode_bs×context 的查表）。 | ✗ 違背（colocate 把兩個 phase 綁回去）。**仍值得做的條件**：P1～P5 之後在寬 SLO 下仍輸 mixed-chunk。「需要時才解耦」可視為時間上更細的粒度（`ARCH_PLAN` 已列為使用者指定的起點）。切換條件要明確寫成「預測 TBT 在門檻內」，耦合只在不影響 decode 延遲時才發生。 |
| P7 | **動態 SM 比例＋效能預測器**（輸入：佇列時間、prefill token、decode bs、context 總長、剩餘層數） | Bullet（.so 缺，介面是半成品） | 小到中。P4 的查表已經涵蓋大部分；預測器的價值在負載快速變動時。 | 大：要自己做 profiling 與預測模型（論文沒有可用碼）；green ctx 換比例要換 stream、等 sync，每種比例還要一套 graph | ✓ 更細粒度（時間上） |
| P8 | **layer-wise prefill 與 graph 並存**（每 k 層一段錄 graph，或依 token 預算控制每輪層數） | MuxWise／Bullet 的 layer-wise | 小。P2 改成整段送之後，layer-wise 的用途只剩「限制每輪 prefill 佔用」；有 P3／P4 隔離時用處不大。 | 中：每段一套 graph × chunk 檔位 | ✓ |
| — | **雙 process＋IPC**（Bullet、semi-PD） | | 唯一的好處是 CPU launch 不互搶 GIL，P1 已經解決 | 大 | ✓，但不做：成本高、還要放棄 radix／mixed |
| — | **libsmctrl** | Bullet | green ctx 已有同等能力 | 中到大，綁 driver 私有欄位 | 不做 |

- **建議的組裝順序**：
  1. P1＋P2（＝pyhook8 的 `pdpriog`）。
  2. 加 P3／P4 二選一的對照。
  3. 若在 prefill 重的負載仍輸，做 P5。
  4. 若在寬 SLO 仍輸，做 P6。
  5. P7、P8 排在「我們的優化」之後再評估。
- **每加一項的比較**：和 mixed-chunk 4096、以及「既有最快」在同 job、同節點比。

### 6.1 哪些 fork 值得原樣跑
- **MuxWise**：選擇性。它的演算法＝0.5.19 pdmux，所以建議改在 0.5.19 上只開 `VP_PDMUX_FIX`，加上 MuxWise 的分區 yml（換成 8B 門檻），當作「MuxWise 公開版」的打平目標。只有在需要「原封不動的 fork」這個標籤時，才另建 torch 2.6 環境跑 fork。
- **Bullet**：不值得。H200 在 import 就 KeyError；driver 13000 會讓 libsmctrl abort；README 的預設路徑根本沒有切 SM。修完已經不是原樣。
- **semi-PD**：不值得。沒有 Qwen3，依賴停在 torch 2.5.1／transformers 4.48；而公開版只是 MPS 固定比例＋eager prefill。
- 所以「既有最快」的真實數字，實際上要從 0.5.19 pdmux 的三種變體裡取：原樣（FIX）、MuxWise 分區 yml、pd_prio。三家原樣 fork 都不比這三種強（推論：依讀碼，三家都沒有 prefill graph，也都是單一 prefill 槽）。
