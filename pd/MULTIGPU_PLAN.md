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

> [!note] 12-06 協調者裁定（P1 回報後）
> - **登記錯誤**：P1 判讀的條件 2 寫成「同時跑的 D all-reduce p50 ≤ 整卡單獨 2×」並註「換算成每步：96 × 增量 ≤ TP1 decode step 的 10%」。
>   兩者並不等價（2× ＝ +10.9 µs × 96 ≈ 1.05 ms，已是 bs 1 step 的 28%），是登記時的換算錯誤。microbench 的換算只當上限。
> - **P2 判準改成直接量**：TP2 下 pdgo 的 TPOT／ITL 對 TP2 mixed，以及 serving 中 D all-reduce 在 P 同時跑時的實際增量（per-step 計時）。
>   每步時間的分母用 TP2 實測，不再用 P1 的換算。可以進 P2 設計：見 [MULTIGPU_P2_DESIGN.md](MULTIGPU_P2_DESIGN.md)（核准後才實作）。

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

## P1 結果（12-06，job 976899，hgpn013，2 GPU，30 s，約 0.1 SU）

資料：`results/mg/p1_976899/mb.jsonl`（每點 200 次、單趟、兩 rank 取較大值）。`job.out` 是拓樸的唯一證據，例外保留（GPU UUID 已遮）。

**作廢的第一版（976897）**：小訊息全部卡在 25–27 µs、不隨 SM 變，是 Python 下發間隔，不是 GPU 時間。
976899 在每段計時前先放一個約 30 ms 的 spin kernel，讓所有 op 先排進佇列再計時；大訊息（≥8 MB）兩版一致（例：8 MB NCCL 8 SM 110.3 對 110.5 µs），
小訊息從 25 µs 降到 9–13 µs。976897 的資料保留在 `results/mg/p1_976897/`，只有 ≥8 MB 的列可用。

**Q0.4 拓樸【已證】**：GPU0–GPU1 是 NV18（18 條 NVLink × 26.562 GB/s，HGX／NVSwitch 類），fabric CliqueId 0。CA 在 TP2 可用（full_nvlink True，上限 8 MB）。

**(i) all-reduce p50（µs）對分區 SM 數**

| 訊息 | 後端 | 8 | 16 | 32 | 64 | 120 | 整卡 132 |
|--|--|--|--|--|--|--|--|
| 4 KB（bs 1） | NCCL | 9.0 | 9.1 | 9.0 | 9.0 | 9.0 | 9.0 |
| 4 KB | CA | 10.1 | 10.1 | 10.2 | 10.2 | 10.0 | 10.0 |
| 256 KB（bs 64） | NCCL | 23.1 | 18.0 | 12.8 | 12.9 | 12.7 | 12.6 |
| 256 KB | CA | 13.5 | 11.9 | 11.0 | 10.9 | 10.8 | 10.9 |
| 1 MB（bs 256） | NCCL | 37.1 | 27.3 | 19.0 | 18.2 | 18.2 | 18.0 |
| 1 MB | CA | 22.8 | 15.9 | 14.7 | 14.6 | 14.3 | 14.3 |
| 8 MB（chunk 2048） | NCCL | 110.5 | 77.7 | 49.3 | 48.8 | 48.3 | 48.9 |
| 8 MB | CA | 92.9 | 51.9 | 45.9 | 43.5 | 42.9 | 42.6 |
| 32 MB（chunk 8192） | NCCL | 270.8 | 189.1 | 155.7 | 137.1 | 137.4 | 137.5 |

**(ii)(iii) D 訊息 256 KB 在 D 分區；P 分區同時跑 16 MB all-reduce（ii）或 8192² GEMM（iii）。p50（p90）µs**

| (P, D) | 後端 | D 單獨 | D＋P all-reduce | D＋GEMM | P 單獨 → 同時 |
|--|--|--|--|--|--|
| (112, 16) | NCCL | 17.7 | 24.6（33.6） | 23.6（25.5） | 77.7 → 81.3 |
| (112, 16) | CA | 11.9 | 20.8（26.5） | 15.2（16.4） | 77.6 → 78.9 |
| (96, 32) | NCCL | 12.9 | 22.6（30.7） | 17.2（18.8） | 77.7 → 78.8 |
| (96, 32) | CA | 11.1 | 19.3（26.1） | 14.6（16.1） | 77.7 → 78.9 |
| (64, 64) | NCCL | 12.9 | 23.6（30.9） | 16.2（18.0） | 78.2 → 81.1 |
| (64, 64) | CA | 11.1 | 19.4（24.2） | 13.4（14.7） | 78.3 → 79.0 |

沒有 hang（所有點都有 90 s watchdog，未觸發）。

**對照預期**
- E1【部分成立】：D 訊息 ≤32 KB 在任何 S 都持平（約 9–10 µs）。但 256 KB–1 MB 在 NCCL 下 S＝16 已明顯變慢（256 KB +43%，1 MB +52%），S ≥ 32 才持平；CA 在 S＝16 只慢約 10%。
  「CA 約 10 µs 對 NCCL 約 20 µs」**不成立**：4 KB 時 NCCL（LL 協定）9.0 µs 反而比 CA 10.0 µs 快；CA 從 128 KB 起才勝，S 小時勝更多。
- E2【成立】：8 MB 在 8／16 SM 是整卡的 2.26／1.59 倍，32 SM 起持平；32 MB 在 32 SM 仍 +13%，64 SM 起持平。
- E3【成立，但邊緣】：同時跑時 D p50 為整卡單獨的 1.78×（CA）～1.87×（NCCL）（D ≥32 SM）；p90 到 2.4×。P 只慢 1–4%。
  干擾比 GEMM 大很多，而且和 D 分區大小幾乎無關（16／32／64 SM 都是 +8～11 µs）⇒ 爭用點不在 SM，是 NVLink／NVSwitch 或 copy 路徑【推論】。
- E4【不成立（邊緣）】：GEMM 讓 D 慢 21–33%（相對同分區單獨）；相對整卡單獨是 +23～37%。預期 <30%。GEMM 與 D 只共用 L2／HBM／功耗，比預期的影響大一點。

**P2 可行條件（照預先登記判）**
- 條件 1（沒有 hang）：**過**。
> [!superseded] 被 P1b（976919，12-06）取代：976899 的 (ii)(iii) 沒有檢查 P 是否全程覆蓋 D，D 有一部分跑在 P 結束之後，增量被低估。
> P、D 同時起跑（共用 gate）後，D p50 約 26–28 µs ＝ 整卡單獨的 2.4–2.6×，**比值條件不過**。見下方「P1b 結果」。
- 條件 2 的比值部分（D ≥32 SM、最差同時 p50 ≤ 整卡單獨 2×）：**過**（1.78× CA、1.87× NCCL）。
- 條件 2 的每步換算（96 × 增量 ≤ TP1 decode step 的 10%）：**看分母而定，最嚴分母不過、同 bs 分母過**。
  - ⚠ 登記時的換算本身有誤：「≤2×」和「每步 ≤10%」並不等價。2× 等於增量 +10.9 µs，× 96 ≈ 1.05 ms，已經是 bs≈1 step 的 28%。下面兩個都報，不挑其中一半當判準，交協調者裁定。
  - 分子都是 bs 64（256 KB）訊息的增量（(ii)(iii) 只量了 bs 64）。分母兩欄：
    - **solo 分母**：mixed solo T_iter 3.6–3.7 ms（972794 g0／g4 solo，bs＝1）。這是 bs 1 的 step，和 bs 64 的分子沒有配對，只當最嚴上限。
    - **同 bs 分母**：TP1 pdgo（D 64 SM）在 (a) r13–r14 的 TPOT 中位數 14.9–15.9 ms（972794 g1；Little 估在途約 52–59 個 request，含 prefill 中的，decode bs 略低）。這就是 TP1 同卡 PD 在 bs≈50–60 的實際 decode 步間隔。

  | 情況（D ≥32 SM） | 增量 | × 96 | ÷ solo 3.7 ms | ÷ 同 bs 15 ms |
  |--|--|--|--|--|
  | P 連續 all-reduce，CA | 8.4 µs | 0.81 ms | 22% | 5.4% |
  | P 連續 all-reduce，NCCL | 11.0 µs | 1.06 ms | 29% | 7.1% |
  | P 跑 GEMM，CA | 3.7 µs | 0.36 ms | 9.7% | 2.4% |
  | P 跑 GEMM，NCCL | 4.6 µs | 0.44 ms | 12% | 2.9% |

  - TP2 後每卡計算減半，同 bs 的 step 會比 15 ms 短（若接近減半約 7.5 ms，CA 最差情況約 11%，邊緣）【推論】。所以真正的分母要等 P2 的 TP2 step 實測。
  - 實際 prefill 不是連續 all-reduce：(c) 的 TTFT_solo 147 ms 是 8192 輸入 ＝ 2 個 4096 chunk，每 chunk 每層約 1.5 ms，TP2 約 0.77 ms；
    2 次 16 MB all-reduce 共約 0.16 ms ⇒ P 的通訊佔空比約 17%。加權增量 ≈ 0.17 × 8.4 ＋ 0.83 × 3.7 ≈ 4.5 µs → 約 0.43 ms／步【推論，沒有量過】。
- 另一個不屬於同卡 PD、但 TP2 本身就有的成本（G6）：沒有 P 干擾時，D 每步的 all-reduce 為 96 × 9–10 µs ≈ 0.9 ms（bs 1）、96 × 10.9 µs ≈ 1.05 ms（bs 64，CA）。
  前者是 bs 1 step 3.7 ms 的 24%，後者是同 bs step 15 ms 的 7%。TP2 的計算減半要先付這筆。
- 已知缺口：(ii)(iii) 沒有量 bs 1／8 的 D 訊息在 P 干擾下的增量（solo 分母那欄沒有配對分子）。要配對的話，(ii)(iii) 加 bs 1、8 再跑一趟，約 0.1 SU。
- 做法裡寫 S＝128（green ctx 上限），實跑用 120（8 SM 的倍數，另一分區留 8 SM 以上）。

> [!superseded] 本段與上方每步換算表用的是 976899 低估的增量（+8～11 µs）；P1b（976919）全程覆蓋的增量是 +13～18 µs，見「P1b 結果」。

**結論**：條件 1 過、條件 2 的比值過；每步換算用 bs 1 分母不過、用同 bs 分母過，而且這兩個子條件在登記時就不等價 ⇒ 不自行進 P2，回報協調者裁定。
- 最差情況（P 連續 all-reduce）下，同卡 PD 讓 TP2 decode 每步多 0.8–1.1 ms；照實際佔空比估約 0.4 ms。相對 TP1 同 bs 的 step（約 15 ms）是 3–7%，相對 TP2 的 step（估約 7.5 ms）約 6–14%。
- 若進 P2：D 走 CA（每個 D 訊息大小都不輸 NCCL 超過 1 µs，S 小時大勝），D 分區 ≥32 SM。
- 證據等級：(i)(ii)(iii) 數字【已證，單趟 n＝1、200 次取 p50】；同 bs 分母【已證，972794 g1】；TP2 step 估計；佔空比加權與爭用點在 NVLink【推論】。

## P1b 結果（12-06，協調者第 2 項：補 bs 1／8＋爭用機制，只量不調）

- job 976919（hgpn011，2 GPU，1.5 分，約 0.1 SU），腳本 `src/pd/mb_ar_contend.py`，資料 `results/mg/p1b_976919/mb.jsonl`。
- **計時法**：P、D 兩個 stream 都等同一個 gate event（第三個 stream 上約 150 ms 的 spin），所有 op 排進佇列後一起起跑。
  D 的總時長只佔 P 的 1–39%，所以 D 全程落在 P 執行期間。
  - 自檢：`none` 列回到 9–13 µs（同 976899）；P 16 MB 的 op p50 約 80 µs（976899 單獨 78 µs）。
- **作廢的兩版（保留資料、不用）**：
  - 976911（`results/mg/p1b_976911/`）：每個 stream 各自 spin，有 14 列 D 不在 P 期間內。
  - 976913（`results/mg/p1b_976913/`）：P 的 op 數 ×3 後，排佇列的時間超過 spin，D 幾乎全部在 P 結束後才跑（增量 ≈0）。
  - 同一原因也影響 976899 的 (ii)(iii)：當時沒有覆蓋檢查，那組 +8～11 µs 是低估（見上方 superseded）。
  - 976919 的 `p_covers_d` 欄在 gate 版是擲硬幣（兩邊起點只差幾 µs），改用 span 比例判斷。

**D all-reduce p50（µs），括號是相對 D 單獨的增量；D 分區 32 SM（P 分區 96 SM）**

| D bs | D 後端 | 單獨 | P nccl 16 MB | P nccl 8 MB | P CA 8 MB | P 本機 HBM（SM kernel） | P 本機 memcpy | P GEMM |
|--|--|--|--|--|--|--|--|--|
| 1 | CA | 10.1 | 28.6（+18.4） | 28.4（+18.3） | 27.5（+17.4） | 25.5（+15.4） | 21.6（+11.5） | 27.3（+17.1） |
| 1 | NCCL | 9.3 | 25.5（+16.2） | 25.4（+16.0） | 26.5（+17.1） | 20.6（+11.3） | 21.9（+12.5） | 11.7（+2.4） |
| 8 | CA | 10.4 | 26.1（+15.8） | 28.4（+18.0） | 27.3（+17.0） | 26.0（+15.6） | 23.6（+13.3） | 17.1（+6.8） |
| 8 | NCCL | 9.8 | 27.5（+17.6） | 24.7（+14.8） | 27.3（+17.5） | 23.2（+13.4） | 22.0（+12.2） | 12.5（+2.7） |
| 64 | CA | 11.4 | 25.9（+14.5） | 27.1（+15.6） | 27.1（+15.7） | 30.5（+19.1） | 27.3（+15.9） | 18.1（+6.7） |
| 64 | NCCL | 13.0 | 26.7（+13.6） | 26.9（+13.9） | 27.8（+14.8） | 30.9（+17.9） | 30.4（+17.3） | 18.0（+4.9） |

- P 的速率：nccl 16 MB 208 GB/s、nccl 8 MB 173、CA 8 MB 194（以訊息位元組計）；HBM kernel 3.97 TB/s、memcpy 3.77 TB/s（搬移位元組）。
- D 分區 64 SM：all-reduce 干擾的增量不變（+13～18）；HBM／memcpy 干擾降到 +5～12；GEMM +3～6。
- bs 1 CA 在 GEMM 下 +17.1 是單點異常（同列 NCCL +2.4、bs 8 CA +6.8），不解讀。

**機制測試（D＝CA 列；NCCL_NCHANNELS 會同時改 D 的 NCCL，所以不看 D＝NCCL）**

| 變因 | P 速率 | D 增量（bs 1／8／64） |
|--|--|--|
| NCCL_MAX_NCHANNELS＝4 | 79 GB/s | +17.7／+14.3／+15.3 |
| ＝16 | 194 GB/s | +17.1／+15.9／+15.8 |
| 預設 | 208–210 GB/s | +18.4／+15.8／+14.5 |
| P 分區 32／64／96 SM（D 32 SM，bs 64） | 199／212／212 GB/s | CA +15.7／+15.2／+14.5；NCCL +12.4／+14.5／+14.1 |

**判讀**
- 【已證】all-reduce 干擾的增量約 **+13～18 µs，而且幾乎是常數**：和 D 訊息大小（4 KB–256 KB）、D 後端（CA／NCCL）、D 分區（32／64 SM）、
  P 分區（32–96 SM）、**P 的速率（79 → 210 GB/s，差 2.7 倍）**都無關。
  ⇒ 不是 NVLink／NVSwitch 頻寬不夠（P 只用了 79 GB/s 時一樣慢），也不是 D 的 SM 不夠。
- 【已證】copy engine 不是必要條件：P 改用 CA（一般 kernel 直接讀寫對端記憶體，不走 copy engine）時增量一樣。
- 【已證】沒有跨卡通訊的本機大流量（HBM kernel、memcpy，約 4 TB/s）也會造成同量級的增量，而且這種會隨 D 分區變大而減半；all-reduce 干擾不會。
  所以至少是兩種不同的效應，不合成一句。
- 【推論】常數型增量比較像「每次 D all-reduce 裡幾次跨卡同步（寫旗標 → 對端輪詢）的往返延遲，在對端或本機記憶體系統忙的時候被拉長」，
  而不是頻寬分配。這版沒有能直接分開的量測（memcpy 是否真的不佔 SM 也沒驗證），只記為推論。
- GEMM（運算為主）的影響最小：+2～7 µs。

**對 P2 的意義**（microbench 只當上限，判準以 P2 的 TP2 實測為準）
- 最差同時（P 連續 all-reduce，D＝CA，bs 64）：+14.5 µs × 96 ≈ 1.4 ms／步；P 跑 GEMM 時 +6.7 µs × 96 ≈ 0.64 ms。
- 照 prefill 的通訊佔空比約 17% 加權：0.17 × 14.5 ＋ 0.83 × 6.7 ≈ 8.0 µs → 約 0.77 ms／步【推論】。
  相對 TP1 同 bs 的 step（約 15 ms）約 5%；相對 TP2 的 step（估約 7.5 ms）約 10%。
- 這個增量不能靠加大 D 分區或改 D 的後端消除（兩者都不影響）；能影響它的只有「P 和 D 的通訊是否同時發生」。P2 的現場探針（設計 §1.5）會直接量 serving 下的實際值。
