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

## 2. 量測：PP2 mixed vs TP2 mixed vs TP2 mixed 關 overlap（job 982460，2026-12-07）

- 設定：`jobs/mg_pp1.job.sh`；nano4 `25a-hgpn013`，同一對 GPU（0,1）依序跑三臂；1 h 56 m，`billing=10` ⇒ 依 §25 的算法（billing × h × 5）約 97 SU。
  三臂：**PP2**＝`--tp-size 1 --pp-size 2`、**TP2**＝`--tp-size 2`、**TP2 noov**＝TP2 ＋ `--disable-overlap-schedule`（歸因用：PP 強制關 overlap，§1.1）。
  三臂都是 mixed chunk（`mixed4096_p256`）、`--enforce-disable-flashinfer-allreduce-fusion`、hook＝`pp_hook41`（凍結的 pyhook41）。
  負載與 978755 相同：(a) ISL 2048／OSL 256，8..32 req/s × 1000；(c) ISL 8192／OSL 256，2..8 req/s × 600；同 seed、同 prompt 切片。
- 計分：`src/pd/score_multi.py`，**SLO ref 固定用 978755 槽 A 的 TP2 mixed solo**（與 `mg_gate4.py` 同一份；(a) TPOT_solo 3.55 ms、TTFT 33 ms；
  本 job 的 TP2 solo 是 3.52 ms，差異可忽略）。v1 tight：TPOT ≤ 26.6 ms（(c) 27.7 ms）且 TTFT ≤ 7.5 × solo。
- 明細與重算：`results/mg/pp_982460/`（原始 JSON、bench log、gpu.csv、`job.out`）；報表 `mg_pp_report.txt` 由
  `python3 src/pd/mg_pp_report.py results/mg/pp_982460 982460 results/mg/p2g4_978755 results/g3/ac_974399` 產生。

### 2.1 有效性【已證】
- 三臂 × 兩個負載：每個 phase rc=0、healthy=1、warm／solo 64/64、每個速率 1000/1000（(c) 600/600）；server log 在 `SIGTERM received` 之前
  沒有 Traceback／FATAL／HANG／RANK MISMATCH／OOM。
- 生效組態（server_args）：PP2 `pp_size=2`、`disable_overlap_schedule=True`、`pp_async_batch_depth=0`、`enable_mixed_chunk=True`；
  log 有「Disabling breakable prefill CUDA graph by default for pipeline parallelism」，PP 的每一個 Prefill batch 都是 `cuda graph: False`（(a) 0/6440）。
  TP2 `disable_overlap_schedule=False`、TP2 noov `True`；兩者都抓了 breakable prefill graph；Prefill batch 的 `cuda graph: True` 比例：TP2 (a) 6515/6516，TP2 noov (a) 6072/6073、(c) 10412/10413。
- TP2 臂與 978755 對得上：(a) v1 @90 25.15 vs 25.34、deadline k=3 12.62 vs 12.60；(c) v1 @90 5.50 vs 5.67（−3%）、k=3 3.27 vs 3.28。

### 2.2 goodput（req/s；v1 tight 與 deadline k=3，達標率 ≥90%／≥99% 的最大速率，格點間線性內插）【已證】

| 負載 | 指標 | PP2 | TP2 | TP2 noov | 978755 TP2 mixed |
|--|--|--:|--:|--:|--:|
| (a) | v1 @90% | **≈8.15**（只有 r8 過：0.93；r12 0.05） | **25.15** | 20.69 | 25.34 |
| (a) | v1 @99% | <8 | 24.11 | 20.07 | 24.13 |
| (a) | deadline k=3 @90%／@99% | <8／<8（r8 達標 0.00） | 12.62／12.01 | 8.58／8.06 | 12.60／12.00 |
| (c) | v1 @90% | **3.32** | **5.50** | 5.22 | 5.67 |
| (c) | v1 @99% | 3.03 | 5.05 | 5.02 | 5.07 |
| (c) | deadline k=3 @90%／@99% | <2／<2（r2 達標 0.73） | 3.27／3.03 | 3.14／2.27 | 3.28／3.03 |

代表點（`mg_pp_report.txt` 全表）：

| 負載 | 點 | 指標 | PP2 | TP2 | TP2 noov |
|--|--|--|--:|--:|--:|
| (a) | solo | TPOT p50／TTFT p50 | 5.01 ms／88 ms | 3.52／34 | 4.44／34 |
| (a) | r8 | TPOT p50／P99 ITL／TTFT p50 | 22.8／83.9／97 | 7.4／24.6／42 | 8.7／27.9／39 |
| (a) | r12 | TPOT p50／P99 ITL | 39.0／86.8 | 9.8／28.2 | 11.9／36.7 |
| (a) | r32 | out tok/s | 4,875 | 7,222 | 6,391 |
| (c) | solo | TPOT p50／TTFT p50 | 4.99／139 | 3.67／112 | 4.61／114 |
| (c) | r4 | TPOT p50／P99 ITL／TTFT p50 | 24.4／84.6／194 | 11.0／53.9／154 | 13.1／56.3／165 |
| (c) | r8 | out tok/s（offered ≈2,048） | 1,933 | 1,953 | 1,873 |

### 2.3 觀察
1. **PP2 失敗幾乎全是 TPOT**【已證】。v1 未達的拆分（TTFT-only／TPOT-only／兩者）：(a) r12 6/940/0、r16 6/681/271；(c) r4–r8 TTFT-only 一律 0
   （(c) 的 TTFT 門檻 831 ms 很寬）。TP2 在 (a) 要到 r28 才開始掉（r28 未達 4/345/0），也是 TPOT 先掉；TP2 noov 提早到 r24（4/571/1）。
2. **每 token 的底線就比 TP2 高**【已證】：solo TPOT PP2 5.01 ms、TP2 3.52、TP2 noov 4.44（單卡 TP1 是 3.60，974399）。
   PP2 比 TP2 多的 1.49 ms 裡，0.92 ms（62%）與「關 overlap」的成本相同，其餘 0.57 ms 是 PP 自己的（段間 p2p＋第一段要等最後一段回傳 next_token）【推論：假設 overlap 的成本在 PP 下與 TP2 相同】。
3. **含 prefill 的 microbatch 讓整圈變成約 84 ms**【已證數字／推論機制】：PP2 的 P99 ITL 在 (a)（2048 token 的 chunk）與 (c)（4096 token 的 chunk）都是約 84 ms，
   不隨 chunk 大小變；TP2 則從 (a) 的 25 ms 變成 (c) 的 50 ms。solo TTFT (a) PP2 88 ms，但單卡 TP1 做同一個 2048 token 的整模型 prefill 只要 36 ms，
   solo 時沒有別的 microbatch 搶，所以這段多出來的時間不是管線 bubble。兩種解釋目前分不開：(i) eager prefill（PP 下 prefill graph 關）的非 kernel 時間；
   (ii) PP loop 本身的同步／輸出處理延遲。(c) 的 solo TTFT（139 ms）反而比 TP1（145 ms）快，表示 (c) 的大 chunk 沒有這個多出來的時間，或被兩個 chunk 的管線化蓋掉。
4. **「microbatch 幾乎全是 mixed」不成立（按個數）**【已證】：PP2 的 mixed microbatch（2048 token 的 prefill ＋ 該 mb 的 decode）佔
   (a) r8 8%、r16 31%、r20–r32 36–38%；其餘是純 decode（計法：每段一行 Prefill batch＝一個 mixed mb；純 decode ≈ Decode batch 行數 × 40，
   因為 `decode_log_interval=40` 且計數器只在純 decode batch 前進）。這和 TP2 的比例差不多（r24 34%）。若按時間算，mixed 佔大半是可能的（見 5），但沒有直接量。
5. **(a) 飽和點是並發上限，不是 GPU 用完**【已證】：r20 起每個 mb 的 running p50 123–125（上限 `256 // pp_size`＝128），queue 一路漲（r32 p50 137），
   TPOT 停在約 52 ms；250 個請求 ÷ 52 ms ≈ 4,800 tok/s，正好是 r24–r32 的 4,657–4,875 tok/s。同時 GPU 功耗只有 468–484 W（TP2 650–690 W）。
6. **GPU 閒置：(a) 大、(c) 小**【已證數字】：nvidia-smi util 在 TP2 是 100%（NCCL 自旋也算），所以不能當忙碌比例，改看功耗。
   (a) PP2 util 40–48%、功耗 383–484 W；(c) PP2 r8 util 86–88%、649 W、SM 時脈掉到 1,770–1,785 MHz（TP2 691 W、1,710–1,740 MHz）。
   觀察期間記下的「約 40%／約 400 W」只適用於 (a) 低負載；(a) 飽和時是 43–48%／440–484 W，(c) 幾乎沒有閒置可以填。
   粗估（【推論】）：(a) r24 每段 897 個 mixed mb，若每個 mixed mb 每段約 44 ms（solo TTFT 88 ms ÷ 2），已佔 55 s 量測窗的約 72%；
   若 mixed mb 的計算量只有約 18 ms／段（TP1 36 ms ÷ 2），897 × 18 ms ≈ 16 s ≈ 29%，再加約 1,440 個純 decode mb（每段每個幾 ms，未量）。
   這個帳和「mixed mb 內部有大段非 kernel 時間」相容，但 lock-step 互等（一個 mb 走兩段時另一段只有短的 decode mb 可做）也會給出約 50% 的 util，
   兩者用這些資料分不開。

### 2.4 歸因：PP 的差距有多少是「關 overlap」【已證數字；拆分是推論】

| 負載 | 指標 | TP2 → TP2 noov | TP2 noov → PP2 | overlap-off 佔差距 |
|--|--|--:|--:|--:|
| (a) | v1 @90% | 25.15 → 20.69（−4.46，−18%） | 20.69 → ≈8.15（−12.5） | ≈26% |
| (c) | v1 @90% | 5.50 → 5.22（−0.28，−5%） | 5.22 → 3.32（−1.90） | ≈13% |
| (a) | deadline k=3 @90% | 12.62 → 8.58（−4.04） | 8.58 → <8 | 只知道 PP 的部分 >0.58 |
| (a) | solo TPOT | 3.52 → 4.44（+0.92 ms） | 4.44 → 5.01（+0.57 ms） | 62% |
| (a) | 飽和 tok/s（r32） | 7,222 → 6,391 | 6,391 → 4,875 | ≈35% |

- 剩下的 74%（(a)）／87%（(c)）是「PP 結構（lock-step 兩個 microbatch、段間 p2p、每 mb 128 上限）＋ prefill graph 關 ＋ eager prefill」三者合起來，
  這三臂分不開。拆分也假設 overlap-off 在 PP 下的成本和在 TP2 下相同。
- PP2 的 @99% 與 k=3 是設限值（<8、<2），所以那兩列不給百分比。

## 3. 建議：同卡 PD 要不要移植到 PP（G4：用另一個 phase 填管線 bubble）

**結論：不移植。多卡線維持 TP2；如果要找比 TP2 更好的多卡組態，下一個該量的是 DP2（兩個獨立的單卡副本），不是 PP。**

### 3.1 上限論證：就算 bubble 完美填滿，PP2 最多等於 DP2【推論】
- PP2 的每張卡放一半的層、處理所有 token 的那一半層；每個 microbatch（≤128）依序經過兩段。所以「完美管線化」的 PP2，計算量、記憶體流量、
  每個 token 的延遲（一個 mb 走完整個模型的時間）都和「兩個單卡副本各服務一半請求」（DP2）一樣；PP 只會再多出段間 p2p、兩個 mb 的 lock-step 耦合，
  而且強制關 overlap（2.4：TP2 上 −18%／−5%）。Qwen3-30B-A3B-FP8 單卡放得下（974399 就是單卡跑的）【已證】，所以 PP 沒有「放不下才需要」的理由。
- 因此 **PP2 ＋ 任何排程（包括完美的 G4）≤ DP2 ＋ 同一種每卡排程**。G4 在單卡上的對應物是 pdgo／M2b（pdmux 要求關 overlap，§1.3），
  DP2 在 Poisson 隨機分流下的 goodput＝2 × 單卡 goodput。用同一個 TP2 ref 重算 974399 的單卡臂（`mg_pp_report.txt` 末段）：

| 負載 | 指標 | 實測 PP2 | 上限 2×TP1 M2b | 2×TP1 pdgo | 2×TP1 mixed | TP2 目標 |
|--|--|--:|--:|--:|--:|--:|
| (a) | v1 @90% | ≈8.15 | 30.7 | 24.6 | 31.4 | 25.15（mixed） |
| (a) | v1 @99% | <8 | 22.2 | 17.8 | 30.1 | 24.11（mixed） |
| (a) | deadline k=3 @90% | <8 | 16.2 | 16.1 | 12.6 | 12.62（mixed）；13.32（978755 pdgo，有卡死紀錄） |
| (c) | v1 @90% | 3.32 | 6.3 | 6.3 | 6.3 | 5.50（mixed；978755 5.67） |
| (c) | v1 @99% | 3.03 | 3.9 | 3.9 | 6.0 | 5.05（mixed） |
| (c) | deadline k=3 @90% | <2 | 3.9 | 3.9 | 3.7 | 3.27（mixed）；4.14（978755 pdgo） |

- **誠實的讀法**：這個上限**沒有**排除「PP2＋G4 在 @90% 追上 TP2」——(a)(c) 的 v1 @90% 與 (a) 的 k=3，上限都高於 TP2。
  在 @99%（(a) 22.2 < 24.1、(c) 3.9 < 5.05）與 (c) k=3（3.9 < 4.14）上限已經低於 TP2 的最佳臂。
- 但這個上限**就是 DP2 本身**：達到上限的方式是把 PP 做得和 DP2 一模一樣，而 DP2 不用移植（單卡 M2b 已經有），PP 只會在它之下。
- 離上限有多遠：實測 PP2 (a) ≈8.15 vs 上限 30.7（3.8 倍），(c) 3.32 vs 6.3；每 token 底線 5.01 ms vs 單卡 3.60 ms，(a) solo TTFT 88 vs 36 ms。
  G4 要把 (a) 從 ≈8 拉過 25（3 倍以上）。前例：同卡 PD 在 v1 @90% 從來沒有贏過 mixed——單卡 M2b 15.35 vs mixed 15.72，
  TP2 pdgo／green ctx 22.4／22.1 vs mixed 25.3（§25）；它只在 deadline k=3 有贏。所以沒有證據顯示 G4 能在 v1 上帶來 3 倍。
- 上限表的限制：單卡數字來自別的 job／節點（974399，hgpn069）、別的速率格點；DP2 沒有實測，也假設負載平衡器完美（隨機分流；round-robin 只會更好）。
  所以表中的上限是【推論】，不是量測。

### 3.2 bubble 真的可以填嗎【推論】
- (c) 的 GPU 幾乎沒閒（util 86–88%、649 W、時脈已降），G4 在 (c) 能填的很少；PP2 在 (c) 輸的是 TPOT（含 4096 token prefill 的 mb 把整圈拉到約 84 ms），不是容量。
- (a) 的閒置大（功耗 470–480 W），來源有兩種可能（2.3 第 3、6 點）：若是 (i) eager prefill 的非 kernel 時間，開 prefill graph 就能修，遠比搬一整套同卡 PD 便宜；若是 (ii) PP loop 的 lock-step／同步，prefill graph 修不了，G4 才有東西可填。(c) 的 solo TTFT（139 ms，比 TP1 的 145 ms 還快）不支持「每次 prefill 固定多一段 eager 開銷」，所以 (i) 只是候選，未驗證。
- 移植成本（§1.5）：3–5 個工作天、300–500 SU，還要碰模型 forward 與兩條管線的一致性；TP2 版本的 PRIO 死結（MULTIGPU_P2_DESIGN §22–§33）到現在還沒解，
  PP 版會多一組 communicator，風險只會更高。

### 3.3 可能改變基準的後續（**都沒有投**；成本以 nano4 60 SU/GPU-h 估最壞值，括號內是依本 job billing=10 的實際算法）
1. **PP2 ＋ `--cuda-graph-backend-prefill=breakable`**（先做；能不能動到基準未知）：直接分辨 2.3 第 3 點的 (i)／(ii)——(i) 成立則 (a) 的 solo TTFT 與 P99 ITL 會降，(ii) 則不會。PP2 臂 (a)＋(c) 本 job 共約 41 分 ⇒
   2 GPU × 0.7 h × 60 ≈ **85 SU（約 35 SU）**。不論結果如何，上限仍是 DP2（3.1）。
2. **PP2 ＋ `--pp-async-batch-depth 1`**（3 個 microbatch）：可以減少段間互等，但每 mb 上限降成 85、一個 token 的一圈要等 3 個 mb，
   PP2 現在輸的是 TPOT，所以預期 v1 不會變好【推論】。同上約 **85 SU（約 35 SU）**；可和 1 合成一個 job（約 170 SU／70 SU）。
3. **DP2 實測**（兩個 TP1 副本＋round-robin 分流，mixed 與 M2b 兩臂，(a)＋(c)）：驗證 3.1 的上限表與「DP2 > TP2（@90%）」這個推論；
   約 2 臂 × 40 分 × 2 GPU ⇒ **約 160 SU（約 70 SU）**。這一項比 1、2 更影響多卡線的方向。
