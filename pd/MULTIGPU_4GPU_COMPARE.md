# 4 卡比較設計：同卡 PD 對跨卡 PD 分離、對 colocate、對其他架構（2026-12-08，可行性研究，0 SU，未投遞）

> 狀態：**草案＋預先登記草稿**。等 §51（結構修法）有結果、協調者裁定後才補登記細節並投遞。
> 本文件不改任何既有檔案、不改 `jsrv52`／`pyhook47`；所有 harness 改動都寫成「新 wrapper（暫名 `jsrv53`）＋新計分器」的規格。

標記：【已證】＝讀碼或在 nano4 登入節點直接看到；【推論】＝由已證事實推得、未實跑；【未驗】＝查不到或沒查。

## 0. 範圍與前提

- 問題：同卡 PD 的賣點是「不浪費資源」。要對照的是：
  1. **跨卡 PD 分離**：P、D 各佔固定的卡。
  2. **colocate**：mixed chunk。
  3. （選做）**其他架構的多卡同卡／半分離系統**。
- 已裁定的框架：**4 張卡、前提是「模型必須切到多卡」**，所以每個 serving 單元都是 TP2。
- 三個臂：

| 臂 | 組成 | 4 卡用法 |
|---|---|---|
| **D**（跨卡分離） | SGLang 原生 disagg：1P（TP2）＋1D（TP2）＋`sglang_router --pd-disaggregation` | GPU 0–1＝P，GPU 2–3＝D |
| **S**（同卡 PD，我們的） | 2 個 TP2 同卡 PD instance＋router | 每對卡一個 instance，P／D 兩執行緒共用整對卡 |
| **M**（基準） | 2 個 TP2 mixed instance＋同一個 router | 同上，mixed4096_p256 |

- **前提的誠實註記**：Qwen3-30B-A3B-FP8 權重約 29 GB，其實放得進一張 H200。「必須切」是人為前提。
  - 在 TP2 前提下，4 卡的分離組態**只有 1P1D 一種**。
  - 若不受前提限制，分離的支持者會選 TP1 的 3P1D／2P2D／1P3D 挑最佳比例。
  - 所以本實驗的結論範圍是「TP2 前提下、唯一可行的 1:1 固定切分」，**不是**「分離在最佳比例下」。見 §7 的效度威脅。
- **TP4**（單一 TP4 instance 當 S）不在範圍內，理由見 §2.4。

## 1. Q1：SGLang 0.5.19 能不能在一台 nano4 上跑 1P（TP2）＋1D（TP2）？

### 1.1 結論
**讀碼與單卡先例都說可以；跨卡 TP2 版本從沒跑過**。要先過一個 smoke 閘門（§5.1）。

### 1.2 證據
- **旗標**【已證，`srt/server_args.py:3176-3245`】：
  - `--disaggregation-mode {null,prefill,decode}`
  - `--disaggregation-transfer-backend`：預設 `mooncake`，可選 `mooncake／nixl／ascend／…`（`:253`）
  - `--disaggregation-bootstrap-port`：預設 8998
  - `--disaggregation-ib-device`：只有 mooncake 用
- **TP 相容**【已證】：
  - `pd_disaggregation_hook.py` 對 prefill／decode 沒有 TP 限制，只擋 fake 後端、radix＋spec 等組合。
  - nixl 的 `conn.py:780-830` 處理 prefill_tp ≠ decode_tp 的 head 切片；P、D 的 TP 相同時是 rank 對 rank 直接配對。
  - decode server 會自動強制 chunk cache（`pd_disaggregation_hook.py`，`disable_radix_cache=True`）。
- **單卡先例**【已證】：
  - `jsrv30`～`jsrv52` 的 `npd*` 臂在**同一張卡**上跑過 P＋D＋nixl＋router（858211、885393／885394）。
  - log 有 `NIXL KVManager initialized with backend: UCX`。
  - 時間切片版的輸出與 mixed 逐位元相同（SCENARIOS「E」）。
- **SGLang 自己同節點跨卡的 PD 測試用法**【已證】：`test/manual/*/test_*disagg*`、`test_nixl_transfer_engine_e2e.py:154` 都是
  「所有 process 看得到全部 GPU，用 `--base-gpu-id` 錯開」，**不是**各自設 `CUDA_VISIBLE_DEVICES`。

### 1.3 venv 裡有什麼（nano4 登入節點，`$HOME/q?ub/root/venv/sglang`）【已證】
- `sglang 0.5.19`、`sglang-router 0.3.2`（Rust router；`sglang_router/mini_lb.py` 也在）、`torch 2.13.0`、`nvidia-nccl-cu13 2.29.7`。
- **nixl 1.4.0**（`nixl`、`nixl-cu12`、`nixl-cu13`）：
  - 內附 UCX（`nixl_cu13.libs/ucx/`）：`libuct_cuda`（cuda_copy／cuda_ipc）、`libuct_cma`、`libuct_ib*`。
  - 插件有 `libplugin_UCX.so`、`LIBFABRIC`、`GDS*`、`POSIX`、`OBJ`、`GPUNETIO`。
- **mooncake-transfer-engine 0.3.12.post1**：有 `mooncake_master`、`mooncake_http_metadata_server`。
- `sgl-deep-ep 0.1.2`、`nixl_ep`：與本題無關。
- 登入節點有 `mlx5_bond_0`、`mlx5_bond_1`（RoCE bond）。**計算節點有沒有、有沒有 nvidia-peermem，【未驗】**。

### 1.4 傳輸後端選擇與阻礙

| 後端 | 同節點跨卡的路徑 | 阻礙 | 用法 |
|---|---|---|---|
| **nixl（UCX）** | UCX `cuda_ipc`（NVLink／NVSwitch）【推論】 | `cuda_ipc` 要求匯入端看得到匯出端的 GPU。若 P、D 各設不同的 `CUDA_VISIBLE_DEVICES`，可能退回 `cuda_copy`（經主機記憶體）或走 RoCE【推論】。<br>⇒ **所有 process 設 `CUDA_VISIBLE_DEVICES=<4 張全部>`，D 用 `--base-gpu-id 2`**（SGLang 測試的做法）。<br>UCX 選哪條路沒有寫進 log（舊 log 只有 `Backend UCX was instantiated`）⇒ smoke 要開 `UCX_PROTO_INFO=y`。 | **主用** |
| mooncake | 預設 `MOONCAKE_PROTOCOL=rdma`：KV 經 NIC loopback（PCIe），不走 NVLink | 要 RDMA 裝置＋GPUDirect（nvidia-peermem）【未驗】。<br>NVLink 路線要 `SGLANG_MOONCAKE_CUSTOM_MEM_POOL`＋Mooncake 的 intranode NVLink，只收 `cudaMalloc` 記憶體（`docs/public-pd-implementations.md` #7）。 | 只當敏感度臂，不進主表 |
| mooncake_tcp | GPU→DRAM→GPU | 約 1.3 GB/s（文件），會把 D 的 TTFT 拖慢 | 不用 |

- 環境要點：
  - `SGLANG_DISAGGREGATION_NIXL_BACKEND=UCX`（預設，`environ.py:661`）。
  - smoke 先用預設 `UCX_TLS`，同時開 `UCX_PROTO_INFO=y UCX_LOG_LEVEL=info`。
  - 若 log 顯示 device→device 不是 `cuda_ipc`，改 `UCX_TLS=cuda_ipc,cuda_copy,sm,self,tcp` 重 smoke。這是 TRT-LLM 在 Hopper 上排掉 `ib` 的同型做法。
  - 這條規則**投遞前寫定**，smoke 只能選這兩種之一。

### 1.5 確切啟動指令（arm D；`$M`＝模型路徑，`$PORT` 由 jsrv 的 port 鎖機制給，五個連號）

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3          # 四張全部（cuda_ipc 要看得到對方）
COMMON="--model-path $M --tp-size 2 --host 127.0.0.1 --context-length $CTXLEN --disable-radix-cache \
        --enforce-disable-flashinfer-allreduce-fusion --disaggregation-transfer-backend nixl"
# prefill：GPU 0-1
UCX_PROTO_INFO=y python -m sglang.launch_server $COMMON --base-gpu-id 0 --port $((PORT+1)) \
    --mem-fraction-static 0.80 --disaggregation-mode prefill --disaggregation-bootstrap-port $((PORT+3)) \
    --chunked-prefill-size 16384 --max-running-requests 256 > $OUT/$arm.prefill.log 2>&1 &
# 等 prefill /health 之後才起 decode（jsrv30 起的順序）
UCX_PROTO_INFO=y python -m sglang.launch_server $COMMON --base-gpu-id 2 --port $((PORT+2)) \
    --mem-fraction-static 0.80 --disaggregation-mode decode \
    --max-running-requests 512 --cuda-graph-max-bs 512 > $OUT/$arm.decode.log 2>&1 &
# router：所有臂共用同一組旗標（§2.2）
python -m sglang_router.launch_router --pd-disaggregation \
    --prefill http://127.0.0.1:$((PORT+1)) $((PORT+3)) --decode http://127.0.0.1:$((PORT+2)) \
    --host 127.0.0.1 --port $PORT --prometheus-port $((PORT+4)) $ROUTER_FLAGS > $OUT/$arm.router.log 2>&1 &
```

- 與既有 `npd` 分支的差別（要寫進 `jsrv53`）：
  - `npd` 讓 P、D 共用同一個 `CUDA_VISIBLE_DEVICES`、同一個 `--tp-size`，記憶體 0.28／0.88 是**同卡**用的。
  - 跨卡改成 0.80／0.80，並加 `--base-gpu-id`。
- **D 的 `--max-running-requests 512`**：D 一個 decode instance 承擔全部 decode 流量；M／S 是兩個 instance 各 256。
  - 讓 D 的批次上限等於 M／S 的總和，才不會因為上限把 D 卡死。這要事前寫定。
  - `--cuda-graph-max-bs 512` 跟著上限走。
- **KV 容量（照實記錄，不修正）**【推論，算式】：
  - 每 token 的 KV 約 98 KB（48 層×4 KV head×128×2×bf16），TP2 時每卡 49 KB。
  - 每卡可用約 0.80×141−14.6 ≈ 98 GB，也就是每個 TP2 instance 約 200 萬 token。
  - D 只有一個 decode pool（約 200 萬 token），M／S 有兩個（共約 400 萬）。
  - (c) 一個 request 約 8.4k token：D 最多約 240 個同時在跑，M／S 約 470。這是分離本身的代價（P 卡的記憶體不能放 decode KV），屬於要量的東西。
- **hook**：D 也用和 M 相同的 `HOOK`，讓 DeepGEMM SM 表、MoE config 等效能設定一致。
  - hook 對沒開 `--enable-pdmux` 的 server 是惰性的（P2 設計 §5「pyhook46 對 mixed 臂是惰性的」）。
  - 但它沒在 disagg 的 event loop 下跑過【未驗】⇒ smoke 要檢查。
  - smoke 不過就退回「D 不帶 hook、M 也不帶 hook」的對稱版本，**不能只有一邊帶**。

## 2. Q2：pyhook／jsrv harness 接不接得上「router 後面兩個 TP2 instance」？

### 2.1 能接；client 端不用改，server 端與計分器要改
- **client 端不用改**【已證】：`bench()` 只打 `127.0.0.1:$PORT`。router 放在 `$PORT`、instance 放 `PORT+1/+2`，bench 就打到 router。
  - 計分（v1／k=3）只讀 client 的 `$arm.r*.json` 與 solo json，所以 router 在前面不影響計分。
- **server 端**要新增一種臂型（暫名 `x2<base>`）：
  - 起兩個 `<base>` instance：instance 0 用 `CUDA_VISIBLE_DEVICES=0,1`、instance 1 用 `2,3`，port 分別是 `PORT+1`、`PORT+2`。
  - CPU 各一半（照 `mg_p2g5` 的 slot 切法：各 10 顆，再留 client／router 的）。
  - router：`--worker-urls http://127.0.0.1:$((PORT+1)) http://127.0.0.1:$((PORT+2)) $ROUTER_FLAGS`。
  - M、S 用分開的 `CUDA_VISIBLE_DEVICES`，因為兩個 instance 之間沒有 KV 傳輸，這正是 P2 量過的條件；D 用 `--base-gpu-id`，因為 cuda_ipc 需要。這個不對稱記錄下來，判斷無害。
- **每個 instance 一套檔名**（現在全部以 `$arm` 為前綴，兩個 instance 會互蓋）：
  - `VP_TP2_LOG=$OUT/$arm.i<k>`：`.r<rank>.steps.csv`、`.agree.jsonl`、rank check。
  - `$arm.i<k>.server.log`；router 寫 `$arm.router.log`。
  - `VP_PD_ADAPT_LOG`、`VP_PFLOG` 也照此加 `.i<k>`。
- **健康檢查**：`/health` 要對兩個 instance 與 router 各打一次；任一 instance 死掉或出現 `Errno 98`，整臂作廢（沿用 jsrv41 的規則）。
- **單例的程序檢查**：
  - `spywin` 用 `pgrep ... | head -1`，只抓得到一個 scheduler。這次不開 py-spy，但規格裡註明。
  - `hang_diag.sh` 會 dump 全部 GPU（`nvidia-smi --query-gpu=index,...`），可以沿用。
  - `pyhook47` 的 TP 大小取自 group 的 `world_size`（`tp2_route.py:243`）。兩個 instance 是兩組獨立的 TP2，沒有跨 instance 的全域單例【已證：grep 沒有寫死的 `/tmp` 路徑；`sim_rung.py` 的 `world_size=2` 是離線模擬】。

### 2.2 router 設定：三臂完全相同、事前寫定
- 用 Rust router `sglang_router.launch_router`。`--mini-lb` 只給 PD 用，三臂不能共用，所以不用它。
- 預設值會扭曲過載點，全部寫死：
  - `policy` 預設 `cache_aware`，在 radix 關閉時沒有意義 ⇒ M／S 用 `--policy round_robin`。D 只有 1P1D，policy 無關，但旗標照樣帶。
  - `--disable-retries`：重試會遮住失敗。
  - `--disable-circuit-breaker`：過載時斷路會讓 router 拒絕請求。
  - `max_concurrent_requests` 預設 −1（不限）、`queue_size` 100 只在限流時用：照預設，但印出 `router_args`。
  - `request_timeout_secs` 1800：照預設。
- **router 開銷的錨點**：M 在 rate 2r 的 goodput 應約等於 988825 單一 TP2 mixed 在 rate r 的兩倍。
  - 偏差 > 5% 就查 router（負載不均、排隊）再解讀。
  - 這不算有效條件，因為跨 job、跨節點，只當合理性檢查。

### 2.3 計分器要改的地方（新檔 `src/pd/mg_cmp4.py`，不改 `mg_gate4/5`）
- `mg_gate2/4/5` 假設**一個 `$arm.server.log`**：
  - `Traceback`（只看 `SIGTERM received` 之前）、HANG、RANK MISMATCH、S1 共識、D 探針、cluster-1 env 行，都從這個檔讀。
  - router 在前面時，`$arm.server.log` 會是 router log（`npd` 分支就是這樣）。
- 新計分器每臂做下面幾件事：
  - S 的每個 instance 各跑一次既有檢查（gate2 log、S1、rank check、§51 的 dcap／`NCCL_MAX_CTAS`／P 無 ca 後端）。
  - router log：0 個 5xx、0 次 retry。
  - **負載平衡**：每個 rate 點，兩個 instance 收到的 request 數差 ≤5%。來源是 server log 的 request 計數或 router 的 prometheus。
  - D：
    - decode log 有 `NIXL KVManager initialized with backend: UCX`；
    - UCX protocol 行顯示 device→device 用 `cuda_ipc`；
    - 0 個 KV transfer 錯誤（`KVTransferError`／`Failed` 類）；
    - prefill／decode 的 bootstrap 都成功。
  - 完成數＝送出數。
- SLO 照舊：以**本 job 的 M 經 router 的 solo** 為參考（v1：7.5×TTFT_solo(L)、7.5×T_iter；deadline k=3）。
  - solo 在 router 後面是 conc 1，只會落到一個 instance，可以接受。

### 2.4 為什麼 TP4 不在範圍
- 單一 TP4 的 S 要改這些：
  - `tp2_route` 的共識：gloo all-reduce 可以直接到 4 rank【推論】；
  - `_dcap` 的 CA grid 上限是依「2 卡 NVLink 時 NCCL 24 個 coll channel」推出來的，4 卡的 channel 數要重新量；
  - §24–§39 的死結分析是兩卡、兩組 collective 順序顛倒；4 rank 有更多種順序組合，要重做壓力測試。
- 估計：照 TP2 的四關重來一次，約 2 個工作天、約 250 SU（P2 的實際花費）。
- 而且 M、D 沒有對應的 TP4 版本：D 要 8 卡才能 TP4＋TP4。⇒ 不做。

## 3. Q3：哪些負載會暴露固定 P:D 切分的浪費、看哪些指標

### 3.1 負載
定義在 `jsrv52` 的 `case "${WL}"`【已證】：

| 負載 | in／out | 對固定 1:1 切分的預期 | 本研究 |
|---|---|---|---|
| (a) | 2048／256 | 中性偏 prefill。M／S 在 TP2 都有數據（988825） | **主表** |
| (b) | 512／512 | 偏 decode：D 的 P 卡閒置 | S 在 TP2 **沒有數據**，§51 的修法只在 (a)(c) 驗過 ⇒ 列第二階段，先要有 S 的 TP2 (b) 不卡證據 |
| (c) | 8192／256 | 極端偏 prefill：D 的 P 卡飽和、D 卡閒 | **主表** |
| (d)（`m`） | 80% 512＋20% 8192，out 256 | 平穩的長短混合，不換相 | 選做 |
| **換相負載**（新） | 見下 | **最直接**：固定切分一定有一邊在某一相閒著 | **主表（新做）** |

- **換相負載目前不存在**【已證】：
  - G3 泛化測試（`jobs/bwa_m2r_gen.job.sh`、`src/pd/gen_seg.py`）只換 **rate**，形狀不變；
  - (d) 是**平穩**的長短混合。
- **新負載規格（草案）**：
  - 一個 server 生命週期內，交替 6 段：C 相（c 池 prompt，out 128）與 B 相（b 池 prompt，out 1024），每段約 120 秒。
  - server 用 `CTXLEN=9216` 啟動，兩相共用。
  - 實作：預先合併成一份 ShareGPT 格式檔，依段落順序排列，每筆的 `gpt` 回合長度＝該相的輸出長度，**不帶** `--sharegpt-output-len`。
  - 到達用 Poisson 分段常數 rate：在 `src/clienthook` 加 `VP_RATE_SCHEDULE`（依 request 序號換 rate），單一 client 一次送完，避免段間 drain 把換相抹平。
  - **每相 rate＝0.7×M 在該形狀的 4 卡 v1@90**：
    - C 相用主 job 的 (c) 結果；
    - B 相（out 1024 沒有既有數據）在換相 job 開頭先跑一段 M-only 的短 ladder 校準。
    - 0.7 這個係數投遞前寫定。
- **prompt 池**【已證】：
  - `x3_pool_{a,b,c,m}_k{0..11}.json` 每片 1,000 條；`x3_pool_{a,b,c}.json` 是 8,000 條不重複；
  - `src/pd/x3_pool_extend.py` 可以決定性地擴到更多片。
  - 4 卡時 rate 加倍：若每點仍用 1,000 條，每點時間減半，(a) r64 只剩約 16 秒，不夠穩態。
  - ⇒ **每點 2,000 條（a）／1,200 條（c）**，比照 P2 的每點時長：
    - 擴池：用 `x3_textlen.py` seed 7、n＝24,000 再切片，0 SU，登入節點 CPU；
    - 或每點用兩片。
  - radix cache 全關，所以就算重用 prompt 也不影響數字。不重疊只是沿用慣例。

### 3.2 指標
- **主指標**：每卡 goodput（rate ÷ 4，req/s／GPU）。
  - v1 @90／@99；deadline k=3 @90／@99。
  - SLO 依 §2.3。
  - 三臂都是 4 卡，所以每卡與總量的比較結論相同；仍以每卡報告，方便和 2 卡的 P2 數字對照。
- **換相負載**：在登記的 rate 下報達標率（v1、k=3）。
  - 分全段／每相／每相後半（看過渡期），用 `gen_seg.py` 的依長度 SLO 算法。
- **機制證據（D 臂必報，S／M 對照）**：
  - 每張卡的 `utilization.gpu`、`power.draw`、SM 時脈，200 ms 取樣。
  - 現在的 `gpu.csv` **沒有 `index` 與 `utilization.gpu`**（`jsrv52:145`），分不出 P 卡與 D 卡 ⇒ `jsrv53` 的查詢要加 `index,utilization.gpu`。
  - 依相、依卡組（0–1 對 2–3）報平均與 p90。
  - 每個 good token 的焦耳數（窗內 ΣP·dt ÷ good output tokens）。
- **尾巴**：P99 ITL、median TPOT、TTFT p50／p90。D 的強項是隔離，這些要並列，不能只看 goodput。
- 雜訊帶：同節點散布 1–2%（SCENARIOS 的 tie 規則 <2%）。

## 4. Q4：預先登記草稿

### 4.1 臂（每臂各自重啟 server）
- **M**：`x2mixed4096_p256`
- **S**：`x2<§51 通過的出貨組態>`
  - 依 §51 結果決定；預期是 `pdpriogo_p256_v3_kE_kL_kI_kV4096_kO_kX4_kC_pn_dcap_cg1`。
  - 若 §51 的 BWA＋fix 通過，再加 **S-BWA** 一臂。
  - **不在本文件寫死**，以投遞當下的 §51 裁定為準。
- **D**：`xpd`（§1.5）。
- **M′**：M 再跑一次，只跑 (a)，放在 job 最後，用來看時間趨勢。
  - 同節點依序跑，事後按順序分群容易把時間趨勢讀成臂差，所以要有這個回測。
- 共同設定：
  - `HOOK` 用投遞當下 §51 的版本，`MOECFG` tuned，`VP_DG_SMS_TABLE=1`；
  - 每 instance `MAXRUN=256`（D 的 decode 512）；
  - FlashInfer AR fusion 全關（P2 量過開關差在雜訊內）；
  - `NSOLO=64`，`TEXTPOOL=1`。

### 4.2 rate 與 n
- (a)：16 24 32 40 48 56 64 req/s × 2,000 條（P2 是 8..32 × 1,000）。
- (c)：4 6 8 10 12 14 16 req/s × 1,200 條（P2 是 2..8 × 600）。
- 換相：每相 rate 依 §3.1 的規則，6 段 × 約 120 秒。
- **n=1／臂／負載**，同 job 同節點，這是既有做法。
  - 只有當 S 與 D（或 S 與 M）的差距落在 2% 以內、而且結果判不出方向時，才補一個 ABBA 重複。
  - 不預先加 n。

### 4.3 job 編排
一次只跑一個 serving job；4 卡、`--cpus-per-task=20`；排除既有的壞節點清單。

| job | 內容 | 預估時間（`--time`） | SU（實際 billing 20，≈100 SU/h） | SU（以 60 SU/GPU-h 估，240 SU/h） |
|---|---|---|---|---|
| J0 smoke | D：起機＋`UCX_PROTO_INFO`＋(a) r32×1,000＋solo 64 文字對照 M<br>M、S：x2＋router 在 (a) r32×1,000，看負載平衡與每 instance 檔案 | 約 40 分（0:55） | 約 67（最壞 92） | 約 160（最壞 220） |
| J1 主表 | M、S、D 各跑 (a)＋(c)，M′ 只跑 (a) | 約 2 小時 30 分（3:15） | 約 250（最壞 325） | 約 600（最壞 780） |
| J2 換相 | M-only 的 B 相校準 ladder，然後 M、S、D 各跑換相 trace | 約 1 小時 20 分（1:50） | 約 133（最壞 183） | 約 320（最壞 440） |
| （選做）J3 | (d)、(b)（先確認 S 在 (b) 不卡）、§6 的其他架構臂 | 約 1.5～2 小時 | 約 150～200 | 約 360～480 |

- 核心三個 job 約 **450 SU**（實際 billing）。用 60 SU/GPU-h 的估法約 1,080 SU。
- 實際帳單是 billing 20：978755 跑 1 小時 21 分 ⇒ 136 SU；988825 跑 1 小時 20 分 ⇒ 133 SU。這和 billing 隨 CPU 數計的經驗一致。
- 單日 3,000 SU 的預算放得下，但 J1 要和當天其他 job 一起算。
- 時間估算依據：
  - TP2 server 起機約 3–4 分；D 要先等 P 好再起 D，約 7 分。
  - (a) 每臂：Σ2000/r ≈ 7 分，加暖機、solo、過載 drain，約 16 分。
  - (c) 每臂：Σ1200/r ≈ 17 分，加上述，約 25 分。

### 4.4 有效條件（每臂；任一不成立該臂作廢、照實記）
1. 完成數＝送出數；router 0 個 5xx、0 次 retry；server 在 SIGTERM 前 0 行 `Traceback`。
2. S：每個 instance 0 HANG、0 RANK MISMATCH、S1 共識、§51 的三條生效行都在。
3. M／S：每個 rate 點兩個 instance 的 request 數差 ≤5%。
4. D：
   - UCX 後端已初始化，device→device 用 `cuda_ipc`（J0 判定，J1／J2 沿用同組環境）；
   - 0 個 KV 傳輸錯誤；
   - hook 在 disagg 下沒有改變行為：P、D log 沒有 `vp_pdmux`／`vp_tp2` 的 router 安裝行。
5. 每張卡開跑前 `clocks_event_reasons` 不含 0x8／0x80（HW power brake），四張都要過。
6. J0 額外：D 的 solo 64 條文字和 M 比對，**只報不判**。跨卡、不同 chunk 大小，數值順序可能不同；若差異很大要先查清楚再跑 J1。

### 4.5 事前判讀（什麼結果支持、什麼結果反駁）
- **主比較 S 對 D**（問題：「固定切分浪費資源」）：
  - **支持**「同卡 PD 比跨卡分離少浪費」：兩個條件都成立。
    - S 在 k=3@90 的每卡 goodput 高於 D，差距 >2%，而且在 (a)、(c)、換相三者中至少兩者成立；
    - D 的遙測顯示有一邊閒置：在 D 輸的那個負載（或那一相），非瓶頸的那對卡平均 `utilization.gpu` <60%，瓶頸那對 >85%。
  - **反駁**：D 在 (a)、(c) 與換相的 k=3@90 都 ≥ S（落在 2% 以內或更高）。
  - 其餘情況記「部分」，逐負載寫。
  - v1 與 k=3 分開報。D 的隔離預期會讓它在 deadline／ITL 類指標佔便宜、在 v1 吃虧，**兩者方向不同時不合併成一句結論**。
- **次比較 S 對 M**（問題：「PD 比 colocate 多帶來什麼」）：
  - 988825 已經顯示 (a) v1 是 M 勝 S −13%。
  - 若 M ≥ S 且 M ≥ D 在所有負載都成立，要寫成「**colocate 比兩種 PD 都少浪費**」。這支持的是不分離，不是同卡 PD，**不能拿來當同卡 PD 的賣點**。
- **事前預期（方向，非門檻）**【推論】：
  - (c) 與換相：D 的 P 卡瓶頸、D 卡閒 ⇒ S、M 都勝 D；
  - (a) v1：M > S，S 對 D 未知；
  - (a) k=3：S ≥ M（988825 是 +4.9%）；D 的 ITL 最好，但 TTFT 受 P 卡容量限制。
  - 換相負載是對「固定切分浪費」最乾淨的檢驗。
- 不預設勝負門檻以外的停損：任何臂 HANG ⇒ 停下回報（附 stack 與 kernel grid），不送下一個 job。

## 5. 投遞前的 0 SU 工作清單（照順序）
1. 寫 `jobs/jsrv53.job.sh`：從 jsrv52 複製；不改 jsrv52，因為另一個 agent 在用。
   - 加 `x2<base>` 與 `xpd` 兩種臂型；
   - `ROUTER_FLAGS`；
   - 每 instance 檔名；
   - `gpu.csv` 加 `index,utilization.gpu`，200 ms 取樣；
   - `VP_RATE_SCHEDULE` 的 client 接線。
2. `src/clienthook`：加分段常數 rate。`src/pd/mk_phase_trace.py`：合併 C／B 相的 trace。
3. 擴 prompt 池（a、c 每片 2,000／1,200 條；b、c 給換相用的片段）。
4. `src/pd/mg_cmp4.py`：§2.3 的計分與 §4.4 的有效條件；先用 988825 的資料做離線回歸，單 instance 的部分要和 `mg_gate4.txt` 一致。
5. dry-run：用 `bash -n` 檢查，並印出每臂實際的指令列與 env，人工對照 §1.5／§2.1。
6. 在本文件補上正式登記（S 的確切臂名、J2 的 rate 規則數字、`--time`），再投 J0。

## 6. Q5：其他架構（多卡、同卡／半分離）短名單

依「有公開碼 × 能在我們的 SGLang 0.5.19／H200 上跑 TP2 × 移植成本」排序。單卡的盤點見 `docs/public-pd-implementations.md`，Bullet／semi-PD 讀碼見 `pd/PORT_SPEC.md`。

| 排名 | 系統 | 公開碼 | TP2 支援 | 在我們環境的阻礙 | 移植成本（誠實估） |
|---|---|---|---|---|---|
| 1 | **SGLang pdmux（＝MuxWise 公開版；green ctx＋依 decode bs 查表切 SM）** | 在 0.5.19 裡（`srt/multiplex/`） | **設計上有**【已證】：複製一份 TP group（`pdmux_prefill_tp`），merge 點有 `tp_cpu_group` 共識（`multiplexing_mixin.py:216-218`） | 原樣會 AttributeError，要靠 `VP_PDMUX_FIX`（pyhook7）；**這個修補在 TP2 沒跑過**【未驗】。要 `--chunked-prefill-size -1 --disable-overlap-schedule`。harness 已有 `muxwise` 臂（`jsrv52:265`） | **小**：預期 0 行新碼。TP2 smoke 約 15 分、2 卡 ≈10 SU；進 J3 每臂（x2）約 45 分 ≈75 SU。修補在 TP2 若壞掉，加約半天 |
| 2 | 「semi-PD 型」近似：SGLang 原生 disagg 的 P、D 兩個 process 疊在同一對卡上＋MPS 百分比（＝`npdmps` 臂的 TP2 版） | 我們的 harness | 原生 disagg 支援 TP【已證，§1】；MPS daemon 管兩張卡【推論】 | 每卡兩份權重（TP2 時 15 GB×2，放得下）；MPS 的 client 裝置編號是相對的（jsrv32 的教訓）；MPS 下 DeepGEMM SM 表要關 | **小～中**：harness 約半天、smoke 約 10–20 SU。**它不是 semi-PD 本身**：沒有共享權重，也沒有執行期調比例 |
| 3 | semi-PD（原版） | 有（infinigence/Semi-PD） | 有 TP 路徑：`semi_pd_prefill_scheduler.py:140` 處理 `attn_tp_size>1` 的廣播【已證】 | SGLang 0.4.4.post1，**沒有 Qwen3 模型檔**；依賴太舊；腳本用 sudo | **大**：要移植 qwen3_moe＋FP8 MoE kernel＋另建環境，數個工作天 |
| 4 | Bullet | 有（zejia-lin/Bullet） | engine id 依 `tp_rank`（`bullet/constants.py:28`），論文跑 Qwen3-235B-FP8，代表設計上支援 TP【已證碼＋文】 | H200 在 import 就 KeyError（TPC 表）；內附 libsmctrl 在 driver 13000 會 abort；≥128 SM 的 mask bug；動態模式的 predictor .so 不在 repo | **大** |
| — | DuetServe、Nexus | **沒有公開碼** | — | — | 不可行 |

- **建議（最多一個）：第 1 名，SGLang pdmux／MuxWise 公開版的 TP2**，排在 J3、列選做。
  - 理由：它是唯一「有公開碼、設計上支援 TP、而且已經在我們 harness 裡」的不同排程策略（固定 SM 分區表，對照我們的 stream 優先權）。
  - 不必新寫系統，成本 <100 SU。
  - **預期資訊量偏低**：TP1 時它在 (a) v1 比 mixed 低 −33.5%（857572），Sarathi 類也多半輸。
  - 2 卡的 P2 也顯示固定 40/92 green ctx 在 TP2 輸 PRIO（§44）。
  - 所以它主要用來回答「公開的多卡同卡系統在同條件下表現如何」，不太可能改變 S 對 D 的結論。
- 第 2 名不建議：它在架構上是「同卡上的分離」，和 S 的差別主要是「兩份權重＋MPS」，SCENARIOS「E」單卡已經量過同型。

## 7. 效度威脅（照實列）
- **TP2 前提是人為的**（§0）：D 只有 1:1 一種切法。結論不能推到「分離在最佳比例下」。
  - 若要回答那個問題，需要 TP1 的 xPyD 掃描，但那違反前提。只能另案。
- **同節點依序跑**：用 M′ 回測時間趨勢；n=1；差距 <2% 記 tie。
- **D 的 hook 惰性未驗**：J0 檢查；不過就兩邊都不帶 hook。
- **D 的 decode 上限 512 與 KV pool 只有一份**：這是分離的固有代價，照實報，不補償。
- **router 開銷**：三臂都有 router，所以對稱。另用 M 的 2r 對 988825 的 r 做合理性檢查。
- **(b) 與 S 的死結修法**：修法只在 (a)(c) 驗過，(b) 放到 J3，前面要先有 S 在 (b) 不卡的證據。
- **計算節點的 RDMA／peermem 狀態未驗**：只影響 mooncake 敏感度臂；主用的 nixl 走 cuda_ipc。

## 8. 0 SU 實作與 dry-run 結果（2026-12-08，協調者核准 §4 草案後；**未投遞**）

協調者裁定：照草案做（M、S、D、M′；J0→J1→J2；判讀規則照寫，含「colocate 勝」的結果）；**MuxWise 臂先不做**；S 的臂名等 §51（job 990023）結果，投 J0 前由協調者通知。

### 8.1 新檔（都是新檔；`jsrv52`、`pyhook47`、`MULTIGPU_P2_DESIGN.md`、`src/clienthook` 都沒動）

| 檔 | 內容 |
|---|---|
| `jobs/jsrv53.job.sh` | jsrv52 的複本，加上下列功能（開頭註解有完整說明）。 |
| `jobs/cmp4_env.sh`＋`jobs/cmp4_j{0,1,2}.job.sh` | 共用設定與三個 job。`S_ARM` 必填（§51 決定，不含 `x2` 前綴）。 |
| `src/clienthook53/sitecustomize.py` | client 端 hook，只在設了 env 時生效。另開新目錄，不改舊的 `clienthook`。 |
| `src/pd/x3_pool2.py` | 建 `x3_pool2_a_k0..8`（每片 2,000）與 `x3_pool2_c_k0..8`（每片 1,200）。 |
| `src/pd/mk_phase_trace.py`＋`src/pd/ph_rate.py` | 換相 trace 的產生器，以及「0.7×v1@90」的 rate 規則。 |
| `src/pd/mg_cmp4.py` | 計分與有效條件（§2.3、§4.4）。 |

`jsrv53` 相對 jsrv52 加的東西：
- 臂型 `x2<base>`：兩個 instance 加 router。
- 臂型 `xpd*`：跨卡分離。
- 每個 instance 各自的檔案前綴（`.i<k>`、`.P`、`.D`）。
- `ROUTER_FLAGS`、`NOHOOK`。
- `WL=b1k`（512／1024）與 `WL=ph`（換相 trace）。
- `POOLPFX`。
- `gpu.csv` 加 `index,utilization.gpu`，200 ms 取樣。
- `phases.tsv`：每個 bench 的起訖時間，epoch 與節點本地時間都記。
- `DRYRUN=1`：不碰 GPU，印出每臂實際的 env、server／router／bench 指令，並檢查引用的檔案存在、資料集筆數足夠（`DRY MISSING`）。

### 8.2 和 §1–§5 草案的差異（照實記）
- **J2 的 B 相校準**：M-only，`b1k` 8..64 × 1,000，用既有的 `x3_pool_b` 片。
  - C 相 rate 由 J1 的 M (c) 結果算（`J1_DIR`）。
  - 任一 rate 落在網格外 ⇒ 停，不外插（`ph_rate.py` 回傳 exit 2）。
- **換相 trace**：每相的 request 數＝round(120 s × rate)。
  - C 相用 `x3_pool_c`（8192，8,000 條），out 128；B 相用 `x3_pool2_b_k0..8`（512，18,000 條，`x3_pool2.py b=2000x9` 另建），out 1024；C 開頭，共 6 段。
  - **不重複用 prompt**：池用完就中止（原本是取模循環，B 在 0.7×64＝44.8 時要 16,160 條、舊 `x3_pool_b` 只有 8,000 條，會靜默重複 2 次）。登記的 rate 範圍內最多用 C 4,064、B 16,160 條，所以只有超出範圍才會中止，而超出範圍在 `ph_rate.py` 那步就已經停了。
  - 輸出長度由 completion 文字決定，「 ok」×n 重新編碼剛好 n 個 token，已驗證。
  - 每筆都檢查 prompt＋out ≤ 9216，否則 bench_serving 會丟掉那筆，排程就會錯位。
  - 每段的遙測用名目窗（trace 起點＋累計 count／rate），不是實際的到達時間。
- **M′ 的臂名**是 `x2mixed4096_p256_s2`，在 J1 的最後單獨跑一趟 (a)，結果目錄 `cmp4a_<job>_mp`。
- **負載平衡**：每個 rate 點，用該窗內 TP0 `Prefill batch` 行的 `#new-seq` 加總。chunked 請求可能被重複計數，但兩個 instance 的組態相同，所以比例仍然可比。
- **router log 的 5xx 樣式**是猜的（Rust router 的 log 格式沒實看過），J0 要確認 regex 抓得到東西，或確認真的沒有錯誤。

### 8.3 驗證（0 SU）【已證】
- **prompt 池**（nano4 登入節點，33 秒）：
  - passage 集合與 12k 那次相同（943 段、640,267 token）；
  - 抽查的舊索引重新生成後逐字相同（a 10／10；c 8／8，另 2 個抽查點超出 c 的 10,800 範圍；c 沒有新 prompt，另做全量比對：`x3_pool2_c` 10,800 條和原 `x3_pool_c_k*` 逐條相同；b 10／10，新增 6,000 條，長度 511）；
  - a 新增 6,000 條，重新編碼長度 2044–2047。
- **`mg_cmp4.py` 離線回歸**：用 988825 的資料組成 x2 形式（同一份資料放兩個 instance）。
  - v1 與 k=3 goodput 和 `mg_gate4.txt` 逐值相同：M 24.83／24.08、12.41／9.21；S 21.51／15.33、13.02／12.09。
  - 每個 instance 的 mg_gate2 0 failed，S1 PASS。
  - 平衡與遙測的程式路徑在合成窗上跑得通；換相的分段計分在合成 meta 上跑得通。
- **clienthook53**（登入節點，真的 sharegpt loader＋tokenizer）：
  - `VP_NO_SHUFFLE` 下順序與檔案一致，C／B 交替，輸出 128／1024；
  - 分段 rate 的平均間隔與 1/rate 相差 ≤6.2%（Poisson 抽樣誤差）。
- **dry-run（J0／J1／J2 都跑過，讀的是 nano4 上 stage 好的檔，不是本機模板）**：0 個 `DRY MISSING`。
  - J1：每點的 pool 片、筆數、rate 都對（(a) k2..k8 × 2,000；(c) k2..k8 × 1,200）。
  - J2：校準 `b1k` 用 out 1024、k0..k9；換相 trace 8,640 筆（dry 用的 rate 是 C 8、B 16），context 9216。
  - xpd：P、D 都看得到 4 張卡，`--base-gpu-id 0／2`，D 的上限 512、`--cuda-graph-max-bs 512`，P 的 chunk 16384，UCX_PROTO_INFO 有開。
- **與 §51 job（990023）印出的組態逐項比對**：
  - S instance 0 的 env＋server args 在去掉路徑、port、`CUDA_VISIBLE_DEVICES` 之後，94 個 token 完全相同；
  - M 的 25 個 token 完全相同。
  - ⇒ 兩個臂和 §51 量的組態只差路徑與卡號。

- **scorer 在 nano4 上用 stage 的檔、sglang venv 的 python 跑過**（DRYRUN 不會跑到 scorer，所以另外測）：
  - 988825 fixture 的 `mg_cmp4.py`（smoke 與 ph 兩種）輸出和本機逐字相同；`ph_rate.py` 兩邊都是 17.381；
  - `mg_gate2.py`／`mg_snap.py`／`score_multi.py` 的 md5 本機＝nano4。
- **J2 在登記範圍的上限 dry-run**（C 11.2、B 44.8）：trace 20,160 筆，0 個 `DRY MISSING`。超出上限（B 50）時 trace build 報 `B pool exhausted` 並 FATAL，不會靜默跑下去。
- **伺服器與 router 的旗標**：DRY 印出的每個 `--flag` 都出現在 `launch_server --help`／`launch_router --help` 裡。
- **M′ 與 M**：去掉路徑後 env＋args 完全相同，seed 也相同（刻意的：M′ 是同一組請求的時間趨勢對照）。
- **兩個 pyhook47 instance 同節點**：
  - `bwa_tp2.py` 綁固定的 `$TMPDIR/vptt.sock`，兩個 instance 會互搶。只有 `VP_BWA=1`（BWA 臂）才會用到，現在的 S 候選不是 BWA 臂。
  - 為了防協調者選 BWA 臂，jsrv53 在 x2 臂的 env 含 `VP_BWA=1` 時，給每個 instance 各自一個私有 `TMPDIR`。用 `_kb` 臂 dry-run 驗過；pyhook47 本身沒改。
  - pyhook47 其他地方沒有固定的 `/dev/shm`、`/tmp` 名稱。

### 8.4 投遞前還要做的事
- 等協調者通知 §51 結果與 S 的臂名。
- 投遞走 opsec-submit，和 990023 同一條路（job 名稱、路徑都去語意化）。例：`S_ARM=<名稱> OPSEC_BASE=/work/$USER/w opsec-submit.sh /work/$USER/vp/cmp4_j0.job.sh "<用途>"`。
  - opsec-submit 會把腳本複製到 `w/r/<tag>/s`，所以 job 讀的 `cmp4_env.sh` 是 `/work/$USER/vp/cmp4_env.sh`（有 fallback）。
  - sbatch 預設 `--export=ALL`，所以 `S_ARM`／`J1_DIR`／`XPD_UCX_TLS` 會帶進 job。
- J0 之後：
  - 依 UCX protocol 行決定要不要設 `XPD_UCX_TLS`（規則見 §1.4）；
  - 確認 router 5xx 的 regex；
  - 確認 hook 在 disagg 下是惰性的；不惰性就 M 與 D 都改 `NOHOOK=1`。
- J1 之後：`J1_DIR=$VP_DIR/cmp4c_<J1> sbatch cmp4_j2.job.sh`。

### 8.5 J0 之前沒辦法在 0 SU 驗的（J0 要逐項確認）
- D 臂的有效條件 regex 都還沒碰過真的 log：NIXL／UCX 初始化、cuda_ipc protocol 行、KV transfer 錯誤、router 5xx。
- 兩個 TP2 instance 同節點、同時起來（記憶體、port、NCCL）。目前只用 dry-run 檢查過檔名與 port。
- **client 端 CPU**：router 與 bench_serving 共用 2 顆 client CPU，最高 64 req/s（J2 的 trace 一次送 20k 筆）。jsrv53 每秒取樣這 2 顆的 `/proc/stat`（`clicpu.txt`），mg_cmp4 依每個 bench 窗報最忙那顆的平均與尖峰，**尖峰 ≥95% 算 FAIL**（client 會把到達過程拖慢）。只在合成資料上測過，J0 要看實際數字；尖峰超過約 80% 就把 router 移到 server CPU 的尾端，再跑 J1。


## 9. 投遞紀錄與 J0 判讀（2026-12-08）

協調者：§51（990023）通過，S＝`pdpriogo_p256_v3_kE_kL_kI_kV4096_kO_kX4_kC_kdM2b_pn_dcap_cg1`（BWA＋fix）。投遞一律走 opsec-submit；一次一個 serving job。

- **BWA S 臂的控制器 SLO**：沿用 990023 的設定——`BWA_SLO_REF`＝同一個 run 目錄裡 M 的 solo（M 先跑），env 的保底值 (a) 26.1／245、(c) 與 ph 27.2／831。每個 instance 各自一份 `.i<k>.slo.json`。
- **dry-run（投遞前）**：S instance 的 env＋args 與 990023 的 kdM2b 臂逐 token 比對，只多了 per-instance `TMPDIR`（112＋1 個 token）。

### 9.1 J0 990156（hgpn003，18 分，billing 20 ⇒ 30 SU）
- 三臂都 rc=0；Traceback／HANG／RANK MISMATCH／Errno 98 都是 0；router 沒有 retry 或 5xx。
- **BWA 兩個 instance**：socket 分開（`tmp/vp53i0.*/vptt.sock`、`tmp/vp53i1.*/vptt.sock`），各自只有 r0 綁 TTFT channel（各 1 行）。控制器的 SLO 檔在 solo 之後寫出：TTFT 259 ms，TPOT 26.4 ms。
- **S2（solo bs1 PD == mixed）**：兩個 instance 都是 64／64。D 的 solo 文字和 M 也是 64／64 相同。
- **r32 × 1000 單點**（同一份 M solo 當 SLO）：

  | 臂 | TTFT p50／p90 ms | TPOT p50 ms | P99 ITL ms | v1 att | k=3 att | GPU 對 util %／W |
  |---|--:|--:|--:|--:|--:|---|
  | M | 46.7／64.2 | 11.3 | 28.0 | 1.000 | 0.586 | 61／388、61／388 |
  | S | 78.3／123.9 | 10.1 | 16.0 | 1.000 | 1.000 | 60／399、60／398 |
  | D | 98.9／216.1 | 10.4 | 19.3 | 0.969 | 0.989 | P 38／330、D 57／350 |

  只有一個 rate 點，不算 goodput，只用來確認 harness 跑得通。
- **client CPU**：原本的 gate 量整個 bench 窗，把 bench_serving 開頭的資料集 tokenize（約 15–20 s、單核 100%）和結尾的處理都算進去，結果 FAIL。gate 改成只量到達期間（bench 窗最後 `duration` 秒、再扣掉約 3 s 的尾巴）：
  - 改完後三臂的最忙那顆都是平均 16–18%、尖峰 20–65%；
  - 到 64 req/s 估計仍在 95% 以下。
- **hook 在 disagg 下**：pyhook47 在 D 的 P／D 兩邊做的事和 M 一樣，只有 TP2 一致性探針（agree.jsonl）與計數，不改排程：
  - 探針成本：D 的 decode 46 ms／1,272 步（約 0.3%），M 是 25 ms／1,434 步；mismatch 都是 0。
  - ⇒ 判定與 M 對等，**不設 `NOHOOK`**。這樣 M 才能和 990023 驗過的 mixed 臂保持同一個組態。
- **UCX**：
  - 預設組態下，protocol 表只有 host 來源的列，走 `rc_mlx5`（經 NIC）與 `cuda_copy`。沒有任何 `cuda_ipc`，也沒有 device 來源的列。
  - ⇒ 依 §1.4 的登記規則改用 fallback 重 smoke。

### 9.2 J0d 990277（D-only，`UCX_TLS=cuda_ipc,cuda_copy,sm,self,tcp`，7 分，約 12 SU）
- protocol 表出現 `from cuda/GPU0 to cuda/dev[2]`、`GPU1 → dev[3]`，走 `zero-copy cuda_ipc/cuda`。
- r32 結果和 J0 的 D 一樣：

  | | TTFT p50／p90／p99 ms | TPOT p50 ms | v1 att | k=3 att |
  |---|--:|--:|--:|--:|
  | 預設（rc_mlx5） | 98.9／216.1／282.1 | 10.43 | 0.97 | 0.99 |
  | fallback（cuda_ipc） | 102.8／219.4／289.8 | 10.43 | 0.97 | 0.99 |

- **決定**：
  - J1／J2 的 D 臂用 fallback（`cmp4_env.sh` 預設 `XPD_UCX_TLS`）。理由是 §4.4 的有效條件要求 cuda_ipc；單點效能和預設路徑相同，所以這個決定不會讓 D 吃虧。
  - mg_cmp4 只有一個 D 角色時，因為沒有 M 當 SLO 參考會報錯。J0d 改用 J0 的 M solo，以 `score_multi.py` 手算。

### 9.3 J1：990290 作廢重投 → 990331

**990290（hgpn003，10 分後取消，約 17 SU）**：
- 這次配到的 CPU 是 0–9（NUMA 0）＋56–65（NUMA 1），四張 GPU 都在 NUMA 0。
- jsrv53 原本按前後各半切 server CPU，結果 instance 1 拿到 cpu 9＋56–63，跨了兩個 NUMA node。
- M solo 因此呈雙峰：偶數 request（instance 0）TPOT 3.52 ms、奇數 request（instance 1）4.4 ms；bs1 decode 吞吐 284 對 227 tok/s。
- 這個不對稱會讓 SLO 參考失真，而且 D 的 decode（全在後半 CPU）吃的虧比 M／S 多，所以在 M 的 r16 時取消。
- **修正**：
  - jsrv53 的配置跨兩個 NUMA node、且兩邊各 ≥4 顆時，改成按 node 切，每個 instance（或 P／D）只用一個 node 的 CPU；
  - mg_cmp4 新增有效條件：x2 臂 solo 的奇偶 request TPOT 中位數差 ≤5%。
  - 拿 990290 的資料回測，新條件判 FAIL（4.41／3.52），J0 判 PASS。

**990331（hgpn030，2 小時 25 分，billing 20 ⇒ 241 SU）**：
- 20 顆 CPU 都在 NUMA 1，沒有觸發 NUMA 切分。
- 三份 mg_cmp4（(a)、(c)、M′）都是 `CMP4 VALIDITY PASS 0 failed`。各項有效條件：
  - 完成數都對；router 0 個 5xx、0 次 retry；SIGTERM 前 0 行 Traceback／HANG／RANK MISMATCH。
  - S 的 S1 共識、§51 的三條生效行都在。
  - M／S 兩個 instance 的 request 數差：每個 rate 點都 ≤1.5%。
  - solo 奇偶 TPOT：(a) 3.52／3.52、(c) 3.68／3.68。
  - D 走 cuda_ipc（protocol 行 62／70 行）。
  - client CPU 最忙那顆在到達期間的尖峰：最高 81%（M (a) r64），平均 ≤37%。
- **時間趨勢**：M′（同 job 最後重跑 (a)）v1@90 56.90／@99 56.06、k=3@90 25.35／@99 21.52，和 M 的 57.06／56.09、25.25／21.71 差 ≤0.9%。⇒ 沒有可見的時間趨勢。

**goodput（req/s，4 卡合計；括號＝每卡）**：

| 負載 | 指標 | M | S（BWA＋fix） | D（1P1D，cuda_ipc） |
|---|---|--:|--:|--:|
| (a) | v1 @90 | **57.06**（14.27） | 55.93（13.98） | 34.31（8.58） |
| (a) | v1 @99 | **56.09**（14.02） | 41.41（10.35） | 24.18（6.04） |
| (a) | k=3 @90 | 25.25（6.31） | **32.30**（8.07） | 31.41（7.85） |
| (a) | k=3 @99 | 21.71（5.43） | **24.94**（6.24） | 24.35（6.09） |
| (c) | v1 @90 | 12.21（3.05） | **14.09**（3.52） | 7.27（1.82） |
| (c) | v1 @99 | 10.73（2.68） | **12.12**（3.03） | 5.60（1.40） |
| (c) | k=3 @90 | 7.92（1.98） | **10.35**（2.59） | 8.77（2.19） |
| (c) | k=3 @99 | 6.19（1.55） | **10.01**（2.50） | 6.08（1.52） |

**對照 §4.5 的判讀（換相還沒跑，先記 (a)、(c)）**：
- **S 對 D，k=3@90 每卡**：
  - (a) S 高 2.8%（8.07 對 7.85），剛過 2% 門檻；(c) S 高 18%（2.59 對 2.19）。
  - 但 §4.5 的第二個條件（D 輸的負載裡，非瓶頸那對卡 util <60%、瓶頸那對 >85%）**不成立**：
    - (c) 在 D 開始輸的 r8–r12，P 對 56–72%、D 對 75–80%；
    - (a) r40 時 P 對 50%、D 對 65%。
    - `utilization.gpu` 沒有一邊接近 85%。
  - ⇒ 目前只能記「部分」：S 在兩個負載的 deadline 指標都勝，但遙測證據不足以說「D 有一邊閒著」。
- **D 的 v1**：兩個負載都遠低於 S 與 M（(a) −39%、(c) −48% 對 S）。
  - 原因是 TTFT：D 只有 1 對卡做 prefill，(a) r48 起、(c) r12 起 TTFT 中位數爆到秒級。
  - TPOT 反而是三臂最低。這和 §4.5 的事前預期一致：隔離在 ITL 佔便宜、在 TTFT 吃虧。
- **S 對 M**：
  - (a) v1@90 M 勝 2.0%（@99 M 勝 35%）；(a) k=3 S 勝 28%；(c) v1 與 k=3 S 都勝（+15%、+31%）。
  - ⇒ 不是「colocate 全勝」。
- **有效條件 4 第三點（hook 沒有改變行為）**：
  - D 的 P／D log 有 `[vp_tp2 r0] bootstrap.initialize_model_parallel wrapped (router after the groups are built)`，照字面這條不成立。
  - 但同一行也出現在 M 的每個 instance（990023 驗過的 mixed 臂也一樣）。
  - D 只有一致性探針在動：mismatch 0，成本約 0.3%。
  - 判定與 M 對等、不作廢，在這裡照實記下這個偏離。

### 9.4 J2 990764：**作廢**（hgpn035，1 小時 25 分，約 142 SU）
- **rate**：C 相＝0.7×12.21＝8.547 req/s（J1 (c) 的 M）；B 相校準（b1k，8..64×1,000）給出 26.481 req/s（0.7×37.8）。
- trace 共 12,612 筆，三臂都 rc=0。
- **作廢原因**（照 §4.4 與事前定的 gate，不事後放寬）：
  1. **client CPU 尖峰 100%**：換相 trace 三臂都撞到 100%；B 校準從 r24 起每個 rate 點也都撞到。
     - router 和 bench_serving 共用 2 顆 CPU（88、89）。1024-token 輸出的 SSE 事件多：B 校準 r48 時兩顆平均 54–56%（user 約 40%、sys 15%），41 秒裡有 9–10 秒 ≥95%。
     - B 校準本身也受 client 限制：r40→r64 的輸出吞吐只從 23.3k 爬到 27.7k tok/s，TTFT 中位數卻一直停在約 46 ms（server 沒飽和）。
     - ⇒ 26.481 req/s 這個 B 相 rate 不可信，重跑要重新校準。
  2. **solo 奇偶 TPOT 3.68／3.47（差 6%，門檻 5%）**：這是代理指標被混淆，不是 instance 真的有差：
     - ph_solo 的順序是 C、B、C、B……，router round robin ⇒ 偶數（instance 0）全是 C（8192 prompt），奇數（instance 1）全是 B（512 prompt）；
     - 依類型分：偶數的輸入長度全是 8186–8191，TPOT 中位數 3.684；奇數全是 511，3.471；
     - 同一個 job、同樣的 CPU 配置下，B 校準的 solo（全是 512）奇偶是 3.463／3.474；J1 (c)（全是 8192）的 solo 是 3.677／3.679。
     - ⇒ 6% 就是 8k 與 512 context 的 decode 差，gate 本身不改。
     - 修正 solo 檔順序為 C B B C……，讓每個 instance 各拿 16 C＋16 B，gate 才真的量到 instance 差。
- **只報不判的數字**（不能用；照 pre-registration 不計入結論）：
  - 整條 trace k=3 attainment：S 0.956、M 0.781、D 0.174。
  - D 在 B 段崩：decode 那對卡 util 98%、prefill 那對 57–64%。
- **重跑前的修正**：
  - client 給 6 顆 CPU（router 4＋bench_serving 2）。從 job 配置中 CPU 最多的那個 NUMA node 取，J2 改要 24 顆 CPU，server 照樣是 18 顆。
  - client CPU 取樣新增每個 process 的 utime＋stime，mg_cmp4 依窗報 router／bench 各用幾顆核。
  - gate 照舊：client CPU 最忙那顆的尖峰 <95%。
  - 先跑 J2d（M-only，b1k r48／r64×1,000，約 10 分）確認 client 撐得住，再重跑完整的 J2（含重新校準 B）。

### 9.5 J2d 991054 → 多 client 重設計（協調者核准）→ J2d 991140
- **J2d 991054**（M-only，b1k r48／r64×1,000，6 分 55 秒，約 14 SU）：
  - bench_serving **單一行程**就頂在一顆核：平均 0.79／0.82 核，1 秒尖峰 0.97／0.98 核；最忙那顆 CPU 尖峰 100%。
  - bench_serving 是單執行緒 asyncio，再多給 CPU 也沒用 ⇒ client 本身就是到達過程的上限。
  - router 讀到 0.00／0.00 核是**量測錯誤**：`launch_router` 一啟動就 `setproctitle("sglang::router")`，cmdline 被改寫，`pgrep -f sglang_router.launch_router` 抓不到 router 本體（Rust router 跑在同一個行程裡）。
    - 修正：樣式加上 `sglang::router`，並跳過 `timeout`／`taskset`／`env`／`bash` 這幾個包裝行程。
- **重設計**（協調者核准；gate 不改）：
  - 一個相位只建**一個**到達過程，依序把請求發給 N=4 個平行的 bench_serving（請求 j → client j mod 4，round robin），每個請求保留它的絕對到達時間。
    - Poisson rate 點：`pd/split_clients.py` 用 `RandomState(seed)` 抽 Exp(1/rate) 間隔累加，再分給 4 個 client。
      - 不是各自以 rate/4 抽：結果同樣是 Poisson(rate)，但這樣合起來的到達序列在 job 之前就固定、可重現。
    - 換相 trace：`mk_phase_trace.py` 另寫 `ph_times.json`（全部 trace 請求的到達時間，seed `PH_TSEED`=1000，規則與舊的 `VP_RATE_SCHEDULE` 相同：j+1 之前的間隔 ~ Exp(1／j+1 所在段的 rate)）。
      - 只建一次，不為每個 client 重抽 ⇒ 4 個 client 合起來**就是**登記的那條 trace。
  - `clienthook53` 新增 `VP_ARRIVALS`：換掉 `sglang.benchmark.serving.get_request`，照牆鐘睡到 t0＋offset[k] 再送第 k 筆。
    - 共同起點 t0 用檔案 barrier：每個 client 載完 tokenizer／資料後寫 ready 時間，t0＝最後一個 ready＋1 秒。
      - 先試過固定提前量（現在＋25 秒），離線測試 4 個 client 光載入就要約 44 秒，全部遲到 ⇒ 改 barrier。
    - 每個 client 結束時寫 `hook.json`：起點、送出筆數、送出延遲（實送−目標）p50／p99／max。
  - `pd/merge_clients.py` 依原順序（client i 的第 k 筆＝請求 i＋4k）合併 4 份輸出成一份 bench_serving 格式的 json（mg_cmp4／score_multi 不用改）。
    - 任何 client 的結果數或送出數 ≠ 分到的筆數 ⇒ exit 1（請求遺失或重複）。
    - duration＝最晚結束的 client − t0。
  - warm／solo（rate=inf 或 max-concurrency 1）仍用單一 client。
  - **CPU**：client 7 顆＝router 3＋bench 4（`CLI_N=7 RTR_N=3 NCLI=4`）。
    - 兩個 instance 一律各拿同一個 NUMA node 上的 CPU：選「兩個 node 各給 h 顆」與「都放在最大的 node」中 h 較大的那個（h≥4），其餘全給 client。
      - DRY 時 0-11,56-67 的配置原本會讓 node 0 只剩 3 顆 server CPU ⇒ 跨 node，已修。
  - **gate**（照舊＋逐行程）：
    - client CPU 最忙那顆的 1 秒尖峰 <95%；
    - **每個** bench client 行程自己的 1 秒尖峰 <0.95 核；
    - 每個 client 在第一個到達時間之前就已就緒（late start ≤0）。
    - 送出延遲 max 只報不判。
- **離線驗證**（登入節點，假的 /generate 串流 server，0 SU）：
  - r40×400，4 個 client：400／400 完成，合併後 duration 9.88 秒（到達跨度 9.8 秒），送出延遲 max 2.4 ms，4 個 client t0 相同、都提前約 1 秒就緒。
- **J2d 991140**（M-only，b1k r48／r64×1,000，NCLI=4；7 分 5 秒，約 14 SU）：**CMP4 VALIDITY PASS**。
  - router 讀數修好：平均 0.37／0.39 核，1 秒尖峰 0.52／0.55 核（r48／r64）。
  - bench：4 個 client 合計平均 1.07／1.16 核；**單一 client 行程尖峰 0.38／0.42 核**（gate <0.95）。
  - client CPU 最忙那顆：平均 30%／32%，尖峰 42%／44%（gate <95%）。
  - 送出延遲 max 1.8／2.0 ms；每個 client 都在第一個到達時間前約 0.96 秒就緒。
  - 1,000／1,000 完成；solo 奇偶 TPOT 3.45／3.45；balance 0.0%／0.2%。
  - 量到的 server 行為跟單 client 時完全不同：r48 TTFT p50／p90 64.9／5,038 ms、r64 68.7／7,737 ms，輸出 28.0k／29.9k tok/s。
    - 991054 的 TTFT 中位數停在約 46 ms 是因為 client 送不出去，server 其實沒被推到。r48 已經超過 M 的容量 ⇒ B 校準的 v1@90 會比 990764 的 37.8 低。
  - **計分窗修正**（只改窗的定義，不改 gate）：第一版計分用舊規則「bench 結束前 3 秒往回推 duration」，r48 的窗包進了最後一個請求結束後 4 個 client 同時做輸出重新 tokenize 的那 2 秒（每個 0.98 核，不屬於到達過程），判成 FAIL。
    - 多 client 的到達期間是確定的 [t0, t0＋duration]，改用這個窗後重算為 PASS（`mg_cmp4.v2.txt`；原版 `mg_cmp4.txt` 保留）。
  - 另修：每個 client 的檔名 `<arm>.r48.cl.c0.json` 會被 mg_cmp4／score_multi 的 `.r*.json` glob 抓到 ⇒ 改放 `cl/` 子目錄。991140 的檔案事後搬過去再重算。
- **J2 991222**：照 §4.4 的 pre-registration 完整重跑（重新校準 B，C＝0.7×J1 (c) M），只換 client（N=4）；`--time` 放寬到 2:10（每個 rate 點多約 45 秒 client 啟動，計費照實際時間）。結果見 §9.6。

### 9.6 J2 991222（1 小時 20 分，billing 24 ⇒ 約 160 SU）：**CMP4 VALIDITY FAIL 3**（同一個原因：M 臂少 1 筆）
- **rate**：C＝8.547 req/s（0.7×J1 (c) M）；B 重新校準（4 client，b1k 8..64×1,000，每點 1000／1000、送出延遲 max ≤18.7 ms）⇒ v1@90 33.8 ⇒ **B＝23.66 req/s**。
  - trace 11,595 筆，6 段（C 1026／B 2839 交替），名目 720 秒。
- **client gate 三臂都過**：
  - 單一 bench 行程尖峰 0.47／0.65／0.60 核（M／S／D）；
  - client CPU 最忙那顆尖峰 50%／66%／62%；
  - router 尖峰 0.33–0.37 核。
  - 送出延遲 p99 ≤1.7 ms；D 的 max 220–397 ms（只報不判；D 同時開著幾千條等待中的串流，event loop 偶有停頓），M／S ≤2.8 ms。
- **FAIL 的原因：M 臂 1 筆 request 從未送到 server**（11594／11595；gate2 的 i0／i1 兩行是同一件事重複報）：
  - 是第 10713 筆（第 6 段 B 中段，client 1 的第 2678 筆，512 輸入），結果是 `Internal Server Error ... call_upstream_request_error ... error sending request for url (http://127.0.0.1:<instance 1>/generate)`。
  - router log 只有這一對 ERROR（15:09:35，`Failed to send typed request worker_url=<instance 1>`，status 500，latency 783 ms）。
  - instance 1 那段時間正常：running 140–143、queue 0、15:09:31 的 /health 200；整個 log 沒有 error／abort／Traceback。
  - **server 確實沒收到**：M 的 i0＋i1 收到的 `POST /generate` 共 5866＋5865＝11,731；S 的兩個 instance 是 5866＋5866＝11,732（warm 64＋solo 64＋trace 11,595＋探針）。M 正好少 1。
  - ⇒ 不是 client 漏送、不是 merge 錯（merge 照實把它記成失敗）、不是 server abort、不是逾時：是 **router→instance 那一跳的連線層錯誤**，加上我們事前定的 `--disable-retries`，所以沒有重送。
  - 機制【推論，未證實】：最常見的是 keep-alive 競態：router 的連線池重用一條閒置連線，同時 uvicorn 以預設 `timeout_keep_alive=5`（`SGLANG_TIMEOUT_KEEP_ALIVE`）把它關掉。783 ms 的 latency 不完全符合這個說法（競態通常立刻失敗），所以只當最可能的解釋。
  - S、D 臂的 router log 0 個 ERROR。
- **結果**（整條 trace 在登記 rate 下的達標率；四張卡全用，三臂卡數相同）：

| 臂 | TTFT p50／p90 ms | TPOT p50 ms | v1 達標 | k=3 達標 | P 對／D 對 util（D）或 g0+1／g2+3 |
|--|--:|--:|--:|--:|--|
| M（**依 gate 作廢，只報不判**） | 41.3／127.7 | 10.8 | 1.000 | 0.637 | 92%／92% |
| S | 51.8／147.4 | 10.0 | 1.000 | 0.953 | 92%／92% |
| D | 3,104.6／16,644.7 | 17.0 | 0.325 | 0.229 | 44%／88% |

  - 分段（k=3）：
    - S 各段 0.90–1.00；
    - M 的 B 段一段比一段差（0.81 → 0.41 → 0.32），C 段 0.93–1.00；
    - D 的 C 段 0.67–0.94、**B 段 0.02–0.03**（v1 0.14–0.19）。
  - D 的 B 段遙測：**P 對 util 25%（240 W）、D 對 97%（約 607 W）**；C 段 P 對 73–74%、D 對 98–99%。
- **事前判讀（§4.4／§4.5），兩種讀法並列，不事後放寬 gate**：
  - **job 層級**：CMP4 VALIDITY FAIL（3 行，同一原因）。照 job 層級讀，這次 J2 不能當成完整的換相結果。
  - **臂層級**（§4.4 的寫法是「任一不成立**該臂**作廢」）：M 臂作廢；S、D 的有效條件全過。主比較 S 對 D 不用到 M：
    - 條件一（S 的 k=3 高 D 超過 2%，在 (a)、(c)、換相三者至少兩者成立）：**換相成立**（0.953 對 0.229）；加上 J1 的 (a) +2.8%、(c) +18% ⇒ 三者都成立。
    - 條件二（D 輸的負載裡，非瓶頸那對 <60%、瓶頸那對 >85%）：**換相的 B 相成立**（P 對 25%、D 對 97%）；C 相不成立（P 對 73–74%）；J1 的 (a)、(c) 不成立（§9.3）。
      - **採用的讀法（使用者裁定，嚴格）**：條件二要在 D 輸的每個負載都成立 ⇒ **部分支持**。S 在三個負載都勝 D，但「一對卡閒著」的浪費只在換相時看得到。
      - 備註的另一種讀法（寬鬆，不採用）：條件二只要 D 輸的負載（或那一相）有一處成立 ⇒ 會判「支持」。
    - v1 與 k=3 方向一致（D 兩者都輸），沒有 §4.5 說的方向衝突。
  - **次比較 S 對 M**：M 作廢 ⇒ 換相這一項不判。只報不判的數字：v1 兩者 1.000，k=3 S 0.953 對 M 0.637。
- **需不需要重跑**：
  - 這不是 harness 的 bug（client、split、merge、計分都照實記了這一筆），是 router 連線層的偶發錯誤，被事前定的「0 個 5xx、0 retry」gate 抓到。
  - 主比較 S 對 D 在臂層級讀法下不需要重跑。
  - 要讓換相的次比較（S 對 M）與 job 層級 gate 成立，需要**只重跑 M**：用同一個 trace 目錄（同 RC／RB／ph_times.json，不重新校準），約 25 分、約 50 SU。
    - 但 M 會和 S、D 不在同一個 job（節點可能不同）。
  - 可選的緩解：server 的 keep-alive 拉長（例如 `SGLANG_TIMEOUT_KEEP_ALIVE=300`，比 router 連線池的閒置時間長），只影響連線重用、不碰計算。但它和 S、D 跑的環境不同，要用就應該三臂都用。
  - **使用者裁定：不重跑 M**。換相的 S 對 M 維持只報不判；這條線不再投遞（未改 keep-alive）。

## 10. 4 卡比較總結（2026-12-08，定案）
- **問題**：同樣 4 張 H100 NVL、同模型（Qwen3-30B-A3B FP8）、每個 instance 都是 TP2。比三種用法：
  - **M**：2 個 mixed instance（colocate）；
  - **S**：2 個同卡 PD instance（BWA＋fix，`pdpriogo_p256_v3_kE_kL_kI_kV4096_kO_kX4_kC_kdM2b_pn_dcap_cg1`）；
  - **D**：SGLang 跨卡 disagg 1P1D（P、D 各 TP2，nixl／cuda_ipc）。
  - 前兩者都放在 sglang-router（round robin）後面。
- **主表**：J1 990331，(a)／(c) 的 goodput（req/s，4 卡合計），全部有效條件 PASS，M′ 重跑差 ≤0.9%：

| 負載 | 指標 | M | S | D | S 對 D |
|---|---|--:|--:|--:|--:|
| (a) | v1 @90 | **57.06** | 55.93 | 34.31 | +63% |
| (a) | k=3 @90 | 25.25 | **32.30** | 31.41 | +2.8% |
| (a) | k=3 @99 | 21.71 | **24.94** | 24.35 | +2.4% |
| (c) | v1 @90 | 12.21 | **14.09** | 7.27 | +94% |
| (c) | k=3 @90 | 7.92 | **10.35** | 8.77 | +18% |
| (c) | k=3 @99 | 6.19 | **10.01** | 6.08 | +65% |

- **換相表**：J2 991222，C 8.547／B 23.66 req/s，6 段共 11,595 筆，在登記 rate 下整條 trace 的達標率：

| 臂 | v1 | k=3 | 說明 |
|---|--:|--:|---|
| M | 1.000 | 0.637 | 依 gate 作廢，只報不判（1 筆在 router→instance 掉失） |
| S | 1.000 | **0.953** | 有效 |
| D | 0.325 | 0.229 | 有效；B 段 k=3 0.02–0.03，P 對 util 25%、D 對 97% |

- **判讀（§4.5，採嚴格讀法）**：主比較 S 對 D 判 **部分支持**「同卡 PD 比跨卡分離少浪費」。
  - S 的 k=3 在 (a)、(c)、換相三個負載都勝 D，差距 >2%（+2.8%、+18%、0.953 對 0.229）。v1 也全勝，方向一致。
  - 但「D 有一對卡閒著」的遙測證據只在換相的 B 相成立（P 對 25%、D 對 97%）。(a)、(c) 與換相的 C 相，兩對卡都沒有一邊 <60%、另一邊 >85%。
    - ⇒ 在穩態負載，S 勝 D 的原因不能歸到「固定切分浪費」。可能是 D 只有一對 prefill 卡造成的 TTFT 容量限制（§9.3）。
  - 寬鬆讀法（只要一處成立）會判「支持」，記為備註，不採用。
- **次比較 S 對 M**：
  - (a) v1 M 小勝（@90 +2.0%、@99 +35%），(a) k=3 與 (c) 兩種指標 S 勝（+15%～+31%）⇒ 不是「colocate 全勝」。
  - 換相只報不判（S k=3 0.953 對 M 0.637）。
- **限制**：
  1. **n=1**：每臂每負載只跑一次。唯一的重複是 J1 的 M′（差 ≤0.9%），S、D 沒有重複，沒有誤差帶。
  2. **D 只有 1P1D 一種配置**：4 卡、TP2 下這是唯一的跨卡 disagg 配置，結論不能外推到 1P2D、2P1D、TP1 的 disagg 或更大的叢集。
  3. **router 連線掉失**：J2 的 M 有 1 筆在 router→instance 連線層失敗（最可能是 keep-alive 競態，未證實）。依事前 gate，M 的換相結果作廢；S、D 沒發生。
  4. 其他：
     - rate 規則（0.7×M 的 v1@90）以 M 為基準，換相負載的強度是 M 的容量決定的；
     - J2 的 client 是 4 個平行 bench_serving 重播同一個到達過程（§9.5），和 J1 的單 client 不同，但 J1 的 client CPU 尖峰 ≤81%、通過 gate；
     - S 是我們自己的 BWA 控制器，它的參數是在單卡 2 instance 的設定上定的。
- **這條線結束**：不再投遞。投遞紀錄：J0 990156、J0d 990277、J1 990290（取消）／990331、J2 990764（作廢）、J2d 991054／991140、J2 991222。
