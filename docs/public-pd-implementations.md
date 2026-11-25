# 公開 PD 分離實作盤點（同卡＋跨卡）

- 日期：2026-11-25。只在本機查文件與讀碼：沒有執行任何下載來的程式碼，沒有上叢集。
- 方法：WebSearch／WebFetch 查論文與文件；用 `gh api` 取 commit 日期；有碼的用 `git clone --depth 1` 放到 `third_party/`（已 gitignore）後 grep 讀碼。
  新 clone 的有：`dynamo`、`Mooncake`、`trtllm`、`lmdeploy`、`DLSlime`、`vllm`、`llm-d`、`nanoflow`、`muxserve`、`vattention`，另有研究原型若干。
- 已有的一手分析不重做，直接沿用：`pd/PORT_SPEC.md`（MuxWise／Bullet／semi-PD／SGLang 0.5.19 pdmux 讀碼）、`docs/same-gpu-pd-survey.md`、`docs/same-gpu-pd-eval-settings.md`。
- 證據標記：
  - **碼**＝已讀碼確認，附 `檔案:行`，路徑相對該 repo 根目錄；
  - **文**＝文件確認，指官方文件、README、論文全文或 PR 內文；
  - **推**＝推論；
  - **未查到**＝查過但沒找到，不代表不存在；
  - 表格中的「—」＝不適用，或該系統沒有公開碼、這一欄無從查起。
- arXiv 論文內容大多經 WebFetch 摘要取得，沒有逐字核對。
- 「最近 commit」：
  - 大型 monorepo 給的是**最後一次動到 PD 相關路徑**的 commit（`gh api repos/<r>/commits?path=<dir>`），不是 HEAD。
  - 其他 repo 給預設分支 HEAD 的日期。
  - 日期都是 UTC。
- 我們的條件：單張 H200（Hopper，141 GB）、Qwen3-30B-A3B FP8、SGLang 0.5.19、沒有 root；`cuDriverGetVersion` 回報 13000。
  - nano4 上一般帳號可以自己起 MPS daemon，已實測（`README.md:78`，M0／M0b）。
  - green context 不需要 root，已實測（`pd/PORT_SPEC.md:119`）。
- 我們的兩個臂（定義見 `pd/A0.md:564,829`）：
  - `pd_prio_go`：單一 process 的解耦 pdmux 迴圈，**整卡、不切 SM**。靠 decode 高優先權 stream 讓 decode 先跑，prefill 走 CUDA graph，decode 端開 overlap schedule。
  - colocate：`mixed4096`，也就是 SGLang 的 `--chunked-prefill-size 4096 --enable-mixed-chunk`。
  - 有切 SM 的是另一個臂 `pd_spread_g`，固定 68｜64 的 green ctx 切分。

---

## 0. 結論先講

1. **總共盤點 50 個系統**：框架與基礎設施 13 個、跨卡研究原型 22 個、同卡（含部分同卡與 kernel 層）15 個。
2. **整個 P/D 都放在同一張卡上切 SM、有公開碼、而且是原創系統的，有 5 個**（不計複本與只有部分同卡的系統）：
   - SGLang pdmux（＝MuxWise 公開版）、MuxWise fork：green context；
   - Bullet：libsmctrl＋MPS；
   - semi-PD：MPS；
   - MuxServe：MPS，但它是多模型設計。

   另有公開碼但不符合上述條件的：
   - BulletServe：Bullet 的複本；
   - Adrenaline：只有卸載過來的 decode attention 和 prefill 同卡，用 MPS 70／30；
   - NanoFlow：用 green ctx 切 operator，不是切 P/D；
   - POD-Attention：kernel 內融合，不切 SM。

   其中能在 H200＋Qwen3-30B-A3B 上小成本跑的**只有 SGLang 0.5.19 pdmux**，也就是我們 `pd_prio` 系列的基底。
   DuetServe、Nexus、RAPID-Serve、AgentServe、ConfluxServe、ExpertPlex 都**未查到公開碼**。
3. **所有框架內建的 PD**（SGLang、vLLM、Dynamo、TRT-LLM、LMDeploy、llm-d）都是跨卡設計，**沒有一家會切 SM**。
   但其中兩家的官方 CI 有「P、D 兩個 process 放在同一張 GPU」的測試：
   - **Dynamo＋SGLang**：`gpu_1` pre-merge 測試，用 nixl 傳輸；
   - **TensorRT-LLM**：H100 單卡 disagg 測試，含 Qwen3-8B-FP8 與 Eagle3。

   所以「跨卡 PD 在單卡上用兩個 process 模擬」有官方先例，但兩個先例都不是我們的版本組合（Dynamo 綁 SGLang 0.5.23，見 #6）。SGLang 0.5.19＋`sglang_router` 在同卡上能不能跑是**推論**，要上 nano4 確認。
   不開 MPS 時兩個 process 是時間切片；開 MPS 可以設啟動時固定的 SM 百分比。
4. **建議納入比較（第 5 節）：**
   1. SGLang 0.5.19 原生 PD 放在同一張卡，分無 MPS 與 MPS 兩個子臂；
   2. vLLM NixlConnector 同卡；
   3. TensorRT-LLM 同卡 disagg（選做）。

---

## 1. 框架內建與基礎設施（跨卡設計）

| # | 系統 | repo／最近 commit（PD 路徑） | 同卡／跨卡；切 SM | 基底引擎與版本 | Qwen3 MoE／FP8／Hopper | 單張 H200 | root／sudo | PD 下的 spec decoding | 工作量 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **SGLang PD disaggregation** | [sgl-project/sglang](https://github.com/sgl-project/sglang)；`python/sglang/srt/disaggregation/` 2026-11-25 | 跨卡設計，不切 SM | SGLang 本身；0.5.19 已內建（`--disaggregation-mode prefill/decode`） | MoE：`models/qwen3_moe.py`【碼】。PD 路徑上有 FP8 與 A3B-MoE 的 CI（`test_disaggregation_dsv4.py`、`test_disaggregation_hybrid_attention.py`，跑在 8-gpu-h200）【碼】。Qwen3-30B-A3B-FP8＋PD 本身沒有測試【推：可行】 | **有先例，但版本不同**。Dynamo CI 的 `disaggregated_same_gpu` 在單卡上跑 SGLang P＋D、nixl 傳輸（dynamo `tests/serve/test_sglang.py:333-352`，`gpu_1`、pre_merge）【碼】。但它跑的是 Dynamo main 綁的 SGLang 0.5.23，前面是 Dynamo 自己的 frontend，不是 `sglang_router`；0.5.19 同卡可行是【推】。0.5.19 的傳輸後端：`mooncake/nixl/ascend/fake/mori/mooncake_tcp`（`srt/server_args.py:253-260`）【碼】 | 不需要。`mooncake_tcp`／nixl 不用 RDMA；mooncake 用 P2PHANDSHAKE，不需要 etcd（`mooncake_transfer_engine.py:210-215`）【碼】 | **有**：EAGLE／EAGLE3／DFlash。prefill 把 draft 輸入一起傳給 decode（`disaggregation/prefill.py:725-770`、`decode.py:2164`）【碼】；PD＋EAGLE3 有測試（`test_disaggregation_basic.py:239-249`）【碼】。唯一不相容的是 decode 端 radix cache 加 spec（`arg_groups/pd_disaggregation_hook.py:89-94`）【碼】 | **小**：同一個版本，只差啟動參數加一個 router |
| 2 | **vLLM NixlConnector** | [vllm-project/vllm](https://github.com/vllm-project/vllm)；`vllm/distributed/kv_transfer/kv_connector/v1/nixl/` 2026-11-23 | 跨卡設計 | vLLM v1（最新 release v0.34.0） | `Qwen3MoeForCausalLM` 有註冊（`models/registry.py:205`）、`quantization/fp8.py`【碼】；Hopper 是主力平台【文】 | **腳本設計上允許**：`tests/v1/kv_connector/nixl_integration/run_accuracy_test.sh:218-230` 用 `% num_gpus` 讓 decode 疊到 prefill 的卡上；L277-286 註解要求先等 P 起好再起 D【碼】。CI 只看到 2／4 卡 job【推】。同卡會不會走 UCX cuda_ipc，文件互相矛盾，要看 `UCX_PROTO_INFO=y` 實跑確認【文】 | 不需要【文】 | **有**：P、D 相容性 hash 含 EAGLE／MTP（`docs/features/nixl_connector_compatibility.md:78-101`）；測試 `config_sweep_spec_decode_test.sh`【碼】 | **中**：要另裝 vLLM＋nixl；引擎不同，結果會混入 kernel 差異 |
| 3 | vLLM LMCacheConnectorV1／LMCacheMPConnector | [LMCache/LMCache](https://github.com/LMCache/LMCache)，`lmcache/` 2026-11-25；vLLM 端 `kv_connector/v1/lmcache_connector.py` | 跨卡設計 | vLLM＋LMCache v0.5.8 | 同 vLLM | 文件範例都是 GPU0／GPU1，同卡未查到 | 未查到 | 未查到 | **中～大**：in-process 模式已 deprecated；MP 模式要 5 個 process，P→D 實際仍走 NixlConnector【文】 |
| 4 | vLLM P2pNcclConnector | 已在 [PR #44854](https://github.com/vllm-project/vllm/pull/44854) 移除（2026-06-08）【文】 | 跨卡 | — | — | 不可行：NCCL 拒絕兩個 rank 落在同一張卡（`Duplicate GPU detected`；只有論壇證據）【文】 | — | — | 不建議 |
| 5 | vLLM MooncakeConnector | `vllm/distributed/kv_transfer/kv_connector/v1/mooncake/` 2026-11-25 | 跨卡 | vLLM | 同 vLLM | `mooncake_protocol` 預設 `rdma`（`mooncake_connector.py:1410-1411`）【碼】；改 tcp 理論可行【推】 | RDMA 預設要 `nvidia-peermem`（載入要 root）；可設 `WITH_NVIDIA_PEERMEM=0` 改走 DMA-BUF【文】 | 未查到 | 中 |
| 6 | **NVIDIA Dynamo** | [ai-dynamo/dynamo](https://github.com/ai-dynamo/dynamo)；`examples/backends/sglang/launch/disagg_same_gpu.sh` 2026-10-06 | 跨卡為主，**有官方同卡腳本**。不切 SM，只限制每個 worker 的 KV token 上限（`examples/backends/sglang/launch/disagg_same_gpu.sh:60-76`）【碼】 | 只是 frontend／router，KV 傳輸交給引擎。main 綁 `sglang==0.5.23`、`vllm==0.34.0`、`tensorrt-llm==1.4.0rc4`（`pyproject.toml:57,68,81`）【碼】 | 依底層引擎；CI 用 Qwen3-0.6B【碼】 | **可行**：SGLang 同卡測試見 #1；vLLM 也有同卡測試；TRT-LLM 同卡測試目前被 skip（`tests/serve/test_trtllm.py:164-170`）【碼】。腳本用 `--enable-memory-saver`，但註解說它的 preload 綁 `libcudart.so.12`，CUDA 13 image 要設 `DYN_SGLANG_DISABLE_MEMORY_SAVER=1`（`disagg_same_gpu.sh:66-72`）【碼】 | 不需要：`DYN_DISCOVERY_BACKEND=file` 可以不用 etcd／NATS（`lib/runtime/src/distributed.rs:1186-1190`）【碼】 | SGLang 版 spec decoding 文件寫 disagg 要兩張卡（`docs/.../speculative-decoding-with-sglang.md:14`）【文】；同卡加 spec 未查到 | **小～中**：只支援當前與前一版 SGLang（`components/src/dynamo/sglang/_compat.py:12`）【碼】，0.5.19 只有一個 dev tag 綁定；而且對 SGLang 而言本質就是 #1 外面多包一層 |
| 7 | **Mooncake**（Transfer Engine／Store） | [kvcache-ai/Mooncake](https://github.com/kvcache-ai/Mooncake)；`mooncake-transfer-engine/` 2026-11-24 | **不是 serving 系統**，是 KV 傳輸層與 KV store，不切 SM | 已作為 SGLang 0.5.19 的傳輸後端內建（`srt/environ.py:763` 預設 `MOONCAKE_PROTOCOL=rdma`）【碼】 | 與模型無關 | 同卡三條路：(a) `mooncake_tcp`，GPU→DRAM→GPU，文件實測約 1.3 GB/s；(b) Mooncake 端設 `MC_INTRANODE_NVLINK=true`，走 cudaIpc，同卡的 P2P 檢查已註解掉（Mooncake HEAD `intranode_nvlink_transport.cpp:387`）【碼】，但只收 `cudaMalloc` 配的記憶體，`expandable_segments`／VMM 不行（`docs/source/getting_started/supported-protocols.md:394`）【文】。SGLang 0.5.19 端對應的開關 `SGLANG_MOONCAKE_CUSTOM_MEM_POOL=INTRA_NODE_NVLINK` 只把第一個輸出 token 的 metadata buffer 放到 cuda（`srt/disaggregation/utils.py:325-326`），不建自訂 allocator（`srt/disaggregation/mooncake/utils.py:58-59`）【碼】。傳輸層實際選哪條路由裝在 nano4 上的 Mooncake 版本決定，未查到【推】；(c) RDMA loopback | TE 不需要 root；hugepage 只有 Store／HiCache 要（要 sudo sysctl）【文】 | 不適用（由 SGLang 決定） | **小**：在 #1 裡換 backend |
| 8 | **TensorRT-LLM disaggregated serving** | [NVIDIA/TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM)；`tensorrt_llm/_torch/disaggregation/` 2026-11-24；`tests/.../test_disaggregated_single_gpu.py` 2026-11-17 | 跨卡為主，**CI 有同卡測試**。不切 SM：repo 裡的 green context 只用在模型內部（`minimax_m3/ops/green_partition.py`），與 PD 無關【碼】 | 自家 PyTorch backend，1.4.0rc5；要 torch 2.14、`cuda-python>=13`、mpi4py（`requirements.txt:10,18,37`）【碼】 | **Qwen3MoE 支援 disagg**，spec 欄是 EAGLE-3（`docs/source/models/supported-models.md:55,99`）【文】。H100 CI 跑 `TestQwen3_30B_A3B::test_fp8_block_scales`（`l0_h100.yml:461-462`）【碼】 | **可行，有官方測試**：`test_disaggregated_single_gpu.py:435` 註解 "Both engines share one GPU"；H100 pre-merge 跑 `test_disaggregated_simple_qwen3[...-Qwen3-8B-FP8]`（`l0_h100.yml:224-227`）；Hopper 上設 `UCX_TLS=^ib,gdr_copy`，保留 cuda_ipc（`test_disaggregated_single_gpu.py:83-95`）【碼】 | 不需要 root【推】；要 MPI 與支援 CUDA 13 的驅動（nano4 現況未查到）；通常用 NGC 容器，nano4 有沒有 enroot／apptainer 未查到 | **有**：單卡 disagg＋Eagle3 測試 `test_disaggregated_spec_dec_batch_slot_limit[...Qwen3-8B-eagle3...]`（`l0_h100.yml:229`）【碼】 | **大**：整套引擎另裝，依賴版本和我們的環境差很多 |
| 9 | LMDeploy PD | [InternLM/lmdeploy](https://github.com/InternLM/lmdeploy)；`lmdeploy/pytorch/disagg/` 2026-10-19 | 跨卡；README 範例 P 用 GPU0、D 用 GPU1（`lmdeploy/pytorch/disagg/README.md:36-38`）【碼】 | PytorchEngine 0.18.0 | Qwen3 在支援表上【文】；blocked FP8 MoE kernel＋`qwen3_moe.py:47` 會傳 `quant_config`【碼】；Hopper 沒有明確證據 | **難**：預設走 RDMA＋GPUDirect（`config.py:66-68`），TCP 只寫了 TODO（`config.py:71-72`），Mooncake 後端寫死 `'rdma'`（`backend/mooncake.py:108-109`）【碼】。NVLink 要 DLSlime 從原始碼開 `BUILD_NVLINK=ON` 編（預設 OFF）【碼】，同卡理論可行【推】 | RDMA 路線要 `nv_peer_mem` 核心模組（要管理員）；NVLink 路線不需要【推】 | 未查到 | **大** |
| 10 | llm-d | [llm-d/llm-d](https://github.com/llm-d/llm-d)；`guides/pd-disaggregation/` 2026-11-25 | 跨卡；只做路由與編排，傳輸交給引擎的 connector【文】 | release 版 vLLM v0.31.0、SGLang v0.5.22【碼：kustomization】 | NVIDIA 驗證組態：H200、gpt-oss-120b、1P＋1D 共 5 卡【文】 | 沒有單卡組態 | **需要**：k8s＋LeaderWorkerSet；不用 k8s 的指南也要 docker 與 `sudo mkdir /etc/epp`【文】 | 跟著引擎走 | **大**，而且沒有新的 PD 機制 |
| 11 | Ray Serve LLM PD | [ray-project/ray](https://github.com/ray-project/ray)（HEAD 2026-11-25） | 跨卡；`build_pd_openai_app`＋vLLM NixlConnector【文】 | vLLM v1 | 同 vLLM | 未查到 | 用 Mooncake 後端時要 etcd＋mooncake_master【文】 | 未查到 | 中～大 |
| 12 | AIBrix | [vllm-project/aibrix](https://github.com/vllm-project/aibrix)（HEAD 2026-11-25，v0.8.0） | 跨卡。「single-node PD」部落格的 P、D 是同節點不同卡（L20）【文】 | vLLM v0.11.0＋NIXL【文】 | 部落格用 Qwen3-32B-FP8【文】 | 不是同卡 | StormService 是 k8s CRD【文】 | 未查到 | 大 |
| 13 | xLLM | [jd-opensource/xllm](https://github.com/jd-opensource/xllm)（HEAD 2026-11-25） | PD 針對 Ascend NPU，要 `/etc/hccn.conf`【文】 | 自有引擎 | 硬體表沒有 NVIDIA【文】 | 不適用 | — | — | 不適用 |

補充：KTransformers（kvcache-ai/ktransformers）沒查到 PD 功能，不列入。

---

## 2. 跨卡研究原型

| # | 系統 | repo／最近 commit | 同卡／跨卡 | 基底引擎與版本 | Qwen3 MoE／FP8／Hopper | 單張 H200（兩個 process＋MPS／IPC 模擬） | root | spec | 工作量 |
|---|---|---|---|---|---|---|---|---|---|
| 14 | **DistServe**（OSDI'24） | [LLMServe/DistServe](https://github.com/LLMServe/DistServe) 2025-04-06 | 跨卡 | SwiftTransformer（自寫 C++，最近 commit 2024-08-19） | 無 MoE：只有 opt／gpt2／llama（`distserve/models.py:14-55`）；無 FP8：dtype 只有 fp16／fp32（`distserve/config.py:142,184`）【碼】；Hopper 未查到 | KV 本來就走 CUDA IPC（`worker.py:133,239`）【碼】，但 Ray 每個 worker 一張卡（`worker.py:24` `num_gpus=1`）【碼】；改成 0.5 GPU 理論上可同卡【推】 | 不需要【推】 | 無 | **大**：要在 SwiftTransformer 自寫 MoE 與 FP8 |
| 15 | Splitwise | 模擬器 [mutinifni/splitwise-sim](https://github.com/mutinifni/splitwise-sim) 2024-04-25；實作是 [vLLM PR #2809](https://github.com/vllm-project/vllm/pull/2809)，2024-02 關閉未合併 | 跨卡 | 模擬器是純 Python；PR 是 2024-02 的 vLLM＋MSCCL++ | 模擬器只有 llama2-70b／bloom-176b 的 perf 表【碼】 | PR 用 MSCCL++ 走 IB，單卡不可行【推】；模擬器不需要 GPU | MSCCL++ 可能要 `sudo make install`【文】 | 無 | 模擬器小，但不是真實系統；PR 大 |
| 16 | TetriInfer | 未查到公開碼（搜 `TetriInfer github`、`ShuffleInfer`） | 跨卡 | vLLM【文】 | OPT-13B、V100【文】 | — | — | — | — |
| 17 | LoongServe | [LoongServe/LoongServe](https://github.com/LoongServe/LoongServe) 2024-11-11 | 跨卡，elastic SP，不是嚴格的 PD | LightLLM fork＋`rnccl`【碼】 | 只有 llama【碼】；FP8 未查到；A800／A100【文】 | 不行：靠多卡 SP＋NCCL【推】 | 不需要【推】 | 無 | 大 |
| 18 | DéjàVu | [msr-fiddle/dejavu](https://github.com/msr-fiddle/dejavu) 2024-08-13 | 跨卡，prompt／token 拆開＋KV streaming | FasterTransformer fork【文】 | GPT／OPT／BLOOM【文】；`SM_SETS` 含 90（`CMakeLists.txt:140`）【碼】 | KV 走 NCCL，單卡要改【推】 | 手動安裝全是 sudo apt（`docs/install.md`）【碼】，否則用 Docker | 無 | 大：CUDA 11.8，FT 已停止維護 |
| 19 | **Adrenaline** | [ASISys/Adrenaline](https://github.com/ASISys/Adrenaline) 2025-09-21 | **跨卡 PD，有同卡成分**：prefill GPU 上另起 attention instance，跑卸載過來的 decode attention。用 **MPS 固定百分比**：demo 是 prefill 70／attention 30（`examples/adrenaline/prefill_instance_start.sh:20`、`attention_instance_start.sh:23`）【碼】；沒看到執行中改比例的程式碼 | vLLM fork，torch 2.5.1（`requirements-cuda.txt:7`），約 0.6.x【推】 | 卸載路徑只有 Llama（`adrenaline/model_loader/models/llama.py`）；fork 沒有 `qwen3_moe`【碼】；flashinfer 有 fp8 KV（`attention/backends/flashinfer.py:106-109`）【碼】；評測在 A100 | 不行：P→D 走 PyNccl（`kv_pipe/py_pipe.py:141`），D→attention 預設 NCCL（`agent/offload_exec_agent.py:20-24`）；只有同卡的 P↔attention 用 Gloo（`kv_pipe/torch_within_device_pipe.py:68`）【碼】 | 非 root 時跳過 `nvidia-smi -c`（`adrenaline/scripts/start_mps.sh:9-12`）【碼】 | 評測關掉【文】 | **大** |
| 20 | FlowKV | 未查到公開碼（FemtoRhythm/flowkv-dynamic-pd-dynasim 是第三方模擬） | 跨卡 | vLLM 系【文】 | Llama-3.1；A100／L20／H20【文】 | — | — | — | — |
| 21 | EcoServe（OSDI'26） | [MLSysU/EcoServe](https://github.com/MLSysU/EcoServe) 2026-07-05 | **不切 SM**：實例內 P/D 在時間上分離、不傳 KV，跨實例輪流【文】 | vLLM 0.7.3 fork【文】 | 沒有 qwen3（`vllm/model_executor/models`）【碼】；FP8 與 Hopper 未查到 | 用 pdsh＋ssh 依 hostfile 每台主機起一個 engine（`ecoserve/launch/start.sh:9,24,42`）【碼】；單卡只能跑一個實例，跨實例部分做不出來【推】 | README 用 sudo apt 裝 pdsh，可以從原始碼編【文】 | 未查到 | 中～大；概念上比較像 colocate 臂 |
| 22 | FluidPD | 未查到公開碼 | 跨卡，加上 FluidToken：decode worker 代做部分 prefill，屬於時間插隊，β 每輪動態算【文】 | SGLang v0.5.4 PD【文】 | **Qwen3-30B-A3B**、A100；精度未寫【文】 | — | — | 未涉及 | 無碼；workload 最接近我們 |
| 23 | MemServe | 未查到公開碼（Xiaoxiao-Liu/MemServe 是同名無關專案） | 跨卡 | vLLM（baseline 0.4.0）【文】 | Llama2-13B、H800【文】 | — | — | — | — |
| 24 | P/D-Serve | 未查到公開碼 | 跨卡，萬卡級（Huawei） | 未查到 | — | — | — | — | — |
| 25 | TaiChi | [ASISys/TaiChi](https://github.com/ASISys/TaiChi) 是空 repo（gh 回 409）；論文說「plan to open-source」【文】 | 分 P-heavy／D-heavy 實例，只差 chunk size，不切 SM【文】 | vLLM【文】 | Qwen2.5 FP16、A100【文】 | — | — | — | 無碼 |
| 26 | DynaServe | 未查到公開碼（論文說 "will open source"） | 跨卡，micro-request 拆兩個實例，KV 走 RDMA【文】 | vLLM（baseline 0.7.2）【文】 | Qwen2.5、A100【文】 | — | — | — | — |
| 27 | WindServe | 未查到公開碼 | 跨卡 | 未查到 | — | — | — | — | — |
| 28 | HexGen-3（含 HexGen-2 的 PD） | [Relaxed-System-Lab/HexGen-3](https://github.com/Relaxed-System-Lab/HexGen-3) 2026-07-30；HexGen-2 獨立碼未查到 | 跨卡，prefill／decode-attention／decode-FFN 三者分離 | SGLang 0.4.9.post6 fork【碼：version.py】 | 有 `qwen3_moe.py`【碼】 | 不行：範例要 4 GPU＋RDMA＋StepMesh（README:128-139）【文】 | 可選檢查要 `sudo modprobe nvidia-peermem`（README:105）【文】 | 未查到 | 大；PD 傳輸就是 SGLang 原生 disagg |
| 29 | KVDirect | [TensorDirect/KVDirect](https://github.com/TensorDirect/KVDirect) 2025-04-28 | 跨卡，UCX RDMA | vLLM fork（torch 2.4.0） | 沒有 qwen3【碼】 | 照原樣跑不起來：`KVDirect/kv_comm.py:8` import 的 `rdma_transport` 不在 repo【碼】 | 未查到 | 未查到 | 大 |
| 30 | ThunderServe | [Youhe-Jiang/ThunderServe](https://github.com/Youhe-Jiang/ThunderServe) 2024-10-31 | 跨卡（異質雲） | 自寫（megatron／ocf），CUDA 11.8【碼】 | 只有 Llama【碼】 | 不行：NCCL 通訊群組【推】 | 未查到 | 未查到 | 大 |
| 31 | Llumnix v0（llumnix-ray） | [llumnix-project/llumnix-ray](https://github.com/llumnix-project/llumnix-ray) 2026-03-12 | 跨卡，PD 標 Experimental【文】 | vLLM 0.6.3.post1（`requirements/requirements_vllm.txt:1`）【碼】 | 沒有 Qwen3【推】 | Ray placement group，每個 worker 一張卡（`llumnix/scaler.py:331-344`）【碼】 | 未查到 | 未查到 | 大 |
| 32 | Llumnix v1 | [llumnix-project/llumnix](https://github.com/llumnix-project/llumnix) 2026-05-26 | 跨卡；PD 交給 vLLM connector 或 Mooncake【文】 | vLLM v0.18.0 patch【碼】 | 同 vLLM | 要 Kubernetes ≥1.26（`docs/source/getting_started/e2e_deploy.md:47`）【文】 | 要 k8s | 未查到 | 大 |
| 33 | veriserve | [hao-ai-lab/veriserve](https://github.com/hao-ai-lab/veriserve) 2026-11-11 | 跨卡 | mini-sglang | 有 `qwen3_moe.py`【碼】；FP8 未確認 | KV 走 Mooncake GPUDirect RDMA，範例要兩卡＋兩個 mlx5【文】 | RDMA 權限【推】 | 未查到 | 中：要換成非 RDMA 傳輸【推】 |
| 34 | BanaServe | 未查到公開碼 | 跨卡 | vLLM＋DistServe【文】 | LLaMA／OPT-13B【文】 | — | — | — | — |
| 35 | Arrow | 未查到公開碼 | 跨卡 | vLLM（baseline v0.11）、NIXL【文】 | H20【文】 | — | — | — | — |

不列入：hao-ai-lab/FastAFD、stepfun-ai/StepMesh、vllm-project/afd-plugin 屬於 attention／FFN 分離（AFD），不是 PD；microsoft/glinthawk 未讀碼。nanoPD、DLEngine、AMD-AGI/Infera 在 GitHub 搜尋有命中，但未讀碼，不計數。

---

## 3. 同卡：P/D 空間切分、部分同卡、kernel 層重疊

| # | 系統 | repo／最近 commit | 切 SM 方式；比例 | 基底引擎與版本 | Qwen3 MoE／FP8／Hopper | 單張 H200 | root | spec | 工作量 |
|---|---|---|---|---|---|---|---|---|---|
| 36 | **SGLang pdmux**（＝MuxWise 公開版） | sgl-project/sglang tag v0.5.19（`0bcd822`，2026-09-03）；tag v0.5.4.post2～v0.5.23 都有 `srt/multiplex/`；main 在 [PR #43898](https://github.com/sgl-project/sglang/pull/43898)（2026-10-30）移除【文】 | green ctx，sm_90 以 8 SM 為倍數；預建 G 組，**依 decode batch size 查表**換組（`pdmux_context.py:55,104`；`multiplexing_mixin.py:214`）【碼，PORT_SPEC §1.1】 | SGLang 0.5.19 | MoE 有 `forward_split_prefill`（`qwen3_moe.py:1029`）【碼】；FP8 用原生支援；H200 上我們的 A0 已經跑過 30B【實測】 | **可以**（要先套 `VP_PDMUX_FIX`，原樣會 AttributeError，見 PORT_SPEC） | 不需要 | 不支援：EAGLE draft graph 寫 `enable_pdmux=False`（`eagle_draft_cuda_graph_runner.py:141`）、adaptive spec 明確拒絕（`speculative/adaptive_spec_params.py:84-87`）【碼】 | **小**（已在用，就是我們的 `pd_prio` 基底） |
| 37 | MuxWise fork（ASPLOS'26） | [ykcombat/sglang](https://github.com/ykcombat/sglang) `slo_config`，2025-12-15（UTC），只有一個 commit | 同 pdmux，另加兩份 yml 查表；論文的 TBT 預測與 SLO 調比例不在碼裡【碼，PORT_SPEC】 | SGLang 0.5.3rc0 | MoE 有 `forward_split_prefill`（`qwen3_moe.py:705`）【碼】；作者用 H200 NVL【文】 | 可以，但要另建 torch 2.6 環境【碼，PORT_SPEC】 | 不需要 | 同 pdmux【推】；LMSYS blog 列為 future work【文】 | 中；演算法與 #36 相同，比了等於重跑 |
| 38 | Bullet（ASPLOS'26） | [zejia-lin/Bullet](https://github.com/zejia-lin/Bullet) 2026-09-23 | libsmctrl TPC mask＋MPS；固定比例要 `--disable-overlap-schedule`；動態模式需要的 predictor .so 不在 repo【碼，PORT_SPEC §3】 | SGLang 0.4.9 | 有 `qwen3_moe.py`，但 decode 端清權重的程式被註解掉（`models/qwen3_moe.py:589-595`），推論 30B 會載兩份權重；論文跑 Qwen3-235B-FP8【文】 | **原樣不行**：TPC 表沒有 h200，import 時 KeyError；內附 libsmctrl 在 driver 13000 上會 abort【碼】 | MPS 不需要；`start_mps.sh` 會 `chmod 777`，要改 | 不支援：`bullet/req_rpc.py:163,275` 寫死 `SpeculativeAlgorithm.NONE`【碼】 | **大** |
| 39 | semi-PD | [infinigence/Semi-PD](https://github.com/infinigence/Semi-PD) 2025-12-25 | MPS `ACTIVE_THREAD_PERCENTAGE`（P80／D100，可重疊），啟動時固定【碼，PORT_SPEC §4】 | SGLang 0.4.4.post1 | 沒有 Qwen3：`models/` 只有 qwen2／qwen2_moe【碼】；有 `w8a8_fp8.py`【碼】；論文用 H200 跑 DeepSeek-V3 FP8【文】 | 原樣不行：沒有 model 檔，依賴太舊 | 腳本用 sudo；單使用者 MPS 不需要 | 不支援：`managers/scheduler.py:273-275` assert "EAGLE is not supported in semi-PD mode"【碼】 | **大** |
| 40 | DuetServe（ICML'26） | 未查到公開碼（arXiv v2、PMLR、GitHub 搜尋都沒有） | libsmctrl，以 TPC 為單位；動態：預測會違反 TBT 才切【文】 | 自寫，約 3,000 行 Python【文】 | 只有 dense Qwen3-8B／14B／32B；H100；在 driver 580.95.05＋CUDA 13.0 上用 libsmctrl（§5.1 逐字）【文】 | 沒有碼 | 未提 | 沒提 | 大；「不必要就不切」的策略可以單獨搬（＝PORT_SPEC P6） |
| 41 | Nexus | 未查到公開碼（v5 全文沒有連結） | green ctx 預建全部分區；動態：成本模型＋貪婪＋遲滯【文】 | vLLM v1 0.8.1，改約 6K 行【文】 | 只有 dense Qwen2.5／Llama、L20【文】 | 沒有碼 | green ctx 不需要 | 沒有 | 大 |
| 42 | RAPID-Serve（AMD） | 未查到公開碼 | AMD CU mask，多 process；查表＋overallocate；HIP graph 之後不能改 mask【文】 | vLLM v1 0.10.2rc3【文】 | Mixtral（MoE）、MI300X【文】 | 不適用（AMD 專屬，沒有碼） | 未提 | 沒有 | 系統不適用；策略≈pdmux 查表＋整卡加 priority |
| 43 | AgentServe | 未查到公開碼 | green ctx，10 個 10% 一階；回授重綁 6–40 µs【文】 | llama.cpp b5943【文】 | dense 小模型；A5000／RTX 5090【文】 | 沒有碼 | 不需要 | 沒有 | 大，引擎不同 |
| 44 | ExpertPlex（部分同卡） | 未查到公開碼（AyaanFaisal21/APK 是第三方的 Ampere 重現量測） | MoE 專家層用持久 kernel，以 CTA cluster 為單位在 tile 邊界有界搶佔；attention 仍跨卡分 P/D【文】 | SGLang（版本未寫）＋改過的 DeepGEMM／DeepEP【文】 | MoE＋FP8、H800【文】 | 不行：要 EP 多卡 | 未提 | 沒有 | 大，架構不符 |
| 45 | ConfluxServe | 未查到公開碼 | **green ctx** 只切 attention 的 P／D 兩條 stream；decode 拿「維持 90% 單獨 HBM 峰值頻寬的最少 SM」，看起來是固定規則（§6.1）【文】 | vLLM v0.15.1；baseline 含 MuxWise（SGLang v0.5.9）【文】 | dense Qwen3-14B／32B、H100【文】 | 不行：多 rank（SP）設計，評估用 4／8 卡 | 不需要 | 沒有 | 不適用；「90% 頻寬」規則可以搬 |
| 46 | POD-Attention（ASPLOS'25） | [microsoft/vattention](https://github.com/microsoft/vattention) 2026-08-24；FlashInfer `flashinfer/pod.py` 2026-10-28 | 不切 SM：單一 kernel 內做 CTA 排程，只融合 prefill 與 decode 的 attention | vattention 接 Sarathi-lean；FlashInfer 版是 API | FA2 kernel 有編 sm_90（`pod_attn/setup.py:118-122`）；FlashInfer POD 寫死 "fa2" 後端（`flashinfer/pod.py:406,1033`）；Sarathi-lean 沒有 Qwen3 或 MoE【碼】；FP8 KV 未查到 | FlashInfer API 推論可以跑【推】；SGLang 0.5.19 沒有用到（grep `PODWith` 零命中）【碼】 | 不需要 | 不適用 | vattention 原樣：大；接進 SGLang mixed-chunk 當 attention 後端：中【推】 |
| 47 | NanoFlow（OSDI'25） | [efeslab/Nanoflow](https://github.com/efeslab/Nanoflow) 預設分支 `Nanoflow-python` 2025-09-17；`dev-h100` 2025-11-10 | **有切 SM**：green ctx（`models/llama3_8B_FlashinferKVCache_allreduce.py:150`）＋cuBLAS `set_sm_count_target`；比例由 Gurobi 離線搜尋後固定【碼】。切的是 operator（nano-batch），不是 P/D | 自寫引擎 | Llama3／Qwen2-72B；`dev-h100` 有 qwen2_moe，沒有 Qwen3【碼】；FP8 未查到 | 預設分支原樣不能 import：`core/worker.py:6` 等多檔有未解的衝突標記【碼】 | Docker `--privileged`【文】；Gurobi 要 license | 評估時關掉【文】 | 大 |
| 48 | MuxServe（ICML'24） | [hao-ai-lab/MuxServe](https://github.com/hao-ai-lab/MuxServe) 2025-10-17；依賴的 MuxServe-vLLM 停在 2024-05-03 | MPS，每個 process 啟動時固定 `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE`（`muxserve/muxsched/launcher.py:61`）【碼】；多模型設計 | vLLM 0.2.0 fork【碼】 | 只有 Llama（`flexserver/models/__init__.py`）【碼】 | 原樣不行 | 腳本註解寫要 root（`scripts/start_mps.sh:2`），單使用者 MPS 實際不需要 | 沒有【推】 | 大，也不適用 |
| 49 | BulletServe（DhyeyTr） | [DhyeyTr/BulletServe](https://github.com/DhyeyTr/BulletServe) 2026-04-30 | Bullet 的複本，加了 CUDA 13.0 stream mask（`CU_13_0_MASK_OFF 0x51c`）【碼】 | 同 Bullet | 同 Bullet | 原樣不行：TPC 表仍沒有 h200（`bullet_utils.py:53-55`）【碼】 | 同 Bullet | 同 Bullet | 大 |
| 50 | vllm_sm（DhyeyTr） | [DhyeyTr/vllm_sm](https://github.com/DhyeyTr/vllm_sm) 2026-05-19 | libsmctrl（0x51c）＋shared memory，在執行期改各 vLLM instance 的 TPC 區間（`vllm/sm_partition/shm_control.py`）【碼】；碼裡沒有 P/D 邏輯 | vLLM fork | 未查到 | libsmctrl 0x51c 在 H200 上的正確性未驗證 | 未查到 | 未查到 | 大；只是工具 |

只讀了 README、不是 serving 系統的，不計數：`lvnpz/elastic-sm-pool`、`Ther-LF/elastikernel`、`SamKG/green-context-router`、`vmeetx/green-context-interference`（H100 干擾量測 harness）、`Bruce-Lee-LY/gc-moe`（GC-MoE，MoE 層內切 SM）、`Irisuko/muxwise-pp-sglang`（MuxWise＋PP，要多卡）、`ykcombat/vllm-pdmux`（空 fork）。vLLM PR #65637（open）是 DBO 的 attention／FFN 交錯，不是 P/D。

---

## 4. 橫向查證

### 4.1 同卡跨 process PD 的共同前提

- **不開 MPS 時兩個 process 是時間切片，不會同時跑**。
  - NIXL [PR #2298](https://github.com/ai-dynamo/nixl/pull/2298)（2026-10-29 合併）實測：兩個 worker 共用一張 H20、不開 MPS 時傳輸延遲約 4.4 ms，開 MPS 則是 23–28 µs【文】。
  - 這是 GPUNETIO 後端的數字，但時間切片本身是一般 CUDA 行為。
- **MPS**：
  - 單使用者自己起 daemon 不需要 root，只要設 `CUDA_MPS_PIPE_DIRECTORY`／`CUDA_MPS_LOG_DIRECTORY`（[NVIDIA Common Tasks](https://docs.nvidia.com/deploy/mps/latest/appendix-common-tasks.html)）【文】；nano4 已實測【`README.md:78`】。
  - `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` 在 client 啟動時固定，只能比 daemon 的上限更緊【文】。
  - **MPS client 之間的 CUDA IPC**：目前版本的文件沒有明講，未查到。這會影響 nixl cuda_ipc 與 Mooncake intranode 在 MPS 下能不能用，要實跑確認。
- **記憶體**：
  - SGLang 的 KV 預算以「啟動當下還空著的記憶體」為基準（`srt/mem_cache/kv_cache_configurator.py:1990-2019`）【碼】，vLLM 啟動時也會檢查可用記憶體（`vllm/v1/worker/utils.py:841-855`）【碼】。兩者都要**先起 P、等它就緒再起 D**【推】。
  - 同卡兩個 process 各載一份權重；30B FP8 約 30 GB，兩份約 60 GB【推】。Dynamo 用 `--enable-memory-saver` 擠壓，但在 CUDA 13 上可能不能用（第 1 節 #6）。
- **libsmctrl × driver 13000**：
  - 上游與 Bullet 內附的版本會 abort【碼，PORT_SPEC】。
  - 兩個第三方 fork 補了 13.0 的 offset，但數值互相矛盾：`m-santh/libsmctrl` 是 `0x604`，DhyeyTr 是 `0x51c`【碼】。兩者都沒有 H200 上的驗證。
  - DuetServe 自述在 CUDA 13.0 上用 libsmctrl【文】，但修改沒有公開。

### 4.2 本次查到、與既有文件不一致的地方（這次只記錄，沒有改那些檔案）

第一點的 PR 狀態與 tag 內容已用 `gh` 複核；其餘三點是 subagent 讀碼或讀論文的回報，未複核。


- **pdmux 沿革**（`PORT_SPEC.md`）：
  - PR #10692 是 PoC，關閉未合併（`gh pr view`：state CLOSED、mergedAt null）【文，已複核】。
  - 真正落地的是 #11592，被 #12267 revert，再由 #12275 重新合併（mergedAt 2025-10-31，已複核）；最早出現在 v0.5.4.post2／v0.5.5（未複核）。
  - #43898 在 2026-10-30 合併，從 main 移除 pdmux（已複核）。v0.5.23 的 `python/sglang/srt/multiplex/` 仍有 `multiplexing_mixin.py`、`pdmux_context.py`，main 上這個目錄已經 404（已複核）。所以**已發布的 tag 都還有 pdmux**。
- **libsmctrl**（`PORT_SPEC.md`）：說它在 driver 13000 上「一定 abort」只適用上游與 Bullet 內附的版本，見 4.1。
- **NanoFlow**（`same-gpu-pd-survey.md` §1）：它有用 green ctx 切 SM（切的是 operator），所以「kernel 內重疊、不切 SM」不成立。
- **ConfluxServe**（`same-gpu-pd-survey.md`、`same-gpu-pd-eval-settings.md`）：全文 §6.1 用 green ctx 切 attention 的 SM，不是「沒提 SM 切分」【文，WebFetch 摘要】。
- **FluidPD、EcoServe**：都不是同卡切 SM，要歸到跨卡或時間多工。

---

## 5. 建議納入比較的對象

先排除三類：
- 沒有公開碼的；
- 原樣跑不起來、要大改的：Bullet、semi-PD、NanoFlow、MuxServe、Adrenaline、DistServe；
- 和現有臂重複的：MuxWise fork 的演算法就是 SGLang pdmux，`pd_prio` 已經涵蓋（PORT_SPEC 結論 1）。

剩下有代表性又跑得起來的，全是**跨卡 PD 在單卡上用兩個 process 模擬**這一型。它代表業界主流的 PD 做法（Dynamo、llm-d、AIBrix 底下都是這套）。

它和我們兩個臂的差別：
- `pd_prio_go` 是**單一 process、共用一份權重與 KV、整卡不切 SM**，靠 stream priority 讓 decode 先跑；
- 跨 process PD 是**兩份權重、兩個 KV pool、KV 要經 IPC 或 TCP 搬**，GPU 由時間切片（無 MPS）或 MPS 固定百分比分配；
- colocate（`mixed4096`）則是同一批裡混 prefill chunk 與 decode。

所以這個對照回答的是：「業界標準 PD 架構搬到單卡上，相對於 process 內解耦加 priority、相對於混批，代價與收益是多少」。

以下依「代表性 ÷ 工作量」排序：

### 第 1 名：SGLang 0.5.19 原生 PD，P、D 放同一張卡（工作量：小）

- **代表性**：
  - 它是 Dynamo、llm-d、HexGen-3 的 SGLang 路徑實際用到的 PD 實作。
  - 和我們的臂是**同一個引擎、同一個版本**，kernel、MoE config、CUDA graph 都相同。差異只剩「分 process＋KV 傳輸＋排程」，比較最乾淨。
- **跑法**：
  - 起兩個 server，都設 `CUDA_VISIBLE_DEVICES=0`：先起 `--disaggregation-mode prefill`，就緒後再起 `--disaggregation-mode decode`；前面加 `sglang_router` 的 `--pd-disaggregation`。
  - 兩邊 `--mem-fraction-static` 要壓到兩份權重加 KV 放得下。
  - 傳輸後端擇一：
    - `nixl`：有 Dynamo 同卡 CI 先例，但那是 SGLang 0.5.23【碼】；
    - `mooncake`：Mooncake 端設 `MC_INTRANODE_NVLINK=true`，SGLang 端設 `SGLANG_MOONCAKE_CUSTOM_MEM_POOL=INTRA_NODE_NVLINK`；KV pool 不能用 expandable_segments／VMM。這套組合在 0.5.19 上能不能用是【推】，看第 1 節 #7；
    - `mooncake_tcp`：只當退路，很慢。
  - 分兩個子臂：(a) 不開 MPS，時間切片；(b) 開使用者 MPS，P、D 各設 `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE`，比例在啟動時固定。
- **加分**：PD 模式支援 EAGLE3【碼】，可以和現有的 `+EAGLE3` 臂成對比較。
- **風險**（都是推論，要上 nano4 確認）：
  - nano4 的 0.5.19 環境有沒有裝 `nixl` 或 `mooncake-transfer-engine`；
  - MPS 下 cuda_ipc 能不能用；
  - 兩份 30B 權重吃掉的記憶體對 KV 容量的影響。最後這點本身就是同卡跨 process PD 的真實代價，應該照實記錄，不要繞過。

### 第 2 名：vLLM NixlConnector，P、D 放同一張卡（工作量：中）

- **代表性**：
  - vLLM 是另一個主流引擎；NixlConnector 是 vLLM 現在主推的 PD connector，Ray Serve、llm-d、AIBrix 都用它。
  - 它的官方測試腳本已經寫好「decode 疊到 prefill 的卡上」的邏輯：GPU 編號用 `% get_num_gpus` 繞回（`tests/v1/kv_connector/nixl_integration/run_accuracy_test.sh:218-230`）；需要的卡數超過實際卡數時，先等 prefill 就緒再起 decode（L275-284 的註解與 `wait_for_server`）【碼】。
- **跑法**：
  - 另建 vLLM v0.34.0＋nixl 環境；兩個 `vllm serve` 都設 `CUDA_VISIBLE_DEVICES=0`，`--kv-transfer-config` 用 NixlConnector，`--gpu-memory-utilization` 壓低、依序啟動，前面加 proxy。
  - 用 `UCX_PROTO_INFO=y` 確認走的是 cuda_ipc，不是 tcp；必要時用 `kv_buffer_device=cpu`。
  - 同樣分無 MPS 與 MPS 兩個子臂。
- **注意**：
  - 引擎不同，所以要同時跑一個 vLLM colocate（chunked prefill）臂，才能把「PD 架構的效果」和「引擎差異」分開。
  - PD 模式支援 EAGLE3／MTP【碼】。

### 第 3 名（選做）：TensorRT-LLM disaggregated serving，同一張卡（工作量：大）

- **代表性**：
  - 它是唯一同時有「單卡 disagg 官方 CI」「Qwen3MoE disagg」「FP8 block-scale 在 H100」「單卡 disagg＋Eagle3」四項直接證據的引擎【碼】。
  - 也是 NVIDIA 自家的最強基線。
- **跑法**：
  - 照 `tests/integration/defs/disaggregated/test_disaggregated_single_gpu.py` 的做法，context 與 generation 兩個 engine 放同一張卡，設 `UCX_TLS=^ib,gdr_copy`；也可以照 `test_disaggregated.py:1296-1305` 用 `trtllm-serve disaggregated` 起兩個 server 都在 `CUDA_VISIBLE_DEVICES=0`。
- **成本**：
  - 整套引擎另裝（torch 2.14、cuda-python ≥13、MPI），通常靠 NGC 容器。
  - nano4 有沒有 enroot／apptainer、驅動支不支援 CUDA 13 都未查到。
  - 而且同樣要配一個 TRT-LLM colocate 臂。
  - 建議在第 1、2 名跑完、確定有需要時再做。

### 不建議：同卡切 SM 的研究原型

能跑的只有 pdmux，已經是我們的基底。其他系統可以搬的是**策略**，不是系統本身；這些適合當我們自己 `pd_prio` 的變體，不是外部對照：
- DuetServe：不必要就不切；
- RAPID-Serve：overallocate，約等於整卡加 priority；
- ConfluxServe：decode 拿維持 90% 頻寬的最少 SM；
- semi-PD／Adrenaline：MPS 可重疊百分比。第 1 名的 MPS 子臂已經涵蓋這種切法。
