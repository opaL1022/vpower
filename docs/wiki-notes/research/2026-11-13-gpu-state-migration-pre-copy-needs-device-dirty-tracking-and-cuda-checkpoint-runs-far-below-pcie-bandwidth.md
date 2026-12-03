---
id: 2026-11-13-gpu-state-migration-pre-copy-needs-device-dirty-tracking-and-cuda-checkpoint-runs-far-below-pcie-bandwidth
problem: vm-final-per-sm-dvfs
role: 題目 B（GPU live migration）的前期調查；目前以 A 為主、B 當附錄，是否定案待使用者確認
updated: 2026-11-13
confidence: low（多數條目只到搜尋摘要等級）
---

> 主 session 抽查（2026-11-13）：cuda-checkpoint README 的 driver 版本與限制（550 起、580 起 GPU migration、不支援 UVM 與 cuMemExportToShareableHandle IPC）與本文一致；PhoenixOS 確認為 SOSP'25（arXiv 2405.12079），摘要未給 downtime 數字；CRIUgpu（arXiv 2502.16631）確認存在。本文引用的 PhOS downtime、CRIUgpu H100/A100 時間等正文數字未經主 session 驗證。

# GPU 狀態遷移：現有做法與加速方向（前期調查）

說明：以下只列有實際抓到內容的來源。標「搜尋摘要」的只看到搜尋結果摘要，沒讀全文。沒有標 regime 的數字是查不到 regime。

## 1. 總表

| 做法 | 層級 | 搬什麼 | 是否 live（downtime 量級） | 成熟度 | 硬體需求 | 來源 |
|---|---|---|---|---|---|---|
| VFIO migration uAPI v2 + QEMU | VM/裝置 | 裝置內部狀態（由 vendor driver 決定），加上 DMA 髒頁 | 是。pre-copy 加 stop-and-copy。QEMU 不支援 post-copy | 上游 kernel/QEMU。能不能用取決於 vendor 的 vfio-pci variant driver | 要有實作 migration 的 variant driver，例如 mlx5（NIC） | https://qemu.readthedocs.io/en/master/devel/migration/vfio.html |
| NVIDIA vGPU live migration | VM/裝置 | vGPU 裝置狀態加 framebuffer | 是，官方寫「without guest downtime」。具體 downtime 數字沒查到 | 商用，需授權 | 見第 2 節 | https://docs.nvidia.com/ai-enterprise/release-8/latest/infra-software/vgpu/features/live-migration.html |
| Microsoft GPU-P（WDDM 3.2） | VM/裝置 | VF 的 VRAM 髒頁加 immutable/mutable 裝置狀態 | 是。設計目標是暫停時間低於 750 ms | 文件化 DDI，需要 vendor driver 實作 | SR-IOV GPU，driver 須支援 dirty bit tracking | https://learn.microsoft.com/en-us/windows-hardware/drivers/display/live-migration-on-gpup-devices |
| Intel Xe VF migration（vfio/xe） | VM/裝置 | MMIO、GGTT、GuC、VRAM（PF 控制） | v7 不提供 PRE_COPY，所以不是 pre-copy。合入狀態未確認 | kernel patch series（2025-11 的 v7） | Intel SR-IOV GPU（PTL/BMG） | https://lwn.net/Articles/1041669 （搜尋摘要） |
| rCUDA migration、mrCUDA | API remoting | 記錄的 API 呼叫加 GPU 資料 | rCUDA 是 stop 式。mrCUDA 是遠端遷到本地 GPU 的單向遷移 | 學術原型 | 多台機器，rCUDA 用 InfiniBand | https://riunet.upv.es/bitstream/10251/157203/3/Prades%3bSilla%20-%20GPU-Job%20Migration%3a%20The%20rCUDA%20Case.pdf （搜尋摘要） |
| gVirtuS | API remoting | 沒查到遷移功能 | 否（未確認） | 開源 remoting 框架 | 無 | 搜尋摘要未提供一手 URL |
| Cricket（RWTH） | API remoting | CUDA 狀態，支援 checkpoint/restart | 否，checkpoint/restart | 開源 | 無 | https://github.com/RWTH-ACS/cricket （搜尋摘要） |
| CRAC | 行程 | 應用與 CUDA 輔助程式分離，只 checkpoint 應用側 | 否，checkpoint/restart。摘要說 overhead 約 1% 以下 | 開源（SC20） | 無 | https://arxiv.org/abs/2008.10596 |
| Singularity（Microsoft） | API remoting（device proxy） | CPU 狀態加 GPU 張量。device proxy 重放狀態變更呼叫 | 否，stop 式。論文寫遷移或 resize 延遲為「數十秒」 | 論文，內部系統 | 大規模 GPU 叢集 | https://arxiv.org/abs/2202.07848 |
| PhoenixOS（PhOS，SOSP'25） | OS 層 | GPU 緩衝區加 CPU 狀態 | 是。soft CoW、soft recopy、pre-copy 式。見第 2 節 | 論文，開源 | A800 加 100 Gbps RDMA（論文環境） | https://arxiv.org/abs/2405.12079 、 https://github.com/SJTU-IPADS/PhoenixOS |
| GCR（FAST'26） | OS 層 | 同上，含增量 checkpoint | 否，是 C/R | 論文 | 測試環境頁面未載明 | https://www.usenix.org/conference/fast26/presentation/zeng |
| cuda-checkpoint + CRIU | 行程 | 整個 process，GPU 記憶體先搬到 host | 否，stop 式 | NVIDIA 官方工具 | NVIDIA driver 550 以上 | https://github.com/NVIDIA/cuda-checkpoint |
| CRIUgpu | 行程/容器 | CUDA（用 cuda-checkpoint）或 ROCm（用 KFD） | 否。論文未評估 live、pre-copy、增量 | 已進上游 CRIU 4.0 | 見第 2 節 | https://arxiv.org/abs/2502.16631 |
| AMD CRIU amdgpu plugin | 行程 | 透過 KFD ioctl 存 VRAM、queue 等 | 否 | 開源（plugins/amdgpu） | amdgpu/amdkfd driver | https://github.com/RadeonOpenCompute/criu/tree/criu-dev/plugins/amdgpu （搜尋摘要） |
| NVIDIA Dynamo Snapshot（K8s） | 容器 | cuda-checkpoint + CRIU 的 pod 快照 | 否。暖啟動約 10 秒 | 官方文件 | driver 580 以上 | https://developer.nvidia.com/blog/nvidia-dynamo-snapshot-fast-startup-for-inference-workloads-on-kubernetes/ |
| Llumnix（OSDI'24） | 應用（LLM serving） | KV cache blocks | 是。downtime 約 20–30 ms（A10） | 論文，開源 | 多 GPU | https://www.usenix.org/conference/osdi24/presentation/sun-biao |
| ServerlessLLM（OSDI'24） | 應用（LLM serving） | 只搬 prompt tokens，目的端重算 | 是。數字只有二手：從數十秒降到 1 秒以下 | 論文，開源 | 多機 | https://www.usenix.org/conference/osdi24/presentation/fu （搜尋摘要） |

## 2. 各層要點

### 2.1 VM/裝置層

**VFIO 狀態機與 dirty tracking**（來源：QEMU master 的 `vfio.html` 文件）
- 狀態依序是 `_PRE_COPY`、`_PRE_COPY_P2P`（P2P 靜止）、`_STOP_COPY`，目的端是 `_RESUMING`、`_RUNNING_P2P`、`_RUNNING`。
- 髒頁追蹤有兩條路。一是裝置自己記錄 DMA（device dirty tracking）。二是 IOMMU。
- 文件寫「目前沒有 IOMMU 對 dirty tracking 的支援」。兩者都沒有時 QEMU 把全部頁面標髒。
- 開了 vIOMMU 加 device dirty tracking 時，migration 會被擋。
- 多個 VFIO 裝置要全部支援 P2P migration 才可遷移。
- QEMU 的 VFIO 文件寫「Postcopy migration is currently not supported for VFIO devices」。
- 文件沒有列出具體裝置型號。我只確認 mlx5 這類 NIC 有 variant driver，GPU 是否通用未確認。
- 注意：VMware 部落格（搜尋摘要）說新的 Intel/AMD 平台可用 IOMMU dirty bits 找 framebuffer 髒頁。這和 QEMU 文件「目前沒有 IOMMU 支援」說法不一致，可能是 kernel 與 QEMU 版本差異，未釐清。

**NVIDIA vGPU 限制**（來源：上表 NVIDIA live-migration 頁，已讀全文）
- 平台：RHEL KVM 10.0／9.6／9.4、Ubuntu 24.04 KVM、VMware vSphere 9／8。
- 限制：80 GB PCIe 與 94 GB NVL 之間不可遷移。H200／H800／H100 之間不可遷移。RHEL 10 與 RHEL 9.4 之間不可遷移。
- 該頁沒說明搬了什麼，也沒說明 pre-copy 行為。
- 其他來源（搜尋摘要）：Red Hat 文件說兩端 vGPU driver 版本不同會失敗，post-copy 在 vGPU VM 上不受支援。NVIDIA 使用者指南說負載重的 VM 可能超過預設最大 downtime。
- 一個 NVIDIA 論壇串（搜尋摘要）顯示 vGPU migration 在 550.90.05、QEMU 9.1.1 下出現錯誤。成因未確認。

**Microsoft GPU-P**（來源：Microsoft Learn 上表網址，已讀全文）
- 先把 VF 的 VRAM 髒頁一輪輪傳出去，最後暫停 VM 傳剩餘髒頁加 mutable state。
- 前提是 driver 要支援 dirty bit tracking。VRAM 髒頁由 GPU/driver 提供 bitmap，而不是靠 CPU 側的 page table。
- 該頁也提到 MSI-X 中斷位址要虛擬化。

**AMD／Intel**
- AMD 的 amdgpu plugin 屬於行程層，見 2.3。
- Intel：只確認 vfio/xe patch series 存在。
- AMD MxGPU 的 VM 遷移：沒查到，未確認。

### 2.2 API 攔截／remoting 層

- rCUDA 和 mrCUDA 的存在已確認（見總表）。內容只讀到搜尋摘要。
- mrCUDA 是重放記錄的呼叫，再把資料從遠端 GPU 複製到本地 GPU。
- **Cricket**：存在，RWTH-ACS。經 ONC RPC 隔離 CUDA 應用，支援 checkpoint/restart。CRIUgpu 論文指它的 overhead 隨訓練 epoch 增長。CRIUgpu 論文沒有給確切數字。
- **CRAC**：存在，Twinkle Jain 與 Gene Cooperman，SC20。把 CUDA 呼叫的部分放進同一個 process 但不 checkpoint。
- **Singularity**：存在。device proxy 加 API 日誌重放加分散式 barrier。
  - 我用 pdftotext 讀到：只複製實際分配的 GPU 記憶體（allocator 攔截）、跨 worker 去重、對 CRIU 影像做 content-hash dedup、GPU 記憶體用 checksum-based dynamic dedup、checkpoint 在 mini-batch 結束時用 barrier 取得（延遲數秒）。
  - 具體遷移時間表的數字我沒有逐項抽出，只確認摘要「數十秒」。
- **gVirtuS**：存在（搜尋摘要），但沒找到遷移功能的證據。
- 「PhoenixOS」不是 remoting，是 OS 層。已移到 2.3。

### 2.3 行程／容器層

**cuda-checkpoint**（來源：GitHub README，已讀）
- driver 550 以上才有。570 加入 NVML 與 CRIU 4.0 整合，580 起 README 提到 GPU migration（只有 demo，沒有說明條件），595 加 ARM，610 加 IPC。
- 流程：鎖 CUDA API、等已提交的工作完成、把 device memory 複製到 host、釋放 GPU。
- 限制：不支援 UVM 記憶體，不支援 `cuMemExportToShareableHandle` 建立的 IPC 記憶體。出錯時工具不會保證 process 還能用。
- NVIDIA driver API 文件（搜尋摘要）說可用 GPU UUID 配對把舊 GPU 重新映射到新 GPU，目標 GPU 要有足夠記憶體且同晶片類型。第三方部落格說 UUID 要相同，兩者矛盾，未驗證。

**CRIUgpu**（來源：arXiv HTML，已讀）
- 環境：NVIDIA driver 565.57.01、CUDA 12.7、CRIU 4.0。AMD 為 ROCm 5.6。
- 數字：H100 PCIe 80GB，Llama 3.1 8B（GPU 記憶體 54 GB，checkpoint 55.89 GB），checkpoint 77.40 s，restore 38.83 s。A100 SXM4 80GB 同模型為 146.43 s／98.91 s。
- 多卡 GPT-2 Small 的 checkpoint 時間近線性隨 GPU 數增加。
- 限制：只支援單機多卡。cuda-checkpoint 當時不支援 NCCL，多節點需等 driver 更新。還原時需要相同 GPU 型號與順序。
- 論文說 sharding、壓縮、非同步與增量是互補方向，沒有評估。
- 這些數字等於約 0.7 GB/s（55.89 GB 除以 77.40 s）的 checkpoint 速率，距離 PCIe 或 NVMe 理論頻寬很遠。這是我的換算，不是論文原話。

**AMD amdgpu plugin**
- 搜尋摘要：2021 年 RFC 指 VRAM dump 很慢，沒有多 process 與 SVM 支援。現況未確認，要讀 repo README。

**Kubernetes**
- NVIDIA Dynamo Snapshot（搜尋摘要）用 cuda-checkpoint + CRIU，由 privileged DaemonSet 協調。需要 driver 580 以上，多 GPU 快照要 590 以上。
- 限制：不能 checkpoint 活躍的 TCP 連線。跨節點還原需要共享儲存。
- 文件寫冷啟動約 1 分鐘，暖還原約 10 秒。regime 未載明。
- 他們指出 CRIU 與 cuda-checkpoint 沒有跑到理論速度，並用 KV cache unmap 縮小 checkpoint、用 AIO 與平行 memfd restore 加速。有些 CRIU 優化還沒進上游。
- K8s 原生 kubelet checkpoint API 對 GPU 的支援：未確認。

**PhoenixOS**（來源：arXiv HTML，讀了前 100000 字元）
- 環境：8 張 A800 80GB，100 Gbps RDMA，CUDA 11.3。
- 追蹤髒頁：對每個 kernel，把 launch 參數裡的指標比對已分配緩衝區，標記可寫的緩衝區為髒。再在 PTX 層插入位址範圍檢查來驗證，猜錯時退回 stop-the-world。
- 限制：以緩衝區為粒度，會過度標記。驗證器造成 1–12% 變慢。
- 結果：Llama2-13B 訓練的 live migration downtime，引言寫 9.8 s 降到 2.3 s，8.1 節寫 3.3 s 對 Singularity 的 10.2 s。論文內部不一致，引用時要小心。
- 使用 GPUDirect RDMA 直接傳到目標 GPU。
- 冷啟動：Llama2-13B inference 為 622 ms。這是論文自報。

**GCR**（FAST'26）
- 增量 checkpoint 用 CPU 上的 shadow execution 找髒緩衝區。
- 自報結果：checkpoint 延遲比 cuda-ckpt 低 72.1%，比 PhOS 低 63.6%。restore 比 cuda-ckpt 低 54.2%，比 PhOS 低 87.1%。增量使 checkpoint 大小降 86.6%。
- 頁面沒有說明測試硬體，所以這些數字無法標 regime。

### 2.4 應用層

- **Llumnix**（來源：arXiv HTML，讀了前 100000 字元）
  - KV cache 是 append-only，所以不需要髒頁追蹤。多階段複製，每階段只複製上一階段新產生的 blocks，最後只需一個 iteration 的停頓。
  - 環境：A10 24GB，每台 VM 四張，PCIe 4.0，VM 間 64 Gb/s，LLaMA-7B（1 GPU）與 LLaMA-30B（4 GPU，TP）。
  - downtime 約 20–30 ms，不隨序列長度成長。對比重算 8k 序列的 LLaMA-30B 要 3.5 s。
  - 傳輸用 Gloo，以 CPU 中轉，不是 RDMA。
- **ServerlessLLM**：只搬 token，目的端重算 KV。取捨是用重算換傳輸。具體數字沒讀到一手內容。
- 訓練：Singularity 屬於透明式。彈性訓練（DeepSpeed、PyTorch Elastic）則需要從 checkpoint 重啟並更改 world size。Singularity 論文對此有討論。
- **取捨**：應用層只搬必要狀態，所以遠快於通用遷移。代價是要改框架或應用，而且只對該類應用有效。通用方案的優點是對任何 CUDA 程式透明。

## 3. 瓶頸分析（一次遷移時間花在哪）

以下依有證據的部分排序，推論處已標明。

1. **GPU 記憶體量本身**。CRIUgpu 的 checkpoint 中 GPU 記憶體占 96–97%。時間隨 VRAM 大小成長。
2. **cuda-checkpoint 的實際吞吐遠低於硬體極限**。見 2.3 的換算（約 0.7 GB/s）。Dynamo 文件也承認未達到 SOL。這表示瓶頸在軟體路徑（序列化、先經 host、檔案 I/O），不是 PCIe 頻寬本身。後者是推論。
3. **CPU 記憶體與儲存 I/O**。cuda-checkpoint 先把 device memory 搬到 host，再由 CRIU 寫出。
4. **網路**。跨機時 VRAM 要走網路。PhOS 用 100 Gbps RDMA。Llumnix 用 64 Gb/s 的 VM 網路加 Gloo/CPU 中轉。
5. **GPU 狀態重建**。重放 API 日誌（Singularity、rCUDA 類）要重建 context 與 handle。PhOS 因此做了 execution context pool 來預先準備 context。
6. **等待已提交的 GPU 工作完成**（cuda-checkpoint 會等），以及 Singularity 的 barrier 要等 mini-batch 結束。
7. **髒頁追蹤本身**。PhOS 驗證器 1–12%，GCR 宣稱小於 1%。

具體各階段占比的實測拆分：沒查到，未確認。

## 4. 加速方法（依證據強度排序）

1. **Pre-copy 加髒頁追蹤（VRAM）**。證據最強：Microsoft GPU-P 設計文件、VFIO 文件，以及 PhOS 的實測（Llama2-13B 訓練 downtime 3.3 s 對 Singularity 10.2 s，A800，100 Gbps RDMA）。前提：要有追蹤方式。VFIO 靠裝置自己記錄，PhOS 靠軟體推測加驗證。
2. **App-aware 增量（append-only 結構）**。Llumnix 的 KV cache 以 20–30 ms downtime 遷移（A10、64 Gb/s）。前提：資料是 append-only。
3. **只搬實際分配／存活的記憶體（allocator-aware）**。Singularity 論文確認攔截記憶體分配以縮小 checkpoint。Dynamo 文件說 KV cache unmap 使 checkpoint 大幅縮小，但沒有標 regime。前提：能控制 allocator，例如 CUDA VMM。
4. **增量 checkpoint**。GCR 宣稱縮小 86.6% 大小、43.8% 延遲（測試硬體未載明）。CRIUgpu 論文把它列為尚未做的互補方向。
5. **GPUDirect RDMA 直傳 GPU**。PhOS 有用，但論文沒有單獨量出這項的貢獻（我看到的範圍內）。前提：RDMA NIC 與 GDR 支援。
6. **去重**。Singularity 有做 CRIU 影像 content-hash 去重與跨 worker 去重。「目的端已有相同模型權重就不傳」：我沒找到專門做這件事的遷移論文。ServerlessLLM 的 checkpoint 載入局部性概念相近，但不是遷移時去重。
7. **壓縮**。NVIDIA nvCOMP 部落格（廠商數字）：ZSTD 與 gANS 對 checkpoint 約 1.14–1.18x，只在儲存慢時划算。吞吐數字兩個版本不一致（約 200 與 530 GB/s）。CRIU-LZ4（EuroMLSys'26，搜尋摘要）：快照縮小最多 6x，restore 延遲比重新初始化推論引擎低 46–59%。前提：資料可壓縮，權重通常壓縮率低。
8. **Lazy／on-demand restore（類 post-copy）**。PhOS 有實作 soft on-demand restore。VFIO 與 vGPU 官方都不支援 post-copy。DREAM（ICS 2025，搜尋摘要）處理 GPU 應用的 on-demand 頁面遷移，不是 VM 遷移。
9. **重算取代傳輸**。ServerlessLLM 的 token-based 遷移。Llumnix 則證明對長序列，重算比複製慢。這是取捨，取決於序列長度與重算成本。
10. **傳輸與執行重疊**。Llumnix（KV 複製與解碼重疊，源端 decode 變慢最多 1%）和 PhOS 的 soft CoW 都屬此類。
11. **Context 預建**。PhOS 的 context pool 縮短冷啟動，自報 Llama2-13B 推論為 622 ms。代價是 IPC 在正常執行時最多 9% 的額外開銷。

## 5. 對課程 final project 的可行性

我沒有查到可以確認單張消費級 GPU 是否能用 cuda-checkpoint 的官方說明，所以以下標「待驗證」。

**做得出來（只需 1–2 張 NVIDIA GPU，不需 vGPU 授權）：**
- **cuda-checkpoint + CRIU 的 checkpoint／restore 實測**。需要 driver 550 以上，建議 570 以上（CRIU 4.0 整合）。CRIU 要 4.0 以上。要測 GPU 間遷移需 driver 580 以上，且需先驗證。
  - 一張卡也能做：同機 checkpoint 後在另一張 GPU 上還原（需兩張卡，且 README 沒寫還原到不同 GPU 的條件，要實測）。
  - 可量：checkpoint／restore 時間對 VRAM 大小、與理論 PCIe 頻寬的差距。
- **Pre-copy 的簡化模型**：自己用 LD_PRELOAD 或 CUDA hook 做緩衝區粒度的髒頁追蹤，模仿 PhOS 的想法。難度高，但單機可做。
- **LLM KV cache 遷移**：用 vLLM 加 Llumnix 的開源實作（github.com/AlibabaPAI/llumnix，來自搜尋摘要，未驗證現況）。兩張卡就能做 intra-node 版本。可量化 downtime 對序列長度，並和重算比較。
- **壓縮、增量、去重的效果量測**：對實際 checkpoint 檔做離線實驗，不需特殊硬體。
- **AMD**：只有在你有 AMD GPU 時才可行。

**做不了或很難：**
- **NVIDIA vGPU live migration**：需要 vGPU 授權、支援的資料中心 GPU 與支援的 hypervisor（RHEL／Ubuntu KVM 或 vSphere）。消費級卡不支援（我沒找到一手確認，但官方列的是資料中心 GPU 平台）。
- **VFIO GPU migration（自寫 variant driver）**：需要有 SR-IOV 與 vendor 韌體支援的 GPU。一般 GPU 沒有。
- **GPUDirect RDMA 跨機實驗**：需要兩台機器加 RDMA NIC。
- **多節點 NCCL 訓練遷移**：cuda-checkpoint 當時不支援，見 CRIUgpu 限制。

## 6. 未確認／查不到

- vGPU live migration 的實測 downtime 數字與 NVIDIA 實際遷移了哪些狀態。
- NVIDIA vGPU 支援哪些具體 GPU 型號（要看 Support Matrix）。
- VMware 部落格說的 IOMMU dirty bits 對 GPU framebuffer 是否與 QEMU/Linux 路徑一致。
- Intel vfio/xe 是否已合入主線、哪個 kernel 版本。
- AMD amdgpu plugin 現況（2021 的限制是否已解）。AMD MxGPU 的遷移。
- cuda-checkpoint 在消費級 GeForce 上是否可用、跨 GPU 還原的具體條件。UUID 重映射與「UUID 需相同」兩種說法矛盾。
- gVirtuS 是否有遷移功能。rCUDA 遷移是否仍有維護。
- Singularity 的具體遷移時間表數字（只確認摘要「數十秒」）。
- ServerlessLLM 的具體數字（只有二手）。GCR 的測試硬體。
- PhOS 論文後 14781 字元沒讀，其中可能有更多限制說明。
- K8s 原生 kubelet checkpoint 對 GPU 的支援。
- 「目的端已有相同權重就不傳」類的專門遷移論文：沒找到。
- 各階段耗時占比的實測拆分。
- Llumnix 倉庫與 PhOS 倉庫的目前維護狀態與可用版本。
