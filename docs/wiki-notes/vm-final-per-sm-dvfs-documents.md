---
problem: vm-final-per-sm-dvfs
aliases: [vm-final-per-sm-dvfs-documents, vpower-documents]
updated: 2026-12-08
confidence: high
---

> [!warning] **本頁是文件導航入口，不是結論。** 只負責「哪份文件在哪裡」，摘要寫在 [[vm-final-per-sm-dvfs]] 的文件表。點進去之前先看該頁有沒有 `> [!superseded]`。

# vm-final-per-sm-dvfs（vPower）文件導航

原始資料、程式與逐 job 輸出都在私有 GitHub repo `opaL1022/vpower`，這裡只放結論頁。

## 同卡 PD 分離（2026-11-23 起，現行主線；2026-12-01 新增前四條）
- [[2026-11-23-same-gpu-pd-papers-split-into-three-slo-camps-and-none-models-l2-power-or-tunes-chunked-prefill-per-slo]]
- [[2026-11-23-same-gpu-pd-scoreboard-v1-is-frozen-and-the-architecture-plan-runs-a0-to-a5-with-dsm-and-tma-last]]
- [[2026-11-23-on-h200-mixed-batches-get-almost-no-free-prefill-tokens-so-decode-led-layer-skewed-mixing-a2-has-no-room-on-qwen3-30b-or-8b]]
- [[2026-12-01-on-one-h200-colocate-mixed-chunk-with-eagle3-wins-throughput-slos-while-same-gpu-pd-wins-every-tail-latency-slo-and-the-gap-is-latency-allocation-not-capacity]]
- [[2026-12-01-the-public-muxwise-code-is-sglang-pdmux-and-on-one-h200-it-loses-to-colocate-and-to-our-pd-while-the-papers-gain-depends-on-a-chunked-prefill-baseline]]
- [[2026-12-01-ported-to-llama-cpp-on-an-amd-apu-same-gpu-pd-wins-decode-heavy-and-p99-tbt-but-loses-prefill-heavy-goodput-by-half-because-decode-steals-shared-dram-bandwidth]]
- [[2026-12-01-a4-tma-multicast-weight-tile-sharing-saves-dram-bytes-only-when-decode-is-held-to-prefill-pace-so-it-equals-mixed-batching-and-a4-and-a5b-are-closed]]
- D3 創新點查證：[[2026-12-01-prefill-cuda-graph-is-common-and-muxwise-explicitly-dismissed-it-so-only-the-concurrent-two-graph-path-and-eagle3-on-same-gpu-pd-are-unseen-while-the-three-traps-and-the-baseline-critique-are-already-documented]]
- E3／E7／E8 補實驗（nano4，12-01 晚）：[[2026-12-01-same-job-rerun-confirms-muxwise-loses-all-four-workloads-the-at-99-percent-pd-wins-in-c-and-d-were-grid-and-threshold-artifacts-and-eager-prefill-leaves-the-moe-gpu-idle-two-thirds-of-the-time]]
- [[2026-11-24-same-gpu-pd-on-h200-beats-colocate-only-for-long-prompts-or-tbt-tail-slos-and-the-two-spend-about-the-same-energy-per-request]]（同卡 PD 收斂結論，11-24；FINAL v3 之前的版本，仍保留）
- Nexus 與我們的做法比較（12-08）：[[2026-12-08-nexus-partitions-sms-and-tunes-the-ratio-while-we-share-the-whole-gpu-with-priority-and-add-eagle3-so-the-two-are-not-comparable-on-throughput]]
- 負載缺口與 E9 補實驗（12-08）：[[2026-12-08-the-h200-workloads-use-fixed-lengths-so-sjf-and-adaptive-chunk-were-validated-on-only-one-mixed-load-and-e9-adds-a-nexus-like-distribution]]
- 團隊待辦與截止日：[[2026-12-01-team-todo-freeze-experiments-by-12-15-slides-before-12-22-video-and-git-by-12-24]]
- 報告架構草案（T1，12-02）：[[2026-12-02-talk-outline-frame-prefill-and-decode-as-two-tenants-sharing-one-gpu-show-that-sm-partitioning-cannot-isolate-the-memory-system-then-introduce-work-conserving-priority]]
- 參考文獻清單（12-02）：[[2026-12-02-vpower-reading-list-every-paper-we-cited-grouped-by-same-gpu-pd-gpu-sharing-power-isolation-and-serving-baselines]]
- 通用頁：[[sglang-mixed-prefill-decode-batches-call-fa3-without-scheduler-metadata-so-a-big-split-kv-combine-kernel-appears-for-mid-size-chunks]]

## 分 SM 調頻模擬器（2026-11-01～11-23，已被取代）
- [[2026-11-23-the-per-sm-dvfs-simulator-failed-all-three-preregistered-gates-and-its-exploratory-step-4-shows-independent-clocks-gain-a-median-of-zero-over-shared-clock-dvfs]]

## 切開 SM 不等於隔離（2026-10-29～11-01，已被取代）
- [[2026-11-23-sm-partitioning-does-not-isolate-power-and-a-shared-plus-borrowable-power-share-is-the-most-balanced-semantics-on-one-h200]]

## 全部時期
- [[2026-11-23-vpower-ledger-every-job-from-m0-to-pd-m4-with-the-conclusions-that-were-later-corrected]]

## 研究階段（2026-11-13）
- [[2026-11-13-per-sm-dvfs-beats-gpu-live-migration-as-a-final-project-because-real-hardware-cannot-do-it-and-a-virtual-dvfs-shim-already-exists]]
- [[2026-11-13-emulate-per-sm-dvfs-with-spatial-partitioning-plus-sensitivity-stretch-and-model-power-with-v-squared-f]]
- [[2026-11-13-gpu-capp-and-ssaga-supply-the-dvfs-control-and-sensitivity-recipe-while-muxwise-supplies-the-real-gpu-sm-partition-mechanism]]
- [[2026-11-13-gpu-state-migration-pre-copy-needs-device-dirty-tracking-and-cuda-checkpoint-runs-far-below-pcie-bandwidth]]
- [[2026-11-13-per-sm-dvfs-literature-only-simulators-do-per-partition-voltage-and-real-hardware-work-scales-the-whole-gpu]]

2026-12-08 從 wiki 改寫前的歷史補回 12-01～12-03 的筆記。
