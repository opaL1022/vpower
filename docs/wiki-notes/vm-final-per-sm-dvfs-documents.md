---
problem: vm-final-per-sm-dvfs
aliases: [vm-final-per-sm-dvfs-documents, vpower-documents]
updated: 2026-11-23
confidence: high
---

> [!warning] **本頁是文件導航入口，不是結論。** 只負責「哪份文件在哪裡」，摘要寫在 [[vm-final-per-sm-dvfs]] 的文件表。點進去之前先看該頁有沒有 `> [!superseded]`。

# vm-final-per-sm-dvfs（vPower）文件導航

原始資料、程式與逐 job 輸出都在私有 GitHub repo `opaL1022/vpower`，這裡只放結論頁。

## 同卡 PD 分離（2026-11-23 起，現行主線）
- [[2026-11-23-same-gpu-pd-papers-split-into-three-slo-camps-and-none-models-l2-power-or-tunes-chunked-prefill-per-slo]]
- [[2026-11-23-same-gpu-pd-scoreboard-v1-is-frozen-and-the-architecture-plan-runs-a0-to-a5-with-dsm-and-tma-last]]
- [[2026-11-23-on-h200-mixed-batches-get-almost-no-free-prefill-tokens-so-decode-led-layer-skewed-mixing-a2-has-no-room-on-qwen3-30b-or-8b]]
- 通用頁：[[sglang-mixed-prefill-decode-batches-call-fa3-without-scheduler-metadata-so-a-big-split-kv-combine-kernel-appears-for-mid-size-chunks]]

## 分 SM 調頻模擬器（閘門紀錄 2026-11-01、步驟 4 更正 2026-11-23；已擱下）
- [[2026-11-23-the-per-sm-dvfs-simulator-failed-all-three-preregistered-gates-and-its-exploratory-step-4-shows-independent-clocks-gain-a-median-of-zero-over-shared-clock-dvfs]]

## 切開 SM 不等於隔離（2026-10-29～11-01，已擱下）
- [[2026-11-23-sm-partitioning-does-not-isolate-power-and-a-shared-plus-borrowable-power-share-is-the-most-balanced-semantics-on-one-h200]]

## 全部時期
- [[2026-11-23-vpower-ledger-every-job-from-m0-to-pd-m4-with-the-conclusions-that-were-later-corrected]]
- [[2026-11-24-same-gpu-pd-on-h200-beats-colocate-only-for-long-prompts-or-tbt-tail-slos-and-the-two-spend-about-the-same-energy-per-request]]（同卡 PD 收斂結論）

## 研究階段（2026-11-13）
- [[2026-11-13-per-sm-dvfs-beats-gpu-live-migration-as-a-final-project-because-real-hardware-cannot-do-it-and-a-virtual-dvfs-shim-already-exists]]
- [[2026-11-13-emulate-per-sm-dvfs-with-spatial-partitioning-plus-sensitivity-stretch-and-model-power-with-v-squared-f]]
- [[2026-11-13-gpu-capp-and-ssaga-supply-the-dvfs-control-and-sensitivity-recipe-while-muxwise-supplies-the-real-gpu-sm-partition-mechanism]]
- [[2026-11-13-gpu-state-migration-pre-copy-needs-device-dirty-tracking-and-cuda-checkpoint-runs-far-below-pcie-bandwidth]]
- [[2026-11-13-per-sm-dvfs-literature-only-simulators-do-per-partition-voltage-and-real-hardware-work-scales-the-whole-gpu]]
