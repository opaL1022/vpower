# 預先登記：換 prefill MoE 的 shared memory 佔用，能不能讓 decode block 同時駐留（2026-12-27，尚未投遞）

程式：`src/pd/smemfit.py`、`src/pd/smemfit_an.py`、`jobs/smemfit.job.sh`（新檔）；`src/pd/bwattr_k.cu` 不改。
不改任何 kernel，只換 prefill `fused_moe` 的 Triton 設定。decode 的設定不動。

## 既有事實（0 SU，來自 `results/bwattr/ba0_991230/ncuparse.out`）

- 每 block 的 shared memory ＝ `num_stages × BLOCK_K × (BLOCK_M + BLOCK_N)`，和 ncu 的 72／54／30 KB 三點全部吻合。
- 現行 prefill MoE 是 72 KB，每 SM 3 個，約剩 11 KB；decode MoE 要 54 KB（bs32 的 up 是 30 KB），放不下。
- prefill MoE 佔 prefill 層時間 49%（2048）／40%（8192）。DeepGEMM（197～211 KB）與 FA3（163 KB）每 SM 只放 1 個，這次不動。

## 臂

| 設定 | BLOCK_M／BLOCK_N／stages | 每 block | 每 SM | 剩餘 | 角色 |
|--|--|--:|--:|--:|--|
| C72 | 64／128／3 | 72 KB | 3 | 11 KB | 現行（對照） |
| C48 | 64／128／2 | 48 KB | 4 | 35 KB | 單純縮小；預測空位被 prefill 自己填滿 |
| C96 | 64／128／4 | 96 KB | 2 | 35 KB | 對照：也只放 2 個，但 54 KB 放不下 |
| C80a | 64／256／2 | 80 KB | 2 | 67 KB | decode MoE 放得下 |
| C80b | 64／64／5 | 80 KB | 2 | 67 KB | 同上，tile 小、pipeline 深 |
| C80c | 32／128／4 | 80 KB | 2 | 67 KB | 同上，BLOCK_M 小 |

prefill T＝2048／8192，decode bs＝32／128，3 個 rep，順序隨機，每 8 臂插一次 decode 單跑。
另跑 C72 的 duty pacing（0.85／0.70／0.55）當「不用改設定就有的做法」。

## 閘門（不過就停）

1. 每個設定的輸出和 C72 比，相對誤差 < 5e-3，而且沒有 NaN。
2. ncu：至少一個 C80 設定，在 prefill block 放滿後，shared memory、暫存器、warp 三者都還容得下 decode MoE block。不過就 exit 7，不跑主實驗。
3. 有 0x88（硬體降速或煞車）就停。

## 指標與判準

- T_v＝decode 層速率 ÷ 同 rep 的 decode 單跑。T_l＝prefill 層速率 ÷ 同 rep 的 **C72** 單跑（設定本身變慢會被扣到）。J＝T_v＋T_l。
- **值得跑 serving**：同一個 C80 設定要同時滿足
  - 4 格（T × bs）裡至少 3 格，每個 rep 的 J 都比 C72 高 0.02 以上；
  - 沒有任何一格每個 rep 都低 0.02 以上；
  - 至少 3 格，在相同 T_v 下，T_l 比 duty 曲線高 0.02 以上（每個 rep）。超出曲線範圍不算贏。
- **機制成立**：decode MoE 完全落在 prefill MoE 期間時的損失，C80 比 C72 和 C96 都少 20% 以上。
  只贏 C72、不贏 C96，代表好處來自「prefill block 變少」，不是「decode 放得下」。
- 功耗：每臂記錄平均功率、時脈、`sw_power_cap` 比例與焦耳數。判決用原始值，時脈只用來解釋。

## 已知限制

- 連續滿載的單層 microbench，功耗封頂比 serving 嚴重；不推 serving 的絕對收益。
- decode attention 是 FA3 page 1，不是 serving 的 v3／v6。
- decode 路由是合成的（真實 dump 在別的帳號），tile 數約 140，真實約 185；所以不和 991230 的絕對值互比。
- `clocks.sm` 在有 tensor 工作時約高估 9%。

## 預算

billing 2（2 CPU、1 GPU）⇒ 10 SU／小時。預期約 10 分鐘 1.7 SU；`--time 00:20:00` 最壞 3.3 SU。

## 跑後補記（2026-12-27，以上內容未改）

- job 1135025 已跑完，結果是負的，見 `docs/experiment-ledger.md` 最後一節。
- 上表 C48「每 SM 4 個」是錯的：ncu 量到暫存器限制在 3 個。
- 上表 C96「54 KB 放不下」只對 bs128 成立；bs32 的 up 只要 30 KB，放得下。
