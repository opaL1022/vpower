# 預先登記：serving 的 decode 每一步，同卡 copy 會不會等 prefill（2026-12-29，送出前 commit）

程式：`src/pd/stepcopy_an.py`、`src/pd/stepcopy_load.py`、`jobs/stepcopy.job.sh`（新檔）。`run/`、`src/pyhook41` 不改。

## 起因

- job 1147905：microbench 裡的同卡 `cudaMemcpyAsync` 會等 prefill kernel 快跑完才開始，T＝8192 平均等 215 µs。
- 帳本當時推論「SGLang 的 decode 每步也會遇到」。讀碼後，這個推論**很可能不成立**：
  - `input_ids`、`positions` 等 buffer 走 `torch._foreach_copy_`，CUDA 版是一般 kernel（`CopyFunctor`）；
  - FA3 的 `seq_lens` 是 int64 轉 int32，page table 是不連續的 2D 切片，兩者也都是一般 kernel。
- 讀碼可能漏掉別的 copy，所以用一次短量測確認。

**預測：每步的同卡 memcpy 等待 < 0.05 ms，這條線關閉。**

## 做法

- 單張 H200，L3 臂（`run/serve.sh L3 c --print` 的指令，pyhook41、decode 優先、prefill graph、4096 chunk）。
- 只改兩處：`--load-format dummy`（亂數權重，不下載 31 GB 模型）；prefill graph 只 capture 9 個大小，縮短啟動時間。
- 負載：自寫的 `stepcopy_load.py` 送亂數 token（這個 venv 的 `bench_serving` 載入失敗），Poisson 到達，2048／256 @ 14 req/s，和 8192／256 @ 4 req/s。各在穩態用 nsys 錄 4 秒（`--cuda-graph-trace=node`）。
- 等待＝op 在 GPU 上開始的時間 −（同 stream 前一個 op 結束、發出它的 API 開始，兩者較晚的）。
- 分析程式已用 1147905 的 trace 驗證：有 copy 的兩段讀出 215.0／34.3 µs，無 copy 的一段讀不到 memcpy，和已知答案相同。

## 判準（decode stream 上的同卡 memcpy，每步合計等待）

- **值得改**：任一負載 ≥ 0.2 ms，或 ≥ 每步時間的 2%。
- **關閉**：兩個負載都 < 0.05 ms。
- 介於中間：只記錄。
- 有效條件：兩個負載都要有 ≥ 100 個 decode 步，prefill kernel 至少佔窗口 30%，而且 server 沒有 Traceback。不符合就算無效，不下結論。

另外列出 decode stream 上等最久的一般 kernel（不設判準），看等待集中在哪一步。

## 限制

- 亂數權重：輸出沒有意義，expert 分布不真實。copy 會不會等主要看 stream 和 kernel 佔用，影響應該不大；步時間不能和正式結果比。
- nsys 逐節點追蹤會拖慢 server。沒有 EAGLE3，也沒有 BWA。
- 等待裡可能混有「等別的 stream 的 event」，所以分開列出 ready 時 prefill 有沒有在跑。

## 預算

10 CPU、1 GPU ⇒ 估 billing 10、50 SU／小時。預期約 10 分鐘 8 SU；`--time 00:20:00` 最壞約 17 SU。

## 跑後補記（2026-12-29，以上內容未改）

- job 1148415 已跑完：有效條件都符合，判準是「關閉」，和預測一致。詳見 `docs/experiment-ledger.md` 最後一節。
