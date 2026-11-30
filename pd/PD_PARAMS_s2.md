# pdserver 參數凍結檔（階段 2：art，V100-PCIE-32GB）

規則部分（第 0–4 節）在任何 V100 microbench／baseline 篩選結果出來之前寫定（2026-12-01 03:05）。
數值部分（第 5 節）照規則從 V100 量測導出，在任何計分量測（`s2grid_*`）與正確性量測（`s2cor_*`）之前寫定、記 sha256（`PD_PARAMS_s2.sha256`）、commit。
階段 1 的 `PD_PARAMS.md`（v1.1）不動。

## 0. 範圍
「原封搬」：設計與規則照 v1.1，只有「由平台量測導出的數值」在 V100 重新導出。
工作負載 (a) `fixed:2048:256`、(b) `fixed:512:512`、(d) `mix:512:4096:0.2:256` 與 APU 完全相同（跨平台比較要同負載）；每 slot context (a)(b) 3,072、(d) 4,608 不變。

## 1. 送出量控制（v1.1 第 1／1b 節的規則，平台值換成 V100）
- microbench：`pdserver --bench`，2 次重複（交錯）。組態：(a) 型 decode B=8、context 2048、prefill 2048；(b) 型 B=16 與 B=20、context 512、prefill 512；
  `--pu` ∈ {128, 256, 512, 1024, 2048}（≤ prefill 長度）× gate ∈ {0, 1}；**`--tail 16` 固定**（v1.1 設計的一部分）。tail 0 的資料只當機制診斷，不參與選參數。
- 門檻：decode 並行 p99 ≤ 5·T_iter，T_iter＝V100 上 (a) 最強 baseline 的 solo decode 一步（階段 1 用的 87 ms 就是 (a) 的 5·T_iter）；且 >200 ms 停頓 0 次（照抄；在 V100 上幾乎不會綁住，實際綁住的是 p99）。
- 選法：所有組態、兩次重複都滿足門檻的 pu 中，取「並行 prefill 吞吐（兩次平均，(a) 型 B8 組態）」最高者。沒有任何 pu 滿足時，取 decode p99（所有組態兩次中的最大值）最低、且 >200 ms 停頓 0 次者，記為偏離。
  gate=1 只有在它讓 decode p99 變好、且 prefill 吞吐掉不到 3% 時才採用。budget 只在 pu=128 仍不滿足時才掃。
- 註：sweep 資料可能在 T_iter 量到之前就收集（同一個 job）；規則與門檻定義此刻已固定，T_iter 是量測值，不是可調參數。

## 2. 自適應切 chunk＋短 prompt 優先（v1.1 第 2 節的換算法，在 V100 重算）
- 長度比例 s：令 L* 為 V100 上 TTFT_solo(L*)＝7.5·TTFT_solo(512) 的長度（用 (d) 最強 baseline 的 solo 量測線性內插／外插）。
  token 門檻（短 ≤1024、長 >2048、chunk 2048、等待上限 16,384）與 (d) 的長 prompt 4,096 **維持與 APU 相同**（負載要相同）；README 報 L*/4096 與 TTFT_solo(4096)/(7.5·TTFT_solo(512)) 的實際比值（APU 1.03、H200 0.98）。
- 時間比例 τ＝TTFT_solo(512)[V100] ／ 20.2 ms（H200）。τ ≥ 10 取整數、τ < 10 取最接近的 0.5。視窗＝5 s × τ、aging＝0.5 s × τ。

## 3. 其他固定值（不變）
`--nd 32`、兩個 context 都 non-unified KV、n_seq_max 32、FA on、`-t 4`、decode context id 壓實（`--no-compact` 只用在消融臂）、HTTP thread pool 同 llama-server。
平台差異：`GPU_MAX_HW_QUEUES` 是 HIP 專用，不設。CUDA 上每個 llama_context 有自己的 non-blocking stream（`ggml-cuda/common.cuh`：`cudaStreamCreateWithFlags(..., cudaStreamNonBlocking)`），
`CUDA_DEVICE_MAX_CONNECTIONS` 維持預設；只有自我測試失敗（兩個 context 被序列化）時才改，並記為偏離。

## 4. baseline 的選法（照階段 0 的程序，事先寫定）
- 篩選：每臂 60 request、丟前後 10%、2 次重複；兩個 rate：約 70% 飽和與飽和附近（飽和點由 open-loop 探測決定：排隊中位數開始發散的 rate）。
  臂：階段 0 的 (a)(b) 全部臂（含 `-fa off`、(b) 的 `-nocb`）＋階段 1 (d) 的 4 臂；另加 np32 的幾個臂（V100 的 rate 較高，並行數可能超過 16），只會讓 baseline 更強。
- goodput 最強：較高 rate 的 k7.5 達標率（兩次平均）最高；平手看較低 rate 的達標率，再平手看 output tok/s。
- P99 TBT 容量最強（m=25）：較低 rate 下 P99 TBT ≤ 25·T_iter 且排隊中位數 < 2 s 的臂中，較高 rate 的達標率最高者；與 goodput 最強相同就只跑一臂。
- 選完凍結，之後不再換。solo 門檻（TTFT_solo、TPOT_solo、T_iter）一律取該負載 goodput 最強組態在計分當天量的 solo。

## 5. 凍結值（V100；待填）
（量測後填入：T_iter、5·T_iter、sweep 結果、pu、gate、L*、τ、window、aging、baseline 組態。）
