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

## 5. 凍結值（V100；2026-12-01 07:10 寫定，在任何 `s2cor_*`／`s2grid_*` 之前）

**baseline（第 4 節選法，篩選 `data/s2/s2scr_table_{a,b,d}.md`）**
| 負載 | 篩選 rate（約 70% 飽和／飽和附近；飽和探測 `s2sat_*`） | goodput 最強 | P99 TBT 容量最強（m=25） |
|--|--|--|--|
| (a) | 1.0／1.4（飽和 ≈1.4–1.5，1.6 起排隊發散） | `np16 -b 2048 -ub 2048`（1.4 時 0.96/0.94） | `np16 -b 1024 -ub 1024`（1.0 時 P99 TBT 158 ms ≤ 25·T_iter＝176 ms；1.4 時 0.90/0.90） |
| (b) | 1.3／1.8（飽和 ≈1.8–1.9） | `np32 -b 1024 -ub 1024`（1.8 時 0.71/0.71，與 np32 b512／b2048 同；1.3 全 1.00；以 tok/s 532 對 528／511 決定） | 同左（P99 TBT 114 ms） |
| (d) | 1.2／1.7（飽和 ≈1.7–1.8） | `np32 -b 2048 -ub 2048`（1.7 時 0.54，與 np16 b2048 同；以 1.2 時 0.979 對 0.969 決定） | `np16 -b 1024 -ub 1024`（1.2 時 P99 TBT 169 ms ≤ 175 ms） |

**solo（計分當天、goodput 最強組態，`s2solo_*`，n=5）**：(a) TTFT_solo(2048)＝240.7 ms、TPOT_solo＝7.07 ms、**T_iter＝7.06 ms**；
(b) TTFT_solo(512)＝77.0 ms、TPOT_solo 6.98 ms、T_iter 6.97 ms；(d) TTFT_solo(512)＝76.2 ms、TTFT_solo(4096)＝490.3 ms、T_iter(512) 7.01 ms。

**第 1 節**：門檻 5·T_iter＝35.3 ms。sweep（`data/s2/s2mbR_*`，彙整 `data/s2/s2mb_summary.md` 第 R 節）：(b) 型 B=16／B=20 在所有 pu 的 decode 並行 p99 都 ≥47.2 ms
⇒ **沒有任何 pu 滿足**（APU 上也是，原因不同：V100 是 decode 並行時普遍 ×2.2–2.9，不是個別停頓）。照規則改取「所有組態兩次中 decode p99 最大值最低、>200 ms 0 次」：
pu128 51.95、**pu256 51.44**、pu512 60.48 ms（gate 0）；gate 1 在 pu256 是 51.85（沒有變好）⇒ **pu＝256、gate＝0**，budget：pu=128 也不滿足 ⇒ 照規則要掃 budget（07:15 補寫、在跑之前）。掃法：(a) 型 B8、(b) 型 B16／B20，pu ∈ {128, 256} × budget ∈ {128, 256, 512}，gate 0、tail 16、2 次重複（`s2mbU_*`）。
採用條件：某個 (pu, budget) 讓「所有組態兩次中的 decode p99 最大值」比 51.44 ms（pu256、budget 0）低、且 >200 ms 0 次，才改用其中最大值最低者；若它也 ≤35.3 ms 則照第 1 節主規則取並行 prefill 吞吐最高者。否則 budget＝0。
第一次 budget sweep（`s2mbU_*`，job 15391）的結果：所有組態兩次中的 decode p99 最大值：(pu,budget)＝(128,128) 52.12、(128,256) 52.41、(128,512) 52.01、(256,128) 52.06、**(256,256) 51.42**、(256,512) 52.26 ms，>200 ms 都是 0。
字面上 (256,256) 的 51.42 比 51.44（budget 0，取自另一個 job 15387）低 0.02 ms，但：這次沒有同 job 的 budget 0 對照；pu256 下 budget 128 與 256 實際行為相同（每個 decode step 一個單元，並行吞吐 2923／2918、3407／3417 tok/s），最大 p99 卻差 0.64 ms；
SCOREBOARD v1 也規定「收益小於兩次重複的差記無法區分」。budget 256 讓 (a) 型 B8 並行 prefill 從 3188 降到 2918 tok/s（−8.5%）。
**修訂（07:25，看過第一次 sweep 之後、任何計分之前）**：再跑一次有對照的 sweep（`s2mbV_*`）：pu 256、budget ∈ {0, 128, 256, 512}、三個規則組態、3 次交錯重複；
只有某個 budget 的「最大 p99」比同 job 內 budget 0 的低、且差距大於 budget 0 自己三次重複之間的範圍（各組態最大 p99 的 max−min），才採用；否則 budget＝0（v1.1 的設計值）。不論結果都接受。
與第 4 節的平手判定不同：那裡一定要選一個臂，這裡有「不加 budget」這個原設計可當預設。
**結果（`s2mbV_*`，job 15392）**：三次重複的最大 p99（各組態取最大）：budget 0＝51.41／51.77／51.56（最大 51.77，範圍 0.36）、128＝51.86／51.74／51.59、256＝51.60／51.74／51.88、512＝52.14／51.57／51.78 ms；>200 ms 全 0。沒有任何 budget 比 budget 0 低 ⇒ **budget＝0**。（(a) 型 B8 並行 prefill：budget 0 約 3,190 tok/s、128／256 約 2,920、512 約 3,000。）tail 16 照 v1.1 固定。
**第 2 節**：τ＝76.2／20.2＝3.77 ⇒ 4.0 ⇒ **視窗 20 s、aging 2 s**。L*：7.5·TTFT_solo(512)＝571 ms，用 512／4096 兩點線性外插 ⇒ L*≈4,800（L*/4096＝1.17）；TTFT_solo(4096)/(7.5·TTFT_solo(512))＝**0.86**（APU 1.03、H200 0.98）。token 門檻不變。

**凍結值（V100）：`--pu 256 --tail 16 --gate 0 --budget 0 --window 20 --aging 2`，其餘同 v1.1（`--nd 32 --short-max 1024 --long-min 2048 --chunk 2048 --pend-max 16384`、slot ctx (a)(b) 3072／(d) 4608）。**
