# SCENARIOS：各臂在不同負載、到達過程、SLO 定義下的勝負（2026-11-26，round D 版）

由 `src/pd/scenarios_table.py` 從 `results/a0/scen_*.md` 產生。後者由 `src/pd/scen_all.py` 呼叫 `src/pd/score_multi.py` 產生，情境定義在 `src/pd/scen_defs.py`。

**本頁以 round D 為主（Poisson (a)～(d)），其次是 round C**：
- round D（2026-11-26）：PD 臂改用「延後釋放」取代 fence2。
  - pd_prio_go 用 `_kL`；pd_prio_go+EAGLE3 用 `_kL_kJ`：延後釋放＋prefill 只等 schedule stream，不 sync、不開 coarse WAR。
  - 四臂同 job：mixed4096、mixed4096+EAGLE3、pd_prio_go、pd_prio_go+EAGLE3，網格與 round C 相同。
  - round C (a)～(d) 的兩個 PD 欄標為 superseded，保留不刪。gamma、ngram、overlap A/B、原生 PD 各節的 PD 臂仍是 fence2 版（未重跑），各節開頭有註記。
- 每個情境的主要臂都在同一個 job（同一個節點）。
- rate 網格同時含低段（約 v1 交叉點的 0.05～0.6 倍）與 v1 段，所以嚴格家族能判出勝負。
- 舊的幾輪（hgpn075、hgpn008、hgpn027、hgpn072）放在表格後半，當作先前證據。

## 設定

- 模型 Qwen3-30B-A3B-Instruct-2507-FP8，H200 單卡，SGLang 0.5.19；所有 PD 臂開 dense graph buckets（_kE）。
- 真實文本，每個 rate 點用互不重疊的 prompt 段（TEXTPOOL，slice k0～k11）。
- 負載：
  - (a) in 2048／out 256；(b) in 512／out 512；(c) in 8192／out 256；
  - (d) 80% 512＋20% 8192 token，out 256。
- 到達過程：Poisson；gamma CV 4（shape 1/16，client 端 `src/clienthook`）。
- 臂：
  - `mixed4096`（基準）、`mixed4096+EAGLE3`；
  - `pd_prio_go`（round C 起帶 fence2 `_kH`，見 MEASURE「PD＋EAGLE3 不開每步 sync 的競態」）；
  - `pd_prio_go+EAGLE3`：round C 是**不開每步 sync 的修好版**（`_kH_kK`）；舊輪的 `pd_prio_go+EAGLE3_sync` 是每步 sync 的保守下界；
  - `muxwise_pub`：SGLang pdmux 原樣＋MuxWise 分區，`_v3`，256 版門檻；
  - native SGLang PD 臂：見下方「E」。
- 門檻：同一 job 的 `mixed4096` solo（ngram 情境用 `chunk4096` solo）。TTFT_solo 依輸入長度內插，T_iter＝solo TPOT 中位數。
- request 數：
  - 低段每點 150～300 個，v1 段 400～1,000 個，gamma 200～350 個（見各 job 的 pack 檔）。
  - 同一 job 內各臂的 request 數相同，所以比較公平。
  - 但 request 少時排隊來不及累積，達成率偏高，**不同 request 數的輪次之間不能直接比絕對值**。例如 round C (c) 的 v1 @90%，所有臂的格點都還不夠高。

## SLO 家族

- **v1 tight**：TTFT ≤ 7.5×TTFT_solo 且 TPOT ≤ 7.5×T_iter；goodput＝達成率 ≥90%／99% 的最大 rate（線性內插）。
- **Sarathi m**：全體 TBT 樣本的 P99（另附 P90）≤ m·T_iter（m＝2、3、5、10），且 queueing 中位數 median(TTFT−TTFT_solo) < 2 s。
  - 值是通過的最大 rate，取「最後通過點」與「第一個失敗點」的中點，解析度是半個網格間距。
- **deadline（ConfluxServe 式）**：第 i 個 token 的截止時間是 7.5×TTFT_solo＋(i−1)·k·T_iter（k＝2、3、5）；一個 request 要有 ≥95% 的 token 準時才算數。
- **joint**：TTFT tight，且該 rate 點全體 P99 TBT ≤ 5·T_iter。
- **TBT 以步間隔為主**（`TBT=step`）：bench_serving 把多 token 的 SSE chunk 平均攤到每個 token，spec 臂因此低估停頓。
  - 這裡把同一 chunk 合回一次送達。舊算法的值附在格子裡 `[token: x]`，只在兩者不同時列出。

## 表格記號

- `<x`：網格最低點 x 已經不及格。`>=x`：網格最高點仍及格。括號是相對同 job 第一欄（基準臂）的百分比。
- **winner** 只在同一 job 的臂裡判。勝者必須確定高於其他所有臂（含界）才算；margin 是對次佳臂。差距 < 2% 記 tie（同節點散布約 1～2%）。
- **判定**：winner 確定（含 tie）記「已判出」，否則記「判不出」。
- **jobs** 欄是該列所有格子的 job ID：主要臂的 job／MuxWise 的 job。
- **MuxWise 欄**：MuxWise 跑在另一個 job，裡面附一個同 job 的 `mixed4096 (control)`，括號是相對那個 control 的百分比。
  - 兩個 job 的 mixed4096 在 (a)(b)(d) 相差 ≤0.3%（例如 (a) 15.51／15.51、(d) 8.12／8.14），可以拿來當節點換算的依據。
  - MuxWise 不參與 winner 判定。

## joint／Sarathi 的門檻效應（(c) 原生 PD＋MPS 對 pd_prio_go 的拆解，0 SU；MEASURE 同名節）

- joint 與 Sarathi 是**整點**判定：該 rate 點全體 TBT 的 P99 > 5·T_iter，整點達成率就是 0。
- (c) 1.75 req/s 時兩臂都貼著這條線：
  - 原生 PD＋MPS 的整點 P99 TBT 是 4.9×T_iter，剛好過；pd_prio_go 是 5.4×，剛好超（858281、858208，同節點）。
  - 所以 joint 交叉點是 1.76 對 1.07，Sarathi P99 ≤5·T_iter 是 2.00 對 1.38。
- **逐 request 的 P99 TBT 中位數兩臂差不多**：17.2 對 18.0 ms。
  - pd_prio_go 的 TTFT 還比較好（p90 334 對 899 ms），沒有任何 request 因 TTFT 不及格。
- 真正的差別是長停頓的多寡：>5·T_iter 的樣本 pd_prio_go 1.68%、MPS 0.93%。
  - pd_prio_go 的長停頓有 44% 落在別的 request 做 prefill 的時段，基準是 26%；MPS 沒有這種集中。
- **讀這兩個家族的勝負時要注意**：數值差距大不代表分布差距大。接近門檻的格子，差一點點就會整點翻轉。
- **重跑確認（job 860346，同 job 同節點，(c) 低網格）**：
  - 這次 1.75 req/s 時三個 PD 型臂都剛好超過門檻：原生 PD＋MPS 5.0×（18.8 ms，正好落在線上）、pd_prio_go（延後釋放）5.3×、pd_spread40_go（延後釋放）5.3×。
  - joint @90% 變成**打平**：pd_spread40_go 1.07、pd_prio_go 1.07、MPS 1.05；mixed4096 只有 0.55。
  - 所以上一輪 MPS 的 1.76 是門檻翻轉，不是穩定的勝出。
  - Sarathi P99 ≤3·T_iter：MPS 勝（1.38 對 mixed 0.75，pd_prio_go <0.5）；≤5·T_iter 四臂中三個 PD 型臂打平（1.38）。
  - 原生 PD 的 v1 仍只有 1.81，其他三臂 ≥2.75。
- **長停頓與 prefill 的關係**（1.75 req/s，落在別人 prefill 期間的比例／基準）：pd_prio_go 41%／26%、pd_spread40_go 43%／25%、MPS 21%／24%。
  - 我們自己用 green context 硬切 SM 的 pd_spread40_go，長停頓仍集中在 prefill 時段。所以「優先權擋不住 prefill kernel 佔滿 SM」**不是唯一原因**。
  - 推論（未證）：同一個 process 內還共用 CPU launch／GIL 與記憶體頻寬；MPS 版是兩個 process，這些都分開。要用 nsys／py-spy 對照才能確認。

## 實驗 B：PD prefill 切 chunk＋短 prompt 優先（(d)，job 863923，同 job 四臂）

- 只切 chunk（4096）會變差：v1 @90% 4.79，原版 pd_prio_go 是 5.39。長 request 的 chunk 優先接續，短 prompt 還是排在它後面。
- **切 chunk＋短 prompt 優先（aging 500 ms）**：
  - v1 @90% 7.69（比原版 +43%，比 mixed4096 −7.3%）；v1 @99% 4.00（**比 mixed 的 3.12 +28%**）。
  - joint @90% 4.09 與 Sarathi P99 ≤5·T_iter 4.50 保持 PD 的優勢。
- 代價：8192 token prompt 的 TTFT 變長。6.5 req/s 時 p50／p90／p99 是 271／509／892 ms，原版是 210／394／573。8 req/s 時開始有 3／114 個超過 1.1 s 的上限。
- 是否改成預設、是否全面重跑，等另行交代。

## 結論（round D：延後釋放）

- **pd_prio_go 拿回 fence2 的代價**。v1 tight，round D 對 round C（fence2）：
  - (a) @90% 12.70 對 12.33（+3.0%）；
  - (b) @90% 20.97 對 19.39（+8.1%），fence2 之前的舊值是 20.58；
  - (c) @99% 2.58 對 2.25（+14.7%）；
  - (d) @90% 5.45 對 5.14（+6.0%）（859387）。
  - (a) 11／13 req/s 的 TTFT p50 回到 116／157 ms（fence2：127／173；fence2 之前：112／153，smoke 858934）。
  - KV 可用量少了最多 18,432 token（pool 的 2.1%）。
- **PD＋EAGLE3（不 sync，`_kL_kJ`）的 v1 和 fence2 版差不多，仍低於 sync 下界**：(a) 10.85（fence2 11.00）、(b) 16.92（17.06）、(c) @99% 2.06（2.06）、(d) 5.10（5.35）。
  - smoke 859306 在 16 req/s 的 TTFT 比 fence2 版少 40 ms，但 v1 交叉點附近沒有改善。
  - 所以 v1 低的主因不是 fence，是不 sync 時 prefill 拿到的 GPU 份額（見 MEASURE 推論）。
- 勝負與 round C 相同：
  - v1 由 mixed4096+EAGLE3 勝：(a) +18.6%（859347）、(b) +22.5%（859348）、(c) @99% +24.1%（859349）；(d) mixed 與 mixed+E3 打平（8.31／8.21，859387）；
  - joint @90% 與 Sarathi P99 ≤5·T_iter 由 pd_prio_go 勝：(a)(b)(c)(d)；
  - deadline 家族多由 pd_prio_go+EAGLE3 勝或打平，(c) 勝 7～38%。

## 結論（round C）

1. **v1 tight（原始計分）：colocate＋EAGLE3 最強，與先前一致。**
   - (a) mixed+E3 18.55，比 mixed 高 +19.6%（857477）；(b) 29.47，+20.6%（857478）；(c) @99% 3.70，+22.1%（857578）；(d) 與 mixed 打平（8.14／8.12，857523）。
   - gamma (a)：mixed 勝，比 mixed+E3 高 +11.3%（857665）。
   - PD 臂在 v1 都落後 20～57%。
2. **嚴格的 TBT 家族，低 rate 網格判出來了：PD 的 TBT 隔離在這裡贏。**
   - **joint**：pd_prio_go 在所有負載都勝。
     - (a) 8.30 對 mixed 1.15；(b) 14.4 對 9.5，+52%；(c) 1.07 對 0.55，+95%；(d) 4.02 對 2.09，+92%；gamma (a) 1.03 對 <0.5。
     - 例外是 (d) @99%：mixed 2.00，勝過 PD 的 1.00。
   - **Sarathi P99 ≤5·T_iter**：pd_prio_go 在 (a)(b)(c)(d) 都勝，+39%～+443%。
   - **Sarathi P99 ≤3·T_iter**：(a)(b) 由 pd_prio_go 勝；(c)(d) 由 mixed 勝。
   - **Sarathi m＝2**：所有臂在最低點就不及格，判不出。
   - 舊輪 (d) joint 那格「判不出：colocate 沒量 <6 req/s」已由 round C 補上，pd_prio_go 勝 +92%。
3. **deadline 家族：EAGLE3 兩臂勝，彼此多在 2% 內。**
   - (c) 長 prompt 是 pd_prio_go+E3 勝：k＝2 @90% +6.9%、@99% +21.9%；k＝3 @90% +15.2%；k＝5 @90% +18.8%（857578）。
   - (b)(d) 的 k＝3、5 多半是 mixed+E3 勝或打平。
4. **PD＋EAGLE3 修好了，但不 sync 版的 v1 反而比 sync 下界差**（不符預期，已記入 MEASURE）。
   - 它的 TPOT 比 sync 版好 25%，TTFT 卻多 50% 以上。(a) v1：11.00（857477），sync 版 17.79（855448，另一節點）。
   - 推論：每步 sync 時 decode 會留下 GPU 空檔，低優先權的 prefill 可以用；不 sync 時這些空檔沒了。另外 fence2 本身讓 PD prefill 多等約一個 decode 步，pd_prio_go 的 TTFT 因此多 9～16 ms。
   - 更便宜的修法是「延後釋放」，未做，要另外核准 smoke。
5. **MuxWise**（同 job 有 mixed control）：
   - v1 都比 control 差：(a) −33.5%（857572）、(b) −68.8%（857572）、(c) 2.56 對 ≥3.5（857630）、(d) −56.5%（857630）、gamma (a) <−80%（857687）。
   - **加 EAGLE3 不相容**：原生 pdmux 在 draft decode CUDA graph capture 時當掉（`forward_metadata` 是 None，`swa_out_cache_loc`），job 857246。
6. **ngram 公平重跑**（每個 rate 用不重疊的 prompt；857380、857849）：
   - chunk4096＋ngram 對 chunk4096：(a) @90% +7.0%（@99% 輸 3.4%）、(b) −12.9%、(c) +34.2%。
   - pd_prio_go＋ngram 對 pd_prio_go：(a) −6.1%、(b) ≥ 持平、(c) 持平。
7. **(c) overlap A/B**（857687，同 job）：pd_prio_g 3.45 對 pd_prio_go(H) 3.40，tie（−1.4%）。嚴格家族兩臂都在最低點不及格。
8. **gamma (d) 改報固定 rate 的達成率曲線**（857810＋857811，同節點，0.25～2 req/s）：
   - v1 達成率：mixed 0.81／0.81／0.71／0.70，mixed+E3 0.81／0.80／0.71／0.70，pd_prio_go 0.78／0.78／0.68／0.57，PD+E3 0.78／0.74／0.66／0.53。
   - 0.25 req/s 時仍只有 0.8 左右，代表排隊由「同時到達的群」決定，不隨 rate 改善（模擬：一個 request 平均落在約 6 個近乎同時到的群裡）。
   - joint 只有 pd_prio_go 在 ≤1 req/s 有非零達成率（0.78／0.78／0.68）。
   - 每點只有 200～300 個 request，在 CV 4 下有效樣本約幾十個群，誤差約 ±0.08。
9. **功耗回饋臂（C5，857910，單卡）：觸發有效。**
   - 600 次 prefill 讓出 707 步；舊的 851778 只讓出 12 步（當時是在途判斷的 bug）。
   - (a) 13 req/s，對同卡同 job 的 pd_prio_go(H)：TTFT p50 174→128 ms（−26%）、p90 307→211；TPOT p50 14.30→16.27 ms（+14%）；P99 TBT 28.4→46.9 ms（+65%）。
   - 也就是落在「decode 讓出」的 TTFT 對 TBT 取捨上。時脈對照未拆。
10. **E：SGLang 0.5.19 原生 PD，P、D 兩個 process 放在同一張卡**（`jobs/jsrv32.job.sh`）：
    - 架構：`--disaggregation-mode prefill／decode`，KV 用 **nixl**（venv 內有 nixl 1.4.0，走 UCX）；前面接 `sglang_router --pd-disaggregation`。
    - 兩個子臂：
      - 不開 MPS（時間切片）；
      - 開使用者 MPS（pipe 目錄在私有的 `/tmp/$USER/mps.*`，沒有用 sudo），P、D 各設 `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=50`。
    - smoke（857919、858028）：
      - 時間切片版與 mixed4096 的輸出**逐位元相同**：solo 64／64 文字相同，8 個 prompt 的 logprob 前 16 token 完全相同。KV 傳輸正常（decode log 有 transfer 佇列，沒有錯誤）。
      - EAGLE3 版也是 64／64 相同。
      - MPS 版 solo 只有 9／64 相同，|Δlogprob| 最大 0.11。推論：MPS 下裝置只回報一半 SM，DeepGEMM／attention 的切分不同，數值順序跟著變。時間切片版（同一條 KV 傳輸路徑）逐位元相同，所以不是 KV 傳輸錯。
    - **記憶體代價（照實記錄）**：兩個 process 各放一份權重（29.2 GB × 2）。
      - SGLang 的 KV pool＝frac ×（啟動時的可用記憶體）− 權重，D 後啟動，看得到 P 佔的量。
      - 用 0.28／0.88：P 的 KV 是 10.5 萬 token，**D 的 KV 是 61 萬 token，colocate 是 89.5 萬（68%）**。
      - 第一次用 0.38／0.42 時 D 只有 5.8 萬 token，8 req/s 就塞住（TTFT 4.6 s，857919）。
    - 兩個 bug 已修，第一輪 (a)(c) 的原生臂因此作廢重跑：
      - 同節點兩個 router 的 Prometheus port 衝突；
      - MPS client 要用 `CUDA_VISIBLE_DEVICES=0`，即相對於 daemon 的裝置編號。
    - (a) 結果（858105＋858106＋858211，同節點 hgpn087）：
      - v1 tight @90%：時間切片 6.38、MPS 6.42，**比 mixed4096 的 15.43 低 58%**；＋EAGLE3：時間切片 8.67、MPS 6.28。
      - joint @90%：MPS 6.42、時間切片 3.62，都勝過 mixed 的 1.15，但輸給 pd_prio_go 的 8.30（pd_prio_go 多 +29%）。
      - Sarathi P99 ≤5·T_iter：MPS 9.00，與 pd_prio_go 的 9.50 接近（pd_prio_go 多 +5.6%）。
      - 解讀：原生 PD 的 TBT 隔離有效（MPS 尤其明顯），但 v1 被兩件事拖累：時間切片或固定一半 SM 讓 prefill 變慢，以及 KV 傳輸。
    - (c) 結果（858208＋858210＋858281，同節點 hgpn086）：
      - v1 tight @90%：四個原生臂都約 1.8，mixed ≥3.5（−49% 以上）；@99%：0.58～0.65，mixed 3.03。
      - **joint @90%：MPS 1.76（＋EAGLE3 也是 1.76）勝過 pd_prio_go 的 1.07（+64%）**，時間切片 1.28。@99% 仍是 pd_prio_go 勝（1.01 對 0.65）。
      - Sarathi P99 ≤5·T_iter：MPS 2.00，勝過 pd_prio_go 的 1.38。
      - 長 prompt 時，原生 PD＋MPS 的固定 SM 切分給 decode 的保護比 stream priority 更完整，但代價是 v1 只剩一半。
    - 結論：原生 PD 搬到單卡，v1 都比 colocate 低 44～80%；在 TBT 為主的家族，(a) 輸給 pd_prio_go，(c) 的 joint／Sarathi 勝過 pd_prio_go。
