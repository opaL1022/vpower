# 單卡 ladder campaign 事前登記（2026-12-09，送出任何 serving job 前寫定）

目的：給簡報用的單卡「階梯」。每一階只改一件事，用同一條到達 trace、同一套 SLO 計分。
另外附架構對照表，以及 spec decoding（EAGLE3）的 on／off 配對。

- 模型：Qwen3-30B-A3B-Instruct-2507-FP8，H200 單卡，SGLang 0.5.19。
- 實驗凍結日是 12/15。這次的協調者指示要在 12-09 當天跑完。
- 結果記在 `pd/LADDER_RESULTS.md`。

## 1. 階梯各臂（一個 workload、一個 rep ＝ 一個 8 卡 job，每張卡一臂，同節點）

| 標籤 | 臂字串（jsrv54） | hook | 相對上一階改了什麼 |
|--|--|--|--|
| B0 | `mixed4096_p256_v3` | pyhook41 | SGLang chunked prefill 4096＋`--enable-mixed-chunk`，max-running 256，page 256 |
| B0+S | `mixed4096_p256_v3_kQ3` | pyhook41 | B0＋EAGLE3（steps 3、topk 1、draft tokens 4、`--attention-backend fa3`；FINAL v3 的同一組旗標） |
| L1 | `pdpriogoe_p256_v3_kL_kI_kC` | pyhook41 | 同卡 PD：prefill／decode 兩個迴圈分開、decode 用高優先權 stream、decode 端 overlap；**prefill 是 eager**（沒有 prefill CUDA graph）；負載策略關；沒有 BWA |
| L2 | `pdpriogo_p256_v3_kE_kL_kI_kC` | pyhook41 | L1＋prefill CUDA graph（`VP_PDMUX_PGRAPH=1`＋dense bucket `_kE`） |
| L3 | `pdpriogo_p256_v3_kE_kL_kI_kV4096_kO_kX4_kC` | pyhook41 | L2＋負載策略（短 prompt 優先＋自適應 4096 chunk，pyhook41 的 `VP_PD_ADAPT=4` 觸發）＝現在的 pdgo／pd_prio_go |
| L3+S | `pdpriogo_p256_v3_kE_kQ3_kL_kI_kV4096_kO_kX4_kC` | pyhook41 | L3＋EAGLE3（FINAL v3 的 PD+E3） |
| L4 | `pdpriogo_p256_v3_kE_kL_kI_kV4096_kO_kX4_kC_kcM2b` | pyhook45 | L3＋BWA M2b v2（`pd/BWA_PLAN.md` §4.0⁗，控制器 SLO＝計分器 SLO） |
| L4+S | `pdpriogo_p256_v3_kE_kQ3_kL_kI_kV4096_kO_kX4_kC_kcM2b` | pyhook45 | L4＋EAGLE3（**從未驗證**，先 smoke，見 §6） |

- **標籤對照（簡報要照這個寫）**：簡報草稿的「僅優先權」＝ **L3**＝pdgo＝pd_prio_go。它不是 L1。
- `_kL`（延後釋放）、`_kI`（fence4）、`_kC`（重用計數器）是兩個迴圈並行時的**競態修正與檢查**，不是一階。所有 PD 臂都帶這三個。
- L1 是新的 base `pdpriogoe`，在 `jobs/jsrv54.job.sh`（＝jsrv45＋這個 base）裡。
  - 它和 `pdpriogo` 只差兩處：沒有 `VP_PDMUX_PGRAPH`，沒有 `--cuda-graph-bs-prefill`。
  - 舊的 `pdprio` 不能當 L1：它另外還帶 `--disable-overlap-schedule`、沒有 decode 端 overlap，這樣會一次改兩件事。
  - 這個組合（eager prefill＋decode 端 overlap）以前沒跑過，所以先 smoke。
- 所有臂都用 `jsrv54.job.sh`。非 `pdpriogoe` 的臂在 jsrv54 和 jsrv45 下完全一樣；非 BWA 臂在 jsrv45 和 jsrv42 下也一樣，因為差別只在 `_kb`／`_kc` 分支。
- 共同 env（每行 pack 都有）：`LPCHECK=1 VP_PD_ADAPT_T=5 TEXT=1 TEXTPOOL=1 VP_DG_SMS_TABLE=1 MAXRUN=256 MOECFG=moecfg_tuned NSOLO=64 HWAIT=1500 SRV_TO=3300 BTO=900 KEEPTEXT=0`。
- L4／L4+S 另外帶 `BWA_SLO_TPOT／BWA_SLO_TTFT／BWA_SLO_REF`，值和 975988／976076 相同（見 §4）。
- 逐行 pack 由 `src/pd/mk_ladder_packs.py` 產生（可重現），放在 `results/a0q/packfiles/ladder/`。md5 見 §8。

## 2. 負載與 rate 網格（同一 workload 內每臂完全相同）

- 到達 trace 是**依序號**決定的，不是依 rate：
  - 第 j 個 rate 點用 seed 1000＋j（低段 1100＋j）。
  - 第 k 個 bench 階段用 prompt 片 `x3_pool_<wl>_k<k>.json`：k0 是 warm，k1 是 solo，之後依序。
  - 所以同一 job 的每一臂跑同一串 LRATES、RATES，就是同一條 trace。
- 975988／976076 原有的點**保留原位置**，新點接在最後，所以錨點那幾個 rate 用的是同一批 trace。

| 負載 | 低段（每點 request 數） | v1 段（每點 request 數） | 新增 | 為什麼新增 |
|--|--|--|--|--|
| (a) 2048/256 | 1 2.5 5 8（300） | 11 12 13 14 15 16 **18 20**（1,000） | 18、20 | B0+S 在 FINAL v3 是 18.47，舊網格頂在 16 |
| (b) 512/512 | 2 5 9 14（300） | 16 19 22 25 28 **31**（1,000） | 31 | B0+S 是 29.98，舊網格頂在 28 |
| (c) 8192/256 | 0.5 1 1.75（150） | 3 3.5 4 4.5 5（400） | — | 已知各臂都在 1.75–5 之間 |
| (d) 80% 512＋20% 8192 | 1 2 3 4（300） | 5 6.5 8 9.5 **11 12.5**（600） | 11、12.5 | 上次 L4、固定 Y1 都 ≥9.5，頂到網格 |

- (a) 需要 12 個 rate 點，也就是 prompt 片 k0–k13。原本只有 k0–k11。
  - 新增 `x3_pool_{a,b}_k12/k13` 的方法：`x3_textlen.py` 用 seed 7、n＝14,000 重新產生（決定性），再用 `src/pd/x3_pool_extend2.py` 切片。
  - 寫檔前逐片驗證 k0–k11 全部和現有檔案相同（12×1,000 筆一致）。log 在 nano4 的 `vp/x3/gen14k/log.txt`，rc＝0。
  - sha256 前 16 碼：a_k12 dd0e7acf86d4c657、a_k13 0e5fce2949aecb44。
- 每個 request 都存 TTFT 與逐 token 間隔（bench_serving `--output-details` 的 `ttfts`／`itls`），所以兩個 SLO 家族由同一份原始資料計分。
- **trace 一致性的證明**（計分程式逐臂逐點計算，同 workload 內所有臂必須相同，不同就整點作廢並回報）：
  - sha256(seed, rate, num_prompts, prompt 片檔的 sha256, `input_lens` 序列, `output_lens` 序列)。
  - bench_serving 0.5.19 不存每筆的送出時間，所以「到達時間相同」是由 seed＋rate＋n＋同一支 client 推得的，不是逐筆量到的。這點照實寫。
- client 都綁在每臂自己的最後 2 顆 CPU（pack5 每臂 10 顆，server 用其餘 8 顆）。同 job 沒有別的 client 程序。

## 3. 負載策略能不能在 (a)(b)(c) 觸發：不能 ⇒ L2 ≡ L3

- 讀碼（`src/pyhook41/sitecustomize.py` 第 661–684 行）：`VP_PD_ADAPT=4` 開啟的條件是同時成立：
  - 最近 T＝5 s 內到過 ≤2048 token 的 prompt；
  - 最近 5 s 內也到過 >4096 token 的 prompt；
  - 等待中的 prefill token <32,768。
- 不開啟時：`chunked_prefill_size` 回到 None（整批），短 prompt 優先也一起關（`_sjf_now = pd_sjf and _on`）。
- 三個 workload 的長度都固定：(a) 2045–2047、(b) 511、(c) 8186–8191。
  - (a)(b) 永遠沒有 >4096 的 prompt；(c) 永遠沒有 ≤2048 的 prompt（伺服器啟動時的 warmup 和 bench 後的探針不算在計分內）。
- 實測佐證（975988／976076 的 adapt.csv）：
  - (a) whole 4,703／chunk 0；(b) whole 4,085／chunk 0。
  - (c) whole 1,910／chunk 1。唯一那次是檔案最後一行，batch 只有 7 token，是所有 bench 結束後的 `/generate` 探針。
  - (d) chunk 3,869／whole 202。
- 結論：在 (a)(b)(c)，L3 的策略**有開但從不觸發**。
  - 決策路徑和 L2 相同：都是整批、FIFO。差別只有 `VP_PD_CHUNK=4096` 與 `VP_PD_PIPE=1` 被設定但沒用到。
  - 所以 (a)(b)(c) 只跑 L3 的字串，表上標「L2≡L3」。這樣錨點與 L4 的差值都是同一個臂。
  - 每個 job 都要檢查：L3 臂在各 rate 點的 chunk 決策數必須是 0。不是 0 就回報，並把 L2 補成獨立一臂。
- (d) 的 L2、L3 是兩個獨立臂（8 臂剛好滿）。
- 省下的 (a)(b)(c) L2 槽位拿來跑架構表的臂（n＝1）：rep1 跑 mixed2048，rep2 跑 mixed1024，rep3 跑 muxwise_pub。
- **短 prompt 優先與自適應 chunk 拆開**：
  - 「只有自適應 chunk」只要拿掉 `_kO`，是小的旗標改動，所以拆。這一臂叫 L3c，只在 (d) 有意義，放在架構 job X2（n＝1）。
  - 「只有短 prompt 優先、且受同一觸發條件控制」不是旗標改動：沒有 `VP_PD_CHUNK` 時觸發區塊根本不執行，SJF 會變成永遠開。所以不做。
  - 表上的拆法是：L2 → L3c（＋chunk）→ L3（＋短優先）。L3c 是 n＝1。

## 4. 計分（所有臂同一個參考）

- **SLO 參考固定**，和 L4 控制器用的是同一份：
  - (a)(c)：972794 mixed solo（`g3/ref/972794_g0_mixed_a.solo.json`、`972794_g4_mixed_c.solo.json`）。
  - (b)(d)：974967 mixed solo（`974967_g0_mixed_b`、`974967_g4_mixed_d`）。
- EAGLE3 臂和 FINAL v3 的做法一樣：用**無 spec 的 mixed solo** 當參考，不用自己的 solo。
- 括號附上「同 job B0 solo 當參考」的值，和 976076 的表一樣。
- `src/pd/score_multi.py`，`TBT=step`，套用到**所有臂**：
  - bench_serving 會把多 token 的 SSE chunk 平均攤到每個 token，spec 臂的停頓因此被低估。step 模式把同一 chunk 合回一次送達。
  - 975988／976076 的 `score_v1.txt` 是 token 模式，所以它們的 deadline 數字和這次不能直接比。v1 不受影響，因為 TPOT 是平均值。
- 指標，同一份原始 json：
  - v1 tight（k＝7.5）@90／@99：req/s，另附 good tok/s。
  - deadline k＝3 @90／@99。
  - 固定報告 rate 下的 TTFT P50／P99 與 TBT（step）P50／P99，以及該點的總吞吐（input＋output tok/s、output tok/s）。
  - 報告 rate：**(a) 11、(b) 16、(c) 3、(d) 5**（各負載 v1 段的第一點）。
  - 另報飽和吞吐：網格內 output tok/s 的最大值。
- goodput 是線性內插，超出網格就報 `<x`／`≥x`。
- 百分比一律寫明公式（(臂−基準)/基準）與基準 run。n＝3 之後報中位數與 min–max。
- **「vs mixed」事先登記兩種都報**：
  - 「vs 同 job mixed4096」；
  - 「vs 最佳 chunk mixed」：每個 SLO 家族、每個負載，各自取 mixed1024／2048／4096 裡最高的。mixed4096 用 n＝3 中位數，1024／2048 是 n＝1。
- 架構表的臂都是 n＝1：
  - 有同 job B0 的（槽位臂）報「vs 同 job B0」，也報「vs B0 三 rep 中位數」。
  - X1／X2 只報「vs B0 三 rep 中位數」。

## 5. 錨點與停止規則（rep1 每個 job 結束就檢查）

「明顯落在外面」的界線，事先用歷史最小–最大值往外放約 2%：

| 錨點 | 歷史 | 停止界線（v1 @90%，固定 ref） |
|--|--|--|
| B0 (a) | 15.47（FINAL v2）、15.49（883011）、15.67、15.72（975988） | <15.2 或 >16.0 |
| L3 (a) | 12.71–13.09（BWA_PLAN §4.0′）、12.88、12.97 | <12.5 或 >13.4 |
| L4 (a) | 15.32、15.40、15.41、15.42、15.40（975988） | <15.0 或 >15.8 |
| L3 (c) | 協調者給 3.36–3.64；pdgo 歷史 3.40–3.58 | <3.30 或 >3.70 |

- 只要有一個錨點出界：停，回報，不送下一個 job。
- 以下任一情況也是停止並回報：
  - rc≠0、任一臂有 Traceback；
  - L3 在 (a)(b)(c) 的 chunk 決策 ≠0；
  - trace hash 不一致；
  - 前幾分鐘內不是 8 個 server 都 healthy。
    - 976076 曾經因為 EADDRINUSE 少了一臂。這種情況直接 scancel 整個 job、重送，不從別的節點補。
- 健康檢查沿用 pack5／jsrv：
  - job 開頭看 `clocks_event_reasons`，有 0x8／0x80（HW power brake）的卡不用；
  - fixed GEMM 比 REF_MS 慢超過 5% 的卡也不用。
  - 不用的卡會寫進 `packs/requeue_<job>.txt`。遇到這種情況就回報，不自行補跑。
- 其他錨點（B0 (b)(d)、L3 (b)(d)、L4 (b)(c)(d)）只記錄、不設停止。

## 6. Smoke（送 rep1 前；`packs/pack_lad_smoke.lst`，3 卡，(a)，rate 8／14／16，KEEPTEXT=1）

| 卡 | 臂 | 通過條件（全部要成立） |
|--|--|--|
| g0 | L1 | server log 有 `decoupled loop WITH decode-side overlap`，沒有任何 `[vp_pgraph]`；沒有 Traceback；bench rc 全為 0；重用計數＝0；`lp.json` 的 8×16 greedy token 與 logprob 和 975988 g0 mixed4096 的 `lp.json` **逐位元相同**（975988 的 mixed／pdgo／M2b／Y1 四臂彼此、以及和 883011 mixed，都是逐位元相同） |
| g1 | L4+S（M2b） | 同上的 lp 逐位元相同；EAGLE3 accept length 在 r8／r14 落在 2.40–2.70（FINAL v3：PD+E3 2.50–2.55、mixed+E3 2.59–2.62）；`bwa windows` 的 windows／contended 都 >0；有 `per-length SLO` 與 `evidence cleared` 的 log；population ≥500，而且至少有一筆 stay 或 move 決策 |
| g2 | L4+S 固定 Y1 | yield 次數 >0；沒有 Traceback；accept length 正常（同 g1 的範圍） |

- **BWA 在 spec 下要不要重推常數**，讀碼的判斷如下：
  - M2b 的決策只用到這些：
    - k＝2（信心水準）；
    - N＝(⌊k²⌋＋1)/(1−0.99)＝500（由 @99 計分定義推出）；
    - dwell＝⌈平均 TTFT／窗長 50 ms⌉＋16 窗（Little＋guard 最小檢定）；
    - guard 的 ε；
    - SLO＝計分器 SLO。
  - 這些都和 decode 一步產生幾個 token 無關。
  - 控制器的 TPOT 是 (最後時間−首 token 時間)/(輸出 token 數−1)，按 token 算，所以 spec 下的定義和計分器一致。
  - T_v／T_l 等計時量不進 M2b 的決策（`bwa_ctrl15.M2.observe` 只用 population 和 guard 的 head）。
  - ⇒ **不需要重推任何常數**。
  - Y 階（每 k 次 decode launch 讓出一次）在 spec 下的意思變成「每 k 次 spec 迭代」。這是梯子上的離散位置，不是調出來的常數，控制器依證據選階。
  - smoke 檢查這個機制真的有動：g2 的 yield 次數 >0，g1 有決策。
  - 如果 smoke 顯示需要改任何數值才能運作，就停，回報，不手調。
- 任一條件不成立：停，回報，不送 rep1。

## 7. 執行順序、預算、管理

- 順序：smoke → rep1：(a) → (c) → (b) → (d)。
  - (a) 先跑，因為它帶三個錨點。
  - 每個 job 結束、錨點檢查完，才送下一個。
- rep1 錨點全過後，依協調者 12-09 的指示，不等核准，直接接 rep2、rep3（每個 rep 順序都是 a、c、b、d），然後是 X1、X2。
- 臂到卡的對應：rep r 用 rep1 的順序向左轉 3×(r−1) 格。
- serving job 一次一個。下一個 job 在前一個跑的時候先 stage 好、dry-run 過。
  - 8 卡排隊太久的話，可以拆成兩個 4 卡 job，並在 `LADDER_RESULTS.md` 註明。
- 預估：每個 8 卡 job 約 30–40 分鐘（billing 80，約 200–270 SU）；`--time 01:00:00` 撞滿是 400 SU。
  - smoke 3 卡約 25 分鐘，約 65 SU。
  - 合計：smoke 65＋ladder 12×約 230＋X1 約 230＋X2（4 卡）約 115 ≈ **3,150 SU**。
  - 協調者的預期是 2,800–3,000。超過 3,000 時會先回報。
  - 這次協調者取消了 2,400 的每日停損；仍然不重跑、不加計畫外的臂。
- 每次送出前檢查：
  - `/work` 剩餘空間 ≥10G（12-09 早上有 24G；每臂輸出約 20–45 MB）；
  - stage 檔和本機的 md5 一致；
  - grep stage 好的 pack，確認每臂旗標都在。
- 用 `opsec-submit.sh` 送出（job 名稱去語意化）。刪檔只刪單一完整路徑，不用 glob。
- 送出前查重：沒有既存的 job 用過同一組「臂＋jsrv54＋這個網格」；這次的網格和 L1 base 都是新的。

## 8. 檔案與雜湊（送出前填入，之後不改）

- job 腳本：`jobs/lad_{a,b,c,d}{1,2,3}.job.sh`、`lad_x1`、`lad_x2`、`lad_smoke`。
  - 內容都是 `pack5.job.sh packs/pack_lad_<x>.lst`。
  - 8 卡／4 卡／3 卡，每卡 10 CPU、80G 記憶體，exclude 清單同 975988。
- 雜湊見下方「stage 紀錄」。由送出前的 stage 步驟附加；之後只附加，不改上面的內容。

### stage 紀錄
- 12-09 07:2x stage（nano4 `vp/`）：本機與遠端 md5 逐檔一致（33 檔：pack_lad_*.lst 15、lad_*.job.sh 15、jsrv54、jsrvm2、pack5）。
  - jsrv54 9c9e181a7771a6691864d88a018687b7；jsrvm2 31cb162a9342ecd1af84e7e8309c20d4；pack5 36a8296b4d7acd6f7d18e49bc132cc19。
  - pack md5：
    - pack_lad_a1.lst ce1f279a3aa1d23147109b41f46b4594
    - pack_lad_a2.lst 36f116d5e7cfa145adb6c279caf9b82a
    - pack_lad_a3.lst 62738a3970244c8af3c5e7385a5250fb
    - pack_lad_b1.lst a42cafb3a4d64ee4cd1bf5f22b6da1d0
    - pack_lad_b2.lst cf73e1e649a72c2ed4807b072244b4c0
    - pack_lad_b3.lst 281f565878966858a36f1b2fbbaaaaf1
    - pack_lad_c1.lst 2cb2db6dd135de085010b6ac8e1a661b
    - pack_lad_c2.lst b014d2d1bb770bdd9055befde758f63a
    - pack_lad_c3.lst d4e5c067bcc5607c0f70ddc399d195fd
    - pack_lad_d1.lst 5455be16e26eb876a10dc124785d9ed2
    - pack_lad_d2.lst 4aa0430d420925862c6351de98788093
    - pack_lad_d3.lst 3988d4285cd6aa9d98605cbc13d90eb4
    - pack_lad_smoke.lst 13f21bd3ba012e4d4c00c38fa3653944
    - pack_lad_x1.lst f839fc2003040b46cc79e39a7fa20076
    - pack_lad_x2.lst de46fea626545f299ec5f406c6c582d4
- hook 目錄 sha256（所有 .py／.cu／.json 依檔名排序串接，前 16 碼）：pyhook41 a85cb080732c95b7、pyhook43 3b748d1d7de29a69、pyhook44 b1ed0ae3a6a4713d、pyhook45 a7726bdf8ba6b193。
  - pyhook41/sitecustomize.py 的 md5 e7bfc4843ed3d60c27ce1eb92fb0d285，和 pyhook45/ph41y.py 的生成來源相同。
- dry-run：在 nano4 上 grep stage 好的 smoke／a1／c1／b1／d1 pack，每臂的 ARMS／HOOK／JSRV／RATES／BWA_SLO_REF（檔案存在）／BWA_FIXED 都和 §1、§2、§6 相符。
- 事件：一開始把 L1 base 寫成 `jsrv46`，蓋掉了既有的 P2 版 jsrv46（本機與遠端都蓋到，約 2 分鐘）。已從 git HEAD 還原（遠端 md5 7f76c287…），ladder 改名為 jsrv54。若遠端 jsrv46 原本有未 commit 的改動，已無法還原。

## 修正 A1（2026-12-09 07:40，協調者決定；smoke 996936 之後、rep1 送出之前）

- **原因**：smoke 996936 的 L4+S 不通過。BWA 控制器在 EAGLE3 下沒有啟動（見 `pd/LADDER_RESULTS.md`）。L1 通過。
- **rep1 不跑 L4+S**。它的槽位改跑架構表的臂：
  - (a)(b)(c) 改跑 GC40（`pdspread40_p256_v3`，green ctx 固定切分）；
  - (d) 改跑 mixed2048。
  - 其餘 7 臂、網格、計分、錨點完全不變。
  - pack 由 `mk_ladder_packs.py` 的 `REP1_S` 產生，新的 md5 見下方 stage 紀錄。
- **並行移植**：把 BWA 的啟動／yield／計時 hook 接到 EAGLE3 路徑。
  - 放在**新的 hook 目錄 `src/pyhook55`**，只有 L4+S 臂用。
  - pyhook41／43／44／45 一律不改（sha256 已登記，三個 rep 都要一樣）。
  - 先追實際呼叫路徑，再改。
- **re-smoke 通過條件**（1 卡，只跑 (a)，越省越好）：
  - 有控制器那一行、window／決策 log、`bwa.jsonl`；
  - 固定 Y1 那臂的 yield >0；
  - lp 探針 8／8；
  - accept length 2.40–2.70。
  - 只有 ≤2 卡、在不同節點時才可以和 serving job 並行；否則排在當前 serving job 之後。
- **如果 rep2 開始前 re-smoke 通過**：
  - rep2、rep3 把 L4+S 放回去（用 pyhook55）。
  - 原本在那個槽位的架構臂移到 X job。
  - 每個 workload 再補一趟 L4+S 的 rep1，在最後用最省的排法跑。這是不同 job、不同時間，在 LADDER_RESULTS 註明。
- **如果不通過或來不及**：
  - 三個 rep 都不跑 L4+S，表上標「BWA not wired for EAGLE3」；
  - rep2、rep3 的那個槽位照 rep1 的做法改跑架構臂；
  - ladder 不等這件事。
- X1／X2 的內容等 L4+S 的去留定了再重排（只是把架構臂搬位置，不新增臂）。
- **A1 移植內容（re-smoke 送出前寫定，12-09 08:0x）**：
  - 追到的呼叫路徑：
    - EAGLE3 的 PD prefill 由 pyhook41 的 prefill worker thread 呼叫 `model_worker.target_worker.forward_batch_generation(b, FULL)`，mode＝EXTEND（`src/pyhook41/sitecustomize.py:547`）。
    - pyhook45 只掛在 `forward_batch_split_prefill`，所以控制器沒啟動。
    - decode 的 verify 走 target 的 `decode_cuda_graph_runner.execute`，它就是 `DecodeCudaGraphRunner` 的實例（SGLang `eagle_worker_v2.py` 約 1400 行）。pyhook45 的 decode 計時本來就會涵蓋到。
  - pyhook55＝pyhook45＋一個 wrapper：當 `TpModelWorker.forward_batch_generation` 從非 main thread 被呼叫、而且是 EXTEND 時，套用和 pyhook45 完全相同的 `forward_batch_split_prefill` 邏輯（啟動控制器、rung stream＋rung prefill graph runner、完成計時）。
  - 其他呼叫都不動。沒有改任何常數。
  - sha256（ph41y.py＋sitecustomize.py 串接，前 16 碼）：pyhook55 55dce88cff221355。
  - pyhook45 仍是 a7726bdf8ba6b193（未改）。
  - re-smoke 的 pack：`pack_lad_sm2.lst`（md5 41775f6d…），2 卡，排除 rep1 (a) 所在的 hgpn032。
    - g0：L4+S，r8／14／16，各 1,000 筆。
    - g1：L4+S 固定 Y1，只跑 r14，300 筆。

## 修正 A2（2026-12-09 08:3x；re-smoke 996959 通過，rep2 開始之前）

- **rep2、rep3 的 L4+S 用 pyhook55**（sha256 55dce88cff221355）。臂字串和其他 7 臂都不變。
  - pack 在 rep2、rep3 本來就有 L4+S 這個槽位，所以不必再把架構臂移走。
- **補跑**：每個 workload 補一趟 L4+S（pyhook55）的 rep1，放在 X1。這是**不同 job、不同時間**，和 rep1 其他臂不同 job。報表會註明。
- **X job 重排**（不新增臂，只搬位置）：
  - X1（8 卡）：semi-PD（npdmps50）跑 (a)(b)(c)；L4+S 補跑 (a)(b)(c)(d)；(d) mixed1024。
  - X2（4 卡）：(d) 的 muxwise、semi-PD、GC40、L3c。
- 架構臂覆蓋：
  - (a)(b)(c)：mixed2048（rep1）、GC40（rep1）、mixed1024（rep2）、muxwise（rep3）、semi-PD（X1）。
  - (d)：mixed2048（rep1）、mixed1024（X1）、muxwise／semi-PD／GC40（X2）。
- 新的 pack md5 見下方 stage 紀錄。
  - pack_lad_a2.lst a6b03bb9e6f7c0c1ce980ef7ab4a8b30
  - pack_lad_a3.lst 593f5524bd9fdef20fd9fa3fba73b60f
  - pack_lad_b2.lst a1a23e6d77bc045b8eb3cb5b23b0835a
  - pack_lad_b3.lst 45cac5322c6f4e24889595da7c5381d2
  - pack_lad_c2.lst 99409352eaf755b43912fb2ab46a9f75
  - pack_lad_c3.lst 37090a5e285644b8a44235ea0fb68a08
  - pack_lad_d2.lst ac3578a1b3df494ebef6bb47322e5929
  - pack_lad_d3.lst dc7b21219a4e317dac8f9ebcd9fcdea6
  - pack_lad_x1.lst 120cccdca04c5b578a353d155d3ff1b7
  - pack_lad_x2.lst de46fea626545f299ec5f406c6c582d4

## 修正 A3（2026-12-09；協調者核准；在 rep2 (a) 開始之前寫入）

- **原因**：rep1 (a) 996956 裡 B0+S 的 v1@90 ≥20，撞到 (a) 格點上限 20 req/s，量不出數值。
- **規則**（之後每個 workload 的 rep1 也照這條檢查，在該 workload 的 rep2 之前套用）：
  - 在格點**尾端**追加點，套用到 rep2、rep3 的**全部 8 臂**。
  - 既有的點保持原位置、seed、prompt slice，所以 rep1 的點仍可和 rep2、rep3 比。
- **(a)**：RATES_a 由 `11 12 13 14 15 16 18 20` 改成 `11 12 13 14 15 16 18 20 22 24`，只用在 rep2、rep3。
  - 新加的兩點是 j=8、9（seed 1008、1009），slice k14、k15。
  - jsrv54 依序消耗 slice：warm k0、solo k1、LRATES k2–k5、RATES k6–k15。
- **rep1 補跑**：B0+S (a) 用延伸後的格點補跑一趟，放在 **X2 的第 5 行**（X2 由 4 卡改成 5 卡）。
  - 原本要放 X1，但 X1 已經滿 8 卡，所以改放 X2。
  - 這趟的 trace 和 rep2、rep3 完全相同。它是不同 job、不同時間，報表會註明。
- **slice 生成**：`src/pd/x3_pool_extend3.py`（x3_textlen.py seed 7，n=16000）。
  - 先斷言所有既有 slice 都逐字重現，才寫新檔，且不覆寫任何既有檔：
    - a、b：k0–k13
    - c：k0–k11
    - m：k0–k11，照 800 b＋200 c、`random.Random(100+k)` 的規則
  - 結果 rc=0，全部重現。新檔的 sha256 前 16 碼：
    - a k14 858dbd24eae2f08d、k15 d02afc41081765c3
    - b k14 767901370f8854ad、k15 360612023325c8d6
    - c k12 6ca94ae670631ec9、k13 8718ba96b5eeda8f、k14 c6ddca0159e5728a、k15 f43bfb35da8aabfe
    - m k12 d5fc2ef97c212bd7、k13 28277517e8ab0a2c、k14 62b24a530afb5d5f、k15 26605ad64cf64744
  - 先生成 (b)(c)(d) 的 slice，各 workload 的 rep1 結束後若撞格點上限，就同樣在尾端追加點。
- 新的 pack md5（只有這三個變了，其他照 A2）：
  - pack_lad_a2.lst 3885aefcfcbe34d1fa28c8d8d5cabddd
  - pack_lad_a3.lst 648ce8df014e76d760123747d4218486
  - pack_lad_x2.lst 07f2b4dcaebdd732d45acb2bfe24c206

## 修正 A4（2026-12-09 09:5x；使用者決定：n=1，rep2、rep3 延後）

- **n 改成 1**：每臂每 workload 先跑一次，之後再由使用者決定要不要補重複。原本 §7 的 n=3、rep2／rep3 全部延後（不刪，只是不投）。
- rep2 (a) 997141 已在跑，照原樣跑完。它提供：L4+S (a)（pyhook55）、mixed1024 (a)、B0+S (a) 22／24（A3 延伸格點），以及 B0、B0+S、L1、L3、L3+S、L4 在 (a) 的第二次量測（臂對 GPU 已輪轉）。
- **X1、X2 作廢**，改為 Y1、Y2 兩個 8 卡 job，涵蓋剩下的臂各一次：
  - Y1：L4+S (b)(c)、mixed1024 (b)(c)、muxwise (a)(b)(c)、semi-PD npdmps50 (a)
  - Y2：(d) 的 L4+S、mixed1024、muxwise、semi-PD、GC40、L3c；semi-PD (b)(c)
  - B0+S (a) 的補跑取消（997141 已涵蓋）。
- 臂字串、hook、常數全部不變；(a) 的行用 A3 延伸格點（前 8 點與 rep1 相同 trace）。Y 的每一行和先前已審過的 rep2／X1／X2 行只差 TAG 與 (a) 的格點。
- 這些臂和 rep1 **不同 job、不同時間、不同節點可能**，報表逐臂註明來源 job。
- --time 1:20（依實際 elapsed 計費，寬上限不加成本）。
- pack md5：pack_lad_y1.lst 714f6737f64b7f260582e74b5ce6e4d3、pack_lad_y2.lst 1a6031fba06181b7512fd3d2dc6bf15f
- **semi-PD 的 MPS 範圍（協調者要求核對，Y1／Y2 投遞前）**：
  - `pack5.job.sh:50`：每臂在自己的 subshell 裡 `export CUDA_VISIBLE_DEVICES=<i>`，然後 exec 該臂的 jsrv。
  - `jsrv54.job.sh:256-265`（只有 `npdmps*` 臂走這段）：umask 077 下 `mktemp -d /tmp/$USER/mps.XXXXXX`（700），把 `CUDA_MPS_PIPE_DIRECTORY`／`LOG_DIRECTORY` 指到裡面，再在該 GPU 的 CUDA_VISIBLE_DEVICES 下啟動 `nvidia-cuda-mps-control -d`。所以**每個 semi-PD 臂一個 daemon，只看得到自己那張卡**。
  - 這些 env 只存在該臂的行程樹；其他 7 臂是 pack5 另外 fork 的兄弟行程，不會繼承 pipe env，也不知道私有 pipe 路徑，所以無法 attach。臂結束時 `jsrv54.job.sh:328` 會 quit daemon、刪目錄、unset env。
  - 前例：E2 job 858281（hgpn086）在 g1、g3 同時跑 npdmps50，兩邊各自印出 `MPS daemon (user, pipe dir private)`，即一卡一 daemon，與 Y1／Y2（semi-PD 在 Y1 g7、Y2 g3／g6／g7）一致。
