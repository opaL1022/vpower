# 簡報數字 → run ID 索引（2026-12-09，0 SU）

- 用途：簡報上每個結果數字，都要查得到它的定義、相對誰、哪個 job、原始資料在哪、在什麼設定下量的。
- 「簡報頁」欄**刻意留空**，由使用者填。我們沒有 deck，只能依大綱（`docs/wiki-notes/research/2026-12-02-talk-outline-*.md`）推測哪些數字會上投影片。
- 標記：
  - 【重算】：這次用 `src/pd/score_multi.py` 從本機原始 JSON 重算，與文件數字一致；
  - 【log】：直接從原始 log 讀到；
  - 【文件】：只有文件數字，原始資料讀不到或這次沒重算。
- 全部 n＝1（每臂、每負載、每個 rate 點各跑一次），除非另外註明。
- 單卡兩批 E3 與 BWA 的 pdgo 差距為什麼不同，見 `docs/p18-p19-discrepancy.md`。

## 1. 指標定義（照 `src/pd/score_multi.py` 實際程式碼）

| 代號 | 定義 | 公式（程式碼實作） |
|--|--|--|
| **V1@90／V1@99** | SCOREBOARD v1 tight goodput（req/s） | 逐 request：`TTFT ≤ 7.5·TTFT_solo(L_in)` **且** `mean(ITL) ≤ 7.5·TPOT_solo` 才算達標。<br>`TTFT_solo(L)`：參考 solo 各輸入長度 TTFT 中位數的線性內插。<br>`TPOT_solo`：參考 solo 每個 request 平均 ITL 的 p50。<br>goodput：達標率 ≥90%（或 99%）的最大 rate，在相鄰網格點之間線性內插；超出網格時寫 `<x`／`≥x`。<br>`V1_K` 環境變數只改這個 7.5。 |
| **DL3@90／DL3@99** | deadline k=3（ConfluxServe 型逐 token 期限） | `T_iter = TPOT_solo`。<br>第 0 個 token（首 token）的期限是 `7.5·TTFT_solo(L)`。這個 7.5 **寫死**，不跟 `V1_K`。<br>第 i 個後續 token（i=1,2,…）的期限是 `7.5·TTFT_solo(L) + i·3·T_iter`。<br>到達時間＝TTFT＋累加 ITL。一個 request 有 `len(itls)+1` 個 token，≥95% 準時才算達標。<br>goodput 同上，取 ≥90%／≥99%。 |
| JOINT | joint | 整點判定：該 rate 點全部 token 的 P99 TBT > 5·T_iter 時，達成率記為 0；否則等於 TTFT tight 的達標比例。 |
| SAR5-p99／SAR5-p90 | Sarathi m=5（計分器同時印兩欄） | 整點判定：該 rate 點全部 token 的 `P99`（或 `P90`）`TBT ≤ 5·T_iter`，且 `median(TTFT − TTFT_solo) < 2 s`。報最大的通過 rate。<br>FINAL v3 勝者表的「Sarathi P99 TBT ≤5T_iter」是 p99 欄；E3 頁的「Sarathi m=5 @90%」是 **p90 欄**（數值與計分器 p90 欄一致，例：FINAL v3 (a) mixed 的 p90 欄是 11.00、p99 欄是 1.75） |
| good tok/s | v1 @90 換算 | `V1@90 × 輸出長度`（(a)(c)(d) 256、(b) 512），例：15.49×256＝3,965 |
| TBT 模式 | `TBT=token`（預設）或 `step` | step 會把一次送多個 token 的 chunk 併回一次交付。只影響 spec decoding（EAGLE3）臂的 TBT 類家族。FINAL v3 的 SCENARIOS 用 step 當主要模式；BWA 的 `score_v1.txt` 用 token。mixed／pdgo 兩種模式結果相同【重算】 |

**實際門檻（ms，由參考 solo JSON 算出）【重算】**

| 參考 solo | 用在 | TTFT_solo（≈中位數） | v1 TTFT 上限 | T_iter＝TPOT_solo | v1 TPOT 上限 | DL3 每 token 間隔 |
|--|--|--|--|--|--|--|
| 972794 g0（(a) 固定） | BWA (a)、M2b 控制器 | 2048：36.4 | ≈273 | 3.601 | 27.0 | 10.80 |
| 972794 g4（(c) 固定） | BWA (c) | 8192：146.1 | ≈1,096 | 3.728 | 28.0 | 11.18 |
| 974967 g0（(b) 固定） | BWA (b) | 512：18.7 | ≈141 | 3.539 | 26.5 | 10.62 |
| 974967 g4（(d) 固定） | BWA (d) | 512：18.6／8192：146.1 | ≈140／≈1,096 | 3.534 | 26.5 | 10.60 |
| 883011 g0 | FINAL v3 (a) | 2048：36.9 | ≈277 | 3.608 | 27.1 | 10.82 |
| 866941 g0 | FINAL v3 (b) | 512：18.7 | ≈140 | 3.554 | 26.7 | 10.66 |
| 866942 g0 | FINAL v3 (c) | 8192：145.3 | ≈1,090 | 3.762 | 28.2 | 11.28 |
| 883051 g0 | FINAL v3 (d) | 512：18.8／8192：146.2 | ≈141／≈1,096 | 3.462 | 26.0 | 10.39 |

TTFT 上限是依長度內插的；表上是中位數 ×7.5 的近似值。E3 的參考 solo 讀不到，門檻未知。

## 2. 設定代號

| 代號 | 內容 |
|--|--|
| **H1**（單卡 pack harness） | `jobs/pack5.job.sh`／`jsrvm2.job.sh`＋`jsrv42.job.sh`（M2b 臂用 `jsrv45`）。<br>**模型與硬體**：Qwen3-30B-A3B-Instruct-2507-FP8，1×H200，TP1。<br>**server**：`max_running_requests` 256、`page_size` 256、radix cache 關、MoE config `moecfg_tuned`、`VP_DG_SMS_TABLE=1`。<br>**負載**：真實文本，`TEXTPOOL=1`：第 k 次 bench 用 `x3_pool_<wl>_k<k>.json`，所以 prompt 段由網格位置決定。Poisson 到達。<br>**暖機**：warm 64 筆、rate inf、seed 3（k0）。<br>**solo**：64 筆、concurrency 1、seed 7（k1）。<br>**量測**：低段 `LRATES` 每點 `LNREQ` 筆、seed 1100+j；主段 `RATES` 每點 `NREQ` 筆、seed 1000+j。<br>暖機與量測都以「筆數」定，不是秒數；每點實際秒數見 JSON 的 `duration`。 |
| H1 網格 | (a) 低段 1／2.5／5／8 ×300，主段 ×1000；(b) 低段 2／5／9／14 ×300，主段 ×1000；(c) 低段 0.5／1／1.75 ×150，主段 ×400；(d) 1／2／3／4 ×300＋5／6.5／8／9.5 ×600。主段依臂而不同，見各列 |
| **mixed4096** | SGLang `chunked_prefill_size` 4096＋`--enable-mixed-chunk`，overlap 開，不分離、沒有 spec、沒有 prefill graph 旋鈕 |
| **pdgo**（pd_prio_go，臂名 `pdpriogo_p256_v3_kE_kL_kI_kV4096_kO_kX4_kC`） | 同卡 PD（pdmux，server chunk −1）。<br>**迴圈與排程**：P／D 迴圈解耦（`VP_PDMUX_ASYNC=1`），整卡共用＋decode 高優先 stream（`PRIO=1`），不切 SM。<br>**prefill**：prefill CUDA graph 開（`PGRAPH=1`）；自適應 4096 chunk（`VP_PD_CHUNK=4096`、`VP_PD_ADAPT=4`，pyhook41）＋短 prompt 優先（`SJF=1`）。<br>**decode**：decode 端 overlap（`OVERLAP=1`），decode attention v3。<br>**正確性**：`FENCE=4`、延後釋放（`DEFER=1`）。<br>沒有 spec、沒有 BWA。FINAL v3 的 (b)(c) 是 `_kX3`（pyhook40，`ADAPT=3`） |
| **+EAGLE3**（`_kQ3`） | EAGLE3，num-steps 3、topk 1、draft tokens 4，`--attention-backend fa3`，draft 模型 `eagle3-qwen3-30b-a3b-2507-specforge-nex` |
| **M2b v2** | pdgo＋BWA 控制器 M2b（`bwa_ctrl16`，pyhook45，`_kcM2b`）。控制器 SLO＝計分器 SLO（固定參考 solo）；TTFT 從 API 端算；載入 SLO 時清空證據 |
| **Y1** | pdgo＋固定讓路階 Y1（`_kY1`），不是控制器 |
| **H-E3** | 隊友帳號重跑：據 E3 頁，pyhook41、`moecfg_tuned`、Poisson、radix 關、每點不重疊的 prompt 段、三臂同 job 各一張 GPU。text pool 在新環境重建，內容與 H1 不同。網格、每點 n、seed 都未記錄 |
| **MuxWise 公開版** | 上游 pdmux＋`VP_PDMUX_FIX`＋`--sm-group-num 8`＋MuxWise 分區表：切 SM、CPU 鎖步迴圈、eager prefill |
| **TP2 harness** | `jobs/mg_bwa4.job.sh`。1 個 TP2 slot（2 GPU、10 CPU），各臂依序在同一組 GPU 上跑。<br>網格：(a) 8..32 ×1000、(c) 2..8 ×600；solo 64。hook pyhook47。<br>PD 臂帶結構修法 `_pn_dcap_cg1`：CA grid 上限 108、`NCCL_MAX_CTAS=24`、prefill group 關 custom all-reduce。<br>控制器 SLO＝同 job mixed solo |
| **4 卡 harness** | 4×H200，每個 instance 都是 TP2。M／S 走 sglang-router round robin，D 是 SGLang disagg 1P1D（nixl／cuda_ipc）。<br>網格：(a) 16..64 ×2000、(c) 4..16 ×1200。`MAXRUN` 256（D 的 decode 512）、`TEXTPOOL=1`、`NSOLO=64`。<br>⚠ `pd/MULTIGPU_4GPU_COMPARE.md` §10 寫「4 張 H100 NVL」，但 hgpn030／hgpn003 的 `scontrol` 是 `Gres=gpu:H200:8`、`Features=H200`，文件那句應是筆誤 |

## 3. 單卡主表

### 3.1 FINAL v3（`pd/REPORT.md` §0＝`pd/SCENARIOS.md` FINAL v3，同一批）【重算，v1 全部一致】

- 設定：H1；四臂同 job 同節點（各一張 GPU）；基準＝同 job mixed4096 solo。
- raw：本機 `results/a0/{fra1_883011,fpb1_866941,fpc1_866942,fsm1_883051}_g{0..3}/`。g0＝mixed、g1＝mixed+EAGLE3、g2＝pdgo、g3＝pdgo+EAGLE3。nano4 上是 `/work/$USER/vp/` 下同名目錄＋`pk_<job>_g*.out`。

| ID | 數字 | 指標 | 相對 | job | 臂的主段網格（低段見 H1） | 簡報頁 | 備註 |
|--|--|--|--|--|--|--|--|
| F-a1 | mixed 15.49／15.05；3,965 tok/s | V1@90／@99 | — | 883011 | 14..18 | | |
| F-a2 | mixed+EAGLE3 18.47／18.02（+19.2%／+19.7%） | V1 | mixed | 883011 | 17..21 | | 大綱 p8「colocate＋EAGLE3 贏 19～23%」的下限 |
| F-a3 | pdgo 12.88／10.73（−16.8%／−28.7%） | V1 | mixed | 883011 | 11..15 | | |
| F-a4 | pdgo+EAGLE3 14.17／8.67（−8.5%／−42.4%） | V1 | mixed | 883011 | 14..22 | | |
| F-b1 | mixed 24.43／24.03；12,508 tok/s | V1 | — | 866941 | 22..30 | | |
| F-b2 | mixed+EAGLE3 29.98／28.12（+22.7%／+17.0%） | V1 | mixed | 866941 | 26..34 | | 「19～23%」的上限 |
| F-b3 | pdgo 20.87／16.86（−14.6%／−29.8%） | V1 | mixed | 866941 | 18..26 | | ⚠ pyhook40（`_kX3`）；REPORT §0 寫 pyhook41 不正確 |
| F-b4 | pdgo+EAGLE3 19.95／15.67（−18.3%／−34.8%） | V1 | mixed | 866941 | 16..28 | | pyhook40 |
| F-c1 | mixed 3.34／1.91 | V1 | — | 866942 | 3.5..5（**沒有 r3**） | | @99 1.91 是稀疏網格內插，E3 已推翻 |
| F-c2 | mixed+EAGLE3 4.07／2.57（+21.9%／+34.6%） | V1 | mixed | 866942 | 4..5.5 | | |
| F-c3 | pdgo 3.57／2.75（+6.9%／**+44.0%**） | V1 | mixed | 866942 | 3..4.5 | | **+44% 不要引用**（大綱 §4-4、E3 頁 §3）；pyhook40 |
| F-c4 | pdgo+EAGLE3 4.04／2.75（+21.0%／+44.0%） | V1 | mixed | 866942 | 3.5..5 | | 同上 |
| F-d1 | mixed 8.31／1.00 | V1 | — | 883051 | 5..9.5 ×600 | | @99 1.00 是門檻效應 |
| F-d2 | mixed+EAGLE3 8.24／1.00（−0.8%／0.0%） | V1 | mixed | 883051 | 同上 | | |
| F-d3 | pdgo 7.85／4.17（−5.5%／**+317%**） | V1 | mixed | 883051 | 同上 | | **+317% 不要引用** |
| F-d4 | pdgo+EAGLE3 7.69／4.00（−7.5%／+300%） | V1 | mixed | 883051 | 同上 | | 同上 |
| F-w1 | joint 勝者 pdgo：+56.6%／+51.6%／+94.5%／+48.3%（大綱 p8「+48～95%」）。pdgo 8.30／14.40／1.07／3.10；第二名 5.30（pdgo+EAGLE3）／9.50（mixed）／0.55（mixed）／2.09（mixed） | JOINT @90，勝者對第二名 | 第二名 | 同上四個 | — | | 【重算，`TBT=step`】<br>這組 % **依賴 step 模式**：token 模式下 (a) pdgo+EAGLE3 是 8.60，比 pdgo 8.30 還高。(c) pdgo 用同 job ref 時，token 模式是 1.88、step 模式是 1.07 |
| F-w2 | Sarathi 勝者 pdgo：+46.2%／+39.1%／+84%／+40%（「+39～84%」）。pdgo 9.50／16.00／1.38／3.50；第二名 6.50／11.50／0.75／2.50 | SAR5-p99，勝者對第二名 | 第二名 | 同上 | — | | 【重算，`TBT=step`】整點判定，有門檻效應 |
| F-w3 | DL3 勝者 pdgo+EAGLE3：+16.5%／+4.9%／+14.4%／+26.2%。pdgo+EAGLE3 10.61／15.94／2.46／6.69；mixed+EAGLE3 9.11／15.20／2.15／5.30 | DL3@90，勝者對第二名 | mixed+EAGLE3 | 同上 | — | | 【重算，`TBT=step`】 |
| F-dl | pdgo DL3@90：8.32／9.57／2.06／4.58；mixed 7.14／9.85／1.89／4.38 | DL3 | — | 同上 | — | | 【重算】token 模式 |

### 3.2 E3：MuxWise 同 job 重跑（`docs/wiki-notes/result/2026-12-01-same-job-rerun-confirms-muxwise-*.md` §2）【文件】

- 設定：H-E3，三臂同 job 同節點；基準＝同 job mixed4096 solo。
- raw：隊友私有工作區，**讀不到**。job 的擁有者是隊友帳號；sacct 的 WorkDir 是去語意化的 `w/r/<tag>`，權限 `drwx------`。

| ID | 數字 | 指標 | 相對 | job（節點） | 簡報頁 | 備註 |
|--|--|--|--|--|--|--|
| E3-a | mixed 15.53／15.05；pdgo 13.12（−15.5%）／10.00（−33.6%）；MuxWise 10.30（−33.7%）／9.20（−38.9%） | V1@90／@99 | 同 job mixed | 901480（hgpn036）；MuxWise 高段 10／12 req/s 在 902076 | | MuxWise 兩段來自不同 server 啟動、合併計分 |
| E3-b | mixed 24.17／22.31；pdgo 20.69（−14.4%）／16.86（−24.4%）；MuxWise 7.50（−69.0%）／<2 | V1 | 同上 | 903185（hgpn025） | | |
| E3-c | mixed 3.27／3.03；pdgo 3.36（+2.8%）／2.71（−10.6%）；MuxWise 2.68（−18.0%）／2.29 | V1 | 同上 | 902076（hgpn075） | | 網格「2.5–4.5 稠密」 |
| E3-d | mixed 8.41／3.12；pdgo 7.58（−9.9%）／4.00（+28.2%）；MuxWise 3.46（−58.9%）／<1 | V1 | 同上 | 902655（hgpn075） | | |
| E3-j | joint @90：mixed 1.15／9.50／0.55／2.09；pdgo 8.30／14.40／1.07／4.09 | JOINT | 同上 | 同上 | | TBT 模式未記錄 |
| E3-s | Sarathi m=5「@90%」：mixed 11.00／18.00／2.75／7.25；pdgo 11.50／19.00／2.12／5.75 | **SAR5-p90**（P90 TBT ≤5·T_iter），不是 F-w2 的 p99 版 | 同上 | 同上 | | 不要和 FINAL v3 的「Sarathi +39～84%」（p99 版）放在同一個比較裡 |
| E3-mw | 「MuxWise 四種負載都最差，−18～−69%」（大綱 p8） | V1@90 | 同上 | 同上 | | 同 E3-a～d |
| E3-dl | MuxWise DL3：2.79／<2／1.82／1.72 | DL3@90 | 該 job 的 mixed | **857572／857630（round C）**，不是 E3 | | `single-gpu-cumulative-gains.md` ※1：E3 本身沒有報 DL3 |

### 3.3 BWA M2b v2 四場景表（`pd/BWA_PLAN.md` §4.0⁗）【重算＝`score_v1.txt`】

- 設定：H1，各場景 4 臂同 job 同節點；基準＝固定參考（(a)(c) 972794、(b)(d) 974967 的 mixed solo）。用同 job ref 時 @90 差 ≤0.12。
- raw：本機 `results/g3/ac_975988/`、`bd_976076/`、`by1_976242/`（`g*/…r*.json`、`pk_g*.out`、`score_v1.txt`）。nano4 上是 `/work/$USER/vp/bHaa1_975988_g*`、`bHac1_975988_g*`、`bHbb1_976076_g*`、`bHbm1_976076_g*`。
- 主段網格：(a) 11..16、(b) 16／19／22／25／28、(c) 3..5、(d) 5..9.5。

| ID | 數字（V1@90／@99；DL3@90／@99） | 相對 | job | 簡報頁 | 備註 |
|--|--|--|--|--|--|
| B-a | mixed 15.72／15.07（7.05／5.20）；pdgo 12.97／10.73（8.32／8.02）；**M2b 15.40／10.50（8.32／8.02）**；Y1 15.43／15.04（6.50／5.15） | 固定 ref | 975988 g0–g3（hgpn079） | | |
| B-b | mixed 23.69／22.15（9.85／9.08）；pdgo 20.92／17.20（9.57／9.06）；**M2b 22.23／16.96（9.56／9.06）**；Y1 22.25／19.26（7.73／5.27） | 固定 ref | 976076 g0–g2（hgpn018）；Y1 在 976242（hgpn003，不同節點） | | 976076 的 Y1 臂 EADDRINUSE 沒跑成 |
| B-c | mixed 3.15／3.01（1.91／1.23）；pdgo 3.58／3.00（2.06／1.78）；**M2b 3.36／2.75（2.05／1.78）**；Y1 3.24／3.02（1.97／1.38） | 固定 ref | 975988 g4–g7 | | M2b 另一趟 975525：3.64／3.03（沒有同 job mixed）。pdgo (c) 雙峰見 p18-p19 文件 §4.3 |
| B-d | mixed 8.30／1.50（4.36／2.50）；pdgo 7.76／4.00（4.59／3.12）；**M2b ≥9.5／4.17（4.59／3.20）**；Y1 ≥9.5／7.00（4.36／3.08） | 固定 ref | 976076 g4–g7 | | ≥9.5＝網格上限。mixed @99 1.50 在門檻效應區 |
| B-Δ1 | **BWA 前→後，對 mixed @90：(a) −17.5%→−2.0%；(b) −11.7%→−6.2%；(c) +13.7%→+6.7%；(d) −6.5%→≥+14.5%** | 同 job mixed | 975988／976076 | | **一批數字，多處引用**（見 §7） |
| B-Δ2 | @99 對 mixed：(a) −28.8%→−30.3%；(b) −22.3%→−23.4%；(c) −0.3%→−8.6%；(d) +167%→+178% | 同上 | 同上 | | (d) 的 % **不要引用**（mixed 1.50 是門檻效應） |
| B-Δ3 | M2b 對 pdgo @90：+18.7%／+6.3%／−6.1%／≥+22.4%；@99：−2.1%／−1.4%／−8.3%／+4.3%；DL3 差 ≤0.5% | 同 job pdgo | 同上 | | 與 B-Δ1 用同一組 pdgo、mixed 臂 |

## 4. 累積效益（`docs/single-gpu-cumulative-gains.md`）

- 表 1（錨點）與一行版全部是 §3.2（E3）與 §3.3（BWA）的數字重排，**不是新量測**。下表只列表 2 裡 §3 沒涵蓋、可能上投影片的步驟。
- 表 2 其他步驟的去處：#1 → §5 M-LOOP；#3 的 96.5→44.7 → §5 M-TTFT2；#10 → §3.1；#13 → §3.3。
- **沒列進本索引的步驟**（需要時回 `single-gpu-cumulative-gains.md` 表 2 查）：#0（沒有 goodput）、#2、#2″、#2′、#3‴、#3′、#5、#5′、#6、#7、#8、#11、#12、#12″。
- 這些步驟只核對了它們在 repo 文件裡的出處，原始 JSON 沒有重算【文件】。

| ID | 數字 | 指標 | 相對 | job | 出處 | 簡報頁 | 備註 |
|--|--|--|--|--|--|--|--|
| G-0′ | MuxWise 公開版（舊）：(a) −33.2%、(b) −64.1%、(c) −24.6% | V1@90 | 同 job mixed | 849099／849100／849101（MR128、合成文本） | `pd/A0.md:552-585` | | 舊 harness；簡報請用 E3 那一組 |
| G-3 | prefill graph：同 job 優先權對分區 (a) +4.3%、(c) +21.6% | V1@90 | pd_spread_g | round I 849677 等 | `pd/A0.md:680-718` | | |
| G-4 | decode attention v3：(a) +8.4% | V1@90 | 同 job pd_prio_g | round J 850466／570／571 | `pd/A0.md:741-775` | | |
| G-9 | (d) 切 chunk＋SJF：5.39→7.69（+42.7%） | V1@90 | 同 job 原版 pdgo | 863923 | `pd/SCENARIOS.md:1086-1100` | | raw 在本機 `results/a0/ckdm1_863923_g*` |
| G-12′ | M2b 第一張同 job 表：(a) −2.2%、(c) +7.9% | V1@90 | 同 job mixed | 974399 | `pd/BWA_PLAN.md:90-127` | | 被 §3.3 取代 |

## 5. 機制數字

| ID | 數字 | 定義 | 基準 | job | raw | 設定 | n | 簡報頁 | 備註 |
|--|--|--|--|--|--|--|--|--|--|
| M-E7a | **eager prefill 的 GPU 有 66.9% 時間在等 CPU**；graph 10.4% | 每次 prefill burst（prefill stream 上 kernel 間隔 >5 ms 就切開，只算 >100 顆 kernel 的 burst）：空檔／時間窗，取中位數 | 同臂，graph 開對關 | 903479（hgpn017） | 隊友私有工作區，讀不到 | 30B，pdgo（graph）對 pdgo `_nopg`（eager），solo 2048/256。nsys `--trace=cuda --cuda-graph-trace=node`，solo 開始後 10 s 起錄 25 s | burst 15（graph）／14（eager） | | 【文件】E3 頁 §4。nsys 對 eager 的擾動沒量，66.9% 應讀成「約」 |
| M-E7b | **「90→30 ms」＝每次 prefill 的時間窗：eager 90.0 ms、graph 30.3 ms** | 同上，時間窗中位數 | 同上 | 903479 | 同上 | 同上 | 同上 | | 大綱 p7「eager 90 ms 裡只有 30 ms 在算」：30 指 eager 的 kernel 忙碌 29.8 ms，不是 graph 的時間窗 30.3。兩個 30 不同，說的時候要分清楚 |
| M-E7c | **「等約 60 ms」＝eager 空檔 60.1 ms**（graph 3.1 ms） | 時間窗 − kernel 忙碌 | 同上 | 903479 | 同上 | 同上 | 同上 | | |
| M-E7d | kernel 忙碌 29.8（eager）對 27.1 ms（graph）；約 1,100 顆／次；graph 內 80% 對 0% | 同上 | 同上 | 903479 | 同上 | 同上 | 同上 | | |
| M-TTFT1 | solo TTFT：mixed 35.88、pd graph 36.70、**pd eager 86.54 ms** | 64 個 solo request 的中位數（不開 nsys） | 同 job 三臂 | 903951（hgpn021） | 隊友私有工作區 | 30B，2048 輸入，H-E3 | 64 | | 【文件】E3 頁 §4、§5 |
| M-TTFT2 | solo TTFT **96.5 → 44.7 ms**（pd_prio → pd_prio_g） | solo 64 個 request 的 TTFT 中位數 | 同 smoke 的 pd_prio（eager） | smoke 849018、849056 | 本機 `results/a0/a0gid_849018_g0`、`a0gid_849056_g0` | 舊版（pyhook7 ASYNC 時期）、(a) 2048 輸入、prefill graph 26 個檔位、**logits buffer 共用問題修正前** | 64 | | `pd/A0.md:536`；`pd/REPORT.md` §3 也引用（同一批）。舊組態，比 M-TTFT1 早 |
| M-E8 | graph 省下的 solo TTFT：8B 2048 輸入 +2.65 ms（+6.8%）；8B 512 輸入 +21.70 ms（+129%）；30B 2048 輸入 +49.84 ms（+136%） | solo TTFT 中位數，eager − graph | 同模型同輸入的 graph 臂 | 8B：902157、902920、903395、904455；30B：903951 | 隊友私有工作區 | Qwen3-8B-FP8／30B，H-E3 | 64 | | 【文件】E3 頁 §5；大綱 p7「8B 只省 2.7 ms，MoE 省約 50 ms」 |
| M-82 | 「eager prefill 每次約 82 ms CPU，與 token 數無關」 | 每次 prefill 呼叫的 CPU 時間 | — | **沒有單一 job**：出自 A0 主比較（2026-11-24 02:54～04:00，9 個 job，「只用現有 log」） | — | 舊組態（pd_prio，eager prefill） | — | | 出處 `README.md:1189`（A0 主比較節）；`pd/REPORT.md` §3、TODO 頁 D3（寫「約 80 ms」）也引用。沒寫是哪個 job、哪段 log。有明確 job 的同類數字是 S7 641006 的「`run_batch` 約 68 ms」 |
| M-S7 | 鎖步迴圈：ITL p50 12.68、p90 72.6、p99 75.0 ms（default）；`run_batch` 約 68 ms／次 | bench_serving ITL 百分位；pyhook3 計時 | 無 pdmux：p99 235.8 | 641006（hgpn001） | 本機 `results/641006/`（`default_r0.json`、`s7.out`） | 30B FP8，512/512，320 req @10 req/s，pdmux 預設 budget，eager prefill，鎖步迴圈 | 1 | | 【文件】README S7 |
| **M-LOOP** | **ITL p99 73.7 → 19.3 ms（−74%）** | bench_serving 的 P99 ITL（逐 token 平攤） | 同 job 的 sync（鎖步）臂 | 642022（hgpn015；641994 失敗） | 本機 `results/642022/s8b_head.out`、`s8b_tail.out` | 30B FP8，512/512，320 req @10 req/s，ABBA（sync r0、async r0、async r1、sync r1），eager prefill，沒有 graph、沒有 spec | 每臂 2 | | 【log】sync 73.00／74.28（平均 **73.64**，四捨五入是 73.6，不是文件寫的 73.7）；async 19.32／19.32。−73.8%。吞吐 +1.5%，TTFT p50 +18 ms。大綱 p6「約 73 ms → 19 ms」 |
| **M-SPIKE** | **「3.8 → 74 ms」TBT 尖峰** | — | — | **找不到** | — | — | — | | 搜尋範圍：vpower repo 目前的 `docs/`、`pd/`、`README.md`、`pd/README.md`、`mini/`；vpower 全部分支、全部歷史的 `*.md`（`git log --all -S`、逐 commit `git grep`）；大綱頁的 git 歷史（只有一個版本，不含此數字）；team wiki 的 `wiki/`、`domains/`；Obsidian vault。都沒有「3.8」接「74」的寫法。可能的拼法（未證實）：solo TPOT／T_iter 約 3.5–3.8 ms，對上鎖步時的 ITL p99 74.3（642022 sync r1）或 75.0（641006）。來源確認前不要用 |

## 6. 多卡

### 6.1 TP2（2 GPU）：990023（hgpn003，2 h 15 m）【文件＋log：`results/mg/bw4s_990023/mg_gate5.txt`】

- raw：本機 `results/mg/bw4s_990023/`（`mg_gate5.txt`、`job_out.txt`）；nano4 `/work/$USER/vp/bw4s*_990023*`。
- 設定：TP2 harness；基準＝同 job TP2 mixed；n＝1；GATE5 PASS、0 HANG。

| ID | 數字（V1@90／@99；DL3@90／@99，req/s） | 相對 mixed | 簡報頁 | 備註 |
|--|--|--|--|--|
| T-a-m | mixed 25.10／24.11；12.52／10.11 | — | | mixed 的 (a) DL3 @99 跨 job 會動（989904 是 12.00） |
| T-a-p | PRIO+fix 21.80／16.57；14.17／12.22 | −13.1%／−31.3%；+13.2%／+20.9% | | |
| T-a-b | **BWA+fix 24.19／20.20；14.07／12.21** | **−3.6%**／−16.2%；+12.4%／+20.8% | | BWA 對 PRIO：+11.0%／+21.9%；−0.7%／−0.1% |
| T-c-m | mixed 5.57／5.06；3.28／3.03 | — | | |
| T-c-p | PRIO+fix 5.92／5.08；3.77／3.08 | +6.3%／+0.4%；+14.9%／+1.7% | | |
| T-c-b | **BWA+fix 6.20／5.06；4.02／3.10** | **+11.3%**／0.0%；+22.6%／+2.3% | | BWA 對 PRIO：+4.7%／−0.4%；+6.6%／+0.6% |

### 6.2 4 卡（`pd/MULTIGPU_4GPU_COMPARE.md` §9.3、§9.6、§10）【文件】

- raw：nano4 `/work/$USER/vp/cmp4a_990331/`、`cmp4c_990331/`、`cmp4a_990331_mp/`、`cmp4b_991222/`；不在本機 repo。
- 設定：4 卡 harness；n＝1；990331 在 hgpn030、991222 在 hgpn003。

| ID | 數字（4 卡合計 req/s；括號每卡） | 指標 | 相對 | job | 簡報頁 | 備註 |
|--|--|--|--|--|--|--|
| Q-a | M 57.06、S 55.93、D 34.31（V1@90）；M 25.25、S **32.30**、D 31.41（DL3@90）；@99：M 56.09／21.71、S 41.41／24.94、D 24.18／24.35 | V1、DL3 | 同 job M（mixed×2） | 990331 | | S 對 M：V1@90 −2.0%、DL3@90 +27.9%；S 對 D：DL3@90 +2.8%。M′ 重跑差 ≤0.9% |
| Q-c | M 12.21、S **14.09**、D 7.27（V1@90）；M 7.92、S **10.35**、D 8.77（DL3@90）；@99：M 10.73／6.19、S 12.12／10.01、D 5.60／6.08 | 同上 | 同上 | 990331 | | S 對 M：+15.4%／+30.7%；S 對 D：DL3@90 +18% |
| Q-ph | 整條 trace 的 k=3 達標率：S **0.953**、D 0.229、M 0.637（M 依 gate 作廢）；v1：S 1.000、D 0.325、M 1.000 | 整段達標率（不是 goodput） | — | 991222 | | trace：C 8.547／B 23.66 req/s 交替 6 段，共 11,595 筆，名目 720 s，4 個 client。D 的 B 段 k=3 0.02–0.03，P 對 util 25%、D 對 97% |

## 7. 重複引用（同一批數字出現在多處，不是多次驗證）

| 數字 | 實際批次 | 出現位置 | 注意 |
|--|--|--|--|
| **(a) −17.5% → −2.0%** 等 BWA 前→後四格 | 975988／976076 一批 | `pd/BWA_PLAN.md:200`；`docs/single-gpu-cumulative-gains.md` 表 1（第 33 行）與一行版（第 95 行）；`docs/pd-comparison-summary.md`（M2b 列 −2.0%／−6.2%／+6.7%／≥+14.5%） | 同一批，不能說「兩處驗證」。M2b 對 pdgo（+18.7% 等）也用同一組 pdgo、mixed 臂 |
| (a) −17.5% | **另一批**：round 5′ 851984（DG 表，`single-gpu-cumulative-gains.md:77`） | 與上一列數字相同只是巧合 | 不要把兩個 −17.5% 當成重現 |
| pdgo「BWA 前」 | **兩批**：E3（−15.5%／−14.4%／+2.8%／−9.9%）與 BWA（−17.5%／−11.7%／+13.7%／−6.5%） | cumulative-gains 表 1 與一行版 | 兩批獨立，但 harness 不同（E3 的 pool 重建），差異見 p18-p19 文件 |
| MuxWise −33.7%／−69.0%／−18.0%／−58.9% | E3 一批 | E3 頁 §2、cumulative-gains、`pd-comparison-summary.md`、大綱 p8「−18～−69%」、TODO 頁 E3 列 | 同一批 |
| FINAL v3 主表 | 883011／866941／866942／883051 一批 | `pd/REPORT.md` §0、`pd/SCENARIOS.md` FINAL v3、`results/a0/final_summary.md`、大綱 p8 | 同一批。REPORT §0 寫「pyhook41」，(b)(c) 實際是 pyhook40 |
| TP2 −13.1%／−3.6%／+11.3% 等 | 990023 一批 | `pd/MULTIGPU_P2_DESIGN.md` §51.1、cumulative-gains 附錄、`pd-comparison-summary.md` | 同一批 |
| 4 卡 S／M／D | 990331（＋991222） | MULTIGPU_4GPU_COMPARE §9.3、§10、`pd-comparison-summary.md` | 同一批 |
| ITL p99 73.7→19.3 | 642022 一批 | README S8、cumulative-gains #1、大綱 p6、colocate 頁 §1 | 同一批；73.7 應為 73.6 |
| (c)／(d) @99 更正（−10.6%、+28.2%） | E3 一批 | E3 頁 §3、TODO 頁 | 同一批 |
| solo TTFT 96.5→44.7 | 849018／849056 smoke | `pd/A0.md:536`、REPORT §3、TODO 頁 D3 | 舊組態；E7／E8 的 86.54→36.70 是另一批（903951） |

## 8. 大綱上其他數字（只追到出處頁，沒有回到 run）

| 大綱頁 | 數字 | 引用的出處頁 | 狀態 |
|--|--|--|--|
| p5 | MPS 50/50、鄰居跑 GEMM，SGLang E2E 慢 90% | `2026-11-23-sm-partitioning-does-not-isolate-power-*` §1 | 未追 job |
| p5 | HBM 頻寬干擾 +59～112%（MP2／S13） | 同上；大綱自己註明「百分比定義上投影片前回 repo 確認」 | 未追 job，定義待確認 |
| p5 | pdspread40 prefill 被拉長 ×1.23～1.32 | colocate 頁 §2 | 未追 job |
| p9 | 過載吞吐差 −3.2%～+0.5%、每 request 能耗差 1～5%、prefill 慢 ×1.65～2.0 | colocate 頁 §2 | 未追 job |
| p10 | mini（AMD APU）(b) +47%、(a) −59%、(d) −48%；V100 (a) −23%、(b) +51% | `pd/REPORT.md` §0 跨平台、`pd/README` 階段 1／2 | 不是 nano4 job，未追 run 目錄 |
| 註 | mixed4096 比 chunk8192 高 10～19%；(a) 13 req/s P99 TBT 101 對 53 ms | `pd/A0_text.md` 同節點總比較 | 未追 job |

## 9. 找不到或有問題的數字

1. **「3.8 → 74 ms」TBT 尖峰**：找不到原始 run 與條件（§5 M-SPIKE）。
2. **「eager prefill 約 82 ms CPU」**：出自 `README.md:1189`（A0 主比較，9 個 job），沒寫是哪個 job（§5 M-82）。有明確 job 的是 S7 的約 68 ms（641006）。
3. **73.7 ms**：642022 的兩個 sync 臂平均是 73.64 ms，應寫 73.6（或寫兩次的 73.0／74.3）。
4. **E3／E7／E8 的原始資料**：在隊友私有工作區，本帳號讀不到。數字只能引用文件，計分條件（例如參考 solo 的門檻）無法核對。
5. **4 卡文件寫「H100 NVL」**：節點是 H200（`scontrol`），應該是筆誤。
6. **REPORT §0「PD 臂是 pyhook41」**：FINAL v3 的 (b)(c) 是 pyhook40（`_kX3`，pack log 的 `PYTHONPATH` 與 `VP_PD_ADAPT=3`）。
