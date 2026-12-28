# 預先登記：decode 的 G2 段是誰在等，拿掉測試框架的 copy 之後，smemfit 的判決還成不成立（2026-12-29，送出前 commit）

程式：`src/pd/g2split.py`、`src/pd/g2split_an.py`、`jobs/g2split.job.sh`（新檔）。`smemfit.py`、`bwattr.py`、`bwattr_k.cu` 不改。

## 起因

- job 1135025：decode 多花的時間有 44～79% 落在「G2 段」，內容是 FP8 量化＋DeepGEMM o_proj＋`xm.copy_(xm0)`。
- G1 段一樣有量化和 DeepGEMM，佔用也一樣大，卻只慢 2.5～2.9 倍。G2 段慢 7～17 倍。兩段的主要差別是 **G2 多一個 copy**。
- 這個 copy 是 microbench 用來還原 MoE 輸入的，`bwattr.py` 也有同樣寫法；serving 的 decode 層沒有這一步。
- `pd/MEASURE.md`「copy engine」：同卡 `cudaMemcpyAsync` 要用 SM，SM 被佔滿時完全不前進。

假設：等的是 copy，不是 DeepGEMM。若成立，「o_proj 最傷」要撤回，而且 1135025 的 T_v、J 都含這個假象，判決要重驗。

## 臂（單卡、單層、連續滿載；其餘同 smemfit）

- decode 變體：`Cc` 有 copy、粗時間戳（同 1135025）；`Cf` 有 copy、每個 op 一個時間戳；`K` 用一般 kernel 做 copy；`N` 沒有 copy（MoE 改成輸出到另一塊記憶體）。
- prefill 變體：`c` 有 copy；`n` 沒有。prefill MoE 內部每個 kernel 也加時間戳。
- C72：7 種組合 × T（2048／8192）× bs（32／128）。
- 無 copy 之下：C96、C80b、C80c，以及 C72 的 duty 0.85／0.70／0.55。
- 每個 rep 86 臂、順序隨機、每種 decode 變體單跑 3 次當參考；最多 4 個 rep，只用完整的 rep。
- 最後用 nsys 跑 4 臂，看 copy 節點實際的起訖。只當佐證，失敗不影響判決。

## 閘門

各設定、以及「輸出到另一塊記憶體」對原寫法，相對誤差 < 5e-3；0x88 出現就停。

## 判準

「多花的時間」＝一起跑的平均 − 同變體單跑的平均。每一條都要求該格**所有 rep** 成立，4 格裡至少 3 格。

1. **誰在等**
   - copy：`Cf`×`c` 裡 copy 佔 G2 段多花時間 ≥ 70%，而且 `N`×`n` 的 G2 段多花時間 ≤ `Cf`×`c` 的 30%。
   - DeepGEMM：DeepGEMM 佔 ≥ 70%，而且拿掉 copy 後 G2 段仍剩 ≥ 70%。
   - 其他情況記為混合。
2. **copy 有沒有灌水**：`N`×`n` 的整層多花時間 ≤ `Cf`×`c` 的 70%，就算有灌水。沒達到代表等待只是搬到下一個 op。
3. **smemfit 重判**（無 copy）：規則同 `docs/smem-footprint-prereg.md`（J 高 0.02 以上、沒有一格低 0.02 以上、同 T_v 下贏 duty 曲線 0.02 以上）。
   - 一處修正：設定的 T_v 若高於所有 duty 點，改和 T_v 最高的那個 duty 點比 T_l。舊規則把這種情況一律當成沒贏。
4. **重現**：`Cc`×`c` 的 T_v 和 1135025 比，差 ≤ 0.05 算重現。T＝2048 已知會跨 job 跳動，只照實記錄。

## 限制

單一節點、單一行程；合成路由；decode attention 是 FA3 page 1。只回答「這個 harness 的損失來自哪裡」，不推 serving 的絕對值。

## 預算

billing 2 ⇒ 10 SU／小時。預期約 7 分鐘 1.2 SU；`--time 00:15:00` 最壞 2.5 SU。

## 跑後補記（2026-12-29，以上內容未改）

- job 1147905 已跑完：判準 1 是「混合」，判準 2 沒過（2／4 格），判準 3 三個設定都不值得，判準 4 四格都重現。詳見 `docs/experiment-ledger.md` 最後一節。
