# 單卡 ladder campaign 結果（2026-12-09 起；登記見 `pd/LADDER_PREREG.md`）

- 每個 job：job id、臂→卡、節點、時長、SU（sacct billing×h×5）、錨點判定、主要數字。
- 計分：`score_multi.py`，`TBT=step`，ref 固定為 972794（(a)(c)）／974967（(b)(d)）的 mixed solo。括號內是同 job B0 solo 當 ref 的值。
- % 一律寫明公式與基準 run；n＝3 之後報中位數（min–max）。

## job 紀錄

| job | 內容 | 節點 | 時長 | SU | 錨點／判定 |
|--|--|--|--|--|--|

## 附註：jsrv46 誤蓋事件的核對（12-09）

- 結論：**沒有遺失**【推論，證據強】。
- 沒有凍結副本：opsec-submit 只複製外層 job 腳本，不複製它呼叫的 jsrv46。所以沒有逐位元的對照物。
- 用過 jsrv46 的 job：977128、977167、977414、977535、977605，都在 12-06 09:32–12:00。
  - git HEAD 最後一次改 jsrv46 是 5761890b（12-06 11:02）。
  - 977414（11:02:21）是同一分鐘送出的，977535、977605 在這之後。
- jsrv47（nano4 上 12-06 12:41 建立，最後一個 jsrv46 job 之後）是從 jsrv46 複製出來的。
  - 它和 HEAD 的 jsrv46 比，只差 jsrv47 自己標註的三處（`_pn`、`_fuse` 與 SRV_XARGS 的接法）。
  - 所以當時遠端的 jsrv46 內容＝HEAD。之後沒有任何 job 再用 jsrv46。
- 遠端已用 HEAD 版還原（md5 7f76c28759882e50ce00ce76f6fbf730）。
