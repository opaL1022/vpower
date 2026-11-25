# 同卡 PD 計分方式 — v2 草案（2026-11-25；speculative decoding 階段用，尚未凍結）

依據：`pd/SCOREBOARD.md`（v1）。本檔只列改動；沒有列到的規則照 v1，包括 DistServe 派 goodput、k＝7.5／10、90%／99%、good tok/s、Sarathi 派 P99 TBT 容量、比較規則。凍結前要先由 coordinator／使用者確認，凍結後不得在看到結果後改。

## 為什麼要 v2
- v1 的 H200 補實驗用 `random-ids`（隨機 token id）。speculative decoding 的接受率取決於文本：
  - ngram 靠輸出重複 prompt 或先前的片段。
  - EAGLE 系靠 drafter 對真實語言的預測。
- 隨機 token 會讓接受率失真，通常接近 0，所以 spec 臂必須在真實文本上比。

## 工作負載（改動）
- **文本**：本機現成的英文技術散文，不下載任何資料。
  - 來源：venv 內 *.md／*.rst／*.txt，`src/pd/x3_textset.py` 切成約 2,500 字元的段落，只留自然語言散文，共 943 段、約 64 萬 token。
  - prompt 形式：「Summarize and explain the following text:\n\n」加上多段不重複的段落，用模型 tokenizer 切到目標長度（`src/pd/x3_textlen.py`）。
- **長度結構沿用 v1 的 (a)(b)(c)**：
  - (a) 輸入 2048／輸出 256。
  - (b) 輸入 512／輸出 512。
  - (c) 輸入 8192／輸出 256。
  - 輸入用 tokenizer 切到 target−1，實測 2045～2047、511、8186～8191。
  - 輸出固定長度：bench_serving 的 sharegpt dataset 預設忽略 EOS，`--sharegpt-output-len` 指定長度。
- **檔案**：nano4 `/work/$USER/vp/x3/x3_text_{a,b,c}.json`，各 1,200 個 prompt，固定種子 7。
- **到達**：Poisson，固定種子，同 v1。各臂共用同一批 prompt。

## 新增必報欄位
- 接受長度（accept len）與接受率：server log 的 decode 統計，以及 bench json 的 `spec_accept_length`。
- spec 臂與同組態不開 spec 臂的 greedy 輸出一致率。理論上應該完全一致；不一致要列出條數，並判斷是否只是數值順序造成的分岔。

## 已知限制（凍結前要決定是否接受）
- **段落池有限**（2026-11-25 已檢查，job 853910）：互不重疊的 (a) prompt 組（272 個）和現有組的 ngram 接受長度相同或略高（3.00 對 2.93、3.02 對 2.84），沒有高估，所以保留現有組。原本的說明：每個 (c) prompt 約用 14 段，1,200 個 prompt 會重複使用段落。ngram 若用跨 request 的全域語料，會因為「別的 request 出現過同一段」而高估接受率。可以選的處理：
  - (i) 接受，並報 ngram 只用本 request 語料時的對照。
  - (ii) 用更大的本地文本池。
- **文本單一**：都是技術散文加摘要指令，接受率可能高於聊天類負載。
- **門檻**：同 v1，用同 job 最強 colocate 臂（不開 spec）的 solo 值。spec 臂的 solo TPOT 會更低，但門檻不跟著變，以免改善被吃掉。

## 追加限制（2026-11-25 晚）
- **ngram 語料在 server 生命週期內累積，跨 rate 點會洩漏**：同一個 server 依序跑多個 rate，而每個 rate 從同一份 prompt 檔抽樣時，後面的 rate 會遇到前面跑過的 prompt，ngram 幾乎可以照抄先前的 greedy 輸出。實測 PD＋ngram 在 (b) 26 req/s 的接受長度從 2.85 變成 3.6～4.2，達標率從 49% 變成 94%。
- **規則**：spec 臂（尤其是有跨 request 狀態的 ngram）每個 rate 點必須用不重疊的 prompt 子集，或每個 rate 重啟 server。不開 spec 的臂和 EAGLE3 不受影響，但為了公平也一起照做。
