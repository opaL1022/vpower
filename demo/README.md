# Demo 影片的製作檔

課程 demo 影片（約 4 分 48 秒）用到的所有原始檔。影片本身另外繳交，不放在 repo 裡。

## 說明段：Manim 動畫（`scenes/`）

用 [Manim Community](https://www.manim.community/) 0.22 產生，每一段是一個 `Scene`。

| 檔案 | 內容 |
|--|--|
| `snippets.py` | 畫面上的程式碼：從 `src/` 真實原始檔抽出主要邏輯，拿掉註解、log、統計與除錯分支，`...` 表示省略 |
| `scenes.py` | 各段動畫（問題、八個實作重點、實跑結果、正式結果、AI 使用、結尾） |
| `common.py` | 字型、色票、程式碼區塊與高亮的共用函式 |
| `narration.txt`、`live_narr.txt` | 字幕（也是旁白稿）；實跑段的字幕逐句指定時間 |
| `assemble.py` | 依各段長度產生字幕檔，並列出串接順序 |

```bash
manim -q h scenes.py -a                                 # 1080p30，輸出到 media/videos/scenes/1080p30/
python assemble.py <實跑片段.mp4> live_narr.txt out    # 產生 out/list.txt 與 out/demo.srt
ffmpeg -f concat -safe 0 -i out/list.txt -vf "subtitles=out/demo.srt" out/demo.mp4
```

## 實跑段：nano4 上的 B0 對 L4S（`live/`）

| 檔案 | 內容 |
|--|--|
| `demo.job.sh` | Slurm job：兩張 H200，B0 與 L4S 各一張，負載 d，rate 8／9.5／11；設 `VP_BARRIER` 讓兩臂每個階段同時開始 |
| `probe.py` | 每個 rate 開始 25 秒後，對兩邊同時送同一個串流 chat 請求（temperature 0），把吐出的字寫進 log |
| `view.sh` | 在登入節點開 tmux：串流輸出、SGLang server log、`bench_serving` 結果、`nvidia-smi dmon`，全部是工具的原生輸出 |
| `cut.sh` | 把錄影剪成加速、原速、停格加框的片段 |

`run/bench.sh` 的同步點 `VP_BARRIER` 只給 demo 用，不設時行為不變。

這次實跑（job 1105658）的數字與限制記在 [`docs/experiment-ledger.md`](../docs/experiment-ledger.md)；正式結果見 [`docs/final-results.md`](../docs/final-results.md)。
