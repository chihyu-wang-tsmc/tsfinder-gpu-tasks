# tsfinder 的 GPU 任務：第一批

這裡是第一批要用顯示卡跑的 DFT 工作，用來檢查 tsfinder 找到的過渡態候選。要算的結構、執行腳本和說明都在 [batch1-kit](batch1-kit/README.md)。

| 批次 | 內容 | 估計時間 | 狀態 |
|---|---|---|---|
| [第一批](batch1-kit/README.md) | rxn1 到 rxn4 的 19 個候選 | 在 80 GB 的 A100 上約 5 小時 | 算完了 |

其他工作各有自己的 repo：

| 工作 | 內容 |
|---|---|
| [tsfinder-gpu-tasks-model](https://github.com/chihyu-wang-tsmc/tsfinder-gpu-tasks-model) | 用 eSEN 和 UMA 估計第一批的候選精修以後會降多少，不做 DFT |
| [tsfinder-gpu-tasks-batch2](https://github.com/chihyu-wang-tsmc/tsfinder-gpu-tasks-batch2) | 用 DFT 試算 10 個新反應 |
| [tsfinder-gpu-tasks-rxn3](https://github.com/chihyu-wang-tsmc/tsfinder-gpu-tasks-rxn3) | 用 DFT 把 rxn3 的 `s0`、`s4` 精修到底，算完了 |

`model-kit` 資料夾是模型估計原本放的地方，留給已經開始用的人。

## 怎麼開始

先準備好你跑通過的那一份 tsfinder，然後照[第一批的說明](batch1-kit/README.md)做。順序是：

1. 把這個 repo 下載到 tsfinder 資料夾旁邊。
2. 核對檔案，幾秒鐘就好。
3. 先只算 `rxn1_s0`。它的答案是已知的，印出「相符」再開始算其他的。

結果會存在 `batch1-kit/out`，留在你那邊就好，不用傳。算完請執行[核對腳本](batch1-kit/README.md#算完怎麼核對)，把畫面告訴我們。`out` 不會被 git 記錄，不用擔心不小心推上來。
