# 第一批任務：用 DFT 查 19 個過渡態候選

請用 DFT 查 19 個候選。每個候選是一次獨立的計算，用一張顯示卡，可以分給很多張卡同時算。在 80 GB 的 A100 上，rxn1、rxn2 的 10 個一共花了 2 小時；rxn3、rxn4 的 9 個比較大，估計一共 3 小時左右。

**rxn3、rxn4 請用 80 GB 的卡。** rxn1、rxn2 在 40 GB 的卡上就跑得動。

**算完不用傳資料夾。** 執行[核對腳本](#算完怎麼核對)，把畫面告訴我們就好。

## 為什麼要算

AI 模型替四個反應猜了很多過渡態。我們想知道哪些通得過 DFT，但這 19 個的紀錄都不完整：有的兩側只由模型判斷過，有的是用舊的 DFT 設定算的，有的還沒算過。這一批用同一套設定、同一個標準重新查一次，結果有兩個用途：

- 確認四個反應現在的答案站得住腳。
- 當作考題的標準答案，看語言模型能不能先挑出值得送 DFT 的候選。

**不通過也是有用的結果，不用重跑。**

## 先告訴我們三件事

不用等我們回覆，可以直接開始。這三件事是用來安排後面幾批工作的。

1. 顯示卡的型號和記憶體大小，大概可以同時用幾張。
2. 一個工作最多可以跑多久。
3. 你跑 rxn4 時用的是哪一份 tsfinder（git 版本或下載日期），還有當時 `certify` 那一行完整的指令。

## 用哪個版本

- **你跑通 rxn4 的那一份 tsfinder 就可以，不用更新，也不用等草稿 PR 合併。** 草稿 PR 3 只改了 eSEN 的載入方式，DFT 的部分和 master 一樣。
- 這一批只用 DFT，不需要 eSEN、UMA，也不用下載模型。
- 環境裡要有 `ase`。完整安裝的 tsfinder 本來就有；如果只裝了 DFT 用的套件，請補裝 `ase` 3.29.0。
- 腳本一開始會核對 DFT 設定。不是 ωB97X + D3(BJ)/6-311+G(d,p) 就會停下來，不會算錯設定。

## 步驟

下面的指令都在 tsfinder 資料夾裡執行。如果你跑 `certify` 時，前面不是 `uv run --extra gpu --extra embed`，請換成你當時用的那一段。

**1. 下載這個 repo。** 放在 tsfinder 資料夾旁邊，兩個資料夾要在同一層。在 tsfinder 資料夾裡執行：

```bash
git clone https://github.com/chihyu-wang-tsmc/tsfinder-gpu-tasks ../tsfinder-gpu-tasks
```

如果你下載下來的資料夾不叫 `tsfinder-gpu-tasks`，請把下面指令裡的名稱換掉。

**2. 核對檔案。** 幾秒鐘就好，不會用到顯示卡：

```bash
uv run --extra gpu --extra embed python ../tsfinder-gpu-tasks/batch1-kit/certify_one.py --check
```

最後一行應該是「19 個候選都和專案的反應相符」。

**3. 先只算 `rxn1_s0`。** 它的答案是已知的，用來確認你的環境和我們的結果一致：

```bash
uv run --extra gpu --extra embed python ../tsfinder-gpu-tasks/batch1-kit/certify_one.py rxn1_s0
```

十分鐘左右會印出「和專案的紀錄（1 個虛頻，-1257 cm-1，+1.664 eV）相符」。看到「相符」就可以在其他卡開始算別的候選，這張卡等 `rxn1_s0` 算完再接下一行。如果印出「不符」，請先停下來告訴我們。

**4. 算其他 18 個。** 一張卡一行，一行可以放好幾個候選，會照順序算。例如有 4 張卡：

```bash
CUDA_VISIBLE_DEVICES=0 uv run --extra gpu --extra embed python ../tsfinder-gpu-tasks/batch1-kit/certify_one.py rxn2_s0 rxn2_s1 rxn2_s2 rxn2_s3 rxn2_s4 rxn1_s1
CUDA_VISIBLE_DEVICES=1 uv run --extra gpu --extra embed python ../tsfinder-gpu-tasks/batch1-kit/certify_one.py rxn1_s2 rxn1_s3 rxn1_s4 rxn3_s1b rxn3_s2 rxn3_s5
CUDA_VISIBLE_DEVICES=2 uv run --extra gpu --extra embed python ../tsfinder-gpu-tasks/batch1-kit/certify_one.py rxn4_s0 rxn4_s1 rxn4_s2
CUDA_VISIBLE_DEVICES=3 uv run --extra gpu --extra embed python ../tsfinder-gpu-tasks/batch1-kit/certify_one.py rxn4_s3 rxn4_s4 rxn4_s5
```

- 一張卡同時只跑一行，同一個候選不要同時開兩次。
- 中斷了就再執行同一行。每一步都存在硬碟，算過的不會重算，所以工作有時間上限也沒關係。
- 用排程系統的話，一個工作放一個候選最簡單。
- 任務包可以整個搬到別的地方執行，結果會存在搬過去的那個資料夾裡。
- PySCF 會寫暫存檔，請把 `TMPDIR` 設在運算節點自己的硬碟，不要設在網路硬碟，不然會慢很多。

**5. 看進度。** 隨時可以執行，不影響正在算的工作：

```bash
uv run --extra gpu --extra embed python ../tsfinder-gpu-tasks/batch1-kit/certify_one.py --list
```

## 19 個候選

時間是在 80 GB 的 A100 上，怎麼來的寫在最後。

| 候選 | 原子數 | 一個約要 | 為什麼要查 |
|---|---|---|---|
| `rxn1_s0` | 26 | 12 分鐘 | 專案現在的答案。先算它來核對環境，也把兩側走到底 |
| `rxn1_s1` | 26 | 12 分鐘 | 只用舊設定數過虛頻，兩側沒有紀錄 |
| `rxn1_s2`、`rxn1_s3`、`rxn1_s4` | 26 | 12 分鐘 | 舊報告說這批猜測裡有 2 個和 4 個虛頻的，模型卻說都接對。最想知道這三個 |
| `rxn2_s2` | 27 | 12 分鐘 | 專案現在的答案，把兩側走到底 |
| `rxn2_s0`、`rxn2_s1`、`rxn2_s3`、`rxn2_s4` | 27 | 12 分鐘 | 兩側只由模型判斷過 |
| `rxn3_s1b` | 33 | 20 到 30 分鐘 | s1 有 2 個虛頻，把旁邊的環推開後得到這個新候選，還沒用 DFT 算過 |
| `rxn3_s2` | 33 | 20 到 30 分鐘 | 舊設定算不收斂，現在的設定會收斂，但兩側沒查完 |
| `rxn3_s5` | 33 | 20 到 30 分鐘 | 還沒用 DFT 算過 |
| `rxn4_s0` | 33 | 20 到 30 分鐘 | 專案現在的答案，把兩側走到底 |
| `rxn4_s1`、`rxn4_s2`、`rxn4_s3`、`rxn4_s4` | 33 | 20 到 30 分鐘 | 兩側只由模型判斷過 |
| `rxn4_s5` | 33 | 20 到 30 分鐘 | 上次兩側沒查清楚，有一側停在比候選還高的地方 |

虛頻不是剛好 1 個的候選，不用查兩側，幾分鐘就會結束。

rxn3 的 s0、s4 不在這一批。它們要算得更細，另外放在 [tsfinder-gpu-tasks-rxn3](https://github.com/chihyu-wang-tsmc/tsfinder-gpu-tasks-rxn3)。

## 怎麼看結果

每個候選算完會印一行結論，也存在 `out/<候選>/result.json`：

| 結論 | 意思 |
|---|---|
| 通過 | 剛好 1 個虛頻，往一側放鬆會到反應物側，往另一側會到產物 |
| 不通過 | 虛頻不是 1 個，或兩側都到同一邊 |
| 沒有結論 | 沒走到頂點、放鬆太多步還沒停，或停在反應物和產物以外的地方。不用重跑，我們看紀錄再決定 |

「反應物側」包含氧已經靠到矽旁邊、但鍵還沒換的結構，rxn1、rxn2、rxn4 都有這種情況。

判定比 `tsfind certify` 嚴格。`tsfind certify` 放鬆到受力 0.006 Ha/Å 就停，rxn3 已經有兩次停在半路上，再放鬆才走到反應物。這支腳本會繼續放鬆，直到真的走到其中一邊。

## 什麼時候要先停下來

遇到下面的情況，請把畫面上的訊息告訴我們，拍照或打字都可以：

- 步驟 2 沒有出現「19 個候選都和專案的反應相符」。
- 步驟 3 印出「不符」。
- 印出「這個環境算不出解析的曲率」。
- 印出「中途出錯，先跳過」。腳本會接著算下一個候選。先把同一行再執行一次，如果還是一樣再告訴我們。
- 顯示卡記憶體不足。先看卡上有沒有別的程式；沒有的話，換記憶體大一點的卡，再執行同一行，會接著算。算曲率那一步最吃記憶體：26、27 個原子在 40 GB 的卡上跑過，33 個原子在 40 GB 上放不下。
- 核對腳本印出「不符」。

## 算完怎麼核對

`out/` 留在你那邊就好，不用傳。請用跑 `certify_one.py` 的同一個 Python 執行核對腳本。它只讀 `out/`，不用顯示卡，幾秒鐘就好，也不影響正在算的工作，所以算到一半也可以先執行：

```bash
uv run --extra gpu --extra embed python ../tsfinder-gpu-tasks/batch1-kit/check_results.py
```

如果 `out/` 不在 `check_results.py` 旁邊，後面加上 `--out` 和 `out/` 的位置。

畫面有三段，請把整個畫面告訴我們，拍照或打字都可以，照你們公司的規定就好。畫面上不會有電腦名稱、帳號或路徑。

**第一段是 8 項核對，** 每一項都會寫「相符」或「不符」：

| 項目 | 核對什麼 |
|---|---|
| DFT 設定 | 每個候選都是用 ωB97X + D3(BJ)/6-311+G(d,p) 算的 |
| 起點結構 | 都從任務包附的結構開始算，沒有拿錯檔案 |
| 能量和能障 | 用存檔重算一次，和紀錄一樣 |
| 虛頻個數 | 用存下來的曲率重新數一次，和紀錄一樣 |
| 停在頂點上 | 受力和離頂點的距離都在標準以內 |
| 通過或不通過 | 用虛頻和兩側的鍵長重新判斷一次，和紀錄一樣 |
| 已知的答案 | `rxn1_s0`、`rxn2_s2`、`rxn4_s0` 和專案的紀錄相符 |
| 套件版本 | 和專案鎖定的版本一樣。寫「不同」不一定有問題，請一起告訴我們 |

**第二段是每個候選一行：** 判定、能障、虛頻個數、最低的兩個頻率、離頂點多遠、兩側停在哪裡。

**第三段是要留意的地方：** 每個反應最低的是誰、多出來的虛頻是哪幾個原子在動，還有平均時間。最後一行是結論。

`out/` 請先留著。如果要看某個候選的細節，我們會請你執行這一行：

```bash
uv run --extra gpu --extra embed python ../tsfinder-gpu-tasks/batch1-kit/check_results.py rxn1_s2
```

## 腳本測到哪裡

- `certify_one.py`：DFT、精修和數虛頻都直接呼叫 tsfinder 原本的程式。在 80 GB 的 A100 上，已經用真的 DFT 把 rxn1、rxn2 的 10 個從頭算到尾，兩個有紀錄可以對照的都相符，中斷後換一張卡也能接著算。33 個原子的 rxn3、rxn4 還沒有算完的紀錄。
- `check_results.py`：用 AI 模型 eSEN 代替 DFT 演練出來的 19 個結果測過，正常的都印「相符」；故意改掉能量、虛頻個數、判定等 12 種地方，每次都會印出來。還沒用真的 DFT 結果測過。

## 時間怎麼來的

rxn1、rxn2 的 10 個是實測，在一張 80 GB 的 A100 上一共 118 分鐘。rxn3、rxn4 是照這個結果推算的：步數用 eSEN 演練時的步數，每一步的時間照專案在 RTX PRO 6000 上量到的比例放大，33 個原子大約是 26 個原子的 1.8 倍。
