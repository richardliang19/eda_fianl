# Adaptive multi-start SA with Group Phase and Buffer Deletion

ICCAD 2024 Problem A 的研究版程式。輸入一份設計、元件庫和黑盒 estimator，輸出通過等價驗證的 mapped Verilog。目標是降低 estimator 回傳的 cost。

**定案版為 `AdaptivePhaseBuf`。** 在各起點間調度 SA，接著做 Group Phase，最後才嘗試移除 buffer。搜尋中提前刪除 buffer 的短測版本未納入。

## 建議閱讀順序

| 步驟 | 原始碼 | 工作內容 |
|---|---|---|
| 1. 執行入口 | [run.py](run.py) | 指定 case、seed、單一 CPU 和時間預算，串接搜尋與精修 |
| 2. 起點 | [openings.py](tools/multistart/openings.py) · [outer2.py](tools/outer2.py) | 保留原始 SA 分支，另外生成 ABC 指令序列並嘗試 DeepSyn。用相同映射流程評估成本並去重，最多保留兩個額外起點，第二個兼顧成本與結構差異 |
| 3. SA 與時間分配 | [live.py](tools/multistart/live.py) · [policy.py](tools/multistart/policy.py) | 每次只執行一個分支。暖身後根據各分支的有效搜尋時間和 cost 紀錄，用 Gaussian process 預估 expected improvement，選擇下一個分支 |
| 4. Group Phase | [phase_moves.py](tools/phase_moves.py) · [cut_refine.py](tools/cut_refine.py) | 找出能一起翻轉邏輯極性的訊號群，用 probe 成本排序。實際 cost 下降才接受，整批失敗時拆成小批再試。最多 3 輪、16 次候選評分，另有 probe 與驗證 |
| 5. Buffer Deletion | [run.py 的 refine](run.py) | 呼叫組員 fpopt 的 greedy_polish 與 bufdel，避開直接驅動輸出腳的 buffer，保留改善的網表並重新評分及驗證 |

修改自 [cada0005 公開 SA](https://github.com/jerry34567/CAD_contest2024/tree/2bc5b5360f61c7d8db337b7bc93fe16286148233/SA) 與 [該版本使用的 ABC](https://github.com/jerry34567/abc/tree/b65378ac373bd598bdd72543c19b9ca8ce61a425)。[patches](patches) 保存相對於上游的修改，[build.py](tools/multistart/build.py) 另外產生支援共用時鐘、外部起點與 DeepSyn 停止條件的編譯檔案。共用程式保留部分研究選項，預設入口不啟用 TPE、RL 或分支互換。

## 環境與建置

需要 Linux x86-64、Git、Bash、curl、GNU Make、GCC/G++ 11 或相容的 C++17 編譯器、zlib 開發標頭及 Python 3.9 以上。請使用不含空格的專案路徑。建置會下載固定版本的 SA、ABC 與 nlohmann/json 3.11.3，並檢查 JSON 標頭的 SHA-256。上游 SA 包含執行 mockturtle 映射所需的 `SA/test`。

在 repo 根目錄執行以下命令。請將範例路徑換成官方 release 目錄。組員的程式和模型已收錄在 team 目錄。

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install numpy==1.26.4
mkdir -p release
ln -s /path/to/official-release release/release
JOBS=4 bash build.sh
```

確認以下檔案存在，並確認 estimator 可執行。組員專案需包含使用的 `fpopt` 版本，特別是 `descent.common_cells`、`gatesearch.apply_move` 和 `polish.greedy_polish`。

```text
release/release/lib/lib1.json
release/release/netlists/design1.v
release/release/cost_estimators/cost_estimator_1
team/fpopt/gatesearch.py
runs/multistart/build_adaptive/solver
```

## 執行和確認結果

`2_4` 表示 design 2 和 estimator 4。每次使用新的輸出目錄。預設使用允許的第一個實體 CPU，也可透過 `--cpu` 指定。單次搜尋預算預設為 10,800 秒。

```bash
export PYTHONHASHSEED=0
python3 run.py 2_4 --seconds 90 --seed 0 --out runs/smoke
for seed in 0 1 2; do
    python3 run.py 2_4 --seed "$seed" --out "runs/2_4_s$seed"
done
```

查看 `runs/smoke/2_4/AdaptivePhaseBuf/best.v` 和同目錄的 `result.json`。其中 `cost` 為最終分數所用的成本，`base` 是刪除 buffer 前的成本，`cec` 應為 `equivalent`。若 `evals` 是 0，表示這次未評估刪除候選。分支紀錄可看 `Adaptive/trace.jsonl`，並檢查 `Adaptive/result.json` 的 `errors` 和 `late_reads`。

此入口沿用配對實驗的時間計算。SA 在剩餘 60 秒或總預算的 20%（取較小者）時保存網表，並繼續完成對照組。定案版從保存的網表執行 Group Phase 和最多 30 秒的 Buffer Deletion。兩者共用同一段前期搜尋。定案版的 `elapsed` 只計入保存前的搜尋與該版本的精修，驗證和對照組後段另計，因此執行整個實驗的牆鐘時間可能超過 `--seconds`。正式比較前要確認 `AdaptivePhase/result.json` 的 `over_budget`、最終結果的 `late` 皆為 false。

官方題組涵蓋 design 1–6、estimator 1–8，每題使用 seed 0、1、2。逐題表使用三次有效結果中的最低 cost。Score = 100 × beta-test top-1 cost / 本方法最低 cost。超過 100 表示優於該題的 beta-test 最佳公開值。

## 組員的 Joint Search

[組員專案](https://github.com/Alex-Hsu71/115-1-EDA-final) 的執行入口、fpopt 原始碼和起點選擇模型已收錄於 team/。保留組員的 -submit 設定，在 AIG、mapping 與 gate 層選擇修改。此入口和上面的多起點 SA 各自執行。多起點 SA 最後使用組員的 buffer deletion。

完成上述建置後可另跑 design 2 搭配 estimator 4。下列套件版本用於短時間展示，selector.pkl 的 StandardScaler 是以 scikit-learn 1.9.1 儲存，在 1.6.1 載入會有版本警告。建議在相同版本下重現模型結果。

```bash
python3 -m pip install scikit-learn==1.6.1
bash joint.sh 150
```

程式在 runs/joint-* 下輸出 best.v 和 trace.json。時間參數含 120 秒預留，150 秒設定約留 30 秒進行短搜尋。此入口使用編譯好的 ABC fork，原組員實驗的 ABC 版本可能不同。
