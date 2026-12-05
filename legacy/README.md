# legacy/ — 修士研究当時のオリジナルコードと結果

**変更せずに保存**しています (ファイル名のみ `.py` 拡張子付きに変更; 履歴は `git log --follow` で追えます)。
再現・比較の対照として残しており、新しい解析には `src/qrc_xxz` を使ってください。

| ファイル | 内容 | 旧ファイル名 |
|---|---|---|
| `accuracy_grid_search_original.py` | 提案手法のメイン・シミュレーション。λ×τ の 20×20 グリッドで lp5 の分類精度を計算し、上位/下位 10 件とヒートマップを出力。CuPy (GPU) + QuSpin + threading 依存 | `Accuracy evaluation of classification tasks on time series data by perturbation strength and length of time evolution` |
| `check_integrability_original.py` | 摂動 XXZ 鎖の固有値間隔分布 P(s) と Poisson/GOE に対する KL ダイバージェンス (N=15, λ=0.01〜0.30)。**摂動サイトを `(N-1)//2` に直した修正版**で、下の PDF (旧版 `int((N+1)/2)` + `pblock=1`、コードは PDF 内に写っている) の値は再現しない | `Check the integrability of the dataset` |
| `results/check_integrability_N15_2024-02-07.pdf` | 旧版ノートブックの N=15 実行結果 (2024-02-07)。論文 表 5.1 とは別の実行で、KL の値は一致しない | — |
| `results/check_integrability_N11_2024-02-14.pdf` | 旧版ノートブックの N=11 実行結果 (2024-02-14) | — |
| `results/lp5_N11_lambda10_tau10_k1_lin20_2024-02-07.pdf` | メイン・シミュレーションの実行結果 (2024-01-31 開始, 224,918 秒) | — |

## 既知の問題

[docs/02_code_audit.md](../docs/02_code_audit.md) に詳述。要点:

1. `calculate_output_array` は毎時刻 `U_cache @ initial_state` で状態を初期化するため、リザバーに記憶がない。
2. 入力なしサイトの特徴量は定数。
3. 特徴量は `|<X>|^2` で、論文の記述 (射影測定確率) と異なる。
4. `perform_k_fold_cross_validation` 内の `break` により 1 fold しか評価していない。
5. `load_and_normalize_data` は正規化していない。
6. 摂動サイト `(N+1)//2` は中央 `(N-1)//2` の 1 つ隣 (グリッドサーチのコードと旧版ノートブック; `check_integrability_original.py` では修正済み)。
7. λ グリッド [0,10] はGOE 的な窓 (λ≈0.2〜1.5) をほぼ外している。

## 実行環境 (当時)

Windows 10 Pro, Intel Core i7-10700, 32 GB RAM, NVIDIA GPU (CuPy)。Python + CuPy, QuSpin, SciPy, scikit-learn, Matplotlib。
