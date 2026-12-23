# results/

`scripts/` の出力です。すべて CPU で再計算できます (所要時間はトップの README のスクリプト表を参照)。

| ディレクトリ | 生成スクリプト | 内容 |
|---|---|---|
| `verification/` | `scripts/run_verification.py` | docs/02 の表の元データ (旧特徴量写像の構造、τ による振幅減衰、CV 精度とベースライン) |
| `level_stats/` | `scripts/run_level_stats.py --n-sites {11,13,15}` | λ ごとの隣接ギャップ比 ⟨r⟩ (中央欠陥・偶パリティ / パリティ非分離 / 旧コードのサイト) と unfolding 後の KL |
| `legacy_grid/` | `scripts/run_legacy_grid.py --grid 20 --repeats 3` | 修士論文の 20×20 (λ, τ) ヒートマップの再現。`_unscaled.csv` (論文と同条件), `_scaled.csv` (標準化あり), `_amplitude.csv` (特徴量振幅), `_summary.json` (相関係数), `legacy_grid.png` |
| `phase_a/` | `scripts/run_phase_a.py` (N=9: `--T 1500` 4 構成, `--exact --configs reset` 厳密チャネル, `--encoded-sites 0,2,6,8` 欠陥サイト非エンコード; N=11: `--T 3000 --configs reset,rx_xyz`, `--n-trajectories 6 --configs reset`) | Phase A パイロット: 記憶容量 MC と IPC の λ 依存性をエンコード/読み出し/リセット構成で比較 (⟨r⟩ を併記)。`*_N9.*`/`*_N11.*` は旧実装 (射影による疑似リセット) の結果、`*_exact*`/`*_traj6*` が正しいリセットチャネル |

注意: N=11 のパリティブロックは約 230 準位しかなく、50 ビンのヒストグラムに基づく KL は揺らぎが大きい。⟨r⟩ か N ≥ 13 を使うこと。

## 対称性の破れと測定回数

- `shot_price_prereg/`: 事前登録した研究 (登録文書、生データ、判定、監査、論文の表と図のスクリプト)。手順は `shot_price_prereg/REPRODUCE.md`
- `shot_price_additions/`: 登録外の追加計算 (学習課題、配置の比較、最適な観測量)
