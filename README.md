# Quantum Reservoir Computing with a Heisenberg XXZ Chain and a Single Integrability-Breaking Defect

Heisenberg XXZ スピン鎖の中央 1 サイトに磁場欠陥 λ を加えると、ただ 1 つのパラメータで「可積分 → 量子カオス → 再び可積分に近い領域」と系の性質を連続的に変えられます。この鎖を量子リザバーコンピューティング (QRC) のリザバーとして使い、量子カオス性とリザバーの記憶・情報処理能力の関係を調べるリポジトリです。

北海道大学大学院 情報科学院 修士論文 (2024, 小松川 修) のコードと結果を保存し、再実装・検証・拡張しています。

[![tests](https://github.com/Koma-Shu/quantum-reservoir-xxz/actions/workflows/ci.yml/badge.svg)](https://github.com/Koma-Shu/quantum-reservoir-xxz/actions/workflows/ci.yml)

## 主な結果

| 結果 | 内容 |
|---|---|
| 量子カオス性 | 隣接ギャップ比 ⟨r⟩ は λ ≈ 0.2〜1.5 J で GOE 的 (≥ 0.52)、λ ≥ 3 J で Poisson 側へ戻る (N = 11, 13, 15) |
| 修士論文の帰無結果の原因 | 元の実装は毎時刻リザバーを初期化しており記憶がなかった。記述どおりのユニタリな入力注入でも、線形記憶容量は λ によらず 0 |
| 非線形な容量 | 入力量子ビットをリセットして注入し、欠陥を入力サイトで挟むと、次数 2 の IPC は GOE 的な領域で可積分点より 11〜38% 大きく (τ = 1, 2, 4)、強い欠陥では下回る。一見カオス性と対応するが、下の対照実験でこの解釈は否定される |
| 可積分性の破れと IPC₂ | 欠陥の位置 (可積分性を破る中央 / 保つ端) と入力配置を独立に変えると、可積分性の破れは次数 2 の IPC の増減を決めていない (N = 11、鏡映対称でない入力配置の 2×2) |
| 欠陥の隣の入力サイト | 特徴量の縮退の影響を受けない比較では、IPC₂ が弱〜中程度の λ で増えたのは欠陥サイトの隣がすべて入力サイトの配置だけ (N = 11 の 8 配置、中央・端の両方。増加は配置により +0.1〜+1.5)。隣に入力でないサイトがあると ≈ 0 か負 (N = 11 の 6 配置、N = 9, 13 でも同様)。経験的な規則性で、機構は不明 |
| IPC₂ の内訳 | 増減の約 7〜9 割は異なる時刻の入力の積の項。容量の変化は λτ では揃わない |
| 線形記憶容量 | ほとんどの配置で弱〜中程度の λ で増え、可積分なままの端の欠陥でも増える。カオス性の指標にならない |
| 撤回 | 鏡映対称な入力配置 (入力サイト 1, 3, 5, 7, 9) に端の欠陥を置いた組での IPC₂ の大きな増加 (λ = 1 で +2.51) は、特徴量の縮退が解けることによる見かけのもので、根拠から外した (下の「方法上の注意」) |
| 数値計算 | リセットチャネルを近似なしに計算 (`ExactResetQRC`)。量子軌道 4 本の平均では記憶容量が半分程度に過小評価される |
| 元の分類タスク | 精度は λ にほとんど依存せず、記憶を測る指標としては不適切 |

詳細は [docs/09_thesis_revision.md](docs/09_thesis_revision.md) を参照してください。

**方法上の注意.** このリポジトリの計算では、同じ入力 u_t をすべての入力サイトに書き込みます。入力サイトの集合が鎖の鏡映で不変で、欠陥が中央にあるか λ = 0 のときは、鏡映で移り合う読み出し量が等しくなり特徴量の階数が落ちます (N = 11 で 43 個中 23)。このような配置に端の欠陥を置くと λ = 0.01 で階数が戻り、それだけで IPC₂ が増えます。鏡映対称な配置で端の欠陥と λ = 0 (または中央の欠陥) を比べた結果は交絡しています (`results/thesis_revision/exact_control_edge_adj*`, `results/stage_a/matched_edge_S2468*`, `results/stage_a/minimal_model_scan.txt` の端の欠陥の行。データは記録のため残しています)。今後の計算では、鏡映対称でない入力配置を使うか、入力サイトごとに独立な入力を書き込む必要があります。

![memory capacity and quadratic IPC](results/thesis_revision/fig_mc.png)

![centre vs edge defect, asymmetric input layouts](results/thesis_revision/fig_control.png)

上: 入力サイト 0, 2, …, 10 (欠陥の両隣が入力) での記憶容量と次数 2 の IPC。下: 鏡映対称でない 2 つの入力配置で欠陥を中央と端に置いた対照実験 (可積分点からの差、`results/stage_a/asym_*`)。

## 対称性の破れと測定回数 (2026 年 12 月)

対称性を弱く (強さ λ) 破った効果が、1 設定あたり何回の測定 S で見え始めるかを、ゼロ磁場のデータと 1 次の応答だけから予測する研究です。

- 事前登録した N = 9、11 の XXZ 鎖で、新しく使えるようになる特徴量の寄与を最大誤差 0.30% で予測できました (λ ≤ 0.03、S ≥ 100)。
- 不合格の項目もあります。Sλ² が等しければ増分も等しいという予測 (N = 11、2 次、4.3%)、イジング鎖での階数など。
- 探索的な学習課題では、対称性を破ることは追加の測定回数に見合いませんでした。

結果と判定: [results/shot_price_prereg](results/shot_price_prereg/README.md)、学習課題: [results/shot_price_additions](results/shot_price_additions/RESULTS.md)、再現手順: [REPRODUCE.md](results/shot_price_prereg/REPRODUCE.md)

## 構成

```
docs/        研究の整理、コードの検証、研究計画、文献の整理、修士研究の改訂 (日本語)
src/qrc_xxz/ Python パッケージ (NumPy / SciPy / scikit-learn。GPU 不要)
scripts/     データ取得と各計算のスクリプト
tests/       単体テスト (pytest)
results/     計算結果 (CSV / 図)。対照実験は results/stage_a/、N = 13 は results/n13/
legacy/      修士研究当時のコードと実行結果 (無改変)
data/        データ置き場 (scripts/download_data.sh で取得)
```

| 文書 | 内容 |
|---|---|
| [docs/01_research_summary.md](docs/01_research_summary.md) | 修士研究の問い・手法・結果と、論文とコードの不一致 |
| [docs/02_code_audit.md](docs/02_code_audit.md) | 元のコードの検証。記憶の欠如、τ 依存性の原因、λ の範囲の問題 |
| [docs/03_brushup_proposal.md](docs/03_brushup_proposal.md) | 研究の再設計と、記憶容量の計算結果 |
| [docs/04_literature_map.md](docs/04_literature_map.md) | 2004〜2026 年の関連文献の整理 |
| [docs/09_thesis_revision.md](docs/09_thesis_revision.md) | 修士研究の改訂: 新規性、修正した手法、再計算の結果 |

## セットアップ

```bash
git clone https://github.com/Koma-Shu/quantum-reservoir-xxz.git
cd quantum-reservoir-xxz
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
bash scripts/download_data.sh
pytest
```

## 使い方

```python
import numpy as np
from qrc_xxz import SequentialQRC
from qrc_xxz.tasks import iid_uniform_input, memory_capacity

u = iid_uniform_input(3000, seed=0)
sites = (0, 2, 4, 6, 8, 10)          # 入力量子ビット。中央サイト 5 が欠陥
qrc = SequentialQRC(n_sites=11, lam=1.0, tau=1.0, theta=1.0, encoded_sites=sites, defect_site=5,
                    encode_axis="x", readout=("x", "y", "z", "zz"),
                    reset_encoded=True, n_trajectories=4, seed=0)
F = qrc.transform_sequence(np.repeat(u[:, None], len(sites), axis=1))
print(memory_capacity(F, u, max_delay=12)[0])
```

```python
from scipy.linalg import eigh
from qrc_xxz import xxz_defect_sector_hamiltonian, parity_blocks, gap_ratio

H, states = xxz_defect_sector_hamiltonian(13, J=1.0, Delta=0.5, lam=0.5, n_up=6)
H_even, _, _ = parity_blocks(H, states, 13)
print(gap_ratio(eigh(H_even, eigvals_only=True)))    # 約 0.53 (GOE)。Poisson なら約 0.386
```

## 主な計算の再現

| コマンド | 内容 |
|---|---|
| `python scripts/run_level_stats.py --n-sites 13` | 準位統計 ⟨r⟩(λ) |
| `python scripts/run_phase_a_full.py --n-sites 11 --seeds 10 --taus 0.5,1,2,4` | 記憶容量と IPC の λ・τ 依存性 (中断しても再開可能) |
| `python scripts/run_phase_b.py --n-sites 11 --variants axis:x,axis:y,axis:z` | エンコード軸の比較 |
| `python scripts/run_phase_a_full.py --n-sites 11 --seeds 3 --taus 1 --T 2000 --exact --lams 0,0.3,1,2,10 --encoded-sites 1,3,4,7,9 --defect-site 10 --out results/stage_a/asym_edge_S13479` | 対照実験 (`results/stage_a/`)。入力配置と欠陥サイトを変えて実行 |
| `python scripts/ipc2_decomposition.py --n-sites 11 --lams 0,0.3,1,10 --seeds 3 --layout adjacent:0,2,4,6,8,10 --layout far:0,2,8,10 --out results/stage_a/ipc2_decomp_N11` | 次数 2 の IPC の内訳 (同じ時刻 / 異なる時刻の積) |
| `python scripts/run_thesis_revision.py --pooling pooled` | 修士論文の分類タスクの再計算 |
| `python scripts/run_legacy_grid.py --grid 20` | 修士論文の λ–τ ヒートマップの再現 (元の実装で 62.5 時間 → 約 9 分) |
| `python scripts/run_verification.py` | 元のコードの検証 |

### `results/stage_a/` の対照実験 (N = 11, τ = 1, T = 2000, 厳密チャネル)

| ファイル | 欠陥 | 入力サイト | 内容 |
|---|---|---|---|
| `asym_centre_S13479`, `asym_edge_S13479` | 中央 (5) / 端 (10) | 1, 3, 4, 7, 9 | 鏡映対称でない配置の 2×2。端の欠陥は隣がすべて入力 |
| `asym_centre_S02378`, `asym_edge_S02378` | 中央 / 端 | 0, 2, 3, 7, 8 | 同上。どちらの欠陥も隣に入力なし |
| `nbr_centre_both_S04679`, `nbr_centre_both_S1468` | 中央 | 0, 4, 6, 7, 9 / 1, 4, 6, 8 | 欠陥の隣がすべて入力 (近傍仮説の検証) |
| `nbr_edge_S2369`, `nbr_edge_S0359` | 端 | 2, 3, 6, 9 / 0, 3, 5, 9 | 同上 |
| `matched_centre_S2468` | 中央 | 2, 4, 6, 8 | 欠陥の隣がすべて入力 (鏡映対称だが欠陥が軸上で有効) |
| `matched_edge_S2468` | 端 | 2, 4, 6, 8 | **交絡** (鏡映対称な配置に端の欠陥)。比較に使わない |
| `delta0_adjacent` | 中央 | 0, 2, …, 10 | Δ = 0 (自由フェルミオン。磁場の位置によらず可積分) |
| `ipc2_decomp_N11` | 中央 | 0, 2, …, 10 / 0, 2, 8, 10 | 次数 2 の IPC の内訳 |
| `minimal_model_scan.txt` | 端 / 中央 | N = 3〜7 | 小さな鎖の走査。鏡映対称な配置に端の欠陥を置いた行は **交絡** |

## 規約

- スピン演算子は S = σ/2。修士論文の式 (4.7) の Pauli 行列表記とはエネルギーが 4 倍異なります。
- 量子ビット 0 が Kronecker 積の最上位。ℏ = 1、時間の単位は 1/J。

## 引用

```
小松川 修, 「Heisenberg XXZ スピン鎖による量子カオス系を活用した量子リザバーコンピューティング」,
北海道大学大学院 情報科学院 情報科学専攻 修士論文, 2024.
```

## ライセンス

コードは [MIT License](LICENSE) で公開しています。引用する場合は [CITATION.cff](CITATION.cff) を参照してください。
