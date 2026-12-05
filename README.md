# Quantum Reservoir Computing with a Heisenberg XXZ Chain and a Single Integrability-Breaking Defect

Heisenberg XXZ スピン鎖の中央 1 サイトに磁場欠陥 λ を加えると、ただ 1 つのパラメータで「可積分 → 量子カオス → 再び可積分に近い領域」と系の性質を連続的に変えられます。この鎖を量子リザバーコンピューティング (QRC) のリザバーとして使い、量子カオス性とリザバーの記憶・情報処理能力の関係を調べるリポジトリです。

北海道大学大学院 情報科学院 修士論文 (2024, 小松川 修) のコードと結果を保存し、再実装・検証・拡張しています。

[![tests](https://github.com/Koma-Shu/quantum-reservoir-xxz/actions/workflows/ci.yml/badge.svg)](https://github.com/Koma-Shu/quantum-reservoir-xxz/actions/workflows/ci.yml)

## 主な結果

| 結果 | 内容 |
|---|---|
| 量子カオス性 | 隣接ギャップ比 ⟨r⟩ は λ ≈ 0.2〜1.5 J で GOE 的 (≥ 0.52)、λ ≥ 3 J で Poisson 側へ戻る (N = 11, 13, 15) |
| 修士論文の帰無結果の原因 | 元の実装は毎時刻リザバーを初期化しており記憶がなかった。記述どおりのユニタリな入力注入でも、線形記憶容量は λ によらず 0 |
| 非線形な容量 | 入力量子ビットをリセットして注入し、欠陥を入力サイトで挟むと、次数 2 の IPC は GOE 的な領域で可積分点より 11〜38% 大きく (τ = 1, 2, 4)、強い欠陥では下回る |
| 入力配置への依存 | 入力サイトを欠陥から離すと、同じ λ で次数 2 の IPC はかえって減る (N = 9, 11)。増減は欠陥と入力サイトの位置関係で決まる |
| 対照実験 | 同じ磁場を可積分性を保つ鎖の端に置くと、IPC の増加は現れない (ただし入力サイトとの隣接の有無とも交絡)。線形記憶容量は端の欠陥でも増えるため、カオス性の指標にならない |
| 数値計算 | リセットチャネルを近似なしに計算 (`ExactResetQRC`)。量子軌道 4 本の平均では記憶容量が半分程度に過小評価される |
| 元の分類タスク | 精度は λ にほとんど依存せず、記憶を測る指標としては不適切 |

詳細は [docs/09_thesis_revision.md](docs/09_thesis_revision.md) を参照してください。

![memory capacity and quadratic IPC](results/thesis_revision/fig_mc.png)

![centre vs edge defect](results/thesis_revision/fig_control.png)

## 構成

```
docs/        研究の整理、コードの検証、研究計画、文献の整理、修士研究の改訂 (日本語)
src/qrc_xxz/ Python パッケージ (NumPy / SciPy / scikit-learn。GPU 不要)
scripts/     データ取得と各計算のスクリプト
tests/       単体テスト (pytest)
results/     計算結果 (CSV / 図)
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
| `python scripts/run_thesis_revision.py --pooling pooled` | 修士論文の分類タスクの再計算 |
| `python scripts/run_legacy_grid.py --grid 20` | 修士論文の λ–τ ヒートマップの再現 (元の実装で 62.5 時間 → 約 9 分) |
| `python scripts/run_verification.py` | 元のコードの検証 |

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
