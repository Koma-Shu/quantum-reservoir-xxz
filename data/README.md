# data/

データはリポジトリに含めません。以下で取得してください。

```bash
bash scripts/download_data.sh
```

- 出典: L. Lopes and L. Camarinha-Matos, "Robot Execution Failures", UCI Machine Learning Repository (1999). https://archive.ics.uci.edu/dataset/138
- 使用ファイル: `robot+execution+failures/lp5.data`（164 サンプル, 15 ステップ × 6 チャネル, 5 クラス）
- クラス分布 (lp5): normal 44 / collision_in_part 47 / collision_in_tool 26 / bottom_collision 26 / bottom_obstruction 21
- 値域: 整数, lp5 全体で [-3617, 1016]（正規化は `qrc_xxz.data.load_robot_failures(normalise=...)` で指定）
