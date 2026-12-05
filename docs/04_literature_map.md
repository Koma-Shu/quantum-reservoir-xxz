# 04. 文献マップ（2004〜2026 年, 実在確認済み 65 本）

6 つの観点 (カオス/エルゴード性, スピン鎖 QRC 設計, 準位統計手法, ベンチマーク, 実験, 理論的限界) で文献を調べ、重複を除いて書誌と要約を確認し、実在を確認できたものを整理しました。

注意:
- 2025〜2026 年の arXiv 論文は査読前のものを含みます。引用前に原典を確認してください。
- 「未検証」と注記された数値・著者は、原典にアクセスできなかったものです。
- 本文中の太字は、修士研究への含意です。

---

# 文献マップ：XXZ鎖＋単一欠陥による量子リザバー計算（QRC）と量子カオスの関係

対象：修士論文「Heisenberg XXZ鎖（N=11, J=1, Δ=0.5）の中央スピンに静磁場欠陥 λS^z を加え、可積分性破れ（Poisson→GOE）とQRC性能の関係を調べた研究」。結果は「精度はτに依存するがλには明確に依存しない」。以下、先行研究を7つの観点で整理し、本研究の位置づけとギャップを批判的に示す。

---

## 1. 量子カオスとQRC性能の関係について分かっていること

**(a) 「カオスの縁（edge of chaos）」での非単調な最適性が繰り返し報告されている。** 横磁場Isingスピン網をエルゴディック/局在（MBL的）転移を横切って掃引すると、情報処理容量（IPC）や線形・非線形記憶は熱的相で高く、熱化転移の近傍でピークを示す。局在相では局所保存量が入力駆動定常状態への収束（echo-state性）を遅らせるため性能が落ちる（Martínez-Peña, 2021）。長距離ランダム結合鎖でも、Mackey-Glass予測のように記憶と非線形性の両方を要する課題ではエルゴディック相の縁で性能が最大化する（Xia, 2022）。SYK模型に基づくQRCでは「時間的な縁（Thouless時間）」と「パラメータ的な縁（可積分–カオス境界）」の二つの縁で性能が向上する（Kobayashi, 2026）。解析的にも、深いカオス極限（GUE）では記憶保持因子が急速に失われ、可積分極限（自由フェルミオン）では線形読み出しでは一群の非線形課題が学べないことが示され、両制約が同時に外れる縁が最適点だと論じられている（Cao, 2026）。回路設定でも、エルゴディック性を上げると特徴空間は広がるが記憶容量は減り、最大カオスより少し手前が良い課題がある（Malik, 2026）。

**(b) カオス依存性は「静的な分類精度」ではなく、時間的・情報論的指標に現れる。** 総蓄積情報量はハミルトニアンパラメータにほとんど依存しない一方、情報の空間分布と時間減衰は強く変化し、線形課題は弱いスクランブリングを、高次非線形課題は強いスクランブリングを好む（Keenan, 2026）。QELMによる状態推定では、OTOCで定義されるスクランブリング時間を越えても精度が保たれ、OTOCは精度を予測しないがHolevo情報は予測する（Vetrano, 2025）。**本研究のlp5課題はサンプル毎にエンコードしてロジスティック回帰で読み出す静的課題であり、記憶要求がほぼ無いため、λ無依存という帰無結果はこれらの知見と整合的である。**

**(c) 準位統計は必要条件に近いが十分な予測子ではない。** 性能を予測できる指標として、Krylov拡散複雑度（スクランブリング時間以前に限り有効；Domingo, 2024）、Krylov観測可能度（IPCとほぼ同一の振舞い、計算コストは3桁小さい；Čindrak, 2025a; Čindrak, 2025b）、量子コヒーレンス（性能と単調関係；Palacios, 2024）が提案されている。

**(d) 「カオスが強いほど良い」は成立しない。** 強いスクランブリングは読み出しの指数的集中（出力分散がサイズと共に縮む）と初期入力記憶の指数減衰を招く（Xiong, 2025a）。有限ショット由来の集中には対称性の組み込みが対策となる（Sannia, 2025）。2D Ising網では、スクランブリング開始点でのみ予測精度がNに対して超示量的（α>1）にスケールし、その両側では劣示量的になる（Freiheit, 2026）。複数のQRC枠組みが単一の記憶–非線形性トレードオフを共有し、局在–エルゴディック転移近傍で最もIPCが高い（Čindrak, 2026）。

---

## 2. スピン鎖QRCの設計上の標準（エンコード・τ・測定・読み出し）

- **原型アーキテクチャ**：無秩序横磁場Isingアンサンブルで、1量子ビットを入力s_kでパラメータ化した状態にリセットして注入、時間τ発展、各量子ビットの⟨σ^z⟩に加えて部分区間サンプリングによるV個の仮想ノード（時間多重化）を読み出す。5–7量子ビットで500ノードのESNに匹敵（Fujii, 2017）。本研究が省いているのは、このリセット型エンコードと仮想ノードである。
- **空間多重化**：互いに結合しない小系を同一入力で駆動し特徴ベクトルを連結する（Nakajima, 2019）。注意：論文本文（第1章）はこの論文を光子系QRCと誤記しており、修正が必要。
- **τの選び方**：全結合Isingリザバーで記憶容量と予測精度を結合無秩序とタイムスケールに対して掃引すると最適タイムスケールが存在し、速いOTOC減衰（スクランブリング）が良い記憶と相関する（Kutvonen, 2020）。IPCは入力注入頻度・時間多重化・観測量集合（局所スピンvs二体相関）の関数として分解でき、相関子と多重化が非線形容量を加える（Martínez-Peña, 2023a）。
- **測定プロトコル**：ノイズ無しの期待値は非現実的。再スタート＋射影測定、巻き戻し、弱測定の比較があり、調整可能強度の弱測定は有限ショットで理想に近い記憶・予測性能を達成（Mujal, 2023）。中回路反復測定で特徴を取り、系列長に対し二次→線形のコスト削減をIBM 120量子ビットで実証（Yasuda, 2023）。一部の量子ビットを毎ステップ測定・リセットし残りに記憶を持たせるNISQRC（Hu, 2024）。測定結果を古典制御として帰還し、帰還利得に対して三相が現れ、カオスの縁で記憶が最大（Kobayashi, 2024）。
- **記憶の起源**：人工的記憶制限（直近K入力のみ再注入）はコストを線形化しつつ非線形性を調整するハイパーパラメータになる（Čindrak, 2024）。調整可能な局所散逸はリセット型模型を再現・改善し、普遍性（任意のfading-memory写像の近似）を保証する（Sannia, 2024）。
- **理論枠組み**：有限次元QRCはBloch（Gell-Mann）ベクトル上の状態アフィン系と同型で、fading memory・echo-state性は転送行列の条件に帰着する（Martínez-Peña, 2023b）。非定常echo-state性には「コヒーレンス流入」が不可欠で、エンコード軸とハミルトニアンの関係が出力の入力依存性を決める（Kobayashi, 2024b）。**Rz回転はS^z項と可換でZ軸整列状態にコヒーレンスを注入しないため、本研究の最大の設計上の疑問点はλではなくエンコード軸にある可能性が高い。**
- 最も近い構成として、最近接開放鎖で局所場を可積分性破れのノブとし、ギャップ比でクロスオーバーを特定しつつQRC/QELMを補間するエンコード窓を扱う研究がある（arXiv:2608.28440, 2026；著者・数値は未検証）。

---

## 3. 可積分性破れの定量診断の標準手法とXXZ単一欠陥模型の既知事実

**模型の既知事実（本研究が引用すべき一次文献）**
- 開放Heisenberg鎖にZeeman欠陥：端の欠陥は可積分性を保つ（Bethe仮設可解）が、バルクの単一欠陥は欠陥エネルギーがJ程度のときPoisson→Wigner-Dysonを引き起こし、欠陥エネルギーがJより十分大きくなるとPoissonに戻る（可積分→カオス→可積分の再入）（Santos, 2004）。論文はJ. Math. Phys.（Santos, 2009）と混同している可能性があり、2004年J. Phys. A論文を引くべき。
- 教育的整理：XXZ鎖で端欠陥（Poisson）vs中央欠陥（Wigner-Dyson）。**対称性セクター（S^z保存、パリティ、スピン反転）の分離とunfoldingなしのP(s)は無意味**（Gubin, 2012）。中央サイトに欠陥がある本研究ではパリティが残るため、KLダイバージェンスがこれを分離しているか要確認。
- 単一不純物はPoisson→WDを与えるが、高温スピン輸送は0<Δ<1で弾道的（コヒーレント）のまま、λ=0とλ→∞の両方で可積分に戻る（Brenes, 2018）。周期鎖でも同様の統計変化と非コヒーレント輸送（Barišić, 2009）。局所クエンチが大域クエンチに匹敵する効果を持つ（Torres-Herrera, 2014）。
- 単一欠陥XXZ鎖で局所観測量はETHに従うが、欠陥から離れた観測量の微視的正準予測は非摂動可積分鎖のものと一致する（Brenes, 2020a）。非対角行列要素の低周波分散は演算子依存で、スピン流は弾道的スケーリングを保つ（Brenes, 2020b）。**Δ=0.5で単一量子ビットの⟨X⟩のみを読む本研究では、λ無依存は予測される結果である。**
- 単一サイト摂動によるカオス化の有限サイズ像：カオスに必要な欠陥振幅はLと共に減少し、サバイバル確率の相関ホール（スペクトル形状因子）が時間領域診断になる（Santos, 2020）。断熱ゲージポテンシャルノルムはカオス閾値を準位統計より桁違いに敏感に検出し、閾値はおよそe^{-0.8L}で縮む（Pandey, 2020；数値は近似）。**N=11では0.1〜数J程度の広いλ範囲ですでにGOEプラトーにあり、λ掃引がプラトー内に留まっていれば依存性が見えないのは当然。**
- カオスは短距離相互作用で約4粒子、L≥3×粒子数で頑健に現れる（Zisling, 2021）。Rzエンコードが磁化分布を変えるため、実効的なカオス性は入力依存である。

**診断手法の標準**
- 隣接ギャップ比 r_n = min(δ_n,δ_{n+1})/max(…)：unfolding不要、全準位を使用、Poissonで⟨r⟩=2ln2−1≈0.386（Oganesyan, 2007）。GOEは≈0.5307、GUE 0.5996、GSE 0.6744（Atas, 2013；3×3サーミーズによる解析形あり）。**P(s)のKLダイバージェンスは⟨r⟩またはP(r)に対するKLに置き換えるべき。**

---

## 4. 評価ベンチマークとベースラインの標準

- **課題非依存指標**：IPCは過去のi.i.d.入力のLegendre多項式関数の再構成容量の総和で、線形独立な状態変数数で上界される（Dambre, 2012）。**11個の⟨X⟩のみではIPC≤11でλに無関係に飽和し得る。** 非線形性は記憶を劣化させ（記憶–非線形性トレードオフ）、線形＋非線形混合リザバーで回避可能（Inubushi, 2017）。総IPCは個別課題性能と相関が弱く、課題誤差はIPC成分の重み付き和として導ける（Hülser, 2023）→lp5が必要とする成分（低次・短遅延）がλで変わるかを見るべき。
- **fading memory／普遍性と実機**：散逸的量子リザバーの普遍性証明とIBM実機でのNARMA型実証（Chen, 2020）。IBM実機でIPCがデバイスノイズと共に増加（Kubota, 2023）。
- **分類ベンチマーク標準**：QRCで108量子ビット中性原子機上の多クラス分類・時系列予測、古典カーネルとの比較、サイズ依存性（Kornjača, 2024）。ESNによる多変量時系列分類の「reservoir model space」とオープンソース実装（Bianchi, 2021）。UEAアーカイブでの30回再サンプリング、critical-difference図、HIVE-COTE/ROCKET/DTWベースライン（Ruiz, 2021）。QRC vs ESN/LSTMでNARMA-10のNRMSEと計算コストを併記（Kodali, 2025）。
- **lp5の文脈**：UCI Robot Execution Failuresでの先行結果はLP1で約95%（Li, 2014）、LP5で従来法約77%、STL分類器ではF_xチャネル単独でほぼ完全分離を主張（Mohammadinejad, 2020；数値未検証）。**本研究の約0.73は古典的水準を下回り、生入力への回帰や同特徴数のESNというベースラインが不可欠。またlp5（164サンプル、5クラス）は小さく静的で、リザバーの時間的性質を探るには不向き。**

---

## 5. 実験・大規模実証の動向

- 超伝導：マイクロ波共振器＋トランズモンで連続アナログ信号を直接注入し反復射影測定を特徴とする。調整されるノブは駆動振幅・離調・クロスKerr・測定タイミングであり「カオス度」ではない；量子優位は主張しない（Senanian, 2024）。IBM機の内在ノイズをfading memory源として用いる「自然QRC」（Suzuki, 2022）。
- NMR：双極子結合核スピン集団に大域回転で入力、集団磁化で読み出し（非時間的QELM設定）（Negoro, 2018）。本研究のエンコード・読み出し選択の直接の系譜であり、時間処理が無い点がギャップ。
- Rydberg原子：PXP型ハミルトニアンに時間依存離調で入力、長期記憶を多体傷（scar）に帰す（Araiza Bravo, 2022）。Aquila上でサイト依存離調（局所場＝本研究の欠陥の一般化）や位置エンコード；ノイズ無し模擬は古典DNNに並ぶが実機ノイズで大幅劣化（Vitali, 2025）。
- 光学：400モード超のGBSで入力光統計（スクイーズド/コヒーレント/熱）を対照として「量子性の寄与」を検証（Cimini, 2025）。
- **共通点**：実験家が調整するのはエンコードチャネル、プローブ時刻（複数）、読み出し観測量（Z＋ZZ相関）、測定／リセットプロトコルであり、可積分性破れパラメータを主変数とする実験は無い。カオスを扱う研究はいずれも逐次入力に対する記憶容量／IPCを指標としている。

---

## 6. 非線形性・記憶・限界に関する理論

- **線形性の限界**：期待値の線形読み出しを持つQELM/QRCは単一の有効POVMと等価で、入力密度行列に線形な関数しか正確には学べない（Innocenti, 2023）。予測はFourier級数に分解され、周波数集合はエンコードのみで決まり、リザバーと測定は係数しか決めない；読み出しの指数的集中の4機構（Xiong, 2025b）。単一量子ビット回転エンコードでは関数空間はリザバーのサイズ・複雑性で増えず、ショットノイズ下では学習可能アンザッツが横磁場Isingリザバーに勝る（Schütte, 2025）。**→λはリザバーが見る線形汎関数を回転させるだけで表現力を変えない。帰無結果は理論の予測通り。**
- **記憶の起源は非ユニタリ性**：閉じたXXZ鎖は入力リセット以外に縮約チャネルを持たないため、記憶のノブはτで制御されるリセット＋発展のみ（観測されたτ依存と整合）。非定常ESP・部分空間ESPの定義と記憶容量との相関（Kobayashi, 2024c）。
- **ノイズは資源にも制約にもなる**：振幅減衰は中程度で性能を改善し、脱分極・位相減衰は劣化させる（Domingo, 2023）。プログラム可能なノイズチャネルを最適化ハイパーパラメータとする（Fry, 2023）。有限サンプリングノイズは再帰型QRCをより強く劣化させ、SVD切断やフィルタによるデノイズが有効（Ahmed, 2025）。エンタングル相互作用は統計ノイズへの頑健性を高め、量子優位は有限ショットを含めて初めて現れる（Kora, 2025；未検証度高）。

---

## 7. 本研究の位置づけと「ギャップ」

**位置づけ**：本研究は「単一欠陥XXZ鎖」という量子カオス研究で確立された模型（Santos, 2004; Brenes, 2018）を、Fujii–Nakajima型QRCに持ち込み、準位統計と学習性能を同一系で測ろうとした点で、Kobayashi–Motome（2026）や arXiv:2608.28440（2026, 著者未確認）と同じ問題意識を2024年時点で持っていた。模型選択と問いは正当である。

**先行研究に対して弱い／未検証の点（批判的）**
1. **課題と指標の不一致**：静的分類精度は理論的にλ非感受（§6）。IPC、線形/非線形記憶容量、Krylov観測可能度、コヒーレンス、Holevo情報のいずれも測っていない。
2. **λ掃引の設計**：N=11ではGOEプラトーが広く（Pandey, 2020）、かつλ≫Jで再入する（Santos, 2004; Brenes, 2018）。対数グリッドで三領域を跨ぎ、⟨r⟩と精度を同一軸で示す必要がある。τはλ依存のThouless時間で規格化すべき（Kobayashi, 2026）。
3. **準位統計の手続き**：unfoldingと対称性セクター分離の明示がなければKLは偏る（Gubin, 2012）。⟨r⟩に移行すべき。
4. **読み出しの選択**：Δ=0.5の単一欠陥鎖では局所観測量が可積分鎖の熱力学を継承し輸送は弾道的（Brenes, 2018, 2020a,b）。⟨X_i⟩のみではカオスが生む情報を捨てている。二体相関子、流れ型演算子、Y/Z基底、仮想ノード、または拡散的な可積分性破れ（交替場、NNN結合）との比較が必要。
5. **エンコード**：Rz回転はコヒーレンス流入の観点で疑わしい（Kobayashi, 2024b）。Rx/Ryまたは量子ビットリセットのアブレーションが第一の実験。
6. **現実性**：ショットノイズ無し、測定バックアクション無し、fading-memory機構無し。10^3–10^4ショット、弱測定／再スタート、デフェージングの導入は必須（Mujal, 2023; Palacios, 2024）。
7. **ベースラインと統計**：単一分割の0.73、古典ベースライン無し。層化再サンプリング＋同特徴数ESN＋生入力回帰＋ROCKET/DTW（Ruiz, 2021; Bianchi, 2021）。
8. **文献の誤り**：Nakajima(2019)の内容誤記、Santos論文の誌名混同。

**逆に活かせる点**
- 「λ無依存」は失敗ではなく、Brenes et al.とInnocenti et al.の予測の**数値的確認**として再構成できる。「スペクトルカオス≠読み出し感受性」を主張する論文になり得る。
- N=11とN=15の可積分性チェックがすでにあるため、N=7〜15で精度／IPCの有限サイズスケーリング指数をλの関数として求めれば、Freiheit–Campaioli型の超示量的スケーリング検証に直結する。
- 厳密対角化が手元にあるので、Krylov観測可能度・拡散複雑度・非対角行列要素分散・相関ホール時間を同じスペクトルから安価に計算でき、「どの指標が精度を予測するか」の比較研究が可能。
- 中央欠陥は実機（Rydberg局所離調、IBM Trotter化XXZ）に直接移植可能な構成であり、ハードウェア実証への道筋が明確。

---

## 参考文献

1. R. Martínez-Peña, G. L. Giorgi, J. Nokkala, M. C. Soriano, R. Zambrini, Phys. Rev. Lett. 127, 100502 (2021). https://doi.org/10.1103/PhysRevLett.127.100502
2. W. Xia, J. Zou, X. Qiu, X. Li, Frontiers of Physics 17(3), 33506 (2022). https://doi.org/10.1007/s11467-022-1158-1
3. K. Kobayashi, Y. Motome, Phys. Rev. Lett. 136, 040602 (2026). https://arxiv.org/abs/2506.17547
4. S. Cao, W. Xia, X. Li, arXiv:2610.05213 (2026). https://arxiv.org/abs/2610.05213
5. A. Palacios, R. Martínez-Peña, M. C. Soriano, G. L. Giorgi, R. Zambrini, Commun. Phys. 7, 369 (2024). https://doi.org/10.1038/s42005-024-01859-4
6. L. Domingo, F. Borondo, G. Scialchi, A. J. Roncaglia, G. G. Carlo, D. A. Wisniacki, Phys. Rev. A 110, 022446 (2024). https://doi.org/10.1103/PhysRevA.110.022446
7. S. Čindrak, L. Jaurigue, K. Lüdge, Phys. Rev. Research 7, 043190 (2025a). https://arxiv.org/abs/2409.12079
8. S. Čindrak, K. Lüdge, L. Jaurigue, Phys. Rev. Research 7, L042039 (2025b). https://arxiv.org/abs/2502.12157
9. M. Vetrano, G. Lo Monaco, L. Innocenti, S. Lorenzo, G. M. Palma, npj Quantum Inf. 11 (2025). https://doi.org/10.1038/s41534-024-00927-5
10. W. Xiong, Z. Holmes, A. Angrisani, Y. Suzuki, T. Chotibut, S. Thanasilp, arXiv:2505.10080 (2025a). https://arxiv.org/abs/2505.10080
11. A. Sannia, G. L. Giorgi, R. Zambrini, arXiv:2505.10062 (2025). https://arxiv.org/abs/2505.10062
12. J. Freiheit, F. Campaioli, arXiv:2608.25511 (2026). https://arxiv.org/abs/2608.25511
13. N. Keenan, R. Zambrini, arXiv:2608.07677 (2026). https://arxiv.org/abs/2608.07677
14. [著者未検証] "From quantum reservoirs to quantum extreme learning machines through a nearest-neighbor spin chain with tunable quantum memory", arXiv:2608.28440 (2026). https://arxiv.org/abs/2608.28440
15. S. Čindrak, L. Giebeler, N. Götting, C. Gies, K. Lüdge, arXiv:2603.21371 (2026). https://arxiv.org/abs/2603.21371
16. G. R. Malik, A. K. Jaiswal, S. Aravinda, S. K. Mishra, arXiv:2605.01253 (2026). https://arxiv.org/abs/2605.01253
17. K. Fujii, K. Nakajima, Phys. Rev. Applied 8, 024030 (2017). https://doi.org/10.1103/PhysRevApplied.8.024030
18. K. Nakajima, K. Fujii, M. Negoro, K. Mitarai, M. Kitagawa, Phys. Rev. Applied 11, 034021 (2019). https://doi.org/10.1103/PhysRevApplied.11.034021
19. A. Kutvonen, K. Fujii, T. Sagawa, Sci. Rep. 10, 14687 (2020). https://doi.org/10.1038/s41598-020-71673-9
20. R. Martínez-Peña, J. Nokkala, G. L. Giorgi, R. Zambrini, M. C. Soriano, Cognitive Computation 15, 1440–1451 (2023a). https://doi.org/10.1007/s12559-020-09772-y
21. P. Mujal, R. Martínez-Peña, G. L. Giorgi, M. C. Soriano, R. Zambrini, npj Quantum Inf. 9, 16 (2023). https://doi.org/10.1038/s41534-023-00682-z
22. T. Yasuda et al., arXiv:2310.06706 (2023). https://arxiv.org/abs/2310.06706
23. F. Hu, S. A. Khan, N. T. Bronn, G. Angelatos, G. E. Rowlands, G. J. Ribeill, H. E. Türeci, Nat. Commun. 15, 7491 (2024). https://doi.org/10.1038/s41467-024-51162-7
24. K. Kobayashi, K. Fujii, N. Yamamoto, PRX Quantum 5, 040325 (2024). https://doi.org/10.1103/PRXQuantum.5.040325
25. S. Čindrak, B. Donvil, K. Lüdge, L. Jaurigue, Phys. Rev. Research 6, 013051 (2024). https://doi.org/10.1103/PhysRevResearch.6.013051
26. A. Sannia, R. Martínez-Peña, M. C. Soriano, G. L. Giorgi, R. Zambrini, Quantum 8, 1291 (2024). https://doi.org/10.22331/q-2024-03-20-1291
27. R. Martínez-Peña, J.-P. Ortega, Phys. Rev. E 107, 035306 (2023b). https://doi.org/10.1103/PhysRevE.107.035306
28. S. Kobayashi, Q. H. Tran, K. Nakajima, arXiv:2409.12693 (2024b). https://arxiv.org/abs/2409.12693
29. S. Kobayashi, Q. H. Tran, K. Nakajima, Phys. Rev. E 110, 024207 (2024c). https://arxiv.org/abs/2403.02686
30. L. F. Santos, J. Phys. A: Math. Gen. 37, 4723 (2004). https://doi.org/10.1088/0305-4470/37/17/004
31. A. Gubin, L. F. Santos, Am. J. Phys. 80, 246 (2012). https://arxiv.org/abs/1106.5557
32. V. Oganesyan, D. A. Huse, Phys. Rev. B 75, 155111 (2007). https://arxiv.org/abs/cond-mat/0610854
33. Y. Y. Atas, E. Bogomolny, O. Giraud, G. Roux, Phys. Rev. Lett. 110, 084101 (2013). https://arxiv.org/abs/1212.5611
34. O. S. Barišić, P. Prelovšek, A. Metavitsiadis, X. Zotos, Phys. Rev. B 80, 125118 (2009). https://arxiv.org/abs/0901.4487
35. E. J. Torres-Herrera, L. F. Santos, Phys. Rev. E 89, 062110 (2014). https://arxiv.org/abs/1402.7084
36. M. Brenes, E. Mascarenhas, M. Rigol, J. Goold, Phys. Rev. B 98, 235128 (2018). https://arxiv.org/abs/1810.03640
37. M. Brenes, T. LeBlond, J. Goold, M. Rigol, Phys. Rev. Lett. 125, 070605 (2020a). https://arxiv.org/abs/2004.04755
38. M. Brenes, J. Goold, M. Rigol, Phys. Rev. B 102, 075127 (2020b). https://arxiv.org/abs/2005.12309
39. L. F. Santos, F. Pérez-Bernal, E. J. Torres-Herrera, Phys. Rev. Research 2, 043034 (2020). https://doi.org/10.1103/PhysRevResearch.2.043034
40. M. Pandey, P. W. Claeys, D. K. Campbell, A. Polkovnikov, D. Sels, Phys. Rev. X 10, 041017 (2020). https://doi.org/10.1103/PhysRevX.10.041017
41. G. Zisling, L. F. Santos, Y. Bar Lev, SciPost Phys. 10, 088 (2021). https://doi.org/10.21468/SciPostPhys.10.4.088
42. J. Dambre, D. Verstraeten, B. Schrauwen, S. Massar, Sci. Rep. 2, 514 (2012). https://doi.org/10.1038/srep00514
43. M. Inubushi, K. Yoshimura, Sci. Rep. 7, 10199 (2017). https://doi.org/10.1038/s41598-017-10257-6
44. T. Hülser, F. Köster, K. Lüdge, L. Jaurigue, Nanophotonics 12(5), 937–947 (2023). https://doi.org/10.1515/nanoph-2022-0415
45. J. Chen, H. I. Nurdin, N. Yamamoto, Phys. Rev. Applied 14, 024065 (2020). https://doi.org/10.1103/PhysRevApplied.14.024065
46. T. Kubota, Y. Suzuki, S. Kobayashi, Q. H. Tran, N. Yamamoto, K. Nakajima, Phys. Rev. Research 5, 023057 (2023). https://doi.org/10.1103/PhysRevResearch.5.023057
47. M. Kornjača, H.-Y. Hu, C. Zhao, J. Wurtz, P. Weinberg, et al., arXiv:2407.02553 (2024; Nat. Commun. 2025版あり、巻号未確認). https://arxiv.org/abs/2407.02553
48. F. M. Bianchi, S. Scardapane, S. Løkse, R. Jenssen, IEEE TNNLS 32(5), 2169–2179 (2021). https://doi.org/10.1109/TNNLS.2020.3001377
49. A. P. Ruiz, M. Flynn, J. Large, M. Middlehurst, A. Bagnall, Data Min. Knowl. Discov. 35, 401–449 (2021). https://doi.org/10.1007/s10618-020-00727-3
50. B. Li, X. Rong, Y. Li, The Scientific World Journal 2014, 906546 (2014). https://doi.org/10.1155/2014/906546
51. S. Mohammadinejad, J. V. Deshmukh, L. Nenzi, Proc. HSCC 2020, DOI 10.1145/3365365.3382218. https://arxiv.org/abs/1907.10265
52. A. Kodali, P. Singh, P. Pandey, K. Bhatia, S. Devendrababu, S. Ganguly, arXiv:2510.25183 (2025). https://arxiv.org/abs/2510.25183
53. A. Senanian et al. (P. L. McMahon), Nat. Commun. 15, 7490 (2024). https://doi.org/10.1038/s41467-024-51161-8
54. Y. Suzuki, Q. Gao, K. C. Pradel, K. Yasuoka, N. Yamamoto, Sci. Rep. 12, 1353 (2022). https://doi.org/10.1038/s41598-022-05061-w
55. M. Negoro, K. Mitarai, K. Fujii, K. Nakajima, M. Kitagawa, arXiv:1806.10910 (2018). https://arxiv.org/abs/1806.10910
56. R. Araiza Bravo, K. Najafi, X. Gao, S. F. Yelin, PRX Quantum 3, 030325 (2022). https://doi.org/10.1103/PRXQuantum.3.030325
57. V. Cimini et al. (P. L. McMahon), arXiv:2505.13695 (2025). https://arxiv.org/abs/2505.13695
58. G. Vitali et al., arXiv:2510.04747 (2025). https://arxiv.org/abs/2510.04747
59. L. Innocenti, S. Lorenzo, I. Palmisano, A. Ferraro, M. Paternostro, G. M. Palma, Commun. Phys. 6, 118 (2023). https://doi.org/10.1038/s42005-023-01233-w
60. W. Xiong, G. Facelli, M. Sahebi, O. Agnel, T. Chotibut, S. Thanasilp, Z. Holmes, Quantum Mach. Intell. 7, 20 (2025b). https://arxiv.org/abs/2312.15124
61. N.-E. Schütte, N. Götting, H. Müntinga, M. List, D. Brunner, C. Gies, arXiv:2501.15528 (2025). https://arxiv.org/abs/2501.15528
62. O. Ahmed, F. Tennie, L. Magri, Quantum Mach. Intell. 7, 31 (2025). https://arxiv.org/abs/2409.01394
63. L. Domingo, G. Carlo, F. Borondo, Sci. Rep. 13, 8790 (2023). https://doi.org/10.1038/s41598-023-35461-5
64. D. Fry, A. Deshmukh, S. Y.-C. Chen, V. Rastunkov, V. Markov, Sci. Rep. 13, 19326 (2023). https://doi.org/10.1038/s41598-023-45015-4
65. Y. Kora, C. Simon, arXiv:2504.17837 (2025). https://arxiv.org/abs/2504.17837

注記: 全文を確認できていない文献があります。「未検証」と記した数値は、原典を確認してから引用してください。
