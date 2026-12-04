# evidence/28: LiquidAI d1-2B を LoRA で調整し、間隔の決め方として L_v2 と M_v2_full を上回った（2026-12-04）

利用者の2026-12-04の依頼により、agy（`agy -p`、gemini-4-neon-medium）と main の Claude session という2人の
調整役が、hpc-debian の1枚のGPUを`flock /tmp/ev28/gpu.lock`で交代しながら使い、LiquidAI の d1-2B
（evidence/27で素のまま採点した模型）に LoRA を当てて、状態確認の間隔を選ぶ役として育てた。データが足りなく
なったら seed 1〜70 の replay を回し直して増やし、調整した d1 が調整し直したgemma（`L_v2`）と学んだ小さな
neural net（`M_v2_full`）の両方を、はっきり上回ったら止める、という依頼である（spec.md）。

## 問いと答え

**d1にLoRAを当てた系列のうち、agyの`A3`からclaudeが蒸留で育てた`C4p`のstep2000が、最後の採点でL_v2と
M_v2_fullの両方をはっきり上回り、spec.md4節の止める条件を満たした。** 最後のseed81〜100、40本の流れでの
得の中央値は+26.42%（区間[+21.54, +30.61]）、`M_v2_full`との差は+6.58点（区間[+2.65, +10.95]）、`L_v2`
との差は+6.80点（区間[+3.10, +10.63]）で、どちらも0を挟まず、spec.mdの目安3.80点を上回る。これで一手は
止まり、裏で準備していた`C4`（A4aをd1へ1.23M件の状態でフル蒸留する手）は学習を1歩も進めずに止めた。

## 依頼と二人の調整役

seedの割り方はチケット13の形（evidence/27のREADMEが立てた、2つの割り方のうち厳しい方）をそのまま使う
（spec.md1節）。GPUはhpc-debianのRTX PRO 5000 Blackwellが1枚だけで、どちらの調整役のジョブも
`/tmp/ev28/gpu.lock`を取ってから動く。書き込みは各調整役が自分の`/tmp/ev28/<tuner>/`の下だけに置き、
`~/Development/semindex-learn`は読むだけ、Hugging Faceのトークンは読まない（spec.md3節）。

## seedの役割

| seed | 役割 | 結果を読めるのは |
|---|---|---|
| 1〜70 | 学習データ（ラベル、DAggerの行、教師の行、replayの回し直し） | 両方の調整役 |
| 71〜80 | dev（keep/revertの判断と、模型・epoch・問いの文の選び全部） | 両方の調整役 |
| 81〜100 | 最後の採点（4節のfinalistだけ、一手を通して最大3回まで） | main sessionだけ |
| 121〜160 | 一切使わない（学習・ラベル・選び・調整・採点のどこにも使わない） | 誰も使わない |

「もっとデータが要る」という利用者の回しなおすという言葉は、seed1〜70の上での replay の回し直し（DAgger
の周を増やす、流れを増やす、教師の行を増やす）を指し、別のseedの範囲を開く事を指さない（spec.md1節）。

## 測り方（一つだけ）

測り方は1つに決めて、両方の調整役がそのまま使う。`common/eval_d1lora.py`はevidence/27の`eval_d1.py`
（さらにその元はevidence/26の`eval_l_v2.py`）の写しに`--adapter`を足した物で、zero-shotなら`--adapter`
無し、LoRAを当てた物は`--adapter`付きで同じ経路を通る（`eval_d1lora.py`冒頭のコメント）。得はチケット12
の形のままで、固定の腕3本が作る両対数の線に対する得を流れごとに取り、40本の中央値を読む。差は流れごとに
得の差を取ってから中央値を取る（bootstrap2000回、rng20261128、`common/gain_dev.py`）。評価の区間は、
流れごとの95%区間の下端と上端を、それぞれ40本の中で中央値を取った値であり、点の中央値をそのまま挟む区間
ではない（evidence/26・27のREADMEと同じ注記、`gain_dev.py`のコードで確認済み）。devの参照行（固定の腕3本、
式の決まりF、`M_v2_full`、`L_v2`、素のd1）はmain sessionが最初の一手より前に1回だけ作った
（`common/dev/`、spec.md2節）。この測り方がevidence/27の素のd1の行をbyte単位で再現する事は、spec.md2節が
使う前の条件として求めている。hpc-debianの`/tmp/ev28/common/proof1_run.sh`がseed81の流れ0と1を
`--adapter`無しで流し、その2行（`/tmp/ev28/common/proof1.csv`）はevidence/27の`eval_d1.csv`の同じ2行と
byte単位で一致した（2026-12-04にもう一度照らして確かめた）。

## 試みの表

| id | 役 | 仮説 | devの得（区間） | 差 | 判定 |
|---|---|---|---|---|---|
| A1 | agy | `L_v2`のRound1の作り方をそのままd1に移す | +18.12 [+11.29, +23.76] | 初めて残った手（素のd1 -4.39）。`M_v2_full`差 -1.84、`L_v2`差 -1.64 | keep |
| A2 | agy | d1自身の軌跡の上でDAgger、先読みの点を付ける | +17.20 [+11.25, +23.01] | A1差 -0.92。`M_v2_full`差 -2.75、`L_v2`差 -2.05 | revert（A1と見分けられない） |
| C1 | claude | `M_v2_full`とFの軌跡から作った先読みの点で期待コスト学習、fresh LoRA | ep1 +0.25 [-1.53, +1.77]、ep2 +0.01 | A1差 およそ-17.9 | revert（1本の腕に潰れて学習に失敗した） |
| A3 | agy | A1から教師（distill）の行だけを抜く | +21.06 [+15.82, +26.11] | A1差 +4.15 [-1.10, +9.42]。`M_v2_full`差 +1.54、`L_v2`差 +2.12 | keep（新しい最良、finalistではない） |
| C2 | claude | 先読みの点にsoft-target CEを使い、C1の潰れを直す | +16.50 [+9.95, +23.51] | A1差 -1.62。`M_v2_full`差 -4.10、`L_v2`差 -2.47 | revert（A1と見分けられない） |
| A4a | agy | 前提の試し：`M_v2_full`のMLPを149,426行の先読みコストで再学習、expcost+softKL | +25.97 [+19.30, +31.56] | `M_v2_full`差 +6.69、`L_v2`差 +7.08 | premise-test（確かめ済み、新しいMLの基準） |
| A4b | agy | 前提の試し：同じ行でsoftce損失 | +23.04 [+16.95, +28.69] | `M_v2_full`差 +2.56、`L_v2`差 +3.88 | premise-test |
| A4c | agy | 前提の試し：元のev22/dagger行と先読み行を混ぜる、expcost+softKL | +25.76 [+20.17, +31.11] | `M_v2_full`差 +5.63、`L_v2`差 +6.96 | premise-test |
| A5a | agy | 前提の試し：先読み行を438,246行まで増やす（streams4-11を追加） | +26.30 [+20.43, +32.82] | `M_v2_full`差 +6.63、`L_v2`差 +7.96、A4a差 +0.69 | premise-test |
| A5b | agy | 前提の試し：A4aのアンサンブルの種を変えた振れ幅（seed20261299） | +24.31 [+19.11, +30.27] | `M_v2_full`差 +5.89、`L_v2`差 +6.01、A4a差 -0.89 | premise-test |
| C3 | claude | d1 + fresh LoRAに、A4aのecKL損失をA4aと同じ149,426行で学ばせる | +17.33 [+12.80, +22.40] | A3差 -3.93、A4a差 -8.77、`M_v2_full`差 -2.52、`L_v2`差 -1.76 | revert（d1の集まり+16.5〜+21の中） |
| A6 | agy | 前提の試し：A4aのMLPを、engineの状態もfeat_v2も使わずstate_textだけから作った261次元の特徴で学ぶ | +26.35 [+20.52, +32.03] | `M_v2_full`差 +6.70、`L_v2`差 +7.34、A4a差 +0.18 | premise-test |
| A7 | agy | 蒸留用の状態の集め（1,078,097件、A4aの教師softmax付き） | 採点なし（データ作り） | -- | data |
| C4p | claude | A3から初めて、A4aの雑音のない出力そのものへ蒸留する | +26.32 [+20.84, +32.41] | A3差 +5.96、`M_v2_full`差 +7.11、`L_v2`差 +7.74、A4a差 +0.91 | keep（finalist1、81〜100で合格、一手は止まる） |
| C4 | claude | C4pから、A4aをd1へ1.23M件の状態でフル蒸留する | 学習せず | -- | 止めた（1歩も学習していない） |

表の数字は共有の決定録（`.scratch/ev28/decision.tsv`、tree の外）から取り、その写しを
このdirectoryの`decisions.tsv`に置いた（2026-12-04 21時の時点の全行）。offline_rule.md末尾の
「13 attempts logged」は前提の試しも数えた数で、d1のadapterをevalで測った手（A1、A2、C1、A3、C2、C3、C4p）
だけを数えると7になる。どちらでもspec.md4節の「6回以上」を満たす。

差の中央値は、上の表のdevの得どうしを引いた値とは一致しない。40本それぞれで差を取ってから、その40個の
中央値を取っているためである（evidence/26・27のREADMEと同じ計算）。例えばA3のdevの得+21.06からA1の
+18.12を引くと+2.94になるが、表のA3差は+4.15である。

## 診断の筋

なぜ`M_v2_full`・`L_v2`に並ぶ所までは複数の手で届くのに、そこを明確に超える手がC4pまで無かったか、調べた
筋をたどる。

最初の天井の見積もり（`common/headroom.md`、調整を始める前、devのseed71〜80だけ）では、1手先読みの決め方
（評価のrunをforkして、腕ごとに続きまで回し一番良い腕を取る）が`M_v2_full`より+18.5〜+24.7点上に出たが、
先読みはそのseedの切断の時刻表を知っているので、これは届く値ではない。上からの目安に過ぎなかった。状態だけ
を読む決め方が届く所は`M_v2_full`の+18.8%と先読みの+37.8%の間のどこかとしか言えず、spec.md4節の+3.80点
を約束できる根拠はまだ無かった。

A1（agyが`L_v2`のRound1の作り方をそのままd1に移した手）は+18.12で最初に残ったが、A2（d1自身の軌跡で
DAgger）とC2（soft-target CEでC1の潰れを直した手）はどちらもA1と見分けられない所で止まり、C1（fresh LoRA
に期待コスト学習）は1本の腕に潰れて学習そのものに失敗した。4つの学習の信号が全部`M_v2_full`の近く
（dev+16.5〜+18.1）に集まったのを見て、`claude/headroom2_rule.md`は次の確かめをあらかじめ決めておいた。
評価のrunの中でforkした子の切断の時刻表だけをseed1〜70の別のseedの物に差し替える「時刻表を知らない1手
先読み」（LA_blind）を測り、`M_v2_full`との差が+3.80点に届かず区間が0を挟むなら、状態だけを読む決め方に
測れる余地は無いとして調整を止めて報告する、という読み方である。

結果、LA_blindと`M_v2_full`の差は+0.06点（区間[-7.83, +8.11]）で、この読み方のとおりなら止めて報告する
所だった。だがこの読み方は数分後に使われなかった。agyの前提の試しA4a、`M_v2_full`と同じ369次元のMLPを、
同じ先読みのコスト行（149,426行）の上でexpcost+soft-KL損失で学び直した物が、`M_v2_full`との差+6.69点
（区間[+0.84, +12.40]）を出したからである。1手先読みの子は時刻表を知らないと腕を選べなかったが、多くの
未来の平均コストで学んだ小さなMLPは腕を選べた。LA_blindは天井ではない。「1手先読み・続きはF」という決め方
自身が弱かっただけだとわかった。あらかじめ書いた止める読み方は、ここで宙に浮いたまま、後から出た数字に
よって使われなかった、という記録として残る。

A4aの前提は確かめ済みである。新しいプロセスでdevの400本を流し直すとCSVがbyte単位で一致する事、
入力に費用・seed・判断の番号が入らず、正規化と epoch の選びがseed1〜70の中で閉じている事、`M_v2_full`より良い流れが40本中38本・良いseedが10本中10本である事を
確かめた（decision.tsvのA4aの行の注記）。

ではA4aと同じ損失・同じデータをd1自身に当てたらどうなるか。C3（d1 + fresh LoRAに、A4aのecKL損失をA4aと
同じ149,426行で学ばせた手）は+17.33で、A1・C2と同じ集まり（+16.5〜+18.1）に止まった。A4aは届くのにd1は
届かない。ここで、A4aが使う材料がd1のプロンプトに入っているかどうかを確かめる必要が出た。

`offline_rule.md`のoffline fit check（dev・採点のどちらでもないseed1〜70のstreams4-11、A4a・A3・C3の
どれも学習に使っていない行から2000行ずつ取ったサンプル）で、各決め方がA4aとどれだけ同じ腕を選ぶか
（agreement）と、A4aのregretにどこまで追いつけたか（h）を測った。A3はA4aとのagreementが0.810、h=0.73。
C3はagreement0.743、h=0.64で、0.50〜0.75の間（読み方の3つ目、「読み方なし」の帯）に入り、C3がA4aに追い
つけない理由がfit不足なのか学習の仕方の方なのかは、この数字だけでは決まらなかった。この帯に入った時は次に
agyのA6（engineの状態もfeat_v2も使わず、プロンプト文字列`state_text`だけから作った261次元の特徴）を見る、
と読み方があらかじめ決めてあった。

A6はdev+26.35（区間[+20.52, +32.03]）で、A4aとの差はわずか+0.18点だった。A4aの369次元の特徴が持つ情報は、
d1が読むプロンプト文字列`state_text`の中にそのまま入っている。d1が+16.5〜+21に留まっていた理由は、
プロンプト文に情報が無い事ではない。学習の仕方の方にある。

そこで次の手C4pは、A4a自身の雑音の無い出力を写す事を試した。先読みのコスト行は1行ごとの雑音が大きく
（1位と2位の差の典型は130ms、passの揺れは1000ms近くあり、学習が終わったA4a自身も一番良い腕を44%しか
当てられない）、その雑音がd1の学習を妨げていた可能性があった。A4aは学習が終わった固定の重みなので、同じ
状態への出力は毎回同じで雑音を持たない。C4pはA3から初めて、A4aのアンサンブルのsoftmax出力へのsoft
cross-entropyで学習した。学習に使った行は、claudeが`claude/distill_teacher.py`でA4aの教師softmaxを付けた
元の149,426行（r0_m・r0_f・A2_la_labels、streams0-3）である。agyのA7が別途用意した1,078,097件の状態は、
この149,426行とは別口で、フルの蒸留（C4）用に取ってあったが、C4は学習せずに止まったので使われていない。
held-outのstreams4-11上でのA4aとのagreementは、初めのA3の0.810から、step1000で0.948、step2000で0.962
まで上がった。読み方（agreement0.92以上ならd1はA4aの決め方をプロンプトから表せる、という事前の決め）に
照らして、d1は確かにA4aの決め方を表せるとわかった。devで測ると+26.32（区間[+20.84, +32.41]）、
`M_v2_full`差+7.11、`L_v2`差+7.74で、spec.md4節のfinalistの条件（dev上で両方の差が+3.80点以上、区間が0を
挟まない）を満たし、finalist1として最後の採点に回った。最後のseed81〜100では+26.42（区間[+21.54, +30.61]）
となり、一手は止まった。

## 最後の表（seed81〜100、40本の流れ、800本、ticket12の形）

| 決め方 | 800本の平均点（ms） | 得の中央値 | 区間 |
|---|---|---|---|
| 固定3.695秒 | 40,811.181 | -- | -- |
| 固定6.0秒 | 37,035.920 | -- | -- |
| 固定10.043秒 | 39,855.665 | -- | -- |
| 式の決まりF | 36,150.829 | +6.45% | [+0.89, +11.84] |
| 学んだ小さなneural net（`M_v2_full`） | 32,694.582 | +19.31% | [+14.33, +24.38] |
| 調整し直したgemma（`L_v2`） | 32,785.105 | +19.32% | [+14.73, +23.63] |
| **調整したd1（finalist1、`C4p`のstep2000）** | **31,386.411** | **+26.42%** | **[+21.54, +30.61]** |

| 差 | 中央値 | 区間 | seen／40 |
|---|---|---|---|
| 調整したd1 − `M_v2_full` | +6.58 | [+2.65, +10.95] | 32 |
| 調整したd1 − `L_v2` | +6.80 | [+3.10, +10.63] | 36 |

調整したd1の腕の配り方は短0.486・中0.105・長0.409で、`L_v2`・`M_v2_full`と同じく3つの腕を使い分けている
（evidence/27の素のd1は長い腕をほとんど選べていなかった）。

## 気を付ける事

- **A4aはdev上で3つの変種（A4a・A4b・A4c）を比べた中で一番良かった物を本採用に選んでいる。** 3つとも
  devを見る前に決めた変種だが、どれを基準として先へ進めるかの選び自体はdevを見てから行った。
- **devの区間は、点の中央値をそのまま挟む区間ではない。** 流れごとの95%区間の下端と上端を、それぞれ40本
  の中で中央値を取った値であり、`gain_dev.py`のコードを読んで確かめた。
- **1手先読みの先読みラベルは、1行ごとにはほとんど雑音である。** 1位と2位の差の典型は130msで、1回のpoll
  の重みと同じくらいしかなく、学習の終わったA4a自身も一番良い腕を44%しか当てられない。この雑音こそ、
  C3がA4aの損失をそのまま使っても伸びなかった理由の一つである。
- **フルの蒸留（C4、A4aをd1へ1.23M件の状態で写す手）は、学習を1歩も進めずに止めた。** finalist1が止める
  条件を満たした21時に、その最初のステップの前で止まっている。
- **`L_v2`・`M_v2_full`は、81〜100を見ながら選ばれた決め方である**（evidence/26のREADME）。2つの
  数字は良く見える方へ偏っている可能性がある。ただしC4pの系譜も、その時に選ばれた作り方を引き継いでいる。
  A3は`L_v2`の作り方で、A4aは`M_v2_full`の特徴・MLP・損失を使い、その学習データには`M_v2_full`自身が選んだ
  軌跡が入る。だから「81〜100で上回る事は厳しい比べである」というspec.mdの一文は、半分しか当たらない。
- **得の大半はA4aの物で、d1が自分で足した分は測れていない。** devでC4pとA4aの差は+0.91（区間[-1.85, +3.95]）
  である。示せたのは「d1は、`L_v2`・`M_v2_full`を上回る小さなnetを、プロンプトから写せる」所までである。
- **C4pを学習した`train_lora.py`は、そのままの形では残っていない。** C4pの学習（18:43〜19:42）の後で、C4の
  ために`--val-seeds`などを足した（hpcの`/tmp/ev28/claude/train_lora.py`の更新は20:11、このdirectoryの
  `common/train_lora.py`はその後の版）。足した引数は既定値で前の動きを変えない作りで、C4pの学習記録
  （`C4p_train.log`）とデータの中身は確かめ役が直に調べたが、C4pを動かした版との一致をbyteで示す物は無い。
- **finalistであるC4pの土台はA3で、A3自身とそのepoch（ep2をep1より採る事）はdevを見て選んでいる。** C4p
  のcheckpoint（step2000）そのものはdevを見ずに決めた物だが、その下にはdevで選んだ段が1つある。
- **蒸留の目標であるA4a自身は、81〜100の数字を持たない。** C4pはdev上でA4aと見分けられない（差+0.91、
  区間[-1.85, +3.95]）。finalistはA4aの写しだが、A4a自身が81〜100でどうなるかは確かめていない。
- **`headroom2_rule.md`が調整の途中で立てた「止めて報告する」という読み方は、数分後にagyのA4aの数字
  によって使われなかった。** あらかじめ決めた読み方が、後から出た数字で宙に浮いたまま記録に残っている。
- **finalistの重みはtreeに置いていない。置き場はhpc-debianの`~/ev28/claude/adapters/C4p/step2000`である。**
  調整は`/tmp/ev28`で走らせた。2026-12-05に、その木を丸ごと`~/ev28`へ写した。照合できるよう、sha256を残す：
  `adapter_model.safetensors` = `fa90d4d837851a2c1562cd7c5b51761f97ac060fb51e3190abd41a54899b4d7e`
  （r=32、alpha=64、土台のd1-2Bのsnapshotは`a6bce774...`）。写しの重みも同じsha256だった。
  - `/tmp/ev28`の`hf-home`、`pylib`、`repo`は、別の`/tmp`の木（`/tmp/ev27-d1`、`/tmp/ev25-l`）へのsymlinkだった。
    `~/ev28`には中身ごと写したので、土台のd1-2Bの重みも`~/ev28/hf-home`にある。
  - `~/ev28/.venv`は、`~/Development/semindex-learn/.venv`へのsymlinkである。
  - `store`は鍵を含むので写していない。`/tmp/ev25-l/store`が消えたら、evidence/25の手順で作り直す。
  - 写しが使える事は、`ROOT=$HOME/ev28`でdevのseed71の流れ0と1を流し直して確かめた。2行は
    `claude/dev/d1_C4p.csv`の同じ2行とbyte単位で一致した。
- **最後の数の確かめ。** 独立の確かめ役が、`final_gain.sh`とevidence/27の`gain_d1.py`の2つの経路で同じ数を
  出し直した。seed81の40本を流し直すと、最後のCSVの同じ40行とbyte単位で一致した（sha256
  `0ff2a4d4...`）。81〜100で採点した調整済みのadapterはC4pだけで、121〜160はどのCSVにも無い。

## 作り直し方

hpc-debianで、`~/ev28`の写しを使う。記録の台本は`/tmp/ev28`の上で走らせた物なので、下のコマンドは
`/tmp/ev28`を`$ROOT`に置き換えてある。

```bash
export ROOT=$HOME/ev28 STORE=/tmp/ev25-l/store PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export PYTHONPATH=$ROOT/claude:$ROOT/common:$ROOT/pylib:$ROOT/repo/src
PY=$ROOT/.venv/bin/python3
```

学習をやり直す（`claude/chain_C4p.sh`の中の実コマンド、GPUは`flock $ROOT/gpu.lock`の下）:

```bash
flock $ROOT/gpu.lock $PY -B $ROOT/claude/train_lora.py \
  --data $ROOT/claude/data/distill_A4a.jsonl.gz \
  --text-field state_text --score-field costs --teacher-field teacher_p \
  --out $ROOT/claude/adapters/C4p_rerun --init-adapter $ROOT/agy/adapters/A3 \
  --loss distill --lr 1e-4 --warmup-steps 100 --batch 32 --micro-batch 8 \
  --epochs 2 --max-steps 2000 --checkpoint-steps 1000,2000 \
  --seed 20261204 --max-minutes 75
```

最後の採点をやり直す（`claude/run_final_C4p.sh`、main sessionだけがseed81〜100を開く）:

```bash
flock $ROOT/gpu.lock $PY -B $ROOT/common/eval_d1lora.py \
  --name d1_C4p --adapter $ROOT/claude/adapters/C4p/step2000 \
  --seeds 81-100 --streams 0-39 --workers 4 --device cuda \
  --out-csv $ROOT/claude/final/d1_C4p_final_rerun.csv
```

得の表を作り直す（このworktreeで、`common/final_gain.sh`）:

```bash
bash common/final_gain.sh "d1_C4p=claude/final/d1_C4p_final.csv:d1_C4p" \
  > claude/final/gain_C4p_final.txt
```

devの得を見直す時は`common/dev_gain.sh`を同じ形で使う。finalistの重みは**hpc-debianの
`~/ev28/claude/adapters/C4p/step2000`にある**。消えていれば、上の学習コマンドをもう一度走らせる
よりほかに取り戻す手は無い。

## ファイル

- `spec.md`: この一手の約束（seedの割り方、測り方、finalistと止める条件）
- `decisions.tsv`: 共有の決定録の写し（2026-12-04 21時の時点の全行）
- `common/`: 両方の調整役が共有する測り方（`eval_d1lora.py`、`train_lora.py`、`gain_dev.py`、
  `dev_gain.sh`、`final_gain.sh`）とdevの参照行（`common/dev/`）、調整前の天井の見積もり
  （`headroom.md`、`headroom2_rule.md`、`headroom2.py`）
- `agy/`: agyの仮説ごとの記録（A1〜A7の`.md`と学習・評価の台本、devのCSVと得の表）
- `claude/`: main sessionの仮説ごとの記録（C1・C3・offline_rule.md・headroom2_run.mdと学習・評価・蒸留の
  台本）、最後の採点（`claude/final/`）
