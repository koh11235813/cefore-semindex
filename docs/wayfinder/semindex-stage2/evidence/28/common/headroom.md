# evidence/28 headroom: この replay で決め方はどこまで良くなりうるか（2026-12-04、seed 71〜80 のみ）

調整を始める前に、「+19.3 % を、はっきり上回る」と約束できる余地がこの replay にあるかを見積もった。
読みと計算は全部 seed 71〜80（dev）の上だけで行い、seed 81〜100 と 121〜160 では何も回していない。
81〜100 の数は、evidence/26・27 に既に出ている値を引いただけである。

## 結論

- **evidence/22〜27 に、この replay・この得の形で測った上限（oracle・hindsight の方針の得）は無い。**
  近いのは evidence/18 の V（先を全部知った方針）だけで、得は +78〜+94 %。ただし別の採点（7 本の固定の腕の線、
  別のマス）で、ノードが知りえない事を 3 つ知っている値なので、ここの比べには使えない。
- そこで dev の上で、各判断で 3 つの腕を実際に先まで回して一番良い腕を取る「1 手先読み」の決め方を作って測った。
  **先読みの得は +37.8〜+44.5 %（dev、4 本の流れ）で、同じ行の `M_v2_full`（+18.8 %）より +18.5〜+24.7 点上にある。**
  spec の目安 3.80 点の 5 倍ほどの開きである。
- **ただしこの先読みは、d1 が見られない事を知っている。** replay の run は seed ごとに切断の時刻とレコードの
  作られる時刻が決まっていて（`../21/predict.py` の `run_dict`）、流れ・pass で変わるのは lag と jitter だけである。
  先読みの子は同じ seed の切断の時刻表のまま先を回すので、「この後いつ切断が明けるか」を知っている。
  さらに子は engine の状態を丸ごと持って分かれる（全部のノードの持ち分と timer）ので、この対の観測より多くを使っている。
  なので +37.8 % は**達成できる値ではなく、上からの目安**であり、状態だけを読む決め方が届く所はその間
  （+18.8〜+37.8 %）のどこかにある。どこにあるかは、この計算では分からない。
- **`M_v2_full` 比の余地は未測定で、上からの目安が +18.5 点である。0 点に近い可能性も消せていない。**
  なので「+3.80 点以上で止まる」（spec 4 節）を今の時点で約束できる根拠は無い。
  状態だけを読む決め方でまだ伸びる兆しとして repo にあるのは 1 つだけで、`M_v2_full` の r0 から r1 へ、
  自分の軌跡の上の DAgger 1,120 行を足して dev の平均点が 32,257.296 → 31,659.855 ms（-597 ms）に下がった事
  （`../26/REPORT.md` 4 節）である。
- 次に測るべき物: 時刻表を知らない先読み（子の中の切断の時刻表とレコードの作られる時刻を seed 1〜70 の別の物に
  差し替える）。これで状態だけの天井の位置が分かる。この directory では作っていない。

## 何をしたか

### 先読みの決め方（`headroom_oracle.py`、付録 A）

評価の replay（`../26/eval_harness.py` と同じ `LBL.run_dict(0.2, seed)`、同じ流れの seed
`R.rep_seed(LAG_PREFIX, 0.2, seed, stream)`、同じ `PORT.Engine(..., "B", ...)`）の中で、決め方が次をする。

1. resolution の判断が来るたびに（agent の止まる時刻 `t0 + 130 s` 以降は除く。そこでは全部の腕が同点）、
   走っている simulation を `os.fork` で腕 × pass の数だけ分ける。
2. 子は、その判断でその腕を返し、それより後の全部のノード・全部の対の判断を「続きの方針」に任せて最後まで回し、
   evidence/22 の点（`SCORE.delay + WEIGHT × polls`、WEIGHT 104.29595912307323）を親へ返す。
3. 親は平均点が一番低い腕を取り（同点は腕の順、`label.pick` と同じ）、先へ進む。

これは evidence/22 の反実仮想ラベル（「今この腕、後は F」）を、一様な roll-in の上ではなく、先読み自身の
軌跡の上で毎回計算したものに当たる。

| 名前 | 続きの方針 | pass | 子が見る先の lag・jitter |
|---|---|---|---|
| `LA_M_clair` | `M_v2_full` | 1 | 評価の run と同じ（re-key しない）。先の揺らぎまで知っている |
| `LA_M_J4` | `M_v2_full` | 4 | pass ごとに re-key（`rekey_streams("hr:k{k}j{j}")`）。先の揺らぎは知らない |
| `LA_F_J4` | F | 4 | 同上 |

3 つとも、切断の時刻表とレコードの作られる時刻は評価の run と同じ物を見ている（上の結論 3 つめ）。

### 規模

seed 71〜80 × 流れ 0〜3 = 40 run ずつ。1 run が `LA_M_J4` で約 160 秒かかり、400 run（流れ 40 本）は
local の 5 worker で 3 時間を超えるので、流れを 4 本に減らした。seed は 10 個全部残したので、流れごとの
得（10 seed の上での線）はそのまま定義される。

## 確かめた事

| # | 確かめた事 | 結果 |
|---|---|---|
| 1 | dev の参照行が `../26/REPORT.md` 4 節の値を再現する（400 run ずつ、`ref.py`） | const3.695 39,856.734、const6.000 35,676.403、const10.043 39,404.887、F 34,924.312、`M_v2_full` 31,659.855。5 つとも 3 桁まで一致 |
| 2 | fork の仕組みが run を変えない（`--check`）。素の `M_v2_full` を走らせ、50 番目の判断で子を 1 つ分け、子は同じ腕・同じ方針・re-key 無しで続ける | seed 71〜72 × 流れ 0〜1 の 4 本で、子の点と親の点が完全に一致（例: 71/0 30483.966604245667 = 30483.966604245667） |
| 3 | 送信時の仮の timer が resolution より先に発火した数（`provisional_fired`） | 3 つの先読みとも 40 run で 0 |

## 結果（dev seed 71〜80、流れ 0〜3、チケット 12 の得の形、rng 20261128、2000 回）

得は流れごとに 10 seed の上で固定 3 腕の log-log の線に対して取り、4 本の中央値を読む（`gain_dev.py`、付録 B）。
差は流れごとに得の差を取ってから中央値を取る。

| 決め方 | 平均点（ms、40 run） | polls | 得の中央値 | 区間 | 流れごとの得 |
|---|---|---|---|---|---|
| F | 34,296.121 | 183.800 | +12.06 % | [+3.09, +19.04] | +12.05 +12.07 +6.24 +12.44 |
| `M_v2_full` | 31,633.479 | 136.925 | +18.76 % | [+13.00, +24.71] | +17.40 +19.57 +20.70 +17.95 |
| `LA_M_J4` | 27,313.225 | 125.775 | **+37.83 %** | [+33.19, +42.00] | +40.22 +38.09 +37.57 +36.40 |
| `LA_F_J4` | 27,106.839 | 132.800 | **+40.32 %** | [+35.66, +45.07] | +41.97 +40.70 +39.94 +35.39 |
| `LA_M_clair` | 25,975.235 | 129.575 | **+44.46 %** | [+40.72, +48.13] | +45.33 +43.78 +45.13 +42.99 |

| 差 | 中央値 | 区間 | seen / 4 |
|---|---|---|---|
| `LA_M_J4 - M_v2_full` | **+18.48 点** | [+12.73, +23.88] | 4 |
| `LA_F_J4 - M_v2_full` | **+20.19 点** | [+15.84, +24.73] | 4 |
| `LA_M_clair - M_v2_full` | **+24.74 点** | [+20.13, +29.69] | 4 |

参考に、同じ dev の流れ 40 本全部では F +6.50 %、`M_v2_full` +19.67 %（区間 [+13.25, +25.71]、40/40 seen）。
4 本だけの F（+12.06 %）は 40 本の値（+6.50 %）から大きくずれており、**4 本の中央値は流れの選び方で数点動く。**
`M_v2_full` は 4 本でも 40 本でも約 +19 % で、こちらは安定している。

先読みの判断の中身（40 run の合計）:

| | 判断数 | 同点 | 3.695 / 6.0 / 10.043 s | run ごとの差（1 位と 2 位）の中央値の中央値 |
|---|---|---|---|---|
| `LA_M_J4` | 5,633 | 333（5.9 %） | 1,461 / 1,343 / 2,829 | 119.7 ms |
| `LA_F_J4` | 5,924 | 315（5.3 %） | 1,840 / 1,431 / 2,625 | 130.4 ms |
| `LA_M_clair` | 5,811 | 392（6.7 %） | 1,649 / 1,537 / 2,625 | 262.0 ms |

1 位と 2 位の差の典型は 120〜130 ms で、1 poll の重み（104 ms）と同じくらいしかない。4 pass の平均でこの差を
見分けているので、`LA_*_J4` の選びには揺らぎ由来の間違いが混じっている。その分、J4 の値は低めに出ている。

## 読み方と限り

- **これは上限ではなく目安である。** 理由は 2 つの向きがある。
  - 上に偏る理由: 先読みは、その seed の切断の時刻表とレコードの作られる時刻を知っている。d1 が読む状態の文には
    それが無い。`LA_M_clair` はさらに先の lag と jitter まで知っている。
  - 下に偏る理由: 1 手先読みは最適な列ではない（毎回 1 つの判断だけ動かし、後は続きの方針）。4 pass の平均は
    揺らぐ。腕は 3 つに限っている。
- **続きの方針を F から `M_v2_full` に替えても、先読みは良くならなかった**（+40.32 % 対 +37.83 %、4 本で）。
  読み方は 2 通りあり、どちらも確かめていない。1 つは、先読みの強さの大半が先の時刻表を見ている事から来る、
  という読み。もう 1 つは、毎回の判断で選び直すので、続きの方針の良し悪しがあまり効かない、という読み。
  この差そのものは、4 本・pass 4 の揺らぎの中にあるかもしれない（確かめていない）。
- 状態だけを読む決め方が届く所は、`M_v2_full`（+18.8 %）と先読み（+37.8 %）の間のどこかとしか言えない。
  その位置を測るには、時刻表を知らない先読み（例えば、子の中で切断の時刻表を seed 1〜70 の別の物に差し替える、
  あるいは時刻表の事前分布から引き直す）が要る。この directory にその run は無い。
- 先読みの対の差は dev の上の値で、81〜100 での +3.80 点の判定とは別物である。spec 4 節のとおり、
  `L_v2`・`M_v2_full` の 81〜100 の値は良く見える方へ偏っている可能性がある。

## `L_v2` はどう学んだか、なぜ `M_v2_full` を写すと d1 も `M_v2_full` 近くで止まるか

`L_v2`（gemma-4-E2B-it、LoRA r=32）の学習（`../26/REPORT.md` 3.4 節、`../26/README.md`、`../26/tune_l_v2.py`）:

- 損失 `compute_batch_loss`（`tune_l_v2.py:87-111`）は行の種類で 2 つに分かれる。
  - 反実仮想の行（`is_cf`）: 3 腕の平均点 `sc` から `adv = sc - sc.min()` を作り、期待コスト
    `sum softmax(z/0.5) * adv/100` と `KL(softmax(-adv/150) || softmax(z))`（重み 0.5）の和。
  - 教師の行: `M_v2_full` の 3 つの logits を softmax した物への KL だけ。
  - Round 2 は margin 項（`w_margin=0.25`）を足した。
- 行の中身:
  - Round 1（45,156 行）: evidence/22 の F 後続ラベル（一様な roll-in、seed 1〜70）22,564 行、`M_v2_full` r0 の
    roll-in で r0 を続きにした DAgger 1,120 行（3 倍の重み）、`M_v2_full` の教師の行 21,472 行（48 %）。
  - Round 2（15,676 行）: 教師の行が 10,353 行（66 %）。`L_r1` 自身の軌跡の DAgger 5,676 行は全部が
    `M_v2_full` を教師にした行で、反実仮想の点は付いていない。
- dev（seed 71〜80）で Round と epoch を選んだ（`REPORT.md` 4 節）。

なぜ写すと `M_v2_full` 近くで止まるか:

1. **教師の行の KL の最小は、教師と同じ確率を出す事である。** 完全に写せた生徒は `M_v2_full` と同じ腕を選び、
   同じ点になる。教師の行は教師より良くなる向きの勾配を持たない。
2. **教師を越える向きの勾配は反実仮想の行からしか来ないが、その行の大半は一様な roll-in の上にあり、
   `L_v2` 自身が行く状態の上の行は無い。** 生徒の軌跡の上の行（Round 2 の DAgger 5,676 行）は、点ではなく
   教師の答えで埋められている。生徒が教師と違う所へ行っても、そこで教えられるのは「教師ならどうしたか」である。
3. 実際、得の差 `M_v2_full - L_v2` は 81〜100 で +0.36 点（40 本中 seen 1・reversed 1）、平均点の対の差は +90.5 ms
   （区間が 0 を挟み、`L_v2` が低いのは 9/20 seed）で、2 つは見分けられない（`../26/README.md`）。

## 推定した天井と、d1 が `M_v2_full` を越えるのに効きそうな学習の信号

**推定した天井**: dev（seed 71〜80、流れ 0〜3）で、1 手先読みの得は +37.8 %（`LA_M_J4`、続きは `M_v2_full`、
pass 4）〜+44.5 %（`LA_M_clair`）。同じ行の `M_v2_full` より +18.5〜+24.7 点上。
**方法**: 評価の replay の中で判断ごとに run を fork し、3 腕 × pass を最後まで回して一番良い腕を取る。
**注意**: 先読みは seed の切断の時刻表とレコードの作られる時刻を知っており、d1 は知らないので、上からの目安で
あって到達できる値ではない。状態だけを読む決め方の天井は +18.8〜+37.8 % の間のどこかで、位置は未測定
（`M_v2_full` 比の余地は 0〜+18.5 点のどこか）。spec 4 節の +3.80 点の停止条件を約束できる根拠は、まだ無い。
流れが 4 本だけなので、中央値は数点動きうる（F は 4 本で +12.1 %、40 本で +6.5 %）。

**d1 が `M_v2_full` を越えるのに効きそうな学習の信号**（上の数に結び付けて、可能性の高い順）:

1. **d1 自身の軌跡の上で、全部の判断に付けた反実仮想の点（DAgger、続きは F、pass 4 以上）。** 根拠: その点で
   毎回腕を選ぶ先読みは、自分の軌跡の上で +40.3 %（`LA_F_J4`）を出し、続きを `M_v2_full` にした +37.8 % と
   差が無かった。続きは安い F で足りる見込みがある（`LA_F_J4` は 40 run を 267 秒、`LA_M_J4` は 1,451 秒）が、
   時刻表を知る先読みの 4 本の上の比べなので、dev で確かめる事。状態だけの決め方で効いた例は `M_v2_full` の
   r0 → r1（on-policy DAgger 1,120 行で dev -597 ms、`../26/REPORT.md` 4 節）。`L_v2` の学習には、
   生徒自身の軌跡の上の反実仮想の点が 1 行も無かった（Round 2 の DAgger は教師の答えで埋められている）。
   seed 1〜70 で回し直せば行はいくらでも作れる。
2. **教師（`M_v2_full`）の行を減らすか外し、反実仮想の点の期待コストの損失を主にする。** 根拠: 教師の行の
   KL の最小は教師そのもので、`L_v2` は 48〜66 % がその行で、`M_v2_full` と見分けられない所（`M_v2_full - L_v2` +0.36 点）で止まった。
   使うなら、初めの数 epoch の足場にとどめる。
3. **差の小さい判断の重みを下げ、差の大きい判断に学習を寄せる。** 根拠: 1 位と 2 位の差の典型は 120〜130 ms で
   1 poll の重みと同じくらいで、判断の 5〜7 % は完全な同点だった。点の差を損失の重みにする（期待コストの損失は
   既にそうなっている）か、pass を増やして差の小さい行の揺らぎを減らす。どちらも未測定で、効くかは dev で確かめる。

## 作り直し方

local（6 core）。sh の変数:

```bash
H=/tmp/claude-1001/-home-lab-shared-cefore-emu-sslab/921f4f97-f7f1-4914-8654-09ba7a9b25b4/scratchpad/hr
export SEMINDEX_REPO=/home/lab_shared/wt/semindex-d1lora PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/home/lab_shared/wt/semindex-d1lora/src
PY=/home/lab_shared/cefore-semindex/.venv/bin/python3
cd $H
$PY -B headroom_oracle.py --check --seeds 71-72 --streams 0-1 --workers 4 --out check.csv
$PY -B ref.py ref_dev.csv                                    # 5 決め方 × 400 run、約 20 秒
$PY -B headroom_oracle.py --suffix M --clair     --streams 0-3 --workers 5 --out la_m_clair.csv   # 388 秒
$PY -B headroom_oracle.py --suffix M --passes 4  --streams 0-3 --workers 5 --out la_m_j4.csv      # 1451 秒
$PY -B headroom_oracle.py --suffix F --passes 4  --streams 0-3 --workers 5 --out la_f_j4.csv      # 267 秒
$PY -B gain_dev.py ref_dev.csv la_m_clair.csv la_m_j4.csv la_f_j4.csv
```

`SEMINDEX_REPO` が無いと、`../26/eval_harness.py` が `/home/lab_shared/cefore-semindex` を repo の根に選び、
`../20/predict.py:88` の assert（`semindex` が同じ根の `src` から来ている事）で止まる。

台本と CSV は上の scratchpad にあり、消えうる。台本の本文は付録に写した。`ref.py` は、`../26/eval_harness.py` の
`evaluate_decider` を seed 71〜80・流れ 0〜39 で const3.695・const6.000・const10.043・F・`M_v2_full`
（`../26/m_r1_full_128.npz`）に呼び、`write_eval_csv` で 1 つの CSV に書くだけの 20 行である。

## 付録 A: headroom_oracle.py

```python
#!/usr/bin/env python3
"""Headroom estimate on the dev seeds (71-80 only): a one-step lookahead decider.

At every resolution-time decision before the agent's stop instant, the decider forks the
whole running simulation once per (arm, pass); each child forces that arm now, hands every
later decision of every pair to a SUFFIX policy (F or M_v2_full), runs to the end and
reports its score; the parent takes the arm with the best mean score and goes on.  This is
the evidence/22 counterfactual label computed ON the lookahead's own trajectory, with the
suffix policy as the continuation.

  --suffix F|M      the continuation policy after the forced arm
  --passes J        passes per arm; J >= 1 re-keys the lag/jitter streams per pass
                    (the decider does not see the eval run's own future noise)
  --clair           one pass, no re-key: the child's future noise IS the eval run's own
                    (clairvoyant, an optimistic reference)
  --streams a-b     stream range (seeds are always 71-80)
  --check           fork-mechanics check: parent is plain M_v2_full; at its 50th decision a
                    clairvoyant child forced to M's own arm with M as suffix must end with
                    exactly the plain M run's score.

Never runs a seed outside 71-80 (asserted here and by port.check_seeds in the engine).
"""
import argparse
import csv
import multiprocessing as mp
import os
import statistics
import sys
import time

EV = "/home/lab_shared/wt/semindex-d1lora/docs/wayfinder/semindex-stage2/evidence"
sys.path.insert(0, EV + "/26")
import eval_harness as EH  # noqa: E402
from m_v2_decider import make_mv2_factory  # noqa: E402

PORT, SCORE, LBL, R = EH.PORT, EH.SCORE, EH.LBL, EH.R
ARMS = EH.ARMS
WEIGHT = EH.WEIGHT
DEV = list(range(71, 81))
MFACT = make_mv2_factory(EV + "/26/m_r1_full_128.npz")
CHILD_FD = None          # set only inside a forked child


def score_of(events, t0):
    t = SCORE.terms(events, t0)
    return t, SCORE.delay(t) + WEIGHT * t[4]


class Lookahead:
    def __init__(self, suffix, passes, clair):
        self.suffix, self.passes, self.clair = suffix, passes, clair
        self.base = None
        self.last = {}
        self.engine = self.t0 = None
        self.k = 0
        self.reads = self.sends = self.ties = self.skipped = 0
        self.arms = {a: 0 for a in ARMS}
        self.margins = []

    def make_suffix(self, pair, arm):
        if self.suffix == "F":
            f = LBL.F(self.last)
            f.ival[pair] = arm
            return f
        m = MFACT()
        m.mem = dict(self.last)
        m.mem[pair] = arm
        return m

    def __call__(self, obs):
        global CHILD_FD
        if self.base is not None:
            return self.base(obs)
        w = obs["where"]
        pair = (w["node"], w["neighbor"])
        if w["kind"] != "state_poll_reschedule":
            self.sends += 1
            return self.last.get(pair, ARMS[1])
        self.reads += 1
        k = self.k
        self.k += 1
        if w["ts_ms"] - self.t0 >= R.STOP_AT_MS:
            # past the agent's stop: no poll it schedules is scored, every arm ties
            self.skipped += 1
            self.last[pair] = ARMS[0]
            return ARMS[0]
        passes = [None] if self.clair else list(range(self.passes))
        means = {}
        for arm in ARMS:
            sc = []
            for j in passes:
                r, wfd = os.pipe()
                pid = os.fork()
                if pid == 0:
                    os.close(r)
                    CHILD_FD = wfd
                    self.base = self.make_suffix(pair, arm)
                    if j is not None:
                        self.engine.rekey_streams(f"hr:k{k}j{j}")
                    return arm
                os.close(wfd)
                buf = b""
                while True:
                    chunk = os.read(r, 256)
                    if not chunk:
                        break
                    buf += chunk
                os.close(r)
                _p, st = os.waitpid(pid, 0)
                if st != 0 or not buf:
                    raise RuntimeError(f"child failed k={k} arm={arm} j={j} status={st}")
                sc.append(float(buf.decode()))
            means[arm] = statistics.fmean(sc)
        order = sorted(ARMS, key=lambda a: (means[a], ARMS.index(a)))
        margin = means[order[1]] - means[order[0]]
        if margin == 0.0:
            self.ties += 1
        self.margins.append(margin)
        best = order[0]
        self.arms[best] += 1
        self.last[pair] = best
        return best


class Probe:
    """--check: plain M_v2_full, with one clairvoyant fork at decision 50 continuing as M."""

    def __init__(self):
        self.m = MFACT()
        self.n = 0
        self.child_score = None
        self.forked = False

    def __call__(self, obs):
        global CHILD_FD
        if obs["where"]["kind"] == "state_poll_reschedule":
            if self.n == 50 and not self.forked:
                self.forked = True
                r, wfd = os.pipe()
                pid = os.fork()
                if pid == 0:
                    os.close(r)
                    CHILD_FD = wfd
                    return self.m(obs)
                os.close(wfd)
                buf = b""
                while True:
                    chunk = os.read(r, 256)
                    if not chunk:
                        break
                    buf += chunk
                os.waitpid(pid, 0)
                self.child_score = float(buf.decode())
            self.n += 1
        return self.m(obs)


def run_one(task):
    mode, seed, rep, suffix, passes, clair = task
    assert seed in DEV, seed
    started = time.time()
    run_base = LBL.run_dict(EH.MAIN_P, seed)
    dec = Probe() if mode == "check" else Lookahead(suffix, passes, clair)
    run = dict(run_base, decider=dec)
    base = R.rep_seed(EH.LAG_PREFIX, EH.MAIN_P, seed, rep)
    engine = PORT.Engine(run, "B", None, None, None, base, base)
    dec.engine = engine
    dec.t0 = run["t0"]
    try:
        events = engine.go()
        t, score = score_of(events, run["t0"])
    except BaseException:
        if CHILD_FD is not None:
            os._exit(3)
        raise
    if CHILD_FD is not None:
        os.write(CHILD_FD, repr(score).encode())
        os.close(CHILD_FD)
        os._exit(0)
    n4, c4, lat, censored, polls = t
    if mode == "check":
        return {"seed": seed, "stream": rep, "parent": score, "child": dec.child_score,
                "fired": engine.provisional_fired}
    return {"decider": f"LA_{suffix}_{'clair' if clair else 'J%d' % passes}", "seed": seed,
            "stream": rep, "n4": n4, "c4": c4, "lat_ms": lat, "censored_ms": censored,
            "polls": polls, "delay_ms": SCORE.delay(t), "score_ms": score,
            "score_dropped_ms": SCORE.delay_dropped(t) + WEIGHT * polls,
            "reads": dec.reads, "sends": dec.sends, "ties": dec.ties,
            "n_short": dec.arms[ARMS[0]], "n_mid": dec.arms[ARMS[1]],
            "n_long": dec.arms[ARMS[2]], "fired": engine.provisional_fired,
            "median_margin": statistics.median(dec.margins) if dec.margins else 0.0,
            "wall_s": time.time() - started}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suffix", choices=("F", "M"), default="M")
    ap.add_argument("--passes", type=int, default=4)
    ap.add_argument("--clair", action="store_true")
    ap.add_argument("--streams", default="0-3")
    ap.add_argument("--seeds", default="71-80")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.streams.split("-"))
    s0, s1 = (int(x) for x in a.seeds.split("-"))
    seeds = list(range(s0, s1 + 1))
    assert set(seeds) <= set(DEV), seeds
    EH.check_allowed_seeds(seeds, "headroom_oracle")
    mode = "check" if a.check else "la"
    tasks = [(mode, s, r, a.suffix, a.passes, a.clair) for s in seeds for r in range(lo, hi + 1)]
    t0 = time.time()
    with mp.Pool(a.workers) as pool:
        rows = []
        for row in pool.imap_unordered(run_one, tasks):
            rows.append(row)
            print(row, flush=True)
    rows.sort(key=lambda r: (r["seed"], r["stream"]))
    with open(a.out, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print("wall %.1f s, %d rows -> %s" % (time.time() - t0, len(rows), a.out), flush=True)


if __name__ == "__main__":
    main()
```

## 付録 B: gain_dev.py

```python
"""Ticket 12 gain form on dev seeds 71-80: per stream over 10 seeds, rng 20261128, 2000 boot.

usage: gain_dev.py ref_dev.csv [la.csv ...]   streams = those present in every la.csv
"""
import csv, math, sys
import numpy as np
SEEDS = list(range(71, 81))
COLS = ("n4", "c4", "lat_ms", "polls")
ROWS = {}
for path in sys.argv[1:]:
    for r in csv.DictReader(open(path)):
        assert 71 <= int(r["seed"]) <= 80
        ROWS.setdefault(r["decider"], {})[(int(r["seed"]), int(r["stream"]))] = r
ARMS = ("const3.695", "const6.000", "const10.043")
LA = [k for k in ROWS if k.startswith("LA_")]
streams = sorted({rep for k in LA for (_s, rep) in ROWS[k]}) if LA else list(range(40))
for k in LA:
    assert len(ROWS[k]) == len(SEEDS) * len(streams), (k, len(ROWS[k]))
def vals(m):
    n4, c4, lat, polls = m.sum(0)
    return lat / n4, polls / len(m), c4 / (n4 + c4)
def interp(pts, x):
    pts = sorted(pts)
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 <= x <= x1:
            w = (math.log(x) - math.log(x0)) / (math.log(x1) - math.log(x0))
            return math.exp(math.log(y0) + w * (math.log(y1) - math.log(y0)))
    return None
def word(lo, hi):
    return "seen" if lo > 0 else ("reversed" if hi < 0 else "not-seen")
def gain(mats, rule, idx=None):
    def v(n):
        return vals(mats[n] if idx is None else mats[n][idx])
    arms = [(v(a)[1], v(a)[0]) for a in ARMS]
    o = sorted(arms)
    if not all(y0 > y1 for (_, y0), (_, y1) in zip(o, o[1:])):
        return None
    d, p, _ = v(rule); f = interp(arms, p)
    return None if f is None else 1 - d / f
def mat(name, rep):
    return np.array([[float(ROWS[name][(s, rep)][c]) for c in COLS] for s in SEEDS])
print("streams used:", streams[0], "-", streams[-1], "(%d)" % len(streams))
print("== mean score_ms on these streams")
for k in ROWS:
    v = [float(ROWS[k][(s, r)]["score_ms"]) for s in SEEDS for r in streams]
    print("  %-14s %.3f  polls %.3f" % (k, np.mean(v), np.mean([float(ROWS[k][(s, r)]["polls"]) for s in SEEDS for r in streams])))
idx = np.random.default_rng(20261128).integers(0, len(SEEDS), size=(2000, len(SEEDS)))
quant = [(r, (r,)) for r in ["F", "M_v2_full"] + LA] + [("%s - M_v2_full" % k, (k, "M_v2_full")) for k in LA] \
        + [("%s - F" % k, (k, "F")) for k in LA]
print("== gain per stream, median over streams [median lo .. median hi]")
for q, parts in quant:
    pts, tally, dropped = [], {"seen": 0, "not-seen": 0, "reversed": 0, "no line": 0}, 0
    for rep in streams:
        mats = {k: mat(k, rep) for k in ARMS + parts}
        point = [gain(mats, p) for p in parts]
        boot = []
        for row in idx:
            g = [gain(mats, p, row) for p in parts]
            if any(x is None for x in g):
                dropped += 1; continue
            boot.append(g[0] if len(g) == 1 else g[0] - g[1])
        if any(x is None for x in point) or not boot:
            tally["no line"] += 1; continue
        lo, hi = np.percentile(boot, [2.5, 97.5]) * 100
        pv = point[0] if len(point) == 1 else point[0] - point[1]
        pts.append((100 * pv, lo, hi)); tally[word(lo, hi)] += 1
    a = np.array(pts)
    print("  %-26s median %+7.2f  [%+6.2f..%+6.2f]  %s  dropped %d  per-stream %s" % (
        q, np.median(a[:, 0]), np.median(a[:, 1]), np.median(a[:, 2]), tally, dropped,
        " ".join("%+.2f" % x for x in a[:, 0]) if len(a) <= 8 else ""))
```

## 付録 C: ref.py

```python
"""Dev reference rows (seeds 71-80, streams 0-39): three fixed arms, F, M_v2_full."""
import sys, time
EV = "/home/lab_shared/wt/semindex-d1lora/docs/wayfinder/semindex-stage2/evidence"
sys.path.insert(0, EV + "/26")
import eval_harness as EH
from m_v2_decider import make_mv2_factory
seeds, streams = list(range(71, 81)), list(range(40))
rows = []
for name, fac in (("const3.695", EH.make_const_3695), ("const6.000", EH.make_const_6000),
                  ("const10.043", EH.make_const_10043), ("F", EH.make_f),
                  ("M_v2_full", make_mv2_factory(EV + "/26/m_r1_full_128.npz"))):
    t0 = time.time()
    r = EH.evaluate_decider(name, fac, seeds, streams, n_workers=5)
    print("%-12s %.3f (%.0fs)" % (name, EH.summarize_rows(r)["mean_score_ms"], time.time() - t0), flush=True)
    rows += r
EH.write_eval_csv(sys.argv[1], rows)
```
