# evidence/27: 素の LiquidAI d1-2B を待ち時間の判断役として採点した（2026-12-02）

LiquidAI の決め方専用の模型 d1-2B（LFM3-VL-2B の上に作られた 1.92B の模型、revision
`a6bce774e6dde338dcc3036ceb5d91f78bf4c19e`）を、何も調整しないまま、状態確認の間隔を選ぶ役に据えて
replay で採点した。間隔の選択肢は今までと同じ 3 つ（3.695 秒・6.0 秒・10.043 秒）で、採点は seed 81〜100 の
20 seed × 40 本の流れ、合わせて 800 本である。比べ方も `../26/verify/gain.py` と同じ、チケット 12 の得の形
（固定の腕 3 本が作る両対数の線に対する得を流れごとに取り、40 本の中央値を読む。bootstrap 2000 回、
rng 20261128）を使った。

**この一手は実機を 1 本も回していないし、評価だけに使う seed 121〜160 も開いていない。** d1 には何も
当てはめていないので、seed 81〜100 の上で何かを選んだ事も無い。

この結果を残すのは、利用者の判断（2026-12-02）による。d1-2B は今後 LoRA の adapter で調整する可能性が
あり、そのとき比べる元になる「素の d1」の点がこれである。

## 問いと答え

**素の d1 は、固定の腕 3 本の線より悪い側に出た。** 得の中央値は -4.21%（区間 [-8.70, -0.17]）で、
40 本のうち 20 本で reversed、残り 20 本で not-seen、seen は 0 本である。800 本の平均点は 38,221.510 ms で、
固定 6.0 秒（37,035.920 ms）にも式の決まり F（36,150.829 ms）にも届かない。式の決まり F との差は
-11.21 点（40 本中 34 本で reversed）、調整し直した gemma（`L_v2`）との差は -23.16 点（40 本全部で
reversed）である。素の gemma（`gemma_untuned`）との差は -4.05 点で、区間 [-8.70, +0.74] が 0 を挟む
ので、2 つの素の模型のどちらが上かは、この採点では決まらない。

## 何をしたか

d1 には `model.system_one(state_text, question)` という入口があり、型の付いた問いに確率で答える。今回は
`choice` 型の問いを 1 つだけ作った。

- 問いの文（`instructions`）: "A node decides how long to wait before polling this peer for state again. Which wait should it choose?"
- 選択肢（`criteria`）: `short` = "3.695 s"、`mid` = "6.0 s"、`long` = "10.043 s"
- 状態の文: `../23/decider.py` の `D.L` が作る、今までの gemma と同じ文をそのまま渡した。

d1 が返す 3 つの確率を short・mid・long の順に `D.L` へ渡し、`D.L` が一番大きい腕を選ぶ（同点なら短い腕）。
台本 `eval_d1.py` は `../26/eval_l_v2.py` の写しで、模型の半分だけを入れ替えた。走らせ方・流れごとの遅れの
引き・engine・点の項・CSV の列は `L_v2` と同じなので、行どうしをそのまま比べられる。

GPU は `hpc-debian` の 1 枚（RTX PRO 5000 Blackwell）、bf16、worker 4 つで、800 本に 2438.4 秒かかった。
始めたのは、seed 121〜160 の掃引が 02:41:09 に終わり、`L_v2` の GPU サーバーを止め、カードの上に計算の
プロセスが 1 つも無い事を確かめた後である。掃引の GPU の時間を乱さないためである。

## 得の表（seed 81〜100、40 本の流れ、rng 20261128）

| 決め方 | 800 本の平均点（ms） | 得の中央値 | 区間（流れごとの 95% 区間の両端を、それぞれ 40 本で取った中央値） | seen / not-seen / reversed | 捨てた resample |
|---|---|---|---|---|---|
| 固定 3.695 秒 | 40,811.181 | -- | -- | -- | -- |
| 固定 6.0 秒 | 37,035.920 | -- | -- | -- | -- |
| 固定 10.043 秒 | 39,855.665 | -- | -- | -- | -- |
| 式の決まり F | 36,150.829 | +6.45% | [+0.89, +11.84] | 22 / 18 / 0 | 0 |
| 学んだ小さな neural net（`M_v2_full`） | 32,694.582 | +19.31% | [+14.33, +24.38] | 40 / 0 / 0 | 0 |
| 調整し直した gemma（`L_v2`） | 32,785.105 | +19.32% | [+14.73, +23.63] | 40 / 0 / 0 | 0 |
| 素の gemma（`gemma_untuned`） | 40,823.648 | -0.34% | [-2.20, +1.71] | 2 / 36 / 2 | 3,938 |
| **素の d1（`d1_2B`）** | **38,221.510** | **-4.21%** | **[-8.70, -0.17]** | **0 / 20 / 20** | **0** |

平均点の節には、ほかに `L_orig`（37,210.550 ms）、`M_orig`（35,858.943 ms）、`M_v2_stat`（33,498.250 ms）、
`M_v2_logs`（35,621.670 ms）も出ている（`gain_d1.txt`）。

### 差の表（流れごとに得の差を取ってから、40 本の中央値を読む）

| 差 | 中央値 | 区間 | seen / not-seen / reversed | 捨てた resample |
|---|---|---|---|---|
| 素の d1 − 式の決まり F | -11.21 | [-17.57, -4.34] | 0 / 6 / 34 | 0 |
| 素の d1 − `L_v2` | -23.16 | [-28.90, -18.12] | 0 / 0 / 40 | 0 |
| 素の d1 − `gemma_untuned` | -4.05 | [-8.70, +0.74] | 0 / 23 / 17 | 3,938 |

差の中央値は、上の表の中央値どうしを引いた値とは一致しない。40 本それぞれで差を取ってから中央値を取って
いるためである（`../26/README.md` と同じ計算）。

## d1 がどう選んだか

腕の数は `eval_d1.csv` の `n_short`・`n_mid`・`n_long` を 800 行で足して数えた。残りは `eval_d1.log` の 1 行から読む。

- 腕の数: 判断 160,565 回（`reads` の合計と同じ）のうち、短い腕 55,396 回（0.34501）、中の腕 105,096 回
  （0.65454）、**長い腕 73 回（0.000455）**。長い腕を選んだのは 800 本のうち 53 本で、10.043 秒はほとんど
  選ばなかった。`eval_d1.log` の `arms=[0.345, 0.655, 0.0]` は小数 3 桁に丸めた表示で（`eval_d1.py` 180 行）、
  長い腕の 0.000455 が 0.0 に見えている。
- 同点の割合 0.0148。同点のときは `D.L` が短い腕を取る。
- 1 本あたりの状態確認 184.706 回、遅れの平均 18,957.394 ms、打ち切り 0。

CPU の試し（seed 81 の最初の判断）では、3 つの確率は short 0.3446、mid 0.5288、long 0.1266 だった。
長い腕にも確率は付くが、一番大きくなったのは 160,565 回のうち 73 回だけだった。

## 確かめた事

| # | 確かめた事 | 方法 | 結果 |
|---|---|---|---|
| a | 走らせた d1 のコードに、通信・subprocess・pickle・書き込みが無い事 | 実行する前に `*.py` を読み、grep を掛けた | 当たりは torch の `.eval()` の 2 か所だけ（`RUN.txt` 3 節） |
| b | 読んだコードと hpc の snapshot が同じ物である事 | 両方の `*.py *.json *.jinja` を sha256 して比べた | 手元で読んだ 31 ファイルは全部一致。tokenizer.json は手元に取っておらず、この比べに入っていない |
| c | snapshot の 42 ファイルが記録した hash のままである事 | 2026-12-02 に hpc で `sha256sum -c` | 全部一致（`d1_snapshot.sha256`） |
| d | 同じ状態に同じ確率を返す事 | CPU の試しで同じ文を 2 度読ませた | `repeat equal: True` |
| e | worker の数で答えが変わらない事 | seed 81 の流れ 0・1 を worker 2 つと 1 つで回した | 2 つの CSV が byte で一致し、本番の同じ 2 行とも一致 |
| f | `gain_d1.txt` がこの checkout から作り直せる事 | このディレクトリで `gain_d1.py` を回し、`cmp` | 一致 |
| g | `gain_d1.py` が d1 の行を F と同じに数える事 | `../23/eval.csv` の F の行を `d1_2B` と名を変えて渡した | d1 の得 +6.45、d1 − F は +0.00 |

## 気を付ける事

- **`M_v2_full` と `L_v2` の点は、良く見える方へ偏っている可能性がある。** seed 81〜100 は、その 2 つを
  作る流れの中で何度も点を付けた seed であり、数を見る前に凍めた段取りも無かった（`../26/README.md`）。
  素の d1 と素の gemma は、この seed で何も選んでいない。だから d1 と `L_v2` の差 -23.16 点は、本当の差より
  大きく出ている可能性を消せない。
- **`gemma_untuned` の 2 つの区間は、残った resample だけで作っている。** 2,000 回 × 40 本のうち 3,938 回を
  捨てた。同じ resample で F・`M_v2_full`・`L_v2`・d1 は 1 回も捨てていないので、固定の腕の線が単調さを
  失った事は理由になっていない（その確かめは決め方によらず同じなので、崩れれば F も捨てる）。捨てた理由は、素の gemma の 1 本あたりの状態確認の数が、その resample の
  固定の腕 3 本が作る範囲の外に出て、線の上で比べられなかった事である（`gain()` の `interp` が None を返す）。
- **試した問いの文は 1 つだけである。** `instructions` の言い方、選択肢の書き方（秒の数字だけを見せている）、
  状態の文の渡し方は、どれも 1 通りしか試していない。別の言い方なら点が変わる可能性があり、-4.21% は
  「素の d1 がこの問い方で出した点」以上の事を言えない。
- **d1 は長い腕をほとんど選ばなかった**（160,565 回のうち 73 回、800 本のうち 53 本）。判断はほぼ短い腕と
  中の腕の 2 つで決まっていたので、長く待つべき状態を見分ける力は、この採点ではほとんど測れていない。
- **`L_v2` の 800 行は、作業者が全部を確かめた物ではない**（`../26/README.md`、作業者が GPU で回し直したのは
  4 行）。

## LoRA で調整するときに要る事

ここに書くのは、d1 の snapshot のコードと `../26` の台本を読んで分かった事である。実際に動かして確かめて
いない事には **(推測)** と付けた。パスは、d1 のファイルが snapshot の中の名前、`EV` が
`docs/wayfinder/semindex-stage2/evidence`、`W` が `docs/wayfinder/semindex-stage2` である。

### 答えの 3 つの確率がどう作られるか

- **呼び出しの順:** `model.system_one` → `engine.system_one`（modeling_d1.py:61-68）。`engine` は初めて呼んだ
  ときに `SystemOne(model=self.eval(), ..., calibration=Calibration.load(...))` を作る（modeling_d1.py:45-55）。
  その先は `SystemOneApi.system_one` → `system_one_batch` → `SystemOne.run`（api.py:192-214）で、`run` には
  `@torch.inference_mode()` が付いている（runner.py:315-323）。
- **プロンプトの形:** `<|startoftext|><|im_start|>user\n{状態の文}\n\n\nQUESTION:\n{instructions}\n\nOptions:\nA 3.695 s\nB 6.0 s\nC 10.043 s\n\nReply with the option code only.<|im_end|>\n<|im_start|>assistant\n<think></think>`
  （prompt.py:497-499, 550-554, 602-609, 621-638, 671-692、lfm3.py:26-28）。選択肢のコードは A・B・C で
  （prompt.py:163-173）、**名前の short・mid・long はプロンプトに 1 度も出ない。**
  状態の文と `QUESTION:` の間の改行は 3 つである。文字列の状態は既定の `json_only` で `{状態の文}\n\n` になり
  （prompt.py:497-499）、`prefix_text` がその後ろに `\n` を足してから `QUESTION:\n` を付ける（prompt.py:631）。
  `eval_d1.py` は `D.L` の文を文字列のまま渡し、api.py もそれを作り変えない。
- **学習のプロンプトは手で組み立てない。** 改行 1 つの違いでも、`system_one` が作らない文字列で学ぶ事になる。
  文字列は engine 自身の `runner._prefix`（中で `prefix_text`、runner.py:144、prompt.py:621）と `runner._suffixes`
  （中で `suffix_layout`、runner.py:149、prompt.py:671）で作り、token の並びは `attention.pack_set`
  （attention.py:100）で詰める。推論はこの 2 段を `runner._sequences`（runner.py:155-170）で続けて呼んでいる。
- **読む位置:** プロンプトの最後の token、つまり `<think></think>` の最後（runner.py:182、attention.py:115-125）。
- **attention:** config は `d1_attention: "set"`、`d1_set_size: 16`（config.json:118, 120）。問いが 1 つだけなら、
  full-attention の層ではプロンプト全体が両方向に読み合う（attention.py:248-265）。conv の層と sliding の層は
  causal のままである（attention.py:17）。batch は右詰めで pad する（runner.py:342-349）。
- **確率の計算:** 答えの slot の hidden state にだけ `lm_head` を掛け（slots.py:31-36, 58-61）、語彙全体で
  log_softmax を取る（runner.py:362-363）。選択肢ごとに「コードの token」と「空白付きのコードの token（1 token の
  ときだけ）」の組を作り（prompt.py:358-361）、組の中の最大値を取り、温度で割り、**3 つの選択肢の上だけで
  softmax する**（prompt.py:392-395）。**(推測)** log_softmax で引く定数は行ごとに同じなので、結果は「A・B・C の
  組ごとの生の logit の最大値 ÷ 温度」の softmax と同じになる。
- **温度:** calibration.json は `"default": 1.337398453966105`、`"temperatures": {}` で（calibration.json:2-3）、
  3 択の問いの bucket `choice:small` に固有の値が無いので、1.337 がそのまま使われる（calibration.py:26-27, 60-61）。

### 勾配が流れるかどうか

- **`system_one` の道は、そのままでは学習に使えない。** `run` が inference_mode の中で動き（runner.py:315）、
  確率は `.cpu().numpy()` を経て Python の float になる（prompt.py:387-396）ためである。
- `slots.slot_logits`（slots.py:39-61）と `_slot_logits` の log_softmax（runner.py:362-363）には no_grad も
  detach も無い。inference_mode の外でこれを直に呼べば、微分できる道になる **(推測: 動かしていない)**。
- **学習と推論で計算の道が変わる所が 3 つある。**
  - attention: GPU の bf16 では flash varlen を使い、この op には backward が登録されている（attention.py:161-192）。
    CPU では SDPA にマスクを掛ける（attention.py:231-235）。
  - short conv: Triton のカーネルは `not torch.is_grad_enabled()` のときだけ使われ（integrations_lfm3.py:103-111）、
    学習中は torch の depthwise の道に移る（lfm3.py:5-6, 53-68）。推論と学習で数値が少しずれる可能性がある **(推測)**。
    採点した 800 本は、`read_three` が `torch.no_grad` の中で CUDA の上で読んだので、この条件から Triton の
    カーネルの道を通ったはずである（triton 3.9.0、`venv_packages.txt`）。カーネルを実際に通った事は計測して
    いない。調整した d1 も no_grad と CUDA で採点すれば、素の d1 と同じ道で比べられる。
  - fuse_projections: 次の節に書く。
- `engine` を作るときに `self.eval()` を呼ぶ（modeling_d1.py:53、runner.py:280）ので、dropout は切れる。

### PEFT で狙える層

テキスト側は `model.language_model.layers.{0..23}` の 24 層で、`lm_head` は `embed_tokens` と重みを共有する
（modeling_lfm3_vl.py:827、config.json:76）。

| 層の種類 | 数 | 層の番号 | 狙える `nn.Linear`（どれも bias 無し） |
|---|---|---|---|
| `conv` | 13 | 0,1,3,5,7,9,11,13,15,17,19,21,23 | `conv.in_proj` 2048→6144、`conv.out_proj` 2048→2048 |
| `full_attention` | 6 | 2,6,10,14,18,22 | `self_attn.q_proj` 2048→2048、`k_proj` 2048→512、`v_proj` 2048→512、`o_proj` 2048→2048、`gate_proj` 2048→16 |
| `sliding_attention`（窓 256） | 5 | 4,8,12,16,20 | 同上 |
| 全層の MLP | 24 | 全部 | `feed_forward.w1` / `w3` 2048→7680、`feed_forward.w2` 7680→2048 |

- **attention の `gate_proj` は、MLP のゲートとは別物である。** head ごとの出力ゲートで、`sigmoid(gate_proj(x))` を
  attention の出力に掛ける（modeling_lfm3.py:225-231, 270-271）。出力が 16 次元しかないので、r=32 の LoRA は
  出力の次元を超える。
- conv 層の `conv` 自体は depthwise の `nn.Conv1d`（kernel 7）で、線形層ではない（modeling_lfm3.py:347-356）。
- **(推測)** 狙える `nn.Linear` は 11 層 × 5 + 13 層 × 2 + 24 層 × 3 で、合わせて 153 個になる。
- gradient checkpointing は使える（modeling_lfm3.py:445, 537）。
- **vision 側にも同じ名前の線形層がある**（`self_attn.{q,k,v,out}_proj`、`conv.{in,out}_proj`、`feed_forward.w1/w2/w3`、
  modeling_lfm3_vl.py:81-83, 211-214, 317, 326）。名前の末尾だけで target を決めると、vision 側にも LoRA が当たる。
  テキストだけの状態では vision tower は動かない（modeling_lfm3_vl.py:705-712, 734）。
- **fuse_projections の順番に気を付ける。** 最初に `system_one` を呼んだときに `fuse_projections()` が走り
  （runner.py:281-282）、attention の q/k/v/gate_proj と MLP の w1/w3 を、`requires_grad=False` の重みを参照する
  `Part` に置き換える（lfm3.py:124-141, 165-186）。置き換えるのは組の全部が素の `nn.Linear` のときだけである
  （lfm3.py:137）。**(推測)** だから、先に LoRA を差した組は fuse されず、engine を作った後で PEFT を差すと、
  この 6 種類の名前はもう狙えない。engine を作る前に PEFT を差す必要がある。`text_backbone` は PEFT の
  wrapper を剥がす作りになっている（attention.py:133-138）。

### d1 の配布物が学習について書いている事

- README で当たるのは 1 か所だけで、"For custom deployment and fine-tuning support, contact Liquid AI" である
  （README.md:594）。
- `lora`・`adapter`・`peft` の語は README にも `*.py` にも出ない。学習の API や台本は付いていない。docstring に
  「training packs the same way ..., so the served function is the trained one」（attention.py:18-19）、
  「For inference only: training keeps the separate linears」（lfm3.py:132-133）などがあるだけである。
- license は `lfm1.0`（LFM Open License v1.0、README.md:3-5, 109-110）。LICENSE の中身は読んでいない。

### `../26` の `L_v2` の調整から持ち込める物と変える物 **(どれも推測)**

`L_v2` の調整の中身は次のとおりである。学習データは `EV/26/prep_l_data.py`（`../22` の反実仮想ラベル、seed 1〜70、
DAgger の行、`M_v2_full` を教師にした行）と `EV/26/collect_l_dagger.py`、損失は `EV/26/tune_l_v2.py` の
`compute_batch_loss`（反実仮想の行は得の期待値と KL、教師の行は KL、任意で margin 項）、adapter は r=32・
alpha 64・dropout 0.05、target は q/k/v/o/gate/up/down_proj、vision と audio を除外、peft 0.22.0
（`EV/26/adapter_l_v2/adapter_config.json`）。Round 1 と Round 2 の中身は `REPORT.md` にしか書かれておらず、
作業者は確かめていない。Round 2 の学習ファイルを混ぜた台本は `../26` に残っていない。

| 部品 | 持ち込み | 理由 |
|---|---|---|
| データの作り方（状態の文、seed の門、反実仮想の `scores`、教師の `teacher_logits`）と `compute_batch_loss` の式 | そのまま使える | 損失は 3 つの値の配列を受けるだけで、模型によらない |
| 3 つの値の取り方 | 変える | gemma は ` short`・` mid`・` long` の次の 1 token の logits を読む。d1 は答えの slot で A・B・C の組の最大値を取り、1.337 で割ってから softmax する |
| 温度 1.337 | 決めが要る | 学習の forward で温度を掛けるかどうかで、`tune_l_v2.py` の `t_ec=0.5` と `tau_kl=150` の意味が変わる |
| プロンプト | 変える | `L_v2` は gemma の chat template と `Interval:` の prefill を使う。d1 は上の ChatML・QUESTION・Options・`<think></think>` の形 |
| attention のマスク | 変える | 推論は `set` のマスクと右詰めの pad。素の forward に 2D のマスクを渡すと SDPA の causal になり（attention.py:283）、推論と違う関数を学ぶ事になる |
| target の名前 | 変える | `up_proj`・`down_proj` は LFM3 に無い。MLP は w1/w2/w3、conv は in_proj/out_proj。`gate_proj` は出力 16 の attention のゲート |
| 除外の正規表現 | 見直す | `model.vision_tower.` には当たる。`audio_tower` は無い。`multi_modal_projector` は target の名前と重ならない |
| fuse_projections の順番 | 気を付ける | 上の節のとおり、engine を作る前に PEFT を差す |
| `D.L` と腕の選び | 変えずに使える | 渡すのが確率でも一番大きい腕は同じ。同点なら短い腕（`EV/23/decider.py:669-680, 713-778`） |

### seed の割り方

- **評価だけに使う seed 121〜160 は、学習にもラベル作りにも選びにも調整にも使わない**（`W/tickets/07-baseline-heldout.md`、
  `W/tickets/12-three-way-comparison.md`、`W/map.md`）。コードでは `check_allowed_seeds` が 121〜160 を例外で止め
  （`EV/26/eval_harness.py:69-76`）、`port.check_seeds` が 100 より上を断る（`EV/22/port.py:37, 93-100`）。
  `check_allowed_seeds` そのものは 100 まで通すので、学習側で 70 より上を落とすのは各台本の仕事になる
  （`tune_l_v2.py:50`、`prep_l_data.py:104, 134-135`）。
- **今までに 2 つの割り方がある。どちらに従うかは利用者に決めてもらう。**
  - チケット 13（`L_v2`）: 学習 1〜70、選び 71〜80、採点 81〜100（`W/tickets/13-retrain-v2.md:55-56`）。
  - チケット 10: 調整 1〜80、選び 81〜100（`W/tickets/10-llm-system-one.md:99, 132`、`EV/23/decider.py` の
    `MAX_TUNE_SEED = 80`）。その中で 71〜80 は何周めの重みを残すかを決めるのに使った（同 163-166）。
- seed 81〜100 は、すでに 9 つ以上の決め方を採点した seed である。調整した d1 をここで採点するなら、数を見る前に
  段取りを凍めておかないと、`L_v2` と同じ偏りが乗る。

### 調整した d1 が越えるべき数（seed 81〜100、チケット 12 の得の形）

| 相手 | 得の中央値 |
|---|---|
| 調整し直した gemma（`L_v2`） | +19.32% |
| 学んだ小さな neural net（`M_v2_full`） | +19.31% |
| 式の決まり F | +6.45% |
| 素の d1（この evidence） | -4.21% |

`L_v2` と `M_v2_full` の 2 つの数は、上の「気を付ける事」のとおり良く見える方へ偏っている可能性がある。

### まだ決まっていない事・確かめていない事

- A・B・C と空白付きの " A"・" B"・" C" が d1 の tokenizer でどの token id になり、1 token に収まるかは確かめて
  いない。手元の読み取り用のコピーに tokenizer.json が無いためである。
- LFM Open License v1.0 が、fine-tuning した派生物をどう扱うかは読んでいない。
- 学習の forward で温度 1.337 を掛けてから損失を取るか、生の logit で取るかは決まっていない。
- LoRA を差した d1 を `system_one` で評価したとき、fuse されない LoRA 層を通る道が正しく動くかは試していない。
  flash varlen の backward が bf16 の GPU で動くかも試していない。
- seed の割り方（チケット 10 の形かチケット 13 の形か）は利用者が決める。
- `L_v2` の Round 2 で使った `l_train_r2.jsonl.gz` を混ぜた台本とコマンドが `../26` に無い。
- 出力が 16 次元の `gate_proj` に r=32 の LoRA を当てるかどうかは決まっていない。

## 作り直し方

このディレクトリで、

```
/home/lab_shared/cefore-semindex/.venv/bin/python3 -B gain_d1.py eval_d1.csv > /tmp/x.txt
cmp /tmp/x.txt gain_d1.txt
```

`gain_d1.py` は自分の置き場所から `../23`・`../24`・`../26` を読む。GPU の 800 本を回し直すときは、`hpc-debian` の
`/tmp/ev27-d1` に `RUN.txt` 1 節の並びを作り、`bash d1_run.sh` を走らせる。カードに計算のプロセスが 1 つでも
あると、`d1_run.sh` は始めずに止まる。F の行で数え方を確かめる手順は `RUN.txt` 8 節にある。

`/tmp/ev25-l` は再起動で消える可能性がある。消えていたら、`RUN.txt` 1 節の「Rebuilding ROOT without /tmp/ev25-l」のとおり、commit
`c31aa492` の checkout と `~/Development/semindex-learn` の store・`.venv` で ROOT を組み直す。そのときは
`d1_run.sh` の `PYTHONPATH` にある `/tmp/ev25-l/repo/src` を、その checkout の `src` に書き換える
（`d1_run.sh` はここでは走らせた物と byte で同じに残してあるので、書き換えていない）。

## ファイル

| ファイル | 中身 |
|---|---|
| `README.md` | この文書 |
| `RUN.txt` | 置き場所・取り込み・コードの読み・試し・走らせ方・確かめのコマンドと出力、sha256 |
| `eval_d1.py` | 素の d1 を判断役にして replay を回し、800 行の CSV を書く台本（`../26/eval_l_v2.py` の写し） |
| `d1_run.sh` | GPU の上で、2 本の試し 2 回と 800 本の本番を続けて回す台本 |
| `smoke_d1.py` | CPU で d1 を読み込み、seed 81 の判断に答えさせる試し |
| `gain_d1.py` | 得の表と差の表を作る台本（`../26/verify/gain.py` の 1〜80 行に 2 つの決め方を足した物） |
| `gain_d1.txt` | `gain_d1.py` の出力 |
| `eval_d1.csv` | 本番の 800 行 |
| `eval_d1.log` | 本番のログ |
| `pilot_a.csv`・`pilot_a.log` | seed 81 の流れ 0・1、worker 2 つ |
| `pilot_b.csv`・`pilot_b.log` | 同じ 2 本、worker 1 つ |
| `d1_snapshot.sha256` | d1 の snapshot の 42 ファイルの sha256 |
| `venv_packages.txt` | hpc の venv に入っている package と版（2026-12-02、本番の後に読んだ）と pylib の 2 つ |
