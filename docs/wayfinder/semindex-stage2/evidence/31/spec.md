# evidence/31 の段取り：2 秒未満の固定周期と、ネットワーク全体の通信量

run の前に書く。この file の数（期限・帯域・seed・設定の並び・集計の決まり）は、run の後に動かさない。

## 問い

`evidence/30` では、固定周期の差分同期は 2.0 秒がいちばん短く、周期を縮めるほど `ok`（期限内に本体まで取れた割合）が上がり、同期バイト／h0 はゆるやかにしか増えなかった。
ではさらに短い 0.5・1.0・1.5 秒でも `ok` は上がり続けるのか、それとも頭打ちになったり、100 kbps のもとで同期が帯域を食って本体の取得を邪魔したりするのかを確かめる。

あわせて、通信量の見方を広げる。
`evidence/29`・`30` の「同期バイト／h0」はアプリケーション層で数えた名前と payload の長さの合計で、Cefore の TLV や Ethernet・IP・UDP の header も、経路上の中継ごとに同じ packet が何度も線を通ることも数えていない。
周期を縮めると小さな packet（ポーリングの Interest と返事）が増えるので、header と中継の分を含めた実際の線上のバイトでは、アプリケーション層のバイトより差が大きく出るおそれがある。
そこで今回は、すべての switch port の送受信カウンタを run 中に記録し、ネットワーク全体の線上バイト（以下「線上バイト」）でも周期を比べる。

## 測る設定（5 設定）

コードは `evidence/29`・`30` と同じ（`src/` は `5f2f558637f304b5a588de58a2427a18779971ba` と一致）。方式のコードは変えず、`--interval-choices` で周期を渡す。

- **固定周期の差分同期（ゆらぎ 0.1）**
  - 新しい周期：`b0p5`（0.5 秒）、`b1p0`（1.0 秒）、`b1p5`（1.5 秒）
  - 基準として取り直す周期：`b2p0`（2.0 秒、`evidence/30` の `s30b2p0_*` と同じ設定）、`b3p695`（3.695 秒、`evidence/29` の `s29b3p695_*` と同じ設定）
- stage 名は `s31<arm>_<bw>`：`s31b0p5`、`s31b1p0`、`s31b1p5`、`s31b2p0`、`s31b3p695` の各 `_nobw` / `_bw0p1`（10 stage）。
- `evidence/29`・`30` の run と結果は一切書き換えない。

### 基準の 2 設定を取り直す理由（Cefore の版）

mininet-debian の Cefore は 2026-12-17 に 0.12.0 から 0.12.1 に上がった。`evidence/29`・`30` は 0.12.0 で回している。
今回の run はすべて 0.12.1 で回るので、新しい周期の結果を `evidence/30` の 2.0 秒とそのまま並べると、周期の差と版の差が混ざる。
2.0 秒と 3.695 秒を同じ seed で取り直し、`evidence/30`・`29` の同じ設定と比べれば、版の差（と下の観測 loop の有無）がどれだけあるかを、周期の比較とは別に見られる。
周期どうしの比較は、今回の 5 設定の中だけで行う。

## 条件

- 直線 5 ノード（h0〜h4、間に switch s0〜s3）、p 0.2、切断は 8〜12 秒の一様な切断と指数分布の接続（`--disconnect-duration-s 8 12`）、k 4、負荷 `wv`、`--store-synchronous NORMAL`。
- 帯域は 2 条件：制限なし（`nobw`）と 100 kbps（`bw0p1`、`--bw-mbps 0.1`）。
- 本体 512 B（`--body-bytes 512`）、h4 のクエリは `--query-filter '{"zone":"zone1"}'`。
- seed は 161〜180 の 20 個（`evidence/29`・`30` と同じ切断列・負荷列）。
- 周期以外の flag は `main30.sh` の固定周期の差分同期と同じ（2.0 秒の command は stage 名と置き場所を除いて `main30.sh` と一致することを確かめてある）。
- 本数は 5 設定 × 2 帯域 × 20 seed = **200 本**、1 本ずつ順に回す（1 本約 155 秒、計約 9 時間）。回し手は `main31.sh`、置き場所は `/home/lab_shared/ev31-runs`。
- ReCefore（`/home/lab_shared/cefore-emu-sslab`）は `evidence/29`・`30` と同じ `a54da93` のまま。

## 線上バイトの記録

- `main31.sh` は evalrun を呼ぶ直前に `wire_watch.sh` を裏で起動し、evalrun が終わった直後に止める。
- `wire_watch.sh` は 0.5 秒ごとに、その時点で存在する switch port（`s0-eth1` 〜 `s3-eth2` の 8 個）について次を 1 行ずつ書く。時刻は各 port を読む直前の CLOCK_REALTIME（agent の `ts_ms` と同じ時計）。
  - `/sys/class/net/<port>/statistics/` の `tx_bytes`・`rx_bytes`・`tx_packets`・`rx_packets`・`tx_dropped` と `ifindex`
  - `tc -s class show dev <port>` の class ごとの送信バイト・packet・drop（帯域制限の HTB class。`nobw` では class が無いので行も無い）
- 書き先は `/home/lab_shared/ev31-runs/_wire/<stage>_seed<seed>.tsv`。evalrun の run dir の中には書かない。
- 読むのはカウンタだけで、設定は何も変えない。ただし観測 loop の CPU 負荷（0.5 秒ごとに `tc` を 8 回起動する程度）は `evidence/29`・`30` には無かったもので、基準 2 設定の比較にはこの差も混ざる。

## 量と集計

- 対象・分類（`ok` / `stale_index` / `body_unreached`）・期限（D = 20 秒・30 秒）・区間（seed 単位 bootstrap 2000 回、`default_rng(20261208)`）は `evidence/29` の `query_ana.py` と同じ定義を使う。
- アプリケーション層の通信量は `evidence/29`・`30` と同じ「同期バイト／h0 レコード」（`ctrl_sent`）と、本体取得と h2 の probe を加えた `total_all` を、`traffic31.py`（`evidence/30` のバイトを run 単位で再現できることを確かめた分析）で数える。
- 線上バイトは `wire31.py` で数える。
  - 窓は `query_ana` と同じ t0 から [t0 + 10 秒, t0 + 130 秒]。窓の両端の値は、端をはさむ 2 つの標本の線形補間で求める。
  - port が作り直された（`ifindex` が変わった）か、カウンタが減った場合は、そこで系列をつなぎ直し、印を付ける。
  - 線上バイト = 8 個の switch port の `tx_bytes` の窓内増分の合計。host から host への 1 回の中継で、frame はちょうど 1 つの switch port から出ていくので、中継ごとの重複も含めた全体の量になる。数えるのは veth が数える長さ（Ethernet header 以上、FCS は含まない）で、同期・本体取得・probe・ARP や IPv6 の近隣探索まで全部入る。
  - あわせて `rx` の合計、packet 数、drop、HTB class の drop、リンクごと・向きごとの内訳を出す。
  - h0 レコード 1 件あたりへの正規化は `query_ana` と同じ「stage 内の合計どうしの比」。分母と分子は、有効で、アプリケーション層の窓の証拠があり、8 個の port の標本が窓の両端を覆っている run だけでそろえる。
  - 線上バイト／h0 には `ok` と同じ seed 単位 bootstrap の区間を付ける。
- 名前の長さ：同期の名前にはどれも group 名（`<stage>_p020_seed<seed>`）が入り、今回の stage 名では 25 文字（`s31b0p5_nobw`）から 28 文字（`s31b3p695_bw0p1`）まで違う。この差は frame ごと・中継ごとに乗るので、上限の目安（25 文字との差 × 線上 packet 数 ÷ h0 レコード数）を一緒に出す。
- 集計置き場は `/home/lab_shared/ev31-ana`。

## 有効な run と取り直し

- `evalvalid` の印が 0 の run だけを数える。
- 線上バイトは、8 個の port の標本が窓の両端を覆っている run だけを数え、覆っていない run は数と理由を書く。標本の間隔が 2 秒を超えた run・窓内でカウンタがつなぎ直された run は数えたうえで印を付ける。
- 無効な run が発生した場合は削除せず `/home/lab_shared/ev31-runs/_broken-<date>/` 等へ退避し、その `(stage, seed)` のみ取り直す（線上バイトの file も一緒に退避する）。

## やらないこと（選択の注意）

- この計測は 2 秒未満の周期での `ok` と通信量（アプリケーション層と線上）の記述を目的とする。同じ seed（161〜180）の結果から「いちばん良い周期」を選んで結論にすると in-sample になるため、最良点の選定は行わない。周期を選ぶ場合は別の seed（181〜200）での確かめ直しが別途必要である。
- 基準 2 設定で `evidence/29`・`30` との差が出ても、それが Cefore の版によるのか観測 loop によるのかは、この計測だけでは分けられない。差の有無と大きさを書くにとどめる。
- 線上バイトは Mininet の veth の上の量で、実際の無線や有線の物理層の量（preamble、再送、衝突など）は含まない。
