---
jupyter:
  jupytext:
    text_representation:
      extension: .md
      format_name: markdown
  kernelspec:
    display_name: Python 3
    language: python
    name: python3
---

# 教材7「量子力学」第1部 第13回　状態をベクトルで表す（重ね合わせと測定）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/7_quantum/part1/13_state_vectors.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

**この回でできるようになること**

- 状態を複素数のベクトル $|\psi\rangle$、測れる量をエルミート行列で表し、出る値（固有値）と、その確率 $|\langle v_n|\psi\rangle|^2$（ボルンの規則）、測った後の状態を NumPy と乱数で計算する
- 全体の位相は測れないが相対的な位相は干渉として測れること、「どちらを通ったか」の記録が残ると干渉が弱まること（第1回・第3回で結果だけ使った式）を、ベクトルの計算で導く
- 光子の偏光を例に、測る量を変えると確率が変わること（3枚の偏光板）、同時に測れる量（交換する行列）と測れない量の違いを、計算と乱数のまねで確かめる

**先に済ませておく回**：第11回「測れる量と演算子、期待値」（期待値、固有状態、$|c_n|^2$ の確率）と第12回「数学：行列と固有値を急ぎ足で」（複素数のベクトルの内積、エルミート行列、固有ベクトルによる展開）。第3回「粒子なのに干渉する（二重スリット）」の確率振幅の考え方も使います

```python
# 先頭のセル：グラフで日本語を使うための準備
!pip install -q matplotlib-fontja
```

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib_fontja  # 日本語をグラフに出すため
from scipy import constants as const
from scipy.integrate import trapezoid   # 数値積分（台形の和）

# 物理定数は scipy.constants の値（CODATA という国際的にまとめられた値）を使う
h = const.h          # プランク定数 [J·s]
c = const.c          # 真空中の光の速さ [m/s]
np.set_printoptions(precision=4, suppress=True)   # ベクトルや行列を見やすく表示する
```

## この回の問い：重ね合わせと測定を、ベクトルと行列で言い直す

ここまでの回で、量子力学の状態について次のことを見てきました。

- 第6回「箱に閉じこめた粒子」：どんな状態も定常状態の重ね合わせ $\psi = \sum_n c_n\varphi_n$ で書け、係数は $c_n = \int\varphi_n\psi\,dx$ で求まる
- 第11回「測れる量と演算子、期待値」：測れる量はエルミートな演算子で、測ると固有値 $a_n$ のどれかが確率 $|c_n|^2$ で出る（結果だけ使った）
- 第12回「数学：行列と固有値を急ぎ足で」：関数は点の並び（ベクトル）、演算子は行列と見られ、エルミート行列の固有ベクトルは正規直交で、どんなベクトルも展開できる

この回では、これらを1つにまとめて、**状態はベクトル、測れる量はエルミート行列** という言葉で量子力学の決まりを言い直します。そうすると、第1回と第3回で結果だけ使った「どちらを通ったかの記録があると、しまが薄くなる」式も導けますし、光の偏光のような、波動関数 $\psi(x)$ では書きにくい性質も同じ道具で扱えます。測ると何が起きるのかについても、言える所と、今も議論が続いている所を分けて見ます。

## 状態はベクトル：ケット $|\psi\rangle$ の書き方

量子力学では、状態を表すベクトルを $|\psi\rangle$ と書き、**ケット** と呼びます。ディラックが考えた書き方で、中身は第12回の複素数のベクトル（縦に並べた数の並び）と同じです。たとえば2つの状態だけを考える系なら

$$
|\psi\rangle = \begin{pmatrix} c_1 \\ c_2 \end{pmatrix} = c_1|1\rangle + c_2|2\rangle, \qquad |1\rangle = \begin{pmatrix} 1 \\ 0 \end{pmatrix},\ |2\rangle = \begin{pmatrix} 0 \\ 1 \end{pmatrix}
$$

です。ケットの複素共役をとって横に寝かせたもの（共役転置）を $\langle\psi|$ と書き、**ブラ** と呼びます。ブラとケットを並べた $\langle\varphi|\psi\rangle$ が、第12回の内積 $(\boldsymbol\varphi, \boldsymbol\psi) = \sum_j\varphi_j^*\psi_j$ です（括弧 bracket を2つに分けたので、ブラとケットです）。書き方が変わるだけで、計算は第12回と同じで、NumPy では `np.vdot(phi, psi)` です。

| 書き方 | 意味 | NumPy |
|---|---|---|
| $\lvert\psi\rangle$ | 状態のベクトル（縦） | `psi` |
| $\langle\varphi\vert\psi\rangle$ | 内積 $\sum_j\varphi_j^*\psi_j$（複素数） | `np.vdot(phi, psi)` |
| $\langle\psi\vert A\vert\psi\rangle$ | 行列 $A$ の期待値 | `np.vdot(psi, A @ psi)` |
| $\lvert v\rangle\langle v\vert$ | 「$\lvert v\rangle$ の向きの成分だけを取り出す」行列 | `np.outer(v, v.conj())` |

状態のベクトルは長さを 1 にそろえます（$\langle\psi|\psi\rangle = 1$、第5回の規格化と同じ）。

波動関数も、このベクトルの1つの見方です。第12回で見たように、$\psi(x)$ を点の並び $(\psi_1, \dots, \psi_N)$ と見れば、それが $|\psi\rangle$ の「位置で見た成分」です。内積の和は積分になり、第6回・第10回で使った係数の式は

$$
c_n = \langle\varphi_n|\psi\rangle = \int\varphi_n^*(x)\,\psi(x)\,dx
$$

と書けます（第6回・第10回では $\varphi_n$ が実数だったので $*$ がありませんでした）。第6回の箱（幅 $L$）の山の形 $\psi(x) = \sqrt{30/L^5}\,x(L - x)$ で、これを数値で確かめておきます。

```python
L = 1.0                                       # 箱の幅 [nm]
x = np.linspace(0, L, 2001)                   # 位置 [nm]
psi_hill = np.sqrt(30 / L**5) * x * (L - x)   # 第6回の山の形 [nm^(-1/2)]
for n in range(1, 6):
    phi_n = np.sqrt(2 / L) * np.sin(n * np.pi * x / L)   # 箱の定常状態
    c_n = trapezoid(phi_n * psi_hill, x)                  # <φ_n|ψ> = ∫ φ_n ψ dx
    print(f"n = {n}：c_n = <φ_n|ψ> = {c_n:+.5f}、 |c_n|² = {c_n**2:.5f}")
```

$|c_1|^2 \approx 0.9986$ です。第6回で予告したとおり、この状態のエネルギーを測ると、99.86 % の確率で $E_1$ が出ます。その「測ると $E_n$ が確率 $|c_n|^2$ で出る」という決まりを、次にベクトルの言葉で書きます。

### やってみよう

`psi_hill` を、山の頂上を左にずらした形 `x**2 * (L - x)`（規格化は `/ np.sqrt(trapezoid(... **2, x))`）に変えて、$|c_n|^2$ を求めましょう。偶数の $n$ にも確率が出てくるでしょうか。

## 測れる量はエルミート行列、出る値は固有値（ボルンの規則）

量子力学の決まりを、ベクトルと行列で書くと次のようになります。

- **状態**：長さ 1 の複素数のベクトル $|\psi\rangle$
- **測れる量**：エルミート行列 $A$（第12回：固有値は実数、固有ベクトル $|v_n\rangle$ は正規直交）
- **出る値**：$A$ の固有値 $a_n$ のどれか（測った値はいつも実数）
- **確率**：$a_n$ が出る確率は

$$
P(a_n) = |\langle v_n|\psi\rangle|^2
$$

これを **ボルンの規則** といいます（1926 年にボルンが、波動関数の2乗を確率と読むことを提案したのが始まりです。第5回の $|\psi(x)|^2$ は、位置を測る場合のこの規則でした）。$|\psi\rangle = \sum_n c_n|v_n\rangle$ と展開すると $\langle v_n|\psi\rangle = c_n$ なので、第11回の「確率 $|c_n|^2$」と同じことです。確率を全部足すと、第12回で見た $\sum_n|c_n|^2 = \langle\psi|\psi\rangle = 1$ になり、ちゃんと確率になっています。期待値は

$$
\langle A\rangle = \sum_n a_n|c_n|^2 = \langle\psi|A|\psi\rangle
$$

で、第11回の $\int\psi^*\hat A\psi\,dx$ をベクトルで書いたものです。

同じ固有値の固有ベクトルが2本以上あるとき（縮退）は、その固有値が出る確率は、それらの $|\langle v_n|\psi\rangle|^2$ を足したものです。

### 3つの井戸の電子のエネルギーを測る

第12回の例題4の「一列に並んだ3つの井戸」を使います。各井戸のいちばん下の状態を $|1\rangle, |2\rangle, |3\rangle$（左・真ん中・右）とし、隣どうしが強さ $t$ でつながっているとき、ハミルトニアン（エネルギーを表す行列）は

$$
H = \begin{pmatrix} E_0 & -t & 0 \\ -t & E_0 & -t \\ 0 & -t & E_0 \end{pmatrix}
$$

でした。固有値は $E_0 - \sqrt2\,t$、$E_0$、$E_0 + \sqrt2\,t$ です。電子を左の井戸 $|1\rangle$ に置いたとき、エネルギーを測ると何がどの確率で出るかを計算します。

```python
E0, t = 0.0, 0.01                             # 井戸のエネルギー [eV]、つながりの強さ [eV]
H3 = np.array([[E0, -t, 0],
               [-t, E0, -t],
               [0, -t, E0]])
psi_left = np.array([1.0, 0.0, 0.0])          # 左の井戸にいる状態 |1>

def born_probs(psi, A):
    """A を測ったときに出る値（固有値）と、それぞれの確率 |<v_n|ψ>|²"""
    vals, vecs = np.linalg.eigh(A)            # 固有ベクトルは列に並ぶ
    amps = vecs.conj().T @ psi                # <v_n|ψ> をまとめて計算
    return vals, np.abs(amps)**2

vals, probs = born_probs(psi_left, H3)
for a, p in zip(vals, probs):
    print(f"E - E0 = {np.round((a - E0) * 1e3, 6) + 0.0:+7.3f} meV が出る確率 {p:.4f}")   # + 0.0 は -0.000 と出ないようにするため
print(f"確率の合計 = {probs.sum():.4f}")
print(f"期待値：Σ a_n P_n = {np.sum(vals * probs) * 1e3:+.4f} meV、 <ψ|H|ψ> = {np.vdot(psi_left, H3 @ psi_left).real * 1e3:+.4f} meV")
```

$E_0 \mp \sqrt2\,t$（$\mp 14.1$ meV）が 1/4 ずつ、$E_0$ が 1/2 の確率で出ます。固有ベクトルは $(1, \sqrt2, 1)/2$、$(1, 0, -1)/\sqrt2$、$(1, -\sqrt2, 1)/2$ で、$|1\rangle = (1, 0, 0)$ との内積は $1/2$、$1/\sqrt2$、$1/2$ なので、2乗するとこの確率になります。期待値は 2つの計算で同じ 0 meV（$=E_0$）です。「左の井戸にいる」という状態は、エネルギーについては決まった値をもたない重ね合わせなのです。

### やってみよう

`psi_left` を真ん中の井戸 `np.array([0.0, 1.0, 0.0])` に変えると、確率はどうなるでしょうか。$E_0$ がまったく出なくなるわけを、固有ベクトル $(1, 0, -1)/\sqrt2$ の真ん中の成分から説明しましょう。

## 乱数で測定を何回もまねる

ボルンの規則は確率しか言いません。同じ状態に用意した電子を 1 個ずつ測ると、毎回どれか1つの値が出て、たくさん集めると割合が確率に近づきます（第5回・第11回と同じ考え方です）。これを乱数でまねる関数を作ります。値を出すだけでなく、**測った後の状態** も返すようにしておきます（その決まりは次の節で説明します）。

```python
def measure(psi, A, rng):
    """状態 psi で A を1回測る。出た値と、測った後の状態（射影して長さ 1 に直したもの）を返す"""
    vals, vecs = np.linalg.eigh(A)
    outcomes = np.unique(np.round(vals, 9))    # 出うる値（縮退した固有値は1つにまとめる）
    probs, after = [], []
    for a in outcomes:
        V = vecs[:, np.isclose(vals, a, atol=1e-9)]   # 固有値 a の固有ベクトル（縮退なら何本か）
        phi = V @ (V.conj().T @ psi)                  # a の固有ベクトルの向きの成分だけ取り出す（射影）
        probs.append(np.vdot(phi, phi).real)          # その長さの2乗が確率
        after.append(phi)
    probs = np.array(probs)
    k = rng.choice(len(outcomes), p=probs / probs.sum())
    return outcomes[k], after[k] / np.sqrt(probs[k])

rng = np.random.default_rng(0)                 # 乱数を固定して、毎回同じ結果にする
n_trial = 10000
results = np.array([measure(psi_left, H3, rng)[0] for _ in range(n_trial)])
for a, p in zip(vals, probs):
    frac = np.mean(np.isclose(results, a))
    print(f"E - E0 = {np.round((a - E0) * 1e3, 6) + 0.0:+7.3f} meV：出た割合 {frac:.4f}（ボルンの規則 {p:.4f}）")
```

1万回のまねで、出た割合はボルンの規則の確率と小数第2位くらいまで合います。ずれは回数が少ないことによるもので、回数 $n$ を増やすと、およそ $1/\sqrt n$ に比例して小さくなります（第5回のばらつきの考え方）。

### やってみよう

`n_trial` を 100 や 100000 に変えて、割合のずれがどう変わるか見ましょう。`default_rng(0)` の 0 を別の数にすると、出る並びは変わりますが、割合はやはり確率に近づきます。

## 測った後の状態（射影）と、「測ると状態が変わる」の言い方

量子力学では、測った後の状態について、次の決まりを使います。

- $a_n$ が出たら、その後の状態は $|v_n\rangle$（縮退があれば、$|\psi\rangle$ から固有値 $a_n$ の向きの成分だけを取り出して、長さを 1 に直したもの）

上の `measure` の `phi = V @ (V.conj().T @ psi)` がこれで、「固有ベクトルの向きに影を落とす」ので **射影** といいます（縮退が無ければ、$|v_n\rangle\langle v_n|$ を掛けることです）。この決まりから、**すぐにもう一度同じ量を測ると、必ず同じ値が出る** ことが分かります（$|v_n\rangle$ は固有状態なので）。

3つの井戸で確かめます。左の井戸に置いた電子のエネルギーを測り、続けてもう一度エネルギーを測り、最後に「どの井戸にいるか」を測ります。どの井戸かを表す行列は、対角に井戸の番号 1, 2, 3 を並べた $X = \mathrm{diag}(1, 2, 3)$ とします（固有ベクトルが $|1\rangle, |2\rangle, |3\rangle$、出る値が井戸の番号）。

```python
X3 = np.diag([1.0, 2.0, 3.0])                  # どの井戸にいるか（出る値は井戸の番号）
rng = np.random.default_rng(1)
records = []
for _ in range(3000):
    E_1st, psi1 = measure(psi_left, H3, rng)   # 1回目：エネルギー
    E_2nd, psi2 = measure(psi1, H3, rng)       # すぐに2回目：エネルギー
    well, _ = measure(psi2, X3, rng)           # 3回目：どの井戸か
    records.append((E_1st, E_2nd, well))
records = np.array(records)
print("1回目と2回目のエネルギーが一致した割合：", np.mean(np.isclose(records[:, 0], records[:, 1])))
for a in vals:
    sel = np.isclose(records[:, 0], a)
    counts = [int(np.sum(records[sel, 2] == w)) for w in (1, 2, 3)]
    print(f"E - E0 = {np.round((a - E0) * 1e3, 6) + 0.0:+7.3f} meV が出た後：井戸 1, 2, 3 に見つかった回数 = {counts}")
```

2回目のエネルギーは、毎回1回目と同じ値です。面白いのは3回目です。はじめは左の井戸 $|1\rangle$ にいたのに、エネルギーで $E_0$ が出た後は、$|v\rangle = (1, 0, -1)/\sqrt2$ なので、左と右に半分ずつ見つかり、**真ん中には一度も見つかりません**。$E_0 \mp \sqrt2\,t$ が出た後は、$(1, \pm\sqrt2, 1)/2$ なので、真ん中に 1/2、左右に 1/4 ずつです。エネルギーを測ったことで、その後の「どの井戸か」の確率が変わりました。

### 「測ると状態が変わる」と言うときに気をつけること

この決まりは、たとえ話で「人が見ると状態が変わる（波が壊れる）」と言われることがあります。第1回「この教材での AI の使い方」と第3回「粒子なのに干渉する（二重スリット）」で見たように、これは言い過ぎです。この回の計算で言えることは、次のとおりです。

- 射影の決まりを使ってよいのは、測った値が **装置などに記録として残る**（結果ごとに区別できる形で残る）とき。人が記録を読むかどうかは関係ない（次の節で、記録を式に入れて確かめます）
- 射影は「すぐ測り直すと同じ値が出る」理想的な測り方の決まり。実際の測定では、光子が検出器に吸われて消えるなど、測った後に $|v_n\rangle$ が残らないことも多い
- 記録が残ったとき、**本当に1つの結果に決まるのか**、それとも別の見方をすべきなのか（測定問題）については、いくつもの解釈があり、今も議論があります。どの解釈でも、ここでの確率の計算と、実験で確かめられる結果は同じです。この教材は、特定の解釈を正しいとはしません

### やってみよう

3回目に測る量を、どの井戸かではなく、もう一度エネルギー `H3` にしてみましょう。また、1回目にどの井戸かを測り（`X3`）、その後にエネルギーを測ると、エネルギーの確率は最初の 1/4・1/2・1/4 からどう変わるでしょうか。

## 全体の位相は測れないが、相対的な位相は測れる

ベクトル全体に $e^{i\alpha}$（大きさ 1 の複素数）を掛けた $e^{i\alpha}|\psi\rangle$ は、どんな量を測っても確率が同じです。$|\langle v_n|e^{i\alpha}\psi\rangle|^2 = |e^{i\alpha}|^2|\langle v_n|\psi\rangle|^2 = |\langle v_n|\psi\rangle|^2$ だからです。この **全体の位相** は測れないので、$|\psi\rangle$ と $e^{i\alpha}|\psi\rangle$ は同じ状態を表す、と考えます（第12回で、NumPy の固有ベクトルが $-1$ 倍や複素数倍で返ってきてもかまわなかったのは、このためです）。

一方、重ね合わせの成分どうしの位相の差（**相対的な位相**）は測れます。2つの状態の系で

$$
|\psi_\phi\rangle = \frac{1}{\sqrt2}\bigl(|1\rangle + e^{i\phi}|2\rangle\bigr)
$$

を考えます。$|1\rangle$ か $|2\rangle$ かを測る限り、どの $\phi$ でも確率は 1/2 ずつで、$\phi$ は見えません。ところが、$|\pm\rangle = (|1\rangle \pm |2\rangle)/\sqrt2$ を固有ベクトルにもつ量を測ると、

$$
P(+) = |\langle +|\psi_\phi\rangle|^2 = \left|\frac{1 + e^{i\phi}}{2}\right|^2 = \frac{1 + \cos\phi}{2}
$$

と、$\phi$ によって確率が変わります。$1 + e^{i\phi}$ は、第3回で「確率振幅を足してから2乗する」と言った形そのもので、$\cos\phi$ の項が **干渉** です。二重スリットでは、$|1\rangle$・$|2\rangle$ が「スリット1・2を通る」道筋、$\phi$ がスクリーンの場所で変わる位相の差で、スクリーンの上の場所を測ることが、$|+\rangle$ のような「2つの道筋を足した向き」で測ることに当たります。

```python
ket1, ket2 = np.array([1, 0], dtype=complex), np.array([0, 1], dtype=complex)
plus, minus = (ket1 + ket2) / np.sqrt(2), (ket1 - ket2) / np.sqrt(2)
A_pm = np.outer(plus, plus.conj()) - np.outer(minus, minus.conj())   # |+> で +1、|-> で -1 が出る量
A_12 = np.diag([1.0, -1.0])                                          # |1> で +1、|2> で -1 が出る量

phis = np.linspace(0, 4 * np.pi, 200)
P_plus = [born_probs((ket1 + np.exp(1j * ph) * ket2) / np.sqrt(2), A_pm)[1][1] for ph in phis]  # eigh は小さい順なので [1] が +1
P_one = [born_probs((ket1 + np.exp(1j * ph) * ket2) / np.sqrt(2), A_12)[1][1] for ph in phis]

plt.figure(figsize=(7, 3.5))
plt.plot(phis / np.pi, P_plus, label="$|\\pm\\rangle$ で測って $+$ が出る確率")
plt.plot(phis / np.pi, P_one, "--", label="$|1\\rangle$ か $|2\\rangle$ かを測って $|1\\rangle$ が出る確率")
plt.xlabel("相対的な位相 $\\phi$ [単位 $\\pi$ rad]")
plt.ylabel("確率")
plt.ylim(-0.05, 1.3)
plt.legend(loc="upper center", fontsize=8, ncol=2)
plt.show()

# 全体の位相を掛けても、確率は変わらない
psi_test = (ket1 + np.exp(0.7j) * ket2) / np.sqrt(2)
for alpha in [0, 1.0, 2.5]:
    print(f"全体に e^(i·{alpha}) を掛ける：P(+) = {born_probs(np.exp(1j * alpha) * psi_test, A_pm)[1][1]:.6f}")
```

$|1\rangle$ か $|2\rangle$ かを測る限り確率は 0.5 で一定ですが、$|\pm\rangle$ で測ると $(1 + \cos\phi)/2$ で 0 と 1 の間を行き来します。これが二重スリットのしまの形です（第3回で、しまの明るさが $1 + \cos\phi$ に比例したのと同じです）。全体に位相を掛けても、確率は小数第6位まで同じです。

### やってみよう

$|\psi_\phi\rangle$ の $|2\rangle$ の係数の大きさを変えて、$(\sqrt{0.8}\,|1\rangle + \sqrt{0.2}\,e^{i\phi}|2\rangle)$ にすると、$P(+)$ の振れ幅はどうなるでしょうか（第3回の例題で見た「しまが薄くなる」のと同じことです）。

## どちらを通ったかの記録があると、干渉が弱まる

第1回と第3回で結果だけ使った式を、ここで導きます。電子が道筋 $|1\rangle$ を通ると、そばの装置（散らばった光、装置の針など）が状態 $|r_1\rangle$ になり、$|2\rangle$ を通ると $|r_2\rangle$ になるとします。どちらも長さ 1 の、装置の状態のベクトルです。電子がスクリーンの場所 $x$ に来る確率振幅は、道筋ごとに $\psi_1(x)$、$\psi_2(x)$ で、それぞれに装置の状態がくっついて

$$
\psi_1(x)\,|r_1\rangle + \psi_2(x)\,|r_2\rangle
$$

という「装置のベクトル」になります。電子が $x$ に来て、装置が状態 $|k\rangle$（装置の状態の正規直交な組の1つ）になっている確率は $|\psi_1\langle k|r_1\rangle + \psi_2\langle k|r_2\rangle|^2$ です。装置がどうなっていても、電子が $x$ に来る確率はこれを $k$ について全部足したもので、第12回の「展開係数の大きさの2乗の和は、長さの2乗」から

$$
P(x) = \bigl\|\psi_1|r_1\rangle + \psi_2|r_2\rangle\bigr\|^2 = |\psi_1|^2 + |\psi_2|^2 + 2\,\mathrm{Re}\bigl(\psi_1^*\psi_2\,\langle r_1|r_2\rangle\bigr)
$$

となります（$\|\ \|^2$ は長さの2乗）。$\langle r_1|r_2\rangle$ が正の実数 $\gamma$ のとき、第3回の式 $P \propto |\psi_1|^2 + |\psi_2|^2 + \gamma\cdot2\,\mathrm{Re}(\psi_1^*\psi_2)$ そのものです。

- 記録が残らない（$|r_1\rangle = |r_2\rangle$）：$\gamma = 1$ で、ふつうの干渉
- 記録を見ればどちらを通ったか完全に分かる（$|r_1\rangle$ と $|r_2\rangle$ が直交）：$\gamma = 0$ で、干渉の項が消え、確率を足すだけ
- その間：$|r_1\rangle$ と $|r_2\rangle$ が「似ているが同じではない」とき。しまは薄くなる

装置の状態を2つの成分のベクトルで、$|r_1\rangle = (1, 0)$、$|r_2\rangle = (\cos\theta, \sin\theta)$ とまねて、$\theta$ を変えてみます（$\gamma = \cos\theta$）。記録を「どの組 $|k\rangle$ で読むか」を2通り変えて、足した結果が変わらないことも確かめます。

```python
def screen_prob(phi, r1, r2, read_basis):
    """位相の差 phi の場所に電子が来る確率。装置を read_basis（列が正規直交な組）で読んで、全部足す"""
    psi1, psi2 = np.exp(1j * phi / 2) / np.sqrt(2), np.exp(-1j * phi / 2) / np.sqrt(2)   # 2つの道筋の振幅
    total = 0.0
    for k in range(read_basis.shape[1]):
        kk = read_basis[:, k]
        total += np.abs(psi1 * np.vdot(kk, r1) + psi2 * np.vdot(kk, r2))**2
    return total

phis = np.linspace(-3 * np.pi, 3 * np.pi, 400)
basis_a = np.eye(2)                                       # 装置の読み方その1
basis_b = np.array([[1, 1], [1, -1]]) / np.sqrt(2)        # 装置の読み方その2（45° 回した組）
plt.figure(figsize=(7, 3.8))
for theta_deg in [0, 60, 90]:
    th = np.radians(theta_deg)
    r1, r2 = np.array([1.0, 0.0]), np.array([np.cos(th), np.sin(th)])
    Pa = screen_prob(phis, r1, r2, basis_a)
    Pb = screen_prob(phis, r1, r2, basis_b)
    V = (Pa.max() - Pa.min()) / (Pa.max() + Pa.min())     # しまの見えやすさ
    print(f"θ = {theta_deg:2d}°：γ = <r1|r2> = {np.cos(th):.3f}、見えやすさ V = {V:.3f}、読み方で違うか → {not np.allclose(Pa, Pb)}")
    plt.plot(phis / np.pi, Pa, label=f"$\\theta$ = {theta_deg}°（$\\gamma$ = {np.cos(th):.2f}）")
plt.xlabel("2つの道筋の位相の差 $\\phi$ [単位 $\\pi$ rad]（スクリーンの場所に当たる）")
plt.ylabel("電子が来る確率（相対値）")
plt.ylim(0, 2.6)
plt.legend(loc="upper center", ncol=3, fontsize=8)
plt.show()
```

記録の状態が同じ（$\theta = 0°$）ならはっきりしたしま、$60°$ では見えやすさ $V = \cos 60° = 0.5$ の薄いしま、直交（$90°$）ではしまが消えます。そして、装置の状態をどちらの組で読んでも、足し合わせた $P(x)$ はまったく同じです。この計算のどこにも「人が記録を見るかどうか」は入っていません。決め手は、記録の状態 $|r_1\rangle$ と $|r_2\rangle$ がどれだけ区別できるか（直交に近いか）だけです。

もう1つ大事なことがあります。$\gamma = 0$ のとき、電子の確率は「$|1\rangle$ を通った電子」と「$|2\rangle$ を通った電子」の確率を、半分ずつ足したものになりました。これは、射影の決まりで「どちらを通ったかを測って、$|1\rangle$ か $|2\rangle$ に移った」と計算したのと同じ答えです。記録が残れば、その後の確率は射影の決まりで正しく計算できる、ということで、前の節の「射影の決まりは記録が残るときに使う」の中身です。なお、記録が残ったときに結果が本当に1つに決まっているのかは、この計算からは決まらず、前の節で書いた測定問題の議論になります。

### やってみよう

`basis_b` を、別の角度の組 `np.array([[np.cos(0.3), -np.sin(0.3)], [np.sin(0.3), np.cos(0.3)]])` に変えても、$P(x)$ が変わらないことを確かめましょう。また、`theta_deg` を 30° や 80° にして、$V$ が $\cos\theta$ になるかを見ましょう。

## 光子の偏光：2つの状態の系の身近な例

光は横波で、電場は進む向きに垂直な面の中で振動します。振動の向きを **偏光** といいます（教材4 第24回「電磁波が運ぶエネルギー、光の反射と偏光」）。**偏光板** は、ある向き（透過軸）の電場の成分だけを通し、それに垂直な成分を吸収する板です。強い光では、偏光の向きと透過軸の角度が $\theta$ のとき、通る光の強さは

$$
I = I_0\cos^2\theta
$$

になります（**マリュスの法則**、19世紀の初めにフランスのマリュスが見つけました）。電場の、透過軸の向きの成分が $E_0\cos\theta$ で、光の強さは電場の2乗に比例するからです。偏光サングラスは、水面や道路で反射した光が横向きの偏光を多く含むことを利用して、縦向きの偏光だけを通し、照り返しを抑えています。

光を弱くしていくと、光は **光子**（光の粒、第2回「それまでの物理で説明できなかったこと（黒体放射・光電効果・原子の光）」）1個ずつになります。光子1個は、偏光板を「丸ごと通る」か「吸収される」かのどちらかで、$\cos\theta$ 倍だけ通る、ということはありません。そこで量子力学では、光子1個の偏光を2つの成分のベクトルで

$$
|H\rangle = \begin{pmatrix} 1 \\ 0 \end{pmatrix}\ (\text{横}),\quad |V\rangle = \begin{pmatrix} 0 \\ 1 \end{pmatrix}\ (\text{縦}),\quad |\theta\rangle = \cos\theta\,|H\rangle + \sin\theta\,|V\rangle
$$

と表し、透過軸が角度 $\theta$ の偏光板は「$|\theta\rangle$ なら通る（値 1）、それに垂直な $|\theta + 90°\rangle$ なら吸収される（値 0）」という量 $P_\theta = |\theta\rangle\langle\theta|$ を測る装置だと考えます。ボルンの規則から、偏光 $|\theta_0\rangle$ の光子が通る確率は

$$
P(\text{通る}) = |\langle\theta|\theta_0\rangle|^2 = \cos^2(\theta - \theta_0)
$$

です。光子がたくさんあれば、通る割合が $\cos^2$ になり、マリュスの法則に戻ります。通った光子の偏光は $|\theta\rangle$ になります（射影の決まり。理想的な偏光板の場合）。偏光は、第2部 第20回「2つの状態だけの系と量子ビット」で扱う量子ビットの身近な例でもあります（電子のスピンは第2部 第19回「小さな磁石としての電子（スピン）」）。

まず、ふだんの光がどれくらいの数の光子でできているかを見ておきます。

```python
P_laser = 1e-3                                # レーザーポインターの出力 [W]
lam = 532e-9                                  # 緑のレーザーの波長 [m]
E_photon = h * c / lam                        # 光子1個のエネルギー [J]
print(f"光子1個のエネルギー hc/λ = {E_photon:.3e} J")
print(f"1 mW の光が1秒に運ぶ光子の数 = {P_laser / E_photon:.2e} 個/s")
```

1 mW の緑のレーザー（波長 532 nm）でも、1秒に約 $2.7\times10^{15}$ 個の光子が出ています。これだけ多いと、通る割合は確率 $\cos^2\theta$ にぴったり近づき、1個ずつの「通る・通らない」は見えません。光子1個ずつを数える実験（とても弱い光と、光子1個を検出できる装置を使う）をすると、1個ずつはでたらめに通ったり吸収されたりし、数を集めると $\cos^2\theta$ になります。これを乱数でまねます。

```python
def ket_pol(theta):
    """角度 theta [rad] の向きの偏光 |θ> = (cos θ, sin θ)"""
    return np.array([np.cos(theta), np.sin(theta)], dtype=complex)

def polarizer(theta):
    """透過軸が theta の偏光板が測る量：|θ> で 1（通る）、垂直な向きで 0（吸収）"""
    k = ket_pol(theta)
    return np.outer(k, k.conj())

rng = np.random.default_rng(2)
angles = np.radians(np.arange(0, 181, 15))
n_photon = 400
frac = []
for th in angles:
    passed = sum(measure(ket_pol(0.0), polarizer(th), rng)[0] for _ in range(n_photon))   # 横偏光の光子を送る
    frac.append(passed / n_photon)

th_fine = np.linspace(0, np.pi, 200)
plt.figure(figsize=(6.5, 3.8))
plt.plot(np.degrees(th_fine), np.cos(th_fine)**2, label="$\\cos^2\\theta$（マリュスの法則）")
plt.plot(np.degrees(angles), frac, "o", label=f"光子 {n_photon} 個ずつのまね")
plt.xlabel("偏光の向きと透過軸の角度 $\\theta$ [°]")
plt.ylabel("通った割合")
plt.legend(loc="upper center")
plt.show()
```

1個ずつは「通る」か「通らない」かですが、400 個ずつの割合は $\cos^2\theta$ の線のまわりにばらつきます。

### やってみよう

`n_photon` を 20 と 5000 に変えて、点のばらつきを比べましょう。光子が少ないと、マリュスの法則は「平均としてしか」成り立たないことが分かります。

## 3枚の偏光板：間に1枚足すと、光が通るようになる

縦と横の偏光板を重ねると（透過軸が $0°$ と $90°$）、光はまったく通りません。1枚目を通った光子は $|0°\rangle$ なので、2枚目を通る確率は $\cos^2 90° = 0$ です。ところが、この2枚の **間に** $45°$ の偏光板を差しこむと、光が通るようになります。板を足して吸収する所を増やしたのに、明るくなるように見えます。

量子力学の言葉では、こうです。1枚目を通った光子は $|0°\rangle$ で、$45°$ の板を確率 $\cos^2 45° = 1/2$ で通り、通った光子は $|45°\rangle$ になります。$|45°\rangle$ には縦の成分があるので、3枚目を確率 $\cos^2 45° = 1/2$ で通ります。間の板は「何を測るか」を変え、測った後の状態を $|0°\rangle$ から $|45°\rangle$ に変えたのです。偏光していない光（向きがでたらめな光子の集まり）を当てると、1枚目を通るのは半分なので、全体では $1/2\times1/2\times1/2 = 1/8$ が通ります。

この話は、古典的な電磁波でも同じように説明できることに注意します（電場の成分を2回取り出すと $\cos45°\times\cos45°$ 倍になり、強さは $1/4$ 倍）。量子力学が加えるのは、**光子1個ずつでも同じ規則が確率として成り立つ** という点です。それを乱数で確かめます（偏光していない光は、1本の状態ベクトルでは表せません。ここでは、向きがでたらめな光子の集まりとしてまねます。このような状態を混合状態といい、この教材では深入りしません）。

```python
def send_through(plates_deg, n, rng):
    """偏光していない光子を n 個、透過軸 plates_deg [°] の偏光板の列に通し、最後まで通った割合を返す"""
    passed = 0
    for _ in range(n):
        psi = ket_pol(rng.uniform(0, np.pi))           # でたらめな向きの偏光
        for d in plates_deg:
            outcome, psi = measure(psi, polarizer(np.radians(d)), rng)
            if outcome < 0.5:                           # 吸収された
                break
        else:                                           # for に付く else：break せずに最後の板まで進んだときだけ実行される
            passed += 1
    return passed / n

rng = np.random.default_rng(3)
n = 4000
print(f"0° → 90°        ：通った割合 {send_through([0, 90], n, rng):.4f}（予想 0）")
print(f"0° → 45° → 90° ：通った割合 {send_through([0, 45, 90], n, rng):.4f}（予想 1/8 = {1/8:.4f}）")
```

2枚では 1 個も通らず、間に1枚足すと約 1/8 が通ります。

さらに、$0°$ から $90°$ までの間に $N$ 枚の板を、角度が等しい間隔になるように並べて少しずつ回すと（1枚目が $0°$、最後が $90°$）、隣の板との角度は $90°/(N-1)$ で、1枚目を通った光子のうち最後まで通る割合は $\cos^{2(N-1)}\bigl(90°/(N-1)\bigr)$ です（1枚目の後に $N-1$ 回、通る確率 $\cos^2\bigl(90°/(N-1)\bigr)$ の板を通るため）。$N$ を大きくすると 1 に近づきます。

```python
N_list = np.arange(2, 41)
ratio = np.cos(np.radians(90 / (N_list - 1)))**(2 * (N_list - 1))
plt.figure(figsize=(6, 3.5))
plt.plot(N_list, ratio, "o-", ms=3)
plt.xlabel("0° から 90° までの偏光板の枚数 $N$")
plt.ylabel("1枚目を通った光子が最後まで通る割合")
plt.show()
for NN in [2, 3, 10, 40]:
    print(f"N = {NN:2d}：{np.cos(np.radians(90 / (NN - 1)))**(2 * (NN - 1)):.4f}")
```

$N = 3$ で 1/4、$N = 10$ で約 0.76、$N = 40$ で約 0.94 です。小さく回しては測ることをくり返すと、偏光の向きを、ほとんど失わずに $90°$ 回せます。

### やってみよう

`send_through([0, 45, 90], ...)` の間の板の角度を 30° や 60° に変えて、通る割合を予想（$\cos^2\theta\sin^2\theta/2$。最後の $1/2$ は1枚目の分）と比べましょう。

## 同時に測れる量と、測れない量

2つの量 $A$ と $B$ が、**同じ固有ベクトルの組** をもっているとします。その固有ベクトルの状態では、$A$ も $B$ も決まった値をもち、$A$ を測っても状態は変わらない（すでに固有状態）ので、続けて $B$ を測り、また $A$ を測っても、同じ値が出続けます。このような量は **同時に測れる** といいます。

エルミート行列 $A$、$B$ が同じ正規直交な固有ベクトルの組をもつのは、**$AB = BA$（交換子 $[A, B] = 0$）のとき、そのときだけ** であることが知られています（ここでは結果だけ使います。縮退があるときは、組をうまく選べば、という意味です）。交換しない量では、一般に、片方を測るともう片方の値がばらつくようになります。

3つの井戸で見ます。エネルギー $H$、どの井戸か $X$ に加えて、「左右を入れかえる」行列 $M$（$|1\rangle \leftrightarrow |3\rangle$。固有値 $+1$ が左右対称、$-1$ が反対称な状態）を考えます。井戸の並びは左右対称なので、$H$ は $M$ と交換するはずです。

```python
M3 = np.array([[0, 0, 1],
               [0, 1, 0],
               [1, 0, 0]], dtype=float)         # 左右を入れかえる（鏡に映す）
print("[H, M] =\n", (H3 @ M3 - M3 @ H3) * 1e3, "（meV）")
print("[H, X] =\n", (H3 @ X3 - X3 @ H3) * 1e3, "（meV）")
Ev, Vv = np.linalg.eigh(H3)
for k in range(3):
    v = Vv[:, k]
    print(f"H の固有ベクトル {v}：M v = {M3 @ v}（M の固有値 {np.vdot(v, M3 @ v).real:+.0f}）")
```

$[H, M] = 0$ で、$H$ の3本の固有ベクトルは、どれも $M$ の固有ベクトルにもなっています（左右対称が $+1$、反対称が $-1$）。一方 $[H, X] \ne 0$ です。「左右対称か反対称か → エネルギー → また左右対称か反対称か」と「どの井戸か → エネルギー → またどの井戸か」を、それぞれ 2000 回まねて、1回目と3回目の値が一致する割合を比べます。

```python
def repeat_rate(A, B, psi0, n, rng):
    """A → B → A と測ったとき、1回目と3回目の A が一致した割合"""
    same = 0
    for _ in range(n):
        a1, p = measure(psi0, A, rng)
        _, p = measure(p, B, rng)
        a2, _ = measure(p, A, rng)
        same += np.isclose(a1, a2)
    return same / n

rng = np.random.default_rng(4)
psi_start = np.array([1.0, 0.0, 0.0])
print("M → H → M：1回目と3回目が同じ割合 =", repeat_rate(M3, H3, psi_start, 2000, rng))
print("X → H → X：1回目と3回目が同じ割合 =", repeat_rate(X3, H3, psi_start, 2000, rng))
```

交換する $M$ と $H$ では、間にエネルギーを測っても、左右の対称性は毎回同じ値に戻ります。交換しない $X$ と $H$ では、間にエネルギーを測ると、どの井戸にいるかが変わってしまい、一致するのは 4 割弱です（左の井戸から始めると、エネルギーが $E_0$ の後に左に戻る確率が 1/2、$E_0 \mp \sqrt2\,t$ の後が 1/4 なので、$\tfrac12\cdot\tfrac12 + 2\cdot\tfrac14\cdot\tfrac14 = 3/8 = 0.375$）。偏光でも同じで、$0°/90°$ で測る量と $45°/135°$ で測る量は交換しません（$|0°\rangle, |90°\rangle$ を $|1\rangle, |2\rangle$ と見ると、それぞれ例題1の $\sigma_z$ と $\sigma_x$ と同じ固有ベクトルをもつので、交換しないことは例題1で確かめられます）。前の節の3枚の偏光板は、まさにその例でした。

$[A, B] \ne 0$ のとき、両方が決まった値をもつ状態がどれだけ作れないかは、ばらつきの積の下限として表せます。位置と運動量（$[\hat x, \hat p] = i\hbar$）について、それが第14回「位置と運動量は同時に決まらない（不確定性関係）」の話です。

### やってみよう

`repeat_rate(M3, X3, ...)`（左右の対称性と、どの井戸か）を計算しましょう。$M$ と $X$ は交換するでしょうか。先に `M3 @ X3 - X3 @ M3` を計算して予想してから動かしましょう。

## 実例：盗み見が分かる鍵の配り方（量子暗号 BB84）

測る量を変えると結果が変わる、測ると状態が変わる、という性質は、暗号の鍵（2人だけが知る 0 と 1 の並び）を配るのに使われています。1984 年にベネットとブラッサールが提案した方法で、頭文字と年から **BB84** と呼ばれます。

- 送る人（アリス）は、光子1個ずつに 0 か 1 を、「縦横の組（$0°$ が 0、$90°$ が 1）」か「斜めの組（$45°$ が 0、$135°$ が 1）」のどちらかで、でたらめに選んで偏光として乗せる
- 受け取る人（ボブ）も、縦横と斜めのどちらで測るかを、でたらめに選んで測る
- あとで、どちらの組を使ったかだけを（ふつうの通信で）教え合い、組が同じだったものだけを鍵に残す。組が同じなら、盗み見や雑音が無い限り、ボブの結果はアリスの値と必ず一致する

途中で盗み見る人（イブ）が光子を測ってから送り直すと、イブはアリスの組を知らないので、半分は違う組で測ってしまい、光子の偏光を変えてしまいます（$45°$ の光子を縦横で測ると、$0°$ か $90°$ になる）。すると、アリスとボブの組が同じなのに結果が食い違うことが起きます。鍵の一部を見せ合って食い違いの割合を調べれば、盗み見に気づけます。乱数でまねます。

```python
def bb84(n, eve, rng):
    """n 個の光子で BB84 をまねて、残した鍵の長さと、食い違いの割合を返す"""
    basis_angle = {0: 0.0, 1: np.pi / 4}      # 組 0：縦横、組 1：斜め（値 0 の向き）
    kept, errors = 0, 0
    for _ in range(n):
        bit, a_basis = rng.integers(2), rng.integers(2)
        psi = ket_pol(basis_angle[a_basis] + bit * np.pi / 2)     # アリスが送る偏光
        if eve:                                                    # イブがでたらめな組で測って送り直す
            e_basis = rng.integers(2)
            _, psi = measure(psi, polarizer(basis_angle[e_basis] + np.pi / 2), rng)
        b_basis = rng.integers(2)
        b_bit, _ = measure(psi, polarizer(basis_angle[b_basis] + np.pi / 2), rng)   # 値 1 の向きを通れば 1
        if a_basis == b_basis:                                     # 組が同じものだけ鍵に残す
            kept += 1
            errors += int(round(b_bit)) != bit
    return kept, errors / kept

rng = np.random.default_rng(5)
for eve in [False, True]:
    kept, err = bb84(4000, eve, rng)
    print(f"盗み見{'あり' if eve else 'なし'}：鍵に残した数 {kept}、食い違いの割合 {err:.3f}")
```

食い違いの割合は、鍵に残した（アリスとボブの組が同じだった）ビットの中で数えています。盗み見がなければ食い違いは 0、イブがすべての光子を、でたらめに選んだ組で測って送り直すと、食い違いは約 25 % になります（イブが違う組で測る確率 1/2、そのときボブが違う値を得る確率 1/2）。イブが一部の光子だけを盗み見るなら、食い違いはそれに比例して小さくなります。量子力学では、分からない状態をそっくり写し取ることもできない（複製不可能定理）ので、イブは光子を乱さずに中身を知ることができません。実際の装置では、光子の損失や検出器の雑音でも食い違いが出るので、それを見込んだ上で安全さを評価します。

## 例題

### 例題1

状態 $|\psi\rangle = (3|1\rangle + 4i|2\rangle)/5$ について、第12回のパウリ行列 $\sigma_x = \begin{pmatrix} 0 & 1 \\ 1 & 0 \end{pmatrix}$、$\sigma_y = \begin{pmatrix} 0 & -i \\ i & 0 \end{pmatrix}$、$\sigma_z = \begin{pmatrix} 1 & 0 \\ 0 & -1 \end{pmatrix}$ のそれぞれで表される量を測ったとき、$+1$ と $-1$ が出る確率と期待値を `born_probs` で求めましょう。期待値が $\langle\psi|\sigma|\psi\rangle$ と一致することと、$\sigma_x$ と $\sigma_z$ が交換しないことも確かめてください。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。エルミート行列の固有ベクトルの行列 V から、ある状態で各固有値が出る確率をまとめて求めるには、どう計算しますか。」

### 例題2

横に偏光した光子（$|0°\rangle$）を、透過軸 $\theta$ の偏光板、続いて透過軸 $90°$ の偏光板に通します。最後まで通る確率を $\theta$ の式で書き、$0° \le \theta \le 90°$ でグラフに描いて、いちばん多く通る $\theta$ とそのときの確率を求めましょう。`send_through` に似た関数で、光子 4000 個のまねとも比べてください。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。偏光板を2枚続けて通るとき、確率はどう組み合わせればよいですか。」

### 例題3

3つの井戸で、電子が状態 $|\psi\rangle = (|1\rangle + |3\rangle)/\sqrt2$（左と右に同じ符号で半分ずつ）にあるとします。(1) エネルギーを測るとき、それぞれの値が出る確率を求めましょう。(2) $|\psi\rangle = (|1\rangle - |3\rangle)/\sqrt2$ ではどうなるでしょうか。2つの状態は「どの井戸か」を測ると確率が同じなのに、エネルギーの確率が違うのはなぜか、相対的な位相の言葉で説明しましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。2つの状態が、ある量の確率では区別できないのに、別の量の確率では区別できるのは、どんなときですか。」

### 例題4

どちらを通ったかの記録の状態が、$|r_1\rangle = (1, 0)$、$|r_2\rangle = (\cos\theta, e^{i\beta}\sin\theta)$ と、複素数の位相 $\beta$ を含むとします。$\theta = 45°$ で $\beta = 0$ と $\beta = \pi/2$ のとき、`screen_prob` を使ってしまの形を描き、見えやすさとしまの位置がどう変わるかを調べましょう。$\langle r_1|r_2\rangle$ を計算して、結果を説明してください。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。干渉の項 2Re(ψ1*ψ2⟨r1|r2⟩) で、⟨r1|r2⟩ が複素数になると、何が変わりますか。」

## この回のポイント

- 状態は長さ 1 の複素数のベクトル $|\psi\rangle$、測れる量はエルミート行列 $A$。測ると固有値 $a_n$ のどれかが出て、その確率は $|\langle v_n|\psi\rangle|^2$（ボルンの規則）、期待値は $\langle\psi|A|\psi\rangle$。記録が残る測定の後は、状態を $|v_n\rangle$ にして計算する（射影。理想的な測り方の決まり）。決め手は記録が残ることで、人が見ることではない。何が本当に起きているのか（測定問題）は今も議論がある
- 全体の位相は測れないが、相対的な位相は干渉として測れる。どちらを通ったかの記録があると、干渉の項に $\langle r_1|r_2\rangle$ が掛かり、記録が区別できるほどしまは薄くなる
- 光子の偏光では、通る確率は $\cos^2\theta$（マリュスの法則を1個ずつの確率にしたもの）。測る量を変えると確率が変わり、3枚の偏光板で光が通るようになる。交換する量は同じ固有ベクトルをもち同時に測れるが、交換しない量は片方を測るともう片方がばらつく

## 解答

### 例題1の解答

```python
psi_ex = np.array([3, 4j]) / 5
sx = np.array([[0, 1], [1, 0]], dtype=complex)
sy = np.array([[0, -1j], [1j, 0]])
sz = np.array([[1, 0], [0, -1]], dtype=complex)
for name, s in [("σx", sx), ("σy", sy), ("σz", sz)]:
    v, p = born_probs(psi_ex, s)
    print(f"{name}：-1 の確率 {p[0]:.4f}、+1 の確率 {p[1]:.4f}、期待値 Σ a P = {np.sum(v * p):+.4f}、"
          f"<ψ|σ|ψ> = {np.vdot(psi_ex, s @ psi_ex).real:+.4f}")
print("[σx, σz] =\n", sx @ sz - sz @ sx)
```

$\sigma_z$ では $+1$ が $9/25 = 0.36$、$-1$ が $16/25 = 0.64$ で、期待値は $-0.28$ です。$\sigma_x$ では、固有ベクトル $(1, \pm1)/\sqrt2$ との内積が $(3 \pm 4i)/(5\sqrt2)$ で、大きさの2乗はどちらも $1/2$、期待値は 0 です。$\sigma_y$ では、固有ベクトル $(1, \pm i)/\sqrt2$ との内積が $(3 \pm 4)/(5\sqrt2)$ なので、$+1$ が $49/50 = 0.98$、$-1$ が $1/50 = 0.02$ で、期待値は $0.96$ です。$\sigma_z$ の確率（係数の大きさ）だけでは見えない相対的な位相 $i$ が、$\sigma_y$ の確率にはっきり出ています。$[\sigma_x, \sigma_z] = \begin{pmatrix} 0 & -2 \\ 2 & 0 \end{pmatrix} \ne 0$ で、交換しません。

### 例題2の解答

```python
theta_deg = np.linspace(0, 90, 181)
th = np.radians(theta_deg)
P_two = np.cos(th)**2 * np.sin(th)**2          # cos²θ（1枚目）× cos²(90° - θ) = sin²θ（2枚目）
k_best = np.argmax(P_two)
print(f"いちばん多く通るのは θ = {theta_deg[k_best]:.1f}°、確率 {P_two[k_best]:.4f}")

def send_polarized(plates_deg, n, rng, start=0.0):
    """偏光 |start> の光子を n 個、偏光板の列に通し、最後まで通った割合"""
    passed = 0
    for _ in range(n):
        psi = ket_pol(start)
        for d in plates_deg:
            outcome, psi = measure(psi, polarizer(np.radians(d)), rng)
            if outcome < 0.5:
                break
        else:
            passed += 1
    return passed / n

rng = np.random.default_rng(6)
test_deg = [15, 30, 45, 60, 75]
sim = [send_polarized([d, 90], 4000, rng) for d in test_deg]
plt.figure(figsize=(6, 3.5))
plt.plot(theta_deg, P_two, label="$\\cos^2\\theta\\,\\sin^2\\theta$")
plt.plot(test_deg, sim, "o", label="光子 4000 個のまね")
plt.xlabel("間の偏光板の角度 $\\theta$ [°]")
plt.ylabel("最後まで通る確率")
plt.legend(loc="lower center")
plt.show()
```

1枚目を通る確率が $\cos^2\theta$、通った光子は $|\theta\rangle$ になり、$90°$ の板を通る確率が $\cos^2(90° - \theta) = \sin^2\theta$ なので、全体は $\cos^2\theta\sin^2\theta = \sin^2(2\theta)/4$ です。いちばん多いのは $\theta = 45°$ で、確率は $1/4$ です（偏光していない光から始めると、さらに $1/2$ が掛かって $1/8$ です）。まねの点も、この曲線のまわりに乗ります。

### 例題3の解答

```python
for sign, label in [(+1, "(|1> + |3>)/√2"), (-1, "(|1> - |3>)/√2")]:
    psi_ex3 = np.array([1.0, 0.0, sign]) / np.sqrt(2)
    v, p = born_probs(psi_ex3, H3)
    print(label, "：", ", ".join(f"E - E0 = {np.round((a - E0) * 1e3, 6) + 0.0:+.2f} meV が {pp:.3f}" for a, pp in zip(v, p)))
    print("    どの井戸かの確率：", born_probs(psi_ex3, X3)[1])
```

$(|1\rangle + |3\rangle)/\sqrt2$ では、固有ベクトル $(1, \pm\sqrt2, 1)/2$ との内積がどちらも $1/\sqrt2$、$(1, 0, -1)/\sqrt2$ との内積が 0 なので、$E_0 \mp\sqrt2\,t$ が 1/2 ずつで、$E_0$ は出ません。$(|1\rangle - |3\rangle)/\sqrt2$ は $E_0$ の固有ベクトルそのものなので、必ず $E_0$ が出ます。どの井戸かの確率は、どちらも「左 1/2、右 1/2」で同じです。2つの状態の違いは $|1\rangle$ と $|3\rangle$ の **相対的な位相**（$+1$ か $-1$ か）だけで、それは「どの井戸か」の確率には現れませんが、エネルギーのように成分を混ぜた固有ベクトルをもつ量の確率には、干渉として現れます。

### 例題4の解答

```python
th = np.radians(45)
r1 = np.array([1.0, 0.0], dtype=complex)
plt.figure(figsize=(7, 3.5))
cases = [("β = 0", "$\\beta = 0$", np.array([np.cos(th), np.sin(th)])),
         ("β = π/2", "$\\beta = \\pi/2$", np.array([np.cos(th), 1j * np.sin(th)])),
         ("|r2> 全体に e^(iπ/2)", "$|r_2\\rangle$ 全体に $e^{i\\pi/2}$（くらべるため）", 1j * np.array([np.cos(th), np.sin(th)]))]
for name, lab, r2 in cases:   # name は print 用、lab はグラフの凡例用
    P = screen_prob(phis, r1, r2, np.eye(2))
    V = (P.max() - P.min()) / (P.max() + P.min())
    P_center = screen_prob(0.0, r1, r2, np.eye(2))           # φ = 0（スクリーンの真ん中）での確率
    print(f"{name}：<r1|r2> = {np.round(np.vdot(r1, r2), 4)}、見えやすさ V = {V:.3f}、φ = 0 での確率 {P_center:.3f}")
    plt.plot(phis / np.pi, P, label=lab)
plt.xlabel("位相の差 $\\phi$ [単位 $\\pi$ rad]")
plt.ylabel("電子が来る確率（相対値）")
plt.ylim(0, 2.6)
plt.legend(loc="upper center", fontsize=8)
plt.show()
```

$\langle r_1|r_2\rangle$ は、$\beta$ によらず $\cos\theta = 1/\sqrt2 \approx 0.707$ です。$|r_2\rangle$ の2番目の成分の位相は、$|r_1\rangle = (1, 0)$ の2番目の成分が 0 なので、内積には効かないからです。そのため、しまの形は $\beta = 0$ でも $\beta = \pi/2$ でも同じで（2本の線が重なります）、見えやすさは $1/\sqrt2 \approx 0.71$ です。くらべるために描いた3本目のように、$|r_2\rangle$ 全体に位相を掛けて $\langle r_1|r_2\rangle = \gamma e^{i\delta}$（ここでは $\delta = \pi/2$）のような複素数にすると、干渉の項が $2\gamma\,\mathrm{Re}(\psi_1^*\psi_2e^{i\delta})$ になり、見えやすさ $\gamma$ はそのままで、しまの位置がずれます（$\phi = 0$ が明るい所でなくなります）。$|r_2\rangle$ だけに掛けた位相は、電子と装置を合わせた状態の中では「相対的な位相」なので、効くのです。第3回で「記録が2つの道筋の位相をずらさない場合」と断ったのは、$\langle r_1|r_2\rangle$ が正の実数の場合、ということです。

次の回：第14回「位置と運動量は同時に決まらない（不確定性関係）」
