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

# 教材7「量子力学」第2部 第20回　2つの状態だけの系と量子ビット

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/7_quantum/part2/20_two_level_qubit.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

**この回でできるようになること**

- 電子のスピン、2つの谷の井戸、アンモニア分子、光の偏光が、どれも同じ $2\times2$ の行列の数学で書けることを説明し、どんな $2\times2$ のハミルトニアンも「磁場の中のスピン」と同じ形 $a_0I + \vec a\cdot\vec\sigma$ になることを使って、固有値と、2つの状態の間の行き来（外から揺さぶるときはラビ振動）を計算し、図で読める
- 状態をブロッホ球の上の点（角 $\theta$、$\phi$）で表し、時間の変化やゲート（X・Z・H・位相）が球の上の回転になることを、行列の計算と図で確かめられる
- 量子ビットを測ったときの確率と、回数を増やしたときの割合のばらつきを乱数で確かめ、実物の量子ビット（超伝導回路、イオンなど）がなぜ「2つの状態だけ」として扱えるのかを、数で説明できる

**先に済ませておく回**：第19回「小さな磁石としての電子（スピン）」（パウリ行列、向き $\vec n$ の上向きの状態、続けての測定、`expm` による時間発展、ラーモアの歳差）。第1部 第12回「数学：行列と固有値を急ぎ足で」（2つの井戸の $2\times2$ の模型、回避交差、アンモニア分子）、第1部 第13回「状態をベクトルで表す（重ね合わせと測定）」（ボルンの規則、測った後の状態、全体の位相、光子の偏光）、第1部 第15回「通してやってみる」（二重井戸の左右の行き来）も使います

```python
# 先頭のセル：グラフで日本語を使うための準備
!pip install -q matplotlib-fontja
```

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib_fontja  # 日本語をグラフに出すため
from scipy import constants as const
from scipy.linalg import expm                      # 行列の指数関数（第19回）
import sympy as sp

# 物理定数は scipy.constants の値（CODATA という国際的にまとめられた値）を使う
h = const.h          # プランク定数 [J·s]
hbar = const.hbar    # ディラック定数 ħ [J·s]
k_B = const.k        # ボルツマン定数 [J/K]
np.set_printoptions(precision=4, suppress=True)   # ベクトルや行列を見やすく表示する

# パウリ行列と単位行列（第19回と同じ）
I2 = np.eye(2, dtype=complex)
sx = np.array([[0, 1], [1, 0]], dtype=complex)
sy = np.array([[0, -1j], [1j, 0]])
sz = np.array([[1, 0], [0, -1]], dtype=complex)
ket0 = np.array([1, 0], dtype=complex)             # 1つ目の状態 |0>
ket1 = np.array([0, 1], dtype=complex)             # 2つ目の状態 |1>
```

## この回の問い：2つの状態しかない系は、どれも同じ数学

ここまでの回で、「2つの状態」で書ける系にいくつも出会いました。

| 系 | 2つの状態 | 2つをつなぐもの・分けるもの | 出てきた回 |
|---|---|---|---|
| 電子のスピン | 上向き $\lvert\uparrow\rangle$・下向き $\lvert\downarrow\rangle$ | 磁場 | 第19回 |
| 2つの谷の井戸の電子 | 左の谷・右の谷 | 山をすり抜ける（トンネル効果） | 第1部 第12回・第15回 |
| アンモニア分子 | 窒素が面の上・下 | 面をすり抜ける（反転） | 第1部 第12回 |
| 光子の偏光 | 横・縦 | 偏光板、水晶などの板 | 第1部 第13回 |

物はまったく違うのに、どれも状態は2成分の複素数のベクトル、測れる量やハミルトニアンは $2\times2$ のエルミート行列で書けます。そうであれば、**計算の結果も同じ形になる** はずです。この回では、その共通の数学を1つにまとめます。問いは次の4つです。

- どんな $2\times2$ のハミルトニアンでも、固有値と、2つの状態の間の行き来は、同じ式で書けるのか
- エネルギーの離れた2つの状態の間を、外から電波や光で揺さぶって行き来させるには、どうすればよいのか（ラビ振動）
- 2成分の状態を、目に見える形で描けないか（ブロッホ球）
- 2つの状態を、0 と 1 の代わりに情報の入れ物として使うと何ができるのか（量子ビット、ゲート、測定）

**「2つだけ」は、多くの場合は近似です。** スピンの向きだけを見るなら状態は本当に2つですが、二重井戸やアンモニア分子には、もっと高いエネルギーの状態もあります。第1部 第15回の二重井戸では、下の2つの状態（約 0.37 eV）の分かれ幅が約 5 meV なのに対し、その上の組（約 0.93 eV と 1.06 eV）は 0.5 eV 以上も上にありました。このように、**ほかの状態が十分に離れていて、そこまで上がるだけのエネルギーを与えないとき** に、2つだけで書く模型が使えます。実物の量子ビットでも、同じことが問題になります（後の実例で見ます）。

**記号について**：この回では、2つの状態を $|0\rangle$、$|1\rangle$ と書きます（量子ビットでのふつうの書き方です）。状態は $|\psi\rangle = a|0\rangle + b|1\rangle = (a, b)$ です。第1部 第12回・第15回で、2つの谷をつなぐ強さを $t$ と書きましたが、この回では時間を $t$ と書くので、つなぐ強さを $J$ と書きます。左右のエネルギーの差は、第12回と同じく $\Delta$ です。

## どんな 2×2 のハミルトニアンも、磁場の中のスピンと同じ形

### $I$ と3つのパウリ行列に分ける

第1部 第12回で一言だけ書いたように、どんな $2\times2$ のエルミート行列も、単位行列 $I$ とパウリ行列を実数倍して足したもので書けます。対角の成分は実数 $p$、$q$、非対角は複素数 $c$ とその複素共役 $c^*$ なので（エルミート）、

$$
H = \begin{pmatrix} p & c \\ c^* & q \end{pmatrix}
= \underbrace{\frac{p + q}{2}}_{a_0}I + \underbrace{\mathrm{Re}\,c}_{a_x}\,\sigma_x + \underbrace{(-\mathrm{Im}\,c)}_{a_y}\,\sigma_y + \underbrace{\frac{p - q}{2}}_{a_z}\,\sigma_z
= a_0I + \vec a\cdot\vec\sigma
$$

です（右辺の行列を成分ごとに足して、左辺と同じになることを確かめてください。$\sigma_y$ の右上は $-i$ なので、$a_y = -\mathrm{Im}\,c$ です）。4つの実数 $a_0$、$a_x$、$a_y$、$a_z$ で、$2\times2$ のエルミート行列はすべて書けます。

第19回で、磁場 $\vec B$ の中の電子のスピンのハミルトニアンは $H = -\vec\mu\cdot\vec B$ で、$\vec\mu$ が $\vec\sigma$ に比例するので、$\vec B$ に比例するベクトル $\vec a$ を使って $\vec a\cdot\vec\sigma$ の形でした。上の式は、**どんな2つの状態の系も、「ある向き $\vec a$ の磁場の中のスピン」と同じ式で書ける** ことを言っています（$a_0I$ は、エネルギー全体を同じだけずらすだけです）。二重井戸なら、左右のつながり $J$ が $x$ の向きの磁場、左右の深さの差 $\Delta$ が $z$ の向きの磁場の役をします。

係数は、行列の対角の和（**トレース** $\mathrm{Tr}$）で取り出せます。$\sigma_x^2 = \sigma_y^2 = \sigma_z^2 = I$ でトレースが 2、違うパウリ行列の積やパウリ行列そのもののトレースは 0 なので、$a_k = \frac12\mathrm{Tr}(H\sigma_k)$、$a_0 = \frac12\mathrm{Tr}\,H$ です。でたらめなエルミート行列で確かめます。

```python
def pauli_parts(H):
    """2×2 のエルミート行列 H を a0 I + ax σx + ay σy + az σz に分け、a0 と (ax, ay, az) を返す"""
    a0 = np.trace(H).real / 2
    a = np.array([np.trace(H @ s).real / 2 for s in (sx, sy, sz)])
    return a0, a

rng = np.random.default_rng(0)
M = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
H_rand = (M + M.conj().T) / 2                      # でたらめなエルミート行列を作る
a0, a = pauli_parts(H_rand)
print("H =\n", H_rand)
print("a0 =", round(a0, 4), "  a =", a)
print("a0 I + a·σ で元に戻るか →", np.allclose(a0 * I2 + a[0] * sx + a[1] * sy + a[2] * sz, H_rand))
print("固有値（eigvalsh）       =", np.linalg.eigvalsh(H_rand))
print("a0 ∓ |a|                 =", np.array([a0 - np.linalg.norm(a), a0 + np.linalg.norm(a)]))
```

### 固有値は $a_0 \pm |\vec a|$

最後の2行のとおり、固有値は $a_0 \pm |\vec a|$ です（$|\vec a| = \sqrt{a_x^2 + a_y^2 + a_z^2}$）。これは第19回の「どの向きのスピンも、測ると $\pm\hbar/2$」と同じことです。$\vec a\cdot\vec\sigma = |\vec a|\,(\vec n\cdot\vec\sigma)$（$\vec n$ は $\vec a$ の向きの長さ 1 のベクトル）で、$\vec n\cdot\vec\sigma$ の固有値はどの向きでも $\pm1$ だからです。SymPy でも確かめておきます。

```python
a0_s, ax_s, ay_s, az_s = sp.symbols("a_0 a_x a_y a_z", real=True)
H_sym = sp.Matrix([[a0_s + az_s, ax_s - sp.I * ay_s],
                   [ax_s + sp.I * ay_s, a0_s - az_s]])   # a0 I + a·σ を成分で書いたもの
print("固有値：", list(H_sym.eigenvals().keys()))
```

二重井戸の形 $H = \begin{pmatrix} \Delta/2 & -J \\ -J & -\Delta/2 \end{pmatrix}$（エネルギーの基準を $E_0$ にとり、$a_0 = 0$ としました）では、$\vec a = (-J, 0, \Delta/2)$ なので、固有値は

$$
E_\pm = \pm\sqrt{J^2 + \left(\frac{\Delta}{2}\right)^2}
$$

です。第1部 第12回の回避交差の式そのものです。2つの段の差 $2\sqrt{J^2 + (\Delta/2)^2}$ は、$\Delta = 0$ で最小の $2J$ になり、$|\Delta| \gg J$ では $|\Delta|$ に近づきます。

単位も見ておきます。$J$ と $\Delta$ はエネルギーなので、$\sqrt{J^2 + (\Delta/2)^2}$ もエネルギーです。この後の計算では、ハミルトニアンを $\hbar$ で割った $H/\hbar$（単位は 1/s などの角振動数）で考えることが多くなります。エネルギー $E$ と角振動数 $\omega$ は $E = \hbar\omega$、振動数 $f$ とは $E = hf$ で結びつきます。

### やってみよう

上のセルの `rng = np.random.default_rng(0)` の `0` を別の数に変えて、何度か試しましょう。どのエルミート行列でも、固有値が $a_0 \pm |\vec a|$ になることを確かめてください。

## 何もしなくても行き来する：つながりと、ずれ

### 左右がずれると、行き来は不完全になる

第1部 第15回では、二重井戸の左の谷に置いた電子が、左右を行き来しました。左右の深さが同じ（$\Delta = 0$）なら、電子は右に移りきります。では、左右の深さが少し違うと、どうなるでしょうか。

左 $|0\rangle$ から始めて、時刻 $t$ に右 $|1\rangle$ に見つかる確率は、$H$ の固有ベクトルで展開して時間の変化を出すと（第1部 第12回と同じやり方。計算は少し長いので結果だけ書き、下で数値と比べます）

$$
P_{1}(t) = \frac{J^2}{J^2 + (\Delta/2)^2}\,\sin^2\!\left(\frac{\sqrt{J^2 + (\Delta/2)^2}}{\hbar}\,t\right)
$$

です。$\Delta = 0$ なら第1部 第12回・第15回の $\sin^2(Jt/\hbar)$ に戻ります。$\Delta \ne 0$ だと、

- 行き来は **不完全** になり、右に見つかる確率は最大でも $\dfrac{J^2}{J^2 + (\Delta/2)^2}$ までしか上がらない
- そのかわり、行き来は **速く** なる（角振動数が $J/\hbar$ から $\sqrt{J^2 + (\Delta/2)^2}/\hbar$ に上がる）

題材には、第1部 第12回の実例のアンモニア分子を使います。窒素が面の上の形と下の形が $|0\rangle$、$|1\rangle$ で、分かれ幅 $2J$ は周波数にして約 24 GHz（$2J = h\times 24$ GHz）でした。2つの形では分子の電気の偏り（電気双極子）の向きが逆なので、分子に電場をかけると、2つの形のエネルギーに差 $\Delta$ ができます。ここでは $\Delta$ の大きさを $J$ の何倍かで決めて、行き来を見ます。

```python
f_NH3 = 24e9                                       # アンモニアの分かれ幅 2J に当たる周波数（約 24 GHz、第1部 第12回）[Hz]
J_w = np.pi * f_NH3 * 1e-12                        # J/ħ [rad/ps]（2J = h f なので J/ħ = π f。時間は ps で測る）
times = np.linspace(0, 80, 600)                    # 時間 [ps]

plt.figure(figsize=(8, 4.2))
for ratio, color in [(0, "C0"), (1, "C1"), (3, "C2")]:
    D_w = ratio * J_w                              # Δ/ħ [rad/ps]
    Hw = np.array([[D_w / 2, -J_w], [-J_w, -D_w / 2]])     # H/ħ [rad/ps]
    P1 = [abs(np.vdot(ket1, expm(-1j * Hw * t) @ ket0))**2 for t in times]   # 行列の指数関数で
    W = np.sqrt(J_w**2 + (D_w / 2)**2)
    P1_formula = J_w**2 / W**2 * np.sin(W * times)**2                          # 上の式で
    plt.plot(times, P1, color=color, lw=2.5, alpha=0.5, label=f"Δ = {ratio} J（expm）")
    plt.plot(times, P1_formula, "k:", lw=1)
plt.plot([], [], "k:", label="式")
plt.xlabel("時間 t [ps]")
plt.ylabel("もう一方の形に見つかる確率（単位なし）")
plt.title("アンモニア分子の反転：左右がずれると行き来は不完全で速くなる")
plt.ylim(-0.02, 1.25)
plt.legend(loc="upper center", ncol=4, fontsize=9)
plt.grid(True)
plt.show()
print(f"Δ = 0 で移りきるまでの時間 πħ/(2J) = {np.pi / (2 * J_w):.1f} ps")
```

$\Delta = 0$ では約 21 ps で移りきり（第1部 第12回の $1/(2f)$）、$\Delta = J$ では最大 0.8、$\Delta = 3J$ では最大 $1/(1 + 9/4) \approx 0.31$ までしか移りません。そのかわり、山と山の間隔は短くなります。行列の指数関数で計算した太い線と、式の点線は重なっています。

なぜこうなるのかは、固有ベクトルを見ると分かります。$|\Delta| \gg J$ では、エネルギーの固有状態はほとんど「左だけ」「右だけ」になり（第1部 第12回の回避交差の図）、左に置いた状態は、ほとんど1つの固有状態です。固有状態は時間がたっても変わらない（位相が回るだけ）ので、行き来はほとんど起きません。**エネルギーのずれ $\Delta$ が、つながり $J$ より大きいと、行き来はおさえられる** のです。

### やってみよう

`ratio` の値を `0.5` や `10` に変えて、最大の確率が $J^2/(J^2 + (\Delta/2)^2)$ になっているかを確かめましょう。

## 外から揺さぶって行き来させる（ラビ振動）

### 離れた2つの段の間を、共鳴で行き来させる

前の節の結果から、エネルギーが大きく離れた2つの状態（$\Delta \gg J$）の間では、そのままでは行き来は起きません。量子ビットとして使う2つの状態は、ふつう、わざとエネルギーを離してあり（下の状態から勝手に上がらないように）、直接のつながりもほとんどありません。それでも、2つの間を行き来させたいときがあります。

そのやり方が、**2つの段の差にちょうど合う振動数で、外から揺さぶる** ことです。第19回の MRI で、ラーモアの振動数の電波を当ててスピンを傾けたのが、その例です。2つの段の差を $\hbar\omega_0$（下 $|0\rangle$、上 $|1\rangle$）とし、角振動数 $\omega$ で揺れる電波（や光）が2つをつなぐとすると、ハミルトニアンは

$$
\frac{H(t)}{\hbar} = -\frac{\omega_0}{2}\,\sigma_z + \Omega_R\cos(\omega t)\,\sigma_x
$$

と書けます。1つ目の項は「下 $|0\rangle$ が $-\hbar\omega_0/2$、上 $|1\rangle$ が $+\hbar\omega_0/2$」です（第19回の電子では $(1, 0)$ の上向きのほうがエネルギーが高かったので、符号が逆です。どちらを $(1, 0)$ に選んでも、物理は同じです）。2つ目の項が、揺れる外の場によるつながりで、$\Omega_R$（角振動数の単位）はその強さです。電子のスピンなら、$z$ 軸に沿った強い磁場（$(1, 0)$ が低いほうになるように、第19回とは逆の $-z$ の向き）と、$x$ の向きに揺れる弱い磁場をかけた場合に当たります。

$H$ が時間で変わるので、$e^{-iHt/\hbar}$ を1回で使うことはできません。そこで、短い時間 $\Delta t$ の間は $H$ が一定だとみなし、$e^{-iH\Delta t/\hbar}$ を次々に掛けて進めます（$H$ はその短い時間の真ん中の値を使います）。

```python
def evolve(H_func, psi0, t_end, dt):
    """H/ħ = H_func(t) [rad/ns] のもとで、psi0 から t_end [ns] まで、dt ごとに e^{-iHdt/ħ} を掛けて進める。
    時刻の列と、各時刻の状態を返す"""
    n_step = int(round(t_end / dt))
    psi = psi0.astype(complex)
    states = [psi]
    for k in range(n_step):
        psi = expm(-1j * H_func((k + 0.5) * dt) * dt) @ psi    # 短い時間の真ん中の H を使う
        states.append(psi)
    return np.arange(n_step + 1) * dt, np.array(states)

w0 = 2 * np.pi * 1.0                               # 2つの段の差の角振動数 ω0 [rad/ns]（振動数 1 GHz）
W_R = 2 * np.pi * 0.05                             # つながりの強さ Ω_R [rad/ns]（50 MHz。ω0 の 1/20）

def H_drive(w):
    """揺さぶる角振動数 w [rad/ns] のときの H(t)/ħ を返す関数を作る"""
    return lambda t: -w0 / 2 * sz + W_R * np.cos(w * t) * sx
```

時間は ns、角振動数は rad/ns で測ります。ここでは計算が重くならないように $\omega_0/2\pi = 1$ GHz、$\Omega_R/2\pi = 50$ MHz という値を選びました（実物の量子ビットの値は後の実例で見ます）。

### 結果だけ使う：回転波近似

この問題は、**$\Omega_R$ と、揺さぶる振動数のずれ $\delta = \omega - \omega_0$ が、$\omega_0$ よりずっと小さいとき**、よい近似で解けて、

$$
P_1(t) = \frac{\Omega_R^2}{\Omega_R^2 + \delta^2}\,\sin^2\!\left(\frac{\sqrt{\Omega_R^2 + \delta^2}}{2}\,t\right)
$$

になります。導き方は、2つの状態の位相の回り方に合わせて「回りながら見る」と、ゆっくり変わる項と、$2\omega$ ほどの速さで揺れる項に分かれ、速く揺れる項は平均すると効かないので捨てる、というものです（$\cos\omega t$ は、逆向きに回る2つの回転 $e^{i\omega t}$ と $e^{-i\omega t}$ の和です。回りながら見ると、片方は一緒に回るので止まって見え、もう片方は逆に回るので $2\omega$ ほどで速く回って見えます）（**回転波近似**。この教材では結果だけ使います）。この $P_1(t)$ の行き来を、1930 年代に原子や分子の流れに電波を当てる実験と理論を進めたラビにちなんで、**ラビ振動** と呼びます。

前の節の式と見比べてください。$2J/\hbar$ を $\Omega_R$ に、$\Delta/\hbar$ を $\delta$ に置きかえると、まったく同じ形です。**揺さぶりの振動数のずれ $\delta$ が、左右のエネルギーのずれ $\Delta$ の役をし、揺さぶりの強さ $\Omega_R$ が、つながり $J$ の役をする** のです。共鳴（$\delta = 0$）なら、どれだけ段が離れていても、上の状態に移りきります。

### 刻みを変えると

まず、共鳴（$\omega = \omega_0$）で、上の式では $P_1 = 1$ になるはずの時刻 $t = \pi/\Omega_R$（= 10 ns）での $P_1$ を、刻み $\Delta t$ を変えて計算します。

```python
t_pi = np.pi / W_R                                 # 共鳴で移りきる時刻 π/Ω_R [ns]
print(f"π/Ω_R = {t_pi:.2f} ns（揺れの周期 2π/ω0 = {2 * np.pi / w0:.2f} ns の {t_pi / (2 * np.pi / w0):.0f} 倍）")
for dt in [0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002]:
    _, states = evolve(H_drive(w0), ket0, t_pi, dt)
    print(f"Δt = {dt:5.3f} ns（ω0Δt = {w0 * dt:5.3f}）：P1(π/Ω_R) = {abs(states[-1, 1])**2:.5f}")
```

$\Delta t$ が揺れの周期（1 ns）の 1/5 もあると、答えは 0.990 と 1 % ほどずれます。$\Delta t$ を半分にするとずれは十数分の1になり、$\omega_0\Delta t$ が 0.3 ほどより小さくなると、小数第4位まで変わらなくなります。この回では、余裕をみて $\Delta t = 0.01$ ns を使います。刻みをいくら細かくしても 1 ちょうどにはならず、0.9998 ほどに落ち着くのは、計算の誤差ではなく、回転波近似で捨てた項が少し効いているからです（$\Omega_R/\omega_0 = 1/20$ なので、その効き目は小さいのです）。

### 共鳴と、ずれ

共鳴と、ずれ $\delta = \Omega_R$、$2\Omega_R$ のときの $P_1(t)$ を、数値の計算と回転波近似の式で比べます。

```python
dt = 0.01                                          # 刻み [ns]
t_end = 40.0                                       # [ns]
fig, ax = plt.subplots(figsize=(9, 4.2))
for k, (d_ratio, color) in enumerate([(0, "C0"), (1, "C1"), (2, "C2")]):
    delta = d_ratio * W_R                          # ずれ δ = ω - ω0 [rad/ns]
    tt, states = evolve(H_drive(w0 + delta), ket0, t_end, dt)
    P1_num = abs(states[:, 1])**2
    W = np.sqrt(W_R**2 + delta**2)
    P1_rwa = W_R**2 / W**2 * np.sin(W * tt / 2)**2
    ax.plot(tt, P1_num, color=color, lw=1, label=f"δ = {d_ratio} Ω_R（数値）")
    ax.plot(tt, P1_rwa, "k--", lw=1, label="回転波近似の式" if k == 0 else None)
ax.set_xlabel("時間 t [ns]")
ax.set_ylabel("上の状態 |1> に見つかる確率（単位なし）")
ax.set_title(f"ラビ振動（ω0/2π = 1 GHz、Ω_R/2π = 50 MHz）")
ax.set_ylim(-0.02, 1.25)
ax.legend(loc="upper center", ncol=4, fontsize=9)
ax.grid(True)
plt.show()
```

- 共鳴（青）では、確率は 0 と 1 の間を周期 $2\pi/\Omega_R = 20$ ns で行き来します
- ずれがあると（橙・緑）、行き来は不完全で速くなります。前の節のアンモニアの図とそっくりです
- 数値の線には、ごく小さなさざ波が乗っていますが、全体として回転波近似の式（破線）とよく合います。さざ波は、捨てた速く揺れる項の名残りです

どれくらいずれると行き来しなくなるかを、ずれ $\delta$ を変えて、移る確率の最大を調べます。

```python
deltas = np.linspace(-6, 6, 241) * W_R             # ずれ [rad/ns]
P_max_rwa = W_R**2 / (W_R**2 + deltas**2)          # 回転波近似の式での最大
d_check = np.array([-4, -2, -1, -0.5, 0, 0.5, 1, 2, 4]) * W_R
P_max_num = []
for d in d_check:
    _, states = evolve(H_drive(w0 + d), ket0, 25.0, dt)    # 25 ns の間の最大を見る
    P_max_num.append(np.max(abs(states[:, 1])**2))

plt.figure(figsize=(7, 4))
plt.plot(deltas / (2 * np.pi) * 1e3, P_max_rwa, label=r"式 $\Omega_R^2/(\Omega_R^2 + \delta^2)$")
plt.plot(d_check / (2 * np.pi) * 1e3, P_max_num, "o", label="数値（25 ns の間の最大）")
plt.xlabel("揺さぶる振動数のずれ δ/2π [MHz]")
plt.ylabel("上の状態に移る確率の最大（単位なし）")
plt.title("共鳴の山：ずれが Ω_R ほどを超えると、移らなくなる")
plt.legend()
plt.grid(True)
plt.show()
```

ずれが $\Omega_R$ と同じ（$\delta/2\pi = 50$ MHz）で最大の確率は半分になり、$\Omega_R$ の数倍ずれると、ほとんど移りません。共鳴の山の幅は $\Omega_R$ ほどで、揺さぶりを弱くするほど、山は細く鋭くなります。逆に言うと、ねらった2つの段にだけ合う振動数で、弱く揺さぶれば、ほかの段の組には手を出さずにすみます。これが、多くの段をもつ原子などから「2つだけ」を選んで使えるわけの1つです。

共鳴でちょうど $t = \pi/\Omega_R$ だけ揺さぶると、$|0\rangle$ は $|1\rangle$ に移りきります。これを **π パルス** と呼びます（パルスは、短い間だけ当てる電波や光のことです）。半分の $t = \pi/(2\Omega_R)$ だと、$|0\rangle$ と $|1\rangle$ が半々の重ね合わせになり、**π/2 パルス** と呼びます。量子ビットを操作するときの基本の道具です。

ただし、この模型には、まわりとのやり取りが入っていません。実物では、行き来は何回か繰り返すうちにそろわなくなり、見えなくなっていきます（第1部 第15回の実例の、結合量子井戸と同じです）。

### やってみよう

`W_R` を `2 * np.pi * 0.2`（$\Omega_R$ を $\omega_0$ の 1/5）に大きくして、1つ目の図をもう一度描いてみましょう。数値と回転波近似の式のずれはどうなるでしょうか。（$\Omega_R \ll \omega_0$ という条件が崩れていくので、ずれが目立ってきます。試した後は `2 * np.pi * 0.05` に戻してください。）

## ブロッホ球：状態を球の上の点で描く

### 2成分の状態は、2つの角で決まる

2成分の状態 $(a, b)$ は、複素数2つ、つまり実数4つでできています。ところが、

- 長さが 1（$|a|^2 + |b|^2 = 1$）なので、1つ減る
- 全体に掛かる位相 $e^{i\gamma}$ は測れない（第1部 第13回）ので、もう1つ減る

ので、意味のある数は **2つ** だけです。そこで、どんな状態も（全体の位相を除いて）

$$
|\psi\rangle = \cos\frac{\theta}{2}\,|0\rangle + e^{i\phi}\sin\frac{\theta}{2}\,|1\rangle \qquad (0 \le \theta \le \pi,\ 0 \le \phi < 2\pi)
$$

と書けます（$a$ が正の実数になるように全体の位相を選びました）。$\theta$ は $|0\rangle$ と $|1\rangle$ の混ざり方、$\phi$ は2つの成分の **相対的な位相** です。

この $\theta$ と $\phi$ を、第16回「3次元の運動：立体の箱と、球のまわりの運動（数学：球座標）」の球座標の角と見て、半径 1 の球の上の点

$$
\vec r = (\sin\theta\cos\phi,\ \sin\theta\sin\phi,\ \cos\theta)
$$

で状態を表します。この球を **ブロッホ球**（核磁気共鳴を研究したブロッホにちなむ名前）、$\vec r$ を **ブロッホベクトル** と呼びます。北極（$\theta = 0$）が $|0\rangle$、南極（$\theta = \pi$）が $|1\rangle$、赤道の上が $|0\rangle$ と $|1\rangle$ を半々で重ねた状態です。

これは、第19回の「向き $\vec n$ の上向きの状態 $(\cos(\theta/2), e^{i\phi}\sin(\theta/2))$」と同じ式です。スピンでは、ブロッホベクトルは、**スピンの平均の向きそのもの** です。実際、

$$
\vec r = (\langle\sigma_x\rangle, \langle\sigma_y\rangle, \langle\sigma_z\rangle)
$$

が成り立ちます（$\langle\sigma_k\rangle = \langle\psi|\sigma_k|\psi\rangle$。スピンなら $\langle\vec S\rangle = \frac{\hbar}{2}\vec r$）。スピン以外の系では、ブロッホ球の向きは空間の向きではなく、状態を描くための **抽象的な球** です。

角が半分の $\theta/2$ になっていることに注意します。そのため、**直交する2つの状態は、球の上で正反対の点** になります（$|0\rangle$ と $|1\rangle$ は北極と南極）。$|0\rangle$ が見つかる確率は $\cos^2(\theta/2) = (1 + \cos\theta)/2 = (1 + r_z)/2$ で、点の高さ $r_z$ だけで決まります。

```python
def bloch(psi):
    """状態 psi のブロッホベクトル (<σx>, <σy>, <σz>)"""
    psi = psi / np.linalg.norm(psi)
    return np.array([np.vdot(psi, s @ psi).real for s in (sx, sy, sz)])

def ket_angles(theta, phi):
    """ブロッホ球の角 θ, φ [rad] の状態 (cos(θ/2), e^{iφ} sin(θ/2))"""
    return np.array([np.cos(theta / 2), np.exp(1j * phi) * np.sin(theta / 2)])

named = {
    "|0>": ket0,
    "|1>": ket1,
    "|+> = (|0>+|1>)/√2": (ket0 + ket1) / np.sqrt(2),
    "|-> = (|0>-|1>)/√2": (ket0 - ket1) / np.sqrt(2),
    "|+i> = (|0>+i|1>)/√2": (ket0 + 1j * ket1) / np.sqrt(2),
    "θ = 60°, φ = 45°": ket_angles(np.radians(60), np.radians(45)),
}
for name, psi in named.items():
    print(f"{name:24s}：ブロッホベクトル {bloch(psi)}")
print("全体に e^{0.7i} を掛けても同じか →", np.allclose(bloch(np.exp(0.7j) * named["θ = 60°, φ = 45°"]),
                                           bloch(named["θ = 60°, φ = 45°"])))
```

ブロッホ球を描く関数を作り、これらの点を描きます。

```python
def draw_sphere(ax, title=""):
    """ブロッホ球の枠と軸を描く"""
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 25), np.linspace(0, np.pi, 13))
    ax.plot_wireframe(np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v), color="lightgray", lw=0.4)
    for vec, lab in [((1, 0, 0), "x"), ((0, 1, 0), "y"), ((0, 0, 1), "|0>"), ((0, 0, -1), "|1>")]:
        ax.plot([0, vec[0]], [0, vec[1]], [0, vec[2]], color="gray", lw=0.8)
        ax.text(1.2 * vec[0], 1.2 * vec[1], 1.2 * vec[2], lab, fontsize=10)
    ax.set_box_aspect([1, 1, 1])
    ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_zlim(-1, 1)
    ax.set_xlabel("r_x"); ax.set_ylabel("r_y"); ax.set_zlabel("r_z")
    ax.set_title(title)

fig = plt.figure(figsize=(6.5, 6.5))
ax = fig.add_subplot(projection="3d")
draw_sphere(ax, "ブロッホ球の上の状態")
for k, (name, psi) in enumerate(named.items()):
    r = bloch(psi)
    ax.scatter(*r, s=50, color=f"C{k}", label=name)
ax.legend(loc="upper left", fontsize=8)
plt.show()
```

$|+\rangle$ と $|-\rangle$ は $x$ 軸の両端、$|+i\rangle$ は $y$ 軸の上にあります。$|+\rangle$ と $|+i\rangle$ は、どちらも $|0\rangle$ と $|1\rangle$ を半々に重ねた状態ですが、相対的な位相 $\phi$ が違い（$0$ と $90°$）、球の上では別の点です。

**光の偏光では**：第1部 第13回の書き方で、横 $|H\rangle$ を $|0\rangle$、縦 $|V\rangle$ を $|1\rangle$ とすると、角 $\alpha$ の向きの偏光 $\cos\alpha\,|H\rangle + \sin\alpha\,|V\rangle$ は、$\theta = 2\alpha$、$\phi = 0$ の点です。横と縦（向きの差 $90°$）は北極と南極、$45°$ と $135°$ の偏光は $x$ 軸の両端に来ます。第1部 第13回の BB84 で使った「縦横の組」と「斜めの組」は、球の上では $z$ 軸と $x$ 軸の両端の組です。$y$ 軸の両端は、$(|H\rangle \pm i|V\rangle)/\sqrt2$ で、**円偏光**（電場の向きが回りながら進む光）に当たります。偏光の世界では、この球を **ポアンカレ球** と呼びます。

### 時間の変化は、球の上の回転

$H = a_0I + \vec a\cdot\vec\sigma$ のもとで、ブロッホベクトルはどう動くでしょうか。第19回で、$z$ の向きの磁場の中のスピンの平均の向きが、$z$ 軸のまわりを首を振るように回りました（ラーモアの歳差）。$H$ は「向き $\vec a$ の磁場の中のスピン」と同じ形なので、**ブロッホベクトルは、$\vec a$ の向きの軸のまわりを、角振動数 $2|\vec a|/\hbar$ で回ります**（2つの固有値の差 $2|\vec a|$ を $\hbar$ で割ったもの。第19回の $\omega$ と同じです）。

これで、前の2つの節の結果が、絵で分かります。

- 二重井戸：$\vec a = (-J, 0, \Delta/2)$。$\Delta = 0$ なら軸は $x$ 軸で、北極 $|0\rangle$ から出た点は、$y$–$z$ の面の大きな円を回って南極 $|1\rangle$ に届く。$\Delta \ne 0$ だと軸が $z$ の側に傾くので、円は小さくなり、南極まで届かない
- ラビ振動：2つの状態の位相の回り方に合わせて回りながら見ると（回転波近似）、$H/\hbar$ は $\frac{\delta}{2}\sigma_z + \frac{\Omega_R}{2}\sigma_x$ の形になる。共鳴なら軸は $x$ 軸で、南極まで届く

実際に描きます。左は、ふつうの見方（止まって見る）での共鳴のラビ振動です。右は、回りながら見たときの、共鳴とずれ $\delta = \Omega_R$ の場合です（回転波近似の式で計算します）。

```python
# 左：ふつうの見方での、共鳴のラビ振動（上の evolve の数値の計算）
tt, states_lab = evolve(H_drive(w0), ket0, t_pi, dt)
r_lab = np.array([bloch(s) for s in states_lab])

# 右：回りながら見たとき（回転波近似の H/ħ = (δ/2)σz + (Ω_R/2)σx は時間によらない）
def path_rot(delta, t_end, n=300):
    Hw = delta / 2 * sz + W_R / 2 * sx
    return np.array([bloch(expm(-1j * Hw * t) @ ket0) for t in np.linspace(0, t_end, n)])

fig = plt.figure(figsize=(13, 6))
ax1 = fig.add_subplot(1, 2, 1, projection="3d")
draw_sphere(ax1, "止まって見ると：回りながら北極から南極へ（共鳴、0〜π/Ω_R）")
ax1.plot(*r_lab.T, color="C0", lw=1)
ax2 = fig.add_subplot(1, 2, 2, projection="3d")
draw_sphere(ax2, "回りながら見ると（回転波近似）")
ax2.plot(*path_rot(0, 2 * np.pi / W_R).T, color="C0", lw=2, label="共鳴 δ = 0")
ax2.plot(*path_rot(W_R, 2 * np.pi / W_R).T, color="C1", lw=2, label="ずれ δ = Ω_R")
ax2.legend(loc="upper left")
plt.tight_layout()
plt.show()
```

止まって見ると、点は $z$ 軸のまわりを速く（1 GHz で）回りながら、少しずつ南に下りていき、らせんを描きます。2つの段の差による位相の回転（第19回の首振り）に、揺さぶりによる傾きが重なっているのです。回りながら見ると、速い回転が消えて、共鳴では北極から南極までの大きな円、ずれがあると傾いた軸のまわりの小さな円になります。小さな円のいちばん低い点の高さ $r_z$ から、移る確率の最大 $(1 - r_z)/2 = \Omega_R^2/(\Omega_R^2 + \delta^2)$ が読めます。

### やってみよう

右の図に、ずれ $\delta = 3\Omega_R$ の線（`path_rot(3 * W_R, 2 * np.pi / W_R)`）を足してみましょう。円はどこまで小さくなるでしょうか。

## 量子ビット

ふつうのコンピュータは、情報を **ビット**（0 か 1 のどちらか）で扱います。電圧が高いか低いか、磁石の向きが上か下か、などです。

2つの状態の量子系を、0 と 1 の代わりに使ったものを **量子ビット**（英語で qubit）と呼びます。$|0\rangle$ と $|1\rangle$ が、ビットの 0 と 1 に当たります。違いは、量子ビットは $|0\rangle$ と $|1\rangle$ の **重ね合わせ**、つまりブロッホ球の上のどの点の状態にもなれることです。

ここで、よくある誤解に気をつけます。

- 「量子ビットは 0 と 1 を同時にもつので、無限の情報が入る」は言い過ぎです。状態を表す角 $\theta$、$\phi$ は連続の値をとりますが、**測ると、出るのは 0 か 1 のどちらか1つ** で、状態は測った結果の $|0\rangle$ か $|1\rangle$ になります（第1部 第13回の射影）。1つの量子ビットを測って取り出せる情報は、どんな測り方を工夫しても、ふつうの1ビットを超えないことが証明されています（ホレボの限界、1973 年）
- 量子ビットの力は、1つだけでは出てきません。重ね合わせの位相（$\phi$）を使った干渉と、2つ以上の量子ビットの「量子もつれ」を組み合わせたときに、ふつうのコンピュータでは時間のかかる一部の計算が速くなる、と考えられています。これは第21回「離れていてもつながる状態（量子もつれ）と量子コンピュータの入り口」で扱います

この回では、1つの量子ビットで、状態を変える操作（ゲート）と、測ることを見ます。

## ゲート：行列を掛けると、ブロッホ球の上で回る

### よく使うゲート

量子ビットの状態を変える操作を **ゲート**（門）と呼びます。量子力学の時間の変化は $e^{-iHt/\hbar}$ を掛けることで、この行列は長さを変えない（**ユニタリ** な）行列です（第19回）。ゲートも、ユニタリな $2\times2$ の行列を掛けることです。実物の装置では、前の節のパルス（π パルスなど）を、必要な時間だけ当てて作ります。よく使うものは次のとおりです。

$$
X = \begin{pmatrix} 0 & 1 \\ 1 & 0 \end{pmatrix},\quad
Z = \begin{pmatrix} 1 & 0 \\ 0 & -1 \end{pmatrix},\quad
H = \frac{1}{\sqrt2}\begin{pmatrix} 1 & 1 \\ 1 & -1 \end{pmatrix},\quad
S = \begin{pmatrix} 1 & 0 \\ 0 & i \end{pmatrix},\quad
P(\varphi) = \begin{pmatrix} 1 & 0 \\ 0 & e^{i\varphi} \end{pmatrix}
$$

- $X$：$|0\rangle$ と $|1\rangle$ を入れかえる（ふつうのビットの NOT、「0 と 1 を反転する」）。パウリ行列 $\sigma_x$ そのもの
- $Z$：$|1\rangle$ の成分の符号だけを変える。パウリ行列 $\sigma_z$ そのもの
- $H$：**アダマールゲート**。$|0\rangle$ を $|+\rangle = (|0\rangle + |1\rangle)/\sqrt2$ に、$|1\rangle$ を $|-\rangle$ にする（ハミルトニアンの $H$ とは別のものです。コードでは `Had` と書きます）
- $S$、$P(\varphi)$：**位相ゲート**。$|1\rangle$ の成分にだけ位相 $e^{i\varphi}$ を掛ける（$S = P(90°)$、$Z = P(180°)$）。ここの $\varphi$ は、ブロッホ球の角 $\phi$ を回す量です

$X$ と $Z$ は、パウリ行列なのでエルミートでもあり（測れる量としても使えます）、ユニタリでもあります。

```python
X, Z = sx, sz
Had = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)   # アダマールゲート
S = np.diag([1, 1j])                                            # 位相ゲート S
def P_gate(varphi):
    """位相ゲート P(φ)：|1> の成分に e^{iφ} を掛ける"""
    return np.diag([1, np.exp(1j * varphi)])

gates = {"X": X, "Z": Z, "H": Had, "S": S}
for name, G in gates.items():
    print(f"{name}：ユニタリか（G†G = I）→ {np.allclose(G.conj().T @ G, I2)}")
print()
start_states = {"|0>": ket0, "|+>": (ket0 + ket1) / np.sqrt(2), "|+i>": (ket0 + 1j * ket1) / np.sqrt(2)}
for name, G in gates.items():
    line = "  ".join(f"{s}{bloch(psi)} → {bloch(G @ psi)}" for s, psi in start_states.items())
    print(f"{name}：{line}")
```

表の読み方：例えば $X$ の行は、$|0\rangle$（北極 $(0, 0, 1)$）が南極に、$|+\rangle$（$x$ 軸の上）はそのまま、$|+i\rangle$（$+y$）が $-y$ に移ったことを示します。これは、**$x$ 軸のまわりに $180°$ 回した** 動きです。ほかのゲートも同じように読むと、

- $X$：$x$ 軸のまわりに $180°$
- $Z$：$z$ 軸のまわりに $180°$（$|0\rangle$ はそのまま、$|+\rangle$ は $|-\rangle$ に）
- $H$：$x$ 軸と $z$ 軸の真ん中の向き $(1, 0, 1)/\sqrt2$ のまわりに $180°$（$z$ 軸と $x$ 軸が入れかわり、$y$ は逆向きに）
- $S$：$z$ 軸のまわりに $90°$（$+x$ が $+y$ に）

です。

### どのゲートも、ある軸のまわりの回転

前の節で、$H = \vec a\cdot\vec\sigma$ による時間の変化は、ブロッホ球の上の $\vec a$ のまわりの回転でした。そこで、向き $\vec n$ のまわりに角 $\alpha$ だけ回す行列を

$$
R_{\vec n}(\alpha) = e^{-i\alpha\,(\vec n\cdot\vec\sigma)/2}
$$

と決めます（$\vec n\cdot\vec\sigma$ を「磁場の向き」とした時間の変化で、ちょうど角 $\alpha$ だけ首を振らせたものです）。上のゲートは、全体の位相を除いて、この回転と同じになるはずです。全体の位相は測れないので、「全体の位相を除いて等しい」かどうかを確かめる関数を作ります。

```python
def R(n, alpha):
    """ブロッホ球の上で、向き n のまわりに角 alpha [rad] だけ回す行列 exp(-i α n·σ/2)"""
    n = np.asarray(n, dtype=float) / np.linalg.norm(n)
    return expm(-1j * alpha / 2 * (n[0] * sx + n[1] * sy + n[2] * sz))

def same_up_to_phase(A, B):
    """2つのユニタリ行列が、全体の位相を除いて等しいか（|Tr(A†B)| = 2 か）"""
    return np.isclose(abs(np.trace(A.conj().T @ B)), 2)

print("X ≒ x 軸のまわりに 180°        →", same_up_to_phase(X, R([1, 0, 0], np.pi)))
print("Z ≒ z 軸のまわりに 180°        →", same_up_to_phase(Z, R([0, 0, 1], np.pi)))
print("H ≒ (x+z)/√2 のまわりに 180°   →", same_up_to_phase(Had, R([1, 0, 1], np.pi)))
print("S ≒ z 軸のまわりに 90°         →", same_up_to_phase(S, R([0, 0, 1], np.pi / 2)))
print("P(φ) ≒ z 軸のまわりに φ（φ=30°）→", same_up_to_phase(P_gate(np.radians(30)), R([0, 0, 1], np.radians(30))))
print("X と R_x(180°) の比 =", np.round((R([1, 0, 0], np.pi) @ np.linalg.inv(X))[0, 0], 4), "（全体の位相 -i）")
```

どれも、全体の位相を除いて回転と同じです。前の節の π パルス（回りながら見て $x$ 軸のまわりに $180°$）は、全体の位相を除いて $X$ ゲートで、π/2 パルスは $x$ 軸のまわりの $90°$ です。$H$ ゲートは、$|0\rangle$ を赤道に移す点では π/2 パルスと似ていますが、回す軸と角が違うので、別のゲートです（例題3）。

$H$ ゲートを「軸 $(1, 0, 1)/\sqrt2$ のまわりの回転」として少しずつ回し、いくつかの状態が球の上をどう動くかを描きます。

```python
fig = plt.figure(figsize=(6.5, 6.5))
ax = fig.add_subplot(projection="3d")
draw_sphere(ax, "H ゲート：軸 (x+z)/√2 のまわりに 180° 回す")
ax.plot([-0.71, 0.71], [0, 0], [-0.71, 0.71], "k--", lw=1)      # 回転の軸
alphas = np.linspace(0, np.pi, 60)
for k, (name, psi) in enumerate([("|0>", ket0), ("|+i>", start_states["|+i>"]),
                                 ("θ = 60°, φ = 45°", named["θ = 60°, φ = 45°"])]):
    path = np.array([bloch(R([1, 0, 1], al) @ psi) for al in alphas])
    ax.plot(*path.T, color=f"C{k}", lw=2, label=f"{name} から")
    ax.scatter(*path[-1], color=f"C{k}", s=40)
    print(f"{name}：H を掛けた後 {bloch(Had @ psi)}、回転の終わり {path[-1]}")
ax.legend(loc="upper left", fontsize=9)
plt.show()
```

$|0\rangle$ は北極から $x$ 軸（$|+\rangle$）へ、$|+i\rangle$ は $+y$ から $-y$ へ、軸のまわりの半円を描いて移ります。

ゲートを続けて掛けるときは、行列の積の順番に気をつけます。「先に $A$、次に $B$」は $BA|\psi\rangle$ で、右から順に掛かります。例えば $HZH = X$（$H$ で $z$ と $x$ を入れかえてから $z$ のまわりに回し、また入れかえると、$x$ のまわりに回したのと同じ）や、$HH = I$ が成り立ちます。

```python
print("H Z H = X か →", np.allclose(Had @ Z @ Had, X))
print("H H = I か   →", np.allclose(Had @ Had, I2))
print("S S = Z か   →", np.allclose(S @ S, Z))
print("X Z = Z X か →", np.allclose(X @ Z, Z @ X), "（順番を変えると結果が変わる）")
```

### やってみよう

$|0\rangle$ に、$H$、$P(\varphi)$、$H$ をこの順に掛けた状態で、$|0\rangle$ が見つかる確率を、$\varphi = 0°, 45°, 90°, 135°, 180°$ で計算しましょう（コードでは `Had @ P_gate(phi) @ Had @ ket0`）。確率は $\cos^2(\varphi/2)$ になるはずです。相対的な位相 $\varphi$ が、2回目の $H$ で「干渉」として確率に表れる、二重スリットのしまと同じ仕組みです（第1部 第13回の「相対的な位相は干渉として測れる」）。

## 測る：確率と、回数を増やしたときの割合

### 1回1回は 0 か 1、割合は確率に近づく

量子ビットを「0 か 1 か」で測る（$\sigma_z$ を測る）と、ボルンの規則から、0 が確率 $|a|^2 = \cos^2(\theta/2)$、1 が確率 $|b|^2 = \sin^2(\theta/2)$ で出ます。測った後の状態は、出た値の $|0\rangle$ か $|1\rangle$ です（第1部 第13回の射影。記録が残る、理想的な測り方の場合）。

1回測っただけでは、0 か 1 かの1つしか分かりません。確率を知るには、**同じ状態を何個も用意して、1個ずつ測る** ことになります（測った後の状態は変わってしまうので、1個を何度も測り直しても、確率は分かりません）。量子コンピュータで「何千回も実行して、結果を数える」のはこのためです。

$\theta = 60°$、$\phi = 30°$ の状態（0 の確率 $\cos^2 30° = 0.75$）を $N$ 回測ったとき、0 が出た割合が $N$ とともにどう近づくかを、乱数でまねます。1回の測定は、0 から 1 の一様な乱数が確率 $p_0$ より小さければ 0、と決めます。

```python
rng = np.random.default_rng(0)                     # 乱数を固定する
psi_m = ket_angles(np.radians(60), np.radians(30))
p0 = abs(psi_m[0])**2                              # 0 が出る確率（ボルンの規則）
N_max = 100000
outcome0 = rng.random(N_max) < p0                  # True なら 0 が出た
N = np.arange(1, N_max + 1)
frac0 = np.cumsum(outcome0) / N                    # はじめの N 回での、0 の割合

plt.figure(figsize=(8, 4.2))
plt.semilogx(N, frac0, lw=1, label="0 が出た割合（まね）")
plt.axhline(p0, color="k", ls="--", lw=1, label=f"確率 p0 = {p0:.2f}")
sd = np.sqrt(p0 * (1 - p0) / N)                    # 割合のばらつきの目安（標準偏差）
plt.fill_between(N, p0 - sd, p0 + sd, color="gray", alpha=0.3, label=r"$p_0 \pm \sqrt{p_0(1-p_0)/N}$")
plt.ylim(0.4, 1.0)
plt.xlabel("測った回数 N")
plt.ylabel("0 が出た割合（単位なし）")
plt.title("θ = 60° の量子ビットを N 回測る")
plt.legend()
plt.grid(True, which="both", alpha=0.3)
plt.show()
for n in [10, 100, 1000, 10000, 100000]:
    print(f"N = {n:6d}：割合 {frac0[n - 1]:.4f}、確率とのずれ {frac0[n - 1] - p0:+.4f}、目安 ±{np.sqrt(p0 * (1 - p0) / n):.4f}")
```

割合は確率 0.75 のまわりでふらつきながら近づき、ずれはおよそ $\sqrt{p_0(1 - p_0)/N}$ の大きさです（コインを投げて表の割合を数えるときと同じ、二項分布のばらつき。第1部 第5回「波動関数と確率（数学：確率の平均とばらつき）」のばらつきの考え方です）。ずれは $1/\sqrt N$ に比例するので、**ずれを 10 分の 1 にするには、100 倍の回数** が要ります。1000 回で小数第2位、10 万回でやっと小数第3位が分かるくらいです。

### $z$ で測るだけでは、$\phi$ は分からない

$0$ か $1$ かで測ったときの確率は $\cos^2(\theta/2)$ で、$\phi$ によりません。例えば $|+\rangle$（$\phi = 0$）と $|+i\rangle$（$\phi = 90°$）は、どちらも 0 と 1 が半々で、何回測っても区別できません。

$\phi$ を知るには、**測る前にゲートを掛けて、知りたい向きを $z$ 軸に回してから測ります**。$H$ は $x$ 軸と $z$ 軸を入れかえるので、$H$ を掛けてから $0/1$ で測れば、$x$ の向きの成分（$\sigma_x$）を測ったことになります。$|+\rangle$ と $|+i\rangle$ で試します。

```python
rng = np.random.default_rng(1)
n_shot = 2000
for name, psi in [("|+>", start_states["|+>"]), ("|+i>", start_states["|+i>"])]:
    p0_z = abs(psi[0])**2                          # そのまま 0/1 で測る
    p0_x = abs((Had @ psi)[0])**2                  # H を掛けてから 0/1 で測る
    f_z = np.mean(rng.random(n_shot) < p0_z)
    f_x = np.mean(rng.random(n_shot) < p0_x)
    print(f"{name}：そのまま測ると 0 の割合 {f_z:.3f}、H を掛けてから測ると 0 の割合 {f_x:.3f}")
```

そのまま測ると、どちらも半々で区別できません。$H$ を掛けてから測ると、$|+\rangle$ は必ず 0（$x$ 軸の正の向きの点が、北極に回ったため）、$|+i\rangle$ は半々で、区別できます。同じように、$y$ の向きを知るには、$S^\dagger$（$S$ の逆の回転）と $H$ を掛けてから測ります。3つの向きで何回も測れば、ブロッホベクトル、つまり状態を推し量れます（例題4）。

### やってみよう

上の `psi_m` の $\theta$ を $90°$（0 と 1 が半々）や $10°$ に変えて、グラフの灰色の帯の幅がどう変わるかを見ましょう。$p_0(1 - p_0)$ が最大になるのはどこでしょうか。

## 実例：実物の量子ビット

2つの状態として使えるものは、たくさんあります。ここでは、量子コンピュータの研究でよく使われるもののうち、2つだけを、確かな数とともに見ます（数は、どれもおおよその値で、装置によって違います）。

### 超伝導回路：冷やした電気回路の、2つのエネルギーの段

アルミニウムなどの超伝導体（電気抵抗が 0 になる物質）で作った、コイルとコンデンサのような小さな電気回路は、回路全体が1つの量子の振動のようにふるまい、エネルギーがとびとびの段になります。2つの段の差は、周波数にして数 GHz（よく使われるトランズモンと呼ばれる形で 3〜6 GHz ほど、典型は 5 GHz ほど。Krantz ら、Applied Physics Reviews 6, 021318 (2019) の解説）で、マイクロ波のパルスでラビ振動を起こしてゲートを作ります。

第1部 第10回「量子の振動（調和振動子）：エネルギーが等間隔に並ぶ」の調和振動子では、段が等間隔なので、下の2つの段に合う振動数で揺さぶると、同じ振動数で上の段へも次々に上がってしまい、「2つだけ」を取り出せません。そこで、**ジョセフソン接合** という部品を入れて、段の間隔を少しずつ違えてあります（上の段の間隔が、下の2つの間隔より 100〜300 MHz ほど、つまり数 % ほど狭い。同じ解説）。ラビ振動の節で見たとおり、共鳴の山の幅は $\Omega_R$ ほどなので、揺さぶりがその違いより十分弱ければ、下の2つだけを行き来させられます。

このような回路は、冷凍機で 0.01〜0.02 K（10〜20 mK）ほどまで冷やして使います（同じ解説）。なぜそこまで冷やすのかを計算します。熱の中では、上の段にいる割合はボルツマン因子 $e^{-\Delta E/(k_BT)}$ で決まります（第19回の MRI と同じ。教材6 第5回「エネルギーの分かれ方（ボルツマン分布）」。ここでは結果だけ使います）。

```python
f_q = 5e9                                          # 量子ビットの2つの段の差（例として 5 GHz）[Hz]
dE_q = h * f_q                                     # 段の差 ΔE = h f [J]
print(f"ΔE = hf = {dE_q:.3e} J、温度にすると ΔE/k_B = {dE_q / k_B:.3f} K")
for T in [300, 4.2, 0.1, 0.02, 0.01]:
    ratio = np.exp(-dE_q / (k_B * T))              # 上の段と下の段にいる数の比
    print(f"T = {T:6.2f} K：上の段/下の段 = e^(-ΔE/k_BT) = {ratio:.2e}")
```

5 GHz の段の差は、温度にすると約 0.24 K です。室温（300 K）や、液体ヘリウムの温度（4.2 K）では熱のエネルギーのほうがずっと大きく、2つの段にほぼ同じだけいるので、$|0\rangle$ から始めることができません。0.02 K まで冷やすと、熱で上の段にいる割合は $6\times10^{-6}$ ほど、0.01 K では $4\times10^{-11}$ ほどになり、ほとんど確実に $|0\rangle$ から始められます（熱の見積もりです。実際の装置では、熱以外の理由で上の段に残るものもあります）。

### イオン：真空の中に浮かせた1個の原子

電荷をもった原子（イオン）を、電場で真空の中に1個ずつ捕まえ、その2つのエネルギーの段を量子ビットにする方法もあります。例えば、イッテルビウムのイオン ${}^{171}\mathrm{Yb}^+$ では、原子核のスピンと電子のスピンの向きの組み合わせで分かれた2つの段（差は約 12.6 GHz のマイクロ波）を、カルシウムのイオン ${}^{40}\mathrm{Ca}^+$ では、波長 729 nm の光で結ばれる2つの段（上の段は約 1 秒ほど残る）を使います（Bruzewicz ら、Applied Physics Reviews 6, 021314 (2019) の解説）。原子は、どれも同じ種類なら全く同じなので、作った回路のように1個1個の性質がばらつくことがありません。イオンにもほかの段はたくさんありますが、ねらった2つの段にだけ合う振動数の電波や光を当てるので、2つだけとして扱えます。

```python
for name, f in [("超伝導回路（例）", 5e9), ("Yb+ イオン（約 12.6 GHz）", 12.6e9)]:
    print(f"{name}：振動数 {f / 1e9:.1f} GHz、波長 {const.c / f * 100:.1f} cm、ΔE/k_B = {h * f / k_B:.2f} K")
lam_Ca = 729e-9                                    # Ca+ の光の波長 [m]
f_Ca = const.c / lam_Ca
print(f"Ca+ イオン（729 nm の光）：振動数 {f_Ca / 1e12:.0f} THz、ΔE = {h * f_Ca / const.e:.2f} eV、ΔE/k_B = {h * f_Ca / k_B:.0f} K")
```

光で結ばれる段の差（約 1.7 eV、温度にすると約 2 万 K）は、マイクロ波の段（ケルビンの大きさ）よりずっと大きく、室温でも熱で上に上がることはまずありません。

ほかにも、光子の偏光（第1部 第13回の BB84 で使ったもの）、半導体の中に閉じこめた電子のスピン、ダイヤモンドの中の欠陥（窒素と空いた穴の組）の電子のスピン、中性の原子をレーザーの光で並べたものなど、さまざまなものが研究されています。どれも、この回の $2\times2$ の数学で書けることは同じで、違いは、2つの状態が **まわりとのやり取りでどれくらい長く乱されずに残るか**、ゲートや測定をどれくらい速く正確にできるか、たくさん並べやすいか、にあります。まわりとのやり取りで重ね合わせがくずれると、ブロッホベクトルは球の内側へ縮んでいきます（球の内側の点は、第1部 第13回で名前だけ出した混合状態です。この教材では深入りしません）。

## 例題

### 例題1

前の節「何もしなくても行き来する」の式 $P_1(t) = \dfrac{J^2}{J^2 + (\Delta/2)^2}\sin^2\!\left(\dfrac{\sqrt{J^2 + (\Delta/2)^2}}{\hbar}t\right)$ を使い、アンモニア分子（$2J = h\times24$ GHz）で、$\Delta = 0.5J$、$2J$、$5J$ のそれぞれについて、(1) もう一方の形に見つかる確率の最大、(2) それが初めて最大になる時刻 [ps] を求めましょう。`expm` での計算（上のコードの `ratio` を変える）とも比べてください。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。sin² の形の関数が初めて最大になるのは、sin の中身がいくつになったときですか。」

### 例題2

$|0\rangle$ から始めて、(a) $H$、$S$、$H$ をこの順に掛けた状態と、(b) $H$、$S$、$S$、$H$ をこの順に掛けた状態のそれぞれで、ブロッホベクトルと、0 が出る確率を求めましょう。さらに、それぞれを 1000 回測るまねをして、0 が出た割合と比べましょう。(b) がそうなる理由を、「$SS = Z$」と「$HZH = X$」を使って説明してください。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。ゲートを H、S、H の順に掛けるとき、行列の積はどの順に書けばよいですか。」

### 例題3

揺さぶりの強さを $\Omega_R/2\pi = 20$ MHz にします（`W_R` を変える）。(1) 共鳴の π パルスと π/2 パルスの長さ [ns] を求めましょう。(2) `evolve` を使って、$|0\rangle$ に共鳴の π/2 パルスを当てた後のブロッホベクトルを求め、赤道の上（$r_z \approx 0$）に来ていることを確かめましょう。$H$ ゲートを掛けた $|+\rangle$ と同じ点でしょうか（同じでなくても、赤道の上にあれば正しい π/2 パルスです）。(3) 振動数が $\delta = \Omega_R$ だけずれていると、π パルスの長さだけ当てた後に $|1\rangle$ に見つかる確率はいくつになるでしょうか。式と数値の両方で求めましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。ラビ振動の式で、共鳴のときに確率が初めて 1 になるのは、時刻がいくつのときですか。」

### 例題4

下の `psi_hidden` は、どこかの角 $\theta$、$\phi$ の状態です（中を見ずに答えを求めるつもりで進めましょう）。(1) そのまま、(2) $H$ を掛けてから、(3) $S^\dagger$（`S.conj().T`）と $H$ をこの順に掛けてから、それぞれ 3000 回ずつ 0/1 で測るまねをします。0 が出た割合 $f$ から $r = 2f - 1$ として、ブロッホベクトルの $z$、$x$、$y$ の成分を推し量り、$\theta$ と $\phi$ を求めましょう。最後に `bloch(psi_hidden)` と比べてください。

```python
psi_hidden = ket_angles(np.radians(110), np.radians(250))   # 測る側は中を知らないものとする
```

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。ブロッホベクトルの x, y, z 成分から、球座標の角 θ と φ を求めるには、どの関数を使えばよいですか。」

## この回のポイント

- 2つの状態の系（スピン、二重井戸、アンモニア分子、偏光など）は同じ数学で書け、どんな $2\times2$ のハミルトニアンも $a_0I + \vec a\cdot\vec\sigma$（向き $\vec a$ の磁場の中のスピンと同じ形）で、固有値は $a_0 \pm |\vec a|$。つながり $J$ とずれ $\Delta$ があると、行き来の確率の最大は $J^2/(J^2 + (\Delta/2)^2)$。離れた2つの段は、差に合う振動数で揺さぶると行き来する（ラビ振動。回転波近似では最大 $\Omega_R^2/(\Omega_R^2 + \delta^2)$）。「2つだけ」は多くの場合近似で、ほかの段が離れているときに使える
- 状態は全体の位相を除くと2つの角で決まり、ブロッホ球の上の点 $(\langle\sigma_x\rangle, \langle\sigma_y\rangle, \langle\sigma_z\rangle)$ で描ける。直交する状態は正反対の点。時間の変化もゲート（X・Z・H・S・位相）も、球の上のある軸のまわりの回転
- 量子ビットを測ると 0 か 1 のどちらかが出て、確率を知るには何回も用意して測る。割合のずれは $\sqrt{p(1-p)/N}$ ほど。$z$ だけでは $\phi$ は分からず、ゲートで回してから測る。実物の量子ビット（超伝導回路は 0.01〜0.02 K ほどに冷やす、イオンなど）は、ほかの段から離れた2つの段を選んで使う

## 解答

### 例題1の解答

```python
f_NH3 = 24e9                                       # [Hz]
J_w = np.pi * f_NH3 * 1e-12                        # J/ħ [rad/ps]
t_long = np.linspace(0, 40, 4001)                  # [ps]
for ratio in [0.5, 2, 5]:
    D_w = ratio * J_w
    W = np.sqrt(J_w**2 + (D_w / 2)**2)             # √(J² + (Δ/2)²)/ħ [rad/ps]
    P_max = J_w**2 / W**2
    t_first = np.pi / (2 * W)                      # sin(W t) が初めて 1 になる時刻 [ps]
    Hw = np.array([[D_w / 2, -J_w], [-J_w, -D_w / 2]])
    P_num = np.array([abs(np.vdot(ket1, expm(-1j * Hw * t) @ ket0))**2 for t in t_long])
    k = np.argmax(P_num[t_long <= 1.5 * t_first])  # 初めの山の位置
    print(f"Δ = {ratio} J：式で 最大 {P_max:.3f}、時刻 {t_first:.2f} ps ／ expm で 最大 {P_num[k]:.3f}、時刻 {t_long[k]:.2f} ps")
```

最大は $1/(1 + (\Delta/2J)^2)$ なので、$\Delta = 0.5J$ で約 0.94、$2J$ で 0.5、$5J$ で約 0.14 です。初めて最大になる時刻は $\pi\hbar/(2\sqrt{J^2 + (\Delta/2)^2})$ で、$\Delta = 0$ の約 20.8 ps から、それぞれ約 20.2 ps、14.7 ps、7.7 ps と短くなります。ずれが大きいほど、移る量は減り、行き来は速くなります。

### 例題2の解答

```python
rng = np.random.default_rng(2)
psi_a = Had @ S @ Had @ ket0                       # 先に H、次に S、最後に H（右から順に掛かる）
psi_b = Had @ S @ S @ Had @ ket0
for name, psi in [("(a) H, S, H", psi_a), ("(b) H, S, S, H", psi_b)]:
    p0 = abs(psi[0])**2
    f0 = np.mean(rng.random(1000) < p0)
    print(f"{name}：ブロッホベクトル {np.round(bloch(psi), 4)}、0 の確率 {p0:.3f}、1000 回のまねで {f0:.3f}")
```

(a) は、$H$ で $|0\rangle$ が $|+\rangle$（$+x$）に、$S$（$z$ のまわりに $90°$）で $|+i\rangle$（$+y$）に、$H$（$y$ を逆向きにする）で $-y$ に移ります。0 の確率は 1/2 で、まねでも 0.5 ほどです。(b) は、$SS = Z$ なので $HZH = X$ と同じで、$|0\rangle$ が $|1\rangle$ になり、0 の確率は 0 です。まねでも 0 は1回も出ません。

### 例題3の解答

```python
W_R = 2 * np.pi * 0.02                             # Ω_R [rad/ns]（20 MHz）
t_pi3, t_half3 = np.pi / W_R, np.pi / (2 * W_R)
print(f"(1) π パルス {t_pi3:.1f} ns、π/2 パルス {t_half3:.1f} ns")

_, st = evolve(H_drive(w0), ket0, t_half3, dt)     # H_drive は W_R をその時の値で使う
print(f"(2) π/2 パルスの後のブロッホベクトル {np.round(bloch(st[-1]), 3)}、H|0> は {np.round(bloch(Had @ ket0), 3)}")

delta3 = W_R
W3 = np.sqrt(W_R**2 + delta3**2)
P_formula = W_R**2 / W3**2 * np.sin(W3 * t_pi3 / 2)**2
_, st = evolve(H_drive(w0 + delta3), ket0, t_pi3, dt)
print(f"(3) ずれ δ = Ω_R で π パルスの長さ：式 {P_formula:.3f}、数値 {abs(st[-1, 1])**2:.3f}")
W_R = 2 * np.pi * 0.05                             # 元に戻しておく
```

(1) π パルスは $\pi/\Omega_R = 1/(2\times 20\ \mathrm{MHz}) = 25$ ns、π/2 パルスは 12.5 ns です。(2) π/2 パルスの後、$r_z$ はほぼ 0 で、点は赤道の上にあります。ただし、来た所は $+y$ の近くで、$H|0\rangle = |+\rangle$（$+x$）とは違う点です。回りながら見ると、$x$ 軸のまわりに $90°$ 回すので北極は $-y$ に移りますが、止まって見ている間にも、点は $z$ 軸のまわりを 1 GHz で回っているので（12.5 ns は 12.5 周期）、半周ずれた $+y$ に来たのです。赤道の上の位置の違いは、$z$ のまわりの回転（位相ゲート）で直せます。実際の装置では、この回る見方に合わせて、パルスの位相を管理します。(3) $W = \sqrt2\,\Omega_R$ なので、$P_1 = \frac12\sin^2(\pi/\sqrt2) \approx 0.32$ で、π パルスなのに3割ほどしか移りません。振動数を正しく合わせることが大切です。

### 例題4の解答

```python
rng = np.random.default_rng(3)
n4 = 3000
def frac0_after(U, psi, n, rng):
    """psi に U を掛けてから 0/1 で n 回測るまねをして、0 が出た割合を返す"""
    p0 = abs((U @ psi)[0])**2
    return np.mean(rng.random(n) < p0)

r_z = 2 * frac0_after(I2, psi_hidden, n4, rng) - 1
r_x = 2 * frac0_after(Had, psi_hidden, n4, rng) - 1
r_y = 2 * frac0_after(Had @ S.conj().T, psi_hidden, n4, rng) - 1   # 先に S†、次に H
theta_est = np.degrees(np.arccos(np.clip(r_z, -1, 1)))
phi_est = np.degrees(np.arctan2(r_y, r_x)) % 360
print(f"推し量ったブロッホベクトル ({r_x:+.3f}, {r_y:+.3f}, {r_z:+.3f})、θ ≈ {theta_est:.0f}°、φ ≈ {phi_est:.0f}°")
print("本当の値：", np.round(bloch(psi_hidden), 3))
```

0 が出る確率は $(1 + r)/2$ なので、割合 $f$ から $r = 2f - 1$ です。$H$ を掛けると $x$ の成分が、$S^\dagger$ と $H$ を掛けると $y$ の成分が $z$ に回されます（$S^\dagger$ は $z$ のまわりに $-90°$ で、$+y$ を $+x$ に移し、それを $H$ が $+z$ に移します）。$\theta = \arccos r_z$、$\phi$ は $r_x$ と $r_y$ から `np.arctan2(r_y, r_x)` で求めます。3000 回ずつでは各成分に 0.02 ほどのずれがあり、角は数度の精度で $\theta \approx 110°$、$\phi \approx 250°$ になります。精度を10倍にするには、回数を100倍にする必要があります。

次の回：第21回「離れていてもつながる状態（量子もつれ）と量子コンピュータの入り口」
