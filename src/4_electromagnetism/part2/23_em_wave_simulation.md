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

# 教材4「電磁気学」第2部 第23回　電磁波を動かして見る

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/4_electromagnetism/part2/23_em_wave_simulation.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

## この回でできるようになること

- ファラデーの法則とアンペール・マクスウェルの法則（2つの回転の式）から、電場と磁場を半刻みずらして交互に進める計算のやり方（FDTD 法、Yee の格子）の更新の式を出し、1次元で電磁波のパルスを走らせて、$\vec E$ と $\vec B$ が同じ位相で $|\vec B|=|\vec E|/c$ を保って進むことを確かめられる
- 刻みとクーラン数を変えて、答えの変わり方と安定に解ける条件を確かめ、金属の壁での反射（電場の向きが逆になる）と、ガラスのような誘電体の中で遅くなること（速さ $c/\sqrt{\varepsilon_r}$）を数値で見られる
- 2次元で、点の源から円く広がる波、2つの源の干渉、すき間を通る回折、電子レンジの庫内の熱いところを、自分で動かして見られる

## 先に済ませておく回

第22回「電磁波が生まれる：方程式から波動方程式を出す」（真空の平面波、$|\vec B|=|\vec E|/c$、差分とクーラン数）、第21回「マクスウェル方程式を各点の式に書き直す（微分の形）」（微分の形の4つの式）。

干渉と回折は、教材3 第13回「干渉と回折（2つのすき間を通る光）」でも扱っています（読んでいなくても進めます）。

```python
# 先頭のセル：グラフで日本語を使うための準備
!pip install -q matplotlib-fontja
```

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib_fontja  # 日本語をグラフに出すため
from matplotlib import animation
from IPython.display import HTML
import sympy as sp
from scipy import constants as const  # 物理定数（CODATA という国際的な推奨値）
from scipy import ndimage             # 画像を回す関数（電子レンジの回転台で使う）

eps0 = const.epsilon_0     # 真空の誘電率 [F/m]
mu0 = const.mu_0           # 真空の透磁率 [T m/A]
c = const.c                # 光の速さ [m/s]

# SymPy で使う座標と時刻の記号
x, y, z, t = sp.symbols("x y z t", real=True)
cs = sp.symbols("c", positive=True)   # SymPy の中で使う光の速さの記号


def curl(F):
    """ベクトル場 F = [Fx, Fy, Fz]（SymPy の式）の回転"""
    return [sp.simplify(sp.diff(F[2], y) - sp.diff(F[1], z)),
            sp.simplify(sp.diff(F[0], z) - sp.diff(F[2], x)),
            sp.simplify(sp.diff(F[1], x) - sp.diff(F[0], y))]
```

## 問い：方程式をそのまま時間で進めたら、波は見えるか

第22回では、マクスウェル方程式から磁場を消して波動方程式を出し、その解として平面波を調べました。答えが式で書ける、きれいな場合です。けれども、電子レンジの箱の中、スマホのまわり、建物の間を通る電波のように、壁や物があると、答えを式で書くのはほとんど無理です。

そこで、この回は別のやり方をとります。真空のマクスウェル方程式のうち、時間の変化を決めている2つの式

$$\frac{\partial\vec B}{\partial t}=-\nabla\times\vec E\quad\text{（ファラデーの法則）},\qquad \frac{\partial\vec E}{\partial t}=\frac{1}{\mu_0\varepsilon_0}\nabla\times\vec B\quad\text{（アンペール・マクスウェルの法則、電流のない所）}$$

を、そのままコンピュータで少しずつ進めます。「今の電場の渦から、少し後の磁場が決まる。その磁場の渦から、さらに少し後の電場が決まる」の繰り返しです。波動方程式は使いません。それでも波が出てくるなら、電磁波は本当にこの2つの式の「互いに渦を作り合う」働きから生まれている、ということが目で見えます。

この計算のやり方は **FDTD 法**（finite-difference time-domain、時間領域差分法）と呼ばれ、1966年にイー（K. S. Yee）が発表した格子の置き方（**Yee の格子**）がもとになっています。今でも、アンテナや電子レンジ、スマホの設計で広く使われています。

残りの2つの式（$\nabla\cdot\vec E=0$、$\nabla\cdot\vec B=0$）は、最初に満たしていれば、2つの回転の式で進めても満たされたままです（回転の発散は $0$、第20回「数学：湧き出しと渦（発散と回転）」）。あとで、2次元の計算でこれを確かめます。

## 1次元にする：回転の式が2本の式になる

まず、場が $x$ と $t$ だけで決まり、電場は $y$ の向き、磁場は $z$ の向きだけ、という場合を考えます（第22回の平面波と同じ向き）。

$$\vec E=E_y(x,t)\,\hat y,\qquad \vec B=B_z(x,t)\,\hat z$$

回転を計算すると、$\nabla\times\vec E=(\partial E_y/\partial x)\,\hat z$、$\nabla\times\vec B=-(\partial B_z/\partial x)\,\hat y$ です。SymPy で確かめます。

```python
Ey_f = sp.Function("E_y")(x, t)
Bz_f = sp.Function("B_z")(x, t)
print("∇×E =", curl([0, Ey_f, 0]))
print("∇×B =", curl([0, 0, Bz_f]))
```

これを2つの式に入れると、$\mu_0\varepsilon_0=1/c^2$ を使って

$$\frac{\partial B_z}{\partial t}=-\frac{\partial E_y}{\partial x},\qquad \frac{\partial E_y}{\partial t}=-c^2\frac{\partial B_z}{\partial x}$$

の2本になります。ここで、磁場に $c$ を掛けた $cB_z$ を使うと、係数がそろいます。

$$\frac{\partial (cB_z)}{\partial t}=-c\,\frac{\partial E_y}{\partial x},\qquad \frac{\partial E_y}{\partial t}=-c\,\frac{\partial (cB_z)}{\partial x}$$

$cB_z$ の単位は $(\mathrm{m/s})\cdot\mathrm T=(\mathrm{m/s})\cdot\mathrm{V\,s/m^2}=\mathrm{V/m}$ で、電場と同じです。この回のコードでは、磁場はいつも $cB$（単位 $\mathrm{V/m}$）で持ちます。テスラに直したいときは $c$ で割ります。電場も磁場も数がそろい、$|\vec B|=|\vec E|/c$ は「$cB$ と $E$ が同じ大きさ」と読めます。

第22回の、$+x$ に進む波 $E_y=f(x-ct)$、$cB_z=f(x-ct)$ が2本の式を満たすかも見ておきます。

```python
f = sp.Function("f")
Ey_w = f(x - cs * t)
cBz_w = f(x - cs * t)   # c B_z
print("ファラデー：∂(cB)/∂t + c ∂E/∂x =", sp.simplify(sp.diff(cBz_w, t) + cs * sp.diff(Ey_w, x)))
print("アンペール・マクスウェル：∂E/∂t + c ∂(cB)/∂x =", sp.simplify(sp.diff(Ey_w, t) + cs * sp.diff(cBz_w, x)))
```

どちらも $0$ です。この2本の式が、この回の計算のもとです。

## Yee の格子：電場と磁場を半刻みずらして交互に進める

2本の式を差分で近似します。工夫は、**電場と磁場を、場所も時刻も半刻みずつずらして置く**ことです。

- 電場 $E_y$：場所 $x_j=j\Delta x$、時刻 $t^n=n\Delta t$（$j,n$ は整数）
- 磁場 $cB_z$：場所 $x_{j+1/2}=(j+\tfrac12)\Delta x$、時刻 $t^{n+1/2}=(n+\tfrac12)\Delta t$

```text
時刻 →   E^n        cB^{n+1/2}        E^{n+1}        cB^{n+3/2}  ...
場所     ●    ○    ●    ○    ●         ● は E_y（x_j）、○ は cB_z（x_{j+1/2}）
         x_0  x_1/2 x_1 x_3/2 x_2
```

こう置くと、ファラデーの法則の右辺 $\partial E_y/\partial x$ を、磁場の点 $x_{j+1/2}$ のちょうど両側の電場の差 $(E_{j+1}-E_j)/\Delta x$ で近似でき、左辺の時間微分も、時刻 $t^n$ をはさむ磁場の差 $(cB^{n+1/2}-cB^{n-1/2})/\Delta t$ で近似できます。どちらも、知りたい点の**真ん中で取った差**（中心差分、第20回）なので、ずれは刻みの2乗に比例して小さくなります。アンペール・マクスウェルの法則も同じです。整理すると、更新の式は

$$cB_{j+1/2}^{n+1/2}=cB_{j+1/2}^{n-1/2}-S\left(E_{j+1}^{n}-E_{j}^{n}\right)$$

$$E_{j}^{n+1}=E_{j}^{n}-S\left(cB_{j+1/2}^{n+1/2}-cB_{j-1/2}^{n+1/2}\right),\qquad S=\frac{c\,\Delta t}{\Delta x}$$

です。$S$ は第22回と同じ**クーラン数**です。1回の刻みでは、

1. 今の電場の「隣との差」（渦の1次元版）から、半刻み後の磁場を作る（ファラデーの法則）
2. その磁場の「隣との差」から、1刻み後の電場を作る（アンペール・マクスウェルの法則）

を、交互に繰り返すだけです。ファラデーの法則のマイナスの符号と、アンペール・マクスウェルの法則の $\nabla\times\vec B$ の $y$ 成分のマイナスが、2本の式の両方にマイナスとして残っていることに注意してください。

なお、媒質が一様なら、2本の式から $cB$ を消すと、$E$ だけの式は第22回の波動方程式の差分の式
$E_j^{n+1}=2E_j^n-E_j^{n-1}+S^2(E_{j+1}^n-2E_j^n+E_{j-1}^n)$ と同じになります（例題には出しませんが、2本の式を $n$ と $n-1$ について書いて引き算すると出ます）。ですから、安定に解ける条件も同じ $S\le1$ になると予想できます。違うのは、この回のやり方では磁場も一緒に追えること、そして壁やガラスのような「場所によって違う物」を入れやすいことです。

両端（$j=0$ と最後の点）は $E_y=0$ にします。これは、両端に金属の壁を置いたことにあたります（あとの節で使います）。

```python
def fdtd_1d(L, dx, S, t_end, shape, start="right", eps_r=None, save_every=1):
    """1次元の FDTD（Yee の格子）。E_y は x_j = j dx、cB_z は x_{j+1/2}（どちらも単位 V/m）。
    両端は E_y = 0（金属の壁）。S = c dt / dx（クーラン数）。
    shape(x)：最初の電場の山の形 [V/m]。
    start="right"：+x 向きに進む山として始める（cB = E）。"E only"：電場だけ置く（cB = 0）。
    eps_r：E の各点の比誘電率の配列（None なら全部真空で 1）。
    戻り値：E の位置 [m]、cB の位置 [m]、保存した時刻 [s]、E の記録、cB の記録
    （cB の記録は、E の記録より dt/2 前の時刻の値）"""
    X_E = np.arange(0.0, L + dx / 2, dx)
    X_B = X_E[:-1] + dx / 2
    dt = S * dx / c
    nt = int(round(t_end / dt))
    if eps_r is None:
        eps_r = np.ones_like(X_E)
    E = shape(X_E)
    E[0] = E[-1] = 0.0
    if start == "right":
        cB = shape(X_B + c * dt / 2)      # 時刻 −dt/2 の、+x 向きに進む山
    else:
        cB = np.zeros_like(X_B)
    times, E_hist, cB_hist = [0.0], [E.copy()], [cB.copy()]
    for n in range(1, nt + 1):
        cB -= S * (E[1:] - E[:-1])                                # ファラデーの法則
        E[1:-1] -= (S / eps_r[1:-1]) * (cB[1:] - cB[:-1])          # アンペール・マクスウェルの法則
        if n % save_every == 0:
            times.append(n * dt)
            E_hist.append(E.copy())
            cB_hist.append(cB.copy())
    return X_E, X_B, np.array(times), np.array(E_hist), np.array(cB_hist)
```

`eps_r` は、ガラスの節で使います（それまでは全部 $1$ で真空）。

## パルスを走らせる：電場と磁場が一緒に進む

幅 $\sigma=10\ \mathrm{cm}$（高さが半分になる所どうしの距離は約 $24\ \mathrm{cm}$）の電場の山（パルス）を、$+x$ に進む形（$cB_z=E_y$）で置き、$\Delta x=1\ \mathrm{cm}$、$S=0.5$ で $10\ \mathrm{ns}$ 進めます。光は $1\ \mathrm{ns}$ で約 $30\ \mathrm{cm}$ 進むので、$10\ \mathrm{ns}$ で約 $3\ \mathrm m$ です。

```python
x0, sigma = 1.0, 0.1   # 最初の山の中心と幅 [m]


def pulse(xx):
    """電場の山の形 [V/m]（高さ 1 V/m）"""
    return np.exp(-(xx - x0) ** 2 / (2 * sigma ** 2))


X_E, X_B, times, E_hist, cB_hist = fdtd_1d(L=6.0, dx=0.01, S=0.5, t_end=10e-9, shape=pulse)

fig, axes = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True)
for k in [0, len(times) // 2, len(times) - 1]:
    axes[0].plot(X_E, E_hist[k], label=f"t = {times[k] * 1e9:.1f} ns")
    axes[1].plot(X_B, cB_hist[k], label=f"t = {times[k] * 1e9:.1f} ns")
axes[0].set_ylabel("電場 E_y [V/m]")
axes[1].set_ylabel("c × 磁場 B_z [V/m]")
axes[1].set_xlabel("位置 x [m]")
axes[0].set_title("2つの回転の式を交互に進めた電場と磁場")
axes[0].legend(fontsize=8)
plt.tight_layout()
plt.show()

dt = 0.5 * 0.01 / c
T = times[-1]
k_peak = np.argmax(E_hist[-1])
print(f"時刻 {T * 1e9:.2f} ns：E の山の位置 = {X_E[k_peak]:.2f} m（x0 + cT = {x0 + c * T:.2f} m）")
print(f"E の山の高さ = {E_hist[-1].max():.4f} V/m、cB の山の高さ = {cB_hist[-1].max():.4f} V/m")
print(f"B の山の高さ = {cB_hist[-1].max() / c:.3e} T（E/c = {E_hist[-1].max() / c:.3e} T）")
# E と cB を、それぞれの点と時刻の厳密な答えと比べる（cB の記録は E より dt/2 前の時刻）
print(f"厳密な答え f(x − ct) との差の最大：E は {np.max(np.abs(E_hist[-1] - pulse(X_E - c * T))):.1e} V/m、"
      f"cB は {np.max(np.abs(cB_hist[-1] - pulse(X_B - c * (T - dt / 2)))):.1e} V/m")
```

結果を読みます。

- 電場の山は、形をほぼ保って、$10\ \mathrm{ns}$ で約 $3\ \mathrm m$、つまり速さ $c$ で $+x$ に進んだ。どこにも「波動方程式」や「速さ $c$ で進め」とは書いていないのに、2つの回転の式を交互に使うだけで、光の速さで進む波になった
- 磁場（$cB_z$）の山も、電場の山と同じ場所に、同じ形で並んで進んでいる。山と山が重なる、つまり**同じ位相**。$cB_z$ と $E_y$ の高さが同じなので、$|B_z|=|E_y|/c$ で、高さ $1\ \mathrm{V/m}$ の電場には約 $3.3\times10^{-9}\ \mathrm T$ の磁場がついている
- 厳密な答えとの差は、山の高さの約 $1$ %。これは差分の近似によるずれで、次の節で、刻みを細かくすると小さくなることを確かめる

では、**電場だけ**を置いて、磁場を $0$ から始めるとどうなるでしょうか。電場の山があっても、それと組になる磁場がないので、どちらへ進めばよいか決まっていない状態です。

```python
X_E, X_B, times, E_hist, cB_hist = fdtd_1d(L=6.0, dx=0.01, S=0.5, t_end=6e-9, shape=lambda xx: pulse(xx - 2.0),
                                           start="E only")
fig, axes = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
for k in [0, len(times) // 2, len(times) - 1]:
    axes[0].plot(X_E, E_hist[k], label=f"t = {times[k] * 1e9:.1f} ns")
    axes[1].plot(X_B, cB_hist[k], label=f"t = {times[k] * 1e9:.1f} ns")
axes[0].set_ylabel("電場 E_y [V/m]")
axes[1].set_ylabel("c × 磁場 B_z [V/m]")
axes[1].set_xlabel("位置 x [m]")
axes[0].set_title("電場だけで始めると、左右に分かれる")
axes[0].legend(fontsize=8)
plt.tight_layout()
plt.show()
```

電場の山は、高さ半分の2つの山に分かれて、左右へ進みます（教材3 第9回「波を式で表す（波動方程式、数学：偏微分を急ぎ足で）」で見た、ひもの山が左右に分かれるのと同じ）。磁場の段を見ると、右へ進む山では $cB_z$ が $+$、左へ進む山では $-$ になっています。第22回で見たとおり、進む向きは $\vec E\times\vec B$ の向きです。右の山は $\hat y\times\hat z=+\hat x$、左の山は $\hat y\times(-\hat z)=-\hat x$ で、たしかに合っています。磁場の向きが、波の進む向きを決めているのです。

### やってみよう

最初の磁場の符号を逆にして（`fdtd_1d` の中の `cB = shape(X_B + c * dt / 2)` を `cB = -shape(X_B - c * dt / 2)` に変える）、山がどちらへ進むかを予想してから確かめましょう（関数を直したら、あとのために元に戻しておきます）。

## 刻みとクーラン数を変える

数値で解くときは、刻みの選び方で答えが変わります。$S=1$、$0.5$、$1.01$ で比べ、次に $S=0.5$ のまま $\Delta x$ を変えます。

```python
for S in [1.0, 0.5, 1.01]:
    X_E, X_B, times, E_hist, cB_hist = fdtd_1d(6.0, 0.01, S, 10e-9, pulse)
    err = np.max(np.abs(E_hist[-1] - pulse(X_E - c * times[-1])))
    print(f"S = {S:4}：厳密な答えとの差の最大 = {err:.1e} V/m、max|E| = {np.abs(E_hist[-1]).max():.1e} V/m")

dxs = np.array([0.04, 0.02, 0.01, 0.005])
errs = []
for dx in dxs:
    X_E, X_B, times, E_hist, cB_hist = fdtd_1d(6.0, dx, 0.5, 10e-9, pulse)
    errs.append(np.max(np.abs(E_hist[-1] - pulse(X_E - c * times[-1]))))
    print(f"dx = {dx * 100:4.1f} cm（dt = {0.5 * dx / c * 1e12:5.1f} ps）：差の最大 = {errs[-1]:.2e} V/m")

plt.figure(figsize=(5.5, 4))
plt.loglog(dxs * 100, errs, "o-", label="S = 0.5 の差の最大")
plt.loglog(dxs * 100, errs[0] * (dxs / dxs[0]) ** 2, "k--", label="dx² に比例する線")
plt.xlabel("場所の刻み dx [cm]")
plt.ylabel("厳密な答えとの差の最大 [V/m]")
plt.title("刻みを半分にすると、差は約 1/4")
plt.legend(fontsize=8)
plt.show()
```

第22回の波動方程式の差分と、同じ結果になりました。

- $S=1$ では、差は丸め誤差の大きさ（$10^{-15}$ 程度）。1次元の真空で $S=1$ のときだけ、この差分は格子点の上で厳密になる。ただし、これは特別な場合で、ガラスの中や2次元では成り立たない
- $S=0.5$ では、$\Delta x$ を半分にするたびに差が約 $1/4$ になる（中心差分のずれが刻みの2乗に比例するため）
- $S=1.01$ では、値が $10^{19}$ 倍を超えるまで育って、意味のない答えになる。1回の刻みで波が進む距離 $c\Delta t$ が格子の間隔 $\Delta x$ を超えると、計算が壊れる。安定に解ける条件は1次元では $S=c\Delta t/\Delta x\le1$（CFL 条件、第22回）

光は速いので、$\Delta x=1\ \mathrm{cm}$ でも $\Delta t\le33\ \mathrm{ps}$ と、とても細かく刻む必要があります。FDTD 法の計算が重くなりやすいのは、このためです。

### やってみよう

$S=0.99$、$1.0$、$1.001$ で動かして、`np.abs(E_hist[-1]).max()` を比べましょう。$S=1.001$ のように、わずかに $1$ を超えただけでも壊れるでしょうか。`t_end` を `30e-9` にして（山が壁で何度か跳ね返るまで進めて）、もう一度比べてみましょう。

## 金属の壁で跳ね返る

この回の格子の右端は $E_y=0$ に固定してあり、金属の壁にあたります。理想的な金属（電気抵抗が $0$ の導体）の中では電場が $0$ で、表面では、表面に沿った向きの電場が $0$ になります。表面に沿った電場があれば、金属の中の電子がすぐに動いて、それを打ち消してしまうからです。$E_y$ は壁の面（$yz$ 面）に沿った向きなので、壁の所で $E_y=0$ です。電子レンジの壁や、電波に対するふつうの金属は、これでよく近似できます。

長さ $3\ \mathrm m$ の箱で、山が右の壁に当たって戻ってくるようすを、アニメーションで見ます。

```python
X_E, X_B, times, E_hist, cB_hist = fdtd_1d(L=3.0, dx=0.01, S=0.5, t_end=13e-9, shape=pulse, save_every=20)

fig, ax = plt.subplots(figsize=(8, 3.5))
line_E, = ax.plot(X_E, E_hist[0], color="tab:blue", label="電場 E_y [V/m]")
line_B, = ax.plot(X_B, cB_hist[0], color="tab:red", ls="--", label="c × 磁場 B_z [V/m]")
ax.axvline(3.0, color="gray", lw=4)
ax.text(2.9, 1.6, "金属の壁", ha="right")
ax.set_xlim(0, 3.05)
ax.set_ylim(-1.2, 2.2)
ax.set_xlabel("位置 x [m]")
ax.set_ylabel("場 [V/m]")
ax.legend(loc="upper left", fontsize=8)
title = ax.set_title("")


def update(k):
    line_E.set_ydata(E_hist[k])
    line_B.set_ydata(cB_hist[k])
    title.set_text(f"t = {times[k] * 1e9:.1f} ns")
    return line_E, line_B, title


anim = animation.FuncAnimation(fig, update, frames=len(times), interval=100)
plt.close(fig)   # 止まった図を別に出さないため
HTML(anim.to_jshtml())
```

```python
# 壁に当たる前（t ≈ 3 ns）と、跳ね返った後（t ≈ 12 ns）の山
for t_ns in [3, 12]:
    k = np.argmin(np.abs(times - t_ns * 1e-9))
    j = np.argmax(np.abs(E_hist[k]))
    print(f"t = {times[k] * 1e9:4.1f} ns：山の位置 {X_E[j]:.2f} m、E の山 {E_hist[k][j]:+.3f} V/m、"
          f"そこでの cB {np.interp(X_E[j], X_B, cB_hist[k]):+.3f} V/m")
k_wall = np.argmax(np.abs(cB_hist[:, -1]))
print(f"壁に当たっている時刻（{times[k_wall] * 1e9:.1f} ns）の、壁のすぐ前の cB = {cB_hist[k_wall, -1]:+.2f} V/m")
```

読み取れることです。

- 跳ね返った山は、**電場の向きが逆**（$+1$ が $-1$）になっている。磁場の向きは変わらない（$+1$ のまま）
- 進む向き $\vec E\times\vec B$ は、$(-\hat y)\times\hat z=-\hat x$ で、たしかに左向きになった。電場か磁場のどちらか一方の向きが逆になることが、向きを変えることの中身
- 壁に当たっている間、壁の前では、来た山と戻る山の電場が打ち消し合って $E_y\approx0$、磁場は足し合わさって、約 $2$ 倍になる

壁で電場が $0$ になるのは、壁の表面に電流が流れるためです。その電流が、来た波を打ち消して戻る波を作る、と見ることもできます。ひもの端を固定したときに、山が谷になって戻るのと同じ形です（教材3 第12回「波の反射と屈折」）。どれだけの割合が跳ね返るか、光が金属やガラスでどう跳ね返るかの式は、第24回「電磁波が運ぶエネルギー、光の反射と偏光」で扱います。

### やってみよう

時空の図（横を位置、縦を時刻にして、色で電場を表す図）を描いてみましょう。`save_every=5` で計算し直し、`plt.pcolormesh(X_E, times * 1e9, E_hist, cmap="RdBu", shading="auto")` で描きます。山の通り道は、壁でどう折れ曲がり、色（符号）はどう変わるでしょうか。

## ガラスの中では遅くなる：$\varepsilon_0$ を $\varepsilon_r\varepsilon_0$ に

光は、ガラスや水の中では真空より遅く進みます。第21回の終わりで述べたとおり、物質の中では、場に応えて物質の中の電荷が少しずれ（**分極**）、それも電場を作ります。ガラスのような電気を通さない物（**誘電体**）では、ずれの効果をまとめて、アンペール・マクスウェルの法則の $\varepsilon_0$ を $\varepsilon_r\varepsilon_0$ に置きかえる、という扱いがよく使われます。$\varepsilon_r$ は**比誘電率**と呼ばれ、真空で $1$、物質では $1$ より大きい数です。磁石にならない物（$\mu\approx\mu_0$）なら、ファラデーの法則はそのままです。

置きかえると、波動方程式の係数 $\mu_0\varepsilon_0$ が $\mu_0\varepsilon_r\varepsilon_0$ になるので、波の速さは

$$v=\frac{1}{\sqrt{\mu_0\varepsilon_r\varepsilon_0}}=\frac{c}{\sqrt{\varepsilon_r}}$$

になります。$c/v=\sqrt{\varepsilon_r}$ を、その物質の**屈折率** $n$ と呼びます（$n=\sqrt{\varepsilon_r}$）。周波数 $f$ は物質に入っても変わらないので、物質の中の波長は $\lambda=v/f=\lambda_0/n$（$\lambda_0$ は真空の波長）と短くなります。

この扱いが近似であることを、はっきり書いておきます。

- $\varepsilon_r$ は、物質の中の電荷が場にすぐ応える、という見方の数で、**周波数によって変わる**。たとえば水は、ゆっくり変わる電場では $\varepsilon_r\approx80$（$\sqrt{80}\approx9$）だが、目に見える光の屈折率は約 $1.33$ で、$\sqrt{80}$ とはまったく違う。光の周波数（$10^{14}\ \mathrm{Hz}$ の桁）では、水の分子の向きが揺れについていけないため。だから $n=\sqrt{\varepsilon_r}$ の $\varepsilon_r$ は、**その周波数での値**を使う必要がある。周波数で屈折率が変わることが、プリズムで光が色に分かれるわけ
- 物質がエネルギーを吸うこと（電子レンジで水が温まるのはこれ）も、ここでは入れていない
- コードの更新の式では、電場の式の $S$ を $S/\varepsilon_r$ にするだけでよい（$\partial E/\partial t=-(c/\varepsilon_r)\,\partial(cB)/\partial x$ になるため）

$x>2.5\ \mathrm m$ を $\varepsilon_r=4$（$n=2$）の物質にして、山を入れてみます。$\varepsilon_r=4$ は、説明のために選んだ値です（目に見える光に対するふつうのガラスは $n\approx1.5$、$\varepsilon_r\approx2.25$ にあたります）。

```python
L_g, dx_g, x_glass, epsr_glass = 6.0, 0.005, 2.5, 4.0
X_g = np.arange(0.0, L_g + dx_g / 2, dx_g)
eps_r_line = np.where(X_g > x_glass, epsr_glass, 1.0)

X_E, X_B, times, E_hist, cB_hist = fdtd_1d(L_g, dx_g, 0.5, 14e-9, pulse, eps_r=eps_r_line, save_every=10)

plt.figure(figsize=(9, 3.8))
plt.axvspan(x_glass, L_g, color="lightblue", alpha=0.5, label=f"ε_r = {epsr_glass} の物質")
for t_ns in [0, 4, 9, 14]:
    k = np.argmin(np.abs(times - t_ns * 1e-9))
    plt.plot(X_E, E_hist[k], label=f"t = {times[k] * 1e9:.0f} ns")
plt.xlabel("位置 x [m]")
plt.ylabel("電場 E_y [V/m]")
plt.title("物質に入ると、山は遅く、細くなる。一部は跳ね返る")
plt.legend(fontsize=8)
plt.show()

# 物質の中の山のてっぺんの位置を時刻ごとに追って、速さを求める
inside = X_E > x_glass + 0.2
peak_pos = np.array([X_E[inside][np.argmax(Ek[inside])] for Ek in E_hist])
use = (peak_pos > x_glass + 0.4) & (peak_pos < L_g - 0.5)
v_fit = np.polyfit(times[use], peak_pos[use], 1)[0]
print(f"物質の中の速さ = {v_fit:.4e} m/s、c/√ε_r = {c / np.sqrt(epsr_glass):.4e} m/s、比 v/c = {v_fit / c:.4f}")
```

物質の中の速さは $c/2$ になりました。グラフからは、ほかにも次のことが読めます。

- 物質の中では、山の幅が約半分になる。山の前の端が先に入って遅くなり、後ろの端が追いつくため。時間で見た長さ（ある点を通り過ぎるのにかかる時間）は変わらず、場所で見た長さが $1/n$ になる。波長が $\lambda_0/n$ に縮むのと同じ理由
- 境目で、一部が跳ね返って左へ戻る。跳ね返った山は電場の向きが逆（谷）になっている（$t=14\ \mathrm{ns}$ の左端の山は、それが $x=0$ の壁でもう一度跳ね返って、向きが戻ったもの）。どれだけの割合で跳ね返り、なぜ向きが逆になるかは、第24回で式で扱う

### やってみよう

`epsr_glass` を `2.25`（目に見える光に対するガラス、$n=1.5$）や `1.77`（目に見える光に対する水、$n\approx1.33$）に変えて、速さが $c/n$ になるかを確かめましょう。跳ね返る山の高さは、$\varepsilon_r$ が $1$ に近いほど大きくなるでしょうか、小さくなるでしょうか。

## 2次元にする：点の源から円く広がる波

次は、平面の上で波を見ます。場が $x,y,t$ で決まり（$z$ の向きにはずっと同じ）、電場は $z$ の向きだけ、磁場は $x$ と $y$ の向き、という場合を選びます（**TM 波**と呼ぶ本が多いが、呼び方が逆の本もある）。

$$\vec E=E_z(x,y,t)\,\hat z,\qquad \vec B=B_x(x,y,t)\,\hat x+B_y(x,y,t)\,\hat y$$

回転を計算して2つの式に入れると、次の3本になります（自分で回転を計算して確かめてみてください。$cB$ で書いています）。

$$\frac{\partial(cB_x)}{\partial t}=-c\frac{\partial E_z}{\partial y},\qquad \frac{\partial(cB_y)}{\partial t}=+c\frac{\partial E_z}{\partial x},\qquad \frac{\partial E_z}{\partial t}=\frac{c}{\varepsilon_r}\left(\frac{\partial(cB_y)}{\partial x}-\frac{\partial(cB_x)}{\partial y}\right)$$

```python
Ez_f = sp.Function("E_z")(x, y, t)
print("∇×(E_z ẑ) =", curl([0, 0, Ez_f]), "→ ∂B/∂t はこれのマイナス")
Bx_f, By_f = sp.Function("B_x")(x, y, t), sp.Function("B_y")(x, y, t)
print("∇×(B_x x̂ + B_y ŷ) =", curl([Bx_f, By_f, 0]))
```

Yee の格子では、$E_z$ を $(i\Delta x,\ j\Delta x)$、$cB_x$ を $(i\Delta x,\ (j+\tfrac12)\Delta x)$、$cB_y$ を $((i+\tfrac12)\Delta x,\ j\Delta x)$ に置きます（どちらの向きも同じ刻み $\Delta x$）。それぞれの微分が、ちょうど両側の差で取れる置き方です。

2次元では、計算に3つの工夫を入れます。

- **源**：ある点の $E_z$ に、毎回 $\sin(2\pi ft)$ に比例する量を足す。これは、その点に $z$ の向きに振動する電流を流すこと（アンペール・マクスウェルの法則の $\mu_0\vec J$ の項）にあたる。$z$ の向きにはずっと同じ、という約束なので、紙面を貫く長いまっすぐな導線のアンテナを、断面で見ていることになる。急に始めると余計な波が出るので、最初の3周期で振幅をゆっくり上げる。場の大きさは源の強さで決まる相対的な値なので、図では単位を「相対値」とする
- **金属**：指定した場所では $E_z=0$ にする（$E_z$ は、紙面を貫く壁の面に沿った向きなので、1次元と同じ扱い）
- **外の境界の吸収の層**：計算の範囲の外まわりに厚さ $20$ 点の層を置き、そこでは場を少しずつ弱める（奥へ行くほど強く）。電場と磁場を同じ割合で弱めると、層に入るときの跳ね返りが小さくなることが知られている。完全ではなく、少しは跳ね返る。層にまっすぐ当たる波はほとんど跳ね返らないが、斜めに当たる波は少し跳ね返る。すぐ下の点の源の計算で、揺れが落ち着くまで長く進めて、もっと広い範囲で計算した答えと比べると、ずれは、源から $12\ \mathrm{cm}$ くらいまでは揺れの大きさの約 $2.5$ % 以下、層のすぐ手前のかどの近くでは $1$ 割あまりになる。層を置くのは、外の境界で跳ね返った波が戻ってくると、どこまでも広がる空間のつもりの計算が台なしになるため

安定に解ける条件は、2次元（両方の向きが同じ刻み）では $S\le1/\sqrt2\approx0.71$ と、1次元より厳しくなります（結果だけ使います。例題2で確かめます）。この回の2次元の計算は $S=0.5$ にします。

```python
def soft_sin(tt, f, n_ramp=3):
    """周波数 f の正弦波。最初の n_ramp 周期で振幅を 0 から 1 にゆっくり上げる"""
    return min(1.0, tt * f / n_ramp) * np.sin(2 * np.pi * f * tt)


def fdtd_2d(nx, ny, dx, S, n_steps, source, eps_r=None, metal=None, n_abs=20, damp=0.0,
            save_every=0, avg_steps=0):
    """2次元の FDTD（E_z、cB_x、cB_y。どれも同じ単位）。格子は nx × ny 点、刻み dx [m]、S = c dt / dx。
    source(Ez, t)：毎回呼ばれ、E_z に源の分を足す関数。metal：True の所は E_z = 0（金属）。
    n_abs：外まわりの吸収の層の厚さ（点の数）。damp：全体に入れる弱い吸収（1回の刻みあたり場を約 2×damp の割合で減らす）。
    save_every：何回ごとに E_z を保存するか（0 なら保存しない）。avg_steps：最後の何回で E_z² を平均するか。
    戻り値：最後の E_z、cB_x、cB_y、保存した E_z のリスト、E_z² の時間平均"""
    dt = S * dx / c
    Ez = np.zeros((nx, ny))
    cBx = np.zeros((nx, ny - 1))       # (i, j+1/2) の点
    cBy = np.zeros((nx - 1, ny))       # (i+1/2, j) の点
    if eps_r is None:
        eps_r = np.ones((nx, ny))

    def loss(px, py):
        """場所（点の番号で数える。半端もよい）ごとの、1回の刻みあたりの弱める量"""
        n = max(n_abs, 1)
        dpx = np.clip(np.maximum(n_abs - px, px - (nx - 1 - n_abs)), 0, None) / n
        dpy = np.clip(np.maximum(n_abs - py, py - (ny - 1 - n_abs)), 0, None) / n
        return 0.3 * (dpx ** 3 + dpy ** 3) + damp

    ii, jj = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    aE, aBx, aBy = loss(ii, jj), loss(ii[:, :-1], jj[:, :-1] + 0.5), loss(ii[:-1, :] + 0.5, jj[:-1, :])
    # 弱める量 a を入れた更新の係数（a = 0 なら、ふつうの更新の式）
    kE, gE = (1 - aE) / (1 + aE), S / eps_r / (1 + aE)
    kBx, gBx = (1 - aBx) / (1 + aBx), S / (1 + aBx)
    kBy, gBy = (1 - aBy) / (1 + aBy), S / (1 + aBy)

    frames, Ez2_sum = [], np.zeros((nx, ny))
    for n in range(n_steps):
        cBx = kBx * cBx - gBx * (Ez[:, 1:] - Ez[:, :-1])         # ∂(cB_x)/∂t = −c ∂E_z/∂y
        cBy = kBy * cBy + gBy * (Ez[1:, :] - Ez[:-1, :])         # ∂(cB_y)/∂t = +c ∂E_z/∂x
        Ez[1:-1, 1:-1] = kE[1:-1, 1:-1] * Ez[1:-1, 1:-1] + gE[1:-1, 1:-1] * (
            (cBy[1:, 1:-1] - cBy[:-1, 1:-1]) - (cBx[1:-1, 1:] - cBx[1:-1, :-1]))
        source(Ez, (n + 1) * dt)
        if metal is not None:
            Ez[metal] = 0.0
        if save_every and (n + 1) % save_every == 0:
            frames.append(Ez.copy())
        if n >= n_steps - avg_steps:
            Ez2_sum += Ez ** 2
    return Ez, cBx, cBy, frames, Ez2_sum / max(avg_steps, 1)
```

周波数は $5\ \mathrm{GHz}$（Wi-Fi の周波数の1つ）、波長 $\lambda=c/f\approx6\ \mathrm{cm}$ にします。刻みは $\Delta x=\lambda/20=3\ \mathrm{mm}$ で、1波長に20点が入ります。$160\times160$ 点（約 $48\ \mathrm{cm}$ 四方）の真ん中に源を置きます。

```python
f_wifi = 5.0e9                  # 周波数 [Hz]
lam = c / f_wifi                # 波長 [m]
dx2 = lam / 20                  # 刻み [m]
S2 = 0.5
dt2 = S2 * dx2 / c
steps_per_period = 1 / (f_wifi * dt2)
print(f"波長 = {lam * 100:.2f} cm、dx = {dx2 * 1000:.2f} mm、dt = {dt2 * 1e12:.2f} ps、1周期 = {steps_per_period:.0f} 回")

N1 = 160
c1 = N1 // 2


def point_source(Ez, tt):
    Ez[c1, c1] += 0.5 * soft_sin(tt, f_wifi)


Ez, cBx, cBy, frames, Ez2 = fdtd_2d(N1, N1, dx2, S2, 360, point_source, save_every=9, avg_steps=80)

ext = np.array([-0.5, N1 - 0.5, -0.5, N1 - 0.5]) * dx2 * 100 - c1 * dx2 * 100   # 図の範囲 [cm]（源が 0）
fig, ax = plt.subplots(figsize=(5, 5))
im = ax.imshow(frames[0].T, origin="lower", cmap="RdBu_r", vmin=-0.05, vmax=0.05, extent=ext)
ax.set_xlabel("x [cm]")
ax.set_ylabel("y [cm]")
fig.colorbar(im, ax=ax, label="E_z（相対値）", shrink=0.8)
title = ax.set_title("")


def update2(k):
    im.set_data(frames[k].T)
    title.set_text(f"点の源（5 GHz）、t = {(k + 1) * 9 * dt2 * 1e9:.2f} ns")
    return im, title


anim2 = animation.FuncAnimation(fig, update2, frames=len(frames), interval=100)
plt.close(fig)
HTML(anim2.to_jshtml())
```

源から、円い波（2次元なので円、3次元なら球）が広がり、外まわりの層に入ると消えていきます。数で確かめます。

```python
# 1. 源から +x の向きの線の上で、E_z の符号が変わる所（0 になる所）を探す。その間隔は半波長
#    （源のすぐ近くと吸収の層は除く）
line = Ez[c1 + 10:N1 - 25, c1]
zc = np.where(np.diff(np.sign(line)) != 0)[0]
zero_pos = zc + line[zc] / (line[zc] - line[zc + 1])   # となりの点との間を直線で補って、0 になる場所（点の番号）
print(f"0 になる所の間隔 × 2 = {2 * np.mean(np.diff(zero_pos)) * dx2 * 100:.2f} cm（λ = c/f = {lam * 100:.2f} cm）")

# 2. 揺れの大きさ（E_z² の時間平均の平方根）と、源からの距離 r の関係
r_cells = np.arange(8, 56, 8)
amp = np.sqrt(Ez2[c1 + r_cells, c1])
for rc, a in zip(r_cells, amp):
    print(f"r = {rc * dx2 * 100:5.1f} cm：揺れの大きさ = {a:.4f}、大きさ × √r = {a * np.sqrt(rc * dx2):.4f}")

# 3. ∇·B = 0 が保たれているか（吸収の層より内側で、差分の発散を計算する）
divB = (cBx[1:, :] - cBx[:-1, :]) / dx2 + (cBy[:, 1:] - cBy[:, :-1]) / dx2   # 各マスの真ん中での発散
inner = slice(25, N1 - 26)
print(f"内側の max|∇·(cB)| = {np.abs(divB[inner, inner]).max():.1e} V/m²"
      f"（くらべる大きさ：max|∂(cB_y)/∂x| = {np.abs(np.diff(cBy, axis=0)).max() / dx2:.1e} V/m²）")
```

- ある時刻で電場が $0$ になる所の間隔は半波長で、その2倍は約 $6.0\ \mathrm{cm}$。$\lambda=c/f$ に合う。波は、方程式に入れた $c$ で正しく進んでいる
- 揺れの大きさは、源から離れるにつれて小さくなり、$\sqrt r$ を掛けるとほぼ一定になる（$1/\sqrt r$ は、本来は源から波長より十分遠い所で成り立つ形だが、この計算では半波長くらいの所からよく合っている）。つまり $1/\sqrt r$ に比例して弱まる。2次元では、波のエネルギーが円周（長さ $2\pi r$）に広がるので、強さ（揺れの2乗）が $1/r$、揺れが $1/\sqrt r$ になる。3次元の点のような源なら、球面（面積 $4\pi r^2$）に広がるので、揺れは $1/r$ で弱まる（この回の計算は、紙面を貫く長い導線の場合であることに注意）
- 差分で計算した $\nabla\cdot\vec B$ は、くらべる大きさ（磁場の微分の大きさ）の $10^{-14}$ 倍ほどで、丸め誤差しかない。Yee の格子では、2つの回転の式で進めるだけで、磁場の発散が $0$ のまま保たれる（回転の発散が $0$ になることの、格子の上の版）

### やってみよう

刻み `dx2` はそのままにして、`point_source` の中の `soft_sin(tt, f_wifi)` を `soft_sin(tt, 2.5e9)` に変えると、波長は何 cm になり、図の波はどう変わるでしょうか（1波長に入る点の数は40になり、精度は上がります）。逆に `10e9` にすると、1波長に10点しか入りません。波長の測定値は、$c/f$ からどれくらいずれるでしょうか（比べる $\lambda$ も `c / 10e9` に直します）。

## 2つの源の干渉

源を2つにして、同じ周波数・同じ位相で揺らします。間隔は $d=2\lambda$（$12\ \mathrm{cm}$）です。ある点で、2つの源からの距離を $r_1$、$r_2$ とすると、距離の差 $r_1-r_2$ が波長の整数倍の所では山と山が重なって強め合い、半整数倍（$\pm\tfrac12\lambda,\ \pm\tfrac32\lambda,\dots$）の所では山と谷が重なって弱め合います（**干渉**）。弱め合う所は、$r_1-r_2$ が一定の曲線（双曲線）の上に並ぶはずです。その予想の線を重ねて描きます。

```python
N2 = 240
c2 = N2 // 2


def run_two_sources(d_cells, sign=1, n_steps=700):
    """間隔 d_cells 点の2つの源（2つ目の源に sign を掛ける）の計算。E_z と E_z² の時間平均を返す"""
    def two_sources(Ez, tt):
        s = 0.5 * soft_sin(tt, f_wifi)
        Ez[c2 - d_cells // 2, c2] += s
        Ez[c2 - d_cells // 2 + d_cells, c2] += sign * s
    Ez, _, _, _, Ez2 = fdtd_2d(N2, N2, dx2, S2, n_steps, two_sources, avg_steps=2 * int(round(steps_per_period)))
    return Ez, Ez2


def plot_two_sources(d_cells, Ez, Ez2, levels):
    """左：ある時刻の E_z、右：揺れの大きさと、予想の線（距離の差 / 波長 = levels）"""
    X2 = (np.arange(N2) - c2) * dx2
    XX, YY = np.meshgrid(X2, X2, indexing="ij")
    xa, xb = (-d_cells // 2) * dx2, (-d_cells // 2 + d_cells) * dx2
    r1, r2 = np.hypot(XX - xa, YY), np.hypot(XX - xb, YY)
    ext2 = [X2[0] * 100, X2[-1] * 100, X2[0] * 100, X2[-1] * 100]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    axes[0].imshow(Ez.T, origin="lower", cmap="RdBu_r", vmin=-0.05, vmax=0.05, extent=ext2)
    axes[0].set_title("ある時刻の E_z")
    amp = np.sqrt(Ez2)
    axes[1].imshow(amp.T, origin="lower", cmap="magma", vmax=np.percentile(amp, 99), extent=ext2)
    axes[1].contour(XX * 100, YY * 100, (r1 - r2) / lam, levels=levels, colors="cyan", linewidths=0.8,
                    linestyles="dashed")
    axes[1].set_title("揺れの大きさと、弱め合う予想の線（破線）")
    for ax in axes:
        ax.set_xlabel("x [cm]")
        ax.set_ylabel("y [cm]")
    plt.tight_layout()
    plt.show()


Ez, Ez2 = run_two_sources(40)          # 40 点 = 2λ
plot_two_sources(40, Ez, Ez2, levels=[-1.5, -0.5, 0.5, 1.5])
```

右の図の暗い筋（ほとんど揺れない所）が、予想の破線（距離の差が $\pm\tfrac12\lambda$、$\pm\tfrac32\lambda$）にきれいに重なります。弱め合う線の本数は、$|r_1-r_2|$ が $0$ から $d$ までしか取れないので、$d=2\lambda$ では $\pm\tfrac12\lambda$ と $\pm\tfrac32\lambda$ の4本です。源から離れると、線はほぼまっすぐになり、その向きは $d\sin\theta=(m+\tfrac12)\lambda$（$\theta$ は $y$ 軸からの角度、$m$ は整数）で決まります。光の二重スリットの実験（教材3 第13回）と同じしくみです。

身近な例では、Wi-Fi のルーターの近くで、少し動いただけで電波の強さが変わることがあります。壁や家具で跳ね返った波と直接の波が干渉して、強い所と弱い所が数 cm ごとに並ぶためです（実際の部屋では、たくさんの跳ね返りが重なるので、もっと入り組んだ模様になります）。

### やってみよう

`run_two_sources(40)` の間隔を `20`（$d=\lambda$）や `80`（$d=4\lambda$）に変えて、弱め合う線の本数がどう変わるかを予想してから確かめましょう。`levels` も、本数に合わせて変えます。

## すき間を通る回折

金属の板にすき間（スリット）を開け、左から平面波を当てます。平面波は、源を縦一列（$x$ が同じ点すべて）に並べて作ります。すき間の幅 $a$ を、波長と同じ $a=\lambda$ の場合と、波長の4倍 $a=4\lambda$ の場合で比べます。

```python
NX3, NY3 = 300, 240
wall_i, src_i = 80, 40       # 金属の板と、平面波の源の列（点の番号）


def run_slit(a_cells, n_steps=800):
    metal = np.zeros((NX3, NY3), dtype=bool)
    metal[wall_i:wall_i + 2, :] = True                                     # 厚さ 2 点の金属の板
    metal[wall_i:wall_i + 2, NY3 // 2 - a_cells // 2:NY3 // 2 + a_cells // 2] = False   # すき間

    def plane_source(Ez, tt):
        Ez[src_i, :] += 0.2 * soft_sin(tt, f_wifi)
    Ez, _, _, _, Ez2 = fdtd_2d(NX3, NY3, dx2, S2, n_steps, plane_source, metal=metal,
                               avg_steps=2 * int(round(steps_per_period)))
    return Ez, Ez2, metal


ext3 = [0, NX3 * dx2 * 100, -NY3 / 2 * dx2 * 100, NY3 / 2 * dx2 * 100]
fig, axes = plt.subplots(2, 2, figsize=(11, 8))
for col, a_cells in enumerate([20, 80]):
    Ez, Ez2, metal = run_slit(a_cells)
    amp = np.sqrt(Ez2)
    axes[0, col].imshow(Ez.T, origin="lower", cmap="RdBu_r", vmin=-0.4, vmax=0.4, extent=ext3)
    axes[0, col].set_title(f"すき間の幅 a = {a_cells / 20:.0f} λ（{a_cells * dx2 * 100:.0f} cm）：ある時刻の E_z")
    axes[1, col].imshow(amp.T, origin="lower", cmap="magma", vmax=np.percentile(amp[wall_i + 5:], 99.5), extent=ext3)
    axes[1, col].set_title("揺れの大きさ")
    for ax in axes[:, col]:
        ax.contour(np.arange(NX3) * dx2 * 100, (np.arange(NY3) - NY3 / 2) * dx2 * 100, metal.T, levels=[0.5],
                   colors="white", linewidths=1.5)
        ax.set_xlabel("x [cm]")
        ax.set_ylabel("y [cm]")
plt.tight_layout()
plt.show()
```

- すき間が波長と同じくらい（$a=\lambda$）のときは、すき間を通った波が、すき間を新しい源とするように円く広がる。板の陰（すき間の上下の後ろ）にも波が回り込む。これが**回折**
- すき間が波長より広い（$a=4\lambda$）ときは、波はほぼまっすぐ進み、まわりへの広がりは少ない。真ん中の太い筋の外に、弱い筋が何本か出る

広がる角度のおよその目安は、$\sin\theta\approx\lambda/a$（最初に暗くなる向き）で、すき間が狭いほど大きく広がります（教材3 第13回）。目に見える光（波長 $0.5\ \mathrm{\mu m}$ ほど）がドアのすき間（数 cm）を通ってもほとんど回り込まないのに、電波（波長 cm〜m）は建物の陰にもある程度回り込めるのは、この比 $\lambda/a$ の違いです。音（波長 数十 cm〜数 m）が、ドアのすき間から廊下の角の向こうまで聞こえるのも同じです。

板の左側にできている縞は、板で跳ね返った波と、来た波が重なった定常波です（跳ね返りの式は第24回）。

### やってみよう

`run_slit` に渡す幅を `10`（$a=\lambda/2$）や `40`（$a=2\lambda$）にして、すき間の後ろの広がり方を比べましょう。

## 実例：電子レンジの庫内の「熱いところ」と回転台

電子レンジの庫内は、金属の壁で囲まれた箱です。マイクロ波（$2.45\ \mathrm{GHz}$、波長 約 $12.2\ \mathrm{cm}$）は壁で何度も跳ね返り、重なり合って、箱の中に強い所と弱い所の模様（定常波）ができます。第22回では、これを1次元の行きと帰りの波で考えました。ここでは、2次元の箱の中を FDTD 法で直接計算して、模様を「見て」みます。

設定です。

- 庫内の水平な断面として、$30\ \mathrm{cm}\times30\ \mathrm{cm}$ の正方形を、金属の壁（$E_z=0$）で囲む（高さの向きには場が変わらない、と見なした2次元の模型。実際の庫内は立体で、模様も立体になる）
- マイクロ波は、左の壁の近くの1点から入れる（実際の電子レンジでは、マグネトロンという装置で作ったマイクロ波を、導波管という金属の管で庫内に送り込む）
- 庫内全体に、弱い吸収を入れる（食べ物などがエネルギーを吸うことの代わり）。吸収がないと、跳ね返りが重なり続けて、落ち着いた模様にならない。入れた吸収は、源を止めたときに場が約 $4\ \mathrm{ns}$（約 $10$ 周期）で $1/e$ になる程度で、実際の食べ物の吸い方を表す値ではない
- 落ち着いてから、$E_z^2$ を時間で平均する。食べ物が温まる速さは、その場所の電場の2乗の時間平均におよそ比例する

```python
f_oven = 2.45e9               # 電子レンジの周波数 [Hz]
lam_oven = c / f_oven
dx_oven = 0.005               # 5 mm（1波長に約 24 点）
N_oven = 61                   # 0〜30 cm
dt_oven = 0.5 * dx_oven / c
spp_oven = 1 / (f_oven * dt_oven)          # 1周期の刻みの数
damp_oven = 0.001                          # 1回の刻みあたりの弱い吸収
print(f"波長 = {lam_oven * 100:.1f} cm、1周期 = {spp_oven:.0f} 回、"
      f"吸収で 1/e になる時間 ≈ {1 / (2 * damp_oven) * dt_oven * 1e9:.1f} ns")

walls = np.zeros((N_oven, N_oven), dtype=bool)
walls[0, :] = walls[-1, :] = walls[:, 0] = walls[:, -1] = True


def oven_source(Ez, tt):
    Ez[2, 22] += 0.5 * soft_sin(tt, f_oven)


Ez, _, _, _, heat = fdtd_2d(N_oven, N_oven, dx_oven, 0.5, 5000, oven_source, metal=walls, n_abs=0,
                            damp=damp_oven, avg_steps=int(10 * spp_oven))

# 回転台：食べ物は、庫内の中心のまわりを回る。ある食べ物の点が受ける平均は、
# 「模様を中心のまわりに回して平均したもの」になる（5° ごとに回して平均）
heat_turn = np.mean([ndimage.rotate(heat, ang, reshape=False, order=1) for ang in range(0, 360, 5)], axis=0)

pos = np.arange(N_oven) * dx_oven * 100
PX, PY = np.meshgrid(pos - 15, pos - 15, indexing="ij")
plate = np.hypot(PX, PY) < 13               # 半径 13 cm の回転台の上
vmax = np.percentile(heat[8:, :], 99.5)     # 源のすぐ近くは強すぎるので、色の上限から外す
fig, axes = plt.subplots(1, 2, figsize=(11, 5))
for ax, data, ttl in [(axes[0], heat, "回転台なし：E_z² の時間平均"), (axes[1], np.where(plate, heat_turn, np.nan),
                                                                  "回転台あり（回転台の上の平均）")]:
    im = ax.imshow(data.T, origin="lower", cmap="inferno", vmin=0, vmax=vmax, extent=[0, 30, 0, 30])
    ax.set_xlabel("x [cm]")
    ax.set_ylabel("y [cm]")
    ax.set_title(ttl)
    fig.colorbar(im, ax=ax, label="温まりやすさ（相対値）", shrink=0.8)
plt.tight_layout()
plt.show()

for name, data in [("回転台なし", heat), ("回転台あり", heat_turn)]:
    v = data[plate]
    print(f"{name}：回転台の上の、温まりやすさのばらつき（標準偏差 ÷ 平均）= {v.std() / v.mean():.2f}")
```

- 回転台がないと、明るい所（温まりやすい）と暗い所（温まりにくい）が、数 cm ごとにまだらに並ぶ。明るい所の間隔は、半波長 $\lambda/2\approx6\ \mathrm{cm}$ の程度。冷凍の食べ物を温めると、熱い所と冷たい所が残るのはこのため
- 回転台で回すと、食べ物の各点は、中心から同じ距離の円の上を通るので、円に沿ったむらは平均される。ばらつきは約 $1/7$ に減る。ただし、中心からの距離によるむら（同心円の模様）は残る。回転台を使っても、皿の真ん中と外側で温まり方が違うことがあるのはこのため
- 回転台のない電子レンジ（庫内の床が平らな機種）には、マイクロ波の出口の近くで金属のアンテナや羽根を回して、模様そのものを動かすしくみのものがある（しくみは機種によって違う）

この模型は、2次元で、食べ物がない（食べ物の $\varepsilon_r$ や吸収で模様が変わることを入れていない）簡単なものです。それでも、むらが波長で決まる大きさで並ぶことや、回転台が何をならして何をならさないかは、計算の図からそのまま読み取れます。

### やってみよう

庫内の大きさを `N_oven = 71`（$35\ \mathrm{cm}$ 四方）に変えると、模様はどう変わるでしょうか（`plate` の中心 `15` と半径、図の範囲 `extent` の `30` も合わせて直します）。わずか $5\ \mathrm{cm}$ 変えただけで、熱い所の場所がすっかり変わることがあります。

## 例題

### 例題1

「ガラスの中では遅くなる」の節で、`epsr_glass` を `2.25`（$n=1.5$）にして、物質の中の速さを求め、$c/1.5$ と比べてください。また、物質の中の山の幅（高さが半分になる所どうしの距離）を、真空の中の山の幅と比べ、およそ $1/n$ になっていることを確かめましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。NumPy の配列で、山の高さが最大値の半分を超えている所の幅を求めるには、どう書けばよいですか」

### 例題2

2次元の安定の条件 $S\le1/\sqrt2$ を確かめます。点の源の計算（`fdtd_2d(N1, N1, dx2, S, 400, point_source)`）を、$S=0.5$、$0.7$、$0.75$ で動かし、最後の `np.abs(Ez).max()` を比べてください。`point_source` は時刻 `tt` だけを使うので、そのまま使えます（$S$ を変えると $\Delta t$ が変わり、同じ 400 回でも進む時刻が変わることに注意）。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。FDTD 法で、2次元のクーラン数の上限が 1 ではなく 1/√2 になるのは、どういう理由からですか」

### 例題3

2つの源の干渉で、間隔を $d=2.25\lambda$（45点）にし、2つ目の源の符号を逆にします（`run_two_sources(45, sign=-1)`。片方の源が、いつも逆向きに揺れる）。弱め合う所の距離の差 $r_1-r_2$ は、波長の何倍になるでしょうか。弱め合う線は何本になるでしょうか。予想してから、`plot_two_sources` に正しい `levels` を渡して確かめてください。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。2つの源が逆の位相で揺れているとき、距離の差が波長の整数倍の所では、山と山、山と谷のどちらが重なりますか」

### 例題4

1次元の `fdtd_1d` で、ガラスの板の厚さを、跳ね返りの時刻から測ります。長さ $5\ \mathrm m$ の範囲で、$2.5\ \mathrm m\le x\le2.8\ \mathrm m$ を $\varepsilon_r=2.25$ の板にし、幅 $\sigma=5\ \mathrm{cm}$、中心 $1.6\ \mathrm m$ の山を $+x$ に向けて送ります（$\Delta x=5\ \mathrm{mm}$、$S=0.5$、$14\ \mathrm{ns}$ まで、`save_every=1`）。$x=1.4\ \mathrm m$ の点で電場を時刻ごとに記録して、横を時刻にしたグラフを描いてください。板の前の面と後ろの面で跳ね返った2つの山が来る時刻の差 $\Delta t$ から、板の厚さを $d=c\Delta t/(2n)$ で求め、$30\ \mathrm{cm}$ と比べましょう。なぜ $2n$ で割るのかも、ことばで説明してください（地面の下を電波で調べる装置や、道路や壁の厚さを測る装置も、このしくみを使います）。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。fdtd_1d の戻り値の E の記録から、ある位置 x = 1.4 m の電場を時刻ごとに取り出すには、配列のどこを取り出せばよいですか」

## この回のポイント

- ファラデーの法則とアンペール・マクスウェルの法則を、電場と磁場を場所も時刻も半刻みずらした格子（Yee の格子）の上で交互に進めるだけで、電磁波が出てくる。真空では速さ $c$ で、$\vec E$ と $\vec B$ は同じ位相、$|\vec B|=|\vec E|/c$、進む向きは $\vec E\times\vec B$
- 刻みを半分にすると差は約 $1/4$。クーラン数 $S=c\Delta t/\Delta x$ は1次元で $1$ 以下、2次元で $1/\sqrt2$ 以下でないと計算が壊れる。金属の壁（$E=0$）では電場の向きが逆になって跳ね返り、$\varepsilon_r$ の物質の中では速さが $c/\sqrt{\varepsilon_r}$ になる（$\varepsilon_r$ を一定の数とみなす近似。本当の $\varepsilon_r$ は周波数で変わる）
- 2次元では、点の源の円い波（揺れは $1/\sqrt r$）、2つの源の干渉、すき間の回折、電子レンジの庫内のむらを、同じ計算で見られる

## 解答

### 例題1の解答

```python
eps_r_225 = np.where(X_g > x_glass, 2.25, 1.0)
X_E, X_B, times, E_hist, cB_hist = fdtd_1d(L_g, dx_g, 0.5, 14e-9, pulse, eps_r=eps_r_225, save_every=10)

inside = X_E > x_glass + 0.2
peak_pos = np.array([X_E[inside][np.argmax(Ek[inside])] for Ek in E_hist])
use = (peak_pos > x_glass + 0.4) & (peak_pos < L_g - 0.5)
v_fit = np.polyfit(times[use], peak_pos[use], 1)[0]
print(f"物質の中の速さ = {v_fit:.4e} m/s、c/1.5 = {c / 1.5:.4e} m/s、v/c = {v_fit / c:.4f}")


def half_width(xx, ee):
    """山の高さが最大値の半分以上の所の幅 [m]"""
    above = xx[ee >= ee.max() / 2]
    return above.max() - above.min()


k_vac, k_in = 0, np.argmin(np.abs(times - 12e-9))
w_vac = half_width(X_E, E_hist[k_vac])
w_in = half_width(X_E[inside], E_hist[k_in][inside])
print(f"真空の幅 = {w_vac * 100:.1f} cm、物質の中の幅 = {w_in * 100:.1f} cm、比 = {w_in / w_vac:.3f}（1/n = {1 / 1.5:.3f}）")
```

速さは $v/c\approx0.667$、つまり $c/1.5$ になります。幅も約 $2/3$ になります。物質の中では1つの山が占める長さが $1/n$ に縮み、波長が $\lambda_0/n$ になるのと同じことです。

### 例題2の解答

```python
for S in [0.5, 0.7, 0.75]:
    Ez_s, _, _, _, _ = fdtd_2d(N1, N1, dx2, S, 400, point_source)
    print(f"S = {S}：最後の max|E_z| = {np.abs(Ez_s).max():.2e}（1/√2 = {1 / np.sqrt(2):.4f}）")
```

$S=0.5$ と $0.7$ では、値は源の大きさの程度のままです。$S=0.75$ では、値がとてつもなく大きくなり、計算が壊れます。目安になる考え方は次のとおりです。1回の刻みで、格子の上の値は上下左右のとなりの点にしか伝わりません。伝わりうる範囲は、軸の向きには $\Delta x$ まで届きますが、斜め $45^\circ$ の向きには、ひし形の辺までの距離 $\Delta x/\sqrt2$ までしか届きません。本当の波は、どの向きにも $c\Delta t$ 進むので、それが格子の届く範囲に収まるには $c\Delta t\le\Delta x/\sqrt2$、つまり $S\le1/\sqrt2$ が必要です（これは「必要な条件」を出す考え方で、ちょうどこの値で安定になることのくわしい導き方は扱いません）。3次元（どの向きも同じ刻み）では、条件はさらに厳しく $S\le1/\sqrt3\approx0.58$ です。

### 例題3の解答

```python
Ez, Ez2 = run_two_sources(45, sign=-1)
plot_two_sources(45, Ez, Ez2, levels=[-2, -1, 0, 1, 2])
```

逆の位相の2つの源では、距離の差が $0$ の所（真ん中の線、$y$ 軸）で、山と谷が重なって打ち消し合います。弱め合う所は、距離の差が波長の**整数倍**（$0,\ \pm\lambda,\ \pm2\lambda$）の所です。$|r_1-r_2|$ は $d=2.25\lambda$ より小さいので、$m=0,\ \pm1,\ \pm2$ の5本になります（同じ位相なら、半整数倍の $\pm\tfrac12\lambda,\ \pm\tfrac32\lambda$ の4本）。図で、暗い筋が破線に重なることを確かめましょう。

### 例題4の解答

```python
X_slab = np.arange(0.0, 5.0 + 0.005 / 2, 0.005)
eps_slab = np.where((X_slab >= 2.5) & (X_slab <= 2.8), 2.25, 1.0)


def short_pulse(xx):
    """幅 5 cm、中心 1.6 m の山 [V/m]"""
    return np.exp(-(xx - 1.6) ** 2 / (2 * 0.05 ** 2))


X_E, X_B, times, E_hist, cB_hist = fdtd_1d(5.0, 0.005, 0.5, 14e-9, short_pulse, eps_r=eps_slab)
j_det = np.argmin(np.abs(X_E - 1.4))
signal = E_hist[:, j_det]

plt.figure(figsize=(8, 3.5))
plt.plot(times * 1e9, signal)
plt.xlabel("時刻 t [ns]")
plt.ylabel("x = 1.4 m の電場 E_y [V/m]")
plt.title("板の前の面と後ろの面から跳ね返った山")
plt.show()

# 前の面の跳ね返りは谷、後ろの面の跳ね返りは山になるので、いちばん低い所と高い所の時刻を探す
t_front = times[np.argmin(signal)]
t_back = times[np.argmax(signal)]
d_est = c * (t_back - t_front) / (2 * 1.5)
print(f"前の面：{t_front * 1e9:.2f} ns（電場 {signal.min():+.3f} V/m）、"
      f"後ろの面：{t_back * 1e9:.2f} ns（電場 {signal.max():+.3f} V/m）")
print(f"Δt = {(t_back - t_front) * 1e9:.2f} ns → 厚さ d = cΔt/(2n) = {d_est * 100:.1f} cm（本当は 30 cm）")
```

前の面で跳ね返った山（電場の向きが逆の谷）が約 $6.7\ \mathrm{ns}$ に、後ろの面で跳ね返った山が約 $9.7\ \mathrm{ns}$ に届き、差は約 $3.0\ \mathrm{ns}$ です。後ろの面で跳ね返る山は、前の面で跳ね返る山より、板の中を**行きと帰りで2回**（距離 $2d$）多く進み、板の中の速さは $c/n$ なので、余分にかかる時間は $\Delta t=2d/(c/n)=2nd/c$ です。これを $d$ について解くと $d=c\Delta t/(2n)$ で、約 $30\ \mathrm{cm}$ が求まります。2つの山の向きが逆なのは、遅い物質に入るときと、遅い物質から出るときで、跳ね返り方が違うためです（第24回で式で扱います）。

次の回：第24回「電磁波が運ぶエネルギー、光の反射と偏光」
