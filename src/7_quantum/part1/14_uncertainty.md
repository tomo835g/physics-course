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

# 教材7「量子力学」第1部 第14回　位置と運動量は同時に決まらない（不確定性関係）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/7_quantum/part1/14_uncertainty.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

**この回でできるようになること**

- 波動関数から位置のばらつき $\Delta x$ と運動量のばらつき $\Delta p$ を数値で計算し、どの状態でも $\Delta x\,\Delta p \ge \hbar/2$ で、等号はガウス波束のときだけであることを確かめる
- $\Delta A\,\Delta B \ge |\langle[A, B]\rangle|/2$（ロバートソンの不等式）を、高校の2次不等式（判別式）で導き、スピンや偏光の $2\times2$ 行列で数値で確かめる
- 不確定性関係が「測り方が下手だから」ではなく状態そのものの性質であることを理解し、原子の大きさ、水素原子のエネルギー、ゼロ点振動の大きさを見積もる

**先に済ませておく回**：第5回「波動関数と確率（数学：確率の平均とばらつき）」（標準偏差）、第7回「波の固まりが動き、広がる」（ガウス波束と、波数への分け方 $\phi(k)$）、第11回「測れる量と演算子、期待値」（$\hat p = -i\hbar\,d/dx$、期待値、交換子 $[\hat x, \hat p] = i\hbar$）、第13回「状態をベクトルで表す（重ね合わせと測定）」（交換しない量、偏光の $2\times2$ の行列）。第12回「数学：行列と固有値を急ぎ足で」のパウリ行列、第6回「箱に閉じこめた粒子」と第10回「量子の振動（調和振動子）：エネルギーが等間隔に並ぶ」の状態も使いますが、式はこの回でもう一度書きます

```python
# 先頭のセル：グラフで日本語を使うための準備
!pip install -q matplotlib-fontja
```

```python
import math
import numpy as np
import matplotlib.pyplot as plt
import matplotlib_fontja  # 日本語をグラフに出すため
import sympy as sp
from scipy import constants as const
from scipy.integrate import trapezoid      # 数値積分（台形の和）
from scipy.special import eval_hermite     # エルミート多項式 H_n（第10回）

# 物理定数は scipy.constants の値（CODATA という国際的にまとめられた値）を使う
hbar = const.hbar    # ディラック定数 ħ = h/(2π) [J·s]
m_e = const.m_e      # 電子の質量 [kg]
e = const.e          # 電気素量 [C]（1 eV = e ジュール）
c = const.c          # 真空中の光の速さ [m/s]
a0 = const.physical_constants["Bohr radius"][0]   # ボーア半径 [m]
nm, fs = 1e-9, 1e-15 # 1 nm [m]、1 fs（フェムト秒）[s]

# 第8回・第11回などと同じく、長さは nm、エネルギーは eV、時間は fs で測る
C_e = hbar**2 / (2 * m_e) / e / nm**2   # ħ²/(2m_e) [eV·nm²]
hbar_eVfs = hbar / e / fs               # ħ [eV·fs]
np.set_printoptions(precision=4, suppress=True)
print(f"ħ²/(2m_e) = {C_e:.6f} eV·nm²、ħ = {hbar_eVfs:.6f} eV·fs、a0 = {a0 / nm:.6f} nm")
```

## この回の問い：位置と運動量を、両方ぴったり決められるか

ボールを投げると、ある瞬間のボールの位置と速さ（運動量）は、どちらも決まった値をもっています。古典力学は、この2つを両方知っていれば、その先の動きが全部決まる、という考えでできています。

量子力学の電子では、そうはいきません。これまでの回で、次のことを見てきました。

- 第7回「波の固まりが動き、広がる」：ガウス波束では、位置の幅を狭くするほど、混ぜる波数（運動量）の幅が広くなり、ばらつきの積は $\sigma_x\sigma_p = \hbar/2$ だった
- 第6回「箱に閉じこめた粒子」：いちばん下の状態では $\sigma_x\sigma_p \approx 0.568\hbar$ で、$\hbar/2$ より大きかった
- 第10回「量子の振動（調和振動子）：エネルギーが等間隔に並ぶ」：いちばん低い状態でも粒子は止まっていられず、ゼロ点エネルギー $\frac12\hbar\omega$ が残った
- 第11回「測れる量と演算子、期待値」：位置と運動量は、はたらかせる順番で結果が変わり、$[\hat x, \hat p] = i\hbar$ だった
- 第13回「状態をベクトルで表す（重ね合わせと測定）」：交換しない量は、同じ固有ベクトルの組をもたず、片方が決まった値をもつ状態では、一般に、もう片方の値がばらついた

この回では、これらを1つにまとめます。答えは、**どんな状態でも**

$$
\Delta x\,\Delta p \ge \frac{\hbar}{2}
$$

が成り立つ、ということです。これを **不確定性関係**（不確定性原理とも呼ばれます）といいます。ここで $\Delta x$ と $\Delta p$ は、第5回の標準偏差（ばらつき）$\sigma_x$、$\sigma_p$ と同じもので、この回では、よく使われる $\Delta$ の書き方にします。

$$
\Delta x = \sqrt{\langle x^2\rangle - \langle x\rangle^2}, \qquad \Delta p = \sqrt{\langle p^2\rangle - \langle p\rangle^2}
$$

$\hbar \approx 1.05\times10^{-34}$ J·s はとても小さいので、ボールではこの下限はまったく効きません。でも、原子の大きさ（0.1 nm くらい）の電子では、決定的に効きます。

歴史を短く書いておきます。1927 年にハイゼンベルクが、位置と運動量は同時にはっきりとは決まらない、という考えを出しました。同じ年に、ケナードが標準偏差を使って $\Delta x\,\Delta p \ge \hbar/2$ の形にきちんと証明し、1929 年にロバートソンが、交換しない量ならどんな組にも成り立つ形に広げました。この回では、ケナードとロバートソンの形を使います。

## 波動関数から $\Delta x$ と $\Delta p$ を計算する

まず、波動関数 $\psi(x)$ を与えると $\Delta x$ と $\Delta p$ を数値で計算する関数を作ります。第11回のとおり、

$$
\langle x\rangle = \int x|\psi|^2\,dx, \quad \langle p\rangle = \int\psi^*\left(-i\hbar\frac{d\psi}{dx}\right)dx, \quad \langle p^2\rangle = \int\psi^*\left(-\hbar^2\frac{d^2\psi}{dx^2}\right)dx = \hbar^2\int\left|\frac{d\psi}{dx}\right|^2dx
$$

です。最後の書きかえは、第11回の水素原子の節で使ったのと同じ部分積分（$\psi$ が両端で 0 になることを使う）で、2回微分を数値でとるより誤差が小さくなります。

運動量は、$\hbar$ で割った **波数** $k = p/\hbar$（単位 1/nm）で数えることにします。そうすると $\Delta p = \hbar\,\Delta k$ なので

$$
\frac{\Delta x\,\Delta p}{\hbar} = \Delta x\,\Delta k
$$

で、積は単位のない数になります（nm × 1/nm）。不確定性関係は $\Delta x\,\Delta k \ge 1/2$ です。

```python
def spreads(x, psi):
    """波動関数 psi（点 x [nm] の上の値）から、Δx [nm] と Δk = Δp/ħ [1/nm] を返す。
    psi は規格化していなくてよい（中で規格化する）。両端で 0 になっているとする"""
    psi = psi / np.sqrt(trapezoid(np.abs(psi)**2, x))       # 規格化
    rho = np.abs(psi)**2
    x_mean = trapezoid(x * rho, x)
    dx_spread = np.sqrt(trapezoid((x - x_mean)**2 * rho, x))
    dpsi = np.gradient(psi, x)                                # dψ/dx（隣の点との差で近似）
    k_mean = trapezoid(np.conj(psi) * (-1j) * dpsi, x).real   # <p>/ħ
    k2_mean = trapezoid(np.abs(dpsi)**2, x)                   # <p²>/ħ²
    return dx_spread, np.sqrt(k2_mean - k_mean**2)
```

いろいろな状態で計算します。式は、これまでの回のものをもう一度書きます。

- ガウス波束（第7回）：$\psi = (2\pi\sigma^2)^{-1/4}\exp[-(x - x_0)^2/(4\sigma^2) + ik_0x]$
- 箱の定常状態（第6回、幅 $L$）：$\varphi_n = \sqrt{2/L}\,\sin(n\pi x/L)$
- 調和振動子の定常状態（第10回、$\ell = \sqrt{\hbar/(m\omega)}$）：$\varphi_n = \dfrac{1}{\sqrt{2^nn!\sqrt\pi\,\ell}}\,H_n(x/\ell)\,e^{-x^2/(2\ell^2)}$（$H_n$ はエルミート多項式。SciPy の `eval_hermite` で計算できます）

```python
def gauss(x, sigma, k0=0.0, x0=0.0):
    """ガウス波束 [nm^(-1/2)]。sigma, x0 [nm]、k0 [1/nm]"""
    return (2 * np.pi * sigma**2)**(-0.25) * np.exp(-(x - x0)**2 / (4 * sigma**2) + 1j * k0 * x)

def box_state(n, x, L=1.0):
    """幅 L [nm] の箱の定常状態 [nm^(-1/2)]"""
    return np.sqrt(2 / L) * np.sin(n * np.pi * x / L)

hw = 0.1                                   # 調和振動子の ħω [eV]（第10回・第11回と同じ電子の例）
ell = np.sqrt(2 * C_e / hw)                # ℓ = √(ħ/(mω)) [nm]

def ho_state(n, x):
    """調和振動子の定常状態 φ_n [nm^(-1/2)]"""
    xi = x / ell
    return eval_hermite(n, xi) * np.exp(-xi**2 / 2) / np.sqrt(2**n * math.factorial(n) * np.sqrt(np.pi) * ell)

x = np.arange(-12, 12 + 1e-9, 0.005)       # 位置 [nm]（間隔 0.005 nm）
xb = np.linspace(0, 1.0, 4001)             # 箱（幅 1 nm）の中の位置 [nm]
cases = [
    ("ガウス波束 σ = 0.5 nm、k0 = 0", x, gauss(x, 0.5)),
    ("ガウス波束 σ = 0.5 nm、k0 = 3 /nm", x, gauss(x, 0.5, k0=3.0)),
    ("ガウス波束 σ = 2 nm", x, gauss(x, 2.0)),
    ("箱 n = 1", xb, box_state(1, xb)),
    ("箱 n = 2", xb, box_state(2, xb)),
    ("調和振動子 n = 0", x, ho_state(0, x)),
    ("調和振動子 n = 1", x, ho_state(1, x)),
    ("調和振動子 n = 2", x, ho_state(2, x)),
]
print(f"{'状態':28s}  Δx [nm]   Δk [1/nm]   ΔxΔp/ħ")
for name, xg, psi in cases:
    dxs, dks = spreads(xg, psi)
    print(f"{name:28s}  {dxs:7.4f}   {dks:8.4f}    {dxs * dks:.4f}")
```

結果を読みます。

- ガウス波束では、幅 $\sigma$ を 0.5 nm から 2 nm に変えても、進む向きの波数 $k_0$ を付けても、積は $0.500$ です（$k_0$ を付けたものの $0.4999$ は、次の小節で見る刻みの誤差です。式では $\Delta x = \sigma$、$\Delta k = 1/(2\sigma)$）。幅を4倍にすると $\Delta k$ は 1/4 になり、積は変わりません
- 箱のいちばん下の状態は $0.568$（第6回と同じ値）、2番目の状態は $1.670$ です
- 調和振動子では、$n = 0$ が $0.500$、$n = 1$ が $1.500$、$n = 2$ が $2.500$ と、$n + \frac12$ になっています。$n = 0$ はガウス関数なので、ガウス波束と同じく下限ちょうどです

どの状態でも $1/2$ を下回りません。$1/2$ にぴったりなのはガウス関数の形のときだけで、ほかは大きくなります。

調和振動子の $\Delta x\,\Delta p = (n + \frac12)\hbar$ は、式でも確かめられます。第10回のエネルギー $E_n = (n + \frac12)\hbar\omega$ を、運動エネルギーと位置エネルギーが半分ずつ分け合う（ビリアル定理。結果だけ使います）と、$\langle p^2\rangle/(2m) = \frac12 m\omega^2\langle x^2\rangle = \frac12(n + \frac12)\hbar\omega$ です。$\langle x\rangle = \langle p\rangle = 0$ なので、$(\Delta x)^2 = (n + \frac12)\hbar/(m\omega)$、$(\Delta p)^2 = (n + \frac12)\hbar m\omega$ で、掛けて平方根をとると $(n + \frac12)\hbar$ です。

### 刻みを変えると

`spreads` は、微分を隣の点との差で近似しています。点の間隔を変えて、進む向きの波数をもつガウス波束（$k_0 = 5$ /nm）で積がどう変わるか見ます。

```python
for step in [0.2, 0.1, 0.05, 0.01, 0.005]:
    xs = np.arange(-12, 12 + 1e-9, step)
    dxs, dks = spreads(xs, gauss(xs, 0.5, k0=5.0))
    print(f"点の間隔 {step:5.3f} nm：ΔxΔp/ħ = {dxs * dks:.5f}")
```

間隔 0.2 nm では 0.27 と、下限 0.5 を大きく下回る値が出てしまいます。これは物理ではなく、計算の誤差です。波長 $2\pi/k_0 \approx 1.26$ nm の波を 6 点ほどでしか表せず、位相の回り方（運動量）を読み違えているのです。間隔を小さくすると 0.5 に近づき、0.005 nm では 0.4998 です。数値で「下限を破った」ように見えたら、まず刻みを疑いましょう。

### やってみよう

`cases` に「調和振動子 n = 5」を足して、積が $5.5$ になるか確かめましょう。また、ガウス波束の `x0` を 3 nm にずらしても積が変わらないことも確かめましょう。

## 狭い波の固まりほど、運動量が広がる（フーリエの関係）

$\Delta x\,\Delta p \ge \hbar/2$ が成り立つわけを、まず波の見方で見ます。第7回で見たように、どんな波動関数も平面波 $e^{ikx}$ の重ね合わせ

$$
\psi(x) = \frac{1}{\sqrt{2\pi}}\int\phi(k)\,e^{ikx}\,dk, \qquad \phi(k) = \frac{1}{\sqrt{2\pi}}\int\psi(x)\,e^{-ikx}\,dx
$$

で書け（フーリエ変換。結果だけ使います）、$|\phi(k)|^2$ が波数 $k$（運動量 $p = \hbar k$）の確率密度です。場所の狭い所にだけ山のある形を作るには、たくさんの違う波数の波を重ねて、山の外で打ち消し合わせなければなりません。だから、$|\psi|^2$ が狭いほど $|\phi|^2$ は広くなります。

幅の違うガウス波束と、「2つの山」の重ね合わせ（$x = \pm2$ nm に幅 0.5 nm のガウス関数を置いて足したもの）で、$|\psi(x)|^2$ と $|\phi(k)|^2$ を並べて描きます。$\phi(k)$ は、第7回・第11回と同じく、積分を数値で計算します。

```python
def to_k(x, psi, k):
    """φ(k) = (1/√(2π)) ∫ ψ(x) e^{-ikx} dx を数値積分で求める（psi は規格化してあるとする）"""
    return trapezoid(psi[None, :] * np.exp(-1j * np.outer(k, x)), x, axis=1) / np.sqrt(2 * np.pi)

xs = np.arange(-8, 8 + 1e-9, 0.01)             # 位置 [nm]
ks = np.linspace(-8, 8, 801)                   # 波数 [1/nm]
two_humps = gauss(xs, 0.5, x0=2.0) + gauss(xs, 0.5, x0=-2.0)
two_humps /= np.sqrt(trapezoid(np.abs(two_humps)**2, xs))
shapes = [("ガウス σ = 0.25 nm", gauss(xs, 0.25)),
          ("ガウス σ = 0.5 nm", gauss(xs, 0.5)),
          ("ガウス σ = 1.5 nm", gauss(xs, 1.5)),
          ("2つの山（±2 nm、各 σ = 0.5 nm）", two_humps)]

fig, axes = plt.subplots(len(shapes), 2, figsize=(11, 9), sharex="col")
for row, (name, psi) in enumerate(shapes):
    phi = to_k(xs, psi, ks)
    dxs, dks = spreads(xs, psi)
    axes[row, 0].plot(xs, np.abs(psi)**2)
    axes[row, 0].set_ylabel("$|\\psi|^2$ [1/nm]")
    axes[row, 0].set_title(f"{name}：Δx = {dxs:.2f} nm", fontsize=10)
    axes[row, 1].plot(ks, np.abs(phi)**2, color="C1")
    axes[row, 1].set_ylabel("$|\\phi|^2$ [nm]")
    axes[row, 1].set_title(f"Δk = {dks:.2f} /nm、ΔxΔk = {dxs * dks:.2f}", fontsize=10)
    print(f"{name}：∫|φ|²dk = {trapezoid(np.abs(phi)**2, ks):.4f}、Δx = {dxs:.3f} nm、Δk = {dks:.3f} /nm、積 = {dxs * dks:.3f}")
axes[-1, 0].set_xlabel("位置 x [nm]")
axes[-1, 1].set_xlabel("波数 k = p/ħ [1/nm]")
for ax in axes.flat:
    ax.grid(True)
plt.tight_layout()
plt.show()
```

- ガウス波束では、$|\psi|^2$ の幅を 0.25 nm → 0.5 nm → 1.5 nm と広げると、$|\phi|^2$ の幅は 2 /nm → 1 /nm → 0.33 /nm と狭くなります。積はいつも 0.5 です（ガウス関数をフーリエ変換すると、またガウス関数になり、幅が逆数になるためです）
- 2つの山の状態は、$\Delta x \approx 2.06$ nm と広がっていますが、$\Delta k \approx 1.0$ /nm で、幅 0.5 nm の山1つのときとほとんど同じです。$|\phi|^2$ には、2つの山からの波の干渉による細かいしまが付いています。積は約 2.06 で、下限の 4 倍もあります

2つ目の結果は大事です。不確定性関係は **下限** を決めているだけで、「位置が広がっていれば運動量は決まっている」とは言っていません。位置も運動量も両方広がった状態は、いくらでもあります。

ここで使ったのは、量子力学ではなく「波とフーリエ変換」の性質だけです。どんな波でも、場所の幅 $\Delta x$ と波数の幅 $\Delta k$（どちらも $|\ |^2$ の標準偏差で測る）には $\Delta x\,\Delta k \ge 1/2$ が成り立ちます。時間についても同じで、短い音（手をたたいた「パン」という音）や短い電波のパルスは、いろいろな振動数を含みます（教材3 第15回「波の固まりの進み方（波束と群速度）」）。量子力学で新しいのは、ド・ブロイの関係 $p = \hbar k$ で、**波数の広がりが運動量の広がりそのもの** だということです。

### やってみよう

2つの山の距離を `x0=2.0` から `x0=4.0` に広げると、$\Delta x$、$\Delta k$、$|\phi|^2$ のしまの間隔はどう変わるでしょうか（しまの間隔は、山の距離 $d$ について $2\pi/d$ になるはずです）。

## なぜ $\hbar/2$ より小さくできないのか：ロバートソンの不等式

次に、数値の例ではなく、どんな状態でも成り立つことを導きます。位置と運動量に限らず、測れる量（エルミートな演算子）$\hat A$、$\hat B$ について

$$
\Delta A\,\Delta B \ge \frac{1}{2}\bigl|\langle[\hat A, \hat B]\rangle\bigr|
$$

が成り立ちます。これを **ロバートソンの不等式** といいます。$[\hat A, \hat B] = \hat A\hat B - \hat B\hat A$ は第11回の交換子です。

### 導き方（2次不等式の判別式）

第13回の書き方を使います。平均からのずれを $\delta A = \hat A - \langle A\rangle$、$\delta B = \hat B - \langle B\rangle$ とすると、$\langle\delta A^2\rangle = (\Delta A)^2$、$\langle\delta B^2\rangle = (\Delta B)^2$ で、$[\delta A, \delta B] = [\hat A, \hat B]$ です（数を引いても交換子は変わりません）。

エルミートな演算子どうしの交換子は、エルミートな演算子に $i$ を掛けた形をしています。$[\hat A, \hat B] = i\hat C$ と書くと $\hat C$ はエルミートで、$\langle C\rangle$ は実数です（たとえば $[\hat x, \hat p] = i\hbar$ なら $\hat C = \hbar$）。

ここで、実数 $\lambda$ を1つ選び、ベクトル $|\chi\rangle = (\delta A + i\lambda\,\delta B)|\psi\rangle$ を作ります。どんなベクトルも、長さの2乗は 0 以上なので $\langle\chi|\chi\rangle \ge 0$ です。$|\chi\rangle$ のブラは $\langle\psi|(\delta A - i\lambda\,\delta B)$ です（エルミートな演算子は、ブラの側に移しても変わらず、$i$ だけが $-i$ になります）。展開すると

$$
\langle\chi|\chi\rangle = \langle\delta A^2\rangle + \lambda^2\langle\delta B^2\rangle + i\lambda\langle\delta A\,\delta B - \delta B\,\delta A\rangle = (\Delta A)^2 + \lambda^2(\Delta B)^2 - \lambda\langle C\rangle \ge 0
$$

となります（$i\lambda\cdot i\langle C\rangle = -\lambda\langle C\rangle$）。これは $\lambda$ の2次式で、**どんな実数 $\lambda$ でも 0 以上** です。高校の数学で習ったように、2次式 $a\lambda^2 + b\lambda + c$（$a > 0$）がいつも 0 以上になるのは、判別式 $b^2 - 4ac \le 0$ のときです。ここでは $a = (\Delta B)^2$、$b = -\langle C\rangle$、$c = (\Delta A)^2$ なので

$$
\langle C\rangle^2 - 4(\Delta A)^2(\Delta B)^2 \le 0 \quad\Longrightarrow\quad \Delta A\,\Delta B \ge \frac{|\langle C\rangle|}{2} = \frac{|\langle[\hat A, \hat B]\rangle|}{2}
$$

が出ます（$\Delta B = 0$ のときは2次式ではなく1次式 $(\Delta A)^2 - \lambda\langle C\rangle$ になり、これがどんな $\lambda$ でも 0 以上なのは $\langle C\rangle = 0$ のときだけなので、やはり $0 \ge 0$ で成り立ちます）。使ったのは「長さの2乗は 0 以上」と「2次式の判別式」だけです。

位置と運動量では $[\hat x, \hat p] = i\hbar$ で、$\langle[\hat x, \hat p]\rangle = i\hbar\langle\psi|\psi\rangle = i\hbar$ なので、どんな状態でも

$$
\Delta x\,\Delta p \ge \frac{\hbar}{2}
$$

です。$\hbar/2$ の「2」は、判別式の「4」から来ています。判別式の計算を SymPy でも確かめておきます。

```python
lam, dA, dB, Cm = sp.symbols("lambda Delta_A Delta_B C", real=True)
quad = dA**2 + lam**2 * dB**2 - lam * Cm          # <χ|χ> を λ の2次式として書いたもの
print("λ について整理：", sp.collect(sp.expand(quad), lam))
print("判別式 b² - 4ac =", sp.discriminant(quad, lam))
lam_min = sp.solve(sp.diff(quad, lam), lam)[0]     # いちばん小さくなる λ
print("いちばん小さくなる λ =", lam_min, "、そのときの値 =", sp.simplify(quad.subs(lam, lam_min)))
```

2次式のいちばん小さい値は $(\Delta A)^2 - \langle C\rangle^2/(4(\Delta B)^2)$ で、これが 0 以上であることが、不等式そのものです。

（なお、この導き方で捨てた項を残すと、もう少し強い不等式（シュレーディンガーの不等式）が出ます。この回では使いません。）

### 等号になるのは、ガウス波束のときだけ

等号 $\Delta x\,\Delta p = \hbar/2$ になるのは、2次式のいちばん小さい値がちょうど 0、つまり、ある実数 $\lambda > 0$ で $|\chi\rangle = 0$ になるときです。位置と運動量でこれを書くと（$x_0 = \langle x\rangle$、$p_0 = \langle p\rangle$）

$$
\bigl(x - x_0\bigr)\psi + i\lambda\left(-i\hbar\frac{d\psi}{dx} - p_0\psi\right) = 0
$$

という、1階の微分方程式になります。SymPy で解きます。

```python
x_s = sp.symbols("x", real=True)
x0_s, p0_s = sp.symbols("x_0 p_0", real=True)
lam_p, hb = sp.symbols("lambda hbar", positive=True)
psi_f = sp.Function("psi")
eq = sp.Eq((x_s - x0_s) * psi_f(x_s) + sp.I * lam_p * (-sp.I * hb * psi_f(x_s).diff(x_s) - p0_s * psi_f(x_s)), 0)
sol = sp.dsolve(eq)
print(sol)
print("指数の部分を整理：", sp.expand(sp.log(sol.rhs / sp.Symbol("C1")), force=True))
```

答えは、定数の因子を除いて $\psi \propto \exp\!\left[-\dfrac{(x - x_0)^2}{2\lambda\hbar} + \dfrac{ip_0x}{\hbar}\right]$ で、$\lambda\hbar = 2\sigma^2$ と置けば、第7回のガウス波束そのものです（位相の部分が $p_0x/\hbar$ という $x$ の1次式のもの）。つまり **$\Delta x\,\Delta p = \hbar/2$ になる状態は、ガウス波束だけ** で、ほかのどんな形でも積はそれより大きくなります。前の節の表で、ガウス関数の形の状態だけが 0.500 だったのは、このためです。

第7回では、時間がたつとガウス波束が広がり、$\sigma_x\sigma_p$ が $\hbar/2$ より大きくなることを見ました。広がったガウス波束は、位相に $x^2$ の項が付く（場所によって波数が違う）ので、上の形から外れるのです。

### 3次元では

3次元では、同じ向きの位置と運動量の組ごとに $\Delta x\,\Delta p_x \ge \hbar/2$、$\Delta y\,\Delta p_y \ge \hbar/2$、$\Delta z\,\Delta p_z \ge \hbar/2$ が成り立ちます。違う向きの組、たとえば $x$ と $p_y$ は交換する（$[\hat x, \hat p_y] = 0$）ので、ロバートソンの不等式の右辺は 0 で、両方を同時にいくらでも小さくできます。

### やってみよう

上の SymPy の `quad` で、`Cm` に数を入れ（たとえば `quad.subs({Cm: 1, dB: 1})`）、`dA` を 0.4 と 0.6 にして、$\lambda$ の2次式のグラフ（`sp.plot(..., (lam, -2, 2))`）が横軸より下に出るかどうかを見ましょう。下に出るのはどちらでしょうか。

## $2\times2$ の行列で確かめる：スピンと偏光

ロバートソンの不等式は、位置と運動量だけのものではありません。第13回で扱った $2\times2$ の行列でも確かめられます。行列なら、たくさんの状態を乱数で作って、片っ端から調べられます。

電子のスピン（電子がもつ小さな磁石のような性質。第2部 第19回「小さな磁石としての電子（スピン）」）の $x$、$y$、$z$ の向きの成分は、第12回のパウリ行列を使って $S_x = \frac{\hbar}{2}\sigma_x$、$S_y = \frac{\hbar}{2}\sigma_y$、$S_z = \frac{\hbar}{2}\sigma_z$ と表されます。$[\sigma_x, \sigma_y] = 2i\sigma_z$（第12回）なので、ロバートソンの不等式は

$$
\Delta\sigma_x\,\Delta\sigma_y \ge \bigl|\langle\sigma_z\rangle\bigr| \qquad \left(\text{スピンで書くと } \Delta S_x\,\Delta S_y \ge \frac{\hbar}{2}\bigl|\langle S_z\rangle\bigr|\right)
$$

です。でたらめな状態を 2000 個作って、左辺と右辺を比べます。

```python
sx = np.array([[0, 1], [1, 0]], dtype=complex)
sy = np.array([[0, -1j], [1j, 0]])
sz = np.array([[1, 0], [0, -1]], dtype=complex)

def mean(psi, A):
    """期待値 <ψ|A|ψ>（実数）"""
    return np.vdot(psi, A @ psi).real

def spread(psi, A):
    """ばらつき ΔA = √(<A²> - <A>²)"""
    return np.sqrt(max(mean(psi, A @ A) - mean(psi, A)**2, 0.0))

rng = np.random.default_rng(0)                    # 乱数を固定する
lhs, rhs = [], []
for _ in range(2000):
    psi = rng.normal(size=2) + 1j * rng.normal(size=2)
    psi /= np.linalg.norm(psi)                    # 長さ 1 にそろえる
    lhs.append(spread(psi, sx) * spread(psi, sy))
    rhs.append(abs(np.vdot(psi, (sx @ sy - sy @ sx) @ psi)) / 2)   # |<[σx, σy]>|/2
lhs, rhs = np.array(lhs), np.array(rhs)
print("[σx, σy] = 2iσz か →", np.allclose(sx @ sy - sy @ sx, 2j * sz))
print(f"左辺 - 右辺 の最小 = {np.min(lhs - rhs):.2e}（負なら不等式が破れている）")

plt.figure(figsize=(5.5, 5))
plt.plot(rhs, lhs, ".", ms=3, alpha=0.5, label="でたらめな状態 2000 個")
plt.plot([0, 1], [0, 1], "k--", label="等号（左辺 = 右辺）")
plt.xlabel("右辺 $|\\langle\\sigma_z\\rangle|$")
plt.ylabel("左辺 $\\Delta\\sigma_x\\,\\Delta\\sigma_y$")
plt.legend(loc="upper left")
plt.grid(True)
plt.show()
```

点はすべて点線（等号）の上か、それより上にあり、不等式は破れていません。

位置と運動量の場合との大きな違いに気をつけましょう。スピンでは、右辺 $|\langle\sigma_z\rangle|$ が **状態によって変わり**、0 になることもあります。たとえば $\sigma_x$ の固有ベクトル $(1, 1)/\sqrt2$ では、$\Delta\sigma_x = 0$ で、$\langle\sigma_z\rangle = 0$ なので不等式は $0 \ge 0$ です。交換しない量でも、片方のばらつきを 0 にできる状態はあるのです。

位置と運動量では、交換子 $i\hbar$ がただの数なので、右辺はどの状態でも $\hbar/2$ で、0 にはなりません。そのため、$\Delta x$ も $\Delta p$ も 0 にはできません（第12回で、有限の大きさの行列では $XP - PX = i\hbar\times(\text{単位行列})$ にできないことを見ました。これも同じことの別の見方で、有限の行列なら $X$ の固有ベクトルで $\Delta X = 0$ の状態が作れてしまい、下限 $\hbar/2$ と矛盾します）。

### 偏光で見ると

第13回では、光子の偏光を $|H\rangle = (1, 0)$（横）、$|V\rangle = (0, 1)$（縦）で表しました。$0°/90°$ の偏光板で測る量（横なら $+1$、縦なら $-1$）は $\sigma_z$、$45°/135°$ の偏光板で測る量は $\sigma_x$ です（第13回の例題1）。$[\sigma_z, \sigma_x] = 2i\sigma_y$ なので

$$
\Delta\sigma_z\,\Delta\sigma_x \ge \bigl|\langle\sigma_y\rangle\bigr|
$$

です。$\sigma_y$ の固有ベクトル $(1, \pm i)/\sqrt2$ は、縦と横の成分が $90°$ ずれて振動する **円偏光**（電場の向きが回る光）です。角度 $\theta$ の直線偏光 $(\cos\theta, \sin\theta)$ と円偏光で調べます。

```python
thetas = np.radians(np.linspace(0, 180, 181))
lhs_lin = [spread(np.array([np.cos(t), np.sin(t)], dtype=complex), sz) *
           spread(np.array([np.cos(t), np.sin(t)], dtype=complex), sx) for t in thetas]
rhs_lin = [abs(mean(np.array([np.cos(t), np.sin(t)], dtype=complex), sy)) for t in thetas]

circ = np.array([1, 1j]) / np.sqrt(2)             # 円偏光
print(f"円偏光：Δσz = {spread(circ, sz):.3f}、Δσx = {spread(circ, sx):.3f}、|<σy>| = {abs(mean(circ, sy)):.3f}")

plt.figure(figsize=(7, 3.5))
plt.plot(np.degrees(thetas), lhs_lin, label="$\\Delta\\sigma_z\\,\\Delta\\sigma_x$")
plt.plot(np.degrees(thetas), rhs_lin, "--", label="$|\\langle\\sigma_y\\rangle|$（直線偏光ではいつも 0）")
plt.xlabel("直線偏光の向き $\\theta$ [°]")
plt.ylabel("ばらつきの積")
plt.legend(loc="upper right")
plt.grid(True)
plt.show()
```

直線偏光では右辺はいつも 0 で、$\theta = 0°, 45°, 90°$ などでは、片方の偏光板で測った結果が決まっている（ばらつき 0）ので、積も 0 です。その間の向きでは、どちらで測っても結果がばらつきます。円偏光では、$\Delta\sigma_z = \Delta\sigma_x = 1$（縦横で測っても斜めで測っても、半々でばらつく）で、$|\langle\sigma_y\rangle| = 1$ なので、ちょうど等号です。

### やってみよう

楕円偏光 `np.array([np.cos(0.3), 1j * np.sin(0.3)])` で、$\Delta\sigma_z\,\Delta\sigma_x$ と $|\langle\sigma_y\rangle|$ を計算しましょう。等号になっているでしょうか。

## 不確定性関係は「測り方が下手だから」ではない

不確定性関係は、ときどき「位置を測ろうとして光を当てると、その光で電子がはね飛ばされて運動量が乱れるので、両方を正確に測れない」という話で説明されます。これは 1927 年にハイゼンベルク自身が使った考え（**ハイゼンベルクの顕微鏡** と呼ばれる思考実験）ですが、この回の $\Delta x\,\Delta p \ge \hbar/2$ が言っていることとは別の話です。

この回の $\Delta x$、$\Delta p$ は、**同じ状態に用意したたくさんの粒子** について、位置を測ったときの値のばらつきと、運動量を測ったときの値のばらつきです。同じ粒子の位置と運動量を続けて測る必要はありません。半分の粒子では位置だけを、残りの半分では運動量だけを測れば、それぞれのばらつきが出ます。1回1回の測定をどれだけ精密にしても、ばらつきは状態 $\psi$ が決めているので、減りません。乱数でまねてみます。調和振動子の $n = 1$ の状態（$\Delta x\,\Delta p = 1.5\hbar$）で、2000 個の粒子の位置を、別の 2000 個の粒子の波数を、それぞれ確率密度 $|\psi(x)|^2$、$|\phi(k)|^2$ に従って測ったことにします（測る装置の誤差は 0 とします）。

```python
x_grid = np.arange(-8, 8 + 1e-9, 0.01)            # [nm]
k_grid = np.linspace(-8, 8, 1601)                 # [1/nm]
psi1 = ho_state(1, x_grid)
rho_x = np.abs(psi1)**2
rho_k = np.abs(to_k(x_grid, psi1, k_grid))**2
print(f"∫|ψ|²dx = {trapezoid(rho_x, x_grid):.5f}、∫|φ|²dk = {trapezoid(rho_k, k_grid):.5f}")

rng = np.random.default_rng(1)
n_each = 2000
x_meas = rng.choice(x_grid, size=n_each, p=rho_x / rho_x.sum())   # 位置だけを測った 2000 個
k_meas = rng.choice(k_grid, size=n_each, p=rho_k / rho_k.sum())   # 波数だけを測った別の 2000 個
print(f"測った値の標準偏差：Δx = {x_meas.std():.4f} nm、Δk = {k_meas.std():.4f} /nm、積 = {x_meas.std() * k_meas.std():.3f}")
print(f"式：Δx = ℓ√1.5 = {ell * np.sqrt(1.5):.4f} nm、Δk = √1.5/ℓ = {np.sqrt(1.5) / ell:.4f} /nm、積 = 1.5")

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
axes[0].hist(x_meas, bins=60, density=True, alpha=0.6, label="測った位置（2000 個）")
axes[0].plot(x_grid, rho_x, "k", label="$|\\psi(x)|^2$")
axes[0].set_xlabel("位置 x [nm]")
axes[0].set_ylabel("確率密度 [1/nm]")
axes[1].hist(k_meas, bins=60, density=True, alpha=0.6, color="C1", label="測った波数（別の 2000 個）")
axes[1].plot(k_grid, rho_k, "k", label="$|\\phi(k)|^2$")
axes[1].set_xlabel("波数 k = p/ħ [1/nm]")
axes[1].set_ylabel("確率密度 [nm]")
for ax in axes:
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True)
plt.tight_layout()
plt.show()
```

1つずつの測定値は、どれも誤差 0 の「正確な」値ですが、集めると $|\psi|^2$ と $|\phi|^2$ の形にばらつき、積は約 1.5 になります。ばらつきは、測り方ではなく状態の性質です。もっと上手な装置を作っても、この状態のままでは積を $1.5\hbar$ より小さくはできませんし、どんな状態を用意しても $\hbar/2$ より小さくはできません。

では、測ると状態が乱れる、という話はどうなったのでしょうか。それは「1つの粒子の位置を誤差 $\varepsilon$ で測ったとき、その後の運動量がどれだけ乱れるか（$\eta$）」という、**別の問い** です。ハイゼンベルクは 1927 年に、$\varepsilon\,\eta$ にもプランク定数くらいの下限があると考えました。2003 年に小澤正直は、誤差と乱れを、測る前の状態ごとに決まる量として定義すると、$\varepsilon\,\eta \ge \hbar/2$ の形はいつも成り立つわけではないことを示し、かわりに、どんな測り方でも成り立つ

$$
\varepsilon\,\eta + \varepsilon\,\Delta p + \Delta x\,\eta \ge \frac{\hbar}{2}
$$

という不等式を示しました（$\Delta x$、$\Delta p$ は測る前の状態のばらつき）。2012 年には、位置と運動量ではなく、中性子のスピンの2つの向きの成分（エアハルトら）や光子の偏光（ロゼマら）について、同じ形の不等式が実験で調べられ、ハイゼンベルクの形の下限を下回る場合でも、小澤の形は成り立つことが確かめられました。ただし、「誤差」と「乱れ」を、測る装置の性能として（どんな状態に使ったときにもいちばん悪い場合で）定義すると、位置と運動量について $\varepsilon\,\eta \ge \hbar/2$ の形の不等式が成り立つことを示した研究もあり（2013 年、ブッシュ、ラハティ、ヴェルナー）、どの定義が適切かについては研究者の間で議論があります。この教材では深入りせず、**この回の $\Delta x\,\Delta p \ge \hbar/2$ は、状態のばらつきについての、証明された関係** であることだけを押さえておきます。

もう1つ、「電子は本当は位置も運動量も決まった値をもっていて、私たちが知らないだけ」と読むのも、ふつうの量子力学の読み方ではありません。この教材の書き方では、状態 $\psi$ そのものがばらつきを含んでいて、それより細かい「本当の値」は状態に入っていません。測る前に値が本当はどうなっているかは、第13回で書いた解釈の問題で、今も議論があります。どの解釈でも、ここで計算したばらつきと実験の結果は同じです。

### やってみよう

`ho_state(1, ...)` を `ho_state(0, ...)`（いちばん下の状態）に変えて、測った値の積が 0.5 に近くなるか確かめましょう。`n_each` を 200 に減らすと、積はどれくらいばらつくでしょうか（乱数の種 `default_rng(1)` の数を変えて何回か試しましょう）。

## 実例：不確定性関係で大きさとエネルギーを見積もる

不確定性関係を使うと、シュレーディンガー方程式を解かなくても、原子の大きさやいちばん低いエネルギーのおおよその値が分かります。

### 調和振動子：ゼロ点エネルギーの下限（きちんと言える例）

第10回では、ガウス関数の形の波動関数だけを考えて、幅を変えるとエネルギーがいちばん低くなるのは $\frac12\hbar\omega$ であることを見ました。不確定性関係を使うと、**どんな形の状態でも** エネルギーが $\frac12\hbar\omega$ を下回れないことが言えます。

$\langle p^2\rangle = (\Delta p)^2 + \langle p\rangle^2 \ge (\Delta p)^2$、同じく $\langle x^2\rangle \ge (\Delta x)^2$ なので、

$$
\langle E\rangle = \frac{\langle p^2\rangle}{2m} + \frac12 m\omega^2\langle x^2\rangle \ge \frac{(\Delta p)^2}{2m} + \frac12 m\omega^2(\Delta x)^2 \ge 2\sqrt{\frac{(\Delta p)^2}{2m}\cdot\frac{m\omega^2(\Delta x)^2}{2}} = \omega\,\Delta x\,\Delta p \ge \frac12\hbar\omega
$$

です。2つ目の $\ge$ は高校の数学の「相加平均 ≥ 相乗平均」（$a + b \ge 2\sqrt{ab}$）、最後が不確定性関係です。下限 $\frac12\hbar\omega$ は、第10回のいちばん低いエネルギーにちょうど一致します。いちばん下の状態は、不等式の等号がすべて成り立つ状態（平均が 0 で、ガウス関数の形）なのです。

### 箱の中の粒子：下限は出るが、ゆるい

幅 $L$ の箱の中にいる粒子では、位置のばらつきは $\Delta x \le L/2$ です（区間 $[0, L]$ の中の分布の標準偏差がいちばん大きくなるのは、確率を両端に半分ずつ置いたときで、$L/2$）。すると $\Delta p \ge \hbar/(2\Delta x) \ge \hbar/L$ で、エネルギーは

$$
\langle E\rangle = \frac{\langle p^2\rangle}{2m} \ge \frac{(\Delta p)^2}{2m} \ge \frac{\hbar^2}{2mL^2}
$$

です。本当のいちばん低いエネルギーは $E_1 = \pi^2\hbar^2/(2mL^2)$（第6回）なので、下限は正しいのですが、$\pi^2 \approx 10$ 倍もゆるい値です。不確定性関係は「0 にはなれない」ことをきちんと言えますが、いつもぴったりの値をくれるわけではありません。

### 水素原子：原子の大きさとエネルギーの見積もり（おおよその値）

水素原子の電子が、原子核から距離 $r$ くらいの範囲にいるとします。位置のばらつきが $r$ くらいなので、運動量は $p \sim \hbar/r$ くらいにばらつき、運動エネルギーは $\hbar^2/(2mr^2)$ くらいです（「$\sim$」は、桁が合う程度に等しい、という意味）。位置エネルギーは $-e^2/(4\pi\varepsilon_0 r)$ くらいです。合わせて

$$
E(r) \approx \frac{\hbar^2}{2mr^2} - \frac{e^2}{4\pi\varepsilon_0\,r}
$$

で、$r$ を変えてこれがいちばん低くなる所を探します。

```python
ke2 = e**2 / (4 * np.pi * const.epsilon_0)    # e²/(4πε0) [J·m]
r = np.linspace(0.005, 0.3, 2000) * nm        # 距離 [m]
KE = hbar**2 / (2 * m_e * r**2) / e           # 運動エネルギーの見積もり [eV]
PE = -ke2 / r / e                             # 位置エネルギー [eV]
E_r = KE + PE
i_min = np.argmin(E_r)
print(f"いちばん低くなる r = {r[i_min] / nm:.4f} nm（ボーア半径 a0 = {a0 / nm:.4f} nm）、そのとき E = {E_r[i_min]:.2f} eV")

# 式で：dE/dr = 0 から r = ħ²/(m e²/(4πε0)) = a0、E = -m (e²/(4πε0))² / (2ħ²)
r_best = hbar**2 / (m_e * ke2)
E_best = -m_e * ke2**2 / (2 * hbar**2) / e
print(f"式：r = {r_best / nm:.5f} nm、E = {E_best:.3f} eV")
# 運動量の見積もりを p ~ ħ/(2r) にすると
print(f"p ~ ħ/(2r) とすると：r = {r_best / 4 / nm:.4f} nm、E = {4 * E_best:.1f} eV")

plt.figure(figsize=(8, 4.5))
plt.plot(r / nm, KE, "--", label="運動エネルギー $\\hbar^2/(2mr^2)$")
plt.plot(r / nm, PE, "--", label="位置エネルギー $-e^2/(4\\pi\\varepsilon_0 r)$")
plt.plot(r / nm, E_r, "k", lw=2, label="合計")
plt.axvline(a0 / nm, color="gray", lw=1)
plt.ylim(-60, 60)
plt.xlabel("電子のいる範囲の大きさ r [nm]")
plt.ylabel("エネルギー [eV]")
plt.title("水素原子のエネルギーの見積もり")
plt.legend(loc="upper right")
plt.grid(True)
plt.show()
```

いちばん低くなるのは $r = a_0 \approx 0.0529$ nm で、エネルギーは $-13.6$ eV です。どちらも、第11回で見た水素原子のいちばん低い状態の値（ボーア半径と $-13.6$ eV）にぴったり合いました。ただし、**ぴったり合ったのは半分は運のよさ** です。運動量の見積もりを $p \sim \hbar/(2r)$ にすると、大きさは $a_0/4$、エネルギーは $-54$ eV になります。「〜くらい」の見積もりでは、係数 2 や 4 の違いは決められません。言えるのは、原子の大きさが 0.1 nm くらい、結びつきのエネルギーが 10 eV くらい、という **桁** です。これが、さまざまな原子の大きさがどれも 0.1 nm くらいで、化学反応のエネルギーが数 eV くらいである理由の、おおもとです。

本物の水素原子のいちばん低い状態（第11回の $\psi = e^{-r/a_0}/\sqrt{\pi a_0^3}$）で、1つの向き（$x$ の向き）の $\Delta x\,\Delta p_x$ を計算しておきます。向きによらない状態なので、$\langle x^2\rangle = \langle r^2\rangle/3$、$\langle p_x^2\rangle = \langle p^2\rangle/3$ で、$\langle x\rangle = \langle p_x\rangle = 0$ です。$\langle p^2\rangle = 2m\langle T\rangle$ は第11回で求めた運動エネルギーの期待値から出ます。

```python
r_s, a_s = sp.symbols("r a_0", positive=True)
psi_1s = sp.exp(-r_s / a_s) / sp.sqrt(sp.pi * a_s**3)
shell = 4 * sp.pi * r_s**2                                       # 薄い球の殻の体積 4πr²dr
r2 = sp.integrate(r_s**2 * psi_1s**2 * shell, (r_s, 0, sp.oo))   # <r²>
p2 = hb**2 * sp.integrate(sp.diff(psi_1s, r_s)**2 * shell, (r_s, 0, sp.oo))   # <p²> = ħ²∫|∇ψ|²dV（第11回）
print("<r²> =", r2, "、 <p²> =", p2)
print("Δx Δp_x =", sp.simplify(sp.sqrt(r2 / 3) * sp.sqrt(p2 / 3)), "≈", float(1 / sp.sqrt(3)), "ħ")
```

$\Delta x = a_0$、$\Delta p_x = \hbar/(\sqrt3\,a_0)$ で、積は $\hbar/\sqrt3 \approx 0.577\hbar$ です。下限 $\hbar/2$ より 15% ほど大きいだけで、水素原子のいちばん低い状態は、ばらつきの積が下限にかなり近い状態です（ガウス関数の形ではないので、ちょうど下限にはなりません）。

### 電子が原子核に落ちないわけ

古典の電磁気学では、原子核のまわりを回る電子は、光（電磁波）を出してエネルギーを失い、らせんを描いて原子核に落ちてしまうはずです。古典の計算でその時間を見積もると、約 $1.6\times10^{-11}$ s（半径 $a_0$ から、円運動を保ったまま少しずつ縮むとし、加速する電荷が出す光の強さの式（ラーモアの式）を使うと $a_0^3/(4r_e^2c)$。$r_e \approx 2.8\times10^{-15}$ m は古典電子半径と呼ばれる長さ。結果だけ使います）しかありません。実際の原子は壊れません。

```python
r_e = const.physical_constants["classical electron radius"][0]   # 古典電子半径 [m]
t_fall = a0**3 / (4 * r_e**2 * c)
print(f"古典の電子が a0 から原子核に落ちるまでの時間 ≈ {t_fall:.2e} s")
```

上のグラフが、量子力学での答えのおおもとを示しています。電子を原子核に近づける（$r$ を小さくする）と、位置エネルギーは $-1/r$ で下がりますが、運動エネルギーは不確定性関係のため $1/r^2$ で上がり、$r$ が小さい所では上がるほうが勝ちます。そのため、エネルギーがいちばん低くなるのは $r \approx a_0$ で、それより小さく縮むとかえってエネルギーが上がってしまいます。いちばん低い状態の電子は、それ以上エネルギーを下げようがないので、光を出して落ちていくこともありません（いちばん低い定常状態は、光を出しません）。

ただし、これは見積もりです。「どんな状態でもエネルギーが $-13.6$ eV より下がらない」ことをきちんと示すには、3次元のシュレーディンガー方程式を解くか（第2部 第18回「水素原子」）、不確定性関係よりも強い不等式を使う必要があります。

### やってみよう

水素原子の見積もりで、電子の質量 `m_e` を2倍にすると、大きさとエネルギーはどう変わるでしょうか。式 $r = \hbar^2/(m\,e^2/(4\pi\varepsilon_0))$ から先に予想してから、動かして確かめましょう。

## エネルギーと時間について一言

位置と運動量の関係とよく並べて、「エネルギーと時間の不確定性関係 $\Delta E\,\Delta t \gtrsim \hbar$」という言い方を見かけます。これは、**位置と運動量と同じ形の不等式ではありません**。時刻 $t$ は、測れる量の演算子ではなく、シュレーディンガー方程式の中の変数（どの瞬間の状態かを表す目盛り）なので、「時刻のばらつき $\Delta t$」をロバートソンの不等式に入れることはできないのです。

きちんと言えることを1つ導きます。ロバートソンの不等式で $\hat B = \hat H$（エネルギー）とし、第11回の $\dfrac{d\langle A\rangle}{dt} = \dfrac{1}{i\hbar}\langle[\hat A, \hat H]\rangle$ を使うと

$$
\Delta A\,\Delta E \ge \frac12\bigl|\langle[\hat A, \hat H]\rangle\bigr| = \frac{\hbar}{2}\left|\frac{d\langle A\rangle}{dt}\right|
$$

です。$\tau_A = \Delta A\big/\left|d\langle A\rangle/dt\right|$（$\langle A\rangle$ が、ばらつき $\Delta A$ の分だけ変わるのにかかる時間）と置くと

$$
\tau_A\,\Delta E \ge \frac{\hbar}{2}
$$

になります（1945 年にマンデルシュタムとタムが示しました）。ここでの $\Delta E$ は状態のエネルギーのばらつき、$\tau_A$ は「状態が目に見えて変わるのにかかる時間」で、時刻を測ったときのばらつきではありません。**エネルギーがばらついていない状態（定常状態）は、時間がたっても何も変わらない**（第4回の定常状態）のは、この式の極端な場合です。

同じ考えから、状態が元の状態と直交する（まったく別の状態になる）までには、少なくとも $\pi\hbar/(2\Delta E)$ の時間がかかることも示せます（ここでは結果だけ使います）。第6回の箱（幅 1 nm）の電子で、$\varphi_1$ と $\varphi_2$ を半分ずつ重ねた状態と、$\varphi_1$、$\varphi_2$、$\varphi_3$ を $1/3$ ずつ重ねた状態について、元の状態と重なっている割合 $|\langle\psi(0)|\psi(t)\rangle|^2 = \bigl|\sum_n|c_n|^2e^{-iE_nt/\hbar}\bigr|^2$ を描きます。

```python
L_box = 1.0                                                   # 箱の幅 [nm]
E_n = C_e * np.pi**2 * np.arange(1, 4)**2 / L_box**2          # E1, E2, E3 [eV]
t = np.linspace(0, 4, 1001)                                   # 時刻 [fs]
plt.figure(figsize=(8, 4))
for probs, name in [(np.array([0.5, 0.5, 0.0]), "φ1 と φ2 を半分ずつ"),
                    (np.array([1, 1, 1]) / 3, "φ1, φ2, φ3 を 1/3 ずつ")]:
    E_mean = np.sum(probs * E_n)
    dE = np.sqrt(np.sum(probs * E_n**2) - E_mean**2)         # エネルギーのばらつき [eV]
    overlap = np.abs(np.exp(-1j * np.outer(t, E_n) / hbar_eVfs) @ probs)**2
    t_limit = np.pi * hbar_eVfs / (2 * dE)                    # これより早くは直交できない時間 [fs]
    print(f"{name}：ΔE = {dE:.3f} eV、πħ/(2ΔE) = {t_limit:.3f} fs、重なりのいちばん小さい値 = {overlap.min():.4f}")
    line, = plt.plot(t, overlap, label=f"{name}（ΔE = {dE:.2f} eV）")
    plt.axvline(t_limit, color=line.get_color(), ls=":", lw=1.5)
plt.xlabel("時刻 t [fs]")
plt.ylabel("元の状態と重なる割合 $|\\langle\\psi(0)|\\psi(t)\\rangle|^2$")
plt.title("点線：πħ/(2ΔE)。それより前には重なりは 0 になれない")
plt.legend(loc="upper right", fontsize=9)
plt.grid(True)
plt.show()
```

2つの状態の重ね合わせでは、$\Delta E = (E_2 - E_1)/2 \approx 0.56$ eV で、ちょうど $\pi\hbar/(2\Delta E) \approx 1.83$ fs に重なりが 0 になります（等号）。3つの状態の重ね合わせは $\Delta E$ が大きく（約 1.2 eV）、重なりは速く減りますが、点線より前に 0 になることはありません（この例では、ちょうど 0 になる時刻はありません）。エネルギーが大きくばらついた状態ほど速く変われる、ということです。

身近な例は、光の色の幅です。原子の上の状態が平均の寿命 $\tau$ で光を出して下の状態に移るとき、出てくる光のエネルギーには $\Gamma = \hbar/\tau$ くらいの幅（**自然幅**。山の高さの半分の所で測った幅）があります（指数関数で減っていく振動をフーリエ変換すると出てくる関係で、結果だけ使います）。ナトリウムの黄色い光（波長 589 nm。トンネルの照明などに使われてきたナトリウムランプや、炎に食塩を入れたときの黄色）を出す 3p という状態の寿命は約 16 ns（測定値は 16.2 ns ほど）なので、

```python
tau_Na = 16e-9                                     # ナトリウムの 3p の状態の寿命 [s]（約 16 ns）
Gamma = hbar / tau_Na                              # エネルギーの幅 [J]
print(f"Γ = ħ/τ = {Gamma / e:.2e} eV、振動数にすると Γ/h = {Gamma / const.h / 1e6:.1f} MHz")
print(f"光そのものの振動数（波長 589 nm）= {c / 589e-9:.3e} Hz → 幅との比 {Gamma / const.h / (c / 589e-9):.1e}")
```

幅は約 $4\times10^{-8}$ eV、振動数で約 10 MHz で、光の振動数 $5\times10^{14}$ Hz の 1 億分の 2 ほどです。原子の光の色がとても鋭く決まっていることと、寿命が有限なので完全には鋭くないことが、両方分かります。

## 例題

### 例題1

ガウス波束 `gauss(x, sigma, k0, x0)` で、`sigma` を 0.1 nm、0.3 nm、1 nm、3 nm、`k0` を 0 と 2 /nm にして（全部で8通り）、`spreads` で $\Delta x\,\Delta k$ を計算しましょう。どれも 0.5 になるでしょうか。`sigma = 0.1` nm で値が 0.5 からずれるなら、なぜでしょうか（ヒント：点の間隔）。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。Python で、2つのリストのすべての組み合わせについて計算を繰り返すには、for 文をどう書けばよいですか。」

### 例題2

幅 1 nm の箱の定常状態 $\varphi_n$（$n = 1, \dots, 6$）について、$\Delta x\,\Delta p/\hbar$ を `spreads` で求め、式 $n\pi\sqrt{1/12 - 1/(2n^2\pi^2)}$ と比べましょう（$\Delta x = L\sqrt{1/12 - 1/(2n^2\pi^2)}$（第5回）、$\Delta p = n\pi\hbar/L$（第11回）から出る式です）。$n$ が大きくなると積が大きくなるのはなぜか、$\Delta x$ と $\Delta p$ のどちらが変わるのかで説明しましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。箱の中の粒子で、n が大きくなると位置のばらつきと運動量のばらつきは、それぞれどう変わりますか。」

### 例題3

スピン（2つの状態の系）の状態を、角度 $\theta$、$\varphi$ で $|\psi\rangle = (\cos(\theta/2),\ e^{i\varphi}\sin(\theta/2))$ と書きます。$\theta$ と $\varphi$ をいろいろ変えて、$\Delta\sigma_x\,\Delta\sigma_y$ と $|\langle\sigma_z\rangle|$ を計算し、(1) いつも $\Delta\sigma_x\,\Delta\sigma_y \ge |\langle\sigma_z\rangle|$ であること、(2) 等号になるのはどんな $\varphi$ のときか、を調べましょう。ヒント：$n_x = \langle\sigma_x\rangle$、$n_y = \langle\sigma_y\rangle$、$n_z = \langle\sigma_z\rangle$ とすると、この状態では $n_x^2 + n_y^2 + n_z^2 = 1$、$(\Delta\sigma_x)^2 = 1 - n_x^2$、$(\Delta\sigma_y)^2 = 1 - n_y^2$ です。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。(1 - a²)(1 - b²) と 1 - a² - b² の大きさを比べるには、どう式を変形すればよいですか。」

### 例題4

**ミュー粒子水素** は、水素原子の電子をミュー粒子（電子と同じ電荷で、約 207 倍重い粒子）に置きかえたものです。本文の水素原子の見積もり $E(r) \approx \hbar^2/(2mr^2) - e^2/(4\pi\varepsilon_0 r)$ の $m$ を、ミュー粒子と陽子の換算質量 $\mu = m_\mu m_p/(m_\mu + m_p)$（2つの粒子の動きを1つにまとめたときの質量。第10回の HCl でも使いました）に置きかえて、大きさ（fm、1 fm = $10^{-15}$ m）とエネルギー（eV）を見積もりましょう。ミュー粒子の質量は `const.physical_constants["muon mass"][0]`、陽子の質量は `const.m_p` です。陽子の大きさ（約 0.84 fm）と比べて、どう言えるでしょうか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。E(r) = A/r² - B/r がいちばん小さくなる r を、微分を使って求めるには、どうすればよいですか。」

## この回のポイント

- どんな状態でも $\Delta x\,\Delta p \ge \hbar/2$（$\Delta$ は標準偏差）。等号はガウス波束のときだけで、箱や調和振動子の上の状態ではもっと大きい。狭い波の固まりほど多くの波数の波を重ねる必要がある（フーリエの関係）ことと、$p = \hbar k$ から来る
- 交換しない量には $\Delta A\,\Delta B \ge |\langle[\hat A, \hat B]\rangle|/2$（ロバートソンの不等式）が成り立ち、「長さの2乗 ≥ 0」と2次式の判別式で導ける。$[\hat x, \hat p] = i\hbar$ はただの数なので下限はいつも $\hbar/2$、スピンや偏光では下限が状態によって変わり 0 にもなる
- 不確定性関係は測り方の下手さではなく、状態そのもののばらつきの性質（測ることによる乱れは別の問いで、今も研究と議論がある）。ゼロ点エネルギー $\frac12\hbar\omega$ の下限、原子の大きさ 0.1 nm と結びつきのエネルギー 10 eV の桁、電子が原子核に落ちないわけを説明できる。エネルギーと時間は同じ形の不等式ではなく、「状態が変わる速さ」と $\Delta E$ の関係として言える

## 解答

### 例題1の解答

```python
for k0 in [0.0, 2.0]:
    for sigma in [0.1, 0.3, 1.0, 3.0]:
        dxs, dks = spreads(x, gauss(x, sigma, k0=k0))
        print(f"k0 = {k0} /nm、σ = {sigma} nm：Δx = {dxs:.4f} nm、Δk = {dks:.4f} /nm、積 = {dxs * dks:.4f}")

# σ = 0.1 nm を、点の間隔を細かくしてもう一度
for step in [0.005, 0.001]:
    xf = np.arange(-3, 3 + 1e-9, step)
    dxs, dks = spreads(xf, gauss(xf, 0.1, k0=2.0))
    print(f"σ = 0.1 nm、点の間隔 {step} nm：積 = {dxs * dks:.5f}")
```

どの場合も積は 0.5 にとても近く、$\sigma$ にも $k_0$ にもよりません（$\Delta x = \sigma$、$\Delta k = 1/(2\sigma)$）。$\sigma = 0.1$ nm では、点の間隔 0.005 nm でも 0.5 から少しずれます（小数第4位あたり）。山の幅が狭いほど、$\psi$ の形が急に変わるので、同じ点の間隔では微分の誤差が大きくなるためです。点の間隔を 0.001 nm にすると、0.5 にさらに近づきます。$\sigma = 3$ nm でも少し小さく 0.4995 になります。こちらは微分の誤差ではなく、計算する範囲（$\pm12$ nm）が幅の4倍しかなく、山の裾が範囲の外に少しはみ出して、$\Delta x$ が小さめに出るためです（`x` の範囲を $\pm20$ nm に広げると 0.5 に近づきます）。

### 例題2の解答

```python
for n in range(1, 7):
    dxs, dks = spreads(xb, box_state(n, xb))
    formula = n * np.pi * np.sqrt(1 / 12 - 1 / (2 * n**2 * np.pi**2))
    print(f"n = {n}：Δx = {dxs:.4f} nm、Δk = {dks:.3f} /nm、積 = {dxs * dks:.4f}（式 {formula:.4f}）")
```

数値と式は小数第3位まで合います（小数第4位の小さなずれは、刻みの誤差です）。$n = 1$ で 0.568 と下限 0.5 にいちばん近く、$n = 2$ で 1.670、$n = 6$ では 5.40 になります。$\Delta x$ は $n$ が大きくなっても $L/\sqrt{12} \approx 0.289L$（箱の中に一様に広がった分布のばらつき）にすぐ近づき、ほとんど変わりません。一方 $\Delta p = n\pi\hbar/L$ は $n$ に比例して大きくなります。上の状態ほど波が細かく（波長 $2L/n$）、運動量の大きさ $n\pi\hbar/L$ が大きくなりますが、右向きと左向きが半々なので平均は 0 で、そのぶん運動量がばらつくのです。

### 例題3の解答

```python
worst = 1.0
for th in np.linspace(0, np.pi, 37):
    for ph in np.linspace(0, 2 * np.pi, 73):
        psi = np.array([np.cos(th / 2), np.exp(1j * ph) * np.sin(th / 2)])
        l = spread(psi, sx) * spread(psi, sy)
        r_ = abs(mean(psi, sz))
        worst = min(worst, l - r_)
print(f"(1) 左辺 - 右辺 のいちばん小さい値 = {worst:.2e}（0 以上なら不等式が成り立つ）")

th = np.radians(60)
for ph_deg in [0, 30, 45, 90, 180, 270]:
    ph = np.radians(ph_deg)
    psi = np.array([np.cos(th / 2), np.exp(1j * ph) * np.sin(th / 2)])
    print(f"θ = 60°、φ = {ph_deg:3d}°：Δσx Δσy = {spread(psi, sx) * spread(psi, sy):.4f}、|<σz>| = {abs(mean(psi, sz)):.4f}")
```

(1) どの $\theta$、$\varphi$ でも、左辺 − 右辺は 0 以上です（計算の丸めで $-10^{-16}$ くらいが出ることはあります）。(2) ヒントの式を使うと

$$
(\Delta\sigma_x\,\Delta\sigma_y)^2 = (1 - n_x^2)(1 - n_y^2) = 1 - n_x^2 - n_y^2 + n_x^2n_y^2 = n_z^2 + n_x^2n_y^2 \ge n_z^2
$$

なので、等号は $n_xn_y = 0$、つまり $\langle\sigma_x\rangle = 0$ か $\langle\sigma_y\rangle = 0$ のときです。この状態では $n_x = \sin\theta\cos\varphi$、$n_y = \sin\theta\sin\varphi$ なので、$\varphi = 0°, 90°, 180°, 270°$（または $\theta = 0°, 180°$）のときに等号になります。上の数値でも、$\varphi = 0°, 90°, 180°, 270°$ で左辺と右辺が一致し、$\varphi = 30°, 45°$ では左辺のほうが大きくなっています。

### 例題4の解答

```python
m_mu = const.physical_constants["muon mass"][0]     # ミュー粒子の質量 [kg]
m_p = const.m_p                                     # 陽子の質量 [kg]
mu = m_mu * m_p / (m_mu + m_p)                      # 換算質量 [kg]
r_mu = hbar**2 / (mu * ke2)                         # dE/dr = 0 から
E_mu = -mu * ke2**2 / (2 * hbar**2)
print(f"m_μ/m_e = {m_mu / m_e:.2f}、μ/m_e = {mu / m_e:.2f}")
print(f"大きさ r ≈ {r_mu / 1e-15:.0f} fm（ふつうの水素の a0 = {a0 / 1e-15:.0f} fm の 1/{a0 / r_mu:.0f}）")
print(f"エネルギー E ≈ {E_mu / e:.0f} eV（ふつうの水素の {E_mu / e / E_best:.0f} 倍）")
```

$E(r) = A/r^2 - B/r$ を微分して 0 と置くと $-2A/r^3 + B/r^2 = 0$ から $r = 2A/B$ で、$A = \hbar^2/(2\mu)$、$B = e^2/(4\pi\varepsilon_0)$ を入れると $r = \hbar^2/(\mu\,e^2/(4\pi\varepsilon_0))$ です。換算質量は電子の約 186 倍なので、大きさは $a_0$ の約 1/186 の約 285 fm、エネルギーは約 186 倍の約 $-2.5$ keV です（この値は、ふつうの水素の $-13.6$ eV を $\mu/m_e$ 倍したものです。シュレーディンガー方程式を解いた答えも、質量を換算質量に置きかえるとこの形になるので、見積もりがたまたま合ったことも含めて、ふつうの水素と同じことが言えます）。285 fm は陽子の大きさ約 0.84 fm の 300 倍以上ありますが、ふつうの水素（約 53000 fm）に比べるとずっと陽子に近く、ミュー粒子は陽子の大きさの影響を電子より強く受けます。そのため、ミュー粒子水素の光を精密に測ると、陽子の大きさを測ることができます（実際に、2010 年にミュー粒子水素の 2S と 2P という2つの状態のエネルギーの差をレーザーで測って、陽子の大きさが約 0.84 fm と求められました。それまでの値 約 0.88 fm より小さく、その後の測定も合わせて、今は 約 0.84 fm が使われています）。

次の回：第15回「通してやってみる」
