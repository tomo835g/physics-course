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

# 教材7「量子力学」第1部 第11回　測れる量と演算子、期待値

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/7_quantum/part1/11_operators.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

**この回でできるようになること**

- 位置・運動量・エネルギーを「関数を関数に変える決まり」（演算子）として書き、期待値 $\langle A\rangle = \int\psi^*\hat A\psi\,dx$ を SymPy と数値積分で計算する（運動量の期待値がいつも実数になるわけも見る）
- 演算子の固有状態では測るたびに同じ値が出て、重ね合わせでは値がばらつく（$E_n$ が出る確率が $|c_n|^2$）ことを、乱数の「測定」で確かめる
- 期待値の動きが古典力学の式に従うこと（エーレンフェストの定理）を数値で確かめ、順番を入れかえると結果が変わること（交換子 $[x, \hat p] = i\hbar$）を SymPy で確かめる

**先に済ませておく回**：第4回「シュレーディンガー方程式」（$p \to -i\hbar\,\partial/\partial x$、$E \to i\hbar\,\partial/\partial t$ の対応）、第5回「波動関数と確率（数学：確率の平均とばらつき）」（期待値と標準偏差、位置の期待値）、第6回「箱に閉じこめた粒子」（重ね合わせの係数 $c_n$）。第8回「シュレーディンガー方程式をコンピュータで解く」の差分法と、第10回「量子の振動（調和振動子）：エネルギーが等間隔に並ぶ」のコヒーレント状態も使いますが、使う関数はこの回でもう一度書くので、読んでいなくても動かせます

```python
# 先頭のセル：グラフで日本語を使うための準備
!pip install -q matplotlib-fontja
```

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib_fontja  # 日本語をグラフに出すため
import sympy as sp
from scipy import constants as const
from scipy.integrate import trapezoid, solve_ivp   # 数値積分、微分方程式を数値で解く関数
from scipy.linalg import eigh_tridiagonal          # 三重対角行列の固有値と固有ベクトルを求める関数

# 物理定数は scipy.constants の値（CODATA という国際的にまとめられた値）を使う
hbar = const.hbar    # ディラック定数 ħ = h/(2π) [J·s]
m_e = const.m_e      # 電子の質量 [kg]
e = const.e          # 電気素量 [C]（1 eV = e ジュール）
c = const.c          # 真空中の光の速さ [m/s]
alpha = const.alpha  # 微細構造定数（約 1/137）
a0 = const.physical_constants["Bohr radius"][0]   # ボーア半径 [m]
nm, fs = 1e-9, 1e-15 # 1 nm [m]、1 fs（フェムト秒）[s]

# 第8回・第10回と同じく、長さは nm、エネルギーは eV、時間は fs で測る
C_e = hbar**2 / (2 * m_e) / e / nm**2   # ħ²/(2m_e) [eV·nm²]
hbar_eVfs = hbar / e / fs               # ħ [eV·fs]
m_eV = hbar_eVfs**2 / (2 * C_e)         # 電子の質量 [eV·fs²/nm²]（= ħ²/(2C)）
p_unit = e * fs / nm                    # 運動量 1 eV·fs/nm を kg·m/s に直す数
print(f"ħ²/(2m_e) = {C_e:.6f} eV·nm²、ħ = {hbar_eVfs:.6f} eV·fs、m_e = {m_eV:.4f} eV·fs²/nm²")
print(f"運動量 1 eV·fs/nm = {p_unit:.4e} kg·m/s")
```

質量を eV·fs²/nm² で表すのは見慣れないかもしれませんが、こうしておくと、運動量 $p$ は eV·fs/nm、速さ $p/m$ は nm/fs（1 nm/fs = $10^6$ m/s）で出て、計算の途中で単位を直さずにすみます。

## この回の問い：運動量の平均は、波動関数のどこから読むのか

第5回「波動関数と確率（数学：確率の平均とばらつき）」では、$|\psi(x)|^2$ が位置の確率密度なので、位置の期待値（同じ状態に用意したものを何回も測ったときの平均）は

$$
\langle x\rangle = \int x\,|\psi(x)|^2\,dx
$$

で求まることを見ました。では、運動量の期待値 $\langle p\rangle$ はどう求めればよいでしょうか。$|\psi(x)|^2$ は「どこにいるか」の確率なので、そのままでは「どれくらいの速さで動いているか」は分かりません。たとえば、第7回「波の固まりが動き、広がる」の波束は、右に動くものも左に動くものも、ある瞬間の $|\psi|^2$ はまったく同じ山の形です。違いは、$\psi$ の **位相**（複素数の角度）が、場所とともにどちら向きに回っているかにあります。

この回では、運動量やエネルギーのように「測れる量」を、$\psi$ にはたらかせる **演算子** として表し、どんな量の期待値も同じ1つの式で計算できることを見ます。この考え方は、量子力学の骨組みそのものです。

この回では、次の順に進みます。

- 演算子とは何かを、SymPy で関数にはたらかせながら見る
- 期待値 $\langle A\rangle = \int\psi^*\hat A\psi\,dx$ で運動量の期待値を求め、それがいつも実数になるわけを見る（エルミートという性質）
- 演算子の固有状態と重ね合わせで、測った値がどうばらつくかを乱数で確かめる
- 期待値の動きが古典力学の式に従うこと（エーレンフェストの定理）を数値で確かめ、交換子を SymPy で計算する
- 実例として、水素原子の中の電子の運動エネルギーと速さを求める

## 演算子：関数を関数に変える決まり

**演算子** とは、関数を1つ受け取って、別の関数を返す決まりのことです。区別するために、記号の上に「^」（ハット）を付けて $\hat A$ のように書きます。たとえば

- 「2倍する」：$f(x) \to 2f(x)$
- 「$x$ を掛ける」：$f(x) \to x\,f(x)$
- 「$x$ で微分する」：$f(x) \to \dfrac{df}{dx}$

はどれも演算子です。数を受け取って数を返すのが「関数」なら、関数を受け取って関数を返すのが「演算子」です。Python の関数で書いてみます。

```python
x = sp.symbols("x", real=True)
f = sp.Function("f")(x)          # 形を決めない関数 f(x)

def times_two(g):
    return 2 * g

def times_x(g):
    return x * g

def d_dx(g):
    return sp.diff(g, x)

for g in [sp.sin(x), x**3, sp.exp(-x**2), f]:
    print(f"g = {g}：  2倍 → {times_two(g)}、  x を掛ける → {times_x(g)}、  微分 → {d_dx(g)}")
```

量子力学で出てくる演算子は、どれも **線形**（足し算と定数倍をそのまま通す）です：$\hat A(a f + b g) = a\hat A f + b\hat A g$。微分も $x$ を掛けるのも、この性質をもちます。一方で、演算子は **はたらかせる順番で結果が変わる** ことがあります。「微分してから $x$ を掛ける」と「$x$ を掛けてから微分する」を比べます。

```python
print("x を掛けてから微分：", sp.expand(d_dx(times_x(f))))
print("微分してから x を掛ける：", times_x(d_dx(f)))
print("差：", sp.simplify(d_dx(times_x(f)) - times_x(d_dx(f))))
```

積の微分の公式から $\dfrac{d}{dx}(xf) = f + x\dfrac{df}{dx}$ なので、2つの順番の差は $f$ そのものです。数の掛け算では $2 \times 3 = 3 \times 2$ ですが、演算子ではそうとは限りません。この「順番の違い」が、後で見る交換子と、第14回「位置と運動量は同時に決まらない（不確定性関係）」の出発点になります。

### やってみよう

`for g in [...]` のリストに `sp.cos(3 * x)` や `sp.log(x)` を足して、3つの演算子の結果を見ましょう。また、「2倍してから微分」と「微分してから2倍」では、差が出るでしょうか。

## 位置・運動量・エネルギーの演算子

第4回「シュレーディンガー方程式」では、平面波 $\psi = A\,e^{i(kx - \omega t)}$ で

$$
-i\hbar\frac{\partial\psi}{\partial x} = \hbar k\,\psi = p\,\psi
$$

となることから、「$-i\hbar\,\partial/\partial x$ をはたらかせると運動量 $p$ が前に出てくる」ことを見ました。量子力学では、これを一般の決まりとして、測れる量に演算子を対応させます（1次元の場合）。

| 量 | 演算子 | はたらき |
|---|---|---|
| 位置 $x$ | $\hat x$ | $x$ を掛ける |
| 運動量 $p$ | $\hat p = -i\hbar\dfrac{\partial}{\partial x}$ | $x$ で微分して $-i\hbar$ を掛ける |
| エネルギー | $\hat H = \dfrac{\hat p^2}{2m} + V(\hat x) = -\dfrac{\hbar^2}{2m}\dfrac{\partial^2}{\partial x^2} + V(x)$ | 2回微分したものと、$V(x)$ を掛けたものの和 |

エネルギーの演算子 $\hat H$ は **ハミルトニアン** と呼ばれます（第4回で、シュレーディンガー方程式の右辺をまとめた $\hat H\psi$ として名前だけ出てきました）。古典力学の $E = p^2/(2m) + V(x)$ の $p$ と $x$ を演算子に置きかえたものです。$\hat p^2$ は「$\hat p$ を2回はたらかせる」という意味で、$(-i\hbar)^2 = -\hbar^2$ なので $-\hbar^2\,\partial^2/\partial x^2$ になります。この書き方を使うと、シュレーディンガー方程式は短く

$$
i\hbar\frac{\partial\psi}{\partial t} = \hat H\psi
$$

と書けます。単位も確かめておきます。$\hat p\psi$ は $\hbar$（J·s）を長さ（m）で割ったものが掛かるので、$\mathrm{J\,s/m} = \mathrm{kg\,m/s}$ で、確かに運動量の単位です。

### 固有値の式：はたらかせても形が変わらない関数

演算子をはたらかせても、関数の形が変わらず、定数倍になるだけのことがあります。

$$
\hat A\,\varphi = a\,\varphi \qquad (a \text{ は定数})
$$

このとき $\varphi$ を $\hat A$ の **固有関数**（その状態を **固有状態**）、定数 $a$ を **固有値** といいます（行列の固有値・固有ベクトルと同じ考えです。行列のほうは第12回「数学：行列と固有値を急ぎ足で」で扱います）。

- 平面波 $e^{ikx}$ は $\hat p$ の固有関数で、固有値は $\hbar k$
- 第4回の時間を含まないシュレーディンガー方程式 $\hat H\varphi = E\varphi$ は、まさに $\hat H$ の固有値の式。定常状態は $\hat H$ の固有関数で、エネルギー $E_n$ が固有値

SymPy で確かめます。運動量とハミルトニアンの演算子を Python の関数にしておき、平面波と、第6回「箱に閉じこめた粒子」の定常状態 $\varphi_n = \sqrt{2/L}\,\sin(n\pi x/L)$（箱の中では $V = 0$）にはたらかせ、元の関数で割ります。

```python
hb, m, k, L = sp.symbols("hbar m k L", positive=True)
n = sp.symbols("n", positive=True, integer=True)

def p_op(g):
    """運動量の演算子 p = -iħ d/dx"""
    return -sp.I * hb * sp.diff(g, x)

def H_op(g, V=0):
    """ハミルトニアン H = p²/(2m) + V(x)"""
    return p_op(p_op(g)) / (2 * m) + V * g

plane = sp.exp(sp.I * k * x)
phi_n = sp.sqrt(2 / L) * sp.sin(n * sp.pi * x / L)
print("平面波：   p ψ / ψ =", sp.simplify(p_op(plane) / plane))
print("平面波：   H ψ / ψ =", sp.simplify(H_op(plane) / plane))
print("箱の φ_n： H φ / φ =", sp.simplify(H_op(phi_n) / phi_n))
print("箱の φ_n： p φ / φ =", sp.simplify(p_op(phi_n) / phi_n))
```

平面波では $\hat p$ でも $\hat H$ でも定数（$\hbar k$ と $\hbar^2k^2/(2m)$）が出ます。箱の $\varphi_n$ は $\hat H$ では定数 $E_n = \hbar^2n^2\pi^2/(2mL^2)$（第6回のエネルギー）になりますが、$\hat p$ では $x$ を含む $\cot$（$\cos/\sin$）が残ります。つまり、**箱の定常状態はエネルギーの固有状態だが、運動量の固有状態ではありません**。これが何を意味するかは、後の「決まった値が出る状態と、ばらつく状態」で見ます。

### やってみよう

第10回の調和振動子のいちばん下の状態 $e^{-m\omega x^2/(2\hbar)}$ に `H_op(g, V=m * w**2 * x**2 / 2)` をはたらかせ（`w = sp.symbols("omega", positive=True)` を先に作る）、元の関数で割ると何が出るでしょうか。$\hat p$ ではどうでしょうか。

## 期待値：$\langle A\rangle = \int\psi^*\hat A\psi\,dx$

量子力学では、測れる量 $A$ の期待値を、その演算子 $\hat A$ を使って

$$
\langle A\rangle = \int_{-\infty}^{\infty}\psi^*(x)\,\big(\hat A\psi\big)(x)\,dx
$$

で計算します（$\psi$ は規格化してあるとします）。手順は「$\psi$ に $\hat A$ をはたらかせる → 左から $\psi^*$（複素共役）を掛ける → 全体を積分する」です。順番が大事で、$\hat A$ は右の $\psi$ だけにはたらきます。

位置なら、$\hat x\psi = x\psi$ なので $\psi^*x\psi = x|\psi|^2$ となり、第5回の $\langle x\rangle = \int x|\psi|^2\,dx$ にそのまま戻ります。新しいのは、微分を含む運動量やエネルギーの場合です。

なぜこの式でよいのかは、第7回の見方で説明できます。波束は平面波 $e^{ikx}$ の重ね合わせ $\psi(x) = \frac{1}{\sqrt{2\pi}}\int\phi(k)\,e^{ikx}\,dk$ で書け、$|\phi(k)|^2$ が波数 $k$ の確率密度でした。運動量の期待値をその分布の平均 $\int\hbar k\,|\phi(k)|^2\,dk$ で計算した値と、上の式で計算した値は、どんな $\psi$ でも等しくなることが示せます（ここでは結果だけ使い、下で数値で確かめます）。

### ガウス波束の運動量の期待値（SymPy）

第7回のガウス波束

$$
\psi(x) = \left(2\pi\sigma^2\right)^{-1/4}\exp\!\left[-\frac{(x - x_0)^2}{4\sigma^2} + i k_0 x\right]
$$

で、$\langle x\rangle$、$\langle p\rangle$、$\langle p^2\rangle$ を式のまま計算します（$\langle A^2\rangle$ は、$\hat A$ を2回はたらかせたもので計算します）。

```python
x0, k0 = sp.symbols("x_0 k_0", real=True)
sigma = sp.symbols("sigma", positive=True)
psi_g = (2 * sp.pi * sigma**2)**sp.Rational(-1, 4) * sp.exp(-(x - x0)**2 / (4 * sigma**2) + sp.I * k0 * x)

def expect(op_psi, psi):
    """期待値 ∫ ψ* (Aψ) dx を式で計算する"""
    return sp.simplify(sp.integrate(sp.expand(sp.conjugate(psi) * op_psi), (x, -sp.oo, sp.oo)))

print("規格化 ∫|ψ|² dx =", expect(psi_g, psi_g))
print("<x>  =", expect(x * psi_g, psi_g))
print("<p>  =", expect(p_op(psi_g), psi_g))
print("<p²> =", sp.expand(expect(p_op(p_op(psi_g)), psi_g)))
```

$\langle x\rangle = x_0$（山の中心）、$\langle p\rangle = \hbar k_0$、$\langle p^2\rangle = \hbar^2k_0^2 + \hbar^2/(4\sigma^2)$ になりました。$\langle p\rangle = \hbar k_0$ は、波束を作る平面波の真ん中の波数 $k_0$ に対応する運動量で、第7回の結果と同じです。運動量の分散は $\langle p^2\rangle - \langle p\rangle^2 = \hbar^2/(4\sigma^2)$、標準偏差は $\sigma_p = \hbar/(2\sigma)$ で、これも第7回の値と同じです。

$\langle p\rangle$ が $|\psi|^2$ ではなく位相から来ていることを見ておきます。$\psi = |\psi|\,e^{i\theta(x)}$ と書くと、$\psi^*(-i\hbar\,\psi')$ の実部は $\hbar\,\dfrac{d\theta}{dx}\,|\psi|^2$ になります（ここでは結果だけ使います）。つまり、**位相が場所とともに回る速さ $d\theta/dx$ に $\hbar$ を掛けたものを、$|\psi|^2$ の重みで平均したもの** が $\langle p\rangle$ です。ガウス波束では $\theta = k_0x$ なので $d\theta/dx = k_0$ で、$\langle p\rangle = \hbar k_0$ です。$\psi$ が実数（位相が場所によらず一定）なら、$\langle p\rangle = 0$ です。運動量をもつには、$\psi$ が複素数である必要があります（第4回の「なぜ複素数が要るのか」）。

### 数値で計算する

同じことを、数値で確かめます。電子の波束で、$\sigma = 0.5$ nm、$k_0 = 5$ nm$^{-1}$ とします。微分は NumPy の `np.gradient`（隣の点との差で傾きを近似する関数）で計算します。比べるために、第7回のやり方（$\phi(k)$ を数値積分で求め、$\int\hbar k\,|\phi(k)|^2\,dk$ を計算する）でも求めます。

```python
def packet(x, x0=0.0, sigma=0.5, k0=5.0):
    """ガウス波束 [nm^(-1/2)]。x, x0, sigma [nm]、k0 [1/nm]"""
    return (2 * np.pi * sigma**2)**(-0.25) * np.exp(-(x - x0)**2 / (4 * sigma**2) + 1j * k0 * x)

def expect_x(xg, psi):
    """位置の期待値 [nm]"""
    return trapezoid(xg * np.abs(psi)**2, xg)

def expect_p(xg, psi):
    """運動量の期待値 [eV·fs/nm]：∫ ψ* (-iħ dψ/dx) dx"""
    dpsi = np.gradient(psi, xg[1] - xg[0])
    return trapezoid(np.conj(psi) * (-1j * hbar_eVfs * dpsi), xg)

def expect_p2(xg, psi):
    """運動量の2乗の期待値 [(eV·fs/nm)²]：∫ ψ* (-ħ² d²ψ/dx²) dx"""
    dg = xg[1] - xg[0]
    d2psi = np.gradient(np.gradient(psi, dg), dg)
    return trapezoid(np.conj(psi) * (-hbar_eVfs**2 * d2psi), xg)

sig_w, k0_w = 0.5, 5.0
xg = np.arange(-6, 6 + 0.005, 0.01)              # 点の間隔 0.01 nm
psi_w = packet(xg, sigma=sig_w, k0=k0_w)
p_mean = expect_p(xg, psi_w)
p2_mean = expect_p2(xg, psi_w)
print(f"規格化 ∫|ψ|²dx = {trapezoid(np.abs(psi_w)**2, xg):.6f}")
print(f"<p>（演算子）= {p_mean.real:.5f} + {p_mean.imag:.1e}i eV·fs/nm、式 ħk0 = {hbar_eVfs * k0_w:.5f} eV·fs/nm")
print(f"<p²>（演算子）= {p2_mean.real:.4f}、式 ħ²k0² + ħ²/(4σ²) = {hbar_eVfs**2 * (k0_w**2 + 1 / (4 * sig_w**2)):.4f} (eV·fs/nm)²")

# 第7回のやり方：φ(k) = (1/√(2π)) ∫ ψ e^{-ikx} dx を求め、ħk の平均をとる
k_grid = np.linspace(k0_w - 8, k0_w + 8, 401)
phi_k = trapezoid(psi_w[None, :] * np.exp(-1j * np.outer(k_grid, xg)), xg, axis=1) / np.sqrt(2 * np.pi)
rho_k = np.abs(phi_k)**2
print(f"<p>（|φ(k)|² の平均）= {trapezoid(hbar_eVfs * k_grid * rho_k, k_grid):.5f} eV·fs/nm")
print(f"<p> = {p_mean.real * p_unit:.4e} kg·m/s、速さ <p>/m = {p_mean.real / m_eV:.4f} nm/fs = {p_mean.real / m_eV * 1e6:.3e} m/s")
print(f"平均の運動エネルギー <p²>/(2m) = {p2_mean.real / (2 * m_eV):.4f} eV")
```

演算子の式で求めた $\langle p\rangle$ は約 3.290 eV·fs/nm で、式の $\hbar k_0 \approx 3.291$ eV·fs/nm とよく合い、虚部は（計算の丸めの誤差を除いて）0 です。$|\phi(k)|^2$ から求めた値とも合っています。kg·m/s に直すと約 $5.3\times10^{-25}$ kg·m/s、速さにすると約 $5.8\times10^5$ m/s（光の速さの 0.2 % ほど）です。平均の運動エネルギーは約 1.0 eV で、そのうち $\hbar^2k_0^2/(2m) \approx 0.95$ eV が「中心の運動量」の分、残りの約 0.04 eV が運動量のばらつきの分です。

### 刻みを変えると

`np.gradient` は、隣の点との差で微分を近似しているので、点の間隔 $\Delta x$ によって誤差が出ます。間隔を変えて比べます。

```python
for dxg in [0.2, 0.1, 0.05, 0.01, 0.002]:
    xg_test = np.arange(-6, 6 + dxg / 2, dxg)
    p_test = expect_p(xg_test, packet(xg_test, sigma=sig_w, k0=k0_w)).real
    print(f"Δx = {dxg:5.3f} nm：<p> = {p_test:.5f} eV·fs/nm（ħk0 との差 {(p_test / (hbar_eVfs * k0_w) - 1) * 100:+.3f} %）")
```

$\Delta x = 0.2$ nm では 18 % ほども小さく出ますが、間隔を半分にするたびに誤差はおよそ 1/4 になり（間隔の2乗に比例）、0.01 nm では 0.05 % ほどです。目安は、波の1周期の長さ（$2\pi/k_0 \approx 1.26$ nm）を数十点以上に分けることです。$\Delta x = 0.2$ nm では1周期を約6点でしか表せていないので、位相の回り方を正しく読み取れません。

### 運動量の期待値が実数になるわけ

$\psi^*(-i\hbar\,\psi')$ 自体は、場所ごとには一般に複素数です。それなのに、積分すると必ず実数になりました。測った値の平均は実数のはずなので、これは大事なことです。理由を、高校の数学（積の微分）で確かめます。

$\langle p\rangle$ の複素共役は、$i \to -i$、$\psi \leftrightarrow \psi^*$ と入れかえて $\langle p\rangle^* = \int\psi\,(i\hbar\,\psi^{*\prime})\,dx$ です（$'$ は $x$ の微分）。差をとると

$$
\langle p\rangle - \langle p\rangle^* = -i\hbar\int\left(\psi^*\psi' + \psi\,\psi^{*\prime}\right)dx = -i\hbar\int\frac{d}{dx}\left(|\psi|^2\right)dx = -i\hbar\Big[|\psi|^2\Big]_{-\infty}^{\infty} = 0
$$

です。真ん中の等号は積の微分 $(\psi^*\psi)' = \psi^{*\prime}\psi + \psi^*\psi'$ で、最後は、$\psi$ が遠くで 0 になる（$x \to \pm\infty$ で $|\psi|^2 \to 0$）ことを使いました。規格化できる状態ではふつうそうなるので、この回ではいつもそう仮定します（箱の中の状態なら、壁で $\psi = 0$ なので同じ計算が箱の中だけで成り立ちます）。複素共役と等しい数は実数なので、$\langle p\rangle$ は実数です。

ここで $-i\hbar$ の $i$ が効いています。$i$ の付かない「ただの微分」$d/dx$ の期待値を計算すると、どうなるでしょうか。

```python
print("<d/dx>（SymPy）=", expect(sp.diff(psi_g, x), psi_g))
d_mean = trapezoid(np.conj(psi_w) * np.gradient(psi_w, xg[1] - xg[0]), xg)
print(f"<d/dx>（数値）= {d_mean.real:.1e} + {d_mean.imag:.5f}i [1/nm]")
```

$\langle d/dx\rangle = i k_0$ で、純粋な虚数になります。測ると虚数が出る量はないので、$d/dx$ のままでは測れる量の演算子になれません。$-i\hbar$ を掛けると、ちょうど実数 $\hbar k_0$ になります。

### やってみよう

`k0_w` を `-5.0`（左向きに進む波束）や `0.0` に変えて、$\langle p\rangle$ と $\langle p^2\rangle$ がどう変わるかを見ましょう。$k_0 = 0$ でも $\langle p^2\rangle$ が 0 にならないのはなぜでしょうか。

## エルミート：期待値が実数になる演算子

上で $\langle p\rangle$ が実数になったのは、$\hat p$ が次の性質をもつからです。どんな（規格化できて、遠くで 0 になる）関数 $f$、$g$ についても

$$
\int f^*\,(\hat A g)\,dx = \int (\hat A f)^*\,g\,dx
$$

が成り立つとき、$\hat A$ を **エルミート**（エルミート演算子）といいます（名前はフランスの数学者エルミートから）。「$\hat A$ を右の関数にはたらかせても、左の関数にはたらかせても、積分の値が同じ」という性質です。$f = g = \psi$ とすると、右辺は左辺の複素共役になるので、$\langle A\rangle = \langle A\rangle^*$、つまり **エルミートな演算子の期待値は必ず実数** です。

$\hat p$ がエルミートであることは、上と同じ積の微分の計算（部分積分）で示せます。ここでは、2つの具体的な関数で SymPy で確かめます。$\hat x$（$x$ を掛ける）と $\hat H$ もエルミートです。

```python
f1 = x * sp.exp(-x**2 / 2)
g1 = (1 + sp.I * x**2) * sp.exp(-x**2 / 2 + sp.I * x)

def both_sides(op):
    left = sp.integrate(sp.expand(sp.conjugate(f1) * op(g1)), (x, -sp.oo, sp.oo))
    right = sp.integrate(sp.expand(sp.conjugate(op(f1)) * g1), (x, -sp.oo, sp.oo))
    return sp.simplify(left), sp.simplify(right)

for name, op in [("p", p_op), ("H（V = x²/2）", lambda g: H_op(g, V=x**2 / 2)), ("d/dx", d_dx)]:
    left, right = both_sides(op)
    print(f"{name:14s}：∫f*(Ag)dx = {left}\n{'':14s}  ∫(Af)*g dx = {right}\n{'':14s}  差 = {sp.simplify(left - right)}")
```

$\hat p$ と $\hat H$ では左右が等しく、ただの微分 $d/dx$ では等しくありません（左右で符号が逆になります）。

### 行列で見ると

第8回「シュレーディンガー方程式をコンピュータで解く」では、場所を点に区切ると $\hat H$ が行列になり、その行列は左上と右下を結ぶ線について折り返して同じになる **対称行列** でした。演算子がエルミートであることは、行列では「折り返して、さらに複素共役をとると元に戻る」（**エルミート行列**）ことに当たります。成分が実数なら、対称行列と同じことです。

運動量の演算子も行列にしてみます。微分を「右の点と左の点の差を $2\Delta x$ で割る」（中心差分）で近似したものと、「右の点との差を $\Delta x$ で割る」（前進差分）で近似したものを比べます。点は 6 個だけにして、行列を表示します。

```python
N, dxm = 6, 0.1                                        # 点の数、点の間隔 [nm]
S = np.eye(N, k=1)                                     # 1つ右の点の値を取り出す行列
P_center = -1j * hbar_eVfs * (S - S.T) / (2 * dxm)     # 中心差分の p
P_forward = -1j * hbar_eVfs * (S - np.eye(N)) / dxm    # 前進差分の p
np.set_printoptions(precision=2, suppress=True, linewidth=120)
print("中心差分の p 行列の虚部（÷ ħ/Δx。実部はすべて 0）：\n", (P_center / (hbar_eVfs / dxm)).imag)
for name, P in [("中心差分", P_center), ("前進差分", P_forward)]:
    print(f"{name}：エルミート（P と P の転置の複素共役が等しい）か → {np.allclose(P, P.conj().T)}、"
          f"固有値 = {np.round(np.linalg.eigvals(P) / (hbar_eVfs / dxm), 3)}（÷ ħ/Δx）")
```

中心差分の行列はエルミートで、固有値はすべて実数です。前進差分の行列はエルミートでなく、固有値は純粋な虚数になってしまいます。どちらも「微分の近似」としては使えますが、測れる量の演算子として正しい性質をもつのは、エルミートなほうです。

### エルミートな演算子の性質（結果だけ使う）

エルミートな演算子には、ほかにも次の大事な性質があります。ここでは結果だけを使い、行列の言葉で第12回「数学：行列と固有値を急ぎ足で」、状態をベクトルと見る言葉で第13回「状態をベクトルで表す（重ね合わせと測定）」で扱います。

- 固有値はすべて実数（測って出てくる値が実数であることに当たる）
- 違う固有値の固有関数どうしは **直交** する（$\int\varphi_m^*\varphi_n\,dx = 0$）。第6回で箱の $\varphi_n$ が直交したのは、$\hat H$ がエルミートだから
- どんな状態も、固有関数の重ね合わせ $\psi = \sum_n c_n\varphi_n$ で書ける（第6回のフーリエ級数はその例）

量子力学では、**測れる量はエルミートな演算子で表す** と決めます。

### やってみよう

`P_forward` の代わりに、「左の点との差を $\Delta x$ で割る」後退差分 `-1j * hbar_eVfs * (np.eye(N) - S.T) / dxm` を作り、エルミートかどうかと固有値を調べましょう。中心差分の行列で `N` を 20 に増やすと、固有値はどう並ぶでしょうか。

## 決まった値が出る状態と、ばらつく状態

期待値は「何回も測ったときの平均」でした。では、1回ずつ測ったら、どんな値が出るのでしょうか。量子力学では、次のように考えます（ボルンの規則を一般にしたもので、ここでは結果だけ使います。第13回でもう少し扱います）。

- 量 $A$ を測ると、出てくるのは $\hat A$ の固有値 $a_n$ のどれか（運動量のように値が連続につながっている量では、下の和が積分になる）
- 状態を $\hat A$ の固有関数で $\psi = \sum_n c_n\varphi_n$ と展開すると、$a_n$ が出る確率は $|c_n|^2$

ここから2つのことが分かります。

**固有状態では、測るたびに同じ値が出る。** 同じ状態 $\psi = \varphi_n$ に用意して何回測っても、$c_n = 1$ でほかは 0 なので、必ず $a_n$ が出ます。期待値の式でも、$\hat A\varphi_n = a_n\varphi_n$ なので $\langle A\rangle = a_n\int|\varphi_n|^2dx = a_n$、$\hat A$ を2回はたらかせると $a_n^2\varphi_n$ なので $\langle A^2\rangle = a_n^2$、ばらつきは $\sigma_A^2 = \langle A^2\rangle - \langle A\rangle^2 = 0$ です。

**重ね合わせでは、値がばらつく。** 期待値は、出る値をその確率で平均したもの

$$
\langle A\rangle = \sum_n |c_n|^2\,a_n
$$

になります（$\psi = \sum c_n\varphi_n$ を $\int\psi^*\hat A\psi\,dx$ に入れ、固有関数どうしの直交を使うと出てきます）。

### 箱の電子のエネルギーを「測る」

第6回の箱（幅 $L = 1$ nm）の電子を例にします。まず、定常状態 $\varphi_1$ と $\varphi_2$ について、エネルギーと運動量の期待値とばらつきを SymPy で計算します。

```python
phi_box_sym = lambda nn: sp.sqrt(2 / L) * sp.sin(nn * sp.pi * x / L)

def expect_box(op_psi, psi):
    """箱（0 < x < L）の中での期待値 ∫ ψ* (Aψ) dx"""
    return sp.simplify(sp.integrate(sp.conjugate(psi) * op_psi, (x, 0, L)))

for nn in [1, 2]:
    ph = phi_box_sym(nn)
    E_m, E2_m = expect_box(H_op(ph), ph), expect_box(H_op(H_op(ph)), ph)
    p_m, p2_m = expect_box(p_op(ph), ph), expect_box(p_op(p_op(ph)), ph)
    print(f"φ{nn}：<H> = {E_m}、σ_E² = <H²> - <H>² = {sp.simplify(E2_m - E_m**2)}")
    print(f"    <p> = {p_m}、σ_p² = <p²> - <p>² = {sp.simplify(p2_m - p_m**2)}")
```

$\varphi_1$ では $\langle H\rangle = \pi^2\hbar^2/(2mL^2) = E_1$ で、ばらつき $\sigma_E$ は 0 です。エネルギーの固有状態なので、測るたびに必ず $E_1$ が出ます。一方、運動量は $\langle p\rangle = 0$ ですが、$\sigma_p^2 = \langle p^2\rangle = (\pi\hbar/L)^2$ で、ばらつきは 0 ではありません（第6回で $E = p^2/2m$ から出した $\sigma_p = \pi\hbar/L$ と同じです）。$\varphi_1$ は運動量の固有状態ではないので、運動量を測るたびに違う値が出ます。「右向きにも左向きにも同じように動いていて、平均すると 0」というイメージです（ただし、これはあくまでイメージです。出る値は $\pm\pi\hbar/L$ の2つではなく、0 を中心に広く広がった分布になります。運動量の分布を求めるには、第7回の $\phi(k)$ のように $\varphi_1$ を平面波に分けます）。

次に、重ね合わせの状態

$$
\psi = \sqrt{0.6}\,\varphi_1 + \sqrt{0.3}\,\varphi_2 + \sqrt{0.1}\,\varphi_3
$$

を考えます。エネルギーを測ると $E_1$、$E_2$、$E_3$ がそれぞれ 60 %、30 %、10 % で出るはずです。$\langle H\rangle$ を、演算子の式（数値積分）と、$\sum|c_n|^2E_n$ の2通りで求め、乱数で 1000 回「測って」比べます。数値の微分は2回の `np.gradient` を使います。

```python
L_w = 1.0                                             # 箱の幅 [nm]
xb = np.linspace(0, L_w, 2001)                        # 箱の中の点 [nm]
E_box = C_e * np.pi**2 * np.arange(1, 4)**2 / L_w**2  # E1, E2, E3 [eV]

def phi_box(nn, xx):
    """幅 L_w の箱の定常状態 [nm^(-1/2)]"""
    return np.sqrt(2 / L_w) * np.sin(nn * np.pi * xx / L_w)

c_list = np.sqrt([0.6, 0.3, 0.1])
psi_mix = sum(c_list[i] * phi_box(i + 1, xb) for i in range(3))
H_psi = -C_e * np.gradient(np.gradient(psi_mix, xb), xb)   # 箱の中では V = 0
H_mean = trapezoid(psi_mix * H_psi, xb)
print(f"E1, E2, E3 = {np.round(E_box, 4)} eV")
print(f"<H>（演算子）= {H_mean:.4f} eV、Σ|c_n|²E_n = {np.sum(c_list**2 * E_box):.4f} eV")

rng = np.random.default_rng(0)
measured = rng.choice(E_box, size=1000, p=c_list**2)    # 1000 個の電子を1個ずつ測ったとする
print(f"1000 回の平均 = {measured.mean():.4f} eV、標準偏差 = {measured.std():.4f} eV")
print(f"式の標準偏差 √(Σ|c_n|²E_n² - <H>²) = {np.sqrt(np.sum(c_list**2 * E_box**2) - H_mean**2):.4f} eV")

counts = np.array([np.sum(measured == En) for En in E_box])   # E1, E2, E3 が出た回数
plt.figure(figsize=(8, 4))
plt.bar(E_box, counts, width=0.15, label="1000 回の測定で出た回数")
plt.axvline(H_mean, color="k", ls="--", label=r"期待値 $\langle H\rangle$")
for i, En in enumerate(E_box):
    plt.text(En, counts[i] + 10, f"$E_{i + 1}$", ha="center")
plt.xlabel("測ったエネルギー [eV]")
plt.ylabel("回数")
plt.title("重ね合わせの状態のエネルギーを1回ずつ測ると")
plt.ylim(0, 700)
plt.legend(loc="upper right")
plt.grid(True, axis="y")
plt.show()
```

演算子の式で求めた $\langle H\rangle \approx 1.02$ eV は、$\sum|c_n|^2E_n$ と合っています。1回ずつ測ると、出るのは $E_1 \approx 0.38$ eV、$E_2 \approx 1.50$ eV、$E_3 \approx 3.38$ eV のどれかで、期待値の 1.02 eV そのものは1回も出ません（さいころの期待値 3.5 の目が出ないのと同じです）。1000 回の平均は期待値に近く、ばらつき（標準偏差）は式で約 0.94 eV（1000 回の測定では約 0.92 eV）です。

ここで「測る」と言っているのは、同じ状態に用意した電子をたくさん用意して、1個ずつエネルギーを測ることです。測る前の電子が「本当は」どのエネルギーだったのか、測るとはどういうことかには、いくつかの考え方（解釈）があり、決着していません（第5回）。この教材では、実験で確かめられる「測ったときの確率」を使って進めます。

### やってみよう

`c_list` を `np.sqrt([0.5, 0.5, 0.0])` や `np.sqrt([0.0, 1.0, 0.0])` に変えて、期待値と標準偏差がどう変わるかを見ましょう。標準偏差が 0 になるのはどんなときでしょうか。

## エーレンフェストの定理：期待値は古典力学の式に従う

ここまでは、ある瞬間の期待値を見てきました。時間がたつと、期待値はどう動くのでしょうか。1927 年にエーレンフェストが示した結果は、次のとおりです（シュレーディンガー方程式と部分積分から導けます。ここでは結果だけ使い、後で交換子を使って見通しよく確かめます）。

$$
\frac{d\langle x\rangle}{dt} = \frac{\langle p\rangle}{m}, \qquad \frac{d\langle p\rangle}{dt} = \left\langle -\frac{dV}{dx}\right\rangle
$$

古典力学の「速さ = 運動量 / 質量」「運動量の変わる速さ = 力」（ニュートンの運動方程式）と同じ形です。これを **エーレンフェストの定理** といいます。量子力学の平均の動きが、古典力学の形になっているということです。ただし、右の式の右辺は「力の平均」$\langle F(x)\rangle$ で、「平均の位置での力」$F(\langle x\rangle)$ とは限りません。このことが後で効いてきます。

### 調和振動子のコヒーレント状態で確かめる

第10回「量子の振動（調和振動子）：エネルギーが等間隔に並ぶ」と同じ電子（$\hbar\omega = 0.1$ eV）で、いちばん下の状態を $x_0 = 3$ nm ずらした波束（コヒーレント状態）を動かします。第10回と同じく、差分法で求めた定常状態 $\varphi_n$ と $E_n$ を使い、重ね合わせ $\psi(x, t) = \sum_n c_n\,\varphi_n(x)\,e^{-iE_nt/\hbar}$ で時間の変化を計算します。各時刻で $\langle x\rangle$、$\langle p\rangle$、$\langle -dV/dx\rangle$ を求め、$\langle x\rangle$ の時間の微分（隣の時刻との差で近似）を $\langle p\rangle/m$ と比べます。

```python
def solve_levels(x, V, n_states, C=C_e):
    """等間隔の点 x [nm] の上の V [eV] について、小さいほうから n_states 個の
    エネルギー [eV] と、規格化した波動関数 [nm^(-1/2)]（列に並ぶ）を返す（第8回・第10回と同じ）"""
    dx = x[1] - x[0]
    diag = 2 * C / dx**2 + V
    off = np.full(len(x) - 1, -C / dx**2)
    E, vecs = eigh_tridiagonal(diag, off, select="i", select_range=(0, n_states - 1))
    return E, vecs / np.sqrt(dx)

hw = 0.1                                   # ħω [eV]
omega = hw / hbar_eVfs                     # 角振動数 [1/fs]
ell = np.sqrt(2 * C_e / hw)                # ℓ = √(ħ/(mω)) [nm]
period = 2 * np.pi / omega                 # 古典の振動の周期 [fs]
dx = 0.01
x_g = np.arange(-12 + dx, 12 - dx / 2, dx) # 計算に使う点 [nm]

def run_packet(V, dVdx, n_states, ts, x0=3.0):
    """いちばん下の調和振動子の状態を x0 [nm] ずらした波束を、位置エネルギー V で動かし、
    各時刻 ts [fs] の <x> [nm]、<p> [eV·fs/nm]、<-dV/dx> [eV/nm] を返す"""
    E, phi = solve_levels(x_g, V(x_g), n_states)
    psi0 = np.exp(-(x_g - x0)**2 / (2 * ell**2)) / (np.pi**0.25 * np.sqrt(ell))
    coef = trapezoid(phi * psi0[:, None], x_g, axis=0)        # c_n = ∫ φ_n ψ dx
    print(f"{n_states} 個の状態で表せている割合 Σ|c_n|² = {np.sum(coef**2):.8f}")
    X, P, F = [], [], []
    for t in ts:
        psi = phi @ (coef * np.exp(-1j * E * t / hbar_eVfs))
        rho = np.abs(psi)**2
        X.append(expect_x(x_g, psi))
        P.append(expect_p(x_g, psi).real)
        F.append(trapezoid(-dVdx(x_g) * rho, x_g))
    return np.array(X), np.array(P), np.array(F)

V_ho = lambda x: 0.5 * hw * (x / ell)**2           # 調和振動子の位置エネルギー [eV]
dV_ho = lambda x: hw * x / ell**2                  # その傾き [eV/nm]
ts = np.linspace(0, 2 * period, 801)               # 2周期を 800 に分ける
X_ho, P_ho, F_ho = run_packet(V_ho, dV_ho, 40, ts)
dXdt = np.gradient(X_ho, ts, edge_order=2)                       # d<x>/dt [nm/fs]
dPdt = np.gradient(P_ho, ts, edge_order=2)                       # d<p>/dt [eV/nm]
print(f"周期 {period:.2f} fs、ℓ = {ell:.4f} nm")
print(f"|d<x>/dt - <p>/m| の最大 = {np.max(np.abs(dXdt - P_ho / m_eV)):.1e} nm/fs（<p>/m の最大 {np.max(np.abs(P_ho / m_eV)):.4f} nm/fs）")
print(f"|d<p>/dt - <-dV/dx>| の最大 = {np.max(np.abs(dPdt - F_ho)):.1e} eV/nm（力の最大 {np.max(np.abs(F_ho)):.4f} eV/nm）")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(ts, dXdt, lw=4, alpha=0.5, label=r"$d\langle x\rangle/dt$（差で近似）")
axes[0].plot(ts, P_ho / m_eV, "k--", label=r"$\langle p\rangle/m$")
axes[0].set_ylabel("速さ [nm/fs]")
axes[1].plot(ts, dPdt, lw=4, alpha=0.5, label=r"$d\langle p\rangle/dt$（差で近似）")
axes[1].plot(ts, F_ho, "k--", label=r"$\langle -dV/dx\rangle$")
axes[1].set_ylabel("力 [eV/nm]")
for ax in axes:
    ax.set_xlabel("時刻 t [fs]")
    ax.margins(y=0.4)                     # 上に凡例を置く余白を作る
    ax.legend(loc="upper center", ncol=2, fontsize=9)
    ax.grid(True)
axes[0].set_title("位置の期待値の変わる速さ")
axes[1].set_title("運動量の期待値の変わる速さ")
plt.tight_layout()
plt.show()
```

太い線（期待値を時間で微分したもの）と黒い点線（右辺）は、グラフの上でぴったり重なっています。$\langle p\rangle/m$ の最大は約 0.456 nm/fs（$4.6\times10^5$ m/s）で、古典のおもりの最大の速さ $\omega x_0$ と同じです。調和振動子では力 $-m\omega^2x$ が $x$ の1次式なので、$\langle -m\omega^2 x\rangle = -m\omega^2\langle x\rangle$ となり、$\langle x\rangle$ は古典のおもりとまったく同じ式に従います。第10回で、波束の中心が古典のおもりとそろって往復したのは、このためです。

### 力が $x$ の1次式でないとき：平均は古典の道すじからずれる

位置エネルギーを $V = bx^4$（$b = 0.01$ eV/nm$^4$）に変えます。力は $F = -4bx^3$ で、$x$ の3次式です。同じ波束（$x_0 = 3$ nm から、はじめは止まっている）を動かし、$\langle x\rangle$ を、同じ所から出発した古典の粒子の位置（`solve_ivp` で運動方程式を解いたもの）と比べます。

```python
b4 = 0.01                                          # [eV/nm⁴]
V_q = lambda x: b4 * x**4
dV_q = lambda x: 4 * b4 * x**3
ts_q = np.linspace(0, 80, 1601)                    # 0〜80 fs
X_q, P_q, F_q = run_packet(V_q, dV_q, 150, ts_q)
print(f"|d<x>/dt - <p>/m| の最大 = {np.max(np.abs(np.gradient(X_q, ts_q, edge_order=2) - P_q / m_eV)):.1e} nm/fs")
print(f"|d<p>/dt - <-dV/dx>| の最大 = {np.max(np.abs(np.gradient(P_q, ts_q, edge_order=2) - F_q)):.1e} eV/nm")

# 古典の粒子：dx/dt = p/m、dp/dt = -dV/dx
sol = solve_ivp(lambda t, y: [y[1] / m_eV, -dV_q(y[0])], (0, 80), [3.0, 0.0],
                t_eval=ts_q, rtol=1e-9, atol=1e-12)
print(f"t = 0 の力：<-dV/dx> = {F_q[0]:.4f} eV/nm、平均の位置での力 -dV/dx(<x>) = {-dV_q(X_q[0]):.4f} eV/nm")

plt.figure(figsize=(10, 4))
plt.plot(sol.t, sol.y[0], color="gray", lw=1.5, label="古典の粒子の位置")
plt.plot(ts_q, X_q, lw=2.5, label=r"量子の波束の $\langle x\rangle$")
plt.xlabel("時刻 t [fs]")
plt.ylabel("位置 [nm]")
plt.title(r"$V = bx^4$ の中の波束：平均の位置は古典の粒子からずれていく")
plt.legend(loc="upper right")
plt.grid(True)
plt.show()
```

エーレンフェストの定理の2つの式は、ここでも成り立っています（残る差は、微分を隣の点との差で近似したことによる小さな誤差です）。それでも、$\langle x\rangle$ は古典の粒子と違う動きをします。はじめの半周期ほどは古典の粒子に近いのですが、だんだん振れ幅が小さくなり、50 fs を過ぎるとほとんど 0 のまわりに止まってしまいます。古典の粒子は同じ振れ幅で往復し続けます。

理由は「力の平均」と「平均の位置での力」の違いです。$t = 0$ ですでに、$\langle -dV/dx\rangle \approx -1.22$ eV/nm は、$-dV/dx$ を $\langle x\rangle = 3$ nm で計算した $-1.08$ eV/nm より 1 割あまり（約 13 %）大きくなっています。波束には幅があり、$x^3$ は大きい $x$ で急に大きくなるからです。さらに $V = bx^4$ ではエネルギーの段の間隔がそろっていないので、第10回で触れたように、成分の位相がずれて波束が崩れ、左右に広がってしまいます。広がった波束の平均の位置は 0 に近づきます。

エーレンフェストの定理が「量子の粒子の中心は古典の粒子のとおりに動く」と言えるのは、**波束の幅の中で、力を $x$ の1次式とみなせるとき**（力がほとんど変わらないときも含む）だけです。ボールや自転車のような大きな物では、波束の幅がとても小さいので、この条件がよく成り立ち、古典力学で十分なのです。

### やってみよう

`b4` を `0.002` に変えたり、`run_packet` の `x0` を `1.0` に変えたり（`run_packet(V_q, dV_q, 150, ts_q, x0=1.0)`。古典の粒子の出発点も `[1.0, 0.0]` にする）して、古典の粒子からのずれ方がどう変わるかを見ましょう。

## 交換子：順番を入れかえると違う

はじめに、「$x$ を掛ける」と「微分する」は順番で結果が変わることを見ました。この違いを表す量が **交換子** です。

$$
[\hat A, \hat B] = \hat A\hat B - \hat B\hat A
$$

（「$\hat B$ をはたらかせてから $\hat A$」から「$\hat A$ をはたらかせてから $\hat B$」を引いたもの）。位置と運動量では、どんな関数 $f$ にはたらかせても

$$
[\hat x, \hat p]\,f = x\left(-i\hbar f'\right) - \left(-i\hbar\right)(xf)' = -i\hbar x f' + i\hbar\left(f + xf'\right) = i\hbar\,f
$$

となるので、$[\hat x, \hat p] = i\hbar$ です。数の掛け算なら交換子は 0 なので、$i\hbar$ が「量子らしさ」の大きさを表しています。SymPy で確かめ、ハミルトニアンとの交換子も計算します（$V$ は形を決めない関数にします）。

```python
Vf = sp.Function("V")(x)

def comm(A, B, g):
    """交換子 [A, B] を関数 g にはたらかせたもの：A(B g) - B(A g)"""
    return sp.simplify(sp.expand(A(B(g)) - B(A(g))))

H_V = lambda g: H_op(g, V=Vf)
print("[x, p] f =", comm(times_x, p_op, f))
print("[x, H] f =", comm(times_x, H_V, f), "   （比べる：iħ/m × p f =", sp.simplify(sp.I * hb / m * p_op(f)), "）")
print("[p, H] f =", comm(p_op, H_V, f))
```

$[\hat x, \hat p] = i\hbar$、$[\hat x, \hat H] = \dfrac{i\hbar}{m}\hat p$、$[\hat p, \hat H] = -i\hbar\,\dfrac{dV}{dx}$ になりました。

これが、エーレンフェストの定理とつながります。シュレーディンガー方程式から、（時間をあらわに含まない）演算子 $\hat A$ の期待値について

$$
\frac{d\langle A\rangle}{dt} = \frac{1}{i\hbar}\left\langle[\hat A, \hat H]\right\rangle
$$

が導けます（ここでは結果だけ使います）。$\hat A = \hat x$ とすると $\frac{1}{i\hbar}\cdot\frac{i\hbar}{m}\langle p\rangle = \langle p\rangle/m$、$\hat A = \hat p$ とすると $\frac{1}{i\hbar}\cdot(-i\hbar)\langle dV/dx\rangle = \langle -dV/dx\rangle$ で、上で数値で確かめた2つの式がそのまま出てきます。また $\hat A = \hat H$ とすると $[\hat H, \hat H] = 0$ なので、$\langle H\rangle$ は時間がたっても変わりません（エネルギーの保存）。

$[\hat x, \hat p] \ne 0$ であることから、位置と運動量の両方が決まった値をもつ状態（$\hat x$ と $\hat p$ の両方の固有状態）は作れないことが分かり、そこから $\sigma_x\sigma_p \ge \hbar/2$ という不確定性関係が出てきます。これは第14回「位置と運動量は同時に決まらない（不確定性関係）」で扱います。

### やってみよう

`comm(times_x, times_two, f)` や `comm(p_op, lambda g: x**2 * g, f)`（$[\hat p, x^2]$）を計算してみましょう。どんな組み合わせの交換子が 0 になるでしょうか。

## 実例：水素原子の中の電子は、どれくらいの速さか

原子の中の電子は、どれくらいの速さで動いているのでしょうか。量子力学では、電子は決まった軌道を回っているわけではないので、「速さ」は1つに決まりません。でも、運動エネルギーの期待値 $\langle p^2\rangle/(2m)$ から、速さの目安 $v = \sqrt{\langle p^2\rangle}/m$ は求まります。

いちばん低いエネルギーの水素原子の電子の波動関数は、第5回でも使った

$$
\psi(r) = \frac{1}{\sqrt{\pi a_0^3}}\,e^{-r/a_0}
$$

です（$r$ は原子核からの距離、$a_0 \approx 0.0529$ nm はボーア半径。3次元の扱いは第2部 第18回「水素原子」で扱います）。3次元でも、運動エネルギーの期待値は $\hat p^2 = -\hbar^2(\partial_x^2 + \partial_y^2 + \partial_z^2)$ を使って同じように計算できます。1次元で $\langle p\rangle$ が実数になるわけを見たときと同じ積の微分の計算（部分積分。$\psi$ が遠くで 0 になることを使う）をすると $\langle p^2\rangle = \hbar^2\int|\psi'|^2dx$ と書きかえられ、$\psi$ が $r$ だけで決まる3次元の場合は

$$
\left\langle\frac{p^2}{2m}\right\rangle = \frac{\hbar^2}{2m}\int_0^\infty\left(\frac{d\psi}{dr}\right)^2 4\pi r^2\,dr
$$

になります（$4\pi r^2\,dr$ は、半径 $r$ と $r + dr$ の間の薄い球の殻の体積。結果だけ使います）。位置エネルギー $V = -e^2/(4\pi\varepsilon_0 r)$ の期待値も一緒に求めます。

```python
r, a = sp.symbols("r a_0", positive=True)
ke = sp.symbols("k_e", positive=True)               # k_e = e²/(4πε0)
psi_1s = sp.exp(-r / a) / sp.sqrt(sp.pi * a**3)
shell = 4 * sp.pi * r**2
T_mean = sp.simplify(hb**2 / (2 * m) * sp.integrate(sp.diff(psi_1s, r)**2 * shell, (r, 0, sp.oo)))
V_mean = sp.simplify(sp.integrate(-ke / r * psi_1s**2 * shell, (r, 0, sp.oo)))
print("<T> =", T_mean, "、 <V> =", V_mean)

# 数を入れる（a0 = 4πε0 ħ²/(m e²) なので、k_e = ħ²/(m a0)）
T_val = hbar**2 / (2 * m_e * a0**2)                 # [J]
V_val = -const.e**2 / (4 * np.pi * const.epsilon_0 * a0)
v_rms = np.sqrt(2 * T_val / m_e)                    # √<v²> [m/s]
print(f"<T> = {T_val / e:.3f} eV、<V> = {V_val / e:.3f} eV、<H> = <T> + <V> = {(T_val + V_val) / e:.3f} eV")
print(f"速さの目安 √<v²> = {v_rms:.4e} m/s = 光の速さの {v_rms / c:.5f} 倍（α = 1/{1 / alpha:.3f}）")
```

運動エネルギーの期待値は $\hbar^2/(2ma_0^2) \approx 13.6$ eV、位置エネルギーの期待値は $-e^2/(4\pi\varepsilon_0a_0) \approx -27.2$ eV で、合わせると $-13.6$ eV です。これは第2回で見た水素原子のいちばん低いエネルギー $-13.6$ eV そのものです（運動エネルギーの期待値がちょうど位置エネルギーの期待値の $-1/2$ 倍になるのは偶然ではなく、位置エネルギーが $1/r$ に比例する（力が $1/r^2$ に比例する）ときの定常状態では、いつも成り立つ関係です。**ビリアル定理** と呼ばれ、結果だけ使います。古典力学の円運動でも同じ関係があります）。

速さの目安は約 $2.19\times10^6$ m/s で、光の速さの約 1/137 です。この比は **微細構造定数** $\alpha$ と呼ばれる数（約 1/137.036）と同じです。GPS の衛星（秒速約 4 km）の 500 倍あまりの速さですが、光の速さに比べればずっと遅いので、相対論を使わないシュレーディンガー方程式で、水素原子はとてもよく説明できます。相対論による補正は、エネルギーで $\alpha^2$（約 $5\times10^{-5}$）倍ほどの小さなものです（第4回で触れた、エネルギーの細かいずれ）。

なお、運動量の期待値 $\langle\boldsymbol{p}\rangle$ は、どの向きについても 0 です（$\psi$ が実数で、向きによらないから）。$\langle p\rangle = 0$ でも $\langle p^2\rangle$ は 0 ではない、つまり「平均すると止まっているが、止まってはいない」状態です。

## 例題

### 例題1

本文のガウス波束で、$k_0 = -3$ nm$^{-1}$、$\sigma = 1$ nm に変えて、$\langle p\rangle$ と $\langle p^2\rangle$ を数値で求め、式 $\hbar k_0$ と $\hbar^2k_0^2 + \hbar^2/(4\sigma^2)$ と比べましょう。平均の運動エネルギー $\langle p^2\rangle/(2m)$ は何 eV ですか。運動量の向きは、期待値のどこに表れていますか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。本文の関数 packet と expect_p を使って、k0 と sigma を変えるにはどこを書きかえればよいですか。」

### 例題2

第6回の山の形 $\psi(x) = \sqrt{30/L^5}\,x(L - x)$（幅 $L = 1$ nm の箱）について、(1) エネルギーの期待値 $\langle H\rangle$ を演算子の式（数値積分）で求め、(2) $c_n = \int\varphi_n\psi\,dx$ を $n = 1$〜$51$ まで求めて $\sum|c_n|^2E_n$ と比べましょう。(3) エネルギーを測ったとき $E_1$ が出る確率はいくつですか。$\langle H\rangle$ は $E_1$ の何倍ですか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。重ね合わせの状態のエネルギーの期待値を、展開係数 c_n とエネルギー E_n で表すと、どんな式になりますか。」

### 例題3

SymPy の `comm` を使って、(1) $[\hat x^2, \hat p]$（$x^2$ を掛ける演算子と $\hat p$ の交換子）と、(2) 調和振動子のハミルトニアン（$V = \frac12 m\omega^2x^2$）と $\hat p$ の交換子 $[\hat p, \hat H]$ を計算しましょう。(2) と $\dfrac{d\langle A\rangle}{dt} = \dfrac{1}{i\hbar}\langle[\hat A, \hat H]\rangle$ から、調和振動子の $\langle p\rangle$ が従う式を書きましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。SymPy で『x² を掛ける』という演算子を、Python の関数としてどう書けばよいですか。」

### 例題4

本文の $V = bx^4$ の例で、$t = 0$ の波束は、中心 $x_0$、$|\psi|^2$ の標準偏差 $s$ のガウス分布です。このとき $\langle x^3\rangle = x_0^3 + 3x_0s^2$ になることを SymPy で確かめ、力の平均 $\langle -4bx^3\rangle$ と平均の位置での力 $-4b x_0^3$ の比を、$x_0$ と $s$ で表しましょう。本文の値（$x_0 = 3$ nm、$s = \ell/\sqrt2$）で比を計算し、本文の数値と合うか確かめましょう。比が 1 に近くなるのは、どんなときですか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。平均 x0、標準偏差 s のガウス分布の確率密度を SymPy で書くには、どんな式にすればよいですか。」

## この回のポイント

- 測れる量は、関数を関数に変える演算子で表す：位置 $\hat x$（$x$ を掛ける）、運動量 $\hat p = -i\hbar\,\partial/\partial x$、エネルギー $\hat H = \hat p^2/(2m) + V$。期待値は $\langle A\rangle = \int\psi^*\hat A\psi\,dx$ で、運動量の期待値は $\psi$ の位相の回り方から来る。測れる量の演算子はエルミートで、期待値も固有値も実数になる
- 演算子の固有状態（$\hat A\varphi_n = a_n\varphi_n$）では測るたびに同じ値 $a_n$ が出る。重ね合わせ $\psi = \sum c_n\varphi_n$ では $a_n$ が確率 $|c_n|^2$ で出てばらつき、平均は $\sum|c_n|^2a_n$
- 期待値は $d\langle x\rangle/dt = \langle p\rangle/m$、$d\langle p\rangle/dt = \langle -dV/dx\rangle$ に従う（エーレンフェストの定理）が、力の平均は平均の位置での力と違うことがある。位置と運動量は順番で結果が変わり、$[\hat x, \hat p] = i\hbar$

## 解答

### 例題1の解答

```python
psi_1 = packet(xg, sigma=1.0, k0=-3.0)
p1 = expect_p(xg, psi_1).real
p21 = expect_p2(xg, psi_1).real
print(f"<p> = {p1:.5f}（式 {hbar_eVfs * -3.0:.5f}）eV·fs/nm")
print(f"<p²> = {p21:.5f}（式 {hbar_eVfs**2 * (9.0 + 1 / 4):.5f}）(eV·fs/nm)²")
print(f"平均の運動エネルギー = {p21 / (2 * m_eV):.4f} eV")
print(f"（計算の範囲の端での |ψ|² = {np.abs(psi_1[0])**2:.1e} 1/nm。幅を広げたので、範囲が足りているか確かめておく）")
```

$\langle p\rangle \approx -1.975$ eV·fs/nm で、$\hbar k_0$ と合います。マイナスの符号が、左向きに進む波束であることを表しています（$|\psi|^2$ は $k_0 = 3$ と同じ形なので、向きは位相だけに入っています）。$\langle p^2\rangle$ は $\hbar^2(9 + 1/4)$ と合い、平均の運動エネルギーは約 0.35 eV です。幅 $\sigma$ を 1 nm に広げたので、運動量のばらつきの分（$\hbar^2/(4\sigma^2)$ の項）は本文より小さくなっています。計算の範囲（$\pm 6$ nm）の端では $|\psi|^2$ が十分小さいので、範囲は足りています。

### 例題2の解答

```python
psi_p = np.sqrt(30 / L_w**5) * xb * (L_w - xb)
H_mean_p = C_e * trapezoid(np.gradient(psi_p, xb)**2, xb)        # <H> = (ħ²/2m)∫|ψ'|²dx（部分積分した形）
H_mean_p2 = trapezoid(psi_p * (-C_e * np.gradient(np.gradient(psi_p, xb), xb)), xb)   # ∫ψ(Hψ)dx
n_all = np.arange(1, 52)
c_p = np.array([trapezoid(phi_box(nn, xb) * psi_p, xb) for nn in n_all])
E_all = C_e * np.pi**2 * n_all**2 / L_w**2
print(f"<H>（演算子）= {H_mean_p:.5f} eV（∫ψHψdx の形で {H_mean_p2:.5f} eV）")
print(f"Σ|c_n|²E_n（n ≤ 51）= {np.sum(c_p**2 * E_all):.5f} eV")
print(f"E1 = {E_all[0]:.5f} eV、E1 が出る確率 |c_1|² = {c_p[0]**2:.5f}、<H>/E1 = {H_mean_p / E_all[0]:.4f}")
```

$\langle H\rangle \approx 0.381$ eV で、$\sum|c_n|^2E_n$ と合います（式で計算すると $\langle H\rangle = 5\hbar^2/(mL^2)$ です）。$E_1 \approx 0.376$ eV が出る確率は約 99.86 % で、$\langle H\rangle$ は $E_1$ の約 1.013 倍です。ほとんど $E_1$ しか出ないのに期待値が 1.3 % 大きいのは、残りの 0.14 % で $E_3 = 9E_1$ などの大きな値が出るからです。なお、山の形は $\hat H$ の固有状態ではないので、測るたびに $E_1$ が出るとは限りません。どんな形でも $\langle H\rangle \ge E_1$ になります（いちばん下のエネルギーより平均が小さくなることはないため）。

### 例題3の解答

```python
w = sp.symbols("omega", positive=True)
H_ho = lambda g: H_op(g, V=m * w**2 * x**2 / 2)
print("[x², p] f =", comm(lambda g: x**2 * g, p_op, f))
print("[p, H] f =", comm(p_op, H_ho, f))
```

(1) $[\hat x^2, \hat p] = 2i\hbar\,x$ です（$[\hat x, \hat p] = i\hbar$ の「$x$ で微分すると $2x$」版になっています）。(2) $[\hat p, \hat H] = -i\hbar\,m\omega^2x$ なので、$\dfrac{d\langle p\rangle}{dt} = \dfrac{1}{i\hbar}\cdot(-i\hbar m\omega^2)\langle x\rangle = -m\omega^2\langle x\rangle$ です。$d\langle x\rangle/dt = \langle p\rangle/m$ と合わせると、$\langle x\rangle$ は古典のばねと同じ $\dfrac{d^2\langle x\rangle}{dt^2} = -\omega^2\langle x\rangle$ に従い、角振動数 $\omega$ で振動します。本文のコヒーレント状態の結果と同じです。

### 例題4の解答

```python
x0s, s, bs = sp.symbols("x_0 s b", positive=True)
gauss = sp.exp(-(x - x0s)**2 / (2 * s**2)) / sp.sqrt(2 * sp.pi * s**2)
x3_mean = sp.expand(sp.simplify(sp.integrate(x**3 * gauss, (x, -sp.oo, sp.oo))))
ratio = sp.simplify(x3_mean / x0s**3)
print("<x³> =", x3_mean, "、 比 <F>/F(<x>) =", sp.expand(ratio))
s_val = ell / np.sqrt(2)
r_val = float(ratio.subs({x0s: 3.0, s: s_val}))
print(f"s = ℓ/√2 = {s_val:.4f} nm、比 = {r_val:.4f}")
print(f"<F> = {-4 * b4 * 27 * r_val:.4f} eV/nm（本文の数値 {F_q[0]:.4f}）、F(<x>) = {-4 * b4 * 27:.4f} eV/nm")
```

$\langle x^3\rangle = x_0^3 + 3x_0s^2$ で、比は $1 + 3s^2/x_0^2$ です。$x_0 = 3$ nm、$s \approx 0.617$ nm では約 1.127 で、$\langle F\rangle \approx -1.217$ eV/nm、$F(x_0) = -1.08$ eV/nm となり、本文の数値と合います。比が 1 に近くなるのは、$s \ll x_0$、つまり波束の幅が、力の変わり方が目立つ長さ（ここでは中心までの距離 $x_0$）よりずっと小さいときです。大きな物の波束の幅はとても小さいので、比はほとんど 1 で、平均の位置は古典力学のとおりに動きます。

次の回：第12回「数学：行列と固有値を急ぎ足で」
