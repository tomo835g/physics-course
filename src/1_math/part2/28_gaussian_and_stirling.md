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

# 教材1「物理のための数学」第2部 第28回　物理によく出る積分（ガウス積分）と、大きな数の近似（スターリングの公式）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/1_math/part2/28_gaussian_and_stirling.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

空気 1 グラムの中には、分子がおおよそ $2\times10^{22}$ 個あります（空気 1 mol は約 29 g なので、$6.0\times10^{23}\div29\approx2\times10^{22}$）。この数を 1 個ずつ数えたり、それだけの個数の並べ方（階乗）をそのまま計算したりすることは、コンピュータにもできません。物理では、そのかわりに 2 つの道具を使います。1 つは、気体分子の速さの分布や量子力学の波などで何度も出てくる、釣り鐘の形の関数 $e^{-ax^2}$ の積分（**ガウス積分**）。もう 1 つは、巨大な数の階乗を、手で扱える式に置き換える近似（**スターリングの公式**）です。この回では、第 27 回「確率と分布（平均とばらつき）」と第 25 回「フーリエ変換」で「結果だけ使う」とした計算を、実際に行います。

**この回でできるようになること**

- ガウス積分 $\int e^{-ax^2}dx=\sqrt{\pi/a}$ と、$x^2e^{-ax^2}$ などの積分を、式と SymPy・数値積分で求められる
- 正規分布の規格化（全体の積分が 1）と、分散が $\sigma^2$ になることを、計算で確かめられる
- $n!$ の大きさを、スターリングの公式 $n!\approx\sqrt{2\pi n}\,(n/e)^n$ と $\ln N!\approx N\ln N-N$ で見積もり、その誤差を数で説明できる

**先に済ませておく回**：第4回「積分の復習：少しずつ足し合わせる」、第16回「面や立体で足し合わせる（重積分）」、第17回「円や球に合った座標（極座標・円筒座標・球座標）」、第27回「確率と分布（平均とばらつき）」

**この後の使い道**：教材6 第3回「数学：場合の数と確率、大きな数の近似（スターリングの公式）」、教材6 第7回「理想気体を統計力学で出し直す（数学：ガウス積分）」、教材6 第8回「気体の分子の速さの分布」で、ここで学ぶ道具を使います

```python
!pip install matplotlib-fontja
```

```python
import math
import numpy as np
import matplotlib.pyplot as plt
import matplotlib_fontja
import sympy as sp
from scipy import integrate, constants
```

## ガウス積分：$\int e^{-x^2}dx=\sqrt\pi$

釣り鐘の形の関数 $e^{-x^2}$ は、原始関数（微分すると $e^{-x^2}$ になる関数）を、よく知っている関数（多項式・指数関数・三角関数など）の組み合わせでは書けないことが知られています。それでも、$-\infty$ から $\infty$ までの積分だけは、きれいな値になります。この値は、第17回「円や球に合った座標（極座標・円筒座標・球座標）」で、重積分と極座標を使って求めました。流れをもう一度たどります。

求めたい値を $I=\int_{-\infty}^{\infty}e^{-x^2}dx$ とします。$I$ を 2 回掛けると、$x$ と $y$ の 2 つの変数の積分になります。

$$
I^2=\int_{-\infty}^{\infty}e^{-x^2}dx\int_{-\infty}^{\infty}e^{-y^2}dy=\iint e^{-(x^2+y^2)}dx\,dy
$$

$x$ も $y$ も $-\infty$ から $\infty$ まで動くので、足し合わせる範囲は平面全体です。$x^2+y^2=r^2$ なので、極座標 $(r,\varphi)$ にすると、平面全体は $0\le r<\infty$、$0\le\varphi<2\pi$ で、面積のかけらは $r\,dr\,d\varphi$（第17回）です。（$x,y$ の積分は正方形を広げたもの、極座標の積分は円を広げたもので、範囲の形が違いますが、$e^{-(x^2+y^2)}>0$ なので、正方形での値は内側の円と外側の円での値の間にはさまれ、答えは同じになります。くわしくは第17回。）

$$
I^2=\int_0^{2\pi}d\varphi\int_0^\infty e^{-r^2}\,r\,dr=2\pi\cdot\Bigl[-\tfrac12e^{-r^2}\Bigr]_0^\infty=2\pi\cdot\tfrac12=\pi
$$

$I>0$ なので $I=\sqrt\pi$ です。かけらの面積に付く $r$ のおかげで、$e^{-r^2}$ の積分が簡単にできたことが要点です。SymPy と数値積分で確かめます。

```python
x = sp.symbols("x", real=True)
print("SymPy：", sp.integrate(sp.exp(-x**2), (x, -sp.oo, sp.oo)))

value, error = integrate.quad(lambda t: np.exp(-t**2), -np.inf, np.inf)
print(f"quad：{value:.10f}、√π = {math.sqrt(math.pi):.10f}")
```

次に、形をグラフで見ます。$e^{-x^2}$ は $|x|$ が 2 ほどで 0.02 になり、$|x|=3$ ではほぼ 0 です。つまり、積分に効くのは、中心の近くの $|x|\lesssim 3$ だけです。

```python
xs = np.linspace(-4, 4, 400)
fig, ax = plt.subplots(figsize=(6, 3.5))
ax.plot(xs, np.exp(-xs**2))
ax.fill_between(xs, np.exp(-xs**2), alpha=0.3)
ax.set_xlabel("x（単位なしの量）")
ax.set_ylabel("e^{-x²}（単位なし）")
ax.set_title("ガウス関数：面積が √π ≈ 1.7725")
ax.grid(True)
plt.show()
```

## 係数 $a$ が付いた形：$\int e^{-ax^2}dx=\sqrt{\pi/a}$

物理では、$e^{-ax^2}$ の形で、$a$ に物理の量が入ります。$a>0$ のとき、$u=\sqrt a\,x$ と置き換えると（$dx=du/\sqrt a$）、

$$
\int_{-\infty}^{\infty}e^{-ax^2}dx=\frac1{\sqrt a}\int_{-\infty}^{\infty}e^{-u^2}du=\sqrt{\frac\pi a}
$$

です。$a$ が大きいほど関数は細くなるので、面積は小さくなります。単位を確かめましょう。$ax^2$ は指数の中にあるので単位がありません。$x$ が長さ [m] なら $a$ は [1/m²]、$\sqrt{\pi/a}$ は [m] で、$\int dx$ の単位 [m] と合います。

```python
a = sp.symbols("a", positive=True)
print("SymPy：", sp.integrate(sp.exp(-a * x**2), (x, -sp.oo, sp.oo)))

for a_val in [0.5, 2.0, 9.0]:
    value, _ = integrate.quad(lambda t: np.exp(-a_val * t**2), -np.inf, np.inf)
    print(f"a = {a_val}：quad {value:.6f}、√(π/a) = {math.sqrt(math.pi / a_val):.6f}")
```

### やってみよう

`a_val` を `[0.01, 100.0]` に変えて、$\sqrt{\pi/a}$ と合うか確かめましょう。$a$ が小さい（広い山）と面積は大きく、$a$ が大きい（細い山）と小さくなります。

## $x^2e^{-ax^2}$ などの積分：$a$ で微分する技

統計力学では、$\int x^2e^{-ax^2}dx$ のように、$x$ の累乗が付いた積分も出てきます。新しい計算を覚えなくても、**$a$ で微分する**と求まります。

$$
\int_{-\infty}^{\infty}e^{-ax^2}dx=\sqrt\pi\,a^{-1/2}
$$

の両辺を $a$ で微分します。左辺は、積分の中の $e^{-ax^2}$ を $a$ で微分するだけで（微分と積分の順序を入れ替えています。積分の範囲が $a$ によらず、$e^{-ax^2}$ が遠くで十分速く $0$ に近づくので、入れ替えてよいことが知られています。この理由は結果だけ使います）、$\dfrac{\partial}{\partial a}e^{-ax^2}=-x^2e^{-ax^2}$ です。右辺は $-\tfrac12\sqrt\pi\,a^{-3/2}$ になるので、

$$
\int_{-\infty}^{\infty}x^2e^{-ax^2}dx=\frac{\sqrt\pi}{2a^{3/2}}
$$

です。もう一度微分すれば、$x^4$ の積分も得られます。奇数の累乗（$x,x^3,\dots$）は、左右が打ち消し合って、$-\infty$ から $\infty$ では $0$ です。

```python
I0 = sp.integrate(sp.exp(-a * x**2), (x, -sp.oo, sp.oo))
I2 = -sp.diff(I0, a)       # a で微分して符号を変える → x^2 の積分
I4 = sp.diff(I0, a, 2)     # a で 2 回微分 → x^4 の積分
print("a で微分した結果  x^2：", sp.simplify(I2))
print("SymPy の直接計算  x^2：", sp.integrate(x**2 * sp.exp(-a * x**2), (x, -sp.oo, sp.oo)))
print("a で微分した結果  x^4：", sp.simplify(I4))
print("SymPy の直接計算  x^4：", sp.integrate(x**4 * sp.exp(-a * x**2), (x, -sp.oo, sp.oo)))
```

気体の分子の速さのように、$0$ から $\infty$ までしかとらない量（速さは負にならない）では、被積分関数が偶関数なら、半分になるだけです。$0$ から $\infty$ までの奇数の累乗は、$u=x^2$ と置き換えれば（$x\,dx=du/2$）、$e^{-au}$ の積分になり、手で計算できます（例：$\int_0^\infty x^3e^{-ax^2}dx=\tfrac12\int_0^\infty ue^{-au}du=\dfrac1{2a^2}$。最後は部分積分）。

```python
print("∫0^∞ x^2 e^{-ax^2} dx =", sp.integrate(x**2 * sp.exp(-a * x**2), (x, 0, sp.oo)))
print("∫0^∞ x^3 e^{-ax^2} dx =", sp.integrate(x**3 * sp.exp(-a * x**2), (x, 0, sp.oo)))
```

まとめると、よく使うのは次の形です（$a>0$）。

| 積分 | 値 |
|---|---|
| $\displaystyle\int_{-\infty}^{\infty}e^{-ax^2}dx$ | $\sqrt{\pi/a}$ |
| $\displaystyle\int_{-\infty}^{\infty}x^2e^{-ax^2}dx$ | $\dfrac{\sqrt\pi}{2a^{3/2}}$ |
| $\displaystyle\int_0^\infty x^2e^{-ax^2}dx$ | $\dfrac{\sqrt\pi}{4a^{3/2}}$ |
| $\displaystyle\int_0^\infty x^3e^{-ax^2}dx$ | $\dfrac1{2a^2}$ |

### やってみよう

SymPy で $\int_{-\infty}^{\infty}x^6e^{-ax^2}dx$ を、$a$ で 3 回微分する方法（`-sp.diff(I0, a, 3)`）と直接計算で求めて、合うか確かめましょう。

## 正規分布の規格化と、分散が $\sigma^2$ になること

第27回「確率と分布（平均とばらつき）」で、正規分布

$$
f(x)=\frac1{\sqrt{2\pi}\,\sigma}\exp\Bigl(-\frac{(x-\mu)^2}{2\sigma^2}\Bigr)
$$

を、結果だけ使いました。ここで確かめます。$t=x-\mu$ と置くと、中心が $0$ にそろいます。$a=1/(2\sigma^2)$ とすると、

- 規格化：$\displaystyle\int e^{-t^2/2\sigma^2}dt=\sqrt{\pi/a}=\sqrt{2\pi}\,\sigma$ なので、前の係数 $\dfrac1{\sqrt{2\pi}\,\sigma}$ を掛けると全体の積分がちょうど 1 になる
- 分散：$\displaystyle\int t^2e^{-t^2/2\sigma^2}dt=\dfrac{\sqrt\pi}{2a^{3/2}}=\sqrt{2\pi}\,\sigma^3$ なので、係数を掛けると $\sigma^2$ になる

つまり、$\sigma$ はたしかに標準偏差です。SymPy で、$\sigma$ を文字のまま確かめます。

```python
sigma = sp.symbols("sigma", positive=True)
mu = sp.symbols("mu", real=True)
pdf = sp.exp(-(x - mu) ** 2 / (2 * sigma**2)) / (sp.sqrt(2 * sp.pi) * sigma)

total = sp.integrate(pdf, (x, -sp.oo, sp.oo))
mean = sp.integrate(x * pdf, (x, -sp.oo, sp.oo))
var = sp.integrate((x - mu) ** 2 * pdf, (x, -sp.oo, sp.oo))
print("全体の積分：", sp.simplify(total))
print("平均      ：", sp.simplify(mean))
print("分散      ：", sp.simplify(var))
```

## ガウス関数のフーリエ変換もガウス関数になること

第25回「フーリエ変換」では、ガウス関数 $g(t)=e^{-t^2/(2\sigma^2)}$（$\sigma$ [s] は幅の目安）のフーリエ変換が

$$
F(f)=\int_{-\infty}^{\infty}g(t)\,e^{-2\pi ift}\,dt=\sigma\sqrt{2\pi}\;e^{-2\pi^2\sigma^2f^2}
$$

になることを、結果だけ使いました（$f$ は振動数 [Hz]）。ここで、この回の道具で導きます。

**1. $f=0$ のときの値。** $e^{0}=1$ なので、$F(0)=\int e^{-t^2/2\sigma^2}dt=\sqrt{2\pi}\,\sigma$ です。前の節で確かめた正規分布の規格化の積分そのものです。

**2. 虚部は消える。** $e^{-2\pi ift}=\cos(2\pi ft)-i\sin(2\pi ft)$（オイラーの公式）で、$g(t)\sin(2\pi ft)$ は奇関数（$t$ を $-t$ にすると符号が変わる）なので、$-\infty$ から $\infty$ では $0$ です。残るのは

$$
F(f)=\int_{-\infty}^{\infty}e^{-t^2/2\sigma^2}\cos(2\pi ft)\,dt
$$

です。

**3. $f$ で微分する。** 前の節の「$a$ で微分する技」と同じように、積分の中を $f$ で微分します。$\dfrac{\partial}{\partial f}\cos(2\pi ft)=-2\pi t\sin(2\pi ft)$ なので、

$$
\frac{dF}{df}=-2\pi\int_{-\infty}^{\infty}t\,e^{-t^2/2\sigma^2}\sin(2\pi ft)\,dt
$$

ここで、$t\,e^{-t^2/2\sigma^2}=-\sigma^2\dfrac{d}{dt}e^{-t^2/2\sigma^2}$ を使って部分積分します（端の項 $\bigl[e^{-t^2/2\sigma^2}\sin(2\pi ft)\bigr]_{-\infty}^{\infty}$ は $0$）。

$$
\frac{dF}{df}=2\pi\sigma^2\int_{-\infty}^{\infty}\Bigl(\frac{d}{dt}e^{-t^2/2\sigma^2}\Bigr)\sin(2\pi ft)\,dt=-2\pi\sigma^2\int_{-\infty}^{\infty}e^{-t^2/2\sigma^2}\cdot2\pi f\cos(2\pi ft)\,dt=-4\pi^2\sigma^2f\,F(f)
$$

**4. 微分方程式を解く。** $\dfrac{dF}{df}=-4\pi^2\sigma^2f\,F$ は、第11回「1階の微分方程式を解く（変数分離）」の形です。$\dfrac{dF}{F}=-4\pi^2\sigma^2f\,df$ を積分すると $\ln F=-2\pi^2\sigma^2f^2+C$、つまり $F(f)=F(0)\,e^{-2\pi^2\sigma^2f^2}$ です。1 の $F(0)=\sigma\sqrt{2\pi}$ を入れると、上の式になります。

単位も確かめます。$\sigma^2f^2$ は [s²]×[1/s²] で単位がなく、指数の中に入れてよい量です。前の係数 $\sigma\sqrt{2\pi}$ は [s] で、$\int dt$ の単位 [s] と合います。SymPy でも確かめます。

```python
t_sym = sp.symbols("t", real=True)
f_sym = sp.symbols("f", real=True)
F = sp.integrate(sp.exp(-t_sym**2 / (2 * sigma**2)) * sp.cos(2 * sp.pi * f_sym * t_sym), (t_sym, -sp.oo, sp.oo))
print("SymPy の F(f)：", sp.simplify(F))
print("式との差    ：", sp.simplify(F - sigma * sp.sqrt(2 * sp.pi) * sp.exp(-2 * sp.pi**2 * sigma**2 * f_sym**2)))
```

（よく見る別のやり方は、指数の中を平方完成する方法です。ただし途中で複素数だけずらした積分が出てきて、それが元と同じ値になる理由に、この教材の範囲を超える数学が要るので、ここでは上のやり方を使いました。）


## 階乗はどれほど速く大きくなるか

ここから後半です。$n!=n\times(n-1)\times\cdots\times2\times1$ は、$n$ 個のものを 1 列に並べる並べ方の数です。第27回の二項分布の係数 $\binom nk=\dfrac{n!}{k!(n-k)!}$ にも出てきました。

階乗の増え方を、$2^n$ や $n^2$ と比べてみます。

```python
for n in [5, 10, 20, 50, 100]:
    f = math.factorial(n)
    print(f"n = {n:3d}：n² = {n**2:6d}、2^n = {2**n:.3e}、n! = {f:.3e}")
```

$n=100$ で、$n!$ は約 $10^{158}$ になります。見える範囲の宇宙にある原子の数（おおよそ $10^{80}$ と見積もられています）をはるかに超えます。$n=10^{23}$ の階乗は、数字で書き出すだけで約 $2\times10^{24}$ 桁にもなり、そのまま計算するのは不可能です。

そこで、$n!$ そのものでなく、**対数** $\ln n!$ を考えます。階乗は積ですが、対数にすると和になります。

$$
\ln n!=\ln1+\ln2+\cdots+\ln n=\sum_{k=1}^n\ln k
$$

## $\ln n!$ を、足し算と積分で近似する

$\sum_{k=1}^n\ln k$ は、幅 1、高さ $\ln k$ の長方形の面積の和です。この長方形は、曲線 $y=\ln x$ の下の面積に近い（第4回「積分の復習：少しずつ足し合わせる」で見た、積分は細かい長方形の和、の逆の見方です）ので、

$$
\ln n!\approx\int_1^n\ln x\,dx=\bigl[x\ln x-x\bigr]_1^n=n\ln n-n+1
$$

となります（$\dfrac{d}{dx}(x\ln x-x)=\ln x+1-1=\ln x$ で確かめられます）。$n$ が大きければ最後の $+1$ は無視でき、

$$
\boxed{\ln n!\approx n\ln n-n}
$$

です。実際に、足し算と近似を比べて、絵にしてみます。`math.lgamma(n + 1)` は $\ln n!$ を、巨大な数を作らずに計算する関数です（$\Gamma(n+1)=n!$ の対数、という意味です。この回では $\ln n!$ を計算してくれる関数として使います）。

```python
ns = np.arange(1, 101)
ln_fact = np.array([math.lgamma(n + 1) for n in ns])     # ln n!
approx = ns * np.log(ns) - ns                             # n ln n - n

fig, ax = plt.subplots(figsize=(6, 3.8))
ax.plot(ns, ln_fact, label="ln n!（正確）")
ax.plot(ns, approx, "--", label="n ln n − n（近似）")
ax.set_xlabel("n（個数）")
ax.set_ylabel("対数（単位なし）")
ax.legend()
ax.grid(True)
plt.show()

for n in [10, 100, 1000, 10**6]:
    exact = math.lgamma(n + 1)
    app = n * math.log(n) - n
    print(f"n = {n:>8}：ln n! = {exact:.6g}、n ln n − n = {app:.6g}、相対誤差 = {(exact - app) / exact:.2e}")
```

$\ln n!$ そのものが大きくなると、$n\ln n-n$ との差（約 $\tfrac12\ln(2\pi n)$、次の節）は、相対的にはどんどん小さくなります。$n=10^6$ では、相対誤差が $10^{-6}$ より小さくなります。物理で扱う $n\sim10^{23}$ では、これで十分すぎる精度です。

## スターリングの公式：$n!\approx\sqrt{2\pi n}\,(n/e)^n$

もっと精度が欲しいときのために、近似をもう 1 段階よくした式があります。**スターリングの公式**です。

$$
n!\approx\sqrt{2\pi n}\left(\frac ne\right)^n
$$

対数をとると、$\ln n!\approx n\ln n-n+\tfrac12\ln(2\pi n)$ で、先ほどの $n\ln n-n$ に $\tfrac12\ln(2\pi n)$ が付いた形です。導き方の筋道だけ書きます。$n!=\int_0^\infty t^ne^{-t}dt$ という積分の形（$\Gamma$ 関数）があり、被積分関数 $t^ne^{-t}$ は $t=n$ のあたりに鋭い山を作ります。山の頂上のまわりを $t^ne^{-t}\approx n^ne^{-n}\exp\Bigl(-\dfrac{(t-n)^2}{2n}\Bigr)$ と**ガウス関数で近似**して、この回のガウス積分 $\int e^{-(t-n)^2/2n}dt=\sqrt{2\pi n}$ を当てると、上の式が出ます。つまり、**スターリングの公式の $\sqrt{2\pi n}$ は、ガウス積分から来ています**。この導出は、この回では結果だけ使います。

ではどのくらい合うか、表にします。表の数は、すべてコードで計算した値です。

```python
print(f"{'n':>4} {'n!（正確）':>12} {'スターリング':>14} {'相対誤差':>10} {'1/(12n)':>10}")
for n in [1, 2, 3, 5, 10, 20, 50, 100]:
    exact = math.factorial(n)
    stirling = math.sqrt(2 * math.pi * n) * (n / math.e) ** n
    rel = (exact - stirling) / exact
    print(f"{n:>4} {exact:>12.4e} {stirling:>14.4e} {rel:>10.4%} {1 / (12 * n):>10.4%}")
```

$n=1$ でも誤差は約 8%、$n=10$ で 1% 以下、$n=100$ で約 0.08% です。相対誤差が $\dfrac1{12n}$ にほぼ等しい（この次の項の大きさです）ことも読み取れます。つまり、$n!\approx\sqrt{2\pi n}\,(n/e)^n\Bigl(1+\dfrac1{12n}\Bigr)$ とすれば、さらに合います。次のコードで、この補正の効果を見てください。

```python
for n in [1, 5, 10]:
    exact = math.factorial(n)
    stirling = math.sqrt(2 * math.pi * n) * (n / math.e) ** n
    better = stirling * (1 + 1 / (12 * n))
    print(f"n = {n:>2}：補正なしの誤差 {(exact - stirling) / exact:.4%}、補正ありの誤差 {(exact - better) / exact:.4%}")
```

「相対誤差が約 $1/(12n)$」という値は、スターリングの公式の補正項としてよく知られた結果で、ここではコードの出力と照らして確かめました（手元の数学公式集などの「スターリングの級数」に載っています）。

### やってみよう

`n` の値に $150$ を加えて、相対誤差が $1/(12n)$ と合っているか見ましょう。次に $200$ を加えてみましょう。`math.factorial(200)` は計算できますが、約 $8\times10^{374}$ と大きすぎて、`float`（約 $1.8\times10^{308}$ まで）に収まらず、`OverflowError` になります。そのときは、対数で比べる方法（`math.lgamma(n + 1)` と、スターリングの公式の対数 $n\ln n-n+\tfrac12\ln(2\pi n)$ の差をとる）が役に立ちます。

## 物理での使い道

### 気体分子の速さの分布：規格化

質量 $m$ [kg] の分子が、温度 $T$ [K] の気体の中で、速さ $v$ [m/s] を持つ確率は、マクスウェル分布（教材6 第8回「気体の分子の速さの分布」）

$$
f(v)=4\pi\Bigl(\frac m{2\pi k_BT}\Bigr)^{3/2}v^2\exp\Bigl(-\frac{mv^2}{2k_BT}\Bigr)
$$

で表されます（$k_B$ はボルツマン定数）。全体の積分が 1 になることを、この回の公式で確かめます。$a=\dfrac m{2k_BT}$ と置くと、$\displaystyle\int_0^\infty v^2e^{-av^2}dv=\dfrac{\sqrt\pi}{4a^{3/2}}$ なので、

$$
4\pi\Bigl(\frac a\pi\Bigr)^{3/2}\cdot\frac{\sqrt\pi}{4a^{3/2}}=\frac{4\pi\,a^{3/2}\sqrt\pi}{\pi^{3/2}\cdot4a^{3/2}}=1
$$

です。さらに、平均の速さは $\displaystyle\langle v\rangle=4\pi\Bigl(\frac a\pi\Bigr)^{3/2}\int_0^\infty v^3e^{-av^2}dv=4\pi\Bigl(\frac a\pi\Bigr)^{3/2}\frac1{2a^2}=\sqrt{\frac{8k_BT}{\pi m}}$ と求まります。窒素分子 N₂（分子量約 28.0）、300 K で数値を見ます。`scipy.constants` のボルツマン定数と原子質量定数を使います。

```python
k_B = constants.k                      # ボルツマン定数 [J/K]（scipy.constants、CODATA の値）
m = 28.0 * constants.atomic_mass       # N2 分子 1 個の質量 [kg]（分子量は約 28.0 を使用）
T = 300.0                              # 温度 [K]

a_val = m / (2 * k_B * T)              # [s²/m²]
def maxwell(v):
    return 4 * np.pi * (a_val / np.pi) ** 1.5 * v**2 * np.exp(-a_val * v**2)

norm, _ = integrate.quad(maxwell, 0, np.inf)
mean_v, _ = integrate.quad(lambda v: v * maxwell(v), 0, np.inf)
print(f"全体の積分：{norm:.6f}")
print(f"平均の速さ（数値）：{mean_v:.2f} m/s、式 √(8kT/πm)：{math.sqrt(8 * k_B * T / (math.pi * m)):.2f} m/s")

vs = np.linspace(0, 1500, 500)
fig, ax = plt.subplots(figsize=(6, 3.5))
ax.plot(vs, maxwell(vs))
ax.set_xlabel("速さ v [m/s]")
ax.set_ylabel("確率密度 f(v) [s/m]")
ax.set_title("N2 分子の速さの分布（300 K）")
ax.grid(True)
plt.show()
```

確率密度 $f(v)$ の単位は、確率（単位なし）÷ 速さ [m/s] で [s/m] です。窒素分子の平均の速さは、約 480 m/s という結果が出ます。300 K（27 ℃）の空気中の音速はおおよそ 350 m/s なので、その 1.4 倍ほどです。

### 数える：$\ln N!\approx N\ln N-N$

統計力学では、$N$ 個の粒子を並べる場合の数の対数（エントロピーの元になる量です。教材6 第4回「粒子の並べ方を数える：エントロピーの正体」）が出てきます。そこで、$N\sim10^{23}$ の $\ln N!$ が必要になります。

```python
N = 6.02214076e23                     # アボガドロ定数（SI の定義値、1 mol の個数）
exact = math.lgamma(N + 1)            # ln N!（巨大な数を作らず直接計算）
approx = N * math.log(N) - N
print(f"ln N!（lgamma）  ：{exact:.10e}")
print(f"N ln N − N        ：{approx:.10e}")
# 差は ½ ln(2πN)（スターリングの公式の補正項）。float の桁数では引き算で見えないので、式で比べる
correction = 0.5 * math.log(2 * math.pi * N)
print(f"差の大きさ ½ ln(2πN) = {correction:.1f}")
print(f"相対誤差 ≈ {correction / exact:.1e}")
```

$\ln N!$ は約 $3\times10^{25}$ ですが、$N\ln N-N$ との差（補正項 $\tfrac12\ln(2\pi N)$）は 28 ほどにすぎません。上の 2 つの値が表示の桁まで同じなのは、そのためです（実際の引き算は、`float` の桁数では差が見えません）。相対誤差は $10^{-24}$ ほどで、無視できます。（$N!$ そのものでは $e^{28}\approx10^{12}$ 倍のずれですが、物理で使うのは $\ln N!$ のほうなので、効くのは対数での差 28 だけです。）だから統計力学では、$\ln N!=N\ln N-N$ と、等号で書くことが多いのです。

### 二項分布が正規分布に近づく

第27回「確率と分布（平均とばらつき）」の二項分布 $P(k)=\binom nkp^k(1-p)^{n-k}$ は、$n$ が大きいと（正確には、分散 $np(1-p)$ が大きいとき）、正規分布（平均 $np$、分散 $np(1-p)$）に近づきます。$p$ が $0$ に近く $np$ が小さいままなら、$n$ が大きくても正規分布ではなく、第27回のポアソン分布に近くなります。この理由は、$\ln P(k)$ を $k=np$ のまわりで展開し、$\ln n!$ をスターリングの公式で置き換えると、$-\dfrac{(k-np)^2}{2np(1-p)}$ の形が出てくるからです（導出は省略します）。正規分布の前の係数 $1/\sqrt{2\pi np(1-p)}$ は、$n!$、$k!$、$(n-k)!$ に入れたスターリングの公式の 3 つの $\sqrt{2\pi\,\cdot}$ から出てきて、ちょうど正規分布の規格化の係数と一致します。数で比べます。

```python
p = 0.5
fig, axes = plt.subplots(1, 3, figsize=(10, 3))
for ax, n in zip(axes, [4, 20, 100]):
    k = np.arange(0, n + 1)
    ln_binom = np.array([math.lgamma(n + 1) - math.lgamma(kk + 1) - math.lgamma(n - kk + 1) for kk in k])
    prob = np.exp(ln_binom + k * math.log(p) + (n - k) * math.log(1 - p))
    mu, var = n * p, n * p * (1 - p)
    gauss = np.exp(-((k - mu) ** 2) / (2 * var)) / np.sqrt(2 * np.pi * var)
    ax.bar(k, prob, alpha=0.5, label="二項分布")
    ax.plot(k, gauss, "r.-", label="正規分布")
    ax.set_xlabel("表の回数 k")
    ax.set_ylabel("確率")
    ax.set_title(f"n = {n}")
    ax.set_xlim(mu - 4 * math.sqrt(var), mu + 4 * math.sqrt(var))
    ax.legend()
plt.tight_layout()
plt.show()

n = 100
k = 55
exact = math.exp(math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) + n * math.log(0.5))
var = n * 0.25
gauss = math.exp(-((k - 50) ** 2) / (2 * var)) / math.sqrt(2 * math.pi * var)
print(f"n = 100、k = 55：二項分布 {exact:.5f}、正規分布 {gauss:.5f}")
```

$n=4$ ではまだ少しずれますが、$n=100$ では、ほとんど重なります。

## 実例：コインを 100 万回投げて、表がちょうど半分になる確率

コインを $n=10^6$ 回投げて、表がちょうど $5\times10^5$ 回になる確率を考えます。二項分布の式 $\binom{n}{n/2}2^{-n}$ は、$(10^6)!$ が 500 万桁を超える数になるので、そのままは計算できません。スターリングの公式を使うと、

$$
\binom n{n/2}2^{-n}\approx\sqrt{\frac2{\pi n}}
$$

と簡単になります。$\binom n{n/2}=\dfrac{n!}{(n/2)!\,(n/2)!}$ の 3 つの階乗に $n!\approx\sqrt{2\pi n}(n/e)^n$ を入れると、累乗の部分は $\dfrac{(n/e)^n}{\left(\frac{n}{2e}\right)^n}=2^n$ で、$2^{-n}$ と打ち消し合います。残る平方根の部分は $\dfrac{\sqrt{2\pi n}}{(\sqrt{\pi n})^2}=\sqrt{\dfrac2{\pi n}}$ です。`lgamma` による正確な値と比べます。

```python
n = 10**6
exact = math.exp(math.lgamma(n + 1) - 2 * math.lgamma(n / 2 + 1) - n * math.log(2))
approx = math.sqrt(2 / (math.pi * n))
print(f"正確（lgamma）：{exact:.6e}")
print(f"スターリング  ：{approx:.6e}")
print(f"標準偏差 √(np(1-p)) = {math.sqrt(n * 0.25):.0f} 回（これくらいの幅で表の回数がばらつく）")
```

ちょうど半分になる確率は約 0.08% です。表の回数は、平均 50 万回のまわりに、標準偏差約 500 回の幅でばらつきます。$\sqrt{2/(\pi n)}=\dfrac1{\sqrt{2\pi}\cdot500}$ なので、この確率は、標準偏差 500 回の正規分布の山の高さそのものです。「ちょうど半分」の 1 点の確率は小さくても、半分の近くに集まる、という感覚（第27回の $1/\sqrt N$）と合っています。

## 例題

### 問1：$a$ が違うガウス積分（値を変えるだけ）

$\int_{-\infty}^{\infty}e^{-3x^2}dx$ を、式 $\sqrt{\pi/a}$ と `quad` の両方で求めて、比べてください。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを 1 つだけください。scipy.integrate.quad で、積分の範囲を無限大にするときの書き方を教えてください」

### 問2：スターリングの公式の誤差（値を変えるだけ）

$n=15$ と $n=30$ で、$n!$ とスターリングの公式 $\sqrt{2\pi n}\,(n/e)^n$ の相対誤差を求め、$1/(12n)$ と比べてください。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを 1 つだけください。相対誤差（（正確な値 − 近似）÷ 正確な値）を、Python で計算する書き方を教えてください」

### 問3：正規分布の 4 乗の平均（自分で考えて書く）

標準偏差 $\sigma$ の正規分布（平均 $0$）について、$\langle x^4\rangle=\int x^4f(x)dx$ を、SymPy で $\sigma$ を文字のまま求めてください。答えが $3\sigma^4$ になることを確かめ、$\langle x^4\rangle/\sigma^4$ が $3$（この比は「尖度（せんど）」と呼ばれ、正規分布ではいつも $3$）になることを、乱数（`rng = np.random.default_rng(0)`、`rng.normal(0, 1, 10**6)`）でも確かめてください。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを 1 つだけください。SymPy で、正の記号 sigma を宣言して、ガウス関数と x の 4 乗の積を、−∞ から ∞ まで積分する書き方を教えてください」

### 問4：気体分子の速さの分布を、温度で比べる（自分で考えて書く）

N₂ 分子で、温度を 100 K と 600 K にしたときの、平均の速さ $\sqrt{8k_BT/(\pi m)}$ [m/s] を求めてください。次に、2 つの温度の速さの分布を 1 つのグラフに描き、温度が高いと山がどう変わるかを、ことばで説明してください（面積はどちらも 1 のままです）。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを 1 つだけください。温度が上がると、速さの分布の山の位置と高さが変わるのに、面積が 1 のままなのはなぜか、考え方を教えてください」

## この回のポイント

- ガウス積分は $\int_{-\infty}^{\infty}e^{-ax^2}dx=\sqrt{\pi/a}$。重積分と極座標で求まり、$a$ で微分すると $x^2e^{-ax^2}$ などの積分も求まる。正規分布の規格化と分散が $\sigma^2$ になること、ガウス関数のフーリエ変換もガウス関数になることも、これで確かめられる
- 階乗は猛烈に大きくなるが、対数にすると足し算になり、$\ln n!\approx n\ln n-n$ と近似できる。さらに精密なスターリングの公式 $n!\approx\sqrt{2\pi n}\,(n/e)^n$ は、相対誤差が約 $1/(12n)$ と小さい
- $10^{23}$ 個の粒子を数える統計力学では、$\ln N!\approx N\ln N-N$ が使われる。二項分布が正規分布に近づくのも、同じ近似から出る

## 解答

### 問1の解答

```python
a_val = 3.0
value, _ = integrate.quad(lambda t: np.exp(-a_val * t**2), -np.inf, np.inf)
print(f"quad：{value:.8f}、√(π/a) = {math.sqrt(math.pi / a_val):.8f}")
```

$\sqrt{\pi/3}\approx1.0233$ で、合います。

### 問2の解答

```python
for n in [15, 30]:
    exact = math.factorial(n)
    stirling = math.sqrt(2 * math.pi * n) * (n / math.e) ** n
    print(f"n = {n}：相対誤差 {(exact - stirling) / exact:.5%}、1/(12n) = {1 / (12 * n):.5%}")
```

どちらも、相対誤差が $1/(12n)$ にほぼ等しくなります。

### 問3の解答

```python
sigma = sp.symbols("sigma", positive=True)
pdf0 = sp.exp(-x**2 / (2 * sigma**2)) / (sp.sqrt(2 * sp.pi) * sigma)
print("⟨x^4⟩ =", sp.simplify(sp.integrate(x**4 * pdf0, (x, -sp.oo, sp.oo))))

rng = np.random.default_rng(0)
samples = rng.normal(0, 1, 10**6)
print("乱数での ⟨x^4⟩/σ^4 =", np.mean(samples**4) / np.std(samples) ** 4)
```

SymPy では $3\sigma^4$ が出ます。乱数では 3 に近い値（乱数のばらつきで少しずれます）です。

### 問4の解答

```python
k_B = constants.k
m = 28.0 * constants.atomic_mass
vs = np.linspace(0, 2500, 600)

fig, ax = plt.subplots(figsize=(6, 3.5))
for T in [100.0, 600.0]:
    a_val = m / (2 * k_B * T)
    f = 4 * np.pi * (a_val / np.pi) ** 1.5 * vs**2 * np.exp(-a_val * vs**2)
    mean_v = math.sqrt(8 * k_B * T / (math.pi * m))
    print(f"T = {T:.0f} K：平均の速さ {mean_v:.1f} m/s、面積 {np.sum(f) * (vs[1] - vs[0]):.4f}")
    ax.plot(vs, f, label=f"{T:.0f} K")
ax.set_xlabel("速さ v [m/s]")
ax.set_ylabel("確率密度 f(v) [s/m]")
ax.legend()
ax.grid(True)
plt.show()
```

温度が高いと、山は速さの大きいほうへ動き、低く広くなります（平均の速さは $\sqrt T$ に比例します）。面積は 1 のままなので、山が広がる分だけ高さが下がります。

次の回：第29回「通してやってみる」
