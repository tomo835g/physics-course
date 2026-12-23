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

# 教材4「電磁気学」第2部 第22回　電磁波が生まれる：方程式から波動方程式を出す

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/4_electromagnetism/part2/22_wave_equation.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

## この回でできるようになること

- 電荷も電流もない真空のマクスウェル方程式から、回転の回転の公式 $\nabla\times(\nabla\times\vec E)=\nabla(\nabla\cdot\vec E)-\nabla^2\vec E$ を使って、電場と磁場の波動方程式を導き、波の速さ $1/\sqrt{\mu_0\varepsilon_0}$ が光の速さ $c$ になることを説明できる
- 平面波 $\vec E=E_0\cos(kx-\omega t)\,\hat y$、$\vec B=(E_0/c)\cos(kx-\omega t)\,\hat z$ が4つの式を満たすことを SymPy で確かめ、横波であること、$\vec E$ と $\vec B$ が直交して同じ位相で揺れること、$|\vec B|=|\vec E|/c$、進む向きが $\vec E\times\vec B$ の向きであることを読み取れる
- 電波から γ 線までを $c=f\lambda$ で並べ、1次元の波動方程式を差分で解いて、形を保って速さ $c$ で進むことと、刻みの選び方（クーラン数 $\le1$）を確かめられる

## 先に済ませておく回

第21回「マクスウェル方程式を各点の式に書き直す（微分の形）」（微分の形の4つの式、真空の中の式）、第20回「数学：湧き出しと渦（発散と回転）」（発散・回転、勾配、偏微分）。第19回「電場が変わっても磁場ができる（変位電流）と、マクスウェル方程式（積分の形）」の、変位電流の話も使います。

波動方程式そのものは、この回の中で急ぎ足で復習します（くわしくは、教材3 第9回「波を式で表す（波動方程式、数学：偏微分を急ぎ足で）」）。

```python
# 先頭のセル：グラフで日本語を使うための準備
!pip install -q matplotlib-fontja
```

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib_fontja  # 日本語をグラフに出すため
import sympy as sp
from scipy import constants as const  # 物理定数（CODATA という国際的な推奨値）

eps0 = const.epsilon_0     # 真空の誘電率 [F/m]
mu0 = const.mu_0           # 真空の透磁率 [T m/A]
c = const.c                # 光の速さ [m/s]

# SymPy で使う座標と時刻の記号（この回の最後まで、この名前のまま使う）
x, y, z, t = sp.symbols("x y z t", real=True)
cs = sp.symbols("c", positive=True)   # SymPy の中で使う光の速さの記号（数の c と区別する）


def div(F):
    """ベクトル場 F = [Fx, Fy, Fz]（SymPy の式）の発散"""
    return sp.simplify(sp.diff(F[0], x) + sp.diff(F[1], y) + sp.diff(F[2], z))


def curl(F):
    """ベクトル場 F = [Fx, Fy, Fz]（SymPy の式）の回転"""
    return [sp.simplify(sp.diff(F[2], y) - sp.diff(F[1], z)),
            sp.simplify(sp.diff(F[0], z) - sp.diff(F[2], x)),
            sp.simplify(sp.diff(F[1], x) - sp.diff(F[0], y))]


def grad(f):
    """スカラー場 f の勾配"""
    return [sp.diff(f, x), sp.diff(f, y), sp.diff(f, z)]


def laplacian(F):
    """ベクトル場 F の各成分に ∂²/∂x² + ∂²/∂y² + ∂²/∂z² を掛けたもの（ラプラシアン）"""
    return [sp.diff(Fi, x, 2) + sp.diff(Fi, y, 2) + sp.diff(Fi, z, 2) for Fi in F]
```

## 問い：変わった場は、どこへ、どれくらいの速さで伝わるか

スマホは、基地局から何 km も離れていても電波を受け取れます。電子レンジの中では、壁から出たマイクロ波が食べ物を温めます。太陽の光は、何もない宇宙を約 $1.5\times10^{11}\ \mathrm m$ 渡って、約8分20秒で地球に届きます。どれも、電場と磁場の「揺れ」が、電荷も電流もない空間を伝わっていく現象です。

第19回で見通したとおり、電荷も電流もない所でも、変わる磁場が電場の渦を作り、変わる電場が磁場の渦を作ります。これが次々につながれば、場は隣へ、そのまた隣へと伝わっていきそうです。第21回の「数値で確かめる：格子の上で差分を取る」の節では、電場と磁場の比を $E/B=c$ にした波の形の場が、速さがちょうど $c$ のときだけ、ファラデーの法則とアンペール・マクスウェルの法則を満たすことを、格子の上の差分で見ました。

この回は、そのことを方程式から導きます。やることは、マクスウェル方程式から磁場を消して、電場だけの式を作ることです。出てくる式は、ひもの波や音の波と同じ形の**波動方程式**で、その中に波の速さ $1/\sqrt{\mu_0\varepsilon_0}$ が現れます。

## 真空のマクスウェル方程式（この回で使う範囲）

第21回の微分の形の4つの式で、電荷も電流もない所（$\rho=0$、$\vec J=\vec0$）を考えます。この回では、これを「真空」と呼びます。

$$\nabla\cdot\vec E=0,\qquad \nabla\cdot\vec B=0,\qquad \nabla\times\vec E=-\frac{\partial\vec B}{\partial t},\qquad \nabla\times\vec B=\mu_0\varepsilon_0\frac{\partial\vec E}{\partial t}$$

成り立つ範囲を先にはっきりさせておきます。

- 考えている場所に、電荷も電流もないこと。電波を出すアンテナや、光を出す原子そのものの中は含まない（波が生まれる所は、この回の終わりで見通しだけ述べる）
- 物質の中ではないこと。ガラスや水の中では、物質の中の電荷が場に応えて動くので、その分を数えないといけない（光が水やガラスの中で遅くなるのはそのため。物質の中の式はこの教材では扱わないが、第23回「電磁波を動かして見る」で、ガラスの中を近似として少し見る）。空気は、ほとんど真空と同じとみなせる（空気の中の光の速さは、真空より約 0.03 % 遅いだけ）
- 場がなめらかなこと（微分の形を使うため）

## 数学：回転の回転の公式

磁場を消すために、ファラデーの法則 $\nabla\times\vec E=-\partial\vec B/\partial t$ の両辺の回転をもう一度とります。すると左辺に $\nabla\times(\nabla\times\vec E)$（**回転の回転**）が出てきます。これを書き直す公式が次です。

$$\nabla\times(\nabla\times\vec E)=\nabla(\nabla\cdot\vec E)-\nabla^2\vec E$$

右辺の $\nabla^2$ は**ラプラシアン**と呼ばれ、3つの向きの2階の偏微分を足したものです。$x,y,z$ の座標では、ベクトルの成分ごとに

$$\nabla^2E_x=\frac{\partial^2E_x}{\partial x^2}+\frac{\partial^2E_x}{\partial y^2}+\frac{\partial^2E_x}{\partial z^2}$$

と計算します（$E_y$、$E_z$ も同じ）。1つ目の項 $\nabla(\nabla\cdot\vec E)$ は、発散 $\nabla\cdot\vec E$（場所ごとに決まる数）の勾配です。

公式は、成分を書けば高校の数学で確かめられます。$x$ 成分を見ます。回転の定義（第20回）から $\nabla\times\vec E$ の $y$ 成分は $\partial_zE_x-\partial_xE_z$、$z$ 成分は $\partial_xE_y-\partial_yE_x$ です（$\partial_x$ は $\partial/\partial x$ の略）。そこで

$$\bigl[\nabla\times(\nabla\times\vec E)\bigr]_x=\partial_y\bigl(\partial_xE_y-\partial_yE_x\bigr)-\partial_z\bigl(\partial_zE_x-\partial_xE_z\bigr)$$

です。かっこを外して、偏微分の順番は入れかえてよい（場がなめらかなとき）ことを使うと

$$=\partial_x\partial_yE_y+\partial_x\partial_zE_z-\partial_y^2E_x-\partial_z^2E_x$$

です。ここで $\partial_x^2E_x$ を足して、同じものを引きます（値は変わりません）。足したほうを前の2つの項と、引いたほうを後ろの2つの項とまとめると

$$=\partial_x\bigl(\partial_xE_x+\partial_yE_y+\partial_zE_z\bigr)-\bigl(\partial_x^2+\partial_y^2+\partial_z^2\bigr)E_x=\partial_x(\nabla\cdot\vec E)-\nabla^2E_x$$

となって、公式の $x$ 成分です。$y$、$z$ 成分も同じように出ます。3つの成分をまとめて、SymPy で確かめます。$E_x,E_y,E_z$ は、中身を決めない「何かの関数」として置きます。

```python
# 中身を決めない、x, y, z の関数としての電場の3成分
Ex, Ey, Ez = [sp.Function(name)(x, y, z) for name in ["E_x", "E_y", "E_z"]]
E_any = [Ex, Ey, Ez]

lhs = curl(curl(E_any))                                         # ∇×(∇×E)
rhs = [g - l for g, l in zip(grad(div(E_any)), laplacian(E_any))]  # ∇(∇·E) − ∇²E
for name, a, b in zip("xyz", lhs, rhs):
    print(f"{name} 成分：左辺 − 右辺 =", sp.simplify(a - b))
```

3つの成分すべてで $0$ になりました。どんな電場でも（なめらかなら）成り立つ公式です。なお、ラプラシアンを「成分ごとに2階微分を足す」と計算できるのは、$x,y,z$ の座標で書いたときです（球座標などでは、もっと複雑な形になります。この教材では $x,y,z$ だけを使います）。

### やってみよう

上のセルの `E_any` を、具体的な場、たとえば `[x**2 * y, sp.sin(z), x * y * z]` に変えて、左辺と右辺を `print(lhs)`、`print(rhs)` で並べて見てみましょう。差が $0$ になるのは変わらないでしょうか。

## 電場の波動方程式を出す

準備ができました。ファラデーの法則の両辺の回転をとります。

$$\nabla\times(\nabla\times\vec E)=\nabla\times\left(-\frac{\partial\vec B}{\partial t}\right)=-\frac{\partial}{\partial t}\left(\nabla\times\vec B\right)$$

2つ目の等号では、場所の微分（回転）と時間の微分の順番を入れかえました（場がなめらかなら入れかえてよい）。右辺の $\nabla\times\vec B$ に、真空のアンペール・マクスウェルの法則を入れると

$$\nabla\times(\nabla\times\vec E)=-\mu_0\varepsilon_0\frac{\partial^2\vec E}{\partial t^2}$$

です。ここで磁場が消えました。左辺に回転の回転の公式を使い、真空のガウスの法則 $\nabla\cdot\vec E=0$ を入れると、1つ目の項が消えて $-\nabla^2\vec E$ だけが残ります。両辺の符号をそろえると

$$\boxed{\ \nabla^2\vec E=\mu_0\varepsilon_0\frac{\partial^2\vec E}{\partial t^2}\ }$$

が出ます。磁場も、まったく同じ手順で出ます。アンペール・マクスウェルの法則の両辺の回転をとり、ファラデーの法則を入れ、$\nabla\cdot\vec B=0$ を使うと

$$\nabla\times(\nabla\times\vec B)=\mu_0\varepsilon_0\frac{\partial}{\partial t}(\nabla\times\vec E)=-\mu_0\varepsilon_0\frac{\partial^2\vec B}{\partial t^2},\qquad\text{つまり}\qquad\boxed{\ \nabla^2\vec B=\mu_0\varepsilon_0\frac{\partial^2\vec B}{\partial t^2}\ }$$

です。

この2つの式が何を言っているかを、1次元で見ます。場が $x$ と $t$ だけで決まるなら、ラプラシアンは $\partial^2/\partial x^2$ だけになり、たとえば $E_y$ について

$$\frac{\partial^2E_y}{\partial t^2}=\frac{1}{\mu_0\varepsilon_0}\frac{\partial^2E_y}{\partial x^2}$$

です。教材3 で見た、張ったひもの波の式 $\partial^2y/\partial t^2=v^2\,\partial^2y/\partial x^2$ と同じ形で、$v^2$ の所に $1/(\mu_0\varepsilon_0)$ が入っています。つまり、電場と磁場の各成分は、速さ

$$v=\frac{1}{\sqrt{\mu_0\varepsilon_0}}$$

の波として伝わります。

単位を確かめます。$\mu_0$ は $\mathrm{T\,m/A}$、$\varepsilon_0$ は $\mathrm{C/(V\,m)}$ なので、掛けると $\mathrm{T\,C/(A\,V)}$ です。$\mathrm C=\mathrm{A\,s}$、$\mathrm T=\mathrm{V\,s/m^2}$（第21回）を入れると $\mathrm{s^2/m^2}$。だから $1/\sqrt{\mu_0\varepsilon_0}$ の単位は $\mathrm{m/s}$ で、たしかに速さです。

導き方で、どの式が効いたかを振り返っておきます。

- **変位電流の項**（アンペール・マクスウェルの法則の $\mu_0\varepsilon_0\,\partial\vec E/\partial t$）がなければ、右辺は $0$ になり、時間の2階微分が出てこない。波にならない（第19回で述べたとおり）
- ファラデーの法則の**マイナスの符号**が、右辺を $-\mu_0\varepsilon_0\,\partial^2\vec E/\partial t^2$ にし、左辺の $-\nabla^2\vec E$ と組み合わさって、波の式になった。符号が逆なら、$\nabla^2\vec E=-\mu_0\varepsilon_0\,\partial^2\vec E/\partial t^2$ という、波ではない式になる
- 波動方程式は、マクスウェル方程式から**出てくる**式で、マクスウェル方程式の代わりにはならない。波動方程式を満たしていても、$\nabla\cdot\vec E=0$ や、$\vec E$ と $\vec B$ を結ぶ式（ファラデーの法則など）を満たさない場は、真空の中の電磁波としてはありえない（このあと、縦波の例で確かめる）

## 波の速さ $1/\sqrt{\mu_0\varepsilon_0}$ と光の速さ

数を入れてみます。

```python
v_em = 1 / np.sqrt(mu0 * eps0)
print(f"μ0 = {mu0:.11e} T m/A")
print(f"ε0 = {eps0:.10e} F/m")
print(f"1/√(μ0 ε0) = {v_em:.10e} m/s")
print(f"光の速さ c = {c:.10e} m/s")
print(f"相対的な差 = {abs(v_em - c) / c:.1e}")
print(f"太陽から地球まで（1.496e11 m）にかかる時間 = {1.496e11 / v_em:.0f} s = {1.496e11 / v_em / 60:.1f} 分")
```

$1/\sqrt{\mu_0\varepsilon_0}\approx2.998\times10^8\ \mathrm{m/s}$ で、光の速さと、相対的な差が $10^{-12}$ より小さいところまで一致しました。電気の性質の定数 $\varepsilon_0$（クーロンの法則に入る）と、磁気の性質の定数 $\mu_0$（電流が作る磁場の式に入る）から、光の速さが出てくるのです。

歴史を短く述べておきます。マクスウェルは1860年代に、変位電流を含む方程式から、電場と磁場の波の速さを計算しました。その値は、それまでに電気と磁気の実験から求められていた数（今の言葉で言えば $1/\sqrt{\mu_0\varepsilon_0}$ にあたる数）で決まり、当時測られていた光の速さとよく合いました。そこからマクスウェルは「光は電磁波である」と考えました。電磁波が実際に作られて検出されたのは、ヘルツの実験（1888年に発表）です（第19回）。

一つ注意があります。国際単位系（SI）では、1983年から、光の速さ $c$ は**定義**で $299\,792\,458\ \mathrm{m/s}$ ちょうどとされています（$1\ \mathrm m$ の長さを、光の速さから決めている）。2019年の改定より前は、$\mu_0$ もちょうど $4\pi\times10^{-7}\ \mathrm{T\,m/A}$ と決められていたので、$\varepsilon_0=1/(\mu_0c^2)$ も決まった値でした。2019年の改定のあとは、$\mu_0$ は実験で求める量（測定で決まる別の定数から求める）になり、$\varepsilon_0$ は $1/(\mu_0c^2)$ で決まります。ですから、scipy.constants の値で計算した上の一致は、実験で確かめた結果ではなく、値の決め方から必ずそうなるものです（上に出たごくわずかな差は、$\mu_0$ と $\varepsilon_0$ を有限の桁数で書いた値を使ったことによる丸めです）。物理として大事なのは、マクスウェルの時代に、電気と磁気の実験と、光の速さの測定という、まったく別の実験の数が一致した、ということです。

### やってみよう

2019年より前の SI では、$\mu_0$ はちょうど $4\pi\times10^{-7}\ \mathrm{T\,m/A}$ と決められていました。`mu0` の代わりに `4 * np.pi * 1e-7` を使って $1/\sqrt{\mu_0\varepsilon_0}$ を計算し、今の値とどれくらい違うかを見てみましょう。

## 1次元の波動方程式の解 $f(x-ct)$（教材3 の復習）

波動方程式の解の形を、1次元で急ぎ足で復習します。

$$\frac{\partial^2E_y}{\partial t^2}=c^2\frac{\partial^2E_y}{\partial x^2}$$

どんな形の関数 $f$ でも（2回微分できるなめらかなものなら）、$E_y=f(x-ct)$ はこの式の解です。理由は、$s=x-ct$ と置くと、$x$ で1回微分するたびに $f'$ が出て（係数 $1$）、$t$ で1回微分するたびに $-c$ が掛かるからです（合成関数の微分）。2回微分すれば、$\partial_x^2E_y=f''(s)$、$\partial_t^2E_y=c^2f''(s)$ で、式が成り立ちます。同じように、$g(x+ct)$ も解で、一般の解はその足し算 $f(x-ct)+g(x+ct)$ です。SymPy で確かめます。

```python
f = sp.Function("f")
g = sp.Function("g")
Ey_general = f(x - cs * t) + g(x + cs * t)
print("∂²E/∂t² − c² ∂²E/∂x² =", sp.simplify(sp.diff(Ey_general, t, 2) - cs**2 * sp.diff(Ey_general, x, 2)))
```

$f(x-ct)$ の意味は、「時刻 $t$ の形は、時刻 $0$ の形を $+x$ の向きに $ct$ だけずらしたもの」です。$x-ct$ が同じ値になる所では、場の値も同じだからです。形は変わらず、速さ $c$ で $+x$ の向きに進みます。$g(x+ct)$ は $-x$ の向きに進みます。

光の速さで進む電場の山（パルス）を、時刻を変えて描いてみます。山の幅を $10\ \mathrm{cm}$ 程度にすると、$1\ \mathrm{ns}$（$10^{-9}\ \mathrm s$）で約 $30\ \mathrm{cm}$ 進むので、時間は ns で刻みます。

```python
E0_pulse = 1.0       # 山の高さ [V/m]
x0, sigma = 1.0, 0.1 # 最初の山の中心と幅 [m]


def pulse(xx):
    """時刻 0 の電場の山の形 [V/m]"""
    return E0_pulse * np.exp(-(xx - x0) ** 2 / (2 * sigma ** 2))


X_plot = np.linspace(0, 6, 1201)
plt.figure(figsize=(8, 3.5))
for t_ns in [0, 5, 10, 15]:
    plt.plot(X_plot, pulse(X_plot - c * t_ns * 1e-9), label=f"t = {t_ns} ns")
plt.xlabel("位置 x [m]")
plt.ylabel("電場 E_y [V/m]")
plt.title("E_y = f(x − ct)：形を保って +x 向きに進む")
plt.legend()
plt.show()
print(f"5 ns で進む距離 = c × 5 ns = {c * 5e-9:.3f} m")
```

5 ns ごとに約 $1.5\ \mathrm m$ ずつ、形を変えずに進んでいます。

### やってみよう

`pulse(X_plot - c * t_ns * 1e-9)` を `pulse(X_plot + c * t_ns * 1e-9)` に変えると、山はどちらへ進むでしょうか（$x_0$ を `5.0` にすると見やすくなります）。また、2つを足して半分にしたもの（`0.5 * (pulse(X_plot - ...) + pulse(X_plot + ...))`）も描いてみましょう。教材3 の「山は左右に分かれて進む」と同じ形になります。

## 平面波を方程式に入れて確かめる

電磁波の一番簡単な形として、$+x$ の向きに進む**平面波**を考えます（$x$ が同じ平面の上では、どこでも場が同じ）。

$$\vec E=E_0\cos(kx-\omega t)\,\hat y,\qquad \vec B=\frac{E_0}{c}\cos(kx-\omega t)\,\hat z$$

$\hat y$、$\hat z$ は $y$、$z$ の向きの長さ $1$ のベクトルです。$k$ は**波数**（$k=2\pi/\lambda$、$\lambda$ は波長）[$\mathrm{rad/m}$]、$\omega$ は**角振動数**（$\omega=2\pi f$、$f$ は周波数）[$\mathrm{rad/s}$] です。これが真空の4つの式を満たすかを、SymPy で確かめます。速さを決める $\omega$ と $k$ の関係は、まだ決めずにおきます。

```python
E0, k, omega = sp.symbols("E_0 k omega", positive=True)
phase = k * x - omega * t
E_pw = [0, E0 * sp.cos(phase), 0]
B_pw = [0, 0, E0 / cs * sp.cos(phase)]


def check_vacuum(E, B):
    """真空のマクスウェル方程式の4つの式で、左辺 − 右辺（0 なら満たす）を返す。μ0 ε0 = 1/c² を使う"""
    gauss_E = div(E)
    gauss_B = div(B)
    faraday = [sp.simplify(a + sp.diff(b, t)) for a, b in zip(curl(E), B)]
    ampere = [sp.simplify(a - sp.diff(e, t) / cs**2) for a, e in zip(curl(B), E)]
    return gauss_E, gauss_B, faraday, ampere


for name, res in zip(["∇·E", "∇·B", "ファラデー", "アンペール・マクスウェル"], check_vacuum(E_pw, B_pw)):
    print(f"{name}：", res)
```

2つの発散は $0$ ですが、ファラデーの法則とアンペール・マクスウェルの法則は、それぞれ $z$ 成分・$y$ 成分に $(\omega-ck)$ を含む項が残っています（SymPy の書き方によって、$c k-\omega$ のように並びが違って出ることがあります）。$\omega=ck$、つまり $\omega/k=c$ なら、どちらも $0$ になります。入れてみます。

```python
for name, res in zip(["∇·E", "∇·B", "ファラデー", "アンペール・マクスウェル"],
                     check_vacuum([sp.sympify(e).subs(omega, cs * k) for e in E_pw],
                                  [sp.sympify(b).subs(omega, cs * k) for b in B_pw])):
    print(f"{name}（ω = ck）：", res)
```

4つとも $0$ になりました。$\omega/k$ は、波の山が進む速さ（$f\lambda=\dfrac{\omega}{2\pi}\cdot\dfrac{2\pi}{k}$）なので、**この平面波は、速さ $c$ のときだけ真空のマクスウェル方程式を満たす**、ということです。第21回の格子の上の数値で、速さを $0.8c$ にするとずれが消えなかったのは、このためです。周波数と波長の関係は

$$c=f\lambda$$

です。平面波の式から読み取れることを、4つにまとめます。

- **横波**：$\vec E$ も $\vec B$ も、進む向き（$x$）に垂直（$y$ と $z$）。ひもの波のように、揺れる向きが進む向きに垂直な波を横波という。音の波（空気が進む向きに押し縮められる、縦波）とは違う
- **$\vec E$ と $\vec B$ は直交し、同じ位相**：$\vec E$ は $y$、$\vec B$ は $z$ の向きで、どちらも同じ $\cos(kx-\omega t)$ で揺れる。電場が山の所で、磁場も山
- **大きさの比は $|\vec B|=|\vec E|/c$**：どの場所・どの時刻でも。単位で見ると、$(\mathrm{V/m})/(\mathrm{m/s})=\mathrm{V\,s/m^2}=\mathrm T$ で、たしかに磁場の単位
- **進む向きは $\vec E\times\vec B$ の向き**：$\hat y\times\hat z=\hat x$ で、$+x$。電場から磁場へ右ねじを回したときに、ねじが進む向き

なぜ横波なのかは、真空のガウスの法則から分かります。試しに、進む向きに揺れる電場 $\vec E=E_0\cos(kx-\omega t)\,\hat x$（縦波）を考えます。各成分は波動方程式を満たしますが（$\omega=ck$ なら）、発散が $0$ になりません。

```python
E_long = [E0 * sp.cos(k * x - cs * k * t), 0, 0]
print("縦波の E の、波動方程式の左辺 − 右辺：",
      [sp.simplify(l - sp.diff(e, t, 2) / cs**2) for l, e in zip(laplacian(E_long), E_long)])
print("縦波の ∇·E =", div(E_long))
```

$\nabla\cdot\vec E=-kE_0\sin(kx-\omega t)$ で、電荷のない所の $\nabla\cdot\vec E=0$ に反します。だから真空の中を進む平面波は縦波にはなれません。これが、上で「波動方程式はマクスウェル方程式の代わりにはならない」と言ったことの例です。

$|\vec B|=|\vec E|/c$ がどれくらいの大きさかも見ておきます。

```python
for E_amp in [1.0, 100.0, 1000.0]:
    print(f"E0 = {E_amp:7.1f} V/m のとき、B0 = E0/c = {E_amp / c:.2e} T（地球の磁場 約 5e-5 T の {E_amp / c / 5e-5:.1e} 倍）")
```

電場が $1\ \mathrm{V/m}$ なら、磁場は約 $3.3\times10^{-9}\ \mathrm T$ です（地球の磁場の目安 $5\times10^{-5}\ \mathrm T$ の1万分の1以下）。$c$ が大きいので、テスラで測ると磁場はとても小さく見えます。ただ、これは単位の取り方によるもので、電磁波の中で磁場が「弱い」わけではありません（電磁波が運ぶエネルギーは、電場と磁場が半分ずつ受け持ちます。第24回「電磁波が運ぶエネルギー、光の反射と偏光」で扱います）。

平面波を、ある時刻の $x$ にそった形で描いておきます。磁場は $c$ 倍して、電場と同じ単位 $\mathrm{V/m}$ にそろえます。

```python
f_demo = 1.0e9                     # 周波数 1 GHz
lam_demo = c / f_demo              # 波長 [m]
k_demo, w_demo = 2 * np.pi / lam_demo, 2 * np.pi * f_demo
X_pw = np.linspace(0, 2 * lam_demo, 400)

fig = plt.figure(figsize=(8, 4))
ax = fig.add_subplot(projection="3d")
Ey_line = np.cos(k_demo * X_pw)                # t = 0 の E_y [V/m]（E0 = 1 V/m）
cBz_line = np.cos(k_demo * X_pw)               # t = 0 の c B_z [V/m]
ax.plot(X_pw * 100, Ey_line, 0 * X_pw, color="tab:blue", label="電場 E_y [V/m]")
ax.plot(X_pw * 100, 0 * X_pw, cBz_line, color="tab:red", label="c × 磁場 B_z [V/m]")
for i in range(0, len(X_pw), 20):
    ax.plot([X_pw[i] * 100] * 2, [0, Ey_line[i]], [0, 0], color="tab:blue", lw=0.6)
    ax.plot([X_pw[i] * 100] * 2, [0, 0], [0, cBz_line[i]], color="tab:red", lw=0.6)
ax.set_xlabel("x [cm]（進む向き）")
ax.set_ylabel("y")
ax.set_zlabel("z")
ax.set_title(f"1 GHz の平面波（t = 0、波長 {lam_demo * 100:.1f} cm）")
ax.legend(loc="upper left")
plt.show()
```

青の電場は $y$ の向き、赤の磁場は $z$ の向きに揺れ、山と谷の場所はそろっています。この形全体が、時間とともに $+x$ の向きに速さ $c$ で進みます。

平面波だけでなく、どんな形の波でも同じことが言えます。$E_y=f(x-ct)$（$f$ は何でもよい）に対して、$B_z=f(x-ct)/c$ とすると、4つの式を満たすかを確かめます。

```python
E_f = [0, f(x - cs * t), 0]
B_f = [0, 0, f(x - cs * t) / cs]
for name, res in zip(["∇·E", "∇·B", "ファラデー", "アンペール・マクスウェル"], check_vacuum(E_f, B_f)):
    print(f"{name}：", res)
```

どんな形の山でも、電場と、それに $1/c$ を掛けた磁場が直交してそろって進めば、真空のマクスウェル方程式の解になります。前の節で描いた電場の山にも、同じ形の磁場の山がついて進んでいる、ということです。

### やってみよう

`B_pw` の磁場の符号を逆にして（`-E0 / cs * sp.cos(phase)`）、$\omega=ck$ を入れたときに4つの式が満たされるかを確かめましょう。満たされないなら、$\omega$ をどう変えれば満たされるでしょうか（ヒント：$\omega=-ck$ は、進む向きが逆の波を表します）。

## 電磁波のスペクトル：電波から γ 線まで

真空の中では、どんな周波数の電磁波も同じ速さ $c$ で進みます。周波数 $f$ と波長 $\lambda$ は $c=f\lambda$ で結ばれていて、周波数が高いほど波長が短くなります。電磁波は、波長によって呼び名が変わります。並べたものを**スペクトル**と呼びます。境目ははっきり決まっているわけではなく、下の値は目安です。

```python
# 呼び名と波長の範囲の目安 [m]（境目は分野や決まりによって違う）
bands = [
    ("γ線", 1e-14, 1e-11),
    ("X線", 1e-11, 1e-8),
    ("紫外線", 1e-8, 380e-9),
    ("可視光", 380e-9, 780e-9),
    ("赤外線", 780e-9, 1e-3),
    ("マイクロ波", 1e-3, 1.0),
    ("電波（長い）", 1.0, 1e5),
]
# 身近な例と周波数 [Hz]（可視光は波長から）
examples = [
    ("AM ラジオ 1 MHz", 1.0e6),
    ("FM ラジオ 80 MHz", 80e6),
    ("電子レンジ 2.45 GHz", 2.45e9),
    ("Wi-Fi 5 GHz", 5.0e9),
    ("緑の光 550 nm", c / 550e-9),
]

print(f"{'例':<22}{'周波数 [Hz]':>14}{'波長 [m]':>14}")
for name, freq in examples:
    print(f"{name:<22}{freq:>14.3e}{c / freq:>14.3e}")

fig, ax = plt.subplots(figsize=(10, 3))
colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(bands)))
for (name, lo, hi), col in zip(bands, colors):
    ax.axvspan(lo, hi, color=col, alpha=0.5)
    ax.text(np.sqrt(lo * hi), 0.85, name, ha="center", fontsize=9)
for i, (name, freq) in enumerate(examples):
    ax.plot(c / freq, 0.2 + 0.12 * i, "ko")
    ax.text(c / freq * 1.6, 0.2 + 0.12 * i, name, va="center", fontsize=8)
ax.set_xscale("log")
ax.set_xlim(1e-14, 1e5)
ax.set_ylim(0, 1)
ax.set_yticks([])
ax.set_xlabel("波長 λ [m]（対数）")
ax.set_title("電磁波のスペクトル（境目は目安）")
plt.show()
```

いくつか読んでおきます。

- 日本の FM ラジオ（およそ 76〜95 MHz）は、波長が $3\sim4\ \mathrm m$ ほど。AM ラジオ（およそ 0.5〜1.6 MHz）は数百 m
- 電子レンジの $2.45\ \mathrm{GHz}$ は、波長が約 $12\ \mathrm{cm}$。Wi-Fi はおもに $2.4\ \mathrm{GHz}$ 帯と $5\ \mathrm{GHz}$ 帯を使い、$2.4\ \mathrm{GHz}$ 帯は電子レンジと同じ周波数のあたり（電子レンジを使うと Wi-Fi がつながりにくくなることがあるのは、このため）
- 目に見える光（可視光）は、波長がおよそ $380\sim780\ \mathrm{nm}$ のごく狭い範囲（赤が長く、紫が短い）。周波数は $10^{14}\ \mathrm{Hz}$ の桁
- 「マイクロ波」は、電波の中の波長の短い側を呼ぶ名前で、電波の一部として数えることも多い

電波も光も X線も、同じ方程式に従う同じ種類の波で、違いは波長（周波数）だけです。物に当たったときの振る舞い（体を通り抜けるか、肌を日焼けさせるか）は波長によって大きく変わります。光が原子や分子とどうやりとりするか（とくに、紫外線や X線が日焼けや電離（原子や分子から電子をはぎ取ること）を起こすこと）を理解するには、量子力学（光を粒の集まりとみる見方も含む）が要ります（教材7「量子力学」）。

### やってみよう

`examples` に、自分のスマホや身の回りの機器の周波数（たとえば、Bluetooth の $2.4\ \mathrm{GHz}$、赤い光 $650\ \mathrm{nm}$）を足して、波長を出してみましょう。可視光の例は `c / 波長` で周波数にしてから入れます。

## 数値で解く：差分で波を進める

波動方程式を、コンピュータで少しずつ進めて解いてみます。$E_y(x,t)$ だけを考え、1次元の

$$\frac{\partial^2E_y}{\partial t^2}=c^2\frac{\partial^2E_y}{\partial x^2}$$

を、場所を $\Delta x$、時間を $\Delta t$ の刻みで区切って解きます。$E_j^n=E_y(j\Delta x,\ n\Delta t)$ と書き、2階微分を2階の差分（「隣との差の差」÷ 刻みの2乗）で置きかえると

$$\frac{E_j^{n+1}-2E_j^n+E_j^{n-1}}{\Delta t^2}=c^2\,\frac{E_{j+1}^n-2E_j^n+E_{j-1}^n}{\Delta x^2}$$

です。両辺に $\Delta t^2$ を掛けて、次の時刻の値 $E_j^{n+1}$ について解くと

$$E_j^{n+1}=2E_j^n-E_j^{n-1}+S^2\left(E_{j+1}^n-2E_j^n+E_{j-1}^n\right),\qquad S=\frac{c\,\Delta t}{\Delta x}$$

です（教材3 第9回と同じ式で、$v$ を $c$ に、$r$ と書いた数を $S$ にしたもの）。今と1つ前の時刻の値から、次の時刻の値が決まります。$S$ は、1回の時間の刻みで波が進む距離 $c\Delta t$ が、場所の刻み $\Delta x$ の何個ぶんかを表す数で、**クーラン数**と呼ばれます。

最初の2つの時刻には、$+x$ の向きに進む山を置きます（$n=0$ は山、$n=1$ は山を $c\Delta t$ だけ $+x$ へずらしたもの）。こうしておくと、山は右へだけ進みます。両端は $E_y=0$ に固定しますが、山が端に届く前に計算を止めます。

```python
def solve_wave_1d(S, dx, L=6.0, t_end=10e-9, shape=pulse):
    """1次元の波動方程式 ∂²E/∂t² = c² ∂²E/∂x² を差分で解く。S = c dt / dx（クーラン数）。
    最初は +x 向きに進む山 shape(x)（ふだんは上の pulse）。両端は E = 0。
    戻り値：位置 X [m]、各時刻 [s] の配列、各時刻の E [V/m] を並べた2次元の配列"""
    X = np.arange(0.0, L + dx / 2, dx)
    dt = S * dx / c                       # 時間の刻み [s]
    nt = int(round(t_end / dt))           # 進める回数
    E_prev = shape(X)                     # n = 0
    E_now = shape(X - c * dt)             # n = 1：c dt だけ +x へずらした形
    E_now[0] = E_now[-1] = 0.0
    history = [E_prev, E_now]
    for n in range(1, nt):
        E_next = np.zeros_like(E_now)     # 両端は 0 のまま
        E_next[1:-1] = (2 * E_now[1:-1] - E_prev[1:-1]
                        + S**2 * (E_now[2:] - 2 * E_now[1:-1] + E_now[:-2]))
        E_prev, E_now = E_now, E_next
        history.append(E_now)
    times = np.arange(len(history)) * dt
    return X, times, np.array(history)


fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for S in [1.0, 0.5, 1.02]:
    X, times, hist = solve_wave_1d(S, dx=0.01)
    T = times[-1]
    err = np.max(np.abs(hist[-1] - pulse(X - c * T)))
    print(f"S = {S}：t = {T * 1e9:.2f} ns、厳密な答え f(x − ct) との差の最大 = {err:.1e} V/m")
    if S <= 1.0:
        axes[0].plot(X, hist[-1], label=f"S = {S}")
    axes[1].semilogy(times * 1e9, np.max(np.abs(hist), axis=1), label=f"S = {S}")
axes[0].plot(X, pulse(X - c * T), "k--", lw=1, label="厳密な答え")
axes[0].plot(X, pulse(X), color="gray", lw=1, label="t = 0")
axes[0].set_xlabel("位置 x [m]")
axes[0].set_ylabel("電場 E_y [V/m]")
axes[0].set_title("t = 10 ns の形（S ≦ 1）")
axes[0].legend(fontsize=8)
axes[1].set_xlabel("時刻 t [ns]")
axes[1].set_ylabel("max|E_y| [V/m]（対数）")
axes[1].set_title("電場の最大値の時間変化")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()
```

$S=1$ と $S=0.5$ では、山は形を保ったまま $10\ \mathrm{ns}$ で約 $3\ \mathrm m$ 進み、厳密な答え $f(x-ct)$ に重なります。$S=1$ では差が丸め誤差ほど（$S=1$ のときだけ、この差分の式は格子点の上で厳密になることが知られています）、$S=0.5$ では差は山の高さの約 $1.3$ %です。ところが $S=1.02$ にすると、格子の刻みほどの細かいギザギザが育って、電場の値がどんどん大きくなり、意味のない答えになります。これは物理ではなく、計算のやり方が壊れたのです。1回の刻みで式が使うのは両隣（距離 $\Delta x$）までの値なのに、本当の波はその間に $c\Delta t>\Delta x$ だけ進んでしまい、計算が追いつけない、と考えると分かりやすいでしょう。安定に解くための条件

$$S=\frac{c\,\Delta t}{\Delta x}\le1$$

は、クーラン、フリードリクス、レヴィの3人の頭文字をとって **CFL 条件**と呼ばれます（教材3 第9回）。光は速いので、$\Delta x=1\ \mathrm{cm}$ なら $\Delta t\le\Delta x/c\approx33\ \mathrm{ps}$（$1\ \mathrm{ps}=10^{-12}\ \mathrm s$）と、とても細かく刻む必要があります。

次に、刻みを変えると答えがどう変わるかを見ます。$S=0.5$ のまま $\Delta x$ を半分ずつにしていき、厳密な答えとの差を比べます。あわせて、山のてっぺんの位置を時刻ごとに追い、まっすぐな線を当てはめて、進む速さを求めます。

```python
dxs = [0.04, 0.02, 0.01, 0.005]
errs = []
for dx in dxs:
    X, times, hist = solve_wave_1d(0.5, dx)
    errs.append(np.max(np.abs(hist[-1] - pulse(X - c * times[-1]))))
    print(f"dx = {dx * 100:4.1f} cm（dt = {0.5 * dx / c * 1e12:5.1f} ps）：差の最大 = {errs[-1]:.2e} V/m")

# 山のてっぺんの位置から速さを求める（dx = 0.005 m の計算）
peak_x = X[np.argmax(hist, axis=1)]
speed_fit = np.polyfit(times, peak_x, 1)[0]
print(f"てっぺんの位置から求めた速さ = {speed_fit:.4e} m/s（c = {c:.4e} m/s）")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].loglog(np.array(dxs) * 100, errs, "o-", label="S = 0.5 の差の最大")
axes[0].loglog(np.array(dxs) * 100, errs[0] * (np.array(dxs) / dxs[0]) ** 2, "k--", label="dx² に比例する線")
axes[0].set_xlabel("場所の刻み dx [cm]")
axes[0].set_ylabel("厳密な答えとの差の最大 [V/m]")
axes[0].legend(fontsize=8)
axes[0].set_title("刻みを半分にすると、差は約 1/4")
pc = axes[1].pcolormesh(X, times * 1e9, hist, shading="auto", cmap="Blues")
axes[1].plot(c * times + x0, times * 1e9, "r--", lw=1, label="x = x0 + ct")
fig.colorbar(pc, ax=axes[1], label="E_y [V/m]")
axes[1].set_xlabel("位置 x [m]")
axes[1].set_ylabel("時刻 t [ns]")
axes[1].set_title("時空の図：山はまっすぐ速さ c で進む")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()
```

$\Delta x$ を半分にするたびに、差はおよそ $1/4$ になります（差分の近似のずれが $\Delta x^2$ に比例するため）。刻みを細かくすれば、答えは厳密な答えに近づいていく、ということです。てっぺんの位置から求めた速さは、表示した5桁まで $c$ と一致しました。右の時空の図では、山の通り道が傾き一定のまっすぐな線（赤の破線 $x=x_0+ct$）に重なっています。

### やってみよう

`solve_wave_1d` を `S=0.9`、`0.99`、`1.0`、`1.01`、`1.05` で動かし、`np.max(np.abs(hist[-1]))` を見てみましょう。どこから壊れ始めますか。また、`dx=0.01` を `0.005` に変えると、同じ $S$ で時間の刻み $\Delta t$ は何倍になり、進める回数は何倍になるでしょうか（計算の手間は、場所の点の数と合わせて何倍になるでしょうか）。

## 電磁波が生まれるには：加速する電荷とアンテナ

この回で導いたのは、真空の中を電磁波がどう**伝わる**かでした。では、電磁波はどこで**生まれる**のでしょうか。式の上では、真空の方程式には電荷も電流も入っていないので、そこからは答えが出ません。波を生むのは、$\rho$ と $\vec J$ の入った、もとの4つの式です。

結果だけ述べると、次のことが知られています。

- 止まっている電荷のまわりには、クーロンの法則の電場があるだけで、電磁波は出ない
- 一定の速さでまっすぐ動く電荷も、電磁波を出さない（電荷と一緒に動く人から見れば、止まっている電荷と同じだから）
- 速さや向きが変わる（**加速する**）電荷は、電磁波を出す

たとえば、ある電荷が急に動き出すと、「電荷が動いた」という知らせは、まわりの空間に一度に伝わるのではなく、速さ $c$ で広がっていきます。その知らせの前線にできる場のねじれが、外へ走っていく電磁波です。

ラジオや Wi-Fi の**アンテナ**では、金属の棒の中の電子を、周波数 $f$ で行ったり来たりさせます（向きが変わり続けるので、加速しています）。すると、同じ周波数 $f$ の電磁波が出ます。よく使われる形の一つは、長さが波長の半分ほどの棒（半波長ダイポールアンテナ）です。FM ラジオの $80\ \mathrm{MHz}$ なら、波長 $3.75\ \mathrm m$ の半分で約 $1.9\ \mathrm m$、Wi-Fi の $2.4\ \mathrm{GHz}$ なら約 $6\ \mathrm{cm}$ です。スマホのアンテナが本体の中に収まるのは、使う周波数が高く、波長が短いからです（実際のアンテナの形はもっと工夫されていて、長さはこの目安どおりとは限りません）。受け取る側のアンテナでは、届いた電磁波の電場が、棒の中の電子を同じ周波数で揺らし、その小さな電流を回路で取り出します。

加速する電荷がどれだけの電磁波を、どの向きに出すか（放射の式）は、この教材では扱いません。

## 実例：電子レンジの中の定常波から光の速さを見積もる

電子レンジの中では、壁から出たマイクロ波が金属の壁で反射し、行きの波と帰りの波が重なります。$+x$ に進む波と $-x$ に進む波を足すと

$$E_0\cos(kx-\omega t)+E_0\cos(kx+\omega t)=2E_0\cos(kx)\cos(\omega t)$$

となり（三角関数の和を積にする公式）、山が進まずに、その場で強くなったり弱くなったりする**定常波**になります。$\cos(kx)=0$ の所では、電場がいつも $0$ です。食べ物が温まる速さは、その場所の電場の2乗の時間の平均におよそ比例するので、温まりやすい所と温まりにくい所が、半波長 $\lambda/2$ ごとに並びます。電子レンジに回転台があるのは、このむらをならすためです。

逆に、回転台を止めて（回転台を外す、回らない機種なら皿の位置を変えない）、板チョコやスライスチーズのような溶けやすいものを短い時間だけ温め、溶けた所の間隔 $d$ を測ると、$d\approx\lambda/2$ から $c=f\lambda\approx2df$ で光の速さが見積もれます。周波数 $f=2.45\ \mathrm{GHz}$ は、たいていの電子レンジの銘板に書いてあります。

```python
f_oven = 2.45e9                          # 電子レンジの周波数 [Hz]
lam_oven = c / f_oven
print(f"波長 λ = {lam_oven * 100:.2f} cm、半波長 λ/2 = {lam_oven / 2 * 100:.2f} cm")

# 1次元の定常波：時間の平均の E² ∝ cos²(kx)
X_oven = np.linspace(0, 0.30, 600)
k_oven = 2 * np.pi / lam_oven
heat = np.cos(k_oven * X_oven) ** 2       # 2 E0 cos(kx) の2乗の時間平均を、最大 1 にそろえた値
plt.figure(figsize=(8, 3))
plt.plot(X_oven * 100, heat)
plt.xlabel("位置 x [cm]")
plt.ylabel("温まりやすさ（最大を 1）")
plt.title(f"定常波：温まりやすい所が λ/2 = {lam_oven / 2 * 100:.1f} cm ごとに並ぶ")
plt.show()

# 測った間隔から光の速さを見積もる（測った値の例）
for d_cm in [5.5, 6.0, 6.5]:
    print(f"溶けた所の間隔 {d_cm} cm → c ≈ 2 d f = {2 * d_cm / 100 * f_oven:.2e} m/s")
```

温まりやすい所の間隔は約 $6.1\ \mathrm{cm}$ です。間隔を $6.0\ \mathrm{cm}$ と測れば $c\approx2.9\times10^8\ \mathrm{m/s}$ になり、$5$ mm 測り違えると、答えは約 8 % ずれます。実際の電子レンジの中は、箱の中で3つの向きに反射する立体的な定常波なので、溶けた所が1本の線の上に等間隔に並ぶとは限らず、この見積もりは1割くらいの精度の目安です。それでも、台所の道具で光の速さの桁が出るのは面白いところです。試すときは、何も入れずに電子レンジを動かさないこと、温めすぎないこと、溶けたものが熱いことに気をつけてください。

## 例題

### 例題1

次の電磁波の波長を、$\lambda=c/f$ で求めてください。（1）日本の AM ラジオの $594\ \mathrm{kHz}$、（2）FM ラジオの $82.5\ \mathrm{MHz}$、（3）Wi-Fi の $5.2\ \mathrm{GHz}$。また、（4）波長 $650\ \mathrm{nm}$ の赤い光の周波数を求めてください。それぞれ、スペクトルの図のどの呼び名の所に入るかも答えましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。c = fλ で、周波数が kHz、MHz、GHz で与えられたとき、Hz に直すには何を掛けますか」

### 例題2

$-x$ の向きに進む電磁波として、$\vec E=E_0\cos(kx+\omega t)\,\hat y$（$\omega=ck$）を考えます。（1）これと組になる磁場 $\vec B$ は、$\dfrac{E_0}{c}\cos(kx+\omega t)\,\hat z$ と $-\dfrac{E_0}{c}\cos(kx+\omega t)\,\hat z$ のどちらでしょうか。`check_vacuum` で確かめてください。（2）正しいほうで、$\vec E\times\vec B$ の向きが $-x$ になっていることを確かめましょう（ベクトルの外積は `np.cross` で計算できます）。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。平面波で、電場が +y 向きの瞬間に、進む向きが −x になるためには、磁場は +z と −z のどちら向きであればよいですか。外積 ŷ×ẑ から考えたいです」

### 例題3

「数値で解く」の `solve_wave_1d` で、山の幅を細くします。幅 $\sigma=3\ \mathrm{cm}$ の山 `narrow(xx)`（`pulse` の `sigma` を `0.03` にしたもの）を作り、`solve_wave_1d(S, dx, shape=narrow)` として、$\Delta x=1\ \mathrm{cm}$ で $S=1.0$ と $S=0.5$ の $10\ \mathrm{ns}$ 後の形を描き、厳密な答え `narrow(X - c * T)` と比べてください。$S=0.5$ では何が起きるでしょうか。$\Delta x$ を $0.5\ \mathrm{cm}$、$0.25\ \mathrm{cm}$ にすると、それはどう変わるでしょうか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。差分で波動方程式を解くと、細い山の後ろにさざ波が出て、山が遅れるのはなぜですか。山の幅と格子の刻みの比に注目したいです」

### 例題4

（1）家の電子レンジで、チョコレートの溶けた所の間隔を測ったら $6.3\ \mathrm{cm}$ でした。周波数を $2.45\ \mathrm{GHz}$ として、光の速さを見積もり、scipy.constants の $c$ と何 % 違うかを求めてください。（2）間隔の測り方のずれが $\pm3\ \mathrm{mm}$ あるとき、見積もった $c$ はどの範囲に入るでしょうか。（3）同じやり方で、もし電子レンジの周波数が $915\ \mathrm{MHz}$（国によっては、工業用の大きなマイクロ波加熱の装置に使われる周波数）だったら、溶けた所の間隔はおよそ何 cm になるでしょうか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。定常波で、電場の強い所どうしの間隔は、波長の何倍ですか」

## この回のポイント

- 真空（$\rho=0$、$\vec J=\vec0$、物質の中ではない）のマクスウェル方程式で、ファラデーの法則の回転をとり、アンペール・マクスウェルの法則と回転の回転の公式 $\nabla\times(\nabla\times\vec E)=\nabla(\nabla\cdot\vec E)-\nabla^2\vec E$、$\nabla\cdot\vec E=0$ を使うと、波動方程式 $\nabla^2\vec E=\mu_0\varepsilon_0\,\partial^2\vec E/\partial t^2$（$\vec B$ も同じ）が出る。速さ $1/\sqrt{\mu_0\varepsilon_0}$ は光の速さ $c$ に等しい（変位電流の項が欠かせない）
- 平面波は $\omega=ck$ のときだけ4つの式を満たし、横波で、$\vec E$ と $\vec B$ は直交して同じ位相、$|\vec B|=|\vec E|/c$、進む向きは $\vec E\times\vec B$。電波から γ 線まで、違いは波長だけで、$c=f\lambda$ で結ばれる
- 差分で解くと、山は形を保って速さ $c$ で進み、刻みを半分にすると差は約 $1/4$。クーラン数 $S=c\Delta t/\Delta x\le1$ でないと計算が壊れる。電磁波を生むのは加速する電荷（アンテナの中の行き来する電子など）

## 解答

### 例題1の解答

```python
for name, freq in [("(1) AM 594 kHz", 594e3), ("(2) FM 82.5 MHz", 82.5e6), ("(3) Wi-Fi 5.2 GHz", 5.2e9)]:
    print(f"{name}：波長 = {c / freq:.3g} m")
print(f"(4) 赤い光 650 nm：周波数 = {c / 650e-9:.3e} Hz")
```

（1）約 $505\ \mathrm m$、（2）約 $3.63\ \mathrm m$ で、どちらも電波（波長 $1\ \mathrm m$ より長い）。（3）約 $5.77\ \mathrm{cm}$ で、マイクロ波（電波の短い側）。（4）約 $4.61\times10^{14}\ \mathrm{Hz}$ で、可視光です。周波数が1000倍になると、波長は1000分の1になります。

### 例題2の解答

```python
E_back = [0, E0 * sp.cos(k * x + cs * k * t), 0]
for sign in [+1, -1]:
    B_back = [0, 0, sign * E0 / cs * sp.cos(k * x + cs * k * t)]
    print(f"B の符号 {sign:+d}：", check_vacuum(E_back, B_back))

# 正しいほう（符号 −）で、x = 0、t = 0 の E × B を数で計算する（E0 = 1 V/m）
E_vec = np.array([0.0, 1.0, 0.0])           # [V/m]
B_vec = np.array([0.0, 0.0, -1.0 / c])      # [T]
print("E × B の向き：", np.cross(E_vec, B_vec) / np.linalg.norm(np.cross(E_vec, B_vec)))
```

磁場の符号を $+$ にすると、ファラデーの法則とアンペール・マクスウェルの法則に、$0$ でない項が残ります。$-$ にすると4つとも $0$ です。正しい組は $\vec B=-\dfrac{E_0}{c}\cos(kx+\omega t)\,\hat z$ で、$\vec E\times\vec B$ は $\hat y\times(-\hat z)=-\hat x$、たしかに $-x$ の向きです。電場が $+y$ 向きの瞬間に磁場が $-z$ 向き、という組み合わせが、$-x$ へ進む波の印になっています。進む向きを逆にするには、電場か磁場のどちらか一方の向きを逆にする必要がある、ということです。

### 例題3の解答

```python
def narrow(xx):
    """幅 3 cm の細い山 [V/m]"""
    return E0_pulse * np.exp(-(xx - x0) ** 2 / (2 * 0.03 ** 2))


fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
for ax, dx in zip(axes, [0.01, 0.005, 0.0025]):
    for S in [1.0, 0.5]:
        X, times, hist = solve_wave_1d(S, dx, shape=narrow)
        T = times[-1]
        ax.plot(X, hist[-1], label=f"S = {S}")
        print(f"dx = {dx * 100} cm、S = {S}：差の最大 = {np.max(np.abs(hist[-1] - narrow(X - c * T))):.3f} V/m、"
              f"いちばん低い所 = {hist[-1].min():+.3f} V/m")
    ax.plot(X, narrow(X - c * T), "k--", lw=1, label="厳密な答え")
    ax.set_xlim(3.6, 4.2)
    ax.set_xlabel("位置 x [m]")
    ax.set_title(f"dx = {dx * 100} cm、t = 10 ns")
    ax.legend(fontsize=8)
axes[0].set_ylabel("電場 E_y [V/m]")
plt.tight_layout()
plt.show()
```

$S=1$ では、細い山でも形が崩れずに進みます（$S=1$ では格子点の上で厳密なため）。$S=0.5$、$\Delta x=1\ \mathrm{cm}$ では、山が低くなって少し遅れ、山の後ろ（左）に、負の値まで振れるさざ波が出ます（差の最大は山の高さの約3割）。山の幅 $3\ \mathrm{cm}$ に、格子の点が3つほどしか入らないからです。差分の式では、格子の刻みに近い短い波長の成分ほど、本当の速さ $c$ より遅く進んでしまいます（**数値分散**と呼ばれます。くわしい計算はここでは扱いません）。細い山にはそういう短い波長の成分が多く含まれるので、それが取り残されてさざ波になります。$\Delta x$ を半分にするごとに差は小さくなり、$0.25\ \mathrm{cm}$ では約3 %です。本当の真空の中では、どんな波長の電磁波も同じ速さ $c$ で進むので、細い山も形を保って進みます。さざ波は計算のやり方が作ったもので、山の幅に対して十分細かい刻みを選ぶ必要がある、ということです。

### 例題4の解答

```python
f_oven = 2.45e9
d = 0.063
c_est = 2 * d * f_oven
print(f"(1) c ≈ 2 d f = {c_est:.3e} m/s、scipy の c との違い = {(c_est - c) / c * 100:+.1f} %")
print(f"(2) d = 6.0〜6.6 cm → c ≈ {2 * 0.060 * f_oven:.2e}〜{2 * 0.066 * f_oven:.2e} m/s")
print(f"(3) 915 MHz の半波長 = {c / 915e6 / 2 * 100:.1f} cm")
```

（1）$c\approx2\times0.063\times2.45\times10^9\approx3.09\times10^8\ \mathrm{m/s}$ で、scipy.constants の $c$ より約 $3$ % 大きい値です。（2）$6.0\sim6.6\ \mathrm{cm}$ に対応して、約 $2.94\times10^8\sim3.23\times10^8\ \mathrm{m/s}$ です。$\pm3\ \mathrm{mm}$ は $6.3\ \mathrm{cm}$ の約 $5$ % なので、答えも $\pm5$ % ほどの幅を持ちます。それでも、光の速さが約 $3\times10^8\ \mathrm{m/s}$ であることは、はっきり分かります。（3）波長は約 $32.8\ \mathrm{cm}$、溶けた所の間隔（半波長）は約 $16\ \mathrm{cm}$ です。周波数が低いほど、間隔は広くなります。

次の回：第23回「電磁波を動かして見る」
