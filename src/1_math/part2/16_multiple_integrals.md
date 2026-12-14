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

# 教材1「物理のための数学」第2部 第16回　面や立体で足し合わせる（重積分）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/1_math/part2/16_multiple_integrals.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

**この回でできるようになること**

- 面や立体を細かい小片に区切って足し合わせる考え方から、2重積分・3重積分の意味（質量・体積・平均）を説明できる
- 逐次積分（1つずつ順に積分する）で、長方形の範囲、三角形や円の内側のような範囲、立体の範囲の積分を計算し、SymPy と SciPy（`dblquad`・`tplquad`）で確かめられる
- 乱数で点を打つモンテカルロ法で面積や円周率を求め、誤差が点の数 $N$ の $1/\sqrt{N}$ で減ることを確かめられる

**先に済ませておく回**：第4回「積分の復習：少しずつ足し合わせる」、第14回「変数が2つ以上の関数と偏微分」

```python
!pip install matplotlib-fontja
```

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib_fontja
import sympy as sp
from scipy import integrate
```

## 板の質量を、細かい長方形で足す

第4回「積分の復習：少しずつ足し合わせる」では、場所によって線密度 $\lambda(x)\ \mathrm{kg/m}$ が違う棒の質量を、$M=\int\lambda(x)\,dx$ と足し合わせて求めました。棒は 1 方向に広がっています。では、**板**のように 2 方向に広がっていて、場所によって厚さや材質が違うときは、どうすればよいでしょうか。

板の質量を、「単位の面積あたりの質量」で表します。これを**面密度**といい、$\sigma(x,y)$ と書きます。単位は $\mathrm{kg/m^2}$ です。面密度が一定なら、質量は「面密度 × 面積」です。場所によって違うなら、棒のときと同じように、板を細かい長方形に区切ります。区切った 1 つの長方形は、幅 $\Delta x$、高さ $\Delta y$ で、面積は $\Delta A=\Delta x\,\Delta y$ です。小さければ、その中では面密度がほぼ一定とみなせるので、その長方形の質量は、およそ $\sigma(x,y)\,\Delta x\,\Delta y$ です。全部の長方形について足し合わせれば、板の質量になります。

$$
M \approx \sum_{\text{全部の長方形}} \sigma(x_i,y_j)\,\Delta x\,\Delta y \quad [\mathrm{kg/m^2 \times m \times m = kg}]
$$

次の板で、実際に足してみましょう。$0\le x\le 2\ \mathrm m$、$0\le y\le 1\ \mathrm m$ の長方形の板で、面密度は

$$
\sigma(x,y)=1+x^2y\quad[\mathrm{kg/m^2}]
$$

とします。（1 は $\mathrm{kg/m^2}$ の単位を持つ定数、$x^2y$ の前の係数 1 は $\mathrm{kg/m^5}$ だと考えてください。右に行くほど、上に行くほど重くなる板です。）区切りの数を増やしながら、各長方形の真ん中の面密度を使って足します。第4回の「中点」の方法を 2 方向に広げたものです。

```python
def sigma(x, y):
    """面密度 [kg/m^2]"""
    return 1.0 + x**2 * y

# 区切りの数を変えて、長方形の質量を足す
for n in [1, 2, 4, 8, 16, 32]:
    x_edges = np.linspace(0, 2, n + 1)             # x 方向の区切り [m]
    y_edges = np.linspace(0, 1, n + 1)             # y 方向の区切り [m]
    x_mid = (x_edges[:-1] + x_edges[1:]) / 2       # 各長方形の中心 [m]
    y_mid = (y_edges[:-1] + y_edges[1:]) / 2
    X, Y = np.meshgrid(x_mid, y_mid)               # 中心の座標を n × n の表にする
    dA = (2 / n) * (1 / n)                         # 1 つの長方形の面積 [m^2]
    mass = np.sum(sigma(X, Y)) * dA                # 質量 [kg]
    print(f"{n:3d} × {n:<3d}（{n * n:5d} 個）：{mass:.5f} kg")
```

区切りを細かくするほど、ある値に近づいていきます。その値は $10/3=3.3333\ldots\ \mathrm{kg}$ です（あとで確かめます）。区切りを 2 倍に細かく（長方形の数は 4 倍に）するたびに、$10/3$ との差は約 $1/4$ になっていきます。

```python
# 8 × 8 に区切ったようすを描く
n = 8
x_edges = np.linspace(0, 2, n + 1)
y_edges = np.linspace(0, 1, n + 1)
x_mid = (x_edges[:-1] + x_edges[1:]) / 2
y_mid = (y_edges[:-1] + y_edges[1:]) / 2
X, Y = np.meshgrid(x_mid, y_mid)

fig, ax = plt.subplots(figsize=(6, 3.5))
mesh = ax.pcolormesh(x_edges, y_edges, sigma(X, Y), edgecolor="white", linewidth=0.5)
fig.colorbar(mesh, label="面密度 σ [kg/m²]")
ax.set_xlabel("x [m]")
ax.set_ylabel("y [m]")
ax.set_title("板を 8 × 8 の長方形に区切る（色は各長方形の面密度）")
ax.set_aspect("equal")
plt.show()
```

右上ほど色が明るい（面密度が大きい）ことが分かります。

### やってみよう

`sigma` の式を `1.0 + x * y` に変えて、区切りを細かくするとどんな値に近づくか見てみましょう。（正しい値は、あとで出す 2 つの積分の方法で確かめられます。）

## 2重積分の記号と、その意味

区切りを限りなく細かくした極限を、**2重積分**といい、次のように書きます。

$$
M=\iint_D \sigma(x,y)\,dx\,dy
$$

$D$ は、足し合わせる範囲（板の形）です。$dx\,dy$ は、限りなく小さい長方形の面積 $dA$ を表します。第4回の $\int f\,dx$ と同じ形で、積分記号が 2 つに増え、微小な幅も $dx$、$dy$ の 2 つになっただけです。面積の小さな小片を $dA$ と書いて $\iint_D\sigma\,dA$ と書くこともあります。

2重積分は、足す量が何であっても同じ形で、次のような意味を持ちます。

- **体積**：$f(x,y)$ を、場所 $(x,y)$ での**高さ**とすると、$\iint_D f\,dx\,dy$ は、範囲 $D$ の上にある、曲面 $z=f(x,y)$ の下の立体の体積です（細い角柱（底面 $dx\,dy$、高さ $f$）を足し合わせたもの）。単位は「高さの単位 × $\mathrm{m^2}$」です。
- **質量**：$f$ を面密度 $\sigma$ にすれば、板の質量です。上で足したものがそれです。
- **面積**：$f=1$ にすると、$\iint_D dx\,dy$ は、$D$ の面積そのものです。
- **平均**：$D$ の上での $f$ の平均は、$\bar f=\dfrac{1}{A}\iint_D f\,dx\,dy$ です（$A=\iint_D dx\,dy$ は $D$ の面積）。第4回の「平均 = 全体の量 ÷ 長さ」を、「全体の量 ÷ 面積」に広げたものです。

どれも、「小片の量 × 小片の大きさ」を足し合わせる、という同じ考え方です。

## 逐次積分：1つずつ順に積分する

実際に計算するときは、2重積分を、**1 変数の積分を 2 回**に分けて計算します。まず $x$ を止めて（定数と見て）$y$ で積分し、その結果を $x$ で積分する、という具合です。上の板なら、

$$
M=\int_0^2\left(\int_0^1 (1+x^2y)\,dy\right)dx
$$

です。内側の積分は、第14回「変数が2つ以上の関数と偏微分」で偏微分のときに $y$ を止めて $x$ で微分したのと同じように、$x$ を定数だと思って $y$ だけで積分します。

$$
\int_0^1 (1+x^2y)\,dy=\left[y+\frac{x^2y^2}{2}\right]_0^1=1+\frac{x^2}{2}\quad[\mathrm{kg/m}]
$$

（これは、「幅 $dx$ の細い帯の質量を $dx$ で割ったもの」で、細い帯の線密度にあたります。単位は $\mathrm{kg/m^2\times m=kg/m}$ です。）この帯を $x$ 方向に足し合わせると

$$
M=\int_0^2\left(1+\frac{x^2}{2}\right)dx=\left[x+\frac{x^3}{6}\right]_0^2=2+\frac{8}{6}=\frac{10}{3}\ \mathrm{kg}
$$

です。区分求積の値が近づいていった $3.3333\ldots\ \mathrm{kg}$ と合います。

SymPy の `sp.integrate` は、変数の範囲を内側から順に並べて渡せば、そのまま逐次積分をしてくれます。順番を逆にして、先に $x$、あとで $y$ で積分しても、同じ値になるかも確かめます。

```python
x, y, z = sp.symbols("x y z")
density = 1 + x**2 * y

# 先に y で積分（内側）、次に x で積分
m_yx = sp.integrate(density, (y, 0, 1), (x, 0, 2))
# 先に x で積分（内側）、次に y で積分
m_xy = sp.integrate(density, (x, 0, 2), (y, 0, 1))
print("y → x の順：", m_yx, "kg")
print("x → y の順：", m_xy, "kg")
print("小数にすると", float(m_yx), "kg")
```

どちらの順でも $10/3$ になります。これは偶然ではありません。**なめらかな関数を、長方形の範囲で積分するなら、積分の順番を変えても答えは同じ**です（この回では、証明はしないで、結果だけ使います）。順番を変えてよいことは、計算を楽にするために使えます。積分しやすい順番を選んでよいからです。

数値で確かめるには、SciPy の `integrate.dblquad` が使えます。**引数の並びに注意**が要ります。

```python
# dblquad(f, x の下端, x の上端, y の下端, y の上端)
# f は f(y, x) の順に引数を取る（y が先、x があと）
value, error = integrate.dblquad(lambda yy, xx: sigma(xx, yy), 0, 2, 0, 1)
print(f"dblquad：{value:.6f} kg（誤差の見積もり {error:.1e}）")
```

`dblquad` は、関数の引数を **`f(y, x)` の順**（内側の積分の変数を先）に取り、外側の変数（ここでは $x$）の範囲を先に、内側の変数（ここでは $y$）の範囲をあとに渡します。順番を間違えても、エラーにならずに、違う値が出ることがあるので、簡単な例で一度確かめておくと安心です。

### やってみよう

`density = 1 + x**2 * y` を `1 + x * y` に変えて、SymPy で積分してみましょう。区分求積で近づいていった値が出ます（$3\ \mathrm{kg}$ のはずです）。

## 長方形でない範囲：積分の範囲が変わる

板が長方形とは限りません。次に、三角形の板を考えます。頂点が $(0,0)$、$(2,0)$、$(0,1)$ の三角形で、面密度は同じ $\sigma=1+x^2y$ です。

この三角形では、斜めの辺が $y=1-\dfrac{x}{2}$ です。$x$ を決めると、$y$ は $0$ から $1-x/2$ までの範囲になります。つまり、**内側の積分の範囲が、外側の変数 $x$ で変わります**。

$$
M=\int_0^2\left(\int_0^{1-x/2}(1+x^2y)\,dy\right)dx
$$

内側は $x$ を定数と見て $y$ で積分するので、積分の結果は $x$ の関数になり、それを外側で $x$ について $0$ から $2$ まで積分します。

SymPy では、内側の範囲に `x` を含む式を書けばよく、SciPy の `dblquad` では、内側の範囲を**関数**で渡します。

```python
# 三角形：0 ≤ x ≤ 2、0 ≤ y ≤ 1 - x/2
m_tri = sp.integrate(density, (y, 0, 1 - x / 2), (x, 0, 2))
print("SymPy（y → x の順）：", m_tri, "kg =", float(m_tri), "kg")

# 順番を変える：同じ三角形を、先に x で積分する
# y を決めると x は 0 から 2(1 - y) まで、y は 0 から 1 まで
m_tri2 = sp.integrate(density, (x, 0, 2 * (1 - y)), (y, 0, 1))
print("SymPy（x → y の順）：", m_tri2, "kg")

# dblquad では、内側の範囲（y の下端と上端）を、x の関数で渡す
value, error = integrate.dblquad(lambda yy, xx: sigma(xx, yy),
                                 0, 2,                          # x の範囲
                                 lambda xx: 0.0,                # y の下端
                                 lambda xx: 1 - xx / 2)         # y の上端
print(f"dblquad：{value:.6f} kg")
```

どの方法でも $17/15=1.1333\ldots\ \mathrm{kg}$ になります。同じ三角形でも、順番を変えると、**積分の範囲の書き方が変わります**。先に $y$ で積分するなら $0\le x\le2$、$0\le y\le1-x/2$。先に $x$ で積分するなら $0\le y\le1$、$0\le x\le2(1-y)$。範囲の書き方を間違えやすいところです。まず図に範囲を描いて、「外側の変数の範囲は？」「それを決めたとき、内側の変数はどこからどこまで？」と順に考えます。

範囲が円の内側のとき、つまり半径 $R$ の円 $x^2+y^2\le R^2$ では、$x$ を決めると $y$ は $-\sqrt{R^2-x^2}$ から $\sqrt{R^2-x^2}$ までです。面積（$f=1$）を出してみましょう。

```python
R = sp.symbols("R", positive=True)    # 円の半径 [m]（正の数）
area = sp.integrate(1, (y, -sp.sqrt(R**2 - x**2), sp.sqrt(R**2 - x**2)), (x, -R, R))
print("円の面積 =", area)
```

円の面積 $\pi R^2$ が出ました。ただし、これは $\sqrt{R^2-x^2}$ の積分が出てくるので、手で計算するとやや面倒です。円や球の内側の積分は、第17回「円や球に合った座標（極座標・円筒座標・球座標）」で、円に合った座標を使うと、ずっと楽になります。

## 3重積分：立体で足し合わせる

さらに 1 方向増やして、立体を細かい**直方体**（辺 $\Delta x,\Delta y,\Delta z$）に区切って足し合わせると、**3重積分**になります。密度が $\rho(x,y,z)$（単位 $\mathrm{kg/m^3}$）の物体の質量は

$$
M=\iiint_V \rho(x,y,z)\,dx\,dy\,dz\quad[\mathrm{kg/m^3\times m^3=kg}]
$$

です。$\rho=1$ とすれば、$V$ の体積になります。

計算のしかたは、2重積分と同じです。1 つずつ順に積分します。例として、3 つの座標軸と、平面 $x+y+z=1$ に囲まれた、角の尖った立体（四面体）の体積を求めます。$x$ を決めると $y$ は $0$ から $1-x$、$x,y$ を決めると $z$ は $0$ から $1-x-y$ までです。内側ほど、外側の変数に依存する範囲になります。

```python
# 四面体：0 ≤ x ≤ 1、0 ≤ y ≤ 1 - x、0 ≤ z ≤ 1 - x - y（体積 [m^3]、辺の長さは 1 m）
vol = sp.integrate(1, (z, 0, 1 - x - y), (y, 0, 1 - x), (x, 0, 1))
print("四面体の体積 =", vol, "m^3")

# 球の体積：x を決めると、断面は半径 sqrt(R^2 - x^2) の円（面積は円の面積の式 π r^2）
cross_section = sp.pi * (R**2 - x**2)
print("球の体積 =", sp.integrate(cross_section, (x, -R, R)), "m^3（R を m で測ったとき）")
```

四面体は $1/6\ \mathrm{m^3}$（底面積 $1/2$、高さ $1$ の三角錐の体積 $\frac13\times\frac12\times1$ と合います）、球は $\dfrac{4}{3}\pi R^3$ です。球は、$x$ のところで輪切りにした断面が半径 $\sqrt{R^2-x^2}$ の円で、その面積は $\pi(R^2-x^2)$ です。この断面積に厚さ $dx$ を掛けた薄い円板の体積を、$x$ 方向に $-R$ から $R$ まで足し合わせました。3 重積分 $\iiint dx\,dy\,dz$ のうち、内側の $y$・$z$ の 2 重積分（断面の円の面積）を、すぐ上で 2 重積分で確かめた円の面積の式 $\pi r^2$ で済ませ、外側の $x$ の積分だけを SymPy にさせた形です。

数値では、`integrate.tplquad` が 3 重積分をします。内側の範囲は、外側の変数の関数で渡します（$y$ の範囲は $x$ の関数、$z$ の範囲は $x,y$ の関数）。

```python
# tplquad(f, x の下端, x の上端, y の下端, y の上端(x の関数), z の下端, z の上端(x, y の関数))
# f は f(z, y, x) の順に引数を取る
value, error = integrate.tplquad(lambda zz, yy, xx: 1.0,
                                 0, 1,                             # x の範囲
                                 lambda xx: 0.0,                   # y の下端
                                 lambda xx: 1 - xx,                # y の上端
                                 lambda xx, yy: 0.0,               # z の下端
                                 lambda xx, yy: 1 - xx - yy)       # z の上端
print(f"tplquad：四面体の体積 = {value:.6f} m^3（1/6 = {1 / 6:.6f}）")

# 直方体 0 ≤ x ≤ 2、0 ≤ y ≤ 1、0 ≤ z ≤ 3 で、密度 ρ = 1 + x y z [kg/m^3] の質量
value, error = integrate.tplquad(lambda zz, yy, xx: 1.0 + xx * yy * zz,
                                 0, 2, 0, 1, 0, 3)
print(f"tplquad：直方体の質量 = {value:.4f} kg")
```

直方体の質量は、$\rho=1$ の分が体積 $2\times1\times3=6\ \mathrm{kg}$、$xyz$ の分が $\int_0^2x\,dx\int_0^1y\,dy\int_0^3z\,dz=2\times\frac12\times\frac92=4.5\ \mathrm{kg}$ で、合わせて $10.5\ \mathrm{kg}$ です。

## 乱数で積分する：モンテカルロ法

重積分は、範囲が複雑だったり、関数が複雑だったりすると、手では計算できないことがあります。そのときのために、もう 1 つの数値の方法を知っておきましょう。

**モンテカルロ法**は、範囲を含む四角形の中に、**乱数で点を打つ**方法です。たとえば、1 辺 1 の正方形 $0\le x,y\le1$ の中に、$N$ 個の点を一様に打ちます。そのうち、四分円 $x^2+y^2\le1$ の内側に入った点の割合は、「四分円の面積 ÷ 正方形の面積」に近いはずです。四分円の面積は $\pi/4$、正方形の面積は 1 なので、

$$
\pi\approx 4\times\frac{\text{内側に入った点の数}}{N}
$$

です。点の数 $N$ を増やすと、どうなるかを見てみましょう。

```python
rng = np.random.default_rng(0)   # 乱数の種を固定する（結果が毎回同じになる）

for N in [100, 10_000, 1_000_000]:
    pts = rng.random((N, 2))                          # N 個の点（x, y）を、0〜1 の一様な乱数で作る
    inside = np.sum(pts[:, 0]**2 + pts[:, 1]**2 <= 1) # 四分円の内側の点の数
    est = 4 * inside / N
    print(f"N = {N:>9,d}：π ≈ {est:.5f}（本当の値との差 {est - np.pi:+.5f}）")
```

```python
# N = 500 のとき、点の打たれ方を見る
pts = rng.random((500, 2))
is_in = pts[:, 0]**2 + pts[:, 1]**2 <= 1
theta = np.linspace(0, np.pi / 2, 100)

fig, ax = plt.subplots(figsize=(4.5, 4.5))
ax.scatter(pts[is_in, 0], pts[is_in, 1], s=8, label="内側")
ax.scatter(pts[~is_in, 0], pts[~is_in, 1], s=8, label="外側")
ax.plot(np.cos(theta), np.sin(theta), color="black")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_aspect("equal")
ax.legend(loc="upper right")
ax.set_title(f"N = 500：内側 {is_in.sum()} 個、π ≈ {4 * is_in.mean():.3f}")
plt.show()
```

$N$ が大きいほど、$\pi=3.14159\ldots$ に近づきますが、毎回ぴったり合うわけではなく、乱数の偶然の影響で、少しずれます。ずれ（誤差）は、$N$ とともにどう減るでしょうか。1 回ごとの結果は偶然に左右されるので、同じ $N$ で 200 回やり直し、そのずれ方の大きさ（標準偏差：値が平均のまわりにどれくらい散らばっているかの目安。第27回「確率と分布（平均とばらつき）」で扱う予定です）を見ます。

```python
Ns = np.array([10, 100, 1_000, 10_000, 100_000])
spread = []                                       # 各 N での、π の推定値のばらつき
for N in Ns:
    estimates = []
    for _ in range(200):                          # 200 回やり直す
        pts = rng.random((N, 2))
        estimates.append(4 * np.mean(pts[:, 0]**2 + pts[:, 1]**2 <= 1))
    spread.append(np.std(estimates))
    print(f"N = {N:>7,d}：200 回の推定値のばらつき = {spread[-1]:.4f}")

fig, ax = plt.subplots(figsize=(5.5, 4))
ax.loglog(Ns, spread, "o-", label="モンテカルロ法（200 回のばらつき）")
ax.loglog(Ns, 1.64 / np.sqrt(Ns), "--", label="1.64 / √N")
ax.set_xlabel("点の数 N")
ax.set_ylabel("π の推定値のばらつき")
ax.legend()
plt.show()
```

両対数のグラフで、ばらつきは傾き $-1/2$ の直線にそろいます。つまり、**誤差は $1/\sqrt{N}$ に比例して減ります**。点を 100 倍に増やしても、誤差は 10 分の 1 にしかなりません。精度を 1 桁上げるのに、点が 100 倍要ります。（点が 1 つ増えるごとの効き目が、だんだん小さくなる、ということです。）グラフの点線の係数 $1.64$ は、確率の計算から出る値です。1 つの点が内側に入る確率を $p=\pi/4\approx0.785$ とすると、$N$ 個のうち内側に入る割合のばらつき（標準偏差）は $\sqrt{p(1-p)/N}$ になることが知られていて、それを 4 倍したものが $\pi$ の推定値のばらつき $4\sqrt{p(1-p)}/\sqrt{N}\approx1.64/\sqrt{N}$ です。ここでは結果だけ使います。なぜ $\sqrt{N}$ で割られるのかは、第27回「確率と分布（平均とばらつき）」で扱う予定です。

では、この遅さは損でしょうか。2 重積分のように次元が低く、関数がなめらかなときは、格子で足す方法（この回のはじめの中点の方法）のほうが、同じ点の数でずっと精度が良いのがふつうです。はじめの板の計算では、点の数 $N=n\times n$ を 4 倍にすると誤差が約 $1/4$ になったので、誤差は $1/N$ で減っていました。モンテカルロ法の $1/\sqrt{N}$ より速い減り方です。モンテカルロ法が役に立つのは、次のような場合です。

- 範囲の形が複雑で、「その点が範囲の内側かどうか」しか分からない
- 積分の次元（変数の数 $d$）が多い。格子で足すと、1 方向を $n$ 個に区切るだけで $N=n^d$ 個の点が要ります。中点の方法の誤差は区切りの幅の 2 乗（$1/n^2$）で減るので、点の数で言うと $1/N^{2/d}$ で、次元が増えるほど減り方が遅くなります（$d=4$ で $1/\sqrt{N}$ と同じ、それより多いとモンテカルロ法より遅い）。モンテカルロ法の誤差は、どの次元でも $1/\sqrt{N}$ の割合で減ります。ただし、その前に付く係数（上の $1.64$ にあたる数）は、関数や範囲や次元によって変わるので、次元が多ければいつでも精度が良い、というわけではありません

統計力学で、たくさんの粒子についての平均を出すときに、変数が何十、何百と増えるので、この方法がよく使われます。

### やってみよう

モンテカルロ法の最初のセルの `[100, 10_000, 1_000_000]` を変えたり、`default_rng(0)` の 0 を別の数にしたりして、推定値がどう変わるかを見てみましょう。種を変えると、$N$ が小さいほど、結果が大きく変わります。

## 物理の例：板の重心、積もった雪の量、平均の気温

ここまでの道具を使って、3 つの例を見てみます。

### 板の重心

重心は、板を 1 点で支えたとき、つりあう点です。各部分の質量と位置の、重みつき平均として

$$
x_{\mathrm G}=\frac{1}{M}\iint_D x\,\sigma\,dx\,dy,\qquad y_{\mathrm G}=\frac{1}{M}\iint_D y\,\sigma\,dx\,dy
$$

と書けます（$M$ は質量。$\sigma\,dx\,dy$ が小片の質量で、それに位置 $x$ や $y$ を掛けて足し、全体の質量で割ります）。上の三角形の板で、面密度が一定なら、重心は 3 つの頂点の平均 $(2/3,\,1/3)\ \mathrm m$ になることが、図形の性質として知られています。ここでは、面密度が $\sigma=1+x^2y$ のときを計算してみましょう。右の方が重いので、重心は右にずれるはずです。

```python
M = sp.integrate(density, (y, 0, 1 - x / 2), (x, 0, 2))
x_g = sp.integrate(x * density, (y, 0, 1 - x / 2), (x, 0, 2)) / M
y_g = sp.integrate(y * density, (y, 0, 1 - x / 2), (x, 0, 2)) / M
print(f"質量 M = {M} kg")
print(f"重心 x_G = {x_g} m = {float(x_g):.4f} m")
print(f"重心 y_G = {y_g} m = {float(y_g):.4f} m")

# 面密度が一定（σ = 1）のとき
M0 = sp.integrate(1, (y, 0, 1 - x / 2), (x, 0, 2))
print("一定の密度のとき：", sp.integrate(x, (y, 0, 1 - x / 2), (x, 0, 2)) / M0,
      sp.integrate(y, (y, 0, 1 - x / 2), (x, 0, 2)) / M0)
```

面密度が一定のときは $(2/3,\,1/3)$ で、図形の性質と合います。$\sigma=1+x^2y$ では、$x_{\mathrm G}=12/17\approx0.706\ \mathrm m$ と右へずれます。$y_{\mathrm G}$ は計算してみると、ちょうど $1/3$ のままです。$x^2y$ は上ほど大きいのに変わらないのは、$x^2$ の大きい右側では三角形の高さが低いので、上に重くなる分と打ち消し合って、$x^2y$ の部分だけの重心の高さもちょうど $1/3$ になるからです。これは、たまたまこの面密度とこの三角形の組み合わせでそうなるだけで、一般にそうとは限りません（`1 + x**2 * y` を `1 + y` に変えると、$y_{\mathrm G}$ は $1/3$ より大きくなります）。重心の単位は長さ $\mathrm m$ で、板の大きさの中に収まっていて、次元も見当も合います。

### 地面に積もった雪の量

縦 $10\ \mathrm m$、横 $20\ \mathrm m$ の庭に、雪が積もりました。積もった深さ $h(x,y)$ は場所によって違い、端では浅く、真ん中では深いとします。

$$
h(x,y)=0.1+0.2\sin\frac{\pi x}{20}\sin\frac{\pi y}{10}\quad[\mathrm m]
$$

（0 ≤ x ≤ 20、0 ≤ y ≤ 10。端では $0.1\ \mathrm m$、真ん中で $0.3\ \mathrm m$ です。）雪の体積は、深さを面積で足し合わせた 2 重積分 $V=\iint h\,dx\,dy$ で、単位は $\mathrm{m\times m^2=m^3}$ です。新雪の密度を、約 $100\ \mathrm{kg/m^3}$ と仮定すれば、質量も出せます（雪の密度は、降り方や時間で大きく変わる値です。ここでは大まかな仮定です）。

```python
L, W = 20.0, 10.0     # 庭の大きさ（x 方向 20 m、y 方向 10 m）

def depth(yy, xx):
    """積もった雪の深さ [m]（dblquad の引数の順：y が先）"""
    return 0.1 + 0.2 * np.sin(np.pi * xx / L) * np.sin(np.pi * yy / W)

volume, _ = integrate.dblquad(depth, 0, L, 0, W)    # 体積 [m^3]
area = L * W
snow_density = 100.0                                 # 新雪の密度の仮定 [kg/m^3]
print(f"雪の体積 = {volume:.2f} m^3")
print(f"平均の深さ = 体積 / 面積 = {volume / area:.3f} m")
print(f"質量 = {volume * snow_density / 1000:.2f} t（密度 {snow_density:.0f} kg/m^3 と仮定）")
```

体積は約 $36.2\ \mathrm{m^3}$、平均の深さは約 $0.18\ \mathrm m$ です。最小の深さ $0.1\ \mathrm m$ と最大の $0.3\ \mathrm m$ の間に収まっています。質量は約 $3.6\ \mathrm{t}$ で、庭の雪かきがたいへんなわけです。

### 地域の平均の気温

$50\ \mathrm{km}\times40\ \mathrm{km}$ の地域で、気温が場所によって違うとします。ふだんは $15\ ^\circ\mathrm C$ で、地域の真ん中あたり $(25,20)\ \mathrm{km}$ に市街地があり、そこでは $3\ ^\circ\mathrm C$ 高くなるとします。気温の分布を、次の式で表してみます（説明のために作った仮の式で、実際の観測ではありません）。

$$
T(x,y)=15+3\exp\!\left[-\frac{(x-25)^2+(y-20)^2}{100}\right]\quad[^\circ\mathrm C]
$$

（$x,y$ は $\mathrm{km}$。指数の中の 100 は $\mathrm{km^2}$ の単位を持ち、市街地の広がりを決めます。）地域全体の平均の気温は、$\bar T=\dfrac1A\iint T\,dx\,dy$ です。

```python
def temperature(yy, xx):
    """気温 [℃]（x, y は km）"""
    return 15 + 3 * np.exp(-((xx - 25)**2 + (yy - 20)**2) / 100)

total, _ = integrate.dblquad(temperature, 0, 50, 0, 40)   # 気温 × 面積 [℃ km^2]
area_km2 = 50 * 40
print(f"平均の気温 = {total / area_km2:.3f} ℃")
```

平均は約 $15.47\ ^\circ\mathrm C$ で、ふだんの $15\ ^\circ\mathrm C$ より少し高い程度です。市街地が高いのは地域のごく一部だけなので、平均には少ししか効きません。一番高い所（$18\ ^\circ\mathrm C$）の値だけを見て地域の気温を決めると、見当を誤ります。

## この回の実例：円の面積と球の体積を、積分で確かめる

円の面積 $\pi R^2$ と球の体積 $\frac43\pi R^3$ は、高校までは公式として覚えるものでした。この回では、それを積分で出せたことになります。ただし、足し合わせの途中に $\sqrt{R^2-x^2}$ が出てくるので、手で計算するには少し手間がかかりました。次の第17回では、「円に合った座標」に変えると、この手間がほとんど無くなることを見ます。

数値でも確かめましょう。半径 $R=1\ \mathrm m$ の球の体積を、3 重積分（`tplquad`）と、モンテカルロ法で求めて、$\frac43\pi$ と比べます。

```python
# tplquad：球 x^2 + y^2 + z^2 ≤ 1 の体積
value, error = integrate.tplquad(
    lambda zz, yy, xx: 1.0,
    -1, 1,                                              # x の範囲
    lambda xx: -np.sqrt(1 - xx**2),                     # y の下端
    lambda xx: np.sqrt(1 - xx**2),                      # y の上端
    lambda xx, yy: -np.sqrt(max(0.0, 1 - xx**2 - yy**2)),   # z の下端
    lambda xx, yy: np.sqrt(max(0.0, 1 - xx**2 - yy**2)))    # z の上端
print(f"tplquad：{value:.6f} m^3、4π/3 = {4 * np.pi / 3:.6f} m^3")

# モンテカルロ法：一辺 2 の立方体（体積 8）に点を打つ
N = 1_000_000
pts = rng.uniform(-1, 1, size=(N, 3))
frac = np.mean(np.sum(pts**2, axis=1) <= 1)
print(f"モンテカルロ法（N = {N:,d}）：{8 * frac:.4f} m^3")
```

どちらも $4\pi/3=4.18879\ldots\ \mathrm{m^3}$ に近い値が出ます。（`max(0.0, …)` は、丸め誤差で根号の中がごく小さい負の数になって、エラーになるのを防ぐためのものです。）

## 例題

### 問1：板の質量（値を変えるだけ）

$0\le x\le 3\ \mathrm m$、$0\le y\le 2\ \mathrm m$ の長方形の板があり、面密度が $\sigma=2+xy\ \mathrm{kg/m^2}$ です。

1. SymPy で質量を求めてください（逐次積分を 2 通りの順番でやって、同じになることを確かめる）
2. 面密度が全体で一定で、同じ質量になる板の面密度（平均の面密度）はいくつですか。単位も書いてください

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを 1 つだけください。長方形の板の質量を、SymPy の integrate を 2 回重ねて求めるとき、範囲をどう並べて書けばよいですか」

### 問2：三角形の範囲（範囲を考える）

頂点が $(0,0)$、$(1,0)$、$(0,1)$ の三角形の範囲 $D$ で、$f(x,y)=xy$ を積分します。

1. $D$ を、「$x$ の範囲、そのときの $y$ の範囲」の形で書いてください
2. 先に $y$ で積分する順、先に $x$ で積分する順の、2 通りで SymPy で計算して、同じになることを確かめてください
3. `integrate.dblquad` でも確かめてください

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを 1 つだけください。三角形の範囲を逐次積分にするとき、内側の積分の上端を、外側の変数を使ってどう書けばよいか、図の描き方から教えてください」

### 問3：モンテカルロ法で球の体積（自分で考えて書く）

1. 半径 1 m の球の体積を、モンテカルロ法で、$N=100,\ 10\,000,\ 1\,000\,000$ で求め、本当の値 $4\pi/3$ との差を出してください
2. $N$ を 100 倍にすると、差はおよそ何分の 1 になりますか。1 回の結果は偶然に左右されるので、種を変えて 20 回ずつやって、差の大きさ（絶対値）の平均で比べてください

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを 1 つだけください。`default_rng` で作った乱数で、一辺 2 の立方体の中に N 個の点を打って、球の内側にある割合から体積を出す手順を、順番だけ教えてください」

### 問4：半円の板の重心（自分で考えて書く）

半径 $R=1\ \mathrm m$ の、面密度が一定の半円の板（$x^2+y^2\le1$、$y\ge0$）の重心の高さ $y_{\mathrm G}$ を求めてください。対称性から $x_{\mathrm G}=0$ です。

1. $y_{\mathrm G}=\dfrac{1}{A}\iint y\,dx\,dy$ を、SymPy で求めてください（$A$ は半円の面積 $\pi/2$）
2. 答えの大きさが、見当に合うか確かめてください（半円の高さ $1\ \mathrm m$ の、真ん中の $0.5$ より低いはずです。なぜでしょうか）

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを 1 つだけください。半円の板で、x を決めたときの y の範囲を、どう書けばよいですか。重心の式に入れる前に、見当をつける方法も教えてください」

## この回のポイント

- 2重積分・3重積分は、面や立体を小片に区切って、「小片の量 × 小片の大きさ」を足し合わせたもの。体積・質量・面積・平均が、同じ形で出る
- 計算は逐次積分（1 変数の積分を順に重ねる）。なめらかな関数で長方形の範囲なら、順番を変えても同じ。長方形でない範囲では、内側の範囲が外側の変数で変わるので、範囲を図で確かめる
- 数値では `dblquad`・`tplquad`（引数の並びに注意）。モンテカルロ法は誤差が $1/\sqrt{N}$ で減り、次元が低いときは遅いが、範囲が複雑なときや次元が多いときに役に立つ。円や球の内側の積分は、次の第17回で楽になる

## 解答

### 問1の解答

```python
x, y = sp.symbols("x y")
dens = 2 + x * y
m_a = sp.integrate(dens, (y, 0, 2), (x, 0, 3))
m_b = sp.integrate(dens, (x, 0, 3), (y, 0, 2))
area_p = 3 * 2
print(m_a, m_b, "kg")
print("平均の面密度 =", m_a / area_p, "kg/m^2")
```

(1) どちらの順でも $21\ \mathrm{kg}$ です（手計算では、定数 2 の分が $2\times6=12\ \mathrm{kg}$、$xy$ の分が $\int_0^3x\,dx\int_0^2y\,dy=\frac92\times2=9\ \mathrm{kg}$）。(2) 平均の面密度は、質量 ÷ 面積 $=21/6=3.5\ \mathrm{kg/m^2}$ です。

### 問2の解答

```python
x, y = sp.symbols("x y")
f_xy = x * y
a1 = sp.integrate(f_xy, (y, 0, 1 - x), (x, 0, 1))
a2 = sp.integrate(f_xy, (x, 0, 1 - y), (y, 0, 1))
print(a1, a2)
v, e = integrate.dblquad(lambda yy, xx: xx * yy, 0, 1, 0, lambda xx: 1 - xx)
print(v)
```

(1) $0\le x\le1$、$0\le y\le1-x$ です（斜めの辺は $x+y=1$）。(2) どちらの順でも $1/24$ です。(3) `dblquad` でも約 $0.041667$ になります。

### 問3の解答

```python
rng3 = np.random.default_rng(1)
true_v = 4 * np.pi / 3

# (1) 1 回ずつ
for N in [100, 10_000, 1_000_000]:
    p = rng3.uniform(-1, 1, size=(N, 3))
    v_est = 8 * np.mean(np.sum(p**2, axis=1) <= 1)
    print(f"N = {N:>9,d}：体積 ≈ {v_est:.4f} m^3（本当の値との差 {v_est - true_v:+.4f}）")

# (2) 20 回ずつやって、差の絶対値を平均する
for N in [100, 10_000, 1_000_000]:
    errs = []
    for _ in range(20):
        p = rng3.uniform(-1, 1, size=(N, 3))
        v_est = 8 * np.mean(np.sum(p**2, axis=1) <= 1)
        errs.append(abs(v_est - true_v))
    print(f"N = {N:>9,d}：差の絶対値の平均 {np.mean(errs):.5f}")
```

(1) 1 回ずつの結果は、$N$ が大きいほど $4\pi/3\approx4.1888\ \mathrm{m^3}$ に近づきますが、差は偶然で大きくも小さくもなります。(2) $N$ を 100 倍にすると、差はおよそ 10 分の 1 になります。出力で、$100\to10\,000\to1\,000\,000$ の各段階で、差がほぼ 10 分の 1 ずつになっていることを確かめてください。$1/\sqrt{N}$ の減り方です。

### 問4の解答

```python
x, y = sp.symbols("x y")
area_half = sp.pi / 2
y_g = sp.integrate(y, (y, 0, sp.sqrt(1 - x**2)), (x, -1, 1)) / area_half
print("y_G =", y_g, "=", float(y_g), "m")
print("4/(3π) =", float(4 / (3 * sp.pi)))
```

(1) $y_{\mathrm G}=\dfrac{4}{3\pi}\approx0.4244\ \mathrm m$ です。(2) 半円は、下（$y$ が小さい側）が幅広く、上は細くなるので、板の質量は下の方に多くあります。だから、重心は高さの真ん中 $0.5\ \mathrm m$ より低くなります。

次の回：第17回「円や球に合った座標（極座標・円筒座標・球座標）」
