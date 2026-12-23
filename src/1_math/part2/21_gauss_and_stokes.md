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

# 教材1「物理のための数学」第2部 第21回　ガウスの定理とストークスの定理

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/1_math/part2/21_gauss_and_stokes.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

**この回でできるようになること**

- **ガウスの定理**（閉じた面を貫く量 ＝ 中の発散の体積積分）と、**グリーンの定理・ストークスの定理**（輪を一周する量 ＝ 中の回転の面積分）を、「小さな箱（輪）をつなぐと、内側が打ち消し合う」という絵で説明できる
- 具体的な場で、定理の両辺をコードで別々に計算し、一致することを確かめられる
- 第20回「湧き出しと渦（発散と回転）と、面を貫く量（面積分）」の穴のある範囲の例で、定理が**場が決まらない点を含む範囲では使えない**ことを、数値で示して説明できる

**先に済ませておく回**：第8回「内積と外積」、第16回「面や立体で足し合わせる（重積分）」、第17回「円や球に合った座標（極座標・円筒座標・球座標）」、第19回「坂の向き（勾配）と、線に沿って足す（線積分）」、第20回「湧き出しと渦（発散と回転）と、面を貫く量（面積分）」

```python
!pip install matplotlib-fontja
```

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib_fontja
import sympy as sp
```

## 局所の量を足すと、全体の量になる

第20回では、2 つの「局所の量」を作りました。

- **発散**：小さな箱から、外へ出ていく量 ÷ 箱の体積
- **回転**：小さな輪を、一周する量 ÷ 輪の面積

そして、半径に関係なく球面を貫く量が $4\pi$ になる例や、湧き出す場 $(x,y,z)$ で「球面を貫く量 ＝ 発散 × 球の体積」になる例を見ました。そこでは、小さな箱の出入りを体積全体で足したものが、外側の面を貫く量になっている、とだけ述べて、正確な言い方を、この回に先送りしました。

この回は、その答えです。大きな面の上で測る量（面を貫く量、輪を一周する量）は、その**中**にある局所の量（発散、回転）を足したものに等しい、というのが主張です。

- **ガウスの定理**：閉じた面を外向きに貫く量 ＝ その中の、発散の体積積分
- **ストークスの定理**：輪を一周する量 ＝ その輪をふちとする面の上の、回転の面積分

なぜ成り立つのかは、「小さな箱（輪）を、すき間なくつなぐ」と、**隣り合う箱の間の面（輪の間の辺）が打ち消し合う**ことから分かります。

## ガウスの定理：箱の出入りを足すと、外側の面だけが残る

直方体の箱から外へ出ていく量を数える関数を作ります。6 つの面のそれぞれを、細かい正方形に切って、真ん中の値 × 面積を足します（第20回の `flux_through_parallelogram` と同じ考え方です）。

```python
def make_field(exprs, syms):
    # SymPy の式のリストから、NumPy で計算できる場の関数を作る（定数の成分も配列に直す）
    f = sp.lambdify(syms, exprs, "numpy")
    def field(*args):
        return tuple(v + 0 * args[0] for v in f(*args))
    return field

def box_flux(field, lo, hi, m=20):
    # 直方体 [lo, hi] から外向きに出ていく量 ∬ F・n dS。各面を m×m に切って、真ん中の値 × 面積 を足す
    lo, hi = np.array(lo, dtype=float), np.array(hi, dtype=float)
    total = 0.0
    for axis in range(3):
        o1, o2 = [a for a in range(3) if a != axis]          # この面に沿う 2 つの向き
        s1 = lo[o1] + (np.arange(m) + 0.5) / m * (hi[o1] - lo[o1])
        s2 = lo[o2] + (np.arange(m) + 0.5) / m * (hi[o2] - lo[o2])
        A, B = np.meshgrid(s1, s2, indexing="ij")
        dA = (hi[o1] - lo[o1]) * (hi[o2] - lo[o2]) / m**2
        for edge, sign in ((hi, +1.0), (lo, -1.0)):           # 外向きの法線は、上の面で +、下の面で −
            pts = [None, None, None]
            pts[axis], pts[o1], pts[o2] = edge[axis] + 0 * A, A, B
            total += sign * np.sum(field(*pts)[axis]) * dA
    return total

x, y, z = sp.symbols("x y z", real=True)

def divergence(F, coords):
    # ベクトル場 F（成分のリスト）の発散
    return sp.simplify(sum(sp.diff(Fi, c) for Fi, c in zip(F, coords)))

def curl3(F, coords):
    # 3 次元のベクトル場の回転（3 成分のリスト）
    X, Y, Z = coords
    Fx, Fy, Fz = F
    return [sp.simplify(sp.diff(Fz, Y) - sp.diff(Fy, Z)),
            sp.simplify(sp.diff(Fx, Z) - sp.diff(Fz, X)),
            sp.simplify(sp.diff(Fy, X) - sp.diff(Fx, Y))]
```

練習用の場 $\vec F=(xy,\ yz,\ zx)$（単位は省きます）と、直方体 $0\le x\le2,\ 0\le y\le1,\ 0\le z\le3$ で、ガウスの定理の両辺を計算します。

```python
F_g = [x * y, y * z, z * x]
field_g = make_field(F_g, (x, y, z))
div_g = divergence(F_g, (x, y, z))
print("発散：", div_g)

lo, hi = (0, 0, 0), (2, 1, 3)
surface = box_flux(field_g, lo, hi)                                     # 左辺：外側の面を貫く量
volume = sp.integrate(div_g, (x, 0, 2), (y, 0, 1), (z, 0, 3))           # 右辺：発散の体積積分
print(f"面を貫く量（6 つの面を足した）：{surface:.5f}")
print(f"発散の体積積分                 ：{float(volume):.5f}")
```

2 つは一致します。左辺は「面を切って足す」、右辺は「中の発散を体積で足す」という、まったく別の計算です。

### なぜ一致するのか：隣り合う箱の間の面は打ち消し合う

箱を 2 つ、くっつけて並べます。左の箱 A は $0\le x\le1$、右の箱 B は $1\le x\le2$（$y,z$ は $0$ から $1$）です。2 つの間の面 $x=1$ は、A にとっては「右の面」（外向きは $+x$）、B にとっては「左の面」（外向きは $-x$）です。同じ面で、外向きが逆なので、A から出た量と B へ入った量は、足すと消えます。

```python
box_a = box_flux(field_g, (0, 0, 0), (1, 1, 1))
box_b = box_flux(field_g, (1, 0, 0), (2, 1, 1))
box_ab = box_flux(field_g, (0, 0, 0), (2, 1, 1))
print(f"A から出る量 {box_a:.5f}、B から出る量 {box_b:.5f}、足すと {box_a + box_b:.5f}")
print(f"A と B をあわせた大きな箱から出る量 {box_ab:.5f}")
```

A と B から出る量の和は、あわせた大きな箱から出る量に等しくなります。間の面の出入りは消えて、外側の面だけが残ります。

これを、$n\times n\times n$ 個の小さな箱にくり返します。小さな箱 1 つから出る量は、第20回で見たように、およそ「発散 × その箱の体積」です。すべて足すと、内側の面はすべて打ち消し合い、外側の面だけが残ります。

```python
def split_boxes_flux(field, lo, hi, n, m=8):
    # 直方体を n×n×n 個の小さな箱に分け、それぞれから出る量を足す（内側の面も含めて、すべての箱の 6 面を数える）
    lo, hi = np.array(lo, dtype=float), np.array(hi, dtype=float)
    edges = [np.linspace(lo[i], hi[i], n + 1) for i in range(3)]
    total = 0.0
    for i in range(n):
        for j in range(n):
            for k in range(n):
                total += box_flux(field,
                                  (edges[0][i], edges[1][j], edges[2][k]),
                                  (edges[0][i + 1], edges[1][j + 1], edges[2][k + 1]), m)
    return total

print("n | 小さな箱から出る量の合計 | 大きな箱の外側の面 | 箱ごとの 発散 × 体積 の合計")
for n in [1, 2, 4, 6]:
    small_sum = split_boxes_flux(field_g, lo, hi, n)
    dv = 2 * 1 * 3 / n**3                                              # 小さな箱 1 つの体積
    cx = (np.arange(n) + 0.5) / n * 2                                   # 箱の中心の座標
    cy = (np.arange(n) + 0.5) / n * 1
    cz = (np.arange(n) + 0.5) / n * 3
    CX, CY, CZ = np.meshgrid(cx, cy, cz, indexing="ij")
    div_sum = np.sum(CX + CY + CZ) * dv                                 # 発散 x+y+z を、箱の中心で測って体積を掛ける
    print(f"{n} | {small_sum:24.5f} | {surface:18.5f} | {div_sum:.5f}")
```

どの $n$ でも、小さな箱の出る量の合計は、大きな箱の外側の面を貫く量と同じです。箱を細かくしても、内側の面が打ち消し合う事情は変わらないからです。右端の列は、小さな箱ごとに「発散 × 体積」を足したものです。この場は発散が $x+y+z$ という 1 次式なので、箱の中心で測れば、$n$ によらず一致します（発散が複雑な場では、箱を細かくするほど近づきます）。

ここまでを式にまとめます。

$$
\oint\!\!\!\oint_S\vec F\cdot\hat n\,dS=\iiint_V\nabla\cdot\vec F\,dV
$$

$V$ は空間の領域、$S$ はそれを囲む閉じた面、$\hat n$ は外向きの単位法線です。左辺の積分記号に付いた輪は、「閉じた面の全体で足す」という印です（道の積分の $\oint$ なら「閉じた道を一周して足す」）。これが**ガウスの定理**（発散定理ともいいます）です。成り立つ条件は、$V$ の中のすべての点で、$\vec F$ が滑らかに決まり、偏微分できることです。この条件は、後で大事になります。

### 曲がった面でも成り立つ

箱でなく、球で確かめます。場は $\vec F=(x^3,\ y^3,\ z^3)$ です。発散は $3x^2+3y^2+3z^2=3r^2$ です。球座標（第17回）で、球の中を、$dV=r^2\sin\theta\,dr\,d\theta\,d\varphi$ に切って発散を足します。

```python
def field_cubes(px, py, pz):
    # 場 (x³, y³, z³)
    return px**3, py**3, pz**3

def sphere_flux(field, radius, n_theta=200, n_phi=400):
    # 半径 radius の球面（中心は原点）を外向きに貫く量。第20回と同じ
    th = (np.arange(n_theta) + 0.5) / n_theta * np.pi
    ph = (np.arange(n_phi) + 0.5) / n_phi * 2 * np.pi
    TH, PH = np.meshgrid(th, ph, indexing="ij")
    nx, ny, nz = np.sin(TH) * np.cos(PH), np.sin(TH) * np.sin(PH), np.cos(TH)
    fx, fy, fz = field(radius * nx, radius * ny, radius * nz)
    dS = radius**2 * np.sin(TH) * (np.pi / n_theta) * (2 * np.pi / n_phi)
    return np.sum((fx * nx + fy * ny + fz * nz) * dS)

def ball_integral(func, radius, nr=100, n_theta=100, n_phi=200):
    # 半径 radius の球の中で、スカラー func(x, y, z) を体積積分（球座標の小片 r² sinθ dr dθ dφ を足す）
    r = (np.arange(nr) + 0.5) / nr * radius
    th = (np.arange(n_theta) + 0.5) / n_theta * np.pi
    ph = (np.arange(n_phi) + 0.5) / n_phi * 2 * np.pi
    R, TH, PH = np.meshgrid(r, th, ph, indexing="ij")
    dV = R**2 * np.sin(TH) * (radius / nr) * (np.pi / n_theta) * (2 * np.pi / n_phi)
    return np.sum(func(R * np.sin(TH) * np.cos(PH), R * np.sin(TH) * np.sin(PH), R * np.cos(TH)) * dV)

def div_cubes(px, py, pz):
    # 場 (x³, y³, z³) の発散 3(x²+y²+z²)
    return 3 * (px**2 + py**2 + pz**2)

print("半径 R | 球面を貫く量 | 発散の体積積分 | 理論値 12πR⁵/5")
for R in [0.5, 1.0, 2.0]:
    print(f"{R:6.1f} | {sphere_flux(field_cubes, R):12.5f} | {ball_integral(div_cubes, R):14.5f} | {12 * np.pi * R**5 / 5:.5f}")
```

どの半径でも、左辺（面を貫く量）と右辺（発散の体積積分）が一致します。曲がった面は、小さな箱を階段状に積んで近づけ、箱を細かくしていく極限で、同じ理由で成り立ちます。

### やってみよう

`field_g` と直方体を、別の場 $\vec F=(x^2,\ y^2,\ z^2)$ や、別の大きさの直方体に変えて、`box_flux` の値と発散の体積積分を比べましょう。場は `make_field([x**2, y**2, z**2], (x, y, z))` で作れます。

## グリーンの定理：小さな輪をつなぐと、内側の辺が消える

回転の方は、平面で見ます。平面の場 $\vec F=(F_x,F_y)$ と、反時計回りに回る小さな正方形の輪を考えます。第20回で見たとおり、小さな輪を一周する量は、およそ「回転の $z$ 成分 × 輪の面積」です。

小さな輪を、すき間なく格子状に並べて、**全部を反時計回りに**一周します。隣り合う 2 つの輪は、間の辺を、逆向きに通ります（左の輪は上向き、右の輪は下向き、など）。同じ辺を逆向きに通るので、足すと打ち消し合います。残るのは、一番外側の辺だけです。

```python
n_grid = 4
fig, ax = plt.subplots(figsize=(4.8, 4.8))
for i in range(n_grid):
    for j in range(n_grid):
        corners = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1), (i, j)]      # 反時計回り
        center = np.array([i + 0.5, j + 0.5])
        for a_pt, b_pt in zip(corners[:-1], corners[1:]):
            a_pt, b_pt = np.array(a_pt, dtype=float), np.array(b_pt, dtype=float)
            mid = (a_pt + b_pt) / 2
            shift = 0.3 * (center - mid)                       # 隣の輪の矢印と重ならないよう、少し内側へずらす
            outer = (a_pt[0] == b_pt[0] and a_pt[0] in (0, n_grid)) or (a_pt[1] == b_pt[1] and a_pt[1] in (0, n_grid))
            ax.annotate("", xy=a_pt + 0.88 * (b_pt - a_pt) + shift, xytext=a_pt + 0.12 * (b_pt - a_pt) + shift,
                        arrowprops=dict(arrowstyle="->", color="tab:red" if outer else "tab:blue",
                                        lw=2.0 if outer else 1.0))
ax.set_xlim(-0.3, n_grid + 0.3)
ax.set_ylim(-0.3, n_grid + 0.3)
ax.set_aspect("equal")
ax.set_xlabel("x [任意の長さ]")
ax.set_ylabel("y [任意の長さ]")
ax.set_title("赤：外側の辺（打ち消されずに残る）\n青：内側の辺（隣の輪と逆向きで打ち消し合う）", fontsize=10)
plt.show()
```

青い矢印は、2 本が背中合わせで、逆向きです。赤い矢印だけが残り、大きな正方形を反時計回りに一周する輪になります。実際に数えてみましょう。まず、第20回と同じ線積分の関数を用意します。

```python
def line_integral(field, path, t0, t1, n=1000):
    # 道 path(t) の、t0 から t1 までの線積分 ∫ F・dr。2 次元でも 3 次元でもよい（各区間の真ん中の値 × 変位 を足す）
    t = np.linspace(t0, t1, n + 1)
    pts = path(t)
    mids = [(p[:-1] + p[1:]) / 2 for p in pts]
    steps = [np.diff(p) for p in pts]
    return sum(np.sum(f * d) for f, d in zip(field(*mids), steps))

def polyline_integral(field, corners, n=1000):
    # 折れ線（点 corners を順につなぐ）に沿った線積分
    total = 0.0
    for a_pt, b_pt in zip(corners[:-1], corners[1:]):
        straight = lambda t, a_pt=a_pt, b_pt=b_pt: tuple(a + (b - a) * t for a, b in zip(a_pt, b_pt))
        total += line_integral(field, straight, 0.0, 1.0, n)
    return total

def rect_corners(x0, x1, y0, y1):
    # 長方形の 4 頂点（反時計回りに一周して、もとへ戻る）
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]

x_s, y_s = sp.symbols("x_s y_s", real=True)
Fx_p, Fy_p = x_s * y_s**2, x_s**2 + y_s                       # 練習用の場 (x y², x² + y)
curl_p = sp.simplify(sp.diff(Fy_p, x_s) - sp.diff(Fx_p, y_s))
field_p = make_field([Fx_p, Fy_p], (x_s, y_s))
print("回転の z 成分：", curl_p)

big = polyline_integral(field_p, rect_corners(0, 2, 0, 1))                              # 大きな長方形を一周
cells = 0.0
for i in range(4):
    for j in range(4):                                                                   # 4×4 個の小さな長方形を、それぞれ一周して足す
        cells += polyline_integral(field_p, rect_corners(i * 0.5, (i + 1) * 0.5, j * 0.25, (j + 1) * 0.25), 200)
area_integral = sp.integrate(curl_p, (x_s, 0, 2), (y_s, 0, 1))
print(f"大きな長方形を一周する量                ：{big:.5f}")
print(f"16 個の小さな長方形を一周する量の合計   ：{cells:.5f}")
print(f"回転の面積分（長方形の中）              ：{float(area_integral):.5f}")
```

3 つが一致します。小さな輪の一周の合計は、内側の辺が消えて、大きな輪の一周に等しくなり、それは回転の面積分です。式にすると、

$$
\oint_C\vec F\cdot d\vec r=\iint_D\left(\frac{\partial F_y}{\partial x}-\frac{\partial F_x}{\partial y}\right)dA
$$

です。$D$ は平面の領域、$C$ はそのふちで、**領域を左に見て進む向き**（外側なら反時計回り）に回ります。これが、平面の**グリーンの定理**です。平面の場では、ガウスの定理にも同じ形があります。$\oint\vec F\cdot\hat n\,dl=\iint\nabla\cdot\vec F\,dA$（$\hat n$ は外向きの法線、$dl$ は輪に沿った短い長さ）です。

円でも確かめます。場 $\vec F=(-y^3,\ x^3)$ の回転の $z$ 成分は $3x^2+3y^2=3r^2$ なので、半径 $R$ の円の中で面積分すると、極座標で $\int_0^{2\pi}\!\!\int_0^R3r^2\,r\,dr\,d\varphi=\dfrac{3\pi R^4}{2}$ です。

```python
def field_cubic(px, py):
    # 場 (-y³, x³)
    return -py**3, px**3

print("半径 R | 円を一周する量 | 回転の面積分 3πR⁴/2")
for R in [0.5, 1.0, 2.0]:
    circle = lambda t, R=R: (R * np.cos(t), R * np.sin(t))
    print(f"{R:6.1f} | {line_integral(field_cubic, circle, 0.0, 2 * np.pi, 4000):14.5f} | {1.5 * np.pi * R**4:.5f}")
```

円周の方は線積分（第19回）、右の列は面積分（第16回、第17回）です。

## ストークスの定理：曲がった面のふち

3 次元では、面は曲がっていて構いません。「輪」は、面のふち（縁）です。曲がった面を、小さな平らな片に切り、1 片ごとに、そのふちを一周します。隣り合う片の間の辺は、やはり逆向きに 2 回通るので消え、面の**ふち**だけが残ります。1 片の一周は、およそ「回転 $\nabla\times\vec F$ と法線の内積 × 片の面積」です。

$$
\oint_C\vec F\cdot d\vec r=\iint_S(\nabla\times\vec F)\cdot\hat n\,dS
$$

これが**ストークスの定理**です。向きの決まりは、**ふち $C$ を回る向きに右ねじを回したとき、ねじが進む向きが、面の法線 $\hat n$ の向き**です。上から見て反時計回りに回るふちなら、法線は上向きです。平面のグリーンの定理は、$\hat n=+z$ の場合です。

同じ輪をふちとする面は、いくつもあります。たとえば、水平な円（半径 $1$）をふちとする面は、平らな円板でも、上に膨らんだ半球面でも構いません。ストークスの定理によれば、どちらの面で測っても、同じ値になるはずです。

場は $\vec F=(-y,\ x+z,\ xy)$ にします。まず回転を SymPy で出します。

```python
F_s = [-y, x + z, x * y]
curl_s = curl3(F_s, (x, y, z))
print("回転 ∇×F =", curl_s)
field_s = make_field(F_s, (x, y, z))
curl_field = make_field(curl_s, (x, y, z))
```

回転は $(x-1,\ -y,\ 2)$ です。次に、3 つの量を計算します。

- 左辺：円（$z=0$、半径 $1$）を、上から見て反時計回りに一周する量
- 右辺 1：平らな円板（法線は $+z$）の上の、回転の面積分
- 右辺 2：上半球面（法線は外向き）の上の、回転の面積分

```python
def hemisphere_flux(field, radius=1.0, n_theta=200, n_phi=400):
    # 上半球面（z ≥ 0、中心は原点）を、外向きの法線で貫く量
    th = (np.arange(n_theta) + 0.5) / n_theta * (np.pi / 2)
    ph = (np.arange(n_phi) + 0.5) / n_phi * 2 * np.pi
    TH, PH = np.meshgrid(th, ph, indexing="ij")
    nx, ny, nz = np.sin(TH) * np.cos(PH), np.sin(TH) * np.sin(PH), np.cos(TH)
    fx, fy, fz = field(radius * nx, radius * ny, radius * nz)
    dS = radius**2 * np.sin(TH) * ((np.pi / 2) / n_theta) * (2 * np.pi / n_phi)
    return np.sum((fx * nx + fy * ny + fz * nz) * dS)

def disk_flux_up(field, radius=1.0, nr=300, n_phi=300):
    # 水平な円板（z = 0、法線は +z）を貫く量。極座標の小片 r dr dφ を足す
    r = (np.arange(nr) + 0.5) / nr * radius
    ph = (np.arange(n_phi) + 0.5) / n_phi * 2 * np.pi
    R, PH = np.meshgrid(r, ph, indexing="ij")
    dA = R * (radius / nr) * (2 * np.pi / n_phi)
    return np.sum(field(R * np.cos(PH), R * np.sin(PH), 0 * R)[2] * dA)

rim = lambda t: (np.cos(t), np.sin(t), 0 * t)                  # ふちの円（上から見て反時計回り）
print(f"ふちを一周する量 ∮ F・dr           ：{line_integral(field_s, rim, 0.0, 2 * np.pi, 4000):.5f}")
print(f"円板の上の 回転の面積分            ：{disk_flux_up(curl_field):.5f}")
print(f"半球面の上の 回転の面積分          ：{hemisphere_flux(curl_field):.5f}")
print(f"2π = {2 * np.pi:.5f}")
```

3 つとも $2\pi$ です。ふちが同じなら、面の形によらず、回転が貫く量は同じです。

ここから、第20回で出てきた「回転の発散は $0$」（$\nabla\cdot(\nabla\times\vec F)=0$）の意味も見えます。円板と半球面を合わせると、閉じた面になります。法線を外向きにそろえると、円板は下向き（$-z$）になり、円板の貫く量は $-2\pi$ です。半球面の $2\pi$ と足すと $0$ です。これは、半球の中の立体で、ガウスの定理「閉じた面を貫く量 ＝ 中の発散の体積積分」を、場 $\nabla\times\vec F$（どこでも滑らかに決まる）に使ったものです。回転の発散はどこでも $0$ なので、閉じた面を貫く量も $0$ になります。

ストークスの定理から、第19回の問いにも答えが出ます。「ずれ（回転）が $0$ なら、一周する量は $0$」を言うには、輪を 1 つの面で埋められればよいのです。回転が $0$ の場では、輪をふちとする面を貼ると、右辺の面積分が $0$ になるので、一周する量も $0$ です。穴のない範囲なら、どんな輪にも、範囲の中に面が貼れます。

## 使える条件：穴のある範囲では、そのままは使えない

ここまで、定理は「箱をつなぐ」「輪をつなぐ」という理由で成り立つことを見ました。その理由は、**箱（輪）のそれぞれで、場が滑らかに決まり、発散（回転）が測れる**ことを前提にしています。場が決まらない点が、範囲の中にあるとどうなるでしょうか。第20回の例で確かめます。

まず、第20回の渦の場 $\vec F=\dfrac{(-y,\ x)}{x^2+y^2}$ です（原点で決まらない）。回転は、原点以外で $0$ でした。

```python
def vortex(px, py):
    # 原点のまわりを反時計回りに回る場 (-y, x)/(x²+y²)
    r2 = px**2 + py**2
    return -py / r2, px / r2

vortex_expr = [-y / (x**2 + y**2), x / (x**2 + y**2)]
curl_vortex = sp.simplify(sp.diff(vortex_expr[1], x) - sp.diff(vortex_expr[0], y))
print("渦の場の回転の z 成分（原点以外）：", curl_vortex)

def circle_at(radius):
    return lambda t: (radius * np.cos(t), radius * np.sin(t))

ring_in = line_integral(vortex, circle_at(1.0), 0.0, 2 * np.pi, 4000)
ring_out = line_integral(vortex, circle_at(2.0), 0.0, 2 * np.pi, 4000)
print(f"半径 2 の円（反時計回り）：{ring_out:.5f}、半径 1 の円（反時計回り）：{ring_in:.5f}")
print(f"差（外 − 内）：{ring_out - ring_in:.2e}")
```

**原点を除いた、輪のあいだの範囲**（半径 $1$ から $2$ の輪っか、**穴をよけた面**）なら、ストークスの定理（平面なのでグリーンの定理）が使えます。理由は、この輪っかを小さな輪で埋めつくせるからです。小さな輪はどれも原点を含まないので、どの輪の中でも場が滑らかに決まり、一周する量は「回転 × 面積」です。小さな輪を全部足すと、内側の辺はやはり逆向きに 2 回通られて消え、残るのは、1 つの小さな輪だけが通る辺、つまり外側の円と内側の円です。この範囲のふちは、外側の円（反時計回り）と、内側の円（**時計回り**。範囲を左に見て進むため）です。右辺の回転の面積分は、範囲の中で回転が $0$ なので $0$。左辺は、外側の円の $+2\pi$ と、内側の円の $-2\pi$ を足して、$0$ です。確かに合っています。

ところが、原点を含む円板（半径 $2$）に使おうとすると、

```python
curl_numeric = make_field([sp.diff(vortex_expr[1], x) - sp.diff(vortex_expr[0], y), 0 * x], (x, y))
# 円板の中を極座標の格子で足す（原点は格子の点にならない）
nr_, nphi_ = 400, 200
rr = (np.arange(nr_) + 0.5) / nr_ * 2.0
pp = (np.arange(nphi_) + 0.5) / nphi_ * 2 * np.pi
RR, PP = np.meshgrid(rr, pp, indexing="ij")
curl_values = curl_numeric(RR * np.cos(PP), RR * np.sin(PP))[0]
curl_area = np.sum(curl_values * RR * (2.0 / nr_) * (2 * np.pi / nphi_))
print(f"半径 2 の円を一周する量（左辺）：{ring_out:.5f}")
print(f"円板の中の、回転の面積分（右辺）：{curl_area:.5f}")
```

左辺は $2\pi$、右辺は $0$ で、**一致しません**。原因は、原点です。原点は場が決まらず、そこの回転は測れません。「小さな輪を並べて、中の辺を打ち消す」という議論で、原点を含む小さな輪だけは、どれだけ小さくしても一周する量が $2\pi$ のままで、「回転 × 面積」（面積を小さくすれば $0$ に近づくはずの量）になりません。回転のぶん（$2\pi$）は、原点に集まっていて、「原点以外の回転を足す」右辺には入りません。

3 次元の湧き出しでも同じです。点電荷の形の場 $(x,y,z)/r^3$ は、原点以外で発散が $0$ でした。

```python
def point_source(px, py, pz):
    # 原点の点源の場 (x, y, z)/r³
    r3 = (px**2 + py**2 + pz**2) ** 1.5
    return px / r3, py / r3, pz / r3

inner_cube = box_flux(point_source, (-1, -1, -1), (1, 1, 1), m=60)
outer_cube = box_flux(point_source, (-2, -2, -2), (2, 2, 2), m=60)
away_cube = box_flux(point_source, (2, -1, -1), (4, 1, 1), m=60)
print(f"原点を囲む立方体（±1）から出る量：{inner_cube:.5f}、立方体（±2）から出る量：{outer_cube:.5f}、4π = {4 * np.pi:.5f}")
print(f"原点を囲まない立方体（x が 2 から 4）から出る量：{away_cube:.5f}")
print(f"2 つの立方体にはさまれた殻から出る量（外 − 内）：{outer_cube - inner_cube:.5f}")
```

- 原点を囲まない立方体：ガウスの定理が使える。中の発散は $0$ で、出る量も $0$
- 原点を**よけた**殻（立方体 $\pm1$ と $\pm2$ のあいだ）：ガウスの定理が使える。中の発散は $0$ で、外の面から出る量と、内の面から出る量が等しい（殻のふちは、外の面と、向きを逆にした内の面）
- 原点を**囲む**立方体：そのままでは使えない。中の発散を（原点以外で）足すと $0$ だが、出る量は $4\pi$。湧き出しが原点に集まっている

ストークスの定理も同じです。**場が決まらない所を通るように貼った面には、使えません**。3 次元で、場が決まらないのが 1 点だけなら、面をその点からずらして貼れば済みます。困るのは、電線のまわりの磁場のように、場が決まらない所が線になっているときです。まっすぐどこまでも続く電線（または、ぐるりと閉じた回路の電線）を一周する輪をふちとする面は、どう貼っても、電線（穴）を突き抜けます。使えるのは、穴をよけて貼った面（上の輪っかの形の範囲のように、ふちが 2 本になるもの）か、穴を囲まない輪です。第20回の問4で見た、原点を通る円で数値が暴れたのも、同じ事情です。

穴の中の場を、きちんと滑らかに作れば（実際の電線は有限の太さで、中にも電流の流れる場所があります）、定理はまた使えます。次の実例で見ます。

## 実例：台風のまわりを一周する風

台風は、中心のまわりを、反時計回り（北半球）に風が回っています。この風を、次のような簡単な**模型**で表します（ランキン渦と呼ばれる、渦の模型として昔から使われる形です。実際の台風の風は、もっと複雑です）。

- 中心から $a=50\ \mathrm{km}$ までは、剛体のように、一定の角速度 $\Omega$ で回る（風速は $\Omega r$）
- $a$ より外では、風速が $1/r$ で弱まる
- $r=a$ での風速を $v_{\max}=50\ \mathrm{m/s}$ とする（気象庁の言い方で「非常に強い」台風にあたる値。仮定）

内側は、第20回の「回る場」（回転は角速度の 2 倍）で、外側は、同じ第20回の渦の場 $(-y,x)/(x^2+y^2)$ と同じ形です。違うのは、中心に**穴を作らず**、中を剛体のように回していることです。

```python
a_eye = 50e3                         # 風が最も強い半径 [m]（仮定）
v_max = 50.0                         # そこでの風速 [m/s]（仮定）
omega_c = v_max / a_eye              # 内側の角速度 [rad/s]

def typhoon(px, py):
    # 台風の風の模型。内側は剛体の回転（Ω r）、外側は 1/r で弱まる。反時計回り。単位は m/s
    r = np.hypot(px, py)
    r_safe = np.maximum(r, 1e-9)
    speed = np.where(r < a_eye, omega_c * r, v_max * a_eye / r_safe)
    return -speed * py / r_safe, speed * px / r_safe

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
rs = np.linspace(0, 300e3, 600)
speed_r = np.where(rs < a_eye, omega_c * rs, v_max * a_eye / np.maximum(rs, 1e-9))
vort_r = np.where(rs < a_eye, 2 * omega_c, 0.0)
axes[0].plot(rs / 1e3, speed_r)
axes[0].set_xlabel("中心からの距離 r [km]")
axes[0].set_ylabel("風速 [m/s]")
axes[0].set_title("風速")
axes[1].plot(rs / 1e3, vort_r)
axes[1].set_xlabel("中心からの距離 r [km]")
axes[1].set_ylabel("回転の z 成分 [1/s]")
axes[1].set_title("回転（渦の強さ）：中心部だけ")
plt.tight_layout()
plt.show()
```

回転は、中心の円の中（$r<a$）で $2\Omega=2v_{\max}/a=2\times10^{-3}\ \mathrm{s^{-1}}$、その外では $0$ です（風速が $1/r$ のところは、第20回の渦の場と同じで、回転は $0$）。外では回転が $0$ なのに、外側の輪を一周する風は、ストークスの定理でどうなるでしょうか。一周の量（**循環**といいます）と、回転の面積分を、輪の半径ごとに、別々に計算します。回転は、風の場を $100\ \mathrm m$ ずらして差を取る数値微分で出します（第20回の定義どおり）。

```python
def vorticity(field, px, py, d=100.0):
    # 回転の z 成分 ∂Fy/∂x − ∂Fx/∂y を、中心差分（幅 d [m]）で数値的に出す
    fy_plus = field(px + d, py)[1]
    fy_minus = field(px - d, py)[1]
    fx_plus = field(px, py + d)[0]
    fx_minus = field(px, py - d)[0]
    return (fy_plus - fy_minus) / (2 * d) - (fx_plus - fx_minus) / (2 * d)

def disk_area_integral_of_vorticity(field, radius, nr=600, n_phi=90):
    # 半径 radius の円板の中で、回転の z 成分を面積分する（極座標の小片 r dr dφ）
    r = (np.arange(nr) + 0.5) / nr * radius
    ph = (np.arange(n_phi) + 0.5) / n_phi * 2 * np.pi
    R, PH = np.meshgrid(r, ph, indexing="ij")
    zeta = vorticity(field, R * np.cos(PH), R * np.sin(PH))
    return np.sum(zeta * R * (radius / nr) * (2 * np.pi / n_phi))

print("輪の半径 R [km] | 一周する量 ∮v·dr [m²/s] | 回転の面積分 [m²/s]")
for R_km in [20, 50, 100, 300]:
    R = R_km * 1e3
    around = line_integral(typhoon, circle_at(R), 0.0, 2 * np.pi, 4000)
    inside = disk_area_integral_of_vorticity(typhoon, R)
    print(f"{R_km:15d} | {around:24.4e} | {inside:.4e}")
print(f"2π a v_max = {2 * np.pi * a_eye * v_max:.4e} m²/s")
```

どの半径でも、2 つの列がほぼ一致します（$R=50\ \mathrm{km}$ だけは $1.5695\times10^{7}$ と $1.5708\times10^{7}$ で、0.1% ほどずれます。輪がちょうど回転のとびうつる境目にあり、境目から $100\ \mathrm{m}$ 以内では、数値微分が境目の外の値もまぜて回転を小さめに出すためです。数学の誤りではなく、数値の計算の誤差です）。半径が $a$ を超えると、輪を広げても一周する量は変わりません（約 $1.57\times10^{7}\ \mathrm{m^2/s}$）。回転は中心部にしかなく、輪の中の回転の総量が、変わらないからです。第20回の渦の場の一周が、半径によらず $2\pi$ だったのと同じ形で、違いは、台風の模型では回転の「出どころ」が中心部の面（広がり）として見えていることです。数学の渦の場は、それを 1 点に縮めた極限です（点電荷が、電荷の広がりを 1 点に縮めた極限であるのと同じです）。

## 物理でどう使うか（予告）

この回の 2 つの定理は、**積分の形の法則**と**微分の形の法則**をつなぐ橋です。詳しくは教材4「電磁気学」で使います。

- ガウスの法則：電場が閉じた面を貫く量は、囲んだ電荷 $Q$ を $\varepsilon_0$ で割った値。教材4 第1部 第6回「ガウスの法則」で積分の形で習い、ガウスの定理を使うと、各点の式 $\nabla\cdot\vec E=\rho/\varepsilon_0$（$\rho$ は電荷密度、体積あたりの電荷）に書き直せる（教材4 第2部 第21回「マクスウェル方程式を各点の式に書き直す（微分の形）」）
- アンペールの法則：磁場を輪に沿って一周した量は、輪を貫く電流 $I$ の $\mu_0$ 倍。教材4 第1部 第14回「電流のまわりを一周して磁場を求める（アンペールの法則）」で習い、ストークスの定理で、各点の式（電流密度（面積あたりの電流）と回転の関係）に直せる
- 第20回で見た電線のまわりの磁場や、点電荷の電場が「穴のある範囲」の例になっていたのは、そこに電流や電荷があるから、でした。電流や電荷が、回転や発散の「出どころ」です

教材4 第2部 第19回「電場が変わっても磁場ができる（変位電流）と、マクスウェル方程式（積分の形）」、教材4 第2部 第20回「数学：湧き出しと渦（発散と回転）」、教材4 第2部 第21回「マクスウェル方程式を各点の式に書き直す（微分の形）」で、この回の内容が出てきます。

## 例題

### 問1：ガウスの定理の両辺を計算する（値を変えるだけ）

場 $\vec F=(x^2,\ y^2,\ z^2)$（単位は省く）と、直方体 $0\le x\le1,\ 0\le y\le2,\ 0\le z\le3$ について、

1. 発散を SymPy で出し、直方体の中で体積積分する
2. `box_flux` で、直方体の 6 つの面を貫く量を出して、1 と比べる

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを 1 つだけください。SymPy で 3 つの成分から発散を作り、sp.integrate で 3 重に積分する書き方と、box_flux に場を渡す書き方を教えてください」

### 問2：グリーンの定理の両辺を計算する（値を変えるだけ）

場 $\vec F=(y^2,\ x)$ と、頂点が $(0,0),\ (1,0),\ (0,1)$ の三角形について、

1. 三角形のふちを、反時計回りに一周する量を、`polyline_integral` で出す
2. 回転の $z$ 成分を出し、三角形の中（$0\le x\le1,\ 0\le y\le1-x$）で面積分して、1 と比べる

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを 1 つだけください。折れ線の頂点のリストを作って polyline_integral に渡す方法と、三角形の範囲を sp.integrate で積分するときの、積分の範囲の書き方を教えてください」

### 問3：台風の中心部の輪（自分で考えて書く）

実例の模型で、$a=30\ \mathrm{km}$、$v_{\max}=40\ \mathrm{m/s}$ にします。

1. 中心部の回転の $z$ 成分は何 $\mathrm{s^{-1}}$ か
2. 半径 $15\ \mathrm{km}$ の輪と、半径 $200\ \mathrm{km}$ の輪を一周する量を、線積分で出す
3. 回転の面積分（中心部の回転 × 面積）と比べて、ストークスの定理が成り立っていることを確かめる。半径 $200\ \mathrm{km}$ の輪では、面積分に使う面積は、輪の面積と、中心部の面積のどちらか。理由も答える

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを 1 つだけください。風速を返す関数を作り直して line_integral に渡す方法と、輪の内側のうち回転が 0 でない部分がどこかを考える見通しの立て方を教えてください」

### 問4：平面の湧き出しと、額縁の形の範囲（自分で考えて書く）

平面の場 $\vec F=\dfrac{(x,\ y)}{x^2+y^2}$（原点以外で発散が $0$、第20回の `source_2d`）について、平面のガウスの定理（$\oint\vec F\cdot\hat n\,dl=\iint\nabla\cdot\vec F\,dA$）を考えます。

1. 正方形 $-1\le x\le1,\ -1\le y\le1$ のふちを、外向きに貫く量を出す（4 辺それぞれに、外向きの法線を決めて足す）
2. 正方形 $-2\le x\le2,\ -2\le y\le2$ でも同じ量を出し、1 と比べる
3. この 2 つの正方形にはさまれた額縁の形の範囲に、平面のガウスの定理は使えるか。使えるなら、左辺（外側 − 内側）と右辺はそれぞれ何か

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを 1 つだけください。正方形の 4 辺それぞれで、外向きの単位法線ベクトルと場の内積を、辺に沿って足す書き方と、原点を含む範囲で定理が使えるかを判断する見通しの立て方を教えてください」

## この回のポイント

- **ガウスの定理** $\oint\!\!\!\oint_S\vec F\cdot\hat n\,dS=\iiint_V\nabla\cdot\vec F\,dV$：閉じた面を外向きに貫く量 ＝ 中の発散の体積積分。小さな箱をつなぐと、隣り合う面が打ち消し合い、外側の面だけが残るため
- **グリーンの定理・ストークスの定理** $\oint_C\vec F\cdot d\vec r=\iint_S(\nabla\times\vec F)\cdot\hat n\,dS$：輪を一周する量 ＝ 輪をふちとする面の上の回転の面積分。向きは右ねじ。小さな輪をつなぐと、内側の辺が逆向きに 2 回通られて消え、ふちだけが残る。同じふちなら、面の形は何でもよい
- 「ずれ（回転）が $0$ なら保存力」と言えるのは、輪を面で埋められる穴のない範囲だけ。両方の定理は、**範囲の中で場が滑らかに決まっていること**が条件で、穴（湧き出しや渦が集まった点）を囲む面や輪には、そのままでは使えない。穴をよけた範囲（ふちが 2 本になる）なら使える
- 台風の模型のように、中心を滑らかに埋めれば、外側の輪の一周は、中心部の回転の総量と一致する。この橋が、教材4「電磁気学」で、積分の形と微分の形のマクスウェル方程式をつなぐ

## 解答

### 問1の解答

```python
F_q1 = [x**2, y**2, z**2]
div_q1 = divergence(F_q1, (x, y, z))
vol_q1 = sp.integrate(div_q1, (x, 0, 1), (y, 0, 2), (z, 0, 3))
surf_q1 = box_flux(make_field(F_q1, (x, y, z)), (0, 0, 0), (1, 2, 3))
print("発散：", div_q1)
print(f"発散の体積積分 {float(vol_q1):.5f}、面を貫く量 {surf_q1:.5f}")
```

発散は $2(x+y+z)$、体積積分は $36$ で、面を貫く量も $36$ です。

### 問2の解答

```python
Fx_q2, Fy_q2 = y_s**2, x_s
curl_q2 = sp.simplify(sp.diff(Fy_q2, x_s) - sp.diff(Fx_q2, y_s))
field_q2 = make_field([Fx_q2, Fy_q2], (x_s, y_s))
around_q2 = polyline_integral(field_q2, [(0, 0), (1, 0), (0, 1), (0, 0)])
area_q2 = sp.integrate(curl_q2, (y_s, 0, 1 - x_s), (x_s, 0, 1))
print("回転の z 成分：", curl_q2)
print(f"一周する量 {around_q2:.5f}、回転の面積分 {float(area_q2):.5f}")
```

回転の $z$ 成分は $1-2y$、面積分は $1/6\approx0.16667$ で、一周する量と一致します。

### 問3の解答

```python
a2, v2 = 30e3, 40.0
omega2 = v2 / a2
print(f"中心部の回転の z 成分 2Ω = {2 * omega2:.4e} s⁻¹")

def typhoon2(px, py):
    r = np.hypot(px, py)
    r_safe = np.maximum(r, 1e-9)
    speed = np.where(r < a2, omega2 * r, v2 * a2 / r_safe)
    return -speed * py / r_safe, speed * px / r_safe

for R in [15e3, 200e3]:
    around = line_integral(typhoon2, circle_at(R), 0.0, 2 * np.pi, 4000)
    area = np.pi * min(R, a2)**2                       # 回転が 0 でない部分の面積
    print(f"R = {R / 1e3:5.0f} km：一周する量 {around:.4e}、回転 × 面積 {2 * omega2 * area:.4e}（単位 m²/s）")
```

中心部の回転は $2v_{\max}/a\approx2.67\times10^{-3}\ \mathrm{s^{-1}}$ です。半径 $15\ \mathrm{km}$ の輪は中心部にあるので、一周する量は $2\Omega\times\pi(15\ \mathrm{km})^2\approx1.9\times10^{6}\ \mathrm{m^2/s}$。半径 $200\ \mathrm{km}$ の輪は中心部を含み、回転があるのは中心部だけなので、面積分に使う面積は**中心部の面積** $\pi a^2$ で、$2\pi a v_{\max}\approx7.5\times10^{6}\ \mathrm{m^2/s}$ です（輪の面積を使うと、外側の回転 $0$ の部分に回転を掛ける誤りになります）。

### 問4の解答

```python
def source_2d(px, py):
    # 原点から湧き出す平面の場 (x, y)/(x²+y²)
    r2 = px**2 + py**2
    return px / r2, py / r2

def square_outward_flux(field, half, n=2000):
    # 正方形 [-half, half]² のふちを、外向きに貫く量（各辺を n 個に区切って足す）
    s = (np.arange(n) + 0.5) / n * 2 * half - half
    dl = 2 * half / n
    ones = np.ones(n)
    right = np.sum(field(half * ones, s)[0]) * dl           # 右の辺：外向きは +x
    left = -np.sum(field(-half * ones, s)[0]) * dl          # 左の辺：外向きは -x
    top = np.sum(field(s, half * ones)[1]) * dl             # 上の辺：外向きは +y
    bottom = -np.sum(field(s, -half * ones)[1]) * dl        # 下の辺：外向きは -y
    return right + left + top + bottom

inner = square_outward_flux(source_2d, 1.0)
outer = square_outward_flux(source_2d, 2.0)
print(f"内側の正方形（±1）：{inner:.5f}、外側の正方形（±2）：{outer:.5f}、2π = {2 * np.pi:.5f}")
print(f"外 − 内 = {outer - inner:.2e}")
```

どちらの正方形も $2\pi$ です。額縁の形の範囲は、原点を含まず、その中のすべての点で場が滑らかに決まっているので、平面のガウスの定理が使えます。範囲のふちは、外側の正方形（外向きの法線）と、内側の正方形（範囲から見て外向き、つまり原点に向かう法線）です。左辺は、外側の $2\pi$ と内側の $-2\pi$ を足して $0$、右辺は、範囲の中で発散が $0$ なので $0$。一致します。一方、内側の正方形だけを見ると、左辺は $2\pi$、原点以外の発散の面積分は $0$ で、一致しません（原点が穴だからです）。

---

次の回：第22回「行列と連立一次方程式」
