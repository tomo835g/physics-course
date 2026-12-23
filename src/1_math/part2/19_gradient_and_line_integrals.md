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

# 教材1「物理のための数学」第2部 第19回　坂の向き（勾配）と、線に沿って足す（線積分）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/1_math/part2/19_gradient_and_line_integrals.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

**この回でできるようになること**

- スカラー場の勾配（2 つの偏微分を並べたベクトル）が「いちばん急な登りの向きと、その急さ」を表し、等高線に直角であることを、数値で確かめて説明できる
- 位置エネルギーから力を $\vec F=-\nabla U$ で出し、重力・ばねの力・万有引力を、SymPy で確かめられる
- 力が場所で変わり、道が曲がっていても、仕事 $W=\int\vec F\cdot d\vec r$（線積分）をコードで計算でき、道によらない力（保存力）と、道による力（回る場や摩擦）を、数値の比較で見分けられる

**先に済ませておく回**：第4回「積分の復習：少しずつ足し合わせる」、第8回「内積と外積」、第14回「変数が2つ以上の関数と偏微分」、第18回「場所ごとに決まる量（スカラー場とベクトル場）を絵にする」

```python
!pip install matplotlib-fontja
```

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib_fontja
import sympy as sp
from scipy import constants
```

## 坂の向きを、数で表したい

登山の地図を見て、「ここから頂上へ登るなら、どちらへ進むのがいちばんきついだろう」と考えたことはあるでしょうか。第18回「場所ごとに決まる量（スカラー場とベクトル場）を絵にする」では、等高線が混んでいる所は急で、そのとき登りの向きは等高線に直角に見える、と絵で見ました。第14回「変数が2つ以上の関数と偏微分」の後半でも、2 つの偏微分を並べると、いちばん急な向きが出ると数値で確かめました。

この回の前半では、それを**勾配**という名前をつけて整理し、なぜそうなるかを、第8回「内積と外積」の内積で説明します。後半では、場の中で物を動かすときの**仕事**を、力が場所で変わり、道が曲がっていても計算できるようにします。最後に、2 つがつながります。位置エネルギーという 1 つのスカラー場から、力というベクトル場が作れるのです。

## 勾配：2 つの偏微分を並べたベクトル

第18回と同じ、2 つの山のある地形の高さ $h(x,y)$ [m]（$x,y$ は m）を使います。

```python
def height(x, y):
    # 2 つの山がある地形の高さ [m]（x, y は m）。第18回と同じ
    return 100 * np.exp(-(x**2 + y**2) / 8) + 30 * np.exp(-((x - 4)**2 + (y + 2)**2) / 2)
```

スカラー場 $f(x,y)$ の**勾配**（こうばい）を、2 つの偏微分を並べた**ベクトル**として決めます。

$$
\nabla f=\left(\frac{\partial f}{\partial x},\ \frac{\partial f}{\partial y}\right)
$$

$\nabla$ は「ナブラ」と読み、逆さにした三角形の記号です。$\operatorname{grad}f$ とも書きます。3 次元のスカラー場なら、$z$ 方向の偏微分も並べて 3 成分になります。**スカラー場を渡すと、ベクトル場が返ってくる**ことに注意してください。$\nabla h$ は場所ごとに矢印が決まるので、ベクトル場です。

SymPy で、地形の勾配の式を出します。

```python
sx, sy = sp.symbols("sx sy", real=True)
h_expr = 100 * sp.exp(-(sx**2 + sy**2) / 8) + 30 * sp.exp(-((sx - 4)**2 + (sy + 2)**2) / 2)

dh_dx = sp.diff(h_expr, sx)
dh_dy = sp.diff(h_expr, sy)
print("∂h/∂x =", dh_dx)
print("∂h/∂y =", dh_dy)

# 数値で使えるように、(x, y) を渡すと (∂h/∂x, ∂h/∂y) を返す関数にする
grad_height = sp.lambdify((sx, sy), [dh_dx, dh_dy], "numpy")

gx, gy = grad_height(1.0, 2.0)
print(f"点 (1, 2) での勾配：({gx:.3f}, {gy:.3f})  単位は m/m（高さ [m] を距離 [m] で割ったもの）")
```

点 $(1,2)$ の勾配は、成分が両方ともマイナスです。つまり、東（$+x$）へ行っても北（$+y$）へ行っても下る場所で、勾配のベクトルは南西を向いています（$(1,2)$ は頂上の原点の北東にあります。原点のほうへ向かうのが登りです）。

### いちばん急な向きは、勾配の向き

なぜ勾配が「いちばん急な向き」を教えてくれるのかを、考えます。ある点から、長さ 1 の向き $\vec u=(\cos\theta,\ \sin\theta)$ へ、ほんの少し $ds$ だけ進むとします。進んだ変位は $d\vec r=\vec u\,ds$ です。第14回の全微分から、高さの変化は

$$
dh=\frac{\partial h}{\partial x}dx+\frac{\partial h}{\partial y}dy=\nabla h\cdot d\vec r=(\nabla h\cdot\vec u)\,ds=|\nabla h|\cos\varphi\ ds
$$

です（$\varphi$ は、勾配のベクトルと進む向きの間の角。内積の式は第8回）。つまり**進む向きごとの坂の急さ**（高さの変化を進んだ距離で割ったもの）は $|\nabla h|\cos\varphi$ で、これが最大になるのは $\cos\varphi=1$、つまり**進む向きが勾配の向きと一致したとき**です。そのときの急さは $|\nabla h|$ ちょうどです。反対の向き（$\varphi=180^\circ$）は、いちばん急な下りです。

第14回では「しらみつぶしに探して、2 つの偏微分を並べた矢印と一致した」とだけ確かめました。今度は、いろいろな向きの坂の急さを、直接の計算と $\nabla h\cdot\vec u$ の両方で出して、重ねて描いて、理由と一緒に確かめます。

```python
x0, y0 = 1.0, 2.0
eps = 1e-6
angles = np.deg2rad(np.arange(0, 360, 1.0))          # 進む向き [rad]。0 が東、90° が北

# 方法 1：その向きに少し進んで、高さの変化を距離で割る（定義どおりの計算）
slope_direct = (height(x0 + eps * np.cos(angles), y0 + eps * np.sin(angles)) - height(x0, y0)) / eps

# 方法 2：勾配と、進む向きの単位ベクトルの内積
gx, gy = grad_height(x0, y0)
slope_dot = gx * np.cos(angles) + gy * np.sin(angles)

print(f"2 つの方法の差の最大：{np.max(np.abs(slope_direct - slope_dot)):.2e}")
best = angles[np.argmax(slope_dot)]
print(f"最大の急さ {slope_dot.max():.3f}、そのときの向き {np.rad2deg(best):.0f}°")
print(f"勾配の大きさ {np.hypot(gx, gy):.3f}、勾配の向き {np.rad2deg(np.arctan2(gy, gx)) % 360:.0f}°")

fig, ax = plt.subplots(figsize=(7, 3.6))
ax.plot(np.rad2deg(angles), slope_direct, label="定義どおり（少し進んで割る）")
ax.plot(np.rad2deg(angles), slope_dot, "--", label="勾配と単位ベクトルの内積")
ax.axhline(0, color="gray", linewidth=0.8)
ax.set_xlabel("進む向き [度]（0 が東、90 が北）")
ax.set_ylabel("坂の急さ（上りを正）[m/m]")
ax.set_title("点 (1 m, 2 m) から進む向きごとの坂")
ax.legend()
plt.show()
```

2 つの方法は、ほぼ完全に重なります（差は刻み $10^{-6}$ に由来する小さな誤差です）。曲線は $\cos$ の形をしています。山の頂上の方向（約 $243^\circ$）に進めば最大の登り、その反対（約 $63^\circ$）が最大の下りです。その直角の向き（約 $153^\circ$ と約 $333^\circ$）は、登りも下りもない向きで、**等高線の向き**です。

次は、「等高線に直角」を確かめます。

## 勾配は等高線に直角

上の図で、坂の急さがちょうど 0 になる向きは、勾配の向きと $90^\circ$ の向きでした。$\cos90^\circ=0$ だからです。その向きに進んでも、（ごく小さい一歩の範囲では）高さが変わりません。高さが変わらない向きに進んだ跡が、等高線です。だから、**勾配は等高線に直角**です。

数値で確かめます。勾配 $(g_x,g_y)$ を $90^\circ$ 回したベクトル $(-g_y,\ g_x)$ の向きに、一歩 $\varepsilon$ 進んで高さの変化を見ます。比べるために、勾配の向きに同じだけ進んだときの変化も出します。

```python
x0, y0 = 1.0, 2.0
gx, gy = grad_height(x0, y0)
norm = np.hypot(gx, gy)
along = np.array([gx, gy]) / norm             # 勾配の向きの単位ベクトル
around = np.array([-gy, gx]) / norm           # それを 90° 回した向きの単位ベクトル

print(" 一歩 ε [m] | 勾配の向きに進んだ高さの変化 [m] | 直角の向きに進んだ高さの変化 [m]")
for step in [1e-1, 1e-2, 1e-3]:
    d_along = height(x0 + step * along[0], y0 + step * along[1]) - height(x0, y0)
    d_around = height(x0 + step * around[0], y0 + step * around[1]) - height(x0, y0)
    print(f"{step:10.0e} | {d_along:+30.6f} | {d_around:+30.8f}")
```

勾配の向きに進むと、一歩を $10$ 分の 1 にすれば高さの変化も約 $10$ 分の 1 になります（一歩に比例）。直角の向きに進むと、一歩を $10$ 分の 1 にしたとき、変化は約 $100$ 分の 1 になります。一歩に比例する部分が無く、2 乗で小さくなる部分だけが残っているので、**直角の向きは等高線の向き**です（等高線が曲がっているので、一歩が大きいと少しずれます）。

勾配の矢印を、等高線の上に描いてみましょう。矢印の長さは、見やすいように全部そろえ、勾配の大きさ（急さ）は色で表します。

```python
xx = np.linspace(-6, 8, 281)
yy = np.linspace(-6, 6, 241)
X, Y = np.meshgrid(xx, yy)
H = height(X, Y)

xa = np.linspace(-5, 7, 13)
ya = np.linspace(-5, 5, 11)
XA, YA = np.meshgrid(xa, ya)
GX, GY = grad_height(XA, YA)
GM = np.hypot(GX, GY)                                     # 勾配の大きさ [m/m]

fig, ax = plt.subplots(figsize=(8.5, 6))
cs = ax.contour(X, Y, H, levels=np.arange(10, 101, 10), colors="gray", linewidths=0.8)
ax.clabel(cs, fmt="%d m", fontsize=8)
q = ax.quiver(XA, YA, GX / np.maximum(GM, 1e-12), GY / np.maximum(GM, 1e-12), GM,
              angles="xy", pivot="mid", cmap="viridis")
fig.colorbar(q, ax=ax, label="勾配の大きさ |∇h| [m/m]")
ax.set_xlabel("x [m]")
ax.set_ylabel("y [m]")
ax.set_aspect("equal")
ax.set_title("地形の勾配（矢印は向きだけ、色が急さ）")
plt.show()
```

矢印は、どれも等高線と直角に交わって、登りの向きを向いています。頂上に近づくと矢印の向きが頂上へ集まり、色（急さ）は、等高線が混んでいる中腹で黄色（急）、頂上の近くでは暗い紫（$0$ に近い）になります（頂上では、どの向きにも坂が無いからです）。右の小さな山は、全体に低くなだらかです。

### 格子の表からも、勾配は求められる

場が式で書けるときは、SymPy で偏微分すれば勾配が出ます。ところが、実際のデータ（気象のデータなど）は式ではなく、第18回の格子点の**表**で届きます。表から勾配を出すには、隣り合う格子点の値の差を、間隔で割ります。NumPy の `np.gradient` がやってくれます。

```python
dH_dy, dH_dx = np.gradient(H, yy, xx)            # 2 次元の表は「行が y、列が x」なので、返ってくる順は (y 方向, x 方向)
GX_exact, GY_exact = grad_height(X, Y)

print(f"∂h/∂x の、表から出した値と式の値の差の最大：{np.max(np.abs(dH_dx - GX_exact)):.4f} m/m")
print(f"∂h/∂y の、表から出した値と式の値の差の最大：{np.max(np.abs(dH_dy - GY_exact)):.4f} m/m")
print(f"（勾配の大きさの最大は {np.max(np.hypot(GX_exact, GY_exact)):.1f} m/m。格子の間隔は 0.05 m）")
```

差は、勾配の大きさに比べてごく小さい値です。格子の間隔（今は $0.05\ \mathrm m$）をもっと粗くすると、差は大きくなります。

### やってみよう

`xa` と `ya` の点を、`np.linspace(-5, 7, 25)` のように 2 倍くらい密にして、矢印を描き直してみましょう。また、`height` の中の `100` と、SymPy の式 `h_expr` の中の `100` を、両方とも `50` に変えて、そこから順に実行し直すと、大きい山のまわりの勾配の大きさ（色）は、どう変わるでしょうか（矢印と色は、`h_expr` から作った `grad_height` で決まるので、`height` だけを変えても変わりません）。色と数の対応は図ごとに自動で決まるので、右の目盛りの数字も見て比べてください。

## 実例：道路標識の「勾配 10 %」

坂道の道路標識に、「10 %」と書かれたものがあります。これは、水平に $100\ \mathrm m$ 進むと $10\ \mathrm m$ 登る、という意味で、まさに**勾配の大きさ**です。地形の高さを $h(x,y)$ [m]、水平の距離を [m] で測れば、勾配の大きさ $|\nabla h|$ は「高さの変化 [m] ÷ 水平の距離 [m]」で、単位の付かない数になります。$|\nabla h|=0.1$ なら $10\ \%$ です。

ゆるやかな丘を決めて、いちばん急な所を探してみます。標高 $h(x,y)=300\,e^{-(x^2+y^2)/2}$ [m]（$x,y$ は km。頂上は原点で $300\ \mathrm m$）という模型です。

```python
def hill(x, y):
    # ゆるやかな丘の標高 [m]（x, y は km。頂上は原点で 300 m）
    return 300 * np.exp(-(x**2 + y**2) / 2)

hill_expr = 300 * sp.exp(-(sx**2 + sy**2) / 2)
grad_hill_km = sp.lambdify((sx, sy), [sp.diff(hill_expr, sx), sp.diff(hill_expr, sy)], "numpy")   # 単位は m/km

r_km = np.linspace(0, 3, 301)                        # 頂上から東へ測った距離 [km]
gx_m_per_km, _ = grad_hill_km(r_km, 0 * r_km)
slope_ratio = np.abs(gx_m_per_km) / 1000             # m/km を、m/m（単位なしの割合）にする

i = np.argmax(slope_ratio)
print(f"いちばん急なのは、頂上から {r_km[i]:.2f} km の所：勾配 {slope_ratio[i] * 100:.1f} %"
      f"（水平に対して約 {np.degrees(np.arctan(slope_ratio[i])):.1f} 度）")
print(f"頂上（0 km）の勾配：{slope_ratio[0] * 100:.1f} %、頂上から 2.5 km の勾配：{slope_ratio[250] * 100:.1f} %")
```

最も急な所は頂上から $1\ \mathrm{km}$ の所で、約 $18\ \%$（約 $10$ 度）です。車で登るには、かなりの坂です。頂上は平らで $0\ \%$、遠くもなだらかです。**勾配の大きさが場所で変わる**ことを、数で言えるようになりました。この丘は、後で使います。

## 位置エネルギーと力：力は、位置エネルギーの坂

勾配が役に立つ、物理の本題に入ります。教材2「力学」第1部 第10回「位置エネルギーとエネルギーの保存」では、位置エネルギー $U$ のグラフの傾きから、力が $F=-\dfrac{dU}{dx}$ で出ることを見ました。重力なら $U=mgy$ から $F=-mg$（下向き）、ばねなら $U=\tfrac12kx^2$ から $F=-kx$ でした。マイナスは、**力は位置エネルギーが下がる向き（下り坂の向き）**を向く、ということでした。

空間（平面や 3 次元）では、偏微分を並べて、同じことを 1 行で言えます。

$$
\vec F=-\nabla U=-\left(\frac{\partial U}{\partial x},\ \frac{\partial U}{\partial y},\ \frac{\partial U}{\partial z}\right)
$$

勾配 $\nabla U$ は「いちばん急な登りの向き」でした。マイナスを付けると、「いちばん急な下りの向き」です。**力は、位置エネルギーのいちばん急な下りの向きを向き、その大きさは坂の急さ $|\nabla U|$ に等しい**、と読めます。単位は $[\mathrm J/\mathrm m]=[\mathrm N]$ で、力の単位です。

（この教材では、教材2「力学」にそろえて、位置エネルギーを $U$ と書きます。電場と電位の関係でも同じ形で $\vec E=-\nabla V$（$V$ は電位）が出てきます。教材4「電磁気学」第1部 第7回「電位：電気の山と谷（電場はその坂）（数学：線積分と勾配）」で使います。）

SymPy で、3 つの例を確かめます。

```python
X3, Y3, Z3 = sp.symbols("X3 Y3 Z3", real=True)
m, g, k_spring, G_sym, M_sym = sp.symbols("m g k G M", positive=True)

def force_from_potential(U, coords):
    # 位置エネルギー U から、力 F = -∇U の各成分を返す
    return [sp.simplify(-sp.diff(U, c)) for c in coords]

# (1) 地面の近くの重力：U = m g z（z は上向きの高さ）
print("重力（地面の近く）    F =", force_from_potential(m * g * Z3, (X3, Y3, Z3)))

# (2) 平面上のばね（原点につなぐ、自然の長さ 0 のばね）：U = (1/2) k (x² + y²)
print("ばね                  F =", force_from_potential(k_spring * (X3**2 + Y3**2) / 2, (X3, Y3)))

# (3) 万有引力：U = -G M m / r（r は中心からの距離）
r_sym = sp.sqrt(X3**2 + Y3**2 + Z3**2)
F_universal = force_from_potential(-G_sym * M_sym * m / r_sym, (X3, Y3, Z3))
print("万有引力              F =", F_universal)
```

(1) は、$(0,0,-mg)$、つまり下向きに $mg$ です。(2) は $-k(x,y)$、原点に向かう向きで、原点からの距離に比例して強い、フックの法則です。(3) は、$-GMm\,(x,y,z)/r^3$。これは、第18回の重力の場に質量 $m$ を掛けたもの $m\vec g=-\dfrac{GMm}{r^2}\dfrac{\vec r}{r}$ と同じです。向きが中心に向かい、大きさが $\dfrac{GMm}{r^2}$ の逆二乗則が、位置エネルギー $U=-\dfrac{GMm}{r}$ の勾配から出てきました。

第18回の最後で、「重力の場も電場も、あるスカラー場の勾配から作れる」と予告しました。万有引力を質量 $m$ で割った重力の場は、$\vec g=-\nabla\Phi$、$\Phi=-\dfrac{GM}{r}$ [J/kg]（単位質量あたりの位置エネルギー）となります。地球のまわりで、$\Phi$ の等高線（**等ポテンシャル線**）と $\vec g$ を重ねて描きます。

```python
G = constants.G                    # 万有引力定数 [m^3/(kg s^2)]
M_earth = 5.97e24                  # 地球の質量 [kg]
R_earth = 6.371e6                  # 地球の平均の半径 [m]

def potential_per_mass(x, y):
    # 地球の中心を原点とした平面 (z = 0) 上の点 (x, y) [m] での Φ = -GM/r [J/kg]
    return -G * M_earth / np.hypot(x, y)

def gravity(x, y):
    # 重力の場 (gx, gy) [m/s^2]（第18回と同じ）
    r = np.hypot(x, y)
    return -G * M_earth * x / r**3, -G * M_earth * y / r**3

# 地表の点で、Φ の勾配を数値で出して、重力の場と比べる（x 方向に、地表のごく近くで）
dx = 1.0                                                       # 1 m 離れた 2 点で差をとる
dPhi_dx = (potential_per_mass(R_earth + dx, 0.0) - potential_per_mass(R_earth - dx, 0.0)) / (2 * dx)
print(f"地表で、-∂Φ/∂x = {-dPhi_dx:.4f} J/(kg m)、重力の場の x 成分 = {gravity(R_earth, 0.0)[0]:.4f} m/s^2")
print("（J/kg ÷ m = (N m/kg) ÷ m = N/kg = m/s^2 なので、単位も同じ）")

lim = 3.5 * R_earth
xg = np.linspace(-lim, lim, 400)
XG, YG = np.meshgrid(xg, xg)
PHI = potential_per_mass(XG, YG)

xq = np.linspace(-lim, lim, 12)                                # 偶数個にして、格子点が地球の中心に来ないようにする
XQ, YQ = np.meshgrid(xq, xq)
GXq, GYq = gravity(XQ, YQ)
mag = np.hypot(GXq, GYq)
out = np.hypot(XQ, YQ) > R_earth                               # 地球の外側の点だけ描く（内側では、この式は使えない）

fig, ax = plt.subplots(figsize=(6.4, 6))
ax.add_patch(plt.Circle((0, 0), R_earth / 1e6, color="lightsteelblue"))      # 地球（単位は 1000 km）
levels = -G * M_earth / (R_earth * np.array([1.0, 1.5, 2.0, 3.0, 5.0]))
cs = ax.contour(XG / 1e6, YG / 1e6, PHI, levels=np.sort(levels), colors="gray", linewidths=0.8)
ax.quiver(XQ[out] / 1e6, YQ[out] / 1e6, (GXq / mag)[out], (GYq / mag)[out], mag[out],
          angles="xy", pivot="mid", cmap="viridis")
ax.set_xlabel("x [1000 km]")
ax.set_ylabel("y [1000 km]")
ax.set_aspect("equal")
ax.set_title("等ポテンシャル線（灰色の円）と重力の場（矢印は向きだけ）")
plt.show()
```

等ポテンシャル線は、地球を中心とする同心円で、重力の矢印は、どれもそれに直角に、中心を向いています。地形の等高線と勾配の関係と、まったく同じ形です。違うのは、重力は**登りではなく下りの向き**を向くこと（マイナス）だけです。

位置エネルギーの差が、実際にどれくらいかも見ておきます。質量 $1\ \mathrm{kg}$ の物を、地表から、国際宇宙ステーションのおよその高度 $400\ \mathrm{km}$（第18回と同じ値）まで持ち上げるには、何 J 必要でしょうか。

```python
h_iss = 4.0e5                                                # [m]
delta_phi = potential_per_mass(R_earth + h_iss, 0.0) - potential_per_mass(R_earth, 0.0)
print(f"Φ の差（1 kg あたり）：{delta_phi / 1e6:.3f} MJ/kg")
print(f"g を一定（地表の値）とした m g h：{constants.g * h_iss / 1e6:.3f} MJ/kg")
```

$1\ \mathrm{kg}$ あたり約 $3.7\ \mathrm{MJ}$ です。地表の値の $g$ を一定として $mgh$ で計算すると約 $3.9\ \mathrm{MJ}$ で、約 $6\ \%$ 大きくなります。高さ $400\ \mathrm{km}$ では重力が弱くなっているからで（第18回）、$mgh$ は「地面のすぐ近く」だけの近似です。

### やってみよう

`h_iss` を $10\ \mathrm{m}$（`10.0`）にして、$\Phi$ の差と $mgh$ を比べましょう。ほとんど同じになる（どちらも約 $98\ \mathrm J/\mathrm{kg}$）ことを確かめてください。

## 線に沿って足す：線積分と仕事

後半に入ります。第8回「内積と外積」で、力が一定で直線に動くときの仕事 $W=\vec F\cdot\vec d$ を計算しました。教材2「力学」第1部 第9回「仕事と運動エネルギー（数学：内積と、積分で仕事を足し合わせる）」では、力が変わっても $x$ 軸上の動きなら $W=\int F\,dx$ と足せる、と見ました。ここでは、**平面や空間の中で、曲がった道**を動くときに広げます。

道が曲がっていても、一歩ずつの短い範囲では直線、力も一定とみなせます。道を $N$ 個の短い直線の一歩 $\Delta\vec r_i$ に切って、$i$ 番目の一歩での力 $\vec F_i$ との内積を足します。

$$
W\approx\sum_{i=1}^{N}\vec F_i\cdot\Delta\vec r_i
$$

一歩を限りなく短くした極限を

$$
W=\int_C\vec F\cdot d\vec r
$$

と書き、**線積分**といいます（$C$ は動く道）。道を、数 $t$（時刻でも、角度でもよい）で表した位置 $\vec r(t)$（$t_0\le t\le t_1$）で言うと、$d\vec r=\dfrac{d\vec r}{dt}dt$ なので、$W=\displaystyle\int_{t_0}^{t_1}\vec F(\vec r(t))\cdot\frac{d\vec r}{dt}\,dt$ という、ふつうの 1 変数の積分になります。

コードでは、道を細かく区切って、各区間の真ん中の力と変位の内積を足します。

```python
def line_integral(field, path, t0, t1, n=1000):
    # 道 path(t) = (x(t), y(t)) の、t0 から t1 までの線積分 ∫ F・dr を、n 個の区間に分けて足し合わせる
    # field(x, y) は (Fx, Fy) を返す。各区間の真ん中の点での力と、その区間の変位の内積を足す
    t = np.linspace(t0, t1, n + 1)
    px, py = path(t)
    dx, dy = np.diff(px), np.diff(py)                       # 各区間の変位
    mid_x, mid_y = (px[:-1] + px[1:]) / 2, (py[:-1] + py[1:]) / 2    # 各区間の真ん中の点
    fx, fy = field(mid_x, mid_y)
    return np.sum(fx * dx + fy * dy)

def polyline_work(field, corners, n=1000):
    # 折れ線（点 corners を順につなぐ）に沿った線積分
    total = 0.0
    for (xa_, ya_), (xb_, yb_) in zip(corners[:-1], corners[1:]):
        straight = lambda t, xa_=xa_, ya_=ya_, xb_=xb_, yb_=yb_: (xa_ + (xb_ - xa_) * t, ya_ + (yb_ - ya_) * t)
        total += line_integral(field, straight, 0.0, 1.0, n)
    return total
```

まず、第8回で計算した、ひもで台車を引く仕事（$50\ \mathrm N$ で水平から $30$ 度上向き、水平に $10\ \mathrm m$ 進む。約 $433\ \mathrm J$）を、この関数で出してみます。力は一定ですが、道は直線と半円の 2 通りにします。

```python
def constant_force(x, y):
    # 場所によらない一定の力（50 N、水平から 30 度上向き）[N]
    angle = np.radians(30.0)
    return 50.0 * np.cos(angle) * np.ones_like(x), 50.0 * np.sin(angle) * np.ones_like(x)

straight_path = lambda t: (10.0 * t, 0.0 * t)                            # (0, 0) から (10, 0) まで直線
half_circle = lambda t: (5.0 - 5.0 * np.cos(t), 5.0 * np.sin(t))         # 同じ 2 点を結ぶ半円（半径 5 m、t は 0 から π）

print(f"直線の道：{line_integral(constant_force, straight_path, 0.0, 1.0):.3f} J")
print(f"半円の道：{line_integral(constant_force, half_circle, 0.0, np.pi):.3f} J")
```

どちらも約 $433.013\ \mathrm J$ です。第8回の答えと合っているうえ、**半円の道でも同じ**です。半円は直線の約 1.6 倍の長さの遠回りなのに、仕事は直線のときと変わりません。一定の力では、仕事は始点と終点の変位だけで決まるからです（$\sum\vec F\cdot\Delta\vec r=\vec F\cdot\sum\Delta\vec r=\vec F\cdot\vec d$）。

次に、力が場所で変わる例です。原点につないだばねの力 $\vec F=-k(x,y)$（$k=50\ \mathrm{N/m}$）の中を、$(2,0)\ \mathrm m$ から $(0,1)\ \mathrm m$ まで、渦巻き状に動かします（$n=1000$ の細かい刻みで計算します）。

```python
k = 50.0                                         # ばね定数 [N/m]

def spring_force(x, y):
    # 原点につないだばね（自然の長さ 0）の力 [N]
    return -k * x, -k * y

def spiral(t):
    # (2, 0) から (0, 1) へ。原点のまわりを 90° 回りながら、中心からの距離が 2 m から 1 m に縮む渦巻き
    radius = 2.0 - (2.0 / np.pi) * t
    return radius * np.cos(t), radius * np.sin(t)

exact = -0.5 * k * (1.0**2 - 2.0**2)             # 後で説明する答え：-(U(B) - U(A))、U = k r²/2
W = line_integral(spring_force, spiral, 0.0, np.pi / 2, 1000)
print(f"渦巻きに沿った仕事：{W:.4f} J、後で出す答え：{exact:.4f} J")
```

約 $75\ \mathrm J$ になりました。この答えが「後で説明する答え」と合う理由は、すぐ次の節で説明します。刻み $n$ による答えの変わり方は、もう少し先の、回る場の例で確かめます。

## 道によらない仕事：保存力

さて、線積分の答えは、一般には**道によって変わる**はずです。同じ 2 点を結んでも、遠回りなら力を受けながら動く道のりが違うので、仕事が違っても不思議ではありません。ところが、先の一定の力の例では、直線でも半円でも同じでした。ばねの力でも、同じになるのでしょうか。調べます。

重力（地面の近く）で、質量 $2\ \mathrm{kg}$ の物を、$A=(0,0)$ から $B=(6,4)\ \mathrm m$ まで動かします（$x$ は水平、$y$ は上向き）。3 つの道で、重力のする仕事を比べます。

```python
mass = 2.0                                        # 質量 [kg]

def gravity_force(x, y):
    # 地面の近くの重力 (0, -m g) [N]。y は上向き
    return 0.0 * x, -mass * constants.g * np.ones_like(x)

A, B = (0.0, 0.0), (6.0, 4.0)

route_straight = lambda t: (6.0 * t, 4.0 * t)                                       # まっすぐ
route_wavy = lambda t: (6.0 * t, 4.0 * t + 2.0 * np.sin(2 * np.pi * t))            # 波うちながら（始点と終点は同じ）

W1 = line_integral(gravity_force, route_straight, 0.0, 1.0)
W2 = polyline_work(gravity_force, [A, (0.0, 4.0), B])         # 先に真上へ 4 m、それから水平に 6 m
W3 = line_integral(gravity_force, route_wavy, 0.0, 1.0)

print(f"まっすぐ        ：{W1:.3f} J")
print(f"上、それから横  ：{W2:.3f} J")
print(f"波うつ道        ：{W3:.3f} J")
print(f"-m g (y_B - y_A) = {-mass * constants.g * (B[1] - A[1]):.3f} J")
```

3 つとも同じで、$-mg\,(y_B-y_A)\approx-78.5\ \mathrm J$ です。波うつ道は途中で高さが行き来するのに、結果はそれに影響されません。教材2「力学」第1部 第10回で、重力のする仕事が高さの差だけで決まると見たのと同じ話を、2 次元の道で確かめたことになります。

道によらない力を**保存力**といいます（教材2「力学」第1部 第10回で習いました）。保存力には、次の 2 つが同じことだ、という性質があります。

- どの 2 点を結ぶ道でも、仕事が道によらない（始点と終点だけで決まる）
- 一周してもとの点に戻る道（閉じた道）では、仕事が $0$

$A$ から $B$ へ道 $C_1$ で行き、別の道 $C_2$ で $A$ へ戻る一周を考えます。道を逆向きにたどると仕事の符号が変わるので、一周の仕事は $W(C_1)-W(C_2)$ です。道によらなければ $W(C_1)=W(C_2)$ なので一周で $0$、逆に、どんな一周でも $0$ なら $W(C_1)=W(C_2)$ です。（同じ道を行って同じ道を戻るだけなら、どんな力でも $0$ になるので、それでは確かめになりません。）

### なぜ道によらないのか：勾配の線積分

保存力は、位置エネルギー $U$ から $\vec F=-\nabla U$ と作れる力でした。このとき、仕事が道によらないことは、**第14回の全微分と、積分の基本（微分して積分すると、もとに戻る）**から言えます。道 $\vec r(t)$ に沿って、位置エネルギーの変わり方を見ます。第14回の全微分 $dU=\dfrac{\partial U}{\partial x}dx+\dfrac{\partial U}{\partial y}dy$ を、その間の $t$ の変化 $dt$ で割ると（この形を**連鎖律**といいます）

$$
\frac{dU(\vec r(t))}{dt}=\frac{\partial U}{\partial x}\frac{dx}{dt}+\frac{\partial U}{\partial y}\frac{dy}{dt}=\nabla U\cdot\frac{d\vec r}{dt}
$$

です。したがって、$\vec F=-\nabla U$ のときの仕事は

$$
W=\int_{t_0}^{t_1}\vec F\cdot\frac{d\vec r}{dt}\,dt=-\int_{t_0}^{t_1}\frac{dU(\vec r(t))}{dt}\,dt=-\bigl[U(B)-U(A)\bigr]
$$

となります。途中の道の形は、どこにも残りません。残るのは、終点と始点の位置エネルギーだけです。これは、教材2「力学」第1部 第10回で決めた「$U(B)-U(A)=-W_{A\to B}$」を、2 次元・3 次元に広げて、**$\vec F=-\nabla U$ から実際に導いた**ことになります。

ばねの力でも確かめます。位置エネルギー $U=\tfrac12k(x^2+y^2)$ なので、先のばねの渦巻き（$A=(2,0)$ から $B=(0,1)$）では $W=-\bigl[U(B)-U(A)\bigr]=-\tfrac12\cdot50\cdot(1-4)=+75\ \mathrm J$ のはずです（上のコードの「後で出す答え」はこれです）。ほかの道でも、同じ値になるでしょうか。一周の道（閉じた道）の仕事も調べます。

```python
A_s, B_s = (2.0, 0.0), (0.0, 1.0)
W_spiral = line_integral(spring_force, spiral, 0.0, np.pi / 2, 2000)
W_line = polyline_work(spring_force, [A_s, B_s], 2000)
W_far = polyline_work(spring_force, [A_s, (2.0, 3.0), (-1.0, 3.0), B_s], 2000)     # 遠回りの折れ線
print(f"渦巻き      ：{W_spiral:.4f} J")
print(f"直線        ：{W_line:.4f} J")
print(f"遠回りの折れ線：{W_far:.4f} J")

circle = lambda t: (3.0 * np.cos(t), 3.0 * np.sin(t))                 # 原点を中心とする半径 3 m の円（一周）
print(f"ばねの力で、半径 3 m の円を一周する仕事：{line_integral(spring_force, circle, 0.0, 2 * np.pi, 2000):.2e} J")
print(f"重力で、同じ円を一周する仕事：{line_integral(gravity_force, circle, 0.0, 2 * np.pi, 2000):.2e} J")
```

3 つの道で $75\ \mathrm J$ に合い、円を一周する仕事は、ほぼ $0$ です（$10^{-14}$ くらいの小さな値は、計算の丸めの誤差です）。

## 道による場合：渦のある場と、摩擦

では、仕事が道で変わる力は、あるのでしょうか。2 つの例を見ます。

**例 1：回る場**。第18回で描いた、原点のまわりを反時計回りに回る場を、力の場と考えます。

$$
\vec F(x,y)=c\,(-y,\ x),\qquad c=1\ \mathrm{N/m}
$$

（$x,y$ は m の数値。点 $(1,0)$ では $(0,1)\ \mathrm N$ で、$+y$ 向きの力です。）たとえば、水の渦が物体を押す力が、こんな形をしていたら、と考えてみてください。$(1,0)$ から $(0,1)$ へ行く 2 つの道、直線と、原点を中心とする円弧を比べます。

```python
c_swirl = 1.0                                      # [N/m]

def swirl_force(x, y):
    # 原点のまわりを反時計回りに回る力の場 [N]
    return -c_swirl * y, c_swirl * x

line_path = lambda t: (1.0 - t, t)                                   # (1, 0) から (0, 1) へ直線
arc_path = lambda t: (np.cos(t), np.sin(t))                          # 同じ 2 点を結ぶ、半径 1 m の円弧（反時計回り）

W_line = line_integral(swirl_force, line_path, 0.0, 1.0)
W_arc = line_integral(swirl_force, arc_path, 0.0, np.pi / 2)
print(f"直線の道：{W_line:.4f} J")
print(f"円弧の道：{W_arc:.4f} J（π/2 = {np.pi / 2:.4f}）")

# 一周すると
for radius in [1.0, 2.0]:
    ccw = lambda t, r=radius: (r * np.cos(t), r * np.sin(t))              # 反時計回り
    cw = lambda t, r=radius: (r * np.cos(-t), r * np.sin(-t))             # 時計回り
    print(f"半径 {radius:.0f} m の円を 一周：反時計回り {line_integral(swirl_force, ccw, 0.0, 2 * np.pi, 4000):+.3f} J、"
          f"時計回り {line_integral(swirl_force, cw, 0.0, 2 * np.pi, 4000):+.3f} J")

# 刻み n を変えると、円弧の答え（π/2 = 1.5708 J）にどう近づくか
for n in [1, 2, 4, 10, 100, 1000]:
    W = line_integral(swirl_force, arc_path, 0.0, np.pi / 2, n)
    print(f"n = {n:5d}：W = {W:.5f} J   (π/2 との差 {W - np.pi / 2:+.2e})")
```

同じ 2 点を結ぶのに、直線は $1\ \mathrm J$、円弧は $\pi/2\approx1.571\ \mathrm J$ と、**道で答えが変わりました**。最後の表は、円弧の道を $n$ 本の短い直線で近似したときの答えです。$n=1$（円弧を 1 本の直線で置きかえる）は、直線の答えと同じ $1\ \mathrm J$ ですが、$n$ を増やすと、$\pi/2$ に近づきます（$n$ を 10 倍にすると差は約 $100$ 分の 1）。刻みを細かくすれば、極限の値（線積分）に近づく、という道すじを確かめられました。

一周すると $0$ になりません。半径 $R$ の円の上では、力はいつも円に沿った向きで、大きさは $cR$ です。道のりは $2\pi R$ なので、反時計回りの仕事は $cR\times2\pi R=2\pi R^2\,c$（半径 $1\ \mathrm m$ で約 $6.28\ \mathrm J$、$2\ \mathrm m$ で約 $25.1\ \mathrm J$）、時計回りなら符号が逆です。

回る場は、一周するたびに仕事をもらえる（逆向きに回ると、仕事を奪われる）力で、こういう場からは位置エネルギーが作れません（$\vec F=-\nabla U$ と書けるなら、一周で $0$ のはずだからです）。物理で、こういう力が出てくる代表例が、時間とともに変わる磁場が作る電場（電磁誘導。教材4「電磁気学」第2部 第16回「磁場が変わると電流が流れる（電磁誘導）」）です。

**例 2：摩擦**。教材2「力学」第1部 第10回「位置エネルギーとエネルギーの保存」で見たとおり、動摩擦力は動く向きと逆向きに、一定の大きさ $f$ で働くので、仕事は $-f\times$（動いた道のりの長さ）です。摩擦は、場所だけでは決まらず**動く向きで決まる**ので、厳密には「場」ではありませんが、道に沿って $\vec F\cdot d\vec r$ を足す、という線積分の形は同じです。

```python
f_friction = 5.0                                    # 動摩擦力の大きさ [N]

def friction_work(points):
    # 折れ線の道（点を順につなぐ）に沿って動くとき、摩擦のする仕事 [J]。動く向きと逆向きに一定の大きさ f
    pts = np.array(points, dtype=float)
    steps = np.diff(pts, axis=0)
    return -f_friction * np.sum(np.hypot(steps[:, 0], steps[:, 1]))

print(f"(0, 0) から (6, 4) へ、まっすぐ    ：{friction_work([(0, 0), (6, 4)]):.2f} J")
print(f"(0, 0) から (6, 4) へ、直角に曲がって：{friction_work([(0, 0), (0, 4), (6, 4)]):.2f} J")
print(f"(0, 0) から (6, 4) へ、回り道   ：{friction_work([(0, 0), (-3, 2), (0, 8), (6, 4)]):.2f} J")
```

道が長いほど、摩擦のする仕事は大きなマイナスです（箱を押す人から見れば、長く押すほど損です）。**一周して戻っても、摩擦の仕事は $0$ ではなく、負のまま**です。だから摩擦には位置エネルギーが決められません。

### 見分け方：偏微分の「ずれ」

線積分を実際に何度も計算しなくても、場の式を見ただけで、保存力かどうかを見分ける目安があります。$\vec F=-\nabla U$ と書ける場だとします。成分は $F_x=-\dfrac{\partial U}{\partial x}$、$F_y=-\dfrac{\partial U}{\partial y}$ です。ここで第14回で習った「偏微分は順番を入れかえても同じ」を使うと、

$$
\frac{\partial F_x}{\partial y}=-\frac{\partial^2U}{\partial y\,\partial x}=-\frac{\partial^2U}{\partial x\,\partial y}=\frac{\partial F_y}{\partial x}
$$

が成り立ちます。つまり、**保存力（勾配から作れる力）なら、$\dfrac{\partial F_y}{\partial x}-\dfrac{\partial F_x}{\partial y}=0$** です。この「ずれ」が $0$ でない場は、保存力ではありません。SymPy で調べます。

```python
fields = {
    "地面の近くの重力 (0, -m g)": (sp.Integer(0), -m * g),
    "ばね -k(x, y)":              (-k_spring * X3, -k_spring * Y3),
    "回る場 c(-y, x)":            (-sp.Symbol("c") * Y3, sp.Symbol("c") * X3),
    "ずれる場 (y, 0)":            (Y3, sp.Integer(0)),
    "場 (y, x)":                  (Y3, X3),
}
for name, (Fx, Fy) in fields.items():
    mismatch = sp.simplify(sp.diff(Fy, X3) - sp.diff(Fx, Y3))
    print(f"{name:26s}：∂Fy/∂x − ∂Fx/∂y = {mismatch}")
```

重力・ばね・場 $(y,x)$ では $0$ で、保存力の可能性があります（実際、$(y,x)$ は $U=-xy$ の勾配のマイナスで作れます）。回る場は $2c$ で、保存力ではありません。この「ずれ」は、**第20回「湧き出しと渦（発散と回転）と、面を貫く量（面積分）」で習う「回転」**（平面の場では、その $z$ 成分）です。ここでは「$0$ でなければ保存力ではない」という使い方だけにとどめます。

注意が 2 つあります。1 つ目は、ずれが $0$ なら**必ず**保存力だ、とは限らないことです。穴のあいた範囲など、場の置かれた範囲によっては、ずれが $0$ でも保存力にならない例があります。この件は、第20回と第21回「ガウスの定理とストークスの定理」で、「回転」の意味がはっきりしてからもう一度見ます。2 つ目は、ここで見たのは「場所だけで決まる力」の見分け方だということです（摩擦は、場所だけでは決まらないので、この見分け方では扱えません）。

### やってみよう

「ずれる場 $(y,0)$」で、$(0,0)$ から $(1,1)$ へ、(a) 先に水平に $1\ \mathrm m$、それから真上へ $1\ \mathrm m$ と、(b) 先に真上へ $1\ \mathrm m$、それから水平に $1\ \mathrm m$ の 2 つの道の仕事を、`polyline_work` で出して比べましょう。確かに道で違いますか。

## 実例：丘を登る重力の仕事

勾配と線積分が両方出てくる例を、1 つやってみます。さっきの丘 $h(x,y)=300\,e^{-(x^2+y^2)/2}$ [m]（$x,y$ は km）を、質量 $60\ \mathrm{kg}$ の人が、地図の上の点 $A=(-2,\,-0.5)\ \mathrm{km}$ から $B=(0.3,\,0.2)\ \mathrm{km}$ まで歩いて登ります。

地図の上で、ごく小さな一歩 $d\vec r=(dx,\,dy)$ をすると、標高は $dh=\nabla h\cdot d\vec r$ だけ変わります（勾配の意味そのものです）。高さが $dh$ 変わるとき、重力（下向きに $mg$）のする仕事は $-mg\,dh$ ですから、道に沿って足せば

$$
W_{\text{重力}}=-mg\int_C\nabla h\cdot d\vec r
$$

です。勾配の線積分は、位置エネルギーのときと同じ理由で、$h(B)-h(A)$ になるはずです。確かめます。

```python
person = 60.0                                          # 質量 [kg]
A_map = np.array([-2.0, -0.5])                         # 出発点の地図上の位置 [km]
B_map = np.array([0.3, 0.2])                           # 到着点 [km]
d_vec = B_map - A_map
normal = np.array([-d_vec[1], d_vec[0]]) / np.hypot(*d_vec)      # 道の向きに直角な単位ベクトル

def grad_hill(x, y):
    # 丘の勾配 (∂h/∂x, ∂h/∂y)。x, y は km、単位は m/km
    return grad_hill_km(x, y)

def route(shift):
    # A から B へ。shift [km] だけ、道の真ん中でふくらませる（shift = 0 なら直線）
    return lambda t: (A_map[0] + d_vec[0] * t + shift * np.sin(np.pi * t) * normal[0],
                      A_map[1] + d_vec[1] * t + shift * np.sin(np.pi * t) * normal[1])

print(f"標高：A {hill(*A_map):.1f} m、B {hill(*B_map):.1f} m、差 {hill(*B_map) - hill(*A_map):.1f} m")
for shift in [0.0, 1.5, -1.5]:
    path = route(shift)
    px, py = path(np.linspace(0, 1, 2001))
    length = np.sum(np.hypot(np.diff(px), np.diff(py)))                   # 道のりの長さ [km]
    dh_total = line_integral(grad_hill, path, 0.0, 1.0, 2000)            # ∫∇h・dr（単位は m）
    work = -person * constants.g * dh_total                              # 重力のする仕事 [J]
    print(f"ふくらみ {shift:+.1f} km：道のり {length:.2f} km、∫∇h・dr = {dh_total:.2f} m、重力の仕事 {work / 1e3:.1f} kJ")
```

道のりは $2.4\ \mathrm{km}$ から約 $4.0\ \mathrm{km}$ まで違うのに、$\int\nabla h\cdot d\vec r$ は、どれも約 $245.3\ \mathrm m$、つまり標高差に一致します。重力のする仕事は約 $-144\ \mathrm{kJ}$ で、道によりません。ただし、これは**重力のする仕事**の話です。長い道を歩けば、足を動かす時間も長くなり、体はその分疲れます。体が使うエネルギーは、重力のする仕事とは別の話で、道によって変わるのが普通です。

### やってみよう

`shift` に $3.0$ を加えて、さらに大きく遠回りしても、$\int\nabla h\cdot d\vec r$ が変わらないことを確かめましょう。また、$B$ を、丘を越えた反対側の $B=(2.5,\ 0.5)\ \mathrm{km}$ にしたら、重力の仕事の符号はどうなるでしょうか（$B$ の標高は、$A$ より低くなります）。

## 例題

### 問1：部屋の気温の勾配（値を変えるだけ）

第18回の、ストーブ（$(0,0)$）と窓（$x=5\ \mathrm m$）のある部屋の気温（模型）

$$
T(x,y)=16+8\,e^{-(x^2+y^2)/2}-4\,e^{-(5-x)}\quad[^\circ\mathrm C]
$$

について、ソファ $(3,\,2)\ \mathrm m$ での勾配 $\nabla T$ を、SymPy で求めてください。

1. 勾配の向きと大きさ（単位は ℃/m）を出し、「ソファから見て、どちらへ進むといちばん早く暖かくなるか」をことばで答える
2. ソファから、勾配の向きに $0.1\ \mathrm m$ 進んだときの気温の変化を、$\nabla T\cdot\Delta\vec r$ の予想と、$T$ の差の計算で比べる

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを 1 つだけください。SymPy で 2 変数の関数の偏微分を求めて、lambdify で数値の関数にして、点の値を出す流れを教えてください」

### 問2：どちらが保存力？（コードを少し変える）

力 $\vec F_1=(y,\ x)$ と $\vec F_2=(-y,\ x)$ について、$(0,0)$ から $(2,1)\ \mathrm m$ まで、(a) 直線 $\ (2t,\ t)$、(b) 放物線 $\ (2t,\ t^2)$ に沿った仕事を、この回の `line_integral` で比べてください。どちらの力が道によらず、どちらが道による力か、数値で答えてください。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを 1 つだけください。力を (Fx, Fy) を返す関数と、道を t の関数として書いて、同じ線積分の関数に 2 通りの道を渡して比べる書き方を教えてください」

### 問3：位置エネルギーから力を出す（自分で考えて書く）

平面上の物体が、位置エネルギー $U(x,y)=U_0\left[(x^2-1)^2+y^2\right]$（$U_0=10\ \mathrm J$、$x,y$ は m）の中にあるとします（谷が 2 つ、$x=\pm1$ にある形です）。

1. $\vec F=-\nabla U$ を SymPy で求める
2. $\vec F=\vec 0$ になる点を、SymPy の `sp.solve` で探す（力が $0$ の点は、つり合いの点です）
3. $U$ の等高線と、$\vec F$ の流線を重ねて描き、各つり合いの点が谷底か、峠かを、図から読む

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを 1 つだけください。SymPy で 2 つの偏微分を同時に 0 にする点を探す方法と、見つかった点が谷底か峠かを見分ける考え方を教えてください」

### 問4：回る場を一周する仕事（自分で考えて書く）

回る場 $\vec F=(-y,\ x)\ \mathrm N$（$c=1\ \mathrm{N/m}$）を、反時計回りに一周します。

1. 原点を中心とする半径 $3\ \mathrm m$ の円を一周するときの仕事を出し、$2\pi R^2$ と比べる
2. 頂点が $(-1,-1)$、$(1,-1)$、$(1,1)$、$(-1,1)$ の正方形を、この順（反時計回り）に一周する仕事を、`polyline_work` で出す
3. 円と正方形で、それぞれ「囲まれた面積」を出して、仕事との比を取る。どちらも同じ比になることに気づいたら、その値をことばで説明する

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを 1 つだけください。折れ線の道の頂点を順に並べて、最後に最初の頂点に戻る形で、折れ線の線積分を求めるには、どう書けばよいですか」

## この回のポイント

- スカラー場 $f$ の**勾配** $\nabla f=(\partial f/\partial x,\ \partial f/\partial y)$ は、「いちばん急な登りの向き」を向き、大きさがその急さ（道路標識の「勾配 10 %」の $0.1$）。進む向きごとの坂の急さは $\nabla f\cdot\vec u$ で、勾配の向きで最大になり、**等高線に直角**の向きでは $0$
- 保存力は、位置エネルギー $U$ から $\vec F=-\nabla U$ で出る（力は、位置エネルギーのいちばん急な下りの向き）。重力・ばねの力・万有引力で、SymPy で確かめた
- 力が場所で変わり、道が曲がっていても、仕事は**線積分** $W=\int_C\vec F\cdot d\vec r$（道を細かく区切って $\vec F\cdot\Delta\vec r$ を足す）。刻みを細かくすると、答えは極限の値に近づく
- $\vec F=-\nabla U$ なら、仕事は $-[U(B)-U(A)]$ で**道によらず**、一周すると $0$（連鎖律と積分の基本から）。回る場や摩擦は、道で答えが変わり、一周しても $0$ にならないので、位置エネルギーを決められない。場の式で $\partial F_y/\partial x-\partial F_x/\partial y\ne0$ なら、保存力でない（この量が第20回の「回転」）

## 解答

### 問1の解答

```python
sx, sy = sp.symbols("sx sy", real=True)
T_expr = 16 + 8 * sp.exp(-(sx**2 + sy**2) / 2) - 4 * sp.exp(-(5 - sx))
grad_T = sp.lambdify((sx, sy), [sp.diff(T_expr, sx), sp.diff(T_expr, sy)], "numpy")
T_num = sp.lambdify((sx, sy), T_expr, "numpy")

gTx, gTy = grad_T(3.0, 2.0)
size = np.hypot(gTx, gTy)
print(f"∇T = ({gTx:.4f}, {gTy:.4f}) ℃/m、大きさ {size:.4f} ℃/m、向き {np.degrees(np.arctan2(gTy, gTx)):.1f}°")

step = 0.1
u = np.array([gTx, gTy]) / size
predicted = size * step                                        # ∇T・Δr = |∇T| × 距離（勾配の向きに進むので）
actual = T_num(3.0 + step * u[0], 2.0 + step * u[1]) - T_num(3.0, 2.0)
print(f"予想 {predicted:.5f} ℃、実際 {actual:.5f} ℃")
```

勾配は約 $(-0.577,\,-0.024)\ ^\circ\mathrm C/\mathrm m$ で、大きさは約 $0.58\ ^\circ\mathrm C/\mathrm m$、向きは西（$-x$）、つまりストーブのある側です。ソファでは、窓（東の壁）に近づくほど冷たくなるので、いちばん早く暖かくなるのは窓から遠ざかる向きです。窓のすぐそば（$x=4.8$）で同じことをすると、勾配の大きさは $3\ ^\circ\mathrm C/\mathrm m$ ほどに大きくなります。$0.1\ \mathrm m$ 進んだときの変化は、予想が約 $0.0578\ ^\circ\mathrm C$、実際が約 $0.0557\ ^\circ\mathrm C$ で、約 $4\ \%$ の差です。勾配は、その点のごく近くだけで成り立つ値で、$0.1\ \mathrm m$ 進む間に勾配そのものが少し変わるためです（もっと短い距離にすると差は縮みます）。

### 問2の解答

```python
def field_1(x, y):
    return y, x                    # F1 = (y, x)

def field_2(x, y):
    return -y, x                   # F2 = (-y, x)

straight_p = lambda t: (2.0 * t, t)
parabola_p = lambda t: (2.0 * t, t**2)

for name, field in [("F1 = (y, x)", field_1), ("F2 = (-y, x)", field_2)]:
    Wa = line_integral(field, straight_p, 0.0, 1.0, 2000)
    Wb = line_integral(field, parabola_p, 0.0, 1.0, 2000)
    print(f"{name:12s}：直線 {Wa:+.4f} J、放物線 {Wb:+.4f} J")
```

$\vec F_1=(y,x)$ は、直線でも放物線でも $+2\ \mathrm J$ で、道によりません（$U=-xy$ から作れる保存力で、$W=-[U(B)-U(A)]=xy|_B=2\ \mathrm J$）。$\vec F_2=(-y,x)$ は、直線が $0\ \mathrm J$、放物線は約 $+0.667\ \mathrm J$ と違い、道による力です（回る場）。

### 問3の解答

```python
sx, sy = sp.symbols("sx sy", real=True)
U0 = 10.0
U_expr = U0 * ((sx**2 - 1)**2 + sy**2)

Fx = -sp.diff(U_expr, sx)
Fy = -sp.diff(U_expr, sy)
print("F = (", sp.expand(Fx), ",", sp.expand(Fy), ")")
print("つり合いの点：", sp.solve([Fx, Fy], [sx, sy], dict=True))

U_num = sp.lambdify((sx, sy), U_expr, "numpy")
F_num = sp.lambdify((sx, sy), [Fx, Fy], "numpy")

xs = np.linspace(-2, 2, 200)
ys = np.linspace(-1.5, 1.5, 150)
XS, YS = np.meshgrid(xs, ys)
FXS, FYS = F_num(XS, YS)

fig, ax = plt.subplots(figsize=(7, 5))
cs = ax.contour(XS, YS, U_num(XS, YS), levels=np.arange(2, 60, 4), colors="gray", linewidths=0.8)
ax.clabel(cs, fmt="%d J", fontsize=8)
ax.streamplot(XS, YS, FXS, FYS, color="tab:blue", linewidth=1, density=1.3)
ax.plot([-1, 1], [0, 0], "go", markersize=8, label="谷底（つり合い、安定）")
ax.plot([0], [0], "rx", markersize=10, label="峠（つり合い、不安定）")
ax.set_xlabel("x [m]")
ax.set_ylabel("y [m]")
ax.set_aspect("equal")
ax.legend(loc="upper right")
ax.set_title("2 つの谷のある位置エネルギー（灰色の線）と、力の流線（青）")
plt.show()
```

$\vec F=\bigl(-40x(x^2-1),\ -20y\bigr)$ で、$\vec F=\vec 0$ になるのは $(0,0)$、$(1,0)$、$(-1,0)$ の 3 点です。$(\pm1,0)$ は、まわりがすべて高い谷底で、そこから少しずれると、力は谷底に引き戻す向きを向きます（つり合いは安定）。$(0,0)$ は、$x$ の向きには谷底へ向かって下る（$U=U_0$ が $x=0$ の高さ、$x=\pm1$ で $0$）が、$y$ の向きには登る峠で、少しずれると $x$ 方向へ谷のほうへ転がり落ちるので、不安定なつり合いです。流線は、峠のあたりで谷底へ向かって分かれています。

### 問4の解答

```python
circle_r3 = lambda t: (3.0 * np.cos(t), 3.0 * np.sin(t))
W_circle = line_integral(swirl_force, circle_r3, 0.0, 2 * np.pi, 4000)
print(f"半径 3 m の円：{W_circle:.4f} J、2πR² = {2 * np.pi * 3.0**2:.4f}")

square = [(-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)]
W_square = polyline_work(swirl_force, square, 2000)
print(f"1 辺 2 m の正方形：{W_square:.4f} J")

area_circle = np.pi * 3.0**2
area_square = 2.0 * 2.0
print(f"仕事 ÷ 囲まれた面積：円 {W_circle / area_circle:.4f}、正方形 {W_square / area_square:.4f}")
```

円は約 $56.55\ \mathrm J$（$2\pi R^2$ と一致）、正方形は $8\ \mathrm J$ です。仕事を囲まれた面積で割ると、どちらも $2$ になります。つまり、この回る場を一周する仕事は、**囲んだ面積の 2 倍**（$c=1\ \mathrm{N/m}$ のとき、単位は J）で、道の形にはよりません。この「2」は、さっき SymPy で出した「ずれ」$\partial F_y/\partial x-\partial F_x/\partial y=2c$ と同じ数です。一周の線積分を、中の面での「ずれ」の足し合わせに言いかえられる、という関係で、第20回で「回転」を決めたあと、第21回「ガウスの定理とストークスの定理」で正確に述べます。

次の回：第20回「湧き出しと渦（発散と回転）と、面を貫く量（面積分）」
