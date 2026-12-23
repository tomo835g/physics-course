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

# 教材4「電磁気学」第2部 第20回　数学：湧き出しと渦（発散と回転）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/4_electromagnetism/part2/20_div_curl.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

## この回でできるようになること

- 小さな箱から出ていく流束を体積で割ったものとして**発散** $\nabla\cdot\vec F$ を、小さな輪をまわる線積分を面積で割ったものとして**回転** $\nabla\times\vec F$ を説明し、偏微分の式を導いて、SymPy と数値（格子の上の差分）で計算できる
- 矢印の図を見て、湧き出し・吸い込み・渦があるかを読み、ガウスの発散定理とストークスの定理（大きな面・道の積分 ＝ 中の小さな発散・回転の合計）を、SymPy と数値で確かめられる
- 点電荷の電場は原点の外で発散 $0$、まっすぐな電流の磁場は導線の外で回転 $0$、一様な電流の中では回転が $\mu_0\vec J$ になることを計算し、次の第21回で使う形を見通せる

## 先に済ませておく回

第5回「数学：面を貫く量を足す（流束と面積分）」（流束 $\int\vec F\cdot d\vec A$、閉じた面は外向き）、第7回「電位：電気の山と谷（電場はその坂）（数学：線積分と勾配）」（線積分 $\int\vec F\cdot d\vec l$、勾配 $\nabla V$、偏微分）、第14回「電流のまわりを一周して磁場を求める（アンペールの法則）」（右ねじの向きの約束、太い導線の中の磁場）、第19回「電場が変わっても磁場ができる（変位電流）と、マクスウェル方程式（積分の形）」（4つの式）。

この回の数学は、この回の中で急ぎ足で教えます（もっとくわしく知りたい人は、教材1 第20回「湧き出しと渦（発散と回転）と、面を貫く量（面積分）」と、教材1 第21回「ガウスの定理とストークスの定理」）。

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

eps0 = const.epsilon_0                 # 真空の誘電率 [F/m]
mu0 = const.mu_0                       # 真空の透磁率 [T m/A]
k = 1 / (4 * np.pi * eps0)             # クーロンの法則の比例定数 [N m^2/C^2]

x, y, z = sp.symbols("x y z", real=True)   # SymPy で使う座標の記号（この回の最後まで、この名前のまま使う）
```

## 問い：大きな面や道の式を、各点の式にできるか

第19回「電場が変わっても磁場ができる（変位電流）と、マクスウェル方程式（積分の形）」で、電場と磁場の4つの式がそろいました。どれも、**閉じた面**から出ていく流束（$\oint\vec E\cdot d\vec A$ など）か、**閉じた道**を一周する線積分（$\oint\vec B\cdot d\vec l$ など）についての式です。面や道は大きくても小さくてもよく、形も自由でした。

便利ですが、困ることもあります。たとえば、ある1点のまわりで場がどうなっているかを知りたいとき、「どの面を選べばよいか」から考えないといけません。電磁波のように、空間のあらゆる場所で場が少しずつ変わっていくものを扱うには、**各点で成り立つ式**のほうが向いています。

そこで、面や道を、ある点のまわりで小さく縮めることを考えます。縮めると、流束も一周の値も $0$ に近づいてしまうので、それぞれ体積や面積で割ります。こうして出てくるのが、この回で学ぶ2つの量です。

- **発散**：その点から、どれだけ湧き出しているか（小さな箱から出ていく流束 ÷ 箱の体積）
- **回転**：その点のまわりに、どれだけ渦を巻いているか（小さな輪を一周した線積分 ÷ 輪の面積）

お風呂の水の流れで言えば、蛇口の出口は湧き出し、排水口は吸い込み（負の湧き出し）、排水口のまわりでぐるぐる回る流れは渦です。この回では、まず水の流れのような「流れの場」で2つの量を作り、最後に電場と磁場に使います。

## 偏微分の復習（急ぎ足）

発散も回転も、**偏微分**で書けます。第7回でも使いましたが、もう一度だけ確かめます。変数が2つ以上ある関数 $T(x,y)$ で、$y$ を定数とみなして $x$ だけで微分したものが、$x$ についての偏微分 $\dfrac{\partial T}{\partial x}$ です（$\partial$ は「ラウンド」や「デル」と読みます）。「$y$ を変えずに、$x$ の向きにだけ少し動いたときの変わり方」です（例：$T=x^2y$ なら $\partial T/\partial x=2xy$、$\partial T/\partial y=x^2$。くわしくは教材1 第14回「変数が2つ以上の関数と偏微分」）。

数値で偏微分を近似するときは、第7回でも使った、少し前と少し後ろの値の差を使う**中心差分**

$$\frac{\partial T}{\partial x}\approx\frac{T(x+h,\ y)-T(x-h,\ y)}{2h}$$

が便利です。刻み $h$ を小さくすると、ずれは $h^2$ に比例して小さくなります（$h$ を $1/10$ にすると、ずれは約 $1/100$）。この回の後半の「格子の上で、差分で発散と回転を計算する」で、これを確かめます。

## 発散：小さな箱から出ていく流束

第5回の「閉じた面：入る量と出る量の差し引き」で、上ほど速い風 $\vec v=(0,\ 0,\ v_0(1+z/R))$ では、球面から出ていく流束が正になり、小さな箱で考えると「どこでも、1秒あたり体積 × $v_0/R$ の空気が湧いている」と読めました。この「1点あたりの湧き出しの割合」を、一般の場 $\vec F=(F_x,\ F_y,\ F_z)$ で式にします。

点 $(x,y,z)$ に、辺が $\Delta x$、$\Delta y$、$\Delta z$ の小さな直方体の箱を置きます（座標軸に平行。点は箱の角）。外向きの法線で、出ていく流束を面ごとに数えます。

- $x$ に垂直な2つの面（面積 $\Delta y\,\Delta z$）：右の面（$x+\Delta x$ の所）では法線が $+x$ 向きなので、流束は $F_x(x+\Delta x,\ y,\ z)\,\Delta y\,\Delta z$。左の面（$x$ の所）では法線が $-x$ 向きなので、$-F_x(x,\ y,\ z)\,\Delta y\,\Delta z$
- 合わせると $\bigl[F_x(x+\Delta x,\ y,\ z)-F_x(x,\ y,\ z)\bigr]\Delta y\,\Delta z$。箱が小さければ、かっこの中は「$x$ の向きに $\Delta x$ 動いたときの $F_x$ の変化」で、$\dfrac{\partial F_x}{\partial x}\Delta x$ で近似できる（微分の定義そのもの）。よって、この2面の流束は $\dfrac{\partial F_x}{\partial x}\,\Delta x\,\Delta y\,\Delta z$
- $y$ に垂直な2面、$z$ に垂直な2面も同じで、$\dfrac{\partial F_y}{\partial y}\,\Delta V$、$\dfrac{\partial F_z}{\partial z}\,\Delta V$（$\Delta V=\Delta x\,\Delta y\,\Delta z$ は箱の体積）

面の上では場所によって $\vec F$ が少しずつ違いますが、箱が小さければ、その違いの影響は箱を小さくすると上の項より速く $0$ に近づきます（ここは結果だけ使います）。6つの面を足して、体積で割ると

$$\frac{\text{箱から出ていく流束}}{\Delta V}\ \longrightarrow\ \frac{\partial F_x}{\partial x}+\frac{\partial F_y}{\partial y}+\frac{\partial F_z}{\partial z}\qquad(\text{箱を小さくしていくと})$$

となります。この右辺を、$\vec F$ の**発散**（はっさん）と呼び、$\nabla\cdot\vec F$ または $\operatorname{div}\vec F$（ダイバージェンス）と書きます。

$$\boxed{\ \nabla\cdot\vec F=\frac{\partial F_x}{\partial x}+\frac{\partial F_y}{\partial y}+\frac{\partial F_z}{\partial z}\ }$$

$\nabla=\left(\dfrac{\partial}{\partial x},\ \dfrac{\partial}{\partial y},\ \dfrac{\partial}{\partial z}\right)$ を「偏微分を並べたベクトルのようなもの」とみなして、$\vec F$ との内積の形に並べた、という書き方です（第7回の勾配 $\nabla V$ と同じ $\nabla$ です）。発散はベクトルではなく、**1つの数**（スカラー）で、場所ごとに値が決まります。正ならその点は湧き出し口、負なら吸い込み口、$0$ なら入った分だけ出ていく所です。

単位を確かめます。$\vec F$ が流れの速さ [$\mathrm{m/s}$] なら、流束は [$\mathrm{m^3/s}$]、体積で割ると [$1/\mathrm s$] です。右辺も $\mathrm{(m/s)/m}=1/\mathrm s$ で、そろっています。「$1\ \mathrm{m^3}$ あたり、1秒に何 $\mathrm{m^3}$ 湧くか」という意味です。第5回の風なら、$\partial v_z/\partial z=v_0/R$ で、さきほどの読み方と一致します。

数値で確かめます。場 $\vec F=(x^2y,\ yz^2,\ xz)$（計算のための作った場です）で、点 $(1,1,1)$ を中心とする一辺 $a$ の立方体を考え、6つの面の流束を中点の和で足して、体積 $a^3$ で割ります。式では $\nabla\cdot\vec F=2xy+z^2+x$ なので、点 $(1,1,1)$ では $4$ です。

```python
def F_demo(X, Y, Z):
    """作った場 F = (x^2 y, y z^2, x z)。X, Y, Z は同じ形の配列"""
    return np.array([X**2 * Y, Y * Z**2, X * Z])


def box_flux(F, center, a, n=20):
    """中心 center、一辺 a の立方体（辺は座標軸に平行）から外向きに出ていく流束。
    各面を n × n の小さな正方形に分け、その中心での F・n を足す（中点の和）"""
    cx, cy, cz = center
    s = (np.arange(n) + 0.5) / n * a - a / 2          # 面の上の小さな正方形の中心（中心からのずれ）
    U, V = np.meshgrid(s, s, indexing="ij")
    dA = (a / n) ** 2
    total = 0.0
    for sign in (+1, -1):                             # +1 は右・奥・上の面、-1 は左・手前・下の面
        total += sign * F(cx + sign * a / 2 + 0 * U, cy + U, cz + V)[0].sum() * dA   # x に垂直な面
        total += sign * F(cx + U, cy + sign * a / 2 + 0 * U, cz + V)[1].sum() * dA   # y に垂直な面
        total += sign * F(cx + U, cy + V, cz + sign * a / 2 + 0 * U)[2].sum() * dA   # z に垂直な面
    return total


def div(F):
    """ベクトル場 F = [Fx, Fy, Fz]（SymPy の式）の発散"""
    return sp.simplify(sp.diff(F[0], x) + sp.diff(F[1], y) + sp.diff(F[2], z))


F3 = [x**2 * y, y * z**2, x * z]
div_F3 = div(F3)
print("式：∇·F =", div_F3, "、点 (1, 1, 1) で", div_F3.subs({x: 1, y: 1, z: 1}))
for a in [1.0, 0.3, 0.1, 0.03]:
    ratio = box_flux(F_demo, (1.0, 1.0, 1.0), a) / a**3
    print(f"一辺 a = {a:4.2f}：流束 ÷ 体積 = {ratio:.6f}（4 とのずれ {ratio - 4:+.1e}）")
```

箱が大きいとき（$a=1$）は $4$ から少しずれますが、$a$ を小さくすると $4$ に近づきます。ずれは $a$ を $1/10$ にすると $1/100$ になり、$a^2$ に比例して小さくなっています（この場では、ずれはほぼ $a^2/12$ です）。偏微分の式で計算した発散は、「小さな箱から出ていく流束 ÷ 体積」の、箱を小さくしたときの値になっています。

### やってみよう

`box_flux` の中心を $(0,0,0)$ や $(-1,\ 1,\ 2)$ に変えて、流束 ÷ 体積が、`div_F3` に同じ点を入れた値に近づくかを確かめましょう。発散が負になる点（吸い込みの点）も探してみましょう（式 $2xy+z^2+x$ が負になる点です）。

## 矢印の図で、湧き出しと吸い込みを見る

平面の上の流れ（$F_z=0$ で、$z$ によらない場）なら、発散は $\nabla\cdot\vec F=\dfrac{\partial F_x}{\partial x}+\dfrac{\partial F_y}{\partial y}$ です。矢印の図（**quiver**、矢筒という意味で、矢を並べた図）で、4つの場を見比べます。ここでは $\vec F$ を水の流れの速さ [$\mathrm{m/s}$]、$x$、$y$ を [$\mathrm m$] と思って読みます。

- $\vec F=(x,\ y)$：中心から外へ広がる流れ。$\nabla\cdot\vec F=1+1=2\ \mathrm{s^{-1}}$
- $\vec F=(-x,\ -y)$：中心へ集まる流れ。$\nabla\cdot\vec F=-2\ \mathrm{s^{-1}}$
- $\vec F=(1,\ 0.5)$：一様な流れ。$\nabla\cdot\vec F=0$
- $\vec F=(x,\ -y)$：$x$ の向きには広がり、$y$ の向きには縮む流れ。$\nabla\cdot\vec F=1-1=0$

```python
g = np.linspace(-2, 2, 11)
X, Y = np.meshgrid(g, g)
fields = [
    ("F = (x, y)\n発散 = 2 1/s", X, Y),
    ("F = (−x, −y)\n発散 = −2 1/s", -X, -Y),
    ("F = (1, 0.5)\n発散 = 0", np.ones_like(X), 0.5 * np.ones_like(X)),
    ("F = (x, −y)\n発散 = 0", X, -Y),
]
fig, axes = plt.subplots(1, 4, figsize=(15, 4))
for ax, (title, U, V) in zip(axes, fields):
    ax.quiver(X, Y, U, V, color="tab:blue", pivot="mid")
    ax.set_title(title)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_aspect("equal")
plt.tight_layout()
plt.show()
```

1枚目と2枚目は、見たとおり湧き出しと吸い込みです。気をつけたいのは、1枚目の流れでは、湧き出しが原点だけにあるのではなく、**どこでも同じ割合 $2\ \mathrm{s^{-1}}$ で湧いている**ことです。どの点のまわりに小さな箱を置いても、外へ出る側の面のほうが、入る側の面より速く流れているからです（外ほど速い）。

4枚目は、矢印が右と左へ広がっているので湧き出しに見えるかもしれませんが、上と下から同じだけ入ってきているので、差し引き $0$ です。発散は「広がって見えるか」ではなく、「小さな箱の出入りの差し引き」で決まります。

場所によって発散が変わる場も見てみます。$\vec F=(x,\ y)\,e^{-(x^2+y^2)}$（中心から外向きで、遠くでは弱まる流れ）の発散を SymPy で求め、色で表して、矢印と重ねます。

```python
F_bump = [x * sp.exp(-(x**2 + y**2)), y * sp.exp(-(x**2 + y**2)), 0]
div_bump = div(F_bump)
print("∇·F =", sp.factor(div_bump))

div_num = sp.lambdify((x, y), div_bump, "numpy")   # SymPy の式を、数の配列を入れて計算できる関数にする
gf = np.linspace(-2, 2, 201)
XF, YF = np.meshgrid(gf, gf)
D = div_num(XF, YF)

fig, ax = plt.subplots(figsize=(5.5, 4.5))
m = np.abs(D).max()
cf = ax.contourf(XF, YF, D, levels=21, cmap="RdBu_r", vmin=-m, vmax=m)
fig.colorbar(cf, ax=ax, label="発散 [1/s]（赤：湧き出し、青：吸い込み）")
Xq, Yq = np.meshgrid(np.linspace(-2, 2, 15), np.linspace(-2, 2, 15))
Uq = Xq * np.exp(-(Xq**2 + Yq**2))
Vq = Yq * np.exp(-(Xq**2 + Yq**2))
ax.quiver(Xq, Yq, Uq, Vq, pivot="mid")
ax.add_patch(plt.Circle((0, 0), 1.0, fill=False, linestyle="--", color="k"))
ax.set_xlabel("x [m]")
ax.set_ylabel("y [m]")
ax.set_aspect("equal")
ax.set_title("F = (x, y) exp(−(x²+y²)) の発散")
plt.show()
```

発散は $2(1-x^2-y^2)\,e^{-(x^2+y^2)}$ で、半径 $1\ \mathrm m$ の円（点線）の内側で正、外側で負です。中心を囲む半径 $r$ の円から出ていく水の量は「速さ × 円周」$=r\,e^{-r^2}\times2\pi r$ で、これは $r=1\ \mathrm m$ まで増え（中で湧いた水が加わる）、その外では減ります（水が吸い込まれて減る）。矢印の長さ（速さ）がいちばん大きいのは $r\approx0.7\ \mathrm m$ ですが、外へ行くほど円周が長くなる分も数えるので、符号が変わるのは $r=1\ \mathrm m$ です。どちらの場所でも矢印は外向きですが、発散の符号は違います。発散が見ているのは矢印の向きではなく、**小さな箱に入る量と出る量の差し引き**です。

### やってみよう

`F_bump` を $\vec F=(x,\ y)\,e^{-(x^2+y^2)/4}$ に変えて（矢印の図のほうも同じように直し、図の範囲を $-4$ から $4$ に広げて）、発散の符号が変わる円の半径が何 $\mathrm m$ になるかを、図と式で確かめましょう。

## ガウスの発散定理：箱を積み上げる

大きな立体 $V$ を、小さな箱にすきまなく分けたとします。それぞれの箱について、「出ていく流束 ≈ 発散 × 箱の体積」です。これを全部の箱について足すと、何が起きるでしょうか。

となり合う2つの箱は、1つの面を共有しています。その面を通る流れは、片方の箱から見れば「出ていく」、もう片方から見れば「入ってくる」で、外向きの法線が逆向きなので、流束は符号が逆で同じ大きさです。足すと打ち消し合います。打ち消し合わずに残るのは、**となりの箱がない面**、つまり立体 $V$ の表面 $S$ の上の面だけです。したがって

$$\boxed{\ \oint_S\vec F\cdot d\vec A=\int_V\nabla\cdot\vec F\ dV\ }$$

が成り立ちます。左辺は表面 $S$ から外向きに出ていく流束（第5回の面積分）、右辺は中の各点の湧き出しを体積で足したもの（第4回「広がった電荷が作る電場（数学：面や立体で足し合わせる（重積分））」の3重積分）です。これを**ガウスの発散定理**（または単にガウスの定理）といいます。「表面から出ていく量は、中で湧いた量の合計」という、当たり前に聞こえることを式にしたものです。

ここでの説明は筋道で、きちんとした証明（箱を限りなく小さくしたときに、誤差が本当に $0$ になること）は結果だけ使います。大事な条件が1つあります。**立体の中のどこでも、$\vec F$ がなめらか（偏微分ができて、その値が飛ばない）** ことです。中に、場が無限大になる点があると、そのままでは使えません（後で、点電荷の電場で見ます）。

SymPy で確かめます。さきほどの場 $\vec F=(x^2y,\ yz^2,\ xz)$ と、一辺 $1$ の立方体 $0\le x,y,z\le1$ を使います。左辺は6つの面の面積分で、たとえば $x=1$ の面（法線 $+x$）と $x=0$ の面（法線 $-x$）を合わせると、$\int\!\!\int\bigl[F_x(1,y,z)-F_x(0,y,z)\bigr]\,dy\,dz$ です。

```python
# 左辺：6つの面から外向きに出ていく流束（向かい合う2面ずつまとめる）
surface = (
    sp.integrate(F3[0].subs(x, 1) - F3[0].subs(x, 0), (y, 0, 1), (z, 0, 1))
    + sp.integrate(F3[1].subs(y, 1) - F3[1].subs(y, 0), (x, 0, 1), (z, 0, 1))
    + sp.integrate(F3[2].subs(z, 1) - F3[2].subs(z, 0), (x, 0, 1), (y, 0, 1))
)
# 右辺：発散を立方体の中で3重積分
volume = sp.integrate(div(F3), (x, 0, 1), (y, 0, 1), (z, 0, 1))
print("表面の流束      ∮F·dA =", surface)
print("発散の体積積分 ∫∇·F dV =", volume)

# 第5回の上ほど速い風 v = (0, 0, v0 (1 + z/R)) と、半径 R の球
v0_s, R_s = sp.symbols("v_0 R", positive=True)
wind = [0, 0, v0_s * (1 + z / R_s)]
print("風の発散：", div(wind), "→ 球の体積を掛けると", div(wind) * sp.Rational(4, 3) * sp.pi * R_s**3)
print(f"R = 1 m、v0 = 3 m/s なら {float(4 / 3 * np.pi * 1.0**2 * 3.0):.4f} m^3/s")
```

立方体では、両辺とも $4/3$ で一致します。第5回の風では、発散は $v_0/R$ でどこでも同じなので、体積積分は $\dfrac{v_0}{R}\times\dfrac43\pi R^3=\dfrac43\pi R^2v_0\approx12.57\ \mathrm{m^3/s}$ となり、第5回で `dblquad` を使って球面の面積分から出した値と同じです。面積分（2重積分）を計算する代わりに、中の発散の体積積分を計算してもよい、ということです。どちらが楽かは場合によります。

### やってみよう

立方体の大きさを $0\le x,y,z\le2$ に変えて、左辺と右辺を計算し直しましょう（`subs(x, 1)` を `subs(x, 2)` に、積分の範囲を `(y, 0, 2)` などに変えます）。両方が同じ値になるはずです。

## 回転：小さな輪をまわる線積分

次は渦です。第7回の「数学：線積分（道筋に沿って足す）」で、渦の場 $\vec F=(-y,\ x)$ では、線積分が道筋で変わることを見ました。閉じた道を一周した線積分 $\oint\vec F\cdot d\vec l$ を、流れの場では**循環**（じゅんかん）と呼びます。一周してもとに戻る間に、流れに沿って進んだ分の合計です。

発散と同じように、小さな輪で考えます。$xy$ 平面の中の点 $(x,y)$ に、辺が $\Delta x$、$\Delta y$ の小さな長方形を置き、**反時計回り**（$z$ 軸の上から見て）に一周します。この向きは、右手の指を回る向きに曲げると親指が $+z$ を向く向きで、第14回の右ねじの約束と同じです。

- 下の辺（$+x$ 向きに進む）：$F_x(x,\ y)\,\Delta x$
- 右の辺（$+y$ 向きに進む）：$F_y(x+\Delta x,\ y)\,\Delta y$
- 上の辺（$-x$ 向きに進む）：$-F_x(x,\ y+\Delta y)\,\Delta x$
- 左の辺（$-y$ 向きに進む）：$-F_y(x,\ y)\,\Delta y$

右と左を合わせると $\bigl[F_y(x+\Delta x,\ y)-F_y(x,\ y)\bigr]\Delta y\approx\dfrac{\partial F_y}{\partial x}\Delta x\,\Delta y$、上と下を合わせると $-\bigl[F_x(x,\ y+\Delta y)-F_x(x,\ y)\bigr]\Delta x\approx-\dfrac{\partial F_x}{\partial y}\Delta x\,\Delta y$ です。面積 $\Delta x\,\Delta y$ で割ると

$$\frac{\text{輪を一周した線積分}}{\text{輪の面積}}\ \longrightarrow\ \frac{\partial F_y}{\partial x}-\frac{\partial F_x}{\partial y}\qquad(\text{輪を小さくしていくと})$$

です。$\partial F_y/\partial x$ は「右へ行くほど上向きの流れが強い」、$-\partial F_x/\partial y$ は「上へ行くほど右向きの流れが弱い（下ほど右向きが強い）」で、どちらも反時計回りに回す効き目です。

$yz$ 平面、$zx$ 平面の小さな輪でも同じことができます（$x\to y\to z\to x$ と文字を順に送るだけ）。3つをまとめて1つのベクトルにしたものが、$\vec F$ の**回転**（かいてん）で、$\nabla\times\vec F$ または $\operatorname{rot}\vec F$（ローテーション。英語の本では $\operatorname{curl}\vec F$）と書きます。

$$\boxed{\ \nabla\times\vec F=\left(\frac{\partial F_z}{\partial y}-\frac{\partial F_y}{\partial z},\ \ \frac{\partial F_x}{\partial z}-\frac{\partial F_z}{\partial x},\ \ \frac{\partial F_y}{\partial x}-\frac{\partial F_x}{\partial y}\right)\ }$$

$\nabla$ と $\vec F$ の外積（教材1 第8回「内積と外積」）と同じ形に並んでいるので、この書き方をします。$z$ 成分が、$xy$ 平面の中の輪（法線が $+z$）の「一周 ÷ 面積」です。

回転は**向きを持つ量（ベクトル）**です。向きは渦の軸の向きで、渦の回る向きに右手の指を曲げたときの親指の向きです。大きさは、その軸に垂直な小さな輪での「一周 ÷ 面積」です。輪を傾けて、法線が $\hat n$ の向きになるように置くと、「一周 ÷ 面積」は $(\nabla\times\vec F)\cdot\hat n$ になります（傾いた小さな輪を、$xy$・$yz$・$zx$ 平面の小さな輪の組み合わせとみなすと出ます。ここは結果だけ使います）。輪を渦の軸に垂直に置いたとき一番大きく、軸に平行に置くと $0$ です。

単位は、$\vec F$ が流れの速さ [$\mathrm{m/s}$] なら [$1/\mathrm s$] です。実は、回転の大きさは、その場所の流れに浮かべた小さな粒（または小さな水車）が回る**角速度の2倍**になっています。たとえば、角速度 $\omega$ で丸ごと回る円盤の上の速さは $\vec v=(-\omega y,\ \omega x,\ 0)$ で、回転は $(0,\ 0,\ 2\omega)$ です。

数値で確かめます。場 $\vec F=(-x^2y,\ xy^2)$ では、回転の $z$ 成分は $\dfrac{\partial(xy^2)}{\partial x}-\dfrac{\partial(-x^2y)}{\partial y}=y^2+x^2$ で、点 $(1,\ 0.5)$ では $1.25$ です。この点を中心とする正方形を一周して、面積で割ります。

```python
def loop_circulation(F, center, a, n=200):
    """xy 平面の中の、中心 center、一辺 a の正方形を、反時計回りに一周する線積分 ∮F·dl。
    各辺を n 個に分け、区間の中点での F を使う。F(X, Y) は (Fx, Fy) を返す"""
    cx, cy = center
    s = (np.arange(n) + 0.5) / n * a - a / 2      # 辺の上の区間の中点（中心からのずれ）
    ds = a / n
    zero = 0 * s
    bottom = F(cx + s, cy - a / 2 + zero)[0].sum() * ds     # 下の辺：+x 向き
    right = F(cx + a / 2 + zero, cy + s)[1].sum() * ds      # 右の辺：+y 向き
    top = -F(cx + s, cy + a / 2 + zero)[0].sum() * ds       # 上の辺：-x 向き
    left = -F(cx - a / 2 + zero, cy + s)[1].sum() * ds      # 左の辺：-y 向き
    return bottom + right + top + left


def curl(F):
    """ベクトル場 F = [Fx, Fy, Fz]（SymPy の式）の回転"""
    return [sp.simplify(sp.diff(F[2], y) - sp.diff(F[1], z)),
            sp.simplify(sp.diff(F[0], z) - sp.diff(F[2], x)),
            sp.simplify(sp.diff(F[1], x) - sp.diff(F[0], y))]


F2 = [-x**2 * y, x * y**2, 0]
print("式：∇×F =", curl(F2), "、点 (1, 0.5) で z 成分 =", curl(F2)[2].subs({x: 1, y: 0.5}))

F2_num = lambda X, Y: (-X**2 * Y, X * Y**2)
for a in [1.0, 0.3, 0.1, 0.03]:
    ratio = loop_circulation(F2_num, (1.0, 0.5), a) / a**2
    print(f"一辺 a = {a:4.2f}：一周 ÷ 面積 = {ratio:.6f}（1.25 とのずれ {ratio - 1.25:+.1e}）")
```

正方形を小さくすると $1.25$ に近づきます（この場では、正方形の大きさによるずれが $a^2/6$ ちょうどになり、やはり $a^2$ に比例します）。偏微分の式で書いた回転の $z$ 成分は、「小さな輪を一周した線積分 ÷ 面積」の、輪を小さくしたときの値です。

### やってみよう

`loop_circulation` で、円盤のように回る流れ `lambda X, Y: (-omega * Y, omega * X)`（`omega = 0.5` などと決めておく）の「一周 ÷ 面積」を、中心をいろいろな点に変えて計算しましょう。どこでも $2\omega$ になるでしょうか。

## 渦のある場・無い場

回転は、見た目と食い違うことがあります。3つの流れを並べます。

- **円盤のような回転** $\vec F=(-y,\ x)$：中心のまわりを回る。回転の $z$ 成分は $2\ \mathrm{s^{-1}}$（どこでも）
- **ずれる流れ** $\vec F=(y,\ 0)$：どの矢印もまっすぐ横向きだが、上ほど右へ速く、下ほど左へ速い。回転の $z$ 成分は $-1\ \mathrm{s^{-1}}$
- **中心だけの渦** $\vec F=\dfrac{(-y,\ x)}{x^2+y^2}$：中心のまわりを回り、中心から離れるほど遅い（速さは $1/r$）。回転は、中心以外では $0$

```python
fields2 = [
    ("円盤のような回転 (−y, x)\n回転の z 成分 = 2 1/s", -Y, X),
    ("ずれる流れ (y, 0)\n回転の z 成分 = −1 1/s", Y, np.zeros_like(X)),
    ("中心だけの渦 (−y, x)/(x²+y²)\n回転の z 成分 = 0（中心以外）", -Y / (X**2 + Y**2 + 1e-12), X / (X**2 + Y**2 + 1e-12)),
]
fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
for ax, (title, U, V) in zip(axes, fields2):
    speed = np.hypot(U, V)
    ok = speed < 2    # 中心のそば（速さが大きすぎる所）の矢印は描かない
    ax.quiver(X[ok], Y[ok], U[ok], V[ok], color="tab:red", pivot="mid")
    ax.set_title(title)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_aspect("equal")
plt.tight_layout()
plt.show()

print("SymPy で確かめる")
print("円盤のような回転：", curl([-y, x, 0]))
print("ずれる流れ      ：", curl([y, 0, 0]))
print("中心だけの渦    ：", curl([-y / (x**2 + y**2), x / (x**2 + y**2), 0]))
```

小さな水車を浮かべたと思って読みます。

- 円盤のような回転では、水車は流れに運ばれて中心のまわりを回りながら、自分自身も反時計回りに回ります（回転は $+z$ 向き）
- ずれる流れでは、矢印はまっすぐなのに、水車の上側は右へ、下側は左へ押されるので、時計回りに回ります（回転は $-z$ 向き）。川の流れで、岸に近いほど遅い所に浮かべた葉っぱがくるくる回るのはこれです
- 中心だけの渦では、矢印は中心のまわりを回っているのに、中心以外のどこに置いた水車も（向きを変えずに運ばれるだけで）回りません。流れは中心に近いほど速いので、水車の中心に近い側が強く押され、時計回りに回そうとします（ずれる流れと同じ効き目）。いっぽう、流れの向きが中心のまわりに曲がっていることは、反時計回りに回そうとします（円盤のような回転と同じ効き目）。速さが $1/r$ で弱まるときは、この2つがちょうど打ち消し合います

3つ目の場の一周の値を、数値で見ておきます。

```python
vortex = lambda X, Y: (-Y / (X**2 + Y**2), X / (X**2 + Y**2))
print(f"中心 (0, 0)、一辺 1 m（中心を囲む）  ：一周 = {loop_circulation(vortex, (0.0, 0.0), 1.0):.5f}")
print(f"中心 (0, 0)、一辺 3 m（中心を囲む）  ：一周 = {loop_circulation(vortex, (0.0, 0.0), 3.0):.5f}")
print(f"中心 (1.5, 0)、一辺 1 m（中心を囲まない）：一周 = {loop_circulation(vortex, (1.5, 0.0), 1.0):.5f}")
print(f"2π = {2 * np.pi:.5f}")
```

中心を囲む輪では、大きさによらず一周の値が $2\pi\ \mathrm{m^2/s}$ です。囲まない輪では $0$ です。中心以外では回転が $0$ なのに、中心を囲むと一周が $0$ にならない。回転が「中心の1点だけ」に集まっている、と読めます。この形は、後の「電場と磁場で見る」で、まっすぐな電流の磁場として、もう一度出てきます。

### やってみよう

ずれる流れを $\vec F=(y^2,\ 0)$ に変えると、回転の $z$ 成分は場所によってどう変わるでしょうか。`curl([y**2, 0, 0])` で求め、$y>0$ と $y<0$ で、浮かべた水車が逆向きに回ることを、言葉でも説明してみましょう。

## ストークスの定理：輪をつなぎ合わせる

発散定理と同じ考え方を、回転でも使います。閉じた道 $C$ をふちにする面 $S$ を、小さな輪にすきまなく分けます（網の目のように）。どの輪も同じ向き（面の法線の向きに右ねじ）に回るとすると、となり合う2つの輪が共有する辺は、片方では行きの向き、もう片方では帰りの向きに通るので、線積分が打ち消し合います。残るのは、となりの輪がない辺、つまり外側のふち $C$ だけです。一方、それぞれの小さな輪の一周は「回転 · 法線 × 面積」なので

$$\boxed{\ \oint_C\vec F\cdot d\vec l=\int_S(\nabla\times\vec F)\cdot d\vec A\ }$$

が成り立ちます。これを**ストークスの定理**といいます。「ふちを一周する量は、張った面の上の小さな渦の合計」です。道の向きと面の法線の向きは、右ねじの関係にします（第14回、第19回と同じ約束）。証明は筋道だけで、条件は発散定理と同じく、**面 $S$ の上のどこでも $\vec F$ がなめらか**なことです。面はふち $C$ さえ同じなら、平らでも、ふくらんだ袋のようでもかまいません。

第7回の渦の場 $\vec F=(-y,\ x)$ では、点 $(1,0)$ から $(-1,0)$ への線積分が、上の半円で $+\pi$、下の半円で $-\pi$ でした。上の半円で行って、下の半円を逆にたどって戻ると、反時計回りの円を一周したことになり、一周の値は $\pi-(-\pi)=2\pi$ です。ストークスの定理の右辺は、回転 $2$ × 円の面積 $\pi$ $=2\pi$ で、ぴったり合います。

もう1つ、場所によって回転が変わる場 $\vec F=(-y^3,\ x^3,\ 0)$ と、半径 $1$ の円で、SymPy で両辺を計算します。左辺は円を $(\cos t,\ \sin t)$ で表して $\int_0^{2\pi}\vec F\cdot\dfrac{d\vec r}{dt}\,dt$（第7回の線積分の式）、右辺は円の中を極座標（$x=r\cos\theta$、$y=r\sin\theta$、面素 $r\,dr\,d\theta$）で積分します。

```python
t = sp.symbols("t", real=True)
r_, th = sp.symbols("r theta", nonnegative=True)

Fs = [-y**3, x**3, 0]
xc, yc = sp.cos(t), sp.sin(t)                  # 半径 1 の円（反時計回り）
on_circle = {x: xc, y: yc}
line = sp.integrate(Fs[0].subs(on_circle) * sp.diff(xc, t) + Fs[1].subs(on_circle) * sp.diff(yc, t), (t, 0, 2 * sp.pi))

curl_z = curl(Fs)[2]                           # 法線は +z（反時計回りに右ねじ）
print("回転の z 成分 =", curl_z)
polar = {x: r_ * sp.cos(th), y: r_ * sp.sin(th)}
surface_s = sp.integrate(sp.simplify(curl_z.subs(polar)) * r_, (r_, 0, 1), (th, 0, 2 * sp.pi))
print("一周の線積分    ∮F·dl     =", sp.simplify(line))
print("回転の面積分 ∫(∇×F)·dA =", surface_s)
```

両辺とも $3\pi/2$ です。回転 $3(x^2+y^2)$ は円の外側ほど大きいので、面積分では外側の寄与が大きくなっています。

### やってみよう

円の半径を $1$ から $2$ に変えて（左辺は `xc, yc = 2 * sp.cos(t), 2 * sp.sin(t)`、右辺は `(r_, 0, 2)`）、両辺が一致するかを確かめましょう。半径を2倍にすると、値は何倍になるでしょうか。

## 勾配の回転は 0、回転の発散は 0

発散・回転・勾配のあいだには、どんな関数でも成り立つ関係が2つあります。

- **勾配の回転は 0**：$\nabla\times(\nabla f)=\vec 0$
- **回転の発散は 0**：$\nabla\cdot(\nabla\times\vec F)=0$

どちらも、成分を書いて展開すると、$\dfrac{\partial^2 f}{\partial x\,\partial y}-\dfrac{\partial^2 f}{\partial y\,\partial x}$ のような「微分する順番だけが違う2つの項の差」になり、なめらかな関数では順番を入れかえても同じなので $0$ になります（順番を入れかえてよいことは、結果だけ使います）。SymPy で、中身を決めない関数 $f(x,y,z)$、$F_x(x,y,z)$ などを使って確かめます。

```python
def grad(f):
    """スカラー場 f（SymPy の式）の勾配"""
    return [sp.diff(f, v) for v in (x, y, z)]

f = sp.Function("f")(x, y, z)                                       # 中身を決めない関数
Fgen = [sp.Function(name)(x, y, z) for name in ("F_x", "F_y", "F_z")]

print("勾配の回転 ∇×(∇f)   =", curl(grad(f)))
print("回転の発散 ∇·(∇×F) =", div(curl(Fgen)))
print("例：∇×F の x 成分 =", curl(Fgen)[0])
```

どちらも $0$ になりました。物理での意味は次のとおりです。

- 勾配の回転が $0$：第7回で、静電場は $\vec E=-\nabla V$（電位の勾配）なので、回転は $0$。ストークスの定理を使えば、どの閉じた道でも $\oint\vec E\cdot d\vec l=0$（静電気力は保存力）。第7回で数値で確かめたことの、各点の言い方です。逆に、第7回の渦の場 $(-y,\ x)$ は回転が $0$ でないので、どんな $V$ の勾配にもなれません
- 回転の発散が $0$：ある場が別の場の回転で書けるなら、その場には湧き出しがない。磁場には湧き出しがない（第19回の $\oint\vec B\cdot d\vec A=0$）ことと関係していて、第21回で使います

### やってみよう

$f=xyz$ の勾配 `grad(x*y*z)` を求め、その回転が $0$ になることを `curl` で確かめましょう。逆に、第7回の場 $(y,\ x,\ 0)$ は回転が $0$ です。勾配が $(y,\ x,\ 0)$ になる $f$ を、第7回の中に探してみましょう。

## 電場と磁場で見る

ここまでの道具を、電場と磁場に使います。

### 点電荷の電場：原点の外では発散 0

点電荷 $q$ の電場は $\vec E=kq\,\dfrac{\vec r}{r^3}=kq\,\dfrac{(x,\ y,\ z)}{(x^2+y^2+z^2)^{3/2}}$ です（第3回「電場：電荷のまわりの空間に力の場がある」）。矢印は四方に広がっているので湧き出しに見えますが、発散を計算してみます。比べるために、半径 $a$ の球に電荷 $Q$ が一様に広がっているときの、球の中の電場 $\vec E=kQ\,\vec r/a^3$（第6回「ガウスの法則」の「球対称：一様に帯電した球」）の発散も求めます。

```python
q_s, a_s, Q_s, eps_s = sp.symbols("q a Q varepsilon_0", positive=True)
k_s = 1 / (4 * sp.pi * eps_s)
r3 = (x**2 + y**2 + z**2) ** sp.Rational(3, 2)

E_point = [k_s * q_s * x / r3, k_s * q_s * y / r3, k_s * q_s * z / r3]
print("点電荷の電場：発散 =", div(E_point), "、回転 =", curl(E_point))

E_ball_in = [k_s * Q_s * x / a_s**3, k_s * Q_s * y / a_s**3, k_s * Q_s * z / a_s**3]
rho_s = Q_s / (sp.Rational(4, 3) * sp.pi * a_s**3)          # 体積電荷密度 [C/m^3]
print("一様な球の中の電場：発散 =", div(E_ball_in), "、ρ/ε0 =", sp.simplify(rho_s / eps_s))

# 数を入れる：Q = 1 nC、a = 0.10 m
Q_v, a_v = 1.0e-9, 0.10
rho_v = Q_v / (4 / 3 * np.pi * a_v**3)
print(f"ρ = {rho_v:.3e} C/m^3、球の中の発散 ρ/ε0 = {rho_v / eps0:.3e} V/m^2")
```

点電荷の電場は、原点以外では発散が $0$ です。広がって見えるのは、電場が $1/r^2$ で弱まるのに、外の球面の面積が $r^2$ で増えるからで、原点を含まない小さな箱では、入る分と出る分がちょうど同じです（第5回で、球の外の電荷の流束が $0$ になったのと同じ）。湧き出しは、原点の1点に集まっています。原点では電場が無限大でなめらかでないので、原点を含む立体に発散定理をそのまま使うことはできません。第5回で見たとおり、原点を囲む面の流束は $q/\varepsilon_0$ で、この $q/\varepsilon_0$ ぶんの湧き出しが、原点の1点にすべてあると読みます。

いっぽう、電荷が球の中に一様に広がっていると、球の中の電場はなめらかで、発散は $3kQ/a^3$ です。これは電荷密度 $\rho$ を $\varepsilon_0$ で割った $\rho/\varepsilon_0$ と同じ式です。$1\ \mathrm{nC}$ を半径 $10\ \mathrm{cm}$ の球に広げると、$\rho\approx2.4\times10^{-7}\ \mathrm{C/m^3}$、発散は約 $2.7\times10^4\ \mathrm{V/m^2}$（電場の単位 $\mathrm{V/m}$ を $\mathrm m$ で割った単位）です。「電場の湧き出しは、その場所の電荷密度に比例する」という形が見えてきました。これが一般に成り立つことを、次の第21回で、ガウスの法則と発散定理から示します。

点電荷の電場の回転は $0$ です（静電場は電位の勾配なので、前の節の「勾配の回転は 0」からも分かります）。

### まっすぐな電流の磁場：導線の外では回転 0

$z$ 軸に沿ったまっすぐな細い導線（電流 $I$、$+z$ 向き）の磁場は、導線を中心とした円の向き（$+z$ に右ねじ）に回り、大きさは $\mu_0I/(2\pi r)$ でした（第13回「電流が作る磁場（ビオ・サバールの法則）」、第14回）。成分で書くと

$$\vec B=\frac{\mu_0I}{2\pi}\,\frac{(-y,\ x,\ 0)}{x^2+y^2}$$

で、さきほどの「中心だけの渦」と同じ形です。

次に、太い導線（半径 $a$）の中に、電流 $I$ が断面に一様に流れている場合です。第14回の「使い方2：太い導線の中と外」で、導線の中の磁場の大きさは $\mu_0Ir/(2\pi a^2)$ と求めました。向きも入れると $\vec B=\dfrac{\mu_0I}{2\pi a^2}(-y,\ x,\ 0)$ で、こちらは「円盤のような回転」と同じ形です。

ここで、**電流密度**を使います。第9回「電流と抵抗、回路の決まり（オームの法則とキルヒホッフの法則）」で、単位面積あたりの電流 $j=I/A$ を使いました。これに電流の向きを付けたベクトルを $\vec J$ と書きます（大きさは、電流に垂直な面 $1\ \mathrm{m^2}$ あたりを流れる電流 [$\mathrm{A/m^2}$]、向きは電流の向き）。太い導線の中では $\vec J=\left(0,\ 0,\ \dfrac{I}{\pi a^2}\right)$ です。

```python
mu_s, I_s = sp.symbols("mu_0 I", positive=True)

B_wire = [-mu_s * I_s / (2 * sp.pi) * y / (x**2 + y**2), mu_s * I_s / (2 * sp.pi) * x / (x**2 + y**2), 0]
print("細い導線の磁場（導線の外）：回転 =", curl(B_wire), "、発散 =", div(B_wire))

B_in = [-mu_s * I_s / (2 * sp.pi * a_s**2) * y, mu_s * I_s / (2 * sp.pi * a_s**2) * x, 0]
J_z = I_s / (sp.pi * a_s**2)
print("太い導線の中の磁場：回転 =", curl(B_in), "、発散 =", div(B_in))
print("μ0 J の z 成分 =", mu_s * J_z)

# 数を入れる：半径 1 mm の銅線に 10 A
I_v, a_w = 10.0, 1.0e-3
J_v = I_v / (np.pi * a_w**2)
print(f"J = {J_v:.3e} A/m^2、導線の中の回転 μ0 J = {mu0 * J_v:.3f} T/m、表面の磁場 = {mu0 * I_v / (2 * np.pi * a_w) * 1e3:.2f} mT")
```

結果をまとめます。

- 細い導線の外では、磁場は導線のまわりを回っているのに、回転は $\vec 0$。それでも、導線を囲む道を一周すると $\mu_0I$（第14回）。「中心だけの渦」と同じで、回転は導線のある所にだけ集まっている
- 太い導線の中では、回転は $(0,\ 0,\ \mu_0I/(\pi a^2))=\mu_0\vec J$。電流が流れている場所では、磁場の渦の強さが、その場所の電流密度 × $\mu_0$ になる
- どちらも、発散は $0$（磁場には湧き出しがない）

半径 $1\ \mathrm{mm}$ の導線に $10\ \mathrm A$ を流すと、$J\approx3.2\times10^6\ \mathrm{A/m^2}$、導線の中の回転は約 $4.0\ \mathrm{T/m}$ です。導線の中では、中心から $1\ \mathrm{mm}$ 外へ行く間に、磁場が $0$ から約 $2\ \mathrm{mT}$（地磁気の約40倍）まで増えます。回転が $\mu_0J=4\ \mathrm{T/m}$ なのに、坂は $2\ \mathrm{mT}/1\ \mathrm{mm}=2\ \mathrm{T/m}$ と半分なのは、円盤のような回転で「回転は角速度の2倍」だったのと同じ理由です（$r$ とともに増える分と、円の向きが変わる分の2つが、同じだけ効く）。

### やってみよう

細い導線の磁場で、導線を囲む円を道にして、円に張った平らな面でストークスの定理を考えます。面の上の回転は、導線の外ではどこでも $0$ なのに、一周の値は $\mu_0I$ です。定理の条件（面の上のどこでも場がなめらか）が、どこで破れているかを考えましょう。太い導線のほうは、半径 $a$ の円を道にして、面の上の回転 $\mu_0J$ を面積分した $\mu_0J\times\pi a^2$ が、一周の値 $\mu_0I$ と一致することを、上のコードの数で確かめましょう。

## 格子の上で、差分で発散と回転を計算する

ここまでは、式が分かっている場を SymPy で微分しました。実際の計算（天気予報や、電磁場のシミュレーション）では、場は格子の点の上の数の表としてしか分からないことがほとんどです。そこで、偏微分を、「偏微分の復習」の節の**中心差分**で近似します。格子の間隔を $h$、格子の点を $(x_i,\ y_j)$ として

$$\frac{\partial F_x}{\partial x}\approx\frac{F_x(x_{i+1},\ y_j)-F_x(x_{i-1},\ y_j)}{2h}$$

などとすれば、発散と回転の $z$ 成分が、格子の点ごとに計算できます（端の点では、片側の点がないので計算しません）。

試す場は $\vec F=(\cos x\sin y,\ xy)$ で、式では $\nabla\cdot\vec F=-\sin x\sin y+x$、回転の $z$ 成分は $y-\cos x\cos y$ です。$-2\le x,y\le2$ の正方形の上で、刻み $h$ を変えて、式とのずれの最大値を調べます。

```python
def grid_div_curl(Fx, Fy, h):
    """格子の上の2次元の場（2次元の配列。行が y、列が x の向き）から、中心差分で
    発散と回転の z 成分を求める。端の1列ずつは計算しないので、結果は縦横とも 2 つ小さい"""
    dFx_dx = (Fx[1:-1, 2:] - Fx[1:-1, :-2]) / (2 * h)
    dFy_dy = (Fy[2:, 1:-1] - Fy[:-2, 1:-1]) / (2 * h)
    dFy_dx = (Fy[1:-1, 2:] - Fy[1:-1, :-2]) / (2 * h)
    dFx_dy = (Fx[2:, 1:-1] - Fx[:-2, 1:-1]) / (2 * h)
    return dFx_dx + dFy_dy, dFy_dx - dFx_dy


hs = [0.4, 0.2, 0.1, 0.05, 0.025]
err_div, err_curl = [], []
for h in hs:
    gx = np.arange(-2, 2 + h / 2, h)              # -2 から 2 まで、刻み h
    Xg, Yg = np.meshgrid(gx, gx)
    Fx = np.cos(Xg) * np.sin(Yg)
    Fy = Xg * Yg
    D_num, C_num = grid_div_curl(Fx, Fy, h)
    Xi, Yi = Xg[1:-1, 1:-1], Yg[1:-1, 1:-1]       # 計算した点（端を除く）
    D_exact = -np.sin(Xi) * np.sin(Yi) + Xi
    C_exact = Yi - np.cos(Xi) * np.cos(Yi)
    err_div.append(np.abs(D_num - D_exact).max())
    err_curl.append(np.abs(C_num - C_exact).max())
    print(f"h = {h:5.3f}：格子 {len(gx):3d} × {len(gx):3d}、発散のずれの最大 {err_div[-1]:.2e}、回転のずれの最大 {err_curl[-1]:.2e}")

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].loglog(hs, err_div, "o-", label="発散")
axes[0].loglog(hs, err_curl, "s-", label="回転の z 成分")
axes[0].loglog(hs, 0.2 * np.array(hs) ** 2, "k--", label="h² に比例する線")
axes[0].set_xlabel("格子の刻み h [m]")
axes[0].set_ylabel("式とのずれの最大値 [1/s]")
axes[0].legend()
axes[0].set_title("刻みを半分にすると、ずれは約 1/4")

# h = 0.1 での回転の z 成分を、色と矢印で
h = 0.1
gx = np.arange(-2, 2 + h / 2, h)
Xg, Yg = np.meshgrid(gx, gx)
Fx, Fy = np.cos(Xg) * np.sin(Yg), Xg * Yg
D_num, C_num = grid_div_curl(Fx, Fy, h)
m = np.abs(C_num).max()
cf = axes[1].pcolormesh(Xg[1:-1, 1:-1], Yg[1:-1, 1:-1], C_num, cmap="RdBu_r", vmin=-m, vmax=m, shading="auto")
fig.colorbar(cf, ax=axes[1], label="回転の z 成分 [1/s]（赤：反時計回り）")
step = 4
axes[1].quiver(Xg[::step, ::step], Yg[::step, ::step], Fx[::step, ::step], Fy[::step, ::step], pivot="mid")
axes[1].set_xlabel("x [m]")
axes[1].set_ylabel("y [m]")
axes[1].set_aspect("equal")
axes[1].set_title("差分で求めた回転（h = 0.1 m）")
plt.tight_layout()
plt.show()
```

刻み $h$ を半分にするごとに、ずれの最大値は約 $1/4$ になっています。中心差分のずれは $h^2$ に比例し、グラフでは $h^2$ に比例する点線と平行な直線になります。$h=0.025\ \mathrm m$ では、ずれは $10^{-4}$ 程度で、発散や回転の大きさ（$1$ 程度）と比べて十分小さくなります。ただし、刻みを半分にすると格子の点の数は4倍（3次元なら8倍）になるので、計算の量とのかね合いになります。

右の図の赤は回転が正（浮かべた水車が反時計回りに回る所）、青は負（時計回りに回る所）です。「渦のある場・無い場」で見たとおり、矢印が曲がって見えるかどうかとは、必ずしも一致しません。

### やってみよう

試す場を $\vec F=(\sin(xy),\ e^{-x^2})$ に変えて（`Fx`、`Fy` と、`D_exact`、`C_exact` の式を直して）、刻みを半分にするとずれが約 $1/4$ になるかを確かめましょう。式の発散と回転は、SymPy の `div` と `curl` で先に求めておきます。

## 実例：台風の渦と、中心に吹き込む風

天気予報の天気図では、台風のまわりの地上の風は、北半球では反時計回りに回りながら、少しずつ中心に吹き込んでいます。回る成分は渦（回転）、吹き込む成分は吸い込み（負の発散）です。気象学では、風の回転の鉛直成分を**渦度**（うずど）、負の発散を**収束**と呼び、天気を読む基本の量として使っています。

台風の地上付近の風を、ごく単純な形で表してみます（ランキン渦と呼ばれる、教科書によく出る形に、吹き込みを足したもの）。

- 中心から半径 $R$ の内側（目のまわり）：円盤のように回り、回る速さは $V\,r/R$、吹き込む速さは $U\,r/R$
- 外側：回る速さは $V\,R/r$、吹き込む速さは $U\,R/r$（どちらも「中心だけの渦」「1点の湧き出し」と同じ形）

数は、最大の風速 $V=40\ \mathrm{m/s}$（気象庁の台風の強さの階級では、最大風速（10分間の平均）$33\ \mathrm{m/s}$ 以上 $44\ \mathrm{m/s}$ 未満が「強い」で、それに入るくらい）、その半径 $R=40\ \mathrm{km}$、吹き込みの速さ $U=5\ \mathrm{m/s}$ とします（どれも目安の値で、実際の台風ごとに違います）。式からは、内側の渦度は $2V/R$、発散は $-2U/R$、外側はどちらも $0$ になるはずです。格子の上の差分で確かめます。

```python
R_t, V_t, U_t = 40e3, 40.0, 5.0              # 半径 [m]、最大の回る速さ [m/s]、吹き込みの速さ [m/s]
h_t = 1e3                                     # 格子の刻み 1 km
gt = np.arange(-150e3, 150e3 + h_t / 2, h_t)
Xt, Yt = np.meshgrid(gt, gt)
Rt = np.hypot(Xt, Yt)
inside = Rt < R_t
Rsafe = np.maximum(Rt, 1.0)                   # 0 で割らないため
spin = np.where(inside, V_t / R_t, V_t * R_t / Rsafe**2)     # （回る速さ）÷ r [1/s]
suck = np.where(inside, -U_t / R_t, -U_t * R_t / Rsafe**2)   # （外向きの速さ）÷ r [1/s]
Ux = suck * Xt - spin * Yt                    # 風の x 成分 [m/s]
Uy = suck * Yt + spin * Xt                    # 風の y 成分 [m/s]

D_t, C_t = grid_div_curl(Ux, Uy, h_t)
Ri = Rt[1:-1, 1:-1]
print(f"中心付近の渦度：差分 {C_t[Ri < 0.5 * R_t].mean():.3e} 1/s、式 2V/R = {2 * V_t / R_t:.3e} 1/s")
print(f"中心付近の発散：差分 {D_t[Ri < 0.5 * R_t].mean():.3e} 1/s、式 -2U/R = {-2 * U_t / R_t:.3e} 1/s")
print(f"外側（r > 60 km）の渦度の絶対値の最大：{np.abs(C_t[Ri > 60e3]).max():.1e} 1/s")

Omega = 2 * np.pi / 86164.1                   # 地球の自転の角速度 [rad/s]（星に対して1回転する時間 = 86164.1 s）
f_cor = 2 * Omega * np.sin(np.radians(30))    # 北緯30度での、地球の自転による渦度の鉛直成分 [1/s]
print(f"北緯30度で地球の自転が作る渦度 2Ω sin30° = {f_cor:.2e} 1/s、台風の中心付近はその {2 * V_t / R_t / f_cor:.0f} 倍")

H_layer = 1000.0                              # 吹き込みが起きている地面近くの層の厚さ [m]（目安）
print(f"上昇気流の見積もり w ≈ −(発散) × 層の厚さ = {2 * U_t / R_t * H_layer:.2f} m/s")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
step = 12
for ax, data, label in [(axes[0], C_t, "渦度（回転の鉛直成分）[1/s]"), (axes[1], D_t, "発散 [1/s]（青：収束）")]:
    m = np.abs(data).max()
    cf = ax.pcolormesh(Xt[1:-1, 1:-1] / 1e3, Yt[1:-1, 1:-1] / 1e3, data, cmap="RdBu_r", vmin=-m, vmax=m, shading="auto")
    fig.colorbar(cf, ax=ax, label=label)
    ax.quiver(Xt[::step, ::step] / 1e3, Yt[::step, ::step] / 1e3, Ux[::step, ::step], Uy[::step, ::step], pivot="mid")
    ax.set_xlabel("東西 x [km]")
    ax.set_ylabel("南北 y [km]")
    ax.set_aspect("equal")
axes[0].set_title("台風のモデル：渦度")
axes[1].set_title("台風のモデル：発散")
plt.tight_layout()
plt.show()
```

半径 $40\ \mathrm{km}$ の内側では、渦度は約 $2\times10^{-3}\ \mathrm{s^{-1}}$ で、北緯30度で地球の自転が作る渦度（約 $7.3\times10^{-5}\ \mathrm{s^{-1}}$）の約27倍です。外側では、風は中心のまわりを回っているのに、渦度は $0$ です（「中心だけの渦」と同じ形にしたため。実際の台風では外側にも弱い渦度があります）。

発散は内側で約 $-2.5\times10^{-4}\ \mathrm{s^{-1}}$（収束）です。地面の近くで水平に集まってきた空気は、地面の下へは行けないので、上へ逃げます。吹き込みが地面から高さ $1\ \mathrm{km}$ くらいまでの層で、高さによらず同じ割合で起きているとし、空気の密度の変化を無視すると、層の上では「収束 × 層の厚さ」で約 $0.25\ \mathrm{m/s}$ の上昇気流になる、というおおまかな見積もりができます（このモデルの数から出した目安で、実際の台風の値ではありません）。上昇した空気は冷えて、水蒸気が雲や雨になります。地上付近で風が収束する所では上昇気流が起きやすく、空気が湿っていれば雲ができて雨が降りやすくなります。天気を読むときに収束を見るのは、このためです（収束していれば必ず雨、というわけではありません）。

このモデルは、ずいぶん単純化したものです。実際の台風では、吹き込んだ空気は目のまわりの雲の壁（アイウォール）に集まって強く上昇し、目の中ではむしろ弱い下降気流があります。モデルのように目の中まで一様に収束しているわけではありません。また、風は高さによって変わり、上空では逆に外へ吹き出しています。半径 $R$ の所で渦度と発散が急に変わるのも、モデルの形のためです。

## 見通し：第21回で使うこと

この回の道具を、第19回のマクスウェル方程式（積分の形）に使うと、何が起きるかを見通しておきます。

- ガウスの法則 $\oint\vec E\cdot d\vec A=Q_{\text{内}}/\varepsilon_0$ の左辺に発散定理を使い、右辺の電荷を電荷密度 $\rho$ の体積積分で書くと、「どんな小さな立体でも、$\nabla\cdot\vec E$ の積分と $\rho/\varepsilon_0$ の積分が等しい」ことになります。ここから、各点で $\nabla\cdot\vec E=\rho/\varepsilon_0$ が出ます。一様に帯電した球の中で見た関係が、いつも成り立つということです
- アンペールの法則の左辺にストークスの定理を使い、右辺の電流を電流密度 $\vec J$ の面積分で書くと、各点の式 $\nabla\times\vec B=\mu_0\vec J+\cdots$ が出ます。太い導線の中で見た「回転 $=\mu_0\vec J$」がその一部です
- 磁場のガウスの法則からは $\nabla\cdot\vec B=0$、ファラデーの法則からは「変わる磁場が、電場の回転を作る」式が出ます

くわしくは、第21回「マクスウェル方程式を各点の式に書き直す（微分の形）」で扱います。

## 例題

### 例題1

場 $\vec F=(xy,\ yz,\ zx)$ の発散と回転を、この回の `div` と `curl` で求め、点 $(1,\ 2,\ 3)$ での値を出してください。次に、場 $\vec G=(yz,\ zx,\ xy)$ の発散と回転を求め、$\vec G$ が、ある関数 $f$ の勾配 $\nabla f$ になっていることを確かめましょう（$f$ は何でしょうか）。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。G = (yz, zx, xy) が、ある関数 f の勾配になっているとき、f を x で偏微分すると yz になります。f はどんな形だと考えればよいですか」

### 例題2

川幅 $10\ \mathrm m$（$-5\le y\le5\ \mathrm m$）の川で、水の流れが $\vec v=\left(v_{\max}\left(1-\dfrac{y^2}{b^2}\right),\ 0\right)$（$v_{\max}=1.0\ \mathrm{m/s}$、$b=5\ \mathrm m$。真ん中が速く、岸で $0$）だとします。回転の $z$ 成分を SymPy で求め、$y=+3\ \mathrm m$ と $y=-3\ \mathrm m$ での値を出してください。また、`loop_circulation` で、その2点を中心とする一辺 $0.5\ \mathrm m$ の正方形の「一周 ÷ 面積」を計算して比べ、それぞれの場所に浮かべた葉っぱがどちら向きに回るかを答えましょう（$z$ 軸は水面から上向き、上から見た向きで）。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。流れ (vx(y), 0) の回転の z 成分の式で、∂vy/∂x と ∂vx/∂y のどちらが 0 になりますか」

### 例題3

場 $\vec F=(x^3,\ y^3,\ z^3)$ と、原点を中心とする半径 $R$ の球について、ガウスの発散定理の両辺を SymPy で計算して、一致することを確かめてください。右辺（発散の体積積分）は、球座標（$x=r\sin\theta\cos\varphi$ など、体積素 $r^2\sin\theta\,dr\,d\theta\,d\varphi$）を使います。左辺は、球面の上で $\vec F\cdot\hat n$（$\hat n=\vec r/R$）を、面素 $R^2\sin\theta\,d\theta\,d\varphi$（第5回）で積分します。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。球面の上の点を θ と φ で表したとき、F・n を θ と φ の式にするには、SymPy でどう書けばよいですか」

### 例題4

半径 $a=1\ \mathrm{mm}$ の太い導線に、$I=10\ \mathrm A$ が断面に一様に流れています（$+z$ 向き）。導線の中では $\vec B=\dfrac{\mu_0I}{2\pi a^2}(-y,\ x)$、外では $\vec B=\dfrac{\mu_0I}{2\pi}\dfrac{(-y,\ x)}{x^2+y^2}$ です。$-3a\le x,y\le3a$ の格子（刻み $h=a/20$）の上でこの磁場を作り、`grid_div_curl` で回転の $z$ 成分を求めてください。導線の中で $\mu_0J$ に、外で $0$ になっているかを確かめ、ずれが大きいのはどこかを調べましょう。刻みを $a/40$ にすると、そのずれはどうなるでしょうか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。np.where を使って、r < a の点と r ≥ a の点で別の式の磁場を入れた配列を作るには、どう書けばよいですか」

## この回のポイント

- 発散 $\nabla\cdot\vec F=\dfrac{\partial F_x}{\partial x}+\dfrac{\partial F_y}{\partial y}+\dfrac{\partial F_z}{\partial z}$ は「小さな箱から出ていく流束 ÷ 体積」で、各点の湧き出しの割合（スカラー）。回転 $\nabla\times\vec F$ は「小さな輪を一周した線積分 ÷ 面積」を3つの向きで並べたベクトルで、向きは渦の軸（右ねじ）。どちらも、矢印の見た目（広がって見える、曲がって見える）ではなく、小さな箱や輪の出入り・一周で決まる
- 箱や輪をすきまなく積み上げると、内側の面や辺が打ち消し合い、ガウスの発散定理 $\oint_S\vec F\cdot d\vec A=\int_V\nabla\cdot\vec F\,dV$ とストークスの定理 $\oint_C\vec F\cdot d\vec l=\int_S(\nabla\times\vec F)\cdot d\vec A$ が成り立つ（中で場がなめらかなとき）。勾配の回転と回転の発散はいつも $0$。格子の上では中心差分で計算でき、ずれは刻みの2乗に比例する
- 点電荷の電場は原点の外で発散 $0$（湧き出しは電荷の点に集まる）、一様に帯電した球の中では発散 $=\rho/\varepsilon_0$。まっすぐな電流の磁場は導線の外で回転 $0$、一様な電流の中では回転 $=\mu_0\vec J$。磁場の発散は $0$。これが第21回の「各点の式」の入り口になる

## 解答

### 例題1の解答

```python
F_ex1 = [x * y, y * z, z * x]
print("F の発散 =", div(F_ex1), "、点 (1, 2, 3) で", div(F_ex1).subs({x: 1, y: 2, z: 3}))
print("F の回転 =", curl(F_ex1), "、点 (1, 2, 3) で", [c.subs({x: 1, y: 2, z: 3}) for c in curl(F_ex1)])

G_ex1 = [y * z, z * x, x * y]
print("G の発散 =", div(G_ex1), "、G の回転 =", curl(G_ex1))
print("xyz の勾配 =", grad(x * y * z))
```

$\nabla\cdot\vec F=y+z+x$ で、点 $(1,2,3)$ では $6$ です。$\nabla\times\vec F=(-y,\ -z,\ -x)$ で、点 $(1,2,3)$ では $(-2,\ -3,\ -1)$ です。$\vec G$ は発散も回転も $0$ で、$f=xyz$ の勾配になっています（$\partial(xyz)/\partial x=yz$ など）。勾配の回転は $0$ なので、回転が $0$ になるのは当然です。

### 例題2の解答

```python
vmax, b = 1.0, 5.0
v_river = [vmax * (1 - y**2 / b**2), 0, 0]
cz = curl(v_river)[2]
print("回転の z 成分 =", cz)
for yy in [3.0, -3.0]:
    river = lambda X, Y: (vmax * (1 - Y**2 / b**2), 0 * X)
    num = loop_circulation(river, (0.0, yy), 0.5) / 0.5**2
    print(f"y = {yy:+.0f} m：式 {float(cz.subs(y, yy)):+.4f} 1/s、一周 ÷ 面積 {num:+.4f} 1/s")
```

回転の $z$ 成分は $2v_{\max}y/b^2$ で、$y=+3\ \mathrm m$ では $+0.24\ \mathrm{s^{-1}}$、$y=-3\ \mathrm m$ では $-0.24\ \mathrm{s^{-1}}$ です（この流れは $y$ について2次式なので、正方形の「一周 ÷ 面積」も式と同じ値になります）。$y=+3\ \mathrm m$ の葉っぱは、上から見て反時計回り（回転が $+z$ 向き）に、$y=-3\ \mathrm m$ の葉っぱは時計回りに回ります。どちらも、川の真ん中に近い側のほうが速く押されるためで、川の真ん中（$y=0$）をはさんで回る向きが逆になります。回る角速度は回転の半分で、$0.12\ \mathrm{rad/s}$（1周に約 $52\ \mathrm s$）です。

### 例題3の解答

```python
R_e = sp.symbols("R", positive=True)
r_e, th_e, ph_e = sp.symbols("r theta phi", nonnegative=True)
F_ex3 = [x**3, y**3, z**3]

# 右辺：発散 3(x^2 + y^2 + z^2) = 3 r^2 を、球の中で積分
sph = {x: r_e * sp.sin(th_e) * sp.cos(ph_e), y: r_e * sp.sin(th_e) * sp.sin(ph_e), z: r_e * sp.cos(th_e)}
div_sph = sp.simplify(div(F_ex3).subs(sph))
rhs = sp.integrate(div_sph * r_e**2 * sp.sin(th_e), (r_e, 0, R_e), (th_e, 0, sp.pi), (ph_e, 0, 2 * sp.pi))

# 左辺：球面の上で F・n、n = (x, y, z)/R
on_sphere = {x: R_e * sp.sin(th_e) * sp.cos(ph_e), y: R_e * sp.sin(th_e) * sp.sin(ph_e), z: R_e * sp.cos(th_e)}
F_dot_n = sum(F_ex3[i] * [x, y, z][i] for i in range(3)) / R_e
lhs = sp.integrate(sp.expand(F_dot_n.subs(on_sphere)) * R_e**2 * sp.sin(th_e), (th_e, 0, sp.pi), (ph_e, 0, 2 * sp.pi))

print("発散の体積積分 =", sp.simplify(rhs))
print("球面の流束     =", sp.simplify(lhs))
```

どちらも $\dfrac{12\pi R^5}{5}$ です。発散は $3r^2$ で、外側ほど大きいので、$R$ の5乗に比例して増えます。

### 例題4の解答

```python
def wire_curl_error(a, I, h):
    """太い導線の磁場を格子の上で作り、差分で求めた回転と、式（中は μ0 J、外は 0）とのずれを返す"""
    gw = np.arange(-3 * a + h / 2, 3 * a, h)          # 原点をよけるため半目ずらす
    Xw, Yw = np.meshgrid(gw, gw)
    R2w = Xw**2 + Yw**2
    factor = np.where(R2w < a**2, mu0 * I / (2 * np.pi * a**2), mu0 * I / (2 * np.pi * R2w))
    Bx, By = -factor * Yw, factor * Xw
    _, Cw = grid_div_curl(Bx, By, h)
    Rw = np.sqrt(R2w[1:-1, 1:-1])
    J = I / (np.pi * a**2)
    exact = np.where(Rw < a, mu0 * J, 0.0)
    return Rw, Cw, exact

a4, I4 = 1.0e-3, 10.0
print(f"μ0 J = {mu0 * I4 / (np.pi * a4**2):.4f} T/m")
for h in [a4 / 20, a4 / 40]:
    Rw, Cw, exact = wire_curl_error(a4, I4, h)
    err = np.abs(Cw - exact)
    far = np.abs(Rw - a4) > 2 * h                       # 導線の表面から 2 目より離れた点
    print(f"h = a/{a4 / h:.0f}：中心付近の回転 {Cw[Rw < 0.5 * a4].mean():.4f} T/m、"
          f"表面から離れた点のずれの最大 {err[far].max():.1e} T/m、表面のそばのずれの最大 {err[~far].max():.2f} T/m")
```

導線の中では回転は $\mu_0J\approx4.0\ \mathrm{T/m}$、外ではほぼ $0$ になります。導線の中の磁場は $x$、$y$ の1次式なので、中心差分はぴったり合います。表面から離れた外の点のずれは、最大でも $\mu_0J$ の $0.2\%$ 以下と小さく、刻みを半分にすると小さくなります。ずれが大きいのは、導線の表面（$r=a$）のすぐそばで、ずれの最大は約 $2\ \mathrm{T/m}$、つまり $\mu_0J$ の半分くらいになります。そこでは回転が $\mu_0J$ から $0$ へ飛ぶ（電流が表面で急に途切れる）ので、表面をまたぐ中心差分は、中と外の中間のような値を出します。刻みを半分にしても、ずれの大きさは小さくならず、ずれる点が表面に近い細い帯に縮むだけです。中心差分のずれが $h^2$ に比例するのは、場がなめらかな所だけです。

次の回：第21回「マクスウェル方程式を各点の式に書き直す（微分の形）」
