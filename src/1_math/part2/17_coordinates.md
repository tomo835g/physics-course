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

# 教材1「物理のための数学」第2部 第17回　円や球に合った座標（極座標・円筒座標・球座標）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/1_math/part2/17_coordinates.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

**この回でできるようになること**

- 平面の極座標 $(r,\varphi)$、円筒座標 $(\rho,\varphi,z)$、球座標 $(r,\theta,\varphi)$ と、$x,y,z$ との間の変換を、角の範囲や象限に気をつけてコードで行える
- 極座標・円筒座標・球座標で、面積や体積の小さなかけら（$r\,dr\,d\varphi$、$\rho\,d\rho\,d\varphi\,dz$、$r^2\sin\theta\,dr\,d\theta\,d\varphi$）がなぜそうなるかを説明し、円の面積、球の体積と表面積、ガウス積分 $\int e^{-x^2}dx=\sqrt\pi$ を出せる
- 座標の格子を描き、モンテカルロ法で球の体積を出して、式の答えと比べられる

**先に済ませておく回**：第5回「三角関数・指数関数・対数関数の微分と積分」、第7回「ベクトル：向きと大きさのある量」、第16回「面や立体で足し合わせる（重積分）」

```python
!pip install matplotlib-fontja
```

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib_fontja
import sympy as sp
from scipy import integrate, constants
```

## なぜ座標を選び直すのか

第16回「面や立体で足し合わせる（重積分）」では、円の面積を $\int\!\!\int dx\,dy$ で出そうとして、$\sqrt{R^2-x^2}$ という式が出てきました。手で積分するのは少し面倒でした。面倒の原因は、円という形が、$x$ と $y$ という「縦横の目盛り」に合っていないことです。

身近な例で考えます。街を歩いていて、道を聞かれたとします。碁盤の目のような街なら、「東へ 300 m、北へ 400 m」と答えるのが自然です。ところが、広場の真ん中にある噴水を目印にするなら、「噴水から 500 m、北東の向き」と答えたほうが分かりやすいでしょう。**中心からの距離と、向き**で場所を言う方法です。

物理には、中心があって、そのまわりでまんべんなく同じことが起きる場面がたくさんあります。

- 点電荷のまわりの電場は、中心からの距離だけで強さが決まる
- 太陽のまわりを回る惑星の運動は、太陽からの距離と向きで考えるのが自然
- 原子の中の電子の雲は、原子核を中心に球のように広がっている

こうした場面で $x,y,z$ を使うと、式が不必要に複雑になります。たとえば原点にある電荷 $q$ が点 $(x,y,z)$ に作る電場の $x$ 成分は $\dfrac{kqx}{(x^2+y^2+z^2)^{3/2}}$（$k$ は電気の力の強さを決める比例定数）ですが、「中心から距離 $r$ の所では、強さ $kq/r^2$、向きは中心から外へ」と言えば一言です。**問題の形に合った座標を選ぶと、式がずっと簡単になります**。この回では、そのための 3 つの座標を学びます。

## 平面の極座標：中心からの距離と向き

まず平面で考えます。原点 O から点 P までの距離を $r$、$x$ 軸の正の向きから、反時計回りに測った OP の角を $\varphi$（ファイ）とします。この $(r,\varphi)$ が**極座標**です。角はラジアンで測ります（第5回「三角関数・指数関数・対数関数の微分と積分」）。$r\ge0$ で、$\varphi$ は $0\le\varphi<2\pi$（1 周分）にとることが多い座標です。

直角三角形を考えると、$x,y$ との関係が出ます。

$$
x=r\cos\varphi,\qquad y=r\sin\varphi
$$

逆に、$x,y$ から $r,\varphi$ を出すには、

$$
r=\sqrt{x^2+y^2}
$$

です。角は $\tan\varphi=y/x$ から出せそうですが、ここに落とし穴があります。$\tan\varphi=y/x$ だけでは、象限（右上・左上・左下・右下のどこか）が分かりません。たとえば点 $(1,1)$ と点 $(-1,-1)$ は、どちらも $y/x=1$ です。しかし、向きは正反対です。

NumPy の `np.arctan(y / x)` は、$-\pi/2$ から $\pi/2$ までの角しか返しません。点 $(-1,1)$（左上）で確かめましょう。

```python
x, y = -1.0, 1.0
print("arctan(y/x)   =", np.arctan(y / x), "rad =", np.degrees(np.arctan(y / x)), "度")
print("arctan2(y, x) =", np.arctan2(y, x), "rad =", np.degrees(np.arctan2(y, x)), "度")
```

点 $(-1,1)$ は左上にあり、$x$ 軸から反時計回りに $135^\circ$ の向きです。`arctan` は $-45^\circ$（右下の向き）を返してしまいました。`np.arctan2(y, x)` は、$y$ と $x$ の符号から象限を見分けて、正しい向きを返します。`arctan2` が返す角は、$-\pi<\varphi\le\pi$ の範囲です。$0\le\varphi<2\pi$ にそろえたければ、$2\pi$ で割った余りをとります。

まとめて、点を行き来する関数を書いておきます。

```python
def to_polar(x, y):
    """直交座標 (x, y) [m] から極座標 (r [m], phi [rad]) へ。phi は 0 以上 2π 未満"""
    r = np.hypot(x, y)                        # sqrt(x^2 + y^2) と同じ
    phi = np.arctan2(y, x) % (2 * np.pi)      # -π〜π を 0〜2π にそろえる
    return r, phi

def to_cartesian(r, phi):
    """極座標 (r [m], phi [rad]) から直交座標 (x, y) [m] へ"""
    return r * np.cos(phi), r * np.sin(phi)

# 4 つの象限から 1 点ずつ
points = [(3, 4), (-3, 4), (-3, -4), (3, -4)]
for px, py in points:
    r, phi = to_polar(px, py)
    x_back, y_back = to_cartesian(r, phi)
    print(f"({px:+d}, {py:+d}) → r = {r:.3f}, φ = {np.degrees(phi):6.1f} 度"
          f" → 戻すと ({x_back:+.3f}, {y_back:+.3f})")
```

どの象限の点も、$r=5$ で、角は $0^\circ$ から $360^\circ$ の間で出て、戻すと元の点になります。なお、原点では $r=0$ で、角は決まりません（どの向きでもよい）。$\mathrm{arctan2}(0,0)$ は $0$ を返しますが、「角が決まらない点」であることは覚えておきましょう。

### やってみよう

`points` に、軸の上の点 $(0,2)$、$(-2,0)$、$(0,-2)$ を足して、角が $90^\circ$、$180^\circ$、$270^\circ$ になることを確かめましょう。

## 極座標の格子を描く

$x,y$ の座標なら、縦と横の直線が碁盤の目を作ります。極座標では、$r$ を一定にした線は**同心円**、$\varphi$ を一定にした線は**原点から出る半直線**です。この 2 つの線が、極座標の格子（クモの巣のような形）を作ります。

```python
fig, ax = plt.subplots(figsize=(5, 5))
t = np.linspace(0, 2 * np.pi, 300)
for r in [1, 2, 3, 4]:                           # r 一定：同心円
    ax.plot(r * np.cos(t), r * np.sin(t), color="tab:blue", lw=1)
for deg in range(0, 360, 30):                    # φ 一定：半直線
    phi = np.radians(deg)
    ax.plot([0, 4 * np.cos(phi)], [0, 4 * np.sin(phi)], color="tab:orange", lw=1)
    ax.text(4.45 * np.cos(phi), 4.45 * np.sin(phi), f"{deg}°", ha="center", va="center", fontsize=8)

# 点 P (r = 3, φ = 50 度) を打つ
r_p, phi_p = 3, np.radians(50)
ax.plot(*to_cartesian(r_p, phi_p), "ko")
ax.annotate("P (r=3 m, φ=50°)", to_cartesian(r_p, phi_p), xytext=(-3.0, 1.2), fontsize=9,
            bbox=dict(facecolor="white", edgecolor="none"),
            arrowprops=dict(arrowstyle="->"))
ax.set_xlabel("x [m]")
ax.set_ylabel("y [m]")
ax.set_xlim(-5, 5)
ax.set_ylim(-5, 5)
ax.set_aspect("equal")
ax.set_title("極座標の格子（青：r 一定、橙：φ 一定）")
plt.show()
```

## 極座標での面積のかけら：なぜ $r\,dr\,d\varphi$ なのか

第16回では、面積のかけらを $dA=dx\,dy$（小さな長方形）としました。極座標で足し合わせるには、極座標の格子に沿った小さなかけらの面積を知る必要があります。

極座標の格子の 1 区画は、半径が $r$ と $r+dr$ の 2 つの円と、角が $\varphi$ と $\varphi+d\varphi$ の 2 つの半直線に囲まれた、**扇形を切り取った形**です。この面積を、扇形の面積の式（半径 $r$、中心角 $\theta$ なら $\tfrac12r^2\theta$）で出します。

$$
\Delta A=\tfrac12(r+dr)^2d\varphi-\tfrac12r^2d\varphi=\left(r+\tfrac12dr\right)dr\,d\varphi
$$

$dr$ が小さければ、$\tfrac12dr$ は $r$ に比べて無視できて、

$$
\boxed{\,dA=r\,dr\,d\varphi\,}
$$

です。長さ $dr$ と、円弧の長さ $r\,d\varphi$ を 2 辺とする、ほぼ長方形と見ているわけです。$r\,d\varphi$ に出てくる $r$ が大事で、**同じ角 $d\varphi$ でも、中心から遠いほど円弧は長く、かけらの面積は大きい**のです。単位も確かめます。$r\,dr\,d\varphi$ は $\mathrm{m\times m\times(ラジアン)}$ で、ラジアンは長さの比なので単位は $\mathrm{m^2}$ です。面積の単位になっています。

実は、上の式の $r+\tfrac12dr$ は、2 つの円の真ん中の半径 $r_\mathrm{mid}$ そのものです。つまり、「真ん中の半径 × $dr$ × $d\varphi$」は、近似ではなく**ぴったり**かけらの面積になります。数で確かめます。

```python
dr, dphi = 0.5, np.radians(15)         # かけらの大きさ（半径方向 0.5 m、角 15 度）
for r1 in [1.0, 3.0, 5.0]:
    r2 = r1 + dr
    exact = 0.5 * (r2**2 - r1**2) * dphi          # 扇形の差から出した面積 [m^2]
    mid = (r1 + dr / 2) * dr * dphi               # 真ん中の半径 × dr × dφ [m^2]
    start = r1 * dr * dphi                        # 内側の半径を使った r dr dφ [m^2]
    print(f"r = {r1} 〜 {r2} m：ぴったり {exact:.5f}、真ん中の半径 {mid:.5f}、内側の半径 {start:.5f}")
```

「ぴったり」と「真ん中の半径」は一致し、$dr$ が小さくなるほど、内側の半径を使っても差が目立たなくなります。かけらの面積が $r$ に比例して大きくなることを、色で見ておきましょう。

```python
r_edges = np.linspace(0, 4, 9)                          # 半径方向の区切り [m]
phi_edges = np.linspace(0, 2 * np.pi, 25)               # 角の区切り（15 度ずつ）
# 各かけらの面積 [m^2]：0.5 (r2^2 - r1^2) dφ
areas = 0.5 * np.diff(r_edges**2)[:, None] * np.diff(phi_edges)[None, :]

fig = plt.figure(figsize=(5.5, 5))
ax = fig.add_subplot(projection="polar")
mesh = ax.pcolormesh(phi_edges, r_edges, areas, edgecolor="white", linewidth=0.4)
fig.colorbar(mesh, ax=ax, label="かけらの面積 [m²]", shrink=0.8)
ax.set_title("同じ幅・同じ角でも、外側のかけらほど大きい")
plt.show()
```

## 極座標で重積分する：円の面積とガウス積分

足し合わせは、第16回と同じです。ただし、かけらの面積が $r\,dr\,d\varphi$ になり、範囲は $r$ と $\varphi$ の範囲で書きます。

$$
\iint_D f\,dA=\iint f(r\cos\varphi,\ r\sin\varphi)\ r\,dr\,d\varphi
$$

最後の $r$ を掛け忘れるのが、ありがちな間違いです。

半径 $R$ の円の面積は、円の内側が $0\le r\le R$、$0\le\varphi<2\pi$ と、**長方形の範囲**で書けます。$f=1$ として、

$$
A=\int_0^{2\pi}\!\!\int_0^R r\,dr\,d\varphi=2\pi\cdot\frac{R^2}{2}=\pi R^2
$$

第16回で $\sqrt{R^2-x^2}$ が出てきた積分が、ほとんど暗算で終わりました。SymPy でも確かめます。

```python
r, phi, R = sp.symbols("r phi R", positive=True)
area_polar = sp.integrate(r, (r, 0, R), (phi, 0, 2 * sp.pi))   # 内側が r、外側が φ
print("円の面積 =", area_polar)
```

もう 1 つ、物理で大事な例を見ます。**ガウス積分**

$$
I=\int_{-\infty}^{\infty}e^{-x^2}dx
$$

は、ベル型の曲線（正規分布の形）の下の面積です。$e^{-x^2}$ の原始関数は、よく知っている関数（多項式・指数関数・三角関数など）を組み合わせた式では書けないことが知られています。ところが、2 重積分にして極座標に直すと、手で計算できます。次の巧みな手順です。

まず $I$ を 2 回掛けます。1 つ目の積分の変数を $x$、2 つ目を $y$ と名づけます（積分の変数の名前は何でもよいので）。

$$
I^2=\int_{-\infty}^{\infty}e^{-x^2}dx\int_{-\infty}^{\infty}e^{-y^2}dy=\iint_{\text{平面全体}}e^{-(x^2+y^2)}\,dx\,dy
$$

$x$ も $y$ も $-\infty$ から $\infty$ まで動くので、足し合わせる範囲は**平面全体**です。指数が $-(x^2+y^2)=-r^2$ と、$r$ だけで書けました。平面全体は、極座標では $0\le r<\infty$、$0\le\varphi<2\pi$ です。（$x,y$ の積分は、1 辺 $2L$ の正方形を $L\to\infty$ と広げたもの、極座標の積分は、半径 $L$ の円を広げたもので、範囲の形が違います。しかし、正方形は半径 $L$ の円を含み、半径 $\sqrt2L$ の円に含まれます。$e^{-(x^2+y^2)}>0$ なので、正方形での値は 2 つの円での値の間にあり、$L\to\infty$ でどちらの円も同じ値に近づくので、答えは同じになります。）

$$
I^2=\int_0^{2\pi}\!\!\int_0^\infty e^{-r^2}\,r\,dr\,d\varphi=2\pi\int_0^\infty re^{-r^2}dr
$$

ここで、かけらの面積に付く $r$ が役に立ちます。$\dfrac{d}{dr}\left(-\tfrac12e^{-r^2}\right)=re^{-r^2}$ なので、

$$
\int_0^\infty re^{-r^2}dr=\left[-\tfrac12e^{-r^2}\right]_0^\infty=\tfrac12
$$

です。したがって $I^2=2\pi\times\tfrac12=\pi$、$I>0$ なので

$$
\int_{-\infty}^{\infty}e^{-x^2}dx=\sqrt\pi
$$

です。この積分は、統計力学や量子力学で頻繁に出てきます（第28回「物理によく出る積分（ガウス積分）と、大きな数の近似（スターリングの公式）」で詳しく使います）。SymPy と数値で確かめます。

```python
# SymPy：極座標での 2 重積分
i_squared = sp.integrate(sp.exp(-r**2) * r, (r, 0, sp.oo), (phi, 0, 2 * sp.pi))
print("I^2 =", i_squared, "→ I =", sp.sqrt(i_squared))

# 数値：e^{-x^2} を直接積分（範囲は無限大）
value, error = integrate.quad(lambda x: np.exp(-x**2), -np.inf, np.inf)
print(f"quad：{value:.10f}、√π = {np.sqrt(np.pi):.10f}")

# 数値：直交座標の 2 重積分（範囲は -6 〜 6 で十分。外側は e^{-36} ほど小さい）
value2, error2 = integrate.dblquad(lambda yy, xx: np.exp(-(xx**2 + yy**2)), -6, 6, -6, 6)
print(f"dblquad：{value2:.8f}、π = {np.pi:.8f}")
```

どちらも合います。$e^{-x^2}$ は $|x|$ が 3 を超えるとほぼ $0$ なので、数値積分では範囲を $\pm6$ ほどにすれば十分です。

### やってみよう

`np.exp(-x**2)` を `np.exp(-x**2 / 2)` に変えて積分すると、答えは $\sqrt{2\pi}$ になるはずです。そうなることを `quad` で確かめましょう。

## 円筒座標：円柱のまわりの座標

次に、3 次元に進みます。まず、**円柱**（缶、管、電線）のような、1 本の軸のまわりに対称な形に合う座標です。軸を $z$ 軸にとります。点 P から $z$ 軸に垂直に下ろした足を Q として、**軸からの距離 $\rho$（ロー）、向きの角 $\varphi$、高さ $z$** の 3 つの数で P を表します。つまり、$xy$ 平面を極座標で表して、$z$ はそのままにしたものです。**円筒座標** $(\rho,\varphi,z)$ といいます。

$$
x=\rho\cos\varphi,\qquad y=\rho\sin\varphi,\qquad z=z
$$

（平面の極座標の $r$ と、後で出てくる球座標の $r$（原点からの距離）を区別するため、軸からの距離は $\rho$ と書きます。本によっては $r$ や $s$ と書くことがあります。）

体積のかけらは、平面の面積のかけら $\rho\,d\rho\,d\varphi$ に、高さ $dz$ を掛けたものです。

$$
\boxed{\,dV=\rho\,d\rho\,d\varphi\,dz\,}
$$

半径 $R$、高さ $h$ の円柱の体積を出してみます。範囲は、$0\le\rho\le R$、$0\le\varphi<2\pi$、$0\le z\le h$ と、やはり長方形（箱）の形です。

```python
rho, phi, z, R, h = sp.symbols("rho phi z R h", positive=True)
vol_cyl = sp.integrate(rho, (rho, 0, R), (phi, 0, 2 * sp.pi), (z, 0, h))
print("円柱の体積 =", vol_cyl)

# 350 mL の飲料缶（外形のおおよその寸法）：直径 66 mm、高さ 122 mm
R_can, h_can = 0.033, 0.122          # [m]
v_can = float(vol_cyl.subs({R: R_can, h: h_can}))
print(f"缶の体積 ≈ {v_can * 1e3:.3f} L（1 m^3 = 1000 L）")
```

$\pi R^2h$ が出ました。缶の外形を円柱とみなした体積は約 $0.42\ \mathrm L$ です。中身は 350 mL なので、少し大きめに出ています。実際の缶は、上の口のあたりがすぼまり、底が内側にへこんでいて、中身の上には少し空きもあるので、外形の円柱より中身は少なくなります。

円筒座標は、電線のまわりの電場や磁場（教材4「電磁気学」の、たとえば第6回「ガウスの法則」で扱う、無限に長い直線の電荷のまわりの電場）のように、**1 本の軸のまわりで同じことが起きる場面**で威力を発揮します。

## 球座標：球のまわりの座標

最後に、**球**に合う座標です。原点 O から点 P までの距離を $r$、$z$ 軸の正の向きから測った OP の角を $\theta$（シータ）、P を $xy$ 平面に落とした点の、$x$ 軸から反時計回りに測った角を $\varphi$（ファイ）とします。これが**球座標** $(r,\theta,\varphi)$ です。

$$
r\ge0,\qquad 0\le\theta\le\pi,\qquad 0\le\varphi<2\pi
$$

直角三角形を 2 回使うと、$x,y,z$ との関係が出ます。P の高さは $z=r\cos\theta$。P から $z$ 軸までの距離（円筒座標の $\rho$）は $\rho=r\sin\theta$ です。それを $x,y$ に分けると、

$$
x=r\sin\theta\cos\varphi,\qquad y=r\sin\theta\sin\varphi,\qquad z=r\cos\theta
$$

逆向きは

$$
r=\sqrt{x^2+y^2+z^2},\qquad \theta=\arccos\frac{z}{r},\qquad \varphi=\mathrm{arctan2}(y,x)
$$

です。$\theta$ は $0$ から $\pi$ の範囲なので、`np.arccos` が返す範囲（$0$〜$\pi$）とちょうど合います（`arccos` は象限の迷いがありません）。一方 $\varphi$ は、平面の極座標と同じ理由で `arctan2` を使います。

**記号についての注意**：この教材は、**物理でよく使う流儀**（$\theta$ が $z$ 軸からの角、$\varphi$ が $xy$ 平面の中の角）で書いています。数学の本では、$\theta$ と $\varphi$ の役割が入れかわっていることがよくあります。本や講義で球座標を見たら、まず「どちらが $z$ 軸からの角か」を確かめましょう。

```python
def to_spherical(x, y, z):
    """直交座標 (x, y, z) [m] から球座標 (r [m], theta [rad], phi [rad]) へ。
    theta は z 軸から測った角（0〜π）、phi は 0 以上 2π 未満"""
    r = np.sqrt(x**2 + y**2 + z**2)
    theta = np.arccos(z / r)                  # r = 0 のときは決まらない
    phi = np.arctan2(y, x) % (2 * np.pi)
    return r, theta, phi

def from_spherical(r, theta, phi):
    """球座標から直交座標へ"""
    return (r * np.sin(theta) * np.cos(phi),
            r * np.sin(theta) * np.sin(phi),
            r * np.cos(theta))

for p in [(1, 1, 1), (-1, 1, 0), (0, 0, 2), (0, 0, -2)]:
    r, th, ph = to_spherical(*p)
    back = from_spherical(r, th, ph)
    print(f"{p} → r = {r:.3f}、θ = {np.degrees(th):6.1f} 度、φ = {np.degrees(ph):6.1f} 度"
          f" → 戻すと ({back[0]:+.3f}, {back[1]:+.3f}, {back[2]:+.3f})")
```

$z$ 軸の上の点（$(0,0,2)$ と $(0,0,-2)$）では、$\theta=0^\circ$ と $180^\circ$ で、$\varphi$ は決まりません（$\varphi=0$ と出ていますが、どの値でもよい）。地球でいう北極と南極に、「経度」が決まらないのと同じです。

### 地球の緯度・経度との違い

球座標は、地球の緯度・経度とそっくりですが、1 点だけ違います。$\theta$ は**北極（$z$ 軸の正の向き）から**測った角ですが、緯度は**赤道から**測ります。北緯 $\lambda$ の地点は、北極から測ると $\theta=90^\circ-\lambda$ です。経度は $\varphi$ にあたり、東経は $\varphi>0$ です（西経は負の値、または $360^\circ$ から引く）。

| 場所 | 緯度（赤道から） | $\theta$（北極から） |
| --- | --- | --- |
| 北極 | 北緯 $90^\circ$ | $0^\circ$ |
| 赤道 | $0^\circ$ | $90^\circ$ |
| 南極 | 南緯 $90^\circ$（$-90^\circ$） | $180^\circ$ |

### 球座標の格子を描く

球座標で $r$ を一定にした面は**球面**です。球面の上では、$\theta$ 一定の線は**緯線**（$z$ 軸のまわりを回る円）、$\varphi$ 一定の線は**経線**（北極から南極へ向かう半円）になります。

```python
fig = plt.figure(figsize=(6, 6))
ax = fig.add_subplot(projection="3d")
R_sphere = 1.0
t = np.linspace(0, 2 * np.pi, 200)

for th_deg in range(30, 180, 30):                 # θ 一定：緯線
    th = np.radians(th_deg)
    ax.plot(R_sphere * np.sin(th) * np.cos(t), R_sphere * np.sin(th) * np.sin(t),
            R_sphere * np.cos(th) * np.ones_like(t), color="tab:blue", lw=1)
s = np.linspace(0, np.pi, 100)
for ph_deg in range(0, 360, 30):                  # φ 一定：経線
    ph = np.radians(ph_deg)
    ax.plot(R_sphere * np.sin(s) * np.cos(ph), R_sphere * np.sin(s) * np.sin(ph),
            R_sphere * np.cos(s), color="tab:orange", lw=1)

# 点 P (θ = 60 度、φ = 40 度) と、z 軸、xy 平面への射影
th_p, ph_p = np.radians(60), np.radians(40)
px, py, pz = from_spherical(R_sphere, th_p, ph_p)
ax.plot([0, px], [0, py], [0, pz], "k-")                       # 原点から P
ax.plot([0, 0], [0, 0], [0, 1.3], color="gray")               # z 軸
ax.plot([0, px], [0, py], [0, 0], "k--", lw=1)                 # xy 平面への射影
ax.scatter([px], [py], [pz], color="red", s=30)
ax.text(px, py, pz + 0.1, "P", fontsize=10)
ax.set_xlabel("x [m]")
ax.set_ylabel("y [m]")
ax.set_zlabel("z [m]")
ax.set_box_aspect((1, 1, 1))
ax.set_title("球座標の格子（青：θ 一定、橙：φ 一定）")
plt.show()
```

### 体積のかけら：なぜ $\sin\theta$ が付くのか

球座標の格子の 1 区画は、$r$ から $r+dr$、$\theta$ から $\theta+d\theta$、$\varphi$ から $\varphi+d\varphi$ に囲まれた、ほぼ直方体の小さなかけらです。3 辺の長さを順に調べます。

- **$r$ の方向**：$r$ が $dr$ だけ増えると、中心から外へ $dr$ だけ進みます。辺の長さは $dr$
- **$\theta$ の方向**：$\theta$ が $d\theta$ だけ増えると、半径 $r$ の円（経線）の上を、角 $d\theta$ だけ進みます。円弧の長さは $r\,d\theta$
- **$\varphi$ の方向**：$\varphi$ が $d\varphi$ だけ増えると、$z$ 軸のまわりを、角 $d\varphi$ だけ回ります。回る円の半径は、$z$ 軸からの距離 $\rho=r\sin\theta$ です。円弧の長さは $r\sin\theta\,d\varphi$

3 辺を掛けると、体積のかけらになります。

$$
\boxed{\,dV=dr\cdot r\,d\theta\cdot r\sin\theta\,d\varphi=r^2\sin\theta\,dr\,d\theta\,d\varphi\,}
$$

$r^2$ は、遠いほど、同じ角の範囲が広い面積になるから。$\sin\theta$ は、**$z$ 軸のまわりを回る円の半径が、$\theta$ によって違うから**です。地球で考えると分かりやすくなります。経度 $1^\circ$ の幅は、赤道ではおよそ $111\ \mathrm{km}$ ですが、北極に近づくにつれて狭くなり、北極点では $0$ になります。「$\varphi$ が同じ $d\varphi$ 動く」ときの実際の長さは、赤道（$\theta=90^\circ$、$\sin\theta=1$）で最大、極（$\theta=0$ や $\pi$、$\sin\theta=0$）で $0$ です。

単位は、$r^2\,dr$ が $\mathrm{m^3}$、角は単位がないので、体積の単位 $\mathrm{m^3}$ になっています。

なお、この「かけら」の見方は、$dr,d\theta,d\varphi$ が小さいときの近似ですが、足し合わせの極限をとると、正確な式になります。この回では、第16回の重積分の考え方に、そのまま乗せて使います。

### 球の体積と表面積

球の内側は、$0\le r\le R$、$0\le\theta\le\pi$、$0\le\varphi<2\pi$ と、やはり箱の範囲です。

```python
r, theta, phi, R = sp.symbols("r theta phi R", positive=True)
volume = sp.integrate(r**2 * sp.sin(theta), (r, 0, R), (theta, 0, sp.pi), (phi, 0, 2 * sp.pi))
print("球の体積 =", volume)

# 球面の面積：r = R に固定して、面積のかけら R^2 sinθ dθ dφ を足す
surface = sp.integrate(R**2 * sp.sin(theta), (theta, 0, sp.pi), (phi, 0, 2 * sp.pi))
print("球の表面積 =", surface)
```

球の体積は $\dfrac43\pi R^3$、表面積は $4\pi R^2$ と、公式どおりに出ました。手で確かめると、$\int_0^\pi\sin\theta\,d\theta=[-\cos\theta]_0^\pi=2$、$\int_0^{2\pi}d\varphi=2\pi$、$\int_0^Rr^2dr=R^3/3$ なので、体積は $\dfrac{R^3}{3}\times2\times2\pi=\dfrac{4\pi R^3}{3}$ です。

表面積の式は、$r=R$ の球面の上で、$dr$ を除いた面積のかけら $R\,d\theta\cdot R\sin\theta\,d\varphi$ を足したものです。体積を $R$ で微分すると $4\pi R^2$ で表面積になる（薄い皮の体積 = 表面積 × 厚さ）、という関係も合っています。

### やってみよう

体積の積分から `sp.sin(theta)` を取り除いた（$\sin\theta$ を掛けない）まちがった式で、体積を出してみましょう。$\dfrac{2\pi^2R^3}{3}$ のような、球の体積と違う式が出ます。$\sin\theta$ を忘れると、極のあたりのかけらの大きさを大きく見積もってしまうからです。

## この回の実例：緯度・経度から、東京とロンドンの距離を出す

球座標の変換が役に立つ身近な例として、地球上の 2 地点の最短距離（大円に沿った距離）を計算してみましょう。方法は次の通りです。

1. 緯度・経度を $(\theta,\varphi)$ に直す（$\theta=90^\circ-\text{緯度}$）
2. 地球を半径 $R_\mathrm{E}$ の球と見て、2 点を $x,y,z$ のベクトルにする（半径 1 の単位ベクトルでよい）
3. 2 つのベクトルの内積から、なす角 $\alpha$ を出す（第8回「内積と外積」）。$\cos\alpha=\boldsymbol u\cdot\boldsymbol v$
4. 球の上の距離は、半径 × 角（ラジアン）$=R_\mathrm{E}\,\alpha$

```python
def lat_lon_to_unit_vector(lat_deg, lon_deg):
    """緯度（北が正）・経度（東が正）[度] から、地球の中心から見た単位ベクトルへ"""
    theta = np.radians(90 - lat_deg)        # 北極から測った角
    phi = np.radians(lon_deg)
    return np.array(from_spherical(1.0, theta, phi))

R_earth = 6371e3        # 地球の平均半径 [m]（球とみなした近似。実際の地球は少し扁平）
tokyo = lat_lon_to_unit_vector(35.68, 139.69)       # 東京の緯度・経度（おおよその値）
london = lat_lon_to_unit_vector(51.51, -0.13)       # ロンドンの緯度・経度（おおよその値）

alpha = np.arccos(np.dot(tokyo, london))            # 2 点のなす角 [rad]
print(f"なす角 = {np.degrees(alpha):.2f} 度")
print(f"大円に沿った距離 = {R_earth * alpha / 1e3:.0f} km")
```

約 $9\,560\ \mathrm{km}$ と出ました。地球は完全な球ではなく、赤道の方向に少し膨らんでいます。その形（回転楕円体）で同じ 2 点の最短距離を計算すると約 $9\,580\ \mathrm{km}$ で、球とみなした計算との差は $0.3\%$ ほどです。球とみなすことによるずれは、どの 2 点でも $0.6\%$ より小さいので、距離の見当をつけるには球で十分です。なお、大円に沿った最短の道は、よく見る世界地図（メルカトル図法）の上では直線ではなく、北に膨らんだ曲線に見えます。

## 物理での使いどころ

この回で作った道具が、これから出会う場面を 3 つ見ておきます。どれも、今は結果だけ見れば十分で、本格的な計算は、それぞれの教材の回で行います。

### 点電荷のまわり（教材4「電磁気学」）

原点にある点電荷 $q$ のまわりの電場の強さは、$E=\dfrac{q}{4\pi\varepsilon_0r^2}$（$r$ は電荷からの距離）で、向きは中心から外向き（$q>0$ のとき）です。球座標なら、$E$ は $r$ だけの関数で、$\theta,\varphi$ に関係しません。このように**中心のまわりで同じ**（球対称な）場面は、球座標が最適です。教材4 第3回「電場：電荷のまわりの空間に力の場がある」、第4回「広がった電荷が作る電場（数学：面や立体で足し合わせる（重積分））」、第6回「ガウスの法則」で使います。

### 惑星の軌道（教材2「力学」）

太陽のまわりの惑星の軌道は、太陽を原点にして、$r$ と $\varphi$ で表すと、とても簡単な式になります。結果だけ書くと、

$$
r(\varphi)=\frac{p}{1+e\cos\varphi}
$$

です（$e$ は軌道のつぶれ具合を表す離心率、$p$ は軌道の大きさを決める長さ。教材2 第13回「万有引力と惑星の動き」、第18回「2つの天体の運動を1つにまとめて解く（二体問題とケプラーの法則）」で扱います）。角 $\varphi$ は、惑星が太陽に一番近づく点（近日点）の向きから測ります。$\varphi=0$ で $r$ が一番小さく（$r=p/(1+e)$）、$\varphi=\pi$ で一番大きく（$r=p/(1-e)$）なります。$e=0$ で円、$0<e<1$ で楕円です。$x,y$ で書くよりも、「太陽からの距離が向きによってどう変わるか」が、1 つの式で直接読めます。

```python
phi = np.linspace(0, 2 * np.pi, 400)

def orbit_r(phi, a, e):
    """太陽が焦点にある楕円の軌道 r(φ) [m]。a は長半径 [m]、e は離心率"""
    p = a * (1 - e**2)          # 半直弦（楕円の形から決まる長さ）[m]
    return p / (1 + e * np.cos(phi))

au = constants.au               # 1 天文単位 [m]（太陽と地球のおおよその平均距離、scipy.constants の値）
fig = plt.figure(figsize=(5.5, 5))
ax = fig.add_subplot(projection="polar")
ax.plot(phi, orbit_r(phi, au, 0.0167) / au, label="地球（e = 0.0167）")
ax.plot(phi, orbit_r(phi, au, 0.6) / au, label="e = 0.6 の例")
ax.set_title("軌道 r(φ)：太陽が原点（動径の単位は天文単位）")
ax.legend(loc="lower left", bbox_to_anchor=(0.9, 0.0))
plt.show()
```

地球の軌道（$e=0.0167$）は、ほとんど円です。$e=0.6$ の例は、太陽から遠い側（左）が大きく伸びた楕円になります。

### 原子の中の電子の雲（教材7「量子力学」）

水素原子で電子が一番低いエネルギーの状態（基底状態）にあるとき、電子が見つかる確率の密度（1 立方メートルあたり）は、原子核からの距離 $r$ だけで決まります。この確率の密度を $|\psi|^2$ と書きます（$\psi$（プサイ）は、電子の状態を表す「波動関数」という関数です）。結果だけ書くと、

$$
|\psi|^2=\frac{1}{\pi a_0^3}e^{-2r/a_0}\quad[\mathrm{m^{-3}}]
$$

です。$a_0=5.29\times10^{-11}\ \mathrm m$ は**ボーア半径**（`scipy.constants` の値）です。教材7 第18回「水素原子」で詳しく扱います。確率の密度は、核に近いほど大きいのですが、「$r$ から $r+dr$ の薄い球殻の中で見つかる確率」は、球座標の体積のかけらを使うと、$\theta,\varphi$ で積分して

$$
P(r)\,dr=|\psi|^2\cdot4\pi r^2\,dr
$$

です。$4\pi r^2dr$ は、薄い球殻の体積（表面積 × 厚さ）です。確率の密度は $r$ が大きいほど小さくなりますが、球殻の体積は $r^2$ で大きくなります。両者の積は、途中でピークを持ちます。

```python
a0 = constants.physical_constants["Bohr radius"][0]       # ボーア半径 [m]
r = np.linspace(0, 5 * a0, 500)
density = np.exp(-2 * r / a0) / (np.pi * a0**3)            # 確率の密度 [1/m^3]
shell = 4 * np.pi * r**2 * density                         # 球殻あたりの確率の密度 [1/m]

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
axes[0].plot(r / a0, density * a0**3)
axes[0].set_xlabel("r / a0")
axes[0].set_ylabel("密度 |ψ|² × a0³")
axes[0].set_title("核に近いほど濃い")
axes[1].plot(r / a0, shell * a0)
axes[1].set_xlabel("r / a0")
axes[1].set_ylabel("球殻あたり P(r) × a0")
axes[1].set_title("球殻で見ると r = a0 にピーク")
plt.tight_layout()
plt.show()

# 全部足すと確率 1 になるか（球座標の体積のかけらで）
# a0 は 10^-11 m ととても小さいので、r をメートルのまま 0〜∞ で quad に渡すと、
# 値のある所を見つけられずに 0 を返してしまう。x = r / a0 を変数にして積分する
# （dr = a0 dx なので、4π r^2 |ψ|^2 dr = 4 x^2 e^{-2x} dx）
total = integrate.quad(lambda x: 4 * x**2 * np.exp(-2 * x), 0, np.inf)[0]
print("全空間で足した確率 =", total)
print("ピークの位置 r / a0 =", r[np.argmax(shell)] / a0)
```

確率を全部足すと $1$ になります。球座標のかけらを使えば、$\theta,\varphi$ の積分が $4\pi$ で一気に終わり、$r$ の 1 変数の積分になるのです。電子が最も見つかりやすい殻の半径は $r=a_0$ で、**確率の密度が最大の場所（核）とは違う場所**です。これは、球座標のかけらの $r^2$ が効いている、よい例です。

## モンテカルロ法で、球の体積を出す

第16回「面や立体で足し合わせる（重積分）」のモンテカルロ法で、半径 $R=1\ \mathrm m$ の球の体積を求めてみます。1 辺 2 m の立方体（体積 $8\ \mathrm{m^3}$）の中に、一様に点を打ち、球の内側に入った割合から体積を出します。式の答え $\frac43\pi=4.18879\ldots\ \mathrm{m^3}$ と比べます。

```python
rng = np.random.default_rng(0)
true_volume = 4 * np.pi / 3                           # 式の答え [m^3]

for N in [100, 10_000, 1_000_000]:
    pts = rng.uniform(-1, 1, size=(N, 3))             # 立方体の中の一様な点
    inside = np.sum(pts**2, axis=1) <= 1              # x^2 + y^2 + z^2 ≤ 1 の内側か
    v_est = 8 * np.mean(inside)                       # 体積 = 立方体の体積 × 内側の割合
    print(f"N = {N:>9,d}：{v_est:.4f} m^3（式との差 {v_est - true_volume:+.4f}）")
```

1 回の結果は、乱数の偶然でずれます。そこで、点の数 $N$ ごとに 200 回やり直し、差の大きさ（標準偏差）が $N$ でどう減るかを見ます。

```python
Ns = np.array([10, 100, 1_000, 10_000, 100_000])
spread = []
for N in Ns:
    estimates = [8 * np.mean(np.sum(rng.uniform(-1, 1, size=(N, 3))**2, axis=1) <= 1)
                 for _ in range(200)]
    spread.append(np.std(estimates))
    print(f"N = {N:>7,d}：200 回の平均 {np.mean(estimates):.4f}、ばらつき {spread[-1]:.4f}")

# 第16回と同じ考え方による予想：内側に入る確率 p = (4π/3)/8 から、ばらつき = 8 √(p(1-p)/N)
p = true_volume / 8
fig, ax = plt.subplots(figsize=(5.5, 4))
ax.loglog(Ns, spread, "o-", label="モンテカルロ法（200 回のばらつき）")
ax.loglog(Ns, 8 * np.sqrt(p * (1 - p) / Ns), "--", label="8 √(p(1-p)/N)（予想）")
ax.set_xlabel("点の数 N")
ax.set_ylabel("体積の推定値のばらつき [m³]")
ax.legend()
plt.show()
```

ばらつきは傾き $-1/2$ の直線にのります。**点を 100 倍にして、やっと誤差が 10 分の 1** です。この遅さは、第16回「面や立体で足し合わせる（重積分）」で見たとおりです。一方、球座標を使うと、$\int_0^R\!\int_0^\pi\!\int_0^{2\pi}r^2\sin\theta\ d\varphi\,d\theta\,dr$ が暗算で正確に終わりました。**座標を問題に合わせると、数値の力技に頼らなくてよい**のです。モンテカルロ法は、範囲が複雑で、座標をうまく選べないときの手段として覚えておきましょう。

### やってみよう

球の半径を $1$ から $2$ に変えて（立方体も $-2$ から $2$、体積 $64$）、同じ計算をしてみましょう。$4\pi\cdot2^3/3=33.51\ \mathrm{m^3}$ に近づくでしょうか。半径を 2 倍にすると、体積は何倍になるか（$R^3$ に比例）も確かめましょう。

## 例題

### 問1：座標を行き来する（値を変えるだけ）

1. 点 $(x,y)=(-3,\,-3)\ \mathrm m$ を極座標 $(r,\varphi)$ で表してください（$\varphi$ は度で、$0^\circ$ 以上 $360^\circ$ 未満）
2. 球座標で $r=2\ \mathrm m$、$\theta=120^\circ$、$\varphi=45^\circ$ の点を、$x,y,z$ で表してください。この点は $xy$ 平面の上か下か、答えを出す前に見当をつけ、結果と合うか確かめてください

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを 1 つだけください。点 (-3, -3) の角度を NumPy で求めるとき、arctan と arctan2 でどう結果が違うか、確かめ方を教えてください」

### 問2：円板の質量（極座標で積分する）

半径 $R=0.5\ \mathrm m$ の円板があり、面密度が中心からの距離 $r$ によって $\sigma(r)=\sigma_0\left(1-\dfrac rR\right)$（$\sigma_0=2\ \mathrm{kg/m^2}$）と変わります（中心が重く、縁で $0$）。

1. 極座標で、質量 $M=\iint\sigma\,dA$ を、SymPy で求めてください
2. 面密度が一定 $\sigma_0$ の円板の質量と比べて、何倍になりますか。その値になる理由を、ことばで考えてください

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを 1 つだけください。極座標で円板全体を足し合わせるとき、積分の範囲と、面積のかけらの式をどう書けばよいですか」

### 問3：円錐の体積（円筒座標で積分する）

底面の半径が $R$、高さが $h$ の円錐（先がとがった形）の体積を、円筒座標で求めてください。軸の上に頂点があり、高さ $z$ の所の断面の半径は $\rho_\mathrm{max}(z)=R\left(1-\dfrac zh\right)$（$0\le z\le h$）です。

1. 積分の範囲を書き（$z$ を決めたとき $\rho$ はどこまでか）、SymPy で計算してください
2. 答えが、円柱の体積 $\pi R^2h$ の何分の 1 か調べてください

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを 1 つだけください。円筒座標で、z を決めたときの ρ の範囲が z で変わるとき、積分の順番はどうすればよいですか」

### 問4：水素原子の電子は、どこにいる？（球座標で考えて書く）

水素原子の基底状態で、電子が見つかる確率の密度は $|\psi|^2=\dfrac{1}{\pi a_0^3}e^{-2r/a_0}$ でした。原子核を中心とする半径 $2a_0$ の球の内側で、電子が見つかる確率を求めてください。

1. 球座標で $\iiint|\psi|^2\,dV$ を、範囲を $0\le r\le2a_0$ として、SymPy で求めてください（$a_0$ は記号のままで、答えが $a_0$ によらないことを確かめる）
2. 半径 $a_0$ の球の内側の確率も出して、$2a_0$ までの確率と比べてください。電子が見つかる確率は、どれくらいが $r<2a_0$ に入っていますか

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを 1 つだけください。球座標で、r だけに依存する関数を球の内側で積分するとき、θ と φ の積分はどうなりますか」

## この回のポイント

- 問題の形に合った座標を選ぶと式が簡単になる。平面の極座標 $(r,\varphi)$、円筒座標 $(\rho,\varphi,z)$、球座標 $(r,\theta,\varphi)$ は、円・円柱・球に合う座標。角を求めるときは `arctan2` を使い、象限と角の範囲に気をつける
- 小さなかけらの大きさは、座標の格子に沿った辺の長さの積で決まる。極座標は $r\,dr\,d\varphi$、円筒座標は $\rho\,d\rho\,d\varphi\,dz$、球座標は $r^2\sin\theta\,dr\,d\theta\,d\varphi$。$r$ や $\sin\theta$ は、円弧の長さが半径に比例するために付く
- 円の面積、球の体積 $\frac43\pi R^3$ と表面積 $4\pi R^2$、ガウス積分 $\sqrt\pi$ が、範囲が箱の形の積分になって簡単に出る。球座標の $\theta$ は北極から測る（緯度は赤道から測る）。本によって記号が違うので、確かめて読む

## 解答

### 問1の解答

```python
r1, phi1 = to_polar(-3.0, -3.0)
print(f"(1) r = {r1:.4f} m、φ = {np.degrees(phi1):.1f} 度")

x2, y2, z2 = from_spherical(2.0, np.radians(120), np.radians(45))
print(f"(2) ({x2:.4f}, {y2:.4f}, {z2:.4f}) m")
```

(1) $r=3\sqrt2\approx4.243\ \mathrm m$、$\varphi=225^\circ$ です（左下の点です。`np.arctan(y / x)` だと $45^\circ$ が出て、向きが逆になるので注意）。(2) $x=2\sin120^\circ\cos45^\circ\approx1.2247$、$y\approx1.2247$、$z=2\cos120^\circ=-1\ \mathrm m$ です。$\theta=120^\circ$ は北極（$z$ 軸の正の向き）から $90^\circ$ より先まで進んだ角なので、$xy$ 平面より下です。$z<0$ と合います。

### 問2の解答

```python
r, phi = sp.symbols("r phi", positive=True)
R_d, sigma0 = sp.Rational(1, 2), 2                   # 半径 [m]、σ0 [kg/m^2]
sigma_r = sigma0 * (1 - r / R_d)
mass = sp.integrate(sigma_r * r, (r, 0, R_d), (phi, 0, 2 * sp.pi))
mass_uniform = sigma0 * sp.pi * R_d**2
print("M =", mass, "kg =", float(mass), "kg")
print("一定の面密度 σ0 のときの質量 =", mass_uniform, "kg")
print("比 =", sp.simplify(mass / mass_uniform))
```

(1) $M=\dfrac{\pi\sigma_0R^2}{3}=\dfrac{\pi}{6}\approx0.5236\ \mathrm{kg}$ です。(2) 一定の面密度のときの質量 $\pi\sigma_0R^2=\pi/2\approx1.571\ \mathrm{kg}$ の $\dfrac13$ 倍です。縁に近いほど軽くなり、しかも面積のかけらは外側ほど大きいので、軽い所が大きな面積を占めて、質量が小さくなるためです。

### 問3の解答

```python
rho, phi, z, R, h = sp.symbols("rho phi z R h", positive=True)
vol_cone = sp.integrate(rho, (rho, 0, R * (1 - z / h)), (phi, 0, 2 * sp.pi), (z, 0, h))
print("円錐の体積 =", sp.simplify(vol_cone))
print("円柱との比 =", sp.simplify(vol_cone / (sp.pi * R**2 * h)))
```

(1) $0\le z\le h$、$0\le\varphi<2\pi$、$0\le\rho\le R(1-z/h)$ です。内側の $\rho$ の範囲が $z$ で変わるので、$\rho$、$\varphi$、$z$ の順に積分します。結果は $\dfrac{\pi R^2h}{3}$ です。(2) 円柱の $\dfrac13$ です。三角錐の体積が「底面積 × 高さ ÷ 3」だったのと同じ形です。

### 問4の解答

```python
r, a0 = sp.symbols("r a0", positive=True)
theta, phi = sp.symbols("theta phi", positive=True)
psi2 = sp.exp(-2 * r / a0) / (sp.pi * a0**3)

def prob_within(radius):
    return sp.simplify(sp.integrate(psi2 * r**2 * sp.sin(theta),
                                    (r, 0, radius), (theta, 0, sp.pi), (phi, 0, 2 * sp.pi)))

p2, p1 = prob_within(2 * a0), prob_within(a0)
print("r < 2 a0：", p2, "=", float(p2))
print("r <   a0：", p1, "=", float(p1))
```

(1) $P(r<2a_0)=1-13e^{-4}\approx0.762$ です。$a_0$ は答えに残りません。$r/a_0$ だけで決まるからです。(2) $P(r<a_0)=1-5e^{-2}\approx0.323$ です。電子は、$a_0$ より内側には約 $32\%$、$2a_0$ より内側には約 $76\%$ の確率でいます。つまり、水素原子の電子の雲は、ボーア半径の数倍の範囲にほぼ収まっています。

次の回：第18回「場所ごとに決まる量（スカラー場とベクトル場）を絵にする」
