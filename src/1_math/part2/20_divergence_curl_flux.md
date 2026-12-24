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

# 教材1「物理のための数学」第2部 第20回　湧き出しと渦（発散と回転）と、面を貫く量（面積分）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/1_math/part2/20_divergence_curl_flux.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

**この回でできるようになること**

- ベクトル場の**発散**（湧き出し・吸い込み）と**回転**（渦）を、小さな箱から出入りする量・小さな輪を一周する量として説明し、式 $\nabla\cdot\vec F$、$\nabla\times\vec F$ を SymPy で出して、数値の計算と照らし合わせられる
- 流れや電場が**面を貫く量**（面積分）を、面を小さな平面片に切って足す計算としてコードで出せる（蛇口の水、窓を通る雨、点電荷を囲む球面）
- 「回転が 0 でも、穴のまわりを一周すると 0 にならない」場（原点のまわりの渦）を数値で確かめ、第19回「坂の向き（勾配）と、線に沿って足す（線積分）」が先送りした問いに答えられる

**先に済ませておく回**：第8回「内積と外積」、第14回「変数が2つ以上の関数と偏微分」、第16回「面や立体で足し合わせる（重積分）」、第17回「円や球に合った座標（極座標・円筒座標・球座標）」、第18回「場所ごとに決まる量（スカラー場とベクトル場）を絵にする」、第19回「坂の向き（勾配）と、線に沿って足す（線積分）」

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

## 蛇口の水と、お風呂の渦

蛇口から出る水は、口から**湧き出して**いきます。浴槽の栓を抜くと、水は排水口へ**吸い込まれ**ながら、くるくると**渦**を巻きます。どちらも「水の流れ」というベクトル場（第18回「場所ごとに決まる量（スカラー場とベクトル場）を絵にする」）ですが、矢印の様子は違います。湧き出しでは矢印が点から外へ広がり、渦では矢印が点のまわりを回ります。

この回では、場の「湧き出しの強さ」と「渦の強さ」を、場所ごとの**数**として測る道具を作ります。

- **発散**：その場所から、外へ出ていく量（湧き出し）
- **回転**：その場所のまわりを、回る量（渦）

そして後半では、流れが**面を通り抜ける量**（蛇口から出る水の量、窓にあたる雨の量、電場が面を貫く量）を足し合わせます。

どれも、教材4「電磁気学」でマクスウェルの方程式を読むときの土台になります。この回の回転（平面の場ではその $z$ 成分）は、第19回で出てきた偏微分の「ずれ」と同じものです。

## 発散：小さな箱から出ていく量

平面のベクトル場 $\vec F=(F_x,F_y)$ を、水の流れ（速度の場）だと思います。ある点 $(x_0,y_0)$ のまわりに、辺の長さ $h$ の小さな正方形の箱を置き、**箱から外へ出ていく量**を数えます。

- 右の辺：流れが外向き（$+x$ 向き）なら出る。出る量は、およそ $F_x\times h$（$F_x$ は右の辺の位置 $x_0+h/2$ での値）
- 左の辺：外向きは $-x$ 向きなので、出る量は $-F_x\times h$（左の辺 $x_0-h/2$ での $F_x$ を使う）
- 上の辺と下の辺も同じで、$F_y$ を使う

右と左を足すと、$h\,[F_x(x_0+h/2)-F_x(x_0-h/2)]$ です。$h$ が小さければ、かっこの中は偏微分を使って $\dfrac{\partial F_x}{\partial x}\,h$ と書けます（第14回）。上下も同じなので、

$$
\text{箱から出る量}\approx\left(\frac{\partial F_x}{\partial x}+\frac{\partial F_y}{\partial y}\right)h^2
$$

です。$h^2$ は箱の面積ですから、面積で割って $h\to0$ にした値を**発散**（divergence）といいます。

$$
\operatorname{div}\vec F=\nabla\cdot\vec F=\frac{\partial F_x}{\partial x}+\frac{\partial F_y}{\partial y}\qquad\left(\text{3 次元なら }+\frac{\partial F_z}{\partial z}\right)
$$

$\nabla\cdot\vec F$ と書くのは、$\nabla=(\partial/\partial x,\ \partial/\partial y,\ \partial/\partial z)$ を、ベクトルのように見て内積（第8回）をとった形だからです。**ベクトル場を渡すと、スカラー場が返ってきます**（第19回の勾配は、スカラー場からベクトル場でした）。

単位は、$\vec F$ が速度 [m/s] なら、「箱から出る量 [m²/s]（奥行き 1 m の板と考える）÷ 面積 [m²]」で $1/\mathrm s$ です。3 次元なら「体積あたり、1 秒あたりに湧き出す体積」で、同じく $1/\mathrm s$ になります。

数値で確かめましょう。練習用の場 $\vec F=(x^3y,\ xy^3)$（単位は省きます）で、点 $(1,2)$ のまわりの箱から出る量を、辺ごとに細かく区切って足します。

```python
def box_outflow(field, x0, y0, h, m=50):
    # 中心 (x0, y0)、一辺 h の正方形の箱から、外へ出ていく量。各辺を m 個に区切って、真ん中の値 × 長さ を足す
    s = (np.arange(m) + 0.5) / m * h - h / 2          # 辺の上の、区間の真ん中の位置（中心からの差）
    dl = h / m
    ones = np.ones(m)
    right = np.sum(field(x0 + h / 2 * ones, y0 + s)[0]) * dl      # 右の辺：外向きは +x
    left = -np.sum(field(x0 - h / 2 * ones, y0 + s)[0]) * dl      # 左の辺：外向きは -x
    top = np.sum(field(x0 + s, y0 + h / 2 * ones)[1]) * dl        # 上の辺：外向きは +y
    bottom = -np.sum(field(x0 + s, y0 - h / 2 * ones)[1]) * dl    # 下の辺：外向きは -y
    return right + left + top + bottom

def practice_field(x, y):
    # 練習用の場 (x³y, xy³)
    return x**3 * y, x * y**3

x_s, y_s = sp.symbols("x_s y_s", real=True)
Fx_s, Fy_s = x_s**3 * y_s, x_s * y_s**3
div_s = sp.diff(Fx_s, x_s) + sp.diff(Fy_s, y_s)
print("発散の式：", sp.simplify(div_s), "  点 (1, 2) での値：", div_s.subs({x_s: 1, y_s: 2}))

print("箱の一辺 h | 箱から出る量 ÷ 面積")
for h in [1.0, 0.5, 0.1, 0.01]:
    print(f"{h:10.2f} | {box_outflow(practice_field, 1.0, 2.0, h) / h**2:.5f}")
```

箱を小さくするほど、「出る量 ÷ 面積」は、偏微分から出した値 $3x^2y+3xy^2=18$ に近づきます。発散は、**その場所の「湧き出しの密度」**です。

- 発散が正：その場所から、外へ流れ出ている（湧き出し）
- 発散が負：その場所へ、流れ込んでいる（吸い込み）
- 発散が $0$：入る量と出る量が等しい

水は、ほとんど縮まないので、水の流れは、蛇口の口のような湧き出し口や排水口以外では、発散が $0$ です。空気の流れは、密度が変わりうるので、発散が $0$ とは限りません。電場や重力の場は、流れではありませんが、同じ数学が使えます。

3 次元の発散も、同じ形です。SymPy で、第18回の点電荷の電場と同じ形の場 $\vec E\propto(x,y,z)/r^3$ の発散を出してみます。

```python
x, y, z = sp.symbols("x y z", real=True)
coords3 = (x, y, z)

def divergence(F, coords):
    # ベクトル場 F（成分のリスト）の発散 ∂Fx/∂x + ∂Fy/∂y + ...
    return sp.simplify(sum(sp.diff(Fi, c) for Fi, c in zip(F, coords)))

def curl3(F, coords):
    # 3 次元のベクトル場の回転（3 成分のリスト）
    X, Y, Z = coords
    Fx, Fy, Fz = F
    return [sp.simplify(sp.diff(Fz, Y) - sp.diff(Fy, Z)),
            sp.simplify(sp.diff(Fx, Z) - sp.diff(Fz, X)),
            sp.simplify(sp.diff(Fy, X) - sp.diff(Fx, Y))]

r3 = sp.sqrt(x**2 + y**2 + z**2)
point_source = [x / r3**3, y / r3**3, z / r3**3]         # 原点の点電荷の電場と同じ形（定数は省く）
print("点電荷の形の場 (x, y, z)/r³ の発散：", divergence(point_source, coords3))
print("湧き出す場 (x, y, z) の発散：       ", divergence([x, y, z], coords3))
```

$(x,y,z)$ は、原点から外へまっすぐ広がる場で、どこでも発散は $3$ です。ところが、点電荷の場 $(x,y,z)/r^3$ は、**原点以外のどこでも発散が $0$** です。外へ広がる矢印が、離れるほど弱くなる（逆二乗則）ので、ちょうど出入りが釣り合います。「電荷のある所だけが湧き出し」になっていることは、後で、面を貫く量で確かめます。

## 回転：小さな輪を一周する量

次に、渦を測ります。点 $(x_0,y_0)$ のまわりに、同じ小さな正方形の輪を置き、**反時計回りに一周**したときの、$\vec F\cdot d\vec r$ の合計（第19回の線積分）を数えます。

- 下の辺（左から右へ）：およそ $F_x\times h$（下の辺 $y_0-h/2$ での値）
- 上の辺（右から左へ）：およそ $-F_x\times h$（上の辺 $y_0+h/2$ での値）
- 右の辺（下から上へ）：およそ $F_y\times h$
- 左の辺（上から下へ）：およそ $-F_y\times h$

上と下を足すと $-h\,[F_x(y_0+h/2)-F_x(y_0-h/2)]\approx-\dfrac{\partial F_x}{\partial y}h^2$、右と左は $\dfrac{\partial F_y}{\partial x}h^2$ なので、

$$
\text{一周する量}\approx\left(\frac{\partial F_y}{\partial x}-\frac{\partial F_x}{\partial y}\right)h^2
$$

です。面積 $h^2$ で割って $h\to0$ にした値が、**回転**（curl）の $z$ 成分です。第19回で「ずれ」と呼んだ量と、同じものです。

$$
(\operatorname{rot}\vec F)_z=(\nabla\times\vec F)_z=\frac{\partial F_y}{\partial x}-\frac{\partial F_x}{\partial y}
$$

3 次元では、回転は**ベクトル**になります。$x,y,z$ の 3 つの向きの輪で測った 3 つの値を並べます。

$$
\nabla\times\vec F=\left(\frac{\partial F_z}{\partial y}-\frac{\partial F_y}{\partial z},\ \ \frac{\partial F_x}{\partial z}-\frac{\partial F_z}{\partial x},\ \ \frac{\partial F_y}{\partial x}-\frac{\partial F_x}{\partial y}\right)
$$

向きは、輪を回る向きに右ねじを回したとき、ねじが進む向きです。$z$ 成分は、$xy$ 平面にある輪を、$z$ 軸の正の側から見て反時計回りに回るときに正です。

数値で確かめましょう。同じ練習用の場 $(x^3y,\ xy^3)$ の、点 $(1,2)$ のまわりの輪です（コードの中の $\oint$（∮）は、「閉じた道を一周して足す」という積分の記号です）。

```python
def box_circulation(field, x0, y0, h, m=50):
    # 中心 (x0, y0)、一辺 h の正方形の輪を、反時計回りに一周する量 ∮ F・dr
    s = (np.arange(m) + 0.5) / m * h - h / 2
    dl = h / m
    ones = np.ones(m)
    bottom = np.sum(field(x0 + s, y0 - h / 2 * ones)[0]) * dl        # 下の辺：+x へ進む
    right = np.sum(field(x0 + h / 2 * ones, y0 + s)[1]) * dl         # 右の辺：+y へ進む
    top = -np.sum(field(x0 + s, y0 + h / 2 * ones)[0]) * dl          # 上の辺：-x へ進む
    left = -np.sum(field(x0 - h / 2 * ones, y0 + s)[1]) * dl         # 左の辺：-y へ進む
    return bottom + right + top + left

curl_z_s = sp.diff(Fy_s, x_s) - sp.diff(Fx_s, y_s)
print("回転の z 成分の式：", sp.simplify(curl_z_s), "  点 (1, 2) での値：", curl_z_s.subs({x_s: 1, y_s: 2}))

print("輪の一辺 h | 一周する量 ÷ 面積")
for h in [1.0, 0.5, 0.1, 0.01]:
    print(f"{h:10.2f} | {box_circulation(practice_field, 1.0, 2.0, h) / h**2:.5f}")
```

偏微分から出した値 $y^3-x^3=7$ に近づきます。

水の流れなら、回転は**小さな水車**で分かります。流れの中に、軸を $z$ 向きにした小さな水車を浮かべたとき、水車が回る向きと速さが回転で決まります（水車の角速度は、回転の $z$ 成分の半分です）。反時計回りに回れば回転の $z$ 成分は正、時計回りなら負、回らなければ $0$ です。流れが一定の角速度 $\omega$ で、剛体のようにくるくる回っている場（$\vec v=\omega\,(-y,\ x)$）では、$\nabla\times\vec v$ の $z$ 成分は $2\omega$、つまり**角速度の 2 倍**になります。

4 つの場を並べて、発散と回転を比べます。SymPy で出した値を、図の題に入れます。

```python
fields = {
    "湧き出す場 (x, y)":        (x_s, y_s),
    "回る場 (-y, x)":           (-y_s, x_s),
    "ずれる流れ (y, 0)":        (y_s, sp.Integer(0)),
    "湧き出しながら回る場 (x-y, x+y)": (x_s - y_s, x_s + y_s),
}

xs = np.linspace(-2, 2, 9)
XS, YS = np.meshgrid(xs, xs)

fig, axes = plt.subplots(1, 4, figsize=(15, 3.9))
for ax, (name, (Fx_e, Fy_e)) in zip(axes, fields.items()):
    div_e = sp.simplify(sp.diff(Fx_e, x_s) + sp.diff(Fy_e, y_s))
    curl_e = sp.simplify(sp.diff(Fy_e, x_s) - sp.diff(Fx_e, y_s))
    f = sp.lambdify((x_s, y_s), [Fx_e, Fy_e], "numpy")
    U, V = f(XS, YS)
    ax.quiver(XS, YS, U + 0 * XS, V + 0 * XS, angles="xy", color="tab:blue")
    ax.set_title(f"{name}\n発散 {div_e}、回転の z 成分 {curl_e}", fontsize=9)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
axes[0].set_ylabel("y [m]")
plt.tight_layout()
plt.show()
```

- 湧き出す場：矢印は原点から外へ。発散 $2$、回転 $0$
- 回る場：矢印は原点のまわりを回る（第19回の回る場）。発散 $0$、回転 $2$（角速度 $\omega=1$ の 2 倍）
- ずれる流れ $(y,0)$：どの矢印もまっすぐ $x$ 向きで、回って**いない**ように見えますが、回転は $-1$ です。上のほうほど速い流れの中に水車を置くと、上側が強く押され、下側が弱く押されるので、**時計回りに回る**からです。矢印の向きが曲がっていなくても、場所による速さの違いで、回転が生まれます
- 4 つ目は、湧き出しと渦が重なった場で、発散も回転も $2$

発散と回転は別々の量で、どちらか一方だけが $0$ にも、両方が $0$ にもなれます。

## 微分の公式：勾配の回転は 0、回転の発散は 0

第19回で、「保存力（勾配から作れる力）なら、ずれが $0$」と見ました。これを、SymPy で、一般の関数 $U(x,y,z)$ について確かめます。

```python
U = sp.Function("U")(x, y, z)
grad_U = [sp.diff(U, c) for c in coords3]
print("勾配の回転 ∇×(∇U) =", curl3(grad_U, coords3))

Fx_g, Fy_g, Fz_g = [sp.Function(n)(x, y, z) for n in ("Fx", "Fy", "Fz")]
print("回転の発散 ∇·(∇×F) =", divergence(curl3([Fx_g, Fy_g, Fz_g], coords3), coords3))
```

どんな $U$、どんな $\vec F$ でも、$\nabla\times(\nabla U)=\vec 0$ と、$\nabla\cdot(\nabla\times\vec F)=0$ です（偏微分の順番を入れかえても同じ、という第14回の性質から出ます）。

- 勾配から作れる場（保存力、静電場）は、回転が $0$
- 回転として作れる場は、発散が $0$。磁場は、湧き出し口が見つかっていないので、発散が $0$ になっています（教材4「電磁気学」第2部 第20回「数学：湧き出しと渦（発散と回転）」）

## 面を貫く量：蛇口の水を数える

ここからは、場が**面を通り抜ける量**（**流束**、flux。「りゅうそく」）を足します。まず、一番簡単な場合です。

蛇口の口の内径を $1.5\ \mathrm{cm}$ と仮定し、毎分 $8\ \mathrm L$ の水が出ているとします。口を通る水の量は、「速さ × 口の面積」です。

```python
Q = 8e-3 / 60                         # 流量 [m³/s]（毎分 8 L）
d_mouth = 1.5e-2                      # 蛇口の口の内径 [m]（仮定）
area_mouth = np.pi * (d_mouth / 2)**2
print(f"流量 {Q:.3e} m³/s、口の面積 {area_mouth:.3e} m²  →  水の平均の速さ {Q / area_mouth:.2f} m/s")
```

水は口の面に**直角に**出ていきます。もし面を傾けたら、通り抜ける量はどうなるでしょうか。一様な流れ $\vec v$ [m/s] の中に、面積 $A$ [m²] の平らな枠を置きます。枠の面に直角な長さ 1 の向き（**法線**、ほうせん）を $\hat n$ とすると、1 秒間に枠を通り抜ける体積は、

$$
\Phi=\vec v\cdot\hat n\,A=v\,A\cos\alpha\quad[\mathrm m^3/\mathrm s]
$$

です（$\alpha$ は、流れと法線の間の角）。流れが枠に直角なら最大、枠と平行（$\alpha=90^\circ$）なら $0$ です。第8回の内積が、ここでも使えます。

場所ごとに流れが違い、面が曲がっていても、面を小さな平面片に切れば、1 片ごとには「ほぼ一様、ほぼ平ら」とみなせます。足し合わせた

$$
\Phi=\iint_S\vec F\cdot\hat n\,dS
$$

を**面積分**といいます（$S$ は面、$dS$ は小さな面積、$\hat n$ は各片の法線）。第19回の線積分が「線を切って $\vec F\cdot d\vec r$ を足す」だったのと同じ形で、「面を切って $\vec F\cdot\hat n\,dS$ を足す」ものです。閉じた面（球の表面のように、内と外を分ける面）では、法線は**外向き**にとり、外へ出る量を正とします。

コードでは、平行四辺形の面（辺が $\vec u,\vec v$）を細かく切って足します。法線は $\vec u\times\vec v$（第8回の外積）の向き、面積は $|\vec u\times\vec v|$ です。

```python
def flux_through_parallelogram(field, corner, u, v, n=40):
    # 角 corner から、辺 u, v で張られる平行四辺形を n×n に切り、各片の真ん中の F・(法線) × 面積 を足す
    corner, u, v = (np.asarray(a, dtype=float) for a in (corner, u, v))
    cross = np.cross(u, v)
    area_total = np.linalg.norm(cross)
    normal = cross / area_total                              # 法線（u × v の向き）
    s = (np.arange(n) + 0.5) / n
    S, T = np.meshgrid(s, s)
    px = corner[0] + S * u[0] + T * v[0]
    py = corner[1] + S * u[1] + T * v[1]
    pz = corner[2] + S * u[2] + T * v[2]
    fx, fy, fz = field(px, py, pz)
    return np.sum(fx * normal[0] + fy * normal[1] + fz * normal[2]) * area_total / n**2

def stream_up(x, y, z):
    # 一様な流れ：上向き（+z）に 2 m/s
    return 0 * x, 0 * x, 2.0 + 0 * x

# 1 m × 1 m の枠を、y 軸のまわりに傾ける。傾き 0° は水平（法線が上向き）
print("枠の傾き | 通り抜ける量 [m³/s] | v A cos(傾き)")
for deg in [0, 30, 60, 90]:
    a = np.radians(deg)
    u = (np.cos(a), 0.0, -np.sin(a))            # 枠の辺 1（傾けた向き）
    v = (0.0, 1.0, 0.0)                          # 枠の辺 2
    phi = flux_through_parallelogram(stream_up, (0, 0, 0), u, v)
    print(f"{deg:5d}° | {phi:18.4f} | {2.0 * 1.0 * np.cos(a):.4f}")
```

$u\times v$ の向きは、傾き $0^\circ$ で $+z$ です。傾けるたびに、通り抜ける量が $\cos$ で減り、$90^\circ$（流れと平行）で $0$ になります。式どおりです。

流れが場所で変わる例も見ます。まっすぐな細い管の中を、水が乱れずにゆっくり流れるとき（管の入り口から十分離れた所）、水の速さは、管の中心で最速で、壁に近づくほど遅くなり、壁では $0$ になります（水の粘り気で決まる、放物線の形の分布です）。管の半径を $a$、中心の速さを $v_0$ として

$$
v(r)=v_0\left(1-\frac{r^2}{a^2}\right)
$$

のとき、管の断面を通る量を、極座標（第17回）で足します（$dA=r\,dr\,d\varphi$）。

```python
a_tube = 5e-3          # 管の半径 [m]（内径 1 cm）
v0 = 0.10              # 中心の速さ [m/s]

def tube_speed(r):
    # 管の中心から r の所の水の速さ [m/s]（放物線の分布）
    return v0 * (1 - (r / a_tube)**2)

nr, nphi = 400, 8
r_mid = (np.arange(nr) + 0.5) / nr * a_tube
dr = a_tube / nr
dphi = 2 * np.pi / nphi
flux_tube = np.sum(tube_speed(r_mid) * r_mid) * dr * dphi * nphi        # φ の向きには変わらないので nphi 回足すだけ
print(f"断面を通る量：{flux_tube:.4e} m³/s = {flux_tube * 1e3 * 60:.3f} L/min")
print(f"理論値 π a² v0 / 2 = {np.pi * a_tube**2 * v0 / 2:.4e} m³/s（平均の速さは中心の半分）")
```

平均の速さは中心の速さの半分になり、通り抜ける量は $\pi a^2v_0/2$ です。コードの答えは、この値と合います。

## 球面を貫く量：点電荷の場

曲がった面の面積分をやります。半径 $R$ の球面を、第17回の球座標 $(\theta,\varphi)$ で小さな片に切ります。$\theta$ 方向の幅は $R\,d\theta$、$\varphi$ 方向の幅は $R\sin\theta\,d\varphi$ なので、面積は $dS=R^2\sin\theta\,d\theta\,d\varphi$、外向きの法線は、中心から外へ向かう単位ベクトルです。

```python
def sphere_flux(field, radius, center=(0.0, 0.0, 0.0), n_theta=200, n_phi=400):
    # 中心 center、半径 radius の球面を、外向きに貫く量 ∬ F・n dS を、(θ, φ) の格子の真ん中の値で足す
    th = (np.arange(n_theta) + 0.5) / n_theta * np.pi
    ph = (np.arange(n_phi) + 0.5) / n_phi * 2 * np.pi
    TH, PH = np.meshgrid(th, ph, indexing="ij")
    nx, ny, nz = np.sin(TH) * np.cos(PH), np.sin(TH) * np.sin(PH), np.cos(TH)     # 外向きの単位法線
    fx, fy, fz = field(center[0] + radius * nx, center[1] + radius * ny, center[2] + radius * nz)
    dS = radius**2 * np.sin(TH) * (np.pi / n_theta) * (2 * np.pi / n_phi)
    return np.sum((fx * nx + fy * ny + fz * nz) * dS)

def unit_point_source(x, y, z):
    # 原点の点源の場 (x, y, z)/r³（大きさは 1/r²。係数は 1）
    r3_ = (x**2 + y**2 + z**2) ** 1.5
    return x / r3_, y / r3_, z / r3_

print("半径 R | 球面を貫く量（外向き） | 4π")
for R in [0.5, 1.0, 3.0]:
    print(f"{R:6.1f} | {sphere_flux(unit_point_source, R):22.5f} | {4 * np.pi:.5f}")
```

球の半径に関係なく、貫く量は $4\pi\approx12.566$ です。球が大きくなると、場は $1/R^2$ で弱くなりますが、球の表面積は $R^2$ で増えるので、打ち消し合います。点から出た量が、**途中で増えも減りもせずに**、外へ広がっていくことを表しています。

球の中心を原点からずらして、原点を囲む球と、囲まない球を比べます。

```python
print(f"原点を囲む球（中心 (0.5, 0, 0)、半径 1）：{sphere_flux(unit_point_source, 1.0, center=(0.5, 0.0, 0.0)):.5f}")
print(f"原点を囲まない球（中心 (3, 0, 0)、半径 1）：{sphere_flux(unit_point_source, 1.0, center=(3.0, 0.0, 0.0)):.5f}")
```

囲んでいれば $4\pi$、囲んでいなければ $0$（入った分だけ出る）です。さっき、$(x,y,z)/r^3$ は原点以外で発散が $0$ だと見ました。その原点に、「湧き出し」がぜんぶ集まっているのです。

電場なら、点電荷 $Q$ の電場は $\vec E=\dfrac{Q}{4\pi\varepsilon_0}\dfrac{(x,y,z)}{r^3}$（$\varepsilon_0\approx8.85\times10^{-12}\ \mathrm{C^2/(N\,m^2)}$ は、真空の誘電率という定数）なので、電場が球面を貫く量は、$\dfrac{Q}{4\pi\varepsilon_0}\times4\pi=\dfrac{Q}{\varepsilon_0}$ です。$Q=1\ \mathrm{nC}$ なら、

```python
Q_charge = 1.0e-9                                    # 電荷 [C]
print(f"Q/ε0 = {Q_charge / constants.epsilon_0:.1f} N m²/C（= V m）")
```

約 $113\ \mathrm{N\,m^2/C}$ です。これは、電場の強さ [N/C] に面積 [m²] を掛けた単位で、電荷を囲む面のとり方（球でも、ほかの形でも）によりません。これが、教材4「電磁気学」第1部 第6回「ガウスの法則」の中身です。

もう 1 つ、湧き出す場 $(x,y,z)$（どこでも発散 $3$）で確かめます。球面を貫く量と、球の体積に発散を掛けたものを比べます。

```python
def radial_field(x, y, z):
    # 湧き出す場 (x, y, z)
    return x, y, z

print("半径 R | 球面を貫く量 | 発散 × 球の体積 = 3 × (4/3)π R³")
for R in [1.0, 2.0]:
    print(f"{R:6.1f} | {sphere_flux(radial_field, R):12.4f} | {3 * 4 / 3 * np.pi * R**3:.4f}")
```

2 つは一致します。小さな箱の出入りを、面で囲まれた体積全体で足したものが、外側の面を貫く量になっているのです。隣り合う箱の間では、出た量と入った量が打ち消し合い、一番外側の面だけが残る、と考えれば理由が見えます。これを正確に述べるのが、第21回「ガウスの定理とストークスの定理」です。

### やってみよう

`sphere_flux` に `n_theta=20, n_phi=40` を渡して、格子を粗くしても答えがほとんど変わらないことを確かめましょう。また、`radial_field` を `(x, y, 0 * z)` に変えて、半径 $1$ の球面を貫く量を出してみましょう（答えは、発散が $2$ なので、$2\times\tfrac43\pi$ になるはずです）。

## 実例：雨の日の窓

風のある雨の日に、窓から雨が吹き込む量を、面積分で考えます。雨が、風と同じ横向きの速さで運ばれ、そのうえ一定の速さで落ちている、という簡単な模型にします。

- 降水強度 $10\ \mathrm{mm/h}$（水平な地面に積もる深さ。気象庁の言い方で「やや強い雨」にあたります）
- 雨粒の落ちる速さ $6\ \mathrm{m/s}$（目安。雨粒の大きさで変わります）
- 風の速さ $5\ \mathrm{m/s}$（$+x$ 向き）

空気 $1\ \mathrm{m^3}$ に含まれる雨水の体積を $c$ とすると、水平な面を通る量が降水強度なので、$c\times6\ \mathrm{m/s}=10\ \mathrm{mm/h}$ から $c$ が決まります。雨水の流れの場（単位面積・単位時間あたりの体積 [m³/(m² s) = m/s]）は $\vec J=c\,(5,\ 0,\ -6)\ \mathrm{m/s}$ です。

```python
rain_rate = 10e-3 / 3600            # 降水強度 [m/s]（10 mm/h）
fall_speed = 6.0                    # 雨粒の落ちる速さ [m/s]
wind_speed = 5.0                    # 風の速さ [m/s]（+x 向き）
c_rain = rain_rate / fall_speed     # 空気 1 m³ に含まれる雨水の体積 [m³/m³]
print(f"c = {c_rain:.3e}（空気 1 m³ に雨水 {c_rain * 1e6:.2f} cm³）")

def rain_field(x, y, z):
    # 雨水の流れ（単位面積・単位時間あたりの体積）[m/s]。風で横に、重力で下に動く
    return c_rain * wind_speed + 0 * x, 0 * x, -c_rain * fall_speed + 0 * x

# 風上を向いた、幅 1 m、高さ 1.5 m の窓（面積 1.5 m²）。法線は部屋の中へ（+x 向き）
window_u = (0.0, 1.0, 0.0)
window_v = (0.0, 0.0, 1.5)
phi_window = flux_through_parallelogram(rain_field, (0, 0, 0), window_u, window_v)
print(f"窓を通って吹き込む量：{phi_window:.3e} m³/s = {phi_window * 3600 * 1e3:.1f} L/h")

# 窓を、鉛直の軸のまわりに α だけ回したとき（α = 0 が風に正対）
print("窓の向き α | 吹き込む量 [L/h]")
for deg in [0, 30, 60, 90]:
    a = np.radians(deg)
    u = (-np.sin(a), np.cos(a), 0.0)             # 幅の向き
    phi = flux_through_parallelogram(rain_field, (0, 0, 0), u, window_v)
    print(f"{deg:9d}° | {phi * 3600 * 1e3:9.2f}")
```

風に正対した窓は、約 $12.5\ \mathrm{L/h}$ です。$\alpha=60^\circ$ ならその半分、$90^\circ$ なら $0$（雨は窓と平行に流れていくので、窓を通り抜けません）です。窓の向きが決まれば、通り抜ける量は、風に正対したときの $\cos\alpha$ 倍で、内積の式どおりです。

屋根に近い、水平な天窓はどうでしょう。法線を上向きにとれば、雨は逆向きなので負の値です。

```python
phi_sky = flux_through_parallelogram(rain_field, (0, 0, 0), (1.0, 0.0, 0.0), (0.0, 1.5, 0.0))      # 法線は +z（上向き）
print(f"水平な天窓（1 m × 1.5 m）、上向きの法線：{phi_sky * 3600 * 1e3:.2f} L/h（負は、上から下へ落ちていること）")
print(f"確かめ：降水強度 × 面積 = {rain_rate * 1.5 * 3600 * 1e3:.2f} L/h")
```

水平な面では、風は関係なく、降水強度 $\times$ 面積になります（約 $15\ \mathrm{L/h}$）。

## 穴のある範囲：回転が 0 でも、一周すると 0 にならない

第19回で、**「ずれ（回転）が $0$ でも、穴のあいた範囲では保存力にならない例がある」**と先送りしました。その例が、これです。

$$
\vec F(x,y)=\frac{(-y,\ x)}{x^2+y^2}
$$

原点のまわりを反時計回りに回る場で、大きさは $1/r$ です（原点以外で定義されます。原点では分母が $0$）。まず、原点以外での発散と回転を SymPy で出します。

```python
r2 = x**2 + y**2
vortex_expr = (-y / r2, x / r2)
print("渦の場 (-y, x)/(x²+y²) の発散：", divergence(vortex_expr, (x, y)))
print("渦の場 (-y, x)/(x²+y²) の回転の z 成分：", sp.simplify(sp.diff(vortex_expr[1], x) - sp.diff(vortex_expr[0], y)))
```

どちらも $0$ です。回転が $0$ だから、第19回の目安では「保存力かもしれない」はずです。実際に、原点を囲む輪を一周してみます。第19回の `line_integral` と同じものを、この回でも使います。

```python
def line_integral(field, path, t0, t1, n=1000):
    # 道 path(t) = (x(t), y(t)) の、t0 から t1 までの線積分 ∫ F・dr（各区間の真ん中の値 × 変位 を足す）
    t = np.linspace(t0, t1, n + 1)
    px, py = path(t)
    dx, dy = np.diff(px), np.diff(py)
    mid_x, mid_y = (px[:-1] + px[1:]) / 2, (py[:-1] + py[1:]) / 2
    fx, fy = field(mid_x, mid_y)
    return np.sum(fx * dx + fy * dy)

def polyline_integral(field, corners, n=1000):
    # 折れ線（点 corners を順につなぐ）に沿った線積分
    total = 0.0
    for (xa_, ya_), (xb_, yb_) in zip(corners[:-1], corners[1:]):
        straight = lambda t, xa_=xa_, ya_=ya_, xb_=xb_, yb_=yb_: (xa_ + (xb_ - xa_) * t, ya_ + (yb_ - ya_) * t)
        total += line_integral(field, straight, 0.0, 1.0, n)
    return total

def vortex(x, y):
    # 原点のまわりを反時計回りに回る場 (-y, x)/(x²+y²)
    r2_ = x**2 + y**2
    return -y / r2_, x / r2_

print("道                                           | 一周の線積分")
for R in [0.2, 1.0, 5.0]:
    circle_c = lambda t, R=R: (R * np.cos(t), R * np.sin(t))
    print(f"原点を中心とする半径 {R} の円               | {line_integral(vortex, circle_c, 0.0, 2 * np.pi, 4000):.5f}")
print(f"原点を囲む正方形（頂点 (±1, ±1)）            | {polyline_integral(vortex, [(1, -1), (1, 1), (-1, 1), (-1, -1), (1, -1)]):.5f}")
print(f"原点を囲む長方形（原点がかたよっている）     | {polyline_integral(vortex, [(-1, -2), (3, -2), (3, 1), (-1, 1), (-1, -2)]):.5f}")
print(f"原点を囲まない正方形（x が 1 から 3）        | {polyline_integral(vortex, [(1, -1), (3, -1), (3, 1), (1, 1), (1, -1)]):.5f}")
print(f"2π = {2 * np.pi:.5f}")
```

原点を囲む道は、円でも正方形でも、中心がずれていても、半径がいくつでも、**一周すると $2\pi\approx6.283$**（反時計回り）です。囲まない道では $0$ です。回転は、原点以外のどこでも $0$ なのに、原点を囲むと $0$ になりません。

- 第19回の回る場 $c(-y,x)$ は、一周の線積分が「囲んだ面積に比例」しました。回転が、どこにでも一様に $2c$ あったからです
- この渦の場は、原点以外に回転がありません。それでも一周が $2\pi$ なのは、**回転がすべて原点（穴）に集まっている**ためです。点電荷の場で、湧き出しがすべて原点に集まっていた、のと同じ形です

では、$\vec F=-\nabla U$ となる位置エネルギーは、作れるのでしょうか。この場は、実は、角度 $\theta=\operatorname{atan2}(y,x)$ の勾配です。

```python
theta_expr = sp.atan2(y, x)
print("∂θ/∂x =", sp.simplify(sp.diff(theta_expr, x)), "   ∂θ/∂y =", sp.simplify(sp.diff(theta_expr, y)))

# (1, 0) から (-1, 0) へ。上側の半円と、下側の半円
upper = lambda t: (np.cos(t), np.sin(t))
lower = lambda t: (np.cos(t), -np.sin(t))
print(f"上側の半円で (1, 0) から (-1, 0)：{line_integral(vortex, upper, 0.0, np.pi, 2000):+.5f}")
print(f"下側の半円で (1, 0) から (-1, 0)：{line_integral(vortex, lower, 0.0, np.pi, 2000):+.5f}")
```

$\nabla\theta$ がこの場そのものです（$\theta$ は「原点のまわりの向きの角」）。ところが、$\theta$ は、一周するともとの値に戻らず $2\pi$ 増えます。同じ点の $\theta$ が、$\theta,\ \theta+2\pi,\ \dots$ と**1 つに決まりません**。上側を通れば $+\pi$、下側を通れば $-\pi$ と、道で答えが変わるのは、このためです。$U=-\theta$ と置けば $\vec F=-\nabla U$ にはなりますが、$U$ が場所で 1 つに決まらないので、位置エネルギーとしては使えません。

つまり、「ずれが $0$ なら保存力」と言えるのは、**穴のない範囲**（途中に抜けた所がなく、どんな輪も、範囲の外へ出さずに 1 点まで縮められる範囲）です。穴のあいた範囲では、ずれが $0$ でも、穴を一周する量が $0$ にならないことがあります。

物理では、これは、まっすぐな電線を流れる電流のまわりの磁場そのものです。電流 $I$ のまわりの、電線から距離 $r$ の所の磁場の強さは $B=\dfrac{\mu_0I}{2\pi r}$（$\mu_0\approx1.26\times10^{-6}\ \mathrm{T\,m/A}$ は、真空の透磁率という定数）、向きは電線をぐるりと回る向きで、成分で書けば $\vec B=\dfrac{\mu_0I}{2\pi}\dfrac{(-y,\ x)}{x^2+y^2}$ です（電線は原点を通って紙面に垂直に立ち、電流は紙面の裏から表へ、$+z$ 向きに流れているとします）。電線のある原点は、場が決まらない「穴」で、電線をどんな形で囲んで一周しても

```python
current = 10.0                                         # 電流 [A]
const_B = constants.mu_0 * current / (2 * np.pi)       # μ0 I / (2π) [T m]
def wire_B(x, y):
    # 電流 10 A の電線（原点を通り、+z 向きに流れる）のまわりの磁場 [T]。x, y は m
    bx, by = vortex(x, y)
    return const_B * bx, const_B * by

ring = lambda t: (0.3 * np.cos(t), 0.3 * np.sin(t))
print(f"B の一周の線積分：{line_integral(wire_B, ring, 0.0, 2 * np.pi, 4000):.4e} T m、μ0 I = {constants.mu_0 * current:.4e} T m")
print(f"電線から 0.1 m での磁場：{np.hypot(*wire_B(0.1, 0.0)) * 1e6:.1f} μT")
```

となり、答えは電線を囲む形によらず $\mu_0I$ です。これが、教材4「電磁気学」第1部 第14回「電流のまわりを一周して磁場を求める（アンペールの法則）」です。

同じことは、湧き出しにも言えます。平面の湧き出し $\dfrac{(x,y)}{x^2+y^2}$ は、原点以外で発散が $0$ ですが、原点を囲む輪を外向きに貫く量は、輪の形によらず $2\pi$ です（点電荷の 3 次元の $4\pi$ の、平面版です）。

```python
source2d = (x / r2, y / r2)
print("平面の湧き出し (x, y)/(x²+y²) の発散：", divergence(source2d, (x, y)))

def source_2d(x, y):
    # 原点から湧き出す平面の場 (x, y)/(x²+y²)
    r2_ = x**2 + y**2
    return x / r2_, y / r2_

def outward_flux_circle(field, radius, center=(0.0, 0.0), n=4000):
    # 円を、外向きに貫く量 ∮ F・n dl（円周を n 個に区切って足す）
    t = (np.arange(n) + 0.5) / n * 2 * np.pi
    nx, ny = np.cos(t), np.sin(t)
    fx, fy = field(center[0] + radius * nx, center[1] + radius * ny)
    return np.sum(fx * nx + fy * ny) * radius * 2 * np.pi / n

print(f"原点を中心とする半径 1 の円：{outward_flux_circle(source_2d, 1.0):.5f}、半径 5 の円：{outward_flux_circle(source_2d, 5.0):.5f}")
print(f"原点を囲まない円（中心 (3, 0)、半径 1）：{outward_flux_circle(source_2d, 1.0, center=(3.0, 0.0)):.5f}")
```

湧き出しも渦も、「その場所での微分（発散・回転）が $0$ でも、囲んだ全体では $0$ でない」ことがあります。局所の量（発散・回転）と、囲んで一周・貫く量の関係を、一般に述べるのが、第21回「ガウスの定理とストークスの定理」です。

### やってみよう

湧き出しの場 `source_2d` で、円の中心をずらしてみましょう。`outward_flux_circle` の `radius` は `1.0` のまま、`center` を `(0.5, 0.0)`、`(0.9, 0.0)`、`(1.1, 0.0)` にすると、外向きに貫く量はどうなりますか。原点が円の中にある間は $2\pi$ のままで、外に出たとたんに $0$ になります。

## 例題

### 問1：発散と回転を出して、箱で確かめる（値を変えるだけ）

場 $\vec F=(xy,\ x^2-y^2)$（単位は省く）について、

1. 発散と回転の $z$ 成分を SymPy で出し、点 $(1,2)$ での値を求める
2. この回に出てきた `box_outflow` と `box_circulation` で、$h=0.01$ の箱の「出る量 ÷ 面積」「一周する量 ÷ 面積」を出し、1 の値と比べる

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを 1 つだけください。2 つの成分を返す関数を作って、小さな箱の出入りを数値で計算し、偏微分から出した発散と比べる流れを教えてください」

### 問2：風向きの変わった雨（値を変えるだけ）

実例の模型のまま、風の速さを $8\ \mathrm{m/s}$ にして、降水強度を $20\ \mathrm{mm/h}$（落ちる速さは $6\ \mathrm{m/s}$ のまま）にします。面積 $2\ \mathrm{m^2}$（幅 $1\ \mathrm m$、高さ $2\ \mathrm m$）の窓が、風に正対しているとき、吹き込む量は何 L/h でしょうか。窓を $40^\circ$ 回したときは、どうなりますか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを 1 つだけください。風と雨粒の速さから雨水の流れの場を作り、窓の向きの単位ベクトルとの内積に面積を掛けて、流れる量を出す考え方を教えてください」

### 問3：球面を貫く量と、発散（自分で考えて書く）

場 $\vec F=(x,\ y,\ 0)$ について、

1. 発散を SymPy で出す
2. 半径 $R=1,\ 2,\ 3$ の球面を貫く量を、`sphere_flux` で出す
3. 球の体積と、1 の発散を掛けた値と比べる。半径を 2 倍にすると、貫く量は何倍になるか、理由とともに答える

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを 1 つだけください。成分を返す関数を sphere_flux に渡す書き方と、半径を変えたときに貫く量がどう変わるかの見通しの立て方を教えてください」

### 問4：渦のまわりの輪（自分で考えて書く）

渦の場 `vortex`（$(-y,x)/(x^2+y^2)$）について、次の 3 つの円を反時計回りに一周する線積分を出してください。

1. 中心 $(0.5,\,0)$、半径 $1$ の円（原点を囲む）
2. 中心 $(3,\,0)$、半径 $1$ の円（原点を囲まない）
3. 中心 $(1.5,\,0)$、半径 $1.5$ の円（原点が円周の上にある）。計算がどうなるか、観察して、理由を考える

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを 1 つだけください。中心がずれた円を t の関数で書いて、line_integral に渡す方法と、場が決まらない点を道が通るとき何が起きるかを教えてください」

## この回のポイント

- **発散** $\nabla\cdot\vec F=\partial F_x/\partial x+\partial F_y/\partial y(+\partial F_z/\partial z)$ は、小さな箱から出る量を体積で割ったもの（湧き出しの密度）。**回転** $\nabla\times\vec F$ は、小さな輪を一周する量を面積で割ったもの（渦の密度）で、平面の場では $z$ 成分が $\partial F_y/\partial x-\partial F_x/\partial y$（第19回の「ずれ」）。水車が回る向きと速さで見ると、剛体の回転では角速度の 2 倍
- 勾配から作った場の回転は $0$（$\nabla\times\nabla U=\vec 0$）、回転として作った場の発散は $0$（$\nabla\cdot(\nabla\times\vec F)=0$）
- **面を貫く量**（流束）は $\Phi=\iint_S\vec F\cdot\hat n\,dS$。面を小さな平面片に切り、$\vec F\cdot\hat n\,dS$ を足す。一様な流れでは $vA\cos\alpha$。球面の小片は $dS=R^2\sin\theta\,d\theta\,d\varphi$。点電荷の場が球面を貫く量は、半径によらず、電荷を囲んでいれば一定（$Q/\varepsilon_0$）、囲まなければ $0$
- 回転（発散）が $0$ でも、穴（湧き出しや渦が集まった点）を囲んで一周する（貫く）と $0$ にならないことがある。「ずれが $0$ なら保存力」は、穴のない範囲だけで言える。局所の発散・回転と、囲んだ量の関係は、第21回「ガウスの定理とストークスの定理」で正確に述べる

## 解答

### 問1の解答

```python
fx_q = x_s * y_s
fy_q = x_s**2 - y_s**2
div_q = sp.simplify(sp.diff(fx_q, x_s) + sp.diff(fy_q, y_s))
curl_q = sp.simplify(sp.diff(fy_q, x_s) - sp.diff(fx_q, y_s))
print("発散：", div_q, "  点 (1, 2) での値：", div_q.subs({x_s: 1, y_s: 2}))
print("回転の z 成分：", curl_q, "  点 (1, 2) での値：", curl_q.subs({x_s: 1, y_s: 2}))

def question_field(x_, y_):
    return x_ * y_, x_**2 - y_**2

h = 0.01
print(f"箱の出る量 ÷ 面積 = {box_outflow(question_field, 1.0, 2.0, h) / h**2:.5f}")
print(f"輪の一周する量 ÷ 面積 = {box_circulation(question_field, 1.0, 2.0, h) / h**2:.5f}")
```

発散は $y-2y=-y$ で、点 $(1,2)$ では $-2$。回転の $z$ 成分は $2x-x=x$ で、$+1$ です。箱の計算も、約 $-2$ と $+1$ になります。点 $(1,2)$ のまわりでは、出る量より入る量のほうが多く（吸い込み）、反時計回りの渦もある、ということです。

### 問2の解答

```python
rain_rate2 = 20e-3 / 3600
c2 = rain_rate2 / 6.0
wind2 = 8.0

def rain_field2(x_, y_, z_):
    return c2 * wind2 + 0 * x_, 0 * x_, -c2 * 6.0 + 0 * x_

win_h = (0.0, 0.0, 2.0)                      # 高さ 2 m
for deg in [0, 40]:
    a = np.radians(deg)
    u = (-np.sin(a), np.cos(a), 0.0)         # 幅 1 m の向き
    phi = flux_through_parallelogram(rain_field2, (0, 0, 0), u, win_h)
    print(f"窓の向き {deg:2d}°：{phi * 3600 * 1e3:.2f} L/h")
print(f"確かめ（正対）：c × 風 × 面積 = {c2 * wind2 * 2.0 * 3600 * 1e3:.2f} L/h、40° では × cos40° = {c2 * wind2 * 2.0 * 3600 * 1e3 * np.cos(np.radians(40)):.2f} L/h")
```

正対のとき約 $53.3\ \mathrm{L/h}$、$40^\circ$ 回すと約 $40.9\ \mathrm{L/h}$ です。風速が $8/5$ 倍、降水強度が 2 倍、面積が $2/1.5$ 倍なので、実例の $12.5\ \mathrm{L/h}$ の $1.6\times2\times\tfrac43\approx4.27$ 倍になっています。窓を回すと $\cos\alpha$ が掛かります。

### 問3の解答

```python
F3 = [x, y, sp.Integer(0)]
print("発散：", divergence(F3, coords3))

def field_xy0(x_, y_, z_):
    return x_, y_, 0 * x_

for R in [1.0, 2.0, 3.0]:
    print(f"R = {R}：球面を貫く量 {sphere_flux(field_xy0, R):9.4f}、発散 × 体積 = {2 * 4 / 3 * np.pi * R**3:9.4f}")
```

発散は $2$。貫く量は $\tfrac83\pi R^3$（$R=1$ で約 $8.378$）で、発散 $\times$ 球の体積 $2\times\tfrac43\pi R^3$ と一致します。半径を 2 倍にすると、体積が 8 倍になるので、貫く量も 8 倍です（発散が一様なので、湧き出す量は体積に比例します）。

### 問4の解答

```python
def circle_at(cx, cy, radius):
    return lambda t: (cx + radius * np.cos(t), cy + radius * np.sin(t))

print(f"1 原点を囲む円        ：{line_integral(vortex, circle_at(0.5, 0.0, 1.0), 0.0, 2 * np.pi, 4000):.5f}")
print(f"2 原点を囲まない円    ：{line_integral(vortex, circle_at(3.0, 0.0, 1.0), 0.0, 2 * np.pi, 4000):.5f}")
for n in [1000, 1001, 4000, 4001]:
    print(f"3 原点が円周上の円（n = {n}）：{line_integral(vortex, circle_at(1.5, 0.0, 1.5), 0.0, 2 * np.pi, n):.3f}")
```

1 は $2\pi\approx6.283$、2 は $0$ です。3 の円は原点を通ります。区切りの数 `n` が偶数のときは約 $\pi$（$3.14$）になりますが、奇数のときは、ある区間の真ん中が原点のすぐ近くに来て、とんでもなく大きな負の値（$-1000$ 以下）が出ます。原点の近くでは場が $1/r$ で大きくなるので、答えが `n` の選び方で決まってしまうのです。

式で考えると、原点の 1 点だけを除いて足せば、答えは $\pi$（原点を囲む円の $2\pi$ のちょうど半分）になります。けれども、場は原点で決まらないので、この道は原点を「囲む」とも「囲まない」とも言えず、$2\pi$ と $0$ のどちらの仲間にも入りません。数値の計算も、上のように区切り方で暴れます（区間の真ん中で場を測るやり方が、原点のすぐ近くでは使えなくなるため）。**場が決まらない点を通る道は、避けるのが安全です**。道は、穴を避けて、囲むか囲まないかのどちらかにします。

次の回：第21回「ガウスの定理とストークスの定理」
