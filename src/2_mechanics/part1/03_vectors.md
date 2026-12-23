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

# 教材2「力学」第1部 第3回　平面の上の動きとベクトル（投げたボールの軌道、数学：ベクトルを急ぎ足で）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/2_mechanics/part1/03_vectors.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

## この回でできるようになること

- ベクトル（矢印、成分、足し算・引き算、定数倍、大きさ）を、図と NumPy の配列で扱える
- 位置・速度・加速度をベクトルで表し、成分ごとに微分して考えられる
- 重力だけを受けて飛ぶボールの動き（x 方向は等速、y 方向は等加速度）を式とコードで表し、軌道が放物線になることを確かめて、速度ベクトルを軌道の上に描ける

## 先に済ませておく回

第2回「位置・速度・加速度（数学：微分で動きを表す）」（微分、位置・速度・加速度の関係、差分、符号）。ベクトルは、この回の中で急ぎ足で教えます。高校で習った人は復習として読んでください。

## 平面の上の動きを、どう表すか

第2回「位置・速度・加速度（数学：微分で動きを表す）」では、まっすぐな道の上の動き（1次元）を、1つの数 $x$ で表しました。ところが、投げたボールは、前に進みながら上がって下がります。動きが**平面の上**（2次元）に広がると、位置は1つの数では表せません。

そこで、横方向（前に進む向き）に $x$ 軸、上向きに $y$ 軸を取り、位置を数の組 $(x, y)$ で表します。さらに、速度や加速度は「大きさ」だけでなく「向き」も大事になります。大きさと向きをもつ量を**ベクトル**といい、矢印で表します。この回は、まずベクトルの道具を急ぎ足でそろえ、それを使って、投げたボールの軌道を調べます。

## ベクトル：矢印と成分

原点から点 $(3, 4)$ へ向かう矢印を考えます。この矢印が**ベクトル**で、横に $3$、縦に $4$ 進むことを表し、**成分**を並べて

$$\vec{a} = (3, 4)$$

と書きます（$a_x = 3$、$a_y = 4$ を、それぞれ $x$ 成分、$y$ 成分といいます）。位置を表すベクトル（**位置ベクトル**）なら、原点から見た場所です。速度のベクトルなら、「横に $3\ \mathrm{m/s}$、縦に $4\ \mathrm{m/s}$ の速さで動いている」という意味になります。

Python では、ベクトルを NumPy の配列で表します。第2回「位置・速度・加速度（数学：微分で動きを表す）」で使った `np.array` と同じで、成分を並べるだけです。矢印は、matplotlib の `quiver` で描けます。

```python
!pip install matplotlib-fontja
```

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib_fontja

a = np.array([3.0, 4.0])      # ベクトル a = (3, 4)
print("x 成分:", a[0], "、y 成分:", a[1])

fig, ax = plt.subplots()
# 原点 (0, 0) から a の向きに矢印を描く（scale_units="xy", scale=1 で、軸の目盛りどおりの長さになる）
ax.quiver(0, 0, a[0], a[1], angles="xy", scale_units="xy", scale=1, color="C0")
ax.set_xlim(-1, 5)
ax.set_ylim(-1, 5)
ax.set_aspect("equal")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_title("ベクトル a = (3, 4)")
ax.grid(True)
plt.show()
```

矢印の根元をどこに置いても、横に $3$、縦に $4$ 進むなら同じベクトルです。ベクトルは「場所」ではなく、「大きさと向き」を表します。

## ベクトルの足し算・引き算・定数倍

2つのベクトル $\vec{a} = (a_x, a_y)$ と $\vec{b} = (b_x, b_y)$ について、足し算・引き算・定数倍は、**成分ごと**に計算します。

$$\vec{a} + \vec{b} = (a_x + b_x,\ a_y + b_y), \qquad \vec{a} - \vec{b} = (a_x - b_x,\ a_y - b_y), \qquad c\,\vec{a} = (c\,a_x,\ c\,a_y)$$

図では、$\vec{a}$ の矢印の先に $\vec{b}$ の根元をつなぐと、$\vec{a} + \vec{b}$ は、最初の根元から最後の先までの矢印になります。定数倍は、向きはそのままで（$c$ が負なら逆向きで）、長さが $|c|$ 倍になります。

身近な例は、川を渡る船です。船が水に対して進む速度と、川の流れの速度を足したものが、岸から見た船の速度です。NumPy の配列は、足し算・引き算・定数倍を、成分ごとの計算として自動でやってくれます。

```python
a = np.array([3.0, 4.0])
b = np.array([1.0, -2.0])

print("a + b =", a + b)       # 成分ごとの足し算
print("a - b =", a - b)       # 成分ごとの引き算
print("2 * a =", 2 * a)       # 定数倍

fig, ax = plt.subplots()
def arrow(ax, start, vec, color, label):
    ax.quiver(start[0], start[1], vec[0], vec[1], angles="xy", scale_units="xy", scale=1, color=color, label=label)

o = np.array([0.0, 0.0])
arrow(ax, o, a, "C0", "a")
arrow(ax, a, b, "C1", "b（a の先につなぐ）")
arrow(ax, o, a + b, "C3", "a + b")
ax.set_xlim(-4, 7)
ax.set_ylim(-3, 7)
ax.set_aspect("equal")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.legend()
ax.grid(True)
plt.show()
```

$\vec{a} + \vec{b} = (4, 2)$ で、図の赤い矢印と一致しています。1次元の速度の足し算（電車の中を歩く人の速さを足す、など）を、向きも込みで2次元に広げたものです。

### やってみよう

- `b` を `np.array([-3.0, 0.0])` に変えて、`a + b` の矢印がどうなるかを予想してから動かしてみましょう
- `a - b` の矢印も描いてみましょう。$\vec{a} - \vec{b}$ は、$\vec{b}$ の先から $\vec{a}$ の先へ向かう矢印になっています

## ベクトルの大きさと向き

ベクトル $\vec{a} = (a_x, a_y)$ の矢印の長さを、**大きさ**といい、$|\vec{a}|$ と書きます。$a_x$ と $a_y$ を2辺とする直角三角形の斜辺の長さなので、三平方の定理から

$$|\vec{a}| = \sqrt{a_x^2 + a_y^2}$$

です。速度ベクトルの大きさは**速さ**、加速度ベクトルの大きさは加速度の大きさです。単位は、成分の単位と同じです（速度の成分が $\mathrm{m/s}$ なら、速さも $\mathrm{m/s}$）。

向きは、$x$ 軸から測った角度 $\theta$ で表せます。直角三角形の関係から $\tan\theta = a_y / a_x$ です。NumPy では、大きさは `np.linalg.norm`、角度は `np.arctan2(a_y, a_x)`（ラジアンで返る）で求められます。逆に、大きさ $A$ と角度 $\theta$ が分かっているときの成分は、

$$a_x = A\cos\theta, \qquad a_y = A\sin\theta$$

です。これが、ボールを投げる向きから速度の成分を求めるときに使う式です。度とラジアンの違いは、第1回「この教材での AI の使い方」で見たとおり、`np.radians` で直します。

```python
a = np.array([3.0, 4.0])
size = np.linalg.norm(a)                          # 大きさ（3, 4, 5 の直角三角形なので 5）
angle = np.degrees(np.arctan2(a[1], a[0]))        # x 軸からの角度（度に直して表示）
print("大きさ:", size, "、向き:", round(angle, 2), "度")

# 逆に、大きさと角度から成分を作る
c = size * np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
print("作り直した成分:", np.round(c, 6))
```

注意したいのは、**大きさは成分の足し算ではない**ことです。$(3, 4)$ の大きさは $3 + 4 = 7$ ではなく $5$ です。また、ベクトルの足し算でも、$|\vec{a} + \vec{b}|$ は一般には $|\vec{a}| + |\vec{b}|$ と等しくなりません（2つが同じ向きのときだけ等しくなります）。

### やってみよう

- `a` を `np.array([5.0, 12.0])` に変えて、大きさが $13$ になることを確かめましょう
- 速さ $20\ \mathrm{m/s}$、角度 $30°$ の速度ベクトルの成分を、$A\cos\theta$、$A\sin\theta$ で計算してみましょう（約 $17.3$ と $10.0\ \mathrm{m/s}$ になります）

## 位置・速度・加速度をベクトルにする

平面の上の動きでは、時刻 $t$ の位置を**位置ベクトル** $\vec{r}(t) = (x(t),\ y(t))$ で表します。第2回で習ったように、速度は位置の変わる速さ、加速度は速度の変わる速さです。これをそのままベクトルに広げます。

$$\vec{v}(t) = \frac{d\vec{r}}{dt} = \left(\frac{dx}{dt},\ \frac{dy}{dt}\right) = (v_x,\ v_y), \qquad \vec{a}(t) = \frac{d\vec{v}}{dt} = \left(\frac{dv_x}{dt},\ \frac{dv_y}{dt}\right) = (a_x,\ a_y)$$

ベクトルの微分は、**成分ごとに微分する**だけです。つまり、$x$ 方向の動きと $y$ 方向の動きは、それぞれ第2回の1次元の動きとして別々に扱えます。位置の変化 $\Delta\vec{r}$ を時間 $\Delta t$ で割る差分も、成分ごとに同じです。速度ベクトルの向きは、**動いている向き（軌道の接線の向き）**を指し、大きさは速さ $|\vec{v}| = \sqrt{v_x^2 + v_y^2}$ です。

差分で確かめてみましょう。例として、位置が $\vec{r}(t) = (2t,\ 5t - 5t^2)$ [m] で表される動きを考えます（作った例です）。$x$ 方向は一定の速さ $2\ \mathrm{m/s}$、$y$ 方向は上向きの初速度 $5\ \mathrm{m/s}$ で、$-10\ \mathrm{m/s^2}$ の加速度のある動きです。成分ごとに微分すると、$\vec{v} = (2,\ 5 - 10t)$、$\vec{a} = (0,\ -10)$ になります。

下のコードでは、位置を2行の配列 `r` にまとめます（1行目が $x$、2行目が $y$ で、列が時刻）。`np.gradient` に `axis=1` を付けると、行ごと（成分ごと）に時刻の向きに差分を取ります。`v[:, i]` は「すべての行の、$i$ 番目の列」、つまり $i$ 番目の時刻の $(v_x, v_y)$ を取り出す書き方です。

```python
t = np.linspace(0, 1, 101)                 # 時刻 [s]
r = np.array([2 * t, 5 * t - 5 * t ** 2])  # 位置ベクトル（1 行目が x、2 行目が y）。形は (2, 101)

# 成分ごとに差分で微分（時間は最後の軸なので axis=1）
v = np.gradient(r, t, axis=1, edge_order=2)
a = np.gradient(v, t, axis=1, edge_order=2)

i = 50   # t = 0.5 s
print("t =", t[i], "s")
print("速度の差分     :", np.round(v[:, i], 4), "（公式 (2, 5 - 10t) = (2, 0)）")
print("加速度の差分   :", np.round(a[:, i], 4), "（公式 (0, -10)）")
print("速さ [m/s]     :", np.linalg.norm(v[:, i]))
```

$t = 0.5\ \mathrm{s}$ は、$y$ 方向の速度が $0$ になる最高点です。速度は $(2, 0)$ で横向きになり、速さは $x$ 成分の $2\ \mathrm{m/s}$ だけです。このとき加速度は $(0, -10)$ で、**$y$ 方向の速度が $0$ の瞬間も、加速度は $0$ ではありません**（第2回「位置・速度・加速度（数学：微分で動きを表す）」と同じです）。

## 重力だけを受けて飛ぶボール

いよいよ、投げたボールです。**空気の抵抗を無視**して、ボールには重力だけが働いているとします。運動の法則（力と加速度の関係）は第4回「運動の3つの法則（力と加速度）」で学ぶので、この回では、第2回「位置・速度・加速度（数学：微分で動きを表す）」の落下と同じく、結果だけを使います。

> 地球の表面の近くで、重力だけを受けて動く物体の加速度は、**下向きに大きさ $g$ の一定のベクトル**になる（$g \approx 9.8\ \mathrm{m/s^2}$）

$x$ 軸を水平（進む向き）、$y$ 軸を上向きに取ると、加速度ベクトルは

$$\vec{a} = (0,\ -g)$$

です。つまり、$x$ 方向の加速度は $0$、$y$ 方向の加速度は $-g$ です。時刻 $t = 0$ に、原点から、速さ $v_0$、水平から測った角度 $\theta$ で投げ出すと、初速度ベクトルは $(v_0\cos\theta,\ v_0\sin\theta)$ です。成分ごとに、第2回の1次元の動きとして考えます。

- **x 方向**：加速度が $0$ なので、速度は一定の $v_x = v_0\cos\theta$ のまま。位置は $x(t) = v_0\cos\theta \cdot t$（**等速**）
- **y 方向**：加速度が一定の $-g$ なので、速度は $v_y(t) = v_0\sin\theta - g t$、位置は $y(t) = v_0\sin\theta \cdot t - \tfrac{1}{2} g t^2$（**等加速度**。落下の式と同じ形で、初速度が加わっただけです）

$$\vec{r}(t) = \left(v_0\cos\theta \cdot t,\ \ v_0\sin\theta \cdot t - \tfrac{1}{2} g t^2\right), \qquad \vec{v}(t) = \left(v_0\cos\theta,\ \ v_0\sin\theta - g t\right)$$

これが、投射の動きの全部です。$y$ の式を $t$ で微分すると $v_y$、さらに微分すると $-g$ になることは、第2回「位置・速度・加速度（数学：微分で動きを表す）」の多項式の公式で確かめられます。SymPy でも確かめておきましょう。

```python
import sympy as sp

t_s, v0_s, th_s, g_s = sp.symbols("t v0 theta g", positive=True)
x_s = v0_s * sp.cos(th_s) * t_s
y_s = v0_s * sp.sin(th_s) * t_s - g_s * t_s ** 2 / 2

print("速度     :", sp.diff(x_s, t_s), ",", sp.diff(y_s, t_s))
print("加速度   :", sp.diff(x_s, t_s, 2), ",", sp.diff(y_s, t_s, 2))
```

横方向は等速、縦方向だけが重力で変わる、というのがこの動きの特徴です。「$x$ と $y$ は、たがいに邪魔をせずに別々に決まる」と見てよいのは、加速度の $x$ 成分も $y$ 成分も一定で、もう一方の向きの位置や速度によらないからです（速さの2乗に比例する空気の抵抗があると、抵抗の $x$ 成分が $v_y$ にもよるので、別々には決まりません）。

## 軌道を描く：放物線になる

$v_0 = 20\ \mathrm{m/s}$、$\theta = 45°$ で投げたボールの軌道を、時刻ごとの位置を計算して描きます。ボールが地面に戻る時刻は、$y(t) = t\,(v_0\sin\theta - \tfrac{1}{2} g t) = 0$ を解いて $t = 0$（投げた時刻）以外の解、$t_\text{滞空} = 2v_0\sin\theta / g$ です（投げた高さと同じ高さに戻るまでの時間です）。最高点は、$v_y = 0$ になる時刻 $t_\text{最高} = v_0\sin\theta / g$（滞空時間のちょうど半分）にあり、そこでの高さが最高の高さです。

```python
g = 9.8                         # 重力加速度 [m/s^2]
v0 = 20.0                       # 投げる速さ [m/s]
theta = np.radians(45.0)        # 投げる角度（度をラジアンに直す）

vx0 = v0 * np.cos(theta)        # 初速度の x 成分 [m/s]
vy0 = v0 * np.sin(theta)        # 初速度の y 成分 [m/s]
t_fly = 2 * vy0 / g             # 滞空時間 [s]
t_top = vy0 / g                 # 最高点の時刻 [s]

t = np.linspace(0, t_fly, 200)
x = vx0 * t
y = vy0 * t - 0.5 * g * t ** 2

print("初速度の成分: vx0 =", round(vx0, 3), "m/s、vy0 =", round(vy0, 3), "m/s")
print("滞空時間:", round(t_fly, 3), "s")
print("到達距離:", round(vx0 * t_fly, 2), "m")
print("最高の高さ:", round(vy0 * t_top - 0.5 * g * t_top ** 2, 2), "m")

plt.plot(x, y)
plt.xlabel("水平距離 x [m]")
plt.ylabel("高さ y [m]")
plt.title("投げたボールの軌道（v0 = 20 m/s、45 度、空気の抵抗なし）")
plt.gca().set_aspect("equal")
plt.grid(True)
plt.show()
```

到達距離の約 $40.8\ \mathrm{m}$ は、第1回「この教材での AI の使い方」で見た式 $R = v_0^2\sin 2\theta / g$ の値と一致します（この式は、空気の抵抗がなく、投げた高さと同じ高さに落ちるときの式です）。この式が、ここで出した $x = v_0\cos\theta \cdot t_\text{滞空}$ から出てくることは、**やってみよう**で確かめましょう。縦横の目盛りをそろえて描いた（`set_aspect("equal")`）ので、軌道は実際の形になっています。

軌道が**放物線**になることは、式からも分かります。$x = v_0\cos\theta \cdot t$ から $t = x / (v_0\cos\theta)$ とし、$y$ の式に入れて $t$ を消すと、

$$y = x\tan\theta - \frac{g}{2 v_0^2\cos^2\theta}\,x^2$$

となります。これは $x$ の2次式、つまり上に凸の放物線です。次元（単位）も確かめます。$\tan\theta$ は単位がなく、第2項は $\dfrac{\mathrm{m/s^2}}{\mathrm{m^2/s^2}}\cdot\mathrm{m^2} = \mathrm{m}$ なので、$y$ の単位 m と合っています。SymPy で、導出が合っているかを確かめましょう。

```python
x_sym = sp.symbols("x", positive=True)
y_of_x = y_s.subs(t_s, x_sym / (v0_s * sp.cos(th_s)))    # t を x で書き直して代入
claimed = x_sym * sp.tan(th_s) - g_s / (2 * v0_s ** 2 * sp.cos(th_s) ** 2) * x_sym ** 2
print("差（0 なら一致）:", sp.simplify(y_of_x - claimed))
```

### やってみよう

- $v_0$ や $\theta$ を変えて、軌道の形と到達距離がどう変わるか見てみましょう（$\theta = 30°$ と $60°$ を比べると、到達距離が同じになります。その理由を、$\sin 2\theta$ の値から考えてみましょう）
- `g = 1.62`（月）にして、同じ投げ方で軌道がどうなるか見てみましょう。滞空時間と到達距離は約何倍になるでしょうか
- 滞空時間 $2v_0\sin\theta/g$ を、$x = v_0\cos\theta \cdot t$ に入れて、$2\sin\theta\cos\theta = \sin 2\theta$ を使うと、$R = v_0^2\sin 2\theta / g$ になることを、紙の上で確かめましょう

## 速度ベクトルを軌道に描く

軌道の上に、時刻ごとの**速度ベクトル**を矢印で描きます。速度の矢印は、軌道の接線の向きで、動いている向きを指します。矢印の長さは速さに比例させます。$x$ 成分と $y$ 成分を別の色の矢印で分けて描くと、$x$ 成分は一定で、$y$ 成分だけが変わっていく様子が見えます。

```python
# 0.3 秒ごとの時刻での位置と速度
ts = np.arange(0, t_fly, 0.3)
xs = vx0 * ts
ys = vy0 * ts - 0.5 * g * ts ** 2
vxs = np.full_like(ts, vx0)         # x 成分は一定
vys = vy0 - g * ts                  # y 成分は一定の割合で減る

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(x, y, color="gray", alpha=0.5)
# 速度ベクトル（長さの目安：1 m/s を 0.4 m の矢印に。scale_units="xy" で軸の目盛りどおりに描く）
k = 0.4
ax.quiver(xs, ys, k * vxs, k * vys, angles="xy", scale_units="xy", scale=1, color="C3", label="速度 v")
ax.quiver(xs, ys, k * vxs, 0 * vys, angles="xy", scale_units="xy", scale=1, color="C0", alpha=0.6, label="x 成分")
ax.quiver(xs, ys, 0 * vxs, k * vys, angles="xy", scale_units="xy", scale=1, color="C2", alpha=0.6, label="y 成分")
# 矢印の先まで入るように、軸の範囲を軌道より広く取る
ax.set_xlim(-1, x.max() + k * vx0)
ax.set_ylim(-k * vy0, y.max() + k * vy0)
ax.set_aspect("equal")
ax.set_xlabel("水平距離 x [m]")
ax.set_ylabel("高さ y [m]")
ax.set_title("軌道と速度ベクトル（矢印の長さは速さに比例）")
ax.legend()
ax.grid(True)
plt.show()

# 速さの変化
speed = np.hypot(vxs, vys)          # sqrt(vx^2 + vy^2)
print("速さ [m/s]:", np.round(speed, 2))
```

図を読みます。

- 赤い矢印（速度）は、いつも軌道に接しています。上りでは右上向き、最高点では真横、下りでは右下向きです
- 青い矢印（$x$ 成分）は、どこでも同じ長さです。横方向は等速だからです
- 緑の矢印（$y$ 成分）は、上りでは上向きで短くなっていき、最高点で $0$ になり、下りでは下向きで長くなります
- 速さは、最高点で最小（$v_0\cos\theta \approx 14.1\ \mathrm{m/s}$）になります。投げ出した高さに戻ってきたときの速さは、投げ出したときと同じ $20\ \mathrm{m/s}$ です（向きは違います）。速さが「$x$ 成分と $y$ 成分の二乗の和の平方根」であることを、そのまま使いました

最高点でボールの動きが止まるのではなく、**$y$ 方向だけが止まっている**ことに注意しましょう。

## 実例：バスケットボールのシュート

バスケットボールのリングの高さは $3.05\ \mathrm{m}$ です。フリースローの線から、リングの中心までの水平距離を約 $4.2\ \mathrm{m}$、ボールを手から放す高さを $2.0\ \mathrm{m}$ と仮定します（おおよその値です）。角度 $50°$ で投げるとして、リングの中心にちょうど届く速さ $v_0$ を求めてみます。手を放す位置を原点とし、$x = 4.2\ \mathrm{m}$ のとき、高さが $y = 3.05 - 2.0 = 1.05\ \mathrm{m}$ になればよいので、前の節で導いた軌道の式から、

$$v_0^2 = \frac{g\,x^2}{2\cos^2\theta\,(x\tan\theta - y)}$$

となります。軌道の式 $y = x\tan\theta - \dfrac{g\,x^2}{2 v_0^2\cos^2\theta}$ を $\dfrac{g\,x^2}{2 v_0^2\cos^2\theta} = x\tan\theta - y$ と並べ替え、両辺の逆数を取ってから $g\,x^2 / (2\cos^2\theta)$ を掛けると、この形になります。コードで、角度を変えながら必要な速さを計算してみましょう。

```python
g = 9.8
dx = 4.2             # リングまでの水平距離 [m]
dy = 3.05 - 2.0      # リングの高さ - 手を放す高さ [m]

angles = np.arange(40, 66, 1.0)                      # 角度 [度]
th = np.radians(angles)
v0_need = np.sqrt(g * dx ** 2 / (2 * np.cos(th) ** 2 * (dx * np.tan(th) - dy)))   # 必要な速さ [m/s]

best = np.argmin(v0_need)
print("角度 50 度のときの必要な速さ:", round(v0_need[angles == 50][0], 2), "m/s")
print("必要な速さが最小になる角度:", angles[best], "度、そのときの速さ:", round(v0_need[best], 2), "m/s")

plt.plot(angles, v0_need)
plt.xlabel("投げる角度 [度]")
plt.ylabel("リングに届く速さ v0 [m/s]")
plt.title("バスケットのシュート：角度と必要な速さ")
plt.grid(True)
plt.show()
```

角度 $50°$ のとき、必要な速さは約 $7.3\ \mathrm{m/s}$（時速約 $26\ \mathrm{km}$）です。必要な速さが最も小さいのは約 $52°$（約 $7.26\ \mathrm{m/s}$）で、$45°$ よりも少し大きい角度です（手を放す高さよりリングが高いためです。同じ高さに落ちるなら $45°$ が最小ですが、ここではリングのほうが高い所にあります）。

ここで気をつけたいのは、この計算が**ボールの中心がリングの中心にちょうど届く**ことだけを見ていて、空気の抵抗も、ボールの大きさも、リングに入る角度（浅い角度だと入りにくい）も考えていないことです。実際のシュートの感覚を完全には説明しませんが、「角度を変えると、必要な速さが変わる」という関係は、そのとおりに起きます。

## 差分の刻みを変えると

数値で速度を求めるとき、時間の刻みを大きくすると、差分の値は正しい値からずれます。第2回「位置・速度・加速度（数学：微分で動きを表す）」で見たことを、ここでも一度確かめておきます。前の節の $v_0 = 20\ \mathrm{m/s}$、$45°$ のボールについて、時刻 $t = 0.5\ \mathrm{s}$ の $v_y$ を、「$t$ から $t + h$ までの位置の変化を $h$ で割る」差分で求め、刻み $h$ を変えて、公式 $v_y = v_{y0} - g t$ と比べます。

```python
t_check = 0.5                  # 速度を調べる時刻 [s]
vy_true = vy0 - g * t_check    # 公式の値 [m/s]

def y_of(t):
    return vy0 * t - 0.5 * g * t ** 2

for h in [0.5, 0.1, 0.01, 0.001]:
    vy_num = (y_of(t_check + h) - y_of(t_check)) / h
    print("h =", h, "s : v_y =", round(vy_num, 4), "m/s、公式との差", round(vy_num - vy_true, 4), "m/s")
```

$h$ を小さくするほど、差が小さくなります（この例では差は $-\tfrac{1}{2} g h$ で、$h$ に比例して減ります。$y$ が $t$ の2次式なので、$\bigl(y(t+h) - y(t)\bigr)/h = v_{y0} - g t - \tfrac{1}{2} g h$ と、手で計算しても出せます）。刻みを小さくすると正しい値に近づく、という第2回の結論が、ベクトルの成分の動きでも同じように成り立つことが分かります。刻みの影響は、第6回「運動方程式をコンピュータで解く」でも、本格的に調べます。

## 例題

### 問1

2つのベクトル $\vec{a} = (2, 3)$、$\vec{b} = (4, -1)$ について、$\vec{a} + \vec{b}$、$\vec{a} - \vec{b}$、$3\vec{a}$、$\vec{a}$ と $\vec{b}$ のそれぞれの大きさを、NumPy で求めましょう。また、$|\vec{a} + \vec{b}|$ と $|\vec{a}| + |\vec{b}|$ のどちらが大きいかを確かめましょう。

詰まったら AI にこう聞いてみよう：

```text
答えは言わずに、ヒントを1つだけください。
NumPy の配列で表した2つのベクトルの足し算と、ベクトルの大きさ（長さ）の求め方を、
np.array と np.linalg.norm を使う形で、別の数値の例で見せてください。
```

```python
# ここに書いてみよう
```

### 問2

ボールを、速さ $25\ \mathrm{m/s}$、水平から $30°$ の向きに、地面から投げます（空気の抵抗は無視、$g = 9.8\ \mathrm{m/s^2}$）。初速度の $x$ 成分と $y$ 成分、最高点に着く時刻、滞空時間、到達距離を求めましょう。

詰まったら AI にこう聞いてみよう：

```text
答えは言わずに、ヒントを1つだけください。
速さ 25 m/s、角度 30 度で投げたボールの初速度ベクトルの成分を求めるとき、
cos と sin のどちらがどの成分に対応するかと、度とラジアンの注意点を教えてください。
```

```python
# ここに書いてみよう
```

### 問3

問2の投げ方で、時刻 $0.5\ \mathrm{s}$、$1.0\ \mathrm{s}$、$2.0\ \mathrm{s}$ でのボールの位置ベクトルと速度ベクトル、そのときの速さを求めましょう。さらに、$2.0\ \mathrm{s}$ のときのボールが上りか下りかを、速度の $y$ 成分の符号から答えましょう。

詰まったら AI にこう聞いてみよう：

```text
答えは言わずに、ヒントを1つだけください。
等加速度運動の速度 v_y = v_y0 - g t の符号から、ボールが上っているか下っているかを
判断するやり方を、別の数値で見せてください。
```

```python
# ここに書いてみよう
```

### 問4

速さ $20\ \mathrm{m/s}$ で、投げる角度を $30°$、$45°$、$60°$、$75°$ と変えて投げたときの軌道を、1枚のグラフに重ねて描きましょう（軸の名前と凡例を付けます）。それぞれの到達距離と最高の高さを表示し、到達距離が最も長い角度を答えましょう。地面から投げて地面に落ちるとき、$30°$ と $60°$ の到達距離はなぜ同じになるのでしょうか。

詰まったら AI にこう聞いてみよう：

```text
答えは言わずに、ヒントを1つだけください。
角度ごとに投げた軌道を for 文で1枚のグラフに重ねて描くとき、
角度の配列を用意してループで回す書き方の骨組みだけを見せてください。
```

```python
# ここに書いてみよう
```

## この回のポイント

- ベクトルは大きさと向きをもつ量で、成分の組で表し、NumPy の配列で扱える。足し算・引き算・定数倍は成分ごと。大きさは $\sqrt{a_x^2 + a_y^2}$ で、成分の和ではない
- 位置・速度・加速度はベクトルで、微分は成分ごとにする。速度ベクトルは軌道の接線の向きを指し、その大きさが速さ
- 重力だけのとき、加速度は $(0, -g)$。$x$ 方向は等速、$y$ 方向は等加速度で、軌道は放物線になる。最高点で止まるのは $y$ 方向の動きだけで、加速度は $-g$ のまま

## 解答

### 問1の解答

```python
a = np.array([2.0, 3.0])
b = np.array([4.0, -1.0])

print("a + b =", a + b)
print("a - b =", a - b)
print("3 * a =", 3 * a)
print("|a| =", np.linalg.norm(a), "、|b| =", np.linalg.norm(b))
print("|a + b| =", np.linalg.norm(a + b), "、|a| + |b| =", np.linalg.norm(a) + np.linalg.norm(b))
```

$\vec{a} + \vec{b} = (6, 2)$、$\vec{a} - \vec{b} = (-2, 4)$、$3\vec{a} = (6, 9)$、$|\vec{a}| = \sqrt{13} \approx 3.61$、$|\vec{b}| = \sqrt{17} \approx 4.12$ です。$|\vec{a} + \vec{b}| = \sqrt{40} \approx 6.32$ で、$|\vec{a}| + |\vec{b}| \approx 7.73$ のほうが大きくなります。2つのベクトルが同じ向きでないと、足した大きさは、大きさの足し算より小さくなります。

### 問2の解答

```python
g = 9.8
v0 = 25.0
theta = np.radians(30.0)

vx0 = v0 * np.cos(theta)
vy0 = v0 * np.sin(theta)
t_top = vy0 / g
t_fly = 2 * vy0 / g
R = vx0 * t_fly

print("vx0 =", round(vx0, 3), "m/s、vy0 =", round(vy0, 3), "m/s")
print("最高点の時刻:", round(t_top, 3), "s、滞空時間:", round(t_fly, 3), "s")
print("到達距離:", round(R, 2), "m")
print("確認（v0^2 sin(2θ) / g）:", round(v0 ** 2 * np.sin(2 * theta) / g, 2), "m")
```

$v_{x0} \approx 21.65\ \mathrm{m/s}$、$v_{y0} = 12.5\ \mathrm{m/s}$、最高点の時刻は約 $1.28\ \mathrm{s}$、滞空時間は約 $2.55\ \mathrm{s}$、到達距離は約 $55.2\ \mathrm{m}$ です。第1回の式 $R = v_0^2\sin 2\theta / g$ とも一致します。

### 問3の解答

```python
for tt in [0.5, 1.0, 2.0]:
    r = np.array([vx0 * tt, vy0 * tt - 0.5 * g * tt ** 2])
    v = np.array([vx0, vy0 - g * tt])
    print("t =", tt, "s : r =", np.round(r, 2), "m、v =", np.round(v, 2), "m/s、速さ =", round(np.linalg.norm(v), 2), "m/s")
```

$t = 0.5\ \mathrm{s}$ では $\vec{r} \approx (10.83,\ 5.02)\ \mathrm{m}$、$\vec{v} \approx (21.65,\ 7.6)\ \mathrm{m/s}$、速さは約 $22.95\ \mathrm{m/s}$ です。$t = 1.0\ \mathrm{s}$ では $\vec{r} \approx (21.65,\ 7.6)\ \mathrm{m}$、$\vec{v} \approx (21.65,\ 2.7)\ \mathrm{m/s}$、速さは約 $21.82\ \mathrm{m/s}$ です。$t = 2.0\ \mathrm{s}$ では $\vec{r} \approx (43.30,\ 5.4)\ \mathrm{m}$、$\vec{v} \approx (21.65,\ -7.1)\ \mathrm{m/s}$、速さは約 $22.79\ \mathrm{m/s}$ です。$t = 2.0\ \mathrm{s}$ では $v_y$ が負なので、ボールは**下り**です（最高点は約 $1.28\ \mathrm{s}$ だったので、それを過ぎています）。速さは、最高点（$1.28\ \mathrm{s}$）で最小になり、前後で大きくなります。

### 問4の解答

```python
g = 9.8
v0 = 20.0

for deg in [30, 45, 60, 75]:
    th = np.radians(deg)
    t_fly = 2 * v0 * np.sin(th) / g
    t = np.linspace(0, t_fly, 200)
    x = v0 * np.cos(th) * t
    y = v0 * np.sin(th) * t - 0.5 * g * t ** 2
    plt.plot(x, y, label=str(deg) + " 度")
    print(deg, "度：到達距離", round(x[-1], 2), "m、最高の高さ", round(y.max(), 2), "m")

plt.xlabel("水平距離 x [m]")
plt.ylabel("高さ y [m]")
plt.title("投げる角度と軌道（v0 = 20 m/s）")
plt.gca().set_aspect("equal")
plt.legend()
plt.grid(True)
plt.show()
```

到達距離は、$30°$ と $60°$ がどちらも約 $35.35\ \mathrm{m}$、$45°$ が約 $40.82\ \mathrm{m}$ で最も長く、$75°$ は約 $20.41\ \mathrm{m}$ です（$15°$ で投げたときと同じ距離）。ここでの「同じ距離」や「$45°$ で最も長い」は、空気の抵抗がなく、投げた高さと同じ高さに落ちるときだけ成り立ちます（実例のバスケットのように落ちる所の高さが違うと、成り立ちません）。最高の高さは、角度が大きいほど高くなり、$30°$ で約 $5.10\ \mathrm{m}$、$60°$ で約 $15.31\ \mathrm{m}$ です。$30°$ と $60°$ が同じ距離になるのは、$R = v_0^2\sin 2\theta/g$ で、$\sin 60° = \sin 120°$ だからです（$\theta$ と $90° - \theta$ で、$\sin 2\theta$ の値が同じになります）。$60°$ のほうが高く上がって、その分滞空時間が長く（約 $3.53\ \mathrm{s}$、$30°$ は約 $2.04\ \mathrm{s}$）、$x$ 方向の速さが遅い（$v_0\cos 60° = 10\ \mathrm{m/s}$、$30°$ は約 $17.3\ \mathrm{m/s}$）ので、掛け算 $v_x \times t_\text{滞空}$ が同じになります（$v_x\,t_\text{滞空} = 2v_0^2\sin\theta\cos\theta/g$ は、$\theta$ と $90° - \theta$ で $\sin$ と $\cos$ が入れ替わるだけです）。

次の回：第4回「運動の3つの法則（力と加速度）」
