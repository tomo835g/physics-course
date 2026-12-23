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

# 教材1「物理のための数学」第2部 第18回　場所ごとに決まる量（スカラー場とベクトル場）を絵にする

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/1_math/part2/18_scalar_and_vector_fields.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

**この回でできるようになること**

- 「場所ごとに決まる量」を、大きさだけの量（スカラー場：気温、地形の高さ、気圧）と、向きもある量（ベクトル場：風、重力、電場）に分けて言え、格子点の配列として持てる
- スカラー場を、色（カラーマップ）と等高線で描き、等高線の混み具合から坂の急さを読める
- ベクトル場を、矢印の図（`quiver`）と流線（`streamplot`）で描き分け、低気圧のまわりの風、地球のまわりの重力、点電荷のまわりの電場の形を言える

**先に済ませておく回**：第7回「ベクトル：向きと大きさのある量」、第14回「変数が2つ以上の関数と偏微分」

```python
!pip install matplotlib-fontja
```

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib_fontja
from scipy import constants
```

## 場所ごとに決まる量：「場」とは

天気予報の天気図を思い出してください。地図の上に、等圧線（同じ気圧の場所を結んだ線）や、風を表す矢印が描いてあります。気温の分布図なら、地図が色分けされています。どれも、**場所を決めると値が決まる**量を、地図の上に描いたものです。

物理では、場所ごとに決まる量を**場**（ば）といいます。2 種類あります。

- **スカラー場**：場所ごとに「数」（大きさだけの量）が決まる。気温 $T(x,y)$ [℃]、地形の高さ $h(x,y)$ [m]、気圧 $p(x,y)$ [hPa]
- **ベクトル場**：場所ごとに「ベクトル」（大きさと向きのある量。第7回「ベクトル：向きと大きさのある量」）が決まる。風の速度 $\vec v(x,y)$ [m/s]、重力の場、電場

第14回「変数が2つ以上の関数と偏微分」で、$h(x,y)$ や $T(x,y)$ という 2 変数の関数を扱いました。スカラー場は、あの関数のことです。新しいのは、**ベクトルを値にもつ関数**、つまりベクトル場です。2 次元なら、場所 $(x,y)$ ごとに、2 つの成分を返す関数の組

$$
\vec F(x,y)=\bigl(F_x(x,y),\ F_y(x,y)\bigr)
$$

になります。3 次元なら成分が 3 つです。

場は、**時刻によっても変わる**ことがあります（天気図は、毎日違います）。この回では、時刻を止めた 1 枚の絵（ある時刻の天気図）を考えます。

この回の目的は、場を**絵にする**ことです。式を見ただけでは形が思い浮かびにくい場も、絵にすると、何が起きているかが見えます。次の回から、場に対する計算（勾配・線積分・発散・回転）を始めますが、その計算が何を測っているのかを、絵の上で見られるようになるのが、この回のねらいです。

## スカラー場を絵にする：地形の高さ

スカラー場は、どう絵にするのでしょうか。紙は 2 次元なので、2 次元の場所ごとに 1 つの数を、何かで表さなければなりません。方法は 3 つあります。

- **色**（カラーマップ）：数の大きさを、色の違いで表す
- **等高線**：同じ値の場所を線で結ぶ
- **3 次元の面**：値を高さにして、斜めから見る（第14回で見ました）

地形で試します。第14回と同じ、2 つの山がある地形の高さ [m] です。

```python
def height(x, y):
    # 2 つの山がある地形の高さ [m]（x, y は m）
    return 100 * np.exp(-(x**2 + y**2) / 8) + 30 * np.exp(-((x - 4)**2 + (y + 2)**2) / 2)
```

場を描くには、まず**格子点**を作ります。$x$ の値を並べた配列と $y$ の値を並べた配列から、`np.meshgrid` で、すべての組み合わせの座標の表を作ります。そこに関数を当てはめると、**各格子点での値の表**（2 次元の配列）ができます。場は、コンピュータの中では、この表として持つことになります。

```python
x = np.linspace(-6, 8, 15)        # x の値 15 個（間隔 1 m）
y = np.linspace(-6, 6, 13)        # y の値 13 個（間隔 1 m）
X, Y = np.meshgrid(x, y)          # X[i, j], Y[i, j] が、格子点 (i 行 j 列) の座標
H = height(X, Y)                  # 各格子点での高さ [m]

print("X の形:", X.shape, "（行が y、列が x の向き）")
print("原点 (x=0, y=0) の高さ [m]:", H[6, 6])
print("H の一部（y = 2, 1, 0, -1, -2 m の行、x = -2〜2 m の列）[m]")
print(np.round(H[4:9, 4:9][::-1], 1))
```

行が $y$、列が $x$ の向きに並ぶことに、気をつけてください（`meshgrid` の標準の並べ方です）。表の中央に、頂上の $100\ \mathrm m$ があります。

この表を、色で描きます。`pcolormesh` は、格子点の値を、色のついたマスとして描きます。等高線は `contour`（線だけ）と `contourf`（線の間を塗りつぶす）です。細かく描きたいので、格子を $0.1\ \mathrm m$ 間隔に細かくして描き直します。

```python
x = np.linspace(-6, 8, 281)
y = np.linspace(-6, 6, 241)
X, Y = np.meshgrid(x, y)
H = height(X, Y)

fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

# 左：色（カラーマップ）
m0 = axes[0].pcolormesh(X, Y, H, cmap="viridis", shading="auto")
fig.colorbar(m0, ax=axes[0], label="高さ h [m]")
axes[0].set_title("色で表す")

# 中：塗りつぶした等高線
m1 = axes[1].contourf(X, Y, H, levels=np.arange(0, 101, 10), cmap="viridis")
fig.colorbar(m1, ax=axes[1], label="高さ h [m]")
axes[1].set_title("等高線（塗りつぶし）")

# 右：線だけの等高線（線に値を書く）
cs = axes[2].contour(X, Y, H, levels=np.arange(10, 101, 10), colors="k", linewidths=0.8)
axes[2].clabel(cs, fmt="%d m", fontsize=8)
axes[2].set_title("等高線（線だけ、値つき）")

for ax in axes:
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_aspect("equal")
plt.tight_layout()
plt.show()
```

3 つの絵は同じ情報の見せ方違いです。色は全体の分布が一目で分かり、線だけの等高線は、値を読み取るのに向いています。

等高線の読み方で、一番大事なのは次の 2 つです。

- **等高線が混んでいる所は、坂が急**（隣の線との間隔が狭い＝短い距離で高さが大きく変わる）
- **等高線は、交わらない**（同じ場所に高さが 2 つあることになるので）

右の図で、大きい山の斜面は線が詰まっていて急、右下の小さい山は低くて線が少ない、と読めます。登山の地図の読み方と同じです。

### やってみよう

`height` の中の `100` を `50` に変えて、等高線の図を描き直しましょう。頂上の高さが変わるのに加えて、線の混み具合（坂の急さ）はどう変わりますか。`levels` を `np.arange(10, 101, 10)` のままにすると、線は何本になりますか。

## 場の「切り口」を見る

場を絵にすると、2 次元の広がりが見えます。一方、ある直線に沿って値がどう変わるかを知りたいこともあります。たとえば、山を東西に横切る道の高さです。これは、第14回で習った「ほかの変数を止めて、1 つだけ動かす」ことです。$y$ を止めると、$h$ は $x$ だけの関数になります。

```python
fig, ax = plt.subplots(figsize=(7, 3.5))
for y0 in [0.0, -2.0, 3.0]:
    ax.plot(x, height(x, y0), label=f"y = {y0:+.0f} m")
ax.set_xlabel("x [m]")
ax.set_ylabel("高さ h [m]")
ax.set_title("山を東西に横切る道の高さ（y を止めた切り口）")
ax.legend()
plt.show()
```

$y=0\ \mathrm m$ の線は頂上を通るので、高い山が見えます。$y=-2\ \mathrm m$ の線は、右の小さい山の頂上 $(4,-2)$ を通るので、2 つ目の山が小さなこぶとして出ます。$y=+3\ \mathrm m$ は、どちらの山からも離れているので、低くなだらかです。**切り口の曲線は、場の一部を取り出したもの**です。

## 気温の分布：等温線

もう 1 つ、身近なスカラー場を描きます。暖房のある部屋の気温です。幅 $5\ \mathrm m$、奥行き $4\ \mathrm m$ の部屋で、左下の隅（$(0,0)$）にストーブがあり、右の壁（$x=5\ \mathrm m$）に大きな窓があるとします。気温を、次のように決めた**模型**で考えます（現実の部屋の気温は、これほどきれいではありません）。

$$
T(x,y)=16+8\,e^{-(x^2+y^2)/2}-4\,e^{-(5-x)}\quad[^\circ\mathrm C]
$$

第1項は部屋の基準の $16\ ^\circ\mathrm C$、第2項はストーブの近くが暖かい分、第3項は窓の近くが冷たい分です。同じ温度の場所を結んだ線を**等温線**といいます。等高線と同じで、温度の場の等高線です。

```python
def room_temperature(x, y):
    # ストーブ (0, 0) と窓 (x = 5 m) がある部屋の気温 [℃]（模型）
    return 16 + 8 * np.exp(-(x**2 + y**2) / 2) - 4 * np.exp(-(5 - x))

xr = np.linspace(0, 5, 101)
yr = np.linspace(0, 4, 81)
XR, YR = np.meshgrid(xr, yr)
TR = room_temperature(XR, YR)

fig, ax = plt.subplots(figsize=(7, 4.6))
m = ax.pcolormesh(XR, YR, TR, cmap="coolwarm", shading="auto")
fig.colorbar(m, ax=ax, label="気温 T [℃]")
cs = ax.contour(XR, YR, TR, levels=np.arange(12, 25, 2), colors="k", linewidths=0.8)
ax.clabel(cs, fmt="%d℃", fontsize=8)
ax.plot(0, 0, "r*", markersize=14)
ax.annotate("ストーブ", (0, 0), xytext=(2.0, 0.4), fontsize=9, arrowprops=dict(arrowstyle="->"))
ax.annotate("窓", (5, 2), xytext=(4.5, 2.5), fontsize=9, arrowprops=dict(arrowstyle="->"))
ax.set_xlabel("x [m]")
ax.set_ylabel("y [m]")
ax.set_aspect("equal")
ax.set_title("部屋の気温の分布（模型）")
plt.show()

print(f"ソファ (3 m, 2 m) の気温：{room_temperature(3, 2):.2f} ℃")
print(f"窓ぎわ (4.8 m, 2 m) の気温：{room_temperature(4.8, 2):.2f} ℃")
```

ストーブの近くに赤い暖かい山、窓の近くに青い冷たい谷があるのが分かります。等温線が混んでいる所（ストーブのすぐそば）では、気温が短い距離で大きく変わります。ストーブから $1\ \mathrm m$ 離れるだけで、数 ℃ 下がります。

ここで、場に値を問い合わせることは、関数に場所を渡して値をもらうことだ、とも見えます（最後の 2 行のように）。場は、「どこの値か」を指定して初めて 1 つの数になります。

## ベクトル場を矢印で描く

次に、ベクトル場です。ベクトル場を絵にする一番素直な方法は、**いろいろな場所に、その場所での矢印を描く**ことです。`quiver`（クイバー。「矢筒」の意味）を使います。第7回「ベクトル：向きと大きさのある量」で、1 本の矢印を描くのに使いました。今度は、**格子点ごとに 1 本ずつ**矢印を描きます。

まず簡単な場で、描き方に慣れます。たとえば、場所によらず風が一定（全部同じ矢印）の場は、描いても面白くありません。そこで、場所によって変わる場として、水の入った桶をかき回したときの水の速度のような、次の場を考えます。

$$
\vec v(x,y)=\bigl(-y,\ x\bigr)\times 0.01\ \mathrm{m/s}
$$

（$x,y$ は m の数値。たとえば $(1,0)$ の点では $(0,\,0.01)$ m/s）。これは、原点のまわりを反時計回りに回る場です。

```python
xs = np.linspace(-2, 2, 9)             # 格子点は 9 × 9（間隔 0.5 m）
ys = np.linspace(-2, 2, 9)
XS, YS = np.meshgrid(xs, ys)

U = -YS * 0.01                         # 速度の x 成分 [m/s]
V = XS * 0.01                          # 速度の y 成分 [m/s]

fig, ax = plt.subplots(figsize=(5, 5))
q = ax.quiver(XS, YS, U, V, angles="xy", color="tab:blue")
ax.quiverkey(q, 0.72, 1.04, 0.02, "0.02 m/s", labelpos="E")   # 矢印の長さの目安
ax.set_xlabel("x [m]")
ax.set_ylabel("y [m]")
ax.set_aspect("equal")
ax.set_title("原点のまわりを回る場", loc="left")
plt.show()

print("点 (2, 0) での速度 [m/s]:", U[4, 8], V[4, 8])
print("点 (0, 2) での速度 [m/s]:", U[8, 4], V[8, 4])
```

`quiver(X, Y, U, V)` の 4 つの引数は、矢印の**根もとの座標** `X, Y` と、矢印の**成分** `U, V` です。ここで気をつけることが 2 つあります。

- **矢印は、その点での値を表す**。矢印の根もとが、その場所です。矢印が「物がそこまで動く」ことを表しているわけではありません（第7回「ベクトル：向きと大きさのある量」の変位の矢印とは、使い方が違います）
- **矢印の長さは、図の見やすさのために縮尺が自動で決まる**。`quiverkey` で「この長さが $0.02\ \mathrm{m/s}$」という目安を図に添えておくと、長さから大きさが読めます。ここでは `angles="xy"` を付けて、矢印の向きが軸の目盛りどおりになるようにしています（`set_aspect("equal")` と合わせて）

絵から分かることは、中心から遠いほど矢印が長く（速く）、向きは反時計回りです。点 $(2,0)$ では $+y$ 向き、点 $(0,2)$ では $-x$ 向きの矢印です。

### やってみよう

`U` と `V` の符号を両方とも反対にして、回る向きが逆になることを確かめましょう。次に、`U = XS * 0.01` と `V = YS * 0.01` にして、矢印がどう見えるか描いてみましょう。「回る」場と、この「湧き出す」場の違いは、第20回「湧き出しと渦（発散と回転）と、面を貫く量（面積分）」で、数で測れるようになります。

## 流線：矢印をつないで、流れを見る

矢印の図は、格子点の間の様子は見えにくく、格子を細かくすると矢印が重なって見づらくなります。もう 1 つの描き方が**流線**です。ある点から出発して、**その場所の矢印の向きに少し進み、着いた場所の矢印の向きにまた少し進む**、ということを繰り返してできる線です。矢印に接しながら進む線、と言ってもよいでしょう。

`streamplot` で描きます。上の回る場で試します。

```python
xf = np.linspace(-2, 2, 81)
yf = np.linspace(-2, 2, 81)
XF, YF = np.meshgrid(xf, yf)
UF = -YF * 0.01
VF = XF * 0.01
speed = np.hypot(UF, VF)                       # 速さ [m/s]

fig, ax = plt.subplots(figsize=(5.6, 5))
st = ax.streamplot(XF, YF, UF, VF, color=speed, cmap="viridis", linewidth=1.5, density=1.2)
fig.colorbar(st.lines, ax=ax, label="速さ [m/s]")
ax.set_xlabel("x [m]")
ax.set_ylabel("y [m]")
ax.set_aspect("equal")
ax.set_title("回る場の流線（色は速さ）")
plt.show()
```

流線は、原点を中心とする同心円になります。場がどう流れているのかが、矢印より分かりやすいでしょう。色で速さを示しています（外側ほど速い）。

流線について、気をつけることがあります。

- 流線の**向き**は、`streamplot` が線に矢じりを付けてくれる。線の**混み具合**は、描き方の設定（`density`）で決まるもので、場の強さを表すとは限らない。強さは、色で見る
- **時間とともに変わらない**（定常の）流れでは、流線は、流れに乗った粒が実際にたどる道すじ（軌跡）と同じになる。実際の風のように時間とともに変わる流れでは、同じとは限らない（流線は、ある瞬間の矢印を結んだ線にすぎない）

## 実例：低気圧のまわりの風と等圧線

ここまでの道具を使って、天気図の一部を、模型で作ってみましょう。北半球の低気圧は、中心の気圧が低く、まわりで風が**反時計回りに吹き、中心へ少し吹き込みます**。これを、スカラー場（気圧）とベクトル場（風）の組として描きます。ここでは、地面の近くの様子の**模式的な場**を、次の式で決めます（実際の天気図のデータではありません）。座標 $x,y$ は低気圧の中心からの距離 [km] です。

$$
p(x,y)=1010-30\,e^{-r^2/(2L^2)}\ \ [\mathrm{hPa}],\qquad
\vec v=\frac{V_0}{L}\,e^{-r^2/(2L^2)}\,\bigl(-y-cx,\ \ x-cy\bigr)\ \ [\mathrm{m/s}]
$$

$r=\sqrt{x^2+y^2}$、$L=300\ \mathrm{km}$ です。気圧は、中心で $980\ \mathrm{hPa}$、遠くで $1010\ \mathrm{hPa}$ です。風の式の $(-y,\,x)$ の部分が反時計回りの渦、$(-cx,\,-cy)$ の部分が中心へ向かう吹き込み（$c=0.3$ とします）で、$V_0=30\ \mathrm{m/s}$ とします。係数 $V_0/L$ の $L$ は、座標を km で書いたときに、速さが m/s になるようにそろえるものです（括弧の中は km、割り算で割合になります）。

```python
L = 300.0                 # 低気圧の大きさ [km]
V0 = 30.0                 # 風の強さの目安 [m/s]
c = 0.3                   # 中心への吹き込みの割合

def pressure(x, y):
    # 気圧 [hPa]（x, y は km）
    r2 = x**2 + y**2
    return 1010 - 30 * np.exp(-r2 / (2 * L**2))

def wind(x, y):
    # 風の速度 (u, v) [m/s]（x, y は km）
    g = V0 / L * np.exp(-(x**2 + y**2) / (2 * L**2))
    return g * (-y - c * x), g * (x - c * y)

# 細かい格子（等圧線・流線用）と、粗い格子（矢印用）
xa = np.linspace(-900, 900, 181)
XA, YA = np.meshgrid(xa, xa)
xb = np.linspace(-800, 800, 9)
XB, YB = np.meshgrid(xb, xb)

PA = pressure(XA, YA)
UB, VB = wind(XB, YB)

fig, axes = plt.subplots(1, 2, figsize=(12, 5.4))

# 左：等圧線（スカラー場）だけ
cs = axes[0].contour(XA, YA, PA, levels=np.arange(980, 1011, 4), colors="k", linewidths=0.8)
axes[0].clabel(cs, fmt="%d", fontsize=8)
axes[0].set_title("等圧線 [hPa]（4 hPa ごと）")

# 右：等圧線の上に、風の矢印（ベクトル場）を重ねる
axes[1].contour(XA, YA, PA, levels=np.arange(980, 1011, 4), colors="gray", linewidths=0.6)
q = axes[1].quiver(XB, YB, UB, VB, np.hypot(UB, VB), angles="xy", cmap="viridis")
fig.colorbar(q, ax=axes[1], label="風速 [m/s]")
axes[1].set_title("等圧線と風（矢印）")

for ax in axes:
    ax.set_xlabel("x [km]")
    ax.set_ylabel("y [km]")
    ax.set_aspect("equal")
plt.tight_layout()
plt.show()

print(f"中心の気圧：{pressure(0, 0):.0f} hPa")
speed_line = np.hypot(*wind(xa, 0 * xa))
print(f"風が最も強いのは中心から約 {abs(xa[np.argmax(speed_line)]):.0f} km、そのときの風速 約 {speed_line.max():.1f} m/s")
```

中心から約 $300\ \mathrm{km}$ のところで風が最も強く、そこは等圧線が最も混んでいる所とほぼ重なります。**等圧線が混んでいる（気圧が急に変わる）所ほど風が強い**。これは、天気図でよく言われることです（この模型では、そうなるように式を選んであります）。矢印は、等圧線にほぼ沿いながら、少し低い側（中心側）に向いています。

絵が教えてくれることは、ほかにもあります。同じ場を、流線で描いてみましょう。

```python
UA, VA = wind(XA, YA)

fig, ax = plt.subplots(figsize=(6, 5.4))
st = ax.streamplot(XA, YA, UA, VA, color=np.hypot(UA, VA), cmap="viridis", density=1.3, linewidth=1.3)
fig.colorbar(st.lines, ax=ax, label="風速 [m/s]")
ax.plot(0, 0, "r*", markersize=12)
ax.set_xlabel("x [km]")
ax.set_ylabel("y [km]")
ax.set_aspect("equal")
ax.set_title("低気圧のまわりの風の流線（模型）")
plt.show()
```

流線は、中心に向かってうず巻き状に巻き込んでいきます。矢印の図では見えにくかった「中心に吹き込む」様子が、よく見えます。

ここで、「なぜ風は、気圧の低い方へまっすぐ吹かずに、等圧線に沿って回るのか」と思うかもしれません。主な理由は地球の自転です（コリオリの力。教材2「力学」第2部 第16回「動いている乗り物の中から見た運動（慣性力・遠心力・コリオリの力）」で出てきます）。地面の近くでは、これに地面との摩擦が加わるので、風は等圧線を少し横切って中心へ吹き込みます。詳しい仕組みは気象学の話になるので、この回では、「そういう形の場がある」ことだけを使います。この模型の風の式は、形を整えるためにこの回で決めたものであって、気圧の式から風を計算したのではありません。

### やってみよう

`c = 0.3` を `0` にすると、風は等圧線にぴったり沿う円になります。`c = 1.0` にすると、風はどう変わるでしょうか。流線を描いて確かめましょう。また、`V0` を 2 倍にしたら、最大風速は何 m/s になりますか。

## 重力の場：地球のまわり

物理でいちばん身近なベクトル場は、重力の場でしょう。質量 $m$ の物体が地球から受ける重力は、地球の質量 $M$、地球の中心からの距離 $r$ を使って、中心に向かう向きで大きさ $G\dfrac{Mm}{r^2}$ です（万有引力の法則。教材2「力学」第1部 第13回「万有引力と惑星の動き」）。この力を物体の質量 $m$ で割った

$$
\vec g(\vec r)=\frac{\vec F}{m}=-\frac{GM}{r^2}\,\frac{\vec r}{r}\quad[\mathrm{N/kg}=\mathrm{m/s^2}]
$$

を、**重力の場**（重力加速度の場）といいます。$\vec r$ は地球の中心から見た場所の位置ベクトル、$\vec r/r$ はその向きの長さ 1 のベクトルです。マイナスは、中心に向かうことを表します。場所ごとに矢印が決まるので、これはベクトル場です。

数値を調べましょう。$G$ は `scipy.constants` の値、地球の質量と半径はよく知られた値（$M=5.97\times10^{24}\ \mathrm{kg}$、地球の平均の半径 $R=6.371\times10^{6}\ \mathrm m$）を使います。

```python
G = constants.G                 # 万有引力定数 [m^3/(kg s^2)]
M_earth = 5.97e24               # 地球の質量 [kg]
R_earth = 6.371e6               # 地球の平均の半径 [m]

def gravity(x, y):
    # 地球の中心を原点とした平面の上の点 (x, y) [m] での重力の場 (gx, gy) [m/s^2]
    r = np.hypot(x, y)
    return -G * M_earth * x / r**3, -G * M_earth * y / r**3

g_surface = G * M_earth / R_earth**2
print(f"地表（r = R）：{g_surface:.2f} m/s^2")
for factor in [2, 3]:
    print(f"地球の中心から {factor} R（地表から {(factor - 1) * R_earth / 1e3:,.0f} km）：{g_surface / factor**2:.2f} m/s^2")
h_iss = 4.0e5                   # 国際宇宙ステーションの高度のおよその値 [m]（約 400 km）
print(f"高度 400 km：{G * M_earth / (R_earth + h_iss)**2:.2f} m/s^2")
```

地表では $9.8\ \mathrm{m/s^2}$ 程度です。よく見る $9.80665\ \mathrm{m/s^2}$ は「標準重力」という、国際的に約束して決めた値で、実際の地表の重力加速度は、場所によって約 $9.78$（赤道）〜$9.83\ \mathrm{m/s^2}$（北極・南極）と違います。違いが出るのは、地球の自転（遠心力。教材2「力学」第2部 第16回）と、地球が完全な球ではないためです。上の計算は、自転を入れず、地球を完全な球としたものです。距離が 2 倍になれば、重力は $1/4$ です（$r^2$ に反比例する。**逆二乗則**）。国際宇宙ステーションのある高度 $400\ \mathrm{km}$ でも、重力は地表の約 $89\ \%$ あります。宇宙飛行士が「無重力」に見えるのは、重力が無いからではなく、ステーションと一緒に落ち続けている（自由落下している）ためです。

さて、場の形を絵にします。地球の中心を原点にして、断面（平面）に矢印を描きます。

```python
R_km = R_earth / 1e3                              # [km]
lim = 4 * R_earth
xg = np.linspace(-lim, lim, 16)             # 偶数個にして、格子点が地球の中心に来ないようにする
XG, YG = np.meshgrid(xg, xg)
r_grid = np.hypot(XG, YG)
outside = r_grid > R_earth                         # 地球の外側だけ描く（内側の式は別になる）
GX, GY = gravity(XG, YG)
GX = np.where(outside, GX, np.nan)
GY = np.where(outside, GY, np.nan)
gmag = np.hypot(GX, GY)

fig, ax = plt.subplots(figsize=(6, 6))
ax.add_patch(plt.Circle((0, 0), R_earth / 1e6, color="lightsteelblue"))     # 地球（単位は 1000 km）
q = ax.quiver(XG / 1e6, YG / 1e6, GX, GY, gmag, angles="xy", cmap="viridis",
              scale=70)                                   # scale を大きくすると矢印は短くなる（中心を突き抜けない長さにした）
fig.colorbar(q, ax=ax, label="重力の場の強さ [m/s²]")
ax.set_xlabel("x [1000 km]")
ax.set_ylabel("y [1000 km]")
ax.set_aspect("equal")
ax.set_title("地球のまわりの重力の場（断面）")
plt.show()
```

全部の矢印が地球の中心を向き、遠くなるほど矢印は短い（弱い）です。ここで、地球から見て小さな範囲だけを拡大すると、どう見えるでしょうか。たとえば、地表の $1\ \mathrm{km}$ 離れた 2 点で、重力の向きがどれだけ違うかを、数値で見ます。

```python
# 地表の 2 点 A（真上の点）、B（そこから地表を 1 km 進んだ点）の重力の向きを比べる
d = 1.0e3                                               # 2 点の水平距離 [m]
A = np.array([0.0, R_earth])
B = np.array([R_earth * np.sin(d / R_earth), R_earth * np.cos(d / R_earth)])
gA = np.array(gravity(*A))
gB = np.array(gravity(*B))
cos_angle = np.dot(gA, gB) / (np.linalg.norm(gA) * np.linalg.norm(gB))
angle_deg = np.degrees(np.arccos(np.clip(cos_angle, -1, 1)))
print(f"A での重力：{gA} m/s²")
print(f"B での重力：{gB} m/s²")
print(f"2 点の重力のなす角：{angle_deg:.4f} 度、強さの比 {np.linalg.norm(gB) / np.linalg.norm(gA):.6f}")
```

$1\ \mathrm{km}$ 離れた 2 点で、重力の向きは $0.01$ 度ほどしか違いません。人の暮らす大きさの範囲では、重力の場は「**下向きに $9.8\ \mathrm{m/s^2}$ の一様な場**」とみなせます。高校の物理で $g=9.8\ \mathrm{m/s^2}$ を定数として使えたのは、この近似のおかげです。**場の形は、見る範囲の広さによって、見え方が違います**。

## 電場：電荷のまわりの力の場

重力の場とそっくりな形をしているのが、電荷のまわりの電場です。電荷 $q$ [C] をもつ小さな物体（**試験電荷**。もとの電荷の配置を乱さないほど小さい電荷）を置いたとき、それが受ける力 $\vec F$ を電荷 $q$ で割ったものが、その場所の**電場** $\vec E$ です。

$$
\vec E=\frac{\vec F}{q}\quad[\mathrm{N/C}=\mathrm{V/m}]
$$

原点に置かれた点電荷 $Q$ が作る電場は（真空中で）

$$
\vec E(\vec r)=\frac{1}{4\pi\varepsilon_0}\,\frac{Q}{r^2}\,\frac{\vec r}{r}
$$

で、$Q>0$ なら外向き、$Q<0$ なら内向きです（第17回「円や球に合った座標（極座標・円筒座標・球座標）」で、この式が $r$ だけで決まる形だと見ました）。成分で書けば、第17回の式 $E_x=\dfrac{kQx}{(x^2+y^2+z^2)^{3/2}}$（$k=\dfrac{1}{4\pi\varepsilon_0}$）です。重力の式とそっくりで、違いは「重力は引力だけで、電気の力は正負で引力にも斥力（押し合う力）にもなる」ことです。

2 つの電荷の場は、**1 つずつの場のベクトルの和**（重ね合わせ。第7回「ベクトル：向きと大きさのある量」のベクトルの足し算）になります。大きさの等しい正負の電荷が近くにある並び（**電気双極子**）を描いてみましょう。$+q$ を $(-0.05,0)\ \mathrm m$、$-q$ を $(+0.05,0)\ \mathrm m$ に置きます（$q=1\ \mathrm{nC}=10^{-9}\ \mathrm C$）。電場は 3 次元の場ですが、2 つの電荷を通る平面（$z=0$）での様子を描きます。

```python
k_e = 1 / (4 * np.pi * constants.epsilon_0)       # クーロンの法則の比例定数 [N m^2/C^2]
q = 1.0e-9                                         # 電荷の大きさ [C]（1 nC）

def point_charge_field(x, y, x0, y0, charge):
    # (x0, y0) にある点電荷 charge [C] が、平面 z = 0 の点 (x, y) [m] に作る電場 [N/C]
    dx, dy = x - x0, y - y0
    r3 = (dx**2 + dy**2) ** 1.5
    return k_e * charge * dx / r3, k_e * charge * dy / r3

def dipole_field(x, y):
    # +q が (-0.05, 0)、-q が (+0.05, 0) にあるときの電場（重ね合わせ）
    e1x, e1y = point_charge_field(x, y, -0.05, 0.0, +q)
    e2x, e2y = point_charge_field(x, y, +0.05, 0.0, -q)
    return e1x + e2x, e1y + e2y

print(f"k = {k_e:.3e} N m²/C²")
print(f"1 nC の点電荷から 5 cm の距離の電場の強さ：{k_e * q / 0.05**2:.0f} N/C")
```

点電荷の近くでは電場が無限に大きくなる（$r\to0$）ので、矢印の長さをそのまま描くと、電荷のそばの矢印だけが巨大になってしまいます。そこで、矢印は**向きだけ**を描き（長さを一定にして）、強さは色で表すことにします。

```python
xe = np.linspace(-0.15, 0.15, 24)          # 偶数個にして、電荷の位置の上に格子点が来ないようにする
ye = np.linspace(-0.15, 0.15, 24)
XE, YE = np.meshgrid(xe, ye)
EX, EY = dipole_field(XE, YE)
Emag = np.hypot(EX, EY)

fig, axes = plt.subplots(1, 2, figsize=(12, 5.6))

# 左：向きだけの矢印（長さをそろえる）、色は強さ [N/C] の対数
ax = axes[0]
qv = ax.quiver(XE, YE, EX / Emag, EY / Emag, np.log10(Emag), angles="xy", pivot="mid", cmap="plasma")
fig.colorbar(qv, ax=ax, label="log10（電場の強さ [N/C]）")
ax.set_title("矢印は向きだけ（色が強さ）")

# 右：電場の線（流線）。色は強さ
ax = axes[1]
xf = np.linspace(-0.15, 0.15, 300)           # 偶数個（電荷の位置に格子点が来ない）
XF, YF = np.meshgrid(xf, xf)
EXF, EYF = dipole_field(XF, YF)
st = ax.streamplot(XF, YF, EXF, EYF, color=np.log10(np.hypot(EXF, EYF)), cmap="plasma",
                   linewidth=1.2, density=1.8, arrowsize=1.2)

for a in axes:
    a.plot(-0.05, 0, "ro", markersize=9)
    a.plot(+0.05, 0, "bo", markersize=9)
    a.text(-0.05, 0.012, "+", ha="center", color="r", fontsize=12)
    a.text(+0.05, 0.012, "−", ha="center", color="b", fontsize=12)
    a.set_xlim(-0.15, 0.15)
    a.set_ylim(-0.15, 0.15)
    a.set_xlabel("x [m]")
    a.set_ylabel("y [m]")
    a.set_aspect("equal")
axes[1].set_title("電場の線（正電荷から出て、負電荷に入る）")
plt.tight_layout()
plt.show()
```

右の図の線を、**電気力線**（電場の線）といいます。正電荷から出て、負電荷に入ります。2 つの電荷のあいだでは、電場は正から負の向き（$+x$ 向き）で強くなっています。電荷から離れると、電場は急に弱くなります（正負が打ち消し合うので、1 つの点電荷の $1/r^2$ よりさらに速く、2 つの電荷の間隔 $10\ \mathrm{cm}$ より十分遠くでは $1/r^3$ のように弱くなります）。

電気力線についても、2 つ注意があります。

- 線は、電場の向きに接する線で、描き方の設定で混み具合が変わる点は、流線と同じ。強さは、色で見る（右の図の線の色も強さ）
- 正電荷を静かに置いたとき、動き出す最初の向きは電気力線に沿う。ただし、物体は動き出すと**慣性**で進み続けるので、通る道すじは電気力線と一致するとは限らない（流線と軌跡が違うことがある、のと似た注意）

## 場の絵が、次の回に何をつなぐか

この回で描いた絵を、次の回以降のことばで言い直しておきます。

- 地形の等高線の図で、「いちばん急な登りの向き」が、等高線に直角な向きに見えました。これを数で表す矢印（ベクトル場）が**勾配**です（第19回「坂の向き（勾配）と、線に沿って足す（線積分）」）。実は、重力の場も電場も、あるスカラー場（質量 1 kg あたりの位置エネルギー、電位）の勾配から作れます（向きと符号は逆になります。電場の場合は教材4「電磁気学」第1部 第7回「電位：電気の山と谷（電場はその坂）（数学：線積分と勾配）」）
- 場の中に**線**を引いて、線に沿って場を足し合わせる計算が**線積分**です。重力の場の中で物体を動かすときの仕事は、これで計算できます（第19回）
- 回る場と、湧き出す場（点電荷の場）は、見た目がまったく違います。違いを「発散」と「回転」という 2 つの量で測るのが第20回「湧き出しと渦（発散と回転）と、面を貫く量（面積分）」です

## 例題

### 問1：頂上の場所を、格子の表から探す（値を変えるだけ）

この回の地形 `height(x, y)` を、$x$ を $-6\sim8\ \mathrm m$、$y$ を $-6\sim6\ \mathrm m$ の範囲で、$0.1\ \mathrm m$ 間隔の格子で作ってください。

1. 配列 `H` の最大値と、その場所の $(x,y)$ を求めてください（ヒント：`np.argmax` と `np.unravel_index`）
2. 高さ $20\ \mathrm m$ の等高線を、赤い線で 1 本だけ描いてください。その線の内側は、何と何を含んでいますか（2 つの山の頂上は、どちらも内側か）

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを 1 つだけください。2 次元の配列の最大値の場所（行と列）を、NumPy で探して、座標に直す方法を教えてください」

### 問2：3 つの場を描き分ける（値を変えて見る）

次の 3 つの 2 次元ベクトル場（$x,y$ の値は $-2\sim2$ の範囲）を、`quiver`（矢印）と `streamplot`（流線）で並べて描いてください。

- 場A：$\vec F=(x,\ y)$
- 場B：$\vec F=(y,\ 0)$
- 場C：$\vec F=(-y,\ x)$

それぞれの形を、ことばで説明してください。どの場が点電荷の場に、どの場が回る風に似ていますか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを 1 つだけください。quiver と streamplot を同じ場に使って、左右に並べて描くコードの骨組みを教えてください」

### 問3：重力が 1 % 弱くなる高さ（自分で考えて書く）

地表の重力の強さが、$1\ \%$ 弱くなるのは、地表から何 km の高さでしょうか。次の順で考えてください。

1. 重力は $r^2$ に反比例するので、$g(r)/g(R)=0.99$ となる $r$ を、$R=6.371\times10^6\ \mathrm m$ を使って式で表す
2. コードで計算し、高さ（$r-R$）を km で出す
3. その高さで、本当に $0.99$ 倍になっているか、`gravity` 関数で確かめる（この回の `gravity` を、そのまま使ってよい）

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを 1 つだけください。g が r の 2 乗に反比例するとき、g が 1 % 小さくなる r を求める式の立て方を教えてください」

### 問4：同じ符号の 2 つの電荷（自分で考えて書く）

$+q$ の電荷 2 つを、$(-0.05,0)\ \mathrm m$ と $(+0.05,0)\ \mathrm m$ に置きます（$q=1\ \mathrm{nC}$）。この回の `point_charge_field` を使って、次を調べてください。

1. 2 つの電荷の中点 $(0,0)$ での電場を求める（なぜその値になるか、ことばで説明する）
2. 平面 $-0.15\le x,y\le0.15\ \mathrm m$ での電場の流線を描く
3. 電気双極子の図と見比べて、線の形が何が違うか、ことばで説明する

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを 1 つだけください。2 つの点電荷の電場を重ね合わせるとき、point_charge_field を 2 回呼んで成分ごとに足すには、どう書けばよいですか」

## この回のポイント

- 場所ごとに決まる量が**場**。数が決まる場が**スカラー場**（気温・高さ・気圧）、ベクトルが決まる場が**ベクトル場**（風・重力・電場）。コンピュータでは、格子点（`np.meshgrid`）での値の表として持つ
- スカラー場は、色（`pcolormesh`）と等高線（`contour`）で描く。等高線が混んでいる所は急で、等高線は交わらない。ベクトル場は、矢印（`quiver`）と流線（`streamplot`）で描く。矢印は「その点での値」を表し、流線は矢印に接する線で、混み具合は強さを表すとは限らない
- 重力の場も点電荷の電場も、中心からの距離の 2 乗に反比例し（逆二乗）、向きは中心を向く（重力）または中心から外向き／内向き（電場）。ごく狭い範囲では、重力の場は一様な下向きの場とみなせる。場の形は、見る範囲の広さによって見え方が変わる

## 解答

### 問1の解答

```python
x = np.linspace(-6, 8, 141)
y = np.linspace(-6, 6, 121)
X, Y = np.meshgrid(x, y)
H = height(X, Y)

i, j = np.unravel_index(np.argmax(H), H.shape)      # 行 i が y、列 j が x
print(f"最大の高さ {H[i, j]:.2f} m、場所 (x, y) = ({X[i, j]:.1f}, {Y[i, j]:.1f}) m")

fig, ax = plt.subplots(figsize=(6, 4.5))
ax.contour(X, Y, H, levels=[20], colors="r")
ax.contourf(X, Y, H, levels=[20, 200], colors=["#dddddd"], alpha=0.5)   # 20 m 以上を薄く塗る
ax.plot(0, 0, "k^")
ax.plot(4, -2, "k^")
ax.set_xlabel("x [m]")
ax.set_ylabel("y [m]")
ax.set_aspect("equal")
plt.show()
```

最大は $(0,0)$ の約 $100\ \mathrm m$ です。高さ $20\ \mathrm m$ の線は、1 本の閉じた線になり、大きい山も小さい山の頂上 $(4,-2)$ も、その内側に入ります（大きい山の裾が $(4,-2)$ のあたりで約 $8\ \mathrm m$ あり、小さい山の約 $30\ \mathrm m$ に足されるので、そこは約 $38\ \mathrm m$ です。2 つの山のあいだも $20\ \mathrm m$ を下回らず、線は 1 つにつながります）。図では、右下に小さなこぶができています。

### 問2の解答

```python
xs = np.linspace(-2, 2, 11)
XS, YS = np.meshgrid(xs, xs)
xf = np.linspace(-2, 2, 101)
XF, YF = np.meshgrid(xf, xf)

fields = {
    "場A：(x, y)": lambda X, Y: (X, Y),
    "場B：(y, 0)": lambda X, Y: (Y, 0 * X),
    "場C：(-y, x)": lambda X, Y: (-Y, X),
}

fig, axes = plt.subplots(2, 3, figsize=(13, 8))
for col, (name, f) in enumerate(fields.items()):
    u, v = f(XS, YS)
    axes[0, col].quiver(XS, YS, u, v, angles="xy")
    axes[0, col].set_title(name + "（矢印）")
    uf, vf = f(XF, YF)
    axes[1, col].streamplot(XF, YF, uf, vf, color="tab:blue", density=1.1)
    axes[1, col].set_title(name + "（流線）")
for ax in axes.ravel():
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal")
plt.tight_layout()
plt.show()
```

場Aは原点から外へ湧き出す形で、矢印は原点から離れるほど長くなります。正の点電荷の電場の形（外向き）に似ています（強さが距離とともに増える点は違います）。場Bは、$y=0$ の線では $0$、上半面では右向き、下半面では左向きで、$y$ の大きさに比例して強くなる、流れが「ずれる」形です（すべって動く 2 枚の板に挟まれた水のような流れ）。場Cは原点のまわりを反時計回りに回る形で、低気圧のまわりの風に似ています。見た目が全く違う 3 つの場を区別する数が、第20回「湧き出しと渦（発散と回転）と、面を貫く量（面積分）」の発散と回転です。

### 問3の解答

```python
R = R_earth
r_target = R / np.sqrt(0.99)                     # g は 1/r^2 なので g(r)/g(R) = (R/r)^2 = 0.99
print(f"高さ：{(r_target - R) / 1e3:.1f} km")

gx, gy = gravity(0.0, r_target)
print("g(r) / g(R) =", np.hypot(gx, gy) / g_surface)
```

$(R/r)^2=0.99$ から $r=R/\sqrt{0.99}$ で、$r-R\approx32\ \mathrm{km}$ です。地球の半径（約 $6371\ \mathrm{km}$）に比べればごくわずかで、旅客機の飛ぶ高さ（約 $10\ \mathrm{km}$）では、重力は約 $0.3\ \%$ しか弱くなりません。高校で重力加速度を定数とみなしたのは、よい近似です。

### 問4の解答

```python
def two_plus_field(x, y):
    e1x, e1y = point_charge_field(x, y, -0.05, 0.0, +q)
    e2x, e2y = point_charge_field(x, y, +0.05, 0.0, +q)
    return e1x + e2x, e1y + e2y

print("中点 (0, 0) での電場 [N/C]：", two_plus_field(0.0, 0.0))

xf = np.linspace(-0.15, 0.15, 300)
XF, YF = np.meshgrid(xf, xf)
EXF, EYF = two_plus_field(XF, YF)

fig, ax = plt.subplots(figsize=(6, 6))
ax.streamplot(XF, YF, EXF, EYF, color=np.log10(np.hypot(EXF, EYF)), cmap="plasma",
              linewidth=1.2, density=1.8)
ax.plot([-0.05, 0.05], [0, 0], "ro", markersize=9)
ax.set_xlim(-0.15, 0.15)
ax.set_ylim(-0.15, 0.15)
ax.set_xlabel("x [m]")
ax.set_ylabel("y [m]")
ax.set_aspect("equal")
ax.set_title("同じ符号の 2 つの電荷の電気力線")
plt.show()
```

中点では、左の電荷が作る電場（右向き）と、右の電荷が作る電場（左向き）が、大きさが等しく向きが反対なので、打ち消し合って $0$ です。線の形は、電気双極子では正の電荷から出た線が負の電荷に入って 2 つの電荷を結んでいたのに対して、同符号では、**線が互いに避け合い、中点のところで線が途切れ**（電場が $0$ の点）、線はみな外へ向かいます。2 つの電荷の間隔より十分遠くから見ると、電荷 $2q$ の 1 つの点電荷のように、放射状に広がります。

次の回：第19回「坂の向き（勾配）と、線に沿って足す（線積分）」
