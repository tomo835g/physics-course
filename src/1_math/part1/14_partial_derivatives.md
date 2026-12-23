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

# 教材1「物理のための数学」第1部 第14回　変数が2つ以上の関数と偏微分

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/1_math/part1/14_partial_derivatives.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

**この回でできるようになること**

- 変数が 2 つの関数（地図の高さ、気温、理想気体の圧力）を、等高線と 3D の面で絵にでき、偏微分「ほかの変数を止めて、1 つだけ動かしたときの変わる速さ」を、数値（中心差分）と SymPy の `diff` で求められる
- 2 階の偏微分と、微分の順番を入れかえても同じになること（なめらかな関数のとき）を、SymPy で確かめられる
- 全微分 $dz\approx\dfrac{\partial z}{\partial x}dx+\dfrac{\partial z}{\partial y}dy$ を使って、測定の誤差が結果にどう伝わるかを見積もれる。極大・極小の条件と、熱力学の「何を止めるか」の記号 $\left(\dfrac{\partial p}{\partial T}\right)_V$ を読める

**先に済ませておく回**：第3回「微分の復習：変わる速さを表す」、第6回「近くを直線や放物線で近づける（テイラー展開）」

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

## 変数が 2 つある関数

ここまでの関数は、ほとんど変数が 1 つでした（位置 $x(t)$ は時間 $t$ だけで決まる）。でも、身のまわりの量は、2 つ以上のものに決まることがよくあります。

- 地図の上の点の高さ $h(x,y)$ [m]。東西の位置 $x$ と南北の位置 $y$ [m] で決まる
- 部屋の中の気温 $T(x,y)$ [℃]。場所ごとに違う
- 理想気体の圧力 $p(V,T)=\dfrac{nRT}{V}$ [Pa]。体積 $V$ [m³] と温度 $T$ [K] で決まる（$n$ は物質量 [mol]、$R=8.314\ \mathrm{J/(mol\,K)}$ は気体定数。気体の式は、教材5「熱力学」で詳しくやります。ここでは「そういう式がある」として使います）

変数が 2 つだと、グラフは 2 次元の紙の上の曲線でなく、**面**になります。$z=f(x,y)$ の $z$ を、$(x,y)$ の上に立てた高さとして描くからです。ただ、面は紙の上に描きにくいので、2 通りの絵を使います。

- **3D の面**：山の形そのものを、斜めから見た絵
- **等高線**：同じ高さの点を結んだ線を、真上から見た絵。登山の地図と同じ。線が混んでいるところは急な坂

2 つの山がある地形を作って、両方の絵を描きます。

```python
def height(x, y):
    # 2 つの山がある地形の高さ [m]（x, y は m）
    return 100 * np.exp(-(x**2 + y**2) / 8) + 30 * np.exp(-((x - 4)**2 + (y + 2)**2) / 2)

xs = np.linspace(-6, 8, 200)
ys = np.linspace(-6, 6, 200)
X, Y = np.meshgrid(xs, ys)      # 格子の x と y の値を、2 次元の配列にしたもの
H = height(X, Y)

fig = plt.figure(figsize=(11, 4.5))

ax1 = fig.add_subplot(1, 2, 1, projection="3d")
ax1.plot_surface(X, Y, H, cmap="viridis", linewidth=0)
ax1.set_xlabel("x [m]")
ax1.set_ylabel("y [m]")
ax1.set_zlabel("高さ h [m]")

ax2 = fig.add_subplot(1, 2, 2)
cs = ax2.contour(X, Y, H, levels=np.arange(10, 101, 10))
ax2.clabel(cs, fmt="%d")
ax2.set_aspect("equal")
ax2.set_xlabel("x [m]")
ax2.set_ylabel("y [m]")
plt.show()
```

右の等高線では、原点を中心に、高さ約 $100\ \mathrm{m}$ の高い山の頂上を囲む輪があり、$x=4,\ y=-2$ のあたりに、頂上が約 $38\ \mathrm m$ の低い山があります。`np.meshgrid` は、$x$ の値の並びと $y$ の値の並びから、すべての $(x,y)$ の組を作る道具で、そうすると、関数に配列を丸ごと渡せます。

### やってみよう

- `height` の係数 $100$ や $30$ を変えて、等高線がどう変わるか見てみましょう
- `ax1.view_init(elev=60, azim=30)` を `ax1` を作った後に足して、見る角度を変えてみましょう

## 偏微分：ほかの変数を止めて、1 つだけ動かす

この山の、点 $(x,y)=(1,2)$ に立っているとします。東（$x$ が増える向き）に 1 m 進むと、高さはどれくらい変わるでしょうか。北（$y$ が増える向き）に進むと、どうでしょうか。向きによって、坂のきつさが違います。

そこで、**1 つの変数だけを動かし、ほかは止めて**、第3回「微分の復習：変わる速さを表す」と同じ微分をします。これを**偏微分**といいます。$y$ を止めて $x$ だけ動かしたときの、$x$ についての偏微分は

$$
\frac{\partial h}{\partial x}=\lim_{\Delta x\to0}\frac{h(x+\Delta x,\,y)-h(x,\,y)}{\Delta x}
$$

と書きます。$d$ の代わりに丸い $\partial$ を使うのは、「ほかの変数もあるが、止めている」という印です。$y$ についても同じで

$$
\frac{\partial h}{\partial y}=\lim_{\Delta y\to0}\frac{h(x,\,y+\Delta y)-h(x,\,y)}{\Delta y}
$$

です。単位は「高さ ÷ 距離」で、m/m（登る 1 m あたりの高さ）です。

手で偏微分するのは難しくありません。**ほかの変数を、ただの定数だと思って**、いつもの規則で微分するだけです。たとえば $f(x,y)=x^2y+3y$ なら

$$
\frac{\partial f}{\partial x}=2xy,\qquad \frac{\partial f}{\partial y}=x^2+3
$$

です（$\partial/\partial x$ のときは $y$ が定数なので $x^2y$ は $y$ 倍の $x^2$、$3y$ は $x$ を含まないので $0$）。

まず、数値で求めます。第3回「微分の復習：変わる速さを表す」の中心差分を、1 つの変数ずつに使います。

```python
x0, y0 = 1.0, 2.0
d = 1e-5     # 刻み。第3回の目安（中心差分で 1e-5 くらい）

dh_dx = (height(x0 + d, y0) - height(x0 - d, y0)) / (2 * d)    # y を止めて x だけ動かす
dh_dy = (height(x0, y0 + d) - height(x0, y0 - d)) / (2 * d)    # x を止めて y だけ動かす
print(f"h(1, 2) = {height(x0, y0):.2f} m")
print(f"∂h/∂x = {dh_dx:.3f}（東へ 1 m 進むと約 {dh_dx:.1f} m 変わる）")
print(f"∂h/∂y = {dh_dy:.3f}（北へ 1 m 進むと約 {dh_dy:.1f} m 変わる）")
```

どちらもマイナスなので、東へも北へも、下り坂です（頂上は原点で、$(1,2)$ から見て西南の方にあります）。北向きのほうが、ほぼ $2$ 倍急です。これを SymPy で、式のまま求めます。

```python
x, y = sp.symbols("x y", real=True)
h_expr = 100 * sp.exp(-(x**2 + y**2) / 8) + 30 * sp.exp(-((x - 4)**2 + (y + 2)**2) / 2)

hx = sp.diff(h_expr, x)       # x についての偏微分（y は定数あつかい）
hy = sp.diff(h_expr, y)
print("∂h/∂x =", hx)
print("∂h/∂y =", hy)
print("(1, 2) での値：", float(hx.subs({x: 1, y: 2})), float(hy.subs({x: 1, y: 2})))
```

`sp.diff(式, 変数)` に、どの変数で微分するかを渡すだけです。$1$ 変数のときと使い方は同じで、ほかの変数は自動的に定数として扱われます。値は、数値の結果と、小数点以下 3 桁まで同じです。

この様子を、等高線の上に重ねます。点 $(1,2)$ から、東西の向きに 1 本、南北の向きに 1 本、矢印を描きます（長さは坂のきつさに比例、向きは登る向き）。

```python
fig, ax = plt.subplots(figsize=(6, 5))
cs = ax.contour(X, Y, H, levels=np.arange(10, 101, 10))
ax.clabel(cs, fmt="%d")
ax.plot(x0, y0, "ro")
# 矢印：(∂h/∂x, 0) と (0, ∂h/∂y)。向きは登る向きなので、符号どおりに描く
scale = 0.1
ax.annotate("", xy=(x0 + scale * dh_dx, y0), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", color="red"))
ax.annotate("", xy=(x0, y0 + scale * dh_dy), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", color="blue"))
ax.set_aspect("equal")
ax.set_xlabel("x [m]")
ax.set_ylabel("y [m]")
plt.show()
```

赤が $\partial h/\partial x$、青が $\partial h/\partial y$ に比例する矢印で、どちらも「登る向きに、坂のきつさに比例して」描いています（偏微分がマイナスなので、西と南を向く）。

## 偏微分の、もう 1 つの例：理想気体

物理でよく出る例も見ましょう。物質量 $n=1\ \mathrm{mol}$ の理想気体で、$T=300\ \mathrm K$、$V=0.0246\ \mathrm{m^3}$（$24.6$ L。ほぼ 1 気圧、1 mol の気体の体積）のところです。

$$
p(V,T)=\frac{nRT}{V}
$$

を偏微分すると、$T$ だけ動かすときは $V$ が定数なので $p$ は $T$ の 1 次式、$V$ だけ動かすときは $T$ が定数なので $p$ は $1/V$ に比例します。

$$
\frac{\partial p}{\partial T}=\frac{nR}{V},\qquad
\frac{\partial p}{\partial V}=-\frac{nRT}{V^2}
$$

```python
R = constants.R         # 気体定数 [J/(mol K)]（scipy.constants の値）
n = 1.0                 # 物質量 [mol]
V0, T0 = 0.0246, 300.0  # 体積 [m^3]、温度 [K]

def pressure(V, T):
    return n * R * T / V

d_T = 1e-3    # 温度の刻み [K]
d_V = 1e-8    # 体積の刻み [m^3]
dp_dT = (pressure(V0, T0 + d_T) - pressure(V0, T0 - d_T)) / (2 * d_T)
dp_dV = (pressure(V0 + d_V, T0) - pressure(V0 - d_V, T0)) / (2 * d_V)

print(f"p = {pressure(V0, T0):.0f} Pa")
print(f"∂p/∂T の数値 = {dp_dT:.2f} Pa/K,  式 nR/V = {n * R / V0:.2f} Pa/K")
print(f"∂p/∂V の数値 = {dp_dV:.4g} Pa/m^3,  式 -nRT/V^2 = {-n * R * T0 / V0**2:.4g} Pa/m^3")
```

$p\approx1.01\times10^5\ \mathrm{Pa}$（1 気圧）です。$\partial p/\partial T=nR/V$ は約 $338\ \mathrm{Pa/K}$ で、体積を変えずに温度を $1\ \mathrm K$ 上げると、圧力が約 $338\ \mathrm{Pa}$（元の $0.33\ \%$）上がる、という意味です。$\partial p/\partial V$ は負で、温度を変えずに体積を増やすと、圧力が下がります。単位も確かめます。$\partial p/\partial T$ は $\mathrm{J/(mol\,K)\cdot mol\div m^3}=\mathrm{J/(K\,m^3)}=\mathrm{Pa/K}$（$\mathrm{J/m^3}=\mathrm{Pa}$）で、圧力 ÷ 温度の単位に合っています。

### やってみよう

- `T0` を $600\ \mathrm K$ に変えて、$\partial p/\partial T$ は変わるでしょうか（式 $nR/V$ に $T$ が入っていないことと、数値を照らしましょう）
- `d_V` を大きく（たとえば `d_V = 0.01`）すると、$\partial p/\partial V$ の数値が式の値から約 $20\ \%$ ずれることを確かめましょう。刻みが大きすぎると、第3回で見たとおり、誤差が増えます。一方、`d_T` は `100.0` にしても、$\partial p/\partial T$ はずれません。$p$ は $T$ の 1 次式（グラフが直線）なので、離れた 2 点で傾きを出しても同じだからです

## 2 階の偏微分と、順番を入れかえても同じ

偏微分の結果も、また $x$ と $y$ の関数です。もう一度偏微分できます。書き方は

$$
\frac{\partial^2 f}{\partial x^2},\qquad
\frac{\partial^2 f}{\partial y^2},\qquad
\frac{\partial^2 f}{\partial x\,\partial y}=\frac{\partial}{\partial x}\left(\frac{\partial f}{\partial y}\right)
$$

です。最後の、$x$ と $y$ の両方で微分するものを**混合偏微分**といいます。$\partial^2f/\partial x^2$ は、$x$ の向きに進んだときの、坂の曲がり方（第3回の「変化の変化」）です。

混合偏微分では、$x$ と $y$ のどちらを先に微分しても同じ答えになります。

$$
\frac{\partial^2 f}{\partial x\,\partial y}=\frac{\partial^2 f}{\partial y\,\partial x}
$$

これは、考えている点のまわりで $f$ の 2 階の偏微分がどれも連続な（なめらかにつながっている）関数なら、いつでも成り立ちます（シュワルツの定理）。証明はこの教材ではせず、結果だけ使います。2 階の偏微分が連続でない、特別な関数では、順番で答えが変わることもありますが、物理で出てくる関数は、ほとんどこの条件を満たします。先ほどの山の高さで確かめます。

```python
hxy = sp.diff(h_expr, x, y)      # x で微分してから y で微分（diff の後ろに、変数を順に並べる）
hyx = sp.diff(h_expr, y, x)      # y で微分してから x で微分
at = {x: 1, y: 2}
print("∂²h/∂y∂x =", float(hxy.subs(at)), "  ∂²h/∂x∂y =", float(hyx.subs(at)))
print("2 つの式の差を整理すると：", sp.simplify(hxy - hyx))
```

2 つは完全に同じ式で、差は $0$ です。理想気体でも、$\partial^2p/\partial T\partial V=-nR/V^2$ が、どちらの順でも出てきます。熱力学で出てくるマクスウェルの関係式は、内部エネルギーなどの、状態で決まる量にこの性質を使って導きます（教材5「熱力学」）。

## 全微分：2 つの変数が同時に変わったとき

$x$ が $dx$、$y$ が $dy$ だけ同時に小さく変わると、$z=f(x,y)$ はどれだけ変わるでしょうか。第6回「近くを直線や放物線で近づける（テイラー展開）」で、1 変数のときは、1 次の近似 $f(x+dx)\approx f(x)+f'(x)\,dx$ でした。2 変数でも同じで、変わる量を、$x$ の動きによる分と $y$ の動きによる分の、足し算で近似できます。

$$
dz\approx\frac{\partial z}{\partial x}\,dx+\frac{\partial z}{\partial y}\,dy
$$

これを**全微分**といいます。「$x$ を $dx$ だけ動かしたときの変化（坂の傾き × 動いた量）」と「$y$ を $dy$ だけ動かしたときの変化」を、足したものです。$dx$、$dy$ が小さいときの近似で、2 変数のテイラー展開の 1 次までの項にあたります（近似の誤差は $dx^2$、$dx\,dy$、$dy^2$ くらいの大きさ、つまり変化について 2 次の小ささです。2 変数のテイラー展開の式は、この教材では書かず、考え方だけ使います）。

理想気体で、温度が $300\ \mathrm K$ から $302\ \mathrm K$ に上がり、同時に体積が $0.0246\ \mathrm{m^3}$ から $0.0241\ \mathrm{m^3}$ に縮んだときの圧力の変化を、全微分と、本当の差とで比べます。

```python
dT_small, dV_small = 2.0, -0.0005    # 温度の変化 [K]、体積の変化 [m^3]

dp_total = dp_dT * dT_small + dp_dV * dV_small                      # 全微分（近似）
dp_true = pressure(V0 + dV_small, T0 + dT_small) - pressure(V0, T0)  # 本当の差

print(f"温度の寄与   ∂p/∂T·dT = {dp_dT * dT_small:7.1f} Pa")
print(f"体積の寄与   ∂p/∂V·dV = {dp_dV * dV_small:7.1f} Pa")
print(f"全微分で見積もった変化 = {dp_total:7.1f} Pa")
print(f"本当の変化             = {dp_true:7.1f} Pa")
print(f"差（近似の誤差）       = {dp_true - dp_total:7.1f} Pa")
```

温度の寄与（約 $676\ \mathrm{Pa}$）と体積の寄与（約 $2061\ \mathrm{Pa}$）を足した全微分は約 $2737\ \mathrm{Pa}$ で、本当の変化 $2794\ \mathrm{Pa}$ と、約 $2\ \%$ の違いで合っています。残った差は、変化について 2 次の小ささの部分（$dT^2$、$dT\,dV$、$dV^2$ くらいの大きさ）です。変化がもっと小さければ、もっとよく合います。

### やってみよう

- `dT_small` と `dV_small` を $10$ 分の 1 にして、差が何分の 1 になるか見ましょう。「誤差は変化の 2 乗くらい」なら、約 100 分の 1（約 $57\ \mathrm{Pa}$ から約 $0.6\ \mathrm{Pa}$）になるはずです

## 全微分で、誤差の伝わり方を見積もる

全微分は、**測った値の誤差が、計算した結果にどれだけ伝わるか**を見積もるのに、とても役に立ちます。

簡単な例は、長方形の面積 $S=ab$ です。縦横を測ると $a=10.0\ \mathrm{cm}$、$b=5.0\ \mathrm{cm}$ で、どちらも $0.1\ \mathrm{cm}$ の誤差があるとします。$\partial S/\partial a=b$、$\partial S/\partial b=a$ なので

$$
dS\approx b\,da+a\,db
$$

です。

```python
a, b = 10.0, 5.0      # 縦、横 [cm]
da = db = 0.1         # それぞれの誤差 [cm]
S = a * b
dS = b * da + a * db                         # 全微分
dS_true = (a + da) * (b + db) - a * b        # 両方 0.1 cm 長かったときの本当の差
print(f"S = {S:.1f} cm^2")
print(f"全微分：dS = {dS:.2f} cm^2,  本当の差 = {dS_true:.3f} cm^2,  差 = {dS_true - dS:.3f}（= da·db）")
print(f"相対誤差：dS/S = {dS / S:.3f},  da/a + db/b = {da / a + db / b:.3f}")
```

全微分は $1.50\ \mathrm{cm^2}$、本当の差は $1.51\ \mathrm{cm^2}$ です。ずれは、角の小さな長方形 $da\cdot db=0.01\ \mathrm{cm^2}$ で、全微分が無視した、2 次の小ささの部分です。

最後の行が大事です。両辺を $S=ab$ で割ると

$$
\frac{dS}{S}\approx\frac{da}{a}+\frac{db}{b}
$$

となり、**かけ算の結果の相対誤差は、もとの量の相対誤差の足し算**になります（誤差が、いちばん悪い向きにそろったとして、の見積もり）。$a$ の相対誤差は $1\ \%$、$b$ は $2\ \%$ で、$S$ は $3\ \%$ です。

### 実例：振り子で重力加速度 g を測る

長さ $L$ の振り子の、小さい振れの周期は $T=2\pi\sqrt{L/g}$ です（第6回「近くを直線や放物線で近づける（テイラー展開）」で出てきた、$\sin\theta\approx\theta$ の近似を使った結果。振れが小さいときだけ成り立つ）。これを逆に使うと、$L$ と $T$ を測って、重力加速度 $g$ が求まります。

$$
g=\frac{4\pi^2L}{T^2}
$$

たとえば $L=1.000\pm0.002\ \mathrm m$、$T=2.007\pm0.005\ \mathrm s$ と測ったとします。全微分で、$g$ の誤差を求めます。SymPy で偏微分します。

```python
L_s, T_s = sp.symbols("L T", positive=True)
g_expr = 4 * sp.pi**2 * L_s / T_s**2

dg_dL = sp.diff(g_expr, L_s)
dg_dT = sp.diff(g_expr, T_s)
print("∂g/∂L =", dg_dL)
print("∂g/∂T =", dg_dT)

L_val, dL = 1.000, 0.002      # 長さ [m] と誤差 [m]
T_val, dT = 2.007, 0.005      # 周期 [s] と誤差 [s]
at = {L_s: L_val, T_s: T_val}

g_val = float(g_expr.subs(at))
part_L = float(dg_dL.subs(at)) * dL          # 長さの誤差による寄与 [m/s^2]
part_T = float(dg_dT.subs(at)) * dT          # 周期の誤差による寄与 [m/s^2]
print(f"g = {g_val:.4f} m/s^2")
print(f"長さの誤差による寄与   {part_L:+.4f} m/s^2（相対 {part_L / g_val:+.2%}）")
print(f"周期の誤差による寄与   {part_T:+.4f} m/s^2（相対 {part_T / g_val:+.2%}）")
print(f"最悪の場合の誤差（足し合わせ） = {abs(part_L) + abs(part_T):.4f} m/s^2")
print(f"標準の値 {constants.g:.5f} m/s^2 との差 = {g_val - constants.g:+.4f} m/s^2")
```

$g=4\pi^2L/T^2$ は $L$ の 1 乗、$T$ の $-2$ 乗なので、相対誤差は $\dfrac{dg}{g}\approx\dfrac{dL}{L}+2\dfrac{dT}{T}$ です（周期の相対誤差は 2 倍で効く）。数値は、長さの寄与が相対 $0.2\ \%$、周期の寄与が相対 $0.5\ \%$（周期の相対誤差は $0.005/2.007\approx0.25\ \%$ で、2 倍で効く）です。$g$ の値は $9.80\ \mathrm{m/s^2}$ で、足し合わせた誤差の上限は約 $0.07\ \mathrm{m/s^2}$ です。

標準の値 $9.80665\ \mathrm{m/s^2}$（`scipy.constants` の値。国際的に決めた「標準重力加速度」で、実際の $g$ は場所によって $9.78$〜$9.83\ \mathrm{m/s^2}$ くらい違います）との差は約 $0.006\ \mathrm{m/s^2}$ で、誤差よりずっと小さいので、この測定は標準の値と食い違っていない、と言えます。

長さより周期の誤差のほうが、約 $2.5$ 倍効いています。だから、周期は 1 回でなく何十回分かをまとめて測って精度を上げます（周期の誤差の多くが、ストップウォッチを押すときのずれなら、20 回分をまとめて測ると、1 回あたりの誤差は約 20 分の 1 になります）。

ここの「足し合わせ」は、2 つの誤差が、最悪の向きにそろったときの上限です。確実に超えない幅を言いたいときや、2 つの誤差が同じ原因でそろって出るかもしれないときに使います。一方、長さと周期の誤差のように、別々の原因で、互いに関係なく（独立に）ばらつく誤差なら、2 つが同時に最悪の向きにそろうことはまれなので、それぞれの寄与を**二乗して足して平方根をとる**ほうが、ふつうの見積もりになります。ここでは $\sqrt{0.0196^2+0.0488^2}\approx0.053\ \mathrm{m/s^2}$ です（理由は、第2部 第27回「確率と分布（平均とばらつき）」の話。ここでは結果だけ使います）。

## 坂のいちばん急な向きと、極大・極小

ここまで、東向きと北向きの 2 つの偏微分を求めました。では、**ほかの向き**（北東など）の坂は、どうなるでしょうか。実は、2 つの偏微分を並べたもの $\left(\dfrac{\partial h}{\partial x},\dfrac{\partial h}{\partial y}\right)$ が、いちばん急な登り坂の向きを教えてくれます。これを**勾配**といいます。数値で、まず確かめます。点 $(1,2)$ から、いろいろな向きに少し進んで、坂のきつさを、全部の向きで調べます。

```python
eps = 1e-6
angles = np.deg2rad(np.arange(0, 360, 1.0))                 # 進む向き [rad]。0 が東、90° が北
slopes = (height(x0 + eps * np.cos(angles), y0 + eps * np.sin(angles)) - height(x0, y0)) / eps
best = np.rad2deg(angles[np.argmax(slopes)])
print(f"いちばん登りがきつい向き：{best:.0f}°（東から反時計まわり）、坂のきつさ {slopes.max():.2f}")

grad_angle = np.rad2deg(np.arctan2(dh_dy, dh_dx)) % 360
grad_size = np.hypot(dh_dx, dh_dy)
print(f"(∂h/∂x, ∂h/∂y) の向き：{grad_angle:.0f}°、大きさ {grad_size:.2f}")
```

しらみつぶしに探したいちばん急な向きと、2 つの偏微分を並べた矢印の向きと大きさが、合っています（約 $243^\circ$。$(1,2)$ から原点の頂上へ向かう向きとほぼ同じ）。理由と使い方は、第2部 第19回「坂の向き（勾配）と、線に沿って足す（線積分）」で詳しくやります。ここでは、「2 つの偏微分を並べると、いちばん急な向きが分かる」と覚えておきます。

もう 1 つ。山の頂上や谷の底では、どの向きにも坂が無いので、$\dfrac{\partial f}{\partial x}=0$ と $\dfrac{\partial f}{\partial y}=0$ が**同時に**成り立ちます。逆に、この 2 つが $0$ になる点が、極大・極小の候補です。ただし、**峠**のような、$0$ になるのに極大でも極小でもない点もあります（ある向きには登り、別の向きには下る、馬の鞍のような所）。$f(x,y)=x^3-3x+y^2$ を例に、2 つの偏微分が $0$ になる点を探し、そのどれが谷底・山頂・峠かを、まわりの値を調べて見分けます。$x$ と $y$ の向きの 4 点だけでは足りないことがあるので（すぐ後で例を見ます）、点を中心に半径 $0.1$ の小さな円をかき、その上の $10^\circ$ ごとの 36 点で $f$ を計算して、中心の値と比べます。

```python
def compare_around(f_num, cx, cy, r=0.1):
    # 中心 (cx, cy) から半径 r の円の上の 36 点で、f の値と中心の値の差を返す
    angles = np.deg2rad(np.arange(0, 360, 10))
    return f_num(cx + r * np.cos(angles), cy + r * np.sin(angles)) - f_num(cx, cy)

f_expr = x**3 - 3 * x + y**2
candidates = sp.solve([sp.diff(f_expr, x), sp.diff(f_expr, y)], [x, y], dict=True)
print("∂f/∂x = ∂f/∂y = 0 になる点：", candidates)

f_num = sp.lambdify((x, y), f_expr)
for c in candidates:
    cx, cy = float(c[x]), float(c[y])
    diff = compare_around(f_num, cx, cy)
    print(f"({cx:.0f}, {cy:.0f})：f = {f_num(cx, cy):.3f}，まわりとの差の最小 {diff.min():+.4f}，最大 {diff.max():+.4f}")
```

点 $(1,0)$ は、まわりとの差がすべてプラス（まわりがすべて高い）なので、谷底（極小）です。点 $(-1,0)$ は、差にプラスもマイナスもあり（$x$ の向きには低く、$y$ の向きには高い）、峠で、極大でも極小でもありません。まわりがすべて低ければ山頂（極大）です。

なぜ 4 点では足りないのでしょうか。$g(x,y)=x^2+y^2-3xy$ の点 $(0,0)$ で見ます。ここでも 2 つの偏微分は $0$ です。

```python
g_num = lambda x, y: x**2 + y**2 - 3 * x * y
four = [g_num(0.1, 0), g_num(-0.1, 0), g_num(0, 0.1), g_num(0, -0.1)]
print("x, y の向きの 4 点との差：", np.round(np.array(four) - g_num(0, 0), 4))
diff_g = compare_around(g_num, 0.0, 0.0)
print(f"円の上の 36 点との差：最小 {diff_g.min():+.4f}，最大 {diff_g.max():+.4f}")
```

$x$ と $y$ の向きの 4 点はどれも高いので、4 点だけ見ると谷底に見えます。ところが、斜めの向き（$x=y$ の向き）では $g=2x^2-3x^2=-x^2$ で下がるので、本当は峠です。斜めの向きにだけ下る峠もあるので、いろいろな向きで調べます。

この方法は、小さな円の上の点を調べる、数値での見当です。円の点と点の間の、ごく狭い向きにだけ下がる場合や、円を大きくしすぎて別の山や谷まで入った場合には、間違えることもあります。2 階の偏微分を使って確実に見分ける方法もありますが、この教材では扱いません。

## 熱力学では、何を止めるかを書く

最後に、物理の大事な注意です。偏微分は「ほかの変数を止める」ので、**何を止めているか**で、答えが変わります。熱力学では、変数が $p$、$V$、$T$ など多く、どれを止めるかをはっきりさせるために、偏微分に添え字を付けます。

$$
\left(\frac{\partial p}{\partial T}\right)_V
$$

は、「$V$ を止めて、$T$ で $p$ を微分する」と読みます。理想気体なら $nR/V$ で、さきほど求めた値です。同じ「$T$ で微分」でも、止めるものが違えば別の量になります。

- $\left(\dfrac{\partial p}{\partial T}\right)_V$：体積を変えない容器の中で、温度を $1\ \mathrm K$ 上げたときの、圧力の増え方
- $\left(\dfrac{\partial V}{\partial T}\right)_p$：圧力を変えないで（ピストンが自由に動いて）、温度を $1\ \mathrm K$ 上げたときの、体積の増え方

理想気体では、$V=nRT/p$ なので、後者は $nR/p$ です。数値は

```python
p0 = pressure(V0, T0)
print(f"(∂p/∂T)_V = nR/V = {n * R / V0:.1f} Pa/K")
print(f"(∂V/∂T)_p = nR/p = {n * R / p0:.3e} m^3/K（元の体積の {n * R / p0 / V0:.3%}）")
```

で、単位も、値の意味も違います。数学の例でも見ておきましょう。$z=x^2+y^2$ を、$y$ を止めて $x$ で微分すると $2x$ です。同じ $z$ を、別の変数 $u=x+y$ を止めて $x$ で微分します。$y=u-x$ なので、$z=x^2+(u-x)^2$ を $x$ で微分します。

```python
u = sp.symbols("u", real=True)
z_xy = x**2 + y**2
z_xu = x**2 + (u - x)**2                    # y を u - x に置きかえた形
print("(∂z/∂x)_y =", sp.diff(z_xy, x))
print("(∂z/∂x)_u =", sp.simplify(sp.diff(z_xu, x)), "  ← u = x + y を戻すと", sp.simplify(sp.diff(z_xu, x).subs(u, x + y)))
```

止めるものが $y$ なら $2x$、$x+y$ なら $2x-2y$ で、別の値です。どの変数を止めているかが分からないと、偏微分の値は決まりません。熱力学では、これを添え字で書きます。教材5「熱力学」で、たくさん出てきます。

## 実例：ストーブの近くの気温

ここまでの道具で、1 つの問いに答えてみましょう。部屋の、ストーブの近くの気温が、位置 $(x,y)$ [m] で

$$
T(x,y)=15+10\,e^{-(x^2+y^2)/2}\quad[^\circ\mathrm{C}]
$$

のように分布しているとします（$(0,0)$ がストーブ）。$(1,1)$ の位置にいる人が、$x$ の向きに $0.1\ \mathrm m$、$y$ の向きに $-0.05\ \mathrm m$ だけ動くと、気温はどれくらい変わるでしょうか。全微分で見積もり、本当の差と比べます。

```python
def temperature(x, y):
    return 15 + 10 * np.exp(-(x**2 + y**2) / 2)

xp, yp = 1.0, 1.0
dx_move, dy_move = 0.1, -0.05
d = 1e-5
dT_dx = (temperature(xp + d, yp) - temperature(xp - d, yp)) / (2 * d)
dT_dy = (temperature(xp, yp + d) - temperature(xp, yp - d)) / (2 * d)

dT_total = dT_dx * dx_move + dT_dy * dy_move
dT_true = temperature(xp + dx_move, yp + dy_move) - temperature(xp, yp)
print(f"T(1, 1) = {temperature(xp, yp):.3f} ℃")
print(f"∂T/∂x = {dT_dx:.3f} ℃/m,  ∂T/∂y = {dT_dy:.3f} ℃/m")
print(f"全微分での変化 = {dT_total:+.4f} ℃,  本当の変化 = {dT_true:+.4f} ℃")
```

$x$ の向きに $0.1\ \mathrm m$ 動くとストーブから離れて約 $-0.37\ ^\circ\mathrm C$、$y$ の向きに $-0.05\ \mathrm m$ 動くと近づいて約 $+0.18\ ^\circ\mathrm C$ で、足して約 $-0.18\ ^\circ\mathrm C$ です。本当の変化 $-0.20\ ^\circ\mathrm C$ とは約 $10\ \%$ ずれます。気温が変わる長さ（約 $1\ \mathrm m$）に比べて、動いた距離 $0.1\ \mathrm m$ がまだ小さくないためで、もっと小さく動けば、もっとよく合います。

## 例題

### 問1：理想気体の偏微分（値を変えるだけ）

物質量 $n=2.0\ \mathrm{mol}$ の理想気体が、$V=0.050\ \mathrm{m^3}$、$T=350\ \mathrm K$ にあります。(1) 圧力 $p$ を求めましょう。(2) $\partial p/\partial T$ と $\partial p/\partial V$ を、数値（中心差分）と SymPy の両方で求め、合うことを確かめましょう。(3) 体積を変えずに温度を $1\ \mathrm K$ 上げたとき、圧力は何 Pa、何 % 増えるでしょうか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。2 変数の関数 p(V, T) の T だけ動かす中心差分を、Python の関数でどう書けばよいですか」

### 問2：混合偏微分と山の傾き（コードを少し変える）

$f(x,y)=\sin x\cdot\cos(2y)$ について、(1) $\partial f/\partial x$、$\partial f/\partial y$ を SymPy で求めましょう。(2) 混合偏微分 $\partial^2f/\partial x\partial y$ と $\partial^2f/\partial y\partial x$ が同じになることを確かめましょう。(3) 点 $(x,y)=(0.5,\,0.3)$ での $\partial f/\partial x$ を、中心差分（刻み $10^{-5}$）で求め、(1) の式の値と比べましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。SymPy の diff で、x で微分してから y で微分するには、引数をどう並べればよいですか」

### 問3：円柱の体積の誤差（自分で考える）

円柱の体積 $V=\pi r^2h$ を、半径 $r=2.00\pm0.02\ \mathrm{cm}$、高さ $h=10.0\pm0.1\ \mathrm{cm}$ の測定から求めます。(1) 全微分で、$V$ の誤差（足し合わせた上限）を求めましょう。(2) 半径の誤差の寄与と、高さの誤差の寄与は、どちらが大きいでしょうか。相対誤差 $dV/V\approx2\,dr/r+dh/h$ と合うかも確かめましょう。(3) もっと精度をよくしたいとき、どちらを測り直すのが効果的でしょうか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。V = π r² h を r と h で偏微分したものを、SymPy で求めて数を代入するにはどう書けばよいですか」

### 問4：谷底と峠を探す（自分で考える）

$f(x,y)=x^2+xy+y^2-3x$ について、$\partial f/\partial x=0$ かつ $\partial f/\partial y=0$ になる点を、SymPy の `solve` で求めましょう。その点の値と、まわりの半径 $0.1$ の円の上の 36 点（$10^\circ$ ごと）での $f$ の値を比べて、谷底（極小）・山頂（極大）・峠のどれかを判断しましょう（本文の `compare_around` が使えます）。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。2 つの式を連立して解く SymPy の solve は、変数を何と何で、どう渡せばよいですか」

## この回のポイント

- 2 変数の関数は、3D の面と等高線で絵にできる。偏微分 $\partial f/\partial x$ は、ほかの変数を止めて（定数あつかいで）$x$ だけ動かしたときの変わる速さで、数値は中心差分、式は SymPy の `diff` で出る。なめらかな関数なら、2 階の混合偏微分は、微分の順番によらない
- 全微分 $dz\approx\dfrac{\partial z}{\partial x}dx+\dfrac{\partial z}{\partial y}dy$ は、小さな変化の近似で、測定の誤差の伝わり方の見積もりに使える。かけ算の結果の相対誤差は、相対誤差の足し算（べきがあれば、そのべき倍）
- 極大・極小では $\partial f/\partial x=\partial f/\partial y=0$（ただし峠もある）。いちばん急な坂の向きは勾配（第2部 第19回）。熱力学では、何を止めるかで偏微分が変わるので、$\left(\partial p/\partial T\right)_V$ のように添え字で書く（教材5）

## 解答

### 問1の解答

```python
n1, V1, T1 = 2.0, 0.050, 350.0

def p1(V, T):
    return n1 * R * T / V

print(f"(1) p = {p1(V1, T1):.4g} Pa")

hT, hV = 1e-3, 1e-8
num_dT = (p1(V1, T1 + hT) - p1(V1, T1 - hT)) / (2 * hT)
num_dV = (p1(V1 + hV, T1) - p1(V1 - hV, T1)) / (2 * hV)

V_s, T_s2 = sp.symbols("V T", positive=True)
p_expr = n1 * R * T_s2 / V_s
sym_dT = float(sp.diff(p_expr, T_s2).subs({V_s: V1, T_s2: T1}))
sym_dV = float(sp.diff(p_expr, V_s).subs({V_s: V1, T_s2: T1}))
print(f"(2) ∂p/∂T：数値 {num_dT:.4f}，SymPy {sym_dT:.4f} Pa/K")
print(f"    ∂p/∂V：数値 {num_dV:.5g}，SymPy {sym_dV:.5g} Pa/m^3")
print(f"(3) 1 K 上げたときの増え方 = {sym_dT:.2f} Pa（{sym_dT / p1(V1, T1):.3%}）")
```

(1) $p=nRT/V$ に入れて、$p\approx1.16\times10^5\ \mathrm{Pa}$（約 $1.15$ 気圧）です。(2) $\partial p/\partial T=nR/V\approx333\ \mathrm{Pa/K}$、$\partial p/\partial V=-nRT/V^2\approx-2.33\times10^6\ \mathrm{Pa/m^3}$ で、数値と SymPy は合います。(3) 体積を止めて $1\ \mathrm K$ 上げると、約 $333\ \mathrm{Pa}$、$0.29\ \%$ 増えます。これは $1/T=1/350$ とも合います（$p\propto T$ だから）。

### 問2の解答

```python
f2 = sp.sin(x) * sp.cos(2 * y)
fx2 = sp.diff(f2, x)
fy2 = sp.diff(f2, y)
print("(1) ∂f/∂x =", fx2, ",  ∂f/∂y =", fy2)

print("(2) 差：", sp.simplify(sp.diff(f2, x, y) - sp.diff(f2, y, x)), "  ∂²f/∂x∂y =", sp.diff(f2, y, x))

f2_num = sp.lambdify((x, y), f2)
h2 = 1e-5
num = (f2_num(0.5 + h2, 0.3) - f2_num(0.5 - h2, 0.3)) / (2 * h2)
print(f"(3) 中心差分 {num:.6f},  式 {float(fx2.subs({x: 0.5, y: 0.3})):.6f}")
```

(1) $\partial f/\partial x=\cos x\cos 2y$、$\partial f/\partial y=-2\sin x\sin 2y$ です（$\cos 2y$ を $y$ で微分すると $-2\sin2y$。第5回「三角関数・指数関数・対数関数の微分と積分」の合成関数の微分）。(2) 混合偏微分は、どちらの順でも $-2\cos x\sin 2y$ で、差は $0$ です。(3) 数値と式の値は、小数点以下 6 桁まで合います。

### 問3の解答

```python
r_s, h_s = sp.symbols("r h", positive=True)
V_cyl = sp.pi * r_s**2 * h_s
at3 = {r_s: 2.00, h_s: 10.0}
dr3, dh3 = 0.02, 0.1

V_val = float(V_cyl.subs(at3))
part_r = float(sp.diff(V_cyl, r_s).subs(at3)) * dr3
part_h = float(sp.diff(V_cyl, h_s).subs(at3)) * dh3
print(f"V = {V_val:.2f} cm^3")
print(f"半径の寄与 = {part_r:.3f} cm^3（相対 {part_r / V_val:.1%}），高さの寄与 = {part_h:.3f} cm^3（相対 {part_h / V_val:.1%}）")
print(f"誤差（足し合わせ）= {part_r + part_h:.3f} cm^3（相対 {(part_r + part_h) / V_val:.1%}），2dr/r + dh/h = {2 * dr3 / 2.00 + dh3 / 10.0:.1%}")
```

(1) $V\approx125.7\ \mathrm{cm^3}$、誤差の上限は約 $3.8\ \mathrm{cm^3}$（約 $3\ \%$）です。(2) 半径は相対誤差が $1\ \%$ でも、$r$ は 2 乗で効くので $2\ \%$、高さは $1\ \%$ で、半径の寄与のほうが 2 倍大きいです。相対誤差 $2\times1\ \%+1\ \%=3\ \%$ とも合います。(3) 半径を測り直すほうが、効果的です。

### 問4の解答

```python
f4 = x**2 + x * y + y**2 - 3 * x
sol4 = sp.solve([sp.diff(f4, x), sp.diff(f4, y)], [x, y], dict=True)
print("∂f/∂x = ∂f/∂y = 0 の点：", sol4)

f4_num = sp.lambdify((x, y), f4)
for c in sol4:
    cx, cy = float(c[x]), float(c[y])
    diff4 = compare_around(f4_num, cx, cy)
    print(f"({cx:.1f}, {cy:.1f})：f = {f4_num(cx, cy):.3f}，まわりとの差の最小 {diff4.min():+.4f}，最大 {diff4.max():+.4f}")
```

$\partial f/\partial x=2x+y-3=0$、$\partial f/\partial y=x+2y=0$ を解くと、$(x,y)=(2,-1)$ の 1 点だけです。$f(2,-1)=-3$ で、まわりの円の上の 36 点との差はどれもプラス（まわりはどれも $-3$ より大きい）なので、谷底（極小）です。

次の回：第15回「通してやってみる」
