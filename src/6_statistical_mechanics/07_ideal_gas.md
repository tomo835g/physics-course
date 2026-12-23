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

# 教材6「統計力学」第7回　理想気体を統計力学で出し直す（数学：ガウス積分）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/6_statistical_mechanics/07_ideal_gas.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

**この回でできるようになること**

- ガウス積分 $\int_{-\infty}^{\infty}e^{-ax^2}dx = \sqrt{\pi/a}$ と、$x^2$ をかけた積分 $\int_{-\infty}^{\infty}x^2e^{-ax^2}dx = \frac{1}{2a}\sqrt{\pi/a}$ を、筋道を追って出し、SymPy と数値積分で確かめられる
- 箱の中の粒子1つの分配関数 $z = V/\lambda^3$（$\lambda$ は熱的ド・ブロイ波長）を出し、区別できない $N$ 個の $Z_N = z^N/N!$ から、$pV = Nk_BT$、$U = \tfrac32Nk_BT$、$C_V = \tfrac32Nk_B$ を導ける
- エントロピーの式（サッカー・テトロードの式）で、アルゴンやヘリウムの 1 mol のエントロピーを計算して表の値と比べ、$N!$ が要る理由（ギブズのパラドックス）と、この扱いが使える条件 $V/N \gg \lambda^3$ を説明できる

**先に済ませておく回**：第6回「すべてを1つにまとめる量（分配関数、数学：偏微分を急ぎ足で）」（第2回「熱力学の要点を急ぎ足で（温度・エントロピー・自由エネルギー）」、第3回「数学：場合の数と確率、大きな数の近似（スターリングの公式）」、第4回「粒子の並べ方を数える：エントロピーの正体」も）

```python
# 先頭のセル：グラフで日本語を使うための準備
!pip install -q matplotlib-fontja
```

```python
import math
import numpy as np
import matplotlib.pyplot as plt
import matplotlib_fontja  # 日本語をグラフに出すため
from scipy import constants               # 物理定数（CODATA の値）
from scipy.integrate import quad          # 数値積分
import sympy as sp

k_B = constants.k      # ボルツマン定数 [J/K]
h = constants.h        # プランク定数 [J·s]
R = constants.R        # 気体定数 [J/(mol·K)]
N_A = constants.N_A    # アボガドロ定数 [1/mol]
u = constants.atomic_mass   # 原子質量単位 1 u [kg]
print(f"k_B = {k_B:.6e} J/K、h = {h:.6e} J·s、1 u = {u:.6e} kg")
```

## この回の役目

第2回「熱力学の要点を急ぎ足で（温度・エントロピー・自由エネルギー）」では、理想気体の状態方程式 $pV = Nk_BT$ と、単原子分子の気体の $U = \tfrac32Nk_BT$ を、実験から分かった関係として使いました。この回では、これらを **分子1つ1つの運動から、分配関数を使って計算で出し直します**。

道具は第6回「すべてを1つにまとめる量（分配関数、数学：偏微分を急ぎ足で）」の $F = -k_BT\ln Z$ と偏微分です。気体の分子の運動エネルギー $p^2/2m$（$p$ は運動量）は、とびとびの準位ではなく、ほぼ連続な値をとるので、分配関数の和は積分になります。その積分が **ガウス積分** です。

| この回で見ること | つながる回 |
|---|---|
| ガウス積分 | 第3回の山の形（ガウス分布）。第8回「気体の分子の速さの分布」、第9回「エネルギーの等分配と比熱」でも使う |
| 粒子1つの分配関数 $z = V/\lambda^3$ | 第6回の $z$。$h^3$ の由来は教材7 第6回「箱に閉じこめた粒子」 |
| 区別できない粒子の $N!$ | 第4回の実例（混ざるときのエントロピー）と、第6回の予告 |
| $pV = Nk_BT$、$U = \tfrac32Nk_BT$ | 第2回で使った式 |
| エントロピーの式 | 第4回のアルゴンの 154.8 J/K、第6回の例題2の $S(U, V)$ |

## 数学：ガウス積分

### 釣り鐘の形の関数

$a > 0$ として、関数

$$
f(x) = e^{-ax^2}
$$

を考えます。$x = 0$ で 1、$x$ が 0 から離れると、左右対称にすばやく 0 に近づく、釣り鐘の形の関数です。第3回「数学：場合の数と確率、大きな数の近似（スターリングの公式）」で、コインを何回も投げたときの山の形として出てきた **ガウス分布** と同じ形です。$a$ が大きいほど、細い山になります。

この回で使うのは、この関数の下の面積

$$
I(a) = \int_{-\infty}^{\infty}e^{-ax^2}\,dx
$$

です。積分の範囲が $-\infty$ から $\infty$ までですが、$|x|$ が大きいところでは $e^{-ax^2}$ がほとんど 0 なので、面積は有限の値になります。

困ったことに、$e^{-ax^2}$ の不定積分（微分すると $e^{-ax^2}$ になる関数）は、高校で習う関数（多項式、指数関数、対数関数、三角関数など）の組み合わせでは書けないことが知られています。それでも、$-\infty$ から $\infty$ までの面積だけは、うまい工夫で求められます。先に、グラフと数値積分で面積の値を見ておきます。

`quad(関数, 下の端, 上の端)` は SciPy の数値積分の関数で、`(積分の値, 誤差の目安)` の組を返します。端に `-np.inf`、`np.inf`（マイナス無限大、無限大）も指定できます。コードの中の `lambda x: 式` は、`x` を受け取って `式` の値を返す関数を、名前を付けずにその場で作る書き方です。

```python
x_axis = np.linspace(-3, 3, 400)
fig, ax = plt.subplots(figsize=(7, 4))
for a in [0.5, 1.0, 4.0]:
    area, err = quad(lambda x: np.exp(-a * x**2), -np.inf, np.inf)
    ax.plot(x_axis, np.exp(-a * x_axis**2), label=f"a = {a}：面積 {area:.4f}")
    print(f"a = {a}: 数値積分の面積 = {area:.10f}、√(π/a) = {np.sqrt(np.pi / a):.10f}")
ax.set_xlabel("x（単位なし）")
ax.set_ylabel("e^(-a x²)（単位なし）")
ax.set_title("釣り鐘の形の関数と、その下の面積")
ax.legend()
plt.show()
```

面積は $\sqrt{\pi/a}$ とぴったり合っています。$a = 1$ なら $\sqrt\pi \approx 1.7725$ です。山の高さはどれも 1 で、幅が $1/\sqrt a$ に比例して変わるので、面積も $1/\sqrt a$ に比例します。この $\sqrt{\pi/a}$ を、次に筋道を追って出します。

### 2乗して、輪に分けて足す

工夫は、**同じ積分を2つ掛ける** ことです。2つ目の積分の変数を $y$ と書くと

$$
I^2 = \int_{-\infty}^{\infty}e^{-ax^2}dx\int_{-\infty}^{\infty}e^{-ay^2}dy = \iint e^{-a(x^2 + y^2)}\,dx\,dy
$$

です。右の形は、$xy$ 平面の上に、高さ $e^{-a(x^2 + y^2)}$ の「釣り鐘の形の山」を立てたときの、山の体積です。$x^2 + y^2 = r^2$ は原点からの距離 $r$ の2乗なので、山の高さ $e^{-ar^2}$ は **原点からの距離 $r$ だけで決まります**（原点のまわりにぐるっと対称な山です）。

そこで、この山を、原点を中心とする細い輪に切り分けて体積を足します。半径 $r$ から $r + dr$ の輪の面積は、円周 $2\pi r$ に幅 $dr$ を掛けた $2\pi r\,dr$ で、その上の高さは $e^{-ar^2}$ です。だから

$$
I^2 = \int_0^{\infty}e^{-ar^2}\,2\pi r\,dr
$$

です。こうすると、$r$ が掛かっているおかげで積分できます。$t = r^2$ と置換すると $dt = 2r\,dr$ なので

$$
I^2 = \pi\int_0^{\infty}e^{-at}\,dt = \pi\left[-\frac{e^{-at}}{a}\right]_0^{\infty} = \frac{\pi}{a}
$$

です（$t \to \infty$ で $e^{-at} \to 0$）。$I > 0$ なので

$$
\boxed{\int_{-\infty}^{\infty}e^{-ax^2}\,dx = \sqrt{\frac{\pi}{a}}}
$$

が出ました。置換積分までは高校の数学です。「升目（$dx\,dy$）に切って足した体積と、輪に切って足した体積が同じになる」ことを式できちんと言うには、大学の数学（重積分の変数の取り替え）が要るので、ここでは図のように納得して、結果を使います。

升目に切った和と、輪に切った和を、数で比べておきます。

```python
a = 1.0
# 升目に切って足す：幅 d の正方形の升目ごとに、高さ × 面積を足す
d = 0.01
grid = np.arange(-6, 6, d) + d / 2                    # 升目の中心の座標
X, Y = np.meshgrid(grid, grid)
vol_grid = np.sum(np.exp(-a * (X**2 + Y**2))) * d**2

# 輪に切って足す：幅 dr の輪ごとに、高さ × 輪の面積 2πr dr を足す
dr = 0.01
r = np.arange(0, 6, dr) + dr / 2                      # 輪の真ん中の半径
vol_ring = np.sum(np.exp(-a * r**2) * 2 * np.pi * r * dr)

print(f"升目で足した体積 = {vol_grid:.6f}")
print(f"輪で足した体積   = {vol_ring:.6f}")
print(f"π/a              = {np.pi / a:.6f}")
```

どちらも $\pi/a$ と小数第4位まで合っています（升目や輪の幅を小さくすると、もっと合います）。

### SymPy で確かめる

SymPy の `sp.integrate(式, (変数, 下の端, 上の端))` は、積分を式のまま計算します。`sp.oo` は無限大です。$a$ を正の数として作っておくのが大事です（正と決めないと、$a < 0$ の場合を気にして、答えが場合分けになります）。

```python
x_s = sp.symbols("x", real=True)
a_s = sp.symbols("a", positive=True)
I_sym = sp.integrate(sp.exp(-a_s * x_s**2), (x_s, -sp.oo, sp.oo))
print("∫ e^(-a x²) dx =", I_sym)
```

$\sqrt\pi/\sqrt a$ が出ました。

### $x^2$ をかけた積分

この回では、もう1つ

$$
I_2(a) = \int_{-\infty}^{\infty}x^2e^{-ax^2}\,dx
$$

が要ります。第6回で $Z$ を $\beta$ で微分して $E$ をかけた和を作ったのと同じ工夫が使えます。$e^{-ax^2}$ を $a$ で微分すると $-x^2e^{-ax^2}$ になるので、$I(a)$ を $a$ で微分すれば、$x^2$ をかけた積分が出ます（積分の中で微分してよいことは、ここでは認めて使います）。

$$
I_2(a) = -\frac{dI}{da} = -\frac{d}{da}\left(\sqrt\pi\,a^{-1/2}\right) = \frac{\sqrt\pi}{2}\,a^{-3/2}
\qquad\text{つまり}\qquad
\boxed{\int_{-\infty}^{\infty}x^2e^{-ax^2}\,dx = \frac{1}{2a}\sqrt{\frac{\pi}{a}}}
$$

です。2つの積分の比 $I_2/I = 1/(2a)$ は、「$e^{-ax^2}$ を確率の重みとみたときの $x^2$ の平均」です。この平均は、第9回「エネルギーの等分配と比熱」で、運動エネルギーの平均 $\tfrac12k_BT$ として出てきます。

```python
I2_sym = sp.integrate(x_s**2 * sp.exp(-a_s * x_s**2), (x_s, -sp.oo, sp.oo))
print("∫ x² e^(-a x²) dx      =", I2_sym)
print("-d/da (√(π/a))         =", sp.simplify(-sp.diff(I_sym, a_s)))
print("x² の平均（I₂ / I）     =", sp.simplify(I2_sym / I_sym))

for a in [0.5, 2.0]:
    num, err = quad(lambda x: x**2 * np.exp(-a * x**2), -np.inf, np.inf)
    print(f"a = {a}: 数値積分 = {num:.10f}、式 = {np.sqrt(np.pi / a) / (2 * a):.10f}")
```

3つの計算のしかた（SymPy の積分、$a$ での微分、数値積分）が合っています。

### やってみよう

- 片側だけの積分 $\int_0^{\infty}e^{-ax^2}dx$ は、山が左右対称なので $\frac12\sqrt{\pi/a}$ のはずです。`quad` の下の端を `0` にして、$a = 1$ で確かめましょう
- 中心をずらした $\int_{-\infty}^{\infty}e^{-a(x - 3)^2}dx$ は、山を横に動かしただけなので、面積は変わらないはずです。`quad` で確かめましょう

## 粒子1つの分配関数

### 位置と運動量で状態を決める

1辺 $L$ の立方体の箱（体積 $V = L^3$）に、質量 $m$ の原子が1つ入っているとします。原子どうしの力は無視し（理想気体）、箱の中では位置エネルギーは一定（0 とする）とします。ヘリウムやアルゴンのような単原子分子の気体を考えます（窒素のような分子の回転や振動は、第6回の実例のように、別の $z$ を掛ければ加えられます）。

古典力学（ニュートンの力学）では、原子の状態は **位置** $(x, y, z)$ と **運動量** $(p_x, p_y, p_z)$ の6つの数で決まります。エネルギーは運動エネルギーだけで

$$
E = \frac{p_x^2 + p_y^2 + p_z^2}{2m}
$$

です。位置も運動量も連続な値をとるので、第6回の「全部の状態の和」$\sum_s e^{-\beta E_s}$ は、位置と運動量についての積分になります。ただし、積分の値は「状態の数」ではなく、位置と運動量の空間（6次元）の「体積」です。体積を状態の数に直すには、**1つの状態が占める体積** で割る必要があります。その値が

$$
h^3 \qquad (h\ \text{はプランク定数、} h \approx 6.63\times10^{-34}\ \mathrm{J\cdot s})
$$

であることは、古典力学からは決まらず、**量子力学から来ます**。この回では結果だけ使い、次の小見出しで、量子力学の準位の和と比べて確かめます。こうして、粒子1つの分配関数を

$$
z = \frac{1}{h^3}\int_{\text{箱の中}}dx\,dy\,dz\int_{-\infty}^{\infty}\!\!\int_{-\infty}^{\infty}\!\!\int_{-\infty}^{\infty}dp_x\,dp_y\,dp_z\;e^{-\beta(p_x^2 + p_y^2 + p_z^2)/2m}
$$

と書きます。単位を確かめると、位置の積分は m³、運動量の積分は (kg·m/s)³ で、掛けると (kg·m²/s)³ = (J·s)³ です。$h^3$ で割ると単位が消え、$z$ は単位の無い数になります。（左辺の $z$ は分配関数、$dz$ の $z$ は位置の座標で、別のものです。どちらも慣習の記号なので、そのまま使います。）

第4回「粒子の並べ方を数える：エントロピーの正体」で、自由膨張を「箱を升目に分けて数える」ことで考え、「エントロピーそのものの値を出すには升目の大きさを決める必要があり、それには量子力学が要る」と断りました。$h^3$ がその升目の大きさです。

### 量子力学の準位の和と比べる

量子力学では、長さ $L$ の1次元の箱に閉じこめた粒子のエネルギーは、とびとびの値

$$
E_n = \frac{h^2n^2}{8mL^2}, \qquad n = 1, 2, 3, \ldots
$$

だけをとります（教材7 第6回「箱に閉じこめた粒子」で出す結果です。ここでは結果だけ使います）。この準位で和 $z_{1次元} = \sum_n e^{-\beta E_n}$ を計算し、古典の積分 $\frac1h\int_0^Ldx\int_{-\infty}^{\infty}dp\,e^{-\beta p^2/2m}$ と比べます。

古典の積分は、位置の積分が $L$、運動量の積分がガウス積分（$a = \beta/2m$）で $\sqrt{2\pi m/\beta} = \sqrt{2\pi mk_BT}$ なので

$$
z_{1次元}^{\text{古典}} = \frac{L\sqrt{2\pi mk_BT}}{h} = \frac{L}{\lambda}, \qquad \lambda = \frac{h}{\sqrt{2\pi mk_BT}}
$$

です。$\lambda$ は長さの単位を持つ量で、あとで意味を見ます。$\lambda$ の式を2乗すると $h^2/(mk_BT) = 2\pi\lambda^2$ なので、量子の準位の $\beta E_n = h^2n^2/(8mL^2k_BT)$ は $\pi\lambda^2n^2/(4L^2)$ と書けます。だから、和は $L/\lambda$ という1つの数だけで決まります。

```python
def z_box_1d(L_over_lam):
    """1次元の箱の量子の準位 E_n = h²n²/(8mL²) で、Σ e^{-βE_n} を計算する（L/λ で与える）"""
    n_max = int(10 * L_over_lam) + 10              # e^{-βE_n} が十分小さくなるまで足す
    n = np.arange(1, n_max + 1)
    return np.sum(np.exp(-np.pi * n**2 / (4 * L_over_lam**2)))   # βE_n = π λ² n² / (4 L²)

print(f"{'L/λ':>8} {'量子の準位の和':>14} {'古典の積分 L/λ':>14} {'比':>10}")
for r in [0.3, 1, 3, 10, 100, 1000, 10000]:
    zq = z_box_1d(r)
    print(f"{r:>8} {zq:>14.4f} {r:>14.4f} {zq / r:>10.5f}")
```

結果を読みましょう。

- $L \gg \lambda$ では、量子の準位の和と古典の積分 $L/\lambda$ の比は 1 に近づきます（差は約 $1/2$ で、$L/\lambda$ が大きいと無視できます）。$h$ で割るという決め方は、量子力学の準位を数えたものと合っています
- $L \lesssim \lambda$ では合いません。準位の間隔が $k_BT$ と比べて大きく、とびとびであることが効くからです

本物の気体では、$L$ は cm くらい、$\lambda$ は次に見るように $10^{-11}$ m くらいで、$L/\lambda \sim 10^9$ です。古典の積分で十分です。3次元の箱では、量子の準位も $x, y, z$ の3方向の和の掛け算になるので、$z = (L/\lambda)^3$ です（第6回の「独立な部分なら $Z$ は掛け算」と同じ形です）。

### 積分を計算する：$z = V/\lambda^3$

3次元の積分に戻ります。位置の積分は箱の体積 $V$ です。運動量の積分は、$e^{-\beta(p_x^2 + p_y^2 + p_z^2)/2m} = e^{-\beta p_x^2/2m}\,e^{-\beta p_y^2/2m}\,e^{-\beta p_z^2/2m}$ と3つの掛け算に分かれるので、ガウス積分の3乗です。

$$
z = \frac{V}{h^3}\left(\int_{-\infty}^{\infty}e^{-\beta p^2/2m}\,dp\right)^3 = \frac{V}{h^3}\left(2\pi mk_BT\right)^{3/2}
$$

$\lambda = h/\sqrt{2\pi mk_BT}$ を使うと

$$
\boxed{z = \frac{V}{\lambda^3}, \qquad \lambda = \frac{h}{\sqrt{2\pi mk_BT}}}
$$

です。$\lambda$ を **熱的ド・ブロイ波長** とよびます。量子力学では、運動量 $p$ の粒子は波長 $h/p$ の波の性質を持ちます（ド・ブロイ波長）。温度 $T$ の気体の原子の運動量の大きさは $\sqrt{mk_BT}$ くらいなので、$\lambda$ は「温度 $T$ の原子の、典型的なド・ブロイ波長」の目安です（$2\pi$ などの数の因子は、式がきれいになるように選んだもので、深い意味はありません）。

第6回で、$z$ は「熱で行ける状態の数」の目安だと見ました。$z = V/\lambda^3$ は、**箱を $\lambda^3$ の大きさの小部屋に分けたときの、小部屋の数** と読めます。SymPy で積分から確かめます。

```python
px, py, pz = sp.symbols("p_x p_y p_z", real=True)
m_s, kB_s, T_s, V_s, h_s = sp.symbols("m k_B T V h", positive=True)
boltz = sp.exp(-(px**2 + py**2 + pz**2) / (2 * m_s * kB_s * T_s))
p_integral = sp.integrate(boltz, (px, -sp.oo, sp.oo), (py, -sp.oo, sp.oo), (pz, -sp.oo, sp.oo))
z_sym = V_s * p_integral / h_s**3
lam_sym = h_s / sp.sqrt(2 * sp.pi * m_s * kB_s * T_s)
print("z =", sp.simplify(z_sym))
print("z - V/λ³ =", sp.simplify(z_sym - V_s / lam_sym**3))
```

### $\lambda$ はどれくらいの大きさか

室温の窒素の分子とヘリウムの原子で $\lambda$ を計算し、1気圧で分子1個あたりが使える体積 $V/N = k_BT/p$（状態方程式から）の1辺 $(V/N)^{1/3}$、つまり分子どうしの平均の間隔と比べます。質量は原子量（よく知られた値：N₂ 28.0134、He 4.002602）に $1\ \mathrm{u}$ を掛けたものです。

```python
def thermal_wavelength(m, T):
    """熱的ド・ブロイ波長 λ = h / √(2π m k_B T) [m]（m [kg]、T [K]）"""
    return h / np.sqrt(2 * np.pi * m * k_B * T)

p_atm = 101325.0      # 1 気圧 [Pa]
for name, M in [("窒素 N₂", 28.0134), ("ヘリウム He", 4.002602)]:
    for T in [300.0, 77.0]:
        lam = thermal_wavelength(M * u, T)
        spacing = (k_B * T / p_atm) ** (1 / 3)         # 分子どうしの平均の間隔 [m]
        print(f"{name:<10} T = {T:5.0f} K: λ = {lam * 1e9:.4f} nm、平均の間隔 = {spacing * 1e9:.2f} nm、"
              f"間隔 / λ = {spacing / lam:.0f}")

# 1 L の容器の中の窒素（300 K、1 気圧）で、z と N を比べる
V_1L = 1e-3
lam_N2 = thermal_wavelength(28.0134 * u, 300.0)
z_1L = V_1L / lam_N2**3
N_1L = p_atm * V_1L / (k_B * 300.0)
print(f"\n1 L の窒素（300 K、1 気圧）：z = V/λ³ = {z_1L:.2e}、分子の数 N = {N_1L:.2e}、z/N = {z_1L / N_1L:.1e}")
```

結果を読みましょう。

- 室温の窒素では $\lambda \approx 0.019$ nm で、原子1個の大きさ（0.1 nm くらい）よりも小さく、分子どうしの間隔（約 3.4 nm）の 180 分の1くらいです
- ヘリウムは軽いので、同じ温度でも $\lambda$ は窒素の約 2.6 倍（$\sqrt{28/4}$ 倍）です。$\lambda \propto 1/\sqrt{mT}$ なので、**軽いほど、温度が低いほど** $\lambda$ は長くなります
- 1 L の窒素では、行ける状態の数 $z$ が約 $10^{29}$ で、分子の数 $N \approx 2.4\times10^{22}$ より 600 万倍くらい多くあります。このことが、次の節の $N!$ の話で効いてきます

### やってみよう

上のコードの温度に `4.2`（ヘリウムが 1 気圧で液体になる温度、約 4.2 K）を加えて、ヘリウムの「間隔 / λ」がいくつになるかを見ましょう。室温と比べて、どれくらい小さくなりますか。

## 区別できない粒子と $N!$

### $z^N$ は数えすぎ

$N$ 個の原子が互いに力を及ぼし合わないなら、第6回の「独立な部分なら $Z$ は掛け算」から $Z_N = z^N$ としたくなります。しかし第6回の最後に予告したように、**同じ種類の原子は区別できません**。原子1が状態 A に、原子2が状態 B にいるのと、原子1が B に、原子2が A にいるのは、同じ1つの状態です。区別できない粒子の集まりの状態は、「どの1粒子の状態に何個いるか」だけで決まります。

$z^N$ は、原子に番号を付けて数えています。$N$ 個が全部 **違う1粒子の状態** にいるなら、番号の付け替え方 $N!$ 通りを全部別々に数えているので、$N!$ で割れば正しい数になります。ところが、2個以上が **同じ1粒子の状態** にいる組み合わせでは、番号を付け替えても同じものがあるので、$N!$ で割ると割りすぎになります。

そこで、エネルギーが全部同じ $M$ 個の1粒子の状態に $N$ 個の粒子を入れる、という簡単な場合で数を比べます。量子力学では、同じ種類の粒子は、同じ状態にいくつでも入れる **ボース粒子** と、1個までしか入れない **フェルミ粒子** に分かれます（教材7 第22回「同じ粒子が2つ以上あるとき（フェルミ粒子とボース粒子、パウリの原理）」で扱います。ここでは結果だけ使います）。ボース粒子の数え方は、第4回の「玉と仕切り」で $N$ 個の玉を $M$ 個の箱に配る数 $\binom{M + N - 1}{N}$、フェルミ粒子は $M$ 個から $N$ 個を選ぶ数 $\binom{M}{N}$ です。

```python
N_p = 3                                    # 粒子の数
print(f"粒子 {N_p} 個を、M 個の1粒子の状態に入れる数")
print(f"{'M':>7} {'M^N/N!':>14} {'ボース粒子':>14} {'フェルミ粒子':>14} {'ボース/(M^N/N!)':>16} {'フェルミ/(M^N/N!)':>17}")
for M in [3, 10, 100, 1000, 10000]:
    classical = M**N_p / math.factorial(N_p)
    bose = math.comb(M + N_p - 1, N_p)     # 同じ状態にいくつでも入れる
    fermi = math.comb(M, N_p)              # 同じ状態には1個まで
    print(f"{M:>7} {classical:>14.1f} {bose:>14} {fermi:>14} {bose / classical:>16.4f} {fermi / classical:>17.4f}")
```

結果を読みましょう。

- 状態の数 $M$ が粒子の数 $N$ と同じくらい（$M = 3$）だと、$M^N/N!$（4.5 通り）は、ボース粒子（10 通り）ともフェルミ粒子（1 通り）とも大きく違います
- $M$ が $N$ よりずっと大きくなると、3つの数の比は 1 に近づきます。$M = 10000$ では 0.03 % しか違いません。状態が粒子よりずっと多ければ、2個が同じ状態に入る組み合わせはごく一部で、$N!$ で割るだけでほぼ正しい数になります

気体では、$M$ の役目をするのが「熱で行ける1粒子の状態の数」$z$ です。だから

$$
\boxed{Z_N \approx \frac{z^N}{N!}}
$$

は、**$z \gg N$、つまり $V/N \gg \lambda^3$ のときに成り立つ近似** です。分子1個あたりの体積が $\lambda^3$ よりずっと大きい、と言い換えられます。この近似で扱う気体を、ここでは「古典的な理想気体」とよびます。

### 成り立つ条件：$N\lambda^3/V \ll 1$

条件を1つの数で表すため、$N\lambda^3/V$（分子1個あたりの体積の何分の1が $\lambda^3$ か）を計算します。1 気圧の気体のほか、金属（銅）の中を動く電子も比べます。銅の中の自由に動く電子の数は $1\ \mathrm{m^3}$ あたり約 $8.5\times10^{28}$ 個（よく知られた値）、電子の質量は `constants.m_e` です。

```python
cases = [
    ("窒素 N₂、300 K、1 気圧", 28.0134 * u, 300.0, p_atm / (k_B * 300.0)),
    ("ヘリウム、300 K、1 気圧", 4.002602 * u, 300.0, p_atm / (k_B * 300.0)),
    ("ヘリウム、20 K、1 気圧", 4.002602 * u, 20.0, p_atm / (k_B * 20.0)),
    ("ヘリウム、4.2 K、1 気圧", 4.002602 * u, 4.2, p_atm / (k_B * 4.2)),
    ("銅の中の電子、300 K", constants.m_e, 300.0, 8.5e28),
]
for name, m, T, n in cases:                 # n = N/V [1/m³]
    lam = thermal_wavelength(m, T)
    print(f"{name:<22}: λ = {lam * 1e9:8.4f} nm、N λ³ / V = {n * lam**3:.2e}")
```

結果を読みましょう。

- 室温・1 気圧の窒素やヘリウムでは $N\lambda^3/V \sim 10^{-7}$ から $10^{-6}$ で、条件は十分に満たされています。ふつうの気体は、この回の扱いでよく表せます
- ヘリウムを 4.2 K（1 気圧で液体になる温度）まで冷やすと、約 0.13 になり、もう「ずっと小さい」とは言えません。量子の数え方による、この回の式からのずれだけで、圧力で 2 % くらい出てきます（実際の 4.2 K のヘリウムの気体では、この回で無視した原子どうしの引き合いによるずれのほうが大きく、理想気体として扱うこと自体が粗くなっています）。もっと冷やして液体になったヘリウムでは、量子力学の効果がはっきり見えます（約 2.2 K より下で、粘り気がほとんど無くなる「超流動」になります）
- 金属の中の電子では、約 7000 で、条件はまったく満たされていません。金属の電子は、フェルミ粒子として量子の数え方で扱う必要があります（教材7 第22回、第24回「固体の中の電子（バンドと半導体）」）

量子の数え方が欠かせない気体は、この教材では第14回「熱い物が出す光（黒体放射）」で、光の粒（光子）の気体として出てきます。

### やってみよう

上の `cases` に「ヘリウム、2 K、1 気圧」を加えて、$N\lambda^3/V$ がいくつになるかを見ましょう（本当は液体になっている温度ですが、気体のままだとしたら、という計算です）。$N\lambda^3/V \propto T^{-5/2}$（$N/V = p/k_BT$ が $T^{-1}$、$\lambda^3$ が $T^{-3/2}$ に比例する）であることも、4.2 K の値との比で確かめましょう。

## $Z$ から気体の性質を出す

### 自由エネルギー

$Z_N = z^N/N!$ の対数をとり、スターリングの公式 $\ln N! \approx N\ln N - N$（第3回）を使うと

$$
\ln Z_N = N\ln z - \ln N! \approx N\ln\frac{V}{\lambda^3} - N\ln N + N = N\left[\ln\frac{V}{N\lambda^3} + 1\right]
$$

なので、自由エネルギーは

$$
\boxed{F = -k_BT\ln Z_N = -Nk_BT\left[\ln\frac{V}{N\lambda^3} + 1\right]}
$$

です。$\lambda$ は温度で決まり（$\lambda^3 \propto T^{-3/2}$）、$V$ には関係しません。ここから、第2回・第6回の偏微分の式で、圧力、エントロピー、エネルギーを出します（ここからの $p$ は、運動量ではなく圧力です）。

$$
p = -\left(\frac{\partial F}{\partial V}\right)_T, \qquad S = -\left(\frac{\partial F}{\partial T}\right)_V, \qquad U = F + TS
$$

SymPy でまとめて計算します。$\lambda$ を $T$ の式として入れておけば、$T$ の微分の中で $\lambda$ も微分されます。

```python
N_s = sp.symbols("N", positive=True)
lnZ_gas = N_s * (sp.log(V_s / (N_s * lam_sym**3)) + 1)   # ln Z_N（スターリングの公式を使った形）
F_gas = -kB_s * T_s * lnZ_gas
p_gas = -sp.diff(F_gas, V_s)               # p = -(∂F/∂V)_T
S_gas = -sp.diff(F_gas, T_s)               # S = -(∂F/∂T)_V
U_gas = sp.simplify(F_gas + T_s * S_gas)   # U = F + TS
C_gas = sp.diff(U_gas, T_s)                # C_V = (∂U/∂T)_V
print("p   =", sp.simplify(p_gas))
print("U   =", U_gas)
print("C_V =", C_gas)
```

### 圧力：$pV = Nk_BT$

$F$ の中で $V$ が入っているのは $-Nk_BT\ln V$ の部分だけなので、$p = Nk_BT/V$、つまり

$$
pV = Nk_BT
$$

です。**理想気体の状態方程式が、分子の運動の分配関数から出てきました**。どこから来たかを見ると、$z = V/\lambda^3$ が $V$ に比例すること、つまり「1個の分子の居場所が体積に比例して増える」ことだけから出ています。第4回の自由膨張の数え方（居場所が2倍で $W$ が $2^N$ 倍）と同じ中身です。分子の質量にも $h$ にも関係しないのは、$\lambda$ が $V$ に関係しないからです。

### エネルギーと比熱：$U = \tfrac32Nk_BT$

第6回の $U = -\partial\ln Z/\partial\beta$ でも確かめます。$\ln Z_N$ の中で $\beta$ が入っているのは $\lambda^3 = (h^2\beta/2\pi m)^{3/2}$ の部分だけで、$\ln Z_N = -\tfrac32N\ln\beta + (\beta\ \text{によらない項})$ なので

$$
U = -\frac{\partial\ln Z_N}{\partial\beta} = \frac{3N}{2\beta} = \frac32Nk_BT, \qquad C_V = \left(\frac{\partial U}{\partial T}\right)_V = \frac32Nk_B
$$

です。1 mol では $U = \tfrac32RT$、$C_V = \tfrac32R$ で、第2回で使った単原子分子の気体の値そのものです。$\tfrac32$ は、運動量の3方向（$p_x, p_y, p_z$）のガウス積分の3から来ています。1方向あたり $\tfrac12k_BT$ になることは、第9回「エネルギーの等分配と比熱」で一般の形で見ます。

```python
T = 300.0
print(f"1 mol、{T:.0f} K の単原子分子の気体：U = 3/2 RT = {1.5 * R * T:.0f} J")
print(f"C_V = 3/2 R = {1.5 * R:.2f} J/(mol·K)、C_p = C_V + R = {2.5 * R:.2f} J/(mol·K)")
```

$U \approx 3.74$ kJ（第2回と同じ値）、$C_V \approx 12.47$ J/(mol·K) です。アルゴンの圧力一定のモル比熱の測定値は約 20.8 J/(mol·K)（NIST の値）で、$C_p = \tfrac52R \approx 20.79$ J/(mol·K) とよく合います。

### エントロピー：サッカー・テトロードの式

上の SymPy の $S$ を整理すると

$$
\boxed{S = Nk_B\left[\ln\frac{V}{N\lambda^3} + \frac52\right]}
$$

です。この式を、1911〜1912 年ごろに導いた2人の名前をとって **サッカー・テトロードの式** とよびます。単原子分子の理想気体のエントロピーの、**差ではなく値そのもの** を与える式です。

$S$ が $V/N$（分子1個あたりの体積）と $T$（$\lambda$ の中）だけで決まっていることに注意しましょう。量を全部2倍（$N \to 2N$、$V \to 2V$）にすると、$V/N$ は変わらないので、$S$ はちょうど2倍になります。この「大きさに比例する」性質が、次の節のギブズのパラドックスで大事になります。

```python
# expand_log(式, force=True) は、ln(ab) = ln a + ln b などを使って対数をばらばらにする関数
print("S - N k_B [ln(V/(Nλ³)) + 5/2] =", sp.simplify(sp.expand_log(S_gas - N_s * kB_s * (sp.log(V_s / (N_s * lam_sym**3)) + sp.Rational(5, 2)), force=True)))
```

### 第6回の例題2を回収する

第6回の例題2では、

$$
S(U, V) = Nk_B\left(\ln V + \frac32\ln U\right) + (\text{$U$ にも $V$ にもよらない定数})
$$

という式を「第7回で統計力学から出します」として使いました。サッカー・テトロードの式の $\lambda^3 = \left(h^2/(2\pi mk_BT)\right)^{3/2}$ に、$k_BT = 2U/(3N)$ を入れると、$\lambda^{-3} \propto U^{3/2}$ なので

$$
S = Nk_B\left[\ln V + \frac32\ln U + \frac32\ln\frac{4\pi m}{3h^2} - \frac52\ln N + \frac52\right]
$$

となり、まさにこの形です（最後の3つの項が「定数」です）。$1/T = (\partial S/\partial U)_V$、$p/T = (\partial S/\partial V)_U$（第2回）から、もう一度 $U$ と $p$ を出せることを確かめます。

```python
U_s = sp.symbols("U", positive=True)
S_UV = S_gas.subs(T_s, 2 * U_s / (3 * N_s * kB_s))       # T を U で書き直す
print("(∂S/∂U)_V =", sp.simplify(sp.diff(S_UV, U_s)))   # 1/T = 3 N k_B / (2U) のはず
print("(∂S/∂V)_U =", sp.simplify(sp.diff(S_UV, V_s)))   # p/T = N k_B / V のはず
```

$(\partial S/\partial U)_V = 3Nk_B/(2U)$ と $(\partial S/\partial V)_U = Nk_B/V$ で、第6回の例題2の答えと同じです。第6回では「定数」の中身が分かりませんでしたが、この回でその中身（$m$、$h$、$N$ の入り方）まで決まりました。定数の中身は、次の「実例」で、エントロピーの値そのものを出すときに効いてきます。

### やってみよう

$F$ のセルで、`lnZ_gas` を $N!$ で割らない形 `N_s * sp.log(V_s / lam_sym**3)`（$\ln z^N$）に変えて、$p$、$U$、$C_V$ を計算し直しましょう。$p$、$U$、$C_V$ は変わらないことを確かめましょう（$N!$ は $V$ にも $T$ にもよらないので、$V$ や $T$ の微分では消えます）。では、$N!$ はどこに効くのでしょうか。次の節で見ます。

## ギブズのパラドックスを解く

第4回の実例では、ふすまで仕切った2つの部屋（それぞれ 50 m³、1 気圧、300 K）に、違う気体（窒素と酸素）を入れてふすまを開けると、エントロピーが約 23 kJ/K 増えることを数えました。そして、「両方に同じ気体が入っていても同じ数え方をすると、やはり増えることになるが、熱力学では変わらないはず」という食い違い（**ギブズのパラドックス**）を見ました。

$N!$ で割った式（サッカー・テトロードの式）と、割らない式

$$
S_{N!\,なし} = Nk_B\left[\ln\frac{V}{\lambda^3} + \frac32\right]
$$

（$\ln Z = N\ln z$ から同じように出したもの）で、ふすまを開ける前と後のエントロピーを比べます。単原子分子にするため、ここではアルゴン（原子量 39.948）で計算します（窒素や酸素でも、回転や振動の分は分子1個ごとの量なので、開ける前と後で変わらず、結論は同じです）。

- 同じ気体：開ける前は「$N$ 個・体積 $V$」が2つ、開けた後は「$2N$ 個・体積 $2V$」が1つ
- 違う気体（アルゴンと、同じ質量の別の種類の原子だとする）：開けた後は、それぞれ「$N$ 個・体積 $2V$」

```python
def S_sackur_tetrode(N, V, T, m):
    """N! で割った Z から出したエントロピー [J/K]（サッカー・テトロードの式）"""
    lam = thermal_wavelength(m, T)
    return N * k_B * (np.log(V / (N * lam**3)) + 2.5)

def S_no_factorial(N, V, T, m):
    """N! で割らない Z = z^N から出したエントロピー [J/K]"""
    lam = thermal_wavelength(m, T)
    return N * k_B * (np.log(V / lam**3) + 1.5)

m_Ar = 39.948 * u
V_room, T = 50.0, 300.0
N_room = p_atm * V_room / (k_B * T)         # 1 部屋の原子の数

for name, S_func in [("N! で割る", S_sackur_tetrode), ("N! で割らない", S_no_factorial)]:
    before = 2 * S_func(N_room, V_room, T, m_Ar)
    after_same = S_func(2 * N_room, 2 * V_room, T, m_Ar)            # 同じ気体が混ざる
    after_diff = 2 * S_func(N_room, 2 * V_room, T, m_Ar)            # 違う気体が、それぞれ 2V に広がる
    print(f"{name:<12}: 同じ気体 ΔS = {(after_same - before) / 1000:6.2f} kJ/K、"
          f"違う気体 ΔS = {(after_diff - before) / 1000:6.2f} kJ/K")
print(f"第4回の値 2nR ln 2 = {2 * N_room / N_A * R * np.log(2) / 1000:.2f} kJ/K")
```

結果を読みましょう。

- $N!$ で割ると、同じ気体どうしでは $\Delta S = 0$、違う気体どうしでは $\Delta S \approx 23.4$ kJ/K です。熱力学と、第4回で数えた値の両方と合います
- $N!$ で割らないと、同じ気体どうしでも 23.4 kJ/K 増えてしまいます。これが食い違いの正体です

$N!$ で割らない式では、$\ln(V/\lambda^3)$ の中に $V$ がそのまま入っているので、量を2倍にすると $S$ は2倍より $2Nk_B\ln 2$ だけ多くなります。エントロピーが「物の量に比例しない」という、おかしな式になっていたのです。$N!$ で割ると、$\ln(V/N\lambda^3)$ と「1個あたりの体積」の形になり、この問題が消えます。

ギブズ（1839–1903）は、量子力学が生まれる前に、「同じ種類の粒子を入れ替えても、新しい状態にはならない」として $N!$ で割ることを提案しました。今では、$N!$ は量子力学で同じ種類の粒子が区別できないことから来るもので、前の節で見たように、$V/N \gg \lambda^3$ のときの近似だと分かっています。

## 実例：貴ガスのエントロピーを計算して、表の値と比べる

第4回「粒子の並べ方を数える：エントロピーの正体」で、アルゴン 1 mol のエントロピーが 1 bar、25 °C で約 154.8 J/K であることから、$W$ が $10^{4.9\times10^{24}}$ くらいの数だと逆算しました。この値そのものを、サッカー・テトロードの式で計算します。

1 mol（$N = N_A$）では $Nk_B = R$ で、$V/N = k_BT/p$（状態方程式）なので

$$
S_{\text{1 mol}} = R\left[\ln\frac{k_BT}{p\,\lambda^3} + \frac52\right]
$$

です。比べる相手は、化学の便覧などに載っている、298.15 K（25 °C）、1 bar（$10^5$ Pa）でのエントロピー（標準エントロピー）です。ここでは CODATA の熱力学の基本の値（よく知られた値）を使います。原子量もよく知られた値です。

```python
def S_molar(M, T, p):
    """単原子分子の理想気体 1 mol のエントロピー [J/(mol·K)]（M は原子量、T [K]、p [Pa]）"""
    lam = thermal_wavelength(M * u, T)
    return R * (np.log(k_B * T / (p * lam**3)) + 2.5)

# (名前, 原子量, 表の値 [J/(mol·K)]：298.15 K、1 bar、CODATA の熱力学の基本の値)
gases = [("ヘリウム He", 4.002602, 126.153), ("ネオン Ne", 20.1797, 146.328),
         ("アルゴン Ar", 39.948, 154.846), ("クリプトン Kr", 83.798, 164.085),
         ("キセノン Xe", 131.293, 169.685)]
T0, p0 = 298.15, 1e5
print(f"{'気体':<12} {'λ [nm]':>8} {'計算 [J/(mol·K)]':>16} {'表の値':>8} {'差':>7}")
for name, M, table in gases:
    S_calc = S_molar(M, T0, p0)
    print(f"{name:<12} {thermal_wavelength(M * u, T0) * 1e9:>8.4f} {S_calc:>16.2f} {table:>8.2f} {S_calc - table:>7.2f}")
```

結果を読みましょう。

- 5つの貴ガスすべてで、計算した値と表の値が、小数第2位まで合っています。アルゴンは約 154.85 J/(mol·K) で、第4回で使った 154.8 J/K と同じです。ただし、ここまでぴったり合うのは、表の値そのものが、この式のような統計力学の計算をもとに決められているからです（気体の標準エントロピーは「1 bar の理想気体」としての値と決められているので、原子の質量などから計算で出すのが一番正確です）。この式が正しいことは、別のやり方、つまり低温の固体から熱を少しずつ加えて測った熱容量や、とける・蒸発するときの熱から $\int dQ/T$ を足し上げたエントロピーと、測定の精度の範囲で合うことで確かめられてきました
- 重い原子ほどエントロピーが大きいのは、$\lambda$ が短く、「$\lambda^3$ の小部屋」の数 $V/\lambda^3$ が多いからです。原子量が約 33 倍違うヘリウムとキセノンで、差は $\tfrac32R\ln(131.293/4.002602) \approx 43.5$ J/(mol·K) です
- この一致は、$h$ の値（升目の大きさ）と $N!$ の両方が正しくないと得られません。$h$ を2倍にすると $3R\ln 2 \approx 17$ J/(mol·K) ずれ、$N!$ を落とすと $R(\ln N_A - 1) \approx 447$ J/(mol·K) もずれます

### 低温では使えなくなる

サッカー・テトロードの式は、温度を下げていくとどうなるでしょうか。ヘリウム 1 mol を 1 bar のまま冷やしたとして、式の値と、条件の目安 $N\lambda^3/V$ を描きます。

```python
M_He = 4.002602
T_axis = np.logspace(np.log10(0.3), np.log10(300), 300)
S_He = S_molar(M_He, T_axis, p0)
degeneracy = (p0 / (k_B * T_axis)) * thermal_wavelength(M_He * u, T_axis) ** 3     # N λ³ / V

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].semilogx(T_axis, S_He / R)
axes[0].axhline(0, color="k", lw=0.8)
axes[0].set_xlabel("温度 T [K]")
axes[0].set_ylabel("S / R（1 mol、単位なし）")
axes[0].set_title("ヘリウム 1 bar：サッカー・テトロードの式の値")
axes[1].loglog(T_axis, degeneracy)
axes[1].axhline(1, color="gray", ls="--", label="N λ³ / V = 1")
axes[1].axvline(4.2, color="gray", ls=":", label="1 気圧で液体になる温度（約 4.2 K）")
axes[1].set_xlabel("温度 T [K]")
axes[1].set_ylabel("N λ³ / V（単位なし）")
axes[1].set_title("条件の目安（小さいほどよい）")
axes[1].legend()
plt.tight_layout()
plt.show()

T_zero = T_axis[np.argmin(np.abs(S_He))]
print(f"式の S が 0 になる温度 ≈ {T_zero:.2f} K（そこでの N λ³ / V = {np.interp(T_zero, T_axis, degeneracy):.1f}）")
```

温度を下げると、式の $S$ はどんどん小さくなり、1 K より下で 0 を下回ります。しかし $S = k_B\ln W$ で、状態の数 $W$ は 1 以上なので、$S$ が負になることはありえません。式がおかしくなる前に、$N\lambda^3/V$ が 1 に近づき、「$z \gg N$」という $N!$ の近似の条件が成り立たなくなっています（そもそも本物のヘリウムは約 4.2 K で液体になります）。**サッカー・テトロードの式は、$N\lambda^3/V \ll 1$ の気体だけで使える式** です。低温で量子力学がどう効くかは、教材7 第22回と、この教材の第14回「熱い物が出す光（黒体放射）」で見ます。

## 例題

### 例題1

「実例」のコードの `S_molar` を使って、ネオン（原子量 20.1797）1 mol のエントロピーを、(a) 298.15 K、1 bar、(b) 298.15 K、10 bar、(c) 1000 K、1 bar で計算しましょう。(a) から (b)、(a) から (c) の差が、第2回の熱力学の式 $\Delta S = nC_V\ln(T_2/T_1) + nR\ln(V_2/V_1)$ と合うことも確かめましょう（圧力一定なら $V_2/V_1 = T_2/T_1$ です）。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。理想気体を温度一定で 1 bar から 10 bar に押し縮めると、体積は何倍になりますか。それをエントロピーの式にどう入れればよいですか。」

### 例題2

$\int_{-\infty}^{\infty}x^4e^{-ax^2}\,dx$ を、(a) SymPy の `sp.integrate` で、(b) $x^2$ をかけた積分の結果 $\frac{\sqrt\pi}{2}a^{-3/2}$ を $a$ で微分して $-1$ を掛ける方法で求め、2つが同じになることを確かめましょう。(c) $a = 2$ のとき、`quad` の数値積分とも比べましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。e^(-ax²) を a で微分すると x² がかかって出てくるのは、なぜですか。」

### 例題3

固体の表面に吸い付いて、表面の上だけを自由に動き回る原子の集まりを、**2次元の理想気体** とみなします（面積 $A$ の平面の上に $N$ 個）。粒子1つの分配関数は、この回の3次元のときと同じ考え方で、位置の積分が $A$、運動量の積分がガウス積分の2乗、$h^2$ で割るので

$$
z = \frac{A}{\lambda^2}
$$

です。$Z_N = z^N/N!$ として、SymPy で $F$ を作り、(a) 面積を広げようとする力（面の縁の長さ 1 m あたりの力。2次元の「圧力」）$\Pi = -(\partial F/\partial A)_T$、(b) $U$ と $C$ を求めましょう。3次元の結果と、どこが同じでどこが違いますか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。この回の SymPy のセルで、3次元の ln Z_N を2次元に書き換えるには、V と λ³ をどう変えればよいですか。」

### 例題4

アルゴン 1 mol を、300 K、体積 25 L から、熱の出入りが無いようにゆっくり（可逆に）膨らませて 50 L にします。可逆で熱の出入りが無い変化では、エントロピーは変わりません。サッカー・テトロードの式を使って、膨らませた後の温度を求めましょう。

ヒント：$S$ が変わらないとき、$V/(N\lambda^3)$ が変わりません。$\lambda^3 \propto T^{-3/2}$ を使って、$V$ と $T$ の関係を式にしてから、数を入れましょう。答えは、熱力学の断熱変化の式 $TV^{\gamma - 1} = $ 一定（単原子分子の理想気体は $\gamma = 5/3$。教材5 第6回「気体の膨らみ方と仕事（等温変化と断熱変化）」）と合うはずです。`S_sackur_tetrode` を使い、`scipy.optimize.brentq`（関数が 0 になる所を、区間を指定して探す関数）で数値でも求めると、さらに確かめられます。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。ln(V T^(3/2)) が一定のとき、V を2倍にすると T は何倍になりますか。」

## この回のポイント

- ガウス積分 $\int_{-\infty}^{\infty}e^{-ax^2}dx = \sqrt{\pi/a}$ は、2乗して原点のまわりの輪に分けて足すと出る。$a$ で微分すると $\int x^2e^{-ax^2}dx = \frac{1}{2a}\sqrt{\pi/a}$
- 箱の中の原子1つの分配関数は、位置と運動量の積分を $h^3$（量子力学から来る升目の大きさ）で割って $z = V/\lambda^3$、$\lambda = h/\sqrt{2\pi mk_BT}$（室温で 0.01〜0.05 nm くらい）。区別できない $N$ 個は、$V/N \gg \lambda^3$ のとき $Z_N \approx z^N/N!$
- $F = -Nk_BT[\ln(V/N\lambda^3) + 1]$ から、$pV = Nk_BT$、$U = \tfrac32Nk_BT$、$C_V = \tfrac32Nk_B$、サッカー・テトロードの式 $S = Nk_B[\ln(V/N\lambda^3) + \tfrac52]$ が出て、貴ガスの表のエントロピーと合う。$N!$ が無いとギブズのパラドックスが起き、低温（$N\lambda^3/V \gtrsim 1$）ではこの扱いは使えない

## 解答

### 例題1の解答

```python
M_Ne = 20.1797
S_a = S_molar(M_Ne, 298.15, 1e5)
S_b = S_molar(M_Ne, 298.15, 1e6)
S_c = S_molar(M_Ne, 1000.0, 1e5)
print(f"(a) {S_a:.2f} J/(mol·K)（表の値 146.33）")
print(f"(b) {S_b:.2f} J/(mol·K)、差 {S_b - S_a:.3f}、熱力学 R ln(1/10) = {R * np.log(0.1):.3f}")
ratio = 1000.0 / 298.15
dS_thermo = 1.5 * R * np.log(ratio) + R * np.log(ratio)      # C_V ln(T2/T1) + R ln(V2/V1)、V2/V1 = T2/T1
print(f"(c) {S_c:.2f} J/(mol·K)、差 {S_c - S_a:.3f}、熱力学 5/2 R ln(T2/T1) = {dS_thermo:.3f}")
```

(a) 約 146.33 J/(mol·K) で、表の値と合います。(b) 温度一定で圧力を 10 倍にすると体積は 1/10 になり、$\Delta S = R\ln(1/10) \approx -19.14$ J/(mol·K) です。式でも、$\ln(k_BT/p\lambda^3)$ の $p$ が 10 倍になるので同じ差です。(c) 圧力一定で温めると、$C_V\ln(T_2/T_1)$ と $R\ln(V_2/V_1)$ を合わせて $\tfrac52R\ln(T_2/T_1) \approx 25.15$ J/(mol·K) 増えます。サッカー・テトロードの式の差は、熱力学の差と同じになります。統計力学の式は、熱力学では決まらなかった「値そのもの」まで決めている、という点が新しいところです。

### 例題2の解答

```python
I4_sym = sp.integrate(x_s**4 * sp.exp(-a_s * x_s**2), (x_s, -sp.oo, sp.oo))
I4_from_diff = -sp.diff(sp.sqrt(sp.pi) / 2 * a_s**sp.Rational(-3, 2), a_s)
print("(a) SymPy の積分 =", I4_sym)
print("(b) 微分で出した =", sp.simplify(I4_from_diff))
print("    差 =", sp.simplify(I4_sym - I4_from_diff))

a = 2.0
num, err = quad(lambda x: x**4 * np.exp(-a * x**2), -np.inf, np.inf)
print(f"(c) a = 2：数値積分 = {num:.10f}、式 = {float(I4_sym.subs(a_s, a)):.10f}")
```

$\int x^4e^{-ax^2}dx = \frac{3\sqrt\pi}{4}a^{-5/2}$ です。$a$ で微分するたびに $x^2$ が1つ増え、$a$ の指数が1つ下がります。$a = 2$ では約 0.23500 です。

### 例題3の解答

```python
A_s, Pi_s = sp.symbols("A Pi", positive=True)
lnZ_2d = N_s * (sp.log(A_s / (N_s * lam_sym**2)) + 1)      # ln(z^N / N!)、スターリングの公式
F_2d = -kB_s * T_s * lnZ_2d
Pi_2d = -sp.diff(F_2d, A_s)
S_2d = -sp.diff(F_2d, T_s)
U_2d = sp.simplify(F_2d + T_s * S_2d)
print("(a) Π =", sp.simplify(Pi_2d))
print("(b) U =", U_2d, "、C =", sp.diff(U_2d, T_s))
```

(a) $\Pi = Nk_BT/A$、つまり $\Pi A = Nk_BT$ で、3次元の $pV = Nk_BT$ と同じ形です。$\Pi$ の単位は N/m（長さあたりの力）で、$\Pi A$ の単位は J です。同じ形になるのは、どちらも「1個の居場所の数が広さに比例する」ことだけから出ているからです。(b) $U = Nk_BT$、$C = Nk_B$ で、3次元の $\tfrac32$ が 1 になります。運動量の方向が2つしかないので、ガウス積分が2つになり、1方向あたり $\tfrac12k_BT$ が2つ分です（第9回「エネルギーの等分配と比熱」の考え方です）。

### 例題4の解答

```python
from scipy.optimize import brentq

T1, V1, V2 = 300.0, 0.025, 0.050
N_Ar = N_A                                       # 1 mol
S1 = S_sackur_tetrode(N_Ar, V1, T1, m_Ar)
T2_formula = T1 * (V1 / V2) ** (2 / 3)           # V T^{3/2} 一定 → T ∝ V^{-2/3}
T2_numeric = brentq(lambda T: S_sackur_tetrode(N_Ar, V2, T, m_Ar) - S1, 10.0, 300.0)
print(f"式から：T2 = {T2_formula:.2f} K")
print(f"brentq で S が等しくなる温度を探す：T2 = {T2_numeric:.2f} K")
print(f"熱力学 T V^(γ-1) 一定（γ = 5/3）：T2 = {T1 * (V1 / V2) ** (5 / 3 - 1):.2f} K")
```

$V/(N\lambda^3)$ が一定で、$\lambda^3 \propto T^{-3/2}$ なので、$VT^{3/2}$ が一定、つまり $TV^{2/3}$ が一定です。$V$ を2倍にすると、$T$ は $2^{-2/3} \approx 0.63$ 倍で、約 189 K になります。熱力学の断熱変化の $TV^{\gamma - 1} = $ 一定（$\gamma - 1 = 2/3$）と同じです。熱力学では $\gamma = C_p/C_V = 5/3$ を測った比熱から入れていましたが、ここでは「運動量の方向が3つ」から $\tfrac32$ が出て、そこから $2/3$ が決まっています。

次の回：第8回「気体の分子の速さの分布」
