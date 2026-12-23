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

# 教材4「電磁気学」第1部 第4回　広がった電荷が作る電場（数学：面や立体で足し合わせる（重積分））

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/4_electromagnetism/part1/04_continuous_charge.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

## この回でできるようになること

- 重積分（面や立体で足し合わせる計算）の考え方と書き方を、この回の中で身につけ、SciPy で計算できる
- 棒・板・球のように広がった電荷を「小さな点電荷の集まり」と見て、電場を足し合わせの式（積分）で表し、数値で求められる
- 結果を、遠くでは点電荷とみなせること、板に近づくと大きな板の電場に近づくことと結びつけて読める

## 先に済ませておく回

第3回「電場：電荷のまわりの空間に力の場がある」（点電荷が作る電場と重ね合わせを使います。第3回を読んでいなくても、この回の中で式を出し直すので進められます）。数学は、この回の中で教えます（もっとくわしく知りたい人は、教材1 第16回「面や立体で足し合わせる（重積分）」）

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
from scipy.integrate import quad, dblquad, tplquad  # 1重・2重・3重の積分を数値で行う関数

k = 1 / (4 * np.pi * const.epsilon_0)  # クーロンの法則の比例定数 [N m^2/C^2]
eps0 = const.epsilon_0                  # 真空の誘電率 [F/m]
```

## 広がった電荷は、小さな点電荷の集まり

第3回「電場：電荷のまわりの空間に力の場がある」では、点電荷が作る電場を扱いました。ところが、現実の帯電したものは点ではありません。こすった下敷き、雲の中の電荷、コピー機のドラム、細い針金の先にたまった電荷は、どれも物の上に広がっています。

考え方は単純です。広がった電荷を、とても小さな部分に分けます。1つの小さな部分の電気量を $dq$ とすれば、それは点電荷とみなせて、位置 $\vec r$ に作る電場は第3回の式そのものです。

$$
d\vec E = k\,\frac{dq}{R^2}\,\hat R,\qquad \vec R = \vec r - \vec r_s
$$

ここで $\vec r_s$ は小さな部分の位置、$\vec R$ はそこから測る場所へ向かうベクトル、$R$ はその長さ（距離）、$\hat R = \vec R/R$ は向きだけを表す長さ1のベクトルです。電場は重ね合わせられる（ベクトルの和になる）ので、全部の部分の $d\vec E$ を足せば、全体の電場になります。

$$
\vec E(\vec r) = \sum \,k\,\frac{\Delta q}{R^2}\,\hat R \;\;\longrightarrow\;\; \int k\,\frac{dq}{R^2}\,\hat R
$$

部分を限りなく小さくして足し合わせたものが積分です。問題は、棒なら1方向、板なら縦と横の2方向、塊なら3方向に広がっているので、「足し合わせる」が1重の積分では済まないことです。そこで、まず数学を急ぎ足で整えます。

## 数学：重積分（面や立体で足し合わせる）

### 電気量の広がり方を表す量

電荷が広がっているとき、場所ごとの「濃さ」で表します。電荷が線の上にあれば **線電荷密度** $\lambda$（単位 C/m）、面の上なら **面電荷密度** $\sigma$（単位 C/m²）、立体の中なら **体積電荷密度** $\rho$（単位 C/m³）です。たとえば長さ $\Delta x$ の細い棒の部分の電気量は $\Delta q = \lambda\,\Delta x$ です。

### 面の上で足す：2重積分

面密度 $\sigma$ の板を考えます。$\sigma$ が場所によって違うとき、板全体の電気量はどうなるでしょうか。1 辺 $a$ の正方形の板（$0 \le x \le a$、$0 \le y \le a$）で、$\sigma(x, y) = \sigma_0 (1 + x/a)$ としましょう。左端（$x = 0$）で $\sigma_0$、右端で $2\sigma_0$ と、右ほど濃く帯電しています。

板を $N \times N$ の小さな長方形に区切ります。1つの長方形の面積は $\Delta A = \Delta x\,\Delta y$ で、その中の電気量はほぼ $\sigma\,\Delta A$ です。これを全部足します。

$$
Q \approx \sum_{i,j} \sigma(x_i, y_j)\,\Delta x\,\Delta y \;\;\longrightarrow\;\; Q = \iint \sigma(x, y)\,dx\,dy
$$

区切りを細かくした極限が **2重積分** $\iint \cdots\,dx\,dy$ です。まず、区切って足す計算をそのままコードにして、区切りを細かくすると何が起こるかを見ましょう。

```python
sigma0 = 1.0e-6   # 面電荷密度の基準 [C/m^2]
a = 0.2           # 正方形の板の一辺 [m]

def sigma_plate(x, y):
    """場所ごとの面電荷密度 [C/m^2]：x が大きいほど濃い"""
    return sigma0 * (1 + x / a)

def charge_by_sum(n):
    """板を n × n の長方形に区切り、長方形の中心の密度 × 面積 を足した電気量 [C]"""
    dx = a / n
    centers = (np.arange(n) + 0.5) * dx                  # 各長方形の中心の座標 [m]
    X, Y = np.meshgrid(centers, centers)                 # 全部の長方形の中心の (x, y)
    return np.sum(sigma_plate(X, Y)) * dx * dx           # sum(σ ΔA)

for n in [1, 2, 4, 10, 100]:
    print(f"{n:>3} × {n:<3} に区切る：Q = {charge_by_sum(n):.6e} C")
```

この例では、$1 \times 1$（区切らない）のときから値が変わりません。$\sigma$ が $x$ の1次式なので、中心の値が長方形の中の平均とちょうど同じになり、区切る前から正確だからです。もう少し難しい密度では、区切りを細かくするほど正確な値に近づきます。この極限の値が、積分の値です。

### 逐次積分：1つずつ順に積分する

2重積分は、実際には1重の積分を2回、順にやって計算します。まず $y$ を固定して $x$ の線に沿って足し、できた結果を $y$ について足します。

$$
Q = \int_0^a\!\left(\int_0^a \sigma_0\Bigl(1 + \frac{x}{a}\Bigr)dx\right)dy
$$

内側が $\sigma_0(a + a/2) = \tfrac{3}{2}\sigma_0 a$、外側が $y$ について 0 から $a$ まで足して $\tfrac{3}{2}\sigma_0 a^2$ です。SymPy（式を記号のまま計算するライブラリ）と、SciPy の `dblquad`（2重積分を数値で行う関数）で確かめます。

```python
x, y, a_s, s0 = sp.symbols("x y a sigma0", positive=True)

# SymPy：内側 (x) → 外側 (y) の順に、記号のまま積分する
Q_sym = sp.integrate(sp.integrate(s0 * (1 + x / a_s), (x, 0, a_s)), (y, 0, a_s))
print("SymPy：Q =", Q_sym)

# SciPy の dblquad(f, x の下端, x の上端, y の下端, y の上端)
# f は f(y, x) の順に引数を取る（y が先、x があと）
# lambda y, x: 式 は、y と x を受け取って「式」の値を返す関数を、名前を付けずにその場で作る書き方
Q_num, err = dblquad(lambda y, x: sigma_plate(x, y), 0, a, 0, a)
print(f"dblquad：Q = {Q_num:.6e} C（手計算 3σ0 a²/2 = {1.5 * sigma0 * a**2:.6e} C）")
```

内側と外側の順番を入れ替えても、答えは同じです。

### 長方形でない範囲：積分の範囲が変わる

円い板のように、$x$ を決めたときの $y$ の範囲が $x$ によって変わる場合があります。半径 $R$ の円板（$x^2 + y^2 \le R^2$）なら、$x$ を決めると $y$ は $-\sqrt{R^2 - x^2}$ から $+\sqrt{R^2 - x^2}$ までです。そのとき、内側の積分の上端と下端は $x$ の関数になります。`dblquad` では、$y$ の下端と上端を $x$ の関数として渡します。例として、面密度が一様 $\sigma_0$ の円板の電気量が $\sigma_0 \pi R^2$（密度 × 面積）になることを確かめます。

```python
R = 0.1   # 円板の半径 [m]

Q_disk, err = dblquad(lambda y, x: sigma0,          # 被積分関数（足し合わせる関数）：密度（一様）
                      -R, R,                         # x の範囲
                      lambda x: -np.sqrt(R**2 - x**2),   # y の下端（x の関数）
                      lambda x:  np.sqrt(R**2 - x**2))   # y の上端（x の関数）
print(f"dblquad：Q = {Q_disk:.6e} C、密度 × 面積 = {sigma0 * np.pi * R**2:.6e} C")
```

上から4桁まで一致します。5桁目が少しずれるのは、円の端（$x = \pm R$）で $\sqrt{R^2 - x^2}$ が急に変わるため、数値の積分にわずかな誤差が出るからです（次の球でも同じです）。

### 立体で足す：3重積分

体積電荷密度 $\rho$ の塊は、$Q = \iiint \rho\,dx\,dy\,dz$（3重積分）で、1重積分を3回重ねて計算します。`tplquad` を使い、$f$ の引数は `f(z, y, x)` の順です。範囲は、$x$ の範囲、$y$ の範囲（$x$ の関数）、$z$ の範囲（$x, y$ の関数）の順に渡します。半径 $R$ の球（$x^2+y^2+z^2 \le R^2$）で、$\rho$ が一様なら $Q = \rho \cdot \tfrac{4}{3}\pi R^3$ になるはずです。

```python
rho0 = 1.0e-6   # 体積電荷密度 [C/m^3]（この節の例）

def sphere_limits(R):
    """半径 R の球を tplquad に渡すための、y と z の範囲（それぞれ x、(x, y) の関数）"""
    y_lo = lambda x: -np.sqrt(max(R**2 - x**2, 0.0))
    y_hi = lambda x:  np.sqrt(max(R**2 - x**2, 0.0))
    z_lo = lambda x, y: -np.sqrt(max(R**2 - x**2 - y**2, 0.0))
    z_hi = lambda x, y:  np.sqrt(max(R**2 - x**2 - y**2, 0.0))
    return y_lo, y_hi, z_lo, z_hi   # max(…, 0) は、丸め誤差で根号の中がわずかに負になるのを防ぐ

y_lo, y_hi, z_lo, z_hi = sphere_limits(R)
Q_ball, err = tplquad(lambda z, y, x: rho0, -R, R, y_lo, y_hi, z_lo, z_hi)
print(f"tplquad：Q = {Q_ball:.6e} C、密度 × 体積 = {rho0 * 4/3 * np.pi * R**3:.6e} C")
```

### やってみよう

密度の関数 `sigma_plate` の `return` の行を `return sigma0 * (1 + (x / a) ** 2)` に変えて（密度は $\sigma_0(1 + (x/a)^2)$ になります）、そのセルを実行し直し、$n = 1, 2, 4, 10, 100$ で電気量がどう変わるかを見ましょう。区切りを細かくすると、`dblquad` で求めた値（`dblquad` のセルも実行し直します）に近づくはずです（手計算では $\tfrac{4}{3}\sigma_0 a^2$。`dblquad` のセルに出る SymPy の式と「手計算」の数は、元の密度のままです）。

重積分の考え方は、これで十分です。電場でやることは、被積分関数が「密度 × 点電荷の電場の式」に変わるだけです。

## 細い棒が作る電場

長さ $L$、全電気量 $Q$ の細い棒が、一様に帯電しているとします。線電荷密度は $\lambda = Q/L$ です。棒を $x$ 軸上の $-L/2 \le x \le L/2$ に置き、棒の真ん中から垂直に距離 $d$ 離れた点 $P = (0, d)$ の電場を求めます。

位置 $x$ の長さ $dx$ の部分は、電気量 $dq = \lambda\,dx$ の点電荷です。そこから P へのベクトルは $(-x, d)$、距離は $R = \sqrt{x^2 + d^2}$ で（ここの $d$ は棒からの距離で、$dx$ の「$d$」とは別のものです）、電場の $x$ 成分は左右で打ち消し合い、$y$ 成分だけが残ります。$y$ 成分は、電場の大きさ $k\,dq/R^2$ に、向きの $y$ 成分 $d/R$ を掛けたもので、$d E_y = k\,dq\,\dfrac{d}{R^3}$ なので

$$
E_y = k\lambda \int_{-L/2}^{L/2} \frac{d}{(x^2 + d^2)^{3/2}}\,dx
$$

です。これは1重の積分です。まず、区切って足す計算を、区切りの数 $N$ を変えて見ます。

```python
def rod_field_by_sum(Q, L, d, n):
    """棒（真ん中を原点、x 軸上）を n 個に区切り、点 (0, d) の電場 (Ex, Ey) [N/C] を足し合わせで求める"""
    lam = Q / L                                   # 線電荷密度 [C/m]
    dx = L / n
    xs = -L / 2 + (np.arange(n) + 0.5) * dx       # 各部分の中心の位置 [m]
    dq = lam * dx                                 # 1つの部分の電気量 [C]
    rx, ry = 0 - xs, d - 0 * xs                   # 各部分から点 P へのベクトル
    r = np.hypot(rx, ry)                          # 距離 sqrt(rx² + ry²) [m]
    return np.sum(k * dq * rx / r**3), np.sum(k * dq * ry / r**3)

Q_rod, L_rod, d_rod = 1.0e-9, 0.20, 0.05   # 1 nC、長さ 20 cm、距離 5 cm
for n in [1, 2, 4, 10, 100, 1000]:
    Ex, Ey = rod_field_by_sum(Q_rod, L_rod, d_rod, n)
    print(f"n = {n:>4}：Ex = {Ex:+.3e} N/C、Ey = {Ey:.6e} N/C")
```

$n = 1$（棒を1個の点電荷とみなす）では2倍以上も大きくずれていますが、細かく区切るほど $E_y$ は一定の値に近づきます。$E_x$ はほぼ 0 です（左右で打ち消し合う）。この極限が積分の値です。

積分は、SymPy で記号のまま計算できます。

```python
xs_, d_, L_, lam_ = sp.symbols("x d L lambda", positive=True)
integral = sp.integrate(d_ / (xs_**2 + d_**2) ** sp.Rational(3, 2), (xs_, -L_ / 2, L_ / 2))
Ey_sym = sp.simplify(sp.Symbol("k") * lam_ * integral)
print("E_y =", Ey_sym)
```

結果は

$$
E_y = \frac{k\lambda L}{d\sqrt{d^2 + L^2/4}} = \frac{kQ}{d\sqrt{d^2 + L^2/4}}
$$

です（$\lambda L = Q$。SymPy の出力は $\dfrac{2kL\lambda}{d\sqrt{L^2 + 4d^2}}$ の形ですが、$\sqrt{L^2 + 4d^2} = 2\sqrt{d^2 + L^2/4}$ なので同じ式です）。単位は $kQ/d^2$ と同じ N/C で、次元が合っています。数値で比べましょう。また、近づいたとき・遠いときの形も見ます。

```python
def rod_Ey_exact(Q, L, d):
    """上の式：棒の垂直二等分線上、距離 d の電場 [N/C]"""
    return k * Q / (d * np.sqrt(d**2 + L**2 / 4))

print(f"足し合わせ（n=1000）：{rod_field_by_sum(Q_rod, L_rod, d_rod, 1000)[1]:.6e} N/C")
print(f"式：{rod_Ey_exact(Q_rod, L_rod, d_rod):.6e} N/C")

# 極限を見る：近く（d << L）では無限に長い棒の電場 2kλ/d、遠く（d >> L）では点電荷 kQ/d^2
lam_rod = Q_rod / L_rod
for d in [0.005, 0.05, 0.5, 5.0]:
    E = rod_Ey_exact(Q_rod, L_rod, d)
    print(f"d = {d:>5} m：E = {E:.3e} N/C、2kλ/d = {2 * k * lam_rod / d:.3e}、kQ/d² = {k * Q_rod / d**2:.3e}")
```

$d = 0.005\ \mathrm{m}$（棒の長さの 1/40）では、無限に長い棒の電場 $2k\lambda/d$ とほぼ一致し、$d = 5\ \mathrm{m}$ では点電荷の $kQ/d^2$ とほぼ一致します。式からも確かめられます。$d \ll L$ なら $\sqrt{d^2 + L^2/4} \approx L/2$ なので $E_y \approx 2kQ/(Ld) = 2k\lambda/d$、$d \gg L$ なら $\sqrt{d^2 + L^2/4} \approx d$ なので $E_y \approx kQ/d^2$ です。**近くでは広がりが見え、遠くでは点に見える**、という、この回を通して出てくる見方の最初の例です。距離の弱まり方も変わります。無限に長い棒の電場は距離の1乗に反比例（$1/d$）、点電荷は2乗に反比例（$1/d^2$）です。

### やってみよう

棒の長さを $L = 0.20\ \mathrm{m}$ から $0.40\ \mathrm{m}$ に変えて（電気量 $Q$ は同じ）、$d = 0.05\ \mathrm{m}$ での電場を求めましょう。長い棒の方が電場は強いでしょうか、弱いでしょうか。電荷が遠くへ散らばるので弱くなるはずですが、式に数を入れて確かめてください。

## 帯電した円板と長方形の板が作る電場

次は面に広がった電荷です。半径 $R$ の円板に、面密度 $\sigma$ で一様に電荷があるとします。円板の中心を通る垂直な軸（$z$ 軸）の上、中心から高さ $z$ の点 P の電場を求めます。円板の中心 $(0,0,0)$ から見て、板の小さな部分（位置 $(x, y, 0)$、面積 $dx\,dy$）の電気量は $dq = \sigma\,dx\,dy$ です。P へのベクトルは $(-x, -y, z)$、距離は $R_p = \sqrt{x^2 + y^2 + z^2}$ です。対称性から、$x$、$y$ 成分は打ち消し合い、$z$ 成分だけが残ります。

$$
E_z = k\sigma \iint_{\text{円板}} \frac{z}{(x^2 + y^2 + z^2)^{3/2}}\,dx\,dy
$$

2重積分です。範囲は円なので、前の節のように $y$ の範囲を $x$ の関数で渡します。

```python
def plate_Ez(sigma, z, x_range, y_limits):
    """面密度 sigma [C/m^2] の板（z=0 の面）の、中心の真上の高さ z [m] の電場の z 成分 [N/C]。
    x_range = (x の下端, 上端)、y_limits = (y の下端の関数, 上端の関数)"""
    f = lambda y, x: k * sigma * z / (x**2 + y**2 + z**2) ** 1.5   # 小さな部分が作る電場の z 成分
    val, err = dblquad(f, x_range[0], x_range[1], y_limits[0], y_limits[1])
    return val

def disk_Ez(sigma, R, z):
    """円板の軸上の電場の z 成分 [N/C]"""
    return plate_Ez(sigma, z, (-R, R),
                    (lambda x: -np.sqrt(R**2 - x**2), lambda x: np.sqrt(R**2 - x**2)))

R_disk, sigma_d = 0.10, 1.0e-6     # 半径 10 cm、面電荷密度 1 μC/m^2
for z in [0.001, 0.01, 0.1, 1.0]:
    print(f"z = {z:>5} m：E_z = {disk_Ez(sigma_d, R_disk, z):.4e} N/C")
```

この積分は、極座標という円に合った座標を使うと手計算できて（教材1 第17回「円や球に合った座標（極座標・円筒座標・球座標）」）、結果だけを書くと

$$
E_z = \frac{\sigma}{2\varepsilon_0}\left(1 - \frac{z}{\sqrt{z^2 + R^2}}\right)
$$

です。数値の結果と比べてみます。また、板のすぐ近く（$z \ll R$）と遠く（$z \gg R$）での値も見ます。

```python
def disk_Ez_formula(sigma, R, z):
    return sigma / (2 * eps0) * (1 - z / np.sqrt(z**2 + R**2))

for z in [0.001, 0.01, 0.1, 1.0, 10.0]:
    num = disk_Ez(sigma_d, R_disk, z)
    Q_d = sigma_d * np.pi * R_disk**2
    print(f"z = {z:>6} m：積分 {num:.4e}、式 {disk_Ez_formula(sigma_d, R_disk, z):.4e}、"
          f"σ/(2ε0) = {sigma_d / (2 * eps0):.4e}、kQ/z² = {k * Q_d / z**2:.4e} N/C")
```

$z = 0.001\ \mathrm{m}$（円板の半径の 1/100）では、電場は $\sigma/(2\varepsilon_0)$ にほぼ等しくなっています。これは、**面が無限に広いとみなせるときの電場**で、距離によらない一定の値です。単位は $\sigma/\varepsilon_0$ が $\mathrm{(C/m^2)/(F/m)} = \mathrm{C/(F\,m)} = \mathrm{V/m}$ で、電場の単位 N/C と同じです。$z = 10\ \mathrm{m}$ では $kQ/z^2$ とほぼ一致し、遠くから見れば点電荷です。式からも、$z \ll R$ なら $z/\sqrt{z^2+R^2} \to 0$ で $E_z \to \sigma/(2\varepsilon_0)$、$z \gg R$ なら $z/\sqrt{z^2 + R^2} = (1 + R^2/z^2)^{-1/2} \approx 1 - R^2/(2z^2)$（$s$ が小さいときの近似 $(1+s)^{-1/2} \approx 1 - s/2$）なので $E_z \approx \sigma\pi R^2/(4\pi\varepsilon_0 z^2) = kQ/z^2$ と読めます。

距離との関係を図にします。

```python
zs = np.logspace(-3, 1, 60)                                     # 高さ [m]、対数で等間隔
Ez_num = np.array([disk_Ez(sigma_d, R_disk, z) for z in zs])
Q_d = sigma_d * np.pi * R_disk**2

fig, ax = plt.subplots(figsize=(6, 4))
ax.loglog(zs, Ez_num, "o", ms=4, label="円板（積分）")
ax.loglog(zs, np.full_like(zs, sigma_d / (2 * eps0)), "--", label=r"無限に広い面 $\sigma/(2\varepsilon_0)$")
ax.loglog(zs, k * Q_d / zs**2, ":", label=r"点電荷 $kQ/z^2$")
ax.axvline(R_disk, color="gray", lw=0.8)
ax.set_xlabel("円板の中心からの高さ z [m]（灰色の線：円板の半径）")
ax.set_ylabel("電場の大きさ E [N/C]")
ax.legend()
plt.show()
```

半径（灰色の線）よりずっと近いところでは平らな値、遠いところでは右下がりの線（距離の2乗に反比例）にのります。同じ電荷でも、見る距離で電場の姿が変わります。

### 長方形の板

長方形の板でも、範囲が変わるだけで同じ関数 `plate_Ez` を使えます。$x$ の範囲が $\pm a/2$、$y$ の範囲が $\pm b/2$ で、上端・下端は $x$ によらない定数（定数を返す関数）です。この形は例題でも使います。

```python
a_rect, b_rect = 0.30, 0.20     # 板の大きさ [m]
Ez_rect = plate_Ez(1.0e-6, 0.01, (-a_rect / 2, a_rect / 2),
                   (lambda x: -b_rect / 2, lambda x: b_rect / 2))
print(f"長方形（30 cm × 20 cm）の中心の真上 1 cm：{Ez_rect:.4e} N/C、σ/(2ε0) = {1.0e-6 / (2 * eps0):.4e} N/C")
```

### やってみよう

`disk_Ez` の半径 `R_disk` を 0.10 m から 0.05 m に変えて、$z = 0.01\ \mathrm{m}$ での電場を求めましょう。$\sigma/(2\varepsilon_0)$ との差はどうなるでしょうか。半径が小さいと、同じ高さでも「無限に広い」とは言いにくくなるはずです。

## 一様に帯電した球が作る電場

最後は立体です。半径 $R$、体積電荷密度 $\rho$ で一様に帯電した球の、中心から距離 $z$ の点（$z$ 軸上）の電場を、3重積分で求めます。球の小さな部分（位置 $(x, y, z')$、体積 $dx\,dy\,dz'$）の電気量は $dq = \rho\,dx\,dy\,dz'$ で、P $= (0, 0, z)$ へのベクトルは $(-x, -y, z - z')$ です。対称性から $z$ 成分だけが残るので

$$
E_z = k\rho \iiint_{\text{球}} \frac{z - z'}{\bigl(x^2 + y^2 + (z - z')^2\bigr)^{3/2}}\,dx\,dy\,dz'
$$

です。`tplquad` で、まず球の外の点について計算します。

```python
def ball_Ez(rho, R, z):
    """半径 R の球（一様な体積密度 rho [C/m^3]）の、中心から軸上の距離 z [m] の電場の z 成分 [N/C]（z は球の外で使う）"""
    f = lambda zp, y, x: k * rho * (z - zp) / (x**2 + y**2 + (z - zp) ** 2) ** 1.5
    y_lo, y_hi, z_lo, z_hi = sphere_limits(R)
    val, err = tplquad(f, -R, R, y_lo, y_hi, z_lo, z_hi)
    return val

R_ball, rho_b = 0.10, 1.0e-6                           # 半径 10 cm、体積密度 1 μC/m^3
Q_b = rho_b * 4 / 3 * np.pi * R_ball**3                # 全電気量 [C]
for z in [0.12, 0.2, 0.5, 1.0]:
    print(f"z = {z} m：積分 {ball_Ez(rho_b, R_ball, z):.5e} N/C、点電荷 kQ/z² = {k * Q_b / z**2:.5e} N/C")
```

球の表面のすぐ外（$z = 0.12\ \mathrm{m}$）でも、積分の結果は点電荷の式 $kQ/z^2$ と一致します。**一様に帯電した球（球対称な電荷）は、球の外では、中心に全電荷 $Q$ を置いた点電荷と同じ電場を作ります**。球の大きさを無視してよいのは、遠いときだけでなく、表面のすぐ外でもです。これはニュートンが万有引力で示した性質と同じで、第5回「数学：面を貫く量を足す（流束と面積分）」と第6回「ガウスの法則」を使えば、積分を計算せずに示せます。この回では、数値の積分で確かめました。

一様でも球でもない塊の場合はどうでしょうか。それは例題4で見ます。

## 実例：こすった下敷きの電場

こすって帯電させたプラスチックの下敷き（30 cm × 20 cm）が、板の真ん中の真上 1 cm と 1 m で作る電場を見積もってみましょう。面電荷密度は測らないと分からないので、$\sigma = 1.0 \times 10^{-6}\ \mathrm{C/m^2}$ と仮定します（無限に広い面の電場 $\sigma/(2\varepsilon_0)$ が、空気の絶縁がやぶれる目安の約 $3 \times 10^{6}\ \mathrm{N/C}$ になる面密度 $2\varepsilon_0 \times 3 \times 10^{6} \approx 5 \times 10^{-5}\ \mathrm{C/m^2}$ よりずっと小さい値です。この値は仮定で、実際の下敷きの値は測ったものではありません）。

```python
sigma_s = 1.0e-6                         # 仮定した面電荷密度 [C/m^2]
Q_s = sigma_s * a_rect * b_rect          # 板の全電気量 [C]
print(f"全電気量 Q = {Q_s:.2e} C")
for z in [0.01, 0.1, 1.0]:
    E_rect = plate_Ez(sigma_s, z, (-a_rect / 2, a_rect / 2), (lambda x: -b_rect / 2, lambda x: b_rect / 2))
    print(f"z = {z:>4} m：積分 {E_rect:.3e} N/C、無限に広い面 {sigma_s / (2 * eps0):.3e}、点電荷 {k * Q_s / z**2:.3e}")
```

1 cm では無限に広い面の電場（$5.6 \times 10^{4}\ \mathrm{N/C}$）に近く、1 m では点電荷の電場にほぼ等しくなっています。紙片や髪の毛を引きつけるのは、このような板の近くの電場です。1 cm の距離では約 $5.2 \times 10^{4}\ \mathrm{N/C}$ あり、第3回「電場：電荷のまわりの空間に力の場がある」で見た空気の絶縁がやぶれる目安（約 $3 \times 10^{6}\ \mathrm{N/C}$）の数十分の1です。距離が 1 m になると約 $5 \times 10^{2}\ \mathrm{N/C}$ まで弱まります（板に近いほど強く、遠ざかるとすぐに弱まります）。

## 例題

### 例題1

面電荷密度が $\sigma(x, y) = \sigma_0\,(1 + x/a)$、$\sigma_0 = 2.0 \times 10^{-6}\ \mathrm{C/m^2}$、一辺 $a = 0.30\ \mathrm{m}$ の正方形の板（$0 \le x \le a$、$0 \le y \le a$）の全電気量 [C] を、`dblquad` で求めましょう。同じ $\sigma_0$、同じ板で、密度を $\sigma_0\,(1 + x/a)$ の代わりに $y$ に比例して濃くなる $\sigma_0\,(y/a)$ にすると、全電気量はいくらになるでしょうか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。`dblquad` に渡す関数の引数の順番（y と x のどちらが先か）と、積分の範囲の書き方を確認したいです」

### 例題2

電気量 $Q = 5.0\ \mathrm{nC}$、長さ $L = 0.40\ \mathrm{m}$ の一様に帯電した細い棒があります。棒の真ん中から垂直に $d = 0.10\ \mathrm{m}$ の点の電場の大きさを、(1) 棒を $n = 1000$ 個に区切って足す方法（`rod_field_by_sum`）と、(2) 式 `rod_Ey_exact` で求め、比べてください。(3) 同じ点で、棒を点電荷とみなした $kQ/d^2$ との違いは何 % でしょうか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。点電荷とみなした値と、棒の電場の違いを、パーセントで出すにはどう計算すればよいか教えてください」

### 例題3

棒を、$x$ 軸上の $0 \le x \le L$（端を原点に）に置きます。$Q = 5.0\ \mathrm{nC}$、$L = 0.40\ \mathrm{m}$ で、点 $(0, d)$、$d = 0.10\ \mathrm{m}$（棒の左端の真上）の電場の $x$ 成分と $y$ 成分を求めましょう。`quad`（1重積分の関数）で $E_x$、$E_y$ をそれぞれ積分し、区切って足す計算でも確かめてください。$E_x$ は 0 になるでしょうか。0 にならないなら、その符号が何を意味するかも考えましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。棒の左端の真上の点では、左右の対称性がくずれることで、電場の x 成分がどう変わるかを考えるヒントがほしいです」

### 例題4

一辺 $0.20\ \mathrm{m}$ の立方体が、体積電荷密度 $\rho = 1.0 \times 10^{-6}\ \mathrm{C/m^3}$ で一様に帯電しています（$-0.1 \le x, y, z \le 0.1\ \mathrm{m}$）。立方体の中心から $z$ 軸上の距離 $z = 0.15\ \mathrm{m}$ と $1.0\ \mathrm{m}$ での電場の $z$ 成分を `tplquad` で求め、全電気量 $Q$ を中心に置いた点電荷の $kQ/z^2$ と比べてください。球のとき（`ball_Ez`）とは違う結果になるでしょうか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。立方体の範囲を tplquad に渡すとき、x、y、z の範囲の書き方（定数の範囲も関数で渡すのか）を確認したいです」

## この回のポイント

- 広がった電荷は、小さな部分 $dq$（$= \lambda\,dx$、$\sigma\,dA$、$\rho\,dV$）の点電荷の集まりと見て、電場を $\int k\,dq\,\hat R/R^2$ の足し合わせで求める。足し合わせは、棒なら1重、板なら2重、塊なら3重の積分で、1重ずつ順に計算する
- 重積分は SciPy の `quad`・`dblquad`・`tplquad` で数値に求められる。引数の順番（`dblquad` は `f(y, x)`、`tplquad` は `f(z, y, x)`）と、範囲が変わる場合に範囲を関数で渡すことに気をつける
- 近くでは広がった形が見え（棒の近くは $2k\lambda/d$、板の近くは $\sigma/(2\varepsilon_0)$）、遠くでは全電荷 $Q$ の点電荷（$kQ/r^2$）に見える。一様な球は、外では中心の点電荷と同じ電場を作る

## 解答

### 例題1の解答

```python
sigma0_1, a1 = 2.0e-6, 0.30
Q_x, _ = dblquad(lambda y, x: sigma0_1 * (1 + x / a1), 0, a1, 0, a1)
Q_y, _ = dblquad(lambda y, x: sigma0_1 * (y / a1), 0, a1, 0, a1)
print(f"σ0(1 + x/a)：Q = {Q_x:.4e} C（手計算 1.5 σ0 a² = {1.5 * sigma0_1 * a1**2:.4e} C）")
print(f"σ0 (y/a)：Q = {Q_y:.4e} C（手計算 0.5 σ0 a² = {0.5 * sigma0_1 * a1**2:.4e} C）")
```

$\sigma_0(1 + x/a)$ では $Q = \tfrac{3}{2}\sigma_0 a^2 = 2.7 \times 10^{-7}\ \mathrm{C}$、$\sigma_0\,y/a$ では $Q = \tfrac{1}{2}\sigma_0 a^2 = 9.0 \times 10^{-8}\ \mathrm{C}$ です。前者は一様な板（$\sigma_0 a^2$）より濃い側が足されて 1.5 倍に、後者は 0 から $\sigma_0$ まで増えるだけなので平均が $\sigma_0/2$ で 0.5 倍です。

### 例題2の解答

```python
Q2, L2, d2 = 5.0e-9, 0.40, 0.10
E_sum = rod_field_by_sum(Q2, L2, d2, 1000)[1]
E_exact = rod_Ey_exact(Q2, L2, d2)
E_point = k * Q2 / d2**2
print(f"足し合わせ：{E_sum:.5e} N/C、式：{E_exact:.5e} N/C")
print(f"点電荷とみなした値：{E_point:.5e} N/C、棒の電場との違い：{(E_point - E_exact) / E_exact * 100:.1f} %")
```

足し合わせと式は、有効数字5桁でほぼ一致します（約 $2.0 \times 10^{3}\ \mathrm{N/C}$）。点電荷とみなすと約 $4.5 \times 10^{3}\ \mathrm{N/C}$ で、棒の電場の2倍以上（約 124 % 大きい）になります。$d = 0.10\ \mathrm{m}$ は棒の長さ（0.40 m）の 1/4 しかないので、点とはみなせません。

### 例題3の解答

```python
Q3, L3, d3 = 5.0e-9, 0.40, 0.10
lam3 = Q3 / L3
# 点 (0, d)、棒の部分は (s, 0)（0 ≤ s ≤ L）。P へのベクトルは (-s, d)、距離は sqrt(s² + d²)
Ex3, _ = quad(lambda s: k * lam3 * (-s) / (s**2 + d3**2) ** 1.5, 0, L3)
Ey3, _ = quad(lambda s: k * lam3 * d3 / (s**2 + d3**2) ** 1.5, 0, L3)
print(f"E_x = {Ex3:.4e} N/C、E_y = {Ey3:.4e} N/C")

# 確かめ：棒を n 個に区切って足し合わせる
n = 1000
dx = L3 / n
s_c = (np.arange(n) + 0.5) * dx
r_c = np.hypot(-s_c, d3)
print(f"足し合わせ：E_x = {np.sum(k * lam3 * dx * (-s_c) / r_c**3):.4e}、E_y = {np.sum(k * lam3 * dx * d3 / r_c**3):.4e}")
```

$E_x \approx -8.5 \times 10^{2}\ \mathrm{N/C}$、$E_y \approx 1.1 \times 10^{3}\ \mathrm{N/C}$ です。$E_x$ が負なのは、棒が点 P の右側にだけあり、正の電荷が P を $-x$ 向き（棒から遠ざかる向き）に押すからです。真ん中の真上では打ち消し合って 0 でしたが、端の真上では片側にしか電荷がないので、$x$ 成分が残ります。

### 例題4の解答

```python
rho4, h = 1.0e-6, 0.10        # 密度 [C/m^3]、立方体の一辺の半分 [m]
Q4 = rho4 * (2 * h) ** 3      # 全電気量 [C]

def cube_Ez(z):
    f = lambda zp, y, x: k * rho4 * (z - zp) / (x**2 + y**2 + (z - zp) ** 2) ** 1.5
    val, _ = tplquad(f, -h, h, lambda x: -h, lambda x: h, lambda x, y: -h, lambda x, y: h)
    return val

for z in [0.15, 1.0]:
    E_c, E_p = cube_Ez(z), k * Q4 / z**2
    print(f"z = {z} m：積分 {E_c:.5e} N/C、点電荷 {E_p:.5e} N/C、違い {(E_c - E_p) / E_p * 100:+.2f} %")
```

$z = 0.15\ \mathrm{m}$（立方体の表面から 5 cm）では点電荷の値より約 14 % 小さく、$z = 1.0\ \mathrm{m}$ ではほぼ一致します（違いは 0.1 % 未満）。球のときは表面のすぐ外でも完全に一致しましたが、立方体のような球対称でない形では、近くで一致しません。球対称という形の良さが効いていました。遠くでは、どんな形でも全電荷の点電荷に近づきます。

次の回：第5回「数学：面を貫く量を足す（流束と面積分）」
