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

# 教材4「電磁気学」第1部 第13回　電流が作る磁場（ビオ・サバールの法則）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/4_electromagnetism/part1/13_biot_savart.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

## この回でできるようになること

- 電流の小さな一片が作る磁場を表すビオ・サバールの法則 $d\vec B=\dfrac{\mu_0}{4\pi}\dfrac{I\,d\vec l\times\hat r}{r^2}$ を、クーロンの法則と並べて読み、外積で向きを決められる
- 電流の道すじを小さな線分に分けて足し合わせる関数を作り、まっすぐな導線と円形コイルの磁場を、公式（積分と SymPy で出したもの）と照らして確かめられる
- 2本の平行な電流の間にはたらく力（同じ向きなら引き合う）を、第11回の $\vec F=I\vec L\times\vec B$ から求められる
- 家の電線のまわりの磁場や電磁石の磁場の大きさを、地磁気と比べて見積もれる

## 先に済ませておく回

第2回「電荷とクーロンの法則」（比べるために使います）、第11回「磁場と、動く電荷が受ける力（ローレンツ力）」（$\vec F=I\vec L\times\vec B$ と外積の右手の決まり）。積分は教材1 第4回「積分の復習：少しずつ足し合わせる」で習いますが、この回の中でも使い方を確かめます。

```python
# 先頭のセル：グラフで日本語を使うための準備
!pip install -q matplotlib-fontja
```

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib_fontja  # 日本語をグラフに出すため
import sympy as sp
import scipy.constants as const

mu0 = const.mu_0   # 真空の透磁率 [T m/A]（scipy.constants の値）
print(f"mu0 = {mu0:.10e} T m/A")
print(f"4π × 10^-7 = {4e-7 * np.pi:.10e}  （ほとんど同じ）")
```

## エルステッドの実験：電流のそばで方位磁針が振れる

第11回「磁場と、動く電荷が受ける力（ローレンツ力）」では、磁石が磁場を作り、その磁場の中で電荷や電流が力を受けることを見ました。では、磁場を作るのは磁石だけでしょうか。

1820年、デンマークのエルステッドは、電池につないだ導線のそばに方位磁針を置くと、針が振れることに気づきました。導線に電流を流すと、導線のまわりの空間にも磁場ができるのです。電流の磁場が地磁気より十分強ければ、針は、導線を中心にした円の接線の向きに向きます。電流を逆向きに流すと、針の振れも逆になります。電気と磁気がつながっていることを示した、最初の実験として知られています。

この回では、「電流が、まわりの空間にどんな磁場を作るか」を式にします。電荷が電場を作る式（クーロンの法則）の、磁場の版です。

## ビオ・サバールの法則：電流の一片が作る磁場

導線の道すじを、とても短い線分に分けます。1つの線分を、電流の向きに向いた短いベクトル $d\vec l$（長さ $dl$）で表します。この線分を電流 $I$ が流れているとき、線分から位置ベクトル $\vec r$（大きさ $r$、向きの単位ベクトル $\hat r=\vec r/r$）だけ離れた点に、この一片が作る磁場は

$$d\vec B=\frac{\mu_0}{4\pi}\,\frac{I\,d\vec l\times\hat r}{r^2}$$

です。これを**ビオ・サバールの法則**といいます。$\mu_0$ は**真空の透磁率**という定数で、単位は $\mathrm{T\cdot m/A}$ です。2019年のSI（国際単位系）の改定までは、ちょうど $4\pi\times10^{-7}\ \mathrm{T\cdot m/A}$ と決められていました。改定の後は、測定で決まる値になりましたが、上のコードのとおり、$4\pi\times10^{-7}$ との差は $10^{-10}$ 程度の割合（scipy.constants の値で約 $1.3\times10^{-10}$）で、ほとんど同じ値です。

第2回「電荷とクーロンの法則」の式と並べてみましょう。

| | 電荷の作る電場（点電荷） | 電流の作る磁場（電流の一片） |
|---|---|---|
| 式 | $\vec E=\dfrac{1}{4\pi\varepsilon_0}\dfrac{q\,\hat r}{r^2}$ | $d\vec B=\dfrac{\mu_0}{4\pi}\dfrac{I\,d\vec l\times\hat r}{r^2}$ |
| 距離との関係 | $1/r^2$ で弱まる | $1/r^2$ で弱まる |
| 向き | $\hat r$ の向き（源から離れる向き） | $d\vec l$ と $\hat r$ の**両方に垂直**（外積） |
| 源 | 電荷（スカラー） | 電流の一片（向きを持つ） |
| 定数 | $1/(4\pi\varepsilon_0)$ | $\mu_0/(4\pi)$ |

似ているところは、距離の2乗に反比例すること、小さな源の作る場を足し合わせて全体の場を求めること（重ね合わせ）です。ちがうところは、向きです。電場は源から放射状に向きますが、磁場は電流の向きと源からの方向の両方に垂直で、電流のまわりをぐるりと回る向きになります。また、電荷は1つだけ取り出せますが、電流の一片だけを取り出すことはできません。電流は途切れずに流れる（閉じた回路になる）ので、実際に測れるのは、一片の磁場を回路全体で足し合わせたものです。この式は、電流の大きさが時間で変わらない場合（定常電流）に成り立つ式です。

単位をそろえて確かめます。$\mu_0\,[\mathrm{T\cdot m/A}]\times I\,[\mathrm{A}]\times dl\,[\mathrm{m}]/r^2\,[\mathrm{m^2}]=\mathrm{T}$ で、磁場の単位になります。

ところで、$\varepsilon_0\mu_0$ はどんな量でしょうか。確かめると、光の速さと関係します。

```python
print("1/sqrt(eps0 mu0) =", 1 / np.sqrt(const.epsilon_0 * mu0), "m/s")
print("光の速さ c       =", const.c, "m/s")
```

電場の式の定数と磁場の式の定数を掛けると、光の速さの2乗の逆数になります。電気と磁気の定数が光とつながる理由は、第2部の第22回「電磁波が生まれる：方程式から波動方程式を出す」で分かります（いまは「そうなっている」とだけ覚えておけば十分です）。

### 外積で向きを決める

向きを、1つの例で確かめます。$z$ 軸に沿って $+z$ 向きに電流が流れているとします。電流の一片が原点にあり、$d\vec l=dl\,\hat z$ です。$+x$ 軸上の点 $(d,0,0)$ では、$\vec r=d\,\hat x$ なので、$d\vec l\times\hat r\propto\hat z\times\hat x=\hat y$ です。

```python
dl = np.array([0.0, 0.0, 1.0])     # 電流の向き (+z)
rhat = np.array([1.0, 0.0, 0.0])   # 電流の一片から見た点の向き (+x)
print("dl × r̂ =", np.cross(dl, rhat))                      # +y
print("反対側 (-x) では:", np.cross(dl, -rhat))              # -y
print("y 軸上の点 (+y) では:", np.cross(dl, np.array([0.0, 1.0, 0.0])))   # -x
```

磁場は、$+x$ では $+y$ 向き、$+y$ では $-x$ 向き、$-x$ では $-y$ 向きです。$z$ 軸のまわりを、上から見て反時計回りに回っています。右手の親指を電流の向き（$+z$）に向けると、ほかの4本の指が曲がる向きが磁場の向きです（**右ねじの向き**）。右ねじを電流の向きに進めるとき、ねじを回す向きが磁場の向き、と覚えることもできます。

## まっすぐな長い導線の磁場

ビオ・サバールの法則を使う最初の例として、$z$ 軸に沿ったまっすぐな導線（電流 $I$、$+z$ 向き）が、軸から距離 $d$ の点に作る磁場を、積分で求めましょう。

導線の位置 $z$ にある一片 $d\vec l=dz\,\hat z$ から、点 $(d,0,0)$ へのベクトルは $\vec r=(d,0,-z)$ で、$r=\sqrt{d^2+z^2}$ です。外積は

$$d\vec l\times\vec r=dz\,\hat z\times(d\,\hat x-z\,\hat z)=d\,dz\ \hat y$$

（$\hat z\times\hat z=0$）です。$d\vec B=\dfrac{\mu_0}{4\pi}\dfrac{I\,d\vec l\times\vec r}{r^3}$ に入れると（$\hat r/r^2=\vec r/r^3$ です）

$$dB_y=\frac{\mu_0 I}{4\pi}\,\frac{d\,dz}{(d^2+z^2)^{3/2}}$$

向きは、どの一片でも $+y$ 向きにそろうので、大きさをそのまま足せば全体の磁場になります。導線が非常に長い（$-\infty$ から $\infty$）とすると、$z$ について積分して

$$B=\frac{\mu_0 I}{4\pi}\int_{-\infty}^{\infty}\frac{d\,dz}{(d^2+z^2)^{3/2}}$$

です。高校の数学（置換積分）では、$z=d\tan\theta$ と置きます。$dz=\dfrac{d}{\cos^2\theta}\,d\theta$、$(d^2+z^2)^{3/2}=\dfrac{d^3}{\cos^3\theta}$ なので、積分の中身は $\dfrac{\cos\theta}{d}\,d\theta$ になり、$z$ が $-\infty$ から $\infty$ まで動くとき $\theta$ は $-\pi/2$ から $\pi/2$ まで動くので、$\dfrac1d\bigl[\sin\theta\bigr]_{-\pi/2}^{\pi/2}=\dfrac2d$ です。SymPy で確かめましょう。

```python
z, d, I_s, mu = sp.symbols("z d I mu_0", positive=True)
z = sp.symbols("z", real=True)

integral = sp.integrate(d / (d**2 + z**2) ** sp.Rational(3, 2), (z, -sp.oo, sp.oo))
print("積分 =", integral)

B_line = mu * I_s / (4 * sp.pi) * integral
print("B =", sp.simplify(B_line))

# 長さ 2a の有限の導線（中央の真横）も出しておく
a = sp.symbols("a", positive=True)
integral_finite = sp.integrate(d / (d**2 + z**2) ** sp.Rational(3, 2), (z, -a, a))
print("有限の長さ 2a の場合の積分 =", sp.simplify(integral_finite))
```

積分は $2/d$ で、

$$B=\frac{\mu_0 I}{2\pi d}$$

です。無限に長い直線電流の磁場は、距離 $d$ に反比例して弱まり、向きは電流のまわりの右ねじの向きです。有限の長さ $2a$ の導線の中央の真横では、積分が $\dfrac{2a}{d\sqrt{a^2+d^2}}$ になり、$a\gg d$（導線が距離に比べて十分長い）のとき $2/d$ に近づきます。

大きさの見当をつけます。$1\ \mathrm{A}$ の電流から $1\ \mathrm{m}$ 離れた点では、$B=\mu_0\times1/(2\pi\times1)=2\times10^{-7}\ \mathrm{T}$ です。地磁気（約 $50\ \mu\mathrm{T}$）の $1/250$ で、とても小さな磁場です。

### 小さな線分に分けて、コンピュータで足す

積分で書ける形にならない道すじでも、道すじを短い線分に分けて、1つ1つの寄与を足せば、磁場の数値が求まります。これは、第4回「広がった電荷が作る電場（数学：面や立体で足し合わせる（重積分））」で、電荷を小さく分けて足したのと同じ考え方です。

道すじを、頂点の並び（$N+1$ 個の点）で表します。隣り合う頂点の間が1つの線分で、その真ん中の点を代表点にします。線分のベクトル $d\vec l$、代表点から観測点へのベクトル $\vec r$ を使って、$d\vec B=\dfrac{\mu_0 I}{4\pi}\dfrac{d\vec l\times\vec r}{r^3}$ を全部足す関数を作ります。

```python
def biot_savart(path, current, points):
    """道すじ path（頂点の並び、形 (N+1, 3)、単位 m）を流れる電流 current [A] が、
    観測点 points（形 (M, 3) または (3,)、単位 m）に作る磁場 [T] を、線分に分けて足して返す"""
    path = np.asarray(path, dtype=float)
    pts = np.atleast_2d(np.asarray(points, dtype=float))
    dl = path[1:] - path[:-1]                       # 線分のベクトル (N, 3)
    mid = 0.5 * (path[1:] + path[:-1])              # 線分の真ん中 (N, 3)
    r = pts[:, None, :] - mid[None, :, :]           # 線分から観測点へ (M, N, 3)
    r_norm = np.linalg.norm(r, axis=2)              # (M, N)
    dB = np.cross(dl[None, :, :], r) / r_norm[:, :, None] ** 3
    B = mu0 * current / (4 * np.pi) * dB.sum(axis=1)
    return B[0] if np.ndim(points) == 1 else B

# 試し：z 軸に沿った長さ 200 m の導線（-100 m から +100 m）に 1 A を流して、1 m 離れた点で
N = 20000
path_line = np.column_stack([np.zeros(N + 1), np.zeros(N + 1), np.linspace(-100, 100, N + 1)])
B_num = biot_savart(path_line, 1.0, [1.0, 0.0, 0.0])
print("数値で足した B =", B_num, "T")
print("公式 μ0 I/(2π d) =", mu0 * 1.0 / (2 * np.pi * 1.0), "T")
```

$y$ 成分が公式の値にほとんど一致し、ほかの成分はほぼ $0$ です（向きは $+y$）。導線は有限の長さ（$200\ \mathrm{m}$）ですが、$1\ \mathrm{m}$ 離れた点から見れば、無限に長いのと変わりません。

線分の数を変えると、答えがどう変わるかを見ましょう。

```python
for N in [10, 100, 1000, 10000]:
    path = np.column_stack([np.zeros(N + 1), np.zeros(N + 1), np.linspace(-100, 100, N + 1)])
    B_y = biot_savart(path, 1.0, [1.0, 0.0, 0.0])[1]
    exact = mu0 / (2 * np.pi)
    print(f"N = {N:>6}  B_y = {B_y:.6e} T   公式との相対的なずれ = {abs(B_y - exact) / exact:.2e}")
```

$N=10$ では線分1本が $20\ \mathrm{m}$ にもなり、$1\ \mathrm{m}$ 離れた点から見て粗すぎるので、ずれが大きく出ます。$N$ を増やすとずれは小さくなります。ずれの大きさを決めているのは、観測点のすぐそばの線分の長さと、観測点までの距離の比です。$N=1000$ から先でずれが $5\times10^{-5}$ で止まるのは、線分の粗さではなく、導線の長さが有限（$200\ \mathrm{m}$）だからです。上の有限の長さの式で $a=100\ \mathrm{m}$、$d=1\ \mathrm{m}$ とすると、無限に長い場合の $1/\sqrt{1+(d/a)^2}\approx1-5\times10^{-5}$ 倍になり、このずれと合います。

距離ごとの磁場を、公式と比べて描きます。

```python
N = 4000
path = np.column_stack([np.zeros(N + 1), np.zeros(N + 1), np.linspace(-200, 200, N + 1)])
dist = np.logspace(-2, 1, 25)                                  # 0.01 m 〜 10 m
points = np.column_stack([dist, np.zeros_like(dist), np.zeros_like(dist)])
B_sum = biot_savart(path, 1.0, points)[:, 1]

plt.figure(figsize=(5.5, 4))
plt.loglog(dist, mu0 / (2 * np.pi * dist), "-", label="公式 $\\mu_0 I/(2\\pi d)$")
plt.loglog(dist, B_sum, "o", markersize=4, label="線分に分けて足した値")
plt.xlabel("導線からの距離 d [m]")
plt.ylabel("磁場の大きさ B [T]（I = 1 A）")
plt.legend()
plt.grid(True, which="both", alpha=0.3)
plt.show()
```

両対数のグラフで傾き $-1$ の直線になり、$B\propto 1/d$ を確かめられます。ただし、線分1本の長さ（ここでは $400\ \mathrm{m}/4000=0.1\ \mathrm{m}$）より近い所では、点が公式の線より下に大きくずれます（$0.01\ \mathrm{m}$ では公式の 1 割にも届きません）。観測点から見て、線分が粗すぎるためです。

### やってみよう

- `N` や導線の長さ（`-200, 200`）を変えて、点が公式の線からずれる範囲がどう変わるか見てみましょう
- 電流の向きを逆にする（頂点の並びを逆順にする）と、磁場の向きはどうなりますか。`biot_savart(path_line[::-1], 1.0, [1.0, 0.0, 0.0])` の値を表示して、上の `B_num` と比べましょう（`[::-1]` は並びを逆順にする書き方です。両対数のグラフは負の値を描けないので、グラフではなく数値で見ます）

## 円形コイルの磁場

次に、半径 $R$ の円形の導線（円形コイル）に電流 $I$ が流れているとき、円の中心を通る軸（$z$ 軸、円は $xy$ 平面にあり、電流は上から見て反時計回り）の上の磁場を求めます。

円周上の角度 $\varphi$ の点が $\vec R=(R\cos\varphi,R\sin\varphi,0)$ で、一片は $d\vec l=R\,d\varphi\,(-\sin\varphi,\cos\varphi,0)$ です。軸上の点 $(0,0,z)$ へのベクトルは $\vec r=(-R\cos\varphi,\ -R\sin\varphi,\ z)$ で、$r=\sqrt{R^2+z^2}$ です。外積の $z$ 成分は

$$(d\vec l\times\vec r)_z=dl_xr_y-dl_yr_x=R\,d\varphi\,[(-\sin\varphi)(-R\sin\varphi)-\cos\varphi\,(-R\cos\varphi)]=R^2\,d\varphi$$

です。軸に垂直な成分は、円の反対側の一片の寄与と打ち消し合って、全部足すと $0$ になります（対称性）。$z$ 成分だけを $0$ から $2\pi$ まで足して、SymPy で確かめましょう。

```python
phi, R, zz = sp.symbols("phi R z", positive=True)
Bz_integrand = mu * I_s / (4 * sp.pi) * R**2 / (R**2 + zz**2) ** sp.Rational(3, 2)   # φ によらない
Bz_axis = sp.integrate(Bz_integrand, (phi, 0, 2 * sp.pi))
print("軸上の B_z =", sp.simplify(Bz_axis))
print("中心 (z=0) の B_z =", sp.simplify(Bz_axis.subs(zz, 0)))
```

結果は

$$B_z(z)=\frac{\mu_0 I R^2}{2\,(R^2+z^2)^{3/2}},\qquad\text{中心では}\quad B=\frac{\mu_0 I}{2R}$$

です。$N$ 回巻いたコイルなら、電流が $N$ 倍になるので、磁場も $N$ 倍です。

向きは、電流が上から見て反時計回りなら $+z$ 向きです。右手の4本の指を電流の向きに曲げると、親指が磁場の向きを指します。直線電流のときの「親指が電流」の右手とは、親指の役がちがうので注意してください（直線電流は、親指が電流で、指の曲がりが磁場。コイルは、指の曲がりが電流で、親指が磁場）。

線分に分けて足した値と比べます。

```python
Rc = 0.05      # コイルの半径 [m]
Ic = 1.0       # 電流 [A]
M = 2000
phis = np.linspace(0, 2 * np.pi, M + 1)
path_ring = np.column_stack([Rc * np.cos(phis), Rc * np.sin(phis), np.zeros(M + 1)])   # 反時計回り

zs = np.linspace(-0.15, 0.15, 61)
B_ring = biot_savart(path_ring, Ic, np.column_stack([np.zeros_like(zs), np.zeros_like(zs), zs]))
B_formula = mu0 * Ic * Rc**2 / (2 * (Rc**2 + zs**2) ** 1.5)

print(f"中心の磁場：数値 {B_ring[30, 2]:.4e} T，公式 μ0 I/(2R) = {mu0 * Ic / (2 * Rc):.4e} T")
print("軸に垂直な成分の最大値 =", np.abs(B_ring[:, :2]).max(), "T（ほぼ 0）")

plt.figure(figsize=(5.5, 4))
plt.plot(zs * 100, B_formula * 1e6, "-", label="公式")
plt.plot(zs * 100, B_ring[:, 2] * 1e6, "o", markersize=3, label="線分に分けて足した値")
plt.xlabel("軸上の位置 z [cm]")
plt.ylabel("磁場 $B_z$ [μT]")
plt.title("半径 5 cm、電流 1 A の円形コイルの軸上の磁場")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()
```

中心が最も強く、$|z|$ が $R$ くらいになると、中心の約 $0.35$ 倍（$2^{-3/2}$）に弱まります。数値は公式と一致しています。大きさの見当は、$R=5\ \mathrm{cm}$、$I=1\ \mathrm{A}$ で、中心の磁場 $\mu_0I/(2R)\approx12.6\ \mu\mathrm{T}$（地磁気の約 $1/4$）です。巻き数を 100 にすれば約 $1.3\ \mathrm{mT}$ で、冷蔵庫の磁石（数 mT）に少し届かないくらいの大きさになります。

コイルのまわりの磁場全体の向きを、断面（$xz$ 平面）の絵にしてみましょう。コイルは $x=\pm1$（紙面を貫く点）の位置にあります。

```python
R1 = 1.0
phis = np.linspace(0, 2 * np.pi, 801)
ring1 = np.column_stack([R1 * np.cos(phis), R1 * np.sin(phis), np.zeros(801)])

xs = np.linspace(-2.5, 2.5, 40)      # 40 点にして、コイル上の点をわざと外す
zs2 = np.linspace(-2.5, 2.5, 40)
Xg, Zg = np.meshgrid(xs, zs2)
grid = np.column_stack([Xg.ravel(), np.zeros(Xg.size), Zg.ravel()])
Bg = biot_savart(ring1, 1.0, grid)
Bx = Bg[:, 0].reshape(Xg.shape)
Bzg = Bg[:, 2].reshape(Xg.shape)

fig, ax = plt.subplots(figsize=(5.5, 5.5))
ax.streamplot(Xg, Zg, Bx, Bzg, color="tab:blue", density=1.5, linewidth=0.8)
ax.plot([-R1, R1], [0, 0], "o", color="tab:red", markersize=7)     # コイルの断面
ax.set_xlabel("x（コイルの半径を 1 とした長さ）")
ax.set_ylabel("z（同上）")
ax.set_title("円形コイルのまわりの磁場の向き（xz 平面）")
ax.set_aspect("equal")
plt.show()
```

磁場の線は、コイルの中を通って（上向きに）、外側で回りこんで戻る、ひと続きの輪になっています。始まりも終わりもないことは、第11回の棒磁石の絵と同じです。

## 小さな円形電流は、小さな棒磁石と同じ形の磁場を作る

第11回「磁場と、動く電荷が受ける力（ローレンツ力）」では、棒磁石をとても小さな磁石（磁気双極子）とみなしたときの、遠くの磁場の形

$$B_x\propto\frac{3xz}{r^5},\qquad B_z\propto\frac{2z^2-x^2}{r^5}$$

を、導かずに使いました。小さな円形電流の遠くの磁場が、この形になることを数値で確かめます。

円形電流の**磁気モーメント**を $\vec m=I\,S\,\hat n$（$S$ は円の面積、$\hat n$ は電流に右ねじの向きの法線）と決めます。遠く（$r\gg R$）の磁場が

$$\vec B=\frac{\mu_0}{4\pi}\,\frac{3(\vec m\cdot\hat r)\hat r-\vec m}{r^3}$$

になることが知られています。これは、第3回「電場：電荷のまわりの空間に力の場がある」で見た電気双極子の遠くの電場と同じ形です（軸の上で $1/r^3$ の2倍、真横で向きが逆の $1/r^3$）。軸上（$\hat r\parallel\vec m$）では $B=\mu_0 m/(2\pi z^3)$ で、上の軸上の式で $z\gg R$ としたものに一致します（$m=I\pi R^2$ と置いて確かめられます）。軸から外れた方向でも合うかを、数値で確かめましょう。

```python
Rs = 0.01                  # 小さな円の半径 1 cm
Is = 1.0
S = np.pi * Rs**2
m_vec = np.array([0.0, 0.0, Is * S])        # 磁気モーメント (+z 向き)
M = 400
phis = np.linspace(0, 2 * np.pi, M + 1)
small_ring = np.column_stack([Rs * np.cos(phis), Rs * np.sin(phis), np.zeros(M + 1)])

def dipole_field(m, pos):
    r = np.linalg.norm(pos)
    rh = pos / r
    return mu0 / (4 * np.pi) * (3 * np.dot(m, rh) * rh - m) / r**3

direction = np.array([np.sin(np.radians(45)), 0.0, np.cos(np.radians(45))])   # 軸から 45 度の向き
for ratio in [2, 5, 10, 30]:
    pos = ratio * Rs * direction
    B_exact = biot_savart(small_ring, Is, pos)
    B_dip = dipole_field(m_vec, pos)
    err = np.linalg.norm(B_exact - B_dip) / np.linalg.norm(B_exact)
    print(f"r = {ratio:>2} R   |B| = {np.linalg.norm(B_exact):.3e} T   双極子の式とのずれ = {err:.2e}")
```

円の半径の 10 倍も離れれば、ずれは 1 ％以下になります。ずれの大きさはおよそ $(R/r)^2$ で小さくなっていきます。円の近く（$r=2R$ など）では、双極子の式は使えません。

このように、小さな円形電流の遠くの磁場は、小さな棒磁石と同じ形です。棒磁石の磁場のもとは、原子の中の電子1つ1つが持つ、小さな磁石の働き（磁気モーメント）です。鉄やネオジム磁石では、その多くが電子の**スピン**という性質から来ています。スピンは、電荷が本当にぐるぐる回っている電流の輪ではなく、量子力学で初めて説明される性質ですが、遠くに作る磁場は、小さな円形電流と同じ双極子の形です（くわしいしくみは量子力学の話になるので、ここでは立ち入りません）。小さな磁気モーメントの向きがそろって集まったものが棒磁石なので、第11回で「導かずに使った」形が、棒磁石の遠くの磁場にも当てはまります。

## ヘルムホルツコイルと、ソレノイドの中の磁場

円形コイルを複数並べると、磁場を使いやすい形にできます。

**ヘルムホルツコイル**は、同じ半径 $R$ の円形コイル2つを、間隔 $R$ で向かい合わせに並べ、同じ向きに電流を流したものです。2つの磁場が足し合わさり、真ん中のあたりで磁場がほぼ一様になります。軸上の磁場は、円形コイルの式を2つ足せば出ます。

```python
def ring_Bz(z, R, I=1.0):
    """半径 R の円形コイル（中心が原点、電流 I）の軸上の磁場 B_z [T]"""
    return mu0 * I * R**2 / (2 * (R**2 + z**2) ** 1.5)

Rh = 0.10                                    # コイルの半径 0.10 m
zs = np.linspace(-0.15, 0.15, 301)
plt.figure(figsize=(6, 4))
for gap in [0.5 * Rh, Rh, 2.0 * Rh]:
    Bz = ring_Bz(zs - gap / 2, Rh) + ring_Bz(zs + gap / 2, Rh)
    plt.plot(zs * 100, Bz * 1e6, label=f"間隔 = {gap / Rh:.1f} R")
plt.xlabel("軸上の位置 z [cm]")
plt.ylabel("磁場 $B_z$ [μT]（各コイル 1 A、1 回巻き）")
plt.title("2つの円形コイルの軸上の磁場")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

B_center = ring_Bz(-Rh / 2, Rh) + ring_Bz(Rh / 2, Rh)
print(f"ヘルムホルツコイルの中心：{B_center * 1e6:.3f} μT，公式 (4/5)^(3/2) μ0 I/R = {(4/5)**1.5 * mu0 / Rh * 1e6:.3f} μT")
dz = 0.01
B_off = ring_Bz(dz - Rh / 2, Rh) + ring_Bz(dz + Rh / 2, Rh)
print(f"中心から 1 cm（R の 1/10）ずれた点：中心との差 = {abs(B_off - B_center) / B_center:.2e}（割合）")
```

間隔が $R$ より狭いと中心が盛り上がり、広いと谷になります。間隔がちょうど $R$ のとき、中心の近くが最も平らになります（中心から $R/10$ ずれても、磁場の変化は $10^{-4}$ ほどの割合です）。中心の磁場は $\left(\tfrac45\right)^{3/2}\mu_0I/R$ で、実験で一様な磁場を作りたいときに使われます。

円形コイルをたくさん並べて、筒のように巻いたものが**ソレノイド**です。巻き数の多い長いソレノイドの内側の磁場は、軸の近くでほぼ一様になるはずです。数値で確かめます。ここでは、細かく巻いたコイルを、円形コイル 200 個の並びで近似します。

```python
Rsol = 0.02               # 半径 2 cm
Lsol = 0.30               # 長さ 30 cm
turns = 200               # 巻き数
n_turn = turns / Lsol     # 1 m あたりの巻き数
Isol = 1.0
centers = np.linspace(-Lsol / 2, Lsol / 2, turns)     # 各巻きの位置

zs = np.linspace(-0.30, 0.30, 301)
Bz_sol = np.zeros_like(zs)
for zc in centers:
    Bz_sol += ring_Bz(zs - zc, Rsol, Isol)

plt.figure(figsize=(6, 4))
plt.plot(zs * 100, Bz_sol * 1e3)
plt.axvspan(-Lsol / 2 * 100, Lsol / 2 * 100, color="gray", alpha=0.15, label="ソレノイドの範囲")
plt.xlabel("軸上の位置 z [cm]")
plt.ylabel("磁場 $B_z$ [mT]")
plt.title("ソレノイドの軸上の磁場（200 回巻き、長さ 30 cm、1 A）")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

print(f"中心の磁場 = {Bz_sol[150] * 1e3:.4f} mT")
print(f"μ0 n I      = {mu0 * n_turn * Isol * 1e3:.4f} mT（n = 1 m あたりの巻き数）")
inside = (np.abs(zs) < 0.10)
print(f"中心から ±10 cm の範囲での最大・最小の比 = {Bz_sol[inside].max() / Bz_sol[inside].min():.4f}")
```

内側の磁場は、ほぼ一様な値（$\mu_0 nI$ に近い値）で、端で半分ほどに下がり、外へ出ると急に弱まります。なぜ $\mu_0 nI$ になるのか、無限に長いソレノイドの磁場がなぜ内側で一様で、外側で $0$ になるのかは、次の第14回「電流のまわりを一周して磁場を求める（アンペールの法則）」で、もっと簡単な方法で導きます。ここでは、数値で「一様に近い」ことを見るだけにします。

## 平行な2本の電流の間にはたらく力

第11回「磁場と、動く電荷が受ける力（ローレンツ力）」の $\vec F=I\vec L\times\vec B$ と、この回の直線電流の磁場を組み合わせると、2本の平行な導線の間にはたらく力が出ます。

導線1は $z$ 軸（$x=0$）、導線2は $x=d$ にあり、どちらも $+z$ 向きに電流 $I_1$、$I_2$ が流れているとします。導線1が導線2の位置に作る磁場は、$B_1=\mu_0I_1/(2\pi d)$ で、向きは $+y$ です。導線2の長さ $L$ の部分が受ける力は

$$\vec F=I_2L\,\hat z\times B_1\hat y=-\,\frac{\mu_0I_1I_2L}{2\pi d}\,\hat x$$

で、導線1に向かう向き（引き合う向き）です。単位長さあたりの力の大きさは

$$\frac{F}{L}=\frac{\mu_0I_1I_2}{2\pi d}$$

です。導線2が導線1に及ぼす力も、同じ式を逆の役で使うと、大きさが同じで向きが逆（作用・反作用）になります。電流が**同じ向きなら引き合い、逆向きなら反発し合います**。

数値で確かめます。導線1の磁場は、先ほどの `biot_savart` で求めます。

```python
I1, I2 = 1.0, 1.0       # 電流 [A]
d_sep = 1.0             # 間隔 [m]
L_part = 1.0            # 力を見る長さ [m]

# 導線1（z 軸に沿った長い導線）が、導線2の位置 (d, 0, 0) に作る磁場
N = 20000
path1 = np.column_stack([np.zeros(N + 1), np.zeros(N + 1), np.linspace(-100, 100, N + 1)])
B_at_2 = biot_savart(path1, I1, [d_sep, 0.0, 0.0])

for sign, name in [(+1, "同じ向き"), (-1, "逆向き")]:
    F = sign * I2 * np.cross(np.array([0.0, 0.0, L_part]), B_at_2)      # F = I L × B（導線2が受ける力）
    toward = "導線1に向かう（引き合う）" if F[0] < 0 else "導線1から離れる（反発する）"
    print(f"{name}：F = {F} N  →  {toward}")

print(f"公式 μ0 I1 I2 L/(2π d) = {mu0 * I1 * I2 * L_part / (2 * np.pi * d_sep):.3e} N")
```

$1\ \mathrm{A}$ の電流を、$1\ \mathrm{m}$ 離した平行な導線に流すと、長さ $1\ \mathrm{m}$ あたり $2\times10^{-7}\ \mathrm{N}$ の力です。この関係は、2019年にSI（国際単位系）が改定されるまで、電流の単位アンペアの定義に使われていました（真空中で $1\ \mathrm{m}$ 離した無限に長い2本の平行な導線に流したとき、長さ $1\ \mathrm{m}$ あたり $2\times10^{-7}\ \mathrm{N}$ の力が出る電流を $1\ \mathrm{A}$ とする）。いまは、電気素量 $e$ の値をちょうどの値に決めて、「1秒あたりに何個ぶんの電気素量が通るか」でアンペアが決まっています。

## 実例：家の電線のまわりの磁場は、地磁気と比べてどれくらいか

家庭のコンセントは、15 A までの電流を流せるものが多く、ここでは $I=15\ \mathrm{A}$ を考えます（家庭の電気は交流なので、本当は電流の向きと大きさが時間で変わります。ここでは、その瞬間に 15 A が流れているとして見積もります。交流の 15 A は実効値で、瞬間の電流は最大でその $\sqrt2$ 倍、約 21 A になります）。1本の導線だけが孤立してあるとして、距離 $d$ の磁場を $\mu_0I/(2\pi d)$ で見積もると、地磁気（日本で約 $45\sim50\ \mu\mathrm{T}$、第11回「磁場と、動く電荷が受ける力（ローレンツ力）」）と比べてどうなるでしょうか。

```python
I_house = 15.0
B_earth = 50e-6    # 地磁気の目安（日本では 45〜50 μT くらい）
for d_m in [0.01, 0.1, 1.0, 5.0]:
    B_wire = mu0 * I_house / (2 * np.pi * d_m)
    print(f"d = {d_m:5.2f} m   B = {B_wire * 1e6:8.2f} μT   地磁気の {B_wire / B_earth:6.3f} 倍")
```

$1\ \mathrm{cm}$ のところで地磁気の約 $6$ 倍ですが、$10\ \mathrm{cm}$ で地磁気の約 $0.6$ 倍、$1\ \mathrm{m}$ では約 $6\ \%$ に弱まります。大きな電流の導線に方位磁針を近づければ針は振れますが、離れると地磁気のほうが勝ちます。

実際の家電のコードは、行きと帰りの導線が並んでいて、電流が逆向きです。逆向きの電流が作る磁場は、遠くでほぼ打ち消し合います。確かめましょう。

2本は間隔 $5\ \mathrm{mm}$ で平行に並んでいるとし、2本を結ぶ線の延長上で、2本の真ん中から $10\ \mathrm{cm}$ 離れた点を考えます（この線の上では、2本の磁場がちょうど逆向きに重なるので、引き算だけで計算できます）。

```python
sep = 0.005     # コードの 2 本の間隔 5 mm
d_m = 0.10      # 2 本の真ん中から 10 cm 離れた点（2 本を結ぶ線の延長上）
B_one = mu0 * I_house / (2 * np.pi * d_m)
B_pair = mu0 * I_house / (2 * np.pi) * (1 / (d_m - sep / 2) - 1 / (d_m + sep / 2))   # 行きと帰りの差
print(f"1本だけ（10 cm）：{B_one * 1e6:.2f} μT")
print(f"行きと帰りの2本（10 cm、間隔 5 mm）：{B_pair * 1e6:.2f} μT（1本だけの {B_pair / B_one:.3f} 倍）")
```

2本が逆向きだと、1本だけのときの約 $5\ \%$ にしかなりません。式で見ると、$\dfrac{1}{d-s/2}-\dfrac{1}{d+s/2}=\dfrac{s}{d^2-s^2/4}\approx\dfrac{s}{d^2}=\dfrac1d\times\dfrac{s}{d}$（$s$ は間隔、$d$ は距離、$s\ll d$ のとき）なので、1本だけのときの約 $s/d=5\ \mathrm{mm}/10\ \mathrm{cm}=0.05$ 倍で、離れるほど $1/d^2$ で速く弱まります。ほかの向き（2本を結ぶ線に垂直な向きなど）でも、$s\ll d$ なら、磁場の大きさはほとんど同じです（この例では、垂直な向きとの差は $0.1\ \%$ ほどです）。コードの磁場は、近づけないかぎり、地磁気よりずっと小さいことが分かります。なお、交流の磁場は時間で変わるので、まわりの導体に電流を起こすこと（電磁誘導、第16回「磁場が変わると電流が流れる（電磁誘導）」）があります。この回では、ある瞬間の電流が作る磁場だけを考えました。

## 実例：電磁石

円筒に導線を細かく巻いたソレノイドに電流を流すと、内側にほぼ一様な磁場ができ、電流を切れば消えます。次の第14回「電流のまわりを一周して磁場を求める（アンペールの法則）」で導きますが、十分に長いソレノイドの内側の磁場は $B=\mu_0nI$（$n$ は 1 m あたりの巻き数）です。巻き数 500、長さ $5\ \mathrm{cm}$ の電磁石（半径は長さよりずっと小さいとします）に $1\ \mathrm{A}$ を流すと、どれくらいの磁場でしょうか。

```python
turns_em = 500
length_em = 0.05      # 長さ 5 cm
I_em = 1.0
n_em = turns_em / length_em
B_em = mu0 * n_em * I_em
print(f"B = μ0 n I = {B_em * 1e3:.1f} mT   地磁気（50 μT）の {B_em / 50e-6:.0f} 倍")
```

約 $12.6\ \mathrm{mT}$ で、地磁気の 250 倍ほどです。実際の電磁石は、コイルの中に鉄の芯を入れます。鉄（のような磁石に付く物）は、中の小さな磁石の向きがそろって、磁場を何百倍にも強めることがあります（どれだけ強まるかは材料・鉄心の形・すき間の有無でちがうので、数字は決めません。この教材では立ち入りません）。ただし、鉄の中の小さな磁石が全部そろってしまうとそれ以上は強まらず、鉄で強められる磁場は約 $2\ \mathrm{T}$ で頭打ちになります。電流のオンとオフで、磁場を切りかえられるので、廃品置き場で鉄くずを持ち上げるクレーンや、リレー（電気で動くスイッチ）に使われます。

IH 調理器（電磁調理器）は、コイルに高い周波数の交流電流を流して、鍋の底に電流を起こして温めます。変わる磁場が電流を起こすしくみ（電磁誘導）は第2部の第16回「磁場が変わると電流が流れる（電磁誘導）」で、コイルに交流を流す回路は第18回「交流回路と共振（RLC 回路）」で扱います。

## 例題

### 例題1

$20\ \mathrm{A}$ の電流が流れるまっすぐな長い電線から、$30\ \mathrm{cm}$ 離れた点の磁場を求めましょう。(a) 磁場の大きさ（単位 $\mu\mathrm{T}$）を求めましょう。(b) 地磁気 $50\ \mu\mathrm{T}$ の何倍ですか。(c) 電線が $z$ 軸の $+z$ 向きに電流を流すとき、$(0.3,0,0)\ \mathrm{m}$ の点の磁場の向きを、`np.cross` で調べましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。直線電流の磁場の大きさを求める式と、磁場の向きを右ねじの決まりで決めるには、どう考えればよいですか」

### 例題2

半径 $4.0\ \mathrm{cm}$、$50$ 回巻きの円形コイルに、$2.0\ \mathrm{A}$ の電流を流します。(a) 中心の磁場の大きさを求めましょう。(b) 軸上で、中心から $R$（$=4.0\ \mathrm{cm}$）離れた点の磁場は、中心の何倍ですか。(c) 軸上で、磁場が中心の半分になる位置 $z$ は、$R$ の何倍ですか。数値で探してみましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。円形コイルの軸上の磁場の式を使って、中心の値の半分になる z を、NumPy で数値的に探すには、どう書けばよいですか」

### 例題3

1辺 $a=10\ \mathrm{cm}$ の正方形のコイルに $1.0\ \mathrm{A}$ を流します。(a) 正方形の頂点を並べた道すじ（5点、最初の点に戻る）を作り、`biot_savart` で、中心の磁場を数値で求めましょう（細かく分けるため、各辺を 500 個の線分に分けるとよいでしょう）。(b) 同じ面積の円形コイル（半径 $R=a/\sqrt{\pi}$）の中心の磁場 $\mu_0I/(2R)$ と比べましょう。(c) 長さ $a$ の辺1本が、その中点から距離 $a/2$ の点（正方形の中心）に作る磁場は、本文の有限の長さの導線の式（中央の真横、長さ $2a$ の式の $a$ を $a/2$ に、$d$ を $a/2$ に置きかえる）から、$B=\dfrac{\mu_0I}{4\pi(a/2)}\cdot2\sin\theta$ と書けます。ここで $\sin\theta=\dfrac{a/2}{\sqrt{2}\,a/2}$ は、中心から頂点までの距離 $\sqrt2\,a/2$ に対する、辺の半分の長さ $a/2$ の比です。4辺を足して、(a) の数値と一致するか確かめましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。正方形の4つの頂点を結ぶ道すじを、各辺を細かく分けた点の並びとして NumPy で作るには、どう書けばよいですか」

### 例題4

家電のコードの2本の導線（間隔 $5\ \mathrm{mm}$）に、$15\ \mathrm{A}$ を、逆向きに流します。(a) 長さ $1\ \mathrm{m}$ あたりの、2本の間の力の大きさを求めましょう。(b) 2本は引き合いますか、反発しますか。(c) 長さ $1\ \mathrm{m}$ の銅線（断面積 $1.25\ \mathrm{mm^2}$、密度 $8960\ \mathrm{kg/m^3}$）の重さと比べて、この力は大きいですか、小さいですか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。2本の平行な導線の間の、単位長さあたりの力の式に、電流と間隔を入れるときの単位と、引き合うか反発するかを決める考え方を教えてください」

## この回のポイント

- 電流の一片が作る磁場は $d\vec B=\dfrac{\mu_0}{4\pi}\dfrac{I\,d\vec l\times\hat r}{r^2}$（ビオ・サバールの法則、定常電流）。クーロンの法則と同じく $1/r^2$ で弱まるが、向きは $d\vec l$ と $\hat r$ の両方に垂直で、電流のまわりを回る。全体の磁場は、一片の寄与を足し合わせて求める（数値では線分に分けて足す）
- まっすぐな長い導線の磁場は $B=\mu_0I/(2\pi d)$（向きは右ねじ）。円形コイルは軸上で $B_z=\mu_0IR^2/\bigl(2(R^2+z^2)^{3/2}\bigr)$、中心で $\mu_0I/(2R)$。小さな円形電流の遠くの磁場は棒磁石と同じ双極子の形
- 平行な2本の電流の間の力は、単位長さあたり $\mu_0I_1I_2/(2\pi d)$。同じ向きなら引き合い、逆向きなら反発する
- 家の電線の磁場は、近づかなければ地磁気より小さい。コードは行きと帰りが逆向きで打ち消し合う。ソレノイドの内側の一様な磁場の式は、次の第14回で導く

## 解答

### 例題1の解答

```python
I = 20.0
d = 0.30
B = mu0 * I / (2 * np.pi * d)
print(f"(a) B = {B * 1e6:.1f} μT")
print(f"(b) 地磁気 50 μT の {B / 50e-6:.2f} 倍")
print("(c) dl × r̂ =", np.cross([0, 0, 1], [1, 0, 0]), "（+y 向き）")
```

(a) $\mu_0I/(2\pi d)=2\times10^{-7}\times20/0.3\approx13.3\ \mu\mathrm{T}$。(b) 約 $0.27$ 倍で、地磁気の $1/4$ ほどです。(c) $\hat z\times\hat x=\hat y$ なので $+y$ 向きです。右手の親指を $+z$ に向けると、4本の指は $x$ から $y$ のほうへ曲がります。

### 例題2の解答

```python
N_turn = 50
Rc = 0.040
Ic = 2.0
B0 = N_turn * mu0 * Ic / (2 * Rc)
print(f"(a) 中心の磁場 = {B0 * 1e3:.3f} mT")

ratio_R = (1 + 1) ** (-1.5)
print(f"(b) z = R のとき、中心の {ratio_R:.3f} 倍")

zs = np.linspace(0, 3 * Rc, 300001)
Bz = N_turn * mu0 * Ic * Rc**2 / (2 * (Rc**2 + zs**2) ** 1.5)
z_half = zs[np.argmin(np.abs(Bz - B0 / 2))]
print(f"(c) z = {z_half / Rc:.4f} R （公式 sqrt(2^(2/3) - 1) = {np.sqrt(2 ** (2 / 3) - 1):.4f}）")
```

(a) $50\times\mu_0\times2.0/(2\times0.040)\approx1.57\ \mathrm{mT}$（地磁気の約 31 倍）。(b) $(1+1)^{-3/2}\approx0.354$ 倍。(c) $(1+z^2/R^2)^{-3/2}=1/2$ を解いて、$z=R\sqrt{2^{2/3}-1}\approx0.766R$ です。数値の探索の結果と一致します。

### 例題3の解答

```python
a = 0.10
Isq = 1.0
M = 500
corners = np.array([[-a/2, -a/2, 0], [a/2, -a/2, 0], [a/2, a/2, 0], [-a/2, a/2, 0], [-a/2, -a/2, 0]])
# 各辺を M 個の線分に分けた道すじ
parts = []
for i in range(4):
    t = np.linspace(0, 1, M + 1)[:-1, None]
    parts.append(corners[i] + t * (corners[i + 1] - corners[i]))
path_sq = np.vstack(parts + [corners[-1][None, :]])

B_num = biot_savart(path_sq, Isq, [0.0, 0.0, 0.0])
print("(a) 中心の磁場 =", B_num, "T")

R_eq = a / np.sqrt(np.pi)
B_circle = mu0 * Isq / (2 * R_eq)
print(f"(b) 同じ面積の円形コイルの中心：{B_circle:.4e} T，正方形は円の {B_num[2] / B_circle:.4f} 倍")

h = a / 2
sin_t = h / np.sqrt(2 * h**2)
B_side = mu0 * Isq / (4 * np.pi * h) * 2 * sin_t
print(f"(c) 4 辺の足し算 = {4 * B_side:.4e} T，公式 2√2 μ0 I/(π a) = {2 * np.sqrt(2) * mu0 * Isq / (np.pi * a):.4e} T")
```

(a) $+z$ 向きに約 $1.13\times10^{-5}\ \mathrm{T}$（$11.3\ \mu\mathrm{T}$）。(b) 同じ面積の円は約 $1.11\times10^{-5}\ \mathrm{T}$ で、正方形のほうが約 $1.6\ \%$ 強い値です。ほとんど同じ大きさです。(c) 1辺の寄与（中点から距離 $a/2$、見込む角の $\sin\theta=1/\sqrt2$）を4倍すると $2\sqrt2\,\mu_0I/(\pi a)$ になり、(a) の数値と一致します。

### 例題4の解答

```python
I = 15.0
sep = 0.005
F_per_m = mu0 * I * I / (2 * np.pi * sep)
weight_per_m = 8960 * 1.25e-6 * const.g        # 銅線 1 m あたりの重さ [N]
print(f"(a) 1 m あたりの力 = {F_per_m * 1e3:.2f} mN/m")
print(f"(c) 銅線 1 m の重さ = {weight_per_m * 1e3:.1f} mN，力はその {F_per_m / weight_per_m * 100:.1f} %")
```

(a) $\mu_0I^2/(2\pi d)\approx2\times10^{-7}\times225/0.005\approx9.0\ \mathrm{mN/m}$。(b) 電流が逆向きなので、反発します。(c) 銅線 $1\ \mathrm{m}$ の重さは $8960\times1.25\times10^{-6}\times9.8\approx0.11\ \mathrm{N}$ で、力は約 $8\ \%$ です。通常の電流では、コードがその力で目に見えて動くことはありませんが、短絡（ショート）のような数千アンペアの大電流では、力が電流の2乗に比例して大きくなり、配線を動かすほどになることがあります。

次の回：第14回「電流のまわりを一周して磁場を求める（アンペールの法則）」
