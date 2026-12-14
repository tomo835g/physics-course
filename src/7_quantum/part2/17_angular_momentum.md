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

# 教材7「量子力学」第2部 第17回　量子の角運動量：とびとびの値と、向きによる波動関数の形（球面調和関数）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/7_quantum/part2/17_angular_momentum.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

**この回でできるようになること**

- 角運動量の $z$ 成分の演算子 $\hat L_z = -i\hbar\,\partial/\partial\phi$ の固有関数 $e^{im\phi}$ を求め、「1周すると元に戻る」ことから $L_z = m\hbar$（$m$ は整数）になることを説明できる
- 角運動量の大きさの2乗が $\ell(\ell+1)\hbar^2$、$z$ 成分が $m\hbar$（$m = -\ell, \dots, \ell$）とびとびになること、$\hat L_x$・$\hat L_y$・$\hat L_z$ が交換しないので、同時に決まるのは $L^2$ と1つの成分だけであることを、SymPy と行列で確かめ、ベクトル模型の図で説明できる
- 球面調和関数 $Y_\ell^m$ を SciPy で計算し、規格化と直交を数値積分で確かめ、s・p・d の形（化学の軌道の形の「向き」の部分）を図にできる

**先に済ませておく回**：第16回「3次元の運動：立体の箱と、球のまわりの運動（数学：球座標）」（球座標、向きの式 $\Lambda Y = -\lambda Y$ と $\lambda = \ell(\ell+1)$、遠心力の項）。第1部 第11回「測れる量と演算子、期待値」（演算子、固有値、交換子）、第1部 第12回「数学：行列と固有値を急ぎ足で」（行列、エルミート、関数をベクトルと見る）、第1部 第13回「状態をベクトルで表す（重ね合わせと測定）」（ボルンの規則、同時に測れる量）、第1部 第14回「位置と運動量は同時に決まらない（不確定性関係）」（ロバートソンの不等式）も使います。古典の角運動量は教材2 第14回「物を回そうとする働き（トルク）と角運動量の保存（数学：外積）」にあります（読んでいなくても進められます）

```python
# 先頭のセル：グラフで日本語を使うための準備
!pip install -q matplotlib-fontja
```

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib_fontja  # 日本語をグラフに出すため
import sympy as sp
from scipy import constants as const
from scipy.integrate import trapezoid              # 数値積分（台形の面積を足し合わせる）
from scipy.linalg import eigh                      # エルミート行列の固有値と固有ベクトル（第1部 第12回）

# 物理定数は scipy.constants の値（CODATA という国際的にまとめられた値）を使う
hbar = const.hbar    # ディラック定数 ħ [J·s]
h = const.h          # プランク定数 [J·s]
c = const.c          # 真空中の光の速さ [m/s]
u_mass = const.atomic_mass   # 原子質量単位 1 u [kg]
print(f"ħ = {hbar:.6e} J·s")
```

## この回の問い：回る量は、量子ではどうなるか

第16回「3次元の運動：立体の箱と、球のまわりの運動（数学：球座標）」では、力が中心を向くとき、波動関数が $\psi = R(r)\,Y(\theta, \phi)$ と「距離の部分」と「向きの部分」に分かれることを見ました。そして、結果だけ使ったことが3つありました。

- 向きの式 $\Lambda Y = -\lambda Y$ が解けるのは、$\lambda = \ell(\ell+1)$（$\ell = 0, 1, 2, \dots$）のときだけ
- 1つの $\ell$ には、向きの違う $Y$ が $2\ell + 1$ 個ある
- 距離の式の遠心力の項 $\hbar^2\ell(\ell+1)/(2mr^2)$ を古典の $L^2/(2mr^2)$ と比べると、角運動量の大きさの2乗が $L^2 = \ell(\ell+1)\hbar^2$ になっているらしい

この回では、これらを **角運動量の演算子** から見直します。問いは次の3つです。

- 角運動量は、なぜとびとびの値になるのか。なぜ $\ell^2$ ではなく $\ell(\ell+1)$ なのか
- 角運動量は向きのある量（ベクトル）なのに、その $x$・$y$・$z$ の3つの成分は全部決まるのか
- 向きの部分 $Y$ は、どんな形をしているのか。化学で習う s・p・d 軌道の形とは、どうつながるのか

**記号について**：第16回と同じく、時間を含まない式の解も $\psi$ と書き、$\phi$ はいつも角度（球座標の、$z$ 軸のまわりの角）です。$\theta$ は $z$ 軸から測った角です。$m$ は、この回ではほとんどの所で $L_z$ の値を表す整数（磁気量子数。下で出てきます）ですが、古典の式 $L = mrv$ と、運動エネルギーの式 $-\hbar^2\nabla^2/(2m)$ の $m$ だけは粒子の質量です（第16回と同じ書き方）。

## 古典の角運動量：$\vec L = \vec r \times \vec p$

### 外積で書く

古典力学では、中心（原点）から見た位置 $\vec r$ と運動量 $\vec p$ の **外積** で、角運動量を

$$
\vec L = \vec r \times \vec p = \begin{pmatrix} y\,p_z - z\,p_y \\ z\,p_x - x\,p_z \\ x\,p_y - y\,p_x \end{pmatrix}
$$

と決めます（教材2 第14回「物を回そうとする働き（トルク）と角運動量の保存（数学：外積）」）。向きは「回る面に垂直で、右ねじが進む向き」、大きさは円運動なら $L = mrv$ です。中心力（力がいつも中心を向く）では、$\vec L$ は時間がたっても変わりません（角運動量の保存）。単位は $\mathrm{m}\times\mathrm{kg\,m/s} = \mathrm{kg\,m^2/s} = \mathrm{J\,s}$ で、$\hbar$ と同じです。だから「角運動量が $\hbar$ の何倍か」という言い方ができます。

NumPy の `np.cross` で外積を計算します。たとえば、地球が太陽のまわりを回る角運動量です（地球の質量 $5.97\times10^{24}$ kg、太陽からの距離 $1.496\times10^{11}$ m、速さ 29.8 km/s。よく知られた値で、軌道を円とみなします）。

```python
m_earth = 5.97e24                                  # 地球の質量 [kg]
r_vec = np.array([1.496e11, 0.0, 0.0])             # 太陽から見た地球の位置 [m]（x 軸の上に置く）
v_vec = np.array([0.0, 2.98e4, 0.0])               # 地球の速度 [m/s]（y の向き）
L_vec = np.cross(r_vec, m_earth * v_vec)           # 角運動量 r × p [J·s]
print("L =", L_vec, "J·s")
print(f"L / ħ = {np.linalg.norm(L_vec) / hbar:.2e}")
```

$\vec L$ は $z$ の向き（公転の面に垂直）で、大きさは約 $2.7\times10^{40}$ J·s、$\hbar$ の約 $2.5\times10^{74}$ 倍です。この回で、角運動量は $\hbar$ を単位にとびとびの値しかとらないことを見ますが、これほど大きいと、とびとびであることはまったく見えません。とびとびが効いてくるのは、原子や分子のように、角運動量が $\hbar$ の数倍ほどのときです。

### 量子では演算子にする

第1部 第11回「測れる量と演算子、期待値」で、古典の量を量子力学の演算子にするには、運動量 $p_x$ を $\hat p_x = -i\hbar\,\partial/\partial x$ に置きかえればよい、と学びました（$y$、$z$ も同じ）。角運動量も同じように

$$
\hat L_x = -i\hbar\left(y\frac{\partial}{\partial z} - z\frac{\partial}{\partial y}\right), \quad
\hat L_y = -i\hbar\left(z\frac{\partial}{\partial x} - x\frac{\partial}{\partial z}\right), \quad
\hat L_z = -i\hbar\left(x\frac{\partial}{\partial y} - y\frac{\partial}{\partial x}\right)
$$

とします（$y$ と $\hat p_z$ のように、違う向きの位置と運動量は交換する（第1部 第14回）ので、掛ける順番を気にしなくて済みます）。SymPy で、関数 $f(x, y, z)$ にはたらかせる関数として作っておきます。

```python
x, y, z = sp.symbols("x y z", real=True)
hb = sp.symbols("hbar", positive=True)

def Lx_op(f):
    """角運動量の x 成分の演算子 L̂x = -iħ (y ∂/∂z - z ∂/∂y)"""
    return -sp.I * hb * (y * sp.diff(f, z) - z * sp.diff(f, y))

def Ly_op(f):
    """L̂y = -iħ (z ∂/∂x - x ∂/∂z)"""
    return -sp.I * hb * (z * sp.diff(f, x) - x * sp.diff(f, z))

def Lz_op(f):
    """L̂z = -iħ (x ∂/∂y - y ∂/∂x)"""
    return -sp.I * hb * (x * sp.diff(f, y) - y * sp.diff(f, x))

def L2_op(f):
    """角運動量の大きさの2乗 L̂² = L̂x² + L̂y² + L̂z²"""
    return Lx_op(Lx_op(f)) + Ly_op(Ly_op(f)) + Lz_op(Lz_op(f))

# 試しに、x + iy にはたらかせる
f_test = x + sp.I * y
print("L̂z (x + iy) =", sp.simplify(Lz_op(f_test)))
```

$\hat L_z(x + iy) = \hbar\,(x + iy)$ で、元の関数の $\hbar$ 倍になりました。$x + iy$ は $\hat L_z$ の固有関数で、固有値は $\hbar$ です。これが何を意味するかを、次の節で、球座標の角 $\phi$ を使って見ます。

## $z$ 成分：$\hat L_z = -i\hbar\,\partial/\partial\phi$

### 球座標で書くと、角 $\phi$ の微分になる

球座標では $x = r\sin\theta\cos\phi$、$y = r\sin\theta\sin\phi$、$z = r\cos\theta$ でした（第16回）。$r$ と $\theta$ を止めて $\phi$ だけを少し変えると、点は $z$ 軸のまわりを回ります。そのとき $x$、$y$、$z$ がどれだけ変わるかは

$$
\frac{\partial x}{\partial\phi} = -r\sin\theta\sin\phi = -y, \qquad
\frac{\partial y}{\partial\phi} = r\sin\theta\cos\phi = x, \qquad
\frac{\partial z}{\partial\phi} = 0
$$

です。合成関数の微分（くさりの規則）で、関数 $f$ を $\phi$ で微分すると

$$
\frac{\partial f}{\partial\phi} = \frac{\partial f}{\partial x}\frac{\partial x}{\partial\phi} + \frac{\partial f}{\partial y}\frac{\partial y}{\partial\phi} + \frac{\partial f}{\partial z}\frac{\partial z}{\partial\phi} = x\frac{\partial f}{\partial y} - y\frac{\partial f}{\partial x}
$$

となり、これはちょうど $\hat L_z$ のかっこの中です。つまり

$$
\hat L_z = -i\hbar\frac{\partial}{\partial\phi}
$$

です。$x$ 方向の運動量が「$x$ の向きにずらす」微分 $-i\hbar\,\partial/\partial x$ だったのと同じく、$z$ 軸のまわりの角運動量は「$z$ 軸のまわりに回す」微分 $-i\hbar\,\partial/\partial\phi$ です。SymPy で、いくつかの関数について確かめます。

```python
r_s, th_s, ph_s = sp.symbols("r theta phi", positive=True)
to_sph = {x: r_s * sp.sin(th_s) * sp.cos(ph_s),
          y: r_s * sp.sin(th_s) * sp.sin(ph_s),
          z: r_s * sp.cos(th_s)}

for f in [x**2 * y + z * sp.exp(x), x * z - y**3, sp.sin(x * y) + z**2]:
    lhs = Lz_op(f).subs(to_sph)                              # x, y, z で計算してから球座標に直す
    rhs = -sp.I * hb * sp.diff(f.subs(to_sph), ph_s)         # 球座標に直してから φ で微分する
    print(f"f = {f}：差 = {sp.simplify(lhs - rhs)}")
```

どれも差は 0 です。

### 固有関数 $e^{im\phi}$：1周すると元に戻るから、$m$ は整数

$\hat L_z$ の固有値の式は

$$
-i\hbar\frac{d\Phi}{d\phi} = L_z\,\Phi
$$

です（$\Phi$ は $\phi$ だけの関数、$L_z$ は定数）。「微分すると自分の定数倍になる関数」は指数関数で、$\Phi(\phi) = e^{iL_z\phi/\hbar}$ です（第1部 第11回で、平面波 $e^{ikx}$ が $\hat p$ の固有関数だったのと同じ形です）。

ところが、$\phi$ は角度なので、$\phi$ と $\phi + 2\pi$ は **同じ場所** です。同じ場所で波動関数が2つの値をもつことはできないので

$$
\Phi(\phi + 2\pi) = \Phi(\phi) \quad\Longrightarrow\quad e^{2\pi iL_z/\hbar} = 1
$$

でなければなりません。$e^{i\alpha} = \cos\alpha + i\sin\alpha$ が 1 になるのは、$\alpha$ が $2\pi$ の整数倍のときだけなので

$$
L_z = m\hbar \qquad (m = 0, \pm1, \pm2, \dots)
$$

です。**角運動量の $z$ 成分は、$\hbar$ の整数倍しかとれません。** 規格化（$\int_0^{2\pi}|\Phi|^2d\phi = 1$）までして書くと

$$
\Phi_m(\phi) = \frac{1}{\sqrt{2\pi}}\,e^{im\phi}
$$

です。$m$ は **磁気量子数** と呼ばれます（磁場の中でエネルギーが $m$ によって分かれることから付いた名前です。第18回「水素原子」や第19回「小さな磁石としての電子（スピン）」で関係が出てきます）。

これは、1次元の箱で「壁で 0」という条件がエネルギーをとびとびにしたのと同じ仕組みです。ここでの条件は「1周すると元に戻る」です。輪の上の波で、ちょうど整数個の波長が1周に収まるものだけが許される、と考えることもできます。図で見ます。輪の上の各点で、$e^{im\phi}$ の実部（$\cos m\phi$）だけ輪を外にふくらませて描きます。

```python
phi = np.linspace(0, 2 * np.pi, 400)
fig, axes = plt.subplots(1, 4, figsize=(14, 3.8))
for ax, m in zip(axes, [0, 1, 2, 1.5]):
    rho = 1 + 0.3 * np.cos(m * phi)                 # 輪（半径 1）を、Re e^{imφ} の分だけふくらませる
    ax.plot(np.cos(phi), np.sin(phi), color="gray", lw=1, ls="--")
    ax.plot(rho * np.cos(phi), rho * np.sin(phi), lw=2)
    ax.plot(rho[[0, -1]] * np.cos(phi[[0, -1]]), rho[[0, -1]] * np.sin(phi[[0, -1]]), "ro", ms=5)
    ax.set_title(f"m = {m}" + ("（整数でない）" if m != int(m) else ""))
    ax.set_aspect("equal")
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.5, 1.5)
    ax.set_xlabel("x（輪の半径を 1 とする）")
    ax.set_ylabel("y")
plt.tight_layout()
plt.show()
```

$m = 0, 1, 2$ では、1周したところで線がなめらかにつながります（$m$ が1増えるごとに、1周に収まる波が1つ増えます）。$m = 1.5$ では、出発点（$\phi = 0$）と1周後（$\phi = 2\pi$）の赤い点がずれていて、同じ場所で値が2つになってしまいます。これは許されません。

$m$ が違う $\Phi_m$ どうしは **直交** します（第1部 第11回の「違う固有値の固有関数は直交する」の例です）。数値積分で確かめます。

```python
phi_grid = np.linspace(0, 2 * np.pi, 2001)
ms = range(-2, 3)
overlap = np.array([[trapezoid(np.conj(np.exp(1j * m1 * phi_grid)) * np.exp(1j * m2 * phi_grid), phi_grid) / (2 * np.pi)
                     for m2 in ms] for m1 in ms])
np.set_printoptions(precision=3, suppress=True)
print("∫ Φ_m* Φ_m' dφ（行も列も m = -2, ..., 2）=\n", overlap.real)
```

対角（$m = m'$）は 1、それ以外は 0 です。

**半分の値について一言**：角運動量には、$\hbar/2$ のような $\hbar$ の半整数倍の値をとるもの（電子の **スピン**）もあります。それは、ここで見た「波動関数が角 $\phi$ で1周して元に戻る」という話からは出てこない種類の角運動量で、第19回「小さな磁石としての電子（スピン）」で扱います。この回の角運動量（空間を回る運動による角運動量。**軌道角運動量** といいます）は、いつも整数です。

### やってみよう

上の図のセルで `[0, 1, 2, 1.5]` を `[3, 4, 0.5, 2.25]` などに変えてみましょう。整数でない $m$ では、どれも1周でつながらないことを確かめてください。

## 大きさの2乗：$L^2 = \ell(\ell+1)\hbar^2$

### $\hat L^2$ は、第16回の $\Lambda$ そのもの

角運動量の大きさの2乗の演算子 $\hat L^2 = \hat L_x^2 + \hat L_y^2 + \hat L_z^2$ を球座標で書きかえると

$$
\hat L^2 = -\hbar^2\Lambda = -\hbar^2\left[\frac{1}{\sin\theta}\frac{\partial}{\partial\theta}\!\left(\sin\theta\frac{\partial}{\partial\theta}\right) + \frac{1}{\sin^2\theta}\frac{\partial^2}{\partial\phi^2}\right]
$$

となります（$\hat L_z$ と同じくさりの規則の計算ですが長いので、結果だけ使います）。第16回のラプラシアンのうち、向きの部分 $\Lambda$ そのものです。すると、第16回の向きの式 $\Lambda Y = -\ell(\ell+1)Y$ は

$$
\hat L^2\,Y = \ell(\ell+1)\hbar^2\,Y
$$

と書けます。**向きの式は、$\hat L^2$ の固有値の式だった** のです。$Y$ は角運動量の大きさが決まった状態で、その大きさの2乗が $\ell(\ell+1)\hbar^2$ です。$\ell$ は **方位量子数**（または軌道角運動量の量子数）と呼ばれます。

これで、第16回の遠心力の項の意味もはっきりします。第16回のラプラシアンは「距離の部分」$+ \Lambda/r^2$ だったので、運動エネルギーの演算子は

$$
-\frac{\hbar^2}{2m}\nabla^2 = \left(\text{距離の向きに動く運動エネルギー}\right) + \frac{\hat L^2}{2mr^2}
$$

と分かれます。最後の項は、古典の $L^2/(2mr^2)$ の $L^2$ を演算子 $\hat L^2$ に置きかえたもので、$Y$ にはたらくと $\ell(\ell+1)\hbar^2/(2mr^2)$ になります。

### $x$・$y$・$z$ のままで確かめる

球座標の式は結果だけ使ったので、代わりに、上で作った $x$・$y$・$z$ の演算子のままで確かめます。第16回で $\Lambda Y = -\ell(\ell+1)Y$ を確かめた $Y$ を、$\cos\theta = z/r$、$\sin\theta\,e^{i\phi} = (x + iy)/r$ を使って $x$・$y$・$z$ で書き、$\hat L^2$ と $\hat L_z$ をはたらかせて元の関数で割ります。

```python
r_xyz = sp.sqrt(x**2 + y**2 + z**2)
candidates = [
    ("1", sp.Integer(1)),
    ("cosθ = z/r", z / r_xyz),
    ("sinθ e^{iφ} = (x+iy)/r", (x + sp.I * y) / r_xyz),
    ("3cos²θ - 1", 3 * z**2 / r_xyz**2 - 1),
    ("sinθ cosθ e^{iφ}", (x + sp.I * y) * z / r_xyz**2),
    ("sin²θ e^{2iφ}", (x + sp.I * y)**2 / r_xyz**2),
    ("cos²θ（解でない）", z**2 / r_xyz**2),
]
for name, f in candidates:
    print(f"{name:24s}  L̂²f / f = {str(sp.simplify(L2_op(f) / f)):28s}  L̂z f / f = {sp.simplify(Lz_op(f) / f)}")
```

結果を読みます。

- 定数は $L^2 = 0$、$L_z = 0$。角運動量のない状態です（$\ell = 0$）
- $z/r$ と $(x + iy)/r$ は $L^2 = 2\hbar^2$ で $\ell = 1$。$L_z$ は $0$ と $\hbar$ で、$m = 0$ と $m = 1$ です
- $3\cos^2\theta - 1$、$\sin\theta\cos\theta\,e^{i\phi}$、$\sin^2\theta\,e^{2i\phi}$ は $L^2 = 6\hbar^2$ で $\ell = 2$。$m$ は $0, 1, 2$ です
- $\cos^2\theta$ では割った結果が $x, y, z$ を含み、固有関数ではありません

$e^{im\phi}$ の $m$ が、そのまま $L_z/\hbar$ になっていることに気づいたでしょうか。$\phi$ を含む部分は必ず $e^{im\phi}$ の形で、前の節の $\Phi_m$ です。

### $m$ は $-\ell$ から $\ell$ まで

1つの $\ell$ に、$m$ はいくつあるでしょうか。$L^2 = L_x^2 + L_y^2 + L_z^2$ なので、$L_x^2 + L_y^2$ の期待値は 0 以上で、$L_z^2$ は $L^2$ を超えられないはずです。$\hat L^2$ と $\hat L_z$ の両方の固有関数では

$$
m^2\hbar^2 \le \ell(\ell+1)\hbar^2
$$

です。$m$ は整数で、$\ell(\ell+1) < (\ell+1)^2$ なので、$|m| \le \ell$、つまり

$$
m = -\ell,\ -\ell+1,\ \dots,\ \ell - 1,\ \ell \qquad (2\ell + 1 \text{ 個})
$$

です。この $2\ell + 1$ 個が実際にすべて現れることは、結果だけ使います（上の表でも、$\ell = 2$ で $m = 0, 1, 2$ が出ました。負の $m$ は、$x + iy$ を $x - iy$ に変えれば作れます）。これが、第16回で結果だけ使った「1つの $\ell$ に $2\ell + 1$ 個」の中身です。$2\ell+1$ 個の状態は $L_z$ の値（角運動量の向き）だけが違うので、球のようにどの向きにも同じ形の位置エネルギーでは、同じエネルギーになります。

なお、$\ell$ がなぜ $0, 1, 2, \dots$ の整数だけで、$\lambda$ がなぜ $\ell(\ell+1)$ の形になるのかを、きちんと導くには、交換関係だけから固有値を求める方法（はしご演算子を使う方法）か、$\theta$ の式を級数で解く方法が要ります。どちらも長くなるので、この教材では結果だけ使います。代わりに、次の節で「なぜ $\ell^2$ ではないのか」を、不確定性関係から見ます。

### やってみよう

`candidates` に、$\ell = 3$ の $\sin^3\theta\,e^{3i\phi} = (x+iy)^3/r^3$ と、$\cos\theta\,(5\cos^2\theta - 3)$（$z$ と $r$ で書く）を足してみましょう。$L^2$ と $L_z$ はいくつになるでしょうか。

## 3つの成分は同時に決まらない

### 交換関係 $[\hat L_x, \hat L_y] = i\hbar\hat L_z$

位置と運動量が $[\hat x, \hat p] = i\hbar$ で交換しなかったように（第1部 第11回）、角運動量の成分どうしも交換しません。どんな関数 $F(x, y, z)$ にはたらかせても成り立つことを、SymPy で確かめます（`sp.Function` で、形を決めない関数を作ります）。

```python
F = sp.Function("F")(x, y, z)

def comm(A, B, f):
    """交換子 [A, B] f = A(B f) - B(A f)"""
    return A(B(f)) - B(A(f))

print("[L̂x, L̂y] F - iħ L̂z F =", sp.simplify(comm(Lx_op, Ly_op, F) - sp.I * hb * Lz_op(F)))
print("[L̂y, L̂z] F - iħ L̂x F =", sp.simplify(comm(Ly_op, Lz_op, F) - sp.I * hb * Lx_op(F)))
print("[L̂z, L̂x] F - iħ L̂y F =", sp.simplify(comm(Lz_op, Lx_op, F) - sp.I * hb * Ly_op(F)))
print("[L̂², L̂z] F =", sp.simplify(comm(L2_op, Lz_op, F)))
```

どれも 0 なので

$$
[\hat L_x, \hat L_y] = i\hbar\hat L_z, \qquad [\hat L_y, \hat L_z] = i\hbar\hat L_x, \qquad [\hat L_z, \hat L_x] = i\hbar\hat L_y, \qquad [\hat L^2, \hat L_z] = 0
$$

です（$x \to y \to z \to x$ と順に回した形になっています）。$\hat L^2$ は $\hat L_x$、$\hat L_y$ とも同じく交換します。

第1部 第13回「状態をベクトルで表す（重ね合わせと測定）」で、交換する量は同じ固有関数の組をもち、同時に決まった値をとれる、と見ました。ここから、

- $\hat L^2$ と $\hat L_z$ は交換するので、**両方が決まった値の状態** が作れる。それが $\ell$ と $m$ で番号を付けた $Y_\ell^m$
- $\hat L_x$、$\hat L_y$、$\hat L_z$ はたがいに交換しないので、一般に **2つの成分を同時に決めることはできない**

ことが分かります。ふつうは $z$ 成分を選びますが、これは「$z$ 軸」をどこに向けるかを決めただけで、どの向きを選んでもかまいません。なお、例外が1つあります。$\ell = 0$ の状態では、3つの成分すべてが 0 で決まっています（交換子 $i\hbar\hat L_z$ の期待値が 0 なので、次の不等式と矛盾しません）。

### ロバートソンの不等式で見る

第1部 第14回「位置と運動量は同時に決まらない（不確定性関係）」のロバートソンの不等式 $\Delta A\,\Delta B \ge \frac12|\langle[\hat A, \hat B]\rangle|$ を、$L_x$ と $L_y$ に使うと

$$
\Delta L_x\,\Delta L_y \ge \frac{\hbar}{2}\,\bigl|\langle L_z\rangle\bigr|
$$

です。$Y_\ell^m$ の状態では $\langle L_z\rangle = m\hbar$ なので、$m \ne 0$ なら $L_x$ と $L_y$ は必ずばらつきます。

ばらつきの大きさを見積もります。$Y_\ell^m$ を $z$ 軸のまわりに角 $\alpha$ だけ回すと、$e^{im\phi}$ が $e^{im(\phi - \alpha)}$ になり、全体に定数 $e^{-im\alpha}$ が掛かるだけです。全体に掛かる定数は確率にも期待値にも効かないので、$Y_\ell^m$ の状態は、$z$ 軸のまわりに回しても **状態として同じ** です（確率の分布 $|Y|^2$ が変わらないだけでなく、波の位相の模様も、回した後で同じ形に戻ります）。$90°$ 回すと $x$ の向きが $y$ の向きに移るので $\langle L_x^2\rangle = \langle L_y^2\rangle$、$180°$ 回すと $L_x$ が $-L_x$ になるので $\langle L_x\rangle = -\langle L_x\rangle$、つまり $\langle L_x\rangle = 0$ です（$L_y$ も同じ）。$\langle L_x^2\rangle + \langle L_y^2\rangle = \langle L^2\rangle - \langle L_z^2\rangle$ から

$$
(\Delta L_x)^2 = (\Delta L_y)^2 = \frac{\ell(\ell+1) - m^2}{2}\,\hbar^2
$$

です。不等式は $\dfrac{\ell(\ell+1) - m^2}{2}\hbar^2 \ge \dfrac{|m|}{2}\hbar^2$、つまり $\ell(\ell+1) \ge |m|(|m|+1)$ で、$|m| \le \ell$ なら確かに成り立ち、$|m| = \ell$ でちょうど等号になります。

### なぜ $\ell^2$ ではなく $\ell(\ell+1)$ なのか

もし $L^2$ が $\ell^2\hbar^2$ だったとすると、$m = \ell$ の状態では $L_z^2 = L^2$ で、$L_x^2 + L_y^2$ の期待値が 0、つまり $L_x = L_y = 0$ と、3つの成分がすべて決まってしまいます。ところが上の不等式は、$m = \ell \ne 0$ なら $\Delta L_x\,\Delta L_y \ge \ell\hbar^2/2 > 0$ を要求します。これは矛盾です。

実際の値 $\ell(\ell+1)\hbar^2 = \ell^2\hbar^2 + \ell\hbar^2$ では、$m = \ell$ でも $\langle L_x^2 + L_y^2\rangle = \ell\hbar^2$ だけ「横の成分」が残ります。この余りが、不確定性関係が要求する分です。**角運動量のベクトルは、ちょうど $z$ 軸の向きを指すことができない** のです。

### $\ell = 1$ を $3\times3$ の行列で見る

第1部 第12回「数学：行列と固有値を急ぎ足で」で、関数をベクトルと見ると、演算子は行列になることを見ました。$\ell = 1$ の3つの状態 $Y_1^{1}$、$Y_1^{0}$、$Y_1^{-1}$ を並べたベクトルで考えると、角運動量の演算子は $3\times3$ の行列になります。行列の成分は内積 $\int\!\!\int Y_1^{m*}\,(\hat L_x Y_1^{m'})\sin\theta\,d\theta\,d\phi$ で、球の表面での数値積分で求められます。$\ell = 1$ の $Y$（後の節で表にします）を $x$・$y$・$z$ で書くと

$$
Y_1^{1} = -\sqrt{\frac{3}{8\pi}}\,\frac{x + iy}{r}, \qquad Y_1^{0} = \sqrt{\frac{3}{4\pi}}\,\frac{z}{r}, \qquad Y_1^{-1} = \sqrt{\frac{3}{8\pi}}\,\frac{x - iy}{r}
$$

です（前の係数は規格化のため、$Y_1^1$ の前の負の符号は慣習で付けるものです）。

```python
Y1_xyz = [-sp.sqrt(3 / (8 * sp.pi)) * (x + sp.I * y) / r_xyz,     # m = +1
          sp.sqrt(3 / (4 * sp.pi)) * z / r_xyz,                    # m = 0
          sp.sqrt(3 / (8 * sp.pi)) * (x - sp.I * y) / r_xyz]       # m = -1

# 球の表面（r = 1）の点の格子
theta_g = np.linspace(0, np.pi, 401)
phi_g = np.linspace(0, 2 * np.pi, 401)
TH, PH = np.meshgrid(theta_g, phi_g, indexing="ij")
X_g, Y_g, Z_g = np.sin(TH) * np.cos(PH), np.sin(TH) * np.sin(PH), np.cos(TH)

def on_sphere(expr):
    """SymPy の式（x, y, z の関数）を、球の表面の格子の上の数値の配列にする（ħ = 1 とする）"""
    fn = sp.lambdify((x, y, z), expr.subs(hb, 1), "numpy")
    return np.broadcast_to(fn(X_g, Y_g, Z_g), TH.shape).astype(complex)

def sphere_integral(values):
    """球の表面での積分 ∫∫ (values) sinθ dθ dφ（台形の数値積分）"""
    return trapezoid(trapezoid(values * np.sin(TH), phi_g, axis=1), theta_g)

def matrix_of(op):
    """演算子 op の、Y_1^m（m = 1, 0, -1）で作った 3×3 の行列（ħ を単位にする）"""
    Yv = [on_sphere(f) for f in Y1_xyz]
    return np.array([[sphere_integral(np.conj(Yv[i]) * on_sphere(op(Y1_xyz[j]))) for j in range(3)] for i in range(3)])

Lx_mat, Ly_mat, Lz_mat = matrix_of(Lx_op), matrix_of(Ly_op), matrix_of(Lz_op)
print("Lx / ħ =\n", np.round(Lx_mat, 4))
print("Ly / ħ =\n", np.round(Ly_mat, 4))
print("Lz / ħ =\n", np.round(Lz_mat, 4))
```

数値積分なので小さな誤差はありますが、$\hat L_z$ は対角に $1, 0, -1$（$m$ の値）が並んだ行列、$\hat L_x$ と $\hat L_y$ は $1/\sqrt2 \approx 0.7071$ が並んだ行列になりました。きれいな形に丸めた行列を作って、交換関係と固有値を確かめます。

```python
s2 = 1 / np.sqrt(2)
Lx1 = s2 * np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=complex)      # ħ を単位にする
Ly1 = s2 * np.array([[0, -1j, 0], [1j, 0, -1j], [0, 1j, 0]])
Lz1 = np.diag([1, 0, -1]).astype(complex)
print("数値積分の行列との差の最大 =", max(np.abs(Lx_mat - Lx1).max(), np.abs(Ly_mat - Ly1).max(), np.abs(Lz_mat - Lz1).max()))
print("[Lx, Ly] = i Lz か →", np.allclose(Lx1 @ Ly1 - Ly1 @ Lx1, 1j * Lz1))
print("L² = Lx² + Ly² + Lz² =\n", (Lx1 @ Lx1 + Ly1 @ Ly1 + Lz1 @ Lz1).real)
for name, Lm in [("Lx", Lx1), ("Ly", Ly1), ("Lz", Lz1)]:
    print(f"{name} の固有値 =", np.round(eigh(Lm, eigvals_only=True), 6))
```

- $L^2 = 2\hbar^2$ の単位行列で、3つの状態のどれでも $\ell(\ell+1)\hbar^2 = 2\hbar^2$ です
- $L_x$、$L_y$、$L_z$ の固有値は、どれも $-\hbar, 0, \hbar$ です。$z$ の向きは特別ではなく、**どの向きの成分を測っても、出る値は $-\hbar, 0, \hbar$ のどれか** です

では、$L_z = \hbar$（$m = 1$）の状態で $L_x$ を測ると、何が出るでしょうか。第1部 第13回のボルンの規則（$L_x$ の固有ベクトルとの内積の絶対値の2乗が、その値が出る確率）で計算します。

```python
state_m1 = np.array([1, 0, 0], dtype=complex)        # m = 1（Lz = ħ）の状態
vals, vecs = eigh(Lx1)
for k in range(3):
    prob = abs(np.vdot(vecs[:, k], state_m1))**2
    print(f"Lx = {vals[k]:+.0f} ħ が出る確率 = {prob:.3f}")
mean_Lx = np.vdot(state_m1, Lx1 @ state_m1).real
mean_Lx2 = np.vdot(state_m1, Lx1 @ Lx1 @ state_m1).real
print(f"<Lx> = {mean_Lx:.3f} ħ、ΔLx = {np.sqrt(mean_Lx2 - mean_Lx**2):.4f} ħ（式では √((2 - 1)/2) = {np.sqrt(0.5):.4f}）")
```

$L_z$ が $\hbar$ にぴったり決まっている状態でも、$L_x$ は $-\hbar$、$0$、$\hbar$ が $1/4$、$1/2$、$1/4$ の確率でばらつきます。平均は 0、ばらつきは $\Delta L_x = \hbar/\sqrt2$ で、上で導いた $\sqrt{(\ell(\ell+1) - m^2)/2}\,\hbar$ と合います。

### やってみよう

`state_m1` を $m = 0$ の状態 `[0, 1, 0]` に変えると、$L_x$ の値はどんな確率で出るでしょうか。$\Delta L_x$ は式 $\sqrt{(\ell(\ell+1) - m^2)/2}\,\hbar$ と合うでしょうか。

## ベクトル模型：円錐の上の矢

ここまでのことを1枚の図にまとめます。角運動量を、長さ $\sqrt{\ell(\ell+1)}\,\hbar$ の矢で表し、その $z$ 成分を $m\hbar$ にします。$x$ と $y$ の成分は決まっていないので、矢は「$z$ 軸のまわりの円錐の上の、どこか」にあるように描きます。これを **ベクトル模型** といいます。$\ell = 2$ で描きます（長さ $\sqrt6\,\hbar \approx 2.45\,\hbar$、$m = -2, \dots, 2$）。

```python
ell = 2
L_len = np.sqrt(ell * (ell + 1))                   # 矢の長さ [ħ]
fig = plt.figure(figsize=(11, 5.5))
ax = fig.add_subplot(1, 2, 1, projection="3d")
ang = np.linspace(0, 2 * np.pi, 100)
for m in range(-ell, ell + 1):
    rad = np.sqrt(L_len**2 - m**2)                 # 円錐の口の半径（横の成分の大きさ）[ħ]
    ax.plot(rad * np.cos(ang), rad * np.sin(ang), m * np.ones_like(ang), color=f"C{m + ell}")
    for a0 in np.linspace(0, 2 * np.pi, 6, endpoint=False):     # 円錐の上の矢を何本か
        ax.plot([0, rad * np.cos(a0)], [0, rad * np.sin(a0)], [0, m], color=f"C{m + ell}", lw=0.8, alpha=0.6)
    ax.text(rad + 0.2, 0, m, f"m = {m}", color=f"C{m + ell}")
ax.plot([0, 0], [0, 0], [-3, 3], "k--", lw=1)
ax.set_xlabel("$L_x$ [ħ]")
ax.set_ylabel("$L_y$ [ħ]")
ax.set_zlabel("$L_z$ [ħ]")
ax.set_title(f"ℓ = {ell}：矢の長さ √{ell * (ell + 1)} ħ ≈ {L_len:.2f} ħ")

# 横から見た図（L_z と、横の成分の大きさ）
ax2 = fig.add_subplot(1, 2, 2)
circ = np.linspace(-np.pi / 2, np.pi / 2, 200)
ax2.plot(L_len * np.cos(circ), L_len * np.sin(circ), "k:", lw=1, label=f"半径 √{ell * (ell + 1)} の円")
for m in range(-ell, ell + 1):
    rad = np.sqrt(L_len**2 - m**2)
    ax2.annotate("", xy=(rad, m), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=f"C{m + ell}", lw=2))
    ax2.axhline(m, color=f"C{m + ell}", lw=0.5, ls="--")
    ax2.text(rad + 0.05, m + 0.1, f"m = {m}", color=f"C{m + ell}")
ax2.set_xlim(0, 3.2)
ax2.set_aspect("equal")
ax2.set_xlabel(r"横の成分の大きさ $\sqrt{L_x^2 + L_y^2}$ [ħ]")
ax2.set_ylabel("$L_z$ [ħ]")
ax2.set_title("横から見ると")
ax2.legend(loc="lower right")
plt.tight_layout()
plt.show()
```

$m = 2$ の矢でも、$z$ 軸からは傾いています。$z$ 軸と矢の間の角 $\alpha$ は $\cos\alpha = m/\sqrt{\ell(\ell+1)}$ で決まります。いちばん $z$ 軸に近い $m = \ell$ の角を、$\ell$ を変えて計算します。

```python
for ell_k in [1, 2, 3, 10, 100, 10**6]:
    alpha = np.degrees(np.arccos(ell_k / np.sqrt(ell_k * (ell_k + 1))))
    print(f"ℓ = {ell_k:>7}：m = ℓ の矢と z 軸の角 = {alpha:.4f}°")
```

$\ell = 1$ では 45°、$\ell = 2$ では約 35° で、大きく傾いています。$\ell$ が大きくなると角は小さくなり（およそ $1/\sqrt{\ell}$ ラジアン）、$\ell = 10^6$ では 0.06° ほどです。地球の公転のように $\ell$ が $10^{74}$ ほどもあれば、角運動量は古典力学のとおり「1つの向きを指すベクトル」とみなしてかまいません。

この図を読むときの注意が2つあります。

- 矢が円錐の上をくるくる回っている（すりこぎ運動をしている）わけではありません。$L_x$、$L_y$ が決まった値をもたないことを「円錐の上のどこか」と絵で表しているだけで、$L_x$ を測れば、上で見たように $-\ell\hbar, \dots, \ell\hbar$ のどれかの値が確率で出ます
- 矢の長さ $\sqrt{\ell(\ell+1)}\,\hbar$ は、$L^2$ の固有値の平方根です。どの向きの成分を測っても、出る値の最大は $\ell\hbar$ で、$\sqrt{\ell(\ell+1)}\,\hbar$ にはなりません

### やってみよう

ベクトル模型の図のセルで `ell = 2` を `1` や `3` に変えてみましょう。円錐の数（$2\ell + 1$）と、いちばん上の矢の傾きがどう変わるかを見てください。

## 球面調和関数 $Y_\ell^m$

### 形を表にする

$\hat L^2$ と $\hat L_z$ の両方の固有関数で、球の表面で規格化したものを **球面調和関数** といい、$Y_\ell^m(\theta, \phi)$ と書きます。$\phi$ の部分は $e^{im\phi}$ と決まっているので、$\theta$ の部分（**ルジャンドル陪関数** と呼ばれる関数。導き方は省き、結果だけ使います）を掛けた

$$
Y_\ell^m(\theta, \phi) = (\text{規格化の定数}) \times (\theta \text{ の関数}) \times e^{im\phi}
$$

の形です。$\ell = 0, 1, 2$ を表にします（前の負の符号は、物理でよく使う慣習で付けるものです。符号を変えても、固有関数であることや確率は変わりません）。

| $\ell$ | $m$ | $Y_\ell^m(\theta, \phi)$ |
|---|---|---|
| 0 | 0 | $\dfrac{1}{\sqrt{4\pi}}$ |
| 1 | 0 | $\sqrt{\dfrac{3}{4\pi}}\cos\theta$ |
| 1 | $\pm1$ | $\mp\sqrt{\dfrac{3}{8\pi}}\sin\theta\,e^{\pm i\phi}$ |
| 2 | 0 | $\sqrt{\dfrac{5}{16\pi}}\,(3\cos^2\theta - 1)$ |
| 2 | $\pm1$ | $\mp\sqrt{\dfrac{15}{8\pi}}\sin\theta\cos\theta\,e^{\pm i\phi}$ |
| 2 | $\pm2$ | $\sqrt{\dfrac{15}{32\pi}}\sin^2\theta\,e^{\pm 2i\phi}$ |

$\theta$ の部分は、$\cos\theta$ と $\sin\theta$ の $\ell$ 次の式になっています。

### SciPy で計算する（関数の名前が版で違うことに注意）

SciPy には球面調和関数の関数があります。ただし、**版によって名前と引数の順番が違います**。

- SciPy 1.15 から：`sph_harm_y(ℓ, m, θ, φ)`。$\theta$ が $z$ 軸から測った角、$\phi$ が $z$ 軸のまわりの角で、この教材と同じ
- それより古い版：`sph_harm(m, ℓ, φ, θ)`。$m$ と $\ell$ の順番が逆で、しかも **角の名前が逆**（1つ目の角が $z$ 軸のまわりの角）。`sph_harm` は SciPy 1.15 で「使わないでほしい（非推奨）」となり、1.17 で取り除かれたので、新しい版では使えません

Colab に入っている SciPy の版はときどき変わるので、どちらでも動くように、使える方を選ぶ関数 `Ylm(l, m, theta, phi)` を作ります（`try` は「まず試し、だめ（`ImportError`、読みこめない）なら `except` の中を使う」という書き方です）。そのあと、上の表の式と比べて、角の順番を取り違えていないかを確かめます。

```python
import scipy
print("SciPy の版：", scipy.__version__)
try:
    from scipy.special import sph_harm_y            # SciPy 1.15 から
    def Ylm(l, m, theta, phi):
        """球面調和関数 Y_l^m(θ, φ)。θ は z 軸から測った角、φ は z 軸のまわりの角"""
        return sph_harm_y(l, m, theta, phi)
    print("sph_harm_y を使います")
except ImportError:
    from scipy.special import sph_harm              # 古い版
    def Ylm(l, m, theta, phi):
        """球面調和関数 Y_l^m(θ, φ)（古い sph_harm は引数の順番と角の名前が逆）"""
        return sph_harm(m, l, phi, theta)
    print("sph_harm を使います")

# 表の式と比べる
th_t, ph_t = 0.7, 2.1                               # 適当な向き [rad]
table = {(0, 0): 1 / np.sqrt(4 * np.pi),
         (1, 0): np.sqrt(3 / (4 * np.pi)) * np.cos(th_t),
         (1, 1): -np.sqrt(3 / (8 * np.pi)) * np.sin(th_t) * np.exp(1j * ph_t),
         (1, -1): np.sqrt(3 / (8 * np.pi)) * np.sin(th_t) * np.exp(-1j * ph_t),
         (2, 0): np.sqrt(5 / (16 * np.pi)) * (3 * np.cos(th_t)**2 - 1),
         (2, 1): -np.sqrt(15 / (8 * np.pi)) * np.sin(th_t) * np.cos(th_t) * np.exp(1j * ph_t),
         (2, 2): np.sqrt(15 / (32 * np.pi)) * np.sin(th_t)**2 * np.exp(2j * ph_t)}
for (l, m), val in table.items():
    print(f"Y_{l}^{m:+d}：SciPy {complex(Ylm(l, m, th_t, ph_t)):.5f}、表の式 {complex(val):.5f}")
```

どの $Y$ も表の式と一致しました。

### 規格化と直交を数値積分で確かめる

球面調和関数は、球の表面で

$$
\int_0^{2\pi}\!\!\int_0^{\pi} Y_\ell^{m*}(\theta, \phi)\,Y_{\ell'}^{m'}(\theta, \phi)\,\sin\theta\,d\theta\,d\phi = \begin{cases} 1 & (\ell = \ell' \text{ かつ } m = m') \\ 0 & (\text{それ以外}) \end{cases}
$$

を満たします（$\sin\theta\,d\theta\,d\phi$ は第16回の体積要素の、向きの部分です）。$\ell = 0$ から $3$ までの 16 個すべての組で確かめます。

```python
lm_list = [(l, m) for l in range(4) for m in range(-l, l + 1)]
Y_vals = [Ylm(l, m, TH, PH) for (l, m) in lm_list]          # 上で作った球の表面の格子（401 × 401 点）を使う
G = np.array([[sphere_integral(np.conj(Ya) * Yb) for Yb in Y_vals] for Ya in Y_vals])
print("組の数：", len(lm_list))
print(f"対角（規格化）の 1 からのずれの最大 = {np.abs(np.diag(G) - 1).max():.2e}")
print(f"対角でない所（直交）の絶対値の最大 = {np.abs(G - np.diag(np.diag(G))).max():.2e}")

plt.figure(figsize=(5.5, 4.5))
plt.imshow(np.abs(G), cmap="viridis")
plt.colorbar(label="|∫∫ Y* Y' sinθ dθ dφ|（単位なし）")
labels = [f"{l},{m}" for (l, m) in lm_list]
plt.xticks(range(len(lm_list)), labels, rotation=90, fontsize=7)
plt.yticks(range(len(lm_list)), labels, fontsize=7)
plt.xlabel("(ℓ', m')")
plt.ylabel("(ℓ, m)")
plt.title("球面調和関数どうしの内積")
plt.tight_layout()
plt.show()
```

対角だけが 1 の、単位行列の形になりました。違う $\ell$ や違う $m$ の $Y$ どうしは直交しています（どちらも、エルミートな演算子 $\hat L^2$、$\hat L_z$ の違う固有値の固有関数だからです）。

数値積分なので、規格化のずれが少し残ります。$\theta$ の刻みの数を変えて、ずれがどう変わるかを見ます（$\phi$ の向きは1周で元に戻る関数なので、台形の積分がとても正確で、ずれはほとんど $\theta$ の刻みから来ます）。

```python
for n_th in [51, 101, 201, 401, 801]:
    th_n = np.linspace(0, np.pi, n_th)
    errs = []
    for m in [0, 1]:
        Y_test = Ylm(3, m, th_n, 0.0)                 # Y_3^m の θ の部分（|Y|² は φ によらない）
        errs.append(2 * np.pi * trapezoid(np.abs(Y_test)**2 * np.sin(th_n), th_n) - 1)
    print(f"θ の点の数 {n_th:4d}：Y_3^0 のずれ {errs[0]:+.2e}、Y_3^1 のずれ {errs[1]:+.2e}")
```

$Y_3^0$ では、点の数を2倍にすると、ずれはおよそ 1/4 になります（台形の数値積分の誤差は、ふつうは刻みの2乗に比例します）。$Y_3^1$ ではもっと速く、およそ 1/16 ずつ小さくなります。$m \ne 0$ の $Y$ は北極と南極で 0 になり、積分する関数 $|Y|^2\sin\theta$ の傾きが両端で 0 になるので、台形の積分の誤差のいちばん大きな部分が消えるためです。上の 16 個の組のずれ（$10^{-5}$ ほど）は、主に $m = 0$ の $Y$ から来ています。

### やってみよう

`lm_list` の `range(4)` を `range(6)` にして、$\ell = 5$ まで（36 個）の組で直交を確かめてみましょう。

## 形を見る：s・p・d

### 確率の分布 $|Y_\ell^m|^2$ は、$z$ 軸のまわりに回しても同じ

まず、確率の分布 $|Y_\ell^m|^2$ を描きます。$|e^{im\phi}|^2 = 1$ なので、$|Y_\ell^m|^2$ は $\phi$ によらず、$z$ 軸のまわりに回しても同じ形です。そこで、$x$–$z$ の面での切り口を描けば十分です。中心から $\theta$ の向きに、長さ $|Y_\ell^m(\theta)|^2$ の点を打って線にします（このような図を **極の図** といいます。中心からの距離が、その向きの値の大きさを表します）。

```python
th_full = np.linspace(0, 2 * np.pi, 721)            # x-z の面で1周（θ > π は反対側 φ = π の半分）
th_eff = np.arccos(np.cos(th_full))                 # z 軸から測った角（0〜π）に直す
fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
for ax, l in zip(axes, [0, 1, 2]):
    for m in range(0, l + 1):
        dens = np.abs(Ylm(l, m, th_eff, 0.0))**2   # |Y|²（φ によらない）
        ax.plot(dens * np.sin(th_full), dens * np.cos(th_full), lw=2, label=f"m = ±{m}" if m else "m = 0")
    ax.axhline(0, color="gray", lw=0.5)
    ax.axvline(0, color="gray", lw=0.5)
    ax.set_aspect("equal")
    ax.set_xlabel("x の向き（長さは |Y|²、単位なし）")
    ax.set_ylabel("z の向き")
    ax.set_title(f"ℓ = {l}（{'spd'[l]}）の |Y|² の x-z 面での切り口")
    ax.legend(loc="upper right", fontsize=9)
plt.tight_layout()
plt.show()
```

- $\ell = 0$（s）：円。どの向きにも同じで、角運動量 0 の状態は球のように丸い
- $\ell = 1$（p）：$m = 0$ は $z$ の向きに伸びた2つの玉（$\cos^2\theta$）。$m = \pm1$ は横に広がった形（$\sin^2\theta$）で、$z$ 軸のまわりに回すと **ドーナツ** の形です
- $\ell = 2$（d）：$m = 0$ は $z$ の向きの2つの玉と、まわりの小さな輪。$|m|$ が大きいほど、赤道（$\theta = 90°$）のほうに寄ります

$|m|$ が大きいほど $z$ 軸から離れた所に分布が寄るのは、ベクトル模型で $|m|$ が大きいほど矢が $z$ 軸に近い（回る面が $x$–$y$ の面に近い）ことと合っています。粒子が $x$–$y$ の面の中を回っていれば、粒子は赤道のあたりにいるはずだからです。

s・p・d は、化学の軌道の記号と同じです。$\ell = 0, 1, 2, 3$ を s・p・d・f と呼ぶのは、原子の光のスペクトルの線の見え方の呼び名（sharp、principal、diffuse、fundamental）から来た歴史的な名前です。

### 化学の軌道の形：$e^{\pm im\phi}$ を足し合わせて実数にする

化学の教科書の p 軌道は、$z$ の向きの $p_z$ のほかに、$x$ の向きの $p_x$、$y$ の向きの $p_y$ があり、どれも「2つの玉」の形でした。上の $m = \pm1$ のドーナツとは違います。これは、$Y_1^{1}$ と $Y_1^{-1}$ を足し合わせて、実数の関数にしたものです。

$$
p_x = \frac{Y_1^{-1} - Y_1^{1}}{\sqrt2} = \sqrt{\frac{3}{4\pi}}\sin\theta\cos\phi = \sqrt{\frac{3}{4\pi}}\,\frac{x}{r}, \qquad
p_y = \frac{i\,(Y_1^{-1} + Y_1^{1})}{\sqrt2} = \sqrt{\frac{3}{4\pi}}\,\frac{y}{r}, \qquad
p_z = Y_1^0 = \sqrt{\frac{3}{4\pi}}\,\frac{z}{r}
$$

同じ $\ell$ の $Y$ を足し合わせたものは、やはり $\hat L^2$ の固有関数（$L^2 = \ell(\ell+1)\hbar^2$）です。ただし、$m = +1$ と $m = -1$ が混ざるので、$\hat L_z$ の固有関数ではなくなります（$p_x$ の状態で $L_z$ を測ると、$+\hbar$ と $-\hbar$ が半分ずつの確率で出ます）。$p_x$ が $x$ 軸を向いた形なのは、$p_x$ が「$x$ 軸のまわりの成分 $L_x$ が 0 の状態」だからです（上の行列で、$L_x$ の固有値 0 の固有ベクトルを見てみてください）。

$\ell = 2$ でも同じように、$m$ と $-m$ を組にして実数にすると、d 軌道の5つの形（$d_{z^2}$、$d_{xz}$、$d_{yz}$、$d_{x^2-y^2}$、$d_{xy}$）になります。一般に、$m > 0$ について $\sqrt2\,(-1)^m\,\mathrm{Re}\,Y_\ell^m$ と $\sqrt2\,(-1)^m\,\mathrm{Im}\,Y_\ell^m$ が、規格化された実数の組み合わせです。中心から各向きに、長さ $|Y|$ の点を打った面を描き、$Y$ が正の所を赤、負の所を青で塗ります。

```python
def real_Y(l, m, theta, phi):
    """実数の球面調和関数（化学の軌道の向きの部分）。m > 0 は cos 型、m < 0 は sin 型"""
    if m == 0:
        return Ylm(l, 0, theta, phi).real
    Y = Ylm(l, abs(m), theta, phi)
    return np.sqrt(2) * (-1)**m * (Y.real if m > 0 else Y.imag)

orbitals = [("s", 0, 0),
            ("$p_x$", 1, 1), ("$p_y$", 1, -1), ("$p_z$", 1, 0),
            ("$d_{z^2}$", 2, 0), ("$d_{xz}$", 2, 1), ("$d_{yz}$", 2, -1), ("$d_{x^2-y^2}$", 2, 2), ("$d_{xy}$", 2, -2)]
th_p = np.linspace(0, np.pi, 60)
ph_p = np.linspace(0, 2 * np.pi, 120)
THp, PHp = np.meshgrid(th_p, ph_p, indexing="ij")

fig = plt.figure(figsize=(15, 9))
for k, (name, l, m) in enumerate(orbitals):
    Yr = real_Y(l, m, THp, PHp)
    rad = np.abs(Yr)                                # 中心からの距離 = |Y|
    Xs, Ys, Zs = rad * np.sin(THp) * np.cos(PHp), rad * np.sin(THp) * np.sin(PHp), rad * np.cos(THp)
    colors = np.where(Yr[..., None] >= 0, [0.85, 0.2, 0.2, 1.0], [0.2, 0.35, 0.85, 1.0])   # 正は赤、負は青
    ax = fig.add_subplot(3, 5, [1, 6, 7, 8, 11, 12, 13, 14, 15][k], projection="3d")
    ax.plot_surface(Xs, Ys, Zs, facecolors=colors, linewidth=0, antialiased=False, shade=True)
    lim = 0.55
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(-lim, lim)
    ax.set_box_aspect((1, 1, 1))
    for vec, lab in [((1, 0, 0), "x"), ((0, 1, 0), "y"), ((0, 0, 1), "z")]:   # 座標軸を細い線で描く
        ax.plot([-lim * vec[0], lim * vec[0]], [-lim * vec[1], lim * vec[1]], [-lim * vec[2], lim * vec[2]], "k-", lw=0.6)
        ax.text(lim * vec[0] * 1.1, lim * vec[1] * 1.1, lim * vec[2] * 1.1, lab)
    ax.set_axis_off()                               # 箱と目盛りは消す
    ax.set_title(f"{name}（ℓ = {l}）")
plt.suptitle("実数の球面調和関数の形（中心からの距離 = |Y|、赤は正、青は負）")
plt.show()
```

1段目が s、2段目が p の3つ、3段目が d の5つです。化学の教科書の軌道の絵と同じ形が出てきました。

数えてみると、$Y$ の符号が変わる面（値が 0 になる面。**節**）の数が $\ell$ と同じです。s は節なし、p は平面が1枚（$p_z$ なら $x$–$y$ の面）、d は2枚（$d_{xy}$ なら $x$–$z$ と $y$–$z$ の面、$d_{z^2}$ なら2つの円錐の面）です。1次元の箱で、状態の番号が上がるほど節が増えたのと同じく、角運動量が大きいほど、向きによる波の振れが細かくなります。

ここで描いたのは、波動関数の **向きの部分** だけです。原子の中の電子の本当の軌道は、これに距離の部分 $R(r)$ を掛けたもので、その $R(r)$ がどんな形かは、第18回「水素原子」で求めます。

### やってみよう

`orbitals` に $\ell = 3$（f）の `("f, m=0", 3, 0)` などを足してみましょう（図の並べ方の `[1, 6, 7, ...]` と `fig.add_subplot(3, 5, ...)` も、足した数に合わせて直す必要があります。行を 4 にして、位置 16 から並べるのが簡単です）。節の面はいくつあるでしょうか。

## 実例：一酸化炭素の分子が回る音（電波）で、星の生まれる場所を見る

角運動量がとびとびであることは、分子の回転にそのまま表れます。2つの原子が棒でつながったような分子（2原子分子）が、重心のまわりに回ることを考えます。回転のエネルギーは古典力学では $L^2/(2I)$ です（$I$ は慣性モーメント。2つの原子の質量 $m_1$、$m_2$ と距離 $d$ から $I = \mu d^2$、$\mu = m_1m_2/(m_1 + m_2)$ は **換算質量**）。量子力学では $L^2$ を $\ell(\ell+1)\hbar^2$ にして

$$
E_\ell = \frac{\ell(\ell+1)\hbar^2}{2I} \qquad (\ell = 0, 1, 2, \dots)
$$

になります（分子の回転では、$\ell$ の代わりに $J$ と書くことが多いです。分子は伸び縮みしない棒とみなしています）。分子が光（電波）を出したり吸ったりして回転の段を移るのは、$\ell$ が1つ変わるときだけです（結果だけ使います。分子が電気の偏り（電気双極子）をもつ場合で、窒素 $\mathrm{N_2}$ や水素 $\mathrm{H_2}$ のように偏りのない分子は、この電波を出しません）。$\ell \to \ell - 1$ の光のエネルギーは

$$
E_\ell - E_{\ell-1} = \frac{\hbar^2}{2I}\bigl[\ell(\ell+1) - (\ell-1)\ell\bigr] = \frac{\hbar^2\ell}{I}
$$

で、振動数は $\nu = \ell\,\hbar/(2\pi I)$ と、$\ell$ に比例して等間隔に並びます。

一酸化炭素 CO（炭素 12 と酸素 16）で計算します。原子の質量は 12 u と 15.995 u、原子の間の距離は約 0.1128 nm です（振動していないとしたときの釣り合いの距離。NIST の2原子分子の定数の表の値 0.1128323 nm）。

```python
m_C, m_O = 12.000 * u_mass, 15.995 * u_mass        # 炭素 12 と酸素 16 の原子の質量 [kg]
d_CO = 0.1128e-9                                   # C と O の距離 [m]
mu_CO = m_C * m_O / (m_C + m_O)                    # 換算質量 [kg]
I_CO = mu_CO * d_CO**2                             # 慣性モーメント [kg·m²]
print(f"換算質量 = {mu_CO / u_mass:.3f} u、慣性モーメント I = {I_CO:.3e} kg·m²")
measured = {1: 115.271, 2: 230.538, 3: 345.796}    # 観測された振動数 [GHz]（電波天文学でよく使われる値）
for l in range(1, 4):
    nu = l * hbar / (2 * np.pi * I_CO)             # ℓ → ℓ-1 の振動数 [Hz]
    print(f"ℓ = {l} → {l - 1}：計算 {nu / 1e9:.1f} GHz、観測 {measured[l]:.3f} GHz、波長 {c / nu * 1e3:.2f} mm")
```

単位を確かめます。$\hbar/I$ は $\mathrm{J\,s}/(\mathrm{kg\,m^2}) = (\mathrm{kg\,m^2/s^2})\,\mathrm{s}/(\mathrm{kg\,m^2}) = 1/\mathrm{s}$ で、振動数の単位です。

計算は約 116 GHz、232 GHz、348 GHz で、観測の 115.271 GHz、230.538 GHz、345.796 GHz と 0.5 % ほどで合います（ずれの主な原因は、分子がいちばん低い状態でも少し振動していること（第1部 第10回「量子の振動（調和振動子）：エネルギーが等間隔に並ぶ」のゼロ点振動）です。回転の電波が実際に感じる距離は、振動で揺れる距離の平均で、ここで使った釣り合いの距離より少し長くなります。例題4で、観測から逆に距離を求めます）。間隔がほぼ等しく、$1 : 2 : 3$ に並ぶのは、$\ell(\ell+1)$ の差が $2\ell$ になるからで、もし $L^2$ が $\ell^2\hbar^2$ なら差は $2\ell - 1$ で $1 : 3 : 5$ になってしまいます。分子の回転の電波は、$\ell(\ell+1)$ を確かめる実験にもなっています。

波長は約 2.6 mm（ミリ波）です。宇宙で星が生まれる冷たいガスの雲は、ほとんどが水素の分子 $\mathrm{H_2}$ ですが、$\mathrm{H_2}$ は上に書いたとおりこの種類の電波を出さず、温度 10 K ほどの雲ではほとんど光りません。そこで、雲に少し混ざっている CO の 115 GHz の電波を電波望遠鏡でとらえて、雲がどこにどれだけあるかを地図にしています。チリの ALMA（アルマ）望遠鏡などが、この電波で観測しています。

回転の段のエネルギーも図にしておきます。

```python
E_unit = hbar**2 / (2 * I_CO)                      # ħ²/(2I) [J]
fig, ax = plt.subplots(figsize=(6, 5))
for l in range(6):
    E_l = l * (l + 1) * E_unit / (h * 1e9)         # エネルギーを振動数 E/h の単位 [GHz] で
    ax.hlines(E_l, 0, 1, lw=2)
    ax.text(1.05, E_l, f"ℓ = {l}（{2 * l + 1} 個の状態）", va="center")
    if l >= 1:
        E_prev = (l - 1) * l * E_unit / (h * 1e9)
        ax.annotate("", xy=(0.15 + 0.12 * l, E_prev), xytext=(0.15 + 0.12 * l, E_l),
                    arrowprops=dict(arrowstyle="->", color="C3"))
ax.set_xlim(0, 1.8)
ax.set_xticks([])
ax.set_ylabel("回転のエネルギー E / h [GHz]")
ax.set_title("一酸化炭素 CO の回転の段（赤の矢は出す電波）")
plt.show()
```

段の間隔は上ほど広がり、矢（出す電波の振動数）は等間隔に長くなっていきます。各段には、$m$ の違う $2\ell + 1$ 個の状態があります（向きの違いだけなので、同じエネルギーです）。

## 例題

### 例題1

$\ell = 3$（f）の状態について、次を求めましょう。

- $L^2$ の値（$\hbar^2$ の何倍か）と、ベクトル模型の矢の長さ（$\hbar$ の何倍か）
- とれる $L_z$ の値をすべてと、その数
- $m = 3$ の矢と $z$ 軸の角 [°]

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。ベクトル模型で、矢の長さと z 成分が分かっているとき、矢と z 軸の角の cos はどう書けますか。」

### 例題2

$\ell = 1$ の3つの $Y$ の絶対値の2乗を足した $|Y_1^{1}|^2 + |Y_1^{0}|^2 + |Y_1^{-1}|^2$ を、球の表面の格子（`TH`、`PH`）の上で計算し、向きによらない定数になることを確かめましょう。その定数はいくつですか。$\ell = 2$ の5つでも同じことをして、定数を $\ell$ の式で予想してください。この結果は「$m$ の違う状態に電子が1個ずつ入ると、全体の分布は丸くなる」ことを意味します。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。配列の値が場所によらず定数かどうかは、最大値と最小値を比べればよいですか。」

### 例題3

$\ell = 1$ の行列 `Lx1`、`Ly1`、`Lz1` を使って、でたらめな状態（3つの複素数の成分をもつ、長さ 1 のベクトル）を 2000 個作り、どの状態でもロバートソンの不等式 $\Delta L_x\,\Delta L_y \ge \frac{\hbar}{2}|\langle L_z\rangle|$ が成り立つことを確かめましょう。第1部 第14回のスピンの例（`np.random.default_rng(0)` で乱数を固定）と同じ形で書けます。$\frac{\hbar}{2}|\langle L_z\rangle|$ を横軸に、$\Delta L_x\,\Delta L_y$ を縦軸にとった図も描いてください。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。行列 A と状態ベクトル ψ から、ばらつき ΔA を NumPy で計算するには、どの2つの期待値が要りますか。」

### 例題4

一酸化炭素の $\ell = 1 \to 0$ の電波の振動数は、観測で 115.271 GHz です。この値から、慣性モーメント $I$ と C–O の距離 $d$ [nm] を求めましょう。また、その $I$ を使って $\ell = 2 \to 1$ の振動数を予想し、観測の 230.538 GHz と比べてください。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。振動数 ν = ħ/(2πI) から I を求めたあと、I = μd² から d を出すには何をすればよいですか。」

## この回のポイント

- 角運動量 $\vec L = \vec r \times \vec p$ を演算子にすると $\hat L_z = -i\hbar\,\partial/\partial\phi$。固有関数は $e^{im\phi}$ で、1周して元に戻ることから $L_z = m\hbar$（$m$ は整数）。$\hat L^2 = -\hbar^2\Lambda$ で、第16回の向きの式は $\hat L^2Y = \ell(\ell+1)\hbar^2Y$ だった。$m = -\ell, \dots, \ell$ の $2\ell + 1$ 個
- $[\hat L_x, \hat L_y] = i\hbar\hat L_z$ などで成分どうしは交換せず、同時に決まるのは $L^2$ と1つの成分だけ。矢の長さ $\sqrt{\ell(\ell+1)}\,\hbar$ が $\ell\hbar$ より長いのは、横の成分が不確定性関係のために 0 にできないから（ベクトル模型）
- 球面調和関数 $Y_\ell^m$ は $\hat L^2$ と $\hat L_z$ の両方の固有関数で、球の表面で規格化・直交している。$\ell = 0, 1, 2$ が s・p・d で、$\pm m$ を組にした実数の形が化学の軌道の向きの部分。分子の回転の電波（CO の 115 GHz）で $\ell(\ell+1)$ が確かめられる

## 解答

### 例題1の解答

```python
l1 = 3
print(f"L² = {l1 * (l1 + 1)} ħ²、矢の長さ = √{l1 * (l1 + 1)} ħ ≈ {np.sqrt(l1 * (l1 + 1)):.3f} ħ")
m_values = list(range(-l1, l1 + 1))
print(f"L_z = {m_values} ħ（{len(m_values)} 個）")
print(f"m = 3 の矢と z 軸の角 = {np.degrees(np.arccos(l1 / np.sqrt(l1 * (l1 + 1)))):.1f}°")
```

$L^2 = 12\hbar^2$、矢の長さは $\sqrt{12}\,\hbar \approx 3.46\,\hbar$ です。$L_z$ は $-3\hbar, -2\hbar, \dots, 3\hbar$ の 7 個（$2\ell + 1 = 7$）です。$m = 3$ の矢と $z$ 軸の角は $\cos\alpha = 3/\sqrt{12}$ から約 30° です。$\ell = 1$ の 45°、$\ell = 2$ の約 35° より小さくなっています。

### 例題2の解答

```python
for l in [1, 2]:
    total = sum(np.abs(Ylm(l, m, TH, PH))**2 for m in range(-l, l + 1))
    print(f"ℓ = {l}：最小 {total.min():.6f}、最大 {total.max():.6f}、(2ℓ+1)/(4π) = {(2 * l + 1) / (4 * np.pi):.6f}")
```

最大と最小が同じで、向きによらない定数です。$\ell = 1$ では $3/(4\pi) \approx 0.2387$、$\ell = 2$ では $5/(4\pi) \approx 0.3979$ で、$(2\ell + 1)/(4\pi)$ です（**ウンゼルト（Unsöld）の定理** と呼ばれます）。それぞれの $|Y|^2$ を球の表面で積分すると 1 なので、$2\ell + 1$ 個の和の積分は $2\ell + 1$ で、それが球の表面積 $4\pi$ に均一に広がっている、と考えると数が合います。原子で、ある $\ell$ の段に電子がいっぱいに入る（閉じた殻）と、その電子全体の分布が丸くなるのは、このためです（第23回「たくさんの電子をもつ原子と周期表」で関係します）。

### 例題3の解答

```python
def mean_mat(psi, A):
    """期待値 <ψ|A|ψ>（実数）"""
    return np.vdot(psi, A @ psi).real

def spread_mat(psi, A):
    """ばらつき ΔA = √(<A²> - <A>²)"""
    return np.sqrt(max(mean_mat(psi, A @ A) - mean_mat(psi, A)**2, 0.0))

rng = np.random.default_rng(0)                     # 乱数を固定する
lhs3, rhs3 = [], []
for _ in range(2000):
    psi = rng.normal(size=3) + 1j * rng.normal(size=3)
    psi /= np.linalg.norm(psi)                     # 長さ 1 にそろえる
    lhs3.append(spread_mat(psi, Lx1) * spread_mat(psi, Ly1))
    rhs3.append(abs(mean_mat(psi, Lz1)) / 2)
lhs3, rhs3 = np.array(lhs3), np.array(rhs3)
print(f"左辺 - 右辺 の最小 = {np.min(lhs3 - rhs3):.2e}（負なら不等式が破れている）")

plt.figure(figsize=(5.5, 5))
plt.plot(rhs3, lhs3, ".", ms=3, alpha=0.5, label="でたらめな状態 2000 個")
plt.plot([0, 0.5], [0, 0.5], "k--", label="等号（左辺 = 右辺）")
plt.plot([0.5], [0.5], "r*", ms=12, label="m = 1 の状態")
plt.xlabel(r"右辺 $\frac{1}{2}|\langle L_z\rangle|$ [ħ²]")
plt.ylabel(r"左辺 $\Delta L_x\,\Delta L_y$ [ħ²]")
plt.legend(loc="upper left")
plt.grid(True)
plt.show()
```

左辺 − 右辺の最小は 0 以上（数値の誤差の分だけ負になることはあります）で、不等式は破れていません。点はすべて等号の線の上か、それより上にあります。$m = 1$ の状態（$L_z = \hbar$）は $\Delta L_x\,\Delta L_y = \hbar^2/2$、右辺も $\hbar^2/2$ で、ちょうど等号です（本文の「$|m| = \ell$ で等号」）。

### 例題4の解答

```python
nu_10 = 115.271e9                                  # 観測の振動数 [Hz]
I_obs = hbar / (2 * np.pi * nu_10)                 # ν = ħ/(2πI) から [kg·m²]
d_obs = np.sqrt(I_obs / mu_CO)                     # I = μ d² から [m]
print(f"I = {I_obs:.4e} kg·m²、d = {d_obs * 1e9:.4f} nm")
print(f"ℓ = 2 → 1 の予想：{2 * nu_10 / 1e9:.3f} GHz（観測 230.538 GHz）")
```

$I \approx 1.456\times10^{-46}$ kg·m²、$d \approx 0.1131$ nm で、本文で使った 0.1128 nm とほぼ同じです。少し大きいのは、いちばん低い状態でも分子が少し振動している（ゼロ点振動）ためです。回転のエネルギー $\hbar^2\ell(\ell+1)/(2\mu d^2)$ には、揺れている距離 $d$ について $1/d^2$ を平均したものが入ります。結合は縮めるより伸ばすほうが楽なので（第1部 第10回のモースの位置エネルギーのように、つりあいの外側の壁のほうがゆるやか）、揺れは少し伸びる側に偏り、電波から求めた距離は、振動していないとしたときの釣り合いの距離 0.1128 nm より少し長く出ます。$\ell = 2 \to 1$ は $\ell = 1 \to 0$ のちょうど2倍の 230.542 GHz と予想でき、観測の 230.538 GHz と 0.004 GHz（0.002 %）しか違いません。わずかに観測が低いのは、速く回るほど遠心力で結合が伸び、$I$ が大きくなるためです。

次の回：第18回「水素原子」
