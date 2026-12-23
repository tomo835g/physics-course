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

# 教材7「量子力学」第2部 第16回　3次元の運動：立体の箱と、球のまわりの運動（数学：球座標）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/7_quantum/part2/16_3d_motion.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

**この回でできるようになること**

- 立体の箱の中の粒子を、変数分離（$x$・$y$・$z$ の3つの1次元の箱に分ける）で解き、3つの量子数でエネルギーが決まることと、同じエネルギーの状態がいくつもあること（縮退）を、数えて表と図にできる
- 球座標 $(r, \theta, \phi)$ の決め方、体積要素 $r^2\sin\theta\,dr\,d\theta\,d\phi$、球座標でのラプラシアンの形を知り、SymPy で確かめられる
- 力が中心を向くとき（中心力）、波動関数が「距離の部分」と「向きの部分」に分かれ、距離の式に遠心力の項 $\ell(\ell+1)\hbar^2/(2mr^2)$ が加わることを説明し、球の箱（無限に深い球の井戸）を式と数値で解ける

**先に済ませておく回**：第1部すべて。特に第1部 第4回「シュレーディンガー方程式」（偏微分と時間を含まない式）、第1部 第5回「波動関数と確率（数学：確率の平均とばらつき）」（3次元の $|\psi|^2$ と、薄い球の殻の体積 $4\pi r^2dr$）、第1部 第6回「箱に閉じこめた粒子」、第1部 第8回「シュレーディンガー方程式をコンピュータで解く」（差分法）を使います。球座標は、この回の中で使う所だけ説明します（くわしくは教材1 第17回「円や球に合った座標（極座標・円筒座標・球座標）」）。角運動量の古典の話は教材2 第14回「物を回そうとする働き（トルク）と角運動量の保存（数学：外積）」にあります（読んでいなくても進められます）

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
from scipy.linalg import eigh_tridiagonal          # 三重対角行列の固有値を求める関数（第1部 第8回）
from scipy.special import spherical_jn             # 球ベッセル関数（球の箱の答えに出てくる関数。後で説明）
from scipy.optimize import brentq                  # 関数が 0 になる所を探す関数

# 物理定数は scipy.constants の値（CODATA という国際的にまとめられた値）を使う
hbar = const.hbar    # ディラック定数 ħ [J·s]
h = const.h          # プランク定数 [J·s]
c = const.c          # 真空中の光の速さ [m/s]
e = const.e          # 電気素量 [C]（1 eV = e ジュール）
m_e = const.m_e      # 電子の質量 [kg]
m_p = const.m_p      # 陽子の質量 [kg]
nm = 1e-9            # 1 nm [m]

# 第1部 第8回と同じく、長さは nm、エネルギーは eV で測る
C_e = hbar**2 / (2 * m_e) / e / nm**2   # ħ²/(2m_e) [eV·nm²]
print(f"ħ²/(2m_e) = {C_e:.6f} eV·nm²")
```

## この回の問い：立体の中に閉じこめると、何が新しく起きるか

第1部では、粒子が直線の上（1次元）だけを動く場合を考えてきました。でも、本物の電子は立体の中を動きます。原子の中の電子は原子核のまわりの空間に、量子ドット（第1部 第6回で見た、直径数 nm の半導体の粒）の中の電子は小さな球の中に閉じこめられています。

3次元にすると、1次元には無かったことが2つ起きます。

- **同じエネルギーの状態がいくつもできる**（縮退）。立方体の箱では、$x$ の向きに揺れる状態と $y$ の向きに揺れる状態が、同じエネルギーになります
- **回る運動ができる**。中心のまわりを回る運動には、古典力学の遠心力にあたる効果が付き、粒子が中心から押し出されます

この回では、まず形のいちばん簡単な立体の箱で1つ目を、次に球の形に合った座標（**球座標**）を急ぎ足で学んで、球の箱で2つ目を見ます。

**記号についての注意（第1部と書き方を変えます）**：第1部 第4回からは、時間を含む波動関数を $\psi(x, t)$、時間を含まない式の解（定常状態の場所の部分）を $\varphi(x)$ と書き分け、$\psi(x, t) = \varphi(x)\,e^{-iEt/\hbar}$ としていました。**この回から（第17回以降も）、時間を含まない式の解も $\psi$ と書きます。** 球座標の角度の1つに $\phi$（ファイ）を使うので、$\varphi$ と $\phi$（どちらも「ファイ」）がまぎらわしくなるのを避けるためです。この回の $\psi$ は、断りがなければ時間を含まない解のことで、時間の変化まで書くときは $\psi\,e^{-iEt/\hbar}$ とします（第1部と同じく、位相が回るだけです）。この回に出てくる $\phi$ は、いつも角度です。

## 3次元のシュレーディンガー方程式

第1部 第4回で予告したように、3次元では、運動エネルギーの部分の $\partial^2/\partial x^2$ が3つの向きの和になります。

$$
-\frac{\hbar^2}{2m}\left(\frac{\partial^2\psi}{\partial x^2} + \frac{\partial^2\psi}{\partial y^2} + \frac{\partial^2\psi}{\partial z^2}\right) + V(x, y, z)\,\psi = E\,\psi
$$

かっこの中の「3つの向きの2階の偏微分の和」はよく出てくるので、記号 $\nabla^2$（「ナブラ2乗」、または **ラプラシアン** と読みます）でまとめて

$$
\nabla^2\psi = \frac{\partial^2\psi}{\partial x^2} + \frac{\partial^2\psi}{\partial y^2} + \frac{\partial^2\psi}{\partial z^2}, \qquad -\frac{\hbar^2}{2m}\nabla^2\psi + V\psi = E\psi
$$

と書きます。運動量が $\vec p = (p_x, p_y, p_z)$ の3つの成分をもち、運動エネルギーが $(p_x^2 + p_y^2 + p_z^2)/2m$ で、各成分が $p_x \to -i\hbar\,\partial/\partial x$ などに置きかわる（第1部 第11回「測れる量と演算子、期待値」）と思えば、自然な形です。

確率の決まりは、第1部 第5回で見たとおりです。小さな体積 $dV = dx\,dy\,dz$ の中に粒子が見つかる確率が $|\psi|^2\,dV$ で、全体で足すと 1 です。

$$
\int\!\!\int\!\!\int |\psi(x, y, z)|^2\,dx\,dy\,dz = 1
$$

$|\psi|^2$ の単位は 1/m³、$\psi$ の単位は $\mathrm{m^{-3/2}}$ です。

## 立体の箱：3つの1次元の箱に分ける

### 変数分離

辺の長さが $L_x$、$L_y$、$L_z$ の直方体の箱を考えます。箱の中（$0 < x < L_x$、$0 < y < L_y$、$0 < z < L_z$）では $V = 0$、外では $V = \infty$ です。第1部 第6回と同じ理由で、箱の6つの面で $\psi = 0$ です。

ここで、$\psi$ を「$x$ だけの関数」×「$y$ だけの関数」×「$z$ だけの関数」の形

$$
\psi(x, y, z) = X(x)\,Y(y)\,Z(z)
$$

で探してみます。このやり方を **変数分離** といいます。箱の中で式に入れると、$\partial^2\psi/\partial x^2 = X''YZ$ などなので

$$
-\frac{\hbar^2}{2m}\left(X''YZ + XY''Z + XYZ''\right) = E\,XYZ
$$

です。両辺を $XYZ$ で割ると

$$
\underbrace{-\frac{\hbar^2}{2m}\frac{X''(x)}{X(x)}}_{x\ \text{だけで決まる}} \;\underbrace{-\;\frac{\hbar^2}{2m}\frac{Y''(y)}{Y(y)}}_{y\ \text{だけで決まる}} \;\underbrace{-\;\frac{\hbar^2}{2m}\frac{Z''(z)}{Z(z)}}_{z\ \text{だけで決まる}} = E
$$

となります。ここが大事な所です。$y$ と $z$ を止めて $x$ だけを動かしても、右辺の $E$ は一定です。ところが左辺で $x$ によるのは1つ目の項だけなので、1つ目の項は $x$ を動かしても変わらない、つまり **定数** でなければなりません。同じように2つ目、3つ目の項も定数です。それぞれを $E_x$、$E_y$、$E_z$ とおくと

$$
-\frac{\hbar^2}{2m}X'' = E_xX, \qquad -\frac{\hbar^2}{2m}Y'' = E_yY, \qquad -\frac{\hbar^2}{2m}Z'' = E_zZ, \qquad E = E_x + E_y + E_z
$$

です。どれも第1部 第6回の **1次元の箱の式そのもの** で、壁の条件も $X(0) = X(L_x) = 0$ などと1次元と同じです。だから答えは、第1部 第6回の答えを3つ掛けたものです。

$$
\psi_{n_x n_y n_z} = \sqrt{\frac{2}{L_x}}\sin\frac{n_x\pi x}{L_x}\,\sqrt{\frac{2}{L_y}}\sin\frac{n_y\pi y}{L_y}\,\sqrt{\frac{2}{L_z}}\sin\frac{n_z\pi z}{L_z}
$$

$$
E_{n_x n_y n_z} = \frac{\hbar^2\pi^2}{2m}\left(\frac{n_x^2}{L_x^2} + \frac{n_y^2}{L_y^2} + \frac{n_z^2}{L_z^2}\right) \qquad (n_x, n_y, n_z = 1, 2, 3, \dots)
$$

1次元では量子数が1つでしたが、3次元では **量子数が3つ** になりました。規格化も、3つの1次元の積分の積になるので、それぞれが 1 なら全体も 1 です。

（この「分けて探す」やり方で、すべての解が見つかるのか、と心配になるかもしれません。箱の場合は、こうして見つかった解を重ね合わせれば、箱の中のどんな形も表せることが知られています（第1部 第6回の「どんな形も $\varphi_n$（この回の書き方では $\psi_n$）の重ね合わせで書ける」の3次元版です。結果だけ使います）。）

SymPy で、この $\psi$ が式と壁の条件を満たしているかを確かめます。

```python
x, y, z = sp.symbols("x y z", real=True)
Lx, Ly, Lz, m, hb = sp.symbols("L_x L_y L_z m hbar", positive=True)
nx, ny, nz = sp.symbols("n_x n_y n_z", positive=True, integer=True)

psi_box = (sp.sqrt(2 / Lx) * sp.sin(nx * sp.pi * x / Lx)
           * sp.sqrt(2 / Ly) * sp.sin(ny * sp.pi * y / Ly)
           * sp.sqrt(2 / Lz) * sp.sin(nz * sp.pi * z / Lz))

def laplacian_cart(f):
    """直交座標 (x, y, z) でのラプラシアン"""
    return sp.diff(f, x, 2) + sp.diff(f, y, 2) + sp.diff(f, z, 2)

E_box_sym = sp.simplify(-hb**2 / (2 * m) * laplacian_cart(psi_box) / psi_box)
print("E =", E_box_sym)
print("x = 0 の面で：", psi_box.subs(x, 0), "、 x = L_x の面で：", psi_box.subs(x, Lx))
norm = sp.integrate(psi_box**2, (x, 0, Lx), (y, 0, Ly), (z, 0, Lz))
print("規格化 ∫|ψ|² dV =", sp.simplify(norm))
```

$E$ が上の式になり、壁で 0、規格化も 1 です。

単位も確かめます。$\hbar^2/(m L^2)$ は第1部 第6回と同じくエネルギーの単位です。

### 立方体の箱：同じエネルギーの状態を数える

3つの辺がすべて $L$ の **立方体** の箱では

$$
E = \varepsilon\,(n_x^2 + n_y^2 + n_z^2), \qquad \varepsilon = \frac{\hbar^2\pi^2}{2mL^2}
$$

です。$\varepsilon$ は、幅 $L$ の1次元の箱のいちばん低いエネルギー $E_1$ と同じ値です。いちばん低いのは $(n_x, n_y, n_z) = (1, 1, 1)$ で $3\varepsilon$ です。次は $n_x^2 + n_y^2 + n_z^2 = 6$ ですが、これになる組は $(2, 1, 1)$、$(1, 2, 1)$、$(1, 1, 2)$ の **3つ** あります。違う状態なのに、エネルギーが同じです。このように、同じエネルギーをもつ違う状態がいくつもあることを **縮退**（しゅくたい）といい、その数を **縮退度** といいます。

コードで、量子数の組をすべて並べて、エネルギーごとにまとめます。

```python
def box3d_levels(Lx_nm, Ly_nm, Lz_nm, n_max=8, C=C_e):
    """直方体の箱のエネルギー [eV] と、その量子数の組の一覧を、エネルギーの低い順に返す"""
    states = []
    for nx_ in range(1, n_max + 1):
        for ny_ in range(1, n_max + 1):
            for nz_ in range(1, n_max + 1):
                E = C * np.pi**2 * (nx_**2 / Lx_nm**2 + ny_**2 / Ly_nm**2 + nz_**2 / Lz_nm**2)
                states.append((E, (nx_, ny_, nz_)))
    states.sort()
    levels = []                                     # [エネルギー, [組, 組, ...]] を並べたもの
    for E, q in states:
        if levels and abs(E - levels[-1][0]) < 1e-9 * E:   # 前と同じエネルギーならまとめる
            levels[-1][1].append(q)
        else:
            levels.append([E, [q]])
    return levels

L_cube = 1.0                                         # 立方体の辺 [nm]
eps = C_e * np.pi**2 / L_cube**2                     # ε [eV]
print(f"辺 1 nm の立方体の電子：ε = {eps:.4f} eV")
print(" E/ε     E [eV]   縮退度   量子数の組")
for E, qs in box3d_levels(L_cube, L_cube, L_cube)[:14]:
    print(f"{E / eps:4.0f}   {E:7.3f}     {len(qs):2d}     {' '.join(str(q) for q in qs)}")
```

表から、次のことが読み取れます。

- 3つの数がすべて違う組（例：$(1, 2, 3)$ の並べかえ）は、並べ方が $3! = 6$ 通りあるので縮退度 6
- 2つが同じ組（例：$(2, 1, 1)$）は並べ方が 3 通りで縮退度 3、3つとも同じ組（例：$(1, 1, 1)$、$(2, 2, 2)$）は縮退度 1
- $E = 27\varepsilon$ では、$(3, 3, 3)$ と $(5, 1, 1)$ の並べかえが、$3^2 + 3^2 + 3^2 = 5^2 + 1^2 + 1^2 = 27$ という数の上の偶然で同じエネルギーになり、縮退度 4

立方体の縮退のほとんどは、**立方体が $x$・$y$・$z$ のどの向きから見ても同じ形をしている**（対称性がある）ことから来ています。$x$ の向きに節が1つある状態 $(2, 1, 1)$ と、$y$ の向きに節が1つある状態 $(1, 2, 1)$ は、箱を 90° 回して見れば同じ形なので、エネルギーも同じはずです。

形が同じことを、図で見ます。箱の真ん中の高さ（$z = L/2$）で切った面の上で、$|\psi|^2$ の大きさを色で表します（$n_z = 1$ の状態だけを選びました。$n_z = 2$ だと、$z = L/2$ がちょうど節になって、その面では $\psi = 0$ になってしまうからです）。

```python
def psi_box3d(q, X, Y, Z, L=L_cube):
    """立方体の箱の定常状態（量子数の組 q）[nm^(-3/2)]"""
    nx_, ny_, nz_ = q
    return ((2 / L)**1.5 * np.sin(nx_ * np.pi * X / L) * np.sin(ny_ * np.pi * Y / L)
            * np.sin(nz_ * np.pi * Z / L))

g = np.linspace(0, L_cube, 201)
X, Y = np.meshgrid(g, g)                             # 切り口の面の上の点 [nm]
fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
for ax, q in zip(axes, [(1, 1, 1), (2, 1, 1), (1, 2, 1), (2, 2, 1)]):
    dens = psi_box3d(q, X, Y, L_cube / 2)**2
    im = ax.imshow(dens, origin="lower", extent=[0, L_cube, 0, L_cube], cmap="viridis")
    ax.set_title(f"{q}：E = {sum(n**2 for n in q)} ε")
    ax.set_xlabel("x [nm]")
    fig.colorbar(im, ax=ax, label=r"$|\psi|^2$ [nm$^{-3}$]", shrink=0.8)
axes[0].set_ylabel("y [nm]")
plt.suptitle("立方体の箱を z = L/2 で切った面の上の確率密度")
plt.tight_layout()
plt.show()
```

$(2, 1, 1)$ と $(1, 2, 1)$ は、90° 回すと重なる形で、どちらも $6\varepsilon$ です。縮退した状態どうしの重ね合わせ、たとえば $(\psi_{211} + \psi_{121})/\sqrt{2}$ も、同じエネルギー $6\varepsilon$ の定常状態です（式が1次なので、同じ $E$ の解を足しても同じ $E$ の解のままです）。縮退があると、「このエネルギーの状態はこの形」と1つには決まりません。

### 形を少しくずすと、縮退がほどける

対称性が縮退のもとなら、箱の形を少しくずせば、縮退はなくなるはずです。$z$ の向きだけ 1.1 倍に伸ばした箱（$L_x = L_y = 1$ nm、$L_z = 1.1$ nm）とエネルギーの段を並べます。

```python
def draw_levels(ax, levels, E_max, color):
    """エネルギーの段を横線で描き、縮退度を書き込む"""
    for E, qs in levels:
        if E > E_max:
            break
        ax.hlines(E, 0, 1, color=color, lw=2)
        ax.text(1.05, E, f"{len(qs)}", va="center", fontsize=9)

E_top = 4.5                                         # 描く上限 [eV]
fig, axes = plt.subplots(1, 2, figsize=(8, 6), sharey=True)
draw_levels(axes[0], box3d_levels(1.0, 1.0, 1.0), E_top, "C0")
draw_levels(axes[1], box3d_levels(1.0, 1.0, 1.1), E_top, "C1")
axes[0].set_title("立方体（1 × 1 × 1 nm）")
axes[1].set_title("z だけ伸ばした箱（1 × 1 × 1.1 nm）")
axes[0].set_ylabel("エネルギー [eV]（右の数は縮退度）")
for ax in axes:
    ax.set_xlim(0, 1.4)
    ax.set_xticks([])
    ax.grid(True, axis="y")
plt.tight_layout()
plt.show()
```

立方体で縮退度 3 だった $6\varepsilon$（約 2.26 eV）の段は、伸ばした箱では2つに分かれます。$z$ の向きが長くなったので3つとも下がりますが、$z$ の向きに節がある $(1, 1, 2)$ は大きく下がり（$n_z^2 = 4$ の項が効くため）、$(2, 1, 1)$ と $(1, 2, 1)$ は少しだけ下がって縮退度 2 のまま残ります。$x$ と $y$ の向きは、まだ同じ長さだからです。**対称性が下がると、縮退がほどける** という、この後の回でもくり返し出てくる見方です。

### やってみよう

`box3d_levels(1.0, 1.0, 1.1)` を `box3d_levels(1.0, 1.05, 1.1)` に変えて、3つの辺をすべて違う長さにしてみましょう。縮退度 2 の段は残りますか。

### 状態の数は、エネルギーとともにどう増えるか

エネルギーが $E$ 以下の状態がいくつあるかを数えます。$n_x^2 + n_y^2 + n_z^2 \le E/\varepsilon$ を満たす正の整数の組の数なので、$(n_x, n_y, n_z)$ を座標とする点の数で、「半径 $\sqrt{E/\varepsilon}$ の球のうち、3つの座標がすべて正の部分（球の 1/8）」にある格子の点の数です。1 点につき体積 1 ずつ受け持つと考えると、$E$ が大きいとき、点の数はおよそその体積

$$
N(E) \approx \frac{1}{8}\cdot\frac{4\pi}{3}\left(\frac{E}{\varepsilon}\right)^{3/2} = \frac{\pi}{6}\left(\frac{E}{\varepsilon}\right)^{3/2}
$$

になるはずです。数えて比べます。

```python
n_big = 60
nn = np.arange(1, n_big + 1)
s = (nn[:, None, None]**2 + nn[None, :, None]**2 + nn[None, None, :]**2).ravel()   # E/ε のすべての値
s_sorted = np.sort(s)
E_grid = np.linspace(3, 2000, 400)                  # E/ε
N_count = np.searchsorted(s_sorted, E_grid, side="right")   # E/ε 以下の状態の数
N_est = np.pi / 6 * E_grid**1.5

for Ev in [50, 200, 1000, 2000]:
    i = np.argmin(np.abs(E_grid - Ev))
    print(f"E = {E_grid[i]:6.0f} ε：数えた数 {N_count[i]:6d}、球の 1/8 の体積 {N_est[i]:8.0f}、比 {N_count[i] / N_est[i]:.3f}")

plt.plot(E_grid, N_count, label="数えた状態の数")
plt.plot(E_grid, N_est, "--", label=r"$(\pi/6)(E/\varepsilon)^{3/2}$")
plt.xlabel(r"エネルギー $E/\varepsilon$")
plt.ylabel("E 以下の状態の数")
plt.title("立方体の箱：状態の数はおよそ E の 3/2 乗で増える")
plt.legend()
plt.grid(True)
plt.show()
```

$E$ が大きくなるほど、比は 1 に近づきます（$n_x$ などが 0 になれないぶん、数えた数のほうが少し少なく、その差の割合は $E$ が大きいほど小さくなります）。1次元の箱では、$E$ 以下の状態の数は $\sqrt{E/\varepsilon}$ ほどでしたが、3次元では $E^{3/2}$ に比例して、ずっと速く増えます。この「エネルギーごとの状態の数え方」は、金属の中の電子や、気体の分子の運動を考えるときの土台になります（教材6「統計力学」や、第24回「固体の中の電子（バンドと半導体）」）。

## 数学：球座標を急ぎ足で

立体の箱は、$x$・$y$・$z$ に分けるとうまく解けました。箱の面が $x = $ 一定などの平らな面だからです。ところが、原子核が電子を引く力や、丸い量子ドットの壁は、**中心からの距離** だけで決まります。このようなときは、場所を $x$・$y$・$z$ でなく、「中心からの距離」と「向き」で表すほうが、ずっと楽になります。

### 球座標の決め方

点 P の場所を、次の3つの数で表します。

- $r$：原点 O から P までの距離（$0 \le r$）
- $\theta$（シータ）：$z$ 軸の正の向きと、O から P への線がなす角（$0 \le \theta \le \pi$）。北極が $\theta = 0$、赤道が $\theta = \pi/2$、南極が $\theta = \pi$ で、地球の緯度とは測り始めが違います（緯度は赤道から測る）
- $\phi$（ファイ）：P を $xy$ 平面に真上（真下）から落とした点を P′ として、$x$ 軸の正の向きから O→P′ の向きまで、$z$ 軸のまわりに左回り（$z$ 軸の正の向きから見て反時計回り）に測った角（$0 \le \phi < 2\pi$）。地球の経度にあたります

O→P′ の長さは $r\sin\theta$、P の高さは $r\cos\theta$ なので、直交座標との関係は

$$
x = r\sin\theta\cos\phi, \qquad y = r\sin\theta\sin\phi, \qquad z = r\cos\theta
$$

です。図に描きます。

```python
r_P, th_P, ph_P = 1.0, np.radians(50), np.radians(35)        # 点 P の球座標
P = np.array([r_P * np.sin(th_P) * np.cos(ph_P), r_P * np.sin(th_P) * np.sin(ph_P), r_P * np.cos(th_P)])
P_xy = np.array([P[0], P[1], 0.0])                            # P を xy 平面に落とした点 P′

fig = plt.figure(figsize=(7, 7))
ax = fig.add_subplot(projection="3d")
for vec, name in [((1.2, 0, 0), "x"), ((0, 1.2, 0), "y"), ((0, 0, 1.2), "z")]:
    ax.quiver(0, 0, 0, *vec, color="k", arrow_length_ratio=0.08)
    ax.text(*(np.array(vec) * 1.08), name, fontsize=14)
ax.plot([0, P[0]], [0, P[1]], [0, P[2]], "C3", lw=2.5, label="r（O から P）")
ax.plot([0, P_xy[0]], [0, P_xy[1]], [0, 0], "C0--", lw=1.5)
ax.plot([P[0], P_xy[0]], [P[1], P_xy[1]], [P[2], 0], "C0:", lw=1.5)
t = np.linspace(0, th_P, 30)                                  # θ の弧（z 軸から OP まで）
ax.plot(0.35 * np.sin(t) * np.cos(ph_P), 0.35 * np.sin(t) * np.sin(ph_P), 0.35 * np.cos(t), "C2", lw=2, label="θ")
t = np.linspace(0, ph_P, 30)                                  # φ の弧（x 軸から OP′ まで）
ax.plot(0.45 * np.cos(t), 0.45 * np.sin(t), 0 * t, "C1", lw=2, label="φ")
ax.scatter(*P, color="C3", s=40)
ax.text(*(P * 1.08), "P", fontsize=14)
ax.text(*(P_xy * 1.1), "P′", fontsize=12)
ax.set_box_aspect((1, 1, 1))
ax.view_init(elev=20, azim=30)
ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
ax.set_title("球座標：距離 r、z 軸からの角 θ、x 軸から回った角 φ")
ax.legend(loc="upper left")
plt.show()
```

SymPy で、$x^2 + y^2 + z^2 = r^2$ になっているか（$r$ がちゃんと距離になっているか）を確かめます。逆に $(x, y, z)$ から $(r, \theta, \phi)$ を求める式 $r = \sqrt{x^2 + y^2 + z^2}$、$\theta = \arccos(z/r)$、$\phi$ は $(x, y)$ の向きの角、も NumPy で行き来して確かめます（`np.arctan2(y, x)` は $-\pi$ から $\pi$ の角を返すので、$2\pi$ で割った余りをとって $0$ から $2\pi$ にそろえます）。

```python
r_s, th_s, ph_s = sp.symbols("r theta phi", positive=True)
to_sph = {x: r_s * sp.sin(th_s) * sp.cos(ph_s),
          y: r_s * sp.sin(th_s) * sp.sin(ph_s),
          z: r_s * sp.cos(th_s)}
print("x² + y² + z² =", sp.simplify((x**2 + y**2 + z**2).subs(to_sph)))

# NumPy で、ばらばらの点を球座標に直し、また戻す
rng = np.random.default_rng(0)
pts = rng.uniform(-1, 1, size=(5, 3))               # 5 つの点 (x, y, z) [nm]
r_n = np.linalg.norm(pts, axis=1)
th_n = np.arccos(pts[:, 2] / r_n)
ph_n = np.mod(np.arctan2(pts[:, 1], pts[:, 0]), 2 * np.pi)
back = np.column_stack([r_n * np.sin(th_n) * np.cos(ph_n), r_n * np.sin(th_n) * np.sin(ph_n), r_n * np.cos(th_n)])
for p, rr, tt, pp in zip(pts, r_n, th_n, ph_n):
    print(f"(x, y, z) = ({p[0]:+.3f}, {p[1]:+.3f}, {p[2]:+.3f}) → r = {rr:.3f}, θ = {np.degrees(tt):6.1f}°, φ = {np.degrees(pp):6.1f}°")
print("戻したときのずれの最大 =", np.max(np.abs(back - pts)))
```

### 体積要素：$dV = r^2\sin\theta\,dr\,d\theta\,d\phi$

球座標で積分するには、「$r$・$\theta$・$\phi$ をそれぞれ少しずつ増やしたときにできる小さな立体の体積」が要ります。3つの向きに少しずつ動いたときの長さを考えます。

- $r$ を $dr$ だけ増やすと、P は外向きに $dr$ 進む
- $\theta$ を $d\theta$ だけ増やすと、P は半径 $r$ の円（経線）の上を動くので、進む長さは $r\,d\theta$（円の弧の長さ ＝ 半径 × 角度）
- $\phi$ を $d\phi$ だけ増やすと、P は $z$ 軸のまわりの円の上を動く。その円の半径は $z$ 軸からの距離 $r\sin\theta$ なので、進む長さは $r\sin\theta\,d\phi$

この3つの向きはたがいに直角なので、小さな立体はほぼ直方体で、体積は3つの長さの積

$$
dV = dr \times r\,d\theta \times r\sin\theta\,d\phi = r^2\sin\theta\,dr\,d\theta\,d\phi
$$

です。$\sin\theta$ が付くのは、北極や南極（$\theta = 0, \pi$）に近いほど、$\phi$ の円が小さくなるからです（地球儀の経線の間隔が、極に近いほどせまくなるのと同じです）。

この $r^2\sin\theta$ は、座標の取りかえの式から機械的に求めることもできます（**ヤコビアン** と呼ばれる行列式を計算します。結果だけ使い、くわしくは教材1 第16回「面や立体で足し合わせる（重積分）」と教材1 第17回）。SymPy で計算させ、半径 $a$ の球の体積 $4\pi a^3/3$ と、角度だけを積分したもの（球の表面の全体、$4\pi$）も確かめます。

```python
a_s = sp.symbols("a", positive=True)
J = sp.Matrix([to_sph[x], to_sph[y], to_sph[z]]).jacobian([r_s, th_s, ph_s])
dV = sp.simplify(J.det())
print("体積要素の係数（ヤコビアン）=", dV)
print("半径 a の球の体積 =", sp.integrate(dV, (r_s, 0, a_s), (th_s, 0, sp.pi), (ph_s, 0, 2 * sp.pi)))
print("角度だけで積分 ∫∫ sinθ dθ dφ =", sp.integrate(sp.sin(th_s), (th_s, 0, sp.pi), (ph_s, 0, 2 * sp.pi)))
```

角度だけで積分すると $4\pi$ なので、$r$ だけで決まる関数を積分するときは

$$
\int f(r)\,dV = \int_0^\infty f(r)\,4\pi r^2\,dr
$$

です。第1部 第5回と第11回で「薄い球の殻の体積 $4\pi r^2dr$」として使ったのは、これでした。

$\sin\theta$ の重みは、乱数でも見えます。立方体の中に一様にばらまいた点から、球の中の点だけを残し、それぞれの $\theta$ を調べます。向きがでたらめなら $\theta$ も一様に出そうに思えますが、そうはなりません。

```python
rng = np.random.default_rng(0)
cloud = rng.uniform(-1, 1, size=(200_000, 3))
cloud = cloud[np.linalg.norm(cloud, axis=1) < 1]   # 半径 1 の球の中の点だけ残す
th_c = np.arccos(cloud[:, 2] / np.linalg.norm(cloud, axis=1))

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(th_c, bins=40, density=True, alpha=0.7, label="ばらまいた点")
tt = np.linspace(0, np.pi, 200)
axes[0].plot(tt, np.sin(tt) / 2, "k--", label=r"$\sin\theta/2$")
axes[0].set_xlabel(r"$\theta$ [rad]")
axes[0].set_ylabel("割合の密度 [1/rad]")
axes[0].set_title(r"$\theta$ は一様でない（赤道あたりが多い）")
axes[1].hist(np.cos(th_c), bins=40, density=True, alpha=0.7, label="ばらまいた点")
axes[1].axhline(0.5, color="k", ls="--", label="一様（1/2）")
axes[1].set_xlabel(r"$\cos\theta$")
axes[1].set_ylabel("割合の密度")
axes[1].set_title(r"$\cos\theta$ は一様")
for ax in axes:
    ax.legend()
    ax.grid(True)
plt.tight_layout()
plt.show()
```

$\theta$ は赤道（$\pi/2$）のあたりに多く、極のあたりには少なくなっています。極のそばは、球の表面のうちのせまい所しか占めないからです。$\cos\theta$ で数えると一様になります（$d(\cos\theta) = -\sin\theta\,d\theta$ なので、$\sin\theta\,d\theta$ の重みがちょうど吸収されます）。球座標で $|\psi|^2$ を足すときは、必ずこの $r^2\sin\theta$ を掛けることを忘れないようにしましょう。

### ラプラシアンを球座標で書く（結果だけ使う）

シュレーディンガー方程式の $\nabla^2$ を、$r$・$\theta$・$\phi$ での偏微分で書き直すと

$$
\nabla^2\psi = \frac{1}{r^2}\frac{\partial}{\partial r}\!\left(r^2\frac{\partial\psi}{\partial r}\right) + \frac{1}{r^2}\left[\frac{1}{\sin\theta}\frac{\partial}{\partial\theta}\!\left(\sin\theta\,\frac{\partial\psi}{\partial\theta}\right) + \frac{1}{\sin^2\theta}\frac{\partial^2\psi}{\partial\phi^2}\right]
$$

になります。導き方は、偏微分のくさり（合成関数の微分）を何回も使う長い計算なので、ここでは **結果だけ使います**（教材1 第17回）。その代わり、SymPy で、いくつかの関数について「$x$・$y$・$z$ で計算した $\nabla^2$」と「球座標の式で計算した $\nabla^2$」が同じになるかを確かめます。

```python
def laplacian_sph(F):
    """球座標 (r, θ, φ) でのラプラシアン（上の式）"""
    radial = sp.diff(r_s**2 * sp.diff(F, r_s), r_s) / r_s**2
    angular = (sp.diff(sp.sin(th_s) * sp.diff(F, th_s), th_s) / sp.sin(th_s)
               + sp.diff(F, ph_s, 2) / sp.sin(th_s)**2)
    return radial + angular / r_s**2

tests = [z, x**2 + y**2, x * y * sp.exp(-(x**2 + y**2 + z**2)), 1 / sp.sqrt(x**2 + y**2 + z**2)]
for f in tests:
    lap_from_cart = laplacian_cart(f).subs(to_sph)   # x, y, z で計算してから球座標に直す
    lap_from_sph = laplacian_sph(f.subs(to_sph))    # 球座標に直してから、上の式で計算する
    print(f"f = {f}：差 = {sp.simplify(lap_from_cart - lap_from_sph)}、∇²f = {sp.simplify(lap_from_sph)}")
```

4つとも差は 0 です。$1/r$ のラプラシアンが 0 になっていることにも注目しましょう（原点を除きます）。$1/r$ は電気の力の位置エネルギーの形で、第18回「水素原子」で使います。

式の形を読んでおきます。かっこ $[\;]$ の中は $\theta$ と $\phi$ だけで計算できる部分で、向きによる変わり方を表しています。これを $\Lambda$（ラムダの大文字）と書くことにすると

$$
\nabla^2\psi = \frac{1}{r^2}\frac{\partial}{\partial r}\!\left(r^2\frac{\partial\psi}{\partial r}\right) + \frac{1}{r^2}\,\Lambda\psi, \qquad \Lambda = \frac{1}{\sin\theta}\frac{\partial}{\partial\theta}\!\left(\sin\theta\,\frac{\partial}{\partial\theta}\right) + \frac{1}{\sin^2\theta}\frac{\partial^2}{\partial\phi^2}
$$

です。$\psi$ が $r$ だけで決まる（どの向きにも同じ、**球対称** な）ときは $\Lambda\psi = 0$ で、1つ目の項だけが残ります。

### やってみよう

`tests` のリストに、`sp.exp(-sp.sqrt(x**2 + y**2 + z**2))`（$e^{-r}$）を足してみましょう。球対称なので、$\nabla^2 e^{-r} = e^{-r}(1 - 2/r)$ になるはずです。1つ目の項 $\dfrac{1}{r^2}\dfrac{d}{dr}\!\left(r^2\dfrac{de^{-r}}{dr}\right)$ を手で計算して、合っているか確かめましょう。

## 中心力：距離の部分と、向きの部分に分かれる

### 変数分離をもう一度

位置エネルギーが中心からの距離 $r$ だけで決まる $V(r)$ のとき、力はいつも中心を向くか、中心から外を向きます（**中心力**）。原子核が電子を引く電気の力や、球の箱の壁が、その例です。このとき、立体の箱と同じように、$\psi$ を「$r$ だけの関数」×「向きだけの関数」の形

$$
\psi(r, \theta, \phi) = R(r)\,Y(\theta, \phi)
$$

で探します。上のラプラシアンを使ってシュレーディンガー方程式に入れると、$\Lambda$ は $\theta$ と $\phi$ にしか効かず、$r$ の微分は $R$ にしか効かないので

$$
-\frac{\hbar^2}{2m}\left[\frac{Y}{r^2}\frac{d}{dr}\!\left(r^2\frac{dR}{dr}\right) + \frac{R}{r^2}\,\Lambda Y\right] + V(r)\,RY = E\,RY
$$

です。両辺に $-2mr^2/(\hbar^2RY)$ を掛けて並べかえると

$$
\underbrace{\frac{1}{R}\frac{d}{dr}\!\left(r^2\frac{dR}{dr}\right) - \frac{2mr^2}{\hbar^2}\bigl(V(r) - E\bigr)}_{r\ \text{だけで決まる}} = \underbrace{-\frac{\Lambda Y}{Y}}_{\theta,\ \phi\ \text{だけで決まる}}
$$

となります。立体の箱のときと同じ理屈で、両辺は定数でなければなりません。その定数を $\lambda$ と書くと、式は2つに分かれます。

$$
\Lambda Y = -\lambda\,Y \qquad \text{（向きの式）}
$$

$$
-\frac{\hbar^2}{2m}\frac{1}{r^2}\frac{d}{dr}\!\left(r^2\frac{dR}{dr}\right) + \left[V(r) + \frac{\hbar^2\lambda}{2mr^2}\right]R = E\,R \qquad \text{（距離の式）}
$$

大事なのは、**向きの式には $V$ も $E$ も入っていない** ことです。だから、向きの部分 $Y$ の形は、$V(r)$ がどんな形でも（球の箱でも、水素原子でも）共通です。

### 向きの式の答え：$\lambda = \ell(\ell + 1)$（結果だけ）

向きの式 $\Lambda Y = -\lambda Y$ は、どんな $\lambda$ でも解けるわけではありません。$Y$ が球の表面の上で、どこでも有限で（特に北極 $\theta = 0$ と南極 $\theta = \pi$ で無限大にならず）なめらかにつながり、$\phi$ を $2\pi$ 回すと元に戻る（1周して同じ場所に戻れば同じ値）という条件を付けると、許されるのは

$$
\lambda = \ell(\ell + 1) \qquad (\ell = 0, 1, 2, 3, \dots)
$$

のときだけであることが知られています。1次元の箱で、壁の条件からエネルギーがとびとびになったのと同じ仕組みで、ここでは「球の表面の上で、極でも無限大にならず、1周すると元に戻る」という条件が、$\lambda$ をとびとびにしています（$\lambda$ が $\ell(\ell+1)$ の形でないと、$Y$ は北極か南極で無限大になってしまいます）。導き方と、$Y$ がどんな形をしているか、$\ell$ が何を表しているか（角運動量の大きさ）は、第17回「量子の角運動量：とびとびの値と、向きによる波動関数の形（球面調和関数）」で扱います。ここでは結果だけ使い、いくつかの簡単な $Y$ で $\Lambda Y = -\ell(\ell+1)Y$ になっていることを SymPy で確かめるだけにします。

```python
def Lambda(Y):
    """ラプラシアンの向きの部分 Λ"""
    return sp.diff(sp.sin(th_s) * sp.diff(Y, th_s), th_s) / sp.sin(th_s) + sp.diff(Y, ph_s, 2) / sp.sin(th_s)**2

for Y in [sp.Integer(1), sp.cos(th_s), sp.sin(th_s) * sp.exp(sp.I * ph_s), 3 * sp.cos(th_s)**2 - 1, sp.cos(th_s)**2]:
    print(f"Y = {Y}：ΛY / Y = {sp.simplify(Lambda(Y) / Y)}")
```

- 定数（どの向きにも同じ）は $\Lambda Y = 0$ で、$\ell = 0$
- $\cos\theta$ と $\sin\theta\,e^{i\phi}$ は $\Lambda Y = -2Y$ で、$\ell(\ell+1) = 2$、つまり $\ell = 1$。$\cos\theta = z/r$ なので、$z$ の向きに偏った形です
- $3\cos^2\theta - 1$ は $-6Y$ で、$\ell(\ell+1) = 6$、つまり $\ell = 2$
- $\cos^2\theta$ だけでは $\Lambda Y / Y$ が定数にならず、向きの式の解ではありません

同じ $\ell = 1$ に $\cos\theta$ と $\sin\theta\,e^{i\phi}$ の2つがあることから想像できるように、1つの $\ell$ には向きの違う $Y$ がいくつもあります。その数は $2\ell + 1$ 個であることが知られています（結果だけ。第17回で扱います）。距離の式には $\lambda = \ell(\ell+1)$ しか入っていないので、この $2\ell + 1$ 個の状態は同じエネルギーになります。立方体の縮退が立方体の対称性から来ていたように、この縮退は **球がどの向きに回しても同じ形** であることから来ています。

### 距離の式を1次元の形にする：$u = rR$

距離の式は、$u(r) = r\,R(r)$ とおくと、ずっと見やすくなります。積の微分を2回使うと

$$
\frac{1}{r^2}\frac{d}{dr}\!\left(r^2\frac{dR}{dr}\right) = \frac{1}{r}\frac{d^2u}{dr^2}
$$

となるからです（SymPy で下で確かめます）。距離の式に入れて $r$ を掛けると

$$
-\frac{\hbar^2}{2m}\frac{d^2u}{dr^2} + \left[V(r) + \frac{\hbar^2\,\ell(\ell+1)}{2mr^2}\right]u = E\,u
$$

です。これは、**第1部で解いてきた1次元のシュレーディンガー方程式と同じ形** で、位置エネルギーだけが

$$
V_{\text{有効}}(r) = V(r) + \frac{\hbar^2\,\ell(\ell+1)}{2mr^2}
$$

に置きかわっています。これを **有効ポテンシャル**（有効な位置エネルギー）といいます。違いは、$r$ が $0$ から $\infty$ までしかないことです。原点での条件は $u(0) = 0$ です（$R$ が原点で有限なら $u = rR$ は原点で 0 です。距離の式には、原点で無限大になる解もあります。$\ell = 0$ では $R \propto 1/r$ のようにふるまう解で、これは原点でシュレーディンガー方程式を満たしません（$1/r$ のラプラシアンは原点の外では 0 ですが、原点に点のような「わき出し」をもつためです）。$\ell \ge 1$ では $R \propto 1/r^{\ell+1}$ のようにふるまう解で、原点の近くで $|R|^2r^2$ の積分が無限大になり、規格化できません。どちらも除きます。結果だけ使います）。つまり、原点に **壁がある** 1次元の問題になります。

規格化は、$Y$ を球の表面で $\int\!\!\int |Y|^2\sin\theta\,d\theta\,d\phi = 1$ とそろえておけば、体積要素 $r^2\sin\theta$ のうち $r^2$ が残って

$$
\int |\psi|^2\,dV = \int_0^\infty |R|^2\,r^2\,dr = \int_0^\infty |u|^2\,dr = 1
$$

です。$|u(r)|^2 = r^2|R(r)|^2$ は「中心からの距離が $r$ と $r + dr$ の間に見つかる確率」を $dr$ で割ったもの（距離の確率密度）になっていて、第1部 第5回の $P(r)$ にあたります。

SymPy で $u = rR$ の書きかえと、もう1つ、$\psi = R(r)\cos\theta$（$\ell = 1$ の向き）を球座標のラプラシアンに入れると、距離の式に $\ell(\ell+1)/r^2 = 2/r^2$ の項がひとりでに出てくることを確かめます。

```python
R_f = sp.Function("R")
u_f = sp.Function("u")
print("∇²(u/r) − u''/r =", sp.simplify(laplacian_sph(u_f(r_s) / r_s) - sp.diff(u_f(r_s), r_s, 2) / r_s))
print("∇²(R cosθ) / cosθ =", sp.expand(sp.simplify(laplacian_sph(R_f(r_s) * sp.cos(th_s)) / sp.cos(th_s))))
```

1行目は 0 で、書きかえが正しいことが分かります。2行目は $R'' + \dfrac{2}{r}R' - \dfrac{2}{r^2}R$ で、最後の $-2R/r^2$ が、向きが $\cos\theta$ であることから出てきた項です。

## 遠心力の項：回ると、中心から押し出される

### 古典力学では

$\hbar^2\ell(\ell+1)/(2mr^2)$ の項の意味を、古典力学で考えます。中心力の下で動く粒子の速度を、中心から外向きの成分 $v_r$ と、それに直角な（回る向きの）成分 $v_\perp$ に分けると、運動エネルギーは $\frac12 mv_r^2 + \frac12 mv_\perp^2$ です。角運動量の大きさは $L = mrv_\perp$ で、中心力では $L$ が一定に保たれます（教材2 第14回「物を回そうとする働き（トルク）と角運動量の保存（数学：外積）」）。$v_\perp = L/(mr)$ を入れると、エネルギーは

$$
E = \frac12 mv_r^2 + \underbrace{\frac{L^2}{2mr^2} + V(r)}_{r\ \text{だけで決まる}}
$$

と書けます。$L$ が一定なので、$r$ の動きは、位置エネルギーが $V(r) + L^2/(2mr^2)$ の1次元の運動と同じです。$L^2/(2mr^2)$ は $r$ が小さいほど大きく、粒子を中心から外へ押し返します。$-d/dr$ をとると力は $L^2/(mr^3) = mv_\perp^2/r$ の外向きで、回る立場から見た **遠心力**（教材2 第16回「動いている乗り物の中から見た運動（慣性力・遠心力・コリオリの力）」）と同じ大きさです。そこで $L^2/(2mr^2)$ を **遠心力の項**（遠心力のポテンシャル）といいます。

### 量子力学では

量子力学の距離の式と比べると、$L^2$ のところが $\hbar^2\ell(\ell+1)$ になっています。つまり、角運動量の大きさの2乗 $L^2$ は、とびとびの値 $\hbar^2\ell(\ell+1)$（$\ell = 0, 1, 2, \dots$）をとる、ということを示しています。$\ell$ が角運動量を表すことと、なぜ $\ell^2$ ではなく $\ell(\ell+1)$ なのかは、第17回でくわしく見ます。$\ell = 0$ の状態は、角運動量が 0 で、遠心力の項がありません。

遠心力の項の大きさを、電子で見積もります。$\hbar^2/(2m_e) = 0.0381$ eV·nm² なので、$r = 0.1$ nm（原子くらい）、$\ell = 1$ では $0.0381 \times 2/0.01 \approx 7.6$ eV で、原子の中の電子のエネルギー（数 eV〜十数 eV）と同じくらいの大きさです。原子の中では、遠心力の項を無視できません。

単位も確かめます。$\hbar^2/(mr^2)$ は、第1部 第6回の箱の $\hbar^2/(mL^2)$ と同じ形で、エネルギーの単位です。$\ell(\ell+1)$ は単位のない数です。

```python
r_plot = np.linspace(0.02, 1.0, 500)               # 中心からの距離 [nm]
for ell in [0, 1, 2, 3]:
    plt.plot(r_plot, C_e * ell * (ell + 1) / r_plot**2, label=f"ℓ = {ell}")
plt.axvline(1.0, color="k", lw=3)
plt.text(0.93, 8, "壁", fontsize=12)
plt.ylim(0, 10)
plt.xlabel("中心からの距離 r [nm]")
plt.ylabel(r"遠心力の項 $\hbar^2\ell(\ell+1)/(2m_e r^2)$ [eV]")
plt.title("半径 1 nm の球の箱の中の電子の有効ポテンシャル（箱の中は V = 0）")
plt.legend()
plt.grid(True)
plt.show()
```

$\ell$ が大きいほど、中心の近くが高い壁のようになり、粒子は中心から遠ざけられます。$\ell = 0$ だけは、中心の近くにも来られます。

### やってみよう

`C_e` を電子の質量のかわりに陽子の質量で計算した値（`hbar**2 / (2 * m_p) / e / nm**2`）にして、$r$ を fm（$10^{-6}$ nm）の単位で考えると、原子核の中（$r \approx 5$ fm）で $\ell = 1$ の遠心力の項は何 MeV くらいになるでしょうか。計算してみましょう。

## 球の箱（無限に深い球の井戸）

半径 $a$ の球の中に閉じこめた粒子を考えます。

$$
V(r) = \begin{cases} 0 & (r < a) \\ \infty & (r \ge a) \end{cases}
$$

壁の条件は、$u(a) = 0$ です。原点の条件 $u(0) = 0$ と合わせると、距離の式は「$0 < r < a$ の中で、有効ポテンシャル $\hbar^2\ell(\ell+1)/(2mr^2)$ の上を動き、両端で 0」という1次元の問題です。

### $\ell = 0$：1次元の箱とまったく同じ

$\ell = 0$ では遠心力の項が無いので、距離の式は

$$
-\frac{\hbar^2}{2m}\frac{d^2u}{dr^2} = E\,u, \qquad u(0) = u(a) = 0
$$

で、**幅 $a$ の1次元の箱の式そのもの** です。第1部 第6回の答えがそのまま使えて

$$
u_n(r) = \sqrt{\frac{2}{a}}\sin\frac{n\pi r}{a}, \qquad E_n = \frac{\hbar^2\pi^2n^2}{2ma^2} \qquad (n = 1, 2, 3, \dots)
$$

です。第1部 第6回の量子ドットの見積もりで「半径 $R$ の球の箱のいちばん低いエネルギーは、幅 $R$ の1次元の箱の $E_1$ と同じ式になる（結果だけ使う）」と書いたのは、ここから来ています。

3次元の波動関数に戻すと、$Y = 1/\sqrt{4\pi}$（定数を球の表面で規格化したもの）を使って

$$
\psi_n(r) = \frac{u_n(r)}{r}\cdot\frac{1}{\sqrt{4\pi}} = \frac{1}{\sqrt{2\pi a}}\,\frac{\sin(n\pi r/a)}{r}
$$

です。$r \to 0$ で $\sin(n\pi r/a)/r \to n\pi/a$ なので、中心でも $\psi$ は有限です（$\cos$ を使った $\cos(kr)/r$ も $\nabla^2$ の式の形だけは満たしますが、中心で無限大になり、上で述べた理由で除きます）。SymPy で、シュレーディンガー方程式・壁の条件・規格化を確かめます。

```python
a_s, k_s = sp.symbols("a k", positive=True)
n_s = sp.symbols("n", positive=True, integer=True)
psi_s0 = sp.sin(n_s * sp.pi * r_s / a_s) / (r_s * sp.sqrt(2 * sp.pi * a_s))
E_s0 = sp.simplify(-hb**2 / (2 * m) * laplacian_sph(psi_s0) / psi_s0)
print("E =", E_s0)
print("壁 r = a で ψ =", sp.simplify(psi_s0.subs(r_s, a_s)))
print("中心 r → 0 で ψ →", sp.limit(psi_s0, r_s, 0))
print("規格化 ∫|ψ|² dV =", sp.simplify(sp.integrate(psi_s0**2 * r_s**2 * sp.sin(th_s), (r_s, 0, a_s), (th_s, 0, sp.pi), (ph_s, 0, 2 * sp.pi))))
```

半径 1 nm の球の電子で、$n = 1, 2, 3$ の $\psi_n$（中心からの距離ごとの値）と、距離の確率密度 $|u_n|^2 = 4\pi r^2|\psi_n|^2$ を描きます。

```python
a_sph = 1.0                                         # 球の半径 [nm]
rr = np.linspace(1e-6, a_sph, 1001)                 # 中心からの距離 [nm]（r = 0 での割り算を避ける）
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for n in [1, 2, 3]:
    u_n = np.sqrt(2 / a_sph) * np.sin(n * np.pi * rr / a_sph)
    psi_n = u_n / rr / np.sqrt(4 * np.pi)
    E_n = C_e * np.pi**2 * n**2 / a_sph**2
    axes[0].plot(rr, psi_n, label=f"n = {n}（{E_n:.3f} eV）")
    axes[1].plot(rr, u_n**2, label=f"n = {n}")
    print(f"n = {n}：E = {E_n:.4f} eV、∫|u|² dr = {trapezoid(u_n**2, rr):.4f}")
axes[0].set_ylabel(r"$\psi_n(r)$ [nm$^{-3/2}$]")
axes[0].set_title(r"波動関数 $\psi_n$（どの向きにも同じ）")
axes[1].set_ylabel(r"$|u_n|^2 = 4\pi r^2|\psi_n|^2$ [1/nm]")
axes[1].set_title("中心からの距離の確率密度")
for ax in axes:
    ax.set_xlabel("中心からの距離 r [nm]")
    ax.axhline(0, color="k", lw=0.8)
    ax.legend()
    ax.grid(True)
plt.tight_layout()
plt.show()
```

$\psi_n$ は中心でいちばん大きく、$n = 2$ では1か所、$n = 3$ では2か所で 0 になります。1次元の箱の「節」が、3次元では中心を囲む **球の形の面**（節面）になっています。一方、距離の確率密度 $|u_n|^2$ は中心で 0 です。中心は1点しかなく、そのまわりの殻の体積 $4\pi r^2dr$ が小さいからです（第1部 第5回の水素原子と同じです）。

### $\ell \ge 1$：差分法で解く

$\ell \ge 1$ では遠心力の項が入り、もう $\sin$ では解けません。第1部 第8回の差分法で解きます。$0 < r < a$ を $N$ 個の内側の点 $r_j = j\,\Delta r$（$\Delta r = a/(N+1)$）に区切り、両端 $u_0 = u_{N+1} = 0$ とすると、$H$ は対角が $2C/\Delta r^2 + V_{\text{有効}}(r_j)$、その両隣が $-C/\Delta r^2$ の三重対角行列です（$C = \hbar^2/(2m)$）。まず、答えの分かっている $\ell = 0$ で、点の数を変えて確かめます。

```python
def sphere_levels(ell, N, a=1.0, n_states=3, C=C_e):
    """半径 a [nm] の球の箱の、角運動量 ℓ の下から n_states 個のエネルギー [eV] と u（各点の値）"""
    dr = a / (N + 1)
    r_in = np.arange(1, N + 1) * dr                 # 内側の点 [nm]
    diag = 2 * C / dr**2 + C * ell * (ell + 1) / r_in**2
    off = np.full(N - 1, -C / dr**2)
    E, vecs = eigh_tridiagonal(diag, off, select="i", select_range=(0, n_states - 1))
    return E, r_in, vecs / np.sqrt(dr)              # u を ∫|u|² dr = 1 にそろえる [nm^(-1/2)]

E_exact_s = C_e * np.pi**2 / a_sph**2
print("ℓ = 0 の最低エネルギー（厳密には", f"{E_exact_s:.8f} eV）")
for N in [50, 200, 1000, 4000]:
    E_num = sphere_levels(0, N)[0][0]
    print(f"  N = {N:5d}：{E_num:.8f} eV、相対誤差 {(E_num - E_exact_s) / E_exact_s:+.1e}")
```

点を4倍にするごとに誤差がおよそ 1/16 になり（$\Delta r^2$ に比例。第1部 第8回と同じ）、$N = 1000$ で相対誤差は $10^{-6}$ ほどです。同じ関数で $\ell = 1, 2$ も、点の数を変えて答えが落ち着くかを見ます。

```python
for ell in [1, 2]:
    print(f"ℓ = {ell}：", "  ".join(f"N = {N}: {sphere_levels(ell, N)[0][0]:.6f} eV" for N in [200, 1000, 4000]))
```

$N = 1000$ と $4000$ で、6けた目くらいまで同じです。

実は、$\ell \ge 1$ の答えも式で書けることが知られています。$u(r) = r\,j_\ell(kr)$ の形で、$j_\ell$ は **球ベッセル関数** と呼ばれる関数です（$j_0(x) = \sin x/x$ で、$\ell = 0$ では上の $\sin$ の答えに戻ります。結果だけ使います）。壁の条件 $j_\ell(ka) = 0$ から、$ka$ は $j_\ell$ が 0 になる点 $x_{\ell n}$（$n$ 番目）に限られ、$E = \hbar^2x_{\ell n}^2/(2ma^2)$ です。SciPy の `spherical_jn` で 0 になる点を探し、差分法と比べます。

```python
def jl_zeros(ell, n_zeros):
    """球ベッセル関数 j_ℓ(x) が 0 になる点（x > 0）を小さい順に n_zeros 個"""
    xs = np.linspace(0.5, 40, 4000)
    f = spherical_jn(ell, xs)
    roots = []
    for i in range(len(xs) - 1):
        if f[i] * f[i + 1] < 0:                     # 符号が変わる区間で brentq を使う
            roots.append(brentq(lambda t: spherical_jn(ell, t), xs[i], xs[i + 1]))
            if len(roots) == n_zeros:
                break
    return np.array(roots)

print(" ℓ   n    x_ℓn       式 [eV]      差分法 N=2000 [eV]")
for ell in range(4):
    E_num = sphere_levels(ell, 2000)[0]
    for n, xz in enumerate(jl_zeros(ell, 3), start=1):
        print(f"{ell:2d}  {n:2d}   {xz:8.4f}   {C_e * xz**2 / a_sph**2:9.5f}   {E_num[n - 1]:9.5f}")
```

$\ell = 0$ の $x_{0n}$ は $\pi, 2\pi, 3\pi$、$\ell = 1$ の最初は $4.4934$ で、差分法とよく合っています。

### エネルギーの段を、$\ell$ ごとに並べる

エネルギーの段を、$\ell$ ごとに列を分けて描きます。原子の分光学の習わしに従って、$\ell = 0, 1, 2, 3, 4$ を **s, p, d, f, g** という文字で呼び、$\ell$ が同じものの中で下から $n = 1, 2, \dots$ と番号を付けて「1s」「2p」のように書きます（この番号の付け方は、第18回「水素原子」で使う番号の付け方とは違うので注意しましょう）。各段には、向きの違う $2\ell + 1$ 個の状態があります。

```python
letters = "spdfghijk"                               # ℓ = 0〜8 の文字（ℓ = 7 を j とするのは原子核の習わし）
levels_sph = []                                     # (x², n, ℓ) を集める
for ell in range(9):                                # 下の「魔法の数」の表に出てくる段まで（ℓ = 7 も要る）
    for n, xz in enumerate(jl_zeros(ell, 4), start=1):
        levels_sph.append((xz**2, n, ell))
levels_sph.sort()

E_unit = C_e / a_sph**2                             # ħ²/(2m a²) [eV]
fig, ax = plt.subplots(figsize=(10, 6))
for x2, n, ell in levels_sph:
    E = x2 * E_unit
    if E > 4.5:
        continue
    ax.hlines(E, ell - 0.3, ell + 0.3, lw=2, color=f"C{ell}")
    ax.text(ell + 0.33, E, f"{n}{letters[ell]}（{2 * ell + 1}）", va="center", fontsize=9)
ax.set_xticks(range(7))
ax.set_xticklabels([f"ℓ = {l}（{letters[l]}）" for l in range(7)])
ax.set_xlim(-0.5, 7.0)
ax.set_ylabel("エネルギー [eV]")
ax.set_title("半径 1 nm の球の箱の電子：エネルギーの段（かっこの中は向きの違う状態の数 2ℓ+1）")
ax.grid(True, axis="y")
plt.show()
```

同じ $n$ で比べると、$\ell$ が大きいほどエネルギーが高くなっています。遠心力の項のぶん、エネルギーが上がるからです。また、1次元の箱には無かった並び方として、2s（$\ell = 0$ の2番目）が 1d（$\ell = 2$ の1番目）より上にきています。「節面の数」と「回る勢い」の両方でエネルギーが決まるので、段の並びは1次元より込み入ったものになります。

いちばん下の3つの $u$ を、$\ell$ ごとに描いて比べます。

```python
for ell in [0, 1, 2]:
    E, r_in, u = sphere_levels(ell, 1000)
    u0 = u[:, 0] * np.sign(u[np.argmax(np.abs(u[:, 0])), 0])   # 符号をそろえる
    plt.plot(r_in, u0**2, label=f"1{letters[ell]}（ℓ = {ell}、{E[0]:.3f} eV）")
plt.xlabel("中心からの距離 r [nm]")
plt.ylabel(r"距離の確率密度 $|u|^2$ [1/nm]")
plt.title("ℓ が大きいほど、中心から遠ざけられる")
plt.legend()
plt.grid(True)
plt.show()
```

$\ell$ が大きいほど、確率は壁のほうへ寄っています。$\ell \ge 1$ では、原点の近くで $u \propto r^{\ell + 1}$ のように速く 0 に近づくことが知られています（遠心力の項が中心を高い壁にしているためです）。

### やってみよう

`sphere_levels` の `a=1.0` を `a=2.0` にして（関数を呼ぶときに `sphere_levels(ell, 1000, a=2.0)` とする）、エネルギーが何倍になるか確かめましょう。式 $E = \hbar^2x_{\ell n}^2/(2ma^2)$ から、先に予想してから動かしましょう。

## 実例：量子ドット、原子の塊、原子核の殻

### 量子ドット：「人工原子」

第1部 第6回で、CdSe の量子ドットの光の色を、半径 $R$ の球の箱の $E_1$ を使って見積もりました。いまは、その $E_1 = \hbar^2\pi^2/(2mR^2)$ が球の箱の 1s のエネルギーであることを、自分で確かめたことになります。さらに、球の箱の段は 1s・1p・1d・… と、原子の中の電子の段（第18回「水素原子」や、第23回「たくさんの電子をもつ原子と周期表」で見ます）に似た名前で並びます。そのため、量子ドットは「人工原子」と呼ばれることがあります。

1s と 1p の差は、球の箱のモデルでは $(x_{11}^2 - \pi^2)\,\hbar^2/(2ma^2)$ です。第1部 第6回と同じ有効質量（CdSe の電子で $0.13\,m_e$、おおよその値）で、直径ごとに見積もります。

```python
me_eff = 0.13                                       # CdSe の電子の有効質量（電子の質量の何倍か、おおよその値）
x11 = jl_zeros(1, 1)[0]
for d in [3.0, 4.0, 6.0]:                           # 粒の直径 [nm]
    a_dot = d / 2
    unit = C_e / me_eff / a_dot**2                  # ħ²/(2m* a²) [eV]
    print(f"直径 {d:.0f} nm：1s = {np.pi**2 * unit:.3f} eV、1p = {x11**2 * unit:.3f} eV、差 = {(x11**2 - np.pi**2) * unit:.3f} eV")
```

直径 4 nm の粒では、1s と 1p の差が約 0.76 eV になります。ただし、第1部 第6回で見たのと同じく、無限に高い壁のモデルは、実際より閉じこめを強く見積もりやすい（壁の外へのしみ出しや、有効質量がエネルギーで変わることが入っていない）ので、数は目安です。

### 魔法の数：殻がいっぱいになると安定する

球の箱の段に、粒子を下から詰めていくことを考えます。電子や陽子・中性子は、1つの状態に1個しか入れず、スピン（第19回「小さな磁石としての電子（スピン）」）の向きが2通りあるので、1つの段（向きの違う $2\ell + 1$ 個の状態）には $2(2\ell + 1)$ 個まで入ります（パウリの原理。第22回「同じ粒子が2つ以上あるとき（フェルミ粒子とボース粒子、パウリの原理）」で扱います。ここでは結果だけ使います）。段を下から埋めたときの、粒子の数の合計を並べます。合計の右に、次の段までのエネルギーの隙間も書きます。

```python
total = 0
print("段      x²       入る数   合計    次の段までの隙間（x² の差）")
for i, (x2, n, ell) in enumerate(levels_sph[:14]):
    total += 2 * (2 * ell + 1)
    gap = levels_sph[i + 1][0] - x2
    print(f"{n}{letters[ell]}   {x2:7.2f}    {2 * (2 * ell + 1):3d}     {total:4d}     {gap:6.2f}")
```

合計は 2, 8, 18, 20, 34, 40, 58, 68, 90, 92, … と並びます。隙間の大きい所で区切られた粒子の数のところで、段のまとまり（**殻**）がちょうどいっぱいになり、次の粒子を入れるには大きなエネルギーが要るので、その数の集まりは特に安定になります。原子で、ヘリウム（電子 2 個）やネオン（電子 10 個）が反応しにくいのと同じ考え方です（原子の場合は第23回で見ます）。

表の隙間（$x^2$ の差）を見ると、大きいのは合計が 2, 8, 20, 34, 58, 92, 138 のところです（18 と 40 のあとの隙間は、それより小さめです）。

- **原子核**：陽子や中性子の数が 2, 8, 20, 28, 50, 82, 126 のとき、原子核が特に安定であることが、実験から分かっています（**魔法の数**。陽子と中性子は別々に数えます。たとえば酸素 16 は陽子 8・中性子 8、カルシウム 40 は陽子 20・中性子 20。126 は中性子の数で確かめられています）。球の箱のモデルで大きな隙間ができる数のうち、2, 8, 20 は原子核の魔法の数と合いますが、28, 50, 82, 126 は出てきません（逆に 34, 58, 92 のように、原子核では魔法の数でない所に大きな隙間ができます）。メイヤー（M. Goeppert Mayer）とイェンセン（J. H. D. Jensen、ハクセル・ズュースと共著）は、1949 年にそれぞれ独立に、スピンの向きと回る向きの組み合わせでエネルギーが変わる効果（**スピン軌道相互作用**）を強く入れると、段が組みかわって 28 以上の魔法の数がすべて出ることを示しました。この「殻模型」の仕事で、2人は 1963 年のノーベル物理学賞を受けています（ウィグナーと共に）
- **金属の原子の塊**：ナトリウムの原子が 4 個から 100 個ほど集まった塊を調べると、電子の数（原子1個から1個ずつ出る）が 8, 20, 40, 58, 92 の塊が特に多くできることが、1984 年にナイト（W. D. Knight）らの実験で見つかりました。塊全体を球の井戸とみなして、その中の電子の殻を考えるモデルで説明されます。ただし、この回の無限に深い井戸そのままでは合いません。無限に深い井戸では 34 のあとに大きな隙間があり、40 のあとの隙間は小さめですが、実験では 34 は目立たず、40 がはっきり出ます。井戸の縁をなめらかにする（壁の所で位置エネルギーがなだらかに上がる形にする）と、1f と 2p の段が近づいて 34 の隙間が小さくなり、40 の隙間が大きくなって、実験の数と合います

原子核の段の間隔の大きさも見積もっておきます。原子核の半径は、核子（陽子と中性子）の数を $A$ として、およそ $1.2\,A^{1/3}$ fm です（よく使われる目安の式）。カルシウム 40 なら約 4.1 fm で、そこに陽子を閉じこめた 1s のエネルギーは

```python
A = 40
R_nuc = 1.2 * A**(1 / 3) * 1e-15                    # 原子核の半径の目安 [m]
E1s = hbar**2 * np.pi**2 / (2 * m_p * R_nuc**2)
print(f"半径 {R_nuc * 1e15:.2f} fm の球の箱の陽子：1s = {E1s / e / 1e6:.1f} MeV、1p − 1s = {(x11**2 / np.pi**2 - 1) * E1s / e / 1e6:.1f} MeV")
```

で、10 MeV ほどです。段の間隔も 10 MeV ほどです。1 MeV は $10^6$ eV なので、原子の中の電子の段の間隔（1〜10 eV ほど）の 100 万倍ほどになります。原子核が出すガンマ線のエネルギー（多くは 0.1〜数 MeV）が、原子が出す光（目に見える光で 2〜3 eV）より、けた違いに大きいのは、このためです（ガンマ線のエネルギーは原子核の段の差で決まり、上の殻の間隔よりは小さいことが多いですが、それでも MeV の桁です）。本物の原子核の井戸は、深さが数十 MeV の有限の井戸で、縁もなめらかなので、数は目安です。

## 例題

### 例題1

辺が $L_x = L_y = 1$ nm、$L_z = 2$ nm の直方体の箱に閉じこめた電子について、エネルギーの低いほうから 6 つの段のエネルギー [eV] と縮退度、量子数の組を求めましょう。縮退が残るのはどうしてかを、箱の形から説明してください。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。直方体の箱で、2つの辺の長さが同じだと、どの量子数を入れかえてもエネルギーが変わりませんか。」

### 例題2

半径 2 nm の球の箱に閉じこめた電子について、1s・1p・1d・2s のエネルギー [eV] を求めましょう。また、1p から 1s に移るときに出る光子のエネルギーに当たる波長 [nm] を求めてください。半径を 1 nm にすると、この波長は何倍になりますか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。球の箱のエネルギーが半径 a にどう比例するか分かれば、波長が何倍になるかはどう決まりますか。」

### 例題3

球対称なガウス関数 $\psi(r) = A\,e^{-r^2/(2b^2)}$（$b > 0$ は長さ）について、SymPy で球座標の体積要素を使って次を求めましょう。

- 規格化の定数 $A$
- 中心からの距離の確率密度 $4\pi r^2|\psi|^2$ がいちばん大きくなる $r$
- 距離の期待値 $\langle r\rangle$

$b = 0.1$ nm のとき、それぞれ何 nm になりますか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。3次元で、r だけで決まる関数を全体の体積で積分するとき、r の積分に何を掛ければよいですか。」

### 例題4

同じ体積の立方体の箱と球の箱では、どちらのいちばん低いエネルギーが低いでしょうか。球の半径を $a$ として、体積 $4\pi a^3/3$ の立方体の辺 $L$ を求め、両方のいちばん低いエネルギーを $\hbar^2/(2ma^2)$ を単位にして比べましょう。結果を「波動関数が壁から離れていられるか」という見方で説明してみてください。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。立方体の箱のいちばん低いエネルギーは、辺 L を使ってどう書けますか。」

## この回のポイント

- 3次元のシュレーディンガー方程式は $-\frac{\hbar^2}{2m}\nabla^2\psi + V\psi = E\psi$。立体の箱は変数分離で3つの1次元の箱に分かれ、量子数が3つになる。立方体では対称性から同じエネルギーの状態がいくつもでき（縮退）、形をくずすと縮退がほどける
- 球座標は $x = r\sin\theta\cos\phi$、$y = r\sin\theta\sin\phi$、$z = r\cos\theta$。体積要素は $r^2\sin\theta\,dr\,d\theta\,d\phi$ で、ラプラシアンは距離の部分と向きの部分 $\Lambda$ に分かれる
- 中心力では $\psi = R(r)Y(\theta, \phi)$ に分かれ、向きの式から $\ell(\ell+1)$（$\ell = 0, 1, 2, \dots$）が出る。$u = rR$ は、遠心力の項 $\hbar^2\ell(\ell+1)/(2mr^2)$ を足した有効ポテンシャルの1次元の式に従う。球の箱の $\ell = 0$ は1次元の箱と同じ答えで、$\ell$ が大きいほどエネルギーが上がる

## 解答

### 例題1の解答

```python
levels_1 = box3d_levels(1.0, 1.0, 2.0)
for E, qs in levels_1[:6]:
    print(f"E = {E:.4f} eV、縮退度 {len(qs)}、組 {qs}")
```

$\varepsilon = \hbar^2\pi^2/(2m\cdot(1\ \mathrm{nm})^2) \approx 0.376$ eV を使うと、$E = \varepsilon\,(n_x^2 + n_y^2 + n_z^2/4)$ です。いちばん低いのは $(1, 1, 1)$ で $2.25\,\varepsilon \approx 0.846$ eV、次が $(1, 1, 2)$ で約 1.13 eV、その次が $(1, 1, 3)$ で約 1.60 eV です。$z$ の向きが長いので、$n_z$ を増やすほうが、$n_x$ や $n_y$ を増やすよりエネルギーが上がりにくくなっています。4番目の $(2, 1, 1)$ と $(1, 2, 1)$（約 1.97 eV）と、6番目の $(1, 2, 3)$ と $(2, 1, 3)$（約 2.73 eV）は縮退度 2 です。$L_x = L_y$ なので、箱を $z$ 軸のまわりに 90° 回しても同じ形で、$n_x$ と $n_y$ を入れかえてもエネルギーが変わらないからです。5番目（約 2.26 eV、$6\,\varepsilon$）は縮退度 3 で、$(1, 2, 2)$ と $(2, 1, 2)$ は入れかえの縮退ですが、$(1, 1, 4)$ は $1 + 1 + 16/4 = 1 + 4 + 4/4 = 6$ という数の上の偶然で同じエネルギーになっています（立方体の $27\,\varepsilon$ と同じ種類の縮退です）。

### 例題2の解答

```python
a2 = 2.0                                            # 球の半径 [nm]
names = [("1s", 0, 1), ("1p", 1, 1), ("1d", 2, 1), ("2s", 0, 2)]
E_dict = {}
for name, ell, n in names:
    xz = jl_zeros(ell, n)[n - 1]
    E_dict[name] = C_e * xz**2 / a2**2
    print(f"{name}：{E_dict[name]:.4f} eV")
dE = (E_dict["1p"] - E_dict["1s"]) * e              # [J]
lam = h * c / dE
print(f"1p → 1s：ΔE = {dE / e:.4f} eV、波長 = {lam * 1e9:.0f} nm")
print(f"半径 1 nm では波長は {(1.0 / a2)**2:.2f} 倍（ΔE が 1/a² に比例するので、波長は a² に比例）")
```

半径 2 nm では 1s ≈ 0.094 eV、1p ≈ 0.192 eV、1d ≈ 0.316 eV、2s ≈ 0.376 eV です。1p − 1s ≈ 0.098 eV で、波長は約 12600 nm（赤外線）です。エネルギーはすべて $1/a^2$ に比例するので、半径を 1 nm（半分）にすると差は 4 倍、波長は 1/4 倍（約 3200 nm）になります。

### 例題3の解答

```python
A_s, b_s = sp.symbols("A b", positive=True)
psi_g = A_s * sp.exp(-r_s**2 / (2 * b_s**2))
norm_g = sp.integrate(psi_g**2 * r_s**2 * sp.sin(th_s), (r_s, 0, sp.oo), (th_s, 0, sp.pi), (ph_s, 0, 2 * sp.pi))
A_val = sp.solve(sp.Eq(norm_g, 1), A_s)[0]
print("A =", sp.simplify(A_val))
P_g = sp.simplify((4 * sp.pi * r_s**2 * psi_g**2).subs(A_s, A_val))
print("距離の確率密度 =", P_g)
print("いちばん大きくなる r =", sp.solve(sp.diff(P_g, r_s), r_s))
r_mean = sp.simplify(sp.integrate(r_s * P_g, (r_s, 0, sp.oo)))
print("<r> =", r_mean, "≈", sp.N(r_mean.subs(b_s, 1)), "b")
b_nm = 0.1
print(f"b = {b_nm} nm：いちばん見つかりやすい距離 {b_nm:.3f} nm、<r> = {float(r_mean.subs(b_s, b_nm)):.4f} nm")
```

$A = (\pi b^2)^{-3/4}$ です。距離の確率密度は $\dfrac{4r^2}{\sqrt{\pi}\,b^3}e^{-r^2/b^2}$ で、いちばん大きくなるのは $r = b$（0.1 nm）、期待値は $\langle r\rangle = 2b/\sqrt{\pi} \approx 1.128\,b$（約 0.113 nm）です。$|\psi|^2$ そのものは中心でいちばん大きいのに、距離で見ると $r = b$ に山があるのは、殻の体積 $4\pi r^2dr$ の重みのためです。

### 例題4の解答

```python
L_over_a = (4 * np.pi / 3)**(1 / 3)                 # 同じ体積の立方体の辺 L / a
E_cube = 3 * np.pi**2 / L_over_a**2                 # 立方体の (1,1,1)：3π²ħ²/(2mL²) を ħ²/(2ma²) で割ったもの
E_sphere = np.pi**2                                 # 球の 1s：π²ħ²/(2ma²)
print(f"L = {L_over_a:.4f} a")
print(f"立方体：{E_cube:.3f}、球：{E_sphere:.3f}（単位 ħ²/(2ma²)）、立方体 / 球 = {E_cube / E_sphere:.3f}")
```

立方体の辺は $L = (4\pi/3)^{1/3}a \approx 1.61\,a$ で、いちばん低いエネルギーは立方体が約 $11.4$、球が約 $9.87$（単位 $\hbar^2/(2ma^2)$）です。球のほうが約 13 % 低くなります。波動関数は壁で 0 にならなければならず、壁に近いほど急に曲がる（運動エネルギーが上がる）必要があります。立方体では、角（かど）の所で3つの面が近くに集まっていて、そこへはほとんど広がれません。球は、どの向きにも中心から壁までの距離が同じで、同じ体積の中で壁からいちばん離れていられる形です。実際、同じ体積ならどんな形の箱よりも球のいちばん低いエネルギーが低いことが、数学で証明されています（ファーバー・クラーンの定理と呼ばれます）。

次の回：第17回「量子の角運動量：とびとびの値と、向きによる波動関数の形（球面調和関数）」
