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

# 教材7「量子力学」第1部 第8回　シュレーディンガー方程式をコンピュータで解く

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/7_quantum/part1/08_numerical.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

**この回でできるようになること**

- 時間を含まないシュレーディンガー方程式を、「エネルギーを変えながら壁の条件を満たす所を探す」撃ち込み法と、「2階微分を行列にして固有値を求める」差分法の2つのやり方で解き、箱の厳密解と比べて、刻みや格子の数で誤差がどう減るかを確かめる
- 式では解きにくい有限の深さの井戸を数値で解き、閉じこめられる状態の数が有限であることと、波動関数が壁の中にしみ出すことを見る
- 時間を含む式を、確率の合計が保たれるクランク・ニコルソン法で解き、第7回の波束の厳密な結果と比べる（簡単な陽的オイラー法では答えが壊れることも見る）

**先に済ませておく回**：第4回「シュレーディンガー方程式」、第6回「箱に閉じこめた粒子」（箱の厳密解 $E_n$ と $\varphi_n$ を答え合わせに使います）、第7回「波の固まりが動き、広がる」（ガウス波束の動き方と広がり方を答え合わせに使います）。微分方程式を少しずつ解く考えは教材1 第10回「微分方程式をコンピュータで少しずつ解く（オイラー法）」、行列は教材1 第22回「行列と連立一次方程式」と第23回「固有値と固有ベクトル（向きを変えないベクトル）」にあります（読んでいなくても、この回は使い方だけで進めます）

```python
# 先頭のセル：グラフで日本語を使うための準備
!pip install -q matplotlib-fontja
```

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib_fontja  # 日本語をグラフに出すため
from matplotlib import animation
from IPython.display import HTML
from scipy import constants as const
from scipy.integrate import solve_ivp, trapezoid   # 微分方程式を解く関数と、数値積分
from scipy.optimize import brentq                   # 関数が 0 になる所を探す関数
from scipy.linalg import eigh, eigh_tridiagonal     # 固有値と固有ベクトルを求める関数
from scipy import sparse                            # 0 の多い行列を扱う道具
from scipy.sparse.linalg import splu                # その行列で連立一次方程式を速く解く道具
import time

# 物理定数は scipy.constants の値（CODATA という国際的にまとめられた値）を使う
hbar = const.hbar    # ディラック定数 ħ [J·s]
e = const.e          # 電気素量 [C]（1 eV = e ジュール）
m_e = const.m_e      # 電子の質量 [kg]
nm, fs = 1e-9, 1e-15 # 1 nm [m]、1 fs（フェムト秒）[s]

# この回で使う単位：長さは nm、エネルギーは eV、時間は fs
C_e = hbar**2 / (2 * m_e) / e / nm**2   # ħ²/(2m_e) [eV·nm²]
hbar_eVfs = hbar / e / fs               # ħ [eV·fs]
print(f"ħ²/(2m_e) = {C_e:.6f} eV·nm²")
print(f"ħ = {hbar_eVfs:.6f} eV·fs")
```

## この回の問い：式で解けない井戸は、どうやって解くのか

第6回「箱に閉じこめた粒子」では、壁が限りなく高い箱で、時間を含まないシュレーディンガー方程式

$$
-\frac{\hbar^2}{2m}\frac{d^2\varphi}{dx^2} + V(x)\,\varphi = E\,\varphi
$$

を紙と鉛筆で解き、$E_n = \hbar^2\pi^2n^2/(2mL^2)$ を出しました。しかし、式できれいに解ける $V(x)$ はごくわずかです。壁の高さが有限の井戸、斜めの底、原子が並んだ形、実際の分子……となると、式だけではほとんど解けません。化学や半導体の研究で使われている量子力学の計算の多くは、この方程式（を少し直したもの）をコンピュータで解いています。

この回では、コンピュータで解く基本のやり方を3つ見ます。

- **撃ち込み法**：エネルギー $E$ を仮に決めて、左の壁から式に沿って $\varphi$ を少しずつ計算していき、右の壁で条件を満たすかを見る。満たさなければ $E$ を変えてやり直す（第6回で「$E$ をずらすと右の壁で 0 にならない」図を見たのが、この考えです）
- **差分法と固有値**：場所を細かい点に区切ると、2階微分が「行列」になり、シュレーディンガー方程式は「行列の固有値を求める問題」に変わる。すると、エネルギーと波動関数がまとめて出てくる
- **時間の変化**：時間を含む式も、同じ行列を使って少しずつ時刻を進めて解ける。ただし、進め方を間違えると確率の合計が保たれずに壊れる

どのやり方でも、まず答えの分かっている箱で試して、どれくらい正確かを確かめてから、答えの分からない井戸に使います。これは数値計算でいつも守る大事な手順です。

## 単位を nm・eV・fs に直す

電子の世界の量を m・J・s で書くと、$10^{-9}$ や $10^{-19}$ のような数ばかり出てきて、見通しが悪くなります。そこでこの回では、**長さを nm、エネルギーを eV、時間を fs（$10^{-15}$ s）** で測ります。

時間を含まない式を $\hbar^2/(2m)$ で割ると、

$$
\frac{d^2\varphi}{dx^2} = -\frac{E - V(x)}{C}\,\varphi, \qquad C = \frac{\hbar^2}{2m}
$$

です。$C$ は（エネルギー）×（長さ）$^2$ の単位をもつ量で、電子では上のセルで計算したとおり $C = 0.0381$ eV·nm² です。$x$ を nm、$E$ と $V$ を eV で書けば、右辺の $(E - V)/C$ は 1/nm² になり、左辺の $d^2\varphi/dx^2$（$\varphi$ を nm で2回割ったもの）と単位がそろいます。

時間を含む式 $i\hbar\,\partial\psi/\partial t = -C\,\partial^2\psi/\partial x^2 + V\psi$ では、$\hbar = 0.658$ eV·fs を使えば、両辺とも eV × $\psi$ の単位になります。

この単位で、第6回の幅 1 nm の箱の電子のエネルギーは $E_n = C\pi^2n^2/L^2 = 0.376\,n^2$ eV です。

```python
def E_box(n, L=1.0, C=C_e):
    """幅 L [nm] の箱の n 番目のエネルギー [eV]（第6回の厳密解）"""
    return C * np.pi**2 * n**2 / L**2

for n in range(1, 4):
    print(f"幅 1 nm の箱の電子：E{n} = {E_box(n):.6f} eV")
```

## 撃ち込み法：エネルギーを変えながら、壁の条件を満たす所を探す

### 左の壁から、式に沿って計算していく

箱（$0 < x < L$ で $V = 0$）の中で、左の壁から出発します。$\varphi(0) = 0$ は壁の条件です。傾き $\varphi'(0)$ は 0 以外ならいくつでもかまいません（式は $\varphi$ について1次なので、$\varphi$ 全体を何倍しても解のままで、大きさは後で規格化して決めればよいからです）。ここでは $\varphi'(0) = 1$ とします。

`solve_ivp` は、1階の微分方程式（の組）を、初めの値から少しずつ解いていく関数です（教材1 第10回のオイラー法を、ずっと賢くしたものと思ってください）。2階の式は、$y_0 = \varphi$、$y_1 = \varphi'$ の2つの量に分けると、1階の式の組

$$
\frac{dy_0}{dx} = y_1, \qquad \frac{dy_1}{dx} = -\frac{E - V(x)}{C}\,y_0
$$

になります。$E = 0.8E_1$、$E_1$、$1.2E_1$ で解いてみます。第6回では答えの $\sin kx$ を描きましたが、ここでは答えを知らないふりをして、式だけから計算します。

```python
L = 1.0                                    # 箱の幅 [nm]

def rhs_box(x, y, E):
    """箱の中（V = 0）の式を 1 階の組にしたもの。y = [φ, φ']"""
    return [y[1], -(E - 0.0) / C_e * y[0]]

def shoot(E, rtol=1e-10):
    """左の壁から φ(0) = 0、φ'(0) = 1 で出発して、x = L まで解く"""
    return solve_ivp(rhs_box, (0, L), [0.0, 1.0], args=(E,), rtol=rtol, atol=rtol * 1e-3,
                     dense_output=True)          # dense_output：途中の好きな x の値も出せるようにする

E1 = E_box(1, L)
x_plot = np.linspace(0, L, 201)
for ratio in [0.8, 1.0, 1.2]:
    sol = shoot(ratio * E1)
    end_value = np.round(sol.y[0, -1], 4) + 0.0  # 右の壁での φ（+ 0.0 は -0.0000 と出ないため）
    plt.plot(x_plot, sol.sol(x_plot)[0], lw=2,
             label=f"E = {ratio} × E1 = {ratio * E1:.3f} eV（右の壁で φ = {end_value:+.4f}）")
plt.axhline(0, color="k", lw=0.8)
plt.axvline(L, color="gray", ls=":")
plt.xlabel("位置 x [nm]")
plt.ylabel(r"$\varphi$（$\varphi'(0) = 1$ として計算、大きさはそろえていない）")
plt.title("撃ち込み法：左の壁から解いて、右の壁で 0 になるかを見る")
plt.ylim(-0.3 * L, 0.4 * L)
plt.legend(loc="lower left", fontsize=9)
plt.grid(True)
plt.show()
```

$E = E_1$ のときだけ、右の壁で $\varphi$ がちょうど 0 になりました（0 からのずれは計算の誤差ほどで、小数第4位までには表れません）。大砲の弾を、角度を変えながら撃って的に当てるのに似ているので、**撃ち込み法**（英語で shooting method）と呼ばれます。ここでは、変えるのは角度ではなくエネルギーです。

### 右の壁での値を、エネルギーの関数として見る

右の壁での値 $\varphi(L)$ を $E$ の関数 $f(E)$ と考えると、探したいのは $f(E) = 0$ となる $E$ です。0 から 15 eV まで描きます。

```python
def f_end(E):
    """エネルギー E [eV] で解いたときの、右の壁での φ の値"""
    return shoot(E).y[0, -1]

E_scan = np.linspace(0.05, 15, 300)
f_scan = np.array([f_end(E) for E in E_scan])

plt.plot(E_scan, f_scan, lw=2)
plt.axhline(0, color="k", lw=0.8)
for n in range(1, 7):
    if E_box(n, L) < 15:
        plt.axvline(E_box(n, L), color="gray", ls=":")
plt.xlabel("エネルギー E [eV]")
plt.ylabel(r"右の壁での値 $\varphi(L)$")
plt.title(r"$\varphi(L)$ が 0 になる所が、許されるエネルギー（点線は厳密解 $E_n$）")
plt.grid(True)
plt.show()
```

$f(E)$ は 0 の線を何度も横切り、横切る所が点線（厳密解 $E_1, E_2, \dots$）と重なっています。

0 になる所を細かく求めるには、`brentq` を使います。$f(a)$ と $f(b)$ の符号が違えば、$a$ と $b$ の間のどこかで $f = 0$ になります。その区間を半分ずつ狭めていけば、0 になる所に近づいていきます（**二分法**）。`brentq` は二分法をもっと速くした方法で、符号の違う2点を渡すと、その間の 0 を返します。上のグラフを描くのに計算した `f_scan` から、符号の変わり目を自動で拾って、区間として渡します。

```python
sign_change = np.where(np.sign(f_scan[:-1]) != np.sign(f_scan[1:]))[0]   # 符号が変わる場所
E_shoot = [brentq(f_end, E_scan[i], E_scan[i + 1], xtol=1e-14) for i in sign_change]
print("  n   撃ち込み法 [eV]     厳密解 [eV]        差 [eV]")
for n, E in enumerate(E_shoot, start=1):
    print(f"{n:3d}   {E:.10f}   {E_box(n, L):.10f}   {E - E_box(n, L):+.2e}")
```

撃ち込み法で求めた値は、厳密解と $2\times10^{-11}$ eV 以下の差で一致しました（$n$ が大きいほど差は少し大きくなります）。

### 刻みを変えると、答えはどう変わるか

`solve_ivp` は、$x$ の刻み（1歩で進む幅）を自分で選びます。選び方の目安が `rtol` で、「1歩ごとに許す誤差の割合」です。`rtol` を大きくする（いいかげんに解く）と、刻みが粗くなり、答えの $E_1$ がずれるはずです。何歩で解いたか（`len(sol.t)`）も表示します。

```python
print("   rtol     歩数      撃ち込み法の E1 [eV]     厳密解との差 [eV]")
for rtol in [1e-2, 1e-3, 1e-4, 1e-6, 1e-8, 1e-10]:
    E_try = brentq(lambda E: shoot(E, rtol).y[0, -1], 0.2, 0.6, xtol=1e-14)
    steps = len(shoot(E_try, rtol).t) - 1
    print(f"{rtol:8.0e}   {steps:4d}      {E_try:.12f}       {E_try - E1:+.2e}")
```

`rtol = 0.01`（5歩）では $E_1$ が 0.0014 eV ほど（0.4 %）ずれていますが、刻みを細かくするほど差は小さくなり、`rtol` $= 10^{-10}$（約 100 歩）では $10^{-12}$ eV より小さくなります。**数値で解いた答えは、刻みを変えて答えが落ち着くことを確かめてから使う**、というのがこの回の大事な習慣です。

### やってみよう

撃ち込み法の最初のセルの `L = 1.0` を `L = 2.0` にして（`shoot` も `L` を使います）、そのセルから、撃ち込み法と厳密解の差を並べたセルまでの3つを、順に動かし直しましょう。$E_1$ は何倍になりますか。第6回の $E_n \propto 1/L^2$ と合っていますか。終わったら `L = 1.0` に戻して、同じ3つのセルをもう一度動かしておきましょう（後のセルで `L` と `E1` を使います）。

## 差分法：2階微分を行列にする

撃ち込み法は分かりやすいのですが、エネルギーを1つずつ探す必要があります。次のやり方では、場所を細かい点に区切ることで、エネルギーと波動関数をまとめて求めます。

### 2階微分を、隣の点の値で近似する

場所を間隔 $\Delta x$ の点 $x_j = j\,\Delta x$ に区切り、$\varphi_j = \varphi(x_j)$ と書きます。2階微分は

$$
\frac{d^2\varphi}{dx^2}(x_j) \approx \frac{\varphi_{j+1} - 2\varphi_j + \varphi_{j-1}}{\Delta x^2}
$$

で近似できます。「右の傾き $(\varphi_{j+1} - \varphi_j)/\Delta x$ と左の傾き $(\varphi_j - \varphi_{j-1})/\Delta x$ の差を、さらに $\Delta x$ で割ったもの」で、傾きの変わり方（＝2階微分）を表しています。テイラー展開（教材1 第6回「近くを直線や放物線で近づける（テイラー展開）」）で $\varphi(x \pm \Delta x) = \varphi \pm \varphi'\Delta x + \tfrac12\varphi''\Delta x^2 \pm \tfrac16\varphi'''\Delta x^3 + \cdots$ を足すと、奇数乗の項が打ち消し合うので、誤差は $\Delta x^2$ に比例して小さくなることが分かります。$\sin(\pi x)$ の $x = 0.3$ で確かめます（厳密な2階微分は $-\pi^2\sin(\pi x)$）。

```python
x_test = 0.3
exact_d2 = -np.pi**2 * np.sin(np.pi * x_test)
print("    Δx        差分の近似          厳密な値          誤差      誤差の比")
prev = None
for dx in [0.1, 0.05, 0.025, 0.0125]:
    approx = (np.sin(np.pi * (x_test + dx)) - 2 * np.sin(np.pi * x_test) + np.sin(np.pi * (x_test - dx))) / dx**2
    err = approx - exact_d2
    ratio = "" if prev is None else f"{prev / err:.3f}"
    print(f"{dx:7.4f}   {approx:.10f}   {exact_d2:.10f}   {err:+.2e}   {ratio}")
    prev = err
```

$\Delta x$ を半分にするたびに、誤差がほぼ 1/4 になっています（誤差の比が 4）。$\Delta x^2$ に比例する、ということです。

### シュレーディンガー方程式が行列の式になる

幅 $L$ の箱を、内側の $N$ 個の点 $x_1, \dots, x_N$（$\Delta x = L/(N + 1)$）で表します。両端の壁 $x_0 = 0$ と $x_{N+1} = L$ では $\varphi = 0$ です。各点で式を書くと

$$
-C\,\frac{\varphi_{j+1} - 2\varphi_j + \varphi_{j-1}}{\Delta x^2} + V_j\,\varphi_j = E\,\varphi_j \qquad (j = 1, \dots, N)
$$

です。$N$ 個の値 $\varphi_1, \dots, \varphi_N$ を縦に並べたもの（ベクトル）を $\boldsymbol{\varphi}$ と書くと、この $N$ 本の式は、数を $N \times N$ の表に並べた **行列** $H$ を使って、まとめて

$$
H\boldsymbol{\varphi} = E\,\boldsymbol{\varphi}
$$

と書けます。行列 $H$ をベクトル $\boldsymbol{\varphi}$ に掛ける（$H\boldsymbol{\varphi}$）とは、「$H$ の $j$ 行目に並ぶ数を、$\varphi_1, \varphi_2, \dots, \varphi_N$ と順に掛けて足したもの」を $j$ 番目の値とする新しいベクトルを作ることです。上の式の左辺は $\varphi_{j-1}$、$\varphi_j$、$\varphi_{j+1}$ にそれぞれ $-C/\Delta x^2$、$2C/\Delta x^2 + V_j$、$-C/\Delta x^2$ を掛けて足したものなので、$H$ の対角（$j$ 行 $j$ 列）は $2C/\Delta x^2 + V_j$、その両隣（$j$ 行 $j \pm 1$ 列）は $-C/\Delta x^2$、それ以外は 0 です。$N = 4$ のときの $H$ を表示してみます（行列とベクトルの掛け算のきまりは、教材1 第22回「行列と連立一次方程式」）。

```python
def H_matrix(V, dx, C=C_e):
    """各点の V [eV] と間隔 dx [nm] から、差分にした H の行列 [eV] を作る"""
    N = len(V)
    return (np.diag(2 * C / dx**2 + V)
            + np.diag(np.full(N - 1, -C / dx**2), 1)
            + np.diag(np.full(N - 1, -C / dx**2), -1))

N_small = 4
dx_small = L / (N_small + 1)
np.set_printoptions(precision=3, suppress=True)
print(f"N = 4、Δx = {dx_small} nm の H [eV]：")
print(H_matrix(np.zeros(N_small), dx_small))
```

$H\boldsymbol{\varphi} = E\boldsymbol{\varphi}$ のように、「行列を掛けても向きが変わらず、ある数 $E$ 倍になるだけ」のベクトルを **固有ベクトル**、その数 $E$ を **固有値** といいます。つまり、**許されるエネルギーは行列 $H$ の固有値で、波動関数（の各点の値）は固有ベクトル** です。

固有値と固有ベクトルの数学は、第12回「数学：行列と固有値を急ぎ足で」（くわしくは教材1 第23回「固有値と固有ベクトル（向きを変えないベクトル）」）で扱います。この回では「こういう道具を使えば解ける」と使い方だけを見ます。SciPy の `eigh` は、$H$ のように左上と右下を結ぶ線について折り返して同じになる行列（**対称行列**）の固有値を小さい順に並べて返し、固有ベクトルを列（縦）に並べて返します。

```python
E_small, vec_small = eigh(H_matrix(np.zeros(N_small), dx_small))
print("N = 4 の固有値 [eV]：", E_small)
print("厳密解 E1〜E4 [eV]：", E_box(np.arange(1, 5)))
```

点がたった4つでも、$E_1 \approx 0.36$ eV と、厳密解 0.376 eV に近い値が出ました。上のほうの固有値ほどずれが大きいことも分かります。点を増やします。

### 点を増やして、厳密解と比べる

$N = 500$ にして、$E_1$ から $E_4$ と、波動関数を厳密解と比べます。固有ベクトルは「長さ（各成分の2乗の和の平方根）が 1」にそろえて返ってくるので、$\varphi_j = v_j/\sqrt{\Delta x}$ とすると、$\sum_j |\varphi_j|^2\Delta x = 1$ と規格化された波動関数になります。また、固有ベクトルは $-1$ を掛けても固有ベクトルなので、符号は厳密解に合わせます。

```python
def box_grid(N, L=1.0):
    """幅 L の箱の内側の N 個の点 [nm] と、その間隔 [nm]"""
    dx = L / (N + 1)
    return np.arange(1, N + 1) * dx, dx

N = 500
x_grid, dx = box_grid(N)
E_num, vecs = eigh(H_matrix(np.zeros(N), dx))
phi_num = vecs / np.sqrt(dx)                        # 規格化した波動関数 [nm^(-1/2)]

print("  n   差分法 [eV]       厳密解 [eV]       相対誤差")
for n in range(1, 5):
    print(f"{n:3d}   {E_num[n - 1]:.8f}   {E_box(n):.8f}   {(E_num[n - 1] - E_box(n)) / E_box(n):+.2e}")

fig, ax = plt.subplots(figsize=(9, 4.5))
for n in range(1, 5):
    exact = np.sqrt(2 / L) * np.sin(n * np.pi * x_grid / L)
    num = phi_num[:, n - 1] * np.sign(np.sum(phi_num[:, n - 1] * exact))   # 符号を厳密解に合わせる
    line, = ax.plot(x_grid, exact, lw=4, alpha=0.4)
    ax.plot(x_grid[::25], num[::25], "o", color=line.get_color(), ms=4, label=f"n = {n}")
    print(f"n = {n}：波動関数の差の最大 = {np.max(np.abs(num - exact)):.1e} nm^(-1/2)")
ax.set_xlabel("位置 x [nm]")
ax.set_ylabel(r"$\varphi_n$ [$\mathrm{nm^{-1/2}}$]")
ax.set_title("差分法（点、25 点おきに表示）と厳密解（太い線）")
ax.set_ylim(-1.6, 2.1)                              # 凡例を曲線の上に置くため、上に余白をとる
ax.legend(loc="upper center", ncol=4)
ax.grid(True)
plt.show()
```

$N = 500$ では、$E_1$ の相対誤差は $3\times10^{-6}$ ほどで、波動関数も厳密解と重なっています。

### 点の数で、誤差はどう減るか

$N$ を変えて、$E_1$ の相対誤差を両方の軸が対数の図に描きます。$N$ が大きくなると、対称行列の固有値をすべて求めるのは時間がかかります。そこで、ここでは `eigh_tridiagonal` を使います。この $H$ のように対角とその両隣だけが 0 でない行列（**三重対角行列**）専用の関数で、対角の並びとその隣の並びだけを渡せばよく、`select="i"` と `select_range=(0, 2)` で「小さいほうから 0〜2 番目だけ」求めることもできるので、速く計算できます。

```python
def box_levels(N, n_states=3, L=1.0):
    """幅 L の箱を内側の N 点で差分にしたときの、小さいほうから n_states 個の固有値 [eV]"""
    _, dx = box_grid(N, L)
    diag = np.full(N, 2 * C_e / dx**2)
    off = np.full(N - 1, -C_e / dx**2)
    return eigh_tridiagonal(diag, off, select="i", select_range=(0, n_states - 1), eigvals_only=True)

N_list = np.array([10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000])
rel_err = []
t_start = time.time()
for N_try in N_list:
    E1_num = box_levels(N_try)[0]
    rel_err.append(abs(E1_num - E1) / E1)
    print(f"N = {N_try:5d}（Δx = {L / (N_try + 1):.1e} nm）：E1 = {E1_num:.10f} eV、相対誤差 {rel_err[-1]:.2e}")
print(f"計算にかかった時間：{time.time() - t_start:.2f} 秒")
rel_err = np.array(rel_err)

plt.loglog(N_list, rel_err, "o-", lw=2, label=r"差分法の $E_1$ の相対誤差")
plt.loglog(N_list, rel_err[0] * (N_list[0] / N_list)**2, "k--", label=r"$1/N^2$ に比例する線")
plt.xlabel("点の数 N")
plt.ylabel("相対誤差")
plt.title("点の数を 10 倍にすると、誤差は 1/100")
plt.legend(loc="lower left")
plt.grid(True, which="both", alpha=0.4)
plt.show()
```

誤差は $1/N^2$（つまり $\Delta x^2$）に比例して減っています。2階微分の近似の誤差が $\Delta x^2$ に比例していたことの表れです。$N = 10000$ でも、三重対角の関数なら一瞬で計算でき、相対誤差は $10^{-8}$ ほどです。

### 上のほうのエネルギーほど、ずれる

同じ $N$ でも、$n$ が大きい状態ほど誤差が大きくなります。$N = 50$ で、すべての固有値を厳密解と比べます。

```python
N = 50
x_grid, dx = box_grid(N)
E_all = eigh(H_matrix(np.zeros(N), dx), eigvals_only=True)
n_all = np.arange(1, N + 1)
plt.plot(n_all, E_box(n_all), "k-", lw=2, label=r"厳密解 $C\pi^2 n^2/L^2$")
plt.plot(n_all, E_all, "o", ms=4, label="差分法（N = 50）")
plt.xlabel("番号 n")
plt.ylabel("エネルギー [eV]")
plt.title("格子で表せるのは、波長が点の間隔より十分長い状態だけ")
plt.legend(loc="upper left")
plt.grid(True)
plt.show()
for n in [1, 5, 10, 25, 50]:
    print(f"n = {n:2d}：波長 2L/n = {2 * L / n:.3f} nm（点の間隔の {2 * L / n / dx:.1f} 倍）、相対誤差 {(E_all[n - 1] - E_box(n)) / E_box(n):+.3f}")
```

$n$ が小さい所は厳密解の放物線に乗っていますが、$n$ が大きくなると下に外れ、$n = 50$ では厳密解の半分以下です。波長 $2L/n$ が点の間隔に近づくと、点の並びでは波の形を表しきれないからです。**差分法で信用できるのは、波長が点の間隔よりずっと長い（目安として 10 倍以上の）状態** です。

### やってみよう

`box_levels(N, n_states=10)` として、$N = 100$ と $N = 1000$ で $E_{10}$ の相対誤差を求めましょう。$E_1$ の相対誤差と比べて、およそ何倍ですか（ヒント：誤差は $(n\,\Delta x)^2$ に比例します）。

## 有限の深さの井戸：閉じこめられる状態は有限個、そして壁にしみ出す

いよいよ、式だけでは解きにくい井戸です。第6回の最後で一言だけ触れた、壁の高さが有限の井戸を解きます。

$$
V(x) = \begin{cases} 0 & (|x| < a/2) \\ V_0 & (|x| \ge a/2) \end{cases}
$$

幅 $a = 1$ nm、深さ $V_0 = 2$ eV とします。壁の外は本当はどこまでも続いていますが、コンピュータでは有限の範囲しか扱えないので、$-4$ nm から $4$ nm の外側に、限りなく高い壁を置きます（その場所で $\varphi = 0$）。この外側の壁が答えに影響しないかは、後で範囲を変えて確かめます。

差分法の関数を、どんな $V$ でも使えるようにまとめておきます。ここからは `eigh_tridiagonal` で、波動関数も一緒に求めます。

```python
def solve_levels(x, V, n_states, C=C_e):
    """等間隔の点 x [nm] の上の V [eV] について、小さいほうから n_states 個の
    エネルギー [eV] と、規格化した波動関数 [nm^(-1/2)]（列に並ぶ）を返す。
    x の両端のすぐ外では φ = 0 とする"""
    dx = x[1] - x[0]
    diag = 2 * C / dx**2 + V
    off = np.full(len(x) - 1, -C / dx**2)
    E, vecs = eigh_tridiagonal(diag, off, select="i", select_range=(0, n_states - 1))
    vecs = vecs / np.sqrt(dx)
    vecs = vecs * np.sign(vecs[np.argmax(np.abs(vecs), axis=0), np.arange(n_states)])  # いちばん大きい山を正にそろえる
    return E, vecs

a, V0 = 1.0, 2.0                       # 井戸の幅 [nm] と深さ [eV]
dx_w = 0.005                           # 点の間隔 [nm]
x_w = np.arange(-4 + dx_w, 4, dx_w)    # -4 nm と 4 nm の内側の点
V_w = np.where(np.abs(x_w) < a / 2, 0.0, V0)
E_w, phi_w = solve_levels(x_w, V_w, 6)
for n, E in enumerate(E_w, start=1):
    tag = "井戸に閉じこめられている（E < V0）" if E < V0 else "V0 より上"
    print(f"n = {n}：E = {E:.5f} eV  {tag}")
print("同じ幅の無限に深い箱：", np.round(E_box(np.arange(1, 4), L=a), 5), "eV")
```

$V_0$ より低いエネルギーの状態は、0.229 eV、0.887 eV、1.815 eV の3つだけです。どれも、同じ幅の無限に深い箱（0.376、1.504、3.384 eV）より低くなっています。

### $V_0$ より上の状態は、外側の壁で決まっている

$V_0$ より上の4番目以降は、何を表しているのでしょうか。計算の範囲（外側の壁の位置）を変えて比べます。点の間隔 `dx_w` は変えません。

```python
for x_max in [3.0, 4.0, 6.0, 8.0]:
    x_t = np.arange(-x_max + dx_w, x_max - dx_w / 2, dx_w)
    E_t, _ = solve_levels(x_t, np.where(np.abs(x_t) < a / 2, 0.0, V0), 6)
    print(f"範囲 ±{x_max} nm：", " ".join(f"{E:.5f}" for E in E_t), "eV")
```

下の3つ（$V_0$ より下）は、範囲を変えてもほとんど変わりません（±3 nm のときに3番目が小数第5位で1だけ違うほかは同じ）。一方、$V_0$ より上の状態は範囲を広げるほど下がり、$V_0 = 2$ eV に近づいていきます。これらは井戸に閉じこめられた状態ではなく、井戸の外へ出ていける粒子が、計算のために置いた外側の壁の間に閉じこめられているだけです。外側の壁を遠ざけると、そのエネルギーは $V_0$ より上にすき間なく並ぶようになります（ここでは結果だけ述べます）。

このように、**井戸に閉じこめられる状態（束縛状態）は有限個しかありません**。エネルギーが $V_0$ より高い粒子は、壁を越えて外へ出ていけるからです。無限に深い箱では、エネルギーの段が限りなく続いたのと対照的です。

### 壁の中へのしみ出し

3つの束縛状態の波動関数を、エネルギーの高さに描きます。

```python
n_bound = int(np.sum(E_w < V0))
fig, ax = plt.subplots(figsize=(9, 6))
ax.plot(x_w, V_w, "k", lw=2, label="位置エネルギー V(x)")
for n in range(n_bound):
    ax.axhline(E_w[n], color="gray", lw=0.6, ls="--")
    ax.plot(x_w, E_w[n] + 0.25 * phi_w[:, n] / np.abs(phi_w[:, n]).max(), lw=2, label=f"n = {n + 1}（E = {E_w[n]:.3f} eV）")
for n in range(1, 4):
    ax.plot([-a / 2, a / 2], [E_box(n, L=a)] * 2, ":", color="tab:red", lw=2)
ax.text(a / 2 + 0.05, E_box(3, L=a), "無限に深い箱の値（赤い点線）", color="tab:red", va="center")
ax.set_xlim(-2, 2)
ax.set_ylim(-0.2, 3.6)
ax.set_xlabel("位置 x [nm]")
ax.set_ylabel("エネルギー [eV]（曲線の縦の大きさは目安）")
ax.set_title("有限の深さの井戸（幅 1 nm、深さ 2 eV）の束縛状態")
ax.legend(loc="upper left", fontsize=9)
ax.grid(True)
plt.show()
```

波動関数は井戸の縁（$x = \pm 0.5$ nm）で 0 にならず、壁の中へしみ出して、なめらかに減っていきます。上の状態ほど、しみ出しが長く伸びています。

第4回の例題3で見たように、壁の中（$V_0 > E$）では $\varphi \propto e^{-\kappa|x|}$、$\kappa = \sqrt{(V_0 - E)/C}$ の形で減るはずです。しみ出す距離の目安 $1/\kappa$ と、壁の中に見つかる確率 $\int_{|x| > a/2}|\varphi|^2dx$ を計算し、波動関数が本当に $e^{-\kappa|x|}$ の形で減っているかも確かめます。

```python
outside = np.abs(x_w) >= a / 2
for n in range(n_bound):
    kappa = np.sqrt((V0 - E_w[n]) / C_e)                  # [1/nm]
    P_out = trapezoid(np.where(outside, phi_w[:, n]**2, 0.0), x_w)
    # x = 1.0 nm と 1.5 nm の値の比から、減り方を読み取る
    i1, i2 = np.argmin(np.abs(x_w - 1.0)), np.argmin(np.abs(x_w - 1.5))
    kappa_fit = np.log(np.abs(phi_w[i1, n] / phi_w[i2, n])) / (x_w[i2] - x_w[i1])
    print(f"n = {n + 1}：1/κ = {1 / kappa:.4f} nm（波動関数から読んだ値 {1 / kappa_fit:.4f} nm）、"
          f"壁の中に見つかる確率 = {P_out * 100:.1f} %")
```

いちばん下の状態では、しみ出す距離は約 0.15 nm、壁の中に見つかる確率は約 2.6 % です。波動関数から読み取った減り方は、$1/\kappa$ とぴったり合っています。3番目の状態は $V_0$ に近いので $1/\kappa$ が約 0.45 nm と長く、粒子の4割以上は壁の中に見つかります。古典の粒子なら $E < V_0$ の所には決して入れませんが、量子力学ではしみ出すのです。この壁が薄くて向こう側が再び低くなっていれば、粒子は壁をすり抜けて出ていけます。それを第9回「壁をすり抜ける（トンネル効果）」で扱います。

しみ出す分だけ、粒子が動ける幅が実質的に広がるので、エネルギーは無限に深い箱より低くなります。第6回の終わりで述べたことが、数で確かめられました。

### 束縛状態の数は、深さで決まる

井戸の深さ $V_0$ を変えて、束縛状態の数を数えます。幅 $a$・深さ $V_0$ の井戸では、束縛状態の数は

$$
\left\lceil \frac{a\sqrt{2mV_0}}{\pi\hbar} \right\rceil = \left\lceil \frac{a}{\pi}\sqrt{\frac{V_0}{C}} \right\rceil
$$

（$\lceil\ \rceil$ は「その数以上の最小の整数」、つまり切り上げ）であることが、式からも分かっています（ここでは結果だけ使い、数値の答えと比べます）。

```python
V0_list = np.linspace(0.05, 10, 60)
count_num, count_formula = [], []
for V0_try in V0_list:
    E_try, _ = solve_levels(x_w, np.where(np.abs(x_w) < a / 2, 0.0, V0_try), 8)
    count_num.append(np.sum(E_try < V0_try))
    count_formula.append(int(np.ceil(a / np.pi * np.sqrt(V0_try / C_e))))

plt.step(V0_list, count_formula, "k-", where="mid", lw=2, label="式（切り上げ）")
plt.plot(V0_list, count_num, "o", ms=5, label="差分法で数えた数")
plt.xlabel(r"井戸の深さ $V_0$ [eV]")
plt.ylabel("束縛状態の数")
plt.title("幅 1 nm の井戸：深いほど、閉じこめられる状態が増える")
plt.legend(loc="upper left")
plt.grid(True)
plt.show()
print("数が合わない深さ：", [f"{v:.2f} eV" for v, c1, c2 in zip(V0_list, count_num, count_formula) if c1 != c2])
```

深くするほど束縛状態は増えますが、どの深さでも有限個です。また、どんなに浅い井戸でも、少なくとも1つは束縛状態があります（1次元の井戸の特徴です。3次元では、浅すぎる井戸には束縛状態がありません）。数が合わない深さ（0.39 eV と 3.42 eV）は、どちらも新しい状態が現れる深さ（式で $V_0 = C\pi^2n^2/a^2$ = 0.376 eV、3.384 eV）のすぐ上です。現れたばかりの状態はエネルギーが $V_0$ のすぐ下にあるので $\kappa$ が小さく、しみ出しの距離 $1/\kappa$ が長くなります（0.39 eV の井戸で約 14 nm、3.42 eV で約 4 nm）。それが $\pm4$ nm の範囲に収まりきらず、外側の壁に押されてエネルギーが $V_0$ より上に上がってしまうので、差分法では数えられないのです。範囲を広げれば合うようになります。

### やってみよう

`V_w` の形を変えて、式では解けない井戸を解いてみましょう。たとえば底が斜めの井戸 `V_w = np.where(np.abs(x_w) < a / 2, 0.5 * (x_w + a / 2), V0)`（井戸の中で左から右へ 0.5 eV 上がる）にして、エネルギーと波動関数の図のセルを動かし直します。波動関数の山は、井戸の左右どちらに寄りますか。終わったら `V_w` を元の式に戻して、同じセルをもう一度動かしておきましょう（例題3と例題4で `E_w` などを使います）。

## 時間の変化を数値で解く

時間を含むシュレーディンガー方程式

$$
i\hbar\,\frac{\partial\psi}{\partial t} = -C\,\frac{\partial^2\psi}{\partial x^2} + V(x)\,\psi
$$

も、場所を点に区切ると、右辺は上で作った行列 $H$ を $\boldsymbol{\psi}$（各点の $\psi$ を並べたもの）に掛けたものになります。

$$
i\hbar\,\frac{d\boldsymbol{\psi}}{dt} = H\boldsymbol{\psi}
$$

これを時間の刻み $\Delta t$ ずつ進めて解きます。答え合わせには、第7回「波の固まりが動き、広がる」の、力がはたらかない電子のガウス波束（はじめの幅 $\sigma_0 = 0.5$ nm、中心の波数 $k_0 = 10$ /nm）を使います。第7回で見たように、$|\psi|^2$ は山の形（ガウス関数）のまま、中心が $x_0 + (\hbar k_0/m)t$、幅が $\sigma_0\sqrt{1 + (t/\tau)^2}$（$\tau = 2m\sigma_0^2/\hbar$）で動き、広がります。$\hbar/m = 2C/\hbar$ なので、この単位では速さは $2Ck_0/\hbar$ [nm/fs]、$\tau = \hbar\sigma_0^2/C$ [fs] と書けます。

```python
# 計算の範囲と点（両端のすぐ外は φ = 0 の壁）
dx_t = 0.01                                      # 点の間隔 [nm]
x_t = np.arange(-10, 40 + dx_t / 2, dx_t)        # [nm]
N_t = len(x_t)

# 第7回のガウス波束
x0, sigma0, k0 = 0.0, 0.5, 10.0                  # 中心 [nm]、幅 [nm]、波数 [1/nm]
v_group = 2 * C_e * k0 / hbar_eVfs               # 群速度 ħk0/m [nm/fs]
tau = hbar_eVfs * sigma0**2 / C_e                # τ = 2mσ0²/ħ [fs]
psi0 = (2 * np.pi * sigma0**2)**(-0.25) * np.exp(-(x_t - x0)**2 / (4 * sigma0**2) + 1j * k0 * x_t)

def exact_density(x, t):
    """第7回の結果：力を受けないガウス波束の |ψ|² [1/nm]"""
    s = sigma0 * np.sqrt(1 + (t / tau)**2)
    return np.exp(-(x - x0 - v_group * t)**2 / (2 * s**2)) / np.sqrt(2 * np.pi * s**2)

def mean_std(x, rho):
    """確率密度 rho の平均と標準偏差"""
    m = trapezoid(x * rho, x)
    return m, np.sqrt(trapezoid((x - m)**2 * rho, x))

# 力を受けない（V = 0）ときの H を、0 の多い行列（疎行列）として作る
H_free = sparse.diags([np.full(N_t - 1, -C_e / dx_t**2), np.full(N_t, 2 * C_e / dx_t**2),
                       np.full(N_t - 1, -C_e / dx_t**2)], [-1, 0, 1], format="csc")
print(f"点の数 {N_t}、群速度 {v_group:.4f} nm/fs、τ = {tau:.4f} fs")
print(f"はじめの確率の合計 = {trapezoid(np.abs(psi0)**2, x_t):.6f}")
```

`sparse.diags` は、対角とその両隣だけに数がある行列を、0 の所を覚えずに作ります（**疎行列** といいます）。点が 5000 個あると、行列には $5000 \times 5000 = 2500$ 万個の数が並びますが、0 でないのは 1 万 5 千個ほどだけなので、こうすると記憶も計算もずっと少なくて済みます。

### いちばん素直な進め方（陽的オイラー法）は壊れる

教材1 第10回のオイラー法と同じように、「今の傾きで $\Delta t$ だけ進める」と

$$
\boldsymbol{\psi}(t + \Delta t) = \boldsymbol{\psi}(t) - \frac{i\Delta t}{\hbar}H\boldsymbol{\psi}(t)
$$

です（今の値だけから次の値がそのまま出るので **陽的** オイラー法といいます）。$\Delta t = 0.01$ fs で、確率の合計がどうなるかを見ます。

```python
dt = 0.01                                        # 時間の刻み [fs]
psi = psi0.copy()
print("歩数   時刻 [fs]   確率の合計")
for step in range(1, 21):
    psi = psi - 1j * dt / hbar_eVfs * (H_free @ psi)
    if step in [1, 2, 5, 10, 15, 20]:
        print(f"{step:4d}   {step * dt:8.2f}   {trapezoid(np.abs(psi)**2, x_t):.4e}")
```

1 を保つはずの確率の合計が、はじめの 10 歩は少しずつ増え、その後一気にふくれ上がって、20 歩（0.2 fs）で $10^{21}$ を超えました。答えは完全に壊れています。

なぜでしょうか。$H$ は対称行列なので、どんな $\boldsymbol{\psi}$ も、$H$ の固有ベクトル（いろいろなエネルギーの状態）の足し合わせに分けることができ、確率の合計は、それぞれの成分の大きさの2乗を足したものになります（第12回「数学：行列と固有値を急ぎ足で」で扱う性質で、ここでは結果だけ使います）。そこで、成分ごとに考えます。エネルギー $E$ の固有ベクトルについては $H\boldsymbol{\psi} = E\boldsymbol{\psi}$ なので、1歩で $\boldsymbol{\psi}$ は $(1 - iE\Delta t/\hbar)$ 倍になります。この複素数の絶対値の2乗は $1 + (E\Delta t/\hbar)^2$ で、**必ず 1 より大きい** のです。本当の答えでは $e^{-iE\Delta t/\hbar}$ 倍（絶対値は 1）なので、1歩ごとに大きくなりすぎます。波束の中心のエネルギー $Ck_0^2 \approx 3.8$ eV では $1 + (3.8 \times 0.01/0.658)^2 \approx 1.003$ 倍で、はじめの 10 歩の少しずつの増え方はこれです。しかも、この格子で表せるいちばん高いエネルギーはおよそ $4C/\Delta x^2 \approx 1500$ eV と大きく、その成分は1歩で（絶対値の2乗で）$1 + (1500 \times 0.01/0.658)^2 \approx 500$ 倍ほどにもなります（はじめはほとんど含まれていなくても、計算の丸めの誤差でわずかに混ざり、それが爆発的に増えます）。$\Delta t$ を小さくしても、1歩ごとの倍率は 1 より大きいままなので、ふくれ方が遅くなるだけで、止まりはしません。

### クランク・ニコルソン法：確率の合計が保たれる

そこで、今の時刻と次の時刻の「平均」の傾きを使います。

$$
\left(1 + \frac{i\Delta t}{2\hbar}H\right)\boldsymbol{\psi}(t + \Delta t) = \left(1 - \frac{i\Delta t}{2\hbar}H\right)\boldsymbol{\psi}(t)
$$

（$1$ は対角に 1 が並ぶ行列（単位行列）のことです。）1947 年にイギリスのジョン・クランクとフィリス・ニコルソンが熱の伝わり方の式のために考えた方法で、**クランク・ニコルソン法** と呼ばれます。エネルギー $E$ の固有ベクトルについては、1歩で

$$
\frac{1 - iE\Delta t/(2\hbar)}{1 + iE\Delta t/(2\hbar)}
$$

倍になります。分子と分母は、実部が同じで虚部の符号だけが違う複素数なので、絶対値が等しく、**この倍率の絶対値はちょうど 1** です。どんなに高いエネルギーの成分も大きくなりすぎず、確率の合計が（丸めの誤差を除いて）正確に保たれます。このように、ベクトルの長さ（ここでは確率の合計）を変えない変換を **ユニタリ** な変換といいます。本当の時間変化（各成分が $e^{-iEt/\hbar}$ 倍になる）もユニタリで、クランク・ニコルソン法はこの性質を受け継いでいます。ただし、倍率の位相（複素数の角度）は $e^{-iE\Delta t/\hbar}$ と少しずれ、そのずれは $\Delta t$ を小さくするほど（$\Delta t^2$ に比例して）小さくなります。

ただし、次の時刻の値 $\boldsymbol{\psi}(t + \Delta t)$ に行列が掛かっているので、1歩ごとに連立一次方程式を解く必要があります（このように次の値が式の中に隠れている方法を **陰的** といいます）。行列は三重対角なので、`splu` で一度だけ準備（LU 分解という、解きやすい形への分け方）をしておけば、あとは各歩を速く解けます。

```python
def crank_nicolson(psi_start, H, dt, n_steps, record_every=None):
    """クランク・ニコルソン法で n_steps 歩進める。record_every 歩ごとの ψ も返す"""
    I = sparse.identity(H.shape[0], format="csc")
    A = splu((I + 1j * dt / (2 * hbar_eVfs) * H).tocsc())   # 左辺の行列を準備しておく
    B = (I - 1j * dt / (2 * hbar_eVfs) * H).tocsr()         # 右辺の行列
    psi = psi_start.copy()
    saved = [psi.copy()]
    for step in range(1, n_steps + 1):
        psi = A.solve(B @ psi)
        if record_every and step % record_every == 0:
            saved.append(psi.copy())
    return psi, saved

T_end = 12.0                                      # 終わりの時刻 [fs]
t_start = time.time()
psi_cn, saved = crank_nicolson(psi0, H_free, dt=0.01, n_steps=1200, record_every=300)
print(f"計算にかかった時間：{time.time() - t_start:.2f} 秒")

print(" t [fs]   確率の合計      <x> [nm]（厳密）       σx [nm]（厳密）")
for i, psi in enumerate(saved):
    t = i * 300 * 0.01
    rho = np.abs(psi)**2
    xm, xs = mean_std(x_t, rho)
    print(f"{t:6.1f}   {trapezoid(rho, x_t):.10f}   {xm:7.4f}（{x0 + v_group * t:7.4f}）   "
          f"{xs:.4f}（{sigma0 * np.sqrt(1 + (t / tau)**2):.4f}）")

fig, ax = plt.subplots(figsize=(10, 4.5))
for i, psi in enumerate(saved):
    t = i * 300 * 0.01
    line, = ax.plot(x_t, np.abs(psi)**2, lw=2, label=f"t = {t:.0f} fs")
    ax.plot(x_t, exact_density(x_t, t), "k:", lw=1.5)
ax.set_xlim(-3, 22)
ax.set_xlabel("位置 x [nm]")
ax.set_ylabel(r"$|\psi|^2$ [1/nm]")
ax.set_title("クランク・ニコルソン法（色の線）と第7回の厳密な結果（黒い点線）")
ax.legend(loc="upper right")
ax.grid(True)
plt.show()
```

確率の合計は小数第10位まで 1 のままで、波束の中心 $\langle x\rangle$ と幅 $\sigma_x$ も、第7回の厳密な結果とよく合っています（12 fs で中心が 0.04 nm ほど遅れているのは刻みによる誤差で、次に調べます）。12 fs で中心は約 13.9 nm まで進み、幅は 0.5 nm から約 1.5 nm に広がりました。

### 刻みを変えると、答えはどう変わるか

時間の刻み $\Delta t$ を変えて、12 fs 後の中心のずれと、$|\psi|^2$ の厳密な結果との差（山の高さに対する割合）を比べます。

```python
rho_exact = exact_density(x_t, T_end)
print("  Δt [fs]   歩数   確率の合計     <x> のずれ [nm]   |ψ|² の差の最大 / 山の高さ")
for dt_try in [0.2, 0.1, 0.05, 0.02, 0.01, 0.005]:
    n_steps = int(round(T_end / dt_try))
    psi_end, _ = crank_nicolson(psi0, H_free, dt_try, n_steps)
    rho = np.abs(psi_end)**2
    xm, _ = mean_std(x_t, rho)
    print(f"{dt_try:8.3f}   {n_steps:4d}   {trapezoid(rho, x_t):.8f}   {xm - (x0 + v_group * T_end):+.4f}"
          f"            {np.max(np.abs(rho - rho_exact)) / rho_exact.max():.4f}")
```

どの $\Delta t$ でも確率の合計は 1 のままで、陽的オイラー法のように壊れることはありません。しかし、$\Delta t = 0.2$ fs のような粗い刻みでは、波束が遅れて進み（中心が 3 nm 以上遅れる）、形もずれます。**ノルム（確率の合計）が保たれることは、答えが正しいことの保証にはならない** のです。$\Delta t$ を小さくするほど差は小さくなり、粗いうちは $\Delta t$ を半分にすると差がおよそ 1/3〜1/4 になります（$\Delta t^2$ に比例して減るなら 1/4）。しかし $\Delta t$ を 0.01 fs から 0.005 fs にしても、中心のずれは 0.037 nm から 0.027 nm と3割ほどしか減りません。そこに残っているのは、場所の刻み $\Delta x = 0.01$ nm による誤差（上の差分法の節で見た、$\Delta x^2$ に比例する誤差）です。

### 壁で跳ね返る波束（アニメーション）

第7回の平面波の重ね合わせでは、力がはたらかない場合しか計算できませんでした。この方法なら、$V$ がどんな形でも同じように計算できます。ここでは計算の範囲の右端（$x = 40$ nm の壁）を近くに寄せて、波束が限りなく高い壁で跳ね返る様子を見ます。跳ね返る途中で、向かってくる波と戻っていく波が重なり、細かいしま（干渉）ができます。

```python
x_a = np.arange(0.02, 20, 0.02)                  # 0 nm と 20 nm に壁がある範囲 [nm]
dx_a = x_a[1] - x_a[0]
H_a = sparse.diags([np.full(len(x_a) - 1, -C_e / dx_a**2), np.full(len(x_a), 2 * C_e / dx_a**2),
                    np.full(len(x_a) - 1, -C_e / dx_a**2)], [-1, 0, 1], format="csc")
psi_a0 = (2 * np.pi * sigma0**2)**(-0.25) * np.exp(-(x_a - 8)**2 / (4 * sigma0**2) + 1j * k0 * x_a)
_, frames = crank_nicolson(psi_a0, H_a, dt=0.01, n_steps=1600, record_every=40)   # 0〜16 fs

fig, ax = plt.subplots(figsize=(10, 4))
line, = ax.plot([], [], lw=2)
ax.axvline(20, color="k", lw=4)
ax.set_xlim(0, 20.5)
ax.set_ylim(0, 1.6)
ax.set_xlabel("位置 x [nm]")
ax.set_ylabel(r"$|\psi|^2$ [1/nm]")
ax.grid(True)
title = ax.set_title("")

def update(i):
    line.set_data(x_a, np.abs(frames[i])**2)
    title.set_text(f"t = {i * 0.4:.1f} fs（右の黒い線は限りなく高い壁）")
    return line, title

anim = animation.FuncAnimation(fig, update, frames=len(frames), interval=120)
plt.close(fig)               # 静止画が重ねて出ないように閉じる
HTML(anim.to_jshtml())
```

再生すると、波束は右へ進んで壁に当たり、しばらく細かいしまをつくってから、向きを変えて左へ戻っていきます。しまの間隔は、向かう波と戻る波の重なり（定常波）なので、波長 $2\pi/k_0 \approx 0.63$ nm の半分ほどです。

### やってみよう

上のアニメーションのセルで、`H_a` の対角に壁 `+ np.where(np.abs(x_a - 14) < 0.5, 5.0, 0.0)`（14 nm のまわりに幅 1 nm、高さ 5 eV の山）を足して動かしてみましょう（`np.full(len(x_a), 2 * C_e / dx_a**2)` の後ろに足します）。波束の平均の運動エネルギーは $Ck_0^2 \approx 3.8$ eV で、山より低いのに、何が起きるでしょうか。ただし、この波束には山より高いエネルギーの成分も少し含まれていて、この設定で向こうへ抜けて見える分のほとんどは、それが山を越えたものです。山より低い成分が壁をすり抜ける割合はずっと小さくなります。くわしくは第9回「壁をすり抜ける（トンネル効果）」で調べます。

## 実例：半導体の量子井戸

半導体レーザーや LED の多くは、ガリウムヒ素（GaAs）などの半導体を、別の半導体で数 nm から数十 nm の厚さにはさんだ **量子井戸** という構造を使っています。たとえば GaAs を、アルミニウムを3割ほど混ぜた AlGaAs ではさむと、GaAs の層の中の電子は、深さがおよそ 0.2〜0.3 eV（混ぜる割合で変わります）の有限の深さの井戸に閉じこめられます。結晶の中の電子は、まわりの原子の影響で、質量が電子の質量と違うかのようにふるまいます（**有効質量**。第6回の量子ドットの実例でも使いました）。GaAs の電子の有効質量は $0.067\,m_e$ ほどです。

ここでは目安として、深さ 0.24 eV、有効質量 $0.067\,m_e$（井戸の中も外も同じとする）で、層の厚さ（井戸の幅）を変えたときのいちばん下のエネルギーを、有限の深さの井戸と無限に深い箱で比べます。質量が $m_e$ の 0.067 倍なので、$C = \hbar^2/(2m)$ は $C_e/0.067$ になります。

```python
m_ratio = 0.067                  # GaAs の電子の有効質量 / 電子の質量（目安）
C_GaAs = C_e / m_ratio           # [eV·nm²]
V0_GaAs = 0.24                   # 井戸の深さ [eV]（目安）
dx_q = 0.02                      # 点の間隔 [nm]

widths = np.array([2, 3, 4, 6, 8, 10, 15, 20])
E1_finite, E1_inf = [], []
for w in widths:
    x_q = np.arange(-w / 2 - 20 + dx_q, w / 2 + 20, dx_q)    # 井戸の左右に 20 nm ずつ取る
    V_q = np.where(np.abs(x_q) < w / 2, 0.0, V0_GaAs)
    E_q, _ = solve_levels(x_q, V_q, 3, C=C_GaAs)
    E1_finite.append(E_q[0])
    E1_inf.append(E_box(1, L=w, C=C_GaAs))
    print(f"幅 {w:2d} nm：有限の井戸 E1 = {E_q[0] * 1000:6.1f} meV、無限に深い箱 E1 = {E1_inf[-1] * 1000:7.1f} meV、"
          f"束縛状態の数 {np.sum(E_q < V0_GaAs)}{'以上' if np.sum(E_q < V0_GaAs) == 3 else ''}")

plt.plot(widths, np.array(E1_inf) * 1000, "s--", label="無限に深い箱")
plt.plot(widths, np.array(E1_finite) * 1000, "o-", lw=2, label="深さ 0.24 eV の井戸（差分法）")
plt.axhline(V0_GaAs * 1000, color="k", ls=":", label="井戸の深さ")
plt.xlabel("井戸の幅（GaAs の層の厚さ）[nm]")
plt.ylabel(r"いちばん下のエネルギー $E_1$ [meV]")
plt.title(r"GaAs の量子井戸の電子（有効質量 $0.067\,m_e$、深さ 0.24 eV は目安）")
plt.ylim(0, 600)
plt.legend(loc="upper right")
plt.grid(True)
plt.show()
```

幅 20 nm の厚い井戸では、有限の井戸（10.5 meV）と無限に深い箱（14.0 meV）の違いは2割5分ほどで、無限に深い箱のモデルでもおおよその見当がつきます。しかし層を薄くすると違いが大きくなり、幅 10 nm で約 1.7 倍、幅 3 nm では無限に深い箱の値（約 620 meV）が井戸の深さ 240 meV を超えてしまいます。本当は（このモデルでは）幅 3 nm でも井戸の深さより下に束縛状態が1つあり（約 130 meV）、電子は壁の中に大きくしみ出しています。薄い層ほど閉じこめのエネルギーが大きくなるので、層の厚さで、出てくる光の色（波長）を調整できます。実際に、量子井戸の厚さを変えることで、半導体レーザーの波長が設計されています。

ただし、このモデルには入っていないこともあります。正孔（電子の抜けた穴）の閉じこめ、井戸の外での有効質量の違い（境目のつなぎ方も変わります）、電子と正孔の引き合いなどです。数を本気で合わせるには、これらを入れた計算が要ります。

## 例題

### 例題1

撃ち込み法の `shoot` は幅 `L` の箱を解きます。`L = 0.5` にして、$E_1$〜$E_3$ を撃ち込み法で求め、厳密解 `E_box(n, L=0.5)` と比べましょう（スキャンする範囲を広げる必要があります。`E_scan` の上限を 50 eV ほどにしてみましょう）。終わったら `L = 1.0` に戻しておきましょう（後のセルで使います）。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。箱の幅を半分にするとエネルギーは何倍になりますか。それに合わせて、エネルギーを探す範囲をどう変えればよいですか。」

### 例題2

幅 1 nm の井戸で、深さ $V_0$ を 0.1、0.3、0.5、1.0 eV にしたとき、束縛状態はいくつありますか。`solve_levels` で数え、本文の式（切り上げ）と比べましょう。2つ目の束縛状態が現れる深さは、同じ幅の無限に深い箱の $E_1$（0.376 eV）と同じになることも確かめてください。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。束縛状態の数の式 ⌈(a/π)√(V0/C)⌉ が 1 から 2 に変わるのは、V0 がいくつのときですか。」

### 例題3

有限の深さの井戸（幅 1 nm、深さ 2 eV）のいちばん下の状態を、撃ち込み法で求めましょう。井戸が左右対称なので、いちばん下の状態は左右対称（$\varphi(-x) = \varphi(x)$）で、$x = 0$ で $\varphi = 1$、$\varphi' = 0$ から出発して右へ解けばよいです。$x = 3$ nm まで解くと、正しい $E$ より少し低いと $\varphi$ は $+$ の大きな値に、少し高いと $-$ の大きな値に飛んでいきます。その符号の変わり目を `brentq` で探し、差分法の値（0.229 eV）と比べてください。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。solve_ivp に渡す右辺の関数で、V(x) が井戸の中と外で違うとき、どう書けばよいですか。」

### 例題4

有限の深さの井戸（幅 1 nm、深さ 2 eV）のいちばん下の状態 $\varphi_1$ は定常状態なので、時間がたつと $\psi(x, t) = \varphi_1(x)\,e^{-iE_1t/\hbar}$ となり、$|\psi|^2$ は変わらないはずです。差分法で求めた $\varphi_1$（`phi_w[:, 0]`）を、井戸の $H$ を疎行列にしたものとクランク・ニコルソン法（$\Delta t = 0.05$ fs）で 20 fs 進め、(1) $|\psi|^2$ の変化の最大、(2) $\int\varphi_1\,\psi\,dx$ と $e^{-iE_1t/\hbar}$ の比較、を確かめましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。井戸の H を疎行列で作るとき、本文の H_free と比べて、どこに V を足せばよいですか。」

## この回のポイント

- 撃ち込み法は、エネルギーを変えながら左の壁から式を解き、右の壁の条件を満たす所を探す。差分法では、2階微分を $(\varphi_{j+1} - 2\varphi_j + \varphi_{j-1})/\Delta x^2$ で近似してシュレーディンガー方程式を行列の固有値問題 $H\boldsymbol{\varphi} = E\boldsymbol{\varphi}$ にし、`eigh` や `eigh_tridiagonal` で解く。誤差は $\Delta x^2$ に比例し、波長が点の間隔より十分長い状態だけが正確
- 有限の深さの井戸では、束縛状態は有限個で（どんなに浅くても1つはある）、波動関数は壁の中へ $e^{-\kappa|x|}$ の形でしみ出し、エネルギーは無限に深い箱より低い
- 時間の変化は、陽的オイラー法では確率の合計がふくれ上がって壊れるが、クランク・ニコルソン法では保たれる。ただし保たれても正しいとは限らないので、刻み $\Delta t$・$\Delta x$ を変えて答えが落ち着くことを確かめる

## 解答

### 例題1の解答

```python
L = 0.5
E_scan2 = np.linspace(0.05, 50, 400)
f_scan2 = np.array([f_end(E) for E in E_scan2])
idx = np.where(np.sign(f_scan2[:-1]) != np.sign(f_scan2[1:]))[0]
for n, i in enumerate(idx[:3], start=1):
    E_n = brentq(f_end, E_scan2[i], E_scan2[i + 1], xtol=1e-14)
    print(f"n = {n}：撃ち込み法 {E_n:.8f} eV、厳密解 {E_box(n, L=0.5):.8f} eV")
L = 1.0                                     # 元に戻す
```

幅 0.5 nm では $E_1 \approx 1.504$ eV、$E_2 \approx 6.017$ eV、$E_3 \approx 13.54$ eV で、厳密解と一致します。幅 1 nm のときの4倍です（$E \propto 1/L^2$）。`shoot` の中の `L` は、セルを実行したときの値が使われるので、最後に `L = 1.0` に戻しています。

### 例題2の解答

```python
for V0_try in [0.1, 0.3, 0.5, 1.0]:
    E_try, _ = solve_levels(x_w, np.where(np.abs(x_w) < a / 2, 0.0, V0_try), 5)
    n_num = np.sum(E_try < V0_try)
    n_formula = int(np.ceil(a / np.pi * np.sqrt(V0_try / C_e)))
    print(f"V0 = {V0_try} eV：差分法 {n_num} 個、式 {n_formula} 個、いちばん下 E1 = {E_try[0]:.4f} eV")
print(f"2つ目が現れる深さ（式で (a/π)√(V0/C) = 1）：V0 = {C_e * np.pi**2 / a**2:.4f} eV、箱の E1 = {E_box(1, L=a):.4f} eV")
```

$V_0 = 0.1$ eV と 0.3 eV では1個、0.5 eV と 1.0 eV では2個です。式の $(a/\pi)\sqrt{V_0/C}$ がちょうど 1 になる $V_0 = C\pi^2/a^2$ で2つ目が現れ、これは無限に深い箱の $E_1 = C\pi^2/a^2$ とまったく同じ式です。浅い 0.1 eV の井戸でも、束縛状態は1つあります。

### 例題3の解答

```python
def rhs_well(x, y, E):
    """有限の深さの井戸（幅 a、深さ V0）の式。y = [φ, φ']"""
    V = 0.0 if abs(x) < a / 2 else V0
    return [y[1], -(E - V) / C_e * y[0]]

def end_well(E):
    sol = solve_ivp(rhs_well, (0, 3.0), [1.0, 0.0], args=(E,), rtol=1e-10, atol=1e-12, max_step=0.01)
    return sol.y[0, -1]

for E in [0.20, 0.22, 0.24, 0.26]:
    print(f"E = {E:.2f} eV：x = 3 nm での φ = {end_well(E):+.3e}")
E1_shoot = brentq(end_well, 0.20, 0.26, xtol=1e-12)
print(f"撃ち込み法 E1 = {E1_shoot:.6f} eV、差分法 E1 = {E_w[0]:.6f} eV")
```

$E$ が正しい値より低いと $\varphi$ は $+$ の大きな値に、高いと $-$ の大きな値に飛んでいき、その変わり目が $E_1 \approx 0.22894$ eV です。差分法の値（0.22892 eV）とは 0.00002 eV ほど違いますが、これは差分法の点の間隔 0.005 nm による誤差で、`dx_w` を小さくすると近づきます。壁の中の解には $e^{-\kappa x}$ と $e^{+\kappa x}$ があり、正しい $E$ からわずかでもずれると増えていくほうの $e^{+\kappa x}$ が混ざって大きくなるので、範囲を遠くまでとりすぎると、かえって探しにくくなります（`max_step=0.01` は、井戸の縁で V が急に変わるのを、刻みが飛び越さないように付けています）。

### 例題4の解答

```python
H_well = sparse.diags([np.full(len(x_w) - 1, -C_e / dx_w**2), 2 * C_e / dx_w**2 + V_w,
                       np.full(len(x_w) - 1, -C_e / dx_w**2)], [-1, 0, 1], format="csc")
phi1 = phi_w[:, 0].astype(complex)
_, saved_w = crank_nicolson(phi1, H_well, dt=0.05, n_steps=400, record_every=100)
for i, psi in enumerate(saved_w):
    t = i * 100 * 0.05
    overlap = trapezoid(phi_w[:, 0] * psi, x_w)
    print(f"t = {t:4.1f} fs：|ψ|² の変化の最大 {np.max(np.abs(np.abs(psi)**2 - phi_w[:, 0]**2)):.1e} /nm、"
          f"∫φ1ψdx = {overlap.real:+.5f}{overlap.imag:+.5f}i、e^(-iE1t/ħ) = "
          f"{np.cos(E_w[0] * t / hbar_eVfs):+.5f}{-np.sin(E_w[0] * t / hbar_eVfs):+.5f}i")
```

$|\psi|^2$ はほとんど変わらず（変化は丸めの誤差ほど）、$\int\varphi_1\psi\,dx$ は $e^{-iE_1t/\hbar}$ と 0.0002 以内の差で合います。定常状態は、時間がたっても全体の位相（複素数の角度）が回るだけで、確率の分布は変わらないことが、数値でも確かめられました。$E_1 = 0.229$ eV では位相が1周する時間は $h/E_1 \approx 18$ fs です。わずかなずれは、クランク・ニコルソン法の位相の回り方が $\Delta t$ の2乗に比例して本当の値からずれることによるもので、$\Delta t$ を小さくすると減ります。

次の回：第9回「壁をすり抜ける（トンネル効果）」
