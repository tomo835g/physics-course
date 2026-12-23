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

# 教材7「量子力学」第1部 第6回　箱に閉じこめた粒子

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/7_quantum/part1/06_particle_in_box.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

**この回でできるようになること**

- 無限に深い井戸（箱）の中で、時間を含まないシュレーディンガー方程式を解き、壁の条件から波数 $k$ がとびとびになり、エネルギーが $E_n \propto n^2/L^2$ になることを自分で導く
- 定常状態の形（節の数）、規格化と直交、いちばん低いエネルギーが 0 でないこと（ゼロ点エネルギー）を、式とコードで確かめる
- 箱の幅でエネルギーの間隔が変わることから、分子や量子ドットの色が大きさで変わるわけを、近似のモデルとして数で見積もる

**先に済ませておく回**：第4回「シュレーディンガー方程式」（時間を含まない式と定常状態を使います）と第5回「波動関数と確率（数学：確率の平均とばらつき）」（規格化と、$|\psi|^2$ が確率密度であることを使います）。2階の微分方程式の解き方は、この回の中で使う所だけ説明します（くわしくは教材1 第13回「振動の式を解く（2階の線形微分方程式）」）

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
from scipy.integrate import trapezoid   # 数値積分（台形の面積を足し合わせる）

# 物理定数は scipy.constants の値（CODATA という国際的にまとめられた値）を使う
h = const.h          # プランク定数 [J·s]
hbar = const.hbar    # ディラック定数 ħ = h/(2π) [J·s]
c = const.c          # 真空中の光の速さ [m/s]
e = const.e          # 電気素量 [C]（1 eV = e ジュール）
m_e = const.m_e      # 電子の質量 [kg]
m_p = const.m_p      # 陽子の質量 [kg]
k_B = const.k        # ボルツマン定数 [J/K]
print(f"h = {h:.6e} J·s, ħ = {hbar:.6e} J·s, m_e = {m_e:.6e} kg")
```

## この回の問い：閉じこめると、なぜエネルギーがとびとびになるのか

第2回「それまでの物理で説明できなかったこと（黒体放射・光電効果・原子の光）」で、原子は決まった色の光しか出さず、原子の中の電子のエネルギーはとびとびの値しか取らないことを見ました。第4回「シュレーディンガー方程式」では、時間を含まない式

$$
-\frac{\hbar^2}{2m}\frac{d^2\varphi}{dx^2} + V(x)\,\varphi = E\,\varphi
$$

に「遠くで 0 になる」などの条件を付けると、特別な $E$ しか許されなくなる、と予告しました。第4回と第5回では、幅 $L$ の箱の中の電子の答え $\varphi_n = \sqrt{2/L}\,\sin(n\pi x/L)$、$E_n = \hbar^2\pi^2 n^2/(2mL^2)$ を先に借りて使いました。

この回では、その答えを自分で導きます。考えるのは、粒子が幅 $L$ の範囲から外へ出られない、いちばん簡単な「閉じこめ」です。ギターの弦は両端が止めてあるので、決まった音の高さ（とびとびの振動数）でしか鳴りません（教材3 第10回「波の重ね合わせと定常波（弦の振動）」）。電子の波も、閉じこめると同じことが起きます。ただし、後で見るように、振動数の並び方は弦とは違います。

## 無限に深い井戸：壁で $\varphi = 0$

位置エネルギーを次のように決めます。

$$
V(x) = \begin{cases} 0 & (0 < x < L) \\ \infty & (x \le 0,\ x \ge L) \end{cases}
$$

箱の中では力がはたらかず、壁の外は限りなく高い崖です。このような $V$ を **無限に深い井戸**（または単に「箱」）といいます。

壁の外では $\varphi = 0$ です。理由は、第4回の例題3で見たことから分かります。$V_0 > E$ の所では $\varphi$ は $e^{-\kappa x}$、$\kappa = \sqrt{2m(V_0 - E)}/\hbar$ の形でしみ込んで減っていきました。$V_0$ を限りなく大きくすると $\kappa$ も限りなく大きくなり、しみ込む距離 $1/\kappa$ が 0 になって、壁の外では $\varphi = 0$ です。では壁のちょうど所ではどうでしょうか。高さが有限の壁では、壁の所で $\varphi$ もその傾き $d\varphi/dx$ も途中で切れずにつながっています。壁の中の $e^{-\kappa x}$ は、傾きが値の $-\kappa$ 倍です（$d\varphi/dx = -\kappa\varphi$）。だから壁の所では $\varphi = -\dfrac{1}{\kappa}\dfrac{d\varphi}{dx}$ で、箱の中から来る波の傾きは限られた大きさなので、$\kappa$ を限りなく大きくすると壁の所の $\varphi$ は 0 に近づきます。こうして、壁の所でも

$$
\varphi(0) = 0, \qquad \varphi(L) = 0
$$

です。これを **境界条件** といいます。（壁が限りなく高いという理想化をした後は、$\varphi$ そのものはつながっていますが、傾きは壁の所で急に変わってもかまいません（箱の中では 0 でない傾き、外では 0）。実際の壁は有限の高さで、それはこの回の最後と第8回・第9回で扱います。）

### 箱の中で式を解く

箱の中では $V = 0$ なので、式は

$$
\frac{d^2\varphi}{dx^2} = -\frac{2mE}{\hbar^2}\,\varphi
$$

です。「2回微分すると、自分の負の定数倍になる関数」を探す式で、ばねの振動の式 $d^2x/dt^2 = -\omega^2 x$ と同じ形です。$E > 0$ のとき、$k = \sqrt{2mE}/\hbar$ とおくと $\varphi'' = -k^2\varphi$ となり、解は $\sin kx$ と $\cos kx$ を組み合わせたものです。SymPy の `dsolve`（微分方程式を解く関数）で確かめます。

```python
x = sp.symbols("x", real=True)
k, L = sp.symbols("k L", positive=True)
A, B = sp.symbols("A B")
phi = sp.Function("varphi")
print(sp.dsolve(phi(x).diff(x, 2) + k**2 * phi(x), phi(x)))
```

$\varphi(x) = C_1\sin kx + C_2\cos kx$ です。ここでは $\varphi(x) = A\sin kx + B\cos kx$ と書いて、境界条件を1つずつ使います。

- $x = 0$：$\varphi(0) = A\sin 0 + B\cos 0 = B = 0$。だから $\varphi(x) = A\sin kx$
- $x = L$：$\varphi(L) = A\sin kL = 0$。$A = 0$ だと $\varphi$ はどこでも 0 で、粒子がいないことになるので、$A \ne 0$ です。すると $\sin kL = 0$ でなければなりません

$\sin\theta = 0$ になるのは $\theta = \pi, 2\pi, 3\pi, \dots$（と 0 や負の値）のときだけです。$k > 0$ なので

$$
k_n = \frac{n\pi}{L} \qquad (n = 1, 2, 3, \dots)
$$

です（$n = 0$ は $\varphi = 0$ になるので除きます。$n$ が負のときは $\sin$ の符号が変わるだけで、$-1$ を掛けた同じ状態なので数えません）。**波数がとびとびの値に限られた** ことが、閉じこめの結果です。エネルギーは $E = \hbar^2k^2/2m$ に入れて

$$
E_n = \frac{\hbar^2 k_n^2}{2m} = \frac{\hbar^2\pi^2 n^2}{2mL^2} = \frac{h^2 n^2}{8mL^2} \qquad (n = 1, 2, 3, \dots)
$$

となります。$n$ を **量子数** といいます。エネルギーは $n^2$ に比例して $E_1, 4E_1, 9E_1, \dots$ と並び、箱が狭いほど（$L$ が小さいほど）、軽いほど（$m$ が小さいほど）大きくなります。

単位も確かめておきます。$h^2/(mL^2)$ の単位は $(\mathrm{J\,s})^2/(\mathrm{kg\,m^2}) = \mathrm{J}^2\,\mathrm{s}^2/(\mathrm{kg\,m^2})$ で、$\mathrm{kg\,m^2/s^2} = \mathrm{J}$ なので $\mathrm{J}^2/\mathrm{J} = \mathrm{J}$、エネルギーの単位になっています。

境界条件を SymPy でも解かせてみます。

```python
sol = A * sp.sin(k * x) + B * sp.cos(k * x)
print("φ(0) = 0 から：", sp.solve(sol.subs(x, 0), B))
sol = sol.subs(B, 0)
print("φ(L) = 0、つまり sin(kL) = 0 になる kL の値（0 から 4π まで）：",
      [s for s in sp.solveset(sp.sin(k * L), k * L, domain=sp.Interval(0, 4 * sp.pi))])
```

$B = 0$、そして $kL = 0, \pi, 2\pi, 3\pi, 4\pi$ が出ました（$kL = 0$ は粒子がいない場合なので除きます）。

$E \le 0$ の解は無いのでしょうか。$E < 0$ なら $\varphi'' = +\kappa^2\varphi$（$\kappa = \sqrt{-2mE}/\hbar$）で、解は $e^{\kappa x}$ と $e^{-\kappa x}$ の組み合わせです。$\varphi(0) = 0$ から $\varphi = A(e^{\kappa x} - e^{-\kappa x})$ となりますが、これは $x > 0$ でずっと増え続けるので、$\varphi(L) = 0$ にできるのは $A = 0$ のときだけです。$E = 0$ なら $\varphi'' = 0$ で $\varphi = a + bx$（直線）となり、両端で 0 になるのはやはり $a = b = 0$ だけです。こうして、箱の中の粒子のエネルギーは **上の $E_n$ に限られます**。

### 波長が箱にちょうど収まる

$k_n = n\pi/L$ を波長 $\lambda = 2\pi/k$ に直すと

$$
\lambda_n = \frac{2L}{n}, \qquad \text{つまり} \quad L = n \times \frac{\lambda_n}{2}
$$

です。箱の幅に、半波長がちょうど $n$ 個収まる波だけが許されます。両端を止めた弦の定常波とまったく同じ条件です。そしてド・ブロイの関係 $p = h/\lambda$ と $E = p^2/2m$ から $E_n = h^2/(2m\lambda_n^2) = h^2n^2/(8mL^2)$ と、同じ答えが出ます。

弦と違うのは、エネルギー（振動数 $f = E/h$）の並び方です。弦の振動数は $f_n \propto n$（基本の音の 2 倍、3 倍、…）ですが、電子では $E \propto k^2$ なので $E_n \propto n^2$ になります。第4回で見た $\hbar\omega = \hbar^2k^2/2m$（振動数が波数の2乗に比例する）という関係のちがいが、ここに表れています。

### 条件を満たさないエネルギーでは、どうなるか

境界条件がエネルギーを選ぶ様子を、目で見ておきます。$x = 0$ では $\varphi = 0$ から出発し、$\varphi = \sin kx$ とします（$k = \sqrt{2mE}/\hbar$）。$E$ が $E_1$ からずれていると、右の壁 $x = L$ で 0 になりません。幅 1 nm の箱の電子で描きます。

```python
L_box = 1e-9                                       # 箱の幅 [m]（1 nm）
xb = np.linspace(0, L_box, 2001)                   # 箱の中の位置 [m]

def E_box(n, L_w=L_box, mass=m_e):
    """幅 L_w の箱の n 番目のエネルギー [J]"""
    return hbar**2 * np.pi**2 * n**2 / (2 * mass * L_w**2)

def phi_box(n, xx, L_w=L_box):
    """幅 L_w の箱の n 番目の定常状態 [1/√m]"""
    return np.sqrt(2 / L_w) * np.sin(n * np.pi * xx / L_w)

E1 = E_box(1)
print(f"E1 = {E1 / e:.4f} eV")
for ratio in [0.8, 1.0, 1.2]:
    k_try = np.sqrt(2 * m_e * ratio * E1) / hbar
    plt.plot(xb * 1e9, np.sin(k_try * xb), label=f"E = {ratio} × E1（右の壁で {np.round(np.sin(k_try * L_box), 3) + 0.0:+.3f}）")   # + 0.0 は -0.000 と出ないため
plt.axhline(0, color="k", lw=0.8)
plt.axvline(1.0, color="gray", ls=":")
plt.xlabel("位置 x [nm]")
plt.ylabel(r"$\varphi = \sin kx$（大きさはそろえていない）")
plt.title("右の壁 x = 1 nm で 0 になるのは、E = E1 のときだけ")
plt.legend(loc="lower center")
plt.grid(True)
plt.show()
```

$E = E_1 \approx 0.376$ eV のときだけ、右の壁でちょうど 0 になります。エネルギーが小さいと波長が長すぎて、壁でまだ 0 に戻らず、大きいと波長が短すぎて、壁の手前で 0 を通りすぎてしまいます。「エネルギーを少しずつ変えて、壁の条件を満たす所を探す」というこの考え方は、第8回「シュレーディンガー方程式をコンピュータで解く」で、式で解けない形の井戸に使います。

### やってみよう

`ratio` のリストを `[3.5, 4.0, 4.5]` に変えてみましょう。右の壁で 0 になるのはどれで、それは何番目のエネルギーですか。

## エネルギーの段と、波動関数の形

幅 1 nm の箱の電子について、$E_1$ から $E_5$ を計算し、それぞれの高さに $\varphi_n$ を描きます（このような図を **エネルギー準位の図** といいます）。

```python
for n_q in range(1, 6):
    print(f"n = {n_q}：E = {E_box(n_q) / e:7.3f} eV（E1 の {E_box(n_q) / E1:.0f} 倍）")

fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharey=True)
for n_q in range(1, 6):
    En_eV = E_box(n_q) / e
    for ax, curve in zip(axes, [phi_box(n_q, xb), phi_box(n_q, xb)**2]):
        ax.axhline(En_eV, color="gray", lw=0.6, ls="--")
        ax.plot(xb * 1e9, En_eV + curve * 0.4 / curve.max(), lw=2)   # 曲線の高さを 0.4 eV ぶんにそろえて描く
    axes[1].text(1.03, En_eV, f"n = {n_q}", va="center")
axes[0].set_title(r"$\varphi_n$（各段の高さを 0 として描く）")
axes[1].set_title(r"$|\varphi_n|^2$（各段の高さを 0 として描く）")
for ax in axes:
    ax.axvline(0, color="k", lw=3)
    ax.axvline(1, color="k", lw=3)
    ax.set_xlabel("位置 x [nm]")
    ax.set_xlim(-0.05, 1.15)
axes[0].set_ylabel("エネルギー [eV]（曲線の縦の大きさは目安）")
plt.tight_layout()
plt.show()
```

エネルギーは 0.376 eV、1.50 eV、3.38 eV、… と $n^2$ で開いていきます。段の間隔 $E_{n+1} - E_n = (2n + 1)E_1$ も、上ほど広くなります。

### 節の数

$\varphi_n$ が箱の中で 0 になる点（両端の壁は除く）を **節** といいます。図を見ると、$n = 1$ は節が 0 個、$n = 2$ は1個（真ん中）、$n = 3$ は2個です。コードで数えます。$\varphi$ の符号が変わる所を数えれば、節の数です。

```python
x_in = xb[1:-1]                                    # 両端の壁を除いた、箱の中の点
for n_q in range(1, 9):
    signs = np.sign(phi_box(n_q, x_in))
    nodes = np.count_nonzero(signs[1:] * signs[:-1] < 0)   # 隣どうしで符号が変わる回数
    print(f"n = {n_q}：節の数 = {nodes}")
```

節の数は $n - 1$ です。**エネルギーが高い状態ほど、節が多い**（波が細かく曲がっている）ということです。2階微分 $\varphi''$ は曲がり具合なので、細かく曲がるほど運動エネルギー $-(\hbar^2/2m)\varphi''/\varphi$ が大きくなります。「いちばん低いエネルギーの状態には節が無く、1つ上がるごとに節が1つ増える」という性質は、箱に限らず1次元の井戸に閉じこめた粒子に共通で、第10回「量子の振動（調和振動子）：エネルギーが等間隔に並ぶ」でも同じことが見られます。

### やってみよう

`range(1, 9)` を `range(1, 21)` にして、$n = 20$ まで節の数が $n - 1$ になっているか確かめましょう。次に、`x_in = xb[1:-1]` を `x_in = np.linspace(0, L_box, 16)[1:-1]` に変えて、箱を 15 等分しただけの粗い点で数えてみましょう。$n$ が 15 以上になると数え違いが起きます。となりの節までの間隔 $L/n$ と、点の間隔 $L/15$ を比べて、理由を考えてください。

## 規格化と直交

### 規格化

$\varphi_n = A\sin(n\pi x/L)$ の $A$ は、まだ決めていませんでした。第5回で見たように、箱のどこかに見つかる確率の合計が 1 になるように選びます。

$$
\int_0^L A^2\sin^2\frac{n\pi x}{L}\,dx = A^2 \cdot \frac{L}{2} = 1 \quad \Rightarrow \quad A = \sqrt{\frac{2}{L}}
$$

（$\sin^2$ は 0 と 1 の間を行き来し、平均が 1/2 なので、積分は $L/2$ です。）第4回と第5回で使った $\sqrt{2/L}$ は、ここから出てきたものです。$A$ に $-1$ や $i$ を掛けても $|\varphi|^2$ は変わらず、同じ状態なので、ふつうは正の実数を選びます。

### 直交

違う $n$ どうしの $\varphi_m$ と $\varphi_n$ を掛けて積分すると、0 になります。

$$
\int_0^L \varphi_m(x)\,\varphi_n(x)\,dx = \begin{cases} 1 & (m = n) \\ 0 & (m \ne n) \end{cases}
$$

この性質を **直交** といいます（ベクトルが直角に交わるとき内積が 0 になるのと同じ形なので、こう呼びます。状態をベクトルとして見る見方は、第13回「状態をベクトルで表す（重ね合わせと測定）」で扱います）。SymPy で式のまま確かめます。

```python
xs, Ls = sp.symbols("x L", positive=True)
m_s, n_s = sp.symbols("m n", positive=True, integer=True)
phi_s = lambda q: sp.sqrt(2 / Ls) * sp.sin(q * sp.pi * xs / Ls)
print("m = n のとき：", sp.simplify(sp.integrate(phi_s(n_s)**2, (xs, 0, Ls))))
for mm, nn in [(1, 2), (1, 3), (2, 5), (4, 7)]:
    print(f"m = {mm}, n = {nn} のとき：", sp.simplify(sp.integrate(phi_s(mm) * phi_s(nn), (xs, 0, Ls))))
```

数値積分でも、$m, n = 1, \dots, 5$ の組を全部並べた表（行列）を作ります。

```python
nmax = 5
overlap = np.array([[trapezoid(phi_box(mm, xb) * phi_box(nn, xb), xb) for nn in range(1, nmax + 1)]
                    for mm in range(1, nmax + 1)])
np.set_printoptions(precision=4, suppress=True)
print(overlap)
```

対角線（$m = n$）が 1、それ以外は 0 になりました。$\varphi_1 \varphi_2$ のグラフを描くと、正の部分と負の部分の面積がちょうど打ち消し合っています。

### 直交すると何がうれしいか：どんな形も $\varphi_n$ の重ね合わせで書ける

壁で 0 になるどんな形 $\psi(x)$ も、$\varphi_n$ を足し合わせて

$$
\psi(x) = \sum_{n=1}^{\infty} c_n\,\varphi_n(x), \qquad c_n = \int_0^L \varphi_n(x)\,\psi(x)\,dx
$$

と書けることが知られています（数学では **フーリエ級数**（sin の級数）と呼ばれるものです。ここでは結果だけ使います。くわしくは教材1 第24回「波を正弦波の足し算に分ける（フーリエ級数）」）。係数 $c_n$ を求める式が簡単なのは、直交のおかげです。$\psi = \sum c_m\varphi_m$ に $\varphi_n$ を掛けて積分すると、$m = n$ の項だけが残り、$c_n$ が取り出せるからです。

第5回で規格化した山の形 $\psi(x) = \sqrt{30/L^5}\,x(L - x)$ で試します。この形は箱の定常状態ではありませんでしたが、定常状態の重ね合わせとしては書けます。

```python
psi_p = np.sqrt(30 / L_box**5) * xb * (L_box - xb)          # 第5回の山の形 [1/√m]
n_list = np.arange(1, 12)
c_n = np.array([trapezoid(phi_box(nn, xb) * psi_p, xb) for nn in n_list])
for nn, cc in zip(n_list, c_n):
    print(f"n = {nn:2d}：c_n = {cc:+.6f}、|c_n|² = {cc**2:.6f}")
print(f"|c_n|² の合計（n = 1〜11）= {np.sum(c_n**2):.6f}")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(xb * 1e9, psi_p / 1e4, "k", lw=3, label=r"$\sqrt{30/L^5}\,x(L-x)$")
for n_terms in [1, 3]:
    approx = sum(c_n[i] * phi_box(n_list[i], xb) for i in range(n_terms))
    axes[0].plot(xb * 1e9, approx / 1e4, "--", label=f"n = {n_terms} までの和")
axes[0].set_ylabel(r"$\psi$ [$10^{4}\ \mathrm{m^{-1/2}}$]")
axes[0].set_title("重ね合わせで元の形を作る")
axes[0].legend(loc="lower center")
diff3 = psi_p - sum(c_n[i] * phi_box(n_list[i], xb) for i in range(3))
axes[1].plot(xb * 1e9, diff3 / 1e4)
axes[1].set_ylabel(r"差 [$10^{4}\ \mathrm{m^{-1/2}}$]")
axes[1].set_title("元の形と n = 3 までの和の差（縦軸を拡大）")
for ax in axes:
    ax.set_xlabel("位置 x [nm]")
    ax.grid(True)
plt.tight_layout()
plt.show()
```

$c_1 \approx 0.9993$ で、$\varphi_1$ だけでほとんど元の形になります（第5回の例題4で、2つの確率密度がよく重なったのはこのためです）。$n$ が偶数の係数は 0 です。元の形は真ん中について左右対称で、偶数の $n$ の $\varphi_n$ は真ん中について反対称（左右で符号が逆）なので、掛けて積分すると打ち消し合うからです。式で計算すると、奇数の $n$ で $c_n = 8\sqrt{15}/(n\pi)^3$ です。

$|c_n|^2$ の合計は 1 になっています。あとの回で見るように、この状態の粒子のエネルギーを測ると、$E_n$ のどれかが出て、$E_n$ が出る確率が $|c_n|^2$ です（第13回「状態をベクトルで表す（重ね合わせと測定）」）。この例では、測れば 99.86 % の確率で $E_1$ が出ます。また、$\varphi_n$ にはそれぞれ $e^{-iE_nt/\hbar}$ を付ければ時間の変化も分かります（第4回で $\varphi_1$ と $\varphi_2$ を重ねたのと同じです）。

### やってみよう

`psi_p` を、箱の左半分だけに山がある形 `np.where(xb < L_box / 2, np.sin(2 * np.pi * xb / L_box), 0)` に変えて（規格化は `/ np.sqrt(trapezoid(psi_p**2, xb))` で）、$c_n$ を求めてみましょう（例題4で、くわしく調べます）。

## いちばん低いエネルギーは 0 ではない（ゼロ点エネルギー）

古典力学のボールなら、箱の底で止まっていることができ、そのときエネルギーは 0 です。ところが量子力学の箱では、いちばん低いエネルギーが

$$
E_1 = \frac{h^2}{8mL^2} > 0
$$

で、0 にはなれません。これを **ゼロ点エネルギー** といいます。$n = 0$（$k = 0$）にすると $\varphi$ がどこでも 0 になって粒子がいなくなってしまうので、閉じこめた粒子は「少なくとも半波長 1 個ぶん」曲がっていなければなりません。

これは、位置と運動量が同時には決まらないこと（第14回「位置と運動量は同時に決まらない（不確定性関係）」）と関係しています。粒子が幅 $L$ の中にいるので、位置のばらつきは $L$ より小さくなります（第5回で、$n = 1$ では $\sigma_x \approx 0.181L$）。箱の中では $V = 0$ なので $E_1 = \langle p^2\rangle/2m$、運動量の平均は左右対称なので 0 です。だから運動量のばらつきは $\sigma_p = \sqrt{2mE_1} = \pi\hbar/L$ で、0 にはなりません（運動量の期待値の求め方は第11回「測れる量と演算子、期待値」で扱うので、ここでは $E = p^2/2m$ から出しました）。掛け算すると

```python
sigma_x1 = L_box * np.sqrt(1 / 12 - 1 / (2 * np.pi**2))   # 第5回で出した n = 1 の位置のばらつき [m]
sigma_p1 = np.sqrt(2 * m_e * E1)                           # 運動量のばらつき [kg·m/s]
print(f"σx = {sigma_x1 * 1e9:.4f} nm、σp = {sigma_p1:.4e} kg·m/s、πħ/L = {np.pi * hbar / L_box:.4e} kg·m/s")
print(f"σx × σp = {sigma_x1 * sigma_p1 / hbar:.4f} ħ（ħ/2 = 0.5 ħ と比べる）")
```

$\sigma_x\sigma_p \approx 0.568\hbar$ で、$\hbar/2$ より大きくなっています。狭い所に閉じこめるほど（$L$ が小さいほど）$\sigma_p$ が大きくなり、エネルギーも上がります。$\sigma_x\sigma_p \ge \hbar/2$ という一般の関係は第14回で扱います。

ゼロ点エネルギーがどれくらいの大きさか、いろいろな箱で比べます。比べる相手として、室温（300 K）の熱のエネルギーの目安 $k_BT$ も出します。

```python
cases = [
    ("電子、幅 0.1 nm（原子くらい）", m_e, 0.1e-9),
    ("電子、幅 1 nm（小さな分子くらい）", m_e, 1e-9),
    ("電子、幅 10 nm", m_e, 10e-9),
    ("陽子、幅 10 fm（原子核くらい）", m_p, 10e-15),
    ("1 g の玉、幅 1 cm", 1e-3, 1e-2),
]
print(f"室温 300 K の k_B T = {k_B * 300 / e:.4f} eV")
for name, mass, L_w in cases:
    E1_case = E_box(1, L_w, mass)
    print(f"{name}：E1 = {E1_case:.3e} J = {E1_case / e:.3e} eV")
```

電子を原子くらいの幅（0.1 nm）に閉じこめると約 38 eV で、原子の中の電子のエネルギー（水素で 13.6 eV など）と同じくらいの大きさになります（箱は原子のとても粗いモデルなので、合うのは桁だけです）。幅 1 nm では約 0.38 eV、幅 10 nm では約 0.004 eV で、室温の $k_BT \approx 0.026$ eV より小さくなります。陽子を原子核くらいの幅（10 fm = $10^{-14}$ m）に閉じこめると約 2 MeV（$2\times10^6$ eV）で、原子核の中の陽子や中性子が数 MeV ほどのエネルギーで結びついていることと桁が合います。一方、1 g の玉では $5\times10^{-61}$ J ほどで、測ることなどまったくできない小ささです。日常の物にゼロ点エネルギーやとびとびのエネルギーが見えないのは、$h$ がとても小さいからです。

### やってみよう

`cases` に「電子、幅 0.5 nm」を足してみましょう。幅を半分にすると、$E_1$ は何倍になると予想できますか。

## 古典の粒子と比べる：$n$ が大きいと

古典力学のボールが、壁の間を一定の速さで往復しているとします。でたらめな時刻に写真を撮ると、ボールは箱のどこにも同じ確率で写ります（第5回で見た一様な分布、確率密度 $1/L$）。量子力学の $|\varphi_n|^2$ は山と谷が並んだ形で、とても一様には見えません。$n$ を大きくするとどうなるでしょうか。

```python
fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
for ax, n_q in zip(axes, [1, 5, 30]):
    rho = phi_box(n_q, xb)**2
    win = len(xb) // 10                                        # 幅 L/10 の窓で平らにならす
    rho_smooth = np.convolve(rho, np.ones(win) / win, mode="same")
    ax.plot(xb * 1e9, rho / 1e9, lw=1, label=r"$|\varphi_n|^2$")
    ax.plot(xb[win:-win] * 1e9, rho_smooth[win:-win] / 1e9, lw=2, label="幅 L/10 でならしたもの")
    ax.axhline(1 / L_box / 1e9, color="k", ls="--", label="古典のボール（一様）")
    ax.set_title(f"n = {n_q}")
    ax.set_xlabel("位置 x [nm]")
    ax.grid(True)
axes[0].set_ylabel("確率密度 [1/nm]")
axes[0].legend(loc="upper left", fontsize=8)
plt.tight_layout()
plt.show()
```

$n = 1$ では真ん中に集まっていますが、$n = 30$ では細かい山がぎっしり並び、少しの幅でならすと、古典の一様な分布とほとんど同じになります。位置を測る道具には必ず分解能（見分けられる細かさ）があるので、山の間隔 $L/n$ がそれより細かくなれば、量子と古典の区別はつきません。

エネルギーについても同じです。隣の段との間隔を、そのエネルギーと比べると

$$
\frac{E_{n+1} - E_n}{E_n} = \frac{(n+1)^2 - n^2}{n^2} = \frac{2n + 1}{n^2}
$$

で、$n$ が大きいと 0 に近づきます。エネルギーのとびとびが目立たなくなり、ほぼ連続に見えるわけです。「量子数が大きい所では、量子力学の答えが古典力学の答えに近づく」ことを **対応原理** といい、ボーアが量子力学の初期に、正しい理論が満たすべき目安として使いました。

日常のボールで $n$ がどれくらいになるかを見積もります。1 g の玉が幅 1 cm の箱の中を 1 cm/s で往復しているとき、運動量 $p = mv$ と $p = \hbar k_n = nh/(2L)$ から $n = 2Lmv/h$ です。

```python
m_ball, L_ball, v_ball = 1e-3, 1e-2, 1e-2          # 質量 [kg]、箱の幅 [m]、速さ [m/s]
n_ball = 2 * L_ball * m_ball * v_ball / h
print(f"n ≈ {n_ball:.2e}、隣の段との間隔 / エネルギー ≈ 2/n = {2 / n_ball:.1e}")
```

$n$ はおよそ $3\times10^{26}$ で、エネルギーの段の間隔は、エネルギー自身の $10^{-26}$ 倍ほど（約 $7\times10^{-27}$ 倍）です。これでは、とびとびであることはまったく分かりません。

### やってみよう

$n = 30$ を $n = 100$ に変えてみましょう。また、ならす窓の幅 `len(xb) // 10` を `len(xb) // 100` にすると、$n = 30$ でもまだ山が見えるかどうか試しましょう（細かく見る道具ほど、量子の模様が見えるということです）。

## 実例：箱の幅と色（分子の色、量子ドットの色）

箱のエネルギーの段の間隔は $1/L^2$ に比例するので、箱の大きさを変えると、電子が段を移るときに吸ったり出したりする光の色が変わります。身近な例を2つ、**近似のモデル** として見積もります。どちらも本物は箱よりずっと複雑で、合うのは大まかな傾向までです。

### 分子の色：鎖が長いほど、長い波長の光を吸う

ニンジンの橙色のもとになっているβ-カロテンは、炭素が単結合と二重結合を交互にくり返して長くつながった部分（共役した鎖）をもつ分子です。この鎖の上では、一部の電子（π 電子）が鎖全体を動き回れるので、「鎖の長さ $L$ の1次元の箱に閉じこめた電子」と見る近似が考えられます（化学で「自由電子モデル」と呼ばれる考え方です）。

鎖に炭素が $N$ 個あれば、π 電子も $N$ 個です。電子は1つの段に2個まで入るので（電子のスピンとパウリの原理によります。第2部 第22回「同じ粒子が2つ以上あるとき（フェルミ粒子とボース粒子、パウリの原理）」）、$N$ 個の電子は下から $n = N/2$ の段まで埋めます。いちばん弱い光で起きるのは、いちばん上の電子が1つ上の空いた段 $n = N/2 + 1$ に移ることで、そのエネルギーは

$$
\Delta E = E_{N/2+1} - E_{N/2} = \frac{h^2}{8mL^2}\left[\left(\frac{N}{2}+1\right)^2 - \left(\frac{N}{2}\right)^2\right] = \frac{h^2(N + 1)}{8mL^2}
$$

です。鎖の長さは、炭素どうしの間隔を約 0.14 nm として $L \approx N \times 0.14$ nm とします（炭素 $N$ 個の間の結合は $N - 1$ 本で、それに両端で半本ずつはみ出す分を足したもの。自由電子モデルでよく使われる取り方です）。3つの分子で、吸う光の波長 $\lambda = hc/\Delta E$ を見積もり、実際に吸う光（いちばん長い波長の吸収の、おおよその位置）と比べます。

```python
bond = 0.14e-9                                      # 炭素どうしの間隔のおおよその値 [m]
molecules = [("ブタジエン", 4, 217), ("ヘキサトリエン", 6, 260), ("β-カロテン", 22, 450)]
for name, N, lam_obs in molecules:
    L_mol = N * bond
    dE = h**2 * (N + 1) / (8 * m_e * L_mol**2)
    print(f"{name}（π 電子 {N:2d} 個、L = {L_mol * 1e9:.2f} nm）：モデル {h * c / dE * 1e9:6.0f} nm、実際はおよそ {lam_obs} nm")
```

モデルは、鎖が長いほど吸う光の波長が長くなる、という向きは表しています。短いブタジエンでは 200 nm ほどの紫外線で、実際（約 217 nm）ともよく合い、目に見える光は吸わないので無色です。ヘキサトリエンでは、もうずれが目立ち始めます。鎖の長いβ-カロテンは、実際には青い光（約 450 nm）を吸うので、残りの光が橙色に見えます。ところがモデルでは 1000 nm を超え、赤外線になってしまいます。長い鎖で大きくずれるのは、実際の鎖では単結合と二重結合の長さが交互に違い、箱の底が平らでないことなどが入っていないためです。**「大きいほど段の間隔がせまく、色が赤い方へずれる」という傾向はつかめても、数は合わないことがある**、というのがこのモデルの使い方です。

### 量子ドットの色：同じ物質でも、粒の大きさで色が変わる

**量子ドット** は、直径が数 nm ほどの半導体の小さな粒です。粒の大きさを変えるだけで出す光の色が変わるので、テレビのディスプレイ（「量子ドット」をうたうもの）などに使われています。量子ドットの発見と作り方の研究には、2023 年のノーベル化学賞が贈られました。

半導体では、電子が光のエネルギーをもらって上の帯（伝導帯）に上がると、元の場所に電子の抜けた穴（**正孔**）が残り、これも粒子のようにふるまいます。電子が穴に戻るときに光を出します。そのエネルギーは、大きな結晶なら物質で決まった値 $E_g$（**バンドギャップ**。第2部 第24回「固体の中の電子（バンドと半導体）」）ですが、粒が小さいと、電子も正孔も粒の中に閉じこめられ、ゼロ点エネルギーの分だけ高くなります。

$$
E_{\text{光}} \approx E_g + \frac{\hbar^2\pi^2}{2R^2}\left(\frac{1}{m_e^*} + \frac{1}{m_h^*}\right)
$$

ここで $R$ は粒の半径です。この式は、量子ドットでよく使われるブルース（L. Brus）の式から、電子と正孔が電気の力で引き合う分などを除いた、いちばん粗い形です。粒が電子と正孔の広がり（CdSe で直径 10 nm ほど）より小さく、電子と正孔がそれぞれ別々に閉じこめられていると見てよいときの近似です（半径 $R$ の球の箱のいちばん低いエネルギーは、幅 $R$ の1次元の箱の $E_1$ と同じ式になることが知られています。結果だけ使います。球の箱は第2部 第16回「3次元の運動：立体の箱と、球のまわりの運動（数学：球座標）」で扱います）。$m_e^*$、$m_h^*$ は、結晶の中の電子と正孔が「質量がこの値の粒子であるかのように」動くときの質量で、**有効質量** といいます。よく使われるセレン化カドミウム（CdSe）のおおよその値（文献で少しずつ違います）で見積もります。

```python
Eg = 1.74 * e                                       # CdSe のバンドギャップ（室温、おおよその値）[J]
me_eff, mh_eff = 0.13 * m_e, 0.45 * m_e             # 電子と正孔の有効質量（おおよその値）[kg]
d_list = np.linspace(2e-9, 8e-9, 61)                # 粒の直径 [m]
R_list = d_list / 2
E_conf = hbar**2 * np.pi**2 / (2 * R_list**2) * (1 / me_eff + 1 / mh_eff)   # 閉じこめの分 [J]
E_light = Eg + E_conf
lam_light = h * c / E_light

for d_show in [3e-9, 6e-9]:
    i = np.argmin(np.abs(d_list - d_show))
    print(f"直径 {d_list[i] * 1e9:.0f} nm：閉じこめの分 {E_conf[i] / e:.2f} eV、光 {E_light[i] / e:.2f} eV、波長 {lam_light[i] * 1e9:.0f} nm")
print(f"大きな結晶（閉じこめなし）：波長 {h * c / Eg * 1e9:.0f} nm")

plt.plot(d_list * 1e9, lam_light * 1e9, lw=2, label="箱のモデル")
plt.axhline(h * c / Eg * 1e9, color="k", ls="--", label="大きな結晶の値")
plt.axhspan(380, 780, color="gold", alpha=0.15, label="目に見える光の範囲")
plt.xlabel("粒の直径 d [nm]")
plt.ylabel("光の波長 [nm]")
plt.title("CdSe の量子ドット：箱のモデルで見積もった光の波長")
plt.legend(loc="lower right")
plt.grid(True)
plt.show()
```

粒が小さいほど閉じこめの分が大きくなり（$1/R^2$ に比例）、光は青い方（短い波長）へずれます。直径 6 nm で約 580 nm（黄色）、大きくなると大きな結晶の値（約 710 nm、赤）に近づきます。実際の CdSe の量子ドットも、直径が数 nm の範囲で、小さい粒ほど青く、大きい粒ほど赤く光ります。

ただし、数は合わない所があります。このモデルでは直径 3 nm で約 3.4 eV（紫外線）になりますが、実際の直径 3 nm ほどの CdSe の粒は、緑くらいの光（2.3 eV ほど）を吸ったり出したりします。小さい粒ほどモデルの見積もりが大きすぎるのは、実際の壁は無限に高くなく電子が粒の外に少ししみ出すこと、電子と正孔が電気の力で引き合うこと、エネルギーが高いと有効質量が一定でなくなることなどが入っていないためです。

### 壁が無限に高くないとき（有限の深さの井戸）に一言

ここまでは壁が限りなく高いとしてきましたが、実際の井戸（量子ドットのまわりの物質、分子の端など）の壁の高さは有限です。すると次のことが変わります。

- 壁の中へ $\varphi$ が $e^{-\kappa x}$ の形で少ししみ込む（第4回の例題3）。粒子が動ける幅が実質的に少し広がるので、エネルギーは無限に深い井戸より少し低くなる
- 閉じこめられる（井戸の中にとどまる）状態の数は有限になる。壁の高さより大きいエネルギーをもつと、粒子は井戸の外へ出ていける
- 壁が薄ければ、外へすり抜けることもある

有限の深さの井戸は、式だけでは解きにくく、第8回「シュレーディンガー方程式をコンピュータで解く」で数値で解き、すり抜けは第9回「壁をすり抜ける（トンネル効果）」で扱います。

## 例題

### 例題1

幅 0.5 nm の箱に閉じこめた電子について、$E_1$ から $E_4$ を eV で求めましょう。また、電子が $n = 2$ から $n = 1$ に移るときに出す光子の波長 [nm] を求め、幅 1 nm のときと比べて何倍になっているかを答えてください。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。エネルギーの差 ΔE から光子の波長を出す式は何ですか。箱の幅を半分にすると ΔE は何倍になりますか。」

### 例題2

陽子を幅 10 fm（$10^{-14}$ m）の箱に閉じこめたときの $E_1$ を MeV で求めましょう。さらに、陽子の静止エネルギー $m_pc^2$ と比べ、光の速さよりずっと遅いとして扱う（シュレーディンガー方程式を使う）のがおよそ許されるかを考えてください。幅を 1 fm にするとどうなりますか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。運動エネルギーが静止エネルギー mc² に比べてどれくらい小さければ、非相対論の式でよいと言えますか。」

### 例題3

幅 $L$ の箱の定常状態 $\varphi_n$ について、左の 1/4（$0 < x < L/4$）に見つかる確率 $P_n$ を、$n = 1$ から $40$ まで数値積分で求め、横軸 $n$、縦軸 $P_n$ のグラフに描きましょう。古典のボールなら $P = 1/4$ です。式で積分すると $P_n = \dfrac{1}{4} - \dfrac{\sin(n\pi/2)}{2n\pi}$ になることも確かめてください（SymPy を使ってもよい）。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。NumPy で、配列 x のうち x < L/4 の所だけを取り出して数値積分するには、どう書けばよいですか。」

### 例題4

粒子が幅 $L$ の箱の左半分（$0 < x < L/2$）に閉じこめられ、その半分の箱のいちばん低い状態 $\psi_0(x) = \dfrac{2}{\sqrt{L}}\sin\dfrac{2\pi x}{L}$（$0 < x < L/2$、右半分では 0）にあったとします。真ん中の仕切りを急に取り去った直後の状態を、幅 $L$ の箱の $\varphi_n$ で $\psi_0 = \sum c_n\varphi_n$ と書いたときの $c_n$ を、$n = 1$ から $10$ まで数値積分で求めましょう。$|c_n|^2$ がいちばん大きいのはどの $n$ ですか。また、$n = 50$ までの和で $\psi_0$ を作り直し、元の形と比べてください。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。半分の箱の状態 ψ0 と、幅 L の箱の φ2 は、左半分でどんな関係になっていますか。」

## この回のポイント

- 無限に深い井戸では壁で $\varphi = 0$。箱の中の解 $A\sin kx + B\cos kx$ にこの境界条件を付けると $k_n = n\pi/L$（半波長がちょうど $n$ 個収まる）に限られ、$E_n = h^2n^2/(8mL^2)$ と、エネルギーがとびとびで $n^2$ に比例し、箱が狭く粒子が軽いほど大きい
- 定常状態 $\varphi_n = \sqrt{2/L}\sin(n\pi x/L)$ は節が $n - 1$ 個で、規格化され、違う $n$ どうしは直交する。どんな形も $\varphi_n$ の重ね合わせで書け、係数は掛けて積分すれば取り出せる
- いちばん低いエネルギー $E_1$ は 0 でない（ゼロ点エネルギー）。$n$ が大きいと確率の分布は古典の一様な分布に、段の間隔は連続に近づく。段の間隔が $1/L^2$ で変わることが、分子や量子ドットの色が大きさで変わることの大まかな説明になる（近似のモデル）

## 解答

### 例題1の解答

```python
L_half = 0.5e-9                                     # 箱の幅 [m]
for n_q in range(1, 5):
    print(f"n = {n_q}：E = {E_box(n_q, L_half) / e:.3f} eV")
dE_half = E_box(2, L_half) - E_box(1, L_half)
dE_1nm = E_box(2) - E_box(1)
lam_half = h * c / dE_half
lam_1nm = h * c / dE_1nm
print(f"2 → 1 の光子：幅 0.5 nm で {lam_half * 1e9:.0f} nm、幅 1 nm で {lam_1nm * 1e9:.0f} nm（{lam_half / lam_1nm:.2f} 倍）")
```

$E_1 \approx 1.50$ eV、$E_2 \approx 6.02$ eV、$E_3 \approx 13.5$ eV、$E_4 \approx 24.1$ eV で、幅 1 nm のときの4倍です。$n = 2 \to 1$ で出る光子は $\Delta E = 3E_1 \approx 4.5$ eV、波長は約 275 nm（紫外線）です。幅 1 nm では約 1100 nm（赤外線）なので、ちょうど 1/4 倍です。$\Delta E \propto 1/L^2$ なので、$\lambda = hc/\Delta E \propto L^2$ になります。

### 例題2の解答

```python
mpc2 = m_p * c**2                                   # 陽子の静止エネルギー [J]
for L_w in [10e-15, 1e-15]:
    E1_p = E_box(1, L_w, m_p)
    print(f"幅 {L_w * 1e15:.0f} fm：E1 = {E1_p / e / 1e6:.2f} MeV、m_p c² = {mpc2 / e / 1e6:.1f} MeV、比 = {E1_p / mpc2:.4f}")
```

幅 10 fm では $E_1 \approx 2.05$ MeV で、$m_pc^2 \approx 938$ MeV の約 0.2 % なので、非相対論の式でおよそ大丈夫です（第4回の電子顕微鏡の例でも、ずれは $K/(4mc^2)$ ほどでした）。幅を 1 fm にすると $E_1$ は 100 倍の約 205 MeV になり、$m_pc^2$ の 2 割ほどで、もう非相対論の式は使えません。陽子1個の大きさがおよそ 1 fm なので、そこまで小さい箱を考えること自体にも無理があります。

### 例題3の解答

```python
quarter = xb <= L_box / 4
n_vals = np.arange(1, 41)
P_num = np.array([trapezoid(phi_box(nn, xb[quarter])**2, xb[quarter]) for nn in n_vals])
P_formula = 0.25 - np.sin(n_vals * np.pi / 2) / (2 * n_vals * np.pi)
print("数値積分と式の差の最大 =", np.max(np.abs(P_num - P_formula)))

# SymPy で式のまま
P_sym = sp.integrate(phi_s(n_s)**2, (xs, 0, Ls / 4))
print("P_n =", sp.simplify(P_sym))

plt.plot(n_vals, P_num, "o-", label="数値積分")
plt.axhline(0.25, color="k", ls="--", label="古典のボール（1/4）")
plt.xlabel("量子数 n")
plt.ylabel("左の 1/4 に見つかる確率")
plt.title(r"$n$ が大きいと、古典の値 1/4 に近づく")
plt.legend()
plt.grid(True)
plt.show()
```

数値積分は式とよく合います（差は数値積分の誤差だけです）。$n = 1$ では約 0.091 で、真ん中に集まっているので 1/4 よりずっと小さく、$n = 2$ ではちょうど 1/4（左半分の山の、さらに半分）です。$n$ が大きくなると、ずれ $\sin(n\pi/2)/(2n\pi)$ が $1/n$ のように小さくなり、1/4 に近づきます（$n$ が偶数ならちょうど 1/4）。SymPy の答えは $\sin^2$ などの形で出るかもしれませんが、同じ式です。

### 例題4の解答

```python
psi0 = np.where(xb < L_box / 2, 2 / np.sqrt(L_box) * np.sin(2 * np.pi * xb / L_box), 0.0)
print(f"ψ0 の規格化：∫|ψ0|²dx = {trapezoid(psi0**2, xb):.6f}")
n_all = np.arange(1, 51)
c_all = np.array([trapezoid(phi_box(nn, xb) * psi0, xb) for nn in n_all])
for nn in range(1, 11):
    print(f"n = {nn:2d}：c_n = {c_all[nn - 1]:+.4f}、|c_n|² = {c_all[nn - 1]**2:.4f}")
print(f"|c_n|² の合計（n = 1〜50）= {np.sum(c_all**2):.4f}")

for n_terms in [10, 50]:
    rebuilt = sum(c_all[i] * phi_box(n_all[i], xb) for i in range(n_terms))
    plt.plot(xb * 1e9, rebuilt / 1e4, label=f"n = {n_terms} までの和")
plt.plot(xb * 1e9, psi0 / 1e4, "k--", label=r"元の $\psi_0$")
plt.xlabel("位置 x [nm]")
plt.ylabel(r"$\psi$ [$10^{4}\ \mathrm{m^{-1/2}}$]")
plt.title("仕切りを取り去った直後の状態を、幅 L の箱の定常状態で作る")
plt.legend()
plt.grid(True)
plt.show()
```

$|c_n|^2$ がいちばん大きいのは $n = 2$ で、ちょうど 0.5 です。$\psi_0$ は左半分では $\varphi_2 = \sqrt{2/L}\sin(2\pi x/L)$ の $\sqrt{2}$ 倍で、右半分では 0 なので、$c_2 = \int_0^{L/2}\sqrt{2}\,\varphi_2^2\,dx = \sqrt{2}\times\dfrac{1}{2} = 1/\sqrt{2}$ です。次は $n = 1$ で $|c_1|^2 \approx 0.36$（式では $c_1 = 4\sqrt{2}/(3\pi) \approx 0.60$）、ほかの $n$ は小さくなります。$n = 4, 6, \dots$ の偶数は 0 です。$|c_n|^2$ の合計は 50 項で 1 にかなり近づきます。和で作り直すと、10 項でもおおよその形になり、50 項では真ん中の折れ曲がった所までよく再現できます。仕切りを取り去った後、この状態は $\varphi_n e^{-iE_nt/\hbar}$ の重ね合わせとして時間とともに形を変え、右半分へ広がっていきます。

次の回：第7回「波の固まりが動き、広がる」
