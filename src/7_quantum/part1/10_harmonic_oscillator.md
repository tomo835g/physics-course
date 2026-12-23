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

# 教材7「量子力学」第1部 第10回　量子の振動（調和振動子）：エネルギーが等間隔に並ぶ

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/7_quantum/part1/10_harmonic_oscillator.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

**この回でできるようになること**

- ばねの位置エネルギー $V = \frac12 m\omega^2x^2$ の中の粒子を第8回の差分法で解き、エネルギーが $E_n = (n + \frac12)\hbar\omega$ と等間隔に並ぶこと、いちばん下が 0 でないこと（ゼロ点振動）を確かめる
- いちばん下の状態がガウス関数になることを SymPy で確かめ、上の状態の形（節の数、古典では行けない所へのしみ出し）と、$n$ が大きいときに古典の振動の確率分布に近づくことを、グラフで見る
- 分子の振動の赤外線の吸収（HCl・CO・温室効果の CO$_2$）から $\hbar\omega$ やばねの強さを数で出し、実際の分子が調和振動子からずれること（非調和性）も見る

**先に済ませておく回**：第4回「シュレーディンガー方程式」、第6回「箱に閉じこめた粒子」（定常状態の形と節の数、ゼロ点エネルギー）、第8回「シュレーディンガー方程式をコンピュータで解く」（差分法。この回でも同じ関数をもう一度書くので、読んでいなくても動かせます）。古典のばねの振動は教材2 第8回「ばねにつけたおもりの振動（単振動）」と教材3 第2回「単振動を式で解く（数学：三角関数と複素数で表す）」にあります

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
import sympy as sp
from scipy import constants as const
from scipy.integrate import trapezoid           # 数値積分（台形の面積を足し合わせる）
from scipy.linalg import eigh_tridiagonal       # 三重対角行列の固有値と固有ベクトルを求める関数
from scipy.special import eval_hermite, factorial, erfc   # エルミート多項式、階乗、誤差関数の補数

# 物理定数は scipy.constants の値（CODATA という国際的にまとめられた値）を使う
h = const.h          # プランク定数 [J·s]
hbar = const.hbar    # ディラック定数 ħ [J·s]
c = const.c          # 真空中の光の速さ [m/s]
e = const.e          # 電気素量 [C]（1 eV = e ジュール）
m_e = const.m_e      # 電子の質量 [kg]
k_B = const.k        # ボルツマン定数 [J/K]
u = const.atomic_mass   # 原子質量単位 [kg]（炭素12 の原子の質量の 1/12）
nm, fs = 1e-9, 1e-15 # 1 nm [m]、1 fs（フェムト秒）[s]

# 第8回と同じく、長さは nm、エネルギーは eV、時間は fs で測る
C_e = hbar**2 / (2 * m_e) / e / nm**2   # ħ²/(2m_e) [eV·nm²]
hbar_eVfs = hbar / e / fs               # ħ [eV·fs]
print(f"ħ²/(2m_e) = {C_e:.6f} eV·nm²")
print(f"ħ = {hbar_eVfs:.6f} eV·fs")
```

## この回の問い：分子の中の「ばね」は、どんな音で鳴るのか

塩化水素（HCl）の気体に赤外線を当てると、波長 3.47 µm のあたりの赤外線だけがよく吸われます。一酸化炭素（CO）なら 4.67 µm のあたり、二酸化炭素（CO$_2$）なら 15 µm のあたりと 4.3 µm のあたりです。原子が決まった色の光を出したように（第2回「それまでの物理で説明できなかったこと（黒体放射・光電効果・原子の光）」）、分子も決まった波長の赤外線だけを吸います。

分子の中の2つの原子は、つなぐ結合が「ばね」のようにはたらいて、伸びたり縮んだりしています。決まった波長の赤外線だけを吸うのは、この振動のエネルギーがとびとびだからです。この回では、ばねにつながれた粒子のシュレーディンガー方程式を解いて、そのとびとびの並び方を調べます。答えは、とても簡単できれいな形になります。

$$
E_n = \left(n + \frac12\right)\hbar\omega \qquad (n = 0, 1, 2, \dots)
$$

$\omega$ は、古典のばねで振動したときの角振動数です。第6回「箱に閉じこめた粒子」では $E_n \propto n^2$ と段の間隔がどんどん広がりましたが、ばねでは **間隔がどこでも同じ $\hbar\omega$** です。そして、いちばん下の $n = 0$ でも、エネルギーは 0 ではなく $\frac12\hbar\omega$ です。

ばねの位置エネルギーをもつ系を **調和振動子** といいます（「調和」は、振動が1つの正弦波で表される、という意味です）。分子の振動、固体の中の原子の振動、光（電磁波）の振動など、物理のいろいろな所に同じ形で現れるので、量子力学でいちばん大事な例の1つです。

この回では、次の順に進みます。

- 古典のばねの振動を復習し、どんな位置エネルギーも底の近くでは「ばね」になることを見る
- 第8回の差分法で解き、エネルギーが等間隔に並ぶことを数値で確かめる
- いちばん下の状態がガウス関数であることを SymPy で確かめ、上の状態の形を見る
- $n$ が大きいときに古典の振動に近づくこと、ゼロ点振動、形を保って往復する波束
- 実例：分子の振動と赤外線、温室効果の入り口、実際の分子のずれ

## 古典のばねの復習

ばね定数 $k$ のばねにつけた質量 $m$ のおもりは、つりあいの位置からのずれを $x$ とすると、力 $F = -kx$ を受けます。運動方程式 $m\,d^2x/dt^2 = -kx$ の解は

$$
x(t) = A\cos(\omega t + \delta), \qquad \omega = \sqrt{\frac{k}{m}}
$$

でした（教材2 第8回「ばねにつけたおもりの振動（単振動）」、教材3 第2回「単振動を式で解く（数学：三角関数と複素数で表す）」）。振幅 $A$ と、はじめの位相 $\delta$ は、はじめの位置と速さで決まります。大事な点を3つ思い出しておきます。

- 周期 $2\pi/\omega$ は振幅によらない（大きく揺らしても小さく揺らしても、1往復の時間は同じ）
- 位置エネルギーは $V = \frac12 kx^2 = \frac12 m\omega^2x^2$。量子力学では力より位置エネルギーを使うので、この回では $k$ の代わりに $\omega$ で書いた $\frac12 m\omega^2x^2$ を使う
- エネルギー $E = \frac12 kA^2$ は、振幅 $A$ を変えれば **どんな値にもなれる**（0 も含めて、とびとびではない）

### どんな位置エネルギーも、底の近くではばねになる

調和振動子が大事な理由は、ばね以外の系にもあてはまることです。位置エネルギー $V(x)$ が $x = x_0$ で一番低くなっているとき、その近くでテイラー展開すると（教材1 第6回「近くを直線や放物線で近づける（テイラー展開）」）、底では傾き $V'(x_0) = 0$ なので

$$
V(x) \approx V(x_0) + \frac12 V''(x_0)\,(x - x_0)^2
$$

となり、底のまわりの小さな揺れは、ばね定数 $k = V''(x_0)$ のばねと同じになります。

例として、塩化水素（HCl）分子の H と Cl の間の位置エネルギーを、よく使われる **モースの位置エネルギー** という形で描きます。

$$
V(r) = D\left(1 - e^{-a(r - r_e)}\right)^2
$$

$r$ は原子の間の距離、$r_e$ はつりあいの距離（いちばん低い所）、$D$ は結合を切るのに要るエネルギーの目安、$a$ は曲がり方を決める定数です。ここでは、HCl の赤外線の吸収の測定に合うように決めた値（後の実例でもう一度使います）で描き、底での曲がり具合 $V''(r_e) = 2Da^2$ をばね定数にした放物線と比べます。原子の質量は、原子質量の表のよく知られた値です。

```python
# HCl（水素1 と塩素35）の換算質量（2つの原子の振動を1つの粒子の振動にまとめたときの質量）
m_H, m_Cl35 = 1.00782503 * u, 34.96885268 * u     # 原子の質量 [kg]
mu_HCl = m_H * m_Cl35 / (m_H + m_Cl35)            # 換算質量 [kg]

# モースの位置エネルギーの定数（HCl の赤外線の吸収に合うように決めた目安）
we_cm, wexe_cm = 2990.9, 52.82                    # 分光学で使う定数 [1/cm]（後の実例で説明）
D_cm = we_cm**2 / (4 * wexe_cm)                   # 深さ D [1/cm]
D_HCl = h * c * D_cm * 100 / e                    # 深さ D [eV]
omega_e = 2 * np.pi * c * we_cm * 100             # 底の曲がりで決まる角振動数 [1/s]
a_HCl = omega_e * np.sqrt(mu_HCl / (2 * D_HCl * e)) * nm   # a [1/nm]
r_e = 0.12746                                     # つりあいの距離 [nm]

def V_morse(r):
    """HCl のモースの位置エネルギー [eV]、r は原子の間の距離 [nm]"""
    return D_HCl * (1 - np.exp(-a_HCl * (r - r_e)))**2

k_HCl = 2 * D_HCl * a_HCl**2                      # 底の曲がり V''(r_e) [eV/nm²]
print(f"換算質量 = {mu_HCl / u:.4f} u、D = {D_HCl:.2f} eV、a = {a_HCl:.1f} /nm")
print(f"底でのばね定数 V'' = {k_HCl:.0f} eV/nm² = {k_HCl * e / nm**2:.0f} N/m")

r = np.linspace(0.08, 0.45, 500)
plt.figure(figsize=(8, 4.5))
plt.plot(r, V_morse(r), lw=2, label="モースの位置エネルギー")
plt.plot(r, 0.5 * k_HCl * (r - r_e)**2, "--", lw=2, label="底の曲がりに合わせた放物線（ばね）")
plt.axhline(D_HCl, color="gray", lw=1, ls=":")
plt.ylim(0, 7)
plt.xlabel("原子の間の距離 r [nm]")
plt.ylabel("位置エネルギー V [eV]")
plt.title("HCl 分子の位置エネルギー（目安）と、ばねの近似")
plt.legend(loc="lower right")
plt.grid(True)
plt.show()
```

底のまわり（$r$ が 0.12〜0.135 nm くらい）では、2本の線がほとんど重なります。原子が少しだけ揺れているかぎり、分子の結合はばね定数 約 500 N/m のばねとみなせます。手で引っぱるつるまきばね（数〜数十 N/m）よりずっと固いばねです。離れると2本はずれていき、モースの線は $D$（灰色の点線）に近づいて平らになります（引き離すと結合が切れる）が、放物線はどこまでも上がります（ばねは決して切れない）。このずれは、実例の最後でもう一度見ます。

ここで **換算質量** $\mu = m_1m_2/(m_1 + m_2)$ を使いました。2つの原子が互いにばねで引き合う動きは、重心の動きを除くと、質量 $\mu$ の粒子1つがばねにつながれた動きと同じになる、という力学の結果です（教材2 第18回「2つの天体の運動を1つにまとめて解く（二体問題とケプラーの法則）」と同じ考え方）。H は Cl よりずっと軽いので、$\mu$ は H の質量にほぼ等しく、「重い Cl に H がばねでつながって揺れている」と思ってかまいません。

### やってみよう

放物線の線の `0.5 * k_HCl * (r - r_e)**2` に、テイラー展開の次の項 $\frac16 V'''(r_e)(r - r_e)^3$ を足すと、どこまで合うようになるでしょうか。モースの形では $V'''(r_e) = -6Da^3$ です。

## 差分法で解く：エネルギーが等間隔に並ぶ

量子力学では、位置エネルギー $V = \frac12 m\omega^2x^2$ の中の粒子について、時間を含まないシュレーディンガー方程式

$$
-\frac{\hbar^2}{2m}\frac{d^2\varphi}{dx^2} + \frac12 m\omega^2x^2\,\varphi = E\,\varphi
$$

を解きます。第6回の箱と違って、壁はありません。ただし $V$ は $x$ が遠いほど限りなく高くなるので、粒子はやはり閉じこめられていて、エネルギーはとびとびになるはずです。

この式は、紙と鉛筆でも解けます（「級数」という方法か、後で一言だけ触れる「はしご演算子」を使います）。でもその前に、第8回「シュレーディンガー方程式をコンピュータで解く」の差分法で、答えを見てしまいましょう。

### この回で使う例と、長さの目安

まずは、電子がばねのような力で閉じこめられている、という仮の例を使います（半導体の小さな粒（量子ドット）の中の電子を、このように近似することがあります）。$\hbar\omega = 0.1$ eV とします。第8回と同じく、$C = \hbar^2/(2m)$ を使います。

この問題には、長さの目安になる量があります。

$$
\ell = \sqrt{\frac{\hbar}{m\omega}}
$$

単位を確かめると、$\hbar/(m\omega)$ は $(\text{J·s})/(\text{kg}\cdot\text{1/s}) = \text{J·s}^2/\text{kg} = \text{m}^2$ なので、$\ell$ は長さです。後で見るように、いちばん下の状態の広がりがこれくらいになります。nm・eV の単位では、$\ell^2 = \hbar^2/(m\cdot\hbar\omega) = 2C/(\hbar\omega)$ と計算できます。位置エネルギーは $\frac12 m\omega^2x^2 = \frac12\hbar\omega\,(x/\ell)^2$ と書けます（$m\omega^2 = \hbar\omega/\ell^2$ だから）。

```python
hw = 0.1                                  # ħω [eV]
omega = hw / hbar_eVfs                    # 角振動数 [1/fs]
ell = np.sqrt(2 * C_e / hw)               # ℓ = √(ħ/(mω)) [nm]
period = 2 * np.pi / omega                # 古典の振動の周期 [fs]
k_spring = m_e * (omega / fs)**2          # ばね定数 mω² [N/m]
print(f"ω = {omega:.4f} /fs、周期 = {period:.1f} fs、ℓ = {ell:.4f} nm、ばね定数 = {k_spring:.4f} N/m")

def V_ho(x):
    """ħω = hw の調和振動子の位置エネルギー [eV]、x [nm]"""
    return 0.5 * hw * (x / ell)**2
```

$\ell \approx 0.87$ nm、古典の振動の周期は約 41 fs です。

### 差分法の関数

第8回の差分法の関数をもう一度書きます。場所を間隔 $\Delta x$ の点に区切り、2階微分を $(\varphi_{j+1} - 2\varphi_j + \varphi_{j-1})/\Delta x^2$ で近似すると、シュレーディンガー方程式は、対角とその両隣だけに数がある行列（三重対角行列）$H$ の固有値の問題 $H\boldsymbol{\varphi} = E\boldsymbol{\varphi}$ になるのでした。固有値がエネルギー、固有ベクトルが各点の $\varphi$ の値です。計算の範囲の両端のすぐ外には、限りなく高い壁を置きます（$\varphi = 0$）。

```python
def solve_levels(x, V, n_states, C=C_e):
    """等間隔の点 x [nm] の上の V [eV] について、小さいほうから n_states 個の
    エネルギー [eV] と、規格化した波動関数 [nm^(-1/2)]（列に並ぶ）を返す。
    x の両端のすぐ外では φ = 0 とする（第8回と同じ）"""
    dx = x[1] - x[0]
    diag = 2 * C / dx**2 + V
    off = np.full(len(x) - 1, -C / dx**2)
    E, vecs = eigh_tridiagonal(diag, off, select="i", select_range=(0, n_states - 1))
    vecs = vecs / np.sqrt(dx)
    # 符号をそろえる：右の端のほう（x が大きい側）で正になるようにする
    i_right = np.argmax(np.abs(vecs) * (x[:, None] > 0) * x[:, None], axis=0)
    vecs = vecs * np.sign(vecs[i_right, np.arange(n_states)])
    return E, vecs

dx = 0.01                                     # 点の間隔 [nm]
x = np.arange(-12 + dx, 12 - dx / 2, dx)      # -12 nm と 12 nm の内側の点
E_num, phi_num = solve_levels(x, V_ho(x), 40)

print(" n    E [eV]      E/ħω      隣との差 [eV]")
for n in range(8):
    gap = f"{E_num[n + 1] - E_num[n]:.6f}"
    print(f"{n:2d}  {E_num[n]:.6f}   {E_num[n] / hw:.5f}   {gap}")
```

（右の端で正にそろえる、という符号の決め方は、後でエルミート多項式の式と比べるためです。波動関数は全体に $-1$ を掛けても同じ状態を表すので、符号に物理的な意味はありません。）

エネルギーを $\hbar\omega = 0.1$ eV で割ると、0.5、1.5、2.5、3.5、… と、ほぼぴったり $n + \frac12$ になっています。隣との差は、どこでも 0.1 eV、つまり $\hbar\omega$ です。番号 $n$ は、調和振動子では **0 から数える** のが習慣です（$n$ がそのまま「下から何段上がったか」を表すので）。箱では 1 から数えていたので、気をつけてください。

### 箱の段と比べる

エネルギーの段を、第6回の箱と並べて描きます。箱の幅は、いちばん下の段が同じ 0.05 eV になるように選びます（$E_1 = C\pi^2/L^2$ から $L = \pi\sqrt{C/0.05}$）。

```python
L_box = np.pi * np.sqrt(C_e / (hw / 2))      # いちばん下が ħω/2 になる箱の幅 [nm]
E_box = C_e * np.pi**2 * np.arange(1, 9)**2 / L_box**2

fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharey=True)
xx = np.linspace(-4, 4, 400)
axes[0].plot(xx, V_ho(xx), "k", lw=2)
for E in E_num[:8]:
    xt = ell * np.sqrt(2 * E / hw)           # 古典の折り返し点 V(x) = E
    axes[0].plot([-xt, xt], [E, E], lw=2)
axes[0].set_title(r"調和振動子：$E_n = (n + 1/2)\hbar\omega$")
axes[0].set_xlabel("位置 x [nm]")
axes[0].set_ylabel("エネルギー [eV]")
axes[1].plot([-L_box / 2, -L_box / 2, L_box / 2, L_box / 2], [0.9, 0, 0, 0.9], "k", lw=2)
for E in E_box[E_box < 0.9]:
    axes[1].plot([-L_box / 2, L_box / 2], [E, E], lw=2)
axes[1].set_title(r"箱：$E_n \propto n^2$")
axes[1].set_xlabel("位置 x [nm]")
for ax in axes:
    ax.set_ylim(0, 0.85)
    ax.grid(True)
plt.show()
print(f"箱の幅 = {L_box:.3f} nm")
```

調和振動子（左）の段は同じ間隔で並んでいますが、箱（右）の段は上ほど間隔が広がります。左の段の横線は、古典の粒子がそのエネルギーで行ける範囲（$V(x) = E$ となる **折り返し点** の間）に描きました。エネルギーが高いほど、行ける範囲が広くなります。箱では上の段でも壁の位置は変わらないので、粒子の波長はどんどん短くなり、エネルギーが $n^2$ で増えます。調和振動子では、上の段ほど行ける範囲が広がるので、その分だけ増え方がゆるやかになり、ちょうど $n$ に比例する増え方になる、というわけです（ちょうど比例になることは、計算の結果です）。

### 刻みを変えると

点の間隔 $\Delta x$ を変えて、いちばん下の $E_0$ と、40 番目（$n = 39$）のエネルギーのずれを見ます。

```python
print(" Δx [nm]   E0/ħω のずれ        E39/ħω のずれ")
for dx_try in [0.04, 0.02, 0.01, 0.005]:
    x_try = np.arange(-12 + dx_try, 12 - dx_try / 2, dx_try)
    E_try, _ = solve_levels(x_try, V_ho(x_try), 40)
    print(f"{dx_try:7.3f}    {E_try[0] / hw - 0.5:+.3e}        {E_try[39] / hw - 39.5:+.3e}")
```

$\Delta x$ を半分にすると、ずれはおよそ 1/4 になります。第8回で見たとおり、差分法の誤差は $\Delta x^2$ に比例します。上の段ほどずれが大きいのも第8回と同じで、上の段は波が細かく曲がっている（波長が短い）ので、点の間隔の粗さが効くからです。この回の多くの図は $\Delta x = 0.01$ nm で描きますが、$n = 39$ でもずれは $\hbar\omega$ の 1 % ほどです。

計算の範囲（±12 nm）は、$n = 39$ の折り返し点 $\ell\sqrt{2n + 1} \approx 7.8$ nm より十分外にとっています。範囲を狭くすると、上の段から順に、外側の壁の影響でエネルギーが上がっていきます（やってみよう）。

### やってみよう

- `hw` を 0.2 eV に変えてみましょう。エネルギーの間隔と $\ell$ はどう変わりますか。$\ell \propto 1/\sqrt{\omega}$ を確かめましょう
- 計算の範囲を ±12 nm から ±5 nm に狭めて（`x = np.arange(-5 + dx, 5 - dx / 2, dx)`）、どのあたりの $n$ から等間隔が崩れるかを見ましょう。その $n$ の折り返し点 $\ell\sqrt{2n + 1}$ は、5 nm と比べてどうですか

## いちばん下の状態はガウス関数：SymPy で確かめる

差分法で求めた $n = 0$ の波動関数を描くと、きれいな山の形をしています。これは **ガウス関数**（第7回「波の固まりが動き、広がる」の波束と同じ形）です。

$$
\varphi_0(x) = \left(\frac{m\omega}{\pi\hbar}\right)^{1/4} e^{-m\omega x^2/(2\hbar)} = \frac{1}{\pi^{1/4}\sqrt{\ell}}\,e^{-x^2/(2\ell^2)}
$$

この式を、シュレーディンガー方程式の左辺に代入して、$E\varphi_0$ の形になるか、つまり $E$ がいくつかを SymPy で確かめます。次の $n = 1$ の $\varphi_1 \propto x\,e^{-m\omega x^2/(2\hbar)}$ も一緒に確かめます。

```python
xs, m, w, hb = sp.symbols("x m omega hbar", positive=True)

def energy_of(phi):
    """φ をシュレーディンガー方程式の左辺に入れ、φ で割ったもの（定数なら、それがエネルギー）"""
    lhs = -hb**2 / (2 * m) * sp.diff(phi, xs, 2) + sp.Rational(1, 2) * m * w**2 * xs**2 * phi
    return sp.simplify(lhs / phi)

phi0_sym = (m * w / (sp.pi * hb))**sp.Rational(1, 4) * sp.exp(-m * w * xs**2 / (2 * hb))
phi1_sym = xs * sp.exp(-m * w * xs**2 / (2 * hb))
print("φ0 のとき：左辺/φ =", energy_of(phi0_sym))
print("φ1 のとき：左辺/φ =", energy_of(phi1_sym))
print("φ0 の規格化 ∫|φ0|²dx =", sp.integrate(phi0_sym**2, (xs, -sp.oo, sp.oo)))
```

左辺を $\varphi$ で割ると $x$ を含まない定数になり、$\varphi_0$ では $\hbar\omega/2$、$\varphi_1$ では $3\hbar\omega/2$ です。どちらも本当に解で、エネルギーは $E_0 = \frac12\hbar\omega$、$E_1 = \frac32\hbar\omega$ です。規格化の積分も 1 になっています。

なぜうまくいくのかを、ことばで見ておきます。$e^{-\alpha x^2}$ を2回微分すると $(4\alpha^2x^2 - 2\alpha)e^{-\alpha x^2}$ になり、$x^2$ の項が出てきます。$\alpha = m\omega/(2\hbar)$ のとき、この $x^2$ の項が、位置エネルギー $\frac12 m\omega^2x^2$ の項とちょうど打ち消し合い、定数の項 $\hbar\omega/2$ だけが残るのです。$\alpha$ がこれ以外の値だと $x^2$ の項が残り、解になりません。

差分法の答えと比べます。

```python
phi0_formula = np.exp(-x**2 / (2 * ell**2)) / (np.pi**0.25 * np.sqrt(ell))
print(f"差分法と式の差の最大 = {np.max(np.abs(phi_num[:, 0] - phi0_formula)):.2e} nm^(-1/2)"
      f"（山の高さ {phi0_formula.max():.4f} nm^(-1/2)）")

plt.figure(figsize=(8, 4))
plt.plot(x, phi_num[:, 0], lw=3, alpha=0.5, label="差分法")
plt.plot(x, phi0_formula, "k--", lw=1.5, label=r"式 $\varphi_0$")
plt.xlim(-4, 4)
plt.xlabel("位置 x [nm]")
plt.ylabel(r"$\varphi_0$ [nm$^{-1/2}$]")
plt.title(r"いちばん下の状態（$\hbar\omega$ = 0.1 eV の電子）")
plt.legend(loc="upper right")
plt.grid(True)
plt.show()
```

2本の線は重なっていて、差は山の高さの 1 万分の 1 ほどより小さく、差分法の誤差の範囲です。

### やってみよう

`phi1_sym` を $(2x^2 - \hbar/(m\omega))\,e^{-m\omega x^2/(2\hbar)}$ に変えて、`energy_of` で $E$ を求めましょう。$\frac52\hbar\omega$ になれば、それが $n = 2$ の状態です。$2x^2$ の前の数を変えると、どうなりますか。

## 波動関数の形：エルミート多項式（結果だけ）

上の段の波動関数は、ガウス関数に $n$ 次の多項式を掛けた形になります。結果だけ書くと

$$
\varphi_n(x) = \frac{1}{\sqrt{2^n\,n!}}\,\frac{1}{\pi^{1/4}\sqrt{\ell}}\,H_n\!\left(\frac{x}{\ell}\right)e^{-x^2/(2\ell^2)}
$$

です。$H_n$ は **エルミート多項式** と呼ばれる多項式で、はじめのいくつかは

$$
H_0(\xi) = 1,\quad H_1(\xi) = 2\xi,\quad H_2(\xi) = 4\xi^2 - 2,\quad H_3(\xi) = 8\xi^3 - 12\xi
$$

です（$\xi = x/\ell$。名前はフランスの数学者エルミートから）。上の「やってみよう」の $n = 2$ の形が $H_2$ です。この形がどこから出てくるかは、この教材では扱いません。SymPy の `sp.hermite(n, xi)` や SciPy の `eval_hermite(n, xi)` で計算できます。

```python
xi = sp.symbols("xi")
for n in range(5):
    print(f"H_{n}(ξ) =", sp.expand(sp.hermite(n, xi)))
```

差分法の答えと式を比べ、位置エネルギーの中に、それぞれの段の高さだけずらして描きます。

```python
def phi_formula(n, x):
    """調和振動子の n 番目の波動関数（エルミート多項式の式）[nm^(-1/2)]"""
    xi_ = x / ell
    return eval_hermite(n, xi_) * np.exp(-xi_**2 / 2) / np.sqrt(2.0**n * factorial(n) * np.sqrt(np.pi) * ell)

for n in range(6):
    print(f"n = {n}：差分法と式の差の最大 = {np.max(np.abs(phi_num[:, n] - phi_formula(n, x))):.1e} nm^(-1/2)")

scale = 0.04                                   # 波動関数を描くときの縦の倍率（見やすくするため）
plt.figure(figsize=(8, 6))
plt.plot(x, V_ho(x), "k", lw=2)
for n in range(6):
    xt = ell * np.sqrt(2 * n + 1)              # 折り返し点
    plt.plot([-xt, xt], [E_num[n]] * 2, color="gray", lw=1, ls=":")
    plt.plot(x, E_num[n] + scale * phi_num[:, n], lw=2, label=f"n = {n}")
plt.xlim(-4.5, 4.5)
plt.ylim(0, 0.68)
plt.xlabel("位置 x [nm]")
plt.ylabel(r"エネルギー [eV]（線は $E_n + $ 定数 $\times\varphi_n$）")
plt.title("調和振動子の波動関数（点線は古典で行ける範囲）")
plt.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=9)   # 凡例は図の外に
plt.grid(True)
plt.show()
```

式と差分法は、どの $n$ でも1万分の1ほどの差で一致します（符号もそろえてあります）。図から分かることを並べます。

- $n$ 番目の状態には、節（$\varphi = 0$ になる所）がちょうど $n$ 個ある。第6回の箱と同じく、1つ上がるごとに節が1つ増える
- $n$ が偶数なら左右対称（$\varphi(-x) = \varphi(x)$）、奇数なら反対称（$\varphi(-x) = -\varphi(x)$）。$V$ が左右対称だからで、$H_n$ が偶数の $n$ では偶数乗の項だけ、奇数の $n$ では奇数乗の項だけでできていることに表れている
- 波動関数は、古典で行ける範囲（点線）の外にも少しはみ出している。第8回の有限の深さの井戸の、壁の中へのしみ出しと同じで、$V > E$ の所では $\varphi$ は振動せずに急に小さくなっていく

### 古典では行けない所にいる確率

$n = 0$ では、古典で行ける範囲は $|x| \le \ell$ です（$\frac12\hbar\omega(x/\ell)^2 = \frac12\hbar\omega$ から）。その外にいる確率を数値で求めます。$n = 0$ では、式で $\mathrm{erfc}(1)$ という値になります（$\mathrm{erfc}$ は **誤差関数の補数** と呼ばれる関数で、ガウス関数のすその面積を表します。値は SciPy の `erfc` で計算できます）。

```python
for n in [0, 1, 2, 5, 10, 20]:
    xt = ell * np.sqrt(2 * n + 1)
    outside = np.abs(x) > xt
    P_out = trapezoid(np.where(outside, phi_num[:, n]**2, 0.0), x)
    print(f"n = {n:2d}：折り返し点 ±{xt:.3f} nm、その外にいる確率 = {P_out:.4f}")
print(f"n = 0 の式の値 erfc(1) = {erfc(1):.4f}")
```

いちばん下の状態では、約 16 % もの確率で、古典では行けない所に見つかります（数値の 0.1563 が式の 0.1573 と少し違うのは、折り返し点の所を点の間隔の粗さで切っているためです）。$n$ が大きくなると、この確率はゆっくり小さくなっていきます。

### やってみよう

上の図に $n = 6, 7, 8$ も加えて（`range(6)` を `range(9)` に、`plt.ylim` の上を 0.95 に）、節の数と、偶数・奇数の対称性を確かめましょう。

## $n$ が大きいとき：古典の振動の確率分布と比べる

古典のばねのおもりは、どこに長くいるでしょうか。振動の端（折り返し点）では止まって向きを変えるのでゆっくり動き、真ん中では一番速く通り過ぎます。だから、ある瞬間に写真をとると、端の近くにいることが多いはずです。

これを式にします。$x(t) = A\cos\omega t$ のとき、速さは $|v| = A\omega|\sin\omega t| = \omega\sqrt{A^2 - x^2}$ です。片道（半周期 $\pi/\omega$）の間に、$x$ から $x + dx$ の短い区間を通るのにかかる時間は $dx/|v|$ なので、そこにいる確率は

$$
P_{\text{古典}}(x)\,dx = \frac{dx/|v|}{\pi/\omega} = \frac{dx}{\pi\sqrt{A^2 - x^2}} \qquad (|x| < A)
$$

です。$x \to \pm A$ で大きくなります（それでも面積は有限で、全部足すと 1 になります）。量子の $|\varphi_n|^2$ と、同じエネルギー $(n + \frac12)\hbar\omega$ の古典の振動（振幅 $A = \ell\sqrt{2n + 1}$）の $P_{\text{古典}}$ を比べます。

```python
def P_classical(x, A):
    """振幅 A の古典の振動で、位置 x にいる確率密度 [1/nm]（|x| < A の外は 0）"""
    inside = np.abs(x) < A
    return np.where(inside, 1 / (np.pi * np.sqrt(np.where(inside, A**2 - x**2, 1.0))), 0.0)

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, n in zip(axes, [0, 3, 30]):
    A = ell * np.sqrt(2 * n + 1)
    ax.plot(x, phi_num[:, n]**2, lw=1.5, label=rf"量子 $|\varphi_{{{n}}}|^2$")
    ax.plot(x, P_classical(x, A), "k--", lw=2, label="古典")
    ax.set_xlim(-1.3 * A, 1.3 * A)
    ax.set_ylim(0, 1.5 * (phi_num[:, n]**2).max())
    ax.set_title(f"n = {n}")
    ax.set_xlabel("位置 x [nm]")
    ax.grid(True)
axes[0].set_ylabel("確率密度 [1/nm]")
axes[2].legend(loc="upper center", fontsize=9)
plt.tight_layout()
plt.show()
```

$n = 0$ では、量子（真ん中にいることが多い）と古典（端にいることが多い）はまったく違います。$n = 3$ でも、まだ似ていません。ところが $n = 30$ になると、量子の $|\varphi_{30}|^2$ は細かく波打ちながらも、波打ちをならした平均は古典の曲線に沿い、端の近くで高くなっています。違いは、細かい波打ち（節が 30 個ある）と、折り返し点の外へのわずかなしみ出しだけです。

量子の数 $n$ が大きい（エネルギーが $\hbar\omega$ よりずっと大きい）とき、量子力学の答えが古典の答えに近づくことを、ボーアは **対応原理** と呼び、量子力学を作る手がかりにしました。日常のばねでは、$\hbar\omega$ はとても小さく、$n$ はとてつもなく大きいので、量子の効果は見えません（例題で確かめます）。

ならした平均が古典と合うかを、数で確かめます。$|\varphi_{30}|^2$ と古典の曲線を、幅 1 nm ずつの区間で積分して比べます。

```python
n = 30
A = ell * np.sqrt(2 * n + 1)
edges = np.arange(-7.0, 7.01, 1.0)
print(f"n = {n}：振幅 A = {A:.3f} nm")
print("  区間 [nm]        量子     古典")
for a0, b0 in zip(edges[:-1], edges[1:]):
    sel = (x > a0 - dx / 2) & (x < b0 + dx / 2)      # 区間の両端の点も入れる
    P_q = trapezoid(phi_num[sel, n]**2, x[sel])
    # 古典は式で積分できる：∫ dx/(π√(A²-x²)) = arcsin(x/A)/π
    P_c = (np.arcsin(np.clip(b0 / A, -1, 1)) - np.arcsin(np.clip(a0 / A, -1, 1))) / np.pi
    print(f"[{a0:5.1f}, {b0:5.1f}]   {P_q:.4f}   {P_c:.4f}")
```

区間で積分すると、細かい波打ちがならされて、量子と古典の値は多くの区間で 0.005 以下の差（大きい所でも 0.007 ほど）でそろいます。どちらも、折り返し点 $A \approx 6.8$ nm を含む端の区間（6〜7 nm）が、真ん中の区間の3倍ほどと、いちばん大きくなっています。端の区間で量子のほうが少し小さいのは、全体の 1.4 % ほどが 7 nm より外へしみ出しているためです。

### やってみよう

`n = 30` を `n = 39` や `n = 10` に変えて、区間ごとの値を比べましょう（$n = 39$ のときは `edges` を ±8 nm まで広げます）。$n$ が大きいほど、そろい方はよくなりますか。

## ゼロ点振動：いちばん低くても止まらない

古典のばねは、つりあいの位置に止まっていれば、エネルギーは 0 です。量子では、いちばん低い状態でも $E_0 = \frac12\hbar\omega$ が残り、粒子は幅 $\ell$ くらいの範囲に広がっています。これを **ゼロ点振動**（そのエネルギーを **ゼロ点エネルギー**）といいます。第6回の箱で、いちばん低いエネルギーが 0 でなかったのと同じ理由です。

なぜ $\frac12\hbar\omega$ になるのかを、ガウス関数の幅を変えながら考えます。$|\psi|^2$ が幅（標準偏差）$s$ のガウス関数の山になっている波動関数 $\psi \propto e^{-x^2/(4s^2)}$ を考えます。第7回「波の固まりが動き、広がる」で見たように、このとき運動量のばらつきは $\sigma_p = \hbar/(2s)$ で、運動量の平均は 0 です。位置の平均も 0 なので、位置エネルギーの平均は $\frac12 m\omega^2\langle x^2\rangle = \frac12 m\omega^2 s^2$、運動エネルギーの平均は $\langle p^2\rangle/2m = \sigma_p^2/2m$ です。合わせて

$$
\langle E\rangle(s) = \frac{\hbar^2}{8ms^2} + \frac12 m\omega^2 s^2
$$

- 幅 $s$ を狭くする（粒子を真ん中に寄せる）と、位置エネルギーは下がるが、運動量がばらついて運動エネルギーが上がる
- 幅を広くすると、運動エネルギーは下がるが、位置エネルギーが上がる

その兼ね合いでいちばん低くなる所を、SymPy で求めます。

```python
s = sp.symbols("s", positive=True)
E_of_s = hb**2 / (8 * m * s**2) + sp.Rational(1, 2) * m * w**2 * s**2
s_best = sp.solve(sp.diff(E_of_s, s), s)
print("いちばん低くなる幅 s =", s_best)
print("そのときのエネルギー =", sp.simplify(E_of_s.subs(s, s_best[0])))
```

いちばん低くなるのは $s = \sqrt{\hbar/(2m\omega)} = \ell/\sqrt2$ のときで、エネルギーはちょうど $\frac12\hbar\omega$ です。これは、上で SymPy で確かめた $\varphi_0$ そのもの（$|\varphi_0|^2 \propto e^{-x^2/\ell^2}$ の幅は $\ell/\sqrt2$）です。止まってつりあいの位置にいる（$s = 0$）と、運動エネルギーが限りなく大きくなってしまうので、量子の粒子は止まっていられないのです。第14回「位置と運動量は同時に決まらない（不確定性関係）」で、この考えを一般の形で扱います。

数で描いておきます。

```python
s_list = np.linspace(0.15, 2.5, 300)                   # 幅 s [nm]
KE = C_e / (4 * s_list**2)                             # ħ²/(8ms²) = C/(4s²) [eV]
PE = 0.5 * hw * s_list**2 / ell**2                     # ½mω²s² = ½ħω (s/ℓ)² [eV]
plt.figure(figsize=(8, 4.5))
plt.plot(s_list, KE, "--", label="運動エネルギーの平均")
plt.plot(s_list, PE, "--", label="位置エネルギーの平均")
plt.plot(s_list, KE + PE, "k", lw=2, label="合計")
plt.axvline(ell / np.sqrt(2), color="gray", lw=1)
plt.axhline(hw / 2, color="gray", lw=1)
plt.ylim(0, 0.3)
plt.xlabel("確率密度の幅 s [nm]")
plt.ylabel("エネルギー [eV]")
plt.title(r"ガウス関数の幅を変えたときのエネルギー（$\hbar\omega$ = 0.1 eV）")
plt.legend(loc="upper center")
plt.grid(True)
plt.show()
print(f"いちばん低くなる幅 ℓ/√2 = {ell / np.sqrt(2):.4f} nm、そのとき {hw / 2:.3f} eV")
```

### プランクの考えとの関係

第2回では、プランクが「振動数 $f$ の振動のエネルギーは $0, hf, 2hf, \dots$ だけ」と考えて黒体放射を説明したことを見ました。$\hbar\omega = hf$ なので、量子力学の答え $(n + \frac12)hf$ は、プランクの段を全部 $\frac12 hf$ だけ持ち上げたものです。段の間隔 $hf$ は同じなので、光の吸収や放出（段から段へ移るときの差だけが効く）は、プランクの考えのまま成り立ちます。黒体放射も同じで、プランクの式には $\frac12 hf$ が入っていませんが、それで構いません。$\frac12 hf$ を入れると、振動の平均のエネルギーは $\frac12 hf$ だけ増えますが、この分は温度によらず、いちばん下の状態でも残るエネルギー（ゼロ点エネルギー）なので、熱として光に変わって出てくることはないからです。温度で変わる部分（熱で上の段に上がっている分）は、プランクの式そのままです。

### ゼロ点振動が目に見える例：液体のままのヘリウム

ヘリウム（ふつうのヘリウム4）は、ふつうの圧力（1 気圧）では、絶対零度近くまで冷やしても固体になりません（固体にするには 25 気圧ほどの圧力が要ります）。ほかの物質は、どれも冷やせば固体になります。ヘリウムの原子は軽く、原子どうしが引き合う力がとても弱いので、決まった位置に並ぼうとしても、ゼロ点振動が大きすぎて並んでいられないのです（並ぶ位置のまわりの井戸を、ばねと考えると分かりやすい）。

### やってみよう

上のグラフのセルで、`PE = 0.5 * hw * s_list**2 / ell**2` を、$\hbar\omega = 0.2$ eV のときの式 `PE = 0.5 * 0.2 * s_list**2 / (2 * C_e / 0.2)` に書きかえると（$\ell^2 = 2C/(\hbar\omega)$ を使いました）、合計がいちばん低くなる幅とエネルギーはどう変わりますか（灰色の線は 0.1 eV のときのままです）。$\hbar\omega$ が2倍になると、幅は $1/\sqrt2$ 倍、エネルギーは2倍になるはずです。

## 形を保って往復する波束（コヒーレント状態）

第7回では、力を受けない電子の波束は時間とともに広がっていくことを見ました。ばねの中ではどうでしょうか。いちばん下の状態 $\varphi_0$ をそのまま横に $x_0$ だけずらしたガウス関数

$$
\psi(x, 0) = \varphi_0(x - x_0)
$$

から始めます。これはもう定常状態ではありません。第4回で見たように、定常状態の重ね合わせ $\psi(x, t) = \sum_n c_n\,\varphi_n(x)\,e^{-iE_nt/\hbar}$ で時間の変化を計算できます。係数 $c_n$ は、$\psi(x, 0)$ に $\varphi_n$ を掛けて積分すれば求まります（$c_n = \int\varphi_n(x)\psi(x, 0)\,dx$。定常状態どうしは直交しているので、こう求まる、という結果を使います。第13回「状態をベクトルで表す（重ね合わせと測定）」でくわしく扱います）。差分法の $\varphi_n$ と $E_n$ を 40 個使います。

```python
x0 = 3.0                                               # はじめにずらす距離 [nm]
psi_start = phi_formula(0, x - x0)                     # φ0 をずらしたもの
c_n = trapezoid(phi_num * psi_start[:, None], x, axis=0)    # c_n = ∫ φ_n ψ dx
print(f"|c_n|² の合計 = {np.sum(c_n**2):.8f}（40 個の状態で表せている割合）")
print("|c_n|² の大きいもの：", ", ".join(f"n={n}: {c_n[n]**2:.3f}" for n in np.argsort(-c_n**2)[:5]))

def psi_at(t, coef=c_n):
    """時刻 t [fs] の波動関数（定常状態の重ね合わせ）"""
    return phi_num @ (coef * np.exp(-1j * E_num * t / hbar_eVfs))

def mean_std(x, rho):
    """確率密度 rho の平均と標準偏差"""
    mx = trapezoid(x * rho, x)
    return mx, np.sqrt(trapezoid((x - mx)**2 * rho, x))

print(" t [fs]   <x> [nm]   古典 x0 cos ωt   幅 σx [nm]")
for t in np.linspace(0, period, 9):
    xm, xs_ = mean_std(x, np.abs(psi_at(t))**2)
    print(f"{t:6.2f}   {xm:+8.4f}   {x0 * np.cos(omega * t):+8.4f}       {xs_:.4f}")
print(f"φ0 の幅 ℓ/√2 = {ell / np.sqrt(2):.4f} nm")
```

$|c_n|^2$ の合計はほぼ 1 で、40 個の状態で十分に表せています。中心 $\langle x\rangle$ は古典のおもりと同じ $x_0\cos\omega t$ で往復し、幅 $\sigma_x$ は $\ell/\sqrt2 \approx 0.617$ nm のまま、まったく変わりません。アニメーションで見ます。

```python
frames_t = np.linspace(0, 2 * period, 81)              # 2周期分
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.plot(x, V_ho(x) * 5, color="gray", lw=1, label=r"位置エネルギー（形だけ）")
line, = ax.plot([], [], lw=2, label=r"$|\psi|^2$")
dot, = ax.plot([], [], "ro", ms=8, label="古典のおもり")
ax.set_xlim(-6, 6)
ax.set_ylim(0, 0.8)
ax.set_xlabel("位置 x [nm]")
ax.set_ylabel(r"$|\psi|^2$ [1/nm]")
ax.legend(loc="upper left", fontsize=9)
ax.grid(True)
title = ax.set_title("")

def update(i):
    t = frames_t[i]
    line.set_data(x, np.abs(psi_at(t))**2)
    dot.set_data([x0 * np.cos(omega * t)], [0.02])
    title.set_text(f"t = {t:5.1f} fs（周期 {period:.1f} fs）")
    return line, dot, title

anim = animation.FuncAnimation(fig, update, frames=len(frames_t), interval=80)
plt.close(fig)               # 静止画が重ねて出ないように閉じる
HTML(anim.to_jshtml())
```

山は形を少しも変えずに、古典のおもり（赤い点）とそろって左右に往復します。このような状態を **コヒーレント状態** といいます。1926 年に、シュレーディンガーが、調和振動子では波束が広がらずに古典の振動のとおり動くことを示しました。レーザーの光の状態は、このコヒーレント状態に近いものとして説明されます（光の振動も調和振動子だからです）。

なぜ広がらないのでしょうか。エネルギーがちょうど等間隔 $E_n = (n + \frac12)\hbar\omega$ なので、周期 $2\pi/\omega$ がたつと、どの成分の $e^{-iE_nt/\hbar}$ も同じ $e^{-2\pi i(n + 1/2)} = -1$ になります。全体に $-1$ が掛かるだけなので、$|\psi|^2$ は元の形に戻ります。そのため、何周しても形が崩れません。箱のように間隔がそろっていないと、成分の位相がずれていき、波束は崩れていきます（箱では、ずっと長い時間 $T_{\text{rev}}$ がたつと、また元の形に戻ります。第7回「波の固まりが動き、広がる」の最後の「量子リバイバル」）。

### 幅の違うガウス関数では

はじめの幅を $\ell/\sqrt2$ ではなく、その2倍にして同じことをすると、どうなるでしょうか。

```python
sig_wide = 2 * ell / np.sqrt(2)                        # φ0 の2倍の幅 [nm]
psi_wide = (2 * np.pi * sig_wide**2)**(-0.25) * np.exp(-(x - x0)**2 / (4 * sig_wide**2))
c_wide = trapezoid(phi_num * psi_wide[:, None], x, axis=0)
print(f"|c_n|² の合計 = {np.sum(c_wide**2):.8f}")

t_list = np.linspace(0, 2 * period, 200)
sig_coh = [mean_std(x, np.abs(psi_at(t))**2)[1] for t in t_list]
sig_w = [mean_std(x, np.abs(psi_at(t, c_wide))**2)[1] for t in t_list]
plt.figure(figsize=(8, 4))
plt.plot(t_list, sig_coh, lw=2, label=r"はじめの幅 $\ell/\sqrt{2}$（コヒーレント状態）")
plt.plot(t_list, sig_w, lw=2, label=r"はじめの幅 $2\ell/\sqrt{2}$")
plt.xlabel("時刻 t [fs]")
plt.ylabel(r"幅 $\sigma_x$ [nm]")
plt.title("ばねの中のガウス波束の幅")
plt.legend(loc="upper right", fontsize=9)
plt.ylim(0, 1.6)
plt.grid(True)
plt.show()
print(f"幅の広い波束：最大 {max(sig_w):.3f} nm、最小 {min(sig_w):.3f} nm")
```

幅を広くして始めた波束は、中心は同じように往復しますが、幅が 1.23 nm と 0.31 nm の間を、半周期ごとに行ったり来たりします（呼吸するように）。それでも、周期 $2\pi/\omega$ ごとに必ず元の形に戻り、どこまでも広がっていくことはありません。比べると、同じ幅 0.617 nm の電子の波束は、力がないと、1周期（約 41 fs）の間に幅が6倍ほどにも広がってしまいます（第7回の $\sigma_0\sqrt{1 + (t/\tau)^2}$、$\tau = 2m\sigma_0^2/\hbar \approx 6.6$ fs から）。

なお、調和振動子には、エネルギーを $\hbar\omega$ ずつ上げ下げする **はしご演算子** という道具があり、それを使うと、微分方程式を解かずに式だけで $E_n$ と $\varphi_n$ が求まります。コヒーレント状態も、この道具を使うと見通しよく扱えます。演算子の考え方を第11回「測れる量と演算子、期待値」から学んだ後で、量子力学の教科書などで勉強してみてください。

### やってみよう

`x0` を 1.5 nm や 5 nm に変えて、上の2つのセルを動かしてみましょう。$|c_n|^2$ の大きい $n$ はどう変わりますか（ずらす距離が大きいほど、高い段の成分が要ります）。

## 実例：分子の振動と赤外線

### 波数（カイザー）から $\hbar\omega$ とばね定数を出す

分子の振動の吸収は、ふつう波長ではなく **波数** $\tilde\nu = 1/\lambda$ で、cm$^{-1}$（1 cm の中に波がいくつ入るか。「カイザー」と読むこともあります）の単位で表されます。光子のエネルギーは $hc\tilde\nu$ に比例するので、エネルギーの代わりに使いやすいのです。

調和振動子では、吸収される光子のエネルギーは段の間隔 $\hbar\omega$ です（調和振動子では、光で $n$ が1つずつしか変わらない、という結果だけ使います）。測られている吸収の中心の波数は、HCl（水素1 と塩素35 の分子）で 2886 cm$^{-1}$、CO（炭素12 と酸素16）で 2143 cm$^{-1}$ です（分光学の表のよく知られた値。実際の吸収は、分子の回転のために細かい線に分かれていて、これはその中心です）。ここから

- $\hbar\omega = hc\tilde\nu$（光子のエネルギー）
- 吸う赤外線の波長 $\lambda = 1/\tilde\nu$
- ばね定数 $k = \mu\omega^2$（換算質量 $\mu$）
- ゼロ点振動の幅 $\ell/\sqrt2 = \sqrt{\hbar/(2\mu\omega)}$

を求めます。

```python
m_C12, m_O16 = 12.0 * u, 15.99491462 * u            # 原子の質量 [kg]
molecules = {"HCl": (m_H, m_Cl35, 2886.0),        # （原子1 の質量、原子2 の質量、吸収の中心の波数 [1/cm]）
             "CO": (m_C12, m_O16, 2143.0)}
bond = {"HCl": 0.1275, "CO": 0.1128}              # 結合の長さ（つりあいの距離）[nm]、よく知られた値

for name, (m1, m2, nu_cm) in molecules.items():
    mu = m1 * m2 / (m1 + m2)                      # 換算質量 [kg]
    E_ph = h * c * nu_cm * 100                    # ħω = hcν̃ [J]（1/cm → 1/m で 100 倍）
    w_mol = E_ph / hbar                           # 角振動数 [1/s]
    k_mol = mu * w_mol**2                         # ばね定数 [N/m]
    width = np.sqrt(hbar / (2 * mu * w_mol))      # ゼロ点振動の幅 [m]
    print(f"{name}: μ = {mu / u:.4f} u、ħω = {E_ph / e:.4f} eV、波長 {1e4 / nu_cm:.2f} µm、"
          f"振動数 {w_mol / (2 * np.pi):.3e} Hz")
    print(f"     ばね定数 {k_mol:.0f} N/m、ゼロ点振動の幅 {width / nm * 1000:.2f} pm"
          f"（結合の長さ {bond[name] * 1000:.1f} pm の {width / nm / bond[name] * 100:.1f} %）")
```

HCl の $\hbar\omega$ は約 0.36 eV、吸う赤外線の波長は 3.47 µm、振動数は毎秒 $8.7 \times 10^{13}$ 回です。ばね定数は HCl で約 480 N/m、CO で約 1850 N/m です。CO は C と O が三重結合（3組の電子でつながる）でつながっているので、ばねがとても固いのです。ゼロ点振動の幅は HCl で約 7.7 pm、CO で約 3.4 pm（1 pm は $10^{-12}$ m）で、結合の長さの 6 % と 3 % ほどです。原子は、いちばん低い状態でも、これくらい揺れています。

### 室温では、ほとんどの分子がいちばん下の段にいる

温度 $T$ では、エネルギーが $\Delta E$ だけ高い状態にいる分子の数は、低い状態の $e^{-\Delta E/k_BT}$ 倍です（第2回で使ったボルツマン因子）。室温（300 K）の $k_BT$ と比べます。

```python
T_room = 300.0                                    # 室温 [K]
kT = k_B * T_room / e                             # [eV]
print(f"室温の k_B T = {kT:.4f} eV")
for name, (m1, m2, nu_cm) in molecules.items():
    dE = h * c * nu_cm * 100 / e
    print(f"{name}: ħω / k_B T = {dE / kT:.1f}、n = 1 にいる分子は n = 0 の {np.exp(-dE / kT):.1e} 倍")
```

$\hbar\omega$ は $k_BT \approx 0.026$ eV の 10 倍以上あるので、$n = 1$ にいる分子は HCl で 100 万個に1個ほど、CO でも数万個に1個ほどです。室温の分子は、ほとんど全部がゼロ点振動だけをしていて、赤外線を吸って $n = 0 \to 1$ に上がります。

### 温室効果の入り口

地球の表面（平均で約 288 K、15 ℃）も、黒体に近い物として赤外線を出しています。第2回のウィーンの変位則 $\lambda_{\max}T = b$ で山の波長を求め、二酸化炭素 CO$_2$ の吸収と並べます。CO$_2$ はまっすぐな O=C=O の分子で、振動の仕方がいくつかあります。そのうち、まっすぐな形が折れ曲がる振動（**変角振動** ともいいます）の吸収が 667 cm$^{-1}$（約 15 µm）にあり、これが温室効果でいちばん効いている振動です。ほかに、片方の O が近づくときにもう片方が離れる伸び縮みの振動の吸収が 2349 cm$^{-1}$（約 4.3 µm）にあります（どちらも分光学の表のよく知られた値）。

```python
T_earth = 288.0                                   # 地球の表面の平均の温度の目安 [K]
lam = np.linspace(2, 40, 600) * 1e-6              # 波長 [m]
B = 2 * h * c**2 / lam**5 / np.expm1(h * c / (lam * k_B * T_earth))   # プランクの式（波長あたり）
lam_peak = const.Wien / T_earth                   # ウィーンの変位則 [m]
print(f"288 K の山の波長 = {lam_peak * 1e6:.1f} µm")

nu_bend, nu_asym = 667.0, 2349.0                  # CO2 の振動の吸収の波数 [1/cm]
for label, nu_cm in [("CO2 の折れ曲がる振動", nu_bend), ("CO2 の伸び縮みの振動", nu_asym)]:
    print(f"{label}: {1e4 / nu_cm:.2f} µm、ħω = {h * c * nu_cm * 100 / e:.4f} eV")

# 波長 13〜17 µm の範囲に、地表から出る赤外線の何割が入っているか
lam_all = np.linspace(1, 1000, 200000) * 1e-6
B_all = 2 * h * c**2 / lam_all**5 / np.expm1(h * c / (lam_all * k_B * T_earth))
band = (lam_all > 13e-6) & (lam_all < 17e-6)
print(f"13〜17 µm に入る割合 = {trapezoid(B_all[band], lam_all[band]) / trapezoid(B_all, lam_all) * 100:.0f} %")

plt.figure(figsize=(9, 4.5))
plt.plot(lam * 1e6, B * 1e-6, lw=2, label="288 K の黒体の光")
plt.axvline(1e4 / nu_bend, color="C3", lw=2, label=r"CO$_2$：折れ曲がる振動（667 cm$^{-1}$）")
plt.axvline(1e4 / nu_asym, color="C2", lw=2, ls="--", label=r"CO$_2$：伸び縮み（2349 cm$^{-1}$）")
plt.xlabel(r"波長 [$\mu$m]")
plt.ylabel(r"明るさ [W/(m$^2$·sr·$\mu$m)]")
plt.title("地表から出る赤外線と、CO$_2$ が吸う波長")
plt.legend(loc="upper right", fontsize=9)
plt.grid(True)
plt.show()
```

地表から出る赤外線の山は約 10 µm で、CO$_2$ の折れ曲がる振動の吸収（15 µm）はそのすぐ近くにあります。13〜17 µm の範囲だけで、地表から出る赤外線の 2 割ほどになります。大気の CO$_2$ はこの赤外線を吸い、また四方へ出し直すので、宇宙へ逃げる熱の流れが変わります。これが温室効果の入り口です（大気の高さによる温度の違いなどが絡む、温室効果の全体のしくみは、この教材の範囲を超えます）。一方、4.3 µm は山から遠く、地表から出る赤外線の量が少ないので、温室効果への効き方は小さくなります。

大気の 99 % を占める窒素 N$_2$ と酸素 O$_2$ は、この範囲の赤外線をほとんど吸いません。同じ原子が2つつながった分子は、伸び縮みしても電気の偏りが生まれないので、光の電場に押されて振動を始めることができないからです（結果だけ）。CO$_2$ は、まっすぐで止まっているときは偏りがありませんが、折れ曲がったり、片方の O が近づきもう片方が離れる伸び縮みをしたりすると偏りが生まれるので、その2つの振動で赤外線を吸います（両方の O が同時に離れて同時に近づく伸び縮みでは偏りが生まれず、この振動は赤外線を吸いません）。水蒸気 H$_2$O も、いろいろな波長の赤外線を吸う、大きな温室効果のガスです。

### 実際の分子は、調和振動子からずれる（非調和性）

調和振動子では、段の間隔はどこでも同じでした。しかし、最初に描いたモースの位置エネルギーのように、実際の結合は引き伸ばすと切れるので、底から離れると放物線より低く、平らになっていきます。すると、上の段ほど間隔がせまくなるはずです。HCl では、$n = 0 \to 2$ の吸収（**倍音** と呼ばれる、弱い吸収）が 5668 cm$^{-1}$ に測られていて、$2 \times 2886 = 5772$ cm$^{-1}$ より 100 cm$^{-1}$ ほど小さくなっています（調和振動子のままなら、$n$ が2つ変わる吸収は起きません。弱いながら見えること自体も、ずれの表れです。位置エネルギーが放物線からずれていることに加えて、分子の電気の偏りが伸びにぴったり比例しないことも効いています）。

最初のセルのモースの位置エネルギー（この2つの測定に合うように決めたもの）を、差分法で解いてみます。比べるのは、底の曲がり具合だけ合わせた調和振動子（$k = V''(r_e)$）です。

```python
C_HCl = hbar**2 / (2 * mu_HCl) / e / nm**2        # ħ²/(2μ) [eV·nm²]
dr = 0.0002                                       # 点の間隔 [nm]
r_grid = np.arange(0.07, 0.50, dr)
E_morse, _ = solve_levels(r_grid, V_morse(r_grid), 8, C=C_HCl)
E_harm, _ = solve_levels(r_grid, 0.5 * k_HCl * (r_grid - r_e)**2, 8, C=C_HCl)

to_cm = e / (h * c * 100)                         # eV → 1/cm
print(f"ħ²/(2μ) = {C_HCl:.3e} eV·nm²")
print(" 遷移       モース [1/cm]   ばね [1/cm]   測定 [1/cm]")
print(f" 0 → 1      {(E_morse[1] - E_morse[0]) * to_cm:8.1f}      {(E_harm[1] - E_harm[0]) * to_cm:8.1f}      2886")
print(f" 0 → 2      {(E_morse[2] - E_morse[0]) * to_cm:8.1f}      {(E_harm[2] - E_harm[0]) * to_cm:8.1f}      5668")
print("モースの段の間隔 [1/cm]：", np.round(np.diff(E_morse) * to_cm, 0))
print(f"モースの E0 = {E_morse[0]:.4f} eV、結合を切るのに要るエネルギー D - E0 = {D_HCl - E_morse[0]:.2f} eV")
```

モースの位置エネルギーでは、段の間隔が 2885、2779、2674、… cm$^{-1}$ と、上の段ほど一定の割合でせまくなり、$0 \to 1$ と $0 \to 2$ の吸収は測定とよく合います（合うように定数を決めたので当然ですが、差分法でもその値が出ることが確かめられます）。底の曲がりだけ合わせた調和振動子では、間隔は 2991 cm$^{-1}$ で一定です。

このように、実際の分子の振動は、**底の近くの低い段では調和振動子でよく近似できるが、上の段ほどずれる** ものです。$0 \to 1$ の吸収で決めた $\hbar\omega$ やばね定数（上の計算）は、数 % の精度の目安だと考えてください。なお、ここで決めたモースの形の結合を切るエネルギー（約 5.1 eV）は、実際の HCl の値（約 4.4 eV）より大きめです。モースの形は、底の近くの段を合わせるには便利ですが、結合が切れる近くまで正しく表すわけではありません。

## 例題

### 例題1

塩化水素の水素を、重さが約2倍の重水素（D、質量 2.01410178 u）に置きかえた DCl 分子を考えます。ばね（結合）の強さは、HCl と同じだとします。HCl の吸収 2886 cm$^{-1}$ から、DCl の吸収の波数と波長を予想しましょう。$\omega = \sqrt{k/\mu}$ なので、$k$ が同じなら $\tilde\nu$ は $1/\sqrt\mu$ に比例します。実際の DCl の吸収の中心は 2091 cm$^{-1}$ です。予想とのずれは何 % ですか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。ばね定数が同じで換算質量が変わるとき、振動数の比はどう書けますか。」

### 例題2

日常のばねで量子の効果が見えない理由を、数で確かめましょう。質量 0.1 kg のおもりを、ばね定数 10 N/m のばねにつけ、振幅 1 cm で振動させます。(1) $\hbar\omega$ を J で、(2) 振動のエネルギー $\frac12 kA^2$ を J で、(3) そのエネルギーは何段目 $n$ に当たるか、(4) ゼロ点振動の幅 $\ell/\sqrt2$ を m で、それぞれ求めましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。E = (n + 1/2)ħω から n を求めるには、どう計算すればよいですか。」

### 例題3

CO$_2$ の折れ曲がる振動（667 cm$^{-1}$）について、地表の温度 288 K と、上空の寒い所の温度 220 K で、$n = 1$ にいる分子が $n = 0$ の何倍かを求めましょう。HCl（2886 cm$^{-1}$、288 K）とも比べ、なぜ大きく違うのかを $\hbar\omega$ と $k_BT$ の大小で説明しましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。波数 667 cm⁻¹ の光子のエネルギーを eV で出すには、h・c・波数をどう組み合わせればよいですか。1/cm を 1/m に直すのを忘れていないかも気になります。」

### 例題4

ばねの左半分を、限りなく高い壁にした「半分の調和振動子」を考えます（$x < 0$ では $V = \infty$、$x > 0$ では $V = \frac12 m\omega^2x^2$）。本文の電子（$\hbar\omega = 0.1$ eV）で、差分法でいちばん下から5つのエネルギーを求め、$\hbar\omega$ で割った値を見ましょう。ふつうの調和振動子のエネルギー $(n + \frac12)\hbar\omega$ のうち、どれが残っていますか。その理由を、$x = 0$ での $\varphi$ の値と、波動関数の対称性から説明しましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。x = 0 に限りなく高い壁があるとき、波動関数はそこでどんな値でなければなりませんか。ふつうの調和振動子の波動関数で、その条件を満たすのはどれですか。」

## この回のポイント

- 位置エネルギー $\frac12 m\omega^2x^2$ の中の粒子のエネルギーは $E_n = (n + \frac12)\hbar\omega$（$n = 0, 1, 2, \dots$）で、間隔はどこでも $\hbar\omega$。いちばん下の状態はガウス関数で、幅の目安は $\ell = \sqrt{\hbar/(m\omega)}$。$n$ 番目の状態は節が $n$ 個で、古典で行けない所にも少ししみ出す。$n$ が大きいと、ならした確率分布は古典の振動（端に長くいる）に近づく
- いちばん下でも $\frac12\hbar\omega$ が残る（ゼロ点振動）のは、狭く閉じこめると運動エネルギーが上がり、広げると位置エネルギーが上がる兼ね合いのため。エネルギーが等間隔なので、$\varphi_0$ をずらした波束は形を保って古典と同じように往復する（コヒーレント状態）
- 分子の結合は底の近くではばねとみなせ、吸う赤外線の波数から $\hbar\omega = hc\tilde\nu$ やばね定数が求まる（HCl 2886 cm$^{-1}$、CO 2143 cm$^{-1}$、温室効果の CO$_2$ の折れ曲がる振動 667 cm$^{-1}$）。実際の結合は上の段ほど間隔がせまくなる（非調和性）

## 解答

### 例題1の解答

```python
m_D = 2.01410178 * u
mu_H = m_H * m_Cl35 / (m_H + m_Cl35)
mu_D = m_D * m_Cl35 / (m_D + m_Cl35)
nu_DCl = 2886.0 * np.sqrt(mu_H / mu_D)
print(f"換算質量：HCl {mu_H / u:.4f} u、DCl {mu_D / u:.4f} u（比 {mu_D / mu_H:.3f}）")
print(f"予想 {nu_DCl:.0f} 1/cm（波長 {1e4 / nu_DCl:.2f} µm）、実際 2091 1/cm、ずれ {(nu_DCl - 2091) / 2091 * 100:+.1f} %")
```

換算質量は約 1.94 倍になり、波数は $1/\sqrt{1.94} \approx 0.72$ 倍の約 2070 cm$^{-1}$（波長 4.83 µm）と予想されます。実際の 2091 cm$^{-1}$ より 1 % ほど小さめです。ずれの主な原因は、本文の最後で見た非調和性です。2886 cm$^{-1}$ は、底の曲がりで決まる値（約 2991 cm$^{-1}$）から非調和性の分だけ下がった値で、その下がり方は換算質量が大きいほど小さくなります（重いと揺れが小さく、底の近くにいるため）。底の曲がりの値 2991 cm$^{-1}$ に $0.72$ を掛けると約 2145 cm$^{-1}$ で、そこから DCl の下がり方（HCl の約半分の 54 cm$^{-1}$ ほど）を引くと、2091 cm$^{-1}$ にほぼ一致します。同じ原子でも重さの違う「同位体」で吸収の波数が変わることは、分子の中の原子を見分けるのに使われています。

### 例題2の解答

```python
M, k_s, A_amp = 0.1, 10.0, 0.01             # 質量 [kg]、ばね定数 [N/m]、振幅 [m]
w_s = np.sqrt(k_s / M)                        # [1/s]
E_quant = hbar * w_s                          # ħω [J]
E_osc = 0.5 * k_s * A_amp**2                  # 振動のエネルギー [J]
n_level = E_osc / E_quant - 0.5
width0 = np.sqrt(hbar / (2 * M * w_s))
print(f"ω = {w_s:.1f} /s、ħω = {E_quant:.2e} J、振動のエネルギー = {E_osc:.1e} J")
print(f"n ≈ {n_level:.1e}、ゼロ点振動の幅 = {width0:.1e} m")
```

$\omega = 10$ /s、$\hbar\omega \approx 1.05 \times 10^{-33}$ J に対して、振動のエネルギーは $5 \times 10^{-4}$ J で、$n$ は約 $5 \times 10^{29}$ にもなります。段の間隔は振動のエネルギーの $10^{-30}$ ほどしかないので、エネルギーは連続に見えます。ゼロ点振動の幅は約 $7 \times 10^{-18}$ m で、原子核（$10^{-15}$ m ほど）よりずっと小さく、見えるはずがありません。本文の $n = 30$ の図のように、$n$ がこれほど大きいと、確率分布も古典の振動と区別がつきません。

### 例題3の解答

```python
def ratio_n1(nu_cm, T):
    """波数 nu_cm [1/cm] の振動で、温度 T [K] のとき n=1 にいる分子が n=0 の何倍か"""
    dE = h * c * nu_cm * 100            # ħω [J]
    return np.exp(-dE / (k_B * T))

for label, nu_cm, T in [("CO2 折れ曲がり", 667.0, 288.0), ("CO2 折れ曲がり", 667.0, 220.0), ("HCl", 2886.0, 288.0)]:
    dE_eV = h * c * nu_cm * 100 / e
    kT_eV = k_B * T / e
    print(f"{label:10s} {T:.0f} K：ħω = {dE_eV:.4f} eV、k_B T = {kT_eV:.4f} eV、"
          f"ħω/k_BT = {dE_eV / kT_eV:.2f}、比 = {ratio_n1(nu_cm, T):.2e}")
```

CO$_2$ の折れ曲がる振動の $\hbar\omega$ は約 0.083 eV で、288 K の $k_BT \approx 0.025$ eV の約 3.3 倍しかありません。そのため、288 K では $n = 1$ にいる分子が $n = 0$ の約 3.6 %、220 K でも約 1.3 % あります（実は、この振動は折れ曲がる向きが2通りあるので、$n = 1$ の状態は2つあり、その分を合わせるとこの2倍になります）。HCl では $\hbar\omega/k_BT \approx 14$ で、$5 \times 10^{-7}$ 倍ほどにすぎません。$\hbar\omega$ が $k_BT$ と同じくらいだと、熱で上の段に上がっている分子もそれなりにいる、ということです。CO$_2$ の振動のエネルギーが地表の熱の $k_BT$ に近いことは、地表から出る赤外線（光子のエネルギーも $k_BT$ の数倍ほど）とよく合うことと、同じことの言いかえです。

### 例題4の解答

```python
x_half = np.arange(dx, 12 - dx / 2, dx)       # 0 nm（壁）の内側から 12 nm まで
E_half, phi_half = solve_levels(x_half, V_ho(x_half), 5)
print("半分の調和振動子の E/ħω：", np.round(E_half / hw, 4))
print("ふつうの調和振動子の E/ħω：", np.round(E_num[:10] / hw, 4))
```

半分の調和振動子のエネルギーは $1.5, 3.5, 5.5, 7.5, 9.5$（$\hbar\omega$ を単位として）で、ふつうの調和振動子の $n = 1, 3, 5, 7, 9$、つまり $n$ が奇数のものだけが残ります。壁のある $x = 0$ では $\varphi = 0$ でなければなりません。$x > 0$ では位置エネルギーはふつうの調和振動子と同じなので、ふつうの調和振動子の解のうち $x = 0$ で 0 になるものが、そのまま解になります。$n$ が奇数の状態は反対称（$\varphi(-x) = -\varphi(x)$）なので $\varphi(0) = 0$ を満たし、$n$ が偶数の状態は左右対称で $\varphi(0) \ne 0$ なので満たしません。いちばん下の段は $\frac32\hbar\omega$ に上がり、間隔は $2\hbar\omega$ になります。

次の回：第11回「測れる量と演算子、期待値」
