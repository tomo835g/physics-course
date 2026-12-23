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

# 教材7「量子力学」第1部 第15回　通してやってみる

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/7_quantum/part1/15_project.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

**この回でできるようになること**

- 1つの題材（真ん中に山のある「2つの谷の井戸」に入れた電子）について、エネルギーの段と波動関数（第8回）、見つかる確率・期待値・ばらつき（第5回・第11回・第14回）、行列と測定（第12回・第13回）、時間の変化（第7回・第8回）、トンネル効果（第9回）を順に使い、最後まで数で答えられる
- 各段で、刻みや計算の範囲を変える、別のやり方（固有状態での展開と、クランク・ニコルソン法）で比べる、単位と極端な場合を見る、の3つで答えを確かめられる
- 第1部で学んだ量子力学の決まり（状態・確率・測定・時間の変化）が、この題材のどこに出てきたかを、自分のことばでまとめられる

**先に済ませておく回**：この教材の第1回から第14回までのすべて。特に、第8回「シュレーディンガー方程式をコンピュータで解く」（差分法とクランク・ニコルソン法）、第9回「壁をすり抜ける（トンネル効果）」、第10回「量子の振動（調和振動子）：エネルギーが等間隔に並ぶ」、第12回「数学：行列と固有値を急ぎ足で」（2つの井戸の 2×2 の模型）、第13回「状態をベクトルで表す（重ね合わせと測定）」（ボルンの規則）、第14回「位置と運動量は同時に決まらない（不確定性関係）」を使います。式とコードは、この回でもう一度書きます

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
from scipy.integrate import trapezoid             # 数値積分（台形の和）
from scipy.linalg import eigh_tridiagonal         # 三重対角行列の固有値と固有ベクトルを求める関数
from scipy import sparse                          # 0 の多い行列（疎行列）を扱う道具
from scipy.sparse.linalg import splu              # その行列で連立一次方程式を速く解く道具
import time

# 物理定数は scipy.constants の値（CODATA という国際的にまとめられた値）を使う
hbar = const.hbar    # ディラック定数 ħ [J·s]
h = const.h          # プランク定数 h [J·s]
e = const.e          # 電気素量 [C]（1 eV = e ジュール）
m_e = const.m_e      # 電子の質量 [kg]
nm, fs = 1e-9, 1e-15 # 1 nm [m]、1 fs（フェムト秒）[s]

# 第8回と同じく、長さは nm、エネルギーは eV、時間は fs で測る
C_e = hbar**2 / (2 * m_e) / e / nm**2   # ħ²/(2m_e) [eV·nm²]
hbar_eVfs = hbar / e / fs               # ħ [eV·fs]
h_eVfs = h / e / fs                     # h [eV·fs]
np.set_printoptions(precision=4, suppress=True)
print(f"ħ²/(2m_e) = {C_e:.6f} eV·nm²、ħ = {hbar_eVfs:.6f} eV·fs、h = {h_eVfs:.6f} eV·fs")
```

## この回で作るもの

この回は、第1部の最後の回です。これまでは、1回に1つの道具を練習しました。この回では、**1つの題材を、最初から最後まで通して** 調べます。新しい物理は出てきません。第4回から第14回までの道具を、順番に使います。

題材は、真ん中に山があり、その左右に谷がある井戸です（**二重井戸** と呼ばれます）。

$$
V(x) = V_b\left(\frac{x^2}{d^2} - 1\right)^2
$$

$x = \pm d$ で $V = 0$ の谷の底になり、$x = 0$ で高さ $V_b$ の山になります。この回では、山の高さ $V_b = 1$ eV、谷の位置 $d = 1$ nm とし、そこに電子を1個入れます。**これは説明のための模型で、特定の物質の値ではありません。** ただ、同じ形は、第12回「数学：行列と固有値を急ぎ足で」の実例のアンモニア分子（窒素が3つの水素の面の上か下か）や、半導体の量子井戸を2つ並べたもの（この回の実例）など、いろいろな所に出てきます。第12回では四角い井戸を2つ並べましたが、この回では、なめらかな形で、底の近くがばね（第10回）になっているものを選びました。

問いは、次のとおりです。

> (1) 電子のエネルギーは、どんな値をとるか。古典のばねの近似と比べるとどうか。(2) いちばん下の状態で、電子はどこに見つかるか。位置と運動量のばらつきはどれくらいか。(3) 「左の谷にいる」状態のエネルギーを測ると、何がどの確率で出るか。(4) 電子を左の谷に置くと、その後どう動くか。(5) 左右を行き来する速さは、何で決まるか。

進め方は、次の順です。

| 手順 | 使う道具 | 使う回 |
| --- | --- | --- |
| 井戸の形を見る | 底の近くをばねで近づける | 第10回「量子の振動（調和振動子）：エネルギーが等間隔に並ぶ」 |
| エネルギーと波動関数を求める | 差分法と固有値、刻みの比較 | 第8回「シュレーディンガー方程式をコンピュータで解く」、第6回「箱に閉じこめた粒子」 |
| どこに見つかるか | 確率、期待値、$\Delta x\,\Delta p$ | 第5回「波動関数と確率（数学：確率の平均とばらつき）」、第11回「測れる量と演算子、期待値」、第14回「位置と運動量は同時に決まらない（不確定性関係）」 |
| 2つの状態で言い直し、測る | 2×2 の行列、ボルンの規則、乱数で測定をまねる | 第12回「数学：行列と固有値を急ぎ足で」、第13回「状態をベクトルで表す（重ね合わせと測定）」 |
| 左に置いた電子の動き | 定常状態の重ね合わせ、波束、クランク・ニコルソン法 | 第4回「シュレーディンガー方程式」、第7回「波の固まりが動き、広がる」、第8回 |
| 行き来の速さを決めるもの | 壁の中で減る速さ $\kappa$、四角くない壁の目安 | 第9回「壁をすり抜ける（トンネル効果）」 |

## 井戸の形を見る：底の近くはばね

まず、井戸の形を描きます。谷の底 $x = \pm d$ の近くでは、第10回「量子の振動（調和振動子）：エネルギーが等間隔に並ぶ」で見たように、どんな位置エネルギーもばねで近づけられます。ばね定数は底での2階微分 $k = V''(\pm d)$ です。SymPy で求めます。

```python
xs, Vbs, ds = sp.symbols("x V_b d", positive=True)
V_sym = Vbs * (xs**2 / ds**2 - 1)**2
k_sym = sp.simplify(sp.diff(V_sym, xs, 2).subs(xs, ds))
print("谷の底での V'' =", k_sym)
print("x = 0 での V   =", V_sym.subs(xs, 0))
```

$k = 8V_b/d^2$ です。ばねの角振動数は $\omega = \sqrt{k/m}$ なので、

$$
\hbar\omega = \hbar\sqrt{\frac{8V_b}{m d^2}} = \frac{\sqrt{16\,V_b\,C}}{d} = \frac{4\sqrt{V_b\,C}}{d}, \qquad C = \frac{\hbar^2}{2m}
$$

です（$\hbar^2/m = 2C$ を使いました）。単位を確かめると、$V_bC$ は eV × eV·nm² なので、平方根は eV·nm、$d$（nm）で割ると eV で、エネルギーになっています。第10回の結果から、ばねの近似では、各谷のエネルギーは $(n + \frac12)\hbar\omega$、いちばん下の状態はガウス関数で、広がりの目安は $\ell = \sqrt{\hbar/(m\omega)} = \sqrt{2C/(\hbar\omega)}$ です。

```python
V_b, d = 1.0, 1.0                        # 山の高さ [eV]、谷の位置 ±d [nm]

def V_double(x, V_b=V_b, d=d):
    """二重井戸の位置エネルギー [eV]、x は位置 [nm]"""
    return V_b * (x**2 / d**2 - 1)**2

hw = 4 * np.sqrt(V_b * C_e) / d          # 谷の底のばねの ħω [eV]
ell = np.sqrt(2 * C_e / hw)              # ばねのいちばん下の状態の広がり ℓ [nm]
print(f"ħω = {hw:.4f} eV、 ħω/2 = {hw / 2:.4f} eV、 3ħω/2 = {1.5 * hw:.4f} eV、 ℓ = {ell:.4f} nm")

xp = np.linspace(-2.2, 2.2, 500)
plt.figure(figsize=(8, 4.5))
plt.plot(xp, V_double(xp), "k", lw=2, label="二重井戸 $V(x)$")
for x_min in [-d, d]:
    plt.plot(xp, 0.5 * 8 * V_b / d**2 * (xp - x_min)**2, "--", color="tab:blue", lw=1.2)
plt.plot([], [], "--", color="tab:blue", label="谷の底に合わせた放物線（ばね）")
for n in range(2):
    plt.axhline((n + 0.5) * hw, color="tab:red", lw=0.8, ls=":")
plt.text(1.75, 0.5 * hw + 0.03, r"$\frac{1}{2}\hbar\omega$", color="tab:red")
plt.text(1.75, 1.5 * hw + 0.03, r"$\frac{3}{2}\hbar\omega$", color="tab:red")
plt.ylim(0, 2.0)
plt.xlabel("位置 x [nm]")
plt.ylabel("エネルギー [eV]")
plt.title(f"二重井戸（山の高さ {V_b} eV、谷の位置 ±{d} nm）")
plt.legend(loc="upper center")
plt.grid(True)
plt.show()
```

$\hbar\omega \approx 0.78$ eV で、ばねの近似の $\frac12\hbar\omega \approx 0.39$ eV は山の高さ 1 eV より低く、$\frac32\hbar\omega \approx 1.17$ eV は山より高くなります。谷の底のすぐ近くでは、放物線と二重井戸はほぼ重なります。底から離れると、谷の外側（$|x| > d$）では二重井戸のほうが放物線より急に高くなり、内側（山の側）では二重井戸のほうが低く、山の高さ 1 eV で頭打ちになります。

古典の粒子なら、エネルギーが山の高さ $V_b$ より低いと、山を越えられず、置いた側の谷でずっと往復します。量子力学の電子はどうなるかを、順に調べます。

## エネルギーの段と波動関数を求める

第8回「シュレーディンガー方程式をコンピュータで解く」の差分法を使います。場所を間隔 $\Delta x$ の点に区切ると、時間を含まない式 $-C\varphi'' + V\varphi = E\varphi$ が、三重対角行列 $H$ の固有値の問題 $H\boldsymbol\varphi = E\boldsymbol\varphi$ になりました。関数は第8回のものと同じです。ただし、固有ベクトルの符号（$-1$ を掛けても固有ベクトル）は、左の谷の少し外側（$x = -1.3$ nm）で正になるようにそろえます。

計算の範囲は $-4$ nm から $4$ nm とし、その外側には限りなく高い壁を置きます（第8回と同じ。$|x| = 4$ nm では $V = 225$ eV もあるので、電子はそこまで届きません。後で範囲を変えて確かめます）。

```python
def solve_levels(x, V, n_states, C=C_e):
    """等間隔の点 x [nm] の上の V [eV] について、小さいほうから n_states 個の
    エネルギー [eV] と、規格化した波動関数 [nm^(-1/2)]（列に並ぶ）を返す（第8回と同じ）。
    x の両端のすぐ外では φ = 0 とする。符号は x = -1.3 nm で正になるようにそろえる"""
    dx = x[1] - x[0]
    diag = 2 * C / dx**2 + V
    off = np.full(len(x) - 1, -C / dx**2)
    E, vecs = eigh_tridiagonal(diag, off, select="i", select_range=(0, n_states - 1))
    vecs = vecs / np.sqrt(dx)
    i_ref = np.argmin(np.abs(x + 1.3))
    sign = np.where(vecs[i_ref] < 0, -1.0, 1.0)
    return E, vecs * sign

dx = 0.005                                 # 点の間隔 [nm]
x = np.arange(-4 + dx, 4 - dx / 2, dx)     # -4 nm と 4 nm の内側の点
Vx = V_double(x)
E, phi = solve_levels(x, Vx, 6)
print(" n   E [eV]     山より      ばねの近似 [eV]")
for n in range(6):
    pair = n // 2                          # 2つずつ組になる（下の説明）
    where = "下" if E[n] < V_b else "上"
    print(f"{n + 1:2d}   {E[n]:.5f}   {where}          {(pair + 0.5) * hw:.4f}")
print(f"いちばん下の組の分かれ幅 E2 - E1 = {(E[1] - E[0]) * 1e3:.3f} meV")
print(f"2番目の組の分かれ幅     E4 - E3 = {(E[3] - E[2]) * 1e3:.1f} meV")
```

```python
fig, ax = plt.subplots(figsize=(9, 6))
ax.plot(x, Vx, "k", lw=2, label="位置エネルギー V(x)")
for n in range(4):
    ax.axhline(E[n], color="gray", lw=0.5, ls="--")
    ax.plot(x, E[n] + 0.12 * phi[:, n], lw=2, label=f"n = {n + 1}（E = {E[n]:.4f} eV）")
ax.set_xlim(-2.5, 2.5)
ax.set_ylim(-0.1, 1.6)
ax.set_xlabel("位置 x [nm]")
ax.set_ylabel("エネルギー [eV]（曲線の縦の大きさは目安）")
ax.set_title("二重井戸の電子：下から4つの状態（波動関数は、エネルギーの高さを 0 として描く）")
ax.legend(loc="upper center", fontsize=9, ncol=2)
ax.grid(True)
plt.show()
```

結果を読みます。

- エネルギーは **2つずつ組** になっています。いちばん下の組は $E_1 \approx 0.3659$ eV と $E_2 \approx 0.3710$ eV で、差はわずか約 5.1 meV です。2番目の組（約 0.93 eV と約 1.06 eV）は差が約 130 meV と大きく、上のほうは山の高さ 1 eV を超えています
- 組の中の2つは、左右の谷のそれぞれに「ばねのいちばん下の状態」がある、と考えたものの組み合わせです。$n = 1$ は左右を **同じ符号** で、$n = 2$ は **逆の符号** で足した形になっています。第12回「数学：行列と固有値を急ぎ足で」で、四角い井戸を2つ並べたときに見たのと同じです
- ばねの近似の $\frac12\hbar\omega \approx 0.390$ eV と比べると、本当の値は 6 % ほど低くなっています。放物線と比べると、二重井戸は谷の内側（山の側）では低く、ゆるやかで、外側では高く、急です。外側が急なことはエネルギーを上げる向きに、内側がゆるやかなことは下げる向きに効きます（波動関数が、ゆるやかな内側へ少し寄って広がれるため）。この形では下げる向きのほうが強く効いて、組の真ん中（$E_1$ と $E_2$ の平均、約 0.368 eV）が $\frac12\hbar\omega$ より 6 % ほど低くなりました（どちらが勝つかは、形によって違います）。$E_1$ は、その真ん中からさらに分かれ幅の半分（約 2.5 meV）だけ下にあります。2番目の組（ばねの近似で $\frac32\hbar\omega \approx 1.17$ eV）では、ずれがもっと大きくなります。底から離れるほど、ばねの近似は悪くなります（第10回の、実際の分子の振動のずれと同じです）
- 第6回「箱に閉じこめた粒子」で見たように、いちばん下の状態には節がなく、上の状態ほど節が1つずつ増えます（$n = 2$ は真ん中に1つ、$n = 3$ と $n = 4$ は2つと3つ）

### 刻みと範囲を変えると

数値の答えは、確かめるまで信用しません。点の間隔 $\Delta x$ を変えて、$E_1$ と分かれ幅 $E_2 - E_1$ がどう変わるかを見ます。第8回で見たように、差分法の誤差は $\Delta x^2$ に比例するはずです。

```python
print("  Δx [nm]   点の数    E1 [eV]        E2 - E1 [meV]    E1 の変化（一つ前の Δx から）")
E1_prev = None
for dx_try in [0.04, 0.02, 0.01, 0.005, 0.0025]:
    x_try = np.arange(-4 + dx_try, 4 - dx_try / 2, dx_try)
    E_try, _ = solve_levels(x_try, V_double(x_try), 2)
    change = "" if E1_prev is None else f"{E_try[0] - E1_prev:+.2e} eV"
    print(f"  {dx_try:6.4f}   {len(x_try):6d}   {E_try[0]:.8f}   {(E_try[1] - E_try[0]) * 1e3:.6f}       {change}")
    E1_prev = E_try[0]

print("\n計算の範囲を変える（Δx = 0.005 nm）")
for x_max in [3.0, 4.0, 5.0]:
    x_try = np.arange(-x_max + dx, x_max - dx / 2, dx)
    E_try, _ = solve_levels(x_try, V_double(x_try), 2)
    print(f"  範囲 ±{x_max} nm：E1 = {E_try[0]:.8f} eV、E2 - E1 = {(E_try[1] - E_try[0]) * 1e3:.6f} meV")
```

$\Delta x$ を半分にするたびに、$E_1$ の変化はおよそ 1/4 になっています（$\Delta x^2$ に比例）。$\Delta x = 0.005$ nm での誤差は、$E_1$ で $10^{-5}$ eV より小さいと見積もれます。5 meV の分かれ幅は、$\Delta x = 0.04$ nm でも 5.088 meV と、ほとんど変わりません。範囲を $\pm3$ nm から $\pm5$ nm に変えても、答えは変わりません。外側の壁は効いていない、ということです。以下では $\Delta x = 0.005$ nm、範囲 $\pm4$ nm を使います。

### やってみよう

`V_b` を 0.5 eV や 2 eV に変えて（`V_b, d = 1.0, 1.0` の行を変え、そこから下のセルを順に動かし直す）、いちばん下の組の分かれ幅がどう変わるかを見ましょう。山が高いほど、分かれ幅は大きくなるでしょうか、小さくなるでしょうか。見終わったら `V_b, d = 1.0, 1.0` に戻しておきます。

## どこに見つかるか：確率・期待値・ばらつき

第5回「波動関数と確率（数学：確率の平均とばらつき）」のとおり、$|\varphi(x)|^2$ は電子が見つかる確率密度です。いちばん下の2つの状態について、

- 左の谷の側（$x < 0$）に見つかる確率 $\int_{x<0}|\varphi|^2dx$
- 古典では入れない所（$V(x) > E$ の所）に見つかる確率（第8回・第10回で見た、壁の中へのしみ出し）
- 位置の期待値 $\langle x\rangle$ とばらつき $\Delta x$、運動量のばらつき $\Delta p$（第11回「測れる量と演算子、期待値」、第14回「位置と運動量は同時に決まらない（不確定性関係）」）

を計算します。$\Delta p$ は、第14回と同じく $\hbar$ で割った波数のばらつき $\Delta k = \Delta p/\hbar$（1/nm）で数え、不確定性関係は $\Delta x\,\Delta k \ge 1/2$ と書けます。`spreads` は第14回の関数に、$\langle x\rangle$ も返すように足したものです。

もう1つ、いちばん下の2つを足した状態

$$
\psi_L = \frac{\varphi_1 + \varphi_2}{\sqrt2}
$$

も調べます。$\varphi_1$ は左右とも正、$\varphi_2$ は左が正で右が負なので、足すと右の谷では打ち消し合い、**左の谷にいる状態** になるはずです。

```python
def spreads(x, psi):
    """波動関数 psi から、<x> [nm]、Δx [nm]、Δk = Δp/ħ [1/nm] を返す（第14回の関数に <x> を足したもの）"""
    psi = psi / np.sqrt(trapezoid(np.abs(psi)**2, x))       # 規格化
    rho = np.abs(psi)**2
    x_mean = trapezoid(x * rho, x)
    dx_spread = np.sqrt(trapezoid((x - x_mean)**2 * rho, x))
    dpsi = np.gradient(psi, x)                                # dψ/dx（隣の点との差で近似）
    k_mean = trapezoid(np.conj(psi) * (-1j) * dpsi, x).real   # <p>/ħ
    k2_mean = trapezoid(np.abs(dpsi)**2, x)                   # <p²>/ħ²
    return x_mean, dx_spread, np.sqrt(k2_mean - k_mean**2)

phi1, phi2 = phi[:, 0], phi[:, 1]
psi_L = (phi1 + phi2) / np.sqrt(2)          # 左の谷にいる状態
psi_R = (phi1 - phi2) / np.sqrt(2)          # 右の谷にいる状態

print(f"{'状態':10s} 左に見つかる確率   古典では入れない所   <x> [nm]   Δx [nm]   Δk [1/nm]   ΔxΔp/ħ")
for name, psi, E_ref in [("φ1", phi1, E[0]), ("φ2", phi2, E[1]), ("ψ_L", psi_L, None)]:
    rho = np.abs(psi)**2
    P_left = trapezoid(np.where(x < 0, rho, 0.0), x)
    P_forbid = "" if E_ref is None else f"{trapezoid(np.where(Vx > E_ref, rho, 0.0), x):.3f}"
    xm, xsd, ksd = spreads(x, psi)
    print(f"{name:10s} {P_left:.4f}             {P_forbid:8s}             {xm:+.4f}    {xsd:.4f}    {ksd:.4f}      {xsd * ksd:.3f}")
```

```python
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(x, phi1**2, lw=2, label=r"$|\varphi_1|^2$（いちばん下の状態）")
ax.plot(x, np.abs(psi_L)**2, lw=2, label=r"$|\psi_L|^2 = |\varphi_1 + \varphi_2|^2/2$")
ax2 = ax.twinx()                            # 同じ図の右側に、もう1本の縦軸を作る
ax2.plot(x, Vx, color="gray", lw=1)
ax2.set_ylim(0, 4)
ax2.set_ylabel("V [eV]（灰色の線）")
ax.set_xlim(-2.5, 2.5)
ax.set_ylim(0, 2.0)
ax.set_xlabel("位置 x [nm]")
ax.set_ylabel(r"確率密度 [1/nm]")
ax.legend(loc="upper right", fontsize=9)
ax.grid(True)
plt.show()
```

結果を読みます。

- $\varphi_1$ と $\varphi_2$ では、左に見つかる確率はどちらも 0.5 です。形が左右対称（$|\varphi|^2$ が左右で同じ）だからです。どちらの状態でも、**左右のどちらの谷に見つかるかは、1/2 ずつの確率でしか言えません**
- 古典では入れない所に見つかる確率が 2 割近くあります。真ん中の山の中と、谷の外側の坂の中へのしみ出しです（第10回の「古典では行けない所にいる確率」と同じ種類のもの）
- $\psi_L$ は、ほとんど左の谷にいて（約 0.999）、$\langle x\rangle \approx -0.91$ nm です
- ばらつきの積は、どの状態でも $1/2$ 以上です（第14回）。$\varphi_1$ の $\Delta x \approx 0.94$ nm が大きいのは、谷1つの中の広がりが大きいからではありません。山が左右に1つずつ、約 2 nm 離れて2つあるからです。$\psi_L$ では山が1つになり、$\Delta x$ は約 0.24 nm に小さくなりますが、$\Delta k$ はほとんど変わりません。そのため積は約 0.51 と、ガウス関数の下限 $0.5$ に近くなります（谷の底がほぼばねで、ばねのいちばん下の状態はガウス関数だから。第10回・第14回）

$\Delta x$ は「確率の分布のばらつき」であって、「山1つの大きさ」ではないことに注意しましょう。

### やってみよう

$\psi_R = (\varphi_1 - \varphi_2)/\sqrt2$（`psi_R`）について、同じ表の値を計算しましょう。$\psi_L$ と比べて、何が同じで何が逆になるでしょうか。

## 2つの状態で言い直す：行列と測定

### 2×2 の行列

第12回「数学：行列と固有値を急ぎ足で」では、2つの井戸を「左の谷にいる状態」と「右の谷にいる状態」の2つだけで表し、

$$
H = \begin{pmatrix} E_0 & -t \\ -t & E_0 \end{pmatrix}
$$

という 2×2 の模型を作りました（$t$ は、壁をすり抜けて隣へ移る「つながりの強さ」で、時間ではありません。この回でも、時間は $\tau$ と書きます）。上で作った $\psi_L$ と $\psi_R$ を使うと、この行列の成分を、差分法の行列 $H$（大きさは点の数 × 点の数）から計算できます。第12回の「関数を点の並び（ベクトル）と見る」見方では、積分 $\int\psi_i^*\hat H\psi_j\,dx$ は、ベクトルの内積 $\sum \psi_i^*(H\boldsymbol\psi_j)\,\Delta x$ になります。

```python
N = len(x)
H_grid = sparse.diags([np.full(N - 1, -C_e / dx**2), 2 * C_e / dx**2 + Vx, np.full(N - 1, -C_e / dx**2)],
                      [-1, 0, 1], format="csc")   # 差分法の H [eV]（0 の多い行列として作る）

basis = [psi_L, psi_R]
H2 = np.array([[np.sum(np.conj(a) * (H_grid @ b)) * dx for b in basis] for a in basis]).real
S2 = np.array([[np.sum(np.conj(a) * b) * dx for b in basis] for a in basis]).real
print("内積の表 <i|j>（単位行列なら、正規直交）：\n", S2)
print("H の 2×2 の成分 [eV]：\n", H2)
E0_2x2, t_2x2 = H2[0, 0], -H2[0, 1]
print(f"E0 = {E0_2x2:.5f} eV、 t = {t_2x2 * 1e3:.4f} meV")
print("2×2 の固有値 [eV]：", np.linalg.eigvalsh(H2), "  差分法の E1, E2 [eV]：", E[:2])
```

$\psi_L$ と $\psi_R$ は正規直交で、行列は第12回の形そのものになり、$E_0 \approx 0.368$ eV、$t \approx 2.5$ meV です。固有値 $E_0 \mp t$ は差分法の $E_1$、$E_2$ と同じです（$\psi_L$ と $\psi_R$ を $\varphi_1$ と $\varphi_2$ から作ったので、一致するのは当然ですが、「2つの谷」と「つながり $t$」という見方がこの題材にそのまま使えることが分かります）。

### 左の谷に置いた電子のエネルギーを測る

実際に電子を「左の谷に置く」ときは、$\psi_L$ ちょうどにはなりません。ここでは、左の谷の底 $x = -d$ を中心に、ばねのいちばん下の状態（第10回のガウス関数）の形で置いたとします。

$$
\psi_0(x) = \frac{1}{(\pi\ell^2)^{1/4}}\exp\left[-\frac{(x + d)^2}{2\ell^2}\right]
$$

第7回「波の固まりが動き、広がる」のガウス波束（$\sigma = \ell/\sqrt2$、$k_0 = 0$）と同じ形です。この状態のエネルギーを測ると、何がどの確率で出るでしょうか。第13回「状態をベクトルで表す（重ね合わせと測定）」のボルンの規則では、出る値は $H$ の固有値 $E_n$ のどれかで、その確率は

$$
P(E_n) = |c_n|^2, \qquad c_n = \int\varphi_n^*\,\psi_0\,dx
$$

でした（第6回の展開係数と同じもの）。下から 40 個の状態で展開します。

```python
n_exp = 40
E_all, phi_all = solve_levels(x, Vx, n_exp)
psi0 = (np.pi * ell**2)**(-0.25) * np.exp(-(x + d)**2 / (2 * ell**2))
print(f"ψ0 の確率の合計 = {trapezoid(np.abs(psi0)**2, x):.6f}")

c = phi_all.T @ psi0 * dx                   # c_n = Σ φ_n ψ0 Δx（φ_n は実数）
P = np.abs(c)**2
for n in range(6):
    print(f"E{n + 1} = {E_all[n]:.4f} eV が出る確率 {P[n]:.4f}")
print(f"下から2つの合計 {P[:2].sum():.4f}、40 個の合計 {P.sum():.10f}")
E_mean_born = np.sum(P * E_all)
E_mean_direct = np.sum(np.conj(psi0) * (H_grid @ psi0)).real * dx
print(f"期待値：Σ E_n P_n = {E_mean_born:.5f} eV、 <ψ0|H|ψ0> = {E_mean_direct:.5f} eV")
```

$E_1$ と $E_2$ がほぼ半分ずつ（約 0.48 ずつ）で、残りの約 4 % が上の状態です。40 個で確率の合計は 1 になり、期待値も2つの計算で合います（第13回の $\langle A\rangle = \sum a_nP_n = \langle\psi|A|\psi\rangle$）。

第13回と同じように、同じ状態に用意した電子1個ずつのエネルギーを測ることを、乱数でまねます。測るたびに、どれか1つの値が出ます。

```python
rng = np.random.default_rng(0)               # 乱数を固定して、毎回同じ結果にする
n_trial = 10000
picked = rng.choice(n_exp, size=n_trial, p=P / P.sum())
for n in range(4):
    print(f"E{n + 1}：出た割合 {np.mean(picked == n):.4f}（ボルンの規則 {P[n]:.4f}）")
print(f"出た値の平均 {E_all[picked].mean():.5f} eV（期待値 {E_mean_born:.5f} eV）")
```

1万回で、割合は確率と小数第2位くらいまで合います（ずれは $1/\sqrt{n}$ くらい。第13回）。「左の谷にいる」という状態は、エネルギーについては決まった値をもたない重ね合わせです。測ると、$E_1$ か $E_2$ か、まれに上の値が出ます。第13回で見たとおり、ここで「測る」とは、結果が装置などに記録として残ることで、人が見るかどうかは関係ありません。

### 重ね合わせと「どちらかにいるが分からないだけ」の違い

いちばん下の状態 $\varphi_1$ で、どちらの谷かを測ると、左と右が 1/2 ずつ出ました。これを「電子は本当は左右どちらかの谷にいて、どちらか分からないだけ」と考えてよいでしょうか。そう考えた状態（左にいる $\psi_L$ と右にいる $\psi_R$ が、1/2 ずつの割合で混ざった集まり）で、エネルギーを測ったときの確率を計算して比べます。

```python
for name, psi in [("ψ_L", psi_L), ("ψ_R", psi_R)]:
    cL = phi_all[:, :2].T @ psi * dx
    print(f"{name} で E1 が出る確率 {abs(cL[0])**2:.4f}、E2 が出る確率 {abs(cL[1])**2:.4f}")
c1 = phi_all[:, :2].T @ phi1 * dx
print(f"φ1 で E1 が出る確率 {abs(c1[0])**2:.4f}、E2 が出る確率 {abs(c1[1])**2:.4f}")
print("「左右どちらかにいるが分からないだけ」なら：E1 が 1/2 × 0.5 + 1/2 × 0.5 = 0.5")
```

左右が 1/2 ずつ混ざった集まりなら、エネルギーは $E_1$ と $E_2$ が半分ずつ出ます。ところが $\varphi_1$ では、いつも $E_1$ です。どちらの谷に見つかるかの確率は同じ 1/2 ずつでも、**2つは測って区別できる、違う状態** です。違いは、左右の成分の **相対的な位相**（$\varphi_1$ は同じ符号、$\varphi_2$ は逆の符号）にあり、第13回で見たとおり、相対的な位相は測れる量に効きます。$\varphi_1$ は、左右の重ね合わせです。一方、「分からないだけ」の集まりは、第13回の「どちらを通ったかの記録があると、干渉が弱まる」で、記録が完全に区別できるとき（確率を半分ずつ足すだけになるとき）に当たります。$\varphi_1$ の電子について、どちらの谷かを測って記録が残ると、その後の電子の集まりは、こちらになります。

ただし、電子が2つに割れているわけでもありません。どちらの谷かを測れば、電子は丸ごと1個、どちらか片方に見つかります（第9回「壁をすり抜ける（トンネル効果）」の「1個の電子が分かれるのではない」）。

### やってみよう

`psi0` の式の `x + d` を `x + d + 0.2` に変えて（谷の底から 0.2 nm 外側にずらして置く）、エネルギーの確率がどう変わるか見ましょう。ずらすと、上の状態の確率が増えるのはなぜでしょうか（ヒント：ずらした分、ばねのエネルギーが余分にある）。見終わったら、`x + d` に戻してセルを動かし直しておきます（`psi0` と `c` は、この後のセルでも使います）。

## 左の谷に置いた電子の動き

### 定常状態の重ね合わせで、時間の変化を出す

左の谷に置いた $\psi_0$ は、定常状態ではないので、時間とともに変わります。第4回「シュレーディンガー方程式」と第6回で見たように、定常状態 $\varphi_n$ はそれぞれ $e^{-iE_n\tau/\hbar}$ で位相が回るだけなので、

$$
\psi(x, \tau) = \sum_n c_n\,\varphi_n(x)\,e^{-iE_n\tau/\hbar}
$$

です。$c_n$ は上で求めました。これは（点に区切った模型の中では）厳密な答えです。右の谷に見つかる確率 $P_R(\tau) = \int_{x>0}|\psi|^2dx$ を、第12回の 2×2 の模型の答え

$$
P_R(\tau) = \sin^2\left(\frac{t\,\tau}{\hbar}\right) = \sin^2\left(\frac{\Delta E\,\tau}{2\hbar}\right), \qquad \Delta E = E_2 - E_1 = 2t
$$

と比べます。電子が右へ移りきるまでの時間は $\pi\hbar/\Delta E = h/(2\Delta E)$、行き来の周期は $h/\Delta E$ です。

```python
def psi_at(tau):
    """固有状態の重ね合わせで求めた、時刻 tau [fs] の ψ"""
    return phi_all @ (c * np.exp(-1j * E_all * tau / hbar_eVfs))

def prob_right(psi):
    return trapezoid(np.where(x > 0, np.abs(psi)**2, 0.0), x)

dE = E[1] - E[0]
T_swap = h_eVfs / (2 * dE)                  # 右へ移りきる時間 h/(2ΔE) [fs]
print(f"ΔE = {dE * 1e3:.3f} meV、右へ移りきる時間 h/(2ΔE) = {T_swap:.1f} fs、周期 h/ΔE = {2 * T_swap:.1f} fs")

taus = np.linspace(0, 4 * T_swap, 801)
P_R = np.array([prob_right(psi_at(tt)) for tt in taus])
print(f"右の谷に見つかる確率のいちばん大きい値 {P_R.max():.4f}（τ = {taus[np.argmax(P_R)]:.1f} fs）")

fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(taus, P_R, lw=1.5, label="固有状態の重ね合わせ（40 個）")
ax.plot(taus, np.sin(dE * taus / (2 * hbar_eVfs))**2, "--", lw=1.5, label=r"2×2 の模型 $\sin^2(\Delta E\,\tau/2\hbar)$")
ax.set_xlabel(r"時間 $\tau$ [fs]")
ax.set_ylabel("右の谷に見つかる確率")
ax.set_title("左の谷に置いた電子は、左右を行き来する")
ax.legend(loc="upper right", fontsize=9)
ax.grid(True)
plt.show()
```

電子は約 400 fs で右の谷へほぼ移りきり（確率のいちばん大きい値は約 0.996）、約 813 fs で左に戻ってきます。古典の粒子なら、山を越えるエネルギーがないので、ずっと左の谷にいるはずです。2×2 の模型の線とほぼ重なりますが、よく見ると細かい揺れが乗っています。$\psi_0$ に約 4 % 含まれていた上の状態（$E_3$、$E_4$ など）が、$E_1$、$E_2$ と干渉するためで、その周期は $h/(E_3 - E_1) \approx 7$ fs ほどと短いのです。いちばん大きい値が $h/(2\Delta E) \approx 406$ fs ちょうどではなく 398 fs に出たのも、この揺れのためです。

### クランク・ニコルソン法で解き、刻みを比べる

上のやり方は、固有状態を先に全部求められるから使えました。第8回「シュレーディンガー方程式をコンピュータで解く」のクランク・ニコルソン法なら、固有状態を求めずに、時間を少しずつ進めて解けます。（$V$ が時間で変わるときなど、固有状態での展開が使えない場面でも使えます。）上の厳密な答えと比べて、時間の刻み $\Delta\tau$ を変えると答えがどう変わるかを見ます。比べるのは、右へ移りきる時刻 $\tau = h/(2\Delta E)$ での $P_R$ と、$|\psi|^2$ の差のいちばん大きい値です。

もう1つ、理由を考えるための列も付けます。第8回で見たように、クランク・ニコルソン法では、定常状態の位相の回り方が少しずれます。1歩で位相は、本当は $\theta = E\Delta\tau/\hbar$ だけ回るはずが、$2\arctan(\theta/2)$ だけ回ります（ここでは結果だけ使います。$\theta$ が小さいとき、1歩あたりのずれは約 $\theta^3/12$ で、$E$ が大きいほど急に大きくなります）。これを歩数ぶん足して、$E_3$ の成分の位相のずれ（$E_1$ の成分と比べたずれ）が何周ぶんになるかを出します。

```python
def crank_nicolson(psi_start, H, dt, n_steps, record_every=None):
    """クランク・ニコルソン法で n_steps 歩進める（第8回と同じ）。record_every 歩ごとの ψ も返す"""
    I = sparse.identity(H.shape[0], format="csc")
    A = splu((I + 1j * dt / (2 * hbar_eVfs) * H).tocsc())   # 左辺の行列を準備しておく
    B = (I - 1j * dt / (2 * hbar_eVfs) * H).tocsr()         # 右辺の行列
    psi = psi_start.astype(complex)
    saved = [psi.copy()]
    for step in range(1, n_steps + 1):
        psi = A.solve(B @ psi)
        if record_every and step % record_every == 0:
            saved.append(psi.copy())
    return psi, saved

psi_ref = psi_at(T_swap)
rho_ref = np.abs(psi_ref)**2
print(f"厳密な答え：τ = {T_swap:.1f} fs で P_R = {prob_right(psi_ref):.5f}")
def cn_phase_lag(E_n, dt, n_steps):
    """クランク・ニコルソン法で n_steps 歩進めたとき、エネルギー E_n [eV] の成分の位相が遅れる量 [rad]"""
    theta = E_n * dt / hbar_eVfs
    return n_steps * (theta - 2 * np.arctan(theta / 2))

print("  Δτ [fs]   歩数   確率の合計     P_R        P_R のずれ    |ψ|² の差の最大 / 山の高さ   E3 の位相のずれ [周]")
t_start = time.time()
for dt_try in [2.0, 1.0, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01]:
    n_steps = int(round(T_swap / dt_try))
    dt_used = T_swap / n_steps
    psi_end, _ = crank_nicolson(psi0, H_grid, dt_used, n_steps)
    rho = np.abs(psi_end)**2
    lag3 = (cn_phase_lag(E_all[2], dt_used, n_steps) - cn_phase_lag(E_all[0], dt_used, n_steps)) / (2 * np.pi)
    print(f"  {dt_try:6.2f}   {n_steps:5d}   {trapezoid(rho, x):.8f}   {prob_right(psi_end):.5f}   {prob_right(psi_end) - prob_right(psi_ref):+.2e}     "
          f"{np.max(np.abs(rho - rho_ref)) / rho_ref.max():.2e}                  {lag3:7.3f}")
print(f"計算にかかった時間：{time.time() - t_start:.1f} 秒")
```

どの $\Delta\tau$ でも確率の合計は 1 のままです（第8回で見たとおり、クランク・ニコルソン法はユニタリ）。でも、それだけでは答えが正しい保証にはなりません。

- 行き来の具合を表す $P_R$ は、$\Delta\tau = 2$ fs で 0.14 もずれ、1 fs で 0.036、0.5 fs で 0.012 と、粗いうちは $\Delta\tau$ を半分にするたびに 1/3〜1/4 ほどになります（$\Delta\tau^2$ に比例して減るなら 1/4）。0.2 fs より細かい所では、ずれは逆にプラスになり、そこから小さくなっていきます
- $|\psi|^2$ の形の差は、$\Delta\tau = 0.5$ fs でもまだ山の高さの 8 % ほどあり、0.2 fs や 0.1 fs ではかえって大きくなります。0.1 fs より細かくすると、やっと 7 %、2 %、1 % と減っていき、1 % ほどにするには 0.01 fs まで細かくする必要があります

なぜでしょうか。最後の列の、位相のずれを見ます。

- $P_R$ をおもに決めるのは、$E_1$ と $E_2$（約 0.37 eV）の成分です。粗い刻みでは、どちらも位相の回り方が少し遅くなり、その差、つまり行き来の速さも遅くなります。$\Delta\tau = 2$ fs で $P_R$ が小さく出たのは、まだ移りきっていないからです
- 形の細かい揺れは、$\psi_0$ に約 4 % 混ざった $E_3 \approx 0.93$ eV、$E_4 \approx 1.06$ eV などの成分が決めています。これらは位相が速く回る（$\hbar/E \approx 0.7$ fs で1ラジアン）ので、同じ $\Delta\tau$ でもずれが大きくなります。表のとおり、$E_3$ の成分のずれは、$\Delta\tau = 0.5$ fs では 3 周以上、0.2 fs でも半周ほどあります。位相は1周すると元に戻るので、ずれが半周を超えるような刻みでは、$\Delta\tau$ を変えると、たまたま合ったり外れたりして、差はきれいには減りません（$E_4$ の成分も、別の量だけずれて重なります）
- ずれが1周よりずっと小さくなる 0.1 fs より細かい所で、はじめて差は $\Delta\tau$ とともにそろって減り始めます。0.2 fs より細かい所で $P_R$ のずれがプラスに変わったのも、$E_3$、$E_4$ の成分による速い揺れのずれが、$P_R$ にも効いてくるからです。いちばん細かい所では、$\psi_0$ にごくわずか混ざった、もっと上の状態のずれも残ります

刻みは、**答えに効くいちばん高いエネルギーの成分で、$E\Delta\tau/\hbar$ が十分小さく** なるように選びます。何を知りたいか（行き来の速さだけか、形の細かい所までか）で、必要な刻みが変わるのです。

$\Delta\tau \approx 0.05$ fs で、途中の様子を描きます。

```python
n_quarter = int(round(T_swap / 2 / 0.05))         # T_swap/2 ごとに記録する。その間の歩数
_, frames = crank_nicolson(psi0, H_grid, T_swap / 2 / n_quarter, 4 * n_quarter, record_every=n_quarter)
fig, axes = plt.subplots(1, 5, figsize=(14, 3.2), sharey=True)
for i, (ax, psi) in enumerate(zip(axes, frames)):
    ax.plot(x, np.abs(psi)**2, lw=1.5)
    ax.plot(x, Vx * 0.5, color="gray", lw=1)
    ax.set_xlim(-2.2, 2.2)
    ax.set_ylim(0, 2.0)
    ax.set_title(f"τ = {i * 2 * T_swap / 4:.0f} fs\n右に {prob_right(psi):.2f}", fontsize=10)
    ax.set_xlabel("x [nm]")
axes[0].set_ylabel(r"$|\psi|^2$ [1/nm]（灰色は V/2 [eV]）")
plt.tight_layout()
plt.show()
```

はじめは左の谷にあった山が、約 200 fs で左右に半分ずつになり、約 406 fs で右の谷に移り、約 813 fs で左に戻ります。第7回「波の固まりが動き、広がる」の、力を受けない波束は時間とともに広がり続けましたが、谷の中の波束は、谷の形に合ったガウス関数（ばねのいちばん下の状態）なので、谷の中ではほとんど形を変えません。動くのは、2つの谷の間の行き来だけです。

### やってみよう

`psi0` に、左の谷の中で右向きに動く勢いを付けてみましょう（`psi0 = psi0 * np.exp(1j * 3.0 * x)` のように、第7回の $e^{ik_0x}$ を掛ける。$k_0 = 3$ /nm）。展開係数 `c` を計算し直して、$P_R(\tau)$ のグラフを描き直すと、どう変わるでしょうか。エネルギーの確率で、上の状態の割合がどれくらい増えるかも見ましょう。見終わったら、`psi0` と `c` を求めるセルを元のまま動かし直しておきます（例題2 でも `psi0` を使います）。

## 行き来の速さを決めるもの：トンネル効果

行き来の速さは、分かれ幅 $\Delta E = 2t$ で決まりました（周期 $h/\Delta E$）。では、$\Delta E$ は何で決まるのでしょうか。電子は、山（$V > E$ の所）をすり抜けて行き来しています。第9回「壁をすり抜ける（トンネル効果）」で見たように、壁の中で波動関数は $e^{-\kappa x}$（$\kappa = \sqrt{2m(V - E)}/\hbar = \sqrt{(V - E)/C}$）のように減り、四角くない壁を通り抜ける確率の目安は

$$
T \approx \exp\left(-2\int\kappa(x)\,dx\right)
$$

（積分は $V(x) > E$ の所だけ。前に付く数は省いた目安の式）でした。第12回で見たように、分かれ幅は、確率（波動関数の2乗）ではなく、片方の谷の波動関数が隣の谷まで届く大きさで決まるので、指数の 2 が付かない

$$
\Delta E \propto \exp\left(-\int\kappa(x)\,dx\right)
$$

が目安になります（これも、前に付く数は省いた目安で、ここでは結果だけ使い、数値で確かめます）。山の高さ $V_b$ を変えて、差分法で求めた $\Delta E$ と、$S = \int\kappa\,dx$（真ん中の山の中、$V > E_1$ の所だけで積分）を比べます。

```python
Vb_list = np.array([0.6, 0.8, 1.0, 1.2, 1.5, 2.0, 2.5])
S_list, dE_list = [], []
print(" V_b [eV]   E1 [eV]    ΔE [meV]      S = ∫κdx    周期 h/ΔE")
for Vb_try in Vb_list:
    V_try = V_double(x, V_b=Vb_try)
    E_try, _ = solve_levels(x, V_try, 2)
    inside = (np.abs(x) < d) & (V_try > E_try[0])           # 真ん中の山の、V > E1 の所
    kappa = np.sqrt(np.where(inside, V_try - E_try[0], 0.0) / C_e)
    S = trapezoid(kappa, x)
    S_list.append(S)
    dE_list.append(E_try[1] - E_try[0])
    print(f"  {Vb_try:4.1f}    {E_try[0]:.4f}   {dE_list[-1] * 1e3:9.4f}     {S:6.3f}      {h_eVfs / dE_list[-1] / 1000:7.2f} ps")
S_list, dE_list = np.array(S_list), np.array(dE_list)
slope = np.polyfit(S_list, np.log(dE_list), 1)[0]
print(f"ln(ΔE) を S に対して直線で近づけたときの傾き = {slope:.3f}（目安の式なら -1）")
hw_list = 4 * np.sqrt(Vb_list * C_e) / d                     # 谷の底のばねの ħω [eV]（山の高さで変わる）
slope_hw = np.polyfit(S_list, np.log(dE_list / hw_list), 1)[0]
print(f"ln(ΔE/ħω) の傾き = {slope_hw:.3f}")
print("ΔE と (ħω/π)e^(-S) の比：", np.round(dE_list / (hw_list / np.pi * np.exp(-S_list)), 3))

plt.figure(figsize=(7, 4.5))
plt.semilogy(S_list, dE_list * 1e3, "o-", lw=2, label="差分法で求めた分かれ幅")
plt.semilogy(S_list, dE_list[0] * 1e3 * np.exp(-(S_list - S_list[0])), "--", label=r"$e^{-S}$ に比例する線")
for S, dE_try, Vb_try in zip(S_list, dE_list, Vb_list):
    plt.annotate(f"{Vb_try} eV", (S, dE_try * 1e3), textcoords="offset points", xytext=(5, 5), fontsize=8)
plt.xlabel(r"$S = \int\kappa\,dx$（山の中で、$V > E_1$ の所）")
plt.ylabel(r"分かれ幅 $\Delta E = E_2 - E_1$ [meV]")
plt.title("山が高く厚いほど、分かれ幅は指数関数で小さくなる（数字は山の高さ）")
plt.legend(loc="upper right")
plt.grid(True, which="both", alpha=0.4)
plt.show()
```

山を 0.6 eV から 2.5 eV に高くすると、分かれ幅は約 15 meV から約 0.2 meV まで、桁で小さくなり、行き来の周期は 0.3 ps ほどから 20 ps ほどまで長くなります。片対数の図で点はほぼ直線に並び、傾きは約 $-0.86$ です。$e^{-S}$ の目安（傾き $-1$）に近いものの、ぴったりではありません。目安の式で省いた前に付く数も、山の高さで変わるからです。より詳しい計算（第9回で名前だけ出した WKB 近似。ここでは結果だけ使います）では、前に付く数はおよそ $\hbar\omega/\pi$（$\omega$ は谷の中で往復する角振動数で、ここでは谷の底のばねの値）で、

$$
\Delta E \approx \frac{\hbar\omega}{\pi}e^{-S}
$$

です。山を高くすると、谷のばねも固くなり、$\hbar\omega$ は $\sqrt{V_b}$ に比例して大きくなります。山を 0.6 eV から 2.5 eV にすると、$S$ は約 5.0 増え、$\hbar\omega$ は約 2 倍（$\ln 2 \approx 0.7$）になるので、傾きは $-1 + 0.7/5.0 \approx -0.86$ と、数値の傾きをちょうど説明します。実際、$\hbar\omega$ で割った $\ln(\Delta E/\hbar\omega)$ の傾きはほぼ $-1$ になり、$\Delta E$ と $(\hbar\omega/\pi)e^{-S}$ の比も 1 に近い値（1.01〜1.03）になります。「指数関数で急に変わる」ことと、「何が指数に入るか（山の高さと厚さ、そして $\kappa \propto \sqrt m$ なので質量）」は、この目安で読み取れます。

これが、第9回の最後で見た、トンネル効果の「急さ」の表れです。山の高さを4倍ほどにしただけで、行き来は数十倍遅くなりました。重い粒子ではもっと極端です（例題3）。

### やってみよう

谷の位置 `d` を 1.0 nm から 1.2 nm に広げると（山の高さは 1 eV のまま）、分かれ幅はどう変わるでしょうか。`V_double(x, V_b=1.0, d=1.2)` で、`solve_levels` を使って求めましょう。$S$ が大きくなる理由を、山の形から説明しましょう。

## 結果を確かめる：単位と極端な場合

### 単位

- $\hbar\omega = 4\sqrt{V_bC}/d$：$\sqrt{\mathrm{eV}\times\mathrm{eV\,nm^2}}/\mathrm{nm} = \mathrm{eV}$
- $\kappa = \sqrt{(V - E)/C}$：$\sqrt{\mathrm{eV}/(\mathrm{eV\,nm^2})} = 1/\mathrm{nm}$。$S = \int\kappa\,dx$ は単位のない数で、指数関数の中に入れてよい
- 行き来の時間 $h/(2\Delta E)$：$\mathrm{eV\,fs}/\mathrm{eV} = \mathrm{fs}$
- $\Delta x\,\Delta k$：nm × 1/nm で単位のない数

### 極端な場合：山がとても高いとき

山 $V_b$ をとても高くすると、2つの谷はほとんどつながらなくなり、(1) 分かれ幅は 0 に近づき、(2) 電子にとって谷は深くなり、底の近く（ばねの近似が使える所）だけにいるので、$E_1$ はばねの $\frac12\hbar\omega$ に近づくはずです。確かめます。

```python
print(" V_b [eV]   ħω/2 [eV]   E1 [eV]    E1 / (ħω/2)   ΔE [eV]")
for Vb_try in [1.0, 2.0, 4.0, 8.0]:
    E_try, _ = solve_levels(x, V_double(x, V_b=Vb_try), 2)
    hw_try = 4 * np.sqrt(Vb_try * C_e) / d
    print(f"  {Vb_try:4.1f}     {hw_try / 2:.4f}     {E_try[0]:.4f}     {E_try[0] / (hw_try / 2):.4f}      {E_try[1] - E_try[0]:.2e}")
```

山を高くするほど、$E_1/(\frac12\hbar\omega)$ は 1 に近づき、分かれ幅は桁で小さくなります。予想どおりです。逆に、山を低くして谷のエネルギーより低くすると（$V_b$ が $\frac12\hbar\omega$ より小さい）、「2つの谷」の見方は使えなくなり、エネルギーは組を作らなくなります。例題1の後で試してみましょう。

## 実例：半導体の量子井戸を2つ近づける

第8回の実例で見た半導体の量子井戸（GaAs の薄い層を AlGaAs ではさんだもの）を、薄い AlGaAs の壁をはさんで2つ並べたものは、**結合量子井戸** と呼ばれ、実際に作られています。とても短い光のパルスで電子を片方の層に入れ、2つの層を行き来する様子を見た実験もあります。ここでは、第8回と同じ目安の値（アルミニウムを3割ほど混ぜた AlGaAs ではさんだときの目安として、深さ 0.24 eV。有効質量 $0.067\,m_e$ で、井戸の中も外も同じ質量とする）を使います。実際の深さは混ぜる割合で変わるので、下の数は桁と傾向を見るためのものです。幅 8 nm の井戸2つの間の壁の厚さ $b$ を変え、分かれ幅と行き来の周期を求めます。ここでは四角い井戸を使います（第12回と同じ形）。

```python
m_ratio = 0.067                  # GaAs の電子の有効質量 / 電子の質量（目安）
C_GaAs = C_e / m_ratio           # ħ²/(2m*) [eV·nm²]
V0_q, a_q = 0.24, 8.0            # 井戸の深さ [eV]、井戸の幅 [nm]（目安）
dx_q = 0.02                      # 点の間隔 [nm]

print(" 壁の厚さ [nm]   E1 [meV]   分かれ幅 [meV]   行き来の周期 h/ΔE [ps]")
for b in [1.0, 2.0, 3.0, 4.0, 6.0]:
    x_q = np.arange(-b / 2 - a_q - 15, b / 2 + a_q + 15, dx_q)        # 井戸の外側に 15 nm ずつ取る
    V_q = np.where((np.abs(x_q) > b / 2) & (np.abs(x_q) < b / 2 + a_q), 0.0, V0_q)
    E_q, _ = solve_levels(x_q, V_q, 2, C=C_GaAs)
    dE_q = E_q[1] - E_q[0]
    print(f"   {b:4.1f}          {E_q[0] * 1e3:6.2f}     {dE_q * 1e3:7.3f}          {h_eVfs / dE_q / 1000:7.3f}")
```

壁が 1 nm なら分かれ幅は約 24 meV で、行き来の周期は約 0.17 ps です。壁を 6 nm にすると分かれ幅は約 1.3 meV に下がり、周期は約 3 ps に延びます。壁が 1 nm 厚くなるごとに、分かれ幅はおよそ半分になっています。半導体では有効質量が小さいので、電子のままの質量よりずっと厚い壁（数 nm）でもすり抜けられるのです。層の厚さは、結晶を1原子層ずつ積む技術で作り分けられるので、分かれ幅を設計できます。

ただし、第8回の実例と同じく、このモデルには入っていないこともあります（井戸の外での有効質量の違い、結晶の不完全さ、まわりの電子や結晶の振動との相互作用など）。実際の結晶の中では、電子が結晶の振動などとやり取りするので、行き来は何回か繰り返すうちにそろわなくなり、見えなくなっていきます。数を本気で合わせるには、これらを入れた計算が要ります。

## AI に聞きながら進める

この教材の第1回「この教材での AI の使い方」のとおり、AI の答えは、数や計算で確かめます。この題材では、たとえば次のような答えが返ってくることがあります。

```text
二重井戸のいちばん下の状態では、電子は左か右のどちらかの谷にいて、
どちらにいるかが分からないだけです。だから左に見つかる確率が 1/2 なのです。
```

確かめるのは、次の点です。

- 「どちらかにいるが分からないだけ」の状態と、重ね合わせ $\varphi_1$ は、**エネルギーを測ると区別できる**（この回の「重ね合わせと『どちらかにいるが分からないだけ』の違い」の節：前者は $E_1$ と $E_2$ が半々、$\varphi_1$ はいつも $E_1$）
- 第13回で見たとおり、違いは相対的な位相にある。$\varphi_1$ と $\varphi_2$ は、どちらも左右に 1/2 ずつだが、エネルギーが違う
- 逆に「電子が2つに割れて、両方の谷に半分ずついる」も言い過ぎ。どちらの谷かを測れば、電子は丸ごと1個、片方に見つかる

聞き方の例を、2つ挙げます。

```text
物理が専門ではない大学生です。二重井戸 V(x) = V_b (x²/d² - 1)²（V_b = 1 eV、d = 1 nm）の電子を、
差分法（点の間隔 0.005 nm、範囲 ±4 nm）で解いて、いちばん下の2つのエネルギーの差が約 5.1 meV になりました。
この値がもっともらしいかを、桁で確かめる方法を、答えは言わずに2つ挙げてください。
```

```text
左の谷に置いた電子が右の谷に移りきる時間を h/(2ΔE) で計算しました。
この式が使える条件と、使えなくなる場面を、短く教えてください。
```

AI が「トンネル効果の時間は、透過率の逆数です」のように、単位の合わない答え（透過率は単位のない数）を返すこともあります。この回の「結果を確かめる」の節のように、単位を確かめましょう。

## 第1部の振り返り

第1部で学んだ量子力学の決まりと、この回の題材でそれを使った所を並べます。

| 回 | 何を学んだか | この回の題材での姿 |
| --- | --- | --- |
| 第2回・第3回 | エネルギーはとびとび、粒子は波として干渉し、来る場所は確率で決まる | エネルギーが組になってとびとび。重ね合わせの位相が、エネルギーの違いになる |
| 第4回 | シュレーディンガー方程式、定常状態は $e^{-iE\tau/\hbar}$ で位相が回るだけ | 定常状態の重ね合わせで、左右の行き来を出した |
| 第5回 | $\lvert\psi\rvert^2$ は確率密度、規格化、平均とばらつき | 左の谷に見つかる確率、$\langle x\rangle$、$\Delta x$ |
| 第6回 | 閉じこめるとエネルギーがとびとび、節の数、展開係数 $c_n$ | 節の数で並ぶ状態、$c_n$ でボルンの規則の確率 |
| 第7回 | 波束が動き、広がる | 谷の中のガウス波束は形を保ち、谷の間を行き来する |
| 第8回 | 差分法、刻みの比較、クランク・ニコルソン法 | エネルギーと波動関数、時間の変化、刻みと範囲の確かめ |
| 第9回 | トンネル効果、$e^{-2\kappa a}$、四角くない壁の目安 | 分かれ幅 $\propto e^{-\int\kappa dx}$、山が高いほど行き来が遅い |
| 第10回 | 底の近くはばね、$(n + \frac12)\hbar\omega$、ガウス関数 | 谷の底のばねの近似、山が高いと $E_1 \to \frac12\hbar\omega$ |
| 第11回 | 演算子と期待値、エルミート | $\langle x\rangle$、$\Delta p$ を $\hat p = -i\hbar\,d/dx$ で計算 |
| 第12回 | 行列と固有値、関数はベクトル、2×2 の模型 | 差分法の $H$ から 2×2 の行列を作った |
| 第13回 | 状態はベクトル、ボルンの規則、相対的な位相 | エネルギーを測る確率、「分からないだけ」との違い |
| 第14回 | $\Delta x\,\Delta p \ge \hbar/2$ | 2つの山の $\varphi_1$ では大きく、1つの山の $\psi_L$ では下限に近い |

まとめると、第1部の量子力学は、次の4つの決まりでできていました。

- **状態**：波動関数 $\psi(x)$、またはベクトル $|\psi\rangle$。重ね合わせができ、相対的な位相に意味がある
- **確率**：位置を測れば $|\psi(x)|^2$、エネルギーなどを測れば固有値が $|c_n|^2$ の確率で出る（ボルンの規則）
- **時間の変化**：シュレーディンガー方程式。定常状態の重ね合わせで書け、確率の合計は保たれる
- **ばらつきの下限**：位置と運動量のように交換しない量は、両方のばらつきを同時にいくらでも小さくすることはできない（$\Delta x\,\Delta p \ge \hbar/2$）

第1部は、1次元（直線の上）の運動だけでした。第2部では、3次元に広げ、原子（水素原子）、電子の小さな磁石（スピン）、2つの状態だけの系と量子ビット、たくさんの電子をもつ原子や固体を扱います。第2部の最初の第16回では、第6回の箱を立体の箱に、そして球のまわりの運動に広げます。

## 例題

### 例題1

山の高さ `V_b` を 0.8 eV にして（`d` は 1 nm のまま）、(1) いちばん下の2つのエネルギーと分かれ幅、(2) 左の谷に置いた電子（`psi0`。$\hbar\omega$ と $\ell$ も計算し直す）が右へ移りきる時間 $h/(2\Delta E)$、(3) そのときの $P_R$ を、固有状態の重ね合わせで求めましょう。$V_b = 1$ eV のときと比べて、どう変わりましたか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。関数 V_double に V_b を引数として渡して、solve_levels で下から2つのエネルギーを求めるには、どう書けばよいですか。」

### 例題2

左右の谷の深さを少し変えます。位置エネルギーに $s\,x$ を足して、$V(x) = V_b(x^2/d^2 - 1)^2 + s\,x$ とします（右に行くほど少し高い。$s$ の単位は eV/nm）。$s$ = 0、0.002、0.005、0.01 eV/nm について、(1) いちばん下の2つのエネルギーの差、(2) 左の谷に置いた電子（`psi0`）が右の谷に見つかる確率の、いちばん大きい値（$\tau$ を 0 から 3000 fs まで調べる）を求めましょう。第12回「数学：行列と固有値を急ぎ足で」の、深さが違う2つの井戸の 2×2 の模型で考えます。左の谷にいる状態 $\psi_L$ と右の谷にいる状態 $\psi_R$ のエネルギーは、それぞれ $s\,x$ の平均の分だけずれるので、左右のエネルギーの差は $\Delta \approx 2s\,|\langle x\rangle_L|$（$\langle x\rangle_L \approx -0.91$ nm は、本文で求めた $\psi_L$ の位置の平均）です。この模型では、エネルギーの差は $\sqrt{\Delta^2 + (2t)^2}$、右に見つかる確率のいちばん大きい値は $(2t)^2/(\Delta^2 + (2t)^2)$ です。数値と比べましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。2×2 の行列 [[Δ/2, -t], [-t, -Δ/2]] で、はじめ (1, 0) の状態が (0, 1) に見つかる確率のいちばん大きい値は、どうやって求めればよいですか。」

### 例題3

同じ二重井戸（$V_b = 1$ eV、$d = 1$ nm）に、電子より重い粒子を入れます。質量を電子の 1、2、4、8 倍にして（`solve_levels(x, Vx, 2, C=C_e / ratio)` のように $C$ を変える）、分かれ幅を求めましょう。$\kappa = \sqrt{2m(V - E)}/\hbar$ なので、$S = \int\kappa\,dx$ は質量の平方根に比例して増えるはずです（$E_1$ も質量で変わるので、ぴったり比例ではありません）。$\ln(\Delta E)$ を $S$ に対して描き、質量が重いと行き来がどれくらい遅くなるかを、第9回の「質量」の話と結びつけて説明しましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。二重井戸の分かれ幅が、粒子の質量が大きいほど小さくなるのはなぜですか。」

## この回のポイント

- 二重井戸の電子のエネルギーは2つずつ組になり、いちばん下の組は「左右を同じ符号で足した状態」と「逆の符号で足した状態」で、差 $\Delta E$ は小さい。谷の底の近くはばね（$\frac12\hbar\omega$ の目安）で、山が高いほどその値に近づく
- 左の谷に置いた電子は、エネルギーを測ると $E_1$ と $E_2$ がほぼ半分ずつ出る重ね合わせで、周期 $h/\Delta E$ で左右を行き来する。$\Delta E$ は山の中の $\int\kappa\,dx$ で指数関数的に決まる（トンネル効果）。重ね合わせ $\varphi_1$ と「どちらかにいるが分からないだけ」は、エネルギーを測ると区別できる
- 数値の答えは、刻みと範囲を変える、別のやり方（固有状態での展開とクランク・ニコルソン法）で比べる、単位と極端な場合を見る、で確かめる。確率の合計が保たれることは、正しさの保証にはならない

## 解答

### 例題1の解答

```python
Vb1 = 0.8
V1 = V_double(x, V_b=Vb1)
E1s, phi1s = solve_levels(x, V1, n_exp)
dE1 = E1s[1] - E1s[0]
hw1 = 4 * np.sqrt(Vb1 * C_e) / d
ell1 = np.sqrt(2 * C_e / hw1)
psi0_1 = (np.pi * ell1**2)**(-0.25) * np.exp(-(x + d)**2 / (2 * ell1**2))
c1s = phi1s.T @ psi0_1 * dx
T1 = h_eVfs / (2 * dE1)
psi_T1 = phi1s @ (c1s * np.exp(-1j * E1s * T1 / hbar_eVfs))
print(f"(1) E1 = {E1s[0]:.4f} eV、E2 = {E1s[1]:.4f} eV、分かれ幅 {dE1 * 1e3:.3f} meV")
print(f"(2) 右へ移りきる時間 h/(2ΔE) = {T1:.1f} fs")
print(f"(3) そのときの P_R = {prob_right(psi_T1):.4f}")
```

山を 1 eV から 0.8 eV に低くすると、$E_1$ は約 0.322 eV に下がり（$\hbar\omega$ が $\sqrt{V_b}$ に比例して小さくなるため）、分かれ幅は約 5.1 meV から約 8.6 meV に大きくなります。右へ移りきる時間は約 406 fs から約 240 fs に短くなります。山が低いと $V - E$ が小さく、$\kappa$ も小さいので、すり抜けやすくなるからです。$P_R$ は 0.95 ほどで、1 eV のときと同じく 1 より少し小さくなります（$\psi_0$ に上の状態が少し混ざっているため）。

### 例題2の解答

```python
taus2 = np.linspace(0, 3000, 1501)
xL_mean = spreads(x, psi_L)[0]                         # ψ_L の位置の平均 [nm]
print("  s [eV/nm]   エネルギーの差 [meV]   2×2 の式 [meV]   P_R の最大   2×2 の式")
for s in [0.0, 0.002, 0.005, 0.01]:
    V2 = V_double(x) + s * x
    E2s, phi2s = solve_levels(x, V2, n_exp)
    c2s = phi2s.T @ psi0 * dx
    PR_max = max(trapezoid(np.where(x > 0, np.abs(phi2s @ (c2s * np.exp(-1j * E2s * tt / hbar_eVfs)))**2, 0.0), x)
                 for tt in taus2)
    Delta = 2 * s * abs(xL_mean)                       # 左右の谷にいる状態のエネルギーの差（目安）[eV]
    split_model = np.sqrt(Delta**2 + (2 * t_2x2)**2)
    PR_model = (2 * t_2x2)**2 / (Delta**2 + (2 * t_2x2)**2)
    print(f"  {s:8.3f}    {(E2s[1] - E2s[0]) * 1e3:8.3f}              {split_model * 1e3:8.3f}        {PR_max:.3f}       {PR_model:.3f}")
```

$s$ を大きくすると、エネルギーの差は $2t \approx 5.1$ meV から、6.3、10.4、18.9 meV と大きくなり、2×2 の模型の $\sqrt{\Delta^2 + (2t)^2}$ と小数第2位の meV まで合います。右に見つかる確率のいちばん大きい値は、ほぼ 1 から 0.68、0.28、0.11 と下がり、$s = 0.01$ eV/nm（左右の差 $\Delta \approx 18$ meV）では、電子は右にほとんど移らなくなります。模型の式（1.00、0.66、0.24、0.07）より数値が少し大きいのは、$\psi_0$ に約 4 % 混ざった上の状態による速い揺れ（本文の約 7 fs の揺れ）が、いちばん大きい値に上乗せされるためです。第12回の回避交差と同じで、左右のエネルギーの差が $t$ より大きくなると、つながりの影響は小さくなり、電子はほとんど置いた谷にとどまります。左右の谷がそろっていることが、行き来しきるための条件です。

### 例題3の解答

```python
ratios = np.array([1, 2, 4, 8])
S_m, dE_m = [], []
for ratio in ratios:
    C_m = C_e / ratio
    E_m, _ = solve_levels(x, Vx, 2, C=C_m)
    inside = (np.abs(x) < d) & (Vx > E_m[0])
    S_m.append(trapezoid(np.sqrt(np.where(inside, Vx - E_m[0], 0.0) / C_m), x))
    dE_m.append(E_m[1] - E_m[0])
    print(f"質量 {ratio} 倍：E1 = {E_m[0]:.4f} eV、分かれ幅 {dE_m[-1]:.3e} eV、S = {S_m[-1]:.2f}、周期 h/ΔE = {h_eVfs / dE_m[-1] / 1000:.3g} ps")
S_m, dE_m = np.array(S_m), np.array(dE_m)
print(f"ln(ΔE) の S に対する傾き = {np.polyfit(S_m, np.log(dE_m), 1)[0]:.3f}")

plt.semilogy(S_m, dE_m, "o-")
plt.xlabel(r"$S = \int\kappa\,dx$")
plt.ylabel(r"分かれ幅 $\Delta E$ [eV]")
plt.title("質量を 1, 2, 4, 8 倍にしたとき")
plt.grid(True, which="both", alpha=0.4)
plt.show()
```

質量を 1、2、4、8 倍にすると、$S$ は 3.9、6.5、10.3、15.8 と増えます。2倍ごとに $\sqrt2 \approx 1.41$ 倍より少し多めに（1.5〜1.7 倍）増えるのは、質量が重いと $E_1$（ばねの $\frac12\hbar\omega \propto 1/\sqrt m$）が下がり、$V > E_1$ の所が広く、$V - E_1$ も大きくなるからです。分かれ幅は約 $5\times10^{-3}$ eV から $3\times10^{-4}$、$4\times10^{-6}$、$1\times10^{-8}$ eV と桁で小さくなり、行き来の周期は、電子の約 0.8 ps から、8 倍の質量では約 $3\times10^5$ ps（0.3 マイクロ秒）にもなります。$\ln(\Delta E)$ の $S$ に対する傾きは約 $-1.1$ で、目安の $e^{-S}$ に近い値です（本文で $V_b$ を変えたときの $-0.86$ とは逆に、$-1$ より少し急です。前に付く数 $\hbar\omega/\pi$ の $\hbar\omega$ が、今度は質量が重いほど $1/\sqrt m$ に比例して小さくなるからです）。第9回で見たとおり、$\kappa \propto \sqrt m$ なので、重い粒子ほど壁をすり抜けにくく、それが指数関数の中に入るので、質量が数倍違うだけで、行き来の速さが何桁も変わります。第12回のアンモニアの反転で、分かれ幅が電子の例よりずっと小さかったのも、動くのが電子より何千倍も重い原子だからです。

次の回：第16回「3次元の運動：立体の箱と、球のまわりの運動（数学：球座標）」
