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

# 教材7「量子力学」第2部 第18回　水素原子

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/7_quantum/part2/18_hydrogen.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

**この回でできるようになること**

- クーロンの位置エネルギーを第16回の距離の式に入れ、原子の大きさ（ボーア半径 $a_0 \approx 0.053$ nm）とエネルギー $E_n = -13.6\ \mathrm{eV}/n^2$ がどこから出てくるかを説明し、距離の式を差分法で解いて確かめられる
- 3つの量子数 $n$・$\ell$・$m$ と、その決まり（$\ell < n$、$|m| \le \ell$）、同じエネルギーの状態が $n^2$ 個あること（縮退）を説明し、距離の分布 $r^2|R|^2$ と軌道の形（$R$ と第17回の $Y_\ell^m$ の積）を図にできる
- 水素の光の波長（ライマン系列・バルマー系列など）をエネルギーの差から計算して観測と比べ、ボーアの模型と量子力学の答えがどこで同じでどこで違うかを説明できる

**先に済ませておく回**：第16回「3次元の運動：立体の箱と、球のまわりの運動（数学：球座標）」（中心力、$u = rR$、有効ポテンシャル、差分法で解く距離の式）、第17回「量子の角運動量：とびとびの値と、向きによる波動関数の形（球面調和関数）」（$\ell$ と $m$、球面調和関数 $Y_\ell^m$）。第1部 第2回「それまでの物理で説明できなかったこと（黒体放射・光電効果・原子の光）」（水素の光、ボーアの模型）、第1部 第5回「波動関数と確率（数学：確率の平均とばらつき）」（水素の 1s の距離の分布）、第1部 第8回「シュレーディンガー方程式をコンピュータで解く」（差分法）も使います。クーロンの力は教材4「電磁気学」で扱いますが、この回で使う所はこの中で説明します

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

# 物理定数は scipy.constants の値（CODATA という国際的にまとめられた値）を使う
hbar = const.hbar    # ディラック定数 ħ [J·s]
h = const.h          # プランク定数 [J·s]
c = const.c          # 真空中の光の速さ [m/s]
e = const.e          # 電気素量 [C]（1 eV = e ジュール）
eps0 = const.epsilon_0   # 真空の誘電率 ε0 [F/m]
m_e = const.m_e      # 電子の質量 [kg]
m_p = const.m_p      # 陽子の質量 [kg]
nm = 1e-9            # 1 nm [m]

# 第16回と同じく、長さは nm、エネルギーは eV で測る
C_e = hbar**2 / (2 * m_e) / e / nm**2              # ħ²/(2m_e) [eV·nm²]
k_e2 = e**2 / (4 * np.pi * eps0) / e / nm          # e²/(4πε0) [eV·nm]
print(f"ħ²/(2m_e) = {C_e:.6f} eV·nm²")
print(f"e²/(4πε0) = {k_e2:.6f} eV·nm")
```

## この回の問い：いちばん簡単な原子は、どんな形をしているか

水素原子は、陽子1個のまわりに電子が1個あるだけの、いちばん簡単な原子です。宇宙にある原子（ふつうの物質）のうち、数でおよそ 9 割は水素です。夜空の星雲が赤く光るのも、多くは水素の出す光です。

第1部 第2回「それまでの物理で説明できなかったこと（黒体放射・光電効果・原子の光）」では、水素が決まった色の光しか出さないこと、そのエネルギーの段が $E_n \approx -13.6\ \mathrm{eV}/n^2$ と考えると光の色が説明できること、ボーアはこれを「電子が決まった半径の円を回る」という模型から出したことを見ました。そして、ボーアの模型は歴史の上での橋渡しで、正しい扱いはこの回でする、と予告しました。

第16回と第17回で、道具はそろっています。

- 第16回：中心力では $\psi = R(r)\,Y(\theta, \phi)$ に分かれ、$u = rR$ は1次元のシュレーディンガー方程式と同じ形の「距離の式」に従う
- 第17回：向きの部分 $Y_\ell^m$ は、角運動量が $L^2 = \ell(\ell+1)\hbar^2$、$L_z = m\hbar$ の状態で、形は s・p・d

あとは、位置エネルギー $V(r)$ に、陽子が電子を引く電気の力の位置エネルギーを入れて、距離の式を解くだけです。この回の問いは次の4つです。

- 原子の大きさ（約 0.05 nm）と、エネルギーの大きさ（約 13.6 eV）は、何で決まるのか
- エネルギーが $-13.6\ \mathrm{eV}/n^2$ になるのは本当か。量子数 $n$・$\ell$・$m$ は、どう決まるのか
- 電子は、原子核からどれくらいの距離に、どんな形に広がっているのか
- 水素の光の波長は、どれくらい正確に計算できるのか

**記号について**：第16回・第17回と同じく、時間を含まない式の解も $\psi$ と書き、$\phi$ はいつも角度（$z$ 軸のまわりの角）、$\theta$ は $z$ 軸から測った角です。第16回・第17回では、粒子の質量と磁気量子数のどちらにも $m$ を使い、どちらの意味かを断っていました。**この回では、質量はいつも $m_e$（電子の質量）や $\mu$（後で出てくる換算質量）と書き、$m$ はいつも磁気量子数です。**

## クーロンの位置エネルギーと、距離の式

### 陽子が電子を引く力

電気を帯びた2つの粒子の間には、距離の2乗に反比例する力（**クーロンの力**）がはたらきます。陽子（電気量 $+e$）と電子（電気量 $-e$）が距離 $r$ 離れているとき、引き合う力の大きさと、位置エネルギーは

$$
F = \frac{e^2}{4\pi\varepsilon_0\,r^2}, \qquad V(r) = -\frac{e^2}{4\pi\varepsilon_0\,r}
$$

です（$\varepsilon_0$ は **真空の誘電率** という定数で、$4\pi\varepsilon_0$ は単位をそろえるための係数です。くわしくは教材4「電磁気学」）。位置エネルギーは、遠く離れたとき（$r \to \infty$）を 0 とし、近づくほど低く（負に大きく）なります。$-dV/dr = -e^2/(4\pi\varepsilon_0 r^2)$ が負なので、力は中心向き（引力）です。万有引力の位置エネルギー $-GMm/r$（教材2 第13回「万有引力と惑星の動き」）と同じ $1/r$ の形です。

$e^2/(4\pi\varepsilon_0)$ は、上のセルで計算したとおり約 1.44 eV·nm です。電子と陽子が 0.1 nm 離れていれば、位置エネルギーは約 $-14$ eV です。原子の中の電子のエネルギーが十数 eV ほどになりそうだと、ここから見当がつきます。

### 第16回の距離の式に入れる

位置エネルギーが距離 $r$ だけで決まるので、第16回の中心力の話がそのまま使えます。波動関数は

$$
\psi(r, \theta, \phi) = R(r)\,Y_\ell^m(\theta, \phi)
$$

で、向きの部分は第17回の球面調和関数です。$u(r) = r\,R(r)$ の従う距離の式は

$$
-\frac{\hbar^2}{2m_e}\frac{d^2u}{dr^2} + \left[-\frac{e^2}{4\pi\varepsilon_0\,r} + \frac{\hbar^2\,\ell(\ell+1)}{2m_e r^2}\right]u = E\,u, \qquad u(0) = 0
$$

です。かっこの中が有効ポテンシャル（第16回）で、クーロンの引力の項と、遠心力の項（角運動量 $L^2 = \ell(\ell+1)\hbar^2$ による、中心から押し出す効果）の和です。

ここでは、陽子は動かないとしています。陽子は電子の約 1836 倍重いので、ほとんど動きません。陽子が少し動く効果は、後で「換算質量」として一言だけ入れます。

有効ポテンシャルを $\ell = 0, 1, 2$ で描きます。

```python
r_plot = np.linspace(0.005, 0.8, 800)              # 原子核からの距離 [nm]
for ell in [0, 1, 2]:
    V_eff = -k_e2 / r_plot + C_e * ell * (ell + 1) / r_plot**2
    plt.plot(r_plot, V_eff, label=f"ℓ = {ell}")
plt.axhline(0, color="k", lw=0.8)
plt.ylim(-40, 20)
plt.xlabel("原子核からの距離 r [nm]")
plt.ylabel("有効ポテンシャル [eV]")
plt.title(r"水素原子の有効ポテンシャル $-e^2/(4\pi\varepsilon_0 r) + \hbar^2\ell(\ell+1)/(2m_e r^2)$")
plt.legend()
plt.grid(True)
plt.show()
```

$\ell = 0$ では、中心に向かってどこまでも深くなる谷です。$\ell \ge 1$ では、遠心力の項（$1/r^2$）が中心の近くでクーロンの項（$1/r$）に勝つので、中心のすぐ近くは高い壁になり、少し離れた所に谷の底ができます。

第1部 第8回の有限の深さの井戸と同じく、エネルギーが負（谷の中）の状態は原子核に閉じこめられ、とびとびのエネルギーになるはずです。エネルギーが正の状態は、電子が遠くへ飛んでいける（原子から離れる）状態で、エネルギーは連続です。

## 原子の大きさとエネルギーを見積もる：ボーア半径

### 不確定性関係で見積もる

距離の式を解く前に、答えの大きさを見積もります。電子が原子核から距離 $r$ ほどの範囲にいるとすると、位置のばらつきが $r$ ほどなので、不確定性関係（第1部 第14回「位置と運動量は同時に決まらない（不確定性関係）」）から運動量は $\hbar/r$ ほど、運動エネルギーは $\hbar^2/(2m_e r^2)$ ほどあるはずです。位置エネルギーは $-e^2/(4\pi\varepsilon_0 r)$ ほどです。合わせると

$$
E(r) \approx \frac{\hbar^2}{2m_e r^2} - \frac{e^2}{4\pi\varepsilon_0\,r}
$$

です。$r$ を小さくすると位置エネルギーは下がりますが、閉じこめられて運動エネルギーが上がります。いちばんエネルギーが低くなる $r$ を、$dE/dr = 0$ から求めます。

$$
\frac{dE}{dr} = -\frac{\hbar^2}{m_e r^3} + \frac{e^2}{4\pi\varepsilon_0\,r^2} = 0 \quad\Longrightarrow\quad r = \frac{4\pi\varepsilon_0\,\hbar^2}{m_e e^2} \equiv a_0
$$

この長さ $a_0$ が **ボーア半径** です。そのときのエネルギーは、$\hbar^2/(m_e a_0) = e^2/(4\pi\varepsilon_0)$ を使うと

$$
E(a_0) = \frac{\hbar^2}{2m_e a_0^2} - \frac{e^2}{4\pi\varepsilon_0 a_0} = \frac{e^2}{8\pi\varepsilon_0 a_0} - \frac{e^2}{4\pi\varepsilon_0 a_0} = -\frac{e^2}{8\pi\varepsilon_0\,a_0} = -\frac{\hbar^2}{2m_e a_0^2}
$$

です。数を入れます。

```python
a0_calc = 4 * np.pi * eps0 * hbar**2 / (m_e * e**2)            # ボーア半径を定数から [m]
a0 = const.physical_constants["Bohr radius"][0]                # scipy.constants の値 [m]
E1_calc = -hbar**2 / (2 * m_e * a0_calc**2) / e                # [eV]
Ry_eV = const.physical_constants["Rydberg constant times hc in eV"][0]   # R∞ hc [eV]（第1部 第2回）
print(f"a0 = {a0_calc / nm:.6f} nm（scipy.constants の Bohr radius：{a0 / nm:.6f} nm）")
print(f"E(a0) = {E1_calc:.4f} eV（第1部 第2回の R∞ hc = {Ry_eV:.4f} eV）")

# 見積もりの式 E(r) を描く
r_est = np.linspace(0.01, 0.3, 500)                # [nm]
E_kin = C_e / r_est**2                             # ħ²/(2m_e r²) [eV]
E_pot = -k_e2 / r_est                              # [eV]
plt.plot(r_est, E_kin, "--", label="運動エネルギーの見積もり ħ²/(2m_e r²)")
plt.plot(r_est, E_pot, "--", label="位置エネルギー −e²/(4πε0 r)")
plt.plot(r_est, E_kin + E_pot, lw=2, label="合計")
plt.axvline(a0 / nm, color="k", ls=":", label=f"a0 = {a0 / nm:.4f} nm")
plt.ylim(-40, 40)
plt.xlabel("電子のいる範囲の目安 r [nm]")
plt.ylabel("エネルギー [eV]")
plt.title("閉じこめると運動エネルギーが上がり、近づくと位置エネルギーが下がる")
plt.legend(fontsize=9)
plt.grid(True)
plt.show()
```

$a_0 \approx 0.0529$ nm、エネルギーは約 $-13.6$ eV です。原子の大きさが 0.1 nm ほどで、原子の中の電子のエネルギーが十数 eV ほどになるのは、「閉じこめると運動エネルギーが上がる」量子力学の効果と、クーロンの引力の釣り合いで決まっていたのです。古典物理では、電子は原子核に落ちるほどエネルギーが下がるので、原子の大きさを決めるものがありません（第1部 第2回で見た「原子はつぶれる」問題）。$\hbar \to 0$ にすると $a_0 \to 0$ になることからも、原子が大きさをもつのは量子力学のおかげだと分かります。

単位も確かめます。$\varepsilon_0$ の単位は $\mathrm{C^2/(J\,m)}$ なので、$\varepsilon_0\hbar^2/(m_e e^2)$ は $\mathrm{C^2/(J\,m)} \times \mathrm{J^2s^2}/(\mathrm{kg}\cdot\mathrm{C^2}) = \mathrm{J\,s^2/(kg\,m)} = \mathrm{kg\,m^2/s^2}\cdot\mathrm{s^2}/(\mathrm{kg\,m}) = \mathrm{m}$ で、確かに長さです。

ただし、これは「ほど」を重ねた見積もりです。運動量を $\hbar/r$ としたのも、位置エネルギーを $-e^2/(4\pi\varepsilon_0 r)$ としたのも大まかで、ちょうど $-13.6$ eV が出たのは、係数の選び方がたまたまうまくいったからです（たとえば運動量を $\hbar/(2r)$ と見積もれば、エネルギーは4倍の約 $-54$ eV になります）。見積もりから分かるのは、大きさの桁と、$a_0$ がどの定数の組み合わせで決まるかです。きちんとした答えは、次に距離の式を解いて確かめます。

### いちばん低い状態を式で確かめる

第1部 第5回「波動関数と確率（数学：確率の平均とばらつき）」で、結果だけ使った水素のいちばん低い状態は $\psi = e^{-r/a_0}/\sqrt{\pi a_0^3}$ でした。$\ell = 0$ なので、$u = rR \propto r\,e^{-r/a}$ です。$a$ を決めずにおいて、距離の式に入れて SymPy で計算します。

```python
r_s = sp.symbols("r", positive=True)
a_s, hb, me_s, ke_s, E_s = sp.symbols("a hbar m_e k E", positive=True)   # k は e²/(4πε0) の代わり
u_try = r_s * sp.exp(-r_s / a_s)
# 距離の式の左辺（ℓ = 0）を u で割ったもの。これが r によらない定数 E になればよい
lhs = (-hb**2 / (2 * me_s) * sp.diff(u_try, r_s, 2) - ke_s / r_s * u_try) / u_try
lhs = sp.expand(sp.simplify(lhs))
print("Hu / u =", lhs)
coef_1_over_r = lhs.coeff(1 / r_s)                 # 1/r の係数
a_sol = sp.solve(sp.Eq(coef_1_over_r, 0), a_s)[0]
print("1/r の係数が 0 になる a =", a_sol)
print("そのときの E =", sp.simplify(lhs.subs(a_s, a_sol)))
```

$Hu/u$ には、$r$ によらない項と $1/r$ の項があります。$r$ によらない定数（エネルギー）になるには、$1/r$ の項が消えなければならず、それには $a = \hbar^2/(m_e k)$（$k = e^2/(4\pi\varepsilon_0)$）、つまり $a = a_0$ でなければなりません。そのとき $E = -m_e k^2/(2\hbar^2) = -\hbar^2/(2m_e a_0^2) \approx -13.6$ eV で、見積もりと同じ答えです。

### 長さを $a_0$、エネルギーを 13.6 eV で測る

これからの計算を見やすくするため、長さを $a_0$ を単位に、エネルギーを $\hbar^2/(2m_e a_0^2) \approx 13.6$ eV（**リュードベリ・エネルギー**。第1部 第2回の $R_\infty hc$）を単位に測ります。$\rho = r/a_0$、$\varepsilon = E/(13.6\ \mathrm{eV})$ とおき、距離の式を $\hbar^2/(2m_e a_0^2)$ で割ると、$e^2/(4\pi\varepsilon_0) = \hbar^2/(m_e a_0)$ なので

$$
-\frac{d^2u}{d\rho^2} + \left[-\frac{2}{\rho} + \frac{\ell(\ell+1)}{\rho^2}\right]u = \varepsilon\,u
$$

と、定数の入らない式になります。どの定数もこの式から消えたので、「水素原子の答えは、$a_0$ と 13.6 eV を単位にすれば、ただの数」です。

## 距離の式を数値で解く

### 差分法

第16回の球の箱と同じく、第1部 第8回「シュレーディンガー方程式をコンピュータで解く」の差分法で解きます。違いは2つです。

- 外側に壁がないので、十分に遠い $r_{\max}$ に仮の壁（$u = 0$）を置く。閉じこめられた状態の $u$ は遠くで急に小さくなるので、$r_{\max}$ を十分大きくとれば、仮の壁はほとんど効かない
- 位置エネルギーにクーロンの項 $-e^2/(4\pi\varepsilon_0 r)$ を足す。$r = 0$ では無限大になるが、点は $r_1 = \Delta r$ から置くので、割り算の問題は起きない

```python
def hydrogen_levels(ell, N, r_max=4.0, n_states=3):
    """水素原子の、角運動量 ℓ の下から n_states 個のエネルギー [eV] と u（各点の値）。
    0 < r < r_max [nm] を N 個の内側の点に区切る（両端で u = 0）"""
    dr = r_max / (N + 1)
    r_in = np.arange(1, N + 1) * dr                 # 内側の点 [nm]
    V_eff = -k_e2 / r_in + C_e * ell * (ell + 1) / r_in**2
    diag = 2 * C_e / dr**2 + V_eff
    off = np.full(N - 1, -C_e / dr**2)
    E, vecs = eigh_tridiagonal(diag, off, select="i", select_range=(0, n_states - 1))
    return E, r_in, vecs / np.sqrt(dr)              # u を ∫|u|² dr = 1 にそろえる [nm^(-1/2)]

E_ell0, r_in, u_ell0 = hydrogen_levels(0, 4000)
for k, E in enumerate(E_ell0, start=1):
    print(f"ℓ = 0 の下から {k} 番目：E = {E:.4f} eV、E × {k}² = {E * k**2:.4f} eV")
```

下から3つのエネルギーは約 $-13.60$、$-3.40$、$-1.51$ eV で、$k^2$ を掛けるとどれも約 $-13.60$ eV になります。$E = -13.6\ \mathrm{eV}/k^2$ と、第1部 第2回のボーアの式の形がそのまま出てきました。

### 刻みを変えると、答えはどう変わるか

点の数 $N$ を変えて、いちばん低いエネルギーが $-13.6057$ eV（$-\hbar^2/(2m_e a_0^2)$、上で計算した値）にどう近づくかを見ます。

```python
E1_exact = -C_e / (a0 / nm)**2                      # -ħ²/(2m_e a0²) [eV]
print(f"式の値：{E1_exact:.6f} eV")
for N in [1000, 2000, 4000, 8000]:
    E_num = hydrogen_levels(0, N, n_states=1)[0][0]
    dr = 4.0 / (N + 1)
    print(f"N = {N:5d}（Δr = {dr * 1e3:.2f} pm）：{E_num:.6f} eV、ずれ {E_num - E1_exact:+.2e} eV")
```

点を2倍にする（$\Delta r$ を半分にする）ごとに、ずれがおよそ 1/4 になります。第1部 第8回と同じく、ずれは $\Delta r^2$ に比例しています。$N = 4000$（$\Delta r = 1$ pm、$a_0$ の 50 分の 1 ほど）で、ずれは 0.001 eV ほど、相対的には 1 万分の 1 ほどです。

### やってみよう

`hydrogen_levels(0, 4000, r_max=4.0, n_states=5)` の `r_max` を `1.0` や `0.5` に変えて、下から5つのエネルギーを $-13.6/k^2$ と比べてみましょう。どの状態から先に合わなくなるでしょうか。それはなぜでしょうか（ヒント：エネルギーの高い状態ほど、電子は遠くまで広がっています）。

## 3つの量子数 $n$・$\ell$・$m$ と、縮退

### $\ell$ を変えても、同じエネルギーが並ぶ

$\ell = 0, 1, 2, 3$ のそれぞれについて、下からいくつかのエネルギーを求め、$-13.6\ \mathrm{eV}/n^2$ と比べます。

```python
levels_H = {}                                       # ℓ ごとのエネルギー [eV]
for ell in range(4):
    E_list = hydrogen_levels(ell, 6000, r_max=6.0, n_states=5 - ell)[0]
    levels_H[ell] = E_list
    text = "  ".join(f"{E:8.4f}" for E in E_list)
    print(f"ℓ = {ell}：{text}")
print("−13.6/n² eV（n = 1〜5）：", "  ".join(f"{E1_exact / n**2:8.4f}" for n in range(1, 6)))
```

並べてみると

- $\ell = 0$ のエネルギーは $-13.6/n^2$ の $n = 1, 2, 3, \dots$
- $\ell = 1$ のエネルギーは $n = 2, 3, 4, \dots$（$n = 1$ の $-13.6$ eV は無い）
- $\ell = 2$ のエネルギーは $n = 3, 4, \dots$、$\ell = 3$ は $n = 4, 5, \dots$

になっています。$\ell$ が違っても、$-13.6/n^2$ のどれかと同じエネルギーが出てきて、ただ、$\ell$ が大きいほど下のほうの $n$ が欠けています。まとめると、エネルギーは

$$
E_n = -\frac{\hbar^2}{2m_e a_0^2}\,\frac{1}{n^2} \approx -\frac{13.6\ \mathrm{eV}}{n^2}, \qquad n = 1, 2, 3, \dots
$$

で、$\ell$ は $0, 1, \dots, n - 1$ の値をとれる（**$\ell < n$**）、という決まりです。式で解いてこうなることは、級数を使う長い計算で示されます（結果だけ使います。数値では、いま確かめました）。$n$ を **主量子数** といいます。

なぜ $\ell < n$ なのかは、$u$ の節の数で見ると分かります。1次元の井戸では、下から $k$ 番目の状態は節（$u = 0$ になる点、両端は除く）を $k - 1$ 個もちました（第1部 第6回・第8回）。水素では、節の数を $n_r$（$= 0, 1, 2, \dots$）とすると

$$
n = n_r + \ell + 1
$$

です。節が 0 個でも、$\ell$ が大きければ $n$ は $\ell + 1$ 以上になります。数値の $u$ で節を数えて確かめます。

```python
def count_nodes(u, tol=1e-6):
    """u の符号が変わる回数（両端と、ほとんど 0 の所は除く）"""
    s = np.sign(u[np.abs(u) > tol * np.abs(u).max()])
    return int(np.sum(s[1:] != s[:-1]))

print(" ℓ   下から   E [eV]    n = √(13.6/|E|)   節の数 n_r   n_r + ℓ + 1")
for ell in range(3):
    E_list, r_tmp, u_tmp = hydrogen_levels(ell, 6000, r_max=6.0, n_states=3)
    for k in range(3):
        n_from_E = np.sqrt(E1_exact / E_list[k])
        nr = count_nodes(u_tmp[:, k])
        print(f"{ell:2d}   {k + 1:4d}    {E_list[k]:8.4f}   {n_from_E:8.3f}          {nr:3d}          {nr + ell + 1:3d}")
```

エネルギーから求めた $n$ と、$n_r + \ell + 1$ が一致しました。

**番号の付け方の注意**：第16回の球の箱では「1s・1p・1d」のように、同じ $\ell$ の中で下から数えた番号を付けました（第16回で、第18回とは番号の付け方が違うと断っていました）。水素では、主量子数 $n$ を使って「1s・2s・2p・3s・3p・3d・…」と書きます。p（$\ell = 1$）は $n = 2$ から、d（$\ell = 2$）は $n = 3$ から始まるので、水素には「1p」や「2d」はありません。

### 状態の数を数える：$n^2$ 個

1つの $n$ に、どれだけの状態があるかを数えます。$\ell$ は $0$ から $n - 1$ まで、それぞれの $\ell$ に $m = -\ell, \dots, \ell$ の $2\ell + 1$ 個（第17回）があり、どれも同じエネルギー $E_n$ です。

$$
\sum_{\ell = 0}^{n-1}(2\ell + 1) = 1 + 3 + 5 + \dots + (2n - 1) = n^2
$$

```python
print(" n   状態の (ℓ, m) の組                             数   n²")
for n in range(1, 5):
    states = [(ell, m) for ell in range(n) for m in range(-ell, ell + 1)]
    shown = ", ".join(f"({l},{m:+d})" for l, m in states[:9]) + (" …" if len(states) > 9 else "")
    print(f"{n:2d}   {shown:46s} {len(states):3d}  {n**2:3d}")
```

$n = 1$ は 1 個（1s）、$n = 2$ は 4 個（2s が1個、2p が3個）、$n = 3$ は 9 個、$n = 4$ は 16 個です。同じエネルギーの状態が $n^2$ 個あります（$n^2$ 重に **縮退** している、といいます）。

実際の電子には、もう1つ、**スピン** という向きの自由度が2通りあるので、状態の数は $2n^2$ 個になります（2, 8, 18, 32）。スピンは第19回「小さな磁石としての電子（スピン）」で扱います。この回ではスピンは考えません。

3つの量子数をまとめます。

| 記号 | 名前 | とれる値 | 何を表すか |
|---|---|---|---|
| $n$ | 主量子数 | $1, 2, 3, \dots$ | エネルギー $E_n = -13.6\ \mathrm{eV}/n^2$ と、広がりの大きさ |
| $\ell$ | 方位量子数 | $0, 1, \dots, n - 1$ | 角運動量の大きさ $L^2 = \ell(\ell+1)\hbar^2$ と、形（s・p・d・…） |
| $m$ | 磁気量子数 | $-\ell, \dots, \ell$ | 角運動量の $z$ 成分 $L_z = m\hbar$ と、形の向き |

### エネルギーの段を、$\ell$ ごとに並べる

第16回の球の箱の図と同じ形で、$\ell$ ごとに列を分けて描きます。

```python
letters = "spdfg"
fig, ax = plt.subplots(figsize=(8, 6))
for ell, E_list in levels_H.items():
    for k, E in enumerate(E_list):
        n = k + ell + 1
        ax.hlines(E, ell - 0.3, ell + 0.3, lw=2, color=f"C{ell}")
        ax.text(ell + 0.33, E, f"{n}{letters[ell]}（{2 * ell + 1}）", va="center", fontsize=9)
for n in range(1, 6):
    ax.axhline(E1_exact / n**2, color="gray", lw=0.5, ls="--")
ax.set_xticks(range(4))
ax.set_xticklabels([f"ℓ = {l}（{letters[l]}）" for l in range(4)])
ax.set_xlim(-0.5, 4.0)
ax.set_ylabel("エネルギー [eV]")
ax.set_title("水素原子のエネルギーの段（数値で解いた値、かっこの中は 2ℓ+1）")
plt.show()
```

第16回の球の箱では、$\ell$ が大きいほどエネルギーが上がり、段は $\ell$ ごとにばらばらでした。水素では、違う $\ell$ の段が、横の点線（$-13.6/n^2$）の上にきれいにそろっています。

これは、位置エネルギーがちょうど $1/r$ の形をしているから起きる、特別なそろい方です（$m$ についての縮退は、第17回で見たとおり、どんな中心力でも起きます。$\ell$ についての縮退は、中心力の中でも $1/r$ のような特別な形のときだけ起きます。ほかには、ばねの位置エネルギー $\propto r^2$ もそうです）。その裏には、角運動量のほかにもう1つ保存する量（**ルンゲ＝レンツ・ベクトル**。古典力学では、惑星の楕円軌道の向きが変わらないことに当たります）があるという、隠れた対称性があります（名前だけ挙げておきます）。ただし、このそろい方が正確に成り立つのは、この回のように、光の速さよりずっと遅いとして（非相対論）、スピンを考えない範囲です。細かく見ると、相対論の効果とスピンのために、同じ $n$ でも段はわずかに分かれます（後で出てくる微細構造）。電子が2個以上ある原子では、ほかの電子が原子核の電気を一部さえぎるので、電子の感じる位置エネルギーが $1/r$ の形からずれ、同じ $n$ でも $\ell$ によってエネルギーが分かれます。それが周期表の並び方に効いてきます（第23回「たくさんの電子をもつ原子と周期表」で扱います）。

また、磁場の中に置くと、$m$ の違う状態のエネルギーが少しずつ分かれます（$m$ が「磁気」量子数と呼ばれる理由です。スピンも効くので、くわしくは第19回）。

### やってみよう

`levels_H` を作るセルの `range(4)` と `n_states=5 - ell` を、`range(5)` と `n_states=6 - ell` に変え、`r_max=6.0` を `r_max=10.0`、`6000` を `10000` にして、$n = 6$ まで（$\ell = 4$、g も）の段を出してみましょう。そろい方は続くでしょうか。

## 式で書ける答え：$R_{n\ell}(r)$

距離の部分 $R_{n\ell}(r)$ は、式でも書けることが知られています（**ラゲールの陪多項式** という多項式と $e^{-r/(na_0)}$ の積です。結果だけ使います）。$n = 1, 2, 3$ を表にします（$\rho = r/a_0$、$\int_0^\infty R^2r^2\,dr = 1$ に規格化）。

| 状態 | $n$ | $\ell$ | $R_{n\ell}(r)$ |
|---|---|---|---|
| 1s | 1 | 0 | $\dfrac{2}{a_0^{3/2}}\,e^{-\rho}$ |
| 2s | 2 | 0 | $\dfrac{1}{\sqrt2\,a_0^{3/2}}\left(1 - \dfrac{\rho}{2}\right)e^{-\rho/2}$ |
| 2p | 2 | 1 | $\dfrac{1}{2\sqrt6\,a_0^{3/2}}\,\rho\,e^{-\rho/2}$ |
| 3s | 3 | 0 | $\dfrac{2}{3\sqrt3\,a_0^{3/2}}\left(1 - \dfrac{2\rho}{3} + \dfrac{2\rho^2}{27}\right)e^{-\rho/3}$ |
| 3p | 3 | 1 | $\dfrac{8}{27\sqrt6\,a_0^{3/2}}\,\rho\left(1 - \dfrac{\rho}{6}\right)e^{-\rho/3}$ |
| 3d | 3 | 2 | $\dfrac{4}{81\sqrt{30}\,a_0^{3/2}}\,\rho^2\,e^{-\rho/3}$ |

読み取れることがあります。

- $e^{-\rho/n}$ の形で遠くで小さくなるので、$n$ が大きいほど遠くまで広がる
- $\rho^\ell$ が掛かっているので、$\ell \ge 1$ では中心の近くで 0 に近づく（第16回で見た $u \propto r^{\ell+1}$）。$\ell = 0$（s）だけが、中心で 0 でない
- かっこの中の多項式が 0 になる所が節で、その数は $n - \ell - 1$ 個

SymPy には、この $R_{n\ell}$ を作る関数 `sympy.physics.hydrogen.R_nl(n, ℓ, r)` があります（長さの単位は $a_0$）。これが、上の定数の入らない距離の式 $-u'' + [-2/\rho + \ell(\ell+1)/\rho^2]u = \varepsilon u$ を、$\varepsilon = -1/n^2$ で満たすことを確かめます。

```python
from sympy.physics.hydrogen import R_nl             # 水素原子の距離の部分（長さの単位は a0）

rho = sp.symbols("rho", positive=True)
print(" n  ℓ   R_nl(ρ)                                       (Hu)/u   規格化 ∫R²ρ²dρ")
for n in range(1, 5):
    for ell in range(n):
        R_expr = R_nl(n, ell, rho)
        u_expr = rho * R_expr
        Hu = -sp.diff(u_expr, rho, 2) + (-2 / rho + ell * (ell + 1) / rho**2) * u_expr
        eps_val = sp.simplify(Hu / u_expr)
        norm = sp.integrate(R_expr**2 * rho**2, (rho, 0, sp.oo))
        print(f"{n:2d} {ell:2d}   {str(sp.simplify(R_expr)):46s} {str(eps_val):7s}  {norm}")
```

どれも $(Hu)/u$ が $-1/n^2$ で、$\ell$ によりません。規格化もできています。表の式と見比べてみてください（SymPy は式をまとめ方の違う形で表示することがあります）。

## 電子はどの距離にいるか：$r^2|R|^2$ と $\langle r\rangle$

### 距離の分布

第16回で見たように、$|u|^2 = r^2|R|^2$ が「原子核からの距離が $r$ と $r + dr$ の間に見つかる確率」を $dr$ で割ったもの（距離の確率密度）です。第1部 第5回で結果だけ使った 1s の $P(r) = 4r^2e^{-2r/a_0}/a_0^3$ は、$r^2R_{10}^2$ そのものです。$n = 1, 2, 3$ のすべての状態で描きます。SymPy の式を、NumPy で計算できる関数に直して使います（`sp.lambdify`）。

```python
def R_numeric(n, ell):
    """R_nℓ(ρ) を NumPy の関数にする（ρ = r/a0、値の単位は a0^(-3/2)）"""
    return sp.lambdify(rho, R_nl(n, ell, rho), "numpy")

rho_grid = np.linspace(0, 40, 4001)                 # r / a0
fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
for ax, n in zip(axes, [1, 2, 3]):
    for ell in range(n):
        P = rho_grid**2 * R_numeric(n, ell)(rho_grid)**2      # r²R² [1/a0]
        mean_r = trapezoid(rho_grid * P, rho_grid)
        ax.plot(rho_grid, P, color=f"C{ell}", lw=2, label=rf"{n}{letters[ell]}（$\langle r\rangle$ = {mean_r:.1f} a0）")
        ax.axvline(mean_r, color=f"C{ell}", ls=":", lw=1)
    ax.axvline(n**2, color="k", ls="--", lw=1, label=f"ボーアの円の半径 n²a0 = {n**2} a0")
    ax.set_xlim(0, 6 * n**2 if n < 3 else 30)
    ax.set_xlabel("原子核からの距離 r [a0]（a0 ≈ 0.0529 nm）")
    ax.set_title(f"n = {n}")
    ax.legend(fontsize=9)
    ax.grid(True)
axes[0].set_ylabel(r"距離の確率密度 $r^2|R|^2$ [1/a0]")
plt.tight_layout()
plt.show()
```

結果を読みます。

- 1s は $r = a_0$ でいちばん大きく、平均の距離は $\langle r\rangle = 1.5\,a_0$（第1部 第5回と同じ）
- $n$ が大きいほど遠くまで広がる。おおよそ $n^2 a_0$ の所に分布の中心がある
- 2s は山が2つ、3s は3つあり、谷（節）が $n - \ell - 1$ 個ある
- 同じ $n$ では、$\ell$ が大きいほど山が1つにまとまる。$\ell = n - 1$（1s・2p・3d）は山が1つで、その山の位置は、ちょうどボーアの模型の円の半径 $n^2 a_0$ にある

最後の点は、ボーアの模型がまったくの見当外れではなかったことを示しています。ただし、量子力学では電子はその半径の円の上にいるのではなく、その前後に広く分布しています。

### 平均の距離 $\langle r\rangle$

平均の距離は、式で

$$
\langle r\rangle = \int_0^\infty r\cdot r^2|R_{n\ell}|^2\,dr = \frac{a_0}{2}\bigl[3n^2 - \ell(\ell+1)\bigr]
$$

になることが知られています（結果だけ使います）。差分法の $u$ から数値で求めて比べます。

```python
print(" 状態    差分法 ⟨r⟩ [nm]   式 (a0/2)(3n² − ℓ(ℓ+1)) [nm]")
for ell in range(3):
    E_list, r_tmp, u_tmp = hydrogen_levels(ell, 6000, r_max=6.0, n_states=3)
    for k in range(3):
        n = k + ell + 1
        mean_num = trapezoid(r_tmp * u_tmp[:, k]**2, r_tmp)
        mean_formula = a0 / nm / 2 * (3 * n**2 - ell * (ell + 1))
        print(f"  {n}{letters[ell]}      {mean_num:.5f}            {mean_formula:.5f}")
```

差分法と式が、4けたほどで合っています。$\langle r\rangle$ はおよそ $n^2$ に比例して大きくなり、$n = 3$ では 0.7 nm ほどです。エネルギーの高い（$n$ の大きい）水素原子ほど、大きな原子です。

### やってみよう

距離の分布の図のセルで、`[1, 2, 3]` を `[2, 3, 4]` に変えて、$n = 4$（4s・4p・4d・4f）の分布を描いてみましょう（`ax.set_xlim` の範囲も広げましょう）。山の数と、4f の山の位置（$16\,a_0$ の近くか）を確かめてください。

## 軌道の形：距離の部分と向きの部分を掛ける

### $|\psi|^2 = |R_{n\ell}|^2\,|Y_\ell^m|^2$ の切り口

波動関数は $\psi_{n\ell m} = R_{n\ell}(r)\,Y_\ell^m(\theta, \phi)$ です。第17回で描いた $Y_\ell^m$ は形の「向き」の部分だけでした。距離の部分を掛けて、電子が見つかる確率の密度 $|\psi|^2$ を描きます。$|Y_\ell^m|^2$ は $\phi$ によらない（第17回）ので、$|\psi|^2$ は $z$ 軸のまわりに回しても同じ形です。$x$–$z$ の面での切り口を描けば十分です。

球面調和関数は、第17回と同じく、SciPy の版によって名前と引数の順番が違うので、使える方を選ぶ関数 `Ylm` を作ります。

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

# 確かめ：Y_1^0 = √(3/4π) cosθ（第17回の表）
print(f"Y_1^0(θ = 0.7) = {Ylm(1, 0, 0.7, 0.0).real:.6f}、表の式 {np.sqrt(3 / (4 * np.pi)) * np.cos(0.7):.6f}")
```

```python
def psi_density_xz(n, ell, m, half_width):
    """x-z 面（y = 0）での |ψ_nℓm|²（長さの単位は a0）"""
    xs = np.linspace(-half_width, half_width, 301)
    X, Z = np.meshgrid(xs, xs)
    r = np.sqrt(X**2 + Z**2) + 1e-12
    theta = np.arccos(Z / r)
    R = R_numeric(n, ell)(r)
    return xs, np.abs(R * Ylm(ell, m, theta, 0.0))**2

states = [(1, 0, 0), (2, 0, 0), (2, 1, 0), (2, 1, 1),
          (3, 1, 0), (3, 2, 0), (3, 2, 1), (3, 2, 2)]
fig, axes = plt.subplots(2, 4, figsize=(15, 7.5))
for ax, (n, ell, m) in zip(axes.flat, states):
    w = 3 * n**2                                    # 描く範囲 [a0]（n² に比例して広げる）
    xs, dens = psi_density_xz(n, ell, m, w)
    ax.imshow(dens**0.25, extent=[-w, w, -w, w], origin="lower", cmap="magma")   # 1/4 乗で、薄い所も見えるようにする
    ax.set_title(f"{n}{letters[ell]}、m = {m}")
    ax.set_xlabel("x [a0]")
    ax.set_ylabel("z [a0]")
plt.suptitle("水素原子の電子の確率密度 |ψ|² の x-z 面での切り口（明るいほど見つかりやすい。明るさは |ψ|² の 1/4 乗、範囲は n ごとに違う）")
plt.tight_layout()
plt.show()
```

明るさを $|\psi|^2$ そのものにすると、s の状態は原子核の位置の値がとても大きく、外側の薄い所が見えなくなるので、$|\psi|^2$ の 1/4 乗で塗っています（明るい・暗いの順番は変わりません）。

- 1s は丸い1つの塊、2s は中心の塊の外側に、もう1つの殻（球の形の節面で分かれる）があります
- 2p（$m = 0$）は $z$ の向きの2つの塊で、$x$–$y$ の面（$z = 0$）が節面です。2p（$m = 1$）は $z$ 軸のまわりのドーナツの切り口です（第17回の $|Y_1^{\pm1}|^2$）
- 3p は、2p の形にさらに球の形の節面が1つ加わります。3d の3つは、第17回の d の向きの形に、距離の広がりが付いたものです

節の数を数えると、球の形の節面が $n - \ell - 1$ 個、向きの節（平面や円錐の面）が $\ell$ 個で、合わせて $n - 1$ 個です。1次元の井戸で「エネルギーが上がるほど節が増える」のと同じく、水素でも $n$ が上がるほど節が増えます。

化学の教科書の $p_x$・$p_y$ のような「2つの塊」の形は、第17回で見たように、$m = +1$ と $m = -1$ を足し合わせて実数にしたものです。同じエネルギーの状態を足し合わせたものなので、やはり $E_n$ の状態です。

### 確率の雲を点で描く

確率の密度を、別の描き方でも見ます。$|\psi|^2$ に従って、電子が見つかる場所をでたらめに選んで点を打ちます。何度も測ったときに電子が見つかる場所を、点の集まりとして描くことになります。距離 $r$ は $r^2|R|^2$ に、角 $\theta$ は $|Y|^2\sin\theta$ に比例する確率で選び、$\phi$ は一様に選びます（どれも、細かい格子の上で、確率に比例した重みで `rng.choice` で選びます）。乱数は固定します。

```python
rng = np.random.default_rng(0)                      # 乱数を固定する

def sample_points(n, ell, m, n_points=4000):
    """|ψ_nℓm|² に従って点を選び、(x, y, z) [a0] を返す"""
    r_g = np.linspace(0, 6 * n**2, 6001)
    p_r = r_g**2 * R_numeric(n, ell)(r_g)**2
    th_g = np.linspace(0, np.pi, 2001)
    p_th = np.abs(Ylm(ell, m, th_g, 0.0))**2 * np.sin(th_g)
    r_pts = rng.choice(r_g, size=n_points, p=p_r / p_r.sum())
    th_pts = rng.choice(th_g, size=n_points, p=p_th / p_th.sum())
    ph_pts = rng.uniform(0, 2 * np.pi, n_points)
    return (r_pts * np.sin(th_pts) * np.cos(ph_pts), r_pts * np.sin(th_pts) * np.sin(ph_pts), r_pts * np.cos(th_pts))

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
circle = np.linspace(0, 2 * np.pi, 200)
for ax, (n, ell, m) in zip(axes, [(1, 0, 0), (2, 1, 0), (3, 2, 0)]):
    x_p, y_p, z_p = sample_points(n, ell, m)
    ax.plot(x_p, z_p, ".", ms=1.5, alpha=0.4)
    ax.plot(n**2 * np.cos(circle), n**2 * np.sin(circle), "r--", lw=1.5, label=f"ボーアの円（半径 {n**2} a0）")
    w = 4 * n**2
    ax.set_xlim(-w, w)
    ax.set_ylim(-w, w)
    ax.set_aspect("equal")
    ax.set_xlabel("x [a0]")
    ax.set_ylabel("z [a0]")
    ax.set_title(f"{n}{letters[ell]}、m = {m}：見つかる場所 4000 点（x-z 面に投影）")
    ax.legend(loc="upper right", fontsize=9)
plt.tight_layout()
plt.show()
```

点の集まりは、ぼんやりした **確率の雲** です。1s の雲は丸く、ボーアの円（赤い点線）の内側にも外側にも広がっています。2p や 3d の雲は、角運動量のために形が向きをもっています（ここでは3次元の点を $x$–$z$ の面に重ねて描いているので、切り口の図とは少し違って見えます）。どの点も「1回測ったら、そこに見つかった」というだけで、電子が点から点へ道筋をたどって動いているわけではありません。

### やってみよう

確率の雲のセルで、`[(1, 0, 0), (2, 1, 0), (3, 2, 0)]` を `[(2, 0, 0), (2, 1, 1), (3, 2, 2)]` に変えてみましょう。2s の内側の小さな塊や、$m = 1$ のドーナツは、点の集まりでどう見えるでしょうか（ドーナツは $x$–$y$ の面に投影して `ax.plot(x_p, y_p, ...)` とすると、輪の形が見えます）。

## ボーアの模型と、どこが同じでどこが違うか

ここまで分かったことを、第1部 第2回のボーアの模型と並べます。

| | ボーアの模型（1913 年） | 量子力学（シュレーディンガー方程式） |
|---|---|---|
| エネルギー | $E_n = -13.6\ \mathrm{eV}/n^2$ | 同じ $E_n = -13.6\ \mathrm{eV}/n^2$ |
| 電子のいる所 | 半径 $n^2a_0$ の決まった円の上 | 決まった道筋はなく、確率の雲として広がる。1s の平均の距離は $1.5a_0$ |
| 1つのエネルギーの状態の数 | 1つ（円の大きさで決まる） | $n^2$ 個（$\ell = 0, \dots, n-1$、$m = -\ell, \dots, \ell$）、スピンを入れると $2n^2$ 個 |
| いちばん低い状態の角運動量 | $L = \hbar$（円を回っている） | $L = 0$（1s は $\ell = 0$ で、回っていない。形は丸い） |
| 原子の形 | 平らな円 | 1s は丸い。p や d は向きのある形 |
| 2個以上の電子をもつ原子 | うまく扱えない | 同じ方程式で扱える（第23回） |

エネルギーが一致するのは、水素（$1/r$ の位置エネルギー、電子が1個）の特別な事情です。ボーアの模型は、エネルギーを当てたことで、量子力学への大事な一歩になりましたが、原子の「形」と「状態の数」は量子力学で初めて正しく分かりました。状態の数 $2n^2$（2, 8, 18, 32）は、周期表の行の長さ（2, 8, 8, 18, 18, 32, 32）に現れます（第23回で、なぜこの並びになるかを見ます）。

1s で角運動量が 0 というのは、古典的な「回る電子」の絵とはまったく違います。古典力学で角運動量 0 の運動は、中心を通ってまっすぐ行き来する運動で、原子核にぶつかってしまいます。量子力学の 1s の電子は、どこか1つの道筋を動いているのではなく、丸い雲として、原子核の近くにも遠くにも同時に広がった状態です。

## 水素のスペクトル：エネルギーの差が光の色になる

### 系列

第1部 第2回で見たように、電子がエネルギー $E_{n_2}$ の状態から低い $E_{n_1}$ の状態に移るとき、差のエネルギーをもつ光子を1個出します。

$$
\frac{hc}{\lambda} = E_{n_2} - E_{n_1} = 13.6\ \mathrm{eV}\left(\frac{1}{n_1^2} - \frac{1}{n_2^2}\right)
$$

行き先 $n_1$ ごとに、線の組を **系列** と呼びます。$n_1 = 1$ がライマン系列（紫外線）、$n_1 = 2$ がバルマー系列（目に見える光を含む）、$n_1 = 3$ がパッシェン系列（赤外線）です。

### 陽子も少し動く：換算質量

ここまで陽子は動かないとしてきましたが、実際は、電子と陽子が2人で、共通の重心のまわりを動きます。2体の問題は、重心の動きと、相手から見た動きに分けられ、相手から見た動きは、質量を **換算質量**

$$
\mu = \frac{m_e m_p}{m_e + m_p} = \frac{m_e}{1 + m_e/m_p}
$$

に置きかえた1体の問題になります（第17回の一酸化炭素の回転でも使いました。結果だけ使います）。距離の式の $m_e$ を $\mu$ に置きかえるだけなので、エネルギーは $\mu/m_e$ 倍になり、$a_0$ は $m_e/\mu$ 倍になります。$\mu/m_e \approx 0.99946$ で、違いは 0.05 % ほどです。第1部 第2回で、水素のリュードベリ定数を $R_{\mathrm{H}} = R_\infty/(1 + m_e/m_p)$ と補正したのは、この換算質量の効果でした。

```python
mu_ratio = 1 / (1 + m_e / m_p)                      # μ / m_e
Ry_H = Ry_eV * mu_ratio                             # 換算質量を入れた 13.6 eV [eV]
print(f"μ / m_e = {mu_ratio:.6f}")
print(f"陽子が動かないとき：13.6 eV → {Ry_eV:.5f} eV、換算質量を入れると {Ry_H:.5f} eV")

def wavelength_nm(n1, n2, Ry=Ry_H):
    """n2 → n1 で出る光の、真空中の波長 [nm]"""
    dE = Ry * (1 / n1**2 - 1 / n2**2) * e           # 光子のエネルギー [J]
    return h * c / dE / nm

series = {1: "ライマン系列", 2: "バルマー系列", 3: "パッシェン系列"}
for n1, name in series.items():
    lams = [wavelength_nm(n1, n2) for n2 in range(n1 + 1, n1 + 5)]
    limit = wavelength_nm(n1, np.inf)
    print(f"{name}（→ n = {n1}）：" + "、".join(f"{lam:.2f}" for lam in lams) + f" nm …、限界 {limit:.2f} nm")
```

`np.inf`（無限大）を入れると $1/n_2^2 = 0$ で、**系列の限界**（$n_2 \to \infty$ の線）になります。ライマン系列の限界 91.18 nm は、1s の電子を原子の外へ取り出すのに要るエネルギー（**イオン化エネルギー**、約 13.6 eV）の光子の波長です。

図にします。横軸は波長の対数で、目に見える範囲（約 380〜780 nm）に色を付けます。

```python
fig, ax = plt.subplots(figsize=(12, 3.2))
ax.axvspan(380, 780, color="gold", alpha=0.25, label="目に見える範囲（約 380〜780 nm）")
for n1, name in series.items():
    for n2 in range(n1 + 1, n1 + 15):
        ax.axvline(wavelength_nm(n1, n2), ymin=0.05, ymax=0.7, color=f"C{n1 - 1}", lw=1.2,
                   label=name if n2 == n1 + 1 else None)
ax.set_xscale("log")
ax.set_xlim(80, 2000)
ax.set_yticks([])
ax.set_xlabel("波長 λ [nm]（対数の目盛り）")
ax.set_title("水素原子が出す光の線（3つの系列）")
ax.legend(loc="upper center", ncol=4, fontsize=9)    # 凡例は線にかからないよう上にまとめる
plt.show()
```

どの系列も、$n_2$ が大きくなるほど線の間隔がつまり、系列の限界に近づきます。目に見える範囲に入るのは、バルマー系列の最初の数本だけです。

### 観測と比べる

計算した波長を、測られた波長と比べます。比べる値は、アメリカの国立標準技術研究所（NIST）の原子の線の表の値です。

- ライマン α（$2 \to 1$）：真空中で 121.5668 nm
- バルマー系列の $3 \to 2$（Hα）、$4 \to 2$（Hβ）、$5 \to 2$（Hγ）、$6 \to 2$（Hδ）：空気中で 656.2852、486.1362、434.0462、410.174 nm

目に見える光は空気中で測ることが多く、空気の屈折率（約 1.000277。15 ℃・1 気圧の乾いた空気で、目に見える光では波長によって 1.000276〜1.000282 ほどと、わずかに変わる）の分だけ、真空中より波長が短くなります（第1部 第2回でも触れました）。そこで、計算した真空中の波長を屈折率で割って比べます。陽子が動かないとした値（$\mu$ を $m_e$ にした値）も並べます。

```python
n_air = 1.000277                                    # 空気の屈折率（目に見える光でのおおよその値）
observed = [("ライマン α", 1, 2, 121.5668, "真空"),
            ("Hα", 2, 3, 656.2852, "空気"), ("Hβ", 2, 4, 486.1362, "空気"),
            ("Hγ", 2, 5, 434.0462, "空気"), ("Hδ", 2, 6, 410.174, "空気")]
print(" 線          観測 [nm]     計算（換算質量）   ずれ          計算（陽子が動かない）  ずれ")
for name, n1, n2, lam_obs, medium in observed:
    div = n_air if medium == "空気" else 1.0
    lam_mu = wavelength_nm(n1, n2) / div
    lam_inf = wavelength_nm(n1, n2, Ry=Ry_eV) / div
    print(f" {name:8s}  {lam_obs:9.4f}（{medium}）  {lam_mu:9.4f}      {(lam_mu - lam_obs) / lam_obs:+.1e}     "
          f"{lam_inf:9.4f}           {(lam_inf - lam_obs) / lam_obs:+.1e}")
```

結果を読みます。

- 換算質量を入れた計算は、観測と 10 万分の 1 ほど（$10^{-5}$）の違いで合う。紫外線のライマン α は、空気の屈折率を使わずに比べられ、ずれは $1.4\times10^{-5}$ ほど
- 陽子が動かないとした計算は、どの線も $5\times10^{-4}$（0.05 %）ほど短くなりすぎる。Hα なら 0.36 nm で、分光器ではっきり分かる違い

10 万分の 1 ほど残るずれは、この回の計算に入っていない、さらに細かい効果から来ています。実際の水素のエネルギーの段は、相対論の効果と電子のスピン（第19回）のために、同じ $n$ の中でもわずかに分かれています（**微細構造**。$n = 2$ の 2p の中の分かれで約 $4.5\times10^{-5}$ eV（周波数にして約 11 GHz）、段の差 10 eV の 20 万分の 1 ほど）。さらにそれより小さな分かれ（**ラム・シフト**）もあり、それを説明するには、光（電磁場）そのものも量子として扱う理論が要ります。上の表の観測値は、そのように分かれた何本かの線のうちいちばん強いものなので、ぴったり1つの値として比べられるのは、この回の精度まで、ということです（バルマー系列のずれには、空気の屈折率をおおよその値にした分も入っています）。

それでも、ここまでの計算（シュレーディンガー方程式に、クーロンの位置エネルギーを入れただけ）で、光の波長が 10 万分の 1 まで合うというのは、量子力学が原子を正しく扱えていることの強い証拠です。第1部 第4回「シュレーディンガー方程式」で、方程式が正しいと信じられている理由は「そこから出てくる予想（水素原子の光の色など）が実験と合うこと」だと書いたのは、この結果のことです。

### やってみよう

`series` に `4: "ブラケット系列"` を足して、$n_1 = 4$ の線の波長を出してみましょう。どんな光（紫外線・目に見える光・赤外線）でしょうか。

## 実例：星雲の赤い光と、電波で見る大きな水素原子

### 星雲が赤く光るわけ

オリオン座の大星雲のような、星が生まれている場所のガスの雲は、写真で赤く写ります。若い熱い星から出る強い紫外線（ライマン系列の限界 91.2 nm より短い波長の光子、つまり 13.6 eV より大きなエネルギーの光子）が、まわりの水素の電子を原子からはぎ取ります（イオン化）。はぎ取られた電子が、また陽子につかまって水素原子に戻るとき、高い $n$ の状態に入り、段を下りながら光子を出していきます。その途中で $n = 3 \to 2$ を通ることが多いので、Hα の 656 nm の赤い光が強く出ます。天体の写真では、Hα の光だけを通すフィルターを使って、こうしたガスの雲を写すことがよくあります。

最後に出るライマン α（121.6 nm、紫外線）は、地球の大気に吸収されて地上には届かないので、人工衛星の望遠鏡で観測します。

### 電波で見る、とても大きな水素原子

同じように電子がつかまるとき、$n = 100$ のようなとても高い状態に入ることもあります。$\langle r\rangle \approx 1.5\,n^2a_0$ なので、$n = 100$ の水素原子の大きさは

```python
for n in [1, 10, 100, 300]:
    size = 1.5 * n**2 * a0 * mu_ratio**-1           # ⟨r⟩（ℓ = 0 のときの目安）[m]（換算質量で a0 は m_e/μ 倍）
    print(f"n = {n:4d}：⟨r⟩ ≈ {size / nm:.4g} nm、E_n = {-Ry_H / n**2:.3e} eV")
```

$n = 100$ では約 0.8 μm（1 mm の 1000 分の 1 ほど）で、ふつうの原子の 1 万倍ほど、細菌ほどの大きさです。このように大きな $n$ の原子を **リュードベリ原子** といいます。地上の空気の中では、ほかの原子とぶつかってすぐに壊れますが、宇宙のガスの雲はとても薄いので、こうした原子が存在できます。

$n = 110 \to 109$ のように、隣り合う大きな $n$ の間の移り変わりでは、エネルギーの差がとても小さく、出る光は電波になります。電波天文学では、このような水素の線（**再結合線**）を電波望遠鏡でとらえて、星の生まれる場所のガスの温度や動きを調べています。周波数は例題3で計算します。

## 例題

### 例題1

数値で解いた $u$（`hydrogen_levels` の3つ目の返り値）を使って、3s・3p・3d の $\langle r\rangle$ と、距離の確率密度 $|u|^2$ がいちばん大きくなる距離を [nm] で求めましょう。$\langle r\rangle$ は式 $\frac{a_0}{2}[3n^2 - \ell(\ell+1)]$ と比べ、3d のいちばん大きくなる距離はボーアの円の半径 $9a_0$ と比べてください。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。NumPy の配列 P がいちばん大きくなる所の、別の配列 r の値を取り出すにはどうすればよいですか。」

### 例題2

重水素（陽子1個と中性子1個からなる原子核をもつ水素。原子核の質量は `const.physical_constants["deuteron mass"][0]`）の Hα（$3 \to 2$）の真空中の波長を、換算質量を使って求め、ふつうの水素の Hα と何 nm 違うかを計算しましょう。1932 年、ユーリー（H. C. Urey）らは、水素のバルマー系列の線のすぐ横に、この違いの分だけずれた弱い線を見つけ、重水素を発見しました。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。換算質量の式 μ = m_e/(1 + m_e/M) で、原子核の質量 M が2倍ほどになると、エネルギーと波長はどちらの向きに変わりますか。」

### 例題3

水素原子の $n = 110 \to 109$ の移り変わりで出る電波の周波数 [MHz] を、換算質量を入れて求めましょう。電波天文学で使われる値 5008.92 MHz と比べてください。また、$n = 110$ の原子の $\langle r\rangle$（$\ell = 0$ として）は何 μm ですか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。2つのエネルギーの段の差 ΔE から、出る光の周波数 f を求める式は何ですか。」

### 例題4

数値で解いた 2s の $u$ の節（$u$ の符号が変わる所）の位置を [nm] で求め、表の式 $R_{20} \propto (1 - \rho/2)$ から分かる節の位置と比べましょう。点の数 $N$ を 2000、4000、8000 と変えて、節の位置がどう変わるかも調べてください。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。配列 u の隣り合う2点で符号が変わる所を見つけたあと、その間の 0 になる位置を、直線で近似して求めるにはどうすればよいですか。」

## この回のポイント

- 水素の電子は、クーロンの位置エネルギー $-e^2/(4\pi\varepsilon_0 r)$ の中の距離の式に従う。閉じこめると上がる運動エネルギーと引力の釣り合いで、原子の大きさ $a_0 = 4\pi\varepsilon_0\hbar^2/(m_e e^2) \approx 0.053$ nm とエネルギー $E_n = -\hbar^2/(2m_e a_0^2n^2) \approx -13.6\ \mathrm{eV}/n^2$ が決まる（差分法でも確かめた）
- 量子数は $n = 1, 2, \dots$、$\ell = 0, \dots, n - 1$、$m = -\ell, \dots, \ell$ で、同じ $E_n$ の状態が $n^2$ 個（スピンを入れて $2n^2$ 個）。$\ell$ によらないのは $1/r$ の位置エネルギーの特別な性質（相対論とスピンを入れるとわずかに分かれる）。電子は決まった円を回るのではなく、$R_{n\ell}Y_\ell^m$ の確率の雲として広がり、平均の距離は $\frac{a_0}{2}[3n^2 - \ell(\ell+1)]$
- エネルギーの差 $hc/\lambda = E_{n_2} - E_{n_1}$ で、ライマン・バルマー・パッシェン系列の波長が出る。換算質量を入れると観測と 10 万分の 1 ほどで合い、残りは微細構造やラム・シフトなど、さらに細かい効果

## 解答

### 例題1の解答

```python
print(" 状態   ⟨r⟩ 数値 [nm]   ⟨r⟩ 式 [nm]   |u|² が最大の距離 [nm]")
for ell in range(3):
    E_list, r_tmp, u_tmp = hydrogen_levels(ell, 6000, r_max=6.0, n_states=3 - ell)
    k = 2 - ell                                     # n = 3 は、ℓ ごとに下から (3 - ℓ) 番目
    P = u_tmp[:, k]**2
    mean_num = trapezoid(r_tmp * P, r_tmp)
    mean_formula = a0 / nm / 2 * (3 * 9 - ell * (ell + 1))
    print(f"  3{letters[ell]}     {mean_num:.4f}          {mean_formula:.4f}         {r_tmp[np.argmax(P)]:.4f}")
print(f"ボーアの円の半径 9 a0 = {9 * a0 / nm:.4f} nm")
```

$\langle r\rangle$ は 3s・3p・3d で $13.5a_0$、$12.5a_0$、$10.5a_0$（約 0.714、0.661、0.556 nm）で、式と合います。$\ell$ が大きいほど平均の距離が少し短くなります。$|u|^2$ がいちばん大きい距離は、3s では外側の山（いちばん大きな山）の位置です。3d では約 0.476 nm で、ボーアの円の半径 $9a_0 \approx 0.476$ nm と、刻み（0.001 nm）の程度で一致します（3d の $r^2R^2 \propto \rho^6e^{-2\rho/3}$ を微分して 0 とおくと $\rho = 9$ です）。

### 例題2の解答

```python
m_d = const.physical_constants["deuteron mass"][0] # 重水素の原子核（重陽子）の質量 [kg]
Ry_D = Ry_eV / (1 + m_e / m_d)                      # 重水素の 13.6 eV [eV]
lam_H = wavelength_nm(2, 3)
lam_D = wavelength_nm(2, 3, Ry=Ry_D)
print(f"水素の Hα：{lam_H:.4f} nm、重水素の Hα：{lam_D:.4f} nm、差 {lam_H - lam_D:.4f} nm")
```

重水素の Hα は約 656.29 nm（真空中）で、水素の 656.47 nm より約 0.18 nm 短くなります。原子核が重いほど換算質量が $m_e$ に近づき、エネルギーの差がわずかに大きくなる（波長が短くなる）ためです。差は波長の 3700 分の 1 ほどで、分光器で分けられる大きさです。重水素は水素の 6400 個に1個ほど（海の水の中の割合）しかないので、線はとても弱く、ユーリーらは重水素を濃くした水素を使って見つけました。

### 例題3の解答

```python
dE_110 = Ry_H * (1 / 109**2 - 1 / 110**2) * e       # [J]
f_110 = dE_110 / h                                  # 周波数 [Hz]
print(f"n = 110 → 109：{f_110 / 1e6:.2f} MHz（電波天文学の値 5008.92 MHz）、波長 {c / f_110 * 100:.2f} cm")
size_110 = 1.5 * 110**2 * a0 / mu_ratio
print(f"n = 110 の ⟨r⟩ ≈ {size_110 * 1e6:.2f} μm")
```

約 5008.92 MHz（波長約 6 cm）で、電波天文学で使われる値と合います。エネルギーの差は $13.6\ \mathrm{eV}\times(1/109^2 - 1/110^2) \approx 2\times10^{-5}$ eV ととても小さく、出るのは電波です。$n = 110$ の原子の $\langle r\rangle$ は約 0.96 μm です。

### 例題4の解答

```python
def node_position(N):
    """数値で解いた 2s の u の節の位置 [nm]（符号が変わる2点の間を直線で近似）"""
    E_list, r_tmp, u_tmp = hydrogen_levels(0, N, n_states=2)
    u2 = u_tmp[:, 1]
    j = np.where(np.sign(u2[:-1]) != np.sign(u2[1:]))[0][0]
    return r_tmp[j] - u2[j] * (r_tmp[j + 1] - r_tmp[j]) / (u2[j + 1] - u2[j])

print(f"式の節の位置 2 a0 = {2 * a0 / nm:.6f} nm")
for N in [2000, 4000, 8000]:
    print(f"N = {N}：節の位置 {node_position(N):.6f} nm")
```

表の式で $1 - \rho/2 = 0$ から $\rho = 2$、つまり節は $r = 2a_0 \approx 0.1058$ nm です。数値の節も約 0.1058 nm で、$N$ を増やすと式の値に近づきます。

次の回：第19回「小さな磁石としての電子（スピン）」
