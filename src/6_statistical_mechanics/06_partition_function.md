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

# 教材6「統計力学」第6回　すべてを1つにまとめる量（分配関数、数学：偏微分を急ぎ足で）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/6_statistical_mechanics/06_partition_function.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

**この回でできるようになること**

- 変数が2つ以上ある関数を、ほかの変数を止めて1つの変数で微分する（偏微分）ことができ、$(\partial U/\partial V)_T$ と $(\partial U/\partial V)_p$ のように、何を止めるかで答えが変わることを SymPy と数で確かめられる
- 分配関数 $Z$ から、平均エネルギー $U = -\partial\ln Z/\partial\beta$、比熱、エネルギーのゆらぎ、自由エネルギー $F = -k_BT\ln Z$、エントロピー $S = -\partial F/\partial T$ を出し、振動子で第4回・第5回の結果と合うことを確かめられる
- 互いに力を及ぼし合わない部分からなる系では $Z$ が掛け算になる（区別できる $N$ 個なら $Z_N = z^N$）ことを使って、大きな系の量を1つの部分から計算できる

**先に済ませておく回**：第5回「エネルギーの分かれ方（ボルツマン分布）」（第2回「熱力学の要点を急ぎ足で（温度・エントロピー・自由エネルギー）」と第4回「粒子の並べ方を数える：エントロピーの正体」も）

```python
# 先頭のセル：グラフで日本語を使うための準備
!pip install -q matplotlib-fontja
```

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib_fontja  # 日本語をグラフに出すため
from scipy import constants               # 物理定数（CODATA の値）
from scipy.special import gammaln, logsumexp
import sympy as sp

k_B = constants.k      # ボルツマン定数 [J/K]
R = constants.R        # 気体定数 [J/(mol·K)]
N_A = constants.N_A    # アボガドロ定数 [1/mol]
print(f"k_B = {k_B:.6e} J/K、R = {R:.4f} J/(mol·K)")
```

## この回の役目

第5回「エネルギーの分かれ方（ボルツマン分布）」で、温度 $T$ の熱だめに触れた系が、エネルギー $E_s$ の1つの状態 $s$ にいる確率が

$$
P(s) = \frac{e^{-E_s/k_BT}}{Z}, \qquad Z = \sum_{\text{全部の状態 } s} e^{-E_s/k_BT}
$$

であることを導きました。$Z$ は **分配関数** という名前だけ紹介して、「確率を全部足して 1 にするための数」として使いました。

この回では、$Z$ がただの割る数ではなく、**平均エネルギー、比熱、自由エネルギー、エントロピーが、全部 $Z$ を微分するだけで出てくる** 量であることを見ます。そのための数学が **偏微分** です。第2回で $1/T = (\partial S/\partial U)_V$ などの記号を使いましたが、この回で計算のしかたから確かめて、ちゃんと使えるようにします。

| この回で見ること | つながる回 |
|---|---|
| 偏微分と、右下に書く「止める変数」 | 第2回で使った記号。第7回で圧力を出すときにも使う |
| $Z$ から平均エネルギーと比熱 | 第4回で数えて出した振動子のエネルギー。第9回「エネルギーの等分配と比熱」、第10回「固体の比熱：等分配が外れるとき（アインシュタイン模型）」の比熱 |
| $F = -k_BT\ln Z$ と $S = -\partial F/\partial T$ | 第2回の $F = U - TS$、第4回の $S = k_B\ln W$ と合う |
| 独立な部分なら $Z$ は掛け算 | 第7回「理想気体を統計力学で出し直す（数学：ガウス積分）」で、区別できない粒子の $N!$ を考える |

## 数学：偏微分を急ぎ足で

### 変数が2つある関数

ここまでの微分は、変数が1つの関数 $f(x)$ を $x$ で微分するものでした。物理の量は、たいてい2つ以上の変数で決まります。たとえば、理想気体 1 mol の圧力は、温度 $T$ と体積 $V$ の両方で決まります。

$$
p(T, V) = \frac{nRT}{V}
$$

温度を上げても、体積を減らしても、圧力は上がります。「圧力が温度とともにどう変わるか」を聞かれたら、体積をどうするかを決めないと答えられません。まず、片方を止めて、もう片方だけを動かしたグラフを描きます。

```python
n_mol = 1.0                                     # 物質量 [mol]

def pressure(T, V):
    """理想気体の圧力 p = nRT/V [Pa]（T [K]、V [m³]）"""
    return n_mol * R * T / V

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
T_axis = np.linspace(200, 400, 100)
for V in [0.020, 0.025, 0.030]:
    axes[0].plot(T_axis, pressure(T_axis, V) / 1000, label=f"V = {V * 1000:.0f} L で止める")
axes[0].set_xlabel("温度 T [K]")
axes[0].set_ylabel("圧力 p [kPa]")
axes[0].set_title("体積を止めて温度を動かす")
axes[0].legend()

V_axis = np.linspace(0.015, 0.040, 100)
for T in [250, 300, 350]:
    axes[1].plot(V_axis * 1000, pressure(T, V_axis) / 1000, label=f"T = {T} K で止める")
axes[1].set_xlabel("体積 V [L]")
axes[1].set_ylabel("圧力 p [kPa]")
axes[1].set_title("温度を止めて体積を動かす")
axes[1].legend()
plt.tight_layout()
plt.show()
```

左のグラフは、体積を止めると圧力は温度の1次関数（直線）になることを、右のグラフは、温度を止めると圧力は体積に反比例することを表しています。どちらも、1つの変数だけの関数とみなせば、ふつうの微分ができます。

### ほかの変数を止めて微分する

**偏微分** とは、「ほかの変数を止めたまま、1つの変数だけを少し動かしたときの変化の割合」です。

$$
\left(\frac{\partial p}{\partial T}\right)_V = \lim_{\Delta T \to 0}\frac{p(T + \Delta T,\ V) - p(T,\ V)}{\Delta T}
$$

記号 $\partial$ は「ラウンド」や「デル」などと読みます。ふつうの微分の $d$ と区別するために使います。右下の $V$ は「$V$ を止めている」という印です。

計算のしかたは、1変数のときとまったく同じで、**止めた変数はただの定数とみなす** だけです。

$$
\left(\frac{\partial p}{\partial T}\right)_V = \frac{nR}{V}, \qquad \left(\frac{\partial p}{\partial V}\right)_T = -\frac{nRT}{V^2}
$$

（1つ目は $nR/V$ を定数とみた $T$ の1次関数の傾き、2つ目は $nRT$ を定数とみた $1/V$ の微分です。）SymPy の `sp.diff(式, 変数)` は、ほかの記号を定数とみて微分するので、偏微分をそのまま計算します。小さな差で割った値（数値の微分）とも比べます。

```python
# SymPy で偏微分する
T_s, V_s, n_s, R_s = sp.symbols("T V n R", positive=True)
p_sym = n_s * R_s * T_s / V_s
dp_dT = sp.diff(p_sym, T_s)          # V は定数とみなされる
dp_dV = sp.diff(p_sym, V_s)          # T は定数とみなされる
print("(∂p/∂T)_V =", dp_dT)
print("(∂p/∂V)_T =", dp_dV)

# 1 mol、300 K、25 L のときの値
T0, V0 = 300.0, 0.025
vals = {n_s: n_mol, R_s: R, T_s: T0, V_s: V0}
print(f"\np = {pressure(T0, V0) / 1000:.2f} kPa")
print(f"式：(∂p/∂T)_V = {float(dp_dT.subs(vals)):.2f} Pa/K、(∂p/∂V)_T = {float(dp_dV.subs(vals)):.4e} Pa/m³")

# 数値の微分（前後に少しずらした差を、ずらした幅で割る）
dT, dV = 1e-3, 1e-9
slope_T = (pressure(T0 + dT, V0) - pressure(T0 - dT, V0)) / (2 * dT)   # V0 は止めたまま
slope_V = (pressure(T0, V0 + dV) - pressure(T0, V0 - dV)) / (2 * dV)   # T0 は止めたまま
print(f"数値：(∂p/∂T)_V = {slope_T:.2f} Pa/K、(∂p/∂V)_T = {slope_V:.4e} Pa/m³")
```

結果を読みましょう。

- 1 mol、300 K、25 L の気体は約 99.8 kPa（ほぼ 1 気圧）です。体積を止めて温度を 1 K 上げると、圧力は約 333 Pa（0.33 % ほど）上がります。単位は Pa/K で、「圧力 ÷ 温度」になっています
- 温度を止めて体積を 1 L（$10^{-3}$ m³）増やすと、圧力は約 4.0 kPa 下がります。単位は Pa/m³ です
- SymPy の式、式に数を入れた値、数値の微分が合っています

### 何を止めるかで答えが変わる

右下の「止める変数」は飾りではありません。止める変数を変えると、答えが変わります。

単原子分子の理想気体の内部エネルギーは $U = \tfrac32 nRT$ です（第2回）。状態方程式 $pV = nRT$ を使うと、同じ $U$ を $U = \tfrac32 pV$ とも書けます。どちらも同じ量ですが、「$V$ で微分する」と言ったとき、

- $T$ と $V$ を変数とみて $T$ を止めると、$U = \tfrac32 nRT$ には $V$ が入っていないので、$(\partial U/\partial V)_T = 0$
- $p$ と $V$ を変数とみて $p$ を止めると、$U = \tfrac32 pV$ なので、$(\partial U/\partial V)_p = \tfrac32 p$

です。物理の中身も違います。温度を止めて膨らませれば理想気体の $U$ は変わりませんが、圧力を止めて膨らませるには温めなければならず、$U$ は増えます。

```python
p_s = sp.symbols("p", positive=True)
U_TV = sp.Rational(3, 2) * n_s * R_s * T_s     # T と V で書いた U（V は入っていない）
U_pV = sp.Rational(3, 2) * p_s * V_s           # p と V で書いた U
print("(∂U/∂V)_T =", sp.diff(U_TV, V_s))
print("(∂U/∂V)_p =", sp.diff(U_pV, V_s))
print(f"1 気圧で 1 L 膨らませると、U は {1.5 * 101325 * 1e-3:.0f} J 増える（圧力一定のとき）")
```

物理では、同じ量をいろいろな変数の組で書くので、何を止めたかを右下に書きます。何を止めているかが文脈から明らかなときは、省くこともあります（第4回・第5回の $\partial S/\partial U$ は、体積や粒子の数を止めていました）。

偏微分について、さらにくわしくは教材1 第14回「変数が2つ以上の関数と偏微分」や、教材5 第11回「数学：変数が2つ以上の関数と偏微分」を見てください。この回で使うのは、ここまでの「ほかを止めて、ふつうに微分する」だけです。

### やってみよう

体積を温度と圧力の関数 $V(T, p) = nRT/p$ とみて、$(\partial V/\partial T)_p$ を SymPy で計算し、1 mol、300 K、1 気圧（101325 Pa）のときの値を出しましょう。温度を 1 K 上げると、体積は何 L 増えるでしょうか（答え：$nR/p$ で、約 0.082 L/K）。

## 分配関数 $Z$

### $\beta = 1/k_BT$ という書き方

この回から、式を短く書くために

$$
\beta = \frac{1}{k_BT}
$$

という記号を使います。新しい物理ではなく、書き方を変えるだけです。単位は 1/J で、$\beta E$ は単位の無い数です。$\beta$ が大きいほど低温、小さいほど高温です。この記号を使うと、分配関数は

$$
Z = \sum_s e^{-\beta E_s}
$$

と書けます。

$Z$ は何の関数でしょうか。温度（$\beta$）のほかに、エネルギーの準位 $E_s$ の値でも決まります。準位は、気体なら容器の体積 $V$ で、振動子ならかたまりの大きさ $\varepsilon$ で、磁石なら外の磁場で決まります。つまり **$Z$ は変数が2つ以上の関数** で、偏微分の出番です。この回では、エネルギーの準位を決めるもの（体積など）を止めて、温度だけを動かす偏微分を使います。

### $Z$ は「熱で行ける状態の数」の目安

一番低い状態のエネルギーを 0 として測ると、$Z$ の各項 $e^{-\beta E_s}$ は 0 と 1 の間の数です。

- $E_s \ll k_BT$ の状態は、ほぼ 1 として数えられる
- $E_s \gg k_BT$ の状態は、ほぼ 0 で、数に入らない

だから $Z$ は、おおまかに「**温度 $T$ で、熱によって行ける状態がいくつあるか**」の目安です。振動子1つ（エネルギー $E = n\varepsilon$、$n = 0, 1, 2, \ldots$）では、第5回で等比級数の和として

$$
z = \frac{1}{1 - e^{-\beta\varepsilon}}
$$

を出しました（1つの部分の分配関数を、後で全体の $Z$ と区別するために小文字の $z$ で書きます）。低温では $z \to 1$（一番下の状態だけ）、高温では $\beta\varepsilon$ が小さく、$e^{-\beta\varepsilon} \approx 1 - \beta\varepsilon$ から $z \approx k_BT/\varepsilon$（$k_BT$ までの間に並ぶ準位の数）です。和を数で計算して確かめます。

```python
def z_osc_sum(kT_over_eps, n_max=5000):
    """振動子1つの分配関数を、準位 E = nε の和で計算する（温度は k_BT/ε で与える）"""
    n = np.arange(n_max + 1)
    return np.sum(np.exp(-n / kT_over_eps))

print(f"{'k_BT/ε':>8} {'和で計算 z':>12} {'式 1/(1-e^(-ε/k_BT))':>22} {'高温の目安 k_BT/ε':>18}")
for t in [0.1, 0.3, 1.0, 3.0, 10.0, 100.0]:
    formula = 1 / (1 - np.exp(-1 / t))
    print(f"{t:>8} {z_osc_sum(t):>12.4f} {formula:>22.4f} {t:>18.1f}")

t_axis = np.logspace(-1, 2, 200)
fig, ax = plt.subplots(figsize=(7, 4))
ax.loglog(t_axis, 1 / (1 - np.exp(-1 / t_axis)), label="z = 1/(1 - e^(-ε/k_BT))")
ax.loglog(t_axis, t_axis, "k--", label="高温の目安 k_BT/ε")
ax.axhline(1, color="gray", ls=":", label="低温の値 1")
ax.set_xlabel("温度 k_BT/ε（単位なし）")
ax.set_ylabel("分配関数 z（単位なし）")
ax.set_title("振動子1つの分配関数")
ax.legend()
plt.show()
```

$k_BT = 0.1\varepsilon$ では $z \approx 1.00005$ で、ほぼ一番下の状態だけです。$k_BT = 100\varepsilon$ では $z \approx 100.5$ で、$k_BT$ までの約 100 個の準位に行けます。$Z$ 自身は単位の無い数で、「物理の量」というより、ここから量を取り出すための道具です。

### エネルギーの基準を変えると

エネルギーをどこから測るかは、決め方しだいです。全部の準位を同じだけ $E_0$ ずらす（$E_s \to E_s + E_0$）と、

$$
Z \to \sum_s e^{-\beta(E_s + E_0)} = e^{-\beta E_0}\,Z
$$

と、$Z$ には同じ数 $e^{-\beta E_0}$ が掛かります。確率 $P(s) = e^{-\beta E_s}/Z$ では分母と分子の両方に掛かるので、**確率は変わりません**。この後で $Z$ から出す量のうち、平均エネルギーと自由エネルギーは $E_0$ だけずれ、比熱とエントロピーは変わりません（例題で確かめられます）。量子力学の振動子の準位は $(n + \tfrac12)\varepsilon$ で、$\varepsilon/2$ だけ上にずれています（零点エネルギー）が、比熱やエントロピーを考えるときは、この回のように $n\varepsilon$ と書いても同じ答えになります。

### やってみよう

`z_osc_sum` の中の準位 `n` を `n + 0.5`（零点エネルギーの分だけずらす）に変えて、$z$ が $e^{-\varepsilon/2k_BT}$ 倍になることを、$k_BT/\varepsilon = 1$ で確かめましょう。

## $Z$ から平均エネルギーを出す

### $\beta$ で微分する

平均エネルギーは、エネルギーに確率を掛けて足したものです。

$$
U = \langle E\rangle = \sum_s E_s\,P(s) = \frac{1}{Z}\sum_s E_s\,e^{-\beta E_s}
$$

ここで、$e^{-\beta E_s}$ を $\beta$ で微分すると $-E_s\,e^{-\beta E_s}$ になることを使います（準位 $E_s$ は止めたまま）。すると、右の和は $Z$ を $\beta$ で微分したものです。

$$
\frac{\partial Z}{\partial\beta} = -\sum_s E_s\,e^{-\beta E_s}
\qquad\text{なので}\qquad
U = -\frac{1}{Z}\frac{\partial Z}{\partial\beta} = -\frac{\partial\ln Z}{\partial\beta}
$$

最後は、$\ln Z$ の微分が $(1/Z)\,\partial Z/\partial\beta$ になること（合成関数の微分）を使いました。止めているのはエネルギーの準位（気体なら体積 $V$）なので、きちんと書くと

$$
\boxed{U = -\left(\frac{\partial\ln Z}{\partial\beta}\right)_V}
$$

です。単位を確かめると、$\ln Z$ は単位なし、$\beta$ は 1/J なので、$U$ の単位は J で合っています。

**$Z$ を一度計算しておけば、平均エネルギーは微分1回で出る**、というのがこの式の言っていることです。確率を1つ1つ出して足すのと同じ答えですが、式で $Z$ が分かっていると、ずっと楽です。

### 温度で微分する形

$\beta$ ではなく温度 $T$ で微分したいときは、**合成関数の微分** を使います。$\beta = 1/k_BT$ を $T$ で微分すると $d\beta/dT = -1/(k_BT^2)$ なので

$$
\frac{\partial}{\partial T} = \frac{d\beta}{dT}\,\frac{\partial}{\partial\beta} = -\frac{1}{k_BT^2}\,\frac{\partial}{\partial\beta}
\qquad\text{から}\qquad
U = k_BT^2\left(\frac{\partial\ln Z}{\partial T}\right)_V
$$

です。振動子1つの $\ln z = -\ln(1 - e^{-\beta\varepsilon})$ で、2つの形を SymPy で計算して比べます。

```python
beta_s, eps_s, kB_s = sp.symbols("beta epsilon k_B", positive=True)

lnz_osc = -sp.log(1 - sp.exp(-beta_s * eps_s))          # 振動子1つの ln z（β で書いた）
U_beta = sp.simplify(-sp.diff(lnz_osc, beta_s))          # U = -∂ln z/∂β
print("U = -∂ln z/∂β       =", U_beta)

lnz_T = lnz_osc.subs(beta_s, 1 / (kB_s * T_s))            # 同じ ln z を T で書き直す
U_T = sp.simplify(kB_s * T_s**2 * sp.diff(lnz_T, T_s))   # U = k_B T² ∂ln z/∂T
print("U = k_B T² ∂ln z/∂T =", U_T)
print("2つの差：", sp.simplify(U_T - U_beta.subs(beta_s, 1 / (kB_s * T_s))))
```

どちらの形でも

$$
U = \frac{\varepsilon}{e^{\varepsilon/k_BT} - 1}
$$

が出ました。第4回で孤立した固体の状態の数を数えて出した $U = N\varepsilon/(e^{\varepsilon/k_BT} - 1)$ の、振動子1つ分です。第5回では、同じ式を確率を掛けて足す和から出しました。

### 数で確かめる

式が無くても、準位さえ分かれば、$\ln Z$ を数で計算し、それを数値で微分して $U$ を出せます。ここでは準位を $E = n\varepsilon$（$n = 0$ から $3000$ まで）として、$\varepsilon$ を 1 とする単位で計算します。

`logsumexp(a)` は $\ln\sum_i e^{a_i}$ を計算する SciPy の関数です。$e^{a_i}$ をそのまま計算すると大きすぎたり小さすぎたりして計算機で扱えないことがあるので、対数のまま上手に計算してくれます（第3回で「大きな数は対数で扱う」と見たのと同じ考え方です）。

```python
E_levels = np.arange(0, 3001) * 1.0          # 準位 E = nε（ε = 1 の単位）

def lnZ_levels(beta, E):
    """準位の配列 E から ln Z = ln Σ e^{-βE} を計算する"""
    return logsumexp(-beta * E)

for kT in [0.5, 1.0, 2.0, 10.0]:             # k_BT/ε
    b = 1 / kT                               # β（1/ε の単位）
    db = 1e-5
    U_from_Z = -(lnZ_levels(b + db, E_levels) - lnZ_levels(b - db, E_levels)) / (2 * db)   # -∂ln Z/∂β
    P = np.exp(-b * E_levels - lnZ_levels(b, E_levels))   # 確率 e^{-βE}/Z
    U_direct = np.sum(E_levels * P)                       # Σ E P
    formula = 1 / np.expm1(b)                             # 1/(e^{βε} - 1)。expm1(y) は e^y - 1
    print(f"k_BT/ε = {kT:>5}: -∂ln Z/∂β = {U_from_Z:.6f}、Σ E P = {U_direct:.6f}、式 = {formula:.6f}（ε の単位）")
```

3つとも小数第6位まで合っています。数値の微分（$\beta$ を前後に少しずらした差）でも、$Z$ から $U$ が取り出せました。

### やってみよう

第5回の2つの状態しかない系（エネルギー 0 と $\Delta$）では $Z = 1 + e^{-\beta\Delta}$ です。上の SymPy のセルをまねて、$U = -\partial\ln Z/\partial\beta$ を計算し、第5回で出した $U = \Delta/(e^{\Delta/k_BT} + 1)$（上の状態の確率 × $\Delta$）と同じになることを確かめましょう。

## 独立な部分からなる系では $Z$ は掛け算

### 2つの部分

系が2つの部分 A と B からできていて、A と B の間の力によるエネルギーが無い（または無視できる）とします。全体の状態は「A の状態 $a$ と B の状態 $b$ の組」で決まり、全体のエネルギーは $E_a + E_b$ です。すると

$$
Z = \sum_a\sum_b e^{-\beta(E_a + E_b)} = \sum_a\sum_b e^{-\beta E_a}\,e^{-\beta E_b} = \left(\sum_a e^{-\beta E_a}\right)\left(\sum_b e^{-\beta E_b}\right) = Z_A\,Z_B
$$

です。$(a_1 + a_2)(b_1 + b_2) = a_1b_1 + a_1b_2 + a_2b_1 + a_2b_2$ のように、掛け算を展開すると、全部の組の和になるのと同じです。対数を取ると

$$
\ln Z = \ln Z_A + \ln Z_B
$$

と足し算になるので、$\ln Z$ を微分して出す $U$ も、後で出す比熱やエントロピーも、**A の分と B の分の和** になります。かたまりの大きさが違う振動子2つ（$\varepsilon_A = \varepsilon$、$\varepsilon_B = 2.5\varepsilon$）で、全部の組の和と掛け算を比べます。

```python
eps_A, eps_B = 1.0, 2.5                       # 2つの振動子のかたまりの大きさ（ε の単位）
kT = 2.0                                      # k_BT/ε
n = np.arange(0, 400)
E_A, E_B = n * eps_A, n * eps_B

# 全部の組 (a, b) の和。E_A[:, None] + E_B[None, :] で、全部の組のエネルギーの表（400 × 400）ができる
Z_pairs = np.sum(np.exp(-(E_A[:, None] + E_B[None, :]) / kT))
Z_product = np.sum(np.exp(-E_A / kT)) * np.sum(np.exp(-E_B / kT))
print(f"全部の組の和 Z = {Z_pairs:.8f}")
print(f"掛け算 Z_A Z_B = {Z_product:.8f}")
```

### 区別できる $N$ 個

同じ部分が $N$ 個あって、互いに力を及ぼし合わず、1つ1つを区別できるときは、

$$
Z_N = z^N, \qquad \ln Z_N = N\ln z
$$

です。たとえば、結晶の中の原子は、それぞれ決まった場所（格子の点）のまわりで振動しているので、「何番目の場所の原子」と区別できます。第4回・第5回のアインシュタイン固体（振動子 $N$ 個）では

$$
\ln Z_N = -N\ln(1 - e^{-\beta\varepsilon}), \qquad U = -\frac{\partial\ln Z_N}{\partial\beta} = \frac{N\varepsilon}{e^{\beta\varepsilon} - 1}
$$

で、第4回で、孤立した固体の $W$ を数えて出した式そのものが、1行で出てきます。

同じ $Z_N$ を、全体のエネルギーごとにまとめて書くこともできます。全体でかたまりが $q$ 個（エネルギー $q\varepsilon$）になる状態は、第4回の配り方の数 $W(N, q)$ 個あるので（第5回の「同じエネルギーの状態が $g$ 個あれば $g$ を掛ける」）

$$
Z_N = \sum_{q = 0}^{\infty} W(N, q)\,e^{-\beta q\varepsilon}
$$

です。これが $z^N$ と同じになることを、数で確かめます。

```python
def lnW_solid(N, q):
    """ln W(N, q)：N 個の振動子に q 個のかたまりを配る配り方の数の対数（第4回と同じ）"""
    return gammaln(q + N) - gammaln(q + 1) - gammaln(N)

kT = 1 / np.log(2)                            # k_BT/ε（振動子1個あたり平均1個になる温度）
for N in [2, 10, 100, 1000]:
    q = np.arange(0, 60 * N)                  # 十分大きな q まで足す
    lnZ_grouped = logsumexp(lnW_solid(N, q) - q / kT)     # ln Σ W(N,q) e^{-qε/k_BT}
    lnZ_product = -N * np.log(1 - np.exp(-1 / kT))         # N ln z
    print(f"N = {N:>5}: エネルギーごとにまとめた ln Z = {lnZ_grouped:.6f}、N ln z = {lnZ_product:.6f}")
```

ぴったり合っています。$\ln Z_N = N\ln z$ は $N$ に比例して大きくなり、$Z_N$ そのものは $2^{1000}$ のようなとてつもない数になります。ここでも対数で扱うのが大事です。

### 区別できない粒子（第7回への予告）

気体の分子は、同じ種類なら区別できません。分子1と分子2を入れ替えても、新しい状態にはなりません。そのため、$z^N$ では同じ状態を何回も数えすぎてしまいます。ほとんどの1粒子の状態に分子が多くとも1個しかいない（ふつうの温度と密度の気体ではそうなっています）とき、という近似のもとで、$z^N$ を $N!$ で割ればよいことが分かります。これは第7回「理想気体を統計力学で出し直す（数学：ガウス積分）」で扱います。

また、部分どうしが力を及ぼし合うときは、エネルギーが $E_a + E_b$ と分けられないので、$Z$ は掛け算になりません。第12回「小さな磁石が並ぶと何が起きるか（イジング模型と相転移）」では、そういう系を扱います。

### やってみよう

2つの振動子のセルで、`kT = 2.0` を `kT = 0.3` や `kT = 20.0` に変えて、全部の組の和と掛け算が合うことを確かめましょう。`kT = 20.0` で、`n = np.arange(0, 400)` を `n = np.arange(0, 40)` に減らすと、2つは合ったままですが、どちらも本当の値 $\frac{1}{1 - e^{-\varepsilon_A/k_BT}}\cdot\frac{1}{1 - e^{-\varepsilon_B/k_BT}}$（約 174）より小さくなります（`print(1 / (1 - np.exp(-eps_A / kT)) / (1 - np.exp(-eps_B / kT)))` で比べましょう）。高温では高い準位まで効くので、和を早く打ち切るとずれます。

## 比熱とエネルギーのゆらぎ

### 比熱は $U$ をもう一度微分する

体積（エネルギーの準位）を止めて温度を上げたとき、$U$ がどれだけ増えるかが、体積一定の熱容量です（第2回）。

$$
C_V = \left(\frac{\partial U}{\partial T}\right)_V
$$

振動子1つでは $U = \varepsilon/(e^{\varepsilon/k_BT} - 1)$ を $T$ で微分して

$$
C = k_B\left(\frac{\varepsilon}{k_BT}\right)^2\frac{e^{\varepsilon/k_BT}}{(e^{\varepsilon/k_BT} - 1)^2}
$$

です。$k_B$ の後ろは単位の無い数なので、単位は J/K で熱容量の単位になっています。SymPy で確かめて、グラフにします。

```python
U_osc_T = U_beta.subs(beta_s, 1 / (kB_s * T_s))         # U を T で書いたもの
C_sym = sp.diff(U_osc_T, T_s)                           # C = ∂U/∂T
x = eps_s / (kB_s * T_s)
C_guess = kB_s * x**2 * sp.exp(x) / (sp.exp(x) - 1)**2  # 上に書いた式
print("SymPy の微分と上の式の差：", sp.simplify(C_sym - C_guess))

def C_osc(t):
    """振動子1つの熱容量を k_B の単位で（温度は t = k_BT/ε）"""
    x = 1 / t
    return x**2 * np.exp(x) / np.expm1(x)**2

t_axis = np.linspace(0.02, 3, 300)
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(t_axis, C_osc(t_axis), label="振動子1つの熱容量 C")
ax.axhline(1, color="k", ls="--", label="高温の値 k_B")
ax.set_xlabel("温度 k_BT/ε（単位なし）")
ax.set_ylabel("熱容量 C / k_B（単位なし）")
ax.set_title("振動子1つの熱容量")
ax.legend()
plt.show()
for t in [0.1, 0.3, 1.0, 3.0, 10.0]:
    print(f"k_BT/ε = {t:>4}: C/k_B = {C_osc(t):.4f}")
```

結果を読みましょう。

- 高温（$k_BT \gg \varepsilon$）では $C \to k_B$ です。振動子 $N$ 個なら $Nk_B$、1 mol の原子が3方向に振動する固体なら $3R \approx 25$ J/(mol·K) です。これは第9回「エネルギーの等分配と比熱」で扱う等分配の結果と合います
- 低温（$k_BT \ll \varepsilon$）では、$C$ は 0 に向かってとても速く小さくなります。かたまり $\varepsilon$ を1個もらうのも難しくなり、温度を上げてもエネルギーがほとんど増えないからです。固体の比熱が低温で小さくなる理由で、第10回「固体の比熱：等分配が外れるとき（アインシュタイン模型）」でくわしく見ます

### エネルギーはゆらいでいる

熱だめに触れている系のエネルギーは一定ではなく、熱だめとエネルギーをやりとりして、いつも少しずつ変わっています。そのばらつきの大きさ（分散）を

$$
\sigma_E^2 = \langle E^2\rangle - \langle E\rangle^2
$$

とします（第3回で見た「ばらつき」と同じ考え方です。$\langle E^2\rangle = \sum_s E_s^2 P(s)$ です）。これも $Z$ から出ます。$U = \sum_s E_s e^{-\beta E_s}/Z$ を、商の微分を使ってもう一度 $\beta$ で微分すると

$$
\frac{\partial U}{\partial\beta}
= \frac{-\sum_s E_s^2 e^{-\beta E_s}}{Z} - \frac{\sum_s E_s e^{-\beta E_s}}{Z^2}\,\frac{\partial Z}{\partial\beta}
= -\langle E^2\rangle + \langle E\rangle^2 = -\sigma_E^2
$$

です（2つ目の項で $\partial Z/\partial\beta = -\sum_s E_s e^{-\beta E_s}$ を使いました）。左辺を温度の微分に直すと、$\partial U/\partial\beta = -k_BT^2\,\partial U/\partial T = -k_BT^2 C_V$ なので

$$
\boxed{\sigma_E^2 = k_BT^2\,C_V}
$$

が出ます。単位は (J/K)·K²·(J/K) = J² で、エネルギーの2乗になっています。**比熱が大きい系ほど、エネルギーのゆらぎが大きい** という関係です。振動子1つで、確率から直接計算した分散と比べます。

```python
for t in [0.3, 1.0, 3.0]:                     # k_BT/ε
    b = 1 / t
    P = np.exp(-b * E_levels - lnZ_levels(b, E_levels))
    mean_E = np.sum(E_levels * P)
    var_E = np.sum(E_levels**2 * P) - mean_E**2           # <E²> - <E>²
    from_C = t**2 * C_osc(t)                              # k_BT² C =（k_BT）² × (C/k_B)（ε² の単位）
    print(f"k_BT/ε = {t}: 分散（確率から） = {var_E:.6f}、k_BT² C = {from_C:.6f}（ε² の単位）")
```

ぴったり合っています。この関係から分かることを2つ挙げます。

- 分散は 0 以上なので、$C_V \geq 0$ です。熱だめに触れて平衡にある系は、温めると必ずエネルギーが増えます
- 独立な部分が $N$ 個あると、$U$ も $C_V$ も $N$ 倍になる（前の節）ので、ゆらぎの幅 $\sigma_E$ は $\sqrt N$ 倍、相対的な幅 $\sigma_E/U$ は $1/\sqrt N$ 倍です。第3回で見た「$N$ が大きいと山が $1/\sqrt N$ で鋭くなる」と同じです

```python
t = 1.0                                       # k_BT = ε
U1 = 1 / np.expm1(1 / t)                      # 振動子1つの U（ε の単位）
sigma1 = np.sqrt(t**2 * C_osc(t))             # 振動子1つの σ_E（ε の単位）
for N in [1, 100, 1e6, N_A]:
    print(f"N = {N:>9.3g}: σ_E / U = {sigma1 / U1 / np.sqrt(N):.2e}")
```

振動子1つでは、ゆらぎの幅は平均と同じくらい（$\sigma_E/U \approx 1.6$）で、エネルギーは大きくばらついています。ところが 1 mol（$6\times10^{23}$ 個）では、$\sigma_E/U \approx 2\times10^{-12}$ で、エネルギーはほとんど決まった値です。熱だめに触れた大きな系と、エネルギーが決まった孤立系（第4回）が、ほとんど同じ答えを出すのはこのためです。

### やってみよう

上の比熱のグラフで、横軸の範囲を `np.linspace(0.02, 3, 300)` から `np.linspace(0.02, 0.3, 300)` に変えて、低温の様子を拡大しましょう。$k_BT = 0.1\varepsilon$ で $C$ が $k_B$ の何分の1になっているかを、表示された値で確かめましょう。

## 自由エネルギーとエントロピー

### $F = -k_BT\ln Z$

統計力学では、ヘルムホルツの自由エネルギーを

$$
\boxed{F = -k_BT\ln Z}
$$

で求めます。$\ln Z$ は単位の無い数、$k_BT$ はエネルギーなので、$F$ の単位は J です。この式は、ここまでのように和や微分から導いたものではなく、統計力学の側で「こう決める」式です。なぜこう決めてよいかは、この節の最後の2つの小見出しで確かめます。ここでは、この式を出発点にして、第2回の熱力学の関係と合うかを確かめます。第2回では、$F$ を $T$ と $V$ の関数とみると

$$
S = -\left(\frac{\partial F}{\partial T}\right)_V
$$

でエントロピーが出ることを見ました。これを $F = -k_BT\ln Z$ に使うと、積の微分で

$$
S = k_B\ln Z + k_BT\left(\frac{\partial\ln Z}{\partial T}\right)_V = k_B\ln Z + \frac{U}{T}
$$

です（2つ目の項に $U = k_BT^2\,\partial\ln Z/\partial T$ を使いました）。両辺に $T$ を掛けて並べ替えると

$$
-k_BT\ln Z = U - TS, \qquad\text{つまり}\qquad F = U - TS
$$

で、第2回の $F$ の定義と合っています。振動子1つで、SymPy で確かめます。

```python
F_osc = -kB_s * T_s * lnz_T                    # F = -k_B T ln z
S_osc = -sp.diff(F_osc, T_s)                   # S = -∂F/∂T
print("F - (U - TS) =", sp.simplify(F_osc - (U_osc_T - T_s * S_osc)))
print("S - (k_B ln z + U/T) =", sp.simplify(S_osc - (kB_s * lnz_T + U_osc_T / T_s)))
```

どちらも 0 です。ただし、これだけでは「$F = -k_BT\ln Z$ で決めた $S$ が、本当に第4回の $S = k_B\ln W$ と同じものか」はまだ分かりません。次の2つの小見出しで確かめます。

### エントロピーを確率で書く

$S = k_B\ln Z + U/T$ を、確率 $P(s) = e^{-\beta E_s}/Z$ で書き直します。$\ln P(s) = -\beta E_s - \ln Z$ なので

$$
-k_B\sum_s P(s)\ln P(s) = k_B\beta\sum_s P(s)E_s + k_B\ln Z\sum_s P(s) = \frac{U}{T} + k_B\ln Z
$$

です（$\sum_s P(s) = 1$、$k_B\beta = 1/T$ を使いました）。つまり

$$
S = -k_B\sum_s P(s)\ln P(s)
$$

と書けます。この形は **ギブズのエントロピー** とよばれます。もし $W$ 個の状態がどれも同じ確率 $P = 1/W$ なら、和は $-k_B\cdot W\cdot\frac1W\ln\frac1W = k_B\ln W$ となり、第4回のボルツマンの式そのものです。ギブズの形は、確率がそろっていないときにも使えるように、$k_B\ln W$ を広げたものです。振動子1つで、数で確かめます。

```python
t = 1 / np.log(2)                              # k_BT/ε（振動子1個あたり平均1個）
b = 1 / t
P = np.exp(-b * E_levels - lnZ_levels(b, E_levels))
P = P[P > 0]                                   # 0 の項（とても高い準位）は p ln p = 0 なので除く
S_gibbs = -np.sum(P * np.log(P))               # S/k_B
S_from_Z = lnZ_levels(b, E_levels) + b * np.sum(E_levels[:len(P)] * P)    # ln z + U/k_BT
print(f"-Σ P ln P = {S_gibbs:.6f}、ln z + U/k_BT = {S_from_Z:.6f}、2 ln 2 = {2 * np.log(2):.6f}（k_B の単位）")
```

### 大きな系では $k_B\ln W$ と同じになる

$N$ 個の振動子の $Z_N = \sum_q W(N, q)\,e^{-\beta q\varepsilon}$ の各項は、$q$ を増やすと $W$ はとても速く増え、$e^{-\beta q\varepsilon}$ はとても速く減るので、その積はある $q^*$ で鋭い山になります（第3回で見た、$N$ が大きいと山が鋭くなる話です）。$N$ が大きいと、和は山の頂上の1項でほとんど決まり

$$
\ln Z_N \approx \ln W(N, q^*) - \beta q^*\varepsilon
\qquad\text{なので}\qquad
F = -k_BT\ln Z_N \approx U - T\,k_B\ln W(N, q^*)
$$

です（$U = q^*\varepsilon$）。$F = U - TS$ と比べると、$S \approx k_B\ln W$ で、第4回のボルツマンの式と同じになります。

山の頂上は、$W e^{-\beta E} = e^{-(E - T k_B\ln W)/k_BT}$ を一番大きくする所、つまり $E - TS$ を一番小さくする所です。第2回で見た「温度が一定のとき、平衡は $F$ が一番小さい状態」が、ここにも顔を出しています。

$k_BT/\varepsilon = 1/\ln 2$（$q^*/N = 1$）で、$Z$ から出したエントロピー（$N$ 個で $2N\ln 2$）と、第4回の $k_B\ln W(N, N)$ を比べます。

```python
kT = 1 / np.log(2)
s_from_Z = np.log(2) + np.log(2) * 1.0         # 振動子1個あたり S/k_B = ln z + U/(N k_BT)（U/N = ε）
print(f"{'N':>9} {'Z から S/(N k_B)':>16} {'ln W(N,N)/N':>14} {'差 × N':>10} {'ln N':>8}")
for N in [10, 100, 1000, 10**4, 10**6]:
    lnW_per = lnW_solid(N, N) / N
    print(f"{N:>9} {s_from_Z:>16.6f} {lnW_per:>14.6f} {(s_from_Z - lnW_per) * N:>10.3f} {np.log(N):>8.3f}")
```

結果を読みましょう。

- 振動子1個あたりのエントロピーの差は、$N$ が大きくなるとどんどん小さくなります
- 全体の差（差 × $N$）は、$N$ を 10 倍にしても約 1.15（$\tfrac12\ln 10$）ずつしか増えません（$\ln N$ の半分くらいの速さです）。全体のエントロピーは $N$ に比例して増えるので、$N = 10^{23}$ なら、差は全体の $10^{-21}$ より小さく、まったく気になりません

熱だめに触れた系（この回）と、エネルギーが決まった孤立系（第4回）は、小さな系では少し違う答えを出しますが、大きな系では同じエントロピー、同じ温度を与えます。

### やってみよう

上のセルを、$q^*/N = 2$（振動子1個あたり平均2個）の場合に書き直しましょう。温度は第4回の式から $k_BT/\varepsilon = 1/\ln(1 + 1/2) = 1/\ln 1.5$、$z = 1/(1 - e^{-\varepsilon/k_BT}) = 3$、$U/N = 2\varepsilon$ です。`s_from_Z` を `np.log(3) + np.log(1.5) * 2.0` に、`lnW_solid(N, N)` を `lnW_solid(N, 2 * N)` に変えます。

## まとめて使う：2つの状態しかない系

ここまでの道具を、第5回でも見た2つの状態しかない系（エネルギー 0 と $\Delta$、どちらも1つずつ）に全部使ってみます。$Z = 1 + e^{-\Delta/k_BT}$ だけから、$U$、$C$、$F$、$S$ を SymPy で出します。この系は第11回「2つの状態しかない粒子の集まり（磁石の性質）」の主役なので、ここでは形を見るだけにします。

`sp.lambdify(変数, 式)` は、SymPy の式を、NumPy の配列に使える Python の関数に変えるものです。

```python
D_s = sp.symbols("Delta", positive=True)
lnZ2 = sp.log(1 + sp.exp(-D_s / (kB_s * T_s)))
U2 = sp.simplify(kB_s * T_s**2 * sp.diff(lnZ2, T_s))    # U = k_B T² ∂ln Z/∂T
F2 = -kB_s * T_s * lnZ2                                 # F = -k_B T ln Z
S2 = -sp.diff(F2, T_s)                                  # S = -∂F/∂T
C2 = sp.diff(U2, T_s)                                   # C = ∂U/∂T
print("U =", U2)

# k_B = 1、Δ = 1 の単位にして、温度 t = k_BT/Δ の関数にする
t_s = sp.symbols("t", positive=True)
units = {kB_s: 1, D_s: 1}
S2_f = sp.lambdify(t_s, S2.subs(units).subs(T_s, t_s), "numpy")
C2_f = sp.lambdify(t_s, C2.subs(units).subs(T_s, t_s), "numpy")

t_axis = np.linspace(0.02, 5, 500)
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(t_axis, S2_f(t_axis), label="エントロピー S / k_B")
ax.plot(t_axis, C2_f(t_axis), label="熱容量 C / k_B")
ax.axhline(np.log(2), color="gray", ls=":", label="ln 2")
ax.set_xlabel("温度 k_BT/Δ（単位なし）")
ax.set_ylabel("S / k_B、C / k_B（単位なし）")
ax.set_title("2つの状態しかない系")
ax.legend()
plt.show()

i_max = np.argmax(C2_f(t_axis))
print(f"熱容量が一番大きいのは k_BT/Δ ≈ {t_axis[i_max]:.2f} で、C ≈ {C2_f(t_axis)[i_max]:.3f} k_B")
print(f"k_BT/Δ = 100 での S/k_B = {S2_f(100.0):.5f}（ln 2 = {np.log(2):.5f}）")
```

結果を読みましょう。

- エントロピーは、低温で 0（下の状態の1つだけ、$k_B\ln 1 = 0$）、高温で $k_B\ln 2$（2つの状態が半々、$k_B\ln 2$）に近づきます。第4回の $k_B\ln W$ の「$W$ = 行ける状態の数」という読み方と合っています
- 熱容量は、$k_BT \approx 0.42\Delta$ あたりで山になり、低温でも高温でも 0 に近づきます。高温で 0 になるのは、振動子と違ってエネルギーに上限（$\Delta$）があり、半々になった後は、温度を上げても $U$ がほとんど増えないからです。この山の形は、第11回で磁石の性質として見ます

## 実例：窒素の比熱と分子の振動

第1回「この教材での AI の使い方」で、空気（窒素や酸素）の比熱は、室温では分子の振動の分が入らない（振動が「凍結」している）ことを見ました。分配関数を使うと、温度を上げたときに振動の分がどう効いてくるかを計算できます。

窒素の分子1個の運動は、全体が飛ぶ動き（並進）、回る動き（回転）、2つの原子の間が伸び縮みする動き（振動）に分けられます。これらが互いに影響しないとみなす近似では、分子1個の分配関数は掛け算 $z = z_{\text{並進}}\,z_{\text{回転}}\,z_{\text{振動}}$ になり、$\ln z$ が足し算なので、比熱も足し算になります。並進と回転の分は、室温以上ではあわせて $C_V = \tfrac52 R$ です（第1回、第9回「エネルギーの等分配と比熱」）。振動の分は、振動子1つの式で、かたまりの大きさを窒素の振動 $\varepsilon = hc\times 2330\ \mathrm{cm^{-1}}$（第1回・第5回と同じ値。$c$ は光の速さ）とします。2330 cm⁻¹ は、振動数を光の速さで割った **波数** という書き方の値で、$hc$ を掛けるとエネルギーになります。1 mol あたりでは $k_B$ を $R$ に変えるだけです。気体の比熱の表には、圧力一定の $C_p = C_V + R$（理想気体のとき、第2回）がよく載っているので、それと比べます。

```python
theta_vib = constants.h * constants.c * 2330e2 / k_B     # ε/k_B [K]（2330 cm⁻¹ = 2330e2 m⁻¹）
print(f"窒素の振動のかたまり ε/k_B = {theta_vib:.0f} K")

def C_vib_molar(T, theta):
    """振動の分の 1 mol あたりの比熱 [J/(mol·K)]（振動子1つの式で k_B を R にしたもの）"""
    x = theta / T
    return R * x**2 * np.exp(x) / np.expm1(x)**2

for T in [300.0, 1000.0, 2000.0]:
    Cv = 2.5 * R + C_vib_molar(T, theta_vib)
    print(f"T = {T:>6.0f} K: 振動の分 {C_vib_molar(T, theta_vib):6.3f} J/(mol·K)、"
          f"C_V = {Cv:6.2f}、C_p = C_V + R = {Cv + R:6.2f} J/(mol·K)")

T_axis = np.linspace(100, 4000, 300)
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(T_axis, (2.5 * R + C_vib_molar(T_axis, theta_vib)) / R, label="並進 + 回転 + 振動")
ax.axhline(2.5, color="gray", ls=":", label="並進 + 回転だけ（5/2）")
ax.axhline(3.5, color="gray", ls="--", label="振動も等分配なら（7/2）")
ax.set_xlabel("温度 T [K]")
ax.set_ylabel("定積モル比熱 C_V / R（単位なし）")
ax.set_title("窒素の比熱（振動を振動子1つの分配関数で計算）")
ax.legend()
plt.show()
```

結果を読みましょう。

- 振動のかたまり $\varepsilon/k_B$ は約 3350 K で、室温 300 K の 10 倍以上です。300 K では振動の分は $0.015$ J/(mol·K) ほどで、まったく効いていません。$C_p \approx 29.1$ J/(mol·K) は、測定にもとづく表の値（NIST の熱化学の表で約 29.1 J/(mol·K)）と合っています
- 1000 K では、振動の分が約 3.5 J/(mol·K) 加わって、$C_p \approx 32.6$ J/(mol·K) になります。表の値（約 32.7 J/(mol·K)）とよく合います
- 温度をもっと上げると、振動の分は $R$ に近づき、$C_V$ は $\tfrac72 R$ に近づきます。ただし、高温では、振動が「ばねの振動」からずれることや、回転と振動の影響し合いなども効いてくるので、この簡単な計算は目安です

「室温の空気の比熱は $\tfrac52 R$ で、振動は効かない」という第1回の話の理由が、振動子1つの分配関数から、数で出てきました。

## 例題

### 例題1

「実例」のコードを使って、塩素の分子 Cl₂（振動の波数 約 560 cm⁻¹）について、300 K での振動の分の比熱と、$C_p = \tfrac72 R + (\text{振動の分})$ を求めましょう。窒素と比べて、振動の分はどれくらい効いていますか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。分子の振動の波数（cm⁻¹）から、ε/k_B（K）を計算するには、どの定数をどう使えばよいですか。」

### 例題2

単原子分子の理想気体のエントロピーは、$N$ 個の分子で

$$
S(U, V) = Nk_B\left(\ln V + \frac32\ln U\right) + (\text{$U$ にも $V$ にもよらない定数})
$$

と書けます（第7回で統計力学から出します）。SymPy で $(\partial S/\partial U)_V$ と $(\partial S/\partial V)_U$ を計算し、それぞれが $1/T$ と $p/T$ に等しいこと（第2回）を使って、$U$ と $T$ の関係、$p$ と $V$ と $T$ の関係を求めましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。SymPy で、2つの記号 U と V を含む式を U だけで微分するには、どう書けばよいですか。」

### 例題3

エネルギー 0、$\Delta$、$2\Delta$ の3つの状態（どれも1つずつ）しかない系を考えます。(a) $Z$ を書き、SymPy で $U$、$S$ を出しましょう。(b) 高温（$k_BT/\Delta = 1000$）での $S/k_B$ が $\ln 3$ に近いことを確かめましょう。(c) 全部の準位を $\Delta$ だけ上げる（$\Delta$、$2\Delta$、$3\Delta$ にする）と、$U$ は $\Delta$ だけ増え、$S$ は変わらないことを確かめましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。SymPy で作った2つの式が等しいことを確かめるには、どうすればよいですか。」

### 例題4

振動子1つの状態 $n$ を、ボルツマン分布 $P(n) = (1 - x)x^n$（$x = e^{-\varepsilon/k_BT}$）に従う乱数で 100000 回取り出し、エネルギーの平均と分散を計算しましょう。$k_BT = \varepsilon$ として、平均が $\varepsilon/(e - 1)$、分散が $k_BT^2C$ にほぼ等しいことを確かめましょう。乱数は `rng = np.random.default_rng(0)` で作り、`rng.geometric(p, size)` を使います（`rng.geometric(p)` は、確率 $(1-p)^{k-1}p$ で $k = 1, 2, 3, \ldots$ を返します。$p = 1 - x$ として 1 を引くと $n$ になります）。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。NumPy の rng.geometric が返す値と、0 から始まる n = 0, 1, 2, … の確率 (1-x)x^n を対応させるには、どうすればよいですか。」

## この回のポイント

- 偏微分は、ほかの変数を止めて1つの変数でふつうに微分すること。何を止めたかを右下に書き、止める変数が違えば答えも違う（$(\partial U/\partial V)_T = 0$、$(\partial U/\partial V)_p = \tfrac32 p$）
- 分配関数 $Z = \sum_s e^{-\beta E_s}$（$\beta = 1/k_BT$）から、$U = -\partial\ln Z/\partial\beta$、$C_V = \partial U/\partial T$、$\sigma_E^2 = k_BT^2C_V$、$F = -k_BT\ln Z$、$S = -\partial F/\partial T = -k_B\sum P\ln P$ が出る。$F = U - TS$ が成り立ち、大きな系では $S \approx k_B\ln W$
- 互いに力を及ぼし合わない部分からなる系では $Z$ は掛け算（区別できる $N$ 個なら $Z_N = z^N$）で、$\ln Z$ から出る量は足し算。区別できない粒子の扱いは第7回

## 解答

### 例題1の解答

```python
theta_cl2 = constants.h * constants.c * 560e2 / k_B     # ε/k_B [K]
C_vib_cl2 = C_vib_molar(300.0, theta_cl2)
print(f"Cl2：ε/k_B = {theta_cl2:.0f} K、振動の分 = {C_vib_cl2:.2f} J/(mol·K)（R の {C_vib_cl2 / R:.2f} 倍）")
print(f"C_p = 7/2 R + 振動の分 = {3.5 * R + C_vib_cl2:.1f} J/(mol·K)")
print(f"窒素（300 K）の振動の分 = {C_vib_molar(300.0, theta_vib):.4f} J/(mol·K)")
```

塩素の振動のかたまりは $\varepsilon/k_B \approx 810$ K で、300 K の約 2.7 倍しかありません。振動の分は約 4.7 J/(mol·K)（$R$ の約 0.57 倍）で、$C_p \approx 33.8$ J/(mol·K) になります（表の値は約 34 J/(mol·K) です）。塩素の原子は重く、結合も窒素より弱いので、振動のかたまりが小さく、室温でもかなり振動が起きています。窒素（約 0.015 J/(mol·K)）の 300 倍くらい効いています。

### 例題2の解答

```python
U_s2, V_s2, N_s2 = sp.symbols("U V N", positive=True)
S_gas = N_s2 * kB_s * (sp.log(V_s2) + sp.Rational(3, 2) * sp.log(U_s2))
inv_T = sp.diff(S_gas, U_s2)          # (∂S/∂U)_V = 1/T
p_over_T = sp.diff(S_gas, V_s2)       # (∂S/∂V)_U = p/T
print("(∂S/∂U)_V =", inv_T)
print("(∂S/∂V)_U =", p_over_T)
print("1/T = (∂S/∂U)_V を U について解く：U =", sp.solve(sp.Eq(1 / T_s, inv_T), U_s2))
p_s2 = sp.symbols("p", positive=True)
print("p/T = (∂S/∂V)_U を p について解く：p =", sp.solve(sp.Eq(p_s2 / T_s, p_over_T), p_s2))
```

$(\partial S/\partial U)_V = 3Nk_B/(2U)$ が $1/T$ に等しいので $U = \tfrac32 Nk_BT$ です。$(\partial S/\partial V)_U = Nk_B/V$ が $p/T$ に等しいので $p = Nk_BT/V$、つまり $pV = Nk_BT$（理想気体の状態方程式。$Nk_B = nR$）です。定数の部分は微分で消えるので、答えに影響しません。

### 例題3の解答

```python
lnZ3 = sp.log(1 + sp.exp(-D_s / (kB_s * T_s)) + sp.exp(-2 * D_s / (kB_s * T_s)))
U3 = kB_s * T_s**2 * sp.diff(lnZ3, T_s)
S3 = -sp.diff(-kB_s * T_s * lnZ3, T_s)

# (b) k_B = 1、Δ = 1 として高温で
S3_high = S3.subs({kB_s: 1, D_s: 1, T_s: 1000})
print(f"(b) k_BT/Δ = 1000 での S/k_B = {float(S3_high):.5f}、ln 3 = {np.log(3):.5f}")

# (c) 準位を全部 Δ だけ上げる
lnZ3_up = sp.log(sp.exp(-D_s / (kB_s * T_s)) + sp.exp(-2 * D_s / (kB_s * T_s)) + sp.exp(-3 * D_s / (kB_s * T_s)))
U3_up = kB_s * T_s**2 * sp.diff(lnZ3_up, T_s)
S3_up = -sp.diff(-kB_s * T_s * lnZ3_up, T_s)
print("(c) U の差 =", sp.simplify(U3_up - U3))
print("(c) S の差 =", sp.simplify(S3_up - S3))
```

(a) $Z = 1 + e^{-\Delta/k_BT} + e^{-2\Delta/k_BT}$ です。(b) 高温では3つの状態がほぼ同じ確率になるので、$S \to k_B\ln 3$ です（$W = 3$ のボルツマンの式）。(c) 準位を全部 $\Delta$ 上げると $Z$ は $e^{-\Delta/k_BT}$ 倍になり、$\ln Z$ には $-\Delta/k_BT$ が足されます。これを微分すると $U$ はちょうど $\Delta$ 増え、$S$ の差は 0 です（$F$ は $\Delta$ 増えます）。エネルギーの基準の決め方は、エントロピーや比熱には効きません。

### 例題4の解答

```python
rng = np.random.default_rng(0)
t = 1.0                                       # k_BT/ε
x = np.exp(-1 / t)
n_samples = rng.geometric(1 - x, size=100000) - 1    # n = 0, 1, 2, …（確率 (1-x)x^n）
E = n_samples * 1.0                                   # ε の単位

print(f"平均：乱数 {E.mean():.4f}、式 ε/(e-1) = {1 / np.expm1(1 / t):.4f}")
print(f"分散：乱数 {E.var():.4f}、k_BT² C = {t**2 * C_osc(t):.4f}（ε² の単位）")
```

平均も分散も、式の値と小数第2位くらいまで合います。ずれは、100000 回しか取り出していないことによる、でたらめなばらつきです（平均のずれの目安は $\sigma_E/\sqrt{100000} \approx 0.003\varepsilon$ くらいです）。回数を増やすと、ずれは回数の平方根に反比例して小さくなります。

次の回：第7回「理想気体を統計力学で出し直す（数学：ガウス積分）」
