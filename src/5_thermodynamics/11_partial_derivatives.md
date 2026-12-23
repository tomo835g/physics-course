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

# 教材5「熱力学」第11回　数学：変数が2つ以上の関数と偏微分

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/5_thermodynamics/11_partial_derivatives.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

## この回でできるようになること

- 気体の圧力 $p(V, T)$ のように、2つの変数で決まる量を、等高線や曲面で描き、**偏微分** $\left(\dfrac{\partial p}{\partial T}\right)_V$ の意味（ほかの変数を止めて、1つだけ動かしたときの変わり方）と、下の添え字（止めている変数）の読み方を説明できる。計算は SymPy で確かめられる
- **全微分** $\mathrm{d}p = \left(\dfrac{\partial p}{\partial T}\right)_V\mathrm{d}T + \left(\dfrac{\partial p}{\partial V}\right)_T\mathrm{d}V$ を、小さな変化の足し算として使い、近似の精度を数値で確かめられる。2階の偏微分は順番を入れ替えても同じことを確かめ、「全微分になる量」と「ならない量」の見分け方（可逆な変化の熱の小さな量 $\delta Q_\text{可逆}$ は全微分にならず、$\delta Q_\text{可逆}/T$ は全微分になる）を使える
- 基本の式 $\mathrm{d}U = T\,\mathrm{d}S - p\,\mathrm{d}V$ を第1法則から導き、$\left(\dfrac{\partial U}{\partial S}\right)_V = T$、$\left(\dfrac{\partial U}{\partial V}\right)_S = -p$ と読める

## 先に済ませておく回

この教材の第3回「気体の状態を表す式（理想気体の状態方程式）」、第5回「熱もエネルギー（熱力学第1法則）と、気体の温まりにくさ（比熱）」、第6回「気体の膨らみ方と仕事（等温変化と断熱変化）」、第10回「エントロピー」（第1法則 $\Delta U = Q + W$（$W$ は気体が**された**仕事）、$C_V$ と $C_p$、$\mathrm{d}S = \mathrm{d}Q_\text{可逆}/T$ を使います）。数学は、高校の1変数の微分（$\ln x$ の微分が $1/x$ になることも）だけで読めます。偏微分は、この回の中で教えます。教材1 第14回「変数が2つ以上の関数と偏微分」にも同じ数学の回がありますが、この回だけで読めるように書いてあります（読んであると、少し楽です）。

## 圧力は、体積と温度の2つで決まる

自転車のタイヤの空気の量（物質量）は、ほとんど変わりません。そのとき、中の空気の圧力 $p$ は、体積 $V$ と温度 $T$ が決まれば決まります。第3回で見たように、理想気体なら

$$p(V, T) = \frac{nRT}{V}$$

です（$p$ は $V$ と $T$ の**関数**。$V$ と $T$ を入れると $p$ が出てくる、という意味です）。内部エネルギー $U(T, V)$ や、第10回のエントロピー $S(T, V)$ も、同じように、$T$ と $V$ を決めれば決まる量です。第10回で出した

$$S(T, V) = nC_V\ln T + nR\ln V + (\text{定数})$$

がそれです（$\Delta S = nC_V\ln(T_2/T_1) + nR\ln(V_2/V_1)$ の、変化の前後の差をとる前の形です。定数は、$S = 0$ の基準の選び方で決まる値で、差をとれば消えます）。

熱力学では、こうした**状態で決まる量**を、2つの変数の関数として扱います。そのため、「ほかを止めて、1つだけ動かしたとき、どう変わるか」を調べる道具、**偏微分**が要ります。この回は、その数学を、熱力学で使う形で急ぎ足で教える回です。この回では、次の問いに答えます。

1. 2つの変数で決まる量を、どう描き、どう変わり方を測るか（偏微分）
2. 両方の変数が同時に少し変わったとき、量はどれだけ変わるか（全微分）
3. 状態で決まる量（$U$、$S$）と、道で決まる量（$Q$、$W$）は、数学ではどう違うか。そこから、基本の式 $\mathrm{d}U = T\,\mathrm{d}S - p\,\mathrm{d}V$ が出る

```python
!pip install matplotlib-fontja
```

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib_fontja
import sympy as sp
from scipy.constants import R           # 気体定数 [J/(mol K)]
```

## 2つの変数の関数を、図にする

$n = 1.0\ \mathrm{mol}$ の理想気体の $p(V, T)$ を描きます。横軸が体積 $V$、もう1つの横軸が温度 $T$、高さが圧力 $p$ の**曲面**にすると、1つの面ができます。同じ図を、地図の等高線のように、$p$ が同じ値になる点を結んだ**等高線**で描くこともできます。

```python
n_mol = 1.0                                   # 物質量 [mol]
V_arr = np.linspace(0.010, 0.050, 100)        # 体積 [m^3]（10 L〜50 L）
T_arr = np.linspace(200.0, 400.0, 100)        # 温度 [K]
VV, TT = np.meshgrid(V_arr, T_arr)
pp = n_mol * R * TT / VV / 1e3                # 圧力 [kPa]

fig = plt.figure(figsize=(11, 4.5))

ax1 = fig.add_subplot(1, 2, 1, projection="3d")
ax1.plot_surface(VV * 1e3, TT, pp, cmap="viridis")
ax1.set_xlabel("体積 V [L]")
ax1.set_ylabel("温度 T [K]")
ax1.set_zlabel("圧力 p [kPa]")

ax2 = fig.add_subplot(1, 2, 2)
cs = ax2.contour(VV * 1e3, TT, pp, levels=[50, 75, 100, 150, 200, 300, 400])
ax2.clabel(cs, fmt="%d kPa")
ax2.set_xlabel("体積 V [L]")
ax2.set_ylabel("温度 T [K]")
plt.show()
```

曲面は、温度が高いほど高く、体積が小さいほど高くなっています。等高線は、$p$ が一定の点を結んだ線で、右上がり（$p = nRT/V$ で $p$ 一定なら $T \propto V$）の直線になります。

1つ大事な見方があります。この面を、**$T$ を一定の値で切る**（たとえば $T = 300\ \mathrm{K}$ の面で切る）と、切り口は $p = nRT/V$ の曲線で、第6回の $p$-$V$ 図の**等温線**です。**$V$ を一定の値で切る**と、切り口は $p = (nR/V)T$ の直線です。偏微分は、この切り口の線の**傾き**のことです。

## 偏微分：ほかの変数を止めて、1つだけ動かす

$p(V, T)$ で、体積を $V_0$ に止めて、温度だけを動かします。すると $p$ は $T$ だけの関数で、その傾きは、高校の微分でそのまま計算できます。これを、$V$ を止めたときの $T$ についての**偏微分**といい、

$$\left(\frac{\partial p}{\partial T}\right)_V = \lim_{\Delta T\to 0}\frac{p(V, T + \Delta T) - p(V, T)}{\Delta T}$$

と書きます。丸い $\partial$（ラウンドディー）は、「変数が2つ以上ある関数の、1つだけについての微分」の記号です。**下の添え字 $V$ は、止めている変数**です。熱力学では、止めている変数を必ず書きます（同じ $\partial T$ でも、何を止めるかで意味が変わるためで、あとで見ます）。

$p = nRT/V$ なら、$V$ を定数とみなして $T$ で微分して

$$\left(\frac{\partial p}{\partial T}\right)_V = \frac{nR}{V}$$

です。同じように、$T$ を止めて $V$ で微分すると

$$\left(\frac{\partial p}{\partial V}\right)_T = -\frac{nRT}{V^2}$$

です（$1/V$ の微分は $-1/V^2$）。単位は、それぞれ $\mathrm{Pa/K}$ と $\mathrm{Pa/m^3}$ です。式を出したら、次元を確かめます。$nR/V$ は、$\mathrm{mol}\cdot\mathrm{J/(mol\,K)}/\mathrm{m^3} = \mathrm{J/(K\,m^3)} = \mathrm{Pa/K}$ で、合っています。

ことばで言うと、$\left(\dfrac{\partial p}{\partial T}\right)_V$ は「体積を変えずに温度を $1\ \mathrm{K}$ 上げると、圧力がどれだけ上がるか」で、$\left(\dfrac{\partial p}{\partial V}\right)_T$ は「温度を変えずに体積を増やすと、圧力がどれだけ下がるか」です。

次のコードで、SymPy の微分と、小さな $\Delta T$ で割る計算（数値微分）を比べます。状態は $T = 300\ \mathrm{K}$、$V = 0.025\ \mathrm{m^3}$（$25\ \mathrm{L}$）の $1\ \mathrm{mol}$ です。

```python
n_s, R_s, T_s, V_s = sp.symbols("n R T V", positive=True)
p_expr = n_s * R_s * T_s / V_s                       # p(T, V) = nRT/V

dp_dT = sp.diff(p_expr, T_s)                         # (∂p/∂T)_V：V を止めて T で微分
dp_dV = sp.diff(p_expr, V_s)                         # (∂p/∂V)_T：T を止めて V で微分
print("(∂p/∂T)_V =", dp_dT)
print("(∂p/∂V)_T =", dp_dV)

values = {n_s: 1.0, R_s: R, T_s: 300.0, V_s: 0.025}
print(f"(∂p/∂T)_V = {float(dp_dT.subs(values)):.1f} Pa/K")
print(f"(∂p/∂V)_T = {float(dp_dV.subs(values)):.3e} Pa/m^3")

# 数値微分：ΔT だけ動かして、p の変化を ΔT で割る（V は止める）
def p_func(T, V, n=1.0):
    return n * R * T / V

for dT in [10.0, 1.0, 0.01]:
    slope = (p_func(300.0 + dT, 0.025) - p_func(300.0, 0.025)) / dT
    print(f"ΔT = {dT:5.2f} K のときの割り算 = {slope:.3f} Pa/K")
```

どちらも約 $333\ \mathrm{Pa/K}$ になります。$\Delta T$ を小さくしても値はほとんど変わりません（$p$ が $T$ の1次式なので、割り算の値が、ここでは $\Delta T$ によらず正確に同じです）。この状態で、体積一定のまま温度を $1\ \mathrm{K}$ 上げると、圧力は約 $333\ \mathrm{Pa}$、つまり約 $0.33\ \mathrm{kPa}$ 上がります（もとの圧力は約 $100\ \mathrm{kPa}$ なので、約 $0.33\ \%$ で、$1/T = 1/300$ と同じ割合です）。

### やってみよう

$T$ を $400\ \mathrm{K}$ に、$V$ を $0.050\ \mathrm{m^3}$ に変えて、$\left(\dfrac{\partial p}{\partial T}\right)_V$ がどう変わるか、予想してから確かめましょう（式 $nR/V$ からは、$V$ が $2$ 倍なら半分になり、$T$ には関係しません）。

## 止める変数が違うと、値が違う

熱力学では、同じ量 $S$ を、いろいろな変数の組で書きます。たとえば、$S$ を $(T, V)$ の関数 $S(T, V)$ と見ても、$(T, p)$ の関数 $S(T, p)$ と見てもかまいません。**どちらを止めて $T$ で微分するか**で、値が変わります。理想気体で確かめましょう。

$S(T, V) = nC_V\ln T + nR\ln V + (\text{定数})$ に、$V = nRT/p$（第3回）を入れると、$S(T, p)$ が出ます。

```python
Cv_s, p_s, S0 = sp.symbols("C_V p S_0", positive=True)

S_TV = n_s * Cv_s * sp.log(T_s) + n_s * R_s * sp.log(V_s) + S0        # S(T, V)
S_Tp = S_TV.subs(V_s, n_s * R_s * T_s / p_s)                          # V を nRT/p に置き換えて S(T, p) にする
S_Tp = sp.expand_log(S_Tp, force=True)
print("S(T, p) =", S_Tp)

dS_dT_V = sp.diff(S_TV, T_s)                                          # (∂S/∂T)_V
dS_dT_p = sp.diff(S_Tp, T_s)                                          # (∂S/∂T)_p
print("(∂S/∂T)_V =", sp.simplify(dS_dT_V))
print("(∂S/∂T)_p =", sp.simplify(dS_dT_p))
print("T (∂S/∂T)_V =", sp.simplify(T_s * dS_dT_V))
print("T (∂S/∂T)_p =", sp.simplify(T_s * dS_dT_p))
```

結果は、$\left(\dfrac{\partial S}{\partial T}\right)_V = \dfrac{nC_V}{T}$ と $\left(\dfrac{\partial S}{\partial T}\right)_p = \dfrac{n(C_V + R)}{T}$ です。**同じ $S$ を同じ $T$ で偏微分しているのに、止めている量が $V$ か $p$ かで、$R$ の分だけ値が違います。**

これは、第5回の $C_V$ と $C_p$ の違いそのものです。$T\,\mathrm{d}S = \mathrm{d}Q_\text{可逆}$ なので、$T\left(\dfrac{\partial S}{\partial T}\right)_V$ は「体積を止めて温度を上げるのに要る熱」＝ $nC_V$、$T\left(\dfrac{\partial S}{\partial T}\right)_p$ は「圧力を止めて温度を上げるのに要る熱」＝ $nC_p$ です。$C_p = C_V + R$（第5回のマイヤーの関係）が、偏微分の言い方で、もう一度出てきました。止める変数を添え字で書くのは、このためです。

### やってみよう

$S(T, V)$ を、$T$ を止めて $V$ で微分した $\left(\dfrac{\partial S}{\partial V}\right)_T$ を SymPy で出してみましょう（$nR/V$ になります）。理想気体では、これは $\left(\dfrac{\partial p}{\partial T}\right)_V = nR/V$ と同じ値です。偶然ではなく、この回の最後で名前だけ紹介する「マクスウェルの関係式」の1つで、理想気体でなくても成り立ちます。

## 全微分：2つの変数が同時に少し変わるとき

温度も体積も、同時に少し変わると、$p$ はどれだけ変わるでしょうか。$T$ が $\mathrm{d}T$、$V$ が $\mathrm{d}V$ だけ変わったとき、$p$ の変化は、**「$T$ だけが変わったときの変化」と「$V$ だけが変わったときの変化」の足し算**で近似できます。

$$\boxed{\,\mathrm{d}p = \left(\frac{\partial p}{\partial T}\right)_V\mathrm{d}T + \left(\frac{\partial p}{\partial V}\right)_T\mathrm{d}V\,}$$

これを**全微分**といいます。1変数の $\mathrm{d}f = f'(x)\,\mathrm{d}x$（接線で近づける）を、曲面に対する接平面（曲面の上の1点を通り、そこでの傾きが曲面と同じ平面）に広げたものです。変化が小さいほど正確で、近似の誤差は、変化の大きさの2乗くらいで小さくなります。全微分は、$\mathrm{d}T$ や $\mathrm{d}V$ に比例する項（1次の項）だけを残した式で、捨てた項は $(\mathrm{d}T)^2$、$\mathrm{d}T\,\mathrm{d}V$、$(\mathrm{d}V)^2$ のような、小さな量を2つかけた項（2次の量）だからです（1変数の接線の近似で、$(\mathrm{d}x)^2$ 以上の項を捨てているのと同じです）。2つとも $1/10$ にすると、2次の量は $1/100$ になります。あとで数で見ます。

数値で確かめます。$T = 300\ \mathrm{K}$、$V = 0.025\ \mathrm{m^3}$ から、$\mathrm{d}T$ と $\mathrm{d}V$ を同じ割合で小さくしていって、全微分の近似と、本当の $\Delta p = p(T + \mathrm{d}T, V + \mathrm{d}V) - p(T, V)$ を比べます。

```python
T0, V0 = 300.0, 0.025                         # もとの状態 [K], [m^3]
dp_dT_0 = n_mol * R / V0                      # (∂p/∂T)_V [Pa/K]
dp_dV_0 = -n_mol * R * T0 / V0**2             # (∂p/∂V)_T [Pa/m^3]

print("割合 s   ΔT[K]   ΔV[L]    本当の Δp[Pa]   全微分 dp[Pa]   誤差[Pa]   誤差/Δp")
for s in [1.0, 0.1, 0.01, 0.001]:
    dT, dV = 30.0 * s, 0.005 * s              # s = 1 で、T が 10 %、V が 20 % 増える
    exact = p_func(T0 + dT, V0 + dV) - p_func(T0, V0)
    approx = dp_dT_0 * dT + dp_dV_0 * dV
    print(f"{s:6.3f}  {dT:6.2f}  {dV * 1e3:6.3f}  {exact:14.3f}  {approx:14.3f}  {exact - approx:9.4f}  {(exact - approx) / exact:9.2e}")
```

$s = 1$（$T$ が $10\ \%$、$V$ が $20\ \%$ の変化）では、本当の $\Delta p$ は約 $-8.3\ \mathrm{kPa}$、全微分の値は約 $-10.0\ \mathrm{kPa}$ で、ずれが目立ちます。$s$ を $1/10$ にするごとに、誤差が約 $1/100$ になります（2次の量なので）。$\Delta p$ そのものは約 $1/10$ になるので、割合（右の列）は $1/10$ ずつ小さくなります。$s = 0.001$（$T$ が $0.01\ \%$、$V$ が $0.02\ \%$）では、誤差は $\Delta p$ の $2\times10^{-4}$ 倍くらいです。熱力学で「微小な変化」と言うときは、このくらい小さな変化を考えます。

## 2階の偏微分：順番を入れ替えても同じ

偏微分は、もう一度偏微分できます。$p$ を $T$ で偏微分してから $V$ で偏微分した $\dfrac{\partial}{\partial V}\left(\dfrac{\partial p}{\partial T}\right)$ と、順番を逆にした $\dfrac{\partial}{\partial T}\left(\dfrac{\partial p}{\partial V}\right)$ は、**なめらかな関数なら（正確には、2階の偏微分が、その近くで連続なら）、同じ値**です（証明は省き、結果だけ使います）。熱力学で出てくる関数は、相転移（第13回「水が氷や水蒸気になる（相転移）」）が起きる所のような特別な所を除けば、なめらかなものとして扱います。SymPy で確かめます。

```python
d2_a = sp.diff(p_expr, T_s, V_s)              # まず T で、次に V で
d2_b = sp.diff(p_expr, V_s, T_s)              # まず V で、次に T で
print("p： ∂²p/∂V∂T =", d2_a, "、∂²p/∂T∂V =", d2_b, "、差 =", sp.simplify(d2_a - d2_b))

d2_c = sp.diff(S_TV, T_s, V_s)
d2_d = sp.diff(S_TV, V_s, T_s)
print("S： ∂²S/∂V∂T =", d2_c, "、∂²S/∂T∂V =", d2_d)

# ついでに、熱力学と関係のない関数でも
x_s, y_s = sp.symbols("x y")
f = x_s**2 * sp.sin(y_s) + sp.exp(x_s * y_s)
print("f = x^2 sin y + exp(xy)： 差 =", sp.simplify(sp.diff(f, x_s, y_s) - sp.diff(f, y_s, x_s)))
```

どれも差が $0$ になります。この性質は、次の節で、「全微分になる量」を見分けるのに使います。

## 状態の量と、熱・仕事の小さな量

第5回で、$U$ は状態だけで決まる量、$Q$ と $W$ は道（変化のしかた）で変わる量だと言いました。偏微分を使うと、この違いが数で見えます。

第10回では熱の小さな量を $\mathrm{d}Q$ と書きましたが、この回からは $\delta Q$ と書き、仕事の小さな量も $\delta W$ と書きます（$\delta$ はギリシャ文字の「デルタ」の小文字）。表す量は同じで、書き方だけを変えます。$\mathrm{d}$ ではなく $\delta$ と書くのは、「ある関数の小さな変化（このあと出てくる全微分）ではなく、道によって変わる量だ」という印です。

まず、道による違いを数で見ます。理想気体 $1\ \mathrm{mol}$（単原子分子、$C_V = \frac{3}{2}R$、第5回）が、状態 A（$p = 3.0\times10^5\ \mathrm{Pa}$、$V = 0.010\ \mathrm{m^3}$）から、状態 B（$p = 1.0\times10^5\ \mathrm{Pa}$、$V = 0.025\ \mathrm{m^3}$）へ、準静的に変わります。次の2つの道で比べます。

- 道1：まず体積を止めて圧力を下げ（A → C）、次に圧力を止めて体積を増やす（C → B）
- 道2：まず圧力を止めて体積を増やし（A → D）、次に体積を止めて圧力を下げる（D → B）

各段で、$\delta W = -p\,\mathrm{d}V$、$\mathrm{d}U = nC_V\,\mathrm{d}T$、$\delta Q = \mathrm{d}U - \delta W$（第1法則）を、細かく切って足し合わせます。

```python
n = 1.0
Cv = 1.5 * R                                  # 単原子分子の C_V [J/(mol K)]
pA, VA = 3.0e5, 0.010                         # 状態 A [Pa], [m^3]
pB, VB = 1.0e5, 0.025                         # 状態 B

def segment(p_start, V_start, p_end, V_end, steps=10000):
    """(p, V) を直線で動かす小さな段に分けて、気体がされる仕事 W、ΔU、熱 Q を足し合わせる。
    ここでは、体積だけ・圧力だけが変わる段（p-V 図で縦か横の直線）に使う。"""
    p_line = np.linspace(p_start, p_end, steps + 1)
    V_line = np.linspace(V_start, V_end, steps + 1)
    p_mid = 0.5 * (p_line[1:] + p_line[:-1])
    W = np.sum(-p_mid * np.diff(V_line))                        # 気体がされる仕事 -∫p dV [J]
    dU = n * Cv * (p_end * V_end - p_start * V_start) / (n * R) # ΔU = nC_V ΔT、T = pV/(nR) [J]
    return W, dU, dU - W                                        # Q = ΔU - W

def two_steps(first, second):
    W1, U1, Q1 = segment(*first)
    W2, U2, Q2 = segment(*second)
    return W1 + W2, U1 + U2, Q1 + Q2

# 道1：A(pA,VA) → C(pB,VA) → B(pB,VB)
path1 = two_steps((pA, VA, pB, VA), (pB, VA, pB, VB))
# 道2：A(pA,VA) → D(pA,VB) → B(pB,VB)
path2 = two_steps((pA, VA, pA, VB), (pA, VB, pB, VB))

for name, (W, dU, Q) in [("道1", path1), ("道2", path2)]:
    print(f"{name}：W = {W:7.0f} J、ΔU = {dU:7.0f} J、Q = {Q:7.0f} J、Q + W = {Q + W:7.0f} J")
```

結果は次のとおりです。

| 道 | 気体がされる仕事 $W$ | 受け取る熱 $Q$ | 内部エネルギーの変化 $\Delta U$ |
|---|---|---|---|
| 道1 | $-1500\ \mathrm{J}$ | $+750\ \mathrm{J}$ | $-750\ \mathrm{J}$ |
| 道2 | $-4500\ \mathrm{J}$ | $+3750\ \mathrm{J}$ | $-750\ \mathrm{J}$ |

**$\Delta U$ は、どちらの道でも $-750\ \mathrm{J}$ で、同じ**です（理想気体の $U$ は温度 $T$ だけで決まり、A の温度と B の温度は、どの道を通るかに関係なく決まっているため）。**$W$ と $Q$ は、道によって違います**。それでも、どちらの道でも $\Delta U = Q + W$ を満たしています。

数学の言い方にすると、こうなります。$U(T, V)$ のような状態の量の小さな変化は、全微分

$$\mathrm{d}U = \left(\frac{\partial U}{\partial T}\right)_V\mathrm{d}T + \left(\frac{\partial U}{\partial V}\right)_T\mathrm{d}V$$

で書けて、足し合わせた結果（$\Delta U = \int \mathrm{d}U$）は始めと終わりだけで決まります。一方、$\delta Q$ と $\delta W$ は、そのような $U$ のような関数の全微分では書けず、足し合わせた結果が道で変わります。

### 全微分になるかどうかの見分け方

$\mathrm{d}F = M\,\mathrm{d}T + N\,\mathrm{d}V$ という形の小さな量が、ある関数 $F(T, V)$ の全微分になっているなら、$M = \left(\dfrac{\partial F}{\partial T}\right)_V$、$N = \left(\dfrac{\partial F}{\partial V}\right)_T$ です。すると、前の節の2階の偏微分の順番を入れ替えても同じことから、

$$\left(\frac{\partial M}{\partial V}\right)_T = \left(\frac{\partial N}{\partial T}\right)_V$$

でなければなりません。逆に、この式が成り立てば、その $\mathrm{d}F$ は全微分です（この向きの証明は省き、結果だけ使います。変数の範囲に穴が無い、なめらかな場合です）。

理想気体の、可逆な変化の熱を調べます。$\delta Q_\text{可逆} = \mathrm{d}U + p\,\mathrm{d}V = nC_V\,\mathrm{d}T + \dfrac{nRT}{V}\,\mathrm{d}V$ です。

```python
M = n_s * Cv_s                                # dT の係数
N = n_s * R_s * T_s / V_s                     # dV の係数
print("δQ = M dT + N dV：")
print("  ∂M/∂V =", sp.diff(M, V_s), "、∂N/∂T =", sp.diff(N, T_s))
print("  → 等しくない：全微分ではない（δQ は状態の量の変化ではない）")

# 1/T をかけると？
M2, N2 = M / T_s, N / T_s
print("δQ/T = (M/T) dT + (N/T) dV：")
print("  ∂(M/T)/∂V =", sp.diff(M2, V_s), "、∂(N/T)/∂T =", sp.diff(N2, T_s))
print("  → 等しい：全微分になる")

# 実際に、その関数が S(T, V) になっていることを確かめる
dS_T = sp.diff(S_TV, T_s)                      # (∂S/∂T)_V
dS_V = sp.diff(S_TV, V_s)                      # (∂S/∂V)_T
print("δQ/T の dT の係数 =", sp.simplify(M2), "、S の ∂S/∂T =", sp.simplify(dS_T))
print("δQ/T の dV の係数 =", sp.simplify(N2), "、S の ∂S/∂V =", sp.simplify(dS_V))
```

$\delta Q_\text{可逆}$ は、$\left(\dfrac{\partial M}{\partial V}\right)_T = 0$ と $\left(\dfrac{\partial N}{\partial T}\right)_V = \dfrac{nR}{V}$ が等しくないので、**全微分ではありません**。熱が道で変わる量であることと合っています。ところが、**$T$ で割ると**、2つとも $0$ で等しくなり、**全微分になります**。しかも、その関数は第10回の $S(T, V) = nC_V\ln T + nR\ln V + (\text{定数})$ です。第10回で「$Q$ は道で変わるのに、$\int \mathrm{d}Q_\text{可逆}/T$ は道によらない」と言ったことが、偏微分では、「$1/T$ をかけると全微分になる」という式の言い方になります。この $1/T$ のように、全微分にするためにかける数を、**積分因子**といいます。

仕事の $\delta W = -p\,\mathrm{d}V = 0\cdot\mathrm{d}T - \dfrac{nRT}{V}\,\mathrm{d}V$ も、$\left(\dfrac{\partial 0}{\partial V}\right)_T = 0$ と $\left(\dfrac{\partial}{\partial T}\left(-\dfrac{nRT}{V}\right)\right)_V = -\dfrac{nR}{V}$ が等しくないので、全微分ではありません（$\int p\,\mathrm{d}V$ が、$p$-$V$ 図の道で変わる、第6回の話と合っています）。

### やってみよう

道1と道2を逆に回る（A → 道1 → B → 道2 を逆向き → A）1周のサイクルを考えて、1周で $\Delta U$、$Q$、$W$ がそれぞれいくつになるかを、上の表から計算してみましょう（状態の量は1周で元に戻る、熱と仕事は戻らない）。

## 基本の式：$\mathrm{d}U = T\,\mathrm{d}S - p\,\mathrm{d}V$

第12回「自由エネルギーと、変化の向き」で使う、いちばん大事な式を作ります。

**可逆な（準静的な）小さな変化**を考えます。第1法則 $\mathrm{d}U = \delta Q + \delta W$（$W$ は気体がされた仕事）の、

- 仕事は、第5回・第6回から $\delta W = -p\,\mathrm{d}V$
- 熱は、第10回の定義 $\mathrm{d}S = \delta Q_\text{可逆}/T$ から $\delta Q_\text{可逆} = T\,\mathrm{d}S$

を代入すると、

$$\boxed{\,\mathrm{d}U = T\,\mathrm{d}S - p\,\mathrm{d}V\,}$$

です。これを、**熱力学の基本の式**と呼びます（物質量が一定で、体積が変わる仕事だけがある、1成分の流体の場合の式です）。

ここで、$U$ を $S$ と $V$ の関数 $U(S, V)$ と見ると、全微分は $\mathrm{d}U = \left(\dfrac{\partial U}{\partial S}\right)_V\mathrm{d}S + \left(\dfrac{\partial U}{\partial V}\right)_S\mathrm{d}V$ です。この2つの式の $\mathrm{d}S$ と $\mathrm{d}V$ の係数を比べると、

$$\boxed{\,\left(\frac{\partial U}{\partial S}\right)_V = T,\qquad \left(\frac{\partial U}{\partial V}\right)_S = -p\,}$$

が読めます。ことばで言うと、

- **温度は、「体積を変えずにエントロピーを増やしたとき、内部エネルギーがどれだけ増えるか」** です。体積を止めると $\delta W = 0$ なので、$\mathrm{d}U = \delta Q = T\,\mathrm{d}S$ で、確かにそうなります
- **圧力は、「エントロピーを変えずに（可逆な断熱で）体積を増やしたとき、内部エネルギーがどれだけ減るか」** です。$\mathrm{d}S = 0$ なら $\delta Q = 0$（可逆な断熱変化、第6回）で、$\mathrm{d}U = -p\,\mathrm{d}V$、つまり気体は、膨らんだ分だけ仕事をして、$U$ が減ります

ここで、「可逆な変化」で導いた式が、実際の変化が不可逆でも使えるのか、という疑問が出ます。$U$、$S$、$V$ は、どれも状態で決まる量です。近くにある2つの平衡の状態の差は、どんな道を通っても同じなので、この式は、（途中がどうであれ）**始めと終わりの状態の差の関係**として成り立ちます。ただし、不可逆な変化では、$T\,\mathrm{d}S$ は「その変化で受け取った熱」ではなくなり（第10回の $\Delta S \ge \int \delta Q/T$）、$-p\,\mathrm{d}V$ も「された仕事」と一致しなくなります。式の各項を、熱と仕事と読めるのは、可逆な変化のときだけです。

理想気体で、この2つの式が実際に成り立つことを、SymPy で確かめます。$S(T, V)$ を $T$ について解いて、$U = nC_VT$ を $S$ と $V$ の式にします。

```python
S_s = sp.symbols("S", real=True)
# S = nC_V ln T + nR ln V + S0 を T について解く：T = exp((S - S0 - nR ln V)/(nC_V))
T_of_SV = sp.exp((S_s - S0 - n_s * R_s * sp.log(V_s)) / (n_s * Cv_s))
U_SV = n_s * Cv_s * T_of_SV                                   # U(S, V) = nC_V T（理想気体）

dU_dS = sp.simplify(sp.diff(U_SV, S_s))                       # (∂U/∂S)_V
dU_dV = sp.simplify(sp.diff(U_SV, V_s))                       # (∂U/∂V)_S

print("(∂U/∂S)_V - T       =", sp.simplify(dU_dS - T_of_SV))
print("(∂U/∂V)_S - (-nRT/V) =", sp.simplify(dU_dV - (-n_s * R_s * T_of_SV / V_s)))

# 数値の例：1 mol、1 気圧 = 101325 Pa、300 K の単原子気体が、可逆な断熱で 1 L だけ膨らむ
p_atm = 101325.0
dV = 1.0e-3                                                   # 体積の増加 [m^3]
print(f"断熱で 1 L 膨らむと、U は約 {p_atm * dV:.0f} J 減る（ΔU ≈ -p ΔV、体積の変化が小さいときの近似）")
```

どちらも $0$ になり、$\left(\dfrac{\partial U}{\partial S}\right)_V = T$ と $\left(\dfrac{\partial U}{\partial V}\right)_S = -p$ が、理想気体で確かめられました。最後の数は、大気圧のもとで、体積を $1\ \mathrm{L}$ 増やすのは、約 $101\ \mathrm{J}$ の仕事だという、第5回の数値の感覚と合っています。

さらに、$U(S, V)$ の2階の偏微分の順番を入れ替えると、$\left(\dfrac{\partial T}{\partial V}\right)_S = -\left(\dfrac{\partial p}{\partial S}\right)_V$ が出ます（上の「見分け方」と同じ考え方です）。同じ形の式が、$T$、$p$、$S$、$V$ の4つの量について何本か作れます。これを**マクスウェルの関係式**といい、実験で測りにくい量（$S$ の変化）を、測りやすい量（$p$、$V$、$T$）で言い換えるのに使います。この教材では、使う場面が来たところで、1本ずつ出します。

## 実例：炎天下の車のタイヤ

車を炎天下に置くと、タイヤの空気が熱くなります。タイヤは、ゴムなので少しは膨らみますが、ほぼ体積が一定として考えます。圧力はどれだけ上がるでしょうか。

$p = nRT/V$ から、体積を止めたときの偏微分は $\left(\dfrac{\partial p}{\partial T}\right)_V = \dfrac{p}{T}$ です。いま、$20\ ^\circ\mathrm{C}$（$293\ \mathrm{K}$）で $p = 2.4\times10^5\ \mathrm{Pa}$（空気の絶対圧。ゲージ圧にすると約 $1.4\ \mathrm{bar}$、値は仮の例です）のタイヤが、$50\ ^\circ\mathrm{C}$（$323\ \mathrm{K}$）になったとします。タイヤが $1\ \%$ だけ膨らむ場合（$\mathrm{d}V/V = +0.01$）も、全微分で見積もります。

```python
T_a, T_b = 293.15, 323.15                      # 20 ℃ と 50 ℃ [K]
p_a = 2.4e5                                    # 20 ℃ での圧力（絶対圧）[Pa]
dT = T_b - T_a                                 # 温度の上昇 [K]

# (1) 体積一定：p は T に比例するので、全微分でも正確
dp_const_V = (p_a / T_a) * dT
print(f"(1) 体積一定：Δp = {dp_const_V / 1e3:.1f} kPa → p = {(p_a + dp_const_V) / 1e3:.1f} kPa")

# (2) 体積が 1 % 増える：dp/p = dT/T - dV/V（全微分を p で割った形）
dV_over_V = 0.01
rate_approx = dT / T_a - dV_over_V
p_b_approx = p_a * (1.0 + rate_approx)
p_b_exact = p_a * (T_b / T_a) / (1.0 + dV_over_V)
print(f"(2) 体積 +1 %：全微分の近似 p = {p_b_approx / 1e3:.1f} kPa、本当の値 p = {p_b_exact / 1e3:.1f} kPa")
```

体積が一定なら約 $24.6\ \mathrm{kPa}$（$0.25\ \mathrm{bar}$ ほど）上がり、約 $265\ \mathrm{kPa}$ になります。$1\ \%$ 膨らむと、上がり方は約 $2.4\ \mathrm{kPa}$（全微分の見積もり）だけ小さくなり、約 $262\ \mathrm{kPa}$ です。本当の値（約 $261.9\ \mathrm{kPa}$）とのずれは $0.2\ \mathrm{kPa}$ ほどで、$T$ が $10\ \%$ 変わる大きめの変化でも、全微分で十分に見積もれます。タイヤの空気圧を、走る前の冷えているときに測るように言われるのは、このためです（温まったタイヤで測ると、圧力が高く出ます）。

## 例題

### 問1

$n = 2.0\ \mathrm{mol}$ の理想気体が、$T = 350\ \mathrm{K}$、$V = 0.050\ \mathrm{m^3}$ にあります。（1）$\left(\dfrac{\partial p}{\partial T}\right)_V$ と $\left(\dfrac{\partial p}{\partial V}\right)_T$ を、SymPy で出して、値を計算しましょう（単位も付ける）。（2）温度が $+2\ \mathrm{K}$、体積が $-0.001\ \mathrm{m^3}$（$-1\ \mathrm{L}$）だけ変わったとき、全微分で $\Delta p$ を見積もり、本当の $\Delta p$ と比べましょう。

詰まったら AI にこう聞いてみよう：

```text
答えは言わずに、ヒントを1つだけください。
p = nRT/V を T だけで微分するときと、V だけで微分するときで、
何を定数として扱うのかを、確かめたいです。
```

```python
# ここに書いてみよう
```

### 問2

理想気体の可逆な変化の熱 $\delta Q_\text{可逆}$ を、$T$ と圧力 $p$ を変数にして書くと、$\delta Q_\text{可逆} = nC_p\,\mathrm{d}T - \dfrac{nRT}{p}\,\mathrm{d}p$ になります（$\delta Q_\text{可逆} = nC_V\,\mathrm{d}T + p\,\mathrm{d}V$ に、$V = nRT/p$ の全微分 $\mathrm{d}V = \dfrac{nR}{p}\,\mathrm{d}T - \dfrac{nRT}{p^2}\,\mathrm{d}p$ を入れ、$C_p = C_V + R$ を使った形です）。（1）これが全微分でないことを、$\mathrm{d}T$ と $\mathrm{d}p$ の係数を使って、SymPy で確かめましょう。（2）$T$ で割ると、全微分になることを、確かめましょう。（3）全微分になった関数が、$nC_p\ln T - nR\ln p + (\text{定数})$ であることを確かめましょう（本文の $S(T, p)$ と同じ形です）。

詰まったら AI にこう聞いてみよう：

```text
答えは言わずに、ヒントを1つだけください。
M dT + N dp が全微分になる条件（∂M/∂p と ∂N/∂T の関係）を使って、
SymPy でどう確かめればよいか、手順だけ教えてください。
```

```python
# ここに書いてみよう
```

### 問3

2原子分子の理想気体（$C_V = \frac{5}{2}R$）$1.0\ \mathrm{mol}$ が、状態 A（$p = 2.0\times10^5\ \mathrm{Pa}$、$V = 0.020\ \mathrm{m^3}$）から状態 B（$p = 4.0\times10^5\ \mathrm{Pa}$、$V = 0.015\ \mathrm{m^3}$）へ、準静的に変わります。（1）道1「体積を止めて圧力を上げ、次に圧力を止めて体積を減らす」と、道2「圧力を止めて体積を減らし、次に体積を止めて圧力を上げる」で、それぞれ $W$（気体がされる仕事）、$\Delta U$、$Q$ を求めましょう。（2）$\Delta U$ が道によらず、$W$ と $Q$ が道で変わることを確かめましょう。

詰まったら AI にこう聞いてみよう：

```text
答えは言わずに、ヒントを1つだけください。
体積を止めた段と、圧力を止めた段で、それぞれ W がどう計算できるか、
そして ΔU は始めと終わりの温度だけで決まることを、確かめたいです。
```

```python
# ここに書いてみよう
```

## この回のポイント

- 状態の量は、2つの変数の関数（$p(V, T)$、$U(T, V)$、$S(T, V)$）で、面や等高線で描ける。偏微分 $\left(\dfrac{\partial p}{\partial T}\right)_V$ は、下の添え字の変数を止めて、1つだけ動かしたときの変わり方。止める変数が違うと値が違う（$T\left(\dfrac{\partial S}{\partial T}\right)_V = nC_V$ と $T\left(\dfrac{\partial S}{\partial T}\right)_p = nC_p$）。計算は SymPy で確かめられる
- 全微分 $\mathrm{d}p = \left(\dfrac{\partial p}{\partial T}\right)_V\mathrm{d}T + \left(\dfrac{\partial p}{\partial V}\right)_T\mathrm{d}V$ は、小さな変化の足し算で、変化を $1/10$ にすると誤差は約 $1/100$ になる。なめらかな関数なら、2階の偏微分は順番によらず、$\partial M/\partial V = \partial N/\partial T$ で全微分かどうかが分かる
- $U$ や $S$ は全微分になる（足した結果が道によらない）が、$\delta Q$ や $\delta W$ は全微分にならない（道で変わる）。$\delta Q_\text{可逆}$ は $1/T$ をかけると全微分 $\mathrm{d}S$ になる。基本の式 $\mathrm{d}U = T\,\mathrm{d}S - p\,\mathrm{d}V$ から、$\left(\dfrac{\partial U}{\partial S}\right)_V = T$、$\left(\dfrac{\partial U}{\partial V}\right)_S = -p$ が読める（第12回で使う）

## 解答

### 問1の解答

```python
n2, T2, V2 = 2.0, 350.0, 0.050
p_expr2 = n_s * R_s * T_s / V_s
vals = {n_s: n2, R_s: R, T_s: T2, V_s: V2}

a = float(sp.diff(p_expr2, T_s).subs(vals))            # (∂p/∂T)_V = nR/V
b = float(sp.diff(p_expr2, V_s).subs(vals))            # (∂p/∂V)_T = -nRT/V^2
print(f"(1) (∂p/∂T)_V = {a:.1f} Pa/K、(∂p/∂V)_T = {b:.3e} Pa/m^3")

dT2, dV2 = 2.0, -0.001
dp_total = a * dT2 + b * dV2
dp_exact = n2 * R * (T2 + dT2) / (V2 + dV2) - n2 * R * T2 / V2
print(f"(2) 全微分 {dp_total:.1f} Pa、本当の値 {dp_exact:.1f} Pa、差 {dp_exact - dp_total:.2f} Pa")
```

（1）$\left(\dfrac{\partial p}{\partial T}\right)_V = nR/V \approx 332.6\ \mathrm{Pa/K}$、$\left(\dfrac{\partial p}{\partial V}\right)_T = -nRT/V^2 \approx -2.33\times10^6\ \mathrm{Pa/m^3}$。（2）全微分で約 $+665 + 2328 \approx 2993\ \mathrm{Pa}$（約 $3.0\ \mathrm{kPa}$）、本当の値は約 $3054\ \mathrm{Pa}$ で、差は約 $0.06\ \mathrm{kPa}$（$2\ \%$）です（$T$ が $0.6\ \%$、$V$ が $2\ \%$ の変化です）。

### 問2の解答

```python
p_sym = sp.symbols("p", positive=True)
Cp_s = sp.symbols("C_p", positive=True)
M_p = n_s * Cp_s                                  # dT の係数
N_p = -n_s * R_s * T_s / p_sym                    # dp の係数
print("(1) ∂M/∂p =", sp.diff(M_p, p_sym), "、∂N/∂T =", sp.diff(N_p, T_s))
print("(2) ∂(M/T)/∂p =", sp.diff(M_p / T_s, p_sym), "、∂(N/T)/∂T =", sp.diff(N_p / T_s, T_s))

F = n_s * Cp_s * sp.log(T_s) - n_s * R_s * sp.log(p_sym)       # (3) 候補の関数
print("(3) ∂F/∂T - M/T =", sp.simplify(sp.diff(F, T_s) - M_p / T_s),
      "、∂F/∂p - N/T =", sp.simplify(sp.diff(F, p_sym) - N_p / T_s))
```

（1）$\partial M/\partial p = 0$、$\partial N/\partial T = -nR/p$ で、等しくありません。全微分ではありません。（2）$T$ で割ると、$\partial(M/T)/\partial p = 0$、$\partial(N/T)/\partial T = 0$ で、等しくなり、全微分です。（3）$F = nC_p\ln T - nR\ln p$ を偏微分すると、$\partial F/\partial T = nC_p/T = M/T$、$\partial F/\partial p = -nR/p = N/T$ で、一致します。したがって $\delta Q_\text{可逆}/T$ は $\mathrm{d}F$ で、$F$ は（定数を除いて）エントロピー $S(T, p)$ です。

### 問3の解答

```python
n3 = 1.0
Cv3 = 2.5 * R
pA3, VA3 = 2.0e5, 0.020
pB3, VB3 = 4.0e5, 0.015

def seg(p0, V0, p1, V1):
    """体積一定か圧力一定の1段について、(W, ΔU, Q) を返す（W は気体がされる仕事）"""
    if V0 == V1:
        W = 0.0                                    # 体積一定：仕事なし
    else:
        W = -p0 * (V1 - V0)                        # 圧力一定：-p ΔV
    dU = n3 * Cv3 * (p1 * V1 - p0 * V0) / (n3 * R)  # ΔU = nC_V ΔT
    return W, dU, dU - W

def total(*steps):
    res = np.sum([seg(*s) for s in steps], axis=0)
    return res

W1, U1, Q1 = total((pA3, VA3, pB3, VA3), (pB3, VA3, pB3, VB3))      # 道1
W2, U2, Q2 = total((pA3, VA3, pA3, VB3), (pA3, VB3, pB3, VB3))      # 道2
print(f"道1：W = {W1:.0f} J、ΔU = {U1:.0f} J、Q = {Q1:.0f} J")
print(f"道2：W = {W2:.0f} J、ΔU = {U2:.0f} J、Q = {Q2:.0f} J")
```

（1）道1は、体積を止めて圧力を $2\times10^5 \to 4\times10^5\ \mathrm{Pa}$ にする段（$W = 0$、$Q = \Delta U = +10000\ \mathrm{J}$）、次に圧力 $4\times10^5\ \mathrm{Pa}$ のまま体積を $0.020 \to 0.015\ \mathrm{m^3}$ にする段（$W = +2000\ \mathrm{J}$、$\Delta U = -5000\ \mathrm{J}$、$Q = -7000\ \mathrm{J}$）で、合計 $W = +2000\ \mathrm{J}$、$\Delta U = +5000\ \mathrm{J}$、$Q = +3000\ \mathrm{J}$。道2は、圧力 $2\times10^5\ \mathrm{Pa}$ のまま体積を減らす段（$W = +1000\ \mathrm{J}$、$\Delta U = -2500\ \mathrm{J}$、$Q = -3500\ \mathrm{J}$）、次に体積を止めて圧力を上げる段（$W = 0$、$Q = \Delta U = +7500\ \mathrm{J}$）で、合計 $W = +1000\ \mathrm{J}$、$\Delta U = +5000\ \mathrm{J}$、$Q = +4000\ \mathrm{J}$。（2）$\Delta U$ はどちらも $+5000\ \mathrm{J}$（A の $pV = 4000\ \mathrm{J}$ から B の $6000\ \mathrm{J}$ へ、$T$ が上がる分で、$\frac{5}{2}\times 2000 = 5000$）で同じ。$W$ と $Q$ は道で違い、どちらも $Q + W = 5000\ \mathrm{J}$ です。

次の回：第12回「自由エネルギーと、変化の向き」
