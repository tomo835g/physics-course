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

# 教材2「力学」第1部 第7回　空気の抵抗がある落下（数学：変数分離で解く）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/2_mechanics/part1/07_drag.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

## この回でできるようになること

- 空気の抵抗が速さに比例する場合と、速さの2乗に比例する場合の2つの形を区別し、どちらを使うかの見当をつけられる
- 力のつりあいから終端速度（落ちる速さがそれ以上増えなくなる速さ）を求め、雨粒・スカイダイバー・ボールで数値を出せる
- 変数分離という解き方で、$dv/dt = f(v)$ の形の式を解き、速さが時間とともに終端速度に近づく様子（時定数、$\tanh$ の形）を、式・SymPy・`solve_ivp` の3つで確かめられる

## 先に済ませておく回

第1回「この教材での AI の使い方」（空気の抵抗の力 $F = c v^2$ と、$c$ の意味と単位）、第4回「運動の3つの法則（力と加速度）」（運動方程式）、第5回「いろいろな力（重力・垂直抗力・摩擦・ばねの力）」（力のつりあい）、第6回「運動方程式をコンピュータで解く」（`solve_ivp`）。

## 落ちる速さは、どこまでも増えるのか

高いところから物を落とすと、空気がなければ、速さは $v = g t$ でどこまでも増えます。たとえば $10\ \mathrm{s}$ 落ちれば $98\ \mathrm{m/s}$（時速約 $350\ \mathrm{km}$）です。しかし、雨粒は、何千メートルも上の雲から落ちてくるのに、時速 $20\ \mathrm{km}$ ほどの速さで地面に当たります。空気の抵抗があるからです。

この回では、空気の抵抗がある落下を、まず力のつりあいで大まかに見て、そのあと、速さが時間とともにどう変わるかを式で解きます。解くのに使う数学が**変数分離**です。

## 空気の抵抗の2つの形

空気の抵抗の力は、速さ $v$ の向きと逆向きにはたらきます。大きさは、物の大きさと速さによって、おもに次の2つの形で表せます。

- 速さに比例する形：$F = b v$。小さくて遅い物（霧や砂ぼこりの粒など）
- 速さの2乗に比例する形：$F = c v^2$。ある程度大きくて速い物（野球のボール、雨粒、人など）

$b$ の単位は、$F$ が $\mathrm{N} = \mathrm{kg\,m/s^2}$、$v$ が $\mathrm{m/s}$ なので、$\mathrm{kg/s}$ です。$c$ の単位は $\mathrm{kg/m}$ です（第1回「この教材での AI の使い方」で見たとおり）。$c$ は、空気の密度 $\rho$、物の断面積 $A$、形で決まる数 $C$（単位なし）を使って $c = \tfrac{1}{2} C \rho A$ と見積もれます。

どちらも**近似**で、どちらが良い近似かは、物の大きさと速さで決まります。大きく速いほど、空気が物の後ろで渦を巻き、その効果で $v^2$ の形になります。小さく遅いほど、空気のねばりけ（粘性）が効いて、$v$ の形になります。目安は、空気の密度 $\rho$、物の大きさ $L$、速さ $v$、空気の粘性率 $\eta$（粘りけの強さを表す数。単位は $\mathrm{Pa\,s}$）で作る数 $\rho v L/\eta$（レイノルズ数といいます。単位のない数です）です。おおまかには、これが $1$ より十分小さければ $bv$ が、$1000$ くらいから $10^5$ くらいまでなら $cv^2$（$C$ がほぼ一定）がよく合います。その間（数〜数百ほど）は、どちらか1つの形ではうまく表せないので、この教材では扱いません（下で計算する直径 $2\ \mathrm{mm}$ の雨粒は、この数が約 $900$ で、$cv^2$ がおおまかに使える端のあたりです）。$10^5$ を大きく超えると $C$ がまた変わります。境目ははっきりした線ではなく、どれも目安です。身のまわりの落下の多くは $cv^2$ の側です。

この回では、重力と抵抗だけがはたらく、真下への落下を考えます。下向きを正にとり、質量を $m$、重力加速度を $g = 9.8\ \mathrm{m/s^2}$ とします。浮力（空気に押し上げられる力）は、空気より十分重い物では重力よりずっと小さいので無視します（水の粒なら、浮力は重力の約 $0.1\%$ です。空気と水の密度の比 $1.2/1000$ だからです）。

## 終端速度：力のつりあいから出す

落ち始めは速さが $0$ なので、抵抗も $0$ で、重力だけで加速します。速くなると抵抗が大きくなり、やがて抵抗が重力と等しくなります。そこで合力が $0$、加速度が $0$ になり、それ以上は速くなりません。このときの速さを**終端速度** $v_t$ といいます。

$cv^2$ の場合は、$m g = c v_t^2$ から

$$v_t = \sqrt{\frac{m g}{c}}$$

$bv$ の場合は、$m g = b v_t$ から

$$v_t = \frac{m g}{b}$$

単位を確かめると、$\sqrt{\mathrm{kg \cdot m/s^2 \,/\, (kg/m)}} = \sqrt{\mathrm{m^2/s^2}} = \mathrm{m/s}$、$\mathrm{kg \cdot (m/s^2) \,/\, (kg/s)} = \mathrm{m/s}$ で、どちらも速さの単位になっています。

雨粒、スカイダイバー、野球のボールで、$v_t = \sqrt{mg/c}$ を計算します。$\rho = 1.2\ \mathrm{kg/m^3}$ として、大きさと $C$ は、おおよその値を使います（$C$ は物の形や速さで変わるので、結果も大まかな値です）。

```python
!pip install matplotlib-fontja
```

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib_fontja

g = 9.8        # 重力加速度 [m/s^2]
rho = 1.2      # 空気の密度 [kg/m^3]

def drag_c(C, area):
    """c = (1/2) C rho A [kg/m]"""
    return 0.5 * C * rho * area

def v_terminal(m, c):
    """終端速度 sqrt(m g / c) [m/s]"""
    return np.sqrt(m * g / c)

# 雨粒：直径 2 mm の水の球（水の密度 1000 kg/m^3）、C = 0.5 とする
r = 1.0e-3
m_rain = 1000.0 * 4.0 / 3.0 * np.pi * r**3
c_rain = drag_c(0.5, np.pi * r**2)

# スカイダイバー：70 kg、うつ伏せで断面積 0.7 m^2、C = 0.5 とする
# （C は、実際に落ちる速さに合うように選んだ、おおよその値）
m_sky = 70.0
c_sky = drag_c(0.5, 0.7)

# 野球のボール：0.145 kg、c = 1e-3 kg/m（第1回と同じ）
m_ball = 0.145
c_ball = 1.0e-3

for name, m, c in [("雨粒", m_rain, c_rain), ("スカイダイバー", m_sky, c_sky), ("野球のボール", m_ball, c_ball)]:
    vt = v_terminal(m, c)
    print(name, ": c =", f"{c:.2e}", "kg/m、終端速度 =", round(vt, 1), "m/s（時速", round(vt * 3.6), "km）")
```

雨粒は約 $6.6\ \mathrm{m/s}$（時速約 $24\ \mathrm{km}$）、スカイダイバーは約 $57\ \mathrm{m/s}$（時速約 $206\ \mathrm{km}$）、野球のボールは約 $38\ \mathrm{m/s}$（時速約 $136\ \mathrm{km}$）です。測られた値では、直径 $2\ \mathrm{mm}$ の雨粒は約 $6.5\ \mathrm{m/s}$、うつ伏せのスカイダイバーは時速 $200\ \mathrm{km}$ 前後と言われ、どちらも近い値です（スカイダイバーの $C$ は、もともとこれに合うように選んであります）。野球のボールは、$30$〜$40\ \mathrm{m/s}$ ほどと見積もられています。

雨粒の終端速度は大きさで変わります。測られた値では、直径 $1\ \mathrm{mm}$ で約 $4\ \mathrm{m/s}$、$0.5\ \mathrm{mm}$ の霧雨の粒で約 $2\ \mathrm{m/s}$ で、大きな粒でも $9\ \mathrm{m/s}$ ほどが上限です（大きな粒は落ちながら平たくつぶれ、$5\ \mathrm{mm}$ ほどより大きいと分かれてしまうためです）。上の式で小さな粒を計算すると、実際より速く出ます。小さな粒では、レイノルズ数が数百より小さくなり、$cv^2$ の形が合わなくなるからです。スカイダイバーは、体を縦にして断面積を小さくすれば、終端速度が上がります。

### やってみよう

スカイダイバーが、体を縦にして断面積を $0.2\ \mathrm{m^2}$ にしたら、終端速度はどうなるでしょうか。`c_sky` を作り直して確かめましょう。

## 速さが時間とともに変わる様子を、式で解く

終端速度は、「最後にどの速さになるか」だけを教えてくれます。「どれくらいの時間で近づくか」「$5\ \mathrm{s}$ 後の速さは」を知るには、運動方程式を解かなければなりません。下向きを正として、$bv$ の場合の運動方程式は

$$m\frac{dv}{dt} = m g - b v \quad\Longrightarrow\quad \frac{dv}{dt} = g - \frac{b}{m}v$$

です。右辺が $v$ だけで決まっていて、$t$ には直接は現れません。このように $\dfrac{dv}{dt} = f(v)$ の形になっている式は、**変数分離**で解けます。

## 数学：変数分離

考え方は、$v$ に関する部分を左辺、$t$ に関する部分を右辺に分けて、両辺を積分することです。

$\dfrac{dv}{dt} = f(v)$ の両辺を $f(v)$ で割ります（$f(v) \neq 0$ の間）。

$$\frac{1}{f(v)}\frac{dv}{dt} = 1$$

両辺を $t$ で積分します。

$$\int \frac{1}{f(v)}\frac{dv}{dt}\,dt = \int 1\,dt = t + K$$

$K$ は積分定数です（抵抗の式の $C$ と混ざらないように、$K$ と書きます）。左辺は、置換積分（$v$ を $t$ の関数と見て、積分する変数を $t$ から $v$ に取り替える計算。高校の数学IIIで習います）で、$\displaystyle\int \frac{dv}{f(v)}$ になります。まとめると

$$\int \frac{dv}{f(v)} = t + K$$

です。これを短く書くのが、$\dfrac{dv}{dt}$ を分数のように扱って「$\dfrac{dv}{f(v)} = dt$ と分けてから、両辺に $\int$ を付ける」という書き方です。$dv/dt$ は本当は分数ではありませんが、いま見たように、置換積分を使えば同じ結果になるので、この書き方を使ってかまいません。左辺が積分できて、$v$ について解ければ、$v(t)$ が求まります。解く手順は、(1) 分ける、(2) 両辺を積分する、(3) 初期条件（ここでは $t = 0$ で $v = 0$）で $K$ を決める、(4) $v$ について解く、の4つです。

## $bv$ の場合を解く

$k = b/m$ とおくと、$\dfrac{dv}{dt} = g - k v$ です（$k$ の単位は $\mathrm{1/s}$）。

(1) 分けます。$\dfrac{dv}{g - k v} = dt$

(2) 両辺を積分します。左辺は、$u = g - kv$ とおくと $\dfrac{du}{dv} = -k$、つまり $dv = -\dfrac{1}{k}\,du$ なので、

$$\int \frac{dv}{g - kv} = -\frac{1}{k}\int \frac{du}{u} = -\frac{1}{k}\ln|g - kv|$$

です（$1/u$ の積分が $\ln|u|$ になることを使います）。よって

$$-\frac{1}{k}\ln|g - kv| = t + K$$

(3) 初期条件で $K$ を決めます。$t = 0$、$v = 0$ を入れると、$K = -\dfrac{1}{k}\ln g$ です。

(4) $v$ について解きます。$g - kv > 0$ の間（$v$ が終端速度より小さい間）は、絶対値を外せます。両辺に $-k$ を掛けて $K$ を入れると

$$\ln(g - kv) = -kt + \ln g \quad\Longrightarrow\quad \ln\frac{g - kv}{g} = -kt$$

$\ln$ を外すと（$\ln X = Y$ なら $X = e^Y$）、$\dfrac{g - kv}{g} = e^{-kt}$ です。これを $v$ について解くと

$$v = \frac{g}{k}\left(1 - e^{-kt}\right)$$

$g/k = mg/b$ は、さきほど力のつりあいから出した終端速度 $v_t$ です。$\tau = 1/k = m/b$ とおくと、

$$v(t) = v_t\left(1 - e^{-t/\tau}\right)$$

となります。つりあいで出した $v_t$ が、解の $t \to \infty$ の値として現れました。

$\tau$ を**時定数**といいます。単位は $\mathrm{kg \,/\, (kg/s)} = \mathrm{s}$ で、「終端速度に近づく速さの目安」になる時間です。$t = \tau$ のとき $v = v_t(1 - e^{-1}) \approx 0.63\,v_t$、$t = 3\tau$ で約 $0.95\,v_t$、$t = 5\tau$ で約 $0.993\,v_t$ です。$\tau$ が小さい（質量が小さく、抵抗が大きい）ほど、すぐに終端速度になります。

SymPy で、積分と解を確かめます。

```python
import sympy as sp

t, k, gs = sp.symbols("t k g", positive=True)
v = sp.symbols("v", positive=True)

# (2) の積分：左辺 1/(g - k v) を v で積分
print("積分:", sp.integrate(1 / (gs - k * v), v))

# 解 v(t) = (g/k)(1 - e^{-k t}) が、式 dv/dt = g - k v と初期条件を満たすか
v_sol = gs / k * (1 - sp.exp(-k * t))
print("dv/dt - (g - k v) =", sp.simplify(sp.diff(v_sol, t) - (gs - k * v_sol)))   # 0 なら解になっている
print("v(0) =", v_sol.subs(t, 0))
```

SymPy は積分を $-\ln(kv - g)/k$ と、$\ln$ の中身の符号が逆の形で出しますが、絶対値を付ければ手計算の $-\ln|g - kv|/k$ と同じです（積分定数は SymPy では省かれます）。解を式に入れると $0$ になり、$v(0) = 0$ も満たします。

## $v_t$ に近づく様子

$bv$ の解は、$v/v_t = 1 - e^{-t/\tau}$ です。横軸を $t/\tau$ にとって、グラフにします。

```python
s = np.linspace(0.0, 6.0, 200)     # s = t / tau
plt.plot(s, 1.0 - np.exp(-s), label="$v / v_t = 1 - e^{-t/\\tau}$")
plt.axhline(1.0, color="gray", linestyle=":")
plt.axhline(0.63, color="gray", linestyle=":")
plt.xlabel("時間 t / τ（τ は時定数）")
plt.ylabel("速さ v / v_t（終端速度に対する割合）")
plt.legend()
plt.grid(True)
plt.show()
```

最初は直線的に（$v \approx g t$ で）増え、終端速度に近づくほど増え方が緩やかになります。$t = 0$ でのグラフの傾きは $1$ で、これは加速度 $g$ にあたります（縦軸を $v_t$、横軸を $\tau$ で割っているので、傾き $1$ は加速度 $v_t/\tau = g$ です）。

実際の例で、数を入れてみます。霧の水滴（半径 $10\ \mu\mathrm{m} = 1 \times 10^{-5}\ \mathrm{m}$）は小さく遅いので、$bv$ の形で、$b = 6\pi\eta r$（ストークスの式。$\eta = 1.8 \times 10^{-5}\ \mathrm{Pa\,s}$ は空気の粘性率）と書けることが知られています。この式は、小さく遅い球で、レイノルズ数 $\rho v L/\eta$ が $1$ より十分小さいときに、流れの方程式から導かれるものです。ここでは結果だけ使います。

```python
eta = 1.8e-5                       # 空気の粘性率 [Pa s]
r_fog = 1.0e-5                     # 水滴の半径 [m]
m_fog = 1000.0 * 4.0 / 3.0 * np.pi * r_fog**3   # 質量 [kg]
b_fog = 6.0 * np.pi * eta * r_fog               # 抵抗の係数 [kg/s]

vt_fog = m_fog * g / b_fog
tau_fog = m_fog / b_fog
print("終端速度:", round(vt_fog * 100, 2), "cm/s")
print("時定数 τ:", round(tau_fog * 1000, 2), "ms")
print("レイノルズ数:", rho * vt_fog * (2 * r_fog) / eta)   # 1 よりずっと小さいので bv でよい
```

終端速度は約 $1.2\ \mathrm{cm/s}$、時定数は約 $1.2\ \mathrm{ms}$ です。霧の水滴は、ほぼ一瞬で終端速度になって、ゆっくり沈んでいきます。レイノルズ数が $0.02$ 程度と $1$ よりずっと小さいので、$bv$ の形でよいことも確かめられました。

### やってみよう

水滴の半径を $10\ \mu\mathrm{m}$ から $20\ \mu\mathrm{m}$ にすると、終端速度は何倍になるでしょうか（質量が $r^3$、$b$ が $r$ に比例することから予想してから、コードで確かめましょう）。

## $cv^2$ の場合を解く

次は、速くて大きな物の場合です。運動方程式は

$$m\frac{dv}{dt} = m g - c v^2 \quad\Longrightarrow\quad \frac{dv}{dt} = g - \frac{c}{m}v^2 = g\left(1 - \frac{v^2}{v_t^2}\right)$$

です（$v_t^2 = mg/c$ を使いました）。これも $dv/dt = f(v)$ の形なので、変数分離ができます。

$$\int \frac{dv}{1 - v^2/v_t^2} = \int g\,dt = g t + K$$

左辺は、部分分数に分けると積分できます。$x = v/v_t$ とおくと $dv = v_t\,dx$ で、

$$\frac{1}{1 - x^2} = \frac{1}{2}\left(\frac{1}{1 + x} + \frac{1}{1 - x}\right)$$

と分けられます（右辺を通分すると左辺になります）。$0 \le x < 1$（$v$ が終端速度より小さい間）では

$$\int \frac{dv}{1 - v^2/v_t^2} = v_t\int \frac{dx}{1 - x^2} = \frac{v_t}{2}\left(\ln(1 + x) - \ln(1 - x)\right) = \frac{v_t}{2}\ln\frac{1 + x}{1 - x}$$

です。$t = 0$ で $v = 0$（$x = 0$）なので、左辺は $0$ になり、$K = 0$ です。両辺に $2/v_t$ を掛けて、$a = g t / v_t$ とおくと（この $a$ は加速度ではなく、単位のない数です）

$$\ln\frac{1 + x}{1 - x} = 2a \quad\Longrightarrow\quad \frac{1 + x}{1 - x} = e^{2a}$$

これを $x$ について解きます。$1 + x = e^{2a}(1 - x)$ から $x\,(e^{2a} + 1) = e^{2a} - 1$ なので、

$$x = \frac{e^{2a} - 1}{e^{2a} + 1} = \frac{e^{a} - e^{-a}}{e^{a} + e^{-a}}$$

です（最後は、分子と分母を $e^{a}$ で割りました）。この最後の形の関数を $\tanh$（ハイパボリック・タンジェント、双曲線正接）といいます。

$$\tanh a = \frac{e^a - e^{-a}}{e^a + e^{-a}}$$

$a = 0$ で $0$、$a$ が大きくなると $1$ に近づく関数です。$x = v/v_t$、$a = gt/v_t$ に戻すと

$$v(t) = v_t \tanh\!\left(\frac{g t}{v_t}\right)$$

です。$\tanh$ の逆関数（$\tanh a = x$ となる $a$ を出す関数）を $\mathrm{artanh}$ と書き、上の計算から $\mathrm{artanh}\,x = \dfrac{1}{2}\ln\dfrac{1 + x}{1 - x}$ です。NumPy では `np.tanh`、`np.arctanh` で計算できます。時間の目安は $v_t/g$（単位は $\mathrm{(m/s)/(m/s^2)} = \mathrm{s}$）で、$bv$ の場合の $\tau = m/b = v_t/g$ と同じ役割をします。

落ちた距離 $y$ は、速さ $v$ を時間で積分すると出ます。ここで使うのが、$\cosh a = \dfrac{e^a + e^{-a}}{2}$（ハイパボリック・コサイン、双曲線余弦）という関数です。これを微分すると $\dfrac{e^a - e^{-a}}{2}$ なので、$\ln\cosh a$ を微分すると、$\cosh a$ の微分を $\cosh a$ で割った $\tanh a$ になります。つまり、$\tanh a$ を積分すると $\ln\cosh a$ です。$a = gt/v_t$ なので $dt = (v_t/g)\,da$ で、$t = 0$ で $y = 0$ とすると（$\ln\cosh 0 = \ln 1 = 0$）

$$y(t) = \int_0^t v\,dt = \frac{v_t^2}{g}\ln\cosh\!\left(\frac{g t}{v_t}\right)$$

です。NumPy では `np.cosh` で計算できます。

SymPy で、積分の結果と、解が運動方程式を満たすことを確かめます。

```python
vt_s = sp.symbols("v_t", positive=True)

# 左辺の積分
print("積分:", sp.integrate(1 / (1 - v**2 / vt_s**2), v))

# 解が式 dv/dt = g (1 - v^2 / v_t^2) と初期条件を満たすか
v_tanh = vt_s * sp.tanh(gs * t / vt_s)
residual = sp.diff(v_tanh, t) - gs * (1 - v_tanh**2 / vt_s**2)
print("dv/dt - g(1 - v^2/v_t^2) =", sp.simplify(residual.rewrite(sp.exp)))
print("v(0) =", v_tanh.subs(t, 0))

# 落ちた距離の式も、微分すると v に戻るかを確かめる：y = (v_t^2 / g) ln cosh(g t / v_t)
y_tanh = vt_s**2 / gs * sp.log(sp.cosh(gs * t / vt_s))
print("dy/dt - v =", sp.simplify((sp.diff(y_tanh, t) - v_tanh).rewrite(sp.exp)))
```

積分は、整理すると $\dfrac{v_t}{2}\left(\ln(v + v_t) - \ln(v - v_t)\right)$ の形で出てきます。$\ln$ の中身の符号（絶対値）と定数の違いを除けば、手計算の $\dfrac{v_t}{2}\ln\dfrac{1 + x}{1 - x}$ と同じです。解を式に入れた結果は $0$ で、落ちた距離の式も確かめられました。

## `solve_ivp` と比べる

第6回「運動方程式をコンピュータで解く」の `solve_ivp` で数値的に解いて、式の解と比べます。スカイダイバー（$m = 70\ \mathrm{kg}$、$c$ は上で計算した値）が落ち始めてから $30\ \mathrm{s}$ の間の、速さと落ちた距離です。`fall_drag` のように、状態のほかにも値（ここでは `m` と `c`）を受け取る関数には、`args=(m_sky, c_sky)` の形で、その値を渡します。

```python
from scipy.integrate import solve_ivp

def fall_drag(t, state, m, c):
    """状態 state = [y, v]（y は落ちた距離、下向きが正）。cv^2 の抵抗"""
    y, v = state
    return [v, g - c / m * v**2]

vt = v_terminal(m_sky, c_sky)
t_eval = np.linspace(0.0, 30.0, 301)

sol = solve_ivp(fall_drag, (0.0, 30.0), [0.0, 0.0], args=(m_sky, c_sky), t_eval=t_eval, rtol=1e-8, atol=1e-10)
v_exact = vt * np.tanh(g * t_eval / vt)
y_exact = vt**2 / g * np.log(np.cosh(g * t_eval / vt))

print("速さの最大の差:", np.max(np.abs(sol.y[1] - v_exact)), "m/s")
print("距離の最大の差:", np.max(np.abs(sol.y[0] - y_exact)), "m")
```

差は、速さで $10^{-6}\ \mathrm{m/s}$ より小さく、距離で $10^{-5}\ \mathrm{m}$ より小さく、数値計算が式の解と一致しました。`rtol` を標準の `1e-3` にして、差がどう変わるかも見てみましょう（刻みや `rtol` を変えて確かめる習慣は、第6回「運動方程式をコンピュータで解く」と同じです）。

```python
for rtol in [1e-3, 1e-6, 1e-9]:
    s2 = solve_ivp(fall_drag, (0.0, 30.0), [0.0, 0.0], args=(m_sky, c_sky), t_eval=t_eval, rtol=rtol, atol=1e-12)
    print("rtol =", rtol, "→ 速さの最大の差:", f"{np.max(np.abs(s2.y[1] - v_exact)):.2e}", "m/s")
```

`rtol` を小さくするほど差は小さくなります。

最後に、速さと落ちた距離を、抵抗がないとき（$v = g t$）と並べてグラフにします。

```python
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

axes[0].plot(t_eval, v_exact, label="空気の抵抗あり（$v_t \\tanh(g t / v_t)$）")
axes[0].plot(t_eval, g * t_eval, "--", label="空気の抵抗なし（$g t$）")
axes[0].plot(t_eval, sol.y[1], ":", color="black", label="solve_ivp")
axes[0].axhline(vt, color="gray", linestyle=":")
axes[0].set_ylim(0.0, 100.0)
axes[0].set_xlabel("時間 t [s]")
axes[0].set_ylabel("速さ v [m/s]")
axes[0].legend()
axes[0].grid(True)

axes[1].plot(t_eval, y_exact, label="空気の抵抗あり")
axes[1].plot(t_eval, 0.5 * g * t_eval**2, "--", label="空気の抵抗なし")
axes[1].set_ylim(0.0, 1600.0)
axes[1].set_xlabel("時間 t [s]")
axes[1].set_ylabel("落ちた距離 y [m]")
axes[1].legend()
axes[1].grid(True)
plt.tight_layout()
plt.show()

print("10 s 後の速さ:", round(vt * np.tanh(g * 10 / vt), 1), "m/s（抵抗なしなら", round(g * 10, 1), "m/s）")
print("10 s で落ちた距離:", round(vt**2 / g * np.log(np.cosh(g * 10 / vt)), 1), "m（抵抗なしなら", round(0.5 * g * 100, 1), "m）")
```

$10\ \mathrm{s}$ 後の速さは約 $53.6\ \mathrm{m/s}$ で、終端速度の約 $94\%$ です。抵抗なしなら $98\ \mathrm{m/s}$ ですから、空気の抵抗がいかに大きいかが分かります。落ちる距離も、$10\ \mathrm{s}$ で約 $350\ \mathrm{m}$（抵抗なしなら $490\ \mathrm{m}$）です。終端速度に近づいたあとは、速さが一定なので、距離は時間に比例して増えます。

2つの形の近づき方を、時間の目安で割って重ねてみましょう。$bv$ の $1 - e^{-s}$ と、$cv^2$ の $\tanh s$（$s = t \big/ (v_t/g)$）です。

```python
s = np.linspace(0.0, 5.0, 200)
plt.plot(s, 1.0 - np.exp(-s), label="$bv$：$1 - e^{-s}$")
plt.plot(s, np.tanh(s), label="$cv^2$：$\\tanh s$")
plt.plot(s, s, "--", color="gray", label="抵抗なし：$s$（$v = g t$）")
plt.ylim(0.0, 1.2)
plt.xlabel("時間 s = t / (v_t / g)")
plt.ylabel("速さ v / v_t")
plt.legend()
plt.grid(True)
plt.show()
```

どちらも、最初は同じ傾き（加速度 $g$）で立ち上がり、終端速度に近づきます。$\tanh$ のほうが、少し速く近づきます。同じ終端速度で比べると、途中の速さ（$v/v_t < 1$）では $cv^2$ の抵抗のほうが $bv$ の抵抗より小さい（$(v/v_t)^2 < v/v_t$）ので、そのぶん、同じ速さのときの加速度が大きいからです。

### やってみよう

スカイダイバーの $c$ を、パラシュートを開いたとき（$A = 25\ \mathrm{m^2}$ 程度）の値に変えて、同じ計算をしてみましょう。終端速度と、そこに近づくまでの時間は、どう変わるでしょうか（$C$ は $1.5$ ほどとします。ほんとうは、開く途中で $c$ が急に変わる様子も入れる必要がありますが、ここでは、最初から開いているものとして計算します）。

## 実例：どれくらい落ちると、ほぼ終端速度になるのか

スカイダイバーが、終端速度の $95\%$ に達するまでの時間と、そのときまでに落ちた距離を、式から出します。$\tanh(s) = 0.95$ となる $s$ は $\mathrm{artanh}(0.95)$ です。

```python
s95 = np.arctanh(0.95)
t95 = vt / g * s95
y95 = vt**2 / g * np.log(np.cosh(s95))
print("v_t の 95% に達する時間:", round(t95, 1), "s")
print("そこまでに落ちた距離:", round(y95), "m")
```

約 $10.7\ \mathrm{s}$、約 $390\ \mathrm{m}$ です。高度 $4000\ \mathrm{m}$ ほどから飛べば、ほとんどの間は終端速度で落ちていることになります。

## 例題

前の2つは値やコードを少し変えるだけの問題、後ろの2つは自分で考えて書くものです。まず自分で考えてから、一番下の解答を見てください。

### 問1

質量 $80\ \mathrm{kg}$ の人が、パラシュートを開いて落ちています。断面積 $A = 25\ \mathrm{m^2}$、$C = 1.5$、空気の密度 $1.2\ \mathrm{kg/m^3}$ として、終端速度を求めましょう（単位は $\mathrm{m/s}$ と $\mathrm{km/h}$）。上で作った関数 `drag_c` と `v_terminal` を使ってかまいません。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：

```text
答えは言わずに、ヒントを1つだけください。
空気の抵抗が重力とつりあうときの終端速度の式は、どんな方程式を v について解いたものですか。
```

### 問2

霧の水滴（質量 $m = 4.2 \times 10^{-12}\ \mathrm{kg}$、$b = 3.4 \times 10^{-9}\ \mathrm{kg/s}$）について、時定数 $\tau = m/b$ と、終端速度の $99\%$ に達する時間を求めましょう。$v = v_t(1 - e^{-t/\tau})$ が $0.99\,v_t$ になる $t$ は、$e^{-t/\tau} = 0.01$ から出します。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：

```text
答えは言わずに、ヒントを1つだけください。
e^(-x) = 0.01 を x について解くには、両辺の対数をとって、どう整理しますか。別の数値の例で見せてください。
```

### 問3

野球のボール（$m = 0.145\ \mathrm{kg}$、$c = 1 \times 10^{-3}\ \mathrm{kg/m}$）を、高いビルの屋上から静かに落とします。$t = 2.0\ \mathrm{s}$ 後の速さと落ちた距離を、(a) 式 $v = v_t\tanh(gt/v_t)$、$y = (v_t^2/g)\ln\cosh(gt/v_t)$ と、(b) `solve_ivp` で求めて、比べましょう。また、空気の抵抗がないときの値とも比べましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：

```text
答えは言わずに、ヒントを1つだけください。
scipy.integrate.solve_ivp で、位置と速度の2つの変数を持つ微分方程式を解くとき、
関数が返すリストには何を、どの順番で入れますか。別の簡単な例で見せてください。
```

### 問4

同じボールを、真下に $v_0 = 60\ \mathrm{m/s}$（終端速度より大きい速さ。手では投げられない速さですが、考えるための問題です）で打ち出したとき、速さは時間とともにどう変わるでしょうか。`solve_ivp` で $0$ から $5\ \mathrm{s}$ まで計算して、グラフにしましょう。$\tanh$ の解は、初速度が $0$ のときの解なので、そのままでは使えません。予想（増える？減る？）を先に立ててから、確かめましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：

```text
答えは言わずに、ヒントを1つだけください。
dv/dt = g - (c/m) v^2 で、v が終端速度より大きいとき、dv/dt の符号は正と負のどちらですか。
そう考える理由も教えてください。
```

## この回のポイント

- 空気の抵抗は、小さく遅い物では $bv$、大きく速い物では $cv^2$ と近似できる（どちらも近似で、どちらが効くかは大きさと速さで決まる）。抵抗が重力とつりあって加速度が $0$ になる速さが終端速度で、$cv^2$ なら $v_t = \sqrt{mg/c}$、$bv$ なら $v_t = mg/b$
- $dv/dt = f(v)$ の形は、変数分離（$dv/f(v) = dt$ にして両辺を積分）で解ける。$bv$ の解は $v = v_t(1 - e^{-t/\tau})$（時定数 $\tau = m/b$）、$cv^2$ の解は $v = v_t\tanh(gt/v_t)$
- 解は、SymPy で式に入れて $0$ になることを確かめ、`solve_ivp` の結果と比べて確かめる。初速度が終端速度より大きいときは、速さは減って終端速度に近づく

## 解答

### 問1の解答

```python
m_p = 80.0
c_p = drag_c(1.5, 25.0)
vt_p = v_terminal(m_p, c_p)
print("c =", round(c_p, 2), "kg/m")
print("終端速度:", round(vt_p, 2), "m/s（時速", round(vt_p * 3.6, 1), "km）")
```

$c = 0.5 \times 1.5 \times 1.2 \times 25 = 22.5\ \mathrm{kg/m}$ で、$v_t = \sqrt{80 \times 9.8 / 22.5} \approx 5.9\ \mathrm{m/s}$（時速約 $21\ \mathrm{km}$）です。パラシュートを開かない場合（約 $57\ \mathrm{m/s}$）の約 $1/10$ で、走って着地するくらいの速さになります（実際の着地には、まだかなりの衝撃があります）。

### 問2の解答

```python
m_f = 4.2e-12
b_f = 3.4e-9
tau_f = m_f / b_f
t99 = tau_f * np.log(100.0)    # exp(-t/tau) = 0.01 から t = tau ln 100
print("τ =", round(tau_f * 1000, 3), "ms")
print("99% に達する時間:", round(t99 * 1000, 2), "ms")
```

$\tau = m/b \approx 1.2 \times 10^{-3}\ \mathrm{s}$（約 $1.2\ \mathrm{ms}$）、$t = \tau\ln 100 \approx 4.6\,\tau \approx 5.7\ \mathrm{ms}$ です。単位は、$\mathrm{kg}/(\mathrm{kg/s}) = \mathrm{s}$ で、時間になっています。

### 問3の解答

```python
m_b, c_b = 0.145, 1.0e-3
vt_b = v_terminal(m_b, c_b)
T = 2.0

v_a = vt_b * np.tanh(g * T / vt_b)
y_a = vt_b**2 / g * np.log(np.cosh(g * T / vt_b))

sol_b = solve_ivp(fall_drag, (0.0, T), [0.0, 0.0], args=(m_b, c_b), t_eval=[T], rtol=1e-9, atol=1e-12)

print("式        : v =", round(v_a, 3), "m/s、y =", round(y_a, 3), "m")
print("solve_ivp : v =", round(sol_b.y[1, -1], 3), "m/s、y =", round(sol_b.y[0, -1], 3), "m")
print("抵抗なし  : v =", round(g * T, 3), "m/s、y =", round(0.5 * g * T**2, 3), "m")
```

式と `solve_ivp` は一致して、$v \approx 18.0\ \mathrm{m/s}$、$y \approx 18.8\ \mathrm{m}$ です。抵抗なしでは $19.6\ \mathrm{m/s}$、$19.6\ \mathrm{m}$ なので、$2\ \mathrm{s}$ では、抵抗の影響はまだ小さい（速さで約 $8\%$）ことが分かります。終端速度は約 $37.7\ \mathrm{m/s}$ なので、$2\ \mathrm{s}$ の時点ではまだ半分ほどです。

### 問4の解答

```python
T_end = np.linspace(0.0, 5.0, 101)
sol4 = solve_ivp(fall_drag, (0.0, 5.0), [0.0, 60.0], args=(m_b, c_b), t_eval=T_end, rtol=1e-9, atol=1e-12)

plt.plot(T_end, sol4.y[1], label="初速度 60 m/s")
plt.axhline(vt_b, color="gray", linestyle=":", label="終端速度")
plt.xlabel("時間 t [s]")
plt.ylabel("速さ v [m/s]")
plt.legend()
plt.grid(True)
plt.show()
print("5 s 後の速さ:", round(sol4.y[1, -1], 2), "m/s（終端速度", round(vt_b, 2), "m/s）")
```

速さは減って、終端速度に上から近づきます。$v > v_t$ のとき、抵抗 $cv^2$ が重力 $mg$ より大きいので、合力は上向きで、加速度は負になるからです（$dv/dt = g(1 - v^2/v_t^2) < 0$）。終端速度は「下から近づく」だけでなく、どちらから始めても近づく速さです。

次の回：第8回「ばねにつけたおもりの振動（単振動）」
