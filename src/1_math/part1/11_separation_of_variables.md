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

# 教材1「物理のための数学」第1部 第11回　1階の微分方程式を解く（変数分離）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/1_math/part1/11_separation_of_variables.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

**この回でできるようになること**

- $dy/dx=f(x)\,g(y)$ の形の微分方程式を、変数分離（$y$ の項を左辺、$x$ の項を右辺に集めて、両辺を積分する）で解き、積分定数を初期条件から決められる。出た答えは、微分して元の式に戻るかで確かめられる
- 崩壊・冷却・空気抵抗のある落下（抵抗が速さに比例する場合と、速さの2乗に比例する場合）・RC 回路の充電を、変数分離で解き、終端速度と時定数（「約 63% まで近づくのにかかる時間」の目安）を式から読める
- $g(y)=0$ になる所（変わらない解）が、割り算で失われることを説明できる。式の解を SymPy の `dsolve` と `scipy.integrate.solve_ivp` の数値解と照らして確かめられる

**先に済ませておく回**：第9回「微分方程式とは（変わり方の決まりから先を求める）」、第5回「三角関数・指数関数・対数関数の微分と積分」（$\int \frac{1}{x}\,dx=\ln|x|$ を使います）。第4回「積分の復習：少しずつ足し合わせる」の置換積分も、考え方を使います

```python
!pip install matplotlib-fontja
```

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib_fontja
import sympy as sp
from scipy import constants
from scipy.integrate import solve_ivp

g = constants.g   # 重力加速度 9.80665 m/s^2（scipy.constants の値）
```

## 式で解く：第10回の数値解の答え合わせ

第10回「微分方程式をコンピュータで少しずつ解く（オイラー法）」では、傾きに沿って少しずつ進む方法で、微分方程式の答えを数値で求めました。冷めるコーヒーでは、刻み $h=1$ 分のオイラー法で $t=50$ 分の温度が約 $29.09$ ℃になり、式の答え（厳密解）の約 $29.5$ ℃と少しずれました。ただし、その「厳密解」の式は、第5回「三角関数・指数関数・対数関数の微分と積分」で答えを先に示し、第9回「微分方程式とは（変わり方の決まりから先を求める）」で微分方程式に入れて確かめたもので、**どうやってその式を見つけるのか**は、まだやっていません。

この回では、1階の微分方程式のうち、手で解けるもっとも大事な形、**変数分離形**の解き方を学びます。紙と鉛筆で答えの式が出せれば、物理で次のことが言えるようになります。

- 数値を変えたとき、答えがどう変わるか（たとえば、重いと終端速度はどうなるか）を、計算し直さずに式から読める
- 数値で解いた答えが合っているかを、式で確かめられる（第10回の「鵜呑みにしない」確かめの、いちばん強い形）

## 変数分離の手順：崩壊を例に

放射性の原子の数 $N$ は、第9回「微分方程式とは（変わり方の決まりから先を求める）」で見たように

$$
\frac{dN}{dt} = -\lambda N
$$

に従います（$\lambda$ は崩壊定数、単位 $1/\mathrm{s}$）。右辺は $N$ だけの式です。この式を解く手順は次のとおりです。

**手順1**：$N$ を含む項を左辺に、$t$ を含む項を右辺に集めます。$dN/dt$ を分数のように見て、両辺に $dt$ を掛け、$N$ で割ります。

$$
\frac{dN}{N} = -\lambda\,dt
$$

**手順2**：両辺を積分します。左辺は $N$ で、右辺は $t$ で積分します。第5回で見た $\int \frac{1}{x}dx=\ln|x|$ を使います。

$$
\int \frac{dN}{N} = \int(-\lambda)\,dt
\quad\Longrightarrow\quad
\ln|N| = -\lambda t + C
$$

**手順3**：$N$ について解きます。両辺を指数関数にすると $|N|=e^{C}e^{-\lambda t}$ です。右辺はいつも正なので、$N$ は $0$ になりません。$N$ は時間とともに切れ目なく変わるので、$0$ を通らずに正から負へ（負から正へ）移ることはできず、$N$ の符号はずっと同じです。正なら $N=e^{C}e^{-\lambda t}$、負なら $N=-e^{C}e^{-\lambda t}$ なので、$\pm e^{C}$ をまとめて新しい定数 $A$ とおくと

$$
N(t) = A\,e^{-\lambda t}
$$

が得られます。これが一般解（定数 $A$ が残った解）です。$A=\pm e^{C}$ なので、ここまでの計算では $A$ は $0$ 以外の値です。ただ、$A=0$ とした $N=0$（ずっと $0$）も、実は微分方程式を満たします。この解は手順1で $N$ で割ったときに見えなくなったもので、後の節「割ってはいけない所：定数の解」で調べます。$A$ は、第9回の「一般解と初期条件」のとおり、初期条件で決まります。$t=0$ で $N=N_0$ なら $A=N_0$ で、$N(t)=N_0e^{-\lambda t}$ です。

### 「分数のように扱う」ことについて

手順1で、$dN/dt$ を分数のように扱って $dt$ を掛けたり移したりしました。これは、第4回「積分の復習：少しずつ足し合わせる」の置換積分（$du/dx$ を分数のように扱って $dx=du/2$ と書いた）と同じで、**計算のための約束**です。微分の記号 $dN/dt$ は、本当は「1つの記号」であって、分数ではないからです。

それでも、この約束で正しい答えが出ることは、連鎖律から言えます。一般に、$\dfrac{dy}{dx}=f(x)\,g(y)$ の両辺を $g(y)$ で割ると $\dfrac{1}{g(y)}\dfrac{dy}{dx}=f(x)$ です。$G(y)$ を $1/g(y)$ の不定積分（$G'(y)=1/g(y)$）とすると、左辺は連鎖律で $\dfrac{d}{dx}G(y(x))=G'(y)\dfrac{dy}{dx}$ になっています。つまり

$$
\frac{d}{dx}G\bigl(y(x)\bigr) = f(x)
\quad\Longrightarrow\quad
G\bigl(y(x)\bigr)=\int f(x)\,dx + C
$$

です。手順の「両辺に $dx$ を掛けて積分」は、これを短く書いたものでした。$g(y)\neq0$ の所では安心して使えます（$g(y)=0$ の所は、後の節「割ってはいけない所：定数の解」で見ます）。それでも気になるときは、**出た答えを元の式に入れて確かめれば**よいので、SymPy で確かめましょう。

```python
t = sp.symbols("t", positive=True)
lam, N0 = sp.symbols("lambda N0", positive=True)

N_expr = N0 * sp.exp(-lam * t)   # 変数分離で出した答え

# 左辺 - 右辺 を計算する（0 になれば、微分方程式の解）
print("微分方程式に入れた残り：", sp.simplify(N_expr.diff(t) - (-lam * N_expr)))
print("t = 0 での値：", N_expr.subs(t, 0))
```

「残り」が $0$、$t=0$ の値が $N_0$ なので、微分方程式と初期条件の両方を満たしています。

数を入れて、大きさを見ましょう。$\lambda=0.1\ \mathrm{s^{-1}}$ なら、$N$ が半分になる時間（半減期）は $T_{1/2}=\ln 2/\lambda$（$N_0e^{-\lambda T}=N_0/2$ から）で

```python
lam_val = 0.1          # 崩壊定数 [1/s]
n0_val = 1000          # はじめの個数
print(f"半減期 ln2/λ = {np.log(2) / lam_val:.2f} s")
print(f"10 s 後の個数 = {n0_val * np.exp(-lam_val * 10):.1f} 個")
```

約 $6.93\ \mathrm{s}$ です。$10\ \mathrm{s}=1/\lambda$ 後には $N_0/e\approx368$ 個になります。この $1/\lambda$ を、崩壊の**時定数**といいます。「$e^{-1}\approx0.368$ 倍に減るまでの時間」です。

### やってみよう

- `lam_val` を $0.2$ にして、半減期と $10\ \mathrm{s}$ 後の個数を調べましょう。崩壊定数が2倍になると、半減期は何倍になりますか
- 上の手順1〜3を、$\lambda$ の符号を逆にした $dN/dt=+\lambda N$（細菌が増えていく場合）でやり直すと、どんな式になるでしょうか。$N$ はどうなっていくでしょうか

## 積分定数と初期条件

変数分離は、「$y$ の積分」と「$x$ の積分」の2回の積分をしますが、それぞれ定数が出るはずです。定数を2つ書かず、**片側に1つ**（$C$）書けば足ります。2つの定数の差が1つの定数になるだけだからです。

定数 $C$（または $A$）は、**初期条件**で決めます。上の崩壊では $N(0)=N_0$ から $A=N_0$ でした。初期条件が違えば、曲線も違います。同じ微分方程式の解を、$A$ を変えて何本か描いてみましょう。

```python
lam_val = 0.1
t_arr = np.linspace(0, 30, 200)

fig, ax = plt.subplots()
for a in [250, 500, 1000, 1500]:
    ax.plot(t_arr, a * np.exp(-lam_val * t_arr), label=f"N(0) = {a} 個")
ax.set_xlabel("時刻 t [s]")
ax.set_ylabel("原子の数 N [個]")
ax.legend()
plt.show()
```

どの曲線も同じ時定数 $1/\lambda=10\ \mathrm{s}$ で減り、$10\ \mathrm{s}$ ごとに約 $0.368$ 倍になります。出発点が違うだけで、「減り方の形」は同じです。微分方程式が「変わり方の決まり」で、初期条件が「どこから出発するか」だった、第9回の見方のとおりです。

## 例：冷めるコーヒー

第5回と第9回で出てきた、冷めるコーヒーの式

$$
\frac{dT}{dt} = -\frac{T-T_a}{\tau}
$$

を、変数分離で解きます（$T_a$：室温、$\tau$：時定数、$T$：コーヒーの温度）。右辺は $T$ だけの式なので、変数分離できます。$T-T_a$ で割って

$$
\frac{dT}{T-T_a} = -\frac{dt}{\tau}
$$

両辺を積分します。$T_a$ は定数なので、$d(T-T_a)=dT$ です（$u=T-T_a$ とおく置換と同じです）。

$$
\ln|T-T_a| = -\frac{t}{\tau} + C
\quad\Longrightarrow\quad
T - T_a = A\,e^{-t/\tau}
$$

$t=0$ で $T=T_0$ なら $A=T_0-T_a$ で

$$
T(t) = T_a + (T_0-T_a)\,e^{-t/\tau}
$$

です。第5回で最初に示した式が、こうして導かれました。$t\to\infty$ で $T\to T_a$（室温）に近づく、温度差が $\tau$ ごとに $e^{-1}$ 倍になる、という、冷却の性質がすべて読めます。

式を、第10回「微分方程式をコンピュータで少しずつ解く（オイラー法）」の数値解と比べます。ここでは `solve_ivp` で解き、式と重ねます。

```python
T_a, tau, T0 = 20.0, 25.0, 90.0   # 室温 [℃]、時定数 [分]、はじめの温度 [℃]

def cooling_exact(t):
    """変数分離で出した解"""
    return T_a + (T0 - T_a) * np.exp(-t / tau)

sol_cool = solve_ivp(lambda t, y: -(y - T_a) / tau, (0, 50), [T0],
                     rtol=1e-9, atol=1e-12, dense_output=True)

print(f"50 分後（式）：{cooling_exact(50):.3f} ℃")
print(f"50 分後（solve_ivp）：{sol_cool.y[0, -1]:.3f} ℃")
t_check = np.linspace(0, 50, 100)
print(f"式と solve_ivp の最大の差：{np.abs(cooling_exact(t_check) - sol_cool.sol(t_check)[0]).max():.2e} ℃")
print(f"50 ℃になる時刻（式）：{tau * np.log((T0 - T_a) / (50 - T_a)):.2f} 分")
```

50 分後は $29.5$ ℃で、`solve_ivp` と式の差は $10^{-7}$ ℃以下です。第10回のオイラー法（$h=1$ 分で約 $29.09$ ℃）より、はるかによく合っています。また、式を使えば、$T=50$ ℃になる時刻が、方程式 $T_a+(T_0-T_a)e^{-t/\tau}=50$ を $t$ について解いて $t=\tau\ln\dfrac{T_0-T_a}{50-T_a}\approx21.18$ 分と、計算し直さずに出せます。

## 例：空気抵抗が速さに比例する落下

次は、力学で何度も出てくる例です。質量 $m$ の物体を、重力 $mg$ と、速さに比例する空気抵抗（または液体の粘り気による抵抗）$kv$ だけを受けて落とします（浮力は考えません）。下向きを正とし、速さを $v$ とすると、運動方程式は $m\,dv/dt=mg-kv$ なので

$$
\frac{dv}{dt} = g - \frac{k}{m}\,v
$$

です。$k$ の単位は $\mathrm{kg/s}$、$k/m$ は $1/\mathrm{s}$ です。$\gamma=k/m$ とおきます。「速さに比例する抵抗」が良い近似になるのは、**小さくて遅い物体**（たとえば、水あめの中を落ちる小さなビーズ）です。空気中を普通の速さで動く、ボールや人間は、次の節の「2乗に比例」のほうが近くなります。

右辺は $v$ だけの式なので、変数分離できます。$g-\gamma v$ で割って

$$
\frac{dv}{g-\gamma v} = dt
$$

左辺の積分は、$u=g-\gamma v$ とおくと $du=-\gamma\,dv$ なので

$$
\int\frac{dv}{g-\gamma v} = -\frac{1}{\gamma}\ln|g-\gamma v|
$$

です。よって $-\dfrac{1}{\gamma}\ln|g-\gamma v| = t + C$ で、$g-\gamma v=A\,e^{-\gamma t}$ となります。$t=0$ で $v=0$（静かに放す）なら $A=g$ なので

$$
v(t) = \frac{g}{\gamma}\left(1-e^{-\gamma t}\right)
$$

です。ここから、次のことが読めます。

- **終端速度**：$t\to\infty$ で $e^{-\gamma t}\to0$ なので、$v\to g/\gamma=mg/k$ です。この速さに近づくと、重力と抵抗が等しくなり（$mg=kv$）、加速が止まります。これを**終端速度** $v_t$ といいます。重い物ほど（$m$ が大きいほど）終端速度は大きくなります
- **時定数**：$v=v_t(1-e^{-t/\tau})$ と書き直すと、$\tau=1/\gamma=m/k$ です。$t=\tau$ で終端速度の $1-e^{-1}\approx63.2\%$、$t=3\tau$ で約 $95\%$ に達します
- **はじめの動き**：$t$ が小さいとき、$e^{-\gamma t}\approx1-\gamma t$（第6回「近くを直線や放物線で近づける（テイラー展開）」の1次の近似）なので、$v\approx gt$ です。空気抵抗がまだ効かない、自由落下と同じです

単位は、$g/\gamma$ が $(\mathrm{m/s^2})/(1/\mathrm{s})=\mathrm{m/s}$ で、速さの単位と合っています。数を入れて確かめます。$\gamma=0.5\ \mathrm{s^{-1}}$ とします（解の形を見るための仮の値で、特定の物体を測った値ではありません）。

```python
gamma = 0.5                       # k/m [1/s]（例）
v_t_lin = g / gamma               # 終端速度 [m/s]
tau_lin = 1 / gamma               # 時定数 [s]
print(f"終端速度 {v_t_lin:.2f} m/s、時定数 {tau_lin:.1f} s")

def v_linear(t):
    return v_t_lin * (1 - np.exp(-gamma * t))

for n in [1, 3]:
    print(f"t = {n}τ = {n * tau_lin:.0f} s：v = {v_linear(n * tau_lin):.2f} m/s（終端速度の {100 * v_linear(n * tau_lin) / v_t_lin:.1f} %）")

sol_lin = solve_ivp(lambda t, v: g - gamma * v, (0, 10), [0.0],
                    rtol=1e-9, atol=1e-12, dense_output=True)
t_check = np.linspace(0, 10, 100)
print(f"式と solve_ivp の最大の差：{np.abs(v_linear(t_check) - sol_lin.sol(t_check)[0]).max():.2e} m/s")
```

時定数 $2\ \mathrm{s}$ で終端速度 $19.6\ \mathrm{m/s}$ の約 $63\%$（$12.4\ \mathrm{m/s}$）、$6\ \mathrm{s}$ で約 $95\%$（$18.6\ \mathrm{m/s}$）です。差は $10^{-8}\ \mathrm{m/s}$ 以下で、式と数値解が合っています。

### やってみよう

- `gamma` を $1.0$（$m$ が半分、または $k$ が2倍）にすると、終端速度と時定数はそれぞれ何倍になるでしょうか。式から予想してから、動かして確かめましょう
- 終端速度の $99\%$ に達する時刻を、式（$e^{-\gamma t}=0.01$ から）で求めてみましょう

## 例：空気抵抗が速さの2乗に比例する落下

空気中を、ボールや人が普通の速さで落ちるときの空気抵抗は、速さの**2乗**に比例する、と考えるほうが近くなります（第10回の空気抵抗のあるボールと同じ）。質量あたりの抵抗を $\kappa v^2$ と書くと（$\kappa$ の単位は $1/\mathrm{m}$）、下向きの落下の運動方程式は

$$
\frac{dv}{dt} = g - \kappa\,v^2
$$

です。右辺は $v$ だけの式なので、やはり変数分離できます。まず、右辺が $0$ になる速さが終端速度です。$g=\kappa v_t^2$ から $v_t=\sqrt{g/\kappa}$ で、右辺は $\kappa(v_t^2-v^2)$ と書けます。

$$
\frac{dv}{\kappa\,(v_t^2-v^2)} = dt
$$

左辺の積分は、部分分数（分数を、分母が1次式の分数の和に分ける）を使います。

$$
\frac{1}{v_t^2-v^2} = \frac{1}{2v_t}\left(\frac{1}{v_t-v}+\frac{1}{v_t+v}\right)
$$

右辺を通分すると $\dfrac{1}{2v_t}\cdot\dfrac{2v_t}{v_t^2-v^2}$ で、左辺に戻ることが確かめられます。$\int\frac{dv}{v_t-v}=-\ln|v_t-v|$、$\int\frac{dv}{v_t+v}=\ln|v_t+v|$ なので、$0\le v<v_t$ の範囲では

$$
\frac{1}{2\kappa v_t}\ln\frac{v_t+v}{v_t-v} = t + C
$$

です。$t=0$ で $v=0$ なら、左辺は $\ln 1=0$ なので $C=0$ です。$\kappa v_t=\sqrt{g\kappa}$ に注意して指数関数にすると

$$
\frac{v_t+v}{v_t-v} = e^{2\sqrt{g\kappa}\,t}
$$

となります。両辺に $v_t-v$ を掛けて、$v$ の項を左辺に集めると $v\left(e^{2\sqrt{g\kappa}\,t}+1\right)=v_t\left(e^{2\sqrt{g\kappa}\,t}-1\right)$ なので

$$
v(t) = v_t\,\frac{e^{2\sqrt{g\kappa}\,t}-1}{e^{2\sqrt{g\kappa}\,t}+1} = v_t\tanh\!\left(\frac{t}{\tau}\right),\qquad \tau=\frac{1}{\sqrt{g\kappa}}=\frac{v_t}{g}
$$

です。ここで $\tanh$ は**双曲線正接**（ハイパボリック・タンジェント）と呼ばれる関数で、指数関数の組み合わせで

$$
\tanh x=\frac{e^{x}-e^{-x}}{e^{x}+e^{-x}}
$$

と決まっています（上の $v(t)$ の分数の分母と分子に $e^{-x}$ を掛けると、$x=t/\tau=\sqrt{g\kappa}\,t$ として、この形になります）。性質は、$\tanh0=0$、$x$ が大きいと $1$ に近づく、$x$ が小さいと $\tanh x\approx x$、微分が $(\tanh x)'=1-\tanh^2x$ です。$\sinh x=(e^x-e^{-x})/2$、$\cosh x=(e^x+e^{-x})/2$ とすると $\tanh x=\sinh x/\cosh x$ で、三角関数 $\tan=\sin/\cos$ の仲間です（円でなく双曲線に対応するので、この名前が付いています）。

答えが合っているかを、微分して確かめます。$v=v_t\tanh(t/\tau)$ を微分すると $v'=\dfrac{v_t}{\tau}(1-\tanh^2)=g\left(1-\dfrac{v^2}{v_t^2}\right)$ です（$v_t/\tau=g$）。$g/v_t^2=\kappa$ なので、これは $g-\kappa v^2$ になり、微分方程式を満たしています。SymPy でも確かめます。

```python
kappa, g_pos = sp.symbols("kappa g", positive=True)   # 記号の κ と g（上の数値の g と区別する）
v_t_sym = sp.sqrt(g_pos / kappa)
tau_sym = 1 / sp.sqrt(g_pos * kappa)
v_expr = v_t_sym * sp.tanh(t / tau_sym)
print("微分方程式に入れた残り：", sp.simplify(v_expr.diff(t) - (g_pos - kappa * v_expr**2)))
print("t = 0 での値：", v_expr.subs(t, 0))
```

2つとも確かめられました。次は、実際のボールで数を見ます。第10回と同じ野球ボール（$\kappa=\rho C_dA/(2m)\approx0.0071\ \mathrm{1/m}$）が、高い所から落ちるとします。

```python
rho, c_d, mass = 1.2, 0.4, 0.145
area = np.pi * (0.074 / 2)**2
kappa_val = rho * c_d * area / (2 * mass)   # [1/m]（第10回と同じ、おおよその値）
v_t_quad = np.sqrt(g / kappa_val)           # 終端速度 [m/s]
tau_quad = v_t_quad / g                     # 時定数 [s]
print(f"κ = {kappa_val:.4f} 1/m、終端速度 {v_t_quad:.1f} m/s（時速 {v_t_quad * 3.6:.0f} km）、時定数 {tau_quad:.2f} s")

def v_quadratic(t):
    return v_t_quad * np.tanh(t / tau_quad)

sol_quad = solve_ivp(lambda t, v: g - kappa_val * v**2, (0, 12), [0.0],
                     rtol=1e-10, atol=1e-12, dense_output=True)
t_check = np.linspace(0, 12, 100)
print(f"式と solve_ivp の最大の差：{np.abs(v_quadratic(t_check) - sol_quad.sol(t_check)[0]).max():.2e} m/s")

t_arr = np.linspace(0, 12, 300)
fig, ax = plt.subplots()
ax.plot(t_arr, v_quadratic(t_arr), label="2乗に比例する抵抗（式）")
ax.plot(t_arr, g * t_arr, "--", label="空気抵抗なし v = g t")
ax.axhline(v_t_quad, color="gray", linestyle=":", label=f"終端速度 {v_t_quad:.1f} m/s")
ax.set_ylim(0, 60)
ax.set_xlabel("時刻 t [s]")
ax.set_ylabel("落下する速さ v [m/s]")
ax.legend()
plt.show()

print(f"10 s 後の速さ：{v_quadratic(10.0):.2f} m/s（終端速度の {100 * v_quadratic(10.0) / v_t_quad:.1f} %）")
print(f"10 s 間に落ちた距離：{v_t_quad**2 / g * np.log(np.cosh(10.0 / tau_quad)):.0f} m（空気抵抗なし：{g * 10**2 / 2:.0f} m）")
```

終端速度は約 $37\ \mathrm{m/s}$（時速約 $134\ \mathrm{km}$）で（第10回の問では $\kappa$ を $0.0071$ に丸めて計算したので、約 $37.2\ \mathrm{m/s}$ でした）、時定数は約 $3.8\ \mathrm{s}$ です。最初は $v\approx gt$ で空気抵抗なしの自由落下に沿い、$\tau$ の数倍を過ぎると、終端速度に張り付きます。$10\ \mathrm{s}$ 後には終端速度の $99\%$ です。落ちた距離は、速さを時間で積分したもの（$\int\tanh(t/\tau)\,dt=\tau\ln\cosh(t/\tau)$、微分すると $\tanh$ に戻ります）で、約 $275\ \mathrm{m}$ です。空気抵抗なしなら $490\ \mathrm{m}$ なので、6割足らずです。（人が手足を広げて腹を下にして落ちるスカイダイビングの終端速度は、時速 $200\ \mathrm{km}$ 前後（秒速 $50\ \mathrm{m}$ あまり）とよく言われ、野球ボールより速くなります。頭を下にした姿勢では、もっと速くなります。物の形・大きさ・質量で $\kappa$ が変わるので、終端速度も物ごとに違います。）

2つの抵抗を比べると、速さに比例する抵抗の落下では**指数関数**で終端速度に近づき、速さの2乗に比例する抵抗では**$\tanh$**で近づきます。どちらも、時間のたつにつれて「ほぼ一定」に落ち着く、似た形をしています。

### やってみよう

- `rho`（空気の密度）を $1.2$ から $1.0$ にする（高い山の上）と、終端速度は大きくなるでしょうか、小さくなるでしょうか。式 $v_t=\sqrt{g/\kappa}$ と $\kappa=\rho C_dA/(2m)$ から予想して、確かめましょう
- 質量 `mass` を $0.145\ \mathrm{kg}$ から $0.29\ \mathrm{kg}$（2倍）にすると、終端速度は何倍になるでしょうか。ほかの値は変えません

## 例：RC 回路の充電

電気回路でも、同じ形の式が出ます。抵抗 $R$ とコンデンサー $C$ を直列につなぎ、電圧 $E$ の電池につなぎます（教材4「電磁気学」で詳しく学びます）。コンデンサーにたまった電荷を $q$、その両端の電圧を $V_C=q/C$ とすると、回路の式は $E=RI+V_C$、$I=dq/dt=C\,dV_C/dt$ なので

$$
\frac{dV_C}{dt} = \frac{E-V_C}{RC}
$$

です。右辺は $V_C$ だけの式で、形は冷却の式と同じです（$T\to V_C$、$T_a\to E$、$\tau\to RC$）。変数分離をすると

$$
\frac{dV_C}{E-V_C}=\frac{dt}{RC}
\quad\Longrightarrow\quad
-\ln|E-V_C|=\frac{t}{RC}+C'
$$

となり、$V_C(0)=0$ から

$$
V_C(t) = E\left(1-e^{-t/RC}\right)
$$

です。時定数は $RC$ で、単位は $\Omega\cdot\mathrm{F}=\mathrm{s}$ です。数を入れます。

```python
R, C, E = 10e3, 100e-6, 5.0     # 抵抗 [Ω]、容量 [F]、電池の電圧 [V]
tau_rc = R * C
print(f"時定数 RC = {tau_rc:.2f} s")
for n in [1, 3]:
    print(f"t = {n}τ：V_C = {E * (1 - np.exp(-n)):.2f} V（電池の {100 * (1 - np.exp(-n)):.1f} %）")
print(f"はじめの電流 E/R = {E / R * 1e3:.2f} mA")
```

$R=10\ \mathrm{k\Omega}$、$C=100\ \mathrm{\mu F}$ なら $RC=1\ \mathrm{s}$ で、$1\ \mathrm{s}$ 後に電池の電圧の約 $63\%$（$3.16\ \mathrm{V}$）、$3\ \mathrm{s}$ 後に約 $95\%$（$4.75\ \mathrm{V}$）まで充電されます。

ここまでの例のうち、速さの2乗に比例する抵抗の落下を除いた4つは、どれも $\dfrac{dy}{dt}=\dfrac{y_\infty-y}{\tau}$ という同じ形で、同じように「$y_\infty$（行き着く値）に、時定数 $\tau$ で指数関数的に近づく」と読めます。

| 現象 | $y$ | 行き着く値 $y_\infty$ | 時定数 $\tau$ |
| --- | --- | --- | --- |
| 崩壊 | $N$ | $0$ | $1/\lambda$ |
| 冷却 | $T$ | 室温 $T_a$ | $\tau$ |
| 落下（速さに比例する抵抗） | $v$ | 終端速度 $mg/k$ | $m/k$ |
| RC の充電 | $V_C$ | 電池の電圧 $E$ | $RC$ |

形が同じなら、答えの形も同じです。別の現象に出会ったとき、「あれと同じ形だ」と気づけると、解き直さずに済みます。

## 割ってはいけない所：定数の解

変数分離の手順1で、$g(y)$ で割りました。$g(y)=0$ になる $y$ があるとき、**その場所では割り算ができません**。そして、その場所には、割り算で見えなくなった解が潜んでいます。

もう一度、崩壊 $dN/dt=-\lambda N$ を見ます。手順1で $N$ で割りましたが、$N=0$ のときは割れません。ところが、$N(t)=0$（ずっと $0$）は、式に入れると $0=0$ で成り立つ解です。原子が1つもなければ、減りようがありません。この解は、一般解 $N=Ae^{-\lambda t}$ で $A=0$ とすると出ます。このとき、割り算で失った解を、定数の選び方で取り戻せたわけです。

次の例では、そうはいかないことがあります。節「空気抵抗が速さの2乗に比例する落下」の式で、右辺 $g-\kappa v^2=\kappa(v_t^2-v^2)$ は $v=\pm v_t$ で $0$ です（ただし、この式は下向きに動いている $v\ge0$ のときの式です。上向きに動くと抵抗の向きが逆になり、式が $g+\kappa v^2$ に変わるので、$v=-v_t$ は物理の解としては考えません）。$v=v_t$（終端速度ぴったり）で落下を始めれば、加速も減速もせず、ずっと $v=v_t$ のままです。これは**定数の解**で、割り算で失われています。実際、その節の $v_t\tanh(t/\tau)$ は、いつも $|v|<v_t$ なので、$v=v_t$ になることはありません。

では、終端速度より速い初速（たとえば、真下へ強く投げる）で始めたらどうなるでしょうか。$v>v_t$ なら $v_t-v<0$ なので、積分の結果は絶対値を付けて $\dfrac{1}{2\kappa v_t}\ln\left|\dfrac{v_t+v}{v_t-v}\right|=\dfrac{1}{2\kappa v_t}\ln\dfrac{v+v_t}{v-v_t}=t+C$ です。指数関数にすると $\dfrac{v+v_t}{v-v_t}=e^{2C\kappa v_t}e^{2t/\tau}$ です。$t=0$ を入れると、定数 $e^{2C\kappa v_t}$ は $\dfrac{v_0+v_t}{v_0-v_t}$（$v_0$ は初速）に等しく、$1$ より大きいので、正の定数 $t_0$ を使って $e^{2C\kappa v_t}=e^{2t_0/\tau}$ と書けます。

これで右辺は $X=e^{2(t+t_0)/\tau}$ とまとまり、$\dfrac{v+v_t}{v-v_t}=X$ を $v$ について解くと $v=v_t\,\dfrac{X+1}{X-1}$ です。分母と分子に $e^{-(t+t_0)/\tau}$ を掛けると、$\tanh$ の代わりに、その逆数 $\coth x=\dfrac{1}{\tanh x}=\dfrac{e^x+e^{-x}}{e^x-e^{-x}}$（双曲線余接、ハイパボリック・コタンジェント）が出ます。

$$
v(t) = v_t\,\coth\!\left(\frac{t+t_0}{\tau}\right)\qquad(v>v_t\ \text{のとき})
$$

$t_0$ は初期条件で決まる定数で、$t=0$ で $v=v_0$ なら $\coth(t_0/\tau)=v_0/v_t$、つまり $\tanh(t_0/\tau)=v_t/v_0$ から決まります。$\coth$ は $x\to\infty$ で $1$ に上から近づくので、終端速度より速い物は減速して、**上から**終端速度に近づきます。定数の解 $v=v_t$ は、その中間の、近づく先の線にあたります。これを数値で確かめます。

```python
v_start = 60.0                       # 終端速度（約 37 m/s）より速い初速 [m/s]
t0 = tau_quad * np.arctanh(v_t_quad / v_start)   # coth(t0/τ) = v_start/v_t となる t0

def v_coth(t):
    return v_t_quad / np.tanh((t + t0) / tau_quad)

sol_fast = solve_ivp(lambda t, v: g - kappa_val * v**2, (0, 12), [v_start],
                     rtol=1e-10, atol=1e-12, dense_output=True)
t_check = np.linspace(0, 12, 100)
print(f"coth の式と solve_ivp の最大の差：{np.abs(v_coth(t_check) - sol_fast.sol(t_check)[0]).max():.2e} m/s")
print(f"はじめ {v_start:.0f} m/s → 12 s 後 {v_coth(12.0):.2f} m/s（終端速度 {v_t_quad:.2f} m/s）")
```

$60\ \mathrm{m/s}$ で始めても、$12\ \mathrm{s}$ 後には約 $37\ \mathrm{m/s}$ に落ち着きます。

この「割り算で失う定数の解」を、物理以外の例でも1つ見ましょう。生き物の個体数のように、増える速さが、増えすぎると鈍る**ロジスティック方程式**

$$
\frac{dy}{dt}=r\,y\left(1-\frac{y}{K}\right)
$$

です（$r$：増える勢い、$K$：環境が養える上限）。右辺が $0$ になる $y=0$ と $y=K$ が定数の解で、手順1で $y(1-y/K)$ で割るときに失われます。割って、部分分数で $\dfrac{1}{y(1-y/K)}=\dfrac{1}{y}+\dfrac{1/K}{1-y/K}$ と分けて積分します（崩壊のときと同じ形の積分が2つです）。$\ln|y|-\ln|1-y/K|=rt+C$ となるので、指数関数にすると $\dfrac{y}{1-y/K}=A\,e^{rt}$ です（崩壊のときと同じく、$\pm e^{C}$ をまとめて $A$ とおきました）。$y(0)=y_0$ から $A=\dfrac{y_0}{1-y_0/K}$ と決めて、$y$ について解くと

$$
y(t)=\frac{K\,y_0\,e^{rt}}{K+y_0\left(e^{rt}-1\right)}
$$

が出ます。SymPy で、この式がもとの式の解で、初期条件を満たすことを確かめ、いくつかの $y_0$ から描いてみます。$y_0=0$ と $y_0=K$ は、この式からも、定数の解（ずっと $y=0$、ずっと $y=K$）になります。

```python
r_s, K_s, y0_s = sp.symbols("r K y0", positive=True)
y_expr = K_s * y0_s * sp.exp(r_s * t) / (K_s + y0_s * (sp.exp(r_s * t) - 1))
print("微分方程式に入れた残り：", sp.simplify(y_expr.diff(t) - r_s * y_expr * (1 - y_expr / K_s)))
print("t = 0 での値：", sp.simplify(y_expr.subs(t, 0)))

def logistic(t, y0, r=1.0, K=1.0):
    return K * y0 * np.exp(r * t) / (K + y0 * (np.exp(r * t) - 1))

t_arr = np.linspace(0, 10, 200)
fig, ax = plt.subplots()
for y0 in [0.0, 0.05, 0.5, 1.0, 1.5]:
    ax.plot(t_arr, logistic(t_arr, y0), label=f"y(0) = {y0}")
ax.set_xlabel("時刻 t（r = 1 の単位）")
ax.set_ylabel("y（K = 1 の単位）")
ax.legend()
plt.show()
```

$0$ より少しだけ大きい所から出発すると、はじめは増え方が速くなり、$y=K/2$ を過ぎると鈍って、S字を描いて $K$ に近づきます（$y_0=0.5$ の曲線は、ちょうど $K/2$ から始まるので、S字の後ろ半分だけです）。$K$ より大きく出発すれば、上から $K$ に近づきます。定数の解 $y=0$ と $y=K$ は、変数分離の途中ではいったん見えなくなりましたが、**つねに答えのうちに数えます**。手順1で「割る」ときは、「$g(y)=0$ になる所は別に調べる」と覚えておきましょう。

## SymPy の `dsolve` と照らす

第9回「微分方程式とは（変わり方の決まりから先を求める）」で使った `dsolve` で、この回の例を解かせて、手で出した答えと照らします。

```python
v = sp.Function("v")
T = sp.Function("T")
Ta_s, tau_s, T0_s = sp.symbols("T_a tau T_0", positive=True)
gam_s = sp.symbols("gamma", positive=True)

# 冷却：初期条件つき
print(sp.dsolve(sp.Eq(T(t).diff(t), -(T(t) - Ta_s) / tau_s), T(t), ics={T(0): T0_s}))

# 速さに比例する抵抗の落下：初期条件つき
print(sp.dsolve(sp.Eq(v(t).diff(t), g_pos - gam_s * v(t)), v(t), ics={v(0): 0}))

# 速さの2乗に比例する抵抗：一般解（初期条件を付けると、C1 を決める所で止まるので付けない）
print(sp.dsolve(sp.Eq(v(t).diff(t), g_pos - kappa * v(t)**2), v(t)))
```

冷却と、速さに比例する抵抗の落下は、手で出した式と同じ形（$T_a+(T_0-T_a)e^{-t/\tau}$、$\frac{g}{\gamma}(1-e^{-\gamma t})$）で出ます。

2乗に比例する抵抗は、$\tanh$ でなく、指数関数だけを使った分数式（定数 `C1` つき）で出ます（式の並べ方は SymPy の版で変わることがあります）。$\tanh$ は指数関数の組み合わせなので、同じ種類の答えの、別の書き方です。ただし、この式は `C1` が実数のとき、$|v|$ が $v_t$ より大きい側の解（節「割ってはいけない所：定数の解」の $\coth$ の解など）を表します。手で出した $v_t\tanh(t/\tau)$（$v(0)=0$）にするには、$e^{2C_1\sqrt{g\kappa}}=-1$ となる複素数の `C1` を選ぶ必要があり、見た目では同じ答えだと分かりにくくなっています。初期条件 $v(0)=0$ を付けて `dsolve` を呼ぶと、`C1` を決める所で止まる（エラーになる）のも、このためです。そこで、**手で出した式が方程式を満たすか**を `checkodesol` で確かめるのが確実です（節「空気抵抗が速さの2乗に比例する落下」で計算した「残り」の、まとめ版です）。

```python
v_hand = sp.sqrt(g_pos / kappa) * sp.tanh(sp.sqrt(g_pos * kappa) * t)
print(sp.checkodesol(sp.Eq(v(t).diff(t), g_pos - kappa * v(t)**2), sp.Eq(v(t), v_hand)))
```

`(True, 0)` と出れば、微分方程式に入れた残りが $0$ という意味です。式変形の途中で符号を間違えたときは、ここで `False` になります。

`dsolve` は便利ですが、出てきた式が何を意味するか、初期条件がどの解にあたるか（たとえば、節「割ってはいけない所：定数の解」の定数の解にあたらないか）は、自分で読む必要があります。

## 式の解と数値解を、まとめて比べる

最後に、この回の例のうち4つ（RC 回路の充電は、冷却と同じ形なので省きます）を、式と `solve_ivp` で並べて比べます。

```python
cases = [
    ("崩壊 N [個]", lambda t, y: -0.1 * y, 1000.0, lambda t: 1000.0 * np.exp(-0.1 * t), 40),
    ("冷却 T [℃]", lambda t, y: -(y - T_a) / tau, T0, cooling_exact, 100),
    ("落下（速さに比例）v [m/s]", lambda t, y: g - gamma * y, 0.0, v_linear, 12),
    ("落下（速さの2乗）v [m/s]", lambda t, y: g - kappa_val * y**2, 0.0, v_quadratic, 12),
]

fig, axes = plt.subplots(2, 2, figsize=(9, 6))
for ax, (label, f, y0, exact, t_end) in zip(axes.ravel(), cases):
    sol = solve_ivp(f, (0, t_end), [y0], t_eval=np.linspace(0, t_end, 15), rtol=1e-9, atol=1e-12)
    tt = np.linspace(0, t_end, 200)
    ax.plot(tt, exact(tt), "k-", label="式")
    ax.plot(sol.t, sol.y[0], "ro", markersize=4, label="solve_ivp")
    ax.set_xlabel("時刻 t（崩壊 [s]、冷却 [分]、落下 [s]）")
    ax.set_ylabel(label)
    ax.legend()
fig.tight_layout()
plt.show()
```

4つとも、式（黒い線）と数値解（赤い点）が重なっています。**式で解けるものは、式と数値の両方で解いて合わせる**、これが答えを信じるための、いちばん強い確かめです。逆に、数値が式とずれたら、式の導出か、数値の設定（単位や初期値）のどちらかに誤りがあります。

変数分離で解ける式は、「右辺が $x$ だけの式と $y$ だけの式の積に分かれる」ものです。そうならない式（たとえば、第9回「微分方程式とは（変わり方の決まりから先を求める）」の $dy/dt=t-y^2$）は、この方法では解けないので、第10回の数値の方法に戻ります。

## 例題

### 問1：半減期から崩壊の式を作る（値を変えるだけ）

炭素14の半減期は約 $5730$ 年です（よく知られた値）。$N=N_0e^{-\lambda t}$ の $\lambda$ を半減期から求め、(1) 3000 年後に残っている割合、(2) 残りが $25\%$ になる年数を、式で求めてください。(3) 半減期を $8.02$ 日（ヨウ素131、よく知られた値）に変えて、$30$ 日後に残っている割合と、残りが $25\%$ になる日数を求めてください。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。半減期 T から崩壊定数 λ を求める式を、N = N0 exp(-λt) と N = N0/2 から作るには、どう考えればよいですか」

### 問2：冷却の式で時間を求める（値を変えるだけ）

$85$ ℃のお茶を、室温 $22$ ℃の部屋に置きます。時定数は $\tau=20$ 分とします。変数分離で出した式で、$40$ ℃になるまでの時間を求め、`solve_ivp` の数値解で、その時刻の温度が $40$ ℃になることを確かめてください。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。T = Ta + (T0 - Ta) exp(-t/τ) を t について解くには、どの順に式を変形すればよいですか」

### 問3：自転車の惰力走行（自分で考える）

漕ぐのをやめた自転車は、空気抵抗で減速します。ここでは、抵抗による減速が速さの2乗に比例すると考え、$dv/dt=-a\,v^2$（$a$ の単位は $\mathrm{1/m}$）とします（ほかの抵抗は考えません）。

(1) 変数分離で $v(t)$ を求めてください（$t=0$ で $v=v_0$）。ヒント：$\int dv/v^2=-1/v$
(2) $a=0.004\ \mathrm{1/m}$、$v_0=6\ \mathrm{m/s}$（時速 $21.6\ \mathrm{km}$）のとき、速さが半分になる時刻を式で求めてください。
(3) `solve_ivp` で解いて、式と重ねて描き、指数関数的に減る崩壊（$e^{-\lambda t}$）と比べて、時間がたったときの減り方の違い（ゆっくり減るか、速く減るか）を一言で言ってください。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。dv/dt = -a v^2 を dv/v^2 = -a dt の形にして両辺を積分したあと、定数 C を初期条件から決めて v について解くには、どう進めればよいですか」

### 問4：終端速度より速く投げ下ろす（自分で考える）

速さに比例する抵抗の落下 $dv/dt=g-\gamma v$（$\gamma=0.5\ \mathrm{s^{-1}}$）で、真下に初速 $30\ \mathrm{m/s}$ で投げ下ろします（終端速度 $g/\gamma\approx19.6\ \mathrm{m/s}$ より速い初速です）。

(1) 変数分離で、$v(0)=30\ \mathrm{m/s}$ の解を求めてください。絶対値の中身 $g-\gamma v$ の符号に注意します。
(2) 式を `solve_ivp` の数値解と重ねて描き、終端速度の線も引いて、速さがどう変わるかを説明してください。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。ln|g - γv| = -γt + C で、初速が終端速度より大きいとき g - γv の符号が負になります。A の符号をどう考えれば一般解 g - γv = A exp(-γt) に行き着けますか」

## この回のポイント

- 変数分離：$dy/dx=f(x)g(y)$ を $dy/g(y)=f(x)\,dx$ にして両辺を積分する。$dy/dx$ を分数のように扱うのは計算上の約束（連鎖律から正しいと言える）で、出た答えを微分して元の式に戻るかで確かめる。積分定数は初期条件で決める。$g(y)=0$ になる $y$ は、割り算で失う定数の解なので、別に調べる
- 崩壊・冷却・速さに比例する抵抗の落下・RC の充電は、どれも $dy/dt=(y_\infty-y)/\tau$ の形で、$y_\infty$ に時定数 $\tau$ で指数関数的に近づく（$t=\tau$ で約 $63\%$、$3\tau$ で約 $95\%$）。速さの2乗に比例する抵抗の落下は $v=v_t\tanh(t/\tau)$ で、終端速度は $v_t=\sqrt{g/\kappa}$
- 式で解けるときは、SymPy の `dsolve`（または `checkodesol`）と `solve_ivp` の両方で、自分の式を確かめる。次は、振動（ばね）の式を解くために、複素数と指数関数・三角関数のつながりを学ぶ（第12回「複素数と、指数関数と三角関数をつなぐ式（オイラーの公式）」）

## 解答

### 問1の解答

```python
half = 5730.0                      # 炭素14の半減期 [年]
lam_c14 = np.log(2) / half         # N0 exp(-λ T) = N0/2 より
print(f"λ = {lam_c14:.3e} 1/年")
print(f"(1) 3000 年後に残る割合：{np.exp(-lam_c14 * 3000):.3f}")
print(f"(2) 25 % になる年数：{np.log(4) / lam_c14:.0f} 年")

half_i = 8.02                      # ヨウ素131の半減期 [日]
lam_i = np.log(2) / half_i
print(f"(3) λ = {lam_i:.4f} 1/日")
print(f"    30 日後に残る割合：{np.exp(-lam_i * 30):.4f}")
print(f"    25 % になる日数：{np.log(4) / lam_i:.2f} 日")
```

$N_0e^{-\lambda T}=N_0/2$ から $\lambda=\ln2/T$ です。炭素14は、$3000$ 年後に約 $69.6\%$ が残り、$25\%$ になるのは半減期の2倍の $11460$ 年後です（$e^{-\lambda t}=1/4=(1/2)^2$）。ヨウ素131は、$30$ 日後に約 $7.5\%$、$25\%$ になるのは $16.04$ 日後です。「半減期の2倍で $25\%$」は、どの原子でも成り立ちます。

### 問2の解答

```python
T_a2, tau2, T02 = 22.0, 20.0, 85.0
t_40 = tau2 * np.log((T02 - T_a2) / (40 - T_a2))
print(f"40 ℃になる時刻（式）：{t_40:.2f} 分")

sol2 = solve_ivp(lambda t, y: -(y - T_a2) / tau2, (0, 60), [T02],
                 rtol=1e-9, atol=1e-12, dense_output=True)
print(f"その時刻の温度（solve_ivp）：{sol2.sol(t_40)[0]:.4f} ℃")
```

$T_a+(T_0-T_a)e^{-t/\tau}=40$ から $e^{-t/\tau}=\dfrac{40-22}{85-22}$ で、$t=\tau\ln\dfrac{T_0-T_a}{40-T_a}=20\ln\dfrac{63}{18}\approx25.06$ 分です。`solve_ivp` の値は $40.0000$ ℃で、式と合っています。

### 問3の解答

(1) $dv/v^2=-a\,dt$ を積分して $-1/v=-at+C$。$t=0$ で $v=v_0$ から $C=-1/v_0$ なので、$\dfrac{1}{v}=\dfrac{1}{v_0}+at$、つまり

$$
v(t)=\frac{v_0}{1+a\,v_0\,t}
$$

です（$v=0$ の定数の解は、$v_0=0$ のときです）。(2) $v=v_0/2$ になるのは $1+av_0t=2$ より $t=1/(av_0)=1/(0.004\times6)\approx41.7\ \mathrm{s}$ です。

```python
a_drag, v0_bike = 0.004, 6.0       # a [1/m]、初速 [m/s]

def v_bike(t):
    return v0_bike / (1 + a_drag * v0_bike * t)

t_half = 1 / (a_drag * v0_bike)
print(f"速さが半分になる時刻：{t_half:.1f} s（v = {v_bike(t_half):.2f} m/s）")

sol3 = solve_ivp(lambda t, v: -a_drag * v**2, (0, 300), [v0_bike],
                 rtol=1e-9, atol=1e-12, dense_output=True)
t_arr = np.linspace(0, 300, 300)
print(f"式と solve_ivp の最大の差：{np.abs(v_bike(t_arr) - sol3.sol(t_arr)[0]).max():.2e} m/s")

# 比べるための指数関数（同じ最初の減り方：dv/dt = -a v0^2 から λ = a v0）
fig, ax = plt.subplots()
ax.plot(t_arr, v_bike(t_arr), label="2乗に比例する抵抗（式）")
ax.plot(t_arr, sol3.sol(t_arr)[0], "r--", label="solve_ivp")
ax.plot(t_arr, v0_bike * np.exp(-a_drag * v0_bike * t_arr), ":", label="指数関数（比較用）")
ax.set_xlabel("時刻 t [s]")
ax.set_ylabel("自転車の速さ v [m/s]")
ax.legend()
plt.show()
```

(3) 速さが半分になるのは約 $41.7\ \mathrm{s}$ 後で、式と `solve_ivp` はぴったり重なります。比較用の指数関数（はじめの減り方を同じにしたもの）と比べると、**2乗の抵抗では、時間がたつほど減り方がゆっくりになります**（速さが小さくなると、速さの2乗に比例する抵抗は、それ以上に小さくなるため）。指数関数よりずっと長く転がり続けます。なお、この式は、ほかの抵抗（タイヤの転がり抵抗など）を無視した理想的な場合の話です。

### 問4の解答

(1) $\dfrac{dv}{g-\gamma v}=dt$ から $-\dfrac1\gamma\ln|g-\gamma v|=t+C$ で、$g-\gamma v=A\,e^{-\gamma t}$ です。$A$ の符号は、始まりで $g-\gamma v_0$ の符号と同じです。$v_0=30\ \mathrm{m/s}$ では $g-\gamma v_0=9.81-15=-5.19<0$ なので $A<0$ で、$A=g-\gamma v_0$ です。

$$
v(t)=\frac{g}{\gamma}+\left(v_0-\frac{g}{\gamma}\right)e^{-\gamma t}
$$

（初速が終端速度より遅くても速くても、この1つの式で書けます。$v_0=0$ にすると、本文の式になります。）

```python
gamma = 0.5
v_t_lin = g / gamma
v0 = 30.0

def v_throw(t):
    return v_t_lin + (v0 - v_t_lin) * np.exp(-gamma * t)

sol4 = solve_ivp(lambda t, v: g - gamma * v, (0, 12), [v0],
                 rtol=1e-9, atol=1e-12, dense_output=True)
t_arr = np.linspace(0, 12, 200)
print(f"式と solve_ivp の最大の差：{np.abs(v_throw(t_arr) - sol4.sol(t_arr)[0]).max():.2e} m/s")

fig, ax = plt.subplots()
ax.plot(t_arr, v_throw(t_arr), label="式")
ax.plot(t_arr, sol4.sol(t_arr)[0], "r--", label="solve_ivp")
ax.axhline(v_t_lin, color="gray", linestyle=":", label=f"終端速度 {v_t_lin:.1f} m/s")
ax.set_xlabel("時刻 t [s]")
ax.set_ylabel("落下する速さ v [m/s]")
ax.legend()
plt.show()
```

(2) 速さは $30\ \mathrm{m/s}$ から減速し、**上から**終端速度 $19.6\ \mathrm{m/s}$ に近づきます。重力より空気抵抗のほうが大きいので、物体は減速します（加速度 $g-\gamma v$ が負）。式と `solve_ivp` は重なります。速さが終端速度に近づく速さ（時定数 $2\ \mathrm{s}$）は、下から近づく場合と同じです。

次の回：第12回「複素数と、指数関数と三角関数をつなぐ式（オイラーの公式）」
