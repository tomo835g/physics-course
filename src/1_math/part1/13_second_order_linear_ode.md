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

# 教材1「物理のための数学」第1部 第13回　振動の式を解く（2階の線形微分方程式）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/1_math/part1/13_second_order_linear_ode.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

**この回でできるようになること**

- ばねの式 $x''=-\omega^2x$ を、$e^{\lambda t}$ とおいて特性方程式 $\lambda^2=-\omega^2$ に直して解き、オイラーの公式で $\cos$ と $\sin$ の解に直せる。一般解 $A\cos\omega t+B\sin\omega t=C\cos(\omega t+\varphi)$ の 2 つの定数を、初期条件（最初の位置と速度）から決められる
- 「線形」とは何か、線形だと解を足しても解になる（重ね合わせ）ことを説明できる
- 減衰のある振動 $x''+2\gamma x'+\omega_0^2x=0$ が、特性方程式の判別式で、弱い減衰（振動しながら小さくなる）・臨界減衰・強い減衰（振動しない）の 3 つに分かれることを、式とグラフで説明でき、解を `solve_ivp` の数値解と照らして確かめられる。外から揺らす振動と共振は、結果と図で読める

**先に済ませておく回**：第9回「微分方程式とは（変わり方の決まりから先を求める）」、第12回「複素数と、指数関数と三角関数をつなぐ式（オイラーの公式）」。`solve_ivp` は第10回「微分方程式をコンピュータで少しずつ解く（オイラー法）」で使った道具ですが、ここでも使い方を一言ずつ説明します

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
```

## ばねの式を、もう一度見る

第9回「微分方程式とは（変わり方の決まりから先を求める）」で、ばねにつけたおもりの動きは

$$
\frac{d^2x}{dt^2}=-\omega^2x
$$

に従うと言いました。$x$ はつりあいの位置からのずれ [m]、$\omega$ は角振動数 [rad/s] です。もとは、質量 $m$ [kg] のおもりに、ばね定数 $k$ [N/m] のばねの力 $-kx$ がはたらく運動方程式 $m\,x''=-kx$ で、$\omega=\sqrt{k/m}$ です。単位を確かめます。$k/m$ の単位は $\mathrm{N/m\div kg}=\mathrm{(kg\,m/s^2)/m/kg}=\mathrm{1/s^2}$ なので、$\omega$ は $\mathrm{1/s}$（rad は単位の無い量として扱います）です。

この回では、この式を、「当てずっぽうで探す」のではなく「手順で解く」ところまで進みます。そして、第1回「この教材での AI の使い方」で出てきた、だんだん小さくなる揺れの式 $x=Ae^{-t/\tau}\cos\omega t$ が、どこから出てくるのかも示します。

## $e^{\lambda t}$ とおいてみる

第12回「複素数と、指数関数と三角関数をつなぐ式（オイラーの公式）」の最後で見たように、指数関数 $e^{\lambda t}$ は、微分しても形が変わらず、$\lambda$ が掛かるだけです。

$$
\frac{d}{dt}e^{\lambda t}=\lambda e^{\lambda t},\qquad
\frac{d^2}{dt^2}e^{\lambda t}=\lambda^2e^{\lambda t}
$$

そこで、解を $x=e^{\lambda t}$（$\lambda$ は今は分からない数）と**おいて**、式 $x''+\omega^2x=0$ に入れます。

$$
\lambda^2e^{\lambda t}+\omega^2e^{\lambda t}=\left(\lambda^2+\omega^2\right)e^{\lambda t}=0
$$

$e^{\lambda t}$ は $0$ にならないので、成り立つのは

$$
\lambda^2+\omega^2=0\qquad\text{つまり}\qquad\lambda^2=-\omega^2
$$

のときだけです。これを**特性方程式**といいます。微分方程式が、ただの代数の方程式に変わりました。解は

$$
\lambda=\pm i\omega
$$

です（二乗して $-\omega^2$ になる数。第12回で用意した $i$ の出番です）。SymPy にもやらせます。

```python
t = sp.symbols("t", real=True)
lam = sp.symbols("lambda")
w = sp.symbols("omega", positive=True)

trial = sp.exp(lam * t)                       # 試す解 e^{λt}
residual = sp.diff(trial, t, 2) + w**2 * trial   # x'' + ω² x に入れたもの
print("入れた結果:", sp.factor(residual))
print("特性方程式 λ² + ω² = 0 の解:", sp.solve(lam**2 + w**2, lam))
```

入れた結果が $(\lambda^2+\omega^2)e^{\lambda t}$ の形になり、$\lambda=\pm i\omega$ が出ます。つまり、

$$
e^{i\omega t},\qquad e^{-i\omega t}
$$

の 2 つが、解です。ただし、これは複素数の値をとる関数です。測る量のずれ $x$ は実数なので、実数の解に直します。

## オイラーの公式で、$\cos$ と $\sin$ に直す

第12回のオイラーの公式 $e^{i\theta}=\cos\theta+i\sin\theta$ から

$$
e^{i\omega t}=\cos\omega t+i\sin\omega t,\qquad
e^{-i\omega t}=\cos\omega t-i\sin\omega t
$$

です。2 つを足して 2 で割る、引いて $2i$ で割ると

$$
\cos\omega t=\frac{e^{i\omega t}+e^{-i\omega t}}{2},\qquad
\sin\omega t=\frac{e^{i\omega t}-e^{-i\omega t}}{2i}
$$

となります。この式の解は、足し算や定数倍をしても解のままです（次の節で理由を見ます）。だから、$\cos\omega t$ も $\sin\omega t$ も解です。第9回の問いで「代入して確かめた」$\cos$ と $\sin$ が、この手順で出てきました。

```python
A, B = sp.symbols("A B", real=True)
x_general = A * sp.cos(w * t) + B * sp.sin(w * t)
print("x'' + ω² x =", sp.simplify(sp.diff(x_general, t, 2) + w**2 * x_general))
```

結果は $0$ で、$A\cos\omega t+B\sin\omega t$ は、$A$ と $B$ が何であっても解です。

最初に出てきた $e^{\pm i\omega t}$ の足し合わせ $c_1e^{i\omega t}+c_2e^{-i\omega t}$ は、$c_2$ が $c_1$ の共役（第12回）のときに、虚部が打ち消し合って実数になります。$c_1=(A-iB)/2$ とおけば、ちょうど $A\cos\omega t+B\sin\omega t$ です。数で確かめます。

```python
m = 0.50                      # おもりの質量 [kg]
k = 50.0                      # ばね定数 [N/m]
omega = np.sqrt(k / m)        # 角振動数 [rad/s]
T = 2 * np.pi / omega         # 周期 [s]
print(f"ω = {omega:.1f} rad/s,  周期 T = {T:.3f} s")

A_val, B_val = 0.04, 0.03     # [m]
c1 = (A_val - 1j * B_val) / 2
tt = np.linspace(0, 1, 5)
x_complex = c1 * np.exp(1j * omega * tt) + np.conj(c1) * np.exp(-1j * omega * tt)
x_real = A_val * np.cos(omega * tt) + B_val * np.sin(omega * tt)
print("虚部の大きさ（最大）:", np.abs(x_complex.imag).max())
print("実部と A cos + B sin の差（最大）:", np.abs(x_complex.real - x_real).max())
```

$m=0.50\ \mathrm{kg}$、$k=50\ \mathrm{N/m}$ なら $\omega=10\ \mathrm{rad/s}$、周期は約 $0.63\ \mathrm{s}$ です。虚部は $0$（丸め誤差の範囲）、実部は $A\cos\omega t+B\sin\omega t$ と一致します。

## 「線形」とは：解を足しても解になる

なぜ、解を足したり定数倍したりしてよいのでしょうか。式 $x''+\omega^2x=0$ では、$x$ と $x''$ が、**1 次の形で、定数を掛けて足してあるだけ**です。$x^2$ や $\sin x$ や $x\cdot x'$ のような項はありません。このような式を**線形**の式といいます。

$x_1$ と $x_2$ が解、つまり $x_1''+\omega^2x_1=0$ と $x_2''+\omega^2x_2=0$ だとします。定数 $c_1,\,c_2$ で $x=c_1x_1+c_2x_2$ を作って入れると、微分は足し算と定数倍をそのまま通すので

$$
x''+\omega^2x=c_1\left(x_1''+\omega^2x_1\right)+c_2\left(x_2''+\omega^2x_2\right)=c_1\cdot0+c_2\cdot0=0
$$

となります。**解を足しても、定数倍しても、解のまま**です。これを**重ね合わせ**といいます。

線形でない式では、これが成り立ちません。たとえば $dy/dt=-y^2$ は、$y$ の 2 乗が入っているので線形ではありません。$y=1/(t+1)$ は解ですが、2 倍した $2y$ はどうでしょうか（第11回「1階の微分方程式を解く（変数分離）」の方法で解いた形です）。

```python
y = 1 / (t + 1)
print("y   を dy/dt + y² に入れた結果:", sp.simplify(sp.diff(y, t) + y**2))
print("2y  を dy/dt + y² に入れた結果:", sp.simplify(sp.diff(2 * y, t) + (2 * y)**2))
```

$y$ では $0$ ですが、$2y$ では $0$ になりません（$2/(t+1)^2$ が残ります）。**重ね合わせが使えるのは、線形の式だけ**です。振り子の式 $\theta''=-(g/L)\sin\theta$ も、$\sin\theta$ が入っていて線形ではありませんが、第6回「近くを直線や放物線で近づける（テイラー展開）」の $\sin\theta\approx\theta$ で直すと、線形のばねの式と同じ形になります。この回の式が使える場面は、思ったより広いのです。

最後に、2 階の線形の式では、**互いに定数倍の関係ではない解を 2 つ見つければ、すべての解がその 2 つの足し合わせで書ける**、という事実があります（証明はしません。結果だけ使います）。$\cos\omega t$ と $\sin\omega t$ は、定数倍の関係ではないので、その 2 つにできます。2 階の式は 2 回の微分をほどく必要があるので、決める定数が 2 つ（$A$ と $B$）と考えると、見通しが合います。

## 一般解と、初期条件で決まる $A$ と $B$

2 つの定数を持つ解

$$
x(t)=A\cos\omega t+B\sin\omega t
$$

を**一般解**といいます。ここから、実際の運動を選ぶのが**初期条件**です。2 階の式なので、最初の位置 $x(0)=x_0$ [m] と最初の速度 $x'(0)=v_0$ [m/s] の 2 つを指定します（第9回、第10回で見たとおりです）。

$$
x(0)=A=x_0,\qquad x'(0)=\omega B=v_0\quad\Rightarrow\quad A=x_0,\quad B=\frac{v_0}{\omega}
$$

単位を確かめます。$B=v_0/\omega$ は $\mathrm{(m/s)/(1/s)}=\mathrm{m}$ で、$A$ と同じ長さの単位です。

$$
x(t)=x_0\cos\omega t+\frac{v_0}{\omega}\sin\omega t
$$

3 つの出発のしかた（引っ張って離す、中心から叩く、斜めに出す）で描いてみます。

```python
def spring_exact(t, x0, v0, omega):
    """単振動の解。位置 x0 [m]、速度 v0 [m/s] から出発する"""
    return x0 * np.cos(omega * t) + v0 / omega * np.sin(omega * t)

t_arr = np.linspace(0, 1.5, 300)   # [s]
starts = [(0.05, 0.0, "x0=0.05 m, v0=0（引っ張って離す）"),
          (0.0, 0.5, "x0=0, v0=0.5 m/s（中心から叩く）"),
          (0.03, 0.4, "x0=0.03 m, v0=0.4 m/s（斜めに出す）")]

fig, ax = plt.subplots(figsize=(8, 4))
for x0, v0, label in starts:
    ax.plot(t_arr, spring_exact(t_arr, x0, v0, omega), label=label)
ax.set_xlabel("時間 t [s]")
ax.set_ylabel("ずれ x [m]")
ax.legend(fontsize=8)
plt.show()
```

3 本とも、同じ周期 $T\approx0.63\ \mathrm{s}$ で揺れ、出発のしかたでずれ（位相）と振れ幅が決まります。

### $A\cos\omega t+B\sin\omega t$ を $C\cos(\omega t+\varphi)$ にまとめる

2 つの項の足し算は、1 つの $\cos$ にまとまります。加法定理（第12回で、オイラーの公式から出した形）で $C\cos(\omega t+\varphi)=C\cos\varphi\cos\omega t-C\sin\varphi\sin\omega t$ なので、

$$
A=C\cos\varphi,\qquad B=-C\sin\varphi
$$

とおけます。$C$ は振幅 [m]、$\varphi$ は初期位相 [rad] で

$$
C=\sqrt{A^2+B^2},\qquad \tan\varphi=-\frac{B}{A}
$$

です。$\varphi$ は、第12回と同じ理由で、`np.arctan2` で象限まで正しく出します。ここで、3 つの出発について、$C$ と $\varphi$ を出します。

```python
for x0, v0, label in starts:
    A_, B_ = x0, v0 / omega
    C = np.hypot(A_, B_)                 # √(A² + B²)
    phi = np.arctan2(-B_, A_)            # B = -C sin φ, A = C cos φ
    diff = np.abs(C * np.cos(omega * t_arr + phi) - spring_exact(t_arr, x0, v0, omega)).max()
    print(f"{label}:  C = {C:.4f} m,  φ = {phi:+.4f} rad,  差の最大 = {diff:.1e} m")
```

3 つとも振幅は $C=0.05\ \mathrm{m}$ です（$0.03$ と $0.04$ と $0.05$ の三角形、$3$-$4$-$5$ になっています）。位相だけが、出発のしかたで違います。最初に離すと $\varphi=0$、中心から叩くと $\varphi=-\pi/2$ です。SymPy の `dsolve` に初期条件つきで解かせても、同じ式が出ます。

```python
x = sp.Function("x")
x0s, v0s = sp.symbols("x_0 v_0", real=True)
ode = sp.Eq(x(t).diff(t, 2), -w**2 * x(t))
sol = sp.dsolve(ode, x(t), ics={x(0): x0s, x(t).diff(t).subs(t, 0): v0s})
print(sol)
```

### `solve_ivp` で数値に解いて、照らし合わせる

式で解けたものは、数値の解と合うか確かめるのが、一番の安心です（第11回の方針と同じです）。`solve_ivp(f, (開始, 終了), 初期値, t_eval=..., rtol=...)` は、$\vec{u}=(x,\,v)$ の組の 1 階の式 $\vec u'=f(t,\vec u)$ を解く関数でした（第10回）。2 階の式は、$x'=v$、$v'=-\omega^2x$ の組に直して渡します。許容誤差 `rtol`（相対的にどれくらいの誤差まで許すか）を変えると、答えがどう変わるかも見ます。

```python
def spring_rhs(t, u):
    """u = (x, v)。x' = v、v' = -ω² x"""
    return [u[1], -omega**2 * u[0]]

t_eval = np.linspace(0, 20, 2001)      # [s]（約 32 周期）
x0, v0 = 0.03, 0.4
x_ref = spring_exact(t_eval, x0, v0, omega)
for rtol in (1e-3, 1e-6, 1e-10):
    s = solve_ivp(spring_rhs, (0, 20), [x0, v0], t_eval=t_eval, rtol=rtol, atol=1e-12)
    print(f"rtol = {rtol:.0e}:  式との差の最大 = {np.abs(s.y[0] - x_ref).max():.2e} m")
```

`rtol` を小さくすると、式との差も小さくなります。$\mathrm{rtol}=10^{-3}$ では、差が約 $3\times10^{-3}\ \mathrm m$ で、振れ幅 $0.05\ \mathrm m$ の数 % とはっきり出ます。$10^{-6}$、$10^{-10}$ と小さくすると、差は約 $10^{-6}\ \mathrm m$、$10^{-10}\ \mathrm m$ まで小さくなります。これで、式と数値が互いを確かめ合いました。

### やってみよう

`omega` を決める $m$ と $k$ を変えて（たとえば $k=200\ \mathrm{N/m}$）、周期がどう変わるか確かめましょう。ばねを 4 倍硬くすると、周期は何倍になるでしょうか。また、`starts` の初期条件を自分で変えて、$C=\sqrt{x_0^2+(v_0/\omega)^2}$ が、グラフの振れ幅と合うか確かめましょう。

## 減衰があると：式にもう 1 項

おもりが空気や油の中で動くと、速さに比例した抵抗がはたらきます（第11回「1階の微分方程式を解く（変数分離）」の、抵抗が速さに比例する場合と同じ形です）。抵抗の比例定数を $b$ [N·s/m]、つまり抵抗は $-b\,x'$ とすると、運動方程式は

$$
m\,x''=-kx-b\,x'
$$

です。両辺を $m$ で割って整理して

$$
x''+2\gamma x'+\omega_0^2x=0,\qquad \gamma=\frac{b}{2m},\quad \omega_0=\sqrt{\frac{k}{m}}
$$

と書きます。$\omega_0$ は、抵抗が無いときの角振動数 [rad/s] で、$\gamma$ は減衰の強さを表す定数 [1/s] です。単位は、$b/m$ が $\mathrm{(kg/s)/kg}=\mathrm{1/s}$ なので、$\gamma$ も $\mathrm{1/s}$ で、$\gamma x'$ の単位は $\mathrm{m/s^2}$、$\omega_0^2x$ と同じです。式の「2」は、後で式がきれいになるように付けてあります。

この式も線形です。さきほどと同じ手順（$x=e^{\lambda t}$ とおく）で解けます。

$$
\left(\lambda^2+2\gamma\lambda+\omega_0^2\right)e^{\lambda t}=0\qquad\Rightarrow\qquad
\lambda^2+2\gamma\lambda+\omega_0^2=0
$$

これは $\lambda$ の 2 次方程式で、解の公式から

$$
\lambda=-\gamma\pm\sqrt{\gamma^2-\omega_0^2}
$$

です。ルートの中の $\gamma^2-\omega_0^2$（高校で習う**判別式** $b^2-4ac$ を $4$ で割ったもの。この回では、これを判別式と呼びます）の符号で、解の姿が 3 つに分かれます。

```python
gam, w0 = sp.symbols("gamma omega_0", positive=True)
residual = sp.diff(trial, t, 2) + 2 * gam * sp.diff(trial, t) + w0**2 * trial
print("入れた結果:", sp.factor(residual))
print("特性方程式の解:", sp.solve(lam**2 + 2 * gam * lam + w0**2, lam))
```

### 弱い減衰（$\gamma<\omega_0$）：振動しながら小さくなる

判別式が負なら、$\sqrt{\ }$ の中が負で、$\lambda$ は複素数になります。$\omega_{\mathrm d}=\sqrt{\omega_0^2-\gamma^2}$ とおくと

$$
\lambda=-\gamma\pm i\omega_{\mathrm d},\qquad
e^{\lambda t}=e^{-\gamma t}e^{\pm i\omega_{\mathrm d}t}
$$

です。ばねのときと同じく、$e^{\pm i\omega_{\mathrm d}t}$ を $\cos$ と $\sin$ に直して、実数の一般解が出ます。

$$
x(t)=e^{-\gamma t}\left(A\cos\omega_{\mathrm d}t+B\sin\omega_{\mathrm d}t\right),\qquad
A=x_0,\quad B=\frac{v_0+\gamma x_0}{\omega_{\mathrm d}}
$$

$A$ と $B$ は、$x(0)=A$ と、$x'(0)=-\gamma A+\omega_{\mathrm d}B$ から出します。読み方は 2 つあります。

- $e^{-\gamma t}$ は、揺れの幅が $1/\gamma$ [s] ごとに $e^{-1}\approx0.37$ 倍になる**包絡線**です。第1回の $\tau$ は、$\tau=1/\gamma$ に当たります
- 揺れの角振動数は、$\omega_0$ ではなく **$\omega_{\mathrm d}=\sqrt{\omega_0^2-\gamma^2}$ に、少し小さくなります**。抵抗は、動きをにぶらせて、1 往復にかかる時間を延ばします

どれくらい小さくなるかを、$\gamma/\omega_0$ ごとに見ます。

```python
for ratio in (0.1, 0.3, 0.5, 0.9):       # γ / ω0
    print(f"γ/ω0 = {ratio}:  ω_d/ω0 = {np.sqrt(1 - ratio**2):.3f}")
```

$\gamma/\omega_0=0.1$ なら、$\omega_{\mathrm d}$ は $\omega_0$ の $0.995$ 倍で、$0.5\%$ しか違いません。第1回で「差はごくわずか」と書いたのは、このためです。$\gamma/\omega_0=0.5$ になると $0.866$ 倍（約 $13\%$ 小さい）、$0.9$ では $0.44$ 倍と、はっきり遅くなります。

### 臨界減衰（$\gamma=\omega_0$）と強い減衰（$\gamma>\omega_0$）

- **臨界減衰**（判別式が $0$）：$\lambda=-\gamma$ が重なった 1 つだけです。$e^{-\gamma t}$ だけでは解が 1 つ足りません。もう 1 つの解は $t\,e^{-\gamma t}$ で、これは、式に入れて確かめられます（下の SymPy）。一般解は $x=(A+Bt)\,e^{-\gamma t}$、初期条件からは $A=x_0$、$B=v_0+\gamma x_0$ です。振動はしません
- **強い減衰**（判別式が正）：$\lambda_{1,2}=-\gamma\pm\sqrt{\gamma^2-\omega_0^2}$ は、どちらも負の実数で、一般解は $x=a\,e^{\lambda_1t}+b\,e^{\lambda_2t}$ です。振動せず、ゆっくり戻ります。$a,\,b$ は、$a+b=x_0$、$\lambda_1a+\lambda_2b=v_0$ から決まります

```python
# 臨界減衰：t e^{-γt} も解か（γ = ω0 とおいて確かめる）
g0 = sp.symbols("g0", positive=True)
second = t * sp.exp(-g0 * t)
print("t e^{-γt} を入れた結果:", sp.simplify(sp.diff(second, t, 2) + 2 * g0 * sp.diff(second, t) + g0**2 * second))
```

結果は $0$ です。

3 つの場合を 1 つの関数にまとめて、$\omega_0=10\ \mathrm{rad/s}$ のまま、$\gamma=2,\ 10,\ 20\ \mathrm{1/s}$ で、$x_0=0.05\ \mathrm{m}$、$v_0=0$ から離したときを描きます。点は `solve_ivp` の数値解で、式と重なるかを見ます。

```python
def damped_exact(t, x0, v0, gamma, omega0):
    """x'' + 2γ x' + ω0² x = 0 の解。判別式で 3 つの場合に分ける"""
    disc = gamma**2 - omega0**2
    if np.isclose(disc, 0):                       # 臨界減衰
        return np.exp(-gamma * t) * (x0 + (v0 + gamma * x0) * t)
    if disc < 0:                                  # 弱い減衰
        wd = np.sqrt(-disc)
        return np.exp(-gamma * t) * (x0 * np.cos(wd * t) + (v0 + gamma * x0) / wd * np.sin(wd * t))
    s = np.sqrt(disc)                             # 強い減衰
    l1, l2 = -gamma + s, -gamma - s
    a = (v0 - l2 * x0) / (l1 - l2)
    b = x0 - a
    return a * np.exp(l1 * t) + b * np.exp(l2 * t)

omega0 = 10.0                    # [rad/s]
x0 = 0.05                        # [m]
t_arr = np.linspace(0, 2.0, 400)
t_dots = np.linspace(0, 2.0, 41)

fig, ax = plt.subplots(figsize=(8, 4.5))
for gamma, name, color in [(2.0, "弱い減衰 γ=2", "tab:blue"),
                           (10.0, "臨界減衰 γ=10", "tab:green"),
                           (20.0, "強い減衰 γ=20", "tab:red")]:
    ax.plot(t_arr, damped_exact(t_arr, x0, 0.0, gamma, omega0), color=color, label=name)
    sol = solve_ivp(lambda t, u: [u[1], -2 * gamma * u[1] - omega0**2 * u[0]],
                    (0, 2.0), [x0, 0.0], t_eval=t_dots, rtol=1e-10, atol=1e-12)
    ax.plot(sol.t, sol.y[0], "o", color=color, markersize=3)
    diff = np.abs(sol.y[0] - damped_exact(t_dots, x0, 0.0, gamma, omega0)).max()
    print(f"{name}：λ = {np.round(np.roots([1, 2 * gamma, omega0**2]), 3)}，式と数値の差の最大 = {diff:.1e} m")

# 弱い減衰の包絡線 ±√(A²+B²) e^{-γt}
A_, B_ = x0, (0 + 2.0 * x0) / np.sqrt(omega0**2 - 2.0**2)
ax.plot(t_arr, np.hypot(A_, B_) * np.exp(-2.0 * t_arr), "b:", lw=1)
ax.plot(t_arr, -np.hypot(A_, B_) * np.exp(-2.0 * t_arr), "b:", lw=1, label="包絡線（弱い減衰）")
ax.axhline(0, color="gray", lw=0.5)
ax.set_xlabel("時間 t [s]")
ax.set_ylabel("ずれ x [m]")
ax.legend()
plt.show()
```

線が式、点が数値解で、3 つの場合とも重なります。形を読みます。

- **弱い減衰**（$\gamma=2$）：振動しながら、包絡線に沿って小さくなる。$\lambda=-2\pm9.8i$ で、実部が減衰、虚部が振動を表す
- **臨界減衰**（$\gamma=10$）：振動しない場合の中では、いちばん速く $0$ に近づく
- **強い減衰**（$\gamma=20$）：振動しないが、$\lambda=-2.68$ と $-37.3$ のうち、ゆっくり減る方（$-2.68$）が効いて、戻るのが遅い。抵抗を強くすれば速く止まる、とは限りません

「臨界減衰が、振動しない中でいちばん速い」ことは、$\gamma\geq\omega_0$ のとき、長い時間では $e^{-(\gamma-\sqrt{\gamma^2-\omega_0^2})t}$ がゆっくり減る方の解になり、その減る速さ $\gamma-\sqrt{\gamma^2-\omega_0^2}$ が、$\gamma=\omega_0$ のとき最大（$=\omega_0$）になることから分かります（臨界減衰でも、長い時間では $e^{-\omega_0t}$ の速さで減ります）。ただし、これは「振動しない中で」の話です。少し振動して $0$ を行き過ぎてもよいなら、臨界より少し弱い減衰のほうが、「最初の 10 % 以内」のような一定の幅に早く収まることがあります（後の実例の車で、数で見ます）。

### 第1回の式と、つなぐ

第1回「この教材での AI の使い方」の $x=Ae^{-t/\tau}\cos\omega t$ は、弱い減衰の解で $B=0$ の場合です（$\gamma=1/\tau$、$\omega=\omega_{\mathrm d}$）。$B=(v_0+\gamma x_0)/\omega_{\mathrm d}=0$ は、$v_0=-\gamma x_0$、つまり最初に、中心に向かって少しだけ速さを与えたことに当たります。第1回で使った数（$A=0.10\ \mathrm{m}$、$\tau=2.0\ \mathrm{s}$、$\omega=6.0\ \mathrm{rad/s}$）で、数値解と比べます。

```python
A1, tau, omega_d = 0.10, 2.0, 6.0              # 第1回の例の数値
gamma1 = 1 / tau                               # [1/s]
omega0_1 = np.sqrt(omega_d**2 + gamma1**2)     # 抵抗が無いときの角振動数 [rad/s]
print(f"γ = {gamma1} 1/s,  ω0 = {omega0_1:.4f} rad/s（ω_d = {omega_d} より {100 * (omega0_1 / omega_d - 1):.2f} % 大きい）")

t_first = np.linspace(0, 10, 1001)
sol = solve_ivp(lambda t, u: [u[1], -2 * gamma1 * u[1] - omega0_1**2 * u[0]],
                (0, 10), [A1, -gamma1 * A1], t_eval=t_first, rtol=1e-10, atol=1e-12)
first_formula = A1 * np.exp(-t_first / tau) * np.cos(omega_d * t_first)
print(f"第1回の式と数値解の差の最大 = {np.abs(sol.y[0] - first_formula).max():.1e} m")
```

差はほぼ $0$ です。第1回の式は、この回の式の特別な場合でした。ふつうに「そっと離す」（$v_0=0$）ときは、$B=\gamma x_0/\omega_{\mathrm d}$ の項が加わります。ただし、$\gamma\ll\omega_{\mathrm d}$ なら、この項は小さい補正です。

## 外から揺らすと：強制振動と共振

最後に、右辺に、外から周期的な力を加えた式を見ます。ばねのおもりを、手で周期的に揺らすような状況です。質量あたりの力の大きさを $F$ [m/s²]（力 [N] を質量 [kg] で割ったもの）、揺らす角振動数を $\omega$ [rad/s] として

$$
x''+2\gamma x'+\omega_0^2x=F\cos\omega t
$$

です。左辺は、さきほどと同じ線形の式です。右辺が $0$ でないので、解は、「右辺を $0$ にした式の一般解」（さきほどの減衰振動。時間とともに消えます）に「右辺に合う特別な解」を足した形になります。左辺が線形なので、右辺が $0$ になる解と、右辺が $F\cos\omega t$ になる解を足すと、右辺は $0+F\cos\omega t$ となり、やはりこの式の解だからです。十分に時間がたつと、減衰振動の部分は消え、**揺らす振動数と同じ振動数で揺れる解**だけが残ります。これを**定常解**といいます。

第12回「複素数と、指数関数と三角関数をつなぐ式（オイラーの公式）」の方法が、ここで効きます。$F\cos\omega t=\mathrm{Re}\,[F e^{i\omega t}]$ なので、式が線形（係数が実数）であることを使って、複素数の解 $z=Ze^{i\omega t}$（$Z$ は複素振幅）を求めて、最後に実部をとります。$z$ を入れると、微分は $i\omega$ を掛けるだけなので

$$
\left(-\omega^2+2i\gamma\omega+\omega_0^2\right)Z\,e^{i\omega t}=F\,e^{i\omega t}
\qquad\Rightarrow\qquad
Z=\frac{F}{\omega_0^2-\omega^2+2i\gamma\omega}
$$

で、微分方程式が、$Z$ についての代数の式に変わります。振幅は $|Z|$、位相は $Z$ の偏角です。

$$
|Z|=\frac{F}{\sqrt{\left(\omega_0^2-\omega^2\right)^2+4\gamma^2\omega^2}},\qquad
x_{\text{定常}}(t)=\mathrm{Re}\left[Ze^{i\omega t}\right]=|Z|\cos(\omega t-\delta)
$$

$\delta$ は、揺らす力に対する、揺れの**遅れ**の角 [rad] で、$Z=|Z|e^{-i\delta}$（$Z$ の偏角が $-\delta$）です。単位を確かめると、$|Z|$ は $\mathrm{(m/s^2)/(1/s^2)}=\mathrm m$ です。これを、`solve_ivp` で、最初は静止した状態から数値で解いた結果と比べます。

```python
def steady_state(t, F, gamma, omega0, omega):
    """強制振動の定常解 Re[Z e^{iωt}]"""
    Z = F / (omega0**2 - omega**2 + 2j * gamma * omega)
    return np.real(Z * np.exp(1j * omega * t))

# SymPy：複素数の解 Z e^{iωt} が式を満たすか
Fs, ws = sp.symbols("F omega", positive=True)
Z = Fs / (w0**2 - ws**2 + 2 * sp.I * gam * ws)
z = Z * sp.exp(sp.I * ws * t)
print("z'' + 2γ z' + ω0² z - F e^{iωt} =",
      sp.simplify(sp.diff(z, t, 2) + 2 * gam * sp.diff(z, t) + w0**2 * z - Fs * sp.exp(sp.I * ws * t)))

omega0_f, gamma_f, F = 5.0, 0.5, 1.0     # [rad/s], [1/s], [m/s^2]
omega_drive = 4.0                         # 揺らす角振動数 [rad/s]
t_f = np.linspace(0, 40, 4001)
sol = solve_ivp(lambda t, u: [u[1], F * np.cos(omega_drive * t) - 2 * gamma_f * u[1] - omega0_f**2 * u[0]],
                (0, 40), [0.0, 0.0], t_eval=t_f, rtol=1e-10, atol=1e-12)
x_ss = steady_state(t_f, F, gamma_f, omega0_f, omega_drive)
late = t_f > 30
print(f"30 s 以降の、数値解と定常解の差の最大 = {np.abs(sol.y[0][late] - x_ss[late]).max():.1e} m")
print(f"はじめの 0〜5 s の差の最大 = {np.abs(sol.y[0][t_f < 5] - x_ss[t_f < 5]).max():.3f} m（減衰振動の部分が残っている）")
```

SymPy の結果が $0$ なら、$Z$ の式は正しいです。数値解は、はじめは定常解からずれていますが（減衰振動の部分が残っているため）、時間がたつとその部分が $e^{-\gamma t}$ で消え、定常解にぴたりと重なります。

次に、揺らす角振動数 $\omega$ を変えて、定常解の振幅 $|Z|$ を描きます。

```python
omega_scan = np.linspace(0.01, 10, 2000)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
ax1.plot(t_f[t_f <= 20], sol.y[0][t_f <= 20], label="数値解（静止から出発）")
ax1.plot(t_f[t_f <= 20], x_ss[t_f <= 20], "r--", label="定常解")
ax1.set_xlabel("時間 t [s]")
ax1.set_ylabel("ずれ x [m]")
ax1.set_title(f"ω={omega_drive} rad/s で揺らしたとき")
ax1.legend(fontsize=8)

for gamma_s in (0.25, 0.5, 1.0, 2.0):
    amp = F / np.sqrt((omega0_f**2 - omega_scan**2)**2 + 4 * gamma_s**2 * omega_scan**2)
    ax2.plot(omega_scan, amp, label=f"γ = {gamma_s} 1/s")
    print(f"γ = {gamma_s}:  最大の振幅 = {amp.max():.4f} m  （ω = {omega_scan[amp.argmax()]:.3f} rad/s）")
ax2.axvline(omega0_f, color="gray", ls=":")
ax2.set_xlabel("揺らす角振動数 ω [rad/s]")
ax2.set_ylabel("定常解の振幅 |Z| [m]")
ax2.set_title("共振曲線（点線は ω0）")
ax2.legend(fontsize=8)
plt.show()
```

右の図が**共振**です。揺らす角振動数が、おもり自身の $\omega_0$ に近づくと、振幅が大きな山になります。山の高さと位置は、式から読めます。

- ずれの振幅 $|Z|$ の山の位置は、$\omega_{\mathrm r}=\sqrt{\omega_0^2-2\gamma^2}$（$\gamma<\omega_0/\sqrt2$ のとき。$\gamma$ が大きいと、山はなくなり、$\omega=0$ が最大）。$\omega_0$ より少し低く、減衰が弱いと、ほぼ $\omega_0$。上の出力の山の位置（$\gamma=2$ で約 $4.12\ \mathrm{rad/s}$ など）も、この式と合う
- 山の高さは、減衰が弱いとき、おおよそ $F/(2\gamma\omega_0)$。減衰が半分になれば、ほぼ 2 倍になる
- $\omega\to0$（ゆっくり揺らす）では、振幅は $F/\omega_0^2$ [m]。力に合わせて、ゆっくりばねが伸び縮みするだけ

$\gamma=0.25\ \mathrm{1/s}$ のとき、ゆっくり揺らしたときの変位 $F/\omega_0^2=0.04\ \mathrm m$ に対して、共振の山の高さはおよそ $0.40\ \mathrm m$（10 倍）です。力の大きさは同じでも、**振動数を合わせるだけで揺れが 10 倍になる**ことが分かります。

導出の詳しいところ（山の位置の導出、位相の遅れ、エネルギーの出入り、減衰が無いときに揺れが増え続けること）は、教材3「振動と波」第5回「外から揺らす振動と共振」で、じっくり扱います。減衰振動の側は、教材3「振動と波」第4回「だんだん弱まる振動（減衰振動）」で、エネルギーの減り方や、何回振れるかを表す Q 値まで進みます。

### やってみよう

`omega_drive` を $2$、$5$、$8\ \mathrm{rad/s}$ に変えて、数値解の揺れの大きさ（定常になったあと）がどう変わるか、描いて確かめましょう（積分の時間は $40\ \mathrm s$ のままで十分です）。$\omega=5$ では、揺れが一番大きく、$0$ から少しずつ育って定常に近づくこと（近づくまでの目安は $1/\gamma=2\ \mathrm s$ の数倍）も見てください。ほかの値では、はじめに大きさが波打つ揺れ（減衰振動の部分と定常解の重なり）が見え、それが消えていきます。

## 実例：車のサスペンションと、ブランコや建物の揺れ

**車のサスペンション。** 車体はばね（コイルばね）で支えられていて、その横に、速さに比例した抵抗を出すダンパー（ショックアブソーバー）が付いています。1 つの車輪が受け持つ車体の質量を $m=300\ \mathrm{kg}$、ばね定数を $k=2.0\times10^4\ \mathrm{N/m}$ と置く、ごく簡単なモデルで考えます（乗用車でよくある大きさに合わせて決めた、おおよその数です。タイヤのばねや車輪の質量は無視しています）。

臨界減衰になる $b$ は、$\gamma=\omega_0$ から $b_{\mathrm c}=2\sqrt{km}$ です。実際の $b$ が臨界の何倍かを**減衰比** $\zeta=b/b_{\mathrm c}=\gamma/\omega_0$ と呼ぶことにして、車体を手で $0.05\ \mathrm m$ 押し下げて、ぱっと離したとき（$x_0=0.05\ \mathrm m$、$v_0=0$。押し下げた向きを正とします）の戻り方を、$\zeta=0.05$（ダンパーが抜けた状態）、$0.3$、$1.0$（臨界）で比べます。

```python
m_car, k_car = 300.0, 2.0e4               # [kg], [N/m]
omega0_car = np.sqrt(k_car / m_car)       # [rad/s]
b_crit = 2 * np.sqrt(k_car * m_car)       # 臨界減衰になる b [N·s/m]
print(f"ω0 = {omega0_car:.2f} rad/s（{omega0_car / (2 * np.pi):.2f} Hz）,  臨界減衰の b = {b_crit:.0f} N·s/m")

t_car = np.linspace(0, 6, 3000)           # [s]
x0_car = 0.05                             # 最初のずれ [m]

fig, ax = plt.subplots(figsize=(8, 4.5))
for zeta in (0.05, 0.3, 1.0):
    gamma_car = zeta * omega0_car                  # γ = ζ ω0
    x_car = damped_exact(t_car, x0_car, 0.0, gamma_car, omega0_car)
    crossings = int(np.sum(x_car[:-1] * x_car[1:] < 0))      # 0 を横切った回数
    above = np.nonzero(np.abs(x_car) > 0.1 * x0_car)[0].max()   # 最後に 10 % を超えたところ
    print(f"ζ = {zeta:4.2f}（b = {zeta * b_crit:6.0f} N·s/m）：0 を横切る回数 {crossings} 回，"
          f"ずれが最初の 10 % 以下に収まる時刻 {t_car[above + 1]:.2f} s")
    ax.plot(t_car, x_car * 100, label=f"ζ = {zeta}")
ax.axhline(0, color="gray", lw=0.5)
ax.set_xlabel("時間 t [s]")
ax.set_ylabel("ずれ x [cm]")
ax.legend()
plt.show()

# 弱い減衰で、1 往復ごとに揺れの幅が何倍になるか：exp(-γ T_d)
zeta = 0.3
gamma_car = zeta * omega0_car
omega_d_car = np.sqrt(omega0_car**2 - gamma_car**2)
print(f"ζ = 0.3：1 往復で幅が {np.exp(-gamma_car * 2 * np.pi / omega_d_car):.3f} 倍")
```

$\omega_0\approx8.2\ \mathrm{rad/s}$（約 $1.3\ \mathrm{Hz}$）です。$\zeta=0.05$ では、車体が何度も上下して、10 % 以下に収まるまで約 $5.5\ \mathrm s$ かかります。$\zeta=1$（臨界）では、振動せず、約 $0.5\ \mathrm s$ で収まります。$\zeta=0.3$ では、1 往復で幅が約 $0.14$ 倍になり、約 $0.9\ \mathrm s$ で収まります。なお、臨界より少し弱い $\zeta=0.6$ にすると、$0$ を行き過ぎますが（行き過ぎは最大で最初の約 $9\ \%$）、10 % 以内に収まるのは約 $0.3\ \mathrm s$ と、臨界より早くなります（`zeta` の値を足して確かめられます）。「臨界がいちばん速い」のは、振動しない中での話です。

では、なぜ臨界にしないのでしょうか。収まりの速さのほかに、乗り心地があるからです。ダンパーの力は速さに比例するので、硬くしすぎると、路面の細かい凹凸や段差でタイヤが急に動いたときに、大きな力がダンパーを通して車体に伝わり、乗り心地が悪くなります。乗用車では、臨界の 2〜4 割程度（$\zeta=0.2\sim0.4$ くらい）にするのが、収まりの速さと乗り心地の折り合いとして、よく使われる目安とされています（車種や設計の考え方で違います）。ここでの計算は、そのうち、収まりの速さだけを見たものです。

**ブランコ。** ブランコは、小さな振れ（第6回の近似）では、振り子の単振動です。長さ $L=3\ \mathrm m$ なら、$\omega_0=\sqrt{g/L}$ から周期は約 $3.5\ \mathrm s$ です。ここでは、乗っている人ではなく、**後ろに立つ人が外から周期的に押す**場面を考えます（乗っている人が自分でこいで揺れを大きくするのは、体を上げ下げして振り子の長さを変える、別の仕組みです）。揺れの周期に合わせて押すと、少しの力でも大きく揺れます。共振です。押す周期がずれると、力が運動と逆向きになる時間が出て、振幅は大きくなりません。下では、押す力を、なめらかな $F\cos\omega t$ と見なし、減衰比を $\zeta=0.02$（ごく弱い減衰）と仮に置いて計算します。

```python
L_swing = 3.0                                         # 鎖の長さ [m]
omega0_s = np.sqrt(constants.g / L_swing)             # [rad/s]
print(f"周期 T = {2 * np.pi / omega0_s:.2f} s")

zeta_s = 0.02                                          # 減衰比（ごく弱い）
gamma_s = zeta_s * omega0_s
for ratio in (1.0, 0.9, 1.1):                          # 押す振動数 / ブランコの振動数
    om = ratio * omega0_s
    amp = 1 / np.sqrt((omega0_s**2 - om**2)**2 + 4 * gamma_s**2 * om**2)   # F = 1 のときの振幅
    print(f"押す振動数 = {ratio} × ω0:  振幅はゆっくり押したとき（1/ω0²）の {amp * omega0_s**2:.1f} 倍")
```

ブランコの振動数に合わせて押すと、同じ大きさの力をゆっくり（$\omega\to0$）かけたときの約 $25$ 倍（$=1/(2\zeta)$）の振幅になります。振動数が 1 割ずれるだけで、約 $5$ 倍に落ちます。なお、実際に背中を押すのは、なめらかな $\cos$ ではなく短い一押しの繰り返しです。毎回同じタイミングで押せば、その一押しの列はブランコの振動数の成分を含むので、同じように共振します（2 往復に 1 回押しても揺れが育つのは、このためです）。また、振れが大きくなると $\sin\theta\approx\theta$ の近似が崩れるので、この計算は小さな振れの範囲の目安です。

**建物の揺れ。** 建物も、全体が、ばねとおもりのように揺れます。高い建物ほどゆっくり揺れ、固有の周期（その建物が自然に揺れる周期）が長くなります。地震の揺れに、建物の固有周期に近い周期の成分が多く含まれると、共振で大きく揺れます。周期の長い地震の揺れ（長周期地震動）が、高層ビルで問題にされるのは、このためです。揺れを抑えるために、建物の中に、ダンパーなどで減衰を足す制震の工夫があります。この回の式でいえば、$\gamma$ を大きくして、共振の山を低くする工夫です。

## 例題

### 問1：ばねの運動を式で解く（値を変えるだけ）

質量 $m=0.20\ \mathrm{kg}$ のおもりを、ばね定数 $k=80\ \mathrm{N/m}$ のばねにつけます。

(1) $\omega$ [rad/s] と周期 $T$ [s] を求めてください。
(2) 最初に $0.03\ \mathrm m$ 引っ張って静かに離したとき（$x_0=0.03\ \mathrm m$、$v_0=0$）の $x(t)$ の式を書き、$0\le t\le1\ \mathrm s$ のグラフを描いてください。
(3) 同じばねを、静止しているつりあいの位置から、速さ $0.6\ \mathrm{m/s}$ で叩いたとき（$x_0=0$、$v_0=0.6\ \mathrm{m/s}$）の $x(t)$ を式にして、$\mathrm{solve\_ivp}$ の数値解と重ねてください。振幅は何 m ですか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。x'' = -ω² x の一般解 A cos ωt + B sin ωt で、x(0) = 0 と x'(0) = v0 から A と B はどう決まりますか」

### 問2：$C\cos(\omega t+\varphi)$ の形にする（コードを少し変える）

$\omega=10\ \mathrm{rad/s}$ のばねで、最初の位置が $x_0=0.02\ \mathrm m$、最初の速度が $v_0=0.30\ \mathrm{m/s}$ です。

(1) $A$ と $B$ を求めてください。
(2) $x(t)=C\cos(\omega t+\varphi)$ の $C$ [m] と $\varphi$ [rad] を求めてください。$\varphi$ は `np.arctan2` で出します。
(3) 最初に、ずれが最大になる時刻 $t_1$ [s]（$\omega t_1+\varphi=0$ のとき）と、そのときのずれを求め、`solve_ivp` の数値解で確かめてください。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。A cos ωt + B sin ωt = C cos(ωt + φ) とおいたとき、加法定理で A と B を C と φ で書くとどうなりますか。φ の符号はどう決まりますか」

### 問3：減衰の 3 つの場合を見分ける（自分で考える）

質量 $m=2\ \mathrm{kg}$、ばね定数 $k=200\ \mathrm{N/m}$ のばねのおもりに、抵抗 $-b\,x'$ がはたらきます。$b=8,\ 40,\ 60\ \mathrm{N\cdot s/m}$ の 3 つを考えます。

(1) それぞれの $\gamma=b/(2m)$ [1/s] を出し、弱い減衰・臨界減衰・強い減衰のどれか、特性方程式の判別式から答えてください。
(2) それぞれの特性方程式の解 $\lambda$ を出してください。弱い減衰のときは、揺れの角振動数 $\omega_{\mathrm d}$ [rad/s] と周期 [s] も出してください。
(3) $x_0=0.10\ \mathrm m$、$v_0=0$ から離したときの $x(t)$ を、3 つ重ねてグラフにし（$0\le t\le1.5\ \mathrm s$）、`solve_ivp` の数値解と合うかを確かめてください。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。x'' + 2γ x' + ω0² x = 0 の特性方程式の判別式は何で、その符号で解の姿がどう変わりますか。m x'' = -kx - b x' から γ と ω0 をどう出しますか」

### 問4：共振を読む（自分で考える）

$x''+2\gamma x'+\omega_0^2x=F\cos\omega t$ で、$\omega_0=5\ \mathrm{rad/s}$、$\gamma=0.25\ \mathrm{1/s}$、$F=1\ \mathrm{m/s^2}$ とします。

(1) ゆっくり揺らしたとき（$\omega\to0$）の振幅 [m] を出してください。
(2) $\omega=\omega_0$ のときの定常解の振幅 $|Z|$ [m] を、式から出してください。(1) の何倍ですか。
(3) $\omega=\omega_0$ で揺らし、静止した状態から `solve_ivp` で $60\ \mathrm s$ まで数値に解いて、最後の $5\ \mathrm s$ の最大値が、(2) と合うか確かめてください。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。強制振動の定常解の振幅 F / √((ω0² - ω²)² + 4γ²ω²) に、ω = ω0 を入れると、どう簡単になりますか」

## この回のポイント

- 線形の式 $x''+\omega^2x=0$ は、$x=e^{\lambda t}$ とおくと、特性方程式 $\lambda^2=-\omega^2$（代数の方程式）になり、$\lambda=\pm i\omega$。オイラーの公式で、実数の一般解 $A\cos\omega t+B\sin\omega t=C\cos(\omega t+\varphi)$ が出る。2 階なので定数が 2 つあり、最初の位置と速度で決まる（$A=x_0$、$B=v_0/\omega$）。線形なので、解を足しても定数倍しても解（重ね合わせ）。線形でない式では成り立たない
- 減衰のある式 $x''+2\gamma x'+\omega_0^2x=0$ は、特性方程式 $\lambda=-\gamma\pm\sqrt{\gamma^2-\omega_0^2}$ の判別式で 3 つに分かれる：弱い減衰（$\gamma<\omega_0$、$e^{-\gamma t}$ で小さくなりながら、角振動数 $\omega_{\mathrm d}=\sqrt{\omega_0^2-\gamma^2}$ で振動）、臨界減衰（$\gamma=\omega_0$、$(A+Bt)e^{-\gamma t}$、振動しない中では最速）、強い減衰（$\gamma>\omega_0$、2 つの指数関数、振動せずゆっくり戻る）。第1回の $Ae^{-t/\tau}\cos\omega t$ は、$\gamma=1/\tau$ の弱い減衰の解
- 外から $F\cos\omega t$ で揺らすと、十分たった後は同じ振動数の定常解 $|Z|\cos(\omega t-\delta)$（$Z=F/(\omega_0^2-\omega^2+2i\gamma\omega)$）になり、$\omega$ が $\omega_0$ に近いと振幅が大きな山（共振）になる。山の高さは、減衰が弱いほど高い（おおよそ $F/(2\gamma\omega_0)$）。式で解けたものは、`solve_ivp` と照らして確かめる

## 解答

### 問1の解答

```python
m1, k1 = 0.20, 80.0                       # [kg], [N/m]
w1 = np.sqrt(k1 / m1)                     # [rad/s]
print(f"(1) ω = {w1:.1f} rad/s,  T = {2 * np.pi / w1:.4f} s")

t1 = np.linspace(0, 1, 500)
xa = spring_exact(t1, 0.03, 0.0, w1)      # (2)
xb = spring_exact(t1, 0.0, 0.6, w1)       # (3)

sol_b = solve_ivp(lambda t, u: [u[1], -w1**2 * u[0]], (0, 1), [0.0, 0.6], t_eval=t1, rtol=1e-10, atol=1e-12)
print(f"(3) 式と数値解の差の最大 = {np.abs(sol_b.y[0] - xb).max():.1e} m,  振幅 = {np.abs(xb).max():.4f} m")

fig, ax = plt.subplots()
ax.plot(t1, xa, label="(2) x0=0.03 m, v0=0")
ax.plot(t1, xb, label="(3) x0=0, v0=0.6 m/s（式）")
ax.plot(t1[::20], sol_b.y[0][::20], "o", color="tab:orange", markersize=4, label="(3) solve_ivp")
ax.set_xlabel("時間 t [s]")
ax.set_ylabel("ずれ x [m]")
ax.legend(fontsize=8)
plt.show()
```

(1) $\omega=\sqrt{80/0.20}=\sqrt{400}=20\ \mathrm{rad/s}$、周期は $T=2\pi/20\approx0.314\ \mathrm s$ です。

(2) $A=x_0=0.03\ \mathrm m$、$B=v_0/\omega=0$ で、$x(t)=0.03\cos(20t)\ \mathrm m$ です。

(3) $A=0$、$B=0.6/20=0.03\ \mathrm m$ なので、$x(t)=0.03\sin(20t)\ \mathrm m$、振幅は $0.03\ \mathrm m$ です。(2) と同じ振幅で、位相だけが $\pi/2$ ずれた運動になっています。数値解とも、ほぼ丸め誤差の程度で一致します。速さの最大値が $\omega\times0.03=0.6\ \mathrm{m/s}$ で、最初に与えた速さと合うことも、確かめになります。

### 問2の解答

```python
w2 = 10.0                      # [rad/s]
x0_2, v0_2 = 0.02, 0.30        # [m], [m/s]

A2, B2 = x0_2, v0_2 / w2
C2 = np.hypot(A2, B2)
phi2 = np.arctan2(-B2, A2)
print(f"(1) A = {A2} m,  B = {B2} m")
print(f"(2) C = {C2:.4f} m,  φ = {phi2:.4f} rad")

t_max = -phi2 / w2             # ω t + φ = 0 となる時刻
print(f"(3) 最初に最大になる時刻 t1 = {t_max:.4f} s,  そのときの x = {C2 * np.cos(w2 * t_max + phi2):.4f} m")

t2 = np.linspace(0, 1, 2001)
sol2 = solve_ivp(lambda t, u: [u[1], -w2**2 * u[0]], (0, 1), [x0_2, v0_2], t_eval=t2, rtol=1e-10, atol=1e-12)
i = sol2.y[0][:400].argmax()   # 最初の山（0〜0.2 s の中）
print(f"    数値解の最初の山：t = {t2[i]:.4f} s,  x = {sol2.y[0][i]:.4f} m")
```

(1) $A=x_0=0.02\ \mathrm m$、$B=v_0/\omega=0.30/10=0.03\ \mathrm m$ です。

(2) $C=\sqrt{0.02^2+0.03^2}=\sqrt{0.0013}\approx0.0361\ \mathrm m$、$\varphi=\mathrm{atan2}(-B,\,A)=\mathrm{atan2}(-0.03,\,0.02)\approx-0.983\ \mathrm{rad}$（約 $-56^\circ$）です。$B>0$ なので、$\varphi$ は負になります。

(3) $\omega t_1+\varphi=0$ より $t_1=-\varphi/\omega\approx0.0983\ \mathrm s$ で、そのときのずれは振幅の $C\approx0.0361\ \mathrm m$ です。数値解の最初の山も、約 $0.098\ \mathrm s$、約 $0.0361\ \mathrm m$ で、合います。最初に右向きの速さがあるので、右に少し動いてから戻ります。

### 問3の解答

```python
m3, k3 = 2.0, 200.0
omega0_3 = np.sqrt(k3 / m3)                 # 10 rad/s
t3 = np.linspace(0, 1.5, 600)
t3_dots = np.linspace(0, 1.5, 31)

fig, ax = plt.subplots(figsize=(8, 4.5))
for b3 in (8.0, 40.0, 60.0):
    g3 = b3 / (2 * m3)
    disc = g3**2 - omega0_3**2
    kind = "弱い" if disc < 0 else ("臨界" if np.isclose(disc, 0) else "強い")
    lam3 = np.roots([1, 2 * g3, omega0_3**2])
    msg = f"b = {b3:4.0f}：γ = {g3:4.1f} 1/s，判別式 = {disc:+7.1f}，{kind}減衰，λ = {np.round(lam3, 3)}"
    if disc < 0:
        wd3 = np.sqrt(-disc)
        msg += f"，ω_d = {wd3:.3f} rad/s，周期 = {2 * np.pi / wd3:.3f} s"
    print(msg)

    ax.plot(t3, damped_exact(t3, 0.10, 0.0, g3, omega0_3), label=f"b = {b3:.0f}（{kind}減衰）")
    s3 = solve_ivp(lambda t, u: [u[1], -2 * g3 * u[1] - omega0_3**2 * u[0]], (0, 1.5), [0.10, 0.0],
                   t_eval=t3_dots, rtol=1e-10, atol=1e-12)
    ax.plot(s3.t, s3.y[0], "o", markersize=3, color=ax.lines[-1].get_color())
    print(f"        式と数値解の差の最大 = {np.abs(s3.y[0] - damped_exact(t3_dots, 0.10, 0.0, g3, omega0_3)).max():.1e} m")

ax.axhline(0, color="gray", lw=0.5)
ax.set_xlabel("時間 t [s]")
ax.set_ylabel("ずれ x [m]")
ax.legend()
plt.show()
```

(1) $\omega_0=\sqrt{200/2}=10\ \mathrm{rad/s}$ で、$\gamma=b/(2m)$ は $b=8,\,40,\,60$ に対して $2,\ 10,\ 15\ \mathrm{1/s}$ です。判別式 $\gamma^2-\omega_0^2$ は $4-100=-96$（負）、$100-100=0$、$225-100=125$（正）なので、順に、弱い減衰、臨界減衰、強い減衰です。臨界になる $b$ は $2\sqrt{km}=2\sqrt{400}=40\ \mathrm{N\cdot s/m}$ で、$b=40$ と合います。

(2) $b=8$：$\lambda=-2\pm i\sqrt{96}\approx-2\pm9.80i$、$\omega_{\mathrm d}\approx9.80\ \mathrm{rad/s}$、周期 $2\pi/\omega_{\mathrm d}\approx0.641\ \mathrm s$（抵抗が無いときの $0.628\ \mathrm s$ より、少し長い）。$b=40$：$\lambda=-10$（重解）。$b=60$：$\lambda=-15\pm\sqrt{125}\approx-3.82,\ -26.2$（どちらも負の実数）。

(3) 式と数値解の差は、どれも丸め誤差の程度です。弱い減衰では、振動しながら小さくなり、臨界と強い減衰では振動しません。強い減衰（$b=60$）は、臨界より、$0$ に戻るのが遅いことも、グラフに出ます。

### 問4の解答

```python
w04, g4, F4 = 5.0, 0.25, 1.0

static = F4 / w04**2                                                  # (1)
at_res = F4 / np.sqrt((w04**2 - w04**2)**2 + 4 * g4**2 * w04**2)      # (2)
print(f"(1) ω→0 の振幅 = {static:.4f} m")
print(f"(2) ω=ω0 の振幅 = {at_res:.4f} m（= F/(2γω0) = {F4 / (2 * g4 * w04):.4f} m），(1) の {at_res / static:.1f} 倍")

t4 = np.linspace(0, 60, 12001)
s4 = solve_ivp(lambda t, u: [u[1], F4 * np.cos(w04 * t) - 2 * g4 * u[1] - w04**2 * u[0]],
               (0, 60), [0.0, 0.0], t_eval=t4, rtol=1e-10, atol=1e-12)
print(f"(3) 最後の 5 s の最大値 = {np.abs(s4.y[0][t4 > 55]).max():.4f} m")

fig, ax = plt.subplots()
ax.plot(t4, s4.y[0])
ax.set_xlabel("時間 t [s]")
ax.set_ylabel("ずれ x [m]")
plt.show()
```

(1) $\omega\to0$ では、$|Z|=F/\omega_0^2=1/25=0.04\ \mathrm m$ です。

(2) $\omega=\omega_0$ では、$(\omega_0^2-\omega^2)$ が $0$ になり、$|Z|=F/(2\gamma\omega_0)=1/(2\times0.25\times5)=0.4\ \mathrm m$ です。(1) の 10 倍で、ちょうど $\omega_0/(2\gamma)$ 倍になっています。

(3) 数値解は、はじめは $0$ から出発して揺れが少しずつ大きくなり、時間がたつと一定の大きさに近づきます。最後の $5\ \mathrm s$ の最大値は、(2) の $0.4\ \mathrm m$ と合います。近づくまでの目安の時間は、$1/\gamma=4\ \mathrm s$ で、$60\ \mathrm s$ の頃は、ほぼ定常です。

次の回：第14回「変数が2つ以上の関数と偏微分」
