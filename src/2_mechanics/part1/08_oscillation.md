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

# 教材2「力学」第1部 第8回　ばねにつけたおもりの振動（単振動）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/2_mechanics/part1/08_oscillation.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

## この回でできるようになること

- ばねにつけたおもりの運動方程式 $m\,d^2x/dt^2 = -kx$ の解 $x = A\cos(\omega t + \varphi)$ を、式に代入して確かめ、角振動数 $\omega = \sqrt{k/m}$・周期 $T = 2\pi/\omega$・振動数 $f = 1/T$ を、数と単位つきで求められる
- 振幅 $A$ と初期位相 $\varphi$ が、初めの位置と速度で決まることを使って、与えられた初期条件の振動を式で書ける。周期が振幅によらないことを、数値計算で確かめられる
- 鉛直につるしたばねの振動が、つりあいの位置のまわりで同じ形の振動になることを説明できる。車のサスペンションなど身近な振動の周期を見積もれる

## 先に済ませておく回

第2回「位置・速度・加速度（数学：微分で動きを表す）」（微分と加速度）、第4回「運動の3つの法則（力と加速度）」（運動方程式）、第5回「いろいろな力（重力・垂直抗力・摩擦・ばねの力）」（フックの法則 $F = -kx$ と、成り立つ範囲）、第6回「運動方程式をコンピュータで解く」（`solve_ivp`、ばねのおもりのエネルギー）。

## ばねのおもりは、行ったり来たりする

なめらかな水平の台の上で、ばねの片方を壁につなぎ、もう片方におもりをつけます。おもりを引っ張って手を放すと、おもりは行ったり来たりを繰り返します。ブランコ、時計の振り子、車のサスペンション、ギターの弦と、世の中には「同じところを行ったり来たりする運動」（**振動**）があふれています。その一番簡単な形が、この回の**単振動**です。

第6回「運動方程式をコンピュータで解く」では、この運動を、オイラー法で少しずつ計算しました。この回では、運動方程式を、式のまま解きます。式で解けると、周期や振幅のような「運動の性格」が、一目で分かります。

## 運動方程式を立てる

ばねの自然の長さ（力が働いていないときの長さ）のときのおもりの位置を原点にとり、ばねが伸びる向きを正とします。位置 $x$ が、そのままばねの伸びです。第5回「いろいろな力（重力・垂直抗力・摩擦・ばねの力）」のフックの法則から、ばねの力は $-kx$ です（$k$ はばね定数、単位 $\mathrm{N/m}$）。水平の台がなめらかなら、重力と垂直抗力はつりあい、水平に働く力はばねの力だけです。運動方程式 $ma = F$ に、加速度 $a = d^2x/dt^2$ を入れると

$$m\frac{d^2x}{dt^2} = -kx$$

です。$x$ の「2階微分」（2回微分したもの）が、$x$ そのものに比例して、符号が逆になっています。これを満たす関数 $x(t)$ を探します。

言葉で言うと、「位置を2回微分すると、もとの位置にマイナスの定数を掛けたものに戻る」関数です。そんな関数に、心当たりはあるでしょうか。

## 数学：三角関数の微分（急ぎ足）

答えは $\cos$ と $\sin$ です。次の関係を使います（角度は、度ではなく**ラジアン**で測ります。$180^\circ = \pi\ \mathrm{rad}$ です）。

$$\frac{d}{dt}\cos t = -\sin t,\qquad \frac{d}{dt}\sin t = \cos t$$

$\cos$ を微分すると $-\sin$、$\sin$ を微分すると $\cos$ で、入れ替わって、$\cos$ から出てくるときに符号がつきます。2回微分すると、$\cos t \to -\sin t \to -\cos t$ で、もとの $\cos t$ に戻って、マイナスがつきます。まさに、探している性質です。

なぜこうなるかは、グラフで見ると分かります。$\cos t$ のグラフは、$t = 0$ の山の頂上では傾きが $0$ で、そこから下り坂になり、$t = \pi/2$（$\cos$ が $0$ を横切るところ）で一番急に下ります。その傾きの変わり方が、ちょうど $-\sin t$ の形になっています。一番急なところの傾きがちょうど $-1$ になるのは、角度をラジアンで測ったときだけです（小さい角 $h$ で $\sin h \approx h$ となるのがラジアンだからです。この式の導出は、ここでは結果だけ使います）。角度を度で測ると、$\dfrac{d}{dt}\cos t = -\dfrac{\pi}{180}\sin t$ のように余計な係数が付きます。NumPy の `np.cos` も、ラジアンで計算します。

$\cos$ の中が $\omega t$ のように定数倍になっているときは、中身が $\omega$ 倍の速さで進むので、変わる速さ（微分）も $\omega$ 倍になります。これを**連鎖律**（合成関数の微分：中身を微分した分を掛ける）といいます。

$$\frac{d}{dt}\cos(\omega t) = -\omega\sin(\omega t)$$

SymPy で微分し、また、数値の微分（微小な差分）とも比べて確かめます。

```python
import numpy as np
import sympy as sp

t, w = sp.symbols("t omega", positive=True)

print("d/dt cos(t)       =", sp.diff(sp.cos(t), t))
print("d/dt sin(t)       =", sp.diff(sp.sin(t), t))
print("d/dt cos(omega t) =", sp.diff(sp.cos(w * t), t))

# 数値の微分：中心差分 (f(t+h) - f(t-h)) / (2h) が、-sin(t) に近いか
t0 = 1.0
h = 1.0e-5
numerical = (np.cos(t0 + h) - np.cos(t0 - h)) / (2 * h)
print("t = 1 での数値の微分:", numerical, "、-sin(1) =", -np.sin(t0))
```

SymPy の結果は、上の公式のとおりです。数値の微分も $-\sin 1 = -0.8415\ldots$ に合います（ここでの $t = 1$ は $1\ \mathrm{rad}$、約 $57^\circ$ です）。

## 解を代入して確かめる

解の形を $x(t) = A\cos(\omega t + \varphi)$ と置いてみます。$A$、$\omega$、$\varphi$ は定数です。これを運動方程式に代入して、満たす条件を探します。連鎖律で微分すると、速度と加速度は

$$v = \frac{dx}{dt} = -A\omega\sin(\omega t + \varphi),\qquad a = \frac{d^2x}{dt^2} = -A\omega^2\cos(\omega t + \varphi) = -\omega^2 x$$

です。運動方程式 $m a = -kx$ に代入すると、$-m\omega^2 x = -kx$ で、$x$ が $0$ でないときは

$$\omega^2 = \frac{k}{m},\qquad \omega = \sqrt{\frac{k}{m}}$$

となります。$A$ と $\varphi$ は、どんな値でも式を満たします。つまり、$\omega$ さえ $\sqrt{k/m}$ にしておけば、$A$ と $\varphi$ は自由に決められる、ということです。この自由度が、あとで初期条件に使われます。

SymPy で、代入して $0$ になることを確かめます。

```python
m, k, A, phi = sp.symbols("m k A phi", positive=True)

omega = sp.sqrt(k / m)
x = A * sp.cos(omega * t + phi)

# 運動方程式 m x'' = -k x に代入：m x'' + k x が 0 になるか
residual = m * sp.diff(x, t, 2) + k * x
print("m x'' + k x =", sp.simplify(residual))

# ω が √(k/m) でないと満たさないことも見てみる（ω を 2 倍にしてみる）
x_wrong = A * sp.cos(2 * omega * t + phi)
print("ω を 2 倍にすると:", sp.simplify(m * sp.diff(x_wrong, t, 2) + k * x_wrong))
```

$\omega = \sqrt{k/m}$ のときは $0$ になり、解になっています。$\omega$ をずらすと $0$ にならず、解ではなくなります。

## 角振動数・周期・振動数

$\cos(\omega t + \varphi)$ は、中身が $2\pi$ だけ増えるとひとまわりして、もとの値に戻ります。$\omega t$ が $2\pi$ 増える時間が、1往復の時間、つまり**周期** $T$ です。

$$T = \frac{2\pi}{\omega} = 2\pi\sqrt{\frac{m}{k}}$$

1秒あたりの往復の回数が**振動数** $f$（単位は $\mathrm{Hz}$（ヘルツ）$= 1/\mathrm{s}$）で、$f = 1/T$ です。$\omega = 2\pi f$ を**角振動数**といい、1秒あたりに進む位相（$\cos$ の中身）の量で、単位は $\mathrm{rad/s}$ です（ラジアンは単位のない量なので、次元としては $1/\mathrm{s}$ です）。

単位を確かめます。$k/m$ の単位は $\mathrm{(N/m)/kg} = \mathrm{(kg\,m/s^2)/(m\,kg)} = 1/\mathrm{s^2}$ なので、$\sqrt{k/m}$ は $1/\mathrm{s}$ で、角振動数の単位になっています。

式が言っていることを、ことばで言います。

- ばねが硬い（$k$ が大きい）ほど、振動は速くなる（周期が短い）
- おもりが重い（$m$ が大きい）ほど、振動はゆっくりになる（周期が長い）
- 周期は $\sqrt{m/k}$ に比例するので、おもりを $4$ 倍にしても、周期は $2$ 倍にしかならない

どれくらいの大きさか、計算してみます。$k = 10\ \mathrm{N/m}$ のやわらかいばねに、$m = 0.1\ \mathrm{kg}$ のおもりです。

```python
k_val = 10.0     # ばね定数 [N/m]
m_val = 0.1      # おもりの質量 [kg]

omega_val = np.sqrt(k_val / m_val)    # 角振動数 [rad/s]
T_val = 2 * np.pi / omega_val         # 周期 [s]
f_val = 1 / T_val                     # 振動数 [Hz]
print("角振動数 ω =", omega_val, "rad/s")
print("周期 T =", round(T_val, 3), "s")
print("振動数 f =", round(f_val, 2), "Hz")
```

約 $0.63\ \mathrm{s}$ で1往復します。手で持ってゆらすと、ちょうど目で追える速さです。

### やってみよう

おもりを $0.4\ \mathrm{kg}$ にすると、周期は何倍になるでしょうか。式から予想してから、`m_val` を変えて確かめましょう。

## 振幅と初期位相は、初めの位置と速度で決まる

$\omega$ は、ばねとおもりで決まります。では、$A$（**振幅**：中心からの最大のずれ）と $\varphi$（**初期位相**：$t = 0$ での $\cos$ の中身）は、何で決まるのでしょうか。

運動方程式は2階の微分方程式なので、運動を1つに決めるには、初めの位置 $x_0$ と、初めの速度 $v_0$ の2つが要ります（第6回「運動方程式をコンピュータで解く」で、位置と速度の両方を与えて計算したのと同じです）。解と速度の式で $t = 0$ とおくと

$$x_0 = A\cos\varphi,\qquad v_0 = -A\omega\sin\varphi$$

です。この2つの式から $A$ と $\varphi$ が決まります。$\cos^2 + \sin^2 = 1$ を使うと、

$$A = \sqrt{x_0^2 + \left(\frac{v_0}{\omega}\right)^2}$$

です。$\varphi$ は、$\cos\varphi = x_0/A$、$\sin\varphi = -v_0/(A\omega)$ を満たす角で、NumPy では `np.arctan2(-v0 / omega, x0)` で求まります（`arctan2(y, x)` は、$\sin$ に比例する量と $\cos$ に比例する量を渡すと、象限まで含めて角を返す関数です）。$\tan\varphi = -v_0/(\omega x_0)$ から `np.arctan` で求めると、$x_0 < 0$ のときに $\pi$ だけずれた（符号が逆の解を表す）角が出てしまうので、`np.arctan2` を使います。

2つの特別な場合を見ておきます。

- 引っ張って静かに放す（$v_0 = 0$）：$A = |x_0|$、$\varphi = 0$（$x_0 > 0$ のとき）。放した位置が振幅で、$x = x_0\cos\omega t$
- 原点で、速度 $v_0$ で蹴り出す（$x_0 = 0$）：$A = |v_0|/\omega$、$x = (v_0/\omega)\sin\omega t$

振幅が、初めの速さが大きいほど大きくなることにも注目してください。

## 周期が振幅によらないこと

$T = 2\pi\sqrt{m/k}$ の中に、$A$ は入っていません。つまり、**大きく振れても小さく振れても、1往復の時間は同じ**です。これは単振動の大きな特徴です。大きく振れるときは、それだけ遠くまで動かなければなりませんが、遠いほどばねの力が大きく、速く動くので、ちょうど時間が同じになります。

ただし、これが言えるのは、**ばねの力がフックの法則（$F = -kx$）に従う範囲**だけです。第5回「いろいろな力（重力・垂直抗力・摩擦・ばねの力）」で見たように、ばねを伸ばしすぎると、力は伸びに比例しなくなります。そのときは、式も周期も変わります。

次の節で、数値で確かめます。

## `solve_ivp` で解いて、式と重ねる

第6回「運動方程式をコンピュータで解く」の `solve_ivp` で、運動方程式を数値的に解き、式の解と重ねます。状態を $[x, v]$ として、変化率 $[dx/dt,\ dv/dt] = [v,\ -(k/m)x]$ を返す関数を作ります。初期条件は、$x_0 = 0.05\ \mathrm{m}$、$v_0 = 0.3\ \mathrm{m/s}$ とします。

```python
!pip install matplotlib-fontja
```

```python
import matplotlib.pyplot as plt
import matplotlib_fontja
from scipy.integrate import solve_ivp

def spring(t, state, k, m):
    """水平のばね。state = [x, v]。dx/dt = v、dv/dt = -(k/m) x"""
    x, v = state
    return [v, -k / m * x]

x0, v0 = 0.05, 0.3
omega_val = np.sqrt(k_val / m_val)

# 初期条件から振幅と初期位相を出す
A_val = np.sqrt(x0**2 + (v0 / omega_val) ** 2)
phi_val = np.arctan2(-v0 / omega_val, x0)
print("振幅 A =", round(A_val, 4), "m、初期位相 φ =", round(phi_val, 3), "rad")

t_eval = np.linspace(0.0, 2.0, 400)
sol = solve_ivp(spring, (0.0, 2.0), [x0, v0], args=(k_val, m_val), t_eval=t_eval, rtol=1e-9, atol=1e-12)

x_formula = A_val * np.cos(omega_val * t_eval + phi_val)
v_formula = -A_val * omega_val * np.sin(omega_val * t_eval + phi_val)

print("位置の最大の差:", np.max(np.abs(sol.y[0] - x_formula)), "m")
print("速度の最大の差:", np.max(np.abs(sol.y[1] - v_formula)), "m/s")

fig, axes = plt.subplots(2, 1, figsize=(7, 5), sharex=True)
axes[0].plot(t_eval, x_formula, label="式 $A\\cos(\\omega t + \\varphi)$")
axes[0].plot(t_eval, sol.y[0], "--", label="solve_ivp")
axes[0].set_ylabel("位置 x [m]")
axes[0].legend()
axes[0].grid(True)
axes[1].plot(t_eval, v_formula, label="式")
axes[1].plot(t_eval, sol.y[1], "--", label="solve_ivp")
axes[1].set_xlabel("時間 t [s]")
axes[1].set_ylabel("速度 v [m/s]")
axes[1].legend()
axes[1].grid(True)
plt.tight_layout()
plt.show()
```

式と数値計算は、位置も速度も、$10^{-9}$ 程度以下の差で重なりました。グラフを見ると、位置が最大のところ（折り返し点）で速度が $0$、位置が $0$ のところ（中心を通るとき）で速さが最大になっていることが読めます。速さの最大は $A\omega$ です。

許容誤差 `rtol` を大きくする（刻みが粗くなる）と、差はどうなるでしょうか。

```python
for rtol in [1e-3, 1e-6, 1e-9]:
    s2 = solve_ivp(spring, (0.0, 2.0), [x0, v0], args=(k_val, m_val), t_eval=t_eval, rtol=rtol, atol=1e-12)
    print("rtol =", rtol, "→ 位置の最大の差:", f"{np.max(np.abs(s2.y[0] - x_formula)):.2e}", "m")
```

`rtol` を小さくするほど差は小さくなります（刻みを変えて確かめる習慣は、第6回と同じです）。

### 周期が振幅によらないことを確かめる

振幅を変えて、周期を数値計算から測ります。周期は、位置が $0$ を下から上へ横切る時刻の間隔です。`solve_ivp` の `events`（ある量が $0$ を横切った時刻を記録する機能）を使います。比べるために、フックの法則から外れた「硬くなるばね」（力が $F = -kx - k_3x^3$。伸びるほど、比例より強く引き戻す）も計算します。$k_3 = 1000\ \mathrm{N/m^3}$ とします（この値は、違いが見えるようにした仮の値です）。

```python
def spring_hard(t, state, k, m, k3):
    """硬くなるばね。F = -k x - k3 x^3"""
    x, v = state
    return [v, (-k * x - k3 * x**3) / m]

def measure_period(rhs, args, amplitude):
    """位置 amplitude から静かに放し、x が 0 を下から上へ横切る時刻の間隔を周期として返す"""
    # solve_ivp は args の値（k, m など）をイベントの関数にも渡すので、*a でまとめて受け取る
    def cross(t, state, *a):
        return state[0]
    cross.direction = 1      # 下から上へ横切るときだけ

    s = solve_ivp(rhs, (0.0, 5.0), [amplitude, 0.0], args=args, events=cross, rtol=1e-10, atol=1e-12)
    times = s.t_events[0]
    return times[1] - times[0]

print("フックの法則 → 式の周期:", round(T_val, 4), "s")
for amp in [0.02, 0.05, 0.1, 0.2]:
    T_lin = measure_period(spring, (k_val, m_val), amp)
    T_hard = measure_period(spring_hard, (k_val, m_val, 1000.0), amp)
    print(f"振幅 {amp:.2f} m：周期 {T_lin:.4f} s（フックの法則）、{T_hard:.4f} s（硬くなるばね）")
```

フックの法則のばねは、振幅が $0.02\ \mathrm{m}$ でも $0.2\ \mathrm{m}$ でも、周期は $0.6283\ \mathrm{s}$ のままです。硬くなるばねは、振幅が大きいほど周期が短くなり、周期が振幅によって変わります。「周期が振幅によらない」は、$F = -kx$ という性質から出てくる結果であって、どんな振動でも成り立つわけではありません。

### やってみよう

`measure_period(spring_hard, ...)` に渡している `1000.0`（$k_3$）を $0$ にすると、どうなるでしょうか。また、$k_3$ を負の値（伸びるほど引き戻す力が弱くなるばね。たとえば $-100\ \mathrm{N/m^3}$）にして、振幅 $0.05\ \mathrm{m}$ と $0.2\ \mathrm{m}$ で周期を比べましょう。周期はどちらへずれるでしょうか（予想してから確かめましょう）。

## 鉛直につるしたばね

ばねを天井からつるして、おもりをぶら下げた場合を考えます。今度は重力も働きます。鉛直下向きを正とし、ばねの自然の長さのときのおもりの位置を原点とします。位置 $x$ が、ばねの伸びです。運動方程式は

$$m\frac{d^2x}{dt^2} = mg - kx$$

です。この式は、水平のときと違って、右辺に $mg$ という定数が付いています。解は変わるでしょうか。

おもりが静止するつりあいの位置では、$mg - kx_{\mathrm{eq}} = 0$ なので

$$x_{\mathrm{eq}} = \frac{mg}{k}$$

です（おもりの重さだけ、ばねが伸びます）。つりあいの位置からのずれを $u = x - x_{\mathrm{eq}}$ とおきます。$x_{\mathrm{eq}}$ は定数なので $d^2x/dt^2 = d^2u/dt^2$ で、また $mg - kx = mg - k(x_{\mathrm{eq}} + u) = -ku$ です。したがって

$$m\frac{d^2u}{dt^2} = -ku$$

となり、水平のときと**同じ形**の式になりました。つまり、鉛直のばねは、**つりあいの位置のまわりで、同じ $\omega = \sqrt{k/m}$ の単振動**をします。重力は、振動の中心をずらすだけで、周期は変えません。

$x_{\mathrm{eq}} = mg/k$ を使うと、周期は $T = 2\pi\sqrt{m/k} = 2\pi\sqrt{x_{\mathrm{eq}}/g}$ とも書けます。ばねの伸び（つりあいの位置）を測るだけで、周期が分かります。

$k = 40\ \mathrm{N/m}$、$m = 0.2\ \mathrm{kg}$ のばねで、数値計算して確かめます。ばねの自然の長さの位置から静かに放します（つりあいの位置より上から放すことになります）。

```python
g = 9.8   # 重力加速度 [m/s^2]

def spring_vertical(t, state, k, m):
    """鉛直のばね。下向きを正、x はばねの伸び。m x'' = m g - k x"""
    x, v = state
    return [v, g - k / m * x]

k2, m2 = 40.0, 0.2
x_eq = m2 * g / k2                  # つりあいの位置（ばねの伸び）[m]
omega2 = np.sqrt(k2 / m2)
print("つりあいの位置 x_eq =", round(x_eq, 4), "m")
print("周期（√(m/k) から）:", round(2 * np.pi / omega2, 4), "s、（√(x_eq/g) から）:", round(2 * np.pi * np.sqrt(x_eq / g), 4), "s")

t_eval2 = np.linspace(0.0, 1.5, 300)
sol2 = solve_ivp(spring_vertical, (0.0, 1.5), [0.0, 0.0], args=(k2, m2), t_eval=t_eval2, rtol=1e-9, atol=1e-12)

# 式：つりあいの位置 x_eq を中心に、振幅 x_eq（自然の長さから放したので）の単振動
x_formula2 = x_eq - x_eq * np.cos(omega2 * t_eval2)

print("式との最大の差:", np.max(np.abs(sol2.y[0] - x_formula2)), "m")

plt.plot(t_eval2, sol2.y[0] * 100, label="solve_ivp")
plt.plot(t_eval2, x_formula2 * 100, "--", label="式 $x_{eq}(1 - \\cos\\omega t)$")
plt.axhline(x_eq * 100, color="gray", linestyle=":", label="つりあいの位置")
plt.xlabel("時間 t [s]")
plt.ylabel("ばねの伸び x [cm]")
plt.legend()
plt.grid(True)
plt.show()
```

ばねの伸びは、自然の長さ（$0$）と、つりあいの位置の2倍（$2x_{\mathrm{eq}}$）の間を行き来し、中心は $x_{\mathrm{eq}} \approx 4.9\ \mathrm{cm}$ です。周期は水平のときと同じ式で、約 $0.44\ \mathrm{s}$ です。

## 実例：身近な振動

**車のサスペンション。** 道のでこぼこで車体が上下に揺れるのを、ばねとダンパー（揺れを抑える装置）で抑えています。1つの車輪が受け持つ車体の質量を $350\ \mathrm{kg}$（車全体で約 $1400\ \mathrm{kg}$ の乗用車を4つの車輪で分けたとき）、揺れの振動数をおよそ $1.2\ \mathrm{Hz}$（乗用車でよく言われる $1$〜$1.5\ \mathrm{Hz}$ ほどの値）と仮定すると、ばね定数は $k = m\omega^2$ から次のようになります。

```python
m_car = 350.0           # 1つの車輪が受け持つ質量 [kg]（おおよその値）
f_car = 1.2             # 車体の揺れの振動数 [Hz]（乗用車のおおよその値）
omega_car = 2 * np.pi * f_car
k_car = m_car * omega_car**2
print("ばね定数 k ≈", round(k_car), "N/m")
```

約 $2 \times 10^4\ \mathrm{N/m}$ です。第5回「いろいろな力（重力・垂直抗力・摩擦・ばねの力）」で、サスペンションのばねは「数万 $\mathrm{N/m}$」と書いたのと同じ桁です。理科の実験のばね（数 $\mathrm{N/m}$ から数十 $\mathrm{N/m}$）と比べて、桁違いに硬いことが分かります。そんなに硬いばねなのに、車の揺れが $1\ \mathrm{Hz}$ ほどのゆっくりした揺れで済むのは、ばねが支える質量が大きいからです。

**体重計。** ばねを使う体重計に乗ると、針がいったん行き過ぎて、揺れてから止まります。体重計の中のばねは、体重のぶんだけ縮み、つりあいの位置のまわりで振動する、鉛直のばねです。そして、摩擦などで振動が弱まって、つりあいの位置に落ち着きます。

**つり橋。** 橋も、ばねのように、たわんで元に戻ろうとします。人が橋の上を歩くと、その歩調が橋の揺れやすい振動数に近いとき、揺れが大きくなることがあります。

ここで、この回の式に入っていないことが2つあります。揺れがだんだん弱まること（**減衰**）と、外から周期的に力を加えられて揺れが大きくなること（**共振**）です。この回のばねは、摩擦も空気の抵抗もない理想のばねで、揺れは永遠に続きます。減衰は教材3「振動と波」第4回「だんだん弱まる振動（減衰振動）」、共振は教材3 第5回「外から揺らす振動と共振」で扱います。

ところで、ブランコや振り子も、小さく振れるときは、ばねのおもりと同じ形の式になります（教材3 第3回「振り子：小さく振れるときと大きく振れるとき」で詳しく扱います）。また、振動の途中で、速さのエネルギーとばねにたまるエネルギーが入れ替わっていることは、第10回「位置エネルギーとエネルギーの保存」で式にします。

## 例題

前の2つは値やコードを少し変えるだけの問題、後ろの2つは自分で考えて書くものです。まず自分で考えてから、一番下の解答を見てください。

### 問1

$m = 0.5\ \mathrm{kg}$ のおもりを、$k = 200\ \mathrm{N/m}$ のばねにつけます。角振動数 $\omega$、周期 $T$、振動数 $f$ を求めましょう（単位も付けて）。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：

```text
答えは言わずに、ヒントを1つだけください。
ばね定数 k と質量 m から、角振動数、周期、振動数を順に出す手順を、別の数値の例で見せてください。
```

### 問2

水平なばね（$k = 10\ \mathrm{N/m}$、$m = 0.1\ \mathrm{kg}$）のおもりを、位置 $x_0 = 0.02\ \mathrm{m}$ から、速度 $v_0 = 0.3\ \mathrm{m/s}$（$x$ が増える向き）で動かし始めます。振幅 $A$ と初期位相 $\varphi$、速さの最大値 $A\omega$ を求めましょう。さらに、`solve_ivp` で $0$ から $2\ \mathrm{s}$ まで解き、$x = A\cos(\omega t + \varphi)$ と重ねてグラフにしましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：

```text
答えは言わずに、ヒントを1つだけください。
x = A cos(ωt + φ) と v = -Aω sin(ωt + φ) で t = 0 とおいたとき、A と φ を x0 と v0 から出すには、どう式変形しますか。
```

### 問3

ばねにおもり $0.2\ \mathrm{kg}$ をつるしたら、静かにつりあったとき、ばねが $4.9\ \mathrm{cm}$ 伸びました。ばね定数 $k$ と、おもりを少し引き下げて放したときの周期 $T$ を求めましょう。さらに、おもりを $0.8\ \mathrm{kg}$ にしたら、周期は何倍になるでしょうか（式から予想し、計算でも確かめましょう）。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：

```text
答えは言わずに、ヒントを1つだけください。
鉛直につるしたばねで、つりあいのときにおもりの重さとばねの力がどういう関係になるか、別の数値の例で見せてください。
```

### 問4

上の車（1つの車輪が受け持つ質量 $350\ \mathrm{kg}$、揺れの振動数 $1.2\ \mathrm{Hz}$）に、$60\ \mathrm{kg}$ の人が4人乗って、1つの車輪が受け持つ質量が $60\ \mathrm{kg}$ ぶん増えたとします（合わせて $240\ \mathrm{kg}$ を4つの車輪で分けるとして）。ばね定数は変わらないとして、(a) 車体の沈み（つりあいの位置の変化）と、(b) 揺れの振動数の変化を求めましょう。重い荷物を積むと、揺れは速くなるでしょうか、ゆっくりになるでしょうか。予想してから計算しましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：

```text
答えは言わずに、ヒントを1つだけください。
ばね定数が同じで、質量だけ増えたとき、角振動数 ω = √(k/m) は、どちらに変わりますか。理由も教えてください。
```

## この回のポイント

- ばねのおもりの運動方程式 $m\,d^2x/dt^2 = -kx$ の解は $x = A\cos(\omega t + \varphi)$（単振動）。代入すると $\omega = \sqrt{k/m}$ のときに満たす。周期は $T = 2\pi\sqrt{m/k}$、振動数は $f = 1/T$。硬いばね・軽いおもりほど速く振動する
- 振幅 $A$ と初期位相 $\varphi$ は、初めの位置 $x_0$ と速度 $v_0$ で決まる（$A = \sqrt{x_0^2 + (v_0/\omega)^2}$）。周期は振幅によらない（ただし、ばねがフックの法則に従う範囲だけ。力が $-kx$ からずれると、周期は振幅で変わる）
- 鉛直のばねは、つりあいの位置（$x_{\mathrm{eq}} = mg/k$）のまわりで、同じ $\omega$ の単振動になる。重力は振動の中心をずらすだけ。解は、SymPy で代入して $0$ になることを確かめ、`solve_ivp` と重ねて確かめる

## 解答

### 問1の解答

```python
m_a, k_a = 0.5, 200.0
omega_a = np.sqrt(k_a / m_a)
T_a = 2 * np.pi / omega_a
f_a = 1 / T_a
print("ω =", omega_a, "rad/s")
print("T =", round(T_a, 4), "s")
print("f =", round(f_a, 3), "Hz")
```

$\omega = \sqrt{200/0.5} = 20\ \mathrm{rad/s}$、$T = 2\pi/20 \approx 0.314\ \mathrm{s}$、$f \approx 3.18\ \mathrm{Hz}$ です。

### 問2の解答

```python
k_b, m_b = 10.0, 0.1
x0_b, v0_b = 0.02, 0.3
omega_b = np.sqrt(k_b / m_b)
A_b = np.sqrt(x0_b**2 + (v0_b / omega_b) ** 2)
phi_b = np.arctan2(-v0_b / omega_b, x0_b)
print("A =", round(A_b, 4), "m、φ =", round(phi_b, 3), "rad、最大の速さ Aω =", round(A_b * omega_b, 3), "m/s")

t_b = np.linspace(0.0, 2.0, 400)
sol_b = solve_ivp(spring, (0.0, 2.0), [x0_b, v0_b], args=(k_b, m_b), t_eval=t_b, rtol=1e-9, atol=1e-12)
x_b = A_b * np.cos(omega_b * t_b + phi_b)
print("位置の最大の差:", np.max(np.abs(sol_b.y[0] - x_b)), "m")

plt.plot(t_b, x_b, label="式")
plt.plot(t_b, sol_b.y[0], "--", label="solve_ivp")
plt.xlabel("時間 t [s]")
plt.ylabel("位置 x [m]")
plt.legend()
plt.grid(True)
plt.show()
```

$\omega = 10\ \mathrm{rad/s}$ で、$v_0/\omega = 0.03\ \mathrm{m}$ なので、$A = \sqrt{0.02^2 + 0.03^2} \approx 0.0361\ \mathrm{m}$ です。$\varphi = \arctan2(-0.03,\ 0.02) \approx -0.983\ \mathrm{rad}$（約 $-56^\circ$）で、$x > 0$ で $v > 0$ から始まるので、$\cos$ の中身が負から始まります。最大の速さは $A\omega \approx 0.361\ \mathrm{m/s}$ で、初めの速さ $0.3\ \mathrm{m/s}$ より大きくなっています（中心に近づくと、ばねの力で速くなるからです）。式と数値計算は重なります。

### 問3の解答

```python
m_c = 0.2
x_eq_c = 0.049
k_c = m_c * g / x_eq_c
T_c = 2 * np.pi * np.sqrt(m_c / k_c)
T_c2 = 2 * np.pi * np.sqrt(0.8 / k_c)     # おもりを 0.8 kg にしたとき
print("k =", round(k_c, 2), "N/m")
print("T =", round(T_c, 4), "s")
print("0.8 kg のときの周期:", round(T_c2, 4), "s（", round(T_c2 / T_c, 3), "倍）")
```

つりあいで $mg = kx_{\mathrm{eq}}$ なので、$k = 0.2 \times 9.8/0.049 = 40\ \mathrm{N/m}$ です。周期は $T = 2\pi\sqrt{0.2/40} \approx 0.444\ \mathrm{s}$ です（$2\pi\sqrt{x_{\mathrm{eq}}/g}$ でも同じ値になります）。質量を $4$ 倍にすると、周期は $\sqrt{4} = 2$ 倍になります。

### 問4の解答

```python
m_d, f_d = 350.0, 1.2
k_d = m_d * (2 * np.pi * f_d) ** 2
dm = 60.0
sink = dm * g / k_d
f_new = np.sqrt(k_d / (m_d + dm)) / (2 * np.pi)
print("k =", round(k_d), "N/m")
print("沈み:", round(sink * 100, 2), "cm")
print("新しい振動数:", round(f_new, 3), "Hz（前は", f_d, "Hz）")
```

$k = m(2\pi f)^2 \approx 1.99 \times 10^4\ \mathrm{N/m}$ です。(a) つりあいの位置の変化は、増えた重さをばねが支えるぶんで、$\Delta m\,g/k \approx 0.030\ \mathrm{m}$（約 $3\ \mathrm{cm}$）です。(b) 質量が $410\ \mathrm{kg}$ になるので、$f = \dfrac{1}{2\pi}\sqrt{k/m}$ は約 $1.11\ \mathrm{Hz}$ になり、少しゆっくりになります（質量が増えると、周期は長くなります）。

次の回：第9回「仕事と運動エネルギー（数学：内積と、積分で仕事を足し合わせる）」
