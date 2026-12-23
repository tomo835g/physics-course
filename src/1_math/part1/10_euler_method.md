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

# 教材1「物理のための数学」第1部 第10回　微分方程式をコンピュータで少しずつ解く（オイラー法）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/1_math/part1/10_euler_method.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

**この回でできるようになること**

- オイラー法（今の傾き × 刻みで、次の値を予想する方法）を自分で書き、冷却や崩壊の式に使って、厳密解と比べられる。刻み $h$ を変えたときの誤差の減り方（誤差はおよそ $h$ に比例）を、両対数のグラフで読める
- 2階の微分方程式を「位置と速度の組」の1階の式に直して解ける。ばねをオイラー法で解くとエネルギーが増えてしまうこと、半陰的オイラー法でそれが抑えられることを説明できる
- `scipy.integrate.solve_ivp` で、式で解けない微分方程式（空気抵抗のあるボールの飛び方など）を解き、結果を読める。刻みや許容誤差を変えて、答えを鵜呑みにせず確かめられる

**先に済ませておく回**：第9回「微分方程式とは（変わり方の決まりから先を求める）」

```python
!pip install matplotlib-fontja
```

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib_fontja
from scipy import constants
from scipy.integrate import solve_ivp

g = constants.g   # 重力加速度 9.80665 m/s^2（scipy.constants の値）
```

## 傾きに沿って、少しだけ進む

第9回「微分方程式とは（変わり方の決まりから先を求める）」では、微分方程式が「今の状態から、次の瞬間の変わり方（傾き）が決まる」という式であることを見ました。そして最後に、式で解けない $dy/dt=t-y^2$ でも、傾きの向きに少しずつ進めば曲線が描けることを、数行のコードで見せました。この回では、その進み方をきちんと考えます。

微分方程式を

$$
\frac{dy}{dt} = f(t,\,y)
$$

と書きます。右辺 $f$ は「今の時刻 $t$ と今の値 $y$ から、傾きを返す関数」です。時刻 $t$ に $y(t)$ が分かっているとき、短い時間 $h$ だけ後の値を、こう予想します。

$$
y(t+h) \approx y(t) + h\,f(t,\,y(t))
$$

「今の傾き × 刻み $h$」だけ、今の値から進める、ということです。これが**オイラー法**です。この予想を $t$, $t+h$, $t+2h$, ... と繰り返せば、出発点 $y(0)$ から先の曲線が少しずつ求まります。

この式は、第3回「微分の復習：変わる速さを表す」の**前進差分**

$$
\frac{dy}{dt} \approx \frac{y(t+h)-y(t)}{h}
$$

を逆に読んだものです。前進差分は「2点の値から傾きを求める」式でしたが、オイラー法は「傾きと今の値から、次の値を求める」式として使います。上の式の左辺に微分方程式 $dy/dt=f$ を入れ、$y(t+h)$ について解けば、そのままオイラー法の式になります。

なぜ近似になるのかは、第6回「近くを直線や放物線で近づける（テイラー展開）」で見た展開から分かります。

$$
y(t+h) = y(t) + h\,y'(t) + \frac{h^2}{2}\,y''(t) + \cdots
$$

オイラー法は、右辺の最初の2項だけを使い、$h^2$ 以降を捨てています。第6回で見たとおり、誤差は「切り捨てた最初の項くらい」なので、1 ステップで生じる誤差は $\tfrac{h^2}{2}\,y''$ くらい、つまり $h^2$ に比例する大きさです。$h$ を 10 分の 1 にすると、1 ステップの誤差は 100 分の 1 になります。

まず、手で3ステップ進んでみましょう。第9回の「冷めるコーヒー」の式 $dT/dt = -(T-T_a)/\tau$（$T$：温度 [℃]、$T_a=20$ ℃：室温、$\tau=25$ 分：時定数）で、最初 $T=90$ ℃、刻み $h=10$ 分とします。

```python
T_a, tau = 20.0, 25.0       # 室温 [℃]、時定数 [分]
h = 10.0                    # 刻み [分]
T_now = 90.0                # 最初の温度 [℃]

for step in range(3):
    slope = -(T_now - T_a) / tau            # 今の傾き [℃/分]
    T_next = T_now + h * slope              # 傾き × 刻み だけ進める
    print(f"t = {step*h:4.0f} 分  T = {T_now:6.2f} ℃  傾き = {slope:6.3f} ℃/分  →  t = {(step+1)*h:4.0f} 分の予想 {T_next:6.2f} ℃")
    T_now = T_next
```

最初の傾きは $-(90-20)/25=-2.8$ ℃/分なので、10 分で $-28$ ℃、つまり 62 ℃になる、という予想です。次は傾きが $-1.68$ ℃/分とゆるやかになり、…と続きます。単位は、傾きが ℃/分、刻みが分なので、掛けると ℃ になり、温度に足せます（単位がそろっています）。

## オイラー法を関数にして、冷却を解く

何度も使うので、オイラー法を関数にしておきましょう。値が1つの式（$y$）にも、値が複数の組（後で出てくる「位置と速度」）にも使えるように、$y$ は常に配列として扱います。

```python
def euler(f, y0, t_start, t_end, h):
    """dy/dt = f(t, y) をオイラー法で解く。y0 は初期値（リストや配列）。
    t の配列と、y の配列（行が時刻、列が変数）を返す。"""
    n_steps = int(round((t_end - t_start) / h))
    t = t_start + h * np.arange(n_steps + 1)
    y = np.zeros((n_steps + 1, len(y0)))
    y[0] = y0
    for i in range(n_steps):
        y[i + 1] = y[i] + h * np.array(f(t[i], y[i]))   # 今の傾き × 刻み
    return t, y

def cooling(t, y):
    """冷めるコーヒー dT/dt = -(T - T_a) / tau の右辺 [℃/分]"""
    return -(y - T_a) / tau

def cooling_exact(t):
    """厳密解 T(t) = T_a + (T0 - T_a) exp(-t/tau)（T0 = 90 ℃）"""
    return T_a + (90.0 - T_a) * np.exp(-t / tau)
```

比べる相手は、近似でない、式で書ける正しい答え $T(t)=T_a+(T_0-T_a)e^{-t/\tau}$ です。このような答えを**厳密解**といいます。この式は、第9回「微分方程式とは（変わり方の決まりから先を求める）」で SymPy で確かめたものです。刻みを $h=10,\ 5,\ 1$ 分にして、$0\le t\le50$ 分を解き、厳密解と重ねて描きます。

```python
t_fine = np.linspace(0, 50, 300)
fig, ax = plt.subplots()
ax.plot(t_fine, cooling_exact(t_fine), "k-", label="厳密解")
for h in [10.0, 5.0, 1.0]:
    t_num, y_num = euler(cooling, [90.0], 0.0, 50.0, h)
    ax.plot(t_num, y_num[:, 0], "o-", markersize=3, label=f"オイラー法 h = {h:g} 分")
ax.set_xlabel("時刻 t [分]")
ax.set_ylabel("温度 T [℃]")
ax.legend()
plt.show()

for h in [10.0, 1.0]:
    t_num, y_num = euler(cooling, [90.0], 0.0, 50.0, h)
    print(f"h = {h:4.1f} 分：t = 50 分の温度 {y_num[-1, 0]:.3f} ℃（厳密解 {cooling_exact(50.0):.3f} ℃）")
```

$h=10$ 分では、$t=50$ 分で約 $25.4$ ℃と、厳密解の $29.5$ ℃より $4$ ℃ほど低くなりました。折れ線は、冷める速さを「10 分間ずっと、区間の最初の傾き」で見積もるので、冷めすぎる側にずれます（この式の曲線は下に凸で、傾きは時間とともにゆるやかになるからです）。$h=1$ 分では約 $29.09$ ℃で、$0.4$ ℃ほどのずれに縮み、グラフでは厳密解にほぼ重なります。

### やってみよう

- `T_a`、`tau`、最初の温度（`[90.0]`）を、好きな値に変えてみましょう。厳密解の関数も、最初の温度（関数の中の `90.0`）を合わせて変える必要があります
- $h$ を $25$ 分や $50$ 分にしたらどうなるでしょうか（$h$ は、$50$ 分をちょうど割り切る値にします。$20$ 分のように割り切れない値だと、この `euler` 関数は $50$ 分とは別の時刻で終わります）。$h=\tau=25$ 分にすると、1 ステップ目で $T=90-25\times2.8=20$ ℃（室温）に着いてしまい、その後は動きません。$h=50$ 分では、1 ステップで $90-50\times2.8=-50$ ℃と、室温よりずっと低い、ありえない値になります。刻みが時間の目盛り（$\tau$）に近いと、全く当てにならないことが分かります

## 刻み h を変えると、誤差はどう変わるか

刻みを小さくすれば良くなりそうです。では、どれくらい良くなるのでしょうか。$t=50$ 分での誤差（オイラー法の値と厳密解の差の大きさ）を、刻み $h$ を変えながら調べます。

```python
hs = np.array([10.0, 5.0, 2.5, 1.0, 0.5, 0.1, 0.05, 0.01])
errors = []
for h in hs:
    t_num, y_num = euler(cooling, [90.0], 0.0, 50.0, h)
    errors.append(abs(y_num[-1, 0] - cooling_exact(50.0)))
errors = np.array(errors)

print("   h [分]    誤差 [℃]")
for h, e in zip(hs, errors):
    print(f"{h:8.2f}   {e:10.5f}")

# 両対数のグラフで、傾きを読む
fig, ax = plt.subplots()
ax.loglog(hs, errors, "o-", label="オイラー法の誤差")
ax.loglog(hs, 0.4 * hs, "k--", label="h に比例する線（目安）")
ax.set_xlabel("刻み h [分]")
ax.set_ylabel("t = 50 分での誤差 [℃]")
ax.legend()
plt.show()

slope, _ = np.polyfit(np.log(hs), np.log(errors), 1)
print(f"両対数のグラフの傾き：{slope:.2f}")
```

$h$ を 10 分の 1 にすると（たとえば $1\to0.1$）、誤差もほぼ 10 分の 1（$0.381\to0.0379$）になります。両対数のグラフでは直線になり、傾きはほぼ $1$ です。**誤差は、おおよそ $h$ に比例**しています。このような方法を **1次の方法**といいます。

理由は、さきほどの「1 ステップで捨てる誤差が $h^2$ くらい」にあります。時刻 $0$ から $t_{\mathrm{end}}$ まで進むには $t_{\mathrm{end}}/h$ ステップ要ります。その誤差が積み重なって、全体では $h^2\times(t_{\mathrm{end}}/h)=h\,t_{\mathrm{end}}$ くらい、つまり $h$ に比例します（第3回「微分の復習：変わる速さを表す」の前進差分の誤差が $h$ に比例していたのと、同じ理由です）。

ここから、使い方の感覚が得られます。誤差を 10 分の 1 にしたければ、刻みを 10 分の 1 にします。つまり、計算の回数は 10 倍です。あと 1 桁、あと 1 桁と求めると、すぐに重くなります。この「刻みを小さくするしかない」点が、オイラー法の弱みです。

### やってみよう

- 式を崩壊 $dN/dt=-\lambda N$（$\lambda=0.1\ \mathrm{s^{-1}}$、$N(0)=1000$）に変えて、同じ両対数のグラフを描いてみましょう。傾きは変わるでしょうか
- 表の誤差の比（$h$ が半分になると、誤差は何倍になるか）を、自分で計算してみましょう

## 2階の式は、位置と速度の組の1階の式に直す

オイラー法は、$dy/dt=f(t,y)$ という 1階の式の方法です。ところが、力学の運動方程式は 2階です（$d^2x/dt^2=F/m$）。そこで、**速度 $v$ を新しい変数として加え、2階の式を、変数が2つの1階の式の組に直します**。

$$
\frac{d^2x}{dt^2} = a(t,\,x,\,v)
\quad\Longrightarrow\quad
\begin{cases}
\dfrac{dx}{dt} = v \\[2mm]
\dfrac{dv}{dt} = a(t,\,x,\,v)
\end{cases}
$$

上の式は、速度の定義そのものです。下の式が運動方程式です。第9回「微分方程式とは（変わり方の決まりから先を求める）」で、2階の式には最初の位置と速度の2つが要ると見ましたが、それは、この組が2つの変数 $(x,\ v)$ を持つからです。組をまとめて $\vec{u}=(x,\,v)$ と書けば、$d\vec{u}/dt=(v,\ a)$ という「1階の式」になります。オイラー法は、これにそのまま使えます。1ステップが

$$
x \leftarrow x + h\,v,\qquad v \leftarrow v + h\,a
$$

になるだけです（$\leftarrow$ は「左の値を、右辺で計算した値に置き換える」という意味です）。さきほどの `euler` 関数は、$y$ を配列として扱う作りにしてあるので、そのまま使えます。

最初の例は、空気抵抗を無視した落下です。高さ $45\ \mathrm{m}$ から、静かに落とします。上向きを正として、$dx/dt=v$、$dv/dt=-g$ です。この式の厳密解は $x=45-\tfrac12gt^2$、$v=-gt$ で、$t=2\ \mathrm{s}$ では $x=45-19.613=25.387\ \mathrm{m}$ です。

```python
def fall(t, u):
    """u = (x, v)。x：高さ [m]、v：上向きを正とした速度 [m/s]"""
    x, v = u
    return [v, -g]

for h in [0.1, 0.01]:
    t_num, u_num = euler(fall, [45.0, 0.0], 0.0, 2.0, h)
    x_exact = 45.0 - 0.5 * g * 2.0**2
    print(f"h = {h:5.2f} s：t = 2 s の高さ {u_num[-1, 0]:.4f} m（厳密解 {x_exact:.4f} m）、速度 {u_num[-1, 1]:.4f} m/s")
```

速度は、傾き $-g$ が一定なので、オイラー法でも厳密に出ます（$-19.613\ \mathrm{m/s}$）。高さは、$h=0.1$ s で厳密解より約 $0.98\ \mathrm{m}$ 高く、$h=0.01$ s で約 $0.098\ \mathrm{m}$ 高くなります。誤差は $h$ に比例し、この場合は $ght/2$ です（$g\times0.1\times2/2=0.98$）。オイラー法は、$x$ を進めるとき「区間の最初の速度」を使います。落下では速さが増え続けるので、区間の最初の速さはいつも本当の平均より遅く、落ちる距離を少なく見積もるからです。

## ばねをオイラー法で解くと、エネルギーが増えてしまう

次は、ばねにつけたおもりの振動です。第9回の式 $d^2x/dt^2=-\omega^2x$ を、組にして解きます。$\omega=2\pi\ \mathrm{rad/s}$（周期 $1\ \mathrm{s}$）、$x(0)=1\ \mathrm{m}$、$v(0)=0$ とします。厳密解は $x=\cos\omega t$ で、振れ幅はいつまでも $1\ \mathrm{m}$ です。

物理的には、力学的エネルギーが一定のはずです。質量 $1\ \mathrm{kg}$ あたりで考えると、エネルギー（単位質量あたり [J/kg]）は

$$
E = \tfrac12 v^2 + \tfrac12\omega^2x^2
$$

です。厳密解では、$E=\tfrac12\omega^2\times1^2\approx19.74\ \mathrm{J/kg}$ のまま変わりません。オイラー法の解は、どうなるでしょうか。

```python
omega = 2 * np.pi    # 角振動数 [rad/s]（周期 1 s）

def spring(t, u):
    """u = (x, v)。dx/dt = v、dv/dt = -omega^2 x"""
    x, v = u
    return [v, -omega**2 * x]

def energy(u):
    """単位質量あたりのエネルギー [J/kg]。u は (x, v) の配列（行が時刻）"""
    return 0.5 * u[:, 1]**2 + 0.5 * omega**2 * u[:, 0]**2

h = 0.01
t_e, u_e = euler(spring, [1.0, 0.0], 0.0, 10.0, h)
E_e = energy(u_e)

fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
axes[0].plot(t_e, u_e[:, 0], label="オイラー法")
axes[0].plot(t_e, np.cos(omega * t_e), "k--", linewidth=0.8, label="厳密解")
axes[0].set_xlabel("時刻 t [s]")
axes[0].set_ylabel("位置 x [m]")
axes[0].legend()
axes[1].plot(t_e, E_e)
axes[1].set_xlabel("時刻 t [s]")
axes[1].set_ylabel("エネルギー E [J/kg]")
plt.show()

print(f"h = {h} s：E は {E_e[0]:.2f} から {E_e[-1]:.1f} J/kg へ（{E_e[-1]/E_e[0]:.1f} 倍）、最大の |x| = {np.abs(u_e[:, 0]).max():.2f} m")
t_e2, u_e2 = euler(spring, [1.0, 0.0], 0.0, 10.0, 0.001)
E_e2 = energy(u_e2)
print(f"h = 0.001 s：E は {E_e2[0]:.2f} から {E_e2[-1]:.2f} J/kg へ（{E_e2[-1]/E_e2[0]:.2f} 倍）、最大の |x| = {np.abs(u_e2[:, 0]).max():.2f} m")
```

おもりの振れ幅がどんどん大きくなり、$10\ \mathrm{s}$（10 周期）で $1\ \mathrm{m}$ から約 $7\ \mathrm{m}$ になりました。エネルギーは約 $51$ 倍です。本当のばねでは起きないことが、計算の誤差で起きています。刻みを $h=0.001\ \mathrm{s}$ にすると、増え方は約 $1.5$ 倍まで減りますが、**増える向きは変わりません**。

増える理由は、式で追えます。オイラー法の 1 ステップは $x'=x+hv$、$v'=v-h\omega^2x$ で、

$$
\omega^2x'^2 + v'^2 = \omega^2(x+hv)^2 + (v-h\omega^2x)^2 = (1+h^2\omega^2)\,(\omega^2x^2+v^2)
$$

となります（展開すると、$x$ と $v$ の掛け算の項が打ち消し合います）。つまり、1 ステップごとに、エネルギーが**必ず** $(1+h^2\omega^2)$ 倍になります（$h\omega$ は単位の無い数で、$\omega=2\pi\ \mathrm{rad/s}$ です）。$h=0.01\ \mathrm{s}$ では $1+(0.01\times2\pi)^2\approx1.00395$ 倍、上のコードの $10\ \mathrm{s}$ は 1000 ステップなので、$1.00395^{1000}\approx51$ 倍です。$h=0.001\ \mathrm{s}$ なら 1 ステップで $1+(0.001\times2\pi)^2\approx1.0000395$ 倍、$10\ \mathrm{s}$ は 1 万ステップで、$1.0000395^{10000}\approx1.48$ 倍です。どちらも、コードの結果と合っています。刻みがどれだけ小さくても、1 より大きな倍率を何度も掛けるので、長い時間では増え続けます。オイラー法は、ばねや振り子のような「振動し続ける」現象を長い時間追うのには、向きません。

## 半陰的オイラー法で、エネルギーの増加を抑える

直し方は、驚くほど簡単です。オイラー法は、$x$ と $v$ を**どちらも前の値で**進めました。これを、先に $v$ を進めて、その**新しい $v$** で $x$ を進めるように変えます。

$$
v \leftarrow v + h\,a(x),\qquad x \leftarrow x + h\,v\quad(\text{更新した }v\text{ を使う})
$$

**半陰的オイラー法**（シンプレクティック・オイラー法ともいいます）です。コードでは、2行の順番を入れ替えて、$x$ の更新に使う $v$ を更新後の値にするだけです。

```python
def semi_implicit_euler_spring(x0, v0, t_end, h):
    """ばね d^2x/dt^2 = -omega^2 x を、半陰的オイラー法で解く"""
    n_steps = int(round(t_end / h))
    t = h * np.arange(n_steps + 1)
    u = np.zeros((n_steps + 1, 2))
    u[0] = [x0, v0]
    for i in range(n_steps):
        x, v = u[i]
        v = v - h * omega**2 * x     # 先に v を進める
        x = x + h * v                # 更新した v で x を進める
        u[i + 1] = [x, v]
    return t, u

t_s, u_s = semi_implicit_euler_spring(1.0, 0.0, 10.0, 0.01)
E_s = energy(u_s)

fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
axes[0].plot(t_s, u_s[:, 0], label="半陰的オイラー法")
axes[0].plot(t_s, np.cos(omega * t_s), "k--", linewidth=0.8, label="厳密解")
axes[0].set_xlabel("時刻 t [s]")
axes[0].set_ylabel("位置 x [m]")
axes[0].legend()
axes[1].plot(t_s, E_s, label="半陰的オイラー法")
axes[1].axhline(0.5 * omega**2, color="k", linestyle="--", linewidth=0.8, label="厳密解")
axes[1].set_xlabel("時刻 t [s]")
axes[1].set_ylabel("エネルギー E [J/kg]")
axes[1].legend()
plt.show()

print(f"E の範囲：{E_s.min():.2f} 〜 {E_s.max():.2f} J/kg（厳密解 {0.5*omega**2:.2f}）、最大の |x| = {np.abs(u_s[:, 0]).max():.4f} m")
```

同じ $h=0.01\ \mathrm{s}$ で、振れ幅は約 $1\ \mathrm{m}$ のままです。エネルギーは、$19.14$ から $20.38\ \mathrm{J/kg}$ の間（厳密な値の約 $\pm3\%$）で上下に揺れますが、**増え続けることはありません**。正確さはオイラー法と同じ 1次の方法（決まった時刻までの誤差がおよそ $h$ に比例）で、計算の手間もほぼ同じです。違いは、誤差が「増え続ける」形でなく「揺れるだけ」の形になる点です。

半陰的オイラー法が力を発揮するのは、ばねや惑星の運動のような、力学的エネルギーが保存する力学の式です。数学的には、位相空間（位置と運動量の平面）の面積を保つ、という性質（シンプレクティック性）が理由ですが、ここでは名前だけ覚えておいてください。惑星の運動の長時間計算などでは、この種の方法がよく使われます。保存しない現象（空気抵抗や摩擦のあるもの）では、そうした利点は特に出ません。

### やってみよう

- `h` を $0.05$ s、$0.002$ s に変えて、オイラー法の最後のエネルギーが何倍になるか、確かめてみましょう（上の式 $(1+h^2\omega^2)^{n}$ と合うでしょうか）
- 半陰的オイラー法で、$h$ を大きくすると（$0.1$ s など）、エネルギーの揺れ幅はどうなるでしょうか

## ルンゲ・クッタ法と solve_ivp

オイラー法は、1 ステップで傾きを 1 回だけ測ります。これを改良して、1 ステップの中で傾きを何回か測り、それらを組み合わせてより正確に進める方法の仲間が、**ルンゲ・クッタ法**です。たとえば有名な「4次のルンゲ・クッタ法」は、傾きを 4 回測り、決まった時刻までの全体の誤差が $h^4$ に比例します（$h$ を 10 分の 1 にすると、全体の誤差は 1 万分の 1 になります。1 ステップの誤差は $h^5$ に比例し、それが $1/h$ ステップ分積み重なって $h^4$ になる、という数え方は、オイラー法の $h^2\to h$ と同じです）。中身の導出は、この教材では扱いません。使う側は、名前と使い方を知っていれば十分です。

Python では、SciPy の `scipy.integrate.solve_ivp` が、ルンゲ・クッタ法の仲間（既定は `RK45`。4次と5次の結果を比べて、刻みを自動で調節する方法）で解いてくれます。使い方は、次の形です。

```text
sol = solve_ivp(f, (t_start, t_end), y0, t_eval=..., rtol=..., atol=...)
```

- `f(t, y)`：傾きを返す関数。引数の順番が `(t, y)` なのは、さきほどの `euler` と同じです
- `(t_start, t_end)`：解く時刻の範囲
- `y0`：初期値（リスト）
- `t_eval`：答えを知りたい時刻の配列。省くと、ソルバー（微分方程式を数値で解く関数。ここでは `solve_ivp`）が選んだ時刻だけで返ってくる
- `rtol`、`atol`：許容する誤差（相対と絶対）。1 ステップの誤差を、おおよそ $\mathrm{rtol}\times|y|+\mathrm{atol}$ 以下に抑えるように、刻みを自動で決める。既定は `rtol=1e-3`、`atol=1e-6`

結果 `sol` の主な中身は、`sol.t`（時刻の配列）、`sol.y`（値の配列。**行が変数、列が時刻**で、`euler` の `y` の向きとは逆です）、`sol.success`（うまく終われば `True`）、`sol.nfev`（`f` を呼んだ回数）です。冷却で試しましょう。

```python
t_eval = np.linspace(0, 50, 6)     # 0, 10, 20, ..., 50 分
sol = solve_ivp(cooling, (0, 50), [90.0], t_eval=t_eval)

print("成功したか：", sol.success)
print("sol.y の形（変数の数, 時刻の数）：", sol.y.shape)
for tt, TT in zip(sol.t, sol.y[0]):
    print(f"t = {tt:4.0f} 分  T = {TT:7.3f} ℃（厳密解 {cooling_exact(tt):7.3f} ℃）")
print("f を呼んだ回数：", sol.nfev)
```

既定の許容誤差でも、見たところ厳密解とほぼ同じ値が出ています（$t=50$ 分で $29.48$ ℃、厳密解 $29.47$ ℃）。許容誤差 `rtol` を小さくすると、どうなるでしょうか。オイラー法で同じ程度の誤差にするのに必要な計算の量と比べます。

```python
print("solve_ivp（RK45）：")
for rtol in [1e-3, 1e-6, 1e-9]:
    sol = solve_ivp(cooling, (0, 50), [90.0], rtol=rtol, atol=1e-10, t_eval=[50.0])
    err = abs(sol.y[0, -1] - cooling_exact(50.0))
    print(f"  rtol = {rtol:.0e}：誤差 {err:.1e} ℃、f を呼んだ回数 {sol.nfev}")

print("オイラー法：")
for h in [1.0, 0.1, 0.01]:
    t_num, y_num = euler(cooling, [90.0], 0.0, 50.0, h)
    err = abs(y_num[-1, 0] - cooling_exact(50.0))
    print(f"  h = {h:5.2f} 分：誤差 {err:.1e} ℃、f を呼んだ回数 {len(t_num) - 1}")
```

誤差が $10^{-5}$ ℃くらいのとき、ルンゲ・クッタ法は 60 回ほどの計算で済みます。オイラー法で同じ誤差にするには、誤差が $h$ に比例するので、$h=0.01$ 分の誤差 $3.8\times10^{-3}$ ℃を約 $400$ 分の 1 にする、つまり $h$ を約 $400$ 分の 1 にして、200 万回ほどの計算が必要です。ルンゲ・クッタ法は 1 ステップあたり何回か `f` を呼びますが、それを補って余りあります。ただし、「許容誤差 `rtol`」は、**1 ステップごとの誤差**の目安です。長い時間で積み重なった誤差が `rtol` の大きさに収まる保証はないので、後で見るように確かめが要ります。

## 式で解けない例：第9回の有限時間の発散

第9回「微分方程式とは（変わり方の決まりから先を求める）」では、$dy/dt=t-y^2$ で $y(0)=-1$ の曲線が、有限の時刻（$t\approx1.11$）で $-\infty$ に達すると述べました。`solve_ivp` に任せると、どう見えるでしょうか。

```python
def riccati(t, y):
    """dy/dt = t - y^2（単位の無い数）"""
    return t - y**2

sol = solve_ivp(riccati, (0, 2), [-1.0], rtol=1e-8, atol=1e-10)
print("成功したか：", sol.success)
print("止まった時刻：", sol.t[-1])
print("メッセージ：", sol.message)
```

`(0, 2)` の範囲を指定したのに、$t\approx1.107$ で止まり、`success` は `False`、メッセージは「刻みが数の間隔より小さくなった」という内容です。これは、答えが $-\infty$ に向かって急降下し、どれだけ刻みを細かくしても追いつけなくなった印です。第9回の「$t\approx1.11$ で発散する」という説明と合っています。**ソルバーが途中で止まるのは、故障でなく、情報**です。`sol.success` を見る習慣をつけましょう。

## 実例：空気抵抗のある投げ上げボールは、どこまで飛ぶか

身近な例で、式では解けない問題を解いてみましょう。ボールを斜めに投げます。空気抵抗がなければ、高校の物理で習った放物運動で、初速 $v_0=40\ \mathrm{m/s}$（時速 $144\ \mathrm{km}$）、角度 $45^\circ$ なら、射程は $v_0^2\sin2\theta/g\approx163\ \mathrm{m}$ です。空気抵抗を入れると、どうなるでしょうか。

速さの 2 乗に比例する抵抗（速さが速いときの、よい近似）を使います。抵抗は速度と逆向きで、大きさは $m\,k\,v^2$ とします。$k$ は

$$
k = \frac{\rho\,C_d\,A}{2m}\quad[\mathrm{1/m}]
$$

で決まります（$\rho$：空気の密度、$C_d$：抵抗係数、$A$：進行方向から見た断面積、$m$：質量）。野球のボール程度として、$m=0.145\ \mathrm{kg}$、直径 $0.074\ \mathrm{m}$、$\rho=1.2\ \mathrm{kg/m^3}$、$C_d=0.4$ のおよその値を使うと、$k\approx0.0071\ \mathrm{1/m}$ です（これは、おおよその値です。野球のボールの $C_d$ は速さや縫い目の向きで変わり、0.3〜0.5 くらいの値がよく使われます。また、ボールの回転で生じる横向きの力（揚力）は、ここでは入れません）。運動方程式は、$x$（水平）と $y$（鉛直）の成分に分けて、$v=\sqrt{v_x^2+v_y^2}$ として

$$
\frac{dv_x}{dt} = -k\,v\,v_x,\qquad
\frac{dv_y}{dt} = -g - k\,v\,v_y
$$

です。抵抗が速度と逆向きで大きさ $kv^2$ なので、成分は $-k\,v\cdot v_x$ のようになります。これに $dx/dt=v_x$、$dy/dt=v_y$ を加えた、変数が 4 つの 1階の式の組です。単位は、$k\,v\,v_x$ が $(\mathrm{1/m})\times(\mathrm{m/s})\times(\mathrm{m/s})=\mathrm{m/s^2}$ で、加速度と合っています。

地面に落ちた（$y=0$ に戻った）ところで止めるために、`solve_ivp` の「イベント」を使います。`events` に「0 になったら知らせる関数」を渡すと、その瞬間を見つけてくれます。

```python
mass = 0.145                      # ボールの質量 [kg]
area = np.pi * (0.074 / 2)**2     # 断面積 [m^2]
rho, c_d = 1.2, 0.4               # 空気の密度 [kg/m^3]、抵抗係数（おおよその値）
k_drag = rho * c_d * area / (2 * mass)   # [1/m]
print(f"k = {k_drag:.4f} 1/m")

def projectile(t, u, k=k_drag):
    """u = (x, y, vx, vy)。2乗に比例する空気抵抗のある運動"""
    x, y, vx, vy = u
    speed = np.hypot(vx, vy)
    return [vx, vy, -k * speed * vx, -g - k * speed * vy]

def hit_ground(t, u, k=k_drag):
    """高さ y が 0 になった瞬間に 0 を返す"""
    return u[1]
hit_ground.terminal = True      # そこで計算を止める
hit_ground.direction = -1       # 上から下へ横切るときだけ

def throw(angle_deg, speed=40.0, k=k_drag, rtol=1e-8):
    """投げ出してから落ちるまで解いて、sol を返す"""
    theta = np.radians(angle_deg)
    u0 = [0.0, 0.0, speed * np.cos(theta), speed * np.sin(theta)]
    return solve_ivp(projectile, (0, 30), u0, args=(k,), events=hit_ground, rtol=rtol, atol=1e-10, dense_output=True)

sol_drag = throw(45.0)
sol_vac = throw(45.0, k=0.0)       # 空気抵抗なし（k = 0）
range_drag = sol_drag.y_events[0][0][0]
range_vac = sol_vac.y_events[0][0][0]
print(f"空気抵抗なし：射程 {range_vac:.1f} m、滞空 {sol_vac.t_events[0][0]:.2f} s")
print(f"空気抵抗あり：射程 {range_drag:.1f} m、滞空 {sol_drag.t_events[0][0]:.2f} s")
```

`args=(k,)` は、`f` とイベントの関数に追加の引数（ここでは $k$）を渡す指定（`hit_ground` が、使わない `k` も受け取る形になっているのは、このためです）、`dense_output=True` は、あとで `sol.sol(時刻)` と書いて、任意の時刻の値を取り出せるようにする指定です。

`hit_ground.terminal = True` のように関数の名前の後に `.` で付けた値は、`solve_ivp` が読む目印です（`terminal` は「そこで計算を止めるか」、`direction` は「どちら向きに 0 を横切るときだけ知らせるか」）。

イベントが起きた瞬間の状態は `sol.y_events` に、時刻は `sol.t_events` に入ります。`sol.y_events[0][0][0]` の 3 つの番号は、順に「最初のイベント関数の」「1 回目に起きたときの」「状態 $(x,\,y,\,v_x,\,v_y)$ の最初の値」を指すので、これは着地した所の $x$、つまり射程です。

空気抵抗がなければ $163.2\ \mathrm{m}$（高校の式の値と一致）、あれば約 $90.6\ \mathrm{m}$ で、**射程は約 55% に縮みます**。軌道を描いて、形を見ましょう。

```python
fig, ax = plt.subplots()
for sol, label in [(sol_vac, "空気抵抗なし"), (sol_drag, "空気抵抗あり")]:
    tt = np.linspace(0, sol.t_events[0][0], 200)
    ax.plot(sol.sol(tt)[0], sol.sol(tt)[1], label=label)
ax.set_xlabel("水平距離 x [m]")
ax.set_ylabel("高さ y [m]")
ax.set_aspect("equal")
ax.legend()
plt.show()

vx_end, vy_end = sol_drag.y_events[0][0][2:]
print(f"空気抵抗あり：着地の速さ {np.hypot(vx_end, vy_end):.1f} m/s（投げ出しは 40 m/s）")
```

空気抵抗のある軌道は、上りより下りが急になり、左右対称でなくなります。着地の速さは、投げ出しよりかなり遅くなります（運動エネルギーが空気に奪われたからです）。空気抵抗なしでは、高さの最大が $40.8\ \mathrm{m}$（$v_0^2\sin^2\theta/2g$）ですが、あるとおよそ $28.7\ \mathrm{m}$ にとどまります。

### やってみよう

- `angle_deg` を $30^\circ$、$60^\circ$ に変えて、射程を調べてみましょう。空気抵抗なしでは、$30^\circ$ と $60^\circ$ は射程が同じです。空気抵抗があると、どうなるでしょうか
- `k_drag` を $2$ 倍、$0.5$ 倍にして、射程がどう変わるか見ましょう。軽くて大きい（$k$ が大きい）ボールは、どうなるでしょうか

## 刻みの選び方と、答えを鵜呑みにしない確かめ方

数値で解いた答えは、**厳密解がない問題では、正しいかどうかを答えの側から教えてくれません**。計算は動き、グラフも描けますが、刻みが粗すぎれば、もっともらしい間違いが出ます（ばねのエネルギーが増える例で見ました）。確かめ方の基本は、これです。

1. **刻みを半分にして、答えが変わらないか見る**（許容誤差なら、`rtol` を 100 分の 1 にする）。変わらなければ、その精度までは信用できる。大きく変わるなら、まだ粗い
2. **物理で分かっていることと比べる**。エネルギーが保存するはずなら保存しているか、空気抵抗を 0 にしたら高校の式に戻るか、極端な場合（$k\to0$）に答えが合うか
3. **ソルバーの報告を読む**。`sol.success` と `sol.message` を見る

1 の確認を、やってみましょう。まず、オイラー法の冷却で、刻みを半分にしたときの差を見ます。誤差が $h$ に比例する（1次の）方法では、刻み $h$ と $h/2$ の答えの差が、ほぼ「$h/2$ のほうの誤差」になります。

```python
def cool_at_50(h):
    t_num, y_num = euler(cooling, [90.0], 0.0, 50.0, h)
    return y_num[-1, 0]

print("刻み h [分]   t=50 分の温度 [℃]   半分にしたときの差 [℃]   本当の誤差 [℃]")
for h in [5.0, 2.5, 1.25, 0.625]:
    now, half = cool_at_50(h), cool_at_50(h / 2)
    print(f"{h:10.3f}   {now:16.4f}   {abs(half - now):20.4f}   {abs(half - cooling_exact(50.0)):14.4f}")
```

「半分にしたときの差」は、右端の「（半分にしたほうの）本当の誤差」とだいたい同じ大きさです。つまり、厳密解を知らなくても、**刻みを半分にした差から、誤差の大きさを見積もれます**（差がそのまま「半分にしたほうの誤差」になるのは、1次の方法の場合です。誤差が $h^p$ に比例する方法なら、差は「半分にしたほうの誤差」の $2^p-1$ 倍になるので、差を $2^p-1$ で割って見積もります）。

次に、空気抵抗のあるボールの射程を、許容誤差を変えて調べます。

```python
for rtol in [1e-3, 1e-6, 1e-9]:
    sol = throw(45.0, rtol=rtol)
    print(f"rtol = {rtol:.0e}：射程 {sol.y_events[0][0][0]:.6f} m、f を呼んだ回数 {sol.nfev}")
```

3 つの射程は、`rtol=1e-6` と `1e-9` では小数点以下 5 桁まで、`rtol=1e-3` でも約 $0.02\ \mathrm{m}$ の違いしかありません。このボールの射程を「約 $90.6\ \mathrm{m}$」と言うのに、問題はありません。もし、`rtol` を変えて答えが目に見えて動くなら、その桁は信用できません。

最後に、さきほどの例と同じく、**長い時間は別**であることを確かめます。ばねを、`solve_ivp` の既定に近い許容誤差で、100 周期（$100\ \mathrm{s}$）解いてみます。

```python
t_long = np.linspace(0, 100, 1001)
for rtol in [1e-3, 1e-6, 1e-9]:
    sol = solve_ivp(spring, (0, 100), [1.0, 0.0], rtol=rtol, atol=1e-9, t_eval=t_long)
    E_ratio = energy(sol.y.T)[-1] / energy(sol.y.T)[0]
    max_err = np.abs(sol.y[0] - np.cos(omega * t_long)).max()
    print(f"rtol = {rtol:.0e}：100 s 後のエネルギーは最初の {E_ratio:.5f} 倍、位置のずれの最大 {max_err:.1e} m、f を呼んだ回数 {sol.nfev}")
```

`rtol=1e-3` では、100 周期後にエネルギーが約 $1.3\%$ 減り、位置のずれは最大 $0.19\ \mathrm{m}$ まで育っています（ずれは、周期の長さがわずかにずれて積み重なるためです）。1 ステップの誤差は `rtol` の範囲にあっても、**長い時間を追うと、小さな誤差が積み重なる**のです。`rtol` を厳しくすれば減りますが、計算の回数は増えます（上の `nfev`）。長い時間の計算は、「何周期か」「どれだけ長く」を決めたうえで、許容誤差を変えて確かめます。

まとめると、刻みや許容誤差は、「速い変化を見逃さない（目安は、変化の特徴的な時間 $\tau$ や周期より十分に小さく）」「長い時間を追うなら、さらに小さく」で決め、**必ず 1 度は刻みを半分（`rtol` を厳しく）にして答えが変わらないことを見る**、という手順で選びます。

## 例題

### 問1：誤差の減り方を確かめる（値を変えるだけ）

放射性崩壊 $dN/dt=-\lambda N$（$\lambda=0.1\ \mathrm{s^{-1}}$、$N(0)=1000$ 個）を、オイラー法で $t=20\ \mathrm{s}$ まで解きます。(1) 刻み $h=1,\ 0.5,\ 0.25,\ 0.125\ \mathrm{s}$ で、$t=20\ \mathrm{s}$ の個数を求め、厳密解 $N=1000\,e^{-2}$ との差を表にしましょう。(2) $h$ を半分にしたとき、誤差が何倍になるかを読み取りましょう。(3) 厳密解を使わずに、「刻みを半分にした差」から、誤差の見積もりを出し、本当の誤差と比べましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。この回の `euler(f, y0, t_start, t_end, h)` に、崩壊の式の右辺を関数として渡して、最後の時刻の値だけを取り出すには、どう書けばよいですか」

### 問2：振り子を solve_ivp で解く（値を変えるだけ）

振り子（長さ $L=1\ \mathrm{m}$）の角度 $\theta$ [rad] は、$d^2\theta/d t^2=-(g/L)\sin\theta$ に従います（第9回「微分方程式とは（変わり方の決まりから先を求める）」で出てきた、式で書けない式です）。変数は $(\theta,\ \omega_\theta=d\theta/dt)$ の組にします。(1) 最初に $\theta_0=1.5\ \mathrm{rad}$（約 $86^\circ$）まで持ち上げて静かに離し、$0\le t\le10\ \mathrm{s}$ の $\theta(t)$ を `solve_ivp` で解いてグラフにしましょう。(2) 小さい振れの近似解 $\theta_0\cos(\sqrt{g/L}\,t)$ を重ね、ずれ方を見ましょう。(3) 振れ角を $0.1\ \mathrm{rad}$ にすると、2 つはどれくらい重なるでしょうか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。2階の式 θ'' = -(g/L) sin θ を、solve_ivp に渡せる『変数が2つの1階の式』の関数にするには、どう書けばよいですか」

### 問3：空気抵抗のある落下（自分で考える）

空気抵抗が速さの 2 乗に比例するとき、静かに落とした物の下向きの速さ $u$ [m/s] は $du/dt=g-k\,u^2$ に従います（$k=0.0071\ \mathrm{1/m}$、$u(0)=0$）。(1) `solve_ivp` で $0\le t\le20\ \mathrm{s}$ を解き、$u(t)$ をグラフにしましょう。(2) $t$ が大きいとき、$u$ はどんな値に近づくでしょうか。傾き $du/dt$ が 0 になる条件から、式で予想を立ててから、グラフの値と比べましょう。(3) `rtol` を $10^{-3}$ と $10^{-9}$ にして、$t=20\ \mathrm{s}$ の $u$ が変わらないことを確かめましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。du/dt = g - k u² で、速さが一定になる（これ以上増えなくなる）のは、u がどんな値のときですか。この条件から終端速度を出すには、どう式を変形しますか」

### 問4：飛距離が最大の角度を探す（自分で考える）

この回の実例のボール（初速 $40\ \mathrm{m/s}$、$k=0.0071\ \mathrm{1/m}$）で、投げ出す角度を $10^\circ$ から $80^\circ$ まで $5^\circ$ ずつ変えて、射程を計算しましょう。(1) 角度と射程のグラフを描きましょう。(2) 射程が最大になる角度は、空気抵抗なしの $45^\circ$ より大きいでしょうか、小さいでしょうか。(3) その結果が物理的に納得できるか、理由を言葉で考えましょう（空気抵抗は、速さが速いほど大きい）。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。角度を変えながら、solve_ivp の結果（イベントで見つけた着地点の x）をリストに集めて、グラフに描くには、どう書けばよいですか」

## この回のポイント

- オイラー法は「今の傾き × 刻み $h$」で次の値を予想する方法で、前進差分の逆読み。誤差はおよそ $h$ に比例する（1次の方法）ので、誤差を 10 分の 1 にするには刻みを 10 分の 1 にする。2階の式は、速度を加えて「位置と速度の組」の1階の式にすれば解ける
- オイラー法でばねを長く解くと、エネルギーが毎ステップ $(1+h^2\omega^2)$ 倍になって増え続ける。半陰的オイラー法（先に $v$、更新した $v$ で $x$）は、エネルギーが揺れるだけで増えない。式で解けない問題や正確さが要るときは、ルンゲ・クッタ法の `scipy.integrate.solve_ivp`（`t_eval`、`rtol`、`atol`）を使う
- 数値の答えは鵜呑みにしない。刻みを半分に（`rtol` を厳しく）して変わらないか、物理で分かっていること（保存則、極端な場合）と合うか、`sol.success` は `True` かを確かめる。長い時間は誤差が積み重なる

次は、式で解ける 1階の微分方程式を、紙と鉛筆で解く方法に進みます。第11回「1階の微分方程式を解く（変数分離）」で扱います。

## 解答

### 問1の解答

```python
lam_n = 0.1       # 崩壊定数 [1/s]
def decay(t, y):
    return -lam_n * y

exact = 1000 * np.exp(-lam_n * 20)
prev_err = None
values = {}
for h in [1.0, 0.5, 0.25, 0.125]:
    t_num, y_num = euler(decay, [1000.0], 0.0, 20.0, h)
    values[h] = y_num[-1, 0]
    err = abs(values[h] - exact)
    ratio = "" if prev_err is None else f"（前の誤差の {err / prev_err:.2f} 倍）"
    print(f"h = {h:5.3f} s：N(20) = {values[h]:.4f} 個、誤差 {err:.4f} 個 {ratio}")
    prev_err = err
print(f"厳密解：{exact:.4f} 個")

# (3) 刻みを半分にした差から、誤差を見積もる
for h in [1.0, 0.5, 0.25]:
    est = abs(values[h / 2] - values[h])
    true_err = abs(values[h / 2] - exact)
    print(f"h = {h:5.3f} と半分の差 {est:.4f} 個 ／ 半分にしたほうの本当の誤差 {true_err:.4f} 個")
```

(1)(2) 誤差は、$h$ が半分になるごとに、およそ半分になります（約 $0.5$ 倍）。1次の方法の振る舞いです。(3) 「刻みを半分にした差」は、「半分にしたほうの本当の誤差」に近い値になります。厳密解を知らなくても、答えがどの程度信用できるかが分かります。

### 問2の解答

```python
L_p = 1.0     # 振り子の長さ [m]

def pendulum(t, u):
    """u = (theta, dtheta/dt)"""
    theta, dtheta = u
    return [dtheta, -(g / L_p) * np.sin(theta)]

t_eval = np.linspace(0, 10, 500)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), sharey=False)
for ax, theta0 in zip(axes, [1.5, 0.1]):
    sol = solve_ivp(pendulum, (0, 10), [theta0, 0.0], t_eval=t_eval, rtol=1e-8, atol=1e-10)
    small = theta0 * np.cos(np.sqrt(g / L_p) * t_eval)     # 小さい振れの近似解
    ax.plot(sol.t, sol.y[0], label="solve_ivp（sin θ のまま）")
    ax.plot(t_eval, small, "k--", linewidth=0.8, label="近似解 θ0 cos(√(g/L) t)")
    ax.set_title(f"最初の角度 {theta0} rad")
    ax.set_xlabel("時刻 t [s]")
    ax.set_ylabel("角度 θ [rad]")
    ax.legend(fontsize=7)
    diff = np.abs(sol.y[0] - small)
    print(f"θ0 = {theta0} rad：10 s 後の角度のずれ {diff[-1]:.4f} rad、0〜10 s でのずれの最大 {diff.max():.4f} rad")
plt.show()
```

(1)(2) $\theta_0=1.5\ \mathrm{rad}$ では、本当の振り子は近似解より周期が長く、周期の違いが積み重なって、山と谷の位置が大きくずれていきます（10 s 後の角度の差は約 $1.9\ \mathrm{rad}$ で、振れ幅 $1.5\ \mathrm{rad}$ より大きくなります）。(3) $\theta_0=0.1\ \mathrm{rad}$ では、2 つはグラフでほとんど重なります。ずれの最大は約 $0.002\ \mathrm{rad}$（振れ幅の約 2%）です。それでもわずかに周期が違うので、時間が経つとずれが育ちます（10 s ちょうどのずれが小さいのは、その時刻がたまたま山の近くだからです）。$\sin\theta\approx\theta$ の近似は、小さな振れでよく合いますが、長く追うと差が出ます。

### 問3の解答

```python
k_fall = 0.0071

def fall_drag(t, u):
    """u = (速さ,)  du/dt = g - k u^2"""
    return [g - k_fall * u[0]**2]

t_eval = np.linspace(0, 20, 200)
sol = solve_ivp(fall_drag, (0, 20), [0.0], t_eval=t_eval, rtol=1e-8, atol=1e-10)

fig, ax = plt.subplots()
ax.plot(sol.t, sol.y[0])
ax.axhline(np.sqrt(g / k_fall), color="k", linestyle="--", linewidth=0.8, label="終端速度 √(g/k)")
ax.set_xlabel("時刻 t [s]")
ax.set_ylabel("下向きの速さ u [m/s]")
ax.legend()
plt.show()

print(f"終端速度 sqrt(g/k) = {np.sqrt(g / k_fall):.2f} m/s、t = 20 s の速さ = {sol.y[0, -1]:.2f} m/s")
for rtol in [1e-3, 1e-9]:
    s = solve_ivp(fall_drag, (0, 20), [0.0], rtol=rtol, atol=1e-12, t_eval=[20.0])
    print(f"rtol = {rtol:.0e}：u(20 s) = {s.y[0, -1]:.6f} m/s")
```

(2) 速さが一定になると $du/dt=0$ で、$g=ku^2$ から終端速度 $u_t=\sqrt{g/k}\approx37.2\ \mathrm{m/s}$ です。グラフもその値に近づき、$t=20\ \mathrm{s}$ でほぼ到達します。(3) `rtol` を変えても、$37.16\ \mathrm{m/s}$ まで同じで、答えは信用できます。

### 問4の解答

```python
angles = np.arange(10, 85, 5)
ranges = np.array([throw(a).y_events[0][0][0] for a in angles])
ranges_vac = np.array([throw(a, k=0.0).y_events[0][0][0] for a in angles])

fig, ax = plt.subplots()
ax.plot(angles, ranges, "o-", label="空気抵抗あり")
ax.plot(angles, ranges_vac, "s--", label="空気抵抗なし")
ax.set_xlabel("投げ出す角度 [度]")
ax.set_ylabel("射程 [m]")
ax.legend()
plt.show()

print(f"空気抵抗あり：射程最大は {angles[ranges.argmax()]} 度で {ranges.max():.1f} m")
print(f"空気抵抗なし：射程最大は {angles[ranges_vac.argmax()]} 度で {ranges_vac.max():.1f} m")
```

(2) 空気抵抗があるときの最大は $40^\circ$ で、約 $91.5\ \mathrm{m}$ です。$45^\circ$ より小さくなります（刻みが $5^\circ$ なので、最大の位置は $\pm5^\circ$ 程度の幅で読みます。$1^\circ$ 刻みで調べると、40° と 41° がほぼ同じで最大です）。(3) 空気抵抗がなければ、水平方向の速さ $v_0\cos\theta$ は飛んでいる間ずっと変わらず、射程は「水平の速さ × 空中にいる時間 $2v_0\sin\theta/g$」です。角度を上げると水平の速さは減り、空中の時間は増えるので、そのつりあいで $45^\circ$ が最適でした（$2\sin\theta\cos\theta=\sin2\theta$ が最大になる角度）。空気抵抗があると、空中にいる間ずっと水平方向の速さも削られます。高く投げて空中の時間を延ばしても、延びた時間（飛行の後半）には水平の速さがもう落ちているので、その分の射程の伸びは小さくなります。一方、投げ出しの水平の速さ $v_0\cos\theta$ は、角度を低くするほど大きくなります。そのため、$45^\circ$ より少し低めに投げたほうが、遠くに届きます（ここは定性的な説明で、最大の角度の値そのものは数値で求めたものです）。

次の回：第11回「1階の微分方程式を解く（変数分離）」
