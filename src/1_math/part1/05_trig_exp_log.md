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

# 教材1「物理のための数学」第1部 第5回　三角関数・指数関数・対数関数の微分と積分

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/1_math/part1/05_trig_exp_log.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

**この回でできるようになること**

- 弧度法（ラジアン）で角を表し、$\sin x$ の微分が $\cos x$ になるのはラジアンのときだけであることを、数値で説明できる
- $\sin(\omega t)$ の微分と積分、$e^{kt}$ や $e^{-t/\tau}$ の微分と積分、$\ln x$ の微分と $\int \frac{1}{x}\,dx = \ln|x|$ を使い、SymPy と数値で確かめられる
- 放射性崩壊・コンデンサーの放電・冷めるコーヒーのような「指数関数で減る量」を式で読み、片対数グラフで直線にして、時定数や半減期を読み取れる

**先に済ませておく回**：第3回「微分の復習：変わる速さを表す」、第4回「積分の復習：少しずつ足し合わせる」

```python
!pip install matplotlib-fontja
```

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib_fontja
import sympy as sp
from scipy import integrate, constants
```

## 角の測り方：度とラジアン

ブランコや振り子の揺れ、回る車輪、音や電波の波。物理には、同じことを繰り返す動き（**振動**）がたくさんあります。それを表すのが $\sin$ と $\cos$ です。その前に、角の測り方を決めておきましょう。

日常では、1 周を $360^\circ$ とする **度** を使います。物理では、**弧度法**（単位は **ラジアン**、記号 rad）を使います。半径 $r$ の円で、円周に沿って長さ $s$ の弧を取ったとき、その弧に対する中心角を

$$
\theta = \frac{s}{r} \quad [\mathrm{rad}]
$$

と決めます。半径と同じ長さの弧に対する角が 1 rad です。円周は $2\pi r$ なので、1 周は $2\pi\ \mathrm{rad}$ です。つまり

$$
360^\circ = 2\pi\ \mathrm{rad}, \qquad 180^\circ = \pi\ \mathrm{rad}, \qquad 1\ \mathrm{rad} = \frac{180^\circ}{\pi} \approx 57.3^\circ
$$

です。$s$ も $r$ も長さなので、$\theta = s/r$ は長さ ÷ 長さで、単位が消えます。ラジアンは「割合」で決めた角なので、実は単位の無い数です（rad と書くのは、角だと分かりやすくするためです）。第2回「物理の量と単位、次元で式を確かめる」でやった次元の見方では、ラジアンは「次元が無い」量になります。

```python
degrees = np.array([0, 30, 45, 60, 90, 180, 360])
radians = np.deg2rad(degrees)    # 度をラジアンに直す（np.radians でも同じ）
for d, r in zip(degrees, radians):
    print(f"{d:4d}° = {r:.4f} rad = {r/np.pi:.4f} π rad")

# 半径 0.30 m の円を 40° 回ったときの弧の長さ s = r θ
r_circle = 0.30                        # 半径 [m]
theta = np.deg2rad(40)                 # 角 [rad]
print(f"弧の長さ s = r θ = {r_circle * theta:.4f} m")
```

弧の長さ $s = r\theta$ が、そのまま掛け算で出るのが、ラジアンの良いところです。度のままだと $s = \dfrac{2\pi r\,\theta^\circ}{360}$ のように、余計な数が付きます。

## なぜ物理ではラジアンを使うのか

理由は、**微分したときに、余計な数が出てこない** からです。第3回「微分の復習：変わる速さを表す」の定義どおりに $\sin x$ を微分してみます。

$$
\frac{d}{dx}\sin x = \lim_{h\to 0}\frac{\sin(x+h)-\sin x}{h}
= \lim_{h\to 0}\left[\sin x\cdot\frac{\cos h - 1}{h} + \cos x\cdot\frac{\sin h}{h}\right]
$$

加法定理 $\sin(x+h) = \sin x\cos h + \cos x\sin h$ を使いました。ここで決め手になるのは、次の極限です。

$$
\lim_{h\to 0}\frac{\sin h}{h} = 1 \qquad (h \text{ はラジアン})
$$

円で考えましょう（紙に描いてみると分かりやすいです）。半径 1 の円で、中心角 $h$ [rad] の弧の長さは $h$ です。弧の端から横軸に下ろした縦線の長さは $\sin h$ です。$h$ が小さいと、弧と縦線はほとんど同じ長さになります。つまり $\sin h \approx h$ です。

```python
h_values = np.array([1.0, 0.5, 0.1, 0.01, 0.001])
for h in h_values:
    print(f"h = {h:<6}  sin(h) = {np.sin(h):.6f}   sin(h)/h = {np.sin(h)/h:.7f}")

x = np.linspace(-3, 3, 400)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
axes[0].plot(x, np.sin(x), label=r"$\sin h$")
axes[0].plot(x, x, "--", label=r"$h$")
axes[0].set_ylim(-1.5, 1.5)
axes[0].set_xlabel("h [rad]")
axes[0].set_ylabel("値")
axes[0].set_title("原点の近くでは sin h ≈ h")
axes[0].legend()

x2 = np.linspace(0.01, 3, 400)
axes[1].plot(x2, np.sin(x2) / x2)
axes[1].axhline(1, color="gray", linestyle=":")
axes[1].set_xlabel("h [rad]")
axes[1].set_ylabel("sin(h) / h")
axes[1].set_title("h → 0 で sin(h)/h → 1")
plt.tight_layout()
plt.show()
```

$h$ を小さくすると、$\sin h / h$ は 1 に近づいていきます（$h = 0.1$ で $0.998334$、$h = 0.001$ で $0.9999998$ ほど）。もう 1 つの極限 $\dfrac{\cos h - 1}{h}$ は、$h \to 0$ で 0 に近づきます（下の「やってみよう」で確かめます）。すると

$$
\frac{d}{dx}\sin x = \sin x \cdot 0 + \cos x\cdot 1 = \cos x
$$

となります。

もし角を度で測ったら、どうなるでしょうか。$h$ 度は $h\cdot\dfrac{\pi}{180}$ rad なので、度で測った $h$ に対する $\sin h/h$ は

```python
h_deg = np.array([1.0, 0.1, 0.01])           # 度で測った小さな角
ratio_deg = np.sin(np.deg2rad(h_deg)) / h_deg
print("度で測った sin(h)/h :", ratio_deg)
print("π / 180            :", np.pi / 180)
```

$h \to 0$ で 1 でなく $\pi/180 \approx 0.017453$ に近づきます。度で測ると、微分するたびに $\pi/180$ という余計な数が出てきて、式が汚くなります。ラジアンなら出てきません。**この回でも、これ以降も、$\sin$・$\cos$ の中の角は、断らない限りラジアン** です。

### やってみよう

- `h_values` を `np.array([0.5, 0.05, 0.005])` などに変えて、$\sin h / h$ がどう変わるか見ましょう
- 上のコードの最後に `print((np.cos(h_values) - 1) / h_values)` を足して、$\dfrac{\cos h - 1}{h}$ が 0 に近づくことを確かめましょう。$h$ が正と負のどちらでも同じでしょうか
- Python の `np.sin` は、中の数をラジアンとして読みます。`np.sin(90)` と `np.sin(np.deg2rad(90))` を計算して、違いを見ましょう

## $\sin$ と $\cos$ の微分

同じようにすれば $\cos x$ の微分も出せて、次のようになります。

$$
\frac{d}{dx}\sin x = \cos x, \qquad \frac{d}{dx}\cos x = -\sin x
$$

（$\cos$ の微分に負の符号が付くのは、$0 < x < \pi$ では $\cos x$ が減っていくグラフ（傾きが負）で、そこでは $\sin x$ が正なので、傾きは $-\sin x$ と符号が合うからです）。SymPy と数値微分（第3回「微分の復習：変わる速さを表す」で使った中心差分）で確かめましょう。

```python
x = sp.symbols("x")
print("(sin x)' =", sp.diff(sp.sin(x), x))
print("(cos x)' =", sp.diff(sp.cos(x), x))
print("(sin x)'' =", sp.diff(sp.sin(x), x, 2), "   ← 2 回微分すると元の符号が逆になる")

# 数値微分（中心差分）で x0 = 1 rad のときを確かめる
x0 = 1.0       # [rad]
h = 1e-5
numeric = (np.sin(x0 + h) - np.sin(x0 - h)) / (2 * h)
print(f"中心差分 = {numeric:.8f}   cos(1) = {np.cos(x0):.8f}")
```

「$\sin$ を 2 回微分すると $-\sin$ になる」ことは、第13回「振動の式を解く（2階の線形微分方程式）」で大活躍します。ばねにつながれたおもりの動きなど、元の形に戻って符号が逆になる動きは、$\sin$ や $\cos$ で表せるからです。

グラフでも見ておきます。$\sin x$ の傾き（接線の傾き）が $\cos x$ の値になっています。$\sin x$ が山の頂上のとき（傾き 0）、$\cos x = 0$ です。

```python
xs = np.linspace(0, 2 * np.pi, 400)
fig, ax = plt.subplots()
ax.plot(xs, np.sin(xs), label=r"$\sin x$")
ax.plot(xs, np.cos(xs), label=r"$\cos x$（$\sin x$ の傾き）")
ax.axhline(0, color="gray", linewidth=0.5)
ax.set_xlabel("x [rad]")
ax.set_ylabel("値")
ax.legend()
plt.show()
```

## 振動の式 $\sin(\omega t)$ と角振動数 $\omega$

時間 $t$ [s] で振動する量は、$\sin(\omega t)$ の形で表せます。**角振動数** $\omega$ は、1 秒あたりに進む位相（$\sin$ の中の角）で、単位は rad/s です。$\omega t$ の単位は $\mathrm{rad/s}\times\mathrm{s} = \mathrm{rad}$ となって、確かに角です。

1 回の振動にかかる時間（**周期** $T$）では、$\omega T = 2\pi$ になるので

$$
T = \frac{2\pi}{\omega}, \qquad f = \frac{1}{T} = \frac{\omega}{2\pi}
$$

です（$f$ は **振動数**で、単位は Hz。1 秒あたりの振動の回数です）。例えば、家庭用の交流電源は東日本では $f = 50\ \mathrm{Hz}$（西日本では $60\ \mathrm{Hz}$）なので、東日本では $\omega = 2\pi\times 50 \approx 314\ \mathrm{rad/s}$ です。

ばねにつながれたおもりが、$x(t) = A\sin(\omega t)$ で動くとします（$A$ は振幅 [m]）。速度と加速度は、連鎖律（第3回「微分の復習：変わる速さを表す」）で $u = \omega t$ とおくと、$\dfrac{du}{dt} = \omega$ なので

$$
v(t) = \frac{dx}{dt} = A\omega\cos(\omega t), \qquad a(t) = \frac{dv}{dt} = -A\omega^2\sin(\omega t) = -\omega^2 x(t)
$$

となります。$\omega$ が前に出てくることに注意しましょう。単位を確かめます。$A\omega$ は $\mathrm{m}\times\mathrm{rad/s}$ で、rad は単位の無い数として扱えば $\mathrm{m/s}$ で速さの単位です。$A\omega^2$ は $\mathrm{m/s^2}$ で加速度の単位です。

また、$a = -\omega^2 x$ は、「位置が正の向きにずれているほど、加速度は負の向きに大きい」という、**振動の式** です。

逆に、速度から位置を求めるには積分します。第4回「積分の復習：少しずつ足し合わせる」の置換積分、$\int f(ax+b)\,dx = \dfrac{1}{a}F(ax+b)+C$（$F$ は $f$ の原始関数）を使います。$\sin(\omega t)$ は、$f = \sin$、$a = \omega$、$b = 0$ の場合です。$u = \omega t$ とおくと $\dfrac{du}{dt} = \omega$、つまり $dt = \dfrac{du}{\omega}$ なので

$$
\int \sin(\omega t)\,dt = \frac{1}{\omega}\int\sin u\,du = -\frac{1}{\omega}\cos(\omega t) + C, \qquad
\int \cos(\omega t)\,dt = \frac{1}{\omega}\sin(\omega t) + C
$$

です。微分では $\omega$ が前に付き、積分では $\dfrac{1}{\omega}$ が前に付く、と覚えておきましょう。

```python
t, A = sp.symbols("t A", positive=True)
omega = sp.symbols("omega", positive=True)

x_expr = A * sp.sin(omega * t)
v_expr = sp.diff(x_expr, t)
a_expr = sp.diff(v_expr, t)
print("x =", x_expr)
print("v =", v_expr)
print("a =", a_expr)

print("∫ sin(ωt) dt =", sp.integrate(sp.sin(omega * t), t))
print("∫ cos(ωt) dt =", sp.integrate(sp.cos(omega * t), t))

# 速度 v = A ω cos(ωt) を積分して、位置の変化を求める（0 から T/4 まで、T = 2π/ω）
T = 2 * sp.pi / omega
shift = sp.integrate(v_expr, (t, 0, T / 4))
print("0 から T/4 までの位置の変化 =", sp.simplify(shift), "  ← 振幅 A に等しい")
```

最後の行は、「中心（$x = 0$）から出発して、周期の 4 分の 1 の時間で、振幅 $A$ のところまで行く」という動きを表しています。

数値でも見ておきましょう。$A = 0.05\ \mathrm{m}$、周期 $T = 0.5\ \mathrm{s}$（$f = 2\ \mathrm{Hz}$）の振動です。

```python
A_val = 0.05                       # 振幅 [m]
T_val = 0.5                        # 周期 [s]
omega_val = 2 * np.pi / T_val      # 角振動数 [rad/s]

tt = np.linspace(0, 1.0, 500)
x_t = A_val * np.sin(omega_val * tt)
v_t = A_val * omega_val * np.cos(omega_val * tt)
a_t = -A_val * omega_val**2 * np.sin(omega_val * tt)

print(f"ω = {omega_val:.3f} rad/s")
print(f"速さの最大 A ω   = {A_val * omega_val:.3f} m/s")
print(f"加速度の最大 A ω² = {A_val * omega_val**2:.2f} m/s²")

fig, axes = plt.subplots(3, 1, figsize=(7, 6), sharex=True)
axes[0].plot(tt, x_t)
axes[0].set_ylabel("位置 x [m]")
axes[1].plot(tt, v_t, color="tab:orange")
axes[1].set_ylabel("速度 v [m/s]")
axes[2].plot(tt, a_t, color="tab:green")
axes[2].set_ylabel("加速度 a [m/s²]")
axes[2].set_xlabel("時間 t [s]")
plt.tight_layout()
plt.show()
```

位置が $0$ を通るときに速さが最大で、位置が端（$\pm A$）に来たときに速さが $0$ になっています。一方、加速度は端で最大です。

### やってみよう

- `T_val` を 0.25 や 1.0 に変えて、$\omega$、速さの最大、加速度の最大がどう変わるか見ましょう。周期を半分にすると、速さの最大は何倍、加速度の最大は何倍になるでしょうか
- 同じ振幅で、速く振動するほど加速度が大きくなる理由を、$a = -\omega^2 x$ から説明してみましょう

## ネイピア数 $e$ と、$e^x$ の微分

次は、**増え方が今の量に比例する** 量です。細菌が増える、預金に利子が付く、放射性の原子が減る、コーヒーが冷める。これらは「今の量が多いほど、変化も大きい」という形です。式で書くと

$$
\frac{dy}{dt} = k\,y \qquad (k \text{ は定数})
$$

です。この式を満たす関数は何でしょうか。$a^x$ という形の関数を調べてみます。$a^x$ の微分を定義から書くと

$$
\frac{d}{dx}a^x = \lim_{h\to 0}\frac{a^{x+h}-a^x}{h} = a^x\cdot\lim_{h\to 0}\frac{a^h - 1}{h}
$$

です。$a^x$ の微分は、$a^x$ 自身に、$x$ によらない数 $\displaystyle\lim_{h\to 0}\frac{a^h-1}{h}$ を掛けたものです。この数（原点での傾き）は $a$ によって決まります。数値で見ましょう。

```python
h = 1e-6
for a in [2, 2.5, 3]:
    slope0 = (a**h - 1) / h     # x = 0 での傾き（a^0 = 1 なので、傾き = 微分係数）
    print(f"a = {a}:  原点での傾き ≈ {slope0:.5f}")
```

$a = 2$ では傾きが $0.69$ ほどで 1 より小さく、$a = 3$ では $1.10$ ほどで 1 より大きくなります。$2$ と $3$ の間に、傾きがちょうど 1 になる底があるはずです。それが **ネイピア数** $e$ です。

$$
e = 2.71828\ldots, \qquad \lim_{h\to 0}\frac{e^h - 1}{h} = 1
$$

$e$ は、$\left(1+\dfrac{1}{n}\right)^n$ の $n\to\infty$ の極限としても出てきます。

```python
for n in [1, 10, 100, 10_000, 1_000_000]:
    print(f"n = {n:>9}   (1 + 1/n)^n = {(1 + 1/n)**n:.6f}")
print("e =", np.e)
```

$n$ を大きくすると $2.718\ldots$ に近づいていきます（$n = 1$ では 2 ですが、$n = 10^6$ では $2.718280$ ほど）。

こうして決めた底 $e$ なら、傾きの数が 1 なので

$$
\frac{d}{dx}e^x = e^x
$$

です。**微分しても形が変わらない** 関数です。$e^x$ は「$\exp(x)$」とも書きます。さらに連鎖律を使うと、定数 $k$ に対して

$$
\frac{d}{dt}e^{kt} = k\,e^{kt}, \qquad \int e^{kt}\,dt = \frac{1}{k}e^{kt} + C \quad (k\neq 0)
$$

となります。積分は、$\sin(\omega t)$ のときと同じ $ax+b$ の置換です。これで $\dfrac{dy}{dt} = ky$ の答えが分かりました。$y = y_0 e^{kt}$（$y_0$ は $t = 0$ の値）は、$\dfrac{dy}{dt} = k y_0 e^{kt} = ky$ を満たします。

```python
t, k = sp.symbols("t k", positive=True)
print("(e^x)'      =", sp.diff(sp.exp(x), x))
print("(e^(kt))'   =", sp.diff(sp.exp(k * t), t))
print("∫ e^(kt) dt =", sp.integrate(sp.exp(k * t), t))

# 数値でも：x0 = 1 での微分が e^1 に一致するか（中心差分）
x0, h = 1.0, 1e-5
print(f"中心差分 = {(np.exp(x0 + h) - np.exp(x0 - h)) / (2 * h):.7f}   e = {np.e:.7f}")
```

## 指数関数の物理：減っていく量と時定数

$k < 0$ のとき、$y_0 e^{kt}$ は時間とともに減っていきます。物理では、$k = -\dfrac{1}{\tau}$ と書いて

$$
y(t) = y_0\,e^{-t/\tau}
$$

とすることがよくあります。$\tau$（ギリシャ文字のタウ）を **時定数** といい、単位は時間 [s] です。$e$ の肩（指数）には、単位の無い数しか乗せられません。$e^{x}$ は $1 + x + \dfrac{x^2}{2} + \cdots$ のように $x$ の何乗かを足し合わせた形に書けるので（第6回「近くを直線や放物線で近づける（テイラー展開）」で出てきます）、$x$ に単位があると、単位の違うもの（例えば s と s²）を足すことになってしまうからです。$t/\tau$ が単位の無い数になるには、$\tau$ が $t$ と同じ時間の単位を持てばよいわけです。次元を確かめる、第2回「物理の量と単位、次元で式を確かめる」の見方が、ここでも使えます。

$t = \tau$ のとき $y = y_0 e^{-1} \approx 0.368\,y_0$ で、約 37% に減ります。$t = 2\tau$ では $e^{-2}\approx 0.135$、$t = 3\tau$ では $e^{-3}\approx 0.050$ と、時定数の何倍かが経つごとに、同じ割合で減っていきます。

### 放射性崩壊と半減期

放射性の原子核の数 $N$ は、1 秒あたりに崩壊する数が、そのときの数に比例して減ります。

$$
\frac{dN}{dt} = -\lambda N \quad\Rightarrow\quad N(t) = N_0 e^{-\lambda t}
$$

$\lambda$ は崩壊定数（単位は $1/\mathrm{s}$）で、$\tau = 1/\lambda$ です。半分に減るまでの時間を **半減期** $t_{1/2}$ といいます。$e^{-\lambda t_{1/2}} = \dfrac{1}{2}$ から、両辺の自然対数 $\ln$ を取って（$\ln$ は、この回の後の「自然対数 $\ln$ と、$\ln x$ の微分」で説明します。ここでは $\ln(e^{y}) = y$ と $\ln\dfrac{1}{2} = -\ln 2$ だけ使います）

$$
t_{1/2} = \frac{\ln 2}{\lambda} = \tau\ln 2 \approx 0.693\,\tau
$$

です。半減期の何倍かが経つごとに、$\dfrac{1}{2}$ ずつ掛けられていくので、$N = N_0\left(\dfrac{1}{2}\right)^{t/t_{1/2}}$ とも書けます。炭素 14 の半減期は約 5730 年で、遺跡から見つかった木などの年代を調べるのに使われます。

```python
t_half = 5730.0                       # 炭素14の半減期 [年]（よく知られた値）
lam = np.log(2) / t_half              # 崩壊定数 [1/年]
tau_c14 = 1 / lam                     # 時定数 [年]
print(f"λ = {lam:.3e} /年,  τ = {tau_c14:.0f} 年（半減期の {1/np.log(2):.3f} 倍）")

years = np.array([0, 2000, 5730, 11460, 20000])
fraction_exp = np.exp(-lam * years)                 # e^(-λ t)
fraction_half = 0.5 ** (years / t_half)             # (1/2)^(t / 半減期)
for y, f1, f2 in zip(years, fraction_exp, fraction_half):
    print(f"{y:6d} 年後: 残り {f1:.4f}（{f2:.4f}）")
```

2 通りの書き方で、残りの割合がそろっています。$t = 2000$ 年で約 78.5%、半減期の 2 倍の 11460 年で 25% です。

### 冷めるコーヒー

熱いコーヒーが冷めるとき、周りの温度（室温）$T_a$ との差 $\Delta T = T - T_a$ が大きいほど、速く冷めます。差に比例して冷めると考えるのが **ニュートンの冷却の法則** です。これは近似の法則です。実際の熱いコーヒーでは、湯気（水の蒸発）で冷める分が加わり、空気の流れや放射（熱が光として出ていくこと）で冷める分も温度差にちょうど比例するわけではないので、熱いうちはこの式より速く冷めることが多くなります。それでも、おおまかな冷え方はこの式でつかめます。

$$
\frac{dT}{dt} = -\frac{1}{\tau}\,(T - T_a) \quad\Rightarrow\quad T(t) = T_a + (T_0 - T_a)\,e^{-t/\tau}
$$

$T_0$ は最初の温度です。室温 $T_a$ は一定なので、差 $y = T - T_a$ の微分は $\dfrac{dy}{dt} = \dfrac{dT}{dt}$ です。すると左の式は $\dfrac{dy}{dt} = -\dfrac{1}{\tau}y$ となり、答えは $y = y_0 e^{-t/\tau}$（$y_0 = T_0 - T_a$）です。指数関数で減っていくのは、$T$ そのものでなく、室温との差 $T - T_a$ だというところに注意しましょう。時間が十分経てば、$T$ は室温に近づきます。

コップに入った 90 ℃のコーヒーが、室温 20 ℃の部屋で冷めるとします。時定数は $\tau = 25$ 分としましょう（コップや量で変わります）。

```python
T_a = 20.0       # 室温 [℃]
T_0 = 90.0       # 最初の温度 [℃]
tau = 25.0       # 時定数 [分]

def coffee(t):
    """時刻 t [分] のコーヒーの温度 [℃]"""
    return T_a + (T_0 - T_a) * np.exp(-t / tau)

for minutes in [0, 10, 25, 50, 75, 120]:
    print(f"{minutes:4d} 分後: {coffee(minutes):6.2f} ℃")

# 冷める速さ dT/dt を数値微分と式で比べる（t = 10 分）
h = 1e-4
numeric_rate = (coffee(10 + h) - coffee(10 - h)) / (2 * h)
formula_rate = -(coffee(10) - T_a) / tau
print(f"t = 10 分の dT/dt：数値 {numeric_rate:.4f} ℃/分、式 {formula_rate:.4f} ℃/分")

tt = np.linspace(0, 120, 300)
fig, ax = plt.subplots()
ax.plot(tt, coffee(tt))
ax.axhline(T_a, color="gray", linestyle=":", label="室温")
ax.set_xlabel("時間 t [分]")
ax.set_ylabel("温度 T [℃]")
ax.legend()
plt.show()
```

結果を読みます。$t = \tau = 25$ 分では、室温との差が $70$ ℃から約 $25.8$ ℃へと $e^{-1}$ 倍（約 37%）になり、温度は約 45.8 ℃です。1 時間（$2.4\tau$）ほどで約 26 ℃まで冷めます。冷め始めは速く（$t = 0$ で $-2.8$ ℃/分）、冷めるほどゆっくりになります。数値微分と式の値も一致しています。

### コンデンサーの放電

もう 1 つ、電気の例です。電気をためた部品（コンデンサー、容量 $C$ [F]）を、抵抗 $R$ [Ω] につないで放電させると、コンデンサーの電圧は

$$
V(t) = V_0\,e^{-t/\tau}, \qquad \tau = RC
$$

で減ります（導き方は、教材4「電磁気学」第1部 第10回「コンデンサの充電と放電（RC 回路）」で出てきます。ここでは式だけ使います）。単位は $\Omega\cdot\mathrm{F} = \mathrm{s}$ となって、$\tau$ が時間の単位になっています。例えば $R = 10\ \mathrm{k\Omega}$、$C = 100\ \mathrm{\mu F}$ なら、$\tau = 10^4\times 10^{-4} = 1\ \mathrm{s}$ です。この放電の問題は、例題でも出てきます。

## 自然対数 $\ln$ と、$\ln x$ の微分

「$e^{-\lambda t} = 1/2$ になる $t$」のような、肩の上の数を求めたいときには、**対数** を使います。$e$ を底とする対数が **自然対数** $\ln x$ で、$e^y = x$ のとき $y = \ln x$ と決めます。$\ln$ は $e^x$ の逆関数です。$x>0$ でだけ定義されます。

$$
e^{\ln x} = x\ (x>0), \qquad \ln(e^y) = y, \qquad \ln(ab) = \ln a + \ln b,\quad \ln(a^n) = n\ln a
$$

$e^{\ln x} = x$ の両辺を $x$ で微分します。左辺は連鎖律で $e^{\ln x}\cdot(\ln x)' = x\,(\ln x)'$、右辺は 1 です。したがって

$$
\frac{d}{dx}\ln x = \frac{1}{x} \qquad (x>0)
$$

となります。傾きは $x$ が大きくなるほど小さくなり、$\ln x$ はだんだん増え方がゆるやかになるグラフになります。

```python
x = sp.symbols("x", positive=True)
print("(ln x)' =", sp.diff(sp.log(x), x))     # SymPy では自然対数は log

# 数値で：x0 = 2 での傾きは 1/2
x0, h = 2.0, 1e-5
print(f"中心差分 = {(np.log(x0 + h) - np.log(x0 - h)) / (2 * h):.7f}   1/x0 = {1/x0}")

xs = np.linspace(0.1, 10, 400)
fig, ax = plt.subplots()
ax.plot(xs, np.log(xs), label=r"$\ln x$")
ax.plot(xs, 1 / xs, label=r"$1/x$（$\ln x$ の傾き）")
ax.axhline(0, color="gray", linewidth=0.5)
ax.set_ylim(-3, 3)
ax.set_xlabel("x")
ax.set_ylabel("値")
ax.legend()
plt.show()
```

Python では、`np.log` が自然対数（$\ln$）です。底が 10 の常用対数は `np.log10` です。第4回「積分の復習：少しずつ足し合わせる」で、$\int x^n\,dx = \dfrac{x^{n+1}}{n+1}$ が $n = -1$ のときだけ使えないと書きました。その場合の答えが、この $\ln$ です。

## $\int \dfrac{1}{x}\,dx = \ln|x|$

$(\ln x)' = \dfrac{1}{x}$ なので、積分は

$$
\int\frac{1}{x}\,dx = \ln|x| + C
$$

です。絶対値が付くのは、$x<0$ のときも使えるようにするためです。$x<0$ では $\ln|x| = \ln(-x)$ で、連鎖律から $\dfrac{d}{dx}\ln(-x) = \dfrac{-1}{-x} = \dfrac{1}{x}$ となり、確かに $\dfrac{1}{x}$ に戻ります。ただし、$x = 0$ をまたぐ区間では積分できません（$\dfrac{1}{x}$ が $x=0$ で発散するからです）。

定積分は、グラフの面積で見られます。$x$ が 1 から $b$ までの、$\dfrac{1}{x}$ の曲線の下の面積は $\ln b$ です。

```python
# 1/x の曲線の下の面積（x = 1 から b まで）を、数値積分で出して ln b と比べる
for b in [2, 5, 10]:
    area, _ = integrate.quad(lambda s: 1 / s, 1, b)
    print(f"b = {b:2d}   面積 = {area:.6f}   ln b = {np.log(b):.6f}")

print("SymPy:", sp.integrate(1 / x, x))
print("SymPy: ∫(2 から 8) 1/x dx =", sp.integrate(1 / x, (x, 2, 8)), "= ln 8 - ln 2 = ln 4 ≈", round(float(sp.log(4)), 4))
```

$\ln 8 - \ln 2 = \ln\dfrac{8}{2} = \ln 4$ です。面積は、始めと終わりの**比**で決まっています（2 から 8 でも、1 から 4 でも同じ $\ln 4$）。

また、置換積分を使うと、$\int\dfrac{1}{ax+b}\,dx = \dfrac{1}{a}\ln|ax+b| + C$ です（第4回「積分の復習：少しずつ足し合わせる」の $\int f(ax+b)\,dx = \dfrac{1}{a}F(ax+b)+C$ に、$f(u) = \dfrac{1}{u}$、$F(u) = \ln|u|$ を入れました）。

### 物理の例：気体が等温でふくらむときの仕事

温度を一定に保ったまま、気体の体積を $V_1$ から $V_2$ までゆっくりふくらませます。理想気体の状態方程式（高校の物理で習います）$pV = nRT$ から、圧力は $p = \dfrac{nRT}{V}$ です。気体が外へする仕事は、$p$ を体積で積分した、$W = \displaystyle\int_{V_1}^{V_2}p\,dV$ です（ふくらむとき $W > 0$、縮むとき $W < 0$。教材5「熱力学」第6回「気体の膨らみ方と仕事（等温変化と断熱変化）」で詳しく出てきます）。

$$
W = nRT\int_{V_1}^{V_2}\frac{dV}{V} = nRT\ln\frac{V_2}{V_1}
$$

仕事は、体積の**比**だけで決まります。1 mol の気体が 300 K で、体積が 2 倍になるとき、$R$ は `scipy.constants` の値（気体定数）を使って

```python
n_mol = 1.0              # 物質量 [mol]
T_gas = 300.0            # 温度 [K]
R = constants.R          # 気体定数 [J/(mol K)]（scipy.constants の値）

W_formula = n_mol * R * T_gas * np.log(2)                      # 式 nRT ln(V2/V1)、V2/V1 = 2
W_numeric, _ = integrate.quad(lambda vv: n_mol * R * T_gas / vv, 1.0, 2.0)   # V1 = 1, V2 = 2（体積の単位は何でもよい）
print(f"R = {R:.4f} J/(mol K)")
print(f"式による仕事   W = {W_formula:.1f} J")
print(f"数値積分による W = {W_numeric:.1f} J")
```

となります。圧力の単位 Pa（$=\mathrm{N/m^2}$）に体積 $\mathrm{m^3}$ を掛けると J になります。式でも数値積分でも、約 1.73 kJ で一致しました（積分の中では、$\dfrac{dV}{V}$ が比なので、体積の単位は何でも同じ答えになります）。

## 対数グラフ：指数関数をまっすぐにする

$y = y_0 e^{-t/\tau}$ の両辺の自然対数を取ります。

$$
\ln y = \ln y_0 - \frac{t}{\tau}
$$

$\ln y$ を縦、$t$ を横にして描くと、**傾き $-\dfrac{1}{\tau}$、切片 $\ln y_0$ の直線** になります。縦軸だけを対数目盛りにしたグラフを **片対数グラフ** といい、指数関数で変わる量は、そこでまっすぐに見えます。直線なら、傾きから $\tau$ が読み取れます。（$\ln$ の中も、$e$ の肩と同じで、本当は単位の無い数です。$y$ に単位があるときは、$y$ を 1 ℃や 1 V で割った数、つまり目盛りの数字だけの対数を取ると考えます。）

実際に、冷めるコーヒーを 5 分ごとに測った温度（測定の誤差は 0.5 ℃程度とします）から、時定数 $\tau$ を求めてみましょう。コーヒーの場合は、$\ln(T - T_a)$ が時間に対して直線になります。

```python
rng = np.random.default_rng(0)
times = np.arange(0, 61, 5.0)                                   # 測った時刻 [分]
measured = coffee(times) + rng.normal(0, 0.5, size=times.size)   # 誤差を加えた温度 [℃]

diff = measured - T_a                                           # 室温との差 [℃]
slope, intercept = np.polyfit(times, np.log(diff), 1)           # ln(差) = intercept + slope * t の直線を当てはめる
print(f"傾き = {slope:.5f} /分  →  τ = {-1 / slope:.1f} 分（本当は {tau} 分）")
print(f"切片 = {intercept:.3f}  →  最初の差 = {np.exp(intercept):.1f} ℃（本当は {T_0 - T_a} ℃）")

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
tt = np.linspace(0, 60, 200)
axes[0].plot(times, diff, "o")
axes[0].plot(tt, (T_0 - T_a) * np.exp(-tt / tau))
axes[0].set_xlabel("時間 t [分]")
axes[0].set_ylabel("室温との差 T - Ta [℃]")
axes[0].set_title("ふつうの目盛り：曲線")

axes[1].semilogy(times, diff, "o", label="測定値")
axes[1].semilogy(tt, np.exp(intercept + slope * tt), label="直線の当てはめ")
axes[1].set_xlabel("時間 t [分]")
axes[1].set_ylabel("室温との差 T - Ta [℃]（対数目盛り）")
axes[1].set_title("片対数グラフ：直線")
axes[1].legend()
plt.tight_layout()
plt.show()
```

結果を読みます。左は曲線ですが、右は（誤差でばらつきながらも）ほぼ直線に並びます。当てはめた傾きから、時定数が約 $\tau\approx 24.0$ 分（最初の差は約 72 ℃）と求まり、本当の値 25 分に近い値でした。曲線の形から $\tau$ を目で読むのは難しいのですが、直線にすると、定規を当てて読めます（縦の値が約 0.37 倍に下がるまでの時間が $\tau$ です）。実験データが指数関数に従っているかを調べる、基本の方法です。

縦軸の目盛りは $1, 10, 100$ のように、等しい**比**ごとに等間隔になります（`semilogy` が縦軸だけ対数目盛りにします）。なお、縦軸・横軸の両方を対数目盛りにしたのが **両対数グラフ**（`loglog`）で、第3回「微分の復習：変わる速さを表す」と第4回「積分の復習：少しずつ足し合わせる」で誤差の図に使いました。そこでは、べき関数 $y\propto x^n$ が直線になりました。べき関数は両対数で、指数関数は片対数で、それぞれ直線になります。

### やってみよう

- `rng.normal(0, 0.5, ...)` の誤差を 2.0 に変えて、$\tau$ の推定がどれくらいずれるか見ましょう。乱数の種を変えると、どうでしょうか。差 $T - T_a$ が小さくなる後半のデータは、誤差の影響が目立つか、考えてみましょう
- 本当の室温が 25 ℃だったのに、20 ℃だと思って当てはめたらどうなるでしょうか。`measured = coffee(times) + 5 + rng.normal(0, 0.5, size=times.size)` として（室温 25 ℃・最初 95 ℃のコーヒーの測定値になります）、`diff = measured - T_a` はそのまま（20 ℃を引く）で動かし、片対数グラフが直線から外れるか見ましょう

## 実例：熱い飲み物が飲み頃になるまで

熱いコーヒーを飲み頃（例えば 60 ℃）まで冷ましたいとします。コーヒーと同じ式を使って、時間を求めます。$T(t) = T_a + (T_0 - T_a)e^{-t/\tau}$ を $t$ について解くと、対数を使って

$$
t = \tau\,\ln\frac{T_0 - T_a}{T - T_a}
$$

となります。

```python
T_target = 60.0                                  # 飲み頃の温度 [℃]
t_target = tau * np.log((T_0 - T_a) / (T_target - T_a))
print(f"90 ℃のコーヒーが {T_target} ℃になるまで：{t_target:.1f} 分")
print(f"確かめ：その時刻の温度 = {coffee(t_target):.2f} ℃")

# 飲み頃の温度を変えると、待つ時間はどう変わるか
for target in [70, 60, 50, 40, 30]:
    print(f"{target} ℃まで：{tau * np.log((T_0 - T_a) / (target - T_a)):6.1f} 分")
```

冷めるにつれて、同じ温度を下げるのにかかる時間が長くなる、という指数関数的な減り方の特徴が、数値に出ています。90 ℃から 60 ℃までは約 14 分ですが、40 ℃から 30 ℃までの 10 ℃を下げるだけで約 17 分かかります。そして、室温の 20 ℃までは、いつまで待っても届きません（$\ln$ の中が無限大になります）。

## 例題

### 問1：ラジアンと $\sin h / h$（値を変えるだけ）

(a) 次の角をラジアンに直しましょう：$15^\circ$、$120^\circ$、$270^\circ$（$\pi$ の何倍かも出しましょう）。(b) 半径 $2.0\ \mathrm{m}$ の観覧車が $50^\circ$ 回ったとき、てっぺんにいた人が動いた弧の長さは何 m でしょうか。(c) $h = 0.5,\ 0.05,\ 0.005\ \mathrm{rad}$ について $\sin h/h$ を計算し、1 にどう近づくか見ましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。度をラジアンに直すとき、180° が π rad であることを使って、NumPy ではどう書けばよいですか」

### 問2：振動する物体の速さと加速度

あるおもりが $x(t) = 0.020\sin(\omega t)$ [m] で振動していて、振動数は $f = 5.0\ \mathrm{Hz}$ です。(1) 角振動数 $\omega$ [rad/s] と周期 $T$ [s] を求めましょう。(2) 速さの最大値と、加速度の大きさの最大値を求めましょう（単位も）。(3) SymPy で $x(t)$ を微分して $v(t)$、$a(t)$ を出し、$a = -\omega^2 x$ になっていることを確かめましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。sin(ωt) を t で微分するとき、ω が前に出てくる理由を、連鎖律の u = ωt のおき方で教えてください」

### 問3：コンデンサーの放電

$R = 47\ \mathrm{k\Omega}$、$C = 220\ \mathrm{\mu F}$ の回路で、最初 $5.0\ \mathrm{V}$ に充電したコンデンサーを放電させます。電圧は $V(t) = 5.0\,e^{-t/\tau}$ [V]、$\tau = RC$ です。(1) 時定数 $\tau$ を求めましょう。(2) 20 s 後の電圧は何 V でしょうか。(3) 電圧が $1.0\ \mathrm{V}$ まで下がるのは何 s 後でしょうか（$\ln$ を使います）。(4) 電圧の時間変化 $\dfrac{dV}{dt}$ を SymPy で出し、$t = 0$ では何 V/s で下がっているか求めましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。V0 e^(-t/τ) = 1.0 を t について解くために、両辺に自然対数を取ると、式はどう変わりますか」

### 問4：$\dfrac{1}{x}$ の積分と、等温膨張の仕事

(1) $\displaystyle\int_1^{e}\frac{dx}{x}$ と $\displaystyle\int_{-5}^{-2}\frac{dx}{x}$ を、手計算で求め、SymPy や `integrate.quad` で確かめましょう（2 つ目は $x<0$ の区間です。符号に注意しましょう）。(2) 2.0 mol の理想気体が 350 K で、体積 $2.0\ \mathrm{L}$ から $5.0\ \mathrm{L}$ まで、等温でゆっくりふくらむとき、気体がする仕事 $W = nRT\ln\dfrac{V_2}{V_1}$ を求めましょう。(3) 体積を $2.0\ \mathrm{L}$ から $5.0\ \mathrm{L}$ でなく、$5.0\ \mathrm{L}$ から $2.0\ \mathrm{L}$ に圧縮したら、仕事の符号はどうなるでしょうか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。x が負の区間で 1/x を積分するとき、ln|x| の絶対値の中の値を、上端と下端でそれぞれどう計算すればよいですか」

## この回のポイント

- 物理では角をラジアンで測る。$\sin x$ の微分が $\cos x$（$\cos x$ の微分が $-\sin x$）になるのは、ラジアンのときだけで、$\sin(\omega t)$ の微分は $\omega\cos(\omega t)$、積分は $-\dfrac{1}{\omega}\cos(\omega t)$。$\omega$ [rad/s] は角振動数で、周期は $T = 2\pi/\omega$
- $e^x$ は微分しても変わらない関数で、$e^{kt}$ は $\dfrac{dy}{dt}=ky$ の解。減る量は $e^{-t/\tau}$ で、時定数 $\tau$ は時間の単位を持ち、半減期は $\tau\ln 2$。放射性崩壊・放電・冷却（温度差が減る）はこの形
- $\ln x$ の微分は $\dfrac{1}{x}$、$\int\dfrac{1}{x}\,dx = \ln|x|$（第4回「積分の復習：少しずつ足し合わせる」で残した $n=-1$ の場合）。片対数グラフで指数関数は直線になり、傾きから $\tau$ が読める

## 解答

### 問1の解答

```python
# (a) 度からラジアン
for d in [15, 120, 270]:
    r = np.deg2rad(d)
    print(f"{d}° = {r:.4f} rad = {r/np.pi:.4f} π")

# (b) 弧の長さ s = r θ
radius = 2.0
theta = np.deg2rad(50)
print(f"弧の長さ = {radius * theta:.3f} m")

# (c) sin(h)/h
for h in [0.5, 0.05, 0.005]:
    print(f"h = {h}   sin(h)/h = {np.sin(h) / h:.7f}")
```

(a) $15^\circ = \dfrac{\pi}{12}\approx 0.2618$ rad、$120^\circ = \dfrac{2\pi}{3}\approx 2.0944$ rad、$270^\circ = \dfrac{3\pi}{2}\approx 4.7124$ rad です。(b) $s = r\theta = 2.0\times\dfrac{5\pi}{18}\approx 1.745\ \mathrm{m}$ です（円の半径が分かれば、角をラジアンにして掛けるだけです）。(c) $\sin h/h$ は $0.9589,\ 0.9996,\ 1.0000$ と、1 に近づきます。1 との差は、$h$ を 10 分の 1 にすると約 100 分の 1 になります（$\sin h/h \approx 1 - h^2/6$。この理由は第6回「近くを直線や放物線で近づける（テイラー展開）」で分かります）。

### 問2の解答

```python
f_val = 5.0                          # 振動数 [Hz]
omega_val = 2 * np.pi * f_val        # 角振動数 [rad/s]
T_val = 1 / f_val                    # 周期 [s]
A_val = 0.020                        # 振幅 [m]
print(f"ω = {omega_val:.3f} rad/s,  T = {T_val} s")
print(f"速さの最大 A ω   = {A_val * omega_val:.4f} m/s")
print(f"加速度の最大 A ω² = {A_val * omega_val**2:.3f} m/s²")

t = sp.symbols("t")
w = sp.symbols("omega", positive=True)
x_expr = sp.Rational(20, 1000) * sp.sin(w * t)
v_expr = sp.diff(x_expr, t)
a_expr = sp.diff(v_expr, t)
print("v =", v_expr)
print("a =", a_expr)
print("a + ω² x =", sp.simplify(a_expr + w**2 * x_expr), "  ← 0 なら a = -ω² x")
```

$\omega = 2\pi f = 10\pi \approx 31.4\ \mathrm{rad/s}$、$T = 0.2\ \mathrm{s}$ です。速さの最大は $A\omega\approx 0.628\ \mathrm{m/s}$、加速度の大きさの最大は $A\omega^2\approx 19.7\ \mathrm{m/s^2}$（重力加速度の 2 倍ほど）です。SymPy で $a + \omega^2 x = 0$ となり、$a = -\omega^2 x$ が確かめられます。

### 問3の解答

```python
R_ohm = 47e3          # 抵抗 [Ω]
C_farad = 220e-6      # 容量 [F]
V0 = 5.0              # 最初の電圧 [V]
tau = R_ohm * C_farad
print(f"τ = {tau:.3f} s")

V_20 = V0 * np.exp(-20 / tau)
print(f"20 s 後の電圧 = {V_20:.3f} V")

t_1V = tau * np.log(V0 / 1.0)
print(f"1.0 V になる時刻 = {t_1V:.2f} s   確かめ：V = {V0 * np.exp(-t_1V / tau):.3f} V")

# 文字のまま微分してから数を入れる（先に数を入れると、長い小数の式が出て読みにくい）
t, V0_sym, tau_sym = sp.symbols("t V_0 tau", positive=True)
V_expr = V0_sym * sp.exp(-t / tau_sym)
dVdt = sp.diff(V_expr, t)
print("dV/dt =", dVdt)
print(f"t = 0 での dV/dt = {float(dVdt.subs({t: 0, V0_sym: V0, tau_sym: tau})):.4f} V/s")
```

(1) $\tau = 47\times10^3\times 220\times10^{-6} \approx 10.34\ \mathrm{s}$ です。(2) $20/10.34\approx 1.93$ なので、$5.0\,e^{-1.93}\approx 0.72\ \mathrm{V}$ です。(3) $5.0\,e^{-t/\tau} = 1.0$ の両辺の $\ln$ を取ると $t = \tau\ln 5\approx 16.6\ \mathrm{s}$ です。(4) $\dfrac{dV}{dt} = -\dfrac{V_0}{\tau}e^{-t/\tau}$ で、$t = 0$ では $-5.0/10.34\approx -0.48\ \mathrm{V/s}$ です。もしこの速さで下がり続けたら $\tau$ 秒でちょうど 0 V になる、という目安にもなります（実際は、だんだんゆっくりになるので、$\tau$ 後は約 1.84 V です）。

### 問4の解答

```python
x = sp.symbols("x")
print("(1) ∫(1 から e) dx/x =", sp.integrate(1 / x, (x, 1, sp.E)))
print("    ∫(-5 から -2) dx/x =", sp.integrate(1 / x, (x, -5, -2)), "≈", float(sp.integrate(1 / x, (x, -5, -2))))
val, _ = integrate.quad(lambda s: 1 / s, -5, -2)
print("    quad =", round(val, 6), "   ln(2/5) =", round(np.log(2 / 5), 6))

n_mol, T_gas = 2.0, 350.0
V1, V2 = 2.0e-3, 5.0e-3                                  # 体積 [m^3]（2.0 L = 2.0e-3 m^3）
W_expand = n_mol * constants.R * T_gas * np.log(V2 / V1)
W_compress = n_mol * constants.R * T_gas * np.log(V1 / V2)
print(f"(2) 膨張 W = {W_expand:.0f} J")
print(f"(3) 圧縮 W = {W_compress:.0f} J")
```

(1) $\displaystyle\int_1^e\frac{dx}{x} = \ln e - \ln 1 = 1$ です。$\displaystyle\int_{-5}^{-2}\frac{dx}{x} = \ln|{-2}| - \ln|{-5}| = \ln\frac{2}{5}\approx -0.916$ です。負の区間では $\dfrac{1}{x}$ が負なので、面積が負になるのは自然です。(2) $W = nRT\ln\dfrac{V_2}{V_1} = 2.0\times 8.314\times 350\times\ln 2.5\approx 5.33\times10^3\ \mathrm{J}$ で、約 5.3 kJ です。体積の単位は L でも m³ でも、比 $V_2/V_1$ が同じなので答えは変わりません。(3) 圧縮では $\ln\dfrac{V_1}{V_2} = \ln 0.4 < 0$ で、$W\approx -5.3\ \mathrm{kJ}$ と符号が逆になります。気体が外へする仕事が負、つまり気体は外から約 5.3 kJ の仕事をされた（押し縮められた）、という意味です。

次の回：第6回「近くを直線や放物線で近づける（テイラー展開）」
