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

# 教材9「解析力学」第4回　最小作用の原理とラグランジアン

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/9_analytical_mechanics/04_least_action.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

**この回でできるようになること**

- 作用 $S = \displaystyle\int (T - V)\,dt$ を、投げ上げたボールのいろいろな道について計算し、実際の道で作用が停留する（少しずらしても1次では変わらない）ことを数値で確かめられる
- 道を折れ線で近づけて作用を `minimize` で小さくすると、放物線（実際の運動）が出てくることを確かめられる。「最小」は短い時間のときで、長い時間では最小でないこともある（停留はいつも成り立つ）と説明できる
- $L = T - V$ をオイラー・ラグランジュの方程式に入れると、ニュートンの運動方程式 $m\ddot{x} = -dV/dx$ が出ること、$T + V$ では出ないこと、極座標でも同じ形の式が使えることを、SymPy で確かめられる

**先に済ませておく回**：第3回「一番短い道・一番速い道を探す（変分法）」（オイラー・ラグランジュの方程式、停留と最小の違い、道を折れ線で近づけて `minimize` で探すやり方を使います）

```python
# 先頭のセル：グラフで日本語を使うための準備
!pip install -q matplotlib-fontja
```

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib_fontja  # 日本語をグラフに出すため
import sympy as sp        # 式の計算（微分など）を文字のまま行う
import scipy.constants as const
from scipy.integrate import quad, solve_ivp
from scipy.optimize import minimize
from sympy.calculus.euler import euler_equations

g = const.g  # 標準の重力加速度 9.80665 m/s^2（scipy.constants の値）
```

第3回では、道 $y(x)$ を入れると長さや時間が1つ出てくる量（汎関数）を考え、その値が停留する道が満たす式として、オイラー・ラグランジュの方程式

$$
\frac{d}{dx}\left(\frac{\partial F}{\partial y'}\right) = \frac{\partial F}{\partial y}
$$

を導きました。そして、$x \to t$、$y \to \theta$、$F \to L$ と読み替えると、第2回のラグランジュの方程式とまったく同じ形になることを見ました。

この回では、その読み替えを本当に物理として行います。主役は、運動の「道」（時刻ごとの位置 $x(t)$）を1本入れると数が1つ出てくる、**作用** という量です。この教材では第1回からの約束どおり、運動エネルギーを $T$、位置エネルギーを $V$、ラグランジアンを $L = T - V$ と書きます。

## 投げ上げたボールの作用を計算する

ボールを真上に投げ上げ、ちょうど 2 秒後に同じ高さで受け止めるとします（空気の抵抗は考えません）。投げた手の高さを $y = 0$ とし、上向きに $y$ をとります。

「どう動いたか」は、時刻 $t$ ごとの高さ $y(t)$、つまり時間と高さのグラフの曲線1本で表せます。この曲線を、運動の **道** と呼びます。第3回の道は地図の上の曲線でしたが、ここでの道は「横軸が時間」のグラフの上の曲線です。始まり（$t = 0$ で $y = 0$）と終わり（$t = 2$ s で $y = 0$）を決めても、その間の道は、頭の中ではいくらでも描けます。すぐ上まで上がってしばらく浮かんでいる道、ずっと手の中にとどまっている道、などです。その中で、実際にボールがたどるのは1本だけです。高校の物理で知っているとおり、それは放物線

$$
y(t) = \frac{g}{2}\,t\,(t_1 - t) \qquad (t_1 = 2\ \mathrm{s})
$$

です（$t = 0$ で投げる速さは $v_0 = g t_1/2 \approx 9.8$ m/s、一番高い所は $g t_1^2/8 \approx 4.9$ m）。

この「実際の1本」を、ほかの道と見分ける量があります。道を1本決めると、各時刻の運動エネルギー $T = \frac{1}{2}m\dot{y}^2$ と位置エネルギー $V = mgy$ が決まります。その差 $L = T - V$ を、始まりから終わりまで時間で積分した

$$
S[y] = \int_{t_0}^{t_1} \big(T - V\big)\,dt = \int_{t_0}^{t_1} \left(\frac{1}{2}m\dot{y}^2 - mgy\right) dt
$$

を **作用** といいます。第3回の長さや時間と同じく、道（関数）を入れると数が1つ出てくる汎関数です。単位は、$T - V$ が J、$dt$ が s なので、**J·s**（ジュール秒）です。

質量 $m = 0.1$ kg（100 g）のボールで、いくつかの道の作用を計算します。どの道も、$t = 0$ と $t = 2$ s で高さ 0 です。

```python
m = 0.1       # ボールの質量 [kg]
t1 = 2.0      # 投げてから受け止めるまでの時間 [s]

def action(y_of, dy_of, t0, t1, V_of):
    """道 y(t)（とその速度 dy(t)）の作用 S = ∫(T - V) dt [J s] を数値で積分する"""
    lagrangian = lambda t: 0.5 * m * dy_of(t)**2 - V_of(y_of(t))
    value, err = quad(lagrangian, t0, t1, limit=200)
    return value

V_grav = lambda y: m * g * y        # 重力の位置エネルギー（手の高さを 0）[J]

# いろいろな道：(高さ y(t), 速度 y'(t))。どれも t = 0 と t = t1 で高さ 0
ball_paths = {
    "実際の道（放物線）":      (lambda t: g / 2 * t * (t1 - t),       lambda t: g / 2 * (t1 - 2 * t)),
    "手の中にとどまる":         (lambda t: 0 * t,                      lambda t: 0 * t),
    "高さが2倍の放物線":        (lambda t: g * t * (t1 - t),           lambda t: g * (t1 - 2 * t)),
    "高さが半分の放物線":       (lambda t: g / 4 * t * (t1 - t),       lambda t: g / 4 * (t1 - 2 * t)),
    "正弦の形（高さは同じ）":   (lambda t: g * t1**2 / 8 * np.sin(np.pi * t / t1),
                                 lambda t: g * t1**2 / 8 * np.pi / t1 * np.cos(np.pi * t / t1)),
}

ts = np.linspace(0, t1, 200)
plt.figure(figsize=(7, 4.5))
for name, (yf, dyf) in ball_paths.items():
    S = action(yf, dyf, 0, t1, V_grav)
    plt.plot(ts, yf(ts), label=f"{name}：S = {S:+.3f} J s")
plt.xlabel("時間 t [s]")
plt.ylabel("高さ y [m]")
plt.title("投げ上げたボールの、いろいろな道と作用")
plt.legend(fontsize=9)
plt.grid(True)
plt.show()

print(f"実際の道の作用を式で：-m g² t1³ / 24 = {-m * g**2 * t1**3 / 24:+.4f} J s")
```

5本の中で、作用が一番小さい（負で、絶対値が一番大きい）のは実際の道で、約 $-3.21$ J·s です。ほかの道は、高すぎても低すぎても、形を変えても、作用が大きくなりました。

実際の道の作用は、手で積分すると $S = -\dfrac{m g^2 t_1^3}{24}$ です（$T$ の積分が $\frac{m g^2 t_1^3}{24}$、$V$ の積分がその2倍の $\frac{m g^2 t_1^3}{12}$）。単位は $\mathrm{kg} \cdot (\mathrm{m/s^2})^2 \cdot \mathrm{s^3} = \mathrm{kg\,m^2/s} = \mathrm{J\,s}$ で、合っています。作用の値（負になることも含めて）は、位置エネルギーの 0 をどこに選ぶかで変わります。ここでは手の高さを 0 に選びました（後で見るように、0 の位置を変えても運動は変わりません）。

作用の単位 J·s は、量子力学に出てくるプランク定数と同じ単位です。大きさを比べておきます。

```python
hbar = const.hbar   # プランク定数を 2π で割ったもの [J s]（scipy.constants）
print(f"ħ = {hbar:.3e} J s")
print(f"ボールの作用の大きさ ÷ ħ = {m * g**2 * t1**3 / 24 / hbar:.1e}")
```

ボールの作用は $\hbar$ の 10³⁴ 倍ほどもあります。このように作用が $\hbar$ よりけた違いに大きいときに、ここで学ぶ古典力学がよく成り立ちます。この話は第10回「量子力学と統計力学へのつながり」で少しだけ触れます。

### やってみよう

高さを $c$ 倍した放物線 $y = c \cdot \frac{g}{2}t(t_1 - t)$ の作用は、計算すると $S(c) = \dfrac{m g^2 t_1^3}{24}\,(c^2 - 2c)$ になります。`ball_paths` に $c = 0.9$ や $c = 1.1$ の道を足して、作用が実際の道（$c = 1$）より大きいかを確かめましょう。$S(c)$ のグラフを描くと、$c = 1$ で谷の底になることも確かめてみてください。

## 実際の道を少しずらす：作用は停留する

5本の道と比べただけでは、「どんな道と比べても」とは言えません。第3回と同じく、実際の道 $y_0(t)$ を、両端を止めて少しだけずらした道

$$
y(t) = y_0(t) + \varepsilon\,\eta(t), \qquad \eta(t_0) = \eta(t_1) = 0
$$

を考えます。$\eta(t)$ はずらし方（たとえば $\sin(\pi t/t_1)$）、$\varepsilon$ はずらす量で、ここでは m の単位を持ちます。作用は $\varepsilon$ という数1つの関数になります。

比べるために、実際の道ではない道（高さが半分の放物線）も同じようにずらします。

```python
eta  = lambda t: np.sin(np.pi * t / t1)               # ずらし方 η(t)（両端で 0）
deta = lambda t: np.pi / t1 * np.cos(np.pi * t / t1)  # その速度 η'(t)

def shifted_action(eps, y_of, dy_of):
    """道 y(t) を ε η(t) だけずらしたときの作用 [J s]"""
    return action(lambda t: y_of(t) + eps * eta(t),
                  lambda t: dy_of(t) + eps * deta(t), 0, t1, V_grav)

y_true, dy_true = ball_paths["実際の道（放物線）"]
y_half, dy_half = ball_paths["高さが半分の放物線"]

eps_list = np.linspace(-4, 4, 81)    # ずらす量 [m]
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, (name, yf, dyf) in zip(axes, [("実際の道", y_true, dy_true), ("高さが半分の放物線", y_half, dy_half)]):
    S_list = [shifted_action(e, yf, dyf) for e in eps_list]
    ax.plot(eps_list, S_list)
    ax.axvline(0, color="gray", ls=":")
    ax.set_xlabel("ずらす量 ε [m]（η = sin(πt/t1) に掛ける）")
    ax.set_ylabel("作用 S [J s]")
    ax.set_title(f"{name}をずらしたとき")
    ax.grid(True)
plt.tight_layout()
plt.show()

for name, yf, dyf in [("実際の道", y_true, dy_true), ("高さが半分", y_half, dy_half)]:
    S0 = shifted_action(0, yf, dyf)
    print(f"--- {name} をずらす ---")
    for e in [0.1, 0.01, 0.001]:
        dS = shifted_action(e, yf, dyf) - S0
        print(f"ε = {e:<6} m：作用の変化 = {dS:+.3e} J s   変化 ÷ ε = {dS / e:+.4f}   変化 ÷ ε² = {dS / e**2:+.4f}")
```

2つのグラフは、どちらも谷の形ですが、底の位置が違います。実際の道では谷の底がちょうど $\varepsilon = 0$ にあり、高さが半分の放物線では底が $\varepsilon \approx 2.5$ m あたりにずれています（高さが半分の放物線に $2.5\sin(\pi t/t_1)$ m ほどを足すと、実際の道に近くなるからです）。

数の表を見ると違いがはっきりします。

- 実際の道：$\varepsilon$ を 10 分の 1 にすると、作用の変化は 100 分の 1 になり、「変化 ÷ $\varepsilon^2$」が一定（約 0.123）です。作用の変化は $\varepsilon^2$ に比例し、**1次の変化は 0** です
- 高さが半分の放物線：「変化 ÷ $\varepsilon$」がほぼ一定（約 $-0.62$）で、作用は $\varepsilon$ に比例して変わります。$\varepsilon$ を負の向きにずらせば、作用は小さくなります

第3回の言葉で言えば、**実際の道では作用が停留している**（変分が 0）ということです。これが **最小作用の原理** です。今の形で言うと、

> 時刻 $t_0$ に位置 $x_A$、時刻 $t_1$ に位置 $x_B$ にいる、と両端を決めたとき、実際の運動は、その2つを結ぶ道の中で作用 $S = \displaystyle\int_{t_0}^{t_1} L\,dt$（$L = T - V$）を停留させる道である

となります。「最小」という名前が付いていますが、正しくは「停留」です。ボールの場合は本当に最小ですが、後の節で、最小にならない例を見ます。この形の原理は **ハミルトンの原理** とも呼ばれます。

歴史を短く書いておきます。モーペルテュイ（Pierre Louis Maupertuis）は、1744 年にパリのアカデミーで、光の進み方について「自然は作用という量をできるだけ少なくする」という考えを出し（フェルマーの原理（第3回）の「時間」の代わりに「作用」を使うもの）、1746 年にはベルリンのアカデミーで、それを物体の運動にも広げました。同じ 1744 年に、オイラー（Leonhard Euler）は変分法の本の中で、投げた物体の運動について同じ考えを数学として整えました。ただし、この2人の「作用」は、今の $\int (T - V)\,dt$ とは違う形の量です。今の形につながる原理を示したのはハミルトン（William Rowan Hamilton）で、1834 年と 1835 年の2編の論文（題は「力学の一般的な方法について」（*On a General Method in Dynamics*）とその2編目）です。

ボールの場合に、表の「変化 ÷ $\varepsilon^2$ ≈ 0.123」を式でも確かめます。$y = y_0 + \varepsilon\eta$ を作用に入れて広げると

$$
S[y_0 + \varepsilon\eta] = S[y_0] + \varepsilon \int \big(m\dot{y}_0\dot{\eta} - mg\eta\big)\,dt + \frac{\varepsilon^2}{2}\int m\dot{\eta}^2\,dt
$$

です。真ん中の項は、実際の道では 0 になります（後の「オイラー・ラグランジュの方程式から、ニュートンの運動方程式が出る」の節で、なぜ 0 になるかが分かります）。最後の項は、$\eta = \sin(\pi t/t_1)$ なら $\dfrac{m\pi^2}{4 t_1}\varepsilon^2 \approx 0.123\,\varepsilon^2$ で、表と合います。この項は $\dot{\eta}^2 \geq 0$ の積分なので、**どんなずらし方でも、どんなに長い時間でも正** です。だから、一様な重力の中のボールでは、実際の道で作用は本当に最小になります。

### やってみよう

ずらし方を `eta = lambda t: np.sin(2 * np.pi * t / t1)`、`deta = lambda t: 2 * np.pi / t1 * np.cos(2 * np.pi * t / t1)`（途中で上下に1回ずつ波打つ）に変えて、上のセルを動かしましょう。実際の道では、やはり1次の変化が 0 になりますか。「変化 ÷ $\varepsilon^2$」は約 0.123 の何倍になりますか（$\dfrac{\varepsilon^2}{2}\displaystyle\int m\dot{\eta}^2\,dt$ から予想してから動かしてください）。確かめたら元に戻しておきましょう。

## 長い時間では最小とは限らない：ばねの例

ばねにつないだおもりでも、作用をずらして調べます。ばね定数 $k$ のばねの位置エネルギーは $V = \frac{1}{2}kx^2$（$x$ はつりあいの位置からのずれ）です。質量 $m = 0.1$ kg、周期 1.0 s のばね振り子（角振動数 $\omega = 2\pi$ rad/s、$k = m\omega^2 \approx 3.95$ N/m）にします。実際の運動は、教材2「力学」で学んだ単振動で、ここでは $x_0(t) = A\sin\omega t$（$A = 0.05$ m）を使います。$x_0(t)$ が運動方程式 $m\ddot{x} = -kx$ を満たすことは、2回微分すればすぐ分かります。

この実際の道を、ボールのときと同じ $\eta = \sin(\pi t/t_1)$ でずらして、作用の変化を見ます。時間の長さ $t_1$ を、半周期（0.5 s）より短い 0.4 s と、長い 0.8 s で比べます。

```python
omega = 2 * np.pi            # 角振動数 [rad/s]（周期 1.0 s）
k = m * omega**2             # ばね定数 [N/m]
A = 0.05                     # 振幅 [m]
V_spring = lambda x: 0.5 * k * x**2

x_osc  = lambda t: A * np.sin(omega * t)          # 実際の運動（単振動）
dx_osc = lambda t: A * omega * np.cos(omega * t)

def spring_shift(eps, T_end, n):
    """単振動の道を ε sin(nπt/T_end) だけずらしたときの作用 [J s]"""
    et  = lambda t: np.sin(n * np.pi * t / T_end)
    det = lambda t: n * np.pi / T_end * np.cos(n * np.pi * t / T_end)
    return action(lambda t: x_osc(t) + eps * et(t), lambda t: dx_osc(t) + eps * det(t),
                  0, T_end, V_spring)

eps_list = np.linspace(-0.05, 0.05, 41)    # ずらす量 [m]
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, T_end in zip(axes, [0.4, 0.8]):
    for n in [1, 2]:
        S0 = spring_shift(0, T_end, n)
        dS = [spring_shift(e, T_end, n) - S0 for e in eps_list]
        ax.plot(eps_list * 100, np.array(dS) * 1000, label=f"η = sin({n}πt/t1)")
    ax.axhline(0, color="gray", ls=":")
    ax.set_xlabel("ずらす量 ε [cm]")
    ax.set_ylabel("作用の変化 [mJ s]")
    ax.set_title(f"ばね：t1 = {T_end} s（半周期は 0.5 s）")
    ax.legend()
    ax.grid(True)
plt.tight_layout()
plt.show()
```

左の $t_1 = 0.4$ s では、どちらのずらし方でも作用は増え、実際の道は谷の底（最小）です。右の $t_1 = 0.8$ s では、$\eta = \sin(\pi t/t_1)$ でずらすと作用が **減ります**。一方、$\eta = \sin(2\pi t/t_1)$ でずらすと増えます。ずらし方によって増えたり減ったりするので、実際の道は谷の底ではなく、峠（鞍点）のような所にいます。それでも、どちらの曲線も $\varepsilon = 0$ で傾きが 0 で、**停留はしています**。

式で見ると理由が分かります。ばねの作用を広げると、$\varepsilon^2$ の項は

$$
\frac{\varepsilon^2}{2}\int_0^{t_1} \left(m\dot{\eta}^2 - k\eta^2\right) dt
$$

です（$\varepsilon$ の1次の項は、ボールと同じく実際の道では 0）。$\eta = \sin(\pi t/t_1)$ なら、これは $\dfrac{\varepsilon^2 t_1}{4}\left(\dfrac{m\pi^2}{t_1^2} - k\right)$ で、$t_1 < \pi\sqrt{m/k} = \pi/\omega$（半周期）なら正、それより長ければ負です。速さの項 $m\dot{\eta}^2$ は作用を増やし、位置エネルギーの項 $-k\eta^2$ は減らします。時間が短いと、両端を止めたままずらすには急いで動く（$\dot{\eta}$ が大きい）必要があるので、増やす側が勝ちます。時間が長いと、ゆっくり大きくずらせるので、減らす側が勝つことがあります。

まとめると、次のようになります（一般の場合は結果だけ使います）。

- 実際の道では、作用は **いつも停留する**（1次の変化が 0）
- 時間が十分短ければ、作用は **最小** になる。ばねでは、時間が半周期より短ければ、どんなずらし方でも作用は増える
- 時間が長いと、最小でなく峠になることがある。ただし **最大になることはない**。どんなに長い時間でも、細かく波打つずらし方（$\dot{\eta}$ が大きい）では、速さの項が勝って作用は増えるからです

だから「最小作用の原理」は、正確には **停留作用の原理** と言うべきものです。名前は歴史的なもので、物理として使うのは「停留する」という条件だけです。

### やってみよう

右のグラフの `0.8` を `0.6` や `1.2` に変えて動かしましょう。$\eta = \sin(\pi t/t_1)$ で作用が減るのは、$t_1$ が何秒より長いときでしたか。$\eta = \sin(2\pi t/t_1)$ でも作用が減るようになるのは、$t_1$ が何秒より長いときでしょうか（上の式の $\pi$ を $2\pi$ に替えて考えてから確かめてください）。

## 道を折れ線で近づけて作用を小さくすると、放物線が出る

第3回では、道を折れ線で近づけ、`minimize` で直接、一番速い道を探しました。ボールでも同じことをします。今度は、放物線を答えとして知らないふりをして、**作用を小さくする道を、コンピューターに探させます**。

時間 $0$ から $t_1$ を $N$ 等分し（刻み $\Delta t = t_1/N$）、各時刻の高さ $y_0, y_1, \dots, y_N$ を結んだ折れ線を道とします。両端は $y_0 = y_N = 0$ に固定し、間の $N - 1$ 個の高さを動かせる数にします。1つの区間の中では、速さは $(y_{i+1} - y_i)/\Delta t$ で一定、位置エネルギーは両端の平均とみなすと、作用は

$$
S \approx \sum_{i=0}^{N-1} \left[\frac{1}{2}m\left(\frac{y_{i+1} - y_i}{\Delta t}\right)^2 - mg\,\frac{y_i + y_{i+1}}{2}\right]\Delta t
$$

で、$N - 1$ 個の数のふつうの関数になります。探し始めの道は、でたらめな高さにします。

```python
def polyline_action(y_inner, N, T_end, yA, yB, V_of):
    """折れ線の道（両端 yA, yB を除く高さ y_inner）の作用 [J s]"""
    y = np.concatenate([[yA], y_inner, [yB]])
    dt = T_end / N
    v = np.diff(y) / dt                         # 各区間の速度 [m/s]
    V_mid = 0.5 * (V_of(y[:-1]) + V_of(y[1:]))  # 各区間の位置エネルギー（両端の平均）[J]
    return np.sum((0.5 * m * v**2 - V_mid) * dt)

N = 20
y_start = np.random.default_rng(0).uniform(0, 8, N - 1)   # でたらめな高さ [m] から探し始める
res = minimize(polyline_action, y_start, args=(N, t1, 0.0, 0.0, V_grav))

t_nodes = np.linspace(0, t1, N + 1)
y_found = np.concatenate([[0.0], res.x, [0.0]])

plt.figure(figsize=(7, 4.5))
plt.plot(t_nodes, np.concatenate([[0.0], y_start, [0.0]]), "o--", ms=3, alpha=0.5, label="探し始めの道（でたらめ）")
plt.plot(ts, y_true(ts), "k", lw=4, alpha=0.3, label="放物線 (g/2) t (t1 − t)")
plt.plot(t_nodes, y_found, "o-", ms=4, label="作用を小さくして探した道")
plt.xlabel("時間 t [s]")
plt.ylabel("高さ y [m]")
plt.title("作用を小さくする道を探すと、放物線が出てくる")
plt.legend(fontsize=9)
plt.grid(True)
plt.show()

print(f"探し始めの作用 = {polyline_action(y_start, N, t1, 0, 0, V_grav):+.4f} J s")
print(f"探し当てた作用 = {res.fun:+.4f} J s   （放物線の作用 {-m * g**2 * t1**3 / 24:+.4f} J s）")
print(f"探し当てた点と放物線の高さの最大のずれ = {np.max(np.abs(y_found - y_true(t_nodes))):.1e} m")
print(f"探し当てた道の、最初の区間の速さ = {(y_found[1] - y_found[0]) / (t1 / N):.3f} m/s （v0 = g t1/2 = {g * t1 / 2:.3f} m/s）")
```

でたらめな道から探し始めたのに、作用を小さくしていくと、点は放物線の上にきれいに並びました。最初の区間の速さが $v_0$ より小さく出るのは、それが最初の 0.1 s（$\Delta t$）の平均の速さで、その間に重力で遅くなった分（$g\,\Delta t/2 \approx 0.49$ m/s）を含むからです。運動方程式も初めの速さも使わず、「両端の位置と時間」と「作用を小さくする」だけで、ボールの動きが出てきたのです。

折れ線の作用が、放物線の作用（約 $-3.206$ J·s）と少し違うのは、折れ線で近づけたことによるずれです。刻みを細かくすると、どう変わるかを見ます。

```python
print(" N    探し当てた作用 [J s]   放物線との差 [J s]")
S_exact = -m * g**2 * t1**3 / 24
for N_try in [4, 8, 16, 32, 64]:
    r = minimize(polyline_action, np.zeros(N_try - 1), args=(N_try, t1, 0.0, 0.0, V_grav))
    print(f"{N_try:>3}   {r.fun:+.5f}              {r.fun - S_exact:+.2e}")
```

$N$ を2倍にするごとに、差はほぼ4分の1になっています（差は $\Delta t^2$ に比例）。

実は、この折れ線では、点の高さは $N$ が小さくても放物線の上に乗ります（上のずれは、`minimize` が止まるときの精度くらいの小さな値です）。作用を $y_i$ で偏微分して 0 とおくと

$$
\frac{\partial S}{\partial y_i} = -m\,\frac{y_{i+1} - 2y_i + y_{i-1}}{\Delta t} - mg\,\Delta t = 0
\quad\Longrightarrow\quad
\frac{y_{i+1} - 2y_i + y_{i-1}}{\Delta t^2} = -g
$$

となり、左辺は「速さの変わり方 ÷ 時間」、つまり加速度を差で近づけたものです。**作用を小さくする条件が、そのまま「加速度 $= -g$」になっている** わけです。放物線は、この差の式をちょうど満たします。

### やってみよう

上の最初のセルの `y_start` を `np.random.default_rng(1).uniform(-5, 5, N - 1)`（負の高さも含むでたらめな道）や、`np.full(N - 1, 20.0)`（全部 20 m の高さ）に変えて動かしましょう。探し始めの道を変えても、同じ放物線にたどり着きますか。

## オイラー・ラグランジュの方程式から、ニュートンの運動方程式が出る

数値で見てきたことを、式で言います。1次元で、位置 $x$ だけで決まる位置エネルギー $V(x)$ の中を動く質量 $m$ の物を考えます。ラグランジアンは

$$
L(x, \dot{x}) = T - V = \frac{1}{2}m\dot{x}^2 - V(x)
$$

です。第3回で導いたオイラー・ラグランジュの方程式は、$x \to t$（積分する変数）、$y \to x$（道）、$y' \to \dot{x}$、$F \to L$ と読み替えると

$$
\frac{d}{dt}\left(\frac{\partial L}{\partial \dot{x}}\right) = \frac{\partial L}{\partial x}
$$

です。これが「作用が停留する道」の満たす式で、**ラグランジュの方程式** と呼ばれます。導き方は第3回とまったく同じで、ずらし方 $\eta(t)$ の両端を止めること（$\eta(t_0) = \eta(t_1) = 0$）を部分積分で使いました。「両端の時刻と位置を決める」という原理の言い方は、ここで効いています。

第2回で学んだように、$x$ と $\dot{x}$ を別々の変数とみなして偏微分します。

- $\dfrac{\partial L}{\partial \dot{x}} = m\dot{x}$（$V$ は $\dot{x}$ を含まない）。これは **運動量** です
- $\dfrac{\partial L}{\partial x} = -\dfrac{dV}{dx}$（$T$ は $x$ を含まない）。これは位置エネルギーから決まる **力** $F$ です（坂を下る向きに働く）

左辺は $\dfrac{d}{dt}(m\dot{x}) = m\ddot{x}$ なので、方程式は

$$
m\ddot{x} = -\frac{dV}{dx}
$$

となります。**ニュートンの運動方程式（質量 × 加速度 = 力）そのもの** です。単位も見ておくと、$m\ddot{x}$ は $\mathrm{kg\,m/s^2} = \mathrm{N}$、$dV/dx$ は $\mathrm{J/m} = \mathrm{N}$ で、そろっています。

「実際の道を少しずらす」の節で、ボールの作用を広げたときの $\varepsilon$ の1次の項 $\displaystyle\int (m\dot{y}_0\dot{\eta} - mg\eta)\,dt$ が実際の道で 0 になる理由も、これで分かります。1つ目の項を部分積分すると $-\displaystyle\int m\ddot{y}_0\,\eta\,dt$ になり（両端で $\eta = 0$）、1次の項は $-\displaystyle\int (m\ddot{y}_0 + mg)\,\eta\,dt$ です。実際の道では $m\ddot{y}_0 = -mg$ なので、かっこの中が 0 です。

$V(x)$ の形を決めないまま、SymPy の `euler_equations`（第3回で使ったもの）で確かめます。

```python
t_s = sp.symbols('t')
m_s, g_s = sp.symbols('m g', positive=True)
x = sp.Function('x')(t_s)
V = sp.Function('V')          # 形を決めていない位置エネルギー V(x)

L_general = sp.Rational(1, 2) * m_s * x.diff(t_s)**2 - V(x)
eq_general = euler_equations(L_general, x, t_s)[0]
print("ラグランジュの方程式：", eq_general)

# 重力 V = m g x（x を上向きの高さとする）を入れると
L_grav = sp.Rational(1, 2) * m_s * x.diff(t_s)**2 - m_s * g_s * x
eq_grav = euler_equations(L_grav, x, t_s)[0]
print("重力のとき：", eq_grav)
print("加速度について解くと：", sp.solve(eq_grav, x.diff(t_s, 2)))
```

SymPy は $\dfrac{\partial L}{\partial x} - \dfrac{d}{dt}\dfrac{\partial L}{\partial \dot{x}} = 0$ の形で、$-V'(x) - m\ddot{x} = 0$ と返します（`Derivative(V(x(t)), x(t))` は「$V$ を $x$ で微分したもの」、つまり $V'(x) = dV/dx$ です）。重力なら $\ddot{x} = -g$ で、ボールの放物線の運動です。

ここまでで、「作用が停留する道」と「ニュートンの運動方程式を満たす道」は **同じもの** だと分かりました。最小作用の原理は、ニュートンの運動方程式と同じ物理を、別の言い方で述べたものです。

### やってみよう

上のセルの `L_grav` の位置エネルギーを、`m_s * g_s * x + 5`（定数 5 J を足す。位置エネルギーの 0 の位置を変えることにあたる）に変えて動かしましょう。運動方程式は変わりますか。作用の値は変わるのに、運動が変わらないのはなぜか、$\partial L/\partial x$ の計算から考えてみてください。

## なぜ T + V ではなく T − V なのか

第1回でも見たように、「ラグランジアンはエネルギー $T + V$ だ」というのは、人も AI もしやすい間違いです。$L = T + V$ にすると何が起きるかを、式と数値で見ます。

```python
L_plus = sp.Rational(1, 2) * m_s * x.diff(t_s)**2 + V(x)      # わざと T + V にした
eq_plus = euler_equations(L_plus, x, t_s)[0]
print("T + V から出る式：", eq_plus)
print("重力のとき加速度は：", sp.solve(euler_equations(sp.Rational(1, 2) * m_s * x.diff(t_s)**2 + m_s * g_s * x, x, t_s)[0], x.diff(t_s, 2)))
```

$T + V$ からは $m\ddot{x} = +\dfrac{dV}{dx}$ が出ます。力の向きが反対で、重力のときは $\ddot{x} = +g$、つまりボールが **上に向かって加速する** 運動です。現実とは違います。

折れ線で作用を小さくするやり方でも確かめます。`polyline_action` は `V_of` を引き算するので、$T + V$ にするには、符号を変えた位置エネルギーを渡せばよいです。

```python
N = 20
res_minus = minimize(polyline_action, np.zeros(N - 1), args=(N, t1, 0.0, 0.0, V_grav))
res_plus  = minimize(polyline_action, np.zeros(N - 1), args=(N, t1, 0.0, 0.0, lambda y: -V_grav(y)))   # T + V

plt.figure(figsize=(7, 4.5))
plt.plot(t_nodes, np.concatenate([[0.0], res_minus.x, [0.0]]), "o-", ms=4, label="∫(T − V) dt を小さくした道")
plt.plot(t_nodes, np.concatenate([[0.0], res_plus.x, [0.0]]), "s-", ms=4, label="∫(T + V) dt を小さくした道")
plt.axhline(0, color="gray", lw=0.8)
plt.xlabel("時間 t [s]")
plt.ylabel("高さ y [m]")
plt.title("T − V なら投げ上げの放物線、T + V なら手より下へ沈む道")
plt.legend()
plt.grid(True)
plt.show()
```

$T + V$ の作用を小さくすると、ボールは手より下へ沈んでから戻ってくる道になります。重力が上向きに働いているかのような運動です。

$T - V$ の道がなぜ放物線になるのかを、作用の2つの部分の「綱引き」として見ることができます。

- $\displaystyle\int T\,dt$ を小さくしたい：速さの2乗の積分なので、急がず、なるべく一定の速さで動きたい（両端が同じ高さなら、手の中にとどまるのが一番小さい）
- $\displaystyle -\int V\,dt$ を小さくしたい：つまり $\displaystyle\int V\,dt$ を大きくしたい。位置エネルギーの大きい所（高い所）に、なるべく長くいたい

高い所に長くいるには、最初に速く上がる必要がありますが、速く動くと $\int T\,dt$ が増えます。その兼ね合いで決まるのが放物線です。「高さが2倍の放物線」は高すぎて $T$ が増えすぎ、「手の中にとどまる」は $V$ を稼げず、どちらも作用が大きくなりました。$T + V$ にすると「低い所に長くいたい」に変わるので、沈む道になります。

ただし、これは結果の読み方の1つです。**自然がなぜ $T - V$ の積分を停留させる道を選ぶのか** は、古典力学の中では「そうなっている（ニュートンの運動方程式と同じ結果になる）」としか言えません。量子力学から見ると、その理由が見えてきます。これは第10回「量子力学と統計力学へのつながり」の話題の1つです。

$T + V$（全体のエネルギー）も大事な量で、摩擦が無ければ運動の間ずっと一定です（第1回で確かめました）。けれども、それは「運動の間、値が変わらない量」で、「作用として積分して停留させる量」とは役割が違います。

### やってみよう

`L_plus` の行の `+ V(x)` を `- 2 * V(x)`（$T - 2V$）に変えて動かしましょう。出てくる運動方程式は、本当の運動方程式とどう違いますか。$T$ と $V$ の「比」も、勝手に変えてはいけないことが分かります（一方で、$L$ 全体に同じ数を掛けても方程式は変わりません。例題2で確かめます）。

## 座標を替えても同じ形で使える：極座標

第2回で、運動方程式 $m\vec{a} = \vec{F}$ を極座標 $(r, \varphi)$ で書くと、加速度の外向き成分が $\ddot{r} - r\dot{\varphi}^2$ になるなど、「余分な項」を覚えておく必要があると見ました。ラグランジュの方程式では、その心配がありません。

理由は、作用の決まり方にあります。作用 $S$ は「道（各時刻に物がどこにいるか）」を1本決めると決まる数で、その場所を $(x, y)$ で表しても $(r, \varphi)$ で表しても、同じ道なら同じ値です。だから「作用が停留する道」も、どちらの座標で探しても同じ道です。そして、第3回でオイラー・ラグランジュの方程式を導いたとき、$y$ が「横と縦の座標」であることは一度も使っていません。なので、どんな座標 $q$ でも、$L$ をその座標と速さで書けば

$$
\frac{d}{dt}\left(\frac{\partial L}{\partial \dot{q}}\right) = \frac{\partial L}{\partial q}
$$

が、座標ごとに1本ずつ成り立ちます。

平面の上で、中心からの距離 $r$ だけで決まる位置エネルギー $V(r)$ の中を動く物で確かめます。第2回で求めたように、極座標の速さの2乗は $\dot{r}^2 + r^2\dot{\varphi}^2$ なので

$$
L = \frac{1}{2}m\left(\dot{r}^2 + r^2\dot{\varphi}^2\right) - V(r)
$$

です。これを $r$ と $\varphi$ のそれぞれについて、ラグランジュの方程式に入れます。

```python
r = sp.Function('r')(t_s)
phi = sp.Function('phi')(t_s)
Vr = sp.Function('V')        # 中心からの距離だけで決まる位置エネルギー V(r)

L_polar = sp.Rational(1, 2) * m_s * (r.diff(t_s)**2 + r**2 * phi.diff(t_s)**2) - Vr(r)
eq_r, eq_phi = euler_equations(L_polar, [r, phi], t_s)
print("r の式  ：", sp.simplify(eq_r))
print("φ の式  ：", sp.simplify(eq_phi))
print("∂L/∂φ' =", sp.diff(L_polar, phi.diff(t_s)))
```

$r$ の式は、整理すると

$$
m\left(\ddot{r} - r\dot{\varphi}^2\right) = -\frac{dV}{dr}
$$

です。左辺には、第2回で力から計算した外向きの加速度 $\ddot{r} - r\dot{\varphi}^2$ が、**何も覚えていなくても自動で** 出てきました。$r\dot{\varphi}^2$ の項は、$T$ の中の $\frac{1}{2}mr^2\dot{\varphi}^2$ を $r$ で偏微分したところから出ています。

$\varphi$ の式は、$L$ が $\varphi$ そのものを含まない（$\partial L/\partial \varphi = 0$）ので

$$
\frac{d}{dt}\left(m r^2\dot{\varphi}\right) = 0
$$

です。$mr^2\dot{\varphi}$（**角運動量**）が時間によらず一定、という意味です。「$L$ がある座標を含まないと、それに対応する量が保存する」というこの関係は、第7回「対称性があると保存する量がある（ネーターの定理）」で詳しく学びます。

数値でも確かめます。一番簡単なのは、力が働かない（$V = 0$）物です。力が無ければ物はまっすぐ等速で進むはずですが、極座標の方程式 $\ddot{r} = r\dot{\varphi}^2$、$\dfrac{d}{dt}(r^2\dot{\varphi}) = 0$（つまり $\ddot{\varphi} = -2\dot{r}\dot{\varphi}/r$）は、見た目ではまっすぐ進むようには見えません。$r = 1$ m、$\varphi = 0$ から、中心と垂直な向きに速さ 1 m/s で出発させ（$\dot{r} = 0$、$\dot{\varphi} = 1$ rad/s）、`solve_ivp` で解いて $(x, y) = (r\cos\varphi, r\sin\varphi)$ に直します。まっすぐ進むなら、$x = 1$ m のまま $y$ だけが増えるはずです。

```python
def free_polar(t, s):
    """力の無い物の、極座標でのラグランジュの方程式。s = [r, φ, r', φ']"""
    r_, phi_, dr_, dphi_ = s
    return [dr_, dphi_, r_ * dphi_**2, -2 * dr_ * dphi_ / r_]

t_eval = np.linspace(0, 3, 301)
for rtol in [1e-3, 1e-6, 1e-9]:
    sol = solve_ivp(free_polar, [0, 3], [1.0, 0.0, 0.0, 1.0], t_eval=t_eval, rtol=rtol, atol=rtol * 1e-3)
    xs_free = sol.y[0] * np.cos(sol.y[1])
    ys_free = sol.y[0] * np.sin(sol.y[1])
    print(f"rtol = {rtol:.0e}：x の 1 m からの最大のずれ = {np.max(np.abs(xs_free - 1)):.1e} m、"
          f"t = 3 s での y = {ys_free[-1]:.6f} m（まっすぐなら 3 m）")

plt.figure(figsize=(5, 5))
plt.plot(xs_free, ys_free, label="極座標の方程式を解いた道")
plt.plot([0], [0], "k+", ms=12, label="原点（極座標の中心）")
plt.xlabel("x [m]")
plt.ylabel("y [m]")
plt.xlim(-0.5, 3.5)
plt.ylim(-0.5, 3.5)
plt.gca().set_aspect("equal")
plt.title("力が無い物を極座標で解くと、まっすぐな道になる")
plt.legend()
plt.grid(True)
plt.show()
```

極座標で解いた道は、$x = 1$ m の直線の上を、1 秒に 1 m ずつ進んでいます。`rtol`（`solve_ivp` に「どれくらいの精度で解くか」を伝える数）を小さくするほど、直線からのずれは小さくなり、ずれが数値で解いたことによる誤差だと分かります。中心から見ると、物は遠ざかりながら（$r$ が増える）角度の変わり方が遅くなり（$r^2\dot{\varphi}$ が一定なので）、その組み合わせがちょうど直線になっています。

### やってみよう

上のセルの最初の値 `[1.0, 0.0, 0.0, 1.0]` を `[1.0, 0.0, 0.5, 1.0]`（外向きにも 0.5 m/s で動き出す）に変えて動かしましょう。道はやはり直線になりますか（$x = 1$ のままではなくなるので、グラフで見てください）。直線の向きは、最初の速度 $(\dot{x}, \dot{y}) = (0.5, 1)$ m/s と合っていますか。

## 実例：バスケットボールのシュートの道を、作用から求める

最小作用の原理は、「どこから出て、いつ、どこに着くか」を決めて道を探す形をしています。運動方程式は「今の位置と速さ」から先を求める形なので、ちょうど逆の聞き方です。この形が役に立つ場面を、バスケットボールのシュートで見ます。

手を離れる位置を高さ 2.0 m、リングの高さを 3.05 m（10 フィート。よく知られた値）、手からリングまでの横の距離を 4.0 m（例として）とします。ボールを手から離して **1.0 秒後に** リングに届けるには、どんな道を飛ばせばよいでしょうか（空気の抵抗は考えません）。

横 $x$ と高さ $y$ の両方を折れ線にして、作用 $\displaystyle\int \left[\frac{1}{2}m(\dot{x}^2 + \dot{y}^2) - mgy\right]dt$ を小さくします。ボールの質量は約 0.6 kg としますが、$m$ は作用全体に掛かるだけなので、道には効きません。

```python
m_bb = 0.6                         # バスケットボールの質量 [kg]（およその値。道には効かない）
xA, yA = 0.0, 2.0                  # 手を離れる位置 [m]
xB, yB = 4.0, 3.05                 # リングの位置 [m]（高さ 3.05 m = 10 フィート、横の距離は例）
T_shot = 1.0                       # リングに届くまでの時間 [s]

def shot_action(z, N):
    """横と高さの折れ線の道（間の点を z = [x1..x_{N-1}, y1..y_{N-1}] にまとめたもの）の作用 [J s]"""
    xs_ = np.concatenate([[xA], z[:N - 1], [xB]])
    ys_ = np.concatenate([[yA], z[N - 1:], [yB]])
    dt = T_shot / N
    vx, vy = np.diff(xs_) / dt, np.diff(ys_) / dt
    V_mid = m_bb * g * 0.5 * (ys_[:-1] + ys_[1:])
    return np.sum((0.5 * m_bb * (vx**2 + vy**2) - V_mid) * dt)

plt.figure(figsize=(7, 4.5))
print(" N    初めの速さ (横, 縦) [m/s]")
for N in [10, 20, 40, 80]:
    s_frac = np.linspace(0, 1, N + 1)[1:-1]
    z_start = np.concatenate([xA + (xB - xA) * s_frac, yA + (yB - yA) * s_frac])   # 手とリングを結ぶ直線から探し始める
    res_shot = minimize(shot_action, z_start, args=(N,), method="L-BFGS-B", options={"maxiter": 20000})
    xs_shot = np.concatenate([[xA], res_shot.x[:N - 1], [xB]])
    ys_shot = np.concatenate([[yA], res_shot.x[N - 1:], [yB]])
    dt = T_shot / N
    print(f"{N:>3}   ({(xs_shot[1] - xs_shot[0]) / dt:.3f}, {(ys_shot[1] - ys_shot[0]) / dt:.3f})")
    if N == 40:
        plt.plot(xs_shot, ys_shot, "o-", ms=3, label=f"作用を小さくした道（折れ線 {N} 本）")

vx0 = (xB - xA) / T_shot
vy0 = (yB - yA + 0.5 * g * T_shot**2) / T_shot
print(f"式から：({vx0:.3f}, {vy0:.3f})  速さ {np.hypot(vx0, vy0):.2f} m/s、角度 {np.degrees(np.arctan2(vy0, vx0)):.1f} 度")

tt = np.linspace(0, T_shot, 100)
plt.plot(xA + vx0 * tt, yA + vy0 * tt - 0.5 * g * tt**2, "k", lw=4, alpha=0.3, label="放物線（式から）")
plt.plot([xB], [yB], "o", color="orange", ms=14, label="リング")
plt.xlabel("横 x [m]")
plt.ylabel("高さ y [m]")
plt.title("1.0 秒でリングに届くシュートの道")
plt.legend(fontsize=9)
plt.grid(True)
plt.show()
```

作用を小さくして見つけた道は放物線に重なり、そこから「手を離すときの速度」も読み取れます。横の速さは 4.00 m/s で式と合います。縦の速さは、折れ線の本数が少ないと式の値（約 5.95 m/s）より小さく出ますが、本数を2倍にするごとに差がほぼ半分になり、近づいていきます（速さ約 7.2 m/s、上向き約 56 度）。差が出るのは、最初の区間の傾きが「最初の $\Delta t$ の間の平均の速さ」で、その間に重力で $g\,\Delta t/2$ だけ遅くなった分を含むからです。たとえば $N = 10$（$\Delta t = 0.1$ s）では $g\,\Delta t/2 \approx 0.49$ m/s で、表の差とちょうど合います。

なお、探し始めの道をでたらめにしたり、本数を何百本にも増やしたりすると、`minimize` がうまく止まらないことがあります。変数がとても多い最小の問題は、コンピューターにとっても難しいのです。

運動方程式で同じ問題を解くなら、「初めの速度を仮に決めて飛ばし、リングに届かなければ速度を直す」ことを繰り返すか、この例のように式で解ける場合は式を立てることになります。作用を使うと、両端を決めた問題を、そのまま「作用を小さくする（停留させる）道を探す」問題として扱えます。短い時間の運動では作用が本当に最小になるので、このように `minimize` で探せます。

## 例題

### 例題1

「実際の道を少しずらす」の節の `shifted_action` を使い、ボールの実際の道を `eta = sin(πt/t1)` で $\varepsilon = 0.1$ m ずらしたときの作用の変化を、$t_1 = 2$ s のまま、ボールの質量を `m = 0.1` から `m = 0.2` に変えて計算しましょう。作用の変化は何倍になりますか。式 $\dfrac{m\pi^2}{4t_1}\varepsilon^2$ と合っていますか。確かめたら `m = 0.1` に戻しておきましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。Python の関数の中で使っている変数 m を、関数の外で書き換えると、次に関数を呼んだときの結果は変わりますか。」

### 例題2

SymPy の `euler_equations` を使って、次の3つのラグランジアンから出る運動方程式が、どれも $m\ddot{x} = -mg$ と同じになることを確かめましょう（$x$ は上向きの高さ）。

1. $L_1 = \frac{1}{2}m\dot{x}^2 - mgx$
2. $L_2 = 3L_1$（全体を3倍）
3. $L_3 = L_1 + \dfrac{d}{dt}\left(x\,t\right)$（時刻と位置の関数 $x t$ の時間微分を足す）

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。SymPy で x(t) を関数として作り、x*t を t で微分した式を、ラグランジアンに足すにはどう書けばよいですか。」

### 例題3

ばねの例で、ずらし方 $\eta = \sin(\pi t/t_1)$ の作用の変化の式 $\dfrac{\varepsilon^2 t_1}{4}\left(\dfrac{m\pi^2}{t_1^2} - k\right)$ を、$t_1$ を 0.1 s から 1.0 s まで変えてグラフに描きましょう（$\varepsilon = 0.01$ m）。符号が変わる $t_1$ を読み取り、半周期 0.5 s と合うかを確かめましょう。さらに、いくつかの $t_1$ で `spring_shift` を使った数値の結果も点で重ねてください。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。NumPy の配列 t1_list に対して、式の値を一度に計算してグラフにするには、どう書けばよいですか。」

### 例題4

「道を折れ線で近づけて」の節の `polyline_action` を使って、ばね（`V_spring`）の作用を小さくする道を探しましょう。両端はどちらも $x = 0$、折れ線は 40 本、探し始めの道は `np.random.default_rng(0).uniform(-0.01, 0.01, N - 1)` とします。時間の長さを $t_1 = 0.4$ s にしたときと $t_1 = 0.8$ s にしたときで、`minimize` の結果（作用の値と、道の大きさ）はどう違いますか。その違いを、「ばねの例」の節の話で説明しましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。scipy.optimize.minimize の結果 res で、うまく止まったかどうかと、そのときの関数の値は、どの名前で見られますか。」

## この回のポイント

- 道を1本入れると数が出る作用 $S = \displaystyle\int (T - V)\,dt$（単位 J·s）は、両端の時刻と位置を決めたとき、実際の運動の道で停留する（最小作用の原理、ハミルトンの原理）。時間が短いと最小だが、長い時間では最小でなく峠になることもある（最大にはならない）
- $L = T - V$ をラグランジュの方程式 $\dfrac{d}{dt}\dfrac{\partial L}{\partial \dot{x}} = \dfrac{\partial L}{\partial x}$ に入れると、ニュートンの運動方程式 $m\ddot{x} = -dV/dx$ が出る。$T + V$ では力の向きが逆になる。道を折れ線で近づけて作用を小さくしても、同じ放物線が出る
- 作用は座標の選び方によらないので、極座標などどんな座標でも、$L$ をその座標で書けば同じ形の方程式が使え、$r\dot{\varphi}^2$ のような項も自動で出てくる

## 解答

### 例題1の解答

```python
eps = 0.1
for m in [0.1, 0.2]:
    dS = shifted_action(eps, y_true, dy_true) - shifted_action(0, y_true, dy_true)
    print(f"m = {m} kg：作用の変化 = {dS:.5f} J s   式 m π² ε² / (4 t1) = {m * np.pi**2 * eps**2 / (4 * t1):.5f} J s")
m = 0.1      # 元に戻しておく
```

質量を2倍にすると、作用の変化もちょうど2倍（約 0.00123 J·s から約 0.00247 J·s）になり、式と合います。作用 $\displaystyle\int\left(\frac{1}{2}m\dot{y}^2 - mgy\right)dt$ は全体に $m$ が掛かっているので、作用もその変化も $m$ に比例します。運動方程式 $m\ddot{y} = -mg$ も両辺に $m$ があり、ボールの道は質量によりません。関数 `action` は、呼ばれたときの外の `m` を使うので、`m` を書き換えると結果が変わります。

### 例題2の解答

```python
xt = sp.Function('x')(t_s)
L1 = sp.Rational(1, 2) * m_s * xt.diff(t_s)**2 - m_s * g_s * xt
L2 = 3 * L1
L3 = L1 + sp.diff(xt * t_s, t_s)        # d/dt (x t) = x' t + x を足す

for name, Lx in [("L1", L1), ("L2", L2), ("L3", L3)]:
    eq = euler_equations(Lx, xt, t_s)[0]
    print(name, "：", eq, "  → x'' =", sp.solve(eq, xt.diff(t_s, 2))[0])
```

3つとも $\ddot{x} = -g$ です。$L_2$ は方程式の両辺が3倍になるだけです。$L_3$ では、足した $\dot{x}t + x$ から、$\partial/\partial x$ で $1$、$\dfrac{d}{dt}\partial/\partial\dot{x}$ で $\dfrac{d}{dt}t = 1$ が出て、打ち消し合います。作用で言えば、$\displaystyle\int \frac{d}{dt}(xt)\,dt = \big[x t\big]_{t_0}^{t_1}$ は両端の値だけで決まり、両端を止めた道の比べ合いでは、どの道でも同じ数を足すことになるので、停留する道は変わりません。このように、同じ運動を表すラグランジアンは1つではありません（$T - V$ はその代表です）。

### 例題3の解答

```python
eps = 0.01
t1_list = np.linspace(0.1, 1.0, 200)
dS_formula = eps**2 * t1_list / 4 * (m * np.pi**2 / t1_list**2 - k)

t1_check = [0.2, 0.4, 0.6, 0.8, 1.0]
dS_numeric = [spring_shift(eps, T_end, 1) - spring_shift(0, T_end, 1) for T_end in t1_check]

plt.figure(figsize=(7, 4))
plt.plot(t1_list, dS_formula * 1e6, label="式")
plt.plot(t1_check, np.array(dS_numeric) * 1e6, "o", label="数値（spring_shift）")
plt.axhline(0, color="gray", ls=":")
plt.axvline(np.pi / omega, color="red", ls="--", label="半周期 π/ω = 0.5 s")
plt.xlabel("時間の長さ t1 [s]")
plt.ylabel("作用の変化 [μJ s]")
plt.title("ばね：η = sin(πt/t1) で ε = 1 cm ずらしたときの作用の変化")
plt.legend()
plt.grid(True)
plt.show()

print(f"式で符号が変わる t1 = π √(m/k) = {np.pi * np.sqrt(m / k):.3f} s")
```

作用の変化は、$t_1$ が 0.5 s より短いと正、長いと負になり、ちょうど半周期で符号が変わります。数値の点も式の線に乗ります。$t_1$ が短いほど変化が大きいのは、両端を止めたまま短い時間でずらすと、速さ $\dot{\eta}$ が大きくなり、$T$ の部分が大きく増えるからです。

### 例題4の解答

```python
N = 40
for T_end in [0.4, 0.8]:
    x_start = np.random.default_rng(0).uniform(-0.01, 0.01, N - 1)
    res4 = minimize(polyline_action, x_start, args=(N, T_end, 0.0, 0.0, V_spring))
    print(f"t1 = {T_end} s：うまく止まったか = {res4.success}、作用 = {res4.fun:.3e} J s、"
          f"道の一番大きいずれ = {np.max(np.abs(res4.x)):.3e} m")
```

$t_1 = 0.4$ s では、`minimize` はうまく止まり、作用はほぼ 0、道もほぼ $x = 0$（つりあいの位置にとどまる、という実際の運動）になります。半周期より短いので、実際の道で作用が本当に最小だからです。

$t_1 = 0.8$ s では、作用は負の値になり、1 cm 以下のでたらめな道から始めたのに、道はけた違いに大きくなります。止まった所の作用や道の大きさ、`success` が `True` か `False` かは、`minimize` の止まり方（SciPy の版など）で変わるので、決まった答えはありません（作者の環境では `success` が `False`、道の大きさは数 m でした）。半周期より長いので、$x = 0$ の道は最小ではなく峠で、$\sin(\pi t/t_1)$ の向きにずらすほど作用はいくらでも小さくなります（$\varepsilon^2$ に負の数が掛かる）。つまり、作用を一番小さくする道は **無い** のです。それでも、実際の運動 $x = 0$ で作用が停留していることは変わりません。「最小作用」を「`minimize` で探せばよい」と思い込むと、長い時間では失敗する、という例です。

次の回：第5回「ラグランジュの方程式で振り子やばねを解く」
