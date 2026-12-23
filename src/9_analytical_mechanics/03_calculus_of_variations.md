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

# 教材9「解析力学」第3回　一番短い道・一番速い道を探す（変分法）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/9_analytical_mechanics/03_calculus_of_variations.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

**この回でできるようになること**

- 「道（関数）を1本入れると、長さやかかる時間という数が1つ出てくる量」（汎関数）を、コードで計算して比べられる
- 一番短い道が直線、一番速く滑り降りる道がサイクロイドになることを、数値の比較と、道を折れ線で近づけて直接最小にする計算で確かめられる
- 道を少しずらしても長さや時間が（1次では）変わらない、という条件からオイラー・ラグランジュの方程式を導き、SymPy で確かめられる

**先に済ませておく回**：第2回「なぜ運動を別の書き方で表すのか（数学：偏微分を急ぎ足で）」（偏微分と、位置と速度を別々の変数とみなす考え方を使います。積分は高校の数学の範囲を使います）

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
from scipy.integrate import quad                       # 数値で積分する
from scipy.optimize import brentq, minimize, minimize_scalar
from matplotlib import animation
from IPython.display import HTML

g = const.g  # 標準の重力加速度 9.80665 m/s^2（scipy.constants の値）
```

第2回で、ラグランジュの方程式

$$
\frac{d}{dt}\left(\frac{\partial L}{\partial \dot{\theta}}\right) = \frac{\partial L}{\partial \theta}
$$

が「なぜこの形なのか」は第3回と第4回で学ぶ、と予告しました。この回では、物理をいったん離れて、「一番短い道」「一番速い道」を探すという数学の問題を考えます。その答えを探す道具（**変分法**）から、ちょうどこの形の式が出てきます。第4回「最小作用の原理とラグランジアン」では、その道具を運動に当てはめます。

## 道を1本入れると数が1つ出てくる：汎関数

地図の上で、家から駅まで行く道はいろいろ選べます。道を1本決めると、その道の **長さ** が1つの数として決まります。ふつうの関数は「数を入れると数が出る」ものですが、こちらは「**関数（道の形）を入れると数が出る**」ものです。このような量を **汎関数**（はんかんすう）といいます。

道を $y = y(x)$ という曲線で表し、$x = a$ から $x = b$ までの長さを考えます。$x$ が $dx$ だけ進む間に $y$ は $y'\,dx$ だけ変わるので（$y' = dy/dx$ は傾き）、その小さな部分の長さは三平方の定理から

$$
ds = \sqrt{dx^2 + (y'\,dx)^2} = \sqrt{1 + y'^2}\,dx
$$

です。全部足すと（積分すると）道の長さは

$$
\mathcal{L}[y] = \int_a^b \sqrt{1 + y'(x)^2}\,dx
$$

です。$[y]$ と角かっこで書くのは、「$x$ の値1つではなく、関数 $y$ 全体を入れて決まる」という印です（$\mathcal{L}$ は筆記体の L で、ラグランジアンの $L$ とは別物です）。単位を見ると、$y'$ は m/m で単位が無く、$dx$ が m なので、$\mathcal{L}$ は m で長さになっています。

点 $(0, 0)$ から $(1, 1)$（単位は m）までの道を何本か作り、長さを数値で計算します。積分は `scipy.integrate.quad`（関数と区間を渡すと、数値で積分した値と誤差の見積もりを返す）で行います。

```python
# いろいろな道 y(x) と、その傾き y'(x)。どれも (0,0) と (1,1) を通る
paths = {
    "直線 y = x":            (lambda x: x,                          lambda x: 1.0 + 0 * x),
    "放物線 y = x²":         (lambda x: x**2,                       lambda x: 2 * x),
    "y = x³":                (lambda x: x**3,                       lambda x: 3 * x**2),
    "波打つ道 y = x + 0.2 sin 2πx": (lambda x: x + 0.2 * np.sin(2 * np.pi * x),
                                     lambda x: 1 + 0.4 * np.pi * np.cos(2 * np.pi * x)),
}

def path_length(dy):
    """傾き dy(x) を受け取り、x = 0 から 1 までの長さ ∫√(1+y'²) dx を返す [m]"""
    value, err = quad(lambda x: np.sqrt(1 + dy(x)**2), 0, 1)
    return value

xs = np.linspace(0, 1, 200)
plt.figure(figsize=(5.5, 5))
for name, (yf, dyf) in paths.items():
    plt.plot(xs, yf(xs), label=f"{name}：{path_length(dyf):.4f} m")
plt.xlabel("x [m]")
plt.ylabel("y [m]")
plt.title("(0,0) から (1,1) へのいろいろな道と、その長さ")
plt.legend(fontsize=9)
plt.gca().set_aspect("equal")
plt.grid(True)
plt.show()

print(f"√2 = {np.sqrt(2):.4f}")
```

直線の長さは $\sqrt{2} \approx 1.4142$ m で、ほかのどの道よりも短くなっています。当たり前に見えますが、「どんな形の道と比べても直線が一番短い」と言うには、無数にある道を全部調べるわけにはいきません。この回の目標は、それを **式で** 言えるようにすることです。

### やってみよう

`paths` に、自分で考えた道を1本足しましょう。たとえば `y = x**0.5`（傾きは `0.5 / np.sqrt(x)` で、$x = 0$ で無限大になりますが、`quad` はたいてい計算できます）や `y = np.sin(np.pi * x / 2)`。どれも直線より長くなりますか。

## 直線を少しずらしてみる：「1次では変わらない」

直線が一番短いことを、別の見方で確かめます。直線 $y_0(x) = x$ を、少しだけずらした道

$$
y(x) = y_0(x) + \varepsilon\,\eta(x)
$$

を考えます。$\eta(x)$（イータ）は「ずらし方」を決める関数で、両端は動かさないので $\eta(0) = \eta(1) = 0$ とします。たとえば $\eta(x) = \sin \pi x$ です。$\varepsilon$（イプシロン）は「どれだけずらすか」を決める数です。

こうすると、長さ $\mathcal{L}$ は $\varepsilon$ という **ただの数1つの関数** になります。汎関数の問題を、ふつうの関数の問題に引き戻したわけです。$\varepsilon$ を変えて長さを描いてみます。

```python
def length_shifted(eps, eta_prime):
    """y = x + ε η(x) の長さ。η の傾き eta_prime(x) を渡す [m]"""
    value, err = quad(lambda x: np.sqrt(1 + (1 + eps * eta_prime(x))**2), 0, 1)
    return value

eta_prime = lambda x: np.pi * np.cos(np.pi * x)     # η(x) = sin πx の傾き

eps_list = np.linspace(-0.3, 0.3, 61)
lengths = np.array([length_shifted(e, eta_prime) for e in eps_list])

plt.figure(figsize=(7, 4))
plt.plot(eps_list, lengths)
plt.axhline(np.sqrt(2), color="gray", ls=":", label="直線の長さ √2")
plt.xlabel("ずらす量 ε（η(x) = sin πx に掛ける数）")
plt.ylabel("道の長さ [m]")
plt.title("直線を少しずらしたときの長さ")
plt.legend()
plt.grid(True)
plt.show()

for e in [0.1, 0.01, 0.001]:
    dL = length_shifted(e, eta_prime) - np.sqrt(2)
    print(f"ε = {e:<6}：長さの増え = {dL:.3e} m   増え ÷ ε² = {dL / e**2:.4f}")
```

グラフは $\varepsilon = 0$ で一番低い、谷の形です。大事なのは数の表のほうです。$\varepsilon$ を 10 分の 1 にすると、長さの増えは **100 分の 1** になり、「増え ÷ $\varepsilon^2$」がほぼ一定（約 0.87）です。つまり、長さの増えは $\varepsilon$ に比例せず、$\varepsilon^2$ に比例しています。

これは、ふつうの関数の最小と同じことです。$f(\varepsilon)$ が $\varepsilon = 0$ で一番小さいなら、そこでのグラフの傾き $f'(0)$ は 0 で、すぐ近くでは $f(\varepsilon) \approx f(0) + (\text{数}) \times \varepsilon^2$ となります。もし傾きが 0 でなければ、$\varepsilon$ を正か負のどちらかにずらすと $\varepsilon$ に比例して短くなるはずで、一番短いとは言えません。

まとめると、**一番短い道では、どんなずらし方 $\eta$ をしても、長さの変化は $\varepsilon$ の1次では 0** です。式で書けば

$$
\left.\frac{d\mathcal{L}}{d\varepsilon}\right|_{\varepsilon = 0} = 0 \quad (\text{どんな } \eta \text{ でも})
$$

です。この「1次の変化」のことを **変分** といい、変分が 0 になる道を探すのが **変分法** です。

一言だけ注意です。傾きが 0 なのは、一番小さいとき（谷）だけでなく、一番大きいとき（山）や、峠のような点でも同じです。変分法の条件「1次の変化が 0」が保証するのは、厳密には「**近くの道と比べて、1次では変わらない**」（**停留する** といいます）ことだけです。直線や、この後のサイクロイドでは、実際に一番小さくなっています。

### やってみよう

ずらし方を `eta_prime = lambda x: 2 * np.pi * np.cos(2 * np.pi * x)`（$\eta = \sin 2\pi x$、真ん中で上下に1回ずつ波打つ）に変えて動かしましょう。やはり $\varepsilon = 0$ が谷になり、増えは $\varepsilon^2$ に比例しますか。「増え ÷ $\varepsilon^2$」の値は変わりますか。

## 一番速く滑り降りる道：最速降下線

今度は「一番短い道」ではなく「一番速い道」です。

高い所の点 A から、低い所の点 B まで、なめらかな（摩擦の無い）レールを作り、小さな玉を静かに放して滑らせます。**どんな形のレールなら、一番早く B に着くでしょうか。** 滑り台やジェットコースターの形を決めるときに出てきそうな問いです。

直線が一番短いので一番速そうに思えますが、そうではありません。最初に急に下ると、早く速さがつき、その速さで残りを進めるからです。一方、急に下りすぎると道が長くなります。その兼ね合いで一番速い道が決まります。

この問題は、1696 年にヨハン・ベルヌーイ（Johann Bernoulli）が学術誌 *Acta Eruditorum* で数学者たちに出した問題として知られ、翌 1697 年に、ヨハン自身、兄のヤコブ・ベルヌーイ（Jakob Bernoulli）、ライプニッツ（Gottfried Wilhelm Leibniz）、ニュートン（Isaac Newton、名前を伏せて発表）たちの解が発表されました。答えの曲線を **最速降下線**（ブラキストクローネ。ギリシャ語で「最も短い時間」）といいます。それより前の 1638 年に、ガリレオ（Galileo Galilei）は『新科学対話』で、円弧に沿って下るほうが直線より速いことを論じていましたが、円弧が一番速いとしたのは誤りでした。

### かかる時間の汎関数

A を原点にとり、横に $x$、**下向きに** $y$ をとります（下るほど $y$ が大きい）。摩擦が無ければエネルギーは保存するので、$y$ だけ下った所での速さ $v$ は

$$
\frac{1}{2}mv^2 = mgy \quad \Rightarrow \quad v = \sqrt{2gy}
$$

で、道の形によりません（レールが押す力は動く向きと垂直なので仕事をしない、という第2回の話です）。小さな部分 $ds$ を通るのにかかる時間は $ds / v$ なので、B $(x_1, y_1)$ までの時間は

$$
\mathcal{T}[y] = \int_0^{x_1} \frac{\sqrt{1 + y'^2}}{\sqrt{2gy}}\,dx
$$

です。これも、道 $y(x)$ を入れると時間が1つ出る汎関数です。単位は、分子が単位なし、$\sqrt{2gy}$ が m/s、$dx$ が m なので、全体で s になっています。

### 直線・円弧・サイクロイドを比べる

答えを先に言うと、最速降下線は **サイクロイド** という曲線です。サイクロイドは、自転車の車輪のふちに付けた反射板が、自転車が進むときに描く曲線です。半径 $R$ の円が転がると、ふちの点は

$$
x = R(\varphi - \sin\varphi), \qquad y = R(1 - \cos\varphi)
$$

を描きます（$\varphi$ は円が回った角度。ここでは $y$ が下向きなので、天井の下を転がる車輪を思い浮かべてください）。$\varphi = 0$ で真下に向かって出発し、だんだん横向きになります。

終点 B を $(1\ \mathrm{m},\ 1\ \mathrm{m})$（横に 1 m、下に 1 m）として、3つの道で時間を比べます。

- 直線
- 円弧：中心が $(1, 0)$、半径 1 m の4分の1の円。A で真下に向かって出発し、B で横向きになる
- サイクロイド：B を通るように $R$ と、B での角度 $\varphi_1$ を決める

サイクロイドが B を通る条件は $\dfrac{\varphi_1 - \sin\varphi_1}{1 - \cos\varphi_1} = \dfrac{x_1}{y_1}$ で、これは手では解けないので、`scipy.optimize.brentq`（符号が変わる区間を渡すと、関数が 0 になる所を探す）で数値で解きます。

時間は、どの道も「媒介変数 $s$ で表した曲線 $(x(s), y(s))$」として、$\displaystyle \int \frac{\sqrt{x'(s)^2 + y'(s)^2}}{\sqrt{2g\,y(s)}}\,ds$ を数値で積分して求めます。出発点では $y = 0$ で速さが 0 なので被積分関数が無限大になりますが、$1/\sqrt{y}$ くらいの無限大なら積分は有限の値になり、`quad` で計算できます。

```python
def travel_time(x_of, y_of, dx_of, dy_of, s0, s1):
    """曲線 (x(s), y(s))（y は下向き）を静かに滑り降りる時間 [s]。dx_of, dy_of は s での微分"""
    integrand = lambda s: np.sqrt(dx_of(s)**2 + dy_of(s)**2) / np.sqrt(2 * g * y_of(s))
    value, err = quad(integrand, s0, s1, limit=200)
    return value

def cycloid_through(x1, y1):
    """(x1, y1) を通るサイクロイドの R [m] と、終点での角度 φ1 [rad] を返す"""
    phi1 = brentq(lambda p: (p - np.sin(p)) / (1 - np.cos(p)) - x1 / y1, 1e-6, 2 * np.pi - 1e-6)
    R = y1 / (1 - np.cos(phi1))
    return R, phi1

x1, y1 = 1.0, 1.0       # 終点 B [m]（横、下）

# 直線：s を 0→1 として (x1 s, y1 s)
t_line = travel_time(lambda s: x1 * s, lambda s: y1 * s,
                     lambda s: x1 + 0 * s, lambda s: y1 + 0 * s, 0, 1)
# 円弧（x1 = y1 のときだけ使う）：中心 (x1, 0)、角度 s を 0→π/2
a = x1
t_arc = travel_time(lambda s: a - a * np.cos(s), lambda s: a * np.sin(s),
                    lambda s: a * np.sin(s), lambda s: a * np.cos(s), 0, np.pi / 2)
# サイクロイド：角度 φ を 0→φ1
R, phi1 = cycloid_through(x1, y1)
t_cyc = travel_time(lambda p: R * (p - np.sin(p)), lambda p: R * (1 - np.cos(p)),
                    lambda p: R * (1 - np.cos(p)), lambda p: R * np.sin(p), 0, phi1)

print(f"直線       ：{t_line:.4f} s   （式 √(2(x1²+y1²)/(g y1)) = {np.sqrt(2 * (x1**2 + y1**2) / (g * y1)):.4f} s）")
print(f"円弧       ：{t_arc:.4f} s")
print(f"サイクロイド：{t_cyc:.4f} s   （式 φ1 √(R/g) = {phi1 * np.sqrt(R / g):.4f} s、R = {R:.4f} m、φ1 = {phi1:.4f} rad）")
```

直線は約 0.639 s、円弧は約 0.592 s、サイクロイドは約 0.583 s で、サイクロイドが一番速くなりました。直線より 1 割近く速く、円弧よりもわずかに（1.5% ほど）速いです。

括弧の中の式も見ておきます。直線では、斜面に沿った加速度が一定（第2回の $g\sin\alpha$）なので、高校の物理の等加速度運動の式から時間が出せて、数値の積分と合っています。サイクロイドでは、媒介変数が $\varphi$ なので $x'$ と $y'$ は $\varphi$ での微分で、分子が $\sqrt{x'^2 + y'^2} = R\sqrt{(1 - \cos\varphi)^2 + \sin^2\varphi} = R\sqrt{2(1 - \cos\varphi)}$、分母が $\sqrt{2gy} = \sqrt{2gR(1 - \cos\varphi)}$ なので、被積分関数がちょうど $\sqrt{R/g}$ という一定の値になり、時間は $\varphi_1\sqrt{R/g}$ という簡単な式になります。$\sqrt{R/g}$ の単位は $\sqrt{\mathrm{m}/(\mathrm{m/s^2})} = \mathrm{s}$ で、時間になっています。

3つの道と、玉が同時に出発したときの様子を見ます。玉の位置は、「出発してから道の各点に着くまでの時間」を細かく計算しておき、それを逆に読んで（時刻から位置を）求めます。

```python
def arrival_table(x_of, y_of, dx_of, dy_of, s0, s1, n=300):
    """道の上の点の位置と、そこに着くまでの時間の表を作る"""
    s_grid = np.linspace(s0, s1, n)
    times = [0.0]
    for sa, sb in zip(s_grid[:-1], s_grid[1:]):
        times.append(times[-1] + travel_time(x_of, y_of, dx_of, dy_of, sa, sb))
    return x_of(s_grid), y_of(s_grid), np.array(times)

curves = {
    "直線":       arrival_table(lambda s: x1 * s, lambda s: y1 * s,
                                lambda s: x1 + 0 * s, lambda s: y1 + 0 * s, 0, 1),
    "円弧":       arrival_table(lambda s: a - a * np.cos(s), lambda s: a * np.sin(s),
                                lambda s: a * np.sin(s), lambda s: a * np.cos(s), 0, np.pi / 2),
    "サイクロイド": arrival_table(lambda p: R * (p - np.sin(p)), lambda p: R * (1 - np.cos(p)),
                                lambda p: R * (1 - np.cos(p)), lambda p: R * np.sin(p), 0, phi1),
}

fig, ax = plt.subplots(figsize=(5.5, 5))
dots = {}
for name, (xc, yc, tc) in curves.items():
    line, = ax.plot(xc, yc, label=f"{name}（{tc[-1]:.3f} s）")
    dots[name], = ax.plot([], [], "o", color=line.get_color(), ms=9)
ax.invert_yaxis()          # 下向きに y をとったので、グラフも下を正にする
ax.set_aspect("equal")
ax.set_xlabel("横 x [m]")
ax.set_ylabel("下向き y [m]")
ax.legend(loc="upper right")
ax.grid(True)
title = ax.set_title("")

frame_times = np.linspace(0, 0.66, 45)
def update(i):
    t_now = frame_times[i]
    for name, (xc, yc, tc) in curves.items():
        # 時刻 t_now での位置を、表から読む（着いた後は終点に止めておく）
        dots[name].set_data([np.interp(t_now, tc, xc)], [np.interp(t_now, tc, yc)])
    title.set_text(f"同時に放した玉　t = {t_now:.2f} s")
    return list(dots.values()) + [title]

anim = animation.FuncAnimation(fig, update, frames=len(frame_times), interval=80)
plt.close(fig)
HTML(anim.to_jshtml())
```

サイクロイドの玉は、最初にほぼ真下に落ちて一気に速くなり、途中から横向きに進んで、一番先に B に着きます。直線の玉は最初の加速がゆるやかで、出遅れたまま追いつけません。

### やってみよう

`x1, y1 = 1.0, 1.0` を `x1, y1 = 2.0, 1.0`（横に長い）に変えて、時間を比べるセルを動かしましょう（円弧は $x_1 = y_1$ のときだけの形なので、その行の結果は気にしなくてかまいません）。サイクロイドは直線より何割速くなりますか。確かめたら `1.0, 1.0` に戻し、そのセルを動かし直しておきましょう。

## 変分が 0 になる条件を式にする：オイラー・ラグランジュの方程式

長さも時間も、

$$
J[y] = \int_a^b F(y, y', x)\,dx
$$

の形をしています。$F$ は、道の高さ $y$、傾き $y'$、場所 $x$ から決まる式で、長さなら $F = \sqrt{1 + y'^2}$、時間なら $F = \sqrt{1 + y'^2}/\sqrt{2gy}$ です。この $J$ の変分が 0 になる条件を、一般の $F$ について式にします。高校の数学で追える所まで追い、1か所だけ「部分積分」という積分の技を急ぎ足で使います。

**手順1：ずらして、$\varepsilon$ の関数にする。** 両端を止めたずらし方 $\eta(x)$（$\eta(a) = \eta(b) = 0$）で、$y \to y + \varepsilon\eta$ とずらします。傾きは $y' \to y' + \varepsilon\eta'$ とずれます。

**手順2：$\varepsilon$ で微分する。** $F$ の中で $\varepsilon$ によって変わるのは、$y$ の所と $y'$ の所です。第2回で学んだように、$y$ と $y'$ を **別々の変数** とみなすと、連鎖律から

$$
\frac{d}{d\varepsilon} F(y + \varepsilon\eta,\ y' + \varepsilon\eta',\ x) = \frac{\partial F}{\partial y}\,\eta + \frac{\partial F}{\partial y'}\,\eta'
$$

です（$\varepsilon$ を少し変えたときの、$y$ の変わる速さが $\eta$、$y'$ の変わる速さが $\eta'$）。$J$ は $F$ を $x$ について足し合わせたものなので、$J$ を $\varepsilon$ で微分するには、$F$ を先に $\varepsilon$ で微分してから足し合わせれば済みます。$\varepsilon = 0$ とすると

$$
\left.\frac{dJ}{d\varepsilon}\right|_{\varepsilon=0} = \int_a^b \left( \frac{\partial F}{\partial y}\,\eta + \frac{\partial F}{\partial y'}\,\eta' \right) dx
$$

です。

**手順3：部分積分で $\eta'$ を $\eta$ に直す。** 2つ目の項には $\eta$ ではなく $\eta'$ が入っていて、このままでは「$\eta$ がどんな形でも 0」という条件を使いにくいので、$\eta'$ を $\eta$ に直します。積の微分の公式 $(u\eta)' = u'\eta + u\eta'$ を $a$ から $b$ まで積分すると、左辺は $\big[u\eta\big]_a^b$ なので

$$
\int_a^b u\,\eta'\,dx = \Big[u\,\eta\Big]_a^b - \int_a^b u'\,\eta\,dx
$$

が成り立ちます。これが **部分積分** です（微分を $\eta$ から $u$ に移す代わりに、符号が変わり、両端の項が出てくる）。$u = \dfrac{\partial F}{\partial y'}$ とし、両端では $\eta = 0$ なので $\big[u\eta\big]_a^b = 0$ です。すると

$$
\left.\frac{dJ}{d\varepsilon}\right|_{\varepsilon=0} = \int_a^b \left( \frac{\partial F}{\partial y} - \frac{d}{dx}\frac{\partial F}{\partial y'} \right) \eta(x)\,dx
$$

となります。ここで $\dfrac{d}{dx}$ は、実際の道 $y(x)$ に沿って $x$ を動かしたときのふつうの微分です（第2回の、偏微分 $\partial$ とふつうの微分 $d$ の区別）。

**手順4：どんな $\eta$ でも 0 なら、かっこの中が 0。** かっこの中を $E(x)$ と書きます。もし、ある場所 $x_*$ で $E(x_*) > 0$ だったとします。$E(x)$ はなめらかに変わる（急に跳ばない）ので、$x_*$ のすぐ近く（たとえば $x_*$ の前後 0.01 の範囲）でも $E > 0$ のままです。そこで、その範囲でだけ正で、ほかでは 0 という「こぶ」の形の $\eta$ を選びます（両端では 0 なので、ずらし方として使えます）。すると掛け算 $E(x)\,\eta(x)$ は、その範囲では「正 × 正」で正、ほかでは 0 なので、積分は正になり、「どんな $\eta$ でも 0」に反します。$E(x_*) < 0$ のときも、同じこぶで積分が負になって反します。だから、**どの場所でも $E(x) = 0$** でなければなりません。

こうして、変分が 0 になる道が満たす式

$$
\frac{d}{dx}\left(\frac{\partial F}{\partial y'}\right) = \frac{\partial F}{\partial y}
$$

が出ました。これを **オイラー・ラグランジュの方程式** といいます（18世紀にオイラー（Leonhard Euler）とラグランジュが整えた形です）。

第2回のラグランジュの方程式と並べてみてください。

$$
\frac{d}{dt}\left(\frac{\partial L}{\partial \dot{\theta}}\right) = \frac{\partial L}{\partial \theta}
$$

$x \to t$、$y \to \theta$、$y' \to \dot{\theta}$、$F \to L$ と読み替えると、**まったく同じ形** です。つまり、ラグランジュの方程式は「$\displaystyle\int L\,dt$ という汎関数の変分が 0」という条件を表しています。この $\displaystyle\int L\,dt$ が何なのか、なぜ運動がその変分を 0 にするのかが、第4回「最小作用の原理とラグランジアン」の話です。

### 一番短い道に当てはめる

$F = \sqrt{1 + y'^2}$ には $y$ が入っていないので、$\dfrac{\partial F}{\partial y} = 0$ です。すると方程式は $\dfrac{d}{dx}\left(\dfrac{\partial F}{\partial y'}\right) = 0$、つまり

$$
\frac{\partial F}{\partial y'} = \frac{y'}{\sqrt{1 + y'^2}} = (\text{一定})
$$

です。左辺は $y'$ だけで決まり、$y'$ が大きいほど大きくなる式なので、これが一定なら $y'$ も一定です。傾きが一定の道は **直線** です。最初のセルで数値で見たことが、式で言えました。

SymPy には、$F$ を渡すとオイラー・ラグランジュの方程式を作ってくれる `euler_equations` があるので、確かめます。

```python
from sympy.calculus.euler import euler_equations

xv = sp.symbols('x')
yf = sp.Function('y')(xv)

F_length = sp.sqrt(1 + yf.diff(xv)**2)
eq_length = euler_equations(F_length, yf, xv)[0]
print("SymPy の式：", eq_length)
print("整理すると：", sp.simplify(eq_length.lhs), "= 0")
print("解：", sp.dsolve(sp.simplify(eq_length.lhs * (1 + yf.diff(xv)**2)**sp.Rational(3, 2)), yf))
```

SymPy は $\dfrac{\partial F}{\partial y} - \dfrac{d}{dx}\dfrac{\partial F}{\partial y'} = 0$ の形で返します。整理すると $-\dfrac{y''}{(1 + y'^2)^{3/2}} = 0$ で、分母は 0 にならないので $y'' = 0$、解は $y = C_1 + C_2 x$（直線）です。$C_1$、$C_2$ は、両端の点を通るように決めます。

### やってみよう

`F_length` を `yf.diff(xv)**2`（$F = y'^2$）に変えて動かしましょう（`dsolve` の行の掛け算はそのままでも大丈夫です）。やはり直線になりますか。$\displaystyle\int y'^2\,dx$ は長さではありませんが、なぜ同じ答えになるのか、オイラー・ラグランジュの方程式の形から考えてみてください。確かめたら元に戻しておきましょう。

## 最速降下線がサイクロイドになることを確かめる

時間の $F = \dfrac{\sqrt{1 + y'^2}}{\sqrt{2gy}}$ でも、オイラー・ラグランジュの方程式を作れます。ただし、出てくる式は2回微分 $y''$ を含んで込み入っています。ここでは、もう1つの便利な事実を使います。

**$F$ が $x$ を直接含まないとき**（時間の $F$ は $y$ と $y'$ だけで決まります）、オイラー・ラグランジュの方程式を満たす道では

$$
F - y'\frac{\partial F}{\partial y'} = (\text{一定})
$$

が成り立ちます（**ベルトラミの公式** と呼ばれます）。2回微分の入った方程式が、1回微分だけの式になるので、ずっと扱いやすくなります。理由は、左辺を $x$ で微分すると、$F$ は連鎖律で $\dfrac{dF}{dx} = \dfrac{\partial F}{\partial x} + \dfrac{\partial F}{\partial y}\,y' + \dfrac{\partial F}{\partial y'}\,y''$、$y'\dfrac{\partial F}{\partial y'}$ は積の微分で $y''\dfrac{\partial F}{\partial y'} + y'\dfrac{d}{dx}\dfrac{\partial F}{\partial y'}$ なので、$y''\dfrac{\partial F}{\partial y'}$ が打ち消し合って

$$
\frac{d}{dx}\left(F - y'\frac{\partial F}{\partial y'}\right) = \frac{\partial F}{\partial x} - y'\left(\frac{d}{dx}\frac{\partial F}{\partial y'} - \frac{\partial F}{\partial y}\right)
$$

となるからです。右辺の1つ目は $F$ が $x$ を含まなければ 0、2つ目のかっこはオイラー・ラグランジュの方程式から 0 です。この式が本当に成り立つかを、SymPy で確かめます。$F$ の形は決めずに「$y$ と $y'$ の何かの関数」としておき、道に沿った $x$ での微分は、第2回の連鎖律 $\dfrac{d}{dt}f(\theta, \dot{\theta}) = \dfrac{\partial f}{\partial \theta}\dot{\theta} + \dfrac{\partial f}{\partial \dot{\theta}}\ddot{\theta}$ と同じ形で計算します。

```python
Y, Yp, Ypp = sp.symbols('Y Yp Ypp')    # y、y'、y'' を別々の変数として表す記号
F_gen = sp.Function('F')(Y, Yp)         # まだ形を決めていない F(y, y')（x を直接含まない）

def d_dx(expr):
    """道に沿って x で微分する（連鎖律）：d/dx = y' ∂/∂y + y'' ∂/∂y'"""
    return sp.diff(expr, Y) * Yp + sp.diff(expr, Yp) * Ypp

lhs = d_dx(F_gen - Yp * sp.diff(F_gen, Yp))
rhs = -Yp * (d_dx(sp.diff(F_gen, Yp)) - sp.diff(F_gen, Y))
print("左辺 =", sp.expand(lhs))
print("差 =", sp.simplify(lhs - rhs))
```

差は 0 で、式が正しいと分かります。左辺を展開すると、$y''\,\dfrac{\partial F}{\partial y'}$ の項が打ち消し合って消えていることも見えます。この性質は、第7回「対称性があると保存する量がある（ネーターの定理）」で、「時間を直接含まないラグランジアンでは、エネルギーが保存する」という形で再び出てきます。

時間の $F$ に当てはめます。$\dfrac{\partial F}{\partial y'} = \dfrac{y'}{\sqrt{1 + y'^2}\sqrt{2gy}}$ なので

$$
F - y'\frac{\partial F}{\partial y'} = \frac{(1 + y'^2) - y'^2}{\sqrt{1 + y'^2}\sqrt{2gy}} = \frac{1}{\sqrt{2gy\,(1 + y'^2)}} = (\text{一定})
$$

です。つまり、最速降下線では

$$
y\left(1 + y'^2\right) = (\text{一定})
$$

です。この一定の値を $2R$ と書き、サイクロイドがこの式を満たすかを SymPy で確かめます。サイクロイドは $\varphi$ を使って $x(\varphi)$、$y(\varphi)$ と書いてあるので、傾きは $y' = \dfrac{dy/d\varphi}{dx/d\varphi}$ で計算します。

```python
phi_s, R_s = sp.symbols('phi R', positive=True)
x_cyc = R_s * (phi_s - sp.sin(phi_s))
y_cyc = R_s * (1 - sp.cos(phi_s))
slope = sp.diff(y_cyc, phi_s) / sp.diff(x_cyc, phi_s)      # y' = (dy/dφ) / (dx/dφ)

print("y (1 + y'²) =", sp.simplify(y_cyc * (1 + slope**2)))

# SymPy に時間の F を渡して、ベルトラミの公式の左辺を作らせてもよい
g_s = sp.symbols('g', positive=True)
yp = yf.diff(xv)
F_time = sp.sqrt(1 + yp**2) / sp.sqrt(2 * g_s * yf)
beltrami = sp.simplify(F_time - yp * sp.diff(F_time, yp))
print("F − y' ∂F/∂y' =", beltrami)
```

どんな $\varphi$ でも $y(1 + y'^2) = 2R$ で一定になり、サイクロイドは最速降下線の条件を満たしています（逆に、$y(1 + y'^2) = 2R$ を解くとサイクロイドが出ることも示せますが、ここでは結果を使います）。

$y(1 + y'^2) = 2R$ からは、$y$ が $2R$ に達する所（サイクロイドの一番下）で $y' = 0$ になることも分かります。B が横に遠いと、サイクロイドはいったん B より下まで下ってから、上り返して B に着きます（例題1）。

### やってみよう

上のセルの最後に `print(sp.simplify(beltrami.subs(yp, slope).subs(yf, y_cyc)))` を足して動かしましょう。サイクロイドを入れると $F - y'\,\partial F/\partial y'$ がどんな式になりますか（$\varphi$ を含まない、一定の値になるはずです。SymPy は絶対値を残して表示することがありますが、$0 < \varphi < 2\pi$ では $\cos\varphi - 1 < 0$ です）。その値と $R$、$g$ の関係も見てください。

## 道を折れ線で近づけて、直接一番速い道を探す

オイラー・ラグランジュの方程式を使わずに、**コンピューターに直接、一番速い道を探させる** こともできます。

道を、横に等しい間隔で並べた $N + 1$ 個の点を結んだ **折れ線** で近づけます。両端の点は A と B に固定し、間の $N - 1$ 個の点の高さ $y_1, \dots, y_{N-1}$ を動かせる数にします。すると、かかる時間は「$N - 1$ 個の数の関数」になり、ふつうの関数の最小を探す問題になります。

1本の線分の上では、斜面と同じく加速度が一定なので、線分を通る時間は「長さ ÷ 平均の速さ」です。等加速度運動では、速さが時間とともに一定の割合で増える（上りの線分なら減る）ので、時間で平均した速さは、始めの速さと終わりの速さのちょうど真ん中、つまり両端の速さの平均になります（高校の物理の $x = \frac{1}{2}(v_0 + v)\,t$ です）。折れ線の角では、レールがなめらかに向きを変えて速さは変わらない、とみなします。すると、どの点でも速さはエネルギー保存から $v = \sqrt{2gy}$ なので、点 $i$ から点 $i+1$ までの線分（長さ $d_i$）の時間は

$$
\Delta t_i = \frac{2 d_i}{\sqrt{2g y_i} + \sqrt{2g y_{i+1}}}
$$

です。これを足した全体の時間を、`scipy.optimize.minimize`（関数と、変数の最初の値を渡すと、関数を小さくする変数を探す）で最小にします。高さが負（A より上）になると速さが計算できないので、`bounds` で高さを 0 以上に制限します（`method="L-BFGS-B"` は、このような範囲の制限を付けられる探し方の名前です）。

```python
def polyline_time(y_inner, x1, y1):
    """折れ線の高さ y_inner（両端を除く）から、静かに滑り降りる時間を計算する [s]"""
    y = np.concatenate([[0.0], y_inner, [y1]])
    x = np.linspace(0, x1, len(y))
    d = np.sqrt(np.diff(x)**2 + np.diff(y)**2)       # 各線分の長さ [m]
    v = np.sqrt(2 * g * np.maximum(y, 0))              # 各点の速さ [m/s]
    return np.sum(2 * d / (v[:-1] + v[1:]))

def fastest_polyline(N, x1, y1):
    """N 本の線分の折れ線で、一番速い道を探す"""
    y_start = np.linspace(0, y1, N + 1)[1:-1]         # 最初は直線から始める
    res = minimize(polyline_time, y_start, args=(x1, y1),
                   bounds=[(1e-9, None)] * (N - 1), method="L-BFGS-B")
    return np.concatenate([[0.0], res.x, [y1]]), res.fun

x1, y1 = 1.0, 1.0
R, phi1 = cycloid_through(x1, y1)
phis = np.linspace(0, phi1, 200)

plt.figure(figsize=(5.5, 5))
plt.plot(R * (phis - np.sin(phis)), R * (1 - np.cos(phis)), "k", lw=3, alpha=0.3, label="サイクロイド")
for N in [2, 4, 8, 32]:
    y_best, t_best = fastest_polyline(N, x1, y1)
    plt.plot(np.linspace(0, x1, N + 1), y_best, "o-", ms=3, label=f"折れ線 {N} 本：{t_best:.4f} s")
plt.gca().invert_yaxis()
plt.gca().set_aspect("equal")
plt.xlabel("横 x [m]")
plt.ylabel("下向き y [m]")
plt.title("一番速い折れ線は、本数を増やすとサイクロイドに近づく")
plt.legend(fontsize=9)
plt.grid(True)
plt.show()

print(f"サイクロイドの時間 = {phi1 * np.sqrt(R / g):.4f} s")
for N in [2, 4, 8, 16, 32, 64]:
    y_best, t_best = fastest_polyline(N, x1, y1)
    print(f"折れ線 {N:>2} 本：{t_best:.4f} s")
```

折れ線の本数を増やすほど、探し当てた道はサイクロイドに重なっていき、時間もサイクロイドの約 0.583 s に近づきます。本数が少ないうちは、出発直後の「ほぼ真下に落ちる」部分を表しきれないので、少し遅くなります。直線（折れ線1本）から探し始めたのに、方程式を解かずにサイクロイドが見つかった、というのが大事なところです。

この「関数を、たくさんの数で近づけて、ふつうの最小の問題にする」考え方は、物理だけでなく、機械学習で多数の数（重み）を少しずつ動かして誤差を小さくするのとも似ています。

### やってみよう

`fastest_polyline` の中の `y_start`（探し始める道）を、`np.full(N - 1, 0.5 * y1)`（間の点を全部 0.5 m の高さにした道）に変えて動かしましょう。探し始めの道を変えても、同じ道と時間にたどり着きますか。

## 実例：水に入る光と、浜辺のライフガード

「一番速い道」は、光でも出てきます。光は、空気中より水中のほうが遅く進みます。水の **屈折率**（真空中の光の速さが、その物の中での速さの何倍か）は、目に見える光で約 1.33 です（よく知られた値。色によって少し違います）。空気の屈折率は約 1.0003 なので、ここでは 1.00 とします。

浜辺で、ライフガードが海でおぼれている人を助けに行く場面を考えます。砂浜を走るほうが、泳ぐより速いとします。一直線に向かうと泳ぐ距離が長くなり、波打ち際まで真っすぐ走ってから泳ぐと走る距離が長くなります。一番早く着くのは、その間のどこかで水に入る道です。

光も同じです。17世紀にフェルマー（Pierre de Fermat）は、「**光は、かかる時間が一番短くなる道を通る**」という考え方から、光の屈折を説明しました（**フェルマーの原理**。正確には、変分法と同じく「近くの道と比べて時間が停留する道」で、多くの場合は時間が一番短い道です）。

空気中の点 P（水面から高さ 1 m）から、水中の点 Q（水面から深さ 1 m、横に 2 m 先）へ光が進むとします。水面を横切る点 $x$ を変えて、かかる時間を一番短くします。動かす数が1つだけなので、`scipy.optimize.minimize_scalar`（変数が1つの関数を、`bounds` の範囲の中で一番小さくする所を探す）を使います。

```python
c = const.c                 # 真空中の光の速さ [m/s]（scipy.constants）
n1, n2 = 1.00, 1.33         # 空気と水の屈折率（よく知られた値）
v1, v2 = c / n1, c / n2     # それぞれの中での光の速さ [m/s]

h1, h2, w = 1.0, 1.0, 2.0   # P の高さ、Q の深さ、横の距離 [m]

def light_time(x):
    """水面の点 x で折れる道を通る時間 [s]"""
    return np.sqrt(h1**2 + x**2) / v1 + np.sqrt(h2**2 + (w - x)**2) / v2

res = minimize_scalar(light_time, bounds=(0, w), method="bounded")
x_best = res.x
theta1 = np.arctan(x_best / h1)          # 入射角（水面に垂直な線からの角度）
theta2 = np.arctan((w - x_best) / h2)    # 屈折角

print(f"時間が一番短くなる点：x = {x_best:.4f} m、時間 = {res.fun * 1e9:.3f} ns")
print(f"まっすぐ進んだ場合（x = {w / 2} m）の時間 = {light_time(w / 2) * 1e9:.3f} ns")
print(f"入射角 θ1 = {np.degrees(theta1):.2f} 度、屈折角 θ2 = {np.degrees(theta2):.2f} 度")
print(f"n1 sin θ1 = {n1 * np.sin(theta1):.5f}")
print(f"n2 sin θ2 = {n2 * np.sin(theta2):.5f}")

xs = np.linspace(0, w, 300)
plt.figure(figsize=(7, 4))
plt.plot(xs, light_time(xs) * 1e9)
plt.axvline(x_best, color="gray", ls=":")
plt.xlabel("水面を横切る点 x [m]")
plt.ylabel("P から Q までの時間 [ns]")
plt.title("光が水面のどこで折れると一番速いか")
plt.grid(True)
plt.show()
```

時間が一番短くなる点で、$n_1\sin\theta_1$ と $n_2\sin\theta_2$ が5桁まで一致しました。これが高校の物理で習う **屈折の法則**（スネルの法則）$n_1\sin\theta_1 = n_2\sin\theta_2$ です。光は、遅い水の中の道を短くするために、水面で、水面に垂直な線に近づく向きへ折れ曲がります。時間は約 10.89 ns（ナノ秒、10 億分の 1 秒）で、P と Q を結ぶまっすぐな道（約 10.99 ns）との違いは 1% ほどですが、光はその「時間が一番短い」道を通ります。

手でも確かめられます。時間 $t(x) = \dfrac{\sqrt{h_1^2 + x^2}}{v_1} + \dfrac{\sqrt{h_2^2 + (w - x)^2}}{v_2}$ を $x$ で微分して 0 とおくと

$$
\frac{x}{v_1\sqrt{h_1^2 + x^2}} - \frac{w - x}{v_2\sqrt{h_2^2 + (w-x)^2}} = \frac{\sin\theta_1}{v_1} - \frac{\sin\theta_2}{v_2} = 0
$$

で、$v = c/n$ を入れると屈折の法則になります。

実は、ヨハン・ベルヌーイが最速降下線を解いたときに使ったのが、この考え方です。滑り降りる玉の速さ $v = \sqrt{2gy}$ は深さとともに増えるので、「深さごとに屈折率の違う、薄い層を重ねた物の中を進む光」と同じだと考え、どの層でも $\dfrac{\sin\theta}{v}$ が同じ（$\theta$ は真下の向きからの角度）として道を求めました。横に 1 進む間に下へ $y'$ 進むので、道に沿った長さは $\sqrt{1 + y'^2}$ で、$\sin\theta = \dfrac{1}{\sqrt{1 + y'^2}}$ です。すると、$\dfrac{\sin\theta}{v} = \dfrac{1}{\sqrt{2gy(1 + y'^2)}}$ で、前の節のベルトラミの公式から出した式とちょうど同じです（例題4で、層を重ねて道を描いてみます）。

## 例題

### 例題1

最速降下線の終点 B を、横に 2 m、下に 0.5 m（横に長い）に変えます。「直線・円弧・サイクロイドを比べる」の節の関数 `travel_time` と `cycloid_through` を使って、直線とサイクロイドの時間を比べましょう。さらにサイクロイドを描き、B より下まで下ってから上り返していることを確かめましょう。サイクロイドの一番下の深さ $2R$ はいくつですか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。媒介変数 φ で表したサイクロイド x = R(φ − sin φ)、y = R(1 − cos φ) を、φ を 0 から φ1 まで動かして matplotlib で描きたいです。y を下向きにとるには、どうすればよいですか。」

### 例題2

2つの同じ大きさの輪を、少し離して向かい合わせに置き、間に石けん膜を張ると、膜は表面積が一番小さくなる形になります。輪の中心を通る軸を $x$ 軸にし、膜の断面を $y(x)$（軸からの距離）で表すと、表面積は $\displaystyle 2\pi\int y\sqrt{1 + y'^2}\,dx$ です。$F = y\sqrt{1 + y'^2}$ のオイラー・ラグランジュの方程式を `euler_equations` で作り、$y = C\cosh(x/C)$（$C$ は正の定数）を代入すると 0 になることを SymPy で確かめましょう（$\cosh u = \dfrac{e^u + e^{-u}}{2}$ で、SymPy では `sp.cosh`）。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。SymPy の euler_equations で作った式の y(x) に、具体的な関数 C cosh(x/C) を代入して、微分も計算させるには、どうすればよいですか。」

### 例題3

「道を折れ線で近づけて」の節のやり方で、(0, 0) から (1, 1) までの **一番短い** 折れ線を探しましょう。間の点の高さを動かす数にして、折れ線の長さを `minimize` で最小にします。探し始める道は直線ではなく、たとえば `np.random.default_rng(0).uniform(0, 1, N - 1)`（でたらめな高さ）にしてください。$N = 10$ で、探し当てた点が直線 $y = x$ に並び、長さが $\sqrt{2}$ になるかを確かめましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。折れ線の点の y 座標の配列から、折れ線全体の長さを NumPy で計算したいです。np.diff をどう使えばよいですか。」

### 例題4

ヨハン・ベルヌーイのやり方で、最速降下線を描きましょう。深さ 0 から下へ、厚さ $\Delta y = 10^{-5}$ m（0.01 mm）の薄い層に分けます。$k$ 番目の層（真ん中の深さ $y_k$）では速さが $v_k = \sqrt{2gy_k}$ で、光の屈折と同じく $\dfrac{\sin\theta_k}{v_k} = K$（どの層でも同じ値）とします。$\theta_k$ は真下からの角度なので、その層を抜ける間に横へ $\Delta y\tan\theta_k$ だけ進みます。$K = 0.3\ \mathrm{s/m}$ として、層の下の面でも $\sin\theta < 1$ である間、層を下へたどって道を描き、$R = \dfrac{1}{4gK^2}$ のサイクロイドと重ねましょう（$\dfrac{1}{\sqrt{2gy(1 + y'^2)}} = K$ と $y(1 + y'^2) = 2R$ を比べると、この $R$ になります）。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。層を1枚ずつ下へたどりながら、横の位置を足していくループを書きたいです。sin θ が 1 を超えたら止めるには、どう書けばよいですか。」

## この回のポイント

- 道（関数）を入れると数（長さ、時間）が出る量を汎関数といい、その値が近くの道と比べて1次では変わらない（停留する）道を探すのが変分法。一番短い道は直線、一番速く滑り降りる道はサイクロイド
- 両端を止めて道を $\varepsilon\eta$ だけずらし、$\varepsilon$ で微分して部分積分すると、オイラー・ラグランジュの方程式 $\dfrac{d}{dx}\dfrac{\partial F}{\partial y'} = \dfrac{\partial F}{\partial y}$ が出る。これは第2回のラグランジュの方程式と同じ形で、その意味は第4回で学ぶ
- 道を折れ線で近づけると、変分法の問題はふつうの関数の最小の問題になり、`scipy.optimize.minimize` で直接解ける。光が屈折するのも「一番速い道」を通るからと説明できる（フェルマーの原理）

## 解答

### 例題1の解答

```python
x1, y1 = 2.0, 0.5
t_line = travel_time(lambda s: x1 * s, lambda s: y1 * s,
                     lambda s: x1 + 0 * s, lambda s: y1 + 0 * s, 0, 1)
R, phi1 = cycloid_through(x1, y1)
t_cyc = phi1 * np.sqrt(R / g)
print(f"直線       ：{t_line:.4f} s")
print(f"サイクロイド：{t_cyc:.4f} s（R = {R:.4f} m、φ1 = {phi1:.4f} rad）")
print(f"一番下の深さ 2R = {2 * R:.4f} m（B の深さは {y1} m）")

phis = np.linspace(0, phi1, 300)
plt.figure(figsize=(7, 3.5))
plt.plot(R * (phis - np.sin(phis)), R * (1 - np.cos(phis)), label="サイクロイド")
plt.plot([0, x1], [0, y1], label="直線")
plt.plot([x1], [y1], "ko")
plt.gca().invert_yaxis()
plt.gca().set_aspect("equal")
plt.xlabel("横 x [m]")
plt.ylabel("下向き y [m]")
plt.legend()
plt.grid(True)
plt.show()

x1, y1 = 1.0, 1.0      # 本文の値に戻しておく
R, phi1 = cycloid_through(x1, y1)
```

直線は約 1.32 s、サイクロイドは約 0.86 s で、時間は直線の 3 分の 2 ほどです。サイクロイドの角度 $\varphi_1$ は約 4.4 rad で、$\pi$（一番下）を超えています。一番下の深さ $2R$ は約 0.75 m で、B（0.5 m）より 25 cm ほど深く下ってから上り返します。上り返す分だけ遠回りですが、深く下って速さを稼ぐほうが得なのです。

### 例題2の解答

```python
C = sp.symbols('C', positive=True)
F_film = yf * sp.sqrt(1 + yf.diff(xv)**2)
eq_film = euler_equations(F_film, yf, xv)[0]
print("オイラー・ラグランジュの方程式：", sp.simplify(eq_film.lhs), "= 0")

catenary = C * sp.cosh(xv / C)
check = eq_film.lhs.subs(yf, catenary).doit()     # y(x) に C cosh(x/C) を入れ、微分を計算させる
print("C cosh(x/C) を代入すると：", sp.simplify(check))
```

代入すると 0 になり、$y = C\cosh(x/C)$ は方程式を満たします。この曲線は **懸垂線**（カテナリー。ひもや鎖の両端を持って垂らしたときの形）と同じ形です。`.subs` で $y(x)$ を具体的な関数に替えた後、`.doit()` で、式の中に残っている微分を実際に計算させています。

### 例題3の解答

```python
def polyline_length(y_inner):
    y = np.concatenate([[0.0], y_inner, [1.0]])
    x = np.linspace(0, 1, len(y))
    return np.sum(np.sqrt(np.diff(x)**2 + np.diff(y)**2))

N = 10
y_start = np.random.default_rng(0).uniform(0, 1, N - 1)
res = minimize(polyline_length, y_start)
x_inner = np.linspace(0, 1, N + 1)[1:-1]

print("探し始めの長さ =", round(polyline_length(y_start), 4), "m")
print("探し当てた長さ =", round(res.fun, 6), "m   √2 =", round(np.sqrt(2), 6))
print("点の高さ − x の最大のずれ =", f"{np.max(np.abs(res.x - x_inner)):.1e}", "m")

plt.figure(figsize=(5, 5))
plt.plot(np.linspace(0, 1, N + 1), np.concatenate([[0], y_start, [1]]), "o--", label="探し始め")
plt.plot(np.linspace(0, 1, N + 1), np.concatenate([[0], res.x, [1]]), "o-", label="探し当てた折れ線")
plt.xlabel("x [m]")
plt.ylabel("y [m]")
plt.gca().set_aspect("equal")
plt.legend()
plt.grid(True)
plt.show()
```

でたらめな折れ線から始めても、点は直線 $y = x$ の上に並び、長さは $\sqrt{2} \approx 1.414214$ m になります（ずれは、`minimize` が止まるときの精度くらいの小さな値です）。

### 例題4の解答

```python
K = 0.3                         # sin θ / v の値 [s/m]
dy = 1e-5                       # 層の厚さ [m]
xs_ray, ys_ray = [0.0], [0.0]
y_mid = dy / 2
while K * np.sqrt(2 * g * (y_mid + dy / 2)) < 1:   # 層の下の面でも sin θ < 1 の間
    sin_th = K * np.sqrt(2 * g * y_mid)             # この層での sin θ
    tan_th = sin_th / np.sqrt(1 - sin_th**2)
    xs_ray.append(xs_ray[-1] + dy * tan_th)
    ys_ray.append(ys_ray[-1] + dy)
    y_mid += dy

R_K = 1 / (4 * g * K**2)
phis = np.linspace(0, np.pi, 200)
plt.figure(figsize=(7, 4))
plt.plot(R_K * (phis - np.sin(phis)), R_K * (1 - np.cos(phis)), "k", lw=4, alpha=0.3, label=f"サイクロイド R = {R_K:.3f} m")
plt.plot(xs_ray, ys_ray, label="層をたどった道")
plt.gca().invert_yaxis()
plt.gca().set_aspect("equal")
plt.xlabel("横 x [m]")
plt.ylabel("下向き y [m]")
plt.legend()
plt.grid(True)
plt.show()
print(f"層をたどった道の一番下：横 {xs_ray[-1]:.3f} m、深さ {ys_ray[-1]:.3f} m")
print(f"サイクロイドの一番下：横 πR = {np.pi * R_K:.3f} m、深さ 2R = {2 * R_K:.3f} m")
```

層をたどった道は、半径 $R = 1/(4gK^2) \approx 0.283$ m のサイクロイドの、出発から一番下までの半分に重なります。一番下の横の位置は 0.885 m で、サイクロイドの $\pi R \approx 0.890$ m より 0.5% ほど短くなります。ずれのほとんどは、ループの止め方から来ます。ループは、次の層の下の面が深さ $2R$ を越えると止まるので、$2R$ のすぐ上の、1層より薄い部分（このコードでは約 0.009 mm）をたどらずに残します。一番下の近くでは道がほぼ真横を向いて $\tan\theta$ がとても大きいので、深さではわずか 0.009 mm でも、横には約 4.5 mm 進む分にあたり、これで 0.005 m のずれがほぼ説明できます（`sin θ` を層の真ん中で判定すると、一番下の層で $\tan\theta$ が何百にもなって大きくずれるので、層の下の面で判定しています）。`dy` を 10 分の 1 の `1e-6` にすると、ずれは 0.05% ほどに減るのを確かめてみてください（残る部分の厚さは、$2R$ と層の区切りの位置関係で変わるので、ずれは `dy` にきれいに比例はしません）。$\sin\theta$ が 1 になる深さ（道が真横を向く所）が、サイクロイドの一番下 $2R$ です。そこから先は、光が上へ「反射」するように道が上り返しますが、このコードでは一番下で止めています。ヨハン・ベルヌーイは、このように光の屈折の考え方を借りて、最速降下線がサイクロイドになることを示しました。

次の回：第4回「最小作用の原理とラグランジアン」
