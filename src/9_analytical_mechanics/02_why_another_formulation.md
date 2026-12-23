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

# 教材9「解析力学」第2回　なぜ運動を別の書き方で表すのか（数学：偏微分を急ぎ足で）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/9_analytical_mechanics/02_why_another_formulation.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

**この回でできるようになること**

- 振り子や斜面のように動ける道が決まっている運動を、力（ベクトル）で解くと、張力のような分からない力が出てきて手間がかかることを、SymPy で式を追って説明できる
- 運動エネルギーと位置エネルギー（向きの無い1つの数）から運動方程式を出すと、その分からない力が最初から出てこないことを、振り子と器の中を滑る氷で確かめられる
- そのための数学として、偏微分（位置 $x$ と速度 $\dot{x}$ を別々の変数とみなす偏微分を含む）・全微分・連鎖律を、SymPy で計算して確かめられる

**先に済ませておく回**：第1回「この教材での AI の使い方」（教材2「力学」第1部の運動方程式とエネルギーの保存を知っていると読みやすい。偏微分をゆっくり学びたい人は、教材1 第14回「変数が2つ以上の関数と偏微分」）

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
from scipy.integrate import solve_ivp

g = const.g  # 標準の重力加速度 9.80665 m/s^2（scipy.constants の値）
```

第1回と同じく、この教材では **運動エネルギーを $T$、位置エネルギーを $V$、振り子の長さを $\ell$** と書きます（教材2 の $K$、$U$、$L$ から替えています）。

## 力で考えると、どこが面倒か：斜面

教材2「力学」では、物に働く力を全部書き出し、運動方程式 $m\vec{a} = \vec{F}$ を立てて解きました。力は **ベクトル**（向きと大きさを持つ量）なので、成分ごとに式を立てます。

なめらかな（摩擦の無い）斜面を、質量 $m$ の箱が滑り下りる場面を考えます。斜面の傾きは $\alpha$ です。箱に働く力は2つです。

- 重力 $m g$（真下向き）
- 斜面が箱を押す力 $N$（垂直抗力。斜面に垂直な向き）

ここで困るのは、**$N$ の大きさが前もって分からない** ことです。$N$ は「箱が斜面にめり込まず、浮きもしない」ようにちょうど働く力で、その大きさは運動を解いて初めて決まります。このように、物の動ける道を決めている力（垂直抗力、ひもの張力など）を **拘束力** といいます。

斜面に沿った向きと垂直な向きに軸をとれば、すぐ解けます。でも、ふつうの横 $x$・縦 $y$ の軸のままだと、$N$ が両方の成分に入ってきます。斜面を右下に下りるとして、

$$
m\ddot{x} = N\sin\alpha, \qquad m\ddot{y} = N\cos\alpha - m g
$$

です（$\ddot{x}$ は $x$ を時間で2回微分したもの、つまり加速度の $x$ 成分）。分からないものは $\ddot{x}$、$\ddot{y}$、$N$ の3つなのに、式は2つです。足りない1つは、「箱は斜面の上にいる」という条件 $y = -x\tan\alpha$（ここから $\ddot{y} = -\ddot{x}\tan\alpha$）です。3つの式を SymPy で連立させて解きます。

```python
m_s, g_s, alpha = sp.symbols('m g alpha', positive=True)
ax_s, ay_s, N_s = sp.symbols('a_x a_y N')

eqs = [
    sp.Eq(m_s * ax_s, N_s * sp.sin(alpha)),               # 横の運動方程式
    sp.Eq(m_s * ay_s, N_s * sp.cos(alpha) - m_s * g_s),   # 縦の運動方程式
    sp.Eq(ay_s, -ax_s * sp.tan(alpha)),                   # 斜面の上にいる条件
]
sol_slope = sp.solve(eqs, [ax_s, ay_s, N_s], dict=True)[0]
N_expr = sp.simplify(sol_slope[N_s])
a_along = sp.simplify(sp.sqrt(sol_slope[ax_s]**2 + sol_slope[ay_s]**2))
print("垂直抗力 N =", N_expr)
print("斜面に沿った加速度の大きさ =", a_along)

# 数で：傾き 30 度、質量 1 kg
vals = {m_s: 1.0, g_s: g, alpha: sp.pi / 6}
print(f"α = 30 度、m = 1 kg のとき：N = {float(N_expr.subs(vals)):.2f} N、加速度 = {float(a_along.subs(vals)):.2f} m/s^2")
```

垂直抗力は $N = mg\cos\alpha$、斜面に沿った加速度は $g\sin\alpha$ です（SymPy は絶対値を付けて表示しますが、$0 < \alpha < 90°$ では $\sin\alpha$ は正です）。30 度の斜面なら加速度は約 4.9 m/s² で、自由落下の半分です。

答えは高校の物理で知っているものですが、知りたいのは **加速度だけ** なのに、$N$ も一緒に解かなければなりませんでした。斜面ならまだ楽ですが、道が曲がっていると、垂直抗力の向きが場所ごとに変わり、もっと面倒になります。

### やってみよう

`vals` の `sp.pi / 6`（30 度）を `sp.pi / 3`（60 度）や `sp.pi / 2`（90 度）に変えて動かしましょう。90 度（垂直な壁）では $N$ と加速度がいくつになりますか。それは常識（壁にそって自由落下する）に合っていますか。

## 力で考えると、どこが面倒か：振り子の張力

第1回の振り子を、力から考え直します。支点を原点にして、横に $x$、上に $y$ をとります。長さ $\ell$ のひもが真下から $\theta$ 傾いているとき、おもりの位置は

$$
x = \ell\sin\theta, \qquad y = -\ell\cos\theta
$$

です。おもりに働く力は、重力 $mg$（下向き）と、ひもが引く力（張力）です。張力の大きさを $S$ と書きます（運動エネルギーの $T$ と区別するため、この回では $S$ にします）。張力はおもりから支点に向かう向き $(-\sin\theta,\ \cos\theta)$ に働くので、運動方程式は

$$
m\ddot{x} = -S\sin\theta, \qquad m\ddot{y} = S\cos\theta - mg
$$

です。$S$ も、斜面の $N$ と同じく前もって分からない拘束力で、しかも振り子が揺れる間ずっと変わります。分からないのは $\theta$ の動きと $S$ です。$x$ と $y$ を $\theta$ で書いて、$\ddot{\theta}$ と $S$ について解きます。SymPy で $\theta$ を時間の関数として作り、微分を任せます。

```python
t = sp.symbols('t')
l_s = sp.symbols('ell', positive=True)
S_s = sp.symbols('S')
theta = sp.Function('theta')(t)

x_bob = l_s * sp.sin(theta)
y_bob = -l_s * sp.cos(theta)

# 運動方程式（力から）：m x'' = -S sinθ、m y'' = S cosθ - m g
eq_x = sp.Eq(m_s * x_bob.diff(t, 2), -S_s * sp.sin(theta))
eq_y = sp.Eq(m_s * y_bob.diff(t, 2), S_s * sp.cos(theta) - m_s * g_s)

theta_ddot = theta.diff(t, 2)
sol_pend = sp.solve([eq_x, eq_y], [theta_ddot, S_s], dict=True)[0]
print("θ'' =", sp.simplify(sol_pend[theta_ddot]))
print("S   =", sp.simplify(sol_pend[S_s]))
```

運動方程式は第1回と同じ $\ddot{\theta} = -(g/\ell)\sin\theta$ です。その代わり、張力 $S = m\ell\dot{\theta}^2 + mg\cos\theta$ も一緒に出てきました（SymPy は $\dot{\theta}$ を `Derivative(theta(t), t)` と書きます）。張力がどれくらい変わるかを、60 度から静かに放した振り子で見ます。

```python
mass = 0.2      # おもりの質量 [kg]
length = 1.0    # ひもの長さ ℓ [m]

def pendulum_rhs(t, y):
    """y = [θ, θ']。振り子の運動方程式 θ'' = -(g/ℓ) sin θ。"""
    return [y[1], -(g / length) * np.sin(y[0])]

theta0 = np.radians(60)
t_eval = np.linspace(0, 4, 801)
sol = solve_ivp(pendulum_rhs, [0, 4], [theta0, 0.0], t_eval=t_eval, rtol=1e-9, atol=1e-12)
th, om = sol.y
tension = mass * length * om**2 + mass * g * np.cos(th)   # S = m ℓ θ'² + m g cos θ [N]

fig, axes = plt.subplots(2, 1, figsize=(8, 5.5), sharex=True)
axes[0].plot(sol.t, np.degrees(th))
axes[0].set_ylabel("振れ角 θ [度]")
axes[1].plot(sol.t, tension / (mass * g))
axes[1].set_ylabel("張力 S ÷ mg")
axes[1].set_xlabel("時間 t [s]")
axes[0].set_title("60 度から放した振り子：張力は揺れる間ずっと変わる")
plt.tight_layout()
plt.show()

print(f"張力の最小 = {tension.min() / (mass * g):.2f} mg、最大 = {tension.max() / (mass * g):.2f} mg")
```

張力は、端で止まる瞬間に重力の 0.5 倍、一番下を通る瞬間に 2 倍と、1回の揺れの間に 4 倍も変わります。一番下で重力より強く引くのは、おもりが円を回っていて、中心（支点）向きの力が要るからです（教材2 の円運動の話です）。

力で考えるやり方は間違いではなく、張力を知りたいとき（ひもが切れないかを調べるときなど）には、むしろこちらが必要です。けれども、**揺れ方だけを知りたいとき** にも、毎回 $S$ を連れて歩かなければなりません。おもりが2つになると（第6回「2つつないだ振り子（二重振り子とカオス）」）、張力も2つになり、手で消すのはかなり大変になります。

### やってみよう

`theta0` を `np.radians(60)` から `np.radians(90)`（真横から放す）に変えて動かしましょう。一番下での張力は重力の何倍になりますか。下の「エネルギーで考える」節を読んだ後で、その値が $mg(3 - 2\cos\theta_0)$ に合うかも確かめてみてください。確かめたら `np.radians(60)` に戻しておきましょう（この後の節でも、60 度から放した結果を使います）。

## 力で考えると、どこが面倒か：座標を替えたとき

もう1つの面倒は、座標です。円や回転に関わる運動は、横と縦の $(x, y)$ より、中心からの距離 $r$ と角度 $\varphi$ で書く **極座標** のほうが自然です（$x = r\cos\varphi$、$y = r\sin\varphi$）。ところが、運動方程式 $m\vec{a} = \vec{F}$ を極座標で書くと、加速度が複雑な形になります。SymPy で、加速度の「中心から外向きの成分」を計算してみます。

```python
r = sp.Function('r')(t)
phi = sp.Function('phi')(t)

x_pol = r * sp.cos(phi)
y_pol = r * sp.sin(phi)

# 加速度 (x'', y'') を、中心から外向きの単位ベクトル (cos φ, sin φ) の向きに分ける
a_radial = sp.simplify(x_pol.diff(t, 2) * sp.cos(phi) + y_pol.diff(t, 2) * sp.sin(phi))
print("加速度の外向き成分 =", a_radial)

# 速さの2乗 x'² + y'²
v2 = sp.simplify(x_pol.diff(t)**2 + y_pol.diff(t)**2)
print("速さの2乗          =", v2)
```

加速度の外向きの成分は $\ddot{r} - r\dot{\varphi}^2$ で、ただの $\ddot{r}$ ではありません。$-r\dot{\varphi}^2$ は、円運動の向心加速度にあたる項です。こうした「余分な項」を覚えておかないと、極座標で運動方程式を正しく立てられません。

一方、速さの2乗は $\dot{r}^2 + r^2\dot{\varphi}^2$ で、ずっと簡単です。運動エネルギー $T = \frac{1}{2}mv^2$ は速さの2乗だけで決まるので、極座標でも

$$
T = \frac{1}{2}m\left(\dot{r}^2 + r^2\dot{\varphi}^2\right)
$$

とすぐ書けます。加速度（2回の微分）より、速さ（1回の微分）のほうが座標を替えたときに楽なのです。

### やってみよう

上のセルに、加速度の「角度の向きの成分」（単位ベクトル $(-\sin\varphi,\ \cos\varphi)$ の向き）を計算する行を足しましょう。`x_pol.diff(t, 2) * (-sp.sin(phi)) + y_pol.diff(t, 2) * sp.cos(phi)` を `sp.simplify` すると、どんな形になりますか。こちらにも余分な項（$2\dot{r}\dot{\varphi}$ を含む項）が出てくるはずです。

## エネルギーで考える：分からない力が出てこない

ここまでの3つの例で、力で考えるやり方の面倒は2つでした。

- 拘束力（垂直抗力、張力）が、前もって分からないまま式に入ってくる
- 力も加速度もベクトルなので、座標を替えると成分の書き換えが面倒

**エネルギー** で考えると、この2つがどちらも軽くなります。

1つ目について。振り子の張力は、おもりの動く向き（円の接線の向き）といつも垂直です。力が動く向きと垂直なら、その力は **仕事をしません**（教材2 の仕事の話です。仕事は「力 × 動いた向きの成分」で、垂直なら 0）。仕事をしない力は、エネルギーの式に出てきません。SymPy で、張力がする仕事の割合（仕事率 = 力と速度の内積）が 0 であることを確かめます。

```python
# 張力の向き（おもりから支点へ）と、おもりの速度
tension_dir = sp.Matrix([-sp.sin(theta), sp.cos(theta)])
velocity = sp.Matrix([x_bob.diff(t), y_bob.diff(t)])
print("張力の向き・速度 =", sp.simplify(tension_dir.dot(velocity)))
```

内積は 0 です。張力がいくら変わっても、おもりのエネルギーを増やしも減らしもしません。斜面の垂直抗力も同じで、箱は斜面に沿って動くので、斜面に垂直な $N$ は仕事をしません。

2つ目について。エネルギーは向きを持たない1つの数（**スカラー**）です。前の節で見たように、運動エネルギーは極座標でも $\frac{1}{2}m(\dot{r}^2 + r^2\dot{\varphi}^2)$ と1つの式で書け、成分を分ける手間がありません。

では、エネルギーから運動方程式は出るのでしょうか。振り子で試します。振り子のエネルギーは、運動エネルギーと位置エネルギー（一番下を 0）の和で

$$
E = \frac{1}{2}m\ell^2\dot{\theta}^2 + mg\ell(1 - \cos\theta)
$$

です。摩擦が無ければ $E$ は時間がたっても変わらないので、$\dfrac{dE}{dt} = 0$ です。この時間微分を計算すると（$\theta$ も $\dot{\theta}$ も時間とともに変わるので、合成関数の微分を使います。この回の後半で「連鎖律」として整理します）

$$
\frac{dE}{dt} = m\ell^2\dot{\theta}\,\ddot{\theta} + mg\ell\sin\theta\,\dot{\theta} = m\ell\dot{\theta}\left(\ell\ddot{\theta} + g\sin\theta\right) = 0
$$

となります。おもりが動いている間（$\dot{\theta} \neq 0$）は、かっこの中が 0 でなければならないので、

$$
\ddot{\theta} = -\frac{g}{\ell}\sin\theta
$$

です（端で止まる瞬間だけは $\dot{\theta} = 0$ で割れませんが、運動方程式はその前後で成り立つ式なので、その瞬間も同じ式が成り立つとします）。**張力 $S$ は一度も出てこないまま、運動方程式が出ました**。SymPy でも確かめます。

```python
E_pend = sp.Rational(1, 2) * m_s * l_s**2 * theta.diff(t)**2 + m_s * g_s * l_s * (1 - sp.cos(theta))
dE_dt = sp.diff(E_pend, t)     # SymPy は θ と θ' が時間で変わることを知っている
print("dE/dt =", sp.factor(dE_dt))
print("dE/dt = 0 から θ'' =", sp.solve(sp.Eq(dE_dt, 0), theta.diff(t, 2))[0])
```

力で解いたときと同じ式です。

ただし、このやり方には限りがあります。エネルギーの保存は **式が1つ** です。振り子のように、角度 $\theta$ 1つで位置が決まる運動なら、それで足ります。でも、二重振り子のように、位置を決めるのに角度が2つ要る運動では、分からない関数が2つで式が1つなので、エネルギーの保存だけでは運動方程式が出ません。

そこで解析力学では、エネルギーの保存を1本の式として使う代わりに、$T$ と $V$ から作った **ラグランジアン** $L = T - V$ という量を使い、変数ごとに1本ずつ運動方程式を出します。その出し方（ラグランジュの方程式）は、第1回で結果だけ使ったように

$$
\frac{d}{dt}\left(\frac{\partial L}{\partial \dot{\theta}}\right) = \frac{\partial L}{\partial \theta}
$$

で、角度が2つあれば、$\theta_1$ と $\theta_2$ のそれぞれについてこの式を書きます。なぜこの式なのかは、第3回「一番短い道・一番速い道を探す（変分法）」と第4回「最小作用の原理とラグランジアン」で学びます。この回では、その準備として、この式に出てくる **偏微分 $\partial$** と、時間で微分する **連鎖律** を急ぎ足で身につけます。

### やってみよう

上の SymPy のセルで、`E_pend` の位置エネルギーの部分 `(1 - sp.cos(theta))` を `(-sp.cos(theta))` に変えて（位置エネルギーの 0 を支点の高さにする）動かしましょう。出てくる運動方程式は変わりますか。

## 偏微分：ほかの変数を止めて、1つだけ動かす

変数が2つ以上ある関数 $f(x, y)$ で、**$y$ を定数とみなして、$x$ だけで微分する** ことを、$x$ についての **偏微分** といい、$\dfrac{\partial f}{\partial x}$ と書きます。

$$
\frac{\partial f}{\partial x} = \lim_{\Delta x \to 0} \frac{f(x + \Delta x,\ y) - f(x,\ y)}{\Delta x}
$$

$d$ の代わりに丸い $\partial$（ラウンド・ディー）を使うのは、「ほかの変数もあるが、止めている」という印です。計算は、ほかの変数をただの数だと思って、いつもの微分の規則を使うだけです。たとえば $f(x, y) = x^2 y + 3y$ なら

$$
\frac{\partial f}{\partial x} = 2xy, \qquad \frac{\partial f}{\partial y} = x^2 + 3
$$

です。ここでは急ぎ足なので、地図の等高線などを使ったていねいな説明は、教材1 第14回「変数が2つ以上の関数と偏微分」を見てください。

物理で一番よく使う偏微分の例は、**位置エネルギーから力を出す** ことです。重力やばねの力のように、位置エネルギー $V(x, y)$ が決められる力（**保存力**）では、力の成分は

$$
F_x = -\frac{\partial V}{\partial x}, \qquad F_y = -\frac{\partial V}{\partial y}
$$

です（1つの変数のときの $F = -dV/dx$ を、成分ごとにしたものです）。壁に沿った縦の平面（横が $x$、上向きが $y$）の中で、原点にばね（ばね定数 $k$、自然の長さは 0 とみなす）でつながれた質量 $m$ の玉を考えます。位置エネルギーを $V = \frac{1}{2}k(x^2 + y^2) + mgy$ とします（ばねの位置エネルギー + 重力の位置エネルギー）。SymPy で偏微分します。

```python
x, y = sp.symbols('x y')
k_s = sp.symbols('k', positive=True)

V_xy = sp.Rational(1, 2) * k_s * (x**2 + y**2) + m_s * g_s * y
Fx = -sp.diff(V_xy, x)    # y を止めて x で微分
Fy = -sp.diff(V_xy, y)    # x を止めて y で微分
print("F_x =", Fx)
print("F_y =", Fy)
```

$F_x = -kx$（ばねが原点へ引き戻す力）、$F_y = -ky - mg$（ばねの力と重力）で、教材2 で力として書いたものと同じです。**1つの数 $V$ を偏微分するだけで、向きを持った力の成分が全部出てくる** ところに注目してください。エネルギーには、力の情報がちゃんと入っています。

偏微分は、数値でも求められます。$y$ を止めて $x$ だけを少し前後に動かし、差をとります（中心差分）。

```python
k_val, m_val = 50.0, 0.2           # ばね定数 [N/m]、質量 [kg]
V_num = sp.lambdify((x, y), V_xy.subs({k_s: k_val, m_s: m_val, g_s: g}))   # SymPy の式を数値の関数にする

x0, y0 = 0.10, 0.05    # 玉の位置 [m]
h = 1e-6               # 少し動かす幅 [m]
Fx_num = -(V_num(x0 + h, y0) - V_num(x0 - h, y0)) / (2 * h)   # y は止めたまま
Fy_num = -(V_num(x0, y0 + h) - V_num(x0, y0 - h)) / (2 * h)   # x は止めたまま
print(f"数値：F_x = {Fx_num:.4f} N、F_y = {Fy_num:.4f} N")
print(f"式  ：F_x = {-k_val * x0:.4f} N、F_y = {-k_val * y0 - m_val * g:.4f} N")
```

`sp.lambdify` は、SymPy の式を、数を入れられる Python の関数に変える命令です。数値と式が合っています。ばねを 10 cm 横に伸ばすと 5 N（約 0.5 kg の物の重さ）で引き戻されます。

### やってみよう

`V_xy` に、もう1つ項 `+ sp.Rational(1, 4) * k_s * x**4` を足して（強く伸ばすと硬くなるばね。単位をそろえるため、$x^4$ の項には $1\ \mathrm{m^{-2}}$ の係数が掛かっているとみなします）動かしましょう。$F_x$ はどう変わり、$F_y$ は変わりますか。$F_y$ が変わらない理由を、偏微分の意味（$x$ を止めて $y$ で微分する）から説明してみてください。確かめたら元に戻しておきましょう。

## 位置と速度を、別々の変数とみなす（$\partial/\partial\dot{x}$）

解析力学で一番戸惑うのが、**速度 $\dot{x}$ で偏微分する** ことです。ラグランジュの方程式には $\dfrac{\partial L}{\partial \dot{\theta}}$ がありました。$\dot{\theta}$ は $\theta$ の時間微分なのに、それで微分するとはどういうことでしょうか。

考え方はこうです。ある瞬間の **位置と速度は、別々に決められます**。同じ場所から、ボールを速く投げても、遅く投げても、止めたまま放してもよいからです。そこで、運動エネルギーや位置エネルギーを「位置 $x$ と速度 $\dot{x}$ という、2つの別々の変数の関数」とみなします。すると、

- $\dfrac{\partial}{\partial \dot{x}}$ は、$x$ を止めて、$\dot{x}$ だけで微分する
- $\dfrac{\partial}{\partial x}$ は、$\dot{x}$ を止めて、$x$ だけで微分する

という、ふつうの偏微分になります。$\dot{x}$ は「$v$ という名前の変数」だと思えばよいのです。ばねにつながれたおもりなら、$T = \frac{1}{2}m\dot{x}^2$、$V = \frac{1}{2}kx^2$ で、

$$
\frac{\partial T}{\partial \dot{x}} = m\dot{x}, \quad \frac{\partial T}{\partial x} = 0, \quad \frac{\partial V}{\partial \dot{x}} = 0, \quad \frac{\partial V}{\partial x} = kx
$$

です。$\dfrac{\partial T}{\partial \dot{x}} = m\dot{x}$ は **運動量** です。速度で偏微分すると運動量が出てくる、というのは解析力学で何度も使う大事な関係です（第8回「ハミルトニアンとハミルトンの方程式」で、運動量が主役になります）。

極座標の運動エネルギー $T = \frac{1}{2}m(\dot{r}^2 + r^2\dot{\varphi}^2)$ では、少し面白いことが起こります。SymPy では、$r$、$\dot{r}$、$\varphi$、$\dot{\varphi}$ を4つのふつうの記号として作れば、そのまま偏微分できます。

```python
r_, rdot, phi_, phidot = sp.symbols('r rdot phi phidot')

T_polar = sp.Rational(1, 2) * m_s * (rdot**2 + r_**2 * phidot**2)
print("∂T/∂ṙ =", sp.diff(T_polar, rdot))
print("∂T/∂r =", sp.diff(T_polar, r_))
print("∂T/∂φ̇ =", sp.diff(T_polar, phidot))
print("∂T/∂φ =", sp.diff(T_polar, phi_))
```

- $\partial T/\partial \dot{r} = m\dot{r}$：外向きの運動量
- $\partial T/\partial r = m r\dot{\varphi}^2$：運動エネルギーが **位置 $r$ にもよる** ので 0 になりません。これは、前の節の加速度に出てきた余分な項 $-r\dot{\varphi}^2$ と同じ形です。ラグランジュの方程式では、この項から極座標の余分な項が自動で出てきます（第4回「最小作用の原理とラグランジアン」で確かめます）
- $\partial T/\partial \dot{\varphi} = m r^2\dot{\varphi}$：回転の勢い（角運動量）
- $\partial T/\partial \varphi = 0$：運動エネルギーは角度 $\varphi$ によらない

最後の「$\varphi$ によらない」は、「どの向きを向いても同じ」という対称性で、それと角運動量の保存が結びついていることを、第7回「対称性があると保存する量がある（ネーターの定理）」で学びます。

第1回のように、$\theta$ を時間の関数として作り、その微分 $\dot{\theta}$ で偏微分することもできます。振り子の運動エネルギーで確かめます。

```python
theta_dot = theta.diff(t)
T_pend = sp.Rational(1, 2) * m_s * l_s**2 * theta_dot**2
V_pend = m_s * g_s * l_s * (1 - sp.cos(theta))

print("∂T/∂θ' =", sp.diff(T_pend, theta_dot))
print("∂T/∂θ  =", sp.diff(T_pend, theta))
print("∂V/∂θ' =", sp.diff(V_pend, theta_dot))
print("∂V/∂θ  =", sp.diff(V_pend, theta))
```

$\partial T/\partial \dot{\theta} = m\ell^2\dot{\theta}$、$\partial V/\partial\theta = mg\ell\sin\theta$ で、ほかの2つは 0 です。ここで「偏微分のときは $\theta$ と $\dot{\theta}$ を別々の変数とみなす」のと、「実際の運動では $\dot{\theta}$ は $\theta(t)$ の時間微分で決まっている」のとは、矛盾しません。偏微分は「関数の形」についての計算で、実際の運動を入れるのはその後です。その「後」で使うのが、次の全微分と連鎖律です。

### やってみよう

第1回の振り子のラグランジアン $L = T - V$ を、上のセルの `T_pend - V_pend` で作り、$\partial L/\partial \dot{\theta}$ と $\partial L/\partial \theta$ を計算しましょう。第1回で AI が答えた $m\ell^2\dot{\theta}$ と $-mg\ell\sin\theta$ になりますか。

## 全微分：変数がみな同時に少し変わったとき

$f(x, y)$ で、$x$ が $dx$、$y$ が $dy$ だけ同時に少し変わると、$f$ はどれだけ変わるでしょうか。$x$ の変化による分と、$y$ の変化による分を足して、

$$
df \approx \frac{\partial f}{\partial x}\,dx + \frac{\partial f}{\partial y}\,dy
$$

と近似できます。これを **全微分** といいます。「$x$ 向きの傾き × $x$ の変化」+「$y$ 向きの傾き × $y$ の変化」です。$dx$、$dy$ が小さいほどよく合う近似で、誤差は $dx^2$、$dx\,dy$、$dy^2$ くらいの大きさです。

ばねにつながれたおもりのエネルギー $E(x, \dot{x}) = \frac{1}{2}m\dot{x}^2 + \frac{1}{2}kx^2$ で確かめます。位置 $x$ と速度 $\dot{x}$ を別々の変数とみなしています（前の節の考え方）。

```python
m_spring, k_spring = 0.5, 200.0     # 質量 [kg]、ばね定数 [N/m]

def energy_spring(x, v):
    """ばねにつながれたおもりのエネルギー E = (1/2) m v² + (1/2) k x² [J]"""
    return 0.5 * m_spring * v**2 + 0.5 * k_spring * x**2

x0, v0 = 0.05, 0.30      # 位置 [m]、速度 [m/s]
dx, dv = 0.001, 0.01     # 位置と速度の小さな変化

dE_dx = k_spring * x0    # ∂E/∂x = k x  [J/m = N]
dE_dv = m_spring * v0    # ∂E/∂ẋ = m ẋ  [J/(m/s) = kg·m/s]
dE_total = dE_dx * dx + dE_dv * dv
dE_true = energy_spring(x0 + dx, v0 + dv) - energy_spring(x0, v0)
print(f"位置の変化による分 ∂E/∂x·dx = {dE_dx * dx:.5f} J")
print(f"速度の変化による分 ∂E/∂ẋ·dẋ = {dE_dv * dv:.5f} J")
print(f"全微分で見積もった変化       = {dE_total:.5f} J")
print(f"本当の変化                   = {dE_true:.5f} J")
```

全微分の見積もり 0.0115 J に対して、本当の変化は約 0.0116 J で、1% ほどの違いです。単位も見ておきます。$\partial E/\partial x$ の単位は J/m = N（力）、$\partial E/\partial \dot{x}$ の単位は J/(m/s) = kg·m/s（運動量）で、どちらも変数の変化を掛けると J になります。

### やってみよう

`dx` と `dv` を両方 10 分の 1 にして動かし、全微分と本当の変化の差が何分の 1 になるかを見ましょう。誤差が変化の2乗くらいなら、約 100 分の 1 になるはずです。

## 連鎖律：運動に沿って時間で微分する

全微分の両辺を、かかった時間 $dt$ で割り、$dt \to 0$ とすると、変数 $x(t)$、$y(t)$ が時間とともに変わるときの $f$ の変わる速さが出ます。

$$
\frac{df}{dt} = \frac{\partial f}{\partial x}\frac{dx}{dt} + \frac{\partial f}{\partial y}\frac{dy}{dt}
$$

これを（変数が2つ以上のときの）**連鎖律** といいます。1変数のときの合成関数の微分 $\dfrac{d}{dt}f(x(t)) = f'(x)\,\dot{x}$ を、変数ごとに足したものです。

左辺の $\dfrac{d}{dt}$ は、偏微分ではなく、ふつうの微分です。「実際の運動 $x(t)$、$y(t)$ に沿って、時間を進めたときの変わる速さ」で、全部の変数が同時に変わります。偏微分 $\partial$（1つだけ動かす）と、ふつうの微分 $d$（みな動く）の違いが、ここではっきりします。

解析力学で使うのは、$f$ が位置 $\theta$ と速度 $\dot{\theta}$ の関数のときです。$\theta$ の変わる速さは $\dot{\theta}$、$\dot{\theta}$ の変わる速さは $\ddot{\theta}$ なので

$$
\frac{d}{dt} f(\theta, \dot{\theta}) = \frac{\partial f}{\partial \theta}\,\dot{\theta} + \frac{\partial f}{\partial \dot{\theta}}\,\ddot{\theta}
$$

です。振り子のエネルギー $E = T + V$ に当てはめると、$\partial E/\partial\theta = mg\ell\sin\theta$、$\partial E/\partial\dot{\theta} = m\ell^2\dot{\theta}$ なので

$$
\frac{dE}{dt} = mg\ell\sin\theta\,\dot{\theta} + m\ell^2\dot{\theta}\,\ddot{\theta}
$$

で、「エネルギーで考える」の節で計算したものと同じです。SymPy で、「偏微分を2つ計算して連鎖律で足したもの」と、「SymPy に時間微分をまるごと任せたもの」が一致するかを確かめます。

```python
E_pend2 = T_pend + V_pend
theta_ddot = theta.diff(t, 2)

chain = sp.diff(E_pend2, theta) * theta_dot + sp.diff(E_pend2, theta_dot) * theta_ddot   # 連鎖律で
direct = sp.diff(E_pend2, t)                                                              # まるごと時間微分
print("連鎖律で：", chain)
print("差 =", sp.simplify(chain - direct))
```

差は 0 です。SymPy が `sp.diff(…, t)` で中でしていることは、まさに連鎖律です。

数値でも確かめます。実際の運動（60 度から放した振り子を `solve_ivp` で解いたもの）に沿って、今度は保存しない量、ラグランジアン $L = T - V$ の時間変化を、連鎖律の式と、時間の差（中心差分）とで比べます。$\partial L/\partial\theta = -mg\ell\sin\theta$、$\partial L/\partial\dot{\theta} = m\ell^2\dot{\theta}$ なので、連鎖律では $\dfrac{dL}{dt} = -mg\ell\sin\theta\,\dot{\theta} + m\ell^2\dot{\theta}\,\ddot{\theta}$ です。

```python
th_dd = -(g / length) * np.sin(th)   # 運動方程式から θ''
L_vals = 0.5 * mass * length**2 * om**2 - mass * g * length * (1 - np.cos(th))

dL_chain = -mass * g * length * np.sin(th) * om + mass * length**2 * om * th_dd   # 連鎖律
dt_grid = sol.t[1] - sol.t[0]
dL_diff = np.gradient(L_vals, dt_grid)                                            # 時間の差から

plt.figure(figsize=(8, 4))
plt.plot(sol.t, dL_chain, label="連鎖律の式")
plt.plot(sol.t, dL_diff, "--", label="L の値の時間の差（中心差分）")
plt.xlabel("時間 t [s]")
plt.ylabel("dL/dt [J/s]")
plt.title("振り子のラグランジアン L = T − V の時間変化")
plt.legend()
plt.grid(True)
plt.show()

inner = slice(1, -1)   # 両端は差のとり方が粗いので除く
print(f"2つの差の最大 = {np.max(np.abs(dL_chain[inner] - dL_diff[inner])):.1e} J/s"
      f"（dL/dt の大きさの最大は {np.max(np.abs(dL_chain)):.2f} J/s）")
```

2本の線はぴったり重なります。$L$ は保存しない（第1回で見ました）ので、$dL/dt$ は 0 ではなく、振り子の揺れに合わせて ±5.8 J/s ほどまで変わります。

1つだけ付け足しです。$f$ が時間 $t$ を **直接** 含むとき（たとえば支点を手で揺らして、位置エネルギーが時間とともに変わるとき）は、連鎖律に $\dfrac{\partial f}{\partial t}$ の項が加わります。

$$
\frac{d}{dt} f(\theta, \dot{\theta}, t) = \frac{\partial f}{\partial \theta}\,\dot{\theta} + \frac{\partial f}{\partial \dot{\theta}}\,\ddot{\theta} + \frac{\partial f}{\partial t}
$$

エネルギーの式が時間を直接含むと、この項のせいで $dE/dt$ が 0 でなくなり、エネルギーは保存しなくなります。第1回の「支点を揺らすとエネルギーは変わる」は、この形で言えます。

### やってみよう

「力で考えると、どこが面倒か：振り子の張力」の節で振り子を解いたセル（`t_eval = np.linspace(0, 4, 801)` の行があるセル）で、点の数 `801` を `81` に変えてそのセルを動かし、それからこの節の上の数値のセル（$dL/dt$ のグラフを描くセル）を動かし直しましょう。時間の刻みが 10 倍粗くなると、「2つの差の最大」はどう変わりますか（連鎖律の式は刻みによらず、時間の差のほうが粗くなります）。確かめたら `801` に戻し、振り子のセルを動かし直しておきましょう。

## 実例：器の中を滑る氷

身近な場面で、エネルギーから運動方程式を出すやり方を使ってみます。台所のボウルの中に氷のかけらを入れ、縁の近くから静かに放すと、底を通って行ったり来たりします。氷は表面が少し溶けて滑りやすいので、摩擦を無視し、回転もせずに滑るとします。器の断面を放物線 $y = a x^2$ で近づけ、$a = 5\ \mathrm{m^{-1}}$ とします（底から横に 10 cm の所で、高さ 5 cm）。断面の中だけで動くとします。

力で考えると、器の面が押す力（垂直抗力）の向きが、場所ごとに変わります。面の傾きが変わるからです。エネルギーで考えれば、垂直抗力は仕事をしないので出てきません。

氷の位置は $(x,\ a x^2)$ なので、速度は $(\dot{x},\ 2ax\dot{x})$（連鎖律）、速さの2乗は $\dot{x}^2(1 + 4a^2x^2)$ です。エネルギーは

$$
E = \frac{1}{2}m\dot{x}^2\left(1 + 4a^2x^2\right) + m g a x^2
$$

で、位置は $x$ 1つで決まるので、$dE/dt = 0$ から運動方程式が出ます。SymPy に任せます。

```python
a_s = sp.symbols('a', positive=True)
xf = sp.Function('x')(t)

E_bowl = sp.Rational(1, 2) * m_s * xf.diff(t)**2 * (1 + 4 * a_s**2 * xf**2) + m_s * g_s * a_s * xf**2
dE_bowl = sp.factor(sp.diff(E_bowl, t))
print("dE/dt =", dE_bowl)
x_ddot_expr = sp.simplify(sp.solve(sp.Eq(dE_bowl, 0), xf.diff(t, 2))[0])
print("x'' =", x_ddot_expr)
```

$$
\ddot{x} = -\frac{2gax + 4a^2x\dot{x}^2}{1 + 4a^2x^2}
$$

が出ます。力で出そうとすると、垂直抗力の向きと大きさを場所ごとに考える必要があり、ずっと手間がかかります。

底の近く（$x$ が小さい）では、分母は約 1、$\dot{x}^2$ の項も小さいので $\ddot{x} \approx -2ga\,x$ となり、ばねと同じ単振動になります。その周期は $2\pi/\sqrt{2ga}$ です（$x$ が小さいときだけの近似です）。次元を見ると、$ga$ の単位は $(\mathrm{m/s^2})\cdot(1/\mathrm{m}) = 1/\mathrm{s^2}$ で、$\sqrt{2ga}$ は 1/s、周期は秒になります。数値で解いて、縁の近く（横 10 cm）から放したときの周期と比べます。`solve_ivp` の `events` に関数を渡すと、その関数の値が 0 になる時刻を探して `t_events` に記録してくれます。ここでは速度が 0 になる時刻を探し、`direction = 1` で、負から正に変わるとき（左の端）だけに絞ります。

```python
a_val = 5.0                                   # 器の形 y = a x² の a [1/m]
x_ddot_num = sp.lambdify((xf, xf.diff(t)), x_ddot_expr.subs({a_s: a_val, g_s: g}))

def bowl_rhs(t, y):
    """y = [x, x']。器の中を滑る氷の運動方程式。"""
    return [y[1], x_ddot_num(y[0], y[1])]

def turn_left(t, y):        # 速度が 0 を下から上へまたぐ瞬間（左の端）を探す
    return y[1]
turn_left.direction = 1

def bowl_period(x_start, rtol):
    s = solve_ivp(bowl_rhs, [0, 5], [x_start, 0.0], events=turn_left, rtol=rtol, atol=1e-12)
    ends = s.t_events[0]
    return np.mean(np.diff(ends))   # 左の端から次の左の端までの時間 = 1 周期

T_small = 2 * np.pi / np.sqrt(2 * g * a_val)
print(f"底の近くの近似の周期 2π/√(2ga) = {T_small:.3f} s")
for x_start in [0.02, 0.10]:
    print(f"横 {x_start * 100:.0f} cm から放したときの周期（数値）= {bowl_period(x_start, 1e-9):.3f} s")
```

底の近く（横 2 cm）から放せば周期は約 0.64 s で、近似の 0.634 s とほぼ同じです。縁の近く（横 10 cm、高さ 5 cm）から放すと約 0.77 s で、2 割ほど長くなります。面に沿って引き戻す力は、面の傾きの角を $\psi$ として重力の成分 $mg\sin\psi$ で、縁に行くほど面は立ってきますが、この力は $mg$ を超えられません。そのため、底から面に沿って測った道のりに比べて、引き戻す力の増え方がゆるやかになり（ばねなら道のりに比例して増えます）、戻るのに時間がかかります。振り子で $\sin\theta$ が $\theta$ より小さいために、ふり幅が大きいと周期が長くなるのと似た理由です（振り子は円なので、傾きの角が道のりに比例して増えます。放物線では、縁に行くほど曲がり方がゆるくなり、傾きの角の増え方も鈍るので、その分も周期を長くします）。

数値で解いたときは、精度の設定を変えて、答えがどれくらい変わるかを一度は見ておきます。

```python
for rtol in [1e-3, 1e-6, 1e-9]:
    print(f"rtol = {rtol:.0e} → 横 10 cm から放したときの周期 = {bowl_period(0.10, rtol):.6f} s")
```

`rtol = 1e-3` では約 0.767 s で、5 ms ほどずれます。`1e-6` と `1e-9` では小数点以下 6 桁まで同じなので、`1e-9` の答えは十分に信じてよいと分かります。どの設定でも、ここで調べたい「2 割ほど長くなる」という結論は変わりません。

最後に、底を通るときの速さをエネルギーの保存で見積もると、$\frac{1}{2}mv^2 = mg \cdot 0.05\ \mathrm{m}$ から $v = \sqrt{2g \times 0.05} \approx 0.99\ \mathrm{m/s}$ で、1 秒に 1 m ほどです。実際のボウルでは摩擦があるので、何度か往復するうちに止まっていきます。

## 例題

### 例題1

振り子の張力の式 $S = m\ell\dot{\theta}^2 + mg\cos\theta$ を使います。質量 0.2 kg、長さ 1.0 m の振り子を 30 度から静かに放したとき、一番下での張力は重力 $mg$ の何倍ですか。「振り子の張力」の節のコードで `theta0` を変えて求めましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。振り子の一番下での張力を、数値で解いた結果の配列 tension から取り出したいです。一番下では張力が最大になると考えてよいですか。」

### 例題2

なめらかな斜面（傾き $\alpha$）を滑り下りる箱の位置を、斜面に沿って下向きに測った距離 $s$ で表します。運動エネルギーは $T = \frac{1}{2}m\dot{s}^2$、位置エネルギーは $V = -mgs\sin\alpha$ です（下りるほど低くなるので負）。$E = T + V$ の時間微分を SymPy で計算し、$dE/dt = 0$ から $\ddot{s}$ を求めましょう。最初の節で力から出した加速度と同じになりますか。垂直抗力 $N$ は出てきますか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。SymPy で s を時間 t の関数として作り、エネルギーを時間で微分して、s'' について解きたいです。どの関数を使えばよいですか。」

### 例題3

$f(x, y) = x^2 y$ で、$x = \cos t$、$y = \sin t$ と時間とともに動くとします。$\dfrac{df}{dt}$ を、(1) 連鎖律 $\dfrac{\partial f}{\partial x}\dot{x} + \dfrac{\partial f}{\partial y}\dot{y}$ と、(2) $f$ に $x = \cos t$、$y = \sin t$ を代入してから $t$ で微分、の2通りで SymPy で計算し、同じになることを確かめましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。SymPy で、x と y で偏微分した式に、後から x = cos t、y = sin t を代入するには、どうすればよいですか。」

### 例題4

実例の器の形を、底がもっと平らな $y = b x^4$（$b = 500\ \mathrm{m^{-3}}$。底から横に 10 cm の所で高さ 5 cm）に変えます。エネルギー $E = \frac{1}{2}m\dot{x}^2(1 + 16b^2x^6) + mgbx^4$ から、$dE/dt = 0$ で運動方程式を出し、横 2 cm と横 10 cm から放したときの周期を数値で求めましょう。実例の放物線の器と比べて、ふり幅で周期がどう変わりますか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。y = b x⁴ の器の上を滑る物の速さの2乗を、x と x' で書きたいです。y' を連鎖律でどう書けばよいですか。」

## この回のポイント

- 力（ベクトル）で考えると、垂直抗力や張力のような前もって分からない拘束力が式に入り、座標を替えると加速度に余分な項が出る。エネルギー（スカラー）なら、仕事をしない拘束力は出てこず、座標を替えるのも楽
- 位置が1つの変数で決まる運動なら、$dE/dt = 0$ から運動方程式が出る。変数が2つ以上なら式が足りないので、ラグランジアン $L = T - V$ とラグランジュの方程式を使う（第3回・第4回）
- 偏微分はほかの変数を止めて1つだけ動かす微分で、解析力学では位置 $x$ と速度 $\dot{x}$ も別々の変数とみなす（$\partial T/\partial \dot{x} = m\dot{x}$ は運動量）。運動に沿った時間微分は連鎖律 $\dfrac{df}{dt} = \dfrac{\partial f}{\partial x}\dot{x} + \dfrac{\partial f}{\partial \dot{x}}\ddot{x}$ で計算する

## 解答

### 例題1の解答

```python
theta0 = np.radians(30)
sol = solve_ivp(pendulum_rhs, [0, 4], [theta0, 0.0], t_eval=t_eval, rtol=1e-9, atol=1e-12)
th, om = sol.y
tension = mass * length * om**2 + mass * g * np.cos(th)
print(f"一番下での張力（数値）= {tension.max() / (mass * g):.3f} mg")
print(f"式 3 - 2cos θ0         = {3 - 2 * np.cos(theta0):.3f}")
```

約 1.27 倍です（0.2 kg のおもりなら約 2.5 N）。一番下では $\theta = 0$ で、エネルギーの保存から $\ell\dot{\theta}^2 = 2g(1 - \cos\theta_0)$ なので、$S = mg(3 - 2\cos\theta_0)$ になります。60 度なら 2 倍、90 度なら 3 倍で、本文の値と合います。静かに放す角度が 90 度（真横）までなら、張力は一番下で一番大きく、$mg$ の 3 倍を超えません。ですから、ひもがおもりの重さの 3 倍に耐えれば、真横から静かに放しても切れません（ひもは伸びず、放すときに勢いを付けないとした理想の場合です。たるんだひもが急に張るときの衝撃などは考えていません）。

### 例題2の解答

```python
s = sp.Function('s')(t)
E_slope = sp.Rational(1, 2) * m_s * s.diff(t)**2 - m_s * g_s * s * sp.sin(alpha)
dE_slope = sp.factor(sp.diff(E_slope, t))
print("dE/dt =", dE_slope)
print("s'' =", sp.solve(sp.Eq(dE_slope, 0), s.diff(t, 2))[0])
```

$\dfrac{dE}{dt} = m\dot{s}\,(\ddot{s} - g\sin\alpha)$ なので、動いている間は $\ddot{s} = g\sin\alpha$ です。最初の節で力から出した加速度と同じで、垂直抗力 $N$ は一度も出てきません。$N$ は箱の動く向き（斜面に沿った向き）と垂直なので仕事をせず、エネルギーの式に入らないからです。

### 例題3の解答

```python
x, y = sp.symbols('x y')
f = x**2 * y
x_t, y_t = sp.cos(t), sp.sin(t)

# (1) 連鎖律：偏微分してから x, y に代入し、ẋ, ẏ を掛けて足す
chain_f = (sp.diff(f, x) * sp.diff(x_t, t) + sp.diff(f, y) * sp.diff(y_t, t)).subs({x: x_t, y: y_t})
# (2) 代入してから t で微分
direct_f = sp.diff(f.subs({x: x_t, y: y_t}), t)

print("(1) 連鎖律     :", sp.simplify(chain_f))
print("(2) 代入して微分:", sp.simplify(direct_f))
print("差 =", sp.simplify(chain_f - direct_f))
```

どちらも $(1 - 3\sin^2 t)\cos t$ で、差は 0 です。`.subs({x: x_t, y: y_t})` で、偏微分した後の式に $x = \cos t$、$y = \sin t$ を代入しています。「偏微分は関数の形について計算し、実際の動きはその後で入れる」という順番が、この問題でもそのまま使われています。

### 例題4の解答

```python
b_s = sp.symbols('b', positive=True)
E_quartic = sp.Rational(1, 2) * m_s * xf.diff(t)**2 * (1 + 16 * b_s**2 * xf**6) + m_s * g_s * b_s * xf**4
x_ddot_quartic = sp.simplify(sp.solve(sp.Eq(sp.diff(E_quartic, t), 0), xf.diff(t, 2))[0])
print("x'' =", x_ddot_quartic)

b_val = 500.0
x_ddot_q_num = sp.lambdify((xf, xf.diff(t)), x_ddot_quartic.subs({b_s: b_val, g_s: g}))

def quartic_rhs(t, y):
    return [y[1], x_ddot_q_num(y[0], y[1])]

for x_start in [0.02, 0.10]:
    s_q = solve_ivp(quartic_rhs, [0, 20], [x_start, 0.0], events=turn_left, rtol=1e-9, atol=1e-12)
    print(f"横 {x_start * 100:.0f} cm から放したときの周期 = {np.mean(np.diff(s_q.t_events[0])):.3f} s")
```

速さの2乗は、$\dot{y} = 4bx^3\dot{x}$（連鎖律）から $\dot{x}^2(1 + 16b^2x^6)$ です。横 2 cm から放すと周期は約 2.6 s、横 10 cm からだと約 0.73 s で、**ふり幅が小さいほど周期が長く** なります。底が平らなので、底の近くでは位置エネルギーの傾き（$dV/dx = 4mgbx^3$）がとても小さく、押し戻す力が弱いので、ゆっくりしか戻らないからです。放物線の器（底の近くで周期がふり幅によらず、ふり幅が大きいと少し長くなる）とは逆の傾向です。

次の回：第3回「一番短い道・一番速い道を探す（変分法）」
