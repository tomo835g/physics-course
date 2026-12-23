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

# 教材9「解析力学」第7回　対称性があると保存する量がある（ネーターの定理）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/9_analytical_mechanics/07_noether_theorem.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

**この回でできるようになること**

- ラグランジアン $L$ に現れない座標 $q$（循環座標）があると、それに共役な運動量 $p_q = \partial L/\partial \dot{q}$ が保存することを導き、SymPy と数値で確かめられる
- 「場所をずらしても $L$ が変わらない → 運動量」「回しても変わらない → 角運動量」「時間をずらしても変わらない → エネルギー $\dot{q}\,\partial L/\partial \dot{q} - L$」の3つの組を、例（ばねでつないだ2つの物、ハレー彗星の軌道、時間で硬さが変わるばね）で確かめ、対称性が破れると保存しなくなることも示せる
- ネーターの定理（対称性があれば保存する量がある）が何を言っているかを、フィギュアスケートのスピンなど身近な例で説明できる

**先に済ませておく回**：第5回「ラグランジュの方程式で振り子やばねを解く」（$L = T - V$ からラグランジュの方程式を出す手順と、`equations_of_motion`・`to_numeric`・`make_rhs` の3つの関数を使います。この回の中でも同じものを定義し直すので、第5回のファイルは要りません）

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
from sympy.calculus.euler import euler_equations

g = const.g  # 標準の重力加速度 9.80665 m/s^2（scipy.constants の値）
```

サッカーボールを蹴り上げると、ボールは上がって落ちてきます。上下の速さはどんどん変わりますが、横の速さは（空気の抵抗を無視すれば）ずっと同じです。フィギュアスケートの選手は、腕を広げてゆっくり回り始め、腕を縮めると急に速く回ります。回っているこまは、なかなか倒れません。

どれも「何かが変わらずに保たれる」（**保存する**）話です。物理には、エネルギー、運動量、角運動量（回転の勢い）という、保存する量がいくつかあります。高校の物理では、それぞれを別々の法則として習いました。でも、なぜそれらが保存するのでしょうか。そして、いつ保存し、いつ保存しないのでしょうか。

この回の答えは、こうです。**物理の決まり（ラグランジアン）が、ある操作をしても変わらない（対称性がある）なら、それに対応する量が保存する。** 場所をずらす操作には運動量、回す操作には角運動量、時間をずらす操作にはエネルギーが対応します。これを、数学者エミー・ネーターの名前をとって **ネーターの定理** と呼びます。

## 第5回の道具を用意する

第5回で作った3つの関数を、そのまま定義し直します。中でしていることは「SymPy でラグランジュの方程式を出し、加速度について解く」「数を入れられる Python の関数に直す」「`solve_ivp` に渡す形にする」の3つでした。

```python
t = sp.symbols('t')

def equations_of_motion(L, coords):
    """ラグランジアン L と座標のリスト coords から、各座標の加速度 q'' の式を返す"""
    eqs = euler_equations(L, coords, t)              # 座標ごとにラグランジュの方程式を1本ずつ
    accs = [q.diff(t, 2) for q in coords]            # 求めたいもの：各座標の加速度
    sol = sp.solve(eqs, accs, dict=True)[0]          # 加速度について連立して解く
    return [sp.simplify(sol[a]) for a in accs]

def to_numeric(exprs, coords, values):
    """座標とその速度を含む式のリストを、数を入れられる関数 f(q, v) に直す。values は文字に入れる数"""
    n = len(coords)
    q_syms = sp.symbols(f'q0:{n}')     # 座標の値を入れる文字
    v_syms = sp.symbols(f'v0:{n}')     # 速度の値を入れる文字
    out = []
    for e in exprs:
        e = sp.sympify(e).subs(values)
        e = e.subs({q.diff(t): v for q, v in zip(coords, v_syms)})   # 先に速度を置き換える
        e = e.subs({q: s for q, s in zip(coords, q_syms)})           # それから座標を置き換える
        out.append(e)
    return sp.lambdify([q_syms, v_syms], out, 'numpy')

def make_rhs(L, coords, values):
    """solve_ivp に渡す関数を作る。状態は s = [座標..., 速度...]"""
    acc = to_numeric(equations_of_motion(L, coords), coords, values)
    n = len(coords)
    def rhs(t_, s):
        q, v = s[:n], s[n:]
        return [*v, *acc(q, v)]       # 座標の変わり方 = 速度、速度の変わり方 = 加速度
    return rhs
```

## L に現れない座標があると、運動量が保存する

ラグランジュの方程式

$$
\frac{d}{dt}\left(\frac{\partial L}{\partial \dot{q}}\right) = \frac{\partial L}{\partial q}
$$

をもう一度見ます。もし $L$ が、速度 $\dot{q}$ は含むのに、座標 $q$ そのものを含まなければ、右辺は $\partial L/\partial q = 0$ です。すると

$$
\frac{d}{dt}\left(\frac{\partial L}{\partial \dot{q}}\right) = 0, \qquad \text{つまり}\qquad p_q = \frac{\partial L}{\partial \dot{q}} = (\text{一定})
$$

です。証明はこれで終わりです。ここで出てきた $p_q = \partial L/\partial \dot{q}$ を、**座標 $q$ に共役な運動量**（または **一般化運動量**）と呼びます。$q$ が $x$ なら $p_x = m\dot{x}$（ふつうの運動量）、$q$ が極座標の角度 $\varphi$ なら $p_\varphi = mr^2\dot{\varphi}$（角運動量）です。第4回「最小作用の原理とラグランジアン」の極座標で角運動量が保存したのも、第5回「ラグランジュの方程式で振り子やばねを解く」の動く斜面で横の運動量の和が保存したのも、この形でした。

$L$ に現れない座標を **循環座標** と呼びます（名前の由来は、角度のように「回っても同じ」座標によく現れるからだと言われます。名前は覚えなくてかまいません）。

蹴り上げたボールで確かめます。横に $x$、上向きに $y$ をとると

$$
L = \frac{1}{2}m\left(\dot{x}^2 + \dot{y}^2\right) - mgy
$$

です。$L$ は $y$ を含みますが、$x$ は含みません。

```python
m_s, g_s = sp.symbols('m g', positive=True)
x = sp.Function('x')(t)
y = sp.Function('y')(t)
L_ball = sp.Rational(1, 2) * m_s * (x.diff(t)**2 + y.diff(t)**2) - m_s * g_s * y

for q in [x, y]:
    print(f"{q}： ∂L/∂q = {sp.diff(L_ball, q)}、  共役な運動量 ∂L/∂q' = {sp.diff(L_ball, q.diff(t))}")
```

$\partial L/\partial x = 0$ なので $p_x = m\dot{x}$ は保存し、$\partial L/\partial y = -mg$ なので $p_y = m\dot{y}$ は1秒に $mg$ ずつ減ります（ラグランジュの方程式が $\dfrac{d}{dt}(m\dot{y}) = -mg$、つまり重力そのものです）。単位も見ておきます。$\dfrac{dp_y}{dt}$ は (kg·m/s)/s = N、$mg$ も N で、そろっています。

数値でも確かめます。サッカーボール（質量 0.43 kg。公式球は 410〜450 g と競技規則で決まっています）を、速さ 20 m/s、角度 30 度で蹴ったとします。運動方程式は `make_rhs` に $L$ から作らせ、保存するかどうかは一切教えません。

```python
m_ball = 0.43                       # サッカーボールの質量 [kg]
v0, angle = 20.0, np.radians(30)    # 蹴る速さ [m/s] と角度
rhs_ball = make_rhs(L_ball, [x, y], {m_s: m_ball, g_s: g})
t_flight = 2 * v0 * np.sin(angle) / g           # 同じ高さに戻るまでの時間 [s]
t_eval = np.linspace(0, t_flight, 201)
sol = solve_ivp(rhs_ball, [0, t_flight], [0, 0, v0 * np.cos(angle), v0 * np.sin(angle)],
                t_eval=t_eval, rtol=1e-9, atol=1e-12)
px = m_ball * sol.y[2]
py = m_ball * sol.y[3]
print(f"横の運動量 p_x：最初 {px[0]:.4f}、最後 {px[-1]:.4f} kg·m/s")
print(f"縦の運動量 p_y：最初 {py[0]:+.4f}、最後 {py[-1]:+.4f} kg·m/s")
print(f"p_y の減り方 = {(py[-1] - py[0]) / t_flight:.4f} N（−mg = {-m_ball * g:.4f} N）")

plt.figure(figsize=(7, 4))
plt.plot(sol.t, px, label="横の運動量 $p_x$")
plt.plot(sol.t, py, label="縦の運動量 $p_y$")
plt.axhline(0, color="gray", lw=0.8)
plt.xlabel("時間 t [s]")
plt.ylabel("運動量 [kg·m/s]")
plt.title("蹴り上げたボール：横は保存し、縦は保存しない")
plt.legend()
plt.grid(True)
plt.show()
```

横の運動量は約 7.45 kg·m/s のまま変わらず、縦の運動量は +4.30 から −4.30 kg·m/s まで、1 秒に 4.22 kg·m/s ずつ（重力 $mg = 4.22$ N の割合で）まっすぐ減っています。

これを対称性のことばで言い直します。地面の上のボールを、**横に** 1 m ずらしても、重力の働き方は何も変わりません（$L$ に $x$ が出てこない）。ところが、**上に** 1 m ずらすと、位置エネルギーが $mg \times 1$ m だけ変わります（$L$ に $y$ が出てくる）。横には対称性があるので横の運動量が保存し、上下には地球があるせいで対称性が破れているので、縦の運動量は保存しません。

注意が2つあります。

- 本物のボールには空気の抵抗が働き、横の速さも少しずつ落ちます。空気の抵抗は位置エネルギーで書けない力で、$L = T - V$ には入っていません。この回の話は、空気の抵抗や摩擦が無い（無視できる）ときの話です
- 循環座標かどうかは、座標の選び方で変わります。第4回の中心力では、$(x, y)$ で書くと $L$ に $x$ も $y$ も出てきますが、極座標 $(r, \varphi)$ で書くと $\varphi$ が出てこなくなり、角運動量の保存が見えました。保存する量を見つけるには、対称性がそのまま見える座標を選ぶのがこつです

### やってみよう

上のセルで `g_s: g` を `g_s: 0.0`（重力の無い宇宙空間）に変えて動かしましょう。縦の運動量はどうなりますか。$L$ のどこが変わって、何の対称性が戻ったからでしょうか。確かめたら元に戻しておきましょう。

## 場所をずらしても変わらない：運動量の保存

座標を選び直さなくても、対称性から保存する量を見つけることができます。なめらかなレールの上に、質量 $m_1$ と $m_2$ の2つの台車があり、ばね定数 $k$、自然の長さ $\ell_0$ のばねでつながっているとします。位置を $x_1, x_2$ とすると

$$
L = \frac{1}{2}m_1\dot{x}_1^2 + \frac{1}{2}m_2\dot{x}_2^2 - \frac{1}{2}k\left(x_2 - x_1 - \ell_0\right)^2
$$

です。今度は、$L$ に $x_1$ も $x_2$ も出てきます。どちらも循環座標ではありません。でも、**2台を一緒に** 同じ距離 $a$ だけずらす（$x_1 \to x_1 + a$、$x_2 \to x_2 + a$）と、ばねの伸び $x_2 - x_1 - \ell_0$ は変わらないので、$L$ は変わりません。2台をまとめて、どこに置いても同じ、という対称性です。

このとき、2本のラグランジュの方程式を足すと

$$
\frac{d}{dt}\left(\frac{\partial L}{\partial \dot{x}_1} + \frac{\partial L}{\partial \dot{x}_2}\right) = \frac{\partial L}{\partial x_1} + \frac{\partial L}{\partial x_2}
$$

で、右辺は「2台を一緒にずらしたときの $L$ の変わり方」なので 0 です。左辺のかっこの中は $m_1\dot{x}_1 + m_2\dot{x}_2$（運動量の和）なので、**運動量の和が保存** します。SymPy で右辺が 0 になることを確かめ、数値でも解きます。

比べるために、台車1を壁にもう1本のばね（ばね定数 $k_w$）でつないだ場合も解きます。そのときは $L$ に $-\frac{1}{2}k_w x_1^2$ が加わり、2台を一緒にずらすと、壁のばねの伸びが変わってしまいます（壁がある所とない所は同じではない）。

```python
x1 = sp.Function('x_1')(t)
x2 = sp.Function('x_2')(t)
m1_s, m2_s, k_s, l0_s, kw_s = sp.symbols('m_1 m_2 k ell_0 k_w', positive=True)

L_free = (sp.Rational(1, 2) * m1_s * x1.diff(t)**2 + sp.Rational(1, 2) * m2_s * x2.diff(t)**2
          - sp.Rational(1, 2) * k_s * (x2 - x1 - l0_s)**2)
L_wall = L_free - sp.Rational(1, 2) * kw_s * x1**2      # 台車1を壁にもつないだ場合

for name, L_ in [("壁なし", L_free), ("壁あり", L_wall)]:
    print(f"{name}：∂L/∂x1 + ∂L/∂x2 =", sp.simplify(sp.diff(L_, x1) + sp.diff(L_, x2)))
```

壁なしでは 0、壁ありでは $-k_w x_1$（壁のばねが台車1を引く力）が残ります。数値で解いて、それぞれの台車の運動量と、その和を描きます。

```python
vals = {m1_s: 1.0, m2_s: 2.0, k_s: 50.0, l0_s: 0.5, kw_s: 20.0}   # kg、kg、N/m、m、N/m
s0 = [0.0, 0.6, 0.3, 0.0]          # x1 = 0 m、x2 = 0.6 m（ばねが 0.1 m 伸びている）、台車1だけ 0.3 m/s で動く
t_eval = np.linspace(0, 5, 501)

fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, (name, L_) in zip(axes, [("壁なし", L_free), ("壁あり", L_wall)]):
    sol = solve_ivp(make_rhs(L_, [x1, x2], vals), [0, 5], s0, t_eval=t_eval, rtol=1e-9, atol=1e-12)
    p1 = vals[m1_s] * sol.y[2]
    p2 = vals[m2_s] * sol.y[3]
    ax.plot(sol.t, p1, label="台車1の運動量")
    ax.plot(sol.t, p2, label="台車2の運動量")
    ax.plot(sol.t, p1 + p2, "k", lw=2, label="運動量の和")
    ax.set_title(name)
    ax.set_xlabel("時間 t [s]")
    ax.grid(True)
    # np.ptp は、配列の最大 − 最小を返す関数
    print(f"{name}：運動量の和の最大 − 最小 = {np.ptp(p1 + p2):.2e} kg·m/s")
axes[0].set_ylabel("運動量 [kg·m/s]")
axes[0].legend()
plt.tight_layout()
plt.show()
```

壁なしでは、2台の運動量はそれぞればねに押し引きされて大きく揺れますが、その和（黒い線）は 0.3 kg·m/s のまま、ずれは 10⁻¹⁴ kg·m/s より小さく（計算機の丸めの誤差の大きさ）、まっすぐです。ばねが台車1を押す力と台車2を押し返す力は、大きさが同じで向きが逆（作用・反作用）なので、一方が得た運動量を他方が失います。壁ありでは、和も揺れます。壁が台車1に力を及ぼして、外から運動量を出し入れするからです。

高校では、運動量の保存を「外から力が働かないとき、作用・反作用の法則から出てくる」と習いました。ここでは同じことを「2台をまとめてずらしても $L$ が変わらない（場所をずらす対称性がある）から」と言い直しました。壁があると、その対称性が破れます。

### やってみよう

`s0` を `[0.0, 0.6, 0.3, -0.15]`（台車2は逆向きに 0.15 m/s）に変えて、壁なしの運動量の和がいくつになるか、動かす前に予想してから確かめましょう。

## 回しても変わらない：角運動量の保存とハレー彗星

太陽のまわりを回る彗星を考えます。太陽はとても重いので止まっているとし、太陽を原点にとります。太陽の引力の位置エネルギーは $V = -\dfrac{GMm}{r}$（$G$ は万有引力定数、$M$ は太陽の質量、$r$ は太陽からの距離）なので

$$
L = \frac{1}{2}m\left(\dot{x}^2 + \dot{y}^2\right) + \frac{GMm}{\sqrt{x^2 + y^2}}
$$

です。$V$ は距離 $r$ だけで決まり、向きによりません。ですから、太陽のまわりに軌道をまるごと回しても、$L$ は変わりません。これが **回転の対称性** で、極座標で書けば $\varphi$ が $L$ に出てこない（循環座標）ので、$p_\varphi = mr^2\dot{\varphi}$、つまり **角運動量が保存** します。直交座標では、角運動量は $m(x\dot{y} - y\dot{x})$ です（$r^2\dot{\varphi} = x\dot{y} - y\dot{x}$ が成り立ちます）。

本当に保存するかを、ハレー彗星の軌道で確かめます。ハレー彗星の軌道は、長半径（楕円の長いほうの半径）が約 17.8 au、離心率（楕円のつぶれ具合。0 なら円）が約 0.967 の細長い楕円です。この値は惑星に引かれて回ごとに少しずつ変わり、NASA の JPL が載せている値は 17.9 au・0.968 ほどです。ここでは丸めた 17.8 au・0.967 を使います。au（天文単位）は太陽と地球の平均的な距離にあたる長さで、ちょうど 149597870700 m と決められています。

計算は、長さを au、時間を年で測って行います。太陽の $GM$ は 1.3271244 × 10²⁰ m³/s²（国際天文学連合が 2015 年に決めた値）で、これを au と年に直すと約 39.48 au³/年² になります（1 年は 365.25 日とします）。

運動方程式は **直交座標のまま** 解き、角運動量のことは方程式に一切入れません。近日点（太陽に一番近い点）から、軌道1周ぶん解きます。近日点での速さは、楕円の軌道の性質から $\sqrt{GM(1 + e)/q}$（$q$ は近日点の距離、$e$ は離心率）と分かっているので、それを使います（この式は結果だけ使います）。

```python
GM_sun = 1.3271244e20 * const.Julian_year**2 / const.au**3   # 太陽の GM [au^3/年^2]
a_h, e_h = 17.8, 0.967                                        # ハレー彗星の長半径 [au] と離心率（丸めた値）
q_h = a_h * (1 - e_h)                                         # 近日点の距離 [au]
v_peri = np.sqrt(GM_sun * (1 + e_h) / q_h)                    # 近日点での速さ [au/年]
period = 2 * np.pi * np.sqrt(a_h**3 / GM_sun)                 # 公転の周期 [年]（ケプラーの第3法則）
print(f"太陽の GM = {GM_sun:.3f} au^3/年^2")
print(f"近日点 {q_h:.3f} au、遠日点 {a_h * (1 + e_h):.1f} au、周期 {period:.1f} 年")
print(f"近日点での速さ = {v_peri:.2f} au/年 = {v_peri * const.au / const.Julian_year / 1e3:.1f} km/s")

def kepler(t_, s):
    """太陽の引力だけを受ける物の運動方程式（1 kg あたり）。s = [x, y, vx, vy]"""
    x_, y_, vx_, vy_ = s
    r3 = (x_**2 + y_**2)**1.5
    return [vx_, vy_, -GM_sun * x_ / r3, -GM_sun * y_ / r3]

t_eval_h = np.linspace(0, period, 20001)
sol_h = solve_ivp(kepler, [0, period], [q_h, 0.0, 0.0, v_peri], t_eval=t_eval_h, rtol=1e-10, atol=1e-13)
xh, yh, vxh, vyh = sol_h.y
h = xh * vyh - yh * vxh                   # 1 kg あたりの角運動量 [au^2/年]
rh = np.hypot(xh, yh)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].plot(xh, yh)
axes[0].plot(0, 0, "o", color="orange", ms=10, label="太陽")
axes[0].set_xlabel("x [au]")
axes[0].set_ylabel("y [au]")
axes[0].set_aspect("equal")
axes[0].set_title("ハレー彗星の軌道（1周）")
axes[0].legend()
axes[0].grid(True)
axes[1].plot(sol_h.t, rh, label="太陽からの距離 r [au]")
axes[1].plot(sol_h.t, h, label="角運動量 x v_y − y v_x [au²/年]")
axes[1].set_xlabel("時間 t [年]")
axes[1].set_title("距離は 60 倍変わるが、角運動量は一定")
axes[1].legend()
axes[1].grid(True)
plt.tight_layout()
plt.show()
print(f"角運動量の相対的なずれの最大 = {np.max(np.abs(h - h[0])) / h[0]:.1e}")
```

彗星の太陽からの距離は、近日点の約 0.59 au から遠日点の約 35 au まで、60 倍も変わります。速さも、近日点では約 54.5 km/s、遠日点では 1 km/s ほどです。それでも、角運動量 $x\dot{y} - y\dot{x}$ は一定のままです。計算で求めた周期の約 75 年は、ハレー彗星の周期としてよく知られる「約 76 年」に近い値です（本物の周期は、木星などの惑星に引かれて回ごとに変わり、記録に残る範囲でおよそ 74〜79 年です。いまの計算は太陽だけを考えています）。

### 刻みを変えると答えはどう変わるか

`solve_ivp` は、自分で時間の刻みを選びながら解きます。どれくらい細かく刻むかは、`rtol`（許す誤差の割合）で決まります。`rtol` を変えて、角運動量のずれと、1周後に近日点に戻ってくるかを比べます。

```python
for rtol in [1e-3, 1e-6, 1e-9]:
    sol = solve_ivp(kepler, [0, period], [q_h, 0.0, 0.0, v_peri], rtol=rtol, atol=rtol * 1e-3)
    x_, y_, vx_, vy_ = sol.y
    h_ = x_ * vy_ - y_ * vx_
    print(f"rtol = {rtol:.0e}：刻みの数 {sol.t.size:5d}、角運動量のずれの最大 {np.max(np.abs(h_ - h_[0])) / h_[0]:.1e}、"
          f"1周後の位置 ({x_[-1]:+.4f}, {y_[-1]:+.4f}) au（近日点は ({q_h:.4f}, 0)）")
```

`rtol = 1e-3` では、角運動量が 0.3 % ほどずれ、1周後の彗星は近日点からまったく離れた所にいます。近日点のそばでは、彗星が1か月ほどで向きを大きく変えるので、刻みが粗いとそこで大きな誤差が出るのです（`rtol = 1e-3` では1周をたった 20 刻みほどで済ませています）。`1e-6` では位置のずれが 0.07 au ほどに、`1e-9` では 10⁻⁴ au より小さくなり、角運動量のずれも `rtol` と同じくらいまで小さくなります。**保存するはずの量がどれくらい保存しているか** は、数値の答えを信じてよいかを見る良い物差しです。

### ケプラーの第2法則

角運動量の保存は、昔から知られていた法則と同じことです。ヨハネス・ケプラーは 1609 年の本『新天文学』で、**惑星と太陽を結ぶ線が、同じ時間に同じ面積を掃く**（面積速度が一定）という法則を発表しました（ケプラーの第2法則）。短い時間 $\Delta t$ に掃く細い三角形の面積は $\frac{1}{2}\lvert x\dot{y} - y\dot{x}\rvert\Delta t$ なので、面積速度は (1 kg あたりの角運動量) ÷ 2 です。近日点のあたりと遠日点のあたりで、1 年に掃く面積を比べます。

```python
def swept_area(t_start, t_end):
    """t_start から t_end までに、太陽と彗星を結ぶ線が掃く面積 [au^2]（細い三角形の和）"""
    i = (sol_h.t >= t_start) & (sol_h.t <= t_end)
    xs, ys = xh[i], yh[i]
    return 0.5 * np.sum(np.abs(xs[:-1] * ys[1:] - ys[:-1] * xs[1:]))

print(f"近日点の後の 1 年に掃く面積：{swept_area(0, 1):.3f} au^2")
print(f"遠日点のあたりの 1 年に掃く面積：{swept_area(period / 2 - 0.5, period / 2 + 0.5):.3f} au^2")
print(f"角運動量 ÷ 2 × 1 年 = {h[0] / 2:.3f} au^2")
```

近日点のそばでは太陽に近いけれど速く、遠日点では遠いけれど遅いので、1 年に掃く面積はどちらも約 3.37 au² で、同じになります。角運動量 ÷ 2 から出した 3.38 au² とわずかに（0.1 % ほど）違うのは、時刻の点が飛び飛び（約 0.0038 年おき）なので、選んだ点の間が 1 年ちょうどではなく約 0.9988 年ぶんしかないためです。ケプラーが観測から見つけた法則は、「太陽の引力が向きによらない（回転の対称性）」ことの結果だったのです。

### やってみよう

`kepler` の中の力を、太陽に向かう力ではなく、少しずれた向きの力（たとえば `-GM_sun * x_ / r3` を `-GM_sun * (x_ + 0.1 * y_) / r3` に）に変えると、角運動量はどうなるでしょうか。グラフで確かめたら元に戻しておきましょう。力が太陽の方を向いていないと、何の対称性が破れるでしょうか。

## 時間をずらしても変わらない：エネルギーの保存

3つ目は時間です。今日の実験と明日の実験で、物理の決まりが同じなら、$L$ は時刻 $t$ そのものを含みません（$L$ は $q$ と $\dot{q}$ を通してだけ時間とともに変わる）。このとき

$$
E = \dot{q}\,\frac{\partial L}{\partial \dot{q}} - L
$$

が保存します。理由は、第3回「一番短い道・一番速い道を探す（変分法）」のベルトラミの公式と同じ計算です。$E$ を時間で微分して、連鎖律（$L$ が $q$、$\dot{q}$、$t$ を通して変わる）と積の微分を使うと

$$
\frac{dE}{dt} = \underbrace{\ddot{q}\,\frac{\partial L}{\partial \dot{q}} + \dot{q}\,\frac{d}{dt}\frac{\partial L}{\partial \dot{q}}}_{\text{積の微分}} - \underbrace{\left(\frac{\partial L}{\partial q}\,\dot{q} + \frac{\partial L}{\partial \dot{q}}\,\ddot{q} + \frac{\partial L}{\partial t}\right)}_{dL/dt\text{（連鎖律）}}
$$

です。$\ddot{q}\,\partial L/\partial \dot{q}$ の項が打ち消し合い、残りを $\dot{q}$ でくくると

$$
\frac{dE}{dt} = \dot{q}\left(\frac{d}{dt}\frac{\partial L}{\partial \dot{q}} - \frac{\partial L}{\partial q}\right) - \frac{\partial L}{\partial t}
$$

になります。かっこの中はラグランジュの方程式から 0 なので、$\dfrac{dE}{dt} = -\dfrac{\partial L}{\partial t}$ です。$L$ が $t$ を直接含まなければ、$E$ は保存します。$L$ の形を決めずに、SymPy で確かめます。

```python
Q, Qd, Qdd = sp.symbols('q qdot qddot')     # q、q'、q'' を別々の変数として表す記号
L_gen = sp.Function('L')(Q, Qd, t)           # まだ形を決めていない L(q, q', t)

def d_dt(expr):
    """運動に沿って t で微分する（連鎖律）：d/dt = q' ∂/∂q + q'' ∂/∂q' + ∂/∂t"""
    return sp.diff(expr, Q) * Qd + sp.diff(expr, Qd) * Qdd + sp.diff(expr, t)

E_gen = Qd * sp.diff(L_gen, Qd) - L_gen
lagrange_eq = d_dt(sp.diff(L_gen, Qd)) - sp.diff(L_gen, Q)     # 運動に沿えば 0
print("差 =", sp.simplify(d_dt(E_gen) - (Qd * lagrange_eq - sp.diff(L_gen, t))))
```

差は 0 で、式が正しいと分かります。

では、この $E$ は何でしょうか。$L = \frac{1}{2}m\dot{q}^2 - V(q)$ なら、$\dot{q}\,\partial L/\partial \dot{q} = m\dot{q}^2$ なので、$E = m\dot{q}^2 - \frac{1}{2}m\dot{q}^2 + V = \frac{1}{2}m\dot{q}^2 + V = T + V$、つまり **ふつうのエネルギー** です。座標が2つ以上なら、座標ごとの $\dot{q}_i\,\partial L/\partial \dot{q}_i$ を全部足してから $L$ を引きます。振り子と、極座標の中心力でも確かめます。

```python
def energy_function(L, coords):
    """E = Σ q_i' ∂L/∂q_i' − L"""
    return sp.simplify(sum(q.diff(t) * sp.diff(L, q.diff(t)) for q in coords) - L)

ell_s, GM_s = sp.symbols('ell GM', positive=True)
th = sp.Function('theta')(t)
r = sp.Function('r')(t)
phi = sp.Function('phi')(t)
L_pend = sp.Rational(1, 2) * m_s * ell_s**2 * th.diff(t)**2 + m_s * g_s * ell_s * sp.cos(th)
L_central = sp.Rational(1, 2) * m_s * (r.diff(t)**2 + r**2 * phi.diff(t)**2) + GM_s * m_s / r
print("振り子    ：E =", energy_function(L_pend, [th]))
print("中心力    ：E =", energy_function(L_central, [r, phi]))
```

どちらも「運動エネルギー + 位置エネルギー」になりました。振り子では $\frac{1}{2}m\ell^2\dot{\theta}^2 - mg\ell\cos\theta$（支点の高さを位置エネルギーの 0 にとった $T + V$）、中心力では $\frac{1}{2}m(\dot{r}^2 + r^2\dot{\varphi}^2) - GMm/r$ です。

この回の例のように、座標の選び方が時間によらず（動く台や回る板に乗った座標ではなく）、$T$ が速度について2次の項だけでできていて（$\dot{q}^2$ や $\dot{q}_1\dot{q}_2$ の形の項だけで、速度の1次の項や速度を含まない項が無い）、$V$ が速度を含まないときは、いつも $E = T + V$ になります（座標が2つ以上でもそうなることは、結果だけ使います）。この条件が成り立たないとき（たとえば、決まった速さで回される輪に通した玉を、輪の上の角度で表すとき）は、$E$ は $T + V$ と違う量になります。それでも、$L$ が時刻を直接含まなければ $E$ は保存します。$E$ は、第8回「ハミルトニアンとハミルトンの方程式」で、名前を変えて主役になります。

先ほどのハレー彗星の計算で、エネルギー（1 kg あたり $\frac{1}{2}v^2 - GM/r$）も保存しているかを見ます。

```python
E_h = 0.5 * (vxh**2 + vyh**2) - GM_sun / rh      # 1 kg あたりのエネルギー [au^2/年^2]
KE_h = 0.5 * (vxh**2 + vyh**2)
print(f"運動エネルギー：最大 {KE_h.max():.1f}、最小 {KE_h.min():.3f} au^2/年^2")
print(f"エネルギーの和：最初 {E_h[0]:.6f}、相対的なずれの最大 {np.max(np.abs(E_h - E_h[0]) / abs(E_h[0])):.1e}")
print(f"楕円の軌道の式 −GM/(2a) = {-GM_sun / (2 * a_h):.6f} au^2/年^2")
```

運動エネルギーは 1 周の間に数千倍も変わりますが、和は一定で、楕円の軌道の式 $-GM/(2a)$（結果だけ使います）とも合います。$L$ が時刻を含まないからです。

## 対称性が破れると保存しない：時間で硬さが変わるばね

時間をずらす対称性が破れた例を見ます。ばね定数が時間とともに $k(t) = k_0\left(1 + \varepsilon\sin\Omega t\right)$ と変わるばねを考えます（だれかがばねを外から細工して、硬さを周期的に変えている、と思ってください）。

$$
L = \frac{1}{2}m\dot{x}^2 - \frac{1}{2}k(t)\,x^2
$$

は $t$ を直接含むので、エネルギー $E = \frac{1}{2}m\dot{x}^2 + \frac{1}{2}k(t)x^2$ は保存しないはずです。しかも、変わり方まで分かっています。$\dfrac{\partial L}{\partial t} = -\dfrac{1}{2}\dfrac{dk}{dt}x^2$ なので

$$
\frac{dE}{dt} = -\frac{\partial L}{\partial t} = \frac{1}{2}\frac{dk}{dt}\,x^2
$$

です。ばねが伸びている（$x^2$ が大きい）ときに硬くすると、エネルギーが増えます。$m = 1$ kg、$k_0 = 10$ N/m（ふつうの角振動数 $\omega_0 = \sqrt{k_0/m} \approx 3.16$ rad/s）、$\varepsilon = 0.1$（硬さを ±10 % 変える）とし、硬さを変える速さ $\Omega$ を $\omega_0$ のちょうど2倍にします（1往復の間に2回硬くする）。比べるために、硬さが変わらないばね（$\varepsilon = 0$）も解きます。上の式を確かめるため、$\frac{1}{2}\frac{dk}{dt}x^2$ を時間で積み上げた量 $W$ も一緒に解きます。

```python
m_k, k0 = 1.0, 10.0                  # 質量 [kg]、もとのばね定数 [N/m]
w0 = np.sqrt(k0 / m_k)               # ふつうの角振動数 [rad/s]

def make_rhs_k(eps, Omega):
    """硬さが k(t) = k0 (1 + eps sin(Ω t)) と変わるばね。s = [x, v, W]、W は (1/2)(dk/dt) x^2 を積み上げた量"""
    def rhs(t_, s):
        x_, v_, W_ = s
        k = k0 * (1 + eps * np.sin(Omega * t_))
        dk = k0 * eps * Omega * np.cos(Omega * t_)
        return [v_, -k * x_ / m_k, 0.5 * dk * x_**2]
    return rhs

t_eval = np.linspace(0, 30, 3001)
plt.figure(figsize=(8, 4))
for eps in [0.0, 0.1]:
    sol = solve_ivp(make_rhs_k(eps, 2 * w0), [0, 30], [0.1, 0.0, 0.0], t_eval=t_eval, rtol=1e-9, atol=1e-12)
    xk, vk, Wk = sol.y
    k_t = k0 * (1 + eps * np.sin(2 * w0 * sol.t))
    E_k = 0.5 * m_k * vk**2 + 0.5 * k_t * xk**2
    plt.semilogy(sol.t, E_k, label=f"ε = {eps}")
    print(f"ε = {eps}：E は {E_k[0]:.4f} J から {E_k[-1]:.4f} J（{E_k[-1] / E_k[0]:.1f} 倍）、"
          f"E − E(0) と W の差の最大 {np.max(np.abs(E_k - E_k[0] - Wk)):.1e} J")
plt.xlabel("時間 t [s]")
plt.ylabel("エネルギー E [J]（対数の目盛り）")
plt.title("硬さが時間で変わるばねでは、エネルギーは保存しない")
plt.legend()
plt.grid(True, which="both", alpha=0.4)
plt.show()
```

硬さが変わらないばね（$\varepsilon = 0$）では、エネルギーは 0.05 J のまま一定です。硬さを ±10 % 変えるばねでは、30 秒でエネルギーが 100 倍以上に増えます。そして、エネルギーの増えた分 $E - E(0)$ は、$\frac{1}{2}\frac{dk}{dt}x^2$ を積み上げた $W$ と、10⁻⁷ J 程度より小さい違いで一致し、$dE/dt = -\partial L/\partial t$ が確かめられます。増えたエネルギーは、ばねの硬さを変えている「外の誰か」がした仕事から来ています。外から時間とともに変わる働きかけがあると、時間をずらす対称性が破れて、エネルギーは保存しません。

ブランコの立ちこぎも、似たしくみで説明されます。1往復の間に2回、体を上げ下げして振り子の長さ（重心の位置）を変えると、振れがだんだん大きくなります。こぐ人が、そのたびに仕事をしているのです。このように、振動するものの性質（ばねの硬さや振り子の長さ）を周期的に変えて揺れを育てることを **パラメータ励振** と呼びます。一番よく育つのは、性質を振動のちょうど2倍の速さ（$\Omega = 2\omega_0$ のごく近く）で変えるときです。

### やってみよう

`make_rhs_k(eps, 2 * w0)` の `2 * w0` を `1.3 * w0` に変えると、エネルギーはどうなるでしょうか。保存はしませんが、30 秒で 100 倍に増えるでしょうか。

## ネーターの定理

ここまでの3つの例を表にまとめます。

| $L$ を変えない操作（対称性） | 保存する量 | 破れる例（保存しない） |
|---|---|---|
| 場所をずらす | その向きの運動量 | 重力のある所の上下方向、壁につないだばね |
| 回す | 角運動量 | 中心からずれた向きの力 |
| 時間をずらす | エネルギー | 時間で硬さが変わるばね |

この対応を一般に述べたのが、**ネーターの定理** です。ここでは、座標をずらす対称性の場合を、高校の微分（連鎖律と積の微分）で示します。

座標 $q_1, q_2, \dots$ を、小さな数 $\varepsilon$ を使って $q_i \to q_i + \varepsilon K_i$ と少しずらす操作を考えます（$K_i$ は、各座標をどの向きにどれだけずらすかを決める、座標の関数です）。速度は $\dot{q}_i \to \dot{q}_i + \varepsilon \dot{K}_i$ と変わります。この操作で $L$ が（$\varepsilon$ の1次で）変わらないとすると

$$
0 = \sum_i\left(\frac{\partial L}{\partial q_i}K_i + \frac{\partial L}{\partial \dot{q}_i}\dot{K}_i\right)
$$

です。ラグランジュの方程式で $\dfrac{\partial L}{\partial q_i}$ を $\dfrac{d}{dt}\dfrac{\partial L}{\partial \dot{q}_i}$ に置き換えると、積の微分の形になり

$$
0 = \frac{d}{dt}\sum_i \frac{\partial L}{\partial \dot{q}_i}K_i, \qquad \text{つまり}\qquad Q = \sum_i p_i K_i = (\text{一定})
$$

となります。**$L$ を変えない連続的な操作（いくらでも小さくできる操作）が1つあるごとに、保存する量 $Q$ が1つ見つかる**、というのがネーターの定理です。「連続的な」が大事です。上の証明は、$\varepsilon$ を小さくした1次の変化を使ったので、鏡に映す（$x \to -x$）のような、少しだけ行うことができない操作には使えません。

- 2台の台車を一緒にずらす：$K_1 = K_2 = 1$ なので、$Q = p_1 + p_2$（運動量の和）
- 原点のまわりに小さな角 $\varepsilon$ だけ回す：$x \to x - \varepsilon y$、$y \to y + \varepsilon x$ なので、$K_x = -y$、$K_y = x$ で、$Q = -yp_x + xp_y = m(x\dot{y} - y\dot{x})$（角運動量）

回す操作で、太陽の引力の $L$ が本当に変わらないことを SymPy で確かめます。比べるために、太陽の引力に一様な力（横向き、1 kg あたり $F$）を加えた $L$ も調べます。

```python
X, Y, Xd, Yd, eps_s, F_s = sp.symbols('x y xdot ydot epsilon F')
L_kepler = sp.Rational(1, 2) * m_s * (Xd**2 + Yd**2) + GM_s * m_s / sp.sqrt(X**2 + Y**2)
L_pushed = L_kepler + m_s * F_s * X           # 横向きの一様な力 F（1 kg あたり）を加えた場合

# simultaneous=True は、置き換えを順番にではなく一度に行う指定（置き換えた後の文字を、もう一度置き換えないため）
rotate = {X: X - eps_s * Y, Y: Y + eps_s * X, Xd: Xd - eps_s * Yd, Yd: Yd + eps_s * Xd}
for name, L_ in [("太陽の引力だけ", L_kepler), ("一様な力も加えた", L_pushed)]:
    dL = sp.diff(L_.subs(rotate, simultaneous=True), eps_s).subs(eps_s, 0)   # ε の1次の変化
    print(f"{name}：回したときの L の変化（ε の係数） =", sp.simplify(dL))

Q_rot = sp.diff(L_kepler, Xd) * (-Y) + sp.diff(L_kepler, Yd) * X
print("保存する量 Q =", sp.factor(Q_rot))
```

太陽の引力だけなら変化は 0 で、保存する量 $Q = m(x\dot{y} - y\dot{x})$ が出てきます。一様な力を加えると、回したときに $L$ が $-mFy\,\varepsilon$ だけ変わるので、角運動量は保存しません（一様な力は「横」という向きを特別扱いするので、回す対称性を破ります）。

一般の形のネーターの定理では、$L$ がまったく変わらない場合だけでなく、ある量 $\Lambda$ の時間微分の分だけ変わる（$L \to L + \varepsilon\,\dfrac{d\Lambda}{dt}$）ときも、保存する量があります。上と同じ計算で $\dfrac{d}{dt}\sum_i p_iK_i = \dfrac{d\Lambda}{dt}$ となるので、$Q = \sum_i p_iK_i - \Lambda$ が保存します。時間をずらす操作はこの形です。運動を $\varepsilon$ だけ早める（$q_i(t) \to q_i(t + \varepsilon)$、つまり $K_i = \dot{q}_i$）と、$L$ が時刻を直接含まなければ、$L$ は $\varepsilon\,\dfrac{dL}{dt}$ だけ変わります（$\Lambda = L$）。すると $Q = \sum_i \dot{q}_i\,\partial L/\partial \dot{q}_i - L = E$ が保存し、前の節のエネルギーが出てきます。

### エミー・ネーター

エミー・ネーター（1882〜1935）は、ドイツの数学者です。1915 年ごろ、ゲッティンゲン大学の数学者ダフィット・ヒルベルトとフェリックス・クラインに招かれ、アインシュタインの一般相対性理論の中でエネルギーの保存がどうなるか、という問題に取り組みました。その中で、対称性と保存する量の関係を一般に示し、1918 年に論文「不変な変分問題」（ドイツ語で Invariante Variationsprobleme）として発表しました。これがネーターの定理です。

当時のドイツでは女性が大学で教える資格を得るのが難しく、ネーターがその資格を得たのは 1919 年でした。1933 年、ナチスの政権によって大学を追われ、アメリカのブリンマー大学に移りましたが、1935 年に亡くなりました。数学では、抽象代数学（数の計算の決まりそのものを調べる分野）を大きく作り変えた人として知られています。

ネーターの定理は、いまの物理の考え方の土台になっています。物理学者は、新しい現象を調べるとき「どんな対称性があるか」を先に考え、そこから保存する量を見つけます。電気の量（電荷）が保存することも、量子力学の中のある対称性と結びついています（この教材の範囲を超えるので、名前だけにします）。

## 実例：フィギュアスケートのスピンとこまの軸

フィギュアスケートの選手が、その場でくるくる回るスピンを考えます。氷の摩擦はとても小さく、重力はまっすぐ下向きに働くので、縦の軸のまわりに回しても状況は変わりません。だから、縦の軸のまわりの角運動量 $I\omega$（$I$ は回りにくさを表す **慣性モーメント**、$\omega$ は回る角速度）は、ほぼ保存します。慣性モーメントは、質量 $m$ の小さな物が軸から $r$ 離れていれば $mr^2$ で、体のそれぞれの部分の $mr^2$ を足したものです。腕を縮めると $r$ が小さくなるので $I$ が小さくなり、$I\omega$ が一定であるためには $\omega$ が大きくなります。

おおざっぱな模型で、どれくらい速くなるかを計算します。胴体を半径 0.15 m、質量 50 kg の円柱（慣性モーメント $\frac{1}{2}MR^2$。この式は結果だけ使います）、両腕をそれぞれ質量 3.5 kg の小さな物とみなし、腕を広げると軸から 0.45 m、縮めると 0.20 m にあるとします。これらの数は説明のための **仮の値** で、実際の選手の値ではありません。

```python
I_body = 0.5 * 50.0 * 0.15**2              # 胴体の慣性モーメント [kg·m^2]（仮の値）
m_arm = 3.5                                # 片腕の質量 [kg]（仮の値）
I_open = I_body + 2 * m_arm * 0.45**2      # 腕を広げたとき
I_closed = I_body + 2 * m_arm * 0.20**2    # 腕を縮めたとき
f_open = 2.0                               # 腕を広げて 1 秒に 2 回転で回っているとする
f_closed = f_open * I_open / I_closed      # 角運動量 I ω が同じになる回転数
print(f"慣性モーメント：広げたとき {I_open:.2f}、縮めたとき {I_closed:.2f} kg·m^2")
print(f"回転数：1 秒に {f_open:.1f} 回転 → {f_closed:.1f} 回転")
KE_open = 0.5 * I_open * (2 * np.pi * f_open)**2
KE_closed = 0.5 * I_closed * (2 * np.pi * f_closed)**2
print(f"回る運動エネルギー：{KE_open:.0f} J → {KE_closed:.0f} J")
```

腕を縮めるだけで、回転は 2 倍以上の速さになります。一方、回る運動エネルギー $\frac{1}{2}I\omega^2$ は保存せず、2 倍以上に増えます。増えた分は、選手が回りながら腕を内側へ引き寄せる（外へ振られようとする腕を引く）ときに、筋肉がした仕事です。角運動量は保存するのにエネルギーは保存しない、というのは矛盾ではありません。選手の体は、筋肉が力を出して形を変えるので、$L = T - V$ だけで書ける物ではなく、エネルギーは筋肉から出入りします。それでも、縦の軸のまわりに回す対称性は破れていないので、角運動量は保存します。

回るこまも、角運動量で理解できます。宙に投げて回したボールのように、重心のまわりに回そうとする外からの働きを受けないもの（重力は重心に働くので、重心のまわりに回そうとはしません。空気の働きは無視します）は、角運動量の **向き** も保存するので、回転の軸の向きが変わりません。机の上のこまには、重力が軸を倒そうとする働きがあるので、横向きの軸のまわりに回す対称性は破れていて、角運動量の向きは少しずつ変わります。でも、こまが速く回って角運動量が大きいと、その変わり方はゆっくりで、軸はすぐには倒れず、首を振るように回ります（**歳差運動**）。一方、縦の軸のまわりに回しても重力は変わらないので、縦の軸のまわりの角運動量は、摩擦を無視すれば保存します。

最初のサッカーボールも、表にあてはまります。横に蹴り出した方向（横の運動量）は保存し、地球のせいで対称性が破れている縦の方向は保存しません。

## 例題

### 例題1

「回しても変わらない」の節で、ハレー彗星の離心率を `e_h = 0.967` から `e_h = 0.5` に変えて、軌道のセルと「ケプラーの第2法則」のセルを動かしましょう。軌道の形はどう変わりますか。角運動量は一定のままですか。近日点と遠日点のあたりで 1 年に掃く面積は同じですか。確かめたら元に戻しておきましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。楕円の軌道の離心率 e を小さくすると、近日点の距離 a(1 − e) と遠日点の距離 a(1 + e) はどう変わりますか。」

### 例題2

「時間で硬さが変わるばね」の節で、$\varepsilon = 0.1$ のまま、硬さを変える角振動数 $\Omega$ を $1.0\,\omega_0$、$1.5\,\omega_0$、$2.0\,\omega_0$、$2.5\,\omega_0$ と変え、30 秒後のエネルギーが最初の何倍になるかを表にしましょう。エネルギーが大きく育つのは、どの $\Omega$ のときですか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。make_rhs_k(eps, Omega) を for 文の中でいろいろな Omega について呼び、solve_ivp の結果から最後のエネルギーを計算して、最初の値との比を表示するにはどう書けばよいですか。」

### 例題3

長さ $\ell$ の軽いひもに質量 $m$ のおもりをつるし、前後左右どの向きにも振れるようにします（**球面振り子**。円を描くように回すこともできます）。ひもの真下からの角度を $\theta$、真上から見たときの向きの角度を $\varphi$ とすると

$$
L = \frac{1}{2}m\ell^2\left(\dot{\theta}^2 + \sin^2\theta\,\dot{\varphi}^2\right) + mg\ell\cos\theta
$$

です。

1. $L$ に現れない座標はどれですか。それに共役な運動量を SymPy で求めましょう。それは何を表していますか
2. $m = 1$ kg、$\ell = 1$ m、最初に $\theta = 0.5$ rad、$\dot{\theta} = 0$、$\varphi = 0$、$\dot{\varphi} = 2$ rad/s として、`make_rhs` で 10 秒解き、1. の量とエネルギー $E$（`energy_function` で作る）の両方が保存することを確かめましょう

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。SymPy で作った式（θ(t) や φ'(t) を含む）に、solve_ivp で求めた数の配列を入れて計算するには、どうすればよいですか。」

### 例題4

「ネーターの定理」の節の SymPy の計算では、太陽の引力に横向きの一様な力 $F$ を加えると、回したときに $L$ が変わりました。

1. このとき、角運動量とエネルギーのそれぞれが保存するかどうかを、$L$ を見て予想しましょう（$L$ は時刻を含みますか）
2. `kepler` を真似て、1 kg あたり横向きに $F = 2$ au/年² の力を加えた運動方程式を作り、最初に $(x, y) = (1, 0)$ au、$(v_x, v_y) = (0, 2\pi)$ au/年（地球のような円に近い軌道）で 3 年分解きましょう。角運動量 $x v_y - y v_x$ と、エネルギー $\frac{1}{2}v^2 - GM/r - Fx$ の変わり方を描いて、予想と比べましょう

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。一様な力 F が x の向きに働くとき、その位置エネルギーは x を使ってどう書けますか。符号に自信がありません。」

## この回のポイント

- $L$ にある座標 $q$ が現れない（循環座標）と、それに共役な運動量 $p_q = \partial L/\partial \dot{q}$ が保存する。ラグランジュの方程式の右辺が 0 になるだけの、短い理由である
- ネーターの定理：$L$ を変えない操作（対称性）があると、保存する量がある。場所をずらす → 運動量、回す → 角運動量（ケプラーの第2法則）、時間をずらす → エネルギー $E = \sum \dot{q}_i\,\partial L/\partial \dot{q}_i - L$（ふつうは $T + V$）
- 対称性が破れると、対応する量は保存しない（地球の重力のもとでの縦の運動量、壁につないだばね、時間で硬さが変わるばね）。数値で解いたときは、保存するはずの量のずれで答えの確かさを確かめられる

## 解答

### 例題1の解答

`e_h = 0.5` にして、2つのセル（軌道と、ケプラーの第2法則）を動かします。表示される主な数は次のとおりです。

```python
e_h = 0.5
q_h = a_h * (1 - e_h)
v_peri = np.sqrt(GM_sun * (1 + e_h) / q_h)
sol_h = solve_ivp(kepler, [0, period], [q_h, 0.0, 0.0, v_peri], t_eval=t_eval_h, rtol=1e-10, atol=1e-13)
xh, yh, vxh, vyh = sol_h.y
h = xh * vyh - yh * vxh
print(f"近日点 {q_h:.1f} au、遠日点 {a_h * (1 + e_h):.1f} au")
print(f"角運動量の相対的なずれの最大 = {np.max(np.abs(h - h[0])) / h[0]:.1e}")
print(f"近日点の後の 1 年：{swept_area(0, 1):.3f} au^2、遠日点のあたりの 1 年：{swept_area(period / 2 - 0.5, period / 2 + 0.5):.3f} au^2")

# 元に戻しておく
e_h = 0.967
q_h = a_h * (1 - e_h)
v_peri = np.sqrt(GM_sun * (1 + e_h) / q_h)
sol_h = solve_ivp(kepler, [0, period], [q_h, 0.0, 0.0, v_peri], t_eval=t_eval_h, rtol=1e-10, atol=1e-13)
xh, yh, vxh, vyh = sol_h.y
h = xh * vyh - yh * vxh
rh = np.hypot(xh, yh)
```

軌道は近日点 8.9 au、遠日点 26.7 au の、丸みのある楕円になります。長半径は同じなので、周期は変わりません（ケプラーの第3法則で、周期は長半径だけで決まります）。角運動量は一定のままで、1 年に掃く面積も近日点と遠日点のあたりで同じ（約 11.5 au²。離心率 0.967 のときの約 3.37 au² より大きい）です。離心率を変えても、太陽の引力が向きによらないことは変わらないので、角運動量は保存します。軌道が丸いほど同じ長半径での角運動量は大きく、掃く面積も大きくなります。

### 例題2の解答

```python
t_eval_k = np.linspace(0, 30, 3001)
for ratio in [1.0, 1.5, 2.0, 2.5]:
    sol = solve_ivp(make_rhs_k(0.1, ratio * w0), [0, 30], [0.1, 0.0, 0.0], t_eval=t_eval_k, rtol=1e-9, atol=1e-12)
    xk, vk, Wk = sol.y
    k_t = k0 * (1 + 0.1 * np.sin(ratio * w0 * sol.t))
    E_k = 0.5 * m_k * vk**2 + 0.5 * k_t * xk**2
    print(f"Ω = {ratio:.1f} ω0：30 秒後の E / E(0) = {E_k[-1] / E_k[0]:7.2f}、途中の最大 {E_k.max() / E_k[0]:7.2f}、最小 {E_k.min() / E_k[0]:.2f}")
```

$\Omega = 2\omega_0$ のときだけ、エネルギーが 100 倍を超えて大きく育ちます。ほかの $\Omega$ では、エネルギーは保存しない（硬さが変わるので $E$ は細かく上下する）ものの、1 から大きく離れずに上がったり下がったりするだけです。ばねが大きく伸びたり縮んだりしているときに硬くし、真ん中を通るときに柔らかく戻す、というリズムがそろうのが $\Omega = 2\omega_0$（のごく近く）で、そのとき外から入る仕事 $\frac{1}{2}\frac{dk}{dt}x^2$ が毎回同じ向き（増える向き）にたまっていきます。

### 例題3の解答

```python
th_s = sp.Function('theta')(t)
ph_s = sp.Function('phi')(t)
L_sph = (sp.Rational(1, 2) * m_s * ell_s**2 * (th_s.diff(t)**2 + sp.sin(th_s)**2 * ph_s.diff(t)**2)
         + m_s * g_s * ell_s * sp.cos(th_s))
print("∂L/∂φ =", sp.diff(L_sph, ph_s))
p_phi = sp.diff(L_sph, ph_s.diff(t))
E_sph = energy_function(L_sph, [th_s, ph_s])
print("p_φ =", p_phi)
print("E =", E_sph)

vals_sph = {m_s: 1.0, ell_s: 1.0, g_s: g}
rhs_sph = make_rhs(L_sph, [th_s, ph_s], vals_sph)
t_eval_s = np.linspace(0, 10, 1001)
sol = solve_ivp(rhs_sph, [0, 10], [0.5, 0.0, 0.0, 2.0], t_eval=t_eval_s, rtol=1e-10, atol=1e-12)
conserved = to_numeric([p_phi, E_sph], [th_s, ph_s], vals_sph)    # p_φ と E を数で計算する関数
pp, EE = np.array(conserved(sol.y[:2], sol.y[2:]))

fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
axes[0].plot(sol.t, sol.y[0])
axes[0].set_ylabel("θ [rad]")
axes[1].plot(sol.t, pp)
axes[1].set_ylabel("p_φ [kg·m²/s]")
axes[2].plot(sol.t, EE)
axes[2].set_ylabel("E [J]")
for ax in axes:
    ax.set_xlabel("時間 t [s]")
    ax.grid(True)
plt.tight_layout()
plt.show()
print(f"p_φ のずれの最大 {np.ptp(pp):.1e} kg·m^2/s、E のずれの最大 {np.ptp(EE):.1e} J")
```

1. $L$ に $\varphi$ は現れないので、$\varphi$ が循環座標です。共役な運動量は $p_\varphi = m\ell^2\sin^2\theta\,\dot{\varphi}$ で、真下を通る縦の軸のまわりの角運動量です（$\ell\sin\theta$ が縦の軸からの距離）。真上から見て、どの向きに回しても重力は変わらない（縦の軸のまわりに回す対称性）から保存します。
2. $\theta$ は 0.5 rad と約 0.30 rad の間を行き来し（おもりが軸に近づいたり離れたりする）、そのとき $\dot{\varphi}$ も 2 rad/s と約 5.3 rad/s の間で変わりますが、$p_\varphi$（約 0.46 kg·m²/s）と $E$ はどちらも 10⁻⁹ 程度より小さいずれで一定です。$L$ は時刻を含まないので、$E$ も保存します。軸に近づくと速く回るのは、フィギュアスケートのスピンと同じしくみです。

### 例題4の解答

1. $L$ は時刻を含まないので、エネルギー（一様な力の位置エネルギー $-Fx$ を入れたもの）は保存すると予想できます。回す対称性は破れているので、角運動量は保存しないと予想できます
2. 一様な力が $x$ の向きに $F$ なら、その位置エネルギーは $-Fx$ です（$-\dfrac{d}{dx}(-Fx) = F$）

```python
F_push = 2.0      # 1 kg あたりの一様な力 [au/年^2]

def kepler_pushed(t_, s):
    x_, y_, vx_, vy_ = s
    r3 = (x_**2 + y_**2)**1.5
    return [vx_, vy_, -GM_sun * x_ / r3 + F_push, -GM_sun * y_ / r3]

t_eval_p = np.linspace(0, 3, 3001)
sol = solve_ivp(kepler_pushed, [0, 3], [1.0, 0.0, 0.0, 2 * np.pi], t_eval=t_eval_p, rtol=1e-10, atol=1e-13)
x_, y_, vx_, vy_ = sol.y
h_p = x_ * vy_ - y_ * vx_
E_p = 0.5 * (vx_**2 + vy_**2) - GM_sun / np.hypot(x_, y_) - F_push * x_

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(sol.t, h_p)
axes[0].set_ylabel("角運動量 [au²/年]")
axes[1].plot(sol.t, E_p)
axes[1].set_ylabel("エネルギー [au²/年²]")
for ax in axes:
    ax.set_xlabel("時間 t [年]")
    ax.grid(True)
plt.tight_layout()
plt.show()
print(f"角運動量：最初 {h_p[0]:.3f}、最大 {h_p.max():.3f}、最小 {h_p.min():.3f} au^2/年")
print(f"エネルギーの相対的なずれの最大 {np.max(np.abs(E_p - E_p[0])) / abs(E_p[0]):.1e}")
```

予想どおり、エネルギーは 10⁻⁹ 程度のずれで保存し、角運動量は最初の値 $2\pi \approx 6.28$ au²/年 から、増えたり減ったりを繰り返しながら、3 年で約 1.08 au²/年 まで減っていきます（軌道がだんだん細長くなり、3 年目には太陽に 0.1 au ほどまで近づくようになります）。一様な力は、太陽に近い所でも遠い所でも同じ向きに押すので、太陽のまわりに回すと $L$ が変わり、回す対称性が破れているからです。一方、時刻をずらしても力は同じなので、エネルギーは保存します。「どの対称性が残り、どれが破れたか」を見れば、何が保存するかを計算の前に言い当てられます。

次の回：第8回「ハミルトニアンとハミルトンの方程式」
