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

# 教材9「解析力学」第5回　ラグランジュの方程式で振り子やばねを解く

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/9_analytical_mechanics/05_lagrange_equations.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

**この回でできるようになること**

- 「座標を選ぶ → $T$ と $V$ を書く → $L = T - V$ → SymPy で方程式を出す → `solve_ivp` で数値で解く」の5つの手順で、ばね・振り子・ばねでつった振り子・動く斜面の上を滑る物を解ける
- 数値で解いた答えを、精度（`rtol`）を変える・エネルギーが保存するかを見る、の2つで確かめられる
- 振り子の振れ幅が大きいと周期が伸びることを数値で示し、小さい振れの近似 $2\pi\sqrt{\ell/g}$ がどこまで使えるかを言える

**先に済ませておく回**：第4回「最小作用の原理とラグランジアン」（$L = T - V$ と、ラグランジュの方程式 $\dfrac{d}{dt}\dfrac{\partial L}{\partial \dot{q}} = \dfrac{\partial L}{\partial q}$ がどんな座標 $q$ でも使えること、を使います）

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
from scipy.special import ellipk   # 振り子の周期の正確な式に使う（後で説明します）
from sympy.calculus.euler import euler_equations

g = const.g  # 標準の重力加速度 9.80665 m/s^2（scipy.constants の値）
```

第4回では、作用 $S = \int (T - V)\,dt$ が停留する道が、ラグランジュの方程式

$$
\frac{d}{dt}\left(\frac{\partial L}{\partial \dot{q}}\right) = \frac{\partial L}{\partial q}, \qquad L = T - V
$$

を満たすこと、そしてこの式が、$x$ でも角度 $\theta$ でも極座標の $r$ でも、どんな座標 $q$ でも同じ形で使えることを見ました。

この回は、この式を **道具として使いこなす** 回です。第1回では振り子の運動方程式を AI に出してもらって確かめましたが、ここでは、どんな問題でも同じ順番で解ける **手順** として身につけます。題材は、ばね、振り子、ばねでつった振り子、動く斜面の上を滑る物です。後になるほど、力で考えると面倒な問題になります。

## 解く手順：5つの段

ラグランジュの方程式で運動を解くときは、いつも次の順番で進めます。

1. **座標を選ぶ**：物の位置を決めるのに要る数（**一般化座標** と呼びます）を選ぶ。振り子なら角度 $\theta$ 1つ、平面の上を自由に動く物なら2つ。動ける道が決まっている（拘束がある）ときは、その分だけ数が減る
2. **$T$ と $V$ を書く**：物の位置（$x, y$）を選んだ座標で書き、時間で微分して速さの2乗を作り、$T = \frac{1}{2}m(\dot{x}^2 + \dot{y}^2)$ にする。位置エネルギー $V$ も選んだ座標で書く
3. **$L = T - V$ を作る**
4. **方程式を出す**：座標1つにつき1本、ラグランジュの方程式を書き、加速度（$\ddot{q}$）について解く。この回では SymPy に任せる
5. **数値で解いて確かめる**：`solve_ivp` で解き、精度を変えても答えが変わらないか、エネルギー $T + V$ が保存するかを見る

段4と段5は、どの問題でも同じ作業です。そこで、この2つを関数にしておきます。少し長いですが、中でしていることは「SymPy でラグランジュの方程式を出す」「加速度について解く」「数を入れられる Python の関数に直す」の3つだけです。

```python
t = sp.symbols('t')

def equations_of_motion(L, coords):
    """ラグランジアン L と座標のリスト coords から、各座標の加速度 q'' の式を返す（段4）"""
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
    """solve_ivp に渡す関数を作る（段5の準備）。状態は s = [座標..., 速度...]"""
    acc = to_numeric(equations_of_motion(L, coords), coords, values)
    n = len(coords)
    def rhs(t_, s):
        q, v = s[:n], s[n:]
        return [*v, *acc(q, v)]       # 座標の変わり方 = 速度、速度の変わり方 = 加速度
    return rhs
```

`to_numeric` で「先に速度を置き換える」理由を書いておきます。SymPy の中では、速度 $\dot{x}$ は `Derivative(x(t), t)`（「$x(t)$ を $t$ で微分したもの」）という形をしていて、中に $x(t)$ を含んでいます。もし先に $x(t)$ を文字 `q0` に置き換えると、$\dot{x}$ の中の $x(t)$ まで置き換わって `Derivative(q0, t)`（「ただの文字 `q0` を $t$ で微分したもの」）という意味の無い式が残り、数を入れる関数にできません。そこで、まず $\dot{x}$ を丸ごと文字 `v0` に置き換え、その後で残った $x(t)$ を `q0` に置き換えます。`sp.lambdify` は、第2回でも使った、SymPy の式を数を入れられる Python の関数に変える命令です。

`solve_ivp` は、加速度を直接は扱えず、「今の状態から、状態の変わり方を返す関数」を必要とします。そこで、状態を「座標と速度を並べたもの」にし、「座標の変わり方は速度、速度の変わり方は加速度」と返します。`make_rhs` はその関数を作ります（`[*v, *acc(q, v)]` の `*` は、並びの中身を取り出す書き方で、速度と加速度を1つのリストに並べています）。

## ばね：水平と鉛直

まず一番簡単な例で、手順を一通り回します。質量 $m = 0.2$ kg のおもりを、ばね定数 $k = 20$ N/m のばねにつなぎ、なめらかな床の上で水平に動かします。

1. 座標：ばねが自然の長さのときの位置からのずれ $x$
2. $T = \frac{1}{2}m\dot{x}^2$、$V = \frac{1}{2}kx^2$
3. $L = \frac{1}{2}m\dot{x}^2 - \frac{1}{2}kx^2$

```python
m_s, k_s, g_s = sp.symbols('m k g', positive=True)
x = sp.Function('x')(t)

T_h = sp.Rational(1, 2) * m_s * x.diff(t)**2
V_h = sp.Rational(1, 2) * k_s * x**2
print("x'' =", equations_of_motion(T_h - V_h, [x])[0])
```

4. 方程式は $\ddot{x} = -\dfrac{k}{m}x$、つまり $m\ddot{x} = -kx$ です。教材2「力学」で、力（ばねの力 $-kx$）から出したものと同じです。

5. 数値で解きます。5 cm 引っ張って静かに放すと、答えは式で $x = A\cos\omega t$（$A = 0.05$ m、$\omega = \sqrt{k/m} = 10$ rad/s、周期 $2\pi/\omega \approx 0.628$ s）と分かっているので、数値の答えと比べられます。精度 `rtol`（`solve_ivp` に伝える「相対的な許容誤差」。小さいほど細かく解く）を3通りに変えます。

```python
vals_h = {m_s: 0.2, k_s: 20.0}           # 質量 [kg]、ばね定数 [N/m]
rhs_h = make_rhs(T_h - V_h, [x], vals_h)
energy_h = to_numeric([T_h + V_h], [x], vals_h)   # エネルギー T + V [J] を計算する関数

A, omega = 0.05, np.sqrt(20.0 / 0.2)     # 振幅 [m]、角振動数 [rad/s]
t_eval = np.linspace(0, 3, 601)
for rtol in [1e-3, 1e-6, 1e-9]:
    sol = solve_ivp(rhs_h, [0, 3], [A, 0.0], t_eval=t_eval, rtol=rtol, atol=rtol * 1e-3)
    err = np.max(np.abs(sol.y[0] - A * np.cos(omega * sol.t)))
    E = np.array([energy_h(sol.y[:1, i], sol.y[1:, i])[0] for i in range(len(sol.t))])
    print(f"rtol = {rtol:.0e}：式とのずれの最大 = {err:.1e} m、エネルギーの相対的なずれの最大 = {np.max(np.abs(E / E[0] - 1)):.1e}")

plt.figure(figsize=(7, 3.5))
plt.plot(sol.t, sol.y[0] * 100, label="数値（rtol = 1e-9）")
plt.plot(sol.t, A * np.cos(omega * sol.t) * 100, "k:", lw=2, label="式 A cos ωt")
plt.xlabel("時間 t [s]")
plt.ylabel("ずれ x [cm]")
plt.title("水平のばね（m = 0.2 kg、k = 20 N/m）")
plt.legend()
plt.grid(True)
plt.show()
```

`rtol` を小さくするほど、式とのずれもエネルギーのずれも小さくなります。`rtol = 1e-3` では 3 秒の間に 0.4 mm ほどずれ、エネルギーも千分の1ほど変わりますが、`1e-9` なら式とほぼぴったりです。**精度を変えても答えが変わらなくなったら、数値の答えを信じてよい** というのが、数値で解くときの確かめ方です。

### 鉛直のばね：重力は V に足すだけ

同じばねを天井からつるし、おもりを上下に動かします。力で考えるなら、ばねの力と重力を両方書きます。ラグランジュの方程式では、**位置エネルギーに重力の分を足すだけ** です。

1. 座標：ばねが自然の長さのときのおもりの位置から、**下向き** に測ったずれ $y$
2. $T = \frac{1}{2}m\dot{y}^2$。$V$ はばねの $\frac{1}{2}ky^2$ と、重力の分です。下に $y$ 動くと高さが $y$ 下がるので、重力の位置エネルギーは $-mgy$（自然の長さの位置を 0）。合わせて $V = \frac{1}{2}ky^2 - mgy$
3. $L = T - V$

```python
y = sp.Function('y')(t)
T_v = sp.Rational(1, 2) * m_s * y.diff(t)**2
V_v = sp.Rational(1, 2) * k_s * y**2 - m_s * g_s * y    # ばね + 重力（下向きに y）
print("y'' =", equations_of_motion(T_v - V_v, [y])[0])
```

4. 方程式は $\ddot{y} = g - \dfrac{k}{m}y$ です。加速度が 0 になる **つりあいの位置** は $y_\mathrm{eq} = mg/k$ で、$m = 0.2$ kg、$k = 20$ N/m なら約 9.8 cm です。

5. 自然の長さの位置（$y = 0$）で静かに放して、数値で解きます。

```python
vals_v = {m_s: 0.2, k_s: 20.0, g_s: g}
rhs_v = make_rhs(T_v - V_v, [y], vals_v)
sol_v = solve_ivp(rhs_v, [0, 3], [0.0, 0.0], t_eval=t_eval, rtol=1e-9, atol=1e-12)
y_eq = 0.2 * g / 20.0

plt.figure(figsize=(7, 3.5))
plt.plot(sol_v.t, sol_v.y[0] * 100, label="鉛直のばね（y = 0 から放す）")
plt.axhline(y_eq * 100, color="gray", ls="--", label=f"つりあいの位置 mg/k = {y_eq * 100:.1f} cm")
plt.plot(t_eval, (y_eq - y_eq * np.cos(omega * t_eval)) * 100, "k:", lw=2, label="水平のばねと同じ周期の振動")
plt.gca().invert_yaxis()                 # 下向きを正にしたので、グラフも下を正に
plt.xlabel("時間 t [s]")
plt.ylabel("下向きのずれ y [cm]")
plt.title("鉛直のばね：つりあいの位置を中心に、同じ周期で振動する")
plt.legend(fontsize=9)
plt.grid(True)
plt.show()
```

おもりは、つりあいの位置 9.8 cm を中心に、0 cm と 19.6 cm の間を振動します。周期は水平のばねと同じ約 0.628 s です。

なぜ同じ周期になるかも、$L$ から分かります。つりあいの位置からのずれ $u = y - y_\mathrm{eq}$ で $V$ を書き直すと

$$
V = \frac{1}{2}k\,y^2 - mgy = \frac{1}{2}k\,u^2 - \frac{(mg)^2}{2k}
$$

となり（右辺を展開すると確かめられます）、最後の項は定数です。第4回の「やってみよう」で試したように、$L$ に定数を足しても方程式は変わらない（定数は微分すると 0 なので、$\partial L/\partial y$ にも $\partial L/\partial \dot{y}$ にも効かない）ので、$u$ について見れば水平のばねとまったく同じ $L$ です。重力は「振動の中心をずらすだけ」で、周期 $2\pi\sqrt{m/k}$ には効きません。

### やってみよう

すぐ上のセルで、`vals_v` の `k_s: 20.0` を `k_s: 80.0` に、`y_eq = 0.2 * g / 20.0` を `y_eq = 0.2 * g / 80.0` に変えて動かしましょう（点線の `omega` は 10 rad/s のままなので、合わなくなります）。つりあいの位置と周期は、それぞれ何分の1になりますか。式 $mg/k$ と $2\pi\sqrt{m/k}$ から予想してから確かめてください。確かめたら両方 `20.0` に戻しておきましょう。

## 振り子：振れ幅が大きいと周期が伸びる

次は振り子です。長さ $\ell = 1.0$ m の軽いひもに、質量 $m = 0.2$ kg のおもりをつるします。ひもはたるまないとします（90 度より大きく傾けて放すと本物のひもはたるむので、軽くて曲がらない棒だと思ってください）。

1. 座標：真下からの振れ角 $\theta$。おもりの位置は $(\ell\sin\theta,\ -\ell\cos\theta)$（支点を原点、上を正）
2. $T$ は、位置を時間で微分して速さの2乗を作ります。$V = mg \times$ 高さ で、一番下を 0 にします
3. $L = T - V$

段2を、頭の中ではなく SymPy で行います。位置さえ書けば、速さの2乗は SymPy が出してくれます。

```python
l_s = sp.symbols('ell', positive=True)
theta = sp.Function('theta')(t)

x_bob = l_s * sp.sin(theta)                  # おもりの横の位置
y_bob = -l_s * sp.cos(theta)                 # おもりの高さ（支点が 0、上が正）
T_p = sp.simplify(sp.Rational(1, 2) * m_s * (x_bob.diff(t)**2 + y_bob.diff(t)**2))
V_p = m_s * g_s * (y_bob + l_s)              # 一番下（y = -ℓ）を 0 にする
print("T =", T_p)
print("V =", V_p)
print("θ'' =", equations_of_motion(T_p - V_p, [theta])[0])
```

$T = \frac{1}{2}m\ell^2\dot{\theta}^2$、$V = mg\ell(1 - \cos\theta)$ で、方程式は第1回と同じ $\ddot{\theta} = -\dfrac{g}{\ell}\sin\theta$ です。

第1回で見たように、振れが小さければ $\sin\theta \approx \theta$ と近似でき、周期は $T_0 = 2\pi\sqrt{\ell/g}$（$\ell = 1$ m なら約 2.006 s）で、振れ幅によりません。ここでは周期にも $T$ の字を使いますが、運動エネルギーの $T$ とは別のものです。では、**振れが大きいとき** はどうでしょうか。近似をせずに、数値で解いて調べます。

```python
vals_p = {m_s: 0.2, l_s: 1.0, g_s: g}
rhs_p = make_rhs(T_p - V_p, [theta], vals_p)
energy_p = to_numeric([T_p + V_p], [theta], vals_p)
ell = 1.0
T0 = 2 * np.pi * np.sqrt(ell / g)     # 小さい振れの周期 [s]

t_eval = np.linspace(0, 8, 1601)
plt.figure(figsize=(8, 4))
for deg in [10, 90, 150]:
    th0 = np.radians(deg)
    sol = solve_ivp(rhs_p, [0, 8], [th0, 0.0], t_eval=t_eval, rtol=1e-9, atol=1e-12)
    plt.plot(sol.t, sol.y[0] / th0, label=f"{deg} 度から放す")
plt.plot(t_eval, np.cos(2 * np.pi * t_eval / T0), "k:", lw=2, label="小さい振れの近似 cos(2πt/T0)")
plt.xlabel("時間 t [s]")
plt.ylabel("振れ角 ÷ 放した角度")
plt.title("振り子（ℓ = 1.0 m）：大きく振るほど、ゆっくり戻ってくる")
plt.legend(fontsize=9, loc="lower left")
plt.grid(True)
plt.show()
```

縦軸は「振れ角 ÷ 放した角度」なので、どの曲線も 1 から始まります。10 度から放した振り子は、近似の点線とほぼ重なります。90 度、150 度と大きく振るほど、戻ってくるのが遅れ、周期が長くなっています。150 度の曲線は、形も cos から崩れて、端で長くとどまる平たい形です。真上近くでは重力の接線方向の成分 $mg\sin\theta$ が小さく、なかなか戻り始めないからです。

### 周期を測る

周期を数で測ります。`solve_ivp` には、ある量が 0 になる時刻を記録させる **イベント** という仕組みがあります（第2回の実例でも使いました）。$\theta$ が負から正へ 0 を横切る時刻を記録すれば、その間隔が周期です。

```python
def cross_up(t_, s):
    """θ = 0 を、負から正の向きに横切るときに 0 になる"""
    return s[0]
cross_up.direction = 1    # 増える向きに横切るときだけ記録する

def pendulum_period(th0, rtol=1e-9):
    """振れ角 th0 [rad] から静かに放した振り子の周期 [s] を数値で測る"""
    sol = solve_ivp(rhs_p, [0, 30], [th0, 0.0], events=cross_up, rtol=rtol, atol=rtol * 1e-3)
    return np.mean(np.diff(sol.t_events[0]))

print(f"小さい振れの周期 T0 = {T0:.4f} s")
print("放す角度   rtol=1e-3    rtol=1e-6    rtol=1e-9   [s]")
for deg in [10, 60, 120]:
    print(f"{deg:>5} 度  " + "  ".join(f"{pendulum_period(np.radians(deg), r):.6f}" for r in [1e-3, 1e-6, 1e-9]))
```

`rtol = 1e-3` では、120 度の周期が小数第2けたから違ってしまいます。`1e-6` と `1e-9` は小数第4けたまで同じなので、周期は 120 度で約 2.755 s と信じてよさそうです。以下では `rtol = 1e-9` を使います。

エネルギーも確かめておきます。120 度から放して 30 秒（10 回以上の往復）の間に、$T + V$ がどれだけずれるかです。

```python
th0 = np.radians(120)
for rtol in [1e-3, 1e-6, 1e-9]:
    sol = solve_ivp(rhs_p, [0, 30], [th0, 0.0], t_eval=np.linspace(0, 30, 3001), rtol=rtol, atol=rtol * 1e-3)
    E = np.array([energy_p(sol.y[:1, i], sol.y[1:, i])[0] for i in range(len(sol.t))])
    print(f"rtol = {rtol:.0e}：エネルギーの相対的なずれの最大 = {np.max(np.abs(E / E[0] - 1)):.1e}")
```

摩擦の無い振り子のエネルギーは変わらないはずで、`rtol` を小さくするほど、ずれは小さくなります。`rtol = 1e-3` では 6 % ほどもずれます。エネルギーのずれは、方程式の誤り（符号の間違いなど）でも、解き方の粗さでも出るので、**どちらも無いことを確かめる** 手がかりになります。

### 周期と振れ幅のグラフ

放す角度を 5 度から 175 度まで変えて、周期が $T_0$ の何倍になるかを描きます。比べるものを2つ用意します。

- 正確な式：$T = 4\sqrt{\ell/g}\,K(k)$、$k = \sin(\theta_0/2)$。$K$ は **第1種完全楕円積分** という、積分で決まる関数です。導き方はこの回の範囲を超えるので、結果だけ使います。SciPy の `ellipk(m)` は $m = k^2$ を入れる約束なので、`ellipk(np.sin(th0 / 2)**2)` と書きます
- 振れが小さいときの近似を1歩進めた式：$T \approx T_0\left(1 + \dfrac{\theta_0^2}{16}\right)$（$\theta_0$ はラジアン。正確な式を $\theta_0$ の2乗まで広げたもの。これも結果だけ使います）

```python
deg_list = np.arange(5, 176, 5)
ratio_num = np.array([pendulum_period(np.radians(d)) for d in deg_list]) / T0
th0_list = np.radians(deg_list)
ratio_exact = 4 * np.sqrt(ell / g) * ellipk(np.sin(th0_list / 2)**2) / T0
ratio_series = 1 + th0_list**2 / 16

plt.figure(figsize=(7, 4.5))
plt.plot(deg_list, ratio_num, "o", ms=5, label="数値で解いて測った周期")
plt.plot(deg_list, ratio_exact, "k-", lw=1, label="正確な式（楕円積分）")
plt.plot(deg_list, ratio_series, "--", label="近似 1 + θ0²/16")
plt.axhline(1, color="gray", ls=":", label="小さい振れの近似（振れ幅によらない）")
plt.xlabel("放す角度 θ0 [度]")
plt.ylabel("周期 ÷ T0（T0 = 2π√(ℓ/g)）")
plt.title("振り子の周期は、振れ幅が大きいほど伸びる")
plt.legend(fontsize=9)
plt.grid(True)
plt.show()

for d in [5, 10, 30, 90, 150]:
    i = list(deg_list).index(d)
    print(f"{d:>3} 度：数値 {ratio_num[i]:.5f}   正確な式 {ratio_exact[i]:.5f}   近似 1+θ0²/16 {ratio_series[i]:.5f}")
```

数値で測った周期は、正確な式に小数第5けたまで乗っています。これを読むと、

- 10 度なら周期は $T_0$ の 1.002 倍で、伸びは 0.2 % ほど。$T_0 = 2\pi\sqrt{\ell/g}$ はよい近似です
- 30 度で 1.7 %、90 度（真横から放す）で 18 % 伸びます
- 真上（180 度）に近づくと、周期はいくらでも長くなります。真上はちょうどつりあう（ただし不安定な）位置で、そこから放すと、理想的には動き出さないからです
- 近似 $1 + \theta_0^2/16$ は、30 度くらいまでは正確な式とよく合い、それより大きいと足りなくなります

「振り子の周期は振れ幅によらない（等時性）」は、**振れが小さいときだけ成り立つ近似** だということが、数で分かりました。

### やってみよう

`pendulum_period` を使って、ひもの長さを変えても「周期 ÷ $T_0$」は変わらないことを確かめましょう。上のセルの `vals_p` の `l_s: 1.0` と `ell = 1.0` を両方 `0.25` に変え、`rhs_p` を作り直すセルから順に動かします（$T_0$ も変わります）。周期 ÷ $T_0$ が放す角度だけで決まるのはなぜか、正確な式の形から考えてみてください。確かめたら両方 `1.0` に戻し、もう一度順に動かしておきましょう。

## 張力を使わずに済む：第2回とのつながり

いま振り子を解くのに、**ひもの張力は一度も出てきませんでした**。第2回「なぜ運動を別の書き方で表すのか（数学：偏微分を急ぎ足で）」では、力で考えると張力 $S$ が前もって分からない力として式に入り、$\ddot{\theta}$ と一緒に $S$ を解かなければならないことを見ました。ラグランジュの方程式では、段1で「おもりはひもの長さ $\ell$ の円の上にいる」ことを座標の選び方（$\theta$ 1つで位置を書く）に入れてしまったので、その条件を保つための力（張力）を考える必要が無くなったのです。

これが成り立つのは、張力が仕事をしない（おもりの動く向きと垂直な）力だからです。第2回で SymPy で確かめたとおり、仕事をしない拘束力はエネルギーに出てこないので、$T$ と $V$ にも、$L$ にも出てきません。

裏を返すと、ラグランジュの方程式は張力の値を教えてくれません。ひもが切れないかを知りたいときは、解いた $\theta(t)$ を第2回の式 $S = m\ell\dot{\theta}^2 + mg\cos\theta$ に入れて求めます。拘束力も一緒に出したいときに使う「ラグランジュの未定乗数法」というやり方もありますが、この教材では扱いません。

もう1つの限りも書いておきます。ここでの $L = T - V$ に入れられるのは、**位置エネルギーで表せる力**（重力、ばねの力など）と、仕事をしない拘束力です。摩擦や空気の抵抗は、運動のエネルギーを熱に変えて減らすので、そのままでは $V$ に書けません。この回の例は、どれも摩擦の無い理想の場合です。

## ばねでつった振り子：座標が2つ

ひもの代わりにばねでおもりをつるすと、おもりは振れながら、ばねの伸び縮みで上下にも動きます。ひもと違ってばねは長さが変わるので、位置を決めるのに **2つの数** が要ります。力で考えると、ばねの力の向きも大きさも刻々と変わり、しかも円運動の向心加速度のような項もあって大変ですが、手順は同じです。

1. 座標：支点からおもりまでの距離（ばねの長さ）$r$ と、真下からの角度 $\theta$。おもりの位置は $(r\sin\theta,\ -r\cos\theta)$
2. $T$ は位置から SymPy で作ります。$V$ は、ばね（自然の長さ $\ell_0$）の $\frac{1}{2}k(r - \ell_0)^2$ と、重力の $mg \times$ 高さ $= -mgr\cos\theta$（支点の高さを 0）の和
3. $L = T - V$

```python
r = sp.Function('r')(t)
l0_s = sp.symbols('ell_0', positive=True)

x_sp = r * sp.sin(theta)
y_sp = -r * sp.cos(theta)
T_sp = sp.simplify(sp.Rational(1, 2) * m_s * (x_sp.diff(t)**2 + y_sp.diff(t)**2))
V_sp = sp.Rational(1, 2) * k_s * (r - l0_s)**2 + m_s * g_s * y_sp
print("T =", T_sp)
acc_r, acc_th = equations_of_motion(T_sp - V_sp, [r, theta])
print("r''  =", sp.expand(acc_r))
print("θ''  =", acc_th)
```

$T = \frac{1}{2}m(\dot{r}^2 + r^2\dot{\theta}^2)$ で、第4回の極座標と同じ形です。方程式は

$$
\ddot{r} = r\dot{\theta}^2 - \frac{k}{m}(r - \ell_0) + g\cos\theta, \qquad
\ddot{\theta} = -\frac{g\sin\theta + 2\dot{r}\dot{\theta}}{r}
$$

です。$r$ の式の $r\dot{\theta}^2$ は、振れながら回っているために外へ引かれるように見える分で、第4回で見たように、何も覚えていなくても自動で出てきます。ばねの長さが一定（$\dot{r} = 0$、$r = \ell$）なら、$\theta$ の式は振り子の $\ddot{\theta} = -(g/\ell)\sin\theta$ に戻ります。

数値で解きます。$m = 0.2$ kg、自然の長さ $\ell_0 = 0.3$ m とし、ばね定数を $k = 3mg/\ell_0 \approx 19.6$ N/m に選びます。この選び方の意味は後で説明します。つりあいの長さは $\ell_0 + mg/k = 0.4$ m です。おもりを真下で 5 cm 引き下げ（$r = 0.45$ m）、角度はほんのわずか（0.02 rad、約 1 度）だけ傾けて放します。

```python
m_val, l0_val = 0.2, 0.3
k_val = 3 * m_val * g / l0_val          # ばね定数 [N/m]（理由は後で）
l_eq = l0_val + m_val * g / k_val       # つりあいの長さ [m]
vals_sp = {m_s: m_val, k_s: k_val, l0_s: l0_val, g_s: g}
rhs_sp = make_rhs(T_sp - V_sp, [r, theta], vals_sp)
energy_sp = to_numeric([T_sp + V_sp], [r, theta], vals_sp)
print(f"k = {k_val:.2f} N/m、つりあいの長さ = {l_eq:.3f} m")

s0 = [0.45, 0.02, 0.0, 0.0]             # [r, θ, r', θ']
t_eval = np.linspace(0, 20, 4001)
for rtol in [1e-3, 1e-6, 1e-9]:
    sol_sp = solve_ivp(rhs_sp, [0, 20], s0, t_eval=t_eval, rtol=rtol, atol=rtol * 1e-3)
    E = np.array([energy_sp(sol_sp.y[:2, i], sol_sp.y[2:, i])[0] for i in range(len(sol_sp.t))])
    print(f"rtol = {rtol:.0e}：エネルギーの相対的なずれの最大 = {np.max(np.abs(E / E[0] - 1)):.1e}、"
          f"振れ角の最大 = {np.degrees(np.max(np.abs(sol_sp.y[1]))):.2f} 度")

fig, axes = plt.subplots(2, 1, figsize=(8, 5.5), sharex=True)
axes[0].plot(sol_sp.t, (sol_sp.y[0] - l_eq) * 100)
axes[0].set_ylabel("ばねの伸び\n（つりあいから）[cm]")
axes[0].set_title("ばねでつった振り子：上下の揺れと横の振れが入れかわる")
axes[1].plot(sol_sp.t, np.degrees(sol_sp.y[1]), color="C1")
axes[1].set_ylabel("振れ角 θ [度]")
axes[1].set_xlabel("時間 t [s]")
for ax in axes:
    ax.grid(True)
plt.tight_layout()
plt.show()
```

エネルギーは `rtol` を小さくするほどよく保存し、振れ角の最大も `1e-6` と `1e-9` で同じなので、答えは信じてよさそうです。

グラフを見ると、不思議なことが起きています。初めは上下に揺れているだけ（振れ角はほぼ 0）なのに、しばらくすると上下の揺れが小さくなり、その分、横に 14 度ほども振れ始めます。そしてまた上下の揺れに戻ります。エネルギーが、上下の揺れと横の振れの間を行ったり来たりしているのです。

これは $k$ の選び方のせいです。つりあいの長さ $\ell = 0.4$ m の振り子として横に振れる角振動数は $\sqrt{g/\ell}$、ばねとして上下に揺れる角振動数は $\sqrt{k/m}$ です。$k = 3mg/\ell_0$ にすると、ちょうど $\sqrt{k/m} = 2\sqrt{g/\ell}$、つまり **上下の揺れが横の振れのちょうど2倍の速さ** になります。おもりが1回横に振れる（1往復する）間に、ばねは2回伸び縮みします。

この「2倍」でエネルギーが移りやすくなる理由を、ことばで大まかに言うと次のとおりです（きちんと示すには、方程式を近似して調べる必要があり、この回の範囲を超えます）。

- 横の振れ → 上下の揺れ：おもりが真下を通るとき（速く動いているとき）は、円を回るために余分な力が要るので、ばねは強く引かれます。端で止まるときは弱く引かれます。真下を通るのは1往復に2回なので、ばねは「1往復に2回」のリズムで引っ張られます。そのリズムが、ばねが自然に上下するリズムとちょうど同じなので、上下の揺れが育ちます
- 上下の揺れ → 横の振れ：ばねが伸び縮みすると、振り子の長さが1往復に2回のリズムで変わります。ブランコの立ちこぎで、1往復の間に2回しゃがんだり立ったりして（重心の高さを変えて）振れを大きくするのに似ています

どちらの向きにも移れるので、エネルギーは上下と横の間を行ったり来たりします。

おもりの道も描いておきます。

```python
xs = sol_sp.y[0] * np.sin(sol_sp.y[1])
ys = -sol_sp.y[0] * np.cos(sol_sp.y[1])
plt.figure(figsize=(5, 5))
plt.plot(xs * 100, ys * 100, lw=0.5)
plt.plot([0], [0], "k^", ms=10, label="支点")
plt.xlabel("横 x [cm]")
plt.ylabel("高さ y [cm]（支点が 0）")
plt.gca().set_aspect("equal")
plt.title("ばねでつった振り子のおもりの道（20 秒）")
plt.legend()
plt.grid(True)
plt.show()
```

上下の線から始まった道が、横に広がり、また縦に戻ります。

### やってみよう

`k_val = 3 * m_val * g / l0_val` を `k_val = 6 * m_val * g / l0_val`（ばねを2倍硬くする）に変え、このセルから下を順に動かしましょう。上下の揺れと横の振れの入れかわりは起きますか。振れ角の最大はどうなりますか。確かめたら元に戻しておきましょう（例題3でも使います）。

## 動く斜面の上を滑る物

最後は、力で考えるとかなり面倒な問題です。なめらかな床の上に、質量 $M$ の三角形の台（斜面の傾き $\alpha$）を置き、その斜面の上に質量 $m$ の箱を載せます。どこにも摩擦は無いとします。箱が斜面を滑り下りると、箱が斜面を押すので、台は反対向きに動きます。台が動くので、箱の滑り方も、台が止まっているとき（第2回で見た $g\sin\alpha$）とは変わります。

力で解くなら、箱と台の間の垂直抗力、床が台を押す力、重力を全部書き出し、箱と台のそれぞれの運動方程式を立て、「箱が斜面から離れない」条件を足して、垂直抗力ごと連立して解くことになります。ラグランジュの方程式なら、こうです。

1. 座標：台の横の位置 $X$ と、箱が斜面の上端から斜面に沿って滑り下りた距離 $s$。斜面の上端の高さを $h$ とすると、箱の位置は $(X + s\cos\alpha,\ h - s\sin\alpha)$
2. $T$ は台の $\frac{1}{2}M\dot{X}^2$ と箱の運動エネルギーの和。$V$ は箱の重力の分（台の高さは変わらないので定数で、省いてよい）
3. $L = T - V$

```python
M_s, alpha_s, h_s = sp.symbols('M alpha h', positive=True)
X = sp.Function('X')(t)
s = sp.Function('s')(t)

x_box = X + s * sp.cos(alpha_s)
y_box = h_s - s * sp.sin(alpha_s)
T_w = sp.Rational(1, 2) * M_s * X.diff(t)**2 + sp.Rational(1, 2) * m_s * (x_box.diff(t)**2 + y_box.diff(t)**2)
V_w = m_s * g_s * y_box
acc_X, acc_s = equations_of_motion(T_w - V_w, [X, s])
print("X'' =", sp.simplify(acc_X))
print("s'' =", acc_s)
```

4. 方程式は（SymPy は倍角の公式で少し違う形に書くことがありますが、同じ式です）

$$
\ddot{s} = \frac{(M + m)\,g\sin\alpha}{M + m\sin^2\alpha}, \qquad
\ddot{X} = -\frac{m\,g\sin\alpha\cos\alpha}{M + m\sin^2\alpha}
$$

です。どちらも一定の加速度で、台は箱と反対向き（$X$ が減る向き）に動きます。**垂直抗力は一度も出てきません**。

振り子の張力と違い、ここでは台が動くので、垂直抗力は箱にも台にも仕事をします。けれども、箱と台が触れている所は、斜面に垂直な向きには同じように動く（めり込みも離れもしない）ので、箱にする仕事と台にする仕事はちょうど打ち消し合い、合わせると 0 です。そのため、箱と台を合わせたエネルギーにも、$L$ にも出てきません。

答えが正しそうか、極端な場合で確かめます。

- 台がとても重い（$M \to \infty$）：$\ddot{s} \to g\sin\alpha$、$\ddot{X} \to 0$。台が止まっているときの、第2回の答えに戻ります
- 斜面が水平（$\alpha = 0$）：どちらも 0。箱は滑り出しません
- 単位：分子も分母も質量の単位がそろっていて、加速度は $g$ と同じ m/s² です

SymPy でも、$M \to \infty$ の極限を確かめておきます。

```python
print("M → ∞ のとき s'' →", sp.limit(acc_s, M_s, sp.oo))
print("M → ∞ のとき X'' →", sp.limit(acc_X, M_s, sp.oo))
```

5. 数値で解きます。$M = 2.0$ kg、$m = 1.0$ kg、$\alpha = 30°$、斜面の高さ $h = 0.5$ m（斜面の長さ 1.0 m）で、両方を止めた状態から放します。

```python
M_val, mb_val, alpha_val, h_val = 2.0, 1.0, np.radians(30), 0.5
vals_w = {M_s: M_val, m_s: mb_val, alpha_s: alpha_val, h_s: h_val, g_s: g}
rhs_w = make_rhs(T_w - V_w, [X, s], vals_w)
energy_w = to_numeric([T_w + V_w], [X, s], vals_w)
momentum_w = to_numeric([sp.diff(T_w, X.diff(t))], [X, s], vals_w)   # ∂L/∂X'（後で説明）

slope_len = h_val / np.sin(alpha_val)                               # 斜面の長さ [m]
a_s = (M_val + mb_val) * g * np.sin(alpha_val) / (M_val + mb_val * np.sin(alpha_val)**2)
t_end = np.sqrt(2 * slope_len / a_s)                                # 下まで滑る時間 [s]
sol_w = solve_ivp(rhs_w, [0, t_end], [0.0, 0.0, 0.0, 0.0], t_eval=np.linspace(0, t_end, 6), rtol=1e-9, atol=1e-12)

print(f"斜面に沿った箱の加速度（式）= {a_s:.3f} m/s²（台が止まっていれば g sinα = {g * np.sin(alpha_val):.3f} m/s²）")
print(f"下まで滑る時間 = {t_end:.3f} s、そのときの台の位置 = {sol_w.y[0, -1] * 100:.1f} cm")
E_w = [energy_w(sol_w.y[:2, i], sol_w.y[2:, i])[0] for i in range(len(sol_w.t))]
P_w = [momentum_w(sol_w.y[:2, i], sol_w.y[2:, i])[0] for i in range(len(sol_w.t))]
print("エネルギー T + V [J]：", np.round(E_w, 6))
print("∂L/∂X' [kg m/s]   ：", np.round(P_w, 6))

# 何枚かの時刻で、台と箱の様子を描く
fig, ax = plt.subplots(figsize=(8, 3.5))
for i, tt in enumerate(sol_w.t):
    Xi, si = sol_w.y[0, i], sol_w.y[1, i]
    c = plt.cm.viridis(i / (len(sol_w.t) - 1))
    wedge = np.array([[Xi, 0], [Xi, h_val], [Xi + h_val / np.tan(alpha_val), 0], [Xi, 0]])
    ax.plot(wedge[:, 0] * 100, wedge[:, 1] * 100, color=c, lw=1)
    ax.plot((Xi + si * np.cos(alpha_val)) * 100, (h_val - si * np.sin(alpha_val)) * 100, "s", color=c, ms=9,
            label=f"t = {tt:.2f} s")
ax.set_xlabel("横の位置 [cm]")
ax.set_ylabel("高さ [cm]")
ax.set_aspect("equal")
ax.set_title("動く斜面を滑る箱（四角）と台（三角形）")
ax.legend(fontsize=8, loc="upper right")
ax.grid(True)
plt.show()
```

箱が斜面を 1 m 滑り下りる約 0.55 秒の間に、台は反対向きに 30 cm ほど動きます。斜面に沿った箱の加速度は約 6.5 m/s² で、台が止まっているとき（4.9 m/s²）より大きくなります。台が反対向きに逃げていくので、台から見ると、箱は斜面に沿ってより速く滑り下りるのです（箱が斜面を押す力も、台が止まっているときの $mg\cos\alpha$ より小さくなります）。

エネルギーは保存しています。もう1つ、$\partial L/\partial \dot{X}$ という量も、ずっと 0 のままです。計算すると $\partial L/\partial \dot{X} = M\dot{X} + m(\dot{X} + \dot{s}\cos\alpha)$ で、これは台と箱の **横の運動量の和** です。初めに両方止まっていたので 0 で、それが保たれています。$L$ が $X$ そのものを含まない（台をどこに置いても同じ）ので、ラグランジュの方程式が $\dfrac{d}{dt}\dfrac{\partial L}{\partial \dot{X}} = 0$ になるからです。第4回の極座標の角運動量と同じ形のこの関係は、第7回「対称性があると保存する量がある（ネーターの定理）」で詳しく学びます。

### やってみよう

上のセルの `M_val` を `2.0` から `20.0`、さらに `0.5` に変えて動かしましょう。斜面に沿った箱の加速度は、台が止まっているときの $g\sin\alpha$ に近づきますか、離れますか。台が動く距離はどう変わりますか。確かめたら `2.0` に戻しておきましょう。

## 実例：振り子時計の遅れ

振り子の周期が振れ幅で変わることは、振り子時計にとって大事です。振り子時計は、振り子の往復の回数を数えて時を刻むので、周期が少しでも変わると、1日では大きな遅れになります。

長さ 1 m の振り子（周期 約 2 s）の振れ幅が、5 度から 10 度に増えたとします。周期の伸びは千分の1ほどですが、1日（86400 秒）でどれくらい遅れるでしょうか。

```python
P5 = pendulum_period(np.radians(5))
P10 = pendulum_period(np.radians(10))
day = 24 * 60 * 60                       # 1日 [s]
print(f"5 度のときの周期  = {P5:.6f} s")
print(f"10 度のときの周期 = {P10:.6f} s")
print(f"周期の伸びの割合 = {(P10 - P5) / P5:.2e}")
print(f"5 度で合わせた時計が 10 度で振れると、1日に {day * (P10 - P5) / P5:.0f} 秒遅れる")
print(f"近似 1 + θ0²/16 からの見積もり：{day * (np.radians(10)**2 - np.radians(5)**2) / 16:.0f} 秒")
```

周期の伸びは 0.14 % ほどですが、1日では約 2 分の遅れになります。近似の式 $1 + \theta_0^2/16$ でも、ほぼ同じ見積もりが出ます。振り子時計を正確に保つには、振れ幅を小さく、しかも毎日なるべく同じに保つことが大事だと分かります。

## 例題

### 例題1

「鉛直のばね」の節の2つのセルで、重力加速度を月面の値（約 1.62 m/s²。よく知られた値）に変えます。`vals_v` の `g_s: g` を `g_s: 1.62` に、`y_eq = 0.2 * g / 20.0` を `y_eq = 0.2 * 1.62 / 20.0` に変えて動かしましょう。つりあいの位置と周期は、地球のときと比べてどう変わりますか。確かめたら元に戻しておきましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。鉛直につるしたばねの振動で、重力加速度 g を小さくすると、つりあいの位置と周期のどちらが変わりますか。式 mg/k と 2π√(m/k) を見て考えたいです。」

### 例題2

振り子の周期が、小さい振れの周期 $T_0$ より 1 % 長くなるのは、何度から放したときですか。まず近似 $1 + \theta_0^2/16 = 1.01$ から $\theta_0$ を求め、次に `pendulum_period` で、その角度の前後（たとえば 20 度から 26 度まで 1 度ごと）の周期 ÷ $T_0$ を計算して確かめましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。1 + θ²/16 = 1.01 を θ について解き、ラジアンから度に直すには、NumPy でどう書けばよいですか。」

### 例題3

「ばねでつった振り子」の節の `rhs_sp` を使い、最初の状態を `[l_eq, 0.2, 0.0, 0.0]`（ばねはつりあいの長さ、約 11 度だけ傾けて放す）にして 20 秒解きましょう。今度は、横の振れから上下の揺れにエネルギーが移るでしょうか。ばねの伸び（つりあいから）と振れ角のグラフを描き、エネルギーが保存していることも確かめましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。solve_ivp の結果 sol の sol.y から、1行目（ばねの長さ）と2行目（角度）を取り出して、2つのグラフに分けて描くにはどう書けばよいですか。」

### 例題4

なめらかなレールの上を横に自由に動ける台車（質量 $M$）から、長さ $\ell$ の軽いひもで、質量 $m$ のおもりをつるします。台車の位置を $X$、ひもの真下からの角度を $\theta$ とすると、おもりの位置は $(X + \ell\sin\theta,\ -\ell\cos\theta)$ です。

1. この回の手順で $L$ を作り、`equations_of_motion` で $\ddot{X}$ と $\ddot{\theta}$ の式を出しましょう
2. $M = 1.0$ kg、$m = 0.5$ kg、$\ell = 0.5$ m で、10 度から静かに放したときの運動を `solve_ivp` で解き、台車の位置と振れ角のグラフを描きましょう。エネルギーが保存するかも確かめましょう
3. 振れ角の周期を測り、振れが小さいときの式 $2\pi\sqrt{\dfrac{M\ell}{(M + m)g}}$ と比べましょう。台車が固定されているとき（ふつうの振り子）より、周期は長いですか、短いですか

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。台車の上からつるした振り子で、おもりの位置 (X + ℓ sinθ, −ℓ cosθ) から運動エネルギーを作りたいです。SymPy で X と θ を時間の関数にして、速さの2乗を出すにはどう書けばよいですか。」

## この回のポイント

- ラグランジュの方程式で解く手順は、座標を選ぶ → 位置を座標で書いて $T$ と $V$ を作る → $L = T - V$ → 座標ごとに方程式を出す（SymPy）→ `solve_ivp` で解く。拘束（ひもの長さ、斜面）は座標の選び方に入るので、張力や垂直抗力のような（全体として）仕事をしない拘束力は出てこない（その代わり、その値も出てこない）
- 数値の答えは、`rtol` を変えても変わらないか、エネルギー $T + V$ が保存するかで確かめる
- 振り子の周期が振れ幅によらないのは振れが小さいときだけの近似で、10 度で 0.2 %、90 度で 18 % 伸び、180 度に近づくといくらでも長くなる。ばねでつった振り子のように座標が2つになっても、手順は同じ

## 解答

### 例題1の解答

```python
vals_v = {m_s: 0.2, k_s: 20.0, g_s: 1.62}         # 月面の重力加速度 [m/s^2]
rhs_v = make_rhs(T_v - V_v, [y], vals_v)
sol_moon = solve_ivp(rhs_v, [0, 3], [0.0, 0.0], t_eval=np.linspace(0, 3, 601), rtol=1e-9, atol=1e-12)
y_eq_moon = 0.2 * 1.62 / 20.0

plt.figure(figsize=(7, 3.5))
plt.plot(sol_moon.t, sol_moon.y[0] * 100, label="月面")
plt.axhline(y_eq_moon * 100, color="gray", ls="--", label=f"つりあいの位置 {y_eq_moon * 100:.2f} cm")
plt.gca().invert_yaxis()
plt.xlabel("時間 t [s]")
plt.ylabel("下向きのずれ y [cm]")
plt.legend()
plt.grid(True)
plt.show()
print(f"つりあいの位置：地球 {0.2 * g / 20 * 100:.2f} cm、月面 {y_eq_moon * 100:.2f} cm")
print(f"周期 2π√(m/k) = {2 * np.pi * np.sqrt(0.2 / 20):.3f} s（g によらない）")

# 元に戻しておく
vals_v = {m_s: 0.2, k_s: 20.0, g_s: g}
rhs_v = make_rhs(T_v - V_v, [y], vals_v)
```

つりあいの位置は $mg/k$ なので、$g$ に比例して約 6 分の 1（9.8 cm から 1.6 cm）になります。周期は $2\pi\sqrt{m/k} \approx 0.628$ s のままです。本文で見たように、重力はつりあいの位置（振動の中心）をずらすだけで、$u = y - y_\mathrm{eq}$ で見れば $L$ は水平のばねと同じだからです。月に持って行っても、ばねの振動の周期は変わりません（振り子の周期 $2\pi\sqrt{\ell/g}$ は月では約 2.5 倍に伸びるのと対照的です）。

### 例題2の解答

```python
th_1pct = np.sqrt(16 * 0.01)             # 1 + θ²/16 = 1.01 を解く [rad]
print(f"近似から：θ0 = {th_1pct:.3f} rad = {np.degrees(th_1pct):.1f} 度")
for d in range(20, 27):
    print(f"{d} 度：周期 ÷ T0 = {pendulum_period(np.radians(d)) / T0:.5f}")
```

近似からは $\theta_0 = \sqrt{0.16} = 0.4$ rad、約 22.9 度です。数値で測ると、22 度で 1.0093 倍、23 度で 1.0102 倍ほどで、約 23 度で 1 % を超えます。このくらいの角度では、近似 $1 + \theta_0^2/16$ は正確な値とよく合います。つまり、振り子の周期を $2\pi\sqrt{\ell/g}$ で計算して 1 % 以内で合うのは、振れ幅がおよそ 20 度くらいまでです。

### 例題3の解答

```python
sol3 = solve_ivp(rhs_sp, [0, 20], [l_eq, 0.2, 0.0, 0.0], t_eval=np.linspace(0, 20, 4001), rtol=1e-9, atol=1e-12)
E3 = np.array([energy_sp(sol3.y[:2, i], sol3.y[2:, i])[0] for i in range(len(sol3.t))])
print(f"エネルギーの相対的なずれの最大 = {np.max(np.abs(E3 / E3[0] - 1)):.1e}")

fig, axes = plt.subplots(2, 1, figsize=(8, 5.5), sharex=True)
axes[0].plot(sol3.t, (sol3.y[0] - l_eq) * 100)
axes[0].set_ylabel("ばねの伸び\n（つりあいから）[cm]")
axes[0].set_title("横に振って放したばねの振り子")
axes[1].plot(sol3.t, np.degrees(sol3.y[1]), color="C1")
axes[1].set_ylabel("振れ角 θ [度]")
axes[1].set_xlabel("時間 t [s]")
for ax in axes:
    ax.grid(True)
plt.tight_layout()
plt.show()
```

今度は逆に、初めは主に横に振れているのに、ばねの上下の揺れが育ち、その分、横の振れが 11 度ほどから 3 度弱まで小さくなります（6〜7 秒のあたり）。その後また横の振れに戻ります。上下の揺れが横の振れのちょうど2倍の速さなので、エネルギーはどちらの向きにも移ります。エネルギーの和 $T + V$ は、`rtol = 1e-9` で 10⁻⁹ くらいまで保存しています。本文で見たとおり、横に振れていると、ばねはおもりが真下を通るたびに（1往復に2回）少し余分に引かれ、そのリズムがばねの自然な上下のリズムと合うので、上下の揺れが育ちます。

### 例題4の解答

```python
X_c = sp.Function('X')(t)
th_c = sp.Function('theta')(t)
x_c = X_c + l_s * sp.sin(th_c)
y_c = -l_s * sp.cos(th_c)
T_c = sp.Rational(1, 2) * M_s * X_c.diff(t)**2 + sp.Rational(1, 2) * m_s * (x_c.diff(t)**2 + y_c.diff(t)**2)
V_c = m_s * g_s * y_c
accX_c, accth_c = equations_of_motion(T_c - V_c, [X_c, th_c])
print("X'' =", accX_c)
print("θ'' =", accth_c)

vals_c = {M_s: 1.0, m_s: 0.5, l_s: 0.5, g_s: g}
rhs_c = make_rhs(T_c - V_c, [X_c, th_c], vals_c)
energy_c = to_numeric([T_c + V_c], [X_c, th_c], vals_c)

def cross_up_c(t_, s):
    return s[1]          # θ が負から正へ 0 を横切る
cross_up_c.direction = 1

sol4 = solve_ivp(rhs_c, [0, 10], [0.0, np.radians(10), 0.0, 0.0], t_eval=np.linspace(0, 10, 2001),
                 events=cross_up_c, rtol=1e-9, atol=1e-12)
E4 = np.array([energy_c(sol4.y[:2, i], sol4.y[2:, i])[0] for i in range(len(sol4.t))])
print(f"エネルギーの相対的なずれの最大 = {np.max(np.abs(E4 / E4[0] - 1)):.1e}")

fig, axes = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
axes[0].plot(sol4.t, sol4.y[0] * 100)
axes[0].set_ylabel("台車の位置 X [cm]")
axes[0].set_title("台車につるした振り子（M = 1.0 kg、m = 0.5 kg、ℓ = 0.5 m）")
axes[1].plot(sol4.t, np.degrees(sol4.y[1]), color="C1")
axes[1].set_ylabel("振れ角 θ [度]")
axes[1].set_xlabel("時間 t [s]")
for ax in axes:
    ax.grid(True)
plt.tight_layout()
plt.show()

P_num = np.mean(np.diff(sol4.t_events[0]))
P_formula = 2 * np.pi * np.sqrt(1.0 * 0.5 / ((1.0 + 0.5) * g))
P_fixed = 2 * np.pi * np.sqrt(0.5 / g)
print(f"周期：数値 {P_num:.4f} s、小さい振れの式 {P_formula:.4f} s、台車を固定した振り子 {P_fixed:.4f} s")
```

おもりが振れると、台車は反対向きに揺れます（$L$ が $X$ を含まないので、本文の斜面と同じく、横の運動量の和が保たれるからです）。エネルギーは 10⁻¹⁰ くらいまで保存しています。周期は数値で約 1.165 s、小さい振れの式で約 1.158 s です。式は振れが小さいときの近似なので、10 度の振れ幅では数値のほうがわずかに（0.6 % ほど）長くなります。台車を固定した振り子（約 1.419 s）より **短く** なります。ひもが傾くと、張力の横向きの成分は、おもりを真下へ戻す向きに引くと同時に、同じ大きさの力で台車をおもりの方へ引きます。台車のほうもおもりに寄ってくるので、台車とおもりの横のずれ（$\ell\sin\theta$）は、台車が固定されているときより速く 0 に戻ります。式で言うと、同じ力 $F$ で、おもりは $F/m$、台車は逆向きに $F/M$ の加速度を受けるので、横のずれの戻る加速度は $F/m + F/M = F(M + m)/(Mm)$ と、固定のときの $(M + m)/M$ 倍になります。周期は $\sqrt{M/(M + m)}$ 倍（いまは $\sqrt{2/3} \approx 0.82$ 倍）になり、上の式と合います。$M \to \infty$（台車がとても重い）では式が $2\pi\sqrt{\ell/g}$ に戻ることも確かめてみてください。

次の回：第6回「2つつないだ振り子（二重振り子とカオス）」
