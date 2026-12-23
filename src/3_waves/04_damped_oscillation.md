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

# 教材3「振動と波」第4回　だんだん弱まる振動（減衰振動）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/3_waves/04_damped_oscillation.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

**この回でできるようになること**

- 速さに比例する抵抗を入れた運動方程式 $m\ddot x=-kx-b\dot x$ に、指数関数の解を代入して特性方程式 $m\lambda^2+b\lambda+k=0$ を作り、解の公式で「弱い減衰・臨界減衰・強い減衰」の 3 つの場合に分ける
- 弱い減衰の解 $x=Ae^{-\gamma t}\cos(\omega_d t+\phi)$ の意味（減る速さ $\gamma$、振動の角振動数 $\omega_d$）を言い、SymPy と `solve_ivp` で確かめる。刻みを変えると答えがどう変わるかを見る
- エネルギーが減る速さが抵抗の仕事率 $b\dot x^2$ に等しいことを数で確かめ、Q 値から「何回くらい振れて弱まるか」を見積もる

**先に済ませておく回**：第2回「単振動を式で解く（数学：三角関数と複素数で表す）」（$x=A\cos(\omega t+\phi)$ と、複素数 $e^{+i\omega t}$ の表し方を使います）。第3回「振り子：小さく振れるときと大きく振れるとき」は、読んでいなくても進められます

```python
# 先頭のセル：グラフで日本語を使うための準備
!pip install -q matplotlib-fontja
```

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib_fontja  # 日本語をグラフに出すため
import sympy as sp
from scipy.integrate import solve_ivp, cumulative_trapezoid
```

## 揺れは、なぜいつか止まるのか

ブランコを一度こいでやめると、揺れは少しずつ小さくなって、やがて止まります。第3回「振り子：小さく振れるときと大きく振れるとき」では空気の抵抗を無視しましたが、実際には空気の抵抗や支点の摩擦があるからです。ばねも同じで、第2回「単振動を式で解く（数学：三角関数と複素数で表す）」の $x=A\cos(\omega t+\phi)$ は、いつまでも同じ振幅で振れ続ける理想の運動でした。

一方で、揺れが「止まってほしい」場面もたくさんあります。

- ドアクローザー：ドアが勢いよく閉まって「バタン」と鳴らず、閉まりきるところでゆっくり止まってほしい
- 車のダンパー：段差を越えたあと、車体が何回も上下に揺れ続けると酔ってしまう
- 体重計や針のメーター：針が行き過ぎて何度も振れてから止まるのでは、読み取るのに時間がかかる

この回では、揺れを弱める力を運動方程式に入れて、どう弱まっていくのか、どれくらいの強さの抵抗がよいのかを、式と数で見ます。

## 速さに比例する抵抗を入れる

おもりが動くと、速さに比例した大きさで、運動と逆向きの抵抗の力が働くとします。

$$
F_{\text{抵抗}}=-b\dot x
$$

$b$ は抵抗の強さを表す定数で、**抵抗係数**（減衰係数）といいます。単位は、力 [N] を速さ [m/s] で割って N·s/m（$=\mathrm{kg/s}$）です。マイナスは、速度 $\dot x$ と逆向きに働くことを表します。ばねの力 $-kx$ と合わせた運動方程式は、次のとおりです。

$$
m\ddot x=-kx-b\dot x
$$

このような「速さに比例する抵抗」（**粘性抵抗**）は、次のような場面でよい近似になります。

- 小さなものが、空気や水の中をゆっくり動くとき
- 油の中で、薄い板をゆっくり動かすとき（板と油が接する面積が一定なら、油が板を引き止める力は速さに比例する）
- 車のダンパー。細い穴に油を通して作るもので、設計として、速さにほぼ比例する抵抗になるようにしてある

ただし、**どんな抵抗でも速さに比例するわけではありません**。たとえば次のようなものは別の形です。

- 乾いた面の上を滑る摩擦（動摩擦）：速さによらず、ほぼ一定の大きさで、運動と逆向きに働く。この場合、振幅は $e^{-\gamma t}$ のようには減らず、1 往復ごとにほぼ一定の長さずつ減って、有限の時間で止まる。この回では扱わない
- 速く動く大きなもの（走る自転車や車など）にかかる空気の抵抗：速さの 2 乗に近い形になる

この回の $-b\dot x$ は「ゆっくり動くときの、ダンパーのような抵抗」のモデルです。式が線形（$x$ と $\dot x$ について 1 次）なので、ほとんど手計算で解けるのも、この形を選ぶ理由です。

## 運動方程式を整理して、指数関数の解を試す

両辺を $m$ で割って、2 つの量を決めます。

$$
\ddot x+2\gamma\dot x+\omega_0^2x=0,\qquad \gamma=\frac{b}{2m},\quad \omega_0=\sqrt{\frac{k}{m}}
$$

- $\omega_0$ [rad/s]：抵抗が無いときの角振動数（**固有角振動数**）。第2回「単振動を式で解く（数学：三角関数と複素数で表す）」の $\omega$ のこと
- $\gamma$ [1/s]：抵抗の強さを表す量。$b$ [kg/s] を $m$ [kg] で割ったので、単位は 1/s で、$\omega_0$ と同じ「1 秒あたり」の量です

$\gamma$ の係数 2 は、あとで式がきれいになるためのものです。

この式の解を、**指数関数** $x=e^{\lambda t}$（$\lambda$ は定数で、実数でも複素数でもよい）の形と仮定して、代入してみます。指数関数は、微分しても形が変わらないからです（$\dot x=\lambda e^{\lambda t}$、$\ddot x=\lambda^2e^{\lambda t}$）。

$$
\bigl(\lambda^2+2\gamma\lambda+\omega_0^2\bigr)e^{\lambda t}=0
$$

$e^{\lambda t}$ は 0 にならないので、かっこの中が 0 でなければなりません。$m$ をかけて元の文字に戻すと、

$$
m\lambda^2+b\lambda+k=0
$$

これを**特性方程式**といいます。微分方程式が、$\lambda$ についての 2 次方程式になりました。解の公式で解けます。

$$
\lambda=\frac{-b\pm\sqrt{b^2-4mk}}{2m}=-\gamma\pm\sqrt{\gamma^2-\omega_0^2}
$$

運動方程式が $x$ について 1 次（線形）なので、2 つの解 $e^{\lambda_1t}$、$e^{\lambda_2t}$ を定数倍して足したものも解になります（第2回「単振動を式で解く（数学：三角関数と複素数で表す）」の「足したり定数倍したりしても成り立つ」と同じ理由です）。2 階の方程式なので、自由な定数は 2 つで、初期位置と初期速度で決まります。

ルートの中身 $\gamma^2-\omega_0^2$（$b^2-4mk$ の正負と同じ向き）の正負で、答えの形が 3 つに分かれます。

| 場合 | 条件 | $\lambda$ | 運動 |
|---|---|---|---|
| 弱い減衰 | $\gamma<\omega_0$（$b<2\sqrt{mk}$） | 複素数 $-\gamma\pm i\omega_d$ | 振動しながら小さくなる |
| 臨界減衰 | $\gamma=\omega_0$（$b=2\sqrt{mk}$） | 重解 $-\gamma$ | 振動せずに戻るものの中で、最も速く戻る |
| 強い減衰 | $\gamma>\omega_0$（$b>2\sqrt{mk}$） | 異なる 2 つの負の実数 | 振動せず、ゆっくり戻る |

ここで $\omega_d=\sqrt{\omega_0^2-\gamma^2}$ です。境目になる $b_c=2\sqrt{mk}$ を**臨界抵抗**といいます。

この回の数値は、質量 $m=0.50\ \mathrm{kg}$、ばね定数 $k=50\ \mathrm{N/m}$、最初に 0.050 m（5 cm）引いて静かに放す（初速 0）として、$b$ だけを変えて見ていきます。まず $\omega_0$ と $b_c$ を計算し、3 つの場合の代表として $b=2$、$10$、$25\ \mathrm{kg/s}$ を選びます。

```python
m_val, k_val = 0.50, 50.0   # 質量 [kg]、ばね定数 [N/m]
x0 = 0.050                  # 最初の位置 [m]（静かに放す：初速 0）

omega0 = np.sqrt(k_val / m_val)        # 固有角振動数 [rad/s]
b_crit = 2 * np.sqrt(m_val * k_val)    # 臨界抵抗 [kg/s]
print(f"ω0 = {omega0:.3f} rad/s（周期 {2 * np.pi / omega0:.4f} s）、臨界抵抗 b_c = {b_crit:.2f} kg/s")

for b in [2.0, 10.0, 25.0]:
    gamma = b / (2 * m_val)
    disc = gamma**2 - omega0**2          # ルートの中身 [1/s^2]
    kind = "弱い減衰" if disc < 0 else ("強い減衰" if disc > 0 else "臨界減衰")
    print(f"b = {b:5.1f} kg/s：γ = {gamma:5.2f} 1/s、γ² - ω0² = {disc:8.2f} → {kind}")
```

$b=10$ では $\gamma=\omega_0=10\ \mathrm{1/s}$ で、ルートの中身がちょうど 0 になります。この 3 つ（弱い・臨界・強い）を順に見ましょう。

## 弱い減衰：振動しながら小さくなる

$\gamma<\omega_0$ のとき、ルートの中身が負なので、$\sqrt{\gamma^2-\omega_0^2}=i\omega_d$（$\omega_d=\sqrt{\omega_0^2-\gamma^2}$ [rad/s]）と書けて、

$$
\lambda=-\gamma\pm i\omega_d
$$

となります。第2回「単振動を式で解く（数学：三角関数と複素数で表す）」と同じ $e^{+i\omega t}$ の書き方では、$z(t)=C\,e^{(-\gamma+i\omega_d)t}=C\,e^{-\gamma t}e^{+i\omega_dt}$（$C$ は複素振幅）です。位置は実部をとって、

$$
x(t)=\mathrm{Re}\,[z]=A\,e^{-\gamma t}\cos(\omega_dt+\phi),\qquad C=Ae^{i\phi}
$$

となります（運動方程式の係数 $m$、$b$、$k$ が実数なので、実部だけでも解になります）。単振動の $\cos(\omega t+\phi)$ に、**$e^{-\gamma t}$ という、だんだん小さくなる係数がかかった形**です。

- 振幅は $Ae^{-\gamma t}$ で減っていき、$1/\gamma$ [s] たつと最初の $1/e\approx0.37$ 倍になります
- 振動の角振動数は $\omega_d=\sqrt{\omega_0^2-\gamma^2}$ で、抵抗が無いときの $\omega_0$ より少し小さく（周期は少し長く）なります
- 抵抗が弱い（$\gamma\ll\omega_0$）なら、$\omega_d\approx\omega_0$ です

初期条件 $x(0)=x_0$、$\dot x(0)=0$ に合わせると、$\dot x(0)=\mathrm{Re}\,[(-\gamma+i\omega_d)C]=0$ と $\mathrm{Re}\,C=x_0$ から $C=x_0\left(1-i\dfrac{\gamma}{\omega_d}\right)$ で、

$$
x(t)=x_0\,e^{-\gamma t}\left(\cos\omega_dt+\frac{\gamma}{\omega_d}\sin\omega_dt\right)
$$

です。この形では $A=|C|=x_0\omega_0/\omega_d$、$\phi=-\arctan(\gamma/\omega_d)$ で、$A$ は $x_0$ より少し大きくなります。$\phi\ne0$ で $\cos\phi<1$ なので、$x(0)=A\cos\phi=x_0$ にちょうど合います。

まず SymPy で、この式が運動方程式を満たすかを確かめましょう。

```python
t = sp.symbols("t", real=True)
m_s, k_s, b_s = sp.symbols("m k b", positive=True)
g_s, wd_s = sp.symbols("gamma omega_d", positive=True)   # γ [1/s]、ω_d [rad/s]
x0_s = sp.symbols("x0", positive=True)

# 弱い減衰の解（上の式）
x_under = x0_s * sp.exp(-g_s * t) * (sp.cos(wd_s * t) + g_s / wd_s * sp.sin(wd_s * t))

# m x'' + b x' + k x に、b = 2 m γ、k = m (γ² + ω_d²) を入れて 0 になるか
residual = m_s * sp.diff(x_under, t, 2) + b_s * sp.diff(x_under, t) + k_s * x_under
print("運動方程式に入れた残り =", sp.simplify(residual.subs({b_s: 2 * m_s * g_s, k_s: m_s * (g_s**2 + wd_s**2)})))
print("x(0) =", x_under.subs(t, 0), "、x'(0) =", sp.simplify(sp.diff(x_under, t).subs(t, 0)))
```

0 になり、$x(0)=x_0$、$\dot x(0)=0$ も満たしています。$k=m\omega_0^2=m(\gamma^2+\omega_d^2)$ を使ったのは、$\omega_d^2=\omega_0^2-\gamma^2$ だからです。

## 臨界減衰と強い減衰

**臨界減衰**（$\gamma=\omega_0$）では、特性方程式の解が重解 $\lambda=-\gamma$ 1 つだけになり、$e^{-\gamma t}$ だけでは自由な定数が 1 つ足りません。もう 1 つの解が $te^{-\gamma t}$ であることが、代入して確かめられます（確かめは下のコードでします）。初期条件 $x(0)=x_0$、$\dot x(0)=0$ に合わせると、

$$
x(t)=x_0(1+\gamma t)\,e^{-\gamma t}
$$

です。振動せず、$x_0$ から 0 へ単調に戻ります。

**強い減衰**（$\gamma>\omega_0$）では、$\lambda_{1,2}=-\gamma\pm\sqrt{\gamma^2-\omega_0^2}$ は異なる 2 つの負の実数で、$\sqrt{\gamma^2-\omega_0^2}=s$ と書くと $\lambda_1=-\gamma+s$（0 に近いほう）、$\lambda_2=-\gamma-s$ です。$x=c_1e^{\lambda_1t}+c_2e^{\lambda_2t}$ に初期条件を合わせると、

$$
x(t)=x_0\,\frac{\lambda_2e^{\lambda_1t}-\lambda_1e^{\lambda_2t}}{\lambda_2-\lambda_1}
$$

です（$t=0$ で $x_0$、微分すると $\lambda_1\lambda_2(e^{\lambda_1 t}-e^{\lambda_2 t})x_0/(\lambda_2-\lambda_1)$ なので $t=0$ で 0）。$\lambda_1$ は 0 に近いので、$e^{\lambda_1t}$ のほうがゆっくり消え、**最後はこの遅いほうで決まる**ことが分かります。

3 つの場合の式をまとめて関数にして、SymPy で臨界減衰と強い減衰の解も確かめましょう。

```python
def x_exact(b, t, m=m_val, k=k_val, x0=x0):
    """x(0) = x0、速度 0 から放したときの減衰振動の厳密な解 [m]（3 つの場合をまとめて扱う）。"""
    gamma = b / (2 * m)
    w0 = np.sqrt(k / m)
    t = np.asarray(t, dtype=float)
    if np.isclose(gamma, w0):                      # 臨界減衰
        return x0 * (1 + gamma * t) * np.exp(-gamma * t)
    if gamma < w0:                                 # 弱い減衰
        wd = np.sqrt(w0**2 - gamma**2)
        return x0 * np.exp(-gamma * t) * (np.cos(wd * t) + gamma / wd * np.sin(wd * t))
    s = np.sqrt(gamma**2 - w0**2)                  # 強い減衰
    lam1, lam2 = -gamma + s, -gamma - s
    return x0 * (lam2 * np.exp(lam1 * t) - lam1 * np.exp(lam2 * t)) / (lam2 - lam1)

# SymPy で、臨界減衰の解が運動方程式を満たすか（b = 2 m γ、γ = ω0 とする）
w0_s = sp.symbols("omega0", positive=True)
x_crit = x0_s * (1 + w0_s * t) * sp.exp(-w0_s * t)
res_crit = m_s * sp.diff(x_crit, t, 2) + 2 * m_s * w0_s * sp.diff(x_crit, t) + m_s * w0_s**2 * x_crit
print("臨界減衰：残り =", sp.simplify(res_crit))

# SymPy の dsolve に、3 つの b の値で直接解かせて、上の x_exact と比べる
x = sp.Function("x")
for b in [2, 10, 25]:
    eq = sp.Eq(sp.Rational(1, 2) * x(t).diff(t, 2) + b * x(t).diff(t) + 50 * x(t), 0)
    sol = sp.dsolve(eq, x(t), ics={x(0): sp.Rational(1, 20), x(t).diff(t).subs(t, 0): 0})
    f = sp.lambdify(t, sol.rhs, "numpy")
    t_chk = np.linspace(0, 3, 301)
    print(f"b = {b:2d}：dsolve と x_exact の差の最大値 = {np.max(np.abs(f(t_chk) - x_exact(b, t_chk))):.1e} m")
```

3 つとも、SymPy が直接解いた答えと、この回で手で出した式が（丸め誤差の範囲で）一致しました。

次は 3 つの場合のグラフです。弱い減衰には、振幅が減っていく様子（包絡線）$\pm x_0\omega_0/\omega_d\,e^{-\gamma t}$ も描きます。

```python
t_arr = np.linspace(0, 1.5, 1500)   # 時刻 [s]

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(t_arr, x_exact(2.0, t_arr) * 1000, label="弱い減衰（b = 2 kg/s）")
ax.plot(t_arr, x_exact(10.0, t_arr) * 1000, label="臨界減衰（b = 10 kg/s）")
ax.plot(t_arr, x_exact(25.0, t_arr) * 1000, label="強い減衰（b = 25 kg/s）")

# 弱い減衰の包絡線（振幅 A e^{-γt}、A = x0 ω0 / ω_d）
gamma_w = 2.0 / (2 * m_val)
wd_w = np.sqrt(omega0**2 - gamma_w**2)
env = x0 * omega0 / wd_w * np.exp(-gamma_w * t_arr) * 1000
ax.plot(t_arr, env, "k:", lw=1, label="弱い減衰の包絡線 $\\pm A e^{-\\gamma t}$")
ax.plot(t_arr, -env, "k:", lw=1)
ax.axhline(0, color="gray", lw=0.8)
ax.set_xlabel("時間 t [s]")
ax.set_ylabel("位置 x [mm]")
ax.legend()
ax.grid(True)
plt.show()
```

弱い減衰（青）は、0 を何度もまたぎながら、点線の包絡線に沿って小さくなります。臨界減衰（橙）は 1 度も 0 をまたがずに、すっと 0 に近づきます。強い減衰（緑）も振動はしませんが、$e^{\lambda_1t}$ のゆっくり消える部分が残るので、臨界減衰よりも 0 に近づくのが遅くなります。抵抗が大きすぎると、かえって戻るのが遅いのは、粘りのある油の中で手を動かすような状態だからです。

### やってみよう

$b$ を 1、5、8、12 のように変えて、グラフを描き直しましょう（`x_exact(b, t_arr)` の `b` を変えます）。$b$ が $b_c=10$ に近づくにつれて、振動の回数がどう減っていきますか。

## solve_ivp で解いて比べる、刻みを変えると答えはどう変わるか

式で出した解が正しいことは確かめましたが、数値で解く方法でも同じ答えになるでしょうか。第3回「振り子：小さく振れるときと大きく振れるとき」と同じく、`solve_ivp`（微分方程式を数値で解く関数）に、位置と速度をまとめた `[x, v]` の変化の式 $\dot x=v$、$\dot v=-(kx+bv)/m$ を渡します。**許容誤差 `rtol` を変えて、厳密な解との差が変わる様子**を見ます。

```python
def damped_rhs(t, y, b):
    # y = [位置 x, 速度 v]。x' = v、v' = -(k x + b v) / m
    return [y[1], -(k_val * y[0] + b * y[1]) / m_val]

t_eval = np.linspace(0, 3, 3001)   # 比べる時刻 [s]

for b in [2.0, 10.0, 25.0]:
    print(f"b = {b} kg/s")
    for rtol in [1e-2, 1e-4, 1e-8]:
        sol = solve_ivp(damped_rhs, [0, 3], [x0, 0.0], args=(b,), t_eval=t_eval,
                        rtol=rtol, atol=1e-12)
        err = np.max(np.abs(sol.y[0] - x_exact(b, t_eval)))
        print(f"  rtol = {rtol:.0e}：厳密な解との差の最大値 = {err:.1e} m（式を計算した回数 {sol.nfev}）")
```

`rtol` を小さくするほど、計算の回数は増え、厳密な解との差は小さくなります。最初の位置 0.05 m に対して、`1e-2` でも差は 0.3 mm（0.6 %）ほど、`1e-8` では $10^{-10}$ m 程度です。許容誤差を小さくするほど、厳密な解に近づくことが分かります。

次に、いちばん単純なオイラー法（刻み $\Delta t$ ごとに「$x\leftarrow x+v\Delta t$、$v\leftarrow v+a\Delta t$」と進める方法。運動方程式をコンピュータで解く話は、教材2「力学」第1部 第6回「運動方程式をコンピュータで解く」でも扱います）で、弱い減衰（$b=2$）を 3 秒間解きます。

```python
def euler_damped(b, dt, t_end=3.0):
    """オイラー法で t_end [s] まで解く。時刻と位置の配列を返す。"""
    n = int(round(t_end / dt))
    x_, v_ = x0, 0.0
    xs = [x_]
    for _ in range(n):
        a_ = -(k_val * x_ + b * v_) / m_val     # 加速度 [m/s^2]
        x_, v_ = x_ + v_ * dt, v_ + a_ * dt
        xs.append(x_)
    return np.arange(n + 1) * dt, np.array(xs)

print("オイラー法（b = 2 kg/s、3 秒間）：厳密な解との差の最大値")
for dt in [0.01, 0.001, 0.0001]:
    t_e, x_e = euler_damped(2.0, dt)
    print(f"  Δt = {dt:<7}：{np.max(np.abs(x_e - x_exact(2.0, t_e))):.1e} m")
```

刻み 0.01 s では差が 5 mm ほど（最初の位置 50 mm の約 1 割）あります。刻みを 1/10 にすると、差もほぼ 1/10 になります（オイラー法の誤差は刻みにほぼ比例します）。`solve_ivp` のほうが、同じ精度なら少ない計算回数で済みます。刻みを変えても答えが変わらないかを見る、という確かめ方は、ここでも同じです。

### やってみよう

`euler_damped(2.0, 0.01)` の結果を、厳密な解と同じグラフに重ねて描きましょう。刻み 0.01 s のオイラー法は、振幅も位相も、厳密な解とどのようにずれていますか。

## エネルギーはどう減っていくのか

減衰振動では、エネルギーが運動方程式の上でどう減るのかを見ます。力学的エネルギー（運動エネルギーとばねの位置エネルギーの和）を $E=\tfrac12m\dot x^2+\tfrac12kx^2$ [J] とします。時間で微分すると、

$$
\frac{dE}{dt}=m\dot x\ddot x+kx\dot x=\dot x\,(m\ddot x+kx)=\dot x\,(-b\dot x)=-b\dot x^2
$$

となります（3 つめの等号で、運動方程式 $m\ddot x+kx=-b\dot x$ を使いました）。

$$
\frac{dE}{dt}=-b\dot x^2\le0
$$

つまり、エネルギーが減る速さ [J/s = W] は、抵抗の力 $-b\dot x$ がおもりにする仕事の割合（**仕事率**）の大きさ $b\dot x^2$ に等しく、いつも 0 以上です。減ったエネルギーは、熱（油や空気が温まる）になります。速さ $\dot x$ が大きいほど、エネルギーが速く減ることも分かります。

これを数で確かめます。弱い減衰（$b=2$）を `solve_ivp` で 3 秒間解いて、$E(0)-E(3\ \mathrm{s})$ と、$\int_0^{3}b\dot x^2dt$ を比べます。

```python
b = 2.0
gamma_b = b / (2 * m_val)   # この b での γ [1/s]
t_fine = np.linspace(0, 3, 30001)
sol = solve_ivp(damped_rhs, [0, 3], [x0, 0.0], args=(b,), t_eval=t_fine, rtol=1e-10, atol=1e-12)
x_n, v_n = sol.y
E = 0.5 * m_val * v_n**2 + 0.5 * k_val * x_n**2           # 力学的エネルギー [J]
work_lost = cumulative_trapezoid(b * v_n**2, t_fine, initial=0)   # ∫ b v² dt [J]（台形公式で足し合わせる）

print(f"最初のエネルギー E(0) = {E[0]:.6f} J（= ½ k x0² = {0.5 * k_val * x0**2:.6f} J）")
print(f"3 秒後のエネルギー E(3 s) = {E[-1]:.3e} J")
print(f"減った分 E(0) - E(3 s) = {E[0] - E[-1]:.6f} J")
print(f"抵抗の仕事の合計 ∫ b v² dt = {work_lost[-1]:.6f} J")
print(f"E(0) - E(t) と ∫ b v² dt の差の最大値 = {np.max(np.abs(E[0] - E - work_lost)):.1e} J")

fig, ax = plt.subplots(figsize=(8, 4))
ax.semilogy(t_fine, E, label="力学的エネルギー E")
ax.semilogy(t_fine, E[0] * np.exp(-2 * gamma_b * t_fine), "k:", label="$E(0)e^{-2\\gamma t}$")
ax.set_xlabel("時間 t [s]")
ax.set_ylabel("エネルギー E [J]（縦軸は対数）")
ax.legend()
ax.grid(True)
plt.show()
```

減った分と抵抗の仕事の合計は、6 桁そろっています。エネルギーの図（縦軸は 10 倍ごとに目盛りが並ぶ対数）では、段々になりながら、$E(0)e^{-2\gamma t}$ の点線に沿って下がっています。振幅が $e^{-\gamma t}$ で減るとき、エネルギーは振幅の 2 乗に比例するので $e^{-2\gamma t}$ で減るからです。階段になるのは、おもりが端で一瞬止まる（$\dot x=0$）あたりでは $b\dot x^2\approx0$ で、ほとんど減らず、真ん中を速く通るあたりで大きく減るためです。

### やってみよう

$b$ を 0.2 に変えて、同じ計算を実行しましょう。エネルギーの減り方はどう変わりますか。$b=2$ と $b=0.2$ で、3 秒後に最初の何分の 1 に減っているかを比べてください。

## Q 値：何回くらい振れてから弱まるのか

「どれくらい長く揺れ続けるか」を 1 つの数で表したものが **Q 値**です（品質係数ともいいます）。ここでは

$$
Q=\frac{\omega_0}{2\gamma}=\frac{\sqrt{mk}}{b}
$$

と定めます。Q には「1 周期で失うエネルギーの割合」を使った定め方（$Q=2\pi\times$（たまっているエネルギー）÷（1 周期で失うエネルギー））や、第5回「外から揺らす振動と共振」で出てくる共振の鋭さで定める書き方もあり、本や分野によって違います。Q が大きいときはどれもほぼ同じ値になりますが、Q が小さいときは値が違うので、ほかの本と比べるときは、どの定め方かを確かめましょう。Q が大きいほど抵抗が弱く、長く揺れ続けます。$Q=1/2$ は臨界減衰（$\gamma=\omega_0$）で、これより Q が小さいと強い減衰です。

Q が大きい（$Q\gg1$）ときは、1 周期（$T_d=2\pi/\omega_d\approx2\pi/\omega_0$）のあいだに、振幅は $e^{-\gamma T_d}\approx e^{-\pi/Q}$ 倍、エネルギーは $e^{-2\pi/Q}$ 倍になるので、1 周期で失うエネルギーの割合は $1-e^{-2\pi/Q}\approx2\pi/Q$ ほどです。この近似 $2\pi/Q$ は実際より少し大きく、ずれの割合はおよそ $\pi/Q$ です（$Q=10$ で 3 割ほど、$Q=50$ で 6 % ほど、$Q=100$ で 3 % ほど大きい）。いくつかの Q について、振幅が最初の $1/10$ になるまでに何回振れるかを、厳密な式で計算しましょう（振れ幅が、1 周期で $e^{-\gamma T_d}$ 倍になるので、$n$ 周期で $1/10$ なら $e^{-\gamma T_dn}=1/10$、$n=\ln10/(\gamma T_d)$ です）。

```python
print("  Q    b [kg/s]  γ [1/s]  ω_d [rad/s]  1/10 になるまでの回数  1周期で失うエネルギー  2π/Q")
for Q in [0.5, 1, 2.5, 5, 10, 50, 100]:
    b = np.sqrt(m_val * k_val) / Q
    gamma = b / (2 * m_val)
    if gamma >= omega0:
        print(f"{Q:5.1f}  {b:8.2f}  {gamma:7.2f}  （振動しない）")
        continue
    omega_d = np.sqrt(omega0**2 - gamma**2)
    T_d = 2 * np.pi / omega_d
    n_cycles = np.log(10) / (gamma * T_d)        # 振幅が 1/10 になるまでの回数
    lost = 1 - np.exp(-2 * gamma * T_d)          # 1 周期で失うエネルギーの割合（厳密）
    print(f"{Q:5.1f}  {b:8.2f}  {gamma:7.2f}  {omega_d:11.3f}  {n_cycles:20.1f}  {lost:20.3f}  {2 * np.pi / Q:5.3f}")
```

読み方は次のとおりです。

- $Q=2.5$（$b=2$ のとき）：振幅が 1/10 になるまで 2 回弱。ダンパー付きの車体の上下の揺れのように、1〜2 回揺れて収まる
- $Q=10$：約 7 回。$Q$ が大きいほど回数も増え、回数は $Q$ の 0.7 倍ほど（$\ln10/\pi\approx0.73$）
- $Q=100$：約 73 回。1 周期で失うエネルギーは 6 %（$2\pi/Q=0.063$ とよく合う）
- 小さい $Q$（1 や 2.5）では、1 周期で失うエネルギーの近似 $2\pi/Q$ は、実際（0.999、0.923）とかなりずれる。近似は $Q$ が大きいときだけのもの

目安として、音叉や楽器の弦のように長く響くものは Q が数百〜数千、またはそれ以上と大きく、ダンパー付きの車体の上下の揺れは Q が 1〜3 ほどです（どちらも大まかな目安で、ものによって大きく違います。車は下の実例で見積もります）。

### やってみよう

上のセルの `Q` のリストに 20 と 200 を足して、1/10 になるまでの回数が Q に比例している（Q が 2 倍で回数も約 2 倍）ことを確かめましょう。

## 実例：どれくらいの抵抗が「ちょうどよい」のか

ドアクローザー、車のダンパー、体重計や針のメーターでは、ものが行き過ぎて何度も振れることなく、速く落ち着いてほしいはずです。そこで、抵抗 $b$ を変えたとき、どれくらいの時間で落ち着くかを調べましょう。ここでは「位置が最初の位置 $x_0$ の 2 % 以内（$|x|<0.02x_0$）に入って、その後は出ない」までの時間を、**落ち着くまでの時間**と呼びます。厳密な解 `x_exact` を使って計算します。

```python
t_long = np.linspace(0, 4, 40001)

def settle_time(b, tol=0.02):
    """|x| が x0 の tol 倍以内に入って、以後は出ない最初の時刻 [s]。"""
    x_ = x_exact(b, t_long)
    outside = np.where(np.abs(x_) > tol * x0)[0]   # 帯の外にいる時刻の番号
    return t_long[outside[-1]] if len(outside) else 0.0

b_list = np.linspace(1.0, 40.0, 391)
settle = np.array([settle_time(b) for b in b_list])
b_best = b_list[settle.argmin()]
print(f"最短は b = {b_best:.1f} kg/s（b/b_c = {b_best / b_crit:.2f}）で {settle.min():.3f} s")
print(f"臨界減衰（b = {b_crit:.0f} kg/s）では {settle_time(b_crit):.3f} s")
print(f"強い減衰（b = 25 kg/s）では {settle_time(25.0):.3f} s、弱い減衰（b = 2 kg/s）では {settle_time(2.0):.3f} s")

print("\n抵抗 b と、ゆっくり消えるほうの減り方の速さ（e^{-r t} の r [1/s]）")
for b in [2.0, 5.0, 8.0, 10.0, 12.0, 15.0, 25.0]:
    gamma = b / (2 * m_val)
    r = gamma if gamma <= omega0 else gamma - np.sqrt(gamma**2 - omega0**2)
    print(f"  b = {b:5.1f}：r = {r:5.2f}")

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(b_list, settle)
ax.axvline(b_crit, color="r", linestyle="--", label="臨界抵抗 $b_c$")
ax.set_xlabel("抵抗係数 b [kg/s]")
ax.set_ylabel("落ち着くまでの時間 [s]")
ax.legend()
ax.grid(True)
plt.show()
```

結果を 2 つの見方で読みます。

**ゆっくり消えるほうの減り方の速さ $r$**（$e^{-rt}$ の $r$）。弱い減衰では $r=\gamma$ で、$b$ を大きくすると上がり、臨界減衰（$b=10$）で最大の $r=\omega_0=10\ \mathrm{1/s}$ になります。それより抵抗を強くすると、$\lambda_1=-\gamma+\sqrt{\gamma^2-\omega_0^2}$ が 0 に近づいて、かえって $r$ が小さくなります（$b=25$ で約 2.1）。**「振動せずに（途中で行き過ぎずに）戻るものの中で、いちばん速く戻る」のは臨界減衰**です。ドアクローザーのように行き過ぎてほしくないものでは、臨界減衰が目安になります。

**2 % 以内に落ち着くまでの時間**。この基準では、臨界減衰（約 0.58 s）より少し弱い、$b\approx7.8\ \mathrm{kg/s}$（$b/b_c\approx0.78$）のときが最も速く、約 0.36 s です。少し行き過ぎても、その行き過ぎが 2 % の帯の中に収まれば落ち着いたと見なせるからです。つまり「臨界減衰がいちばん速く落ち着く」と言えるのは「行き過ぎを許さない」ときで、少しの行き過ぎを許すなら、臨界減衰より少し弱いほうが速く落ち着きます。最も速くなる $b$ は、帯の幅の決め方で変わります（下の「やってみよう」）。また、さらに弱くすると、振れ戻りが帯の外に出るかどうかで落ち着くまでの時間が急に変わるので、グラフが階段のように飛びます。針のメーターなどは、行き過ぎが小さければよいので、臨界減衰のやや手前に作られることがあります。車のダンパーのように、乗り心地や路面への接地も考えるものでは、臨界減衰よりかなり弱い設定がふつうです（実際の値は、機器ごとに違います）。

車でも見積もってみましょう。第2回「単振動を式で解く（数学：三角関数と複素数で表す）」の車のモデル（$m=1200\ \mathrm{kg}$、揺れの振動数 1 Hz）を使い、減衰の強さを「臨界抵抗の何倍か」で表した **減衰比** $\zeta=b/b_c=\gamma/\omega_0$ を、0.2〜0.4（例として選んだ範囲です）としたとき、段差のあとの揺れが 1 周期でどれだけ減るかを計算します。

```python
m_car = 1200.0                      # 車体の質量 [kg]
omega0_car = 2 * np.pi * 1.0        # 固有角振動数 [rad/s]（1 Hz）
k_car = m_car * omega0_car**2       # ばね定数 [N/m]
b_crit_car = 2 * np.sqrt(m_car * k_car)   # 臨界抵抗 [N·s/m]
print(f"臨界抵抗 b_c = {b_crit_car:.0f} N·s/m")

for zeta in [0.2, 0.3, 0.4]:
    b_car = zeta * b_crit_car
    gamma_car = b_car / (2 * m_car)
    omega_d_car = np.sqrt(omega0_car**2 - gamma_car**2)
    ratio = np.exp(-gamma_car * 2 * np.pi / omega_d_car)   # 1 周期での振幅の比
    print(f"ζ = {zeta}：b = {b_car:6.0f} N·s/m、Q = {1 / (2 * zeta):.2f}、"
          f"1 周期後の振幅は {ratio:.3f} 倍（2 周期後 {ratio**2:.3f} 倍）")
```

$\zeta=0.3$ では、1 周期後に振幅が 0.14 倍、2 周期後には 0.02 倍になります。つまり、ほぼ 1〜2 回揺れて収まります（第2回「単振動を式で解く（数学：三角関数と複素数で表す）」の「1〜2 回揺れると収まる」と合います）。ダンパーが無い（$\zeta\approx0$）と揺れが続き、強すぎると（$\zeta>1$）段差の衝撃がダンパーを通して車体に伝わって、乗り心地が悪くなります。

### やってみよう

`settle_time(b, tol=0.05)` のように、許容の帯を 5 % にしたときの、最短の $b$ を探しましょう（`settle` の計算を `tol=0.05` でやり直します）。帯の決め方で、最適な $b$ は変わりますか。

## 例題

### 例題1

質量 $m=0.20\ \mathrm{kg}$、ばね定数 $k=45\ \mathrm{N/m}$ のおもりに、抵抗係数 $b=1.2\ \mathrm{kg/s}$ の抵抗を付けました。$\omega_0$、$\gamma$、臨界抵抗 $b_c$ を求め、弱い減衰・臨界減衰・強い減衰のどれかを答えましょう。弱い減衰なら、振動の角振動数 $\omega_d$ と、振幅が最初の $1/e$ になる時間も求めましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。m x'' = -k x - b x' の抵抗係数 b が、臨界抵抗 2√(mk) より大きいか小さいかで、運動がどう変わるかを知りたいです。」

### 例題2

音叉のように、Q 値が大きい振動を考えます。固有振動数 440 Hz、Q = 1000 の音叉（例として作った値です）で、振幅が最初の $1/10$ になるまでの時間 [s] と、その間に何回振動するかを求めましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。Q = ω0/(2γ) と、振幅が e^{-γt} で減ることから、振幅が 1/10 になる時間を求める手順を知りたいです。」

### 例題3

質量 $m=2.0\ \mathrm{kg}$、ばね定数 $k=800\ \mathrm{N/m}$ のおもりを、最初の位置 $x_0=0.020\ \mathrm{m}$ から静かに放したときの運動として考えます。臨界抵抗 $b_c$ を求め、$b=0.5b_c$、$b_c$、$2b_c$ の 3 つの場合で、位置が $0.02x_0$ 以内に入ってそのまま出なくなるまでの時間 [s] を求めて比べましょう（本文の `x_exact` に `m`、`k`、`x0` を渡すか `solve_ivp` で、時間を 0 から 3 s まで調べます）。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。位置の配列から、「その後ずっと 2 % 以内にいる」最初の時刻を NumPy で探す方法を知りたいです。」

### 例題4

本文の $m=0.50\ \mathrm{kg}$、$k=50\ \mathrm{N/m}$、$x_0=0.050\ \mathrm{m}$ で $b=0.5\ \mathrm{kg/s}$（$Q=10$）としたとき、最初の 1 周期（$T_d=2\pi/\omega_d$）のあいだに失うエネルギーの割合を、`solve_ivp` で解いて求めましょう。式 $1-e^{-2\gamma T_d}$ や近似 $2\pi/Q$ と比べてください。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。solve_ivp の答えから、時刻 T_d での力学的エネルギーを計算する手順を知りたいです。」

## この回のポイント

- 速さに比例する抵抗（粘性抵抗）を入れた運動方程式 $m\ddot x=-kx-b\dot x$ は、$e^{\lambda t}$ を代入すると $m\lambda^2+b\lambda+k=0$ になり、解の公式で解ける。ゆっくりした動き、油の中の板、車のダンパーなどでよい近似になるが、乾いた摩擦（一定の大きさ）は別の形
- $b$ が臨界抵抗 $2\sqrt{mk}$ より小さければ弱い減衰で、$x=Ae^{-\gamma t}\cos(\omega_dt+\phi)$（$\gamma=b/2m$、$\omega_d=\sqrt{\omega_0^2-\gamma^2}$）。ちょうど等しければ臨界減衰、大きければ強い減衰で、どちらも振動しない。振動せずに（行き過ぎずに）戻るものの中でいちばん速いのは臨界減衰で、抵抗を強くしすぎるとかえって遅くなる。少しの行き過ぎを許すなら、臨界減衰より少し弱いほうが速く落ち着く
- エネルギーは $dE/dt=-b\dot x^2$ で減り、弱い減衰では $e^{-2\gamma t}$ で減る。Q 値 $=\sqrt{mk}/b$ が大きいほど長く揺れ、1/10 になるまでの回数は Q の 0.7 倍ほど。数値で解くときは、`rtol` や刻みを変えて、答えが変わらないかを確かめる

## 解答

### 例題1の解答

```python
m1, k1, b1 = 0.20, 45.0, 1.2
w0_1 = np.sqrt(k1 / m1)
gamma_1 = b1 / (2 * m1)
bc_1 = 2 * np.sqrt(m1 * k1)
print(f"ω0 = {w0_1:.3f} rad/s、γ = {gamma_1:.3f} 1/s、b_c = {bc_1:.3f} kg/s")
print("弱い減衰" if b1 < bc_1 else "臨界または強い減衰")
wd_1 = np.sqrt(w0_1**2 - gamma_1**2)
print(f"ω_d = {wd_1:.3f} rad/s、1/e になる時間 1/γ = {1 / gamma_1:.3f} s")
```

$\omega_0=\sqrt{45/0.2}=15.0\ \mathrm{rad/s}$、$\gamma=1.2/0.4=3.0\ \mathrm{1/s}$、$b_c=2\sqrt{0.2\times45}=6.0\ \mathrm{kg/s}$ です。$b=1.2<b_c$ なので弱い減衰です。$\omega_d=\sqrt{15^2-3^2}\approx14.70\ \mathrm{rad/s}$（$\omega_0$ より 2 % ほど小さい）で、振幅が $1/e$ になる時間は $1/\gamma\approx0.33\ \mathrm{s}$ です。

### 例題2の解答

```python
f2, Q2 = 440.0, 1000.0
w0_2 = 2 * np.pi * f2
gamma_2 = w0_2 / (2 * Q2)             # Q = ω0 / (2γ) より
t10 = np.log(10) / gamma_2            # e^{-γ t} = 1/10 になる時間 [s]
print(f"γ = {gamma_2:.3f} 1/s、振幅が 1/10 になる時間 = {t10:.3f} s、振動の回数 = {t10 * f2:.0f} 回")
```

$\gamma=\omega_0/(2Q)=2\pi\times440/2000\approx1.38\ \mathrm{1/s}$ なので、$e^{-\gamma t}=1/10$ から $t=\ln10/\gamma\approx1.67\ \mathrm{s}$、その間に約 730 回振動します（$Q$ の 0.73 倍の目安と同じです）。

### 例題3の解答

```python
m3, k3, x03 = 2.0, 800.0, 0.020
bc_3 = 2 * np.sqrt(m3 * k3)
print(f"b_c = {bc_3:.1f} kg/s")

t3 = np.linspace(0, 3, 30001)
for label, b in [("0.5 b_c", 0.5 * bc_3), ("b_c", bc_3), ("2 b_c", 2 * bc_3)]:
    xx = x_exact(b, t3, m=m3, k=k3, x0=x03)
    outside = np.where(np.abs(xx) > 0.02 * x03)[0]
    print(f"b = {label:7s}（{b:5.1f} kg/s）：落ち着くまで {t3[outside[-1]]:.3f} s")
```

$b_c=2\sqrt{2\times800}=80\ \mathrm{kg/s}$ です。落ち着くまでの時間は、$0.5b_c$（40 kg/s）で約 0.40 s、$b_c$（80 kg/s）で約 0.29 s、$2b_c$（160 kg/s）で約 0.74 s で、この 3 つでは臨界減衰が最も速く落ち着きます。$0.5b_c$ は反対側へ $x_0$ の 16 % ほど行き過ぎ、振れ戻ったときも 2 % の帯を少しはみ出すので、そのぶん遅くなります。$2b_c$ は抵抗が強すぎてゆっくり戻ります。

### 例題4の解答

```python
m4, k4, x04, b4 = 0.50, 50.0, 0.050, 0.5
gamma_4 = b4 / (2 * m4)
wd_4 = np.sqrt(k4 / m4 - gamma_4**2)
Td_4 = 2 * np.pi / wd_4
sol4 = solve_ivp(lambda t, y: [y[1], -(k4 * y[0] + b4 * y[1]) / m4],
                 [0, Td_4], [x04, 0.0], t_eval=[0, Td_4], rtol=1e-10, atol=1e-12)
E_start = 0.5 * k4 * x04**2
E_end = 0.5 * m4 * sol4.y[1, -1]**2 + 0.5 * k4 * sol4.y[0, -1]**2
print(f"T_d = {Td_4:.4f} s、失った割合（数値）= {1 - E_end / E_start:.4f}")
print(f"式 1 - exp(-2γ T_d) = {1 - np.exp(-2 * gamma_4 * Td_4):.4f}、近似 2π/Q = {2 * np.pi / 10:.4f}")
```

数値で解いた結果は約 0.467（47 %）で、式 $1-e^{-2\gamma T_d}$ とぴったり合います。近似 $2\pi/Q=0.628$ は、$Q=10$ ではまだかなりずれています（ずれの割合はおよそ $\pi/Q$ で、$Q=10$ では 3 割ほどです）。

次の回：第5回「外から揺らす振動と共振」
