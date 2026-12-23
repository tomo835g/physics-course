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

# 教材9「解析力学」第8回　ハミルトニアンとハミルトンの方程式

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/9_analytical_mechanics/08_hamilton_equations.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

**この回でできるようになること**

- ラグランジアン $L(q, \dot{q})$ から、速度 $\dot{q}$ を運動量 $p = \partial L/\partial \dot{q}$ で書き直して、ハミルトニアン $H(q, p) = p\dot{q} - L$ を SymPy で作れ、それが全エネルギーになる条件を言える
- ハミルトンの方程式 $\dot{q} = \partial H/\partial p$、$\dot{p} = -\partial H/\partial q$ を導き、ラグランジュの方程式と同じ運動になることを、振り子と中心力で確かめられる
- 1階の式2本を少しずつ解くとき、オイラー法ではエネルギーがずれていき、シンプレクティック・オイラー法やベルレ法ではずれが増えないことを、ばねと惑星の軌道で示せる

**先に済ませておく回**：第7回「対称性があると保存する量がある（ネーターの定理）」（運動量 $p = \partial L/\partial \dot{q}$ と、エネルギー関数 $E = \dot{q}\,\partial L/\partial \dot{q} - L$ を使います。第5回「ラグランジュの方程式で振り子やばねを解く」の $L = T - V$ を書く手順も使います）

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

カーナビやスマホの地図が使う GPS の衛星は、どこを飛んでいるかを前もって計算して、その予報を電波で配っています。日食がいつどこで見えるかは、何百年も先まで計算されています。こうした計算では、運動方程式をコンピュータで少しずつ、何万回、何億回と解き進めます。そのとき、小さな誤差が1回ごとに同じ向きにたまっていくと、長い時間の後には答えがまるで違ってしまいます。

この回では、第5回から使ってきたラグランジュの方程式を、もう一つの形に書き直します。主役を速度 $\dot{q}$ から **運動量** $p$ に替え、第7回で出てきたエネルギー関数 $E$ を **ハミルトニアン** $H$ と名前を変えて中心に置く書き方です。式は1階の微分方程式2本という、きれいな形になります。そして、この形をよく見ると、長い時間解いてもエネルギーがずれていかない解き方が見えてきます。

## なぜ運動量 p を主役にするのか

第7回では、座標 $q$ に共役な運動量（一般化運動量）

$$
p = \frac{\partial L}{\partial \dot{q}}
$$

が大事な役をしました。$q$ がふつうの位置 $x$ なら $p = m\dot{x}$、角度なら角運動量です。この $p$ を主役にしたい理由は3つあります。

- **保存する量がそのまま見える**：第7回で見たとおり、$L$ に $q$ が現れなければ $p$ が一定です。速度 $\dot{q}$ のほうは、角運動量が一定でも $\dot{\varphi} = p_\varphi/(mr^2)$ のように変わり続けます。保存するのは $p$ で、$\dot{q}$ ではありません
- **運動方程式の形がそろう**：ラグランジュの方程式は、$q$ について2階の微分方程式でした。$q$ と $p$ の2つを使うと、どちらも1階の、形のそろった2本の式になります（この回の後半）
- **この先の物理で使う**：量子力学や統計力学（たくさんの粒子の集まりの物理）は、$q$ と $p$ とハミルトニアンを使って組み立てられています（第10回「量子力学と統計力学へのつながり」）

運動の様子を決めるには、ある時刻での位置と速度の2つが要ります（ボールを投げるとき、どこから、どの速さで投げるか）。これを、位置と運動量の2つ $(q, p)$ で言い換えるのがこの回です。$p = m\dot{q}$ なら、言い換えは $m$ を掛けるだけですが、角度の座標や、後で見る回る輪の上の玉のような場合には、$p$ と $\dot{q}$ の関係はもっと込み入ります。

## 速度を運動量で書き直す：ハミルトニアン

第7回のエネルギー関数を、もう一度書きます。

$$
E = \dot{q}\,\frac{\partial L}{\partial \dot{q}} - L = p\dot{q} - L
$$

この右辺の中の $\dot{q}$ を、すべて $q$ と $p$ で書き直したものを **ハミルトニアン** と呼び、$H(q, p)$ と書きます。

$$
H(q, p) = p\,\dot{q} - L \qquad (\text{右辺の } \dot{q} \text{ は } q \text{ と } p \text{ で書き直す})
$$

中身は第7回の $E$ と同じ量で、何の文字で表すかだけが違います。$E$ は $q$ と $\dot{q}$ で表し、$H$ は $q$ と $p$ で表します。座標が2つ以上なら、$H = \sum_i p_i\dot{q}_i - L$ です。

ばね（質量 $m$、ばね定数 $k$）で手順を追います。$L = \frac{1}{2}m\dot{q}^2 - \frac{1}{2}kq^2$ です。

1. 運動量を求める：$p = \partial L/\partial \dot{q} = m\dot{q}$
2. 速度を運動量で書く：$\dot{q} = p/m$
3. 代入する：$H = p\cdot\dfrac{p}{m} - \left(\dfrac{1}{2}m\dfrac{p^2}{m^2} - \dfrac{1}{2}kq^2\right) = \dfrac{p^2}{2m} + \dfrac{1}{2}kq^2$

運動エネルギーが $\dfrac{p^2}{2m}$（$\frac{1}{2}mv^2$ を $p = mv$ で書いたもの）に変わって、位置エネルギーと足されています。単位を見ると、$p\dot{q}$ は (kg·m/s)·(m/s) = kg·m²/s² = J で、$L$ と同じエネルギーの単位です。

この手順を SymPy の関数にします。この回では、$q$ と $\dot{q}$ と $p$ を、時間の関数ではなく別々の記号として扱います（$H$ は $q$ と $p$ の式なので、そのほうが扱いやすいからです）。

```python
def hamiltonian(L, qs, vs, ps):
    """L(q, q') から H(q, p) を作る。qs：座標、vs：速度 q' を表す記号、ps：運動量を表す記号（どれもリスト）"""
    p_of_v = [sp.diff(L, v) for v in vs]                                   # 1. p = ∂L/∂q'
    v_of_p = sp.solve([sp.Eq(p, pv) for p, pv in zip(ps, p_of_v)], vs, dict=True)[0]   # 2. q' を p で書く
    H = sum(p * v for p, v in zip(ps, vs)) - L                             # p q' − L（まだ q' を含む）
    return sp.simplify(H.subs(v_of_p))                                     # 3. q' を p の式に置き換える

m, k, g_s, ell, GM = sp.symbols('m k g ell GM', positive=True)
q, v, p = sp.symbols('q qdot p')

L_spring = sp.Rational(1, 2) * m * v**2 - sp.Rational(1, 2) * k * q**2
print("ばね  ：H =", hamiltonian(L_spring, [q], [v], [p]))
```

手で求めたのと同じ $H = \dfrac{p^2}{2m} + \dfrac{1}{2}kq^2$ が出ました。振り子（長さ $\ell$、真下からの角度 $\theta$）と、太陽のまわりを回る物（極座標 $r$、$\varphi$）でも作ります。

```python
th, thd, p_th = sp.symbols('theta thetadot p_theta')
r, rd, p_r = sp.symbols('r rdot p_r', positive=True)
phi, phid, p_phi = sp.symbols('phi phidot p_phi')

L_pend = sp.Rational(1, 2) * m * ell**2 * thd**2 + m * g_s * ell * sp.cos(th)
L_central = sp.Rational(1, 2) * m * (rd**2 + r**2 * phid**2) + GM * m / r

H_pend = hamiltonian(L_pend, [th], [thd], [p_th])
H_central = hamiltonian(L_central, [r, phi], [rd, phid], [p_r, p_phi])
print("振り子：H =", H_pend)
print("中心力：H =", H_central)
```

振り子では $H = \dfrac{p_\theta^2}{2m\ell^2} - mg\ell\cos\theta$ です。$p_\theta = m\ell^2\dot{\theta}$ は支点のまわりの角運動量で、$\dfrac{p_\theta^2}{2m\ell^2}$ に $p_\theta$ を戻すと $\frac{1}{2}m\ell^2\dot{\theta}^2$（おもりの運動エネルギー）になります。中心力では

$$
H = \frac{p_r^2}{2m} + \frac{p_\varphi^2}{2mr^2} - \frac{GMm}{r}
$$

です。$\varphi$ は $H$ にも現れません。$p_\varphi$（角運動量）が一定なので、$\dfrac{p_\varphi^2}{2mr^2}$ は $r$ だけで決まる量になり、$r$ の運動は「$-\dfrac{GMm}{r} + \dfrac{p_\varphi^2}{2mr^2}$ という位置エネルギーの中を動く1つの座標の運動」として見られます。第7回でいう保存する量が、$H$ の形の上でそのまま役に立つ例です。

### 書き直しを絵で見る（ルジャンドル変換）

$L$ から $H$ を作るこの書き直しを、数学では **ルジャンドル変換** と呼びます（フランスの数学者アドリアン＝マリ・ルジャンドル、1752〜1833 の名前から）。位置 $q$ を決めておいて、$L$ を速度 $\dot{q}$ の関数としてグラフに描くと、意味が見えます。

- ある速度 $\dot{q}_0$ での $L$ のグラフの傾きが $p = \partial L/\partial \dot{q}$
- その点で引いた接線が縦軸と交わる高さは $L - p\dot{q}_0$ で、これは $-H$

つまり、$H$ は「傾き $p$ の接線が、縦軸をどれだけ下で切るか」です。ばねで、位置 $q = 0.05$ m、速度 $\dot{q}_0 = 0.4$ m/s のときを描きます（$m = 0.5$ kg、$k = 20$ N/m とします）。

```python
m_v, k_v = 0.5, 20.0          # 質量 [kg]、ばね定数 [N/m]
q_fix, v0 = 0.05, 0.4         # 位置 [m]、速度 [m/s]

vv = np.linspace(-0.2, 0.8, 200)
L_of_v = 0.5 * m_v * vv**2 - 0.5 * k_v * q_fix**2       # 位置を決めたときの L（速度の関数）
p0 = m_v * v0                                             # 傾き = 運動量 [kg·m/s]
L0 = 0.5 * m_v * v0**2 - 0.5 * k_v * q_fix**2
H0 = p0 * v0 - L0                                         # ハミルトニアン [J]

plt.figure(figsize=(7, 4.5))
plt.plot(vv, L_of_v, label="L（位置を決めて、速度の関数として見る）")
plt.plot(vv, L0 + p0 * (vv - v0), "--", label=f"接線（傾き p = {p0:.2f} kg·m/s）")
plt.plot(v0, L0, "o", color="k")
plt.plot(0, -H0, "s", color="crimson", label=f"縦軸との交点 = −H = {-H0:.3f} J")
plt.axhline(0, color="gray", lw=0.8)
plt.axvline(0, color="gray", lw=0.8)
plt.xlabel("速度 $\\dot{q}$ [m/s]")
plt.ylabel("L [J]")
plt.title("ルジャンドル変換：接線の傾きが p、縦軸の切り口が −H")
plt.legend()
plt.grid(True)
plt.show()
print(f"H = {H0:.4f} J、 運動エネルギー + 位置エネルギー = {0.5 * m_v * v0**2 + 0.5 * k_v * q_fix**2:.4f} J")
```

接線は縦軸を −0.065 J で切り、$H = 0.065$ J は運動エネルギー 0.04 J と位置エネルギー 0.025 J の和に一致します。

この書き直しができるのは、傾き $p$ を1つ決めると、その傾きになる速度 $\dot{q}$ が1つに決まるときです。$L$ のグラフが下に凸な放物線（$T$ が $\frac{1}{2}m\dot{q}^2$ の形）なら、速度が大きいほど傾きも大きいので、いつでも1つに決まります。この回で扱う例はすべてこの場合です。

### やってみよう

上のセルの `v0` を `0.0` や `-0.1` に変えて、接線と $-H$ がどう動くかを見ましょう。速度が 0 のとき、$H$ は何エネルギーだけになりますか。

## ハミルトニアンはいつ全エネルギーになるか

上の3つの例では、$H$ は「運動エネルギー + 位置エネルギー」でした。第7回で見たとおり、$E$（つまり $H$）が $T + V$ になるのは、次の3つがそろうときです。

- 座標の選び方が時間によらない（動く台や回る板に乗った座標ではない）
- $T$ が速度について2次の項だけでできている（速度の1次の項や、速度を含まない項が無い）
- $V$ が速度を含まない

そろわない例として、第7回で名前だけ出した「決まった速さで回される輪に通した玉」を調べます。半径 $R$ の針金の輪が、縦の直径を軸にして、モーターで角速度 $\omega$ のまま回されています。玉は摩擦なく輪の上を滑り、輪の一番下からの角度を $\theta$ とします。玉の速さは、輪に沿った動き $R\dot{\theta}$ と、輪と一緒に回る動き $R\sin\theta\cdot\omega$ が直角に合わさったものなので

$$
L = \frac{1}{2}mR^2\left(\dot{\theta}^2 + \omega^2\sin^2\theta\right) + mgR\cos\theta
$$

です。$T$ に速度を含まない項 $\frac{1}{2}mR^2\omega^2\sin^2\theta$ があります（$\theta$ という座標が、回る輪に乗っているからです）。

```python
R, w = sp.symbols('R omega', positive=True)
L_hoop = sp.Rational(1, 2) * m * R**2 * (thd**2 + w**2 * sp.sin(th)**2) + m * g_s * R * sp.cos(th)
H_hoop = hamiltonian(L_hoop, [th], [thd], [p_th])
T_plus_V = (sp.Rational(1, 2) * m * R**2 * (thd**2 + w**2 * sp.sin(th)**2) - m * g_s * R * sp.cos(th)).subs(thd, p_th / (m * R**2))
print("H     =", H_hoop)
print("T + V =", sp.simplify(T_plus_V))
print("H − (T + V) =", sp.simplify(H_hoop - T_plus_V))
```

$H$ と $T + V$ は、$mR^2\omega^2\sin^2\theta$ だけ違います。$L$ は時刻を直接含まないので、第7回の結果から $H$ は保存します。では $T + V$ はどうでしょう。$R = 0.2$ m、$\omega = 10$ rad/s、$m = 0.01$ kg（10 g の玉）として、数値で確かめます。運動方程式は、この後の節で出すハミルトンの方程式を先取りして使います（今は「$H$ から作った方程式」と思って読み進めてください）。

```python
vals_hoop = {m: 0.01, R: 0.2, w: 10.0, g_s: g}           # kg、m、rad/s、m/s^2
H_num = H_hoop.subs(vals_hoop)
dth = sp.lambdify([th, p_th], sp.diff(H_num, p_th))        # θ の変わり方 = ∂H/∂p
dp = sp.lambdify([th, p_th], -sp.diff(H_num, th))          # p の変わり方 = −∂H/∂θ
energy_H = sp.lambdify([th, p_th], H_num)
energy_TV = sp.lambdify([th, p_th], T_plus_V.subs(vals_hoop))

sol = solve_ivp(lambda t_, s: [dth(*s), dp(*s)], [0, 3], [0.3, 0.0],
                t_eval=np.linspace(0, 3, 601), rtol=1e-10, atol=1e-13)
H_t = energy_H(*sol.y)
TV_t = energy_TV(*sol.y)

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(sol.t, np.degrees(sol.y[0]))
axes[0].set_ylabel("輪の一番下からの角度 θ [度]")
axes[1].plot(sol.t, H_t * 1e3, label="H")
axes[1].plot(sol.t, TV_t * 1e3, label="T + V")
axes[1].set_ylabel("エネルギー [mJ]")
axes[1].legend()
for ax in axes:
    ax.set_xlabel("時間 t [s]")
    ax.grid(True)
plt.tight_layout()
plt.show()
print(f"H のずれの最大 {np.ptp(H_t):.1e} J、 T + V の変わる幅 {np.ptp(TV_t) * 1e3:.2f} mJ")
```

玉は輪の上で、一番下から約 17 度と約 89 度の間を行ったり来たりします。$H$ は 10⁻¹¹ J 程度より小さいずれで一定ですが、$T + V$ は約 36 mJ の幅で増えたり減ったりします。玉が輪を上っていくと、軸から離れて、輪と一緒に回る速さ $R\omega\sin\theta$ が増えます。輪を一定の速さで回し続けるために、モーターが玉に仕事をしたり、玉から仕事をされたりしているので、玉の $T + V$ は保存しません。それでも、$L$ が時刻を含まないので $H$ は保存します。$H$ は、いつも全エネルギーとは限らないが、$L$ が時刻を含まなければ保存する量、と覚えておきましょう。

### やってみよう

`vals_hoop` の `w: 10.0` を `w: 0.0`（輪を回さない）に変えて動かしましょう。$H$ と $T + V$ の2本の線はどうなりますか。$H - (T + V)$ の式からも説明しましょう。

## ハミルトンの方程式

$H(q, p)$ が手に入ったので、運動方程式を $q$ と $p$ で書きます。座標が1つのときで示します。$H$ の中で、速度は $q$ と $p$ の関数 $\dot{q}(q, p)$ として入っています。

$$
H(q, p) = p\,\dot{q}(q, p) - L\bigl(q, \dot{q}(q, p)\bigr)
$$

これを $p$ で偏微分します（$q$ は止めておく）。積の微分と連鎖律（$L$ は $\dot{q}$ を通して $p$ によって変わる）を使うと

$$
\frac{\partial H}{\partial p} = \dot{q} + p\,\frac{\partial \dot{q}}{\partial p} - \frac{\partial L}{\partial \dot{q}}\frac{\partial \dot{q}}{\partial p} = \dot{q}
$$

です（$\partial L/\partial \dot{q} = p$ なので、2つ目と3つ目の項が打ち消し合います）。次に $q$ で偏微分します（$p$ は止めておく）。$L$ は $q$ から直接と、$\dot{q}$ を通しての、2つの道で変わるので

$$
\frac{\partial H}{\partial q} = p\,\frac{\partial \dot{q}}{\partial q} - \frac{\partial L}{\partial q} - \frac{\partial L}{\partial \dot{q}}\frac{\partial \dot{q}}{\partial q} = -\frac{\partial L}{\partial q}
$$

です。最後に、ラグランジュの方程式 $\dfrac{d}{dt}\dfrac{\partial L}{\partial \dot{q}} = \dfrac{\partial L}{\partial q}$ の左辺は $\dot{p}$ なので、$\dfrac{\partial L}{\partial q} = \dot{p}$ です。まとめると

$$
\boxed{\;\dot{q} = \frac{\partial H}{\partial p}, \qquad \dot{p} = -\frac{\partial H}{\partial q}\;}
$$

これが **ハミルトンの方程式** です。座標が2つ以上なら、座標ごとに2本ずつ、同じ形の式が並びます。

ばねの $H = \dfrac{p^2}{2m} + \dfrac{1}{2}kq^2$ で読んでみます。

- $\dot{q} = \partial H/\partial p = p/m$：位置の変わり方は、運動量 ÷ 質量（速度の定義そのもの）
- $\dot{p} = -\partial H/\partial q = -kq$：運動量の変わり方は、ばねの力（運動方程式そのもの）

単位も見ます。$\partial H/\partial p$ は J ÷ (kg·m/s) = (kg·m²/s²)/(kg·m/s) = m/s で、$\dot{q}$ の単位です。$\partial H/\partial q$ は J/m = N で、$\dot{p}$（運動量の毎秒の変わり方）の単位 (kg·m/s)/s = N と合います。

ラグランジュの方程式は「2階の式が1本」でしたが、ハミルトンの方程式は「1階の式が2本」です。運動の中身は同じで、書き方が違うだけです。

**$H$ が保存するわけ**も、この形からすぐ分かります。$H$ が時刻を直接含まなければ、運動に沿って時間で微分すると、連鎖律とハミルトンの方程式から

$$
\frac{dH}{dt} = \frac{\partial H}{\partial q}\dot{q} + \frac{\partial H}{\partial p}\dot{p} = \frac{\partial H}{\partial q}\frac{\partial H}{\partial p} - \frac{\partial H}{\partial p}\frac{\partial H}{\partial q} = 0
$$

です。2つの項が、符号の違いでぴったり打ち消し合います。$\dot{p}$ の式についているマイナスが、ここで効いています（$H$ が時刻を直接含むときは、$\dfrac{dH}{dt} = \dfrac{\partial H}{\partial t}$ が残り、これは第7回の $-\dfrac{\partial L}{\partial t}$ と同じものです）。

### ラグランジュの方程式と同じ答えになるかを SymPy で確かめる

本当に同じ運動になるかを、SymPy で確かめます。手順は次のとおりです。

1. ハミルトンの方程式から $\dot{q} = \partial H/\partial p$ を作り、それをもう一度時間で微分して $\ddot{q}$ を出す（連鎖律で $\dfrac{d}{dt} = \dot{q}\dfrac{\partial}{\partial q} + \dot{p}\dfrac{\partial}{\partial p}$ とし、$\dot{q}$、$\dot{p}$ にはハミルトンの方程式を入れる）
2. 出てきた式の $p$ に $p = \partial L/\partial \dot{q}$ を入れて、$q$ と $\dot{q}$ の式に戻す
3. ラグランジュの方程式から出した $\ddot{q}$ と比べる

ラグランジュの方程式の左辺 $\dfrac{d}{dt}\dfrac{\partial L}{\partial \dot{q}_i}$ も、連鎖律で $\sum_j\left(\dfrac{\partial^2 L}{\partial \dot{q}_i\partial q_j}\dot{q}_j + \dfrac{\partial^2 L}{\partial \dot{q}_i\partial \dot{q}_j}\ddot{q}_j\right)$ と書けるので、それを使って加速度 $\ddot{q}$ について解きます。

```python
def hamilton_equations(H, qs, ps):
    """ハミルトンの方程式の右辺：q' = ∂H/∂p、p' = −∂H/∂q"""
    return [sp.diff(H, p_) for p_ in ps], [-sp.diff(H, q_) for q_ in qs]

def acc_from_lagrange(L, qs, vs):
    """ラグランジュの方程式を加速度 q'' について解く（d/dt を連鎖律で書いて）"""
    n = len(qs)
    a = sp.symbols(f'a0:{n}')
    eqs = []
    for i in range(n):
        dLdv = sp.diff(L, vs[i])
        lhs = sum(sp.diff(dLdv, qs[j]) * vs[j] + sp.diff(dLdv, vs[j]) * a[j] for j in range(n))
        eqs.append(sp.Eq(lhs, sp.diff(L, qs[i])))
    sol = sp.solve(eqs, a, dict=True)[0]
    return [sp.simplify(sol[a_]) for a_ in a]

def acc_from_hamilton(L, H, qs, vs, ps):
    """ハミルトンの方程式から q'' を出し、p = ∂L/∂q' を入れて q と q' の式に戻す"""
    dq, dp_ = hamilton_equations(H, qs, ps)
    accs = []
    for f in dq:
        df = sum(sp.diff(f, q_) * dq_ for q_, dq_ in zip(qs, dq)) + sum(sp.diff(f, p_) * d for p_, d in zip(ps, dp_))
        accs.append(df)
    back = {p_: sp.diff(L, v_) for p_, v_ in zip(ps, vs)}   # p を q と q' の式に戻す
    return [sp.simplify(a_.subs(back)) for a_ in accs]

for name, L_, H_, qs, vs, ps in [("振り子", L_pend, H_pend, [th], [thd], [p_th]),
                                 ("中心力", L_central, H_central, [r, phi], [rd, phid], [p_r, p_phi])]:
    dq, dp_ = hamilton_equations(H_, qs, ps)
    print(f"{name}：ハミルトンの方程式  q' = {dq}、 p' = {dp_}")
    aL = acc_from_lagrange(L_, qs, vs)
    aH = acc_from_hamilton(L_, H_, qs, vs, ps)
    print(f"      ラグランジュから q'' = {aL}")
    print(f"      差 = {[sp.simplify(x - y) for x, y in zip(aL, aH)]}")
```

どちらも差は 0 です。振り子では $\dot{\theta} = p_\theta/(m\ell^2)$、$\dot{p}_\theta = -mg\ell\sin\theta$ の2本から、第5回と同じ $\ddot{\theta} = -(g/\ell)\sin\theta$ が出ます。中心力では、$\dot{p}_\varphi = 0$（角運動量の保存）がハミルトンの方程式の1本としてそのまま出てきます。$H$ に $\varphi$ が現れないので、$-\partial H/\partial \varphi = 0$ だからです。

### やってみよう

上のセルのリストに、ばね `("ばね", L_spring, hamiltonian(L_spring, [q], [v], [p]), [q], [v], [p])` を足して動かしましょう。ハミルトンの方程式は、上で手で読んだ2本と一致しますか。

## 1階の式2本は、数値で解きやすい

ハミルトンの方程式は、「今の $(q, p)$ が分かれば、$q$ と $p$ の変わり方がすぐ分かる」という形をしています。これは、`solve_ivp` に渡す形（状態の変わり方を返す関数）そのものです。第5回では、ラグランジュの方程式を加速度について解いてから「位置の変わり方 = 速度、速度の変わり方 = 加速度」と組み直しましたが、ハミルトンの方程式では、その手間がありません。

振り子を、ハミルトンの方程式から解きます。$m = 1$ kg、$\ell = 1$ m、最初は $\theta = 1$ rad（約 57 度）で静かに放します。比べるために、ラグランジュの方程式から出した加速度でも解きます。

```python
def make_hamilton_rhs(H, qs, ps, values):
    """ハミルトンの方程式から solve_ivp に渡す関数を作る。状態は s = [q..., p...]"""
    dq, dp_ = hamilton_equations(H.subs(values), qs, ps)
    f = sp.lambdify([qs, ps], dq + dp_, 'numpy')
    n = len(qs)
    return lambda t_, s: f(s[:n], s[n:])

vals_pend = {m: 1.0, ell: 1.0, g_s: g}     # kg、m、m/s^2
rhs_H = make_hamilton_rhs(H_pend, [th], [p_th], vals_pend)
acc_L = sp.lambdify([th, thd], acc_from_lagrange(L_pend, [th], [thd])[0].subs(vals_pend))
rhs_L = lambda t_, s: [s[1], acc_L(s[0], s[1])]     # 状態は [θ, θ']

t_eval = np.linspace(0, 10, 1001)
sol_H = solve_ivp(rhs_H, [0, 10], [1.0, 0.0], t_eval=t_eval, rtol=1e-10, atol=1e-12)
sol_L = solve_ivp(rhs_L, [0, 10], [1.0, 0.0], t_eval=t_eval, rtol=1e-10, atol=1e-12)
print(f"θ の差の最大 = {np.max(np.abs(sol_H.y[0] - sol_L.y[0])):.1e} rad")
print(f"p_θ と m ℓ² θ' の差の最大 = {np.max(np.abs(sol_H.y[1] - 1.0 * 1.0**2 * sol_L.y[1])):.1e} kg·m²/s")

plt.figure(figsize=(7, 4))
plt.plot(sol_H.t, sol_H.y[0], label="ハミルトンの方程式から")
plt.plot(sol_L.t, sol_L.y[0], "--", label="ラグランジュの方程式から")
plt.xlabel("時間 t [s]")
plt.ylabel("角度 θ [rad]")
plt.title("振り子：2つの書き方で同じ運動")
plt.legend()
plt.grid(True)
plt.show()
```

2つの答えは、表示した桁ではまったく同じ数になりました。どちらも $\ddot{\theta} = -(g/\ell)\sin\theta$ と同じ運動を解いていて、しかもいまは $m = 1$ kg、$\ell = 1$ m なので、$p_\theta = m\ell^2\dot{\theta}$ の掛け算・割り算で数が変わらず、コンピュータの中でもまったく同じ計算になるからです。

## オイラー法ではエネルギーがずれていく

`solve_ivp` の中で何が起きているかを見るために、自分で少しずつ解いてみます。一番簡単なのは **オイラー法** で、短い時間 $\Delta t$ の間は変わり方が一定だとして

$$
q_{n+1} = q_n + \Delta t\,\frac{\partial H}{\partial p}(q_n, p_n), \qquad p_{n+1} = p_n - \Delta t\,\frac{\partial H}{\partial q}(q_n, p_n)
$$

と進めます。添え字の $n$ は $n$ 歩目を表します。ばね（$m = 0.5$ kg、$k = 20$ N/m、周期 $T = 2\pi\sqrt{m/k} \approx 0.99$ s）を、0.1 m 引っ張って放し、1周期を 100 歩（$\Delta t \approx 0.0099$ s）で 10 周期ぶん解きます。

ほとんど同じ手間で、もっと良い進め方が2つあります。

- **シンプレクティック・オイラー法**：先に運動量を進め、**進めたばかりの新しい運動量で** 位置を進める。$p_{n+1} = p_n - \Delta t\,\dfrac{\partial H}{\partial q}(q_n)$、$q_{n+1} = q_n + \Delta t\,\dfrac{p_{n+1}}{m}$
- **ベルレ法**（**リープフロッグ法**、蛙跳び法とも呼ぶ）：運動量を半歩進め、位置を1歩進め、新しい位置での力で運動量をもう半歩進める

オイラー法との違いは、計算の順番と、どの時点の値を使うかだけです。ここでは、$H = \dfrac{p^2}{2m} + V(q)$ の形（運動エネルギーが運動量だけ、位置エネルギーが位置だけで決まる形）のときの書き方にします。この形なら、$\partial H/\partial q$ は力の符号を変えたもの（$-\partial H/\partial q = -dV/dq$ = 力）です。

```python
def euler_step(q, p, force, m, dt):
    """オイラー法：今の q, p だけを使って、両方を同時に進める"""
    return q + dt * p / m, p + dt * force(q)

def symplectic_euler_step(q, p, force, m, dt):
    """シンプレクティック・オイラー法：先に p を進め、新しい p で q を進める"""
    p_new = p + dt * force(q)
    return q + dt * p_new / m, p_new

def leapfrog_step(q, p, force, m, dt):
    """ベルレ法（リープフロッグ法）：p を半歩、q を1歩、新しい q の力で p をもう半歩"""
    p_half = p + 0.5 * dt * force(q)
    q_new = q + dt * p_half / m
    return q_new, p_half + 0.5 * dt * force(q_new)

def integrate(step, force, q0, p0, m, dt, n_steps):
    """step を n_steps 回くり返し、各時刻の q と p を配列で返す"""
    qs, ps = [q0], [p0]
    q_, p_ = q0, p0
    for _ in range(n_steps):
        q_, p_ = step(q_, p_, force, m, dt)
        qs.append(q_)
        ps.append(p_)
    return np.array(qs), np.array(ps)

m_s, k_s = 0.5, 20.0                          # 質量 [kg]、ばね定数 [N/m]
T_s = 2 * np.pi * np.sqrt(m_s / k_s)          # 周期 [s]
spring_force = lambda q_: -k_s * q_           # ばねの力 [N]
spring_energy = lambda q_, p_: p_**2 / (2 * m_s) + 0.5 * k_s * q_**2   # H [J]
q0_s, p0_s = 0.1, 0.0                         # 0.1 m 引っ張って、静かに放す
E0_s = spring_energy(q0_s, p0_s)
print(f"周期 T = {T_s:.4f} s、 最初のエネルギー = {E0_s:.3f} J")

dt = T_s / 100
n_steps = 1000                                # 10 周期
times = np.arange(n_steps + 1) * dt
methods = [("オイラー法", euler_step), ("シンプレクティック・オイラー法", symplectic_euler_step),
           ("ベルレ法", leapfrog_step)]

fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
for name, step in methods:
    qs_, ps_ = integrate(step, spring_force, q0_s, p0_s, m_s, dt, n_steps)
    E_ = spring_energy(qs_, ps_)
    axes[0].plot(times, qs_, label=name)
    axes[1].plot(times, E_ / E0_s, label=name)
    print(f"{name}：10 周期後のエネルギー = 最初の {E_[-1] / E0_s:.4f} 倍、 途中のずれの最大 {np.max(np.abs(E_ / E0_s - 1)):.1e}")
axes[0].set_ylabel("位置 q [m]")
axes[0].set_title("ばねの位置")
axes[1].set_yscale("log")
axes[1].set_ylabel("エネルギー ÷ 最初のエネルギー（対数の目盛り）")
axes[1].set_title("オイラー法だけ、エネルギーが増え続ける")
for ax in axes:
    ax.set_xlabel("時間 t [s]")
    ax.grid(True, which="both", alpha=0.4)
axes[0].legend()
plt.tight_layout()
plt.show()
```

オイラー法では、振れ幅がどんどん大きくなり、10 周期でエネルギーが最初の約 51 倍になります。摩擦も外からの力も無いのに、計算の上だけでエネルギーが湧いてくるのです。シンプレクティック・オイラー法では、エネルギーは最初の値から ±3 % ほどの幅で上下しますが、増え続けはしません。ベルレ法では、ずれは 0.1 % ほどで、グラフでは 1 の線にほとんど重なります。

### なぜオイラー法ではエネルギーが増えるのか

ばねなら、1歩でエネルギーが何倍になるかを、文字のまま計算できます。オイラー法の1歩 $q' = q + \Delta t\,p/m$、$p' = p - \Delta t\,kq$ を $H$ に入れます。シンプレクティック・オイラー法では、$H$ の代わりに、$H$ から少しだけずれた量 $\tilde{H} = H - \dfrac{k\Delta t}{2m}qp$ を調べます。

```python
qq, pp, dt_s, ms, ks = sp.symbols('q p Delta_t m k', positive=True)
H_s = pp**2 / (2 * ms) + ks * qq**2 / 2

# オイラー法の1歩
q_e, p_e = qq + dt_s * pp / ms, pp - dt_s * ks * qq
print("オイラー法：1歩後の H ÷ 前の H =", sp.factor(sp.simplify(H_s.subs({qq: q_e, pp: p_e}, simultaneous=True) / H_s)))

# シンプレクティック・オイラー法の1歩
p_se = pp - dt_s * ks * qq
q_se = qq + dt_s * p_se / ms
H_tilde = H_s - ks * dt_s / (2 * ms) * qq * pp
print("シンプレクティック・オイラー法：1歩後の H~ − 前の H~ =",
      sp.simplify(H_tilde.subs({qq: q_se, pp: p_se}, simultaneous=True) - H_tilde))
```

オイラー法では、1歩ごとにエネルギーが必ず $1 + \dfrac{k}{m}\Delta t^2 = 1 + (\omega\Delta t)^2$ 倍になります（$\omega = \sqrt{k/m}$ は角振動数）。1歩ではわずか（いまは $\omega\Delta t = 2\pi/100$ なので 1.00395 倍）でも、いつも増える向きなので、1000 歩で $(1 + (2\pi/100)^2)^{1000} \approx 51$ 倍にたまります。

シンプレクティック・オイラー法では、$\tilde{H}$ が1歩ごとに **ぴったり** 変わりません。$\tilde{H}$ と本当のエネルギー $H$ の違いは $\dfrac{k\Delta t}{2m}qp$ だけで、$q$ と $p$ は振動するので、この違いも振動するだけです。だから $H$ は、決まった幅で上下するだけで、ずれていきません。ばねなら、ベルレ法にも同じような、ぴったり保存する量があり、本当のエネルギーとの違いは $\Delta t^2$ に比例します（もっと小さい）。ばねでない一般の運動では、こうした量はぴったりではなく近似的にしか保存しませんが、刻みを一定にしておけば、とても長い時間にわたってエネルギーのずれが決まった幅に収まることが知られています（結果だけ使います）。

「シンプレクティック」は、ハミルトンの方程式が持っている、位置と運動量の平面の上での性質（座標が1つのときは、その平面の上の図形の面積を変えないこと）を、1歩ごとの計算でも崩さない、という意味の言葉です。この性質は、第9回「位置と運動量の平面で運動を見る（位相空間）」で扱います。ここでは「ハミルトンの方程式の形を大事にした解き方は、エネルギーが決まった幅で上下するだけで、ずれていかない」とだけ覚えておきましょう。ただし、ばねや惑星のように、$H$ が時刻を含まず、エネルギーが保存するはずの運動での話です。摩擦があるときなどは、この良さは当てはまりません。

### 刻みを変えると答えはどう変わるか

刻み $\Delta t$ を、1周期の 1/50、1/100、1/200 と変えて、10 周期ぶん解いたときのエネルギーのずれを比べます。

```python
print(f"{'刻み':>8} | {'オイラー法（10周期後）':>14} | {'シンプレクティック・オイラー法':>12} | {'ベルレ法':>8}")
for n_per in [50, 100, 200]:
    dt_ = T_s / n_per
    row = []
    for name, step in methods:
        qs_, ps_ = integrate(step, spring_force, q0_s, p0_s, m_s, dt_, 10 * n_per)
        E_ = spring_energy(qs_, ps_) / E0_s
        row.append(E_[-1] if step is euler_step else np.max(np.abs(E_ - 1)))
    print(f"   T/{n_per:<4} | 最初の {row[0]:10.1f} 倍       | ずれの最大 {row[1]:.1e}            | {row[2]:.1e}")
```

オイラー法は、刻みを半分にしてもエネルギーは増え続けます（増え方が遅くなるだけで、もっと長く解けばやはり大きくずれます）。シンプレクティック・オイラー法のずれの幅は、刻みを半分にすると約半分（$\Delta t$ に比例）、ベルレ法は約 1/4（$\Delta t^2$ に比例）になります。同じ手間なら、ベルレ法がずっと正確です。

### やってみよう

ばねのグラフのセルで、`n_steps = 1000` を `n_steps = 5000`（50 周期）に変えて動かしましょう。オイラー法のエネルギーはどこまで増えますか。シンプレクティック・オイラー法とベルレ法のずれの幅は、時間がたつと大きくなりますか。

## 惑星の軌道を長い時間計算する

ばねで見た違いは、惑星の軌道を何百年、何千年と計算するときに大きく効きます。太陽のまわりを回る物（1 kg あたり）のハミルトニアンは、直交座標で

$$
H = \frac{p_x^2 + p_y^2}{2} - \frac{GM}{\sqrt{x^2 + y^2}}
$$

です（1 kg あたりなので、運動量は速度と同じ数です）。第7回と同じく、長さを au（天文単位、ちょうど 149597870700 m）、時間を年で測り、太陽の $GM$ には国際天文学連合が 2015 年に決めた値 1.3271244 × 10²⁰ m³/s² を使います。地球と同じ長半径 1 au、離心率 0.0167（地球の軌道の離心率としてよく知られた値）の軌道を、近日点から解きます。

まず、オイラー法とベルレ法で、刻みを 1 周期の 1/100（約 3.7 日）にして 20 年ぶん解き、軌道を描きます。

```python
GM_sun = 1.3271244e20 * const.Julian_year**2 / const.au**3   # 太陽の GM [au^3/年^2]
a_e, e_e = 1.0, 0.0167                                        # 長半径 [au]、離心率
q_peri = a_e * (1 - e_e)                                      # 近日点の距離 [au]
v_peri = np.sqrt(GM_sun * (1 + e_e) / q_peri)                 # 近日点での速さ [au/年]（第7回と同じ式、結果だけ使う）
P_e = 2 * np.pi * np.sqrt(a_e**3 / GM_sun)                    # 周期 [年]
print(f"太陽の GM = {GM_sun:.3f} au^3/年^2、 周期 = {P_e:.4f} 年")

def gravity(x_):
    """太陽の引力（1 kg あたり）。x_ = [x, y]"""
    return -GM_sun * x_ / np.sqrt(x_[0]**2 + x_[1]**2)**3

def kepler_energy(xs, ps):
    """1 kg あたりのエネルギー H [au^2/年^2]"""
    return 0.5 * (ps[:, 0]**2 + ps[:, 1]**2) - GM_sun / np.hypot(xs[:, 0], xs[:, 1])

x0 = np.array([q_peri, 0.0])
p0 = np.array([0.0, v_peri])
dt_k = P_e / 100

fig, axes = plt.subplots(1, 2, figsize=(11, 5))
for ax, (name, step) in zip(axes, [("オイラー法", euler_step), ("ベルレ法", leapfrog_step)]):
    xs, ps = integrate(step, gravity, x0, p0, 1.0, dt_k, 2000)   # 20 周期
    E_ = kepler_energy(xs, ps)
    ax.plot(xs[:, 0], xs[:, 1], lw=0.8)
    ax.plot(0, 0, "o", color="orange", ms=10)
    ax.set_title(f"{name}（20 年）")
    ax.set_xlabel("x [au]")
    ax.set_ylabel("y [au]")
    ax.set_aspect("equal")
    ax.grid(True)
    print(f"{name}：20 年後のエネルギー {E_[-1]:.3f}（最初 {E_[0]:.3f}） au^2/年^2、 太陽からの距離 {np.hypot(*xs[-1]):.2f} au")
plt.tight_layout()
plt.show()
```

オイラー法では、地球が1周ごとに外へずれていき、20 年で太陽から 4 au を超える所まで渦を巻いて離れていきます。エネルギーは −19.7 から −5.3 au²/年² まで増えています（エネルギーが 0 に近づくほど、太陽に弱くしか捕まっていない）。ベルレ法では、20 周しても同じ軌道の上を回っています。

次に、ベルレ法と `solve_ivp`（中身はルンゲ＝クッタ法という、1歩の中で何度も力を計算して精度を上げる方法）を、1000 周（約 1000 年）ぶん解いて比べます。`solve_ivp` は `rtol = 1e-6` にします。力を計算した回数も表示します（計算の手間の物差しです。ベルレ法は1歩ごとに力を1回計算すれば済むように書き直せるので、歩数と同じと数えます）。

```python
n_orbits = 1000
xs_lf, ps_lf = integrate(leapfrog_step, gravity, x0, p0, 1.0, dt_k, 100 * n_orbits)   # 1周 100 歩で 1000 周
t_lf = np.arange(len(xs_lf)) * dt_k
E_lf = kepler_energy(xs_lf, ps_lf)

def kepler_rhs(t_, s):
    """ハミルトンの方程式（1 kg あたり）：x' = p、p' = 力。s = [x, y, px, py]"""
    f = gravity(s[:2])
    return [s[2], s[3], f[0], f[1]]

sol_rk = solve_ivp(kepler_rhs, [0, n_orbits * P_e], [*x0, *p0], rtol=1e-6, atol=1e-9)
E_rk = kepler_energy(sol_rk.y[:2].T, sol_rk.y[2:].T)
E0_k = E_lf[0]

plt.figure(figsize=(8, 4.5))
plt.semilogy(sol_rk.t, np.abs(E_rk / E0_k - 1) + 1e-16, lw=0.8, label="solve_ivp（rtol = 1e-6）")
plt.semilogy(t_lf[::50], np.abs(E_lf[::50] / E0_k - 1) + 1e-16, lw=0.8, label="ベルレ法（刻み 1/100 周期）")
plt.ylim(1e-9, 1e-1)
plt.xlabel("時間 t [年]")
plt.ylabel("エネルギーの相対的なずれ（対数の目盛り）")
plt.title("1000 年の計算：ずれが増え続けるか、増えないか")
plt.legend()
plt.grid(True, which="both", alpha=0.4)
plt.show()

for t_check in [10, 100, 1000]:
    i_rk = np.searchsorted(sol_rk.t, t_check) - 1
    i_lf = min(int(round(t_check / dt_k)), len(E_lf) - 1)
    print(f"{t_check:5d} 年：solve_ivp のずれ {abs(E_rk[i_rk] / E0_k - 1):.1e}、 "
          f"ベルレ法のずれ（それまでの最大） {np.max(np.abs(E_lf[:i_lf + 1] / E0_k - 1)):.1e}")
print(f"力を計算した回数：solve_ivp {sol_rk.nfev}、 ベルレ法 {len(xs_lf) - 1}")
```

`solve_ivp` のずれは、10 年、100 年、1000 年と、おおよそ時間に比例して増え続け、1000 年で 0.2 % ほどになります。ベルレ法のずれは、最初の1年で 7 × 10⁻⁵ ほどの幅になった後、1000 年たっても増えません。しかも、力を計算した回数はベルレ法のほうが少ない（約半分）のです。

ただし、ベルレ法なら何でも正確、ではありません。

- エネルギーがずれないのは、軌道の大きさ（長半径）が保たれるということです。一方、「いつ、軌道のどこにいるか」の誤差は、ベルレ法でもたまっていきます。実際、上の計算では 1000 周後の地球は、本当なら近日点（0 度の向き）に戻っているはずが、太陽から見て −133 度ほどの向きにいます。途中の角度を追うと、本当の位置より1周と 130 度ほど（約 490 度）遅れています（例題4で確かめられます）
- `solve_ivp` も、`rtol` を小さくすれば 1000 年でのずれはずっと小さくなります（`rtol = 1e-9` なら 10⁻⁶ 程度）。違いは、刻みを細かくしても、時間がたつとずれが増え続けるかどうかです

### やってみよう

1000 周の計算のセルで、`integrate` に渡す `dt_k` を `P_e / 200` に変え、`t_lf` の行の `dt_k` も同じに変えると、ベルレ法のずれの幅はどうなるでしょうか（そのときは歩数 `100 * n_orbits` も `200 * n_orbits` に）。刻みを半分にしたので、約 1/4 になると予想してから確かめましょう。

## 実例：ゲームの中のばねと、身近な所で働くベルレ法

ゲームの中で、キャラクターがばねのように弾む床に乗っているとします。ゲームの画面は1秒に 60 回描き直すことが多く、物理の計算もその度に1歩進めることがよくあります（$\Delta t = 1/60$ s）。弾む床を、質量 60 kg、周期 0.5 s のばねとみなし（説明のための **仮の値** です）、1分間（3600 歩）計算します。

```python
m_g = 60.0                                   # 乗っている人の質量 [kg]（仮の値）
T_g = 0.5                                    # 弾む周期 [s]（仮の値）
k_g = m_g * (2 * np.pi / T_g)**2             # ばね定数 [N/m]
dt_g = 1 / 60                                # 1 コマ = 1/60 秒
n_g = 60 * 60                                # 1 分間
force_g = lambda q_: -k_g * q_
energy_g = lambda q_, p_: p_**2 / (2 * m_g) + 0.5 * k_g * q_**2
q0_g = 0.2                                   # 最初に 0.2 m 沈んでいる

t_g = np.arange(n_g + 1) * dt_g
plt.figure(figsize=(8, 4))
for name, step in [("オイラー法", euler_step), ("シンプレクティック・オイラー法", symplectic_euler_step)]:
    qs_, ps_ = integrate(step, force_g, q0_g, 0.0, m_g, dt_g, n_g)
    E_ = energy_g(qs_, ps_)
    plt.plot(t_g[:181], qs_[:181], label=name)
    i10 = 10 * 60
    print(f"{name}：10 秒後のエネルギー = 最初の {E_[i10] / E_[0]:.3g} 倍、 1 分後 = 最初の {E_[-1] / E_[0]:.3g} 倍")
plt.xlabel("時間 t [s]")
plt.ylabel("床の沈み q [m]")
plt.title("1 秒 60 コマで計算した、弾む床（最初の 3 秒）")
plt.legend()
plt.grid(True)
plt.show()
```

オイラー法では、1歩ごとにエネルギーが $1 + (\omega\Delta t)^2 \approx 1.044$ 倍になり（いまは $\omega\Delta t = 4\pi/60 \approx 0.21$）、10 秒（600 歩）でエネルギーは約 1.5 × 10¹¹ 倍という天文学的な数になります。床に乗ったキャラクターは、すぐ画面の外まで飛んでいってしまいます。シンプレクティック・オイラー法では、刻みが周期の 1/30 と粗いのに、1分たっても弾み方が変わりません（エネルギーは決まった幅で上下するだけ）。コードの違いは、2行の順番だけです。ゲームの物理の計算では、このシンプレクティック・オイラー法が、「半陰的オイラー法」などの名前でよく使われています。

ほかにも、ハミルトンの方程式の形を大事にした解き方は、身近な所で働いています。

- **分子動力学**：薬の候補の分子がたんぱく質にどうくっつくか、水がどう凍るか、などを、原子1つ1つの運動方程式を解いて調べる計算です。原子の振動はとても速いので、刻みは 1〜2 フェムト秒（10⁻¹⁵ s）ほどにとり、何百万歩、何億歩と進めます。そこで標準的に使われるのがベルレ法で、名前は、1967 年にこの方法で液体のアルゴンの模型を計算したフランスの物理学者ルー・ヴェルレ（Loup Verlet）から来ています
- **惑星の軌道の長期計算**：太陽系の惑星の運動を何百万年、何十億年と計算する研究でも、シンプレクティックな方法を進めたもの（1991 年にウィズダムとホルマンが考えた方法など）がよく使われています

## ハミルトン

ウィリアム・ローワン・ハミルトン（1805〜1865）は、アイルランドのダブリンの数学者・物理学者です。子どものころから語学と数学に並外れた才能を示し、ダブリンのトリニティ・カレッジの学生のうちに、天文学の教授とアイルランド王室天文官に選ばれました。

ハミルトンは、まず光の研究（光線がどう進み、どう集まるか）で、光の道筋全体を1つの関数で表す方法を作りました。そして、同じ考え方が物の運動にも使えることに気づき、1834 年と 1835 年に、2本の論文「力学の一般的な方法について」（On a General Method in Dynamics）と、その「第2論文」（Second Essay on a General Method in Dynamics）を、イギリスの王立協会の雑誌に発表しました。この回の $q$ と $p$ の1階の式2本は、この2本の論文で示されたものです。その後、ドイツの数学者ヤコビがこれを発展させ、この形の力学は「ハミルトン力学」と呼ばれるようになりました。

光と運動を同じ式で扱うというハミルトンの考えは、およそ 90 年後、量子力学が生まれるときの大事な手がかりの一つになりました（第10回「量子力学と統計力学へのつながり」）。ハミルトンは、1843 年に、ふつうの数（実数）や複素数を広げた「四元数」を考えたことでも知られています。四元数は、いまはコンピュータグラフィックスやスマホの向きの計算で、物の回転を表すのに使われています。

## 例題

### 例題1

「オイラー法ではエネルギーがずれていく」の節で、ばねのグラフのセルの刻み `dt = T_s / 100` を `dt = T_s / 20`（1周期を 20 歩）に、`n_steps = 1000` を `n_steps = 200`（10 周期）に変えて動かしましょう。3つの方法で、10 周期後のエネルギーとずれの最大はどう変わりますか。オイラー法の 10 周期後のエネルギーを、$(1 + (\omega\Delta t)^2)^{200}$ で計算した値とも比べましょう。確かめたら元に戻しておきましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。ω Δt を、周期 T と1周期の歩数 N を使って書くとどうなりますか。」

### 例題2

天井から、ばね定数 $k$ のばねで質量 $m$ のおもりをつるします。ばねが自然の長さのときの位置から **下向き** に $q$ をとると

$$
L = \frac{1}{2}m\dot{q}^2 - \frac{1}{2}kq^2 + mgq
$$

です（重力の位置エネルギーは、下に行くほど小さいので $-mgq$）。

1. `hamiltonian` で $H$ を作り、`hamilton_equations` でハミルトンの方程式を出しましょう。$H$ は全エネルギーですか
2. つりあいの位置（$\dot{p} = 0$ になる $q$）を求め、$m = 0.5$ kg、$k = 20$ N/m で何 cm かを計算しましょう

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。SymPy で、式 = 0 を q について解くにはどの関数を使えばよいですか。」

### 例題3

振り子（$m = 1$ kg、$\ell = 1$ m）の力は $-mg\ell\sin\theta$（$H$ を $\theta$ で微分して符号を変えたもの）、「質量」にあたるものは $m\ell^2$ です。この回の `integrate` と `euler_step`・`leapfrog_step` をそのまま使い、大きく振る振り子（最初に $\theta = 2$ rad、$p_\theta = 0$）を、刻み $\Delta t = 0.01$ s で 20 秒解いて、2つの方法でエネルギー $H = \dfrac{p_\theta^2}{2m\ell^2} - mg\ell\cos\theta$ がどう変わるかを描きましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。integrate(step, force, q0, p0, m, dt, n_steps) の m に、振り子では何を渡せばよいですか。」

### 例題4

ハミルトンの方程式で、運動量の符号をすべて逆にする（$p \to -p$）と、運動は時間を逆に回したものになります（ボールを投げ上げる映像を逆に再生しても、物理として正しい運動に見える）。

1. ばね（この回の $m = 0.5$ kg、$k = 20$ N/m、$\Delta t = T/100$）を、$q = 0.1$ m、$p = 0$ から 1000 歩進め、そこで運動量の符号を逆にして、さらに 1000 歩進めましょう。最初の位置 $q = 0.1$ m、$p = 0$ に戻りますか。オイラー法とベルレ法で比べましょう
2. 「惑星の軌道を長い時間計算する」の節の、ベルレ法で 1000 周解いた答え `xs_lf` から、1000 周後の地球が太陽から見て何度の向きにいるかを `np.arctan2` で求めましょう（本当なら近日点、つまり 0 度の向きにいるはずです）

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。integrate が返した配列の最後の q と p を使って、p の符号を変えてもう一度 integrate を呼ぶには、どう書けばよいですか。」

## この回のポイント

- ハミルトニアン $H(q, p) = p\dot{q} - L$ は、第7回のエネルギー関数を運動量 $p = \partial L/\partial \dot{q}$ で書き直したもの（ルジャンドル変換）。$L$ が時刻を含まなければ保存し、座標が時間によらず $T$ が速度の2次だけなら全エネルギー $T + V$ になる
- ハミルトンの方程式 $\dot{q} = \partial H/\partial p$、$\dot{p} = -\partial H/\partial q$ は、ラグランジュの方程式（2階の式1本）を1階の式2本に書き直したもので、同じ運動を表す
- 少しずつ解くとき、オイラー法ではエネルギーが増え続ける。シンプレクティック・オイラー法やベルレ法では、ずれが決まった幅に収まって増えない。惑星の長期計算、分子動力学、ゲームの物理で使われている

## 解答

### 例題1の解答

```python
dt = T_s / 20
n_steps = 200
for name, step in methods:
    qs_, ps_ = integrate(step, spring_force, q0_s, p0_s, m_s, dt, n_steps)
    E_ = spring_energy(qs_, ps_) / E0_s
    print(f"{name}：10 周期後 {E_[-1]:.4g} 倍、 ずれの最大 {np.max(np.abs(E_ - 1)):.2g}")
w_s = np.sqrt(k_s / m_s)
print(f"(1 + (ω Δt)^2)^200 = {(1 + (w_s * dt)**2)**200:.4g}")

# 元に戻しておく
dt = T_s / 100
n_steps = 1000
```

1周期 20 歩では $\omega\Delta t = 2\pi/20 \approx 0.31$ なので、オイラー法では1歩ごとに約 1.099 倍になり、200 歩で約 1.5 × 10⁸ 倍と、まったく使えない答えになります。式 $(1 + (\omega\Delta t)^2)^{200}$ の値とぴったり一致します。シンプレクティック・オイラー法のずれの幅は約 19 %、ベルレ法は約 2.5 % に大きくなりますが、どちらも 10 周期の間に増えてはいきません。刻みが粗いと、良い方法でもずれの幅は大きくなります。「ずれが増えない」ことと「ずれが小さい」ことは別のことです。

### 例題2の解答

```python
L_vspring = sp.Rational(1, 2) * m * v**2 - sp.Rational(1, 2) * k * q**2 + m * g_s * q
H_vspring = hamiltonian(L_vspring, [q], [v], [p])
dq, dp_ = hamilton_equations(H_vspring, [q], [p])
print("H =", sp.expand(H_vspring))
print("q' =", dq[0], "、 p' =", sp.expand(dp_[0]))
q_eq = sp.solve(sp.Eq(dp_[0], 0), q)[0]
print("つりあいの位置 q =", q_eq, "=", f"{float(q_eq.subs({m: 0.5, k: 20.0, g_s: g})) * 100:.1f} cm")
```

1. $H = \dfrac{p^2}{2m} + \dfrac{1}{2}kq^2 - mgq$ で、運動エネルギー + ばねの位置エネルギー + 重力の位置エネルギー、つまり全エネルギーです（座標は時間によらず、$T$ は速度の2次だけなので）。ハミルトンの方程式は $\dot{q} = p/m$、$\dot{p} = -kq + mg$ で、2本目は「ばねの力 + 重力」です
2. $\dot{p} = 0$ から $q = mg/k$ で、0.5 × 9.80665 ÷ 20 ≈ 0.245 m、つまり約 24.5 cm 伸びた所がつりあいの位置です。単位は kg·(m/s²)/(N/m) = N/(N/m) = m で、長さになっています

### 例題3の解答

```python
m_p, ell_p = 1.0, 1.0
I_p = m_p * ell_p**2                                   # 「質量」にあたるもの [kg·m^2]
pend_force = lambda th_: -m_p * g * ell_p * np.sin(th_)
pend_energy = lambda th_, p_: p_**2 / (2 * I_p) - m_p * g * ell_p * np.cos(th_)

dt_p, n_p = 0.01, 2000
t_p = np.arange(n_p + 1) * dt_p
plt.figure(figsize=(8, 4))
for name, step in [("オイラー法", euler_step), ("ベルレ法", leapfrog_step)]:
    ths, ps_ = integrate(step, pend_force, 2.0, 0.0, I_p, dt_p, n_p)
    E_ = pend_energy(ths, ps_)
    plt.plot(t_p, E_, label=name)
    print(f"{name}：最初 {E_[0]:.3f} J、 20 秒後 {E_[-1]:.3f} J、 最大 − 最小 {np.ptp(E_):.1e} J")
plt.xlabel("時間 t [s]")
plt.ylabel("エネルギー H [J]")
plt.title("大きく振る振り子のエネルギー")
plt.legend()
plt.grid(True)
plt.show()
```

ベルレ法では、エネルギーは最初の約 4.08 J（$-mg\ell\cos 2 \approx +4.08$ J）のまま、ずれは 3 × 10⁻³ J ほどの幅に収まります。オイラー法では、エネルギーが増え続けて 9.8 J（$mg\ell$、振り子が真上まで上がるエネルギー）を超え（20 秒後には約 13.7 J）、振り子が支点のまわりをぐるぐる回り始めてしまいます。現実の振り子では起こらない、計算の誤差が作った運動です。

### 例題4の解答

```python
dt = T_s / 100
for name, step in [("オイラー法", euler_step), ("ベルレ法", leapfrog_step)]:
    qs_, ps_ = integrate(step, spring_force, q0_s, p0_s, m_s, dt, 1000)
    qs2, ps2 = integrate(step, spring_force, qs_[-1], -ps_[-1], m_s, dt, 1000)   # 運動量を逆にして進める
    print(f"{name}：戻ってきた所 q = {qs2[-1]:+.6f} m、 p = {-ps2[-1]:+.2e} kg·m/s（最初は q = 0.1 m、p = 0）")

angle = np.degrees(np.arctan2(xs_lf[-1, 1], xs_lf[-1, 0]))
print(f"ベルレ法で 1000 周後の地球の向き = {angle:.0f} 度、 太陽からの距離 = {np.hypot(*xs_lf[-1]):.3f} au")
angles_all = np.unwrap(np.arctan2(xs_lf[:, 1], xs_lf[:, 0]))   # 途中の角度をつなげて、回った角度の合計にする
print(f"本当（1000 周 = 360000 度）からの遅れ = {360 * n_orbits - np.degrees(angles_all[-1]):.0f} 度")
```

1. ベルレ法では、運動量を逆にして 1000 歩進めると、最初の $q = 0.1$ m、$p = 0$ に、計算機の丸めの誤差（10⁻¹⁵ ほど）を除いてぴったり戻ります。ベルレ法の1歩は、前後をひっくり返しても同じ形になっている（半歩・1歩・半歩）ので、時間を逆に回すことまで、本物の運動と同じように真似できるのです。オイラー法では、行きにも帰りにもエネルギーが増えるので、振れ幅が大きくなったまま戻らず、出発点とまったく違う所に着きます
2. 1000 周後の地球は、本当なら 0 度の向き（近日点）にいるはずが、−133 度ほどの向きにいます。`np.arctan2` は −180〜180 度の向きしか返さないので、これだけでは何周ぶん遅れたかは分かりません。途中の角度をつなげて追うと（`np.unwrap` を使う）、本当より1周と 130 度ほど（約 490 度）遅れています。距離は約 1 au で、軌道の大きさは正しく保たれていますが、1周の時間がわずかに違うために、1000 周でその差がたまったのです。軌道の大きさ（エネルギー）が保たれることと、いつどこにいるかが正しいことは、別のことです。ベルレ法でも、位置の予報を当てるには、刻みを十分に細かくする必要があります

次の回：第9回「位置と運動量の平面で運動を見る（位相空間）」
