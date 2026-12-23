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

# 教材9「解析力学」第11回　通してやってみる

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/9_analytical_mechanics/11_project.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

**この回でできるようになること**

- 1つの題材（前後左右どの向きにも振れる振り子）を、ラグランジアン → 作用の停留の確かめ → 保存する量 → ハミルトニアン → 位相空間 → ベルレ法、の順に、この教材の道具を全部使って最後まで解ける
- 「振り子が描く楕円の向きが、ゆっくり回っていく」という現象を、2つの保存する量と、位相空間での1往復の時間から説明し、その速さを数値で求めて、知られている近似の式と比べられる
- 各段で、どの回のどの式を使っているかを言い、答えを、保存する量・刻みの変更・単位・極端な場合で確かめられる

**先に済ませておく回**：この教材の第2回から第10回までのすべて（この回は、教材全体の総まとめです）。特に、第5回「ラグランジュの方程式で振り子やばねを解く」の `equations_of_motion`・`to_numeric`・`make_rhs`、第7回「対称性があると保存する量がある（ネーターの定理）」の `energy_function`、第8回「ハミルトニアンとハミルトンの方程式」の `hamiltonian`・`euler_step`・`leapfrog_step`・`integrate`、第9回「位置と運動量の平面で運動を見る（位相空間）」の `polygon_area` を使います。どれもこの回の中で定義し直すので、前の回のファイルは要りません。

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
from scipy.optimize import brentq
from sympy.calculus.euler import euler_equations

g = const.g  # 標準の重力加速度 9.80665 m/s^2（scipy.constants の値）
```

## この回で作るもの

5円玉に糸を通して指でつまみ、5円玉を少し横に引いてから、横向きに軽くはじいて放してみてください。5円玉は、まっすぐ往復するのでも、きれいな円を回るのでもなく、細長い円（楕円）を描いて回ります。しばらく見ていると、**その楕円の向きが、少しずつ回っていく** のが分かります。

この回の問いは、次のとおりです。

> 前後左右どの向きにも振れる振り子（**球面振り子**）を、傾けた所から横向きに押し出す。(1) おもりはどう動くか。(2) その動きで、保存する量は何か。(3) 楕円の向きが回るのはなぜで、どれくらいの速さか。(4) 長い時間計算しても答えが崩れない解き方はどれか。

球面振り子は、第7回の例題3で、ラグランジアンだけ出てきました。この回では、それを最初から最後まで調べます。**新しい物理は出てきません。** 第2回から第9回までの道具を、順に使います。

| 手順 | 使う道具 | 使う回 |
| --- | --- | --- |
| 座標を選び、 $L = T - V$ を書いて解く | 解く手順の5つの段、`make_rhs` | 第5回「ラグランジュの方程式で振り子やばねを解く」、第2回「なぜ運動を別の書き方で表すのか（数学：偏微分を急ぎ足で）」 |
| 実際の道で作用が停留しているか | 作用、道を少しずらす | 第3回「一番短い道・一番速い道を探す（変分法）」、第4回「最小作用の原理とラグランジアン」 |
| 保存する量を探す | $L$ に現れない座標、エネルギー関数 | 第7回「対称性があると保存する量がある（ネーターの定理）」 |
| 速度を運動量で書き直す | ハミルトニアン、ハミルトンの方程式 | 第8回「ハミルトニアンとハミルトンの方程式」 |
| 運動を1枚の絵で見る | 位相空間、軌道の面積、カオスにならないこと | 第9回「位置と運動量の平面で運動を見る（位相空間）」、第6回「2つつないだ振り子（二重振り子とカオス）」 |
| 長く解く | オイラー法とベルレ法、刻みの変更 | 第8回、第9回 |
| 楕円の向きが回る速さ | ここまでの全部 | ― |

数値は、次のように決めます。おもりの質量とひもの長さは **説明のための仮の値** です（質量は、答えの多くに効きません。後で確かめます）。

- おもりの質量 $m = 0.1$ kg、ひもの長さ $\ell = 1.0$ m。ひもは伸び縮みせず、いつもぴんと張っている（たるまない）とする
- 最初に、ひもを真下から $\theta_0 = 0.3$ rad（約 17 度）傾けた所で、ひもと直角の横向きに $0.5$ m/s で押し出す
- 空気の抵抗と支点の摩擦は無視する。地球の自転も無視する（地球の自転の効き目は、最後の実例で比べます）

## 座標を選び、ラグランジアンを書く

第5回の5つの段のとおりに進めます。

**段1：座標を選ぶ。** おもりは、支点から長さ $\ell$ の球の面の上しか動けません（拘束）。位置を決めるのに要る数は2つです。ひもの真下からの傾き $\theta$ と、真上から見たときの向きの角度 $\varphi$ を選びます（地球儀でいう、南極からの角度と経度のようなものです）。おもりの位置は、支点を原点、上向きを $z$ として

$$
x = \ell\sin\theta\cos\varphi, \qquad y = \ell\sin\theta\sin\varphi, \qquad z = -\ell\cos\theta
$$

です。真上から見ると、おもりは支点の真下から $\ell\sin\theta$ だけ離れた所にいます。

**段2・段3： $T$ と $V$ を書き、 $L = T - V$ を作る。** 速さの2乗 $\dot{x}^2 + \dot{y}^2 + \dot{z}^2$ を、SymPy に作らせます。位置エネルギーは、支点の高さを 0 として $V = mgz = -mg\ell\cos\theta$ です。

```python
t = sp.symbols('t')
m_s, ell_s, g_s = sp.symbols('m ell g', positive=True)
th = sp.Function('theta')(t)
ph = sp.Function('phi')(t)

# 段1：おもりの位置を θ と φ で書く（支点が原点、上向きが z）
x = ell_s * sp.sin(th) * sp.cos(ph)
y = ell_s * sp.sin(th) * sp.sin(ph)
z = -ell_s * sp.cos(th)

# 段2・段3：T と V を書き、L = T − V を作る
T_sph = sp.simplify(sp.Rational(1, 2) * m_s * (x.diff(t)**2 + y.diff(t)**2 + z.diff(t)**2))
V_sph = m_s * g_s * z
L_sph = T_sph - V_sph
print("T =", T_sph)
print("V =", V_sph)
```

$$
L = \frac{1}{2}m\ell^2\left(\dot{\theta}^2 + \sin^2\theta\ \dot{\varphi}^2\right) + mg\ell\cos\theta
$$

が出ました。第7回の例題3と同じ式です。運動エネルギーの2つの項は、ひもを傾ける向きの速さ $\ell\dot{\theta}$ と、真上から見て回る向きの速さ $\ell\sin\theta\ \dot{\varphi}$（回る半径 $\ell\sin\theta$ × 角速度）の2乗で、2つの向きは直角なので、そのまま足せます。単位は、 $m\ell^2\dot{\theta}^2$ が kg·m²·(1/s)² = J、 $mg\ell$ も J で、そろっています。

**段4：方程式を出す。** 第5回の3つの関数を定義し直して、SymPy にラグランジュの方程式を出させます。

```python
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

acc_th, acc_ph = equations_of_motion(L_sph, [th, ph])
print("θ'' =", acc_th)
print("φ'' =", acc_ph)
```

2本の式は

$$
\ddot{\theta} = \sin\theta\cos\theta\ \dot{\varphi}^2 - \frac{g}{\ell}\sin\theta, \qquad \ddot{\varphi} = -\frac{2\cos\theta}{\sin\theta}\ \dot{\theta}\ \dot{\varphi}
$$

です（SymPy の表示は、並べ方が少し違うことがあります）。読んでみます。

- $\dot{\varphi} = 0$（回らない）なら、1本目は $\ddot{\theta} = -(g/\ell)\sin\theta$ で、第5回のふつうの振り子そのものです
- 1本目の $\sin\theta\cos\theta\ \dot{\varphi}^2$ は、回っているせいでひもが外へ開こうとする働き（回る物が外へ振られる、いわゆる遠心力のような働き）です
- 2本目は、 $\theta$ が小さくなる（ $\dot{\theta} < 0$、おもりが真下の軸に近づく）と $\dot{\varphi}$ が速くなる、という式です。第7回のフィギュアスケートのスピンと同じ形です

ひもの張力は、どこにも出てきません。第2回で見た「分からない力が出てこない」良さです。

**段5：数値で解く。** 最初の状態は $\theta = 0.3$ rad、 $\varphi = 0$、 $\dot{\theta} = 0$ で、横向きの速さ $0.5$ m/s は、回る半径 $\ell\sin\theta_0$ で割って $\dot{\varphi}$ に直します。60 秒解いて、真上から見たおもりの道（ $x$, $y$）を描きます。

```python
m_b, ell_b = 0.1, 1.0                    # おもりの質量 [kg]（仮の値）、ひもの長さ [m]
vals = {m_s: m_b, ell_s: ell_b, g_s: g}
th0 = 0.3                                # 最初のひもの傾き [rad]（約 17 度）
v_push = 0.5                             # 横に押し出す速さ [m/s]
phd0 = v_push / (ell_b * np.sin(th0))    # 最初の φ' [rad/s]
s0 = [th0, 0.0, 0.0, phd0]               # 状態 [θ, φ, θ', φ']

rhs = make_rhs(L_sph, [th, ph], vals)
t_end = 60.0
sol = solve_ivp(rhs, [0, t_end], s0, dense_output=True, rtol=1e-10, atol=1e-12)
tt = np.linspace(0, t_end, 12001)
th_t, ph_t, thd_t, phd_t = sol.sol(tt)
X = ell_b * np.sin(th_t) * np.cos(ph_t)  # 真上から見たおもりの位置 [m]
Y = ell_b * np.sin(th_t) * np.sin(ph_t)

fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
first = tt <= 3.0
axes[0].plot(X[first], Y[first])
axes[0].plot(X[0], Y[0], "ko")
axes[0].set_title("最初の 3 秒（● が出発点）")
sc = axes[1].scatter(X, Y, c=tt, s=1, cmap="viridis")
plt.colorbar(sc, ax=axes[1], label="時間 t [s]")
axes[1].set_title("60 秒（色が時間）")
for ax in axes:
    ax.plot(0, 0, "+", color="k", ms=12)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_aspect("equal")
    ax.grid(True)
plt.tight_layout()
plt.show()
print(f"支点の真下からの距離：最大 {np.max(np.hypot(X, Y)):.4f} m、最小 {np.min(np.hypot(X, Y)):.4f} m")
```

左の絵では、おもりは真下（+ の印）を中心にした楕円に近い道を、反時計回りに回っています。右の絵では、その楕円が、時間とともに向きを変えて、花びらのような模様を描いています。60 秒のあいだに、楕円の向きはおよそ半回転しています。

真下からの距離は、約 0.30 m（出発点）と約 0.16 m の間です。楕円の長い方の半径を $a$、短い方の半径を $b$ と呼ぶことにすると、 $a \approx 0.30$ m、 $b \approx 0.16$ m です。

### やってみよう

`v_push = 0.5` を `0.0`（横に押さず、静かに放す）に変えて動かしましょう。楕円はどうなり、向きは回るでしょうか（ $\theta$ が 0 を通るので、`solve_ivp` が警告を出したり遅くなったりすることがあります。この座標は、真下 $\theta = 0$ で $\varphi$ が決まらないからです）。確かめたら `0.5` に戻して、このセルを動かし直しておきましょう。

## 実際の道で作用が停留しているか

第4回では、実際の道では作用 $S = \int L\ dt$ が停留する（道を少しずらしたときの1次の変化が 0）ことを、投げ上げたボールとばねで確かめました。2つの座標を持つ球面振り子でも、そうなっているかを確かめます。

上で解いた道の、 $t = 0$ から $t_1 = 1$ s までを使います。両端を止めたまま、両方の座標を

$$
\theta(t) \to \theta(t) + \varepsilon\ \eta(t), \qquad \varphi(t) \to \varphi(t) + \varepsilon\ \eta(t), \qquad \eta(t) = \sin\frac{\pi t}{t_1}
$$

とずらします（ $\eta(0) = \eta(t_1) = 0$。 $\varepsilon$ の単位は rad です）。作用は、第4回と同じく `quad` で積分します。

```python
L_num = to_numeric([L_sph], [th, ph], vals)      # (座標, 速度) → [L] の関数
t1 = 1.0                                          # 道の長さ（時間）[s]
eta = lambda t_: np.sin(np.pi * t_ / t1)          # ずらし方（両端で 0）
deta = lambda t_: np.pi / t1 * np.cos(np.pi * t_ / t1)

def shifted_action(eps):
    """実際の道を ε η(t) だけずらしたときの作用 [J s]"""
    def lagrangian(t_):
        th_, ph_, thd_, phd_ = sol.sol(t_)
        q = [th_ + eps * eta(t_), ph_ + eps * eta(t_)]
        v = [thd_ + eps * deta(t_), phd_ + eps * deta(t_)]
        return L_num(q, v)[0]
    return quad(lagrangian, 0, t1, limit=200, epsabs=1e-13, epsrel=1e-12)[0]

S0 = shifted_action(0.0)
print(f"実際の道の作用 S = {S0:.6f} J s")
for eps in [0.1, 0.01, 0.001]:
    dS = shifted_action(eps) - S0
    print(f"ε = {eps:<6} rad：作用の変化 {dS:+.3e} J s、 変化 ÷ ε = {dS / eps:+.2e}、 変化 ÷ ε² = {dS / eps**2:+.5f}")
```

$\varepsilon$ を 10 分の 1 にすると、作用の変化は 100 分の 1 になり、「変化 ÷ $\varepsilon^2$」がほぼ一定です。作用の変化は $\varepsilon^2$ に比例し、1次の変化は 0 です。数値で解いた道は、作用が停留する道になっています。

これは、当たり前ではありません。上の道は、ラグランジュの方程式を `solve_ivp` で解いて作ったもので、作用を計算して小さくしたものではないからです。第3回でオイラー・ラグランジュの方程式を「作用が停留する条件」として導いたので、その方程式を解けば作用が停留する、という筋がつながっていることを、数で確かめたことになります。

### やってみよう

`t1 = 1.0` を `3.0` に変えて動かしましょう。1次の変化は、やはり 0 になりますか。「変化 ÷ $\varepsilon^2$」の符号はどうなるでしょうか（第4回のばねの例で、時間が長いと、ずらし方によっては作用が減る（最小でなく峠になる）ことがありました）。確かめたら `1.0` に戻しておきましょう。

動かすと、1次の変化はやはり 0 で、「変化 ÷ $\varepsilon^2$」は約 0.2 と、正のままです。ただし、これで「3 秒の道でも作用は最小」とは言えません。試したのは、 $\theta$ と $\varphi$ を同じだけずらす、1通りのずらし方だけだからです。別のずらし方、たとえば真上から見た位置の $x$ だけを $\varepsilon\sin(\pi t/t_1)$（ $\varepsilon$ は m）ずらすと、 $t_1 = 3$ s では作用が減ります（「変化 ÷ $\varepsilon^2$」は約 −0.67）。第4回のばねと同じく、時間が長いと、実際の道は最小ではなく峠になっています。それでも、停留していることは変わりません。

## 保存する量を探す

第7回のとおり、 $L$ を見て、現れない座標を探します。 $L$ には $\theta$ は現れますが、 $\varphi$ は現れません。真上から見て、振り子全体をどの向きに回しても、重力（真下向き）の働き方は変わらないからです（縦の軸のまわりに回す対称性）。だから、 $\varphi$ に共役な運動量

$$
p_\varphi = \frac{\partial L}{\partial \dot{\varphi}} = m\ell^2\sin^2\theta\ \dot{\varphi}
$$

が保存します。これは、支点を通る縦の軸のまわりの角運動量です（質量 × 軸からの距離 $\ell\sin\theta$ × 回る向きの速さ $\ell\sin\theta\ \dot{\varphi}$）。

また、 $L$ は時刻を直接含まないので、エネルギー関数 $E = \sum_i \dot{q}_i\ \partial L/\partial \dot{q}_i - L$ も保存します。座標の選び方が時間によらず、 $T$ が速度の2次の項だけなので、 $E = T + V$（ふつうのエネルギー）です。どちらも、数値で確かめます。

```python
def energy_function(L, coords):
    """E = Σ q_i' ∂L/∂q_i' − L"""
    return sp.simplify(sum(q.diff(t) * sp.diff(L, q.diff(t)) for q in coords) - L)

print("∂L/∂φ =", sp.diff(L_sph, ph))
p_phi_expr = sp.diff(L_sph, ph.diff(t))
E_expr = energy_function(L_sph, [th, ph])
print("p_φ =", p_phi_expr)
print("E   =", E_expr)

conserved = to_numeric([p_phi_expr, E_expr], [th, ph], vals)
pphi_t, E_t = [np.asarray(c) * np.ones_like(tt) for c in conserved([th_t, ph_t], [thd_t, phd_t])]

fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
axes[0].plot(tt, phd_t)
axes[0].set_ylabel("回る角速度 φ' [rad/s]")
axes[1].plot(tt, pphi_t)
axes[1].set_ylabel("角運動量 $p_\\varphi$ [kg·m²/s]")
axes[2].plot(tt, E_t)
axes[2].set_ylabel("エネルギー E [J]")
for ax in axes:
    ax.set_xlabel("時間 t [s]")
    ax.set_xlim(0, 5)
    ax.grid(True)
plt.tight_layout()
plt.show()
print(f"φ' は {phd_t.min():.3f} 〜 {phd_t.max():.3f} rad/s の間で変わる")
print(f"p_φ = {pphi_t[0]:.6f} kg·m²/s、60 秒のずれの最大 {np.ptp(pphi_t):.1e}")
print(f"E   = {E_t[0]:.6f} J、60 秒のずれの最大 {np.ptp(E_t):.1e}")
```

回る角速度 $\dot{\varphi}$ は、約 1.7 rad/s から約 6.0 rad/s まで、3.5 倍ほども変わります。それでも $p_\varphi$ とエネルギーは、表示した桁で変わりません。おもりが真下の軸に近づくと（ $\sin\theta$ が小さくなると）、 $\sin^2\theta\ \dot{\varphi}$ を保つために速く回るのです。

運動方程式を作るときに、保存する量のことは何も教えていません。それでも、 $L$ の形（対称性）だけから、保存する量が2つあると前もって言え、それが数値で確かめられました。

### やってみよう

最初の「段5」のセルの `m_b = 0.1` を `0.2`（おもりを2倍の重さ）に変えて、そこから順に動かし直しましょう。おもりの道、 $p_\varphi$、 $E$ のうち、変わるのはどれで、何倍になりますか。上の $\ddot{\theta}$、 $\ddot{\varphi}$ の式に $m$ が入っていたかを思い出して説明しましょう。確かめたら `0.1` に戻して、順に動かし直しておきましょう。

## ハミルトニアンとハミルトンの方程式

第8回のとおり、速度を運動量で書き直します。第8回の `hamiltonian` 関数は、 $q$、 $\dot{q}$、 $p$ を別々の記号として扱うので、 $L$ の中の $\theta(t)$ などを記号に置き換えてから渡します（先に速度を置き換えるのは、`to_numeric` と同じ理由です）。

```python
def hamiltonian(L, qs, vs, ps):
    """L(q, q') から H(q, p) を作る。qs：座標、vs：速度 q' を表す記号、ps：運動量を表す記号（どれもリスト）"""
    p_of_v = [sp.diff(L, v) for v in vs]                                   # 1. p = ∂L/∂q'
    v_of_p = sp.solve([sp.Eq(p, pv) for p, pv in zip(ps, p_of_v)], vs, dict=True)[0]   # 2. q' を p で書く
    H = sum(p * v for p, v in zip(ps, vs)) - L                             # p q' − L（まだ q' を含む）
    return sp.simplify(H.subs(v_of_p))                                     # 3. q' を p の式に置き換える

TH, PH, THd, PHd = sp.symbols('theta phi thetadot phidot')
p_th, p_ph = sp.symbols('p_theta p_phi')
L_sym = L_sph.subs({th.diff(t): THd, ph.diff(t): PHd}).subs({th: TH, ph: PH})

H_sph = hamiltonian(L_sym, [TH, PH], [THd, PHd], [p_th, p_ph])
print("H =", H_sph)
dq = [sp.diff(H_sph, p_th), sp.diff(H_sph, p_ph)]       # θ' と φ'
dp = [-sp.diff(H_sph, TH), -sp.diff(H_sph, PH)]         # p_θ' と p_φ'
print("θ'   =", dq[0])
print("φ'   =", dq[1])
print("p_θ' =", sp.simplify(dp[0]))
print("p_φ' =", dp[1])
```

ハミルトニアンは

$$
H = \frac{p_\theta^2}{2m\ell^2} + \frac{p_\varphi^2}{2m\ell^2\sin^2\theta} - mg\ell\cos\theta
$$

です（ $p_\theta = m\ell^2\dot{\theta}$）。ハミルトンの方程式の4本目は $\dot{p}_\varphi = -\partial H/\partial \varphi = 0$ で、 $H$ に $\varphi$ が現れないことが、そのまま角運動量の保存になっています。

ここで、第8回の中心力と同じ見方ができます。 $p_\varphi$ は一定の数なので、 $\dfrac{p_\varphi^2}{2m\ell^2\sin^2\theta}$ は $\theta$ だけで決まる量です。すると、 $\theta$ の運動は

$$
H = \frac{p_\theta^2}{2m\ell^2} + V_\text{eff}(\theta), \qquad V_\text{eff}(\theta) = \frac{p_\varphi^2}{2m\ell^2\sin^2\theta} - mg\ell\cos\theta
$$

という、座標が1つの運動として見られます。 $V_\text{eff}$ を、ここでは **見かけの位置エネルギー** と呼びます。1つ目の項は、真下の軸に近づくほど大きくなる「壁」で、角運動量があるかぎり、おもりは真下を通れません。2つ目の項は、ふつうの振り子の位置エネルギーです。

この回の値で $V_\text{eff}$ を描き、エネルギー $E$ の高さに線を引きます。 $\theta$ は、 $V_\text{eff}(\theta) \le E$ の範囲しか動けず、 $V_\text{eff} = E$ となる2つの角度（折り返す角度）の間を行き来します。

```python
I_b = m_b * ell_b**2                          # θ の運動の「質量」にあたる量 [kg·m²]
p_phi0 = I_b * np.sin(th0)**2 * phd0          # 角運動量 p_φ [kg·m²/s]

def V_eff(th_):
    """見かけの位置エネルギー [J]"""
    return p_phi0**2 / (2 * I_b * np.sin(th_)**2) - m_b * g * ell_b * np.cos(th_)

E0 = V_eff(th0)                               # 最初は θ' = 0 なので、E は V_eff(θ0) だけ
th_bottom = brentq(lambda a: p_phi0**2 * np.cos(a) / (I_b * np.sin(a)**3) - m_b * g * ell_b * np.sin(a), 0.01, 1.5)
th_min = brentq(lambda a: V_eff(a) - E0, 0.01, th_bottom)   # 内側の折り返し
th_max = brentq(lambda a: V_eff(a) - E0, th_bottom, 1.5)    # 外側の折り返し（= θ0）

aa = np.linspace(0.06, 0.6, 400)
plt.figure(figsize=(7.5, 4.5))
plt.plot(aa, V_eff(aa), label="見かけの位置エネルギー $V_{\\rm eff}(\\theta)$")
plt.axhline(E0, color="crimson", ls="--", label=f"エネルギー E = {E0:.4f} J")
plt.plot([th_min, th_max], [E0, E0], "o", color="crimson")
plt.ylim(E0 - 0.03, E0 + 0.05)
plt.xlabel("ひもの傾き θ [rad]")
plt.ylabel("エネルギー [J]")
plt.title("θ は 2 つの折り返しの間を行き来する")
plt.legend()
plt.grid(True)
plt.show()
print(f"p_φ = {p_phi0:.6f} kg·m²/s、E = {E0:.6f} J")
print(f"折り返す角度：{th_min:.4f} rad と {th_max:.4f} rad（数値で解いた道では {th_t.min():.4f} と {th_t.max():.4f}）")
print(f"V_eff が一番低い角度 {th_bottom:.4f} rad")
```

折り返す角度は、約 0.158 rad と 0.300 rad で、数値で解いた道の $\theta$ の最小と最大に一致します。 $\ell\sin\theta$ に直すと、楕円の短い半径 $b \approx 0.16$ m と長い半径 $a \approx 0.30$ m です。運動方程式を解かずに、2つの保存する量だけから、楕円の幅が分かりました。

$V_\text{eff}$ の一番低い所（谷の底）は、 $\theta$ が変わらない運動、つまりおもりが水平な円をぐるぐる回る運動（**円すい振り子**）にあたります。これは例題2で調べます。

### やってみよう

`v_push = 0.5`（最初の「段5」のセル）を `0.7` や `0.9` に変えて、そこから順に動かし直しましょう。谷の底は、エネルギーの線にどう近づきますか。折り返す2つの角度は、どう変わりますか。確かめたら `0.5` に戻して、順に動かし直しておきましょう。

## 位相空間で見る

第9回のとおり、 $\theta$ を横軸、 $p_\theta$ を縦軸にとった平面に、運動を描きます。本当の位相空間は $(\theta, \varphi, p_\theta, p_\varphi)$ の4次元ですが、 $p_\varphi$ は一定で、 $\varphi$ は $H$ に現れないので、 $(\theta, p_\theta)$ の平面だけで $\theta$ の運動は決まります。 $H$ の等高線が、そのまま軌道です。

```python
th_g, p_g = np.meshgrid(np.linspace(0.06, 0.5, 300), np.linspace(-0.08, 0.08, 300))
H_g = p_g**2 / (2 * I_b) + V_eff(th_g)

plt.figure(figsize=(7.5, 5.5))
plt.contour(th_g, p_g, H_g, levels=np.linspace(E0 - 0.015, E0 + 0.03, 10), colors="lightgray", linewidths=0.8, linestyles="solid")
plt.plot(th_t, I_b * thd_t, lw=1.5, label="数値で解いた道（60 秒）")
plt.plot(th0, 0, "ko", label="出発点")
plt.plot(th_bottom, 0, "*", color="crimson", ms=12, label="谷の底（円すい振り子）")
plt.xlabel("ひもの傾き θ [rad]")
plt.ylabel("運動量 $p_\\theta$ [kg·m²/s]")
plt.title("θ の運動の位相空間（$p_\\varphi$ を決めたとき）")
plt.legend(loc="upper right", fontsize=9)
plt.grid(True)
plt.show()
```

60 秒ぶん（約 60 往復）の道が、1本の閉じた線の上に重なっています。第9回のばねや振り子と同じく、 $\theta$ は決まった閉じた線の上を回り続けます。

### 1往復の時間を、面積から出す

第9回では、軌道の面積 $A = \oint p\ dq$ をエネルギーで微分すると周期になる（ $T = dA/dE$）ことを、結果だけ使いました。ここでも使います。 $p_\theta = \pm\sqrt{2m\ell^2\ (E - V_\text{eff})}$ なので、閉じた線の面積は

$$
A(E) = 2\int_{\theta_\text{min}}^{\theta_\text{max}} \sqrt{2m\ell^2\ \bigl(E - V_\text{eff}(\theta)\bigr)}\ d\theta
$$

です。 $E$ を少しだけ上下させて面積の変わり方を求め、数値で解いた $\theta$ の1往復の時間（ $\theta$ が最大になる時刻の間隔）と比べます。数値で解いた道の面積も、第9回の `polygon_area` で測ります。

```python
def polygon_area(x, y):
    """頂点を順に並べた多角形の面積（靴ひもの公式）"""
    return 0.5 * np.abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))

def orbit_area(E):
    """エネルギー E の閉じた線の面積 [J s]"""
    a = brentq(lambda u: V_eff(u) - E, 0.01, th_bottom)
    b = brentq(lambda u: V_eff(u) - E, th_bottom, 1.5)
    return 2 * quad(lambda u: np.sqrt(max(2 * I_b * (E - V_eff(u)), 0.0)), a, b, limit=200)[0]

dE = 1e-5
T_area = (orbit_area(E0 + dE) - orbit_area(E0 - dE)) / (2 * dE)

def theta_max_event(t_, s):
    return s[2]                   # θ' が 0 になるとき
theta_max_event.direction = -1    # 正から負へ（θ が一番大きくなる瞬間）

sol_ev = solve_ivp(rhs, [0, t_end], s0, events=theta_max_event, rtol=1e-11, atol=1e-13)
t_max = sol_ev.t_events[0]        # θ が最大になる時刻（出発点の t = 0 も入る）
ph_max = sol_ev.y_events[0][:, 1] # そのときの φ
T_theta = np.mean(np.diff(t_max))

one = (tt >= t_max[0]) & (tt < t_max[1])      # 1往復ぶん
print(f"面積：式の積分 {orbit_area(E0):.6f} J s、数値の道の多角形 {polygon_area(th_t[one], I_b * thd_t[one]):.6f} J s")
print(f"θ の1往復の時間：dA/dE から {T_area:.5f} s、数値で解いた道から {T_theta:.5f} s")
print(f"（ふつうの振り子の小さい振れの周期の半分 π√(ℓ/g) = {np.pi * np.sqrt(ell_b / g):.5f} s）")
```

$dA/dE$ と、数値で解いた道の1往復の時間が、表示した桁でそろいました。面積の単位は J·s（作用の単位）で、J·s ÷ J = s と、時間の単位になっています。

$\theta$ の1往復は約 1.01 s で、ふつうの振り子の小さい振れの周期 $2\pi\sqrt{\ell/g} \approx 2.01$ s の、ほぼ半分です。真上から見ると、おもりが楕円を1周する間に、真下からの距離は「遠い → 近い → 遠い → 近い」と2往復するからです（楕円の長い方の端は、両側に2つあります）。

### カオスにはならない

第6回の二重振り子も、座標が2つでした。二重振り子を大きく振ると、初めのわずかな違いが指数関数的に育ちました（カオス）。球面振り子はどうでしょうか。出発の傾きを $10^{-6}$ rad だけ変えた2本を解いて、おもりの位置の差を見ます。

```python
s0_b = [th0 + 1e-6, 0.0, 0.0, phd0]
sol_b = solve_ivp(rhs, [0, t_end], s0_b, dense_output=True, rtol=1e-11, atol=1e-13)
sol_a = solve_ivp(rhs, [0, t_end], s0, dense_output=True, rtol=1e-11, atol=1e-13)
tb = np.linspace(0.5, t_end, 2000)

def top_view(sol_):
    th_, ph_ = sol_.sol(tb)[:2]
    return ell_b * np.sin(th_) * np.cos(ph_), ell_b * np.sin(th_) * np.sin(ph_)

xa, ya = top_view(sol_a)
xb, yb = top_view(sol_b)
dist = np.hypot(xa - xb, ya - yb)
plt.figure(figsize=(7.5, 4))
plt.semilogy(tb, dist)
plt.xlabel("時間 t [s]")
plt.ylabel("2本のおもりの位置の差 [m]（対数の目盛り）")
plt.title("出発の傾きを $10^{-6}$ rad だけ変えた 2 本")
plt.grid(True, which="both", alpha=0.4)
plt.show()
for t_c in [1, 10, 30, 60]:
    i = np.searchsorted(tb, t_c) - 1
    print(f"t = {t_c:2d} s 付近：差の大きさ（ここまでの最大）{dist[:i + 1].max():.1e} m")
```

差は、初めの約 $1 \times 10^{-6}$ m に、時間に比例する分が少しずつ足されていくだけです。1 秒で約 $1 \times 10^{-6}$ m、60 秒たっても約 $5 \times 10^{-6}$ m で、指数関数的には育ちません。出発の傾きが少し違うと $\theta$ の1往復の時間もわずかに違うので、2本は少しずつずれていきますが、それは時間に比例するずれです。

違いは、保存する量の数です。二重振り子で保存するのはエネルギーだけでしたが、球面振り子ではエネルギーと角運動量 $p_\varphi$ の2つが保存します。座標の数（2つ）と同じだけ保存する量があると、運動は4次元の位相空間の中の、第9回でいうドーナツの表面のような面に閉じこめられ、規則正しくなることが知られています（結果だけ使います）。第9回のポアンカレ断面で、点が1本の曲線に並んだ運動です。

### やってみよう

上のセルの `1e-6` を `1e-3` に変えて動かしましょう。差は、やはり時間に比例する分ずつ増えるでしょうか。60 秒での差は、およそ何倍になりますか。

## ベルレ法で長く解く

ここまでは `solve_ivp` で解きました。第8回で見たとおり、長い時間解くと、`solve_ivp` のずれは時間とともに増えていき、オイラー法ではエネルギーが増え続けます。 $\theta$ の運動は $H = \dfrac{p_\theta^2}{2m\ell^2} + V_\text{eff}(\theta)$ という、第8回のベルレ法がそのまま使える形（運動エネルギーが運動量だけ、位置エネルギーが位置だけで決まる形）をしています。力にあたるものは

$$
-\frac{dV_\text{eff}}{d\theta} = \frac{p_\varphi^2\cos\theta}{m\ell^2\sin^3\theta} - mg\ell\sin\theta
$$

です（単位は J/rad、つまり N·m）。 $\varphi$ のほうは、 $\dot{\varphi} = \partial H/\partial p_\varphi = \dfrac{p_\varphi}{m\ell^2\sin^2\theta}$ が $\theta$ だけで決まるので、各歩の初めと終わりの $\theta$ での $\dot{\varphi}$ の平均で進めます。ベルレ法の「半歩ずつの運動量の更新」と同じ時点の値を使う書き方です。 $V_\text{eff}$ は $p_\varphi$ も含むので、運動量 $p_\theta$ を半歩進めるのと一緒に、 $\varphi$ も $\partial V_\text{eff}/\partial p_\varphi = \dot{\varphi}$ で半歩進めていることにあたり、こうすると4つの変数 $(\theta, \varphi, p_\theta, p_\varphi)$ すべてについてシンプレクティックな解き方になっています（結果だけ使います）。

第8回の関数を定義し直し、刻み $\Delta t = 0.01$ s（ $\theta$ の1往復の約 1/100）で、まず 5 秒、オイラー法とベルレ法を比べます。

```python
def euler_step(q, p, force, m, dt):
    """オイラー法：今の q, p だけを使って、両方を同時に進める"""
    return q + dt * p / m, p + dt * force(q)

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

force_eff = lambda a: p_phi0**2 * np.cos(a) / (I_b * np.sin(a)**3) - m_b * g * ell_b * np.sin(a)
H_eff = lambda a, p_: p_**2 / (2 * I_b) + V_eff(a)
phidot_of = lambda a: p_phi0 / (I_b * np.sin(a)**2)

def solve_with(step, dt, t_total):
    """θ, p_θ を step で進め、φ は各歩の初めと終わりの φ' の平均で進める"""
    n = int(round(t_total / dt))
    ths, pths = integrate(step, force_eff, th0, 0.0, I_b, dt, n)
    phis = np.concatenate([[0.0], np.cumsum(0.5 * dt * (phidot_of(ths[:-1]) + phidot_of(ths[1:])))])
    return np.arange(n + 1) * dt, ths, pths, phis

fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
for name, step in [("オイラー法", euler_step), ("ベルレ法", leapfrog_step)]:
    ts, ths, pths, phis = solve_with(step, 0.01, 5.0)
    Es = H_eff(ths, pths)
    axes[0].plot(ts, ths, lw=1, label=name)
    axes[1].plot(ts, Es - E0, lw=1, label=name)
    print(f"{name}：5 秒後のエネルギーの増え {Es[-1] - E0:+.2e} J、θ の範囲 {ths.min():.3f}〜{ths.max():.3f} rad")
axes[0].plot(tt[tt <= 5], th_t[tt <= 5], "k:", lw=1, label="solve_ivp")
axes[0].set_ylabel("ひもの傾き θ [rad]")
axes[1].set_ylabel("エネルギーの増え E − E(0) [J]")
for ax in axes:
    ax.set_xlabel("時間 t [s]")
    ax.legend()
    ax.grid(True)
plt.tight_layout()
plt.show()
```

オイラー法では、エネルギーが増え続け、5 秒で約 0.12 J 増えます。 $\theta$ の振れはどんどん広がり、外側の折り返しは 0.3 rad から 0.5 rad 以上になります（そのまま続けると、 $\theta$ が 0 の近くの壁に激しくぶつかり、計算が壊れます）。ベルレ法は、`solve_ivp` の点線とほとんど重なり、エネルギーの増えはグラフでは 0 のままです。

次に、ベルレ法で 60 秒解き、`solve_ivp` の答えと比べます。刻みも変えて、答えがどう変わるかを見ます。

```python
ph_ref = sol.sol(t_end)[1]                      # solve_ivp（rtol = 1e-10）の 60 秒後の φ
print(f"{'刻み Δt':>8} | {'E のずれの最大（割合）':>12} | {'p_φ':>6} | {'60 秒後の φ':>10} | solve_ivp との差")
for dt_ in [0.02, 0.01, 0.005]:
    ts, ths, pths, phis = solve_with(leapfrog_step, dt_, t_end)
    dE_max = np.max(np.abs(H_eff(ths, pths) / E0 - 1))   # E(0) に対する割合
    print(f"{dt_:7.3f} s | {dE_max:20.1e} | 一定 | {phis[-1]:10.4f} rad | {phis[-1] - ph_ref:+.1e} rad")
print(f"solve_ivp の 60 秒後の φ = {ph_ref:.4f} rad")
```

ベルレ法のエネルギーのずれは、刻みを半分にするとおよそ 1/4 になります（第8回と同じく $\Delta t^2$ に比例）。 $p_\varphi$ は、この解き方では最初から一定の数として扱っているので、ぴったり保存します。60 秒後の $\varphi$（真上から見て、おもりが回った角度の合計）も、刻みを細かくすると `solve_ivp` の答えに近づき、差はやはり約 1/4 ずつになります。

ただし、第8回で見たとおり、ベルレ法でも「いつ、どこにいるか」の誤差は少しずつたまります。エネルギーと角運動量（軌道の大きさと形）が崩れないのが、ベルレ法の良さです。

### やってみよう

60 秒のセルの刻みのリストに `0.05` を加えて動かしましょう。 $\theta$ の1往復（約 1 s）を 20 歩で進める粗い刻みでも、エネルギーは崩れないでしょうか。

## 楕円の向きが回る速さ

いよいよ、最初の問い (3) です。楕円の長い方の端は、 $\theta$ が最大になる所です。上の「1往復の時間」で求めた、 $\theta$ が最大になる時刻ごとの $\varphi$ を並べます。

もし楕円の向きが回らないなら、長い方の端は真下をはさんで反対側に交互に来るので、 $\theta$ が最大になるたびに、 $\varphi$ はちょうど $\pi$（180 度）ずつ進むはずです。 $\pi$ より多く進めば、その分だけ、楕円の向きが回っています。

```python
dphi = np.diff(ph_max) - np.pi                  # 1往復ごとに、π より余分に進んだ角度 [rad]
print(f"θ が最大になるたびの φ の進み − π：平均 {np.mean(dphi):.5f} rad（{np.degrees(np.mean(dphi)):.3f} 度）、"
      f"ばらつき {np.std(dphi):.1e} rad")
rate = np.mean(dphi) / T_theta                  # 楕円の向きが回る角速度 [rad/s]
print(f"楕円の向きが回る速さ：{np.degrees(rate):.3f} 度/s = 1 分で {np.degrees(rate) * 60:.0f} 度")
```

$\theta$ が最大になるたびに、 $\varphi$ は $\pi$ より約 0.057 rad（約 3.2 度）余分に進みます。ばらつきは $10^{-11}$ rad 程度より小さく、毎回同じだけ進みます。1往復が約 1.01 s なので、楕円の向きは1秒に約 3.2 度、1分で約 190 度回ります。上の絵で、60 秒で楕円の向きがおよそ半回転していたのと合います。回る向きは、おもりが回るのと同じ向き（反時計回り）です。

### なぜ回るのか

$\theta$ の1往復の時間（位相空間の閉じた線を1周する時間、 $dA/dE$）と、その間に $\varphi$ が進む角度は、どちらも2つの保存する量 $E$ と $p_\varphi$ で決まります。その間に $\varphi$ が進む角度が、ちょうど $\pi$ になる理由はありません。ちょうど $\pi$ になる代表的な場合は、真下へ戻ろうとする力が、真下からの距離に正確に比例する（ばねと同じ）ときで、そのときは楕円が閉じます（例題3で確かめます）。振り子は、振れが小さいときはこのばねに近いのですが、振れが大きくなるほど、少しずつずれます（第5回で、振れ幅が大きいと周期が伸びたのも、ばねからのずれのためでした）。そのずれが、1往復ごとの余分な進みとして、たまっていくのです。

振れ幅が小さいときは、楕円の向きが回る角速度について、次の近似の式が知られています（イギリスの天文学者エアリーの名前で呼ばれます。式の導き方はこの教材の範囲を超えるので、結果だけ使います）。

$$
\Omega_\text{楕円} \approx \frac{3}{8}\ \frac{ab}{\ell^2}\ \omega_0, \qquad \omega_0 = \sqrt{\frac{g}{\ell}}
$$

$a$、 $b$ は楕円の長い方と短い方の半径です。 $\theta$ の1往復（約 $\pi/\omega_0$。振り子の周期 $2\pi/\omega_0$ の半分）あたりにすると $\dfrac{3\pi}{8}\dfrac{ab}{\ell^2}$ rad です。単位は、 $ab/\ell^2$ が m²/m² で単位なし、 $\omega_0$ が 1/s なので、角速度の単位 rad/s になっています。 $ab$ に比例するので、まっすぐ往復する振り子（ $b = 0$）では回らず、楕円が太いほど速く回ります。

振れ幅を変えて、数値で解いた値と比べます。押し出す速さは、どの振れ幅でも、円すい振り子になる速さの半分にします（楕円の形がだいたい同じになるように）。

```python
def precession(th_start, phd_start, t_total=20.0):
    """θ が最大になるたびの φ の余分な進みの平均 [rad]、1往復の時間 [s]、楕円の半径 a, b [m] を返す"""
    s_ = [th_start, 0.0, 0.0, phd_start]
    sol_ = solve_ivp(rhs, [0, t_total], s_, events=theta_max_event, rtol=1e-11, atol=1e-13, dense_output=True)
    tm, phm = sol_.t_events[0], sol_.y_events[0][:, 1]
    th_dense = sol_.sol(np.linspace(0, t_total, 20001))[0]
    a = ell_b * np.sin(th_dense.max())
    b = ell_b * np.sin(th_dense.min())
    return np.mean(np.diff(phm)) - np.pi, np.mean(np.diff(tm)), a, b

print(f"{'振れ θ0':>7} | {'a [m]':>6} | {'b [m]':>6} | {'数値の余分な進み':>10} | {'エアリーの式 3πab/(8ℓ²)':>12} | 比")
for th_s0 in [0.05, 0.1, 0.2, 0.3, 0.5, 0.8]:
    phd_c = np.sqrt(g / (ell_b * np.cos(th_s0)))             # 円すい振り子になる φ'（例題2）
    adv, T_, a, b = precession(th_s0, 0.5 * phd_c)
    airy = 3 * np.pi / 8 * a * b / ell_b**2
    print(f"{th_s0:5.2f} rad | {a:6.3f} | {b:6.3f} | {adv:12.6f} rad | {airy:16.6f} rad | {adv / airy:.3f}")
```

振れ幅が小さいほど、数値の値とエアリーの式の比は 1 に近づきます（0.05 rad では 1.001）。0.3 rad（この回の振れ幅）では約 3 %、0.8 rad（約 46 度）では約 25 %、式からずれます。近似の式は振れ幅が小さいときの式で、大きい振れでは数値で解くのが確かです。

## 結果を確かめる

ここまでの計算を、この教材で使ってきたやり方で、まとめて確かめます。

**保存する量。** `solve_ivp` で解いた道では、エネルギー $E$ と角運動量 $p_\varphi$ が、表示した桁で一定でした。どちらも、運動方程式を作るときに教えていない量です。ベルレ法では、 $p_\varphi$ は初めから一定の数として使ったので確かめにはなりませんが、 $E$ のずれは、刻み 0.01 s で $10^{-5}$ ほどの割合に収まりました。

**刻みの変更。** ベルレ法の刻みを半分にすると、エネルギーのずれと、60 秒後の $\varphi$ の `solve_ivp` との差が、ともに約 1/4 になりました。`solve_ivp` の許容誤差 `rtol` も変えて、楕円の向きが回る速さが変わらないかを見ます。

```python
for rtol in [1e-6, 1e-8, 1e-10, 1e-12]:
    sol_r = solve_ivp(rhs, [0, 20], s0, events=theta_max_event, rtol=rtol, atol=rtol * 1e-2)
    adv_r = np.mean(np.diff(sol_r.y_events[0][:, 1])) - np.pi
    print(f"rtol = {rtol:g}：余分な進み {adv_r:.7f} rad")
```

`rtol` が粗いと少しずれますが、細かくすると答えは変わらなくなります。

**質量は効くか。** $L$ は全体に $m$ が掛かった形（ $m\ell^2(\dots) + mg\ell\cos\theta$）なので、ラグランジュの方程式から $m$ は消えます。上の $\ddot{\theta}$、 $\ddot{\varphi}$ の式にも $m$ は入っていませんでした。楕円の形と回る速さは、おもりの質量によりません（ $p_\varphi$ と $E$ の値は $m$ に比例します）。

**単位。**

- $p_\varphi = m\ell^2\sin^2\theta\ \dot{\varphi}$：kg·m²·(1/s) = kg·m²/s（角運動量の単位）
- $V_\text{eff}$ の1つ目の項 $\dfrac{p_\varphi^2}{2m\ell^2\sin^2\theta}$：(kg·m²/s)² ÷ (kg·m²) = kg·m²/s² = J
- 面積 $A = \oint p_\theta\ d\theta$：(kg·m²/s)·rad = J·s。 $dA/dE$ は J·s ÷ J = s

**極端な場合。**

- 横に押さない（ $p_\varphi = 0$）： $V_\text{eff}$ の壁が消え、ふつうの振り子（第5回）になる。楕円の短い半径 $b = 0$ なので、エアリーの式でも回らない
- 円すい振り子の速さで押す： $V_\text{eff}$ の谷の底にいるので、 $\theta$ は変わらず、楕円ではなく円になる（ $a = b$）。円の向きは決まらないので、「楕円の向きが回る」という言い方自体が意味を持たなくなる（例題2）
- 振れ幅を小さくする：数値の値がエアリーの式に近づく（上の表）

**このモデルから言えること。** 球面振り子の楕円の向きは、空気も地球の自転も無くても回る。その原因は、2つの保存する量で決まる「 $\theta$ の1往復」と「その間の $\varphi$ の進み」がずれていること。速さは、小さい振れでは $ab$ に比例する。**言えないこと。** 実際の5円玉の楕円の回り方の細かい数（空気の抵抗で振れがだんだん小さくなる、指でつまんだ支点が揺れる、糸がねじれる、など）。

## 実例：フーコーの振り子と、楕円の向きの回転

教材2「力学」第2部 第16回「動いている乗り物の中から見た運動（慣性力・遠心力・コリオリの力）」で一言触れたとおり、長い振り子を長い時間揺らすと、地球の自転のせいで、振れる面が少しずつ回ります（**フーコーの振り子**。1851 年に、フランスの物理学者フーコーがパリで公開実験をしたことで知られます）。緯度 $\lambda$ の場所では、面が回る角速度は $\Omega_\oplus\sin\lambda$ です（ $\Omega_\oplus = 7.292 \times 10^{-5}$ rad/s は、恒星に対して地球が自転する角速度で、よく知られた値です）。

ところが、この回で見たとおり、振り子が少しでも楕円を描くと、地球の自転と関係なく、楕円の向きが回ります。両方が同じくらいなら、地球の自転の効き目だけを取り出せません。どれくらい細い楕円なら、無視できるでしょうか。長さ 20 m、振れ幅 1 m の振り子（**仮の値**）を、東京（北緯約 35.7 度）で揺らすとして、エアリーの式で比べます。

```python
Omega_E = 7.292e-5                          # 地球の自転の角速度 [rad/s]（恒星に対して）
lat = np.radians(35.7)                      # 東京の緯度
rate_E = Omega_E * np.sin(lat)              # 振れる面が回る角速度 [rad/s]
ell_F, a_F = 20.0, 1.0                      # 振り子の長さ [m]、振れ幅 [m]（仮の値）
w_F = np.sqrt(g / ell_F)
print(f"地球の自転で面が回る速さ：{np.degrees(rate_E) * 3600:.2f} 度/時（1 回転に {2 * np.pi / rate_E / 3600:.0f} 時間）")
for b_F in [0.1, 0.01, 0.001]:
    rate_A = 3 / 8 * a_F * b_F / ell_F**2 * w_F
    print(f"楕円の短い半径 {b_F * 100:5.1f} cm：楕円の向きが回る速さ {np.degrees(rate_A) * 3600:6.2f} 度/時"
          f"（地球の自転の {rate_A / rate_E * 100:5.1f} %）")
```

地球の自転で面が回るのは、1時間に約 8.8 度（約 41 時間で1回転）です。楕円の短い半径が 1 cm（振れ幅 1 m の 1 %）でも、楕円の向きは1時間に約 1.35 度回り、地球の自転の効き目の 15 % ほどになります。1 mm でも 1.5 % ほどです。フーコーの振り子では、楕円を描かせないこと（まっすぐ振り始めること、楕円がだんだん太らないように工夫すること）が大事だと言われるのは、このためです。

身近な5円玉では、ひもの長さ 0.3 m、振れ幅 5 cm、短い半径 2 cm くらいでも、エアリーの式から楕円の向きは1秒に約 1.4 度（1分で約 80 度）回り、数十秒見ていれば十分に分かります（例題1）。

## AI に聞きながら進める

この教材の第1回「この教材での AI の使い方」のとおり、AI の答えは、数を入れて確かめます。この回の題材では、たとえば、次のような答えが返ってくることがあります。

```text
球面振り子の楕円の向きが回るのは、地球の自転によるコリオリの力のためです。
```

確かめるのは、次の点です。

- この回の計算には、地球の自転は入っていない。それでも楕円の向きは回った。だから、少なくとも「地球の自転だけが原因」ではない
- 大きさを比べる。5円玉の楕円は1分で何十度も回るが、地球の自転で東京の振り子の面が回るのは1時間に約 9 度。けたが違う
- AI が出した式（たとえば楕円の向きの回る速さの式）は、単位を見て、 $b = 0$（まっすぐ振る）で 0 になるか、振れ幅を小さくすると数値の答えに近づくかを確かめる

## この教材の全体の振り返り

この教材では、ニュートンの運動方程式を、別の言葉で書き直してきました。この回の題材で、それぞれを使った場所も書きます。

| 何を言っていたか | この回の題材での姿 |
| --- | --- |
| **偏微分と連鎖律**：ほかの変数を止めて1つだけ動かす。位置と速度を別々の変数とみなす（第2回） | $\partial L/\partial \dot{\varphi}$、 $\partial H/\partial p_\theta$ など、すべての式の部品 |
| **変分法**：道を入れると数が出る量（汎関数）が停留する道は、オイラー・ラグランジュの方程式を満たす（第3回） | 数値で解いた道を少しずらすと、作用の変化が $\varepsilon^2$ から始まる |
| **最小作用の原理**：実際の運動は、作用 $S = \int (T - V)\ dt$ を停留させる道（第4回） | 2つの座標を同時にずらしても、1次の変化が 0 |
| **ラグランジュの方程式**：座標を選び、 $T$ と $V$ を書けば、張力のような分からない力なしで運動方程式が出る（第5回） | ひもの張力を一度も考えずに、 $\ddot{\theta}$ と $\ddot{\varphi}$ の式が出た |
| **カオス**：決まった式でも、初めのわずかな違いが指数関数的に育つことがある（第6回） | 球面振り子は保存する量が2つあり、違いは時間に比例してしか育たない |
| **ネーターの定理**：対称性があると保存する量がある（第7回） | 縦の軸のまわりに回す → $p_\varphi$、時間をずらす → $E$ |
| **ハミルトニアン**：速度を運動量で書き直すと、1階の式2本ずつになる（第8回） | $p_\varphi$ が一定なので、 $\theta$ だけの運動（見かけの位置エネルギー）にまとまる |
| **位相空間**：状態は平面の1点、軌道の面積は作用の単位で、 $dA/dE$ が周期（第9回） | $\theta$ の1往復の時間を面積から出し、楕円の向きが回る理由が見えた |
| **シンプレクティックな解き方**：ベルレ法は、エネルギーが決まった幅に収まり、面積を変えない（第8回・第9回） | 60 秒解いても、エネルギーのずれは刻みの2乗に比例する小さな幅に収まる |
| **量子力学と統計力学へ**：作用と $\hbar$ の比べ方、位相空間の面積で状態を数える（第10回） | この回の軌道の面積（J·s）は $\hbar$ よりけた違いに大きく、古典力学でよく扱える |

ニュートンの運動方程式で「力」から考えると、球面振り子は、ひもの張力が向きも大きさも変わり続ける、面倒な問題です。この教材の書き方では、 $L$ を書き、対称性を見て、保存する量で運動を1つの座標にまとめ、位相空間で全体を1枚の絵にする、という順で、最後まで進めました。出てきた運動は、ニュートンの運動方程式と同じです。違うのは、**何に気づきやすいか** です。

第10回で見たとおり、この言葉（作用、ハミルトニアン、位相空間）は、量子力学と統計力学がそのまま使う言葉です。

## 例題

### 例題1

身近な5円玉で、楕円の向きが回る速さを見積もります。ひもの長さ $\ell = 0.3$ m とし、最初に $\theta_0 = 0.17$ rad（真下から約 5 cm）傾けた所で、横に押し出します。

1. 押し出す速さ `v_push` を、楕円の短い半径が約 2 cm になるように選びましょう（いくつか試して、 $b$ を表示させて決める）
2. その運動を 30 秒解いて、楕円の向きが1秒に何度回るかを数値で求め、エアリーの式 $\dfrac{3}{8}\dfrac{ab}{\ell^2}\omega_0$ と比べましょう

本文の `rhs` は `vals` の値で作ってあるので、`ell_b` を変えるだけでなく、`rhs` も作り直す必要があります。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。make_rhs(L_sph, [th, ph], vals) で作った関数は、ひもの長さを変えたいとき、どこを直して作り直せばよいですか。」

### 例題2

おもりが水平な円をぐるぐる回り、 $\theta$ が変わらない運動（**円すい振り子**）を調べます。

1. $V_\text{eff}(\theta)$ の谷の底（ $dV_\text{eff}/d\theta = 0$）で、 $p_\varphi = m\ell^2\sin^2\theta\ \dot{\varphi}$ を使うと、 $\dot{\varphi}^2 = \dfrac{g}{\ell\cos\theta}$ になることを、SymPy で確かめましょう
2. $\theta_0 = 0.3$ rad で、その $\dot{\varphi}$ で押し出したときの横の速さ [m/s] と、1周の時間 [s] を求めましょう
3. その状態から `solve_ivp` で 10 秒解き、 $\theta$ がほとんど変わらないことを確かめましょう

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。SymPy で、θ と p_φ を記号にした V_eff を θ で微分し、0 とおいた式に p_φ = m ℓ² sin²θ φ' を代入して、φ'² について解くには、どんな順で書けばよいですか。」

### 例題3

楕円の向きが回るのは、振り子の「真下へ戻ろうとする力」が、ばねのように距離に正確に比例しないからだ、と本文で書きました。これを確かめます。水平でなめらかな台の上の物（質量 $m$）が、台の真ん中にばね（ばね定数 $k$、自然の長さ 0）でつながれていて、台の上をどの向きにも動けるとします（**2次元のばね**）。極座標 $(r, \varphi)$ で

$$
L = \frac{1}{2}m\left(\dot{r}^2 + r^2\dot{\varphi}^2\right) - \frac{1}{2}kr^2
$$

です。この回と同じ流れで、(1) 保存する量を2つ言う（第7回）、(2) ハミルトニアンと見かけの位置エネルギーを作る（第8回）、(3) $r$ が最大になるたびの $\varphi$ の進み − $\pi$ を数値で求める、をやってみましょう。 $m = 0.1$ kg、 $k = 0.98$ N/m（ $\omega_0 = \sqrt{k/m}$ が、長さ 1 m の振り子の $\sqrt{g/\ell}$ とほぼ同じ）、最初に $r = 0.3$ m で、横向きに 0.5 m/s で押し出すとします。楕円の向きは回るでしょうか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。本文の球面振り子のコードを、2次元のばねに直すとき、θ と ℓ sin θ を何に置き換えればよいですか。」

## この回のポイント

- 1つの題材は、この教材の道具を順に使えば最後まで解ける： $L = T - V$（第5回）→ 作用の停留の確かめ（第3回・第4回）→ 対称性から保存する量（第7回）→ ハミルトニアンで1つの座標の運動にまとめる（第8回）→ 位相空間で1往復の時間（第9回）→ ベルレ法で長く解く（第8回）
- 球面振り子では、縦の軸のまわりに回す対称性から角運動量 $p_\varphi$ が、時間をずらす対称性からエネルギーが保存する。保存する量が座標の数だけあるので、カオスにならない
- 楕円の向きが回るのは、「 $\theta$ の1往復」の間に $\varphi$ がちょうど $\pi$ 進むとは限らないから。小さい振れでは、回る速さは $\dfrac{3}{8}\dfrac{ab}{\ell^2}\sqrt{g/\ell}$（エアリーの式）に近づき、フーコーの振り子では、この回転を地球の自転と見分けるために楕円を細く保つ必要がある

## 解答

### 例題1の解答

```python
ell_1 = 0.3                                           # ひもの長さ [m]
vals_1 = {m_s: m_b, ell_s: ell_1, g_s: g}
rhs_1 = make_rhs(L_sph, [th, ph], vals_1)
th0_1 = 0.17                                          # 約 5 cm 傾ける [rad]

def run_coin(v, t_total=30.0):
    s_ = [th0_1, 0.0, 0.0, v / (ell_1 * np.sin(th0_1))]
    sol_ = solve_ivp(rhs_1, [0, t_total], s_, events=theta_max_event, rtol=1e-11, atol=1e-13, dense_output=True)
    th_d = sol_.sol(np.linspace(0, t_total, 30001))[0]
    a, b = ell_1 * np.sin(th_d.max()), ell_1 * np.sin(th_d.min())
    adv = np.mean(np.diff(sol_.y_events[0][:, 1])) - np.pi
    T_ = np.mean(np.diff(sol_.t_events[0]))
    return a, b, adv / T_

for v in [0.1, 0.12, 0.15]:
    a, b, rate_ = run_coin(v)
    print(f"押す速さ {v} m/s：a = {a * 100:.1f} cm、b = {b * 100:.1f} cm")

a, b, rate_ = run_coin(0.12)
airy_rate = 3 / 8 * a * b / ell_1**2 * np.sqrt(g / ell_1)
print(f"数値：{np.degrees(rate_):.3f} 度/s、エアリーの式：{np.degrees(airy_rate):.3f} 度/s")
```

押し出す速さが約 0.12 m/s のとき、 $a \approx 5.1$ cm、 $b \approx 2$ cm になります。楕円の向きは1秒に約 1.5 度（1分で約 90 度）回り、エアリーの式の値とほぼ同じです（振れが小さいので、ずれは 1 % ほど）。数十秒見ていれば、楕円の向きが変わるのが目で分かる速さです。地球の自転の効き目（1時間に約 9 度）より、何百倍も速いことにも注意しましょう。

### 例題2の解答

```python
TH_, PP, M_, LL, G_, W_ = sp.symbols('theta p_phi m ell g phidot', positive=True)
V_eff_sym = PP**2 / (2 * M_ * LL**2 * sp.sin(TH_)**2) - M_ * G_ * LL * sp.cos(TH_)
cond = sp.diff(V_eff_sym, TH_).subs(PP, M_ * LL**2 * sp.sin(TH_)**2 * W_)   # 谷の底の条件に p_φ を入れる
W2 = sp.symbols('W2', positive=True)                                    # φ'² を1つの文字で表す
print("φ'² =", sp.solve(sp.Eq(cond.subs(W_**2, W2), 0), W2))

phd_c = np.sqrt(g / (ell_b * np.cos(th0)))
print(f"φ' = {phd_c:.4f} rad/s、横の速さ {phd_c * ell_b * np.sin(th0):.4f} m/s、1 周 {2 * np.pi / phd_c:.4f} s")

sol_c = solve_ivp(rhs, [0, 10], [th0, 0.0, 0.0, phd_c], t_eval=np.linspace(0, 10, 1001), rtol=1e-11, atol=1e-13)
print(f"10 秒間の θ の変わる幅：{np.ptp(sol_c.y[0]):.1e} rad")
```

1. $\dfrac{dV_\text{eff}}{d\theta} = -\dfrac{p_\varphi^2\cos\theta}{m\ell^2\sin^3\theta} + mg\ell\sin\theta = 0$ に $p_\varphi = m\ell^2\sin^2\theta\ \dot{\varphi}$ を入れると、 $m\ell^2\sin\theta\cos\theta\ \dot{\varphi}^2 = mg\ell\sin\theta$、つまり $\dot{\varphi}^2 = \dfrac{g}{\ell\cos\theta}$ です。これは、本文の $\ddot{\theta}$ の式で $\ddot{\theta} = 0$ とおいたものとも同じです
2. $\dot{\varphi} \approx 3.20$ rad/s、横の速さ $\ell\sin\theta_0\ \dot{\varphi} \approx 0.95$ m/s、1周 $2\pi\sqrt{\ell\cos\theta/g} \approx 1.96$ s です。本文の 0.5 m/s は、この約半分でした
3. $\theta$ の変わる幅は $10^{-11}$ rad 程度より小さく、計算の誤差の範囲で一定です。 $\theta$ が変わらないので楕円ではなく円で、「楕円の向きが回る」ことは起きません

### 例題3の解答

```python
r_s, ph2 = sp.Function('r')(t), sp.Function('phi')(t)
k_s = sp.symbols('k', positive=True)
L_2d = sp.Rational(1, 2) * m_s * (r_s.diff(t)**2 + r_s**2 * ph2.diff(t)**2) - sp.Rational(1, 2) * k_s * r_s**2
print("∂L/∂φ =", sp.diff(L_2d, ph2), "、 p_φ =", sp.diff(L_2d, ph2.diff(t)))
print("E =", energy_function(L_2d, [r_s, ph2]))

R_, PHI_, Rd, PHId, p_r, p_phi2 = sp.symbols('r phi rdot phidot p_r p_phi')
L_2d_sym = L_2d.subs({r_s.diff(t): Rd, ph2.diff(t): PHId}).subs({r_s: R_, ph2: PHI_})
print("H =", hamiltonian(L_2d_sym, [R_, PHI_], [Rd, PHId], [p_r, p_phi2]))

m2, k2, r0, v0 = 0.1, 0.98, 0.3, 0.5
rhs_2d = make_rhs(L_2d, [r_s, ph2], {m_s: m2, k_s: k2})

def r_max_event(t_, s):
    return s[2]                   # r' が 0 になるとき
r_max_event.direction = -1        # r が一番大きくなる瞬間

sol_2d = solve_ivp(rhs_2d, [0, 60], [r0, 0.0, 0.0, v0 / r0], events=r_max_event, rtol=1e-11, atol=1e-13)
adv_2d = np.diff(sol_2d.y_events[0][:, 1]) - np.pi
print(f"r が最大になるたびの φ の進み − π：平均 {np.mean(adv_2d):.1e} rad（{len(adv_2d)} 回）")
print(f"比べると、球面振り子では {np.mean(dphi):.4f} rad")
```

(1) $L$ に $\varphi$ が現れないので角運動量 $p_\varphi = mr^2\dot{\varphi}$ が、 $L$ が時刻を含まないのでエネルギー $E = \frac{1}{2}m(\dot{r}^2 + r^2\dot{\varphi}^2) + \frac{1}{2}kr^2$ が保存します。(2) $H = \dfrac{p_r^2}{2m} + \dfrac{p_\varphi^2}{2mr^2} + \dfrac{1}{2}kr^2$ で、見かけの位置エネルギーは $V_\text{eff}(r) = \dfrac{p_\varphi^2}{2mr^2} + \dfrac{1}{2}kr^2$ です。球面振り子の $\ell\sin\theta$ が $r$ に、 $-mg\ell\cos\theta$（小さい $\theta$ では $\frac{1}{2}mg\ell\theta^2$ に近い）が $\frac{1}{2}kr^2$ に置き換わった形です。(3) $\varphi$ の進み − $\pi$ は $10^{-11}$ rad 程度より小さく（計算の誤差の範囲で 0）、楕円の向きは回りません。2次元のばねでは、真ん中へ戻ろうとする力 $-kr$ が距離に正確に比例するので、 $x$ と $y$ の向きの振動がまったく同じ周期 $2\pi/\omega_0$ で独立に起き、道は閉じた楕円になります。球面振り子の楕円が回るのは、振り子がこの「ばね」から少しずれているからだと分かります。

---

次の回：なし（教材9「解析力学」はこの回で終わりです）。続けて読むなら、この教材の言葉（ハミルトニアン、位相空間、作用）をそのまま使う、教材7「量子力学」と教材6「統計力学」です。第10回「量子力学と統計力学へのつながり」に、どの回につながるかを書いてあります。
