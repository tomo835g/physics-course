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

# 教材9「解析力学」第6回　2つつないだ振り子（二重振り子とカオス）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/9_analytical_mechanics/06_double_pendulum_chaos.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

**この回でできるようになること**

- 振り子の下にもう1つ振り子をつないだ「二重振り子」の運動方程式を、$T$ と $V$ を書くだけで SymPy に出させ、数値で解ける
- 小さい振れでは、2つの決まった揺れ方（基準振動：同じ向きに揺れる・逆向きに揺れる）があることを、固有値の計算で示せる
- 大きい振れでは、初めの角度を 100万分の1 ラジアン変えただけの2本の運動の差が指数関数的に開くこと（カオス）を片対数のグラフで確かめ、「決まっているのに予言できない」の意味を正しく説明できる

**先に済ませておく回**：第5回「ラグランジュの方程式で振り子やばねを解く」（解く手順の5つの段と、`equations_of_motion`・`to_numeric`・`make_rhs` の3つの関数を使います。この回の中でも同じものを定義し直すので、第5回のファイルは要りません）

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
from scipy.linalg import eigh       # 固有値を求める（後で説明します）
from sympy.calculus.euler import euler_equations
from matplotlib import animation      # アニメーションを作る
from IPython.display import HTML       # アニメーションを Colab に表示する

g = const.g  # 標準の重力加速度 9.80665 m/s^2（scipy.constants の値）
```

振り子のおもりの下に、もう1本ひもをつけて、もう1つおもりをつるします。これが **二重振り子** です。小さく揺らすと、きれいに揺れます。ところが大きく振って放すと、下のおもりがくるくる回ったり、急に向きを変えたりして、とても複雑に動きます。しかも、同じように放したつもりでも、毎回まるで違う動き方になります。

この回は、第5回の手順でこの二重振り子を解き、

- 小さい振れ：2つの決まった揺れ方の組み合わせになる
- 大きい振れ：初めのほんのわずかな違いが、どんどん大きくなる（**カオス**）

の2つを、数で確かめます。

## 第5回の道具を用意する

第5回で作った3つの関数を、そのまま定義し直します。中でしていることは「SymPy でラグランジュの方程式を出し、加速度について解く」「数を入れられる Python の関数に直す」「`solve_ivp` に渡す形にする」の3つでした。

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

## 二重振り子の T と V を書く

第5回の5つの段のとおりに進めます。上のおもり（質量 $m_1$）は長さ $\ell_1$ のひもで支点につるし、下のおもり（質量 $m_2$）は長さ $\ell_2$ のひもで上のおもりにつるします。ひもは軽く、伸び縮みもたるみもせず、摩擦や空気の抵抗は無いとします（大きく振ると本物のひもはたるむので、軽くて曲がらない棒だと思ってください）。

1. **座標**：上のひもの真下からの角度 $\theta_1$ と、下のひもの真下からの角度 $\theta_2$ の2つ。下のひもの角度も、上のひもからではなく **真下から** 測ります
2. **$T$ と $V$**：支点を原点、上を正にすると、おもりの位置は
   - 上のおもり：$(x_1, y_1) = (\ell_1\sin\theta_1,\ -\ell_1\cos\theta_1)$
   - 下のおもり：$(x_2, y_2) = (x_1 + \ell_2\sin\theta_2,\ y_1 - \ell_2\cos\theta_2)$（上のおもりの位置から、さらにひもの分だけ進む）

   位置を時間で微分して速さの2乗を作り、$T = \frac{1}{2}m_1(\dot{x}_1^2 + \dot{y}_1^2) + \frac{1}{2}m_2(\dot{x}_2^2 + \dot{y}_2^2)$。$V = m_1 g y_1 + m_2 g y_2$（支点の高さを 0）
3. **$L = T - V$**

```python
m1_s, m2_s, l1_s, l2_s, g_s = sp.symbols('m_1 m_2 ell_1 ell_2 g', positive=True)
th1 = sp.Function('theta_1')(t)
th2 = sp.Function('theta_2')(t)

x1 = l1_s * sp.sin(th1)
y1 = -l1_s * sp.cos(th1)
x2 = x1 + l2_s * sp.sin(th2)
y2 = y1 - l2_s * sp.cos(th2)

T_dp = sp.simplify(sp.Rational(1, 2) * m1_s * (x1.diff(t)**2 + y1.diff(t)**2)
                   + sp.Rational(1, 2) * m2_s * (x2.diff(t)**2 + y2.diff(t)**2))
V_dp = m1_s * g_s * y1 + m2_s * g_s * y2
L_dp = T_dp - V_dp
print("T =", sp.expand(T_dp))
print("V =", V_dp)
```

整理すると

$$
T = \frac{1}{2}(m_1 + m_2)\ell_1^2\dot{\theta}_1^2 + \frac{1}{2}m_2\ell_2^2\dot{\theta}_2^2 + m_2\ell_1\ell_2\,\dot{\theta}_1\dot{\theta}_2\cos(\theta_1 - \theta_2)
$$

$$
V = -(m_1 + m_2)g\ell_1\cos\theta_1 - m_2 g\ell_2\cos\theta_2
$$

です。$T$ の最後の項が、2つの振り子が **つながっている** ことを表します。下のおもりの速度は「上のおもりの速度」と「上のおもりから見た回る速度」の足し算なので、速さの2乗には2つの掛け算（向きのそろい具合 $\cos(\theta_1 - \theta_2)$ が付く）が出てきます。単位も見ておきます。どの項も「質量 × 長さ² × (角速度)²」（kg·m²/s² = J）か「質量 × 加速度 × 長さ」（J）で、そろっています。

4. **方程式を出す**：SymPy に任せます。

```python
acc1, acc2 = equations_of_motion(L_dp, [th1, th2])
print("θ1'' =", acc1)
print()
print("θ2'' =", acc2)
```

長い式が出てきました。人の手で出すと、ここで書き間違えやすいところです。

**力で書くとどれくらい大変か**、一言だけ見ておきます。力で解くなら、上のひもの張力 $S_1$ と下のひもの張力 $S_2$ という、前もって分からない力が2つ出てきます。上のおもりには $S_1$（支点の向き）と $S_2$（下のおもりの向き）と重力、下のおもりには $S_2$ と重力がかかり、2つのおもりの横と縦で合わせて4本の運動方程式を立て、そこから $S_1$ と $S_2$ を消して $\ddot{\theta}_1$ と $\ddot{\theta}_2$ の式を作ります。しかも下のおもりの加速度には、上のおもりの円運動の分（向心加速度など）が入り込みます。ラグランジュの方程式では、位置を2行書くだけで済み、張力は一度も出てきませんでした（第5回で見たとおり、仕事をしない拘束力は $L$ に出てきません）。

確かめとして、下のおもりを外した場合（$m_2 = 0$）を見ます。上の振り子は、ふつうの振り子 $\ddot{\theta}_1 = -(g/\ell_1)\sin\theta_1$ に戻るはずです。

```python
print("m2 = 0 のとき θ1'' =", sp.simplify(acc1.subs(m2_s, 0)))
```

この回では、おもりは2つとも $m_1 = m_2 = 0.2$ kg、ひもは2本とも $\ell_1 = \ell_2 = 1.0$ m にします（第5回の振り子と同じ値）。

5. **数値で解いて確かめる**：数を入れ、`solve_ivp` に渡す関数と、エネルギー $T + V$ を計算する関数を作ります。

```python
vals = {m1_s: 0.2, m2_s: 0.2, l1_s: 1.0, l2_s: 1.0, g_s: g}   # 質量 [kg]、長さ [m]
coords = [th1, th2]
rhs_dp = make_rhs(L_dp, coords, vals)
energy_dp = to_numeric([T_dp + V_dp], coords, vals)
ell = 1.0

def energies(sol):
    """solve_ivp の答え sol の各時刻のエネルギー T + V [J] を並べて返す"""
    return np.array([energy_dp(sol.y[:2, i], sol.y[2:, i])[0] for i in range(len(sol.t))])

def bob2_xy(sol):
    """下のおもりの位置 (x2, y2) [m] を返す"""
    th1_, th2_ = sol.y[0], sol.y[1]
    return ell * np.sin(th1_) + ell * np.sin(th2_), -ell * np.cos(th1_) - ell * np.cos(th2_)
```

まず小さく（2つとも 5 度）と、大きく（2つとも 120 度）振って放し、10 秒間の下のおもりの道を描きます。

```python
t_end = 10
t_eval = np.linspace(0, t_end, 2001)
fig, axes = plt.subplots(1, 2, figsize=(10, 5))
for ax, deg in zip(axes, [5, 120]):
    s0 = [np.radians(deg), np.radians(deg), 0.0, 0.0]          # [θ1, θ2, θ1', θ2']
    sol = solve_ivp(rhs_dp, [0, t_end], s0, t_eval=t_eval, rtol=1e-9, atol=1e-12)
    xb, yb = bob2_xy(sol)
    E = energies(sol)
    ax.plot(xb, yb, lw=0.7)
    ax.plot([0], [0], "k^", ms=10)
    ax.set_aspect("equal")
    ax.set_xlabel("横 x [m]")
    ax.set_ylabel("高さ y [m]（支点が 0）")
    ax.set_title(f"2つとも {deg} 度から放す（10 秒）")
    ax.grid(True)
    print(f"{deg} 度：エネルギーの相対的なずれの最大 = {np.max(np.abs(E / E[0] - 1)):.1e}")
plt.tight_layout()
plt.show()
```

5 度のほうは、下のおもりが真下の近くで整った形を描きます。120 度のほうは、下のおもりが支点の上まで上がったり、ぐるっと回ったりして、道がもつれた糸のようになります。どちらもエネルギーはよく保存している（ずれは 120 度でも 10⁻⁷ より小さい）ので、この違いは計算の誤りではなく、二重振り子そのものの性質です。この2つを、順に調べます。

## 小さい振れ：2つの基準振動

### 揺れ方を探す

まず小さい振れです。2つとも 5 度から放した上の図をよく見ると、整ってはいるものの、同じ道を繰り返してはいません。$\theta_1$ と $\theta_2$ を時間のグラフにすると、どうなっているでしょうか。

```python
t_eval = np.linspace(0, 20, 4001)
s0 = [np.radians(5), 0.0, 0.0, 0.0]          # 上だけ 5 度傾け、下のひもは真下
sol_small = solve_ivp(rhs_dp, [0, 20], s0, t_eval=t_eval, rtol=1e-9, atol=1e-12)

plt.figure(figsize=(9, 3.5))
plt.plot(sol_small.t, np.degrees(sol_small.y[0]), label="θ1（上）")
plt.plot(sol_small.t, np.degrees(sol_small.y[1]), label="θ2（下）")
plt.xlabel("時間 t [s]")
plt.ylabel("角度 [度]")
plt.title("上だけ 5 度傾けて放した二重振り子")
plt.legend()
plt.grid(True)
plt.show()
```

ゆっくりした揺れと速い揺れが混ざった、でこぼこの形です。ところが、放し方をうまく選ぶと、2つのおもりが **同じ振動数で、そろって** 揺れ続ける揺れ方があります。これを **基準振動** と呼びます。

基準振動を探すために、振れが小さいとして方程式を近似します。角度も角速度も小さいので、$T$ と $V$ のうち、小さい量（角度・角速度）の2乗の項まで残し、3乗以上の項は捨てます。

- $T$：どの項にも、もともと角速度が2つ掛かっているので、$\cos(\theta_1 - \theta_2) \approx 1$ としてよい
- $V$：$\cos\theta \approx 1 - \theta^2/2$ を使う

すると、$T$ と $V$ は

$$
T \approx \frac{1}{2}\sum_{i,j} M_{ij}\,\dot{\theta}_i\dot{\theta}_j, \qquad V \approx \text{定数} + \frac{1}{2}\sum_{i,j} K_{ij}\,\theta_i\theta_j
$$

という形になります。$M$ と $K$ は 2×2 の数の表（**行列**）で、$M_{ij}$ は $T$ を $\dot{\theta}_i$ と $\dot{\theta}_j$ で1回ずつ偏微分して、角度を 0 にしたもの、$K_{ij}$ は $V$ を $\theta_i$ と $\theta_j$ で偏微分して角度を 0 にしたものです。SymPy で作ります。

```python
th_syms = sp.symbols('a1 a2')       # 角度 θ1, θ2 を入れる文字
w_syms = sp.symbols('w1 w2')        # 角速度 θ1', θ2' を入れる文字
T_plain = T_dp.subs({th1.diff(t): w_syms[0], th2.diff(t): w_syms[1]}).subs({th1: th_syms[0], th2: th_syms[1]})
V_plain = V_dp.subs({th1: th_syms[0], th2: th_syms[1]})
at_rest = {th_syms[0]: 0, th_syms[1]: 0}

M_mat = sp.Matrix(2, 2, lambda i, j: sp.diff(T_plain, w_syms[i], w_syms[j]).subs(at_rest))
K_mat = sp.Matrix(2, 2, lambda i, j: sp.diff(V_plain, th_syms[i], th_syms[j]).subs(at_rest))
print("M ="); sp.pprint(sp.simplify(M_mat))
print("K ="); sp.pprint(sp.simplify(K_mat))
```

$$
M = \begin{pmatrix} (m_1 + m_2)\ell_1^2 & m_2\ell_1\ell_2 \\ m_2\ell_1\ell_2 & m_2\ell_2^2 \end{pmatrix}, \qquad
K = \begin{pmatrix} (m_1 + m_2)g\ell_1 & 0 \\ 0 & m_2 g\ell_2 \end{pmatrix}
$$

です。この近似の $L$ からラグランジュの方程式を作ると、ばねの $m\ddot{x} = -kx$ を2つ組にした形

$$
M\begin{pmatrix}\ddot{\theta}_1 \\ \ddot{\theta}_2\end{pmatrix} = -K\begin{pmatrix}\theta_1 \\ \theta_2\end{pmatrix}
$$

になります（ばねの $m$ が $M$ に、$k$ が $K$ に替わったもの）。行列と、縦に並べた数の組（**ベクトル**）の掛け算は、行ごとに「掛けて足す」計算です。たとえば左辺の1行目は $M_{11}\ddot{\theta}_1 + M_{12}\ddot{\theta}_2$ で、上の式は2本の方程式をまとめて書いたものです。

### 固有値で振動数を出す

そろって揺れる揺れ方を、$\theta_1 = A_1\cos\omega t$、$\theta_2 = A_2\cos\omega t$（同じ $\omega$）と置いて探します。2回微分すると $-\omega^2$ 倍になるので、上の式に入れて $\cos\omega t$ を払うと

$$
K\begin{pmatrix}A_1 \\ A_2\end{pmatrix} = \omega^2 M\begin{pmatrix}A_1 \\ A_2\end{pmatrix}, \quad\text{つまり}\quad M^{-1}K\begin{pmatrix}A_1 \\ A_2\end{pmatrix} = \omega^2\begin{pmatrix}A_1 \\ A_2\end{pmatrix}
$$

です（$M^{-1}$ は $M$ の逆行列。$M$ で割ることにあたります）。行列 $A$ を掛けても向きが変わらず、ただ $\lambda$ 倍になるだけのベクトル $v$（$Av = \lambda v$）を **固有ベクトル**、その倍率 $\lambda$ を **固有値** と呼びます。つまり

- 基準振動の振動数の2乗 $\omega^2$ が、行列 $M^{-1}K$ の固有値
- そのときの振れ幅の組 $(A_1, A_2)$ が、固有ベクトル

です。2×2 の行列には固有値が（ふつう）2つあるので、基準振動も2つあります。固有値をきちんと学びたい人は、教材1 第23回「固有値と固有ベクトル（向きを変えないベクトル）」や、教材3 第7回「振動をばらばらの揺れ方に分ける（数学：行列と固有値を急ぎ足で）」を見てください。ここでは計算は SymPy に任せます。まず、2つのおもりと2本のひもが同じ場合（$m_1 = m_2 = m$、$\ell_1 = \ell_2 = \ell$）を文字のまま解きます。

```python
m_s, l_s = sp.symbols('m ell', positive=True)
same = {m1_s: m_s, m2_s: m_s, l1_s: l_s, l2_s: l_s}
A_mat = sp.simplify(M_mat.subs(same).inv() * K_mat.subs(same))
for lam, mult, vecs in A_mat.eigenvects():
    v = sp.simplify(vecs[0] / vecs[0][0])          # A1 = 1 にそろえる
    print("ω² =", sp.simplify(lam), "   振れ幅の比 (A1, A2) =", list(v))
```

結果は

$$
\omega_\text{同}^2 = (2 - \sqrt{2})\frac{g}{\ell},\ \ (A_1, A_2) = (1, \sqrt{2}); \qquad
\omega_\text{逆}^2 = (2 + \sqrt{2})\frac{g}{\ell},\ \ (A_1, A_2) = (1, -\sqrt{2})
$$

です。

- **同相の基準振動**（ゆっくり）：2つのおもりが同じ向きに振れ、下のひもの振れ角は上の $\sqrt{2} \approx 1.41$ 倍。角振動数は $\sqrt{2 - \sqrt{2}}\sqrt{g/\ell} \approx 0.765\sqrt{g/\ell}$ で、長さ $\ell$ のふつうの振り子（$\sqrt{g/\ell}$）より遅い
- **逆相の基準振動**（速い）：2つが逆向きに振れ、下は上の $\sqrt{2}$ 倍の振れ角で反対側へ。角振動数は $\sqrt{2 + \sqrt{2}}\sqrt{g/\ell} \approx 1.848\sqrt{g/\ell}$

単位は、$g/\ell$ が (m/s²)/m = 1/s² なので、$\omega$ はちゃんと 1/s（rad/s）です。$\ell = 1.0$ m で周期にすると、次のとおりです。

```python
w0 = np.sqrt(g / ell)                                   # ふつうの振り子の角振動数 [rad/s]
w_in = np.sqrt(2 - np.sqrt(2)) * w0                     # 同相
w_out = np.sqrt(2 + np.sqrt(2)) * w0                    # 逆相
print(f"ふつうの振り子（ℓ = 1.0 m）：周期 {2 * np.pi / w0:.3f} s")
print(f"同相の基準振動：角振動数 {w_in:.3f} rad/s、周期 {2 * np.pi / w_in:.3f} s")
print(f"逆相の基準振動：角振動数 {w_out:.3f} rad/s、周期 {2 * np.pi / w_out:.3f} s")
```

数値でも固有値を出しておきます。SciPy の `eigh(K, M)` は、$Kv = \lambda Mv$ を満たす $\lambda$（つまり $M^{-1}K$ の固有値）と $v$ を、$\lambda$ の小さい順に返します（$M$ と $K$ が、いまのように左上から右下への斜めの線について対称な行列のときに使える命令です）。

```python
M_num = np.array(M_mat.subs(vals), dtype=float)
K_num = np.array(K_mat.subs(vals), dtype=float)
lams, vecs = eigh(K_num, M_num)
for lam, v in zip(lams, vecs.T):                        # 固有ベクトルは列に並んでいる
    print(f"ω = {np.sqrt(lam):.3f} rad/s、振れ幅の比 A2/A1 = {v[1] / v[0]:+.3f}")
```

### 基準振動の形で放してみる

本当にそろって揺れるか、近似をしていない方程式（`rhs_dp`）で確かめます。上のひもを 3 度、下のひもをその $\pm\sqrt{2}$ 倍だけ傾けて放します。

```python
t_eval = np.linspace(0, 8, 1601)
fig, axes = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True)
for ax, sign, name, w in zip(axes, [+1, -1], ["同相", "逆相"], [w_in, w_out]):
    a = np.radians(3)
    sol = solve_ivp(rhs_dp, [0, 8], [a, sign * np.sqrt(2) * a, 0.0, 0.0], t_eval=t_eval, rtol=1e-9, atol=1e-12)
    ax.plot(sol.t, np.degrees(sol.y[0]), label="θ1（上）")
    ax.plot(sol.t, np.degrees(sol.y[1]), label="θ2（下）")
    ax.plot(t_eval, np.degrees(a) * np.cos(w * t_eval), "k:", lw=1.5, label="（初めの θ1）× cos ωt（基準振動の式）")
    ax.set_ylabel("角度 [度]")
    ax.set_title(f"{name}の基準振動（周期 {2 * np.pi / w:.2f} s）")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True)
axes[1].set_xlabel("時間 t [s]")
plt.tight_layout()
plt.show()
```

どちらの放し方でも、2つのおもりはでこぼこせず、1つの振動数で揺れ続けます。上のおもりの角度は点線（式から出した $\omega$ の cos）にほぼ乗っています。逆相のほうは、8 秒たつと点線から少し遅れます。近似をしていない方程式では、第5回の1本の振り子と同じく、振れ幅があると振動数がわずかに小さく（周期がわずかに長く）なるからです。この回の値で計算すると、3 度で放したときの周期の伸びは、同相では 0.02 % ほどなのに、逆相では 0.5 % ほどあります。逆相では2本のひもが逆向きに振れて大きく折れ曲がる（2本のひもの間の角度が7度ほど開く）ので、小さい振れの近似からの外れが大きく効き、しかも 8 秒の間に7回ほど揺れるうちにずれが積もって、目に見えるようになります（振れ幅をもっと小さくすると、ずれも小さくなります）。

最初の「上だけ 5 度傾けた」放し方は、この2つの基準振動の **足し算** です。$(1, 0) = \frac{1}{2}(1, \sqrt{2}) + \frac{1}{2}(1, -\sqrt{2})$ なので、同相と逆相を半分ずつ混ぜた揺れ方になり、振動数の違う2つが重なってでこぼこに見えていたのです。振れが小さい間は、どんな揺れ方もこの2つの足し算で書けます（方程式が $\theta$ の1次の式になり、解を足しても解になるからです）。

### やってみよう

基準振動の形で放すセルで、`a = np.radians(3)` を `np.radians(30)`、さらに `np.radians(60)` に変えて動かしましょう。点線（小さい振れの式）からずれ始めるのは、どれくらいの角度からですか。振れが大きくなると $\sin\theta \approx \theta$ の近似が成り立たなくなり、「2つの基準振動の足し算」という見方も崩れていきます。確かめたら `3` に戻しておきましょう。

## 大きい振れ：わずかな違いが大きく育つ

### 100万分の1 ラジアンだけ違う2本

ここからがこの回の山場です。2つとも 120 度から放した二重振り子と、上のひもの角度だけを $10^{-6}$ rad（約 0.00006 度）大きくして放した二重振り子を、並べて解きます。$10^{-6}$ rad は、1 m のひもの先で 1 マイクロメートル（髪の毛の太さの 100 分の1 ほど）の違いです。どんなに丁寧に手で放しても、この精度でそろえることはできません。

```python
t_end = 30
t_eval = np.linspace(0, t_end, 6001)
th0 = np.radians(120)
delta = 1e-6                                              # 初めの角度の違い [rad]
sol_a = solve_ivp(rhs_dp, [0, t_end], [th0, th0, 0.0, 0.0], t_eval=t_eval, rtol=1e-10, atol=1e-13)
sol_b = solve_ivp(rhs_dp, [0, t_end], [th0 + delta, th0, 0.0, 0.0], t_eval=t_eval, rtol=1e-10, atol=1e-13)

xa, ya = bob2_xy(sol_a)
xb, yb = bob2_xy(sol_b)
plt.figure(figsize=(9, 3.5))
plt.plot(sol_a.t, xa, label="2つとも 120 度")
plt.plot(sol_b.t, xb, "--", label="上だけ $10^{-6}$ rad 大きく")
plt.xlabel("時間 t [s]")
plt.ylabel("下のおもりの横の位置 x2 [m]")
plt.title("初めがほとんど同じ2本の二重振り子")
plt.legend(loc="lower left")
plt.grid(True)
plt.show()
```

しばらくの間、2本の線はぴったり重なっていて、違いは見えません。ところが 10 秒を過ぎたあたりで急に離れ始め、その後はまるで別の動き方になります。

### 差を片対数のグラフで見る

違いがどう育つかを、2本の下のおもりの位置の差（距離）$d(t)$ で測ります。差は $10^{-6}$ m ほどから始まり、最大でも 4 m（下のおもりが動ける円の直径）にしかならないので、桁が大きく変わります。そこで縦軸を対数の目盛りにした **片対数のグラフ** で描きます。片対数のグラフでは、$d = d_0 e^{\lambda t}$ のような指数関数は、両辺の対数を取ると $\ln d = \ln d_0 + \lambda t$ なので、**傾き $\lambda$ の直線** に見えます。

比べるために、小さい振れ（2つとも 10 度）でも同じことをします。

```python
def separation(deg, delta=1e-6, t_end=30, rtol=1e-10):
    """2つとも deg 度の二重振り子と、上だけ delta [rad] 大きくしたものの、下のおもりの距離 [m]"""
    a = np.radians(deg)
    t_eval = np.linspace(0, t_end, 6001)
    s1 = solve_ivp(rhs_dp, [0, t_end], [a, a, 0.0, 0.0], t_eval=t_eval, rtol=rtol, atol=rtol * 1e-3)
    s2 = solve_ivp(rhs_dp, [0, t_end], [a + delta, a, 0.0, 0.0], t_eval=t_eval, rtol=rtol, atol=rtol * 1e-3)
    x1_, y1_ = bob2_xy(s1)
    x2_, y2_ = bob2_xy(s2)
    return t_eval, np.hypot(x1_ - x2_, y1_ - y2_)

tt, d120 = separation(120)
_, d10 = separation(10)

# 指数関数的に育っている所（10^-5 m から 10^-1 m まで）に直線を当てはめて傾きを読む
reached = (d120 > 1e-1).any()                               # 差が 10^-1 m に届いたか
if reached:
    grow = (d120 > 1e-5) & (d120 < 1e-1) & (tt < tt[np.argmax(d120 > 1e-1)])
    lam, c = np.polyfit(tt[grow], np.log(d120[grow]), 1)    # ln d = lam * t + c
    print(f"傾き λ ≈ {lam:.2f} /s（差が e 倍になる時間 {1 / lam:.2f} s、2倍になる時間 {np.log(2) / lam:.2f} s）")
else:
    print("差が 10^-1 m に届かないので、傾きは読みません")

plt.figure(figsize=(9, 4.5))
plt.semilogy(tt, d120, label="2つとも 120 度（大きい振れ）")
plt.semilogy(tt, d10, label="2つとも 10 度（小さい振れ）")
if reached:
    plt.semilogy(tt[grow], np.exp(lam * tt[grow] + c), "k--", lw=2, label=f"当てはめた直線（傾き λ = {lam:.2f} /s）")
plt.xlabel("時間 t [s]")
plt.ylabel("2本の下のおもりの距離 d [m]")
plt.title("初めに $10^{-6}$ rad だけ違う2本の二重振り子の差")
plt.legend(fontsize=9)
plt.grid(True, which="both", alpha=0.4)
plt.show()
```

グラフを読みます。

- **120 度（大きい振れ）**：差は、細かく上下しながらも、全体としては片対数のグラフでほぼ直線に増えていきます。つまり差は **指数関数的に** 育ちます。傾き $\lambda$ は 1.4 /s ほどで、差はおよそ 0.5 秒ごとに2倍になり、10 秒ほどで $10^{-6}$ m から $10^{-1}$ m（10 万倍）まで育ちます。その後、差が 1 m ほどになると、もうそれ以上は開けない（おもりが動ける広さが限られている）ので、横ばいになります
- **10 度（小さい振れ）**：差は $10^{-6}$ m ほどのまま、ほとんど育ちません。小さい振れの二重振り子は、2つの基準振動の足し算で、初めの違いはそのまま（違う振れ幅の揺れとして）残るだけです

このように、初めのわずかな違いが指数関数的に育って、やがて全く違う運動になる性質を、**初期値に対する敏感な依存性** と言い、これが起きる運動を **カオス** と呼びます。傾き $\lambda$ は **リャプノフ指数** と呼ばれる量の目安です（きちんとした定義では、とても長い時間で平均した傾きを使います。ここで読んだのは1組の2本から読んだ、おおよその値です）。

カオスは「振り子の種類」ではなく「運動の状態」で決まることにも注意してください。同じ二重振り子でも、振れが小さければカオスにならず、エネルギーが大きく、下のおもりが大きく暴れる運動でカオスになります。

### 決まっているのに予言できない

ここで、言い方に気をつけて整理します。

- 二重振り子の運動は、**決まっています**。方程式に偶然やさいころの要素は無く、初めの角度と角速度が **完全に** 同じなら、その後の運動も完全に同じです。上のコードを何度動かしても、同じ線が出てきます
- それなのに、長い時間の先は **予言できません**。初めの状態は、測ってもいつもいくらかの誤差を含みます。その誤差が指数関数的に育つからです

予言できる時間がどう決まるかを、数で見ます。初めの誤差を $d_0$、「この位までずれたらもう当たっていない」という許容の大きさを $d_\text{max}$ とすると、$d_0e^{\lambda t} = d_\text{max}$ から、予言できる時間は

$$
t_\text{予言} \approx \frac{1}{\lambda}\ln\frac{d_\text{max}}{d_0}
$$

です。$d_0$ が対数（$\ln$）の中に入っていることが大事です。初めの測り方を 1000 倍正確にしても、予言できる時間は $\ln 1000/\lambda \approx 6.9/\lambda$ だけしか延びません。

```python
d_max = 0.1     # 10 cm ずれたら「もう当たっていない」とする [m]
for d0 in [1e-3, 1e-6, 1e-9, 1e-12]:
    print(f"初めの誤差 {d0:.0e} m：予言できる時間 ≈ {np.log(d_max / d0) / lam:5.1f} s")
```

初めの誤差を 1 mm から 1 ピコメートル（原子の大きさの 100 分の1 ほど）まで、10 億倍も小さくしても、予言できる時間は 15 秒ほどしか延びません。これが「決まっているのに予言できない」の中身です。「決まっていない」のでも「でたらめ」なのでもなく、**誤差の育ち方が速すぎて、どれだけ精度を上げても少し先までしか見通せない** のです。

### やってみよう

`separation(120)` の行の `120` を `90` や `60` に変えて（`d120` の名前のままでかまいません）、片対数のグラフと傾きを見ましょう。60 度では差が育つでしょうか。差が 30 秒の間に $10^{-1}$ m に届かないときは、傾きは出ず、グラフだけが描かれます（グラフの凡例の「120 度」は、書き換えた角度に読み替えてください）。確かめたら `120` に戻し、このセルをもう一度動かしておきましょう（ここで求めた `lam` を後のセルでも使うためです）。

## 数値の誤差もカオスで育つ

数値で解くときの誤差も、初めの違いと同じように育つはずです。第5回では「`rtol` を変えても答えが変わらなくなったら信じてよい」と確かめました。二重振り子の 120 度で、`rtol` を 3 通りに変えて 30 秒解いてみます。

```python
t_end = 30
t_eval = np.linspace(0, t_end, 6001)
s0 = [th0, th0, 0.0, 0.0]
plt.figure(figsize=(9, 4))
for rtol in [1e-6, 1e-9, 1e-12]:
    sol = solve_ivp(rhs_dp, [0, t_end], s0, t_eval=t_eval, rtol=rtol, atol=rtol * 1e-3)
    xb_, yb_ = bob2_xy(sol)
    E = energies(sol)
    plt.plot(sol.t, xb_, lw=1, label=f"rtol = {rtol:.0e}")
    print(f"rtol = {rtol:.0e}：エネルギーの相対的なずれの最大 = {np.max(np.abs(E / E[0] - 1)):.1e}、"
          f"30 秒後の x2 = {xb_[-1]:+.3f} m")
plt.xlabel("時間 t [s]")
plt.ylabel("下のおもりの横の位置 x2 [m]")
plt.title("同じ初めの状態を、精度 rtol を変えて解く（2つとも 120 度）")
plt.legend(loc="lower left")
plt.grid(True)
plt.show()
```

初めのうちは3本が重なっていますが、`rtol = 1e-6` は 9〜10 秒ごろからほかの2本と離れ、`1e-9` と `1e-12` も 13 秒ごろから互いに離れ、30 秒後の位置はばらばらです。**長い時間の答えは、精度を変えると変わってしまいます**。各段階の小さな数値の誤差が、初めの違いと同じように指数関数的に育つからです。精度を 1000 倍上げても、合っている時間は数秒しか延びません。

それでも、エネルギーはどれもよく保存しています（`rtol` を小さくするほど、ずれも小さい）。つまり、

- 計算そのもの（方程式や解き方）は正しく、エネルギーの保存という物理の決まりも守っている
- それでも、1本の道を長い時間正確に追うことはできない

の両方が同時に成り立っています。エネルギーが保存していることは、計算に大きな誤りが無いことの手がかりにはなりますが、カオスの運動の長い時間の道が正しいことの証明にはなりません。長い時間について意味を持ちやすいのは、1本の道そのものではなく、エネルギーのような保存する量や、「どのあたりをどれくらいの割合で動き回るか」のような、たくさんの道をならした性質のほうです（ならした性質は精度を変えてもあまり変わらないことが多い、と考えられています。ただし、いつでもそうだと保証されているわけではありません）。カオスの運動を、1本の道を追うのとは別の見方（位置と運動量を軸にした平面の上で、ときどき点を打って眺めるやり方）で見ることは、第9回「位置と運動量の平面で運動を見る（位相空間）」で扱います。

### やってみよう

`separation` には `rtol` も渡せます。`separation(120, rtol=1e-8)` と `separation(120, rtol=1e-12)` で片対数のグラフの傾きを読み比べましょう。1本1本の道は精度で変わるのに、2本の差が開く速さ（傾き）は、ほぼ同じになるでしょうか。（ヒント：傾きを読むセルの `separation(120)` を書き換えます。確かめたら元に戻し、そのセルをもう一度動かしておきましょう。後のセルで `lam` を使うためです）

## 動かして見る

2本の二重振り子（120 度と、上だけ $10^{-6}$ rad 大きくしたもの）を、重ねて動かします。上で解いた `sol_a` と `sol_b` から、6 秒から 16 秒までを 0.1 秒ごとに描きます（ここで離れていく様子が見えます）。

```python
frames = np.arange(1200, 3201, 20)          # t_eval の番号（6 秒から 16 秒まで、0.1 秒ごと）
fig, ax = plt.subplots(figsize=(4.5, 4.5), dpi=72)   # dpi を下げて軽くする
ax.set_xlim(-2.2, 2.2)
ax.set_ylim(-2.2, 2.2)
ax.set_aspect("equal")
ax.set_xlabel("横 x [m]")
ax.set_ylabel("高さ y [m]")
ax.grid(True)
line_a, = ax.plot([], [], "o-", color="C0", lw=2, label="120 度")
line_b, = ax.plot([], [], "o--", color="C1", lw=2, label="上だけ $10^{-6}$ rad 大きく")
title = ax.set_title("")
ax.legend(loc="upper right", fontsize=8)

def update(k):
    i = frames[k]
    for line, sol in [(line_a, sol_a), (line_b, sol_b)]:
        a1, a2 = sol.y[0, i], sol.y[1, i]
        xs = [0, ell * np.sin(a1), ell * np.sin(a1) + ell * np.sin(a2)]
        ys = [0, -ell * np.cos(a1), -ell * np.cos(a1) - ell * np.cos(a2)]
        line.set_data(xs, ys)
    title.set_text(f"t = {sol_a.t[i]:.1f} s")
    return line_a, line_b, title

anim = animation.FuncAnimation(fig, update, frames=len(frames), interval=100)
plt.close(fig)                 # 動かない図が下にもう1枚出ないようにする
HTML(anim.to_jshtml())
```

再生すると、初めは青と橙の振り子が1本に重なって見えますが、途中から下のおもりが少しずつずれ、やがて片方が回っているのに片方は戻る、というように別々に動き出します。

## 実例：天気予報はなぜ2週間先まで当てられないか

カオスの考えは、天気予報の話から広く知られるようになりました。

アメリカの気象学者ローレンツ（Edward N. Lorenz）は、大気の流れ（下から温められた空気の対流）をうんと簡単にした3つの変数の方程式を計算機で解き、1963年の論文「Deterministic Nonperiodic Flow（決定論的な非周期の流れ）」（Journal of the Atmospheric Sciences 誌、20巻、130–141 ページ）で、偶然の要素の無い方程式なのに、解がいつまでも繰り返さず、初めのわずかな違いが育って予言できなくなることを示し、とても長い先の天気予報ができるかどうかを論じました。さらにさかのぼると、フランスの数学者ポアンカレ（Henri Poincaré）は、3つの天体が引き合う運動（三体問題）の研究で、この種の複雑な運動に気づいていたことで知られています。そのポアンカレが、1908年の本『科学と方法』で「初めの条件の小さな違いが、最後の現象に非常に大きな違いを生むことがある。そうなると予言はできなくなる」という意味のことを書いています。

本物の大気は、二重振り子よりはるかに複雑ですが、同じように、小さな違いが育つ性質を持っています。天気予報は、今の大気の状態（気温・風・湿り気など）を観測し、方程式を数値で解いて先を計算します。観測にはいつも誤差があり、観測点の無い所もあるので、その誤差が育って、先になるほど予報は当たりにくくなります。中緯度（日本のあたり）の日々の天気を細かく当てられる日数には、方程式や観測をどれだけよくしても越えられない限りがあるらしい、という研究があります。その研究（Zhang ほか、2019年、Journal of the Atmospheric Sciences 誌 76巻）では、今の予報で当たると言える先はおよそ10日で、初めの状態の誤差を10分の1にできても、延びるのは最大で5日ほどと見積もっています。合わせて「2週間ほど」が限りの目安としてよく紹介されますが、どこまでが限りかは今も研究されていて、決着した数ではありません。

そのため、天気予報では、初めの状態を少しずつ変えたたくさんの計算を並べて、どれくらい答えがばらつくかを見る、という方法（**アンサンブル予報**）も使われています。ばらつきが小さい日は予報に自信があり、大きい日は自信が無い、と分かります。下の計算は、二重振り子で同じことをするものです。初めの角度を $10^{-6}$ rad の幅でばらつかせた 20 本を並べます。

```python
rng = np.random.default_rng(0)                        # 乱数を固定する
t_end = 20
t_eval = np.linspace(0, t_end, 2001)
plt.figure(figsize=(9, 4))
for k in range(20):
    d1, d2 = rng.normal(0, 1e-6, size=2)              # 初めの角度の誤差 [rad]
    sol = solve_ivp(rhs_dp, [0, t_end], [th0 + d1, th0 + d2, 0.0, 0.0], t_eval=t_eval, rtol=1e-10, atol=1e-13)
    xb_, _ = bob2_xy(sol)
    plt.plot(sol.t, xb_, lw=0.7, color="C0", alpha=0.6)
plt.xlabel("時間 t [s]")
plt.ylabel("下のおもりの横の位置 x2 [m]")
plt.title("二重振り子の「アンサンブル予報」：初めを $10^{-6}$ rad の幅でばらつかせた 20 本")
plt.grid(True)
plt.show()
```

9 秒くらいまでは 20 本が1本に重なっていて、この間の「予報」は確かです。その後、線はほどけて広がり、11 秒ごろには、下のおもりが右にいるか左にいるかさえ言えなくなります。それでも、どの線も $-2$ m から $2$ m の間（ひも2本の長さで届く範囲）にいることは確かに言えます。

## 例題

### 例題1

「差を片対数のグラフで見る」の節の関数 `separation` を使い、初めの違い `delta` を変えます。上の傾きを読むセルは書き換えずに、下の空のセルで `tt_, d_ = separation(120, delta=1e-9)` のように、`delta=1e-9`、`1e-6`、`1e-3` の3通りの差を計算して片対数のグラフに描き、差が $10^{-1}$ m に届く時刻を読みましょう（変数の名前を `tt`・`d120`・`lam` と違うものにしておくと、後のセルに影響しません）。初めの違いを 1000 倍変えると、届く時刻は何秒くらい変わりますか。本文で読んだ傾き `lam` を使って、$\ln 1000/\lambda$ と比べましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。差が d0 e^(λt) で育つとき、d0 を 1000 分の1 にすると、ある大きさに届く時刻はどれだけ遅れますか。対数を使って考えたいです。」

### 例題2

`np.argmax(d > 0.1)` を使うと、配列 `d` が初めて 0.1 を超える番号が分かります。これを使って、2つとも 30, 60, 90, 120, 150 度から放したとき（初めの違いは $10^{-6}$ rad）に、2本の下のおもりの距離が 0.1 m を超える時刻を表にしましょう。30 秒の間に超えなかったときは「超えない」と出すようにします（`(d > 0.1).any()` が `False` なら超えていません）。振れが大きいほど、予言できる時間はどうなりますか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。NumPy の配列 d が初めて 0.1 を超える番号を np.argmax(d > 0.1) で求めるとき、一度も超えない場合に気をつけることは何ですか。」

### 例題3

下のひもを短くし、下のおもりを軽くした二重振り子（$m_1 = 0.2$ kg、$m_2 = 0.02$ kg、$\ell_1 = 1.0$ m、$\ell_2 = 0.5$ m）の2つの基準振動の角振動数と振れ幅の比を、「固有値で振動数を出す」の節の `M_mat` と `K_mat` に数を入れて `eigh` で求めましょう。下のおもりがとても軽いときの答えを、長さ 1.0 m と 0.5 m のふつうの振り子の角振動数 $\sqrt{g/\ell}$ と比べ、なぜ近いのかを考えましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。二重振り子で下のおもりがとても軽いと、上の振り子の揺れ方は下のおもりの影響を受けにくくなりますか。下の振り子はどう揺れますか。」

### 例題4

2つとも 120 度から放した二重振り子と、上だけ $10^{-6}$ rad 大きくして放した二重振り子で、30 秒の間に **下のひもが真上を越えた回数**（$\theta_2$ が $\pi$ の奇数倍を越えた回数。向きは問わない）を数え、比べましょう。$\theta_2$ が $\pi$ を越えるたびに、`np.floor((θ2 + π) / (2π))` の値が1つ変わることを使います。この結果は、「回るか戻るか」のような、ことばで言えるような大まかな予言でさえ、長い先にはできなくなることを示しているでしょうか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。角度の配列 th2 から、π の奇数倍を越えた回数を数えたいです。np.floor((th2 + np.pi) / (2 * np.pi)) の隣どうしの差を使うと、どう数えられますか。」

## この回のポイント

- 二重振り子も、位置を2行書いて $T$ と $V$ を作れば、SymPy がラグランジュの方程式を出してくれる。力で解くと出てくる2本のひもの張力は、一度も出てこない
- 小さい振れでは、方程式が $M\ddot{\theta} = -K\theta$ の形になり、2つの基準振動（同相 $\omega^2 = (2-\sqrt{2})g/\ell$、逆相 $\omega^2 = (2+\sqrt{2})g/\ell$。同じおもり・同じ長さのとき）が $M^{-1}K$ の固有値から出る。どんな小さい揺れも、この2つの足し算
- 大きい振れではカオスになり、初めのわずかな違いも、数値の誤差も、指数関数的に育つ。運動は方程式で決まっているのに、予言できる時間は $\frac{1}{\lambda}\ln(d_\text{max}/d_0)$ ほどに限られ、精度を上げてもゆっくりとしか延びない。エネルギーの保存は、そのときも成り立っている

## 解答

### 例題1の解答

```python
for dl in [1e-9, 1e-6, 1e-3]:
    tt_, d_ = separation(120, delta=dl)
    i = np.argmax(d_ > 0.1)
    print(f"初めの違い {dl:.0e} rad：0.1 m を超える時刻 = {tt_[i]:.2f} s")
print(f"ln(1000)/λ = {np.log(1000) / lam:.2f} s（λ = {lam:.2f} /s）")

plt.figure(figsize=(9, 4))
for dl in [1e-9, 1e-6, 1e-3]:
    tt_, d_ = separation(120, delta=dl)
    plt.semilogy(tt_, d_, label=f"初めの違い {dl:.0e} rad")
plt.axhline(0.1, color="gray", ls=":")
plt.xlabel("時間 t [s]")
plt.ylabel("2本の下のおもりの距離 d [m]")
plt.legend()
plt.grid(True, which="both", alpha=0.4)
plt.show()
```

片対数のグラフでは、初めの違いを 1000 倍変えると、線はほぼそのまま上下に平行にずれます（$\ln d = \ln d_0 + \lambda t$ の $\ln d_0$ が変わるだけ）。0.1 m に届く時刻は、1000 倍ごとにおよそ 4〜5 秒ずつ変わり、$\ln 1000/\lambda \approx 4.9$ s と同じくらいです。ただし、差は細かく上下しながら育つので、ぴったり同じにはなりません。初めの違いを 100 万倍（$10^{-3}$ から $10^{-9}$）小さくしても、予言できる時間は 9 秒ほどしか延びないことが、ここでも分かります。

### 例題2の解答

```python
for deg in [30, 60, 90, 120, 150]:
    tt_, d_ = separation(deg)
    if (d_ > 0.1).any():
        print(f"{deg:>3} 度：0.1 m を超える時刻 = {tt_[np.argmax(d_ > 0.1)]:.2f} s")
    else:
        print(f"{deg:>3} 度：30 秒の間に 0.1 m を超えない（最大 {d_.max():.1e} m）")
```

30 度と 60 度では、30 秒の間に差は 0.1 m に届きません（差はゆっくりとしか育ちません）。90 度より大きく振ると、差は十数秒以内に 0.1 m を超え、振れが大きいほど早く超える傾向があります。エネルギーが大きく、下のおもりが大きく暴れる運動ほど、予言できる時間は短くなります。なお、どの角度からカオスになるかは、角度の選び方（2つを同じにするか、など）にもよって、ある角度できっぱり分かれるものではありません。

### 例題3の解答

```python
vals3 = {m1_s: 0.2, m2_s: 0.02, l1_s: 1.0, l2_s: 0.5, g_s: g}
M3 = np.array(M_mat.subs(vals3), dtype=float)
K3 = np.array(K_mat.subs(vals3), dtype=float)
lams3, vecs3 = eigh(K3, M3)
for lam3, v in zip(lams3, vecs3.T):
    print(f"ω = {np.sqrt(lam3):.3f} rad/s、振れ幅の比 A2/A1 = {v[1] / v[0]:+.3f}")
print(f"ふつうの振り子：ℓ = 1.0 m で {np.sqrt(g / 1.0):.3f} rad/s、ℓ = 0.5 m で {np.sqrt(g / 0.5):.3f} rad/s")
```

2つの角振動数は約 3.0 rad/s と約 4.8 rad/s で、長さ 1.0 m の振り子（約 3.13 rad/s）より4 % ほど小さく、長さ 0.5 m の振り子（約 4.43 rad/s）より9 % ほど大きい、近い値になります。下のおもりが軽いと、下のおもりが上のおもりを引く力が小さいので、上の振り子はほぼふつうの長さ 1.0 m の振り子として揺れます。遅いほうの基準振動はこれで、下のおもりは上のおもりに引きずられて、同じ向きに大きめに振れます。速いほうの基準振動は、下の振り子がほぼ長さ 0.5 m の振り子として揺れ、上のおもりはほとんど動かない（振れ幅の比 $A_2/A_1$ の大きさがとても大きい）揺れ方です。$m_2$ をさらに小さくすると、2つの角振動数はそれぞれ $\sqrt{g/1.0}$ と $\sqrt{g/0.5}$ にもっと近づきます（`m2_s: 0.002` にすると約 3.12 rad/s と約 4.47 rad/s になります）。

### 例題4の解答

```python
def count_flips(th2):
    """θ2 が π の奇数倍を越えた回数（下のひもが真上を越えた回数）"""
    k = np.floor((th2 + np.pi) / (2 * np.pi))
    return int(np.sum(np.abs(np.diff(k))))

t_eval = np.linspace(0, 30, 30001)          # 越える瞬間を見落とさないよう細かく
for d1 in [0.0, 1e-6]:
    sol = solve_ivp(rhs_dp, [0, 30], [th0 + d1, th0, 0.0, 0.0], t_eval=t_eval, rtol=1e-10, atol=1e-13)
    k = np.floor((sol.y[1] + np.pi) / (2 * np.pi))
    first = sol.t[np.argmax(np.diff(k) != 0)] if count_flips(sol.y[1]) > 0 else None
    print(f"上の初めの違い {d1:.0e} rad：下のひもが真上を越えた回数 = {count_flips(sol.y[1])}、最初に越えた時刻 = {first}")
```

最初の何回かの「越える・越えない」は2本で同じですが、30 秒全体では越えた回数が違ってきます（同じになることもありますが、越える時刻はずれます）。差が 1 m ほどに育った後は、片方は真上を越えて回り、もう片方は手前で戻る、ということが起きるからです。つまり、「何 m の所にいるか」のような細かい予言だけでなく、「回るか、戻るか」のような大まかな予言も、長い先にはできなくなります。カオスで予言できなくなるのは、小数点以下の細かい値だけではありません。

次の回：第7回「対称性があると保存する量がある（ネーターの定理）」
