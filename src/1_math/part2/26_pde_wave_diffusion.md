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

# 教材1「物理のための数学」第2部 第26回　場所と時間で変わる量の式（偏微分方程式：波動方程式と拡散方程式）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/1_math/part2/26_pde_wave_diffusion.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

ギターの弦をはじくと、弦の形が時々刻々と変わりながら音が出ます。熱いスープにスプーンを入れておくと、スプーンの先まで少しずつ熱くなります。水に落としたインクの 1 滴は、かき混ぜなくても、ゆっくり広がっていきます。どれも、量（弦のずれ、温度、インクの濃さ）が、**場所と時間の両方**で変わる現象です。第9回「微分方程式とは（変わり方の決まりから先を求める）」では、時間だけで変わる量の式を扱いました。この回では、場所と時間の両方で変わる量の式（**偏微分方程式**）の中で、物理で最も出てくる 2 つ、**波動方程式**と**拡散方程式**を学びます。

**この回でできるようになること**

- 偏微分方程式が「場所と時間の両方で変わる量の、変わり方の決まり」であることを説明でき、弦の小さな振れから波動方程式を導く筋を追える
- 波動方程式の解 $f(x-vt)+g(x+vt)$ と、拡散方程式の解（広がるガウス関数）を SymPy で確かめ、両端を固定した弦の定常波が、第24回「波を正弦波の足し算に分ける（フーリエ級数）」の足し算になることを説明できる
- 波は形を保って進み、拡散はならされていくこと、時間を逆にしたときの違いを、式と数値で説明できる
- 差分法で両方の方程式を数値で解き、安定条件（拡散 $D\,\Delta t/\Delta x^2\le\tfrac12$、波 $v\,\Delta t/\Delta x\le1$）を破ると崩れることと、刻みを変えたときの答えの変わり方を確かめられる

**先に済ませておく回**：第10回「微分方程式をコンピュータで少しずつ解く（オイラー法）」、第14回「変数が2つ以上の関数と偏微分」、第24回「波を正弦波の足し算に分ける（フーリエ級数）」（定常波の節で使います）。第25回「フーリエ変換」は、読んでいなくても進められます

```python
!pip install matplotlib-fontja
```

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib_fontja
import sympy as sp
from matplotlib import animation
from IPython.display import HTML
```

## 場所と時間の両方で変わる量

弦の位置 $x$ での、時刻 $t$ のずれを $u(x,t)$ と書きます。$u$ は $x$ と $t$ の 2 つの変数の関数です（第14回「変数が2つ以上の関数と偏微分」）。ここで、変数を 1 つ止めると、ふつうの関数になります。

- 時刻を止める（$t=t_0$）：$u(x,t_0)$ は、その瞬間の**弦の形**（写真 1 枚）
- 場所を止める（$x=x_0$）：$u(x_0,t)$ は、その 1 点の**時間変化**（弦の 1 点に付けた印の上下の動き）

```python
def u_example(x, t):
    """進む波の例：振幅 1 m、波長 2 m、速さ 1 m/s"""
    return np.sin(2 * np.pi * (x - 1.0 * t) / 2.0)

x = np.linspace(0, 4, 400)
t = np.linspace(0, 4, 400)

fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
for t0 in [0.0, 0.5, 1.0]:
    axes[0].plot(x, u_example(x, t0), label=f"t = {t0} s")
axes[0].set_xlabel("場所 x [m]")
axes[0].set_ylabel("ずれ u [m]")
axes[0].set_title("時刻を止める：形（写真）")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(t, u_example(1.0, t), color="tab:red")
axes[1].set_xlabel("時刻 t [s]")
axes[1].set_ylabel("ずれ u [m]")
axes[1].set_title("場所を止める：x = 1 m の点の動き")
axes[1].grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
```

左の 3 本の線は、同じ形が右へずれていくことを表します。右は、ある 1 点が上下にゆれる様子です。

$u$ を $x$ で偏微分した $\partial u/\partial x$ は「時刻を止めたときの、形の傾き」、$t$ で偏微分した $\partial u/\partial t$ は「場所を止めたときの、その点の上下の速さ」です。2 階の偏微分 $\partial^2u/\partial x^2$ は、形の**曲がり具合**（上に凸か下に凸か）を表します。

**偏微分方程式**とは、$u$ と、その偏微分（$\partial u/\partial t,\ \partial^2u/\partial x^2$ など）の間の関係式です。第9回「微分方程式とは（変わり方の決まりから先を求める）」の式は、時間による微分だけだったので、$u$ の「その後」は、はじめの値（1 階なら 1 つ、2 階なら位置と速さの 2 つの数）から決まりました。偏微分方程式では、**はじめの形**（$t=0$ での $x$ の関数）が必要です（時間の 2 階微分がある波動方程式では、はじめの各点の速さも要ります。区間に端があれば、端での条件も要ります）。それを使って、その後の形が決まります。この回の 2 つの式は、次の形をしています。

$$
\underbrace{\frac{\partial^2u}{\partial t^2}=v^2\frac{\partial^2u}{\partial x^2}}_{\text{波動方程式}},\qquad
\underbrace{\frac{\partial u}{\partial t}=D\frac{\partial^2u}{\partial x^2}}_{\text{拡散方程式}}
$$

違いは、左辺が時間の 2 階微分か 1 階微分かだけです。たったそれだけで、解の様子はまるで違います。順に見ましょう。

### やってみよう

上のコードの波長を $2$ m から $1$ m に、速さを $1$ m/s から $2$ m/s に変えて（`2 * np.pi * (x - 2.0 * t) / 1.0`）、左の図の形が $0.5$ 秒でどれだけ動くか、右の図の 1 点の動きが 1 秒に何回上下するか、数えてみましょう。

## 弦の小さな振れから、波動方程式へ

ピンと張った弦の、小さな振れを考えます。弦の長さ方向に $x$ 軸、横方向のずれを $u(x,t)$ とします。弦の **線密度**（単位長さあたりの質量）を $\rho$ [kg/m]、張力を $T$ [N] とします。

$x$ から $x+\Delta x$ までの短い部分に注目します。この部分に、両側の弦が引く力が働きます。

- 弦が $x$ 軸となす角を $\theta$ とすると、**振れが小さい**ときは $\theta$ も小さく、$\sin\theta\approx\tan\theta=\dfrac{\partial u}{\partial x}$（形の傾き）です。弦は長さ方向（$x$ 方向）には動かないとすると、$x$ 方向の力 $T\cos\theta$ が両端でつりあいます。$\cos\theta\approx1$ なので、$T$ は弦のどこでも同じです。弦の重さ（重力）は張力に比べて小さいとして無視します
- 上向きを正として、力の上下の成分（$T\sin\theta$）を考えます。部分の右端では、右側の弦が $T\,u_x(x+\Delta x,t)$ で引き、左端では、左側の弦が逆向きに引くので $-T\,u_x(x,t)$ です（$u_x=\partial u/\partial x$）。合わせると

$$
T\bigl[u_x(x+\Delta x,t)-u_x(x,t)\bigr]\approx T\,\frac{\partial^2u}{\partial x^2}\,\Delta x
$$

（$\Delta x$ が小さいので、傾きの変化は「傾きの変化率 $\times\ \Delta x$」と近似できます。第6回「近くを直線や放物線で近づける（テイラー展開）」の 1 次近似です）。弦が曲がっているところ（$u_{xx}\neq0$）で、弦は曲がりの内側へ引かれることを表しています。

この部分の質量は $\rho\,\Delta x$、上下の加速度は $\partial^2u/\partial t^2$ なので、運動方程式（質量 × 加速度 = 力）は

$$
\rho\,\Delta x\,\frac{\partial^2u}{\partial t^2}=T\,\frac{\partial^2u}{\partial x^2}\,\Delta x
\quad\Longrightarrow\quad
\frac{\partial^2u}{\partial t^2}=\frac{T}{\rho}\,\frac{\partial^2u}{\partial x^2}
$$

$\Delta x$ は両辺で消えます。$T/\rho=v^2$ とおいたのが波動方程式です。$v=\sqrt{T/\rho}$ の単位が速さになるか、確かめましょう（式を出したら、単位をそろえて確かめる習慣です）。SymPy には単位を扱う機能があります。

```python
from sympy.physics.units import newton, kilogram, meter, second, convert_to

# T/ρ の単位：N ÷ (kg/m)
print("T/ρ の単位：", convert_to(newton / (kilogram / meter), [meter, second]))
```

$\mathrm{m^2/s^2}$ なので、平方根は $\mathrm{m/s}$、速さの単位です。**張力が強い（ピンと張る）ほど、弦が重い（太い）ほど遅い**、という向きも、ふつうの感覚と合います（強く張った弦は速く戻り、重い弦はゆっくり動くはずです）。

この導出は、振れが小さい弦だけで成り立つ近似です（弦が大きく振れると、波動方程式からずれます）。

### やってみよう

$v=\sqrt{T/\rho}$ で、張力 $T$ を 4 倍にすると、波の速さは何倍になるでしょうか。コードで確かめてみましょう（`np.sqrt(4)`）。

## 波動方程式の解：形を保って進む波

波動方程式の解を、1 つ見つけましょう。$f$ を（なめらかな）任意の関数として、

$$
u(x,t)=f(x-vt)
$$

とおきます。$\xi=x-vt$ とおくと、合成関数の微分（連鎖律）で $\partial u/\partial x=f'(\xi)$、$\partial u/\partial t=-v\,f'(\xi)$ です。もう一度微分すると $u_{xx}=f''(\xi)$、$u_{tt}=v^2f''(\xi)$ なので、$u_{tt}=v^2u_{xx}$ を満たします。$f(x+vt)$ も同様に解で、波動方程式は**線形**（解を足しても解になる、第13回「振動の式を解く（2階の線形微分方程式）」）なので、

$$
u(x,t)=f(x-vt)+g(x+vt)
$$

も解です。これを**ダランベールの解**といいます。$f(x-vt)$ は、時刻 $t$ に、形 $f$ が右へ $vt$ だけずれたものです（$x-vt=\text{一定}$ の点は、速さ $v$ で右へ動く）。$g(x+vt)$ は左へ進む波です。形は変わりません。

SymPy で、$f$ と $g$ が**どんな関数でも**解になることを確かめます。

```python
x, t, v = sp.symbols("x t v", positive=True)
f = sp.Function("f")
g = sp.Function("g")

u = f(x - v * t) + g(x + v * t)
residual = sp.diff(u, t, 2) - v**2 * sp.diff(u, x, 2)
print("u_tt - v^2 u_xx =", sp.simplify(residual))
```

$0$ と出れば、成り立っています。

初めの形が $u(x,0)=\varphi(x)$ で、止まっている（$u_t(x,0)=0$）ときは、$f=g=\varphi/2$ になります（$t=0$ の形から $f+g=\varphi$、速さが $0$ であることから $-vf'+vg'=0$、つまり $f'=g'$ となり、$f$ と $g$ を同じ形にとれるからです）。初めの山は、**半分ずつの山に分かれて、左右へ進みます**。その様子を、山の形（ガウス関数）で見ます。

```python
v_val = 1.0    # 波の速さ [m/s]（図で見やすい値）

def bump(s):
    """初めの山（幅 0.5 m）"""
    return np.exp(-s**2 / (2 * 0.5**2))

x_arr = np.linspace(-8, 8, 800)
fig, ax = plt.subplots(figsize=(9, 3.6))
for t0, color in zip([0, 2, 4, 6], ["k", "tab:blue", "tab:orange", "tab:green"]):
    u_t = 0.5 * bump(x_arr - v_val * t0) + 0.5 * bump(x_arr + v_val * t0)
    ax.plot(x_arr, u_t, color=color, label=f"t = {t0} s")
ax.set_xlabel("場所 x [m]")
ax.set_ylabel("ずれ u（任意の単位）")
ax.legend()
ax.grid(True, alpha=0.3)
plt.show()
```

黒い山（$t=0$）が、半分の高さの 2 つの山に分かれ、青・橙・緑と、1 秒あたり $1$ m の速さで左右に離れていきます。分かれた後の形（幅も高さも）は、動いても変わりません。

### やってみよう

`v_val` を $2.0$ に変えると、同じ $t$ でどこまで進むでしょうか。$t=6$ s の山の位置が $\pm12$ m になり、図の範囲（$-8$ から $8$）を出るので、`np.linspace(-8, 8, 800)` も広げてみましょう。

## 両端を固定した弦：定常波とフーリエ級数

ギターの弦は、両端（ナットとブリッジ）が固定されています。弦の長さを $L$ として、$u(0,t)=u(L,t)=0$ という条件（**境界条件**）の下で、波動方程式を解きます。ここで、第24回「波を正弦波の足し算に分ける（フーリエ級数）」の考え方を使います。形と時間を分けて、

$$
u_n(x,t)=\sin\frac{n\pi x}{L}\,\cos\frac{n\pi v\,t}{L}\qquad(n=1,2,3,\dots)
$$

という形を試します。SymPy で、波動方程式と両端の条件を満たすことを確かめましょう。

```python
n, L = sp.symbols("n L", positive=True, integer=True)
x, t, v = sp.symbols("x t v", positive=True)

u_n = sp.sin(n * sp.pi * x / L) * sp.cos(n * sp.pi * v * t / L)
print("波動方程式の残り：", sp.simplify(sp.diff(u_n, t, 2) - v**2 * sp.diff(u_n, x, 2)))
print("x = 0 のとき：", u_n.subs(x, 0))
print("x = L のとき：", sp.simplify(u_n.subs(x, L)))
```

両端で $0$ になるのは、$\sin(n\pi)=0$（$n$ が整数）だからです。これは、弦が $n$ 個の山を持つ**定常波**（節が動かない波）で、時間とともに全体が $\cos(n\pi vt/L)$ で上下にゆれます。振動数は

$$
f_n=\frac{n\,v}{2L}\qquad(n=1,2,3,\dots)
$$

です（$\cos(2\pi f_nt)$ と比べて $2\pi f_n=n\pi v/L$）。$f_1$ が基本の音、$f_2=2f_1,\ f_3=3f_1,\dots$ が**倍音**です。ギターの弦が、ばらばらな高さでなく、整数倍の音を出す理由が、この式にあります（第24回「波を正弦波の足し算に分ける（フーリエ級数）」の楽器の倍音の話と同じです）。

一般の解は、線形なので、これらの足し算になります。はじめに止まっていて、形が $u(x,0)=\varphi(x)$ のときは

$$
u(x,t)=\sum_{n=1}^{\infty}b_n\sin\frac{n\pi x}{L}\cos\frac{n\pi v\,t}{L},\qquad
b_n=\frac{2}{L}\int_0^L\varphi(x)\sin\frac{n\pi x}{L}\,dx
$$

です。$t=0$ では $\cos$ が $1$ になり、右辺は $\varphi$ の**フーリエ正弦級数**（$\sin$ だけの足し算。第24回「波を正弦波の足し算に分ける（フーリエ級数）」）そのものです。つまり、**はじめの形をフーリエ級数に分けて、各成分を自分の振動数でゆらせば、その後の形が全部分かる**、というのがこの解き方です。

弦を、位置 $a\,L$ でつまんで引っぱり、高さ $h$ の三角形にしてから離した場合の係数を、数値積分と、積分を実行して得られる式 $b_n=\dfrac{2h}{a(1-a)\,n^2\pi^2}\sin(n\pi a)$ とで比べます（$h=1$、$L=1$）。

```python
L_val = 1.0       # 弦の長さ [m]
h = 1.0           # はじめの高さ（任意の単位）
a = 0.3           # つまむ位置（L に対する割合）

def pluck_shape(x):
    """位置 a で高さ h の三角形（両端は 0）"""
    return np.where(x < a * L_val, h * x / (a * L_val), h * (L_val - x) / ((1 - a) * L_val))

xs = np.linspace(0, L_val, 20001)
phi = pluck_shape(xs)

def trapz(y, xx):
    return np.sum((y[1:] + y[:-1]) / 2 * np.diff(xx))

n_max = 40
b_num = np.array([2 / L_val * trapz(phi * np.sin(k * np.pi * xs / L_val), xs) for k in range(1, n_max + 1)])
k_arr = np.arange(1, n_max + 1)
b_formula = 2 * h / (a * (1 - a) * k_arr**2 * np.pi**2) * np.sin(k_arr * np.pi * a)

print("数値積分：", b_num[:6].round(5))
print("式      ：", b_formula[:6].round(5))
print("最大の差：", np.abs(b_num - b_formula).max())
```

数値積分と式がよく合っています。$b_n$ は $1/n^2$ で小さくなるので、高い倍音ほど弱くなります。

この足し算で、はじいた後の形を、周期 $2L/v$ の $\tfrac18$ ごとに描きます。

```python
def string_u(x, t, v=1.0, nmax=40):
    """はじいた弦の形：定常波の足し算"""
    k = np.arange(1, nmax + 1)[:, None]
    return np.sum(b_formula[:nmax, None] * np.sin(k * np.pi * x / L_val)
                  * np.cos(k * np.pi * v * t / L_val), axis=0)

v_string = 1.0                         # 図で見やすい値 [m/s]
period = 2 * L_val / v_string          # 基本振動の周期 [s]
x_plot = np.linspace(0, L_val, 400)

fig, ax = plt.subplots(figsize=(9, 3.8))
for j in range(0, 5):
    t0 = j * period / 8
    ax.plot(x_plot, string_u(x_plot, t0, v_string), label=f"t = {j}/8 周期")
ax.set_xlabel("場所 x [m]")
ax.set_ylabel("ずれ u（任意の単位）")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)
plt.show()
```

はじめの三角形が、角ばった形のまま左右に分かれて走り、両端で反射（符号が逆の山になって戻る）しながら、半周期で、はじめの形を上下にも左右にも裏返した形になります（とがった所は $0.3L$ から $0.7L$ へ移ります）。反射は、両端を固定した（$u=0$）ことの結果です。この足し算は、前の節のダランベールの解と同じものを、別の書き方で表したものです。

つまむ位置を変えると、倍音の混ざり方が変わります。真ん中（$a=\tfrac12$）でつまむと、$\sin(n\pi/2)$ が偶数 $n$ で $0$ になり、偶数番目の倍音が消えます。

```python
for aa in [0.5, 0.1]:
    bn = 2 * 1.0 / (aa * (1 - aa) * k_arr[:8]**2 * np.pi**2) * np.sin(k_arr[:8] * np.pi * aa)
    print(f"つまむ位置 {aa}L：|b_n| =", np.abs(bn).round(3))
```

つまむ位置が弦の端に近い（$a=0.1$）と、高い倍音が強く残り、明るい（とがった）音になります。ギターを弾くとき、ブリッジ近くを弾くと音がきらびやかに、指板の真ん中あたりを弾くと丸い音になる、と言われるのは、この性質の現れです。

### やってみよう

`a = 0.3` を `a = 0.5` に変えて、「はじいた後の形」の図を描き直してみましょう（`b_formula` も `a` に合わせて作り直されます）。形はどう変わるでしょうか。偶数番目の倍音がないので、半周期後の形が、はじめの形と上下逆で同じ形になります。

## 拡散方程式：熱やインクの広がり

次に、熱の伝わり方を考えます。細い金属の棒の、位置 $x$、時刻 $t$ での温度を $\theta(x,t)$ とします。（弦の張力 $T$ と区別するため、温度は $\theta$ と書きます。）

2 つのことを使います。

1. **熱は、温度の高いほうから低いほうへ流れ、流れの大きさは温度の傾きに比例する**（フーリエの法則）。熱の流れ（単位面積・単位時間あたりの熱量）を $J$ [W/m²] と書くと、$J=-k\,\partial\theta/\partial x$。$k$ [W/(m·K)] は熱伝導率で、金属ほど大きい量です
2. **熱は消えない**。短い部分 $\Delta x$ の熱量は、入ってくる熱と出ていく熱の差だけ変わります。温度を $\theta$、密度を $\rho$、比熱を $c$ とすると、熱量は $\rho c\,\theta\,\Delta x$（断面積あたり）なので

$$
\rho c\,\frac{\partial\theta}{\partial t}\Delta x=J(x)-J(x+\Delta x)\approx-\frac{\partial J}{\partial x}\Delta x
$$

1 を 2 に入れると $\rho c\,\theta_t=k\,\theta_{xx}$、つまり

$$
\frac{\partial\theta}{\partial t}=\alpha\,\frac{\partial^2\theta}{\partial x^2},\qquad\alpha=\frac{k}{\rho c}\quad[\mathrm{m^2/s}]
$$

です。$\alpha$ を**熱拡散率**といいます。インクの濃さ $u$ も同じ形で、$J=-D\,\partial u/\partial x$（濃いほうから薄いほうへ、傾きに比例して流れる、フィックの法則）と、インクの量が保存されること（インクは消えない）から、$\partial u/\partial t=D\,\partial^2u/\partial x^2$ になります。$D$ [m²/s] は**拡散係数**です。以下、まとめて $D$ と書きます。

式の意味を、ことばで言います。$u_{xx}$ は形の曲がりで、**谷（下に凸、$u_{xx}>0$）では $u_t>0$ で増え、山（上に凸、$u_{xx}<0$）では $u_t<0$ で減ります**。出っ張りが削られて、へこみが埋まる。形が**ならされる**方向に、変わるのです。弦（波動方程式）では、曲がりが**加速度**を決めましたが、拡散では曲がりが**変化の速さ**を決めます。

## 拡散方程式の解：広がるガウス関数

最初に、ある 1 点に全部のインクを落としたとします。その後の濃さは、

$$
u(x,t)=\frac{1}{\sqrt{4\pi Dt}}\exp\!\Bigl(-\frac{x^2}{4Dt}\Bigr)\qquad(t>0)
$$

です。釣り鐘の形のガウス関数（第25回「フーリエ変換」にも出てきます）で、幅が時間とともに変わっていきます。$x$ について全体を積分すると、$1$（インクの総量）で、$t$ によりません。SymPy で、これが拡散方程式の解であることと、総量が保たれることを確かめます。

```python
x, t, D = sp.symbols("x t D", positive=True)
u = sp.exp(-x**2 / (4 * D * t)) / sp.sqrt(4 * sp.pi * D * t)

print("u_t - D u_xx =", sp.simplify(sp.diff(u, t) - D * sp.diff(u, x, 2)))
print("総量 ∫u dx   =", sp.integrate(u, (x, -sp.oo, sp.oo)))
```

標準偏差（広がりの目安）は、ガウス関数 $\exp(-x^2/2\sigma^2)$ と比べて

$$
\sigma=\sqrt{2Dt}
$$

です。**広がりの幅は $\sqrt{t}$ に比例**します。時間が 4 倍になっても、幅は 2 倍にしかなりません（時間に比例して進む波と大きく違う点です）。$\sigma^2=2Dt$ なので、「$\sigma^2$ が時間に比例する」と言ってもかまいません。グラフで確かめます。

```python
D_val = 1.0   # 見やすい値（単位は m^2/s と読む）
x_arr = np.linspace(-8, 8, 800)

def gauss_diff(x, t, D=D_val):
    return np.exp(-x**2 / (4 * D * t)) / np.sqrt(4 * np.pi * D * t)

fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
times = np.array([0.1, 0.4, 1.6, 6.4])
for t0 in times:
    axes[0].plot(x_arr, gauss_diff(x_arr, t0), label=f"t = {t0} s")
axes[0].set_xlabel("場所 x [m]")
axes[0].set_ylabel("濃さ u [1/m]")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# 数値の u から標準偏差を求めて、√(2Dt) と比べる
# （裾まで入るように、図より広い範囲 -40 m から 40 m で足し合わせる）
x_wide = np.linspace(-40, 40, 4001)
t_all = np.linspace(0.05, 10, 60)
sigma_num = []
for t0 in t_all:
    w = gauss_diff(x_wide, t0)
    w = w / np.sum(w)                         # 重み（合計 1）
    sigma_num.append(np.sqrt(np.sum(w * x_wide**2)))
axes[1].plot(t_all, sigma_num, "o", ms=4, label="数値から求めた幅 σ")
axes[1].plot(t_all, np.sqrt(2 * D_val * t_all), "r-", label=r"$\sqrt{2Dt}$")
axes[1].set_xlabel("時刻 t [s]")
axes[1].set_ylabel("幅 σ [m]")
axes[1].legend()
axes[1].grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
```

左：時間が 4 倍（$0.1\to0.4\to1.6\to6.4$）になるたびに、幅は 2 倍で、高さは半分になります（総量は一定）。右：幅は $\sqrt{2Dt}$ に乗っています。

### やってみよう

$D$ を $4$ 倍（`D_val = 4.0`）にして、同じグラフを描いてみましょう。同じ幅になる時刻は、$D=1$ のときと比べて、何分の 1 になるでしょうか（$\sigma=\sqrt{2Dt}$ から予想してみましょう）。

## 2つの違い：形を保つ波、ならされる拡散

ここまでの 2 つを、同じ初めの形（山）から始めて比べると、違いがはっきりします。両端を固定した長さ $L$ の区間で、「両端を固定した弦：定常波とフーリエ級数」の節と同じように、はじめの形を $\sin(n\pi x/L)$ の足し算に分けると、時間変化の違いは成分ごとに 1 行で書けます。

- 波動方程式：$\sin\dfrac{n\pi x}{L}\cos(\omega_nt)$、$\omega_n=\dfrac{n\pi v}{L}$ ── **ゆれつづける**（大きさは減らない）
- 拡散方程式：$\sin\dfrac{n\pi x}{L}\,e^{-\lambda_nt}$、$\lambda_n=D\Bigl(\dfrac{n\pi}{L}\Bigr)^2$ ── **減っていく**（$n$ が大きい成分ほど、$n^2$ に比例して速く）

拡散の成分は、SymPy で確かめられます。

```python
x, t, D, L = sp.symbols("x t D L", positive=True)
n = sp.symbols("n", positive=True, integer=True)
mode = sp.sin(n * sp.pi * x / L) * sp.exp(-D * (n * sp.pi / L) ** 2 * t)
print("u_t - D u_xx =", sp.simplify(sp.diff(mode, t) - D * sp.diff(mode, x, 2)))
```

ここから、2 つの方程式の大きな違いが分かります。

- **拡散では、細かい凹凸（$n$ が大きい成分）が先に消える**。つまり、ならされていく。最後は、一番ゆっくり減る $n=1$ の成分だけが残り、やがてそれも消える（両端を $0$ に固定した場合）
- **波では、どの成分も減らず、形を保って進む**（エネルギーが散らばらず、そのまま伝わる）

さらに、**時間を逆にしたとき**が違います。時刻の符号を変える（$t\to-t$）と、波動方程式は $u_{tt}$（時間について 2 回微分）なので、形が変わりません。**映像を逆再生しても、やはり波動方程式を満たす波**になります（弦の振動を逆再生しても、不自然に見えない）。拡散方程式は $u_t$ なので、符号が逆になり、別の式になります。成分で言えば、$\cos(\omega_nt)$ は $t\to-t$ で変わらず、$e^{-\lambda_nt}$ は $e^{+\lambda_nt}$ になり、**細かい成分ほど急に大きくなります**。数値で確かめましょう。ある時刻 $t=0.5$ s の成分の値に、$10^{-6}$ の小さな誤差（測定の誤差と思ってください）が付いていたとして、そこから時間をさかのぼってはじめの値を求めます。

```python
L_val, v_val, D_val = 1.0, 1.0, 0.05    # 見やすい値（単位は m, m/s, m^2/s）
modes = np.arange(1, 9)
b_true = b_formula[:8]                  # はじめの成分（つまんだ弦の三角形）
t_back = 0.5                            # さかのぼる時間 [s]

lam = D_val * (modes * np.pi / L_val) ** 2        # 拡散の減り方
omega = modes * np.pi * v_val / L_val             # 波の角振動数

rng = np.random.default_rng(0)
noise = 1e-6 * rng.normal(size=8)

# 拡散：t_back 後の成分に誤差が付き、逆にさかのぼる
b_diff_later = b_true * np.exp(-lam * t_back) + noise
b_diff_back = b_diff_later * np.exp(+lam * t_back)

# 波：成分は (位置の成分 a, 速さの成分 q = 速さ/ω) の組で、時間とともに回転するだけ（大きさは変わらない）
a_later = b_true * np.cos(omega * t_back) + noise
q_later = -b_true * np.sin(omega * t_back) + noise
a_back = a_later * np.cos(omega * t_back) - q_later * np.sin(omega * t_back)   # 逆向きに回す

print("成分 n          ：", modes)
print("拡散の増幅率 e^(λ t)：", np.exp(lam * t_back).round(1))
print("拡散：戻した値の誤差 |Δb|：", np.abs(b_diff_back - b_true).round(4))
print("波　：戻した値の誤差 |Δb|：", np.abs(a_back - b_true).round(7))
```

拡散では、小さな誤差 $10^{-6}$ が、$n=8$ で $\mathrm{e}^{\lambda t}\approx7\times10^{6}$ 倍に増幅されて約 $7$ になり、元の値（$b_8\approx0.014$）どころか、いちばん大きい $b_1\approx0.78$ さえはるかに超えてしまいます。ならされて消えた細かい情報を、後から取り戻そうとすると、誤差が爆発するのです。ここで言いたいのは、**拡散は元に戻せない（不可逆）、波は戻せる（可逆）**ことです。（波では、成分が回転するだけで大きさが変わらないので、戻しても誤差は $10^{-6}$ 程度のままです。）

熱いお湯と冷たい水を混ぜると、ぬるま湯になり、ぬるま湯が自然にお湯と水に分かれることはありません。拡散が、時間の向きを決めています（熱力学の第2法則につながる話です）。

## 数値で解く：差分で偏微分を近似する

多くの偏微分方程式は、式では解けません。そこで、第10回「微分方程式をコンピュータで少しずつ解く（オイラー法）」のように、コンピュータで少しずつ解きます。場所を間隔 $\Delta x$、時間を刻み $\Delta t$ で区切って、$u_i^n=u(i\,\Delta x,\ n\,\Delta t)$ とします。

偏微分を、差の形で近似します。$u$ を $x$ のまわりでテイラー展開した式（第6回「近くを直線や放物線で近づける（テイラー展開）」）

$$
u(x\pm\Delta x)=u\pm u_x\Delta x+\tfrac12u_{xx}\Delta x^2\pm\dots
$$

の 2 つを足すと、$u_{xx}$ の近似が出ます。

$$
\frac{\partial^2u}{\partial x^2}\approx\frac{u_{i+1}-2u_i+u_{i-1}}{\Delta x^2}
$$

（右辺の形は、形の曲がりを「左右の平均と真ん中の差」で測るものです）。時間の微分も同じく、1 階は $\dfrac{u^{n+1}-u^n}{\Delta t}$、2 階は $\dfrac{u^{n+1}-2u^n+u^{n-1}}{\Delta t^2}$ と近似します。

- 拡散（陽解法）：$\dfrac{u_i^{n+1}-u_i^n}{\Delta t}=D\dfrac{u_{i+1}^n-2u_i^n+u_{i-1}^n}{\Delta x^2}$ より

$$
u_i^{n+1}=u_i^n+r\bigl(u_{i+1}^n-2u_i^n+u_{i-1}^n\bigr),\qquad r=\frac{D\,\Delta t}{\Delta x^2}
$$

- 波：同様に

$$
u_i^{n+1}=2u_i^n-u_i^{n-1}+c^2\bigl(u_{i+1}^n-2u_i^n+u_{i-1}^n\bigr),\qquad c=\frac{v\,\Delta t}{\Delta x}
$$

どちらも、「次の形」が、すでに分かっている値（その点と左右の隣の今の値。波では、その点の 1 つ前の値も）だけで書けます（このような解き方を**陽解法**といいます）。オイラー法と同じ作りで、簡単に書けます。$r$ と $c$ は、無次元の数（単位のない数）です（$D\,\Delta t/\Delta x^2$ は $\mathrm{(m^2/s)\cdot s/m^2}$、$v\,\Delta t/\Delta x$ は $\mathrm{(m/s)\cdot s/m}$）。

## 拡散を解く：安定条件を破ると崩れる

まず、広がるガウス関数（厳密な解がある）で、差分法の精度を見ます。初めは $t_0=0.05$ s のガウス関数、$D=1$ m²/s（見やすい値）、$\Delta x=0.05$ m で、$r=0.4$ にとります。

```python
def diffuse(u0, D, dx, r, t_end, boundary=0.0):
    """拡散の陽解法。r = D dt / dx^2。両端は boundary で固定。戻り値は (u, 実際の時間)"""
    dt = r * dx**2 / D
    steps = int(round(t_end / dt))
    u = u0.copy()
    for _ in range(steps):
        u[1:-1] = u[1:-1] + r * (u[2:] - 2 * u[1:-1] + u[:-2])
        u[0] = u[-1] = boundary
    return u, steps * dt

D_val = 1.0
dx = 0.05
x_grid = np.arange(-10, 10 + dx / 2, dx)
t0 = 0.05
u0 = gauss_diff(x_grid, t0, D_val)

u_end, dt_total = diffuse(u0, D_val, dx, r=0.4, t_end=0.5)
exact = gauss_diff(x_grid, t0 + dt_total, D_val)
print(f"r = 0.4：{dt_total:.2f} s 後の最大の差 = {np.abs(u_end - exact).max():.2e}（山の高さは {exact.max():.3f}）")
```

差は山の高さの 0.04 % ほどで、厳密な解とほとんど重なります。

では、$r$ を $0.5$ より大きくするとどうなるでしょうか。ガウス関数はなめらかなので、崩れが見えにくくなります。そこで、**角のある初めの形**（高さ 1、幅 1 m の箱）で、$r=0.4,\ 0.5,\ 0.6$ を、同じ 20 ステップ進めて比べます。

```python
dx = 0.1
x_box = np.arange(-5, 5 + dx / 2, dx)
box = np.where(np.abs(x_box) < 0.5, 1.0, 0.0)

fig, axes = plt.subplots(1, 3, figsize=(13, 3.4), sharey=True)
for ax, r in zip(axes, [0.4, 0.5, 0.6]):
    dt = r * dx**2 / D_val
    u, _ = diffuse(box, D_val, dx, r, t_end=20 * dt)       # 20 ステップ
    ax.plot(x_box, box, "k--", lw=1, label="初め")
    ax.plot(x_box, u, "o-", ms=3, color="tab:red", label="20 ステップ後")
    ax.set_title(f"r = {r}（最大 |u| = {np.abs(u).max():.3g}）")
    ax.set_xlabel("場所 x [m]")
    ax.set_ylim(-0.5, 1.3)
    ax.grid(True, alpha=0.3)
axes[0].set_ylabel("u（任意の単位）")
axes[0].legend(fontsize=8)
plt.tight_layout()
plt.show()
```

$r=0.4$ と $0.5$ は、箱の角がなだらかになっていきます（$r=0.5$ ではジグザグが残る）。$r=0.6$ では、**ジグザグが成長して**、値が負になったり、$1$ を超えたりします（濃さが負になるのは、物理的にあり得ません）。ステップを増やすと、この振れは際限なく大きくなります。

理由は、式を見るとわかります。

$$
u_i^{n+1}=r\,u_{i+1}^n+(1-2r)\,u_i^n+r\,u_{i-1}^n
$$

$r\le\tfrac12$ なら、3 つの係数がすべて $0$ 以上で、合計が $1$ です。つまり、**新しい値は、古い 3 つの値の「重みつき平均」**で、最大より大きくならず、最小より小さくならず、ならされます。$r>\tfrac12$ になると、真ん中の係数 $1-2r$ が負になり、平均ではなくなります。ジグザグ（隣と符号が逆の成分 $(-1)^i$）は、1 ステップで $1-4r$ 倍されるので、$|1-4r|\le1$、すなわち

$$
r=\frac{D\,\Delta t}{\Delta x^2}\le\frac12
$$

が、**安定条件**です。$r=0.6$ では $|1-4r|=1.4$ 倍ずつ増えます。

この条件には、実用上の重みがあります。$\Delta x$ を半分にして細かくすると、$\Delta t$ は $\tfrac14$ にしなければならず、場所の点が 2 倍、時間のステップが 4 倍で、手間は約 8 倍になります。

### やってみよう

箱の図で、`r` の値を $0.45$、$0.5$、$0.52$、$0.55$ に変えてみましょう。$0.5$ を少し超えるだけでも、ステップを増やす（`20 * dt` を `100 * dt` に変える）と崩れることを、確かめてください。

## 波を解く：CFL 条件

波動方程式の差分式には、1 つ余分なことがあります。$u^{n+1}$ を作るのに $u^n$ と $u^{n-1}$ の 2 つが要るので、最初の 1 ステップは別に作ります。はじめに止まっている（$u_t=0$）なら、$u^1=u^0+\tfrac12c^2(u_{i+1}^0-2u_i^0+u_{i-1}^0)$ です（テイラー展開で $u^{1}=u^0+u_t\Delta t+\tfrac12u_{tt}\Delta t^2$、$u_t=0$、$u_{tt}=v^2u_{xx}$ を使います）。

```python
def wave(u0, v, dx, c, t_end):
    """波動方程式の陽解法。c = v dt / dx。はじめは止まっている。両端は 0 に固定。"""
    dt = c * dx / v
    steps = int(round(t_end / dt))
    u_prev = u0.copy()
    u = u0.copy()
    u[1:-1] = u0[1:-1] + 0.5 * c**2 * (u0[2:] - 2 * u0[1:-1] + u0[:-2])   # 最初の 1 ステップ
    for _ in range(steps - 1):
        u_next = np.zeros_like(u)
        u_next[1:-1] = 2 * u[1:-1] - u_prev[1:-1] + c**2 * (u[2:] - 2 * u[1:-1] + u[:-2])
        u_prev, u = u, u_next
    return u, steps * dt

v_val = 1.0
dx = 0.05
x_w = np.arange(-10, 10 + dx / 2, dx)
u0_w = bump(x_w)                                  # ダランベールの解の節で作った山（幅 0.5 m）

def exact_wave(x, t):
    return 0.5 * bump(x - v_val * t) + 0.5 * bump(x + v_val * t)

fig, axes = plt.subplots(1, 3, figsize=(13, 3.4), sharey=True)
for ax, c in zip(axes, [1.0, 0.5, 1.05]):
    u, t_done = wave(u0_w, v_val, dx, c, t_end=6.0)
    ax.plot(x_w, exact_wave(x_w, t_done), "k--", lw=1, label="厳密解")
    ax.plot(x_w, u, color="tab:red", label="差分")
    ax.set_title(f"c = {c}（最大 |u| = {np.abs(u).max():.3g}）")
    ax.set_xlabel("場所 x [m]")
    ax.set_ylim(-0.6, 0.8)
    ax.grid(True, alpha=0.3)
axes[0].set_ylabel("u（任意の単位）")
axes[0].legend(fontsize=8)
plt.tight_layout()
plt.show()
```

- $c=1$：差分が厳密解に（図の上で）ぴったり重なる（この特別な $c=1$ では、1 ステップで山がちょうど 1 点分進み、誤差が出ません）
- $c=0.5$：図の上ではほぼ重なるが、ぴったりではない（最大の差は約 $3\times10^{-3}$）。差分のせいで、波長の短い成分が少し遅く進むためで、これを**数値分散**といいます。格子を粗くすると、山が遅れ、後ろにさざ波が付くのが見えてきます（次の節の $\Delta x=0.2$ m）
- $c=1.05$：ジグザグが成長して崩れる（最大 $|u|$ が $10^{13}$ ほどになる）

**CFL 条件**（クーラン・フリードリヒス・レヴィ）は、波動方程式の陽解法では

$$
c=\frac{v\,\Delta t}{\Delta x}\le1
$$

です。意味はこうです。差分式では、1 ステップで情報が隣の点までしか伝わりません（1 ステップに $\Delta x$ だけ）。ところが本当の波は、1 ステップ（$\Delta t$）で $v\,\Delta t$ 進みます。$v\,\Delta t>\Delta x$ だと、**本当は隣の隣から来るはずの情報を、差分式が使えない**ので、正しい答えが出せません。拡散のときは $\Delta t\propto\Delta x^2$ でしたが、波は $\Delta t\propto\Delta x$ です。

### やってみよう

`c` を $0.9$、$0.99$ にすると、きれいに進みます。$1.02$ にすると、$t=6$ s で崩れます。$1.01$ では $t=6$ s ではまだ崩れが見えませんが、`t_end=20.0` にすると崩れます。$1$ をほんの少し超えただけでも、時間をかければ必ず崩れることを、確かめてください。

## 刻みを変えると、答えがどう変わるか

第10回「微分方程式をコンピュータで少しずつ解く（オイラー法）」と同じく、刻みを細かくすると誤差がどう小さくなるかを調べます。安定条件は守って（拡散は $r=0.4$ 一定、波は $c=0.5$ 一定）、$\Delta x$ を半分ずつにします。厳密解との最大の差を比べます。

```python
print("拡散（r = 0.4 一定、t = 0.55 s、ガウス関数、D = 1 m^2/s）")
prev = None
for dx in [0.2, 0.1, 0.05, 0.025]:
    xg = np.arange(-10, 10 + dx / 2, dx)
    u, t_done = diffuse(gauss_diff(xg, 0.05, 1.0), 1.0, dx, r=0.4, t_end=0.5)
    err = np.abs(u - gauss_diff(xg, 0.05 + t_done, 1.0)).max()
    ratio = "" if prev is None else f"（前の {prev / err:.1f} 倍小さい）"
    print(f"  dx = {dx:<6} 最大の差 = {err:.2e} {ratio}")
    prev = err

print("波（c = 0.5 一定、t = 6 s、幅 0.5 m の山）")
prev = None
for dx in [0.2, 0.1, 0.05, 0.025]:
    xg = np.arange(-10, 10 + dx / 2, dx)
    u, t_done = wave(bump(xg), 1.0, dx, 0.5, t_end=6.0)
    err = np.abs(u - exact_wave(xg, t_done)).max()
    ratio = "" if prev is None else f"（前の {prev / err:.1f} 倍小さい）"
    print(f"  dx = {dx:<6} 最大の差 = {err:.2e} {ratio}")
    prev = err
```

$\Delta x$ を半分にすると、誤差は約 $\tfrac14$ になります。誤差が $\Delta x^2$ に比例するので、これを「2次の精度」といいます。第10回「微分方程式をコンピュータで少しずつ解く（オイラー法）」のオイラー法（誤差が刻みに比例する 1 次）より、速く良くなります。理由は、$u_{xx}$ の近似を左右対称にとったので、場所の誤差が $\Delta x^2$ に比例するからです。時間のほうは、波では前後対称の差なので誤差が $\Delta t^2$ に比例し、$\Delta t\propto\Delta x$ なので $\Delta x^2$ に比例します。拡散では時間の差はオイラー法と同じ 1 次（誤差が $\Delta t$ に比例）ですが、$r$ を一定にすると $\Delta t\propto\Delta x^2$ なので、やはり $\Delta x^2$ に比例します。ただし、波の $\Delta x=0.2$ m（山の幅 0.5 m に対して粗い）では、誤差が山の高さ $0.5$ の 1 割近くあり、山が少し遅れて形もゆがみます。**山の幅に対して格子が粗すぎるときは、数が出ても信用できません**。

## 動かして見る：波はそのまま、拡散はならされる

同じ初めの形（位置 $0.3L$ でつまんだ三角形）から、波動方程式（左）と拡散方程式（右）を、フーリエ級数の足し算で解いて動かします。波では各成分が $\cos(\omega_nt)$ でゆれ、拡散では $\mathrm{e}^{-\lambda_nt}$ で減ります。数値は、見やすいように選んだ値です（$L=1$ m、$v=1$ m/s、$D=0.05$ m²/s）。

```python
def heat_u(x, t, D=0.05, nmax=40):
    """拡散：成分が e^{-λ t} で減る足し算（両端は 0 に固定）"""
    k = np.arange(1, nmax + 1)[:, None]
    return np.sum(b_formula[:nmax, None] * np.sin(k * np.pi * x / L_val)
                  * np.exp(-D * (k * np.pi / L_val) ** 2 * t), axis=0)

t_frames = np.linspace(0, 4.0, 50)      # 4 秒間を 50 コマ
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
line_w, = axes[0].plot([], [], color="tab:blue", lw=2)
line_d, = axes[1].plot([], [], color="tab:red", lw=2)
for ax, name in zip(axes, ["波動方程式（波）", "拡散方程式（拡散）"]):
    ax.set_xlim(0, L_val)
    ax.set_ylim(-1.1, 1.1)
    ax.set_xlabel("場所 x [m]")
    ax.set_title(name)
    ax.grid(True, alpha=0.3)
axes[0].set_ylabel("u（任意の単位）")
time_text = fig.suptitle("t = 0.00 s")
fig.tight_layout()                      # 軸の名前が切れないように

def update(i):
    t_now = t_frames[i]
    line_w.set_data(x_plot, string_u(x_plot, t_now, v=1.0))
    line_d.set_data(x_plot, heat_u(x_plot, t_now))
    time_text.set_text(f"t = {t_now:.2f} s")
    return line_w, line_d, time_text

anim = animation.FuncAnimation(fig, update, frames=len(t_frames), interval=100)
plt.close(fig)
HTML(anim.to_jshtml())
```

再生すると、左は、角ばった形が走り、反射し、半周期（1 秒）で上下と左右が逆になり、2 秒（1 周期）で元の形に戻って、また続きます。右は、角がすぐに丸くなり、ゆったりした 1 つの山になって、全体が小さくなっていきます。**同じ初めの形でも、時間の 2 階微分か 1 階微分かで、まったく違う運命をたどります**。

## 実例：ギターの弦、熱の伝わり、香りの広がり

**ギターの弦の波の速さ**　ギターの弦の長さ（ナットからブリッジまで、スケールと呼びます）は、クラシックギターで $650$ mm、エレキギターでは $25.5$ インチ（約 $648$ mm）や $24.75$ インチ（約 $629$ mm）がよく使われます（英語版ウィキペディア「Scale length (string instruments)」など）。ここでは $0.65$ m とします。いちばん細い第 1 弦の開放弦は、$329.63$ Hz（ミの音、基準の A=440 Hz から作る平均律の値）です。基本振動の振動数は $f_1=v/(2L)$ なので、弦を走る波の速さは

```python
L_guitar = 0.65                       # 弦の長さ [m]（一般的な値）
f_E4 = 440.0 * 2 ** (-5 / 12)         # ミ（E4）：A4 = 440 Hz から半音 5 つ下
v_guitar = 2 * L_guitar * f_E4
print(f"E4 = {f_E4:.2f} Hz、弦を走る波の速さ v = 2 L f1 = {v_guitar:.0f} m/s")
print("倍音：", [round(k * f_E4, 1) for k in range(1, 5)], "Hz")
```

約 $430$ m/s です。空気中の音の速さ（約 $340$ m/s）とたまたま同じくらいですが、**この 2 つは別のもの**です。弦を走る波の速さは弦の張力と線密度で決まり（$v=\sqrt{T/\rho}$）、空気中の音の速さは空気で決まります。弦から空気へ受け渡されるのは振動数（$329.63$ Hz）で、空気中の音の波長は $340/329.63\approx1.0$ m と、弦の上の波の波長 $2L=1.3$ m とは違います。弦を指板に押さえて、有効な長さ $L$ を短くすると、$f_1=v/(2L)$ が大きくなり、音が高くなります（12 フレットで半分の長さ、1 オクターブ上）。

**熱の伝わり**　熱拡散率 $\alpha$ の値（室温付近のおおよその値。英語版ウィキペディア「Thermal diffusivity」の表による）は、次の通りです。

| 物質 | 熱拡散率 $\alpha$ [m²/s] |
|---|---|
| 銅 | 約 $1.1\times10^{-4}$ |
| 鉄（炭素鋼） | 約 $1\times10^{-5}$ から $2\times10^{-5}$（炭素の量で変わる。炭素 1 % の鋼で $1.2\times10^{-5}$、純鉄で $2.3\times10^{-5}$） |
| 空気 | 約 $2\times10^{-5}$ |
| 水 | 約 $1.4\times10^{-7}$ |

熱が長さ $\ell$ を伝わるのにかかる時間の目安は、$\sigma=\sqrt{2\alpha t}$ から $t\sim\ell^2/(2\alpha)$ です（係数 $2$ は目安なので、ここではまとめて $\ell^2/\alpha$ の桁を見ます）。

```python
alpha = {"銅": 1.1e-4, "鉄（炭素鋼）": 1.5e-5, "水": 1.4e-7}   # [m^2/s] 室温付近のおおよその値
ell = 0.30      # 棒の長さ [m]
for name, a_val in alpha.items():
    t_est = ell**2 / a_val
    print(f"{name}：{ell*100:.0f} cm を熱が伝わる時間の目安 ℓ²/α = {t_est:.0f} s（{t_est/60:.1f} 分）")
```

長さ 30 cm の銅の棒では十数分、鉄の棒では、表の値 $1.5\times10^{-5}$ m²/s で約 100 分（表の幅 $1\times10^{-5}$ から $2\times10^{-5}$ では 1 時間あまりから 2 時間半）です。「長さの 2 乗」に比例するので、長さが 2 倍の棒では 4 倍かかります（拡散は $\sqrt{t}$ でしか広がりません）。金属製のスプーンを熱いスープに入れると、持ち手が熱くなるのは、熱が先まで伝わるためです。ただし、スープそのものが冷めるときは、水の熱拡散率だけで考えると $5$ cm の深さで数時間もかかる計算になりますが、実際は、それよりずっと短い時間（数十分）で冷めます。理由は、スープの中では温度の差で**流れ**（対流）が起こり、表面からの蒸発や空気への熱の逃げも大きいからです。拡散方程式が成り立つのは、**中身が動かない物質の中の、熱の伝導だけ**のときです。式が当てはまる条件を、いつも確かめましょう。

**香りやインクの広がり**　水の中の小さな分子の拡散係数は、約 $10^{-9}$ m²/s、空気の中の気体分子は、約 $10^{-5}$ m²/s のオーダーです（二酸化炭素で $1.6\times10^{-5}$、水蒸気で $2.6\times10^{-5}$ m²/s。英語版ウィキペディア「Mass diffusivity」の表による、25 ℃ の値）。水の中の値も同じ表で、小さな分子は $10^{-9}$ m²/s 前後です。$\sigma=\sqrt{2Dt}$ から、広がった幅を求めます。

```python
def spread(D_val, seconds):
    """時間 seconds 後の広がりの幅（標準偏差）[m]"""
    return np.sqrt(2 * D_val * seconds)

print(f"水の中（D = 1e-9 m^2/s）：1 時間で σ = {spread(1e-9, 3600)*1000:.1f} mm、1 日で {spread(1e-9, 86400)*1000:.1f} mm")
t_1m = 1.0**2 / (2 * 1e-5)
print(f"空気の中（D = 1e-5 m^2/s）：1 m 先まで σ が届く時間の目安 = {t_1m:.0f} s（{t_1m/3600:.1f} 時間）")
```

水に落としたインクが、かき混ぜなくても、1 日で 1 cm ほどしか広がらないのは、拡散が遅いからです。空気の中でも、拡散だけで 1 m 先まで届くには半日以上かかります。**実際に部屋の香りが数十秒から数分で広がるのは、空気の流れ（対流）が運ぶからで**、拡散だけの結果ではありません。ここでも、拡散方程式が使えるのは、動きがないときの話です。

## 例題

### 問1：拡散の広がり（値を変えるだけ）

水の中に落とした砂糖（小さな分子）の拡散係数を $D=5\times10^{-10}$ m²/s とします。広がりの幅 $\sigma=\sqrt{2Dt}$ が $1$ cm になるのは、何日後でしょうか。コードで求めてください。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを 1 つだけください。σ = √(2Dt) を、t について解くと、どんな式になりますか。単位の確かめ方も 1 つ教えてください」

### 問2：波の速さと振動数（値を変えるだけ）

長さ $L=0.60$ m の弦が、基本の振動数 $f_1=440$ Hz（ラ）で振動しています。弦を走る波の速さ $v$ と、基本の 4 倍の振動数 $f_4$（$n=4$）を求めてください。次に、SymPy で $u=\sin(kx-\omega t)$ が波動方程式を満たすために、$\omega$ と $k$ の間に必要な関係（$\omega=vk$）を導いてください。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを 1 つだけください。sin(kx - ωt) を x と t で 2 回ずつ偏微分して、波動方程式に入れたとき、どんな式が残りますか。SymPy の diff の使い方も 1 つ教えてください」

### 問3：安定条件を、自分で確かめる（自分で考えて書く）

拡散の陽解法 `diffuse` を使い、$D=1$ m²/s、$\Delta x=0.1$ m の箱の初期条件（上の図と同じ）で、$\Delta t$ を $0.004,\ 0.005,\ 0.006$ s にしたとき、100 ステップ後の最大値 $\max|u|$ がどうなるかを表にしてください。安定条件から、$\Delta t$ の上限を先に計算し、結果と合っているか確かめてください。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを 1 つだけください。diffuse 関数は r と dx を引数に取ります。Δt から r を求める式を、1 つだけ教えてください」

### 問4：銅の棒の冷え方（自分で考えて書く）

長さ $L=0.30$ m の銅の棒（$\alpha=1.1\times10^{-4}$ m²/s）が、一様に $100$ ℃ になっていて、時刻 $0$ に両端を $0$ ℃ に冷やし始めます。差分法（`diffuse`、$r=0.4$）で、真ん中の温度が $50$ ℃ に下がるまでの時間を求めてください。また、最初の成分だけ（$n=1$）で近似した式 $\theta(L/2,t)\approx\dfrac{4}{\pi}\cdot100\,\mathrm{e}^{-\alpha\pi^2t/L^2}$ [℃] から求めた時間と比べてください。（棒の周りへの熱の逃げは考えません。）

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを 1 つだけください。差分の計算を 1 ステップずつ進めながら、真ん中の点の値が 50 を下回った最初のステップを見つけるには、どんなループを書けばよいですか」

## この回のポイント

- 偏微分方程式は、場所と時間の両方で変わる量の、変わり方の決まり。波動方程式 $u_{tt}=v^2u_{xx}$ は弦の小さな振れから導かれ、解 $f(x-vt)+g(x+vt)$ は形を保って進む。両端を固定した弦の解は、フーリエ級数の足し算で、$f_n=nv/(2L)$ の倍音になる
- 拡散方程式 $u_t=Du_{xx}$ は、流れが傾きに比例することと、量の保存から導かれる。解は広がるガウス関数で、幅は $\sqrt{2Dt}$（$\sqrt t$ に比例）。細かい凹凸ほど速く消え、時間を逆にすると誤差が爆発する（不可逆）。波は、成分が減らず、時間を逆にしても同じ形の式（可逆）
- 差分法は、$u_{xx}\approx(u_{i+1}-2u_i+u_{i-1})/\Delta x^2$ で解く。陽解法には安定条件があり、拡散は $D\Delta t/\Delta x^2\le\tfrac12$、波は $v\Delta t/\Delta x\le1$。破ると崩れる。刻みを半分にすると誤差は約 $\tfrac14$（2次の精度）。ただし、格子が現象の幅に対して粗すぎると信用できない。現実の熱や香りは、対流のように動きがあると、拡散方程式だけでは足りない

## 解答

### 問1の解答

```python
D_sugar = 5e-10
sigma_target = 0.01        # 1 cm = 0.01 m
t_sec = sigma_target**2 / (2 * D_sugar)    # σ² = 2Dt より t = σ²/(2D)
print(f"t = {t_sec:.2e} s = {t_sec/86400:.2f} 日")
```

$\sigma^2=2Dt$ より $t=\sigma^2/(2D)=10^{-4}/(10^{-9})=10^5$ s で、約 $1.2$ 日です。単位は $\mathrm{m^2/(m^2/s)=s}$ でそろいます。かき混ぜないと、1 cm 広がるのに 1 日以上かかります。

### 問2の解答

```python
L_val = 0.60
f1 = 440.0
v_val = 2 * L_val * f1          # f1 = v/(2L) より
print(f"v = {v_val:.0f} m/s、f4（n=4）= {4 * f1:.0f} Hz")

x, t, k, omega, v = sp.symbols("x t k omega v", positive=True)
u = sp.sin(k * x - omega * t)
residual = sp.simplify(sp.diff(u, t, 2) - v**2 * sp.diff(u, x, 2))
print("残り：", residual)            # (v²k² - ω²) の形で出てくる
print("解：", sp.solve(sp.Eq(-omega**2 + v**2 * k**2, 0), omega))
```

$v=2Lf_1=528$ m/s、$f_4=4f_1=1760$ Hz です（$n$ 倍の成分を「第 $n$ 倍音」と数えるか「第 $n-1$ 倍音」と数えるかは分野で違うので、ここでは $f_4$ と書きます）。残りは $\sin(kx-\omega t)$ に、$(v^2k^2-\omega^2)$ が掛かった形になり、$\omega=vk$ が必要だと分かります（波長 $\lambda=2\pi/k$、振動数 $f=\omega/2\pi$ で書き直すと $v=f\lambda$、おなじみの関係です）。

### 問3の解答

```python
D_val, dx = 1.0, 0.1
dt_max = 0.5 * dx**2 / D_val
print(f"安定条件から Δt の上限 = {dt_max:.4f} s")

x_box = np.arange(-5, 5 + dx / 2, dx)
box = np.where(np.abs(x_box) < 0.5, 1.0, 0.0)
for dt in [0.004, 0.005, 0.006]:
    r = D_val * dt / dx**2
    u, _ = diffuse(box, D_val, dx, r, t_end=100 * dt)
    print(f"Δt = {dt} s（r = {r:.2f}）：100 ステップ後の max|u| = {np.abs(u).max():.3g}")
```

上限は $0.005$ s です（$r=0.5$）。$0.004$、$0.005$ では $\max|u|$ が $1$ より小さく（ならされる）、$0.006$（$r=0.6$）では大きな値になります。ちょうど $r=0.5$ でも、ジグザグの成分は大きさが変わらず残るだけで、増えません（境界の値）。

### 問4の解答

```python
alpha_cu = 1.1e-4       # 銅の熱拡散率 [m^2/s]（室温付近のおおよその値）
L_val = 0.30
dx = 0.005
x_rod = np.arange(0, L_val + dx / 2, dx)
theta = np.full_like(x_rod, 100.0)
theta[0] = theta[-1] = 0.0             # 両端を 0 ℃ に固定
r = 0.4
dt = r * dx**2 / alpha_cu
mid = len(x_rod) // 2

t_now = 0.0
while theta[mid] > 50.0:
    theta[1:-1] = theta[1:-1] + r * (theta[2:] - 2 * theta[1:-1] + theta[:-2])
    t_now += dt
print(f"差分：真ん中が 50 ℃ になるまで {t_now:.0f} s（{t_now / 60:.1f} 分）、Δt = {dt:.3f} s")

# 最初の成分だけの式：(4/π)·100·exp(-α π² t / L²) = 50 を t について解く
t_one_mode = L_val**2 / (alpha_cu * np.pi**2) * np.log(4 * 100 / (np.pi * 50))
print(f"n = 1 の成分だけの式：{t_one_mode:.0f} s（{t_one_mode / 60:.1f} 分）")
```

どちらも約 $77$ 秒（1 分強）で、よく合います。両端を急に $0$ ℃ にした直後は、細かい成分（$n=3,5,\dots$）が残っていますが、それらは $n^2$ に比例して速く減るので、真ん中が $50$ ℃ に下がるころには、ほぼ $n=1$ の成分だけになっているためです。（棒の長さ $30$ cm の、「実例」の節の目安 $\ell^2/\alpha\approx800$ s よりも短いのは、両端から冷える（片側 $15$ cm ずつ）ためです。）

---

次の回：第27回「確率と分布（平均とばらつき）」
