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

# 教材3「振動と波」第9回　波を式で表す（波動方程式、数学：偏微分を急ぎ足で）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/3_waves/09_wave_equation.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

**この回でできるようになること**

- 位置と時間の2つで決まる量 $y(x,t)$ を、3通りのグラフ（ある時刻の形・ある場所の揺れ・時空の色の図）で読み、偏微分（片方を止めてもう片方で微分する）を、数値の差分と SymPy の `diff` で計算できるようになる
- 第8回のおもりの列の式から、おもりの間隔を 0 に近づけると、波動方程式 $\partial^2y/\partial t^2=v^2\,\partial^2y/\partial x^2$ になることを説明し、張ったひもの波の速さ $v=\sqrt{T/\mu}$ を求められる
- $y=f(x-vt)$ が波動方程式の解で、形を保ったまま進むことを SymPy で確かめ、差分法で波動方程式を数値で解いて、安定に解ける刻みの条件を確かめる

**先に済ませておく回**：第8回「たくさんのおもりをつなぐと波になる」（おもりの列の式、分散関係、位相速度を使います）。微分の基本（高校数学の $\frac{d}{dx}$）も使います。

```python
# 先頭のセル：グラフで日本語を使うための準備
!pip install -q matplotlib-fontja
```

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib_fontja  # 日本語をグラフに出すため
import sympy as sp
```

## 位置と時間の両方で決まる量

第8回「たくさんのおもりをつなぐと波になる」では、おもりを1個ずつ数えて $x_j(t)$（$j$ 番目のおもりのずれ）を調べました。おもりを細かくして連続したもの（長いばねや、ひも）にすると、「何番目か」の代わりに「どの位置か」を表す $x$ [m] が使えます。位置 $x$ での、時刻 $t$ [s] のずれを $y(x,t)$ [m] と書きます。変数が $x$ と $t$ の2つある関数です。ずれの向きは、第8回のおもりの列では列の向き（縦）でしたが、張ったひもでは横です。この回の式は、どちらにも使えます（後で確かめます）。

例として、右へ進む山を考えます。形はガウス関数（なだらかな山）で、

$$
y(x,t)=A\exp\!\left[-\frac{(x-x_0-vt)^2}{2w^2}\right]
$$

とします。$A=20$ mm は山の高さ、$w=0.30$ m は山の幅、$x_0=1.0$ m は $t=0$ での山の位置、$v=2.0$ m/s は速さです（どれも作った値です）。$x-x_0-vt=0$ のとき最大なので、山の頂上は $x=x_0+vt$ にいて、右へ速さ $v$ で動きます。

この $y(x,t)$ を、3通りの見方で図にします。

```python
A = 0.020     # 山の高さ [m]
w = 0.30      # 山の幅 [m]
x0 = 1.0      # t = 0 での山の位置 [m]
v = 2.0       # 山の進む速さ [m/s]

def y(x, t):
    """右へ進む山の、位置 x [m]、時刻 t [s] でのずれ [m]"""
    return A * np.exp(-((x - x0 - v * t) / w) ** 2 / 2)

x = np.linspace(0, 6, 600)
t = np.linspace(0, 2.5, 500)

fig, axes = plt.subplots(1, 3, figsize=(14, 4))

# (1) ある時刻の、ひもの形（t を止めて、x を動かす）
for t_snap in [0.0, 0.5, 1.0, 1.5]:
    axes[0].plot(x, y(x, t_snap) * 1000, label=f"t = {t_snap} s")
axes[0].set_xlabel("位置 x [m]")
axes[0].set_ylabel("ずれ y [mm]")
axes[0].set_title("ある時刻の形（t を止める）")
axes[0].legend(fontsize=8)

# (2) ある場所の揺れ（x を止めて、t を動かす）
for x_fix in [2.0, 3.0, 4.0]:
    axes[1].plot(t, y(x_fix, t) * 1000, label=f"x = {x_fix} m")
axes[1].set_xlabel("時間 t [s]")
axes[1].set_ylabel("ずれ y [mm]")
axes[1].set_title("ある場所の揺れ（x を止める）")
axes[1].legend(fontsize=8)

# (3) 時空の色の図（横に x、縦に t、色が y）
XX, TT = np.meshgrid(x, t)
im = axes[2].pcolormesh(XX, TT, y(XX, TT) * 1000, cmap="RdBu_r", shading="auto", vmin=-20, vmax=20)
axes[2].set_xlabel("位置 x [m]")
axes[2].set_ylabel("時間 t [s]")
axes[2].set_title("時空の図")
fig.colorbar(im, ax=axes[2], label="ずれ y [mm]")

plt.tight_layout()
plt.show()
```

(1) は、時刻を止めて写真を撮ったときの、ひもの形です。山が右へ進んでいくのが分かります。(2) は、場所を止めて、そこの1点が時間とともにどう動くかを見たものです。山が通り過ぎるときに一度だけ持ち上がります（$x$ が大きい場所ほど、山が来るのが遅い）。(3) は第8回の時空の図と同じで、帯の傾きの逆数が速さです（横に $x$、縦に $t$ をとっているため）。同じ $y(x,t)$ を、$t$ を止めるか、$x$ を止めるか、両方を使うか、で切り取ったのが、この3つです。

## 偏微分：片方を止めて微分する

位置が変わると $y$ はどれだけ変わるか、時間が進むと $y$ はどれだけ変わるか、という2つの変化率を考えます。$y$ は2つの変数の関数なので、**片方を止めて、もう片方だけで微分**します。

- $x$ を止めて $t$ で微分したもの：$\dfrac{\partial y}{\partial t}$（その場所の、上下の速度 [m/s]）
- $t$ を止めて $x$ で微分したもの：$\dfrac{\partial y}{\partial x}$（ある時刻の、ひもの傾き [無次元]）

$\partial$（ラウンド・ディー）は、微分する変数以外を止めていることを表す記号で、計算の仕方は、普通の微分 $d/dx$ と同じです。例えば $y=3x^2t$ なら、$\partial y/\partial x=6xt$（$t$ は定数だと思って $x$ で微分）、$\partial y/\partial t=3x^2$ です。

定義どおり、**差分**でも計算できます。$x$ を $\pm h$ だけずらして傾きをとります。

$$
\frac{\partial y}{\partial x}\approx\frac{y(x+h,t)-y(x-h,t)}{2h}
$$

$t$ でも同じです。SymPy の `sp.diff(式, 変数)` なら、式の形のまま偏微分してくれます。2つを比べます。

```python
# 差分で（h は小さい刻み）
x1, t1, h = 1.5, 0.1, 1e-5
dy_dx_num = (y(x1 + h, t1) - y(x1 - h, t1)) / (2 * h)   # t を止めて x で微分 [無次元]
dy_dt_num = (y(x1, t1 + h) - y(x1, t1 - h)) / (2 * h)   # x を止めて t で微分 [m/s]

# SymPy で（記号のまま微分して、あとで数を入れる）
xs, ts = sp.symbols("x t", real=True)
As, ws, x0s, vs = sp.symbols("A w x_0 v", positive=True)
ys = As * sp.exp(-((xs - x0s - vs * ts) / ws) ** 2 / 2)
values = {As: A, ws: w, x0s: x0, vs: v, xs: x1, ts: t1}
dy_dx_sym = sp.diff(ys, xs).subs(values)
dy_dt_sym = sp.diff(ys, ts).subs(values)

print(f"∂y/∂x：差分 = {dy_dx_num:.6f}、SymPy = {float(dy_dx_sym):.6f}")
print(f"∂y/∂t：差分 = {dy_dt_num:.6f} m/s、SymPy = {float(dy_dt_sym):.6f} m/s")
print("∂y/∂t ÷ ∂y/∂x（-v になるはず）=", round(dy_dt_num / dy_dx_num, 4), "m/s")
```

2つの方法は、表示した桁（小数点以下 6 桁）まで一致します。ここで、もう一つ気づくことがあります。$\partial y/\partial t$ と $\partial y/\partial x$ の比は $-v=-2.0$ m/s です。調べた点（$x=1.5$ m、$t=0.1$ s）は、山の頂上（$x=x_0+vt=1.2$ m）より右、つまり、これから山が来る側にいます。そこは右へ下がる坂（$\partial y/\partial x<0$）で、山が近づいてくるので $y$ は増えます（$\partial y/\partial t>0$）。頂上より左では、右上がりの坂（$\partial y/\partial x>0$）で、山が遠ざかるので $y$ は減ります。どちらでも符号が逆で、比が $-v$ なのは、そのためです。

2階の偏微分は、もう一度微分します。$\dfrac{\partial^2y}{\partial x^2}$ は「$t$ を止めて、$x$ で2回微分」で、ひもの曲がり方（傾きが小さいときは、ほぼ曲率）を表します。$\dfrac{\partial^2y}{\partial t^2}$ は「$x$ を止めて、$t$ で2回微分」で、その場所の加速度 [m/s²] です。

## 2階の差分から2階微分へ

第8回の式は、

$$
m\ddot x_j=k\,(x_{j+1}-2x_j+x_{j-1})
$$

でした（$x_j$ は、おもり $j$ の、列の向きのずれ）。おもりの間隔 $a$ を小さくしていくと、右辺の $x_{j+1}-2x_j+x_{j-1}$ は、どうなるでしょう。おもり $j$ のつり合いの位置を $x$ とし、ある時刻のずれを位置の関数 $y(x)$ で表すと、$x_{j\pm1}$ は $y(x\pm a)$、$x_j$ は $y(x)$ です。そこで、

$$
\frac{y(x+a)-2y(x)+y(x-a)}{a^2}\;\longrightarrow\;\frac{\partial^2y}{\partial x^2}\qquad(a\to0)
$$

となる（**2階の差分が2階微分に近づく**）はずです。1階の差分 $\frac{y(x+h)-y(x-h)}{2h}$ が、$h\to0$ で1階微分になるのと同じ考え方です。分子は、両隣の平均 $\frac{y(x+a)+y(x-a)}{2}$ と中央 $y(x)$ の差の2倍で、「真ん中が両隣の平均よりどれだけ低いか（曲がり）」を測っていて、$a^2$ で割ると曲がり方の大きさになります。

数値で確かめます。$y=\sin(qx)$ なら、$\partial^2y/\partial x^2=-q^2\sin(qx)$ と分かっているので、間隔 $a$ を小さくして、差分がこの値に近づくかを見ます。

```python
q = 3.0          # 波数 [rad/m]
x_c = 0.7        # 調べる位置 [m]
exact = -q ** 2 * np.sin(q * x_c)     # 2階微分の厳密な値 [1/m^2]（sin は無次元）
print(f"2階微分の値 = {exact:.5f}")

for a_ in [0.5, 0.1, 0.02, 0.004]:
    second_diff = (np.sin(q * (x_c + a_)) - 2 * np.sin(q * x_c) + np.sin(q * (x_c - a_))) / a_ ** 2
    print(f"a = {a_:5.3f} m：2階の差分 = {second_diff:.5f}、2階微分との比 = {second_diff / exact:.5f}")
```

間隔が $a=0.5$ m（波長 $2\pi/3\approx2.1$ m の約 1/4）では、差分は本当の値の 83 % ほどです。$a=0.1$ m で 99.3 %、$a=0.02$ m で 99.97 % と、$a$ を小さくするほど 1 に近づきます。第8回で見た、波長が間隔よりずっと長いところで分散関係が直線になる、という話と同じことです（実際、この比は $\left[\frac{\sin(qa/2)}{qa/2}\right]^2$ で、第8回の $\omega/(vq)$ の2乗です）。

## 波動方程式

おもりの列の式に、この極限を入れます。第8回の式の両辺を $a$ で割って、右辺に $a^2$ を掛けて割ると、

$$
\frac ma\,\ddot x_j=k a\cdot\frac{x_{j+1}-2x_j+x_{j-1}}{a^2}
$$

です。$\mu=m/a$ [kg/m] は、おもり1個の質量を間隔で割ったもので、**線密度**（1 m あたりの質量）に当たります。$ka$ [N] は、ばね定数に間隔を掛けたもので、ばねの硬さを「長さあたり」で表した量です（短いばね1本を、自分の長さ $a$ の 1 % だけ伸ばすのに要る力が、$ka$ の 1 %。第8回の最後に出てきた、ばね全体の硬さ $K_{\text{tot}}$ と長さ $L$ の積 $K_{\text{tot}}L$ と同じ量です）。$a\to0$ で、$x_j(t)$ が $y(x,t)$ になり、右辺の差分が2階微分になるので、

$$
\mu\,\frac{\partial^2y}{\partial t^2}=ka\,\frac{\partial^2y}{\partial x^2}
\quad\Longleftrightarrow\quad
\boxed{\;\frac{\partial^2y}{\partial t^2}=v^2\,\frac{\partial^2y}{\partial x^2}\;},\qquad v=\sqrt{\frac{ka}{\mu}}
$$

が出ます。この枠の中の式が**波動方程式**です。言葉でいうと、「その場所の加速度は、ずれの曲がり方に比例する」です。まわりより低い所（くぼんだ所、$\partial^2y/\partial x^2>0$）は $y$ が増える向きに、まわりより高い所（出っ張った所）は減る向きに加速されます。これは、第8回の列（長いばね）を伝わる縦の波の式です。

$v$ の次元を確かめます。$ka/\mu$ の単位は $\mathrm{N/(kg/m)}=\mathrm{kg\,m/s^2}\cdot\mathrm{m/kg}=\mathrm{m^2/s^2}$ で、平方根をとると m/s、つまり速さです。また、$\sqrt{ka/\mu}=\sqrt{ka/(m/a)}=a\sqrt{k/m}$ なので、第8回の速さ $v=a\sqrt{k/m}$ と同じものです。第8回の数（$m=0.50$ kg、$k=2.0$ N/m、$a=0.10$ m）で確かめます。

```python
m_chain, k_chain, a_chain = 0.50, 2.0, 0.10      # 第8回のおもりの列（作った値）
mu_chain = m_chain / a_chain                     # 線密度 [kg/m]
ka_chain = k_chain * a_chain                     # 長さあたりの硬さ ka [N]
print(f"μ = {mu_chain} kg/m、ka = {ka_chain} N")
print(f"sqrt(ka/μ) = {np.sqrt(ka_chain / mu_chain):.4f} m/s、a sqrt(k/m) = {a_chain * np.sqrt(k_chain / m_chain):.4f} m/s")
```

どちらも 0.2000 m/s で、第8回の速さに一致します。

### 張ったひもの横の波

ギターの弦のような、張ったひもの横の揺れも、同じ形の式になります。ただし、もとになる力は違います。張力（ひもを引っ張る力）$T$ [N] で張ったひもに、質量 $m$ のおもりが間隔 $a$ で付いているとし、おもり $j$ の横へのずれを $y_j$ とします。おもり $j$ と右隣のあいだのひもは、傾きが $(y_{j+1}-y_j)/a$ です。傾きが小さいとき、張力 $T$ の横向きの成分は、ほぼ $T\times$（傾き）です（ひもと横軸のなす角 $\theta$ が小さいと $\sin\theta\approx\tan\theta$ なので）。左のひもは逆向きに引くので、おもり $j$ にはたらく横向きの力は、

$$
m\ddot y_j=T\,\frac{y_{j+1}-y_j}{a}-T\,\frac{y_j-y_{j-1}}{a}=\frac Ta\,(y_{j+1}-2y_j+y_{j-1})
$$

です。第8回の式で $k$ を $T/a$ に置き換えたもの、つまり $ka$ を $T$ に置き換えたものです。同じように $a\to0$ とすると、

$$
\mu\,\frac{\partial^2y}{\partial t^2}=T\,\frac{\partial^2y}{\partial x^2},\qquad v=\sqrt{\frac T\mu}
$$

となり、張ったひもの横の波も、同じ波動方程式に従います。ここで、張力は揺れても変わらないとしました。傾きが小さい（ひもの揺れが、波長に比べて小さい）ときの近似です。縦の波はばねの伸びが、横の波は張力の傾きが、隣どうしを引く力のもとで、仕組みは違いますが、「隣を引く力が強いほど速い、慣性（質量）が大きいほど遅い」という形は同じです。張力 $T$ が大きい（強く張る）ほど、$\mu$ が小さい（軽い）ほど、ひもの波は速く進みます。

## 進む波は波動方程式の解

波動方程式 $\dfrac{\partial^2y}{\partial t^2}=v^2\dfrac{\partial^2y}{\partial x^2}$ を満たす関数は何でしょうか。右へ進む波の形 $y=f(x-vt)$（$f$ は何でもよい関数）を代入してみます。$u=x-vt$ とおくと、$\partial u/\partial x=1$、$\partial u/\partial t=-v$ なので、連鎖律（合成関数の微分）で、

$$
\frac{\partial y}{\partial x}=f'(u),\quad\frac{\partial^2y}{\partial x^2}=f''(u),\qquad
\frac{\partial y}{\partial t}=-v\,f'(u),\quad\frac{\partial^2y}{\partial t^2}=v^2f''(u)
$$

となり、$\partial^2y/\partial t^2=v^2\,\partial^2y/\partial x^2$ が成り立ちます。$f$ がどんな形でも成り立つ、というのが大事なところです。左へ進む $f(x+vt)$ も、$u=x+vt$ で、同じように成り立ちます。

SymPy で、$f$ を未知の関数のまま確かめます。

```python
f = sp.Function("f")        # 形を決めていない関数 f
vv = sp.symbols("v", positive=True)

for sign, name in [(-1, "f(x - vt)（右へ）"), (+1, "f(x + vt)（左へ）")]:
    y_sym = f(xs + sign * vv * ts)
    residual = sp.diff(y_sym, ts, 2) - vv ** 2 * sp.diff(y_sym, xs, 2)
    print(f"{name}：（左辺 - 右辺）= {sp.simplify(residual)}")

# 正弦波 y = A sin(q x - ω t) を代入して、ω と q の関係を出す
Asym, qs, ws_ = sp.symbols("A q omega", positive=True)
y_wave = Asym * sp.sin(qs * xs - ws_ * ts)
residual = sp.simplify(sp.diff(y_wave, ts, 2) - vv ** 2 * sp.diff(y_wave, xs, 2))
print("正弦波を代入した（左辺 - 右辺）=", residual)
print("0 になる条件 ω ：", sp.solve(sp.Eq(ws_ ** 2, vv ** 2 * qs ** 2), ws_))
```

どちらも 0（つまり、式が成り立つ）になります。$f(x-vt)$ は形をまったく変えずに右へ速さ $v$ で進み、$f(x+vt)$ は左へ進みます。形を変えずに進む、というのは、第8回で見た「波長が長いと分散が無い」の極限です。

正弦波 $y=A\sin(qx-\omega t)$ を入れると、$-\omega^2+v^2q^2=0$ から、$\omega=vq$ という関係が出ます（正の $\omega$ だけ残ります）。つまり、波動方程式の中の正弦波は、**どの波長でも波の速さ $\omega/q$ が $v$ で、分散が無い**のです。第8回の分散関係は、波長がおもりの間隔に近づくと直線から外れましたが、連続したひも（$a\to0$）では、いつまでも直線になります。

## 差分法で波動方程式を数値で解く

波動方程式は、次の手順で数値でも解けます。連続したひもは、そのままではコンピュータで扱えないので、**場所も時間も刻んで**、差分で置き換えます（場所だけを刻むと、第8回のおもりの列に戻ります。そこで第8回は `solve_ivp` を使いましたが、ここでは時間も同じように刻んで、自分で1歩ずつ進めます）。場所の刻み $\Delta x$ [m]、時間の刻み $\Delta t$ [s] で、格子点での値を $y_j^n=y(j\,\Delta x,\,n\,\Delta t)$ と書きます。波動方程式の2階微分を、上で見た2階の差分で置き換えると、

$$
\frac{y_j^{n+1}-2y_j^n+y_j^{n-1}}{\Delta t^2}=v^2\,\frac{y_{j+1}^n-2y_j^n+y_{j-1}^n}{\Delta x^2}
$$

です。これを $y_j^{n+1}$（次の時刻）について解くと、

$$
y_j^{n+1}=2y_j^n-y_j^{n-1}+r^2\left(y_{j+1}^n-2y_j^n+y_{j-1}^n\right),\qquad r=\frac{v\,\Delta t}{\Delta x}
$$

です。今と1つ前の時刻の値から、次の時刻の値が全部決まります。出発は、$n=0$ と $n=1$ の2つの時刻の値が要るので、初めは静止（$\partial y/\partial t=0$）として、$y_j^1=y_j^0+\frac{r^2}{2}\left(y_{j+1}^0-2y_j^0+y_{j-1}^0\right)$ とします。両端（$x=0$ と $x=L$）は固定（$y=0$）とします。

$r=v\Delta t/\Delta x$ は、1回の時間の刻みで波が進む距離 $v\Delta t$ が、場所の刻み $\Delta x$ の何倍かを表します。差分法では、$r$ が大きすぎると、計算が壊れることが知られています（$r\le1$ が、安定に解くための条件）。これを実際に見ます。長さ $L=10$ m のひもの真ん中（$x=5$ m）に、最初、山を置いて静止させ、$v=2.0$ m/s、$\Delta x=0.02$ m で、$r$ を 0.5、1.0、1.02 と変えます。

```python
def simulate(r, dx=0.02, L=10.0, t_end=1.5, save_times=()):
    """波動方程式を差分法で解く。r = v dt / dx。両端は固定。
    戻り値：位置 X [m]、時刻 t_end での y [m]、各時刻での max|y| の履歴、保存した形の辞書"""
    nx = int(round(L / dx)) + 1
    X = np.linspace(0, L, nx)
    dt = r * dx / v                                # 時間の刻み [s]
    nt = int(round(t_end / dt))                    # 時間の刻みの数
    y_prev = A * np.exp(-((X - 5.0) / w) ** 2 / 2) # n = 0：最初の山（静止）
    y_now = y_prev.copy()                          # n = 1：初めは静止として
    y_now[1:-1] = y_prev[1:-1] + 0.5 * r ** 2 * (y_prev[2:] - 2 * y_prev[1:-1] + y_prev[:-2])
    saved = {}
    history = [np.max(np.abs(y_prev)), np.max(np.abs(y_now))]
    save_steps = {int(round(ts_ / dt)): ts_ for ts_ in save_times}
    if 0 in save_steps:
        saved[save_steps[0]] = y_prev.copy()
    for n in range(1, nt):
        y_next = np.zeros_like(y_now)              # 両端は 0 のまま（固定）
        y_next[1:-1] = (2 * y_now[1:-1] - y_prev[1:-1]
                        + r ** 2 * (y_now[2:] - 2 * y_now[1:-1] + y_now[:-2]))
        y_prev, y_now = y_now, y_next
        history.append(np.max(np.abs(y_now)))
        if n + 1 in save_steps:
            saved[save_steps[n + 1]] = y_now.copy()
    return X, y_now, np.array(history), dt, saved

# 厳密な答え（ダランベールの解）：山が左右に半分の高さで分かれて進む
def exact_solution(X, t_):
    return 0.5 * A * (np.exp(-((X - 5.0 - v * t_) / w) ** 2 / 2) + np.exp(-((X - 5.0 + v * t_) / w) ** 2 / 2))

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for r in [0.5, 1.0, 1.02]:
    X, y_end, hist, dt, _ = simulate(r)
    t_axis = np.arange(len(hist)) * dt
    axes[1].semilogy(t_axis, hist * 1000, label=f"r = {r}")
    if r < 1.01:
        err = np.max(np.abs(y_end - exact_solution(X, len(hist) * dt - dt)))
        axes[0].plot(X, y_end * 1000, label=f"r = {r}")
        print(f"r = {r}：t = 1.5 s での最大のずれ = {np.max(np.abs(y_end)) * 1000:.3f} mm、厳密な答えとの差の最大 = {err * 1000:.1e} mm")
    else:
        print(f"r = {r}：t = 1.5 s での最大のずれ = {np.max(np.abs(y_end)):.1e} m（壊れた）")
axes[0].plot(X, exact_solution(X, 1.5) * 1000, "k--", lw=1, label="厳密な答え")
axes[0].set_xlabel("位置 x [m]")
axes[0].set_ylabel("ずれ y [mm]")
axes[0].set_title("t = 1.5 s の形（r ≦ 1 の場合）")
axes[0].legend(fontsize=8)
axes[1].set_xlabel("時間 t [s]")
axes[1].set_ylabel("max|y| [mm]（対数）")
axes[1].set_title("ずれの最大値の時間変化")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()
```

$r=0.5$ と $r=1.0$ では、山は左右に分かれて進み、厳密な答えに重なります。$r=1.0$ では、差は $10^{-9}$ mm ほどです（$r=1$ だけは、この式が丸め誤差を除いて厳密になることが知られています）。$r=0.5$ でも差は 0.02 mm ほどで、山の高さ 10 mm に比べて小さい値です。

ところが $r=1.02$ にすると、わずか 2 % 超えただけなのに、ずれがどんどん大きくなって、1.5 秒後には $10^{7}$ m を超えます（右の図で、$r=1.02$ の線は右上がり）。これは物理ではなく、計算のやり方（差分）が壊れたのです。直感的には、次のように考えられます。1回の刻みで、格子点の式が使うのは両隣（距離 $\Delta x$）までの値だけです。ところが本当の波は、そのあいだに $v\Delta t$ だけ進みます。$v\Delta t>\Delta x$ だと、次の値を決めるのに要る、もっと遠くの点の情報を、計算が取り込めません（ずれがどんどん大きくなる仕組みそのものは、ここでは結果だけにします）。差分法では、**刻みの大きさを、波の速さに合わせて選ぶ**必要があります。この条件 $v\Delta t/\Delta x\le1$ は、1928年に論文で示したクーラン、フリードリクス、レヴィの3人の頭文字をとって **CFL 条件**（クーラン条件とも）と呼ばれます。第8回で `solve_ivp` の刻みを変えて確かめたように、数値で解くときは、刻みを変えても答えが変わらないことが大事です。

### やってみよう

`simulate(r)` の `r` を 0.9、0.99、1.0、1.01、1.05 にして、`np.max(np.abs(y_end))` を見てみましょう。どの値から壊れ始めますか。また、`dx=0.02` を `0.01` に変えたとき、同じ $r$ で時間の刻み `dt` は何倍になりますか（式 $\Delta t=r\Delta x/v$ から予想してください）。

## 山は左右に分かれて進む

最初に山を置いて静止させると、結果はどうなるでしょう。差分法の結果を、時刻ごとに並べます。

```python
X, y_end, hist, dt, saved = simulate(0.5, save_times=(0.0, 0.5, 1.0, 1.5))
fig, ax = plt.subplots(figsize=(8, 4))
for t_snap, y_snap in sorted(saved.items()):
    ax.plot(X, y_snap * 1000, label=f"t = {t_snap} s")
ax.set_xlabel("位置 x [m]")
ax.set_ylabel("ずれ y [mm]")
ax.legend(fontsize=8)
plt.show()
print(f"t = 1.5 s：山の頂上は x = {X[np.argmax(y_end)]:.2f} m の近くで、高さは {np.max(y_end) * 1000:.2f} mm")
print(f"最初の山の高さ {A * 1000:.0f} mm の半分は {A * 500:.0f} mm、山の進んだ距離は v t = {v * 1.5} m")
```

最初に真ん中にあった山（高さ 20 mm）が、**高さが半分（10 mm）の2つの山**に分かれて、右と左へ、同じ速さ $v=2.0$ m/s で進みます。1.5 秒後には、$5\pm v\times1.5=5\pm3$ m、つまり $x=2$ m と $x=8$ m の近くです。

これは、波動方程式の解の形から説明できます。波動方程式のどんな解も、右へ進む波と左へ進む波の和 $y=f(x-vt)+g(x+vt)$ で書けることが知られています（これは結果だけ使います）。最初の形を $y(x,0)=y_0(x)$、最初は静止（$\partial y/\partial t=0$）とします。$t=0$ を入れると、形の条件から $f(x)+g(x)=y_0(x)$、静止の条件から $-v\,f'(x)+v\,g'(x)=0$、つまり $f'=g'$ です。傾きがいつも等しいので、$f$ と $g$ は定数の差しかなく、その定数は $f$ と $g$ に振り分け直せるので、$f=g=\tfrac12y_0$ としてよいです。つまり、

$$
y(x,t)=\tfrac12\,y_0(x-vt)+\tfrac12\,y_0(x+vt)
$$

です（**ダランベールの解**といいます）。上の `exact_solution` はこの式で、差分法の結果と重なっていました。

## 実例：ギターの弦の波の速さ

ギターの弦を弾くと、波が弦の両端のあいだを往復します。波の速さ $v=\sqrt{T/\mu}$ に、弦の値を入れてみます。一番細い1弦（高い E の音、約 329.6 Hz）を例にします。弦の直径を 0.254 mm（0.010 インチ。細い弦の例）、鋼の密度を 7850 kg/m³（概数）、弦の長さ（振動する部分）を 0.648 m（よくあるギターの長さの例）、張力を 72 N とします（鋼の密度は概数、ほかはよくある弦を例にして作った値です。実際の弦は製品で変わります）。

```python
import math

rho_steel = 7850.0        # 鋼の密度 [kg/m^3]（概数）
d_string = 0.254e-3       # 弦の直径 [m]（作った値）
L_string = 0.648          # 弦の振動する部分の長さ [m]（作った値）
T_string = 72.0           # 弦の張力 [N]（作った値）

mu_string = rho_steel * math.pi * (d_string / 2) ** 2    # 線密度 = 密度 × 断面積 [kg/m]
v_string = np.sqrt(T_string / mu_string)                  # 波の速さ [m/s]
t_round = 2 * L_string / v_string                         # 弦を1往復する時間 [s]
print(f"線密度 μ = {mu_string * 1000:.3f} g/m、波の速さ v = {v_string:.0f} m/s")
print(f"弦を1往復する時間 = {t_round * 1000:.2f} ms、その逆数 = {1 / t_round:.0f} Hz")
```

線密度は約 0.40 g/m、波の速さは約 425 m/s です（時速に直すと約 1500 km/h で、新幹線よりずっと速く、空気中の音速（20 °C で約 343 m/s）より2割ほど速い値です）。1往復に約 3.05 ms かかり、その逆数（1秒あたりの往復の回数）が約 328 Hz で、ギターの 1 弦の音の高さ（E4、約 329.6 Hz）にほぼ一致します。弦の音の高さ（いちばん低い基本の音の振動数）が「1秒に波が弦を往復する回数」$v/(2L)$ になることは、第10回「波の重ね合わせと定常波（弦の振動）」で、定常波から確かめます。張力を上げる（ペグを回す）と、$v\propto\sqrt T$ なので、波が速くなって音が高くなります。

### 音の波も

空気の中を伝わる音の波（疎密波）も、空気の圧力や密度のずれを $y$ とすると、同じ形の波動方程式に従います（ここでは結果だけ）。速さは、空気の硬さ（圧縮されにくさ）と密度で決まり、乾いた空気で気温 20 °C のとき約 343 m/s です（この教材の第1回「この教材での AI の使い方」で使った値です）。違うのは $v$ の式の中身だけで、形は $\partial^2y/\partial t^2=v^2\partial^2y/\partial x^2$ のままです。ひも、音、そして光（教材4「電磁気学」で出てくる電磁波）が、同じ式に従うことが、波動方程式が大事な理由です。

## 例題

### 例題1

$y(x,t)=A\cos(qx)\cos(\omega t)$ が波動方程式 $\partial^2y/\partial t^2=v^2\,\partial^2y/\partial x^2$ を満たす条件を、SymPy で求めましょう（左辺 − 右辺を `sp.simplify` し、0 になる $\omega$ を `sp.solve` で求めます）。得られた $\omega$ と $q$ の関係は、本文の $y=A\sin(qx-\omega t)$ の場合と同じですか。また、この $y$ は進む波でしょうか。$x=0$、$\pi/(2q)$、$\pi/q$ での時間変化を考えて、ことばで答えましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。SymPy で sp.diff を使って、cos(q x) cos(ω t) の x と t についての2階偏微分を作り、波動方程式の左辺と右辺の差を調べる方法を知りたいです。」

### 例題2

$y(x)=\exp(-x^2)$ の $x=0.5$ での2階微分を、2階の差分 $\dfrac{y(x+a)-2y(x)+y(x-a)}{a^2}$ で求めます。$a=0.4,\,0.2,\,0.1,\,0.05$ について、2階微分の厳密な値（SymPy で求める）との差を表にしましょう。$a$ を半分にすると、差は何分の1になりますか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。sp.diff で exp(-x**2) の2階微分を作り、x=0.5 を代入して数値にし、差分の値との差を、刻みを変えながら並べる方法を知りたいです。」

### 例題3

張力 $T=72$ N のギターの弦の張力を、10 % 強くしたとします。波の速さは何 % 変わりますか。また、本文の `simulate` を使い、$v=2.0$ m/s、$\Delta x=0.02$ m のまま、$r$ を 0.95、1.0、1.01 にしたとき、$t=1.5$ s での `np.max(np.abs(y_end))` [m] を求めましょう。壊れ始めるのは、どの $r$ ですか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。波の速さが張力の平方根に比例することを使って、張力を 1.1 倍にしたときの速さの比を出す方法と、関数に r を変えながら渡して最大値を表示する方法を知りたいです。」

## この回のポイント

- 位置と時間で決まる $y(x,t)$ の変化率は、片方を止めて微分する偏微分 $\partial y/\partial x$、$\partial y/\partial t$ で表す。差分でも SymPy の `diff` でも計算でき、おもりの間隔を 0 に近づけると、2階の差分 $\frac{y(x+a)-2y(x)+y(x-a)}{a^2}$ は 2階微分 $\partial^2y/\partial x^2$ に近づく
- 第8回の式から、波動方程式 $\partial^2y/\partial t^2=v^2\,\partial^2y/\partial x^2$ が出る。張ったひもの横の波でも、傾きが小さいとき同じ形の式で、$v=\sqrt{T/\mu}$（張力 $T$ [N]、線密度 $\mu$ [kg/m]）。$y=f(x-vt)$ は形を保って右へ、$f(x+vt)$ は左へ進む解で、正弦波では $\omega=vq$（分散が無い）
- 差分法で数値で解けるが、$v\Delta t/\Delta x\le1$ を超えると壊れる。最初の山は、高さが半分の2つの山に分かれて左右へ進む（ダランベールの解）。ギターの弦、空気中の音（20 °C で約 343 m/s）も、同じ形の波動方程式に従う。次の第10回「波の重ね合わせと定常波（弦の振動）」で、両端が固定された弦の波を調べる

## 解答

### 例題1の解答

```python
Asym, qs, ws_, vv = sp.symbols("A q omega v", positive=True)
y_st = Asym * sp.cos(qs * xs) * sp.cos(ws_ * ts)
residual = sp.simplify(sp.diff(y_st, ts, 2) - vv ** 2 * sp.diff(y_st, xs, 2))
print("左辺 - 右辺 =", residual)
print("成り立つ ω：", sp.solve(sp.Eq(ws_ ** 2, vv ** 2 * qs ** 2), ws_))
```

左辺 − 右辺は $A\,(v^2q^2-\omega^2)\cos(qx)\cos(\omega t)$ で、0 になるのは $\omega=vq$ のときです。本文の $y=A\sin(qx-\omega t)$ と、同じ関係です。ただし、この $y$ は進む波ではありません。$x$ ごとに $\cos(qx)$ という大きさで、全体が $\cos\omega t$ で上下するだけです（$x=0$ では振幅 $A$、$x=\pi/(2q)$ ではいつも 0、$x=\pi/q$ では振幅 $A$ で、$x=0$ と逆向きに動く）。山の位置が動かない波で、**定常波**といいます。実は、$\cos(qx)\cos(\omega t)=\frac12[\cos(qx-\omega t)+\cos(qx+\omega t)]$ なので、右へ進む波と左へ進む波の和です。これを詳しく調べるのが、第10回「波の重ね合わせと定常波（弦の振動）」です。

### 例題2の解答

```python
y_sym2 = sp.exp(-xs ** 2)
exact2 = float(sp.diff(y_sym2, xs, 2).subs(xs, 0.5))        # 2階微分の厳密な値
y_fn = lambda z: np.exp(-z ** 2)
print(f"厳密な値 = {exact2:.6f}")
prev = None
for a_ in [0.4, 0.2, 0.1, 0.05]:
    sd = (y_fn(0.5 + a_) - 2 * y_fn(0.5) + y_fn(0.5 - a_)) / a_ ** 2
    err = abs(sd - exact2)
    ratio = "" if prev is None else f"（前の差の 1/{prev / err:.2f}）"
    print(f"a = {a_:4.2f}：差分 = {sd:.6f}、差 = {err:.2e} {ratio}")
    prev = err
```

$a$ を半分にすると、差はおよそ 1/4 になります（$a$ の2乗に比例）。これが2階の差分の誤差の大きさで、本文の差分法で $\Delta x$ を半分にすると誤差が約 1/4 になることとつながっています。

### 例題3の解答

```python
print(f"張力を 1.1 倍にしたときの速さの比 = {np.sqrt(1.1):.4f}（約 {(np.sqrt(1.1) - 1) * 100:.1f} % 増える）")
for r in [0.95, 1.0, 1.01]:
    _, y_end, _, _, _ = simulate(r)
    print(f"r = {r}：max|y| = {np.max(np.abs(y_end)):.3e} m")
```

速さは $\sqrt{1.1}\approx1.049$ 倍で、約 4.9 % 速くなります。$v\propto\sqrt T$ なので、張力の変化の約半分です。$r=0.95$ と $r=1.0$ では最大値は 0.010 m（山の高さの半分）のままですが、$r=1.01$ では約 2.8 m（最初の山の高さ 20 mm の約 140 倍）に大きくなり、壊れています。$r=1$ のすぐ上（1 % 超え）で、すでに壊れることが分かります。

次の回：第10回「波の重ね合わせと定常波（弦の振動）」
