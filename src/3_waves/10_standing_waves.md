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

# 教材3「振動と波」第10回　波の重ね合わせと定常波（弦の振動）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/3_waves/10_standing_waves.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

**この回でできるようになること**

- 波動方程式の解を足してもまた解になること（重ね合わせの原理）を確かめ、逆向きに進む同じ正弦波を足すと、動かない点（節）と大きく揺れる点（腹）のある定常波 $2A\sin(qx)\cos(\omega t)$ になることを、SymPy で導いて図で読める
- 両端を固定した弦では、$\sin(qL)=0$ から波長 $\lambda_n=2L/n$、振動数 $f_n=nv/(2L)$ になることを導き、ギターの弦の音の高さ（基本の音と倍音）を計算できる
- 弦をはじいた初めの形（三角形）が、揺れ方（定常波）の足し合わせで表せること、はじく位置で倍音の混じり方が変わることを、数値で確かめられる

**先に済ませておく回**：第9回「波を式で表す（波動方程式、数学：偏微分を急ぎ足で）」（波動方程式、$v=\sqrt{T/\mu}$、差分法を使います）。第7回「振動をばらばらの揺れ方に分ける（数学：行列と固有値を急ぎ足で）」と第8回「たくさんのおもりをつなぐと波になる」の「揺れ方」の話も、思い出しながら読みます。

```python
# 先頭のセル：グラフで日本語を使うための準備
!pip install -q matplotlib-fontja
```

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib_fontja  # 日本語をグラフに出すため
import sympy as sp
from matplotlib import animation
from IPython.display import HTML
```

## 波を足す：重ね合わせの原理

第9回「波を式で表す（波動方程式、数学：偏微分を急ぎ足で）」で、波動方程式

$$
\frac{\partial^2y}{\partial t^2}=v^2\,\frac{\partial^2y}{\partial x^2}
$$

を作りました。この式には、見逃せない性質があります。$y_1(x,t)$ と $y_2(x,t)$ がどちらも解なら、その和 $y_1+y_2$ も解です。理由は簡単で、$\partial/\partial t$ や $\partial/\partial x$ は、和の微分が微分の和になるからです（左辺は $\partial^2y_1/\partial t^2+\partial^2y_2/\partial t^2$、右辺は $v^2(\partial^2y_1/\partial x^2+\partial^2y_2/\partial x^2)$ で、どちらの組も等しいので、和も等しい）。定数 $c_1,c_2$ を掛けて足した $c_1y_1+c_2y_2$ も解です。これを**重ね合わせの原理**といいます。式の中に $y$ が1乗でしか現れない方程式（**線形**な方程式）の性質です。

SymPy で、形を決めていない関数 $f,g$ について確かめます。右へ進む $f(x-vt)$ と左へ進む $g(x+vt)$ の、定数倍の和を代入します。

```python
xs, ts = sp.symbols("x t", real=True)
vv, c1, c2 = sp.symbols("v c_1 c_2", positive=True)
f, g = sp.Function("f"), sp.Function("g")

y_sum = c1 * f(xs - vv * ts) + c2 * g(xs + vv * ts)     # 右へ進む波と左へ進む波の和
residual = sp.diff(y_sum, ts, 2) - vv ** 2 * sp.diff(y_sum, xs, 2)
print("（左辺 - 右辺）=", sp.simplify(residual))
```

0 になるので、どんな $f,g$ でも、和は波動方程式を満たします。

ただし、これが成り立つのは、**波動方程式が成り立つ範囲**、つまりひもの揺れが小さい（傾きが小さい）範囲だけです。第9回で、張力は揺れても変わらないとして線形の式を作りました。大きく揺らすと、ひもが伸びて張力が変わり、式が非線形になって、重ね合わせは（少なくとも、そのままでは）成り立たなくなります。この回は、揺れが小さい範囲で話を進めます。

## 逆向きに進む同じ波を足すと：定常波

重ね合わせの一番大事な例は、同じ振幅・同じ波長の正弦波を、右向きと左向きに1つずつ足したものです。

$$
y_{\text{右}}=A\sin(qx-\omega t),\qquad y_{\text{左}}=A\sin(qx+\omega t)
$$

ここで $q=2\pi/\lambda$ [rad/m] は波数、$\omega=vq$ [rad/s] は角振動数、$A$ [m] は振幅です（第8回・第9回と同じ記号です）。和をとると、和積の公式（$\sin\alpha+\sin\beta=2\sin\frac{\alpha+\beta}2\cos\frac{\alpha-\beta}2$）から、

$$
y=y_{\text{右}}+y_{\text{左}}=2A\sin(qx)\cos(\omega t)
$$

になるはずです。SymPy で確かめます。

```python
A_s, q_s, w_s = sp.symbols("A q omega", positive=True)
y_right = A_s * sp.sin(q_s * xs - w_s * ts)
y_left = A_s * sp.sin(q_s * xs + w_s * ts)

total = sp.expand_trig(y_right + y_left)      # 加法定理で展開する
target = 2 * A_s * sp.sin(q_s * xs) * sp.cos(w_s * ts)
print("和 =", sp.simplify(total))
print("和 - 2A sin(qx) cos(ωt) =", sp.simplify(total - target))
```

差は 0 です。この式の形を見てください。$x$ だけの部分 $\sin(qx)$ と、$t$ だけの部分 $\cos(\omega t)$ の**積**になっています。進む波は $x-vt$ という組み合わせの関数でしたが、これは違います。波が進まず、**その場で伸び縮みする**ように揺れます。これを**定常波**といいます。

- $\sin(qx)=0$ になる場所では、いつでも $y=0$ で、まったく動きません。この点を**節**（ふし）といいます。$qx=m\pi$（$m$ は整数）、つまり $x=m\lambda/2$ で、節は半波長ごとに並びます
- $|\sin(qx)|=1$ になる場所は、一番大きく（振幅 $2A$ で）揺れます。この点を**腹**（はら）といいます。節と節の真ん中です
- 節のあいだのひもは、全部いっしょに上がり、いっしょに下がります（同じ $\cos(\omega t)$ で、位相がそろっています）。隣り合う節のあいだ同士は、逆向きです（$\sin(qx)$ の符号が逆）

これは第7回「振動をばらばらの揺れ方に分ける（数学：行列と固有値を急ぎ足で）」の**揺れ方**（基準振動）そのものです。揺れ方とは、全部のおもりが同じ角振動数で、形を保ったまま上下する動きでした。$\sin(qx)\cos(\omega t)$ は、形 $\sin(qx)$ が時間とともに $\cos(\omega t)$ の倍率で伸び縮みする動きで、まさにその形をしています。

数で見ます。$\lambda=1.0$ m、$v=2.0$ m/s、$A=5$ mm（作った値）として、1周期 $T_p=\lambda/v=0.5$ s のあいだの、ひもの形を重ねて描きます。

```python
A_amp = 0.005        # 進む波1本ぶんの振幅 [m]（作った値）
lam = 1.0            # 波長 [m]
v_w = 2.0            # 波の速さ [m/s]
q_w = 2 * np.pi / lam           # 波数 [rad/m]
w_w = v_w * q_w                 # 角振動数 [rad/s]
period = 2 * np.pi / w_w        # 周期 [s]

x = np.linspace(0, 2.0, 400)    # 位置 [m]（波長 2 つぶん）
fig, ax = plt.subplots(figsize=(9, 4))
for k in range(0, 9):
    t_k = k * period / 8
    y_k = A_amp * np.sin(q_w * x - w_w * t_k) + A_amp * np.sin(q_w * x + w_w * t_k)
    ax.plot(x, y_k * 1000, color=plt.cm.viridis(k / 9), label=f"t = {t_k:.3f} s")
ax.plot(x, 2 * A_amp * 1000 * np.sin(q_w * x), "k:", lw=1)          # 包み（最大の形）
ax.plot(x, -2 * A_amp * 1000 * np.sin(q_w * x), "k:", lw=1)
ax.set_xlabel("位置 x [m]")
ax.set_ylabel("ずれ y [mm]")
ax.set_title("定常波：1周期のあいだのひもの形（点線は最大の形）")
ax.legend(fontsize=7, ncol=3)
plt.show()

print(f"周期 = {period:.2f} s、節の間隔 = λ/2 = {lam / 2:.2f} m")
print("節の位置 [m]：", [m * lam / 2 for m in range(0, 5)])
print(f"腹の振幅 = 2A = {2 * A_amp * 1000:.0f} mm")
```

形はいつも $\sin(qx)$ の形のままで、$x=0,\,0.5,\,1.0,\,1.5,\,2.0$ m の節は、まったく動きません。節のあいだの腹は、最大 $2A=10$ mm まで揺れます。

動きでも見てみましょう。短いアニメーションです（重くならないよう、コマ数を少なくしています）。

```python
fig, ax = plt.subplots(figsize=(7, 3))
line, = ax.plot(x, np.zeros_like(x) * 1000)
ax.plot(x, 2 * A_amp * 1000 * np.sin(q_w * x), "k:", lw=0.8)
ax.plot(x, -2 * A_amp * 1000 * np.sin(q_w * x), "k:", lw=0.8)
ax.set_ylim(-12, 12)
ax.set_xlabel("位置 x [m]")
ax.set_ylabel("ずれ y [mm]")

def update(frame):
    t_f = frame * period / 40
    line.set_ydata(2 * A_amp * 1000 * np.sin(q_w * x) * np.cos(w_w * t_f))
    return (line,)

anim = animation.FuncAnimation(fig, update, frames=40, interval=50, blit=True)
plt.close(fig)
HTML(anim.to_jshtml())
```

節が動かず、腹だけが上下する様子が見えます。

### やってみよう

右向きの波の振幅を $A$、左向きの波の振幅を $0.5A$ に変えて、足してみましょう（上のグラフのコードの `y_k` を書き換えます）。節は完全には止まらなくなります。完全な定常波にならないのは、なぜでしょうか。

## 両端を固定した弦：許される波長

ギターの弦は、両端（ネックの先のほうで弦を支えるナットと、胴の上で弦を止めているブリッジ）で固定されています。長さ $L$ [m] の弦で、$x=0$ と $x=L$ を固定すると、どんな波が弦の上にいられるでしょうか。

波が弦の端に着くと、固定端で反射して、逆向きに戻ってきます（反射の話は、第12回「波の反射と屈折」で詳しくやります。ここでは、固定端が $y=0$ を保つように反射して戻る、ということだけ使います）。固定端で反射すると、上向きの山は下向きの谷になって戻ります（向きが逆になります。第8回「たくさんのおもりをつなぐと波になる」で、壁に当たった揺れの色が反転したのと同じです）。すると弦の上には、右向きの波と左向きの波が両方あって、その和が定常波になります。そこで、定常波 $y=2A\sin(qx)\cos(\omega t)$ に、固定の条件（端で $y=0$）を課します。

- $x=0$ では $\sin 0=0$ なので、いつでも満たされます（$\sin(qx)$ の形を選んだ理由です。$\cos(qx)$ の形では $x=0$ で 0 になりません）
- $x=L$ で $y=0$ になるには $\sin(qL)=0$、つまり $qL=n\pi$（$n=1,2,3,\dots$）でなければなりません

$q=2\pi/\lambda$ を入れると、

$$
\frac{2\pi L}{\lambda_n}=n\pi\quad\Longrightarrow\quad
\lambda_n=\frac{2L}{n},\qquad
f_n=\frac{v}{\lambda_n}=n\,\frac{v}{2L}\qquad(n=1,2,3,\dots)
$$

です。弦の長さの中に、**半波長がちょうど $n$ 個**入る波だけが許されます。振動数 $f_n$ [Hz] は $f_1=v/(2L)$ の整数倍になります。$n=1$ を**基本振動**（基本の音）、$n=2,3,\dots$ を**倍音**（$n$ 倍音、または第 $n$ 倍音）といいます。第7回・第8回の言葉でいうと、$n$ 番目の揺れ方です。

第9回「波を式で表す」の最後で、「ギターの弦の基本の音の振動数 $v/(2L)$ は、第10回で定常波から確かめる」と予告しました。$f_1=v/(2L)$ は、上の式の $n=1$ です。波が弦を1往復する時間 $2L/v$ の逆数ということで、第9回で調べた値と同じです。

第9回の1弦の値（直径 0.254 mm、鋼の密度 7850 kg/m³、長さ $L=0.648$ m、張力 72 N。鋼の密度は概数、ほかは作った値）で、最初の5つを計算します。

```python
import math

rho_steel = 7850.0        # 鋼の密度 [kg/m^3]（概数）
d_string = 0.254e-3       # 弦の直径 [m]（作った値）
L_string = 0.648          # 弦の振動する部分の長さ [m]（作った値）
T_string = 72.0           # 弦の張力 [N]（作った値）

mu_string = rho_steel * math.pi * (d_string / 2) ** 2     # 線密度 [kg/m]
v_string = np.sqrt(T_string / mu_string)                   # 波の速さ [m/s]
print(f"線密度 μ = {mu_string * 1000:.3f} g/m、波の速さ v = {v_string:.0f} m/s")

for n in range(1, 6):
    lam_n = 2 * L_string / n                # 波長 [m]
    f_n = n * v_string / (2 * L_string)      # 振動数 [Hz]
    print(f"n = {n}：波長 = {lam_n:.4f} m、振動数 = {f_n:7.1f} Hz")
```

基本の音は約 328 Hz です（ギターの1弦の音 E4 は約 329.6 Hz で、張力などを「作った値」にしているため、少しずれています）。倍音は、その約 2、3、4、5 倍で、約 657、985、1313、1641 Hz です。ここで、基本の音の2倍の振動数の音は、1オクターブ上の音です。

形を描きます。$n=1$ から 4 までの $\sin(n\pi x/L)$ です。

```python
xx = np.linspace(0, L_string, 400)
fig, axes = plt.subplots(4, 1, figsize=(7, 7), sharex=True)
for n, ax in zip(range(1, 5), axes):
    ax.plot(xx, np.sin(n * np.pi * xx / L_string), color="C0")
    ax.plot(xx, -np.sin(n * np.pi * xx / L_string), color="C0", alpha=0.3)    # 半周期後の形
    ax.axhline(0, color="k", lw=0.5)
    ax.set_ylabel("形")
    ax.set_title(f"n = {n}（半波長が {n} 個、節は両端を入れて {n + 1} 個）、f = {n * v_string / (2 * L_string):.0f} Hz", fontsize=9)
axes[-1].set_xlabel("位置 x [m]（両端が固定）")
plt.tight_layout()
plt.show()
```

### 第8回の揺れ方と同じ形

第8回「たくさんのおもりをつなぐと波になる」では、壁に固定された N 個のおもりの列の $n$ 番目の揺れ方が $\sin(n\pi j/(N+1))$（$j$ は何番目のおもりか）の形で、角振動数が $\omega_n=2\sqrt{k/m}\,\sin\frac{n\pi}{2(N+1)}$ でした。$j\,a$ を位置 $x$、$(N+1)a$ を長さ $L$ と思えば、$\sin(n\pi x/L)$ で、**いま求めた定常波と同じ形**です。おもりを細かく（N を大きく）すると、角振動数も、$\omega_n=2\pi f_n=n\pi v/L$ に近づくはずです。第8回のおもりの列の値（$m=0.50$ kg、$k=2.0$ N/m、$a=0.10$ m、作った値）で確かめます。

```python
m_c, k_c, a_c = 0.50, 2.0, 0.10      # 第8回のおもりの列（作った値）
v_c = a_c * np.sqrt(k_c / m_c)       # 長波長の波の速さ [m/s]
for N in [5, 20, 100, 1000]:
    L_c = (N + 1) * a_c                                        # 壁のあいだの長さ [m]
    ratios = []
    for n in [1, 2, 3]:
        omega_chain = 2 * np.sqrt(k_c / m_c) * np.sin(n * np.pi / (2 * (N + 1)))   # おもりの列の公式 [rad/s]
        omega_string = n * np.pi * v_c / L_c                                       # 連続した弦の公式 [rad/s]
        ratios.append(omega_chain / omega_string)
    print(f"N = {N:4d}：（おもりの列 / 弦の式）の比 n=1,2,3 = {np.round(ratios, 4)}")
```

N が大きいほど、比が 1 に近づきます。N=5 の $n=3$ では、波長（$2L/3=0.4$ m）がおもりの間隔 0.1 m の4倍しかなく、1 から1割ずれます（第8回の分散関係が直線から外れるところです）。連続した弦は、おもりの間隔が 0 の極限なので、どの $n$ でも $\omega_n=n\pi v/L$ が成り立ちます。おもりの列の「N 個の揺れ方」が、弦では「無限個の揺れ方（$n=1,2,3,\dots$）」になる、という見方もできます。

## 弦をはじくと：揺れ方の足し合わせ

ギターの弦は、指かピックで、真ん中や端の方を引っ張って放すと鳴ります。この初めの形は、$\sin(qx)$ のような滑らかな正弦波ではなく、**三角形**です。ところが、定常波は $\sin(n\pi x/L)$ の形をした揺れ方しかありません。三角形は、どう揺れるのでしょうか。

第7回の考え方を思い出します。一般の初めの形は、揺れ方（基準振動）の足し合わせで表せて、あとはそれぞれの揺れ方が自分の角振動数で振動するのを足せば、その後の動きが分かりました。弦でも同じです。波動方程式は線形で、$\sin(n\pi x/L)\cos(\omega_nt)$ はどれも解（かつ両端で 0）なので、その和

$$
y(x,t)=\sum_{n=1}^{\infty}b_n\,\sin\!\left(\frac{n\pi x}{L}\right)\cos(\omega_nt),\qquad\omega_n=\frac{n\pi v}{L}
$$

も解です。$t=0$ では $y(x,0)=\sum b_n\sin(n\pi x/L)$ で、これが初めの形です（初めは静止、つまり $\partial y/\partial t=0$ としています。$\cos$ の形にしたのはそのためです）。

初めの形を弦の端から距離 $d$ [m] の点で高さ $h$ [m] まで引っ張った三角形にしたときの係数は、

$$
b_n=\frac{2hL^2}{n^2\pi^2\,d\,(L-d)}\,\sin\!\left(\frac{n\pi d}{L}\right)
$$

になることが知られています。導き方は第11回「音を正弦波に分ける（数学：フーリエ級数）」の話題なので、ここでは**結果だけ使います**。ただし、正しいかどうかは、数値の積分で確かめられます。$\sin(n\pi x/L)$ どうしは、違う $n$ では直交する（$\int_0^L\sin\frac{m\pi x}L\sin\frac{n\pi x}L\,dx=0$）ので、初めの形 $y_0(x)$ に $\sin(n\pi x/L)$ を掛けて積分すると、$b_n=\frac2L\int_0^Ly_0(x)\sin\frac{n\pi x}Ldx$ で係数が取り出せます（これも結果だけ使います）。

```python
h_pluck = 0.003          # はじいた点の高さ [m]（作った値）
x_grid = np.linspace(0, L_string, 20001)

def triangle(x, p):
    """弦の端から p L の点を h_pluck まで引っ張った三角形の形 [m]（p は 0〜1 の割合）"""
    d_ = p * L_string
    return np.where(x < d_, h_pluck * x / d_, h_pluck * (L_string - x) / (L_string - d_))

def coef_formula(n, p):
    """結果の式で出した b_n [m]"""
    d_ = p * L_string
    return 2 * h_pluck * L_string ** 2 / (n ** 2 * np.pi ** 2 * d_ * (L_string - d_)) * np.sin(n * np.pi * p)

def coef_integral(n, p):
    """数値の積分で出した b_n [m]"""
    return 2 / L_string * np.trapezoid(triangle(x_grid, p) * np.sin(n * np.pi * x_grid / L_string), x_grid)

for p in [0.5, 0.2]:
    print(f"弦の長さの {p} の位置ではじく")
    for n in range(1, 7):
        print(f"  n = {n}：積分 = {coef_integral(n, p) * 1000:8.4f} mm、式 = {coef_formula(n, p) * 1000:8.4f} mm")
```

積分と式の値が、表示した桁まで一致しています。真ん中（$p=0.5$）ではじいたときは、$n=2,4,6$ の係数が 0 です（理由は次の節で考えます）。$p=0.2$ のときは、表示した $n=1\sim6$ の中では $n=5$ だけが 0 です。

足し合わせで三角形が戻るかを見ます。$n$ を何番目まで足すかを変えます。

```python
p = 0.2
fig, axes = plt.subplots(1, 3, figsize=(13, 3.5), sharey=True)
for ax, n_max in zip(axes, [1, 3, 40]):
    approx = sum(coef_formula(n, p) * np.sin(n * np.pi * x_grid / L_string) for n in range(1, n_max + 1))
    ax.plot(x_grid, triangle(x_grid, p) * 1000, "k--", label="初めの形（三角形）")
    ax.plot(x_grid, approx * 1000, label=f"n = 1〜{n_max} の和")
    ax.set_xlabel("位置 x [m]")
    ax.legend(fontsize=8)
axes[0].set_ylabel("ずれ y [mm]")
plt.tight_layout()
plt.show()

approx40 = sum(coef_formula(n, p) * np.sin(n * np.pi * x_grid / L_string) for n in range(1, 41))
print(f"n = 40 まで足したときの、三角形との差の最大 = {np.max(np.abs(approx40 - triangle(x_grid, p))) * 1000:.3f} mm（高さ {h_pluck * 1000:.0f} mm に対して）")
```

1つだけ（$n=1$）では、三角形に似てはいても、とんがった頂点は出ません。3つでかなり近づき、40 個では、とがった頂点のまわりの小さな差（約 0.05 mm）が残るだけです。**とがった形を作るには、細かいうねり（大きい $n$）がたくさん要る**ことが分かります。

### 弦の動きを足し合わせで作る

足し合わせた式 $y(x,t)=\sum b_n\sin(n\pi x/L)\cos(\omega_nt)$ で、時間が進んだ形を描きます。第9回「波を式で表す」で作った差分法でも同じ弦を解いて、2つが一致するかを確かめます。差分法は、第9回の式 $y_j^{n+1}=2y_j^n-y_j^{n-1}+r^2(\cdots)$ を、そのまま使います（刻みは $r=1$ に近い値、$\Delta x=L/648$）。

```python
def string_modes(x, t, p, n_max=60):
    """揺れ方（定常波）を n_max 個足した弦の形 [m]"""
    return sum(coef_formula(n, p) * np.sin(n * np.pi * x / L_string) * np.cos(n * np.pi * v_string * t / L_string)
               for n in range(1, n_max + 1))

def string_fd(p, t_end, nx=649, r=0.9):
    """差分法（第9回と同じ式）で、初めは静止の三角形の弦を t_end [s] まで解く"""
    X = np.linspace(0, L_string, nx)
    dx = X[1] - X[0]
    dt = r * dx / v_string
    nt = int(round(t_end / dt))
    y_prev = triangle(X, p)
    y_now = y_prev.copy()
    y_now[1:-1] = y_prev[1:-1] + 0.5 * r ** 2 * (y_prev[2:] - 2 * y_prev[1:-1] + y_prev[:-2])
    for n_step in range(1, nt):
        y_next = np.zeros_like(y_now)
        y_next[1:-1] = (2 * y_now[1:-1] - y_prev[1:-1]
                        + r ** 2 * (y_now[2:] - 2 * y_now[1:-1] + y_now[:-2]))
        y_prev, y_now = y_now, y_next
    return X, y_now, nt * dt

p = 0.2
period1 = 2 * L_string / v_string          # 基本振動の周期 [s]
fig, axes = plt.subplots(1, 4, figsize=(15, 3.3), sharey=True)
for ax, frac in zip(axes, [0.0, 0.1, 0.25, 0.5]):
    t_target = frac * period1
    X_fd, y_fd, t_real = string_fd(p, t_target) if frac > 0 else (x_grid, triangle(x_grid, p), 0.0)
    ax.plot(x_grid, string_modes(x_grid, t_real, p) * 1000, label="足し合わせ")
    ax.plot(X_fd, y_fd * 1000, "k--", lw=1, label="差分法")
    ax.set_title(f"t = {frac} × 基本の周期（{t_real * 1000:.2f} ms）", fontsize=9)
    ax.set_xlabel("位置 x [m]")
    if frac > 0:
        err = np.max(np.abs(np.interp(x_grid, X_fd, y_fd) - string_modes(x_grid, t_real, p)))
        print(f"t = {t_real * 1000:.3f} ms：差分法と足し合わせの差の最大 = {err * 1000:.3f} mm")
axes[0].set_ylabel("ずれ y [mm]")
axes[0].legend(fontsize=8)
plt.tight_layout()
plt.show()
```

実線（足し合わせ）と破線（差分法）は、高さ 3 mm に対して、差は約 0.01 mm（図では見分けがつかない大きさ）で重なります（残る差は、足し合わせを 60 個で打ち切ったことと、差分法の刻みが有限なことによります。刻みを小さく、$n$ を大きくすると、さらに近づきます）。初めの三角形の頂点（角）は、2つの角に分かれて右と左へ進みます。2つの角のあいだはまっすぐな線で、その傾きは、初めの三角形の左の辺と右の辺の傾きの平均です（第9回のダランベールの解 $\frac12y_0(x-vt)+\frac12y_0(x+vt)$ から分かります）。真ん中（$p=0.5$）ではじいたときは、平均が 0 なので平らになり、台形のような形になります。この図の $p=0.2$ では、平らにはならず、傾いた線になります。角は両端で反射して戻ってきます（2枚目の図は、左へ進んだ角がちょうど左端に着いた時刻なので、角が1つに見えます）。基本振動の周期を $T_1=1/f_1=2L/v$（コードの `period1`）とすると、時間が $T_1/2$ 進んだとき、形は上下が逆になり、左右も入れ替わった三角形（頂点が $x=0.8L$ の所）になります（足し合わせの式で $t=T_1/2$ とおくと $\cos(n\pi)=(-1)^n$ になることから確かめられます）。

## はじく位置で、音色が変わる

係数 $b_n$ の大きさは、その揺れ方（倍音）の強さを表します。はじく位置を変えて、各倍音の係数 $|b_n|$ を比べます。

```python
n_all = np.arange(1, 13)
fig, axes = plt.subplots(1, 3, figsize=(13, 3.5), sharey=True)
for ax, p in zip(axes, [0.5, 0.2, 0.1]):
    coefs = np.array([abs(coef_formula(n, p)) for n in n_all]) * 1000
    ax.bar(n_all, coefs)
    ax.set_title(f"弦の長さの {p} の位置ではじく")
    ax.set_xlabel("倍音の番号 n")
    ax.set_xticks(n_all)
    print(f"p = {p}：|b_n| [mm]（n = 1〜8）=", np.round(coefs[:8], 3))
axes[0].set_ylabel("係数の大きさ |b_n| [mm]")
plt.tight_layout()
plt.show()
```

- 真ん中（$p=0.5$）：$n=2,4,6,\dots$（偶数番）の倍音が出ません（この回の理想的な弦では。実際の弦は、指やピックの幅や弦の硬さのため、少しは出ます）。$\sin(n\pi\cdot0.5)$ が、$n$ が偶数のとき 0 になるからです。偶数番の揺れ方は、弦の真ん中が節です。真ん中をはじけば、節の場所を引っ張ることになるので、揺れが起こりません。出てくる倍音は $n=1,3,5,\dots$ だけで、丸みのある、こもった音になります
- 端に近い（$p=0.2,\,0.1$）：高い倍音まで強く残ります。倍音が多く混ざった、明るくとがった音になります。ギターをブリッジ（胴の上で弦を止めている台）の近くではじくと、硬くきらきらした音がし、12 フレットの上あたり（弦の真ん中、$p=0.5$ に近い）をはじくと、柔らかい音がします

一般に、$n$ 番目の揺れ方の節の場所（弦を $n$ 等分する点）をはじくと、その倍音は出ません。$p=0.2$ で $n=5$ が 0 だったのは、$p=1/5$ が、5 倍音の節（5等分の点）だからです。

音の高さ（基本の振動数）は、はじく位置を変えても同じで、**混ざる倍音の割合だけが変わります**。これが、同じ高さの音でも、楽器やはじき方で音色が違う理由の1つです。ある音をいくつかの正弦波に分ける方法は、次の第11回「音を正弦波に分ける（数学：フーリエ級数）」で扱います。この回の $b_n$ の式は、その簡単な場合です。

### やってみよう

`coef_formula(n, p)` の $p$ を 0.25、1/3 に変えて、0 になる倍音の番号を調べましょう。そのとき弦を何等分した点をはじいていることになるでしょうか。

## 実例：ギターのフレット、管楽器、電子レンジ

### ギターのフレットを押す

ギターで、フレットの位置の弦を指で押さえると、弦の振動する部分の長さ $L$ が短くなります。$f_1=v/(2L)$ で、$v$（張力と線密度で決まる）は同じなので、**$L$ が短いほど、音が高く**なります。$L$ が半分になれば、振動数は 2 倍（1オクターブ上）です。ギターの 12 フレットは、弦のちょうど真ん中にあって、開放弦（押さえない弦）の 1 オクターブ上の音になります。

半音ずつ上げるには、振動数を $2^{1/12}$ 倍（約 1.0595 倍）ずつ上げます（12 回で 2 倍、平均律）。長さは $L/2^{k/12}$ になるので、$k$ 番目のフレットの位置（ナットから）は $L\,(1-2^{-k/12})$ です。第9回の弦（$L=0.648$ m）で計算します。

```python
for k in [1, 2, 5, 7, 12]:
    L_k = L_string / 2 ** (k / 12)                 # k 番目のフレットを押さえたときの長さ [m]
    f_k = v_string / (2 * L_k)                      # 基本の振動数 [Hz]
    print(f"{k:2d} フレット：ナットから {(L_string - L_k) * 100:5.2f} cm、振動数 = {f_k:6.1f} Hz（開放弦の {f_k / (v_string / (2 * L_string)):.4f} 倍）")
```

12 フレットは、ナットから 32.4 cm（弦の長さの半分）で、振動数は開放弦の 2 倍です。フレットの間隔が、ナットから離れるほど狭くなっているのは、長さを割合（$2^{-1/12}$ 倍）で縮めるためです。

### 管楽器

笛やクラリネットの中の空気（気柱）にも、定常波ができます。音の波も波動方程式に従う（第9回）ので、同じ考え方が使えます。違うのは端の条件です。ここでの節・腹は、空気の揺れ（空気が前後に動く幅）についてのものです。端が閉じている所では、空気が動けないので、そこが節になります（弦の固定端に当たる）。端が開いている所は、空気が大きく動けるので、腹になります。両端が開いた管（開管、フルートなど）では、両端が腹で、$\lambda_n=2L/n$（$n=1,2,3,\dots$）と、弦と同じ式です。片端が閉じた管（閉管、クラリネットがこれに近い）では、閉じた端が節、開いた端が腹なので、管の長さに4分の1波長の奇数個が入り、$\lambda_n=4L/(2n-1)$ になります。振動数は $f=v/\lambda$ で、基本の音の 1、3、5、… 倍の奇数倍だけが出ます（$v$ は音速で、気温 20 °C で約 343 m/s）。同じ長さなら、閉管の基本の音は開管の半分の振動数（1オクターブ低い音）です。ただし、これは簡単にした話です。実際の管では、開いた端の腹は管の口より少し外にずれる（**開口端補正**といい、ずれは管の半径の 0.6 倍くらい）ので、波長は $L$ から出した値より少し長くなります。

### 電子レンジの中の定常波

電子レンジは、周波数 2.45 GHz（$2.45\times10^9$ Hz）の電磁波（マイクロ波）で食べ物を温めます。真空中の光速 $c=2.998\times10^8$ m/s（`scipy.constants` の値）から、空気中でもほぼ同じとして、波長は

$$
\lambda=\frac cf
$$

です。計算します。

```python
from scipy import constants

f_mw = 2.45e9                              # マイクロ波の周波数 [Hz]
lam_mw = constants.c / f_mw                # 波長 [m]
print(f"波長 = {lam_mw * 100:.2f} cm、節どうしの間隔 = λ/2 = {lam_mw * 50:.2f} cm")
```

波長は約 12.2 cm、節と節の間隔は約 6.1 cm です。電子レンジの中は、金属の壁でできた箱なので、壁でマイクロ波が反射し、行ったり来たりする波が重なって、定常波ができます（金属の壁の所では、壁に沿う向きの電場が 0 になるので、固定端に当たります）。電場の節の場所ではほとんど温まらず、腹の場所では強く温まります。そのため、加熱にむらができます。電子レンジの皿の下にターンテーブルがあるのは、食べ物を回して、節と腹の位置を通り抜けさせ、むらを減らすためです（電波をかき混ぜる羽根を付けた機種もあります）。皿を外して、板チョコやとろけるチーズを置いて短時間温めると、とけた所が約 6 cm（$\lambda/2$）おきに並ぶ、という実験が知られています。ただし、電子レンジの中は、前後・左右・上下の3つの向きに反射する**3次元の定常波**で、腹と節は1本の線の上に等間隔に並ぶのではなく、箱の大きさで決まる複雑な模様になります。とけた所の間隔は、いつもちょうど 6 cm になるとは限りません（目安です）。電磁波の話は、教材4「電磁気学」で扱います。

## 例題

### 例題1

長さ $L=0.65$ m の弦に、$v=300$ m/s の波が伝わります（作った値）。基本の振動数 $f_1$ と、第3倍音（$n=3$）の波長と振動数を求めましょう。張力を 2 倍にすると、基本の振動数は何倍になりますか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。両端を固定した弦で、半波長が n 個入る条件から、波長と振動数を出す式の立て方を知りたいです。」

### 例題2

SymPy で、定常波 $y=A\sin(qx)\cos(\omega t)$ が波動方程式を満たす条件を求めましょう（左辺 − 右辺を `sp.simplify` して 0 になる $\omega$ を `sp.solve` で出します）。それは、進む波 $A\sin(qx-\omega t)$ で出てくる条件と同じでしょうか。また、第9回の例題1の $A\cos(qx)\cos(\omega t)$ との違い（節の位置）を、ことばで説明しましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。sin(q x) cos(ω t) の t と x についての2階微分を SymPy で作って、波動方程式に入れる方法を知りたいです。」

### 例題3

この回の三角形（$L=0.648$ m、$h=3$ mm、$p=0.2$）で、基本の音（$n=1$）と第2倍音（$n=2$）、第3倍音（$n=3$）の係数の比 $|b_2|/|b_1|$、$|b_3|/|b_1|$ を求めましょう。次に、$p=0.2$ のときの $|b_n|$ が、$n$ が大きくなるとどう減っていくかを、$n=1\sim20$ で棒グラフにします（減り方は $1/n^2$ に近いでしょうか）。さらに、$p=0.5$ で、$|b_n|n^2$ を $n=1,3,5,7$ について計算して、何が分かるか考えましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。coef_formula の式を n について数え上げて、|b_n| を棒グラフにしてから、n の2乗を掛けた値と比べる流れを知りたいです。」

## この回のポイント

- 波動方程式は線形なので、解を足しても解になる（重ね合わせの原理）。成り立つのは、揺れが小さい範囲だけ
- 逆向きの同じ波を足すと、節と腹が動かない定常波 $2A\sin(qx)\cos(\omega t)$ ができる。両端を固定した長さ $L$ の弦では、$\lambda_n=2L/n$、$f_n=nv/(2L)$（倍音）の揺れ方だけが許され、第7回・第8回の揺れ方と同じ形になる
- 弦をはじいた初めの形は、揺れ方の足し合わせで表せて、はじく位置で倍音の混ざり方が変わる。ギターのフレット、管楽器、電子レンジ（波長約 12 cm）の加熱むらも、同じ定常波の考え方で分かる

## 解答

### 例題1の解答

```python
L_ex, v_ex = 0.65, 300.0                  # 弦の長さ [m]、波の速さ [m/s]（作った値）
f1 = v_ex / (2 * L_ex)                     # 基本の振動数 [Hz]
lam3 = 2 * L_ex / 3                        # 第3倍音の波長 [m]
f3 = 3 * f1                                # 第3倍音の振動数 [Hz]
print(f"f1 = {f1:.1f} Hz、n = 3：波長 = {lam3:.4f} m、振動数 = {f3:.1f} Hz")
print(f"張力を 2 倍にしたときの基本の振動数の倍率 = {np.sqrt(2):.4f}（v ∝ √T）")
```

基本の振動数は約 230.8 Hz、第3倍音の波長は約 0.433 m（$L$ の 2/3）、振動数は約 692.3 Hz（基本の3倍）です。張力 $T$ を2倍にすると、$v=\sqrt{T/\mu}$ が $\sqrt2$ 倍になり、$f_1$ も約 1.414 倍です。

### 例題2の解答

```python
y_st = A_s * sp.sin(q_s * xs) * sp.cos(w_s * ts)
residual = sp.simplify(sp.diff(y_st, ts, 2) - vv ** 2 * sp.diff(y_st, xs, 2))
print("（左辺 - 右辺）=", residual)
print("0 になる ω：", sp.solve(sp.Eq(w_s ** 2, vv ** 2 * q_s ** 2), w_s))
```

左辺 − 右辺は $A(v^2q^2-\omega^2)\sin(qx)\cos(\omega t)$ の形で、0 になる条件は $\omega=vq$ です。進む波 $A\sin(qx-\omega t)$ と同じ条件です。どちらも、波動方程式を満たす解で、波長と振動数の関係は同じです。$A\cos(qx)\cos(\omega t)$ とは、$x$ の形が $\sin$ か $\cos$ かの違いで、節の位置が違います。$\sin(qx)$ では $x=0$ が節で、固定端に合います。$\cos(qx)$ では、$x=0$ は腹（最大に揺れる）で、$x=\pi/(2q)$ が節です。管楽器の開いた端のような、自由に動ける端に合います。

### 例題3の解答

```python
p = 0.2
b = {n: abs(coef_formula(n, p)) for n in range(1, 21)}
print(f"|b2|/|b1| = {b[2] / b[1]:.4f}、|b3|/|b1| = {b[3] / b[1]:.4f}")

fig, ax = plt.subplots(figsize=(6, 3.5))
ax.bar(list(b.keys()), np.array(list(b.values())) * 1000)
ax.set_xlabel("倍音の番号 n")
ax.set_ylabel("係数の大きさ |b_n| [mm]")
ax.set_xticks(range(1, 21, 2))
plt.show()

for n in [1, 3, 5, 7]:
    print(f"p = 0.5、n = {n}：|b_n| n^2 = {abs(coef_formula(n, 0.5)) * n ** 2 * 1000:.4f} mm")
```

$|b_2|/|b_1|\approx0.40$（0.4045）、$|b_3|/|b_1|\approx0.18$（0.1798） です。$|b_n|$ は、$1/n^2$ に比例する大きさの中に、$|\sin(n\pi p)|$ の上がり下がりが乗った形で減っていきます（$n=5$ が 0 になるのは、$p=1/5$ のため）。$p=0.5$ では、$|b_n|n^2$ が 2.4317 mm で一定です（$|\sin(n\pi/2)|=1$ のため）。つまり奇数番の倍音は、ちょうど $1/n^2$ で減ります。三角形は角があるので、倍音は $1/n^2$ で、ゆっくり減ります。滑らかな形ほど、倍音は速く減ります。

次の回：第11回「音を正弦波に分ける（数学：フーリエ級数）」
