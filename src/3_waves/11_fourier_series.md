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

# 教材3「振動と波」第11回　音を正弦波に分ける（数学：フーリエ級数）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/3_waves/11_fourier_series.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

**この回でできるようになること**

- 同じ形を繰り返す波形は、基本の振動数とその整数倍の正弦波・余弦波の足し合わせ（フーリエ級数）で書けることを理解し、正弦波どうしの積の積分（直交性）から係数 $a_n,\,b_n$ の式を導ける
- 矩形波やのこぎり波の係数を、数値の積分と SymPy で求め、項を増やしていくと元の形に近づくこと（角の所の行き過ぎ、ギブズの現象を含む）を図で読める
- 第10回の弦をはじいたときの係数 $b_n$ が、同じ式の弦の場合であることを確かめ、音を鳴らして、音色が倍音の混ざり方で決まることを体験できる。数値の波形からは `np.fft.rfft` で係数を取り出せる

**先に済ませておく回**：第10回「波の重ね合わせと定常波（弦の振動）」（倍音 $f_n=nf_1$、はじいた弦の係数 $b_n$）。第2回「単振動を式で解く（数学：三角関数と複素数で表す）」の $e^{i\omega t}$ も、最後に少しだけ使います。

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
from IPython.display import HTML, Audio, display
```

## 同じ形を繰り返す音

ギターの弦をはじいたとき、笛を吹いたとき、音は同じ形の波形を繰り返しています。1回分の長さ（**周期**）を $T$ [s] とすると、$f(t+T)=f(t)$ です。このように同じ形を繰り返す波形を**周期的な波形**といい、基本の振動数は $f_1=1/T$ [Hz]、角振動数は $\omega=2\pi/T$ [rad/s] です。

第10回「波の重ね合わせと定常波（弦の振動）」で、弦の動きは、$\sin(n\pi x/L)$ の形をした揺れ方（基本の音と、その整数倍の倍音）の足し合わせになることを見ました。この回は、その考え方を**どんな周期的な波形にも使える形**にします。主張は次のとおりです。

> 周期 $T$ の周期的な波形 $f(t)$ は、基本の角振動数 $\omega=2\pi/T$ の整数倍の正弦波と余弦波の足し合わせで書ける
>
> $$f(t)=\frac{a_0}{2}+\sum_{n=1}^{\infty}\Bigl(a_n\cos(n\omega t)+b_n\sin(n\omega t)\Bigr)$$

これを**フーリエ級数**といいます。$a_0/2$ は波形の平均（1周期の平均の高さ）、$a_n,\,b_n$ は $n$ 番目の波（$n$ 倍音）の大きさを決める係数です。「どんな」の正確な条件は数学の話になります（途中で飛んでいる点や角があっても、有限個ならだいじょうぶ、など）。ここでは、**ふつう物理で出てくる波形（なめらかな波、角のある波、飛びのある矩形波など）なら成り立つ**として進めます。

まず、足し合わせで音ができることを、数で見ます。コンピュータでは、波形を、短い一定の間隔の時刻での値の並びとして扱います。この1つ1つの値を**標本**といい、1秒あたりの標本の数を**サンプリング周波数**といいます（下のコードの `sr`）。基本の振動数 $f_1=220$ Hz（ラの音。ピアノの鍵盤のラ（A3）の音）に、倍音を足します。

```python
sr = 22050                                  # 1秒あたりの標本の数（サンプリング周波数）[Hz]
t_audio = np.arange(int(sr * 1.5)) / sr     # 1.5 秒ぶんの時刻 [s]
f1 = 220.0                                  # 基本の振動数 [Hz]

def tone(amps, f_base=f1):
    """amps[k] を (k+1) 倍音の振幅として、正弦波を足した音の波形を返す"""
    y = np.zeros_like(t_audio)
    for k, a in enumerate(amps, start=1):
        y += a * np.sin(2 * np.pi * k * f_base * t_audio)
    return y

pure = tone([1.0])                                   # 基本の音だけ
rich = tone([1.0, 0.5, 0.33, 0.25, 0.2, 0.17])       # 1/n の振幅で6倍音まで

fig, ax = plt.subplots(figsize=(8, 3))
mask = t_audio < 0.02                                # 最初の 20 ms だけ描く
ax.plot(t_audio[mask] * 1000, pure[mask], label="基本の音だけ")
ax.plot(t_audio[mask] * 1000, rich[mask], label="倍音を足した音")
ax.set_xlabel("時刻 t [ms]")
ax.set_ylabel("波形（相対値）")
ax.legend()
plt.show()
```

基本の音だけの波形は滑らかな正弦波ですが、倍音を足した波形は形がくずれます。それでも、4.5 ms（$=1/220$ s）ごとに同じ形を繰り返しています。**周期は基本の音のまま**で、形だけが変わります。音の高さを決めるのは周期（基本の振動数）で、波形の形（倍音の混ざり方）は音色を決めます。音を聞くのは、あとの節でやります。

## 係数の出し方：直交性

逆向きの問題が大事です。**波形 $f(t)$ が与えられたとき、$a_n,\,b_n$ はどう出すのでしょうか。** 手がかりは、第10回で「結果だけ使う」とした**直交性**です。

正弦波どうしを掛けて、1周期で積分します。$x=\omega t$ とおくと、1周期は $x$ が $0$ から $2\pi$ までで、

$$
\int_0^{2\pi}\sin(mx)\sin(nx)\,dx=\begin{cases}0&(m\ne n)\\\pi&(m=n)\end{cases}
$$

です。理由は、積和の公式 $\sin(mx)\sin(nx)=\tfrac12[\cos((m-n)x)-\cos((m+n)x)]$ で、$\cos(kx)$ を1周期で積分すると（$k$ が 0 でない整数のとき）山と谷が打ち消し合って 0 になるからです（$m=n$ では、$\cos(0)=1$ が残って $\pi$ になります）。同じように、$\cos(mx)\cos(nx)$ も $m\ne n$ なら 0、$\sin(mx)\cos(nx)$ はいつでも 0 です。まず数値の積分で確かめ、次に SymPy で確かめます。

```python
tt = np.linspace(0, 1.0, 200001)           # 周期 T = 1 s の1周期 [s]
print("数値の積分（周期 1 s、sin(2πmt) と sin(2πnt) の積）")
for m, n in [(1, 1), (1, 2), (2, 3), (3, 3), (2, 5)]:
    val = np.trapezoid(np.sin(2 * np.pi * m * tt) * np.sin(2 * np.pi * n * tt), tt)
    print(f"  m = {m}, n = {n}：{val:.6f}")
```

同じ番号なら $T/2=0.5$、違う番号なら 0 です（$t$ で積分すると $dt=dx/\omega=\dfrac{T}{2\pi}dx$ なので、$x$ での値 $\pi$ が $\pi\cdot\dfrac{T}{2\pi}=T/2$ になります）。次に SymPy で、番号を文字のまま積分します。

```python
x_s = sp.symbols("x", real=True)
m_s, n_s = sp.symbols("m n", positive=True, integer=True)

print("sin(mx) sin(nx) の積分：", sp.simplify(sp.integrate(sp.sin(m_s * x_s) * sp.sin(n_s * x_s), (x_s, 0, 2 * sp.pi))))
print("cos(mx) cos(nx) の積分：", sp.simplify(sp.integrate(sp.cos(m_s * x_s) * sp.cos(n_s * x_s), (x_s, 0, 2 * sp.pi))))
print("sin(2x) cos(3x) の積分 =", sp.integrate(sp.sin(2 * x_s) * sp.cos(3 * x_s), (x_s, 0, 2 * sp.pi)))
print("sin(3x) cos(3x) の積分 =", sp.integrate(sp.sin(3 * x_s) * sp.cos(3 * x_s), (x_s, 0, 2 * sp.pi)))
```

`Piecewise` は「場合分け」で、$m\ne n$ なら 0、そうでなければ $\pi$ という意味です（$m,n$ を正の整数としているので、$\cos$ の方も同じ形になります）。

ここから係数が取り出せます。フーリエ級数の両辺に $\sin(m\omega t)$ を掛けて、1周期で積分します。

$$
\int_0^Tf(t)\sin(m\omega t)\,dt=\frac{a_0}{2}\underbrace{\int_0^T\sin(m\omega t)\,dt}_{0}+\sum_n\Bigl(a_n\underbrace{\int_0^T\cos(n\omega t)\sin(m\omega t)\,dt}_{0}+b_n\underbrace{\int_0^T\sin(n\omega t)\sin(m\omega t)\,dt}_{n=m\text{ のときだけ }T/2}\Bigr)
$$

右辺は、和の中で $n=m$ の項だけが残るので、$b_m\cdot T/2$ になります。足し合わせた無限個の項を1項ずつ積分してよいか、という数学の問題は、ここでは「ふつうの波形ならよい」として進めます。同じやり方で $\cos(m\omega t)$ を掛ければ $a_m$ が出ます。結果は、

$$
\boxed{\,a_n=\frac2T\int_0^Tf(t)\cos(n\omega t)\,dt,\qquad b_n=\frac2T\int_0^Tf(t)\sin(n\omega t)\,dt\,}\qquad(n=1,2,3,\dots)
$$

で、$a_0=\dfrac2T\int_0^Tf(t)\,dt$ です（フーリエ級数の両辺をそのまま1周期で積分すると、$\sin$ と $\cos$ の項は 0 になり、$\int_0^Tf\,dt=\dfrac{a_0}{2}T$ が残るからです。$a_0/2$ が平均になります）。単位は $f(t)$ と同じです。ことばでいえば、**$f(t)$ が $n$ 番目の正弦波とどれだけ似ているかを、掛けて積分して測っている**のが係数です。似ていれば（同じ向きに動く時間が長ければ）積が正の側に積み上がり、無関係なら打ち消し合って 0 になります。

## 矩形波とのこぎり波の係数

使ってみます。2つの波形を用意します。周期 $T$ で、

- **矩形波**：前半（$0<t<T/2$）が $+1$、後半（$T/2<t<T$）が $-1$。デジタル回路のオン・オフの信号のような形
- **のこぎり波**：$f(t)=1-2t/T$（$0<t<T$）。$+1$ から $-1$ まで一定の割合で下がり、すぐ $+1$ に戻る形。のこぎりの歯のような形

どちらも、数値の積分で $b_n$ を求め、SymPy で式を出します。

```python
T_w = 1.0                                         # 周期 [s]（比べやすいように 1 s にする）
t_w = np.linspace(0, T_w, 400001)
omega_w = 2 * np.pi / T_w

square = np.where(t_w < T_w / 2, 1.0, -1.0)       # 矩形波
saw = 1 - 2 * t_w / T_w                            # のこぎり波

def coef_b(f_vals, n):
    """b_n = (2/T) ∫ f sin(nωt) dt を台形則で計算する"""
    return 2 / T_w * np.trapezoid(f_vals * np.sin(n * omega_w * t_w), t_w)

def coef_a(f_vals, n):
    """a_n = (2/T) ∫ f cos(nωt) dt を台形則で計算する"""
    return 2 / T_w * np.trapezoid(f_vals * np.cos(n * omega_w * t_w), t_w)

print("矩形波：  n, b_n（数値）, 4/(nπ)")
for n in range(1, 8):
    print(f"  {n}  {coef_b(square, n):9.5f}  {4 / (n * np.pi):9.5f}   a_n = {coef_a(square, n):8.1e}")
print("のこぎり波：n, b_n（数値）, 2/(nπ)")
for n in range(1, 6):
    print(f"  {n}  {coef_b(saw, n):9.5f}  {2 / (n * np.pi):9.5f}   a_n = {coef_a(saw, n):8.1e}")
```

矩形波は、偶数番の $b_n$ が 0 で、奇数番は $b_n=\dfrac{4}{n\pi}$ です。$a_n$ はどれも 0 です（表示の 5e-06 や 1e-16 は、数値の積分の誤差です）。のこぎり波は、すべての $n$ で $b_n=\dfrac{2}{n\pi}$ です。SymPy で、$b_n$ の式を文字の $n$ のまま出します。

```python
t_s = sp.symbols("t", positive=True)
Ts = sp.symbols("T", positive=True)
w_s = 2 * sp.pi / Ts

b_square = sp.simplify(2 / Ts * (sp.integrate(sp.sin(n_s * w_s * t_s), (t_s, 0, Ts / 2))
                                  - sp.integrate(sp.sin(n_s * w_s * t_s), (t_s, Ts / 2, Ts))))
b_saw = sp.simplify(2 / Ts * sp.integrate((1 - 2 * t_s / Ts) * sp.sin(n_s * w_s * t_s), (t_s, 0, Ts)))
print("矩形波の b_n =", b_square, "→ n = 1, 2, 3, 4 のとき", [b_square.subs(n_s, k) for k in (1, 2, 3, 4)])
print("のこぎり波の b_n =", b_saw)
```

矩形波は $\dfrac{2(1-(-1)^n)}{n\pi}$ と出ます（積分すると $\cos(n\pi)$ が出て、それが $(-1)^n$ に等しいからです）。$n$ が偶数なら 0、奇数なら $4/(n\pi)$ です。まとめると、

$$
\text{矩形波}=\frac4\pi\Bigl(\sin\omega t+\frac13\sin3\omega t+\frac15\sin5\omega t+\cdots\Bigr),\qquad
\text{のこぎり波}=\frac2\pi\Bigl(\sin\omega t+\frac12\sin2\omega t+\frac13\sin3\omega t+\cdots\Bigr)
$$

です。倍音の強さは、どちらも $1/n$ で減ります。矩形波は、奇数番の倍音だけの音になります。

## 第10回の弦の係数は、同じ式の弦の場合

第10回「波の重ね合わせと定常波（弦の振動）」で、はじいた弦の初めの形 $y_0(x)$ を $\sum_nb_n\sin(n\pi x/L)$ で表し、

$$
b_n=\frac2L\int_0^Ly_0(x)\sin\frac{n\pi x}{L}\,dx
$$

で係数を取り出す、という結果を使いました。これは、この回の式 $b_n=\frac2T\int_0^Tf\sin(n\omega t)\,dt$ の、時間 $t$ を位置 $x$ に変えたものです。対応は次のとおりです。

- 周期 $T$ は、空間の周期 $2L$ に対応する（$\sin(n\pi x/L)$ は、$x$ が $2L$ 進むと元に戻る）。基本の波の「角振動数」にあたるものは $2\pi/(2L)=\pi/L$
- 弦は $0\le x\le L$ にしか無いが、これを $-L\le x\le0$ にも、符号を変えて延長して考える（$y_0(-x)=-y_0(x)$、**奇関数**）と、$\sin$ だけの級数になる。$\cos$ の係数 $a_n$ は、奇関数との積が左右で打ち消し合って 0 になる
- 1周期の積分は、どこから始めても同じなので、$0\sim2L$ の代わりに $-L\sim L$ で積分してよい。奇関数どうしの積（$y_0$ と $\sin$）は偶関数なので、$-L\sim L$ の積分は $0\sim L$ の2倍になる。係数の前の $2/(2L)$ と合わせて、$2/L$ が出る

SymPy で、三角形の初めの形（端から $d$ の点を高さ $h$ まで引っ張る）から、第10回の係数の式が出ることを確かめます。

```python
x_ = sp.symbols("x", positive=True)
L_s, h_s, d_s = sp.symbols("L h d", positive=True)

# 三角形：0〜d は h x / d、d〜L は h (L - x)/(L - d)
b_tri = 2 / L_s * (sp.integrate(h_s * x_ / d_s * sp.sin(n_s * sp.pi * x_ / L_s), (x_, 0, d_s))
                   + sp.integrate(h_s * (L_s - x_) / (L_s - d_s) * sp.sin(n_s * sp.pi * x_ / L_s), (x_, d_s, L_s)))
b_tri = sp.simplify(b_tri)
b_ch10 = 2 * h_s * L_s ** 2 / (n_s ** 2 * sp.pi ** 2 * d_s * (L_s - d_s)) * sp.sin(n_s * sp.pi * d_s / L_s)   # 第10回の式
print("SymPy で出した b_n =", b_tri)
print("第10回の式との差 =", sp.simplify(b_tri - b_ch10))
```

差が 0 になり、第10回の式が出ました。「結果だけ使う」とした式は、直交性と1回の積分から出てくるものでした。$d=L/2$（真ん中）を入れると $\sin(n\pi/2)$ が出て、偶数番が 0 になることも、式から読めます。

## 項を増やすと元の形に近づく

足し合わせの項を、$n=1$ から $N$ まで増やしていくと、元の形に近づく様子を見ます。矩形波を、$N=1,\,3,\,9,\,49$ の場合で描きます。

```python
t_p = np.linspace(-0.75, 0.75, 6001)          # 1周期より少し長く描く [s]（周期 T_w = 1 s）

def square_partial(t, n_max):
    """矩形波のフーリエ級数を n_max 番まで（奇数番だけ）足したもの"""
    y = np.zeros_like(t)
    for n in range(1, n_max + 1, 2):
        y += 4 / (n * np.pi) * np.sin(n * omega_w * t)
    return y

square_exact = np.sign(np.sin(omega_w * t_p))    # 元の矩形波（t = 0 で -1 から +1 へ）

fig, axes = plt.subplots(1, 4, figsize=(15, 3), sharey=True)
for ax, n_max in zip(axes, [1, 3, 9, 49]):
    ax.plot(t_p, square_exact, "k--", lw=1, label="矩形波")
    ax.plot(t_p, square_partial(t_p, n_max), label=f"n = 1〜{n_max} の和")
    ax.set_xlabel("時刻 t [s]")
    ax.legend(fontsize=8, loc="lower right")
axes[0].set_ylabel("波形（相対値）")
plt.tight_layout()
plt.show()
```

足す項が増えるほど、平らな部分は平らに、角は急になります。元の矩形波は、時刻 0 で $-1$ から $+1$ へ飛ぶ形（前半が $+1$）なので、$\sin(n\omega t)$ の足し合わせで描けます。

項を1つずつ増やすアニメーションにします（40 コマ、$n=1$ から 79 まで奇数番を順に足す）。

```python
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.plot(t_p, square_exact, "k--", lw=1)
line, = ax.plot(t_p, square_partial(t_p, 1))
title = ax.set_title("")
ax.set_xlabel("時刻 t [s]")
ax.set_ylabel("波形（相対値）")
ax.set_ylim(-1.5, 1.5)

def update(frame):
    n_max = 2 * frame + 1
    line.set_ydata(square_partial(t_p, n_max))
    title.set_text(f"奇数番の項を n = {n_max} まで足した和")
    return line, title

anim = animation.FuncAnimation(fig, update, frames=40, interval=150, blit=False)
plt.close(fig)
HTML(anim.to_jshtml())
```

同じことを、のこぎり波でも見ます。のこぎり波は、すべての $n$ の項が要ります。

```python
def saw_partial(t, n_max):
    """のこぎり波 f = 1 - 2t/T（0<t<T）のフーリエ級数を n_max 番まで足したもの"""
    y = np.zeros_like(t)
    for n in range(1, n_max + 1):
        y += 2 / (n * np.pi) * np.sin(n * omega_w * t)
    return y

# 上の波形は t = 0 のすぐ後で +1 から始まる。元の形は 1 - 2 (t mod T)/T
saw_exact = 1 - 2 * (t_p % T_w) / T_w
fig, axes = plt.subplots(1, 3, figsize=(12, 3), sharey=True)
for ax, n_max in zip(axes, [1, 3, 20]):
    ax.plot(t_p, saw_exact, "k--", lw=1, label="のこぎり波")
    ax.plot(t_p, saw_partial(t_p, n_max), label=f"n = 1〜{n_max} の和")
    ax.set_xlabel("時刻 t [s]")
    ax.legend(fontsize=8, loc="lower left")
axes[0].set_ylabel("波形（相対値）")
plt.tight_layout()
plt.show()
```

### 角の所の行き過ぎ（ギブズの現象）

矩形波の図で、角（飛びの所）のすぐ横に、とび出した山が見えます。項を増やしても、このとび出しは消えるでしょうか。$N$ を増やして、足し合わせた波形の最大値を調べます。

```python
t_fine = np.linspace(0, 0.25, 400001)            # 飛びの直後から 1/4 周期まで [s]
print("矩形波（高さ ±1、飛びの大きさ 2）を n = N まで足した和の最大値")
for n_max in [5, 19, 99, 499]:
    peak = square_partial(t_fine, n_max).max()
    print(f"  N = {n_max:3d}：最大値 = {peak:.4f}、行き過ぎ = {peak - 1:.4f}（飛びの大きさ 2 の {(peak - 1) / 2 * 100:.2f} %）")
```

最大値は $N$ を増やしても 1 には近づかず、約 1.179 に落ち着きます。行き過ぎは**飛びの大きさの約 9 %**（約 8.95 %）です。$N$ を増やすと、とび出した山の幅は狭くなって飛びの位置に寄っていきますが、高さはほとんど変わりません。これを**ギブズの現象**といいます。飛びのある波形では、足し合わせの和が、飛びの所の近くで元の形を約 9 % 行き過ぎます。「項を増やせば、どの点でも元の形に近づく」こと（飛びの点そのものでは、両側の真ん中の値 0 に近づきます）と、「角の所の最大のずれは 0 に近づかない」ことは、両立します（数学では、最大のずれが 0 になる収束と、点ごとの収束が、別のものだからです。結果として知っておけば十分です）。第10回の三角形のように、角はあっても飛びのない波形では、このとび出しは出ません（第10回の $n=40$ のとき、差は約 0.05 mm でした）。

### やってみよう

`square_partial(t_fine, n_max)` の $n_{\max}$ を 49、199 にして、最大値の位置（`t_fine[np.argmax(...)]`）を調べましょう。位置は、$n_{\max}$ を増やすとどう動きますか。

## 音で聞く：音色は倍音の混ざり方

Colab では、`IPython.display.Audio` で、数値の波形をそのまま音にできます。`Audio(波形, rate=1秒あたりの標本の数)` を最後の行に書くか、`display` で表示すると、再生ボタンが出ます（音量に気をつけてください。この教材の環境で音が出ない場合は、波形の図だけ見ていれば大丈夫です）。

3つの音を作ります。どれも、基本の振動数は 220 Hz で同じです。

1. 基本の音だけ（正弦波）
2. $n=1\sim10$ の倍音を、振幅 $1/n$ で足したもの（のこぎり波に近い音）
3. 矩形波（奇数番の倍音だけ、振幅 $1/n$）

```python
def harmonic_sum(n_list, f_base=f1):
    """n_list の倍音を、振幅 1/n で足した波形を作る"""
    return sum(np.sin(2 * np.pi * n * f_base * t_audio) / n for n in n_list)

y_pure = np.sin(2 * np.pi * f1 * t_audio)
y_saw = harmonic_sum(range(1, 11))
y_square = harmonic_sum(range(1, 22, 2))

for name, y in [("基本の音だけ", y_pure), ("倍音を 1〜10 まで足した音（のこぎり波に近い）", y_saw), ("矩形波（奇数番の倍音だけ）", y_square)]:
    print(name)
    # normalize=False にしないと、Audio が最大の音量に引き伸ばしてしまう。ここでは最大 0.3 に抑える
    display(Audio(y / np.max(np.abs(y)) * 0.3, rate=sr, normalize=False))
```

3つとも同じ高さに聞こえるはずです（基本の振動数が同じだからです）。でも、音色は違います。正弦波は、丸くて、笛のような音。のこぎり波はブザーのような明るくとがった音、矩形波はそれより少しこもった、中空な感じの音になります（どう聞こえるかは、人やスピーカーによって少し違います）。各倍音の強さを棒グラフにします。

```python
fig, axes = plt.subplots(1, 3, figsize=(12, 3), sharey=True)
data = [("基本の音だけ", [1]), ("1〜10 倍音（1/n）", list(range(1, 11))), ("矩形波（奇数番、1/n）", list(range(1, 22, 2)))]
for ax, (name, ns) in zip(axes, data):
    ax.bar(ns, [1 / n for n in ns])
    ax.set_title(name, fontsize=9)
    ax.set_xlabel("倍音の番号 n（振動数は n × 220 Hz）")
axes[0].set_ylabel("振幅（基本の音を 1 とする）")
plt.tight_layout()
plt.show()
```

この棒グラフの横軸が振動数、縦軸が強さになっているものを**スペクトル**といいます。**音色は、スペクトル（どの倍音がどれだけ混ざっているか）で決まります。** 第10回で、はじく位置を変えると倍音の混ざり方が変わって音色が変わったのも、同じことです。

### やってみよう

`harmonic_sum(range(1, 11))` の足す倍音を、`harmonic_sum(range(2, 11, 2))`（偶数番だけ）に変えて、聞いてみましょう。基本の音（220 Hz）が入っていないと、音の高さは何 Hz に聞こえるでしょうか。（足す振動数は 440、880、… Hz で、これは基本の振動数が 440 Hz の音の倍音と同じ組です。波形の周期はいくつになるかも考えてみましょう。）

## 数値の波形から係数を求める：FFT

測定した音の波形から、係数を出したい場面がよくあります。ここまでのように、積分を1つずつ計算してもよいのですが、**フーリエ係数を一度にたくさん、速く出すやり方（高速フーリエ変換、FFT）**があります。NumPy では `np.fft.rfft` です。FFT の仕組みと、その元になるフーリエ変換は、教材1 第25回「フーリエ変換」に任せ、ここでは使い方だけ見ます。

使い方の約束は次のとおりです。標本の数 $N$、標本の間隔を $1/\text{sr}$ とすると、`np.fft.rfft(y)` が返す $k$ 番目の値の絶対値を $2/N$ 倍したものが、振動数 $k\cdot\text{sr}/N$ [Hz] の正弦波の振幅（$\sqrt{a^2+b^2}$）になります（1周期か整数周期の波形のとき）。

作った波形（基本 220 Hz、倍音の振幅 $1,\,0,\,0.5,\,0,\,0.25$、作った値）に、少し雑音を足して、係数を取り出せるか試します。

```python
sr_f = 8000                                # 1秒あたりの標本の数 [Hz]
t_f = np.arange(sr_f) / sr_f               # ちょうど 1 秒（220 Hz の整数周期）
amps_true = {1: 1.0, 3: 0.5, 5: 0.25}      # 作った倍音の振幅（偶数番は 0）
rng = np.random.default_rng(0)
y_f = sum(a * np.sin(2 * np.pi * n * 220 * t_f) for n, a in amps_true.items())
y_f = y_f + 0.05 * rng.standard_normal(sr_f)               # 雑音（作った値）

spec = np.fft.rfft(y_f)
freqs = np.fft.rfftfreq(sr_f, d=1 / sr_f)                   # 各係数の振動数 [Hz]
amp_f = 2 * np.abs(spec) / sr_f                             # 振幅

for n in range(1, 8):
    k = np.argmin(np.abs(freqs - n * 220))
    print(f"n = {n}：{freqs[k]:6.1f} Hz の振幅 = {amp_f[k]:.3f}（作った値 {amps_true.get(n, 0.0):.2f}）")

fig, ax = plt.subplots(figsize=(7, 3))
ax.plot(freqs[:2000], amp_f[:2000])
ax.set_xlabel("振動数 [Hz]")
ax.set_ylabel("振幅（相対値）")
plt.show()
```

雑音のせいで 0.001 ほどずれますが、作った値がほぼ取り出せていて、グラフには 220、660、1100 Hz の3本のとがった山が立ちます。**波形を見ただけでは分からない倍音の構成が、スペクトルにすると一目で読める**ので、音の分析・楽器の調律アプリ・振動の測定など、いろいろな所で使われています。

### 複素数の形（一言だけ）

第2回「単振動を式で解く（数学：三角関数と複素数で表す）」で、$\cos$ と $\sin$ を $e^{i\omega t}$ でまとめて扱いました。フーリエ級数も、オイラーの公式 $e^{in\omega t}=\cos n\omega t+i\sin n\omega t$ を使うと、足し算が1つの式になります。

$$
f(t)=\sum_{n=-\infty}^{\infty}c_n\,e^{in\omega t},\qquad c_n=\frac1T\int_0^Tf(t)\,e^{-in\omega t}\,dt
$$

$n\ge1$ では $c_n=(a_n-ib_n)/2$ の関係があります（$c_{-n}$ は共役な複素数）。矩形波の $c_1$ で確かめます。

```python
c1 = 1 / T_w * np.trapezoid(square * np.exp(-1j * omega_w * t_w), t_w)
print("c_1（数値）          =", np.round(c1, 5))
print("(a_1 - i b_1)/2      =", np.round((coef_a(square, 1) - 1j * coef_b(square, 1)) / 2, 5))
```

絶対値 $|c_n|$ が $n$ 番目の倍音の強さ（振幅の半分）、偏角が位相（波のずれ）です。複素数の形は、上の FFT（`np.fft.rfft` が返す値は複素数です）や、教材1 第25回「フーリエ変換」でそのまま使われます。この回では、$\sin,\cos$ の形で十分です。

## 実例：楽器の音色、声、電話、MP3

### 楽器の音色

同じ高さ（基本の振動数）のラを、フルートとクラリネットとバイオリンで吹く（弾く）と、すぐに区別できます。違いは倍音の混ざり方です（ほかに、音の出だしの立ち上がりかたも効いてきます）。第10回「波の重ね合わせと定常波（弦の振動）」で、クラリネットは片端が閉じた管に近く、基本の音の奇数倍の振動数の倍音が出る、と見ました。このため、クラリネットの音のスペクトルは、**奇数番の倍音が強い**形をしています（偶数番も少しは含まれます。実際の楽器は、この回の理想的な管とは違います）。矩形波（奇数番だけ）が中空な感じで、クラリネットに少し似て聞こえるのも、奇数番の倍音が強いからだと説明されます。

### 声の母音

「あ」と「い」は、同じ高さで言っても、違う音に聞こえます。声の元の音は、声帯の振動による、倍音をたくさん含んだ周期的な音です。その音が、のどから口までの空気の通り道（声道）を通ると、通り道の形に応じて、ある振動数の範囲の倍音が強くなり、別の範囲は弱くなります（空気の共鳴で、第5回「外から揺らす振動と共振」の共振と同じ考え方です）。母音の違いは、**どの振動数の範囲の倍音が強いか**の違いです。口の形を変えると、強くなる範囲が動いて、母音が変わります。

### 電話の音とフーリエ級数

電話の音声は、おおよそ 300 Hz から 3400 Hz の範囲だけを通す、と決められています（固定電話の回線の規格で、昔からの携帯電話の通話も同じくらいです。いまの携帯電話の高音質の通話（VoLTE など）は、もっと広く、約 50〜7000 Hz かそれ以上を通します）。たとえば、基本の振動数 220 Hz の声の倍音のうち、残るのはどれでしょうか。

```python
f0 = 220.0
for n in range(1, 17):
    f_n = n * f0
    status = "残る" if 300 <= f_n <= 3400 else "削られる"
    print(f"n = {n:2d}：{f_n:6.0f} Hz → {status}")
```

基本の音（220 Hz）自体が削られ、$n=2$ から 15 までが残ります。それでも、私たちは電話の声を「220 Hz くらいの高さの声」として聞き取れます。残った倍音が 220 Hz の整数倍に並んでいる（波形の周期が $1/220$ s のまま）ので、耳と脳が基本の高さを補って聞き取る、という現象として知られています（ミッシングファンダメンタル、「欠けた基本音」といいます。どういう仕組みで聞き取るかの細部は、今も研究されています）。一方、高い方を削るので、「s」のような高い成分の音は聞き取りにくくなります。

### MP3 の圧縮の考え方

音楽を MP3 のような形式で小さくするとき、大まかな考え方は、**波形そのものではなく、フーリエ係数（スペクトル）の形で持ち、聞こえにくい成分を省いたり粗く記録したりする**ことです（実際の MP3 は、短い区間に区切って、フーリエ変換に近い変換を使います。そして、近くに大きな成分があると小さな成分は耳に聞こえにくくなる、といった人の耳の性質を見積もって、どの成分をどれだけ粗くしてよいかを決めるなど、複雑なことをしています。ここは考え方だけです）。ここでは一番簡単に、「小さい成分を省く」だけを試します。

数値で試します。基本 220 Hz で 6 倍音までの音に、小さな雑音を足した波形を FFT にかけ、係数の大きい方から 20 個だけ残して元に戻します（`np.fft.irfft` は、係数から波形に戻す関数です）。

```python
y_m = sum(np.sin(2 * np.pi * n * 220 * t_f) / n for n in range(1, 7)) + 0.02 * np.random.default_rng(1).standard_normal(sr_f)
spec_m = np.fft.rfft(y_m)
n_keep = 20
keep = np.argsort(np.abs(spec_m))[-n_keep:]              # 大きい方から 20 個の場所
spec_small = np.zeros_like(spec_m)
spec_small[keep] = spec_m[keep]
y_back = np.fft.irfft(spec_small, n=sr_f)

rel_err = np.sqrt(np.mean((y_back - y_m) ** 2)) / np.sqrt(np.mean(y_m ** 2))
print(f"係数の数：{len(spec_m)} 個 → {n_keep} 個（{n_keep / len(spec_m) * 100:.1f} %）")
print(f"元の波形との差（二乗平均の平方根の比）= {rel_err * 100:.1f} %")
```

4001 個の係数を 20 個（約 0.5 %）に減らしても、元の波形との差は約 2 % です（残りの差は、ほとんど雑音を捨てたぶんです）。この例のように倍音のはっきりした音では、波形が少数の成分でほとんど決まっているので、大きいものだけ残せば、情報が少なくて済みます（実際の音楽は成分がもっと多いので、ここまでは減らせません）。

## 例題

### 例題1

高さ $A=3$、周期 $T=4$ ms（$=0.004$ s）の矩形波（前半が $+A$、後半が $-A$）があります（作った値）。基本の振動数 $f_1$ を求め、数値の積分で $b_1,\,b_2,\,b_3$ を出して、$b_n=4A/(n\pi)$（$n$ が奇数のとき）と比べましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。周期 T の波形の b_n = (2/T) ∫ f(t) sin(nωt) dt を、np.trapezoid で数値積分するときの、時刻の配列と波形の作り方を知りたいです。」

### 例題2

矩形波のフーリエ級数の、$n_{\max}=5,\,25,\,125,\,625$ までの和の最大値を求め、行き過ぎ（最大値 − 1）が $n_{\max}$ を増やしても約 0.18 のままであることを確かめましょう。また、のこぎり波（$f=1-2t/T$）についても、飛びの所（$t=0$ の直前、$f=-1$ から $+1$ に戻る所）の近くで、同じように行き過ぎが出るか調べましょう。飛びの大きさに対する割合は、矩形波と比べてどうでしょうか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。のこぎり波のフーリエ級数の和の最大値と、飛びの大きさに対する行き過ぎの割合を、数値で調べる流れを知りたいです。」

### 例題3

基本 440 Hz、1 秒、1秒あたりの標本の数 $8000$ Hz で、$n=1\sim7$ の倍音の振幅が未知の音の波形が、次のコードで作られています（雑音つき、作った値）。`np.fft.rfft` で各倍音（$n=1\sim7$）の振幅を求め、どの倍音が強く、どれが弱いかを調べましょう。奇数番が強いパターンになっていれば、第10回の閉管とつなげて、何の楽器の音色に近いかを考えましょう（ヒント：正弦波を標本で表すには、1周期に2個より多い標本が要ります。1秒に 8000 個の標本で表せるのは 4000 Hz 未満なので、$n\times440$ が 4000 Hz を超える倍音は表せません）。

```python
rng3 = np.random.default_rng(3)
t3 = np.arange(8000) / 8000
amps3 = [1.0, 0.1, 0.6, 0.05, 0.3, 0.02, 0.15]         # 作った値（答えは見ずに、FFT で出してみる）
y3 = sum(a * np.sin(2 * np.pi * (k + 1) * 440 * t3) for k, a in enumerate(amps3)) + 0.03 * rng3.standard_normal(8000)

# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。np.fft.rfft の結果の絶対値から、特定の振動数（440 Hz の整数倍）の振幅を取り出す方法を知りたいです。」

## この回のポイント

- 周期 $T$ の波形は、基本の角振動数 $\omega=2\pi/T$ の整数倍の $\sin$ と $\cos$ の足し合わせ（フーリエ級数）で書ける。係数は、正弦波どうしの積を1周期で積分すると、違う番号では 0 になる（直交性）ことから、$b_n=\frac2T\int_0^Tf\sin(n\omega t)\,dt$ などで求められる。第10回の弦の $b_n$ は、同じ式の場所 $x$ についてのもの
- 矩形波は奇数番の倍音だけ（$b_n=4/(n\pi)$）、のこぎり波はすべての倍音（$b_n=2/(n\pi)$）が出る。項を増やすと元の形に近づくが、飛びの所のとび出しは、飛びの大きさの約 9 % のまま残る（ギブズの現象）
- 音色は倍音の混ざり方（スペクトル）で決まる。波形から係数は `np.fft.rfft` で速く出せる。楽器の音色、母音、電話の帯域、MP3 の圧縮は、どれもスペクトルの考え方で見ることができる

## 解答

### 例題1の解答

```python
A_ex, T_ex = 3.0, 0.004                         # 高さ、周期 [s]（作った値）
t_ex = np.linspace(0, T_ex, 400001)
w_ex = 2 * np.pi / T_ex
sq_ex = np.where(t_ex < T_ex / 2, A_ex, -A_ex)
print(f"基本の振動数 f1 = {1 / T_ex:.0f} Hz")
for n in [1, 2, 3]:
    b_num = 2 / T_ex * np.trapezoid(sq_ex * np.sin(n * w_ex * t_ex), t_ex)
    b_th = 4 * A_ex / (n * np.pi) if n % 2 == 1 else 0.0
    print(f"n = {n}：b_n（数値）= {b_num:.4f}、式 = {b_th:.4f}")
```

$f_1=1/0.004=250$ Hz です。$b_1\approx3.8197$、$b_2\approx0$、$b_3\approx1.2732$ で、式 $4A/(n\pi)$ の値（$12/\pi=3.8197$、$4/\pi=1.2732$）と合います。高さを $A$ 倍にすると係数も $A$ 倍になり、周期を変えても係数は変わらず、倍音の振動数が $n/T$ になるだけです。

### 例題2の解答

```python
t_search = np.linspace(0, 0.25, 800001)
print("矩形波（飛び 2）")
for n_max in [5, 25, 125, 625]:
    peak = square_partial(t_search, n_max).max()
    print(f"  N = {n_max:3d}：行き過ぎ = {peak - 1:.4f}（飛びの {(peak - 1) / 2 * 100:.2f} %）")

# のこぎり波は t = 0 の直前で -1 から +1 に飛ぶので、t = -0.25〜0 の範囲で、和の最小値を探す
t_neg = np.linspace(-0.25, 0.0, 800001)
print("のこぎり波（飛び 2）、t = 0 の前側で下に行き過ぎる量")
for n_max in [5, 25, 125, 625]:
    low = saw_partial(t_neg, n_max).min()
    print(f"  N = {n_max:3d}：最小値 = {low:.4f}、行き過ぎ = {-1 - low:.4f}（飛びの {(-1 - low) / 2 * 100:.2f} %）")
```

矩形波は、行き過ぎが約 0.18（飛びの約 9 %）のままです。のこぎり波も、飛びの前（$f=-1$ の側）で $-1$ を下回る行き過ぎが、$N=5$ では 0.008 と小さく、$N=25$ で 0.140、$N=625$ で 0.177 と、$N$ を増やすと約 0.18（飛びの約 9 %）に近づきます（飛びの後の $+1$ の側も、同じ大きさです）。近づくのが遅く見えるのは、測り方のせいです。のこぎり波は飛びの後も傾いていて、元の形は $t$ だけ進むと $2t/T$ だけ下がります。とび出した山の頂上は、飛びから約 $T/(2(N+1))$ 離れた所（$N=5$ では $t\approx0.083$ s）にあり、そこでは元の形がすでに $1/(N+1)$ だけ下がっています（$N=5$ では約 0.17）。「最大値 − 1」は、この下がったぶんだけ小さく出ます。頂上の所の元の形の値と比べると、$N=5$ でも $0.008+0.167\approx0.17$、$N=25$ でも $0.140+0.038\approx0.18$ で、矩形波と同じく、はじめから約 0.18 の山が乗っています。ギブズの現象は、飛びがある波形ならどれにも現れ、割合も同じ約 9 % です。

### 例題3の解答

```python
spec3 = np.fft.rfft(y3)
freq3 = np.fft.rfftfreq(8000, d=1 / 8000)
for n in range(1, 8):
    k = np.argmin(np.abs(freq3 - n * 440))
    print(f"n = {n}：{freq3[k]:6.0f} Hz の振幅 = {2 * abs(spec3[k]) / 8000:.3f}（作った値 {amps3[n - 1]:.2f}）")
```

$n=1,3,5,7$ の奇数番が 1.0、0.6、0.3、0.15 と強く、偶数番は 0.1 以下です。奇数番が強いので、片端が閉じた管（クラリネット）の音色に近い、と考えられます。偶数番も少しだけ出ているのは、実際の楽器でも同じです。ここでは 440 Hz の 9 倍音（3960 Hz）までは標本の数 8000 Hz で表せますが（4000 Hz 未満）、10 倍音以上は表せません。

次の回：第12回「波の反射と屈折」
