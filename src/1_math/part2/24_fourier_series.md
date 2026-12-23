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

# 教材1「物理のための数学」第2部 第24回　波を正弦波の足し算に分ける（フーリエ級数）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/1_math/part2/24_fourier_series.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

ギターとピアノで同じ高さ（たとえば 440 Hz の「ラ」）の音を鳴らしても、聞き分けられます。どちらも 1 秒間に 440 回くり返す波ですが、波の**形**が違うからです。形の違いは、「どんな正弦波がどれだけ混じっているか」で言い表せます。この回では、くり返す波（周期のある関数）を、$\sin$ と $\cos$ の足し算に分ける方法、**フーリエ級数**を学びます。

**この回でできるようになること**

- 周期のある関数を、$\sin$ と $\cos$ の足し算（フーリエ級数）で表す考え方を説明できる
- $\sin$ と $\cos$ の直交性（掛けて 1 周期で積分すると $0$）を数値と SymPy で確かめ、係数の求め方につなげられる
- 矩形波・のこぎり波を、項を増やして近づけるグラフを描け、とびのそばの行き過ぎ（ギブズ現象、とびの大きさの約 9 %）を説明できる
- 楽器の音の倍音や、交流のひずみを、フーリエ級数の係数として読める

**先に済ませておく回**：第4回「積分の復習：少しずつ足し合わせる」、第5回「三角関数・指数関数・対数関数の微分と積分」、第12回「複素数と、指数関数と三角関数をつなぐ式（オイラーの公式）」（複素数の形の節で使います）

```python
!pip install matplotlib-fontja
```

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib_fontja
import sympy as sp
```

## 周期のある波を、正弦波の足し算で作る

まず、足し算で波の形が変わる様子を見ましょう。次の 3 つの正弦波を、1 つずつ足していきます。

$$
\sin x,\qquad \frac13\sin 3x,\qquad \frac15\sin 5x
$$

$\sin 3x$ は、$\sin x$ の 3 倍の速さで振動する波（振動数が 3 倍）で、振幅は $\tfrac13$ に小さくしてあります。

```python
x = np.linspace(-2 * np.pi, 2 * np.pi, 1000)

fig, axes = plt.subplots(1, 3, figsize=(13, 3.4), sharey=True)
partial = np.zeros_like(x)
for ax, n in zip(axes, [1, 3, 5]):
    partial = partial + np.sin(n * x) / n
    ax.plot(x, np.sin(n * x) / n, color="gray", lw=1, label=f"今回足す  sin({n}x)/{n}")
    ax.plot(x, partial, color="tab:red", label="ここまでの合計")
    ax.set_xlabel("x [rad]")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="lower left")
axes[0].set_ylabel("値")
plt.tight_layout()
plt.show()
```

足すたびに、赤い線が少しずつ「平らな台地と急な坂」の形に近づいていきます。この続きを、$\sin 7x/7,\ \sin 9x/9,\dots$ とどこまでも足すと、台地が完全に平らで、$0$ のところで垂直に立ち上がる波（**矩形波**）に近づくことが知られています。台地の高さは $\pm\pi/4\approx\pm0.79$ です（なぜこの値かは、係数を求める節で分かります）。値が急に変わる $x=0$ のような所を、**とび**と呼ぶことにします。とびの点 $x=0$ では、どの項も $\sin 0=0$ なので、合計はいつでも $0$ です。この値は、とびの下 $-\pi/4$ と上 $+\pi/4$ のちょうど平均です。これは、**くり返す形が正弦波の足し算で作れる**ことの 1 つの例です。

一般に、周期 $2\pi$ でくり返す関数 $f(x)$（$f(x+2\pi)=f(x)$ を満たす関数）は、次の形で書けます。

$$
f(x)=\frac{a_0}{2}+\sum_{n=1}^{\infty}\bigl(a_n\cos nx+b_n\sin nx\bigr)
$$

これが**フーリエ級数**です。$a_0/2$ は $f$ の平均の高さ、$\cos nx$ と $\sin nx$ は「周期の間にちょうど $n$ 回振動する波」（$n=1$ が基本の波、$n\ge2$ はその $n$ 倍の振動数の波）です。$a_n,\ b_n$ は、各成分の混ざり具合（振幅）を決める数で、**フーリエ係数**といいます。

「書ける」の意味を、結果だけ正確に言っておきます（証明はこの教材の範囲を超えます）。

- $f$ が、1 周期の中で、いくつかのなめらかな部分をつないだ形（とびや角が有限個）なら、$f$ がつながっている点では、右辺の足し算は $f(x)$ の値に近づく（各点で収束する）
- とびの点では、右辺は、とびの左右の値の平均 $\tfrac12\bigl(f(x-0)+f(x+0)\bigr)$ に近づく（上の矩形波の $x=0$ では $0$）。$f(x-0)$ は $x$ に左から近づいたときの値、$f(x+0)$ は右から近づいたときの値
- もっと広く、2 乗して 1 周期で積分できる関数なら、ずれの 2 乗を 1 周期で積分したものは、項を増やすと $0$ に近づく（平均二乗の意味で収束する）

問題は、与えられた $f(x)$ から、$a_n,\ b_n$ をどう求めるかです。それには、$\sin$ と $\cos$ の特別な性質を使います。

### やってみよう

上のコードの `[1, 3, 5]` を `[1, 2, 3]` に変えて、$\sin x$、$\tfrac12\sin2x$、$\tfrac13\sin3x$ を足してみましょう。こちらはどんな形に近づくでしょうか（のこぎり波という形です。あとで出てきます）。

## 直交性：掛けて 1 周期で積分すると 0

ベクトルでは、直角な 2 本（内積が $0$）を使うと、成分が簡単に取り出せました（第8回「内積と外積」、第23回「固有値と固有ベクトル（向きを変えないベクトル）」）。関数でも同じことができます。2 つの関数 $g,\ h$ を掛けて、1 周期（$-\pi$ から $\pi$）で積分したもの

$$
\int_{-\pi}^{\pi}g(x)\,h(x)\,dx
$$

を、内積のように見ます。これが $0$ のとき、$g$ と $h$ は**直交する**といいます。$\sin mx$、$\cos nx$（$m,\ n$ は正の整数）について、次のことが成り立ちます。

$$
\int_{-\pi}^{\pi}\sin mx\,\sin nx\,dx=\begin{cases}\pi&(m=n)\\0&(m\ne n)\end{cases},\qquad
\int_{-\pi}^{\pi}\cos mx\,\cos nx\,dx=\begin{cases}\pi&(m=n)\\0&(m\ne n)\end{cases},\qquad
\int_{-\pi}^{\pi}\sin mx\,\cos nx\,dx=0
$$

まず数値で確かめます。$\sin x,\sin2x,\sin3x,\cos x,\cos2x,\cos3x$ の 6 つの関数の、すべての組の積分を表にします。積分は、細かく切った台形の面積の足し算（第4回「積分の復習：少しずつ足し合わせる」）で近似します。

```python
def integrate(y, x):
    """台形公式で y を x について積分する"""
    return np.sum((y[1:] + y[:-1]) / 2 * np.diff(x))

x = np.linspace(-np.pi, np.pi, 20001)
funcs = [np.sin(n * x) for n in (1, 2, 3)] + [np.cos(n * x) for n in (1, 2, 3)]
names = ["sin x", "sin 2x", "sin 3x", "cos x", "cos 2x", "cos 3x"]

gram = np.array([[integrate(g * h, x) for h in funcs] for g in funcs])
print("行・列の順：", names)
print((gram / np.pi).round(6))      # π で割って見やすくする
```

対角（同じ関数どうし）だけが $1$（つまり $\pi$）で、ほかはすべて $0$ になっています。SymPy で、式のまま確かめましょう。

```python
t = sp.symbols("t", real=True)
print("sin 2t と sin 3t：", sp.integrate(sp.sin(2 * t) * sp.sin(3 * t), (t, -sp.pi, sp.pi)))
print("sin 3t と sin 3t：", sp.integrate(sp.sin(3 * t) * sp.sin(3 * t), (t, -sp.pi, sp.pi)))
print("cos 2t と cos 5t：", sp.integrate(sp.cos(2 * t) * sp.cos(5 * t), (t, -sp.pi, sp.pi)))
print("sin 2t と cos 2t：", sp.integrate(sp.sin(2 * t) * sp.cos(2 * t), (t, -sp.pi, sp.pi)))
```

理由は、高校で習う積和の公式（$\sin mx\sin nx=\tfrac12[\cos(m-n)x-\cos(m+n)x]$ など）で、積を $\cos kx$ や $\sin kx$（$k$ は整数）の和に直せるからです。$k\neq0$ のときの $\cos kx$、$\sin kx$ は、1 周期でちょうど整数回振動するので、山と谷が打ち消しあって、積分が $0$ になります。$m=n$ のときだけは、$\cos(m-n)x=1$ が残るので、$\tfrac12\cdot2\pi=\pi$ になります。

### やってみよう

`x` の範囲を $-\pi$ から $\pi$ ではなく、たとえば $0$ から $\pi$ に変えて（`np.linspace(0, np.pi, 20001)`）、表を作り直してみましょう。$0$ にならない組が出てきます。「**ちょうど 1 周期**で積分する」ことが大事です。

## 係数の求め方

直交性を使うと、$a_n,\ b_n$ が取り出せます。

$$
f(x)=\frac{a_0}{2}+\sum_{k=1}^{\infty}\bigl(a_k\cos kx+b_k\sin kx\bigr)
$$

の両辺に $\sin nx$ を掛けて、$-\pi$ から $\pi$ まで積分します（無限個の足し算と積分を入れ替えてよいかは、ここでは問わず、結果だけ使います。上の条件を満たす関数なら大丈夫です）。右辺は、直交性で、$k=n$ の $b_n\sin nx$ の項だけが $b_n\pi$ として残り、ほかはすべて $0$ です。$\cos nx$ を掛けても同じです。したがって

$$
a_n=\frac1\pi\int_{-\pi}^{\pi}f(x)\cos nx\,dx,\qquad
b_n=\frac1\pi\int_{-\pi}^{\pi}f(x)\sin nx\,dx\qquad(n=0,\ 1,\ 2,\dots)
$$

です。$n=0$ のとき $\cos 0=1$ なので、$a_0=\frac1\pi\int f\,dx$ は「平均の 2 倍」です（だから級数の先頭は $a_0/2$ と書きました）。ベクトルで「$\vec v$ の $\vec e_1$ 方向の成分は、内積 $\vec v\cdot\vec e_1$」だったのと同じ考えです。**$f$ に $\sin nx$ を掛けて積分すると、$f$ の中の $\sin nx$ の量が取り出せます**。

SymPy で、2 つの関数の係数を求めてみます。**矩形波**（$0<x<\pi$ で $+1$、$-\pi<x<0$ で $-1$）と、**のこぎり波**（$-\pi<x<\pi$ で $f(x)=x$、それを周期 $2\pi$ でくり返す）です。

```python
n = sp.symbols("n", positive=True, integer=True)
x_s = sp.symbols("x", real=True)

# 矩形波：-π<x<0 で -1、0<x<π で +1
b_square = (sp.integrate(-sp.sin(n * x_s), (x_s, -sp.pi, 0))
            + sp.integrate(sp.sin(n * x_s), (x_s, 0, sp.pi))) / sp.pi
print("矩形波の b_n =", sp.simplify(b_square))

# のこぎり波：f(x) = x
b_saw = sp.integrate(x_s * sp.sin(n * x_s), (x_s, -sp.pi, sp.pi)) / sp.pi
print("のこぎり波の b_n =", sp.simplify(b_saw))
```

$\cos n\pi=(-1)^n$（$n$ が偶数なら $1$、奇数なら $-1$）を使って整理すると、

$$
\text{矩形波：}\ b_n=\frac{2}{n\pi}\bigl(1-(-1)^n\bigr)=\begin{cases}\dfrac{4}{n\pi}&(n\text{ が奇数})\\[2mm]0&(n\text{ が偶数})\end{cases},\qquad
\text{のこぎり波：}\ b_n=\frac{2(-1)^{n+1}}{n}
$$

です。$a_n$ は、どちらも $0$ になります。矩形波ものこぎり波も、$f(-x)=-f(x)$（原点について対称な奇関数）で、偶関数 $\cos nx$ との積を $-\pi$ から $\pi$ まで積分すると、左右で打ち消しあうからです。矩形波の係数 $\tfrac4\pi,\ \tfrac4{3\pi},\ \tfrac4{5\pi},\dots$ は、最初の節で足した $\sin x,\ \tfrac13\sin3x,\ \tfrac15\sin5x,\dots$ の係数を、そろって $\tfrac4\pi$ 倍したものです。だから、最初の節の合計は、高さ $1$ の矩形波の $\tfrac\pi4$ 倍、つまり高さ $\pi/4$ の矩形波に近づくのです。

## 矩形波を、項を増やして近づける

矩形波のフーリエ級数は

$$
f(x)=\frac4\pi\left(\sin x+\frac13\sin3x+\frac15\sin5x+\cdots\right)=\frac4\pi\sum_{n\,=\,1,3,5,\dots}\frac{\sin nx}{n}
$$

です。項を $N$ 番目（$N$ は奇数）まで足したものを**部分和**といい、$N$ を増やすとどうなるかを見ます。

```python
def square_partial(x, N):
    """矩形波のフーリエ級数を、n = N までの奇数の項で足したもの"""
    total = np.zeros_like(x)
    for n in range(1, N + 1, 2):
        total += 4 / (np.pi * n) * np.sin(n * x)
    return total

x = np.linspace(-np.pi, np.pi, 2000)
square = np.sign(x)

fig, axes = plt.subplots(2, 2, figsize=(11, 6), sharex=True, sharey=True)
for ax, N in zip(axes.ravel(), [1, 3, 9, 49]):
    ax.plot(x, square, color="gray", lw=1, label="矩形波")
    ax.plot(x, square_partial(x, N), color="tab:red", label=f"n = {N} まで")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)
for ax in axes[1]:
    ax.set_xlabel("x [rad]")
for ax in axes[:, 0]:
    ax.set_ylabel("f(x)")
plt.tight_layout()
plt.show()
```

$N=1$ では、ただの正弦波（振幅は $4/\pi\approx1.27$）ですが、項を増やすと台地がしだいに平らになり、立ち上がりが急になります。どれくらい近づいたかを、**ずれの大きさの平均**（二乗の平均の平方根、二乗平均平方根）で測ってみましょう。

```python
for N in [1, 3, 9, 49, 199]:
    err = square_partial(x, N) - square
    rms = np.sqrt(np.mean(err ** 2))
    print(f"n = {N:3d} まで：ずれの二乗平均平方根 = {rms:.3f}")
```

項を増やすほど、ずれは確実に小さくなります。ただし、ゆっくりです（係数が $1/n$ でしか小さくならないため）。

### やってみよう

`square_partial` の `4 / (np.pi * n) * np.sin(n * x)` の `n` を偶数も含めて足すとどうなるか（`range(1, N + 1)` に変える）、試してみましょう。矩形波にはなりません。偶数の項の係数が $0$ だからです。

## のこぎり波と、係数が小さくなる速さ

のこぎり波 $f(x)=x$（$-\pi<x<\pi$）のフーリエ級数は

$$
x=2\left(\sin x-\frac12\sin2x+\frac13\sin3x-\cdots\right)=2\sum_{n=1}^{\infty}\frac{(-1)^{n+1}}{n}\sin nx\qquad(-\pi<x<\pi)
$$

です。矩形波と違って、偶数の項も入ります（符号は交互）。同じように近づけます。

```python
def saw_partial(x, N):
    """のこぎり波のフーリエ級数を、n = N まで足したもの"""
    n = np.arange(1, N + 1)[:, None]        # [:, None] で縦に並べると、n * x は「行が n、列が x」の表になる
    return 2 * np.sum((-1.0) ** (n + 1) / n * np.sin(n * x), axis=0)     # 縦に（n について）足す

x = np.linspace(-3 * np.pi, 3 * np.pi, 3000)
saw = ((x + np.pi) % (2 * np.pi)) - np.pi       # 周期 2π でくり返す f(x) = x

fig, ax = plt.subplots(figsize=(10, 3.8))
ax.plot(x, saw, color="gray", lw=1, label="のこぎり波")
for N, color in [(3, "tab:blue"), (20, "tab:red")]:
    ax.plot(x, saw_partial(x, N), color=color, lw=1, label=f"n = {N} まで")
ax.set_xlabel("x [rad]")
ax.set_ylabel("f(x)")
ax.legend(loc="lower right")
ax.grid(True, alpha=0.3)
plt.show()
```

形の「なめらかさ」と、係数の小さくなる速さの関係も見ておきます。第3の波として、角はあるがつながっている**三角波** $f(x)=|x|$ を加えます。結果だけ使うと、三角波の係数は $a_n=-\dfrac{4}{\pi n^2}$（$n$ が奇数、偶数は $0$）で、$n$ の 2 乗に反比例して小さくなります。

```python
n = np.arange(1, 40)
amp_square = np.where(n % 2 == 1, 4 / (np.pi * n), np.nan)
amp_saw = 2 / n
amp_tri = np.where(n % 2 == 1, 4 / (np.pi * n ** 2), np.nan)

fig, ax = plt.subplots(figsize=(7, 4))
ax.loglog(n, amp_square, "o", label="矩形波（とびがある）  1/n")
ax.loglog(n, amp_saw, "s", mfc="none", label="のこぎり波（とびがある）  1/n")
ax.loglog(n, amp_tri, "^", label="三角波（角だけ）  1/n²")
ax.set_xlabel("n（基本の波の何倍の振動数か）")
ax.set_ylabel("係数の大きさ")
ax.legend()
ax.grid(True, which="both", alpha=0.3)
plt.show()
```

不連続な「とび」がある波の係数は $1/n$ で、ゆっくり小さくなり、高い成分がたくさん残ります。とびがなく、角だけの波は $1/n^2$ で、ずっと速く小さくなります。**形が急に変わるところが多いほど、高い振動数の成分が必要になる**、という関係です。

## とびのそばに残る行き過ぎ：ギブズ現象

矩形波の部分和（先ほどの $N=49$）をよく見ると、とびのすぐそばで、台地より少し高く突き出しています。項を増やすと、この出っ張りは細くなりますが、**高さが消えません**。これを**ギブズ現象**といいます。数値で確かめましょう。

```python
x = np.linspace(0.0001, np.pi / 2, 200001)    # とびのすぐ右側（0 < x < π/2）
for N in [11, 51, 201, 1001]:
    s = square_partial(x, N)
    print(f"n = {N:4d} まで：最大値 = {s.max():.4f}、位置 x = {x[s.argmax()]:.4f} rad"
          f"（π/(N+1) = {np.pi / (N + 1):.4f}）")
```

最大値は、項の数にほとんどよらず、約 $1.18$ です。位置は $\pi/(N+1)$ で、とび（$x=0$）にどんどん近づきます。$N\to\infty$ での最大値の行き着く先は、正弦積分 $\mathrm{Si}(x)=\int_0^x\frac{\sin u}{u}du$ を使って

$$
\frac2\pi\,\mathrm{Si}(\pi)\approx1.1790
$$

となることが知られています（数学の標準的な結果です。SymPy の `Si` で値を出します）。

```python
limit = float(2 / sp.pi * sp.Si(sp.pi))
print("(2/π) Si(π) =", round(limit, 4))
print("行き過ぎ（台地 1 を超える分）：", round(limit - 1, 4))
print("とびの大きさ 2 に対する割合：", round((limit - 1) / 2 * 100, 2), "%")
```

台地の高さ $1$ を超える分は約 $0.179$ で、とびの大きさ（$-1$ から $+1$ までの $2$）と比べると、行き過ぎは**とびの大きさの約 $9\ \%$**（$8.95\ \%$）です。この割合は、項を増やしても $0$ にはなりません。また、矩形波だけでなく、のこぎり波など、とびのある関数なら、どのとびでも同じ割合（行き過ぎの高さはとびの大きさに比例）になることが知られています。一方、出っ張りの**幅**は $\pi/(N+1)$ ほどで、項を増やすと狭くなります。そのため、出っ張りの高さは残っても、ずれの二乗平均平方根は確実に小さくなります（先ほどの表）。項を増やした極限でも、とびの点の値は平均（矩形波では $0$）、それ以外の点では矩形波の値そのものに近づきます。行き過ぎは、ある決まった点に残るのではなく、とびに向かって寄っていくのです。

物理の意味は、次の通りです。機器が通せる振動数には限りがあるので、現実の信号に垂直なとびは作れません。ある振動数より高い成分を**急に**切り落とすと、部分和と同じように、とびのそばに「行き過ぎと波打ち」が出ます（高い成分をゆるやかに弱めるだけなら、出ないこともあります）。オーディオや電子回路に矩形波を通したときに見える波打ち（**リンギング**）にも、この原因で出るものがありますが、回路の共振など、別の原因で出るものもあります。

### やってみよう

`saw_partial` の部分和で、$x=\pi$ のすぐ手前の最大値を調べてみましょう（`x = np.linspace(np.pi - 0.5, np.pi, 5001)` のように、細かく刻みます）。$N$ を大きくしていく（たとえば $20,\ 100,\ 400$）と、最大値が $\pi$ を超える分は、約 $0.41,\ 0.53,\ 0.55$ と増えて、とびの大きさ $2\pi$ の約 $9\ \%$（約 $0.56$）に近づきます。項を増やしても、行き過ぎは消えません。

## 周期が $2\pi$ でないとき

ここまでは周期を $2\pi$ としました。実際の波は、周期 $T$ [s] で、時間 $t$ [s] の関数です。$x=2\pi t/T$ と置き換えれば、同じ式が使えます。

$$
f(t)=\frac{a_0}{2}+\sum_{n=1}^{\infty}\left(a_n\cos\frac{2\pi nt}{T}+b_n\sin\frac{2\pi nt}{T}\right)
$$

基本の振動数（基本周波数）は $f_1=1/T$ [Hz]、$n$ 番目の成分の振動数は $nf_1$ です。440 Hz の音なら、成分は 440 Hz、880 Hz、1320 Hz、$\dots$ です。基本の音より高い、整数倍の振動数の成分を、音では**倍音**といいます（880 Hz を「第 1 倍音」と数えるか「第 2 倍音」と数えるかは分野によって違うので、この回では「$n$ 倍の振動数の成分」と書きます）。係数の式は、積分の範囲が 1 周期（長さ $T$）になり、$dx$ が $\frac{2\pi}{T}dt$ になるだけで、中身は同じです。

$$
a_n=\frac2T\int_{-T/2}^{T/2}f(t)\cos\frac{2\pi nt}{T}\,dt,\qquad
b_n=\frac2T\int_{-T/2}^{T/2}f(t)\sin\frac{2\pi nt}{T}\,dt
$$

（$\frac1\pi\cdot\frac{2\pi}{T}=\frac2T$ です。）$f$ が電圧 [V] なら、$a_n,\ b_n$ も [V] で、単位はそろっています。

## 複素数の形 $e^{inx}$（軽く）

オイラーの公式（第12回「複素数と、指数関数と三角関数をつなぐ式（オイラーの公式）」）$e^{inx}=\cos nx+i\sin nx$ を使うと、$\cos nx=\dfrac{e^{inx}+e^{-inx}}2$、$\sin nx=\dfrac{e^{inx}-e^{-inx}}{2i}$ なので、フーリエ級数は、$\sin$ と $\cos$ を 1 種類にまとめた形で書けます。

$$
f(x)=\sum_{n=-\infty}^{\infty}c_n\,e^{inx},\qquad c_n=\frac1{2\pi}\int_{-\pi}^{\pi}f(x)\,e^{-inx}\,dx
$$

$n$ が負の項も入ります。$c_n=\dfrac{a_n-ib_n}2$、$c_{-n}=\dfrac{a_n+ib_n}2$（$n\ge1$）、$c_0=\dfrac{a_0}2$ で、$f$ が実数の値をとる関数なら、$c_{-n}$ は $c_n$ の複素共役です。式の見た目が簡単で、微分（$\frac{d}{dx}e^{inx}=in\,e^{inx}$、第12回）も楽になるので、物理や工学ではこちらをよく使います。次の第25回「フーリエ変換」は、この形を土台にします。矩形波で確かめます。

```python
x = np.linspace(-np.pi, np.pi, 20001)
square = np.sign(x)

for n in [1, 2, 3, 5]:
    c_n = integrate(square * np.exp(-1j * n * x), x) / (2 * np.pi)
    b_n = integrate(square * np.sin(n * x), x) / np.pi
    print(f"n = {n}：c_n = {c_n.real:+.4f}{c_n.imag:+.4f}i、"
          f"-i b_n/2 = {(-1j * b_n / 2).imag:+.4f}i（b_n = {b_n:.4f}、4/(nπ) = {4 / (n * np.pi):.4f}）")
```

$c_n$ は、$-\dfrac{i}{2}b_n$（奇数 $n$ のとき $-\dfrac{2i}{n\pi}$）に一致しています（$a_n=0$ だからです）。偶数 $n$ では $c_n=0$ です。

## パーセバルの等式：成分ごとのエネルギーの足し算

波の「強さ」は、$f$ の 2 乗の平均で測ります（抵抗にかかる電圧や流れる電流なら、2 乗の平均が電力に比例し、音の圧力の波なら、2 乗の平均が音の強さに比例します。正弦波でなくても同じです）。直交性のおかげで、**2 乗の平均は、各成分の 2 乗の平均の足し算**になります。結果だけ書くと

$$
\frac1{2\pi}\int_{-\pi}^{\pi}f(x)^2\,dx=\left(\frac{a_0}2\right)^2+\frac12\sum_{n=1}^{\infty}\bigl(a_n^2+b_n^2\bigr)
$$

です。これが**パーセバルの等式**です（$\sin nx$ の 2 乗の平均が $\tfrac12$ であることが、右辺の $\tfrac12$ に出ています）。矩形波では、左辺は $f^2=1$ の平均で $1$、右辺は $\dfrac12\sum_{n\text{ 奇数}}\dfrac{16}{n^2\pi^2}$ です。

```python
n = np.arange(1, 200001, 2)                    # 奇数だけ（十分大きいところまで）
b = 4 / (np.pi * n)
print("右辺（成分の足し算）=", 0.5 * np.sum(b ** 2))
print("基本の波（n=1）だけの寄与 =", 0.5 * (4 / np.pi) ** 2)
print("3 倍の成分まで（n=1, 3）の寄与 =", 0.5 * np.sum(b[:2] ** 2))
```

足し算は $1$ に近づきます（式では $\dfrac8{\pi^2}\cdot\dfrac{\pi^2}8=1$。奇数の逆 2 乗の和 $\sum1/n^2=\pi^2/8$ を使いました）。矩形波の強さの約 $81\ \%$（$8/\pi^2$）は基本の波にあり、3 倍の成分までで約 $90\ \%$ です。$n$ が大きい成分は、強さへの寄与が小さいのです。

## 実例：ギターの弦の倍音

両端を固定した弦の長さを $L$ [m]、弦の形を $y(x)$ [m]（$0\le x\le L$）とします。両端で $y=0$ なので、弦の形は、$\sin\dfrac{n\pi x}{L}$（$n=1,\ 2,\ \dots$）の形の足し算で表せます（$0\le x\le L$ の形を、奇関数になるように $-L\le x\le 0$ へ伸ばし、周期 $2L$ でくり返したもののフーリエ級数です）。理想的な弦（太さがそろい、曲げに対して硬さがなく、振れが小さい弦）では、$n$ 番目の形は、形を保ったまま振動数 $nf_1$ で振動します。$f_1=v/(2L)$（$v$ [m/s] は弦を伝わる波の速さ）で、単位は $\mathrm{m/s}\div\mathrm{m}=1/\mathrm{s}=\mathrm{Hz}$ です（ここは結果だけ使います。理想的な弦の波の式は第26回「場所と時間で変わる量の式（偏微分方程式：波動方程式と拡散方程式）」、定常波は教材3 第10回「波の重ね合わせと定常波（弦の振動）」）。そのため、弦を引いて止めた形から**静かにはなす**（はなす瞬間の速さが $0$）と、**はなす直前の弦の形に含まれる $\sin(n\pi x/L)$ の量が、$n$ 倍の振動数の成分の振幅**になります。係数は、$b_n=\dfrac2L\int_0^Ly(x)\sin\dfrac{n\pi x}{L}dx$ で求まります。

弦を、長さの $p$ の位置（端から $pL$）で、高さ $h$ だけ引いてはなす直前の形は、2 本の直線でできた三角形です。この積分を実行すると（結果だけ使います）

$$
b_n=\frac{2h}{\pi^2p(1-p)}\cdot\frac{\sin(n\pi p)}{n^2}
$$

になります。数値積分で、この式が正しいことを確かめましょう。

```python
def pluck_shape(xs, p, h=1.0):
    """長さ 1 の弦を、位置 p で高さ h だけ引いた形"""
    return np.where(xs < p, h * xs / p, h * (1 - xs) / (1 - p))

def pluck_coeff_formula(n, p, h=1.0):
    return 2 * h / (np.pi ** 2 * p * (1 - p)) * np.sin(n * np.pi * p) / n ** 2

xs = np.linspace(0, 1, 20001)
p = 0.2
for n in [1, 2, 3, 4, 5]:
    b_num = 2 * integrate(pluck_shape(xs, p) * np.sin(n * np.pi * xs), xs)
    print(f"n = {n}：数値積分 {b_num:+.5f}、式 {pluck_coeff_formula(n, p):+.5f}")
```

次に、引く位置 $p$ を変えて、$n$ 倍の成分の振幅（基本の波に対する比）がどう変わるかを見ます。基本周波数は、ギターの開放 5 弦の 110 Hz（標準の調律で、440 Hz の「ラ」の 2 オクターブ下）とします。

```python
f1 = 110.0                         # 基本周波数 [Hz]
n = np.arange(1, 11)

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for ax, p in zip(axes, [0.5, 0.1]):
    b = pluck_coeff_formula(n, p)
    ax.bar(n * f1, np.abs(b) / np.abs(b[0]), width=40)
    ax.set_title(f"弦の長さの {p} の位置ではじく")
    ax.set_xlabel("振動数 [Hz]")
    ax.grid(True, alpha=0.3)
axes[0].set_ylabel("基本の波に対する倍音の振幅の比")
plt.tight_layout()
plt.show()

print("p = 0.5 の振幅比：", (np.abs(pluck_coeff_formula(n, 0.5)) / np.abs(pluck_coeff_formula(1, 0.5))).round(3))
print("p = 0.1 の振幅比：", (np.abs(pluck_coeff_formula(n, 0.1)) / np.abs(pluck_coeff_formula(1, 0.1))).round(3))
```

真ん中（$p=0.5$）で引くと、偶数倍の成分が $0$ になり（真ん中が動かない形 $\sin(n\pi x/L)$、$n$ 偶数は、真ん中を引いても生まれません）、奇数倍の成分だけが $1/n^2$ で小さくなっていくので、やわらかい音になります。$p=0.1$ のように端の近くで引くと、高い振動数の成分が強く残り（2 倍の成分は基本の波の約 $0.48$ 倍、3 倍は約 $0.29$ 倍）、明るく、とがった音になります。弦楽器の演奏で、ブリッジ（弦の端）の近くを弾くと音色が硬くなるのは、この関係で説明できます（実際の楽器では、弦の硬さや減衰、胴の共鳴によって、倍音の強さはこの理想的な式からずれます）。

**音色の違いは、倍音の割合の違い**です。教材3 第11回「音を正弦波に分ける（数学：フーリエ級数）」では、実際の音を録って分けて見ます。

## 実例：交流のひずみ

家庭のコンセントの電圧は、きれいな正弦波が理想ですが、機器によっては波の頭が切られたり、歪んだりします。切られた（頭打ちの）波は、フーリエ級数に分けると、基本周波数（日本では地域によって 50 Hz か 60 Hz）の整数倍の成分が含まれています。振幅 $1$ の正弦波を $\pm0.8$ で頭打ちした波で調べます。

```python
x = np.linspace(-np.pi, np.pi, 20001)
clipped = np.clip(np.sin(x), -0.8, 0.8)

fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
axes[0].plot(x, np.sin(x), color="gray", lw=1, label="正弦波")
axes[0].plot(x, clipped, color="tab:red", label="±0.8 で頭打ち")
axes[0].set_xlabel("位相 x [rad]")
axes[0].set_ylabel("電圧（相対値）")
axes[0].legend(loc="lower right")
axes[0].grid(True, alpha=0.3)

n = np.arange(1, 12)
b = np.array([integrate(clipped * np.sin(k * x), x) / np.pi for k in n])
a = np.array([integrate(clipped * np.cos(k * x), x) / np.pi for k in n])
amp = np.hypot(a, b)
axes[1].bar(n, amp)
axes[1].set_xlabel("n（基本周波数の n 倍）")
axes[1].set_ylabel("成分の大きさ")
axes[1].set_xticks(n)
axes[1].grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

print("成分の大きさ：", amp.round(4))
thd = np.sqrt(np.sum(amp[1:] ** 2)) / amp[0]
print(f"基本波に対する高調波の割合（ひずみ率）= {thd * 100:.1f} %")
```

偶数の成分は $0$ で、奇数（3 倍、5 倍、$\dots$）の成分が残ります（このコードの出力では、3 倍の成分が基本波の約 $8\ \%$）。波の上半分と下半分が上下反対でそっくり（半周期ずらして符号を変えると重なる）だからです。基本波以外の成分（**高調波**といいます）について、その振幅を 2 乗して足した和の平方根を、基本波の振幅で割ったもの

$$
\text{ひずみ率}=\frac{\sqrt{A_2^2+A_3^2+A_4^2+\cdots}}{A_1}\qquad(A_n=\sqrt{a_n^2+b_n^2}\text{ は } n \text{ 倍の成分の振幅})
$$

を**ひずみ率**（全高調波ひずみ率）といい、機器の品質を表す指標の 1 つです。パーセバルの等式から、分子の 2 乗は高調波の 2 乗の平均（電力）の合計に比例するので、ひずみ率は「高調波の実効値と基本波の実効値の比」でもあります。ここでは $n=11$ までの成分で計算していて、この波では約 $9\ \%$ です。

## 例題

### 問1：項数と誤差（値を変えるだけ）

矩形波の部分和（`square_partial`）について、$N=1,\ 3,\ 5,\ 9,\ 19,\ 99$ で、ずれの二乗平均平方根を求めましょう。全体で測った値と、とびの近くを除いた範囲で測った値を並べ、とびを除くと、ずれの減り方がどう変わるかを見てください。この矩形波（周期 $2\pi$ でくり返す）のとびは、$x=0$ だけでなく、$x=\pm\pi$ にもあることに注意して、$0.1\le|x|\le\pi-0.1$ の範囲で測りましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを 1 つだけください。NumPy で、配列のうち条件を満たす要素だけを取り出して二乗平均平方根を求める書き方を教えてください」

### 問2：三角波の係数（値を変えるだけ）

$f(x)=|x|$（$-\pi<x<\pi$）の $a_0,\ a_1,\ a_2,\ a_3$ と $b_1$ を、台形公式（`integrate`）で求めましょう。公式 $a_0=\pi$、$a_n=-\dfrac{4}{\pi n^2}$（奇数 $n$）、偶数 $n$ で $0$ と比べ、$b_1$ が $0$ になる理由（偶関数・奇関数）を説明してください。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを 1 つだけください。偶関数と奇関数を掛けた関数を、$-\pi$ から $\pi$ まで積分するとどうなるかを考える手順を教えてください」

### 問3：100 Hz の矩形波の成分（自分で考えて書く）

振幅 $1\ \mathrm{V}$、周波数 $100\ \mathrm{Hz}$ の矩形波（$\pm1\ \mathrm{V}$）を、正弦波に分けます。

1. 含まれる成分の振動数 [Hz] と振幅 [V] を、小さい順に 5 つ表にする
2. 1 で表にした 5 つの成分（基本の波を含む）で、全体の強さ（2 乗の平均）の何 % を占めるか、パーセバルの等式で求める
3. 振動数 $20\ \mathrm{kHz}$ までしか通さない機器（ヒトの聞こえる音の上限の目安）に通すと、基本の波の何倍の成分まで残るか、残る成分はいくつかを答える

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを 1 つだけください。周期 T の矩形波の n 番目の成分の振動数が n/T になることと、奇数番目だけが残ることから、表を作る手順を教えてください」

### 問4：頭打ちの深さとひずみ率（自分で考えて書く）

交流のひずみの節のコードを関数にまとめ、振幅 $1$ の正弦波を $\pm c$ で頭打ちしたときのひずみ率を、$c=1.0,\ 0.9,\ 0.7,\ 0.5$ で求めましょう。$c=1.0$（頭打ちなし）で $0$ に近いことを確かめ、深く切るほどひずみ率が大きくなること、$c$ を小さくしたときの形が矩形波に近づくことを、グラフと数で確かめてください。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを 1 つだけください。np.clip で波を切る書き方と、フーリエ係数を関数にして繰り返し呼ぶときの引数の決め方を教えてください」

## この回のポイント

- 周期のある関数は、$\sin nx$ と $\cos nx$（$n$ は整数）の足し算で書ける（フーリエ級数）。係数は、$f$ に $\sin nx$ や $\cos nx$ を掛けて 1 周期で積分すれば取り出せる（直交性）。周期 $T$ なら $x=2\pi t/T$ に置き換え、成分の振動数は $n/T$（基本の波の $n$ 倍）
- 矩形波ものこぎり波も、項を増やせば近づく（とびの点では左右の平均に近づく）が、とびがあると係数が $1/n$ でしか小さくならない。とびのそばの行き過ぎ（とびの大きさの約 $9\ \%$）は項を増やしても消えず、幅だけが狭くなる（ギブズ現象）。複素数の形 $\sum c_ne^{inx}$ にもできる
- 2 乗の平均は成分ごとの足し算（パーセバルの等式）。楽器の音色は倍音の割合、交流のひずみ率は高調波の割合で表せる

## 解答

### 問1の解答

```python
x = np.linspace(-np.pi, np.pi, 4001)
square = np.sign(x)
mask = (np.abs(x) >= 0.1) & (np.abs(x) <= np.pi - 0.1)   # とび（x = 0 と x = ±π）の近くを除く

for N in [1, 3, 5, 9, 19, 99]:
    err_all = square_partial(x, N) - square
    err_far = err_all[mask]
    print(f"n = {N:3d}：全体 {np.sqrt(np.mean(err_all ** 2)):.3f}、"
          f"とびの近くを除く {np.sqrt(np.mean(err_far ** 2)):.3f}")
```

全体で測ると、$N=19$ で $0.142$、$N=99$ で $0.064$ で、$N$ を約 $5$ 倍にしても約 $2.2$ 分の $1$ にしかなりません（およそ $1/\sqrt N$ の減り方）。とびの近くを除くと、$N=19$ で $0.054$、$N=99$ で $0.011$ で、約 $4.7$ 分の $1$ になります（丸める前の値の比。$N$ が大きいところでは、およそ $1/N$ の減り方）。全体のずれの大部分は、とびのそばの、幅 $\pi/(N+1)$ ほどの行き過ぎと波打ちから来ているのです。とびから離れた所では、部分和は矩形波にきちんと近づいています（各点で収束する）。なお、$x=\pm\pi$ を除き忘れて $0.1\le|x|\le\pi$ で測ると、$\pm\pi$ のとびのずれが入るので、減り方は全体とあまり変わらなくなります。

### 問2の解答

```python
x = np.linspace(-np.pi, np.pi, 20001)
f = np.abs(x)
a0 = integrate(f, x) / np.pi
print("a0 =", round(a0, 4), "（π =", round(np.pi, 4), "）")
for n in [1, 2, 3]:
    a_n = integrate(f * np.cos(n * x), x) / np.pi
    formula = -4 / (np.pi * n ** 2) if n % 2 == 1 else 0.0
    print(f"a{n} = {a_n:+.4f}（公式 {formula:+.4f}）")
b1 = integrate(f * np.sin(x), x) / np.pi
print("b1 =", round(b1, 6))
```

$a_0=\pi$、$a_1\approx-1.2732$、$a_2\approx0$、$a_3\approx-0.1415$ で、公式と一致します。$|x|$ は偶関数、$\sin x$ は奇関数で、積は奇関数です。奇関数を $-\pi$ から $\pi$ まで積分すると、左右で打ち消しあって $0$ になります。そのため、偶関数の $f$ には $\sin$ の項（$b_n$）が出ず、$\cos$ の項（$a_n$）だけが残ります。

### 問3の解答

周期は $T=1/100\ \mathrm{s}=10\ \mathrm{ms}$ で、$b_n=\dfrac{4}{n\pi}$（奇数 $n$）なので、振幅は $4/(n\pi)\ \mathrm{V}$、振動数は $100n\ \mathrm{Hz}$ です。

```python
f1 = 100.0
n = np.array([1, 3, 5, 7, 9])
amp = 4 / (np.pi * n)
print("振動数 [Hz]：", n * f1)
print("振幅 [V]   ：", amp.round(4))

power = 0.5 * np.sum(amp ** 2)          # 5 つの成分の 2 乗の平均の合計 [V^2]
print("5 つの成分の合計：", round(power, 4), "V^2（全体は 1 V^2）→", round(power * 100, 1), "%")

n_max = int(20000 // f1)                # 20 kHz 以下の最大の n
print("20 kHz 以下の成分の番号の上限 n =", n_max, "→ 残る奇数の成分は", len(range(1, n_max + 1, 2)), "個")
```

成分は 100、300、500、700、900 Hz で、振幅は約 $1.273,\ 0.424,\ 0.255,\ 0.182,\ 0.141\ \mathrm{V}$ です。5 つの成分で全体の強さの約 $96.0\ \%$ です。$20\ \mathrm{kHz}$ までなら $n=200$ までで、奇数の成分は $n=1,3,\dots,199$ の 100 個が残ります。それより高い成分を急に切り落とす機器なら、とびの立ち上がりはわずかになだらかになり、ギブズ現象のような波打ちが出ます。

### 問4の解答

```python
def distortion(c):
    """振幅 1 の正弦波を ±c で頭打ちしたときのひずみ率"""
    x = np.linspace(-np.pi, np.pi, 20001)
    y = np.clip(np.sin(x), -c, c)
    n = np.arange(1, 12)
    amp = np.array([np.hypot(integrate(y * np.sin(k * x), x), integrate(y * np.cos(k * x), x)) / np.pi
                    for k in n])
    return np.sqrt(np.sum(amp[1:] ** 2)) / amp[0]

for c in [1.0, 0.9, 0.7, 0.5]:
    print(f"c = {c}：ひずみ率 = {distortion(c) * 100:.1f} %")

x = np.linspace(-np.pi, np.pi, 2000)
fig, ax = plt.subplots(figsize=(7, 3.6))
for c in [1.0, 0.9, 0.7, 0.5]:
    ax.plot(x, np.clip(np.sin(x), -c, c), label=f"c = {c}")
ax.set_xlabel("位相 x [rad]")
ax.set_ylabel("電圧（相対値）")
ax.legend()
ax.grid(True, alpha=0.3)
plt.show()
```

$c=1.0$ では $0.0\ \%$、$c=0.9$ で約 $4.2\ \%$、$0.7$ で約 $13.7\ \%$、$0.5$ で約 $23.3\ \%$ です（$n=11$ までの成分で計算しています）。$c$ を小さくして深く切るほど、ひずみ率は大きくなり、波の形は台形から矩形波に近づきます。矩形波の高調波の割合は、パーセバルの等式から、$\sqrt{(1-8/\pi^2)/(8/\pi^2)}\approx0.48$（約 $48\ \%$）で、$c\to0$ ではこの値に近づきます（$n=11$ までの成分だけだと、少し小さく出ます）。

---

次の回：第25回「フーリエ変換」
