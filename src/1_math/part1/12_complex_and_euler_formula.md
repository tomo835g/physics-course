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

# 教材1「物理のための数学」第1部 第12回　複素数と、指数関数と三角関数をつなぐ式（オイラーの公式）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/1_math/part1/12_complex_and_euler_formula.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

**この回でできるようになること**

- 複素数 $a+bi$ を、平面の点（ベクトルのような矢印）として描き、足し算・掛け算・絶対値・偏角・共役を、紙と Python（`1j`、`abs`、`np.angle`）の両方で計算できる。掛け算が「長さを掛けて、角度を足す」（回転）ことを説明できる
- オイラーの公式 $e^{i\theta}=\cos\theta+i\sin\theta$ を、第6回の $e^x$・$\sin x$・$\cos x$ の級数を並べて確かめ（SymPy と数値）、加法定理がそこから出ることを説明できる
- $e^{i\omega t}$ が単位円を回る点で、その実部（影）が $\cos(\omega t)$ の振動になること、微分すると $i\omega$ を掛けるだけになることを説明し、同じ角振動数の振動の足し算を複素数で計算できる

**先に済ませておく回**：第5回「三角関数・指数関数・対数関数の微分と積分」、第6回「近くを直線や放物線で近づける（テイラー展開）」、第7回「ベクトル：向きと大きさのある量」

```python
!pip install matplotlib-fontja
```

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib_fontja
import sympy as sp
import cmath
```

## 二乗して $-1$ になる数

実数は、二乗すると必ず $0$ 以上になります（$2^2=4$、$(-3)^2=9$）。だから、方程式 $x^2=-1$ には、実数の答えがありません。ところが、次の回（第13回「振動の式を解く（2階の線形微分方程式）」）で解く振動の式は、$x$ を 2 回微分すると、$-\omega^2$ 倍になる関数を探す問題です。二乗すると負になる数があれば、見通しが良くなります。

そこで、二乗して $-1$ になる新しい数を作り、$i$ と書きます。この $i$ を**虚数単位**といいます。

$$
i^2=-1
$$

実数 $a,\,b$ を使って

$$
z=a+bi
$$

と書ける数を**複素数**といいます。$a$ を**実部**（$\mathrm{Re}\,z$）、$b$ を**虚部**（$\mathrm{Im}\,z$）といいます。たとえば $z=3+2i$ なら、実部は $3$、虚部は $2$ です（虚部は「$2i$」ではなく、$i$ の係数の $2$ です）。$b=0$ なら実数そのものなので、実数は複素数の仲間です。

$b\neq0$ の複素数（実数でないもの）は**虚数**と呼ばれます。「虚数」という名前は、昔の人が不思議がってつけたもので、「ありもしない数」という意味ではありません。ただし、**物理の測定値（長さ、時間、電圧計の読み）は実数**です。この回で使う複素数は、実数の量を計算しやすくするための道具で、最後には実部をとって実数に戻します（量子力学では、複素数が計算の道具を超えて本質的に出てきますが、それはずっと先の話です）。

## 複素数は平面の点：第7回のベクトルとつなぐ

$z=a+bi$ は、2 つの実数 $(a,\,b)$ の組です。そこで、横軸を実部、縦軸を虚部にした平面（**複素平面**）の点として描けます。原点から点への矢印は、第7回「ベクトル：向きと大きさのある量」の 2 次元ベクトル $(a,\,b)$ そのものです。

$z_1=3+2i$ と $z_2=1+3i$ を描いてみます。

```python
def draw_complex(ax, z, label, color):
    """複素数 z を、原点からの矢印として複素平面に描く"""
    ax.annotate("", xy=(z.real, z.imag), xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", color=color, lw=2))
    ax.text(z.real + 0.1, z.imag + 0.1, label, color=color)

z1 = 3 + 2j
z2 = 1 + 3j

fig, ax = plt.subplots(figsize=(5, 5))
draw_complex(ax, z1, "$z_1=3+2i$", "tab:blue")
draw_complex(ax, z2, "$z_2=1+3i$", "tab:orange")
ax.set_xlim(-1, 6)
ax.set_ylim(-1, 6)
ax.set_aspect("equal")
ax.axhline(0, color="gray", lw=0.5)
ax.axvline(0, color="gray", lw=0.5)
ax.set_xlabel("実部 Re z")
ax.set_ylabel("虚部 Im z")
plt.show()
```

Python では、虚数単位を `1j` と書きます（数学の $i$ に当たるもので、工学で電流を $i$ と書くので、$j$ を使う習慣です）。**数字を前につけて** `1j`、`2j` のように書きます。`j` だけだと、ただの変数名とみなされます。`z1 = 3 + 2j` と書けば複素数で、`z1.real` が実部、`z1.imag` が虚部です。

```python
print("z1 =", z1, " 実部:", z1.real, " 虚部:", z1.imag)
print("1j * 1j =", 1j * 1j)         # i^2 = -1
print("complex(3, 2) =", complex(3, 2))
```

## 足し算と掛け算

**足し算**は、実部どうし、虚部どうしを足します。

$$
(a+bi)+(c+di)=(a+c)+(b+d)i
$$

これは、ベクトルの成分ごとの足し算と同じです。つまり、複素数の足し算は、矢印をつなぐ足し算（第7回）です。

**掛け算**は、普通に展開して、$i^2=-1$ を使います。

$$
(a+bi)(c+di)=ac+adi+bci+bd\,i^2=(ac-bd)+(ad+bc)\,i
$$

$z_1=3+2i$ と $z_2=1+3i$ で確かめると、$z_1z_2=3+9i+2i+6i^2=(3-6)+(9+2)i=-3+11i$ です。Python と SymPy でも確かめます。

```python
print("足し算 z1 + z2 =", z1 + z2)
print("掛け算 z1 * z2 =", z1 * z2)

# SymPy でも：sp.I が虚数単位 i
w1 = 3 + 2 * sp.I
w2 = 1 + 3 * sp.I
print("SymPy の掛け算（展開）:", sp.expand(w1 * w2))
```

足し算の結果 $4+5i$ は、矢印をつないだ（平行四辺形の）対角線になります。掛け算の結果は、矢印の足し算とは違う動きをします。それを次に見ます。

### やってみよう

`z1` と `z2` を別の複素数に変えて、掛け算の結果を手計算と比べましょう。`z1 = 1j` にして `z1 * z1` を計算すると、何になるでしょうか。

## 絶対値と偏角：長さと向き

矢印の長さを**絶対値** $|z|$、$x$ 軸（実部の軸）の正の向きから反時計回りに測った角を**偏角** $\theta$（$\arg z$）といいます。第7回「ベクトル：向きと大きさのある量」の大きさと向きと同じです。

$$
|z|=r=\sqrt{a^2+b^2},\qquad \tan\theta=\frac{b}{a}
$$

逆に、$r$ と $\theta$ から $a=r\cos\theta$、$b=r\sin\theta$ なので

$$
z=r(\cos\theta+i\sin\theta)
$$

と書けます。これを**極形式**といいます。偏角はラジアンで測ります（第5回「三角関数・指数関数・対数関数の微分と積分」）。$\theta$ の求め方は、$a<0$ のときに $\tan^{-1}(b/a)$ では向きを間違えるので、第7回と同じく `atan2` に当たる関数を使います。

Python では、`abs(z)` が絶対値、`np.angle(z)` が偏角 [rad] です。`cmath` モジュール（複素数用の数学関数）の `cmath.polar(z)` は $(r,\theta)$ を、`cmath.rect(r, θ)` は逆に $a+bi$ を返します。

```python
z = 3 + 4j
r = abs(z)
theta = np.angle(z)
print(f"|z| = {r}")
print(f"偏角 = {theta:.4f} rad = {np.degrees(theta):.2f} 度")
print("cmath.polar:", cmath.polar(z))
print("極形式から戻す:", r * (np.cos(theta) + 1j * np.sin(theta)))
print("cmath.rect で戻す:", cmath.rect(r, theta))

# 第2象限の例：tan^-1(b/a) だと向きを間違える
z_left = -1 + 1j
print("z =", z_left, "の偏角（np.angle）:", np.degrees(np.angle(z_left)), "度")
print("np.arctan(b/a) だと:", np.degrees(np.arctan(1 / -1)), "度（向きが逆）")
```

$3+4i$ は、$r=5$、偏角は約 $0.927\ \mathrm{rad}$（$53.13^\circ$）です。$-1+i$ は第2象限（左上）の点なので、偏角は $135^\circ$ です。`np.angle` は、$-\pi$ から $\pi$ の間の値を返します。

### 共役と $|z|^2$

虚部の符号を変えた数を**共役**といい、$\bar z$ と書きます。$z=a+bi$ なら $\bar z=a-bi$ で、複素平面では実軸について対称な点です。掛けてみると

$$
z\bar z=(a+bi)(a-bi)=a^2-(bi)^2=a^2+b^2=|z|^2
$$

と、**必ず実数（絶対値の 2 乗）**になります。虚部が消えるこの性質は、割り算に使えます。分母に共役を掛けて、分母を実数にします。

$$
\frac{1+2i}{3-i}=\frac{(1+2i)(3+i)}{(3-i)(3+i)}=\frac{3+i+6i+2i^2}{10}=\frac{1+7i}{10}
$$

```python
z = 3 + 4j
print("共役:", z.conjugate())
print("z * 共役 =", z * z.conjugate(), "  |z|^2 =", abs(z) ** 2)
print("(1+2j)/(3-1j) =", (1 + 2j) / (3 - 1j))
```

物理では、$|z|^2$ が、振動の強さ（エネルギーのような量）に出てくる場面が多くあります。$z$ の絶対値の 2 乗は、実部の 2 乗と虚部の 2 乗の和なので、必ず $0$ 以上の実数です。

## 掛け算は「長さを掛けて、角度を足す」

極形式で掛け算をすると、きれいな形になります。$z_1=r_1(\cos\alpha+i\sin\alpha)$、$z_2=r_2(\cos\beta+i\sin\beta)$ とすると

$$
z_1z_2=r_1r_2\left[(\cos\alpha\cos\beta-\sin\alpha\sin\beta)+i(\sin\alpha\cos\beta+\cos\alpha\sin\beta)\right]
$$

です。かっこの中は、高校で習う加法定理（第5回「三角関数・指数関数・対数関数の微分と積分」で $\sin x$ の微分を出すときにも使ったもの）で、

$$
z_1z_2=r_1r_2\left[\cos(\alpha+\beta)+i\sin(\alpha+\beta)\right]
$$

になります。**絶対値は掛け算（$r_1r_2$）、偏角は足し算（$\alpha+\beta$）**です。

とくに、絶対値が 1 の数 $\cos\beta+i\sin\beta$ を掛けると、長さは変わらず、角度が $\beta$ だけ増えます。つまり**回転**です。たとえば $i=\cos90^\circ+i\sin90^\circ$ を掛けると、$90^\circ$ の反時計回りの回転になります。$z=3+2i$ に $i$ を掛けると $3i+2i^2=-2+3i$ で、確かに $(3,\,2)$ が $(-2,\,3)$ に回ります。

```python
z = 3 + 2j
fig, ax = plt.subplots(figsize=(5, 5))
for k, color in enumerate(["tab:blue", "tab:orange", "tab:green", "tab:red"]):
    w = z * 1j ** k                  # 1j を k 回掛ける = 90 度ずつ回す
    draw_complex(ax, w, f"$i^{k}z$ = {w.real:.0f}{w.imag:+.0f}i", color)
ax.set_xlim(-4, 4)
ax.set_ylim(-4, 4)
ax.set_aspect("equal")
ax.axhline(0, color="gray", lw=0.5)
ax.axvline(0, color="gray", lw=0.5)
ax.set_xlabel("実部 Re z")
ax.set_ylabel("虚部 Im z")
plt.show()

# 「長さを掛けて、角度を足す」を数で確かめる
za = cmath.rect(2, np.radians(30))    # 長さ 2、偏角 30 度
zb = cmath.rect(3, np.radians(45))    # 長さ 3、偏角 45 度
zc = za * zb
print(f"積の長さ = {abs(zc):.4f}  （2 × 3 = 6）")
print(f"積の偏角 = {np.degrees(np.angle(zc)):.4f} 度  （30 + 45 = 75）")
```

$i$ を 4 回掛けると、$90^\circ\times4=360^\circ$ で元の位置に戻ります（$i^4=1$）。

### やってみよう

`za`、`zb` の長さや角度を変えて、積の長さが長さの積に、積の偏角が偏角の和になることを確かめましょう。偏角の和が $180^\circ$ を超えたとき、`np.angle` の値はどうなるでしょうか（$-\pi$ から $\pi$ の間に収められます）。

## オイラーの公式

極形式 $\cos\theta+i\sin\theta$ は、掛け算すると角度が足されます。この性質は、指数関数の $e^{a}e^{b}=e^{a+b}$（指数が足される）にそっくりです。そこで、$\cos\theta+i\sin\theta$ を $e^{i\theta}$ と書いてよいのでは、と考えます。実際にそうなることを、第6回「近くを直線や放物線で近づける（テイラー展開）」の級数で確かめます。

第6回で、すべての $x$ で近づくと見た展開は

$$
e^x=1+x+\frac{x^2}{2!}+\frac{x^3}{3!}+\frac{x^4}{4!}+\cdots
$$

$$
\cos x=1-\frac{x^2}{2!}+\frac{x^4}{4!}-\cdots,\qquad
\sin x=x-\frac{x^3}{3!}+\frac{x^5}{5!}-\cdots
$$

でした。肩が複素数のときの $e^{i\theta}$ は、高校の「$e$ を何回掛けるか」では意味が決まりません。そこで、$e^x$ の級数の $x$ に $i\theta$（$\theta$ は実数）を入れたものを $e^{i\theta}$ の意味とする（定義する）のが、標準的なやり方です。$i^2=-1$、$i^3=-i$、$i^4=1$、$i^5=i$、… と、$i$ の累乗は 4 つごとに同じになるので

$$
e^{i\theta}=1+i\theta-\frac{\theta^2}{2!}-i\frac{\theta^3}{3!}+\frac{\theta^4}{4!}+i\frac{\theta^5}{5!}-\cdots
$$

となります。実部（$i$ が付かない項）と虚部（$i$ が付く項）に分けて並べると

$$
e^{i\theta}=\left(1-\frac{\theta^2}{2!}+\frac{\theta^4}{4!}-\cdots\right)+i\left(\theta-\frac{\theta^3}{3!}+\frac{\theta^5}{5!}-\cdots\right)
$$

で、実部は $\cos\theta$、虚部は $\sin\theta$ の展開そのものです。

$$
\boxed{e^{i\theta}=\cos\theta+i\sin\theta}
$$

これが**オイラーの公式**です。$\theta$ はラジアン（単位の無い数）で、第6回の「指数の肩には単位の無い数しか乗らない」とも合っています。

SymPy で、級数を出して並べて確かめます。

```python
x_sym = sp.symbols("x", real=True)

# e^{ix} の展開（x^8 より手前まで）
series_exp = sp.series(sp.exp(sp.I * x_sym), x_sym, 0, 8).removeO()
# cos x + i sin x の展開
series_cs = (sp.series(sp.cos(x_sym), x_sym, 0, 8).removeO()
             + sp.I * sp.series(sp.sin(x_sym), x_sym, 0, 8).removeO())

print("e^{ix}      :", series_exp)
print("cos x + i sin x:", series_cs)
print("差（展開して整理）:", sp.expand(series_exp - series_cs))
```

差が $0$ になれば、2 つの級数が一致しています。次に、数値で確かめます。級数の最初の $N$ 項まで足した値が、`np.exp(1j*θ)` と `cos θ + i sin θ` にどれくらい近づくかを見ます。

```python
theta = 2.0   # [rad]。単位の無い数として扱う

exact = np.exp(1j * theta)
print("np.exp(1j*θ)       =", exact)
print("cos θ + i sin θ    =", np.cos(theta) + 1j * np.sin(theta))

# 級数を N 項まで足す（項は (iθ)^n / n!）
partial = 0
term = 1.0 + 0j
for n in range(0, 16):
    partial += term
    if n in (2, 4, 8, 14):
        print(f"{n + 1:2d} 項までの和 = {partial:.8f}  差の大きさ = {abs(partial - exact):.2e}")
    term *= 1j * theta / (n + 1)
```

項を増やすと、差が急に小さくなります（$\theta=2$ では、9 項で約 $1.4\times10^{-3}$、15 項で約 $2.5\times10^{-8}$）。項を足し続ければ、いくらでも $0$ に近づきます。

### $|e^{i\theta}|=1$ と $e^{i\pi}+1=0$

公式から $|e^{i\theta}|^2=\cos^2\theta+\sin^2\theta=1$ なので、$e^{i\theta}$ は**単位円**（半径 1 の円）の上の、偏角 $\theta$ の点です。$\theta=\pi$ なら、$\cos\pi=-1$、$\sin\pi=0$ で、

$$
e^{i\pi}=-1,\qquad\text{つまり}\qquad e^{i\pi}+1=0
$$

です。$e$、$i$、$\pi$、$1$、$0$ が 1 つの式に並ぶので有名ですが、ここでは「単位円の半周は $-1$」と読めれば十分です。

```python
print("np.exp(1j*np.pi) + 1 =", np.exp(1j * np.pi) + 1)
```

結果は、ぴったり $0$ ではなく、$10^{-16}$ くらいの小さな数が出ます。これは浮動小数点の丸め誤差（コンピュータが実数を有限の桁で扱うために出る、ごく小さな誤差）で、式が間違っているのではありません。

## 加法定理がオイラーの公式から出る

指数法則 $e^{i\alpha}e^{i\beta}=e^{i(\alpha+\beta)}$ は、複素数の肩でも成り立ちます（結果だけ使います）。これは、$e^{i\alpha}$ と $e^{i\beta}$ の級数どうしを掛けて、同じ次数の項を二項定理でまとめると出せます。級数の計算だけで出るので、加法定理は使っていません（加法定理を使って加法定理を出す、という堂々めぐりにはなっていません）。オイラーの公式を両辺に入れると

$$
(\cos\alpha+i\sin\alpha)(\cos\beta+i\sin\beta)=\cos(\alpha+\beta)+i\sin(\alpha+\beta)
$$

です。左辺を展開して、実部と虚部を比べます。

$$
\cos(\alpha+\beta)=\cos\alpha\cos\beta-\sin\alpha\sin\beta
$$

$$
\sin(\alpha+\beta)=\sin\alpha\cos\beta+\cos\alpha\sin\beta
$$

となり、**高校で覚えた加法定理が、掛け算 1 回から両方とも出てきます**。前の節の「掛け算は角度を足す」も、同じことの言い換えです。数値で確かめます。

```python
alpha, beta = 0.7, 1.1   # [rad]

lhs = np.exp(1j * alpha) * np.exp(1j * beta)
rhs = np.exp(1j * (alpha + beta))
print("e^{iα} e^{iβ} - e^{i(α+β)} =", abs(lhs - rhs))

print("cos(α+β)            =", np.cos(alpha + beta))
print("cosα cosβ - sinα sinβ =", np.cos(alpha) * np.cos(beta) - np.sin(alpha) * np.sin(beta))
print("sin(α+β)            =", np.sin(alpha + beta))
print("sinα cosβ + cosα sinβ =", np.sin(alpha) * np.cos(beta) + np.cos(alpha) * np.sin(beta))
```

## 回る点と、その影：$e^{i\omega t}$ と振動

角度が時間に比例して増えるとき、$\theta=\omega t$（$\omega$ は角振動数 [rad/s]、$t$ は時間 [s]）です。第5回「三角関数・指数関数・対数関数の微分と積分」の振動の式 $\sin(\omega t)$ と同じ $\omega$ です。

$$
e^{i\omega t}=\cos(\omega t)+i\sin(\omega t)
$$

は、単位円の上を、**反時計回りに、1 秒あたり $\omega$ ラジアンの速さで回る点**です。1 周（$2\pi$）にかかる時間は周期 $T=2\pi/\omega$ です。そして、この点の**実部**は、横軸（実軸）への影のようなもので、

$$
\mathrm{Re}\,e^{i\omega t}=\cos(\omega t)
$$

です。回る点の影が、左右に往復する運動、つまり振動になるのです。$\omega=2\pi\ \mathrm{rad/s}$（周期 $T=1\ \mathrm{s}$）で、$1/8$ 秒ごとの点を描いて確かめます。

```python
omega = 2 * np.pi       # 角振動数 [rad/s]。周期 T = 1 s
T = 2 * np.pi / omega

t_dots = np.arange(8) * T / 8                     # 1/8 周期ごとの時刻 [s]
t_line = np.linspace(0, T, 200)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5), gridspec_kw={"width_ratios": [1, 1.4]})

# 左：複素平面の単位円と、回る点
circle = np.exp(1j * omega * t_line)
ax1.plot(circle.real, circle.imag, color="lightgray")
dots = np.exp(1j * omega * t_dots)
colors = plt.cm.viridis(np.linspace(0, 1, 8, endpoint=False))
ax1.scatter(dots.real, dots.imag, c=colors, zorder=3)
ax1.vlines(dots.real, 0, dots.imag, colors=colors, linestyles=":")   # 実軸への影の線
ax1.set_aspect("equal")
ax1.set_xlabel("実部 Re z")
ax1.set_ylabel("虚部 Im z")
ax1.set_title("e^{iωt}：単位円を回る点")

# 右：実部（影）の時間変化
ax2.plot(t_line, np.cos(omega * t_line), color="lightgray")
ax2.scatter(t_dots, dots.real, c=colors, zorder=3)
ax2.set_xlabel("時間 t [s]")
ax2.set_ylabel("実部 Re e^{iωt} = cos(ωt)")
ax2.set_title("実部（影）は cos(ωt) の振動")
plt.show()

print("影の位置（実部）:", np.round(dots.real, 3))
```

点が円の右端（$t=0$、実部 $1$）から反時計回りに進み、$t=T/4$ で真上（実部 $0$）、$t=T/2$ で左端（実部 $-1$）、$t=3T/4$ で真下、$t=T$ で右端に戻ります。右のグラフの点の高さは、左の点の実軸への影と同じです。

もっと一般に、$A\cos(\omega t+\varphi)$（振幅 $A$、初期位相 $\varphi$）は

$$
A\cos(\omega t+\varphi)=\mathrm{Re}\left[A\,e^{i\varphi}\,e^{i\omega t}\right]
$$

と書けます。$A\,e^{i\varphi}$ は、振幅 $A$ と位相 $\varphi$ を 1 つの複素数にまとめたもの（**複素振幅**）で、$e^{i\omega t}$ は共通の「回る部分」です。

### やってみよう

`omega` を $4\pi\ \mathrm{rad/s}$ にすると、$1$ 秒で点は何周するでしょうか。`dots` を `np.exp(1j * (omega * t_dots + np.pi / 2))`（初期位相 $\varphi=\pi/2$）に変えると、影の動きは $\cos$ からどうずれるでしょうか。

## なぜ振動に複素数を使うのか：微分が $i\omega$ 倍になる

$e^{i\theta}$ を $\theta$ で微分してみます。$\cos\theta+i\sin\theta$ の各項を、第5回の公式で微分すると

$$
\frac{d}{d\theta}\left(\cos\theta+i\sin\theta\right)=-\sin\theta+i\cos\theta=i\left(\cos\theta+i\sin\theta\right)
$$

です（最後の等号は、$i\cdot i\sin\theta=-\sin\theta$ から）。つまり $\dfrac{d}{d\theta}e^{i\theta}=i\,e^{i\theta}$ で、実数の指数関数 $\dfrac{d}{dx}e^{kx}=ke^{kx}$ と同じ形です。連鎖律（第3回「微分の復習：変わる速さを表す」）で $\theta=\omega t$ とすれば

$$
\frac{d}{dt}e^{i\omega t}=i\omega\,e^{i\omega t}
$$

です。**微分が、$i\omega$ を掛ける操作になります**。もう一度微分すれば $(i\omega)^2=-\omega^2$ 倍です。

$i$ を掛けるのは $90^\circ$ の回転でした。$\cos(\omega t)$ の微分は $-\omega\sin(\omega t)=\omega\cos(\omega t+90^\circ)$ で、確かに位相が $90^\circ$ 進んでいます。$\cos$ と $\sin$ のまま微分すると、$\cos\to-\sin\to-\cos\to\sin\to\cos$ と形が変わりますが、$e^{i\omega t}$ なら形は変わらず、係数が掛かるだけです。

SymPy で確かめます。

```python
t_sym = sp.symbols("t", real=True)
omega_sym = sp.symbols("omega", positive=True)

f = sp.exp(sp.I * omega_sym * t_sym)
print("1 階微分:", sp.diff(f, t_sym))
print("2 階微分:", sp.diff(f, t_sym, 2))

# 実部をとって、cos(ωt) の微分と比べる
x_real = sp.re(sp.expand_complex(f))              # cos(ωt)
print("実部:", x_real)
print("2 階微分の実部:", sp.simplify(sp.re(sp.expand_complex(sp.diff(f, t_sym, 2)))))
print("-ω² cos(ωt) と同じ:", sp.simplify(sp.diff(x_real, t_sym, 2) + omega_sym**2 * x_real) == 0)
```

最後の行で、$a=-\omega^2x$（第5回の振動の式）が、実部をとっても成り立つことが確かめられます。

**実部をとるのは最後でよい、という使い方には条件があります。**足し算、実数倍、微分（$\omega$ が実数のとき）のような**線形**の計算（足してから計算しても、計算してから足しても同じになる計算）なら、複素数のまま計算して最後に実部をとっても、実部をとってから計算しても、同じ結果になります。ところが、**掛け算や 2 乗では、順番を入れかえられません**。たとえば $\omega t=\pi/2$ のとき、実部をとってから 2 乗すると $\left(\mathrm{Re}\,e^{i\omega t}\right)^2=\cos^2(\pi/2)=0$ ですが、2 乗してから実部をとると $\mathrm{Re}\,e^{2i\omega t}=\cos\pi=-1$ です。電力（電圧 × 電流）やエネルギー（速さの 2 乗）のように実数の量どうしを掛けるときは、先に実部をとって実数に戻してから掛けます。

次の回、第13回「振動の式を解く（2階の線形微分方程式）」では、この性質を使います。「$x$ を 2 回微分すると $-\omega^2x$ になる関数」を、$e^{\lambda t}$ の形で探すと、$\lambda^2=-\omega^2$ という（高校で解ける）代数の問題になり、$\lambda=\pm i\omega$ が出ます。微分方程式が、ただの代数方程式に変わるのです。これが、振動や交流や波で複素数を使う理由です。

## 実例：交流の足し算を、複素数で計算する

同じ角振動数 $\omega$ の 2 つの交流電圧を、直列につないだとします（電圧は足し算）。

$$
v_1(t)=3\cos(\omega t)\ \mathrm{V},\qquad v_2(t)=4\cos\left(\omega t+\tfrac{\pi}{2}\right)\ \mathrm{V}
$$

$v_2$ は、$v_1$ より位相が $90^\circ$ 進んでいます。$\cos$ と $\cos$ の足し算を加法定理で整理するのは面倒ですが、複素振幅で書くと

$$
v_1+v_2=\mathrm{Re}\left[\left(3+4e^{i\pi/2}\right)e^{i\omega t}\right]=\mathrm{Re}\left[(3+4i)\,e^{i\omega t}\right]
$$

と、複素数の足し算 1 回で済みます。$3+4i$ の絶対値は $5$、偏角は約 $0.927\ \mathrm{rad}$ なので、

$$
v_1+v_2=5\cos(\omega t+0.927)\ \mathrm{V}
$$

です。振幅が $3+4=7\ \mathrm{V}$ にならないのは、2 つの振動の山の時刻がずれているからです（複素平面で $3$ の矢印と $4i$ の矢印を足すと、直角に曲がってつながるので、合計の長さが $7$ でなく $5$ になるのと同じです）。商用電源の東日本の周波数 $50\ \mathrm{Hz}$（第5回）の $\omega=2\pi\times50\approx314\ \mathrm{rad/s}$ で、時間のグラフを描いて確かめます。

```python
f_hz = 50.0                         # 周波数 [Hz]
omega_ac = 2 * np.pi * f_hz         # 角振動数 [rad/s]
t = np.linspace(0, 0.04, 800)       # 時間 [s]（2 周期分）

v1 = 3 * np.cos(omega_ac * t)
v2 = 4 * np.cos(omega_ac * t + np.pi / 2)

amp = 3 + 4 * np.exp(1j * np.pi / 2)         # 複素振幅の足し算
print("複素振幅:", np.round(amp, 10))
print(f"振幅 = {abs(amp):.4f} V,  位相 = {np.angle(amp):.4f} rad = {np.degrees(np.angle(amp)):.2f} 度")

v_sum = np.real(amp * np.exp(1j * omega_ac * t))      # 複素数で出した合成
print(f"直接足した v1 + v2 との最大の差 = {np.abs(v_sum - (v1 + v2)).max():.2e} V")

fig, ax = plt.subplots()
ax.plot(t * 1000, v1, label="$v_1$ = 3cos(ωt)")
ax.plot(t * 1000, v2, label="$v_2$ = 4cos(ωt + π/2)")
ax.plot(t * 1000, v1 + v2, "k", lw=2, label="合計（複素数で出した振幅 5 V）")
ax.set_xlabel("時間 t [ms]")
ax.set_ylabel("電圧 v [V]")
ax.legend()
plt.show()
```

合計の最大値は約 $5\ \mathrm{V}$ で、複素数で出した結果と、直接足した結果は（丸め誤差を除いて）一致します。**実際の電圧は、複素数の実部の実数**です。複素数は、足し算・微分を楽にするための道具で、測るのは実部です。

### やってみよう

`v2` の位相を `np.pi / 2` から `np.pi`（逆向き）や `0`（同じ向き）に変えて、`amp` の式も同じように直し、合計の振幅が $1\ \mathrm{V}$ や $7\ \mathrm{V}$ になることを確かめましょう。グラフの凡例の文字も合わせて直します。

## 例題

### 問1：複素数の四則と絶対値（値を変えるだけ）

$z_1=2+3i$、$z_2=1-4i$ について、次を求めてください。Python の `1j` で計算し、(1) と (2) は手計算とも比べます。

(1) $z_1+z_2$、$z_1z_2$
(2) $|z_1|$、$z_1$ の偏角（度）、$z_1\bar z_1$
(3) $z_1/z_2$（分母に共役を掛ける方法で、手計算も）

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。複素数の割り算 (2+3i)/(1-4i) で、分母を実数にするために何を掛ければよいか、なぜそれで分母が実数になるかを教えてください」

### 問2：極形式で回転と累乗（コードを少し変える）

(1) $z=1+i$ を極形式 $r(\cos\theta+i\sin\theta)$ で表してください。
(2) 「長さを掛けて、角度を足す」を使って、$(1+i)^8$ を手計算で求め、Python でも確かめてください。
(3) $3+0i$ を反時計回りに $60^\circ$ 回転させた点を、`cmath.rect` か、$e^{i\cdot60^\circ}$ を掛ける方法で求めてください。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。(1+i)^8 を極形式で考えるとき、長さと偏角はそれぞれ何乗・何倍になりますか」

### 問3：3倍角の公式をオイラーの公式から出す（自分で考える）

$(\cos\theta+i\sin\theta)^3=\cos3\theta+i\sin3\theta$ （$e^{i\theta}$ を 3 乗すると $e^{3i\theta}$ になることから）の左辺を展開して、$\cos3\theta$ と $\sin3\theta$ を、$\cos\theta$ と $\sin\theta$ で表してください。結果を、$\theta=0.5\ \mathrm{rad}$ の数値で確かめ、SymPy の `sp.expand_trig` とも比べてください。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。(c + i s)^3 を展開したとき、実部と虚部はそれぞれどの項になりますか。i^2 と i^3 をどう使いますか」

### 問4：振動の合成と三相交流（自分で考える）

(1) $5\cos(\omega t)\ \mathrm{V}$ と $5\cos(\omega t+120^\circ)\ \mathrm{V}$ を足した電圧を、複素振幅の足し算で $A\cos(\omega t+\varphi)$ の形にしてください。$A$ と $\varphi$ はいくらですか。時間のグラフで、直接足した結果と重ねて確かめてください。

(2) これに、さらに $5\cos(\omega t+240^\circ)\ \mathrm{V}$ を足すと、合計はどうなりますか。複素数で考えて、確かめてください（この 3 つは、発電所から送る三相交流の 3 本の電圧と同じ組み合わせです）。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。振幅 5、位相 0° と 120° の2つの複素振幅を複素平面に描くと、足した矢印の長さと向きはどうなりますか」

## この回のポイント

- 複素数 $z=a+bi$（$i^2=-1$）は、複素平面の点（矢印、第7回のベクトル）。足し算は矢印をつなぐこと。絶対値 $|z|$ と偏角で極形式 $r(\cos\theta+i\sin\theta)$ に書け、掛け算は「長さを掛けて、角度を足す」（回転）。共役との積 $z\bar z=|z|^2$ は実数。Python は `1j`、`abs`、`np.angle`、`cmath`
- オイラーの公式 $e^{i\theta}=\cos\theta+i\sin\theta$ は、$e^x$ の級数に $x=i\theta$ を入れ、実部と虚部に分けると $\cos$ と $\sin$ の級数になることから出る（$\theta$ はラジアン）。$|e^{i\theta}|=1$。加法定理は $e^{i\alpha}e^{i\beta}=e^{i(\alpha+\beta)}$ から出る
- $e^{i\omega t}$ は単位円を回る点で、実部（影）が $\cos(\omega t)$ の振動。微分すると $i\omega$ を掛けるだけ。同じ角振動数の振動の足し算は、複素振幅の足し算になる。複素数は計算の道具で、測る量は実部の実数。次の第13回「振動の式を解く（2階の線形微分方程式）」で使う

## 解答

### 問1の解答

```python
z1 = 2 + 3j
z2 = 1 - 4j

print("(1) z1 + z2 =", z1 + z2)
print("    z1 * z2 =", z1 * z2)
print("(2) |z1| =", abs(z1), "  偏角 =", np.degrees(np.angle(z1)), "度")
print("    z1 * 共役 =", z1 * z1.conjugate())
print("(3) z1 / z2 =", z1 / z2)
print("    手計算：", (2 + 3j) * (1 + 4j) / ((1 - 4j) * (1 + 4j)))
```

(1) $z_1+z_2=3-i$、$z_1z_2=2-8i+3i-12i^2=14-5i$ です。

(2) $|z_1|=\sqrt{4+9}=\sqrt{13}\approx3.606$、偏角は $\tan^{-1}(3/2)\approx56.31^\circ$（第1象限なので、そのままです）、$z_1\bar z_1=|z_1|^2=13$ で、実数になります。

(3) 分母に $\bar z_2=1+4i$ を掛けると、分母は $1+16=17$、分子は $(2+3i)(1+4i)=2+8i+3i+12i^2=-10+11i$ で、$z_1/z_2=\dfrac{-10+11i}{17}\approx-0.588+0.647i$ です。

### 問2の解答

(1) $r=\sqrt{1+1}=\sqrt2$、偏角は $45^\circ$（$\pi/4$）なので $1+i=\sqrt2\,(\cos45^\circ+i\sin45^\circ)$ です。

(2) 8 乗では、長さは $(\sqrt2)^8=16$、偏角は $45^\circ\times8=360^\circ$ です。だから $(1+i)^8=16(\cos360^\circ+i\sin360^\circ)=16$ です。

(3) $e^{i\cdot60^\circ}$（長さ 1、偏角 $60^\circ$）を掛けるので、長さは $3$ のまま、偏角が $0^\circ+60^\circ=60^\circ$ になります。$3(\cos60^\circ+i\sin60^\circ)=1.5+2.598i$ です。

```python
z = 1 + 1j
print("(1) 長さ・偏角（度）:", abs(z), np.degrees(np.angle(z)))
print("(2) (1+i)^8 =", z ** 8)
print("    極形式から:", abs(z) ** 8 * np.exp(1j * 8 * np.angle(z)))   # 丸め誤差の分だけ 0 でない虚部

p = 3 + 0j
print("(3) 回転後:", p * np.exp(1j * np.radians(60)))
print("    cmath.rect:", cmath.rect(3, np.radians(60)))
```

(2) の Python の値は、`z ** 8` では $16+0i$ とぴったりになります。極形式（`np.exp` と `np.angle`）を通した計算では、丸め誤差で、虚部が $10^{-15}$ 程度の小さな数になります。

### 問3の解答

$c=\cos\theta$、$s=\sin\theta$ とします。

$$
(c+is)^3=c^3+3c^2(is)+3c(is)^2+(is)^3=c^3-3cs^2+i\left(3c^2s-s^3\right)
$$

（$i^2=-1$、$i^3=-i$ を使いました）。実部と虚部を比べて

$$
\cos3\theta=\cos^3\theta-3\cos\theta\sin^2\theta,\qquad
\sin3\theta=3\cos^2\theta\sin\theta-\sin^3\theta
$$

です。$\sin^2=1-\cos^2$ を使うと、$\cos3\theta=4\cos^3\theta-3\cos\theta$ になります。

```python
th = 0.5
c, s = np.cos(th), np.sin(th)
print("cos3θ:", np.cos(3 * th), "  公式:", c**3 - 3 * c * s**2)
print("sin3θ:", np.sin(3 * th), "  公式:", 3 * c**2 * s - s**3)

x = sp.symbols("x", real=True)
print("SymPy cos(3x) =", sp.expand_trig(sp.cos(3 * x)))
print("SymPy sin(3x) =", sp.expand_trig(sp.sin(3 * x)))
```

SymPy は $\cos3x=4\cos^3x-3\cos x$、$\sin3x=-4\sin^3x+3\sin x$ の形で出します。$\sin3\theta$ は、$\cos^2=1-\sin^2$ を使えば $3\sin\theta-4\sin^3\theta$ となり、上の式と一致します。

### 問4の解答

(1) 複素振幅は $5+5e^{i\cdot120^\circ}=5\left(1-\tfrac12+i\tfrac{\sqrt3}{2}\right)=5\left(\tfrac12+i\tfrac{\sqrt3}{2}\right)=5e^{i\cdot60^\circ}$ です。だから $A=5\ \mathrm{V}$、$\varphi=60^\circ$（$\pi/3$）で、合計は $5\cos(\omega t+60^\circ)\ \mathrm{V}$ です。同じ振幅 5 V の 2 つを足しても、位相が $120^\circ$ ずれているので、合計の振幅は $10\ \mathrm{V}$ ではなく $5\ \mathrm{V}$ になります。

(2) $5+5e^{i\cdot120^\circ}+5e^{i\cdot240^\circ}=0$ で、合計は常に $0\ \mathrm{V}$ です（複素平面で、長さの同じ 3 本の矢印が $120^\circ$ ずつずれて、閉じた正三角形になるため）。

```python
omega_ac = 2 * np.pi * 50
t = np.linspace(0, 0.04, 800)

phis = np.radians([0, 120, 240])
amps = 5 * np.exp(1j * phis)          # 複素振幅

amp12 = amps[0] + amps[1]
print(f"(1) 振幅 = {abs(amp12):.4f} V,  位相 = {np.degrees(np.angle(amp12)):.2f} 度")

v12_direct = 5 * np.cos(omega_ac * t) + 5 * np.cos(omega_ac * t + phis[1])
v12_cplx = np.real(amp12 * np.exp(1j * omega_ac * t))
print(f"    直接足した結果との最大の差 = {np.abs(v12_direct - v12_cplx).max():.2e} V")

amp123 = amps.sum()
print(f"(2) 3 つの和の複素振幅の大きさ = {abs(amp123):.2e} V（丸め誤差のみ）")

fig, ax = plt.subplots()
ax.plot(t * 1000, v12_direct, label="直接足した結果")
ax.plot(t * 1000, v12_cplx, "r--", label="複素振幅で出した結果 5cos(ωt+60°)")
ax.set_xlabel("時間 t [ms]")
ax.set_ylabel("電圧 v [V]")
ax.legend()
plt.show()
```

次の回：第13回「振動の式を解く（2階の線形微分方程式）」
