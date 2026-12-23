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

# 教材1「物理のための数学」第2部 第25回　フーリエ変換

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/1_math/part2/25_fourier_transform.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

スマホの音楽認識アプリや、チューナーアプリは、マイクで拾った音の波形から「どの高さの音がどれだけ入っているか」を読み取っています。第24回「波を正弦波の足し算に分ける（フーリエ級数）」では、**くり返す**波を正弦波に分けました。この回では、くり返さない波（1回だけのパルスなど）にも同じことをする**フーリエ変換**と、それをコンピュータで計算する**FFT**（高速フーリエ変換）を学び、音の信号から周波数（振動数と同じ意味の言葉です）を読み取ります。

**この回でできるようになること**

- 周期を無限に長くするとフーリエ級数がフーリエ変換になる流れを説明し、変換と逆変換の式（$2\pi$ の置き場所が本によって違うこと）を書ける
- ガウス関数と矩形の関数のフーリエ変換を、式と数値で確かめ、「時間で狭いと周波数で広い」という関係を説明できる
- `numpy.fft` で信号の周波数成分を求め、サンプリング周波数・ナイキスト周波数・エイリアシングを理解して、周波数の軸を正しく作れる
- 和音、うなり、雑音に埋もれた信号から、周波数を読み取れる

**先に済ませておく回**：第4回「積分の復習：少しずつ足し合わせる」、第12回「複素数と、指数関数と三角関数をつなぐ式（オイラーの公式）」、第24回「波を正弦波の足し算に分ける（フーリエ級数）」（特に複素数の形の節）

```python
!pip install matplotlib-fontja
```

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib_fontja
from scipy.signal import find_peaks

def integrate(y, x):
    """台形公式による数値積分"""
    return np.sum((y[1:] + y[:-1]) * np.diff(x)) / 2
```

## 周期を長くすると、フーリエ級数がフーリエ変換になる

第24回では、周期 $T$ [s] の関数を、複素数の形で

$$
f(t)=\sum_{n=-\infty}^{\infty}c_n\,e^{2\pi i\,nt/T},\qquad c_n=\frac1T\int_{-T/2}^{T/2}f(t)\,e^{-2\pi i\,nt/T}\,dt
$$

と書きました（第24回の $x=2\pi t/T$ の置き換えです）。$n$ 番目の成分の振動数は $f_n=n/T$ [Hz] で、隣の成分との間隔は $\Delta f=1/T$ です。

ここで、1回だけのパルス（たとえば、ひと打ちの音）を考えます。1回だけの波は、「周期 $T$ をどんどん長くした」ものとみなせます。$T$ を大きくすると、成分の間隔 $\Delta f=1/T$ は細かくなり、成分の並びは、振動数 $f$ について切れ目のない（連続の）曲線に近づきます。そこで、$Tc_n$ を、振動数 $f=n/T$ の関数として

$$
F(f)=\int_{-\infty}^{\infty}f(t)\,e^{-2\pi i\,ft}\,dt
$$

と定義します。これが**フーリエ変換**です。$c_n=F(n/T)/T$ なので、成分の足し算 $\sum_n c_n e^{2\pi i nt/T}$ は、$\sum_n F(f_n)\,e^{2\pi i f_nt}\,\Delta f$ と書け、$\Delta f\to0$ では積分（第4回の、少しずつ足し合わせる考え方）になります。

$$
f(t)=\int_{-\infty}^{\infty}F(f)\,e^{2\pi i\,ft}\,df
$$

これが**逆フーリエ変換**で、$F(f)$ から元の波 $f(t)$ が戻ります（ここでは、$f(t)$ に、積分できないほど乱れた形や、無限に大きくなる形はないものとします）。

次元（単位）を確かめましょう。$f(t)$ が電圧 [V] なら、$F(f)$ は電圧に時間 [s] を掛けたもので、[V·s] ＝ [V/Hz] です。「1 Hz あたりの電圧」という意味で、これを**スペクトル**（周波数ごとの成分の分布）といいます。

本当に $c_n=F(n/T)/T$ になっているか、数値で確かめましょう。形が簡単で、変換した結果も同じ形になる $g(t)=e^{-\pi t^2}$（$t$ [s] を数として扱います）を使います。この関数のフーリエ変換は $F(f)=e^{-\pi f^2}$ になります（次の節で一般の幅について確かめます）。

```python
def g(t):
    return np.exp(-np.pi * t ** 2)

f_curve = np.linspace(-3, 3, 400)
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.plot(f_curve, np.exp(-np.pi * f_curve ** 2), color="gray", label="F(f) = exp(-π f²)")
for T, color in [(4, "tab:blue"), (16, "tab:red")]:
    t = np.linspace(-T / 2, T / 2, 40001)
    n = np.arange(-int(3 * T), int(3 * T) + 1)
    c = np.array([integrate(g(t) * np.exp(-2j * np.pi * k * t / T), t) / T for k in n])
    ax.plot(n / T, (T * c).real, "o", ms=4, color=color, label=f"T c_n（周期 T = {T} s）")
    if T == 4:
        print("T = 4 s、n = 2：T c_n =", round((T * c[n == 2][0]).real, 5), "、F(2/4) =", round(np.exp(-np.pi * 0.5 ** 2), 5))
ax.set_xlabel("振動数 f [Hz]")
ax.set_ylabel("T c_n  と  F(f)")
ax.grid(True, alpha=0.3)
ax.legend()
plt.show()
```

周期 $T$ を 4 s から 16 s に長くすると、点の間隔が $1/T$ に細かくなり、どちらの点も灰色の曲線 $F(f)$ の上に乗っています。周期を長くするほど、「離れた成分の並び」が「連続した曲線」に見えてきます。

### 規約が本によって違う

フーリエ変換の式は、本やソフトによって、$2\pi$ の置き場所が違います。どれも同じことを表しているので、読むときは**最初に規約を確かめる**習慣をつけましょう。

| 流儀 | 変換 | 逆変換 |
|---|---|---|
| 振動数 $f$ [Hz] を使う（この回） | $F(f)=\displaystyle\int f(t)e^{-2\pi i ft}dt$ | $f(t)=\displaystyle\int F(f)e^{2\pi i ft}df$ |
| 角振動数 $\omega=2\pi f$ [rad/s] を使う（物理でよく見る） | $F(\omega)=\displaystyle\int f(t)e^{-i\omega t}dt$ | $f(t)=\dfrac1{2\pi}\displaystyle\int F(\omega)e^{i\omega t}d\omega$ |
| 対称な形（量子力学の本でよく見る） | $F(\omega)=\dfrac1{\sqrt{2\pi}}\displaystyle\int f(t)e^{-i\omega t}dt$ | $f(t)=\dfrac1{\sqrt{2\pi}}\displaystyle\int F(\omega)e^{i\omega t}d\omega$ |

変換と逆変換を続けて行うと元に戻る、という性質を保つために、角振動数 $\omega$ を使う流儀では、変換と逆変換の前に付く数の積が $1/(2\pi)$ になるように置いてあります（振動数 $f$ を使う流儀では、$2\pi$ が指数の中に入るので、前に付く数は要りません）。また、符号（$e^{-i\cdots}$ を変換に付けるか、逆変換に付けるか）も本によって逆のことがあります。この回では、$e^{-2\pi i ft}$ を変換に付ける流儀（NumPy の `numpy.fft` と同じ符号）で書き進めます。

## ガウス関数の変換はガウス関数：幅の積が一定

ガウス関数 $f(t)=e^{-t^2/(2\sigma^2)}$（中心が $t=0$ で、$\sigma$ [s] が幅の目安）のフーリエ変換は、

$$
F(f)=\sigma\sqrt{2\pi}\;e^{-2\pi^2\sigma^2f^2}
$$

になります（ガウス積分 $\int e^{-ax^2}dx=\sqrt{\pi/a}$ を使った計算で、第28回「物理によく出る積分（ガウス積分）と、大きな数の近似（スターリングの公式）」で扱います。ここでは結果だけ使い、数値で確かめます）。$F(f)$ もガウス関数で、その幅（標準偏差にあたる量）は $\sigma_f=\dfrac1{2\pi\sigma}$ です。つまり

$$
\sigma\cdot\sigma_f=\frac1{2\pi}
$$

と、幅の**積が一定**です。時間で細く尖った波は、周波数ではべったり広がり、時間で広くゆったりした波は、周波数では細く尖ります。

```python
t = np.linspace(-20, 20, 200001)
for sigma in [0.5, 1.0]:
    x = np.exp(-t ** 2 / (2 * sigma ** 2))
    for f in [0.0, 0.3, 1.0]:
        numeric = integrate(x * np.exp(-2j * np.pi * f * t), t)
        formula = sigma * np.sqrt(2 * np.pi) * np.exp(-2 * np.pi ** 2 * sigma ** 2 * f ** 2)
        print(f"σ = {sigma}：f = {f} Hz で 数値 {numeric.real:.5f}（虚部 {abs(numeric.imag):.1e}）、式 {formula:.5f}")
```

数値積分と式が一致しています（虚部が $0$ に近いのは、$f(t)$ が偶関数だからです。第24回の、偶関数は $\cos$ だけで書ける、という話と同じです）。

幅を変えたときの形を並べましょう。

```python
t = np.linspace(-3, 3, 600)
f = np.linspace(-3, 3, 600)

fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
for sigma, color in [(0.25, "tab:red"), (0.5, "tab:orange"), (1.0, "tab:blue")]:
    axes[0].plot(t, np.exp(-t ** 2 / (2 * sigma ** 2)), color=color, label=f"σ = {sigma} s")
    axes[1].plot(f, sigma * np.sqrt(2 * np.pi) * np.exp(-2 * np.pi ** 2 * sigma ** 2 * f ** 2),
                 color=color, label=f"σ = {sigma} s（σ_f = {1 / (2 * np.pi * sigma):.2f} Hz）")
axes[0].set_xlabel("時間 t [s]")
axes[0].set_ylabel("波の値（任意単位）")
axes[1].set_xlabel("振動数 f [Hz]")
axes[1].set_ylabel("F(f) [任意単位 × s]")
for ax in axes:
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
plt.tight_layout()
plt.show()
```

左で細い（$\sigma=0.25$ s）赤い波は、右では一番広がっています。

これは、「時間のはっきりした信号は、周波数があいまいになる」という、避けられない関係です。たとえば、「ポン」という短い音は、はっきりした高さを感じにくく、長く伸ばした音ほど高さがはっきりします。ガウス関数は、この積が最小になる形です。

「最小」を式で言うときは、広がりを、波を 2 乗した $|f(t)|^2$ と $|F(f)|^2$ の標準偏差 $\Delta t$ [s]、$\Delta f$ [Hz] で測ります（ここの $\Delta$ は、間隔ではなく、広がりの記号です）。すると、どんな形の波でも

$$
\Delta t\,\Delta f\ge\frac1{4\pi}
$$

が成り立ちます（証明は省きます）。ガウス関数で確かめましょう。2 乗すると $e^{-t^2/(2\sigma^2)}$ は $e^{-t^2/\sigma^2}$ になり、幅は $1/\sqrt2$ 倍に縮むので、$\Delta t=\sigma/\sqrt2$、同じく $\Delta f=\sigma_f/\sqrt2$ です。積は $\dfrac12\cdot\dfrac1{2\pi}=\dfrac1{4\pi}$ で、ちょうど等号になります。

量子力学では、位置の広がりと運動量の広がりについて、同じ数学の関係が不確定性関係 $\Delta x\,\Delta p\ge\hbar/2$ として現れます（粒子の波を、位置の関数と波数の関数の、フーリエ変換の組として見るためです。詳しくは教材7 第14回「位置と運動量は同時に決まらない（不確定性関係）」で学びます。波の固まりの広がりと周波数の関係は、教材3 第15回「波の固まりの進み方（波束と群速度）」にも出てきます）。

### やってみよう

- 上の 1 つ目のコードの `sigma` を $0.1$、$2.0$ にして、式との一致が続くか確かめましょう
- 2 つ目のコードで、$\sigma=0.25$ の波を $\sigma=0.05$ にすると、右の図の広がりはどうなるか、予想してから動かしましょう

## 矩形の変換は sinc

次に、長さ $a$ [s] の間だけ値 $1$ で、それ以外は $0$ の**矩形**（長方形）の波を考えます。

$$
f(t)=\begin{cases}1&(|t|<a/2)\\0&(\text{それ以外})\end{cases}
$$

変換は、第5回「三角関数・指数関数・対数関数の微分と積分」の積分で、直接計算できます。

$$
F(f)=\int_{-a/2}^{a/2}e^{-2\pi i ft}dt=\frac{e^{-\pi i fa}-e^{\pi i fa}}{-2\pi i f}=\frac{\sin(\pi fa)}{\pi f}=a\,\frac{\sin(\pi fa)}{\pi fa}
$$

最後の形の $\dfrac{\sin\pi x}{\pi x}$ を **sinc 関数**といい、NumPy では `np.sinc(x)` で計算します（$x=0$ の値は $1$ です。`np.sinc` の中の $\pi$ は、すでに含まれています）。$F(0)=a$ は、波の面積（高さ $1$ × 幅 $a$）に等しくなっています。$F(f)=0$ になるのは $fa=\pm1,\ \pm2,\ \dots$、つまり $f=\pm1/a,\ \pm2/a,\ \dots$ のときです。

```python
t = np.linspace(-5, 5, 400001)
f = np.linspace(-6, 6, 1200)

fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
for a, color in [(1.0, "tab:blue"), (2.0, "tab:red")]:
    axes[0].plot([-a / 2, -a / 2, a / 2, a / 2], [0, 1, 1, 0], color=color, label=f"a = {a} s")
    axes[1].plot(f, a * np.sinc(f * a), color=color, label=f"a = {a} s")
    numeric = integrate((np.abs(t) < a / 2) * np.exp(-2j * np.pi * 0.7 * t), t).real
    print(f"a = {a} s：f = 0.7 Hz で 数値積分 {numeric:.4f}、式 {a * np.sinc(0.7 * a):.4f}、"
          f"最初の 0 は f = {1 / a} Hz")
axes[0].set_xlabel("時間 t [s]")
axes[0].set_ylabel("波の値")
axes[1].set_xlabel("振動数 f [Hz]")
axes[1].set_ylabel("F(f) [s]")
for ax in axes:
    ax.grid(True, alpha=0.3)
    ax.legend()
plt.tight_layout()
plt.show()
```

ここでも、幅 $a$ が大きい（長い）矩形ほど、変換の中央の山の幅 $2/a$ は狭くなります。右の図の**横にのびる小さな波（サイドローブ）**は、矩形の角が急に切り立っているために残ります。第24回の矩形波で、とびがあると係数が $1/n$ でしか小さくならなかったのと、同じ理由です。

## コンピュータで計算する：離散フーリエ変換と FFT

コンピュータが扱う信号は、$\Delta t$ [s] ごとに測った $N$ 個の数 $x_0,\ x_1,\ \dots,\ x_{N-1}$（$x_k=x(k\Delta t)$）です。積分を和に置き換えた

$$
X_m=\sum_{k=0}^{N-1}x_k\,e^{-2\pi i\,mk/N}\qquad(m=0,\ 1,\ \dots,\ N-1)
$$

を**離散フーリエ変換**（DFT）といいます。$N$ 個の数から $N$ 個の数ができます。直接計算すると、$N^2$ 回の掛け算が必要ですが、**FFT**（高速フーリエ変換）は、同じ結果をおよそ $N\log N$ 回の計算で出します。データが 100 万個なら、およそ 5 万倍速くなる計算です（比 $N/\log_2N\approx10^6/20$）。`numpy.fft.fft` が FFT です。定義の式どおりに計算した結果と一致するか、小さな例で確かめましょう。

```python
rng = np.random.default_rng(0)
N = 8
x = rng.normal(size=N)

k = np.arange(N)
m = k.reshape(-1, 1)
X_direct = (x * np.exp(-2j * np.pi * m * k / N)).sum(axis=1)   # 定義の式をそのまま計算
X_fft = np.fft.fft(x)

print("最大のずれ：", np.max(np.abs(X_direct - X_fft)))
```

ずれは $10^{-15}$ 程度（計算の丸め誤差）です。ここで注意が 2 つあります。

- `np.fft.fft` は、式の前に $1/N$ などを付けません。そのため、振幅 $A$ の正弦波では、ピークの大きさ（絶対値 $|X_m|$）が $AN/2$ になります（振動数が、次に述べる $f_m$ の格子の点にちょうど乗るとき）
- $X_m$ の $m$ が、何 Hz に当たるかは、サンプリングの間隔 $\Delta t$ で決まります

$X_m$ に対応する振動数は、$f_m=m/(N\Delta t)$ です。$N\Delta t$ は記録した時間の長さ $T_{\text{記録}}$ [s] なので、振動数の間隔は $1/T_{\text{記録}}$（長く記録するほど細かく分けられる）です。1 秒あたりのサンプル数 $f_s=1/\Delta t$ [Hz] を**サンプリング周波数**といい、$f_m=m\,f_s/N$ と書けます。ただし、$m$ が $N/2$ より大きい後ろ半分は、負の振動数 $(m-N)f_s/N$ の成分として読みます（$e^{-2\pi i\,mk/N}$ の $m$ を $m-N$ に変えても、$e^{2\pi i k}=1$ が掛かるだけで値が同じだからです）。この軸を、負の側も含めて作る関数が `np.fft.fftfreq(N, d=Δt)` です。実数の信号では、負の振動数の成分は、正の振動数の成分の複素共役（第24回）で、情報が重なるので、正の側だけを返す `np.fft.rfft` と `np.fft.rfftfreq` がよく使われます。

まず、振幅 $1.5$、振動数 $50$ Hz の正弦波で、使い方を確かめます。

```python
fs = 1000.0                          # サンプリング周波数 [Hz]
T_rec = 1.0                          # 記録の長さ [s]
N = int(fs * T_rec)
t = np.arange(N) / fs                # 時刻 [s]
x = 1.5 * np.sin(2 * np.pi * 50 * t)

X = np.fft.rfft(x)
freq = np.fft.rfftfreq(N, d=1 / fs)  # 各成分の振動数 [Hz]
amp = 2 * np.abs(X) / N              # 振幅に直す（正の側だけ使うので 2 倍、N で割る）

print("成分の数：", len(freq), "、振動数の間隔：", freq[1] - freq[0], "Hz、最大の振動数：", freq[-1], "Hz")
print("ピークの振動数：", freq[amp.argmax()], "Hz、振幅：", round(amp.max(), 4))

fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
axes[0].plot(t[:200], x[:200])
axes[0].set_xlabel("時間 t [s]")
axes[0].set_ylabel("信号 [V]")
axes[1].plot(freq, amp)
axes[1].set_xlabel("振動数 f [Hz]")
axes[1].set_ylabel("振幅 [V]")
axes[1].set_xlim(0, 200)
for ax in axes:
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
```

50 Hz のところに、振幅 $1.5$ のピークが 1 本立ちます。1 つ目のグラフは最初の 0.2 s だけで、50 Hz の波が 10 周期入っています。なお、2 倍するのは正と負の振動数に分かれた成分をまとめるためなので、$0$ Hz（一定の部分）とナイキスト周波数の成分は 2 倍しません（この回の例では、どちらにも信号がないので気にしなくて済みます）。

振動数の軸は、**最大が $f_s/2$** で終わっていることに注目してください。この $f_s/2$ を**ナイキスト周波数**といいます。次の節で、これが何を意味するかを見ます。

## エイリアシング：サンプリングが粗すぎると別の周波数に見える

$\Delta t$ ごとに測るということは、その間の動きは見えないということです。1 周期に 2 点より多く測れない、速い振動は、正しく捉えられず、**低い振動数の波に化けて**見えます。これを**エイリアシング**（折り返し）といいます。映画で、走る車の車輪が、ゆっくり逆向きに回って見える現象も、これと同じ仕組みです。

$f_s=100$ Hz（ナイキスト周波数 $50$ Hz）で、$20$ Hz と $70$ Hz の正弦波を測ってみます。

```python
fs = 100.0
N = 100
t = np.arange(N) / fs
freq = np.fft.rfftfreq(N, d=1 / fs)

for f0 in [20, 70]:
    x = np.sin(2 * np.pi * f0 * t)
    amp = 2 * np.abs(np.fft.rfft(x)) / N
    print(f"信号の振動数 {f0} Hz → 読み取れたピーク {freq[amp.argmax()]} Hz")

# 時間の側でも見てみる：細かい時刻で描いた本当の波と、100 Hz で測った点
t_fine = np.linspace(0, 0.1, 2000)
fig, ax = plt.subplots(figsize=(8, 3.4))
ax.plot(t_fine, np.sin(2 * np.pi * 70 * t_fine), color="tab:blue", lw=1, label="本当の波（70 Hz）")
ax.plot(t[:11], np.sin(2 * np.pi * 70 * t[:11]), "o", color="tab:red", label="100 Hz で測った点")
ax.plot(t_fine, -np.sin(2 * np.pi * 30 * t_fine), color="tab:red", lw=1, ls="--", label="点を通る 30 Hz の波（符号反転）")
ax.set_xlabel("時間 t [s]")
ax.set_ylabel("信号")
ax.grid(True, alpha=0.3)
ax.legend(fontsize=8, loc="lower left")
plt.show()
```

70 Hz の波が、30 Hz に見えています。理由は、$\sin(2\pi\cdot70\,t_k)$ に $t_k=k/100$ を入れると、$\sin(2\pi\cdot0.7k)=\sin(2\pi k-2\pi\cdot0.3k)=-\sin(2\pi\cdot0.3k)$ となり、30 Hz の波（符号が逆）の点と、まったく同じ値になるからです。信号の振動数 $f_0$ が $f_s/2$ を超えると、いちばん近い $f_s$ の整数倍との差の大きさ（$0$ から $f_s/2$ の範囲に折り返した位置）に現れます（$f_0=70$、$f_s=100$ なら $|70-100|=30$）。

対策は、$f_s$ を信号に含まれる最大の振動数の 2 倍より大きくすること、または、サンプリング前に高い成分を、フィルタで取り除くことです。音楽 CD は、人の可聴域の上限（約 20 kHz）を守るため、$f_s=44.1$ kHz（ナイキスト周波数 22.05 kHz）を使っています。

## 実例：音の信号から周波数を読み取る

ここからは、実際の音のような信号を作り、周波数を読み取ります。マイクで録った音も、数の並びという意味では同じものです。音の高さの基準は、標準の調律（平均律で、ラ（A4）= 440 Hz。1 オクターブ上がると振動数が 2 倍で、半音上がるごとに $2^{1/12}$ 倍）を使います。

### 和音

ド・ミ・ソの和音（C のコード）を作ります。ドは、ラの 9 半音下なので $440\times2^{-9/12}$ Hz、ミは 5 半音下、ソは 2 半音下です。

```python
fs = 8000.0                  # サンプリング周波数 [Hz]（ナイキスト周波数 4000 Hz）
T_rec = 2.0                  # 記録の長さ [s]
N = int(fs * T_rec)
t = np.arange(N) / fs

note_freq = {"ド": 440 * 2 ** (-9 / 12), "ミ": 440 * 2 ** (-5 / 12), "ソ": 440 * 2 ** (-2 / 12)}
chord = sum(np.sin(2 * np.pi * f0 * t) for f0 in note_freq.values())

freq = np.fft.rfftfreq(N, d=1 / fs)
amp = 2 * np.abs(np.fft.rfft(chord)) / N

peaks, _ = find_peaks(amp, height=0.3)   # 振幅 0.3 以上のピークの位置（番号）を探す
for p in peaks:
    print(f"ピーク {freq[p]:.1f} Hz、振幅 {amp[p]:.2f}")
print("もとの振動数：", {k: round(v, 2) for k, v in note_freq.items()}, "Hz")

fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
axes[0].plot(t[:400], chord[:400])
axes[0].set_xlabel("時間 t [s]")
axes[0].set_ylabel("信号（任意単位）")
axes[1].plot(freq, amp)
axes[1].set_xlim(0, 800)
axes[1].set_xlabel("振動数 f [Hz]")
axes[1].set_ylabel("振幅（任意単位）")
for ax in axes:
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
```

時間の波形は複雑で、何の音が入っているか分かりませんが、スペクトルには 3 本のピークが立ちます。読み取った値は、もとの振動数と $0.5$ Hz 以内で一致します（振動数の間隔が $1/T_{\text{記録}}=0.5$ Hz なので、それより細かくは読めません）。ドとミの振幅が $1$ より少し小さく出る（約 $0.9$）のは、本当の振動数が、$0.5$ Hz 刻みの格子の点からずれているためです（ソの $391.995$ Hz は、ほぼ格子の上なので $1.00$ です）。

### うなり

少しだけ振動数の違う 2 つの音を同時に鳴らすと、音が周期的に大きくなったり小さくなったりします。これが**うなり**です。$\sin2\pi f_1t+\sin2\pi f_2t=2\cos\bigl(2\pi\tfrac{f_1-f_2}{2}t\bigr)\sin\bigl(2\pi\tfrac{f_1+f_2}{2}t\bigr)$（高校の和積の公式）なので、平均の振動数 $(f_1+f_2)/2$ の波が、$|\cos(\cdots)|$ の形で強弱し、強弱の回数は 1 秒あたり $|f_1-f_2|$ 回です。

440 Hz と 444 Hz を、記録の長さ $2$ s と $0.1$ s で解析します。

```python
fs = 8000.0
fig, axes = plt.subplots(2, 2, figsize=(11, 6))
for row, T_rec in enumerate([2.0, 0.1]):
    N = int(fs * T_rec)
    t = np.arange(N) / fs
    beat = np.sin(2 * np.pi * 440 * t) + np.sin(2 * np.pi * 444 * t)
    freq = np.fft.rfftfreq(N, d=1 / fs)
    amp = 2 * np.abs(np.fft.rfft(beat)) / N
    peaks, _ = find_peaks(amp, height=0.5)
    print(f"記録 {T_rec} s（振動数の間隔 {1 / T_rec} Hz）：ピーク", [round(float(freq[p]), 1) for p in peaks])
    axes[row, 0].plot(t, beat, lw=0.6)
    axes[row, 0].set_xlabel("時間 t [s]")
    axes[row, 0].set_ylabel("信号（任意単位）")
    axes[row, 1].plot(freq, amp, ".-")
    axes[row, 1].set_xlim(420, 465)
    axes[row, 1].set_xlabel("振動数 f [Hz]")
    axes[row, 1].set_ylabel("振幅（任意単位）")
    axes[row, 0].set_title(f"記録 {T_rec} s")
for ax in axes.ravel():
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
```

2 s の記録では、440 Hz と 444 Hz の 2 本のピークに分かれ、時間の波形には、$2$ s の間に 8 回の強弱（$4$ Hz × 2 s）が見えます。ところが 0.1 s の記録では、振動数の間隔が $1/0.1=10$ Hz になり、4 Hz 離れた 2 つの音は、**1 本のピークにつながって**しまいます。これは、先の「時間と周波数の幅の積が一定」と同じ関係です。**振動数を細かく見分けたければ、長く記録する必要がある**（振動数の分解能は $1/T_{\text{記録}}$）、と覚えておきましょう。

### 雑音の中の信号

振動数が $1000$ Hz、振幅 $0.2$ の信号に、標準偏差 $1$ の乱れた雑音（毎回ランダムな値で、振動数に偏りのない雑音）を足します。雑音のほうが 5 倍大きいので、波形では信号がほぼ見えません。

```python
fs = 8000.0
T_rec = 2.0
N = int(fs * T_rec)
t = np.arange(N) / fs

rng = np.random.default_rng(0)
noise = rng.normal(0, 1.0, size=N)
signal = 0.2 * np.sin(2 * np.pi * 1000 * t)
measured = signal + noise

freq = np.fft.rfftfreq(N, d=1 / fs)
amp = 2 * np.abs(np.fft.rfft(measured)) / N
k = amp.argmax()
print(f"ピーク：{freq[k]:.1f} Hz、振幅 {amp[k]:.3f}（もとは 0.2）")
print(f"ピーク以外の振幅の平均：{np.delete(amp, k).mean():.3f}、最大：{np.delete(amp, k).max():.3f}")

fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
axes[0].plot(t[:400], measured[:400], lw=0.7, label="測った波形")
axes[0].plot(t[:400], signal[:400], lw=1.5, color="tab:red", label="隠れている信号")
axes[0].set_xlabel("時間 t [s]")
axes[0].set_ylabel("信号 [V]")
axes[0].legend(fontsize=8)
axes[1].plot(freq, amp, lw=0.7)
axes[1].set_xlabel("振動数 f [Hz]")
axes[1].set_ylabel("振幅 [V]")
for ax in axes:
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
```

波形では見えない信号が、スペクトルでは、1000 Hz にはっきり立つピークとして見つかります。雑音は全部の振動数にばらまかれて、1 本あたりの大きさが小さい（平均で約 $0.014$、最大でも約 $0.05$）のに対し、信号は 1 本のピークに集まっているからです。長く記録するほど、雑音の 1 本あたりの大きさは小さくなります（記録を 4 倍に長くすると、雑音のピークは約 $1/2$）。電波望遠鏡や、スマホの通信、地震計などが、小さな信号を取り出すときの基本の考え方です。

## 窓関数（軽く）

FFT は、「記録した区間が、そのままくり返す」ものとして計算します。記録の長さが信号の周期の整数倍でないと、つなぎ目で波が不連続になり、本来ない振動数に成分がもれます（**スペクトル漏れ**）。1 s の記録で、50 Hz（ちょうど 50 周期）と、50.5 Hz（50.5 周期）を比べます。

```python
fs = 1000.0
N = 1000
t = np.arange(N) / fs
freq = np.fft.rfftfreq(N, d=1 / fs)
window = np.hanning(N)          # ハン窓：両端で 0、真ん中で 1 のなめらかな山

fig, ax = plt.subplots(figsize=(8, 3.8))
for f0, win, label, style in [(50.0, None, "50 Hz・窓なし", "-"),
                              (50.5, None, "50.5 Hz・窓なし", "-"),
                              (50.5, window, "50.5 Hz・ハン窓", "-")]:
    x = np.sin(2 * np.pi * f0 * t)
    if win is not None:
        x = x * win
    amp = 2 * np.abs(np.fft.rfft(x)) / N
    if win is not None:
        amp = amp / win.mean()   # 窓で全体が小さくなる分（平均 0.5）を補正する
    ax.semilogy(freq, amp + 1e-12, style, lw=1, label=label)
    print(f"{label}：ピーク {amp.max():.3f}、200 Hz での値 {amp[freq == 200][0]:.2e}")
ax.set_xlim(0, 300)
ax.set_ylim(1e-6, 2)
ax.set_xlabel("振動数 f [Hz]")
ax.set_ylabel("振幅（対数目盛）")
ax.grid(True, alpha=0.3)
ax.legend(fontsize=8)
plt.show()
```

50 Hz は、ぴったり周期が入るので漏れが出ません（200 Hz の値は $10^{-16}$ 程度の丸め誤差のみ）。50.5 Hz の窓なしでは、ピークが約 $0.64$ に小さくなり（本来は $1$）、離れた 200 Hz でも約 $10^{-3}$ の成分がもれます。ハン窓を掛けると、200 Hz の値は約 $10^{-7}$ まで減ります。両端が $0$ になるなめらかな**窓関数**（ハン窓など）を掛けてからフーリエ変換すると、不連続がなくなり、遠くのもれが大きく減ります。代わりに、ピークの幅は少し広がります。つまり、もれを減らすことと、振動数を細かく見分けることは、引き換えです。

### やってみよう

- 「うなり」のコードで、記録の長さを $0.25$ s、$0.5$ s にして、2 本のピークに分かれ始める長さを探しましょう
- 「雑音の中の信号」で、振幅を $0.05$ にしても見つかるか、記録を長くするとどうなるか調べましょう
- 「エイリアシング」で、$f_0=30,\ 45,\ 55,\ 95$ Hz のときに読み取れる振動数を、予想してから確かめましょう

## 例題

### 問1：ナイキスト周波数と振動数の軸（値を変えるだけ）

サンプリング周波数 $f_s=2000$ Hz、データ数 $N=500$ の信号について、`np.fft.rfftfreq` で作った振動数の軸の間隔と、最大の振動数（ナイキスト周波数）を求めましょう。式（$f_s/N$ と $f_s/2$）での値と比べてください。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを 1 つだけください。np.fft.rfftfreq の引数 n と d には、それぞれ何を渡せばよいか、1 つだけ例で教えてください」

### 問2：矩形の幅と、最初の 0（値を変えるだけ）

長さ $a=0.5$ s の矩形の波の変換 $F(f)=a\,\mathrm{sinc}(fa)$ が、最初に $0$ になる振動数を、式から答えましょう。$a=0.5$ s の矩形の波（$f_s=1000$ Hz で、$-2$ s から $2$ s まで記録）を `np.fft.fft` で変換した結果と、式を同じグラフに重ねて確かめてください（FFT の値は $\Delta t$ 倍すると、積分の値に近づきます）。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを 1 つだけください。時刻が負から始まる信号を FFT にかけるとき、位相と、np.fft.ifftshift を使う理由を、1 つだけ説明してください」

### 問3：エイリアシングで消える音（自分で考えて書く）

$f_s=1000$ Hz で、$300$ Hz と $700$ Hz の正弦波（振幅は両方 $1$）を足した信号を、1 s 記録して FFT にかけましょう。何本のピークが立つか、予想してから確かめ、理由を説明してください。$f_s$ を $4000$ Hz にすると、どうなるかも確かめましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを 1 つだけください。700 Hz の正弦波を 1000 Hz で測ると、折り返しで何 Hz に見えるか、考え方を教えてください」

### 問4：雑音に埋もれた 2 つの信号（自分で考えて書く）

$f_s=8000$ Hz、記録 1 s で、振幅 $0.3$ の 600 Hz の信号と、振幅 $0.2$ の 1500 Hz の信号に、標準偏差 $1$ の雑音（`np.random.default_rng(1)`）を足した波を作りましょう。FFT で 2 つの振動数と振幅を求め、記録の長さを 4 倍にするとピークと雑音の大きさの比がどうなるかを調べてください。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを 1 つだけください。FFT の結果から、振幅の大きいピークの位置だけを取り出す scipy.signal.find_peaks の使い方を、1 つの例で教えてください」

## この回のポイント

- フーリエ変換は、周期を無限に長くしたフーリエ級数で、$F(f)=\int f(t)e^{-2\pi i ft}dt$（逆変換は符号が逆）。$2\pi$ の置き場所は本によって違うので、規約を先に確かめる。時間で狭い波は周波数で広く、ガウス関数の変換はガウス関数で幅の積は一定、矩形の変換は sinc になる
- コンピュータでは FFT（`np.fft.rfft`）を使う。成分の振動数は `np.fft.rfftfreq(N, d=1/fs)` で作り、間隔は $1/T_{\text{記録}}$、最大はナイキスト周波数 $f_s/2$。それを超える振動数はエイリアシングで折り返して見える
- 音の信号では、和音の音の高さ、うなりの振動数の差、雑音に埋もれた信号を、スペクトルから読み取れる。細かく見分けるには長く記録する。両端の不連続によるもれは、窓関数で減らせる

## 解答

### 問1の解答

```python
fs = 2000.0
N = 500
freq = np.fft.rfftfreq(N, d=1 / fs)
print("間隔：", freq[1] - freq[0], "Hz（式 fs/N =", fs / N, "Hz）")
print("最大：", freq[-1], "Hz（式 fs/2 =", fs / 2, "Hz）")
```

$N$ が偶数のときは、最大がちょうど $f_s/2=1000$ Hz になります。間隔は、記録の長さ $N/f_s=0.25$ s の逆数 $4$ Hz です。

### 問2の解答

最初の $0$ は $f=1/a=2$ Hz です。

```python
a = 0.5
fs = 1000.0
t = np.arange(-2.0, 2.0, 1 / fs)                 # 時刻 [s]（0 を含む）
x = (np.abs(t) < a / 2).astype(float)

# t = 0 を配列の先頭に回してから FFT にかけ、位相の回転を避ける（ifftshift）
X = np.fft.fft(np.fft.ifftshift(x)) / fs        # Δt 倍して、積分の値に近づける
freq = np.fft.fftfreq(len(x), d=1 / fs)

order = np.argsort(freq)                         # 振動数の小さい順に並べ直す
freq, X = freq[order], X[order]

plt.plot(freq, X.real, label="FFT × Δt")
plt.plot(freq, a * np.sinc(freq * a), "--", label="a sinc(fa)")
plt.xlim(-10, 10)
plt.xlabel("振動数 f [Hz]")
plt.ylabel("F(f) [s]")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()
print("最大のずれ：", np.max(np.abs(X.real - a * np.sinc(freq * a))))
```

2 つの曲線が重なります。時刻の起点（$t=0$）が配列の先頭でないと、変換の値に位相の回転（$e^{-2\pi i f t_0}$ の因子）が掛かって複素数になるので、`ifftshift` で $t=0$ を先頭に回しています。最大のずれは $10^{-3}$ 未満（出力では約 $6\times10^{-4}$）で、矩形の端を、$0.001$ s の格子の点で区切ったことによる、数値の誤差です。

### 問3の解答

```python
for fs in [1000.0, 4000.0]:
    N = int(fs * 1.0)
    t = np.arange(N) / fs
    x = np.sin(2 * np.pi * 300 * t) + np.sin(2 * np.pi * 700 * t)
    freq = np.fft.rfftfreq(N, d=1 / fs)
    amp = 2 * np.abs(np.fft.rfft(x)) / N
    peaks, _ = find_peaks(amp, height=0.5)
    print(f"fs = {fs} Hz：ピーク", [(float(freq[p]), round(float(amp[p]), 2)) for p in peaks])
```

$f_s=1000$ Hz（ナイキスト周波数 $500$ Hz）では、$700$ Hz の波は $|700-1000|=300$ Hz に折り返されます。しかも、$\sin(2\pi\cdot700\,t_k)=-\sin(2\pi\cdot300\,t_k)$（符号が逆）なので、本物の $300$ Hz の波と**打ち消し合って**、2 つの波の足し算は、ほぼ $0$ になります。出力で、振幅 $0.5$ 以上のピークが 1 本もないのは、そのためです（ピークが $1$ 本か $2$ 本、という予想は外れます。エイリアシングは、成分を別の振動数に動かすだけでなく、重なって消すこともあります）。$f_s=4000$ Hz では、ナイキスト周波数が $2000$ Hz なので、$300$ Hz と $700$ Hz の 2 本が、振幅 $1$ で正しく立ちます。

### 問4の解答

```python
fs = 8000.0
for T_rec in [1.0, 4.0]:
    N = int(fs * T_rec)
    t = np.arange(N) / fs
    rng = np.random.default_rng(1)
    x = 0.3 * np.sin(2 * np.pi * 600 * t) + 0.2 * np.sin(2 * np.pi * 1500 * t) + rng.normal(0, 1.0, size=N)
    freq = np.fft.rfftfreq(N, d=1 / fs)
    amp = 2 * np.abs(np.fft.rfft(x)) / N
    peaks, _ = find_peaks(amp, height=0.15)
    typical_noise = np.median(amp)
    print(f"記録 {T_rec} s：雑音の典型的な大きさ（中央値）{typical_noise:.4f}")
    for p in peaks:
        print(f"   ピーク {freq[p]:.1f} Hz、振幅 {amp[p]:.3f}、雑音の中央値の {amp[p] / typical_noise:.0f} 倍")
```

ピークの高さ（振幅）は、記録の長さによらず約 $0.3$ と $0.2$ です（雑音の重なりで、$0.19$ や $0.31$ のように少しばらつきます）。雑音の 1 本あたりの大きさ（中央値）は、記録が 4 倍になると約 $1/2$（$0.0185\to0.0093$）に小さくなるので、ピークは雑音に対して約 2 倍はっきり見えます（$17$ 倍と $10$ 倍が、$32$ 倍と $23$ 倍になります）。

---

次の回：第26回「場所と時間で変わる量の式（偏微分方程式：波動方程式と拡散方程式）」
