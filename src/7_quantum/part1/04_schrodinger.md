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

# 教材7「量子力学」第1部 第4回　シュレーディンガー方程式

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/7_quantum/part1/04_schrodinger.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

**この回でできるようになること**

- 平面波 $e^{i(kx-\omega t)}$ とド・ブロイの関係 $p = \hbar k$、$E = \hbar\omega$、エネルギーの式 $E = p^2/2m + V$ から、シュレーディンガー方程式を「もっともらしく」組み立て、それが導出ではなく仮定（実験で確かめられた決まり）であることを説明する
- 時間を含む式と、時間を含まない式（定常状態の式）の関係を、変数分離で説明する
- 平面波や定常状態が方程式の解になっていることを SymPy で確かめ、成り立つ範囲（光の速さよりずっと遅いとき）を電子顕微鏡の電子の波長で数で確かめる

**先に済ませておく回**：第3回「粒子なのに干渉する（二重スリット）」（確率振幅 $\psi$ と、$|\psi|^2$ が見つかる確率を表すことを使います）。複素数と偏微分を使うので、教材1 第12回「複素数と、指数関数と三角関数をつなぐ式（オイラーの公式）」と教材1 第14回「変数が2つ以上の関数と偏微分」を読んでいると楽です（この回でも、使う所だけ説明します）

```python
# 先頭のセル：グラフで日本語を使うための準備
!pip install -q matplotlib-fontja
```

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib_fontja  # 日本語をグラフに出すため
import sympy as sp
from scipy import constants as const

# 物理定数は scipy.constants の値（CODATA という国際的にまとめられた値）を使う
h = const.h          # プランク定数 [J·s]
hbar = const.hbar    # ディラック定数 ħ = h/(2π) [J·s]
c = const.c          # 真空中の光の速さ [m/s]
e = const.e          # 電気素量 [C]（1 eV = e ジュール）
m_e = const.m_e      # 電子の質量 [kg]
print(f"h = {h:.6e} J·s, ħ = {hbar:.6e} J·s, m_e = {m_e:.6e} kg")
```

## この回の問い：電子の波は、どんな式に従うのか

第3回「粒子なのに干渉する（二重スリット）」で、電子がどこに見つかるかは、確率振幅 $\psi$（プサイ、複素数）で決まり、見つかる確率は $|\psi|^2$ に比例することを見ました。第2回「それまでの物理で説明できなかったこと（黒体放射・光電効果・原子の光）」では、水素原子のエネルギーがとびとびの値 $E_n \approx -13.6\ \mathrm{eV}/n^2$ しか取らないことを見ました。

では、$\psi$ は場所と時間によってどう変わるのでしょうか。ボールの動きならニュートンの運動方程式 $ma = F$ で決まり、弦や音の波なら波動方程式（教材3 第9回「波を式で表す（波動方程式、数学：偏微分を急ぎ足で）」）で決まります。電子の $\psi$ を決める式が、1926 年にオーストリアのエルヴィン・シュレーディンガーが発表した **シュレーディンガー方程式** です。この回では、次の順に進みます。

- 必要な数学（複素数と偏微分）を急ぎ足で確かめる
- 決まった運動量をもつ電子の波（平面波）を複素数で書く
- ド・ブロイの関係と $E = p^2/2m + V$ から、方程式を「もっともらしく」組み立てる
- 時間を含まない式（定常状態の式）を、変数分離で取り出す

先に大事なことを1つ言っておきます。シュレーディンガー方程式は、ニュートンの運動方程式と同じく、もっと基本的な何かから **導き出せる式ではありません**。この回でするのは「こう書けば、知っていることと話が合う」という、もっともらしさの説明です。式が正しいと言える理由は、そこから出てくる予想（水素原子の光の色など）が実験と合うことです。

## 道具：複素数と偏微分を急ぎ足で

**複素数**：$i^2 = -1$ となる数 $i$ を使って $z = u + iv$（$u, v$ は実数）と書ける数です。絶対値の2乗は $|z|^2 = u^2 + v^2$ で、$i$ を $-i$ に変えた複素共役 $z^* = u - iv$ を使うと $|z|^2 = z^* z$ です。オイラーの公式

$$
e^{i\theta} = \cos\theta + i\sin\theta
$$

から、$|e^{i\theta}|^2 = \cos^2\theta + \sin^2\theta = 1$ です（くわしくは教材1 第12回「複素数と、指数関数と三角関数をつなぐ式（オイラーの公式）」）。ふつうの指数関数と同じく、微分すると $\dfrac{d}{d\theta}e^{i a\theta} = ia\,e^{i a\theta}$ になります。

**偏微分**：$\psi(x, t)$ のように変数が2つある関数で、片方だけを動かしたときの変わる速さです。$t$ を止めて $x$ だけで微分したものを $\dfrac{\partial \psi}{\partial x}$、$x$ を止めて $t$ だけで微分したものを $\dfrac{\partial \psi}{\partial t}$ と書きます（$\partial$ は「ラウンド」や「デル」と読みます）。2回続けて $x$ で微分したものは $\dfrac{\partial^2 \psi}{\partial x^2}$ です（くわしくは教材1 第14回「変数が2つ以上の関数と偏微分」）。

SymPy（式を記号のまま計算するライブラリ）で試してみます。`sp.diff(f, x)` が $x$ での偏微分、`sp.diff(f, x, 2)` が2回の偏微分です。`sp.I` が $i$ です。

```python
x, t = sp.symbols("x t", real=True)
a, theta = sp.symbols("a theta", real=True)

f = x**2 * t**3
print("∂f/∂x   =", sp.diff(f, x))      # t を止めて x で微分
print("∂f/∂t   =", sp.diff(f, t))      # x を止めて t で微分
print("∂²f/∂x² =", sp.diff(f, x, 2))   # x で2回微分

z = sp.exp(sp.I * a * theta)
print("d/dθ e^{iaθ} =", sp.diff(z, theta))
print("|e^{iaθ}|² =", sp.simplify(sp.conjugate(z) * z))   # z* z
```

$\partial f/\partial x = 2xt^3$ では $t^3$ が定数のように残っています。$e^{ia\theta}$ を微分すると $ia$ が前に出て、$|e^{ia\theta}|^2 = 1$ です（$a$ は実数としました）。

## 平面波を複素数で書く

まず、いちばん簡単な場合として、力を受けずに一定の運動量 $p$ で $x$ の向きに進む電子を考えます。第1回「この教材での AI の使い方」で見たように、この電子はド・ブロイ波長 $\lambda = h/p$ の波としてふるまいます。決まった波長と振動数をもち、どこまでも続く波を **平面波** といいます。これを複素数で

$$
\psi(x, t) = A\,e^{i(kx - \omega t)} = A\left[\cos(kx - \omega t) + i \sin(kx - \omega t)\right]
$$

と書きます。$k = 2\pi/\lambda$ は **波数**（長さ $2\pi$ の中に波がいくつ入るか、単位は rad/m、ふつう 1/m と書きます）、$\omega = 2\pi f$ は **角振動数**（単位は rad/s、ふつう 1/s と書きます）、$A$ は定数です。実部も虚部も、$x$ の向きに速さ $\omega/k$ で進む波です（$kx - \omega t$ が一定の所が、$t$ が増えると $x$ の大きい方へ動くからです）。

一方、$|\psi|^2 = |A|^2\,|e^{i(kx - \omega t)}|^2 = |A|^2$ は、場所にも時間にもよらない一定の値です。第3回「粒子なのに干渉する（二重スリット）」の決まりで読むと、運動量がぴったり決まった電子は、**どこにも同じ確率で見つかる** ことになります。（どこまでも続くので、確率の合計を 1 にできないという問題があります。これは第5回「波動関数と確率（数学：確率の平均とばらつき）」と第7回「波の固まりが動き、広がる」で扱います。）

第3回と同じ、100 V で加速した電子（波長約 0.123 nm）で描いてみます。$k$ と $\omega$ の値は、次の節で出す式を先に使っています。

```python
V_acc = 100.0                       # 加速の電圧 [V]
K = e * V_acc                       # 運動エネルギー [J]（100 eV）
p = np.sqrt(2 * m_e * K)            # 運動量 [kg·m/s]（光の速さよりずっと遅いときの式）
k_e = p / hbar                      # 波数 [1/m]
w_e = K / hbar                      # 角振動数 [1/s]
lam = 2 * np.pi / k_e               # 波長 [m]
period = 2 * np.pi / w_e            # 1回振動する時間 [s]
print(f"波長 λ = {lam * 1e9:.4f} nm、波数 k = {k_e:.3e} 1/m")
print(f"角振動数 ω = {w_e:.3e} 1/s、周期 = {period:.3e} s")

xs = np.linspace(0, 0.5e-9, 1000)   # 位置 [m]（0〜0.5 nm）
for frac, style in [(0, "-"), (0.25, "--")]:
    psi = np.exp(1j * (k_e * xs - w_e * frac * period))
    plt.plot(xs * 1e9, psi.real, style, label=f"実部、t = {frac} × 周期")
plt.plot(xs * 1e9, np.abs(psi)**2, "k", lw=2, label=r"$|\psi|^2$（どの時刻でも 1）")
plt.xlabel("位置 x [nm]")
plt.ylabel(r"$\psi$ の実部、$|\psi|^2$ [A = 1 とした相対値]")
plt.title("100 eV の電子の平面波")
plt.legend(loc="lower right", fontsize=9)
plt.grid(True)
plt.show()
```

0.5 nm の中に、山が約4つ入っています。破線は 1/4 周期（約 $10^{-17}$ s）後の実部で、山が $x$ の大きい方へ 1/4 波長だけ進んでいます。それでも $|\psi|^2$ はずっと 1 のままです。

山の進む速さ $\omega/k$ を計算すると、電子の速さ $p/m_e$ の半分になります（次の節の式で確かめられます）。これでよいのか、と思うかもしれません。実は $\omega$ の値はエネルギーをどこから測るかで変わり、山の進む速さは直接は測れない量です。電子そのものの速さに当たるのは、第7回「波の固まりが動き、広がる」で扱う「波の固まり」の進む速さです。

### やってみよう

`V_acc` を 100 から 400 に変えると、波長は何倍になりますか。$\lambda = h/\sqrt{2 m_e e V}$ から予想してから動かしましょう。

## ド・ブロイの関係を、微分のことばに直す

光子では、エネルギーと振動数、運動量と波長の間に $E = hf$、$p = h/\lambda$ の関係がありました（第1回・第2回）。ド・ブロイ（1924 年）は、電子のような粒子にも同じ関係があると考えました。$\hbar = h/(2\pi)$（エイチバー、約 $1.055\times10^{-34}$ J·s）を使って $k$ と $\omega$ で書き直すと

$$
p = \frac{h}{\lambda} = \hbar k, \qquad E = h f = \hbar \omega
$$

です。単位を見ると、$\hbar k$ は $\mathrm{J\,s \cdot 1/m} = \mathrm{kg\,m^2/s^2 \cdot s / m} = \mathrm{kg\,m/s}$ で運動量、$\hbar\omega$ は $\mathrm{J\,s \cdot 1/s} = \mathrm{J}$ でエネルギーになっています。

ここで、平面波を微分してみます。複素数の指数関数の良いところは、微分しても形が変わらず、前に $ik$ や $-i\omega$ が出てくるだけだということです。

$$
\frac{\partial \psi}{\partial x} = ik\,\psi, \qquad \frac{\partial \psi}{\partial t} = -i\omega\,\psi
$$

1つ目の式の両辺に $-i\hbar$ を、2つ目の式の両辺に $i\hbar$ を掛けると

$$
-i\hbar \frac{\partial \psi}{\partial x} = \hbar k\,\psi = p\,\psi, \qquad i\hbar \frac{\partial \psi}{\partial t} = \hbar\omega\,\psi = E\,\psi
$$

となります（どちらも $-i \cdot i = 1$ を使いました）。つまり平面波では、「$-i\hbar\,\partial/\partial x$ をはたらかせる」と運動量 $p$ が、「$i\hbar\,\partial/\partial t$ をはたらかせる」とエネルギー $E$ が、$\psi$ の前に出てきます。SymPy で確かめます。

```python
k, w, m, hb, A = sp.symbols("k omega m hbar A", positive=True)
psi_pw = A * sp.exp(sp.I * (k * x - w * t))   # 平面波

print("(-iħ ∂ψ/∂x) / ψ =", sp.simplify(-sp.I * hb * sp.diff(psi_pw, x) / psi_pw))
print("( iħ ∂ψ/∂t) / ψ =", sp.simplify(sp.I * hb * sp.diff(psi_pw, t) / psi_pw))
print("(-ħ² ∂²ψ/∂x²) / ψ =", sp.simplify(-hb**2 * sp.diff(psi_pw, x, 2) / psi_pw))
```

それぞれ $\hbar k = p$、$\hbar\omega = E$、$\hbar^2 k^2 = p^2$ になりました。2回微分すると $p^2$ が出てくることが、次の節で効いてきます。

ひとつ注意です。$E = \hbar\omega$ の $E$ は、エネルギーをどこから測るかで値が変わります。全部の状態でエネルギーを同じだけずらすと、$\psi$ には $|\,\cdot\,|^2$ で消える因子 $e^{-i(\text{一定})t/\hbar}$ が掛かるだけで、見つかる確率は変わりません。この回では、相対論の静止エネルギー $m c^2$ は入れず、運動エネルギー（と、あとで足す位置エネルギー）を $E$ とします。

## もっともらしく式を組み立てる（力がはたらかないとき）

光の速さよりずっと遅い粒子では、力がはたらかないとき、エネルギーと運動量の間に

$$
E = \frac{p^2}{2m}
$$

の関係があります（$\tfrac12 m v^2$ を $p = mv$ で書き直したもの）。ド・ブロイの関係を入れると、平面波の $\omega$ と $k$ の間に

$$
\hbar\omega = \frac{\hbar^2 k^2}{2m}
$$

の関係がなければなりません。前の節の「微分のことば」で書き直すと、$E\,\psi = \dfrac{p^2}{2m}\psi$ は

$$
i\hbar \frac{\partial \psi}{\partial t} = -\frac{\hbar^2}{2m} \frac{\partial^2 \psi}{\partial x^2}
$$

になります。これが、力がはたらかない粒子（**自由粒子**）の **シュレーディンガー方程式** です。この式は、次の2つを満たすように選んだものです。

- $\hbar\omega = \hbar^2k^2/2m$ を満たす平面波は、どれでも解になる（ド・ブロイの関係と $E = p^2/2m$ に合う）
- $\psi$ について1次の式（$\psi$ の2乗などが無い）なので、解どうしを足したものも解になる（**重ね合わせ**）。第3回で見た「確率振幅を足してから2乗する」が、どの時刻でも使える

もう一度言いますが、これは **導出ではありません**。「平面波に対して正しい答えを出す、いちばん簡単な1次の式」を選んだだけで、別の式を選ぶこともできたはずです。この式を選ぶ理由は、ここから出る予想が実験と合うことです。なお、シュレーディンガー自身がたどった考えの道筋はもっと込み入ったもので、ここで見せたのは、教科書でよく使われる説明のしかたです。

単位を確かめます。左辺は $\mathrm{J\,s} \times [\psi]/\mathrm{s} = \mathrm{J} \times [\psi]$、右辺は $\dfrac{(\mathrm{J\,s})^2}{\mathrm{kg}\cdot\mathrm{m^2}} \times [\psi]$ で、$\mathrm{J} = \mathrm{kg\,m^2/s^2}$ を使うと $\dfrac{\mathrm{J}^2\,\mathrm{s^2}}{\mathrm{J\,s^2}} = \mathrm{J}$ です。両辺ともエネルギー × $[\psi]$ でそろっています。

SymPy で、平面波を入れたときに両辺の差が何になるかを見て、$\omega$ について解いてみます。

```python
lhs = sp.I * hb * sp.diff(psi_pw, t)                 # 左辺 iħ ∂ψ/∂t
rhs = -hb**2 / (2 * m) * sp.diff(psi_pw, x, 2)       # 右辺 -(ħ²/2m) ∂²ψ/∂x²
print("左辺 - 右辺 =", sp.factor(sp.simplify(lhs - rhs)))
print("解になる ω =", sp.solve(sp.Eq(lhs, rhs), w))

# 2つの平面波を足したものも解になるか（重ね合わせ）
k1, k2, A1, A2 = sp.symbols("k1 k2 A1 A2", positive=True)
def free_wave(Aj, kj):
    """ħω = ħ²k²/2m を満たす平面波"""
    return Aj * sp.exp(sp.I * (kj * x - hb * kj**2 / (2 * m) * t))
psi_sum = free_wave(A1, k1) + free_wave(A2, k2)
residual = sp.I * hb * sp.diff(psi_sum, t) + hb**2 / (2 * m) * sp.diff(psi_sum, x, 2)
print("2つの平面波の和を入れたときの 左辺 - 右辺 =", sp.simplify(residual))
```

左辺と右辺の差は $A\,(\hbar\omega - \hbar^2 k^2/2m)\,e^{i(kx-\omega t)}$ の形（SymPy の書き方は少し違うかもしれません）で、$\omega = \hbar k^2/(2m)$ のときだけ 0 になります。2つの平面波の和でも 0 です。

数でも確かめておきます。100 eV の電子で、$\hbar\omega$ と $\hbar^2k^2/2m$ をそれぞれ eV で出します。

```python
print(f"ħω         = {hbar * w_e / e:.4f} eV")
print(f"ħ²k²/(2m)  = {hbar**2 * k_e**2 / (2 * m_e) / e:.4f} eV")
print(f"山の進む速さ ω/k = {w_e / k_e:.3e} m/s、電子の速さ p/m = {p / m_e:.3e} m/s")
```

どちらも 100 eV です。$\omega/k = \hbar k/2m$ は、$p/m = \hbar k/m$ のちょうど半分です。

### なぜ複素数が要るのか

光や弦の波動方程式 $\dfrac{\partial^2 u}{\partial t^2} = v^2 \dfrac{\partial^2 u}{\partial x^2}$ は、時間で **2回** 微分していて、実数の $\cos(kx - \omega t)$ がそのまま解になります（$\omega = vk$ のとき）。シュレーディンガー方程式は、時間で **1回** しか微分していません。$\cos$ を1回微分すると $\sin$ になるので、実数の $\cos(kx - \omega t)$ だけでは解になりません。SymPy で確かめます。

```python
psi_cos = sp.cos(k * x - w * t)
res_cos = sp.I * hb * sp.diff(psi_cos, t) + hb**2 / (2 * m) * sp.diff(psi_cos, x, 2)
res_cos = sp.expand(res_cos.subs(w, hb * k**2 / (2 * m)))   # ω = ħk²/2m を入れる
print("cos を入れたときの 左辺 - 右辺 =", res_cos)
```

$\sin$ の項と $\cos$ の項が残り、0 になりません（$\sin$ の項に $i$ が付いています）。式に $i$ が入っているので、時間とともに変わる解 $\psi$ は、複素数でなければなりません。これは、$\psi$ が水面の高さのような「直接測れる量」ではなく、$|\psi|^2$ で初めて確率になる、ということと合っています。

### やってみよう

上の `free_wave` を使って、3つの平面波の和（`k3`, `A3` を足す）でも `residual` が 0 になることを確かめましょう。逆向きに進む波（`kj` の代わりに `-kj`）を足しても解になるでしょうか。

## 位置エネルギーがあるとき

力がはたらくときは、エネルギーに位置エネルギー $V(x)$ が加わり、$E = \dfrac{p^2}{2m} + V(x)$ です。同じように「微分のことば」に直して、$V(x)\,\psi$ の項を足したもの

$$
i\hbar \frac{\partial \psi}{\partial t} = -\frac{\hbar^2}{2m} \frac{\partial^2 \psi}{\partial x^2} + V(x)\,\psi
$$

が、1次元の（時間を含む）**シュレーディンガー方程式** です。

ここは、自由粒子のとき以上に大きな「仮定」です。$V$ が場所によって変わると、決まった運動量をもつ平面波はもう解ではなく、$p$ の値は1つに決まりません。それでも「$V(x)$ を $\psi$ に掛けるだけでよい」と決めて、そこから出る予想を実験と比べるしかありません。実際、この式を3次元にしたもので水素原子を計算すると、第2回で見たエネルギー $-13.6\ \mathrm{eV}/n^2$ が、細かいずれ（相対論やスピンの効果）を除いてそのまま出てきます（第2部 第18回「水素原子」で扱います）。それが、この式が正しいと信じられている理由です。

この式が成り立つ範囲もはっきりさせておきます。

- 光の速さよりずっと遅いとき（**非相対論的** な場合）の式です。$E = p^2/2m$ を使っているからです。速い電子には、相対論に合うように作り直した式（電子ではディラック方程式、1928 年）が要ります
- 電子のスピン（第2部 第19回「小さな磁石としての電子（スピン）」）や、粒子が生まれたり消えたりすることは入っていません
- ここでは1次元（$x$ だけ）で書きました。3次元では $\partial^2/\partial x^2$ が $\partial^2/\partial x^2 + \partial^2/\partial y^2 + \partial^2/\partial z^2$ になります（第2部 第16回「3次元の運動：立体の箱と、球のまわりの運動（数学：球座標）」）

右辺をまとめて $\hat{H}\psi$ と書き、$\hat{H}$ を **ハミルトニアン**（エネルギーを表す演算子）と呼ぶこともあります。演算子については第11回「測れる量と演算子、期待値」で扱います。

### 位置エネルギーが一定の所では

$V$ が場所によらない一定の値 $V_0$ のときは、平面波がまた解になります。SymPy で $\omega$ を求めます。

```python
V0 = sp.symbols("V_0", real=True)
res_V = sp.I * hb * sp.diff(psi_pw, t) - (-hb**2 / (2 * m) * sp.diff(psi_pw, x, 2) + V0 * psi_pw)
w_sol = sp.solve(res_V, w, dict=True)[0][w]
print("解になる ω =", w_sol)
print("ħω =", sp.expand(hb * w_sol))
```

$\hbar\omega = \dfrac{\hbar^2k^2}{2m} + V_0$、つまり $E = \dfrac{p^2}{2m} + V_0$ です。エネルギー $E$ が同じなら、$V_0$ が大きい所ほど $p = \sqrt{2m(E - V_0)}$ が小さく、波長 $\lambda = h/p$ が長くなります。坂を上ったボールが遅くなるのと同じです。100 eV の電子が、$V_0$ の高さの所に入ったときの波長を出してみます（どれだけはね返るかなどは、ここでは考えません）。

```python
E_tot = 100 * e                      # 電子のエネルギー [J]（100 eV）
for V0_eV in [0, 25, 50, 75, 90, 99]:
    p_here = np.sqrt(2 * m_e * (E_tot - V0_eV * e))   # その場所の運動量 [kg·m/s]
    print(f"V0 = {V0_eV:3d} eV：波長 = {h / p_here * 1e9:.4f} nm")
```

$V_0 = 75$ eV で波長は2倍（運動エネルギーが 1/4 だから）、$V_0$ が $E$ に近づくと波長はどんどん長くなります。$V_0 > E$ になると $E - V_0 < 0$ で、$p$ は実数でなくなります。ボールならそこへは入れませんが、量子力学ではそこで $\psi$ がすぐに 0 にはならず、しみ込んで減っていきます。これが第9回「壁をすり抜ける（トンネル効果）」の入り口です（例題3で少し計算します）。

### やってみよう

電子のエネルギー `E_tot` を 10 eV にして、$V_0$ を 0〜9 eV で変えてみましょう。

## 時間を含まない式：定常状態

シュレーディンガー方程式は、$x$ と $t$ の両方で微分した式（偏微分方程式）なので、そのままでは解くのが大変です。そこで、$V$ が時間によらないときに、$\psi$ が「場所だけの関数」と「時間だけの関数」の掛け算

$$
\psi(x, t) = \varphi(x)\,T(t)
$$

で書ける解を探します。これを **変数分離** といいます（教材1 第11回「1階の微分方程式を解く（変数分離）」と、教材1 第26回「場所と時間で変わる量の式（偏微分方程式：波動方程式と拡散方程式）」で扱う方法と同じ考えです）。方程式に入れると、$\partial/\partial t$ は $T$ だけに、$\partial^2/\partial x^2$ は $\varphi$ だけにはたらくので

$$
i\hbar\,\varphi(x)\,\frac{dT}{dt} = T(t)\left[-\frac{\hbar^2}{2m}\frac{d^2\varphi}{dx^2} + V(x)\,\varphi(x)\right]
$$

です。両辺を $\varphi(x)\,T(t)$ で割ると

$$
\underbrace{\frac{i\hbar}{T}\frac{dT}{dt}}_{t\ \text{だけの式}} = \underbrace{\frac{1}{\varphi}\left[-\frac{\hbar^2}{2m}\frac{d^2\varphi}{dx^2} + V\varphi\right]}_{x\ \text{だけの式}}
$$

となります。左辺は $t$ だけ、右辺は $x$ だけで決まります。$x$ と $t$ をどう選んでも等しいためには、両辺とも同じ **定数** でなければなりません。この定数を $E$ と書きます（すぐ後で、エネルギーだと分かります）。すると、式が2つに分かれます。

- 時間の式：$i\hbar\,\dfrac{dT}{dt} = E\,T$。解は $T(t) = e^{-iEt/\hbar}$（定数倍は $\varphi$ の方に入れておく）
- 場所の式：$-\dfrac{\hbar^2}{2m}\dfrac{d^2\varphi}{dx^2} + V(x)\,\varphi = E\,\varphi$

2つめが、**時間を含まないシュレーディンガー方程式** です。時間の式を SymPy の `dsolve`（微分方程式を解く関数）で解いて確かめます。

```python
E_s = sp.symbols("E", real=True)
T = sp.Function("T")
print(sp.dsolve(sp.Eq(sp.I * hb * T(t).diff(t), E_s * T(t)), T(t)))
```

$T(t) = C_1 e^{-iEt/\hbar}$ です。これは平面波の時間の部分 $e^{-i\omega t}$ で $\omega = E/\hbar$ としたものなので、$E$ はド・ブロイの関係のエネルギーです。こうして作った解

$$
\psi(x, t) = \varphi(x)\,e^{-iEt/\hbar}
$$

では、$|\psi|^2 = |\varphi(x)|^2\,|e^{-iEt/\hbar}|^2 = |\varphi(x)|^2$ が **時間によらず変わりません**。見つかる確率の分布がずっと同じなので、この状態を **定常状態** といいます。エネルギーがぴったり $E$ に決まった状態です。

時間を含まない式は「ある関数に操作をすると、同じ関数の定数倍 $E$ になる」という形をしています。後で見るように、$\varphi$ が遠くで 0 になるなどの条件を付けると、この式を満たせるのは特別な $E$ の値だけになります。これが、原子のエネルギーがとびとびになる理由です（第6回「箱に閉じこめた粒子」で、いちばん簡単な場合を解きます）。

### 例：箱の中の定常状態

ここでは第6回の答えを先に借りて、幅 $L$ の箱（$0 < x < L$ の中では $V = 0$、外へは出られない）に閉じこめた電子の定常状態

$$
\varphi_n(x) = \sqrt{\frac{2}{L}}\,\sin\frac{n\pi x}{L}, \qquad E_n = \frac{\hbar^2 \pi^2 n^2}{2 m L^2} \quad (n = 1, 2, 3, \dots)
$$

を使います。$\sin$ は $x = 0$ と $x = L$ で 0 になるので、壁の所で $\psi = 0$（壁の外には電子がいない）という条件を満たしています。前の $\sqrt{2/L}$ は、箱のどこかに見つかる確率の合計が 1 になるように選んだ数です。なぜこの形で、なぜこの $E_n$ に限られるかは第6回で見ます。まず、時間を含まない式を満たすことを SymPy で確かめます。

```python
L_s = sp.symbols("L", positive=True)
n_s = sp.symbols("n", positive=True, integer=True)
phi_n = sp.sqrt(2 / L_s) * sp.sin(n_s * sp.pi * x / L_s)
E_n = hb**2 * sp.pi**2 * n_s**2 / (2 * m * L_s**2)
print("箱の中（V = 0）での 左辺 - 右辺 =", sp.simplify(-hb**2 / (2 * m) * sp.diff(phi_n, x, 2) - E_n * phi_n))
```

0 になりました。幅 $L = 1$ nm の箱で $n = 1$ の定常状態を、時刻を変えて描きます。

```python
L_box = 1e-9                                       # 箱の幅 [m]
def E_box(n):
    """幅 L_box の箱の n 番目のエネルギー [J]"""
    return hbar**2 * np.pi**2 * n**2 / (2 * m_e * L_box**2)
def phi_box(n, xx):
    """幅 L_box の箱の n 番目の定常状態の場所の部分 [1/√m]"""
    return np.sqrt(2 / L_box) * np.sin(n * np.pi * xx / L_box)

E1 = E_box(1)
T1 = 2 * np.pi * hbar / E1                        # e^{-iE1 t/ħ} が1周する時間 [s]
print(f"E1 = {E1 / e:.3f} eV、e^(-iE1t/ħ) が1周する時間 = {T1:.2e} s")

xb = np.linspace(0, L_box, 400)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for frac in [0, 0.125, 0.25, 0.375, 0.5]:
    psi_t = phi_box(1, xb) * np.exp(-1j * E1 * frac * T1 / hbar)
    axes[0].plot(xb * 1e9, psi_t.real / 1e4, label=f"t = {frac} × 周期")
    axes[1].plot(xb * 1e9, np.abs(psi_t)**2 / 1e9, label=f"t = {frac} × 周期")
axes[0].set_ylabel(r"$\psi$ の実部 [$10^{4}\ \mathrm{m^{-1/2}}$]")
axes[1].set_ylabel(r"$|\psi|^2$ [1/nm]")
axes[0].set_title("実部は時間とともに振動する")
axes[1].set_title(r"$|\psi|^2$ は時間によらない（線が重なっている）")
for ax in axes:
    ax.set_xlabel("位置 x [nm]")
    ax.grid(True)
    ax.legend(fontsize=8)
plt.tight_layout()
plt.show()
```

左の実部は、形を変えずに大きさだけが正・0・負と振動しています（虚部も同じように振動しています）。右の $|\psi|^2$ は、5つの時刻の線がぴったり重なり、1本に見えます。$E_1 \approx 0.38$ eV で、$e^{-iE_1t/\hbar}$ は約 $1.1\times10^{-14}$ s で1周します。$|\psi|^2$ の単位が 1/nm なのは、$|\psi|^2$ に長さを掛けると確率（単位なし）になるからです（第5回「波動関数と確率（数学：確率の平均とばらつき）」でくわしく扱います）。

### 定常状態を2つ重ねると、動きが出る

定常状態では何も動きません。では、電子が動くとはどういうことでしょうか。シュレーディンガー方程式は重ね合わせができるので、エネルギーの違う定常状態を2つ足したもの

$$
\psi(x, t) = \frac{1}{\sqrt{2}}\left[\varphi_1(x)\,e^{-iE_1 t/\hbar} + \varphi_2(x)\,e^{-iE_2 t/\hbar}\right]
$$

も解です。これは定常状態ではありません。角かっこの中の2つの項を $z_1 = \varphi_1 e^{-iE_1 t/\hbar}$、$z_2 = \varphi_2 e^{-iE_2 t/\hbar}$ とし、$\varphi_1, \varphi_2$ が実数であることと $|z_1 + z_2|^2 = |z_1|^2 + |z_2|^2 + 2\,\mathrm{Re}(z_1^* z_2)$（第3回の干渉の項と同じ計算）を使うと

$$
|\psi|^2 = \frac{1}{2}\left[\varphi_1^2 + \varphi_2^2 + 2\,\varphi_1\varphi_2\cos\frac{(E_2 - E_1)t}{\hbar}\right]
$$

となります（$z_1^* z_2 = \varphi_1\varphi_2\,e^{-i(E_2 - E_1)t/\hbar}$ の実部が $\cos$ の項です）。$\cos$ の項があるので、$|\psi|^2$ は周期 $2\pi\hbar/(E_2 - E_1) = h/(E_2 - E_1)$ で揺れます。

```python
E2 = E_box(2)
T_beat = h / (E2 - E1)                            # |ψ|² が揺れる周期 [s]
print(f"E2 - E1 = {(E2 - E1) / e:.3f} eV、|ψ|² が揺れる周期 = {T_beat:.2e} s")

for frac in [0, 0.25, 0.5]:
    psi_t = (phi_box(1, xb) * np.exp(-1j * E1 * frac * T_beat / hbar)
             + phi_box(2, xb) * np.exp(-1j * E2 * frac * T_beat / hbar)) / np.sqrt(2)
    plt.plot(xb * 1e9, np.abs(psi_t)**2 / 1e9, label=f"t = {frac} × 周期")
plt.xlabel("位置 x [nm]")
plt.ylabel(r"$|\psi|^2$ [1/nm]")
plt.title("2つの定常状態を重ねると、確率の山が左右に行き来する")
plt.legend()
plt.grid(True)
plt.show()
```

$t = 0$ では確率の山が左に寄り、半周期後には右に寄っています。$E_2 - E_1 \approx 1.13$ eV なので、周期は約 3.7 fs（1 fs は $10^{-15}$ s）です。このエネルギーの差は、光子1個で言えば波長約 1.1 µm の赤外線のエネルギーに当たります（$\lambda = hc/\Delta E$）。電子が状態を移るときに出る光の振動数 $f = (E_2 - E_1)/h$ が、ちょうどこの揺れの振動数と同じになっています。動きは、エネルギーの違う定常状態の重ね合わせから生まれる、というのが量子力学の見方です。波の固まりが動いて広がる様子は、第7回「波の固まりが動き、広がる」でくわしく見ます。

### やってみよう

箱の幅 `L_box` を 1 nm から 2 nm に変えると、$E_1$ と、$|\psi|^2$ が揺れる周期はそれぞれ何倍になりますか。$E_n \propto 1/L^2$ から予想してから動かしましょう。

## 実例：電子顕微鏡の電子の波長と、方程式が使える範囲

ニュースで見るウイルスの写真の多くは、光の代わりに電子を使う **電子顕微鏡** で撮られています。光の波長（約 400〜700 nm）ではウイルス（約 100 nm）の細かい形は見えませんが、電子の波長は、加速の電圧を上げればずっと短くできるからです。

電子は、電子銃の中で電圧 $U$ の分だけ位置エネルギーが下がり、その分の運動エネルギー $K = eU$ を得ます。位置エネルギーが一定の所の平面波の節で見たように、シュレーディンガー方程式からは $p = \sqrt{2 m_e K}$、$\lambda = h/\sqrt{2 m_e K}$ が出ます。しかし、この式は光の速さよりずっと遅いときの式でした。相対論の正しい式は $p = \sqrt{K^2 + 2K m_e c^2}/c$ です（結果だけ使います。くわしくは教材8 第8回「エネルギーと運動量（$E=mc^2$、数学：小さい数の近似式）」）。両方を比べます。

```python
U_list = np.array([1e2, 1e3, 1e4, 1e5, 2e5, 3e5])   # 加速の電圧 [V]
K_list = e * U_list                                   # 運動エネルギー [J]
lam_nonrel = h / np.sqrt(2 * m_e * K_list)                         # シュレーディンガー方程式（非相対論）から
lam_rel = h * c / np.sqrt(K_list**2 + 2 * K_list * m_e * c**2)     # 相対論の正しい式から
for U, ln, lr in zip(U_list, lam_nonrel, lam_rel):
    print(f"{U / 1e3:6.1f} kV：非相対論 {ln * 1e12:8.3f} pm、相対論 {lr * 1e12:8.3f} pm、ずれ {(ln / lr - 1) * 100:7.3f} %")

plt.loglog(U_list / 1e3, (lam_nonrel / lam_rel - 1) * 100, "o-")
plt.xlabel("加速の電圧 U [kV]")
plt.ylabel("非相対論の波長のずれ [%]")
plt.title("シュレーディンガー方程式（非相対論）で出した電子の波長のずれ")
plt.grid(True, which="both")
plt.show()
```

100 V では、ずれは 0.005 % ほどで、シュレーディンガー方程式で十分です。ずれはおよそ電圧に比例して大きくなり、ウイルスなどを撮る透過型の電子顕微鏡の多くが使う 100〜300 kV では 5〜14 % にもなります（ずれは $\sqrt{1 + K/(2m_ec^2)} - 1$ で、$K$ が小さいときはおよそ $K/(4 m_e c^2)$ です。$m_e c^2 \approx 511$ keV と比べた $K$ の大きさで決まります）。そのため、電子顕微鏡の設計では相対論で直した波長を使います。200 kV の電子の波長は約 2.5 pm で、原子の間隔（約 0.1〜0.3 nm）の数十分の1から 1/100 ほどです（実際に見分けられる細かさは、レンズのゆがみなどで決まり、波長よりずっと粗くなります）。

一方、原子や分子の中の電子や、半導体の中の電子のエネルギーは数 eV ほどで、$m_e c^2 \approx 511$ keV よりずっと小さいので、シュレーディンガー方程式がよく使えます。化学や半導体の計算の多くは、この方程式（を少し直したもの）をコンピュータで解くことでできています。コンピュータでの解き方は、第8回「シュレーディンガー方程式をコンピュータで解く」で扱います。

## 例題

### 例題1

1000 V で加速した電子（光の速さよりずっと遅いとして扱う）について、波長 $\lambda$ [nm]、波数 $k$ [1/m]、角振動数 $\omega = E/\hbar$ [1/s] を求め、$\hbar\omega$ と $\hbar^2 k^2/2m_e$ がどちらも 1000 eV になることを確かめましょう。100 V のときと比べて、$k$ と $\omega$ はそれぞれ何倍ですか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。運動エネルギー K の電子の運動量 p から、波数 k を出すには何で割ればよいですか。」

### 例題2

右向きと左向きの平面波を足した $\psi(x, t) = \left(e^{ikx} + e^{-ikx}\right) e^{-i\omega t}$（$\omega = \hbar k^2/2m$）が、自由粒子のシュレーディンガー方程式の解になることを SymPy で確かめましょう。さらに $|\psi|^2$ を計算し、時間によらないこと（定常状態であること）と、場所によって 0 になる所があることを確かめてください。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。SymPy で複素数の式 ψ の絶対値の2乗を、実数の三角関数で書かれた形に直すにはどうすればよいですか。」

### 例題3

100 eV の電子が、位置エネルギー $V_0 = 120$ eV の領域（$x > 0$）に入ろうとしています。この領域で、時間を含まない式 $-\dfrac{\hbar^2}{2m}\dfrac{d^2\varphi}{dx^2} + V_0\varphi = E\varphi$ が $\varphi(x) = e^{-\kappa x}$ で満たされることを SymPy で確かめ、$\kappa$ を $m, V_0, E, \hbar$ で表しましょう。さらに、$|\varphi|^2$ が $1/e^2$（約 0.14 倍）に減る距離 $1/\kappa$ が何 nm かを計算してください。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。φ = e^{-κx} を2回微分すると何が前に出てきますか。それを時間を含まないシュレーディンガー方程式に入れると、κ についてどんな式になりますか。」

### 例題4

箱の中の2つの定常状態を重ねたときの $|\psi|^2$ の揺れの周期 $h/(E_2 - E_1)$ を、箱の幅 $L$ が 0.5 nm、1 nm、2 nm、4 nm の場合について計算し、横軸 $L$ [nm]、縦軸 周期 [fs] の両対数のグラフに描きましょう。周期は $L$ の何乗に比例していますか。式 $E_n = \hbar^2\pi^2 n^2/(2mL^2)$ から理由を説明してください。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。両対数のグラフで直線になるとき、その傾きは何を表していますか。」

## この回のポイント

- シュレーディンガー方程式 $i\hbar\,\partial\psi/\partial t = -(\hbar^2/2m)\,\partial^2\psi/\partial x^2 + V\psi$ は、平面波・ド・ブロイの関係（$p = \hbar k$、$E = \hbar\omega$）・$E = p^2/2m + V$ から「もっともらしく」組み立てられるが、導出ではなく仮定で、正しさの根拠は実験と合うこと。光の速さよりずっと遅いときの式（非相対論的）で、スピンも入っていない
- 時間で1回だけ微分する式なので、解 $\psi$ は複素数になる。$\psi$ について1次の式なので、解どうしを足したものも解になる（重ね合わせ）
- $V$ が時間によらないとき、変数分離 $\psi = \varphi(x)\,e^{-iEt/\hbar}$ で時間を含まない式 $-(\hbar^2/2m)\varphi'' + V\varphi = E\varphi$ が出る。その解（定常状態）では $|\psi|^2$ が時間によらず、エネルギーの違う定常状態を重ねると動きが出る

## 解答

### 例題1の解答

```python
K_1k = 1000 * e                       # 運動エネルギー [J]
p_1k = np.sqrt(2 * m_e * K_1k)        # 運動量 [kg·m/s]
k_1k = p_1k / hbar                    # 波数 [1/m]
w_1k = K_1k / hbar                    # 角振動数 [1/s]
print(f"λ = {2 * np.pi / k_1k * 1e9:.4f} nm、k = {k_1k:.3e} 1/m、ω = {w_1k:.3e} 1/s")
print(f"ħω = {hbar * w_1k / e:.1f} eV、ħ²k²/2m = {hbar**2 * k_1k**2 / (2 * m_e) / e:.1f} eV")
print(f"100 V と比べて：k は {k_1k / k_e:.3f} 倍、ω は {w_1k / w_e:.1f} 倍")
```

波長は約 0.0388 nm です。$k \propto p \propto \sqrt{K}$ なので $k$ は $\sqrt{10} \approx 3.16$ 倍、$\omega = K/\hbar$ は $K$ に比例するので 10 倍です。$\omega \propto k^2$ という関係（$\hbar\omega = \hbar^2k^2/2m$）が、ここにも表れています。1 keV でも、相対論とのずれは約 0.05 % で、非相対論の式で十分です。

### 例題2の解答

```python
w_free = hb * k**2 / (2 * m)
psi_st = (sp.exp(sp.I * k * x) + sp.exp(-sp.I * k * x)) * sp.exp(-sp.I * w_free * t)
res_st = sp.I * hb * sp.diff(psi_st, t) + hb**2 / (2 * m) * sp.diff(psi_st, x, 2)
print("左辺 - 右辺 =", sp.simplify(res_st))

prob = sp.simplify(sp.expand_complex(sp.conjugate(psi_st) * psi_st))   # |ψ|² = ψ* ψ
print("|ψ|² =", sp.simplify(sp.trigsimp(prob)))
print("|ψ|² を t で微分 =", sp.simplify(sp.diff(prob, t)))
```

左辺と右辺の差は 0 で、解になっています。$e^{ikx} + e^{-ikx} = 2\cos kx$ なので、$|\psi|^2 = 4\cos^2 kx$（SymPy では $2\cos 2kx + 2$ などの形で出るかもしれません。同じ式です）で、$t$ を含みません。$kx = \pi/2, 3\pi/2, \dots$ の所、つまり半波長ごとに $|\psi|^2 = 0$ の点があり、電子はそこには見つかりません。弦の定常波（教材3 第10回「波の重ね合わせと定常波（弦の振動）」）の節と同じです。逆向きの2つの平面波を重ねると、どちらにも進まない定常状態になります。

### 例題3の解答

```python
kappa, E_s2 = sp.symbols("kappa E", positive=True)
phi_decay = sp.exp(-kappa * x)
eq = -hb**2 / (2 * m) * sp.diff(phi_decay, x, 2) + V0 * phi_decay - E_s2 * phi_decay
print("左辺 - 右辺 =", sp.simplify(eq))
print("κ =", sp.solve(sp.simplify(eq / phi_decay), kappa))

E_in = 100 * e        # 電子のエネルギー [J]
V_in = 120 * e        # 位置エネルギー [J]
kappa_num = np.sqrt(2 * m_e * (V_in - E_in)) / hbar   # [1/m]
print(f"1/κ = {1 / kappa_num * 1e9:.4f} nm")
```

$\varphi = e^{-\kappa x}$ を2回微分すると $\kappa^2 e^{-\kappa x}$ なので、式は $\left(-\dfrac{\hbar^2\kappa^2}{2m} + V_0 - E\right)e^{-\kappa x} = 0$ になり、$\kappa = \sqrt{2m(V_0 - E)}/\hbar$ です。$V_0 > E$ なので実数です（$e^{+\kappa x}$ も式を満たしますが、奥へ行くほど限りなく大きくなり確率として意味をもたないので、選びません）。数を入れると $1/\kappa \approx 0.044$ nm で、原子の大きさ（約 0.1 nm）よりも短い距離で減っていきます。ボールなら入れない所に、$\psi$ が少しだけしみ込んでいます。この先に壁が終わっていれば、すり抜けることができます（第9回「壁をすり抜ける（トンネル効果）」）。

### 例題4の解答

```python
L_vals = np.array([0.5, 1.0, 2.0, 4.0]) * 1e-9     # 箱の幅 [m]
E1_vals = hbar**2 * np.pi**2 / (2 * m_e * L_vals**2)
periods = h / (4 * E1_vals - E1_vals)               # E2 = 4 E1 なので E2 - E1 = 3 E1
for L_v, T_v in zip(L_vals, periods):
    print(f"L = {L_v * 1e9:.1f} nm：周期 = {T_v * 1e15:.2f} fs")

plt.loglog(L_vals * 1e9, periods * 1e15, "o-")
plt.xlabel("箱の幅 L [nm]")
plt.ylabel("|ψ|² が揺れる周期 [fs]")
plt.title("箱の幅と、確率の山が行き来する周期")
plt.grid(True, which="both")
plt.show()

slope = np.polyfit(np.log(L_vals), np.log(periods), 1)[0]
print(f"両対数のグラフの傾き = {slope:.2f}")
```

幅が2倍になるごとに周期は4倍になり、両対数のグラフの傾きは 2 です。つまり周期は $L^2$ に比例します。$E_n \propto 1/L^2$ なので $E_2 - E_1 = 3E_1 \propto 1/L^2$、周期 $h/(E_2 - E_1)$ は $L^2$ に比例します。$L = 1$ nm で約 3.7 fs、$L = 4$ nm で約 59 fs です。広い所に閉じこめた電子ほど、ゆっくり動きます。

次の回：第5回「波動関数と確率（数学：確率の平均とばらつき）」
