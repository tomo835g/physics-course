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

# 教材7「量子力学」第1部 第5回　波動関数と確率（数学：確率の平均とばらつき）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/7_quantum/part1/05_probability.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

**この回でできるようになること**

- 確率の平均（期待値）とばらつき（分散・標準偏差）を、さいころ（とびとびの値）から連続の分布（積分）まで、式とコードで計算する
- $|\psi(x)|^2$ が確率密度であること（ボルンの確率解釈）と、確率の合計を 1 にそろえること（規格化）を説明し、波動関数を数値積分で規格化する
- 箱の中の電子や水素原子の電子について、位置の平均とばらつきを数値積分で求め、確率の流れによって合計の確率が保たれることを数で確かめる

**先に済ませておく回**：第4回「シュレーディンガー方程式」（定常状態 $\psi = \varphi(x)\,e^{-iEt/\hbar}$ と、箱の中の定常状態の式を使います）。確率の数学は、この回の中で急ぎ足で説明します（くわしくは教材1 第27回「確率と分布（平均とばらつき）」）。積分は教材1 第4回「積分の復習：少しずつ足し合わせる」を読んでいると楽です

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
from scipy.integrate import trapezoid   # 数値積分（台形の面積を足し合わせる）

# 物理定数は scipy.constants の値（CODATA という国際的にまとめられた値）を使う
hbar = const.hbar    # ディラック定数 ħ = h/(2π) [J·s]
m_e = const.m_e      # 電子の質量 [kg]
e = const.e          # 電気素量 [C]（1 eV = e ジュール）
a0 = const.physical_constants["Bohr radius"][0]   # ボーア半径 [m]
print(f"ħ = {hbar:.6e} J·s, m_e = {m_e:.6e} kg, ボーア半径 a0 = {a0 * 1e9:.6f} nm")
```

## この回の問い：電子は「どこに」いるのか

第3回「粒子なのに干渉する（二重スリット）」で、電子を1個ずつ送ると、1個ずつはスクリーンの1点に当たるのに、たくさん集まると $|\psi|^2$ の形の分布になることを見ました。第4回「シュレーディンガー方程式」では、$\psi$ が従う式を組み立て、幅 1 nm の箱の中の電子の定常状態を描きました。

では、その電子は箱の中の「どこに」いるのでしょうか。量子力学が答えられるのは、次のような問いです。

- 電子の位置を測ったら、箱の左半分に見つかる確率はいくらか
- 同じ状態に用意した電子の位置を何回も測ったら、測った値の平均はいくらで、どれくらいばらつくか

「1回測ったら必ずここ」とは言えず、確率でしか言えません。そこでこの回では、まず確率の平均とばらつきの数学を急ぎ足で確かめ（さいころ → 連続の分布 → 積分）、それを波動関数に使います。

## 数学：さいころで平均とばらつき

さいころを1回振ると、出る目 $x$ は 1〜6 で、それぞれの確率は $P(x) = 1/6$ です。確率は全部足すと 1 になります：$\sum_x P(x) = 1$（$\sum$ は「全部足す」の記号）。

何回も振ったときの目の平均は、**期待値**（または平均）

$$
\langle x \rangle = \sum_x x\,P(x)
$$

になると考えられます。$\langle\ \rangle$ は物理でよく使う期待値の書き方です。さいころなら $(1 + 2 + \dots + 6)/6 = 3.5$ です。3.5 の目は出ないので、期待値は「1回で出る値」ではなく「たくさん振ったときの平均」です。

平均からどれくらいばらつくかは、平均からのずれの2乗の期待値、**分散**

$$
\sigma^2 = \langle (x - \langle x\rangle)^2 \rangle = \sum_x (x - \langle x \rangle)^2 P(x)
$$

で表します（2乗するのは、プラスのずれとマイナスのずれが打ち消し合わないようにするため）。分散の平方根 $\sigma$（シグマ）を **標準偏差** といいます。$\sigma$ は $x$ と同じ単位をもつので、「平均から ±どれくらい」のばらつきかを表す数として使えます。2乗を展開すると $(x - \langle x\rangle)^2 = x^2 - 2\langle x\rangle x + \langle x\rangle^2$ です。$\langle x\rangle$ は $x$ によらない決まった数（さいころなら 3.5）なので、期待値をとるときは定数として外に出せます：$\sum_x 2\langle x\rangle x\,P(x) = 2\langle x\rangle\sum_x x\,P(x) = 2\langle x\rangle\langle x\rangle$、$\sum_x \langle x\rangle^2 P(x) = \langle x\rangle^2 \sum_x P(x) = \langle x\rangle^2$。まとめると、

$$
\sigma^2 = \langle x^2 \rangle - 2\langle x\rangle\langle x\rangle + \langle x\rangle^2 = \langle x^2 \rangle - \langle x \rangle^2
$$

という、計算に便利な形にもなります（2乗の平均から、平均の2乗を引く）。

さいころで計算し、乱数で実際に振った結果と比べます。

```python
faces = np.arange(1, 7)               # 出る目 1〜6
P = np.full(6, 1 / 6)                 # それぞれの確率
mean = np.sum(faces * P)              # 期待値 ⟨x⟩
var = np.sum((faces - mean)**2 * P)   # 分散 σ²
var2 = np.sum(faces**2 * P) - mean**2 # ⟨x²⟩ - ⟨x⟩² でも同じになるか
print(f"確率の合計 = {P.sum():.3f}")
print(f"期待値 ⟨x⟩ = {mean:.4f}、分散 σ² = {var:.4f}（別の式で {var2:.4f}）、標準偏差 σ = {np.sqrt(var):.4f}")

rng = np.random.default_rng(0)        # 乱数を固定する
for n in [10, 100, 10000, 1000000]:
    rolls = rng.integers(1, 7, size=n)    # 1〜6 の目を n 回
    print(f"{n:>8} 回振る：平均 = {rolls.mean():.4f}、標準偏差 = {rolls.std():.4f}")
```

期待値は 3.5、分散は $35/12 \approx 2.92$、標準偏差は約 1.71 です。振る回数が少ないと平均も標準偏差も期待値からずれますが、回数を増やすと計算した値に近づきます。量子力学で「期待値」と言うときも、同じ意味です：**同じ状態に用意したものを何回も測ったときの平均**。

### やってみよう

`P` を `np.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.5])`（6 が出やすい、いかさまのさいころ）に変えると、期待値と標準偏差はどう変わるでしょうか。乱数で振るところは `rng.choice(faces, size=n, p=P)` に変えて比べましょう。

## 数学：連続の分布と確率密度

さいころの目はとびとびですが、位置のように連続な値はどうでしょうか。たとえば、10 分おきに来るバスの停留所に、時刻表を見ずに行ったときの待ち時間 $x$ を考えます。0〜10 分のどの値も同じくらい出ます。

連続な値では「待ち時間がちょうど 3.000… 分になる確率」は 0 です。意味があるのは「3 分から 3.1 分の間になる確率」のように、幅のある範囲の確率です。そこで、幅 $dx$ の狭い範囲に入る確率が $\rho(x)\,dx$ になるような関数 $\rho(x)$（ロー）を考え、これを **確率密度** といいます。範囲 $a < x < b$ に入る確率は、それを足し合わせた積分

$$
P(a < x < b) = \int_a^b \rho(x)\,dx
$$

で、グラフの面積です。確率密度の単位は「確率 ÷ $x$ の単位」（待ち時間なら 1/分）になります。さいころの式の $\sum$ を $\int$ に、$P(x)$ を $\rho(x)\,dx$ に置きかえると、連続の場合の式になります。

$$
\int \rho(x)\,dx = 1, \qquad \langle x \rangle = \int x\,\rho(x)\,dx, \qquad \sigma^2 = \int (x - \langle x\rangle)^2 \rho(x)\,dx = \langle x^2\rangle - \langle x\rangle^2
$$

待ち時間なら $\rho(x) = 1/10$（1/分、$0 < x < 10$ 分）で、ヒストグラムの棒の幅を細かくしていくと、この形に近づきます。

```python
waits = rng.uniform(0, 10, size=20000)   # 待ち時間 [分] を 20000 人分
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, nbins in zip(axes, [10, 100]):
    # density=True：棒の高さを「割合 ÷ 棒の幅」にする（棒の面積の合計が 1 になる）
    ax.hist(waits, bins=nbins, range=(0, 10), density=True, alpha=0.6, label="2万人の待ち時間")
    ax.plot([0, 10], [0.1, 0.1], "r", lw=2, label=r"確率密度 $\rho(x) = 1/10$")
    ax.set_xlabel("待ち時間 x [分]")
    ax.set_ylabel("確率密度 [1/分]")
    ax.set_title(f"棒の数 {nbins}")
    ax.set_ylim(0, 0.15)
    ax.legend(loc="lower right")
    ax.grid(True)
plt.tight_layout()
plt.show()
```

棒の高さを「割合 ÷ 棒の幅」にすると、棒の数を変えても高さは 0.1 /分 のまわりにそろいます。これが確率密度です。

積分は、コンピュータでは細かく区切って足し合わせます。ここでは `trapezoid(y, x)`（SciPy の関数。点 `x` での値 `y` を台形でつないで面積を足す）を使います。区切りの数を変えて、答えがどう変わるかも見ます。

```python
for npts in [3, 11, 101, 1001]:
    xw = np.linspace(0, 10, npts)           # 待ち時間 [分] を npts 個の点に区切る
    rho = np.full(npts, 0.1)                # 確率密度 [1/分]
    total = trapezoid(rho, xw)
    mean_w = trapezoid(xw * rho, xw)
    sigma_w = np.sqrt(trapezoid(xw**2 * rho, xw) - mean_w**2)
    print(f"点の数 {npts:>5}：合計 = {total:.4f}、平均 = {mean_w:.4f} 分、標準偏差 = {sigma_w:.4f} 分")
print(f"式で計算した値：平均 = 5 分、標準偏差 = 10/√12 = {10 / np.sqrt(12):.4f} 分")
print(f"乱数の2万人：平均 = {waits.mean():.4f} 分、標準偏差 = {waits.std():.4f} 分")
```

合計と平均は少ない点でも合います（$\rho$ も $x\rho$ も直線なので、台形でぴったり面積が出ます）。標準偏差は点が 3 個では約 3.54 分とずれますが、点を増やすと $10/\sqrt{12} \approx 2.89$ 分に近づきます。平均 5 分の前後に、約 ±3 分ばらつく、ということです。

### やってみよう

バスが 20 分おきなら、待ち時間の平均と標準偏差はどうなるでしょうか。`10` を `20` に、`0.1` を `0.05` に変えて確かめましょう（間隔を2倍にすると、どちらも2倍になるはずです）。

## ボルンの確率解釈：$|\psi|^2$ は確率密度

1926 年、マックス・ボルンは、シュレーディンガー方程式の解 $\psi$ を次のように読むことを提案しました（**ボルンの確率解釈**、ボルンの規則ともいいます）。1次元で、時刻 $t$ に電子の位置を測ったとき（$\psi$ は、次の節の「規格化」をしてあるものとします）、

$$
\text{位置が } x \text{ と } x + dx \text{ の間に見つかる確率} = |\psi(x, t)|^2\,dx
$$

つまり、**$|\psi(x, t)|^2$ が、位置の確率密度** です。$a < x < b$ に見つかる確率は

$$
P(a < x < b) = \int_a^b |\psi(x, t)|^2\,dx
$$

です。第3回の「$|\psi|^2$ に比例する」を、比例の定数まで決めたものです。単位も見ておきます。確率は単位なし、$dx$ は m なので、$|\psi|^2$ の単位は 1/m、$\psi$ の単位は $1/\sqrt{\mathrm{m}}$ です。第4回で箱の定常状態の $|\psi|^2$ を 1/nm で描いたのはこのためです。

この解釈は、シュレーディンガー方程式から出てくるものではなく、方程式とは別に付け加える決まりです。正しいと言える理由は、第3回の電子の点の積もり方のように、予想される分布が実験と合うことです。

言い過ぎに気をつけたいことがあります。ボルンの規則が言っているのは「測ったら、どこに、どれくらいの確率で見つかるか」だけです。

- 「電子は測る前から決まった場所にあって、私たちが知らないだけ」とは言っていない
- 「人が見た瞬間に場所が決まる」とも言っていない

測る前の電子がどうなっているのか、測るとはどういうことかには、いくつかの考え方（解釈）があり、物理学者の間でも決着していません。ただ、広く使われている解釈では、測った結果の確率の予想はどれも同じ（ボルンの規則のとおり）で、実験と合います。この教材では、確かめられる「測ったときの確率」を使って進めます。測定については第13回「状態をベクトルで表す（重ね合わせと測定）」でもう少し扱います。

## 規格化：確率の合計を 1 にする

電子はどこかには必ず見つかるので、全部の場所で足した確率は 1 でなければなりません。

$$
\int_{-\infty}^{\infty} |\psi(x, t)|^2\,dx = 1
$$

この条件を満たすように $\psi$ の大きさをそろえることを **規格化** といいます。シュレーディンガー方程式は $\psi$ について1次の式なので、解 $\psi$ を何倍しても解のままです。そこで、$\int|\psi|^2dx$ が有限の値 $C$ になる解を見つけたら、$\psi/\sqrt{C}$ にすれば規格化できます。何倍かしただけの $\psi$ は、確率の分布の形が同じなので、同じ状態を表します（$e^{i\theta}$ のような大きさ 1 の数を掛けても、$|\psi|^2$ は変わらず、同じ状態です）。

第4回で使った箱の定常状態 $\varphi_n(x) = \sqrt{2/L}\,\sin(n\pi x/L)$ の $\sqrt{2/L}$ は、規格化のための数でした。SymPy で確かめます。

```python
x, L = sp.symbols("x L", positive=True)
n = sp.symbols("n", positive=True, integer=True)
phi_n = sp.sqrt(2 / L) * sp.sin(n * sp.pi * x / L)
print("∫ |φ_n|² dx（0 から L）=", sp.simplify(sp.integrate(phi_n**2, (x, 0, L))))
```

$n$ によらず 1 です。次に、規格化されていない関数から規格化してみます。たとえば $\psi(x) = x(L - x)$（$0 < x < L$、外では 0）は、壁で 0 になる山の形です。$\int_0^L |\psi|^2dx$ を数値積分で求め、その平方根で割ります。

```python
L_box = 1e-9                                  # 箱の幅 [m]（1 nm）
xb = np.linspace(0, L_box, 2001)              # 箱の中の位置 [m]
psi_raw = xb * (L_box - xb)                   # 規格化していない ψ（単位は m²）
C = trapezoid(np.abs(psi_raw)**2, xb)         # ∫|ψ|² dx
psi_norm = psi_raw / np.sqrt(C)               # 規格化した ψ [1/√m]
print(f"規格化する前：∫|ψ|²dx = {C:.4e} m^5")
print(f"規格化した後：∫|ψ|²dx = {trapezoid(np.abs(psi_norm)**2, xb):.6f}")
print(f"規格化の数 1/√C = {1 / np.sqrt(C):.4e}、式で求めた √(30/L⁵) = {np.sqrt(30 / L_box**5):.4e}")
```

規格化する前の値は単位も大きさもでたらめですが、$1/\sqrt{C}$ を掛けると合計がぴったり 1 になります（式で積分すると $\int_0^L x^2(L-x)^2dx = L^5/30$ なので、規格化の数は $\sqrt{30/L^5}$ です）。

規格化できない $\psi$ もあります。第4回の平面波 $Ae^{i(kx - \omega t)}$ は $|\psi|^2 = |A|^2$ がどこまでも続くので、積分が限りなく大きくなります。運動量がぴったり決まった状態は、理想化した極端な場合で、実際の電子は、平面波を重ねた「波の固まり」として扱います（第7回「波の固まりが動き、広がる」）。

### やってみよう

`psi_raw` を `np.sin(np.pi * xb / L_box)**2`（壁で 0 になる別の山の形）に変えて規格化し、合計が 1 になることを確かめましょう。

## 位置の平均とばらつきを数値積分で求める

$|\psi|^2$ が確率密度なので、さいころやバスと同じ式で、位置の期待値と標準偏差が計算できます。

$$
\langle x\rangle = \int x\,|\psi(x)|^2\,dx, \qquad \sigma_x = \sqrt{\langle x^2\rangle - \langle x \rangle^2}, \quad \langle x^2\rangle = \int x^2\,|\psi(x)|^2\,dx
$$

$\langle x \rangle$ は「同じ状態の電子の位置を何回も測ったときの平均」、$\sigma_x$ は「そのばらつき」です。幅 1 nm の箱の定常状態 $n = 1, 2, 3$ で計算します（運動量など位置以外の量の期待値の求め方は、第11回「測れる量と演算子、期待値」で扱います）。

```python
def phi_box(n, xx):
    """幅 L_box の箱の n 番目の定常状態の場所の部分 [1/√m]"""
    return np.sqrt(2 / L_box) * np.sin(n * np.pi * xx / L_box)

def position_stats(rho, xx):
    """確率密度 rho [1/m] から、合計・位置の期待値 [m]・標準偏差 [m] を数値積分で求める"""
    total = trapezoid(rho, xx)
    mean_x = trapezoid(xx * rho, xx)
    sigma_x = np.sqrt(trapezoid(xx**2 * rho, xx) - mean_x**2)
    return total, mean_x, sigma_x

fig, ax = plt.subplots(figsize=(10, 4))
for n_q in [1, 2, 3]:
    rho = np.abs(phi_box(n_q, xb))**2
    total, mean_x, sigma_x = position_stats(rho, xb)
    left = trapezoid(rho[xb <= L_box / 2], xb[xb <= L_box / 2])     # 左半分に見つかる確率
    print(f"n = {n_q}：合計 = {total:.4f}、⟨x⟩ = {mean_x * 1e9:.4f} nm、σx = {sigma_x * 1e9:.4f} nm、左半分の確率 = {left:.4f}")
    ax.plot(xb * 1e9, rho / 1e9, label=f"n = {n_q}（σx = {sigma_x * 1e9:.3f} nm）")
ax.set_xlabel("位置 x [nm]")
ax.set_ylabel(r"確率密度 $|\varphi_n|^2$ [1/nm]")
ax.set_title("幅 1 nm の箱の中の電子の、位置の確率密度")
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))   # 線に重ならないよう、グラフの外に置く
ax.grid(True)
plt.show()
print(f"箱の中でどこも同じ確率のとき（バスと同じ形）の σ = L/√12 = {L_box / np.sqrt(12) * 1e9:.4f} nm")
```

どの $n$ でも、分布は箱の真ん中について左右対称なので、$\langle x \rangle = 0.5$ nm、左半分に見つかる確率は 0.5 です。ばらつきは $n = 1$ で約 0.18 nm、$n = 2$ で約 0.27 nm と、$n$ が大きいほど大きくなります。$n = 1$ は真ん中に山が1つなので、真ん中のまわりに集まっています。$n = 2$ は真ん中に $|\psi|^2 = 0$ の点があり、真ん中にはけっして見つからず、左右の山に分かれています。$\langle x\rangle = 0.5$ nm でも、そこに見つかるとは限らない、ということです。

$n$ を大きくすると、細かい山がたくさん並び、全体としては箱の中のどこも同じくらいの確率になります。壁の間を一定の速さで往復するボールを、でたらめな時刻に見たときの分布（バスと同じ一様な分布、$\sigma = L/\sqrt{12} \approx 0.289$ nm）に近づいていきます。式で積分すると $\sigma_x = L\sqrt{1/12 - 1/(2n^2\pi^2)}$ になることが知られていて、$n \to \infty$ で $L/\sqrt{12}$ です（例題でも確かめます）。

### 期待値は「何回も測った平均」

期待値の意味を、乱数で確かめます。$n = 1$ の状態に用意した電子の位置を 1000 回測ったとして、$|\varphi_1|^2$ に従う乱数で位置を選びます（第3回で電子の点を打ったのと同じやり方です）。

```python
rho1 = np.abs(phi_box(1, xb))**2
p_cell = rho1 / rho1.sum()                    # 各点に見つかる確率（合計 1 にしたもの）
measured = rng.choice(xb, size=1000, p=p_cell)

plt.hist(measured * 1e9, bins=40, range=(0, 1), density=True, alpha=0.6, label="1000 回測った位置")
plt.plot(xb * 1e9, rho1 / 1e9, "r", lw=2, label=r"$|\varphi_1|^2$")
plt.xlabel("位置 x [nm]")
plt.ylabel("確率密度 [1/nm]")
plt.title("同じ状態の電子の位置を 1000 回測る")
plt.legend()
plt.grid(True)
plt.show()
_, mean1, sigma1 = position_stats(rho1, xb)
print(f"測った値：平均 = {measured.mean() * 1e9:.4f} nm、標準偏差 = {measured.std() * 1e9:.4f} nm")
print(f"数値積分：⟨x⟩ = {mean1 * 1e9:.4f} nm、σx = {sigma1 * 1e9:.4f} nm")
```

1回ずつの測った値はばらばらですが、1000 回の平均と標準偏差は、数値積分の値とほぼ合います。ここで大事なのは、「1個の電子を何回も測る」のではなく、**同じ状態に用意した電子を、1個ずつ測ることをくり返す** という点です（1回測ると、測った後の状態は変わってしまうことがあるためです。第13回で扱います）。

### やってみよう

`size=1000` を `size=50` や `size=100000` に変えると、測った平均は期待値にどれくらい近づくでしょうか。また、`phi_box(1, xb)` を `phi_box(2, xb)` に変えると、ヒストグラムの真ん中はどうなりますか。

## 確率の流れ：合計の確率は時間がたっても 1 のまま

第4回で、箱の定常状態を2つ重ねた

$$
\psi(x, t) = \frac{1}{\sqrt{2}}\left[\varphi_1(x)\,e^{-iE_1 t/\hbar} + \varphi_2(x)\,e^{-iE_2 t/\hbar}\right]
$$

では、確率の山が左右に行き来することを見ました。このとき、位置の期待値 $\langle x\rangle$ も時間とともに変わるはずです。一方で、電子が消えたり増えたりはしないので、合計の確率は1のままでなければなりません。数値積分で確かめます。

```python
E1 = hbar**2 * np.pi**2 / (2 * m_e * L_box**2)   # n = 1 のエネルギー [J]
E2 = 4 * E1                                       # n = 2 のエネルギー [J]
T_osc = 2 * np.pi * hbar / (E2 - E1)              # 確率の山が1往復する時間 [s]

def psi_sup(xx, tt):
    """φ1 と φ2 を半分ずつ重ねた状態 ψ(x, t) [1/√m]"""
    return (phi_box(1, xx) * np.exp(-1j * E1 * tt / hbar)
            + phi_box(2, xx) * np.exp(-1j * E2 * tt / hbar)) / np.sqrt(2)

ts = np.linspace(0, 2 * T_osc, 201)               # 時刻 [s]（2往復ぶん）
totals, means, lefts = [], [], []
half = xb <= L_box / 2
for tt in ts:
    rho_t = np.abs(psi_sup(xb, tt))**2
    total, mean_x, _ = position_stats(rho_t, xb)
    totals.append(total)
    means.append(mean_x)
    lefts.append(trapezoid(rho_t[half], xb[half]))
totals, means, lefts = np.array(totals), np.array(means), np.array(lefts)
print(f"1往復の時間 = {T_osc * 1e15:.2f} fs")
print(f"合計の確率：最小 {totals.min():.6f}、最大 {totals.max():.6f}")
print(f"⟨x⟩ の範囲：{means.min() * 1e9:.4f} 〜 {means.max() * 1e9:.4f} nm")

plt.plot(ts * 1e15, totals, label="合計の確率")
plt.plot(ts * 1e15, lefts, label="左半分に見つかる確率")
plt.plot(ts * 1e15, means * 1e9, "--", label=r"位置の期待値 $\langle x\rangle$ [nm]")
plt.xlabel("時刻 t [fs]")
plt.ylabel(r"確率、または $\langle x\rangle$ [nm]")
plt.title("確率の山が行き来しても、合計は 1 のまま")
plt.legend(loc="upper left", bbox_to_anchor=(1.01, 1))   # 線に重ならないよう、グラフの外に置く
plt.grid(True)
plt.show()
```

$\langle x \rangle$ は約 0.32 nm と 0.68 nm の間を、約 3.7 fs で往復しています（式で積分すると、振れ幅は $16L/(9\pi^2) \approx 0.18L$ です）。左半分に見つかる確率も 0.5 を中心に増えたり減ったりしますが、合計はずっと 1 のままです。

これはこの例だけのことではありません。シュレーディンガー方程式（$V$ が実数のとき）からは、どんな解でも

$$
\frac{\partial |\psi|^2}{\partial t} + \frac{\partial j}{\partial x} = 0, \qquad j(x, t) = \frac{\hbar}{m}\,\mathrm{Im}\left(\psi^* \frac{\partial \psi}{\partial x}\right)
$$

が成り立つことが示せます（ここでは結果だけ使います。$\mathrm{Im}$ は虚部）。$j$ を **確率の流れ** といい、1次元では「1秒あたりに、その点を左から右へ通りすぎる確率」（右向きを正とし、左向きに通る分を差し引いた正味の量。単位 1/s）です。この式は、水の量や電荷の保存と同じ形で、「ある区間の確率が減るのは、その分が端から流れ出たときだけ」という意味です。たとえば左半分（$0 < x < L/2$）の確率 $P_{\text{左}}$ は、壁 $x = 0$ では $\psi = 0$ で流れが無いので、

$$
\frac{dP_{\text{左}}}{dt} = -j(L/2, t)
$$

と、真ん中を通る流れだけで変わります。これを数値で確かめます。なお、平面波 $Ae^{i(kx-\omega t)}$ では $j = (\hbar k/m)|A|^2$ で、「速さ $\hbar k/m = p/m$ × 確率密度」になります。

```python
def current(xx, tt):
    """確率の流れ j(x, t) = (ħ/m) Im(ψ* ∂ψ/∂x) [1/s]。∂ψ/∂x は np.gradient で数値的に求める"""
    psi = psi_sup(xx, tt)
    dpsi = np.gradient(psi, xx)
    return hbar / m_e * np.imag(np.conj(psi) * dpsi)

i_mid = np.argmin(np.abs(xb - L_box / 2))         # x = L/2 に一番近い点
j_mid = np.array([current(xb, tt)[i_mid] for tt in ts])
dP_dt = np.gradient(lefts, ts, edge_order=2)      # 左半分の確率の変わる速さ [1/s]（両端も2次の精度で）

plt.plot(ts * 1e15, dP_dt / 1e15, label="左半分の確率の変わる速さ $dP/dt$")
plt.plot(ts * 1e15, -j_mid / 1e15, "--", label="真ん中の流れの符号を変えたもの $-j(L/2)$")
plt.xlabel("時刻 t [fs]")
plt.ylabel(r"[$10^{15}$ /s]")
plt.title("左半分の確率の変わる速さ ＝ 真ん中から入ってくる流れ")
plt.legend(loc="upper left", bbox_to_anchor=(1.01, 1))   # 線に重ならないよう、グラフの外に置く
plt.grid(True)
plt.show()
print(f"2つの差の最大 / 値の最大 = {np.max(np.abs(dP_dt + j_mid)) / np.max(np.abs(j_mid)):.2e}")
```

2本の線はぴったり重なっています（差は数値の微分による小さなずれだけです）。確率は、どこかで急に消えて別の場所に現れるのではなく、流れとしてつながって移っていきます。そして全体を足すと出入りが打ち消し合い、合計の確率は時間がたっても変わりません。一度規格化しておけば、ずっと規格化されたままなので、規格化は最初の時刻に1回すれば十分です。

### やってみよう

`ts` の点の数 `201` を `21` に変えると、2本の線の差はどうなるでしょうか（数値の微分の刻みが粗くなります）。

## 実例：「原子の大きさ」とは何のことか

原子の大きさは約 0.1 nm と言われます。でも、電子が確率でしか見つからないなら、原子のふちはどこにあるのでしょうか。

水素原子でいちばんエネルギーの低い状態の電子について、原子核からの距離 $r$ の確率密度は、

$$
P(r) = \frac{4 r^2}{a_0^3}\,e^{-2r/a_0} \qquad (r \ge 0)
$$

になることが知られています（3次元のシュレーディンガー方程式を解いて出てくる結果です。ここでは結果だけ使います。導き方は第18回「水素原子」）。$a_0 \approx 0.0529$ nm は **ボーア半径** です。$P(r)\,dr$ が「距離が $r$ と $r + dr$ の間に見つかる確率」なので、これまでと同じ式で平均とばらつきが出せます。

ここで $r^2$ が付いていることに気をつけましょう。3次元では、ボルンの規則は「小さな体積 $dV$ の中に見つかる確率が $|\psi|^2\,dV$」になり、$|\psi|^2$ の単位は 1/m³ です。この状態の波動関数は $\psi = e^{-r/a_0}/\sqrt{\pi a_0^3}$ で、$|\psi|^2$ がいちばん大きいのは原子核の位置 $r = 0$ です。ところが、距離が $r$ と $r + dr$ の間にある場所は、半径 $r$・厚さ $dr$ の薄い球の殻で、その体積は（球の表面積 × 厚さ）$4\pi r^2\,dr$ です。そこで「距離が $r$ と $r+dr$ の間」の確率は $|\psi|^2 \times 4\pi r^2\,dr$ となり、$P(r) = 4\pi r^2|\psi|^2$ が上の式です（単位は 1/m）。原子核のすぐ近くは $|\psi|^2$ は大きくても殻の体積が小さいので、$P(r)$ は $r = 0$ で 0 になります。

```python
r = np.linspace(0, 20 * a0, 20001)        # 原子核からの距離 [m]（20 a0 まで。その先の確率は 1e-15 ほど）
P_r = 4 * r**2 / a0**3 * np.exp(-2 * r / a0)
psi_1s = np.exp(-r / a0) / np.sqrt(np.pi * a0**3)   # 波動関数 ψ [1/m^(3/2)]
print(f"4πr²|ψ|² と P(r) の差の最大 / P(r) の最大 = {np.max(np.abs(4 * np.pi * r**2 * psi_1s**2 - P_r)) / P_r.max():.1e}")
print(f"|ψ|² が最大の距離 = {r[np.argmax(psi_1s**2)] * 1e9:.4f} nm（原子核の位置）")
total_r, mean_r, sigma_r = position_stats(P_r, r)
r_peak = r[np.argmax(P_r)]
print(f"合計 = {total_r:.6f}")
print(f"いちばん見つかりやすい距離 = {r_peak * 1e9:.4f} nm（a0 の {r_peak / a0:.3f} 倍）")
print(f"距離の期待値 ⟨r⟩ = {mean_r * 1e9:.4f} nm（a0 の {mean_r / a0:.3f} 倍）、標準偏差 = {sigma_r * 1e9:.4f} nm")
for k in [2, 5]:
    outside = trapezoid(P_r[r >= k * a0], r[r >= k * a0])
    print(f"{k} a0 = {k * a0 * 1e9:.3f} nm より外に見つかる確率 = {outside:.4f}")

plt.plot(r * 1e9, P_r / 1e9)
plt.axvline(mean_r * 1e9, color="k", ls="--", label=rf"期待値 $\langle r\rangle$ = {mean_r * 1e9:.3f} nm")
plt.xlim(0, 0.4)
plt.xlabel("原子核からの距離 r [nm]")
plt.ylabel("確率密度 P(r) [1/nm]")
plt.title("水素原子の電子が、原子核からどれくらいの距離に見つかるか")
plt.legend()
plt.grid(True)
plt.show()
```

いちばん見つかりやすい距離は $a_0 \approx 0.053$ nm です（「小さな体積あたり」でいちばん見つかりやすい場所は原子核の位置ですが、「距離」で見ると殻の体積 $4\pi r^2dr$ の重みが付くので $a_0$ になります）。平均の距離は $1.5a_0 \approx 0.079$ nm で、ばらつきは約 0.046 nm です。2 $a_0$（約 0.11 nm）より外に見つかる確率は約 24 %、5 $a_0$（約 0.26 nm）より外でも約 0.3 % あります。確率は遠くへ行くほど急に小さくなりますが、ここで 0 になるというふちはありません。「原子の大きさ約 0.1 nm」は、このような確率の分布の広がりのおおよその目安です（原子どうしが並んだときの間隔などから決める大きさで、決め方によって値が少し変わります）。

## 例題

### 例題1

幅 1 nm の箱の定常状態 $n = 3$ と $n = 10$ について、位置の期待値 $\langle x \rangle$ と標準偏差 $\sigma_x$ を数値積分で求め、式 $\sigma_x = L\sqrt{1/12 - 1/(2n^2\pi^2)}$ と比べましょう。また $n = 3$ で、左の 1/3（$0 < x < L/3$）に見つかる確率を求めてください。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。NumPy の配列 x のうち、ある値より小さい所だけで数値積分するには、どう書けばよいですか。」

### 例題2

さいころを2つ振ったときの目の和について、期待値と標準偏差を求めましょう。和が 2〜12 になる確率を、36 通りを全部数えて作り、$\sum x P(x)$ などの式で計算してください。1つのときの期待値・分散と比べて、何倍になっていますか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。2つのさいころの目の組 36 通りを、Python の二重の for で数えて、和ごとの回数を数えるにはどうすればよいですか。」

### 例題3

$\psi(x) = N e^{-x^2/(4s^2)}$（$s = 0.1$ nm）という形の波動関数を考えます（ガウス関数と呼ばれる山の形で、第7回「波の固まりが動き、広がる」で使います）。$x$ を $-1$ nm 〜 $1$ nm に区切り、数値積分で規格化の数 $N$ を求め、式 $N = (2\pi s^2)^{-1/4}$ と比べましょう。さらに $\langle x \rangle$ と $\sigma_x$ を求め、$\sigma_x = s$ になることを確かめ、$-s < x < s$ に見つかる確率も求めてください。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。規格化していない ψ で ∫|ψ|²dx = C が出たとき、規格化の数 N は C を使ってどう書けますか。」

### 例題4

この回で規格化した $\psi(x) = \sqrt{30/L^5}\,x(L - x)$（$L = 1$ nm）と、箱の $n = 1$ の定常状態 $\varphi_1$ は、どちらも真ん中に山が1つの形です。2つの確率密度を同じグラフに描き、それぞれの $\sigma_x$ を数値積分で求めて比べましょう。さらに、SymPy で $\psi$ の $\langle x \rangle$ と $\sigma_x$ を式のまま求めてください（$\sigma_x = L/\sqrt{28}$ になります）。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。SymPy で x² × (規格化した ψ)² を 0 から L まで積分するには、sp.integrate をどう書けばよいですか。」

## この回のポイント

- 確率の期待値は $\langle x\rangle = \sum x P(x)$（連続なら $\int x\rho(x)\,dx$）、ばらつきは分散 $\sigma^2 = \langle x^2\rangle - \langle x\rangle^2$ と標準偏差 $\sigma$。期待値は「同じ状態のものを何回も測ったときの平均」で、1回で出る値とは限らない
- ボルンの確率解釈：$|\psi(x, t)|^2$ は位置の確率密度（1次元で単位 1/m）で、$\int|\psi|^2dx = 1$ になるように規格化する。言っているのは「測ったらどこにどれくらいの確率で見つかるか」で、測る前の電子の姿までは言っていない
- 位置の平均とばらつきは $|\psi|^2$ を使った数値積分で求められる。確率は流れ $j$ としてつながって移り、合計の確率は時間がたっても 1 のまま保たれる

## 解答

### 例題1の解答

```python
for n_q in [3, 10]:
    rho = np.abs(phi_box(n_q, xb))**2
    _, mean_x, sigma_x = position_stats(rho, xb)
    formula = L_box * np.sqrt(1 / 12 - 1 / (2 * n_q**2 * np.pi**2))
    print(f"n = {n_q}：⟨x⟩ = {mean_x * 1e9:.4f} nm、σx = {sigma_x * 1e9:.4f} nm（式では {formula * 1e9:.4f} nm）")

rho3 = np.abs(phi_box(3, xb))**2
third = xb <= L_box / 3
print(f"n = 3 で左の 1/3 に見つかる確率 = {trapezoid(rho3[third], xb[third]):.4f}")
```

$n = 3$ では $\sigma_x \approx 0.279$ nm、$n = 10$ では約 0.288 nm で、式とよく合い、$L/\sqrt{12} \approx 0.289$ nm に近づいています。$n = 3$ では箱の中に山がちょうど3つあり、左の 1/3 に1つの山がまるごと入るので、確率はちょうど 1/3 です。

### 例題2の解答

```python
counts = {}
for a in range(1, 7):
    for b in range(1, 7):
        s = a + b
        counts[s] = counts.get(s, 0) + 1
sums = np.array(sorted(counts))                    # 和 2〜12
P2 = np.array([counts[s] for s in sums]) / 36      # それぞれの確率
mean2 = np.sum(sums * P2)
var2 = np.sum(sums**2 * P2) - mean2**2
print("和と確率：", dict(zip(sums.tolist(), np.round(P2, 4).tolist())))
print(f"期待値 = {mean2:.4f}、分散 = {var2:.4f}、標準偏差 = {np.sqrt(var2):.4f}")
print(f"1つのとき：期待値 3.5、分散 {35 / 12:.4f}、標準偏差 {np.sqrt(35 / 12):.4f}")
print(f"期待値は {mean2 / 3.5:.2f} 倍、分散は {var2 / (35 / 12):.2f} 倍、標準偏差は {np.sqrt(var2) / np.sqrt(35 / 12):.3f} 倍")
```

期待値は 7（1つのときの2倍）、分散は $35/6 \approx 5.83$（2倍）、標準偏差は約 2.42（$\sqrt{2} \approx 1.41$ 倍）です。互いに関係なく決まる量を足すと、期待値も分散も足し算になります。標準偏差は $\sqrt{2}$ 倍にしかならないので、平均に比べたばらつきの割合は小さくなります（たくさん測って平均すると値が落ち着く理由の1つです）。

### 例題3の解答

```python
s_w = 0.1e-9                                       # 広がりの目安 s [m]
xg = np.linspace(-1e-9, 1e-9, 4001)                # 位置 [m]
psi_g_raw = np.exp(-xg**2 / (4 * s_w**2))
N_num = 1 / np.sqrt(trapezoid(np.abs(psi_g_raw)**2, xg))
print(f"N（数値）= {N_num:.5e}、N（式）= {(2 * np.pi * s_w**2)**(-0.25):.5e}  [1/√m]")

rho_g = np.abs(N_num * psi_g_raw)**2
_, mean_g, sigma_g = position_stats(rho_g, xg)
inside = np.abs(xg) <= s_w * (1 + 1e-9)            # 小数の誤差で端の点 ±s が落ちないよう、ほんの少し広げる
print(f"⟨x⟩ = {mean_g * 1e9:.4f} nm、σx = {sigma_g * 1e9:.4f} nm")
print(f"-s < x < s に見つかる確率 = {trapezoid(rho_g[inside], xg[inside]):.4f}")
```

数値の $N$ は式の値と合います。$|\psi|^2 = N^2 e^{-x^2/(2s^2)}$ は、平均 0・標準偏差 $s$ の正規分布の形なので、$\langle x\rangle = 0$、$\sigma_x = 0.1$ nm です（$\psi$ の指数の 4 は、2乗して 2 になるように選んであります）。$\pm s$ の間に見つかる確率は約 0.683（約 68 %）で、正規分布でよく知られた値です。

### 例題4の解答

```python
psi_p = np.sqrt(30 / L_box**5) * xb * (L_box - xb)
rho_p = np.abs(psi_p)**2
rho_1 = np.abs(phi_box(1, xb))**2
_, _, sig_p = position_stats(rho_p, xb)
_, _, sig_1 = position_stats(rho_1, xb)
print(f"x(L-x) の形：σx = {sig_p * 1e9:.4f} nm（L/√28 = {L_box / np.sqrt(28) * 1e9:.4f} nm）")
print(f"φ1：σx = {sig_1 * 1e9:.4f} nm")

plt.plot(xb * 1e9, rho_p / 1e9, label=r"$\sqrt{30/L^5}\,x(L-x)$ の2乗")
plt.plot(xb * 1e9, rho_1 / 1e9, "--", label=r"$|\varphi_1|^2$")
plt.xlabel("位置 x [nm]")
plt.ylabel("確率密度 [1/nm]")
plt.title("よく似た2つの確率密度")
plt.legend()
plt.grid(True)
plt.show()

# SymPy で式のまま（x, L は上で記号として作ったもの）
psi_s = sp.sqrt(30 / L**5) * x * (L - x)
mean_s = sp.integrate(x * psi_s**2, (x, 0, L))
x2_s = sp.integrate(x**2 * psi_s**2, (x, 0, L))
print("⟨x⟩ =", sp.simplify(mean_s), "、⟨x²⟩ =", sp.simplify(x2_s), "、σx =", sp.simplify(sp.sqrt(x2_s - mean_s**2)))
```

$x(L-x)$ の形は $\sigma_x = L/\sqrt{28} \approx 0.189$ nm、$\varphi_1$ は約 0.181 nm で、ほとんど同じです（グラフでも2本はよく重なります）。SymPy では $\sigma_x$ が $\sqrt{7}L/14$ の形で出ますが、$L/\sqrt{28}$ と同じです。$\langle x\rangle = L/2$、$\langle x^2\rangle = 2L^2/7$ なので、$\sigma_x^2 = 2/7 - 1/4 = 1/28$（$L^2$ を単位として）です。ただし、$x(L-x)$ の形は箱の定常状態ではないので、時間がたつと形が変わります（定常状態を重ねたものとして表せます。第6回「箱に閉じこめた粒子」の後で考えてみましょう）。

次の回：第6回「箱に閉じこめた粒子」
