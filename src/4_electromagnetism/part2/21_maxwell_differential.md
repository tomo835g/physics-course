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

# 教材4「電磁気学」第2部 第21回　マクスウェル方程式を各点の式に書き直す（微分の形）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/4_electromagnetism/part2/21_maxwell_differential.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

## この回でできるようになること

- 積分の形のマクスウェル方程式（4つの式）を、ガウスの発散定理とストークスの定理で、各点で成り立つ式（微分の形）に書き直し、「どの立体・どの面でも成り立つから、中身が各点で等しい」という論法を説明できる
- 4つの式が各点で何を言っているか（電荷密度 $\rho$ と電流密度 $\vec J$ との関係）と、そこから電荷の保存（連続の式）が出てくることを説明できる
- 一様に帯電した球、太い導線、変わる磁場の中の電場、充電中のコンデンサで、4つの式を SymPy で確かめ、格子の上の差分でも確かめられる

## 先に済ませておく回

第19回「電場が変わっても磁場ができる（変位電流）と、マクスウェル方程式（積分の形）」（4つの式、$\Phi_E$・$\Phi_B$、向きの約束）、第20回「数学：湧き出しと渦（発散と回転）」（発散・回転、ガウスの発散定理とストークスの定理、回転の発散は $0$、格子の上の中心差分）。具体例で、第6回「ガウスの法則」（一様に帯電した球）、第14回「電流のまわりを一周して磁場を求める（アンペールの法則）」（太い導線）、第16回「磁場が変わると電流が流れる（電磁誘導）」（ソレノイドのまわりの誘導電場）の結果を使います。

```python
# 先頭のセル：グラフで日本語を使うための準備
!pip install -q matplotlib-fontja
```

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib_fontja  # 日本語をグラフに出すため
import sympy as sp
from scipy import constants as const  # 物理定数（CODATA という国際的な推奨値）
from scipy.integrate import trapezoid  # 台形の和で積分する関数

eps0 = const.epsilon_0     # 真空の誘電率 [F/m]
mu0 = const.mu_0           # 真空の透磁率 [T m/A]
c = const.c                # 光の速さ [m/s]
e_charge = const.e         # 電気素量 [C]

# SymPy で使う座標と時刻の記号（この回の最後まで、この名前のまま使う）
x, y, z, t = sp.symbols("x y z t", real=True)


def div(F):
    """ベクトル場 F = [Fx, Fy, Fz]（SymPy の式）の発散"""
    return sp.simplify(sp.diff(F[0], x) + sp.diff(F[1], y) + sp.diff(F[2], z))


def curl(F):
    """ベクトル場 F = [Fx, Fy, Fz]（SymPy の式）の回転"""
    return [sp.simplify(sp.diff(F[2], y) - sp.diff(F[1], z)),
            sp.simplify(sp.diff(F[0], z) - sp.diff(F[2], x)),
            sp.simplify(sp.diff(F[1], x) - sp.diff(F[0], y))]
```

## 問い：大きな面の式から、各点の式へ

第19回で、電場と磁場の基本の法則が4つの式にそろいました（$S$ と $C$ は動かない面と道。閉じた面の $d\vec A$ は外向き、道と面の組は右ねじ）。

$$\oint_S\vec E\cdot d\vec A=\frac{Q_{\text{内}}}{\varepsilon_0},\qquad \oint_S\vec B\cdot d\vec A=0,$$

$$\oint_C\vec E\cdot d\vec l=-\frac{d\Phi_B}{dt},\qquad \oint_C\vec B\cdot d\vec l=\mu_0I_{\text{内}}+\mu_0\varepsilon_0\frac{d\Phi_E}{dt}$$

どれも、ある面や道の「全体」についての式です。ある1点のまわりで場がどうなっているかを知るには向いていませんし、電磁波のように、場が空間の各点で少しずつ隣を作っていくようすを追うにも不便です。

第20回で、「小さな箱から出ていく流束 ÷ 体積」として発散を、「小さな輪を一周した線積分 ÷ 面積」として回転を作り、ガウスの発散定理とストークスの定理で、大きな面・道の積分と、中の各点の発散・回転を結びました。この回は、その道具で4つの式を**各点の式**に書き直します。書き直した結果を先に見せておくと、次の4つです。

$$\nabla\cdot\vec E=\frac{\rho}{\varepsilon_0},\qquad \nabla\cdot\vec B=0,\qquad \nabla\times\vec E=-\frac{\partial\vec B}{\partial t},\qquad \nabla\times\vec B=\mu_0\vec J+\mu_0\varepsilon_0\frac{\partial\vec E}{\partial t}$$

これを**マクスウェル方程式の微分の形**といいます。中身は積分の形と同じ法則で、書き方が違うだけです（場がなめらかな所では、どちらからも、もう片方が出ます）。

## 電荷密度と電流密度：「中の電荷」「貫く電流」を各点の量に

積分の形の右辺の $Q_{\text{内}}$（面の中の電荷）と $I_{\text{内}}$（面を貫く電流）は、面や立体全体の量です。各点の式にするには、これを各点の量で書き直す必要があります。

**電荷密度** $\rho$（ロー）は、その場所の $1\ \mathrm{m^3}$ あたりの電荷 [$\mathrm{C/m^3}$] です。立体 $V$ の中の電荷は、$\rho$ を体積で足したものです（第4回「広がった電荷が作る電場（数学：面や立体で足し合わせる（重積分））」の3重積分）。

$$Q_{\text{内}}=\int_V\rho\ dV$$

**電流密度** $\vec J$ は、第20回で使ったとおり、向きが電流の向きで、大きさが電流に垂直な面 $1\ \mathrm{m^2}$ あたりの電流 [$\mathrm{A/m^2}$] のベクトルです。面 $S$ を貫く電流は、$\vec J$ の流束です（第5回「数学：面を貫く量を足す（流束と面積分）」と同じ形）。

$$I_{\text{内}}=\int_S\vec J\cdot d\vec A$$

$\vec J$ が面に斜めに当たれば、面に垂直な成分だけが貫く、ということが内積に入っています。

どれくらいの大きさかを見ておきます。

```python
# 電流密度：半径 1 mm の銅線に 10 A
I_w, a_w = 10.0, 1.0e-3
print(f"銅線の中の電流密度 J = {I_w / (np.pi * a_w**2):.2e} A/m^2")

# 電荷密度：半径 10 cm の球に 1 nC を一様に広げる
Q_b, a_b = 1.0e-9, 0.10
rho_b = Q_b / (4 / 3 * np.pi * a_b**3)
print(f"球の中の電荷密度 ρ = {rho_b:.2e} C/m^3（1 m^3 あたり、電気素量 {rho_b / e_charge:.1e} 個ぶん）")
```

$1\ \mathrm{nC}$ を半径 $10\ \mathrm{cm}$ に広げると $\rho\approx2.4\times10^{-7}\ \mathrm{C/m^3}$ で、電子1個の電荷（電気素量、約 $1.6\times10^{-19}\ \mathrm C$）にして $1\ \mathrm{m^3}$ あたり約 $1.5\times10^{12}$ 個ぶんです。$1\ \mathrm{cm^3}$ あたりなら約 $150$ 万個ぶんで、なめらかに広がった量として扱ってよい数です。逆に言えば、電荷はもともと電子や陽子という粒なので、$\rho$ は「十分小さいが、粒がたくさん入る大きさの体積で平均した量」です。この教材の電荷密度・電流密度は、この意味で使います。

## ガウスの法則を各点の式にする

ガウスの法則の左辺に、第20回のガウスの発散定理 $\oint_S\vec E\cdot d\vec A=\int_V\nabla\cdot\vec E\ dV$ を使い（$V$ は閉じた面 $S$ の中の立体）、右辺を電荷密度の積分で書くと

$$\int_V\nabla\cdot\vec E\ dV=\int_V\frac{\rho}{\varepsilon_0}\,dV,\qquad\text{つまり}\qquad\int_V\left(\nabla\cdot\vec E-\frac{\rho}{\varepsilon_0}\right)dV=0$$

です。ここが大事なところで、この式は、ある1つの立体ではなく、**どんな立体 $V$ でも**成り立ちます。ガウスの法則が、どんな閉じた面でも成り立つからです。

ここから、かっこの中身 $g=\nabla\cdot\vec E-\rho/\varepsilon_0$ が、**どの点でも $0$** だと言えます。理由は次のとおりです。

- 仮に、ある点 $P$ で $g>0$ だったとする。$g$ がなめらか（少なくとも、場所について連続）なら、$P$ のごく近くでも $g>0$ のまま
- そこで、$P$ を中心にした、ごく小さな球を立体 $V$ に選ぶ。中ではどこでも $g>0$ なので、積分 $\int_Vg\,dV$ は正になる
- これは「どんな $V$ でも積分は $0$」と食い違う。$g<0$ の点があっても、同じく食い違う。だから、どの点でも $g=0$

こうして、各点で

$$\boxed{\ \nabla\cdot\vec E=\frac{\rho}{\varepsilon_0}\ }$$

が出ます。**電場の湧き出しの割合は、その場所の電荷密度を $\varepsilon_0$ で割ったもの**です。正の電荷がある所から電場が湧き出し、負の電荷がある所に吸い込まれ、電荷のない所では、入った分だけ出ていきます。第20回で、一様に帯電した球の中で見た「発散 $=\rho/\varepsilon_0$」は、いつでもどこでも成り立つ、ということです。

単位を確かめます。左辺は電場 [$\mathrm{V/m}$] を長さで割って [$\mathrm{V/m^2}$]。右辺は $\mathrm{(C/m^3)}/\mathrm{(C/(V\,m))}=\mathrm{V/m^2}$ で、そろっています。

「どんな立体でも」が効いていることを、例で見ておきます。$g=x$ という関数を考えます。原点を中心とする立方体 $-1\le x,y,z\le1$ で積分すると、$x>0$ の側と $x<0$ の側が打ち消し合って $0$ です。でも $g$ はもちろん $0$ ではありません。1つの立体で積分が $0$ でも、中身が $0$ とは限りません。立体をずらすと、すぐに $0$ でなくなります。

```python
g = x
print("立方体 -1 ≤ x, y, z ≤ 1 での積分：", sp.integrate(g, (x, -1, 1), (y, -1, 1), (z, -1, 1)))
print("立方体  0 ≤ x, y, z ≤ 1 での積分：", sp.integrate(g, (x, 0, 1), (y, 0, 1), (z, 0, 1)))
print("点 (0.5, 0, 0) を中心とする一辺 0.1 の立方体での積分 ÷ 体積：",
      sp.integrate(g, (x, sp.Rational(45, 100), sp.Rational(55, 100)), (y, -0.05, 0.05), (z, -0.05, 0.05)) / 0.1**3)
```

最後の行は、点 $(0.5,\ 0,\ 0)$ のまわりの小さな立方体で「積分 ÷ 体積」を取ったもので、その点の $g$ の値 $0.5$ になっています。小さな立体を選べば、その点の中身の値が拾える。これが上の論法の中心です。

この論法には条件があります。$\vec E$ と $\rho$ がなめらか（発散が計算でき、値が飛ばない）なことです。点電荷（$\rho$ が1点に集まって無限大）や、導体の表面の電荷（面に集まった電荷で、そこで電場が飛ぶ）では、そのままでは使えません。そういう所は、積分の形のガウスの法則で扱います（点電荷も微分の形で扱う道具はありますが、この教材では扱いません）。

### やってみよう

上のセルの3つ目の積分で、中心を $(-0.3,\ 0,\ 0)$ に変えると（`x` の範囲を `(x, -0.35, -0.25)` に）、「積分 ÷ 体積」はいくつになるでしょうか。$g$ を `x**2 - y**2` に変えて、立方体 $-1\le x,y,z\le1$ での積分が $0$ になることと、小さな立方体では $0$ にならない点があることも確かめましょう。

## 磁場のガウスの法則を各点の式にする

まったく同じ手順で、$\oint_S\vec B\cdot d\vec A=0$ に発散定理を使うと、どんな立体でも $\int_V\nabla\cdot\vec B\,dV=0$ なので、

$$\boxed{\ \nabla\cdot\vec B=0\ }$$

です。**磁場には、どこにも湧き出し口・吸い込み口がない**。電場の式の右辺 $\rho/\varepsilon_0$ にあたる「磁荷の密度」がないということで、第19回で述べたとおり、N 極だけの磁荷（磁気単極子）は探されてきましたが、見つかっていません。磁場の線（磁力線）は、どこかで始まったり終わったりせず、閉じた輪になるか、無限に続きます。

## ファラデーの法則を各点の式にする

次は、道と面の組の式です。ファラデーの法則

$$\oint_C\vec E\cdot d\vec l=-\frac{d}{dt}\int_S\vec B\cdot d\vec A$$

の左辺に、第20回のストークスの定理 $\oint_C\vec E\cdot d\vec l=\int_S(\nabla\times\vec E)\cdot d\vec A$ を使います。右辺は、面 $S$ が**動かない**ので、時間の微分を積分の中に入れられます。

$$\frac{d}{dt}\int_S\vec B\cdot d\vec A=\int_S\frac{\partial\vec B}{\partial t}\cdot d\vec A$$

中に入ると、時間の微分は**偏微分** $\partial/\partial t$ になります。$\vec B$ は場所 $(x,y,z)$ と時刻 $t$ の関数で、場所を変えずに時間だけを進めたときの変わり方、という意味だからです（面が動く場合は、この入れかえができません。そのときは第16回のとおり、ローレンツ力の分も合わせて考えます）。合わせると

$$\int_S\left(\nabla\times\vec E+\frac{\partial\vec B}{\partial t}\right)\cdot d\vec A=0$$

が、**どんな面 $S$ でも**成り立ちます。かっこの中のベクトルを $\vec G$ とします。

ガウスの法則のときとの違いは、$\vec G$ がベクトルで、面には向き（法線 $\hat n$）があることです。ある点 $P$ を中心に、ごく小さな平らな円板を置くと、$\int_S\vec G\cdot d\vec A\approx(\vec G\cdot\hat n)\times(\text{円板の面積})$ なので、$\vec G\cdot\hat n=0$ です。円板の向きは自由に選べるので、$\hat n$ を $x$、$y$、$z$ の向きに置けば、$\vec G$ の3つの成分がどれも $0$、つまり $\vec G=\vec0$ です（上と同じく、$\vec G$ がなめらかなとき）。こうして

$$\boxed{\ \nabla\times\vec E=-\frac{\partial\vec B}{\partial t}\ }$$

が出ます。**磁場が時間とともに変わっている所では、電場がその点のまわりに渦を巻く**。渦の軸の向きは、磁場の変わる向きの逆です（マイナスの符号。レンツの法則）。

単位：左辺は [$\mathrm{V/m^2}$]、右辺は $\mathrm{T/s}$ で、$\mathrm T=\mathrm{V\,s/m^2}$（第16回で、磁束 $\mathrm{T\,m^2}$ の時間変化が起電力 $\mathrm V$ だったこと）なので $\mathrm{V/m^2}$。そろっています。

磁場が変わらないとき（静電場）は $\nabla\times\vec E=\vec0$ です。第20回で見た「勾配の回転は $0$」により、第7回「電位：電気の山と谷（電場はその坂）（数学：線積分と勾配）」の $\vec E=-\nabla V$ と書ける電場は、必ずこの式を満たします。逆に、回転がどこでも $\vec0$ の電場は電位で書けることも知られていて（ここは結果だけ使います）、$\nabla\times\vec E=\vec0$ は「電位が作れる」ことの各点の言い方になっています。

## アンペール・マクスウェルの法則を各点の式にする

最後の式も同じ手順です。左辺にストークスの定理を使い、右辺の $I_{\text{内}}$ を $\int_S\vec J\cdot d\vec A$ で、$\dfrac{d\Phi_E}{dt}$ を $\displaystyle\int_S\frac{\partial\vec E}{\partial t}\cdot d\vec A$ で書くと（面は動かない）

$$\int_S\left(\nabla\times\vec B-\mu_0\vec J-\mu_0\varepsilon_0\frac{\partial\vec E}{\partial t}\right)\cdot d\vec A=0$$

が、どんな面でも成り立ちます。小さな円板をいろいろな向きに置けば、かっこの中が $\vec0$ になって

$$\boxed{\ \nabla\times\vec B=\mu_0\vec J+\mu_0\varepsilon_0\frac{\partial\vec E}{\partial t}\ }$$

です。**電流が流れている所と、電場が時間とともに変わっている所では、磁場がその点のまわりに渦を巻く**。右辺の2つ目の項は、第19回の変位電流 $\varepsilon_0\,d\Phi_E/dt$ を各点の量にしたもので、$\varepsilon_0\,\partial\vec E/\partial t$ を**変位電流密度**と呼びます（単位は $\mathrm{A/m^2}$）。

単位：左辺は $\mathrm{T/m}$。$\mu_0\vec J$ は $\mathrm{(T\,m/A)\times(A/m^2)}=\mathrm{T/m}$。$\mu_0\varepsilon_0=1/c^2$ [$\mathrm{s^2/m^2}$] に $\partial E/\partial t$ [$\mathrm{V/(m\,s)}$] を掛けると $\mathrm{V\,s/m^3}$ で、$\mathrm T=\mathrm{V\,s/m^2}$ なので $\mathrm{T/m}$。3つともそろっています。

## 4つの式を並べて、各点で何を言うかを読む

| 積分の形（第19回） | 微分の形（この回） | 各点で言うこと |
|---|---|---|
| $\oint_S\vec E\cdot d\vec A=Q_{\text{内}}/\varepsilon_0$ | $\nabla\cdot\vec E=\rho/\varepsilon_0$ | 電場は電荷のある所から湧き出す |
| $\oint_S\vec B\cdot d\vec A=0$ | $\nabla\cdot\vec B=0$ | 磁場はどこからも湧き出さない |
| $\oint_C\vec E\cdot d\vec l=-d\Phi_B/dt$ | $\nabla\times\vec E=-\partial\vec B/\partial t$ | 磁場が変わる所で、電場が渦を巻く |
| $\oint_C\vec B\cdot d\vec l=\mu_0I_{\text{内}}+\mu_0\varepsilon_0\,d\Phi_E/dt$ | $\nabla\times\vec B=\mu_0\vec J+\mu_0\varepsilon_0\,\partial\vec E/\partial t$ | 電流が流れる所と、電場が変わる所で、磁場が渦を巻く |

読むときに気をつけたいことを3つ挙げます。

- 微分の形は、**その点の**電荷・電流・場の変化が、**その点の**湧き出し・渦を決める、と言っている。電荷のない所でも電場はあってよい（ただし発散は $0$）。電流のない所でも磁場はあってよい（ただし、電場が変わらなければ回転は $0$）。第20回で、点電荷の電場が原点の外で発散 $0$、細い導線の磁場が導線の外で回転 $0$ だったのは、このことです
- 逆に、ある点の $\vec E$ や $\vec B$ の**値そのもの**は、その点の $\rho$ や $\vec J$ だけでは決まらない。遠くの電荷や電流が作る分もあるからで、場の値を決めるには、空間全体で4つの式を（遠くでの条件などと合わせて）解く必要がある
- 成り立つ範囲は、第19回の積分の形と同じ。**すべての電荷とすべての電流**を数えれば、真空の中でも物質の中でも成り立つ。ただし、電場と磁場をふつうの数の場として扱うこの教材のやり方は、量子の効果が大事になる場面（原子の中など）には、そのままでは使えない。加えて、微分の形は、場がなめらかな所で使う式で、場が飛ぶ所（帯電した面、点電荷）は積分の形で扱う

## 電荷の保存が、方程式から出てくる

第19回の「電荷の保存は、式の中に入っている」では、道を縮めて閉じた面にする議論で、電荷の保存を出しました。微分の形では、同じことが1行でできます。第20回の「**回転の発散は 0**」 $\nabla\cdot(\nabla\times\vec F)=0$ を使います。

アンペール・マクスウェルの法則の両辺の発散をとると、左辺は回転の発散なので $0$ です。

$$0=\mu_0\,\nabla\cdot\vec J+\mu_0\varepsilon_0\frac{\partial}{\partial t}\left(\nabla\cdot\vec E\right)$$

（なめらかな場では、場所の微分と時間の微分の順番は入れかえられます。ここは結果だけ使います。）ガウスの法則 $\nabla\cdot\vec E=\rho/\varepsilon_0$ を入れて $\mu_0$ で割ると

$$\boxed{\ \frac{\partial\rho}{\partial t}+\nabla\cdot\vec J=0\ }$$

です。これを**連続の式**といいます。$\nabla\cdot\vec J$ は「その点から電流が湧き出していく割合」なので、「電流が湧き出していく所では、その分だけ電荷密度が減る」、つまり各点での**電荷の保存**です。体積で積分して発散定理を使えば、第19回の $I_{\text{外へ}}=-dQ_{\text{内}}/dt$ に戻ります。

SymPy で、中身を決めない関数を使って確かめます。

```python
# 中身を決めない電場（場所と時刻の関数）
E_gen = [sp.Function(name)(x, y, z, t) for name in ("E_x", "E_y", "E_z")]
B_gen = [sp.Function(name)(x, y, z, t) for name in ("B_x", "B_y", "B_z")]
mu_s, eps_s = sp.symbols("mu_0 varepsilon_0", positive=True)

# アンペール・マクスウェルの法則で J を決め、ガウスの法則で ρ を決める
J_from = [(curl(B_gen)[i] - mu_s * eps_s * sp.diff(E_gen[i], t)) / mu_s for i in range(3)]
rho_from = eps_s * div(E_gen)
print("∂ρ/∂t + ∇·J =", sp.simplify(sp.diff(rho_from, t) + div(J_from)))
```

$\vec E$ と $\vec B$ をどんな形にしても、2つの式で決まる $\rho$ と $\vec J$ は、必ず連続の式を満たします。逆に言うと、電荷の保存を満たさない $\rho$ と $\vec J$ を持ってきたら、マクスウェル方程式を満たす場は存在しません。

ここで、変位電流の項 $\mu_0\varepsilon_0\,\partial\vec E/\partial t$ が効いています。この項がなかったら、発散をとると $\nabla\cdot\vec J=0$ がいつでも出てしまいます。「どこにも電荷がたまらない」ということで、コンデンサの充電のような場面と食い違います。第19回で、面の選び方による食い違いとして見たことの、各点での言い方です。

同じことをファラデーの法則にすると、$0=-\dfrac{\partial}{\partial t}(\nabla\cdot\vec B)$ です。磁場の発散は時間で変わらない、つまり、ある時刻に $\nabla\cdot\vec B=0$ なら、その後もずっと $0$ のままです。ファラデーの法則と磁場のガウスの法則は、食い違わないように組になっています。

連続の式を、動く電荷のかたまりで確かめておきます。$x$ の向きに速さ $v$ で動く電荷のかたまり $\rho=f(x-vt)$ では、電荷が速さ $v$ で運ばれるので、電流密度は $J_x=\rho v$ です（$1\ \mathrm{m^2}$ の面を1秒に通る電荷は、$v$ の長さの柱の中の電荷）。

```python
v_s = sp.symbols("v", real=True)
f = sp.Function("f")
rho_move = f(x - v_s * t)
J_move = [rho_move * v_s, 0, 0]
print("∂ρ/∂t + ∇·J =", sp.simplify(sp.diff(rho_move, t) + div(J_move)))
```

$0$ になりました。かたまりの形 $f$ によらず、連続の式を満たしています。

### やってみよう

電流密度を、うっかり $J_x=2\rho v$（電荷の速さの2倍）にすると、連続の式はどうなるでしょうか。`J_move` を直して確かめ、$0$ にならないことが「電荷がどこかで生まれたり消えたりしている」ことを意味する理由を考えましょう。

## 具体例で確かめる（1）：一様に帯電した球と、太い導線

第20回でも計算しましたが、ここでは「中と外」を並べて、4つの式に照らします。

**一様に帯電した球**（半径 $a$、電荷 $Q$、第6回）：中では $\vec E=\dfrac{Q}{4\pi\varepsilon_0}\dfrac{\vec r}{a^3}$、外では $\vec E=\dfrac{Q}{4\pi\varepsilon_0}\dfrac{\vec r}{r^3}$ です。電荷密度は、中で $\rho=Q/(\tfrac43\pi a^3)$、外で $0$ です。

**太い導線**（半径 $a$、電流 $I$ が断面に一様に $+z$ 向き、第14回）：中では $\vec B=\dfrac{\mu_0I}{2\pi a^2}(-y,\ x,\ 0)$、外では $\vec B=\dfrac{\mu_0I}{2\pi}\dfrac{(-y,\ x,\ 0)}{x^2+y^2}$ です。電流密度は、中で $\vec J=(0,\ 0,\ I/(\pi a^2))$、外で $\vec 0$ です。

```python
Q_s, a_s, I_s = sp.symbols("Q a I", positive=True)
k_s = 1 / (4 * sp.pi * eps_s)
r3 = (x**2 + y**2 + z**2) ** sp.Rational(3, 2)

E_in = [k_s * Q_s * v / a_s**3 for v in (x, y, z)]
E_out = [k_s * Q_s * v / r3 for v in (x, y, z)]
rho_in = Q_s / (sp.Rational(4, 3) * sp.pi * a_s**3)
print("球の中：∇·E − ρ/ε0 =", sp.simplify(div(E_in) - rho_in / eps_s), "、∇×E =", curl(E_in))
print("球の外：∇·E =", div(E_out), "、∇×E =", curl(E_out))

B_in = [-mu_s * I_s / (2 * sp.pi * a_s**2) * y, mu_s * I_s / (2 * sp.pi * a_s**2) * x, 0]
B_out = [-mu_s * I_s / (2 * sp.pi) * y / (x**2 + y**2), mu_s * I_s / (2 * sp.pi) * x / (x**2 + y**2), 0]
J_in = [0, 0, I_s / (sp.pi * a_s**2)]
print("導線の中：∇×B − μ0 J =", [sp.simplify(curl(B_in)[i] - mu_s * J_in[i]) for i in range(3)], "、∇·B =", div(B_in))
print("導線の外：∇×B =", curl(B_out), "、∇·B =", div(B_out))
```

どれも式のとおりです。どちらも時間で変わらない場なので、$\partial\vec B/\partial t$ と $\partial\vec E/\partial t$ の項は $0$ で、電場の回転・磁場の回転は、それぞれ $\vec0$ と $\mu_0\vec J$ になっています。球の外で電場が広がって見えても発散は $0$、導線の外で磁場が回って見えても回転は $\vec0$。湧き出しと渦は、電荷と電流のある所にだけあります。

## 具体例で確かめる（2）：変わる磁場のまわりの電場の渦

第16回で、長いソレノイド（半径 $R_s$）の中の一様な磁場 $\vec B=(0,\ 0,\ B(t))$ が変わると、まわりに誘導電場ができることを、ファラデーの法則（積分の形）で求めました。上から見て反時計回りの成分 $E_\varphi$ が、中で $-\dfrac r2\dfrac{dB}{dt}$、外で $-\dfrac{R_s^2}{2r}\dfrac{dB}{dt}$ です。反時計回りの向きの単位ベクトルは $(-y,\ x,\ 0)/r$ なので、成分で書くと

- 中：$\vec E=-\dfrac{1}{2}\dfrac{dB}{dt}\,(-y,\ x,\ 0)$
- 外：$\vec E=-\dfrac{R_s^2}{2}\dfrac{dB}{dt}\,\dfrac{(-y,\ x,\ 0)}{x^2+y^2}$

です。$B(t)$ を中身を決めない関数にして、$\nabla\times\vec E=-\partial\vec B/\partial t$ を確かめます。

```python
Bt = sp.Function("B")(t)          # ソレノイドの中の磁場（z 成分）。時刻だけの関数
R_sol_s = sp.symbols("R_s", positive=True)
dB = sp.diff(Bt, t)

E_sol_in = [-dB / 2 * (-y), -dB / 2 * x, 0]
E_sol_out = [-R_sol_s**2 * dB / 2 * (-y) / (x**2 + y**2), -R_sol_s**2 * dB / 2 * x / (x**2 + y**2), 0]
B_sol_in = [0, 0, Bt]

print("中：∇×E =", curl(E_sol_in), "、−∂B/∂t =", [-sp.diff(b, t) for b in B_sol_in])
print("外：∇×E =", curl(E_sol_out), "（外では B = 0 なので −∂B/∂t = 0）")
print("中・外の ∇·E =", div(E_sol_in), div(E_sol_out))

# 第16回の数：1 m あたり 1000 回巻き、電流を毎秒 100 A で増やす
n_sol, dIdt = 1000.0, 100.0
dBdt = mu0 * n_sol * dIdt
print(f"dB/dt = {dBdt:.4f} T/s → ソレノイドの中の電場の回転の z 成分 = {-dBdt:.4f} V/m^2")
```

ソレノイドの中では、電場の回転は $(0,\ 0,\ -dB/dt)$ で、どこでも同じです。$dB/dt\approx0.126\ \mathrm{T/s}$ なら、回転は $-0.126\ \mathrm{V/m^2}$ で、$-z$ 向きの軸のまわりの渦（上から見て時計回り）です。外では、電場は回っているのに回転は $\vec0$ です。磁場が変わっているのは中だけで、電場の渦の「源」は中にしかありません。第16回で、ソレノイドを囲む道ならどこでも一周の値が同じだったのは、そのためです。電場の発散はどこでも $0$ で、電荷のない所の電場として、ガウスの法則とも合っています。

残りの式も見ておきます。ソレノイドの中では電流がない（電流は巻き線を流れている）ので、$\nabla\times\vec B=\mu_0\varepsilon_0\,\partial\vec E/\partial t$ が成り立つはずです。一様な $\vec B$ の回転は $\vec 0$ です。いっぽう右辺は、$dB/dt$ が一定（電流を一定の割合で増やす）なら $\vec E$ が時間で変わらないので $\vec0$ で、ぴったり合います。$dB/dt$ 自体が変わると、右辺は $0$ でなくなり、中の磁場は少しだけ一様からずれます。その大きさは、第19回の「どうしてこんなに小さいのか」で見たのと同じく、係数 $\mu_0\varepsilon_0=1/c^2$ のためにとても小さく、ふつうは無視できます。

## 具体例で確かめる（3）：充電中のコンデンサの極板の間

第19回の、円い極板（半径 $R$）の平行板コンデンサを充電している場面です。極板の間では、電場は一様に $\vec E=(0,\ 0,\ E(t))$（$+z$ 向き、電流と同じ向き）で、磁場は軸のまわりを回り、大きさは $B=\dfrac{\mu_0\varepsilon_0\,r}{2}\dfrac{dE}{dt}$ でした。成分で書くと $\vec B=\dfrac{\mu_0\varepsilon_0}{2}\dfrac{dE}{dt}\,(-y,\ x,\ 0)$ です。極板の間には電流がない（$\vec J=\vec0$）ので、アンペール・マクスウェルの法則は $\nabla\times\vec B=\mu_0\varepsilon_0\,\partial\vec E/\partial t$ です。4つとも確かめます。

```python
Et = sp.Function("E")(t)          # 極板の間の電場（z 成分）。時刻だけの関数
dE = sp.diff(Et, t)
E_cap = [0, 0, Et]
B_cap = [mu_s * eps_s / 2 * dE * (-y), mu_s * eps_s / 2 * dE * x, 0]

print("ガウスの法則      ∇·E =", div(E_cap), "（極板の間に電荷はない）")
print("磁場のガウス      ∇·B =", div(B_cap))
print("アンペール・マクスウェル ∇×B − μ0ε0 ∂E/∂t =",
      [sp.simplify(curl(B_cap)[i] - mu_s * eps_s * sp.diff(E_cap[i], t)) for i in range(3)])
print("ファラデー        ∇×E + ∂B/∂t =", [sp.simplify(curl(E_cap)[i] + sp.diff(B_cap[i], t)) for i in range(3)])
```

はじめの3つは、ぴったり $0$ です。磁場の回転は $(0,\ 0,\ \mu_0\varepsilon_0\,dE/dt)$ で、極板の間に「変位電流密度 $\varepsilon_0\,dE/dt$ が一様に流れている」のと同じです。第19回で、極板の間の磁場が太い導線の中の磁場と同じ形になったのは、このためです。

4つ目のファラデーの法則は、$\dfrac{d^2E}{dt^2}$ に比例する分だけ合いません。一様な電場の回転は $\vec 0$ ですが、磁場が時間で変わる（$dE/dt$ が変わる）と、$\nabla\times\vec E=-\partial\vec B/\partial t$ は $0$ でなくなるからです。つまり、「極板の間の電場は一様」というのは近似で、本当は、変わる磁場が作る電場の渦の分だけ、一様からずれています。電流が一定（$E$ が $t$ に比例、$d^2E/dt^2=0$）なら、4つとも正確に成り立ちます。

ずれの大きさは、ファラデーの法則（積分の形）で見積もれます。$xz$ 平面（$y=0$）の中に、軸の上の点から $x=r$ の点まで、高さ $L$ の長方形の道をとります。電場はほぼ $z$ の向きで、$z$ によらないとすると、横の2辺の線積分はほぼ $0$ で、縦の2辺から、一周の値は $L\,\bigl(E_z(r)-E_z(0)\bigr)$ くらいです（回る向きによって符号が変わる）。いっぽう、長方形を貫く磁場は $B_y=\dfrac{\mu_0\varepsilon_0}{2}\dfrac{dE}{dt}\,x$ で、磁束は $L\displaystyle\int_0^r\frac{\mu_0\varepsilon_0}{2}\frac{dE}{dt}\,x\,dx=\frac{\mu_0\varepsilon_0r^2L}{4}\frac{dE}{dt}$ です。一周の値の大きさと、磁束の時間変化の大きさを等しいと置いて $L$ で割ると、軸の上と半径 $r$ の所の電場の差は

$$\bigl|E_z(r)-E_z(0)\bigr|\approx\frac{\mu_0\varepsilon_0r^2}{4}\left|\frac{d^2E}{dt^2}\right|$$

です（向きまで追うと $E_z(r)-E_z(0)=\dfrac{\mu_0\varepsilon_0r^2}{4}\dfrac{d^2E}{dt^2}$ で、充電では $d^2E/dt^2<0$ なので、ふちのほうが少し弱い）。単位は $\mathrm{(s^2/m^2)\times m^2\times V/(m\,s^2)}=\mathrm{V/m}$ で、電場の単位です。

数を入れて、ずれがどれくらいかを見ます。第19回と同じく、半径 $R=5.0\ \mathrm{cm}$、間隔 $1.0\ \mathrm{mm}$ の極板を、$10\ \mathrm V$ の電池と $1.0\ \mathrm{k\Omega}$ の抵抗で充電します（時定数 $\tau=R_{\text{抵抗}}C\approx70\ \mathrm{ns}$。$R$ は極板の半径に使うので、抵抗は $R_{\text{抵抗}}$ と書きます）。スイッチを入れた直後の電流は $I=10\ \mathrm{mA}$ です。

```python
R_p, d_p = 0.050, 1.0e-3                # 極板の半径 [m]、間隔 [m]
emf, R_res = 10.0, 1.0e3                # 電池の起電力 [V]、抵抗 [Ω]
C_p = eps0 * np.pi * R_p**2 / d_p       # 電気容量 [F]
tau = R_res * C_p                       # 時定数 [s]
I0 = emf / R_res                        # 直後の電流 [A]

dEdt0 = I0 / (eps0 * np.pi * R_p**2)    # 直後の dE/dt [V/(m s)]
print(f"C = {C_p * 1e12:.1f} pF、τ = {tau * 1e9:.1f} ns、直後の dE/dt = {dEdt0:.3e} V/(m s)")
print(f"変位電流密度 ε0 dE/dt = {eps0 * dEdt0:.3f} A/m^2（= I/(πR^2) = {I0 / (np.pi * R_p**2):.3f} A/m^2）")
print(f"磁場の回転 μ0ε0 dE/dt = {mu0 * eps0 * dEdt0:.3e} T/m、極板のふちの磁場 = {mu0 * eps0 * R_p / 2 * dEdt0 * 1e6:.4f} μT")

# 充電では E(t) = (emf/d)(1 − e^{−t/τ}) なので d²E/dt² = −(1/τ) dE/dt。
# 上で見積もったとおり、軸の上と半径 r の所の電場の差は (μ0ε0 r^2/4)|d²E/dt²|
# 直後は電場が 0 なので、t = τ のときで比べる
E_t1 = emf / d_p * (1 - np.exp(-1))
corr_t1 = mu0 * eps0 * R_p**2 / 4 * (dEdt0 * np.exp(-1)) / tau
print(f"t = τ での電場 {E_t1:.0f} V/m、軸の上とふちの電場の差 {corr_t1:.2e} V/m、比 {corr_t1 / E_t1:.1e}")
print(f"（目安 R^2/(c τ)^2 = {R_p**2 / (c * tau)**2:.1e}）")
```

極板の間の変位電流密度は約 $1.3\ \mathrm{A/m^2}$ で、銅線の中の電流密度（さきほどの例で約 $3\times10^6\ \mathrm{A/m^2}$）よりずっと小さく、磁場の回転も約 $1.6\times10^{-6}\ \mathrm{T/m}$ です。同じ電流 $10\ \mathrm{mA}$ が、太さ $10\ \mathrm{cm}$ の柱に広がって流れているようなものだからです。

「電場は一様」という近似のずれ（軸の上とふちの電場の差）は、$t=\tau$ のとき、電場の約 $8\times10^{-7}$ 倍です。第19回の「数を入れる」で述べた「比の2乗くらい」の目安 $R^2/(c\tau)^2\approx6\times10^{-6}$ に、$1$ より小さい係数（式の $1/4$ など）が掛かった大きさです。ふつうの回路では、まったく気にしなくてよい大きさです。

### やってみよう

抵抗を $1.0\ \Omega$ にして（時定数が約 $70\ \mathrm{ps}$ になる）、上のセルを実行し直しましょう。ずれの比はどれくらいになるでしょうか。比が $1$ に近くなる（電場の変わる時間のあいだに、光が極板の大きさくらいしか進めない）と、「極板の間の電場は一様」という見方は成り立たなくなります。そのときは、場が電磁波として伝わることを考える必要があり、第22回「電磁波が生まれる：方程式から波動方程式を出す」以降の話になります。

## 数値で確かめる：格子の上で差分を取る

ここまでは、式が分かっている場を SymPy で微分しました。数値の計算では、場は格子の点の上の数の表として与えられ、偏微分は第20回の**中心差分**で近似します。ここでは NumPy の `np.gradient`（配列の各点で、となりの点との差から微分を近似する関数。内側の点では中心差分を使う）を使って、3次元の格子の上で発散と回転を計算する関数を作ります。

```python
def grid_div(Fx, Fy, Fz, h):
    """3次元の格子（配列の添字の順が x, y, z、刻み h）の上のベクトル場の発散（差分で近似）"""
    return (np.gradient(Fx, h, axis=0) + np.gradient(Fy, h, axis=1) + np.gradient(Fz, h, axis=2))


def grid_curl(Fx, Fy, Fz, h):
    """3次元の格子の上のベクトル場の回転（差分で近似）。3つの成分の配列を返す"""
    d = lambda F, ax: np.gradient(F, h, axis=ax)
    return (d(Fz, 1) - d(Fy, 2), d(Fx, 2) - d(Fz, 0), d(Fy, 0) - d(Fx, 1))
```

### 一様に帯電した球：差分の発散から電荷を見つける

$1\ \mathrm{nC}$ を半径 $3\ \mathrm{cm}$ の球に一様に広げたときの電場を、$-6\ \mathrm{cm}$ から $6\ \mathrm{cm}$ の立方体の格子の上で作り、差分で $\varepsilon_0\nabla\cdot\vec E$ を計算します。これが電荷密度 $\rho$ に一致するか、そして全部足すと $1\ \mathrm{nC}$ に戻るかを見ます。

```python
def ball_field(X, Y, Z, Q, a, center=(0.0, 0.0, 0.0)):
    """中心 center、半径 a の球に電荷 Q が一様に広がっているときの電場 [V/m]"""
    dx, dy, dz = X - center[0], Y - center[1], Z - center[2]
    r = np.sqrt(dx**2 + dy**2 + dz**2)
    k = 1 / (4 * np.pi * eps0)
    factor = np.where(r < a, k * Q / a**3, k * Q / np.maximum(r, 1e-12)**3)
    return factor * dx, factor * dy, factor * dz


Q_ball, a_ball = 1.0e-9, 0.03
h = 1.0e-3                                          # 格子の刻み 1 mm
g1 = np.arange(-0.06, 0.06 + h / 2, h)
X, Y, Z = np.meshgrid(g1, g1, g1, indexing="ij")    # 添字の順を x, y, z にする
Ex, Ey, Ez = ball_field(X, Y, Z, Q_ball, a_ball)
rho_num = eps0 * grid_div(Ex, Ey, Ez, h)            # ガウスの法則（微分の形）から電荷密度を求める
rho_exact = Q_ball / (4 / 3 * np.pi * a_ball**3)
R_grid = np.sqrt(X**2 + Y**2 + Z**2)

print(f"格子 {len(g1)}^3 点、式の電荷密度 ρ = {rho_exact:.4e} C/m^3")
print(f"球の中（r < 2.5 cm）の差分の ρ：平均 {rho_num[R_grid < 0.025].mean():.4e}、ばらつきの最大 {np.abs(rho_num[R_grid < 0.025] - rho_exact).max():.1e}")
print(f"球の外（r > 3.5 cm）の差分の ρ の絶対値の最大：{np.abs(rho_num[R_grid > 0.035]).max():.2e} C/m^3")
print(f"ρ を格子全体で足した電荷 Σρ h^3 = {rho_num.sum() * h**3 * 1e9:.4f} nC")

mid = len(g1) // 2
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
cf = axes[0].pcolormesh(g1 * 100, g1 * 100, rho_num[:, :, mid].T * 1e6, shading="auto", cmap="Reds")
fig.colorbar(cf, ax=axes[0], label="ε0 ∇·E [μC/m³]")
axes[0].set_xlabel("x [cm]")
axes[0].set_ylabel("y [cm]")
axes[0].set_aspect("equal")
axes[0].set_title("差分で求めた ε0 ∇·E（z = 0 の断面）")
axes[1].plot(g1 * 100, rho_num[:, mid, mid] * 1e6, ".", label="差分の ε0 ∇·E")
axes[1].plot(g1 * 100, np.where(np.abs(g1) < a_ball, rho_exact, 0) * 1e6, "-", label="式の ρ")
axes[1].set_xlabel("x [cm]（y = z = 0 の線の上）")
axes[1].set_ylabel("電荷密度 [μC/m³]")
axes[1].legend()
axes[1].set_title("x 軸に沿って比べる")
plt.tight_layout()
plt.show()
```

球の中では、差分で求めた $\varepsilon_0\nabla\cdot\vec E$ が式の $\rho\approx8.8\times10^{-6}\ \mathrm{C/m^3}$ にほぼぴったり合い（中の電場は $x,y,z$ の1次式なので、中心差分で誤差が出ない）、外ではほぼ $0$ です。ずれが出るのは、球の表面（電荷密度が $\rho$ から $0$ へ飛ぶ所）をまたぐ点だけです（第20回の例題4で、導線の表面で回転がずれたのと同じ）。それでも、全部足した電荷は $1\ \mathrm{nC}$ にほぼ戻ります。電場の表から、どこにどれだけ電荷があるかが分かる、ということです。

### 電磁波の形の場：電場と磁場が互いに渦を作る

時間で変わる場で、ファラデーの法則とアンペール・マクスウェルの法則を確かめます。電荷も電流もない空間に、次の場があるとします（周波数 $1\ \mathrm{GHz}$、電場の振幅 $E_0=1\ \mathrm{V/m}$ の目安）。

$$\vec E=\bigl(E_0\cos(kz-\omega t),\ 0,\ 0\bigr),\qquad \vec B=\left(0,\ \frac{E_0}{c}\cos(kz-\omega t),\ 0\right)$$

$z$ の向きに進む電磁波の形で、くわしくは第22回で、マクスウェル方程式から導きます。ここでは、この場が4つの式を満たすかを、格子の上の差分で確かめるだけです。時間の偏微分も、時刻 $t\pm\Delta t$ の場の差で近似します。進む速さ $\omega/k$ を、光の速さ $c$ にした場合と、わざと $0.8c$ にした場合を比べます。

```python
def wave_residuals(speed, h, f=1.0e9, E0=1.0, t0=0.3e-9, dt=1.0e-13):
    """平面波の形の場を格子の上で作り、差分で、ファラデーの法則とアンペール・マクスウェルの法則の
    両辺の差（の最大値）を、それぞれの式の大きさ（k E0 と k E0 / c）で割った値で返す"""
    omega = 2 * np.pi * f
    kw = omega / speed                                   # 波の速さ = ω/k
    gz = np.arange(0.0, 0.6, h)
    gxy = np.array([-h, 0.0, h])                         # x, y の向きは 3 点だけ（場は x, y によらない）
    X, Y, Z = np.meshgrid(gxy, gxy, gz, indexing="ij")

    def fields(tt):
        ph = np.cos(kw * Z - omega * tt)
        zero = np.zeros_like(Z)
        return (E0 * ph, zero, zero), (zero, E0 / c * ph, zero)

    (E, B) = fields(t0)
    (Ep, Bp), (Em, Bm) = fields(t0 + dt), fields(t0 - dt)
    dBdt_ = [(bp - bm) / (2 * dt) for bp, bm in zip(Bp, Bm)]
    dEdt_ = [(ep - em) / (2 * dt) for ep, em in zip(Ep, Em)]
    curlE, curlB = grid_curl(*E, h), grid_curl(*B, h)
    inner = (1, 1, slice(2, -2))                         # x = y = 0 の線の上の、端を除いた点
    far = max(np.abs(curlE[i] + dBdt_[i])[inner].max() for i in range(3)) / (kw * E0)
    amp = max(np.abs(curlB[i] - mu0 * eps0 * dEdt_[i])[inner].max() for i in range(3)) / (kw * E0 / c)
    divs = np.abs(grid_div(*E, h)[inner]).max() + np.abs(grid_div(*B, h)[inner]).max()
    return far, amp, divs


print(f"波長 c/f = {c / 1e9 * 100:.1f} cm")
for speed, name in [(c, "速さ c"), (0.8 * c, "速さ 0.8c")]:
    far, amp, divs = wave_residuals(speed, h=1.0e-3)
    print(f"{name}：ファラデーのずれ {far:.1e}、アンペール・マクスウェルのずれ {amp:.1e}、発散 {divs:.1e}")

hs = [8e-3, 4e-3, 2e-3, 1e-3, 5e-4]
errs = [wave_residuals(c, hh)[0] for hh in hs]
plt.figure(figsize=(5.5, 4))
plt.loglog(np.array(hs) * 1e3, errs, "o-", label="ファラデーの法則のずれ（速さ c）")
plt.loglog(np.array(hs) * 1e3, errs[0] * (np.array(hs) / hs[0]) ** 2, "k--", label="h² に比例する線")
plt.xlabel("格子の刻み h [mm]")
plt.ylabel("ずれ ÷ 式の大きさ（単位なし）")
plt.legend()
plt.title("刻みを半分にすると、ずれは約 1/4")
plt.show()
```

速さを $c$ にした場では、刻み $1\ \mathrm{mm}$ のとき、2つの式のずれは式の大きさの約 $7\times10^{-5}$ 倍で、刻み $h$ を半分にすると約 $1/4$ になります。差分の近似のずれ（$h^2$ に比例）だけで、場そのものは式を満たしている、ということです。速さを $0.8c$ にすると、ずれは $0.2$ ほど（式の大きさの約2割）で、刻みを細かくしても消えません。こちらは本当に式を満たしていません。

電場と磁場の比を $E/B=c$ にしたまま速さだけ変えると、ファラデーの法則とアンペール・マクスウェルの法則を同時には満たせない。電荷も電流もない空間で、場が自分だけで変わり続けられるのは、決まった速さ $c$ で進むときだけ、ということが見えてきました。なぜそうなるかを方程式から示すのが、第22回です。

### やってみよう

`wave_residuals` の `speed` を `1.2 * c` にすると、ずれはどうなるでしょうか。また、速さは $c$ のまま、`fields` の中の磁場を `E0 / c * ph` から `2 * E0 / c * ph` に変えると（磁場を2倍にすると）、どちらの式がどれだけずれるでしょうか。

## 真空の中の式：電場と磁場の形がそろう

電荷も電流もない所（$\rho=0$、$\vec J=\vec0$）では、4つの式は

$$\nabla\cdot\vec E=0,\qquad \nabla\cdot\vec B=0,\qquad \nabla\times\vec E=-\frac{\partial\vec B}{\partial t},\qquad \nabla\times\vec B=\frac{1}{c^2}\frac{\partial\vec E}{\partial t}$$

です（$\mu_0\varepsilon_0=1/c^2$）。電場と磁場が、ほとんど同じ形の式に従っています。

- どちらも湧き出しがない
- 一方が時間で変わると、もう一方が渦を巻く

違いは、係数 $1/c^2$（単位の取り方からくる）と、ファラデーの法則のマイナスの符号です。係数は、$\vec E$ と $c\vec B$（どちらも単位は $\mathrm{V/m}$）で書けばそろいます。そのうえで、$\vec E$ を $c\vec B$ に、$c\vec B$ を $-\vec E$ に置きかえても、4つの式はそのまま成り立ちます（マイナスの符号は、この置きかえの中のマイナスで吸収されます）。電場と磁場は、真空の中では、役割を入れかえられるほど対等です。

電荷や電流がある式では、この対称さは崩れます。電場には湧き出し口（電荷）と、それが流れる電流があるのに、磁場の側にはそれにあたるもの（磁荷と、磁荷の流れ）がないからです。磁気単極子が見つかれば式の形がそろう、ということは第19回の問4で考えましたが、今のところ見つかっていません。

真空の中の式で、「一方が変わるともう一方が渦を巻く」が次々につながると、場が空間を伝わっていきます。前の節の数値で、それが速さ $c$ のときだけうまくいくことを見ました。第22回では、ファラデーの法則の両辺の回転をとり、アンペール・マクスウェルの法則を入れて、$\vec E$ だけの式（波動方程式）を出し、波の速さが $1/\sqrt{\mu_0\varepsilon_0}$ になることを確かめます。

```python
print(f"1/√(μ0 ε0) = {1 / np.sqrt(mu0 * eps0):.6e} m/s、光の速さ c = {c:.6e} m/s")
```

## 物質の中の式について（名前だけ）

第19回で述べたとおり、この回の4つの式は、物質の中でも、すべての電荷と電流（誘電体の中で分極によってずれた電荷や、磁石の中の原子の小さな電流も含めて）を数えれば成り立ちます。ただ、それを全部数えるのは大変なので、物質の中では、そうした分を物質の性質にまとめ、**電束密度** $\vec D$ と**磁場の強さ** $\vec H$ という2つの量を使って書き直した形がよく使われます。この形では、右辺には、分極や原子の小さな電流によるもの以外の電荷と電流（極板にためた電荷や、導線を流れる電流など。**自由電荷**・**自由電流**と呼びます）だけを書きます。この教材では、その形は扱いません。

## 実例：晴れた日の空にある電荷を、電場の変わり方から見つける

晴れた日でも、地面の近くの空気の中には、**下向き**の電場があります。大きさは場所や天気でかなり変わりますが、平らな開けた場所で $100\ \mathrm{V/m}$ 程度（よく使われる目安）です。地面（導体とみなせる）の表面に負の電荷があり、空の側に正の電荷がある、という向きです。

この電場は、高く上がるほど弱くなることが知られています。ガウスの法則の微分の形 $\nabla\cdot\vec E=\rho/\varepsilon_0$ を使うと、電場が高さとともにどう変わるかから、空気の中の電荷密度が分かります。電場が下向きで高さ $z$ だけで決まる（$\vec E=(0,\ 0,\ E_z(z))$、$E_z<0$）なら、発散は $dE_z/dz$ だけなので

$$\rho=\varepsilon_0\frac{dE_z}{dz}$$

です。下向きの電場が上へ行くほど弱まるなら、$E_z$（負の値）は上へ行くほど $0$ に近づくので $dE_z/dz>0$、つまり空気の中には**正の電荷**が広がっていることになります。

ここでは、電場の大きさが $E(z)=E_0\,e^{-z/H}$ で弱まる単純なモデルを使います。$E_0=100\ \mathrm{V/m}$、弱まる高さの目安を $H=3\ \mathrm{km}$ とします（どちらもモデルの目安の値で、実際は天気や場所で大きく変わります）。このモデルの値を、高さ $100\ \mathrm m$ ごとの「測った値の表」とみなして、差分で $\rho$ を求めます。

```python
E0_air, H_air = 100.0, 3.0e3                      # 地面の電場の大きさ [V/m]、弱まる高さ [m]（目安）
z_tab = np.arange(0.0, 10.0e3 + 1, 100.0)         # 高さ 0〜10 km、100 m ごと
Ez_tab = -E0_air * np.exp(-z_tab / H_air)         # 下向きなので負 [V/m]

rho_air = eps0 * np.gradient(Ez_tab, z_tab)       # ρ = ε0 dEz/dz [C/m^3]
print(f"地面のすぐ上の電荷密度：差分 {rho_air[0]:.2e} C/m^3、式 ε0 E0/H = {eps0 * E0_air / H_air:.2e} C/m^3")
print(f"→ 1 cm^3 あたり、電気素量 {rho_air[0] / e_charge * 1e-6:.1f} 個ぶんの正の電荷")

# 地面の表面の電荷（導体の表面：σ = ε0 × 表面の外向きの電場。外向き = 上向き）
sigma_ground = eps0 * Ez_tab[0]
column = trapezoid(rho_air, z_tab)               # 台形の和で、高さについて積分
print(f"地面の表面の電荷 σ = {sigma_ground:.2e} C/m^2、地面 1 m^2 の上の空気の柱（10 km まで）の電荷 = {column:.2e} C")

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].plot(-Ez_tab, z_tab / 1e3)
axes[0].set_xlabel("下向きの電場の大きさ [V/m]")
axes[0].set_ylabel("高さ [km]")
axes[0].set_title("晴れた日の電場（モデル）")
axes[1].plot(rho_air / e_charge * 1e-6, z_tab / 1e3, color="tab:red")
axes[1].set_xlabel("正の電荷密度 [1 cm³ あたり電気素量の個数]")
axes[1].set_ylabel("高さ [km]")
axes[1].set_title("ガウスの法則（微分の形）から求めた電荷")
plt.tight_layout()
plt.show()
```

地面のすぐ上の空気には、$1\ \mathrm{cm^3}$ あたり電気素量で約 $2$ 個ぶんの正の電荷が余っている、という結果になりました。空気 $1\ \mathrm{cm^3}$ には分子が約 $2.5\times10^{19}$ 個あるので、ほんのわずかな偏りです。それでも $100\ \mathrm{V/m}$ の電場を作れます。

地面の表面の電荷は $\sigma\approx-8.9\times10^{-10}\ \mathrm{C/m^2}$（第8回「導体とコンデンサ、電場にたまるエネルギー」の、導体の表面の電場 $\sigma/\varepsilon_0$ から）で、地面 $1\ \mathrm{m^2}$ の上の空気の柱にある正の電荷の合計とほぼ打ち消し合っています（高さ $10\ \mathrm{km}$ より上にも少し残っています）。積分の形のガウスの法則で言えば、地面の下から上空までを囲む箱の中の電荷がほぼ $0$ なので、上空では電場がほぼ $0$ になる、ということです。

このように、場を測って発散を取れば、その場所の電荷が分かります。実際の大気の観測でも、電場の高さによる変わり方から、空気中の電荷を見積もることが行われています。なお、この電場と電荷がなぜ保たれているのか（世界中の雷雲が地面と上空の間に電荷を運び続けている、と考えられています）は、この回では立ち入りません。

## 例題

### 例題1

「具体例で確かめる（2）」のソレノイドで、巻き数を $1\ \mathrm{m}$ あたり $2000$ 回、電流の増える速さを毎秒 $50\ \mathrm A$ に変えると、中の電場の回転の $z$ 成分は何 $\mathrm{V/m^2}$ になるでしょうか。コードの `n_sol` と `dIdt` を変えて求めてください。また、半径 $1.0\ \mathrm{cm}$ の円（中心は軸）を一周する電場の線積分を、「回転 × 円の面積」（ストークスの定理）から求めましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。ストークスの定理で、回転が面の上で一定のとき、面積分はどう簡単になりますか」

### 例題2

ある場所の磁場が、時間で変わらず、$\vec B=\dfrac{B_0}{L}(0,\ 0,\ x)$（$B_0=1.0\ \mathrm{mT}$、$L=1.0\ \mathrm{cm}$）だとします。（1）この磁場が磁場のガウスの法則を満たすかを `div` で確かめてください。（2）この磁場を作るには、その場所にどんな電流密度 $\vec J$（向きと大きさ [$\mathrm{A/m^2}$]）が必要かを、アンペール・マクスウェルの法則から求めてください（電場は時間で変わらないとします）。（3）$\vec B=\dfrac{B_0}{L}(x,\ 0,\ 0)$ という磁場は、ありうるでしょうか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。電場が時間で変わらないとき、∇×B = μ0 J から J を求めるには、何を計算して何で割ればよいですか」

### 例題3

電荷密度 $\rho(x,t)=\rho_0\exp\!\left(-\dfrac{(x-vt)^2}{w^2}\right)$（$x$ の向きに速さ $v$ で動く、幅 $w$ のかたまり）と、電流密度 $\vec J=(\rho v,\ 0,\ 0)$ が、連続の式を満たすことを SymPy で確かめてください。次に、かたまりが動きながら広がる場合として、$\rho=\dfrac{\rho_0 w}{s(t)}\exp\!\left(-\dfrac{(x-vt)^2}{s(t)^2}\right)$、$s(t)=w+ut$（$u>0$ は広がる速さ）を考えます。電流密度を $\vec J=(\rho v,\ 0,\ 0)$ のままにすると連続の式を満たさないことを確かめ、どんな $J_x$ にすれば満たすかを考えましょう（ヒント：かたまりの中心からの距離に比例して、外向きの速さが加わる）。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。広がっていくかたまりで、中心から距離 ξ の所の電荷が動く速さは、v に何を足したものと考えればよいですか」

### 例題4

$x=-5\ \mathrm{cm}$ を中心に半径 $3\ \mathrm{cm}$ の球に $+1.0\ \mathrm{nC}$、$x=+5\ \mathrm{cm}$ を中心に半径 $2\ \mathrm{cm}$ の球に $-0.5\ \mathrm{nC}$ が、それぞれ一様に広がっています。2つの電場を足した電場を、$-10\ \mathrm{cm}\le x\le10\ \mathrm{cm}$、$-6\ \mathrm{cm}\le y,z\le6\ \mathrm{cm}$ の格子（刻み $2\ \mathrm{mm}$）の上で作り（`ball_field` を2回使って足す）、$\varepsilon_0\nabla\cdot\vec E$ を `grid_div` で求めてください。それを $x<0$ と $x>0$ の部分に分けて足し、それぞれの球の電荷が取り出せるかを確かめましょう。$z=0$ の断面の図も描いてみましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。NumPy で、配列 rho のうち X < 0 の点だけを足すには、どう書けばよいですか」

## この回のポイント

- 積分の形の4つの式に、ガウスの発散定理とストークスの定理を使い、「どんな立体・どんな面でも成り立つから、小さな立体・小さな円板を選べば中身が各点で $0$」という論法で、微分の形 $\nabla\cdot\vec E=\rho/\varepsilon_0$、$\nabla\cdot\vec B=0$、$\nabla\times\vec E=-\partial\vec B/\partial t$、$\nabla\times\vec B=\mu_0\vec J+\mu_0\varepsilon_0\,\partial\vec E/\partial t$ が出る（場がなめらかな所で。面は動かない）
- 各点で、電場は電荷から湧き出し、磁場はどこからも湧き出さず、変わる磁場のまわりに電場が、電流と変わる電場のまわりに磁場が渦を巻く。回転の発散が $0$ なので、変位電流の項があるおかげで、連続の式 $\partial\rho/\partial t+\nabla\cdot\vec J=0$（電荷の保存）が方程式から出る
- 球・導線・ソレノイド・コンデンサの場で、SymPy と格子の上の差分で式を確かめた。真空の中では電場と磁場の式がほぼ同じ形になり、互いに渦を作り合う場は速さ $c$ で進むときだけ式を満たす（第22回で導く）

## 解答

### 例題1の解答

```python
n_sol1, dIdt1 = 2000.0, 50.0
dBdt1 = mu0 * n_sol1 * dIdt1
curl_z1 = -dBdt1
r1 = 0.010
print(f"dB/dt = {dBdt1:.4f} T/s、電場の回転の z 成分 = {curl_z1:.4f} V/m^2")
print(f"半径 1 cm の円の一周 = 回転 × 面積 = {curl_z1 * np.pi * r1**2 * 1e6:.2f} μV")
print(f"（第16回の式で：E_φ × 2πr = {-r1 / 2 * dBdt1 * 2 * np.pi * r1 * 1e6:.2f} μV）")
```

$dB/dt=\mu_0n\,dI/dt\approx0.126\ \mathrm{T/s}$（巻き数が2倍、電流の増える速さが半分なので、本文と同じ）で、回転の $z$ 成分は約 $-0.126\ \mathrm{V/m^2}$ です。回転は円の中で一定なので、一周の線積分は「回転 × 面積」$\approx-0.126\times\pi\times(0.010)^2\approx-39.5\ \mu\mathrm V$ で、第16回の $E_\varphi\times2\pi r$ と同じ値です。マイナスは、上から見て時計回りに回ることを表します。

### 例題2の解答

```python
B0, L = 1.0e-3, 1.0e-2
B_ex2 = [0, 0, B0 / L * x]
print("(1) ∇·B =", div(B_ex2))
J_ex2 = [cmp / mu0 for cmp in curl(B_ex2)]
print("(2) J = ∇×B / μ0 =", [float(j) for j in J_ex2], "A/m^2")
print("(3) B = (B0/L)(x, 0, 0) の ∇·B =", div([B0 / L * x, 0, 0]), "T/m")
```

（1）$\nabla\cdot\vec B=0$ で、満たしています（$B_z$ は $x$ だけの関数なので、$\partial B_z/\partial z=0$）。（2）$\nabla\times\vec B=(0,\ -B_0/L,\ 0)$ なので、$\vec J=\left(0,\ -\dfrac{B_0}{\mu_0L},\ 0\right)$、大きさ約 $8.0\times10^{4}\ \mathrm{A/m^2}$ で、$-y$ の向きです。$x$ が増えるほど $+z$ 向きの磁場が強くなる、という磁場の変わり方を作るには、$-y$ 向きの電流が広がって流れている必要があります（$1\ \mathrm{cm}$ の間に $1\ \mathrm{mT}$ 変わる磁場は、$1\ \mathrm{mm^2}$ あたり約 $0.08\ \mathrm A$ の電流で作れる）。（3）発散が $B_0/L=0.1\ \mathrm{T/m}$ で $0$ でないので、磁場のガウスの法則に反し、ありえません。どんな電流を用意しても、この形の磁場は作れません。

### 例題3の解答

```python
rho0, w, u = sp.symbols("rho_0 w u", positive=True)
v_s = sp.symbols("v", real=True)

rho1 = rho0 * sp.exp(-(x - v_s * t)**2 / w**2)
print("動くだけ：∂ρ/∂t + ∇·J =", sp.simplify(sp.diff(rho1, t) + div([rho1 * v_s, 0, 0])))

s = w + u * t
rho2 = rho0 * w / s * sp.exp(-(x - v_s * t)**2 / s**2)
print("広がる、J = ρv のまま：", sp.simplify(sp.diff(rho2, t) + div([rho2 * v_s, 0, 0])))

vel = v_s + u * (x - v_s * t) / s        # 中心からの距離に比例する外向きの速さを足す
print("広がる、J = ρ (v + u ξ/s)：", sp.simplify(sp.diff(rho2, t) + div([rho2 * vel, 0, 0])))
```

動くだけのかたまりでは $0$ で、連続の式を満たします。広がるかたまりで $J_x=\rho v$ のままだと $0$ になりません。かたまりが広がるには、電荷が中心から外へ動かないといけないのに、その動きが電流に入っていないからです。中心からの距離を $\xi=x-vt$ として、速さを $v+u\,\xi/s(t)$（中心ではかたまりと同じ速さ、外ほど速く外へ）にした $J_x=\rho\,(v+u\,\xi/s)$ なら、$0$ になります。（$\rho$ に $w/s$ を掛けてあるのは、広がっても電荷の合計が変わらないようにするためです。この係数がないと、どんな $J$ を選んでも、電荷の合計が増えるので満たせません。）

### 例題4の解答

```python
h4 = 2.0e-3
gx4 = np.arange(-0.10, 0.10 + h4 / 2, h4)
gyz4 = np.arange(-0.06, 0.06 + h4 / 2, h4)
X4, Y4, Z4 = np.meshgrid(gx4, gyz4, gyz4, indexing="ij")
E1 = ball_field(X4, Y4, Z4, 1.0e-9, 0.03, center=(-0.05, 0.0, 0.0))
E2 = ball_field(X4, Y4, Z4, -0.5e-9, 0.02, center=(0.05, 0.0, 0.0))
Ex4, Ey4, Ez4 = (E1[i] + E2[i] for i in range(3))
rho4 = eps0 * grid_div(Ex4, Ey4, Ez4, h4)

print(f"x < 0 の部分の電荷：{rho4[X4 < 0].sum() * h4**3 * 1e9:+.3f} nC")
print(f"x > 0 の部分の電荷：{rho4[X4 > 0].sum() * h4**3 * 1e9:+.3f} nC")

m4 = np.abs(rho4).max() * 1e6
fig, ax = plt.subplots(figsize=(7, 4.2))
cf = ax.pcolormesh(gx4 * 100, gyz4 * 100, rho4[:, :, len(gyz4) // 2].T * 1e6, shading="auto", cmap="RdBu_r", vmin=-m4, vmax=m4)
fig.colorbar(cf, ax=ax, label="ε0 ∇·E [μC/m³]（赤：正、青：負）")
ax.set_xlabel("x [cm]")
ax.set_ylabel("y [cm]")
ax.set_aspect("equal")
ax.set_title("2つの球の電場の発散から求めた電荷（z = 0 の断面）")
plt.show()
```

$x<0$ の部分を足すと約 $+1.0\ \mathrm{nC}$、$x>0$ の部分を足すと約 $-0.5\ \mathrm{nC}$ で、それぞれの球の電荷が、表示した桁まで取り出せます（球の表面をまたぐ点では $\rho$ がずれますが、足し合わせるとほとんど打ち消し合います）。図では、左の球の中が一様に赤（正）、右の球の中が一様に青（負）で、球の外は $0$ です。左の球の中の $\rho$ は約 $8.8\ \mu\mathrm{C/m^3}$、右の球の中は $-0.5\ \mathrm{nC}/(\tfrac43\pi(0.02)^3)\approx-14.9\ \mu\mathrm{C/m^3}$ です。2つの電場を足しても、電荷のある所だけに発散が出ることは変わりません。発散は足し算と相性がよい（2つの場の和の発散は、それぞれの発散の和）ので、電場の重ね合わせ（第3回「電場：電荷のまわりの空間に力の場がある」）とガウスの法則（微分の形）は、うまくかみ合っています。

次の回：第22回「電磁波が生まれる：方程式から波動方程式を出す」
