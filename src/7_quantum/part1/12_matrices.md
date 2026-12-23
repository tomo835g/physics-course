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

# 教材7「量子力学」第1部 第12回　数学：行列と固有値を急ぎ足で

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/7_quantum/part1/12_matrices.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

**この回でできるようになること**

- 複素数のベクトルの内積（片方の複素共役をとる）、行列とベクトル・行列と行列の掛け算を、手と NumPy で計算する（掛ける順番で結果が変わることと交換子も）
- 2×2 の行列の固有値と固有ベクトルを手で求め、エルミート行列では固有値が実数・固有ベクトルが直交することを、短い証明と NumPy で確かめる。固有ベクトルで展開し、行列を対角化する
- 関数を「点の並び（ベクトル）」と見て、積分を和に、演算子を行列に置きかえる見方を身につけ、2つの井戸がつながるとエネルギーが2つに分かれることを 2×2 の行列で説明する

**先に済ませておく回**：第8回「シュレーディンガー方程式をコンピュータで解く」（差分法の行列と `eigh`）、第11回「測れる量と演算子、期待値」（エルミートと固有関数）。第6回「箱に閉じこめた粒子」の展開係数 $c_n$ と、第9回「壁をすり抜ける（トンネル効果）」も使います。行列と固有値をもっとゆっくり学ぶなら、教材1 第22回「行列と連立一次方程式」と教材1 第23回「固有値と固有ベクトル（向きを変えないベクトル）」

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
from scipy.linalg import eigh, eigh_tridiagonal   # エルミート行列（三重対角行列）の固有値と固有ベクトルを求める関数

# 物理定数は scipy.constants の値（CODATA という国際的にまとめられた値）を使う
hbar = const.hbar    # ディラック定数 ħ [J·s]
h = const.h          # プランク定数 h [J·s]
e = const.e          # 電気素量 [C]（1 eV = e ジュール）
m_e = const.m_e      # 電子の質量 [kg]
k_B = const.k        # ボルツマン定数 [J/K]
nm, fs = 1e-9, 1e-15 # 1 nm [m]、1 fs（フェムト秒）[s]

# 第8回と同じく、長さは nm、エネルギーは eV、時間は fs で測る
C_e = hbar**2 / (2 * m_e) / e / nm**2   # ħ²/(2m_e) [eV·nm²]
hbar_eVfs = hbar / e / fs               # ħ [eV·fs]
print(f"ħ²/(2m_e) = {C_e:.6f} eV·nm²、ħ = {hbar_eVfs:.6f} eV·fs")
np.set_printoptions(precision=4, suppress=True)   # 行列を見やすく表示する
```

## この回の問い：第8回の `eigh` は、何をしていたのか

第8回「シュレーディンガー方程式をコンピュータで解く」では、場所を $N$ 個の点に区切ると、シュレーディンガー方程式が

$$
H\boldsymbol{\varphi} = E\,\boldsymbol{\varphi}
$$

という行列の式になり、SciPy の `eigh` に $H$ を渡すだけで、エネルギー（固有値）と波動関数（固有ベクトル）がまとめて出てきました。第11回「測れる量と演算子、期待値」では、測れる量の演算子は **エルミート** で、「固有値は実数」「違う固有値の固有関数は直交する」「どんな状態も固有関数の重ね合わせで書ける」という性質を、結果だけ使いました。

この回では、その裏にある数学（線形代数と呼ばれる分野の入り口）を急ぎ足で見ます。量子力学で使うのは、次の考え方です。

- ベクトルと内積（複素数のときは片方の複素共役をとる）
- 行列とベクトル、行列と行列の掛け算（順番で結果が変わる）
- 固有値と固有ベクトル（2×2 を手で、大きな行列は NumPy で）
- エルミート行列の固有値は実数、固有ベクトルは直交する（短い証明つき）
- 固有ベクトルで展開する・対角化する
- 関数を点の並び（ベクトル）と見ると、積分は和に、演算子は行列になる

最後に、物理の例として「2つの井戸がつながった系」を 2×2 の行列で扱います。次の第13回「状態をベクトルで表す（重ね合わせと測定）」では、ここで用意した道具で、量子力学の状態と測定を言い直します。

## ベクトルと内積

**ベクトル** は、ここでは「数を順に並べたもの」です。平面の矢印 $(3, 4)$ は2つの数の並び、第8回の波動関数は $N$ 個の数の並び $(\varphi_1, \dots, \varphi_N)$ でした。並べる数は、量子力学では複素数になることもあります。NumPy では配列（`np.array`）で表します。

2つのベクトル $\boldsymbol a = (a_1, \dots, a_N)$、$\boldsymbol b = (b_1, \dots, b_N)$ の成分が実数のとき、**内積** は「同じ番号どうしを掛けて足したもの」

$$
\boldsymbol a\cdot\boldsymbol b = \sum_{j=1}^N a_j\,b_j
$$

です。平面や空間の矢印では、$\boldsymbol a\cdot\boldsymbol b = |\boldsymbol a||\boldsymbol b|\cos\theta$（$\theta$ は2本の間の角度）になります。自分自身との内積は長さの2乗 $|\boldsymbol a|^2 = \sum a_j^2$ で、内積が 0 なら2本は直角に交わります（**直交**）。

### 複素数のときは、片方の複素共役をとる

成分が複素数のとき、同じ式で長さの2乗を作るとおかしなことが起きます。$\boldsymbol a = (1, i)$ なら $\sum a_j^2 = 1 + i^2 = 0$ で、0 でないベクトルの「長さ」が 0 になってしまいます。そこで、複素数のベクトルでは **左のベクトルの複素共役をとって** 内積を決めます。

$$
(\boldsymbol a, \boldsymbol b) = \sum_{j=1}^N a_j^*\,b_j
$$

$*$ は複素共役（$i$ を $-i$ に変えたもの）です。こうすると、自分自身との内積は $(\boldsymbol a, \boldsymbol a) = \sum|a_j|^2$ で、必ず 0 以上の実数になり、長さの2乗として使えます。$(1, i)$ なら $1 + 1 = 2$ です。代わりに、順番を入れかえると複素共役になる：$(\boldsymbol b, \boldsymbol a) = (\boldsymbol a, \boldsymbol b)^*$、という点に気をつけます。

第11回の期待値 $\int\psi^*\hat A\psi\,dx$ で左に $\psi^*$ が付いていたのも、確率 $|\psi|^2 = \psi^*\psi$ が 0 以上の実数になるのも、同じ理由です。

NumPy では、`np.vdot(a, b)` が「左の複素共役をとる」内積です。`np.dot(a, b)` や `a @ b` は複素共役をとらないので、複素数のベクトルでは結果が違います。

```python
a = np.array([1, 1j])          # (1, i)
b = np.array([2, 1 - 1j])      # (2, 1 - i)
print("np.dot(a, a)  =", np.dot(a, a), "  ← 共役をとらないと、長さの2乗が 0 になってしまう")
print("np.vdot(a, a) =", np.vdot(a, a), "  ← Σ|a_j|² = 2")
print("(a, b) =", np.vdot(a, b), "、 (b, a) =", np.vdot(b, a), "  ← 互いに複素共役")
print("長さ |a| =", np.linalg.norm(a), "（√2 =", np.sqrt(2), "）")
```

$(\boldsymbol a, \boldsymbol b) = 1\cdot2 + (-i)(1 - i) = 2 - i - 1 = 1 - i$ で、出力と合います。

長さが 1 のベクトルを **規格化された** ベクトル、互いに直交していて長さがどれも 1 のベクトルの組を **正規直交** な組といいます。第5回の規格化 $\int|\psi|^2dx = 1$ と、第6回の直交 $\int\varphi_m\varphi_n\,dx = 0$ は、この言葉をそのまま関数に当てはめたものです（くわしくは後の「関数を点の並びのベクトルと見る」）。

### やってみよう

`a` を `np.array([1, 1j]) / np.sqrt(2)`、`b` を `np.array([1, -1j]) / np.sqrt(2)` に変えて、`np.vdot(a, b)` と `np.dot(a, b)` を比べましょう。この2本は直交しているでしょうか。

## 行列とベクトルの掛け算

**行列** は、数を縦と横の表に並べたものです。$2\times2$ の行列 $A$ をベクトル $\boldsymbol v = (v_1, v_2)$ に掛けると、新しいベクトル

$$
A\boldsymbol v =
\begin{pmatrix} a & b \\ c & d \end{pmatrix}
\begin{pmatrix} v_1 \\ v_2 \end{pmatrix}
=
\begin{pmatrix} a v_1 + b v_2 \\ c v_1 + d v_2 \end{pmatrix}
$$

ができます。「$j$ 行目の数を、$v$ の成分と順に掛けて足したものが、答えの $j$ 番目」というきまりで、$N\times N$ でも同じです（$(A\boldsymbol v)_j = \sum_k A_{jk}v_k$。$A_{jk}$ は $j$ 行 $k$ 列の数）。各行と $\boldsymbol v$ の内積（共役はとらない）を並べたもの、と見ることもできます。

行列は「ベクトルを別のベクトルに変える決まり」です。第11回の演算子が「関数を関数に変える決まり」だったのと同じ役目で、演算子と同じく **線形**：$A(\alpha\boldsymbol u + \beta\boldsymbol v) = \alpha A\boldsymbol u + \beta A\boldsymbol v$ です。2つの例で見ます。NumPy では `A @ v` で掛けます。

```python
R = np.array([[0, -1],
              [1,  0]])        # 90° 回す行列
S = np.array([[2, 0],
              [0, 1]])         # 横（1番目の成分）だけ2倍に伸ばす行列
v = np.array([1, 1])
print("R @ v =", R @ v, "（(1, 1) を 90° 回すと (-1, 1)）")
print("S @ v =", S @ v, "（横だけ2倍）")
# 線形であることの確かめ：A(2u + 3w) = 2Au + 3Aw
u, w = np.array([1, 0]), np.array([0.5, -2])
print("線形か →", np.allclose(R @ (2 * u + 3 * w), 2 * (R @ u) + 3 * (R @ w)))
```

## 行列の掛け算と、順番

ベクトルに $B$ を掛けてから $A$ を掛ける、という2段の変換は、1つの行列 $AB$ で表せます。

$$
(AB)_{jk} = \sum_{l} A_{jl}B_{lk}
$$

（$A$ の $j$ 行目と $B$ の $k$ 列目を、順に掛けて足す）。$AB\boldsymbol v$ は「右にある $B$ が先にはたらく」ことに注意します。数の掛け算と違い、**行列の掛け算は順番で結果が変わる** ことがあります。「90° 回してから横に伸ばす」と「横に伸ばしてから 90° 回す」を比べます。

```python
print("S @ R（回してから伸ばす）=\n", S @ R)
print("R @ S（伸ばしてから回す）=\n", R @ S)
print("(1, 0) に掛けると：S R →", S @ R @ np.array([1, 0]), "、 R S →", R @ S @ np.array([1, 0]))
print("交換子 [S, R] = SR - RS =\n", S @ R - R @ S)
```

$(1, 0)$ を先に回すと $(0, 1)$ になり、横に伸ばしても変わりません。先に伸ばすと $(2, 0)$ になってから回るので $(0, 2)$ です。違いを表す $[A, B] = AB - BA$ を、第11回と同じく **交換子** といいます。第11回の $[\hat x, \hat p] = i\hbar$ は、演算子の交換子でした。

### 位置と運動量を行列にすると

第11回の「行列で見ると」と同じように、点に区切った位置 $X$（対角に $x_j$ を並べた行列）と運動量 $P$（中心差分 $-i\hbar(\varphi_{j+1} - \varphi_{j-1})/(2\Delta x)$ の行列）を作り、$XP - PX$ をなめらかな関数に掛けて、$i\hbar$ 倍になるかを見ます。

```python
N = 400
x = np.linspace(-5, 5, N)                     # [nm]
dx = x[1] - x[0]
X = np.diag(x)                                # 位置：x_j を掛ける
P = -1j * hbar_eVfs * (np.eye(N, k=1) - np.eye(N, k=-1)) / (2 * dx)   # 運動量（中心差分）[eV·fs/nm]
f = np.exp(-x**2)                             # なめらかな関数（ガウス関数）
lhs = (X @ P - P @ X) @ f
print("真ん中あたりで (XP - PX)f ÷ (iħ f)：", np.round((lhs / (1j * hbar_eVfs * f))[N//2 - 2:N//2 + 3].real, 5))
print("XP - PX の対角に並ぶ数の和（トレース）：", np.trace(X @ P - P @ X))
```

なめらかな関数に掛けると、ほぼ $i\hbar f$ になります（$XP - PX$ は、隣の2点の平均をとって $i\hbar$ を掛ける行列になっていて、なめらかな関数ではほぼ $i\hbar f$ になるため）。ただし、行列そのものは $i\hbar$ と単位行列（対角に 1 が並び、ほかは 0 の行列。ベクトルを変えない）の積とは違います。実は、有限の大きさ（$N\times N$）の行列では、どう作っても $XP - PX = i\hbar\cdot(\text{単位行列})$ にはできません。左辺の **トレース**（対角の数の和）は、$\mathrm{tr}(AB) = \mathrm{tr}(BA)$ という性質から必ず 0 ですが、右辺のトレースは $i\hbar N$ だからです。$[\hat x, \hat p] = i\hbar$ は、点を無限に細かくした（無限次元の）ときにだけ、ちょうど成り立つ関係です。

### やってみよう

$A = \begin{pmatrix} 1 & 2 \\ 0 & 1 \end{pmatrix}$ と $B = \begin{pmatrix} 3 & 0 \\ 0 & 3 \end{pmatrix}$ の交換子を計算しましょう。$B$ を「3倍するだけ」の行列にすると、どんな $A$ とも交換子が 0 になるのはなぜでしょうか。

## 固有値と固有ベクトル：向きを変えないベクトル

行列を掛けると、ふつうはベクトルの向きも長さも変わります。ところが、特別なベクトルは向きが変わらず、長さだけが何倍かになります。

$$
A\boldsymbol v = \lambda\,\boldsymbol v \qquad (\boldsymbol v \ne \boldsymbol 0)
$$

このとき $\boldsymbol v$ を **固有ベクトル**、$\lambda$（ラムダ）を **固有値** といいます。第11回の $\hat A\varphi = a\varphi$（固有関数と固有値）と同じ形です。$\boldsymbol v$ が固有ベクトルなら、その何倍（複素数倍も）も固有ベクトルなので、ふつうは長さ 1 にそろえます。

$A = \begin{pmatrix} 2 & 1 \\ 1 & 2 \end{pmatrix}$ で見ます。長さ 1 のいろいろな向きのベクトル（円の上の点）に $A$ を掛けると、楕円の上に移ります。

```python
A = np.array([[2.0, 1.0],
              [1.0, 2.0]])
theta = np.linspace(0, 2 * np.pi, 400)
circle = np.array([np.cos(theta), np.sin(theta)])   # 長さ 1 のベクトルを横に並べたもの（2 × 400）
moved = A @ circle                                   # どのベクトルにも A を掛ける

fig, ax = plt.subplots(figsize=(5.5, 5.5))
ax.plot(*circle, color="gray", label="長さ 1 のベクトルの先")   # * は、横の成分と縦の成分の2行を、x と y の2つに分けて渡す書き方
ax.plot(*moved, color="C0", label="A を掛けた先")
for th in np.linspace(0, 2 * np.pi, 12, endpoint=False):   # いくつかの向きで、どこへ移るか
    p = np.array([np.cos(th), np.sin(th)])
    ax.annotate("", xy=A @ p, xytext=p, arrowprops=dict(arrowstyle="->", color="0.6"))
for vec, lam, col in [(np.array([1, 1]) / np.sqrt(2), 3, "C3"), (np.array([1, -1]) / np.sqrt(2), 1, "C2")]:
    ax.plot([-lam * vec[0], lam * vec[0]], [-lam * vec[1], lam * vec[1]], color=col, lw=2,
            label=f"固有ベクトルの向き（$\\lambda$ = {lam}）")
ax.set_aspect("equal")
ax.set_xlabel("1番目の成分（単位なし）")
ax.set_ylabel("2番目の成分（単位なし）")
ax.set_title("$A$ を掛けると、円が楕円になる")
ax.legend(loc="lower right", fontsize=8)
plt.show()
```

ほとんどの矢印は向きが変わりますが、$(1, 1)$ の向きはそのまま 3 倍に、$(1, -1)$ の向きはそのまま 1 倍になります。この2つが固有ベクトルで、固有値は 3 と 1 です。楕円の長い軸と短い軸の向きが、ちょうど固有ベクトルの向きになっています。

### 2×2 を手で解く

$A\boldsymbol v = \lambda\boldsymbol v$ を成分で書くと

$$
(a - \lambda)v_1 + b\,v_2 = 0, \qquad c\,v_1 + (d - \lambda)v_2 = 0
$$

です。$v_1 = v_2 = 0$ はいつでも解ですが、それは固有ベクトルとは呼びません。0 でない解があるのは、2本の式が同じ直線を表すとき、つまり係数の比がそろうときで、

$$
(a - \lambda)(d - \lambda) - bc = 0 \quad\Longleftrightarrow\quad \lambda^2 - (a + d)\lambda + (ad - bc) = 0
$$

のときです（左辺の $(a - \lambda)(d - \lambda) - bc$ を、行列 $A - \lambda\cdot(\text{単位行列})$ の **行列式** といいます。教材1 第22回「行列と連立一次方程式」）。この2次方程式を **固有方程式** といい、その解が固有値です。$A = \begin{pmatrix} 2 & 1 \\ 1 & 2 \end{pmatrix}$ では $\lambda^2 - 4\lambda + 3 = (\lambda - 1)(\lambda - 3) = 0$ で、$\lambda = 1, 3$ です。$\lambda = 3$ を1本目の式に入れると $-v_1 + v_2 = 0$ なので $\boldsymbol v \propto (1, 1)$、$\lambda = 1$ なら $v_1 + v_2 = 0$ なので $\boldsymbol v \propto (1, -1)$ です。

SymPy で式のまま、NumPy で数値で確かめます。NumPy の `np.linalg.eig` はどんな正方行列にも使え、`np.linalg.eigh`（SciPy の `eigh` も同じ）は、後で見るエルミート行列専用で、固有値を小さい順に返します。どちらも固有ベクトルは「列」（縦）に並べて返します。

```python
lam = sp.symbols("lambda")
A_sym = sp.Matrix([[2, 1], [1, 2]])
print("固有方程式：", sp.factor((A_sym - lam * sp.eye(2)).det()), "= 0")
print("SymPy の固有値と固有ベクトル：", A_sym.eigenvects())   # (固有値, 重なりの数, [固有ベクトル])

vals, vecs = np.linalg.eigh(A)
print("NumPy の固有値：", vals)
print("固有ベクトル（列）：\n", vecs)
print("A v = λ v か（1本目）→", np.allclose(A @ vecs[:, 0], vals[0] * vecs[:, 0]))
```

NumPy の固有ベクトルは長さ 1 にそろえてあり、$(1, -1)/\sqrt2$ と $(1, 1)/\sqrt2$ の向きです（符号はどちらでもよいので、$-1$ 倍で返ってくることもあります）。

### 回す行列には、向きを変えないベクトルがない

90° 回す行列 $R$ では、どのベクトルも向きが変わるはずです。固有方程式は $\lambda^2 + 1 = 0$ で、固有値は $\pm i$ と虚数になります。

```python
print("R の固有値：", np.linalg.eig(R)[0])
```

「回す」は向きを変える変換なので、実数の固有値（実数倍で向きを保つ固有ベクトル）がありません。測った値は実数なので、量子力学の「測れる量」には、こういう行列は使えません。どんな行列なら固有値が必ず実数になるのかが、次の話です。

### やってみよう

`A` を `[[4, 1], [2, 3]]` に変えて、固有方程式を手で解き（$\lambda = 2, 5$ になるはずです）、NumPy の `np.linalg.eig` と比べましょう（この行列は折り返して同じではないので、`eigh` ではなく `eig` を使います）。2本の固有ベクトルは直交しているでしょうか。

## エルミート行列：固有値は実数、固有ベクトルは直交する

行列の行と列を入れかえ（**転置**、左上と右下を結ぶ線について折り返す）、さらに各成分の複素共役をとったものを、**共役転置**（エルミート共役）といい、$A^\dagger$（エー・ダガー）と書きます：$(A^\dagger)_{jk} = A_{kj}^*$。NumPy では `A.conj().T` です。

$A^\dagger = A$、つまり共役転置しても自分に戻る行列を **エルミート行列** といいます。成分が実数なら、折り返して同じ **対称行列** のことで、第8回の差分の $H$ はこれでした。$2\times2$ のエルミート行列は、実数 $a, b, c, d$ を使って

$$
A = \begin{pmatrix} a & b - ic \\ b + ic & d \end{pmatrix}
$$

と書けます。対角は実数で、右上と左下は互いに複素共役です。

### 2×2 で手で確かめる

この $A$ の固有方程式は $\lambda^2 - (a + d)\lambda + (ad - b^2 - c^2) = 0$ です（$(b - ic)(b + ic) = b^2 + c^2$）。2次方程式の判別式は

$$
(a + d)^2 - 4(ad - b^2 - c^2) = (a - d)^2 + 4(b^2 + c^2) \ge 0
$$

で、2乗の和なので負になりません。だから **固有値はいつも実数** です。SymPy で確かめます。

```python
a_, b_, c_, d_ = sp.symbols("a b c d", real=True)
A_herm = sp.Matrix([[a_, b_ - sp.I * c_], [b_ + sp.I * c_, d_]])
print("共役転置で自分に戻るか：", A_herm.H == A_herm)          # .H が共役転置
char = sp.expand((A_herm - lam * sp.eye(2)).det())
print("固有方程式：", char, "= 0")
disc = sp.discriminant(char, lam)
print("判別式：", sp.factor(disc), " = (a - d)² + 4(b² + c²) か →", sp.simplify(disc - ((a_ - d_)**2 + 4 * (b_**2 + c_**2))) == 0)
```

### どんな大きさでも成り立つわけ（短い証明）

まず、内積と共役転置には

$$
(\boldsymbol u, A\boldsymbol v) = \sum_{j,k} u_j^*A_{jk}v_k = \sum_{j,k}\bigl(A_{jk}^*u_j\bigr)^*v_k = (A^\dagger\boldsymbol u, \boldsymbol v)
$$

という関係があります（$\sum_j A_{jk}^*u_j$ は $A^\dagger\boldsymbol u$ の $k$ 番目の成分）。エルミートなら $A^\dagger = A$ なので、$(\boldsymbol u, A\boldsymbol v) = (A\boldsymbol u, \boldsymbol v)$：「$A$ を右に掛けても左に掛けても内積が同じ」です。第11回のエルミートな演算子の式 $\int f^*(\hat Ag)\,dx = \int(\hat Af)^*g\,dx$ と同じ形です。

- **固有値は実数**：$A\boldsymbol v = \lambda\boldsymbol v$ とする。$(\boldsymbol v, A\boldsymbol v) = \lambda(\boldsymbol v, \boldsymbol v)$。一方、左に掛けた形では $(A\boldsymbol v, \boldsymbol v) = (\lambda\boldsymbol v, \boldsymbol v) = \lambda^*(\boldsymbol v, \boldsymbol v)$（左は共役をとるので $\lambda^*$ が出る）。2つは等しく、$(\boldsymbol v, \boldsymbol v) > 0$ なので $\lambda = \lambda^*$、つまり $\lambda$ は実数
- **違う固有値の固有ベクトルは直交**：$A\boldsymbol u = \mu\boldsymbol u$、$A\boldsymbol v = \lambda\boldsymbol v$、$\mu \ne \lambda$ とする。$(\boldsymbol u, A\boldsymbol v) = \lambda(\boldsymbol u, \boldsymbol v)$、$(A\boldsymbol u, \boldsymbol v) = \mu^*(\boldsymbol u, \boldsymbol v) = \mu(\boldsymbol u, \boldsymbol v)$（$\mu$ は実数）。2つは等しいので $(\lambda - \mu)(\boldsymbol u, \boldsymbol v) = 0$ で、$\lambda \ne \mu$ だから $(\boldsymbol u, \boldsymbol v) = 0$

同じ固有値の固有ベクトルが2本以上あるとき（**縮退** といいます）は、その中で直交するものを選び直せます。`eigh` は、いつも正規直交な固有ベクトルの組を返します（ここは結果だけ使います）。

乱数で作った $4\times4$ のエルミート行列と、エルミートでない行列で比べます。

```python
rng = np.random.default_rng(0)
M = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))   # ふつうの複素数の行列
A_h = (M + M.conj().T) / 2                                   # これはエルミート（共役転置と平均すると自分に戻る）
print("A_h はエルミートか →", np.allclose(A_h, A_h.conj().T))
print("エルミートでない M の固有値：", np.round(np.linalg.eig(M)[0], 3))
E_h, V_h = eigh(A_h)
print("エルミートな A_h の固有値（eigh、小さい順）：", np.round(E_h, 4))
print("eig で求めても虚部はほぼ 0：", np.round(np.linalg.eig(A_h)[0], 4))
print("固有ベクトルどうしの内積 V†V（単位行列なら正規直交）：\n", np.round(V_h.conj().T @ V_h, 10))
```

エルミートでない $M$ の固有値は複素数ですが、エルミートな $A_h$ の固有値は実数です。固有ベクトルを列に並べた行列 $V$ について $V^\dagger V$ の $(m, n)$ 成分は $(\boldsymbol v_m, \boldsymbol v_n)$ なので、それが単位行列になっていることは「長さが 1 で、互いに直交する」ことを表します。

### やってみよう

乱数の種 `default_rng(0)` を別の数にしたり、大きさを `(6, 6)` にしたりして、エルミートな行列の固有値がいつも実数か、$V^\dagger V$ がいつも単位行列かを確かめましょう。

## 固有ベクトルで展開する・対角化する

エルミートな $N\times N$ の行列には、正規直交な固有ベクトル $\boldsymbol v_1, \dots, \boldsymbol v_N$ が $N$ 本そろいます（これは結果だけ使います）。$N$ 次元の中で、直交する $N$ 本の向きは、平面の $x$ 軸と $y$ 軸のように「どんなベクトルも、この向きの成分に分けられる」組になります（**基底** といいます）。つまり、どんなベクトル $\boldsymbol\psi$ も

$$
\boldsymbol\psi = \sum_{n=1}^N c_n\boldsymbol v_n, \qquad c_n = (\boldsymbol v_n, \boldsymbol\psi)
$$

と展開できます。係数の式は、展開の和の番号を $m$ と書き直した $\boldsymbol\psi = \sum_m c_m\boldsymbol v_m$ と $\boldsymbol v_n$ の内積をとると、$(\boldsymbol v_n, \boldsymbol\psi) = \sum_m c_m(\boldsymbol v_n, \boldsymbol v_m)$ の和で、直交のおかげで $m = n$ の項だけが残ることから出ます。これは第6回「箱に閉じこめた粒子」の $c_n = \int\varphi_n\psi\,dx$ と同じ形です。さらに、長さの2乗は

$$
(\boldsymbol\psi, \boldsymbol\psi) = \sum_{m,n}c_m^*c_n(\boldsymbol v_m, \boldsymbol v_n) = \sum_n|c_n|^2
$$

で、成分の大きさの2乗の和になります。第8回で「確率の合計は、それぞれの成分の大きさの2乗を足したもの」と結果だけ使ったのは、これです。

固有ベクトルを列に並べた行列を $V$ とすると、係数をまとめて $\boldsymbol c = V^\dagger\boldsymbol\psi$、元に戻すのは $\boldsymbol\psi = V\boldsymbol c$ です。$V^\dagger V$ が単位行列になる行列を **ユニタリ行列** といい、長さ（内積）を変えません。

### 対角化：固有ベクトルの向きで見ると、行列は「成分ごとに何倍かするだけ」

$\boldsymbol\psi = \sum c_n\boldsymbol v_n$ に $A$ を掛けると、$A\boldsymbol v_n = \lambda_n\boldsymbol v_n$ なので

$$
A\boldsymbol\psi = \sum_n \lambda_n c_n\boldsymbol v_n
$$

です。固有ベクトルの成分で見ると、$A$ は「$n$ 番目の成分を $\lambda_n$ 倍する」だけです。行列で書くと

$$
V^\dagger A V = \begin{pmatrix} \lambda_1 & & \\ & \ddots & \\ & & \lambda_N \end{pmatrix}
$$

と、対角にしか数のない行列（**対角行列**）になります。これを **対角化** といいます。教材3「振動と波」第7回「振動をばらばらの揺れ方に分ける（数学：行列と固有値を急ぎ足で）」で、つながった振り子の動きを、ばらばらに揺れる「基準振動」に分けたのも、同じ対角化です。

量子力学では、$H$ の固有ベクトル（定常状態）の成分で見ると、時間の変化は各成分に $e^{-iE_nt/\hbar}$ を掛けるだけになります（第4回「シュレーディンガー方程式」で定常状態を重ねたのと同じです）。このことは、次の「2つの井戸」で使います。

第8回の差分の $H$（幅 1 nm の箱）で、対角化と展開を確かめます。

```python
def H_matrix(V, dx, C=C_e):
    """各点の V [eV] と間隔 dx [nm] から、差分にした H の行列 [eV] を作る（第8回と同じ）"""
    N = len(V)
    return (np.diag(2 * C / dx**2 + V)
            + np.diag(np.full(N - 1, -C / dx**2), 1)
            + np.diag(np.full(N - 1, -C / dx**2), -1))

L_box = 1.0                                    # 箱の幅 [nm]
N_box = 300
dx_box = L_box / (N_box + 1)
xb = dx_box * np.arange(1, N_box + 1)          # 内側の点 [nm]
H_box = H_matrix(np.zeros(N_box), dx_box)
E_box, V_box = eigh(H_box)
print("V†HV は対角行列か →", np.allclose(V_box.T @ H_box @ V_box, np.diag(E_box)))
print("対角に並ぶ数（小さいほうから4つ）[eV]：", np.round(E_box[:4], 4))
print("厳密解 E_n = Cπ²n²/L² [eV]：         ", np.round(C_e * np.pi**2 * np.arange(1, 5)**2 / L_box**2, 4))

# でたらめなベクトルを展開して、元に戻す
psi_rand = rng.normal(size=N_box)
c_rand = V_box.T @ psi_rand                     # c_n = (v_n, ψ)（実数なので共役は不要）
print("Σ c_n v_n で元に戻るか →", np.allclose(V_box @ c_rand, psi_rand))
print(f"(ψ, ψ) = {np.vdot(psi_rand, psi_rand).real:.6f}、 Σ|c_n|² = {np.sum(np.abs(c_rand)**2):.6f}")
```

300×300 の行列でも、固有ベクトルの向きで見ると対角行列になります。対角に並ぶ数がエネルギーで、小さいほうは第6回の厳密解とよく合います（差分の近似の誤差は第8回で見たとおり、上のほうほど大きくなります）。でたらめなベクトルでも、300 本の固有ベクトルで展開でき、長さの2乗と $\sum|c_n|^2$ が一致します。

### やってみよう

`V_box.T @ H_box @ V_box` の左上 $3\times3$ を表示して、本当に対角以外が 0（の近く）か見ましょう。`psi_rand` の代わりに、`H_box @ psi_rand` を展開すると、係数は `E_box * c_rand` になるはずです。確かめましょう。

## 関数を点の並び（ベクトル）と見る

第8回では、関数 $\varphi(x)$ を $N$ 個の点の値 $(\varphi_1, \dots, \varphi_N)$（$\varphi_j = \varphi(x_j)$）で表しました。これは、**関数を $N$ 次元のベクトルと見る** ことです。点を細かくしていくと、関数は「とても長いベクトル」になります。この見方で、関数の言葉と行列の言葉が次のように対応します。

| 関数の言葉 | ベクトル・行列の言葉 |
|---|---|
| 関数 $\psi(x)$ | ベクトル $(\psi_1, \dots, \psi_N)$ |
| 積分 $\int f^*g\,dx$ | 和 $\sum_j f_j^*g_j\,\Delta x$（内積の $\Delta x$ 倍） |
| 演算子 $\hat A$ | 行列 $A$ |
| エルミートな演算子 | エルミート行列 |
| 固有関数 $\varphi_n$、固有値 $E_n$ | 固有ベクトル $\boldsymbol v_n$、固有値 $E_n$ |
| 展開係数 $c_n = \int\varphi_n^*\psi\,dx$ | $c_n = \sum_j\varphi_{n,j}^*\psi_j\,\Delta x$ |

積分は「細い長方形の面積の和」（教材1 第4回「積分の復習：少しずつ足し合わせる」）なので、$\int f^*g\,dx \approx \sum_j f_j^*g_j\,\Delta x$ です。ベクトルの内積に $\Delta x$ が付いた形です。そのため、第8回のように、`eigh` が返す長さ 1 の固有ベクトル $\boldsymbol v_n$ を $\varphi_{n,j} = v_{n,j}/\sqrt{\Delta x}$ と直すと、$\sum_j|\varphi_{n,j}|^2\Delta x = 1$ と、関数として規格化されます。

第6回の山の形 $\psi(x) = \sqrt{30/L^5}\,x(L - x)$ を、上で求めた箱の固有ベクトルで展開し、第6回の式 $c_n = 8\sqrt{15}/(n\pi)^3$（$n$ が奇数、偶数は 0）と比べます。

```python
phi_num = V_box / np.sqrt(dx_box)               # 関数として規格化した固有関数（列ごと）
for n in range(N_box):                          # 符号を厳密解 sin(nπx/L) に合わせる（端の近くで正）
    if phi_num[0, n] < 0:
        phi_num[:, n] *= -1
psi_hill = np.sqrt(30 / L_box**5) * xb * (L_box - xb)
c_hill = phi_num.T @ psi_hill * dx_box          # c_n = Σ φ_n,j ψ_j Δx
n_odd = np.arange(1, 8)
c_exact = np.where(n_odd % 2 == 1, 8 * np.sqrt(15) / (n_odd * np.pi)**3, 0)
for nn in n_odd:
    print(f"n = {nn}：数値 c_n = {c_hill[nn - 1]:+.6f}、 第6回の式 = {c_exact[nn - 1]:+.6f}")
print(f"Σ|c_n|²（全 {N_box} 本）= {np.sum(c_hill**2):.6f}、 Σ|ψ_j|²Δx = {np.sum(psi_hill**2) * dx_box:.6f}")
print(f"φ1 と φ2 の内積 Σφ1φ2Δx = {np.sum(phi_num[:, 0] * phi_num[:, 1]) * dx_box:.1e}（直交）")
```

$c_1 \approx 0.9993$ と、第6回で積分して求めた値と小数第5位まで合います。$N$ 本の固有ベクトルは $N$ 次元の基底なので、$\sum|c_n|^2$ は $\sum|\psi_j|^2\Delta x$ とぴったり等しく、それが 1 に近いのは $\psi$ が関数として規格化されているからです。

この見方で、第11回で結果だけ使った「エルミートな演算子の固有値は実数、固有関数は直交、どんな状態も固有関数で展開できる」は、エルミート行列の性質を、点を限りなく細かくした場合に移したもの、と理解できます。ただし、点が無限に多い場合には、平面波 $e^{ikx}$ のように規格化できない固有関数や、上で見た $[\hat x, \hat p] = i\hbar$ のように有限の行列では起きないことも出てきます。そうした細かい点には、この教材では深入りしません。

### やってみよう

`psi_hill` を、箱の左半分だけに山がある形 `np.where(xb < L_box / 2, np.sin(2 * np.pi * xb / L_box), 0)` に変え（規格化は `/ np.sqrt(np.sum(psi_hill**2) * dx_box)`）、$c_n$ を求めましょう。第6回の例題4と同じく、$|c_2|^2 \approx 0.5$ になるでしょうか。

## 物理の例：2つの井戸がつながると、エネルギーが2つに分かれる

同じ形の井戸が2つ、薄い壁をはさんで並んでいるとします。壁が厚くて通り抜けられなければ、電子は「左の井戸のいちばん下の状態」$\boldsymbol\psi_L$ にも、「右の井戸のいちばん下の状態」$\boldsymbol\psi_R$ にもいられ、エネルギーはどちらも同じ $E_0$ です。壁が薄くなると、第9回「壁をすり抜ける（トンネル効果）」のように、電子は壁をすり抜けて行き来できます。

この状況を、2つの状態だけで表す **2×2 の模型** で考えます。$\boldsymbol\psi_L = (1, 0)$、$\boldsymbol\psi_R = (0, 1)$ として、ハミルトニアンを

$$
H = \begin{pmatrix} E_0 & -t \\ -t & E_0 \end{pmatrix}
$$

とします。対角の $E_0$ は各井戸の中でのエネルギー、右上と左下の $-t$（$t > 0$、エネルギーの単位）は、壁をすり抜けて隣へ移る「つながりの強さ」を表します（$t$ は時間ではありません。この節では時間を $\tau$ と書きます）。$H$ は実数の対称行列（エルミート）です。

固有方程式 $(E_0 - E)^2 - t^2 = 0$ から $E = E_0 \mp t$ で、

- $E_0 - t$：固有ベクトル $(1, 1)/\sqrt2$（左右を同じ符号で足した、**対称** な状態）
- $E_0 + t$：固有ベクトル $(1, -1)/\sqrt2$（左右を逆の符号で足した、**反対称** な状態）

です。**同じ高さだったエネルギーが、つながると $2t$ だけ離れた2つに分かれ**、定常状態は「左と右の両方に半分ずついる」重ね合わせになります。

### 差分法で、本物の2つの井戸を解く

この模型が本当に正しいか、第8回の差分法で確かめます。幅 1 nm、深さ 1 eV の井戸を2つ、厚さ $w$ の壁をはさんで並べ、下から2つの状態を求めます。

```python
def double_well(w, a=1.0, V0=1.0, margin=2.0, dx=0.005):
    """幅 a [nm]、深さ V0 [eV] の井戸2つを、厚さ w [nm] の壁をはさんで並べた V [eV] と、その点 [nm]"""
    x = np.arange(-w / 2 - a - margin, w / 2 + a + margin, dx)
    V = np.where((np.abs(x) > w / 2) & (np.abs(x) < w / 2 + a), 0.0, V0)
    return x, V

def lowest_states(x, V, n_states=2, C=C_e):
    """差分法で、下から n_states 個のエネルギー [eV] と、規格化した波動関数（列ごと）"""
    dx = x[1] - x[0]
    diag = 2 * C / dx**2 + V
    off = np.full(len(x) - 1, -C / dx**2)
    E, vecs = eigh_tridiagonal(diag, off, select="i", select_range=(0, n_states - 1))
    return E, vecs / np.sqrt(dx)

# 井戸が1つだけのときのエネルギー E0（壁をとても厚くした片方と同じ）
x1 = np.arange(-3.0, 3.0, 0.005)
E0 = lowest_states(x1, np.where(np.abs(x1) < 0.5, 0.0, 1.0), 1)[0][0]
print(f"井戸1つのいちばん下のエネルギー E0 = {E0:.4f} eV")

w = 0.4                                    # 壁の厚さ [nm]
xd, Vd = double_well(w)
Ed, phid = lowest_states(xd, Vd)
print(f"壁 {w} nm：E1 = {Ed[0]:.5f} eV、E2 = {Ed[1]:.5f} eV、分かれ幅 E2 - E1 = {(Ed[1] - Ed[0]) * 1e3:.2f} meV")
print(f"2つの平均 = {Ed.mean():.5f} eV（E0 に近い）、 t = (E2 - E1)/2 = {(Ed[1] - Ed[0]) / 2 * 1e3:.2f} meV")

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(xd, Vd, color="gray", label="位置エネルギー $V$")
for k, (lab, col) in enumerate([("下の状態（対称）", "C0"), ("上の状態（反対称）", "C3")]):
    sign = 1 if phid[np.argmin(np.abs(xd + 1)), k] > 0 else -1   # 左の井戸で正になるよう符号をそろえる
    ax.plot(xd, Ed[k] + 0.25 * sign * phid[:, k], color=col, label=f"{lab}　$E$ = {Ed[k]:.4f} eV")
    ax.axhline(Ed[k], color=col, lw=0.6, ls=":")
ax.set_xlabel("位置 $x$ [nm]")
ax.set_ylabel("エネルギー [eV]")
ax.set_title(f"厚さ {w} nm の壁をはさんだ2つの井戸")
ax.set_ylim(-0.05, 1.5)                    # 上に凡例を置く場所をあける
ax.legend(loc="upper right", fontsize=8)
plt.show()
```

波動関数は、それぞれのエネルギーの高さ（点線）を 0 として、縦に縮めて描いています。下の状態は左右で同じ符号、上の状態は左右で逆の符号です。それぞれの井戸の中の形は、井戸が1つのときのいちばん下の状態とほぼ同じで、2×2 の模型の $(1, 1)/\sqrt2$ と $(1, -1)/\sqrt2$ にそのまま当たります。2つのエネルギーの平均は $E_0$ に近く、そこから上下に $t$ ずつ離れています。

### 壁を厚くすると、分かれ幅は指数関数で小さくなる

$t$ は「壁をすり抜けて移る強さ」なので、第9回のトンネル効果と同じく、壁が厚いほど指数関数で小さくなるはずです。壁の中で波動関数は $e^{-\kappa x}$（$\kappa = \sqrt{2m(V_0 - E_0)}/\hbar$）のように減るので、分かれ幅も $e^{-\kappa w}$ に比例すると予想されます（1つの井戸の波動関数が、隣の井戸まで届く分で決まるため）。第9回の透過率は $e^{-2\kappa a}$ と指数に 2 が付いていましたが、あれは確率（波動関数の2乗）でした。分かれ幅 $2t$ は波動関数そのもの（2乗する前）の届き方で決まるので、指数に 2 が付かず $e^{-\kappa w}$ になります（ここでは結果だけ使い、下の数値で確かめます）。

```python
widths = np.arange(0.2, 1.41, 0.2)
splits = np.array([np.diff(lowest_states(*double_well(ww))[0])[0] for ww in widths])
kappa = np.sqrt((1.0 - E0) / C_e)          # 壁の中で減る速さ [1/nm]（V0 = 1 eV）
slope = -np.polyfit(widths, np.log(splits), 1)[0]
for ww, s in zip(widths, splits):
    print(f"壁 {ww:.1f} nm：分かれ幅 = {s * 1e3:9.4f} meV")
print(f"ln(分かれ幅) の傾き = -{slope:.2f} /nm、 κ = {kappa:.2f} /nm")

plt.figure(figsize=(6, 4))
plt.semilogy(widths, splits * 1e3, "o-", label="差分法で求めた分かれ幅")
plt.semilogy(widths, splits[0] * 1e3 * np.exp(-kappa * (widths - widths[0])), "--", label="$e^{-\\kappa w}$ に比例する線")
plt.xlabel("壁の厚さ $w$ [nm]")
plt.ylabel("分かれ幅 $E_2 - E_1$ [meV]")
plt.legend()
plt.show()
```

壁が 0.2 nm 厚くなるごとに、分かれ幅はほぼ同じ割合で小さくなり、片対数の図で直線になります。傾きは $\kappa$ とよく合います。

### 左に置いた電子は、左右を行き来する

左の井戸に電子を置いた状態 $\boldsymbol\psi_L = (1, 0)$ は、定常状態ではありません。対角化の考えで時間の変化を求めます。$\boldsymbol\psi_L$ を固有ベクトルで展開し（$c_\pm = 1/\sqrt2$）、各成分に $e^{-iE_n\tau/\hbar}$ を掛けて戻すと、右の井戸の成分は $\frac12\left(e^{-i(E_0 - t)\tau/\hbar} - e^{-i(E_0 + t)\tau/\hbar}\right) = i\,e^{-iE_0\tau/\hbar}\sin(t\tau/\hbar)$ です（オイラーの公式から $e^{i\theta} - e^{-i\theta} = 2i\sin\theta$）。大きさの2乗をとると、右の井戸にいる確率は

$$
P_R(\tau) = \sin^2\!\left(\frac{t\,\tau}{\hbar}\right)
$$

になります。電子は時間 $\pi\hbar/(2t) = h/(2\Delta E)$（$\Delta E = 2t$ は分かれ幅）で右へ移りきり、同じ時間で左に戻ってきます。行き来の周期は $h/\Delta E$ です。厚さ 0.4 nm の壁の $t$ を使い、行列の計算でそのまま確かめます。

```python
t_hop = (Ed[1] - Ed[0]) / 2                 # 上で求めた t [eV]
H2 = np.array([[E0, -t_hop],
               [-t_hop, E0]])
E2s, V2 = eigh(H2)
psi0 = np.array([1.0, 0.0])                 # はじめは左の井戸
tau = np.linspace(0, 600, 400)              # 時間 [fs]
P_right = []
for tt in tau:
    c = V2.conj().T @ psi0                  # 固有ベクトルで展開
    psi_t = V2 @ (np.exp(-1j * E2s * tt / hbar_eVfs) * c)   # 各成分に e^{-iEτ/ħ} を掛けて戻す
    P_right.append(abs(psi_t[1])**2)
T_swap = h / e / fs / (2 * (2 * t_hop))     # 右へ移りきる時間 h/(2ΔE) [fs]（ΔE = 2t）
print(f"t = {t_hop * 1e3:.3f} meV、 右へ移りきる時間 h/(2ΔE) = {T_swap:.1f} fs")

plt.figure(figsize=(7, 3.5))
plt.plot(tau, P_right, label="行列で計算")
plt.plot(tau, np.sin(t_hop * tau / hbar_eVfs)**2, "--", label="$\\sin^2(t\\tau/\\hbar)$")
plt.xlabel("時間 $\\tau$ [fs]")
plt.ylabel("右の井戸にいる確率")
plt.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
plt.tight_layout()
plt.show()
```

壁 0.4 nm では、電子はおよそ 70 fs で右の井戸へ移りきり、140 fs で左に戻ってきます。壁を厚くして $t$ が小さくなるほど、行き来はゆっくりになります。

### 井戸の深さが違うとき：近づくと避け合う

左右の井戸の深さが少し違い、エネルギーが $E_0 + \Delta/2$ と $E_0 - \Delta/2$ のときは、$H = \begin{pmatrix} E_0 + \Delta/2 & -t \\ -t & E_0 - \Delta/2 \end{pmatrix}$ です。固有値は $E_0 \pm \sqrt{(\Delta/2)^2 + t^2}$ で（上の判別式の式に $a - d = \Delta$、$b = -t$、$c = 0$ を入れた形）、$\Delta$ を変えて描きます。

```python
t_ex = 0.01                                  # つながりの強さ [eV]
deltas = np.linspace(-0.08, 0.08, 201)       # 左右のエネルギーの差 Δ [eV]
levels = np.array([eigh(np.array([[dd / 2, -t_ex], [-t_ex, -dd / 2]]), eigvals_only=True) for dd in deltas])
plt.figure(figsize=(6, 4))
plt.plot(deltas * 1e3, levels[:, 0] * 1e3, color="C0", label="つながりあり（下）")
plt.plot(deltas * 1e3, levels[:, 1] * 1e3, color="C3", label="つながりあり（上）")
plt.plot(deltas * 1e3, deltas / 2 * 1e3, "k:", lw=1, label="つながりなし（左・右の井戸）")
plt.plot(deltas * 1e3, -deltas / 2 * 1e3, "k:", lw=1)
plt.xlabel("左右のエネルギーの差 $\\Delta$ [meV]")
plt.ylabel("$E - E_0$ [meV]")
plt.title(f"$t$ = {t_ex * 1e3:.0f} meV")
plt.legend(loc="upper center", fontsize=8)
plt.show()
```

つながりがなければ、2本の線（点線）は $\Delta = 0$ で交わります。つながりがあると、2本は交わらずに避け合い、いちばん近づいたところでも $2t$ 離れています（**回避交差**、または避けた交差と呼ばれます）。$|\Delta|$ が $t$ よりずっと大きいところでは、固有ベクトルはほとんど片方の井戸だけにあり、つながりの影響は小さくなります。2つの状態がつながると、エネルギーは押し合って離れる、というのは、原子が集まって分子や固体を作るときにも出てくる大事な性質です。

### やってみよう

上の差分法のコードで、壁の厚さ `w` を 0.8 nm に変えて分かれ幅を求め、行き来の時間（右へ移りきる時間）が何 fs になるかを計算しましょう。`P_right` の図の時間の範囲（`tau`）も合わせて変えましょう。

## パウリ行列に一言

2つの状態だけの系では、次の3つの $2\times2$ の行列がよく出てきます（**パウリ行列**、1927 年にパウリが電子のスピンを表すのに使いました）。

$$
\sigma_x = \begin{pmatrix} 0 & 1 \\ 1 & 0 \end{pmatrix}, \quad
\sigma_y = \begin{pmatrix} 0 & -i \\ i & 0 \end{pmatrix}, \quad
\sigma_z = \begin{pmatrix} 1 & 0 \\ 0 & -1 \end{pmatrix}
$$

どれもエルミートで、固有値は $+1$ と $-1$ です。上の2つの井戸の $H$ は、単位行列 $I$ を使うと $H = E_0I - t\,\sigma_x$ と書けます（深さが違うときは $+\frac{\Delta}{2}\sigma_z$ が加わります）。どんな $2\times2$ のエルミート行列も、$I$ と3つのパウリ行列を実数倍して足したもので書けます。

```python
sx = np.array([[0, 1], [1, 0]], dtype=complex)
sy = np.array([[0, -1j], [1j, 0]])
sz = np.array([[1, 0], [0, -1]], dtype=complex)
for name, s in [("σx", sx), ("σy", sy), ("σz", sz)]:
    print(f"{name}：エルミートか → {np.allclose(s, s.conj().T)}、 固有値 = {eigh(s, eigvals_only=True)}")
print("[σx, σy] = 2i σz か →", np.allclose(sx @ sy - sy @ sx, 2j * sz))
```

$[\sigma_x, \sigma_y] = 2i\sigma_z$ と、順番を入れかえると結果が変わります。電子のスピン（電子がもつ小さな磁石のような性質）は、この3つの行列（の $\hbar/2$ 倍）で表されます。スピンは第2部 第19回「小さな磁石としての電子（スピン）」、2つの状態だけの系は第2部 第20回「2つの状態だけの系と量子ビット」で扱います。

## 実例：アンモニア分子の「反転」と約 24 GHz の電波

アンモニア分子 NH$_3$ は、3つの水素原子が作る三角形の面の上か下に窒素原子が来る、ピラミッドの形をしています。窒素が面の上にある形と下にある形は、鏡に映したように同じエネルギーで、その間には、窒素が面を通り抜けるための山（壁）があります。これはまさに「2つの井戸」で、分子は壁をすり抜けて、傘が裏返るように2つの形を行き来します（**反転** と呼ばれます）。そのため、エネルギーの段は2つに分かれます。

分かれ幅は、測ると周波数にして約 24 GHz（波長約 1.25 cm のマイクロ波）に当たります（分子の回り方によって少しずつ違い、下のメーザーで使われたのは 23.87 GHz の線です）。アンモニアはこの周波数のマイクロ波をよく吸います。1954 年にアメリカのタウンズらは、この2つの段を使って、マイクロ波を増幅して出す装置 **メーザー**（レーザーより先に作られた、マイクロ波版）を作りました。分かれ幅と、2×2 の模型での行き来の時間を計算し、室温の熱のエネルギーと比べます。

```python
f_NH3 = 24e9                                  # 反転による分かれ幅に当たる周波数（約 24 GHz）[Hz]
dE_NH3 = h * f_NH3                            # 分かれ幅 ΔE = h f [J]
print(f"分かれ幅 ΔE = hf = {dE_NH3 / e:.2e} eV、 波長 c/f = {const.c / f_NH3 * 100:.2f} cm")
print(f"室温（300 K）の熱のエネルギー k_B T = {k_B * 300 / e:.4f} eV（ΔE の約 {k_B * 300 / dE_NH3:.0f} 倍）")
print(f"2×2 の模型で、上から下へ移りきる時間 h/(2ΔE) = 1/(2f) = {1 / (2 * f_NH3) * 1e12:.1f} ps")
```

分かれ幅は約 $1\times10^{-4}$ eV で、上の電子の例（壁 0.4 nm で約 30 meV）よりずっと小さな値です。反転で動くのは電子ではなく原子（実際には、主に3つの水素原子が傘を裏返すように動きます）で、電子より数千倍重いので壁をすり抜けにくく、$t$ がとても小さいのです（第9回で、重いものほどすり抜けにくいことを見ました）。室温の熱のエネルギーは分かれ幅の 260 倍ほどもあるので、室温のアンモニアの気体では、2つの段にほぼ半分ずつ分子がいます。メーザーでは、電場を使って上の段の分子だけを選び分けて使いました。

## 例題

### 例題1

$\boldsymbol a = (1, i)/\sqrt2$、$\boldsymbol b = (1, -i)/\sqrt2$、$\boldsymbol c = (3, 4i)/5$ について、(1) それぞれの長さ、(2) 3つの組の内積 $(\boldsymbol a, \boldsymbol b)$、$(\boldsymbol a, \boldsymbol c)$、$(\boldsymbol b, \boldsymbol c)$ を `np.vdot` で求めましょう。(3) $\boldsymbol c$ を $\boldsymbol a$ と $\boldsymbol b$ で $\boldsymbol c = c_a\boldsymbol a + c_b\boldsymbol b$ と展開し、$|c_a|^2 + |c_b|^2$ を確かめましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。正規直交な2本のベクトルで別のベクトルを展開するとき、係数はどう求めればよいですか。」

### 例題2

$A = \begin{pmatrix} 1 & 2 \\ 2 & -2 \end{pmatrix}$ の固有方程式を手で書いて固有値を求め、それぞれの固有ベクトルを求めましょう。NumPy の `eigh` と SymPy の `eigenvects` で確かめ、2本の固有ベクトルが直交することも確かめてください。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。2×2 の行列の固有方程式は、行列の成分を使ってどう書けますか。」

### 例題3

パウリ行列 $\sigma_y$ の固有値と固有ベクトルを求め（`eigh`）、固有ベクトルが正規直交であることを確かめましょう。次に、$(1, 0)$ を $\sigma_y$ の固有ベクトルで展開して、係数の大きさの2乗 $|c_n|^2$ を求めましょう。$\sigma_y$ を対角化する（$V^\dagger\sigma_yV$ が対角行列になる）ことも確かめてください。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。eigh が返す固有ベクトルの行列 V で、ベクトルを展開した係数をまとめて求めるには、どんな掛け算をすればよいですか。」

### 例題4

同じ井戸が一列に $N$ 個並び、隣どうしだけが強さ $t$ でつながっているとします。ハミルトニアンは、対角に $E_0$、そのすぐ隣（右上と左下）に $-t$ が並ぶ $N\times N$ の行列です。$E_0 = 0$、$t = 0.01$ eV として、(1) $N = 3$ の固有値を求め、$E_0$ と $E_0 \pm\sqrt2\,t$ になることを確かめましょう。(2) $N = 2, 3, 5, 10, 50$ で固有値を求め、横軸を $N$ にして並べて描きましょう。$N$ が大きくなると、固有値はどの範囲に広がりますか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。NumPy で、対角とそのすぐ隣にだけ数が並ぶ行列を作るにはどうすればよいですか。」

## この回のポイント

- 複素数のベクトルの内積は左の複素共役をとって $(\boldsymbol a, \boldsymbol b) = \sum a_j^*b_j$（`np.vdot`）とし、長さの2乗 $\sum|a_j|^2$ が 0 以上になるようにする。行列はベクトルを変える線形な決まりで、行列の掛け算は順番で結果が変わる（交換子 $[A, B] = AB - BA$）
- 固有値・固有ベクトルは $A\boldsymbol v = \lambda\boldsymbol v$。$2\times2$ では固有方程式 $\lambda^2 - (a + d)\lambda + (ad - bc) = 0$ を解く。エルミート行列（$A^\dagger = A$）の固有値は実数、違う固有値の固有ベクトルは直交し、どんなベクトルも $\boldsymbol\psi = \sum c_n\boldsymbol v_n$、$c_n = (\boldsymbol v_n, \boldsymbol\psi)$ と展開でき、$V^\dagger AV$ は対角行列になる
- 関数を点の並びと見ると、積分は和、演算子は行列、固有関数は固有ベクトルになる。2つの井戸がつながると $H = \begin{pmatrix} E_0 & -t \\ -t & E_0 \end{pmatrix}$ で、エネルギーは $E_0 \mp t$ に分かれ、分かれ幅は壁が厚いほど指数関数で小さくなる

## 解答

### 例題1の解答

```python
a = np.array([1, 1j]) / np.sqrt(2)
b = np.array([1, -1j]) / np.sqrt(2)
c = np.array([3, 4j]) / 5
for name, v in [("a", a), ("b", b), ("c", c)]:
    print(f"|{name}| = {np.linalg.norm(v):.4f}")
print("(a, b) =", np.round(np.vdot(a, b), 6), "、(a, c) =", np.round(np.vdot(a, c), 6), "、(b, c) =", np.round(np.vdot(b, c), 6))
c_a, c_b = np.vdot(a, c), np.vdot(b, c)       # 係数 = 基底のベクトルとの内積
print("c_a a + c_b b で c に戻るか →", np.allclose(c_a * a + c_b * b, c))
print(f"|c_a|² + |c_b|² = {abs(c_a)**2 + abs(c_b)**2:.4f}")
```

3本とも長さは 1 です。$(\boldsymbol a, \boldsymbol b) = \bigl(1\cdot1 + (-i)(-i)\bigr)/2 = (1 - 1)/2 = 0$ で、$\boldsymbol a$ と $\boldsymbol b$ は直交しています（`np.dot` なら共役をとらないので $(1 + 1)/2 = 1$ と、直交していないように見えてしまいます）。$\boldsymbol a$ と $\boldsymbol b$ は正規直交な組なので、係数は内積 $c_a = (\boldsymbol a, \boldsymbol c) = \bigl(3 + (-i)(4i)\bigr)/(5\sqrt2) = 7/(5\sqrt2)$、$c_b = (\boldsymbol b, \boldsymbol c) = \bigl(3 + i\cdot4i\bigr)/(5\sqrt2) = -1/(5\sqrt2)$ で求まり、$|c_a|^2 + |c_b|^2 = 49/50 + 1/50 = 1$ です。正規直交な組で展開した係数の大きさの2乗の和は、ベクトルの長さの2乗（ここでは 1）と等しくなります。

### 例題2の解答

```python
A2 = np.array([[1.0, 2.0], [2.0, -2.0]])
vals2, vecs2 = eigh(A2)
print("固有値：", vals2)
print("固有ベクトル（列）：\n", vecs2)
print("直交か：内積 =", np.round(np.vdot(vecs2[:, 0], vecs2[:, 1]), 12))
print("SymPy：", sp.Matrix([[1, 2], [2, -2]]).eigenvects())
```

固有方程式は $\lambda^2 - (1 - 2)\lambda + (1\cdot(-2) - 2\cdot2) = \lambda^2 + \lambda - 6 = (\lambda + 3)(\lambda - 2) = 0$ で、$\lambda = 2, -3$ です。$\lambda = 2$ では1本目の式 $(1 - 2)v_1 + 2v_2 = 0$ から $\boldsymbol v \propto (2, 1)$、$\lambda = -3$ では $4v_1 + 2v_2 = 0$ から $\boldsymbol v \propto (1, -2)$ です。$(2, 1)\cdot(1, -2) = 0$ で直交しています。$A$ が対称行列（エルミート）なので、本文の証明どおりです。

### 例題3の解答

```python
E_y, V_y = eigh(sy)
print("σy の固有値：", E_y)
print("固有ベクトル（列）：\n", np.round(V_y, 4))
print("V†V =\n", np.round(V_y.conj().T @ V_y, 12))
c_y = V_y.conj().T @ np.array([1, 0])         # (1, 0) の展開係数
print("係数：", np.round(c_y, 4), "、 |c_n|² =", np.round(np.abs(c_y)**2, 4))
print("V†σyV =\n", np.round(V_y.conj().T @ sy @ V_y, 12))
```

固有値は $-1$ と $+1$ で、固有ベクトルは $(1, -i)/\sqrt2$ と $(1, i)/\sqrt2$ の向き（NumPy は全体に複素数を掛けた形で返すことがあります）です。$V^\dagger V$ は単位行列で、正規直交です。$(1, 0)$ を展開すると、係数の大きさの2乗はどちらも $1/2$ です。第13回「状態をベクトルで表す（重ね合わせと測定）」で見るように、これは「$\sigma_y$ で表される量を測ると、$+1$ と $-1$ が半分ずつの確率で出る」ことを意味します。$V^\dagger\sigma_yV$ は、対角に $-1$ と $+1$ が並ぶ対角行列です。

### 例題4の解答

```python
def chain_H(N, E0=0.0, t=0.01):
    """井戸を一列に N 個並べ、隣どうしを t [eV] でつないだ H [eV]"""
    return E0 * np.eye(N) - t * (np.eye(N, k=1) + np.eye(N, k=-1))

t_c = 0.01
print("N = 3 の固有値 [eV]：", eigh(chain_H(3), eigvals_only=True), "、 √2 t =", np.sqrt(2) * t_c)

N_list = [2, 3, 5, 10, 50]
plt.figure(figsize=(6.5, 4))
for k, Nc in enumerate(N_list):                 # 横に等間隔に並べる
    ev = eigh(chain_H(Nc), eigvals_only=True)
    plt.plot(np.full(Nc, k), ev * 1e3, "_", markersize=20, color="C0")
plt.axhline(2 * t_c * 1e3, color="gray", ls=":", label="$\\pm 2t$")
plt.axhline(-2 * t_c * 1e3, color="gray", ls=":")
plt.xticks(range(len(N_list)), N_list)
plt.xlabel("井戸の数 $N$")
plt.ylabel("エネルギー $E - E_0$ [meV]")
plt.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
plt.tight_layout()
plt.show()
```

$N = 3$ の固有値は $-\sqrt2\,t$、$0$、$+\sqrt2\,t$（$\pm 14.1$ meV と 0）です。手で解くなら、固有方程式 $-E^3 + 2t^2E = 0$ から $E = 0, \pm\sqrt2\,t$ です。$N$ を増やすと、固有値は $N$ 個に増えながら $E_0 - 2t$ から $E_0 + 2t$ の範囲（幅 $4t$）にぎっしり詰まっていきます（式では $E = E_0 - 2t\cos\bigl(k\pi/(N + 1)\bigr)$、$k = 1, \dots, N$）。1つの井戸の1つの段が、井戸がたくさん並ぶと幅をもった「帯」になるのです。これが、固体の中の電子のエネルギーの **バンド** の考え方の出発点で、第2部 第24回「固体の中の電子（バンドと半導体）」で扱います。

次の回：第13回「状態をベクトルで表す（重ね合わせと測定）」
