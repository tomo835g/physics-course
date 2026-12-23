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

# 教材3「振動と波」第7回　振動をばらばらの揺れ方に分ける（数学：行列と固有値を急ぎ足で）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/3_waves/07_normal_modes.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

**この回でできるようになること**

- 行列とベクトルの掛け算を、手と NumPy（`@`）でできるようになる。「行列を掛けても向きの変わらないベクトル」（固有ベクトル）と、そのときの倍率（固有値）を、2×2 なら手で、一般には `np.linalg.eigh` で求められるようになる
- 連成振動の運動方程式を $\ddot{\mathbf x}=-K\mathbf x$ の形に書き、$K$ の固有値が $\omega^2$、固有ベクトルが「揺れ方」（基準振動）であることを理解する。第6回の同相・逆相の揺れ方と $\omega_1$、$\omega_2$ が出ることを確かめる
- 一般の初期条件を揺れ方の足し合わせに分けて解き、`solve_ivp` の結果と比べる。3つのおもりをつないだ系で3つの揺れ方を求め、その形が正弦波に近いことを見る

**先に済ませておく回**：第6回「2つの振り子をばねでつなぐ（連成振動）」（運動方程式と、足し算・引き算で分ける方法を使います）と、第2回「単振動を式で解く（数学：三角関数と複素数で表す）」（$\ddot x=-\omega^2x$ の解を使います）。行列は、この回の中で初めから説明します。

```python
# 先頭のセル：グラフで日本語を使うための準備
!pip install -q matplotlib-fontja
```

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib_fontja  # 日本語をグラフに出すため
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.constants import g        # 標準重力加速度 9.80665 [m/s^2]
```

## 足し算と引き算では足りなくなる

第6回「2つの振り子をばねでつなぐ（連成振動）」では、2つの運動方程式を足したり引いたりして、$s=x_1+x_2$ と $d=x_1-x_2$ という2つの独立な単振動に分けました。同じ向きに揺れる「同相」と、逆向きに揺れる「逆相」の2つの**揺れ方**が見つかり、どんな動きも、この2つの揺れ方の足し合わせでした。

ところが、この方法がうまくいったのは、2つの振り子が全く同じだったからです。おもりが3つ以上になったり、質量やばねが違ったりすると、「どう足せば、どう引けばよいか」は自明ではありません。たとえば、建物の3階建ての揺れ方、水分子の中の3つの原子の振動、ギターの胴の振動などです。

そこで、揺れ方を**系統的に**見つける方法が欲しくなります。それが、行列と固有値です。この回では、行列を初めて見る人にも使えるように、必要なことだけを急ぎ足で説明し、すぐに連成振動に使います。結果として、第6回の足し算・引き算は、この方法の2×2 の特別な場合だったことが分かります。

## 行列とベクトルの掛け算

2つの数を縦に並べたものを**ベクトル**、2×2 に並べたものを**行列**といいます。

$$
\mathbf x=\begin{pmatrix}x_1\\x_2\end{pmatrix},\qquad
A=\begin{pmatrix}a&b\\c&d\end{pmatrix}
$$

行列とベクトルの掛け算は、次のように決めます。1行目の数と $\mathbf x$ の数を順に掛けて足したものが1つ目の成分、2行目も同じです。

$$
A\mathbf x=\begin{pmatrix}a&b\\c&d\end{pmatrix}\begin{pmatrix}x_1\\x_2\end{pmatrix}
=\begin{pmatrix}ax_1+bx_2\\cx_1+dx_2\end{pmatrix}
$$

つまり、行列 $A$ は、「ベクトルを、別のベクトルに変える機械」です。たとえば $A=\begin{pmatrix}2&1\\1&2\end{pmatrix}$ に $\mathbf x=\begin{pmatrix}1\\0\end{pmatrix}$ を掛けると、$\begin{pmatrix}2\cdot1+1\cdot0\\1\cdot1+2\cdot0\end{pmatrix}=\begin{pmatrix}2\\1\end{pmatrix}$ です。NumPy では、行列とベクトルを配列で書き、掛け算に `@` を使います（`*` は成分ごとの掛け算なので、別のものです）。

```python
A = np.array([[2.0, 1.0],
              [1.0, 2.0]])           # 2×2 の行列（作った例）

x = np.array([1.0, 0.0])
print("A @ x       =", A @ x)        # 行列とベクトルの掛け算。手で計算した [2, 1] と同じ
print("A * x （成分ごとの掛け算、別物）=\n", A * x)

x = np.array([1.0, 2.0])
print("A @ [1, 2]  =", A @ x)        # 2*1 + 1*2 = 4、1*1 + 2*2 = 5
```

`A @ [1, 0]` は $(2,\,1)$、`A @ [1, 2]` は $(4,\,5)$ です。行列を掛けると、ベクトルの長さも向きも変わるのがふつうです。

## 運動方程式を行列で書く

第6回「2つの振り子をばねでつなぐ（連成振動）」の運動方程式（同じ長さ $L$ [m]、同じ質量 $m$ [kg] の振り子を、ばね定数 $k$ [N/m] のばねでつないだもの）は、

$$
\ddot x_1=-\Bigl(\frac gL+\frac km\Bigr)x_1+\frac kmx_2,\qquad
\ddot x_2=\frac kmx_1-\Bigl(\frac gL+\frac km\Bigr)x_2
$$

でした（第6回の式を、$x_1$ と $x_2$ ごとに整理したものです）。右辺は、$x_1$ と $x_2$ の1次式です。これを行列とベクトルの掛け算の形に書くと、

$$
\begin{pmatrix}\ddot x_1\\\ddot x_2\end{pmatrix}
=-\begin{pmatrix}g/L+k/m&-k/m\\-k/m&g/L+k/m\end{pmatrix}
\begin{pmatrix}x_1\\x_2\end{pmatrix},
\qquad\text{つまり}\qquad
\ddot{\mathbf x}=-K\mathbf x
$$

です。$K$ の単位は $1/\mathrm{s^2}$ です。1つの振り子の単振動 $\ddot x=-\omega^2x$ の $\omega^2$ が、行列 $K$ に変わった形になっています。「$\omega^2$ を行列にしたもの」の中身が、2つの物の連成です。$K$ の左下と右上が同じ値 $-k/m$ なのは、おもり1がおもり2を引く力と、おもり2がおもり1を引く力が、向きが逆で大きさが同じだからです（作用・反作用）。このように、対角線に対して対称な行列を**対称行列**といいます。

この回では、第6回と同じ値 $L=1.0$ m、$m=0.50$ kg、$k=1.0$ N/m を使います。

```python
L = 1.0          # ひもの長さ [m]
m = 0.50         # おもりの質量 [kg]
k = 1.0          # ばね定数 [N/m]

a = g / L        # 振り子の戻す効き目 [1/s^2]
b = k / m        # ばねの効き目 [1/s^2]
K = np.array([[a + b, -b],
              [-b, a + b]])     # 運動方程式 x'' = -K x の行列 [1/s^2]
print(K)
```

$K$ は $\begin{pmatrix}11.807&-2\\-2&11.807\end{pmatrix}$ です。

## 向きを変えないベクトル：固有ベクトルと固有値

行列 $A$ を掛けると、ふつうはベクトルの向きが変わります。ところが、**ある特別なベクトルは、行列を掛けても向きが変わらず、長さが何倍かになるだけ**です。

$$
A\mathbf v=\lambda\mathbf v
$$

このベクトル $\mathbf v$（ゼロでないもの）を**固有ベクトル**、倍率 $\lambda$ を**固有値**といいます。前の節の $A=\begin{pmatrix}2&1\\1&2\end{pmatrix}$ で試してみましょう。矢印で見ます。

```python
def draw_arrows(ax, vectors, matrix, colors, title):
    """各ベクトル x（灰色の細い矢印）と、行列を掛けた A x（色つきの太い矢印）を描く"""
    for vec, col in zip(vectors, colors):
        ax.quiver(0, 0, *vec, angles="xy", scale_units="xy", scale=1, color="gray", width=0.008)
        ax.quiver(0, 0, *(matrix @ vec), angles="xy", scale_units="xy", scale=1, color=col, width=0.012)
    ax.set_xlim(-1, 5.5)
    ax.set_ylim(-1.5, 5.5)
    ax.set_aspect("equal")
    ax.axhline(0, color="k", lw=0.5)
    ax.axvline(0, color="k", lw=0.5)
    ax.set_xlabel("x1 成分")
    ax.set_ylabel("x2 成分")
    ax.set_title(title)
    ax.grid(True)

fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
# 左：ふつうのベクトル。灰色が x、色つきが A x。向きが変わる
draw_arrows(axes[0], [np.array([1.0, 0.0]), np.array([1.0, 2.0])], A,
            ["tab:orange", "tab:red"], "ふつうのベクトル：向きが変わる（灰色が x、色つきが A x）")
# 右：特別なベクトル (1, 1) と (1, -1)。向きが変わらない
draw_arrows(axes[1], [np.array([1.0, 1.0]), np.array([1.0, -1.0])], A,
            ["tab:green", "tab:purple"], "特別なベクトル：向きが変わらない")
for ax in axes:
    ax.title.set_fontsize(9)
plt.show()

for vec in [np.array([1.0, 1.0]), np.array([1.0, -1.0])]:
    print(f"x = {vec}、A @ x = {A @ vec}")
```

左では、$(1,0)$ が $(2,1)$ に、$(1,2)$ が $(4,5)$ に変わり、向きが変わっています。右では、$(1,1)$ に $A$ を掛けると $(3,3)$ で、向きは同じまま 3 倍になります。$(1,-1)$ に掛けると $(1,-1)$ で、向きも長さも同じ（1 倍）です。つまり、この $A$ の固有ベクトルは $(1,1)$（固有値 3）と $(1,-1)$（固有値 1）です。

どちらも、第6回の「同じ向きに動く」「逆向きに動く」の形をしています。偶然ではありません。これから見ます。

### 2×2 なら手で出せる：特性方程式

固有値は、2次方程式を解けば出せます。$A\mathbf v=\lambda\mathbf v$ を $(A-\lambda I)\mathbf v=0$ と書き直します（$I$ は対角に 1 が並ぶ単位行列で、$I\mathbf v=\mathbf v$ です）。

$$
\begin{pmatrix}a-\lambda&b\\c&d-\lambda\end{pmatrix}\begin{pmatrix}v_1\\v_2\end{pmatrix}=\begin{pmatrix}0\\0\end{pmatrix}
$$

（$\lambda I$ は対角に $\lambda$ が並ぶ行列なので、$A-\lambda I$ は、$A$ の対角の2つの数から $\lambda$ を引いたものです。）これを2つの式で書くと、

$$
(a-\lambda)v_1+bv_2=0,\qquad cv_1+(d-\lambda)v_2=0
$$

です。$v_1=v_2=0$ はいつでも解ですが、それでは向きがありません。$\mathbf v=0$ ではない解を持つ条件を求めます（ここでは $b\neq0$ とします）。1つ目の式から $v_2=-(a-\lambda)v_1/b$ を出して2つ目に入れると、

$$
cv_1-\frac{(a-\lambda)(d-\lambda)}{b}\,v_1=0
\quad\Longrightarrow\quad
\frac{bc-(a-\lambda)(d-\lambda)}{b}\,v_1=0
$$

となります。$v_1=0$ だと $v_2=0$ にもなってしまうので、$v_1\neq0$ です。すると、分数の分子がゼロ、つまり

$$
(a-\lambda)(d-\lambda)-bc=0
$$

でなければなりません。これが、ゼロでない $\mathbf v$ がある条件です（このとき、2つの式は同じことを言う式になり、$v_1$ と $v_2$ の比だけが決まります）。この $\lambda$ の2次方程式を**特性方程式**といいます。$A=\begin{pmatrix}2&1\\1&2\end{pmatrix}$ なら、

$$
(2-\lambda)^2-1=0\ \Longrightarrow\ \lambda^2-4\lambda+3=0\ \Longrightarrow\ \lambda=1,\ 3
$$

です。固有ベクトルは、各 $\lambda$ を $(a-\lambda)v_1+bv_2=0$ に入れて決めます。$\lambda=3$ なら $-v_1+v_2=0$ で $v_1=v_2$、つまり $(1,1)$ の向き。$\lambda=1$ なら $v_1+v_2=0$ で $(1,-1)$ の向きです。向きだけが決まるので、長さは自由です。SymPy で確かめます。

```python
lam = sp.symbols("lambda")
A_sym = sp.Matrix([[2, 1], [1, 2]])
# .det() は「行列式」を計算する。2×2 では (a-λ)(d-λ) - bc で、特性方程式の左辺そのもの
char_poly = (A_sym - lam * sp.eye(2)).det()
print("特性方程式の左辺：", sp.expand(char_poly))
print("固有値：", sp.solve(char_poly, lam))
print("SymPy の固有ベクトル（固有値、重なり、ベクトル）：", A_sym.eigenvects())
```

次に、これを NumPy で出します。**対称行列**には `np.linalg.eigh` を使います（名前の h は、複素数の行列にもある「エルミート」の頭文字で、実数の対称行列も含みます）。対称行列は、固有値が実数になり、固有ベクトルが互いに直角になるという、よい性質を持っていて、`eigh` はそれを使って、速く正確に求めます。おもりの質量がすべて同じなら、連成振動の $K$ は、作用・反作用のために対称です（質量が違うときは、この回の最後で扱います）。

```python
eigenvalues, eigenvectors = np.linalg.eigh(A)
print("固有値（小さい順）：", eigenvalues)
print("固有ベクトル（各列が1つの固有ベクトル、長さ 1）：\n", eigenvectors)

# 確かめ：A v = λ v になっているか（列 i が固有値 i のベクトル）
for i in range(2):
    v = eigenvectors[:, i]
    print(f"固有値 {eigenvalues[i]:.1f}：A @ v = {A @ v}、λ v = {eigenvalues[i] * v}")
print("2つの固有ベクトルの内積（直角なら 0）：", eigenvectors[:, 0] @ eigenvectors[:, 1])
```

固有値は 1 と 3 で、手で出した値と同じです。固有ベクトルは、長さが 1 になるように $(1,1)/\sqrt2\approx(0.707,0.707)$ の形で返ってきます（向きの正負は、プログラムの都合で決まるので、$-\mathbf v$ が返ることもあります。$-\mathbf v$ も固有ベクトルです）。2つの固有ベクトルの内積は 0 で、直角です。

## 固有値が $\omega^2$、固有ベクトルが揺れ方

連成振動の運動方程式 $\ddot{\mathbf x}=-K\mathbf x$ に戻ります。次の形の解を探します。

$$
\mathbf x(t)=\mathbf v\cos(\omega t+\varphi)
$$

形は決まったベクトル $\mathbf v$ のままで、時間とともに全体が単振動をする、つまり「**すべてのおもりが同じ角振動数で、同時に最大・同時にゼロになる**」揺れ方です。これを方程式に入れると、$\ddot{\mathbf x}=-\omega^2\mathbf v\cos(\omega t+\varphi)$、$-K\mathbf x=-K\mathbf v\cos(\omega t+\varphi)$ なので、

$$
K\mathbf v=\omega^2\mathbf v
$$

となります。これは、**$\mathbf v$ が $K$ の固有ベクトルで、固有値が $\omega^2$** ということです。つまり、

- 固有値 $\lambda$ の平方根 $\omega=\sqrt\lambda$ が、その揺れ方の角振動数
- 固有ベクトル $\mathbf v$ が、その揺れ方の形（各おもりの揺れの比と向き）

です。このような揺れ方を**基準振動**（ノーマルモード）といいます。この回の系のように、ばねや重力が、どの向きにずらしても物を元に戻す向きにはたらくとき、$K$ の固有値は正になり、$\omega=\sqrt\lambda$ が実数の角振動数になります（壁にも地面にもつながっていない系では、全体がそのまま動く、固有値 0 の揺れ方も出ます）。実際に、第6回の $K$ で計算します。

```python
lam_K, V = np.linalg.eigh(K)          # 固有値（1/s^2、小さい順）と、固有ベクトル（各列）
omega = np.sqrt(lam_K)                # 角振動数 [rad/s]
for i in range(2):
    v = V[:, i] * np.sign(V[0, i])    # 向きの正負をそろえる（第1成分が正になるように）
    print(f"揺れ方 {i + 1}：固有値 {lam_K[i]:.4f} 1/s^2、ω = {omega[i]:.4f} rad/s、周期 {2 * np.pi / omega[i]:.4f} s、形 v = {v}")

# 第6回「2つの振り子をばねでつなぐ（連成振動）」の答え
print(f"\n第6回の答え：ω1 = sqrt(g/L) = {np.sqrt(g / L):.4f} rad/s、ω2 = sqrt(g/L + 2k/m) = {np.sqrt(g / L + 2 * k / m):.4f} rad/s")
```

固有値は 9.807 と 13.807 [1/s²] で、$\omega=3.1316$ と $3.7157$ rad/s です。形は $(0.707,\,0.707)$（同じ向き）と $(0.707,\,-0.707)$（逆向き）になりました。第6回「2つの振り子をばねでつなぐ（連成振動）」で足し算・引き算から出した、$\omega_1=\sqrt{g/L}=3.1316$ rad/s（同相）、$\omega_2=\sqrt{g/L+2k/m}=3.7157$ rad/s（逆相）と同じです。足し算・引き算で見つけた $s=x_1+x_2$、$d=x_1-x_2$ は、固有ベクトルの形 $(1,1)$、$(1,-1)$ で、行列の方法は、それを**自動で見つけてくれた**のです。$K$ の固有値を手で出すと、特性方程式は $(a+b-\lambda)^2-b^2=0$ で、$\lambda=a+b\pm b$、つまり $a$ と $a+2b$（$a=g/L$、$b=k/m$）です。これが $\omega_1^2$ と $\omega_2^2$ です。

### 揺れ方の形を図で見る

2つの揺れ方を、おもりの位置の「棒グラフ」で見ましょう。棒の向きと高さが、揺れの最大のときの、おもりの動く向きと大きさです。

```python
fig, axes = plt.subplots(1, 2, figsize=(9, 3))
names = ["揺れ方 1（同相）", "揺れ方 2（逆相）"]
for i, ax in enumerate(axes):
    v = V[:, i] * np.sign(V[0, i])
    ax.bar([1, 2], v, color=["tab:blue", "tab:orange"])
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks([1, 2], ["おもり1", "おもり2"])
    ax.set_ylim(-1, 1)
    ax.set_ylabel("揺れの形（長さ 1 に規格化）")
    ax.set_title(f"{names[i]}：ω = {omega[i]:.3f} rad/s")
plt.show()
```

## 一般の初期条件：揺れ方の足し合わせで解く

どんな初期条件でも解けることを確かめます。$K$ は対称なので、固有ベクトルは互いに直角で、長さ 1 に直したものを $\mathbf v_1,\mathbf v_2$ とします。どんなベクトルも $\mathbf x=q_1\mathbf v_1+q_2\mathbf v_2$ の形に書けるので、運動を

$$
\mathbf x(t)=q_1(t)\,\mathbf v_1+q_2(t)\,\mathbf v_2
$$

と表します。$K$ を掛けると $K\mathbf x=\lambda_1q_1\mathbf v_1+\lambda_2q_2\mathbf v_2$ です。運動方程式の両辺を $\mathbf v_1$ との内積にすると、直角（$\mathbf v_1\cdot\mathbf v_2=0$）なので、$\mathbf v_2$ の項が消えて、

$$
\ddot q_1=-\lambda_1q_1=-\omega_1^2q_1,\qquad\ddot q_2=-\omega_2^2q_2
$$

となります。揺れ方ごとに**独立な単振動**に分かれました。これが、第6回の $s$ と $d$ にあたるものです。$q_n(0)=\mathbf v_n\cdot\mathbf x(0)$、$\dot q_n(0)=\mathbf v_n\cdot\dot{\mathbf x}(0)$ なので、第2回「単振動を式で解く（数学：三角関数と複素数で表す）」の解を使って、

$$
\mathbf x(t)=\sum_n\Bigl[(\mathbf v_n\cdot\mathbf x_0)\cos\omega_nt+\frac{\mathbf v_n\cdot\mathbf u_0}{\omega_n}\sin\omega_nt\Bigr]\mathbf v_n
$$

です（$\mathbf x_0$ は最初の位置、$\mathbf u_0$ は最初の速度）。行列で書くと、$V$ の転置 `V.T`（行と列を入れ替えた行列。$V$ の列だった固有ベクトルが、行に並びます）を掛けると、各固有ベクトルとの内積が一度に出ます。これを関数にして、`solve_ivp` と比べます。最初の位置は、おもり1が 30 mm、おもり2が 10 mm、最初の速度は、おもり2だけが 20 mm/s の値にします（作った値です）。

```python
def modal_solution(K, x0, u0, t):
    """x'' = -K x の解を、固有値・固有ベクトルの足し合わせで作る。
    x0：最初の位置、u0：最初の速度、t：時刻の配列。戻り値は (成分の数, 時刻の数) の配列"""
    lam_, V_ = np.linalg.eigh(K)
    w_ = np.sqrt(lam_)                       # 各揺れ方の角振動数 [rad/s]
    c = V_.T @ x0                            # 各揺れ方の、最初の位置の成分
    d = (V_.T @ u0) / w_                     # 各揺れ方の、最初の速度の成分（÷ω）
    # c[:, None] は、c を縦1列に並べ直す書き方。時刻の配列 t と掛けると (揺れ方の数, 時刻の数) の表になる
    q = c[:, None] * np.cos(w_[:, None] * t) + d[:, None] * np.sin(w_[:, None] * t)   # 各揺れ方の単振動
    return V_ @ q                            # 揺れ方の形 v_n を掛けて足す

x0 = np.array([0.030, 0.010])               # 最初の位置 [m]
u0 = np.array([0.0, 0.020])                 # 最初の速度 [m/s]
t = np.linspace(0, 20, 2001)

x_modes = modal_solution(K, x0, u0, t)

def rhs(t, y):
    """y = [x1, x2, v1, v2]。x'' = -K x を 1 階の形にしたもの"""
    return np.concatenate([y[2:], -K @ y[:2]])

sol = solve_ivp(rhs, [0, 20], np.concatenate([x0, u0]), t_eval=t, rtol=1e-10, atol=1e-12)
print(f"揺れ方の足し合わせと solve_ivp の差の最大 = {np.max(np.abs(sol.y[:2] - x_modes)):.1e} m")

fig, ax = plt.subplots(figsize=(9, 3.5))
ax.plot(t, sol.y[0] * 1000, label="x1（solve_ivp）")
ax.plot(t, sol.y[1] * 1000, label="x2（solve_ivp）")
ax.plot(t, x_modes[0] * 1000, "k:", lw=1.5, label="揺れ方の足し合わせ（x1, x2）")
ax.plot(t, x_modes[1] * 1000, "k:", lw=1.5)
ax.set_xlabel("時間 t [s]")
ax.set_ylabel("位置 [mm]")
ax.legend(loc="upper right", ncol=3)
ax.grid(True)
plt.show()
```

2つの方法の差は $10^{-11}$ m ほどで（`solve_ivp` の許容誤差 `rtol=1e-10` に見合う小ささです）、グラフでは点線が実線に重なって見えます。`solve_ivp` は、時間を細かく区切って少しずつ解く方法で、この方法は**式で一度に解いた結果**です。第6回「2つの振り子をばねでつなぐ（連成振動）」で見たように、`solve_ivp` は `rtol` を小さくするほど正確になるので、式で解いた結果との差が $10^{-11}$ m ほどまで小さくなったことは、2つの計算がどちらも正しいことの確認になります。

この方法の良いところは、おもりが何個になっても同じ手順で解けることです。必要なのは、$K$ を作ることと、`eigh` を1回呼ぶことだけです。

### やってみよう

`x0` を `np.array([0.020, 0.020])`（2つとも同じ向きに同じだけ）、`u0` を `np.array([0.0, 0.0])` に変えて動かし、2つのおもりがいつまでも同じ動きを続けることを確かめましょう。次に、`x0` を `[0.020, -0.020]` にして、角振動数がどちらの揺れ方のものになるかを見てください。第6回の「どちらか1つの揺れ方だけで始めれば、その揺れ方のまま続く」ことが、`modal_solution` でも見えます。

## 3つのおもりをつなぐと、揺れ方が3つ出る

おもりが3つになると、足し算・引き算では手に負えませんが、行列の方法なら同じ手順です。次の系を考えます。

```text
壁 ─ばね─ おもり1 ─ばね─ おもり2 ─ばね─ おもり3 ─ばね─ 壁
```

同じ質量 $m$ [kg] のおもり3つを、同じばね定数 $k$ [N/m] のばね4本で、壁と壁のあいだにつなぎ、なめらかな水平面の上を横（ばねの向き）に動くとします。$x_1,x_2,x_3$ を、つり合いの位置からのずれ（右向きを正）とします。両端の壁のばねは、おもり1とおもり3だけに力を与えます。各おもりにはたらく力は、両側のばねの伸びで決まるので、

$$
m\ddot x_1=-kx_1+k(x_2-x_1),\quad
m\ddot x_2=-k(x_2-x_1)+k(x_3-x_2),\quad
m\ddot x_3=-k(x_3-x_2)-kx_3
$$

です。整理すると、$\ddot x_1=\frac km(-2x_1+x_2)$、$\ddot x_2=\frac km(x_1-2x_2+x_3)$、$\ddot x_3=\frac km(x_2-2x_3)$ で、行列で書くと

$$
\ddot{\mathbf x}=-K\mathbf x,\qquad K=\frac km\begin{pmatrix}2&-1&0\\-1&2&-1\\0&-1&2\end{pmatrix}
$$

です。対角成分の 2 は、おもりを動かすと両側のばねが効くこと、すぐ横の成分の $-1$ は、となりのおもりの影響です。ここでは $m=0.50$ kg、$k=2.0$ N/m とします（$k/m=4.0\ \mathrm{1/s^2}$、作った値です）。

```python
N = 3
m3 = 0.50                    # おもりの質量 [kg]
k3 = 2.0                     # ばね定数 [N/m]
w0 = np.sqrt(k3 / m3)        # 基準にする角振動数 sqrt(k/m) = 2 rad/s

# 対角が 2、すぐ横が -1 の行列（np.eye(N, k=1) は、1 つ右上の斜めに 1 を並べた行列）
K3 = (k3 / m3) * (2 * np.eye(N) - np.eye(N, k=1) - np.eye(N, k=-1))
print(K3)

lam3, V3 = np.linalg.eigh(K3)
omega3 = np.sqrt(lam3)
for i in range(N):
    v = V3[:, i] * np.sign(V3[np.argmax(np.abs(V3[:, i])), i])   # いちばん大きい成分が正になる向きにそろえる
    print(f"揺れ方 {i + 1}：ω = {omega3[i]:.4f} rad/s（周期 {2 * np.pi / omega3[i]:.3f} s）、形 = {np.round(v, 3)}")
```

3つの揺れ方が出ます。角振動数は 1.531、2.828、3.696 rad/s です。形は、小さいほうから順に、おおよそ次のとおりです。

- 揺れ方 1：$(0.5,\,0.707,\,0.5)$。3つとも同じ向き、真ん中が一番大きい
- 揺れ方 2：$(0.707,\,0,\,-0.707)$。両端が逆向き、真ん中は動かない
- 揺れ方 3：$(-0.5,\,0.707,\,-0.5)$。となりどうしが逆向き（交互）

（コードでは、いちばん大きい成分が正になる向きにそろえています。全体の符号を変えた $(0.5,\,-0.707,\,0.5)$ も同じ揺れ方です。）

揺れが速くなる（$\omega$ が大きい）ほど、形の「うねり」が細かくなっていくのが分かります。第6回のばねで言えば、同じ向きに動く揺れ方は、ばねがあまり伸び縮みしないので遅く、となりどうしが逆に動く揺れ方は、ばねが大きく伸び縮みするので速いのです。

### 形のグラフ：正弦波に近い

揺れ方の形を、グラフにします。壁の位置を 0 と 4 として、おもりを 1、2、3 の位置に並べ、壁での値は 0 と考えて描きます。重ねる曲線は、$\sin\bigl(n\pi\,j/4\bigr)$（$n=1,2,3$ が揺れ方の番号、$j$ が位置）で、壁の間隔に半波長が $n$ 個入る正弦波です。

```python
j = np.arange(1, N + 1)                 # おもりの位置（となりどうしの間隔を 1 として 1, 2, 3）
xs = np.linspace(0, N + 1, 200)         # 曲線を描くための細かい位置

fig, axes = plt.subplots(1, 3, figsize=(12, 3.2), sharey=True)
for i, ax in enumerate(axes):
    v = V3[:, i] * np.sign(V3[np.argmax(np.abs(V3[:, i])), i])
    # np.r_[...] は、数や配列を1本の配列につなぐ書き方。両端に壁（ずれ 0）の点を足している
    ax.plot(np.r_[0, j, N + 1], np.r_[0, v, 0], "o-", label="揺れ方の形（固有ベクトル）")
    # 比べる正弦波。大きさは、いちばん大きい成分の位置で合わせる
    wave = np.sin((i + 1) * np.pi * xs / (N + 1))
    scale = v[np.argmax(np.abs(v))] / np.sin((i + 1) * np.pi * j[np.argmax(np.abs(v))] / (N + 1))
    ax.plot(xs, scale * wave, "--", color="gray", label=f"正弦波 sin({i + 1}πj/4)")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("位置 j（0 と 4 が壁）")
    ax.set_title(f"揺れ方 {i + 1}：ω = {omega3[i]:.3f} rad/s")
    ax.legend(loc="lower center", fontsize=7)
axes[0].set_ylabel("各おもりの揺れの形")
plt.show()

# 形が正弦波そのものかを数で確かめる：v_j = sqrt(2/(N+1)) sin(nπ j/(N+1)) になっているか
for i in range(N):
    v = V3[:, i] * np.sign(V3[np.argmax(np.abs(V3[:, i])), i])
    sine = np.sqrt(2 / (N + 1)) * np.sin((i + 1) * np.pi * j / (N + 1))
    sine = sine * np.sign(sine[np.argmax(np.abs(sine))])
    print(f"揺れ方 {i + 1}：固有ベクトルと正弦波の差の最大 = {np.max(np.abs(v - sine)):.1e}")
```

どの揺れ方も、おもりの位置を結んだ折れ線が、正弦波の上にぴったり乗ります。数でも、固有ベクトルは $\sqrt{2/4}\,\sin(n\pi j/4)$ と同じです（差は $10^{-16}$ ほどで、コンピューターの丸め誤差です）。3つのおもりの揺れ方の形は、正弦波を3点で取り出したものでした。

角振動数のほうも、きれいな式で表せます。$\omega_n=2\sqrt{k/m}\,\sin\dfrac{n\pi}{2(N+1)}$ です（この回では結果だけ使い、導出は省きます。$N=3$ なら $n=1,2,3$ を入れて、上の3つの値になることを下のコードで確かめます）。

```python
n = np.arange(1, N + 1)
omega_formula = 2 * w0 * np.sin(n * np.pi / (2 * (N + 1)))
print("eigh の ω [rad/s]：", np.round(omega3, 4))
print("公式の ω [rad/s]：", np.round(omega_formula, 4))
```

2つは一致します。おもりが増えるほど、揺れ方は増え、形は滑らかな正弦波に近づいていきます。おもりをたくさんつなぐと、揺れ方の形が連続の正弦波になる、というのが、次の第8回「たくさんのおもりをつなぐと波になる」の話です。

### 3つのおもりを揺らして、揺れ方に分ける

おもり1だけを 20 mm 引いて放します。`modal_solution` で解き、`solve_ivp` と比べます。最初の位置を揺れ方に分けた大きさ $q_n(0)$ も見ます。

```python
x0_3 = np.array([0.020, 0.0, 0.0])           # おもり1だけを 20 mm 引く [m]
u0_3 = np.zeros(3)
t3 = np.linspace(0, 12, 1201)

x_modes3 = modal_solution(K3, x0_3, u0_3, t3)
sol3 = solve_ivp(lambda tt, y: np.concatenate([y[3:], -K3 @ y[:3]]), [0, 12],
                 np.concatenate([x0_3, u0_3]), t_eval=t3, rtol=1e-10, atol=1e-12)
print(f"揺れ方の足し合わせと solve_ivp の差の最大 = {np.max(np.abs(sol3.y[:3] - x_modes3)):.1e} m")
print("各揺れ方の最初の大きさ（V.T @ x0）[mm]：", np.round(V3.T @ x0_3 * 1000, 2))

fig, ax = plt.subplots(figsize=(9, 3.5))
for i in range(N):
    ax.plot(t3, sol3.y[i] * 1000, label=f"おもり{i + 1}")
ax.set_xlabel("時間 t [s]")
ax.set_ylabel("位置 [mm]")
ax.legend(loc="upper right", ncol=3)
ax.grid(True)
plt.show()
```

差は $10^{-11}$ m ほどです。各揺れ方の最初の大きさは、$(-10,\ 14.1,\ -10)$ mm のような値です（符号は固有ベクトルの向きの取り方で決まります）。1つのおもりだけを引いた単純な始め方も、3つの揺れ方が混ざったもので、それぞれが別の角振動数で揺れるために、揺れが複雑に見えます。

### やってみよう

`x0_3` を、揺れ方 2 の形 `V3[:, 1] * 0.020`（20 mm の大きさ）に変えて動かしてみましょう。すべてのおもりが、同じ角振動数 2.828 rad/s で、真ん中のおもりだけが止まったまま揺れ続けることを確かめてください。

## おもりの質量が違うとき（一般化固有値問題）

おもりの質量が違うと、運動方程式は $M\ddot{\mathbf x}=-K_s\mathbf x$ になります（$M$ は各おもりの質量を対角に並べた行列、$K_s$ はばねの力の行列、単位は N/m）。両辺に $M^{-1}$ を掛けて（1行目を $m_1$ で、2行目を $m_2$ で割ることです）$\ddot{\mathbf x}=-M^{-1}K_s\mathbf x$ とすると、行列が対称でなくなって `eigh` が使えません。そこで、次の形の固有値問題として直接解きます。

$$
K_s\mathbf v=\lambda M\mathbf v,\qquad\lambda=\omega^2
$$

これを**一般化固有値問題**といいます（$M$ が単位行列なら、ふつうの固有値問題です）。SciPy には、そのまま解く関数 `scipy.linalg.eigh(K_s, M)` があります。この回では、結果と使い方だけを示し、数学的な詳しい説明はしません。次の値で確かめます（作った値です）。壁 ─ ばね（2 N/m）─ おもり1（1 kg）─ ばね（1 N/m）─ おもり2（2 kg）の系です。

```python
from scipy.linalg import eigh as eigh_general      # 一般化固有値問題を解ける eigh

M = np.diag([1.0, 2.0])                    # 質量の行列 [kg]
Ks = np.array([[3.0, -1.0],
               [-1.0, 1.0]])               # ばねの力の行列 [N/m]（壁のばね 2 + 間のばね 1、間のばね 1）
lam_g, V_g = eigh_general(Ks, M)
print("ω [rad/s]：", np.round(np.sqrt(lam_g), 4))
for i in range(2):
    v = V_g[:, i]
    print(f"揺れ方 {i + 1}：Ks v = {Ks @ v}、λ M v = {lam_g[i] * (M @ v)}")
```

$K_s\mathbf v=\lambda M\mathbf v$ が成り立っています（2つの角振動数は 0.560 と 1.785 rad/s です）。質量が違うと、揺れ方の形、つまり各おもりの揺れの大きさの比も変わります（この例では、$\omega$ が小さいほうの揺れ方で、重いおもり2がおもり1の約 2.7 倍の大きさで、同じ向きに動きます）。固有ベクトルが「直角」になるのも、普通の内積ではなく、質量で重みを付けた内積 $\mathbf v_i^{\mathsf T}M\mathbf v_j=0$ の意味に変わります。

## 実例：身のまわりの揺れ方

### 建物の揺れ方

地震のときの建物は、各階が質量、柱が（横に曲がる）ばねの役を果たす、おもりとばねの連なりとして考えられます。3階建ての建物で、床がおもり（各階 $m=1.0\times10^5$ kg）、各階の柱がばね（横方向のばね定数 $k=2.0\times10^8$ N/m）、1階は地面につながり、一番上は自由な端とします。これは、上で調べた系の、一方の壁を地面に、もう一方の端を自由にしたものです（数値は、考え方を見るための作った値です）。

```python
mb, kb = 1.0e5, 2.0e8                         # 各階の質量 [kg]、各階の柱の横方向のばね定数 [N/m]
Kb = (kb / mb) * np.array([[2.0, -1.0, 0.0],
                           [-1.0, 2.0, -1.0],
                           [0.0, -1.0, 1.0]])   # 最上階は自由端なので、右下は 1
lam_b, V_b = np.linalg.eigh(Kb)
for i in range(3):
    v = V_b[:, i] * np.sign(V_b[-1, i])       # 最上階が正になる向きにそろえる
    print(f"{i + 1} 次の揺れ方：周期 {2 * np.pi / np.sqrt(lam_b[i]):.2f} s、形（1階, 2階, 3階）= {np.round(v, 2)}")
```

最も遅い**1次**の揺れ方は、周期が約 0.32 s で、全部の階が同じ向きに揺れ、上の階ほど大きく揺れます。**2次**は周期約 0.11 s で、上の階と下の階が逆向きになります（2階と3階のあいだに、動かない所があります）。**3次**は周期約 0.08 s で、さらに細かく、階ごとに向きが変わります。第5回「外から揺らす振動と共振」で見た、建物の固有周期の大まかな目安「階数 × 0.1 秒」（3階建てで約 0.3 s。構造や建物によってかなり違う概数です）と、1次の周期は同じくらいになるように値を選んであります。地震の揺れの周期が、建物の1次の周期に近いと、第5回で見た共振で、揺れが大きく成長します。

### 分子の揺れ方

分子の中の原子どうしは、ばねのような力でつながっていて、揺れ方が分かれます。水分子 H$_2$O（3つの原子）は、気体では、おおよそ 3657 cm$^{-1}$（対称伸縮）、1595 cm$^{-1}$（折れ曲がり）、3756 cm$^{-1}$（逆対称伸縮）の3つの基準振動を持ちます（cm$^{-1}$ は波数で、1 cm あたりの波の数です。赤外線の吸収の位置として測れます）。分子の揺れ方も、行列の固有値問題として計算されます。

### ギターの胴

アコースティックギターの胴では、箱の中の空気の共鳴（胴の穴を出入りする空気の振動）と、表の板の共鳴が連成して、低い音のほうに2つの揺れ方ができます。ギターでは、およそ 100 Hz 前後と 200 Hz 前後にあることが多く、これがギターの低い音の響きに効いています（楽器によって、値はかなりちがいます）。つながったために、2つの揺れ方の振動数は、空気だけ・板だけのときの値から、たがいに離れる向きにずれます。

## 例題

### 例題1

行列 $A=\begin{pmatrix}4&1\\1&4\end{pmatrix}$ の固有値を、特性方程式 $(4-\lambda)^2-1=0$ を解いて手で求めましょう。次に `np.linalg.eigh` で求めて比べ、各固有ベクトルについて $A\mathbf v=\lambda\mathbf v$ が成り立つことを、コードで確かめましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。2×2 の対称行列の固有値を、特性方程式から手で求める手順を知りたいです。」

### 例題2

同じ2つの振り子（$L=0.50$ m、$m=0.20$ kg）を、ばね定数 $k=0.80$ N/m のばねでつなぎます（第6回の例題1と同じ値です）。$K$ を作って `eigh` で $\omega_1$、$\omega_2$ を求め、第6回の例題1の答え（4.429 rad/s と 5.255 rad/s）と比べましょう。次に、おもり1を 20 mm 引いて放し（初速度 0）、`modal_solution`（本文の関数）で 0〜10 秒の $x_1$ を求めて、`solve_ivp` と比べましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。2つのおもりの連成振動の運動方程式 x'' = -K x の行列 K を、振り子の g/L とばねの k/m から組み立てる方法を知りたいです。」

### 例題3

おもりを4つつないだ系（壁 ─ おもり1〜4 ─ 壁、$m=0.50$ kg、$k=2.0$ N/m、本文の3つの系と同じつなぎ方）で、`eigh` で4つの角振動数を求め、公式 $\omega_n=2\sqrt{k/m}\sin\dfrac{n\pi}{2(N+1)}$（$N=4$）と比べましょう。また、4つの揺れ方の形を、本文と同じ方法でグラフにし、正弦波 $\sin(n\pi j/5)$ に乗ることを確かめましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。対角が 2、すぐ横が -1 の N×N の行列を np.eye を使って作る方法を知りたいです。」

## この回のポイント

- 連成振動の運動方程式は $\ddot{\mathbf x}=-K\mathbf x$ と書ける（質量が同じなら $K$ は対称行列）。$K\mathbf v=\lambda\mathbf v$ を満たす固有ベクトル $\mathbf v$ は、すべてのおもりが同じ角振動数 $\omega=\sqrt\lambda$ で揺れる「揺れ方（基準振動）」の形を表す。2×2 なら特性方程式（2次方程式）で手で、一般には `np.linalg.eigh` で求める。第6回の同相・逆相は、この方法の特別な場合
- 一般の初期条件は、揺れ方ごとの単振動の足し合わせ $\mathbf x(t)=\sum_n[\,(\mathbf v_n\cdot\mathbf x_0)\cos\omega_nt+\dots]\mathbf v_n$ で解け、`solve_ivp` と一致する。おもりが増えても手順は同じ（$K$ を作って `eigh` を1回）。質量が違うときは一般化固有値問題 $K_s\mathbf v=\lambda M\mathbf v$（`scipy.linalg.eigh(K_s, M)`）になる
- 壁のあいだに3つのおもりをつなぐと、3つの揺れ方が出て、形は正弦波を3点で取り出したもの。ωが大きいほど波の数（うねり）が増える。建物、分子、楽器の揺れ方も、同じ道具で調べられる。おもりをたくさんつなぐと波になる話は、第8回「たくさんのおもりをつなぐと波になる」へ続く

## 解答

### 例題1の解答

```python
A1 = np.array([[4.0, 1.0],
               [1.0, 4.0]])
# 手で：(4-λ)^2 = 1 → 4-λ = ±1 → λ = 3, 5
ev, evec = np.linalg.eigh(A1)
print("eigh の固有値：", ev)                       # [3, 5]
for i in range(2):
    v = evec[:, i]
    print(f"λ = {ev[i]:.1f}：A v = {A1 @ v}、λ v = {ev[i] * v}、一致：{np.allclose(A1 @ v, ev[i] * v)}")
```

$(4-\lambda)^2-1=0$ から $4-\lambda=\pm1$、つまり $\lambda=3$ と $5$ です。`eigh` の結果も 3 と 5 です。固有ベクトルは、$\lambda=5$ が $(1,1)/\sqrt2$、$\lambda=3$ が $(1,-1)/\sqrt2$ の向きで、どちらも $A\mathbf v=\lambda\mathbf v$ が成り立ちます（`allclose` が `True`）。

### 例題2の解答

```python
L2, m2, k2 = 0.50, 0.20, 0.80
K2 = np.array([[g / L2 + k2 / m2, -k2 / m2],
               [-k2 / m2, g / L2 + k2 / m2]])
lam2, _ = np.linalg.eigh(K2)
print("ω [rad/s]：", np.sqrt(lam2))                  # 4.429, 5.255

x0_2 = np.array([0.020, 0.0])
u0_2 = np.zeros(2)
t2 = np.linspace(0, 10, 1001)
x_mode = modal_solution(K2, x0_2, u0_2, t2)
sol2 = solve_ivp(lambda tt, y: np.concatenate([y[2:], -K2 @ y[:2]]), [0, 10],
                 np.concatenate([x0_2, u0_2]), t_eval=t2, rtol=1e-10, atol=1e-12)
print(f"x1 の差の最大 = {np.max(np.abs(sol2.y[0] - x_mode[0])):.1e} m")
```

$K$ の対角は $g/L+k/m=19.613+4=23.613$ 1/s²、非対角は $-k/m=-4$ 1/s² で、固有値は $19.613$ と $27.613$ 1/s²、$\omega=4.429$ と $5.255$ rad/s です。第6回の例題1の答えと同じです。式で解いた結果と `solve_ivp` の差は $10^{-11}$ m ほどです。

### 例題3の解答

```python
N4 = 4
w04 = np.sqrt(2.0 / 0.50)                              # sqrt(k/m) = 2 rad/s
K4 = (2.0 / 0.50) * (2 * np.eye(N4) - np.eye(N4, k=1) - np.eye(N4, k=-1))
lam4, V4 = np.linalg.eigh(K4)
n4 = np.arange(1, N4 + 1)
print("eigh の ω：", np.round(np.sqrt(lam4), 4))
print("公式の ω ：", np.round(2 * w04 * np.sin(n4 * np.pi / (2 * (N4 + 1))), 4))

j4 = np.arange(1, N4 + 1)
xs4 = np.linspace(0, N4 + 1, 200)
fig, axes = plt.subplots(1, 4, figsize=(14, 3), sharey=True)
for i, ax in enumerate(axes):
    v = V4[:, i] * np.sign(V4[0, i])          # おもり1の成分が正になる向きにそろえる
    ax.plot(np.r_[0, j4, N4 + 1], np.r_[0, v, 0], "o-")
    sine = np.sqrt(2 / (N4 + 1)) * np.sin((i + 1) * np.pi * xs4 / (N4 + 1))
    ax.plot(xs4, sine, "--", color="gray")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("位置 j（0 と 5 が壁）")
    ax.set_title(f"揺れ方 {i + 1}")
axes[0].set_ylabel("揺れの形")
plt.show()
```

角振動数は 1.2361、2.3511、3.2361、3.8042 rad/s で、公式と一致します。形は、折れ曲がりの数が揺れ方の番号とともに増えていき、正弦波 $\sqrt{2/5}\sin(n\pi j/5)$ の上に乗ります（グラフの破線）。正弦波は、$j=1$ での値 $\sin(n\pi/5)$ がどの $n$ でも正なので、固有ベクトルのほうも、おもり1の成分が正になる向きにそろえて重ねました。

次の回：第8回「たくさんのおもりをつなぐと波になる」
