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

# 教材1「物理のための数学」第2部 第23回　固有値と固有ベクトル（向きを変えないベクトル）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/1_math/part2/23_eigenvalues.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

第22回「行列と連立一次方程式」では、行列を「ベクトルを別のベクトルに移す働き」として見ました。ほとんどのベクトルは、移ると向きが変わります。ところが、伸ばし縮めの行列では、$x$ 軸の上の矢印は、向きを変えずに長さだけが変わりました。この回では、そういう**向きを変えないベクトル**を、どんな行列でも探す方法を学びます。物理では、ばねでつながった物体の「揺れ方」を決める道具になります。

**この回でできるようになること**

- $A\vec v=\lambda\vec v$ の意味（向きを変えないベクトルと、その倍率）を、図で説明できる
- 2 行 2 列の行列の固有値と固有ベクトルを、特性方程式を解いて手で求め、`np.linalg.eig` と `np.linalg.eigh` で確かめられる
- 対称な行列では、固有値が実数で、固有ベクトルが直角になることを使える。回転の行列には、実数の固有ベクトルが無いことを説明できる
- ばねでつながった 2 つの物体の揺れ方（基準振動）を、固有値と固有ベクトルから求められる

**先に済ませておく回**：第22回「行列と連立一次方程式」（行列でベクトルを移すこと、行列式）、第12回「複素数と、指数関数と三角関数をつなぐ式（オイラーの公式）」（回転の節で複素数が出てきます）

```python
!pip install matplotlib-fontja
```

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib_fontja
import sympy as sp
from scipy.integrate import solve_ivp
```

## 向きを変えないベクトルを探す

行列 $A$ でベクトル $\vec v$ を移すと、ふつうは向きが変わります。ところが、**ある特別なベクトルは、移っても向きが変わらず、長さが何倍かになるだけ**です。式で書くと

$$
A\vec v=\lambda\vec v
$$

です（$\lambda$ は「ラムダ」と読む、ただの数です）。ゼロでないこのような $\vec v$ を**固有ベクトル**、倍率 $\lambda$ を**固有値**といいます。$\lambda$ が負なら向きが逆になりますが、同じ直線の上にはあります。ここでは、同じ直線の上にあることを「向きが変わらない」と呼ぶことにします。

実際に探してみましょう。行列

$$
A=\begin{pmatrix}3&1\\0&2\end{pmatrix}
$$

で、長さ 1 のベクトルを、向きを 15 度ずつ変えて 24 本移します。灰色が元のベクトル、赤が移った先です。

```python
A = np.array([[3.0, 1.0],
              [0.0, 2.0]])

angles = np.radians(np.arange(0, 360, 15))
vectors = np.array([np.cos(angles), np.sin(angles)])   # 列が 1 本ずつのベクトル
moved = A @ vectors

fig, ax = plt.subplots(figsize=(6, 6))
for i in range(vectors.shape[1]):
    ax.annotate("", xy=vectors[:, i], xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", color="gray", lw=1))
    ax.annotate("", xy=moved[:, i], xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", color="tab:red", lw=1, alpha=0.7))
ax.set_xlim(-4, 4)
ax.set_ylim(-4, 4)
ax.set_aspect("equal")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_title("灰色：元のベクトル　赤：A で移した先")
ax.grid(True, alpha=0.3)
plt.show()
```

ほとんどの矢印は、灰色から赤に変わるとき、向きが変わります。しかし、よく見ると、$x$ 軸の上の矢印（角度 $0$ 度と $180$ 度）は、向きが変わらずに 3 倍に伸びています。左上（$135$ 度）と右下（$315$ 度）にも、向きが変わらないものがありそうです。

目で探すだけでなく、数で探しましょう。ベクトル $\vec v$ と $A\vec v$ が同じ直線の上にあるとき、2 つのベクトルで作る平行四辺形の面積が $0$ になります（第8回「内積と外積」の外積、第22回の行列式と同じ考えです）。2 次元では、この面積（符号つき）は $v_x(A\vec v)_y-v_y(A\vec v)_x$ です。これを向きの関数としてグラフにして、$0$ になる所を探します。

```python
theta_fine = np.radians(np.linspace(0, 360, 721))
v_fine = np.array([np.cos(theta_fine), np.sin(theta_fine)])
Av_fine = A @ v_fine
area = v_fine[0] * Av_fine[1] - v_fine[1] * Av_fine[0]    # 平行四辺形の面積（符号つき）

fig, ax = plt.subplots(figsize=(7, 3.5))
ax.plot(np.degrees(theta_fine), area)
ax.axhline(0, color="k", lw=0.8)
ax.set_xlabel("ベクトルの向き [度]")
ax.set_ylabel("v と A v の作る面積")
ax.set_title("面積が 0 になる向きが、向きを変えないベクトル")
ax.set_xticks(range(0, 361, 45))
ax.grid(True, alpha=0.3)
plt.show()

# 面積の絶対値がほぼ 0 の向きを表示する
near_zero = np.degrees(theta_fine)[np.abs(area) < 0.005]
print("面積がほぼ 0 になる向き [度]：", np.unique(near_zero.round(0)))
```

$0$ 度、$135$ 度、$180$ 度、$315$ 度（と、一周した $360$ 度）で $0$ を横切ります。$0$ 度と $180$ 度は同じ直線（$x$ 軸）、$135$ 度と $315$ 度も同じ直線（$y=-x$）なので、向きを変えない**直線は 2 本**です。確かめましょう。

```python
v1 = np.array([1.0, 0.0])
v2 = np.array([-1.0, 1.0])      # 135 度の向き
print("A @ v1 =", A @ v1, "→ v1 の", (A @ v1)[0] / v1[0], "倍")
print("A @ v2 =", A @ v2, "→ v2 の", (A @ v2)[0] / v2[0], "倍")
```

$(1,\ 0)$ は $3$ 倍に、$(-1,\ 1)$ は $2$ 倍になります。固有ベクトルは $(1,\ 0)$ と $(-1,\ 1)$、固有値は $3$ と $2$ です。固有ベクトルは**向きだけが決まり、長さは自由**です（$2$ 倍しても、$-1$ 倍しても、やはり固有ベクトルです）。

### やってみよう

`A` の成分を、たとえば `[[2.0, 1.0], [1.0, 2.0]]` に変えて、2 つ目のグラフで面積が $0$ になる向きを読みましょう。どの向きが固有ベクトルか、$A\vec v$ を計算して確かめてください（上のコードの `v1`、`v2` を、読んだ向きに書き換えます。45 度の向きなら $(1,\ 1)$ です）。見終わったら、`A` を元の `[[3.0, 1.0], [0.0, 2.0]]` に戻して実行しておきます（あとの節でも使います）。

## 手で解く：特性方程式

向きを変えない向きを、グラフで探さなくても、式で求められます。$A\vec v=\lambda\vec v$ を、$I$（対角に $1$ が並ぶ単位行列、第22回）を使って

$$
(A-\lambda I)\vec v=\vec 0
$$

と書き直します（$\lambda\vec v=\lambda I\vec v$ だからです）。これは、「$A-\lambda I$ で移すと、ゼロでない $\vec v$ がゼロベクトルにつぶれる」という意味です。第22回で見たように、行列式が $0$ の行列は、平面を直線（すべての成分が $0$ の行列なら 1 点）につぶします。逆に、行列式が $0$ でなければ、$(A-\lambda I)\vec v=\vec 0$ の解はただ 1 つで、それは $\vec v=\vec 0$ です。つまり、ゼロでない $\vec v$ がつぶれるのは、行列式が $0$ のときだけです。したがって

$$
\det(A-\lambda I)=0
$$

が、固有値の条件になります。これを**特性方程式**といいます。2 行 2 列の $A=\begin{pmatrix}a&b\\c&d\end{pmatrix}$ では、

$$
\det\begin{pmatrix}a-\lambda&b\\c&d-\lambda\end{pmatrix}=(a-\lambda)(d-\lambda)-bc=\lambda^2-(a+d)\lambda+(ad-bc)=0
$$

という $\lambda$ の 2 次方程式です。$a+d$（対角成分の和）を**トレース**、$ad-bc$ は第22回の行列式で、

$$
\lambda^2-(\text{トレース})\,\lambda+(\text{行列式})=0
$$

と覚えられます。先ほどの $A=\begin{pmatrix}3&1\\0&2\end{pmatrix}$ では、トレースが $5$、行列式が $6$ なので

$$
\lambda^2-5\lambda+6=(\lambda-2)(\lambda-3)=0\quad\Longrightarrow\quad\lambda=2,\ 3
$$

で、図から読んだ倍率と一致します。固有ベクトルは、各 $\lambda$ を $(A-\lambda I)\vec v=\vec 0$ に入れて決めます。$\lambda=2$ なら

$$
\begin{pmatrix}1&1\\0&0\end{pmatrix}\begin{pmatrix}v_1\\v_2\end{pmatrix}=\begin{pmatrix}0\\0\end{pmatrix}\ \Longrightarrow\ v_1+v_2=0
$$

で、$(1,\ -1)$ の向きです（図の $135$ 度の向きと同じ直線です）。式が 1 本しか残らない（2 行目は $0=0$）ので、向きだけが決まります。$\lambda=3$ なら $\begin{pmatrix}0&1\\0&-1\end{pmatrix}$ で $v_2=0$、$(1,\ 0)$ の向きです。SymPy でも確かめます。

```python
lam = sp.symbols("lambda")
A_sym = sp.Matrix([[3, 1], [0, 2]])
char_poly = (A_sym - lam * sp.eye(2)).det()
print("特性方程式の左辺：", sp.expand(char_poly))
print("固有値：", sp.solve(char_poly, lam))
print("SymPy の答え（固有値、重なりの数、固有ベクトル）：")
for value, count, vecs in A_sym.eigenvects():
    print("  ", value, count, [list(v) for v in vecs])
```

なお、第13回「振動の式を解く（2階の線形微分方程式）」にも「特性方程式」が出てきました。名前は同じで、「形を仮定して、$\lambda$ だけの方程式に直す」という考え方も同じですが、あちらは微分方程式から、こちらは行列から作る方程式です。

### やってみよう

$A=\begin{pmatrix}2&1\\1&2\end{pmatrix}$ の特性方程式（トレース $4$、行列式 $3$）を手で解き、固有値と固有ベクトルを求めてみましょう。答えは、次の節の NumPy の結果と比べられます。

## NumPy で求める：`np.linalg.eig`

大きな行列では、手では解けません。`np.linalg.eig` が、固有値と固有ベクトルを一度に返します。

```python
eigenvalues, eigenvectors = np.linalg.eig(A)
# 実数の行列でも複素数の形で返ることがあるので、虚部が 0 のときは実数にする
eigenvalues = np.real_if_close(eigenvalues)
eigenvectors = np.real_if_close(eigenvectors)
print("固有値：", eigenvalues)
print("固有ベクトル（各列が 1 つの固有ベクトル、長さ 1）：\n", eigenvectors)

# 確かめ：A v = λ v になっているか
for i in range(2):
    v = eigenvectors[:, i]
    print(f"固有値 {eigenvalues[i]:.1f}：A @ v = {A @ v}、λ v = {eigenvalues[i] * v}")
```

読み方の注意が 3 つあります。

- 固有ベクトルは、**列**ごとに入っています（`eigenvectors[:, i]` が、`eigenvalues[i]` に対応するもの）
- 長さが 1 になるように調整されて返ります。$(-1,\ 1)$ の向きなら $(-0.707,\ 0.707)$ や $(0.707,\ -0.707)$ のどちらかで、符号は計算の都合で決まります。どちらも固有ベクトルです
- 固有値の並び順は決まっていません。小さい順に返るとは限りません

必ず、最後の確かめ（$A\vec v=\lambda\vec v$）をして、列の取り違えを防ぎましょう。

固有ベクトルは、行列の働きを「分けて」見るのに役立ちます。この $A$ では、どんなベクトルも、2 つの固有ベクトルの足し算で書けます。固有ベクトルの向きでは、$A$ は「伸ばし縮め」にすぎないので、

$$
\vec w=c_1\vec v_1+c_2\vec v_2\quad\Longrightarrow\quad A\vec w=c_1\lambda_1\vec v_1+c_2\lambda_2\vec v_2
$$

となります。複雑に見える働きが、2 つの向きの「それぞれの倍率」に分かれます。この分け方は、あとの基準振動でそのまま使います。

```python
w = np.array([2.0, 3.0])
# w = c1 v1 + c2 v2 の c1, c2 を、第22回の solve で求める（固有ベクトルを列に並べた行列を使う）
c = np.linalg.solve(eigenvectors, w)
print("展開の係数 c =", c)

Aw_direct = A @ w
Aw_by_modes = sum(c[i] * eigenvalues[i] * eigenvectors[:, i] for i in range(2))
print("A @ w（そのまま）    =", Aw_direct)
print("A @ w（分けて倍率）  =", Aw_by_modes)
```

### やってみよう

`w` を別のベクトルに変えて、同じ確かめをしてみましょう。`A` を `[[2.0, 1.0], [1.0, 2.0]]` に変えて、`eig` の結果を、前の節で手で求めた固有値・固有ベクトルと比べてみましょう（次の節で元の `A` を使うので、終わったら `[[3.0, 1.0], [0.0, 2.0]]` に戻して実行しておきます）。

## 対称な行列：`np.linalg.eigh`

右上と左下が同じ値の行列（**対称行列**、対角線について折り返すと重なる行列）には、特別な性質があります。物理に出てくる行列（ばねの $K$、慣性をまとめた行列）は、対称なことがよくあります（量子力学の測れる量の行列は、対称行列の複素数版の「エルミート行列」です）。この性質は、証明せず、結果だけ使います。

- **固有値はすべて実数**になる
- **異なる固有値に対応する固有ベクトルは、互いに直角**（内積が $0$）になる

試します。先ほどの $A$ は対称ではないので、固有ベクトルは直角になりません。対称な行列と比べます。

```python
S = np.array([[2.0, 1.0],
              [1.0, 2.0]])

val_A, vec_A = np.linalg.eig(A)
vec_A = np.real_if_close(vec_A)
print("A（対称でない）の固有ベクトルの内積：", vec_A[:, 0] @ vec_A[:, 1])

# 対称行列には eigh を使う（実数の固有値・直角な固有ベクトルを、速く確実に返す）
val_S, vec_S = np.linalg.eigh(S)
print("S（対称）の固有値（小さい順）：", val_S)
print("S の固有ベクトル（各列）：\n", vec_S)
print("S の固有ベクトルの内積：", vec_S[:, 0] @ vec_S[:, 1])
```

$A$ の固有ベクトルの内積は約 $-0.71$ で、直角ではありません。$S$ の固有ベクトルは $(1,\ -1)/\sqrt2$ と $(1,\ 1)/\sqrt2$（符号は返り方による）で、内積は $0$、固有値は $1$ と $3$ です。`np.linalg.eigh` は対称行列専用で、固有値が**小さい順**に並んで返ります。大きい行列でも試して、本当に直角になっているかを見ます（乱数は固定します）。

```python
rng = np.random.default_rng(0)
B = rng.normal(size=(4, 4))
B = B + B.T                          # 足し合わせて対称にする
val_B, vec_B = np.linalg.eigh(B)
print("固有値：", val_B.round(3))
print("V の転置 @ V（直角で長さ 1 なら単位行列）：\n", (vec_B.T @ vec_B).round(10))
```

`vec_B.T` は、行と列を入れ替えた行列（**転置**）です。`vec_B` の列は固有ベクトルなので、`vec_B.T` の行が固有ベクトルになり、積 `vec_B.T @ vec_B` の $i$ 行 $j$ 列は、$i$ 番目と $j$ 番目の固有ベクトルの内積です。結果が単位行列なので、異なる 2 本の内積は $0$（どの 2 本も直角）、自分自身との内積は $1$（長さが 1）と分かります。直角な固有ベクトルは、あとで「どれだけ含まれているか」を内積で取り出すのに使えます。

## 回転には、実数の固有ベクトルが無い

向きを変えないベクトルが、いつでもあるとは限りません。回転の行列（第22回）を考えます。

$$
R(\theta)=\begin{pmatrix}\cos\theta&-\sin\theta\\ \sin\theta&\cos\theta\end{pmatrix}
$$

どんなベクトルも $\theta$ だけ回るので、$\theta$ が $0$ 度でも $180$ 度でもなければ、向きを変えないベクトルはありません。`eig` はどうなるでしょうか。

```python
theta = np.radians(30)
R = np.array([[np.cos(theta), -np.sin(theta)],
              [np.sin(theta),  np.cos(theta)]])
val_R, vec_R = np.linalg.eig(R)
print("回転の固有値：", val_R)
print("cosθ ± i sinθ：", np.exp(1j * theta), np.exp(-1j * theta))
print("固有値の絶対値：", np.abs(val_R))
print("固有ベクトル：\n", vec_R.round(3))
```

固有値は $\cos30^\circ\pm i\sin30^\circ=e^{\pm i\theta}$（第12回のオイラーの公式）という**複素数**で、固有ベクトルにも虚数が入っています。実数の矢印としては存在しません。特性方程式で見ても、$\lambda^2-2\cos\theta\,\lambda+1=0$（トレース $2\cos\theta$、行列式 $1$）の判別式は $4\cos^2\theta-4=-4\sin^2\theta$ で、$\sin\theta\neq0$ なら負になり、実数の解がありません。固有値の絶対値が $1$ なのは、回転では長さが変わらないからです。

$0$ 度や $180$ 度では、$\sin\theta=0$ で、固有値は $1$（全部のベクトルが同じ向きのまま）か $-1$（全部のベクトルが逆向きになる）です。まとめると、

- 実数の行列でも、固有値は複素数になることがある（回転が代表）
- **対称行列なら、いつでも実数**になる。物理で「振動数の 2 乗」や「測れる値」を表す行列は対称（量子力学では、その複素数版のエルミート行列）なので、その値が実数になります

### やってみよう

`theta` を 90 度にして、固有値を見ましょう。$\pm i$ になるはずです（90 度回すと、2 回で 180 度、$i^2=-1$ だからです）。実部に出る $6\times10^{-17}$ くらいの小さな値は、計算の誤差で、$0$ と見なします。

## 実例：ばねでつながった 2 つの物体の基準振動

固有値と固有ベクトルが、物理で一番はっきり効く場面の 1 つが、連なった物体の振動です。摩擦のない水平な台の上で、質量 $m=0.50\ \mathrm{kg}$ の物体 2 つを、同じばね（ばね定数 $k=8.0\ \mathrm{N/m}$）3 本で、壁 － ばね － 物体 1 － ばね － 物体 2 － ばね － 壁 とつなぎます。つりあいの位置からの右向きの変位を $x_1,\ x_2$ [m] とします。

```text
 壁 ~~k~~ [m] ~~k~~ [m] ~~k~~ 壁
         x1        x2
```

物体 1 には、左のばね（$x_1$ だけ伸びて、力は $-kx_1$）と、真ん中のばね（伸びが $x_2-x_1$ で、力は $+k(x_2-x_1)$）の力がはたらきます。物体 2 には、真ん中のばね（$-k(x_2-x_1)$）と、右のばね（縮みが $x_2$ で、$-kx_2$）の力がはたらきます。

$$
m\ddot x_1=-2kx_1+kx_2,\qquad m\ddot x_2=kx_1-2kx_2
$$

行列で書くと、

$$
\begin{pmatrix}\ddot x_1\\ \ddot x_2\end{pmatrix}=-\frac km\begin{pmatrix}2&-1\\-1&2\end{pmatrix}\begin{pmatrix}x_1\\ x_2\end{pmatrix},\qquad\text{つまり}\quad\ddot{\vec x}=-K\vec x,\quad K=\frac km\begin{pmatrix}2&-1\\-1&2\end{pmatrix}
$$

です。$K$ の単位は、$(\mathrm{N/m})/\mathrm{kg}=\mathrm{1/s^2}$ で、$\ddot x$ と $x$ の比（$\mathrm{m/s^2}$ と m の比）と同じです。第22回の吊るしたばねの剛性行列と同じ形（対角が正、非対角が負の対称行列）です。

1 つのばねの振動 $\ddot x=-\omega^2x$ の $\omega^2$ が、ここでは行列 $K$ になっています。第13回で $e^{\lambda t}$ とおいたのと同じように、解の形を決めて式に入れます。**全部の物体が同じ角振動数 $\omega$ で、同時に最大になり、同時に $0$ になる揺れ方**

$$
\vec x(t)=\vec v\cos(\omega t+\varphi)
$$

を式に入れると、$\ddot{\vec x}=-\omega^2\vec v\cos(\omega t+\varphi)$、$-K\vec x=-K\vec v\cos(\omega t+\varphi)$ なので

$$
K\vec v=\omega^2\vec v
$$

です。これは**固有値問題**そのものです。$K$ の**固有値が $\omega^2$**、**固有ベクトルが揺れ方の形**（どの物体がどの向きにどれだけ動くか）になります。この揺れ方を**基準振動**（ノーマルモード）といいます。$K$ は対称なので `eigh` を使います（ここで $K$ が対称になるのは、2 つの物体の質量が同じだからです。質量が違う場合は、教材3 第7回で扱います）。

```python
m = 0.50        # 物体の質量 [kg]
k = 8.0         # ばね定数 [N/m]
K = (k / m) * np.array([[2.0, -1.0],
                        [-1.0, 2.0]])      # [1/s^2]

lam_K, V = np.linalg.eigh(K)               # 固有値（小さい順）と固有ベクトル（各列）
omega = np.sqrt(lam_K)                     # 角振動数 [rad/s]
freq = omega / (2 * np.pi)                 # 振動数 [Hz]
for i in range(2):
    v = V[:, i] * np.sign(V[0, i])         # 符号をそろえる
    print(f"揺れ方 {i + 1}：固有値 {lam_K[i]:.1f} 1/s^2、ω = {omega[i]:.3f} rad/s、"
          f"振動数 {freq[i]:.3f} Hz、形 = {v.round(3)}")
```

揺れ方 1 は、固有値 $16\ \mathrm{1/s^2}$、$\omega=4.0\ \mathrm{rad/s}$（$0.64\ \mathrm{Hz}$）で、形は $(1,\ 1)/\sqrt2$、つまり**2 つの物体が同じ向きに同じだけ動く**揺れ方です。真ん中のばねが伸び縮みしないので、1 つの物体を壁側の 1 本のばねだけでつないだときと同じ $\omega=\sqrt{k/m}$ になります。揺れ方 2 は、固有値 $48\ \mathrm{1/s^2}$、$\omega\approx6.93\ \mathrm{rad/s}$（$1.10\ \mathrm{Hz}$）で、形は $(1,\ -1)/\sqrt2$、**逆向きに同じだけ動く**揺れ方です。真ん中のばねが大きく伸び縮みするぶん、戻す力が強く、振動が速くなります。$\omega=\sqrt{3k/m}$ です。

これが本当に正しいか、運動方程式を直接解いて確かめます。初期条件として、最初に物体を $x_1=x_2=0.05\ \mathrm{m}$ にして静かに放す（同じ向きの揺れ方）、$x_1=0.05$、$x_2=-0.05\ \mathrm{m}$ にして放す（逆向きの揺れ方）、そして**物体 1 だけ**を $0.05\ \mathrm{m}$ 引いて放す、の 3 つを試します。

```python
def rhs(t, y):
    """y = [x1, x2, v1, v2]。x'' = -K x"""
    x = y[:2]
    return np.concatenate([y[2:], -K @ x])

t_eval = np.linspace(0, 3, 600)

def solve(x0):
    sol = solve_ivp(rhs, (0, 3), [x0[0], x0[1], 0.0, 0.0], t_eval=t_eval, rtol=1e-9, atol=1e-12)
    return sol.y[:2]

fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
cases = [("同じ向きに放す", np.array([0.05, 0.05])),
         ("逆向きに放す", np.array([0.05, -0.05])),
         ("物体 1 だけ引いて放す", np.array([0.05, 0.0]))]
for ax, (title, x0) in zip(axes, cases):
    x_num = solve(x0)
    ax.plot(t_eval, x_num[0] * 100, label="物体 1")
    ax.plot(t_eval, x_num[1] * 100, label="物体 2")
    ax.set_title(title)
    ax.set_xlabel("時間 [s]")
    ax.grid(True, alpha=0.3)
axes[0].set_ylabel("変位 [cm]")
axes[0].legend()
plt.tight_layout()
plt.show()
```

左の 2 つは、**形を保ったまま、単純な正弦波で揺れ**ます。左の周期は $2\pi/4.0\approx1.57\ \mathrm{s}$、真ん中は $2\pi/6.93\approx0.91\ \mathrm{s}$ です（グラフの 3 秒の間に、それぞれ約 1.9 回、約 3.3 回振れます）。右は、2 つの揺れ方が混じって、揺れが物体 1 から物体 2 へ、また戻って、と移っていきます。

右のような一般の初期条件は、**基準振動の足し合わせ**で書けます。固有ベクトルが直角で長さ 1 なので、初めの位置が各揺れ方をどれだけ含むかは**内積**で出ます。それぞれを $\cos\omega_it$ で振動させて足します。

$$
\vec x(t)=\sum_i c_i\,\vec v_i\cos\omega_it,\qquad c_i=\vec v_i\cdot\vec x(0)\quad(\text{最初に静止して放したとき})
$$

```python
x0 = np.array([0.05, 0.0])
coef = V.T @ x0                                   # 各揺れ方の含まれ方（V.T の各行＝固有ベクトルと x0 の内積）
print("各揺れ方の係数 c =", coef.round(4), " [m]")

# np.outer(u, w) は、u[i] * w[j] を並べた表（行が物体、列が時刻）を作る
x_modes = sum(coef[i] * np.outer(V[:, i], np.cos(omega[i] * t_eval)) for i in range(2))
x_numeric = solve(x0)
print("基準振動の足し合わせと solve_ivp の差（最大）：", np.abs(x_modes - x_numeric).max(), "m")

fig, ax = plt.subplots(figsize=(7, 3.6))
ax.plot(t_eval, x_numeric[0] * 100, label="物体 1（solve_ivp）")
ax.plot(t_eval, x_modes[0] * 100, "--", label="物体 1（基準振動の足し合わせ）")
ax.set_xlabel("時間 [s]")
ax.set_ylabel("変位 [cm]")
ax.grid(True, alpha=0.3)
ax.legend()
plt.show()
```

差は数値計算の誤差の範囲（$0.05\ \mathrm{m}$ に対して非常に小さい値）です。この方法は、**微分方程式を解かずに、行列の固有値問題だけで、揺れのすべてが分かる**ことを示しています。物体の数が 3 つ、10 個、1000 個になっても、同じです。

この続きは、教材3「振動と波」で扱います。同じ形の 2 つの振り子をばねでつないだ場合が第6回「2つの振り子をばねでつなぐ（連成振動）」で、そこに行列の方法を当てはめるのが第7回「振動をばらばらの揺れ方に分ける（数学：行列と固有値を急ぎ足で）」です（物体の質量が違う場合や、3 つ以上の場合も出てきます）。

## ほかの場面での固有値（予告）

固有値と固有ベクトルは、振動のほかにも、次のようなところで出てきます。この教材では詳しく扱いませんが、見かけたときに思い出してください。

- **回転する物体**：物体の形によって、「回りにくさ」が軸の向きごとに違います。その回りにくさをまとめた行列（慣性テンソル）の固有ベクトルが、回転の軸（角速度）の向きと角運動量の向きがそろう軸（主軸）になります。ほかの軸のまわりに回すと、角運動量は回転の軸と違う向きを向きます（教材2 第20回「物体の回りにくさ（慣性モーメント）」は、決まった 1 本の軸のまわりの回転を扱いました）
- **量子力学**：測れる量は、対称行列の複素数版（エルミート行列）で表され、測定で得られる値は、その固有値のどれかです。理想的な測り方では、得られた値に対応する固有ベクトルが、測った直後の状態になります（教材7 第11回「測れる量と演算子、期待値」、第12回「数学：行列と固有値を急ぎ足で」、第13回「状態をベクトルで表す（重ね合わせと測定）」）

## 例題

### 問1：手で解いて、NumPy で確かめる（値を変えるだけ）

$A=\begin{pmatrix}4&1\\2&3\end{pmatrix}$ について、

1. トレースと行列式から特性方程式を作り、手で固有値を求める
2. `np.linalg.eig` で固有値と固有ベクトルを求め、手の結果と比べる
3. 各固有ベクトルで $A\vec v=\lambda\vec v$ を確かめる

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを 1 つだけください。2 行 2 列の行列の固有値を、トレースと行列式から作る 2 次方程式で求める手順と、np.linalg.eig の結果の列の読み方を教えてください」

### 問2：対称行列の性質を確かめる（値を変えるだけ）

$C=\begin{pmatrix}5&2\\2&2\end{pmatrix}$ について、`np.linalg.eigh` で固有値と固有ベクトルを求め、

1. 2 つの固有ベクトルの内積が $0$ であることを確かめる
2. 固有値の和が $C$ のトレース、固有値の積が行列式に等しいことを確かめる

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを 1 つだけください。np.linalg.eigh の戻り値から、固有ベクトルの内積と、固有値の和・積を計算する書き方を教えてください」

### 問3：回転の固有値（自分で考えて書く）

反時計回りに $\theta$ 度回す行列 $R(\theta)$ について、$\theta=45^\circ,\ 90^\circ,\ 180^\circ$ の固有値を `np.linalg.eig` で求め、

1. 固有値の絶対値が $1$ であることを確かめる
2. 固有値の偏角（`np.angle`）が、$\pm\theta$ になることを確かめる
3. $\theta=180^\circ$ では固有値が実数になる理由を、図形の意味から説明する

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを 1 つだけください。複素数の絶対値と偏角を NumPy で求める関数と、180 度回したときにベクトルがどうなるかの考え方を教えてください」

### 問4：3 つの物体の基準振動（自分で考えて書く）

実例の台の上で、質量 $m=0.50\ \mathrm{kg}$ の物体を 3 つ、同じばね（$k=8.0\ \mathrm{N/m}$）4 本で、壁 － ばね － 物体 1 － ばね － 物体 2 － ばね － 物体 3 － ばね － 壁 とつなぎます。

1. 運動方程式を $\ddot{\vec x}=-K\vec x$ の形に書き、$3\times3$ の行列 $K$（対角が $2$、そのとなりが $-1$ の形）を作る
2. `np.linalg.eigh` で、3 つの角振動数 $\omega$ [rad/s] と、揺れ方の形を求める
3. 3 つの形がそれぞれどんな揺れ方（全部同じ向き、真ん中が動かない、など）か、ことばで説明する
4. $\omega_n=2\sqrt{k/m}\,\sin\!\left(\dfrac{n\pi}{8}\right)$（$n=1,\ 2,\ 3$）という式の値と、$\omega$ を比べる（この式は、教材3 第7回「振動をばらばらの揺れ方に分ける（数学：行列と固有値を急ぎ足で）」で結果が、第8回「たくさんのおもりをつなぐと波になる」で導き方が出てきます）

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを 1 つだけください。3 つの物体それぞれにはたらく左右のばねの力を書いて、行列 K の各行にどの数が入るかを決める考え方と、固有ベクトルの符号の読み方を教えてください」

## この回のポイント

- $A\vec v=\lambda\vec v$：行列で移しても向きが変わらないベクトル $\vec v$ が固有ベクトル、倍率 $\lambda$ が固有値。固有ベクトルは向きだけが決まる。固有値は $\det(A-\lambda I)=0$（2 行 2 列なら $\lambda^2-(\text{トレース})\lambda+(\text{行列式})=0$）から出る
- NumPy では、一般の行列は `np.linalg.eig`、対称行列は `np.linalg.eigh`。固有ベクトルは列に入っている。最後に $A\vec v=\lambda\vec v$ を確かめる。対称行列では、固有値は実数、固有ベクトルは互いに直角（結果だけ使った）。回転の行列は、固有値が複素数 $e^{\pm i\theta}$ で、実数の固有ベクトルが無い
- ばねでつながった物体の運動 $\ddot{\vec x}=-K\vec x$ は、$K$ の固有値が $\omega^2$、固有ベクトルが揺れ方（基準振動）。どんな揺れも、基準振動の足し合わせで書ける

## 解答

### 問1の解答

トレースは $4+3=7$、行列式は $4\cdot3-1\cdot2=10$ なので、$\lambda^2-7\lambda+10=(\lambda-2)(\lambda-5)=0$ で、$\lambda=2,\ 5$ です。

```python
M = np.array([[4.0, 1.0],
              [2.0, 3.0]])
val, vec = np.linalg.eig(M)
val = np.real_if_close(val)
vec = np.real_if_close(vec)
print("固有値：", val)
print("固有ベクトル（各列）：\n", vec)
for i in range(2):
    v = vec[:, i]
    print(f"λ = {val[i]:.1f}：M @ v = {M @ v}、λ v = {val[i] * v}")
```

固有値は $5$ と $2$ です（並びは `eig` の返す順）。$\lambda=5$ の固有ベクトルは $(1,\ 1)$ の向き、$\lambda=2$ は $(1,\ -2)$ の向き（$(-0.447,\ 0.894)$ など、符号は返り方による）です。$\lambda=2$ では $(M-2I)\vec v=\begin{pmatrix}2&1\\2&1\end{pmatrix}\vec v=\vec 0$ で、$2v_1+v_2=0$ になります。

### 問2の解答

```python
C = np.array([[5.0, 2.0],
              [2.0, 2.0]])
val, vec = np.linalg.eigh(C)
print("固有値：", val)
print("固有ベクトルの内積：", vec[:, 0] @ vec[:, 1])
print("固有値の和", val.sum(), "、トレース", np.trace(C))
print("固有値の積", val.prod(), "、行列式", np.linalg.det(C))
```

固有値は $1$ と $6$、内積は（ほぼ）$0$、和は $7$（トレース $5+2$）、積は $6$（行列式 $10-4$）で、特性方程式 $\lambda^2-7\lambda+6=0$ の解と係数の関係そのものです。

### 問3の解答

```python
for deg in [45, 90, 180]:
    th = np.radians(deg)
    Rm = np.array([[np.cos(th), -np.sin(th)],
                   [np.sin(th),  np.cos(th)]])
    val = np.linalg.eig(Rm)[0]
    print(f"{deg:3d} 度：固有値 {val.round(3)}、絶対値 {np.abs(val).round(3)}、"
          f"偏角 {np.degrees(np.angle(val)).round(1)} 度")
```

絶対値はどれも $1$、偏角は $\pm45^\circ,\ \pm90^\circ$ です。$180^\circ$ では、固有値は $-1$ が 2 つで、実数です（偏角は $180^\circ$、または $-180^\circ$ と表示されます）。$180$ 度回すと、どのベクトルも逆向きになるだけで、元と同じ直線の上に残る（倍率が $-1$）からです。

### 問4の解答

3 つの物体の方程式は、$m\ddot x_1=-2kx_1+kx_2$、$m\ddot x_2=kx_1-2kx_2+kx_3$、$m\ddot x_3=kx_2-2kx_3$ なので、$K=\dfrac km\begin{pmatrix}2&-1&0\\-1&2&-1\\0&-1&2\end{pmatrix}$ です。

```python
m, k = 0.50, 8.0
K3 = (k / m) * np.array([[2.0, -1.0, 0.0],
                         [-1.0, 2.0, -1.0],
                         [0.0, -1.0, 2.0]])
lam3, V3 = np.linalg.eigh(K3)
omega3 = np.sqrt(lam3)
formula = 2 * np.sqrt(k / m) * np.sin(np.arange(1, 4) * np.pi / 8)
print("ω（eigh）[rad/s]：", omega3.round(4))
print("ω（式）  [rad/s]：", formula.round(4))
for i in range(3):
    v = V3[:, i] * np.sign(V3[0, i])
    print(f"揺れ方 {i + 1}：形 = {v.round(3)}")
```

角振動数は約 $3.06,\ 5.66,\ 7.39\ \mathrm{rad/s}$ で、式と一致します。形は、揺れ方 1 が約 $(0.5,\ 0.71,\ 0.5)$（全部が同じ向きで、真ん中が大きい）、揺れ方 2 が $(0.71,\ 0,\ -0.71)$（両端が逆向きで、真ん中は動かない）、揺れ方 3 が約 $(0.5,\ -0.71,\ 0.5)$（となりどうしが逆向き）です。揺れ方の番号が大きいほど、形が細かくうねり、振動も速くなります。

---

次の回：第24回「波を正弦波の足し算に分ける（フーリエ級数）」
