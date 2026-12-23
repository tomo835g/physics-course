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

# 教材3「振動と波」第8回　たくさんのおもりをつなぐと波になる

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/3_waves/08_chain_to_wave.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

**この回でできるようになること**

- おもりを N 個つないだ列の揺れ方を、N を増やしながら `eigh` で求め、形が正弦波 $\sin(n\pi j/(N+1))$ になること、そして角振動数の公式 $\omega_n=2\sqrt{k/m}\sin\frac{n\pi}{2(N+1)}$ を、正弦波を運動方程式に代入して導けるようになる
- 角振動数と波数の関係（分散関係）のグラフを読み、波長が長いところでは $\omega\approx v\,q$（速さ $v=a\sqrt{k/m}$）になり、波長がおもりの間隔に近づくと直線から外れることを説明できる
- 列の端を一度だけ動かしたときに、揺れ（パルス）が列を伝わる様子を `solve_ivp` で解いて時空の図で見て、伝わる速さが $v$ と合うこと、壁で跳ね返ると向きが逆になることを確かめる

**先に済ませておく回**：第7回「振動をばらばらの揺れ方に分ける（数学：行列と固有値を急ぎ足で）」（行列 $K$、`np.linalg.eigh`、揺れ方（基準振動）を使います）。三角関数の加法定理（高校の数学）も使います。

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
```

## おもりの列を作る

第7回「振動をばらばらの揺れ方に分ける（数学：行列と固有値を急ぎ足で）」では、壁のあいだに3つのおもりをつなぎ、揺れ方の形が正弦波を3点で取り出したものになることを見ました。この回では、おもりを10個、50個と増やしていきます。すると、揺れ方だけでなく、「揺れが列を伝わっていく」という新しいことが起きます。それが**波**です。

```text
壁 ─ばね─ おもり1 ─ばね─ おもり2 ─ ・・・ ─ おもりN ─ばね─ 壁
```

質量 $m$ [kg] のおもり N 個を、ばね定数 $k$ [N/m] のばねでつなぎ、両端は壁に固定します。なめらかな水平面の上を、ばねの向きに動くとします。おもり $j$ のつり合いの位置からのずれ（右向きを正）を $x_j$ [m] とし、つり合いのときのおもりの間隔を $a$ [m] とします。第7回の3つの場合と同じように、おもり $j$ にはたらく力は、両側のばねの伸びで決まります。右のばねの伸びは $x_{j+1}-x_j$、左のばねの伸びは $x_j-x_{j-1}$ なので、

$$
m\ddot x_j=k(x_{j+1}-x_j)-k(x_j-x_{j-1})=k\,(x_{j+1}-2x_j+x_{j-1})
$$

です。両端の壁は動かないので、$x_0=0$、$x_{N+1}=0$ と考えれば、$j=1$ と $j=N$ も同じ式で書けます。行列では、第7回と同じ $\ddot{\mathbf x}=-K\mathbf x$ で、$K$ は対角が $2k/m$、すぐ横が $-k/m$ の行列です。

まず、$K$ を作って `eigh` で揺れ方を求める関数を用意します。値は第7回と同じ $m=0.50$ kg、$k=2.0$ N/m（$\sqrt{k/m}=2.0$ rad/s）で、間隔は $a=0.10$ m とします（どれも作った値です）。

```python
m = 0.50          # おもりの質量 [kg]
k = 2.0           # ばね定数 [N/m]
a = 0.10          # おもりの間隔 [m]
w0 = np.sqrt(k / m)   # sqrt(k/m) = 2 rad/s

def make_K(N):
    """N 個のおもりをつないだ列（両端は壁）の行列 K [1/s^2]"""
    return (k / m) * (2 * np.eye(N) - np.eye(N, k=1) - np.eye(N, k=-1))

def modes(N):
    """揺れ方の角振動数 omega [rad/s]（小さい順）と、形（各列が1つの揺れ方）を返す"""
    lam, V = np.linalg.eigh(make_K(N))
    return np.sqrt(lam), V

for N in [3, 10, 50]:
    omega, V = modes(N)
    print(f"N = {N:2d}：いちばん遅い揺れ方の ω = {omega[0]:.4f} rad/s、いちばん速い揺れ方の ω = {omega[-1]:.4f} rad/s")
```

おもりが増えると、いちばん遅い揺れ方の $\omega$ は小さくなり（$N=3$ で 1.531、$N=50$ で 0.123 rad/s）、いちばん速い揺れ方は 4 rad/s にどんどん近づきます。揺れ方の数は、おもりの数と同じ N 個です。

## 揺れ方の形は正弦波

形を図にします。位置を $x=j\,a$ として、壁を $x=0$ と $x=(N+1)a$ に置き、小さいほうから3つの揺れ方を、N が 3、10、50 の場合に並べます。灰色の線は、第7回で見た正弦波 $\sin(n\pi j/(N+1))$ です。

```python
fig, axes = plt.subplots(3, 3, figsize=(12, 7), sharey=True)
for row, N in enumerate([3, 10, 50]):
    omega, V = modes(N)
    j = np.arange(1, N + 1)
    xs = np.linspace(0, N + 1, 400)
    for col in range(3):
        n = col + 1
        v = V[:, col] * np.sign(V[0, col])   # おもり1の成分が正になる向きにそろえる（正弦波も j=1 で正）
        ax = axes[row, col]
        ax.plot(np.r_[0, j, N + 1] * a, np.r_[0, v, 0], "o-", ms=4, label="eigh の形")
        sine = np.sqrt(2 / (N + 1)) * np.sin(n * np.pi * xs / (N + 1))
        ax.plot(xs * a, sine, "--", color="gray", label="正弦波")
        ax.axhline(0, color="k", lw=0.5)
        ax.set_title(f"N={N}、揺れ方 {n}（ω = {omega[col]:.3f} rad/s）", fontsize=9)
        if row == 2:
            ax.set_xlabel("位置 x [m]（両端が壁）")
    axes[row, 0].set_ylabel("揺れの形（規格化）")
axes[0, 0].legend(fontsize=7)
plt.tight_layout()
plt.show()

# 数で確かめる：どの N、どの揺れ方でも、形は正弦波と同じ向きか
for N in [3, 10, 50]:
    omega, V = modes(N)
    j = np.arange(1, N + 1)
    worst = 0.0
    for n in range(1, N + 1):
        s = np.sin(n * np.pi * j / (N + 1))
        s = s / np.linalg.norm(s)
        worst = max(worst, 1 - abs(V[:, n - 1] @ s))      # 同じ向きなら内積の絶対値は 1
    print(f"N = {N:2d}：全部の揺れ方で、形と正弦波の食い違い（1 - |内積|）の最大 = {worst:.1e}")
```

N がいくつでも、揺れ方の形は正弦波 $\sin(n\pi j/(N+1))$ そのものです（食い違いは $10^{-16}$ ほどで、丸め誤差です）。$n$ 番目の揺れ方は、壁のあいだに半波長がちょうど $n$ 個入る正弦波で、$n$ が大きいほど細かいうねりです。N=50 では、点が非常に多いので、点をつないだ折れ線が滑らかな曲線に見えます。

## 形を代入して角振動数の公式を導く

第7回の最後で、角振動数は $\omega_n=2\sqrt{k/m}\sin\frac{n\pi}{2(N+1)}$ になると、結果だけ使いました。形が分かったので、今度は導きましょう。

$n$ 番目の揺れ方では、すべてのおもりが同じ角振動数 $\omega$ で揺れ、形が $\sin(j\theta)$ です。ここで $\theta=\dfrac{n\pi}{N+1}$ とおきました（隣のおもりに進むと、正弦波の位相が $\theta$ だけ進みます）。つまり、

$$
x_j(t)=\sin(j\theta)\cos\omega t
$$

です。これを運動方程式 $m\ddot x_j=k(x_{j+1}-2x_j+x_{j-1})$ に代入します。左辺は $-m\omega^2\sin(j\theta)\cos\omega t$、右辺は $k\bigl[\sin((j+1)\theta)-2\sin(j\theta)+\sin((j-1)\theta)\bigr]\cos\omega t$ です。右辺のかっこの中は、加法定理 $\sin(A\pm B)=\sin A\cos B\pm\cos A\sin B$ を使うと、

$$
\sin(j\theta)\cos\theta+\cos(j\theta)\sin\theta-2\sin(j\theta)+\sin(j\theta)\cos\theta-\cos(j\theta)\sin\theta
=2(\cos\theta-1)\sin(j\theta)
$$

と、$\cos(j\theta)$ の項が消えて、$\sin(j\theta)$ の何倍かの形にまとまります。形が正弦波だと、うまく同じ形に戻るのです（正弦波以外の形では、こうなりません）。そこで、両辺を $\sin(j\theta)\cos\omega t$ で割って、

$$
-m\omega^2=2k(\cos\theta-1)\quad\Longrightarrow\quad\omega^2=\frac{2k}{m}(1-\cos\theta)
$$

です。$1-\cos\theta=2\sin^2(\theta/2)$ を使うと $\omega^2=\dfrac{4k}{m}\sin^2\dfrac\theta2$ なので、

$$
\omega_n=2\sqrt{\frac km}\,\sin\frac\theta2=2\sqrt{\frac km}\,\sin\frac{n\pi}{2(N+1)}
$$

が出ました。壁の条件 $x_0=0$、$x_{N+1}=0$ は、$\sin 0=0$ と、$\sin((N+1)\theta)=\sin(n\pi)=0$ で満たされ、これが $\theta=n\pi/(N+1)$ の理由です。$n=1,2,\dots,N$ の N 個が、N 個の揺れ方に対応します。

SymPy で、上の式変形を確かめます。差が 0 になれば、式変形は正しいことになります。

```python
theta, j_sym = sp.symbols("theta j", real=True)
lhs = sp.sin((j_sym + 1) * theta) - 2 * sp.sin(j_sym * theta) + sp.sin((j_sym - 1) * theta)
rhs = 2 * (sp.cos(theta) - 1) * sp.sin(j_sym * theta)
print("加法定理の確かめ（0 なら一致）：", sp.simplify(sp.expand_trig(lhs) - rhs))
print("半角の確かめ（0 なら一致）：", sp.simplify(2 * (1 - sp.cos(theta)) - 4 * sp.sin(theta / 2) ** 2))

# 公式と eigh の比べ（最大の差）
for N in [3, 10, 50]:
    omega, V = modes(N)
    n = np.arange(1, N + 1)
    formula = 2 * w0 * np.sin(n * np.pi / (2 * (N + 1)))
    print(f"N = {N:2d}：eigh と公式の ω の差の最大 = {np.max(np.abs(omega - formula)):.1e} rad/s")
```

どの N でも、公式は `eigh` の結果と一致します（差は丸め誤差の $10^{-15}$ ほど）。次元も確かめておきます。$2\sqrt{k/m}$ は $\sqrt{\mathrm{N/m\,/\,kg}}=\sqrt{\mathrm{1/s^2}}=\mathrm{rad/s}$ なので、角振動数の単位になっています。

## 分散関係：波長が長いと直線になる

揺れ方の形 $\sin(j\theta)=\sin\bigl(q\,x\bigr)$ の、$q=\theta/a=\dfrac{n\pi}{(N+1)a}$ [rad/m] を**波数**といいます。波長 $\lambda$ [m] とは $q=2\pi/\lambda$ の関係で、1 m の中に波がどれだけ入るかを（$2\pi$ 倍して）表します。波数を使うと、角振動数の公式は、

$$
\omega=2\sqrt{\frac km}\,\sin\frac{qa}{2}
$$

と書けます。角振動数が波数でどう決まるかを表す関係を**分散関係**といいます。N=50 のときの $\omega_n$ を、波数に対してグラフにします。

```python
N = 50
omega, V = modes(N)
n = np.arange(1, N + 1)
q = n * np.pi / ((N + 1) * a)                  # 波数 [rad/m]
v_sound = a * w0                               # 長い波長での速さ v = a sqrt(k/m) [m/s]
print(f"v = a sqrt(k/m) = {v_sound:.3f} m/s")

q_line = np.linspace(0, q[-1], 300)
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(q, omega, "o", ms=4, label="eigh の ω（N = 50）")
ax.plot(q_line, 2 * w0 * np.sin(q_line * a / 2), "-", color="C0", lw=1, label=r"$2\sqrt{k/m}\,\sin(qa/2)$")
ax.plot(q_line, v_sound * q_line, "--", color="gray", label=r"直線 $\omega = v\,q$")
ax.set_xlabel("波数 q [rad/m]")
ax.set_ylabel("角振動数 ω [rad/s]")
ax.legend()
ax.grid(True)
plt.show()
```

波数が小さい（波長が長い）ところでは、点は直線 $\omega=v\,q$ にぴったり乗ります。これは、$qa\ll1$ のとき $\sin\frac{qa}{2}\approx\frac{qa}{2}$ と近似できるからです。実際、

$$
\omega\approx2\sqrt{\frac km}\cdot\frac{qa}{2}=a\sqrt{\frac km}\;q=v\,q,\qquad v=a\sqrt{\frac km}
$$

です。$v$ の単位は m × rad/s で、m/s、つまり速さです。ここでは $v=0.10\times2.0=0.20$ m/s です。

なぜ $v$ が「速さ」なのかを見ておきます。正弦波が一方向に進むとき、1周期 $2\pi/\omega$ のあいだに、山はちょうど1波長 $\lambda=2\pi/q$ だけ進みます。なので山の進む速さは $\lambda\div(2\pi/\omega)=\omega/q$ です（この速さを**位相速度**といいます。高校の「波の速さ＝波長×振動数」と同じことです）。$\omega=v\,q$ なら $\omega/q=v$ で、波の速さは波長によらず $v$ になります。これは、第9回「波を式で表す（波動方程式、数学：偏微分を急ぎ足で）」へ向かう大事な手がかりです（この回では、先に数値で確かめます）。

波数が大きくなると、点は直線から下に外れて、最後は頭打ちになります。波長がおもりの間隔 $a$ の2倍（$n=N$ の近く。おもりが1つおきに逆向きに動く揺れ方）まで来ると、$\omega$ は最大値 $2\sqrt{k/m}=4$ rad/s に近づき、それ以上は上がりません。波長がおもりの間隔に近くなると、波は「おもりが粒でできていること」を感じてしまい、連続した物体の波のようには振る舞えなくなるのです。

直線から外れたところでは、$\omega/q$ が $v$ より小さく、波長の短い波ほどゆっくり進みます。いろいろな波長が混ざった揺れは、波長ごとに進む速さが違うので、進むうちにばらけて形が崩れていきます。プリズムが光を色（波長）ごとに分けるのを光の「分散」というのと同じで、これが**分散関係**という名前の由来です。

固体の中の原子は、ばねでつながったおもりのようなものです。固体の中の音や熱は、この「おもりの列」の波が3次元に広がったものとして理解されています（**格子振動**）。ここで見た、直線から外れる性質は、その入口です。

数値で、直線との外れ方を見ます。

```python
for idx in [0, 4, 24, 49]:        # n = 1, 5, 25, 50
    ratio = omega[idx] / (v_sound * q[idx])
    wl = 2 * np.pi / q[idx] / a
    print(f"n = {n[idx]:2d}：波長 = おもりの間隔の {wl:6.1f} 倍、ω / (v q) = {ratio:.4f}")
```

波長がおもりの間隔の約 100 倍（$n=1$）なら、$\omega$ と $vq$ のずれは $2\times10^{-4}$ ほどですが、間隔の約 4 倍（$n=25$）では約 10 % 低く、間隔の 2 倍（$n=50$）では、$\omega$ は直線の値の約 65 % です。

### やってみよう

最初のコード（`m = 0.50` などを決めたセル）の `k = 2.0` を `8.0` に変えてそのセルを動かし直し、この節の2つのコードを動かしてみましょう。直線の傾き $v=a\sqrt{k/m}$ は何倍になりましたか。式から予想して、`v = ...` の出力と比べてください。確かめたら `k = 2.0` に戻し、そのセルとこの節の2つのコードを動かし直しておきましょう（後の節は $k=2.0$ N/m で書いてあります）。

## 端を一度だけ動かすと、揺れが列を伝わる

ここまでは、列全体が1つの揺れ方で揺れる様子でした。今度は、列を静止させておいて、左端を**一度だけ**動かします。左端の壁を、時間 $T$ [s] のあいだにゆっくり右へ押して戻します（$x_0(t)=A\sin^2(\pi t/T)$、$0\le t\le T$、それ以外は $x_0=0$）。$A=20$ mm、$T=8$ s にします（作った値です）。おもり1の式に、$x_0(t)$ が入ります。

$$
m\ddot x_1=k\,(x_2-2x_1+x_0(t))
$$

N=100 個のおもりの列を、`solve_ivp` で解きます。刻みの精度 `rtol` も2通り試して、答えが変わらないことを確かめます（`DOP853` は、`solve_ivp` に用意されている精度の高い解き方のひとつです）。

```python
def pulse_response(N, k_spring, T=8.0, A=0.020, t_end=120.0, n_out=2401, rtol=1e-9):
    """左の壁を一度だけ押して戻したときの、各おもりの位置 x_j(t) を solve_ivp で解く。
    戻り値：時刻 t（n_out 個）、位置 X（n_out × N）[m]"""
    c = k_spring / m                       # k/m [1/s^2]

    def drive(t):                          # 左の壁の動き x_0(t) [m]
        return A * np.sin(np.pi * t / T) ** 2 if t < T else 0.0

    def rhs(t, y):
        x, u = y[:N], y[N:]
        x_left = np.r_[drive(t), x[:-1]]   # 左隣（おもり1の左は、動かす壁）
        x_right = np.r_[x[1:], 0.0]        # 右隣（おもり N の右は、動かない壁）
        return np.r_[u, c * (x_right - 2 * x + x_left)]

    t_eval = np.linspace(0, t_end, n_out)
    sol = solve_ivp(rhs, [0, t_end], np.zeros(2 * N), t_eval=t_eval,
                    method="DOP853", rtol=rtol, atol=rtol * 1e-3)
    return t_eval, sol.y[:N].T

N = 100
t, X = pulse_response(N, k)
t_b, X_b = pulse_response(N, k, rtol=1e-6)
print(f"rtol を 1e-9 から 1e-6 に変えたときの差の最大 = {np.max(np.abs(X - X_b)):.1e} m（揺れの大きさは約 {np.max(np.abs(X)) * 1000:.0f} mm）")
```

差は $10^{-7}$ m ほどで、揺れの大きさ（約 23 mm）に比べて十分小さいので、結果は刻みに左右されていません。

結果を、横に位置、縦に時間をとった色の図（**時空の図**）で見ます。赤は右へのずれ、青は左へのずれです。

```python
x_pos = np.arange(1, N + 1) * a              # おもりの位置 [m]

fig, ax = plt.subplots(figsize=(8, 5))
vmax = np.max(np.abs(X)) * 1000
im = ax.imshow(X * 1000, aspect="auto", origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax,
               extent=[x_pos[0], x_pos[-1], t[0], t[-1]])
ax.plot(x_pos, x_pos / v_sound, "k--", lw=1, label=r"$t=x/v$")
ax.set_xlabel("位置 x [m]")
ax.set_ylabel("時間 t [s]")
ax.set_ylim(0, t[-1])
fig.colorbar(im, label="ずれ [mm]")
ax.legend(loc="upper left")
plt.show()
```

斜めの帯が1本、左下から右上へ伸びています。揺れが、右へ一定の速さで進んでいるということです（帯の傾きの逆数が速さです）。黒い破線は、分散関係から出した $v=0.20$ m/s で進んだときの線 $t=x/v$ で、帯はこの線と平行に進んでいます。帯のほうが 4 秒ほど上（遅い側）にあるのは、壁を押し始めてから、ずれが最大になるまでに $T/2=4$ s かかるからです。右の壁（$x=(N+1)a=10.1$ m）に当たると、帯の色が**赤から青に反転**して、今度は左向きに戻ってきます。壁で反射すると、向きが逆（逆位相）になるのです。

ある瞬間の列の形も描いてみます。

```python
fig, ax = plt.subplots(figsize=(8, 3.5))
for t_snap in [20, 40, 60, 80]:
    i = np.argmin(np.abs(t - t_snap))
    ax.plot(x_pos, X[i] * 1000, label=f"t = {t_snap} s")
ax.axhline(0, color="k", lw=0.5)
ax.set_xlabel("位置 x [m]")
ax.set_ylabel("ずれ [mm]")
ax.legend(ncol=4, fontsize=8)
plt.show()
```

$t=20,40$ s では、山が右へ進んでいます（山の長さは $vT=0.2\times8=1.6$ m、つまり間隔 16 個ぶんです）。$t=60$ s では、山は右の壁に当たって跳ね返ったところで、$t=80$ s には、**谷**になって左へ戻っています。1個1個のおもりは、ほとんどその場で動くだけで、おもり自身は列を進みません。進んでいくのは、揺れの形（山）だけです。これが波です。

## 伝わる速さを数値で確かめる

山がどの位置にいつ着いたかを調べて、速さを求めます。おもり $j$ のずれが最大になる時刻 $t_j$ を求め、位置 $x_j$ と時刻 $t_j$ の関係に、直線（$x=v\,t+$ 定数）を当てはめます。壁で跳ね返る前、$t\le60$ s の範囲だけを使い、右の壁に近すぎるおもりも外します。

```python
mask = t <= 60.0
js = np.arange(20, 91)                                    # 調べるおもり（番号 20〜90）
t_peak = np.array([t[mask][np.argmax(X[mask, j - 1])] for j in js])   # 各おもりの山の時刻 [s]
slope, intercept = np.polyfit(t_peak, x_pos[js - 1], 1)  # x = v t + 定数 の v [m/s]
print(f"山の進む速さ（当てはめ）= {slope:.4f} m/s")
print(f"分散関係の v = a sqrt(k/m) = {v_sound:.4f} m/s、ずれ = {(slope / v_sound - 1) * 100:.1f} %")
```

測った速さは約 0.198 m/s で、$v=0.200$ m/s より約 1 % 遅くなります。山には波長の短い成分も少しだけ含まれていて、その成分は上で見たとおり直線より遅い（分散）ので、山が進むうちに少しずつ後ろへ崩れ、山の頂上が遅れていくのです。実際、`pulse_response(N, k, T=16.0)` のように押す時間を長くして、山を長く（波長の長い成分ばかりに）すると、差は 0.03 % ほどまで小さくなります。山のような波の固まりが進む速さを正確に扱うのは、第15回「波の固まりの進み方（波束と群速度）」です。

波の速さが $v=a\sqrt{k/m}$ だと、ばねが硬い（$k$ が大きい）ほど、おもりが軽いほど速く、間隔が広いほど速いことが分かります。式を見ると納得しやすいはずです。となりのおもりを引く力が強いほど、揺れは早く伝わり、おもりが軽いほど、力に素早く応じるからです。

### やってみよう

`t, X = pulse_response(N, k)` の `k` を `8.0` に変えて（次の行の、`rtol=1e-6` のほうの `k` も同じにします）、同じ当てはめをしてみましょう。速さは 2 倍の約 0.4 m/s になるはずです。その場合、跳ね返りまでの時間は半分になるので、速さを測る範囲 `mask` は $t\le30$ s ほどに、調べるおもりは番号 20〜80 ほどに狭めてください。また、当てはめのコードの `v_sound` は $k=2.0$ N/m のときの値のままなので、ずれ [%] は 0.4 m/s と比べて自分で計算し直しましょう。

## おもりを細かくしていくと

列の長さ $L=(N+1)a$ を一定にして、おもりをどんどん細かく（$N$ を大きく、$a$ を小さく）していくと、おもりの列は、連続した、ひも（あるいは長いばね）に近づきます。おもりが全部で質量 $M$、ばね全体の硬さが $K_{\text{tot}}$ なら、おもり1個の質量は $m=M/N$、短いばね1本のばね定数は、直列につなぐと硬さが $1/N$ になるので $k\approx NK_{\text{tot}}$ です。すると $v=a\sqrt{k/m}\approx\frac{L}{N}\sqrt{\frac{N K_{\text{tot}}}{M/N}}=L\sqrt{\frac{K_{\text{tot}}}{M}}$ と、N によらない値になります。N を増やしても、速さが決まった値に近づく、つまり、「連続した媒質の波の速さ」が現れるということです。

連続したひもでは、揺れは位置 $x$ と時間 $t$ の両方で決まる関数 $u(x,t)$ になり、運動方程式は、位置についての2階の微分を含む式になります。それが**波動方程式**で、次の第9回「波を式で表す（波動方程式、数学：偏微分を急ぎ足で）」で扱います。この回の $x_{j+1}-2x_j+x_{j-1}$ という形が、そこで微分の形に変わります。

## 実例：身のまわりの波

### スリンキー

スリンキーは、らせん状のばねのおもちゃです。階段の上に置いて、端を揺らすと、ばねが縮んだり伸びたりする部分（疎密のパルス）がばねの上を伝わり、端に当たって跳ね返るのが見えます。ばねの1つ1つの輪が、ここで調べたおもりに当たります。この回のおもりの列と同じように、伝わる速さは、ばねの硬さと、ばねの質量で決まります（上の「おもりを細かくしていくと」の $v=L\sqrt{K_{\text{tot}}/M}$ です）。

### 人の並び（ウェーブ）

スタジアムの観客が、順番に立ち上がって座るウェーブは、「1人1人はその場で動くだけで、形だけが進む」という点で、おもりの列の波と同じです。動いて見えるのは、立ち上がるという「状態」だけです。ただし、伝わる仕組みは違います。ウェーブは、となりの人が立ったのを見て自分も立つ、という人の反応で伝わるので、速さはばねの式 $v=a\sqrt{k/m}$ ではなく、人が反応するまでの時間などで決まります。

### 固体の中を伝わる音

固体の中の音は、原子がばねでつながったおもりの列を伝わる波です。鉄の中の音の速さは、約 5000 m/s（概数。鉄の種類で少し変わります）です。この回の式 $v=a\sqrt{k/m}$ に、原子の間隔 $a\approx2.5\times10^{-10}$ m（鉄の原子間の距離の概数）と、鉄原子1個の質量 $m\approx9.3\times10^{-26}$ kg を入れて、ばね定数がどれくらいなら 5000 m/s になるかを見ます。

```python
v_iron = 5000.0        # 鉄の中の音の速さ [m/s]（概数）
a_atom = 2.5e-10       # 鉄の原子の間隔 [m]（概数）
m_atom = 9.3e-26       # 鉄原子1個の質量 [kg]（原子量 55.85 から）

w_atom = v_iron / a_atom                 # sqrt(k/m) = v / a [rad/s]
k_atom = m_atom * w_atom ** 2            # 原子間のばね定数 [N/m]
f_max = 2 * w_atom / (2 * np.pi)         # 分散関係の頭打ち 2 sqrt(k/m) に当たる振動数 [Hz]
print(f"sqrt(k/m) = {w_atom:.1e} rad/s、ばね定数 k = {k_atom:.0f} N/m、最大の振動数 = {f_max:.1e} Hz")
```

ばね定数は約 37 N/m で、この回で使った $k=2$ N/m の約 19 倍の硬さです。また、頭打ちの振動数は約 $6\times10^{12}$ Hz（6 THz）になります。実際の固体の原子の振動（格子振動）の振動数は、高いもので数 THz から数十 THz ほどなので（鉄では最大で 10 THz 弱）、同じ桁です。1本のおもりの列は、本当の鉄をとても粗く表した模型ですが（本物は3次元で、原子の種類や並び方も複雑です）、桁の見当は合います。

## 例題

### 例題1

$N=5$ のおもりの列（本文と同じ $m$、$k$）で、`eigh` による角振動数 5 個と、公式 $\omega_n=2\sqrt{k/m}\sin\dfrac{n\pi}{2(N+1)}$ の値を並べて比べましょう。次に、$k$ を 4 倍にしたとき、5 個の角振動数がすべて何倍になるかを、コードで確かめましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。np.linalg.eigh で求めた固有値から角振動数を出し、公式の値と並べて表示する方法を知りたいです。」

### 例題2

分散関係の $\omega=2\sqrt{k/m}\,\sin\dfrac{qa}{2}$ で、$\omega$ が直線 $v\,q$ の値より 5 % 低くなる波長は、おもりの間隔 $a$ の何倍でしょうか。$\theta=qa$ として $\sin(\theta/2)/(\theta/2)=0.95$ を数値で解き、波長 $\lambda=2\pi a/\theta$ を求めましょう（`scipy.optimize.brentq` などを使います）。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。scipy.optimize.brentq で、関数がゼロになる所を、区間を指定して求める使い方を知りたいです。」

### 例題3

本文の `pulse_response` を使って、$k=8.0$ N/m のときの山の進む速さを求めましょう。本文と同じ方法（山の時刻に直線を当てはめる）を使い、$v=a\sqrt{k/m}$ との差が何 % かも出しましょう。時間は $t_{\mathrm{end}}=60$ s で足ります（速いので、$t\le30$ s の範囲、おもり番号 20〜80 で当てはめてみましょう）。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。各おもりのずれが最大になる時刻を求め、位置と時刻に直線を当てはめて、傾きから速さを出す方法を知りたいです。」

## この回のポイント

- N 個のおもりの列の運動方程式は $m\ddot x_j=k(x_{j+1}-2x_j+x_{j-1})$。揺れ方の形は $\sin(n\pi j/(N+1))$（正弦波）で、これを代入すると加法定理で $\omega_n=2\sqrt{k/m}\sin\frac{n\pi}{2(N+1)}$ が導ける（壁の条件が $\theta=n\pi/(N+1)$ を決める）
- 角振動数と波数の関係（分散関係）$\omega=2\sqrt{k/m}\sin\frac{qa}{2}$ は、波長が長いと直線 $\omega\approx v\,q$（$v=a\sqrt{k/m}$）になり、波長が間隔に近づくと直線から外れて頭打ちになる。固体の中の音や格子振動の考え方の入口になる
- 端を一度だけ動かすと、揺れ（パルス）が一定の速さ $v$ で列を伝わり、数値で $v$ と約 1 % で合う（わずかに遅いのは分散のため）。壁で反射すると向きが逆になる。おもりを細かくすると連続のひもになり、それを式で表すのが、次の第9回「波を式で表す（波動方程式、数学：偏微分を急ぎ足で）」

## 解答

### 例題1の解答

```python
N5 = 5
omega5, _ = modes(N5)
n5 = np.arange(1, N5 + 1)
formula5 = 2 * w0 * np.sin(n5 * np.pi / (2 * (N5 + 1)))
print("eigh の ω [rad/s]：", np.round(omega5, 4))
print("公式の ω [rad/s]：", np.round(formula5, 4))

# k を 4 倍にすると、行列 K の成分は全部 4 倍になる（K は k/m に比例）
K5_k4 = 4 * make_K(N5)
lam5_k4, _ = np.linalg.eigh(K5_k4)
omega5_k4 = np.sqrt(lam5_k4)
print("k を 4 倍にしたときの ω の比：", np.round(omega5_k4 / omega5, 4))
```

5 個の角振動数は、$2\sqrt{k/m}\sin(n\pi/12)$ の値（$\sqrt{k/m}=2$ rad/s なので 1.0353、2.0000、2.8284、3.4641、3.8637 rad/s）で、`eigh` と一致します。$k$ を 4 倍にすると、$K$ の成分が全部 4 倍になるので固有値 $\omega^2$ も全部 4 倍、つまり $\omega$ は全部 2 倍になります（$\omega\propto\sqrt k$）。

### 例題2の解答

```python
from scipy.optimize import brentq

f = lambda th: np.sin(th / 2) / (th / 2) - 0.95     # 直線に対する ω の比 - 0.95
theta_95 = brentq(f, 0.1, 3.0)                      # θ = q a。0 < θ <= π の範囲で解く
wavelength_ratio = 2 * np.pi / theta_95             # 波長 / 間隔
print(f"θ = {theta_95:.4f}、波長はおもりの間隔の {wavelength_ratio:.2f} 倍")
```

$\theta\approx1.10$ rad で、波長は間隔の約 5.7 倍です。波長が間隔の約 5.7 倍より短くなると、直線からのずれが 5 % を超えます。本文のコードの出力（間隔の 4 倍で約 10 % 低い）と合っています。

### 例題3の解答

```python
k8 = 8.0
t8, X8 = pulse_response(100, k8, t_end=60.0, n_out=1201)
x_pos8 = np.arange(1, 101) * a
v8 = a * np.sqrt(k8 / m)                              # 期待する速さ [m/s]
mask8 = t8 <= 30.0
js8 = np.arange(20, 81)
t_peak8 = np.array([t8[mask8][np.argmax(X8[mask8, j - 1])] for j in js8])
slope8, _ = np.polyfit(t_peak8, x_pos8[js8 - 1], 1)
print(f"当てはめた速さ = {slope8:.4f} m/s、a sqrt(k/m) = {v8:.4f} m/s、差 = {(slope8 / v8 - 1) * 100:.1f} %")
```

速さは約 0.40 m/s で、$v=0.40$ m/s との差は 0.1 % ほどです（この大きさは、山の時刻を 0.05 s 刻みで調べていることによる誤差と同じくらいです）。本文の $k=2.0$ N/m のときの 1 % より小さいのは、同じ時間 $T=8$ s で押しても、速さが 2 倍なので山の長さが 2 倍（3.2 m）になり、波長の短い成分が少ないためです（本文の $T=16$ s の場合と同じで、分散が効きにくくなります）。本文の $k=2.0$ N/m の場合の約 2 倍です。$v\propto\sqrt k$ で、$k$ が 4 倍なら $v$ が 2 倍、という予想どおりです。

次の回：第9回「波を式で表す（波動方程式、数学：偏微分を急ぎ足で）」
