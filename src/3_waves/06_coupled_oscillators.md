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

# 教材3「振動と波」第6回　2つの振り子をばねでつなぐ（連成振動）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/3_waves/06_coupled_oscillators.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

**この回でできるようになること**

- 同じ2つの振り子を弱いばねでつないだ運動方程式を立て、`solve_ivp` で解く。片方だけ揺らすと、揺れがもう片方へ移り、また戻ってくること（エネルギーのやりとり）をグラフとアニメーションで見る
- 2つの位置の足し算 $x_1+x_2$ と引き算 $x_1-x_2$ を作ると、式が2つの独立な単振動に分かれることを示す。「同じ向きに揺れる」揺れ方と「逆向きに揺れる」揺れ方の角振動数 $\omega_1=\sqrt{g/L}$、$\omega_2=\sqrt{g/L+2k/m}$ を求める
- 三角関数の和積の公式で、「速い揺れ × ゆっくり変わる振幅」の形（うなり）を説明する。揺れが移り変わる周期 $2\pi/(\omega_2-\omega_1)$ を、数値で解いた結果と比べる

**先に済ませておく回**：第3回「振り子：小さく振れるときと大きく振れるとき」（小さな振れの近似 $\sin\theta\approx\theta$ と $\omega=\sqrt{g/L}$ を使います）と、第2回「単振動を式で解く（数学：三角関数と複素数で表す）」（$A\cos(\omega t+\varphi)$ の形の解を使います）。`solve_ivp` と刻みの比べ方は第5回「外から揺らす振動と共振」でも使っています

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
from scipy.signal import hilbert     # 揺れの「包み」（ゆっくり変わる大きさ）を求めるのに使う
from matplotlib import animation
from IPython.display import HTML
```

## 揺れが、となりの振り子へ移っていく

同じ長さのひもに同じ重さのおもりをつけた振り子を2つ、横に並べてつるします。2つのおもりを、軽くて柔らかいばねでつなぎます。ここで、片方のおもりだけを横に引いて放すと、どうなるでしょうか。

はじめは、引いたほうだけが大きく揺れます。ところが、しばらくすると、静かだったほうが揺れ始め、引いたほうの揺れはだんだん小さくなっていきます。やがて、はじめに揺らしたほうはほとんど止まり、もう片方が大きく揺れる状態になります。そのあと、今度は揺れが逆に戻っていきます。ばねを通して、**エネルギーが2つの振り子のあいだを行ったり来たりする**のです。

この回では、この動きを運動方程式から出して、数値で解き、なぜそうなるのかを式で理解します。ばねでつながった物がたがいに影響し合って振動することを**連成振動**といいます。身のまわりでは、分子の中の原子どうしの振動、建物の階どうしの揺れ、楽器の弦と胴の振動などが、連成振動として扱えます。ここでは一番簡単な、2つの物がつながった場合を調べます。

## 運動方程式を立てる

2つの振り子は同じ長さ $L$ [m]、おもりの質量は同じ $m$ [kg] とします。つなぐばねは、ばね定数 $k$ [N/m]、おもりが静止している（真下にある）ときに、ちょうど自然の長さになっているとします。振れは小さいとして、第3回「振り子：小さく振れるときと大きく振れるとき」と同じ $\sin\theta\approx\theta$ の近似を使います。そのとき、おもりの動きはほぼ水平なので、おもりの**横方向の位置** $x_1$、$x_2$ [m]（真下からのずれ、右向きを正）で運動を表すことにします（振れの角度は $\theta=x/L$ です）。

それぞれのおもりにかかる力（横方向）を考えます。

- 振り子が真下へ戻そうとする力：$-\dfrac{mg}{L}x$（第3回「振り子：小さく振れるときと大きく振れるとき」の $mL\ddot\theta=-mg\theta$ に $x=L\theta$ を入れたもの）
- ばねの力：ばねの伸びは $x_2-x_1$ です（2つのおもりの横のずれの差）。$x_2>x_1$ のとき、ばねは伸びていて、おもり1を右へ（$+k(x_2-x_1)$）、おもり2を左へ（$-k(x_2-x_1)$）引きます

ここにも近似があります。おもりは円弧の上を動くので、実際には少し上下にも動き、ばねも少し傾きます。その効果は振れ $x$ の2乗くらいの大きさなので、小さな振れでは無視して、ばねは水平のまま、伸びは横のずれの差、力は横向きとして扱います。

したがって、

$$
m\ddot x_1=-\frac{mg}{L}x_1+k(x_2-x_1),\qquad
m\ddot x_2=-\frac{mg}{L}x_2-k(x_2-x_1)
$$

です。両辺を $m$ で割って整理します。

$$
\ddot x_1=-\frac{g}{L}x_1-\frac{k}{m}(x_1-x_2),\qquad
\ddot x_2=-\frac{g}{L}x_2+\frac{k}{m}(x_1-x_2)
$$

次元を確かめます。$g/L$ は $\mathrm{(m/s^2)/m}=\mathrm{1/s^2}$、$k/m$ は $\mathrm{(N/m)/kg}=\mathrm{1/s^2}$ で、どちらも $\ddot x/x$ と同じ次元です。ばねが無い（$k=0$）と、2つの式は別々の単振動 $\ddot x=-(g/L)x$ に戻ります。ばねの項があるために、$x_1$ の式に $x_2$ が、$x_2$ の式に $x_1$ が入っていて、2つの運動が**たがいに引きずり合っている**のが、連成です。

この回では、次の値を使います。

```python
L = 1.0          # ひもの長さ [m]
m = 0.50         # おもりの質量 [kg]
k = 1.0          # ばね定数 [N/m]（弱いばね）
A = 0.050        # 最初に引いておく横のずれ [m]（角度では約 2.9°。小さい振れ）

print(f"g/L = {g / L:.3f} 1/s^2、2k/m = {2 * k / m:.3f} 1/s^2")
print(f"ばねなしの振り子の角振動数 sqrt(g/L) = {np.sqrt(g / L):.4f} rad/s、周期 {2 * np.pi * np.sqrt(L / g):.4f} s")
print(f"最初のずれ A = {A * 1000:.0f} mm、角度 = {np.degrees(A / L):.2f}°")
```

ばねが振り子を引く効き目（$2k/m=4\ \mathrm{1/s^2}$）は、重力が戻す効き目（$g/L\approx9.8\ \mathrm{1/s^2}$）より小さい、「弱いばね」にしています。

## solve_ivp で解く：片方だけ揺らす

おもり1だけを $A=50\ \mathrm{mm}$ 引いて、おもり2は真下で静止させ、静かに放します（初速度は2つとも 0）。`solve_ivp` で 40 秒分を解きます。

```python
def rhs(t, y, k=k, m=m, L=L):
    """y = [x1, x2, v1, v2]。2つの運動方程式を 1 階の形にしたもの"""
    x1, x2, v1, v2 = y
    spring = k / m * (x1 - x2)               # ばねによる加速度 [m/s^2]
    return [v1, v2, -g / L * x1 - spring, -g / L * x2 + spring]

def solve_coupled(x1_0, x2_0, t_end=40.0, n=40001, k=k, m=m, L=L, rtol=1e-10):
    """初速度 0 で放したときの解。時刻 [s] と、[x1, x2, v1, v2] の配列を返す"""
    t = np.linspace(0, t_end, n)
    sol = solve_ivp(rhs, [0, t_end], [x1_0, x2_0, 0.0, 0.0], t_eval=t,
                    rtol=rtol, atol=1e-12, args=(k, m, L))
    return t, sol.y

t, (x1, x2, v1, v2) = solve_coupled(A, 0.0)

fig, axes = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
axes[0].plot(t, x1 * 1000, lw=0.8)
axes[0].set_ylabel("おもり1の位置 x1 [mm]")
axes[1].plot(t, x2 * 1000, lw=0.8, color="tab:orange")
axes[1].set_ylabel("おもり2の位置 x2 [mm]")
axes[1].set_xlabel("時間 t [s]")
for ax in axes:
    ax.grid(True)
plt.show()
```

おもり1の揺れ（上）は、はじめ 50 mm ですが、だんだん小さくなって、5〜6 秒ごろには、ほとんど 0 になります。そのあいだ、おもり2の揺れ（下）が 0 から大きくなり、同じころに 50 mm 近くになります。そのあと、揺れはおもり1へ戻っていき、11 秒ごろにおもり1がまた最大になります。2つのグラフとも、細かい速い揺れ（周期は約 1.8 秒）の外側を、ゆっくり変わる「包み」が囲んでいる形です。細かい揺れの周期は、ばねが無いときの振り子の周期 2.006 s に近い値です（あとで、2.006 s と 1.691 s のあいだの値になることが分かります）。

エネルギーも調べます。おもり1個ぶんの運動エネルギーと振り子の位置エネルギーを、質量 1 kg あたりで $e_i=\tfrac12v_i^2+\tfrac12\frac gLx_i^2$ [J/kg] とします（ばねの分は含めません）。ばねの分 $\tfrac12\frac km(x_1-x_2)^2$ も含めた全体の合計 $E$ は、保存するはずです。

```python
e1 = 0.5 * v1**2 + 0.5 * g / L * x1**2                     # おもり1のエネルギー [J/kg]
e2 = 0.5 * v2**2 + 0.5 * g / L * x2**2                     # おもり2のエネルギー [J/kg]
e_total = e1 + e2 + 0.5 * k / m * (x1 - x2)**2             # ばねの分も入れた合計 [J/kg]

fig, ax = plt.subplots(figsize=(9, 3.5))
ax.plot(t, e1 * 1000, lw=0.8, label="おもり1")
ax.plot(t, e2 * 1000, lw=0.8, label="おもり2")
ax.plot(t, e_total * 1000, "k--", lw=1, label="ばねの分も入れた合計")
ax.set_xlabel("時間 t [s]")
ax.set_ylabel("エネルギー [mJ/kg]")
ax.legend(loc="upper right")
ax.grid(True)
plt.show()

print(f"合計の最大と最小の差 / はじめの値 = {(e_total.max() - e_total.min()) / e_total[0]:.1e}")
```

おもり1とおもり2のエネルギーが、逆向きに増えたり減ったりしています。2つを足しただけの値は、ばねにたくわえられるエネルギーの分だけ少し波打ちますが、ばねの分まで入れた合計は、数値の誤差の範囲（$10^{-9}$ ほど）で一定です。「揺れが移る」とは、**エネルギーがばねを通って移る**ことです。

### 刻みを変えて確かめる

第5回「外から揺らす振動と共振」では、オイラー法の刻みを変えて答えを比べました。ここでは、`solve_ivp` の許容誤差 `rtol`（小さいほど刻みを細かくして解きます）を変えて、答えがどれくらい変わるかを見ます。基準は `rtol=1e-10` の解です。

```python
t_ref, y_ref = solve_coupled(A, 0.0, rtol=1e-10)
for rtol in [1e-3, 1e-4, 1e-6, 1e-8]:
    _, y_r = solve_coupled(A, 0.0, rtol=rtol)
    e_r = 0.5 * y_r[2]**2 + 0.5 * y_r[3]**2 + 0.5 * g / L * (y_r[0]**2 + y_r[1]**2) + 0.5 * k / m * (y_r[0] - y_r[1])**2
    print(f"rtol = {rtol:.0e}：x1 の基準とのずれの最大 = {np.max(np.abs(y_r[0] - y_ref[0])) * 1000:9.5f} mm、"
          f"合計エネルギーの変化 = {(e_r.max() - e_r.min()) / e_r[0]:.1e}")
```

`solve_ivp` の既定値 `rtol=1e-3` だと、40 秒のあいだに x1 が約 1 mm（振れの 2 %）ずれ、エネルギーの合計も 0.5 % ほど変わります。`rtol=1e-6` にすると、ずれは 0.001 mm より小さくなります。この回では `rtol=1e-10` を使います。揺れが長く続く問題では、「エネルギーが一定のはずなら一定になっているか」が、計算の確認になります。

## アニメーションで見る

動きを、アニメーションでも見ましょう。2つの振り子の揺れは 50 mm と小さいので、見やすいように、おもりの横の動きは **5 倍にして** 描いています（実際の動きではなく、見やすくするための拡大です。ひもの長さも、描くときは一定になっていません）。重くならないよう、0〜12 秒を 0.1 秒ごとの 121 コマにしています。

```python
stretch = 5.0                # 横の動きを見やすくする拡大の倍率（描くときだけ）
d_pivot = 0.50               # 2つの支点の間隔 [m]（描くだけで、計算には使わない）
idx = np.arange(0, 12001, 100)           # 0〜12 s を 0.1 s ごとに 121 コマ（t は 0.001 s 刻みの配列）

fig, ax = plt.subplots(figsize=(6, 3))
ax.set_xlim(-0.35, d_pivot + 0.35)
ax.set_ylim(-1.05, 0.05)
ax.set_aspect("equal")
ax.axis("off")
ax.plot([-0.3, d_pivot + 0.3], [0, 0], "k-", lw=3)                 # 天井
(rod1,) = ax.plot([], [], "-", color="gray")
(rod2,) = ax.plot([], [], "-", color="gray")
(spring_line,) = ax.plot([], [], "-", color="tab:green", lw=2)
(bob1,) = ax.plot([], [], "o", color="tab:blue", ms=14)
(bob2,) = ax.plot([], [], "o", color="tab:orange", ms=14)
time_text = ax.text(0.5, 0.0, "", transform=ax.transAxes, ha="center")

def draw(i):
    j = idx[i]
    p1 = (0.0 + stretch * x1[j], -L)                  # おもり1の位置（支点は x=0）
    p2 = (d_pivot + stretch * x2[j], -L)              # おもり2の位置（支点は x=d_pivot）
    rod1.set_data([0.0, p1[0]], [0.0, p1[1]])
    rod2.set_data([d_pivot, p2[0]], [0.0, p2[1]])
    spring_line.set_data([p1[0], p2[0]], [p1[1], p2[1]])
    bob1.set_data([p1[0]], [p1[1]])
    bob2.set_data([p2[0]], [p2[1]])
    time_text.set_text(f"t = {t[j]:.1f} s")
    return rod1, rod2, spring_line, bob1, bob2, time_text

anim = animation.FuncAnimation(fig, draw, frames=len(idx), interval=60, blit=True)
plt.close(fig)               # 静止画が二重に出ないようにする
HTML(anim.to_jshtml())
```

再生ボタンを押すと、青（おもり1）の揺れが小さくなり、オレンジ（おもり2）の揺れが大きくなって、また戻っていくのが見えます（見えにくいときは、再生を遅くしてみましょう）。

## 2つの揺れ方：足し算と引き算で式を分ける

エネルギーが行き来する理由を、式で調べます。連成した2つの式は、そのままでは解きにくいので、**足し算と引き算**をします。

$$
\ddot x_1+\ddot x_2=-\frac gL(x_1+x_2),\qquad
\ddot x_1-\ddot x_2=-\Bigl(\frac gL+\frac{2k}{m}\Bigr)(x_1-x_2)
$$

1つ目は、2つの式を足したものです。ばねの項 $-\frac km(x_1-x_2)$ と $+\frac km(x_1-x_2)$ が打ち消し合います。2つ目は、引いたものです。ばねの項が $-\frac km(x_1-x_2)\times2$ になり、$\frac gL$ に $2k/m$ が加わります。$s=x_1+x_2$、$d=x_1-x_2$ と置くと、

$$
\ddot s=-\omega_1^2\,s,\quad\omega_1=\sqrt{\frac gL},\qquad
\ddot d=-\omega_2^2\,d,\quad\omega_2=\sqrt{\frac gL+\frac{2k}{m}}
$$

です。$s$ と $d$ は、それぞれ**別々の単振動**です（第2回「単振動を式で解く（数学：三角関数と複素数で表す）」の $\ddot x=-\omega^2x$ の形で、解は $\cos$ と $\sin$ の和）。$s$ は2つのおもりの位置の和（重心の動きの2倍）、$d$ は差（おもり2から見たおもり1の位置）です。SymPy で、この足し算と引き算を確かめます。

```python
t_s = sp.symbols("t")
gL, km = sp.symbols("g_L k_m", positive=True)      # g/L と k/m
X1 = sp.Function("x1")(t_s)
X2 = sp.Function("x2")(t_s)
a1 = -gL * X1 - km * (X1 - X2)                      # 運動方程式の右辺（おもり1の加速度）
a2 = -gL * X2 + km * (X1 - X2)                      # おもり2の加速度

# 足したもの：x1'' + x2'' = -(g/L)(x1 + x2) になっているか
print("和：", sp.simplify((a1 + a2) + gL * (X1 + X2)))
# 引いたもの：x1'' - x2'' = -(g/L + 2k/m)(x1 - x2) になっているか
print("差：", sp.simplify((a1 - a2) + (gL + 2 * km) * (X1 - X2)))
```

どちらも 0 になり、足し算と引き算で、2つの式が分かれることが確かめられました。

この2つの単振動が、2つの**揺れ方**に対応します。

- $d=0$（$x_1=x_2$）で $s$ だけが揺れる：2つのおもりが**同じ向きに同じだけ**動く（同相）。ばねは伸び縮みしないので、ばねが無いのと同じです。角振動数は $\omega_1=\sqrt{g/L}$
- $s=0$（$x_1=-x_2$）で $d$ だけが揺れる：2つのおもりが**逆向きに同じだけ**動く（逆相）。ばねが伸び縮みして、そのぶん戻す力が強くなるので、角振動数は大きい $\omega_2=\sqrt{g/L+2k/m}$

逆相のとき、おもり1が右へ $x$ 動くと、おもり2は左へ $x$ 動くので、ばねの伸びは $2x$ です。それぞれのおもりを引くばねの力は $-k\cdot2x$ で、振り子の戻す力 $-(mg/L)x$ に足されます。$2k/m$ の「2」は、この倍です。数値で見ます。

```python
omega1 = np.sqrt(g / L)                   # 同相の揺れの角振動数 [rad/s]
omega2 = np.sqrt(g / L + 2 * k / m)       # 逆相の揺れの角振動数 [rad/s]
print(f"同相：ω1 = {omega1:.4f} rad/s（周期 {2 * np.pi / omega1:.4f} s）")
print(f"逆相：ω2 = {omega2:.4f} rad/s（周期 {2 * np.pi / omega2:.4f} s）")

x0 = 0.030                                  # 最初のずれ [m]
t_a, y_a = solve_coupled(x0, x0, t_end=20.0, n=20001)       # 同相：2つとも同じ向きに同じだけ引いて放す
t_b, y_b = solve_coupled(x0, -x0, t_end=20.0, n=20001)      # 逆相：逆向きに同じだけ引いて放す

print(f"\n同相：|x1 - x2| の最大 = {np.max(np.abs(y_a[0] - y_a[1])):.1e} m、"
      f"x1 と x0 cos(ω1 t) の差の最大 = {np.max(np.abs(y_a[0] - x0 * np.cos(omega1 * t_a))):.1e} m")
print(f"逆相：|x1 + x2| の最大 = {np.max(np.abs(y_b[0] + y_b[1])):.1e} m、"
      f"x1 と x0 cos(ω2 t) の差の最大 = {np.max(np.abs(y_b[0] - x0 * np.cos(omega2 * t_b))):.1e} m")

fig, axes = plt.subplots(1, 2, figsize=(11, 3.5), sharey=True)
for ax, tt, yy, title in [(axes[0], t_a, y_a, "同相（同じ向きに引いて放す）"),
                          (axes[1], t_b, y_b, "逆相（逆向きに引いて放す）")]:
    ax.plot(tt, yy[0] * 1000, label="x1")
    ax.plot(tt, yy[1] * 1000, "--", label="x2")
    ax.set_title(title)
    ax.set_xlabel("時間 t [s]")
    ax.grid(True)
    ax.legend(loc="upper right")
axes[0].set_ylabel("位置 [mm]")
plt.show()
```

同相の初期条件から始めると、2つのおもりは**いつまでも同じ動き**を続け、周期は 2.006 s のままです。揺れは移りません。逆相から始めると、いつまでも**逆の動き**で、周期は少し短い 1.691 s のままです。どちらも、数値の解は $x_0\cos\omega t$ とほぼ完全に一致します（差は $10^{-10}$ m より小さい）。1つの揺れ方だけで始めれば、その揺れ方のまま続くのです。

## 片方だけ引くと、なぜ揺れが移るのか

片方だけ引いて放した場合（$x_1(0)=A$、$x_2(0)=0$、初速度 0）は、$s(0)=d(0)=A$ です。$s$ も $d$ も初速度は 0 ですから、

$$
s=A\cos\omega_1t,\qquad d=A\cos\omega_2t
$$

です。位置に戻すには、$x_1=(s+d)/2$、$x_2=(s-d)/2$ と、足し算と引き算をもう一度します。

$$
x_1=\frac A2\bigl(\cos\omega_1t+\cos\omega_2t\bigr),\qquad
x_2=\frac A2\bigl(\cos\omega_1t-\cos\omega_2t\bigr)
$$

つまり、**片方だけを揺らすのは、同相の揺れ方と逆相の揺れ方を、同じ大きさで重ねる**ことです。この2つの角振動数がちがうので、重ねた結果の見え方が時間とともに変わります。はじめは2つの $\cos$ がそろって足し合わさり、おもり1が大きく、おもり2は打ち消されて 0 になります。しばらくすると、2つの揺れの位相が少しずつずれて、おもり1の側が打ち消されます。

これを三角関数の**和積の公式**で式にします。

$$
\cos a+\cos b=2\cos\frac{a+b}{2}\cos\frac{a-b}{2},\qquad
\cos a-\cos b=-2\sin\frac{a+b}{2}\sin\frac{a-b}{2}
$$

$a=\omega_1t$、$b=\omega_2t$ として、平均の角振動数 $\bar\omega=(\omega_1+\omega_2)/2$ と、差の角振動数 $\Delta=\omega_2-\omega_1$ を使うと、$(a+b)/2=\bar\omega t$、$(a-b)/2=-\Delta t/2$ なので、

$$
x_1=A\cos\frac{\Delta t}{2}\,\cos\bar\omega t,\qquad
x_2=A\sin\frac{\Delta t}{2}\,\sin\bar\omega t
$$

です（$\cos$ は偶関数で $\cos(-\theta)=\cos\theta$、$\sin$ は奇関数で $\sin(-\theta)=-\sin\theta$ を使いました）。$\cos\bar\omega t$ は**速い揺れ**（角振動数 $\bar\omega$ で、ばねが無いときの振り子の揺れとほぼ同じ）、$\cos(\Delta t/2)$ は**ゆっくり変わる振幅**（包み）です。おもり1の振幅は $A|\cos(\Delta t/2)|$ で、おもり2の振幅は $A|\sin(\Delta t/2)|$ です。SymPy で和積の公式と、この解を確かめましょう。

```python
u, v = sp.symbols("u v", real=True)
# cos(u - v) + cos(u + v) = 2 cos u cos v、cos(u - v) - cos(u + v) = 2 sin u sin v を確かめる
print("和の公式：", sp.simplify(sp.expand_trig(sp.cos(u - v) + sp.cos(u + v)) - 2 * sp.cos(u) * sp.cos(v)))
print("差の公式：", sp.simplify(sp.expand_trig(sp.cos(u - v) - sp.cos(u + v)) - 2 * sp.sin(u) * sp.sin(v)))

# a = ω1 t、b = ω2 t を、平均と差で書いたときの解を、数値の解 x1, x2 と比べる
omega_bar = (omega1 + omega2) / 2
delta = omega2 - omega1
x1_formula = A * np.cos(delta * t / 2) * np.cos(omega_bar * t)
x2_formula = A * np.sin(delta * t / 2) * np.sin(omega_bar * t)
print(f"\n数値の解と公式の差の最大：x1 で {np.max(np.abs(x1 - x1_formula)):.1e} m、x2 で {np.max(np.abs(x2 - x2_formula)):.1e} m")
```

和積の公式は、SymPy でも 0 になりました（$u=\bar\omega t$、$v=\Delta t/2$ とすると、$u-v=\omega_1t$、$u+v=\omega_2t$ です）。また、公式の解は数値の解と $10^{-10}$ m 程度で一致します（`solve_ivp` の許容誤差のせいです）。この式が正しいことが、確かめられました。

### うなりの周期

おもり1の振幅 $A|\cos(\Delta t/2)|$ は、$t=0$ で最大 $A$、$\Delta t/2=\pi/2$ つまり $t=\pi/\Delta$ で 0 になります。おもり2の振幅 $A|\sin(\Delta t/2)|$ は、そのとき最大 $A$ です。そのあと、おもり1の振幅は、$t=2\pi/\Delta$ で再び最大になり、揺れ方が 1 周して戻ります（$\cos(\Delta t/2)$ そのものの周期は $4\pi/\Delta$ ですが、振幅は絶対値 $|\cos(\Delta t/2)|$ なので、その半分の $2\pi/\Delta$ ごとに繰り返します）。2つの角振動数が近いと $\Delta$ が小さいので、この揺れの移り変わりは**ゆっくり**で、周期は

$$
T_{\text{うなり}}=\frac{2\pi}{\omega_2-\omega_1}
$$

です。揺れが 1 回移って戻るまでの時間で、片方から他方への移りは、その半分の $\pi/\Delta$ です。こうして、強度（振幅の 2 乗、エネルギーに比例）が周期的に強くなったり弱くなったりする現象を**うなり**といいます。数値の解から、おもり1の包みを求めて、$T_{\text{うなり}}$ と比べます。包みは、`scipy.signal.hilbert` が返す「解析信号」の絶対値で求めます（速い揺れの山の高さをなめらかにつないだ値、くらいの意味で、詳しい説明は省きます。計算した時間の両端の近くでは少し不正確になるので、両端から離れた所で使います）。

```python
t_b60, y_b60 = solve_coupled(A, 0.0, t_end=60.0, n=60001)
env1 = np.abs(hilbert(y_b60[0]))               # おもり1の包み [m]
env2 = np.abs(hilbert(y_b60[1]))               # おもり2の包み [m]

T_beat = 2 * np.pi / delta
print(f"公式：Δ = ω2 - ω1 = {delta:.4f} rad/s、うなりの周期 2π/Δ = {T_beat:.3f} s、移りきるまで π/Δ = {T_beat / 2:.3f} s")

# 包みが最小になる時刻（おもり1がほぼ止まる時刻）を、理論の時刻 π/Δ、3π/Δ、... のまわり ±1.5 s の範囲で探す
minima = []
for i in range(1, 5):
    center = (2 * i - 1) * np.pi / delta
    if center + 1.5 > t_b60[-1]:               # 計算した 60 s の範囲を出たら終わり
        break
    sel = (t_b60 > center - 1.5) & (t_b60 < center + 1.5)
    minima.append(t_b60[sel][env1[sel].argmin()])
print("数値で見つけた、おもり1の揺れがほぼ止まる時刻 [s]：", np.round(minima, 2))
print(f"隣り合う時刻の間隔の平均（これがうなりの周期）= {np.mean(np.diff(minima)):.3f} s")

fig, ax = plt.subplots(figsize=(10, 3.8))
ax.plot(t_b60, y_b60[0] * 1000, lw=0.6, color="tab:blue", label="おもり1")
ax.plot(t_b60, env1 * 1000, "b-", lw=1.5, label="おもり1の包み")
ax.plot(t_b60, env2 * 1000, "-", color="tab:red", lw=1.5, label="おもり2の包み")
ax.plot(t_b60, A * 1000 * np.abs(np.cos(delta * t_b60 / 2)), "k:", lw=1.2, label="公式 $A|\\cos(\\Delta t/2)|$")
for i in range(1, 6):
    ax.axvline(i * T_beat / 2, color="gray", ls=":", lw=0.8)       # π/Δ の整数倍
ax.set_xlabel("時間 t [s]")
ax.set_ylabel("位置・包み [mm]")
ax.legend(loc="upper right", ncol=2)
ax.grid(True)
plt.show()
```

おもり1の揺れが止まる時刻は、数値で 5.38、16.13、26.89、37.65 s でした。理論の $\pi/\Delta=5.378$ s、$3\pi/\Delta=16.13$ s、... に合っていて、間隔の平均は 10.75 s と、公式の $T_{\text{うなり}}=2\pi/\Delta=10.756$ s にほぼ一致しています。包みを描いた曲線は、公式 $A|\cos(\Delta t/2)|$ の点線に重なっています（グラフの左右の端で包みが大きく跳ね上がっているのは、`hilbert` が両端で不正確になるためで、おもりがそう動いたわけではありません）。青の包み（おもり1）と赤の包み（おもり2）は、たがいに逆に増減します。

ばねを硬く（$k$ を大きく）するほど $\omega_2$ が大きくなって $\Delta$ が増え、うなりの周期は短くなります。ばねが弱いとき（$2k/m\ll g/L$）は、$\omega_2=\omega_1\sqrt{1+2k/(m\omega_1^2)}\approx\omega_1+\dfrac{k}{m\omega_1}$（$\sqrt{1+\varepsilon}\approx1+\varepsilon/2$）なので、$\Delta\approx\dfrac{k}{m\omega_1}$ で、うなりの周期は $2\pi m\omega_1/k$ とおよそ $k$ に反比例します。

```python
print("  k [N/m]   うなりの周期（厳密な 2π/(ω2-ω1)）[s]   弱いばねの近似 2π m ω1/k [s]")
for kk in [0.1, 0.25, 0.5, 1.0, 2.0, 5.0]:
    w2_ = np.sqrt(g / L + 2 * kk / m)
    print(f"  {kk:5.2f}   {2 * np.pi / (w2_ - omega1):26.2f}   {2 * np.pi * m * omega1 / kk:28.2f}")
```

$k=0.1\ \mathrm{N/m}$ のような弱いばねでは、近似が約 1 % の違いで合い、うなりの周期が 100 秒ほどにもなります。$k=5\ \mathrm{N/m}$ まで硬くすると、近似は 3 割ほどずれます（そのとき $2k/m=20$ は $g/L\approx9.8$ より大きく、「弱いばね」でなくなっているからです）。

### やってみよう

値を決めたセル（`L = 1.0` から始まるセル）で `k = 0.5` にして、そこから下のセルを順に実行し直し、うなりの周期が約 20.6 s になることを確かめましょう（関数 `rhs` と `solve_coupled` は、定義したときの `k` を使うので、定義のセルも実行し直す必要があります）。また、同じセルの `A` を 0.020 に変えて、うなりの周期は変わりますか。変わらない（小さな振れの範囲では、周期は振れの大きさによらない）理由を、運動方程式が $x$ について 1 次式であることから考えてみましょう。

## 一般の初期条件：2つの揺れ方の足し合わせ

どんな初期条件でも、$s$ と $d$ は独立に揺れるので、運動は「同相の揺れ（角振動数 $\omega_1$）と、逆相の揺れ（角振動数 $\omega_2$）の足し合わせ」で表せます。初速度が 0 のとき、

$$
x_1=\frac{s_0}{2}\cos\omega_1t+\frac{d_0}{2}\cos\omega_2t,\qquad
x_2=\frac{s_0}{2}\cos\omega_1t-\frac{d_0}{2}\cos\omega_2t
$$

です（$s_0=x_1(0)+x_2(0)$、$d_0=x_1(0)-x_2(0)$）。同相だけ（$d_0=0$）なら $\omega_1$ だけ、逆相だけ（$s_0=0$）なら $\omega_2$ だけ。片方だけ引く場合は $s_0=d_0$ で、**2つの揺れ方が同じ大きさ**なので、完全にエネルギーが移ります（おもり1の振幅が 0 まで下がる）。大きさがちがうと、おもり1の振幅は 0 まで下がらず、$\dfrac{|s_0-d_0|}{2}$ と $\dfrac{|s_0+d_0|}{2}$ のあいだを行き来します（例題2）。

ここで、**この回で使ったのは、足し算と引き算だけ**です。2つの物がつながった場合は、これで解けました。たくさんの物がつながったとき（たとえば、弦を 100 個のおもりと考えると）や、おもりの質量やばね定数が違うときは、足し算と引き算だけでは揺れ方が見つかりません。そのような一般の場合に、「揺れ方」と「その角振動数」を系統的に見つけるのが、行列と固有値という数学の道具です。第7回「振動をばらばらの揺れ方に分ける（数学：行列と固有値を急ぎ足で）」で、この回の足し算と引き算が、より一般の方法のどの部分にあたるかを見ながら、その道具を急ぎ足で使えるようにします。

## 実例

### 連成振り子の実験

この回の連成振り子は、理科の教材として実験でもよく見られます。同じ長さの2つの振り子を、水平のひもや軽いばねでつなぎ、片方を揺らすと、揺れが移るのが目で見えます。同相の揺れ方と逆相の揺れ方の周期を、ストップウォッチで測ると、$T_1=2\pi/\omega_1$、$T_2=2\pi/\omega_2$ の差から、つなぎ方（$k$）の強さが分かります（この回の数値で、$T_1=2.006$ s、$T_2=1.691$ s で、およそ 0.3 秒の差です）。

### 音のうなり

同じ音程に近い2つの音叉を同時に鳴らすと、「ウォーン、ウォーン」と音の大きさが周期的に変わって聞こえます。これも、この回と同じうなりです。2つの音の振動数 $f_1$、$f_2$ [Hz] のとき、音を足すと、和積の公式から $\cos2\pi f_1t+\cos2\pi f_2t=2\cos\bigl(\pi(f_2-f_1)t\bigr)\cos\bigl(\pi(f_1+f_2)t\bigr)$ です。音の大きさは $|\cos(\pi(f_2-f_1)t)|$ で変わり、大きくなる回数は 1 秒あたり $|f_2-f_1|$ 回です。440 Hz と 442 Hz の音叉なら、1 秒に 2 回のうなりです。楽器の調律では、うなりがだんだんゆっくりになって消えるように、2つの音を合わせます。

### 分子の揺れ方

二酸化炭素 CO$_2$ は、酸素原子、炭素原子、酸素原子が一直線に並んだ分子です。原子どうしは、ばねのような力でつながっていると見なせます。この分子の伸び縮みの揺れ方は、この回と同じように、2つの形に分かれます。2つの酸素が**逆向き**に動いて炭素が止まる揺れ方（対称伸縮）と、2つの酸素が**同じ向き**に動いて炭素がその逆向きに動く揺れ方（逆対称伸縮）です。2つの揺れ方は角振動数がちがいます。逆対称伸縮は、波数（1 cm あたりの波の数）でおよそ 2350 cm$^{-1}$（波長 4.3 μm）の赤外線を吸収します。対称伸縮は、分子の電気のかたより（双極子モーメント）が変わらないので、赤外線を吸収しません。このほか、分子が折れ曲がる揺れ方（およそ 667 cm$^{-1}$、波長 15 μm）もあり、CO$_2$ の温室効果に主にはたらくのは、地面が出す赤外線の多い波長にあたる、この折れ曲がりの吸収のほうです。ただし、これは3つの物がつながった例で、この回のように足し算と引き算だけで分けられるわけではありません。一般の場合は第7回「振動をばらばらの揺れ方に分ける（数学：行列と固有値を急ぎ足で）」の方法で扱います。

### 補足：ハイゲンスの振り子時計

1665 年、ハイゲンスは、同じ梁（はり）につるした2つの振り子時計が、いつのまにか逆向きの振れでそろって揺れることに気づきました。梁を通した、弱いつながりのためです。ただし、時計は減衰で失うエネルギーを、時計を動かす仕組みで補っていて、梁そのものも揺れます。この回の「減衰のない、弱いばねでつなぐ」モデルとは異なる、**減衰とエネルギーの補給、台の揺れが関わる別の現象**（同期）です。この回のモデルでは、揺れ方はいつまでも保たれ、そろうことはありません。

## 例題

### 例題1

質量 $m=0.20\ \mathrm{kg}$、ひもの長さ $L=0.50\ \mathrm{m}$ の同じ2つの振り子を、ばね定数 $k=0.80\ \mathrm{N/m}$ のばねでつなぎます。$\omega_1$、$\omega_2$ [rad/s] と、うなりの周期 $2\pi/(\omega_2-\omega_1)$ [s] を求めましょう。次に、おもり1を 20 mm 引いて放したときの解を `solve_ivp` で求め、おもり1がほぼ止まる最初の時刻を数値で調べて、$\pi/(\omega_2-\omega_1)$ と比べましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。連成振り子で、おもり1だけを引いて放したとき、おもり1の揺れが最初にほぼ止まる時刻を solve_ivp の結果から求める方法を知りたいです。」

### 例題2

本文と同じ振り子（$L=1.0\ \mathrm{m}$、$m=0.50\ \mathrm{kg}$、$k=1.0\ \mathrm{N/m}$）で、おもり1を 30 mm、おもり2を 10 mm、同じ向きに引いて放します。$s_0=x_1(0)+x_2(0)$ と $d_0=x_1(0)-x_2(0)$ から、おもり1の振幅が動く範囲（最大と最小）を予想しましょう。次に `solve_ivp` で解いて、おもり1の包みの最大と最小を数値で求め、予想と比べましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。x1 = (s0/2) cos(ω1 t) + (d0/2) cos(ω2 t) の形で、2つの cos の振幅がちがうとき、全体の振幅の最大と最小がいくつになるかを知りたいです。」

### 例題3

440 Hz と 444 Hz の2つの音を足した音 $\cos2\pi\cdot440t+\cos2\pi\cdot444t$ を、サンプリング 8000 Hz で 2 秒ぶん作ります（作った信号です）。音の大きさ（`hilbert` の包み）が最小になる時刻を調べ、うなりが 1 秒に何回かを数値で求めましょう。次に SymPy で、和積の公式を使って、$\cos2\pi\cdot440t+\cos2\pi\cdot444t$ が $2\cos(2\pi\cdot2t)\cos(2\pi\cdot442t)$ になることを確かめましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。scipy.signal.hilbert で作った包みの谷（極小）の時刻を、find_peaks を使って求める方法を知りたいです。」

## この回のポイント

- 同じ2つの振り子をばねでつなぐと、$\ddot x_1=-\frac gLx_1-\frac km(x_1-x_2)$、$\ddot x_2=-\frac gLx_2+\frac km(x_1-x_2)$ で、2つの運動がたがいに影響し合う（連成）。足し算 $s=x_1+x_2$ と引き算 $d=x_1-x_2$ を作ると、2つの独立な単振動に分かれ、同じ向きに揺れる「同相」は $\omega_1=\sqrt{g/L}$、逆向きに揺れる「逆相」は $\omega_2=\sqrt{g/L+2k/m}$ になる。どちらか1つの揺れ方だけで始めると、その揺れ方のまま続く
- 片方だけ揺らすと、同相と逆相が同じ大きさで重なる。和積の公式で、$x_1=A\cos\frac{\Delta t}2\cos\bar\omega t$、$x_2=A\sin\frac{\Delta t}2\sin\bar\omega t$（速い揺れ × ゆっくり変わる振幅）となり、揺れが移って戻る周期は $2\pi/(\omega_2-\omega_1)$（うなり）。ばねが弱いほど $\Delta$ が小さく、ゆっくり移る。音のうなりも同じ式で、回数は $|f_2-f_1|$ [回/s]
- ここでは足し算と引き算だけで揺れ方を見つけた。物の数が増えたり、質量が違ったりする一般の場合は、第7回「振動をばらばらの揺れ方に分ける（数学：行列と固有値を急ぎ足で）」の行列と固有値で扱う。数値で解くときは、`rtol` を変えて、エネルギーが保存されているかを確かめる

## 解答

### 例題1の解答

```python
m1, L1, k1, A1 = 0.20, 0.50, 0.80, 0.020
w1_1 = np.sqrt(g / L1)
w2_1 = np.sqrt(g / L1 + 2 * k1 / m1)
d1 = w2_1 - w1_1
print(f"ω1 = {w1_1:.4f} rad/s、ω2 = {w2_1:.4f} rad/s、Δ = {d1:.4f} rad/s")
print(f"うなりの周期 2π/Δ = {2 * np.pi / d1:.3f} s、移りきるまで π/Δ = {np.pi / d1:.3f} s")

t1, y1 = solve_coupled(A1, 0.0, t_end=30.0, n=30001, k=k1, m=m1, L=L1)
env_1 = np.abs(hilbert(y1[0]))
center = np.pi / d1
sel = (t1 > center - 1.0) & (t1 < center + 1.0)
print(f"数値：おもり1がほぼ止まる時刻 = {t1[sel][env_1[sel].argmin()]:.2f} s（理論 π/Δ = {center:.2f} s）")
```

$\omega_1=\sqrt{9.80665/0.5}=4.429\ \mathrm{rad/s}$、$\omega_2=\sqrt{19.613+2\times0.8/0.2}=\sqrt{27.613}=5.255\ \mathrm{rad/s}$ で、$\Delta=0.826\ \mathrm{rad/s}$ です。うなりの周期は $2\pi/\Delta\approx7.61$ s で、おもり1が止まる最初の時刻は、その半分の約 3.80 s です。数値の包みの最小も 3.79 s で、ほぼ合います（差の 0.01 s ほどは、`hilbert` の包みが計算の始まりに近い所で少し不正確になるためです）。

### 例題2の解答

```python
s0, d0 = 0.030 + 0.010, 0.030 - 0.010
print(f"s0 = {s0 * 1000:.0f} mm、d0 = {d0 * 1000:.0f} mm")
print(f"予想：おもり1の振幅の最大 (s0+d0)/2 = {(s0 + d0) / 2 * 1000:.1f} mm、最小 |s0-d0|/2 = {abs(s0 - d0) / 2 * 1000:.1f} mm")

t2, y2 = solve_coupled(0.030, 0.010, t_end=40.0, n=40001)
env_2 = np.abs(hilbert(y2[0]))
core = (t2 > 5.0) & (t2 < 35.0)              # 包みは両端の近くで誤差が大きいので、両端の 5 s ずつを除く
print(f"数値：おもり1の包みの最大 = {env_2[core].max() * 1000:.2f} mm、最小 = {env_2[core].min() * 1000:.2f} mm")
```

$s_0=40\ \mathrm{mm}$、$d_0=20\ \mathrm{mm}$ なので、$x_1=20\cos\omega_1t+10\cos\omega_2t$ [mm] です。2つの $\cos$ がそろったとき振幅は $20+10=30$ mm、逆になったとき $20-10=10$ mm です。数値の包みも、30 mm と 10 mm のあいだを行き来します（両端の 5 s ずつを除くと、差は 0.1 mm ほどです。`hilbert` の包みは、信号が始めと終わりで途切れているため、両端の近くで不正確になります。除く範囲を 2 s ずつにすると、最小が 9.5 mm ほどになり、差が 0.5 mm ほどに増えます）。片方だけ引く場合（$s_0=d_0$）と違い、おもり1は完全には止まりません。

### 例題3の解答

```python
fs = 8000
tt = np.arange(0, 2.0, 1 / fs)
sound = np.cos(2 * np.pi * 440 * tt) + np.cos(2 * np.pi * 444 * tt)
env_s = np.abs(hilbert(sound))

from scipy.signal import find_peaks
valleys, _ = find_peaks(-env_s, prominence=1.0)         # 包みの谷（ほぼ 0 になる所）
valley_t = tt[valleys]
print("谷の時刻 [s]：", np.round(valley_t, 3))
print(f"谷の間隔の平均 = {np.mean(np.diff(valley_t)):.3f} s → 1 秒に {1 / np.mean(np.diff(valley_t)):.1f} 回のうなり")

u2, v2_ = sp.symbols("u v", real=True)
f_a, f_b = 440, 444
lhs = sp.cos(2 * sp.pi * f_a * u2) + sp.cos(2 * sp.pi * f_b * u2)
rhs_ = 2 * sp.cos(2 * sp.pi * (f_b - f_a) / 2 * u2) * sp.cos(2 * sp.pi * (f_a + f_b) / 2 * u2)
print("和積の公式で 0 になるか：", sp.simplify(sp.expand_trig(lhs - rhs_)))
```

谷の時刻は 0.125、0.375、... s と 0.25 s おきに並び、1 秒に 4 回のうなりです（$|444-440|=4$ 回）。和積の公式では、$2\cos(2\pi\cdot2t)\cos(2\pi\cdot442t)$ になり、速い振動は平均の 442 Hz、ゆっくり変わる振幅は $|\cos(2\pi\cdot2t)|$ で、その包みは 1 秒に 4 回ゼロになります（$|\cos|$ は $\cos$ の半分の周期で繰り返すためです）。

次の回：第7回「振動をばらばらの揺れ方に分ける（数学：行列と固有値を急ぎ足で）」
