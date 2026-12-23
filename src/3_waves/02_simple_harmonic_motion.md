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

# 教材3「振動と波」第2回　単振動を式で解く（数学：三角関数と複素数で表す）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/3_waves/02_simple_harmonic_motion.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

**この回でできるようになること**

- ばねの運動方程式 $m\ddot{x}=-kx$ の解 $x=A\cos(\omega t+\phi)$ を、振幅・角振動数・位相の意味を言いながら使い、初期条件から $A$ と $\phi$ を決める
- 三角関数の微分と、SymPy（式を記号のまま計算するライブラリ）を使って、解が正しいことを確かめる。数値で解いた答えと比べ、許容誤差で答えがどう変わるかを見る
- 複素数（オイラーの公式）を使って単振動を「回転の影」として表し、運動エネルギーとばねの位置エネルギーの和が一定であることを数値で確かめる

**先に済ませておく回**：教材2「力学」第1部 第8回「ばねにつけたおもりの振動（単振動）」と第10回「位置エネルギーとエネルギーの保存」を読んでいると分かりやすい（この回の中でも要点は復習します）。複素数は、この回の中で最初から説明します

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

## ばねの運動方程式をもう一度

ばねにつないだおもりを考えます。ばねが自然の長さ（伸びても縮んでもいない長さ）のときのおもりの位置を $x=0$ とし、右向きを正とします。おもりの質量を $m$ [kg]、ばね定数を $k$ [N/m] とすると、ばねがおもりを引く力は $-kx$ [N] です（フックの法則。ばねの伸びが小さいあいだだけ成り立つ近似で、マイナスは「ずれと逆向きに戻そうとする」ことを表します）。摩擦や空気の抵抗は無視します。

運動方程式「質量 × 加速度 = 力」は、加速度を位置の時間についての 2 回微分 $\ddot{x}=d^2x/dt^2$ と書いて、次のようになります。

$$
m\ddot{x} = -kx
$$

この式が言っているのは「**位置 $x$ が正の方向にずれているほど、加速度が負の向きに大きくなる**」ということです。右にずれれば左へ、左にずれれば右へ戻されるので、おもりは行ったり来たりします。この回では、この式を満たす関数 $x(t)$ を、式で求めます。

両辺を $m$ で割り、$\omega^2 = k/m$ とおくと、次の形になります（$\omega$ はギリシャ文字「オメガ」。あとで意味が分かります）。

$$
\ddot{x} = -\omega^2 x,\qquad \omega=\sqrt{\frac{k}{m}}
$$

次元（単位）を確かめます。$k/m$ の単位は $(\mathrm{N/m})/\mathrm{kg}=(\mathrm{kg\cdot m/s^2})/(\mathrm{m\cdot kg})=1/\mathrm{s^2}$ なので、$\omega$ の単位は $1/\mathrm{s}$（ふつうは「rad/s」と書きます）です。

## 三角関数の微分を急ぎ足で

「2 回微分すると、元の関数に $-\omega^2$ をかけたものになる関数」を探します。そんな関数として思いつくのが、三角関数の $\cos$ と $\sin$ です。次の事実を使います（三角関数の微分は、教材1「物理のための数学」第1部 第5回「三角関数・指数関数・対数関数の微分と積分」で扱う題材です。ここでは結果だけ使います）。

- $\dfrac{d}{d\theta}\sin\theta=\cos\theta$
- $\dfrac{d}{d\theta}\cos\theta=-\sin\theta$（マイナスが付く）

ここで $\theta$ は角度で、**ラジアン** という単位で測ります。半径 1 の円の弧の長さで角度を表す方法で、円を一周すると $2\pi$ rad（$360^\circ$ のこと）です。上の2つの式はラジアンで測ったときだけ、きれいな形になります。

もう1つ、「中身が $\omega t$ のとき」の微分が要ります。$\theta=\omega t$ とおくと、$\theta$ は時間 $t$ に比例して増え、1 秒あたり $\omega$ だけ増えます。このとき、中身の変わる速さ $\omega$ が前に出ます（合成関数の微分）。

$$
\frac{d}{dt}\cos(\omega t)=-\omega\sin(\omega t),\qquad
\frac{d}{dt}\sin(\omega t)=\omega\cos(\omega t)
$$

これを2回使うと、

$$
\frac{d^2}{dt^2}\cos(\omega t)=\frac{d}{dt}\bigl(-\omega\sin(\omega t)\bigr)=-\omega^2\cos(\omega t)
$$

となって、$\ddot{x}=-\omega^2x$ の形になります。SymPy で、この微分が合っているかを確かめましょう。SymPy は、$x$ や $t$ を数ではなく記号のまま扱って、微分や式の変形をしてくれるライブラリです。

```python
t = sp.symbols("t", real=True)             # 時間 [s]
omega = sp.symbols("omega", positive=True)  # 角振動数 [rad/s]

f = sp.cos(omega * t)
print("1回微分:", sp.diff(f, t))
print("2回微分:", sp.diff(f, t, 2))
# 2回微分 + omega^2 * f が 0 になるか（運動方程式 x'' = -omega^2 x を満たすか）
print("x'' + omega^2 x =", sp.simplify(sp.diff(f, t, 2) + omega**2 * f))
```

最後が 0 になりました。つまり $\cos(\omega t)$ は $\ddot{x}=-\omega^2x$ を満たします。$\sin(\omega t)$ も同じです。

## 単振動の解：振幅・角振動数・位相

$\cos(\omega t)$ や $\sin(\omega t)$ を定数倍して足したものも、この式を満たします（式が $x$ について「1次」なので、足したり定数倍したりしても成り立ちます。「線形」といいます）。そこで、次の形にまとめて書きます。

$$
x(t)=A\cos(\omega t+\phi)
$$

3つの量の意味は次のとおりです。

- **振幅** $A$ [m]：位置の最大値。中心から端までの距離で、$A\ge0$ にとります
- **角振動数** $\omega=\sqrt{k/m}$ [rad/s]：1 秒あたりに位相が何ラジアン進むか。$\omega t$ が $2\pi$ だけ増えると 1 回振動するので、**周期** $T=2\pi/\omega$ [s]、振動数 $f=1/T=\omega/(2\pi)$ [Hz]（1 秒あたりの振動の回数）です
- **位相** $\omega t+\phi$ [rad]：振動のどこにいるかを表す角度。特に $\phi$（初期位相）は、$t=0$ のときの位相です

$T=2\pi/\omega=2\pi\sqrt{m/k}$ となり、第1回「この教材での AI の使い方」で使った周期の式と一致します。$A$ と $\omega$ のうち、$\omega$ は $m$ と $k$ だけで決まり、振幅 $A$ にはよりません。大きく振れても小さく振れても、周期は同じです（ばねが理想的なときの話です）。

まず、この形が本当に運動方程式を満たすか、SymPy で確かめます。

```python
A, phi = sp.symbols("A phi", real=True)    # 振幅 [m]、初期位相 [rad]
m, k = sp.symbols("m k", positive=True)    # 質量 [kg]、ばね定数 [N/m]

x_expr = A * sp.cos(omega * t + phi)
# m x'' + k x を計算し、omega^2 = k/m を入れて 0 になるかを見る
residual = m * sp.diff(x_expr, t, 2) + k * x_expr
print(sp.simplify(residual.subs(k, m * omega**2)))
```

0 になるので、$\omega=\sqrt{k/m}$ なら $x=A\cos(\omega t+\phi)$ は運動方程式の解です。$A$ と $\phi$ はどんな値でもかまいません。では、この2つは何で決まるのでしょうか。

## 初期条件から A と φ を決める

ばねの運動方程式は 2 階の微分方程式なので、解を1つに決めるには条件が 2 つ要ります。ふつうは、**初期条件**、つまり「$t=0$ のときの位置 $x_0$ [m] と速度 $v_0$ [m/s]」を与えます。「どこから、どんな速さで動かし始めたか」です。

速度は位置の微分で、$v(t)=\dot{x}=-A\omega\sin(\omega t+\phi)$ です。$t=0$ を入れると、

$$
x_0=A\cos\phi,\qquad v_0=-A\omega\sin\phi
$$

2つの式を変形すると $A\cos\phi=x_0$、$A\sin\phi=-v_0/\omega$ で、2乗して足すと $\cos^2\phi+\sin^2\phi=1$ から、

$$
A=\sqrt{x_0^2+\left(\frac{v_0}{\omega}\right)^2},\qquad
\phi=\text{「}(x_0,\,-v_0/\omega)\text{ の向きの角度」}
$$

が得られます。$\phi$ は、2つの量の向きを同時に見る必要があるので、Python では `np.arctan2(y, x)`（点 $(x,y)$ の向きの角度を、象限も考えて返す関数）を使い、`phi = np.arctan2(-v0 / omega, x0)` と書きます。

具体的な数で計算しましょう。$m=0.5\ \mathrm{kg}$、$k=200\ \mathrm{N/m}$ のばねのおもりを、$x_0=0.05\ \mathrm{m}$ 引いたところから、右向きに $v_0=0.5\ \mathrm{m/s}$ の速さで動かし始めたとします。

```python
m_val, k_val = 0.5, 200.0    # 質量 [kg]、ばね定数 [N/m]
x0, v0 = 0.05, 0.5           # 初期位置 [m]、初期速度 [m/s]

w = np.sqrt(k_val / m_val)   # 角振動数 [rad/s]
A_val = np.sqrt(x0**2 + (v0 / w)**2)   # 振幅 [m]
phi_val = np.arctan2(-v0 / w, x0)      # 初期位相 [rad]
T_val = 2 * np.pi / w                  # 周期 [s]
print(f"ω = {w:.2f} rad/s、周期 T = {T_val:.3f} s、振動数 f = {1/T_val:.2f} Hz")
print(f"振幅 A = {A_val:.4f} m、初期位相 φ = {phi_val:.4f} rad")

# 決めた A, φ が初期条件を満たすか確かめる
print(f"x(0) = {A_val*np.cos(phi_val):.4f} m（x0 = {x0}）")
print(f"v(0) = {-A_val*w*np.sin(phi_val):.4f} m/s（v0 = {v0}）")
```

$\omega=20\ \mathrm{rad/s}$ で、周期は約 0.314 s です。振幅は 5 cm より少し大きい約 5.6 cm になりました。最初に 5 cm の位置にいて、さらに右へ動いているので、5 cm より先まで行くからです。初期位相は負の値（約 $-0.46$ rad）で、これは「$t=0$ のときは、最大位置よりも少し手前の位相にいる」ことを意味します。グラフにしましょう。

```python
t_arr = np.linspace(0, 0.8, 400)                       # 時間 [s]
x_arr = A_val * np.cos(w * t_arr + phi_val)            # 位置 [m]
v_arr = -A_val * w * np.sin(w * t_arr + phi_val)       # 速度 [m/s]

fig, ax = plt.subplots(2, 1, sharex=True, figsize=(7, 5))
ax[0].plot(t_arr, x_arr)
ax[0].axhline(A_val, color="gray", linestyle="--", label="振幅 A")
ax[0].axhline(-A_val, color="gray", linestyle="--")
ax[0].set_ylabel("位置 x [m]")
ax[0].legend()
ax[0].grid(True)
ax[1].plot(t_arr, v_arr, color="tab:red")
ax[1].set_xlabel("時間 t [s]")
ax[1].set_ylabel("速度 v [m/s]")
ax[1].grid(True)
plt.show()
```

位置が最大のとき（山）は速度が 0、位置が 0 を通るときは速さが最大です。速さの最大値は $A\omega$ で、ここでは $0.0559\times20\approx1.12\ \mathrm{m/s}$ です。速度のグラフが、位置のグラフより 1/4 周期だけ早く進んでいることも見てとれます。

### やってみよう

初期条件を `x0, v0 = 0.05, 0.0`（5 cm 引いて静かに放す）に変えて、振幅と初期位相を求めましょう。初期位相は $0$ になるはずです（`-0.0000` と表示されても、0 のことです）。さらに `x0, v0 = 0.0, 0.5`（つりあいの位置から、速さ 0.5 m/s で打ち出す）では、初期位相が約 $-\pi/2$ になることも確かめてください。終わったら `x0, v0 = 0.05, 0.5` に戻し、上の 2 つのセル（振幅を求めるセルとグラフのセル）を順に実行し直しておきます（あとの節でも使うため）。

## SymPy で微分方程式を直接解く

ここまでは、解の形を「当てて」確かめました。SymPy には、微分方程式を記号のまま解いてくれる `dsolve` があります。運動方程式を入れて、初期条件も与えて解かせてみましょう。

```python
t = sp.symbols("t", real=True)
m, k = sp.symbols("m k", positive=True)
x0_s, v0_s = sp.symbols("x0 v0", real=True)  # 初期位置、初期速度
x = sp.Function("x")                          # 解きたい関数 x(t)

eq = sp.Eq(m * x(t).diff(t, 2), -k * x(t))   # m x'' = -k x
print("初期条件なし：")
print(sp.dsolve(eq, x(t)))

sol = sp.dsolve(eq, x(t), ics={x(0): x0_s, x(t).diff(t).subs(t, 0): v0_s})
print("初期条件つき：")
print(sol)
```

初期条件なしの解には、まだ決まっていない定数 `C1`、`C2` が残ります。2 階の微分方程式なので、自由な定数が 2 つあるのです。初期条件をつけると、この定数が決まって、$x_0\cos(\omega t)+(v_0/\omega)\sin(\omega t)$ という形が出てきます（`sqrt(k)/sqrt(m)` が $\omega$ のことです）。

これは、先ほどの $A\cos(\omega t+\phi)$ と同じものでしょうか。$\cos(\omega t+\phi)=\cos\omega t\cos\phi-\sin\omega t\sin\phi$（加法定理）に、$A\cos\phi=x_0$、$A\sin\phi=-v_0/\omega$ を入れると、

$$
A\cos(\omega t+\phi)=x_0\cos\omega t+\frac{v_0}{\omega}\sin\omega t
$$

となって、確かに同じです。数値でも確かめましょう。

```python
# dsolve の答えに、先ほどと同じ数値を入れて、A cos(ωt+φ) と比べる
x_sym = sol.rhs.subs({m: m_val, k: k_val, x0_s: x0, v0_s: v0})
x_from_sympy = sp.lambdify(t, x_sym, "numpy")   # 記号の式を、NumPy で計算できる関数にする

diff_max = np.max(np.abs(x_from_sympy(t_arr) - A_val * np.cos(w * t_arr + phi_val)))
print(f"2つの式の差の最大値 = {diff_max:.2e} m")
```

差は $10^{-17}$ m くらい（計算機の丸め誤差）で、実質的に同じ関数です。

## 数値で解いた答えと比べる

SciPy の `solve_ivp`（微分方程式を、時間を細かく刻んで数値で少しずつ解く関数。運動方程式を数値で解く話は教材2「力学」第1部 第6回「運動方程式をコンピュータで解く」で扱います）でも、同じ運動を解いてみましょう。解析解（式で書いた解）と数値解を比べ、**許容誤差を変えると答えがどう変わるか** を見ます。

`solve_ivp` には、位置と速度をまとめた `[x, v]` の時間変化の式を渡します。$\dot{x}=v$、$\dot{v}=-(k/m)x$ です。`rtol`（相対許容誤差。小さいほど細かい刻みで計算する）を変えて、10 秒間の答えを解析解と比べます。

```python
def spring_rhs(t, y):
    # y = [位置 x, 速度 v]。x' = v、v' = -(k/m) x
    return [y[1], -(k_val / m_val) * y[0]]

t_eval = np.linspace(0, 10, 2001)   # 比べる時刻 [s]
x_exact = A_val * np.cos(w * t_eval + phi_val)

for rtol in [1e-3, 1e-6, 1e-9]:
    sol_num = solve_ivp(spring_rhs, [0, 10], [x0, v0], t_eval=t_eval,
                        rtol=rtol, atol=1e-12)
    err = np.max(np.abs(sol_num.y[0] - x_exact))
    # nfev は、右辺の式を計算した回数（細かく刻むほど増える）
    print(f"rtol = {rtol:.0e}：解析解との差の最大値 = {err:.2e} m（式を計算した回数 {sol_num.nfev}）")
```

`rtol` を小さくするほど、計算の回数は増え、解析解との差は小さくなります（`t_eval` は答えを書き出す時刻を指定するだけで、計算の刻みそのものは `solve_ivp` が `rtol` に合わせて自分で決めます）。`rtol=1e-3` では、10 秒（約 32 回の振動）のあいだに約 3 mm（振幅の 6 % ほど）のずれがたまりますが、`1e-9` ではほとんど見えません。数値で解くときは、このように **許容誤差を変えても答えがあまり変わらないことを確かめる** のが大切です。解析解があるときは、それと直接比べれば、誤差そのものを測れます。

### やってみよう

`rtol` を `1e-2` にしてみましょう。誤差はどれくらいに増えますか。また、解く時間を 10 秒から 100 秒に伸ばすと（`t_eval` と `[0, 10]` の両方を変えます）、`rtol=1e-3` のときの誤差はどうなりますか。終わったら、`rtol` も時間も元に戻して実行し直しておきます（`t_eval` を 100 秒のままにすると、次の節のセルがエラーになります）。

## 運動エネルギーと位置エネルギーの和は一定

ばねの位置エネルギー（ばねが伸び縮みしていることでたまっているエネルギー）は $\tfrac12kx^2$ [J] です。ばねを $0$ から $x$ まで伸ばすあいだ、引く力は $0$ から $kx$ までまっすぐ増えるので、した仕事は「底 $x$、高さ $kx$ の三角形の面積」$\tfrac12\cdot x\cdot kx$ になるからです（教材2「力学」第1部 第10回「位置エネルギーとエネルギーの保存」で扱う題材です）。運動エネルギー $\tfrac12mv^2$ と足した全エネルギーを $E$ とします。

$$
E=\frac12mv^2+\frac12kx^2
$$

解 $x=A\cos(\omega t+\phi)$、$v=-A\omega\sin(\omega t+\phi)$ を入れると、$m\omega^2=k$ を使って

$$
E=\frac12kA^2\sin^2(\omega t+\phi)+\frac12kA^2\cos^2(\omega t+\phi)=\frac12kA^2
$$

となり、時間によらず一定です。位置エネルギーが減ると運動エネルギーが増える、という形でエネルギーがやりとりされています。単位も、$\mathrm{N/m}\times\mathrm{m^2}=\mathrm{N\cdot m}=\mathrm{J}$ で合っています。数値で確かめましょう。

```python
# 解析解のエネルギー
KE = 0.5 * m_val * v_arr**2      # 運動エネルギー [J]
PE = 0.5 * k_val * x_arr**2      # ばねの位置エネルギー [J]
E_total = KE + PE
print(f"全エネルギーの最小 {E_total.min():.6f} J、最大 {E_total.max():.6f} J")
print(f"0.5 k A^2 = {0.5 * k_val * A_val**2:.6f} J")

plt.plot(t_arr, KE, label="運動エネルギー")
plt.plot(t_arr, PE, label="ばねの位置エネルギー")
plt.plot(t_arr, E_total, "k--", label="和（全エネルギー）")
plt.xlabel("時間 t [s]")
plt.ylabel("エネルギー [J]")
plt.legend()
plt.grid(True)
plt.show()
```

全エネルギーは約 0.3125 J で一定です。運動エネルギーと位置エネルギーは、交互に増えたり減ったりしますが、周期は位置の振動の半分で（位置が 1 往復するあいだに、運動エネルギーは 2 回山になります）、足すとちょうど一定になります。

数値で解いた結果でもエネルギーが保存されるかは、確かめる価値があります。数値計算がエネルギーを少しずつ失ったり増やしたりしていないか、という検査になるからです。

```python
for rtol in [1e-3, 1e-6, 1e-9]:
    sol_num = solve_ivp(spring_rhs, [0, 10], [x0, v0], t_eval=t_eval,
                        rtol=rtol, atol=1e-12)
    E_num = 0.5 * m_val * sol_num.y[1]**2 + 0.5 * k_val * sol_num.y[0]**2
    drift = (E_num[-1] - E_num[0]) / E_num[0]
    print(f"rtol = {rtol:.0e}：10 秒後のエネルギーの変化の割合 = {drift:+.2e}")
```

許容誤差が粗いと、エネルギーが少しずつ変わっていきます（`rtol=1e-3` では 10 秒で約 0.4 % 減ります。本物の運動では変わらないので、これは数値計算のせいで生じた誤差です）。`rtol` を小さくすると、変化は小さくなります。

### やってみよう

質量を `m_val = 2.0`、ばね定数はそのまま、初期条件を `x0, v0 = 0.05, 0.0` にして、全エネルギーを計算しましょう。値を変えたら、振幅を求めるセル、位置と速度のグラフのセル、エネルギーのグラフのセルの順に実行し直します。$\tfrac12kx_0^2$（静かに放すとき、最初は運動エネルギーが 0）と一致しますか。終わったら `m_val = 0.5`、`x0, v0 = 0.05, 0.5` に戻し、同じ 3 つのセルを実行し直しておきます。

## 複素数で単振動を表す

三角関数の解は、$\sin$ と $\cos$ の足し算や位相のずれが出てきて、式変形が少し面倒です。そこで、物理ではよく **複素数** を使います。この節で、複素数を最初から説明します（教材1「物理のための数学」第1部 第12回「複素数と、指数関数と三角関数をつなぐ式（オイラーの公式）」でも扱います）。

### 複素数とは

2乗すると $-1$ になる数を考えて、$i$ と書き、**虚数単位** といいます（$i^2=-1$）。2乗すると $-1$ になる実数はないので、$i$ は新しく作った数です。実数 $a$、$b$ を使った $z=a+bi$ を **複素数** といい、$a$ を実部（$\mathrm{Re}\,z$）、$b$ を虚部（$\mathrm{Im}\,z$）といいます。たとえば $z=3+4i$ の実部は 3、虚部は 4 です。計算は、$i$ を文字のように扱い、$i^2$ が出たら $-1$ に置き換えるだけです。

複素数は、**横軸を実部、縦軸を虚部とした平面（複素平面）の点** として描けます。点 $(a,b)$ が $a+bi$ です。原点からの距離を **絶対値** $|z|=\sqrt{a^2+b^2}$、実軸（横軸）の正の向きから測った角度を **偏角** といいます。$z=3+4i$ なら $|z|=5$ です。Python では虚数単位を `1j` と書きます。

```python
z = 3 + 4j
print("実部:", z.real, "、虚部:", z.imag)
print("絶対値:", abs(z))
print("偏角 [rad]:", np.angle(z))
print("z の 2 乗:", z**2, "（(3+4i)^2 = 9 + 24i + 16 i^2 = -7 + 24i）")
print("i の 2 乗:", 1j**2)
```

### オイラーの公式

次の式が、この回でいちばん大事な式です。**オイラーの公式** といいます（$e$ は自然対数の底 2.718…、$\theta$ はラジアンで測った角度）。

$$
e^{i\theta}=\cos\theta+i\sin\theta
$$

右辺は、複素平面の点 $(\cos\theta,\ \sin\theta)$ です。これは **原点を中心とする半径 1 の円の上で、実軸から角度 $\theta$ の位置にある点** で、絶対値はいつも 1 です。つまり $e^{i\theta}$ は「$\theta$ が増えると、円の上を反時計回りに回る点」を表します。

この式は、指数関数と三角関数を無限に長い式（テイラー展開）で書いて並べて比べる、というやり方で導くのがふつうです（テイラー展開は教材1「物理のための数学」第1部 第6回「近くを直線や放物線で近づける（テイラー展開）」、オイラーの公式は同じ第1部 第12回「複素数と、指数関数と三角関数をつなぐ式（オイラーの公式）」で扱う題材です）。ここでは導き方は追わず、結果として受け入れて、数で確かめます。

```python
theta = np.pi / 3   # 60 度 [rad]
lhs = np.exp(1j * theta)
rhs = np.cos(theta) + 1j * np.sin(theta)
print("e^{iθ} =", lhs)
print("cosθ + i sinθ =", rhs)
print("絶対値:", abs(lhs))

# 特別な場合：θ = π のとき e^{iπ} = -1
print("e^{iπ} =", np.exp(1j * np.pi))
```

$\theta=\pi$ では $e^{i\pi}=-1$ となります（誤差で虚部が $10^{-16}$ 程度残っています）。半周回ると $-1$ の位置に着く、という意味です。

オイラーの公式で、$\theta=\omega t+\phi$ とします。$\theta$ は時間とともに一定の速さ $\omega$ で増えるので、$e^{i(\omega t+\phi)}$ は **複素平面の単位円の上を、一定の角速度 $\omega$ で回る点** です。そして、この点の **実部**（横軸への射影、つまり「影」）が $\cos(\omega t+\phi)$ です。単振動 $x=A\cos(\omega t+\phi)$ は、**半径 $A$ の円の上を一定の速さで回る点の、横軸への影** になっています。

$$
x(t)=\mathrm{Re}\left[A\,e^{i(\omega t+\phi)}\right]
$$

図にしてみましょう。

```python
t_demo = np.linspace(0, T_val, 400)                       # 1 周期 [s]
z_demo = A_val * np.exp(1j * (w * t_demo + phi_val))      # 複素平面の点（円運動）

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(z_demo.real, z_demo.imag)
idx = 70   # ある時刻の点に印を付ける
ax[0].plot(z_demo[idx].real, z_demo[idx].imag, "ro")
ax[0].plot([z_demo[idx].real, z_demo[idx].real], [z_demo[idx].imag, 0], "r:")
ax[0].plot(z_demo[idx].real, 0, "rs")
ax[0].set_xlabel("実部 [m]（これが位置 x）")
ax[0].set_ylabel("虚部 [m]")
ax[0].set_title("複素平面：半径 A の円の上を回る点")
ax[0].set_aspect("equal")
ax[0].grid(True)

ax[1].plot(t_demo, z_demo.real)
ax[1].plot(t_demo[idx], z_demo[idx].real, "rs")
ax[1].set_xlabel("時間 t [s]")
ax[1].set_ylabel("実部 = 位置 x [m]")
ax[1].set_title("その影が単振動")
ax[1].grid(True)
plt.tight_layout()
plt.show()
```

左の図で、点が円の上を 1 周すると、右の図で単振動が 1 周期ぶん進みます。左の赤い四角（影）が、右の赤い四角の高さに対応しています。

### 複素数にすると何が楽になるのか

$z(t)=A\,e^{i(\omega t+\phi)}$ を時間で微分してみます。指数関数の微分は $\dfrac{d}{dt}e^{at}=ae^{at}$ で、$a$ が複素数でも成り立ちます。$a=i\omega$ の場合は、オイラーの公式と三角関数の微分で確かめられます。

$$
\frac{d}{dt}e^{i\omega t}=\frac{d}{dt}\bigl(\cos\omega t+i\sin\omega t\bigr)=-\omega\sin\omega t+i\omega\cos\omega t=i\omega\bigl(\cos\omega t+i\sin\omega t\bigr)=i\omega\,e^{i\omega t}
$$

（3つめの等号は、右辺を展開して $i^2=-1$ を使うと左辺に戻ることで確かめられます。）$z=A\,e^{i(\omega t+\phi)}=A\,e^{i\phi}\,e^{i\omega t}$（指数法則は複素数でも成り立ちます）は $e^{i\omega t}$ に定数をかけたものなので、

$$
\dot{z}=i\omega z,\qquad \ddot{z}=(i\omega)^2z=-\omega^2z
$$

となって、微分が「$i\omega$ をかける」計算になります。$\ddot{z}=-\omega^2z$ なので、$z$ は運動方程式を満たし、実部を取った $x=\mathrm{Re}\,z$ も満たします。$z=x+iy$（$x$、$y$ は実数の関数）と書くと、$\ddot{z}=\ddot{x}+i\ddot{y}$、$-\omega^2z=-\omega^2x-i\omega^2y$ で、$\omega^2$ は実数なので、両辺の実部どうしを比べると $\ddot{x}=-\omega^2x$ が出るからです（式の係数が実数であることが大事です）。三角関数の微分の符号や位相の入れ替わりを覚えなくても、$i\omega$ をかけるだけで済みます。

位相の $e^{i\phi}$ と振幅 $A$ は、ひとまとめにして **複素振幅** $C=A\,e^{i\phi}$ と書くことが多いです。すると $x(t)=\mathrm{Re}\,[C\,e^{i\omega t}]$ となります。オイラーの公式から $C=A\cos\phi+iA\sin\phi$ で、これは複素平面で原点から距離 $A$、角度 $\phi$ の点です。つまり **複素数 $C$ ひとつに、振幅（$|C|$）と初期位相（$C$ の偏角）が入っています**。

なお、この回では時間の部分を $e^{+i\omega t}$ と書きました。本や分野によっては $e^{-i\omega t}$ と書くこともあり、そのときは複素振幅の虚部の符号が逆になります（実部を取れば同じ運動です）。ほかの本や AI の答えと比べるときは、どちらの書き方かを先に確かめましょう。

初期条件からも、$C$ がすぐ求まります。$t=0$ で $x_0=\mathrm{Re}\,C$、$v_0=\mathrm{Re}\,[i\omega C]=-\omega\,\mathrm{Im}\,C$ なので、$C=x_0-i\,v_0/\omega$ です。先ほど（$x_0=0.05\ \mathrm{m}$、$v_0=0.5\ \mathrm{m/s}$）の数で確かめましょう。

```python
C = x0 - 1j * v0 / w     # 複素振幅 [m]
print(f"|C| = {abs(C):.4f} m（先ほどの A = {A_val:.4f} m）")
print(f"C の偏角 = {np.angle(C):.4f} rad（先ほどの φ = {phi_val:.4f} rad）")

# x(t) = Re[C e^{iωt}] が、先ほどの解析解と一致するか
x_complex = (C * np.exp(1j * w * t_arr)).real
print(f"差の最大値 = {np.max(np.abs(x_complex - x_arr)):.2e} m")

# 速度も v = Re[iω C e^{iωt}] で出せる
v_complex = (1j * w * C * np.exp(1j * w * t_arr)).real
print(f"速度の差の最大値 = {np.max(np.abs(v_complex - v_arr)):.2e} m/s")
```

三角関数で求めた結果と、複素数で求めた結果が一致しました。

ここで、複素数を使うときの注意が1つあります。**実際の位置は実部だけです**。複素数の $z$ そのものはおもりの位置ではなく、計算のための道具です。この回では、運動方程式が $x$ について 1 次（線形）なので、複素数で計算して最後に実部を取ればよいのです。$x$ の2乗が入るエネルギーのような量は、$z$ を2乗してから実部を取るのではなく、先に実部（本物の $x$）を取ってから計算します。

### やってみよう

`x0, v0 = 0.0, 0.5` として `C` を作り直し、`abs(C)` と `np.angle(C)` を調べましょう。さきほどの「やってみよう」で求めた振幅と初期位相（約 $-\pi/2$）と一致しますか。

## 実例：自動車のゆれを単振動と見る

身近な例で使ってみましょう。自動車は、車体を 4 つのばね（サスペンション）で支えています。ふつうの乗用車の車体は、段差を乗り越えたあと、上下に 1 秒に 1 回ほどゆっくり揺れます（乗り心地のよい車ほど、ゆっくり揺れるように作られています）。ここでは、車体の質量を $m=1200\ \mathrm{kg}$（大人 4 人が乗った乗用車くらい）、揺れの振動数を $f=1\ \mathrm{Hz}$ として、全体のばねの硬さを見積もります。4 つのばねをまとめて 1 つのばね定数 $k$ と見なし、車体が傾かずにまっすぐ上下する揺れだけを考える、おおざっぱなモデルです。上下の揺れでは重力もかかりますが、重力は一定の力なので、つりあいの位置（人が乗って少し沈んだ位置）がずれるだけです。つりあいの位置からのずれを $x$ とすれば、同じ $m\ddot{x}=-kx$ になります。

$\omega=2\pi f$ と $\omega=\sqrt{k/m}$ から $k=m\omega^2$ です。

```python
m_car = 1200.0                 # 車体の質量 [kg]
f_car = 1.0                    # 上下の揺れの振動数 [Hz]
omega_car = 2 * np.pi * f_car  # 角振動数 [rad/s]
k_car = m_car * omega_car**2   # 4 つをまとめたばね定数 [N/m]
print(f"k = {k_car:.0f} N/m（1 つのばねあたり {k_car / 4:.0f} N/m）")

# 段差で 5 cm 沈んだ位置から静かに揺れ始めたとして
A_car = 0.05                   # 振幅 [m]
a_max = A_car * omega_car**2   # 最大の加速度 [m/s^2]
v_max = A_car * omega_car      # 最大の速さ [m/s]
print(f"最大の速さ {v_max:.2f} m/s、最大の加速度 {a_max:.2f} m/s^2（重力加速度 9.8 m/s^2 の {a_max/9.8:.2f} 倍）")
E_car = 0.5 * k_car * A_car**2
print(f"揺れのエネルギー {E_car:.0f} J")
```

ばね定数は 4.7 万 N/m ほどで（1 つあたり 1.2 万 N/m ほど）、1 つのばねを 1 cm 縮めるのに約 120 N（質量 12 kg ほどの物の重さ）が要る硬さです。最大の加速度は約 2 m/s² で、重力加速度の 2 割ほどなので、ゆるやかな揺れとして体に感じられます。振幅が同じなら、振動数が 2 倍になると最大加速度は 4 倍になります（$a_{\max}=A\omega^2$）。ガタガタと細かい揺れが不快に感じられる理由の1つです。

このモデルが使えるのは、次の範囲だけです。

- ばねの力が縮みに比例する（フックの法則が成り立つ）範囲の揺れであること。大きく沈んでばねが縮みきるような揺れには使えない
- 揺れを弱める仕組み（ダンパー）を無視していること。実際の車はダンパーで揺れがすぐ弱まり、1〜2 回揺れると収まるように作られている。だから単振動として見てよいのは、揺れ始めの振動数や速さ・加速度のおおよその大きさを見積もるときだけ。弱まっていく揺れは第4回「だんだん弱まる振動（減衰振動）」で扱う
- タイヤ自体のばねや、前後の傾きの揺れは考えていない

## 例題

### 例題1

質量 $m=0.2\ \mathrm{kg}$ のおもりを、ばね定数 $k=80\ \mathrm{N/m}$ のばねにつなぎ、つりあいの位置から $0.03\ \mathrm{m}$ 引いて静かに放しました。角振動数 $\omega$ [rad/s]、周期 $T$ [s]、振幅 $A$ [m]、最大の速さ [m/s] を求めましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。ばねの単振動で、角振動数 ω が k と m から決まる式と、静かに放したときの振幅が何になるかを知りたいです。」

### 例題2

質量 $m=0.5\ \mathrm{kg}$、ばね定数 $k=200\ \mathrm{N/m}$ のばねのおもりが、$t=0$ のとき $x_0=0.02\ \mathrm{m}$、$v_0=0.6\ \mathrm{m/s}$ でした。振幅 $A$ と初期位相 $\phi$ を求め、$x(0)$ と $v(0)$ が元の値に戻ることを確かめましょう。さらに、全エネルギーが $\tfrac12mv_0^2+\tfrac12kx_0^2$ と $\tfrac12kA^2$ で一致することも確かめてください。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。x(0)=A cosφ、v(0)=-Aω sinφ から、A と φ を Python の np.arctan2 で求める手順を知りたいです。」

### 例題3

複素振幅 $C=0.04-0.03i\ \mathrm{m}$ で、$x(t)=\mathrm{Re}\,[C\,e^{i\omega t}]$（$\omega=20\ \mathrm{rad/s}$）と表される単振動があります。振幅 $A$ と初期位相 $\phi$ を求め、$t=0.1\ \mathrm{s}$ の位置を、複素数のまま計算して実部を取る方法と、$A\cos(\omega t+\phi)$ の方法の両方で求めて、一致することを確かめましょう。また、$t=0$ での速度も求めましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。Python で複素数 C の絶対値と偏角を求める関数と、複素数の実部を取る方法を教えてください。」

## この回のポイント

- ばねの運動方程式 $m\ddot{x}=-kx$ の解は $x=A\cos(\omega t+\phi)$（$\omega=\sqrt{k/m}$、周期 $T=2\pi/\omega$）。$A$ と $\phi$ は初期位置と初期速度で決まり、$\omega$ は $A$ によらない
- 解は、SymPy で運動方程式に入れて確かめられる。数値で解くときは、許容誤差を変えて、解析解（あれば）と比べる。運動エネルギーと位置エネルギーの和 $\tfrac12kA^2$ は一定になる
- オイラーの公式 $e^{i\theta}=\cos\theta+i\sin\theta$ により、単振動は「複素平面の円運動の影（実部）」として、$x=\mathrm{Re}\,[Ce^{i\omega t}]$ と書ける。微分は $i\omega$ をかけるだけ

## 解答

### 例題1の解答

```python
m1, k1, x01 = 0.2, 80.0, 0.03
omega1 = np.sqrt(k1 / m1)
T1 = 2 * np.pi / omega1
A1 = x01                      # 静かに放す（v0 = 0）ので、振幅は初期の引き伸ばし
v_max1 = A1 * omega1
print(f"ω = {omega1:.2f} rad/s、T = {T1:.3f} s、A = {A1} m、最大の速さ = {v_max1:.2f} m/s")
```

$\omega=\sqrt{80/0.2}=20\ \mathrm{rad/s}$、$T=2\pi/20\approx0.314\ \mathrm{s}$、$A=0.03\ \mathrm{m}$、最大の速さは $A\omega=0.6\ \mathrm{m/s}$ です。静かに放した（$v_0=0$）ので、振幅は最初に引いた距離そのものです。

### 例題2の解答

```python
m2, k2 = 0.5, 200.0
x02, v02 = 0.02, 0.6
w2 = np.sqrt(k2 / m2)
A2 = np.sqrt(x02**2 + (v02 / w2)**2)
phi2 = np.arctan2(-v02 / w2, x02)
print(f"A = {A2:.4f} m、φ = {phi2:.4f} rad")
print(f"x(0) = {A2*np.cos(phi2):.4f} m、v(0) = {-A2*w2*np.sin(phi2):.4f} m/s")
print(f"E（初期値から）= {0.5*m2*v02**2 + 0.5*k2*x02**2:.4f} J")
print(f"E（0.5 k A^2） = {0.5*k2*A2**2:.4f} J")
```

$\omega=20\ \mathrm{rad/s}$、$v_0/\omega=0.03\ \mathrm{m}$ なので、$A=\sqrt{0.02^2+0.03^2}\approx0.0361\ \mathrm{m}$、$\phi=\arctan2(-0.03,\,0.02)\approx-0.983\ \mathrm{rad}$ です。$x(0)=0.02\ \mathrm{m}$、$v(0)=0.6\ \mathrm{m/s}$ に戻り、エネルギーは両方とも $0.13\ \mathrm{J}$ で一致します。

### 例題3の解答

```python
C3 = 0.04 - 0.03j        # 複素振幅 [m]
w3 = 20.0                # 角振動数 [rad/s]
A3 = abs(C3)
phi3 = np.angle(C3)
print(f"A = {A3:.4f} m、φ = {phi3:.4f} rad")

t3 = 0.1
x_a = (C3 * np.exp(1j * w3 * t3)).real
x_b = A3 * np.cos(w3 * t3 + phi3)
print(f"t = 0.1 s の位置：複素数から {x_a:.5f} m、三角関数から {x_b:.5f} m")

v0_3 = (1j * w3 * C3).real
print(f"v(0) = {v0_3:.3f} m/s")
```

$A=|C|=\sqrt{0.04^2+0.03^2}=0.05\ \mathrm{m}$、$\phi=\arg C\approx-0.6435\ \mathrm{rad}$（約 $-37^\circ$）です。$t=0.1\ \mathrm{s}$ では $\omega t=2\ \mathrm{rad}$ で、どちらの方法でも約 $0.0106\ \mathrm{m}$ になります。速度は、$\dot{x}(0)=\mathrm{Re}\,[i\omega C]=\mathrm{Re}\,[20i(0.04-0.03i)]=\mathrm{Re}\,[0.6+0.8i]=0.6\ \mathrm{m/s}$ です。

次の回：第3回「振り子：小さく振れるときと大きく振れるとき」
