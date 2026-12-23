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

# 教材3「振動と波」第15回　波の固まりの進み方（波束と群速度）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/3_waves/15_wave_packets.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

**この回でできるようになること**

- 振動数の少し違う2つの波を足すと、速い揺れの山は位相速度 $\omega/q$ で、うなりの包み（波の固まり）は群速度 $\Delta\omega/\Delta q\to d\omega/dq$ で進むことを、和積の公式と図・アニメーションで説明できる
- ガウスの重みで正弦波をたくさん足して波束を作り、分散が無ければ形を保って進み、分散があれば群速度で進みながら広がることを、数値で確かめられる（第8回のおもりの列、深い水の波と浅い水の波で）
- 狭い波束ほど、含まれる波数の幅が広い（幅の積がほぼ一定）ことを数値で示し、光ファイバーでの光のパルスの広がりを見積もれる

**先に済ませておく回**：第8回「たくさんのおもりをつなぐと波になる」（分散関係、位相速度）。第6回「2つの振り子をばねでつなぐ（連成振動）」（うなり）と第11回「音を正弦波に分ける（数学：フーリエ級数）」（正弦波を足して形を作る考え方）も、思い出しながら読みます。

```python
# 先頭のセル：グラフで日本語を使うための準備
!pip install -q matplotlib-fontja
```

```python
import numpy as np
import sympy as sp
import matplotlib.pyplot as plt
import matplotlib_fontja  # 日本語をグラフに出すため
from matplotlib.animation import FuncAnimation
from IPython.display import HTML
from scipy.signal import hilbert
from scipy.integrate import solve_ivp
```

## 船の後ろの波は、どこへ進むのか

船が通ったあとの水面や、池に石を投げたときの波紋を、じっと見たことはあるでしょうか。波が何本か、輪になって広がります。よく見ると、輪の中の**小さな波が、輪全体より速く前へ進んで、輪の前の端で消えていきます**。そして後ろの端には、新しい小さな波が生まれます。波の山1つ1つが進む速さと、波の「固まり」全体が進む速さは、別なのです。

第8回「たくさんのおもりをつなぐと波になる」でも、似たことが見えていました。おもりの列の端を一度だけ押すと、山（パルス）が列を伝わりますが、その速さは $v=a\sqrt{k/m}$ より約 1 % 遅く、進むうちに崩れていきました。そこでは、「いろいろな波長の波が混ざっていて、波長ごとに進む速さが違うから」と言うだけで、正確な説明は第15回に回しました。この回がその回です。

この回では、2つの波を足したうなりが「進む」形から始めて、たくさんの波を足した固まり（波束）の進み方を、おもりの列と水の波で確かめます。最後に、固まりが狭いほどたくさんの波長が要ること（量子力学の入口）と、光ファイバーで光のパルスが広がる様子を見ます。

## 振動数の少し違う2つの波を足す

第6回「2つの振り子をばねでつなぐ（連成振動）」では、振動数が少し違う2つの揺れを足すと、「速い揺れ × ゆっくり変わる振幅」の形（**うなり**）になることを、三角関数の和積の公式で見ました。ここでは、時間だけでなく場所も変わる、**進む波**の2つを足します。

波数 $q_1$、$q_2$ [rad/m]、角振動数 $\omega_1$、$\omega_2$ [rad/s] の、右へ進む同じ大きさの2つの波 $\cos(q_1x-\omega_1t)$ と $\cos(q_2x-\omega_2t)$ を足します。和積の公式 $\cos A+\cos B=2\cos\frac{A+B}{2}\cos\frac{A-B}{2}$ を使うと、

$$
y=\cos(q_1x-\omega_1t)+\cos(q_2x-\omega_2t)=2\cos\Bigl(\frac{\Delta q}{2}\,x-\frac{\Delta\omega}{2}\,t\Bigr)\;\cos(\bar q\,x-\bar\omega\,t)
$$

です。ここで $\Delta q=q_2-q_1$、$\Delta\omega=\omega_2-\omega_1$、$\bar q=\frac{q_1+q_2}{2}$、$\bar\omega=\frac{\omega_1+\omega_2}{2}$ です。うなりと同じ形です。

- 右の $\cos(\bar q\,x-\bar\omega\,t)$ が、速く揺れる波（**搬送波**）です。山は $\bar q\,x-\bar\omega\,t=$ 一定の所にあるので、速さ $\bar\omega/\bar q$ で進みます。これが**位相速度** $v_p=\omega/q$ です（第8回「たくさんのおもりをつなぐと波になる」で出した速さです）
- 左の $2\cos\bigl(\frac{\Delta q}{2}x-\frac{\Delta\omega}{2}t\bigr)$ が、ゆっくり変わる**包み**（振幅）です。包みの山（波が強く重なる所）は $\Delta q\,x-\Delta\omega\,t=0$ の所、つまり $x=\dfrac{\Delta\omega}{\Delta q}\,t$ にあって、速さ $\dfrac{\Delta\omega}{\Delta q}$ で進みます

第6回のうなりでは、包みは時間だけで変わり、周期は $2\pi/\Delta\omega$ でした。進む波では、同じ包みが場所にも広がっていて、固まりとして $2\pi/\Delta q$ [m] ごとに並びます。包みの進む速さを**群速度**といいます（波の「群れ」の速さ、という意味です）。2つの波が近い（$\Delta q$ が小さい）極限では、

$$
v_g=\frac{d\omega}{dq}
$$

です。位相速度は「角振動数 ÷ 波数」（原点と点を結ぶ直線の傾き）、群速度は「分散関係のグラフの、その点での傾き」です。

波の速さが波長によらない（$\omega=vq$）なら、どちらも $v$ で、山も包みも一緒に進みます。違いが出るのは、**分散がある**（$\omega$ が $q$ に比例しない）ときです。例として、深い水の波（水深が波長に比べてずっと深い水面の波。後の節「水の波：深い水と浅い水」で説明します）の分散関係 $\omega=\sqrt{gq}$（$g=9.8$ m/s²）を使います。$q_1=9$、$q_2=11$ rad/m（波長約 0.6 m）の2つの波を足して、様子を見ます。SymPy で、位相速度と群速度の式を作ります。

```python
q_s, g_s = sp.symbols("q g", positive=True)
omega_deep = sp.sqrt(g_s * q_s)                 # 深い水の波の分散関係
v_p_deep = sp.simplify(omega_deep / q_s)        # 位相速度 ω/q
v_g_deep = sp.simplify(sp.diff(omega_deep, q_s))  # 群速度 dω/dq
print("位相速度 v_p =", v_p_deep, "、群速度 v_g =", v_g_deep)
print("v_g / v_p =", sp.simplify(v_g_deep / v_p_deep))
```

群速度は位相速度のちょうど半分です。次のコードで、2つの波の和を描き、包みの山が $\Delta\omega/\Delta q$ で進んでいることを数値でも確かめます（包みは、第6回と同じ `hilbert` で求めます）。

```python
g = 9.8                                    # 重力加速度 [m/s^2]
omega_deep_f = lambda q: np.sqrt(g * q)    # 深い水の波の角振動数 [rad/s]
q1, q2 = 9.0, 11.0                         # 2つの波の波数 [rad/m]（作った値）
q_bar, dq = (q1 + q2) / 2, q2 - q1
dw = omega_deep_f(q2) - omega_deep_f(q1)
print(f"位相速度 ω̄/q̄ = {(omega_deep_f(q1) + omega_deep_f(q2)) / 2 / q_bar:.3f} m/s、"
      f"包みの速さ Δω/Δq = {dw / dq:.3f} m/s、2π/Δq = {2 * np.pi / dq:.2f} m")

def two_waves(x, t):
    return np.cos(q1 * x - omega_deep_f(q1) * t) + np.cos(q2 * x - omega_deep_f(q2) * t)

x = np.linspace(-10, 10, 40001)
fig, axes = plt.subplots(3, 1, figsize=(8, 6), sharex=True)
for ax, t in zip(axes, [0.0, 2.0, 4.0]):
    ax.plot(x, two_waves(x, t), lw=1, label="2つの波の和")
    ax.plot(x, 2 * np.cos(dq / 2 * x - dw / 2 * t), "k--", lw=0.8, label="包み")
    ax.plot(x, -2 * np.cos(dq / 2 * x - dw / 2 * t), "k--", lw=0.8)
    ax.set_ylabel("y")
    ax.set_title(f"t = {t:.0f} s")
    ax.set_xlim(-6, 6)
axes[0].legend(loc="upper right")
axes[-1].set_xlabel("位置 x [m]")
plt.tight_layout()
plt.show()

# 包みの山の位置を、数値（hilbert で求めた包み）で調べて、Δω/Δq t と比べる
for t in [0.0, 2.0, 4.0]:
    env = np.abs(hilbert(two_waves(x, t)))
    x_expected = dw / dq * t
    sel = (x > x_expected - 1.5) & (x < x_expected + 1.5)    # 予想の位置のまわりだけで最大を探す
    print(f"t = {t:.0f} s：包みの山 x = {x[sel][np.argmax(env[sel])]:+.2f} m、Δω/Δq t = {x_expected:+.2f} m")
```

図では、包み（点線）の山が右へゆっくり進みます。波の山（青い線の山）の位置と比べると、山のほうが速く進んで、包みの中を後ろから前へ追い越していくのが分かります。数値でも、包みの山は $\Delta\omega/\Delta q\,t$（約 0.50 m/s × 時間）の位置にあります（`hilbert` で求めた包みは、両端や形の細かさで 0.01 m ほどの誤差が出ます）。

動きを見たほうが分かりやすいので、アニメーションにします。黒い点が包みの山、赤い点が、$t=0$ のとき包みの山にいた波の山（搬送波の山）です。

```python
x_a = np.linspace(-3, 9, 1500)
t_frames = np.linspace(0, 6, 60)
v_p_bar = (omega_deep_f(q1) + omega_deep_f(q2)) / 2 / q_bar    # 山の速さ（位相速度）
v_g_two = dw / dq                                                # 包みの速さ

fig, ax = plt.subplots(figsize=(8, 3))
line, = ax.plot(x_a, two_waves(x_a, 0.0), lw=1)
env_up, = ax.plot(x_a, 2 * np.cos(dq / 2 * x_a), "k--", lw=0.6)
env_dn, = ax.plot(x_a, -2 * np.cos(dq / 2 * x_a), "k--", lw=0.6)
dot_env, = ax.plot([0], [2], "ko", label="包みの山（群速度）")
dot_crest, = ax.plot([0], [2], "ro", label="波の山（位相速度）")
ax.set_xlabel("位置 x [m]")
ax.set_ylabel("y")
ax.set_ylim(-2.5, 2.8)
ax.legend(loc="lower right", fontsize=8)

def update(t):
    line.set_ydata(two_waves(x_a, t))
    env_up.set_ydata(2 * np.cos(dq / 2 * x_a - dw / 2 * t))
    env_dn.set_ydata(-2 * np.cos(dq / 2 * x_a - dw / 2 * t))
    dot_env.set_data([v_g_two * t], [2 * np.cos(0.0)])                   # 包みの山の位置
    dot_crest.set_data([v_p_bar * t], [two_waves(np.array([v_p_bar * t]), t)[0]])   # 波の山の位置
    ax.set_title(f"t = {t:.1f} s")
    return line, env_up, env_dn, dot_env, dot_crest

anim = FuncAnimation(fig, update, frames=t_frames, interval=100, blit=False)
plt.close(fig)               # 静止画が重ねて出ないように閉じる
HTML(anim.to_jshtml())
```

赤い点（波の山）は、黒い点（包みの山）の位置から出発して、包みの中を前へ進み、包みの前の端に来ると、振幅が小さくなって消えていきます（約 3.2 秒で、包みの大きさが 0 の所に来ます。その先は隣の固まりに入り、包みの符号が逆になるので、赤い点は山ではなく谷の位置になります）。これが、船の航跡や波紋で見えた様子（小さな波が固まりの中を前へ出て、前の端で消える）です。

### やってみよう

`q1, q2 = 9.0, 11.0` を `q1, q2 = 9.5, 10.5` に変えて、SymPy の次のコードから動かし直しましょう。包みの長さ $2\pi/\Delta q$ と、包みの速さ $\Delta\omega/\Delta q$ はどうなりますか。式 $v_g=\frac12\sqrt{g/\bar q}$ の値（$\bar q=10$ で約 0.495 m/s）に近づきますか。

## たくさんの波を足すと、1つの固まりになる

2つの波の和は、固まりが $2\pi/\Delta q$ ごとに無限に並んでいます。**1つだけの固まり**（波束）を作るには、2つではなく、波数が少しずつ違う波を**たくさん**足します。ただし、同じ大きさで足すのではなく、中心の波数 $q_0$ に近い波を大きく、遠い波を小さく足します。ここでは、ガウス関数の重みを使います。

$$
y(x,t)=\int A(q)\cos\bigl(qx-\omega(q)\,t\bigr)\,dq,\qquad A(q)=e^{-(q-q_0)^2/(2s^2)}
$$

$s$ [rad/m] は、重みの幅（含まれる波数の広がり）です。コードでは、積分を、$q$ を細かく刻んだ和で近似します。第11回「音を正弦波に分ける（数学：フーリエ級数）」では、振動数が整数倍の正弦波を足して形を作りましたが、ここでは、波数を連続的に変えて足す（和が積分になる）ことになります。

時刻 $t=0$ の形を、重みの幅 $s$ を変えて描きます。深い水の波の $q_0=10$ rad/m（波長約 0.63 m）を中心にします。

```python
def packet(x, t, omega, q0, s, nq=401):
    """ガウスの重み A(q) で正弦波を足した波束 y(x, t)。x は位置の配列 [m]、t は時刻 [s]、
    omega は角振動数を返す関数 omega(q) [rad/s]。積分は、q を刻んだ和で近似する"""
    q = np.linspace(q0 - 6 * s, q0 + 6 * s, nq)
    q = q[q > 0]                                      # 波数は正だけ使う
    A = np.exp(-(q - q0) ** 2 / (2 * s ** 2))         # ガウスの重み
    dq_ = q[1] - q[0]
    phase = np.outer(x, q) - omega(q)[None, :] * t    # 各 (x, q) での位相
    return (A[None, :] * np.cos(phase)).sum(axis=1) * dq_

def center_width(x, y):
    """強さ y^2 を重みにした、固まりの中心 [m] と幅（標準偏差）[m]"""
    inten = y ** 2
    inten = inten / np.trapezoid(inten, x)
    c = np.trapezoid(x * inten, x)
    return c, np.sqrt(np.trapezoid((x - c) ** 2 * inten, x))

q0 = 10.0                                  # 中心の波数 [rad/m]
x = np.linspace(-10, 30, 6001)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
for s in [0.7, 2.0]:
    y = packet(x, 0.0, omega_deep_f, q0, s)
    axes[0].plot(x, y / y.max(), label=f"s = {s} rad/m")
    q_plot = np.linspace(0, 20, 400)
    axes[1].plot(q_plot, np.exp(-(q_plot - q0) ** 2 / (2 * s ** 2)), label=f"s = {s} rad/m")
axes[0].set_xlim(-6, 6)
axes[0].set_xlabel("位置 x [m]")
axes[0].set_ylabel("y（最大値で割った値）")
axes[0].set_title("t = 0 の波束")
axes[0].legend()
axes[1].set_xlabel("波数 q [rad/m]")
axes[1].set_ylabel("重み A(q)")
axes[1].set_title("足した波の重み")
axes[1].legend()
plt.tight_layout()
plt.show()
```

重みの幅が狭い（$s=0.7$）と固まりは広く、重みの幅が広い（$s=2.0$）と固まりは狭くなります。波数の幅が広いほど、たくさんの波長の波が足されて、中心以外の所でほとんど打ち消し合い、狭い範囲だけ残るからです（くわしくは、この回の後半で数値で見ます）。

### 分散が無いとき、あるとき

固まりを進めます。時刻 $t$ では、各波の位相が $qx-\omega(q)t$ になるだけです。比べるために、同じ重み（$q_0=10$、$s=2.0$ rad/m）で、次の2つを作ります。

- 分散が無い波：$\omega=v\,q$。速さ $v$ は、深い水の波の群速度 $v_g=\frac12\sqrt{g/q_0}\approx0.495$ m/s に合わせる
- 深い水の波：$\omega=\sqrt{gq}$

分散が無い波は、すべての成分が同じ速さ $v$ で進むので、$y(x,t)=f(x-vt)$、つまり**形を変えずに速さ $v$ で進む**はずです（第9回「波を式で表す（波動方程式、数学：偏微分を急ぎ足で）」の、$f(x-vt)$ の解です）。

```python
v_g0 = 0.5 * np.sqrt(g / q0)                   # 深い水の波の、q0 での群速度 [m/s]
omega_nd = lambda q: v_g0 * q                  # 分散が無い波（比較用）
s = 2.0
x = np.linspace(-8, 28, 6001)
times = [0.0, 12.0, 24.0]

fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for ax, omega_f, title in [(axes[0], omega_nd, "分散が無い波  ω = v q"),
                           (axes[1], omega_deep_f, "深い水の波  ω = √(g q)")]:
    y_ref = packet(x, 0.0, omega_f, q0, s).max()          # 高さをそろえる基準（t=0 の最大値）
    for i, t in enumerate(times):
        y = packet(x, t, omega_f, q0, s)
        ax.plot(x, y / y_ref - 2.5 * i, lw=1)
        ax.text(26, -2.5 * i + 0.5, f"t = {t:.0f} s", ha="right")
    ax.set_title(title)
    ax.set_xlabel("位置 x [m]")
axes[0].set_ylabel("y（t = 0 の最大値で割り、時刻ごとに下へずらした）")
plt.tight_layout()
plt.show()

print("      分散なし：中心 [m]  幅 [m]    深い水：中心 [m]  幅 [m]   v_g t [m]")
sigma0 = 1 / (s * np.sqrt(2))                  # t=0 の幅（理論）
for t in [0.0, 12.0, 24.0]:
    c1, w1 = center_width(x, packet(x, t, omega_nd, q0, s))
    c2, w2 = center_width(x, packet(x, t, omega_deep_f, q0, s))
    print(f"t = {t:4.1f} s  {c1:12.2f} {w1:8.3f} {c2:14.2f} {w2:8.3f} {v_g0 * t:10.2f}")
```

左（分散が無い）は、形がまったく変わらずに右へ進みます。右（深い水の波）は、固まりの中心はほとんど同じ位置にあり（群速度 $v_g=0.495$ m/s で進む）、ただし**進むほど固まりが広がり、高さが下がります**。固まりの中の波の並び（山の間隔）も、前と後ろで違ってきます。波長の短い成分ほど遅いので、後ろに残るからです。中心の位置は、$v_g t$ と 0.1 m 未満の違い（$t=24$ s で 11.97 m と 11.88 m）で合います。この小さい差は、$v_g(q)$ が $q$ に対して一定でない（波数の小さい成分ほど速い）ため、足した成分全体の平均の速さが、$q_0$ での値よりわずかに大きくなるからです。

広がり方は、$\omega(q)$ を $q_0$ のまわりで $\omega\approx\omega_0+v_g(q-q_0)+\frac12\omega''(q-q_0)^2$（$\omega''=d^2\omega/dq^2$）と展開して見積もれます（途中は省いて、結果だけ使います）。1次の項が「中心の速さ $v_g$」を決め、2次の項が広がりを決めて、幅は

$$
\sigma(t)=\sigma_0\sqrt{1+\Bigl(\frac{\omega''\,t}{2\sigma_0^2}\Bigr)^2},\qquad\sigma_0=\frac{1}{\sqrt2\,s}
$$

になります（幅は、強さ $y^2$ の標準偏差）。$\omega''=0$ が分散の無い波で、広がりません。深い水の波では $\omega''=-\frac14\sqrt g\,q_0^{-3/2}$ です。

```python
omega_pp = -0.25 * np.sqrt(g) * q0 ** -1.5      # 深い水の波の d^2ω/dq^2 [m^2/s]
print(f"σ0 = {sigma0:.3f} m、ω'' = {omega_pp:.5f} m^2/s")
for t in [0.0, 12.0, 24.0]:
    sigma_t = sigma0 * np.sqrt(1 + (omega_pp * t / (2 * sigma0 ** 2)) ** 2)
    _, w2 = center_width(x, packet(x, t, omega_deep_f, q0, s))
    print(f"t = {t:4.1f} s：式の幅 {sigma_t:.3f} m、数値の幅 {w2:.3f} m")
```

式と数値は、数 % の違いで合います（$t=24$ s で 0.911 m と 0.954 m。式は $\omega$ の2次までの近似なので、3次以降の分が残ります。数値の幅は、測り方の誤差ではありません：はじめに広がっていない固まりでは、幅の2乗が「$\sigma_0^2+t^2\times$（含まれる成分の群速度のばらつきの2乗）」とちょうど書け、これで計算しても 0.954 m です。ここでは $s/q_0=0.2$ と、波数の幅が中心の波数に比べて大きいので、2次までの式とのずれが 5 % ほどになります）。$t=24$ s では、幅がはじめの約 2.6 倍（数値では約 2.7 倍）です。群速度は固まり全体が進む速さ、分散の強さ $\omega''$ は固まりの広がる速さを決めます。

### やってみよう

`s = 2.0` を `s = 0.7` に変えて、上の2つのコードセルを動かし直しましょう。固まりの広がりは、速くなりますか、遅くなりますか。式の $\sigma(t)$ から予想して、数値と比べてください（ヒント：はじめに狭い固まりのほうが、広がりが速くなります）。

## おもりの列の波束：第8回で残した「遅れ」

第8回「たくさんのおもりをつなぐと波になる」のおもりの列（$m=0.50$ kg、$k=2.0$ N/m、間隔 $a=0.10$ m）の分散関係は

$$
\omega=2\sqrt{\frac km}\,\sin\frac{qa}{2}
$$

でした。この傾きが群速度です。

$$
v_g=\frac{d\omega}{dq}=a\sqrt{\frac km}\,\cos\frac{qa}{2}=v\cos\frac{qa}{2}
$$

（$v=a\sqrt{k/m}=0.20$ m/s）です。位相速度は $v_p=\omega/q=v\,\dfrac{\sin(qa/2)}{qa/2}$ でした。$qa\ll1$（波長が長い）なら、どちらも $v$ です。$qa$ が大きくなると、どちらも $v$ より小さくなり、$v_g$ のほうが $v_p$ より小さくなります。波長がおもりの間隔の2倍（$qa=\pi$）では $v_g=0$ です（隣り合うおもりが逆向きに動く揺れ方で、固まりは進みません）。

この式が正しいかを、波束で確かめます。ガウスの重みで正弦波を足した波束を、$q_0a=0.3$、1.5、2.5 で進めます。無限に長い列の波は、1つ1つの $\cos(qx-\omega t)$ が（$\omega$ が分散関係を満たす限り）運動方程式を満たすので、足し合わせたものも解です。固まりの中心を時刻ごとに求めて、直線を当てはめて速さを出します。

```python
m, k, a = 0.50, 2.0, 0.10                       # 第8回と同じ値（作った値）
w0 = np.sqrt(k / m)                              # sqrt(k/m) = 2 rad/s
omega_chain = lambda q: 2 * w0 * np.sin(q * a / 2)       # 第8回の分散関係 [rad/s]
v_long = a * w0                                  # 長い波長での速さ v = a sqrt(k/m) [m/s]

x = np.linspace(-5, 40, 6001)
s_chain = 0.5                                    # 重みの幅 [rad/m]
ts = np.array([0.0, 40.0, 80.0])                 # 調べる時刻 [s]
print(f"v = {v_long:.3f} m/s")
print(" q0 a   位相速度 ω/q  群速度の式 v cos(q0 a/2)  固まりの中心から出した速さ  [m/s]")
for q0a in [0.3, 1.5, 2.5]:
    q0_c = q0a / a
    centers = [center_width(x, packet(x, t, omega_chain, q0_c, s_chain))[0] for t in ts]
    speed = np.polyfit(ts, centers, 1)[0]
    print(f"{q0a:4.1f}   {omega_chain(q0_c) / q0_c:11.4f}   {v_long * np.cos(q0a / 2):18.4f}   {speed:24.4f}")
```

固まりの中心の速さは、すべての場合で、群速度の式 $v\cos(q_0a/2)$ と小数第4位（0.0001 m/s）まで、ほぼ合います。位相速度とは合いません。たとえば $q_0a=2.5$ では、位相速度は約 0.152 m/s ですが、固まりは約 0.063 m/s と、半分以下の速さで進みます。

念のため、列全体の運動方程式を `solve_ivp` で解いた結果とも比べます。第8回と同じ形の式（$N=600$ 個、壁は両端）を、波束の形（$q_0a=1.5$）を初期条件にして、$t=100$ s まで解きます。ばらばらの $q$ の波の足し算を、そのまま時刻 0 のずれと速度にします（速度は $\cos(qx-\omega t)$ の時間微分の $t=0$ の値 $\omega\sin qx$ を足します）。精度 `rtol` も2通り試します。波の高さは約 1.2 m と、おもりの間隔 0.10 m より大きく出ますが、運動方程式は線形（全部のずれを同じ倍率で縮めても成り立つ）なので、高さの大きさそのものには意味がなく、形と速さを見ます。

```python
N = 600
x_j = np.arange(1, N + 1) * a                    # おもりの位置 [m]
q0_c, s_c, x_c = 1.5 / a, 0.5, 10.0              # 波束の中心の波数、重みの幅、はじめの中心の位置
q_arr = np.linspace(q0_c - 6 * s_c, q0_c + 6 * s_c, 401)
A_arr = np.exp(-(q_arr - q0_c) ** 2 / (2 * s_c ** 2))
dq_arr = q_arr[1] - q_arr[0]

def exact(xs, t):
    """足し合わせの式（無限に長い列での厳密な解）"""
    return (np.cos(np.outer(xs - x_c, q_arr) - omega_chain(q_arr)[None, :] * t) * A_arr).sum(axis=1) * dq_arr

x_init = exact(x_j, 0.0)                                                              # はじめのずれ [m]
u_init = (np.sin(np.outer(x_j - x_c, q_arr)) * (A_arr * omega_chain(q_arr))).sum(axis=1) * dq_arr   # はじめの速度 [m/s]

def rhs(t, y):
    x_, u_ = y[:N], y[N:]
    x_left = np.r_[0.0, x_[:-1]]                  # 左の壁は動かない
    x_right = np.r_[x_[1:], 0.0]                  # 右の壁も動かない
    return np.r_[u_, (k / m) * (x_right - 2 * x_ + x_left)]

T_end = 100.0
for rtol in [1e-6, 1e-9]:
    sol = solve_ivp(rhs, [0, T_end], np.r_[x_init, u_init], method="DOP853",
                    rtol=rtol, atol=rtol * 1e-3, t_eval=[T_end])
    y_num = sol.y[:N, 0]
    diff = np.abs(y_num - exact(x_j, T_end)).max()
    center_num = np.sum(x_j * y_num ** 2) / np.sum(y_num ** 2)
    print(f"rtol = {rtol:.0e}：足し合わせの式との差の最大 {diff:.1e} m（波の高さの最大 {np.abs(y_num).max():.2f} m）、"
          f"固まりの中心 {center_num:.3f} m")
print(f"群速度の式から：x_c + v cos(q0 a/2) T = {x_c + v_long * np.cos(1.5 / 2) * T_end:.3f} m")
```

運動方程式を解いた結果は、足し合わせの式とほとんど同じで（差は、高さ約 1.2 m に対して $5\times10^{-5}$ m 以下）、`rtol` を厳しくすると、差は $10^{-6}$ m 以下までさらに小さくなります。固まりの中心は、$t=100$ s で約 24.63 m で、群速度から予想した位置（24.63 m）と合っています。位相速度 $v_p=0.18$ m/s で進んでいたら、$t=100$ s で約 28.2 m のはずなので、はっきり違います。

では、第8回「たくさんのおもりをつなぐと波になる」で、列の端を一度だけ押したときの山が約 1 % 遅かったのは、なぜでしょうか。一度だけ押した山は、1つの波数ではなく、波数が 0 から広がった波の足し合わせ（波束）です。含まれる波の群速度は、$v\cos(qa/2)\le v$ で、波数が大きい成分ほど遅くなります。そのため、波数の大きい成分が後ろに取り残され、山は進むうちに後ろへ崩れて、頂上が $v$ より少し遅れます（第8回で見たとおりです）。押す時間を長くすると、山が長くなり、含まれる波数が小さい所に集まるので、遅れが小さくなりました（第8回では約 0.03 %）。これが、群速度で見た説明です（遅れの大きさは、おおよそ、おもりの間隔に比べた山の長さで決まります）。

## 水の波：深い水と浅い水

水面の重力波（重力が元に戻す力になる波。表面張力が効く短い波は除きます）の分散関係は、水深を $h$ [m] として、

$$
\omega^2=g\,q\,\tanh(qh)
$$

です（結果だけ使います。$\tanh x=\dfrac{e^x-e^{-x}}{e^x+e^{-x}}$ は双曲線正接という関数で、$x=0$ で 0、$x$ が大きくなると 1 に近づきます。Python では `np.tanh`）。$qh$ が大きい（水深に比べて波長がずっと短い）ときは $\tanh\to1$ で $\omega=\sqrt{gq}$（**深い水の波**）、$qh$ が小さい（水深に比べて波長が長い）ときは $\tanh x\approx x$ で $\omega\approx\sqrt{gh}\,q$（**浅い水の波**）になります。浅い水の波の速さ $\sqrt{gh}$ は、第12回「波の反射と屈折」で、浅い所で波が遅くなって曲がる話に使ったものです。分散が無いので、浅い水の波は、形を保って進みます。位相速度と群速度を、$qh$ に対して描きます。

```python
h = 1.0                                         # 水深 [m]（形を見るための値）
q = np.linspace(0.01, 6.0, 3000) / h            # 波数 [rad/m]（qh が 0.01〜6）
omega_w = np.sqrt(g * q * np.tanh(q * h))
v_p_w = omega_w / q                              # 位相速度
v_g_w = np.gradient(omega_w, q)                  # 群速度 dω/dq（数値の微分）

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(q * h, v_p_w / np.sqrt(g * h), label="位相速度 ω/q")
ax.plot(q * h, v_g_w / np.sqrt(g * h), label="群速度 dω/dq")
ax.axhline(1, color="gray", lw=0.5)
ax.axhline(0.5, color="gray", lw=0.5)
ax.set_xlabel("波数 × 水深 qh（小さいほど浅い水の波、大きいほど深い水の波）")
ax.set_ylabel("速さ ÷ √(gh)")
ax.legend()
ax.grid(True)
plt.show()

for qh in [0.05, 1.0, 5.0]:
    i = np.argmin(np.abs(q * h - qh))
    print(f"qh = {qh:4.2f}：v_p = {v_p_w[i] / np.sqrt(g * h):.3f} √(gh)、v_g = {v_g_w[i] / np.sqrt(g * h):.3f} √(gh)、v_g/v_p = {v_g_w[i] / v_p_w[i]:.3f}")
```

水深に比べて波長が長い（$qh\ll1$）と、位相速度も群速度も $\sqrt{gh}$ で、分散が無く、$v_g/v_p=1$ です。水深に比べて波長が短い（$qh\gg1$）と、$v_g/v_p=\frac12$ です。その間は連続的につながります。

深い水の波の位相速度は $v_p=\sqrt{g/q}=\sqrt{g\lambda/2\pi}$ なので、**波長の長い波ほど速く**進みます。波長 2 m の波は $v_p\approx1.77$ m/s、$v_g\approx0.88$ m/s です。船や石が水面を乱すと、いろいろな波長の波が同時にできて、波長の長い波ほど先に進みます。そして、固まりの中の山は、$v_p=2v_g$ で固まりの後ろから生まれて前へ出て、前の端で消えます。船の後ろにできるくさび形の模様（半角が約 19.5°）も、この性質から説明されます（この回では導きません）。

浅い水の例が、津波です。津波の波長は、水深（太平洋の深い所で約 4000 m）よりずっと長い（数百 km）ので、浅い水の波の式 $v=\sqrt{gh}$ が使えます。

```python
h_sea = 4000.0                                      # 海の深さ [m]（おおよその値）
v_tsunami = np.sqrt(g * h_sea)
print(f"津波の速さ √(gh) = {v_tsunami:.0f} m/s = 時速 {v_tsunami * 3.6:.0f} km")
```

約 198 m/s で、時速にすると約 710 km です。旅客機の速さに近い速さで、分散がほとんど無いので、形をほぼ保って遠くまで進みます。

## 情報とエネルギーは、群速度で運ばれる

波の山が速く進んでも、波の中身（エネルギーや、パルスの有無という情報）は、山に乗っているのではなく、**固まりに乗って**運ばれます。深い水の波で、山が固まりを追い越していくのに、波のエネルギーが固まりと同じ速さ $v_g$ で進んでいることがその例です。ふつうの場合（吸収が小さく、分散がゆるやかなとき）、エネルギーと情報の伝わる速さは群速度です。（吸収が強い波長の近くでは、式 $d\omega/dq$ で出した群速度が光速を超えたり負になったりして、エネルギーや情報の速さを表さなくなる特別な場合もあります。その場合も、情報が光速より速く伝わることはありません。）


## 狭い固まりほど、たくさんの波長が要る

さきほど、重みの幅 $s$ を大きくすると固まりが狭くなりました。固まりの幅 $\sigma_x$ と、含まれる波数の広がり $\sigma_q$ の関係を数値で調べます。$\sigma_x$ は、強さ $y^2$ の標準偏差で、$\sigma_q$ は、$y$ を FFT（第11回「音を正弦波に分ける（数学：フーリエ級数）」で使った `np.fft.rfft`）で正弦波に分けたときの、強さ $|Y(q)|^2$ の標準偏差です。

```python
x = np.linspace(-40, 40, 2 ** 14, endpoint=False)
dx = x[1] - x[0]
print("   s [rad/m]    σ_x [m]   σ_q [rad/m]   σ_x σ_q")
for s in [0.5, 1.0, 2.0, 4.0]:
    y = packet(x, 0.0, omega_deep_f, 10.0, s, nq=801)       # t = 0 の波束（深い水の波の分散関係は、t=0 では関係しない）
    _, sigma_x = center_width(x, y)
    Y = np.fft.rfft(y) * dx
    q_fft = 2 * np.pi * np.fft.rfftfreq(len(x), dx)          # 波数 [rad/m]
    P = np.abs(Y) ** 2
    P = P / np.trapezoid(P, q_fft)
    q_mean = np.trapezoid(q_fft * P, q_fft)
    sigma_q = np.sqrt(np.trapezoid((q_fft - q_mean) ** 2 * P, q_fft))
    print(f"{s:10.1f}  {sigma_x:9.3f}  {sigma_q:11.3f}  {sigma_x * sigma_q:9.3f}")
```

幅 $\sigma_x$ が半分になるごとに、波数の広がり $\sigma_q$ が 2 倍になり、**積 $\sigma_x\sigma_q$ は 0.5 でほぼ一定**です（$s=4.0$ で 0.503 と少し大きいのは、`packet` が $q>0$ の波だけを足していて、重みの端が切れるためです）。式で見ると、ガウスの重みの強さは $e^{-(q-q_0)^2/s^2}$ なので $\sigma_q=s/\sqrt2$、固まりの強さは $e^{-s^2x^2}$ で $\sigma_x=1/(\sqrt2\,s)$ だから、積は $\frac12$ です。ガウスの形が積を最小にする形で、ほかの形の固まり（たとえば角ばった形）では、積はこれより大きくなります（結果だけ使います）。

$$
\sigma_x\,\sigma_q\ge\frac12
$$

意味をことばで言うと、**固まりを狭くするには、たくさんの波長の波を足さなければならない**、ということです。逆に、波長がほとんど1つの波（$\sigma_q$ が小さい）は、広い範囲に広がっています。「どこにいるか」と「どんな波長か」を、同時には決められません。

時間でも同じです。短い時間だけ続くパルスは、広い振動数の幅を含みます（$\sigma_t\,\sigma_\omega\ge\frac12$）。ラジオや通信で、短いパルスほど広い周波数帯が要るのは、これです。

粒子が波としての性質を持つと考える**量子力学**（教材7「量子力学」）では、波数 $q$ に $\hbar$（プランク定数を $2\pi$ で割ったもの）をかけたものが運動量 $p=\hbar q$ に当たります。そのため、この関係はそのまま「位置の広がりと運動量の広がりの積は $\hbar/2$ 以上」という**不確定性関係**になります。粒子の位置を狭めるほど、運動量が広がる、というのは、粒子の測り方の限界ではなく、波の性質（フーリエ分解の性質）から出てきます。教材7 第7回「波の固まりが動き、広がる」と第14回「位置と運動量は同時に決まらない（不確定性関係）」で、あらためて出会います。

### やってみよう

`for s in [0.5, 1.0, 2.0, 4.0]` を `[0.3, 3.0, 6.0]` に変えて、積が 0.5 のままか見ましょう。$s=6.0$ では、積が 0.5 から大きくずれます（約 1.55）。`packet` の中で、波数の範囲 $q_0\pm6s$ のうち $q>0$ だけを足していること（`q = q[q > 0]`）と、$q_0=10$ rad/m が $s=6$ に比べて小さいことから、理由を考えてみましょう。

## 実例：光ファイバーで、光のパルスが広がる

インターネットの通信は、光ファイバーの中を、短い光のパルスの列として伝わります。ガラス（石英）の屈折率は、光の波長によって少し違うので、光ファイバーも分散のある媒質です（プリズムが白い光を色に分けるのも、屈折率が波長で違うためで、第8回「たくさんのおもりをつなぐと波になる」で触れた「分散」という名前の由来です）。短いパルスはいろいろな波長を含む波束なので、群速度が波長ごとに違い、進むうちに広がります。広がったパルスが、前後のパルスと重なると、読み取れなくなります。これが、光通信の速さの限界の一因です。

光ファイバーの分散は、波長 1 nm あたり、1 km 進んだときに、パルスの到着時間が何 ps（$10^{-12}$ s）ずれるかを表す**分散パラメータ** $D$ で表します。標準的な単一モードのファイバー（光の通り方が1通りだけになるように、芯を細くしたもの）の、波長 1550 nm のあたりの値は、約 $D=17$ ps/(nm·km) です（光通信で使われるよく知られた値で、ファイバーの種類で変わります）。パルスが含む波長の幅を $\Delta\lambda$ [nm]、距離を $L$ [km] とすると、到着時間の広がりは $D\,L\,\Delta\lambda$ です。

短いパルスの波長の幅は、さきほどの「狭いほど広がる」関係で決まります。ガウスの形のパルスの、時間幅（半値全幅：強さが最大の半分になる所で測った幅）$\Delta t$ と、振動数の幅（半値全幅）$\Delta\nu$ の積は、約 0.44 です（もっとも狭い場合。結果だけ使います）。振動数の幅から波長の幅は $\Delta\lambda=\lambda^2\Delta\nu/c$ で出ます。100 km 進んだあとのパルスの幅を、見積もります（広がった幅は、元の幅と広がりを $\sqrt{\Delta t^2+(DL\Delta\lambda)^2}$ で合わせます）。

```python
from scipy.constants import c                    # 真空中の光速 [m/s]
lam = 1550e-9                                    # 波長 [m]
D = 17.0                                         # 分散パラメータ [ps/(nm km)]
L_km = 100.0                                     # ファイバーの長さ [km]
print("入力の幅 Δt [ps]   波長の幅 Δλ [nm]   広がり D L Δλ [ps]   出力の幅 [ps]")
for dt_ps in [100.0, 25.0, 10.0]:
    dnu = 0.441 / (dt_ps * 1e-12)                # 振動数の幅 [Hz]
    dlam_nm = lam ** 2 * dnu / c * 1e9           # 波長の幅 [nm]
    spread = D * L_km * dlam_nm                  # 分散による広がり [ps]
    out = np.hypot(dt_ps, spread)                # 出力の幅 [ps]
    print(f"{dt_ps:14.0f}   {dlam_nm:16.3f}   {spread:17.0f}   {out:12.0f}")
```

幅 100 ps のパルス（1 秒に約 100 億個送る速さ、10 Gbit/s に近い間隔）は、100 km で約 117 ps に広がるだけです。しかし、25 ps、10 ps と短くすると、波長の幅が広がるので、出力は 242 ps、約 600 ps へと、**短いパルスほど大きく広がります**（作った値での見積もりです。実際の通信では、分散のほとんど無い波長を使う、逆向きに分散するファイバーで戻す、受信側の信号処理で補正するなどの工夫をしています）。

## 例題

### 例題1

深い水の波（$\omega=\sqrt{gq}$）で、波長が 0.5 m、2 m、100 m のとき、位相速度 $v_p$ と群速度 $v_g$ を求めましょう。$v_p=\sqrt{g\lambda/2\pi}$ と $v_g=v_p/2$ を使って計算し、$v_g=d\omega/dq$ を、$q$ をわずかに変えた差（$\Delta\omega/\Delta q$）で確かめましょう。100 m の波（沖のうねり）は、1 時間で何 km 進みますか（群速度で、エネルギーが進む距離）。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。深い水の波の位相速度を、波長から求める式と、群速度を数値の微分で確かめる方法を知りたいです。」

### 例題2

第8回のおもりの列の分散関係 $\omega=2\sqrt{k/m}\sin(qa/2)$（$m=0.50$ kg、$k=2.0$ N/m、$a=0.10$ m）で、$q_0a=2.0$ のまわりの2つの波 $q_0a\pm\delta$ を足したときの包みの速さ $\Delta\omega/\Delta q$ を、$\delta=0.4$、0.1、0.02 で求め、群速度の式 $v\cos(q_0a/2)$ からのずれ（%）を比べましょう。$\delta$ が小さいほど、ずれがどうなるかを説明してください。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。2つの波数 q0 a ± δ での角振動数の差を、波数の差で割って、微分の式の値と比べる方法を知りたいです。」

### 例題3

`packet` と `center_width`、`np.fft.rfft` を使って、$q_0=10$ rad/m で重みの幅 $s=1.0$ rad/m の波束（$t=0$）の $\sigma_x\sigma_q$ を求めましょう。次に、$s=3.0$ rad/m にして、$\sigma_x$ と $\sigma_q$ が、それぞれ何倍になったか、積はどうなったかを答えましょう（`x` は本文と同じ `np.linspace(-40, 40, 2 ** 14, endpoint=False)` でよい）。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。波形を FFT して、波数ごとの強さの平均と標準偏差を求める方法を知りたいです。」

### 例題4

光ファイバー（$D=17$ ps/(nm·km)、波長 1550 nm）で、幅 25 ps のパルスの出力の幅が、元の幅の 2 倍になるのは、何 km 進んだときでしょうか。本文の見積もり（$\Delta\nu\,\Delta t=0.441$、$\Delta\lambda=\lambda^2\Delta\nu/c$、出力の幅 $=\sqrt{\Delta t^2+(DL\Delta\lambda)^2}$）を使って、$L$ について解きましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。出力の幅が入力の幅の2倍になる条件を、距離 L についての式にする方法を知りたいです。」

## この回のポイント

- 振動数の少し違う2つの波を足すと、速い揺れの山は位相速度 $\omega/q$ で、うなりの包み（固まり）は群速度 $\Delta\omega/\Delta q\to d\omega/dq$ で進む。分散が無い（$\omega=vq$）なら両方 $v$ で、固まりは形を保つ。分散があると、固まりは群速度で進みながら、広がる
- 第8回のおもりの列では $v_g=v\cos(qa/2)$ で、固まりの中心の速さが数値でそれと合う（位相速度とは合わない）。深い水の波は $v_g=v_p/2$（固まりの中を山が前へ追い越す）、浅い水の波は分散が無い（$\sqrt{gh}$）。ふつうの場合、エネルギーと情報は群速度で運ばれる
- 固まりの幅 $\sigma_x$ と、含まれる波数の広がり $\sigma_q$ の積は $\ge\frac12$（ガウスの形で等号）。狭い固まりほど、たくさんの波長が要る。量子力学の不確定性関係の入口。光ファイバーで短い光のパルスほど大きく広がるのも、この関係と分散から見積もれる

## 解答

### 例題1の解答

```python
g = 9.8
for lam_w in [0.5, 2.0, 100.0]:
    q_w = 2 * np.pi / lam_w
    v_p = np.sqrt(g * lam_w / (2 * np.pi))
    v_g_formula = v_p / 2
    dq_small = q_w * 1e-4                              # 波数をわずかに変える [rad/m]
    v_g_num = (np.sqrt(g * (q_w + dq_small)) - np.sqrt(g * (q_w - dq_small))) / (2 * dq_small)
    print(f"波長 {lam_w:6.1f} m：v_p = {v_p:.3f} m/s、v_g（式）= {v_g_formula:.3f} m/s、v_g（差）= {v_g_num:.3f} m/s")
v_swell = np.sqrt(g * 100.0 / (2 * np.pi)) / 2           # 波長 100 m の群速度 [m/s]
print(f"100 m のうねりが 1 時間に進む距離 = {v_swell * 3600 / 1000:.1f} km")
```

位相速度は 0.88 m/s、1.77 m/s、12.5 m/s と、波長が長いほど速く、群速度はその半分です（差分で求めた値と一致）。100 m のうねりは、群速度約 6.2 m/s で、1 時間に約 22.5 km 進みます（時速 22 km ほど）。遠くの嵐でできた長いうねりが、先に岸に着くのは、長い波ほど速いからです。

### 例題2の解答

```python
m, k, a = 0.50, 2.0, 0.10
w0 = np.sqrt(k / m)
omega_chain = lambda q: 2 * w0 * np.sin(q * a / 2)
q0a = 2.0
v_g_exact = a * w0 * np.cos(q0a / 2)
print(f"群速度の式 v cos(q0 a/2) = {v_g_exact:.5f} m/s")
for delta in [0.4, 0.1, 0.02]:
    q_lo, q_hi = (q0a - delta) / a, (q0a + delta) / a
    v_env = (omega_chain(q_hi) - omega_chain(q_lo)) / (q_hi - q_lo)
    print(f"δ = {delta:5.2f}：Δω/Δq = {v_env:.5f} m/s、ずれ = {(v_env / v_g_exact - 1) * 100:+.3f} %")
```

ずれは、$\delta=0.4$ で約 $-0.7$ %、0.1 で約 $-0.04$ %、0.02 で約 $-0.002$ % と、$\delta$ が小さいほど小さくなります（ずれは $\delta^2$ にほぼ比例して、$\delta$ が 1/4 になると 1/16 になります）。2つの波が近いほど、包みの速さは、$d\omega/dq$（曲線の接線の傾き）に近づく、ということです。$q_0a$ のまわりで対称に取ると、$\omega''$ による分が打ち消し合い、もう一段高い微分（$\omega'''$）による $\delta^2$ の大きさのずれだけが残るからです。

### 例題3の解答

```python
x = np.linspace(-40, 40, 2 ** 14, endpoint=False)
dx = x[1] - x[0]
results = {}
for s in [1.0, 3.0]:
    y = packet(x, 0.0, omega_deep_f, 10.0, s, nq=801)
    _, sigma_x = center_width(x, y)
    Y = np.fft.rfft(y) * dx
    q_fft = 2 * np.pi * np.fft.rfftfreq(len(x), dx)
    P = np.abs(Y) ** 2
    P = P / np.trapezoid(P, q_fft)
    q_mean = np.trapezoid(q_fft * P, q_fft)
    sigma_q = np.sqrt(np.trapezoid((q_fft - q_mean) ** 2 * P, q_fft))
    results[s] = (sigma_x, sigma_q)
    print(f"s = {s}：σ_x = {sigma_x:.3f} m、σ_q = {sigma_q:.3f} rad/m、積 = {sigma_x * sigma_q:.3f}")
print(f"s を 3 倍にしたときの比：σ_x は {results[3.0][0] / results[1.0][0]:.3f} 倍、σ_q は {results[3.0][1] / results[1.0][1]:.3f} 倍")
```

$s=1.0$ で $\sigma_x\approx0.707$ m、$\sigma_q\approx0.707$ rad/m、積は 0.5 です。$s=3.0$ では、$\sigma_x$ は約 1/3 倍（0.236 m）、$\sigma_q$ は 3 倍（2.12 rad/m）で、積は 0.5 のままです。

### 例題4の解答

```python
from scipy.constants import c
lam, D, dt_ps = 1550e-9, 17.0, 25.0
dnu = 0.441 / (dt_ps * 1e-12)                  # 振動数の幅 [Hz]
dlam_nm = lam ** 2 * dnu / c * 1e9             # 波長の幅 [nm]
# 出力 = sqrt(dt^2 + (D L dλ)^2) = 2 dt  →  D L dλ = sqrt(3) dt
L_km = np.sqrt(3) * dt_ps / (D * dlam_nm)
print(f"波長の幅 Δλ = {dlam_nm:.3f} nm、L = {L_km:.1f} km")
print(f"確かめ：出力の幅 = {np.hypot(dt_ps, D * L_km * dlam_nm):.1f} ps（入力 {dt_ps:.0f} ps の 2 倍）")
```

波長の幅は約 0.141 nm で、$L=\sqrt3\,\Delta t/(D\,\Delta\lambda)\approx18$ km です。25 ps のパルスは、18 km 進むだけで、幅が2倍になります（作った値での見積もりです）。

次の回：第16回「通してやってみる」
