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

# 教材3「振動と波」第13回　干渉と回折（2つのすき間を通る光）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/3_waves/13_interference_diffraction.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

**この回でできるようになること**

- 2つの点から出る波を重ねた2次元の図で、強め合う所と弱め合う所が道のりの差（波長の整数倍か、半整数倍か）で決まることを読み、ヤングの2つのすき間の実験で、明るい点の間隔 $\Delta y\approx L\lambda/d$ と、その近似が成り立つ条件を、正確な道のり差と数値で比べて確かめ、明るさ（強度）が複素数の足し算から $\cos^2$ の形になることを導ける
- すき間の幅があると回折が起きることを、「すき間の中の多くの点から出る波を足す」数値計算で再現し、$(\sin\beta/\beta)^2$ の形、2つのすき間の模様が「干渉 × 回折」であること、すき間の数 $N$ を増やすと明るい線が鋭くなること（回折格子）を説明できる
- CD・DVD の虹色、レーザーポインターの実験、スピーカーの音の干渉、音が角を回り込むのに光が回り込みにくい理由を、波長との比べ方で説明できる

**先に済ませておく回**：第10回「波の重ね合わせと定常波（弦の振動）」（重ね合わせの原理）、第2回「単振動を式で解く（数学：三角関数と複素数で表す）」（複素数で波を表す規約 $e^{+i\omega t}$ の実部を取る）、第12回「波の反射と屈折」（波面、ホイヘンスの原理の考え方）。

```python
# 先頭のセル：グラフで日本語を使うための準備
!pip install -q matplotlib-fontja
```

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib_fontja  # 日本語をグラフに出すため
from scipy import constants
from scipy.optimize import brentq
```

## 光が波だと分かったのは「縞」のおかげ

光が粒なのか波なのか、17世紀から議論がありました。1800年代のはじめ、ヤング（イギリス）が、**2つの細いすき間を通した光をスクリーンに映すと、明るい縞と暗い縞が交互に並ぶ**ことを示しました。ただの粒が2つのすき間を通るなら、すき間の後ろに2本の明るい帯ができるだけのはずです。縞ができるのは、波が重なって強め合ったり弱め合ったりするからです。第10回「波の重ね合わせと定常波（弦の振動）」で見た重ね合わせの原理が、光でも成り立つ、ということです。

この回では、まず2つの点から出る波を重ねた図を描き、強め合う線と弱め合う線を見ます。次にそれを光のすき間の実験に当てはめ、明るさを計算します。最後に、すき間に幅があるとどうなるか（**回折**）と、すき間をたくさん並べるとどうなるか（**回折格子**、CD や DVD の虹色）を見ます。

## 2つの点から出る波を重ねる

水を張った水槽に、2本の棒を同じリズムで上下させて波を出す場面を考えます。2つの点（波源）の位置は $x=\pm d/2$ [m]、$y=0$ とし、振動数も、振動の位相（いつ山になるか）も同じとします。波源から距離 $r$ [m] の所の波は、第2回「単振動を式で解く（数学：三角関数と複素数で表す）」の規約（$e^{+i\omega t}$ の実部を取る）で

$$
\Psi(r,t)=\frac{1}{\sqrt{r}}\,e^{i(\omega t-kr)}
$$

と書けます。$k=2\pi/\lambda$ [rad/m] は波数で、$\omega t-kr$ が位相です（波は $r$ が増える向き、つまり波源から遠ざかる向きに進みます）。2次元の水面では、広がる波の円周が長くなる分だけ振幅が小さくなるので、振幅に $1/\sqrt{r}$ を付けました（波が運ぶエネルギーは振幅の2乗に比例し（後の節「明るさは振幅の2乗」）、それが長さ $2\pi r$ の円周に薄まるので、振幅の2乗が $1/r$、振幅が $1/\sqrt{r}$ になる、と考えます。波源から波長より十分離れた所で成り立つ形で、きちんとした導出は扱わず、ここでは結果だけ使います）。2つの波源の波は、そのまま足します（重ね合わせの原理）。

$$
\Psi=\Psi_1+\Psi_2=e^{i\omega t}\left(\frac{e^{-ikr_1}}{\sqrt{r_1}}+\frac{e^{-ikr_2}}{\sqrt{r_2}}\right)
$$

$e^{i\omega t}$ は全体にかかる共通の回転で、強め合うか弱め合うかは、かっこの中の足し算で決まります。2つの位相のずれは $k(r_2-r_1)$ なので、**道のりの差** $\Delta=r_2-r_1$ [m] が

- $\Delta=m\lambda$（$m=0,\pm1,\pm2,\dots$）なら、位相のずれが $2\pi m$ で、山と山が重なって**強め合う**
- $\Delta=(m+\tfrac12)\lambda$ なら、位相のずれが $\pi$ の奇数倍で、山と谷が重なって**弱め合う**

です。数値で見ます。長さは波長 $\lambda=1$ を単位にし、波源の間隔は $d=3\lambda$ にします。

```python
lam = 1.0            # 波長（長さの単位にする）
d = 3.0              # 2つの波源の間隔 [λ]
k = 2 * np.pi / lam  # 波数

xs = np.linspace(-8, 8, 801)
Xg, Yg = np.meshgrid(xs, xs)
r1 = np.maximum(np.hypot(Xg + d / 2, Yg), 0.2)   # 左の波源からの距離（0 に近づきすぎないよう下限）
r2 = np.maximum(np.hypot(Xg - d / 2, Yg), 0.2)   # 右の波源からの距離

psi = np.exp(-1j * k * r1) / np.sqrt(r1) + np.exp(-1j * k * r2) / np.sqrt(r2)  # t = 0 の複素振幅
snapshot = psi.real                                # t = 0 の実際の水面の高さ（実部を取る）
# 強度 |Ψ|^2 を、2つの振幅が足し合わさったときの最大値 (1/√r1 + 1/√r2)^2 で割る（0 から 1 になる）
intensity = np.abs(psi) ** 2 / (1 / np.sqrt(r1) + 1 / np.sqrt(r2)) ** 2

fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
im0 = axes[0].pcolormesh(Xg, Yg, snapshot, cmap="RdBu_r", vmin=-1.2, vmax=1.2, shading="auto")
axes[0].set_title("ある瞬間の水面の高さ（赤：山、青：谷）")
im1 = axes[1].pcolormesh(Xg, Yg, intensity, cmap="viridis", vmin=0, vmax=1, shading="auto")
m_top = int(d / lam)                               # Δ は最大でも d なので、m は d/λ まで
axes[1].contour(Xg, Yg, r2 - r1, levels=np.arange(-m_top, m_top + 1) * lam, colors="r", linewidths=1.0, linestyles="--")
axes[1].set_title("強度（明るい：強め合う）、赤い破線は Δ = mλ")
for ax in axes:
    ax.plot([-d / 2, d / 2], [0, 0], "ko", markersize=4)   # 波源
    ax.set_xlabel("x [λ]")
    ax.set_aspect("equal")
axes[0].set_ylabel("y [λ]")
plt.colorbar(im1, ax=axes[1], label="相対強度")
plt.tight_layout()
plt.show()
```

左の図は、ある瞬間の水面の高さです。右の図は、波を時間で平均した明るさ（強度）で、**明るい線と暗い線が、2つの波源の間から外側へ、放射状に伸びています**（正確には双曲線で、遠くではまっすぐな放射状の線に近づきます）。赤い破線は $\Delta=m\lambda$ になる線で、明るい線とぴったり重なっています（$m=\pm3$ の線は、$x$ 軸の上の、波源より外側の部分です。$\Delta$ がちょうど最大値 $d$ になる所なので、計算の丸め誤差で、途切れて見えることがあります）。

遠くでは、2つの波源からの距離の差は、波源の間隔 $d$ と、向き $\theta$（$y$ 軸から測った角度）で $\Delta\approx d\sin\theta$ になります。強め合う向きは $d\sin\theta=m\lambda$ です。今の $d=3\lambda$ なら、どの向きに明るい線が伸びるかを計算します。

```python
for m in range(0, 10):
    s = m * lam / d                    # sinθ = mλ/d
    if s <= 1:                         # sinθ が 1 を超える m には、向きが無い
        print(f"m = {m}：sinθ = {s:.3f} → θ = {np.degrees(np.arcsin(s)):5.1f}°")
print("弱め合う向き（Δ = (m+1/2)λ）：")
for m in range(0, 10):
    s = (m + 0.5) * lam / d
    if s <= 1:
        print(f"m = {m}+1/2：θ = {np.degrees(np.arcsin(s)):5.1f}°")
```

明るい線の向きは、真正面（0°）と、約 ±19.5°、±41.8°、そして波源をつなぐ線の向き（±90°）です。図の右半分の明るい線の数と向きが合っているか、見比べてください。波源の間隔が波長の 3 倍なので、$\sin\theta=m\lambda/d$ を満たす整数 $m$ は $-3$ から $3$ までの 7 つしかなく、それより外側に明るい線はありません。**間隔 $d$ が波長 $\lambda$ より小さいと、$m=\pm1$ すら無く、真正面しか明るくなりません。**

### やってみよう

`d = 3.0` を `d = 1.0`、`d = 6.0` に変えて、図の明るい線の数がどう変わるかを見ましょう。予想（$|m|\lambda/d\le1$ を満たす整数 $m$ の数。負の $m$ も数えます）と合っていますか。

## ヤングの2つのすき間

光で同じことをするのが、ヤングの実験です。単色の光（たとえば赤いレーザーポインター、波長 650 nm 程度）を、間隔 $d$ [m] の2つの細いすき間に通し、距離 $L$ [m] 先のスクリーンに映します。2つのすき間が、上の2つの波源の役目をします（すき間が細ければ、そこから波が広がって出ます。どれくらい細ければよいかは、次の節で調べます）。

スクリーン上の、真正面から $y$ [m] の位置の点 P で、2つのすき間から P までの距離は

$$
r_{1,2}=\sqrt{L^2+\left(y\pm\tfrac d2\right)^2}
$$

です（$r_1$ は、位置 $-d/2$ のすき間から、$r_2$ は位置 $+d/2$ のすき間から P までの距離）。道のりの差は $\Delta=r_1-r_2$ で、これが $m\lambda$ になる位置が明るい点です。ここで $L\gg d$（スクリーンが、すき間の間隔よりずっと遠い）で、$y$ も $L$ よりずっと小さいとすると、角度 $\theta$（$\tan\theta=y/L$）が小さく、

$$
\Delta\approx d\sin\theta\approx d\tan\theta=\frac{d\,y}{L}
$$

となります（$\theta$ が小さいときの $\sin\theta\approx\tan\theta\approx\theta$）。$\Delta=m\lambda$ から、明るい点の位置は $y_m\approx m\lambda L/d$、隣り合う明るい点の間隔は

$$
\Delta y\approx\frac{L\lambda}{d}\quad\text{（}L\gg d,\ |y|\ll L\text{ のときの近似）}
$$

です。単位は [m]·[m]/[m]=[m] で合っています。この式が、どれくらい正確かを、正確な道のり差と数値で比べます。波長 650 nm、$d=0.5$ mm、$L=2$ m（作った値）です。

```python
lam_red = 650e-9     # 赤いレーザーポインターの波長 [m]（650 nm 程度の製品が多い）
d_s = 0.5e-3         # すき間の間隔 [m]（作った値）
L_s = 2.0            # スクリーンまでの距離 [m]（作った値）

def path_diff(y, d, L):
    """スクリーン上の位置 y [m] での、正確な道のりの差 r1 - r2 [m]"""
    return np.hypot(L, y + d / 2) - np.hypot(L, y - d / 2)

print(f"近似の間隔 Lλ/d = {L_s * lam_red / d_s * 1e3:.3f} mm")
print("  m   正確な位置 [mm]   近似 mλL/d [mm]   ずれ [%]")
for m in [1, 2, 5, 10, 20]:
    # path_diff(y) = mλ を満たす y を、数値で探す（brentq は、符号が変わる区間で解を探す関数）
    y_exact = brentq(lambda y: path_diff(y, d_s, L_s) - m * lam_red, 0, 1.0)
    y_approx = m * lam_red * L_s / d_s
    print(f"{m:3d}   {y_exact * 1e3:12.4f}   {y_approx * 1e3:14.4f}   {(y_exact / y_approx - 1) * 100:8.4f}")
```

この条件（$L/d=4000$）では、$m=20$（真正面から約 5 cm、角度で約 1.5°）でも、ずれは 0.03% ほどで、近似はとてもよく合います。隣り合う明るい点の間隔は 2.6 mm と、目で見て数えられる大きさです。**間隔 $d$ が 0.5 mm と小さくても、スクリーンを 2 m 離すと、縞が mm の大きさに広がる**ことに注意してください（$\lambda/d=1.3\times10^{-3}$ rad が、$L$ 倍に拡大される）。

近似が悪くなるのは、$L\gg d$ や $|y|\ll L$ が成り立たないときです。最初の2次元の図と同じ、$d=3\lambda$、$L=10\lambda$（これは波の図の寸法で、光の実験ではありません）の場合を見ます。

```python
# 近似が悪くなる例：長さの単位を λ にして、d = 3λ、L = 10λ
d_b, L_b = 3.0, 10.0
for m in [1, 2]:
    y_exact = brentq(lambda y: path_diff(y, d_b, L_b) - m * 1.0, 0, 50)
    print(f"m = {m}：正確な位置 {y_exact:.3f}λ、近似 mλL/d = {m * L_b / d_b:.3f}λ、"
          f"角度 θ = {np.degrees(np.arctan(y_exact / L_b)):.1f}°（sinθ = mλ/d の遠方の値 {np.degrees(np.arcsin(m / d_b)):.1f}°）")
```

このときは、$m=1$ で 7%、$m=2$ では 35% ほどずれます（$L$ が $d$ の 3 倍ほどしかなく、角度も大きい）。角度で見ると、遠方の式 $\sin\theta=m\lambda/d$ の値とは 0.2° ほどしか違わないので、ずれの大部分は、角度が大きいのに $\sin\theta\approx\tan\theta$ と置いた所から来ています。近似式を使うときは、**$L\gg d$ と、角度が小さい**ことを確かめる必要があります。

## 明るさは振幅の2乗

波が弱め合ったり強め合ったりするとき、明るさは何で決まるでしょうか。光の明るさ（強度、エネルギーの流れの大きさ）は、**振幅の2乗**に比例します（第12回「波の反射と屈折」でも、エネルギーの反射率や透過率が振幅の 2 乗の形で出てきました）。

2つのすき間から P に来る波の振幅は、すき間が P から十分遠ければ、ほぼ同じ大きさ $A$ です。位相のずれ $\delta=k\Delta=2\pi\Delta/\lambda$ を、複素数で足します。第2回「単振動を式で解く（数学：三角関数と複素数で表す）」の $e^{i\theta}$ を使うと、

$$
A\,e^{-ikr_1}+A\,e^{-ikr_2}=A\,e^{-ikr_1}\left(1+e^{i\delta}\right)
$$

で（$\Delta=r_1-r_2$ なので $e^{-ikr_2}=e^{-ikr_1}e^{ik\Delta}=e^{-ikr_1}e^{i\delta}$）、強度は絶対値の2乗です。$e^{-ikr_1}$ は絶対値が 1 なので消えて、

$$
I\propto A^2\left|1+e^{i\delta}\right|^2=A^2\,(1+e^{i\delta})(1+e^{-i\delta})=A^2(2+2\cos\delta)=4A^2\cos^2\frac{\delta}{2}
$$

となります（$\left|z\right|^2=z\bar z$、$\bar z$ は複素共役。$e^{i\delta}+e^{-i\delta}=2\cos\delta$ はオイラーの公式から。$\cos\delta=2\cos^2(\delta/2)-1$ も使いました）。$\delta/2=\pi d\sin\theta/\lambda$ なので、

$$
I(\theta)=I_0\cos^2\!\left(\frac{\pi d\sin\theta}{\lambda}\right)
$$

です。$I_0$ は、1つのすき間だけのときの強度の 4 倍です（振幅が 2 倍、強度が 4 倍。「2つ開けたら 2 倍」ではなく、強め合う所では 4 倍、弱め合う所では 0 倍で、**平均すると 2 倍になっていて、エネルギーは保存されています**）。ヤングの実験の強度を、正確な道のり差から複素数の足し算で計算し、この式と比べます。

```python
k_r = 2 * np.pi / lam_red
y_scr = np.linspace(-10e-3, 10e-3, 2001)                # スクリーン上の位置 [m]
r_up = np.hypot(L_s, y_scr - d_s / 2)                    # 上のすき間からの距離
r_dn = np.hypot(L_s, y_scr + d_s / 2)                    # 下のすき間からの距離
delta = k_r * (r_up - r_dn)                              # 位相のずれ [rad]
I_complex = np.abs(1 + np.exp(1j * delta)) ** 2 / 4      # 振幅を足してから2乗（最大が 1 になるよう 4 で割る）

theta = np.arctan(y_scr / L_s)
I_formula = np.cos(np.pi * d_s * np.sin(theta) / lam_red) ** 2   # cos^2 の式

print(f"複素数の足し算と cos^2 の式の、最大の差 = {np.max(np.abs(I_complex - I_formula)):.2e}")

fig, ax = plt.subplots(figsize=(9, 3.2))
ax.plot(y_scr * 1e3, I_complex, label="複素数で足して2乗")
ax.set_xlabel("スクリーン上の位置 y [mm]")
ax.set_ylabel("相対強度")
ax.set_title("ヤングの2つのすき間（650 nm、d = 0.5 mm、L = 2 m）")
ax.legend()
plt.tight_layout()
plt.show()
```

2つの計算は、$10^{-7}$ ほどの差で一致します（この差は、$\cos^2$ の式が、道のりの差を $\Delta\approx d\sin\theta$ と近似しているために残る分です。$L\gg d$ なので、とても小さくなっています）。図では、$\Delta y=2.6$ mm ごとに、同じ強さの明るい点が並びます。

**複素数で足す利点**は、$\cos$ の足し算（$\cos a+\cos b$ を積に直す公式）を覚えなくても、$|1+e^{i\delta}|^2$ という1行で強度が出ることです。すき間が3つ、10 個と増えても、$\sum e^{i\delta_n}$ を計算して絶対値の2乗を取るだけです。後の節で、この足し算を何度も使います。

## すき間に幅があると：回折

ここまで、すき間を「点」と考えてきました。実際のすき間は、幅 $a$ [m] があります。第12回「波の反射と屈折」で、ホイヘンスの原理（波面の上のどの点も、小さな円い波を出す）を、考え方だけ紹介しました。**幅のあるすき間では、すき間の中のどの点も小さな波源になっていて、それらを全部足す**、と考えます。この考えを、そのまま数値の足し算として実行します。

すき間の中にたくさんの点（ホイヘンスの小さな波源、コードでは 2000 個）を等間隔に置きます。スクリーンが十分遠いとき（遠方）、向き $\theta$ の遠くの点への道のりは、すき間の位置 $x'$ [m] の点だと、中心の点より $x'\sin\theta$ だけ短く（$x'\sin\theta$ が正の向きの点は近く）なります。位相は $e^{-ikr}$ なので、$e^{+ikx'\sin\theta}$ だけずれます。全部を足して、強度（絶対値の2乗）を求めます。

```python
def single_slit_sum(sin_theta, a, lam, n_points=2000):
    """幅 a のすき間を n_points 個の小さな波源に分け、遠方の向き sinθ での強度を足し算で求める。
    最大（真正面）が 1 になるよう、n_points の 2 乗で割る"""
    x_src = (np.arange(n_points) + 0.5) / n_points * a - a / 2    # 小さな波源の位置 [m]
    phase = 2 * np.pi / lam * np.outer(sin_theta, x_src)          # 位相のずれ [rad]
    amp = np.exp(1j * phase).sum(axis=1)                          # 複素数で全部足す
    return np.abs(amp) ** 2 / n_points ** 2

def single_slit_formula(sin_theta, a, lam):
    """結果の式 (sinβ/β)^2、β = π a sinθ / λ。np.sinc(x) = sin(πx)/(πx) なので、x = a sinθ/λ を渡す"""
    return np.sinc(a * sin_theta / lam) ** 2

a_s = 5 * lam_red                                  # すき間の幅 = 波長の 5 倍（3.25 μm）
s = np.linspace(-1, 1, 2001)                       # sinθ（全部の向き）
I_sum = single_slit_sum(s, a_s, lam_red)
I_form = single_slit_formula(s, a_s, lam_red)
print(f"足し算と (sinβ/β)^2 の最大の差 = {np.max(np.abs(I_sum - I_form)):.2e}")

fig, ax = plt.subplots(figsize=(9, 3.2))
ax.plot(s, I_sum, label="すき間の中の点を足す")
ax.plot(s, I_form, "--", label="(sinβ/β)²")
for m in [1, 2, 3]:
    if m * lam_red / a_s <= 1:                              # sinθ が 1 を超える m には、向きが無い
        ax.axvline(m * lam_red / a_s, color="gray", lw=0.5)     # 暗い所の予想
        ax.axvline(-m * lam_red / a_s, color="gray", lw=0.5)
ax.set_xlabel("sinθ")
ax.set_ylabel("相対強度")
ax.set_title(f"1つのすき間の回折（幅 a = {a_s / lam_red:.3g}λ）。灰色の線は sinθ = mλ/a")
ax.legend()
plt.tight_layout()
plt.show()
```

足し算の結果は、

$$
I(\theta)=I_0\left(\frac{\sin\beta}{\beta}\right)^2,\qquad\beta=\frac{\pi a\sin\theta}{\lambda}
$$

という式と一致します（これが、$n$ 個の点の和を、$n\to\infty$ で積分にしたときの結果です。三角関数の積分で出ます。ここでは結果として使い、数値で確かめました）。強度は、真正面が最大で、$a\sin\theta=m\lambda$（$m=\pm1,\pm2,\dots$）で 0 になります。

この「暗くなる向き」は、次のように見ると納得できます。$a\sin\theta=\lambda$ のとき、すき間を上半分と下半分に分けると、上半分の点 1 つに対して、ちょうど $a/2$ だけ下の点が対になります。この対の道のりの差は $(a/2)\sin\theta=\lambda/2$ で、山と谷が重なって消し合います。すべての点が、対になって消えるので、全体が 0 になります。

波が広がる角度は、すき間の幅と波長の比で決まります。第1の暗い所は $\sin\theta=\lambda/a$ で、**すき間が狭い（$a$ が小さい）ほど、光は大きく広がります**。幅を変えて、真正面の明るい帯（中央の山）の広がりを見ます。

```python
print("すき間の幅 a による、中央の山の端（最初に暗くなる向き）、波長 650 nm")
for a_um in [100, 10, 2, 1, 0.65]:
    a_m = a_um * 1e-6
    s1 = lam_red / a_m
    if s1 < 1:
        print(f"a = {a_um:6.2f} μm（a/λ = {a_m / lam_red:7.2f}）：θ = {np.degrees(np.arcsin(s1)):6.2f}°")
    else:
        print(f"a = {a_um:6.2f} μm（a/λ = {a_m / lam_red:7.2f}）：暗くなる向きが無い（全方向に広がる）")
```

幅が 100 μm なら約 0.37°（ほとんど広がらず、光は「まっすぐ進む」ように見えます）、10 μm で約 3.7°、2 μm で約 19°、波長と同じ 0.65 μm 以下になると、暗い向きが無く、すき間の後ろの全方向に広がります。

### やってみよう

`a_s = 5 * lam_red` を `a_s = 2 * lam_red`、`a_s = 10 * lam_red` に変えて、中央の山の広がりがどう変わるかを見ましょう。第1の暗い所の向きが $\sin\theta=\lambda/a$ と合っていますか。

## 2つのすき間の模様 = 干渉 × 回折

本物の2つのすき間は、幅 $a$ があり、間隔が $d$ です。2つのすき間から出る波は、(1) すき間ごとの回折の波、(2) 2つのすき間の干渉、の2段階で重なります。結果は

$$
I(\theta)=I_0\underbrace{\cos^2\!\left(\frac{\pi d\sin\theta}{\lambda}\right)}_{\text{2つのすき間の干渉}}\ \underbrace{\left(\frac{\sin\beta}{\beta}\right)^2}_{\text{1つのすき間の回折}}
$$

と、**干渉の細かい縞に、回折の大きな山が掛かった形**になります。これも、すき間の中の点を全部足す数値計算（$2N$ 個の点）と比べます。波長 650 nm、$d=20$ μm、$a=5$ μm（作った値、$d/a=4$）です。

```python
def double_slit_sum(sin_theta, a, d, lam, n_points=600):
    """幅 a、間隔 d の2つのすき間を、それぞれ n_points 個の波源に分けて、全部足す（最大 1）"""
    base = (np.arange(n_points) + 0.5) / n_points * a - a / 2
    x_src = np.concatenate([base - d / 2, base + d / 2])          # 2つのすき間の中の点の位置 [m]
    amp = np.exp(1j * 2 * np.pi / lam * np.outer(sin_theta, x_src)).sum(axis=1)
    return np.abs(amp) ** 2 / (2 * n_points) ** 2

a2, d2 = 5e-6, 20e-6
s = np.linspace(-0.4, 0.4, 4001)
I_num = double_slit_sum(s, a2, d2, lam_red)
env = np.sinc(a2 * s / lam_red) ** 2                              # 回折（1つのすき間）
fringe = np.cos(np.pi * d2 * s / lam_red) ** 2                    # 干渉（2つのすき間）
I_prod = fringe * env
print(f"数値の足し算と「干渉 × 回折」の最大の差 = {np.max(np.abs(I_num - I_prod)):.2e}")

fig, ax = plt.subplots(figsize=(10, 3.4))
ax.plot(s, I_prod, lw=0.8, label="干渉 × 回折")
ax.plot(s, env, "r--", lw=1.0, label="回折だけ（包み）")
ax.set_xlabel("sinθ")
ax.set_ylabel("相対強度")
ax.set_title("2つのすき間（a = 5 μm、d = 20 μm、λ = 650 nm）")
ax.legend()
plt.tight_layout()
plt.show()

# d/a = 4 なので、干渉の明るい点 sinθ = mλ/d が、回折の暗い所 sinθ = nλ/a に重なる次数が欠ける
print("欠ける次数（干渉の m 次が、回折の暗い所に重なる）：", [m for m in range(1, 9) if (m * a2 / d2) % 1 == 0])
```

2つの計算が一致しました。縞の間隔は $\lambda/d=0.0325$（sin の値で）、回折の山の幅は $\lambda/a=0.13$ で、中央の山の中に縞が $2\times4-1=7$ 本（$m=-3,\dots,3$）入っています。$d/a=4$ のとき、$m=4$ の明るい点は、ちょうど回折で暗い所（$\sin\theta=\lambda/a$）に重なり、**そこには光が来ません**（欠次）。

見分け方を整理します。

- 縞の細かさは、間隔 $d$ で決まる（$d$ が大きいほど細かい）
- 全体の広がりは、幅 $a$ で決まる（$a$ が小さいほど広い）

ヤングの実験でも、すき間の幅 $a$ が十分に細いからこそ、光が広がって、2つのすき間からの光が遠くで重なります。たとえば $a=0.1$ mm なら、$\lambda/a\approx0.0065$ rad で、2 m 先のスクリーンでは中央の山が ±13 mm ほどに広がり、その中に間隔 2.6 mm の縞が 10 本ほど並びます。

## たくさんのすき間：回折格子

すき間を、同じ間隔 $d$ で $N$ 本並べたものを**回折格子**といいます。隣り合うすき間からの波の位相のずれを $\delta=2\pi d\sin\theta/\lambda$ とすると、$N$ 本の波の和は

$$
\sum_{n=0}^{N-1}e^{in\delta}=\frac{1-e^{iN\delta}}{1-e^{i\delta}},\qquad
I\propto\left|\sum_{n=0}^{N-1}e^{in\delta}\right|^2=\left(\frac{\sin(N\delta/2)}{\sin(\delta/2)}\right)^2
$$

です（等比数列の和と、絶対値の2乗。$|1-e^{i\phi}|^2=4\sin^2(\phi/2)$）。$N=2$ なら $4\cos^2(\delta/2)$ で、さきほどの2つのすき間の式に戻ります。$N$ を変えて、強度を描きます（すき間の幅は無視して、点として足します）。

```python
def grating_intensity(sin_theta, N, d, lam):
    """N 本のすき間（点）からの波を複素数で足した強度。最大（主極大）が 1 になるよう N^2 で割る"""
    delta = 2 * np.pi * d * sin_theta / lam
    n = np.arange(N)
    amp = np.exp(1j * np.outer(delta, n)).sum(axis=1)
    return np.abs(amp) ** 2 / N ** 2

d_g = 3 * lam_red                       # すき間の間隔 = 波長の 3 倍
s = np.linspace(-0.7, 0.7, 7001)
fig, axes = plt.subplots(4, 1, figsize=(9, 7.5), sharex=True)
for ax, N in zip(axes, [2, 3, 5, 20]):
    ax.plot(s, grating_intensity(s, N, d_g, lam_red), lw=0.8)
    ax.set_ylabel(f"N = {N}")
axes[-1].set_xlabel("sinθ")
axes[0].set_title(f"すき間の数 N を増やす（間隔 d = {d_g / lam_red:.3g}λ）。主極大は sinθ = mλ/d")
plt.tight_layout()
plt.show()

print("主極大の位置 sinθ = mλ/d（図の範囲 |sinθ| < 0.7）：",
      [round(m * lam_red / d_g, 3) for m in range(-5, 6) if abs(m * lam_red / d_g) < 0.7])
print("主極大の隣の最初の暗い所までの距離（sinθ）= λ/(N d)：")
for N in [2, 5, 20, 100, 1000]:
    print(f"  N = {N:5d}：{lam_red / (N * d_g):.5f}")
```

主極大（明るい線）の位置は、$N$ によらず $d\sin\theta=m\lambda$ で、**$N$ を増やしても同じ**です。変わるのは線の鋭さで、主極大のすぐ隣で強度が 0 になる所までの距離は $\lambda/(Nd)$（sin の値で）と、$N$ に反比例して狭くなります。主極大のあいだには、小さな山（副極大）が $N-2$ 個できますが、$N$ が大きいとほとんど見えなくなります。直感的には、$N$ が大きいと、少しでも位相がずれると、$N$ 本の波がばらばらの向きの矢印（複素平面で）になって、ほぼ消えてしまうからです。

回折格子の**位置が $d\sin\theta=m\lambda$、線が鋭い**という性質が役に立つのは、波長が違う光を、はっきり別々の向きに分けられるからです。白色光（いろいろな波長が混ざった光）を当てると、色ごとに、$\sin\theta=m\lambda/d$ で違う向きに明るい線ができます。

### やってみよう

`d_g = 3 * lam_red` を `1.5 * lam_red` に変えると、主極大は何本になりますか（$|m\lambda/d|\le1$ を満たす $m$ の数）。`[2, 3, 5, 20]` の 20 を 50 に変えて、線の鋭さも見ましょう。

## 実例：身のまわりの干渉と回折

### CD と DVD の虹色

CD や DVD の裏側を見ると、虹色に光ります。ディスクには、データを記録する細い溝（トラック）が、らせん状に並んでいて、溝と溝の間隔（トラックの間隔）は、規格で CD は 1.6 μm、DVD は 0.74 μm です。ここに光を当てると反射光が、回折格子と同じ、$d\sin\theta=m\lambda$ の向きに強め合います（反射の回折格子。真上から光を当てた場合の式です。斜めから当てると、入射の角度 $\theta_i$ も入って $d(\sin\theta-\sin\theta_i)=m\lambda$ の形になりますが、この回では扱いません）。白色光は色ごとに角度が違うので、虹色に分かれて見えます。1次（$m=1$）の角度を、色（波長）ごとに計算します。

```python
pitch = {"CD": 1.6e-6, "DVD": 0.74e-6}     # トラックの間隔 [m]
wavelengths = {"青 450 nm": 450e-9, "緑 532 nm": 532e-9, "赤 650 nm": 650e-9}
for name, p in pitch.items():
    print(f"{name}（トラック間隔 {p * 1e6:.2f} μm）")
    for color, wl in wavelengths.items():
        s1 = wl / p                                  # sinθ = λ/d（1次）
        print(f"  {color}：1次の角度 θ = {np.degrees(np.arcsin(s1)):5.1f}°")

wl_all = np.linspace(400e-9, 700e-9, 301)
fig, ax = plt.subplots(figsize=(7, 3.6))
for name, p in pitch.items():
    ax.plot(wl_all * 1e9, np.degrees(np.arcsin(wl_all / p)), label=f"{name}（d = {p * 1e6:.2f} μm）")
ax.set_xlabel("波長 [nm]")
ax.set_ylabel("1次の回折角 [°]")
ax.legend()
plt.tight_layout()
plt.show()
```

CD で青（450 nm）は約 16°、赤（650 nm）は約 24°と、**波長が長い（赤い）ほど、大きく曲がります**。DVD は間隔がせまいので、曲がる角度が大きく（赤で約 61°）、見る向きによって色が変わります。$\sin\theta=\lambda/d$ から分かるように、$d$ が小さいほど、同じ波長でも角度が大きくなります。これは、さきほどの「すき間が狭いほど、光が広がる」と同じ関係です。

### シャボン玉の色

シャボン玉の虹色は、別の干渉です。薄い膜の、表側で反射した光と、裏側で反射した光（膜の中を往復する分だけ、道のりが長い）が重なって、膜の厚さと光の色に応じて強め合う色が変わります（薄膜の干渉。細かい計算は、反射のときの位相のずれがあって、この回では扱いません）。道のりの差が波長で決まる、という考え方は同じです。

### レーザーポインターで、自分でやってみる

レーザーポインターの光は、波長がそろっていて（赤は 650 nm 程度、緑は 532 nm の製品が多い）、干渉の実験に向いています。目に入ると危険なので、**人の方向や、鏡のように反射する面に向けないでください**。

髪の毛（太さ 70 μm 程度）をぴんと張って当てると、壁に、明るい点と暗い点が並ぶ回折の縞ができます（細い物の後ろの模様は、真正面の明るい所を除くと、同じ幅 $a$ のすき間の模様と同じ位置に暗い点ができることが知られています（バビネの原理）。ここでは結果だけ使い、理由は扱いません）。上の「すき間に幅があると：回折」の $a\sin\theta=m\lambda$ と、角度が小さいときの $\sin\theta\approx y/L$ から、暗い点の位置は $y\approx mL\lambda/a$ なので、暗い点の間隔を $L\lambda/a$ で見積もります。

```python
a_hair = 70e-6                # 髪の毛の太さ [m]（70 μm 程度。人によって違う）
L_wall = 3.0                  # 壁までの距離 [m]（作った値）
for color, wl in [("赤 650 nm", 650e-9), ("緑 532 nm", 532e-9)]:
    print(f"{color}：暗い所の間隔（Lλ/a） = {L_wall * wl / a_hair * 1e3:.1f} mm")
```

壁まで 3 m で、赤で約 28 mm、緑で約 23 mm の間隔になります。同じ装置で、緑の方が縞の間隔がせまくなることを、実際に確かめられます。

### 音の干渉：2つのスピーカー

音も波なので、同じ音を出す2つのスピーカーの前を歩くと、音の大きい所と小さい所があります。スピーカー間隔 $d=1$ m、音の高さ 1000 Hz（空気中の音速 343 m/s、第9回「波を式で表す（波動方程式、数学：偏微分を急ぎ足で）」の $v=f\lambda$ で波長は $\lambda=343/1000=0.343$ m）で、遠くの、小さい所（弱め合う向き）は

```python
v_sound = 343.0          # 空気中の音速（約 20℃）[m/s]
f_s = 1000.0             # 音の振動数 [Hz]
lam_s = v_sound / f_s    # 波長 [m]
d_spk = 1.0              # スピーカーの間隔 [m]
print(f"波長 = {lam_s:.3f} m")
for m in range(0, 3):
    s = (m + 0.5) * lam_s / d_spk
    print(f"弱め合う向き Δ = ({m}+1/2)λ：θ = {np.degrees(np.arcsin(s)):.1f}°")
```

です。真正面（0°）は 2 つの距離が等しいので強め合い、約 10°、31°、59° の向きで音が小さくなります。実際の部屋では、壁の反射があって、きれいには聞こえませんが、スピーカーの前で頭を横に動かすと、音の強さが変わる様子が聞こえることがあります（正弦波の音を出せるアプリがあれば、ぜひ確かめてください）。

### 音は角を回り込むのに、光は回り込みにくい

壁の向こうの人の声は聞こえるのに、壁の向こうは見えません。これは回折の広がり $\sin\theta=\lambda/a$ で説明できます。幅 $a$ のすき間（たとえば開いたドア）を通った波の広がりは、**波長 $\lambda$ と、すき間の幅 $a$ の比で決まります**。

```python
a_door = 0.9                       # ドアの幅 [m]（作った値）
for name, wl in [("音 100 Hz", 343 / 100), ("音 1000 Hz", 343 / 1000), ("光 550 nm", 550e-9)]:
    s1 = wl / a_door
    if s1 < 1:
        print(f"{name}：λ = {wl:.3g} m、λ/a = {s1:.3g} → 最初の暗い向き {np.degrees(np.arcsin(s1)):.3g}°")
    else:
        print(f"{name}：λ = {wl:.3g} m、λ/a = {s1:.3g} → 暗い向きが無い（全方向に広がる）")
```

音の波長は、日常の物の大きさ（ドアの幅 0.9 m）と同じくらいか、それ以上（100 Hz で 3.4 m、1000 Hz で 0.34 m）なので、**ドアの向こうに大きく広がって、角を回り込みます**。光の波長はドアの幅の約 $6\times10^{-7}$ 倍で、広がりは約 $6\times10^{-7}$ rad しかなく、ほとんどまっすぐ進みます。光でも、髪の毛（波長の約 100 倍）や 10 μm のすき間のように、**波長に比べてあまり大きくない**物の後ろでは、回り込みや縞が見えるのです。

## 例題

### 例題1

緑のレーザーポインター（波長 532 nm）を、間隔 $d=0.25$ mm の2つのすき間に通して、$L=3$ m 先のスクリーンに映します（作った値）。(1) 明るい点の間隔の近似値 $L\lambda/d$ を求め、(2) 真正面から数えて 5 番目（$m=5$）の明るい点の位置を、正確な道のり差（本文の `path_diff`）で求め、近似と比べましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。ヤングの実験で、正確な道のりの差が m×波長 になる位置を、Python の brentq で数値的に探す手順を知りたいです。」

### 例題2

(1) DVD（トラック間隔 0.74 μm）に、緑のレーザー（532 nm）を真上から当てたとき、1次、2次の反射光の角度を求めましょう。出せない次数はありますか。(2) ブルーレイディスクの記録の溝の間隔は約 0.32 μm、読み取りの光は波長 405 nm です。同じ式で1次の角度が出せますか。出せないとき、それは何を意味しますか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。回折格子の sinθ = mλ/d で、sinθ が 1 を超えるときにどう扱えばよいか（np.arcsin に渡す前の確かめ方）を知りたいです。」

### 例題3

幅 $a=10$ μm、間隔 $d=30$ μm の2つのすき間に、波長 532 nm のレーザーを当てます（作った値）。(1) 欠ける次数（干渉の $m$ 次が、回折の暗い所に重なる次数）を、$d/a$ から予想しましょう。(2) 本文の `double_slit_sum` で、$\sin\theta=m\lambda/d$ の強度を、$m=0,1,2,3,4$ について計算し、予想と合っているか確かめましょう。(3) 中央の回折の山（$|\sin\theta|<\lambda/a$）の中に、明るい点は何個ありますか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。2つのすき間の干渉の明るい点が、回折の暗い所に重なって消える条件を、d/a の比から考える手順を知りたいです。」

## この回のポイント

- 2つの波源からの波は、道のりの差 $\Delta$ が $m\lambda$ で強め合い、$(m+\tfrac12)\lambda$ で弱め合う。ヤングの実験では、$L\gg d$ で角度が小さいとき、明るい点の間隔が $\Delta y\approx L\lambda/d$。強度は振幅の2乗で、複素数で足すと $I\propto\cos^2(\pi d\sin\theta/\lambda)$ になる
- すき間に幅 $a$ があると、中の多くの点から出る波を足すことで回折が起きて、$I\propto(\sin\beta/\beta)^2$（$\beta=\pi a\sin\theta/\lambda$）。$\sin\theta=\lambda/a$ まで広がり、すき間が狭い（波長に近い）ほど広がる。2つのすき間は「干渉 × 回折」になる
- すき間を $N$ 本並べると、明るい線の位置は $d\sin\theta=m\lambda$ のまま、線の幅が $1/N$ に比例して細く（鋭く）なる。CD・DVD の虹色は、これが色（波長）ごとに違う角度になるため。音が角を回り込み、光がほぼまっすぐ進むのは、波長の違いによる

## 解答

### 例題1の解答

```python
lam_g = 532e-9
d_e, L_e = 0.25e-3, 3.0
dy = L_e * lam_g / d_e
print(f"(1) 間隔の近似値 Lλ/d = {dy * 1e3:.3f} mm")

m = 5
y_ex = brentq(lambda y: path_diff(y, d_e, L_e) - m * lam_g, 0, 1.0)
y_ap = m * dy
print(f"(2) m = {m}：正確 {y_ex * 1e3:.5f} mm、近似 {y_ap * 1e3:.5f} mm、ずれ {(y_ex / y_ap - 1) * 100:.5f} %")
```

(1) 約 6.38 mm。(2) $m=5$ の明るい点は、真正面から約 31.9 mm の位置で、正確な値と近似のずれは 0.006% ほどです（$L/d=12000$ で、角度も約 0.6° と小さい）。近似の条件 $L\gg d$ が十分満たされているからです。

### 例題2の解答

```python
d_dvd = 0.74e-6
for m in [1, 2]:
    s = m * 532e-9 / d_dvd
    if s <= 1:
        print(f"(1) DVD、{m}次：θ = {np.degrees(np.arcsin(s)):.1f}°")
    else:
        print(f"(1) DVD、{m}次：sinθ = {s:.3f} > 1 で、出ない")

s_bd = 405e-9 / 0.32e-6
print(f"(2) ブルーレイ：sinθ = λ/d = {s_bd:.3f}")
if s_bd > 1:
    print("    1 を超えるので、1次の回折光は出ない（真正面の0次の反射だけ）")
```

(1) 1次は約 46.0°、2次は $\sin\theta=1.44>1$ で出ません（出せる次数は $|m|\le d/\lambda=1.39$ より、$m=0,\pm1$ だけ）。(2) ブルーレイは $\sin\theta=1.27>1$ で、真上から当てたときは1次の回折光が出ません（斜めから当てた場合は式の形が変わり、出ることがあります）。間隔 $d$ が波長 $\lambda$ より小さいと、真正面（0次）以外に強め合う向きが無い、ということです。そのため、ブルーレイは CD や DVD のような虹色は、あまり目立ちません（ディスクの層や表面の別の構造で色が見えることはあります）。

### 例題3の解答

```python
lam_g = 532e-9
a_e, d_e = 10e-6, 30e-6
print(f"(1) d/a = {d_e / a_e:.1f} → 干渉の m 次が回折の暗い所に重なるのは m が d/a の倍数のとき（m = 3, 6, ...）")

print("(2) sinθ = mλ/d での強度（最大を 1 とする）")
for m in range(0, 5):
    s = np.array([m * lam_g / d_e])
    print(f"    m = {m}：{double_slit_sum(s, a_e, d_e, lam_g)[0]:.5f}")

s_edge = lam_g / a_e
m_max = int(np.floor(s_edge * d_e / lam_g - 1e-9))   # |sinθ| < λ/a を満たす最大の m（端は暗いので含めない）
print(f"(3) 中央の山の中の明るい点：m = -{m_max} から {m_max} の {2 * m_max + 1} 個")
```

(1) $d/a=3$ なので、$m=3,6,\dots$ が欠けます。(2) 強度は、$m=0$ で 1、$m=1$ で約 0.68、$m=2$ で約 0.17、$m=3$ で 0（欠次）、$m=4$ で約 0.04 です。1、2 次の強度は、回折の山の値 $(\sin\beta/\beta)^2$（$m=1$ で $\beta=\pi/3$ に対応）と合っています。(3) $|\sin\theta|<\lambda/a$ は $|m|<d/a=3$ なので、$m=-2,\dots,2$ の 5 個です（$m=\pm3$ は山の端で欠けます）。

次の回：第14回「近づく音は高く聞こえる（ドップラー効果）」
