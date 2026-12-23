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

# 教材7「量子力学」第1部 第7回　波の固まりが動き、広がる

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/7_quantum/part1/07_wave_packet.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

**この回でできるようになること**

- 規格化できない平面波を、波数の少しずつ違うものどうし重ねると、場所のおおよそ決まった「波の固まり」（波束）ができることを、コードで重ねて確かめる
- 波の山が進む速さ（位相速度）と、固まりが進む速さ（群速度）を区別し、群速度が古典の粒子の速さ $p/m$ に等しいことを式と計算で示す
- 力を受けない電子の波束が時間とともに広がる様子を、平面波の重ね合わせで厳密に計算して描き、広がる速さを電子・原子・野球のボールで見積もる

**先に済ませておく回**：第4回「シュレーディンガー方程式」（平面波 $e^{i(kx-\omega t)}$ と $\hbar\omega = \hbar^2k^2/2m$ を使います）と第5回「波動関数と確率（数学：確率の平均とばらつき）」（規格化、平均 $\langle x\rangle$ とばらつき $\sigma_x$ を使います）。最後の節では第6回「箱に閉じこめた粒子」の定常状態を使います。波をたくさんの正弦波に分ける考え（フーリエの考え）は、この回の中で使う所だけ説明します（くわしくは教材1 第24回「波を正弦波の足し算に分ける（フーリエ級数）」と第25回「フーリエ変換」、音や弦の波での波束と群速度は教材3 第15回「波の固まりの進み方（波束と群速度）」）

```python
# 先頭のセル：グラフで日本語を使うための準備
!pip install -q matplotlib-fontja
```

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib_fontja  # 日本語をグラフに出すため
from matplotlib import animation
from IPython.display import HTML
from scipy import constants as const
from scipy.integrate import trapezoid   # 数値積分（台形の面積を足し合わせる）

# 物理定数は scipy.constants の値（CODATA という国際的にまとめられた値）を使う
h = const.h          # プランク定数 [J·s]
hbar = const.hbar    # ディラック定数 ħ = h/(2π) [J·s]
e = const.e          # 電気素量 [C]（1 eV = e ジュール）
m_e = const.m_e      # 電子の質量 [kg]
m_u = const.atomic_mass   # 原子質量単位 [kg]（炭素12 の原子1個の質量の 1/12）
nm, fs = 1e-9, 1e-15      # 長さ 1 nm [m]、時間 1 fs（フェムト秒）[s]
print(f"ħ = {hbar:.6e} J·s, m_e = {m_e:.6e} kg")
```

## この回の問い：電子の「粒らしさ」はどこから来るのか

第4回「シュレーディンガー方程式」では、運動量がぴったり $p = \hbar k$ に決まった電子を、平面波

$$
\psi(x, t) = A\,e^{i(kx - \omega t)}, \qquad \hbar\omega = \frac{\hbar^2k^2}{2m}
$$

で表しました。しかし第5回「波動関数と確率（数学：確率の平均とばらつき）」で見たように、平面波は $|\psi|^2 = |A|^2$ がどこまでも同じ値で続くので、確率の合計を 1 にできません（規格化できません）。電子が「どこにいるか」もまったく決まりません。

一方、実際の電子は、電子銃から飛び出して、決まった時刻にスクリーンの決まったあたりに届きます。場所がおおよそ決まり、しかもおおよその速さで動いている、という「粒らしい」電子は、波の言葉ではどう表せばよいのでしょうか。

この回の答えは、**波数が少しずつ違う平面波をたくさん重ねると、ある場所にだけ山のある「波の固まり」ができる** ということです。これを **波束**（はそく）といいます。シュレーディンガー方程式は重ね合わせても解のままなので（第4回）、波束の時間の変化は、平面波1つずつの変化を足すだけで厳密に計算できます。そうすると、波束は古典の粒子と同じ速さ $p/m$ で動き、しかも時間とともに広がっていくことが分かります。

（シュレーディンガー方程式を、場所と時間を細かく区切って直接解くやり方は、第8回「シュレーディンガー方程式をコンピュータで解く」で扱います。この回は、力がはたらかない場合だけを、平面波の重ね合わせで計算します。）

## 平面波を重ねて、波の固まりを作る

まず、時刻 $t = 0$ だけを考えます。波数 $k_0$ のまわりの、少しずつ違う波数 $k_j$ の平面波 $e^{ik_jx}$ を、重み $a_j$ を付けて足します。

$$
\psi(x) = \sum_j a_j\,e^{ik_jx}
$$

重みは、$k_0$ でいちばん大きく、そこから離れるほど小さくなる山の形（ガウス関数）$a_j \propto e^{-s^2(k_j - k_0)^2}$ にします（$s$ は長さの次元をもつ数で、ここでは 0.5 nm）。波数は $\Delta k$ ずつ等間隔に並べます。足す波の数を 2、5、41 と増やすと、どうなるでしょうか。

```python
k0 = 10 / nm                          # 中心の波数 [1/m]（波長 2π/k0 ≈ 0.63 nm）
s_w = 0.5 * nm                        # 重みの山の幅を決める長さ [m]
dk_sum = 0.2 / nm                     # 足す波数の間隔 Δk [1/m]
x_demo = np.linspace(-40 * nm, 40 * nm, 8001)   # 位置 [m]

fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
for ax, n_waves in zip(axes, [2, 5, 41]):
    ks = k0 + dk_sum * (np.arange(n_waves) - (n_waves - 1) / 2)   # k0 を真ん中に、Δk ずつ並べる
    weights = np.exp(-s_w**2 * (ks - k0)**2)
    psi_sum = np.exp(1j * np.outer(x_demo, ks)) @ weights          # 各位置で Σ a_j e^{i k_j x}
    psi_sum /= np.abs(psi_sum).max()                                # 一番大きい所を 1 にそろえる
    ax.plot(x_demo / nm, psi_sum.real, lw=0.5, label=r"実部 Re $\psi$")
    ax.plot(x_demo / nm, np.abs(psi_sum), "k", lw=2, label=r"$|\psi|$（包み）")
    ax.set_title(f"{n_waves} 個の平面波の和（波数の幅 {(ks[-1] - ks[0]) * nm:.1f} /nm）")
    ax.set_ylabel(r"$\psi$（最大を 1 にそろえた）")
    ax.grid(True)
axes[0].legend(loc="lower right")
axes[-1].set_xlabel("位置 x [nm]")
plt.tight_layout()
plt.show()
print(f"同じ形がくり返す間隔 2π/Δk = {2 * np.pi / dk_sum / nm:.1f} nm")
```

- 2 個では、うなり（振動数の近い2つの音を重ねると大きさがゆっくり変わる現象。教材3 第6回「2つの振り子をばねでつなぐ（連成振動）」と第15回「波の固まりの進み方（波束と群速度）」）と同じ形が場所について現れ、山はどこまでも並ぶ
- 5 個では、大きい所と小さい所の差がはっきりし、山が少しまとまる
- 41 個では、$x = 0$ のまわり 1〜2 nm ほどにだけ大きな山ができ、その間はほとんど 0 になる

ただし、どの場合も同じ形が $2\pi/\Delta k \approx 31.4$ nm ごとにくり返しています。波数が $\Delta k$ の整数倍ずつ違う平面波は、$x$ が $2\pi/\Delta k$ 進むと全部そろって元に戻るからです（これがフーリエ級数で、くり返す形しか作れません）。間隔 $\Delta k$ を限りなく小さくすると、くり返しの間隔は限りなく長くなり、山は1つだけになります。そのとき和は積分になり

$$
\psi(x) = \frac{1}{\sqrt{2\pi}}\int_{-\infty}^{\infty} \phi(k)\,e^{ikx}\,dk
$$

と書けます。$\phi(k)$ は「波数 $k$ の平面波をどれだけ混ぜるか」を表す関数で、どんな形の $\psi(x)$ もこのように平面波の重ね合わせで書けることが知られています（**フーリエ変換**。ここでは結果だけ使います。くわしくは教材1 第25回「フーリエ変換」）。前の $1/\sqrt{2\pi}$ は、後で $\phi(k)$ の扱いが簡単になるように付けた決まりの数です。

### 幅の狭い固まりほど、たくさんの波数が要る

重みを $\phi(k) = \left(\dfrac{2\sigma_0^2}{\pi}\right)^{1/4} e^{-\sigma_0^2(k - k_0)^2}$ とすると、上の積分は高校の範囲を超えますが、答えが式で出せて（ガウス関数の積分。結果だけ使います）

$$
\psi(x) = \left(2\pi\sigma_0^2\right)^{-1/4}\, e^{-x^2/(4\sigma_0^2)}\, e^{ik_0x}
$$

になります。$e^{ik_0x}$ は波長 $2\pi/k_0$ の細かい波、$e^{-x^2/(4\sigma_0^2)}$ はそれを包む山の形です。第5回の例題3で見たように、$|\psi|^2$ は規格化されていて、位置のばらつき（標準偏差）は $\sigma_x = \sigma_0$ です。このような波束を **ガウス波束** といいます。

同じように $|\phi(k)|^2 \propto e^{-2\sigma_0^2(k-k_0)^2}$ を、波数 $k$ の確率密度と見ることができます（$\int|\phi|^2dk = 1$ になるように前の数を選んであります。この見方が正しいことは第11回「測れる量と演算子、期待値」と第13回「状態をベクトルで表す（重ね合わせと測定）」で扱います）。$|\phi|^2$ の山の形を $|\psi|^2$ と比べると、$\sigma_0^2$ が $1/(4\sigma_0^2)$ に置きかわった形なので、波数のばらつきは

$$
\sigma_k = \frac{1}{2\sigma_0}
$$

です。**位置の幅 $\sigma_0$ を狭くするほど、混ぜる波数の幅 $\sigma_k$ は広くなる** わけです。和を数値で計算して確かめます。

```python
sigma0 = 0.5 * nm                                  # 波束の位置の幅 σ0 [m]

def phi_k(k, k0=k0, sigma0=sigma0, x0=0.0):
    """ガウス波束の重み φ(k) [m^(1/2)]。x0 は t = 0 での山の中心 [m]"""
    return (2 * sigma0**2 / np.pi)**0.25 * np.exp(-sigma0**2 * (k - k0)**2 - 1j * k * x0)

x = np.linspace(-10 * nm, 50 * nm, 2401)           # 位置 [m]（刻み 0.025 nm）
ks = np.linspace(k0 - 4 / sigma0, k0 + 4 / sigma0, 401)   # 重ねる波数 [1/m]
dk = ks[1] - ks[0]
psi0_num = np.exp(1j * np.outer(x, ks)) @ phi_k(ks) * dk / np.sqrt(2 * np.pi)   # 積分を細かい和で
psi0_exact = (2 * np.pi * sigma0**2)**-0.25 * np.exp(-x**2 / (4 * sigma0**2) + 1j * k0 * x)
print("和と式の差の最大 / 山の高さ =", np.max(np.abs(psi0_num - psi0_exact)) / np.abs(psi0_exact).max())

def mean_std(grid, density):
    """分布 density（grid の上の確率密度）の平均と標準偏差"""
    mean = trapezoid(grid * density, grid)
    return mean, np.sqrt(trapezoid((grid - mean)**2 * density, grid))

rho_x = np.abs(psi0_num)**2
rho_k = np.abs(phi_k(ks))**2
print(f"∫|ψ|²dx = {trapezoid(rho_x, x):.6f}、∫|φ|²dk = {trapezoid(rho_k, ks):.6f}")
_, sx = mean_std(x, rho_x)
_, sk = mean_std(ks, rho_k)
print(f"σx = {sx / nm:.4f} nm、σk = {sk * nm:.4f} /nm（1/(2σ0) = {1 / (2 * sigma0) * nm:.4f} /nm）、σx·σk = {sx * sk:.4f}")
```

和と式はよく合い（差は山の高さの $10^{-8}$ 倍ほどで、重みがほぼ 0 になる $k_0 \pm 4/\sigma_0$ の外を足さなかった分です）、$\sigma_x = 0.5$ nm、$\sigma_k = 1$ /nm、掛けると $\sigma_x\sigma_k = 1/2$ です（ここで扱っているのは時刻 $t = 0$ のガウス波束です。時間がたつと $\sigma_x$ が増えて、この積は大きくなります。後の節「運動量の分布は時間がたっても変わらない」で確かめます）。運動量 $p = \hbar k$ に直すと、運動量のばらつきは $\sigma_p = \hbar\sigma_k$ なので

$$
\sigma_x\,\sigma_p = \frac{\hbar}{2}
$$

になります。第6回「箱に閉じこめた粒子」の $n = 1$ では $\sigma_x\sigma_p \approx 0.568\hbar$ でした。$t = 0$ のガウス波束の値 $\hbar/2$ はこれより小さく、実は $\sigma_x\sigma_p$ がとれるいちばん小さい値です。そのことは、一般の形で第14回「位置と運動量は同時に決まらない（不確定性関係）」で扱います。この回では、ガウス波束で「幅と運動量の広がりが反比例する」ことだけを使います。

平面波は $\sigma_k = 0$（運動量がぴったり決まる）で、そのかわり $\sigma_x$ が限りなく大きい（場所がまったく決まらない）、という極端な場合だったわけです。

### やってみよう

`sigma0 = 0.5 * nm` を `0.2 * nm` や `2 * nm` に変えて、このセルをもう一度実行しましょう。$\sigma_x$ と $\sigma_k$ はどう変わり、掛け算はどうなりますか。（変えた後は、`0.5 * nm` に戻して先へ進んでください。）

## 位相速度と群速度

次に時間を動かします。平面波1つでは、波の山（位相のそろった所）は $kx - \omega t$ が一定の所なので、速さ

$$
v_{\text{位相}} = \frac{\omega}{k}
$$

で進みます。これを **位相速度** といいます。では、固まりの山（包み）はどの速さで進むでしょうか。

いちばん簡単な、2つの平面波 $k_1 = k_0 - \Delta k$、$k_2 = k_0 + \Delta k$ の和で考えます。角振動数をそれぞれ $\omega_1$、$\omega_2$ とし、$\bar\omega = (\omega_1 + \omega_2)/2$、$\Delta\omega = (\omega_2 - \omega_1)/2$ とおくと、$e^{ia} + e^{ib} = e^{i(a+b)/2}\left(e^{i(a-b)/2} + e^{-i(a-b)/2}\right)$ から

$$
e^{i(k_1x - \omega_1t)} + e^{i(k_2x - \omega_2t)} = \underbrace{2\cos(\Delta k\,x - \Delta\omega\,t)}_{\text{包み}}\;\underbrace{e^{i(k_0x - \bar\omega t)}}_{\text{細かい波}}
$$

です。細かい波は $\bar\omega/k_0$ で進み、包みは $\Delta k\,x - \Delta\omega\,t$ が一定の所、つまり速さ $\Delta\omega/\Delta k$ で進みます。$\Delta k$ を小さくした極限が、包みの進む速さ

$$
v_{\text{群}} = \frac{d\omega}{dk}
$$

で、これを **群速度** といいます（「群」は波の集まりのこと）。音や水の波でも同じで、教材3 第15回「波の固まりの進み方（波束と群速度）」でくわしく扱っています。

電子の波では $\omega = \hbar k^2/2m$ なので

$$
v_{\text{位相}} = \frac{\omega}{k} = \frac{\hbar k}{2m} = \frac{p}{2m}, \qquad v_{\text{群}} = \frac{d\omega}{dk} = \frac{\hbar k}{m} = \frac{p}{m}
$$

です。**群速度は、古典力学の粒子の速さ $v = p/m$ にちょうど等しく**、位相速度はその半分です。第4回で「山の進む速さ $\omega/k$ は電子の速さ $p/m$ の半分になる」と言ったことの答えがこれで、電子の速さに当たるのは、波束の進む速さ（群速度）のほうです。単位は $\hbar k/m$ が $(\mathrm{J\,s})(1/\mathrm{m})/\mathrm{kg} = (\mathrm{kg\,m^2/s})/(\mathrm{kg\,m}) = \mathrm{m/s}$ で、速さになっています。

位相速度が測れない量であることも、ここから分かります。エネルギーの基準を $V_0$ だけずらすと（第4回の「位置エネルギーが一定の所では」）、$\omega$ は $V_0/\hbar$ だけずれ、$\omega/k$ は変わりますが、$d\omega/dk$ は変わりません。

ちなみに2つの波の場合は、$\Delta\omega = \dfrac{\omega_2 - \omega_1}{2} = \dfrac{\hbar}{2m}\cdot\dfrac{(k_0+\Delta k)^2 - (k_0-\Delta k)^2}{2} = \dfrac{\hbar k_0\Delta k}{m}$ なので、$\Delta k$ が小さくなくても包みはちょうど $\hbar k_0/m$ で進みます。2つの波の和で、包みの山と細かい波の山の1つを追いかけてみます。

```python
def omega(k, mass=m_e):
    """力を受けない粒子の平面波の角振動数 ω = ħk²/(2m) [1/s]"""
    return hbar * k**2 / (2 * mass)

v_group = hbar * k0 / m_e                          # 群速度 = p/m [m/s]
v_phase = omega(k0) / k0                           # 位相速度 [m/s]
print(f"k0 = {k0 * nm:.0f} /nm：運動エネルギー {hbar**2 * k0**2 / (2 * m_e) / e:.2f} eV")
print(f"群速度 ħk0/m = {v_group:.4e} m/s = {v_group * fs / nm:.3f} nm/fs、位相速度 = {v_phase * fs / nm:.3f} nm/fs")

dk2 = 0.5 / nm                                     # 2つの波の波数の差の半分 Δk [1/m]
k1, k2 = k0 - dk2, k0 + dk2
x2 = np.linspace(-2 * nm, 10 * nm, 3001)
t_show = 2 * fs
fig, ax = plt.subplots(figsize=(10, 4))
for t, color in [(0, "C0"), (t_show, "C1")]:
    two = np.exp(1j * (k1 * x2 - omega(k1) * t)) + np.exp(1j * (k2 * x2 - omega(k2) * t))
    ax.plot(x2 / nm, two.real, color=color, lw=0.8, label=f"t = {t / fs:.0f} fs の実部")
    ax.plot(x2 / nm, np.abs(two), color=color, lw=2)
ax.axvline(0, color="gray", ls=":")
ax.axvline(v_group * t_show / nm, color="k", ls="--", label=f"包みの山の位置（群速度で {v_group * t_show / nm:.2f} nm 進む）")
ax.axvline(v_phase * t_show / nm, color="C3", ls="-.", label=f"細かい波の山の位置（位相速度で {v_phase * t_show / nm:.2f} nm 進む）")
ax.set_xlabel("位置 x [nm]")
ax.set_ylabel(r"$\psi$")
ax.set_ylim(-2.2, 3.6)
ax.set_title("2つの平面波の和：包み（太線）と細かい波（細線）")
ax.legend(loc="upper right", fontsize=8)
ax.grid(True)
plt.show()
```

$k_0 = 10$ /nm（波長約 0.63 nm、運動エネルギー約 3.8 eV）の電子では、群速度は約 $1.16\times10^6$ m/s（1.16 nm/fs）、位相速度はその半分の 0.58 nm/fs です。2 fs の間に、包みの山（太線の山）は $x = 0$ から約 2.3 nm 進み、細かい波の、はじめ $x = 0$ にあった山は約 1.16 nm しか進んでいません。細かい波は包みの中を後ろへずれていくように見えます（細かい波の速さは正確には $\bar\omega/k_0$ で、$\hbar k_0/2m$ より $(\Delta k/k_0)^2 = 0.25$ % だけ速くなります）。

### やってみよう

`k0` は先へ進む前に変えないでください。かわりに、このセルの中だけで `k1, k2 = k0 - dk2, k0 + dk2` を `k1, k2 = 2 * k0 - dk2, 2 * k0 + dk2`（中心の波数を2倍）にして、`ax.axvline` の2本の線の位置も `2 * v_group`、`2 * v_phase` に直してみましょう。包みも細かい波も、2倍の速さで進むでしょうか。

## 波束の時間の変化を、平面波の重ね合わせで計算する

ガウス波束の平面波1つずつは、それぞれ自分の $\omega(k) = \hbar k^2/2m$ で $e^{i(kx - \omega(k)t)}$ と変わります。力がはたらかないとき、これはシュレーディンガー方程式の厳密な解で、重ね合わせても解なので

$$
\psi(x, t) = \frac{1}{\sqrt{2\pi}}\int_{-\infty}^{\infty}\phi(k)\,e^{i(kx - \omega(k)t)}\,dk
$$

が、時刻 $t$ の波動関数そのものです。近似は、積分を細かい和で置きかえることだけです。これを関数にします。

```python
def psi_xt(x, t, k0=k0, sigma0=sigma0, x0=0.0, mass=m_e, n_k=401):
    """力を受けないガウス波束の、時刻 t の波動関数 ψ(x, t) [m^(-1/2)]（平面波の重ね合わせ）"""
    ks = np.linspace(k0 - 4 / sigma0, k0 + 4 / sigma0, n_k)   # 重ねる波数（k0 ± 4/σ0 の外は重みがほぼ 0）
    dk = ks[1] - ks[0]
    waves = np.exp(1j * (np.outer(x, ks) - omega(ks, mass) * t))   # 各 x、各 k の平面波
    return waves @ phi_k(ks, k0, sigma0, x0) * dk / np.sqrt(2 * np.pi)

times = np.array([0, 3, 6, 9]) * fs
fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
for t in times:
    psi_t = psi_xt(x, t)
    line, = axes[0].plot(x / nm, np.abs(psi_t)**2 * nm, lw=2, label=f"t = {t / fs:.0f} fs")
    axes[0].plot(v_group * t / nm, 0, "o", color=line.get_color(), ms=8)   # 古典の粒子の位置
    axes[1].plot(x / nm, psi_t.real / np.sqrt(1 / nm), lw=0.6, color=line.get_color())
axes[0].set_ylabel(r"$|\psi|^2$ [1/nm]")
axes[0].set_title("電子のガウス波束（σ0 = 0.5 nm、k0 = 10 /nm）。点は速さ p/m で動く古典の粒子")
axes[0].legend(loc="upper right")
axes[1].set_ylabel(r"Re $\psi$ [$\mathrm{nm^{-1/2}}$]")
axes[1].set_xlabel("位置 x [nm]")
axes[1].set_xlim(-3, 15)
for ax in axes:
    ax.grid(True)
plt.tight_layout()
plt.show()
```

波束は右へ進みながら、山が低く、幅が広くなっていきます。山の中心は、速さ $p/m$ で動く古典の粒子（点）とぴったり重なっています。確率の合計と、平均の位置 $\langle x\rangle$ を数で確かめます。

```python
print(" t [fs]   ∫|ψ|²dx    <x> [nm]   x0 + (p/m)t [nm]   σx [nm]")
for t in np.array([0, 5, 10, 15, 20]) * fs:
    rho = np.abs(psi_xt(x, t))**2
    xm, xs = mean_std(x, rho)
    print(f"{t / fs:6.0f}   {trapezoid(rho, x):.6f}   {xm / nm:8.4f}   {v_group * t / nm:12.4f}      {xs / nm:.4f}")
```

確率の合計はずっと 1 のままで（第5回で見た、確率が保たれることです）、$\langle x\rangle$ は $x_0 + (p/m)t$ と合っています。一方、$\sigma_x$ は 0.5 nm から、20 fs で約 2.4 nm まで広がりました。

アニメーションでも見ます（細い線が実部、太い線が $|\psi|$ の包みです）。

```python
t_frames = np.linspace(0, 12 * fs, 37)
frames = [psi_xt(x, t) for t in t_frames]

fig, ax = plt.subplots(figsize=(10, 4))
line_re, = ax.plot([], [], lw=0.6, label=r"Re $\psi$")
line_abs, = ax.plot([], [], "k", lw=2, label=r"$\pm|\psi|$")
line_abs2, = ax.plot([], [], "k", lw=2)
dot, = ax.plot([], [], "ro", ms=8, label="古典の粒子（速さ p/m）")
ax.set_xlim(-3, 20)
ax.set_ylim(-1.3, 1.3)
ax.set_xlabel("位置 x [nm]")
ax.set_ylabel(r"$\psi$ [$\mathrm{nm^{-1/2}}$]")
ax.legend(loc="upper right")
ax.grid(True)
title = ax.set_title("")
scale = np.sqrt(1 / nm)

def update(i):
    psi_t = frames[i] / scale
    line_re.set_data(x / nm, psi_t.real)
    line_abs.set_data(x / nm, np.abs(psi_t))
    line_abs2.set_data(x / nm, -np.abs(psi_t))
    dot.set_data([v_group * t_frames[i] / nm], [0])
    title.set_text(f"t = {t_frames[i] / fs:.1f} fs")
    return line_re, line_abs, line_abs2, dot, title

anim = animation.FuncAnimation(fig, update, frames=len(t_frames), interval=120)
plt.close(fig)               # 静止画が重ねて出ないように閉じる
HTML(anim.to_jshtml())
```

再生すると、包みは赤い点と一緒に進み、その中の細かい波は包みより遅く、包みの中を後ろへずれていくのが見えます（位相速度が群速度の半分だからです）。包みはだんだん平たく広がります。

### 重ねる波数の刻みを粗くすると

この計算の近似は、積分を間隔 $\Delta k$ の和にしたことだけです。最初の節で見たように、和で作った形は $2\pi/\Delta k$ ごとにくり返すので、$\Delta k$ が粗すぎると、見ている範囲に「にせの写し」が現れます。重ねる波の数 `n_k` を 401（$\Delta k = 0.04$ /nm、くり返しの間隔約 157 nm）から 41（$\Delta k = 0.4$ /nm、くり返しの間隔約 16 nm）に減らして比べます。

```python
fig, ax = plt.subplots(figsize=(10, 4))
for n_k, style in [(401, "-"), (41, "--")]:
    dk_try = 8 / sigma0 / (n_k - 1)
    rho = np.abs(psi_xt(x, 10 * fs, n_k=n_k))**2
    ax.plot(x / nm, rho * nm, style, lw=2,
            label=f"n_k = {n_k}（Δk = {dk_try * nm:.2f} /nm、くり返し {2 * np.pi / dk_try / nm:.0f} nm）")
    print(f"n_k = {n_k}：-10〜50 nm の範囲の ∫|ψ|²dx = {trapezoid(rho, x):.4f}")
ax.set_xlabel("位置 x [nm]")
ax.set_ylabel(r"$|\psi|^2$ [1/nm]")
ax.set_title("t = 10 fs：刻みが粗いと、くり返しの写しが現れる")
ax.set_ylim(0, 0.45)
ax.legend(loc="upper center", fontsize=9)
ax.grid(True)
plt.show()
```

`n_k = 401` では山は1つで、確率の合計は 1 です。`n_k = 41` では、本物の山（約 11.6 nm）から約 15.7 nm おきに同じ形の写しが現れ、−10〜50 nm の範囲に山が4つ入って、範囲の中の確率の合計が 4 になってしまいます。これでは $\langle x\rangle$ も $\sigma_x$ も意味がありません。**くり返しの間隔 $2\pi/\Delta k$ が、波束が動き回る範囲より十分長くなるように、$\Delta k$ を細かくとる** 必要があります。

### やってみよう

`n_k = 41` を `101` や `201` に変えて、写しが範囲の外へ出ていく（くり返しの間隔が延びる）様子と、確率の合計が 1 に戻るかを確かめましょう。

## 波束は広がる

上で見た幅の広がりは、ガウス波束では式で書けます（積分を式で計算すると出ます。ここでは結果だけ使い、数値で確かめます）。

$$
\sigma_x(t) = \sigma_0\sqrt{1 + \left(\frac{t}{\tau}\right)^2}, \qquad \tau = \frac{2m\sigma_0^2}{\hbar}
$$

$\tau$ は「広がりが目立ち始める時間」の目安で、$t = \tau$ で幅は $\sqrt{2}$ 倍、$t = \sqrt{3}\,\tau$ で2倍になります。単位は $\mathrm{kg\,m^2}/(\mathrm{J\,s}) = \mathrm{kg\,m^2}/(\mathrm{kg\,m^2/s}) = \mathrm{s}$ で、時間です。**はじめの幅 $\sigma_0$ が狭いほど、質量が小さいほど、$\tau$ は短く、早く広がります**。

なぜ広がるのでしょうか。$t$ が $\tau$ よりずっと大きいと、式は

$$
\sigma_x(t) \approx \frac{\hbar}{2m\sigma_0}\,t = \frac{\sigma_p}{m}\,t
$$

になります（$\sigma_p = \hbar/(2\sigma_0)$）。波束には運動量が $\sigma_p$ くらいばらついた成分が混ざっていて、速さが $\sigma_p/m$ くらいばらついているので、時間がたつと速い成分は前へ、遅い成分は後ろへ離れていく、というわけです。実は、上の $\sigma_x(t)$ の式は、「位置が $\sigma_0$、速さが $\sigma_p/m$ だけ、互いに関係なくばらついた古典の粒子の集まり」の広がり $\sqrt{\sigma_0^2 + (\sigma_p t/m)^2}$ とまったく同じ形です。数値で計算した幅、式、古典の粒子の集まり（乱数で作る）を比べます。

```python
tau = 2 * m_e * sigma0**2 / hbar
print(f"τ = {tau / fs:.3f} fs、幅が2倍になる時刻 √3 τ = {np.sqrt(3) * tau / fs:.3f} fs")

t_list = np.linspace(0, 20 * fs, 11)
sx_num = np.array([mean_std(x, np.abs(psi_xt(x, t))**2)[1] for t in t_list])
t_fine = np.linspace(0, 20 * fs, 200)
sx_formula = sigma0 * np.sqrt(1 + (t_fine / tau)**2)

# 古典の粒子 10 万個：位置は σ0、速さは σp/m だけ、互いに関係なくばらつく
rng = np.random.default_rng(0)
sigma_p = hbar / (2 * sigma0)
x_start = rng.normal(0, sigma0, 100_000)
v_start = rng.normal(v_group, sigma_p / m_e, 100_000)
sx_classical = np.array([np.std(x_start + v_start * t) for t in t_list])

plt.plot(t_fine / fs, sx_formula / nm, "k", lw=2, label=r"式 $\sigma_0\sqrt{1+(t/\tau)^2}$")
plt.plot(t_list / fs, sx_num / nm, "o", ms=8, label="波束（平面波の重ね合わせ）")
plt.plot(t_list / fs, sx_classical / nm, "x", ms=10, mew=2, label="古典の粒子の集まり（乱数）")
plt.plot(t_fine / fs, sigma_p / m_e * t_fine / nm, ":", label=r"$\sigma_p t/m$（t が大きいとき）")
plt.xlabel("時刻 t [fs]")
plt.ylabel(r"位置の幅 $\sigma_x$ [nm]")
plt.title("電子のガウス波束（σ0 = 0.5 nm）の幅")
plt.legend(loc="upper left")
plt.grid(True)
plt.show()
print("波束と式の差の最大 =", np.max(np.abs(sx_num - sigma0 * np.sqrt(1 + (t_list / tau)**2))) / nm, "nm")
```

幅 0.5 nm の電子の波束では $\tau \approx 4.3$ fs で、約 7.5 fs で幅が2倍になります。数値で計算した幅は式と、計算の誤差の範囲（$10^{-12}$ nm より小さい）で一致し、乱数で作った古典の粒子の集まりとも合っています（集まりのほうは、10 万個で数えた分の 0.2 % ほどのばらつきがあります）。

ただし、「量子の波束は、ばらついた古典の粒子の集まりと同じ」と言い切ってはいけません。広がり方（$\sigma_x$）は同じですが、波束は1個の電子の状態で、重なった所で干渉を起こします（第3回「粒子なのに干渉する（二重スリット）」）。また、どんなに工夫しても $\sigma_x\sigma_p$ を $\hbar/2$ より小さくできない点も、古典の集まりとは違います。

### 速い成分は前へ、遅い成分は後ろへ

速い成分が前へ出ていく様子は、波の形にも表れます。少し時間がたった波束の実部を拡大すると、前（右）のほうが波長が短く（波数が大きく、速い）、後ろのほうが波長が長く（遅い）なっています。各場所の波数（その場所の波の細かさ）を、$\psi$ の位相（複素数の角度）が場所とともに変わる割合 $d(\arg\psi)/dx$ として求めます。

```python
t_c = 15 * fs
psi_c = psi_xt(x, t_c)
xc = v_group * t_c                                  # 波束の中心 [m]
sx_c = sigma0 * np.sqrt(1 + (t_c / tau)**2)
window = np.abs(x - xc) < 2 * sx_c                  # 中心から ±2σx の範囲だけ見る
phase = np.unwrap(np.angle(psi_c[window]))          # 位相（2π のとびをつないだもの）
k_local = np.gradient(phase, x[window])             # その場所の波数 [1/m]

fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
axes[0].plot(x[window] / nm, psi_c[window].real / np.sqrt(1 / nm), lw=0.8)
axes[0].plot(x[window] / nm, np.abs(psi_c[window]) / np.sqrt(1 / nm), "k", lw=2)
axes[0].set_ylabel(r"Re $\psi$ [$\mathrm{nm^{-1/2}}$]")
axes[0].set_title(f"t = {t_c / fs:.0f} fs の波束：前のほうが波が細かい")
axes[1].plot(x[window] / nm, k_local * nm, lw=2, label="その場所の波数（数値）")
axes[1].plot(x[window] / nm, m_e * x[window] / (hbar * t_c) * nm, "--", label=r"$m x/(\hbar t)$：t で x まで進める速さの波数")
axes[1].axhline(k0 * nm, color="gray", ls=":", label="中心の波数 k0")
axes[1].set_ylabel("波数 k [1/nm]")
axes[1].set_xlabel("位置 x [nm]")
axes[1].legend(loc="upper left", fontsize=9)
for ax in axes:
    ax.grid(True)
plt.tight_layout()
plt.show()
```

波束の中心では波数がちょうど $k_0$ で、前ほど大きく、後ろほど小さくなっています。破線の $mx/(\hbar t)$ は「時刻 0 に $x = 0$ を出て、時間 $t$ でちょうど $x$ まで来られる速さ $v = x/t$ をもつ成分の波数」（$\hbar k = mv$）です。数値の線は破線に近く、時間がたつほど（$t \gg \tau$ で）重なっていきます。波束が広がると、**それぞれの場所には、そこまで来られる速さの成分が集まる** わけです。

### やってみよう

`t_c = 15 * fs` を `40 * fs` に変えてみましょう（波束の右端は `x` の範囲 −10〜50 nm から少しはみ出すので、グラフは 50 nm で切れます。見える範囲で比べてください）。数値の線と破線は、より重なるでしょうか。

## 運動量の分布は時間がたっても変わらない

位置の幅は広がり続けますが、運動量のほうはどうでしょうか。重ね合わせの式を見ると、時刻 $t$ の波束の重みは $\phi(k)\,e^{-i\omega(k)t}$ で、時間とともに変わるのは位相（複素数の角度）だけです。その絶対値の2乗は

$$
\left|\phi(k)\,e^{-i\omega(k)t}\right|^2 = |\phi(k)|^2
$$

で、時間によりません。**力がはたらかなければ、運動量の分布は変わらない** ということで、古典力学で力がはたらかない粒子の運動量が一定であること（運動量の保存）に対応しています。

確かめるために、時刻 $t$ の $\psi(x, t)$ から、逆に $\phi(k, t)$ を数値積分で取り出します（フーリエ変換の逆向きの式 $\phi(k) = \frac{1}{\sqrt{2\pi}}\int\psi(x)\,e^{-ikx}\,dx$ です。結果だけ使います）。

```python
k_grid = np.linspace(k0 - 4 / sigma0, k0 + 4 / sigma0, 201)
fig, ax = plt.subplots(figsize=(9, 4))
print(" t [fs]   σx [nm]   σp [kg·m/s]    <p> [kg·m/s]    σx·σp / ħ")
for t, style in [(0, "-"), (10 * fs, "--"), (20 * fs, ":")]:
    psi_t = psi_xt(x, t)
    phi_t = trapezoid(psi_t[None, :] * np.exp(-1j * np.outer(k_grid, x)), x, axis=1) / np.sqrt(2 * np.pi)
    rho_k_t = np.abs(phi_t)**2
    ax.plot(k_grid * nm, rho_k_t / nm, style, lw=3, label=f"t = {t / fs:.0f} fs")
    km, sk_t = mean_std(k_grid, rho_k_t)
    _, sx_t = mean_std(x, np.abs(psi_t)**2)
    print(f"{t / fs:6.0f}   {sx_t / nm:7.4f}   {hbar * sk_t:.4e}     {hbar * km:.4e}      {sx_t * hbar * sk_t / hbar:.4f}")
ax.set_xlabel("波数 k [1/nm]")
ax.set_ylabel(r"$|\phi(k)|^2$ [nm]")
ax.set_title("波数（運動量 p = ħk）の分布は時間がたっても同じ")
ax.legend(loc="upper right")
ax.grid(True)
plt.show()
```

3つの時刻の $|\phi(k)|^2$ は、グラフの上でぴったり重なっています。運動量の平均 $\langle p\rangle = \hbar k_0 \approx 1.05\times10^{-24}$ kg·m/s も、ばらつき $\sigma_p = \hbar/(2\sigma_0) \approx 1.05\times10^{-25}$ kg·m/s も変わらず、$\sigma_x$ だけが増えるので、$\sigma_x\sigma_p$ は $t = 0$ の $\hbar/2$ から、10 fs で約 $1.26\hbar$、20 fs で約 $2.37\hbar$ と大きくなっていきます。$\sigma_x\sigma_p = \hbar/2$ になるのは、ガウス波束でも、山がいちばん狭い瞬間（ここでは $t = 0$）だけです。

### やってみよう

上の「波束は広がる」の式 $\sigma_x(t)$ を使い、$\sigma_x\sigma_p/\hbar = \frac{1}{2}\sqrt{1 + (t/\tau)^2}$ になることを、表の数と比べて確かめましょう。

## 実例：どれくらいの速さで広がるか（電子・原子・野球のボール）

日常のボールが勝手にぼやけて広がっていかないのはなぜでしょうか。幅が2倍になる時間 $\sqrt{3}\,\tau = \sqrt{3}\cdot 2m\sigma_0^2/\hbar$ と、速さのばらつき $\sigma_v = \sigma_p/m = \hbar/(2m\sigma_0)$ を、いろいろな物で見積もります。どれも、ほかの物と何もやり取りしない（力を受けず、光や空気ともぶつからない）理想化した場合の値です。

- 電子を原子くらいの幅 0.1 nm に決めたとき
- 電子を 1 µm に決めたとき
- ルビジウム 87 の原子（質量 86.909 u。レーザーで冷やす実験によく使われる原子）を 1 µm に決めたとき
- 野球のボール（質量 0.145 kg）の位置を 1 nm（原子数個分）まで決めたとき

```python
year = 365.25 * 24 * 3600                           # 1年 [s]
objects = [
    ("電子、σ0 = 0.1 nm", m_e, 0.1e-9),
    ("電子、σ0 = 1 µm", m_e, 1e-6),
    ("Rb87 原子、σ0 = 1 µm", 86.909 * m_u, 1e-6),
    ("野球のボール、σ0 = 1 nm", 0.145, 1e-9),
]
for name, mass, s0 in objects:
    tau_o = 2 * mass * s0**2 / hbar
    sigma_v = hbar / (2 * mass * s0)
    print(f"{name}：τ = {tau_o:.2e} s、幅が2倍になる時間 = {np.sqrt(3) * tau_o:.2e} s（{np.sqrt(3) * tau_o / year:.1e} 年）、"
          f"速さのばらつき σv = {sigma_v:.2e} m/s")
```

- 原子くらいの幅に決めた電子は、約 $3\times10^{-16}$ s で幅が2倍になります。速さのばらつきは約 $5.8\times10^5$ m/s もあり、何もなければ、1 秒後には数百 km に広がる計算です。原子の中の電子が広がっていかないのは、原子核に引かれて閉じこめられているからです（閉じこめられた電子の状態は、第6回の箱のように定常状態で、広がりません）
- 1 µm に決めた電子でも、約 $3\times10^{-8}$ s（30 ns）で2倍になります
- ルビジウム原子は電子より約 16 万倍重いので、1 µm の幅が2倍になるのに約 5 ms かかります。冷やした原子の実験はミリ秒くらいの時間で行われるので、この広がりが問題になる大きさです
- 野球のボールでは約 $5\times10^{15}$ s、およそ 1.5 億年です。投げてからミットに届くまでの 0.5 秒ほどの間の広がりはまったく測れません（$t/\tau \approx 2\times10^{-16}$ なので、幅は $\frac{1}{2}(t/\tau)^2 \approx 2\times10^{-32}$ の割合しか増えません）

$\tau$ は $m\sigma_0^2$ に比例するので、重い物、大きな幅の物ほど、広がりはけた違いに遅くなります。日常の物が古典力学どおりに、決まった場所を決まった速さで動いているように見えるのは、このためです。（実際の物は、まわりの空気の分子や光とたえずぶつかっていて、孤立した自由な粒子とは見なせません。この見積もりは、ほかの物とのやり取りを無視した理想化です。）

### やってみよう

`objects` に「陽子、σ0 = 0.1 nm」（質量 `const.m_p`）を足してみましょう。電子の同じ幅のときと比べて、$\tau$ は何倍になると予想できますか。

## 箱の中の波束：いったん崩れて、また元に戻る（量子リバイバル）

最後に、波束を第6回「箱に閉じこめた粒子」の箱に入れたらどうなるかを、一言だけ見ておきます。第6回で見たように、箱の中のどんな形も定常状態の重ね合わせ $\psi(x, 0) = \sum c_n\varphi_n(x)$ で書け、時刻 $t$ では

$$
\psi(x, t) = \sum_n c_n\,\varphi_n(x)\,e^{-iE_nt/\hbar}, \qquad E_n = n^2E_1
$$

です。これも厳密な時間の変化です。古典のボールなら、壁の間を周期 $T_{\text{古典}} = 2L/v$ で往復し続けます。量子の波束は、はじめはボールのように往復しますが、広がって壁で跳ね返った波どうしが重なり、やがて箱全体に崩れてしまいます。

ところが、$E_n$ が $E_1$ の整数倍（$n^2$ 倍）なので、$t = T_{\text{rev}} = h/E_1$ になると、すべての項の $e^{-iE_nt/\hbar} = e^{-2\pi i n^2}$ が同時に 1 に戻ります。つまり **波束は元の形にぴったり戻ります**。これを **量子リバイバル**（「よみがえり」の意味）といいます。$E_1 = h^2/(8mL^2)$ を入れると $T_{\text{rev}} = 8mL^2/h$ です。幅 10 nm の箱に、$k_0 = 5$ /nm の電子の波束（$\sigma_0 = 0.5$ nm）を入れて計算します。

```python
L_r = 10 * nm                                       # 箱の幅 [m]
x_r = np.linspace(0, L_r, 1001)
n_r = np.arange(1, 101)                             # 重ねる定常状態の番号
phi_n = np.sqrt(2 / L_r) * np.sin(np.pi * np.outer(n_r, x_r) / L_r)   # φ_n(x)（行が n）
E_n = (hbar * np.pi * n_r / L_r)**2 / (2 * m_e)

k_r, s_r, x_r0 = 5 / nm, 0.5 * nm, 3 * nm           # 波束の中心の波数、幅、はじめの位置
psi_r0 = (2 * np.pi * s_r**2)**-0.25 * np.exp(-(x_r - x_r0)**2 / (4 * s_r**2) + 1j * k_r * x_r)
c_r = trapezoid(phi_n * psi_r0, x_r, axis=1)        # c_n = ∫ φ_n ψ dx（第6回と同じ）
print(f"Σ|c_n|² = {np.sum(np.abs(c_r)**2):.6f}")

T_rev = 8 * m_e * L_r**2 / h
T_cl = 2 * L_r / (hbar * k_r / m_e)
print(f"古典の往復の周期 = {T_cl / fs:.1f} fs、リバイバルの時間 T_rev = {T_rev / fs:.0f} fs（往復 {T_rev / T_cl:.1f} 回分）")

def psi_box_t(t):
    return (c_r * np.exp(-1j * E_n * t / hbar)) @ phi_n

fig, axes = plt.subplots(1, 4, figsize=(15, 3.5), sharey=True)
for ax, (t, label) in zip(axes, [(0, "t = 0"), (0.1 * T_rev, r"$t = 0.1\,T_{\rm rev}$"),
                                 (0.25 * T_rev, r"$t = T_{\rm rev}/4$"), (T_rev, r"$t = T_{\rm rev}$")]):
    ax.plot(x_r / nm, np.abs(psi_box_t(t))**2 * nm, lw=2)
    ax.set_title(f"{label}（{t / fs:.0f} fs）")
    ax.set_xlabel("位置 x [nm]")
    ax.grid(True)
axes[0].set_ylabel(r"$|\psi|^2$ [1/nm]")
plt.tight_layout()
plt.show()
overlap = abs(trapezoid(np.conj(psi_r0) * psi_box_t(T_rev), x_r))**2
print(f"T_rev での、はじめの状態との重なり |∫ψ0* ψ dx|² = {overlap:.6f}")
```

この箱では古典の往復の周期が約 35 fs、$T_{\text{rev}}$ は約 1100 fs（1.1 ps）で、往復およそ 32 回分です。$0.1\,T_{\text{rev}}$ では波束は崩れて箱全体に広がり、細かい模様（跳ね返った波どうしの干渉）ができています。$T_{\text{rev}}/4$ では、元の形の固まりが、はじめの場所（3 nm）と左右に裏返した場所（7 nm）に、高さ半分ずつの2つに分かれて現れ（部分的なリバイバル。裏返した場所に現れる理由は例題4で見ます）、$T_{\text{rev}}$ でははじめの形に戻り、はじめの状態との重なりは 1 です。

エネルギーがちょうど整数倍に並ぶのは、壁が無限に高い理想化の箱だからで、実際の井戸では戻り方は不完全になります。それでも、原子の中の電子の波束（電子を高いエネルギーの状態に上げた原子の中で、短い光のパルスで作る）などで、いったん崩れた波束がまた現れる様子が実験で観測されています。

## 例題

### 例題1

電子のガウス波束のはじめの幅を $\sigma_0 = 0.25$ nm（上の半分）にしたとき、$\tau$ と、幅が2倍になる時刻を求めましょう。また、`psi_xt` の引数 `sigma0=0.25 * nm` を使って、$t = 10$ fs の幅を数値で計算し、式と比べてください。$\sigma_0 = 0.5$ nm のときと比べて、2倍になる時刻は何倍ですか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。τ = 2mσ0²/ħ で σ0 を半分にすると、τ は何倍になりますか。」

### 例題2

ルビジウム 87 の原子（質量 86.909 u）を幅 $\sigma_0 = 1$ µm のガウス波束にして放したとします。$\tau$ と、1 秒後の幅 $\sigma_x(1\ \mathrm{s})$ を求めましょう。また、同じ原子を地球の重力で 1 秒落とすと何 m 落ちるかと比べてください（重力は波束の幅の広がり方を変えないことが知られています。結果だけ使ってよい）。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。t が τ よりずっと大きいとき、σx(t) はどんな簡単な式で近似できますか。」

### 例題3

`psi_xt` を使い、$t = 0, 2, 4, \dots, 20$ fs で $\langle x\rangle$ と $\sigma_x$ を数値で求めましょう。$\langle x\rangle$ を $t$ に対して直線で近似して（`np.polyfit(t, y, 1)` は、点に最もよく合う直線の傾きと切片を返します）、傾きが群速度 $\hbar k_0/m$ と合うかを確かめてください。さらに $\sigma_x^2$ を $t^2$ に対して直線で近似し、傾きが $(\hbar/2m\sigma_0)^2$、切片が $\sigma_0^2$ になることも確かめましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。σx(t)² = σ0² + (ħ/(2mσ0))² t² の形を見ると、横軸と縦軸に何をとれば直線になりますか。」

### 例題4

量子リバイバルの節の箱で、$t = T_{\text{rev}}/2$ の $|\psi|^2$ を計算し、はじめの $|\psi(x, 0)|^2$ を左右に裏返した形 $|\psi(L - x, 0)|^2$ と比べましょう（NumPy では配列 `a` を `a[::-1]` で逆順にできます。`x_r` は 0 から $L$ まで等間隔なので、これで裏返しになります）。また、箱の幅を 5 nm、10 nm、20 nm にしたときの $T_{\text{rev}}$ を求め、$L$ を2倍にすると何倍になるかを答えてください。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。t = T_rev/2 のとき、e^{-iE_n t/ħ} は n が偶数と奇数でそれぞれいくつになりますか。」

## この回のポイント

- 平面波は規格化できず場所も決まらない。波数の少しずつ違う平面波を重ねると、場所のおおよそ決まった波束ができ（フーリエの考え）、ガウス波束の山がいちばん狭い瞬間（ここでは $t = 0$）には、位置の幅と波数の幅が $\sigma_x\sigma_k = 1/2$（$\sigma_x\sigma_p = \hbar/2$）と反比例する。時間がたつと積は大きくなる
- 細かい波の山は位相速度 $\omega/k = p/2m$ で、波束の包みは群速度 $d\omega/dk = p/m$ で進む。群速度が古典の粒子の速さで、$\langle x\rangle$ は $x_0 + (p/m)t$ と動く
- 力がはたらかない波束は $\sigma_x(t) = \sigma_0\sqrt{1 + (t/\tau)^2}$（$\tau = 2m\sigma_0^2/\hbar$）と広がるが、運動量の分布は変わらない。$\tau$ は電子ではとても短く、重い物ではけた違いに長い。箱の中では、波束はいったん崩れて $T_{\text{rev}} = 8mL^2/h$ で元に戻る

## 解答

### 例題1の解答

```python
s_half = 0.25 * nm
tau_half = 2 * m_e * s_half**2 / hbar
print(f"τ = {tau_half / fs:.3f} fs、幅が2倍になる時刻 = {np.sqrt(3) * tau_half / fs:.3f} fs（σ0 = 0.5 nm のときの {tau_half / tau:.2f} 倍）")
t1 = 10 * fs
sx_half = mean_std(x, np.abs(psi_xt(x, t1, sigma0=s_half))**2)[1]
print(f"t = 10 fs の幅：数値 {sx_half / nm:.4f} nm、式 {s_half * np.sqrt(1 + (t1 / tau_half)**2) / nm:.4f} nm")
```

$\tau \approx 1.08$ fs、幅が2倍になるのは約 1.87 fs で、$\sigma_0 = 0.5$ nm のときの 1/4 倍です（$\tau \propto \sigma_0^2$）。10 fs 後の幅は約 2.33 nm で、はじめの 0.5 nm の波束（10 fs で約 1.26 nm）より広くなります。はじめに狭く決めた波束ほど運動量の広がり $\hbar/(2\sigma_0)$ が大きいので、後で速く広がり、やがて追い抜くわけです。

### 例題2の解答

```python
m_Rb = 86.909 * m_u
s_Rb = 1e-6
tau_Rb = 2 * m_Rb * s_Rb**2 / hbar
t2 = 1.0
print(f"τ = {tau_Rb * 1e3:.3f} ms")
print(f"1 秒後の幅 σx = {s_Rb * np.sqrt(1 + (t2 / tau_Rb)**2) * 1e3:.3f} mm（近似 ħt/(2mσ0) = {hbar * t2 / (2 * m_Rb * s_Rb) * 1e3:.3f} mm）")
print(f"1 秒で落ちる距離 gt²/2 = {const.g * t2**2 / 2:.2f} m")
```

$\tau \approx 2.7$ ms なので、1 秒は $\tau$ の約 365 倍で、$\sigma_x \approx \hbar t/(2m\sigma_0) \approx 0.37$ mm です。1 µm に決めた原子が 1 秒で 0.4 mm ほどに広がります。一方、1 秒で落ちる距離は約 4.9 m で、ずっと大きいので、冷やした原子の実験で原子を長く観察するには、落ちないように支える工夫や、高い塔の中で落とすなどの工夫が要ります。

### 例題3の解答

```python
t_fit = np.arange(0, 21, 2) * fs
xm_list, sx_list = [], []
for t in t_fit:
    xm_t, sx_t = mean_std(x, np.abs(psi_xt(x, t))**2)
    xm_list.append(xm_t)
    sx_list.append(sx_t)
xm_list, sx_list = np.array(xm_list), np.array(sx_list)

slope_x, icpt_x = np.polyfit(t_fit, xm_list, 1)
print(f"<x> の傾き = {slope_x:.6e} m/s、群速度 ħk0/m = {v_group:.6e} m/s")
slope_s, icpt_s = np.polyfit(t_fit**2, sx_list**2, 1)
print(f"σx² の傾き = {slope_s:.6e} m²/s²、(ħ/(2mσ0))² = {(hbar / (2 * m_e * sigma0))**2:.6e} m²/s²")
print(f"σx² の切片 = {icpt_s:.6e} m²、σ0² = {sigma0**2:.6e} m²")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(t_fit / fs, xm_list / nm, "o", label="数値")
axes[0].plot(t_fit / fs, (slope_x * t_fit + icpt_x) / nm, "-", label="直線の近似")
axes[0].set_xlabel("時刻 t [fs]")
axes[0].set_ylabel(r"$\langle x\rangle$ [nm]")
axes[1].plot((t_fit / fs)**2, (sx_list / nm)**2, "o", label="数値")
axes[1].plot((t_fit / fs)**2, (slope_s * t_fit**2 + icpt_s) / nm**2, "-", label="直線の近似")
axes[1].set_xlabel(r"$t^2$ [fs$^2$]")
axes[1].set_ylabel(r"$\sigma_x^2$ [nm$^2$]")
for ax in axes:
    ax.legend(loc="upper left")
    ax.grid(True)
plt.tight_layout()
plt.show()
```

$\langle x\rangle$ の傾きは約 $1.158\times10^6$ m/s で、群速度 $\hbar k_0/m$ と有効数字の範囲で一致します。$\sigma_x^2$ は $t^2$ に対してきれいな直線になり、傾きは $(\hbar/2m\sigma_0)^2 \approx 1.34\times10^{10}$ m²/s²（これは速さのばらつき $\sigma_v \approx 1.16\times10^5$ m/s の2乗）、切片は $\sigma_0^2 = 2.5\times10^{-19}$ m² です。

### 例題4の解答

```python
rho_half = np.abs(psi_box_t(T_rev / 2))**2
rho_mirror = np.abs(psi_r0[::-1])**2                # はじめの |ψ|² を左右に裏返したもの
print("T_rev/2 の |ψ|² と、裏返したはじめの |ψ|² の差の最大 / 山の高さ =",
      np.max(np.abs(rho_half - rho_mirror)) / rho_mirror.max())

plt.plot(x_r / nm, np.abs(psi_r0)**2 * nm, label="t = 0")
plt.plot(x_r / nm, rho_half * nm, lw=3, label=r"$t = T_{\rm rev}/2$")
plt.plot(x_r / nm, rho_mirror * nm, "k--", label="t = 0 を左右に裏返したもの")
plt.xlabel("位置 x [nm]")
plt.ylabel(r"$|\psi|^2$ [1/nm]")
plt.ylim(0, 1.2)
plt.legend(loc="upper center")
plt.grid(True)
plt.show()

for L_w in [5 * nm, 10 * nm, 20 * nm]:
    print(f"L = {L_w / nm:.0f} nm：T_rev = {8 * m_e * L_w**2 / h / fs:.0f} fs")
```

$T_{\text{rev}}/2$ では、波束ははじめの形を左右に裏返した所（$x = L - x_0 = 7$ nm）に現れます（差は、和を 100 項で打ち切ったことによる小さな誤差だけです）。$t = T_{\text{rev}}/2$ では $e^{-iE_nt/\hbar} = e^{-i\pi n^2} = (-1)^n$ で（$n^2$ と $n$ は偶奇が同じ）、一方 $\varphi_n(L - x) = \sin(n\pi - n\pi x/L)\sqrt{2/L} = -(-1)^n\varphi_n(x)$ なので、$\psi(x, T_{\text{rev}}/2) = -\psi(L - x, 0)$ となるからです。進む向きも逆になっています。$T_{\text{rev}}$ は 5 nm で約 275 fs、10 nm で約 1100 fs、20 nm で約 4400 fs で、$L$ を2倍にすると4倍です（$T_{\text{rev}} = 8mL^2/h \propto L^2$）。

次の回：第8回「シュレーディンガー方程式をコンピュータで解く」
