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

# 教材3「振動と波」第5回　外から揺らす振動と共振

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/3_waves/05_driven_resonance.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

**この回でできるようになること**

- 減衰のあるばねを周期的な力 $F_0\cos\omega t$ で揺らしたとき、はじめの過渡（自分の振動が減衰で消えていく間）のあと、揺らす振動数で揺れる定常状態になることを、`solve_ivp` で見る
- 定常状態を複素数 $x=\mathrm{Re}\,[Xe^{i\omega t}]$ で求め、振幅 $|X|$ と位相の遅れを、揺らす角振動数 $\omega$ の関数としてグラフにする。共振のピークの位置・高さ・幅と Q 値のつながりを言う
- 力がする仕事率と、減衰で失う仕事率がつりあうことを数で確かめる。減衰が無いと共振で振幅が増え続けること、刻みや計算する時間の長さで見え方が変わることを見る

**先に済ませておく回**：第4回「だんだん弱まる振動（減衰振動）」（$\gamma=b/2m$、$\omega_0$、Q 値 $Q=\omega_0/(2\gamma)$ を使います）と、第2回「単振動を式で解く（数学：三角関数と複素数で表す）」（複素数 $e^{+i\omega t}$ で表して実部を取る書き方を使います）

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

## 揺らされると、なぜ大きく揺れるのか

ブランコに乗っているとき、友達に背中を、揺れに合わせて押してもらうと、少しの力でも大きく揺れていきます。同じ力でも、揺れのタイミングと合わないと、ほとんど揺れません。洗濯機の脱水が始まるとき、回転が上がっていく途中で一度だけ「ガタガタ」と大きく揺れ、さらに回転が上がると静かになることがあります。ラジオのつまみを回すと、ある場所でだけ放送が聞こえます。

どれも、**外から周期的な力で揺らされている振動**です。第4回「だんだん弱まる振動（減衰振動）」では、おもりを放したあとの、自分の振動が弱まっていく様子を見ました。この回では、外から力を加え続けたときに、最後にどんな揺れ方に落ち着くのか、そして揺らす振動数によって揺れの大きさがどう変わるのかを、式と数で見ます。結論を先に言うと、揺れは「揺らす振動数」に落ち着き、その大きさは揺らす振動数がおもりの固有振動数に近いと極端に大きくなります。これが**共振**です。

## 周期的な力を入れた運動方程式

第4回「だんだん弱まる振動（減衰振動）」と同じ、ばね定数 $k$、質量 $m$、抵抗係数 $b$ のばねに、周期的な力 $F(t)=F_0\cos\omega t$ を加えます。$F_0$ [N] は力の大きさ（振幅）、$\omega$ [rad/s] は力の角振動数です。運動方程式は、

$$
m\ddot x=-kx-b\dot x+F_0\cos\omega t
$$

です。両辺を $m$ で割って、第4回「だんだん弱まる振動（減衰振動）」と同じ $\gamma=b/(2m)$ [1/s]、$\omega_0=\sqrt{k/m}$ [rad/s] を使うと、

$$
\ddot x+2\gamma\dot x+\omega_0^2x=\frac{F_0}{m}\cos\omega t
$$

になります。右辺が 0 だった第4回「だんだん弱まる振動（減衰振動）」の式に、外から加える力の項がついた形です。次元を確かめると、右辺の $F_0/m$ は N/kg $=\mathrm{m/s^2}$ で、左辺の $\ddot x$ と同じです。

この回では、これまでの回と同じ質量 $m=0.50\ \mathrm{kg}$、ばね定数 $k=50\ \mathrm{N/m}$ で、$F_0=1.0\ \mathrm{N}$ とします。$\omega_0=\sqrt{50/0.5}=10\ \mathrm{rad/s}$（周期 約 0.63 s）です。もし力を $\omega\to0$ のようにとてもゆっくり変えれば、おもりは力に合わせて静かについていき、位置は $F_0/k=1.0/50=0.020\ \mathrm{m}$（20 mm）になります。この 20 mm が、これから見る揺れの大きさの目安（基準）です。

## solve_ivp で解く：はじめの過渡と、そのあとの定常状態

まず、`solve_ivp` で解いてみます。位置 0、速度 0 の静止状態から、$t=0$ で力を加え始めます。抵抗は $b=1.0\ \mathrm{kg/s}$（$\gamma=1.0\ \mathrm{1/s}$、$Q=5$）、力の角振動数は $\omega=8\ \mathrm{rad/s}$（固有角振動数 10 より少し低い）とします。

```python
m_val, k_val, F0 = 0.50, 50.0, 1.0        # 質量 [kg]、ばね定数 [N/m]、力の大きさ [N]
omega0 = np.sqrt(k_val / m_val)           # 固有角振動数 [rad/s]
print(f"ω0 = {omega0:.1f} rad/s、静かにゆっくり押したときの位置 F0/k = {F0 / k_val * 1000:.0f} mm")

def solve_driven(b, omega, t_end, dt=0.001, rtol=1e-10):
    """静止状態から力 F0 cos(ωt) を加え始めたときの解。時刻 [s]、位置 [m]、速度 [m/s] の配列を返す。"""
    def rhs(t, y):
        # y = [位置 x, 速度 v]。m x'' = -k x - b x' + F0 cos(ωt)
        return [y[1], (F0 * np.cos(omega * t) - k_val * y[0] - b * y[1]) / m_val]
    t = np.linspace(0, t_end, int(round(t_end / dt)) + 1)
    sol = solve_ivp(rhs, [0, t_end], [0.0, 0.0], t_eval=t, rtol=rtol, atol=1e-12)
    return t, sol.y[0], sol.y[1]

b, omega = 1.0, 8.0
gamma = b / (2 * m_val)
t, x, v = solve_driven(b, omega, 12.0)

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(t, x * 1000, label="位置 x")
ax.plot(t, F0 * np.cos(omega * t) / k_val * 1000, "--", lw=1, label="力 $F_0\\cos\\omega t$ を $k$ で割ったもの")
ax.set_xlabel("時間 t [s]")
ax.set_ylabel("位置 x [mm]")
ax.legend(loc="upper right")
ax.grid(True)
plt.show()
```

グラフの青い線（位置）は、はじめは過渡の揺れが重なって不規則ですが、数秒たつと一定の振幅の規則的な揺れになります。破線は力を $k$ で割って mm にしたもので、位置と同じ角振動数 $\omega=8\ \mathrm{rad/s}$ で振れています（破線の振幅は 20 mm）。

はじめの揺れが複雑なのは、運動方程式の解が「**自分の振動**」と「**外から揺らされた振動**」の和になっているからです。右辺を 0 とした式（第4回「だんだん弱まる振動（減衰振動）」の式）の解は、減衰の $e^{-\gamma t}$ で必ず消えます。この消えていく部分を**過渡**といいます。消えたあとに残る、力の角振動数 $\omega$ で揺れ続ける解を**定常解**（定常状態）といいます。次の節で、まず定常解を式で求めます。そのあと、`solve_ivp` の解と定常解の差（これが過渡です）をとって、過渡が $e^{-\gamma t}$ ほどの速さで消えていくことを確かめます。

## 定常解を複素数で求める

力を複素数で $F_0e^{i\omega t}$ と書きます（第2回「単振動を式で解く（数学：三角関数と複素数で表す）」と同じ $e^{+i\omega t}$ の書き方です）。実際の力は、その実部 $F_0\cos\omega t$ です。運動方程式の係数 $m$、$b$、$k$ はすべて実数なので、複素数の方程式

$$
\ddot z+2\gamma\dot z+\omega_0^2z=\frac{F_0}{m}e^{i\omega t}
$$

の解 $z$ の実部 $x=\mathrm{Re}\,[z]$ が、元の方程式の解になります。力と同じ角振動数で揺れる解を $z=Xe^{i\omega t}$（$X$ は複素振幅）と置きます。第2回「単振動を式で解く（数学：三角関数と複素数で表す）」で見たように、微分は $i\omega$ をかけるだけなので、$\dot z=i\omega Xe^{i\omega t}$、$\ddot z=-\omega^2Xe^{i\omega t}$ です。代入して $e^{i\omega t}$ で割ると、微分方程式が $X$ についての 1 次方程式になります。

$$
\bigl(-\omega^2+2i\gamma\omega+\omega_0^2\bigr)X=\frac{F_0}{m}\quad\Longrightarrow\quad X=\frac{F_0/m}{\omega_0^2-\omega^2+2i\gamma\omega}
$$

複素数の大きさ（絶対値）が振幅、偏角が位相です。分母の大きさ $\sqrt{(\omega_0^2-\omega^2)^2+(2\gamma\omega)^2}$ を使って、

$$
|X|=\frac{F_0/m}{\sqrt{(\omega_0^2-\omega^2)^2+(2\gamma\omega)^2}}
$$

分母 $\omega_0^2-\omega^2+2i\gamma\omega$ の偏角を $\delta$（$0\le\delta\le\pi$）とすると、$X=|X|e^{-i\delta}$ なので、

$$
x(t)=\mathrm{Re}\,[Xe^{i\omega t}]=|X|\cos(\omega t-\delta),\qquad \tan\delta=\frac{2\gamma\omega}{\omega_0^2-\omega^2}
$$

です。力 $F_0\cos\omega t$ に比べて、位置は $\delta/\omega$ [s] だけ遅れて動きます。$\delta$ を**位相の遅れ**といい、$\delta$ は分母の虚部 $2\gamma\omega$ が正なので 0 から $\pi$ の間にあります。$\omega<\omega_0$ のとき分母の実部が正で $\delta<\pi/2$、$\omega>\omega_0$ のとき実部が負で $\delta>\pi/2$、$\omega=\omega_0$ のとき実部がちょうど 0 で $\delta=\pi/2$（90°）です。

この定常解は、はじめの状態（初期位置と初期速度）によりません。初期条件に合わせる部分は、消えていく過渡のほうが引き受けます。

SymPy で、この解が運動方程式を満たすことを確かめましょう。

```python
t_s = sp.symbols("t", real=True)
w_s, g_s, w0_s, F_s, m_s = sp.symbols("omega gamma omega0 F0 m", positive=True)
X_s = (F_s / m_s) / (w0_s**2 - w_s**2 + 2 * sp.I * g_s * w_s)        # 複素振幅
z_s = X_s * sp.exp(sp.I * w_s * t_s)                                   # 複素数の解

# z'' + 2γ z' + ω0² z - (F0/m) e^{iωt} が 0 になるか
residual = sp.diff(z_s, t_s, 2) + 2 * g_s * sp.diff(z_s, t_s) + w0_s**2 * z_s - F_s / m_s * sp.exp(sp.I * w_s * t_s)
print("運動方程式に入れた残り =", sp.simplify(residual))
```

0 になりました。次に、数値で解いた `solve_ivp` の結果と比べます。まず、解と定常解の差（過渡）が消えていくようすを見ます。次に、十分たったあとの振幅と位相の遅れを、公式と比べます。

```python
def X_complex(omega, gamma):
    """複素振幅 X [m]。omega は配列でもよい。"""
    return (F0 / m_val) / (omega0**2 - omega**2 + 2j * gamma * omega)

def delay(omega, gamma):
    """力に対する位置の位相の遅れ δ [rad]（0 から π）。"""
    return np.angle(omega0**2 - omega**2 + 2j * gamma * omega)

steady = np.real(X_complex(omega, gamma) * np.exp(1j * omega * t))   # 定常解 [m]
diff = x - steady

print("1 秒ごとの区間での、解と定常解の差の最大値（過渡の大きさ）")
for t_start in range(0, 12, 2):
    mask = (t >= t_start) & (t <= t_start + 1)
    print(f"  t = {t_start:2d}〜{t_start + 1:2d} s：{np.max(np.abs(diff[mask])) * 1000:9.4f} mm（e^(-γt) = {np.exp(-gamma * t_start):.4f}）")

# 十分たった 10〜12 s の解に a cos(ωt) + c sin(ωt) を最小二乗法であてはめて、振幅と位相の遅れを求める
# （最小二乗法：ずれの 2 乗の合計がいちばん小さくなるように a と c を選ぶ方法。np.linalg.lstsq がその計算をする）
late = t >= 10
A_mat = np.column_stack([np.cos(omega * t[late]), np.sin(omega * t[late])])
(a_c, c_s), *_ = np.linalg.lstsq(A_mat, x[late], rcond=None)
print(f"\n数値：振幅 {np.hypot(a_c, c_s) * 1000:.3f} mm、遅れ δ = {np.degrees(np.arctan2(c_s, a_c)):.2f}°")
print(f"公式：振幅 {abs(X_complex(omega, gamma)) * 1000:.3f} mm、遅れ δ = {np.degrees(delay(omega, gamma)):.2f}°")

fig, ax = plt.subplots(figsize=(8, 3.5))
ax.semilogy(t[1:], np.abs(diff[1:]) * 1000, label="解と定常解の差の大きさ")
ax.semilogy(t, 50 * np.exp(-gamma * t), "k:", label="$e^{-\\gamma t}$ に比例する線")
ax.set_xlabel("時間 t [s]")
ax.set_ylabel("差の大きさ [mm]（縦軸は対数）")
ax.legend()
ax.grid(True)
plt.show()
```

差は、波打ちながらも、$e^{-\gamma t}$（点線）に沿って小さくなり、2 秒たつごとにおよそ 1/7（$e^{-2}\approx1/7.4$）前後になります（4〜5 秒では、定常の振幅 50 mm の 2 % 以下です）。10 秒たったあとでは、数値で求めた振幅と位相の遅れは、表示した桁まで公式と一致しています。振幅は 20 mm の約 2.5 倍の 50.8 mm、位置は力より約 24°（周期の約 1/15）遅れています。振動数が固有振動数に近いので、力の「静かに押す」場合の約 2.5 倍まで揺れが大きくなっています。

過渡が消えるのに $1/\gamma$ の数倍の時間がかかります。減衰が弱い（$\gamma$ が小さい）ほど、定常状態に落ち着くまでに長くかかります。この点はあとの節でもう一度出てきます。

### やってみよう

`solve_ivp` で解いたセルの `b, omega = 1.0, 8.0` の 8.0 を 12.0 に変えて動かし、続けて、すぐ上の公式と比べるセルも動かし直しましょう。グラフと、出てくる振幅・遅れの数値は、8.0 のときとどう違いますか。位置は力より約何度遅れますか（ヒント：$\omega>\omega_0$ なので 90° より大きい遅れになります）。

## 振幅と位相の遅れ：揺らす振動数と減衰の強さで変わる

$|X|$ と $\delta$ を、$\omega$ を横軸にしてグラフにします。減衰の強さは、$b=0.5$、1、2、4、8 kg/s（$\gamma=0.5$、1、2、4、8 $\mathrm{1/s}$、$Q=10$、5、2.5、1.25、0.625）の 5 つを重ねます。

```python
omega_arr = np.linspace(0.01, 20, 2000)      # 揺らす角振動数 [rad/s]
b_list = [0.5, 1.0, 2.0, 4.0, 8.0]           # 抵抗係数 [kg/s]

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for b_ in b_list:
    g_ = b_ / (2 * m_val)
    axes[0].plot(omega_arr, np.abs(X_complex(omega_arr, g_)) * 1000, label=f"b = {b_} kg/s（Q = {omega0 / (2 * g_):.2f}）")
    axes[1].plot(omega_arr, np.degrees(delay(omega_arr, g_)), label=f"b = {b_} kg/s")
axes[0].axvline(omega0, color="gray", ls=":")
axes[0].set_xlabel("揺らす角振動数 ω [rad/s]")
axes[0].set_ylabel("振幅 |X| [mm]")
axes[0].legend(loc="upper left", fontsize=7)
axes[0].grid(True)
axes[1].axvline(omega0, color="gray", ls=":")
axes[1].set_yticks([0, 45, 90, 135, 180])
axes[1].set_xlabel("揺らす角振動数 ω [rad/s]")
axes[1].set_ylabel("位置の位相の遅れ δ [°]")
axes[1].grid(True)
plt.show()
```

左の振幅のグラフ（点線は $\omega_0=10$）は、次のように読めます。

- $\omega$ が 0 に近いとき：どの $b$ でも振幅は $F_0/k=20\ \mathrm{mm}$（式で $\omega\to0$ とすると $|X|=F_0/(m\omega_0^2)=F_0/k$）。力がゆっくり変わるので、おもりはそのつどつりあいの位置についていきます
- $\omega$ が $\omega_0$ に近いとき：振幅が 20 mm よりずっと大きくなり、山（ピーク）ができる。減衰が弱い（$b$ が小さい）ほど山は高く、鋭い
- $\omega$ が $\omega_0$ よりずっと大きいとき：振幅は小さくなって 0 に近づく（$|X|\approx F_0/(m\omega^2)$）。力の向きが速く入れ替わるので、おもりが動く間もなく力が逆向きになるからです
- 抵抗が大きい $b=8$ では、山ができず、$\omega$ とともに単調に小さくなる

右の位相の遅れのグラフは、どの $b$ でも次のようになっています。

- $\omega\ll\omega_0$：遅れは 0°。力と同じ向きに動く
- $\omega=\omega_0$：遅れはちょうど 90°。減衰の強さによらない
- $\omega\gg\omega_0$：遅れは 180°に近づく。力と逆向きに動く

減衰が弱いほど、90° 付近への切り替わりが急になります。共振の前後で、位置が力と同じ向きから逆向きへと入れ替わる、ということです。

共振のとき遅れが 90° になるのは、**位置が力より 1/4 周期遅れる**、ということです。位置が 1/4 周期遅れると、速度は位置より 1/4 周期進むので、速度は力とちょうど同じタイミングで動きます（力が正のとき、速度も正）。力がいつも動く向きに押していることになり、力が一番効率よく仕事をします。このことは、あとで仕事率として確かめます。

## 共振のピークの位置・高さ・幅

### ピークの位置

振幅 $|X|$ が最大になるのは、分母の中身 $D=(\omega_0^2-\omega^2)^2+4\gamma^2\omega^2$ が最小になるときです。$u=\omega^2$ と置くと、

$$
D=u^2-2(\omega_0^2-2\gamma^2)u+\omega_0^4=\bigl(u-(\omega_0^2-2\gamma^2)\bigr)^2+\text{（$u$ によらない部分）}
$$

と、$u$ の 2 次式を平方完成した形になります。したがって $D$ が最小になる（振幅が最大になる）のは $u=\omega_0^2-2\gamma^2$ のとき、つまり

$$
\omega_{\text{ピーク}}=\sqrt{\omega_0^2-2\gamma^2}\qquad(\gamma<\omega_0/\sqrt2\ \text{のときだけ})
$$

です。$\gamma\ge\omega_0/\sqrt2$ では $\omega^2=\omega_0^2-2\gamma^2$ が 0 以下になり、山はなく、$\omega=0$ の 20 mm が最大です（上のグラフの $b=8$、$\gamma=8>7.07$ がこれです）。山の高さは、このときの $D=4\gamma^2(\omega_0^2-\gamma^2)$ から、

$$
|X|_{\max}=\frac{F_0/m}{2\gamma\sqrt{\omega_0^2-\gamma^2}}
$$

です。注意したいのは、**振幅が最大になる角振動数は、固有角振動数 $\omega_0$ ぴったりではなく、少し低い**ことです。ピークが $\omega_0$ にぴったりくるのは、速度の振幅 $\omega|X|=\dfrac{F_0/m}{\sqrt{(\omega_0^2-\omega^2)^2/\omega^2+4\gamma^2}}$（分母の第 1 項が $\omega=\omega_0$ で 0 になる）や、あとで見る仕事率です。$\omega_{\text{ピーク}}$ と $\omega_0$ の差は、$Q$ が大きいと小さく、$\omega_0$ に対する割合がおよそ $\gamma^2/\omega_0^2=1/(4Q^2)$ です。数値で確かめましょう。

```python
print("  b [kg/s]  Q     γ [1/s]  数値のピーク位置  公式 √(ω0²-2γ²)  ピークの高さ（数値）  公式の高さ")
for b_ in b_list:
    g_ = b_ / (2 * m_val)
    amp = np.abs(X_complex(omega_arr, g_))
    w_peak_num = omega_arr[amp.argmax()]
    if g_ < omega0 / np.sqrt(2):
        w_peak = np.sqrt(omega0**2 - 2 * g_**2)
        h_formula = F0 / m_val / (2 * g_ * np.sqrt(omega0**2 - g_**2))
        print(f"  {b_:5.1f}  {omega0 / (2 * g_):5.2f}  {g_:6.2f}  {w_peak_num:14.3f}  {w_peak:14.3f}  {amp.max() * 1000:15.2f} mm  {h_formula * 1000:8.2f} mm")
    else:
        print(f"  {b_:5.1f}  {omega0 / (2 * g_):5.2f}  {g_:6.2f}  {w_peak_num:14.3f}  （山なし）  {amp.max() * 1000:15.2f} mm")
```

数値のピーク位置と公式が、グラフの $\omega$ の刻み（約 0.01 rad/s）の範囲で合っています。たとえば $Q=5$（$b=1$）ではピークは 9.90 rad/s で、$\omega_0$ より 1 % ほど低いだけです。高さは約 100 mm で、20 mm の 5 倍（$Q$ 倍）になっています。実は、$\omega=\omega_0$ のときの振幅は、きれいな関係

$$
|X|(\omega_0)=\frac{F_0/m}{2\gamma\omega_0}=\frac{F_0}{k}\cdot\frac{\omega_0}{2\gamma}=\frac{F_0}{k}\,Q
$$

で、「ゆっくり押したときの位置の $Q$ 倍」になります。第4回「だんだん弱まる振動（減衰振動）」で「$Q$ が大きいほど長く揺れ続ける」と見た Q が、ここでは「共振で何倍に揺れが大きくなるか」を表しています。$Q$ が小さい $b=2$（$Q=2.5$）や $b=4$（$Q=1.25$）では、山は低く、位置も $\omega_0$ から離れます。

### ピークの幅と Q

山の幅を、きちんと決めましょう。後で出てくる仕事率が最大の半分になる 2 つの角振動数のあいだの幅を、**半値幅** $\Delta\omega$ とします。仕事率は後の節で求めますが、結果だけ先に言うと、定常状態で力が 1 周期の間にする平均の仕事率は

$$
\bar P=\frac{F_0^2}{m}\cdot\frac{\gamma\omega^2}{(\omega_0^2-\omega^2)^2+4\gamma^2\omega^2}
$$

です。最大は $\omega=\omega_0$ で $F_0^2/(4m\gamma)$ です。半分になるのは、分母が 2 倍の $8\gamma^2\omega^2$ になるとき、つまり $(\omega_0^2-\omega^2)^2=4\gamma^2\omega^2$、$\omega_0^2-\omega^2=\pm2\gamma\omega$ のときです。これは $\omega$ の 2 次方程式で、正の解は $\omega=\sqrt{\omega_0^2+\gamma^2}\pm\gamma$ の 2 つです。その差は、きっちり

$$
\Delta\omega=2\gamma
$$

です。したがって、$Q=\dfrac{\omega_0}{2\gamma}=\dfrac{\omega_0}{\Delta\omega}$ です。**山の幅が $\omega_0$ に対して狭いほど、$Q$ が大きい**ということです。第4回「だんだん弱まる振動（減衰振動）」で予告した「共振の鋭さで定める書き方」が、これです。仕事率で幅を測れば、この関係は $Q$ が小さくてもきっちり成り立ちます。数値で確かめましょう。

```python
omega_fine = np.linspace(0.01, 30, 300001)
print("  b [kg/s]  Q = ω0/(2γ)  仕事率の半値幅 [rad/s]  2γ [1/s]")
for b_ in [0.1, 0.5, 1.0, 2.0, 4.0]:
    g_ = b_ / (2 * m_val)
    amp = np.abs(X_complex(omega_fine, g_))
    power = 0.5 * b_ * omega_fine**2 * amp**2        # 平均の仕事率（減衰で失う分）[W]
    half_p = omega_fine[power >= power.max() / 2]
    print(f"  {b_:5.2f}  {omega0 / (2 * g_):10.2f}  {half_p[-1] - half_p[0]:18.3f}  {2 * g_:9.2f}")
```

仕事率の半値幅は、どの $b$ でも $2\gamma$ に一致します（$b=4$ のように $Q$ が小さくても）。一方、振幅 $|X|$ の山で「ピークの $1/\sqrt2$ になる幅」を測ると、$Q$ が大きいときはほぼ $2\gamma$ ですが、$Q$ が小さいとずれます（$b=4$ では $\omega=0$ の振幅 20 mm がすでにピーク 27 mm の $1/\sqrt2$ より大きく、山の左側の端が決まりません）。$Q$ の定め方には、ほかにも「1 周期で失うエネルギーの割合」や「振幅の山の幅」を使うものがあり、$Q$ が小さいと値が違うので、ほかの本と比べるときはどの定め方かを確かめましょう（第4回「だんだん弱まる振動（減衰振動）」と同じ注意です）。

### やってみよう

上のセルの `[0.1, 0.5, 1.0, 2.0, 4.0]` に 0.02 を足して、$Q=250$ の場合を見ましょう。半値幅は何 rad/s ですか。幅が $\omega_0=10$ の何 % になっていますか（$1/Q$ に等しいはずです）。

## 力がする仕事率と、減衰で失う仕事率

定常状態では、おもりの揺れの大きさは一定です。そのあいだ、力は仕事をし続けますが、そのエネルギーはどこへ行くのでしょうか。第4回「だんだん弱まる振動（減衰振動）」では、力学的エネルギー $E=\tfrac12m\dot x^2+\tfrac12kx^2$ の変化が $dE/dt=-b\dot x^2$ でした。外からの力 $F=F_0\cos\omega t$ がある場合は、運動方程式に $\dot x$ をかけて同じ計算をすると、

$$
\frac{dE}{dt}=F\dot x-b\dot x^2
$$

となります。右辺の第 1 項 $F\dot x$ [W] は、力がおもりにする**仕事率**（1 秒あたりの仕事）、第 2 項は、減衰で失う仕事率です。定常状態では、$E$ は 1 周期ごとに元の値に戻るので、**1 周期で平均すると $dE/dt$ は 0 で、力がする仕事率の平均と、減衰で失う仕事率の平均が等しい**はずです。

$x=|X|\cos(\omega t-\delta)$ から、$\dot x=-\omega|X|\sin(\omega t-\delta)$ です。減衰で失う仕事率の平均は、$\sin^2$ の 1 周期の平均が 1/2 なので、

$$
\overline{b\dot x^2}=\tfrac12b\omega^2|X|^2=\frac{F_0^2}{m}\cdot\frac{\gamma\omega^2}{(\omega_0^2-\omega^2)^2+4\gamma^2\omega^2}
$$

です（$b=2m\gamma$ と $|X|^2$ の式を使いました。上の半値幅の式は、これです）。分子と分母を $\omega^2$ で割ると $\dfrac{F_0^2}{m}\cdot\dfrac{\gamma}{(\omega_0^2-\omega^2)^2/\omega^2+4\gamma^2}$ となり、分母は $\omega=\omega_0$ のとき最小（$4\gamma^2$）です。したがって、仕事率が最大になるのは、振幅が最大になる $\sqrt{\omega_0^2-2\gamma^2}$ ではなく、ちょうど $\omega=\omega_0$ です。

力のする仕事率の平均は、$\overline{F\dot x}=\overline{F_0\cos\omega t\,\bigl(-\omega|X|\sin(\omega t-\delta)\bigr)}=\tfrac12F_0\omega|X|\sin\delta$ です。$\delta=\pi/2$（共振）のとき最大で、速度が力と同じタイミングで動く、という上の話に合います。数値で確かめましょう（$b=1$、$\omega=8$ で、過渡が消えたあとの整数周期分で平均します）。

```python
b, omega = 1.0, 8.0
gamma = b / (2 * m_val)
t, x, v = solve_driven(b, omega, 20.0)

n_periods = 12
period = 2 * np.pi / omega
mask = t >= 20.0 - n_periods * period - 1e-9             # 最後の 12 周期分（整数周期）
P_force = F0 * np.cos(omega * t) * v                     # 力がする仕事率 [W]
P_loss = b * v**2                                        # 減衰で失う仕事率 [W]
span = t[mask][-1] - t[mask][0]
print(f"力がする仕事率の平均   = {np.trapezoid(P_force[mask], t[mask]) / span:.6f} W")
print(f"減衰で失う仕事率の平均 = {np.trapezoid(P_loss[mask], t[mask]) / span:.6f} W")
X_abs = abs(X_complex(omega, gamma))
print(f"公式 ½ b ω² |X|²       = {0.5 * b * omega**2 * X_abs**2:.6f} W")
print(f"公式 ½ F0 ω |X| sinδ   = {0.5 * F0 * omega * X_abs * np.sin(delay(omega, gamma)):.6f} W")

# 共振（ω = ω0）での最大値と比べる
print(f"\nω = ω0 のとき：平均の仕事率 = F0²/(4mγ) = {F0**2 / (4 * m_val * gamma):.6f} W")
```

数値で求めた 2 つの平均と 2 つの公式が、4 桁ほど一致しました。力がする仕事と、減衰で失う仕事は、つりあっています。$\omega=8$ では平均 0.082 W、共振の $\omega=10$ なら 0.500 W で、共振では約 6 倍の仕事率で力がエネルギーを送り込み、それを減衰が熱にしています。**共振では力が効率よくエネルギーを送り込むので、減衰で失う仕事率（振幅の 2 乗に比例）がそれとつりあうところまで、小さな力でも揺れが大きくなる**、と言えます。

ここまでで、力が送るエネルギーと減衰が失うエネルギーがつりあったときに、揺れが定常状態になる、ということが分かりました。つりあう前（過渡）には、力がする仕事のほうが多くて揺れが大きくなっていきます。

## 減衰が無いと、共振で揺れは増え続ける

減衰が無い（$b=0$、$\gamma=0$）とき、定常解の振幅の式は $\omega=\omega_0$ で分母が 0 になり、振幅が無限大になってしまいます。実際に何が起こるのかを、`solve_ivp` で見ましょう。$\omega=\omega_0$ で力を加え始めたとき、数学的に正確な解が

$$
x(t)=\frac{F_0}{2m\omega_0}\,t\sin\omega_0t
$$

であることが、代入して確かめられます（$\ddot x+\omega_0^2x=(F_0/m)\cos\omega_0t$ に代入すると、$\ddot x=\frac{F_0}{2m\omega_0}(2\omega_0\cos\omega_0t-\omega_0^2t\sin\omega_0t)$ から、右辺と一致します）。振幅 $\dfrac{F_0}{2m\omega_0}t$ は、**時間に比例して増え続けます**。時間がたつと速度が力とほぼ同じタイミングで動くようになり、力がほぼいつも動く向きに押すので、エネルギーが入る一方だからです。減衰が少しでもあれば、揺れが大きくなるにつれて、減衰で失う仕事率（$b\dot x^2$ の平均は振幅の 2 乗に比例）が増えていき、力がする仕事率とつりあったところで定常状態に落ち着きます。

```python
w0_val = omega0
t_end = 30.0
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharex=True)

t, x, v = solve_driven(0.0, w0_val, t_end)
exact = F0 / (2 * m_val * w0_val) * t * np.sin(w0_val * t)
print(f"b = 0：数値と公式 (F0/2mω0) t sin ω0 t の差の最大値 = {np.max(np.abs(x - exact)):.1e} m、{t_end:.0f} s での振幅 = {F0 / (2 * m_val * w0_val) * t_end:.2f} m")
axes[0].plot(t, x, lw=0.6)
axes[0].plot(t, F0 / (2 * m_val * w0_val) * t, "k:", lw=1)
axes[0].plot(t, -F0 / (2 * m_val * w0_val) * t, "k:", lw=1)
axes[0].set_title("b = 0（減衰なし）")

for ax, b_ in zip(axes[1:], [0.2, 1.0]):
    g_ = b_ / (2 * m_val)
    t, x, v = solve_driven(b_, w0_val, t_end)
    steady_amp = F0 / (b_ * w0_val)          # 共振での定常の振幅 F0/(b ω0) [m]
    ax.plot(t, x, lw=0.6)
    ax.axhline(steady_amp, color="r", ls="--", lw=1)
    ax.axhline(-steady_amp, color="r", ls="--", lw=1)
    ax.plot(t, F0 / (2 * m_val * w0_val) * t, "k:", lw=1)
    ax.set_title(f"b = {b_} kg/s（定常の振幅 {steady_amp:.2f} m）")
    print(f"b = {b_}：{t_end:.0f} s 間の最後の 1 秒の振幅 = {np.max(np.abs(x[t > t_end - 1])):.4f} m、定常の公式 = {steady_amp:.4f} m")

for ax in axes:
    ax.set_xlabel("時間 t [s]")
    ax.set_ylim(-0.7, 0.7)
    ax.grid(True)
axes[0].set_ylabel("位置 x [m]")
plt.show()
```

左（$b=0$）は、振幅が点線（$\pm F_0t/(2m\omega_0)=\pm0.10\,t$ [m]）に沿って時間に比例して増え続けます（グラフの縦軸は ±0.7 m までで、30 秒後には 3 m になります）。真ん中（$b=0.2$）と右（$b=1.0$）は、はじめは減衰が無い場合と同じように増えますが、赤い破線（定常の振幅 $F_0/(b\omega_0)$）に近づいて落ち着きます。減衰が強いほど早く落ち着き、小さな振幅で止まります。減衰が弱いと、落ち着くまでに時間がかかります（$b=0.2$ は、30 秒でも赤い破線にあと少し届きません）。

現実のばねで「3 m」まで揺れ続けることはありません。ばねの力が $-kx$ に比例する範囲（振幅が小さい範囲）を超えると、このモデル自体が成り立たなくなり、壊れることもあります。減衰が弱い物が共振すると壊れやすい、というのは、このような理由です。

### やってみよう

$b=0.2$ のグラフで、時間を 30 秒から 60 秒に伸ばしてみましょう（`t_end = 60.0`）。最後の 1 秒の振幅が定常の公式にどこまで近づきますか。

## 刻みや時間の長さで、見え方が変わる

数値で共振を調べるときは、見え方が計算の設定で変わるところがあります。1 つは、上の $b=0.2$ のグラフで見たように、計算する時間が $1/\gamma$ の数倍より短いと、まだ定常状態になっていないことです（数値の誤りではなく、見ている時刻が早すぎるのです）。もう 1 つは、計算の方法そのものの精度です。$b=0.2$（$Q=25$）、$\omega=\omega_0=10$ で、定常の振幅は公式で $F_0/(b\omega_0)=0.5\ \mathrm{m}$ です。これを、第4回「だんだん弱まる振動（減衰振動）」で使った、いちばん単純なオイラー法（刻み $\Delta t$ ごとに「$x\leftarrow x+v\Delta t$、$v\leftarrow v+a\Delta t$」と進める方法）で 60 秒間解き、最後の 1 秒の振幅を `solve_ivp` と比べます。

```python
def amp_last_second(x_arr, t_arr):
    return np.max(np.abs(x_arr[t_arr > 59.0 - 1e-9]))

b, omega = 0.2, 10.0
t, x, v = solve_driven(b, omega, 60.0)
print(f"solve_ivp（60 秒間）：最後の 1 秒の振幅 = {amp_last_second(x, t):.4f} m（公式の定常値 0.5 m）")

def euler_driven(b, omega, dt, t_end=60.0):
    """オイラー法で解く。時刻 [s] と位置 [m] の配列を返す。"""
    n = int(round(t_end / dt))
    x_, v_ = 0.0, 0.0
    xs = np.empty(n + 1)
    xs[0] = x_
    for i in range(n):
        a_ = (F0 * np.cos(omega * i * dt) - k_val * x_ - b * v_) / m_val   # 加速度 [m/s^2]
        x_, v_ = x_ + v_ * dt, v_ + a_ * dt
        xs[i + 1] = x_
    return np.arange(n + 1) * dt, xs

print("\nオイラー法の刻み Δt を変える（60 秒間）")
for dt in [1e-2, 1e-3, 1e-4]:
    t_e, x_e = euler_driven(b, omega, dt)
    print(f"  Δt = {dt:.0e}：最後の 1 秒の振幅 = {amp_last_second(x_e, t_e):.4g} m")
```

`solve_ivp` は 0.5000 m で公式と合います。オイラー法は、刻みに強く左右されます。$\Delta t=10^{-4}$ s では 0.513 m（約 2.6 % 大きい）、$\Delta t=10^{-3}$ s では 0.667 m と、実際より 1/3 大きい値が出ます。$\Delta t=10^{-2}$ s では、振幅が 2 千万 m を超える、という途方もない値になります。これは、オイラー法が振動の計算で、1 ステップごとにエネルギーを少しずつ余分に増やしてしまうからです。減衰が無ければ、1 ステップで振幅がおよそ $\sqrt{1+\omega_0^2\Delta t^2}$ 倍に増えます。$\sqrt{1+\omega_0^2\Delta t^2}\approx1+\omega_0^2\Delta t^2/2$ なので、1 秒（$1/\Delta t$ ステップ）ではおよそ $e^{\omega_0^2\Delta t/2}$ 倍で、減衰の $e^{-\gamma t}$ と打ち消し合います。つまり、減衰が $\gamma$ から、ほぼ $\gamma-\omega_0^2\Delta t/2$ に、見かけ上小さくなったことと同じです（$\gamma=0.2$ に対し、$\Delta t=10^{-3}$ では $\gamma_{\text{見かけ}}=0.2-0.05=0.15$。定常の振幅は $\gamma$ に反比例するので、$0.5\times0.2/0.15=0.667$ m で、計算の値と合います。$\Delta t=10^{-2}$ では $0.2-0.5<0$ で、見かけ上マイナスの減衰になり、解が発散します）。**共振のように、振幅が増えていく現象では、計算のエラーが本物の現象（共振で増える）に見えてしまうことがある**ので、刻みを小さくして、答えが変わらないことを必ず確かめる、という習慣が大切です。

### やってみよう

オイラー法で $\Delta t=2\times10^{-3}$ s にしたとき、最後の 1 秒の振幅は、上の見かけの減衰の式（$\gamma-\omega_0^2\Delta t/2$）の予想と合いますか。予想値を先に計算してから、`euler_driven` で確かめましょう。

## 実例

### ブランコをこぐ

ブランコの揺れの周期は、鎖の長さでほぼ決まる固有の値です（第3回「振り子：小さく振れるときと大きく振れるとき」）。背中を押してもらう場合は、固有振動数に近い振動数で押すことになります。タイミングがずれて、力が速度と逆向きの区間があると、仕事が打ち消し合って揺れが大きくなりません。上で見たように、位置が力より 1/4 周期遅れる（速度が力と同じタイミングで動く）ときが、いちばん効率よく揺れが大きくなります。一方、自分でこぐときの仕組みは、もう少し込み入っています。立ってこぐときは、しゃがんだり立ち上がったりして重心を上げ下げし、振り子の長さを周期的に変える効果（**パラメータ励振**といいます）が大きいと説明されます。座ってこぐときは、体を反らしたり倒したりする動きが、周期的な力に近い働きをすると説明されることが多いです。どちらも、この回の「外から決まった周期の力を加える」単純なモデルとそのまま同じではありません。

### 洗濯機の脱水の始めの揺れ

脱水では、洗濯物の偏りで、回る胴が少しだけ偏った重さを持ちます。この偏りが回ると、回転の振動数と同じ振動数の周期的な力が、胴を入れた槽を揺らします（回転が速いほど力が大きくなり、力は回転の角振動数の 2 乗に比例します）。多くの機種では、この槽が、ばねとダンパーで外枠に吊るされたり支えられたりしていて、槽の揺れには固有振動数があります。脱水の始めは回転が 0 から上がっていくので、どこかで回転の振動数が槽の固有振動数を通り過ぎます。そこで共振して、大きく揺れます。

次の値で、簡単なモデルで計算します（すべて、わかりやすくするために作った値で、実際の洗濯機の値ではありません）。揺れる部分（胴と槽）の質量 $M=40\ \mathrm{kg}$、固有振動数 2.5 Hz（150 回転/分）、減衰比 $\zeta=\gamma/\omega_0=0.1$、偏りは「質量 0.2 kg が半径 0.2 m のところにある」としたもの（偏りの力は $0.2\times0.2\times\omega^2$ [N]）です。回転の振動数を 30 秒かけて 0 から 15 Hz（900 回転/分）まで、一定の割合で上げます。

```python
M = 40.0                       # 揺れる部分（胴と槽）の質量 [kg]（作った値）
unbalance = 0.2 * 0.2          # 偏りの質量×半径 [kg·m]（作った値）
f_nat = 2.5                    # 槽の固有振動数 [Hz]（作った値）
zeta = 0.1                     # 減衰比 γ/ω0（作った値）
w_nat = 2 * np.pi * f_nat
gam = zeta * w_nat
k_w = M * w_nat**2             # ばね定数 [N/m]
b_w = 2 * M * gam              # 抵抗係数 [kg/s]

T_ramp = 30.0                  # 回転を上げる時間 [s]
w_max = 2 * np.pi * 15.0       # 最後の回転の角振動数 [rad/s]

def rhs_washer(t, y):
    # y = [位置 x, 速度 v, 回転の位相 φ]。回転の角振動数 w(t) は 0 から一定の割合で上げる
    x_, v_, phi = y
    w = w_max * t / T_ramp
    force = unbalance * w**2 * np.cos(phi)       # 偏りが回ることによる周期的な力 [N]
    return [v_, (force - k_w * x_ - b_w * v_) / M, w]

t_w = np.linspace(0, T_ramp, 30001)
sol_w = solve_ivp(rhs_washer, [0, T_ramp], [0.0, 0.0, 0.0], t_eval=t_w, rtol=1e-8, atol=1e-10)
f_rot = 15.0 * t_w / T_ramp                       # そのときの回転の振動数 [Hz]

# 定常の公式（回転の振動数を固定したときの振幅）と比べる
w_arr = np.linspace(0.1, w_max, 5000)
amp_steady = unbalance / M * w_arr**2 / np.sqrt((w_nat**2 - w_arr**2)**2 + (2 * gam * w_arr)**2)

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(f_rot, sol_w.y[0] * 1000, lw=0.6, label="回転を上げながら解いた位置 x")
ax.plot(w_arr / (2 * np.pi), amp_steady * 1000, "r--", label="回転の振動数を固定したときの振幅")
ax.set_xlabel("回転の振動数 [Hz]")
ax.set_ylabel("槽の位置 x [mm]")
ax.legend(loc="upper right")
ax.grid(True)
plt.show()

i_max = np.argmax(np.abs(sol_w.y[0]))
print(f"解いた結果：最大の振れ = {abs(sol_w.y[0][i_max]) * 1000:.1f} mm（回転 {f_rot[i_max]:.2f} Hz のとき）")
print(f"回転の振動数を固定した公式：最大 {amp_steady.max() * 1000:.1f} mm（{w_arr[amp_steady.argmax()] / (2 * np.pi):.2f} Hz のとき）")
print(f"回転が速いとき（15 Hz）の振れ = {np.max(np.abs(sol_w.y[0][f_rot > 14.5])) * 1000:.2f} mm、公式の極限 偏り/M = {unbalance / M * 1000:.2f} mm")
```

2.5〜3 Hz あたりで一度だけ大きく揺れ（約 5 mm）、回転がさらに上がると、揺れは 1 mm ほどに小さくなります。実際の脱水の「始めだけガタガタして、そのあと静かになる」と同じ様子です。回転を上げながら解いた結果（青）は、回転の振動数を固定したときの振幅（赤い破線）よりやや低く、ピークが少し高い振動数のほうへずれます。槽が揺れを溜めるのにかかる時間（$1/\gamma$）のあいだにも回転の振動数がどんどん上がるので、定常に届く前に共振のところを通り過ぎるからです。回転が速いとき、振れは「偏り（質量×半径）÷ 揺れる部分の質量」の値 1 mm に近づきます（揺れる部分全体の重心がほぼ動かず、偏った重さが回る分だけ、槽が逆向きに動く、というイメージです）。

### 建物と地震の揺れ

建物にも固有振動数があります。大まかな目安として、建物の固有周期は高さ（階数）にほぼ比例し、「階数 × 0.1 秒」ほど（10 階建てで約 1 秒）とよく言われます（ごく大まかな概数で、構造や建物によってかなり違い、鉄筋コンクリートの建物ではこれより短めです）。一方、地震の揺れには、いろいろな周期の成分が含まれています。固有周期に近い周期の揺れが入ると共振して、建物の揺れが地面の揺れより大きくなります。地面が動くとき、地面に対する建物の位置は、この回の運動方程式と同じ形の式に従います（地面の加速度に質量をかけたものが、力の役目をします）。建物の減衰比 $\zeta=\gamma/\omega_0$ は、0.02〜0.05 ほどがよく使われる目安です（これも概数です）。地面が固有周期どおりの周期で揺れ続けたとすると、共振での建物の揺れ（地面に対する）は、地面の揺れの $Q=1/(2\zeta)$ 倍、つまり 10〜25 倍になる計算です。ただし、定常に届くには $1/\gamma$ の数倍の時間が要り、実際の地震の揺れは続く時間が限られ、いろいろな周期が混ざるので、ふつうはここまでは大きくなりません。建物ごとに、固有周期を、起こりそうな地震の揺れから外す設計や、ダンパー（第4回「だんだん弱まる振動（減衰振動）」のような抵抗）で減衰を増やす設計が使われます。

### ラジオの同調

ラジオのチューナーは、コイルとコンデンサーをつないだ電気の回路（LC 回路）の共振を使います。コイルの電流が速度、コンデンサーにたまった電気の量 $q$ が位置のように働き、電源 $V_0\cos\omega t$ で揺らしたときの式は、

$$
L\ddot q+R\dot q+\frac{q}{C}=V_0\cos\omega t
$$

と、質量 $m\to L$ [H]、抵抗係数 $b\to R$ [Ω]、ばね定数 $k\to1/C$ [1/F] に置き換えた、この回の運動方程式と同じ形になります。したがって、$\omega_0=1/\sqrt{LC}$、$\gamma=R/(2L)$、$Q=\omega_0L/R$ で、この回の式がそのまま使えます。つまみで $C$ を変えると $\omega_0$ が変わり、ある放送局の振動数に $\omega_0$ を合わせると、その放送局の信号に強く共振して大きな振幅になります。

例として、AM ラジオの 1000 kHz（1 MHz）付近を考えて、$L=200\ \mu\mathrm{H}$、$Q=100$ の回路（作った値です）で計算してみます。

```python
L = 200e-6                              # コイルの自己インダクタンス [H]（作った値）
f_0 = 1.0e6                             # 合わせたい放送局の振動数 [Hz]
Q_radio = 100.0                         # 回路の Q（作った値）
w_0 = 2 * np.pi * f_0
C = 1 / (L * w_0**2)                    # ω0 = 1/√(LC) を満たすコンデンサーの容量 [F]
R = w_0 * L / Q_radio                   # Q = ω0 L / R を満たす抵抗 [Ω]
print(f"C = {C * 1e12:.1f} pF、R = {R:.2f} Ω、半値幅 f_0/Q = {f_0 / Q_radio / 1e3:.1f} kHz")

def response(f):
    """共振での振幅を 1 とした、振動数 f [Hz] の信号に対する電気量 q の振幅の比。"""
    w = 2 * np.pi * f
    amp = lambda w_: 1 / np.sqrt((w_0**2 - w_**2)**2 + (R / L * w_)**2)
    return amp(w) / amp(w_0)

for df in [0, 3e3, 5e3, 9e3, 20e3, 100e3]:
    print(f"  合わせた局から {df / 1e3:5.0f} kHz ずれた信号の応答 = {response(f_0 + df):.3f}")
```

半値幅は $f_0/Q=10\ \mathrm{kHz}$ で、9 kHz 離れた隣の局の応答は 0.5 ほどあります。つまり、1 つの LC 回路だけでは隣の放送局を十分には取り除けません。実際のラジオは、共振回路やフィルターを何段も通すなどして、隣の局を除く力（選択性）を高めています。

### 補足：タコマナローズ橋

1940 年に落ちた米国のタコマナローズ橋は、「風が橋の固有振動数に合って共振した」という説明がよく知られています。しかし現在では、単純な共振ではなく、落ちる直前の大きなねじれの揺れは、風と橋のねじれがたがいに影響し合って振動が自分で成長していく、空気の力による**自励振動**（フラッターと呼ばれる現象）だったとされています。この回の「外から決まった周期で揺らす」モデルとは別の現象です。

## 例題

### 例題1

質量 $m=0.20\ \mathrm{kg}$、ばね定数 $k=80\ \mathrm{N/m}$、抵抗係数 $b=0.40\ \mathrm{kg/s}$ のおもりを、力 $0.50\cos\omega t$ [N] で揺らします。$\omega_0$、$\gamma$、$Q$ を求め、$\omega=15$、20、25 rad/s のそれぞれで、定常状態の振幅 $|X|$ [m] と、位置の力に対する位相の遅れ $\delta$ [°] を求めましょう。振幅が最大になる $\omega$ も、公式と数値の両方で調べましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。m x'' + b x' + k x = F0 cos(ωt) の定常解 X = (F0/m)/(ω0² - ω² + 2iγω) から、振幅と位相の遅れを Python で計算する手順を知りたいです。」

### 例題2

固有振動数 $f_0$ が 440 Hz の共鳴箱（例として作った値で、$Q=50$）に、周波数が少しずつ違う音を当てます。半値幅 $\Delta f$ [Hz] を求め、440 Hz から 5 Hz ずれた周波数の音（435 Hz と 445 Hz）に対する振幅（共振での振幅を 1 とした比）を、本文の `response` のように、公式で求めましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。Q = ω0/Δω の式と、共振での振幅を 1 としたときの比 2γω0/√((ω0² - ω²)² + (2γω)²) の使い方を知りたいです。」

### 例題3

質量 $m=2.0\ \mathrm{kg}$、ばね定数 $k=200\ \mathrm{N/m}$ のおもりを、固有角振動数ぴったり（$\omega=\omega_0$）の力 $F_0=2.0\ \mathrm{N}$ で揺らします。(a) 抵抗が無いとき、振幅が 0.10 m に達するのは何秒後ですか。(b) 抵抗係数 $b=2.0\ \mathrm{kg/s}$ のとき、定常の振幅は何 m ですか。また、`solve_ivp` で解いて、定常の振幅の 95 % に達するのが何秒後かを数値で求め、$\ln20/\gamma$ と比べましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。解いた x(t) の山の高さが、はじめて定常の振幅の 95 % を超える時刻を、NumPy で探す方法を知りたいです。」

### 例題4

$\omega_0=10\ \mathrm{rad/s}$ のおもりで、$\gamma=3$、$5$、$8\ \mathrm{1/s}$ の 3 つの場合に、振幅 $|X|$ が最大になる $\omega$ を、公式 $\sqrt{\omega_0^2-2\gamma^2}$ と数値（$\omega$ を細かく刻んで最大を探す）で求め、比べましょう。公式の使えない場合があれば、そのわけも考えましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。ω0² - 2γ² が負になるとき、振幅のグラフはどんな形で、最大はどこにありますか。」

## この回のポイント

- 周期的な力 $F_0\cos\omega t$ で揺らすと、はじめの過渡（自分の振動。$e^{-\gamma t}$ で消える）のあと、力と同じ $\omega$ で揺れる定常状態になる。複素数で $x=\mathrm{Re}\,[Xe^{i\omega t}]$、$X=\dfrac{F_0/m}{\omega_0^2-\omega^2+2i\gamma\omega}$ と置くと、振幅 $|X|$ と位相の遅れ $\delta$ が出る。遅れは低い振動数で 0、共振（$\omega=\omega_0$）で 90°、高い振動数で 180°（逆向き）
- 振幅が最大になるのは $\sqrt{\omega_0^2-2\gamma^2}$（$\gamma<\omega_0/\sqrt2$ のとき）で、$\omega_0$ より少し低い。平均の仕事率が最大になるのは、ちょうど $\omega_0$ で、半値幅は $2\gamma$、$Q=\omega_0/\Delta\omega$。$\omega=\omega_0$ の振幅は、ゆっくり押したときの $Q$ 倍。定常状態では、力がする仕事率と、減衰で失う仕事率の平均がつりあう
- 減衰が無いと共振で振幅は時間に比例して増え続け、減衰があれば $1/\gamma$ ほどの時間で定常に落ち着く。数値で解くときは、計算する時間を十分長くとり、刻みや許容誤差を変えて答えが変わらないかを確かめる（オイラー法は見かけの減衰を減らして、共振のような増加に見える偽の結果を出すことがある）

## 解答

### 例題1の解答

```python
m1, k1, b1, F1 = 0.20, 80.0, 0.40, 0.50
w0_1 = np.sqrt(k1 / m1)
g1 = b1 / (2 * m1)
print(f"ω0 = {w0_1:.1f} rad/s、γ = {g1:.1f} 1/s、Q = {w0_1 / (2 * g1):.1f}")

for w in [15.0, 20.0, 25.0]:
    den = w0_1**2 - w**2 + 2j * g1 * w
    X1 = (F1 / m1) / den
    print(f"ω = {w:4.1f} rad/s：|X| = {abs(X1) * 1000:6.2f} mm、遅れ δ = {np.degrees(np.angle(den)):6.2f}°")

w_arr1 = np.linspace(0.1, 40, 400001)
amp1 = np.abs((F1 / m1) / (w0_1**2 - w_arr1**2 + 2j * g1 * w_arr1))
print(f"振幅が最大になる ω：数値 {w_arr1[amp1.argmax()]:.3f} rad/s、公式 {np.sqrt(w0_1**2 - 2 * g1**2):.3f} rad/s")
```

$\omega_0=\sqrt{80/0.2}=20\ \mathrm{rad/s}$、$\gamma=0.4/0.4=1.0\ \mathrm{1/s}$、$Q=\omega_0/(2\gamma)=10$ です。ゆっくり押したときの位置は $F_0/k=0.5/80=6.25\ \mathrm{mm}$。共振の $\omega=20$ では $|X|=Q\times6.25=62.5\ \mathrm{mm}$、遅れは 90° です。$\omega=15$ では $|X|\approx14.1\ \mathrm{mm}$、遅れは約 9.7°。$\omega=25$ では $|X|\approx10.9\ \mathrm{mm}$、遅れは約 167°（ほぼ力と逆向き）です。振幅が最大になるのは 19.95 rad/s と、20 より 0.25 % ほど低いだけです。

### 例題2の解答

```python
f0_2, Q2 = 440.0, 50.0
delta_f = f0_2 / Q2                      # 半値幅 [Hz]（Q = f0/Δf より）
print(f"半値幅 Δf = {delta_f:.1f} Hz")
w0_2 = 2 * np.pi * f0_2
g2 = w0_2 / (2 * Q2)
for f in [435.0, 445.0]:
    w = 2 * np.pi * f
    ratio = 2 * g2 * w0_2 / np.sqrt((w0_2**2 - w**2)**2 + (2 * g2 * w)**2)   # 共振（ω = ω0）での振幅を 1 とした比
    print(f"{f:.0f} Hz：振幅の比 = {ratio:.3f}")
```

$\Delta f=f_0/Q=440/50=8.8\ \mathrm{Hz}$ です。±5 Hz ずれた音への振幅は、共振のときの約 0.66 倍（435 Hz が 0.666、445 Hz が 0.655）です。「半値」は仕事率が半分になる点で、振幅ではほぼ $1/\sqrt2\approx0.71$ 倍にあたり、それは $440\pm4.4$ Hz のあたりです。±5 Hz はその少し外側なので、0.71 より少し小さい値になっています。

### 例題3の解答

```python
m3, k3, F3 = 2.0, 200.0, 2.0
w0_3 = np.sqrt(k3 / m3)
print(f"(a) 抵抗なし：振幅 = F0/(2 m ω0) t = {F3 / (2 * m3 * w0_3):.3f} t [m] → 0.10 m になるのは {0.10 / (F3 / (2 * m3 * w0_3)):.2f} s 後")

b3 = 2.0
g3 = b3 / (2 * m3)
A_steady = F3 / (b3 * w0_3)               # 共振での定常の振幅 F0/(b ω0) [m]
print(f"(b) 定常の振幅 = {A_steady:.3f} m、γ = {g3:.2f} 1/s、ln20/γ = {np.log(20) / g3:.2f} s")

def rhs3(t, y):
    return [y[1], (F3 * np.cos(w0_3 * t) - k3 * y[0] - b3 * y[1]) / m3]
t3 = np.arange(0, 20, 0.001)
sol3 = solve_ivp(rhs3, [0, 20], [0.0, 0.0], t_eval=t3, rtol=1e-10, atol=1e-12)
x3 = sol3.y[0]

# 山（極大）の高さを、位置の絶対値の極大から調べる
peaks = np.where((np.abs(x3[1:-1]) > np.abs(x3[:-2])) & (np.abs(x3[1:-1]) >= np.abs(x3[2:])))[0] + 1
over = peaks[np.abs(x3[peaks]) >= 0.95 * A_steady]
print(f"95 % を超える最初の山：t = {t3[over[0]]:.2f} s（山の高さ {abs(x3[over[0]]):.4f} m）")
```

(a) 振幅は $\dfrac{F_0}{2m\omega_0}t=\dfrac{2}{2\times2\times10}t=0.05t$ [m] なので、0.10 m になるのは 2.0 s 後です。(b) $\omega_0=10\ \mathrm{rad/s}$、$\gamma=b/2m=0.5\ \mathrm{1/s}$、定常の振幅は $F_0/(b\omega_0)=0.10\ \mathrm{m}$ です。共振で力を加え始めたときの振幅の包絡線は、近似的に $A_{\text{定常}}(1-e^{-\gamma t})$ で、95 % に達するのは $e^{-\gamma t}=0.05$、$t=\ln20/\gamma\approx6.0\ \mathrm{s}$ で、数値の結果とよく合います（山の高さは周期の半分ごとにしか得られないので、数値は上の時刻よりわずかに遅くなります）。(a) では 2.0 s で 0.10 m に達する振幅が、(b) では 0.10 m が上限（定常）で、そこへは 6 s ほどかけて近づきます。

### 例題4の解答

```python
w0_4 = 10.0
w_arr4 = np.linspace(0.0, 30.0, 300001)
for g in [3.0, 5.0, 8.0]:
    amp = 1 / np.sqrt((w0_4**2 - w_arr4**2)**2 + (2 * g * w_arr4)**2)
    w_num = w_arr4[amp.argmax()]
    rad = w0_4**2 - 2 * g**2
    formula = f"{np.sqrt(rad):.3f}" if rad > 0 else "（根号の中が負で、使えない）"
    print(f"γ = {g:.0f}：数値のピーク ω = {w_num:.3f} rad/s、公式 √(ω0²-2γ²) = {formula}")
```

$\gamma=3$ では $\sqrt{100-18}=9.055$、$\gamma=5$ では $\sqrt{100-50}=7.071$ で、数値と一致します。$\gamma=8$ では $\omega_0^2-2\gamma^2=100-128<0$ で、根号の中が負なので公式は使えません。$\gamma\ge\omega_0/\sqrt2\approx7.07$ では山がなく、振幅は $\omega=0$ で最大（数値でも $\omega=0$）です。

次の回：第6回「2つの振り子をばねでつなぐ（連成振動）」
