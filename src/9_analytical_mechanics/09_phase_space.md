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

# 教材9「解析力学」第9回　位置と運動量の平面で運動を見る（位相空間）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/9_analytical_mechanics/09_phase_space.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

**この回でできるようになること**

- 位置 $q$ と運動量 $p$ を軸にした平面（位相空間）に、ばねや振り子の運動を矢印と軌道で描き、「振れる・回る・その境目」や、摩擦で1点に吸い込まれる様子を読み取れる
- ばねの軌道の面積が $2\pi E/\omega$ になることと、点の集まりの面積が運動で変わらないこと（リウヴィルの定理）を数値で確かめ、オイラー法では面積が増え、シンプレクティックな解き方では変わらないことを示せる
- 二重振り子のポアンカレ断面を描き、規則正しい運動（点が曲線に並ぶ）とカオス（点が一面に散らばる）を見分けられる

**先に済ませておく回**：第8回「ハミルトニアンとハミルトンの方程式」（ハミルトンの方程式 $\dot{q} = \partial H/\partial p$、$\dot{p} = -\partial H/\partial q$ と、`hamiltonian`・`euler_step`・`symplectic_euler_step`・`leapfrog_step`・`integrate` の関数を使います。この回の中でも同じものを定義し直すので、第8回のファイルは要りません）。カオスの話では、第6回「2つつないだ振り子（二重振り子とカオス）」の結果を使います。

```python
# 先頭のセル：グラフで日本語を使うための準備
!pip install -q matplotlib-fontja
```

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib_fontja  # 日本語をグラフに出すため
import sympy as sp        # 式の計算（微分など）を文字のまま行う
import scipy.constants as const
from scipy.integrate import solve_ivp
from scipy.special import ellipk   # 振り子の周期の式に使う（後で説明します）

g = const.g  # 標準の重力加速度 9.80665 m/s^2（scipy.constants の値）
```

公園のブランコを、横から写真に撮ったとします。写真1枚では、ブランコがどこにあるかは分かりますが、これから前に行くのか後ろに戻るのか、どれくらいの勢いなのかは分かりません。その後の動きを決めるには、位置と、もう1つ「勢い」（速度、または運動量）が要ります。

第8回では、運動を位置 $q$ と運動量 $p$ の2つの1階の式（ハミルトンの方程式）で書きました。この回では、$q$ を横軸、$p$ を縦軸にとった平面を考えます。ある時刻の状態はこの平面の **1つの点** で表され、時間がたつと、点はハミルトンの方程式に従って平面の上を動き、線（軌道）を描きます。運動の様子を、時間のグラフを何枚も描く代わりに、1枚の絵で全部見ようというのがこの回です。

この平面で見ると、時間のグラフでは見えにくかったことが見えてきます。ばねの軌道の面積がエネルギーと周期を表すこと、振り子に「振れる」と「回る」の2種類の運動とその境目があること、点の集まりの面積が運動で決して変わらないこと（第8回でシンプレクティックと呼んだ性質）、そしてカオスがどう見えるかです。

## 状態は平面の1点で決まる

位置 $q$ と運動量 $p$ を軸にした平面を **位相空間** と呼びます（英語では phase space。「位相」はここでは、運動がいまどの段階（状態）にあるか、という意味の言葉です。数学で「位相空間」と訳される topological space（トポロジーの言葉）とは、名前が同じでも別のものです）。座標が1つなら位相空間は平面ですが、座標が2つなら $(q_1, q_2, p_1, p_2)$ の4次元になります。この回では、まず平面の場合を見ます。

ハミルトンの方程式

$$
\dot{q} = \frac{\partial H}{\partial p}, \qquad \dot{p} = -\frac{\partial H}{\partial q}
$$

は、平面のどの点 $(q, p)$ にいても「次にどちらへ、どれくらいの速さで動くか」という矢印 $(\dot{q}, \dot{p})$ を1つ決めます。平面全体に矢印が描かれていて、点は矢印に乗って流れていく、という絵です。川に浮かべた木の葉が、水の流れに乗って動くのに似ています。

ばね（第8回と同じ $m = 0.5$ kg、$k = 20$ N/m）で描きます。$H = \dfrac{p^2}{2m} + \dfrac{1}{2}kq^2$ なので、矢印は $(\dot{q}, \dot{p}) = (p/m,\ -kq)$ です。軌道も何本か描くために、第8回の関数を定義し直します。

```python
def euler_step(q, p, force, m, dt):
    """オイラー法：今の q, p だけを使って、両方を同時に進める"""
    return q + dt * p / m, p + dt * force(q)

def symplectic_euler_step(q, p, force, m, dt):
    """シンプレクティック・オイラー法：先に p を進め、新しい p で q を進める"""
    p_new = p + dt * force(q)
    return q + dt * p_new / m, p_new

def leapfrog_step(q, p, force, m, dt):
    """ベルレ法（リープフロッグ法）：p を半歩、q を1歩、新しい q の力で p をもう半歩"""
    p_half = p + 0.5 * dt * force(q)
    q_new = q + dt * p_half / m
    return q_new, p_half + 0.5 * dt * force(q_new)

def integrate(step, force, q0, p0, m, dt, n_steps):
    """step を n_steps 回くり返し、各時刻の q と p を配列で返す"""
    qs, ps = [q0], [p0]
    q_, p_ = q0, p0
    for _ in range(n_steps):
        q_, p_ = step(q_, p_, force, m, dt)
        qs.append(q_)
        ps.append(p_)
    return np.array(qs), np.array(ps)
```

```python
m_s, k_s = 0.5, 20.0                          # 質量 [kg]、ばね定数 [N/m]
w_s = np.sqrt(k_s / m_s)                      # 角振動数 [rad/s]
T_s = 2 * np.pi / w_s                         # 周期 [s]
spring_force = lambda q_: -k_s * q_           # ばねの力 [N]

# 矢印：平面の格子の各点で (q', p') = (p/m, −kq)
qg, pg = np.meshgrid(np.linspace(-0.15, 0.15, 13), np.linspace(-0.5, 0.5, 13))
plt.figure(figsize=(6.5, 6))
plt.quiver(qg, pg, pg / m_s, -k_s * qg, angles="xy", color="gray", width=0.003)

# 軌道：0.05 m、0.1 m、0.15 m 引っ張って放し、ベルレ法で1周期ぶん
for q0 in [0.05, 0.10, 0.15]:
    qs_, ps_ = integrate(leapfrog_step, spring_force, q0, 0.0, m_s, T_s / 400, 400)
    plt.plot(qs_, ps_, lw=2, label=f"{q0} m 引っ張って放す")
    plt.plot(q0, 0.0, "ko")
plt.xlabel("位置 q [m]")
plt.ylabel("運動量 p [kg·m/s]")
plt.title("ばねの位相空間：矢印は動く向き、線は軌道")
plt.legend(loc="upper right", fontsize=9)
plt.grid(True)
plt.show()
print(f"周期 T = {T_s:.4f} s")
```

絵を読みます。

- 黒い点が出発点（引っ張って、静かに放した状態：$q > 0$、$p = 0$）です。そこでは矢印が真下を向いています。ばねの力が $-kq < 0$ なので、運動量が負の向きに増えていく（左向きに動き出す）からです
- 点は時計回りに回って、1周期（約 0.99 s）で出発点に戻ります。上半分（$p > 0$）では右へ、下半分（$p < 0$）では左へ動きます
- 横軸と交わる所（$p = 0$）が一番端で止まる瞬間、縦軸と交わる所（$q = 0$）が真ん中を一番速く通る瞬間です。時間のグラフ2枚（位置と運動量）でばらばらに見ていたことが、1本の閉じた線にまとまっています

矢印の長さは、見やすいように縮めて描いています（横は m/s、縦は N で単位が違うので、向きだけを見てください）。

### 軌道は交わらない

位相空間の軌道には、大事な性質があります。**$H$ が時刻を直接含まないなら、2本の軌道が交わることはありません。** もし2本が1つの点で交わったとすると、その点から先に2通りの動き方があることになります。ところが、その点での矢印はハミルトンの方程式でただ1つに決まっているので、先の動き方も1つしかありません。これは「今の状態が決まれば、未来が決まる」ということの、位相空間での言い方です。

ただし、次の2つには注意してください。

- $H$ が時刻を含む（ブランコを外から周期的に押す、など）と、同じ点でも時刻によって矢印が変わるので、平面に描いた線は交わって見えることがあります
- 座標が2つ以上ある運動の軌道を、$(q_1, p_1)$ の平面のような一部の軸だけに写して描くと、交わって見えます。4次元では交わっていなくても、影は重なるからです

### やってみよう

上のセルで、軌道の出発点に `0.0`（引っ張らない）を加えるとどうなるでしょうか。また、`integrate` の出発の運動量 `0.0` を `0.3`（引っ張った所で、右向きの勢いを付けて放す）に変えると、軌道はどこから始まり、どの楕円に乗りますか（黒い点は `plt.plot(q0, 0.0, "ko")` のままだと出発点からずれるので、`0.0` を `0.3` に直しましょう）。

## ばねの軌道は楕円で、面積がエネルギーと周期を表す

ばねのエネルギー $H$ は保存するので、軌道はいつも $H = E$（一定）の線の上にあります。式を変形すると

$$
\frac{p^2}{2m} + \frac{1}{2}kq^2 = E \quad\Longleftrightarrow\quad \frac{q^2}{2E/k} + \frac{p^2}{2mE} = 1
$$

で、これは横の半径 $a = \sqrt{2E/k}$（振れ幅、単位 m）、縦の半径 $b = \sqrt{2mE}$（一番大きい運動量、単位 kg·m/s）の **楕円** です。楕円の面積は $\pi ab$ なので

$$
A = \pi\sqrt{\frac{2E}{k}}\sqrt{2mE} = 2\pi E\sqrt{\frac{m}{k}} = \frac{2\pi E}{\omega} \qquad \left(\omega = \sqrt{k/m}\right)
$$

です。単位は J ÷ (1/s) = J·s で、第4回「最小作用の原理とラグランジアン」の作用と同じ単位です。

この面積は、軌道を1周するあいだの $p\,\Delta q$ の足し合わせ

$$
\oint p\,dq
$$

とも同じです（$\oint$ は「1周ぐるりと足す」という記号）。上半分では $p > 0$ で右へ（$\Delta q > 0$）、下半分では $p < 0$ で左へ（$\Delta q < 0$）動くので、どちらも $p\,\Delta q > 0$ で、合わせると楕円の中の面積になります。

数値で確かめます。軌道の点を順につないだ多角形の面積は、頂点の座標 $(x_i, y_i)$ から

$$
A = \frac{1}{2}\left|\sum_i \left(x_i\,y_{i+1} - x_{i+1}\,y_i\right)\right|
$$

で計算できます（**靴ひもの公式** と呼ばれる、多角形の面積の公式です。結果だけ使います。最後の頂点の次は最初の頂点に戻ります）。まず1辺 1 の正方形で確かめてから、ばねの軌道に使います。

```python
def polygon_area(x, y):
    """頂点を順に並べた多角形の面積（靴ひもの公式）"""
    return 0.5 * np.abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))

print("1辺 1 の正方形：", polygon_area(np.array([0, 1, 1, 0]), np.array([0, 0, 1, 1])))

print(f"{'振れ幅':>6} | {'エネルギー E':>10} | {'軌道の面積':>10} | {'∮p dq':>10} | {'2πE/ω':>10} | 面積 ÷ E")
for q0 in [0.05, 0.10, 0.15]:
    qs_, ps_ = integrate(leapfrog_step, spring_force, q0, 0.0, m_s, T_s / 1000, 1000)   # 1周期
    E = 0.5 * k_s * q0**2
    A = polygon_area(qs_[:-1], ps_[:-1])            # 最後の点は最初の点とほぼ同じなので除く
    pdq = np.sum(ps_[:-1] * np.diff(qs_))           # p Δq の足し合わせ
    print(f"{q0:5.2f} m | {E:9.4f} J | {A:9.6f} J·s | {pdq:9.6f} J·s | {2 * np.pi * E / w_s:9.6f} J·s | {A / E:.5f} s")
print(f"周期 T = {T_s:.5f} s")
```

軌道の面積、$\oint p\,dq$、$2\pi E/\omega$ の3つが、小数点以下5桁目までそろいました（最後の桁の小さな違いは、軌道を 1000 個の点を結んだ多角形で近似したためです）。振れ幅を2倍にするとエネルギーは4倍になり、面積も4倍になります。

表の最後の列「面積 ÷ エネルギー」は、どの振れ幅でも約 0.9935 s で、ちょうど周期です。ばねでは $A = 2\pi E/\omega = TE$ なので当然ですが、一般には次のことが成り立ちます（結果だけ使います）。

$$
T = \frac{dA}{dE} \qquad \text{（周期は、軌道の面積をエネルギーで微分したもの）}
$$

ばねでは $A$ が $E$ に比例するので、周期は振れ幅によらず一定です（**等時性**）。次の節の振り子では、そうなりません。

面積の単位が作用の単位 J·s であることは、量子力学で大事になります。量子力学に出てくるプランク定数 $h = 6.626 \times 10^{-34}$ J·s も同じ単位で、上のばねの面積（約 0.1 J·s）は $h$ の 10³² 倍ほどです。この面積と $h$ の関係は、第10回「量子力学と統計力学へのつながり」で一言触れます。

### やってみよう

上のセルの `m_s, k_s` を変えずに、`for q0 in [...]` の振れ幅を `[0.01, 0.3]` に変えて、面積 ÷ エネルギーが変わらないことを確かめましょう。次に、ばねの節の最初のセル（`m_s, k_s = 0.5, 20.0` の行）で `k_s` を `80.0` にしてそこから順に動かし直すと、楕円の形と面積 ÷ エネルギーはどう変わるでしょうか。確かめたら `20.0` に戻して動かし直しておきましょう。

## 振り子の相図：振れる・回る・その境目

振り子（第8回と同じ $m = 1$ kg、$\ell = 1$ m、真下からの角度 $\theta$）のハミルトニアンは

$$
H = \frac{p_\theta^2}{2m\ell^2} - mg\ell\cos\theta
$$

でした（$p_\theta = m\ell^2\dot{\theta}$ は支点のまわりの角運動量）。軌道は $H = E$ の線の上にあるので、$H$ の **等高線**（地図で、同じ高さの所を結んだ線）を描けば、それがそのまま軌道の絵になります。位相空間に軌道を描き並べた絵を **相図** と呼びます。

等高線は `plt.contour` で、矢印の流れは `plt.streamplot`（矢印を一面に並べる代わりに、流れに沿った線を矢印つきで描く関数）で描きます。

```python
m_p, ell_p = 1.0, 1.0                    # 質量 [kg]、長さ [m]
I_p = m_p * ell_p**2                     # 「質量」にあたるもの [kg·m^2]
E_sep = m_p * g * ell_p                  # 真上でちょうど止まるエネルギー [J]
pend_force = lambda th_: -m_p * g * ell_p * np.sin(th_)              # −∂H/∂θ [N·m]
pend_energy = lambda th_, p_: p_**2 / (2 * I_p) - m_p * g * ell_p * np.cos(th_)   # H [J]

th_g, p_g = np.meshgrid(np.linspace(-2 * np.pi, 2 * np.pi, 400), np.linspace(-9, 9, 300))
H_g = pend_energy(th_g, p_g)

plt.figure(figsize=(11, 5.5))
plt.streamplot(th_g, p_g, p_g / I_p, pend_force(th_g), color="lightgray", density=1.2, arrowsize=1.2)
cs = plt.contour(th_g, p_g, H_g, levels=[-8, -5, 0, 5, 15, 25], colors="tab:blue", linewidths=1)
plt.clabel(cs, fmt="%g J", fontsize=8)
plt.contour(th_g, p_g, H_g, levels=[E_sep], colors="crimson", linewidths=2.5)
plt.plot([0, -2 * np.pi, 2 * np.pi], [0, 0, 0], "o", color="k", ms=7)
plt.plot([-np.pi, np.pi], [0, 0], "x", color="crimson", ms=12, mew=3)
plt.xticks(np.arange(-2, 3) * np.pi, ["−2π", "−π", "0", "π", "2π"])
plt.xlabel("角度 θ [rad]")
plt.ylabel("角運動量 $p_\\theta$ [kg·m²/s]")
plt.title("振り子の相図（赤い線がセパラトリクス、● は真下で静止、× は真上で静止）")
plt.show()
print(f"セパラトリクスのエネルギー mgℓ = {E_sep:.3f} J、 真下での角運動量 = ±{np.sqrt(4 * I_p * E_sep):.3f} kg·m²/s")
```

この1枚に、振り子のすべての運動が描かれています。

- **振れる**（$E < mg\ell$、青い閉じた線）：$\theta = 0$（真下）のまわりを回る閉じた線です。振り子は右に左に行ったり来たりします。小さい振れでは楕円に近く、ばねと同じです。大きく振ると、線は横に伸び、角がとがったような形になります
- **回る**（$E > mg\ell$、上と下の波打つ線）：$\theta$ が増え続ける（上の線、反時計回りに回り続ける）か、減り続けます（下の線）。真上（$\theta = \pm\pi$）を通る所で $p_\theta$ が一番小さくなり、真下で一番大きくなります
- **その境目**（$E = mg\ell = 9.807$ J、赤い線）：振り子がちょうど真上で止まるエネルギーです。この線を **セパラトリクス**（分ける線）と呼びます。内側が「振れる」、外側が「回る」です

$\theta = 2\pi$ は $\theta = 0$ と同じ「真下」なので、相図は横に $2\pi$ ごとに同じ形が繰り返します（本当は、横軸を丸めた円筒の表面と考えるのが正確です）。

● の点（真下で静止）では、まわりの軌道はそこを囲む閉じた線で、少しずらしても近くを回るだけです（**安定なつりあい**）。× の点（真上で静止）では、赤い線が X の字に交わっていて、少しずらすと離れていきます（**不安定なつりあい**）。

「軌道は交わらない」のに、赤い線が × で交わっているのは矛盾ではありません。赤い線は、真上に近づいていく運動と、真上から離れていく運動の、別々の軌道でできています。真上に近づく運動は、近づくほど遅くなって、真上に着くまでに **無限に長い時間** がかかります。どの軌道も × の点を通り抜けることはなく、交わっているのは「真上で止まっている」という、動かない1点だけです。

### 振れ幅が大きいほど周期が長い

相図で、外側の閉じた線ほど、1周するのに時間がかかります。振れ幅 $\theta_0$ の振り子の周期を、`solve_ivp` で解いて測ります。$\theta_0$ から静かに放すと、振り子は真下を通って反対側の $-\theta_0$ で止まります。そこまでが半周期です。止まる瞬間は「$p_\theta$ が負から 0 に戻る瞬間」なので、`solve_ivp` の `events`（指定した関数が 0 になった時刻と状態を記録してくれる機能。`direction = 1` で、負から正に変わるときだけにする）で見つけます。

比べるために、周期の正確な式

$$
T = 4\sqrt{\frac{\ell}{g}}\;K\!\left(\sin^2\frac{\theta_0}{2}\right)
$$

も使います。$K$ は **第1種完全楕円積分** という関数で、`scipy.special.ellipk` で計算できます（式の導き方は高校の数学を超えるので、結果だけ使います）。小さい振れの周期は $T_0 = 2\pi\sqrt{\ell/g}$ です。

```python
def pend_rhs(t_, s):
    """振り子のハミルトンの方程式。s = [θ, p_θ]"""
    return [s[1] / I_p, pend_force(s[0])]

def stop_event(t_, s):
    return s[1]                      # p_θ が 0 になるとき
stop_event.direction = 1             # 負から正に変わるときだけ（反対側の端で止まる瞬間）

T0 = 2 * np.pi * np.sqrt(ell_p / g)
print(f"小さい振れの周期 T0 = {T0:.4f} s")
print(f"{'振れ幅':>5} | {'数値で解いた T':>10} | {'楕円積分の式':>9} | T ÷ T0")
for deg in [5, 10, 30, 60, 90, 120, 150, 170, 179]:
    th0 = np.radians(deg)
    sol = solve_ivp(pend_rhs, [0, 60], [th0, 0.0], events=stop_event, rtol=1e-11, atol=1e-12)
    T_num = 2 * sol.t_events[0][0]                  # 半周期の2倍
    T_formula = 4 * np.sqrt(ell_p / g) * ellipk(np.sin(th0 / 2)**2)
    print(f"{deg:4d} 度 | {T_num:10.5f} s | {T_formula:10.5f} s | {T_num / T0:.4f}")
```

数値で解いた周期と式の値は、表示した桁でそろいました。読みます。

- 10 度では、周期は小さい振れの周期 2.006 s より 0.19 % 長いだけです。振り子が「振れ幅によらず同じ周期」（等時性）と言われるのは、小さい振れでの近似です
- 90 度では 18 % 長くなり、179 度では 3.9 倍になります。真上に近づくほど、真上の近くでゆっくりになる時間が長くなるからです。振れ幅が 180 度に近づくと、周期はいくらでも長くなります（セパラトリクスの上では、上で見たとおり無限大）

これを面積で見ると、外側の軌道ほど、エネルギーを少し増やしたときの面積の増え方 $dA/dE$ が大きい、ということです（例題4で確かめます）。

### やってみよう

相図のセルの `levels=[-8, -5, 0, 5, 15, 25]` に `9.5` と `10.1` を加えて、セパラトリクスのすぐ内側と外側の線を描きましょう。2本は、真上（$\theta = \pm\pi$）の近くでどう違いますか。

## 点の集まりの面積は変わらない（リウヴィルの定理）

実際の振り子を、ぴったり決まった角度と勢いで放すことはできません。初めの状態には、いつもいくらかの幅があります。そこで、1つの点の代わりに、位相空間の小さな **点の集まり**（「このあたりのどこか」）を考え、その集まりが運動でどう形を変えるかを見ます。

振り子で、$\theta = 1.5$ rad、$p_\theta = 0$ を中心に、半径 0.5 の円の周に 4000 個の点を並べ、それぞれをハミルトンの方程式で動かします。4000 個の点を1つの長い配列にまとめて、`solve_ivp` に一度に解かせます（点どうしは影響し合わないので、まとめて解いても1個ずつ解いても同じです）。円の周の点がいつも集まりのふちを表すので、ふちの多角形の面積を `polygon_area` で測ります。

```python
n_pts = 4000
angles = np.linspace(0, 2 * np.pi, n_pts, endpoint=False)
th_blob = 1.5 + 0.5 * np.cos(angles)          # 円の周の点（角度 [rad]）
p_blob = 0.0 + 0.5 * np.sin(angles)           # 円の周の点（角運動量 [kg·m²/s]）
A0 = polygon_area(th_blob, p_blob)

def pend_rhs_many(t_, s):
    """たくさんの振り子をまとめて動かす。s = [θ をすべて, p をすべて]"""
    th_, p_ = s[:n_pts], s[n_pts:]
    return np.concatenate([p_ / I_p, pend_force(th_)])

t_snap = [0, 1, 2, 3]
sol = solve_ivp(pend_rhs_many, [0, 3], np.concatenate([th_blob, p_blob]), t_eval=t_snap, rtol=1e-10, atol=1e-12)

th_c, p_c = np.meshgrid(np.linspace(-np.pi, np.pi, 300), np.linspace(-6, 6, 300))
plt.figure(figsize=(7, 6.5))
plt.contour(th_c, p_c, pend_energy(th_c, p_c), levels=12, colors="lightgray", linewidths=0.8)
for i, t_ in enumerate(t_snap):
    th_i, p_i = sol.y[:n_pts, i], sol.y[n_pts:, i]
    plt.fill(th_i, p_i, alpha=0.6, label=f"t = {t_} s（面積 {polygon_area(th_i, p_i):.5f}）")
plt.xlabel("角度 θ [rad]")
plt.ylabel("角運動量 $p_\\theta$ [kg·m²/s]")
plt.title("点の集まりの形は変わるが、面積は変わらない")
plt.legend(loc="upper right", fontsize=9)
plt.gca().set_aspect("equal")
plt.show()
print(f"最初の面積 = {A0:.5f} J·s（π × 0.5² = {np.pi * 0.25:.5f}）")
```

円だった集まりは、時計回りに流されながら、細長く引き伸ばされて、三日月のような形になっていきます。外側の点ほど周期が長い（前の節）ので、内側の点に置いていかれるからです。それなのに、面積は 0.78540 J·s のまま、表示した桁で変わりません。

これが **リウヴィルの定理** です。

> ハミルトンの方程式で動く点の集まりは、形は変わっても、位相空間での面積（座標が2つ以上なら、その次元での体積）は変わらない

形がどれほどゆがんでも、つぶれたり、膨らんだりはしません。点の集まりは、位相空間の中を、水のような「縮まない液体」として流れていくのです。

### なぜ面積が変わらないのか

小さな長方形（横 $\Delta q$、縦 $\Delta p$、左下の角が $(q, p)$）を考えます。短い時間 $\Delta t$ の間に、

- 右の辺は左の辺より、横向きの速さ $\dot{q}$ が $\dfrac{\partial \dot{q}}{\partial q}\Delta q$ だけ大きいので、横幅は $\dfrac{\partial \dot{q}}{\partial q}\Delta q\,\Delta t$ だけ広がる
- 上の辺は下の辺より、縦向きの速さ $\dot{p}$ が $\dfrac{\partial \dot{p}}{\partial p}\Delta p$ だけ大きいので、縦幅は $\dfrac{\partial \dot{p}}{\partial p}\Delta p\,\Delta t$ だけ広がる

です。面積の増え方は、小さい量の掛け算を無視すると

$$
\frac{\Delta(\text{面積})}{\Delta t} = \left(\frac{\partial \dot{q}}{\partial q} + \frac{\partial \dot{p}}{\partial p}\right)\Delta q\,\Delta p
$$

です。ここにハミルトンの方程式 $\dot{q} = \partial H/\partial p$、$\dot{p} = -\partial H/\partial q$ を入れると

$$
\frac{\partial \dot{q}}{\partial q} + \frac{\partial \dot{p}}{\partial p} = \frac{\partial^2 H}{\partial q\,\partial p} - \frac{\partial^2 H}{\partial p\,\partial q} = 0
$$

で、ぴったり打ち消し合います（偏微分は順番を入れ替えても同じなので）。横に広がる分だけ、縦に縮むのです。第8回で $dH/dt = 0$ を示したときと同じく、$\dot{p}$ の式のマイナスがここで効いています。大きな集まりは小さな長方形をたくさん並べたものなので、全体の面積も変わりません。

### 解き方によっては面積が変わる

コンピュータで少しずつ解くとき、1歩の計算が面積を保つかどうかを調べます。1歩の計算は、点 $(q, p)$ を新しい点 $(q', p')$ に移す決まりです。小さな長方形は、1歩で小さな平行四辺形に移り、その面積は

$$
\frac{\partial q'}{\partial q}\frac{\partial p'}{\partial p} - \frac{\partial q'}{\partial p}\frac{\partial p'}{\partial q}
$$

倍になります（この量を **ヤコビ行列式** と呼びます。結果だけ使います）。力を $F(q)$ という一般の関数のまま、3つの解き方で SymPy に計算させます。

```python
q_s, p_s, dt_s, m_sym = sp.symbols('q p Delta_t m')
F = sp.Function('F')                  # 力 F(q)（どんな関数でもよい）

def area_factor(q_new, p_new):
    """1歩で面積が何倍になるか（ヤコビ行列式）"""
    J = sp.Matrix([[q_new.diff(q_s), q_new.diff(p_s)],
                   [p_new.diff(q_s), p_new.diff(p_s)]])
    return sp.simplify(J.det())

# オイラー法
print("オイラー法                    ：", area_factor(q_s + dt_s * p_s / m_sym, p_s + dt_s * F(q_s)))
# シンプレクティック・オイラー法
p_new = p_s + dt_s * F(q_s)
print("シンプレクティック・オイラー法：", area_factor(q_s + dt_s * p_new / m_sym, p_new))
# ベルレ法
p_half = p_s + dt_s / 2 * F(q_s)
q_new = q_s + dt_s * p_half / m_sym
print("ベルレ法                      ：", area_factor(q_new, p_half + dt_s / 2 * F(q_new)))
```

オイラー法では、1歩ごとに面積が $1 - \dfrac{\Delta t^2}{m}\dfrac{dF}{dq}$ 倍になります。ばねなら $F = -kq$ で $\dfrac{dF}{dq} = -k$ なので、$1 + \dfrac{k}{m}\Delta t^2 = 1 + (\omega\Delta t)^2$ 倍です。これは、第8回でオイラー法の1歩でエネルギーが何倍になるかを計算したときと、同じ数です。一方、シンプレクティック・オイラー法とベルレ法では、力がどんな関数でも、ぴったり 1 倍です。第8回で「シンプレクティック」と呼んだのは、この **1歩ごとに位相空間の面積を変えない** という性質のことでした（座標が2つ以上のときは、各座標の $(q_i, p_i)$ の平面に写した面積の和を保つ、という、体積を保つことより強い条件になります）。

### 刻みを変えると面積はどう変わるか

ばね（$m = 0.5$ kg、$k = 20$ N/m）で、$q = 0.1$ m、$p = 0$ を中心とする円（横の半径 0.02 m、縦の半径 0.1 kg·m/s の楕円）の周の点を、3つの解き方で 10 周期ぶん動かします。刻みは1周期の 1/50、1/100、1/200 の3通りです。

```python
n_b = 2000
ang_b = np.linspace(0, 2 * np.pi, n_b, endpoint=False)
q_b0 = 0.1 + 0.02 * np.cos(ang_b)              # [m]
p_b0 = 0.0 + 0.1 * np.sin(ang_b)               # [kg·m/s]
A_b0 = polygon_area(q_b0, p_b0)
methods = [("オイラー法", euler_step), ("シンプレクティック・オイラー法", symplectic_euler_step),
           ("ベルレ法", leapfrog_step)]

print(f"最初の面積 = {A_b0:.5f} J·s")
print(f"{'刻み':>6} | {'オイラー法':>8} | {'(1+(ωΔt)²)^歩数':>14} | {'シンプレクティック・オイラー法':>10} | ベルレ法   （10 周期後の面積 ÷ 最初の面積）")
for n_per in [50, 100, 200]:
    dt_ = T_s / n_per
    ratios = []
    for name, step in methods:
        q_, p_ = q_b0.copy(), p_b0.copy()
        for _ in range(10 * n_per):
            q_, p_ = step(q_, p_, spring_force, m_s, dt_)
        ratios.append(polygon_area(q_, p_) / A_b0)
    predicted = (1 + (w_s * dt_)**2)**(10 * n_per)
    print(f" T/{n_per:<4}| {ratios[0]:10.3f} | {predicted:14.3f} | {ratios[1]:18.12f} | {ratios[2]:.12f}")
```

オイラー法では、10 周期で面積が 1/50 の刻みで約 2500 倍、1/100 で約 51 倍、1/200 で約 7 倍に膨らみ、式 $(1 + (\omega\Delta t)^2)^{\text{歩数}}$ の値とそろいます。刻みを細かくすると膨らみ方は小さくなりますが、膨らみ続けることは変わりません。シンプレクティック・オイラー法とベルレ法では、どの刻みでも面積の比は 1 で、表示した小数点以下 12 桁まで 1 のままです。

面積が膨らむというのは、どの点も外側の（エネルギーの大きい）軌道へ移っていくということです。第8回で見た「オイラー法ではエネルギーが増え続ける」は、位相空間で見ると「点の集まりが膨らんでいく」ことでした。シンプレクティックな解き方は、本物の運動と同じく、点の集まりを縮まない液体として運びます。

### やってみよう

振り子の点の集まりのセルで、円の中心を `1.5` から `0.0` に、`p_blob` の中心を `0.0` から `6.26`（セパラトリクスの真下の角運動量の近く）に変え、`t_snap = [0, 1, 2, 3]` のまま動かしましょう。集まりの半分は回り、半分は振れます。形はどうなり、面積は変わるでしょうか（グラフの縦の範囲 `np.linspace(-6, 6, 300)` は `-9, 9` に広げましょう）。

## 摩擦があると点に吸い込まれる（アトラクタ）

ブランコをこぐのをやめると、振れはだんだん小さくなって、やがて真下で止まります。空気の抵抗や、つり具のこすれ（摩擦）があるからです。摩擦のある運動を位相空間で見ます。

振り子に、角運動量に比例する抵抗 $-\gamma p_\theta$ を加えます（$\gamma$ は抵抗の強さで、単位は 1/s。ここでは $\gamma = 0.5$ /s とします。説明のための **仮の値** です）。

$$
\dot{\theta} = \frac{p_\theta}{m\ell^2}, \qquad \dot{p}_\theta = -mg\ell\sin\theta - \gamma p_\theta
$$

この式は、どんな $H$ からもハミルトンの方程式の形では出てきません（摩擦でエネルギーが熱に逃げていくからです）。上の「なぜ面積が変わらないのか」の計算をやり直すと、$\dfrac{\partial \dot{q}}{\partial q} = 0$、$\dfrac{\partial \dot{p}}{\partial p} = -\gamma$ なので、面積は毎秒 $\gamma$ の割合で減っていきます。

$$
\frac{dA}{dt} = -\gamma A \quad\Longrightarrow\quad A(t) = A_0\,e^{-\gamma t}
$$

いろいろな所から出発する軌道と、点の集まりの面積を見ます。

```python
gamma = 0.5      # 抵抗の強さ [1/s]（仮の値）

def damped_rhs(t_, s):
    """摩擦のある振り子。s = [θ, p_θ]（何個分でもまとめて）"""
    n = len(s) // 2
    th_, p_ = s[:n], s[n:]
    return np.concatenate([p_ / I_p, pend_force(th_) - gamma * p_])

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
# 左：いろいろな出発点からの軌道
starts = [(2.5, 0.0), (-1.0, 4.0), (0.0, 8.0), (0.5, -7.5)]
for th0, p0 in starts:
    sol = solve_ivp(damped_rhs, [0, 20], [th0, p0], t_eval=np.linspace(0, 20, 2001), rtol=1e-9, atol=1e-11)
    axes[0].plot(sol.y[0], sol.y[1], lw=1)
    axes[0].plot(th0, p0, "ko")
axes[0].plot([0, 2 * np.pi, -2 * np.pi], [0, 0, 0], "*", color="crimson", ms=15)
axes[0].set_xlabel("角度 θ [rad]")
axes[0].set_ylabel("角運動量 $p_\\theta$ [kg·m²/s]")
axes[0].set_title("摩擦のある振り子：軌道は真下の点に吸い込まれる（20 秒）")
axes[0].grid(True)

# 右：点の集まりの面積
t_check = np.linspace(0, 6, 7)
sol = solve_ivp(damped_rhs, [0, 6], np.concatenate([th_blob, p_blob]), t_eval=t_check, rtol=1e-10, atol=1e-12)
areas = [polygon_area(sol.y[:n_pts, i], sol.y[n_pts:, i]) for i in range(len(t_check))]
axes[1].semilogy(t_check, np.array(areas) / A0, "o", ms=8, label="点の集まりの面積 ÷ 最初の面積")
axes[1].semilogy(t_check, np.exp(-gamma * t_check), "k--", label="$e^{-\\gamma t}$")
axes[1].set_xlabel("時間 t [s]")
axes[1].set_ylabel("面積の比（対数の目盛り）")
axes[1].set_title("摩擦があると面積は縮む")
axes[1].legend()
axes[1].grid(True, which="both", alpha=0.4)
plt.tight_layout()
plt.show()
for t_, a_ in zip(t_check, areas):
    print(f"t = {t_:.0f} s：面積の比 {a_ / A0:.5f}、 e^(−γt) = {np.exp(-gamma * t_):.5f}")
```

左の絵では、どこから出発した軌道も、渦を巻きながら赤い星（真下で静止の点）のどれかに吸い込まれていきます。勢いよく回っていた振り子（$p_\theta = 8$ や $-7.5$ から出発）は、1回回った後でセパラトリクスの内側に入り、振れになって、$2\pi$ ずれた真下（1回り余分に回ったことを表す、同じ真下）に落ち着きます。右の絵では、点の集まりの面積が $e^{-\gamma t}$ にぴったり沿って、6 秒で約 5 % にまで縮んでいます。

このように、時間がたつとまわりの軌道が吸い寄せられていく点や線を **アトラクタ**（引きつけるもの）と呼びます。アトラクタがあるのは、面積が縮む運動だけです。リウヴィルの定理が成り立つハミルトンの方程式の運動では、点の集まりは縮めないので、まわりの軌道を1点に吸い込むことはできません。真下の点（●）のまわりを、軌道はいつまでも回り続けていました。

### やってみよう

`gamma = 0.5` を `0.1`（抵抗が弱い）や `2.0`（強い）に変えて動かしましょう。軌道の渦の巻き方はどう変わりますか。面積の比は、新しい $\gamma$ の $e^{-\gamma t}$ に沿うでしょうか。

## カオスとポアンカレ断面

第6回では、二重振り子を大きく振ると、初めのわずかな違いが指数関数的に育つ（カオス）ことを見ました。位相空間で見るとどうなるでしょうか。

二重振り子の状態は $(\theta_1, \theta_2, p_1, p_2)$ の4つの数で決まるので、位相空間は4次元です。エネルギーが保存するので、軌道は「エネルギーが一定」という3次元の面の上を動きますが、それでも絵に描くには1次元多すぎます。そこで、フランスの数学者ポアンカレが考えた方法を使います。

> 下の振り子が真下（$\theta_2 = 0$）を、右向き（$\dot{\theta}_2 > 0$）に通るたびに、そのときの上の振り子の $(\theta_1, p_1)$ を、平面に1つずつ点で打つ

連続した軌道を描く代わりに、ある面を通り抜けた所だけを記録するので、これを **ポアンカレ断面** と呼びます。ストロボの光で、ときどきだけ照らして見るようなものです。

- 規則正しい運動では、点は **1本の曲線の上に** 並びます。規則正しい運動の軌道は、4次元の中のドーナツの表面のような面（トーラス）の上を回ることが知られていて、ドーナツを切った切り口が輪になるからです（結果だけ使います）
- カオスの運動では、そうした面が無く、点は **一面にばらばらに** 散らばります

第8回の `hamiltonian` 関数で、二重振り子の $H$ を作ります。値は第6回と同じ、$m_1 = m_2 = 0.2$ kg、$\ell_1 = \ell_2 = 1.0$ m です。$T$ と $V$ は第6回で導いたものを使います。

```python
def hamiltonian(L, qs, vs, ps):
    """L(q, q') から H(q, p) を作る。qs：座標、vs：速度 q' を表す記号、ps：運動量を表す記号（どれもリスト）"""
    p_of_v = [sp.diff(L, v) for v in vs]                                   # 1. p = ∂L/∂q'
    v_of_p = sp.solve([sp.Eq(p, pv) for p, pv in zip(ps, p_of_v)], vs, dict=True)[0]   # 2. q' を p で書く
    H = sum(p * v for p, v in zip(ps, vs)) - L                             # p q' − L（まだ q' を含む）
    return sp.simplify(H.subs(v_of_p))                                     # 3. q' を p の式に置き換える

th1, th2, thd1, thd2, p1, p2 = sp.symbols('theta_1 theta_2 thetadot_1 thetadot_2 p_1 p_2')
m_dp, l_dp = 0.2, 1.0                     # 2つのおもりの質量 [kg]、2本のひもの長さ [m]（第6回と同じ）
T_dp = (sp.Rational(1, 2) * 2 * m_dp * l_dp**2 * thd1**2 + sp.Rational(1, 2) * m_dp * l_dp**2 * thd2**2
        + m_dp * l_dp**2 * thd1 * thd2 * sp.cos(th1 - th2))
V_dp = -2 * m_dp * g * l_dp * sp.cos(th1) - m_dp * g * l_dp * sp.cos(th2)
H_dp = hamiltonian(T_dp - V_dp, [th1, th2], [thd1, thd2], [p1, p2])

# ハミルトンの方程式を、数を入れて速く計算できる関数にする
# （'math' は1つずつの数の計算が速い。cse=True は、同じ式を何度も計算しないようにまとめる指定）
flow = [sp.diff(H_dp, p1), sp.diff(H_dp, p2), -sp.diff(H_dp, th1), -sp.diff(H_dp, th2)]
flow_f = sp.lambdify([th1, th2, p1, p2], flow, 'math', cse=True)
H_f = sp.lambdify([th1, th2, p1, p2], H_dp, 'math')
dp_rhs = lambda t_, s: flow_f(*s)          # 状態は s = [θ1, θ2, p1, p2]
print("H の変数：", H_dp.free_symbols)
```

同じエネルギーで、出発点だけ違う運動を何本か解き、断面の点を打ちます。エネルギーは、第6回で調べた「2つとも 10 度から放す」（カオスにならなかった）と「2つとも 120 度から放す」（カオスになった）と同じにします。出発点は、下の振り子が真下（$\theta_2 = 0$）、上の振り子は角度 $\theta_1$ で止まっている（$\dot{\theta}_1 = 0$）状態にとり、残りのエネルギーを下の振り子の勢い $\dot{\theta}_2$ に回します。このとき $V = -2m g\ell\cos\theta_1 - mg\ell$、$T = \frac{1}{2}m\ell^2\dot{\theta}_2^2$ で、運動量は $p_1 = m\ell^2\dot{\theta}_2\cos\theta_1$、$p_2 = m\ell^2\dot{\theta}_2$ です（$p = \partial L/\partial\dot{\theta}$ に $\dot{\theta}_1 = 0$、$\theta_2 = 0$ を入れたもの）。

```python
def start_state(E, th1_0):
    """θ2 = 0、θ1' = 0 で、エネルギーが E [J] になる状態 [θ1, θ2, p1, p2]"""
    V0 = -2 * m_dp * g * l_dp * np.cos(th1_0) - m_dp * g * l_dp
    thd2_0 = np.sqrt(2 * (E - V0) / (m_dp * l_dp**2))
    return [th1_0, 0.0, m_dp * l_dp**2 * thd2_0 * np.cos(th1_0), m_dp * l_dp**2 * thd2_0]

def cross_event(t_, s):
    return np.sin(s[1])          # θ2 が 0（または 2π の整数倍、π）を通るとき
cross_event.direction = 1        # 負から正へ（θ2 = 0 を右向きに通るときと、π を左向きに通るとき）

def poincare_section(deg, t_end=150):
    """2つとも deg 度から放すのと同じエネルギーで、出発点の違う運動の断面の点を返す"""
    E = -3 * m_dp * g * l_dp * np.cos(np.radians(deg))
    E_min = -3 * m_dp * g * l_dp                                     # 真下で静止のエネルギー
    ratio = (E - E_min) / (2 * m_dp * g * l_dp)                      # θ1 で止まれる範囲を決める
    th1_max = np.arccos(1 - ratio) if ratio < 2 else np.pi
    results = []
    for frac in [0.0, 0.2, 0.4, 0.6, 0.8, 0.95]:
        s0 = start_state(E, frac * th1_max)
        # method="DOP853" は、1歩の精度がふつうより高い解き方の指定（長い時間を正確に解くため）
        sol = solve_ivp(dp_rhs, [0, t_end], s0, events=cross_event, method="DOP853", rtol=1e-8, atol=1e-10)
        pts = sol.y_events[0]
        pts = pts[np.cos(pts[:, 1]) > 0]                             # θ2 = 0 を右向きに通った所だけ残す
        th1_wrapped = (pts[:, 0] + np.pi) % (2 * np.pi) - np.pi      # 角度を −π〜π に直す
        drift = abs(H_f(*sol.y[:, -1]) - E)
        results.append((frac * th1_max, th1_wrapped, pts[:, 2], drift))
    return E - E_min, results

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
for ax, deg in zip(axes, [10, 120]):
    dE, results = poincare_section(deg)
    for th1_0, th_pts, p_pts, drift in results:
        ax.plot(th_pts, p_pts, ".", ms=3, label=f"出発 θ1 = {th1_0:.2f} rad（{len(th_pts)} 点）")
    ax.set_xlabel("上の振り子の角度 $\\theta_1$ [rad]")
    ax.set_ylabel("上の振り子の運動量 $p_1$ [kg·m²/s]")
    ax.set_title(f"2つとも {deg} 度と同じエネルギー（真下で静止より {dE:.3f} J 上）")
    ax.grid(True)
    print(f"{deg} 度：エネルギーのずれの最大 {max(r[3] for r in results):.1e} J")
axes[0].legend(fontsize=7, loc="lower right")
plt.tight_layout()
plt.show()
```

絵を読みます。

- **10 度と同じエネルギー**（左）：どの出発点の運動も、点が決まった曲線の上にきれいに並びます（曲線の上の数か所に固まっているものは、ほぼ同じ所に戻ってくる運動です）。150 秒のあいだに何十回も断面を通るのに、点は曲線から外れません。運動は規則正しく、第6回で初めの違いが育たなかったのと合っています
- **120 度と同じエネルギー**（右）：出発点の違う6本の運動の点が、どれも曲線に並ばず、広い範囲に入り混じって散らばります。1本の運動が、エネルギーが許す範囲のあちこちを動き回っているということです。これがカオスの、位相空間での姿です

エネルギーのずれは、10 度で 10⁻⁷ J、120 度でも 10⁻⁴ J より小さく（120 度のエネルギーは真下で静止より約 8.8 J 上）、点の散らばりは計算の誤りではありません。

位相空間で見ると、カオスで初めの違いが育つことも、リウヴィルの定理とつながります。点の集まりの面積（いまは4次元の体積）は変わらないので、ある向きに指数関数的に引き伸ばされれば、別の向きには同じだけ縮みます。小さな集まりは、細く長く伸びて折りたたまれ、やがてエネルギーが許す範囲いっぱいに、薄く広がっていきます。初めの状態が「このあたり」と分かっていても、しばらくたつと「どこにいるか分からない」になるのは、このためです。逆に、たくさんの粒子の集まりがこのように位相空間に広がっていくことは、統計力学の考え方の出発点になります（第10回「量子力学と統計力学へのつながり」）。

### やってみよう

`for ax, deg in zip(axes, [10, 120]):` の `[10, 120]` を `[40, 60]` に変えて動かしましょう。曲線に並ぶ運動と、散らばる運動が、同じエネルギーで混じっているのが見えるでしょうか（規則正しい「島」と、カオスの「海」が並ぶ様子です）。

## 実例：振り子時計、ブランコ、天気予報

### 振り子時計

背の高い置き時計（ホールクロック）などには、片道 1 秒（1往復 2 秒）で振れる振り子がよく使われます（**秒振り子**）。小さい振れの周期 $2\pi\sqrt{\ell/g} = 2$ s から、長さは $\ell = g/\pi^2$ です。そして「振り子の相図」の節で見たとおり、周期は振れ幅で少し変わります。振れ幅が変わると、時計はどれくらい狂うでしょうか。

```python
ell_sec = g / np.pi**2                 # 秒振り子の長さ [m]
print(f"秒振り子の長さ = {ell_sec:.4f} m")
T0_sec = 2 * np.pi * np.sqrt(ell_sec / g)
for deg in [2, 4, 5, 10]:
    th0 = np.radians(deg)
    T_ = 4 * np.sqrt(ell_sec / g) * ellipk(np.sin(th0 / 2)**2)
    print(f"振れ幅 {deg:2d} 度：周期 {T_:.6f} s、 小さい振れより1日に {(T_ / T0_sec - 1) * 86400:5.1f} 秒遅れる")
```

秒振り子の長さは約 99.4 cm です。振れ幅 4 度と 5 度で、1日の遅れは 26 秒と 41 秒で、約 15 秒違います。振れ幅が少し変わるだけで、1日に 15 秒も狂うのです。だから時計の振り子は、振れ幅を小さく、しかもいつも同じに保つ必要があります。

摩擦があれば振れは小さくなっていくので、時計は、ぜんまいやおもりの力で、振り子が1往復するごとに軽く押しています（**脱進機**という仕組みです）。これを、うんと簡単にした模型で見ます。前の節の摩擦のある振り子（$\gamma = 0.05$ /s）が、真ん中を右向きに通るたびに、角運動量を 0.01 kg·m²/s だけ押し足されるとします（$m = 1$ kg、$\ell = 1$ m で、値はどちらも説明のための **仮の値** です）。振れ幅 1 度と 10 度から出発させます。

```python
gamma_c = 0.05                        # 摩擦の強さ [1/s]（仮の値）
kick = 0.01                           # 1往復に1回の押し [kg·m²/s]（仮の値）
dt_c, t_end_c = 0.002, 300.0          # 刻み [s]、計算する時間 [s]
th_c = np.radians([1.0, 10.0])        # 2つの振り子をまとめて動かす [rad]
p_c = np.zeros(2)
hist_t, hist_th, hist_p = [], [], []
for i in range(int(t_end_c / dt_c)):
    p_c = p_c + dt_c * (pend_force(th_c) - gamma_c * p_c)    # シンプレクティック・オイラー法に摩擦を足したもの
    th_new = th_c + dt_c * p_c / I_p
    p_c = p_c + kick * ((th_c < 0) & (th_new >= 0))           # 真ん中を右向きに通ったら押す
    th_c = th_new
    if i % 10 == 0:
        hist_t.append(i * dt_c); hist_th.append(th_c.copy()); hist_p.append(p_c.copy())
hist_t, hist_th, hist_p = np.array(hist_t), np.array(hist_th), np.array(hist_p)

last = hist_t > t_end_c - 10           # 最後の 10 秒
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
for j, deg in enumerate([1, 10]):
    axes[0].plot(hist_t, np.degrees(hist_th[:, j]), lw=0.6, label=f"振れ幅 {deg} 度から")
    axes[1].plot(np.degrees(hist_th[:, j]), hist_p[:, j], lw=0.4, alpha=0.5, label=f"振れ幅 {deg} 度から")
axes[1].plot(np.degrees(hist_th[last, 1]), hist_p[last, 1], "k", lw=2, label="最後の 10 秒")
axes[0].set_xlabel("時間 t [s]")
axes[0].set_ylabel("角度 θ [度]")
axes[0].set_title("押しと摩擦がつり合う振れ幅に落ち着く")
axes[1].set_xlabel("角度 θ [度]")
axes[1].set_ylabel("角運動量 $p_\\theta$ [kg·m²/s]")
axes[1].set_title("位相空間：内からも外からも同じ輪に近づく")
for ax in axes:
    ax.legend(fontsize=9)
    ax.grid(True)
plt.tight_layout()
plt.show()
for j, deg in enumerate([1, 10]):
    print(f"振れ幅 {deg} 度から：最後の 10 秒の右端 {np.degrees(hist_th[last, j].max()):.2f} 度、 左端 {np.degrees(hist_th[last, j].min()):.2f} 度")
```

1 度から出発した振り子は押されて振れが大きくなり、10 度から出発した振り子は摩擦で振れが小さくなって、300 秒後にはどちらも右に約 3.7 度、左に約 3.6 度の同じ振れ方に落ち着きます（右向きに通るときだけ押すので、左右が少しだけ違います）。位相空間では、内側からも外側からも、同じ1本の閉じた輪に近づいていきます。押しで1往復に入るエネルギーと、摩擦で出ていくエネルギーがちょうどつり合う輪です。このように、点ではなく閉じた輪がアトラクタになったものを **リミットサイクル** と呼びます。振り子を手で大きく振って動かし始めても、小さく振って動かし始めても、しばらくすると同じ振れ幅に落ち着き、同じ速さで時を刻むのは、このおかげです。ただし、落ち着く振れ幅は押しの強さで決まるので、押しが弱くなる（ぜんまいがほどけてくる）と輪は小さくなります。押しの強さをいつも同じに保つために、おもりで押す時計や、ぜんまいの力をならす仕組みが使われてきました（本物の時計の摩擦はこの模型よりずっと小さく、押し方もいろいろ工夫されています）。

### ブランコ

ブランコも同じです。こぐのをやめると、摩擦で位相空間の点は真下の点（アトラクタ）に吸い込まれていきます。押してもらうと、点は外側の軌道（エネルギーの大きい軌道）に移ります。押す人は、ブランコが自分から離れていく向きに動き出すときに押しますね。ブランコが押す向きに動いているとき（$p_\theta$ と押す向きがそろっているとき）に押すと、エネルギーが増えるからです。動きと逆向きに押すと、反対にエネルギーは減ります。押す力と摩擦がつり合えば、ブランコは同じ振れ幅で揺れ続けます。

### 天気予報

第6回の「実例：天気予報はなぜ2週間先まで当てられないか」で見たとおり、大気の運動はカオスで、初めの観測のわずかな誤差が育ちます。大気は振り子よりずっと複雑ですが、考え方は位相空間の点の集まりと同じです。

今の大気の状態は、観測の誤差の分だけ「このあたり」という幅を持っています。そこで、少しずつ違えた初めの状態をたくさん用意して、それぞれの先を計算する方法があります。これを **アンサンブル予報** と呼び、気象庁の週間天気予報などで使われています。たくさんの予報がまだそろっていれば、その日の予報は当たりやすく、ばらばらに広がっていれば当たりにくい、と分かります。週間天気予報に付いている「信頼度」（A・B・C）は、降水の有無の予報が当たりやすく変わりにくいかを表すもので、数値予報で求めた降水確率や、前日からの予報の変わり方などをもとに決められています（気象庁の解説による）。カオスで予報を長く当てることはできなくても、「どれくらい当たりそうか」は位相空間の点の集まりの広がりから分かるのです。

## リウヴィルとポアンカレ

ジョゼフ・リウヴィル（1809〜1882）はフランスの数学者です。1838 年に、微分方程式の解の集まりについての定理を発表しました（その論文には力学への当てはめは書かれていません）。この回で見た「点の集まりの面積（体積）が変わらない」は、この定理を力学に当てはめたもので、彼の名前で呼ばれています。位相空間の体積が変わらないことを、たくさんの粒子の集まりを扱う統計力学の土台として使ったのは、後のボルツマン（初めはリウヴィルを知らずに自分で証明しました）やギブズです。

アンリ・ポアンカレ（1854〜1912）はフランスの数学者・物理学者です。3つの天体が引き合う運動（三体問題）の研究で、1889 年にスウェーデン国王の懸賞の賞を受けました。その研究と、それに続く『天体力学の新しい方法』（全3巻、1892〜1899 年）の中で、軌道を時間の式として解く代わりに、位相空間の中での軌道の形を調べるという見方を進め、この回の断面の方法も使いました。三体問題の中に、とても複雑な（いまでいうカオスの）運動があることに気づいたのも、この研究の中でした。

## 例題

### 例題1

「ばねの軌道は楕円で、面積がエネルギーと周期を表す」の節のやり方で、質量 $m = 2$ kg、ばね定数 $k = 50$ N/m のばねを、0.2 m 引っ張って静かに放したときの軌道の面積を求めましょう。ベルレ法で1周期を 1000 歩で解いた点を `polygon_area` に渡し、$2\pi E/\omega$ と比べます（`spring_force` は $k$ を変えたものを新しく作りましょう）。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。ばねの周期 T と、引っ張って放したときのエネルギー E は、m、k、振れ幅からどう計算しますか。」

### 例題2

振り子（$m = 1$ kg、$\ell = 1$ m）を真下（$\theta = 0$）から、角運動量 $p_\theta$ で押し出します。

1. セパラトリクスに乗る（ちょうど真上で止まる）$p_\theta$ を、エネルギーの式 $\dfrac{p_\theta^2}{2m\ell^2} - mg\ell = mg\ell$ から求めましょう
2. その値の 0.99 倍と 1.01 倍で押し出した2つの運動を `solve_ivp` で 10 秒解き、相図に描きましょう。どちらが振れて、どちらが回りますか

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。solve_ivp の答え sol から、θ と p_θ の時間の列を取り出すにはどう書けばよいですか。」

### 例題3

摩擦のある振り子の節で、点の集まりの代わりに、ばね（$m = 0.5$ kg、$k = 20$ N/m）に摩擦 $-\gamma p$（$\gamma = 1.0$ /s）を加えた運動 $\dot{q} = p/m$、$\dot{p} = -kq - \gamma p$ で、点の集まりの面積が $e^{-\gamma t}$ で減ることを確かめましょう。点の集まりは「刻みを変えると面積はどう変わるか」の節の `q_b0`、`p_b0` を使い、`solve_ivp` で $t = 0, 1, 2, 3$ s の面積を求めます。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。2000 個の点のばねをまとめて solve_ivp で解くとき、状態の配列と、変わり方を返す関数はどう作ればよいですか。」

### 例題4

振り子（$m = 1$ kg、$\ell = 1$ m）で、「周期は、軌道の面積をエネルギーで微分したもの」$T = dA/dE$ を確かめます。エネルギー $E$（$-mg\ell < E < mg\ell$）の軌道の面積は、上半分（$p_\theta > 0$）と下半分が同じ形なので

$$
A(E) = 2\int_{-\theta_0}^{\theta_0} \sqrt{2m\ell^2\left(E + mg\ell\cos\theta\right)}\;d\theta \qquad (\theta_0 \text{ は } E + mg\ell\cos\theta_0 = 0 \text{ となる角度})
$$

です。振れ幅 90 度の軌道（$E = 0$）で、$E$ を $\pm 10^{-4}$ J だけ変えた2つの面積の差から $dA/dE$ を求め、「振り子の相図」の節の表の 90 度の周期と比べましょう。積分は `scipy.integrate.quad` で計算できます（`quad(関数, 下端, 上端)` は、積分の値と誤差の見積もりの2つを返します）。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。E + mgℓ cos θ0 = 0 となる θ0 を、NumPy で求めるにはどう書けばよいですか。」

## この回のポイント

- 位置 $q$ と運動量 $p$ の平面（位相空間）では、状態は1点で、運動はハミルトンの方程式の矢印に沿った軌道になり、軌道は交わらない。ばねの軌道は面積 $2\pi E/\omega$ の楕円、振り子の相図は振れる・回る・セパラトリクスに分かれ、周期は $T = dA/dE$
- リウヴィルの定理：ハミルトンの方程式で動く点の集まりは、形は変わっても面積（体積）が変わらない。オイラー法の1歩は面積を $1 + (\omega\Delta t)^2$ 倍にするが、シンプレクティックな解き方は面積をぴったり保つ。摩擦があると面積は縮み、軌道はアトラクタ（点やリミットサイクル）に吸い込まれる
- ポアンカレ断面では、規則正しい運動は曲線に、カオスは一面に散らばる点になる

## 解答

### 例題1の解答

```python
m1, k1, a1 = 2.0, 50.0, 0.2                      # 質量 [kg]、ばね定数 [N/m]、振れ幅 [m]
w1 = np.sqrt(k1 / m1)
T1 = 2 * np.pi / w1
force1 = lambda q_: -k1 * q_
qs1, ps1 = integrate(leapfrog_step, force1, a1, 0.0, m1, T1 / 1000, 1000)
E1 = 0.5 * k1 * a1**2
print(f"周期 {T1:.4f} s、 エネルギー {E1:.3f} J")
print(f"軌道の面積 = {polygon_area(qs1[:-1], ps1[:-1]):.5f} J·s、 2πE/ω = {2 * np.pi * E1 / w1:.5f} J·s")
```

$\omega = \sqrt{50/2} = 5$ rad/s、周期 1.2566 s、エネルギー $\frac{1}{2} \times 50 \times 0.2^2 = 1$ J なので、$2\pi E/\omega = 2\pi/5 \approx 1.25664$ J·s で、軌道の面積 1.25662 J·s と上から5桁（1.2566）までそろいます。楕円の横の半径は 0.2 m、縦の半径は $\sqrt{2mE} = 2$ kg·m/s で、$\pi \times 0.2 \times 2$ とも同じです。面積 ÷ エネルギーが周期 1.2566 s になっていることも確かめられます。

### 例題2の解答

```python
p_sep = np.sqrt(4 * I_p * m_p * g * ell_p)       # p^2/(2mℓ^2) = 2mgℓ から
print(f"セパラトリクスに乗る角運動量 = {p_sep:.4f} kg·m²/s")

plt.figure(figsize=(9, 5))
plt.contour(th_g, p_g, H_g, levels=[E_sep], colors="crimson", linewidths=1.5)
for factor in [0.99, 1.01]:
    sol = solve_ivp(pend_rhs, [0, 10], [0.0, factor * p_sep], t_eval=np.linspace(0, 10, 2001),
                    rtol=1e-10, atol=1e-12)
    plt.plot(sol.y[0], sol.y[1], label=f"{factor} 倍で押し出す")
plt.xlabel("角度 θ [rad]")
plt.ylabel("角運動量 $p_\\theta$ [kg·m²/s]")
plt.legend()
plt.grid(True)
plt.show()
```

1. $\dfrac{p_\theta^2}{2m\ell^2} = 2mg\ell$ から $p_\theta = 2m\ell\sqrt{g\ell} \approx 6.263$ kg·m²/s です。単位は kg·m·√(m/s²·m) = kg·m²/s で、角運動量の単位です。真下での速さにすると $2\sqrt{g\ell} \approx 6.26$ m/s で、高さ $2\ell$ まで上がるのに必要な速さ（$\frac{1}{2}v^2 = g \cdot 2\ell$）です
2. 0.99 倍では、真上の手前で引き返し、セパラトリクスのすぐ内側の閉じた線（振れ）をたどります。1.01 倍では、真上をぎりぎり越えて回り続け、セパラトリクスのすぐ外側の波打つ線をたどります。押す強さがたった 2 % 違うだけで、運動の種類が変わります。どちらも真上の近くでとてもゆっくりになるので、10 秒のあいだに振れや回転は数回しか起きません

### 例題3の解答

```python
gamma3 = 1.0                                    # [1/s]

def damped_spring_rhs(t_, s):
    """摩擦のあるばねをまとめて動かす。s = [q をすべて, p をすべて]"""
    q_, p_ = s[:n_b], s[n_b:]
    return np.concatenate([p_ / m_s, -k_s * q_ - gamma3 * p_])

t3 = [0, 1, 2, 3]
sol3 = solve_ivp(damped_spring_rhs, [0, 3], np.concatenate([q_b0, p_b0]), t_eval=t3, rtol=1e-10, atol=1e-13)
for i, t_ in enumerate(t3):
    ratio = polygon_area(sol3.y[:n_b, i], sol3.y[n_b:, i]) / A_b0
    print(f"t = {t_} s：面積の比 {ratio:.5f}、 e^(−γt) = {np.exp(-gamma3 * t_):.5f}")
```

面積の比は 1、0.36788、0.13534、0.04979 と、$e^{-\gamma t}$ の値とそろいます。$\dfrac{\partial \dot{q}}{\partial q} + \dfrac{\partial \dot{p}}{\partial p} = 0 + (-\gamma) = -\gamma$ だからです。ばねの力の部分（$-kq$）は面積を変えず、摩擦の部分だけが面積を縮めます。

### 例題4の解答

```python
from scipy.integrate import quad

def orbit_area(E):
    """振り子のエネルギー E [J] の軌道（振れ）の面積 [J·s]"""
    th0 = np.arccos(-E / (m_p * g * ell_p))                       # 端の角度
    integrand = lambda th_: np.sqrt(np.maximum(2 * I_p * (E + m_p * g * ell_p * np.cos(th_)), 0.0))
    value, _ = quad(integrand, -th0, th0)
    return 2 * value

dE = 1e-4
T_from_area = (orbit_area(0.0 + dE) - orbit_area(0.0 - dE)) / (2 * dE)
T_90 = 4 * np.sqrt(ell_p / g) * ellipk(np.sin(np.radians(90) / 2)**2)
print(f"振れ幅 90 度の軌道の面積 = {orbit_area(0.0):.4f} J·s")
print(f"dA/dE = {T_from_area:.5f} s、 周期（楕円積分の式）= {T_90:.5f} s")
```

$dA/dE \approx 2.36825$ s で、表の 90 度の周期 2.36825 s と一致します。振れ幅 90 度の軌道の面積は約 21.2 J·s です。$E$ を 0 から $mg\ell$ に近づけて同じ計算をすると、$dA/dE$ はどんどん大きくなり、セパラトリクスで周期が無限に長くなることが、面積の増え方からも分かります（`np.maximum(..., 0.0)` は、端の近くで丸めの誤差のために根号の中がわずかに負になるのを防ぐためのものです）。

次の回：第10回「量子力学と統計力学へのつながり」
