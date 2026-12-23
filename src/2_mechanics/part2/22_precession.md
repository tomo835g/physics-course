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

# 教材2「力学」第2部 第22回　こまの首振り（歳差運動：トルクが角運動量の向きを変える。難しいので飛ばしてもよい）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/2_mechanics/part2/22_precession.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

**この回は難しいので、飛ばしてもかまいません。** 第23回「通してやってみる」は、この回を読まなくても進められるように書いてあります。ベクトルで考える所が多いので、外積に自信がないときは、先に第1部 第14回「物を回そうとする働き（トルク）と角運動量の保存（数学：外積）」を見直してください。

## この回でできるようになること

- 角運動量の式 $d\vec L/dt = \vec\tau$ を、「$\vec\tau$ は $\vec L$ を、$\vec\tau$ の向きへ変えていく」と読める。回っているこまでは、重力のトルクが $\vec L$ の大きさを変えずに向きだけを変えるので、こまの軸が円を描いて首を振る（歳差運動）ことを説明できる
- 速く回るこま（ジャイロの近似）で、歳差の角速度 $\Omega = mgr/(I\omega)$ を導き、傾きによらないこと、回転が速いほど遅くなることを数で確かめられる。おもちゃのこまの $\Omega$ を見積もれる
- $d\vec L/dt = \vec\tau$ を、刻みを区切って数値で解いて、$\vec L$ の先端が円を描くのを確かめ、刻みを変えると答えがどうなるかを説明できる。この近似が使える範囲と、崩れたときに起こること（章動、倒れる）を、ことばで言える

## 先に済ませておく回

第1部 第14回「物を回そうとする働き（トルク）と角運動量の保存（数学：外積）」（$\vec\tau = \vec r\times\vec F$、$d\vec L/dt = \vec\tau$、右ねじの向き）、第1部 第12回「円運動と向心力」（速さを変えずに向きだけを変える力）、第20回「物体の回りにくさ（慣性モーメント）」（$I$ と $L = I\omega$）。第1部 第6回「運動方程式をコンピュータで解く」の、刻みを区切って少しずつ進める計算（オイラー法）も使います。第21回「滑らずに転がる運動（坂を転がる球と円柱）」は読まなくても進められます。

## 回っているこまは、なぜ倒れないのか

こまを、回さずに、先端を床につけて斜めに立てようとしても、すぐに倒れます。ところが、**勢いよく回すと**、斜めのまま倒れず、軸がゆっくり円を描くように首を振ります。倒れる向きに重力が働き続けているのに、なぜ倒れないのでしょうか。しかも、よく見ると、軸が動く向きは、「倒れる向き」ではなく、**それに直角な横向き**です。

この回の答えを先に言います。

- 重力は、こまを回すトルクを出す。トルクは、角運動量 $\vec L$ を、**トルクの向きへ**変えていく（$d\vec L/dt = \vec\tau$）
- 回っていないこまは $\vec L = \vec 0$ なので、トルクの向きに $\vec L$ が育ち、そのまま倒れる
- 回っているこまは、大きな $\vec L$ が軸の向きにある。重力のトルクは $\vec L$ に垂直で、$\vec L$ の大きさは変えず、**向きだけ**を少しずつ横へ変える。これが首振りになる

円運動では、速さと垂直な向きに力が働くと、速さは変わらず、向きだけが変わりました（第1部 第12回）。それと同じ形の話が、速度の代わりに角運動量で起こります。

```python
!pip install matplotlib-fontja
```

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib_fontja
import sympy as sp
from scipy.integrate import solve_ivp

g = 9.8   # 重力加速度 [m/s^2]（高校でよく使う値）
```

## 復習：$d\vec L/dt = \vec\tau$ は、$\vec L$ の変わる向きを決める

第1部 第14回で、原点のまわりの角運動量 $\vec L$ と、トルク $\vec\tau = \vec r\times\vec F$ について、次の式を導きました。

$$\frac{d\vec L}{dt} = \vec\tau$$

第14回で導いたのは1つの質点についての式ですが、こまのように粒子がたくさん集まった物体でも、粒子ごとの式を足し合わせると、粒子どうしが押し合い引き合う力（内力）のトルクは打ち消し合い（内力が2つの粒子を結ぶ線に沿うとき）、外から働く力のトルクだけが残って、同じ形の式が成り立ちます（この回では結果だけ使います）。運動量の式 $d\vec p/dt = \vec F$ と同じ形です。「力は、運動量を、**力の向きへ**変える」のと同じで、「トルクは、角運動量を、**トルクの向きへ**変える」のです。短い時間 $\Delta t$ では、$\vec L$ は $\Delta\vec L = \vec\tau\,\Delta t$ だけ変わります。$\vec\tau$ は、右ねじを回して進む向きで表す約束でした（第14回）。ここで大事なのは、**$\vec\tau$ の向きと、物が倒れる向きは別のもの**だということです。倒れる向きに回そうとするトルクは、その回転軸の向き（倒れる向きと直角な水平方向）を向きます。

この回では、物体が1点（こまの先端）で床に支えられ、その点が動かないものとします。$\vec L$ と $\vec\tau$ は、すべてその点のまわりで測ります。支える力（垂直抗力と摩擦）は、その点に働くので、点のまわりのトルクを出しません。トルクを出すのは重力だけです。床の摩擦は、先端が横にすべらないように止める力としては働きますが、先端がこすれて自転を遅くする効果は小さいので、ここでは無視します。

## 速く回るこま：$\vec L$ は軸の向き（ジャイロの近似）

こまは、軸（対称軸）のまわりに対称な形をしています。軸のまわりの慣性モーメントを $I$、軸のまわりの回転（自転）の角速度を $\omega$ とします。自転の角運動量は、大きさ $I\omega$ で、向きは軸の向きです。軸の向きを、向きだけを表す長さ $1$ のベクトル（単位ベクトル）$\hat e$ で書くと、$\omega > 0$ のとき（軸の先から見て反時計回りに回るとき）

$$\vec L \approx I\omega\,\hat e$$

です。ただし、軸そのものが首を振って動くと、その動きの分の角運動量も少し加わります。それは、軸の首振りの角速度を $\Omega$ とすると、おおよそ $\Omega$ に比例する量（軸に垂直な軸のまわりの慣性モーメントを $I_1$ として、$I_1\Omega\sin\theta$ くらい。$\theta$ は後で出てくる軸の傾き）です。こまでは $I_1$ と $I$ が同じくらいの大きさなので、自転の分 $I\omega$ に比べると、**$\Omega \ll \omega$（首振りが自転よりずっとゆっくり）のとき**無視できます。つまり、

> **ジャイロの近似**：速く回るこま（$\Omega \ll \omega$）では、$\vec L$ は軸の向きを向いているとみなす

ことにします。これは近似です。後で、どのくらい速く回れば使えるのかを数で見ます。

## 重力のトルクは $\vec L$ に垂直：大きさは変えず、向きだけを変える

こまの先端（床につく点）を原点にとり、鉛直上向きを $z$ 軸にします。軸は $z$ 軸から角度 $\theta$ だけ傾いています。質量 $m$ のこまの重心は、軸の上で、先端から距離 $r$ の所にあります。重心の位置は $r\hat e$、重力は $-mg\,\hat z$（$\hat z$ は $z$ 向きの単位ベクトル）です。重力のトルクは

$$\vec\tau = (r\hat e)\times(-mg\hat z) = -mgr\,(\hat e\times\hat z)$$

です。外積は、両方のベクトルに垂直なので、$\vec\tau$ は軸 $\hat e$ にも、鉛直方向 $\hat z$ にも垂直で、**水平**です。大きさは $|\vec\tau| = mgr\sin\theta$ です。

$\vec L \approx I\omega\hat e$ は軸の向きなので、$\vec\tau$ は $\vec L$ に垂直です。短い時間 $\Delta t$ で、$\vec L$ に $\vec\tau\Delta t$ が足されます。垂直な向きに足すと、大きさはほとんど変わらず（変わるのは $\Delta t^2$ の程度）、向きだけが変わります。円運動で、速さと垂直な力が、速さを変えずに向きだけを変えるのと同じです。しかも $\vec\tau$ は水平なので、$\vec L$ の先端は**水平に動く**ことになります。倒れる（$\theta$ が増える）のではなく、**横へまわる**のです。

向きを確かめましょう。軸が $x$ 軸の側に傾いているとき（$\hat e = (\sin\theta, 0, \cos\theta)$）、$\vec\tau = mgr\sin\theta\,(0, 1, 0)$ で、$+y$ 向きです。$\vec L$ は、$+x$ に寄った所から $+y$ のほうへ動きます。上から見ると**反時計回り**で、これは自転と同じ向き（軸の先から見て反時計回り）です。

## 歳差の角速度 $\Omega = mgr/(I\omega)$

軸の向きを、真上から見た角度 $\varphi$（$x$ 軸から反時計回りに測る）で表すと、$\hat e = (\sin\theta\cos\varphi,\ \sin\theta\sin\varphi,\ \cos\theta)$ です。$\theta$ は一定のまま $\varphi$ だけが変わると考えます。$\vec L = L\hat e$（$L = I\omega$）を時間で微分すると、$\Omega = d\varphi/dt$ として、

$$\frac{d\vec L}{dt} = L\sin\theta\,\Omega\,(-\sin\varphi,\ \cos\varphi,\ 0)$$

です。一方、トルクを成分で書くと

$$\vec\tau = mgr\sin\theta\,(-\sin\varphi,\ \cos\varphi,\ 0)$$

です。どちらも水平で、向きが同じ形になっています。$d\vec L/dt = \vec\tau$ の大きさを比べると、$L\sin\theta\,\Omega = mgr\sin\theta$ なので、両辺の $\sin\theta$ が消えて

$$\boxed{\Omega = \frac{mgr}{L} = \frac{mgr}{I\omega}}$$

です。**$\theta$ に依らない**（近似の範囲で）ことが分かります。単位は、$\mathrm{kg\cdot m/s^2\cdot m}$ を $\mathrm{kg\,m^2/s}$ で割ると $\mathrm{1/s}$ で、角速度の単位 $\mathrm{rad/s}$ と合います。この動きを、**歳差運動**といいます。式が言っていることは次のとおりです。

- 重いほど、重心が先端から遠いほど、$\Omega$ は大きい（トルクが大きい）
- $I\omega$（角運動量）が大きいほど、$\Omega$ は**小さい**。速く回るこまほど、ゆっくり首を振る。$\vec L$ が大きいと、同じトルクでは向きが変わりにくいからです
- 回転を止めると（$\omega \to 0$）、$\Omega \to \infty$ になるように見えますが、それは近似が成り立たなくなる範囲です（後の節）

SymPy で、$d\vec L/dt = \vec\tau$ から $\Omega$ が出ることを確かめます。

```python
t = sp.symbols("t")
L, th, m, r, gg = sp.symbols("L theta m r g", positive=True)
phi = sp.Function("phi")(t)
Om = sp.symbols("Omega")

e = sp.Matrix([sp.sin(th) * sp.cos(phi), sp.sin(th) * sp.sin(phi), sp.cos(th)])   # 軸の向き（単位ベクトル）
dL_dt = (L * e).diff(t)                                                       # L の時間変化（L, theta は一定）
tau = (r * e).cross(sp.Matrix([0, 0, -m * gg]))                                # 重力のトルク r x F

diff_vec = (dL_dt - tau).subs(phi.diff(t), Om)                                 # d phi/dt を Omega と書く
print("dL/dt - tau =", [sp.simplify(c) for c in diff_vec])
print("Omega =", sp.solve(sp.simplify(diff_vec[0] / (-sp.sin(phi))), Om))
```

$x$ 成分と $y$ 成分が $(mgr - L\Omega)\sin\theta\times(\ldots)$ の形になり、$z$ 成分は $0$ です。$\Omega = mgr/L$ のとき、$d\vec L/dt = \vec\tau$ が成り立つことが、確かめられました。

## おもちゃのこまで見積もる

おもちゃのこまを、次のような値で考えます（見やすいように決めた仮の値です）。質量 $m = 0.050\ \mathrm{kg}$、軸のまわりの慣性モーメントは、半径 $R = 0.030\ \mathrm{m}$ の一様な円板とみなして $I = \frac12mR^2$（第20回）、重心は先端から $r = 0.020\ \mathrm{m}$ の所、回転は毎秒 $25$ 回転（$f = 25\ \mathrm{Hz}$、$\omega = 2\pi f$）とします。

```python
m_top = 0.050           # こまの質量 [kg]（仮の値）
R_top = 0.030           # 円板の半径 [m]（仮の値）
r_top = 0.020           # 先端から重心までの距離 [m]（仮の値）
f_top = 25.0            # 自転の回転数 [回転/s]（仮の値）

I_top = 0.5 * m_top * R_top**2          # 軸のまわりの慣性モーメント [kg m^2]
omega_top = 2 * np.pi * f_top           # 自転の角速度 [rad/s]
Omega_top = m_top * g * r_top / (I_top * omega_top)

print(f"I = {I_top:.3e} kg m^2、omega = {omega_top:.1f} rad/s、L = I omega = {I_top * omega_top:.3e} kg m^2/s")
print(f"歳差の角速度 Omega = {Omega_top:.2f} rad/s（{Omega_top / (2 * np.pi):.2f} 回転/s）")
print(f"首を1周するのにかかる時間 = {2 * np.pi / Omega_top:.2f} s")
print(f"Omega / omega = {Omega_top / omega_top:.3f}（1 よりずっと小さいか）")
```

自転は毎秒 $25$ 回転なのに、首振りは約 $2.3$ 秒で1周です（約 $0.44$ 回転/s）。$\Omega/\omega \approx 0.018$ で、$\Omega \ll \omega$ が成り立っています。回転が $2$ 倍速ければ、首振りは $2$ 倍ゆっくりになり、重心が先端から $2$ 倍遠ければ、$2$ 倍速く首を振ります。実際のこまの動きと、感覚が合うでしょうか。

### やってみよう

`f_top` を $50$、$12.5$ に変えて、首を1周する時間がどう変わるか、確かめましょう。`m_top` を $2$ 倍にしたときはどうでしょうか（$I$ も $m$ に比例することに注意）。式 $\Omega = mgr/(I\omega)$ から、変わり方を先に予想してください。

## 数値で見る：$d\vec L/dt = \vec\tau$ を時間で進める

ジャイロの近似のもとで、$d\vec L/dt = \vec\tau$ を、第1部 第6回のオイラー法で、刻み $\Delta t$ ごとに進めてみます。

- 軸の向き：$\hat e = \vec L/|\vec L|$（ジャイロの近似）
- トルク：$\vec\tau = r\hat e\times(-mg\hat z)$
- 1歩の更新：$\vec L \leftarrow \vec L + \vec\tau\,\Delta t$

初めに、軸を $\theta_0 = 45^\circ$ に傾け、$\vec L = I\omega\hat e$ とします。このモデルでは、軸は初めから歳差の速さで動いていることになるので（$\vec L$ だけが状態で、速さを別に決めない）、「手を離した直後の最初の揺れ」（後の章動）は含みません。

```python
def simulate_L(theta0, I, omega, m, r, T, dt):
    """ジャイロの近似で dL/dt = tau をオイラー法で進める。L の時系列 (N+1, 3) を返す"""
    n = int(round(T / dt))
    Ls = np.zeros((n + 1, 3))
    Ls[0] = I * omega * np.array([np.sin(theta0), 0.0, np.cos(theta0)])
    for k in range(n):
        Lk = Ls[k]
        e_hat = Lk / np.linalg.norm(Lk)                         # 軸の向き（ジャイロの近似）
        tau = np.cross(r * e_hat, np.array([0.0, 0.0, -m * g]))  # 重力のトルク [N m]
        Ls[k + 1] = Lk + tau * dt                                  # オイラー法の1歩
    return Ls

T_sim = 5.0                  # 計算する時間 [s]
theta0 = np.radians(45.0)
L0 = I_top * omega_top
results = {}
for dt in [0.1, 0.01, 0.001]:
    Ls = simulate_L(theta0, I_top, omega_top, m_top, r_top, T_sim, dt)
    results[dt] = Ls
    ts = np.arange(len(Ls)) * dt
    phi_end = np.unwrap(np.arctan2(Ls[:, 1], Ls[:, 0]))[-1]       # 真上から見た向きの角度 [rad]
    print(f"dt = {dt:5.3f} s：|L|/L0 = {np.linalg.norm(Ls[-1]) / L0:.3f}、"
          f"回った角度 = {phi_end:.2f} rad（式 Omega T = {Omega_top * T_sim:.2f} rad）、"
          f"傾き = {np.degrees(np.arccos(Ls[-1, 2] / np.linalg.norm(Ls[-1]))):.1f} 度")
```

刻みが $0.001\ \mathrm{s}$ なら、$|\vec L|$ はほとんど変わらず、回った角度も式の値 $\Omega T$ に近くなります。刻みが $0.1\ \mathrm{s}$ だと、**$|\vec L|$ が大きくなってしまい**、先端が円ではなく、外へふくらむ渦巻きを描きます。オイラー法は、毎回、$\vec L$ に垂直な向きにまっすぐ進む（円の接線に沿って進む）ので、そのたびに円の外へ少しはみ出して、大きさが増えるからです。本物の $\vec L$ は大きさが一定です。また、刻みが粗いと、回る角度が式より少なくなり（上の出力の「回った角度」）、傾きも少しずつ大きくなっていきます（トルクは水平なので、オイラー法では $\vec L$ の $z$ 成分は変わらず、水平な成分だけが増えるため）。

```python
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
ax = axes[0]
for dt, Ls in results.items():
    ax.plot(Ls[:, 0] / L0, Ls[:, 1] / L0, label=f"オイラー法 dt = {dt} s")
a_ = np.linspace(0, 2 * np.pi, 200)
ax.plot(np.sin(theta0) * np.cos(a_), np.sin(theta0) * np.sin(a_), "k:", lw=1, label="本当の円")
ax.set_xlabel("L の x 成分 / L0")
ax.set_ylabel("L の y 成分 / L0")
ax.set_aspect("equal")
ax.set_title("真上から見た L の先端")
ax.legend(fontsize=8)

ax = axes[1]
for dt, Ls in results.items():
    ts = np.arange(len(Ls)) * dt
    ax.plot(ts, np.linalg.norm(Ls, axis=1) / L0, label=f"dt = {dt} s")
ax.axhline(1.0, color="k", ls=":", lw=1)
ax.set_xlabel("時間 t [s]")
ax.set_ylabel("|L| / L0（無次元）")
ax.legend()
plt.tight_layout()
plt.show()
```

刻みを $10$ 分の $1$ にすると、$|\vec L|$ のずれも約 $10$ 分の $1$ になります（1次の精度）。刻みの大きさで、結果が大きく変わるのですから、数値の答えは、**刻みを変えて、答えが落ち着くのを確かめてから**信用します。なお、`scipy.integrate.solve_ivp`（刻みを自動で調整して解く関数）を使うと、同じ式を、$|\vec L|$ をほとんど変えずに解けます。

```python
def rhs(t_, L_vec):
    """dL/dt = tau（ジャイロの近似）"""
    e_hat = L_vec / np.linalg.norm(L_vec)
    return np.cross(r_top * e_hat, np.array([0.0, 0.0, -m_top * g]))

L_init = L0 * np.array([np.sin(theta0), 0.0, np.cos(theta0)])
sol = solve_ivp(rhs, (0, T_sim), L_init, rtol=1e-9, atol=1e-12, dense_output=True)
L_end = sol.y[:, -1]
phi_end = np.arctan2(L_end[1], L_end[0])
print(f"solve_ivp：|L|/L0 = {np.linalg.norm(L_end) / L0:.6f}")
print(f"回った角度（0 から 2 pi の範囲に直したもの）= {phi_end % (2 * np.pi):.3f} rad、式 Omega T を同じ範囲に直すと {(Omega_top * T_sim) % (2 * np.pi):.3f} rad")
```

次に、**傾き $\theta$ を変えても $\Omega$ が変わらない**ことと、**$\omega$ を変えると $\Omega \propto 1/\omega$ になる**ことを、数値で確かめます。時刻 $T = 1\ \mathrm{s}$ までの角度の変化から、$\Omega$ を求めます。

```python
dt = 0.0005
T_short = 1.0
print("傾きを変える（omega は一定）")
for deg in [20, 45, 70]:
    Ls = simulate_L(np.radians(deg), I_top, omega_top, m_top, r_top, T_short, dt)
    ph = np.unwrap(np.arctan2(Ls[:, 1], Ls[:, 0]))
    print(f"  theta = {deg:2d} 度：Omega = {(ph[-1] - ph[0]) / T_short:.3f} rad/s（式 {Omega_top:.3f} rad/s）")

print("自転の角速度を変える（theta = 45 度）")
for factor in [0.5, 1.0, 2.0]:
    w_ = omega_top * factor
    Ls = simulate_L(np.radians(45), I_top, w_, m_top, r_top, T_short, dt)
    ph = np.unwrap(np.arctan2(Ls[:, 1], Ls[:, 0]))
    print(f"  omega = {w_:6.1f} rad/s：Omega = {(ph[-1] - ph[0]) / T_short:.3f} rad/s（式 {m_top * g * r_top / (I_top * w_):.3f} rad/s）")
```

どちらも式のとおりです。次の図は、軸の動きを立体で見たものです。

```python
Ls = results[0.001]
e_path = Ls / np.linalg.norm(Ls, axis=1, keepdims=True)     # 軸の向き
r_path = r_top * e_path                                        # 重心の位置 [m]
fig = plt.figure(figsize=(5.5, 5))
ax = fig.add_subplot(projection="3d")
ax.plot(r_path[:, 0] * 100, r_path[:, 1] * 100, r_path[:, 2] * 100, label="重心の軌跡")
k_last = len(e_path) - 1
ax.plot([0, r_path[k_last, 0] * 100], [0, r_path[k_last, 1] * 100], [0, r_path[k_last, 2] * 100], "r-o", label="軸（最後の時刻）")
ax.set_xlabel("x [cm]")
ax.set_ylabel("y [cm]")
ax.set_zlabel("z [cm]")
ax.set_zlim(0, 2.5)
ax.legend()
plt.show()
```

重心は、先端の真上から少し離れた水平な円の上を、反時計回りに回っています。軸は、円すいの面をなぞっています。

### やってみよう

`simulate_L` を呼ぶ `theta0` を `np.radians(10)` や `np.radians(80)` に変えて、`T_sim` までの $|\vec L|/L_0$ と回った角度を見てみましょう。傾きによって、オイラー法の $|\vec L|$ のずれの大きさはどう変わるでしょうか（刻みは $0.01\ \mathrm{s}$ で）。

## 回転が遅いと、近似が崩れる：章動と、倒れること

ここまでの式は、**速く回るこま**の近似でした。近似が崩れると、何が起こるでしょうか。完全な方程式（重い対称こまの運動方程式）は、この回では扱いません。ことばで言います。

1. **章動（しょうどう）**：本物のこまは、手を離した直後に、軸がいきなり歳差の速さで動き出すことはできません。初め、軸は重力に引かれて少し下がり、それから歳差の動きに入ります。その結果、軸が首を振りながら、**上下に小さく揺れる**動きが重なります。これを章動といいます。回転が速いほど、揺れは小さく速くなり、目立たなくなります。摩擦などで揺れは次第に収まります
2. **ゆっくり回るこま**：$\Omega$ が $\omega$ に近づくと、軸の動きによる角運動量が無視できなくなり、$\Omega = mgr/(I\omega)$ からのずれが大きくなり、章動も大きくなります
3. **倒れる**：回転が遅すぎると、一定の傾きを保つ首振りが存在しなくなり、軸は大きく下がって、実際のこまは床に倒れます。教科書にある結果では、軸方向の角速度成分を $\omega_3$（首振りがゆっくりなら、自転の角速度 $\omega$ とほぼ同じ）とし、先端のまわりの、軸に垂直な軸についての慣性モーメントを $I_1$ とすると、一定の傾き $\theta$ を保つ歳差運動（ただし $\theta < 90^\circ$）が起こるための条件は、$I^2\omega_3^2 \ge 4I_1mgr\cos\theta$ です。この回では、導きません

もう一つ大事なのは、**摩擦で $\omega$ がだんだん遅くなる**ことです。$\Omega = mgr/(I\omega)$ なので、回転が遅くなるほど、首振りが**速く**なり、振れも大きくなって、最後に倒れます。こまの回りが弱ってくると、首振りが大きくなってから倒れる、という経験と合っています。

近似がどのくらい良いのかを、数で見ておきます。上のおもちゃのこまで、傾き $\theta = 30^\circ$ として、教科書にある一定の傾きの歳差運動の条件（結果だけ使います）

$$mgr = \Omega\,(I\omega_3 - I_1\Omega\cos\theta)$$

から、$\Omega$ について解いた「遅いほうの解」$\Omega_{\mathrm{exact}} = \dfrac{I\omega_3 - \sqrt{I^2\omega_3^2 - 4I_1mgr\cos\theta}}{2I_1\cos\theta}$ と、近似 $\Omega_{\mathrm{gyro}} = mgr/(I\omega_3)$ を比べます。$I_1$ は、円板の重心のまわりの、軸に垂直な軸についての慣性モーメント $\frac14mR^2$ に、平行軸の定理（第20回）で $mr^2$ を足したものです。

```python
I1_top = 0.25 * m_top * R_top**2 + m_top * r_top**2        # 先端のまわりの、軸に垂直な軸についての I [kg m^2]
theta_c = np.radians(30.0)
omega_c = np.sqrt(4 * I1_top * m_top * g * r_top * np.cos(theta_c)) / I_top
print(f"歳差運動が存在できる最低の自転の角速度 omega_c = {omega_c:.1f} rad/s（毎秒 {omega_c / (2 * np.pi):.1f} 回転）")

print(" omega3 [rad/s]   Omega_gyro   Omega_exact   Omega_gyro / Omega_exact")
for w3 in [50.0, 60.0, 80.0, 120.0, 160.0, 300.0]:
    disc = (I_top * w3)**2 - 4 * I1_top * m_top * g * r_top * np.cos(theta_c)
    Om_gyro = m_top * g * r_top / (I_top * w3)
    Om_exact = (I_top * w3 - np.sqrt(disc)) / (2 * I1_top * np.cos(theta_c))
    print(f"   {w3:7.1f}        {Om_gyro:7.3f}      {Om_exact:7.3f}        {Om_gyro / Om_exact:6.3f}")
```

毎秒 $25$ 回転（$157\ \mathrm{rad/s}$）なら、近似は正確な値と約 $2\%$ の違いで合います。自転が最低の角速度 $\omega_c \approx 46\ \mathrm{rad/s}$（毎秒約 $7$ 回転）に近づくほど、近似は大きくずれ、$\omega_c$ より遅いと、この計算の平方根の中が負になり、一定の傾きの歳差運動は存在しません。近似が使えるのは、$\omega$ が $\omega_c$ よりずっと大きい（目安として数倍以上）ときです。

## 実例：自転車は、走っていると倒れにくいのはなぜか

回る車輪はジャイロ（回転する物体）なので、「走っている自転車が倒れにくいのは、車輪の歳差のおかげ」という説明を聞くことがあります。確かに、車輪を傾けようとすると、$\vec L$ がハンドルの向きを変える側へ動こうとする、歳差のような効果は**あります**。しかし、それだけで倒れにくさを説明するのは、**不十分**です。

大きさを見積もってみます（見やすいように決めた仮の値です）。自転車の車輪1つを、質量 $2\ \mathrm{kg}$、半径 $0.34\ \mathrm{m}$ の輪（$I = mR^2$、同じ質量なら、輪は $I$ が最大の形なので、多めの見積もり）とし、速さ $5\ \mathrm{m/s}$（時速 $18\ \mathrm{km}$）で走るとします。人と自転車を合わせた質量 $80\ \mathrm{kg}$、重心の高さ $1\ \mathrm{m}$ で、$5^\circ$ だけ傾いたとします。

```python
m_w, R_w = 2.0, 0.34            # 車輪の質量 [kg]、半径 [m]（仮の値）
v_bike = 5.0                    # 走る速さ [m/s]
I_w = m_w * R_w**2              # 輪とみなした I [kg m^2]
L_w = I_w * (v_bike / R_w)      # 車輪1つの角運動量の大きさ L = I omega [kg m^2/s]、omega = v/R
L_two = 2 * L_w                 # 前後の車輪

M_bike, h_G = 80.0, 1.0         # 人と自転車の質量 [kg]、重心の高さ [m]（仮の値）
lean = np.radians(5.0)
tau_lean = M_bike * g * h_G * np.sin(lean)     # 傾いた分の重力のトルク（接地線のまわり）[N m]

print(f"車輪2つの L = {L_two:.1f} kg m^2/s")
print(f"傾き 5 度の重力のトルク = {tau_lean:.0f} N m")
print(f"このトルクを、車輪の歳差だけで受けるのに必要なハンドルを切る角速度 = tau / L = {tau_lean / L_two:.0f} rad/s"
      f"（毎秒 {tau_lean / L_two / (2 * np.pi):.1f} 回転）")
```

$5^\circ$ 傾いただけでも、重力のトルクは約 $68\ \mathrm{N\cdot m}$ になります。車輪の $\vec L$ は、2つ合わせても約 $7\ \mathrm{kg\,m^2/s}$ しかなく、これが働くには、$\vec L$ を毎秒 $10\ \mathrm{rad}$（約 1.6 回転）の速さで動かす必要があります。これは、現実のハンドルの動きとは、かけ離れています。つまり、**車輪の角運動量だけでは、傾きを支えるには小さすぎる**のです。

実験でも確かめられています。D. E. H. Jones は、1970年に、前輪のそばに、地面に触れない2つ目の前輪を付けて逆向きに回し、ジャイロの効果を打ち消した自転車を作り、それでも乗れることを示しました（Physics Today 誌）。また、J. D. G. Kooijman らは、2011年に、ジャイロの効果をほぼ無くし、前輪の接地点がハンドルの軸の延長線より後ろになる配置（キャスター効果。トレールともいう）も無くした設計の、人の乗らない自転車でも、ある速さの範囲では、押して走らせると自分で安定して走ることを示しました（Science 誌）。人が乗らずに自転車が安定に走るのは、車体が傾くと前輪がその側へ切れる、という連動があるからで、それを生むのは、ハンドルまわりの形（キャスター効果）、前の部分の重心の位置、車輪のジャイロの効果、速さなどの組み合わせです。どれか1つだけで決まるものではなく、複雑な話です。そして、人が乗っているときは、人がハンドルを切って、バランスを取る動作が、大きな役割をしています。車輪の歳差は、それに加わるものの1つにすぎません。

## 実例：地球の自転軸の歳差（約2万6千年）

地球の自転軸も、こまのように首を振っています。軸は、公転面（黄道面）の垂線に対して、約 $23.4^\circ$ 傾いています。この軸の向きが、約 $25800$ 年（約2万6千年）かけて、円を描いて一周します。いま北極星はこぐま座のポラリスですが、約1万2千年後には、天の北極は、こと座のベガの近く（数度ほど離れた所）に来ます。

こまとの違いは、地球が**球ではなく、赤道のあたりが少しふくらんだ形**（自転の遠心力のため）をしていることです。月と太陽の引力は、そのふくらみの近い側を強く、遠い側を弱く引くので（潮汐力）、ふくらみを公転面に引き寄せるようなトルクを出します。このトルクで、地球の $\vec L$（自転軸の向き）が首を振るのです。

こまと**逆向き**であることに注意してください。こまの重力のトルクは、傾きを大きくする（倒す）向きでしたが、地球では、潮汐のトルクが、傾きを小さくする向きに働きます。そのため、歳差の向きは、地球の自転（北から見て反時計回り）とは**逆**（北から見て時計回り）です。

大きさの見積もりをします。月または太陽（万有引力定数と質量の積を $GM$、地球からの距離を $a$ とします）が、赤道のふくらみに及ぼすトルクを、1公転で平均すると、地球の自転の角速度 $\omega$、極のまわりの慣性モーメント $C$、赤道面内の軸のまわりの慣性モーメント $A$、軸の傾き $\varepsilon$ について、歳差の角速度は（時間平均した潮汐トルクの結果。導出はこの回では行いません）

$$\Omega = \frac32\,\frac{GM}{a^3}\,\frac{C - A}{C}\,\frac{\cos\varepsilon}{\omega}$$

になることが知られています（天体力学の教科書に載っている結果です。月と太陽の分を足します）。形は $\Omega = (\text{トルク})/(L\sin\varepsilon)$ で、こまと同じです。

```python
GM_sun, a_sun = 1.32712e20, 1.496e11      # 太陽の GM [m^3/s^2]、地球の公転半径 [m]（天文定数の値）
GM_moon, a_moon = 4.9028e12, 3.844e8      # 月の GM [m^3/s^2]、地球からの平均距離 [m]
H_dyn = 0.003273                           # (C - A)/C（力学的扁平率。測定値で約 1/305.5）
eps = np.radians(23.44)                    # 自転軸の傾き（黄道面の垂線に対して）
omega_E = 7.2921e-5                        # 地球の自転の角速度 [rad/s]（恒星日の値）
year = 365.25 * 86400                      # 1年 [s]

def precession_rate(GM, a):
    """1つの天体による歳差の角速度 [rad/s]（時間平均した潮汐トルク）"""
    return 1.5 * GM / a**3 * H_dyn * np.cos(eps) / omega_E

for name, GM, a in [("月", GM_moon, a_moon), ("太陽", GM_sun, a_sun)]:
    Om_ = precession_rate(GM, a)
    print(f"{name}だけ：{Om_ * year * 206265:.1f} 秒角/年、1周 {2 * np.pi / Om_ / year:,.0f} 年")

Om_tot = precession_rate(GM_moon, a_moon) + precession_rate(GM_sun, a_sun)
print(f"合計：{Om_tot * year * 206265:.1f} 秒角/年（1秒角 = 1/3600 度）、1周 {2 * np.pi / Om_tot / year:,.0f} 年")
print(f"月の分の割合 = {precession_rate(GM_moon, a_moon) / Om_tot:.2f}")
```

合計は約 $50.6$ 秒角/年（1周約 $25600$ 年）で、実際の値（約 $50.3$ 秒角/年、約 $25800$ 年）に、約 $1\%$ で近い値が出ます。月の寄与が約 $70\%$（太陽の約2倍）なのは、月が近いからです。潮汐力は距離の3乗に反比例するので、質量が小さくても効きます。この見積もりは、軌道を円とし、月の軌道面が公転面とほぼ同じとし、章動（約18.6年周期の揺れ）などは無視した、大づかみなものです。

地球の $\vec L$ はとても大きく（$C\omega$ は約 $6\times10^{33}\ \mathrm{kg\,m^2/s}$）、トルクは相対的にとても小さいので、首振りは約2万6千年に1周と、とても遅いのです。ここでも、$\Omega = (\text{トルク})/(\text{角運動量})$ の形が効いています。

## 例題

前の2つは値やコードを少し変えるだけの問題、後ろの2つは自分で考えて書くものです。まず自分で考えてから、一番下の解答を見てください。この回で使った `np`、`plt`、`g`、関数 `simulate_L` は、そのまま使えます。

### 問1

質量 $0.040\ \mathrm{kg}$、軸のまわりの慣性モーメント $1.0\times10^{-5}\ \mathrm{kg\,m^2}$、重心が先端から $0.025\ \mathrm{m}$ の所にあるこまを、毎秒 $20$ 回転で回します。(a) 歳差の角速度 $\Omega$（rad/s）と、首を1周する時間を求めましょう。(b) $\Omega/\omega$ を求め、ジャイロの近似が使えそうか判断しましょう。(c) 回転が毎秒 $10$ 回転に落ちると、首を1周する時間はどうなりますか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：

```text
答えは言わずに、ヒントを1つだけください。
こまの歳差の角速度 Omega = m g r / (I omega) に、毎秒 20 回転を入れるとき、omega は rad/s でいくつにしますか。
```

### 問2

上の `simulate_L` を使い、傾き $60^\circ$、刻み $0.002\ \mathrm{s}$ で、おもちゃのこま（`I_top`、`omega_top`、`m_top`、`r_top`）の運動を $T = 2\ \mathrm{s}$ まで進めましょう。そこから $\Omega$ を求めて、式の値と比べ、傾きが $45^\circ$ のときと同じになることを確かめましょう。また、刻みを $0.2\ \mathrm{s}$ にすると、$|\vec L|/L_0$ はどうなりますか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：

```text
答えは言わずに、ヒントを1つだけください。
L のベクトルの先端が水平な円を描くとき、回った角度を、L の x 成分と y 成分から求めるには、どの関数を使いますか（np.unwrap も使いたい）。
```

### 問3

自転車の車輪（質量 $1.5\ \mathrm{kg}$、半径 $0.35\ \mathrm{m}$ の輪とみなす、$I = mR^2$）を、水平な軸の片方の端を手で支えて持ちます。軸の長さは $0.4\ \mathrm{m}$ で、車輪は軸の中央にあるとします（支える点から車輪の重心まで $0.20\ \mathrm{m}$）。車輪を、軸の先から見て反時計回りに、毎秒 $5$ 回転で回します。(a) 歳差の角速度と、1周にかかる時間を求めましょう。(b) 歳差は、上から見て、どちら向きに回りますか。$\vec L$ が $+x$ 向き（水平）として、トルクの向きから考えましょう。(c) この近似は使えますか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：

```text
答えは言わずに、ヒントを1つだけください。
軸が水平（theta = 90 度）のとき、重力のトルクの向きは、外積 r x F から、どう決まりますか。r は軸の向き、F は鉛直下向きです。
```

### 問4

おもちゃのこま（上のもの。$\theta = 30^\circ$）の回転が、摩擦のために、$\omega(t) = \omega_0\,e^{-t/T_f}$（$\omega_0$ は毎秒 $25$ 回転の角速度、$T_f = 40\ \mathrm{s}$ とします。見やすいように決めた仮の値）のように減っていくとします。(a) ジャイロの近似で、歳差の角速度 $\Omega(t)$ はどう変わりますか。(b) $\omega$ が、歳差運動の存在できる最低の角速度 $\omega_c$（上の節の値）まで下がるのは、何秒後ですか。そのときの $\Omega/\omega$ はいくつですか。ジャイロの近似は、そのときまだ信用できますか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：

```text
答えは言わずに、ヒントを1つだけください。
omega(t) = omega0 exp(-t/T_f) が omega_c になる時刻を、対数を使って出すには、どう式を変形しますか。
```

## この回のポイント

- 角運動量は、トルクの向きへ変わる（$d\vec L/dt = \vec\tau$）。速く回るこまでは、重力のトルクは $\vec L$ に垂直なので、$\vec L$ の大きさは変えず、向きだけを水平に回す。これが歳差運動で、$\Omega = mgr/(I\omega)$（傾きによらない、速く回るほど遅い）
- この式は、$\Omega \ll \omega$ のときだけ成り立つ近似（ジャイロの近似）。回転が遅いと、章動（揺れ）が大きくなり、最後は倒れる。数値で解くときは、刻みを変えて答えが落ち着くか確かめる
- 実例：自転車が走っているときの安定は、車輪の歳差だけでは説明しきれない。地球の自転軸は、月と太陽の潮汐のトルクで、約2万6千年かけて歳差運動をしている

## 解答

### 問1の解答

```python
m1, I1, r1, f1 = 0.040, 1.0e-5, 0.025, 20.0
w1 = 2 * np.pi * f1
Om1 = m1 * g * r1 / (I1 * w1)
print(f"(a) omega = {w1:.1f} rad/s、Omega = {Om1:.2f} rad/s、1周 {2 * np.pi / Om1:.2f} s")
print(f"(b) Omega/omega = {Om1 / w1:.3f}")
w1b = 2 * np.pi * 10.0
Om1b = m1 * g * r1 / (I1 * w1b)
print(f"(c) 毎秒 10 回転：Omega = {Om1b:.2f} rad/s、1周 {2 * np.pi / Om1b:.2f} s")
```

(a) $\omega = 2\pi\times20\approx125.7\ \mathrm{rad/s}$、$\Omega = mgr/(I\omega) = 0.040\times9.8\times0.025/(1.0\times10^{-5}\times125.7)\approx7.8\ \mathrm{rad/s}$ で、1周は約 $0.81\ \mathrm{s}$ です。(b) $\Omega/\omega\approx0.062$ で、$1$ よりずっと小さいので、近似は使えそうです（ただし、回転が遅くなるとずれが大きくなる）。(c) $\omega$ が半分になるので $\Omega$ は2倍の約 $15.6\ \mathrm{rad/s}$ で、1周は約 $0.40\ \mathrm{s}$ になります。回転が落ちると、首振りは**速く**なります。このとき $\Omega/\omega\approx0.25$ で、近似はあまり良くなくなります。

### 問2の解答

```python
def measure_Omega(theta_deg, dt, T):
    Ls = simulate_L(np.radians(theta_deg), I_top, omega_top, m_top, r_top, T, dt)
    ph = np.unwrap(np.arctan2(Ls[:, 1], Ls[:, 0]))
    return (ph[-1] - ph[0]) / T, np.linalg.norm(Ls[-1]) / (I_top * omega_top)

for deg in [45, 60]:
    Om_, ratio = measure_Omega(deg, 0.002, 2.0)
    print(f"theta = {deg} 度、dt = 0.002 s：Omega = {Om_:.3f} rad/s（式 {Omega_top:.3f}）、|L|/L0 = {ratio:.4f}")
Om_, ratio = measure_Omega(60, 0.2, 2.0)
print(f"theta = 60 度、dt = 0.2 s：Omega = {Om_:.3f} rad/s、|L|/L0 = {ratio:.3f}")
```

$\theta = 60^\circ$ でも、$45^\circ$ でも、$\Omega\approx2.76\ \mathrm{rad/s}$ で、式の値（$2.77\ \mathrm{rad/s}$）に近く（差はオイラー法の誤差で、$|\vec L|/L_0$ が $1$ より約 $1\%$ 大きいことと同じ程度）、傾きに依りません。刻みを $0.2\ \mathrm{s}$ にすると、$|\vec L|/L_0$ が $1$ を超えて大きくなり（約 $1.9$ 倍）、角度の進み方も、式の値からずれます。刻みが粗いと、数値の答えは信用できません。

### 問3の解答

```python
m3, R3, d3, f3 = 1.5, 0.35, 0.20, 5.0
I3 = m3 * R3**2
w3 = 2 * np.pi * f3
Om3 = m3 * g * d3 / (I3 * w3)
print(f"I = {I3:.3f} kg m^2、omega = {w3:.1f} rad/s、Omega = {Om3:.3f} rad/s、1周 {2 * np.pi / Om3:.1f} s、Omega/omega = {Om3 / w3:.4f}")
print("トルクの向き：", np.cross([1, 0, 0], [0, 0, -1]))      # r の向き x 重力の向き（x 方向の単位ベクトルと -z）
```

(a) $I = 1.5\times0.35^2\approx0.184\ \mathrm{kg\,m^2}$、$\omega = 2\pi\times5\approx31.4\ \mathrm{rad/s}$、$\Omega = mgr/(I\omega) = 1.5\times9.8\times0.20/(0.184\times31.4)\approx0.51\ \mathrm{rad/s}$。1周は約 $12\ \mathrm{s}$ です。(b) $\hat e\times(-\hat z)$ で、$\hat e = +\hat x$ のとき、$(1,0,0)\times(0,0,-1) = (0, 1, 0)$ で、トルクは $+y$ 向きです。$\vec L$ は $+x$ から $+y$ のほうへ動くので、上から見て**反時計回り**です。(c) $\Omega/\omega\approx0.016$ で、近似は使えます。

### 問4の解答

```python
f0, Tf = 25.0, 40.0
w0 = 2 * np.pi * f0
t_c = Tf * np.log(w0 / omega_c)
w_at = w0 * np.exp(-t_c / Tf)
Om_at = m_top * g * r_top / (I_top * w_at)
print(f"omega_c = {omega_c:.1f} rad/s、そこに下がる時刻 = {t_c:.1f} s")
print(f"そのときの Omega = {Om_at:.2f} rad/s、Omega/omega = {Om_at / w_at:.2f}")
for tt in [0, 20, 40, 49]:
    print(f"t = {tt:2d} s：omega = {w0 * np.exp(-tt / Tf):6.1f} rad/s、Omega = {m_top * g * r_top / (I_top * w0 * np.exp(-tt / Tf)):.2f} rad/s")
```

(a) $\Omega(t) = mgr/(I\omega(t)) = \Omega_0\,e^{t/T_f}$ で、**時間とともに指数関数的に速くなります**（$\Omega_0\approx2.77\ \mathrm{rad/s}$）。(b) $\omega_0 e^{-t/T_f} = \omega_c$ より $t = T_f\ln(\omega_0/\omega_c)$。$\omega_0 = 157.1\ \mathrm{rad/s}$、$\omega_c\approx45.8\ \mathrm{rad/s}$ で、約 $49\ \mathrm{s}$ 後です。そのときの $\Omega_{\mathrm{gyro}}\approx9.5\ \mathrm{rad/s}$、$\Omega/\omega\approx0.21$ です。実は、前の節の表のとおり、$\omega_c$ に近い所では、ジャイロの近似が示す $\Omega$ は、正確な値より**かなり小さく**、信用できません。このあたりで、こまは大きく揺れ、倒れ始めます。

次の回：第23回「通してやってみる」
