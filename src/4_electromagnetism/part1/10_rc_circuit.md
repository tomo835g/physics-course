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

# 教材4「電磁気学」第1部 第10回　コンデンサの充電と放電（RC 回路）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/4_electromagnetism/part1/10_rc_circuit.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

## この回でできるようになること

- 電池・抵抗・コンデンサの回路で、電圧則（第9回）と $Q=CV$（第8回）から1階の微分方程式を立て、変数分離で解いて、充電・放電の式を出せる
- 時定数 $\tau=RC$ の意味（$\tau$ で約 63 %、$5\tau$ でほぼ満杯）を説明し、時定数や時間を見積もれる
- オイラー法と `solve_ivp` で数値で解き、刻みを変えると答えがどう変わるかを見られる
- 一定の電圧の電池でひと続きに充電すると、電池が出すエネルギーの半分が抵抗で熱になること（抵抗の大きさによらない）を、式と数で確かめられる

## 先に済ませておく回

第8回「導体とコンデンサ、電場にたまるエネルギー」（$Q=CV$、たまるエネルギー $\tfrac12CV^2$）、第9回「電流と抵抗、回路の決まり（オームの法則とキルヒホッフの法則）」（電圧則）。微分方程式の解き方は、この回の中でも急ぎ足で追います（くわしくは教材1 第11回「1階の微分方程式を解く（変数分離）」）。

```python
# 先頭のセル：グラフで日本語を使うための準備
!pip install -q matplotlib-fontja
```

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib_fontja  # 日本語をグラフに出すため
import sympy as sp
from scipy.integrate import solve_ivp, trapezoid
```

## 回路を作る：スイッチを入れると何が起こるか

電池（起電力 $\mathcal E$）、抵抗 $R$、コンデンサ $C$ を、スイッチを通して1つの輪につなぎます。最初、コンデンサは空（$Q=0$）です。時刻 $t=0$ にスイッチを入れると、電池が電荷を押し出して電流が流れ、コンデンサの板に電荷がたまっていきます。

気になるのは、次の2つです。

- 電荷（そして電圧）は、時間とともに、どんな形で増えていくのか
- 満杯になるまで、どれくらいかかるのか

コンデンサの電圧が上がると、電池との電圧の差が小さくなり、流れる電流は減っていきます。電流が減れば増え方もゆっくりになります。「増え方が、残りの量で決まる」という形なので、微分方程式で書けそうです。

## 微分方程式を立てる

電流 $I$ の向きを、電池の $+$ 極から出て、抵抗を通り、コンデンサの $+$ の板に入る向きにとります。コンデンサの $+$ の板の電気量を $Q$ とすると、板に電荷が入る分だけ $Q$ が増えるので

$$I=\frac{dQ}{dt}$$

です（第9回「電流と抵抗、回路の決まり（オームの法則とキルヒホッフの法則）」の $I=dQ/dt$）。

電流の向きに一周して、電位の変化を足します（電圧則）。電池を $-$ 極から $+$ 極へ通ると $\mathcal E$ だけ上がり、抵抗を電流の向きに通ると $RI$ だけ下がり、コンデンサを通ると、電圧 $V_C=Q/C$ だけ下がります（$+$ の板のほうが電位が高いので、電流の向きに進むと、その分だけ下がる、という向きです）。

$$\mathcal E-RI-\frac{Q}{C}=0$$

$I=dQ/dt$ を入れて整理すると

$$R\frac{dQ}{dt}=\mathcal E-\frac{Q}{C}\qquad\Longrightarrow\qquad \frac{dQ}{dt}=\frac{C\mathcal E-Q}{RC}$$

となります。右辺の $C\mathcal E$ は、コンデンサの電圧が電池と同じ $\mathcal E$ になったときの電気量です。これを $Q_\infty$ と書きます。

$$\frac{dQ}{dt}=\frac{Q_\infty-Q}{RC},\qquad Q_\infty=C\mathcal E$$

「増える速さが、満杯までの残り $Q_\infty-Q$ に比例する」という式です。残りが多いうちは速く増え、満杯に近づくほどゆっくりになります。

単位を確かめます。$RC$ の単位は $\Omega\cdot\mathrm{F}=(\mathrm{V/A})\cdot(\mathrm{C/V})=\mathrm{C/A}=\mathrm{s}$ で、時間です。$dQ/dt$ は $\mathrm{C/s}$、右辺は $\mathrm{C/s}$ なので、そろっています。

## 変数分離で解く

初期条件は $Q(0)=0$ です。$Q$ を含む部分を左に、$t$ を含む部分を右に集めます（教材1 第11回「1階の微分方程式を解く（変数分離）」の手順です）。

$$\frac{dQ}{Q_\infty-Q}=\frac{dt}{RC}$$

両辺を積分します。左辺は、$u=Q_\infty-Q$ とおくと $du=-dQ$ なので $-\ln|Q_\infty-Q|$ です。

$$-\ln|Q_\infty-Q|=\frac{t}{RC}+c$$

$t=0$ で $Q=0$ なので $c=-\ln Q_\infty$ です。これを入れて整理します。

$$\ln\frac{Q_\infty-Q}{Q_\infty}=-\frac{t}{RC}\qquad\Longrightarrow\qquad Q(t)=Q_\infty\left(1-e^{-t/RC}\right)$$

ここで $\tau=RC$ とおくと、結果は次の3つです。

$$Q(t)=C\mathcal E\left(1-e^{-t/\tau}\right),\qquad V_C(t)=\mathcal E\left(1-e^{-t/\tau}\right),\qquad I(t)=\frac{\mathcal E}{R}\,e^{-t/\tau}$$

$I$ は $Q$ を $t$ で微分しました。$t=0$ では、コンデンサの電圧が $0$ で、電池の電圧が全部抵抗にかかるので、$I=\mathcal E/R$（オームの法則そのもの）です。時間がたつと、$I\to0$、$V_C\to\mathcal E$ となります。

SymPy の `dsolve` で、微分方程式を解いて確かめます。

```python
t = sp.symbols("t", positive=True)
R_s, C_s, E_s = sp.symbols("R C E", positive=True)   # 抵抗・電気容量・起電力
Q = sp.Function("Q")

# R dQ/dt = E - Q/C を、初期条件 Q(0)=0 で解く
ode = sp.Eq(R_s * Q(t).diff(t), E_s - Q(t) / C_s)
sol = sp.dsolve(ode, Q(t), ics={Q(0): 0})
print(sol)

# 手で出した結果との差が 0 になるか
by_hand = C_s * E_s * (1 - sp.exp(-t / (R_s * C_s)))
print("差：", sp.simplify(sol.rhs - by_hand))
```

## 時定数 $\tau=RC$ の意味

$t=\tau$ のとき、$V_C=\mathcal E(1-e^{-1})$ です。$e^{-1}\approx0.368$ なので、約 63.2 % まで満ちています。$\tau$ が経つごとに、残りが $e^{-1}$ 倍（約 37 %）になっていきます。

- $\tau$：約 63.2 %
- $2\tau$：約 86.5 %
- $3\tau$：約 95.0 %
- $5\tau$：約 99.3 %（ほぼ満杯）

$R$ や $C$ が大きいほど $\tau$ は長く、ゆっくり充電されます。$R$ が大きいと流れる電流が小さく、$C$ が大きいと満杯までに必要な電気量が多いためで、感覚と合っています。

もう1つ、$t=0$ での傾きに目を向けます。$t=0$ のときの電流 $\mathcal E/R$ のまま電荷が増え続けたら、$Q_\infty=C\mathcal E$ にちょうど $RC=\tau$ で達します。$\tau$ は、「最初の勢いのまま走ったら満杯になる時間」とも読めます（実際には、途中で勢いが落ちるので、$\tau$ では 63 % です）。

```python
# 例：R = 10 kΩ、C = 100 μF、電池 E = 5 V
R = 10e3       # 抵抗 [Ω]
C = 100e-6     # 電気容量 [F]
E = 5.0        # 起電力 [V]
tau = R * C    # 時定数 [s]
print(f"τ = RC = {tau:.2f} s")

for n in [1, 2, 3, 5]:
    frac = 1 - np.exp(-n)
    print(f"t = {n}τ：コンデンサの電圧は E の {frac * 100:.1f} %（{E * frac:.3f} V）")

t_arr = np.linspace(0, 6 * tau, 400)
V_C = E * (1 - np.exp(-t_arr / tau))           # コンデンサの電圧 [V]
I_arr = (E / R) * np.exp(-t_arr / tau)         # 電流 [A]

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
axes[0].plot(t_arr / tau, V_C, label="コンデンサの電圧")
axes[0].axhline(E, color="gray", ls="--", label="電池の電圧")
axes[0].plot([1], [E * (1 - np.exp(-1))], "o", color="C3")   # t = τ の点
axes[0].set_xlabel("時間 t / τ")
axes[0].set_ylabel("電圧 [V]")
axes[0].legend()

axes[1].plot(t_arr / tau, I_arr * 1e3)
axes[1].set_xlabel("時間 t / τ")
axes[1].set_ylabel("電流 [mA]")
fig.suptitle("充電：電圧は E に近づき、電流は 0 に近づく")
plt.tight_layout()
plt.show()
```

### やってみよう

`R` を $20\ \mathrm{k\Omega}$ にして、`tau` の値と、グラフがどう変わるかを見てみましょう（横軸が $t/\tau$ なので曲線の形は変わらず、電流の縦軸の値だけが変わります）。次に、`plot` の中の `t_arr / tau` を `t_arr` に、点を描く `[1]` を `[tau]` に変えて、横軸を秒にしましょう（軸の名前の `"時間 t / τ"` も、2か所とも `"時間 t [s]"` に直します）。`R` が $10\ \mathrm{k\Omega}$ のときと $20\ \mathrm{k\Omega}$ のときで、横軸の目盛りの数字はどう違うでしょうか。

## 数値で解く：オイラー法と `solve_ivp`

この微分方程式は手で解けましたが、答えが分かっているので、数値で解く方法の練習と答え合わせにちょうどよい題材です。時間を細かい刻み $\Delta t$ に分けて、各ステップで

$$Q_{n+1}=Q_n+\Delta t\cdot\frac{Q_\infty-Q_n}{RC}$$

と進めるのが、オイラー法です（教材1 第10回「微分方程式をコンピュータで少しずつ解く（オイラー法）」）。刻みを $\tau/2$、$\tau/10$、$\tau/100$ にして、厳密な式と比べます。

```python
def euler_charge(dt, t_end, tau, Q_inf):
    """オイラー法で充電の式を解く（Q の時間変化を返す）"""
    n_steps = int(round(t_end / dt))
    t_list = np.arange(n_steps + 1) * dt
    Q_list = np.zeros(n_steps + 1)          # Q(0) = 0
    for n in range(n_steps):
        Q_list[n + 1] = Q_list[n] + dt * (Q_inf - Q_list[n]) / tau
    return t_list, Q_list

Q_inf = C * E                               # 満杯のときの電気量 [C]
t_end = 5 * tau
t_fine = np.linspace(0, t_end, 400)
Q_exact = Q_inf * (1 - np.exp(-t_fine / tau))

plt.figure(figsize=(7, 4))
plt.plot(t_fine / tau, Q_exact * 1e6, "k", lw=2, label="厳密な式")
for dt_over_tau in [0.5, 0.1, 0.01]:
    t_e, Q_e = euler_charge(dt_over_tau * tau, t_end, tau, Q_inf)
    plt.plot(t_e / tau, Q_e * 1e6, label=f"オイラー法（刻み τ×{dt_over_tau}）")
    # t = τ での誤差
    Q_at_tau = Q_e[int(round(tau / (dt_over_tau * tau)))]
    err = abs(Q_at_tau - Q_inf * (1 - np.exp(-1))) / Q_inf
    print(f"刻み τ×{dt_over_tau}：t = τ での誤差は満杯の {err * 100:.3f} %")
plt.xlabel("時間 t / τ")
plt.ylabel("電気量 Q [μC]")
plt.legend()
plt.title("オイラー法：刻みを小さくすると厳密な式に近づく")
plt.show()
```

刻みを 10 分の 1 にすると、誤差もおよそ 10 分の 1 になります（オイラー法は、刻みに比例して誤差が減る方法です）。

刻みを大きくしすぎるとどうなるでしょうか。式を $Q_{n+1}-Q_\infty=\left(1-\Delta t/\tau\right)\left(Q_n-Q_\infty\right)$ と書き直すと、毎ステップ「満杯までの残り」が $(1-\Delta t/\tau)$ 倍になります。$\Delta t<\tau$ なら倍率は $0$ と $1$ の間で、残りは符号を変えずに縮みます。$\Delta t=\tau$ なら倍率は $0$ で、1歩でちょうど満杯になります（たまたまです）。$\tau<\Delta t<2\tau$ では倍率が $-1$ と $0$ の間の負の数になり、残りの符号が行き来します（満杯を超えたり下回ったりして振れる）が、振れ幅は縮むので、いずれ満杯に近づきます。$\Delta t=2\tau$ では倍率が $-1$ で、同じ幅で振れ続けます。$\Delta t>2\tau$ になると、倍率の大きさが $1$ を超えて、振れ幅が毎ステップ大きくなっていきます（発散）。厳密な解は、一度も満杯を超えないのにです。

```python
plt.figure(figsize=(7, 3.6))
for dt_over_tau, style in [(1.0, "-o"), (1.5, "-s"), (2.2, "-^")]:
    t_e, Q_e = euler_charge(dt_over_tau * tau, 12 * tau, tau, Q_inf)
    plt.plot(t_e / tau, Q_e / Q_inf, style, ms=4, label=f"刻み τ×{dt_over_tau}")
plt.axhline(1, color="gray", ls="--")
plt.xlabel("時間 t / τ")
plt.ylabel("Q / Q∞")
plt.ylim(-1.5, 4)
plt.legend()
plt.title("刻みが τ を超えると振れ、2τ を超えると発散する")
plt.show()
```

`scipy.integrate.solve_ivp` は、刻みを自動で調整してくれる関数です（使い方は第1引数が「$dy/dt$ を返す関数」、次が時間の範囲、その次が初期値、`t_eval` に答えが欲しい時刻を与える、です）。

```python
def rhs(t, y):
    """y = [Q]。dQ/dt = (Q∞ - Q) / τ を返す"""
    return [(Q_inf - y[0]) / tau]

t_eval = np.linspace(0, 5 * tau, 6)    # τ ごとの時刻で答えを出す
res = solve_ivp(rhs, (0, 5 * tau), [0.0], t_eval=t_eval, rtol=1e-8, atol=1e-12)

for t_i, Q_i in zip(res.t, res.y[0]):
    exact = Q_inf * (1 - np.exp(-t_i / tau))
    print(f"t = {t_i / tau:.0f}τ：solve_ivp {Q_i * 1e6:.4f} μC、厳密 {exact * 1e6:.4f} μC")
```

### やってみよう

`rtol=1e-8` を `1e-2` に変えて、厳密な値とのずれがどう変わるか見てみましょう。また、「刻みが τ を超えると振れ、2τ を超えると発散する」のグラフのセルで、`2.2` を `1.9` や `2.1` に変えると、グラフはどうなるでしょうか。

## エネルギーの収支：電池が出したエネルギーの半分は熱になる

充電が終わったとき、エネルギーはどこへ行ったのでしょうか。順に数えます。

- 電池が出したエネルギー：電池は、電荷 $Q_\infty$ を電位差 $\mathcal E$ だけ押し上げたので、$W_\mathrm{電池}=\mathcal E\,Q_\infty=C\mathcal E^2$
- コンデンサにたまったエネルギー：第8回「導体とコンデンサ、電場にたまるエネルギー」の $\tfrac12CV^2$ より、$U_C=\tfrac12C\mathcal E^2$
- 抵抗で熱になったエネルギー：電流が抵抗を流れるあいだ、毎秒 $RI^2$ が熱になるので（第9回）、$U_R=\displaystyle\int_0^\infty RI^2\,dt$

$I=(\mathcal E/R)e^{-t/\tau}$ を入れて計算します。

$$U_R=R\frac{\mathcal E^2}{R^2}\int_0^\infty e^{-2t/\tau}\,dt=\frac{\mathcal E^2}{R}\cdot\frac{\tau}{2}=\frac{\mathcal E^2}{R}\cdot\frac{RC}{2}=\frac12C\mathcal E^2$$

$U_C+U_R=C\mathcal E^2=W_\mathrm{電池}$ で、収支がちょうど合います。

つまり、電池が出したエネルギーの **ちょうど半分** が熱になり、残り半分がコンデンサにたまります。しかも結果に $R$ が現れません。$R$ が小さいと電流が大きく短時間で、$R$ が大きいと電流が小さく長時間ですが、$RI^2$ を時間で足すと、$R$ の大きさは打ち消し合います。「抵抗を小さくすれば熱を減らせる」とはならず、この充電のしかたでは、熱は必ず半分です。

注意：この「半分」は、電池の電圧 $\mathcal E$ を一定に保ったまま、ひと続きで充電する場合の結果です。電圧を何段階かに分けて上げるなどの別のしかたなら、熱を減らせます（例題4）。

数値でも確かめます。抵抗を $100$ 倍変えても、熱は同じになるはずです。

```python
def charge_energies(R, C, E, n_points=200001):
    """充電の全過程で、電池が出した／コンデンサにたまった／熱になったエネルギー [J]"""
    tau = R * C
    t = np.linspace(0, 20 * tau, n_points)      # 20τ まで足せば、ほぼ全部
    I = (E / R) * np.exp(-t / tau)
    heat = trapezoid(R * I**2, t)               # 抵抗の発熱 ∫R I^2 dt
    battery = trapezoid(E * I, t)               # 電池が出した ∫E I dt
    stored = 0.5 * C * E**2                     # コンデンサにたまった (1/2) C E^2
    return battery, stored, heat

C = 100e-6
E = 5.0
for R in [1e2, 1e4, 1e6]:
    battery, stored, heat = charge_energies(R, C, E)
    print(f"R = {R:8.0f} Ω：電池 {battery * 1e3:.3f} mJ、"
          f"コンデンサ {stored * 1e3:.3f} mJ、熱 {heat * 1e3:.3f} mJ")
```

## 放電：コンデンサを抵抗につなぐ

次に、電池を外して、充電したコンデンサ（電気量 $Q_0$）を抵抗 $R$ だけの輪につなぎます。放電では、電流はコンデンサの $+$ の板から出て、抵抗を通り、$-$ の板に入ります。そこで電流 $I$ の向きを、この向き（充電のときと逆）にとります。$+$ の板から電荷が出ていく分だけ $Q$ が減るので、$I=-dQ/dt$ です（$Q$ が減るとき $dQ/dt<0$ なので、$I>0$）。この向きに一周すると、抵抗で $RI$ だけ下がり、コンデンサを $-$ の板から $+$ の板へ通るので $Q/C$ だけ上がります。電圧則は $-RI+Q/C=0$ で、$I=-dQ/dt$ を入れると $R\,(-dQ/dt)=Q/C$ から

$$\frac{dQ}{dt}=-\frac{Q}{RC}=-\frac{Q}{\tau}$$

です。これは、教材1 第11回「1階の微分方程式を解く（変数分離）」にも出てくる、変わる速さが今の量に比例する式で、解は

$$Q(t)=Q_0\,e^{-t/\tau},\qquad V_C(t)=V_0\,e^{-t/\tau},\qquad I(t)=\frac{V_0}{R}\,e^{-t/\tau}$$

です（$V_0=Q_0/C$）。電流は、$t=0$ で最大 $V_0/R$ で、そこから $\tau$ ごとに $e^{-1}$ 倍（約 37 %）になっていきます。放電では、$\tau$ で約 37 % に減り、$5\tau$ で約 0.7 % に減ります。充電のときの「残り」と同じ形です。

放電のあいだに抵抗で熱になる全エネルギーは、$\int_0^\infty RI^2\,dt=\tfrac12CV_0^2$ で、はじめにたまっていたエネルギーと一致します（計算は、充電のときの $\mathcal E$ を $V_0$ に替えるだけです）。

```python
C = 470e-6
V0 = 12.0
R = 1e3
tau = R * C
print(f"τ = {tau:.3f} s、はじめの電流 = {V0 / R * 1e3:.1f} mA")

t = np.linspace(0, 6 * tau, 400)
V_C = V0 * np.exp(-t / tau)
I = (V0 / R) * np.exp(-t / tau)

# 「1 V まで下がる」のにかかる時間：V0 exp(-t/τ) = 1 V を t について解く
t_1V = tau * np.log(V0 / 1.0)
print(f"12 V から 1 V まで下がるのは t = {t_1V:.2f} s（τ の {t_1V / tau:.2f} 倍）")

fig, ax = plt.subplots(figsize=(7, 3.8))
ax.plot(t / tau, V_C, label="コンデンサの電圧 [V]")
ax.plot(t / tau, I * 1e3, "--", label="電流 [mA]")   # 12 V と 12 mA で数字が同じなので、線が重なる（破線にして見分ける）
ax.set_xlabel("時間 t / τ")
ax.set_ylabel("電圧 [V] または 電流 [mA]")
ax.legend()
ax.set_title("放電：どちらも e^(-t/τ) で減る")
plt.show()
```

### やってみよう

`R` を $100\ \Omega$ にすると、$\tau$ とはじめの電流はどう変わるでしょうか。電流の値の大きさに注意して見てみましょう。「小さな抵抗でつなぐと、放電は速いが、はじめの電流が大きい」ことを、数で確かめます。

## 実例

### 心臓の除細動器

心臓が細かく震えて血液を送れなくなったとき（心室細動）、胸に電気ショックを与えて、震えを止める装置があります。装置の中では、電池でコンデンサを千数百〜数千 V に充電しておき、スイッチを入れると、体に電気が流れ込みます。コンデンサにためて一瞬で出すのは、電池から直接では出せない大きな電力が、短い時間なら出せるためです。

数字は機種や方式で違いますが、桁をつかむために、$C=100\ \mu\mathrm{F}$ を $2000\ \mathrm{V}$ に充電した場合（仮の値）を見積もります。たまるエネルギーは、第8回「導体とコンデンサ、電場にたまるエネルギー」の式から $\tfrac12CV^2=200\ \mathrm{J}$ です。体と電極の抵抗を $50\ \Omega$ として、$\tau=RC$ を求めます。

```python
C = 100e-6     # 電気容量 [F]（仮の値）
V0 = 2000.0    # 充電電圧 [V]（仮の値）
R_body = 50.0  # 体と電極の抵抗 [Ω]（仮の値）

U = 0.5 * C * V0**2
tau = R_body * C
print(f"たまるエネルギー：{U:.0f} J")
print(f"τ = {tau * 1e3:.1f} ms、はじめの電流 = {V0 / R_body:.0f} A")
```

はじめの電流は数十 A で、数 ms のあいだに、$200\ \mathrm{J}$ の大部分が流れ出ます（エネルギーは $V^2$、つまり $e^{-2t/\tau}$ で減るので、$t=\tau$ までに $1-e^{-2}\approx86\ \%$）。ここでの見積もりは、単純な RC 放電にした、桁の確認です。今の多くの装置は、放電を途中で打ち切ったり、途中で電流の向きを逆にしたり（二相性と呼ばれる波形）して、単純な RC 放電とは違う波形を使い、体の抵抗を測って時間などを調節しています。体の抵抗も、人や電極の貼り方で数十〜百数十 $\Omega$ と幅があります。

### ワイパーやウインカーの間隔のタイマー

コンデンサを一定の電圧まで充電するのにかかる時間は $\tau=RC$ で決まります。電圧がある基準値 $V_\mathrm{th}$ に達したときに別の回路を切り替えるようにすれば、「$t$ 秒たったら動く」タイマーができます。$V_C=\mathcal E(1-e^{-t/\tau})$ を $t$ について解くと

$$t=\tau\ln\frac{\mathcal E}{\mathcal E-V_\mathrm{th}}$$

です。たとえば、間欠ワイパーの間隔や、ウインカーの点滅の間隔を、抵抗とコンデンサの充電の時間で決める回路が使われてきました（いまは、マイコンが時間を数えて決める機器も多い）。

```python
C = 10e-6        # 電気容量 [F]
E = 5.0          # 電源 [V]
V_th = E * 2 / 3 # 切り替わる基準の電圧 [V]（E の 2/3 とした例）
t_target = 2.0   # ほしい時間 [s]

# t = τ ln(E/(E-Vth)) より τ = t / ln(...)、R = τ / C
tau = t_target / np.log(E / (E - V_th))
R = tau / C
print(f"必要な τ = {tau:.3f} s、R = {R / 1e3:.0f} kΩ")
```

$V_\mathrm{th}=\tfrac23\mathcal E$ なら $t=\tau\ln3\approx1.1\,\tau$ で、$\mathcal E$ と $V_\mathrm{th}$ の比を決めておけば、時間は $\tau$ に比例します。抵抗を変えれば間隔が変わります。

### ボタンのチャタリング除け

機械式のスイッチは、押した瞬間に、接点がはね返って、短い時間（スイッチにより、1 ms に満たないものから 10 ms ほどまで。よく数 ms と言われます）細かく入り切りします（チャタリング）。そのまま読むと、1回押しても何度も押したように数えてしまいます。そこで、スイッチと読み取り回路のあいだに抵抗とコンデンサを入れると、電圧は $\tau$ のぶん遅れてなめらかに変わり、細かい入り切りが均されます。たとえば $R=10\ \mathrm{k\Omega}$、$C=1\ \mu\mathrm{F}$ なら $\tau=10\ \mathrm{ms}$ で、数 ms の揺れは、ほとんど平らになります（実際のボタンでは、これに加えて、回路やソフトウェアでの処理を組み合わせることも多い）。

```python
# 入力：1〜5 ms の間、細かく入り切りして、そのあと 5 V になる（チャタリングの例）
dt = 1e-5
t = np.arange(0, 0.05, dt)
v_in = np.zeros_like(t)
bounce = (t > 0.001) & (t < 0.005)
v_in[bounce] = 5.0 * ((t[bounce] * 4000).astype(int) % 2)   # 0.25 ms ごとに入り切り
v_in[t >= 0.005] = 5.0

tau = 10e3 * 1e-6                  # τ = RC = 10 ms
v_out = np.zeros_like(t)
for n in range(len(t) - 1):        # dV/dt = (v_in - V)/τ を、オイラー法で進める
    v_out[n + 1] = v_out[n] + dt * (v_in[n] - v_out[n]) / tau

plt.figure(figsize=(7, 3.6))
plt.plot(t * 1e3, v_in, label="スイッチの出力（チャタリングあり）")
plt.plot(t * 1e3, v_out, label="RC を通した後")
plt.xlabel("時間 [ms]")
plt.ylabel("電圧 [V]")
plt.legend()
plt.show()
```

出力は、なめらかに $5\ \mathrm{V}$ に向かいます。このあとの回路が「$2.5\ \mathrm{V}$ を超えたら押された」と判定すれば、チャタリングの影響を受けにくくなります（そのかわり、判定が $\tau$ 程度遅れます）。

カメラのフラッシュは、第8回「導体とコンデンサ、電場にたまるエネルギー」でエネルギーを見積もりました。この回の言葉で言えば、ゆっくり充電して、短い時間で放電する、という使い方です。充電側の $\tau$ は長く、放電側の $\tau$（ランプの小さな抵抗と $C$）は短い、ということです。

## 例題

### 例題1

$R=47\ \mathrm{k\Omega}$、$C=220\ \mu\mathrm{F}$ のコンデンサを、$\mathcal E=5.0\ \mathrm{V}$ の電池で、空の状態から充電します。(a) 時定数 $\tau$ を求めましょう。(b) $t=5.0\ \mathrm{s}$ でのコンデンサの電圧と、電流を求めましょう。(c) 電圧が $\mathcal E$ の $90\ \%$ に達するのは、何秒後でしょうか（$\tau$ の何倍か、も答える）。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。V_C = E(1 - exp(-t/τ)) で、V_C が E の 90 % になる t を、τ を単位にして求めるには、式をどう変形すればよいですか」

### 例題2

$R=2.0\ \mathrm{k\Omega}$、$C=500\ \mu\mathrm{F}$、$\mathcal E=9.0\ \mathrm{V}$ の充電を、オイラー法で解きます。(a) 刻みを $\tau/5$、$\tau/50$ にして、$t=\tau$ での $Q$ を厳密な値と比べ、誤差が厳密な値の何 % かを出しましょう。(b) 刻みを $\tau/10$ にして、$t=\tau$ と $t=3\tau$ での $Q$ の誤差を、$Q_\infty$ に対する割合で比べましょう。どちらが大きいでしょうか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。オイラー法で Q を1ステップずつ進めるコードで、t = τ に当たるステップの番号を、刻み dt から求めるには、どう書けばよいですか」

### 例題3

$C=470\ \mu\mathrm{F}$ のコンデンサが $12\ \mathrm{V}$ に充電されています。電池を外して、$R=1.0\ \mathrm{k\Omega}$ の抵抗につなぎます。(a) 電圧が $50\ \mathrm{mV}$ まで下がるのは、何秒後でしょうか。(b) 放電のあいだに抵抗で熱になる全エネルギーを、$\int RI^2dt$ を数値で足し合わせて求め、$\tfrac12CV_0^2$ と一致することを確かめましょう。(c) 同じコンデンサを、$R=10\ \Omega$ の抵抗で放電すると、はじめの電流は何 A で、(b) の熱は同じでしょうか、違うでしょうか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。放電の電流 I(t) = (V0/R) exp(-t/τ) を使って、R I^2 を時間で積分する計算を、Python の数値積分でやるには、どう書き始めればよいですか」

### 例題4

空のコンデンサ $C$ を、電圧 $\mathcal E$ まで充電します。ひと続きで電池につないで充電すると、熱は $\tfrac12C\mathcal E^2$ でした。そこで、電池の電圧を $\mathcal E/N$ 刻みで $N$ 段階に分けて上げる（電池を、電圧を段階的に上げられる電源に替える）とします。各段階では、電源を $\mathcal E/N$ だけ上げ、コンデンサが十分に満ちる（ほぼ $5\tau$ 以上待つ）まで待ちます。(a) 1段階のはじめ、電源とコンデンサの電圧の差は $\Delta V=\mathcal E/N$ です。この1段階で抵抗に出る熱を、$C$ と $\Delta V$ で表しましょう。(b) 全段階での熱の合計を $N$ を使って書き、$N=1,2,10,100$ で、$\tfrac12C\mathcal E^2$ の何倍かを求めましょう。(c) $N\to\infty$ で熱はどうなるでしょうか。エネルギーの収支から、その意味を答えましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。電源の電圧を ΔV だけ上げたときにコンデンサが満ちるまでの間に出る熱は、本文の充電の熱の式で、E をどう読み替えれば出せますか」

## この回のポイント

- 電池・抵抗・コンデンサの回路は、電圧則と $I=dQ/dt$ から $\dfrac{dQ}{dt}=\dfrac{C\mathcal E-Q}{RC}$ となり、解は $Q=C\mathcal E(1-e^{-t/\tau})$。時定数 $\tau=RC$ は時間の単位で、$\tau$ で約 63 %、$5\tau$ で約 99.3 %。放電は $e^{-t/\tau}$ で減る
- 数値で解くときは、刻みが $\tau$ より十分小さいことが必要。オイラー法は、刻みが $\tau$ を超えると振れ、$2\tau$ を超えると発散する
- 一定の電圧の電池でひと続きに充電すると、電池が出すエネルギー $C\mathcal E^2$ のうち、半分の $\tfrac12C\mathcal E^2$ が抵抗で熱になり、これは $R$ によらない（電圧を少しずつ上げれば熱は減らせる）。残り半分がコンデンサの電場にたまる

## 解答

### 例題1の解答

```python
R = 47e3
C = 220e-6
E = 5.0
tau = R * C                                   # (a)

t = 5.0                                       # (b)
V_C = E * (1 - np.exp(-t / tau))
I = (E / R) * np.exp(-t / tau)

t_90 = tau * np.log(1 / (1 - 0.90))           # (c) 0.9 = 1 - exp(-t/τ) を t について解く

print(f"(a) τ = {tau:.3f} s")
print(f"(b) V_C = {V_C:.3f} V、I = {I * 1e6:.1f} μA")
print(f"(c) t = {t_90:.2f} s（τ の {t_90 / tau:.2f} 倍）")
```

$\tau\approx10.3\ \mathrm{s}$ です。(b) は $t\approx0.48\,\tau$ なので、約 38 % まで充電されています。(c) は $t=\tau\ln10\approx2.30\,\tau$（約 24 秒）です。

### 例題2の解答

```python
R = 2.0e3
C = 500e-6
E = 9.0
tau = R * C
Q_inf = C * E

# (a) t = τ での誤差
Q_exact_tau = Q_inf * (1 - np.exp(-1))
for ratio in [1 / 5, 1 / 50]:
    dt = ratio * tau
    t_e, Q_e = euler_charge(dt, 3 * tau, tau, Q_inf)
    Q_at_tau = Q_e[int(round(1 / ratio))]
    print(f"(a) 刻み τ/{1 / ratio:.0f}：誤差 {abs(Q_at_tau - Q_exact_tau) / Q_exact_tau * 100:.3f} %")

# (b) 刻み τ/10 で、t = τ と t = 3τ の誤差（電圧は Q/C なので、Q の誤差の割合と同じ）
t_e, Q_e = euler_charge(tau / 10, 3 * tau, tau, Q_inf)
for n_tau in [1, 3]:
    exact = Q_inf * (1 - np.exp(-n_tau))
    num = Q_e[int(round(n_tau * 10))]
    print(f"(b) t = {n_tau}τ：誤差は満杯の {abs(num - exact) / Q_inf * 100:.3f} %")
```

(a) は、刻み $\tau/5$ で約 6.4 %、$\tau/50$ で約 0.59 % で、刻みを 10 分の 1 にすると誤差もおよそ 10 分の 1 です。(b) は、満杯に対する割合で、$t=\tau$ で約 1.9 %、$t=3\tau$ で約 0.74 % と、$t=\tau$ のほうが大きくなります（オイラー法の誤差は、変わる速さが大きい序盤にたまり、後半は、満杯に近づくにつれて、誤差も縮んでいくため）。

### 例題3の解答

```python
C = 470e-6
V0 = 12.0

# (a) V0 exp(-t/τ) = 0.050 V を t について解く
R = 1.0e3
tau = R * C
t_50mV = tau * np.log(V0 / 0.050)
print(f"(a) τ = {tau:.3f} s、50 mV まで {t_50mV:.2f} s")

# (b)(c) 熱の数値積分
for R in [1.0e3, 10.0]:
    tau = R * C
    t = np.linspace(0, 20 * tau, 200001)
    I = (V0 / R) * np.exp(-t / tau)
    heat = trapezoid(R * I**2, t)
    print(f"R = {R:6.0f} Ω：はじめの電流 {V0 / R:.3f} A、熱 {heat * 1e3:.4f} mJ、"
          f"(1/2)CV0^2 = {0.5 * C * V0**2 * 1e3:.4f} mJ")
```

(a) は $\tau=0.47\ \mathrm{s}$ で、$t=\tau\ln(12/0.05)\approx2.6\ \mathrm{s}$ です。(b) の熱は $\tfrac12CV_0^2\approx33.8\ \mathrm{mJ}$ と一致します。(c) はじめの電流は $1.2\ \mathrm{A}$ で、(b) の熱は $R$ によらず同じです（放電が速くなって電流が大きくなるだけ）。

### 例題4の解答

```python
N_list = [1, 2, 10, 100]
for N in N_list:
    # 1 段階の熱：C (E/N)^2 / 2。N 段階分を足すと、C E^2 / (2N)
    ratio = N * (1 / N**2)           # (1/2)C E^2 を 1 として、N 段階の熱の合計 = 1/N
    print(f"N = {N:3d}：熱は (1/2)C E^2 の {ratio:.3f} 倍")
```

(a) $k$ 段階目のはじめ、コンデンサは $(k-1)\Delta V$、電源は $k\Delta V$ です。コンデンサの電圧を $(k-1)\Delta V$ から測り直すと、「空のコンデンサを起電力 $\Delta V$ の電池で充電する」のと同じ式になり、電流は $(\Delta V/R)e^{-t/\tau}$ です。よって本文の熱の式で $\mathcal E$ を $\Delta V$ に替えて、1段階の熱は $\tfrac12C(\Delta V)^2=\tfrac12C(\mathcal E/N)^2$ です。(b) $N$ 段階の合計は $N\cdot\tfrac12C(\mathcal E/N)^2=\dfrac{C\mathcal E^2}{2N}$ で、$\tfrac12C\mathcal E^2$ の $1/N$ 倍です（上のコードの出力は $1,\ 0.5,\ 0.1,\ 0.01$ 倍）。(c) $N\to\infty$ で熱は $0$ に近づきます。電源が出すエネルギーは、$k$ 段階目に電気量 $C\Delta V$ を電圧 $k\Delta V$ で送るので、合計 $C(\Delta V)^2(1+2+\dots+N)=\tfrac12C\mathcal E^2(1+1/N)$ で、これも $\tfrac12C\mathcal E^2$ に近づきます（収支：電源が出す＝たまる＋熱）。熱を減らすには、電圧を少しずつ上げながら、ゆっくり充電すればよいのです。一定の電圧の電池でひと続きに充電したとき、熱が必ず半分だったのは、電圧の差（電池とコンデンサ）が最初に大きく開くためです。

次の回：第11回「磁場と、動く電荷が受ける力（ローレンツ力）」
