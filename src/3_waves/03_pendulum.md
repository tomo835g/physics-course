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

# 教材3「振動と波」第3回　振り子：小さく振れるときと大きく振れるとき

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/3_waves/03_pendulum.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

**この回でできるようになること**

- 振り子の運動方程式 $\ddot\theta=-(g/L)\sin\theta$ を、力の分解から導く。$\sin\theta\approx\theta$ の近似が何度までなら何 % の誤差かを数で言い、小さい振れの周期 $2\pi\sqrt{L/g}$ が質量によらない理由を説明する
- エネルギー保存から周期の積分の式を導き、楕円積分 `ellipk` と数値解、近似式 $T\approx T_0(1+\theta_0^2/16)$ を比べて、どこまで使えるかを数で言う
- 位相空間（角度と角速度の図）で、振れる運動と回り続ける運動の違いを見る

**先に済ませておく回**：第2回「単振動を式で解く（数学：三角関数と複素数で表す）」（ばねの単振動の周期の式とエネルギーの見方を使います。要点はこの回でも復習します）

```python
# 先頭のセル：グラフで日本語を使うための準備
!pip install -q matplotlib-fontja
```

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib_fontja  # 日本語をグラフに出すため
from scipy.integrate import solve_ivp, quad
from scipy.special import ellipk
```

## 柱時計の振り子は、なぜ時計になるのか

古い柱時計の中では、長い棒の先に重りのついた振り子が、ゆっくり左右に揺れています。揺れの 1 往復にかかる時間が毎回ほとんど同じなので、それを数えれば時間が測れます。ブランコも同じで、大きくこいでも小さくこいでも、1 往復の時間はだいたい変わらないように感じます。第2回「単振動を式で解く（数学：三角関数と複素数で表す）」で見たばねの単振動は、「振れ幅によらず周期が同じ」でした。では振り子も、ばねと同じ単振動なのでしょうか。

答えは「振れが小さいあいだだけ、ほぼ」です。第1回「この教材での AI の使い方」では、大きく振らせると周期が延びることを `ellipk` で軽く確かめました。この回では、その理由を運動方程式から順に導いて、どこまでを単振動と見てよいかを数で見極めます。

## 振り子の運動方程式を力の分解から導く

長さ $L$ [m] の、軽くて伸び縮みしない糸の先に、質量 $m$ [kg] のおもりをつけます。糸が鉛直（真下）となす角を $\theta$ [rad] とし、真下を $\theta=0$、右に振れる向きを正とします。空気の抵抗と、糸の質量は無視します。

おもりに働く力は 2 つです。

- 重力 $mg$ [N]（$g$ は重力加速度）。真下向き
- 糸が引く力 $S$ [N]。糸に沿って、支点に向かう向き

おもりは半径 $L$ の円の上を動くので、おもりの位置は弧に沿って $s=L\theta$ [m] で表せます。運動の向き（円の接線方向）の力だけが、速さを変えます。糸が引く力は、接線方向とは直角なので、接線方向には働きません。重力 $mg$ を、糸の方向と接線方向に分けると、接線方向の成分は $mg\sin\theta$ で、向きは $\theta$ が減る向き（真下に戻す向き）です。

```text
        支点
         |\
         | \  糸（長さ L）
         |θ \
         |    \
         |     ● おもり
         ↓
    真下の向き    重力 mg を、糸に沿う成分 mg cosθ と、
                  接線方向の成分 mg sinθ に分ける
```

接線方向の運動方程式「質量 × 加速度 = 力」は、加速度が $L\ddot\theta$ [m/s²] なので、

$$
mL\ddot\theta=-mg\sin\theta
$$

マイナスは、「$\theta$ が正（右に振れている）ときは、力が負の向き（左）に働く」ことを表します。両辺を $mL$ で割ると、

$$
\ddot\theta=-\frac{g}{L}\sin\theta
$$

となります。次元を確かめます。$g/L$ の単位は $(\mathrm{m/s^2})/\mathrm{m}=1/\mathrm{s^2}$ で、$\ddot\theta$（rad/s²）と合っています（rad は単位のない量として扱います）。

大事なのは、**質量 $m$ が両辺で消えた**ことです。重力が質量に比例して大きくなる一方で、質量が大きいほど動かしにくいので、この 2 つが打ち消し合っています。重いおもりも軽いおもりも、同じ長さなら同じ動きをします（物体の落ち方が質量によらないのと同じ理由です）。

## sin θ ≈ θ の近似は、どれくらい使えるのか

運動方程式の右辺に $\sin\theta$ があるので、$\theta$ の関数としては線形ではありません（$\theta$ を 2 倍にしても、右辺は 2 倍にならない）。ところが、$\theta$ が小さいときは $\sin\theta\approx\theta$（$\theta$ はラジアン）と近似できます。単位円で見ると、角度 $\theta$ に対応する弧の長さは $\theta$、高さは $\sin\theta$ で、角度が小さいほどこの 2 つはほとんど同じ長さになるからです。この近似をすると、

$$
\ddot\theta=-\frac{g}{L}\theta
$$

となり、第2回「単振動を式で解く（数学：三角関数と複素数で表す）」の $\ddot x=-\omega^2x$ と同じ形です。ばねの場合の $k/m$ に、$g/L$ が対応します。すると角振動数は $\omega=\sqrt{g/L}$、周期は次のようになります。

$$
T_0=\frac{2\pi}{\omega}=2\pi\sqrt{\frac{L}{g}}
$$

質量 $m$ が入っていないこと、振れ幅 $\theta_0$ も入っていないことに注目してください。

では「小さい」とはどれくらいでしょうか。近似の誤差を数で見ます。$\sin\theta$ と $\theta$ を比べて、$\theta$ のほうが何 % 大きいかを出します。

```python
print("角度[度]   θ [rad]   sinθ     θ の誤差 [%]")
for deg in [1, 5, 10, 15, 20, 30, 45, 60, 90]:
    theta = np.radians(deg)
    err = (theta / np.sin(theta) - 1) * 100   # θ が sinθ より何 % 大きいか
    print(f"{deg:>7}  {theta:9.4f}  {np.sin(theta):7.4f}  {err:10.3f}")
```

10 度で約 0.5 %、20 度で約 2 %、30 度で約 5 % です。45 度では 11 %、90 度では 57 % も違います。ここで見たのは「$\sin\theta$ を $\theta$ で置き換える誤差」です。周期のずれは、この誤差が振れの間じゅう平均されて効くので、もっと小さくなります（あとで見ます）。

### やってみよう

上のセルの角度のリスト `[1, 5, 10, ...]` に 2 と 3 を足して実行し、角度が 2 倍になると誤差が何倍になるかを調べましょう。1 度と 2 度で比べると、約 4 倍（角度の 2 乗に比例）になっているはずです。

## 小さい振れの周期と、質量によらないこと

小さい振れの周期 $T_0=2\pi\sqrt{L/g}$ を、数で見ましょう。重力加速度は、国際的に決められた標準値 $g=9.80665\ \mathrm{m/s^2}$ を使います（`scipy.constants` に入っています。実際の $g$ は場所で少し違い、赤道付近で約 9.78、極に近い所で約 9.83 m/s² です。この回では標準値で計算します）。

```python
from scipy.constants import g   # 標準重力加速度 9.80665 [m/s^2]
print(f"g = {g} m/s^2")

for L in [0.25, 1.0, 4.0]:       # 糸の長さ [m]
    T0 = 2 * np.pi * np.sqrt(L / g)
    print(f"L = {L:4.2f} m → T0 = {T0:.4f} s")
```

長さが 4 倍になると周期は 2 倍です（周期は $\sqrt{L}$ に比例）。長さ 1 m の振り子の周期は約 2.006 s で、1 往復がほぼ 2 秒です。

運動方程式に質量が無いので、質量を変えても周期は変わりません。数値で解いて確かめます。次のセルでは、運動方程式を `solve_ivp` で解き、周期を測る関数を作ります。`solve_ivp` は微分方程式を数値で解く関数で、`y = [角度, 角速度]` を渡します（教材2「力学」第1部 第6回「運動方程式をコンピュータで解く」で扱います）。周期は、放した位置から出発して、はじめて角度が 0（真下）を通る時刻の 4 倍としています（左右対称なので、1 往復の 1/4 です）。

```python
def pendulum_rhs(t, y, L):
    # y = [角度 θ [rad], 角速度 dθ/dt [rad/s]]
    return [y[1], -(g / L) * np.sin(y[0])]

def measure_period(theta0_deg, L=1.0, rtol=1e-10):
    """振れ角 theta0_deg [度] から静かに放したときの周期 [s] を、数値で解いて測る（m は現れない）。"""
    def cross_zero(t, y, L):
        return y[0]
    cross_zero.terminal = True     # 見つけたら計算をやめる
    cross_zero.direction = -1      # θ が正から負へ通る瞬間
    sol = solve_ivp(pendulum_rhs, [0, 20], [np.radians(theta0_deg), 0.0],
                    args=(L,), events=cross_zero, rtol=rtol, atol=1e-12)
    return 4 * sol.t_events[0][0]

print(f"T0 = {2 * np.pi * np.sqrt(1.0 / g):.5f} s")
print(f"数値で解いた周期（振れ 2 度）= {measure_period(2):.5f} s")
```

`pendulum_rhs` にも `measure_period` にも、質量が出てきません。振れ 2 度での数値解は $T_0$ とほぼ同じ値です（差は 0.0002 秒ほどで、2 度でも周期は $T_0$ より約 0.008 % 長いからです）。

ただし、「質量によらない」は **空気の抵抗を無視したとき** の話です。実際の振り子では空気の抵抗の効き方がおもりの質量で変わるので、軽いおもり（風船など）はすぐに止まってしまいます。弱まる振動は第4回「だんだん弱まる振動（減衰振動）」で扱います。

## 大きく振らせると、周期は延びる

運動方程式 $\ddot\theta=-(g/L)\sin\theta$ を、近似しないで数値で解きます。ここで、糸と棒の違いを断っておきます。糸でつるしたおもりは、**90 度を超える角度から放すと、糸がたるみます**。糸は引っぱることはできても、押すことはできません。角度 $\theta_0$ から静かに放したとき、糸が引く力は $S=mg(3\cos\theta-2\cos\theta_0)$ になります（この回の後半で出すエネルギー保存の式 $v^2=2gL(\cos\theta-\cos\theta_0)$ と、円運動の中心向きの式 $S-mg\cos\theta=mv^2/L$ を組み合わせると出ます。ここでは結果だけ使います）。90 度を超えて放すと $\cos\theta_0<0$ で、放した瞬間に $S<0$ となり、糸では支えられません。そこで、この回の大きな振れは、**重さが無視できる細い棒** の先におもりをつけた振り子で考えます。棒は押すこともできるので、おもりは円の上を動き続け、運動方程式は同じ $\ddot\theta=-(g/L)\sin\theta$ です（糸の振り子の場合も、90 度以内なら同じ式です）。

振れ角を 5 度から 170 度まで変えて、周期を測り、$T_0$ と比べます。

```python
L = 1.0                         # 長さ [m]
T0 = 2 * np.pi * np.sqrt(L / g) # 小さい振れの周期 [s]

print("振れ角[度]  周期[s]  T/T0")
for deg in [5, 10, 20, 45, 90, 120, 150, 170]:
    T_num = measure_period(deg, L)
    print(f"{deg:>8}  {T_num:8.4f}  {T_num / T0:6.4f}")
```

5 度では $T/T_0\approx1.0005$、10 度で 1.002、45 度で 1.04、90 度で 1.18、170 度では 2.4 倍にもなります。**大きく振らせるほど周期は長くなる** ことが、運動方程式から確かめられました。ブランコを大きくこぐと 1 往復にかかる時間が少し長くなるのは、このためです。

なぜ長くなるのでしょうか。$\sin\theta<\theta$ なので、大きく振れたときに真下に引き戻す力が、$\theta$ に比例する場合（単振動）よりも弱くなります。戻す力が弱ければ、ゆっくり動くので、周期が延びます。

振れ角による違いを、グラフでも見ておきます。振れ 10 度と 120 度で、時間変化の形を比べます。

```python
fig, ax = plt.subplots(figsize=(7, 4))
for deg in [10, 120]:
    sol = solve_ivp(pendulum_rhs, [0, 6], [np.radians(deg), 0.0], args=(L,),
                    t_eval=np.linspace(0, 6, 600), rtol=1e-10, atol=1e-12)
    ax.plot(sol.t, np.degrees(sol.y[0]) / deg, label=f"振れ角 {deg} 度から放す")
ax.set_xlabel("時間 t [s]")
ax.set_ylabel("角度 θ / θ0 [単位なし]")
ax.legend()
ax.grid(True)
plt.show()
```

縦軸を最初の角度で割ってあるので、どちらも 1 から始まります。10 度は三角関数（$\cos$）の形ですが、120 度では、端のあたりが平らで、真下を通る前後が急な、少し角ばった形になります。周期も、120 度のほうが長くなっています。

### やってみよう

`measure_period(60)` を求めて $T_0$ との比を出しましょう。第1回「この教材での AI の使い方」の例題3では、60 度で約 7 % 長くなっていました。この数値解でも約 7 % になりますか。

## 刻みを変えると、答えはどう変わるか

数値で解くときは、精度の設定を変えて答えが変わらないかを確かめる、という約束でした。2 通り見ます。

まず `solve_ivp` の許容誤差 `rtol` を変えて、振れ 120 度の周期を比べます。次に、いちばん単純なオイラー法（刻み $\Delta t$ ごとに「$\theta\leftarrow\theta+\dot\theta\Delta t$、$\dot\theta\leftarrow\dot\theta-(g/L)\sin\theta\,\Delta t$」と進める方法。教材2「力学」第1部 第6回「運動方程式をコンピュータで解く」で扱います）で 20 秒間解き、エネルギーがどう変わるかを見ます。振り子の単位質量あたりのエネルギー $e=\tfrac12L^2\dot\theta^2-gL\cos\theta$ [J/kg] は、本当は一定のはずなので、その変化が誤差の目安になります。

```python
print("rtol ごとの、振れ 120 度の周期")
for rtol in [1e-3, 1e-6, 1e-10]:
    print(f"  rtol = {rtol:.0e}：周期 = {measure_period(120, L, rtol=rtol):.6f} s")

def euler_energy_change(dt, theta0_deg=30, t_end=20.0):
    """オイラー法で t_end [s] まで進め、エネルギーが最初の何倍になったかを返す。"""
    theta, omega = np.radians(theta0_deg), 0.0
    e_of = lambda th, om: 0.5 * L**2 * om**2 - g * L * np.cos(th)
    # 高さの基準を真下にするため gL を足す（最初は止まっているので、位置エネルギーだけ）
    e0 = e_of(theta, omega) + g * L
    for _ in range(int(round(t_end / dt))):
        theta, omega = theta + omega * dt, omega - (g / L) * np.sin(theta) * dt
    return (e_of(theta, omega) + g * L) / e0

print("オイラー法で 20 秒（振れ 30 度）：エネルギーの変化（最初の何倍か）")
for dt in [0.01, 0.001, 0.0001]:
    print(f"  Δt = {dt:<7}：{euler_energy_change(dt):.4f} 倍")
```

`rtol` を粗くすると、周期が少しずれます（`1e-3` では 5 桁目あたりが変わります）が、`1e-6` 以下はほぼ同じです。一方オイラー法は、刻み 0.01 s では 20 秒間にエネルギーが 5 倍以上に増えてしまいます（振れがひとりでに大きくなる）。刻みを 1/10 にするごとに、増え方は大きく減り、0.0001 s でも約 2 % 残ります。刻みが粗いと、エネルギーが保存されないという形で誤差が出るので、**刻みを変えても答えが変わらないか** を見ることが大切です。この回のこれ以降の計算は、`solve_ivp` を `rtol=1e-10` で使います。

### やってみよう

`euler_energy_change(0.001, theta0_deg=5)` で、振れ 5 度のときのエネルギーの変化（最初の何倍か）を見ましょう。振れを小さくすれば誤差も小さくなりそうですが、30 度のとき（約 1.21 倍）と比べてどうでしょうか。オイラー法の誤差が、主に振れの大きさと刻みの大きさのどちらで決まっているかを考えましょう。

## エネルギー保存から、周期の積分の式を導く

厳密な周期を、式で出しましょう。エネルギー保存を使います。おもりの質量 $m$、速さ $v=L\dot\theta$ とすると、真下を基準とした高さは $L(1-\cos\theta)$ なので、全エネルギーは

$$
\tfrac12mL^2\dot\theta^2+mgL(1-\cos\theta)=\text{一定}
$$

です（教材2「力学」第1部 第10回「位置エネルギーとエネルギーの保存」で扱います）。$\theta=\theta_0$（最大の振れ）では $\dot\theta=0$ なので、一定の値は $mgL(1-\cos\theta_0)$ です。式に入れて、$\dot\theta$ について解くと

$$
\dot\theta^2=\frac{2g}{L}\left(\cos\theta-\cos\theta_0\right)
$$

となります。ここで、おもりが $\theta=0$ から $\theta=\theta_0$ まで動くのにかかる時間は、周期の 1/4 です。$\dot\theta=d\theta/dt$ なので、$dt=d\theta/\dot\theta$ を $0$ から $\theta_0$ まで足し合わせれば（積分すれば）よく、

$$
T=4\int_0^{\theta_0}\frac{d\theta}{\sqrt{\dfrac{2g}{L}\left(\cos\theta-\cos\theta_0\right)}}
=4\sqrt{\frac{L}{2g}}\int_0^{\theta_0}\frac{d\theta}{\sqrt{\cos\theta-\cos\theta_0}}
$$

が得られます。ここまでは高校の数学で追えます。この積分は、そのままでは初等的な関数では書けません。数値積分で、運動方程式を解いた周期と比べてみます（右端は分母が 0 になる積分なので、`quad` に任せます。`quad` は数値積分の関数で、端で値が発散しても収束する形なら計算できます）。

```python
def period_by_integral(theta0_deg, L=1.0):
    """エネルギー保存から出した周期の積分を、数値積分で計算する [s]。"""
    th0 = np.radians(theta0_deg)
    f = lambda th: 1.0 / np.sqrt(np.cos(th) - np.cos(th0))
    integral, _ = quad(f, 0, th0)
    return 4 * np.sqrt(L / (2 * g)) * integral

for deg in [20, 90, 150]:
    print(f"{deg:>4} 度：積分 {period_by_integral(deg):.6f} s、"
          f"運動方程式を解いた周期 {measure_period(deg):.6f} s")
```

2 つの方法の結果が、ほぼ一致しました。これで積分の式が合っていることが確かめられます。

さらに式変形をして、よく知られた形にします。$\cos\theta=1-2\sin^2(\theta/2)$ を使い、$k=\sin(\theta_0/2)$ とおくと、$\cos\theta-\cos\theta_0=2\bigl(k^2-\sin^2(\theta/2)\bigr)$ です。さらに $\sin(\theta/2)=k\sin\varphi$ と置き換える（$\theta$ が $0$ から $\theta_0$ まで動くとき、$\varphi$ は $0$ から $\pi/2$ まで動く）と、次のようにきれいな形になります（置き換えの途中の計算は省き、結果だけ示します）。

$$
T=4\sqrt{\frac{L}{g}}\int_0^{\pi/2}\frac{d\varphi}{\sqrt{1-k^2\sin^2\varphi}}
=4\sqrt{\frac{L}{g}}\,K(k^2),\qquad k=\sin\frac{\theta_0}{2}
$$

この積分は **第1種完全楕円積分** $K$ と呼ばれる関数で、初等的な関数では書けません。その値を求める方法には深入りせず、**結果だけ使います**。SciPy の `scipy.special.ellipk` の引数には、$k$ ではなく $m=k^2=\sin^2(\theta_0/2)$ を渡す点に注意してください（第1回「この教材での AI の使い方」と同じ注意です）。

```python
def period_ellipk(theta0_deg, L=1.0):
    """楕円積分による厳密な周期 [s]。ellipk には m = sin^2(θ0/2) を渡す。"""
    m = np.sin(np.radians(theta0_deg) / 2) ** 2
    return 4 * np.sqrt(L / g) * ellipk(m)

print("振れ角[度]  ellipk[s]   運動方程式の数値解[s]   積分の数値積分[s]")
for deg in [10, 45, 90, 150]:
    print(f"{deg:>8}  {period_ellipk(deg):9.6f}   {measure_period(deg):12.6f}"
          f"   {period_by_integral(deg):12.6f}")

# よくある間違い：ellipk に k = sin(θ0/2) をそのまま渡す
wrong = 4 * np.sqrt(1.0 / g) * ellipk(np.sin(np.radians(90) / 2))
print(f"90 度で k をそのまま渡すと {wrong:.4f} s（正しくは {period_ellipk(90):.4f} s）")
```

3 つの方法が一致します。小さい振れでは $K(0)=\pi/2$ なので、$T=4\sqrt{L/g}\cdot\pi/2=2\pi\sqrt{L/g}=T_0$ となり、小さい振れの式に戻ります。

### やってみよう

`ellipk(0)` を計算して、$\pi/2\approx1.5708$ になることを確かめましょう。振れ角を 179 度にして `period_ellipk(179)` を求めると、周期はどうなりますか（真上近くから放すので、とてもゆっくり動き出します）。

## 近似式 T ≈ T0(1 + θ0²/16) は、どこまで使えるか

楕円積分は、振れが小さいときには $m=\sin^2(\theta_0/2)$ が小さいので、$K(m)\approx\tfrac\pi2\left(1+\tfrac m4+\cdots\right)$ と展開できます（展開の式は、結果だけ使います）。$\sin(\theta_0/2)\approx\theta_0/2$ から $m\approx\theta_0^2/4$ なので、次の近似式が得られます（$\theta_0$ はラジアン）。

$$
T\approx T_0\left(1+\frac{\theta_0^2}{16}\right)
$$

小さな振れでは、周期が $T_0$ より $\theta_0^2/16$ だけ長くなる、という意味です。10 度（0.1745 rad）なら約 0.19 % です。どこまで使えるか、厳密な値と比べます。

```python
print("振れ角[度]  厳密 T/T0   近似 1+θ0²/16   近似の誤差[%]")
for deg in [5, 10, 20, 30, 45, 60, 90, 120, 150]:
    th0 = np.radians(deg)
    exact = period_ellipk(deg) / (2 * np.pi * np.sqrt(1.0 / g))
    approx = 1 + th0**2 / 16
    print(f"{deg:>8}  {exact:10.5f}  {approx:13.5f}  {(approx / exact - 1) * 100:12.3f}")
```

誤差は、30 度で 0.03 %、60 度でも約 0.4 % です。90 度になると約 2 %、120 度では約 7 % とずれが目立ってきて、150 度では 19 % も足りません。「周期を 1 % 以内の精度で知りたい」なら、およそ 70 度くらい（計算では約 73 度）まで使えることになります。時計や理科の実験で使う振り子は、ふつう 10 度以内で振らせるので、$T_0$ で十分です（10 度では、厳密な値との差は 0.2 % です）。

図にして、$T_0$、近似式、厳密な値を比べましょう。

```python
deg_arr = np.linspace(1, 150, 150)
th_arr = np.radians(deg_arr)
exact_ratio = np.array([period_ellipk(d) for d in deg_arr]) / (2 * np.pi * np.sqrt(1.0 / g))

plt.plot(deg_arr, exact_ratio, label="厳密（楕円積分）")
plt.plot(deg_arr, 1 + th_arr**2 / 16, "--", label="近似 $1+\\theta_0^2/16$")
plt.axhline(1.0, color="gray", linestyle=":", label="小さい振れの式 $T_0$")
plt.xlabel("最初の振れ角 [度]")
plt.ylabel("周期の比 T / T0 [単位なし]")
plt.legend()
plt.grid(True)
plt.show()
```

### やってみよう

近似式が厳密な値と 1 % 以内で合う最大の角度を、上のセルの `deg_arr`（1 度から 150 度まで 1 度おきの角度）と `exact_ratio` から探しましょう。`ok = np.abs((1 + th_arr**2 / 16) / exact_ratio - 1) < 0.01` で「1 % 以内か」を角度ごとに True / False で出し、`deg_arr[ok].max()` で True の中の最大の角度を取り出します。本文の「約 73 度」になりますか。

## 位相空間で見る：振れる運動と、回り続ける運動

ここまでは時間と角度のグラフでした。別の見方として、横軸に角度 $\theta$、縦軸に角速度 $\dot\theta$ をとって、運動を 1 本の線として描く図があります。**位相空間** の図といいます。点が時間とともに動いた跡を描きます。

棒の振り子（棒は軽く、伸び縮みしない）なら、真下で勢いよく打ち出せば、頂点を越えて回り続けます。先ほどの単位質量あたりのエネルギー $e$ を $L^2$ で割った量を $E=\tfrac12\dot\theta^2-(g/L)\cos\theta$ [1/s²] と書きます。$e$ が一定なので、$E$ も時間によらず一定です。すると、位相空間の中では、運動は $E$ が一定の線の上を動きます。そこで、$E$ が一定の線（等高線）に、いくつかの運動の軌跡を重ねて描きます。

```python
theta_grid = np.linspace(-2 * np.pi, 2 * np.pi, 400)
omega_grid = np.linspace(-8, 8, 400)
TH, OM = np.meshgrid(theta_grid, omega_grid)   # 角度と角速度の、縦横に並んだ格子点を作る
E = 0.5 * OM**2 - (g / L) * np.cos(TH)   # 単位質量あたりのエネルギーを L^2 で割った量 [1/s^2]

fig, ax = plt.subplots(figsize=(8, 5))
ax.contour(TH, OM, E, levels=np.linspace(-g / L, 3 * g / L, 15), colors="lightgray")

# 真下 (θ=0) を、いろいろな角速度で打ち出した運動の軌跡
omega_crit = 2 * np.sqrt(g / L)   # 真上にちょうど止まる境目の、真下での角速度 [rad/s]
for omega0, color in [(2.0, "tab:blue"), (4.0, "tab:blue"), (omega_crit, "tab:red"),
                      (6.5, "tab:green"), (-6.5, "tab:green")]:
    sol = solve_ivp(pendulum_rhs, [0, 4], [0.0, omega0], args=(L,),
                    t_eval=np.linspace(0, 4, 800), rtol=1e-10, atol=1e-12)
    ax.plot(sol.y[0], sol.y[1], color=color, lw=1.8)
ax.set_xlim(-2 * np.pi, 2 * np.pi)
ax.set_ylim(-8, 8)
ax.set_xlabel("角度 θ [rad]")
ax.set_ylabel("角速度 dθ/dt [rad/s]")
ax.set_title("棒の振り子の位相空間（青：振れる、赤：境目、緑：回り続ける）")
ax.grid(True)
plt.show()
print(f"境目の角速度 2√(g/L) = {omega_crit:.3f} rad/s")
```

読み方は次のとおりです。

- **青い閉じた曲線**：振れる運動。$\theta$ は $-\theta_0$ から $\theta_0$ のあいだを往復し、軌跡は 1 周して元に戻ります。小さな振れでは $\theta=\theta_0\cos\omega t$、$\dot\theta=-\omega\theta_0\sin\omega t$ なので、軌跡は楕円になり、点はその上を回ります（第2回「単振動を式で解く（数学：三角関数と複素数で表す）」で見た「円の上を回る点」と同じ見方です）
- **緑の波打った線**：回り続ける運動。$\theta$ は一方向に増え続けて、$2\pi$ 進むたびに 1 回転します。角速度は上に来るとき（$\theta=\pm\pi$）が最小
- **赤い線**：ちょうど 2 つの運動の境目で、真上に止まりかけるぎりぎりの運動です。真下での角速度 $2\sqrt{g/L}$ から出発すると、真上に着くまで無限に長い時間がかかります。振れ 180 度に近づくと周期がいくらでも長くなる、という先ほどの計算の結果と同じことです

この図は、運動の全体を 1 枚で見られるのが利点です。時間のグラフを 1 つずつ描かなくても、「この打ち出し方なら、振れるか、回るか」が分かります。

### やってみよう

`omega0` を 5.5、6.0、6.5 のように、$2\sqrt{g/L}\approx6.26\ \mathrm{rad/s}$ をまたいで変えてみましょう。境目より少し小さいとき、少し大きいときで、軌跡の形はどう変わりますか。

## 実例：柱時計・ブランコ・重力加速度の測定

**柱時計**。1 往復が 2 秒（片道 1 秒）の振り子を作るには、長さ $L$ をいくらにすればよいでしょうか。$T_0=2\pi\sqrt{L/g}$ から $L=gT_0^2/(4\pi^2)$ です。

```python
T_target = 2.0                           # 1 往復の周期 [s]
L_clock = g * T_target**2 / (4 * np.pi**2)
print(f"周期 2 s の振り子の長さ = {L_clock:.4f} m")

# ブランコ：ぶら下げた支点から、乗っている人の重心までを L = 3 m と仮に見なす
L_swing = 3.0
print(f"ブランコ（L = {L_swing} m、小さな振れ）の周期 = {2 * np.pi * np.sqrt(L_swing / g):.3f} s")
print(f"大きく（60 度）振ると = {period_ellipk(60, L_swing):.3f} s")
```

長さは約 0.994 m、ほぼ 1 m です。昔はこの長さの振り子で 1 秒を刻む時計（「秒振り子」）が作られました。ブランコは、立ってこぐと重心が動くので、単純な振り子ではありませんが、おおまかに長さ 3 m の振り子と見て、周期は 3.5 秒ほどです。60 度まで大きく振ると、約 7 % 長くなって 3.7 秒ほどになります。

なお、時計の振り子は、温度で棒が伸び縮みすると $L$ が変わって周期が変わるので、実際の時計では温度の影響を小さくする工夫がされています。

**重力加速度の測定**。$T_0=2\pi\sqrt{L/g}$ を $g$ について解くと、$g=4\pi^2L/T_0^2$ です。振り子の長さ $L$ と周期 $T$ を測れば、$g$ が求められます。次は、仮に測った値（この数値は例として作ったものです）で試す計算です。糸の長さと、おもりの大きさを入れた支点から重心までの長さが $L=1.000\ \mathrm{m}$、振れ角 10 度で 20 往復の時間が $40.2\ \mathrm{s}$ だったとします。

```python
L_meas = 1.000        # 支点から重心までの長さ [m]（仮の測定値）
n = 20                # 往復の回数
t_total = 40.2        # 20 往復の時間 [s]（仮の測定値）
T_meas = t_total / n  # 1 往復の周期 [s]

g_simple = 4 * np.pi**2 * L_meas / T_meas**2
theta0 = np.radians(10)
g_corrected = g_simple * (1 + theta0**2 / 16) ** 2   # 振れが有限であることの補正

print(f"T = {T_meas:.4f} s")
print(f"g（小さい振れの式）= {g_simple:.4f} m/s^2")
print(f"g（10 度の補正あり）= {g_corrected:.4f} m/s^2")
print(f"標準値 {g} m/s^2 との差：{(g_simple / g - 1) * 100:+.2f} %、補正後 {(g_corrected / g - 1) * 100:+.2f} %")
```

20 往復をまとめて測るのは、ストップウォッチを押す人間の反応の遅れ（0.1 s くらい）を 20 往復で割って小さくするためです。10 度の補正をすると、標準値との差は 0.4 % から 0.02 % に縮みます。ただし実際の $g$ は、場所（緯度、標高、地下の様子）によって 0.5 % ほど違うので（赤道付近で約 9.78、極に近い所で約 9.83 m/s²）、標準値と 0.02 % まで合うのは、この仮の数値だからです。実測では、標準値と少し違って当たり前です。

## 例題

### 例題1

長さ $L=0.50\ \mathrm{m}$ の振り子の、小さい振れの周期 $T_0$ [s] を求めましょう。おもりの質量を 2 倍にすると周期はどうなりますか。式で説明してください。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。振り子の運動方程式 mLθ'' = -mg sinθ で、質量 m がどうなるかを知りたいです。」

### 例題2

振れ角 $\theta_0=40^\circ$、長さ $L=1.0\ \mathrm{m}$ の振り子について、(1) 厳密な周期（`ellipk`）、(2) 近似式 $T_0(1+\theta_0^2/16)$、(3) 小さい振れの式 $T_0$ を求め、(2) と (3) が (1) より何 % ずれているかを出しましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。scipy.special.ellipk の引数に、sin(θ0/2) ではなく何を渡すべきかを知りたいです。」

### 例題3

棒の振り子（$L=1.0\ \mathrm{m}$）を、真下で角速度 $\dot\theta_0=5\ \mathrm{rad/s}$ で打ち出しました。振れる運動になるか、回り続ける運動になるかを、境目の角速度 $2\sqrt{g/L}$ と比べて答え、`solve_ivp` で 3 秒間解いて、$\theta$ の最大値を調べて確かめましょう。振れる場合の最大の振れ角は何度ですか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。振り子のエネルギー保存の式から、真下の角速度が決まっているときに、最大の振れ角を求める式を知りたいです。」

### 例題4

長さ $L=0.80\ \mathrm{m}$ の振り子で、振れ角 15 度のとき、20 往復の時間が $36.0\ \mathrm{s}$ でした（例として作った値です）。小さい振れの式と、$(1+\theta_0^2/16)$ の補正の両方で $g$ を求め、標準値 9.80665 m/s² との差を出しましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。周期の式 T = 2π√(L/g)(1+θ0²/16) を g について解く手順を知りたいです。」

## この回のポイント

- 振り子の運動方程式は、重力の接線方向の成分から $\ddot\theta=-(g/L)\sin\theta$。質量は消える。$\sin\theta\approx\theta$ とすると単振動で、周期は $T_0=2\pi\sqrt{L/g}$（10 度で $\sin\theta\approx\theta$ の誤差は約 0.5 %、周期のずれは約 0.2 %）
- 大きく振らせると周期は延びる。エネルギー保存から周期の積分の式が出て、楕円積分 `ellipk(sin^2(θ0/2))`（引数は $k^2$）と一致する。$T\approx T_0(1+\theta_0^2/16)$ は、約 70 度までなら 1 % 以内
- 位相空間では、振れる運動は閉じた曲線、回り続ける運動は波打つ線で、境目が真下の角速度 $2\sqrt{g/L}$。数値で解くときは、刻みや `rtol` を変えて答えが変わらないかを確かめる

## 解答

### 例題1の解答

```python
L1 = 0.50
T01 = 2 * np.pi * np.sqrt(L1 / g)
print(f"T0 = {T01:.4f} s")
```

$T_0=2\pi\sqrt{0.5/9.80665}\approx1.419\ \mathrm{s}$ です。運動方程式 $mL\ddot\theta=-mg\sin\theta$ で両辺の $m$ が消えるので、質量を 2 倍にしても周期は変わりません（重力も 2 倍になるが、動かしにくさも 2 倍になるため。空気の抵抗は無視）。

### 例題2の解答

```python
L2, deg2 = 1.0, 40
T0_2 = 2 * np.pi * np.sqrt(L2 / g)
exact2 = period_ellipk(deg2, L2)
approx2 = T0_2 * (1 + np.radians(deg2)**2 / 16)
print(f"厳密 {exact2:.5f} s、近似式 {approx2:.5f} s、T0 {T0_2:.5f} s")
print(f"近似式のずれ {(approx2 / exact2 - 1) * 100:+.3f} %、T0 のずれ {(T0_2 / exact2 - 1) * 100:+.3f} %")
```

厳密な周期は約 2.0693 s で、近似式は約 2.0675 s（約 $-0.09\ \%$）、$T_0\approx2.0064\ \mathrm{s}$ は約 $-3.0\ \%$ ずれます。40 度でも、$T_0$ では周期を約 3 % 短く見積もります。補正をつけると、0.1 % 以下の精度になります。

### 例題3の解答

```python
L3, omega0_3 = 1.0, 5.0
omega_crit3 = 2 * np.sqrt(g / L3)
print(f"境目 {omega_crit3:.3f} rad/s、打ち出し {omega0_3} rad/s")

sol3 = solve_ivp(pendulum_rhs, [0, 3], [0.0, omega0_3], args=(L3,),
                 t_eval=np.linspace(0, 3, 3000), rtol=1e-10, atol=1e-12)
print(f"θ の最大値 = {np.degrees(sol3.y[0].max()):.1f} 度")

# エネルギー保存から：0.5 ω0^2 = (g/L)(1 - cosθmax)
cos_max = 1 - 0.5 * omega0_3**2 / (g / L3)
print(f"式から求めた最大の振れ角 = {np.degrees(np.arccos(cos_max)):.1f} 度")
```

境目は $2\sqrt{9.80665/1}\approx6.26\ \mathrm{rad/s}$ で、$5\ \mathrm{rad/s}$ はそれより小さいので、振れる運動です。最大の振れ角は、エネルギー保存 $\tfrac12\dot\theta_0^2=(g/L)(1-\cos\theta_{\max})$ から、$\cos\theta_{\max}=1-\dfrac{25/2}{9.80665}\approx-0.275$、つまり約 106 度です（数値解でも同じ値になります）。90 度を超えるので、棒の振り子でないと成り立たない運動です。

### 例題4の解答

```python
L4, deg4, n4, t4 = 0.80, 15, 20, 36.0
T4 = t4 / n4
g_a = 4 * np.pi**2 * L4 / T4**2
g_b = g_a * (1 + np.radians(deg4)**2 / 16) ** 2
print(f"T = {T4:.4f} s")
print(f"g（補正なし）= {g_a:.4f} m/s^2（標準値との差 {(g_a / g - 1) * 100:+.2f} %）")
print(f"g（補正あり）= {g_b:.4f} m/s^2（標準値との差 {(g_b / g - 1) * 100:+.2f} %）")
```

周期は $T=36.0/20=1.800\ \mathrm{s}$ です。補正なしの $g=4\pi^2L/T^2\approx9.75\ \mathrm{m/s^2}$（標準値より約 0.6 % 小さい）、15 度の補正（$T_0=T/(1+\theta_0^2/16)$ を使うので $g$ には $(1+\theta_0^2/16)^2$ をかける）をすると約 $9.83\ \mathrm{m/s^2}$（約 $+0.25\ \%$）になり、標準値との差が小さくなります。ただし、この数値は例として作ったもので、実際の $g$ も場所で 0.5 % ほど違うので、ぴったり合う必要はありません。

次の回：第4回「だんだん弱まる振動（減衰振動）」
