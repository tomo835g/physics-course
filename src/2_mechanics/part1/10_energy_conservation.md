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

# 教材2「力学」第1部 第10回　位置エネルギーとエネルギーの保存

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/2_mechanics/part1/10_energy_conservation.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

## この回でできるようになること

- 重力のする仕事が、道筋によらず高さの差だけで決まることをコードで確かめ、重力の位置エネルギー $mgh$ とばねの位置エネルギー $\tfrac{1}{2}kx^2$ を、単位つきで計算できる。「仕事が道筋によらない力（保存力）」と、そうでない力（摩擦）の違いを説明できる
- 保存力だけが仕事をするとき、力学的エネルギー $K + U$ が保存することを使って、ジェットコースターや振り子の速さを、高さから出せる
- 数値計算でエネルギーが保たれているかを、計算の確かめに使える。摩擦があると力学的エネルギーが減り、減った分は主に熱になる（全体のエネルギーは保存される）ことを説明できる

## 先に済ませておく回

第5回「いろいろな力（重力・垂直抗力・摩擦・ばねの力）」（重力・摩擦力・ばねの力）、第6回「運動方程式をコンピュータで解く」（オイラー法・半陰的オイラー法・`solve_ivp`）、第8回「ばねにつけたおもりの振動（単振動）」（単振動の式）、第9回「仕事と運動エネルギー（数学：内積と、積分で仕事を足し合わせる）」（仕事・内積・運動エネルギー）。

## 重力のする仕事は、道筋によらない

第9回「仕事と運動エネルギー（数学：内積と、積分で仕事を足し合わせる）」で、仕事は $W = \vec{F}\cdot\vec{s}$（細かく分けて足すなら $\sum \vec{F}\cdot\Delta\vec{r}$）だと学びました。ここで、問いを1つ立てます。

> 荷物を、地面の点 A から高さ $1.5\ \mathrm{m}$ の棚の点 B まで運ぶ。まっすぐ斜めに持ち上げても、先に横に運んでから持ち上げても、遠回りして一度高く持ち上げてから下ろしても、重力のする仕事は同じだろうか

地面の近く（高さの差が地球の半径よりずっと小さい範囲）では、重力は鉛直下向きの一定の力 $\vec{F} = (0, -mg)$ とみなせます。道筋を細かく分けた各区間の変位 $\Delta\vec{r} = (\Delta x, \Delta y)$ との内積は $-mg\,\Delta y$ で、**横向きの動き $\Delta x$ は仕事に効きません**（重力に垂直だからです）。足し合わせると、上がった分と下がった分が打ち消し合って、$-mg\,(y_B - y_A)$ だけが残るはずです。コードで確かめます。3つの道筋を作ります。

- 斜面：A から B へ、まっすぐ
- L字：A から真横に動いて、そこから真上に持ち上げる
- 曲がった道：途中で $4\ \mathrm{m}$ 近くの高さまで上がり、くねくね動きながら B に着く

```python
!pip install matplotlib-fontja
```

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib_fontja

g = 9.8                      # 重力加速度 [m/s^2]
m = 2.0                      # 荷物の質量 [kg]
A = np.array([0.0, 0.0])     # 出発点 [m]（x: 水平、y: 高さ）
B = np.array([4.0, 1.5])     # 到着点 [m]

n = 2000
s = np.linspace(0.0, 1.0, n + 1)        # 道筋のどこにいるか（0 から 1）

# 道筋1：斜面（まっすぐ）
path_slope = A + np.outer(s, B - A)     # np.outer：s の各値 × (B - A) を1行ずつ並べた表（各行が x, y）
# 道筋2：L字（先に横、次に縦）
path_L = np.concatenate([
    np.column_stack([np.linspace(A[0], B[0], n // 2 + 1), np.full(n // 2 + 1, A[1])]),
    np.column_stack([np.full(n // 2, B[0]), np.linspace(A[1], B[1], n // 2 + 1)[1:]]),
])
# 道筋3：曲がった道（途中で高く上がる。両端は A と B に合わせる）
path_curve = path_slope + np.column_stack([0.6 * np.sin(6 * np.pi * s), 3.0 * np.sin(np.pi * s)])

def work_of_gravity(path):
    """道筋に沿って、重力 (0, -mg) と各区間の変位の内積を足す [J]"""
    force = np.array([0.0, -m * g])
    steps = np.diff(path, axis=0)         # 各区間の変位ベクトル [m]
    return np.sum(steps @ force)          # @ は行ごとの内積（各区間の F・Δr）

for name, path in [("斜面", path_slope), ("L字", path_L), ("曲がった道", path_curve)]:
    print(name, "：重力のする仕事", round(work_of_gravity(path), 3), "J")
print("-mg × (高さの差) =", -m * g * (B[1] - A[1]), "J")

for path, label in [(path_slope, "斜面"), (path_L, "L字"), (path_curve, "曲がった道")]:
    plt.plot(path[:, 0], path[:, 1], label=label)
plt.xlabel("水平の位置 x [m]")
plt.ylabel("高さ y [m]")
plt.title("A から B への3つの道筋")
plt.legend()
plt.grid(True)
plt.show()
```

3つの道筋で、重力のする仕事は同じ $-29.4\ \mathrm{J}$（$= -mg \times 1.5\ \mathrm{m}$）です。負なのは、持ち上げるので重力は動きと逆向きに働くからです。長さがまったく違う道でも、**高さの差だけ**で決まりました。

これは、どんな力でも成り立つわけではありません。仕事が道筋によらず、出発点と到着点だけで決まる力を**保存力**といいます。言いかえると、ぐるっと一周して出発点に戻る道（閉じた道）では、保存力のする仕事は必ず $0$ です（行きと帰りで道を変えても仕事が同じなので、打ち消し合います）。重力は保存力です。次に見るように、ばねの力も保存力です（摩擦は違います）。地球から遠く離れて重力の大きさが変わる場合も、万有引力は保存力です（第13回「万有引力と惑星の動き」）。ただし、そのときの位置エネルギーは $mgh$ ではなくなります。

### やってみよう

`path_curve` の `3.0 * np.sin(np.pi * s)` を `6.0` や `-2.0`（一度下がってから上がる道）に変えても、仕事が変わらないことを確かめましょう。

## 重力の位置エネルギー $mgh$

保存力には、仕事を「蓄えておく量」として扱えるという良さがあります。物体が A から B に動くとき、保存力のする仕事 $W_{A\to B}$ を使って、**位置エネルギー**（ポテンシャルエネルギー）$U$ を次のように決めます。

$$U(B) - U(A) = -W_{A\to B}$$

保存力がした仕事の分だけ、位置エネルギーが減る、という約束です。重力のする仕事は、高さ $h_A$ から $h_B$ へ動くとき $-mg(h_B - h_A)$ なので、

$$U(h_B) - U(h_A) = mg(h_B - h_A) \quad\Longrightarrow\quad U = mgh$$

と選べます。**重力の位置エネルギー** $U = mgh$ です（$g$ を一定とみなせる地面の近くで使える式です。単位は $\mathrm{kg\cdot m/s^2\cdot m} = \mathrm{J}$）。高いところにある物は、落ちるときに重力が正の仕事をして、速くなれます。その分の「速くなれる可能性」が $mgh$ です。

どれくらいの大きさでしょうか。$1\ \mathrm{kg}$ の物を $1\ \mathrm{m}$ 持ち上げると約 $9.8\ \mathrm{J}$、体重 $60\ \mathrm{kg}$ の人が $10\ \mathrm{m}$（ビルの3階ほど）の高さにいると約 $5.9\ \mathrm{kJ}$ です。

**基準の高さは自由に選べます。** 約束の式に出てくるのは**差** $U(B) - U(A)$ だけなので、どこを $h = 0$ にしても構いません（床でも、机の上でも、海面でも）。基準を変えると $U$ の値は変わりますが、差は変わりません。そして、物理で意味を持つのは差（仕事、速さの変化）だけです。確かめます。

```python
m_p = 60.0                                  # 質量 [kg]
heights = {"1階（0 m）": 0.0, "2階（4 m）": 4.0, "3階（8 m）": 8.0}

for ref_name, ref in heights.items():
    # ref の高さを h = 0 とする（基準を選ぶ）
    U = {name: m_p * g * (h - ref) for name, h in heights.items()}
    diff = U["3階（8 m）"] - U["2階（4 m）"]
    print("基準:", ref_name, "  U(3階) =", round(U["3階（8 m）"]), "J,  U(2階) =", round(U["2階（4 m）"]), "J,  差 =", round(diff), "J")
```

基準によって $U$ の値は負にもなりますが、2階から3階への差はどれも同じ $2352\ \mathrm{J}$ です。

## ばねの位置エネルギー $\tfrac{1}{2}kx^2$

第9回「仕事と運動エネルギー（数学：内積と、積分で仕事を足し合わせる）」で、ばねの力のする仕事は、伸びを $x_1$ から $x_2$ にするとき

$$W = -\tfrac{1}{2}k(x_2^2 - x_1^2)$$

で、初めと終わりの伸びだけで決まる（途中で行き来しても同じ）ことを見て、「第10回で使う」と予告しました。つまり、ばねの力も保存力です。約束の式 $U(B) - U(A) = -W_{A\to B}$ に入れると

$$U(x_2) - U(x_1) = \tfrac{1}{2}k(x_2^2 - x_1^2) \quad\Longrightarrow\quad U = \tfrac{1}{2}kx^2$$

と選べます（自然の長さ $x = 0$ を基準にしました）。**ばねの位置エネルギー**です。伸びても縮んでも $x^2$ なので、$U \ge 0$ です。$k = 200\ \mathrm{N/m}$ のばねを $0.1\ \mathrm{m}$ 伸ばすと $1\ \mathrm{J}$ です。

重力とばねの位置エネルギーを、グラフにしてみましょう。

```python
k = 200.0                                   # ばね定数 [N/m]
x = np.linspace(-0.2, 0.2, 400)             # ばねの伸び [m]
h = np.linspace(0.0, 2.0, 400)              # 高さ [m]

fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
axes[0].plot(h, 1.0 * g * h)
axes[0].set_xlabel("高さ h [m]")
axes[0].set_ylabel("U = mgh [J]（m = 1 kg）")
axes[0].set_title("重力の位置エネルギー：直線")
axes[1].plot(x, 0.5 * k * x ** 2)
axes[1].set_xlabel("伸び x [m]")
axes[1].set_ylabel("U = kx²/2 [J]（k = 200 N/m）")
axes[1].set_title("ばねの位置エネルギー：放物線")
for ax in axes:
    ax.grid(True)
plt.tight_layout()
plt.show()
```

## 位置エネルギーと力の関係：グラフの坂

位置エネルギーのグラフには、力が隠れています。$U$ の定義から、$x$ 軸上を $\Delta x$ だけ動くとき、保存力 $F(x)$ のする仕事は $F\,\Delta x$ で、これが $-\Delta U$ に等しいので、$\Delta x$ を限りなく小さくすると

$$F(x) = -\frac{dU}{dx}$$

です（1次元の場合）。**力は、位置エネルギーのグラフの坂の傾きにマイナスを付けたもの**です。傾きが正（右上がり）なら、力は左向き。つまり、物体は「坂を下る向き」に力を受けます。ボールが斜面を転がり下りるのと同じイメージです。

確かめます。重力（高さ $y$ 方向）では $U = mgy$ なので $F = -mg$（下向き）、ばねでは $U = \tfrac{1}{2}kx^2$ なので $F = -kx$（フックの法則）です。SymPy で微分させます。

```python
import sympy as sp

x_s, k_s, m_s, g_s = sp.symbols("x k m g", positive=True)
print("重力：  -d(mgx)/dx   =", -sp.diff(m_s * g_s * x_s, x_s))
print("ばね：  -d(kx^2/2)/dx =", -sp.diff(k_s * x_s ** 2 / 2, x_s))
```

2つめは $-kx$ で、第5回「いろいろな力（重力・垂直抗力・摩擦・ばねの力）」のフックの法則と一致します。ばねの $U$ のグラフ（放物線）は、$x > 0$ では右上がりなので力は負（縮む向き）、$x < 0$ では右下がりなので力は正（伸びる向き）です。谷底の $x = 0$ が、力が $0$ のつりあいの位置です。

3次元の場合の $\vec{F} = -\nabla U$（勾配）は、教材1 第19回「坂の向き（勾配）と、線に沿って足す（線積分）」で扱います。この回では1次元だけです。

## 保存力と、そうでない力

仕事が道筋によらない力が保存力でした。では、そうでない力の例は、というと、**摩擦**です。粗い水平な床の上で、質量 $m$ の箱を点 A から点 B まで動かします。動摩擦力は、動く向きと逆向きに一定の大きさ $\mu' mg$ で働くので、仕事は $-\mu' mg\times$（**動いた道のりの長さ**）です。まっすぐ動かすのと、遠回りして動かすのとで、仕事が違ってしまいます。

```python
mu = 0.3                                   # 動摩擦係数
m_box = 2.0                                # 箱の質量 [kg]
f_fric = mu * m_box * g                    # 動摩擦力の大きさ [N]

# A(0, 0) から B(4, 0) まで、まっすぐ動かす道筋と、半円で遠回りする道筋
n = 4000
straight = np.column_stack([np.linspace(0.0, 4.0, n + 1), np.zeros(n + 1)])
angles = np.linspace(np.pi, 0.0, n + 1)
detour = np.column_stack([2.0 + 2.0 * np.cos(angles), 2.0 * np.sin(angles)])   # 半径 2 m の半円

def work_of_friction(path):
    """各区間で、摩擦力（動く向きと逆向き、大きさ一定）と変位の内積を足す [J]"""
    steps = np.diff(path, axis=0)
    lengths = np.linalg.norm(steps, axis=1)
    directions = steps / lengths[:, None]               # 動く向きの単位ベクトル（[:, None] は、各行をその行の長さで割るための形の変更）
    forces = -f_fric * directions                       # 摩擦力 [N]（動く向きと逆）
    return np.sum(np.sum(forces * steps, axis=1))

print("まっすぐ：摩擦力のする仕事", round(work_of_friction(straight), 2), "J")
print("半円    ：摩擦力のする仕事", round(work_of_friction(detour), 2), "J")
print("半円の長さ π×2 m による仕事 -f×(π×2) =", round(-f_fric * np.pi * 2.0, 2), "J")
```

同じ A から B でも、仕事は違います（まっすぐなら $-f \times 4\ \mathrm{m}$、半円なら $-f \times 2\pi\ \mathrm{m}$（半径 $2\ \mathrm{m}$ の半円の長さ））。仕事が道筋で変わるので、摩擦には「位置エネルギー」を決められません。**摩擦は保存力ではありません**（非保存力といいます）。

整理します。

- 保存力：重力、ばねの力（第13回「万有引力と惑星の動き」に出てくる万有引力もそうです）。位置エネルギーが決まる
- 保存力でない力：摩擦、空気の抵抗など。動く向きと逆に働き続けるので、道のりが長いほど、負の仕事が積み重なる
- 仕事をしない力：垂直抗力、振り子のひもの張力のように、動く向きに垂直に働く力は、常に仕事が $0$ です（第9回）

## 力学的エネルギーの保存

第9回の「仕事と運動エネルギーの関係」$K_B - K_A = W$ で、物体に働く力が**保存力だけ**（あるいは、仕事をしない力が混じっているだけ）のとき、$W$ は保存力のする仕事で、$W = -(U_B - U_A)$ です。入れて整理します。

$$K_B - K_A = -(U_B - U_A) \quad\Longrightarrow\quad K_A + U_A = K_B + U_B$$

運動エネルギーと位置エネルギーの和 $E = K + U$ を**力学的エネルギー**といいます。

> **力学的エネルギーの保存**：保存力だけが仕事をするとき、$E = \tfrac{1}{2}mv^2 + U$ は、運動の間ずっと一定である

高く持ち上げた物を落とすと、位置エネルギーが減って運動エネルギーが増えます。合計は変わりません。**途中の道筋の細かいことを知らなくても、初めと終わりの高さと速さの関係が出る**のが強みです（運動方程式を解かなくてよい）。

成り立つ条件に注意します。摩擦や空気の抵抗などの非保存力が仕事をすると、保存しません（あとで見ます）。

## 例：ジェットコースターの速さを高さから出す

コースターが高さ $h_0 = 40\ \mathrm{m}$ の頂上を速さ $v_0 = 2\ \mathrm{m/s}$ で出発します。コースターを、レールの上を滑る1つの点とみなし（車輪の回転などは考えない近似です）、摩擦や空気の抵抗を無視し、レールから離れないとすると、レールの垂直抗力は仕事をしないので、力学的エネルギーが保存します。高さ $h$ での速さは

$$\tfrac{1}{2}mv^2 + mgh = \tfrac{1}{2}mv_0^2 + mgh_0 \quad\Longrightarrow\quad v = \sqrt{v_0^2 + 2g(h_0 - h)}$$

です。**質量 $m$ が消えている**ことに注目します。乗っている人数に関係なく、同じ高さなら同じ速さです。

```python
h0 = 40.0     # 出発点の高さ [m]
v0 = 2.0      # 出発点での速さ [m/s]

def track_height(x):
    """コースの高さ [m]（x は水平の位置 [m]）：下って、上って、下って、小さく上がって、また下る"""
    return 39.0 * np.exp(-((x - 0.0) / 25.0) ** 2) \
         + 30.0 * np.exp(-((x - 100.0) / 20.0) ** 2) \
         + 15.0 * np.exp(-((x - 170.0) / 15.0) ** 2) + 1.0

x_track = np.linspace(0.0, 220.0, 600)
height = track_height(x_track)       # 出発点（x = 0）の高さは約 40 m
v_track = np.sqrt(v0 ** 2 + 2 * g * (h0 - height))

fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
axes[0].plot(x_track, track_height(x_track))
axes[0].axhline(h0 + v0 ** 2 / (2 * g), color="gray", linestyle="--", label="これより高い所へは行けない")
axes[0].set_ylabel("高さ h [m]")
axes[0].legend()
axes[1].plot(x_track, v_track)
axes[1].set_ylabel("速さ v [m/s]")
axes[1].set_xlabel("水平の位置 x [m]")
for ax in axes:
    ax.grid(True)
plt.show()

i_low = np.argmin(height)
print("一番低い所（高さ", round(height[i_low], 1), "m）の速さ:", round(v_track[i_low], 1), "m/s =", round(v_track[i_low] * 3.6), "km/h")
```

一番低い所では約 $28\ \mathrm{m/s}$（時速 $100\ \mathrm{km}$ ほど）です。グラフの速さの山と谷は、高さの谷と山に対応しています。2つめの山のように、出発点より低い山は越えられますが、$h_0 + v_0^2/(2g)$ より高い山があれば、そこで止まってしまいます。

### やってみよう

出発点の高さを $50\ \mathrm{m}$ にしたら、最低点での速さはどうなるでしょうか。式から予想してから確かめましょう。コースの形も合わせて変える必要があるので、`h0` を `50.0` に、`track_height` の中の `39.0` を `49.0` に、両方変えます（出発点の高さは $49 + 1 = 50\ \mathrm{m}$ になります）。

## 例：振り子の一番下での速さ

長さ $L = 1.0\ \mathrm{m}$ のひもに付けたおもりを、鉛直から $\theta_0 = 60^\circ$ の位置で静かに放します。一番下を通る速さは？ひもの張力は、動く向き（円の接線）に垂直なので仕事をしません。保存力は重力だけなので、力学的エネルギーが保存します。一番下を $h = 0$ とすると、放した位置の高さは $h_0 = L(1 - \cos\theta_0)$、速さは $0$ です。

$$mgL(1 - \cos\theta_0) = \tfrac{1}{2}mv^2 \quad\Longrightarrow\quad v = \sqrt{2gL(1 - \cos\theta_0)}$$

$\theta_0 = 60^\circ$ では $1 - \cos 60^\circ = 0.5$ なので、$v = \sqrt{gL} \approx 3.1\ \mathrm{m/s}$ です。

この結果を、運動方程式を数値で解いた結果と比べて確かめます。振り子の運動方程式 $\dfrac{d^2\theta}{dt^2} = -\dfrac{g}{L}\sin\theta$ は、教材3 第3回「振り子：小さく振れるときと大きく振れるとき」で詳しく扱います。ここでは、確かめのために使うだけです。

```python
from scipy.integrate import solve_ivp

L = 1.0                                   # ひもの長さ [m]
theta0 = np.radians(60)                   # 放す角度 [rad]

def pendulum(t, state):
    theta, omega = state                  # 角度 [rad]、角速度 [rad/s]
    return [omega, -g / L * np.sin(theta)]

sol = solve_ivp(pendulum, (0.0, 3.0), [theta0, 0.0], t_eval=np.linspace(0.0, 3.0, 3001), rtol=1e-10, atol=1e-12)
speed = np.abs(L * sol.y[1])              # おもりの速さ = L × 角速度 [m/s]
v_energy = np.sqrt(2 * g * L * (1 - np.cos(theta0)))

print("エネルギー保存から：", round(v_energy, 4), "m/s")
print("運動方程式を解いた数値の最大の速さ：", round(speed.max(), 4), "m/s")

# 各時刻の、速さと高さから、力学的エネルギー（質量 1 kg あたり）を計算してみる
height_p = L * (1 - np.cos(sol.y[0]))
E_p = 0.5 * speed ** 2 + g * height_p
print("力学的エネルギー（1 kg あたり）の最小・最大:", round(E_p.min(), 6), round(E_p.max(), 6), "J/kg")
```

2つの速さが一致し、力学的エネルギーも時間によらず一定です（質量 $1\ \mathrm{kg}$ あたりで比べました）。式を1行書くだけで答えが出るのが、エネルギー保存の強みです。

## 例：単振動でのエネルギーのやりとり

第8回「ばねにつけたおもりの振動（単振動）」の運動 $x = A\cos(\omega t)$（$\omega = \sqrt{k/m}$）で、エネルギーがどう入れ替わるかを見ます。速度は $v = -A\omega\sin(\omega t)$ なので、

$$K = \tfrac{1}{2}mv^2 = \tfrac{1}{2}mA^2\omega^2\sin^2(\omega t),\qquad U = \tfrac{1}{2}kx^2 = \tfrac{1}{2}kA^2\cos^2(\omega t)$$

で、$m\omega^2 = k$ なので、$K + U = \tfrac{1}{2}kA^2$（一定）です。両端（$x = \pm A$）では全部が位置エネルギー、中心では全部が運動エネルギーです。

```python
m_o, k_o, A_o = 0.5, 200.0, 0.1            # 質量 [kg]、ばね定数 [N/m]、振幅 [m]
omega_o = np.sqrt(k_o / m_o)               # 角振動数 [rad/s]
T_o = 2 * np.pi / omega_o                  # 周期 [s]

t = np.linspace(0.0, 2 * T_o, 600)
x_o = A_o * np.cos(omega_o * t)
v_o = -A_o * omega_o * np.sin(omega_o * t)
K_o = 0.5 * m_o * v_o ** 2
U_o = 0.5 * k_o * x_o ** 2

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
axes[0].plot(t, K_o, label="運動エネルギー K")
axes[0].plot(t, U_o, label="位置エネルギー U")
axes[0].plot(t, K_o + U_o, "k--", label="K + U")
axes[0].set_xlabel("時間 t [s]")
axes[0].set_ylabel("エネルギー [J]")
axes[0].set_title("時間変化")
axes[0].legend()

xx = np.linspace(-A_o, A_o, 300)
axes[1].plot(xx, 0.5 * k_o * xx ** 2, label="位置エネルギー U")
axes[1].axhline(0.5 * k_o * A_o ** 2, color="k", linestyle="--", label="全エネルギー E")
axes[1].set_xlabel("位置 x [m]")
axes[1].set_ylabel("エネルギー [J]")
axes[1].set_title("位置の関数として（E - U が運動エネルギー）")
axes[1].legend()
for ax in axes:
    ax.grid(True)
plt.tight_layout()
plt.show()
print("周期 T =", round(T_o, 3), "s、全エネルギー ½kA² =", 0.5 * k_o * A_o ** 2, "J、最大の K =", round(K_o.max(), 3), "J")
```

左のグラフで、$K$ と $U$ は周期 $T$ の半分の周期で交互に増減し、足すと一定です。右のグラフでは、全エネルギーの横線と放物線 $U$ の間の高さが、その位置での運動エネルギーです。放物線と横線が交わる $x = \pm A$ が、折り返し点（$K = 0$）で、おもりはそこから先（$U > E$ の領域）には行けません。

## 数値計算の確かめに使う：エネルギーは保たれているか

運動方程式を数値で解いたとき、答えが正しいかを確かめる強力な方法が、**エネルギーが保たれているかを見る**ことです。第6回「運動方程式をコンピュータで解く」で、オイラー法ではばねのエネルギーが増え続け、半陰的オイラー法では増えずに振れるだけだと見ました。保存力だけの運動なら、本当はエネルギーは一定なので、ずれは計算のせいだと分かります。同じ計算を、この回の言葉で比べ直します。このセルは、第6回と同じ関数を書き直したので、これだけで動きます。

```python
m_n, k_n = 1.0, 100.0           # おもりの質量 [kg]、ばね定数 [N/m]
x_init, v_init = 0.1, 0.0       # 初めの位置 [m] と速度 [m/s]

def energy(x, v):
    """力学的エネルギー K + U [J]"""
    return 0.5 * m_n * v ** 2 + 0.5 * k_n * x ** 2

def euler_spring(dt, t_end):
    """オイラー法：位置も速度も、同じ古い値から更新する"""
    n = int(round(t_end / dt))
    x = np.zeros(n + 1)
    v = np.zeros(n + 1)
    x[0], v[0] = x_init, v_init
    for i in range(n):
        x[i + 1] = x[i] + v[i] * dt
        v[i + 1] = v[i] - k_n / m_n * x[i] * dt
    return np.arange(n + 1) * dt, x, v

def semi_implicit_spring(dt, t_end):
    """半陰的オイラー法：先に速度、次に新しい速度で位置"""
    n = int(round(t_end / dt))
    x = np.zeros(n + 1)
    v = np.zeros(n + 1)
    x[0], v[0] = x_init, v_init
    for i in range(n):
        v[i + 1] = v[i] - k_n / m_n * x[i] * dt
        x[i + 1] = x[i] + v[i + 1] * dt
    return np.arange(n + 1) * dt, x, v

t_end = 3.0
E0 = energy(x_init, v_init)
t_e, x_e, v_e = euler_spring(0.01, t_end)
t_s, x_s, v_s = semi_implicit_spring(0.01, t_end)
sol = solve_ivp(lambda t, s: [s[1], -k_n / m_n * s[0]], (0.0, t_end), [x_init, v_init],
                t_eval=t_e, rtol=1e-10, atol=1e-12)

plt.plot(t_e, energy(x_e, v_e) / E0, label="オイラー法")
plt.plot(t_s, energy(x_s, v_s) / E0, label="半陰的オイラー法")
plt.plot(sol.t, energy(sol.y[0], sol.y[1]) / E0, "k--", label="solve_ivp")
plt.xlabel("時間 t [s]")
plt.ylabel("力学的エネルギー / 初めの値")
plt.title("数値計算でエネルギーは保たれるか（dt = 0.01 s）")
plt.legend()
plt.grid(True)
plt.show()

print("オイラー法の最後のエネルギー / 初め:", round(energy(x_e[-1], v_e[-1]) / E0, 2))
print("半陰的オイラー法の最小・最大 / 初め:", round((energy(x_s, v_s) / E0).min(), 3), round((energy(x_s, v_s) / E0).max(), 3))
```

オイラー法は、3秒で初めの約 $20$ 倍まで増えます。半陰的オイラー法は、初めの値のまわりで $\pm 5\%$ ほど振れるだけで、増え続けません。`solve_ivp` は、ほぼ一定です。オイラー法は「**一方向にずれ続ける**ので、長く計算するほど悪くなる」のに対し、半陰的オイラー法は「ずれが一定の幅に収まる」ところが違います（刻みを変えたときの様子は、第6回で詳しく見ました）。保存力だけの運動を長い時間追うときは、エネルギーを見れば、どちらの計算が信用できるかが分かります。逆に言うと、**エネルギーが保たれていても、答えが正しいとは限りません**（第6回で見たように、半陰的オイラー法は周期が少しずれます）。確かめの1つの道具として使います。

### やってみよう

`euler_spring(0.01, t_end)` と `semi_implicit_spring(0.01, t_end)` の `0.01` を `0.001` に変えて、オイラー法の増え方と、半陰的オイラー法の振れ幅がどう変わるかを見ましょう。

## 摩擦があると：力学的エネルギーは減り、熱になる

摩擦のような非保存力が仕事をするときは、力学的エネルギーは保存しません。第9回の仕事と運動エネルギーの関係で、仕事を、保存力のする仕事と非保存力のする仕事 $W_{\mathrm{nc}}$ に分けると、$K_B - K_A = -(U_B - U_A) + W_{\mathrm{nc}}$ なので、

$$(K_B + U_B) - (K_A + U_A) = W_{\mathrm{nc}}$$

です。**力学的エネルギーの変化は、非保存力のする仕事に等しい**。摩擦は $W_{\mathrm{nc}} < 0$ なので、力学的エネルギーは減ります。

減った力学的エネルギーは、なくなったのではありません。ほとんどは、こすれ合う面や周りの物の温度を上げる**熱**になります（一部は音などにもなります）。熱も含めたエネルギー全体は保存される、というのが、エネルギーの保存の一般的な言い方です（熱とエネルギーの関係は、教材5「熱力学」で詳しく扱います）。

質量 $2\ \mathrm{kg}$ の物体が、傾き $30^\circ$、長さ $3\ \mathrm{m}$ の斜面を、静かに滑り下りるとします。動摩擦係数を $\mu' = 0.2$ として、運動方程式を数値で解き、エネルギーの収支を見ます。斜面に沿って下向きを正にした位置を $s$ とすると、加速度は $a = g(\sin\theta - \mu'\cos\theta)$ です（第5回の重力と摩擦力の成分）。

```python
m_f = 2.0                      # 質量 [kg]
theta_f = np.radians(30)       # 斜面の角度
mu_f = 0.2                     # 動摩擦係数
L_f = 3.0                      # 斜面の長さ [m]

def slide(t, state):
    s_, v_ = state             # 斜面に沿った位置 [m]、速度 [m/s]
    return [v_, g * (np.sin(theta_f) - mu_f * np.cos(theta_f))]

def reach_end(t, state):
    return state[0] - L_f      # 下端に着いたら 0 になる
reach_end.terminal = True

sol = solve_ivp(slide, (0.0, 10.0), [0.0, 0.0], events=reach_end, rtol=1e-10, atol=1e-12)
v_end = sol.y[1, -1]

K_end = 0.5 * m_f * v_end ** 2                         # 下端での運動エネルギー [J]
U_loss = m_f * g * L_f * np.sin(theta_f)               # 位置エネルギーの減少 [J]
heat = mu_f * m_f * g * np.cos(theta_f) * L_f          # 摩擦力の大きさ × 道のり [J]

print("位置エネルギーの減少:", round(U_loss, 2), "J")
print("下端での運動エネルギー:", round(K_end, 2), "J")
print("摩擦で熱などになった分 f×L:", round(heat, 2), "J")
print("K + 熱 =", round(K_end + heat, 2), "J（位置エネルギーの減少と一致）")
print("摩擦がなければ下端の速さ:", round(np.sqrt(2 * g * L_f * np.sin(theta_f)), 2), "m/s、摩擦ありの速さ:", round(v_end, 2), "m/s")
```

位置エネルギーの減少 $29.4\ \mathrm{J}$ のうち、約 $10\ \mathrm{J}$ が熱など（摩擦力の大きさ $\times$ 滑った道のり）になり、残りが運動エネルギーになっています。運動エネルギーと熱の合計が、位置エネルギーの減少に一致します。

## 実例：斜面を滑り下りるのと、真下に落ちるのと、どちらが速い？

高さ $h$ のところから、摩擦のない斜面を滑り下りる物体と、同じ高さから真下に落ちる物体とでは、地面での速さはどうでしょうか。どちらも力学的エネルギーが保存するので、$\tfrac{1}{2}mv^2 = mgh$ から $v = \sqrt{2gh}$ で、**同じ速さ**です（斜面の角度にも、道筋の形にもよりません。垂直抗力は仕事をしないからです）。ここでは物体が転がらずに滑る（点とみなせる）とします。ボールのように転がる物は、エネルギーの一部が回転に使われるので、少し遅くなります（第21回「滑らずに転がる運動（坂を転がる球と円柱）」で扱います）。

ただし、**かかる時間は違います**。エネルギーの保存は、速さだけを教えてくれて、時間は教えてくれません。時間は運動方程式から出します。真下に落ちるときは $h = \tfrac{1}{2}gt^2$ から $t = \sqrt{2h/g}$、角度 $\theta$ の斜面では、加速度 $g\sin\theta$ で長さ $h/\sin\theta$ を進むので $t = \dfrac{1}{\sin\theta}\sqrt{2h/g}$ です。$h = 1\ \mathrm{m}$ で比べます。

```python
h_drop = 1.0                                   # 高さ [m]
print("真下に落ちる：時間", round(np.sqrt(2 * h_drop / g), 2), "s、速さ", round(np.sqrt(2 * g * h_drop), 2), "m/s")
for deg in [60, 30, 10]:
    th = np.radians(deg)
    a_slope = g * np.sin(th)                   # 斜面に沿った加速度 [m/s^2]
    length = h_drop / np.sin(th)               # 斜面の長さ [m]
    t_slope = np.sqrt(2 * length / a_slope)    # length = a t^2 / 2 から
    print(f"斜面 {deg}°：時間", round(t_slope, 2), "s、速さ", round(a_slope * t_slope, 2), "m/s")
```

着いたときの速さはどれも約 $4.4\ \mathrm{m/s}$ ですが、$10^\circ$ の斜面では真下に落ちるときの約 $6$ 倍の時間がかかります。

## 例題

前の2つは値やコードを少し変えるだけの問題、後ろの2つは自分で考えて書くものです。まず自分で考えてから、一番下の解答を見てください。

### 問1

質量 $0.50\ \mathrm{kg}$ のボールを、地面から速さ $12\ \mathrm{m/s}$ で真上に投げ上げます。空気の抵抗を無視して、最高点の高さを、力学的エネルギーの保存から求めましょう。`h0`・`v0` を使った、ジェットコースターの式を参考にします。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：

```text
答えは言わずに、ヒントを1つだけください。
最高点では速さがいくつになるかと、地面を基準にしたときの位置エネルギーがいくつかを考えて、保存の式をどう立てればよいですか。
```

### 問2

ばね定数 $k = 400\ \mathrm{N/m}$ のばねを $0.10\ \mathrm{m}$ 縮めて、質量 $0.20\ \mathrm{kg}$ の物体を押し当て、静かに放します。摩擦のない水平な床で、ばねが自然の長さに戻ったときの物体の速さは何 $\mathrm{m/s}$ でしょうか。ばねの位置エネルギーが運動エネルギーに変わるとして求めましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：

```text
答えは言わずに、ヒントを1つだけください。
ばねが縮んでいるときの位置エネルギーと、自然の長さに戻ったときの位置エネルギーは、それぞれいくつですか。
```

### 問3

高さ $5.0\ \mathrm{m}$ の滑り台を、質量 $30\ \mathrm{kg}$ の子どもが静かに滑り出して、下で速さ $8.0\ \mathrm{m/s}$ になりました。(a) 摩擦がなければ、下での速さは何 $\mathrm{m/s}$ だったでしょうか。(b) 摩擦で熱になったエネルギーは何 $\mathrm{J}$ でしょうか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：

```text
答えは言わずに、ヒントを1つだけください。
滑り台の上と下で、力学的エネルギーがいくつずつあるかを比べると、何が分かりますか。
```

### 問4

上のばね（$m = 1.0\ \mathrm{kg}$、$k = 100\ \mathrm{N/m}$、初めの伸び $0.1\ \mathrm{m}$）を、半陰的オイラー法で、$dt = 0.01\ \mathrm{s}$ と $dt = 0.05\ \mathrm{s}$ で $10\ \mathrm{s}$ まで計算し、力学的エネルギーの初めの値からのずれの最大値を比べましょう。$dt$ を5倍にすると、ずれはおよそ何倍になるでしょうか（予想してから確かめましょう）。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：

```text
答えは言わずに、ヒントを1つだけください。
上のコードの semi_implicit_spring を、刻みと終わりの時間を変えて呼ぶには、どこを変えればよいですか。
```

## この回のポイント

- 保存力（重力・ばねの力）のする仕事は、道筋によらず初めと終わりの位置だけで決まる。そこで位置エネルギー $U$（$U(B) - U(A) = -W_{A\to B}$）が決まり、重力では $mgh$、ばねでは $\tfrac{1}{2}kx^2$。基準は自由で、差だけが意味を持つ。力は $F = -dU/dx$（グラフの坂を下る向き）
- 保存力だけが仕事をする（垂直抗力やひもの張力は仕事をしない）とき、力学的エネルギー $K + U$ は一定。道筋の細かいことを知らなくても、高さから速さが出る（質量によらない）。単振動では $K$ と $U$ が入れ替わる。数値計算では、エネルギーが保たれているかが、計算の確かめになる
- 摩擦などの非保存力が仕事をすると、力学的エネルギーは減る（変化 $= W_{\mathrm{nc}}$）。減った分は主に熱になり、熱も含めたエネルギー全体は保存される

## 解答

### 問1の解答

```python
m_a, v_a = 0.50, 12.0
h_max = v_a ** 2 / (2 * g)              # 0.5 m v^2 = m g h から
print("最高点の高さ:", round(h_max, 2), "m")
```

最高点で速さ $0$、地面で $h = 0$ なので、$\tfrac{1}{2}mv_a^2 = mgh$ から $h = v_a^2/(2g) = 144/19.6 \approx 7.3\ \mathrm{m}$ です。質量は式の中で消えます（$0.50\ \mathrm{kg}$ は答えに効きません）。

### 問2の解答

```python
k_b, x_b, m_b = 400.0, 0.10, 0.20
v_b = np.sqrt(k_b / m_b) * x_b           # 0.5 k x^2 = 0.5 m v^2 から
print("速さ:", round(v_b, 2), "m/s")
```

$\tfrac{1}{2}kx^2 = \tfrac{1}{2} \times 400 \times 0.10^2 = 2.0\ \mathrm{J}$ がすべて運動エネルギーになるので、$\tfrac{1}{2} \times 0.20\, v^2 = 2.0$ から $v = \sqrt{k/m}\,x = \sqrt{2000} \times 0.10 \approx 4.5\ \mathrm{m/s}$ です。

### 問3の解答

```python
m_c, h_c, v_real = 30.0, 5.0, 8.0
v_ideal = np.sqrt(2 * g * h_c)                       # 摩擦なし
heat_c = m_c * g * h_c - 0.5 * m_c * v_real ** 2     # 位置エネルギーの減少 - 実際の運動エネルギー
print("摩擦がなければ:", round(v_ideal, 2), "m/s")
print("熱になった分:", round(heat_c), "J")
```

(a) $v = \sqrt{2gh} = \sqrt{98} \approx 9.9\ \mathrm{m/s}$ です。(b) 位置エネルギーの減少 $mgh = 1470\ \mathrm{J}$ から、下での運動エネルギー $\tfrac{1}{2} \times 30 \times 8.0^2 = 960\ \mathrm{J}$ を引いた、約 $510\ \mathrm{J}$ が熱になりました。

### 問4の解答

```python
for dt in [0.01, 0.05]:
    _, xs, vs = semi_implicit_spring(dt, 10.0)
    dev = np.max(np.abs(energy(xs, vs) / E0 - 1.0))
    print("dt =", dt, "：エネルギーのずれの最大（初めに対する割合）:", round(dev, 4))
```

$dt = 0.01\ \mathrm{s}$ で約 $0.05$、$dt = 0.05\ \mathrm{s}$ で約 $0.33$ と、約6倍になります（おおよそ $dt$ に比例して大きくなりますが、$dt$ が大きいと比例より少し大きくなります。結果だけ使うと、このばねでは、ずれの最大は $\varepsilon/(1 - \varepsilon)$、$\varepsilon = \omega\,dt/2$ で、$dt = 0.01\ \mathrm{s}$ なら $\varepsilon = 0.05$、$dt = 0.05\ \mathrm{s}$ なら $\varepsilon = 0.25$ です）。どちらも時間がたっても増え続けず、一定の幅に収まります（$\omega\,dt$ が $2$ より小さい限り）。

次の回：第11回「運動量の保存と衝突」
