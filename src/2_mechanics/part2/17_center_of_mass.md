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

# 教材2「力学」第2部 第17回　たくさんの粒子の運動と重心

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/2_mechanics/part2/17_center_of_mass.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

## この回でできるようになること

- たくさんの粒子（または連続した物体）の重心の位置を、定義の式（和と、簡単な積分）で計算できる
- 内力は重心の運動に効かず、外力の和だけが重心を動かすことを、作用・反作用の法則から導いて説明できる。花火・割れる物体・ボートの上を歩く人の運動を、重心を使って解ける
- 運動エネルギーを「重心の運動の分」と「重心から見た運動の分」に分ける式と、角運動量を「重心の分」と「重心まわりの分」に分ける式を使える。ばねでつないだ粒子の数値計算で、これらを確かめられる

## 先に済ませておく回

第1部 第4回「運動の3つの法則（力と加速度）」（作用・反作用の法則）、第1部 第11回「運動量の保存と衝突」、第1部 第9回「仕事と運動エネルギー（数学：内積と、積分で仕事を足し合わせる）」、第1部 第14回「物を回そうとする働き（トルク）と角運動量の保存（数学：外積）」。第1部 第6回「運動方程式をコンピュータで解く」の数値計算の考え方と、第1部 第8回「ばねにつけたおもりの振動（単振動）」のばねの力も使います。第2部 第16回「動いている乗り物の中から見た運動（慣性力・遠心力・コリオリの力）」は読まなくても進められます。

## 回りながら飛ぶ物体にも、まっすぐ（放物線で）飛ぶ点がある

野球のバットや金づちを、回しながら投げ上げたとします。物体の各部分は、複雑な曲線を描いて動きます。ところが、物体の中に、ボールを投げたときと同じ**放物線**を描いて動く点が1つだけあります。花火の玉が空で割れて、いくつもの破片が四方へ飛んでも、破片の「平均の位置」は、割れる前と同じように、ゆっくり放物線を描き続けます。

この「平均の位置」が**重心**です。この回では、たくさんの粒子の集まり（物体）の運動が、重心の運動と、重心から見た運動に、きれいに分かれることを見ます。第1部では、物体を1つの点（質点）とみなしてきました。その点は、実は重心のことだったのです。

まず、金づちのような物体を、2つの点（重い頭と、軽い柄）で表して、回しながら投げた様子を描きます。頭は $1.0\ \mathrm{kg}$、柄は $0.2\ \mathrm{kg}$、2点の距離は $0.4\ \mathrm{m}$ とします（見やすいように決めた値です）。空気の抵抗は無視します。回る速さは、仮に一定の $\omega = 10\ \mathrm{rad/s}$ とします（これが成り立つ理由は、この回の最後に説明します）。

```python
!pip install matplotlib-fontja
```

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib_fontja

g = 9.8   # 重力加速度 [m/s^2]（高校でよく使う値）

m_head, m_handle, d = 1.0, 0.2, 0.4   # 頭と柄の質量 [kg]、2点の距離 [m]
M = m_head + m_handle
V0 = np.array([2.0, 6.0])             # 重心の初速度 [m/s]（水平、鉛直）
omega = 10.0                           # 回る角速度 [rad/s]

t = np.linspace(0, 2 * V0[1] / g, 400)   # 投げてから、同じ高さに戻るまで [s]
cm = np.array([V0[0] * t, V0[1] * t - 0.5 * g * t**2])   # 重心の位置 [m]

phi = omega * t                                           # 棒の向きの角度 [rad]
unit = np.array([np.cos(phi), np.sin(phi)])               # 柄から頭へ向かう単位ベクトル
head = cm + (m_handle / M) * d * unit     # 重心から頭までは d * m_handle/M
handle = cm - (m_head / M) * d * unit     # 重心から柄までは d * m_head/M

fig, ax = plt.subplots(figsize=(8, 3.5))
ax.plot(head[0], head[1], color="tab:red", lw=1, label="頭")
ax.plot(handle[0], handle[1], color="tab:blue", lw=1, label="柄")
ax.plot(cm[0], cm[1], "k--", lw=2, label="重心")
for i in range(0, len(t), 25):    # 一定の時間おきに、棒を線で描く
    ax.plot([handle[0, i], head[0, i]], [handle[1, i], head[1, i]], color="gray", lw=0.8)
ax.set_xlabel("水平方向の位置 x [m]")
ax.set_ylabel("高さ y [m]")
ax.set_aspect("equal")
ax.legend()
plt.show()
```

頭と柄の軌跡は波打っていますが、黒い破線（重心）は、普通の放物線です。式で確かめると、重心の高さは $y = V_{0y}t - \tfrac12 g t^2$ で、同じ高さに戻る時刻は $2V_{0y}/g \approx 1.2\ \mathrm{s}$ です。重い頭ほど重心に近く、重心を中心に小さく回ります（重心から頭までは $0.4\times0.2/1.2 \approx 0.067\ \mathrm{m}$、柄までは約 $0.33\ \mathrm{m}$）。

## 重心の定義

質量 $m_1, m_2, \dots, m_N$ の粒子が、位置 $\vec r_1, \vec r_2, \dots, \vec r_N$ にあるとします。全質量を $M = m_1 + m_2 + \cdots + m_N$ とおき、**重心**の位置 $\vec R$ を

$$\vec R = \frac{m_1\vec r_1 + m_2\vec r_2 + \cdots + m_N\vec r_N}{M} = \frac{1}{M}\sum_{i=1}^{N} m_i\vec r_i$$

と定義します。質量で重みをつけた、位置の平均です。成分で書けば $X = \sum m_i x_i / M$ などです。単位は長さ（m）で、次元もそろっています（分子は kg m、分母は kg）。

- 2つの粒子なら、重心は2点を結ぶ線の上にあり、重い方に近づきます。$\vec R = \vec r_1 + \dfrac{m_2}{m_1+m_2}(\vec r_2 - \vec r_1)$ と書けるので、重心は、$m_2$ が重いほど $\vec r_2$ に近い側にあります（上の金づちの例で、重心が頭に近かった理由です）
- 重心の位置は、座標の原点の選び方に依存しません（原点を $\vec a$ だけずらすと、$\vec r_i$ も $\vec R$ も同じだけずれます）

```python
# 3つの粒子の重心を計算する
masses = np.array([1.0, 2.0, 3.0])                     # 質量 [kg]
positions = np.array([[0.0, 0.0], [3.0, 0.0], [0.0, 4.0]])   # 位置 [m]（行が粒子、列が x, y）

M_total = masses.sum()
R = (masses[:, None] * positions).sum(axis=0) / M_total   # 重心 [m]
print(f"全質量 M = {M_total} kg、重心 R = {R} m")
```

重い粒子（$3\ \mathrm{kg}$、$(0, 4)$）の方へ寄った位置になります。

### 連続した物体の重心：和が積分になる

棒や板のように、粒子が連続して並ぶ物体では、物体を小さな部分に切って、1つの部分の質量 $dm$ を粒子の質量とみなし、和を積分に置き換えます。

$$\vec R = \frac{1}{M}\int \vec r\,dm,\qquad M = \int dm$$

長さ $L$ の細い棒（太さは無視）で、位置 $x$ での線密度（単位長さあたりの質量）が $\lambda(x)$ なら、$dm = \lambda(x)\,dx$ で、$X = \dfrac{1}{M}\int_0^L x\,\lambda(x)\,dx$ です。

- 密度が一様（$\lambda$ が一定）なら、$M = \lambda L$、$X = \dfrac{1}{\lambda L}\cdot\dfrac{\lambda L^2}{2} = \dfrac L2$ で、棒の真ん中です
- 一様でない例：一方の端ほど重い棒、$\lambda(x) = \lambda_0(1 + x/L)$（$x = L$ の端が、$x = 0$ の端の2倍の密度）。SymPy で計算します

```python
import sympy as sp

x, L, lam0 = sp.symbols("x L lambda_0", positive=True)
lam = lam0 * (1 + x / L)                          # 線密度 [kg/m]
M_rod = sp.integrate(lam, (x, 0, L))              # 全質量
X_rod = sp.integrate(x * lam, (x, 0, L)) / M_rod  # 重心の位置
print("全質量 M =", sp.simplify(M_rod))
print("重心 X   =", sp.simplify(X_rod))
```

$M = \tfrac32\lambda_0 L$、$X = \tfrac59 L \approx 0.56L$ です。重い端（$x=L$）の側へ、真ん中より少しずれています。重心の位置を、一様な物体では形から（棒の真ん中、円板の中心など）、そうでない物体ではこの積分から求めます。複雑な形は、実際は数値積分や、吊るして実験して求めます。

### やってみよう

上の SymPy のコードで、線密度を $\lambda(x) = \lambda_0(1 + x/L)$ から $\lambda_0(1 + (x/L)^2)$ に変えると、重心はどこになりますか。真ん中より、どちら側ですか。

## 内力と外力

粒子の集まり（**系**）を考えます。粒子 $i$ に働く力を、2種類に分けます。

- **内力**：系の中の、ほかの粒子から受ける力。粒子 $j$ から $i$ への力を $\vec F_{ij}$ と書く。ばねの力、粒子どうしの引力・反発力、ひもの張力など
- **外力**：系の外から受ける力 $\vec F_i^{\mathrm{ext}}$。重力、床からの力、空気の抵抗、人が手で押す力など

どこまでを「系」に入れるかは、こちらで決めます。たとえば、金づちを系にすれば、投げる手の力と重力は外力です。金づちの頭と柄の間にはたらく力は内力です。

## 重心の運動方程式：内力は打ち消し合う

粒子 $i$ の運動方程式は、

$$m_i\frac{d^2\vec r_i}{dt^2} = \vec F_i^{\mathrm{ext}} + \sum_{j\neq i}\vec F_{ij}$$

です。これを、全粒子について足し合わせます。

**右辺の内力の項**：$\sum_i\sum_{j\neq i}\vec F_{ij}$ には、$\vec F_{ij}$ と $\vec F_{ji}$ が必ず対になって入っています。作用・反作用の法則（第1部 第4回「運動の3つの法則（力と加速度）」）から $\vec F_{ji} = -\vec F_{ij}$ なので、対ごとに打ち消し合い、内力の和は $\vec 0$ です。第1部 第4回では「作用・反作用の2つの力は別々の物体に働くので、打ち消し合わない」と学びました。1つ1つの粒子の運動方程式では、その通りです。ここで打ち消し合うのは、全部の粒子の式を足し合わせたときです。

**左辺**：質量が一定なら、$\sum_i m_i\dfrac{d^2\vec r_i}{dt^2} = \dfrac{d^2}{dt^2}\sum_i m_i\vec r_i = M\dfrac{d^2\vec R}{dt^2}$ です（重心の定義 $\sum m_i\vec r_i = M\vec R$ を使った）。

合わせて、

$$\boxed{M\frac{d^2\vec R}{dt^2} = \sum_i\vec F_i^{\mathrm{ext}} = \vec F^{\mathrm{ext}}}$$

です。**重心は、全質量 $M$ を持つ1つの質点が、外力の和 $\vec F^{\mathrm{ext}}$ を受けたときと同じ運動をします**。内力がどれだけ複雑でも、関係ありません。外力の和は、どの粒子に力が働いているかに関係なく、ベクトルの和だけが効きます（ただし、あとで見るように、回転には、力が働く位置が効きます）。

この式から、次のことが言えます。

- 重力だけが働くなら、$\vec F^{\mathrm{ext}} = \sum m_i\vec g = M\vec g$（$g$ が場所によらず一定とみなせるとき）なので、$\dfrac{d^2\vec R}{dt^2} = \vec g$ です。重心は、1つの質点と同じ放物線を描きます。上の金づちの重心がそうでした。花火や、バラバラに飛ぶ破片も、空気の抵抗が無視できれば同じです
- 外力が無い（または、和が $0$）なら、重心は等速直線運動をします。宇宙で止まっている物体の中で、内部の力（爆発、人が動く）だけでは、重心は動けません
- 自分の髪を引っ張って、体を持ち上げることはできません（体の中の力は内力で、重心を動かせない）。跳び上がれるのは、床を押して、床から外力を受けるからです

## 全運動量と、重心の速度

全運動量 $\vec P = \sum_i m_i\vec v_i$ は、$\vec P = \dfrac{d}{dt}\sum_i m_i\vec r_i = M\dfrac{d\vec R}{dt} = M\vec V$ です。$\vec V = d\vec R/dt$ は重心の速度です。

$$\vec P = M\vec V,\qquad \frac{d\vec P}{dt} = \vec F^{\mathrm{ext}}$$

です。**全運動量は、全質量と重心の速度の積**です。外力の和が $\vec 0$ なら $\vec P$ は一定で、重心の速度 $\vec V$ も一定です。第1部 第11回「運動量の保存と衝突」の運動量の保存は、これの特別な場合でした。第1部では2つの物体で見ましたが、粒子がいくつあっても、内力が作用・反作用の法則に従う限り成り立ちます。

### 実例：空で割れる花火（爆発）

質量 $1.0\ \mathrm{kg}$ の玉が、最高点（高さ $45\ \mathrm{m}$）で、水平に $20\ \mathrm{m/s}$ で動いているときに、$0.6\ \mathrm{kg}$ と $0.4\ \mathrm{kg}$ の2つに割れ、重い方が、割れた直後に止まった（速度 $0$）とします。数値は、考えやすいように決めたものです。爆発の力は内力なので、割れる前後で全運動量は変わりません。空気の抵抗は無視します。

```python
m1, m2 = 0.6, 0.4                  # 割れた破片の質量 [kg]
M_shell = m1 + m2
V_shell = 20.0                      # 割れる直前の水平速度 [m/s]
h = 45.0                            # 割れた高さ [m]

# 運動量の保存： M_shell * V_shell = m1 * v1 + m2 * v2、 v1 = 0
v1 = 0.0
v2 = (M_shell * V_shell - m1 * v1) / m2
print(f"軽い破片の水平速度：{v2:.1f} m/s")

# どちらも水平に出ていくので、落ちるまでの時間は同じ
t_fall = np.sqrt(2 * h / g)
x1, x2 = v1 * t_fall, v2 * t_fall                # 割れた場所を原点にした、落ちた位置 [m]
x_cm_landing = (m1 * x1 + m2 * x2) / M_shell     # 落ちた位置の重心
print(f"落ちるまで {t_fall:.2f} s、破片の位置 {x1:.1f} m と {x2:.1f} m")
print(f"その重心：{x_cm_landing:.1f} m、割れなかった場合の落下位置：{V_shell * t_fall:.1f} m")
```

破片の位置の重心は、割れなかったときの落下位置と一致します。割れた直後の重心は、割れる前と同じ速度で、同じ放物線を進み続けるからです。破片は、重心を挟んで、両側へ飛び分かれます。

## ばねでつないだ粒子を、数値で動かす

重心の運動は内力に関係ないことを、数値計算で確かめます。質量の異なる5つの粒子を、ばねでつなぎ、斜めに投げて、回転させながら飛ばします。

- 質量は $0.3,\ 0.5,\ 0.2,\ 0.4,\ 0.6\ \mathrm{kg}$、ばね定数は $k = 300\ \mathrm{N/m}$（どちらも、動きが見やすいように決めた値）
- 隣どうし、1つ飛ばしの粒子どうしを、ばねでつなぐ（自然の長さは、最初の距離）
- 外力は重力だけ。全員に $m_i\vec g$ が働く
- 最初の速度：重心の速度 $\vec V_0 = (3,\ 4)\ \mathrm{m/s}$ に、重心のまわりの回転（$\omega_0 = 6\ \mathrm{rad/s}$）と、乱数で決めた小さなばらつきを足す（乱数は固定）

数値の解き方は、第1部 第6回「運動方程式をコンピュータで解く」の刻み幅 $\Delta t$ ごとに進める方法で、ここでは**速度ベルレ法**を使います（オイラー法より、ばねの振動でエネルギーがずれにくい方法です）。1ステップは次の3つです。

1. $\vec r \leftarrow \vec r + \vec v\,\Delta t + \tfrac12\vec a\,\Delta t^2$
2. 新しい位置から、新しい加速度 $\vec a_{\mathrm{new}}$ を計算する
3. $\vec v \leftarrow \vec v + \tfrac12(\vec a + \vec a_{\mathrm{new}})\Delta t$

```python
def run(m, x0, v0, springs, k, l0, T, dt):
    """質点をばねでつなぎ、重力の下で動かす（速度ベルレ法）。
    m: 質量 (N,)、x0, v0: 初期位置・速度 (N,2)、springs: ばねでつなぐ組 (i,j) のリスト、
    k: ばね定数 [N/m]、l0: 各ばねの自然の長さ (len(springs),)、T: 時間 [s]、dt: 刻み [s]"""
    def accel(x):
        F = np.zeros_like(x)
        F[:, 1] -= m * g                       # 重力（外力）
        for (i, j), l in zip(springs, l0):
            dvec = x[j] - x[i]
            length = np.linalg.norm(dvec)
            f = k * (length - l) * dvec / length   # 伸びていれば、i は j の方へ引かれる
            F[i] += f                          # 内力：i が受ける力
            F[j] -= f                          # 反作用：j が受ける力（逆向き、同じ大きさ）
        return F / m[:, None]

    n = int(round(T / dt))
    xs, vs = np.zeros((n + 1,) + x0.shape), np.zeros((n + 1,) + x0.shape)
    xs[0], vs[0] = x0, v0
    a = accel(x0)
    for s in range(n):
        xs[s + 1] = xs[s] + vs[s] * dt + 0.5 * a * dt**2
        a_new = accel(xs[s + 1])
        vs[s + 1] = vs[s] + 0.5 * (a + a_new) * dt
        a = a_new
    return np.arange(n + 1) * dt, xs, vs

# --- 5つの粒子の初期条件 ---
rng = np.random.default_rng(0)                     # 乱数は固定
m5 = np.array([0.3, 0.5, 0.2, 0.4, 0.6])           # 質量 [kg]
x5 = np.array([[0.0, 0.0], [0.2, 0.05], [0.4, 0.0], [0.6, 0.1], [0.8, 0.0]])   # 位置 [m]
M5 = m5.sum()
R5 = (m5[:, None] * x5).sum(axis=0) / M5           # 重心 [m]
V0_5 = np.array([3.0, 4.0])                        # 重心の初速度 [m/s]
omega0 = 6.0                                       # 重心のまわりの回転 [rad/s]
rel = x5 - R5                                      # 重心から見た位置
v5 = V0_5 + omega0 * np.column_stack([-rel[:, 1], rel[:, 0]]) + rng.normal(0, 0.5, x5.shape)
# 重心の速度が V0_5 になるように、余分な平均を引いておく
v5 = v5 - (m5[:, None] * v5).sum(axis=0) / M5 + V0_5

springs5 = [(i, j) for i in range(5) for j in range(i + 1, 5) if j - i <= 2]
l0_5 = np.array([np.linalg.norm(x5[j] - x5[i]) for i, j in springs5])
k5, T5 = 300.0, 0.8                                # ばね定数 [N/m]、時間 [s]（約 2*4/g = 0.82 s で、出発の高さへ戻る）

t5, xs5, vs5 = run(m5, x5, v5, springs5, k5, l0_5, T5, dt=0.001)
```

重心の位置を、数値の結果（粒子の位置の質量平均）と、「質点が重力だけで動いた」とした放物線の式で比べます。

```python
def center_of_mass(m, xs):
    return (m[None, :, None] * xs).sum(axis=1) / m.sum()     # 時間ごとの重心 (n+1, 2)

R_num = center_of_mass(m5, xs5)
R_th = R5 + V0_5 * t5[:, None] + 0.5 * np.array([0.0, -g]) * t5[:, None]**2   # 放物線

print(f"重心の位置の最大のずれ：{np.abs(R_num - R_th).max():.2e} m")

fig, ax = plt.subplots(figsize=(8, 4))
for i in range(5):
    ax.plot(xs5[:, i, 0], xs5[:, i, 1], lw=0.8, label=f"粒子{i + 1}（{m5[i]} kg）")
ax.plot(R_num[:, 0], R_num[:, 1], "k-", lw=2.5, label="重心（数値）")
ax.plot(R_th[:, 0], R_th[:, 1], "w--", lw=1.2, label="放物線（理論）")
for s in range(0, len(t5), 100):     # 0.1 s おきの粒子の並び
    ax.plot(xs5[s, :, 0], xs5[s, :, 1], "o-", color="gray", ms=3, lw=0.6)
ax.set_xlabel("水平方向の位置 x [m]")
ax.set_ylabel("高さ y [m]")
ax.set_aspect("equal")
ax.legend(fontsize=7, loc="upper right")
plt.show()
```

各粒子の軌跡は、ばねの振動と回転で複雑ですが、黒い線（重心）は、白い破線（放物線の式）に重なります。ずれは、計算の丸め誤差の大きさ（$10^{-15}$ m くらい）です。

### 刻み幅を変えると、何が変わるか

刻み幅 $\Delta t$ を変えて、2つのものを比べます。この粒子の集まりのばねの振動には、いろいろな周期が混ざっていて、いちばん速いものは約 $0.08\ \mathrm{s}$ です。$\Delta t = 0.02\ \mathrm{s}$ では、その1周期を4歩ほどで進むので、粗い刻みです。

- 重心の位置の、放物線からのずれ
- 全エネルギー（運動エネルギー + ばねの位置エネルギー + 重力の位置エネルギー）の、最初からの最大のずれ

```python
def total_energy(m, xs, vs, springs, k, l0):
    kin = 0.5 * (m[None, :] * (vs**2).sum(axis=2)).sum(axis=1)
    pot_g = (m[None, :] * g * xs[:, :, 1]).sum(axis=1)
    pot_s = np.zeros(len(xs))
    for (i, j), l in zip(springs, l0):
        pot_s += 0.5 * k * (np.linalg.norm(xs[:, j] - xs[:, i], axis=1) - l)**2
    return kin + pot_g + pot_s

print("刻み dt [s] | 重心のずれ [m] | エネルギーのずれ [J]（全エネルギーに対する割合）")
for dt in [0.02, 0.005, 0.001, 0.0002]:
    t_, xs_, vs_ = run(m5, x5, v5, springs5, k5, l0_5, T5, dt)
    R_ = center_of_mass(m5, xs_)
    R_exact = R5 + V0_5 * t_[:, None] + 0.5 * np.array([0.0, -g]) * t_[:, None]**2
    E_ = total_energy(m5, xs_, vs_, springs5, k5, l0_5)
    dE = np.abs(E_ - E_[0]).max()
    print(f"{dt:10.4f} | {np.abs(R_ - R_exact).max():12.2e} | {dE:10.2e}（{dE / E_[0]:.2e}）")
```

重心のずれは、刻みによらず丸め誤差の大きさです。粒子1つ1つの動きは刻みの粗さの影響を受け（エネルギーがずれる。刻みを $1/5$ にすると、ずれは約 $1/25$ になります）、重心は影響を受けません。理由は、数値計算の中でも、ばねの力を $\vec F_{ij}$ と $-\vec F_{ij}$ のペアとして足していて、内力の和がぴったり $\vec 0$ になるからです（上の `run` の `F[i] += f` と `F[j] -= f`）。さらに、重力は一定なので、重心の加速度は、粒子ごとの刻みの粗さと関係なく $-g$ です。作用・反作用の法則を守った計算では、重心の運動は正しく出ます。逆に、ペアを崩すと（たとえば、反作用の力を忘れると）、重心が勝手に動き出します。

### やってみよう

`run` の中の `F[j] -= f` を消して（反作用を忘れて）、同じグラフを描いてみましょう。重心は、放物線から外れますか。それは、どの法則を破ったからですか（確かめたら、元に戻します）。

## 人とボート：外力が無ければ、重心は動かない

静かな水面に浮かぶボート（質量 $120\ \mathrm{kg}$）の、一方の端に立っている人（質量 $60\ \mathrm{kg}$）が、ボートの上を $3.0\ \mathrm{m}$ 歩いて、反対の端まで行きます。水の抵抗は、小さいとして無視します（数値は、考えやすいように決めたものです）。人もボートも、水平方向に外力を受けない（水の抵抗が無い）ので、水平方向の重心は動きません。人がボートに対して歩く距離は $d = 3.0\ \mathrm{m}$ です。ボートは、地面（水）に対して後ろへ動きます。

ボートの動く距離を $s$（人の歩く向きと逆向き）とすると、人は地面に対して $d - s$ だけ進みます。重心が動かない条件は、

$$m_{\text{人}}(d - s) = M_{\text{ボート}}\,s \quad\Longrightarrow\quad s = \frac{m_{\text{人}}}{m_{\text{人}} + M_{\text{ボート}}}\,d$$

です（ボートの重心は、ボートの真ん中にあるとして、ボートを1点として扱う）。

```python
m_person, M_boat, d_walk = 60.0, 120.0, 3.0    # 人 [kg]、ボート [kg]、人がボートに対して歩く距離 [m]
s_boat = m_person / (m_person + M_boat) * d_walk
s_person = d_walk - s_boat
print(f"ボートは {s_boat:.2f} m 後ろへ、人は地面に対して {s_person:.2f} m 前へ進む")

# 確かめ：質量で重みをつけた位置の平均（重心）が、歩く前と同じか
# 重心の位置の変化は、それぞれの変位（前向きを正）の、質量で重みをつけた平均
delta_cm = (m_person * s_person + M_boat * (-s_boat)) / (m_person + M_boat)
print(f"歩く前後の、重心の位置の変化：{delta_cm:.2e} m")
```

軽い人が地面に対して進む距離は $2.0\ \mathrm{m}$、重いボートが後ろへ動く距離は $1.0\ \mathrm{m}$ です。質量の比（$1:2$）の逆比になっています。実際は、水の抵抗でボートの動きが小さくなり、この数値は理想的な場合です。人が歩くための力は、ボートと人の間の内力ですが、人は足でボートを後ろへ押し、反作用でボートから前へ押されます。

## 運動エネルギーを、重心の分と重心から見た分に分ける

各粒子の速度を、重心の速度 $\vec V$ と、**重心から見た速度** $\vec v_i'$ に分けます。$\vec v_i = \vec V + \vec v_i'$ です。重心の定義から、$\sum_i m_i\vec v_i' = \vec 0$ です（重心から見て、全運動量が $0$）。運動エネルギーは、

$$K = \sum_i\frac12 m_i|\vec V + \vec v_i'|^2 = \frac12 M V^2 + \vec V\cdot\sum_i m_i\vec v_i' + \sum_i\frac12 m_i v_i'^2$$

で、真ん中の項は $\sum m_i\vec v_i' = \vec 0$ なので消えます。

$$\boxed{K = \frac12 MV^2 + K_{\mathrm{rel}},\qquad K_{\mathrm{rel}} = \sum_i\frac12 m_i|\vec v_i'|^2}$$

です。**運動エネルギー = 重心の運動エネルギー + 重心から見た運動エネルギー**（物体の中の振動や回転のエネルギー）です。

この分け方は、エネルギーの出入りを考えるときに役立ちます。内力は、重心の運動量を変えられないので、$\frac12MV^2$ は変えられません。変えられるのは $K_{\mathrm{rel}}$ だけです。

- 花火の爆発：割れる前は $K = \frac12\times1.0\times20^2 = 200\ \mathrm{J}$（全部が重心の分）。割れた後は、$K = \frac12\times0.4\times50^2 = 500\ \mathrm{J}$ で、重心の分は $200\ \mathrm{J}$ のまま、$K_{\mathrm{rel}}$ が $300\ \mathrm{J}$ に増えました。増えた $300\ \mathrm{J}$ は、火薬の化学エネルギーが変わったものです
- 第1部 第11回「運動量の保存と衝突」の、くっつく衝突：衝突の後、2つの物体は一体になって重心の速度で動き、$K_{\mathrm{rel}}$ が $0$ になります。失われたエネルギーは、衝突前の $K_{\mathrm{rel}}$ に等しく（熱や変形になる）、重心の分は失われません

粒子が2つだけのときは、$K_{\mathrm{rel}}$ を2つの粒子の相対速度 $\vec v_2 - \vec v_1$ で書けます。重心から見た速度は $\vec v_1' = -\dfrac{m_2}{m_1+m_2}(\vec v_2 - \vec v_1)$、$\vec v_2' = \dfrac{m_1}{m_1+m_2}(\vec v_2 - \vec v_1)$ なので（$m_1\vec v_1' + m_2\vec v_2' = \vec 0$ を確かめてください）、代入して整理すると

$$K_{\mathrm{rel}} = \frac12\mu|\vec v_2 - \vec v_1|^2,\qquad \mu = \frac{m_1m_2}{m_1+m_2}$$

です。$\mu$ を**換算質量**といいます（単位は kg）。花火の例では $\mu = 0.24\ \mathrm{kg}$、相対速度 $50\ \mathrm{m/s}$ で、$K_{\mathrm{rel}} = 300\ \mathrm{J}$ です。下のコードで確かめます。

```python
# 花火の例でエネルギーの分解を確かめる
K_before = 0.5 * M_shell * V_shell**2
K_after = 0.5 * m1 * v1**2 + 0.5 * m2 * v2**2
K_cm = 0.5 * M_shell * V_shell**2                 # 重心の運動エネルギー（爆発の前後で同じ）
K_rel = K_after - K_cm
mu = m1 * m2 / (m1 + m2)                           # 換算質量 [kg]
print(f"爆発前 {K_before:.0f} J、爆発後 {K_after:.0f} J、重心の分 {K_cm:.0f} J、重心から見た分 {K_rel:.0f} J")
print(f"確かめ：(1/2) mu (v2 - v1)^2 = {0.5 * mu * (v2 - v1)**2:.0f} J")

# ばねの粒子でも確かめる：時間ごとに、K = (1/2) M V^2 + K_rel か
V_t = (m5[None, :, None] * vs5).sum(axis=1) / M5            # 重心の速度 (n+1, 2)
K_t = 0.5 * (m5[None, :] * (vs5**2).sum(axis=2)).sum(axis=1)
v_rel = vs5 - V_t[:, None, :]
K_rel_t = 0.5 * (m5[None, :] * (v_rel**2).sum(axis=2)).sum(axis=1)
K_cm_t = 0.5 * M5 * (V_t**2).sum(axis=1)
print(f"K と (K_cm + K_rel) の最大のずれ：{np.abs(K_t - K_cm_t - K_rel_t).max():.2e} J")

fig, ax = plt.subplots(figsize=(7, 3.5))
ax.plot(t5, K_t, "k", label="全体の運動エネルギー K")
ax.plot(t5, K_cm_t, label="重心の分")
ax.plot(t5, K_rel_t, label="重心から見た分")
ax.set_xlabel("時間 t [s]")
ax.set_ylabel("運動エネルギー [J]")
ax.legend()
plt.show()
```

ばねの粒子では、重心の分が、投げ上げた物体のように、上りで減り下りで増えます（重力の位置エネルギーと行き来する）。重心から見た分は、ばねの伸び縮みで、ばねの位置エネルギーと行き来して振動します。

換算質量 $\mu = m_1m_2/(m_1+m_2)$ は、次の回（第18回「2つの天体の運動を1つにまとめて解く（二体問題とケプラーの法則）」）でも出てきます。

## 角運動量：重心の分と、重心まわりの分

角運動量 $\vec L = \sum_i\vec r_i\times m_i\vec v_i$（第1部 第14回「物を回そうとする働き（トルク）と角運動量の保存（数学：外積）」、原点のまわり）も、同じように分けられます。$\vec r_i = \vec R + \vec r_i'$、$\vec v_i = \vec V + \vec v_i'$ を代入し、$\sum m_i\vec r_i' = \vec 0$、$\sum m_i\vec v_i' = \vec 0$ で、掛け合わせの項が消えると、

$$\vec L = \vec R\times M\vec V + \sum_i\vec r_i'\times m_i\vec v_i' = \vec R\times\vec P + \vec L'$$

です。第1項は「重心の公転」、第2項 $\vec L'$ は「重心まわりの自転」にあたる角運動量です。

時間変化は、$\dfrac{d\vec L}{dt} = \sum_i\vec r_i\times\vec F_i^{\mathrm{ext}} + \sum_i\sum_{j\ne i}\vec r_i\times\vec F_{ij}$ です。内力の対 $(i,j)$ からは、$\vec r_i\times\vec F_{ij} + \vec r_j\times\vec F_{ji} = (\vec r_i - \vec r_j)\times\vec F_{ij}$ が出ます。内力が、2つの粒子を結ぶ線の方向を向いているとき（ばね・万有引力・クーロン力はそうです）、これは $\vec 0$ です。これを、作用・反作用の法則の強い形といいます（弱い形は $\vec F_{ji} = -\vec F_{ij}$ だけを言い、向きまでは言いません。動いている電荷どうしが及ぼし合う磁気の力では、強い形が成り立たないことがあり、弱い形さえ成り立たないこともあります。そのときは、電磁場も運動量を持つと考えて、保存の法則を立て直します）。強い形が成り立つとき、

$$\frac{d\vec L}{dt} = \sum_i\vec r_i\times\vec F_i^{\mathrm{ext}} = \vec\tau^{\mathrm{ext}}$$

で、**内力は、全体の角運動量も変えません**。外力のトルクだけが、角運動量を変えます。さらに、重心まわりの角運動量 $\vec L'$（$\vec v_i'$ は重心から見た速度）についても、重心が加速していても、同じ形の式が成り立ちます。

$$\frac{d\vec L'}{dt} = \sum_i\vec r_i'\times\vec F_i^{\mathrm{ext}}$$

（重心から見ると、慣性力 $-m_i\vec A$ が加わるように見えますが、そのトルクの和は $-\left(\sum m_i\vec r_i'\right)\times\vec A = \vec 0$ なので、効きません。慣性力は、第16回「動いている乗り物の中から見た運動（慣性力・遠心力・コリオリの力）」で扱いました。）

重力だけが外力で、$g$ が一定なら、重心まわりの重力のトルクの和は $\sum_i\vec r_i'\times m_i\vec g = \left(\sum m_i\vec r_i'\right)\times\vec g = \vec 0$ です。重心に重力が働いているのと同じで、**重力の下で、重心まわりの角運動量は変わりません**。放り投げられた金づちが、一定の速さで回り続ける理由です。冒頭の金づちのように、形の変わらない物体が1つの平面の中で回るときは、$L'$ は「回りにくさ」と角速度 $\omega$ の積になる（第20回「物体の回りにくさ（慣性モーメント）」で扱います）ので、$L'$ が一定なら $\omega$ も一定です（冒頭の仮定が成り立ちます）。

ばねの粒子で確かめます。平面の運動では、角運動量は $z$ 成分だけで、$L_z' = \sum m_i(x_i'v_{i,y}' - y_i'v_{i,x}')$ です。

```python
def spin_angular_momentum(m, xs, vs):
    """重心まわりの角運動量の z 成分 [kg m^2/s]（時間ごと）"""
    M_ = m.sum()
    R_ = (m[None, :, None] * xs).sum(axis=1) / M_
    V_ = (m[None, :, None] * vs).sum(axis=1) / M_
    r = xs - R_[:, None, :]          # 重心から見た位置
    v = vs - V_[:, None, :]          # 重心から見た速度
    return (m[None, :] * (r[:, :, 0] * v[:, :, 1] - r[:, :, 1] * v[:, :, 0])).sum(axis=1)

Lz = spin_angular_momentum(m5, xs5, vs5)
print(f"重心まわりの角運動量：最初 {Lz[0]:.4f}、最後 {Lz[-1]:.4f} kg m^2/s、"
      f"最大のずれ {np.abs(Lz - Lz[0]).max():.2e}")

fig, ax = plt.subplots(figsize=(7, 3.2))
ax.plot(t5, Lz)
ax.set_xlabel("時間 t [s]")
ax.set_ylabel("重心まわりの角運動量 L [kg m^2/s]")
ax.set_ylim(0, 1.2 * Lz.max())
plt.show()
```

ばねが伸び縮みして（この例では、ばねの長さが自然の長さから最大で2割ほど変わります）、形が変わり、粒子は複雑に動きますが、重心まわりの角運動量は、丸め誤差の範囲で一定です。形が変わっても、全体の回転の勢い（角運動量）は変わりません。第1部 第14回「物を回そうとする働き（トルク）と角運動量の保存（数学：外積）」で類推として見た、フィギュアスケートのスピン（腕を縮めると速く回る）は、この例です。

2つの天体が、万有引力だけで動く場合は、内力だけの系ですから、重心は等速直線運動をします。そのため、重心から見た相対運動だけを調べれば、2体の運動は全部分かります。これが、次の回（第18回「2つの天体の運動を1つにまとめて解く（二体問題とケプラーの法則）」）の主題です。

## 例題

前の2つは値やコードを少し変えるだけの問題、後ろの2つは自分で考えて書くものです。まず自分で考えてから、一番下の解答を見てください。

### 問1

質量 $1.0,\ 2.0,\ 3.0\ \mathrm{kg}$ の3つの粒子が、位置 $(0, 0),\ (3.0, 0),\ (0, 4.0)\ \mathrm{m}$ にあります。(a) 重心の位置を求めましょう。(b) 3つ目の粒子を $(0, 4.0)$ から $(0, 8.0)\ \mathrm{m}$ に動かすと、重心はどこへ動きますか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：

```text
答えは言わずに、ヒントを1つだけください。
3つの粒子の重心の x 座標と y 座標を、質量で重みをつけた平均として計算するには、どう式を立てますか。
```

### 問2

静かな氷の上に、質量 $50\ \mathrm{kg}$ の人Aと、質量 $70\ \mathrm{kg}$ の人Bが、$10\ \mathrm{m}$ 離れて立っています。AがBに向かって、ロープをたぐります（摩擦は無視できる）。2人は、Aの最初の位置から何 m の所で出会いますか。そのとき、A、B はそれぞれ何 m 動いていますか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：

```text
答えは言わずに、ヒントを1つだけください。
ロープを引く力は、2人にとって内力ですか、外力ですか。そのとき、2人の重心はどう動きますか。
```

### 問3

質量 $3.0\ \mathrm{kg}$ の玉が、高さ $20\ \mathrm{m}$ の最高点で、水平に $15\ \mathrm{m/s}$ で動いています。ここで $1.0\ \mathrm{kg}$ と $2.0\ \mathrm{kg}$ の2つに割れ、$1.0\ \mathrm{kg}$ の方は割れた直後の速度が $0$ でした。空気の抵抗は無視します。(a) $2.0\ \mathrm{kg}$ の破片の、割れた直後の速度を求めましょう。(b) 2つの破片が地面に落ちる位置は、割れた場所の真下から、それぞれ何 m ですか。それらの重心は、割れなかった場合の落下位置と一致しますか。(c) 爆発で増えた運動エネルギーを求めましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：

```text
答えは言わずに、ヒントを1つだけください。
爆発の力は内力なので、割れる前後で、全運動量について何が言えますか。割れた後、2つの破片が落ちるまでの時間は同じですか。
```

### 問4

質量 $0.4\ \mathrm{kg}$ の3つの粒子を、ばね定数 $300\ \mathrm{N/m}$ のばね3本で、一辺 $0.3\ \mathrm{m}$ の正三角形になるようにつなぎます（自然の長さも $0.3\ \mathrm{m}$）。重心の速度 $(2.0,\ 5.0)\ \mathrm{m/s}$ で、重心のまわりに角速度 $\omega_0 = 8\ \mathrm{rad/s}$ で回しながら投げます。上の `run` 関数を使って $0.9\ \mathrm{s}$ 動かし、(a) 重心が放物線に沿うこと、(b) 重心まわりの角運動量が一定であること、(c) $K = \frac12MV^2 + K_{\mathrm{rel}}$ が成り立つことを、数で確かめましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：

```text
答えは言わずに、ヒントを1つだけください。
正三角形に並べた3つの粒子の初期位置と、重心のまわりに角速度 ω で回すための初期速度を、NumPy でどう作りますか。
```

## この回のポイント

- 重心 $\vec R = \sum m_i\vec r_i / M$。連続した物体では和が積分 $\frac1M\int\vec r\,dm$ になる。内力は、作用・反作用の法則で対ごとに打ち消し合うので、重心は「質量 $M$ の質点が外力の和 $\vec F^{\mathrm{ext}}$ を受けた」ときと同じ運動をする（$M\ddot{\vec R} = \vec F^{\mathrm{ext}}$、全運動量 $\vec P = M\vec V$）。重力だけなら、重心は放物線を描く
- 爆発や、人がボートの上を歩くなど、内力では重心の運動は変わらない（外力の和が $\vec 0$ なら $\vec V$ は一定。空で割れた花火の重心は、重力だけで同じ放物線を描き続ける）。運動エネルギーは $K = \frac12MV^2 + K_{\mathrm{rel}}$ と分かれ、内力が変えられるのは $K_{\mathrm{rel}}$ だけ。内力が2粒子を結ぶ線の方向を向いていれば、角運動量も $\vec L = \vec R\times\vec P + \vec L'$ と分かれ、重力だけの下で $\vec L'$ は一定
- 数値計算では、作用・反作用のペアを守って力を足せば、刻みを粗くしても重心の運動は正しく出る（個々の粒子の動きとエネルギーは、刻みに依存してずれる）。成り立つ範囲：質量が変わらない系、$g$ が一定とみなせる大きさ

## 解答

### 問1の解答

```python
masses = np.array([1.0, 2.0, 3.0])
pos = np.array([[0.0, 0.0], [3.0, 0.0], [0.0, 4.0]])
R_a = (masses[:, None] * pos).sum(axis=0) / masses.sum()
print("(a) 重心：", R_a, "m")

pos_b = pos.copy()
pos_b[2] = [0.0, 8.0]                 # 3つ目の粒子を動かす
R_b = (masses[:, None] * pos_b).sum(axis=0) / masses.sum()
print("(b) 重心：", R_b, "m、動いた量：", R_b - R_a, "m")
```

(a) $X = (1.0\times0 + 2.0\times3.0 + 3.0\times0)/6.0 = 1.0\ \mathrm{m}$、$Y = (3.0\times4.0)/6.0 = 2.0\ \mathrm{m}$ なので、$(1.0,\ 2.0)\ \mathrm{m}$ です。(b) $Y = 3.0\times8.0/6.0 = 4.0\ \mathrm{m}$ で、重心は $(1.0,\ 4.0)\ \mathrm{m}$ へ動きます。動いた量は $\frac{m_3}{M}\times\Delta y = \frac36\times4.0 = 2.0\ \mathrm{m}$ で、重い粒子を動かした分の半分です。

### 問2の解答

```python
mA, mB, dist = 50.0, 70.0, 10.0
X_cm = mB * dist / (mA + mB)          # Aの最初の位置を原点、Bを dist の位置に置いた重心
print(f"出会う位置：Aの最初の位置から {X_cm:.2f} m")
print(f"A が動いた距離：{X_cm:.2f} m、B が動いた距離：{dist - X_cm:.2f} m")
```

ロープの力は2人の間の内力で、水平方向の外力は無い（摩擦なし）ので、重心は動きません。2人は重心で出会います。Aを原点、Bを $10\ \mathrm{m}$ の位置にとると、$X = 70\times10/120 \approx 5.83\ \mathrm{m}$ です。Aが約 $5.83\ \mathrm{m}$、Bが約 $4.17\ \mathrm{m}$ 動きます。軽いAの方が、よく動きます。

### 問3の解答

```python
mA3, mB3 = 1.0, 2.0
M3 = mA3 + mB3
V3, h3 = 15.0, 20.0
vA3 = 0.0
vB3 = (M3 * V3 - mA3 * vA3) / mB3            # (a) 運動量の保存
t3 = np.sqrt(2 * h3 / g)                      # 落ちるまでの時間
xA3, xB3 = vA3 * t3, vB3 * t3                 # (b) 落ちた位置
x_cm3 = (mA3 * xA3 + mB3 * xB3) / M3
K_before3 = 0.5 * M3 * V3**2
K_after3 = 0.5 * mA3 * vA3**2 + 0.5 * mB3 * vB3**2
print(f"(a) 2.0 kg の破片の速度：{vB3:.1f} m/s")
print(f"(b) 落下までの時間 {t3:.2f} s、位置 {xA3:.1f} m と {xB3:.1f} m、"
      f"重心 {x_cm3:.2f} m（割れなかった場合 {V3 * t3:.2f} m）")
print(f"(c) 運動エネルギーの増加：{K_after3 - K_before3:.1f} J")
```

(a) $3.0\times15 = 1.0\times0 + 2.0\,v$ から $v = 22.5\ \mathrm{m/s}$（水平、前向き）です。(b) 落ちるまでの時間は $\sqrt{2\times20/9.8}\approx2.02\ \mathrm{s}$。$1.0\ \mathrm{kg}$ の破片は真下（$0\ \mathrm{m}$）に落ち、$2.0\ \mathrm{kg}$ の破片は約 $45.5\ \mathrm{m}$ の所に落ちます。重心は約 $30.3\ \mathrm{m}$ で、割れなかった場合の落下位置 $15\times2.02\approx30.3\ \mathrm{m}$ と一致します。(c) 割れる前は $\frac12\times3.0\times15^2 = 337.5\ \mathrm{J}$、割れた後は $\frac12\times2.0\times22.5^2 = 506.25\ \mathrm{J}$ なので、増加は約 $168.8\ \mathrm{J}$ です。この増加が、$K_{\mathrm{rel}}$（重心から見た運動エネルギー）の増加で、重心の分は変わりません。

### 問4の解答

```python
m_t = np.full(3, 0.4)
side = 0.3
x_t = np.array([[0.0, 0.0], [side, 0.0], [side / 2, side * np.sqrt(3) / 2]])   # 正三角形
R_t = x_t.mean(axis=0)                           # 質量が同じなので、重心は3点の平均
V_t0 = np.array([2.0, 5.0])
w0 = 8.0
rel_t = x_t - R_t
v_t = V_t0 + w0 * np.column_stack([-rel_t[:, 1], rel_t[:, 0]])   # 重心の速度 + 回転
springs_t = [(0, 1), (1, 2), (0, 2)]
l0_t = np.full(3, side)

T_, xs_t, vs_t = run(m_t, x_t, v_t, springs_t, 300.0, l0_t, 0.9, dt=0.001)

# (a) 重心
R_num_t = center_of_mass(m_t, xs_t)
R_th_t = R_t + V_t0 * T_[:, None] + 0.5 * np.array([0.0, -g]) * T_[:, None]**2
print(f"(a) 重心の位置のずれ：{np.abs(R_num_t - R_th_t).max():.2e} m")

# (b) 重心まわりの角運動量
Lz_t = spin_angular_momentum(m_t, xs_t, vs_t)
print(f"(b) 角運動量：最初 {Lz_t[0]:.5f}、最大のずれ {np.abs(Lz_t - Lz_t[0]).max():.2e} kg m^2/s")

# (c) 運動エネルギーの分解
M_t = m_t.sum()
V_tt = (m_t[None, :, None] * vs_t).sum(axis=1) / M_t
K_tt = 0.5 * (m_t[None, :] * (vs_t**2).sum(axis=2)).sum(axis=1)
K_rel_tt = 0.5 * (m_t[None, :] * ((vs_t - V_tt[:, None, :])**2).sum(axis=2)).sum(axis=1)
K_cm_tt = 0.5 * M_t * (V_tt**2).sum(axis=1)
print(f"(c) K - (K_cm + K_rel) の最大のずれ：{np.abs(K_tt - K_cm_tt - K_rel_tt).max():.2e} J")
```

(a)(b)(c) のずれは、どれも丸め誤差の大きさ（$10^{-12}$ 程度以下）です。最初はばねが自然の長さなので、回り始めると、円運動に要る向心力が足りず、ばねが少し伸び、伸び縮みを繰り返して形が変わります。$\vec L'$ の初期値は、慣性モーメントにあたる量 $\sum m r'^2 = 3\times0.4\times(0.3/\sqrt3)^2 = 0.036\ \mathrm{kg\,m^2}$ に $\omega_0 = 8$ を掛けた約 $0.288\ \mathrm{kg\,m^2/s}$ です（慣性モーメントは、第20回「物体の回りにくさ（慣性モーメント）」で学びます）。

次の回：第18回「2つの天体の運動を1つにまとめて解く（二体問題とケプラーの法則）」
