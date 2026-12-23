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

# 教材1「物理のための数学」第1部 第15回　通してやってみる

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/1_math/part1/15_putting_it_together.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

**この回でできるようになること**

- 第1部の道具（次元、ベクトル、微分方程式の数値解、変数分離、テイラー展開、積分、偏微分）を、空気の抵抗がある投げ上げ 1 つの問題の中で、順に使って答えまで届かせられる
- 数値で出した答えを、「次元の見当」「極端な場合の式」「積分で別の道から出した値」の 3 つで確かめる習慣を、一続きの流れとして使える
- 減衰振動と共振を、複素数の道具で式にして、数値の解と照らして確かめられる。第1部の道具の一覧と、第2部で何を学ぶかを言える

**先に済ませておく回**：第1部の第1回〜第14回（この回は、全部の総まとめです。細かいところは、各段に書いた回に戻って読み返してください）

```python
!pip install matplotlib-fontja
```

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib_fontja
import sympy as sp
from scipy.integrate import solve_ivp, quad
```

## この回の進め方

第1回から第14回までは、1 回に 1 つ道具を作ってきました。でも、道具は、1 つずつ見ていても使えるようにはなりません。実際の問題は、「次元で見当をつけて、式を立てて、数値で解いて、別の方法で確かめて、誤差を見積もる」というように、いくつもの道具を順につなげて解くものです。

この回では、**空気の抵抗がある投げ上げ**を 1 つ最後まで解きます。テニスボールを斜めに打ち出して、どこに落ちるかを考えます。各段で、使う道具と、それを習った回を示します。

1. 次元で、終端速度の形の見当をつける（第2回）
2. 運動方程式をベクトルで書く（第7回、第8回）
3. `solve_ivp` で解き、刻みと `rtol` を変えて確かめる（第9回、第10回）
4. 抵抗が小さい極限を、テイラー展開で調べ、展開が使える範囲を確かめる（第6回、第11回）
5. 最高点の高さを、積分で別の道から出す（第4回）
6. 抵抗係数の誤差が、届く距離にどう効くかを、全微分で見積もる（第14回）

そのあとで、もう 1 つ、減衰振動と共振を、複素数を使って短くたどります（第12回、第13回）。

## 通しの問題：テニスボールを打ち出す

問題はこうです。質量 $m=0.057\ \mathrm{kg}$、直径 $d=0.067\ \mathrm{m}$ のテニスボールを、地面から速さ $v_0=25\ \mathrm{m/s}$、水平から $40^\circ$ 上向きに打ち出します。空気の抵抗があるとき、どこに落ちるでしょうか。

空気の抵抗は、速さが大きいと、速さの 2 乗に比例します（第11回「1階の微分方程式を解く（変数分離）」でやった形です）。大きさは

$$
F=\frac12\rho C_{\mathrm D}A\,v^2
$$

と書けます。$\rho$ は空気の密度、$A$ はボールを正面から見た断面積、$C_{\mathrm D}$ は形で決まる**抗力係数**（単位のない数）です。値は、次のようにおきます（どれも、大まかなよく知られた値です）。

- 空気の密度 $\rho=1.2\ \mathrm{kg/m^3}$（室温の地表付近）
- 抗力係数 $C_{\mathrm D}=0.55$（球形のボールで、よく使われる $0.5$ 前後の値）
- 断面積 $A=\pi(d/2)^2$ [m²]
- 重力加速度 $g=9.8\ \mathrm{m/s^2}$

```python
g = 9.8                 # 重力加速度 [m/s^2]
rho = 1.2               # 空気の密度 [kg/m^3]
cd = 0.55               # 抗力係数（単位なし）
mass = 0.057            # テニスボールの質量 [kg]
diameter = 0.067        # 直径 [m]
area = np.pi * (diameter / 2)**2    # 断面積 [m^2]

v0 = 25.0               # 打ち出す速さ [m/s]
theta0 = np.radians(40) # 打ち出す角 [rad]

print(f"断面積 A = {area:.3e} m^2")
```

## (1) 次元で、終端速度の形の見当をつける

まず、式を立てる前に、見当をつけます。空気の抵抗があると、落ちるボールは、いつか重力と抵抗がつり合って、それ以上速くならなくなります（**終端速度**、第11回）。この速さ $v_{\mathrm t}$ は、$mg$、$\rho$、$A$ のどんな組み合わせで決まるでしょうか。第2回「物理の量と単位、次元で式を確かめる」の方法で、べきの形を決めます。

$v_{\mathrm t}=(mg)^a\rho^bA^c$ とおいて、両辺の次元（質量 M、長さ L、時間 T）をそろえます。$mg$ は力で $\mathrm{M\,L\,T^{-2}}$、$\rho$ は $\mathrm{M\,L^{-3}}$、$A$ は $\mathrm{L^2}$、速さは $\mathrm{L\,T^{-1}}$ です。M、L、T のべきを比べると、$a$、$b$、$c$ の連立方程式になります。SymPy で解きます。

```python
a, b, c = sp.symbols("a b c")
eqs = [
    a + b - 0,                  # M のべき：(mg)^a と ρ^b の M の合計は 0
    a - 3 * b + 2 * c - 1,      # L のべき：速さの L は 1
    -2 * a + 1,                 # T のべき：速さの T は -1
]
print(sp.solve(eqs, [a, b, c]))
```

$a=\tfrac12$、$b=-\tfrac12$、$c=-\tfrac12$ で、

$$
v_{\mathrm t}\ \propto\ \sqrt{\frac{mg}{\rho A}}
$$

の形になります。次元からは、**係数（単位のない数）は決まらない**のでした（第2回）。そこで、重力 $mg$ と抵抗 $\tfrac12\rho C_{\mathrm D}Av_{\mathrm t}^2$ がつり合うとして出した係数を使うと、$v_{\mathrm t}=\sqrt{2mg/(\rho C_{\mathrm D}A)}$ です。次元から見当をつけた形が、合っています。数値にします。

```python
v_term = np.sqrt(2 * mass * g / (rho * cd * area))
print(f"終端速度 v_t = {v_term:.1f} m/s（時速 {v_term * 3.6:.0f} km）")
```

約 $21.9\ \mathrm{m/s}$（時速約 $79\ \mathrm{km}$）です。打ち出す速さ $25\ \mathrm{m/s}$ は、終端速度と同じくらいです。つまり、空気の抵抗は、無視できない大きさで効くと分かります。見当をつけた時点で、「空気がないときの放物運動の答えを、そのまま使ってはいけない」と分かったのが収穫です。

## (2) 運動方程式を、ベクトルで書く

水平を $x$、鉛直上向きを $y$ とします。位置 $\vec r=(x,y)$、速度 $\vec v=(v_x,v_y)$ です（第7回「ベクトル：向きと大きさのある量」）。力は、重力 $m\vec g=(0,-mg)$ と、空気の抵抗です。抵抗は、**速度と逆向き**で、大きさが $\tfrac12\rho C_{\mathrm D}Av^2$ です。速度と逆向きの単位ベクトルは $-\vec v/|\vec v|$ なので、

$$
\vec F_{\mathrm{drag}}=-\frac12\rho C_{\mathrm D}A\,|\vec v|\,\vec v
$$

と、ベクトルの式として書けます（大きさは $\tfrac12\rho C_{\mathrm D}A|\vec v|^2$ です）。$m\,d\vec v/dt=m\vec g+\vec F_{\mathrm{drag}}$ の両辺を $m$ で割ると、

$$
\frac{d\vec v}{dt}=\vec g-\kappa\,|\vec v|\,\vec v,\qquad \kappa=\frac{\rho C_{\mathrm D}A}{2m}
$$

です。成分に分けると、$|\vec v|=\sqrt{v_x^2+v_y^2}$（第8回「内積と外積」の $\sqrt{\vec v\cdot\vec v}$）を使って

$$
\frac{dv_x}{dt}=-\kappa|\vec v|\,v_x,\qquad
\frac{dv_y}{dt}=-g-\kappa|\vec v|\,v_y
$$

になります。次元を確かめましょう（第2回）。$\kappa|\vec v|v_x$ が加速度 $\mathrm{m/s^2}$ になるには、$\kappa$ の単位は $1/\mathrm m$ のはずです。$\rho C_{\mathrm D}A/m$ は $(\mathrm{kg/m^3})\cdot\mathrm{m^2}/\mathrm{kg}=1/\mathrm m$ で、合っています。$\kappa$ は、「重力を無視して一直線に進むとき、$1/\kappa$ [m] 進むと速さが $1/e$ になる距離」を表します。また、$\kappa=g/v_{\mathrm t}^2$ という関係もあります（つり合いの $g=\kappa v_{\mathrm t}^2$ から）。

```python
kappa = rho * cd * area / (2 * mass)     # 抵抗の係数 [1/m]
print(f"κ = {kappa:.4f} 1/m（1/κ = {1 / kappa:.1f} m）")
print(f"g / v_t^2 = {g / v_term**2:.4f} 1/m  ← κ と同じ")
```

$1/\kappa\approx49\ \mathrm m$ です。ボールが飛ぶ距離は数十 m なので、抵抗は無視できないことが、ここでも見えます。

もう 1 つ、式の符号が正しいかを、第8回の内積で確かめましょう。抵抗の力がする仕事の割合（仕事率）は、$\vec F_{\mathrm{drag}}\cdot\vec v$ です。抵抗が運動をじゃますなら、これは**いつも負**のはずです。

$$
\vec F_{\mathrm{drag}}\cdot\vec v=-\frac12\rho C_{\mathrm D}A\,|\vec v|\,(\vec v\cdot\vec v)=-\frac12\rho C_{\mathrm D}A\,|\vec v|^3<0
$$

となり、符号が合っています。

## (3) `solve_ivp` で解く：刻みと `rtol` を変えて確かめる

式は、速さ $|\vec v|$ が入るため、第11回の変数分離では解けません（$x$ 成分と $y$ 成分がからみます）。そこで、第10回「微分方程式をコンピュータで少しずつ解く（オイラー法）」の `solve_ivp` で解きます。2 階の式なので、位置と速度の組 $(x,y,v_x,v_y)$ の 1 階の式にします（第9回「微分方程式とは（変わり方の決まりから先を求める）」、第10回）。

地面に落ちた瞬間（$y=0$ で下向きに通るとき）に計算を止めるため、第10回でも使った `events` を使います。`events` に渡した関数（ここでは高さ $y$ を返す `hit_ground`）の値が 0 になる瞬間を、`solve_ivp` が見つけてくれます。`terminal = True` を付けるとその瞬間で計算を止め、`direction = -1` を付けると、値が正から負へ変わるとき（上から下へ横切るとき）だけを数えます（打ち出した瞬間の $y=0$ では止まりません）。見つけた瞬間の時刻と状態は、`t_events`、`y_events` に入ります。

```python
def rhs(t, state, kappa):
    # state = (x, y, vx, vy)。運動方程式の右辺
    x, y, vx, vy = state
    speed = np.hypot(vx, vy)                 # |v| = sqrt(vx^2 + vy^2)
    return [vx, vy, -kappa * speed * vx, -g - kappa * speed * vy]

def hit_ground(t, state, kappa):
    return state[1]                          # y = 0 になった瞬間を見つける
hit_ground.terminal = True                   # そこで計算を止める
hit_ground.direction = -1                    # 下向きに通るときだけ

def throw(kappa, v0, theta, rtol=1e-8, atol=1e-10, **options):
    state0 = [0.0, 0.0, v0 * np.cos(theta), v0 * np.sin(theta)]
    return solve_ivp(rhs, (0, 100), state0, args=(kappa,), events=hit_ground,
                     rtol=rtol, atol=atol, **options)

sol = throw(kappa, v0, theta0)
x_land = sol.y_events[0][0][0]
t_land = sol.t_events[0][0]
print(f"届く距離 = {x_land:.3f} m、飛んでいた時間 = {t_land:.3f} s")
print(f"空気がないとき：{v0**2 * np.sin(2 * theta0) / g:.3f} m")
```

届く距離は約 $34.15\ \mathrm m$、空気がないときの $62.8\ \mathrm m$ の半分ほどです。ボールの速さが終端速度と同じくらいなので、これだけ変わります。軌道を描きます。

```python
sol_dense = throw(kappa, v0, theta0, dense_output=True)   # 途中の値を取り出せるようにする
sol_vac = throw(0.0, v0, theta0, dense_output=True)       # 空気がない場合（κ = 0）

fig, ax = plt.subplots(figsize=(8, 3.5))
for s, label in [(sol_vac, "空気なし"), (sol_dense, "空気あり")]:
    tt = np.linspace(0, s.t_events[0][0], 300)
    xy = s.sol(tt)
    ax.plot(xy[0], xy[1], label=label)
ax.set_xlabel("水平の位置 x [m]")
ax.set_ylabel("高さ y [m]")
ax.set_aspect("equal")
ax.legend()
ax.grid()
plt.show()
```

空気があると、軌道は**左右が非対称**になります。上りより下りのほうが急で、頂点は着地点よりも手前に寄ります。

答えを信じる前に、第10回で習ったように、数値のやり方を変えても答えが変わらないかを見ます。`rtol`（許す相対誤差の大きさ）を小さくしていったときの、届く距離の変わり方です。ついでに、自分で書くオイラー法（第10回）で、刻み $h$ を小さくしたときも見ます。

```python
print("rtol を変える（solve_ivp）")
for rtol in [1e-2, 1e-4, 1e-6, 1e-8, 1e-10]:
    s = throw(kappa, v0, theta0, rtol=rtol)
    print(f"  rtol = {rtol:.0e}：{s.y_events[0][0][0]:.6f} m（計算点 {s.t.size} 個）")

def euler_range(h):
    # オイラー法で、着地の直前と直後の点を結んで、y = 0 の位置を出す
    state = np.array([0.0, 0.0, v0 * np.cos(theta0), v0 * np.sin(theta0)])
    while True:
        new = state + h * np.array(rhs(0.0, state, kappa))
        if new[1] < 0:
            frac = state[1] / (state[1] - new[1])
            return state[0] + frac * (new[0] - state[0])
        state = new

print("刻み h を変える（オイラー法）")
for h in [0.1, 0.01, 0.001]:
    print(f"  h = {h}：{euler_range(h):.4f} m")
```

`solve_ivp` は、`rtol` を $10^{-6}$ 以下にすれば、小数点以下 4 桁まで $34.1549\ \mathrm m$ で変わりません。オイラー法は、$h=0.1$ では $34.70\ \mathrm m$ で $0.5\ \mathrm m$ 以上ずれます。刻みを 10 分の 1 にするたびに、ずれが約 10 分の 1 になります（第10回の「誤差は刻みに比例」と合います）。`solve_ivp` が安心して使える、と確かめられました。この回の以後は `rtol=1e-8` を標準にします。

### やってみよう

- 打ち出す角を $30^\circ$、$45^\circ$、$55^\circ$ に変えて、軌道を重ねてみましょう。空気がないときは $45^\circ$ が一番遠くに届きますが、空気があるときはどうなるでしょうか
- 抗力係数 `cd` を $0.55$ から $0.3$ や $0.8$ に変えて、届く距離がどう動くかを見ましょう（これは (6) の偏微分につながります）

## (4) 抵抗が小さい極限：テイラー展開で調べる

数値の答えは、「極端な場合」の式と照らして確かめるのでした（第1回）。抵抗がないとき（$\kappa\to0$）は、よく知っている放物運動になります。では、**抵抗が小さいとき**、その答えからどれだけずれるでしょうか。それを式で見るため、斜めに投げる問題は難しいので、まっすぐ上に投げ上げる場合に絞ります。

上向きに投げ上げたとき、上昇中の速度 $v>0$ の式は $dv/dt=-g-\kappa v^2$ です（重力と抵抗が、どちらも下向きです）。高さ $y$ を独立変数にして、$\dfrac{dv}{dt}=\dfrac{dv}{dy}\dfrac{dy}{dt}=v\dfrac{dv}{dy}$（連鎖律、第3回。$dy/dt=v$ を使いました）と書くと、

$$
v\frac{dv}{dy}=-(g+\kappa v^2)
$$

となり、$y$ と $v$ の変数分離ができて、$dy=-\dfrac{v\,dv}{g+\kappa v^2}$ です（第11回）。$y=0$ で $v=v_0$、最高点 $y=H$ で $v=0$ なので、左辺を $0$ から $H$ まで、右辺を $v_0$ から $0$ まで積分します。定積分は、下端と上端を入れかえると符号が反対になるので、右辺のマイナスが消えて

$$
H=\int_0^{v_0}\frac{v\,dv}{g+\kappa v^2}=\frac{1}{2\kappa}\ln\!\left(1+\frac{\kappa v_0^2}{g}\right)
$$

です。$\int\dfrac{v\,dv}{g+\kappa v^2}=\dfrac{1}{2\kappa}\ln(g+\kappa v^2)$ は、置換 $u=g+\kappa v^2$ で出ます（第4回）。SymPy で確かめましょう。

```python
v_s, kap_s, g_s, v0_s = sp.symbols("v kappa g v_0", positive=True)
H_expr = sp.integrate(v_s / (g_s + kap_s * v_s**2), (v_s, 0, v0_s))
H_formula = sp.log(1 + kap_s * v0_s**2 / g_s) / (2 * kap_s)
print("積分の結果と、書いた式の差：", sp.simplify(H_expr - H_formula))
```

差は $0$ です。次に、$\kappa$ が小さいとして、第6回「近くを直線や放物線で近づける（テイラー展開）」のテイラー展開をします。$\ln(1+u)\approx u-u^2/2+\cdots$ で、$u=\kappa v_0^2/g$ は、単位のない数です（$\kappa$ は $1/\mathrm m$、$v_0^2/g$ は m）。SymPy の `series` に任せます。

```python
series_H = sp.series(H_formula, kap_s, 0, 3).removeO()
print("κ で展開：", sp.simplify(series_H))
print("各項：", [sp.simplify(term) for term in series_H.as_ordered_terms()])
```

$$
H\approx\frac{v_0^2}{2g}\left(1-\frac{u}{2}+\frac{u^2}{3}-\cdots\right),\qquad u=\frac{\kappa v_0^2}{g}
$$

です。最初の項 $v_0^2/(2g)$ は、空気がないときの高さ（高校の物理で習う式）で、$\kappa\to0$ の極限と合います。次の項は、抵抗の最初の効果で、高さを $u/2$ の割合だけ**減らす**（$H$ は小さくなる）ことを表します。向きも、物理の感覚と合っています。

展開の中身は $\ln(1+u)=u-\dfrac{u^2}{2}+\dfrac{u^3}{3}-\cdots$ なので、$k$ 次の項まで足すと $H\approx\dfrac{v_0^2}{2g}\left(1-\dfrac{u}{2}+\dfrac{u^2}{3}-\cdots+\dfrac{(-u)^k}{k+1}\right)$ です。ここで、第6回で習ったことを思い出します。$\ln(1+u)$ の展開が本当の値に近づくのは、$-1<u\le1$ の範囲だけでした。この展開がどれくらい使えるかを、打ち出す速さを変えて、次数も増やしながら見ます。1 つの値だけでなく、いくつかの $v_0$ で比べるのが大事です（第1回）。

```python
def height_exact(v0, kappa):
    return np.log(1 + kappa * v0**2 / g) / (2 * kappa)

def height_series(v0, kappa, order):
    # H ≈ v0^2/(2g) × (1 - u/2 + u^2/3 - u^3/4 + ...) を order 次の項まで足す
    u = kappa * v0**2 / g
    return v0**2 / (2 * g) * sum((-u)**k / (k + 1) for k in range(order + 1))

orders = [0, 1, 2, 5, 10]
print(f"{'v0 [m/s]':>8} {'u':>6} {'厳密 [m]':>9}   相対誤差（" + "、".join(f"{n} 次まで" for n in orders) + "）")
for v in [5.0, 10.0, 20.0, 25.0]:
    u = kappa * v**2 / g
    exact = height_exact(v, kappa)
    errs = [abs(height_series(v, kappa, n) - exact) / exact for n in orders]
    print(f"{v:8.1f} {u:6.3f} {exact:9.3f}   " + "  ".join(f"{e:7.1e}" for e in errs))
```

相対誤差は `1.4e-02`（$=1.4\ \%$）のように書いています。0 次は、空気がないときの高さ $v_0^2/(2g)$ です。

- $v_0=5\ \mathrm{m/s}$（$u\approx0.05$）では、1 次まででほぼぴったり（誤差 $0.09\ \%$）で、次数を上げるたびに、誤差がどんどん小さくなります
- $v_0=10\ \mathrm{m/s}$（$u\approx0.21$）でも、1 次で $1.4\ \%$、2 次で $0.2\ \%$ と、よく近づきます
- $v_0=20\ \mathrm{m/s}$（$u\approx0.83$）は、範囲の中ですが端の $u=1$ に近いので、近づき方が遅く、10 次まで足してもまだ $0.9\ \%$ ずれます
- $v_0=25\ \mathrm{m/s}$（$u\approx1.30$）は、範囲の外です。誤差は $56\ \%\to45\ \%\to43\ \%$ と少し減ったあと、5 次で $51\ \%$、10 次で $110\ \%$ と、次数を上げるほど**悪く**なります

$u>1$ では、足す項 $u^k/(k+1)$ が、$k$ を大きくするといずれどんどん大きくなるので、項を足すほど符号を変えながら大きく振れて、どこにも近づきません（第6回で見た $x=1.5$ と同じです）。最初の 2〜3 項で誤差が少し減ったのは、たまたまで、展開が使えるわけではありません。式 $H=\dfrac{1}{2\kappa}\ln(1+u)$ そのものは、$u$ がいくつでも正しいので、$u>1$ のときは、展開せずに、この式か数値解を使います。

まとめると、「抵抗が小さい」とは、単位のない $u=\kappa v_0^2/g$ が $1$ よりずっと小さい、ということです。(2) の $\kappa=g/v_{\mathrm t}^2$ を使うと、$u=(v_0/v_{\mathrm t})^2$ とも書けます。打ち出す速さが終端速度より十分に遅いとき、空気の影響は小さく、展開の最初の数項で足ります。打ち出す速さが終端速度を超える（$u>1$）と、展開はもう使えません。通しの問題のテニスボール（$v_0=25\ \mathrm{m/s}$、$v_{\mathrm t}\approx21.9\ \mathrm{m/s}$）は、ちょうどこちらです。(1) で「空気がないときの答えを、そのまま使ってはいけない」と見当をつけたのと、合っています。

## (5) 最高点の高さを、積分で出して、数値と比べる

(4) で得た式 $H=\dfrac{1}{2\kappa}\ln(1+\kappa v_0^2/g)$ を、もう 1 つの別の道から確かめます。高さは、速度の時間積分（第4回「積分の復習：少しずつ足し合わせる」）です。

$$
H=\int_0^{t_{\mathrm{top}}}v_y\,dt
$$

ここで $t_{\mathrm{top}}$ は、最高点に着く時刻（$v_y=0$ の瞬間）です。同じ投げ上げを `solve_ivp` で数値的に解いて、$v_y(t)$ を、`quad`（第4回）で積分します。

```python
def vertical_rhs(t, state):
    y, v = state
    return [v, -g - kappa * abs(v) * v]     # 上向きも下向きも使える形

def top(t, state):
    return state[1]                          # 速度が 0 になる瞬間 = 最高点
top.terminal = True

v_up = 25.0
sol_up = solve_ivp(vertical_rhs, (0, 10), [0.0, v_up], events=top,
                   rtol=1e-10, atol=1e-12, dense_output=True)
t_top = sol_up.t_events[0][0]
H_from_integral, err_est = quad(lambda t: sol_up.sol(t)[1], 0, t_top)

print(f"最高点に着く時刻 = {t_top:.4f} s")
print(f"速度の積分から   H = {H_from_integral:.6f} m（見積もった誤差 {err_est:.1e}）")
print(f"数値解の最高点   H = {sol_up.y_events[0][0][0]:.6f} m")
print(f"式（変数分離）   H = {height_exact(v_up, kappa):.6f} m")
print(f"空気なしの式     H = {v_up**2 / (2 * g):.3f} m")
```

3 つの答え（速度の積分、数値解の最高点、変数分離の式）が、小数点以下 6 桁まで（$20.421554\ \mathrm m$）合います。空気なしの $31.9\ \mathrm m$ より約 $11\ \mathrm m$、3 分の 1 以上低いです。違う道から出して一致したので、運動方程式と数値解が正しいと、強く信じられます。1 つの方法で出した答えだけでは、式の立て方の間違いまでは見つかりません。別の方法で一致する、が確かめになります（第11回で、変数分離の式と `solve_ivp` の数値解を照らしたのと同じ考え方です）。

### やってみよう

- `v_up` を $10\ \mathrm{m/s}$ に変えて、(4) の表の $v_0=10$ の厳密な値と合うかを見ましょう
- 上りにかかる時間 $t_{\mathrm{top}}$ と、下りにかかる時間を比べましょう。空気がないときは同じですが、空気があるとどちらが長いでしょうか（ヒント：`solve_ivp` を最後まで続けて、地面に落ちる時刻を見る）

## (6) 抵抗係数の誤差が、届く距離にどう効くか：全微分

最後に、「答えの信頼度」を見ます。抗力係数 $C_{\mathrm D}$ は、測るのも見積もるのも難しく、$10\ \%$ 程度の幅があるのが普通です。$\kappa\propto C_{\mathrm D}$ なので、$\kappa$ も同じ割合で不確かになります。打ち出す速さ $v_0$ も、$25\pm0.5\ \mathrm{m/s}$（$2\ \%$）の誤差があるとします。届く距離 $R(\kappa,v_0)$ は、どれくらい不確かになるでしょうか。

第14回「変数が2つ以上の関数と偏微分」の全微分で見積もります。

$$
dR\approx\frac{\partial R}{\partial\kappa}\,d\kappa+\frac{\partial R}{\partial v_0}\,dv_0
$$

$R$ は式では書けないので、偏微分は、`solve_ivp` の答えを使った中心差分で出します（第3回、第14回）。刻みは、「相対で $10^{-3}$」の小ささにします。数値の答えの誤差が差の計算に入るので、`rtol` はうんと小さくします。

```python
def landing_range(kappa, v0, theta=theta0):
    sol = throw(kappa, v0, theta, rtol=1e-10, atol=1e-12)
    return sol.y_events[0][0][0]

R0 = landing_range(kappa, v0)

h_k = kappa * 1e-3          # κ を動かす幅 [1/m]
h_v = 1e-3                  # v0 を動かす幅 [m/s]
dR_dkappa = (landing_range(kappa + h_k, v0) - landing_range(kappa - h_k, v0)) / (2 * h_k)
dR_dv0 = (landing_range(kappa, v0 + h_v) - landing_range(kappa, v0 - h_v)) / (2 * h_v)

d_kappa = 0.10 * kappa      # κ の誤差（C_D の 10 %）
d_v0 = 0.5                  # v0 の誤差 [m/s]
part_k = dR_dkappa * d_kappa
part_v = dR_dv0 * d_v0

print(f"R = {R0:.3f} m")
print(f"∂R/∂κ  = {dR_dkappa:.1f} m / (1/m) = {dR_dkappa:.1f} m^2")
print(f"∂R/∂v0 = {dR_dv0:.3f} m / (m/s) = {dR_dv0:.3f} s")
print(f"κ の誤差の寄与  = {part_k:+.3f} m（{part_k / R0:+.1%}）")
print(f"v0 の誤差の寄与 = {part_v:+.3f} m（{part_v / R0:+.1%}）")
print(f"誤差の上限（絶対値を足す）= {abs(part_k) + abs(part_v):.3f} m（{(abs(part_k) + abs(part_v)) / R0:.1%}）")

# 本当に κ を 10 % 増やしたときの変化
print(f"κ を 10 % 増やすと、本当の変化 = {landing_range(1.1 * kappa, v0) - R0:+.3f} m")
```

単位も見ます。$\partial R/\partial\kappa$ の単位は $\mathrm m/(1/\mathrm m)=\mathrm m^2$、$\partial R/\partial v_0$ は $\mathrm m/(\mathrm m/\mathrm s)=\mathrm s$ で、$d\kappa$、$dv_0$ を掛けると、どちらも m になります（第2回）。

結果を読みます。$\kappa$ が $10\ \%$ 大きいと、全微分（1 次の近似）では $-1.41\ \mathrm m$、本当に $\kappa$ を $10\ \%$ 増やして解き直した変化は $-1.345\ \mathrm m$ です。差は $0.065\ \mathrm m$ で、変化の約 $5\ \%$ です。全微分は、$d\kappa$ について 1 次の項だけを残した近似なので、2 次の項のぶん（第14回）ずれます。$\kappa$ が大きくなるにつれて、$R$ の減り方はゆるやかになっていくので、傾きで一直線に延ばした全微分は、減り方を少し大きめに見積もります。$10\ \%$ の変化は、1 次の近似で桁と大きさをつかむには十分小さく、細かい数字まで合わせるには少し大きい、という読み方です。

一方、$v_0$ の $2\ \%$ の誤差は、約 $0.8\ \mathrm m$ の寄与です。絶対値を足して約 $2.2\ \mathrm m$（約 $6.5\ \%$）が、2 つの誤差が同時に悪い向きにそろったときの幅です（第14回の「足し合わせ」。2 つが関係なくばらつくなら、二乗して足して平方根をとった約 $1.6\ \mathrm m$ が、ふつうの見積もりです）。

「届く距離は $34.2\ \mathrm m$、不確かさは $2\ \mathrm m$ ほど」と、答えを、不確かさと一緒に言えるようになりました。しかも、「$C_{\mathrm D}$ をちゃんと知る必要がどれくらいあるか」も分かります。$C_{\mathrm D}$ の $10\ \%$ の幅は、$v_0$ を $\pm0.9\ \mathrm{m/s}$ ずらすのと、同じくらいの効果です。

### やってみよう

- 打ち出す速さを $v_0=10\ \mathrm{m/s}$ に変えて、$\kappa$ の誤差の寄与の割合が、どう変わるかを見ましょう。(4) で見た $u$ が小さいと、抵抗の誤差は効きにくいはずです
- (2) の $\kappa=\rho C_{\mathrm D}A/(2m)$ を見て、ボールを重くする（$m$ を 2 倍）と、$\kappa$ と、抵抗の誤差の効き方が、どう変わるかを考えましょう

## もう 1 つ：減衰振動と共振

第13回「振動の式を解く（2階の線形微分方程式）」の、ばねにつながれた物体が、外から $F\cos\omega t$ で揺らされる問題を、複素数で通してやります。式は

$$
\frac{d^2x}{dt^2}+2\gamma\frac{dx}{dt}+\omega_0^2x=F\cos\omega t
$$

です。$\gamma$ は減衰の強さ [1/s]、$\omega_0$ はばねの固有の角振動数 [rad/s] で、$F$ は、単位質量あたりの揺らす力の大きさ [m/s²] です。

手順は、第12回「複素数と、指数関数と三角関数をつなぐ式（オイラーの公式）」と第13回のとおりです。$F\cos\omega t$ を $F e^{i\omega t}$ の実部と見て、解を $x=Z e^{i\omega t}$ とおくと、$d/dt$ が $i\omega$ を掛けることになるので

$$
\left(-\omega^2+2i\gamma\omega+\omega_0^2\right)Z=F\qquad\Longrightarrow\qquad Z=\frac{F}{\omega_0^2-\omega^2+2i\gamma\omega}
$$

です。実際に測る振動は、実部 $\mathrm{Re}\left(Ze^{i\omega t}\right)=|Z|\cos(\omega t-\delta)$ です（$\delta$ は $Z$ の偏角の負）。振幅は $|Z|$ です。これを、`solve_ivp` で最初から数値的に解いて、十分に時間がたったときの振幅と照らして確かめます。

```python
omega0, gamma, force = 2.0, 0.2, 1.0       # ω0 [rad/s]、γ [1/s]、F [m/s^2]

def amplitude(omega, gamma=gamma, omega0=omega0, force=force):
    # 複素振幅 Z の絶対値 |Z|（定常解の振幅）
    return np.abs(force / (omega0**2 - omega**2 + 2j * gamma * omega))

def drive_rhs(t, state, omega):
    x, v = state
    return [v, -2 * gamma * v - omega0**2 * x + force * np.cos(omega * t)]

omega_drive = 1.8
sol_drive = solve_ivp(drive_rhs, (0, 120), [0.0, 0.0], args=(omega_drive,),
                      t_eval=np.linspace(0, 120, 24001), rtol=1e-9, atol=1e-12)
late = sol_drive.t > 100                    # 十分に時間がたった後（減衰 e^{-γt} ≈ e^{-20}）
print(f"数値解の、後半の最大の振れ = {sol_drive.y[0][late].max():.5f} m")
print(f"式の振幅 |Z|              = {amplitude(omega_drive):.5f} m")

# 共振曲線：減衰の強さを変えて描く
omegas = np.linspace(0.2, 4.0, 600)
fig, ax = plt.subplots(figsize=(8, 4))
for gm in [0.1, 0.2, 0.5]:
    ax.plot(omegas, amplitude(omegas, gamma=gm), label=f"γ = {gm} 1/s")
ax.axvline(omega0, color="gray", linestyle=":")
ax.set_xlabel("揺らす角振動数 ω [rad/s]")
ax.set_ylabel("振幅 |Z| [m]")
ax.legend()
ax.grid()
plt.show()
```

数値解の後半の最大の振れは、式の振幅と同じ $0.955\ \mathrm m$ です（時間があまり進んでいない最初の頃は、「はじめの動き」が混ざるので、合いません）。式と数値が合ったので、振幅の式は信じてよさそうです。グラフでは、$\omega$ が固有の角振動数 $\omega_0=2\ \mathrm{rad/s}$ に近づくと、振幅が大きな山になります（**共振**）。減衰が弱いほど、山は高くて細くなります。

$\omega=\omega_0$ で揺らしたときの振幅は、$|Z|=F/(2\gamma\omega_0)$ です（分母の実部 $\omega_0^2-\omega^2$ が 0 になり、$2\gamma\omega_0$ だけ残る）。$\gamma=0.1$ なら $1/(2\times0.1\times2)=2.5\ \mathrm m$ で、$\gamma$ が半分になると 2 倍です。ただし、第13回で見たとおり、本当の山（振幅がいちばん大きくなる所）は、$\omega_0$ より少し低い $\omega_{\mathrm r}=\sqrt{\omega_0^2-2\gamma^2}$ にあり、その高さは $F/(2\gamma\sqrt{\omega_0^2-\gamma^2})$ で、$F/(2\gamma\omega_0)$ より少しだけ高くなります。減衰が弱い（$\gamma\ll\omega_0$）ときは、その差はごく小さいので、「山の高さはおおよそ $F/(2\gamma\omega_0)$」と言ってよい、というのが第13回の言い方でした。下で、本当の山の高さとも比べます。

```python
for gm in [0.1, 0.2, 0.5]:
    at_omega0 = amplitude(omega0, gamma=gm)
    omega_r = np.sqrt(omega0**2 - 2 * gm**2)          # 本当の山の位置（第13回）
    print(f"γ = {gm}：ω = ω0 での振幅 {at_omega0:.3f} m（F/(2γω0) = {force / (2 * gm * omega0):.3f} m）、"
          f"本当の山 ω_r = {omega_r:.3f} rad/s での振幅 {amplitude(omega_r, gamma=gm):.3f} m")
```

$\gamma=0.1$ では、本当の山（$\omega_{\mathrm r}\approx1.995\ \mathrm{rad/s}$）の高さ $2.503\ \mathrm m$ と、$\omega=\omega_0$ での $2.500\ \mathrm m$ の差は $0.1\ \%$ ほどです。$\gamma=0.5$ と減衰が強くなると、山は $\omega_{\mathrm r}\approx1.87\ \mathrm{rad/s}$ までずれ、高さも $0.516\ \mathrm m$ と $0.500\ \mathrm m$ で約 $3\ \%$ 違います。$F/(2\gamma\omega_0)$ は「$\omega=\omega_0$ での振幅」としては正確で、「山の高さ」としては、減衰が弱いときの近似です。

最後に、この振幅の式にも、(1)〜(6) の考え方（次元、極端な場合、別の方法との一致）が、そのまま使えることを確かめておきましょう。次元：$2\gamma\omega$ と $\omega_0^2$ は、どちらも $1/\mathrm{s}^2$ で、足してよい形です。極端な場合：$\omega\to0$（ゆっくり揺らす）なら $|Z|\to F/\omega_0^2$（力とばねがつり合うだけ）、$\omega\to\infty$（速く揺らす）なら $|Z|\to0$（物が追いつけない）で、グラフと合っています。

## 第1部の道具の一覧

第1回から第14回で作った道具を、まとめます。この回では、どれも使いました。

| 回 | 題名 | 習った道具 | この回の、どこで使ったか |
| --- | --- | --- | --- |
| 第1回 | この教材での AI の使い方 | 数を入れる・次元を見る・極端な場合を考える | 各段の確かめ |
| 第2回 | 物理の量と単位、次元で式を確かめる | 次元の確認、べきの形の見当 | (1) 終端速度、$\kappa$ の単位 |
| 第3回 | 微分の復習：変わる速さを表す | 微分、中心差分、連鎖律 | (6) の偏微分の数値計算 |
| 第4回 | 積分の復習：少しずつ足し合わせる | 定積分、置換、`quad` | (4)(5) 最高点の積分 |
| 第5回 | 三角関数・指数関数・対数関数の微分と積分 | $\sin$、$\cos$、$e^x$、$\ln x$ | 打ち出しの成分、$\ln$ の式、振動 |
| 第6回 | 近くを直線や放物線で近づける（テイラー展開） | テイラー展開、`series` | (4) 抵抗が小さい極限 |
| 第7回 | ベクトル：向きと大きさのある量 | 成分、和、実数倍 | (2) 運動方程式 |
| 第8回 | 内積と外積 | 内積、大きさ $\sqrt{\vec v\cdot\vec v}$ | (2) 抵抗の仕事率の符号 |
| 第9回 | 微分方程式とは（変わり方の決まりから先を求める） | 状態の組、初期条件 | (3) $(x,y,v_x,v_y)$ の式 |
| 第10回 | 微分方程式をコンピュータで少しずつ解く（オイラー法） | オイラー法、`solve_ivp`、刻みの確かめ | (3) 数値解と `rtol` |
| 第11回 | 1階の微分方程式を解く（変数分離） | 変数分離、終端速度、時定数 | (4) 最高点の式 |
| 第12回 | 複素数と、指数関数と三角関数をつなぐ式（オイラーの公式） | 複素数、$e^{i\omega t}$ | 共振の複素振幅 |
| 第13回 | 振動の式を解く（2階の線形微分方程式） | 特性方程式、減衰振動、共振 | 共振曲線 |
| 第14回 | 変数が2つ以上の関数と偏微分 | 偏微分、全微分 | (6) 誤差の伝わり方 |

この表の使い方は、問題を前にして「何を使えそうか」を探すときです。たとえば、新しい現象の式を見たら、(i) 次元で見当をつける、(ii) 極端な場合を考える、(iii) 式で解けるなら変数分離など、解けないなら数値で解く、(iv) 別の道で確かめる、(v) 誤差を見積もる、の順を思い出してください。この流れは、この回の通りです。

## 第2部の予告

第1部は、力学と波のための数学でした。ここまでの関数は、位置や時間など、1 つの変数に決まる量が中心でした（第14回で、2 変数の偏微分に入ったところです）。

第2部（第16回〜）は、電磁気・熱・量子のための数学です。電場や磁場は、空間の各点にベクトルが決まる「場」で、次の道具が要ります。

- 面や立体で足し合わせる積分（重積分）と、円・球に合った座標（極座標・円筒座標・球座標）
- 場を絵にして、坂の向き（勾配）、湧き出しと渦（発散と回転）、ガウスの定理・ストークスの定理
- 行列と、固有値・固有ベクトル（量子の演算子や連成振動）
- 波を正弦波の足し算に分けるフーリエ級数とフーリエ変換、波動方程式と拡散方程式
- 確率と分布、ガウス積分とスターリングの公式（熱・統計の準備）

第1部の、偏微分（第14回）は、場の勾配・発散・回転の土台になります。

## 例題

### 問1：打ち出す角を変える（値を変えるだけ）

この回の通しの問題（$v_0=25\ \mathrm{m/s}$、同じテニスボール）で、打ち出す角を $20^\circ$、$30^\circ$、$40^\circ$、$45^\circ$、$50^\circ$、$60^\circ$ と変えて、届く距離を調べましょう。(1) 空気がないときの届く距離 $v_0^2\sin2\theta/g$ と並べて表にしましょう。(2) 空気があるとき、一番遠くに届く角は $45^\circ$ より大きいでしょうか、小さいでしょうか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。solve_ivp の events で止めて、届く距離を返す関数を、角度を変えながら繰り返し呼ぶには、どう書けばよいですか」

### 問2：雨粒の落下（別の現象で同じ流れをたどる）

半径 $r=1.0\ \mathrm{mm}$ の雨粒（水の密度 $1000\ \mathrm{kg/m^3}$）が、静かな空気の中を、静止の状態から落ちます。空気の抵抗は速さの 2 乗に比例し、$C_{\mathrm D}=0.5$、$\rho=1.2\ \mathrm{kg/m^3}$ とします。(1) 質量 $m$ と断面積 $A$ を求め、終端速度を式（$v_{\mathrm t}=\sqrt{2mg/(\rho C_{\mathrm D}A)}$）から出しましょう。(2) 落下の式 $dv/dt=g-\kappa v^2$（下向きを正）を `solve_ivp` で解き、$v_{\mathrm t}$ の $95\ \%$ に達する時刻を求めましょう。第11回の式 $v=v_{\mathrm t}\tanh(t/\tau)$、$\tau=v_{\mathrm t}/g$ とも比べましょう。(3) 半径が $2.0\ \mathrm{mm}$ だと、終端速度は何倍になるでしょうか。先に式から予想して、数値で確かめましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。球の質量は半径の何乗に比例し、断面積は半径の何乗に比例するでしょうか。終端速度の式に入れると、半径のべきはいくつになりますか」

### 問3：RC 回路の時定数の誤差（別の現象で、全微分を使う）

抵抗 $R=10\ \mathrm{k\Omega}$（誤差 $\pm5\ \%$）、コンデンサー $C=100\ \mu\mathrm F$（誤差 $\pm10\ \%$）の RC 回路を、電圧 $E=5.0\ \mathrm V$ の電池につないで充電します。コンデンサーの電圧 $V$ は、第11回の $dV/dt=(E-V)/\tau$、$\tau=RC$ に従います。(1) 時定数 $\tau$ を求め、`solve_ivp` で解いて、$t=\tau$ のときの $V/E$ が約 $0.632$ になることを確かめましょう。(2) $\tau=RC$ の誤差を、全微分で見積もりましょう（相対誤差が足し算になることも確かめましょう）。(3) 誤差を小さくするには、$R$ と $C$ のどちらの精度を上げるのが効果的でしょうか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。τ = RC を R と C で偏微分して、dτ/τ を dR/R と dC/C で書くと、どんな形になりますか」

### 問4：共振の山の高さ（自分で考える）

$\omega_0=3\ \mathrm{rad/s}$、$\gamma=0.15\ \mathrm{1/s}$、$F=2\ \mathrm{m/s^2}$ の振動（この回の振幅の式）で、(1) $\omega=\omega_0$ で揺らしたときの振幅（減衰が弱いので、ほぼ山の高さ）を、$F/(2\gamma\omega_0)$ と、複素振幅 $|Z|$ の式の 2 つで求めて比べましょう。(2) `solve_ivp` で、$\omega=\omega_0$ で揺らしたときの、十分時間がたった後の最大の振れを求め、式と合うことを確かめましょう。(3) 減衰を半分（$\gamma=0.075$）にすると、$\omega=\omega_0$ での振幅と、(2) の「定常になるまでの時間」の目安（$1/\gamma$）は、どう変わるでしょうか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。solve_ivp で解いた振動の、時間が十分たった後だけを取り出して、最大値を調べるには、どうすればよいですか」

## この回のポイント

- 1 つの問題を最後まで解くときは、「次元で見当 → 式を立てる（ベクトル）→ 数値で解く（刻みや `rtol` で確かめる）→ 極端な場合（テイラー展開）→ 別の道（積分）で確かめる → 誤差を見積もる（全微分）」という順で、第1部の道具が全部つながる。空気の抵抗がある投げ上げでは、届く距離は空気なしの約半分になり、$C_{\mathrm D}$ の $10\ \%$ の誤差は、約 $1.4\ \mathrm m$ の不確かさになった
- テイラー展開が使える範囲は、単位のない数で決まる。投げ上げでは $u=\kappa v_0^2/g=(v_0/v_{\mathrm t})^2$ で、$\ln(1+u)$ の展開が近づくのは $u\le1$ のときだけ（第6回）、少ない項で済むのは $u$ が $1$ よりずっと小さいとき。$u>1$ では、次数を上げるほど悪くなる。数値の答えは、極端な場合の式、別の方法で出した値、物理で分かっていること（符号、次元）と照らして初めて信じられる
- 減衰振動と共振は、複素数で $Z=F/(\omega_0^2-\omega^2+2i\gamma\omega)$ と書け、数値解と合う。第1部の道具の一覧は、上の表のとおり。第2部（第16回〜）では、これを、面や空間の中の場（電磁気）、行列、フーリエ、確率へ広げる

## 解答

### 問1の解答

```python
angles_deg = [20, 30, 40, 45, 50, 60]
print(f"{'角 [度]':>6} {'空気なし [m]':>12} {'空気あり [m]':>12}")
ranges_air = []
for deg in angles_deg:
    th = np.radians(deg)
    r_air = landing_range(kappa, v0, th)
    ranges_air.append(r_air)
    print(f"{deg:6d} {v0**2 * np.sin(2 * th) / g:12.2f} {r_air:12.2f}")

# 細かく調べて、一番遠くに届く角を探す
scan = np.arange(20, 61, 1.0)
scan_ranges = [landing_range(kappa, v0, np.radians(a)) for a in scan]
print(f"空気があるとき、一番遠くに届く角 ≈ {scan[int(np.argmax(scan_ranges))]:.0f} 度（{max(scan_ranges):.2f} m）")
```

(1) 空気がないときは $45^\circ$ で最大の $63.78\ \mathrm m$ です。空気があると、どの角でも空気なしの $5$〜$7$ 割ほどに減ります。(2) 一番遠くに届く角は、約 $40^\circ$（$34.15\ \mathrm m$。1 度刻みで調べた値で、もっと細かく調べると $40.2^\circ$ ほど）で、$45^\circ$ より**小さく**なります（$45^\circ$ では $33.79\ \mathrm m$）。理由は、おおよそ次のように考えられます。角を上げると、飛んでいる時間は長くなりますが、その間ずっと抵抗を受けて、水平の速さが減り続けます。特に、高い所から落ちてくる下りでは、水平の速さがかなり落ちていて、あまり前に進みません（(3) の図で、下りが急だったことです）。そのため、空気がないときより、少し低く打ち出して水平の速さを多く残すほうが得になります。空気の抵抗がある投げ方では、一般に、最適な角は $45^\circ$ より低くなります。ただし、実際のテニスやゴルフでは、ボールの回転で生じる力（揚力など）も効くので、最適な角はこの計算だけでは決まりません。

### 問2の解答

```python
rho_w = 1000.0                  # 水の密度 [kg/m^3]
cd_rain = 0.5

def rain_params(radius):
    m_drop = rho_w * 4 / 3 * np.pi * radius**3        # 質量 [kg]
    a_drop = np.pi * radius**2                         # 断面積 [m^2]
    k_drop = rho * cd_rain * a_drop / (2 * m_drop)     # κ [1/m]
    vt = np.sqrt(g / k_drop)                           # 終端速度 [m/s]
    return m_drop, a_drop, k_drop, vt

m_drop, a_drop, k_drop, vt_drop = rain_params(1.0e-3)
print(f"(1) m = {m_drop:.3e} kg、A = {a_drop:.3e} m^2")
print(f"    v_t = sqrt(2mg/(ρ C_D A)) = {np.sqrt(2 * m_drop * g / (rho * cd_rain * a_drop)):.2f} m/s")

sol_rain = solve_ivp(lambda t, v: [g - k_drop * v[0]**2], (0, 5), [0.0],
                     t_eval=np.linspace(0, 5, 5001), rtol=1e-10, atol=1e-12)
v_num = sol_rain.y[0]
i95 = np.argmax(v_num >= 0.95 * vt_drop)
tau_drop = vt_drop / g
print(f"(2) 95 % に達する時刻：数値 {sol_rain.t[i95]:.3f} s、"
      f"式 {tau_drop * np.arctanh(0.95):.3f} s（τ = {tau_drop:.3f} s）")
print(f"    tanh の式との最大のずれ = {np.max(np.abs(v_num - vt_drop * np.tanh(sol_rain.t / tau_drop))):.1e} m/s")

vt2 = rain_params(2.0e-3)[3]
print(f"(3) r = 2 mm：v_t = {vt2:.2f} m/s（1 mm の {vt2 / vt_drop:.3f} 倍）、√2 = {np.sqrt(2):.3f}")
```

(1) $m\approx4.19\times10^{-6}\ \mathrm{kg}$、$A\approx3.14\times10^{-6}\ \mathrm{m^2}$ で、終端速度は約 $6.6\ \mathrm{m/s}$（時速約 $24\ \mathrm{km}$）です。直径 $2\ \mathrm{mm}$ の雨粒（ふつうの雨の、やや大きめの粒）が落ちる速さとして知られる、秒速 $6.5\ \mathrm m$ ほどと合います。(2) $95\ \%$ に達する時刻は約 $1.23\ \mathrm s$（$\tau=v_{\mathrm t}/g\approx0.67\ \mathrm s$ の約 1.8 倍。$\tanh(t/\tau)=0.95$ から $t/\tau\approx1.83$）で、数値と tanh の式が合います。(3) $m\propto r^3$、$A\propto r^2$ なので、$v_{\mathrm t}\propto\sqrt{m/A}\propto\sqrt r$ で、半径が 2 倍なら $\sqrt2\approx1.41$ 倍です。ただし、これは $C_{\mathrm D}=0.5$ のまま変わらないとしたときの答えです。実際の雨粒は、半径が $1\ \mathrm{mm}$ を超えるあたりから、空気に押されて下側が平たくつぶれた形になり、抵抗が増えます。半径 $2\ \mathrm{mm}$ の雨粒が実際に落ちる速さは約 $8.8\ \mathrm{m/s}$ で、$\sqrt2$ 倍の $9.3\ \mathrm{m/s}$ より遅くなります。逆に、小さな粒ほど $C_{\mathrm D}$ は大きくなっていき、雲や霧の粒のようなごく小さい粒（半径 $0.03\ \mathrm{mm}$ くらいより小さいもの）では、抵抗は速さの 2 乗ではなく、速さに比例する形（第11回）に近づくので、やはりこの式は使えません。速さの 2 乗に比例する抵抗で $C_{\mathrm D}=0.5$ を一定とするモデルがよく合うのは、半径 $1\ \mathrm{mm}$ 前後の雨粒です（モデルの適用範囲）。

### 問3の解答

```python
R_val, C_val, E_val = 10e3, 100e-6, 5.0     # Ω、F、V
tau_rc = R_val * C_val
sol_rc = solve_ivp(lambda t, v: [(E_val - v[0]) / tau_rc], (0, 3 * tau_rc), [0.0],
                   dense_output=True, rtol=1e-10, atol=1e-12)
print(f"(1) τ = RC = {tau_rc:.3f} s、V(τ)/E = {sol_rc.sol(tau_rc)[0] / E_val:.4f}（1 - 1/e = {1 - np.exp(-1):.4f}）")

R_s, C_s = sp.symbols("R C", positive=True)
tau_expr = R_s * C_s
at = {R_s: R_val, C_s: C_val}
part_R = float(sp.diff(tau_expr, R_s).subs(at)) * 0.05 * R_val
part_C = float(sp.diff(tau_expr, C_s).subs(at)) * 0.10 * C_val
print(f"(2) R の寄与 = {part_R:.3f} s（{part_R / tau_rc:.0%}）、C の寄与 = {part_C:.3f} s（{part_C / tau_rc:.0%}）")
print(f"    誤差の上限 = {part_R + part_C:.3f} s（{(part_R + part_C) / tau_rc:.0%}）= 5 % + 10 %")
```

(1) $\tau=RC=10\times10^3\ \Omega\times100\times10^{-6}\ \mathrm F=1.0\ \mathrm s$ です（単位は $\Omega\cdot\mathrm F=\mathrm s$）。$t=\tau$ で $V/E=0.632$ になります。(2) $\tau=RC$ の全微分は $d\tau=C\,dR+R\,dC$ で、両辺を $\tau=RC$ で割ると $d\tau/\tau=dR/R+dC/C$ です。$R$ の寄与は $5\ \%$（$0.05\ \mathrm s$）、$C$ の寄与は $10\ \%$（$0.10\ \mathrm s$）で、足し合わせて上限は $15\ \%$（$0.15\ \mathrm s$）です。(3) 相対誤差が大きい $C$ の精度を上げるほうが効果的です（掛け算の形では、べきが同じなので、相対誤差の大きいほうが効きます）。

### 問4の解答

```python
omega0_4, gamma_4, force_4 = 3.0, 0.15, 2.0

def amp4(omega, gamma):
    return abs(force_4 / (omega0_4**2 - omega**2 + 2j * gamma * omega))

print(f"(1) F/(2γω0) = {force_4 / (2 * gamma_4 * omega0_4):.4f} m、|Z| = {amp4(omega0_4, gamma_4):.4f} m")

def peak_by_ode(gamma, t_end):
    def rhs4(t, s):
        return [s[1], -2 * gamma * s[1] - omega0_4**2 * s[0] + force_4 * np.cos(omega0_4 * t)]
    tt = np.linspace(0, t_end, int(t_end * 200) + 1)
    s = solve_ivp(rhs4, (0, t_end), [0.0, 0.0], t_eval=tt, rtol=1e-9, atol=1e-12)
    return s.y[0][tt > t_end * 0.8].max()

print(f"(2) solve_ivp：γ = 0.15 で {peak_by_ode(0.15, 150):.4f} m")
print(f"(3) γ = 0.075：式 {amp4(omega0_4, 0.075):.4f} m、solve_ivp {peak_by_ode(0.075, 300):.4f} m")
print(f"    定常になるまでの目安 1/γ：{1 / 0.15:.1f} s → {1 / 0.075:.1f} s")
```

(1) どちらの式も $2/(2\times0.15\times3)\approx2.222\ \mathrm m$ です（$\omega=\omega_0$ では $|Z|$ の分母の実部が 0 になるので、2 つはぴったり同じです）。本当の山は $\omega_{\mathrm r}=\sqrt{\omega_0^2-2\gamma^2}\approx2.992\ \mathrm{rad/s}$ にあり、高さは $F/(2\gamma\sqrt{\omega_0^2-\gamma^2})\approx2.225\ \mathrm m$ で、差は $0.1\ \%$ ほどです。(2) `solve_ivp` で、十分時間（$150\ \mathrm s$ は $1/\gamma\approx6.7\ \mathrm s$ の 20 倍以上）がたった後の最大の振れも、$2.22\ \mathrm m$ で合います。(3) $\gamma$ を半分にすると、$\omega=\omega_0$ での振幅（ほぼ山の高さ）は 2 倍の約 $4.44\ \mathrm m$ になります。ただし、定常になるまでの目安 $1/\gamma$ は $6.7\ \mathrm s$ から $13.3\ \mathrm s$ と 2 倍に長くなります。共振の山を高くするものは、同時に、はじめの動きが消えるのを遅くします。減衰が弱い振動は、強く揺れますが、そこまで育つのに時間もかかります。

次の回：第16回「面や立体で足し合わせる（重積分）」
