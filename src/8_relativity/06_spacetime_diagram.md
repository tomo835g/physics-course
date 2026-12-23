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

# 教材8「特殊相対論」第6回　時間と空間を1枚の図で見る（時空図）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/8_relativity/06_spacetime_diagram.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

## この回でできるようになること

- 横軸 $x$・縦軸 $ct$ の時空図に、止まっている物・動く物（世界線）と光（45度の線）を描き、光円錐から、2つの出来事が「時間的」「空間的」「光的」のどれかを読める
- 動く人の座標軸（$ct'$ 軸と $x'$ 軸）を図に描き、同時の線の傾きから、第3回の同時のずれと、先後が入れかわるかどうか（因果）を、図と数で説明できる
- 図の上で、第4回の「動く時計は遅れる」と「お互いさま」を読み、固有時を $\sqrt{(ct)^2 - x^2}$ で求められる

## 先に済ませておく回

第2回「光の速さはだれから見ても同じ」、第3回「『同時』は見る人によってずれる」、第4回「動く時計は遅れ、動く物は縮む」、第5回「見る人を取りかえる式（ローレンツ変換）」（Python は、変数・関数・NumPy・グラフを使う程度の知識があれば足ります）

## 1枚の図に、時間も空間も描く

ここまでの回では、「いつ」と「どこ」を、別々の数として扱ってきました。第5回「見る人を取りかえる式（ローレンツ変換）」では、その2つの数が、立場を取りかえると、混ざって変わることが分かりました。そこで、この回では、時間と空間を**1枚の図**に描きます。式で追ってきたことが、図の形（傾き、角度）として見えるようになります。

図の描き方は、次のとおりです。

- 横軸は、位置 $x$（光分）
- 縦軸は、時刻に光の速さを掛けた $ct$（光分）。時刻 $t$（分）と同じ数で、単位が長さになります。たとえば、$t = 5$ 分なら $ct = 5$ 光分です
- 時刻は、上へ進みます

縦軸を $t$ ではなく $ct$ にするのは、横軸と縦軸の単位をそろえるためです。これで、光が1分間に1光分進むことは、図の上で「右へ1、上へ1」という、傾きがちょうど1の線になります。

図の上の1つの点は、「ある場所で、ある時刻に起きたこと」、つまり**出来事**を表します（第5回と同じ言葉です）。物や人が、時間とともに動いていく様子は、点の並び、つまり1本の線になります。この線を**世界線**と呼びます。

この回は、空間を $x$ の1方向だけにして描きます（3方向全部は紙に描けないので）。ほかの方向は、その方向に垂直な向きのものとして、考えに入れずにおきます。

最初に、日本語のグラフのための部品を入れます（Colab に初めから入っていません）。

```python
!pip install matplotlib-fontja
```

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib_fontja
from scipy.constants import c as c_light   # 光の速さ [m/s]（定義値 299 792 458）
from scipy.constants import au as au_m     # 天文単位 [m]（定義値。太陽と地球のおおよその平均距離）
```

第5回で使った関数と、この回のグラフに共通の準備を、先に定義しておきます。位置は光分、$ct$ も光分（時刻は分）の単位で、$c = 1$ にそろえて扱います。

```python
def gamma_factor(beta):
    """γ = 1/sqrt(1 - β²)"""
    return 1.0 / np.sqrt(1.0 - beta**2)

def lorentz(x, ct, beta):
    """S の (x, ct) を、速さ βc で +x 向きに動く S' の (x', ct') に変換する（第5回と同じ式）"""
    g = gamma_factor(beta)
    return g * (x - beta * ct), g * (ct - beta * x)

def setup_axes(ax, xlim=(-8, 8), ylim=(-8, 8)):
    """時空図の枠：軸の名前、正方形のマス（縦横の目盛りの長さを同じにする）"""
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.set_xlabel("位置 x [光分]")
    ax.set_ylabel("ct [光分]（時刻 t [分] と同じ数）")
    ax.axhline(0, color="black", lw=0.8)
    ax.axvline(0, color="black", lw=0.8)
```

## 世界線：止まっている物、動く物、光

世界線の形を考えます。

- 止まっている物：位置 $x$ は変わらず、$ct$ だけが進むので、**縦の直線**です
- 一定の速さ $v$ で動く物：$x = vt = \beta\,ct$（$\beta = v/c$）なので、**傾いた直線**です。縦から測った角度 $\theta$ は、$\tan\theta = \beta$ で決まります。速いほど、寝た線になります
- 光：$x = \pm ct$ なので、傾きがちょうど1の、**45度の線**です。光より遅い物の世界線は、どれも45度より立った線になります（光の速さを超えられないことは、第2回「光の速さはだれから見ても同じ」と、後で見る因果の話につながります）

日常の速さは、光に比べるとどれくらいなのか、縦から測った角度で見てみます。

```python
things = [
    ("歩く人（1.4 m/s）", 1.4),
    ("自動車（100 km/h）", 100e3 / 3600),
    ("新幹線（300 km/h）", 300e3 / 3600),
    ("旅客機（900 km/h）", 900e3 / 3600),
    ("宇宙ステーション（約 7.7 km/s）", 7.7e3),
    ("地球の公転（約 30 km/s）", 30e3),
]
for name, v in things:
    beta = v / c_light
    angle = np.degrees(np.arctan(beta))      # 縦から測った角度 [度]
    print(f"{name:<18} β = {beta:.2e}   縦からの角度 = {angle:.2e} 度")
```

結果を読みます。いちばん速い地球の公転でも、縦からの角度は $0.006$ 度ほどで、図に描いても、縦の線と見分けがつきません。日常の速さの物は、時空図の上では、どれも「ほぼ縦」です。第4回「動く時計は遅れ、動く物は縮む」で、日常の速さでは $\gamma \approx 1$ だったことの、図での姿です。

図に描ける傾きを見るために、光の速さの $0.3$ 倍、$0.6$ 倍、$0.9$ 倍で動く物を描いてみます。

```python
ct = np.linspace(0, 8, 100)
fig, ax = plt.subplots(figsize=(6, 6))
ax.plot(ct, ct, color="goldenrod", lw=2.5, label="光（右向き）")
ax.plot(-ct, ct, color="goldenrod", lw=2.5, ls="--", label="光（左向き）")
ax.plot(0 * ct, ct, color="black", lw=2, label="止まっている物（β=0）")
for beta, color in [(0.3, "tab:green"), (0.6, "tab:blue"), (0.9, "tab:purple")]:
    ax.plot(beta * ct, ct, color=color, label=f"β = {beta}")
setup_axes(ax, ylim=(-1, 8))
ax.set_title("時空図：世界線と光")
ax.legend(loc="upper left")
plt.show()
```

結果を読みます。右向きに動く物の世界線は、右へ傾き、速いほど、光の線（金色）に近づきます。どれだけ速くしても、光の線は越えられず、すき間が残ります（$\beta < 1$）。左向きに動く物は、左へ傾きます。

### やってみよう

`beta` を $0.99$ に変えて描き足してください。光の線との間に、どれくらいのすき間が残るでしょうか。

## 光円錐：原点の出来事から見た、過去と未来

図の原点に、ある出来事 O があるとします（たとえば、いま、ここで、手をたたいた）。O から出る光は、$x = \pm ct$ の2本の線を進みます。この2本の線は、O の「未来」と「それ以外」の境目です。

- 上側の、2本の線の間（$ct > |x|$）：O から、光より遅い速さで行ける出来事。**O の未来**です。O を原因とする出来事は、ここか、境目の線の上（光がちょうど届く所）にしか起きません
- 下側の、2本の線の間（$ct < -|x|$）：光より遅い速さで O に来られる出来事。**O の過去**です。O の原因になれるのは、ここと、境目の線の上の出来事だけです
- 左右の、残りの部分（$|ct| < |x|$）：光でも、O と行き来できない出来事。O と原因・結果の関係になれません

空間を2方向（平面）にして描くと、この2本の線は、O を頂点にした円錐の形になります。そこで、この境目を**光円錐**と呼びます（空間が3方向でも、同じ名前で呼びます）。この回では空間が1方向だけなので、2本の線で描きます。

```python
fig, ax = plt.subplots(figsize=(6, 6))
L = 8
xs = np.linspace(-L, L, 200)
ax.fill_between(xs, np.abs(xs), L, color="tab:blue", alpha=0.15)     # O の未来
ax.fill_between(xs, -L, -np.abs(xs), color="tab:orange", alpha=0.15)  # O の過去
ax.plot(xs, xs, color="goldenrod", lw=2.5)
ax.plot(xs, -xs, color="goldenrod", lw=2.5)
ax.text(0, 5.5, "未来\n（光より遅く届く）", ha="center", va="center")
ax.text(0, -5.5, "過去\n（光より遅く来られる）", ha="center", va="center")
ax.text(6, 0.7, "光でも届かない\n（それ以外）", ha="center", va="center")
ax.text(-6, 0.7, "光でも届かない\n（それ以外）", ha="center", va="center")
ax.plot(0, 0, "ko")
ax.annotate("O", (0, 0), textcoords="offset points", xytext=(-16, -4))
setup_axes(ax, (-L, L), (-L, L))
ax.set_title("光円錐")
plt.show()
```

### 時間的・空間的・光的

2つの出来事 A、B の間の、位置の差 $\Delta x$ と、時間の差 $\Delta t$ から、第5回「見る人を取りかえる式（ローレンツ変換）」の、立場によらず変わらない量を作ります。

$$s^2 = (c\,\Delta t)^2 - (\Delta x)^2$$

B が A の光円錐のどこにあるかは、この量の符号で決まります。

- $s^2 > 0$：B は A の未来か過去の、光円錐の中にあります。この2つの出来事の関係を**時間的**といいます
- $s^2 < 0$：B は光円錐の外にあります。**空間的**といいます
- $s^2 = 0$：B は光円錐の線の上にあります。**光的**といいます

$s^2$ は、どの立場で測っても同じ値です（第5回）。ですから、「時間的」「空間的」「光的」の区別は、立場によらず、2つの出来事の間の、決まった性質です。判定する関数を作って、いくつかの組で確かめます。

```python
def classify(dx, dct):
    """2つの出来事の間（位置の差 dx、ct の差 dct、同じ単位）の関係を判定する"""
    s2 = dct**2 - dx**2
    if abs(s2) < 1e-9:
        return "光的", s2
    return ("時間的" if s2 > 0 else "空間的"), s2

# O（原点）から見た、いくつかの出来事（x [光分], ct [光分]）
events = {"E1": (3, 5), "E2": (5, 3), "E3": (4, 4), "E4": (-2, -6)}
for name, (x, ct_) in events.items():
    kind, s2 = classify(x, ct_)
    print(f"{name}: x = {x:>2}, ct = {ct_:>2}   {kind}   s² = {s2:>4} 光分²")
```

結果を読みます。E1 は未来の光円錐の中（時間的）、E2 は外（空間的）、E3 はちょうど光の線の上（光的）、E4 は過去の光円錐の中（時間的）です。E2 は、$\Delta t = 3$ 分の間に、光は 3 光分しか進めないのに、5 光分離れているので、O からの光も届きません。

## 動く人の座標軸を描く

第5回の2つの立場を、そのまま図に描きます。立場 S は、$x$ 軸と $ct$ 軸の、ふつうの図です。立場 S' は、S から見て速さ $\beta c$ で $+x$ 向きに動く人（電車の人 P）の立場で、座標 $(x', ct')$ を使います。S' の座標軸を、S の図の上に描くには、次のように考えます。

- **$ct'$ 軸**：S' の座標軸の1本、$x' = 0$ の線です。つまり、P 自身の世界線です。P は S から見て $x = \beta\,ct$ を動くので、この線は、**縦から右へ傾いた直線**になります
- **$x'$ 軸**：$ct' = 0$、つまり、P から見て時刻 $0$ の出来事が並ぶ線です。第5回の変換の $ct' = \gamma\,(ct - \beta x) = 0$ から、$ct = \beta x$ です。**横から上へ傾いた直線**になります

この2本は、同じ角度（$\arctan\beta$）だけ、光の線（45度）の側に傾きます。偶然ではありません。光は、S' から見ても $x' = ct'$（45度）に乗らなくてはならないので、光の線は、新しい2本の軸のちょうど真ん中（角の二等分線）になります。$\beta$ を大きくするほど、2本の軸は、光の線に寄っていきます。

$x' = k$（一定）の線は、$ct'$ 軸に平行な線、$ct' = k$（一定）の線は、$x'$ 軸に平行な線です。第5回の変換から、

- $x' = \gamma(x - \beta\,ct) = k$ より、$x = \beta\,ct + k/\gamma$
- $ct' = \gamma(ct - \beta x) = k$ より、$ct = \beta x + k/\gamma$

で、どちらも直線です。これを格子として描くと、S' の座標の目盛りが、S の図の上に斜めの格子として見えます。

```python
def draw_moving_axes(ax, beta, lim=8, grid=True, color="tab:red"):
    """S の時空図の上に、速さ β の立場 S' の座標軸（と格子）を描く"""
    g = gamma_factor(beta)
    u = np.linspace(-4 * lim, 4 * lim, 5)           # 直線を引くための十分長い範囲
    if grid:
        kmax = int(2 * g * lim) + 1
        for k in range(-kmax, kmax + 1):
            ax.plot(beta * u + k / g, u, color=color, lw=0.5, alpha=0.35)   # x' = k の線
            ax.plot(u, beta * u + k / g, color=color, lw=0.5, alpha=0.35)   # ct' = k の線
    ax.plot(beta * u, u, color=color, lw=2)          # ct' 軸（x' = 0）
    ax.plot(u, beta * u, color=color, lw=2)          # x' 軸（ct' = 0）
    ax.text(beta * 0.9 * lim, 0.9 * lim, "ct' 軸", color=color, ha="left", va="top")
    ax.text(0.9 * lim, beta * 0.9 * lim, "x' 軸", color=color, ha="right", va="bottom")

beta = 0.6
g = gamma_factor(beta)
xE, ctE = 2.0, 4.0                          # 出来事 E の、S での座標 [光分]
xpE, ctpE = lorentz(xE, ctE, beta)          # S' での座標
print(f"γ = {g}")
print(f"E の S での座標 : (x, ct) = ({xE}, {ctE})")
print(f"E の S' での座標: (x', ct') = ({xpE:.3f}, {ctpE:.3f})")

fig, ax = plt.subplots(figsize=(7, 7))
ct = np.linspace(-8, 8, 5)
ax.plot(ct, ct, color="goldenrod", lw=2.5)
ax.plot(-ct, ct, color="goldenrod", lw=2.5)
draw_moving_axes(ax, beta)
ax.plot(xE, ctE, "ko")
ax.annotate("E", (xE, ctE), textcoords="offset points", xytext=(-14, 2))
# E を通る、S' の座標の線（x' = 一定 と ct' = 一定）
u = np.linspace(-20, 20, 5)
ax.plot(beta * u + xpE / g, u, "k--", lw=1)
ax.plot(u, beta * u + ctpE / g, "k--", lw=1)
setup_axes(ax)
ax.set_title(f"S の図の上の、S' の座標軸（β = {beta}）")
plt.show()
```

結果を読みます。赤い格子が、S' の座標の目盛りです。E の S' での座標 $(x', ct')$ は、E を通る2本の破線（$ct'$ 軸に平行な線と、$x'$ 軸に平行な線）が、それぞれ $x'$ 軸・$ct'$ 軸と交わる位置で読みます。S の座標を読むときの「軸に垂直に下ろす」のではなく、**もう1本の軸に平行に**線を引く、というのが、斜めの座標軸で読むときの決まりです。数では、第5回の変換で求めた値（上の出力）です。

格子のマスは、S の図のマスと違って、ひし形をしています。しかも、S' の1目盛り（たとえば、$ct' = 1$ 光分）は、図の上では、S の1目盛りより**長く**見えます。この図は、S の紙の上に描いた絵なので、S の定規で測ると、そう見えます。目盛りの長さが同じでないことを、確かめます。

```python
# ct' 軸の上の、ct' = 1 の点を、S の座標に戻す（x' = 0, ct' = 1 → x = βγ, ct = γ）
x_tick, ct_tick = beta * g, g
length_on_paper = np.hypot(x_tick, ct_tick)
print(f"ct' = 1 光分の目盛りの、紙の上の長さ: {length_on_paper:.4f}")
print(f"式 sqrt((1+β²)/(1-β²)) の値         : {np.sqrt((1 + beta**2) / (1 - beta**2)):.4f}")
```

2つの値は一致します。紙の上の長さが違うことは、見かけの問題で、S' の人にとっては、1目盛りは1光分です。時空図で、目盛りの長さを比べるときは、この点に注意します（目盛りの正しい比べ方は、後の節の双曲線で見ます）。

### 立場が速くなると、軸は光の線に寄る

$\beta$ を変えて、2本の軸を並べてみます。

```python
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for ax, beta in zip(axes, [0.3, 0.6, 0.9]):
    u = np.linspace(-8, 8, 5)
    ax.plot(u, u, color="goldenrod", lw=2.5)
    ax.plot(-u, u, color="goldenrod", lw=2.5)
    draw_moving_axes(ax, beta, grid=False)
    setup_axes(ax)
    ax.set_title(f"β = {beta}")
plt.tight_layout()
plt.show()
```

結果を読みます。$\beta = 0.3$ では、軸は、ふつうの軸から少しだけ傾きます。$\beta = 0.9$ では、2本の軸は、ほとんど光の線に重なります。$\beta \to 1$ では、2本の軸が、1本の光の線につぶれていくので、光の速さで動く立場は、座標軸が決まらず、作れません。

### やってみよう

`beta` を $-0.6$ にして、同じ図を描いてください。軸は、どちらへ傾きますか。

## 同時の線の傾き：第3回の同時のずれを図で見る

S の人にとって「同時」な出来事は、$ct$ が同じ出来事、つまり、**横の線**の上に並びます。S' の人にとって「同時」な出来事は、$ct'$ が同じ出来事で、$x'$ 軸に平行な線、つまり、**傾き $\beta$ の斜めの線**の上に並びます。

これで、第3回「『同時』は見る人によってずれる」の、電車の思考実験が、図に描けます。電車（長さ $2a$）の真ん中にあるランプが、出来事 O で光を出します。光は、電車の人 P から見て、同じ速さ $c$ で前にも後ろにも進み、同じ距離 $a$ を進むので、同時に、前の壁と後ろの壁に届きます。ホームの人 Q から見ると、どうでしょうか。

図には、次のものを描きます。壁の世界線は、$x' = \pm a$ の線で、$ct'$ 軸に平行です。第5回の変換で、$x = \beta\,ct \pm a/\gamma$ です。光は、O から、$x = ct$（前向き）と $x = -ct$（後ろ向き）の線で、壁と交わります。

- 後ろの壁に光が届く出来事 R：$x = -ct$ と $x = \beta ct - a/\gamma$ から、$ct_R = \dfrac{a/\gamma}{1+\beta}$
- 前の壁に光が届く出来事 F：$x = ct$ と $x = \beta ct + a/\gamma$ から、$ct_F = \dfrac{a/\gamma}{1-\beta}$

```python
beta = 0.6
g = gamma_factor(beta)
a = 3.0                                    # 電車の半分の長さ（電車の中で測る）[光分]
# 図が見やすいように、大きな数にしてあります（本物の電車なら、点にも描けません）

ct_R = (a / g) / (1 + beta)                # 後ろの壁に光が届く出来事（S での ct）
ct_F = (a / g) / (1 - beta)                # 前の壁に光が届く出来事
R = (-ct_R, ct_R)                          # (x, ct)
F = (+ct_F, ct_F)
print(f"S（ホーム）の立場: R は ct = {R[1]:.3f}（x = {R[0]:.3f}）、F は ct = {F[1]:.3f}（x = {F[0]:.3f}）")
print(f"S では、前に届くのが {F[1] - R[1]:.3f} 分遅れる")
print(f"第3回の式 γ·β·(2a) による値: {g * beta * 2 * a:.3f} 分")

# S' で見ると、どちらも ct' = a（光が距離 a を進むのにかかる時間）のはず
print("R の S' での座標 (x', ct') =", tuple(round(float(v), 3) for v in lorentz(*R, beta)))
print("F の S' での座標 (x', ct') =", tuple(round(float(v), 3) for v in lorentz(*F, beta)))
```

結果を読みます。S' では、2つの出来事は、どちらも $ct' = 3$ 光分（光が距離 $a = 3$ 光分を進む時間）で、同時です。S では、後ろに届く出来事 R の方が先で、約 $1.5$ 分、前に届く出来事 F が、約 $6$ 分で、$4.5$ 分も遅れます。この $4.5$ 分は、第3回で結果だけ使った、同時のずれの式 $\gamma\,v\,L/c^2$（$L = 2a$）と一致します（第5回で、変換から出しました）。図に描いてみます。

```python
fig, ax = plt.subplots(figsize=(7, 7))
ctl = np.linspace(-1, 8, 100)
ax.plot(ctl, ctl, color="goldenrod", lw=2.5, label="光（前向き）")
ax.plot(-ctl, ctl, color="goldenrod", lw=2.5, ls="--", label="光（後ろ向き）")
ax.plot(beta * ctl - a / g, ctl, color="tab:blue", lw=2, label="後ろの壁")
ax.plot(beta * ctl + a / g, ctl, color="tab:blue", lw=2, label="前の壁")
ax.plot(beta * ctl, ctl, color="gray", lw=1, label="電車の中央（ランプ）")
ax.plot(0, 0, "ko")
ax.annotate("O（ランプが光る）", (0, 0), textcoords="offset points", xytext=(8, -14))

for (x, ct_), name in [(R, "R"), (F, "F")]:
    ax.plot(x, ct_, "ro")
    ax.annotate(name, (x, ct_), textcoords="offset points", xytext=(6, 4), color="red")
    ax.axhline(ct_, color="gray", ls=":", lw=1)              # S で同時の線（横）

# S' で同時な線：R と F を結ぶ、傾き β の線
xx = np.linspace(R[0] - 1, F[0] + 1, 5)
ax.plot(xx, R[1] + beta * (xx - R[0]), "r--", lw=1.5, label="S' で同時な線")
setup_axes(ax, (-5, 8), (-1, 8))
ax.set_title("電車の中のランプの光が、前後の壁に届く")
ax.legend(loc="upper left", fontsize=9)
plt.show()
```

結果を読みます。赤い破線（S' で同時な線）の上に、R と F が並びます。この線は、右上がりに傾いているので、S の横の線（灰色の点線）で見ると、R の方が低い、つまり**先**です。「同時が傾く」というのは、このことです。$\beta$ が大きいほど、この線は45度に近づき、R と F の高さの差（S での先後のずれ）が大きくなります。

## 時間的・空間的・光的と、原因と結果

第3回の最後で、「ずれても、原因と結果の順は入れかわらない」と述べました。第5回では、これを式で確かめました。この節では、同じことを図で見ます。

出来事 A を原点にします。出来事 B が、A の未来の光円錐の中（時間的）にあるか、外（空間的）にあるかで、様子が違います。

- 時間的な B：どの立場の $x'$ 軸も、光の線より寝ている（傾きが1より小さい）ので、未来の光円錐の中の B は、いつも $x'$ 軸の上側にあります。つまり、**どの立場でも B は A より後**です
- 空間的な B：B は、ある立場の $x'$ 軸の下側に来ることがあります。その立場では、$ct'_B < 0$、つまり、**B が A より先**です

$\beta$ を変えて、$ct'_B$ の値の変わり方を描いてみます。

```python
betas = np.linspace(-0.99, 0.99, 397)
B_timelike = (2.0, 5.0)            # 時間的（x = 2, ct = 5）
B_spacelike = (5.0, 2.0)           # 空間的（x = 5, ct = 2）

fig, ax = plt.subplots(figsize=(7, 4.5))
for (x, ct_), label, color in [(B_timelike, "時間的（x=2, ct=5）", "tab:blue"),
                               (B_spacelike, "空間的（x=5, ct=2）", "tab:orange")]:
    _, ctp = lorentz(x, ct_, betas)
    ax.plot(betas, ctp, color=color, label=label)
ax.axhline(0, color="black", lw=0.8)
ax.set_xlabel("立場 S' の速さ β = v/c")
ax.set_ylabel("B の ct'（A より後なら正）[光分]")
ax.set_title("立場を変えたときの、A と B の先後")
ax.legend()
plt.show()

print("時間的な B の ct' の最小値:", round(float(lorentz(*B_timelike, betas)[1].min()), 3), "（正なので、どの立場でも B が後）")
print("空間的な B が、A と同時になる β:", B_spacelike[1] / B_spacelike[0])
```

結果を読みます。時間的な B（青）は、$\beta$ をどう変えても $ct'$ が正のままです。空間的な B（橙）は、$\beta = 0.4$ で $0$（A と同時）になり、それより大きい $\beta$ では負、つまり、B が先になります。この $0.4$ は、2つの出来事を結ぶ線の傾き（$ct/x = 2/5$）です。図でいうと、「S' の $x'$ 軸が、B を通る傾きになったとき、同時」ということです。

ここから、次のことが言えます。

- 時間的（光円錐の中）：先後は、どの立場でも同じです。原因と結果になれます
- 空間的（光円錐の外）：先後が入れかわって見える立場があります（どの立場でも入れかわる、というわけではありません）。どちらかが、どちらかの原因になることはありません（光より速い信号が必要になるからです）
- 光的：光だけが結べる関係で、先後は入れかわりません

もし、光より速く届く信号があったらどうなるか、例題の問4で確かめます。結果の先取りですが、ある立場から見ると、信号が受け取られた出来事が、送られた出来事より先になります。原因が結果より先、という順を、どの立場でも保つには、信号は光より速く進めない、と考えることになります（これは思考実験です。光より速く情報を送れる信号は、見つかっていません）。

## 図の上で、時計の遅れを読む

第4回「動く時計は遅れ、動く物は縮む」の、時間の遅れを、図で読みます。時間的な2つの出来事 O と E を結ぶ、直線の世界線を考えます。その上を動く時計が測る時間（固有時）は、

$$\tau = \frac{\sqrt{(c\,\Delta t)^2 - (\Delta x)^2}}{c}$$

です（O を原点にして、$\Delta t = t$、$\Delta x = x$ とします）。$c = 1$ の単位（光分・分）では、$\tau = \sqrt{(ct)^2 - x^2}$ で、これは第5回の $\sqrt{s^2}/c$ です。

動く時計 B が、O で時計を $0$ に合わせて、S から見て速さ $0.6c$（$\beta = 0.6$）で動くとします。S の時計 A は、原点で止まっています（$x = 0$）。S の時刻が $ct = 5$ 光分（$t = 5$ 分）のとき、B は $x = 3$ 光分の位置にいます（この出来事を E とします）。このとき B の時計は、何分を指すでしょうか。

```python
beta = 0.6
g = gamma_factor(beta)
E = (beta * 5.0, 5.0)                       # B の世界線の上の、S で ct = 5 の点（x, ct）
tau_P = np.sqrt(E[1]**2 - E[0]**2)          # B の固有時（その点までに B の時計が進む時間）[分]
print(f"E = (x, ct) = {E}")
print(f"B の時計の読み（固有時）τ = {tau_P:.3f} 分")
print(f"t/γ = {E[1] / g:.3f} 分（第4回の式から求めた値）")
```

結果を読みます。S の時計が $5$ 分進む間に、B の時計は $4$ 分しか進みません。第4回の $\Delta t = \gamma\,\Delta\tau$（$5 = 1.25 \times 4$）のとおりです。

この「4分」を、図に描きます。$\sqrt{(ct)^2 - x^2} = 4$ を満たす点の並びは、$(ct)^2 - x^2 = 16$ という、**双曲線**です（原点からの固有時が $4$ 分の出来事の集まり）。この曲線は、$s^2$ が立場によらず変わらないことから、どの立場でも、原点から固有時 $4$ 分の点が並ぶ曲線です。S の時計 A の読みが $4$ 分の点（$x = 0$, $ct = 4$）も、B の時計の読みが $4$ 分の点 E も、この曲線の上にあります。S' の座標軸の、目盛りを正しく比べるには、この曲線を使います。

次に、「お互いさま」を図で見ます。E を通る、S' で同時の線（傾き $\beta$）を引いて、S の時計 A の世界線（縦軸）との交点を求めます。この交点の $ct$ が、B（S'）から見て、「E と同時の A の時計の読み」です。

```python
# E を通る S' の同時の線（傾き β）が、縦軸（x = 0）と交わる点の ct
ct_A_seen_by_B = E[1] - beta * E[0]
print(f"B から見て、E と同時の A の時計の読み: {ct_A_seen_by_B:.3f} 分")
print(f"B の読み τ / γ                        : {tau_P / g:.3f} 分")

fig, ax = plt.subplots(figsize=(8, 7))
ctl = np.linspace(0, 8, 100)
ax.plot(ctl, ctl, color="goldenrod", lw=2.5)
ax.plot(-ctl, ctl, color="goldenrod", lw=2.5)
ax.plot(0 * ctl, ctl, color="black", lw=2, label="A の世界線（S の時計）")
ax.plot(beta * ctl, ctl, color="tab:red", lw=2, label="B の世界線（動く時計）")

# 固有時 4 分の双曲線 ct² - x² = 16
xh = np.linspace(-4, 6, 200)
ax.plot(xh, np.sqrt(16 + xh**2), color="tab:green", lw=1.5, label="固有時 4 分の点（ct² - x² = 16）")

ax.plot(*E, "ro")
ax.annotate("E（B の時計 4 分）", E, textcoords="offset points", xytext=(8, -4), color="red")
ax.plot(0, 4, "go")
ax.annotate("A の時計 4 分", (0, 4), xytext=(-8.7, 3.0), color="green",
            arrowprops=dict(arrowstyle="->", color="green"))

ax.plot([0, E[0]], [E[1], E[1]], "k:", lw=1.2)               # S で同時（E と、A の ct = 5）
ax.plot(0, E[1], "ko")
ax.annotate("S では\nA の時計は 5 分", (0, E[1]), xytext=(-8.7, 4.6),
            arrowprops=dict(arrowstyle="->", color="black"))

xx = np.linspace(0, E[0], 5)
ax.plot(xx, E[1] + beta * (xx - E[0]), "r--", lw=1.2)       # S' で同時
ax.plot(0, ct_A_seen_by_B, "ro")
ax.annotate("B から見ると\nA の時計は 3.2 分", (0, ct_A_seen_by_B), xytext=(-8.7, 1.0), color="red",
            arrowprops=dict(arrowstyle="->", color="red"))

setup_axes(ax, (-9, 7), (-1, 8))
ax.set_title("図で読む、時間の遅れとお互いさま")
ax.legend(loc="lower right", fontsize=9)
plt.show()
```

結果を読みます。

- S の立場：E と同時な A の時計は $5$ 分（黒の点線）。B の時計は $4$ 分なので、B が遅れています
- B の立場：E と同時な A の時計は $3.2$ 分（赤の破線）。B の時計は $4$ 分なので、**A が遅れています**
- 3.2 分は、B の読み $4$ 分を $\gamma = 1.25$ で割った値で、第4回で述べ、第5回で式で確かめた「どちらから見ても、相手の時計が遅れる」と、同じです

矛盾に見えるのは、「同時」の線が、S と S' で違うからです。S は水平な線で A の読みを、S' は傾いた線で A の読みを、それぞれ選んでいます。同じ E でも、「E と同時の A の時計」が、別の出来事だからです。

図の上では、B の世界線の方が、A の世界線より、**長く**見えます（$ct = 5$ までの紙の上の長さは、A は $5$、B は $\sqrt{5^2 + 3^2} \approx 5.83$）。それなのに、時計の読みは、B の方が小さい（4 分）です。紙の上の長さは $\sqrt{(ct)^2 + x^2}$ ですが、時計の読みは、足し算ではなく引き算の $\sqrt{(ct)^2 - x^2}$ で決まるので、「紙の上で長い線ほど、長い時間」という感覚が、そのままでは使えません。時空図は、見た目の長さではなく、この式で読みます。

## 実例：夜空の星は、過去の光

夜空に見える星や、昼の太陽は、過去の姿です。時空図では、これは次のように読めます。私たちの目に光が届くのは、光円錐の、**過去側の線**に沿ってきた光が、いまの私に届くからです。

太陽と地球の距離は、$1\ \mathrm{au}$（天文単位）$\approx 1.496 \times 10^{11}\ \mathrm{m}$ です。光が届くまでの時間を、計算します。

```python
t_sun_s = au_m / c_light                    # 太陽の光が地球に届く時間 [s]
x_sun = au_m / c_light / 60                 # 光分に換算（距離 [光分] = 時間 [分]）
print(f"太陽の光が地球に届くまで: {t_sun_s:.1f} s = {t_sun_s / 60:.2f} 分")

fig, ax = plt.subplots(figsize=(7, 5))
ct = np.linspace(-12, 12, 5)
ax.plot(0 * ct, ct, color="tab:blue", lw=2, zorder=3, label="地球（観測する人）")
ax.plot(x_sun + 0 * ct, ct, color="tab:orange", lw=2, label="太陽")
ax.plot([x_sun, 0], [-x_sun, 0], color="goldenrod", lw=2.5, label="いま届く光")
ax.plot(0, 0, "ko")
ax.annotate("いま、地球で見る", (0, 0), textcoords="offset points", xytext=(6, 6))
ax.plot(x_sun, -x_sun, "o", color="tab:orange")
ax.annotate("光が出た出来事", (x_sun, -x_sun), textcoords="offset points", xytext=(6, -14))
ax.plot(x_sun, 0, "s", color="tab:orange")
ax.annotate("「いま」の太陽", (x_sun, 0), textcoords="offset points", xytext=(6, 6))
setup_axes(ax, (-3, 13), (-12, 6))
ax.set_title("太陽を見る：過去の光円錐の線に沿って、光が来る")
ax.legend(loc="upper right")
plt.show()
```

結果を読みます。いま見えている太陽の光は、約 $8.3$ 分前（約 $499$ 秒前）に太陽を出た光です。太陽の「いま」（図の四角）は、地球の「いま」（原点）から見て、光円錐の**外**（空間的）にあります。地球にいる私たちは、太陽の「いま」を、$8$ 分あまりたたないと知ることができません。地球の「いま」から送った信号も、太陽に届くのは $8$ 分あまり後で、太陽の「いま」には届きません。太陽系にいちばん近い恒星のプロキシマ・ケンタウリ（約 $4.2$ 光年）なら、見えているのは約 $4.2$ 年前の姿です。夜空は、いろいろな遠さの過去が、1つに重なって見えている、時空図の、過去の光円錐の面です。

## 例題

前の節までに定義した関数 `gamma_factor`、`lorentz`、`setup_axes`、`classify`、`draw_moving_axes` を使ってかまいません。位置・時間は、光分・分（$c = 1$）で扱います。

### 問1

原点の出来事 O から見て、次の出来事は、時間的・空間的・光的のどれでしょうか。時間的なものは、O から、その出来事まで動く時計が測る時間（固有時）も、求めましょう。

(a) $(x, ct) = (3, 7)$　(b) $(x, ct) = (7, 3)$　(c) $(x, ct) = (-6, 6)$　(d) $(x, ct) = (4, -5)$

詰まったら AI にこう聞いてみよう：

```text
答えは言わずに、ヒントを1つだけください。
時空図で、2つの出来事が時間的か空間的かは、(ct)² と x² のどちらが大きいかで決まる、と聞きました。判定のしかたを、例を使って教えてください。
```

```python
# ここに書いてみよう
```

### 問2

速さ $0.8c$ の立場 S' の座標軸を、`draw_moving_axes` で描きましょう。S の出来事 $(x, ct) = (2, 6)$ の S' での座標 $(x', ct')$ を、`lorentz` で求めましょう。その出来事は、S' から見て、$x'$ 軸の上側・下側のどちらにありますか。また、$x'$ 軸と $ct'$ 軸は、横軸・縦軸から、それぞれ何度傾いていますか。

詰まったら AI にこう聞いてみよう：

```text
答えは言わずに、ヒントを1つだけください。
時空図で、速さ β の立場の x' 軸と ct' 軸は、ふつうの軸から、それぞれ何度傾きますか。角度は、β のどんな関数ですか。
```

```python
# ここに書いてみよう
```

### 問3

（自分で考えて書く問題）宇宙船が、$0.8c$ で、地球（S の原点）を出発しました。S の時刻が $ct = 10$ 光分のとき、（1）宇宙船は、どの位置にいますか。（2）そのとき、宇宙船の時計は何分を指しますか。（3）宇宙船から見て、この出来事と同時の、地球の時計は何分を指していますか。「お互いさま」になっていることを、確かめましょう。

詰まったら AI にこう聞いてみよう：

```text
答えは言わずに、ヒントを1つだけください。
時空図で、動く時計が測る時間（固有時）は、世界線の上の、2つの出来事の ct と x の差から、どう計算しますか。動く立場から見て「同時」な線は、どんな傾きですか。
```

```python
# ここに書いてみよう
```

### 問4

（自分で考えて書く問題）S で、出来事 A を $(x, ct) = (0, 0)$ とし、A から光の $2$ 倍の速さで届く信号を、仮に考えます。この信号が、$x = 4$ 光分の場所で受け取られる出来事を B とします。（1）B の $ct$ は、いくつですか。（2）速さ $0.8c$ の立場 S' では、B の $ct'$ は、いくつですか。A と B の先後は、どうなりますか。（3）この結果から、光より速い信号があると、何が困りますか。

詰まったら AI にこう聞いてみよう：

```text
答えは言わずに、ヒントを1つだけください。
速さ 2c で x = 4 まで届く信号の、受け取る出来事の ct は、どう求めますか。それを、ローレンツ変換で ct' に直すと、符号はどうなりますか。
```

```python
# ここに書いてみよう
```

## この回のポイント

- 時空図は、横軸 $x$、縦軸 $ct$ の図で、物の動きは世界線、光は45度の線になる。光より遅い物の世界線は、45度より立っている。出来事 O から見て、光円錐の中は、O の未来・過去（時間的、$s^2 = (c\,\Delta t)^2 - \Delta x^2 > 0$）、外は、光でも結べない関係（空間的、$s^2 < 0$）で、線の上は光的（$s^2 = 0$）
- 動く立場の $ct'$ 軸と $x'$ 軸は、光の線を真ん中にして、同じ角度（$\arctan\beta$）だけ寄る。S の同時は横の線、S' の同時は傾き $\beta$ の線で、第3回の同時のずれは、この傾きとして見える。時間的な組は、どの立場でも先後が同じで、空間的な組は、先後が入れかわる立場がある（だから原因と結果にならない）
- 動く時計の読み（固有時）は $\sqrt{(c\,\Delta t)^2 - (\Delta x)^2}/c$ で、図の上の見かけの長さではない。S から見て B が遅れ、B から見て A が遅れる「お互いさま」は、同時の線が違うことで、矛盾なく図に描ける

## 解答

### 問1の解答

```python
for name, (x, ct_) in {"(a)": (3, 7), "(b)": (7, 3), "(c)": (-6, 6), "(d)": (4, -5)}.items():
    kind, s2 = classify(x, ct_)
    msg = f"{name} {kind}（s² = {s2}）"
    if kind == "時間的":
        msg += f"  固有時 = {np.sqrt(s2):.3f} 分"
    print(msg)
```

(a) $s^2 = 49 - 9 = 40 > 0$ なので時間的（未来側）で、固有時は $\sqrt{40} \approx 6.32$ 分です。(b) $s^2 = 9 - 49 = -40 < 0$ なので空間的です。(c) $s^2 = 36 - 36 = 0$ なので光的で、光の線の上です（$x = -ct$ の、左向きの光）。(d) $s^2 = 25 - 16 = 9 > 0$ なので時間的（過去側。$ct < 0$）で、O から見て過去の出来事です。固有時は $3$ 分です（出来事 (d) から O までの、動く時計が測る時間）。

### 問2の解答

```python
beta = 0.8
xp, ctp = lorentz(2.0, 6.0, beta)
print(f"x' = {xp:.3f} 光分, ct' = {ctp:.3f} 光分")
print("軸の傾き（横軸・縦軸から）:", round(float(np.degrees(np.arctan(beta))), 2), "度")

fig, ax = plt.subplots(figsize=(7, 7))
u = np.linspace(-8, 8, 5)
ax.plot(u, u, color="goldenrod", lw=2.5)
ax.plot(-u, u, color="goldenrod", lw=2.5)
draw_moving_axes(ax, beta)
ax.plot(2.0, 6.0, "ko")
setup_axes(ax)
plt.show()
```

$\gamma = 1/\sqrt{1 - 0.64} = 5/3$ なので、$x' = (5/3)(2 - 0.8 \times 6) \approx -4.67$ 光分、$ct' = (5/3)(6 - 0.8 \times 2) \approx 7.33$ 光分です。$ct' > 0$ なので、S' から見ても、$x'$ 軸の上側（未来側）にあります。$x'$ 軸も $ct'$ 軸も、$\arctan 0.8 \approx 38.7$ 度だけ、光の線の側に傾いています。なお、この出来事の $s^2 = 36 - 4 = 32$ と、$ct'^2 - x'^2 = 53.8 - 21.8 = 32$ も、一致します。

### 問3の解答

```python
beta = 0.8
g = gamma_factor(beta)
ct_now = 10.0
x_ship = beta * ct_now
tau_ship = np.sqrt(ct_now**2 - x_ship**2)
print(f"（1）宇宙船の位置 x = {x_ship} 光分")
print(f"（2）宇宙船の時計 τ = {tau_ship:.3f} 分（t/γ = {ct_now / g:.3f}）")
ct_earth_seen = ct_now - beta * x_ship       # 宇宙船の同時の線（傾き β）が、地球（x = 0）と交わる点
print(f"（3）宇宙船から見て同時の、地球の時計 = {ct_earth_seen:.3f} 分（τ/γ = {tau_ship / g:.3f}）")
```

（1）$x = 0.8 \times 10 = 8$ 光分です。（2）$\tau = \sqrt{10^2 - 8^2} = 6$ 分で、$t/\gamma = 10 \times 0.6 = 6$ 分とも合います。（3）宇宙船の同時の線は、傾き $0.8$ なので、地球の世界線（$x = 0$）との交点は、$ct = 10 - 0.8 \times 8 = 3.6$ 分です。$3.6 = 6/\gamma = 6 \times 0.6$ で、宇宙船の時計（6 分）より、地球の時計（3.6 分）の方が遅れて見えます。S から見ると宇宙船が遅れ（6 分 $<$ 10 分）、宇宙船から見ると地球が遅れる（3.6 分 $<$ 6 分）、という「お互いさま」です。

### 問4の解答

```python
beta = 0.8
x_B = 4.0
ct_B = x_B / 2.0                              # 速さ 2c：ct = x / 2
xp_B, ctp_B = lorentz(x_B, ct_B, beta)
print(f"（1）B の ct = {ct_B} 光分")
print(f"（2）S' での B: x' = {xp_B:.3f} 光分, ct' = {ctp_B:.3f} 光分")
print("A と B の先後（S'）:", "B が A より先" if ctp_B < 0 else "A が先")
```

（1）信号の速さが $2c$ なので、$x = 4$ 光分まで進むのに $2$ 分かかり、$ct = 2$ 光分です。（2）$\gamma = 5/3$ なので、$ct' = (5/3)(2 - 0.8 \times 4) = -2$ 光分です。負なので、S' では、B が A より**先**です。（$x' = (5/3)(4 - 0.8 \times 2) = 4$ 光分）。（3）S' から見ると、信号は、送られる前に受け取られることになり、結果が原因より先になります。光より速い信号が1つでもあると、ある立場では、原因と結果の順が入れかわってしまいます。この矛盾を避けるために、この理論では、信号や物が光より速く進めない、と考えます。なお、A と B の間の $s^2 = 4 - 16 = -12 < 0$ で、空間的です。

次の回：第7回「速さの足し算と双子のパラドックス」
