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

# 教材1「物理のための数学」第1部 第7回　ベクトル：向きと大きさのある量

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/1_math/part1/07_vectors.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

**この回でできるようになること**

- 「大きさだけの量（スカラー）」と「大きさと向きのある量（ベクトル）」を見分け、ベクトルを矢印と成分（2次元・3次元）で表して、成分から大きさと向きを、大きさと向きから成分を求められる
- ベクトルの足し算・引き算・実数倍を、矢印の図と成分の計算の両方でやり、NumPy の配列と matplotlib の `quiver` で計算して描ける
- 力のつりあい、川を渡る船、歩いた道のりの合計、斜面の上の物にはたらく重力、といった場面を、ベクトルの足し算と分解で解ける

**先に済ませておく回**：第2回「物理の量と単位、次元で式を確かめる」

```python
!pip install matplotlib-fontja
```

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib_fontja
from scipy import constants
```

## 大きさだけの量と、向きもある量

スマホの地図アプリで「ここから東へ 300 m」と言われるのと、ただ「300 m」と言われるのとでは、役に立ち方がまるで違います。物理の量には、**大きさ（と単位）だけで決まる量**と、**大きさのほかに向きも決めないと決まらない量**があります。

- 大きさだけの量を **スカラー** といいます。質量、時間、温度、エネルギー、速さ、道のりなどです
- 大きさと向きをあわせもつ量を **ベクトル** といいます。速度、変位（位置の変化）、力、加速度などです

似た名前の組が、対になって出てきます。

| スカラー | ベクトル | 違い |
| --- | --- | --- |
| 速さ | 速度 | 速度は「どちらへ」まで含む。速さは速度の大きさ |
| 道のり | 変位 | 変位は「始めから終わりへの矢印」。道のりは通った道の長さ |

たとえば、1 周 400 m のトラックを 80 秒で 1 周して、スタート地点に戻ってきたとします。道のりは 400 m、平均の速さは $400\ \mathrm{m}/80\ \mathrm{s} = 5\ \mathrm{m/s}$ です。ところが、始めの位置と終わりの位置は同じなので、変位は $0$ で、平均の速度も $0$ です。「向きも含めて数える」と、行って戻る動きは打ち消し合うのです。

力も、ベクトルの代表です。重い箱を 2 人で引くとき、同じ大きさの力でも、同じ向きに引けば強く働き、反対向きに引けば打ち消し合います。この「向きを含めて足す」ルールを、この回でしっかり作ります。第2回「物理の量と単位、次元で式を確かめる」で見たとおり、物理の量は単位をもちます。ベクトルの各成分も、大きさも、同じ単位（力なら N、速度なら m/s）をもちます。

## 矢印で表す、成分で表す

ベクトルは **矢印** で表します。矢印の長さが大きさ、矢印の向きがベクトルの向きです。矢印をどこに置くかは自由で、**長さと向きが同じ矢印は、同じベクトル** です。

平面で考えるときは、横に $x$ 軸、縦に $y$ 軸をとり、ベクトルを **成分** で表します。始めから終わりまでに、$x$ 方向へいくつ、$y$ 方向へいくつ進むかを並べたものです。

$$
\vec{a} = (a_x,\ a_y)
$$

$\vec{a}$ は「ベクトル $a$」と読みます（矢印を上に付けて、スカラーと区別します）。$a_x$ を $x$ 成分、$a_y$ を $y$ 成分といいます。$\vec{a}=(3,\,2)$ なら、右へ 3、上へ 2 進む矢印です。

もう1つ、書き方があります。$x$ 軸の向きの長さ 1 のベクトルを $\hat{i}$、$y$ 軸の向きの長さ 1 のベクトルを $\hat{j}$（3次元なら $z$ 軸の向きを $\hat{k}$）と決め、**単位ベクトル** と呼びます。すると

$$
\vec{a} = a_x\,\hat{i} + a_y\,\hat{j}
$$

と書けます。「$\hat{i}$ を $a_x$ 個、$\hat{j}$ を $a_y$ 個」の意味で、$(a_x, a_y)$ と同じものを別の書き方で表しているだけです。

NumPy では、成分を並べた配列がそのままベクトルです。描くには `quiver` を使います。

```python
a = np.array([3.0, 2.0])         # ベクトル a = (3, 2)
print("x 成分:", a[0], "  y 成分:", a[1])

def draw_arrow(ax, vec, origin=(0.0, 0.0), **kwargs):
    """origin から vec の矢印を描く（軸の目盛りどおりの長さと向きにする）"""
    ax.quiver(origin[0], origin[1], vec[0], vec[1],
              angles="xy", scale_units="xy", scale=1, **kwargs)

fig, ax = plt.subplots()
draw_arrow(ax, a, color="C0", width=0.012)
ax.plot([0, a[0]], [0, 0], "k:")                 # x 成分
ax.plot([a[0], a[0]], [0, a[1]], "k:")           # y 成分
ax.text(a[0] / 2, -0.25, r"$a_x = 3$", ha="center")
ax.text(a[0] + 0.1, a[1] / 2, r"$a_y = 2$")
ax.text(1.0, 1.4, r"$\vec{a}$", color="C0", fontsize=14)
ax.set_xlim(-0.5, 4.5)
ax.set_ylim(-0.8, 3)
ax.set_aspect("equal")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_title("ベクトル a = (3, 2) と成分")
plt.show()
```

`quiver` の `angles="xy", scale_units="xy", scale=1` は、「矢印を軸の目盛りどおりの長さと向きで描く」ための指定です。これを付けないと、画面の大きさに合わせて矢印の長さが調整されてしまいます。以降の図では、上の `draw_arrow` を使い回します。`draw_arrow` の `**kwargs` は、`color` や `width`（矢印の太さ）のような「名前=値」の指定をまとめて受け取り、そのまま `quiver` に渡す書き方です。

3次元では、成分が 3 つになります。$\vec{a} = (a_x, a_y, a_z) = a_x\hat{i} + a_y\hat{j} + a_z\hat{k}$ です。NumPy では、要素が 3 つの配列にするだけです。

```python
b = np.array([1.0, 2.0, 2.0])    # 3次元のベクトル b = (1, 2, 2)
print(b, " 成分の数:", b.size)
```

### やってみよう

- ベクトル `a` を $(-2,\ 3)$ や $(0,\ -2)$ に変えて、図の矢印がどちらを向くか確かめましょう。成分が負だと、どちらへ進みますか（このままだと矢印が図の外に出るので、`ax.set_xlim(-4, 4)`、`ax.set_ylim(-4, 4)` に変えて描きます。`ax.text` の「$a_x=3$」などの文字は、書いたとおりに出るだけなので、消してかまいません）
- 矢印の始点（`origin`）を $(1,\ 1)$ に変えて描いてみましょう。矢印の長さと向きは変わりますか

## 大きさと向き

ベクトルの **大きさ** は、矢印の長さです。$\vec{a}=(a_x,\,a_y)$ なら、横 $a_x$、縦 $a_y$ の直角三角形の斜辺なので、三平方の定理から

$$
|\vec{a}| = \sqrt{a_x^2 + a_y^2}
$$

です。$|\vec{a}|$ は「$\vec{a}$ の大きさ」と読みます。3次元の $\vec{b}=(b_x, b_y, b_z)$ は、まず $xy$ 平面の上の長さ $\sqrt{b_x^2+b_y^2}$ を出し、それと高さ $b_z$ にもう一度三平方の定理を使うので、

$$
|\vec{b}| = \sqrt{b_x^2 + b_y^2 + b_z^2}
$$

です。単位は、成分と同じです（速度 $(3,\,4)\ \mathrm{m/s}$ の大きさ、つまり速さは $5\ \mathrm{m/s}$）。

**向き** は、$x$ 軸の正の向きから反時計回りに測った角度 $\theta$ で表します。直角三角形の辺の比から $\tan\theta = a_y/a_x$ です。ここで落とし穴があります。$\arctan(a_y/a_x)$ だけでは、向きが決まらないのです。

```python
for ax_, ay_ in [(1, 1), (-1, 1), (-1, -1), (1, -1)]:
    theta_naive = np.degrees(np.arctan(ay_ / ax_))      # 割り算してから arctan
    theta = np.degrees(np.arctan2(ay_, ax_))            # arctan2(y 成分, x 成分)
    print(f"({ax_:2d}, {ay_:2d})   arctan(y/x) = {theta_naive:6.1f} 度   arctan2(y, x) = {theta:6.1f} 度")

print("(0, 2) の向き:", np.degrees(np.arctan2(2, 0)), "度")
```

$(1,\,1)$ と $(-1,\,-1)$ は、割り算すると同じ $1$ になるので、`arctan` は同じ $45$ 度を返します。でも、向きは正反対です。$(-1,\,1)$ は左上（$135$ 度）を向いているのに、`arctan` は $-45$ 度（右下の向き）を返します。`np.arctan2(y, x)` は、$x$ と $y$ の符号を見て、正しい象限の角度を返します（$-180$ 度から $180$ 度の範囲。引数の順番は $y$ が先です）。$x=0$ の $(0,\,2)$ のように、割り算ができない場合でも $90$ 度と出ます。

逆に、大きさ $A$ と向き $\theta$ から成分を出すには、直角三角形の辺と角の関係から

$$
a_x = A\cos\theta,\qquad a_y = A\sin\theta
$$

です。たとえば、$50\ \mathrm{N}$ の力が、水平から $30$ 度上向きにはたらくとき、

```python
A = 50.0                      # 力の大きさ [N]
theta = np.radians(30.0)      # 向き（ラジアンに直す）
F = A * np.array([np.cos(theta), np.sin(theta)])
print(f"成分: ({F[0]:.2f}, {F[1]:.2f}) N")

# 成分から大きさと向きに戻して、確かめる
print(f"大きさ: {np.hypot(F[0], F[1]):.2f} N   向き: {np.degrees(np.arctan2(F[1], F[0])):.1f} 度")
print(f"大きさ（np.linalg.norm）: {np.linalg.norm(F):.2f} N")
```

水平方向に約 $43.3\ \mathrm{N}$、鉛直方向に $25.0\ \mathrm{N}$ です。大きさを出す道具として、$\sqrt{a_x^2+a_y^2}$ を計算する `np.hypot`（2 成分用）と、何成分でも使える `np.linalg.norm` があります。

大きさが 1 のベクトルは **単位ベクトル** です。どんなベクトルも、自分の大きさで割れば、同じ向きの単位ベクトルになります。$\hat{a} = \vec{a}/|\vec{a}|$ と書きます（大きさ 0 のベクトルは割れません）。「向きだけを取り出す」操作です。

```python
b = np.array([1.0, 2.0, 2.0])
size_b = np.linalg.norm(b)          # sqrt(1 + 4 + 4) = 3
b_hat = b / size_b                   # b と同じ向きの単位ベクトル
print("大きさ:", size_b)
print("単位ベクトル:", b_hat, "  その大きさ:", np.linalg.norm(b_hat))
```

### やってみよう

- `F` の例で、角度を $0$ 度、$60$ 度、$90$ 度に変えて、水平成分・鉛直成分がどう変わるか見ましょう。$90$ 度のとき、水平成分はいくつになるはずですか
- ベクトル $(-3,\ -4)$ の大きさと向きを、`np.arctan2` で求めましょう。向きは何度になりますか（$-180$ 度から $180$ 度の範囲で出ます）

## 足し算と引き算、実数倍

ベクトルの足し算は、矢印を **つなぐ** ことです。$\vec{a}$ の矢印の先から $\vec{b}$ の矢印を続けて描き、始めから終わりへの矢印が $\vec{a}+\vec{b}$ です。$\vec{a}$ と $\vec{b}$ の始点を合わせて、2 辺とする平行四辺形を描いたときの対角線と同じものになります（つなぐ順番を入れ替えても、同じ点に着きます）。

成分で見ると、$x$ 方向に進んだ分どうし、$y$ 方向に進んだ分どうしを足すだけです。

$$
\vec{a}+\vec{b} = (a_x+b_x,\ a_y+b_y)
$$

**引き算** $\vec{a}-\vec{b}$ は、$\vec{b}$ の終点から $\vec{a}$ の終点へ向かう矢印です（$\vec{b}$ に足すと $\vec{a}$ になるものが $\vec{a}-\vec{b}$）。成分では $(a_x-b_x,\ a_y-b_y)$ です。

**実数倍** $c\,\vec{a}$ は、矢印の長さを $|c|$ 倍にしたものです。$c>0$ なら向きは同じ、$c<0$ なら向きが逆になります。成分では $(c\,a_x,\ c\,a_y)$ です。$(-1)\vec{a}$ は、$\vec{a}$ と大きさが同じで向きが逆のベクトルです。

NumPy の配列は、足し算・引き算・実数倍を、そのまま成分ごとの計算として行います。

```python
a = np.array([3.0, 1.0])
b = np.array([1.0, 2.0])

print("a + b  =", a + b)
print("a - b  =", a - b)
print("2 * a  =", 2 * a)
print("-b     =", -b)
print("|a + b| =", np.linalg.norm(a + b), "  |a| + |b| =", np.linalg.norm(a) + np.linalg.norm(b))
```

最後の行に注目してください。$|\vec{a}+\vec{b}| = \sqrt{4^2+3^2}=5$ ですが、$|\vec{a}|+|\vec{b}| = \sqrt{10}+\sqrt{5}\approx 5.4$ です。**ベクトルの和の大きさは、大きさの和ではありません。** 向きがずれている分だけ、和のほうが小さくなります（2 つが同じ向きのときだけ等しくなります）。図で確かめましょう。

```python
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

# 左：足し算（つなぐ ＋ 平行四辺形）
ax = axes[0]
draw_arrow(ax, a, color="C0", width=0.012)
draw_arrow(ax, b, origin=a, color="C1", width=0.012)            # a の先に b をつなぐ
draw_arrow(ax, a + b, color="C3", width=0.015)                  # 和
draw_arrow(ax, b, color="C1", width=0.006, alpha=0.4)           # 平行四辺形の残りの辺
ax.plot([b[0], a[0] + b[0]], [b[1], a[1] + b[1]], color="C0", alpha=0.4, linestyle="--")
ax.text(1.4, 0.1, r"$\vec{a}$", color="C0", fontsize=14)
ax.text(3.7, 1.9, r"$\vec{b}$", color="C1", fontsize=14)
ax.text(1.6, 1.8, r"$\vec{a}+\vec{b}$", color="C3", fontsize=14)
ax.set_title("足し算")

# 右：引き算（b の先から a の先へ）
ax = axes[1]
draw_arrow(ax, a, color="C0", width=0.012)
draw_arrow(ax, b, color="C1", width=0.012)
draw_arrow(ax, a - b, origin=b, color="C3", width=0.015)
ax.text(1.5, 0.1, r"$\vec{a}$", color="C0", fontsize=14)
ax.text(0.25, 1.1, r"$\vec{b}$", color="C1", fontsize=14)
ax.text(2.4, 1.7, r"$\vec{a}-\vec{b}$", color="C3", fontsize=14)
ax.set_title("引き算")

for ax in axes:
    ax.set_xlim(-0.5, 5)
    ax.set_ylim(-0.5, 3.5)
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
plt.show()
```

注意が 2 つあります。

- Python のリストの `+` は、ベクトルの足し算ではなく、リストをつなげる操作です。`[3, 1] + [1, 2]` は `[3, 1, 1, 2]` になります。ベクトルとして計算するときは、必ず `np.array` にします
- 成分の数が違うベクトルは足せません（2次元の矢印と3次元の矢印は、別の世界のものです）

```python tags=["raises-exception"]
# 成分の数が違うベクトルの足し算は、エラーになる
np.array([1.0, 2.0]) + np.array([1.0, 2.0, 3.0])
```

また、第2回「物理の量と単位、次元で式を確かめる」で見たとおり、足し算ができるのは同じ次元の量どうしだけです。力のベクトルに速度のベクトルを足すことには、意味がありません（コンピュータは、成分の数さえ合っていれば、計算してしまいます）。

### やってみよう

- `a` と `b` を、$\vec{b}=(-3,\,-1)$ のように $\vec{a}$ と逆向きのものに変えて、$|\vec{a}+\vec{b}|$ と $|\vec{a}|+|\vec{b}|$ を比べましょう。$\vec{b}=2\vec{a}$ のように同じ向きにすると、どうなりますか
- $\vec{a}+\vec{b}=\vec{b}+\vec{a}$ を、成分の計算で確かめましょう（`a + b` と `b + a` を表示）

## 変位の足し算：歩いた道のり

ベクトルの足し算が、いちばん素直に働くのは **変位** です。ある地点から、次のように歩きます。

1. 東へ $400\ \mathrm{m}$
2. 北へ $300\ \mathrm{m}$
3. 南西（東から反時計回りに $225$ 度の向き）へ $150\ \mathrm{m}$

地図の上で、東を $x$ 軸、北を $y$ 軸にとります。それぞれの変位ベクトルを足したものが、スタートから今いる地点への変位です。

```python
def from_length_angle(length, angle_deg):
    """大きさと向き（x 軸から反時計回りの角度 [度]）から成分を作る"""
    angle = np.radians(angle_deg)
    return length * np.array([np.cos(angle), np.sin(angle)])

d1 = from_length_angle(400, 0)       # 東へ 400 m
d2 = from_length_angle(300, 90)      # 北へ 300 m
d3 = from_length_angle(150, 225)     # 南西へ 150 m
total = d1 + d2 + d3                 # 変位の合計

path_length = 400 + 300 + 150        # 道のり（歩いた長さの合計）
print("d3 =", np.round(d3, 1), "m")
print("合計の変位 =", np.round(total, 1), "m")
print(f"変位の大きさ = {np.linalg.norm(total):.1f} m")
print(f"向き = {np.degrees(np.arctan2(total[1], total[0])):.1f} 度（東から反時計回り）")
print(f"道のり = {path_length} m")

fig, ax = plt.subplots()
position = np.zeros(2)
for d, name in [(d1, "1"), (d2, "2"), (d3, "3")]:
    draw_arrow(ax, d, origin=position, color="C0", width=0.008)
    midpoint = position + d / 2
    ax.text(midpoint[0] + 10, midpoint[1] - 25, name, color="C0", fontsize=12)
    position = position + d
draw_arrow(ax, total, color="C3", width=0.012)               # 合計の変位
ax.plot(0, 0, "ko")
ax.set_xlim(-50, 450)
ax.set_ylim(-50, 350)
ax.set_aspect("equal")
ax.set_xlabel("東向きの位置 [m]")
ax.set_ylabel("北向きの位置 [m]")
ax.set_title("歩いた順につなぐ（青）と、合計の変位（赤）")
plt.show()
```

3 回目の歩き（南西へ $150\ \mathrm{m}$）の成分は、東に約 $-106\ \mathrm{m}$、北に約 $-106\ \mathrm{m}$（つまり西と南へ、それぞれ約 $106\ \mathrm{m}$）です。全部足すと、東へ約 $294\ \mathrm{m}$、北へ約 $194\ \mathrm{m}$ で、変位の大きさは約 $352\ \mathrm{m}$、向きは東から $33$ 度ほど北寄りです。歩いた道のりは $850\ \mathrm{m}$ なので、道のりの半分にも届きません。スタートからの「まっすぐの距離」は、変位の大きさです。GPS が出す「ここからの直線距離」はこちらにあたります。

## 実例：2本のひもで吊るした物（力のつりあい）

質量 $2.0\ \mathrm{kg}$ の物を、2 本のひもで天井から吊るします。左のひもは水平から $30$ 度、右のひもは水平から $60$ 度の向きに、ななめ上へ張っています。それぞれのひもの張力（ひもが引く力）は、いくらでしょうか。

物は止まったままです。第3回「微分の復習：変わる速さを表す」の言葉でいえば、速度が変わらない（加速度が 0 の）状態です。物の速度が変わらないとき、**物にはたらく力のベクトルの和は $\vec{0}$** になっています。これを **力のつりあい** といいます。止まっている物だけでなく、まっすぐ一定の速さで動いている物でも、力はつりあっています。なぜそうなるのか（ニュートンの運動の法則）は、教材2「力学」第1部の第4回「運動の3つの法則（力と加速度）」で扱います。ここでは「速度が変わらない（止まったままの）物では、力の和は $\vec{0}$」を使います。

はたらく力は 3 つです。

- 重力：下向き、大きさ $W=mg$（$g\approx 9.8\ \mathrm{m/s^2}$）。$\vec{W}=(0,\,-W)$
- 左のひもの張力 $\vec{T}_1$：左上へ、大きさ $T_1$、水平から $\alpha_1=30$ 度。$\vec{T}_1 = T_1(-\cos\alpha_1,\ \sin\alpha_1)$
- 右のひもの張力 $\vec{T}_2$：右上へ、大きさ $T_2$、水平から $\alpha_2=60$ 度。$\vec{T}_2 = T_2(\cos\alpha_2,\ \sin\alpha_2)$

力の和が $\vec{0}$ という式を、成分ごとに書きます。

$$
x:\ -T_1\cos\alpha_1 + T_2\cos\alpha_2 = 0,\qquad
y:\ T_1\sin\alpha_1 + T_2\sin\alpha_2 - W = 0
$$

ベクトルの式 1 つが、成分の式 2 つになるのです。未知数は $T_1,\,T_2$ の 2 つなので、解けます。$x$ の式から $T_2 = T_1\dfrac{\cos\alpha_1}{\cos\alpha_2}$ で、これを $y$ の式に入れると（$\dfrac{\sin\alpha_2}{\cos\alpha_2}=\tan\alpha_2$）

$$
T_1\left(\sin\alpha_1 + \cos\alpha_1\tan\alpha_2\right)=W
$$

です。両辺に $\cos\alpha_2$ を掛けると $T_1\left(\sin\alpha_1\cos\alpha_2+\cos\alpha_1\sin\alpha_2\right)=W\cos\alpha_2$ で、かっこの中は加法定理から $\sin(\alpha_1+\alpha_2)$ です。これで $T_1$ が出て、$T_2 = T_1\dfrac{\cos\alpha_1}{\cos\alpha_2}$ に入れると $T_2$ も出ます。

$$
T_1 = \frac{W\cos\alpha_2}{\sin(\alpha_1+\alpha_2)},\qquad
T_2 = \frac{W\cos\alpha_1}{\sin(\alpha_1+\alpha_2)}
$$

$\alpha_1=30$ 度、$\alpha_2=60$ 度なら $\sin 90^\circ=1$ なので、$T_1=W\cos60^\circ=W/2$、$T_2=W\cos30^\circ\approx0.87\,W$ です。次元は、どちらも「力 × 無次元」でそろっています。計算して、力の和が本当に $\vec{0}$ になるか、矢印で確かめましょう。

```python
mass = 2.0                                   # 物の質量 [kg]
W = mass * constants.g                       # 重さ [N]（scipy の標準重力加速度 9.80665 m/s^2）
alpha1 = np.radians(30.0)                    # 左のひもの角度（水平から）
alpha2 = np.radians(60.0)                    # 右のひもの角度

T1 = W * np.cos(alpha2) / np.sin(alpha1 + alpha2)
T2 = W * np.cos(alpha1) / np.sin(alpha1 + alpha2)

T1_vec = T1 * np.array([-np.cos(alpha1), np.sin(alpha1)])
T2_vec = T2 * np.array([np.cos(alpha2), np.sin(alpha2)])
W_vec = np.array([0.0, -W])

print(f"重さ W = {W:.2f} N")
print(f"左のひもの張力 T1 = {T1:.2f} N,  右のひもの張力 T2 = {T2:.2f} N")
print("力の和 =", T1_vec + T2_vec + W_vec, "N")

fig, ax = plt.subplots()
draw_arrow(ax, T1_vec, color="C0", width=0.012)
draw_arrow(ax, T2_vec, color="C1", width=0.012)
draw_arrow(ax, W_vec, color="C2", width=0.012)
ax.text(-5.5, 6.0, r"$\vec{T}_1$", color="C0", fontsize=14)
ax.text(6.5, 6.0, r"$\vec{T}_2$", color="C1", fontsize=14)
ax.text(0.6, -12.0, r"$\vec{W}$", color="C2", fontsize=14)
ax.plot(0, 0, "ko")
ax.set_xlim(-12, 12)
ax.set_ylim(-22, 18)
ax.set_aspect("equal")
ax.set_xlabel("x（力の成分） [N]")
ax.set_ylabel("y（力の成分） [N]")
ax.set_title("物にはたらく 3 つの力（矢印の長さが力の大きさ）")
plt.show()
```

張力は $T_1\approx 9.8\ \mathrm{N}$、$T_2\approx 17.0\ \mathrm{N}$ です（重さ $W\approx19.6\ \mathrm{N}$）。力の和は $(0,\,0)$ です（計算の丸め誤差で、$10^{-15}$ ほどのずれが出ることもあります）。急な角度で張った右のひものほうが、大きな力を受け持っています。成分で見ると、水平成分は左右で打ち消し合い、鉛直成分の合計がちょうど重さを支えています。

注目してほしいのは、ひもを**水平に近づける**ほど張力が大きくなることです。左右対称（$\alpha_1=\alpha_2=\alpha$）なら、上の式から $T=\dfrac{W}{2\sin\alpha}$ です。洗濯物を干すとき、ロープをぴんと張るほどロープに強い力がかかる理由です。

```python
for deg in [60, 30, 10, 5, 1]:
    alpha = np.radians(deg)
    T = W / (2 * np.sin(alpha))
    print(f"ひもの角度 {deg:2d} 度: 張力 {T:7.1f} N（重さの {T / W:5.1f} 倍）")
```

### やってみよう

- `mass` を $5.0\ \mathrm{kg}$ に変えると、張力はどう変わりますか。$T_1$、$T_2$ は質量に比例していますか
- `alpha1` と `alpha2` を両方 $45$ 度にして、$T_1$ と $T_2$ が等しくなることを確かめましょう。$\alpha_1=\alpha_2=0.5$ 度にすると、張力は重さの何倍になりますか

## 実例：川を渡る船（速度の足し算）

川幅 $60\ \mathrm{m}$ の川を、船で渡ります。川は、$x$ 方向（下流）に $1.0\ \mathrm{m/s}$ で流れています。船は、静かな水の上なら $2.0\ \mathrm{m/s}$ で進めます。地面（岸）から見た船の速度は、

$$
\vec{v}_{\text{岸から見た船}} = \vec{v}_{\text{水に対する船}} + \vec{v}_{\text{川の流れ}}
$$

です。船は「水の上を進む速度」で動きながら、水ごと流されているので、2 つの速度ベクトルを足します。川の流れる向きを $x$ 軸、岸に垂直な向き（対岸へ向かう向き）を $y$ 軸とします。

まず、船首を対岸にまっすぐ（$y$ 方向に）向けて漕ぐと、どうなるでしょうか。

```python
v_boat = 2.0                          # 水に対する船の速さ [m/s]
v_flow = np.array([1.0, 0.0])         # 川の流れの速度 [m/s]（下流向きが x）
width = 60.0                          # 川幅 [m]

# (a) 船首を対岸にまっすぐ向ける
v_water_a = np.array([0.0, v_boat])
v_ground_a = v_water_a + v_flow
t_a = width / v_ground_a[1]           # 対岸に着くまでの時間：y 方向の速さで決まる
drift_a = v_ground_a[0] * t_a         # その間に流される距離
print(f"(a) 岸から見た速度 = {v_ground_a} m/s,  速さ = {np.linalg.norm(v_ground_a):.2f} m/s")
print(f"    渡る時間 = {t_a:.1f} s,  下流へ流される距離 = {drift_a:.1f} m")

# (b) 真横に渡る：流れを打ち消すように、船首を上流側へ向ける
phi = np.arcsin(v_flow[0] / v_boat)   # 上流側へ傾ける角度（y 軸から）
v_water_b = v_boat * np.array([-np.sin(phi), np.cos(phi)])
v_ground_b = v_water_b + v_flow
t_b = width / v_ground_b[1]
print(f"(b) 船首を上流側へ {np.degrees(phi):.1f} 度傾ける")
print(f"    岸から見た速度 = {np.round(v_ground_b, 3)} m/s")
print(f"    渡る時間 = {t_b:.1f} s,  下流へ流される距離 = {v_ground_b[0] * t_b:.1f} m")
```

(a) では、岸から見た速度は $(1.0,\ 2.0)\ \mathrm{m/s}$、速さは約 $2.24\ \mathrm{m/s}$ で、対岸までは $30\ \mathrm{s}$ かかり、その間に $30\ \mathrm{m}$ 下流へ流されます。

(b) では、真横（$y$ 方向だけ）に進みたいので、船の速度の $x$ 成分が、川の流れ $1.0\ \mathrm{m/s}$ をちょうど打ち消さなければなりません。船首を $y$ 軸から上流側へ $\varphi$ 傾けると、$x$ 成分は $-2.0\sin\varphi$ です。これが $-1.0$ になるのは $\sin\varphi=\tfrac12$、つまり $\varphi=30$ 度のときです。そのとき $y$ 成分は $2.0\cos30^\circ\approx1.73\ \mathrm{m/s}$ なので、渡る時間は約 $34.6\ \mathrm{s}$ とのびます。まっすぐ向けて漕いだほうが速く着きますが、流されます。矢印で見てみましょう。

```python
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
for ax, v_water, v_ground, title in [
        (axes[0], v_water_a, v_ground_a, "(a) 船首をまっすぐ向ける"),
        (axes[1], v_water_b, v_ground_b, "(b) 船首を上流側へ傾ける")]:
    draw_arrow(ax, v_water, color="C0", width=0.012)                        # 水に対する船
    draw_arrow(ax, v_flow, origin=v_water, color="C1", width=0.012)         # つなぐ：川の流れ
    draw_arrow(ax, v_ground, color="C3", width=0.015)                       # 岸から見た船（和）
    ax.set_title(title)
    ax.set_xlim(-1.5, 1.8)
    ax.set_ylim(-0.3, 2.4)
    ax.set_aspect("equal")
    ax.set_xlabel("川の流れの向き [m/s]")
    ax.set_ylabel("対岸へ向かう向き [m/s]")
axes[0].text(-0.45, 0.9, "船", color="C0", fontsize=12)
axes[0].text(0.2, 2.1, "流れ", color="C1", fontsize=12)
axes[0].text(0.7, 0.8, "岸から見た船", color="C3", fontsize=12)
plt.show()
```

青が水に対する船の速度、橙が川の流れ、赤がその和（岸から見た船の速度）です。足し算の「つなぐ」図が、そのまま船の動きの説明になっています。(b) の赤い矢印は、まっすぐ上（対岸の向き）を向いています。

(b) のように船首を傾けるには、$\sin\varphi=v_{\text{流れ}}/v_{\text{船}}$ が必要です。もし川の流れが船より速く、$v_{\text{流れ}}>v_{\text{船}}$ なら、$\sin\varphi>1$ となり、真横に渡る向きはありません。

### やってみよう

- `v_flow` を $(1.5,\ 0)$ や $(2.0,\ 0)$ に変えると、(b) の向きはどうなりますか。$v_{\text{流れ}}=v_{\text{船}}$ のとき、真横に渡れますか（渡る時間が、けた外れに大きな数で出ます。そのとき、対岸へ向かう速さはいくつになっているでしょうか）
- (a) と (b) で、渡るのにかかる時間はどちらが短いですか。それは $y$ 方向の速さのどちらが大きいことに対応しますか

## 実例：斜面の上の物にはたらく重力を分ける

ベクトルは足すだけでなく、**分ける**（分解する）ときにも使います。傾き $\theta$ の斜面の上に、質量 $m$ の物が置かれています。重力は真下に $mg$ ですが、斜面の上の物にとっては、「斜面に沿って下へ引く向き」と「斜面に垂直に押しつける向き」に分けて考えると便利です。斜面に沿って動くか、斜面にめり込まないか、をそれぞれの向きで別々に調べられるからです。

斜面に沿った向きを $x'$、斜面に垂直な向きを $y'$ とします。重力ベクトルを、この 2 つの向きの成分に分けます。

まず角度を見ます。斜面は、水平な床を $\theta$ だけ傾けたものです。床に垂直な向き（真上・真下の向き）も、床と一緒に $\theta$ だけ傾けると、斜面に垂直な向きになります。だから、重力の向き（真下）と「斜面に垂直な向き」の間の角度は、斜面の傾きと同じ $\theta$ です（下の図で確かめてください）。

そこで、重力の矢印（長さ $mg$）を斜辺とし、斜面に垂直な向きと斜面に沿った向きを 2 辺とする直角三角形を考えます。角 $\theta$ をはさむ辺が「斜面に垂直な成分」、向かい合う辺が「斜面に沿った成分」なので、

$$
F_{\text{斜面に沿って下向き}} = mg\sin\theta,\qquad
F_{\text{斜面に垂直（斜面に向かう向き）}} = mg\cos\theta
$$

です。確かめましょう。斜面を上る向きの単位ベクトル `e_up` は、$x$ 軸の向き $(1,\,0)$ を $\theta$ だけ回した $(\cos\theta,\,\sin\theta)$、斜面から離れる向きの単位ベクトル `e_normal` は、$y$ 軸の向き $(0,\,1)$ を $\theta$ だけ回した $(-\sin\theta,\,\cos\theta)$ です。「成分の大きさ × その向きの単位ベクトル」で 2 つの成分のベクトルを作って描き、**足すともとの重力に戻る**ことを数で見ます。

```python
mass = 5.0                              # 物の質量 [kg]
theta = np.radians(30.0)                # 斜面の傾き
weight = mass * constants.g             # 重さ mg [N]
gravity = np.array([0.0, -weight])      # 重力ベクトル（真下向き）

e_up = np.array([np.cos(theta), np.sin(theta)])       # 斜面を上る向きの単位ベクトル
e_normal = np.array([-np.sin(theta), np.cos(theta)])  # 斜面に垂直で、斜面から離れる向きの単位ベクトル

F_along = -weight * np.sin(theta) * e_up              # 斜面に沿って下る向きの力（mg sinθ）
F_normal = -weight * np.cos(theta) * e_normal         # 斜面に押しつける向きの力（mg cosθ）

print(f"重さ mg = {weight:.2f} N")
print(f"斜面に沿う成分の大きさ mg sinθ = {np.linalg.norm(F_along):.2f} N")
print(f"斜面に垂直な成分の大きさ mg cosθ = {np.linalg.norm(F_normal):.2f} N")
print("2 つを足す =", np.round(F_along + F_normal, 10), " もとの重力 =", gravity)

# 図
fig, ax = plt.subplots(figsize=(7, 5))
slope_length = 6.0
ax.plot([0, slope_length * np.cos(theta)], [0, slope_length * np.sin(theta)], "k", linewidth=3)   # 斜面
ax.plot([0, slope_length * np.cos(theta)], [0, 0], "k", linewidth=1)
scale = 0.05                                          # 力 [N] を図の長さに直す倍率
start = 3.0 * e_up + 0.3 * e_normal                   # 物の位置（斜面の上）
draw_arrow(ax, scale * gravity, origin=start, color="C3", width=0.01)
draw_arrow(ax, scale * F_along, origin=start, color="C0", width=0.01)
draw_arrow(ax, scale * F_normal, origin=start, color="C1", width=0.01)
# 2 つの成分を 2 辺とする長方形の残りの辺（対角線が重力）
p_along = start + scale * F_along
p_normal = start + scale * F_normal
p_gravity = start + scale * gravity
ax.plot([p_along[0], p_gravity[0]], [p_along[1], p_gravity[1]], "k--", linewidth=0.8)
ax.plot([p_normal[0], p_gravity[0]], [p_normal[1], p_gravity[1]], "k--", linewidth=0.8)
ax.plot(start[0], start[1], "ko")
ax.text(start[0] + 0.1, start[1] - 1.6, r"$m\vec{g}$", color="C3", fontsize=14)
ax.text(0.0, 2.0, r"$mg\sin\theta$（斜面に沿って）", color="C0", fontsize=11)
ax.text(p_normal[0] + 0.15, p_normal[1] - 0.25, r"$mg\cos\theta$（斜面に垂直）", color="C1", fontsize=11)
ax.set_xlim(-0.5, 7.0)
ax.set_ylim(-1.2, 3.5)
ax.set_aspect("equal")
ax.set_xlabel("x [m]（力の矢印は 1 N を 0.05 m で描いた）")
ax.set_ylabel("y [m]")
ax.set_title(f"斜面（傾き {np.degrees(theta):.0f} 度）の上の物の重力を分ける")
plt.show()
```

$\theta=30$ 度のとき、$mg\sin\theta=mg/2\approx24.5\ \mathrm{N}$、$mg\cos\theta\approx 42.5\ \mathrm{N}$ です。分けた 2 つのベクトルを足すと、もとの重力 $(0,\,-49.0)\ \mathrm{N}$ に戻ります。図の点線は、2 つの成分を 2 辺とする長方形の残りの辺で、その対角線が重力です（足し算の平行四辺形と同じ図です）。傾きが $0$ 度なら、斜面に沿う成分は $0$（斜面に沿って動かそうとする働きは無い）、$90$ 度なら重力がそのまま斜面に沿う成分になる（垂直な成分は $0$。摩擦が無ければ、物は壁に沿って自由落下する）ので、両端の振る舞いも納得できます。

物理の注意をひとつ書いておきます。この「斜面に垂直な成分」$mg\cos\theta$ は、重力を分けたときの**成分**で、斜面が物を押し返す力（垂直抗力）とは別の量です。物は斜面にめり込みも浮きもしないので、ほかに力が無ければ、垂直抗力はこの成分とつりあって、大きさが等しくなります。でも、上から手で押しつければ垂直抗力は大きくなるように、垂直抗力は重力とは別の力です（力の種類と法則は、教材2「力学」第1部の第5回「いろいろな力（重力・垂直抗力・摩擦・ばねの力）」で扱います）。

### やってみよう

- `theta` を $10$ 度、$45$ 度、$60$ 度に変えて、斜面に沿う成分と垂直な成分の大きさがどう変わるか見ましょう。両方の大きさが同じになるのは何度のときですか
- 斜面に沿う成分の大きさが、重さの半分になるのは何度のときですか（$\sin\theta=\tfrac12$ から考えましょう）

## 例題

### 問1：成分の計算（値を変えるだけ）

$\vec{a}=(3,\ -2)$、$\vec{b}=(-1,\ 5)$ とします。(1) $\vec{a}+\vec{b}$、$\vec{a}-\vec{b}$、$2\vec{a}-\vec{b}$ を求めましょう。(2) $\vec{a}+\vec{b}$ の大きさと向き（$x$ 軸から反時計回りの角度）を求めましょう。(3) `quiver` で $\vec{a}$、$\vec{b}$、$\vec{a}+\vec{b}$ を、それぞれ原点から描きましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。ベクトルの向きを角度で求めるとき、np.arctan2 の引数の順番はどうなっていますか」

### 問2：船の向きを決める（コードを少し変える）

川幅 $100\ \mathrm{m}$、川の流れは下流向きに $1.5\ \mathrm{m/s}$、船は静かな水の上で $2.5\ \mathrm{m/s}$ で進めます。(1) 真横に渡るには、船首を上流側へ、岸に垂直な向きから何度傾ければよいですか。(2) そのときの渡る時間は何秒ですか。(3) 船首を岸に垂直に向けたまま渡ると、何 m 下流に流されますか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。船の速度の x 成分が川の流れを打ち消す条件を、船首の角度 φ の式でどう書けばよいですか」

### 問3：3次元の力のつりあい（自分で考える）

ある物に、3 つの力 $\vec{F}_1=(2,\ -1,\ 2)\ \mathrm{N}$、$\vec{F}_2=(1,\ 2,\ -2)\ \mathrm{N}$、$\vec{F}_3$ がはたらいて、物は止まっています。(1) $\vec{F}_3$ を成分で求めましょう。(2) $\vec{F}_1$、$\vec{F}_2$、$\vec{F}_3$ の大きさをそれぞれ求めましょう。(3) $\vec{F}_1$ と同じ向きの単位ベクトルを求め、その大きさが 1 になることを確かめましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。物が止まっているとき、3 つの力のベクトルの和はどうなりますか。成分ごとに式を立てるとどうなりますか」

### 問4：家に帰る道（自分で考える）

家を出て、東へ $600\ \mathrm{m}$、そのあと北東（東から反時計回りに $45$ 度）へ $300\ \mathrm{m}$、さらに北へ $200\ \mathrm{m}$ 歩きました。(1) 今いる場所の、家からの変位を成分で求めましょう。(2) 家へまっすぐ戻るには、どちらの向き（東から反時計回りの角度）に何 m 歩けばよいですか。(3) 行きの道のりの合計と、(2) の直線距離を比べましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。家に戻る変位ベクトルは、今いる場所の変位ベクトルとどういう関係にありますか。向きを出すとき、arctan2 を使うと何がうれしいですか」

## この回のポイント

- スカラーは大きさだけ（速さ、道のり、質量など）、ベクトルは大きさと向きがある（速度、変位、力など）。ベクトルは矢印か成分で表し、$|\vec{a}|=\sqrt{a_x^2+a_y^2}$、向きは `np.arctan2(y, x)`、大きさ $A$ と向き $\theta$ からは成分 $(A\cos\theta,\ A\sin\theta)$ が出る
- 足し算は矢印をつなぐ（成分ごとに足す）、引き算は成分ごとに引く、実数倍は成分ごとに掛ける。和の大きさは、大きさの和とは違う。NumPy の配列なら、これらが `+`、`-`、`*` でそのまま書ける
- 物理では、「力の和が $\vec{0}$」「速度や変位を足す」「1 つのベクトルを 2 つの向きに分ける」のように使う。ベクトルの式は、成分ごとの式に分けて解く

内積と外積（ベクトルどうしの掛け算）は、次の第8回「内積と外積」で扱います。「力と動いた向きで決まる仕事」や「回す働き（トルク）」に使います。

## 解答

### 問1の解答

```python
a = np.array([3.0, -2.0])
b = np.array([-1.0, 5.0])

print("a + b  =", a + b)
print("a - b  =", a - b)
print("2a - b =", 2 * a - b)

s = a + b
print(f"|a + b| = {np.linalg.norm(s):.3f},  向き = {np.degrees(np.arctan2(s[1], s[0])):.1f} 度")

fig, ax = plt.subplots()
draw_arrow(ax, a, color="C0", width=0.012)
draw_arrow(ax, b, color="C1", width=0.012)
draw_arrow(ax, s, color="C3", width=0.012)
ax.text(a[0] + 0.1, a[1], r"$\vec{a}$", color="C0", fontsize=14)
ax.text(b[0] - 0.7, b[1] - 0.6, r"$\vec{b}$", color="C1", fontsize=14)
ax.text(s[0] + 0.1, s[1], r"$\vec{a}+\vec{b}$", color="C3", fontsize=14)
ax.set_xlim(-2, 4.5)
ax.set_ylim(-3, 5.5)
ax.set_aspect("equal")
ax.set_xlabel("x")
ax.set_ylabel("y")
plt.show()
```

(1) $\vec{a}+\vec{b}=(2,\,3)$、$\vec{a}-\vec{b}=(4,\,-7)$、$2\vec{a}-\vec{b}=(7,\,-9)$ です。(2) $|\vec{a}+\vec{b}|=\sqrt{13}\approx3.606$、向きは約 $56.3$ 度です。$\vec{a}$ と $\vec{b}$ の大きさはそれぞれ約 $3.61$ と $5.10$ で、足した大きさ（$8.71$）より和のほうがずっと小さくなっています。

### 問2の解答

```python
v_boat = 2.5
v_flow_x = 1.5
width = 100.0

phi = np.arcsin(v_flow_x / v_boat)               # (1) 上流側へ傾ける角度
v_cross = v_boat * np.cos(phi)                   # 対岸に向かう速さ
print(f"(1) 角度 = {np.degrees(phi):.2f} 度")
print(f"(2) 渡る時間 = {width / v_cross:.1f} s")
print(f"(3) 流される距離 = {v_flow_x * (width / v_boat):.1f} m")
```

(1) $\sin\varphi=1.5/2.5=0.6$ から、$\varphi\approx36.87$ 度です。(2) 対岸へ向かう速さは $2.5\cos\varphi=2.0\ \mathrm{m/s}$ なので、$100/2.0=50\ \mathrm{s}$ です。(3) 船首を岸に垂直に向けたときは、対岸へ向かう速さが $2.5\ \mathrm{m/s}$ なので $40\ \mathrm{s}$ で渡り、その間に $1.5\times40=60\ \mathrm{m}$ 下流に流されます。

### 問3の解答

```python
F1 = np.array([2.0, -1.0, 2.0])
F2 = np.array([1.0, 2.0, -2.0])

F3 = -F1 - F2                        # (1) 力の和が 0 になるように（-(F1 + F2) と同じ）
print("F3 =", F3, "N")
print("(2) 大きさ:", np.linalg.norm(F1), np.linalg.norm(F2), np.linalg.norm(F3))
F1_hat = F1 / np.linalg.norm(F1)
print("(3) 単位ベクトル:", F1_hat, " 大きさ:", np.linalg.norm(F1_hat))
print("確かめ: 力の和 =", F1 + F2 + F3)
```

(1) 力の和が $\vec{0}$ なので $\vec{F}_3=-(\vec{F}_1+\vec{F}_2)=(-3,\,-1,\,0)\ \mathrm{N}$ です。(2) $|\vec{F}_1|=3\ \mathrm{N}$、$|\vec{F}_2|=3\ \mathrm{N}$、$|\vec{F}_3|=\sqrt{10}\approx3.16\ \mathrm{N}$ です。(3) $\hat{F}_1=(2/3,\,-1/3,\,2/3)$ で、大きさは 1 です。

### 問4の解答

```python
d1 = np.array([600.0, 0.0])                              # 東へ 600 m
d2 = 300 * np.array([np.cos(np.radians(45)), np.sin(np.radians(45))])   # 北東へ 300 m
d3 = np.array([0.0, 200.0])                              # 北へ 200 m

total = d1 + d2 + d3                                     # (1) 家からの変位
back = -total                                            # (2) 戻る変位
print("(1) 変位 =", np.round(total, 1), "m")
print(f"(2) 戻る向き = {np.degrees(np.arctan2(back[1], back[0])):.1f} 度,  距離 = {np.linalg.norm(back):.1f} m")
print(f"(3) 行きの道のり = {600 + 300 + 200} m,  直線距離 = {np.linalg.norm(total):.1f} m")
```

(1) 北東への $300\ \mathrm{m}$ は、東へも北へも約 $212.1\ \mathrm{m}$ なので、変位は $(812.1,\ 412.1)\ \mathrm{m}$ です。(2) 家に戻る変位は $-(812.1,\,412.1)$ で、大きさは約 $910.7\ \mathrm{m}$ です。向きは、東から反時計回りに約 $206.9$ 度（西から南へ約 $27$ 度）です。`arctan2` は $-180$ 度から $180$ 度の範囲で答えるので $-153.1$ 度と出ますが、$-153.1+360=206.9$ で同じ向きです。`arctan2` が、第3象限（$x$、$y$ ともに負）の向きを正しく返しています。(3) 道のりは $1100\ \mathrm{m}$ で、まっすぐ戻れば約 $911\ \mathrm{m}$ です。

次の回：第8回「内積と外積」
