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

# 教材1「物理のための数学」第1部 第8回　内積と外積

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/1_math/part1/08_dot_and_cross.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

**この回でできるようになること**

- 内積を、2 つの定義（大きさと角度で書く式、成分の積の和）で計算し、それが同じ値になる理由を説明できる。内積から 2 つのベクトルのなす角を求め、「直交 ⇔ 内積が 0」と、ある向きへの成分（射影）を内積で出せる
- 仕事 $W=\vec{F}\cdot\vec{d}$ を、力と移動の向きがずれている場面で計算できる
- 外積の成分の式、大きさ（平行四辺形の面積）、向き（右手の決まり）を使って、力のモーメント（トルク）などを求められる。NumPy の `np.dot`・`@`・`np.cross` で計算し、3 次元の矢印を描ける

**先に済ませておく回**：第7回「ベクトル：向きと大きさのある量」

```python
!pip install matplotlib-fontja
```

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib_fontja
from scipy import constants
```

## 力と動く向きがずれているとき：内積

荷物を載せた台車を、ひもで引いて運ぶとします。ひもは水平から斜め上に引き上げる向きで、台車は水平な床の上を進みます。力の大きさが同じでも、ひもをまっすぐ進む向きに引くのと、真上に近い向きに引くのとでは、台車を動かす効果がまるで違います。真上に引くだけなら、台車は前へ進みません。

物理では、力が物を動かす効果を **仕事** という量で表します（教材2「力学」第1部の第9回「仕事と運動エネルギー（数学：内積と、積分で仕事を足し合わせる）」で詳しく扱います）。力が一定で、物が直線上を動くとき、動かす向きに働いた力の成分に、動いた距離を掛けます。力の大きさを $F$、動いた距離を $d$、力と動いた向きのなす角を $\theta$ とすると

$$
W = F\cos\theta \times d = Fd\cos\theta
$$

です。単位は、力 N に距離 m を掛けたものなので N·m で、これを J（ジュール）と呼びます。$\theta=0$ 度（動く向きに引く）なら $W=Fd$、$\theta=90$ 度（動く向きと垂直）なら $W=0$、$\theta$ が 90 度を超える（ブレーキのように動きに逆らう）と $W<0$ です。

この「2 つのベクトルの大きさと、なす角の余弦を掛ける」計算は、物理に何度も出てきます。名前を付けましょう。2 つのベクトル $\vec{a}$、$\vec{b}$ のなす角を $\theta$（$0$ 度から $180$ 度）とするとき、

$$
\vec{a}\cdot\vec{b} = |\vec{a}|\,|\vec{b}|\cos\theta
$$

を、$\vec{a}$ と $\vec{b}$ の **内積**（スカラー積）といいます。「ドット」と読むこともあります。答えは**ベクトルではなく、ただの数（スカラー）**です。仕事は、力と変位の内積 $W=\vec{F}\cdot\vec{d}$ と書けます。

## 成分でも計算できる：2 つの定義が同じになる理由

角度が分からなくても、成分が分かれば内積は計算できます。2 次元なら

$$
\vec{a}\cdot\vec{b} = a_xb_x + a_yb_y
$$

3 次元なら $a_xb_x + a_yb_y + a_zb_z$ です。「同じ向きの成分どうしを掛けて、全部足す」だけです。

なぜ、角度の式と成分の式が同じ値になるのでしょうか。三角形の**余弦定理**を使います。$\vec{a}$ と $\vec{b}$ を、同じ点から出る 2 辺とする三角形を考えると、残りの辺が $\vec{a}-\vec{b}$ です。2 辺の長さ $|\vec{a}|$、$|\vec{b}|$ とその間の角 $\theta$ から、向かい合う辺の長さは

$$
|\vec{a}-\vec{b}|^2 = |\vec{a}|^2 + |\vec{b}|^2 - 2|\vec{a}||\vec{b}|\cos\theta
$$

です（余弦定理。$\theta=90$ 度なら $\cos\theta=0$ で、三平方の定理になります）。一方、同じ $|\vec{a}-\vec{b}|^2$ を、成分で書いて展開します（2 次元で書きます）。

$$
|\vec{a}-\vec{b}|^2 = (a_x-b_x)^2 + (a_y-b_y)^2
= \underbrace{(a_x^2+a_y^2)}_{|\vec{a}|^2} + \underbrace{(b_x^2+b_y^2)}_{|\vec{b}|^2} - 2\,(a_xb_x + a_yb_y)
$$

2 つの式の右辺を比べると、$|\vec{a}|^2$ と $|\vec{b}|^2$ が両方にあるので、残りが等しくなります。

$$
|\vec{a}||\vec{b}|\cos\theta = a_xb_x + a_yb_y
$$

つまり、2 つの定義は同じものです。3 次元でも同じです。3 次元の 2 つのベクトル $\vec{a}$、$\vec{b}$ も、同じ点から出せば 1 つの平面の中にあり、$\vec{a}$、$\vec{b}$、$\vec{a}-\vec{b}$ はその平面の中の三角形を作るので、余弦定理はそのまま使えます。成分で展開する側は、$(a_z-b_z)^2$ が 1 つ増えるだけで、残りが $a_xb_x+a_yb_y+a_zb_z$ になります。

コードで確かめます。NumPy では内積を `np.dot(a, b)` か、`@` 演算子で書けます。`a * b` は成分ごとの積（配列のまま）なので、足し合わせる `np.sum(a * b)` が内積と同じです。

```python
a = np.array([3.0, 1.0])
b = np.array([1.0, 2.0])

print("成分の積の和  :", a[0] * b[0] + a[1] * b[1])
print("np.dot(a, b)  :", np.dot(a, b))
print("a @ b         :", a @ b)
print("np.sum(a * b) :", np.sum(a * b))

# 角度の式（角度は x 軸からの向きの差で求める）
angle_a = np.arctan2(a[1], a[0])
angle_b = np.arctan2(b[1], b[0])
theta = abs(angle_a - angle_b)    # 向きの差が 180 度を超えないときだけ使える簡単な求め方（次の節で、いつでも使える求め方を作ります）
print(f"なす角 = {np.degrees(theta):.1f} 度")
print("|a||b|cosθ    :", np.linalg.norm(a) * np.linalg.norm(b) * np.cos(theta))
```

どの書き方でも $\vec{a}\cdot\vec{b}=5$ で、角度の式の値も同じになりました。なお、2 つのベクトルの大きさの単位が違えば、内積の単位は単位の積になります（力 N と変位 m なら N·m = J）。第2回「物理の量と単位、次元で式を確かめる」の習慣どおり、単位の確認を忘れないようにしましょう。

内積の計算の決まりを、いくつか挙げておきます。どれも成分で計算すれば確かめられます。

- $\vec{a}\cdot\vec{b}=\vec{b}\cdot\vec{a}$（順番を変えても同じ）
- $\vec{a}\cdot(\vec{b}+\vec{c})=\vec{a}\cdot\vec{b}+\vec{a}\cdot\vec{c}$（足し算を分けられる）
- $\vec{a}\cdot\vec{a}=|\vec{a}|^2$（自分自身との内積は、大きさの 2 乗。$\theta=0$ 度で $\cos\theta=1$）

### やってみよう

- `a` と `b` を $(2,\ 5)$ と $(-1,\ 3)$ など、いろいろ変えて、`np.dot` と角度の式の値が一致することを確かめましょう
- `np.dot(a, a)` と `np.linalg.norm(a)**2` を比べましょう

## 角度を出す、直交かどうかを調べる

内積の角度の式を逆に使うと、**2 つのベクトルのなす角**が、成分だけから求められます。

$$
\cos\theta = \frac{\vec{a}\cdot\vec{b}}{|\vec{a}||\vec{b}|}
$$

先ほどの $\vec{a}=(3,\,1)$、$\vec{b}=(1,\,2)$ なら、$\vec{a}\cdot\vec{b}=5$、$|\vec{a}||\vec{b}|=\sqrt{10}\sqrt{5}=\sqrt{50}$ なので、$\cos\theta=5/\sqrt{50}=1/\sqrt2$、つまり $\theta=45$ 度です。`np.arccos` で角度を出します。`arccos` の答えは 0 度から 180 度の範囲で、なす角はまさにこの範囲です。

```python
def angle_between(u, v):
    """2 つのベクトルのなす角 [度]（0〜180 度）"""
    cos_theta = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))
    cos_theta = np.clip(cos_theta, -1.0, 1.0)     # 計算の誤差で 1 を少し超えても arccos が使えるように
    return np.degrees(np.arccos(cos_theta))

print("(3,1) と (1,2):", round(angle_between(np.array([3.0, 1.0]), np.array([1.0, 2.0])), 1), "度")
print("(1,0) と (0,1):", angle_between(np.array([1.0, 0.0]), np.array([0.0, 1.0])), "度")
print("(1,1) と (-1,-1):", round(angle_between(np.array([1.0, 1.0]), np.array([-1.0, -1.0])), 1), "度")
print("3 次元 (1,2,2) と (2,0,0):", round(angle_between(np.array([1.0, 2.0, 2.0]), np.array([2.0, 0.0, 0.0])), 1), "度")
```

3 つ目は、反対向きなので 180 度（$\cos\theta=-1$）です。4 つ目の 3 次元の例は、内積が $2$、大きさが $3$ と $2$ なので $\cos\theta=1/3$ から、約 $70.5$ 度になります。

内積の符号は、角度の目安になります。$\cos\theta$ は、90 度より小さければ正、90 度より大きければ負だからです。

- 内積が正：なす角は 90 度より小さい（だいたい同じ向き）
- 内積が $0$：なす角はちょうど 90 度
- 内積が負：なす角は 90 度より大きい（だいたい反対向き）

特に、$\vec{a}$ も $\vec{b}$ も $\vec{0}$ でないとき、

$$
\vec{a}\perp\vec{b}\ （直交）\iff \vec{a}\cdot\vec{b}=0
$$

です（$\cos\theta=0$ となるのは $\theta=90$ 度のときだけだからです）。「垂直かどうか」が、成分の掛け算と足し算だけで分かります。たとえば $(2,\,3)\cdot(-3,\,2)=-6+6=0$ なので、この 2 つは垂直です。2 次元では、$(a_x,\,a_y)$ に垂直なベクトルとして $(-a_y,\,a_x)$ が作れます（$a_x(-a_y)+a_ya_x=0$）。第7回「ベクトル：向きと大きさのある量」の斜面の図で、斜面に沿う向き $(\cos\theta,\,\sin\theta)$ と垂直な向き $(-\sin\theta,\,\cos\theta)$ を使いましたが、これも内積を取ると $-\cos\theta\sin\theta+\sin\theta\cos\theta=0$ です。

```python
# 垂直かどうかの確認
p = np.array([2.0, 3.0])
q = np.array([-3.0, 2.0])
print("p・q =", np.dot(p, q), "  なす角 =", angle_between(p, q), "度")

# 第7回の斜面の 2 つの単位ベクトルも垂直
theta_slope = np.radians(30.0)
e_up = np.array([np.cos(theta_slope), np.sin(theta_slope)])
e_normal = np.array([-np.sin(theta_slope), np.cos(theta_slope)])
print("e_up・e_normal =", np.dot(e_up, e_normal))
```

2 つ目の内積は、誤差の範囲で $0$ になります（浮動小数点の計算なので、$10^{-17}$ くらいの小さな数が出ることがあります）。

### やってみよう

- $(1,\ 2,\ 3)$ と垂直になる 3 次元のベクトルを、自分で 1 つ見つけて、`np.dot` で確かめましょう（成分を 2 つ決めて、残りの 1 つを内積が 0 になるように選びます）
- `angle_between` で、$(1,\ 0)$ と $(\cos\varphi,\ \sin\varphi)$ のなす角が、$\varphi$ が 0 度から 180 度のとき $\varphi$ になることを確かめましょう

## 射影：ある向きの成分を取り出す

第7回「ベクトル：向きと大きさのある量」では、重力を「斜面に沿う向き」と「斜面に垂直な向き」に分けました。あのとき「角度から三角形を作って $mg\sin\theta$、$mg\cos\theta$ を出す」というやり方でしたが、内積を使うと、もっと機械的にできます。

長さ 1 の単位ベクトル $\hat{e}$ を決めると、$\vec{a}$ の「$\hat{e}$ の向きの成分」は

$$
a_{\hat{e}} = \vec{a}\cdot\hat{e} = |\vec{a}|\cos\theta
$$

です（$|\hat{e}|=1$ なので、内積の定義から $|\vec{a}||\hat{e}|\cos\theta=|\vec{a}|\cos\theta$ で、これは $\vec{a}$ から $\hat{e}$ の向きの直線へおろした垂線の足までの、符号付きの長さです）。これを **射影**（$\vec{a}$ を $\hat{e}$ の向きの直線に「影として落とす」こと）といいます。向きを表す $\hat{e}$ さえあれば、成分の掛け算と足し算で、その向きの成分が出ます。

ベクトルとして取り出したいときは、成分に単位ベクトルを掛けます：$(\vec{a}\cdot\hat{e})\,\hat{e}$。

第7回の斜面（質量 $5\ \mathrm{kg}$、傾き $30$ 度）で確かめましょう。重力 $m\vec{g}=(0,\,-mg)$ と、斜面を**下る**向きの単位ベクトル $-\hat{e}_{\text{up}}$ の内積を取ると、斜面に沿う成分が出るはずです。

```python
mass = 5.0
weight = mass * constants.g                 # 重さ mg [N]
gravity = np.array([0.0, -weight])          # 重力ベクトル [N]
theta = np.radians(30.0)

e_up = np.array([np.cos(theta), np.sin(theta)])        # 斜面を上る向き
e_normal = np.array([-np.sin(theta), np.cos(theta)])   # 斜面から離れる向き（垂直）

along_down = np.dot(gravity, -e_up)          # 斜面を下る向きの成分
into_slope = np.dot(gravity, -e_normal)      # 斜面に押しつける向きの成分
print(f"斜面を下る向きの成分 = {along_down:.2f} N   （mg sinθ = {weight * np.sin(theta):.2f} N）")
print(f"斜面に押しつける成分 = {into_slope:.2f} N   （mg cosθ = {weight * np.cos(theta):.2f} N）")

# ベクトルとして取り出して足すと、もとの重力に戻る
F_along = np.dot(gravity, e_up) * e_up
F_normal = np.dot(gravity, e_normal) * e_normal
print("足すと:", np.round(F_along + F_normal, 10), "  もとの重力:", gravity)
```

三角形の図を描かなくても、$mg\sin\theta\approx24.5\ \mathrm{N}$、$mg\cos\theta\approx42.5\ \mathrm{N}$ が、内積から出ました。なぜ $\sin$ や $\cos$ が出てくるかは、「角度の式」$\vec{a}\cdot\hat{e}=|\vec{a}|\cos\theta$ と、$\vec{g}$ と斜面の向きのなす角（$90$ 度 $-\theta$ など）から読み取れます。たとえば、重力と下る向きのなす角は $90$ 度 $-\theta$ なので、$mg\cos(90^\circ-\theta)=mg\sin\theta$ です。

この「向きを決めて、内積で成分を取り出す」は、座標軸の向きを自由に選びたいとき（物の運動の向きに沿って考えるなど）に、これからずっと使います。

### やってみよう

- `theta` を $0$ 度、$45$ 度、$90$ 度に変えて、斜面に沿う成分が $0$、$mg/\sqrt2$、$mg$ になることを確かめましょう
- 重力 `gravity` を $(0,\ -mg)$ のまま、水平な向き $\hat{e}=(1,\,0)$ に射影すると何が出ますか。理由も考えましょう

## 実例：ひもで台車を引く仕事

ひもで台車を引く場面で、仕事を計算します。力 $50\ \mathrm{N}$ で、水平から $30$ 度上向きに引き、台車が水平に $10\ \mathrm{m}$ 進みます。力と変位は

$$
\vec{F} = 50\,(\cos30^\circ,\ \sin30^\circ)\ \mathrm{N},\qquad \vec{d}=(10,\ 0)\ \mathrm{m}
$$

です（$x$ を水平、$y$ を上向きとします）。内積を取ると、$W=F_xd_x+F_yd_y=50\cos30^\circ\times10+50\sin30^\circ\times0$ です。台車は水平にしか動かないので、$y$ 成分は 0 を掛けて消えます。つまり、**力の水平方向の成分だけが仕事をする**のです。

```python
F_mag = 50.0                                   # 引く力の大きさ [N]
angle = np.radians(30.0)                       # 水平からの角度
F = F_mag * np.array([np.cos(angle), np.sin(angle)])    # 力ベクトル [N]
d = np.array([10.0, 0.0])                      # 変位 [m]

W = np.dot(F, d)
print(f"仕事 W = F・d = {W:.1f} J")
print(f"  F d cosθ の式でも {F_mag * 10.0 * np.cos(angle):.1f} J")

# 引く角度を変えると、仕事はどう変わるか
angles_deg = np.linspace(0, 90, 91)
work = F_mag * 10.0 * np.cos(np.radians(angles_deg))

fig, ax = plt.subplots()
ax.plot(angles_deg, work)
ax.plot(np.degrees(angle), W, "ro")          # 上で計算した角度の点
ax.set_xlabel("ひもの角度 θ [度]")
ax.set_ylabel("仕事 W [J]")
ax.set_title("同じ力で 10 m 引いたときの仕事")
ax.grid(True)
plt.show()
```

仕事は約 $433\ \mathrm{J}$ です。真上に引く（$90$ 度）と仕事は $0$ になり、水平に引く（$0$ 度）と $Fd=500\ \mathrm{J}$ で最大です。力の一部は台車を持ち上げる向きに使われていて、前へ進める仕事にならない、ということです。

ここで物理の注意を 1 つ。台車に働くほかの力、たとえば重力 $m\vec{g}$ や床の垂直抗力は、どちらも変位 $\vec{d}=(10,\,0)$ に垂直（$y$ 方向）なので、内積が $0$ で、仕事をしません。同じように、鞄を持って一定の速さで水平に歩くとき、手が鞄を支える力は真上向きで、鞄の変位（水平）に垂直なので、手が鞄にする仕事は $0$ です（歩き出すときや止まるときは、手が鞄を前後にも押すので、その成分は仕事をします）。ここでいう仕事は、物理で決めた量です。鞄を持っていて疲れるのは、腕の筋肉の中で体がエネルギーを使っているからで、手が鞄にする仕事とは別のことです。

この仕事の式は、力が一定で物が直線上を動くときの形です。力が場所で変わる場合は、教材1の第4回「積分の復習：少しずつ足し合わせる」の足し合わせで、$W=\int\vec{F}\cdot d\vec{r}$ へ広げます（教材2「力学」第1部の第9回「仕事と運動エネルギー（数学：内積と、積分で仕事を足し合わせる）」）。

### やってみよう

- `angle` を $0$ 度、$60$ 度、$90$ 度、$120$ 度にして、仕事の符号を調べましょう。$120$ 度は何を表していますか（曲線は $90$ 度までしか描いていないので、$120$ 度のときは `np.linspace(0, 180, 181)` に変えて、赤い点が曲線に乗ることも見ましょう）
- 引く力を $50\ \mathrm{N}$ のまま、仕事を $300\ \mathrm{J}$ にするには、何度で何 m 引けばよいですか。1 つ見つけましょう

## 外積：2 つのベクトルから、それに垂直な新しいベクトルを作る

内積は、2 つのベクトルから数を作りました。もう 1 つ、**2 つのベクトルからベクトルを作る掛け算**があります。**外積**（ベクトル積）です。「クロス」と読みます。ドアノブやレンチは、「回す」ときに使う道具ですが、回す働きの強さだけでなく、回す向き（軸の向き）も考える必要があります。この向きまで含めた量を扱うための掛け算です。

3 次元のベクトル $\vec{a}=(a_x,a_y,a_z)$、$\vec{b}=(b_x,b_y,b_z)$ の外積 $\vec{a}\times\vec{b}$ は、成分で次のように定義します。

$$
\vec{a}\times\vec{b} = \bigl(a_yb_z - a_zb_y,\ \ a_zb_x - a_xb_z,\ \ a_xb_y - a_yb_x\bigr)
$$

覚え方は、「$x$ 成分は $y$ と $z$ だけを使い、$z$ 成分は $x$ と $y$ だけを使う。次の成分は $x\to y\to z\to x$ と回る順に、同じ形で作る」です。$x$ 成分を見てください。$a_y b_z - a_z b_y$ で、「$\vec{a}$ の $y$ と $\vec{b}$ の $z$」の積から、「$\vec{a}$ の $z$ と $\vec{b}$ の $y$」の積を引いています。$y$ 成分は 1 つ回して $z,x$、$z$ 成分は $x,y$ です。

外積の性質は、次のとおりです。成分の式から確かめられます。

- **大きさ**：$|\vec{a}\times\vec{b}| = |\vec{a}||\vec{b}|\sin\theta$（$\theta$ は 2 つのなす角、$0$ 度から $180$ 度）。これは、$\vec{a}$ と $\vec{b}$ を 2 辺とする**平行四辺形の面積**です（底辺 $|\vec{a}|$、高さ $|\vec{b}|\sin\theta$）
- **向き**：$\vec{a}\times\vec{b}$ は、$\vec{a}$ にも $\vec{b}$ にも**垂直**です。垂直な向きは 2 つ（表と裏）ありますが、**右手の決まり**で 1 つに決めます。右手の 4 本の指を $\vec{a}$ の向きに伸ばし、$\vec{b}$ の向きへ曲げる（小さい角度のほうへ回す）とき、親指が指す向きです。ねじを $\vec{a}$ から $\vec{b}$ のほうへ回したとき、ねじが進む向き、と考えても同じです
- **順番を入れ替えると符号が逆**：$\vec{a}\times\vec{b}=-\,\vec{b}\times\vec{a}$。右手の決まりで、$\vec{b}$ から $\vec{a}$ へ回すと親指は逆を向くからです。内積は順番を入れ替えても同じでしたが、外積は逆になります
- **平行なら $\vec{0}$**：$\theta=0$ 度や $180$ 度で $\sin\theta=0$ だから。とくに $\vec{a}\times\vec{a}=\vec{0}$

まず、基本の例で、向きと符号を確かめましょう。$\hat{i}=(1,0,0)$、$\hat{j}=(0,1,0)$ のとき、$\hat{i}\times\hat{j}=\hat{k}=(0,0,1)$ です（$x$ 軸から $y$ 軸へ回すと、右手の親指は $z$ 軸の正の向き）。NumPy では `np.cross` を使います。

```python
i_hat = np.array([1.0, 0.0, 0.0])
j_hat = np.array([0.0, 1.0, 0.0])
k_hat = np.array([0.0, 0.0, 1.0])

print("i × j =", np.cross(i_hat, j_hat))
print("j × k =", np.cross(j_hat, k_hat))
print("k × i =", np.cross(k_hat, i_hat))
print("j × i =", np.cross(j_hat, i_hat), "  （順番を逆にすると符号が逆）")

# 一般のベクトルで、大きさ・垂直・面積を確かめる
a = np.array([3.0, 0.0, 0.0])
b = np.array([1.0, 2.0, 0.0])
c = np.cross(a, b)
print()
print("a × b =", c)
print("大きさ |a×b| =", np.linalg.norm(c))
print("平行四辺形の面積（底辺 3 × 高さ 2）=", 3 * 2)
print("|a||b|sinθ =", np.linalg.norm(a) * np.linalg.norm(b) * np.sin(np.radians(angle_between(a, b))))
print("a・(a×b) =", np.dot(a, c), "  b・(a×b) =", np.dot(b, c), "  （どちらも 0 = 垂直）")
print("a × a =", np.cross(a, a))
```

$\vec{a}\times\vec{b}=(0,\,0,\,6)$ で、$\vec{a}$、$\vec{b}$ は $xy$ 平面の中にあり、その外積は $z$ 軸の向きです。大きさ $6$ は、底辺 $3$、高さ $2$ の平行四辺形の面積と一致しています。$\vec{a}$ も $\vec{b}$ も、$\vec{a}\times\vec{b}$ との内積が $0$ なので、垂直です。

3 次元の矢印で、右手の決まりを見てみましょう。`mpl_toolkits` の 3D 軸（`projection="3d"`）に `quiver` で描きます。

```python
fig = plt.figure(figsize=(6, 6))
ax = fig.add_subplot(projection="3d")
origin = np.zeros(3)
# a, b, a×b を原点から描く（quiver の引数は 始点 x, y, z と、向き u, v, w）
# *vec は、配列の中の 3 つの数を、3 つの引数に分けて渡す書き方
for vec, color, name in [(a, "C0", "a"), (b, "C1", "b"), (c, "C3", "a×b")]:
    ax.quiver(*origin, *vec, color=color, arrow_length_ratio=0.1)
    ax.text(*(vec * 1.05), name, color=color, fontsize=12)
ax.set_xlim(0, 4)
ax.set_ylim(0, 4)
ax.set_zlim(0, 7)
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_zlabel("z")
ax.set_title("a × b は a と b の両方に垂直（右手の決まり）")
plt.show()
```

青の $\vec{a}$ は $x$ 軸に沿い、橙の $\vec{b}$ は $xy$ 平面の中で $x$ 軸から $y$ 軸のほうへ約 $63$ 度回った向きで、赤の $\vec{a}\times\vec{b}$ が真上（$z$ 軸の正の向き）に立ちます。図は 3 次元を 2 次元の画面に映したものなので、マウスで回せる環境なら回して、垂直になっていることを確かめてみてください。

もう 1 つ大事なことです。この**外積は、3 次元のベクトルだけのもの**です。成分の式に $x,y,z$ の 3 つが回る形で現れ、「2 つのベクトルに垂直な向き」が（符号を除いて）ただ 1 つに決まるのが 3 次元だからです。2 次元の平面では、2 つのベクトルに垂直な向きは、平面の外へ出る向きしかありません。平面の中のベクトルを外積するときは、$z$ 成分に $0$ を付けた 3 次元のベクトルにして計算します（$z$ 成分のみが残ります）。

また、外積の向きは右手の決まりで決めたものなので、鏡に映すと、ちょっと変わった振る舞いをします。$\vec{a}$ と $\vec{b}$ を鏡に映してから外積を取ると、もとの $\vec{a}\times\vec{b}$ を鏡に映した矢印とは**逆向き**になります（鏡の中では右手が左手になるからです）。たとえば $yz$ 平面を鏡にすると、$\hat{i}=(1,0,0)$ は $(-1,0,0)$ に、$\hat{j}$ はそのままに映り、その外積は $(0,0,-1)$ ですが、$\hat{k}$ を鏡に映した矢印は $(0,0,1)$ のままです。このような量を **擬ベクトル**（軸性ベクトル）と呼びます。成分の式で計算するときは、座標軸を $\hat{i}\times\hat{j}=\hat{k}$ となる向き（右手系）に取っておくことが前提です。

### やってみよう

- `a` と `b` を $(1,\ 2,\ 3)$ と $(4,\ -1,\ 0)$ などに変えて、`np.cross(a, b)` と `np.cross(b, a)` を比べましょう。内積で、2 つとも垂直であることも確かめましょう
- `b` を `a` の 2 倍に変えるとどうなりますか。平行四辺形の面積と合わせて、理由を考えましょう

## 実例：力のモーメント（トルク）

固いボルトを、スパナ（レンチ）で回す場面を考えます。同じ力で引いても、柄の根元（ボルトの近く）を引くより、先のほうを引くほうが、ずっと回しやすいです。また、柄に沿って引くだけでは、いくら力を入れてもボルトは回りません。ドアも同じで、ちょうつがい（回転の軸）の近くを押すとドアは重く、ドアノブのある端を押すと軽く開きます。

このような「回す働き」を **力のモーメント**（**トルク**）といい、回転の軸から力のかかる点までのベクトル $\vec{r}$ と、力 $\vec{F}$ の外積で表します。

$$
\vec{\tau} = \vec{r}\times\vec{F}
$$

大きさは $|\vec{\tau}|=rF\sin\theta$（$\theta$ は $\vec{r}$ と $\vec{F}$ のなす角）で、単位は N·m です。$F\sin\theta$ は「力のうち、柄に垂直な成分」、つまり回す働きをする成分で、$r$ をそれに掛けたものです。柄に沿って引く（$\theta=0$）なら $0$、柄に垂直に引く（$\theta=90$ 度）なら最大の $rF$ です。向きは、右手の決まりで決まる回転の軸の向きです（右手の指で回す向きに丸めたとき、親指が指す向き）。

なお、トルクの単位 N·m は、仕事の単位 J（$=\mathrm{N\cdot m}$）と同じ形ですが、別の量です。仕事の m は「力の向きに動いた距離」（内積）、トルクの m は「軸から力のかかる点までの、力に垂直な腕の長さ」（外積）で、トルクはエネルギーではありません。区別するため、トルクには J を使わず N·m と書きます。

長さ $0.25\ \mathrm{m}$ の柄の端を $40\ \mathrm{N}$ で引くとき、柄との角度を変えて計算します。ボルトの軸を $z$ 軸、柄を $x$ 軸の向き、引く力は $xy$ 平面の中にあるとします。

```python
r = np.array([0.25, 0.0, 0.0])        # 軸から力のかかる点まで [m]（柄は x 軸の向き）

def force_at(angle_deg, magnitude=40.0):
    """柄（x 軸）から angle_deg の向きに、大きさ magnitude の力 [N]（xy 平面の中）"""
    t = np.radians(angle_deg)
    return magnitude * np.array([np.cos(t), np.sin(t), 0.0])

for ang in [0, 30, 90, 150, 180]:
    tau = np.cross(r, force_at(ang))
    print(f"角度 {ang:3d} 度: トルク = {np.round(tau, 3)} N·m")

# 角度とトルクの大きさ（z 成分）のグラフ
angles_deg = np.linspace(0, 180, 181)
tau_z = np.array([np.cross(r, force_at(ang))[2] for ang in angles_deg])

fig, ax = plt.subplots()
ax.plot(angles_deg, tau_z)
ax.set_xlabel("柄と力のなす角 θ [度]")
ax.set_ylabel("トルクの z 成分 [N·m]")
ax.set_title("同じ力でも、角度によって回す働きが変わる")
ax.grid(True)
plt.show()
```

柄に垂直（$90$ 度）に引くと、$0.25\times40=10\ \mathrm{N\cdot m}$ で最大です。$30$ 度なら $\sin30^\circ=0.5$ で半分の $5\ \mathrm{N\cdot m}$、$0$ 度と $180$ 度なら $0$ です。トルクは $+z$ の向き（上から見て反時計回り）で、$150$ 度なら $30$ 度のときと同じ $5\ \mathrm{N\cdot m}$ です。力を柄の反対側に向けると（角度が $180$ 度を超える向き）符号が変わって、逆回りになります。出力に `-0.` が出ることがありますが、値は $0$ と同じです（コンピュータの小数は $0$ にも符号を持っていて、負の数に $0$ を掛けると `-0.` になります）。気にしなくてかまいません。

ドアの場合も、数で見てみましょう。同じトルク $8\ \mathrm{N\cdot m}$ でドアを回し始めるのに必要な力は、$\tau=rF$（垂直に押す）から $F=\tau/r$ です。ドアノブがちょうつがいから $0.8\ \mathrm{m}$ なら $10\ \mathrm{N}$、$0.1\ \mathrm{m}$（ちょうつがいのすぐ近く）なら $80\ \mathrm{N}$ が要ります。ドアノブがドアの端にあるのは、小さな力で開けるための工夫だと分かります。

トルクは、教材2「力学」第1部の第14回「物を回そうとする働き（トルク）と角運動量の保存（数学：外積）」で、本格的に使います。

### 外積が出てくるほかの場面

外積は、ほかにも物理のあちこちに出てきます。ここでは、式の形だけ紹介します。

- **磁場の中を動く電荷が受ける力（ローレンツ力）**：電荷 $q$ の粒子が、速度 $\vec{v}$ で磁場 $\vec{B}$ の中を動くと、磁場の力 $\vec{F}=q\,\vec{v}\times\vec{B}$ を受けます。外積なので、力は $\vec{v}$ と $\vec{B}$ の両方に垂直です（力が速度に垂直なので、この力は仕事をしません）。くわしくは教材4「電磁気学」第1部の第11回「磁場と、動く電荷が受ける力（ローレンツ力）」で扱います
- **角運動量**：位置 $\vec{r}$ にある質量 $m$、速度 $\vec{v}$ の物の運動量を $\vec{p}=m\vec{v}$ として、$\vec{L}=\vec{r}\times\vec{p}$ を **角運動量** といいます。回転の勢いを表す量で、これも教材2「力学」第1部の第14回で出てきます。ここでは名前だけ覚えておいてください

## 実例：2 つのベクトルを使った図形の面積

外積の大きさが平行四辺形の面積であることを使うと、平面の三角形の面積も出せます。3 点 $\mathrm{O}=(0,0)$、$\mathrm{A}=(4,\,1)$、$\mathrm{B}=(1,\,3)$ を頂点とする三角形の面積は、$\vec{a}=\overrightarrow{\mathrm{OA}}$、$\vec{b}=\overrightarrow{\mathrm{OB}}$ が作る平行四辺形の半分です。平面のベクトルは、$z$ 成分に $0$ を付けて外積を取ります。

```python
A = np.array([4.0, 1.0, 0.0])
B = np.array([1.0, 3.0, 0.0])
area = 0.5 * np.linalg.norm(np.cross(A, B))
print("外積:", np.cross(A, B))
print("三角形 OAB の面積 =", area)
print("確かめ（|ax*by - ay*bx| / 2）:", 0.5 * abs(A[0] * B[1] - A[1] * B[0]))
```

外積は $(0,\,0,\,11)$ で、面積は $5.5$ です。$z$ 成分の式 $a_xb_y-a_yb_x$ は、平面の中では「2 つのベクトルが作る平行四辺形の符号付きの面積」を表しています。

## 例題

### 問1：内積と角度（値を変えるだけ）

$\vec{a}=(2,\ 1)$、$\vec{b}=(-1,\ 3)$ とします。(1) 内積 $\vec{a}\cdot\vec{b}$ を求めましょう。(2) 2 つのなす角を度で求めましょう。(3) $\vec{a}$ と垂直な単位ベクトルを 1 つ求め、内積が $0$ になることを確かめましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。2 つのベクトルのなす角を、内積から求める式を教えてください。np.arccos を使うときの注意点はありますか」

### 問2：荷物を引く仕事（コードを少し変える）

荷物を $\vec{F}=(30,\ 40)\ \mathrm{N}$ の力で引き、荷物は水平に $\vec{d}=(5,\ 0)\ \mathrm{m}$ 動きました（$x$ は水平、$y$ は上向き）。(1) この力がした仕事は何 J ですか。(2) 力の大きさと、力が水平となす角を求め、$W=Fd\cos\theta$ の式でも同じになることを確かめましょう。(3) 同じ力で、荷物が $\vec{d}=(0,\ 5)\ \mathrm{m}$（真上）に動いたときの仕事はどうなりますか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。仕事を成分で計算するとき、力のどの成分が仕事をして、どの成分は仕事をしませんか」

### 問3：射影と斜面（自分で考える）

質量 $2.0\ \mathrm{kg}$ の物体が、傾き $20$ 度の斜面の上にあります。重力加速度は `scipy.constants.g` を使ってください。(1) 重力の、斜面に沿って下る向きの成分と、斜面に垂直な成分の大きさを、**内積を使って**求めましょう（斜面を上る向きの単位ベクトルを自分で作ります）。(2) それぞれが、$mg\sin\theta$、$mg\cos\theta$ に一致することを確かめましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。斜面に沿う向きの単位ベクトルを、傾き θ から x, y 成分で書くとどうなりますか。内積で成分を取り出すには、どのベクトルとどのベクトルの内積を取ればよいですか」

### 問4：レンチのトルクと外積（自分で考える）

長さ $0.30\ \mathrm{m}$ のレンチの柄を、ボルトの軸（$z$ 軸）から $x$ 軸の向きに取ります。レンチを引く力が $\vec{F}=(0,\ 25,\ 0)\ \mathrm{N}$ のとき、(1) トルク $\vec{\tau}=\vec{r}\times\vec{F}$ を成分で求め、向きを右手の決まりで説明しましょう。(2) 力を $\vec{F}=(15,\ 20,\ 0)\ \mathrm{N}$ に変えると、トルクはどうなりますか。$x$ 成分の力が何の役に立っていないかを説明しましょう。(3) 力を柄から見て $45$ 度の向きに同じ大きさ $25\ \mathrm{N}$ でかけると、トルクの大きさは (1) の何倍ですか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。np.cross(r, F) の結果の向きが、右手の決まりと合っているか、自分で確かめるにはどうすればよいですか」

## この回のポイント

- 内積 $\vec{a}\cdot\vec{b}=|\vec{a}||\vec{b}|\cos\theta=a_xb_x+a_yb_y+a_zb_z$ は、ただの数（スカラー）になる。2 つの式は余弦定理から同じだと分かる。$\cos\theta=\dfrac{\vec{a}\cdot\vec{b}}{|\vec{a}||\vec{b}|}$ で角度が出て、$\vec{a}\perp\vec{b}\iff\vec{a}\cdot\vec{b}=0$。単位ベクトル $\hat{e}$ との内積 $\vec{a}\cdot\hat{e}$ が、その向きの成分（射影）。仕事は $W=\vec{F}\cdot\vec{d}$ で、動く向きの力の成分だけが仕事をする
- 外積 $\vec{a}\times\vec{b}$ は、$\vec{a}$ にも $\vec{b}$ にも垂直なベクトルで、大きさは $|\vec{a}||\vec{b}|\sin\theta$（平行四辺形の面積）、向きは右手の決まりで決める。$\vec{a}\times\vec{b}=-\vec{b}\times\vec{a}$、平行なら $\vec{0}$。3 次元のもの。力のモーメント $\vec{\tau}=\vec{r}\times\vec{F}$ は、レンチの柄に垂直に、軸から遠くを引くほど大きい
- NumPy では、内積は `np.dot(a, b)` か `a @ b`、外積は `np.cross(a, b)`（3 成分のベクトルで使う）。ローレンツ力 $q\vec{v}\times\vec{B}$ と角運動量 $\vec{r}\times\vec{p}$ にも外積が出てくる

次は、変わり方の決まり（微分方程式）に進みます。第9回「微分方程式とは（変わり方の決まりから先を求める）」で扱います。

## 解答

### 問1の解答

```python
a = np.array([2.0, 1.0])
b = np.array([-1.0, 3.0])

dot = np.dot(a, b)
cos_theta = dot / (np.linalg.norm(a) * np.linalg.norm(b))
theta_deg = np.degrees(np.arccos(cos_theta))
print("(1) a・b =", dot)
print(f"(2) なす角 = {theta_deg:.1f} 度")

perp = np.array([-a[1], a[0]])                   # (3) (-ay, ax) は a に垂直
perp_hat = perp / np.linalg.norm(perp)
print("(3) 垂直な単位ベクトル =", perp_hat, "  内積 =", np.dot(a, perp_hat))
```

(1) $\vec{a}\cdot\vec{b}=2\times(-1)+1\times3=1$ です。(2) $|\vec{a}|=\sqrt5$、$|\vec{b}|=\sqrt{10}$ なので $\cos\theta=1/\sqrt{50}\approx0.141$、$\theta\approx81.9$ 度です。内積が小さな正の数なので、90 度より少しだけ小さい角になっています。(3) $(-1,\,2)/\sqrt5\approx(-0.447,\,0.894)$ です（逆向きの $(1,-2)/\sqrt5$ でも正解です）。

### 問2の解答

```python
F = np.array([30.0, 40.0])
d1 = np.array([5.0, 0.0])
d2 = np.array([0.0, 5.0])

print("(1) W =", np.dot(F, d1), "J")

F_mag = np.linalg.norm(F)
ang = np.arctan2(F[1], F[0])
print(f"(2) |F| = {F_mag} N, 水平からの角度 = {np.degrees(ang):.2f} 度")
print("    F d cosθ =", F_mag * 5.0 * np.cos(ang), "J")

print("(3) W =", np.dot(F, d2), "J")
```

(1) $W=30\times5+40\times0=150\ \mathrm{J}$ です。(2) $|\vec{F}|=50\ \mathrm{N}$、水平からの角度は約 $53.13$ 度で、$50\times5\times\cos53.13^\circ=150\ \mathrm{J}$ と一致します。(3) $W=30\times0+40\times5=200\ \mathrm{J}$ です。今度は力の $y$ 成分だけが仕事をします（持ち上げる向きに力が $40\ \mathrm{N}$ 働いて、$5\ \mathrm{m}$ 動かすので $200\ \mathrm{J}$）。

### 問3の解答

```python
mass = 2.0
theta = np.radians(20.0)
gravity = np.array([0.0, -mass * constants.g])

e_up = np.array([np.cos(theta), np.sin(theta)])         # 斜面を上る向き
e_normal = np.array([-np.sin(theta), np.cos(theta)])    # 斜面から離れる向き

along_down = np.dot(gravity, -e_up)
into_slope = np.dot(gravity, -e_normal)
print(f"(1) 斜面に沿って下る成分 = {along_down:.3f} N,  垂直な成分 = {into_slope:.3f} N")
print(f"(2) mg sinθ = {mass * constants.g * np.sin(theta):.3f} N,  mg cosθ = {mass * constants.g * np.cos(theta):.3f} N")
```

(1) $mg=2.0\times9.80665\approx19.61\ \mathrm{N}$ で、斜面に沿って下る成分は約 $6.71\ \mathrm{N}$、斜面に垂直な成分は約 $18.43\ \mathrm{N}$ です。(2) 内積 $(0,-mg)\cdot(-\cos\theta,\,-\sin\theta)=mg\sin\theta$ なので、$mg\sin\theta$ と一致します。垂直な成分も同様に、$(0,-mg)\cdot(\sin\theta,\,-\cos\theta)=mg\cos\theta$ です。

### 問4の解答

```python
r = np.array([0.30, 0.0, 0.0])
F1 = np.array([0.0, 25.0, 0.0])
F2 = np.array([15.0, 20.0, 0.0])
t = np.radians(45.0)
F3 = 25.0 * np.array([np.cos(t), np.sin(t), 0.0])

tau1 = np.cross(r, F1)
tau2 = np.cross(r, F2)
tau3 = np.cross(r, F3)
print("(1) τ =", tau1, "N·m")
print("(2) τ =", tau2, "N·m")
print("(3) |τ3| / |τ1| =", np.linalg.norm(tau3) / np.linalg.norm(tau1))
```

(1) $\vec{\tau}=(0,\,0,\,0.30\times25)=(0,\,0,\,7.5)\ \mathrm{N\cdot m}$ です。柄は $x$ 軸の向き、力は $y$ 軸の向きなので、$x$ 軸から $y$ 軸へ回すとき右手の親指は $z$ 軸の正の向き（上から見て反時計回りの回転）を指します。(2) $x$ 成分の $15\ \mathrm{N}$ は柄に沿った向きなので、$\vec{r}\times(F_x,0,0)=\vec{0}$ で、回す働きに加わりません。トルクは変わらず $(0,\,0,\,0.30\times20)=(0,\,0,\,6.0)\ \mathrm{N\cdot m}$ で、$y$ 成分の $20\ \mathrm{N}$ の分だけです。(3) $|\vec{\tau}_3|=rF\sin45^\circ$ なので、(1) の $\sin45^\circ=1/\sqrt2\approx0.707$ 倍です。

次の回：第9回「微分方程式とは（変わり方の決まりから先を求める）」
