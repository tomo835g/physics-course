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

# 教材4「電磁気学」第1部 第7回　電位：電気の山と谷（電場はその坂）（数学：線積分と勾配）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/4_electromagnetism/part1/07_potential.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

## この回でできるようになること

- 電位が「$1\ \mathrm{C}$ あたりの位置エネルギー」であり、電圧（電位差）が電荷を動かすときの仕事で決まることを、乾電池やコンセントの値と結びつけて説明できる
- 線積分（道筋に沿って $\vec F\cdot d\vec l$ を足す）と勾配（坂の向きと傾き）を使い、電位 $V=-\int \vec E\cdot d\vec l$ と、その逆の $\vec E=-\nabla V$ を、数値と SymPy で確かめられる
- 点電荷の電位 $kq/r$（無限遠を $0$ V とする約束）から、等電位線と電気力線の図を描き、両者が直角に交わる理由を言える

## 先に済ませておく回

第3回「電場：電荷のまわりの空間に力の場がある」（電場の定義と点電荷の電場）。教材2 第10回「位置エネルギーとエネルギーの保存」（保存力と位置エネルギー）を読んでいると、つながりがよく分かります。この回で使う線積分と勾配は、この回の中で急ぎ足で教えます（くわしくは教材1 第19回「坂の向き（勾配）と、線に沿って足す（線積分）」）。

```python
# 先頭のセル：グラフで日本語を使うための準備
!pip install -q matplotlib-fontja
```

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib_fontja  # 日本語をグラフに出すため
import sympy as sp
from scipy import constants as const  # 物理定数（CODATA という国際的な推奨値）

k = 1 / (4 * np.pi * const.epsilon_0)  # クーロンの法則の比例定数 [N m^2/C^2]
e = const.e                            # 電気素量 [C]
```

## 電圧とは何か

電池には「1.5 V」、コンセントには「100 V」と書いてあります。V（ボルト）は電圧の単位ですが、電圧とは何でしょうか。いくつか身近な値を並べます。

| 場面 | 電圧のめやす |
| --- | --- |
| 神経細胞の膜の内と外の差（静かにしているとき。内側が低い） | 約 $0.07\ \mathrm{V}$ |
| 乾電池（単3など） | $1.5\ \mathrm{V}$ |
| 家庭のコンセント（日本） | $100\ \mathrm{V}$（向きがくり返し入れかわる交流なので、同じ熱を出す直流の電圧に直した値＝実効値で表す。山の高さは約 $141\ \mathrm{V}$） |
| 乾燥した日のドアノブの静電気 | 数千 $\mathrm{V}$ 以上になることがある |
| 送電線 | 数万〜数十万 $\mathrm{V}$ |

電圧は、2つの場所の**電位の差**です。電位とは、ざっくり言えば「電気にとっての高さ」です。電池の $+$ 極は高い所、$-$ 極は低い所で、その高さの差が $1.5\ \mathrm{V}$ です。山の高さに例えるなら、水（電荷）は高い所から低い所へ流れ、流れ落ちるときに仕事（水車を回す）をします。電池はこの「高さの差」を保ち続ける仕掛け、と考えられます（回路の中身は第9回「電流と抵抗、回路の決まり（オームの法則とキルヒホッフの法則）」で扱います）。

この回の目標は、「電気の高さ」を、第3回の電場から**きちんと定義する**ことです。そのために、力学の位置エネルギーを使います。

## 力学とのつながり：電位は $1\ \mathrm{C}$ あたりの位置エネルギー

教材2 第10回「位置エネルギーとエネルギーの保存」では、**保存力**（仕事が道筋によらない力）には位置エネルギーが決まることを学びました。重力の場合、位置エネルギーは $mgh$ で、質量 $m$ に比例します。そこで質量 $1\ \mathrm{kg}$ あたりに直した量 $gh$ を考えると、物の質量によらず、**場所だけで決まる量**になります。重力の強さも同じです。力 $F=mg$ を質量で割った $g$（$1\ \mathrm{kg}$ あたりの力）が、場所だけで決まる量でした。

電気でも、同じことをします。

| | 重力 | 静電気力 |
| --- | --- | --- |
| 物の「量」 | 質量 $m$ | 電気量 $q$ |
| 力 | $F=mg$ | $F=qE$ |
| $1$ 単位あたりの力 | $g$（重力加速度） | $\vec E$（電場、第3回） |
| 位置エネルギー | $U=mgh$ | $U=qV$ |
| $1$ 単位あたりの位置エネルギー | $gh$ | $V$（**電位**） |

つまり、電位 $V$ は

$$V = \frac{U}{q}$$

で、**$1\ \mathrm{C}$ あたりの位置エネルギー**です。単位は $\mathrm{J/C}$ で、これを $\mathrm{V}$（ボルト）と名づけています。$1\ \mathrm{V}=1\ \mathrm{J/C}$ です。$1.5\ \mathrm{V}$ の電池につないだ回路では、$1\ \mathrm{C}$ の電気が、電池の外の回路を $+$ 極から $-$ 極へ流れるあいだに、$1.5\ \mathrm{J}$ の仕事をする（電池は、その中で $1\ \mathrm{C}$ を $-$ 極から $+$ 極へ押し上げるのに $1.5\ \mathrm{J}$ を使う）、ということになります。電子 $1$ 個（電気量の大きさ $e=1.602\times10^{-19}\ \mathrm{C}$）が電位差 $1\ \mathrm{V}$ を動くときに得るエネルギーを、**$1$ 電子ボルト**（$1\ \mathrm{eV}$）と呼びます。

```python
print(f"1 eV = {e * 1.0:.4e} J   （電子が 1 V の電位差を動くときのエネルギー）")
print(f"電子 1 個が 1.5 V の電位差を動くときのエネルギー：{1.5} eV = {e * 1.5:.3e} J")
print(f"1.5 V の電池で、1 C を動かすときの仕事：{1.5 * 1.0} J")
```

ここで大事な点があります。位置エネルギーが決まるのは、仕事が道筋によらない（保存力の）ときだけです。**静電気力は保存力でしょうか**。次の節で確かめます。

## 静電気力は保存力：仕事は道筋によらない

点電荷 $Q$ が作る電場の中で、試験電荷 $q$ を動かすことを考えます。$q$ が受ける力は、$Q$ から遠ざかる向き（または近づく向き）の**中心力**で、その大きさは中心からの距離 $r$ だけで決まります。小さく動く変位を $d\vec l$ とすると、その変位のうち、中心から遠ざかる向きの成分が $dr$（距離の変化）です。力は中心向きの成分しか持たないので、

$$\vec F\cdot d\vec l = F(r)\,dr$$

となります。力のする仕事は、距離 $r$ がどう変わったかだけで決まり、横にそれた動き（$Q$ を中心とする球面に沿った動き）は仕事に効きません。したがって、**点 A から点 B までの仕事は、A と B の中心からの距離 $r_A$、$r_B$ だけで決まり、道筋によりません**。点電荷が複数あっても、力は足し算なので、仕事も足し算になり、やはり道筋によりません。

ここで考えている電場は、**電荷が動かずに止まっているときの電場（静電場）**です。もっと広く、磁場が時間とともに変わらなければ、電場は保存力のままです。磁場が時間とともに変わるときは、電場が一周して戻っても仕事が $0$ にならない、別の性質を持ちます（第2部 第16回「磁場が変わると電流が流れる（電磁誘導）」）。この回では、静電場だけを考えます。

## 数学：線積分（道筋に沿って足す）

仕事を道筋に沿って足し合わせる計算を、数学では**線積分**といいます。教材2 第9回「仕事と運動エネルギー（数学：内積と、積分で仕事を足し合わせる）」では、仕事 $W=\int \vec F\cdot d\vec r$ を扱いました。それを一般の道筋にします。

道筋（曲線）$C$ を、短い区間に分けます。$i$ 番目の区間の変位が $\Delta\vec l_i$、その区間での力が $\vec F_i$ なら、そこでの仕事は内積 $\vec F_i\cdot\Delta\vec l_i$ です。これを全部足して、区間を限りなく短くしたものが線積分です。

$$\int_C \vec F\cdot d\vec l = \lim\sum_i \vec F_i\cdot\Delta\vec l_i$$

道筋を、パラメータ $t$ を使って $\vec r(t)$（$t$ は $t_0$ から $t_1$ まで）と書けるとき、$d\vec l=\dfrac{d\vec r}{dt}\,dt$ なので、

$$\int_C \vec F\cdot d\vec l = \int_{t_0}^{t_1} \vec F(\vec r(t))\cdot\frac{d\vec r}{dt}\,dt$$

と、ふつうの定積分になります。コードでは、道筋を点の列で表し、各区間の中点での力と変位の内積を足します。

```python
def line_integral(F, path):
    """線積分 ∫ F·dl を、中点での力と各区間の変位の内積を足して求める。
    F：点の配列（N, 2）を受け取り、各点での力（N, 2）を返す関数
    path：道筋の点の列（N+1, 2）
    """
    steps = np.diff(path, axis=0)                  # 各区間の変位 Δl
    midpoints = (path[:-1] + path[1:]) / 2         # 各区間の中点
    return np.sum(F(midpoints) * steps)            # 内積（成分ごとの積）をすべて足す


def straight(start, end, n=2000):
    """start から end までの直線の道筋（点の列）"""
    t = np.linspace(0.0, 1.0, n + 1)[:, None]      # [:, None] で縦1列の形にし、x と y の両方に掛けられるようにする
    return (1 - t) * np.array(start) + t * np.array(end)
```

まず、線積分の値が**道筋で変わる**場や**変わらない**場の例を見ます。2つの2次元の場を比べます。

- 渦のような場 $\vec F=(-y,\ x)$（原点のまわりを回る向きの矢印）
- 場 $\vec F=(y,\ x)$

点 $(1,0)$ から点 $(-1,0)$ まで、上の半円、下の半円、まっすぐな線の3つの道筋で、線積分を計算します。

```python
def swirl(p):
    """渦の場 F = (-y, x)"""
    return np.column_stack([-p[:, 1], p[:, 0]])

def saddle(p):
    """場 F = (y, x)"""
    return np.column_stack([p[:, 1], p[:, 0]])

n = 4000
theta_up = np.linspace(0.0, np.pi, n + 1)
theta_down = np.linspace(0.0, -np.pi, n + 1)
paths = {
    "上の半円": np.column_stack([np.cos(theta_up), np.sin(theta_up)]),
    "下の半円": np.column_stack([np.cos(theta_down), np.sin(theta_down)]),
    "まっすぐ": straight((1.0, 0.0), (-1.0, 0.0), n),
}

for name, path in paths.items():
    print(f"{name}：渦の場 {line_integral(swirl, path):+.4f}   場 (y, x) {line_integral(saddle, path):+.4f}")
```

渦の場は、道筋によって $+\pi$、$-\pi$、$0$ と値が変わります。つまり、これが力の場なら、**保存力ではありません**（位置エネルギーを決められない）。いっぽう、場 $(y,\ x)$ はどの道筋でも $0$ で、道筋によりません。この場は、$V_0=xy$ という「高さ」の勾配（後の節「数学：勾配（坂の向きと傾き）」）になっていて、始点と終点での $xy$ の差（ここでは $0-0$）が線積分の値になるからです。静電場は、この「道筋によらない」仲間です。

### やってみよう

`paths` に、たとえば $(1,0)$ から $(0,1)$ を通って $(-1,0)$ へ行く折れ線を加えて、渦の場と場 $(y,\ x)$ の線積分を計算してみましょう（折れ線は、2本の直線をつなげて `np.vstack([straight((1.0, 0.0), (0.0, 1.0), n), straight((0.0, 1.0), (-1.0, 0.0), n)[1:]])` と作れます）。渦の場の値は、上の半円の値と下の半円の値のどちらに近くなるでしょうか。

## 電位の定義：基準を決めて、電場を線積分する

静電場は保存力なので、位置エネルギーが決まります。試験電荷 $q$ を A から B まで動かすとき、**外から**ゆっくり動かす力は、電場から受ける力 $q\vec E$ を打ち消す力 $-q\vec E$ です。その仕事が、位置エネルギーの増えた分になります。

$$U(\mathrm B)-U(\mathrm A) = -\int_{\mathrm A}^{\mathrm B}q\vec E\cdot d\vec l$$

両辺を $q$ で割ると、$V=U/q$ なので、電位の差が電場の線積分で書けます。

$$V(\mathrm B)-V(\mathrm A) = -\int_{\mathrm A}^{\mathrm B}\vec E\cdot d\vec l$$

マイナスが付くのは、電場の向きに動くとき、電位は下がる（坂を下る）からです。位置エネルギーは、差だけに意味があります（高さを測る基準の場所を変えても、2点の高さの差は変わらない、と同じです）。そこで、電位の値そのものを言うときは、基準の場所を約束します。

**点電荷のまわりの電位は、無限に遠い所を $V=0$ とする**のがふつうの約束です。点電荷 $q$ が原点にあるとき、無限遠から距離 $r$ の点まで、中心に向かってまっすぐ進む道筋（中心からの距離 $r'$ を $\infty$ から $r$ へ）で、

$$V(r) = -\int_{\infty}^{r} \frac{kq}{r'^2}\,dr' $$

を計算します。SymPy で積分します。

```python
rp, rr, q_s, k_s = sp.symbols("r_prime r q k", positive=True)

V_r = -sp.integrate(k_s * q_s / rp**2, (rp, sp.oo, rr))
print("V(r) =", sp.simplify(V_r))
```

答えは

$$V(r) = \frac{kq}{r} = \frac{1}{4\pi\varepsilon_0}\frac{q}{r}$$

です。電荷が $+$ なら $V>0$ で、近づくほど高く、遠ざかるほど $0$ に近づきます（山の頂上が電荷の位置）。電荷が $-$ なら $V<0$（谷）です。$+$ の試験電荷にとって、$+Q$ の近くは「高い所」で、そこから坂を下るように遠ざかろうとします（反発）。単位は、$kq/r$ が $\mathrm{(N\,m^2/C^2)\,C/m}=\mathrm{N\,m/C}=\mathrm{J/C}=\mathrm{V}$ で、確かに電位の単位です。

無限遠を基準にできるのは、点電荷の電場が $1/r^2$ で速く弱まり、無限遠からの積分が有限の値（$kq/r$）に収まるからです。無限に長い直線電荷（第6回「ガウスの法則」の $E=2k\lambda/r$）では、電場が $1/r$ でしか弱まらず、積分すると $\log r$ の形になって、無限遠まで積分すると値が限りなく大きくなります（収まりません）。そのときは、無限遠でなく、どこか別の点を基準にします。また、家電のアースや回路では、地面（や回路の一点）を $0\ \mathrm{V}$ に取ります。**基準の取り方は約束で、大事なのは差**です。

数値でも確かめます。道筋が曲がっていても、点電荷の電場の線積分は $kq/r$ の差になるはずです。

```python
q1 = 1.0e-9                           # 点電荷の電気量 [C]（原点に置く）

def E_point(p, charge=q1, pos=(0.0, 0.0)):
    """点電荷が点 p（N, 2）に作る電場 [N/C]"""
    d = p - np.array(pos)
    r = np.linalg.norm(d, axis=1, keepdims=True)
    return k * charge * d / r**3

A = (0.30, 0.0)       # 出発点 [m]
B = (0.10, 0.10)      # 到着点 [m]

# 道筋1：まっすぐ
path1 = straight(A, B)

# 道筋2：先に原点のまわりを回って（半径 0.3 m の円弧）、ずっと外側から入る遠回り
ang = np.linspace(0.0, np.pi, 4001)
arc = np.column_stack([0.30 * np.cos(ang), 0.30 * np.sin(ang)])          # (0.3, 0) → (-0.3, 0)
path2 = np.vstack([arc, straight((-0.30, 0.0), B)[1:]])

for name, path in [("まっすぐ", path1), ("遠回り", path2)]:
    dV = -line_integral(E_point, path)
    print(f"{name}：V(B) - V(A) = {dV:.3f} V")

rA, rB = np.hypot(*A), np.hypot(*B)
print(f"kq/r の差：{k * q1 / rB - k * q1 / rA:.3f} V")
```

まっすぐに行っても、遠回りしても、同じ値（$kq/r_B-kq/r_A$）になります。静電場は、始点と終点だけで電位差が決まります。

水素原子（陽子 $1$ 個）の中でも、同じ式が使えます。陽子1個が、ボーア半径（水素原子の大きさの目安、`scipy.constants` の値）だけ離れた所に作る電位を見てみましょう。

```python
a0 = const.physical_constants["Bohr radius"][0]   # ボーア半径 [m]
print(f"陽子から {a0:.3e} m（ボーア半径）の所の電位：{k * e / a0:.2f} V")
```

約 $27\ \mathrm{V}$ です（ボーア半径の所での値で、陽子に近いほど高くなります）。わずか $0.05\ \mathrm{nm}$ の距離では、乾電池の十数倍の電位になります。そこにいる電子の位置エネルギーは $-e\times27\ \mathrm{V}=-27\ \mathrm{eV}$ です。

### やってみよう

点電荷を $q=-1\ \mathrm{nC}$ にして、上の2つの道筋で電位差を計算し直してみましょう。符号はどうなりますか。また、同じ道筋を B から A へ逆向きに進むと、符号はどうなるでしょうか（道筋の点の並びを逆にした `path[::-1]` を、`path` のかわりに `line_integral` に渡します。最後の行の「$kq/r$ の差」は A から B への値のままなので、それと比べます）。

## 複数の電荷：電位は足し算（スカラー）

電場は、複数の電荷の分をベクトルとして足しました（第3回）。電位は、**ただの数（スカラー）の足し算**です。全体の電場は各電荷の電場の和で、和の線積分は、それぞれの線積分の和に分けられるからです。

$$V(\vec r)=\sum_i \frac{kq_i}{|\vec r-\vec r_i|}$$

向きを考えずに数を足せばよいので、電場より計算が楽です。電位を先に計算して、そこから電場を出せれば便利です。その道具が、次の「勾配」です。

## 数学：勾配（坂の向きと傾き）

山の地図の等高線を思い出してください。等高線が詰まっている所は急な坂、まばらな所は緩い坂です。また、ボールを置くと、**等高線に直角に**、いちばん急な向きに転がります。この「いちばん急に上る向きと、その傾き」を表すベクトルが、**勾配**です。

1変数なら、傾きは $\dfrac{dV}{dx}$ でした（教材2 第10回で、$F=-dU/dx$ として登場しました）。2つ以上の変数の関数 $V(x,y,z)$ では、座標軸の向きごとの傾きを並べます。$x$ の向きの傾き $\dfrac{\partial V}{\partial x}$（**偏微分**）は、$y$ と $z$ を定数とみなして、$x$ だけで微分したものです（例：$V=xy$ なら $\partial V/\partial x=y$、$\partial V/\partial y=x$。くわしくは教材1 第14回「変数が2つ以上の関数と偏微分」）。

$$\nabla V=\operatorname{grad}V=\left(\frac{\partial V}{\partial x},\ \frac{\partial V}{\partial y},\ \frac{\partial V}{\partial z}\right)$$

「$\nabla$」はナブラと読みます。勾配には、次の性質があります。

- 向きは、$V$ がいちばん急に**増える**向き
- 大きさは、その向きの傾き（単位長さあたりの $V$ の増え方）
- 等電位の面（$V$ が一定の面）には、垂直

少し動いたとき（変位 $\Delta\vec l$）の $V$ の変化は、$\Delta V\approx\nabla V\cdot\Delta\vec l$ です。$\Delta\vec l$ が $\nabla V$ と同じ向きなら $\Delta V$ は最大、垂直なら $0$（等高線に沿って動けば、高さは変わらない）です。

## 電場は電位の坂：$\vec E=-\nabla V$

ここまでの話をつなぎます。電位の定義 $V(\mathrm B)-V(\mathrm A)=-\int\vec E\cdot d\vec l$ を、ごく短い変位 $\Delta\vec l$ に使うと、

$$\Delta V\approx-\vec E\cdot\Delta\vec l$$

です。これと $\Delta V\approx\nabla V\cdot\Delta\vec l$ を比べると、

$$\boxed{\ \vec E=-\nabla V=-\left(\frac{\partial V}{\partial x},\ \frac{\partial V}{\partial y},\ \frac{\partial V}{\partial z}\right)\ }$$

です。電場は、**電位の勾配にマイナスを付けたもの**。向きは、電位が**下がる**向きで、大きさは電位の傾き（$\mathrm{V/m}$）です。教材2 第10回の「力は位置エネルギーの坂を下る向き」$F=-dU/dx$ を、そのまま3次元にして、$1\ \mathrm{C}$ あたりに直したものです。電場の単位は、$\mathrm{N/C}$ と $\mathrm{V/m}$ のどちらで書いても同じです（$\mathrm{V/m}=\mathrm{J/(C\,m)}=\mathrm{N/C}$）。

マイナスの意味は、$+$ の点電荷の電位 $V=kq/r$ で確かめられます。$r$ が増えると $V$ は下がる（$dV/dr<0$）ので、$E_r=-dV/dr>0$、つまり電場は中心から**遠ざかる向き**で、確かに $+q$ の電場の向きです。SymPy で、点電荷の電位から電場を作り、第3回の式と比べます。

```python
x, y, z = sp.symbols("x y z", real=True)
r_expr = sp.sqrt(x**2 + y**2 + z**2)
V_expr = k_s * q_s / r_expr                          # 点電荷の電位 kq/r

E_from_V = [-sp.diff(V_expr, s) for s in (x, y, z)]  # E = -grad V
E_known = [k_s * q_s * s / r_expr**3 for s in (x, y, z)]   # 第3回の式：kq r_vec / r^3

for name, a_, b_ in zip("xyz", E_from_V, E_known):
    print(f"E_{name}：差 =", sp.simplify(a_ - b_))
```

3成分とも差が $0$ で、$-\nabla V$ が、第3回のクーロンの法則から作った電場と同じになりました。**電位というスカラー1つから、電場（ベクトル）が全部出ます**。複数の電荷では、電位を足し算（スカラー）してから勾配を取れば、電場が出ます。

数値でも、電位の差から電場を出せます。点 $(0.1,\ 0.05)\ \mathrm{m}$ で、$x$ 方向、$y$ 方向に少しだけずらした電位を使って、勾配を近似します。両側に $h$ ずつずらした2点の電位の差を、間隔 $2h$ で割るやり方で、**中心差分**といいます。

```python
def potential(p, charges):
    """点電荷たちが点 p（N, 2）に作る電位 [V]。charges は (電気量 [C], (x, y) [m]) のリスト"""
    V = np.zeros(len(p))
    for charge, pos in charges:
        V += k * charge / np.linalg.norm(p - np.array(pos), axis=1)
    return V

def field(p, charges):
    """点電荷たちが点 p（N, 2）に作る電場 [N/C]"""
    E = np.zeros_like(p, dtype=float)
    for charge, pos in charges:
        E += E_point(p, charge, pos)
    return E

def gradient_numeric(V_func, p, h=1e-6):
    """電位の勾配を中心差分で近似する。V_func は点（1, 2）を受け取り電位（1,）を返す"""
    g = np.zeros(2)
    for i in range(2):
        d = np.zeros(2)
        d[i] = h
        g[i] = (V_func((p + d)[None, :])[0] - V_func((p - d)[None, :])[0]) / (2 * h)
    return g

one = [(q1, (0.0, 0.0))]
p0 = np.array([0.10, 0.05])
E_numeric = -gradient_numeric(lambda p: potential(p, one), p0)
E_exact = field(p0[None, :], one)[0]
print("-grad V（数値）：", E_numeric, "N/C")
print("クーロンの法則  ：", E_exact, "N/C")
```

### やってみよう

`h` を $10^{-2}$、$10^{-4}$、$10^{-8}$ と変えて、`-grad V`（数値）と正確な値の差がどう変わるか見てみましょう。小さすぎる `h` では、かえって差が大きくなることがあります。それは、近い値どうしの引き算で桁が失われる（丸め誤差）ためです。

## 等電位線と電気力線を描く

電位が等しい点をつないだ線（3次元では面）を**等電位線**（等電位面）といいます。地図の等高線と同じです。$+q$ と $-q$ の2つの電荷（電気双極子に近い並び、第3回）と、同じ符号の $+q$ が2つの場合を描きます。等電位線を細い実線、電気力線（電場の向きの流れ）を灰色の線で描きます。

```python
def draw(charges, ax, levels):
    """等電位線（色つきの線）と、電場の流れ（灰色の線）を描く"""
    xs = np.linspace(-0.4, 0.4, 240)      # 偶数個にして、電荷の位置にちょうど重ならないようにする
    X, Y = np.meshgrid(xs, xs)
    pts = np.column_stack([X.ravel(), Y.ravel()])
    V = potential(pts, charges).reshape(X.shape)
    E = field(pts, charges)
    Ex, Ey = E[:, 0].reshape(X.shape), E[:, 1].reshape(X.shape)

    cs = ax.contour(X, Y, V, levels=levels, cmap="coolwarm", linewidths=1.2)
    ax.clabel(cs, fmt="%d V", fontsize=7)
    if 0 in levels:                       # V = 0 の線は色が淡くて見えにくいので、黒で重ねて描く
        ax.contour(X, Y, V, levels=[0], colors="black", linewidths=1.5)
    ax.streamplot(X, Y, Ex, Ey, color="gray", density=1.2, linewidth=0.6, arrowsize=0.8)
    for charge, pos in charges:
        ax.plot(*pos, "o", color="red" if charge > 0 else "blue", markersize=8)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_aspect("equal")
    ax.set_xlim(-0.4, 0.4)
    ax.set_ylim(-0.4, 0.4)

pair_opposite = [(1.0e-9, (-0.1, 0.0)), (-1.0e-9, (0.1, 0.0))]
pair_same = [(1.0e-9, (-0.1, 0.0)), (1.0e-9, (0.1, 0.0))]

fig, axes = plt.subplots(1, 2, figsize=(12, 6))
draw(pair_opposite, axes[0], [-100, -60, -30, -10, 0, 10, 30, 60, 100])
axes[0].set_title("+1 nC と -1 nC：等電位線（色）と電場の流れ（灰色）")
draw(pair_same, axes[1], [20, 30, 45, 60, 90, 130, 200])
axes[1].set_title("+1 nC が2つ")
plt.tight_layout()
plt.show()
```

左の図では、2つの電荷の真ん中（$x=0$ の線。図の黒い線）が $V=0$ です。$+$ に近い側は $V>0$、$-$ に近い側は $V<0$ です。灰色の線（電場の流れ）は、$V$ の高い方（$+$）から低い方（$-$）へ向かい、色のついた等電位線と**直角に**交わっています。右の図では、2つの電荷のまわりに山が2つでき、真ん中は鞍（くら）のような形です。

直角に交わる理由は、さきほどの $\vec E=-\nabla V$ から出ます。勾配は等電位の面に垂直なので、電場も等電位の面に垂直です。数値でも確かめましょう。ある点で、電場に垂直な向きと平行な向きに、短い距離 $\Delta l$ 進んだときの電位の変化を見ます。

```python
p1 = np.array([0.15, 0.08])
E1 = field(p1[None, :], pair_opposite)[0]
unit_par = E1 / np.linalg.norm(E1)                 # 電場に平行な単位ベクトル
unit_perp = np.array([-unit_par[1], unit_par[0]])  # 垂直な単位ベクトル
dl = 1.0e-5                                        # 進む距離 [m]

V_here = potential(p1[None, :], pair_opposite)[0]
dV_par = potential((p1 + dl * unit_par)[None, :], pair_opposite)[0] - V_here
dV_perp = potential((p1 + dl * unit_perp)[None, :], pair_opposite)[0] - V_here
print(f"電場に平行に進む ：ΔV = {dV_par:+.3e} V（-|E| Δl = {-np.linalg.norm(E1) * dl:+.3e} V）")
print(f"電場に垂直に進む ：ΔV = {dV_perp:+.3e} V（ほぼ 0）")
```

電場に沿って進むと、電位は $-|\vec E|\,\Delta l$ だけ下がります。垂直に進むと、ほぼ変わりません。これが、等電位線と電気力線が直角に交わることの意味です。

### やってみよう

`pair_opposite` の電気量を $+2\ \mathrm{nC}$ と $-1\ \mathrm{nC}$ に変えて、図を描き直してみましょう。$V=0$ の線はどうなるでしょうか。$-$ の電荷のほうが小さいので、電気力線は、一部が遠くへ逃げていきます。

## 実例：静電気のバチッ、電子の加速

### ドアノブのバチッ

乾燥した冬に、ドアノブにさわるとバチッとなります。あれは、指と金属のすき間の空気が、強い電場でこわれて（絶縁破壊して）電気が流れる現象です。第3回「電場：電荷のまわりの空間に力の場がある」で見たように、乾いた空気の絶縁がやぶれる電場の目安は約 $3\times10^6\ \mathrm{V/m}$ です。指とドアノブのすき間が $d$ のとき、電場が一様だとして $E\approx V/d$ なので、放電が起きる電位差のめやすは $V\approx Ed$ です。

```python
E_break = 3.0e6          # 乾いた空気の絶縁破壊の電場の目安 [V/m]
for d_mm in [1.0, 3.0]:
    V_spark = E_break * d_mm * 1e-3
    print(f"すき間 {d_mm} mm：放電する電位差のめやす 約 {V_spark / 1e3:.0f} kV")
```

すき間 $1\ \mathrm{mm}$ で約 $3\,000\ \mathrm{V}$、$3\ \mathrm{mm}$ なら約 $9\,000\ \mathrm{V}$ です。つまり、バチッとなるとき、指は、ドアノブに対して数千〜1万 $\mathrm{V}$ ほどの電位になっていたことになります。それでも痛みが短くて済むのは、体にためられている電気の量（電荷）がごく小さく（多くても $1\ \mu\mathrm{C}$ ほど）、流れ出るエネルギーも数ミリジュールほどと小さいからです（電荷をためたときのエネルギーは、第8回「導体とコンデンサ、電場にたまるエネルギー」で扱います）。ただし、この見積りは目安です。すき間が $1\ \mathrm{mm}$ ほどに狭いと、空気がこわれるのに要る電場は $3\times10^6\ \mathrm{V/m}$ より大きくなることが知られています（そのぶん、上の値は少し低めの見積りです）。指先やノブの先のとがった所では電場が局所的に強くなり、湿度や形で結果は大きく変わります。

### 電子を電圧で加速する

電位差があれば、電荷は加速されます。電子（質量 $m_e$、電気量 $-e$）を、電位差 $V$ のあいだで、静止状態から加速します。電子の電気量は負なので、電子は電位の**高い**ほうへ引かれ、そちらへ動くと位置エネルギー $(-e)V$ が下がります。静電気力は保存力なので、力学的エネルギー保存（教材2 第10回「位置エネルギーとエネルギーの保存」）から、位置エネルギーの減少 $eV$ が運動エネルギーになります。

$$eV=\tfrac12 m_e v^2\quad\Rightarrow\quad v=\sqrt{\frac{2eV}{m_e}}$$

```python
m_e = const.m_e   # 電子の質量 [kg]
c = const.c       # 光速 [m/s]

for V_acc in [100.0, 1.0e4]:
    v = np.sqrt(2 * e * V_acc / m_e)
    # 相対論の補正（光速に近づくときの正しい式）：全エネルギー γ m c^2 = m c^2 + eV から
    gamma = 1 + e * V_acc / (m_e * c**2)
    v_rel = c * np.sqrt(1 - 1 / gamma**2)
    print(f"{V_acc:8.1f} V で加速：v = {v:.3e} m/s（光速の {v / c * 100:.1f} %）、"
          f"相対論の補正をすると {v_rel:.3e} m/s")
```

$100\ \mathrm{V}$ で加速した電子は、光速の約 $2\ \%$ の速さ（秒速約 $6\,000\ \mathrm{km}$）になります。このくらいなら、力学の式でほぼ合っています。$10\,000\ \mathrm{V}$ だと、力学の式では光速の約 $20\ \%$ になり、相対論の補正（わずかですが差が出る）が必要になってきます。昔のブラウン管テレビや、電子顕微鏡は、この電位差による加速の仕掛けを使っています。$1\ \mathrm{eV}$ というエネルギーの単位は、原子や電子の世界の話では、ジュールよりずっと使いやすい大きさです。

### やってみよう

`for V_acc in [100.0, 1.0e4]:` のリストに $1.5$（乾電池 $1$ 本ぶんの $1.5\ \mathrm{V}$）を加えて、電子の速さを求めてみましょう。真空の中で $1.5\ \mathrm{V}$ の電位差を通り抜けた電子は、この速さになります。いっぽう、導線の中で電子がそろって進む平均の速さ（ドリフト速度）は、ふつうの電流では毎秒 $1\ \mathrm{mm}$ に満たないほど遅いことが知られています。導線の中の電子は、熱で揺れる原子の並びや不純物にくり返し散らされて向きを変え、電場から得たエネルギーを熱として渡してしまうからです（第9回「電流と抵抗、回路の決まり（オームの法則とキルヒホッフの法則）」で電流を扱います）。

## 例題

### 例題1

容量 $2000\ \mathrm{mAh}$（ミリアンペア時）、電圧 $1.5\ \mathrm{V}$ の乾電池があるとします（容量は仮の値です。$1\ \mathrm{mAh}=10^{-3}\ \mathrm{A}\times3600\ \mathrm{s}=3.6\ \mathrm{C}$）。この電池が、電池の電圧のまま、最後まで電荷を運べるとして、運べる電気量は何 $\mathrm{C}$、取り出せるエネルギーは何 $\mathrm{J}$ でしょうか。また、消費電力 $0.1\ \mathrm{W}$ の LED を、このエネルギーでおよそ何時間つけられるでしょうか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。電圧が $V$ の電池が電気量 $Q$ を運ぶとき、取り出せるエネルギーは、電位の定義からどう書けますか」

### 例題2

原点にある点電荷 $q=+2.0\ \mathrm{nC}$ について、原点から $0.10\ \mathrm{m}$ の点と $0.30\ \mathrm{m}$ の点の電位 $V$ を求め、その電位差 $\Delta V$ を出してください。また、$+1.0\ \mathrm{nC}$ の試験電荷を $0.30\ \mathrm{m}$ の点から $0.10\ \mathrm{m}$ の点まで、外からゆっくり動かすときの、外力のする仕事を求めましょう。さらに、SymPy で $V(r)$ を $r$ で微分して、$r=0.10\ \mathrm{m}$ での電場の大きさ（$E=-dV/dr$）を求め、$kq/r^2$ と比べてください。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。$+$ の電荷に近づける向きに試験電荷を動かすとき、外力のする仕事の符号は、なぜ正になりますか」

### 例題3

$x$ 軸上の $x=-0.10\ \mathrm{m}$ と $x=+0.10\ \mathrm{m}$ に、$+1.0\ \mathrm{nC}$ の点電荷を1つずつ置きます（平面内で考えます）。SymPy で電位 $V(x,y)$ を書き、勾配から電場 $\vec E=-\nabla V$ を出してください。原点での電場と電位を求め、「電場が $0$ でも、電位は $0$ とは限らない」ことを確かめましょう。また、原点のまわりで、$x$ 方向に動くときと $y$ 方向に動くときで、電位が増えるか減るか（$V$ の2階微分の符号）を調べてください。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。SymPy で、2つの電荷の電位を足した式 $V(x,y)$ を作ったあと、偏微分 `sp.diff(V, x)` で電場の $x$ 成分を出すには、どう書けばよいですか」

### 例題4

原点に $q=+1.0\ \mathrm{nC}$ の点電荷があります。点 A $(0.10,\ 0)\ \mathrm{m}$ から点 B $(0,\ 0.30)\ \mathrm{m}$ まで、次の2つの道筋で線積分 $-\int\vec E\cdot d\vec l$ を数値で計算し、$kq/r_B-kq/r_A$ と比べてください。道筋 (a) は A から B へまっすぐ。道筋 (b) は、原点を中心とする半径 $0.10\ \mathrm{m}$ の円弧で $(0,\ 0.10)$ まで進み、そこから $y$ 軸に沿って B までです。(b) では、円弧の部分と $y$ 軸に沿った部分の線積分を別々に出して、円弧の部分がなぜその値になるのかを言ってみましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。原点を中心とする円弧に沿って動くとき、点電荷の電場と動く向き $d\vec l$ の内積は、どうなりますか」

## この回のポイント

- 電位 $V=U/q$ は「$1\ \mathrm{C}$ あたりの位置エネルギー」で、単位は $\mathrm{V}=\mathrm{J/C}$。電圧は2点の電位の差で、電荷を動かす仕事で決まる。静電場（電荷が動かない）は保存力なので、仕事は道筋によらず、位置エネルギーが決まる。電位の値は基準の取り方で変わり、点電荷では無限遠を $0\ \mathrm{V}$ とする約束で $V=kq/r$（大事なのは差）
- 線積分 $\int\vec F\cdot d\vec l$ は、道筋に沿って内積を足すこと。電位差は $V(\mathrm B)-V(\mathrm A)=-\int_{\mathrm A}^{\mathrm B}\vec E\cdot d\vec l$。電位は、電場と違って向きのない数なので、複数の電荷の分を足し算するだけで求まる
- 勾配 $\nabla V$ は、$V$ がいちばん急に増える向きと傾きを表すベクトルで、等電位の面に垂直。電場は $\vec E=-\nabla V$（電位の坂を下る向き）で、等電位線と電気力線は直角に交わる。$eV$ のエネルギー（$1\ \mathrm{eV}=1.602\times10^{-19}\ \mathrm{J}$）で、電子が加速される

## 解答

### 例題1の解答

```python
capacity_mAh = 2000.0
Q_total = capacity_mAh * 3.6            # 運べる電気量 [C]（1 mAh = 3.6 C）
energy = 1.5 * Q_total                  # 取り出せるエネルギー [J]（U = qV）
hours = energy / 0.1 / 3600             # 0.1 W の LED をつけられる時間 [h]
print(f"電気量：{Q_total:.0f} C、エネルギー：{energy:.0f} J、LED：{hours:.1f} 時間")
```

運べる電気量は $2000\times3.6=7200\ \mathrm{C}$。電位の定義 $V=U/q$ から $U=qV=7200\ \mathrm{C}\times1.5\ \mathrm{V}=10\,800\ \mathrm{J}$ です。$0.1\ \mathrm{W}=0.1\ \mathrm{J/s}$ の LED なら、$10\,800/0.1=108\,000\ \mathrm{s}$、つまり約 $30$ 時間です（実際の電池は、使うにつれて電圧が下がるので、これより短くなります）。

### 例題2の解答

```python
q2 = 2.0e-9
V_near = k * q2 / 0.10
V_far = k * q2 / 0.30
print(f"V(0.10 m) = {V_near:.1f} V、V(0.30 m) = {V_far:.1f} V、ΔV = {V_near - V_far:.1f} V")
print(f"外力のする仕事 W = q ΔV = {1.0e-9 * (V_near - V_far):.2e} J")

r_s, q_sym = sp.symbols("r q", positive=True)
V_sym = k_s * q_sym / r_s
E_sym = -sp.diff(V_sym, r_s)
E_val = float(E_sym.subs({k_s: k, q_sym: q2, r_s: 0.10}))
print(f"-dV/dr = {E_val:.1f} V/m、kq/r^2 = {k * q2 / 0.10**2:.1f} N/C")
```

$V(0.10\ \mathrm{m})\approx180\ \mathrm{V}$、$V(0.30\ \mathrm{m})\approx60\ \mathrm{V}$ で、$\Delta V\approx120\ \mathrm{V}$ です。外力のする仕事は $q\,\Delta V=1.0\ \mathrm{nC}\times120\ \mathrm{V}=1.2\times10^{-7}\ \mathrm{J}$ で、正です。近づけるときは、反発する電場に逆らって押すので、外力は正の仕事をして、その分が位置エネルギーとして増えます。$-dV/dr$ は約 $1800\ \mathrm{V/m}$ で、$kq/r^2\approx1800\ \mathrm{N/C}$ と一致します。

### 例題3の解答

```python
a_, q3 = sp.symbols("a q3", positive=True)
V2 = k_s * q3 / sp.sqrt((x - a_)**2 + y**2) + k_s * q3 / sp.sqrt((x + a_)**2 + y**2)
Ex = -sp.diff(V2, x)
Ey = -sp.diff(V2, y)
origin = {x: 0, y: 0}
print("原点での E =", (sp.simplify(Ex.subs(origin)), sp.simplify(Ey.subs(origin))))
print("原点での V =", sp.simplify(V2.subs(origin)))
print("∂²V/∂x² =", sp.simplify(sp.diff(V2, x, 2).subs(origin)))
print("∂²V/∂y² =", sp.simplify(sp.diff(V2, y, 2).subs(origin)))

V_val = V2.subs({k_s: k, q3: 1.0e-9, a_: 0.10}).subs(origin)
print(f"数値：V(原点) = {float(V_val):.1f} V")
```

原点では、$\vec E=(0,\ 0)$ です（左右の電荷の電場が打ち消し合うため）。いっぽう電位は $2kq/a\approx180\ \mathrm{V}$ で、$0$ ではありません。電場は電位の**傾き**で決まり、電位の**値**そのものではないからです（基準を変えれば、電位の値は全体にずれますが、傾きは変わりません）。2階微分は、$x$ 方向では正、$y$ 方向では負です。つまり原点は、$x$ 方向（電荷のほうへ向かう方向）にずれると電位が上がり（谷）、$y$ 方向にずれると電位が下がる（山）、鞍のような形の点です。$+$ の試験電荷は、原点でつりあっても、$y$ 方向にずれると $V$ の低いほうへ（原点から遠ざかる向きへ）押し出されます。

### 例題4の解答

```python
q4 = 1.0e-9
def E4(p):
    return E_point(p, q4, (0.0, 0.0))

A4, B4 = (0.10, 0.0), (0.0, 0.30)
dV_exact = k * q4 / 0.30 - k * q4 / 0.10

# (a) まっすぐ
dV_a = -line_integral(E4, straight(A4, B4))

# (b) 円弧（半径 0.10 m、(0.10, 0) → (0, 0.10)）、そのあと y 軸に沿って (0, 0.10) → (0, 0.30)
ang4 = np.linspace(0.0, np.pi / 2, 4001)
arc4 = np.column_stack([0.10 * np.cos(ang4), 0.10 * np.sin(ang4)])
along_y = straight((0.0, 0.10), B4)
dV_arc = -line_integral(E4, arc4)
dV_y = -line_integral(E4, along_y)

print(f"kq/r_B - kq/r_A = {dV_exact:.3f} V")
print(f"(a) まっすぐ：{dV_a:.3f} V")
print(f"(b) 円弧：{dV_arc:.2e} V、y 軸に沿って：{dV_y:.3f} V、合計：{dV_arc + dV_y:.3f} V")
```

どちらの道筋でも、$V(\mathrm B)-V(\mathrm A)\approx-60\ \mathrm{V}$ で、$kq/r_B-kq/r_A$ と一致します。(b) の円弧の部分は、ほぼ $0$ です。円弧は原点を中心とする円なので、動く向き $d\vec l$ は、いつも電場（中心から外向き）と直角で、内積 $\vec E\cdot d\vec l=0$ だからです。等電位線に沿って動くとき、電場は仕事をしません。仕事をするのは、半径が変わる部分（$y$ 軸に沿った部分）だけで、その値は $kq/r_B-kq/r_{A}$ に等しくなります。

次の回：第8回「導体とコンデンサ、電場にたまるエネルギー」
