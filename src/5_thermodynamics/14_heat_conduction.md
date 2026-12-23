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

# 教材5「熱力学」第14回　熱が伝わる速さ（熱伝導）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/5_thermodynamics/14_heat_conduction.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

## この回でできるようになること

- 熱の伝わり方（伝導・対流・放射）を区別し、フーリエの法則 $q = -k\,\mathrm{d}T/\mathrm{d}x$ と熱伝導率 $k$（単位 $\mathrm{W/(m\,K)}$）から、壁や窓を通る熱 $P = kA\Delta T/L$ を計算できる。熱抵抗が直列では足し算になることを使って、二重窓や断熱材を入れた壁の熱の逃げ方を数で比べられる
- 薄い切片のエネルギーの出入りから**熱伝導方程式** $\partial T/\partial t = \alpha\,\partial^2 T/\partial x^2$（$\alpha = k/(\rho c)$）を導き、差分法（陽解法）で解いて温度の広がりをグラフとアニメーションで見られる。$\alpha\Delta t/\Delta x^2 \le 1/2$ を破ると解が暴れることと、刻みを細かくすると真の解に近づくことを、数で確かめられる
- 熱の広がる距離が $\sqrt{\alpha t}$ に比例すること（拡散）から、金属のスプーンが熱くなる時間、冬の朝の床の冷たさの違い、土の中の温度の年変化、ステーキの焼け方を見積もれる

## 先に済ませておく回

この教材の第2回「温度と熱、熱がつりあうとき」（$Q = mc\Delta T$、ニュートンの冷却の法則を使います）、第11回「数学：変数が2つ以上の関数と偏微分」（$\partial T/\partial t$ や $\partial^2 T/\partial x^2$ の読み方を使います）。第10回「エントロピー」と第13回「水が氷や水蒸気になる（相転移）」は、1か所ずつ出てきます（読んであると楽です）。

## 冬の朝の床、窓、地面

次の3つの疑問を、この回で数にします。

1. 冬の朝、同じ温度の床なのに、金属の板は、木の板よりずっと冷たく感じる。なぜか
2. 二重窓は、ガラスを2枚にしただけなのに、なぜあんなに熱が逃げにくいのか
3. 地下室や洞窟は、夏は涼しく冬は暖かい。地面は、なぜ温度が変わりにくいのか

第2回「温度と熱、熱がつりあうとき」では、2つの物のあいだを移る熱を $P = h(T_1 - T_2)$ と書き、$h$ は「例として決めた」値でした。そして「熱の伝わる速さは、第14回で改めて扱います」と書きました。この回が、その第14回です。$h$ が何で決まるか（材料と形）、熱が物の**中**をどう伝わって温度の分布がどう変わっていくかを調べます。

## 熱の伝わり方は3つ

熱が、温度の高い所から低い所へ移る道すじは、大きく3つに分けられます。

| 伝わり方 | 何が熱を運ぶか | 身近な例 |
|---|---|---|
| **伝導** | 物質は動かず、温度の高い所の分子の激しい運動が、衝突や振動で隣へ伝わる（金属では自由電子も運ぶ） | 熱い鍋の取っ手、スプーン |
| **対流** | 空気や水が**動いて**、熱を持っていく | エアコンの温風、お湯を沸かすときの水の動き |
| **放射** | 電磁波（赤外線など）。**間に物質が無くても**伝わる | 太陽の熱、ストーブの前の暖かさ |

この回の主役は**伝導**です。対流は、流れそのものの計算が必要なので、この教材では扱いません。ただし、断熱材が何をしているかには、対流が関わります（あとで出ます）。放射は、最後に一言だけ触れます。

## フーリエの法則と、熱伝導率

棒や壁の中を熱が伝わるとき、通る熱の量は、温度が場所とともにどれだけ急に変わるか（温度の傾き）に比例します。位置 $x$ の温度を $T(x)$ として、

$$q = -k\,\frac{\mathrm{d}T}{\mathrm{d}x}$$

これを**フーリエの法則**といいます。$q$ は**熱流束**で、単位時間に、$x$ の向きに垂直な単位面積を通って、$x$ の正の向きに流れる熱です（単位 $\mathrm{W/m^2}$）。$k$ は**熱伝導率**で、物質ごとに決まる値です。マイナスは、熱が温度の**高い方から低い方**へ流れることを表します。$x$ とともに温度が下がる（$\mathrm{d}T/\mathrm{d}x < 0$）と、$q > 0$ です。第9回「ひとりでには元に戻らない（熱力学第2法則）」で見た向きと同じです。

単位を確かめます。$q$ が $\mathrm{W/m^2}$、$\mathrm{d}T/\mathrm{d}x$ が $\mathrm{K/m}$ なので、$k = -q/(\mathrm{d}T/\mathrm{d}x)$ の単位は $\mathrm{(W/m^2)/(K/m)} = \mathrm{W/(m\,K)}$ です。「厚さ $1\ \mathrm{m}$ で温度差が $1\ \mathrm{K}$ あるとき、$1\ \mathrm{m^2}$ を毎秒何 J の熱が通るか」を表します。

この法則は、(1) 温度の変わり方がなだらか（物の大きさが、分子が衝突するあいだの距離、空気で約 $0.07\ \mathrm{\mu m}$ より十分大きい）、(2) 向きによって性質が変わらない物質（木のように、木目の向きで $k$ が違う物は、向きごとに別の $k$ が要ります）、のときに成り立つ近似です。また、$k$ は温度や湿り具合でも少し変わりますが、この回では一定とみなします。

いろいろな物の $k$ を、表にしてみましょう。あとの計算で使うので、密度 $\rho$ と比熱 $c$ も一緒に置きます。

```python
!pip install matplotlib-fontja
```

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib_fontja
import sympy as sp
from matplotlib.animation import FuncAnimation
from IPython.display import HTML
from scipy.constants import Stefan_Boltzmann       # シュテファン・ボルツマン定数 [W/(m^2 K^4)]
from scipy.special import erfc, erfcinv            # 誤差関数の仲間（あとで使う）
```

```python
# 常温（20 ℃ 前後）の概数。物性表（理科年表など）や、建築で使う断熱材の表の値
# 名前: (k [W/(m K)], ρ [kg/m^3], c [J/(kg K)])
materials = {
    "銅": (400.0, 8960.0, 385.0),
    "アルミ": (237.0, 2700.0, 897.0),
    "鉄": (80.0, 7870.0, 450.0),
    "ステンレス": (16.0, 8000.0, 500.0),
    "ガラス": (1.0, 2500.0, 840.0),
    "水": (0.60, 1000.0, 4180.0),
    "木": (0.12, 500.0, 1700.0),
    "グラスウール": (0.040, 20.0, 840.0),
    "空気": (0.026, 1.2, 1005.0),
}

print("物          k [W/(m K)]   ρ [kg/m^3]   c [J/(kg K)]   α = k/(ρc) [m^2/s]")
for name, (k, rho, c) in materials.items():
    print(f"{name:<8}  {k:>9.3f}   {rho:>10.1f}   {c:>10.0f}   {k / (rho * c):>14.2e}")
```

ここの $\alpha = k/(\rho c)$ は、あとで出てくる量で、今は気にしなくて構いません。

表を読みましょう。

- 金属は、$k$ が大きい（銅で約 $400$）。電気をよく通すのと同じ理由で、自由電子が熱も運ぶからです
- ガラスの $k \approx 1$ は、木（$\approx 0.12$）の約 $8$ 倍、銅の約 $400$ 分の1です
- 空気は、$k \approx 0.026$ で、一番小さい。銅の約 $1.5$ 万分の1です。断熱材（グラスウール、$k \approx 0.04$）は、空気にとても近い値です。繊維のすきまに**空気を閉じ込めて、動かないようにした**物だからです。空気が動けば、対流で熱が運ばれてしまいます
- 木は、水より $k$ が小さい。木の中には、細かい空洞があって、空気が入っているからです

## 平らな壁を通る熱と、熱抵抗

厚さ $L$、面積 $A$ の平らな壁があって、両面の温度が $T_\mathrm{h}$（高い方）と $T_\mathrm{c}$（低い方）で、**時間がたっても変わらない**（**定常**）とします。壁の中の温度は、どうなるでしょうか。

定常なら、どの深さの面を通る熱も同じ $P$ です（違うと、その間に熱がたまって、温度が変わってしまいます。第5回「熱もエネルギー（熱力学第1法則）と、気体の温まりにくさ（比熱）」の、エネルギー保存です）。$P = qA$ なので $q$ が一定、フーリエの法則から $\mathrm{d}T/\mathrm{d}x$ も一定です。つまり、**温度は壁の中を直線的に下がります**。$\mathrm{d}T/\mathrm{d}x = -(T_\mathrm{h} - T_\mathrm{c})/L$ なので、

$$P = kA\,\frac{T_\mathrm{h} - T_\mathrm{c}}{L} = \frac{kA\,\Delta T}{L}$$

です。単位は $\mathrm{W/(m\,K)\cdot m^2\cdot K / m} = \mathrm{W}$ で、合っています。

第2回の $P = h(T_1 - T_2)$ と比べると、$h = kA/L$ です。つまり、**壁の熱の通しやすさ $h$ は、材料（$k$）が良く通し、面積 $A$ が広く、壁が薄いほど大きい**。第2回の例の $h = 0.5\ \mathrm{W/K}$ は、たとえば $k = 1.0$（ガラス）、$A = 0.01\ \mathrm{m^2}$、$L = 2\ \mathrm{cm}$ の壁にあたります。

逆数を取って、

$$R_\mathrm{th} = \frac{L}{kA} \quad[\mathrm{K/W}],\qquad P = \frac{\Delta T}{R_\mathrm{th}}$$

を**熱抵抗**といいます。電気回路の $I = V/R$ と同じ形で、温度差が電圧、熱 $P$ が電流にあたります。面積 $1\ \mathrm{m^2}$ あたりにした $R = L/k$（単位 $\mathrm{m^2\,K/W}$）も、建築でよく使います。

何枚かの層を**直列**に重ねるとき、各層を通る熱 $P$ は同じです。層ごとの温度差は $\Delta T_i = P R_i$ で、それを全部足したものが全体の温度差なので、

$$\Delta T = P\sum_i R_i \quad\Longrightarrow\quad R_\text{全体} = R_1 + R_2 + \cdots$$

と、**熱抵抗は足し算**になります（電気抵抗の直列と同じです）。

### 窓を通って逃げる熱

面積 $1.5\ \mathrm{m^2}$ の窓で、室内 $20\ ^\circ\mathrm{C}$、外 $0\ ^\circ\mathrm{C}$ のときを比べます。単板ガラス（厚さ $3\ \mathrm{mm}$）と、二重窓（ガラス $3\ \mathrm{mm}$ 2枚のあいだに、厚さ $6\ \mathrm{mm}$ の空気層）です。

もう1つ、気をつけることがあります。ガラスの表面のすぐ近くには、動きの遅い空気の薄い層があって、これも熱を通しにくくします（表面と空気のあいだの対流と、まわりとの放射を合わせた効果です）。建築の断熱計算では、これを表面の熱抵抗（**熱伝達抵抗**ともいいます）として、室内側 $0.11\ \mathrm{m^2\,K/W}$、外側 $0.04\ \mathrm{m^2\,K/W}$（外は風があるので小さい）くらいの概数を使います。

```python
R_in, R_out = 0.11, 0.04          # 表面の熱抵抗 [m^2 K/W]（建築の計算で使う概数）

def layers_R(layers):
    """layers は (厚さ [m], k [W/(m K)]) のリスト。直列の熱抵抗 [m^2 K/W]（面積 1 m^2 あたり）"""
    return sum(L / k for L, k in layers)

area, t_in, t_out = 1.5, 20.0, 0.0            # 面積 [m^2]、室内・外の温度 [℃]
k_glass, k_air = 1.0, 0.026
single = [(0.003, k_glass)]
double = [(0.003, k_glass), (0.006, k_air), (0.003, k_glass)]

for name, layers in [("単板", single), ("二重窓", double)]:
    R_glass = layers_R(layers)                # ガラスと空気層だけ
    R_total = R_in + R_glass + R_out          # 表面の抵抗も足す
    P = area * (t_in - t_out) / R_total       # 逃げる熱 [W]
    t_surface = t_in - (P / area) * R_in      # 室内側のガラスの表面温度 [℃]
    print(f"{name}: ガラスと空気層の R = {R_glass:.3f}、全体 R = {R_total:.3f} m^2 K/W、"
          f"P = {P:.0f} W、室内側の表面 {t_surface:.1f} ℃")
```

結果を読みましょう。

- ガラスと空気層だけを見ると、二重窓の $R$ は単板の約 $80$ 倍です。空気層（$k = 0.026$）の抵抗が、ガラス（$k = 1.0$）の薄い層より、ずっと大きいからです
- ところが、表面の抵抗を足すと、全体の $R$ は約 $2.5$ 倍にしかなりません。熱が逃げる量は、約 $200\ \mathrm{W}$ が約 $80\ \mathrm{W}$ になります。単板では、表面の抵抗（$0.15$）のほうが、ガラス（$0.003$）よりずっと大きいのです。直列の足し算では、**一番大きい抵抗が全体を決めます**
- 室内側の表面の温度は、単板で約 $6\ ^\circ\mathrm{C}$、二重窓で約 $14\ ^\circ\mathrm{C}$ です。第13回「水が氷や水蒸気になる（相転移）」の考え方で、室温 $20\ ^\circ\mathrm{C}$、湿度 $60\ \%$ の部屋の露点は約 $12\ ^\circ\mathrm{C}$（水蒸気が水になり始める温度）なので、単板の窓は露点よりずっと低く、水滴がつきます（結露）。二重窓は露点より高いので、つきにくいと分かります。窓ガラスの結露は、この熱の流れの計算から出てくるのです

ただし、上の二重窓の値は、空気層が**伝導だけ**で熱を通すとした見積もりです。実際には、向かい合う2枚のガラスのあいだで、赤外線の放射でも熱が行き来します（最後の節の放射です）。ふつうのガラスでは、$6\ \mathrm{mm}$ の空気層の放射の分は、伝導の分と同じくらいあります。これを入れると、二重窓の熱の逃げは約 $110\ \mathrm{W}$、室内側の表面は約 $12\ ^\circ\mathrm{C}$ になり、露点すれすれです（それでも、単板よりずっと良い）。ガラスの面に、赤外線を出しにくい薄い膜を付けた「Low-E ガラス」は、この放射の分を減らす工夫です。また、空気層が厚すぎる（目安として十数 $\mathrm{mm}$ より厚い）と、空気が中で動いて対流が起こり、熱が余分に運ばれます。

### 断熱材を入れた壁

次は、壁です。外壁 $10\ \mathrm{m^2}$（窓なし）、室内 $20\ ^\circ\mathrm{C}$、外 $0\ ^\circ\mathrm{C}$。内側から、石膏ボード（厚さ $12\ \mathrm{mm}$、$k = 0.22$）、グラスウール（厚さ $100\ \mathrm{mm}$、$k = 0.040$）、合板（厚さ $12\ \mathrm{mm}$、$k = 0.16$）です。断熱材が無い場合は、石膏ボードと合板だけ（中の空洞は、空気が動いて対流で熱を運ぶので、数えない）とします。値は、建築材料の表の概数で、柱のところを熱が通りやすいこと（熱橋）は無視しています。

```python
area_wall, dT_wall = 10.0, 20.0
board, plywood = (0.012, 0.22), (0.012, 0.16)
wool = (0.100, 0.040)

for name, layers in [("断熱材なし", [board, plywood]), ("グラスウール 100 mm", [board, wool, plywood])]:
    R_total = R_in + layers_R(layers) + R_out
    P = area_wall * dT_wall / R_total
    print(f"{name}: R = {R_total:.2f} m^2 K/W、P = {P:.0f} W")

# 熱が高温側から低温側へ移ると、エントロピーが増える（第10回）
T_hot, T_cold = 293.15, 273.15                # [K]
dSdt = P * (1 / T_cold - 1 / T_hot)           # 断熱材ありの壁の、エントロピーの増える速さ [W/K]
print(f"壁の中で、エントロピーは毎秒 {dSdt:.4f} J/K ずつ増えている")
```

断熱材を入れると、熱の逃げは約 $10$ 分の1です。グラスウール $100\ \mathrm{mm}$ の抵抗（$0.100/0.040 = 2.5$）が、ほかの層の合計（約 $0.28$）よりずっと大きいからです。

最後の行は、第10回「エントロピー」との関係です。熱 $P$ が、温度 $T_\mathrm{h}$ の所から出て、$T_\mathrm{c}$ の所に入ると、エントロピーは、出る側で $P/T_\mathrm{h}$ ずつ減り、入る側で $P/T_\mathrm{c}$ ずつ増えます。差し引きで $P(1/T_\mathrm{c} - 1/T_\mathrm{h}) > 0$ ずつ増え続けます。熱が伝わるのは、**元に戻らない（不可逆な）変化**です。

### やってみよう

`wool` の厚さ $0.100$ を $0.050$ や $0.200$ に変えると、熱の逃げはどうなるでしょうか。厚さを2倍にしても、熱が半分にならない理由を、`R_in`、`R_out` と合わせて考えましょう。また、窓の空気層を $6\ \mathrm{mm}$ から $12\ \mathrm{mm}$ に変えると、二重窓の熱の逃げはどう変わるでしょうか（空気層の放射と対流を入れていない値であることを、覚えておきましょう）。

## 熱伝導方程式：温度が場所と時間で変わるとき

ここまでは、時間がたっても変わらない（定常な）場合でした。次は、熱い物を触ったとき、温度が**少しずつ広がっていく**様子、つまり温度 $T$ が場所 $x$ と時間 $t$ の両方で変わる場合を調べます。

細い棒を考えます。断面積 $A$、側面からは熱が逃げず、棒の向きに熱が流れるだけとします。位置 $x$ と $x + \Delta x$ のあいだの薄い切片（体積 $A\Delta x$、質量 $\rho A\Delta x$）の、エネルギーの出入りを数えます。時間 $\Delta t$ のあいだに、

- 左から入る熱：$q(x)\,A\,\Delta t$
- 右から出る熱：$q(x + \Delta x)\,A\,\Delta t$
- 切片の温度が $\Delta T$ だけ上がるのに要る熱：$\rho A\Delta x\cdot c\,\Delta T$（第2回「温度と熱、熱がつりあうとき」の $Q = mc\Delta T$。固体や液体は、温めても体積がほとんど変わらないので、膨らむ仕事は無視します）

エネルギー保存（第5回）から、入った熱から出た熱を引いたものが、切片にたまります。

$$\rho c\,A\Delta x\,\Delta T = \bigl[q(x) - q(x + \Delta x)\bigr]A\,\Delta t$$

両辺を $A\Delta x\Delta t$ で割って、$\Delta x \to 0$、$\Delta t \to 0$ にすると、$\Delta T/\Delta t$ は、$x$ を止めて $t$ だけで微分した $\partial T/\partial t$ に、$[q(x) - q(x+\Delta x)]/\Delta x$ は $-\partial q/\partial x$ になります（第11回「数学：変数が2つ以上の関数と偏微分」の偏微分です）。

$$\rho c\,\frac{\partial T}{\partial t} = -\frac{\partial q}{\partial x}$$

ここにフーリエの法則 $q = -k\,\partial T/\partial x$ を入れ、$k$ を一定とすると、

$$\frac{\partial T}{\partial t} = \alpha\,\frac{\partial^2 T}{\partial x^2},\qquad \alpha = \frac{k}{\rho c}$$

となります。これが**熱伝導方程式**です。$\alpha$ を**熱拡散率**といいます。単位は、$\mathrm{W/(m\,K)}\big/\bigl(\mathrm{kg/m^3\cdot J/(kg\,K)}\bigr) = \mathrm{m^2/s}$ です。両辺の単位は、$\partial T/\partial t$ が $\mathrm{K/s}$、$\alpha\,\partial^2T/\partial x^2$ が $\mathrm{m^2/s\cdot K/m^2} = \mathrm{K/s}$ で、そろっています。

式が言っていることを、ことばで読みましょう。$\partial^2 T/\partial x^2$ は、温度のグラフの**曲がり具合**です。

- 温度のグラフが上に凸（山）の所は $\partial^2T/\partial x^2 < 0$ で、$\partial T/\partial t < 0$、つまり温度が**下がる**。両側から逃げる熱のほうが、入る熱より多いからです
- 下に凸（谷）の所は温度が**上がる**
- 直線の所は $\partial^2 T/\partial x^2 = 0$ で、温度は変わらない。さきほどの、壁の中の直線の温度分布は、時間がたっても変わらない状態でした

$\alpha$ は、$k$ が大きいほど（熱がよく通り）、$\rho c$ が小さいほど（温めるのに要る熱が小さく）、大きくなります。**温度の変化が伝わる速さ**を決める量です。表にあるとおり、銅は約 $1\times10^{-4}\ \mathrm{m^2/s}$、木は約 $1.4\times10^{-7}\ \mathrm{m^2/s}$ で、約 $800$ 倍違います。

### ニュートンの冷却の法則との関係

第2回の「ニュートンの冷却の法則」は、物の中の温度は**どこでも同じ**として、まわりとの温度差だけで冷める速さを決める式でした。これは、熱が物の中をならす時間が、表面から逃げる時間より、ずっと短いときの近似です。たとえば、半径 $4\ \mathrm{cm}$ の水のかたまりの中を、熱が**伝導だけで**伝わってならす時間は、あとで見る目安 $L^2/\alpha$ で約 $(0.04\ \mathrm{m})^2/(1.4\times10^{-7}\ \mathrm{m^2/s}) \approx 1\times10^4\ \mathrm{s}$（約3時間）です。コーヒーが、実際にはずっと速く一様になるのは、対流で水がかき混ざるからです。

2つの時間の比は、物の大きさ $L$、熱伝導率 $k$、表面から熱が逃げる速さを表す係数 $h_\mathrm{s}$（面積あたり、単位 $\mathrm{W/(m^2\,K)}$。第2回の $h$ は物全体の値で単位 $\mathrm{W/K}$ なので、別の量です）を使って、

$$\frac{\text{中をならす時間}}{\text{表面から逃げる時間}} \sim \frac{L^2/\alpha}{\rho c L/h_\mathrm{s}} = \frac{h_\mathrm{s} L}{k}$$

と書けます。これを**ビオ数**といいます。目安として $0.1$ より小さければ、中の温度は一様とみなせて、ニュートンの冷却の法則が使えます。たとえば、空気中で冷める小さな金属の球（$k$ が大きい）は、ビオ数がとても小さく、よく当てはまります。

### 解が式を満たすことを、SymPy で確かめる

この方程式の解の1つに、棒の1点の熱が広がっていく様子を表す、次の式があります（第11回の偏微分に慣れる意味も込めて、SymPy で確かめます）。

$$T(x, t) = \frac{1}{\sqrt{4\pi\alpha t}}\exp\!\left(-\frac{x^2}{4\alpha t}\right)\quad(t > 0)$$

```python
x_s = sp.symbols("x", real=True)
t_s, alpha_s = sp.symbols("t alpha", positive=True)
T_sol = 1 / sp.sqrt(4 * sp.pi * alpha_s * t_s) * sp.exp(-x_s**2 / (4 * alpha_s * t_s))

residual = sp.simplify(sp.diff(T_sol, t_s) - alpha_s * sp.diff(T_sol, x_s, 2))
print("∂T/∂t - α ∂²T/∂x² =", residual)
print("全体の積分 =", sp.integrate(T_sol, (x_s, -sp.oo, sp.oo)))
```

$0$ になるので、この式は熱伝導方程式を満たしています。積分が $1$ で時間によらないのは、熱の総量が保たれていること（エネルギー保存）を表します。この式は、中心が $x = 0$ で、釣り鐘型（ガウス型、標準偏差が $\sigma = \sqrt{2\alpha t}$）の山で、時間がたつほど低く、幅広くなっていきます。**幅は $\sqrt{t}$ に比例して広がります**。あとで数値でも確かめます。

## 差分法で解いてみる

熱伝導方程式は、まわりの条件が複雑だと、式の形では解けません。そこで、第2回の冷却で使ったオイラー法と同じ考えで、**数値で**解きます。棒を、間隔 $\Delta x$ の点 $x_i = i\Delta x$ に分け、時間も、刻み $\Delta t$ ごとの時刻 $t_n = n\Delta t$ に分けて、$T_i^n$ を求めます。

- 時間の微分は、$\dfrac{\partial T}{\partial t} \approx \dfrac{T_i^{n+1} - T_i^n}{\Delta t}$（第2回のオイラー法です）
- 場所の2階微分は、$\dfrac{\partial^2 T}{\partial x^2} \approx \dfrac{T_{i+1}^n - 2T_i^n + T_{i-1}^n}{\Delta x^2}$（点 $i$ の温度が、両隣の平均より低ければ「谷」なので、正の値になる、という形です）

これを方程式に入れて整理すると、

$$T_i^{n+1} = T_i^n + r\,\bigl(T_{i+1}^n - 2T_i^n + T_{i-1}^n\bigr),\qquad r = \frac{\alpha\,\Delta t}{\Delta x^2}$$

です。今の値だけから、次の時刻の値が直接出る（**陽解法**）ので、書くのは簡単です。$r$ は無次元（単位の無い数）です。

```python
def solve_heat(T_init, alpha, dx, dt, n_steps, save_every=1):
    """1次元の熱伝導方程式を、陽的な差分で n_steps 回進める。両端の温度は、はじめの値で固定。
    save_every 回ごとの温度分布を、行を時刻にした配列で返す（はじめと、最後も含む）"""
    T = T_init.copy()
    r = alpha * dt / dx**2
    history = [T.copy()]
    for step in range(1, n_steps + 1):
        T[1:-1] = T[1:-1] + r * (T[:-2] - 2 * T[1:-1] + T[2:])
        if step % save_every == 0 or step == n_steps:
            history.append(T.copy())
    return np.array(history)
```

最初の例は、長さ $10\ \mathrm{cm}$ の鉄の棒です。全体が $20\ ^\circ\mathrm{C}$ で、中央の $4\ \mathrm{cm}$ から $6\ \mathrm{cm}$ のあいだだけが $100\ ^\circ\mathrm{C}$。両端は、$20\ ^\circ\mathrm{C}$ に保ちます。鉄の $\alpha$ は表の値（$k/(\rho c) \approx 2.3\times10^{-5}\ \mathrm{m^2/s}$）です。まず $r = 0.4$ で、$150\ \mathrm{s}$ 進めます。

```python
alpha_iron = 80.0 / (7870.0 * 450.0)          # 鉄の熱拡散率 [m^2/s]
length, nx = 0.10, 51                          # 棒の長さ [m]、点の数
dx = length / (nx - 1)                         # 点の間隔 [m]（2 mm）
x = np.linspace(0, length, nx)

T_init = np.full(nx, 20.0)                     # 全体 20 ℃
T_init[np.abs(x - 0.05) <= 0.01 + 1e-9] = 100.0   # 中央の 4〜6 cm だけ 100 ℃

r = 0.4
dt = r * dx**2 / alpha_iron                    # r = α dt / dx^2 から、刻み dt [s]
t_end = 150.0
n_steps = int(round(t_end / dt))
save_every = max(1, n_steps // 60)
history = solve_heat(T_init, alpha_iron, dx, dt, n_steps, save_every)
times = np.minimum(np.arange(len(history)) * save_every, n_steps) * dt

fig, ax = plt.subplots()
for t_show in [0, 5, 20, 60, 150]:
    i = np.argmin(np.abs(times - t_show))
    ax.plot(x * 100, history[i], label=f"t = {times[i]:.0f} s")
ax.set_xlabel("位置 x [cm]")
ax.set_ylabel("温度 [℃]")
ax.legend()
plt.show()
print(f"dt = {dt:.4f} s、n_steps = {n_steps}、r = {alpha_iron * dt / dx**2:.2f}")
```

結果を読みましょう。山が低く、幅広くなって、両端の $20\ ^\circ\mathrm{C}$ のほうへ熱が逃げていきます。はじめの角ばった形は、すぐになめらかになります。

アニメーションでも見てみましょう。

```python
fig, ax = plt.subplots()
line, = ax.plot(x * 100, history[0])
ax.set_ylim(15, 105)
ax.set_xlabel("位置 x [cm]")
ax.set_ylabel("温度 [℃]")
title = ax.set_title("")

def update(i):
    line.set_ydata(history[i])
    title.set_text(f"t = {times[i]:.0f} s")
    return line, title

anim = FuncAnimation(fig, update, frames=len(history), interval=80)
plt.close(fig)
HTML(anim.to_jshtml())
```

### 刻みが大きすぎると、暴れる

この方法には、使える範囲があります。$r = \alpha\Delta t/\Delta x^2$ を $1/2$ より大きくすると、答えが暴れます。上の式を、次のように書き直してみましょう。

$$T_i^{n+1} = (1 - 2r)\,T_i^n + r\,T_{i-1}^n + r\,T_{i+1}^n$$

$r \le 1/2$ なら、3つの係数 $(1-2r)$、$r$、$r$ は、どれも $0$ 以上で、足すと $1$ です。つまり、新しい温度は、**今の3点の温度の加重平均**で、今の最高温度より高く、最低温度より低くはなりません。ところが $r > 1/2$ だと、$(1 - 2r)$ が負になって、新しい値が、元の山を行き過ぎます。行き過ぎは、次の時刻の計算でさらに増幅されます（点が1つおきに上下する波は、1回ごとに $|1 - 4r|$ 倍になるので、$r > 1/2$ で $1$ を超えます）。

つまり、**陽解法が安定なのは $\alpha\Delta t/\Delta x^2 \le 1/2$ のとき**です。場所の刻み $\Delta x$ を半分にすると、$\Delta t$ は $1/4$ にしなければなりません。実際に見てみましょう。同じ点の数で、$r$ だけを変えて、$60$ 回進めます。

```python
fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
for ax, r_value in zip(axes, [0.4, 0.5, 0.55]):
    dt_r = r_value * dx**2 / alpha_iron
    T_last = solve_heat(T_init, alpha_iron, dx, dt_r, 60)[-1]
    ax.plot(x * 100, T_last)
    ax.set_title(f"r = {r_value}（60 回後）")
    ax.set_xlabel("位置 x [cm]")
    ax.set_ylabel("温度 [℃]")
    print(f"r = {r_value}: 最低 {T_last.min():.1f} ℃、最高 {T_last.max():.1f} ℃")
plt.tight_layout()
plt.show()
```

$r = 0.4$ と $0.5$ では、温度は $20$ から $100\ ^\circ\mathrm{C}$ のあいだにおさまります。$r = 0.55$ では、わずか $60$ 回で、温度が約 $\pm18$ 万度にも振れてしまいます。物理的には、ありえない結果です。

「刻みを小さくすれば良くなる」ではなく、**刻みの組み合わせに条件がある**ことを覚えておきましょう（もっと大きな刻みで使える方法もありますが、この回では扱いません）。

### 刻みを細かくすると、答えは真の解に近づく

安定な範囲（$r = 0.4$ に固定）で、刻み $\Delta x$ を半分ずつにして、答えがどう変わるかを調べます。真の解を知っている場合で比べるために、先ほどの SymPy の解と同じ形の、釣り鐘型を初めの温度にします。初めの幅（標準偏差）を $\sigma_0 = 1\ \mathrm{cm}$、$20\ ^\circ\mathrm{C}$ からの高さを $80\ \mathrm{K}$ として、時間がたつと、

$$T(x, t) = 20 + 80\,\frac{\sigma_0}{\sqrt{\sigma_0^2 + 2\alpha t}}\exp\!\left(-\frac{x^2}{2(\sigma_0^2 + 2\alpha t)}\right)$$

になります（さきほどの解を、時間の原点をずらして使ったものです）。

```python
sigma0, amp, t_check = 0.01, 80.0, 20.0         # 初めの幅 [m]、高さ [K]、比べる時刻 [s]

def gaussian_exact(xx, t):
    s2 = sigma0**2 + 2 * alpha_iron * t          # 幅の 2 乗 [m^2]
    return 20.0 + amp * sigma0 / np.sqrt(s2) * np.exp(-xx**2 / (2 * s2))

prev_err = None
for dx_g in [4e-3, 2e-3, 1e-3, 5e-4]:
    xg = np.arange(-0.2, 0.2 + dx_g / 2, dx_g)
    dt_g = 0.4 * dx_g**2 / alpha_iron
    n_g = int(round(t_check / dt_g))
    T_num = solve_heat(gaussian_exact(xg, 0.0), alpha_iron, dx_g, dt_g, n_g, save_every=n_g)[-1]
    err = np.max(np.abs(T_num - gaussian_exact(xg, n_g * dt_g)))   # 一番大きい差 [K]
    ratio = "" if prev_err is None else f"（前の {prev_err / err:.1f} 分の1）"
    print(f"dx = {dx_g * 1e3:.1f} mm、dt = {dt_g:.4f} s、n = {n_g}: 最大の差 {err:.4f} K {ratio}")
    prev_err = err
```

$\Delta x$ を半分にすると、差が約 $1/4$ になります。ここでは $r = 0.4$ に固定したので、$\Delta x$ を半分にすると、$\Delta t = r\Delta x^2/\alpha$ は $1/4$ になっています（出力の `dt` を見てください）。つまり、**場所と時間の刻みを両方**細かくしています。誤差は2つあって、場所の2階微分を差分にした誤差は $\Delta x^2$ に、時間のオイラー法の誤差は $\Delta t$ に比例します。$r$ を固定すると $\Delta t$ も $\Delta x^2$ に比例するので、どちらも $1/4$ になり、合わせて $1/4$ です（$r = 0.4$ では、時間の誤差のほうが大きい側です）。$\Delta t$ を変えずに $\Delta x$ だけを半分にすると、$r$ が4倍になって、安定の条件を破ってしまうことにも気をつけましょう。このように、刻みを変えて答えがどう変わるかを見ると、数値解が信用できるか（刻みを小さくしても答えが変わらないか）が分かります。

### 広がる幅は $\sqrt{t}$ に比例する

さきほどの SymPy の解は、幅 $\sigma = \sqrt{2\alpha t}$ で広がる、と言っていました。数値の解で確かめます。温度の山（$20\ ^\circ\mathrm{C}$ からの上がり分）を、おもりの分布と見て、その幅の2乗 $\sigma^2$ を計算し、時間に対して描きます。

```python
dx_s = 1e-3
xs = np.arange(-0.2, 0.2 + dx_s / 2, dx_s)
dt_s = 0.4 * dx_s**2 / alpha_iron
n_s = int(round(40.0 / dt_s))                    # 40 s まで
hist_s = solve_heat(gaussian_exact(xs, 0.0), alpha_iron, dx_s, dt_s, n_s, save_every=50)
t_sig = np.minimum(np.arange(len(hist_s)) * 50, n_s) * dt_s

excess = hist_s - 20.0                            # 20 ℃ からの上がり分 [K]
var = (excess * xs**2).sum(axis=1) / excess.sum(axis=1)     # 山の幅の 2 乗 σ^2 [m^2]

fig, ax = plt.subplots()
ax.plot(t_sig, var * 1e4, "o", markersize=3, label="数値解")
ax.plot(t_sig, (sigma0**2 + 2 * alpha_iron * t_sig) * 1e4, "k-", label=r"$\sigma_0^2 + 2\alpha t$")
ax.set_xlabel("時間 t [s]")
ax.set_ylabel(r"山の幅の2乗 $\sigma^2$ [cm$^2$]")
ax.legend()
plt.show()
```

幅の2乗が、時間に比例して直線で増えています。つまり、温度の広がる距離は $\sqrt{\alpha t}$ に比例します。これを**拡散**といいます（教材6 第13回「でたらめな動きと広がり（ランダムウォークと拡散）」では、同じ式が、粒子のでたらめな動きから出てきます）。目安として、

$$\text{広がる距離} \sim \sqrt{\alpha t},\qquad\text{距離 } L \text{ に伝わる時間} \sim \frac{L^2}{\alpha}$$

と覚えます。係数は $1$ 前後で、温度のどの位置に注目するかで変わります（たとえば、端を $T_\mathrm{s}$ に保った、十分長い棒では、温度の上がりが $T_\mathrm{s}$ との差の半分になる位置は、$x \approx 0.95\sqrt{\alpha t}$ です）。この関係で大事なことは、2つあります。

- 距離を2倍にすると、時間は**4倍**かかる。広がる速さは、一定ではなく、時間とともに遅くなる
- $\alpha$ が $100$ 倍違う物は、同じ時間に、距離が $10$ 倍違うところまで届く

なお、熱伝導方程式は、「温度の変化が、遠くにも一瞬で（ごくわずかに）届く」という性質を持っています。実際には有限の速さなので、この式は完全には正しくありませんが、ここで見るような、日常の大きさや時間では、問題になりません。

### やってみよう

`r = 0.4` を `0.1` や `0.49` に変えて、同じ $150\ \mathrm{s}$ の温度分布がどう変わるかを見ましょう（`dt` が変わるので、$n$ や `times` も自動で変わります）。また、`alpha_iron` を、`materials` の銅や木の値に変えると、$150\ \mathrm{s}$ 後の山の形はどう変わるでしょうか。

## 実例：金属のスプーンが熱くなる

熱いスープに、スプーンを立てかけておくと、持つ所まで熱くなることがあります。熱が、スプーンの中を伝導で伝わるのです。$1$ 分間で、熱が届く距離の目安 $\sqrt{\alpha t}$ を、材料ごとに出してみましょう。

```python
t_spoon = 60.0                                # [s]
for name in ["銅", "アルミ", "ステンレス", "木"]:
    k, rho, c = materials[name]
    a = k / (rho * c)
    print(f"{name:<8}: α = {a:.2e} m^2/s、1 分で √(αt) = {np.sqrt(a * t_spoon) * 100:.1f} cm")
```

アルミや銅のスプーンなら、$1$ 分で約 $8\ \mathrm{cm}$ まで届きます。ステンレス（約 $1.5\ \mathrm{cm}$）はそれより遅く、木（約 $0.3\ \mathrm{cm}$）は、ほとんど届きません。木のしゃもじを、鍋に入れたまま置いておけるのは、$\alpha$ が小さいからです。ここでの値は、棒が空気にほとんど熱を逃がさないとした目安で、実際のスプーンは、空気に熱を逃がしながら温まります。

## 実例：冬の朝の床は、なぜ材料で冷たさが違うのか

冬の朝、室温と同じ $10\ ^\circ\mathrm{C}$ の、木の板と金属の板に、素足（足の裏の表面 $33\ ^\circ\mathrm{C}$）で触れます。同じ $10\ ^\circ\mathrm{C}$ なのに、金属のほうがずっと冷たく感じます。冷たさを決めているのは、板の温度ではなく、**触れた面の温度と、足から奪われる熱の速さ**です。

2つの物 1 と 2 が、温度 $T_1$、$T_2$ で触れたとき、触れた面の温度は、すぐに一定の値 $T_\mathrm{c}$ になります（どちらも、十分厚く、はじめの温度が一様なら）。このとき、触れた面から物の中に流れ込む熱の速さは、時間がたつにつれて $1/\sqrt{t}$ で減っていって、その係数は

$$e = \sqrt{k\rho c}\quad\bigl[\mathrm{W\,s^{1/2}/(m^2\,K)}\bigr]$$

に比例します（結果だけ使います。$e$ は**熱浸透率**といいます）。単位は、$k\rho c$ が $\mathrm{W/(m\,K)\cdot J/(m^3\,K)}$ なので、$\sqrt{\ }$ を取って、$\mathrm{J/(s^{1/2}\,m^2\,K)} = \mathrm{W\,s^{1/2}/(m^2\,K)}$ です。両方の物へ向かう熱が、触れた面でつりあう（出る熱 = 入る熱）ことから、

$$T_\mathrm{c} = \frac{e_1 T_1 + e_2 T_2}{e_1 + e_2}$$

となります。$e$ の大きい物の温度に、$T_\mathrm{c}$ が近づきます。

```python
def effusivity(k, rho, c):
    """熱浸透率 e = sqrt(k ρ c) [W s^0.5 / (m^2 K)]"""
    return np.sqrt(k * rho * c)

e_skin = effusivity(0.37, 1100.0, 3400.0)      # 皮膚の概数（水分が多いので、水に近い）
T_skin, T_floor = 33.0, 10.0
print(f"皮膚: e = {e_skin:.0f}")
for name in ["木", "ガラス", "ステンレス", "アルミ", "銅"]:
    e_m = effusivity(*materials[name])
    T_c = (e_skin * T_skin + e_m * T_floor) / (e_skin + e_m)
    print(f"{name:<8}: e = {e_m:>6.0f}、触れた面の温度 T_c = {T_c:.1f} ℃")
```

結果を読みましょう。木の板では、触れた面が約 $28\ ^\circ\mathrm{C}$ で、足の温度とほとんど変わりません。金属では、約 $11$〜$13\ ^\circ\mathrm{C}$ まで下がって（ガラスは約 $20\ ^\circ\mathrm{C}$）、板の温度に近くなります。**熱をよく通し、しかも温まりにくい物**（$k\rho c$ が大きい物）は、足の熱をどんどん奪って、自分の温度は上がらないので、冷たく感じるのです。これは、触れた直後（数秒）の話です。足の血流や、板の厚さの影響は入っていません。

この $T_\mathrm{c}$ の式は、皮膚と板の2つの層を差分法で解いても確かめられます（層の境で $k$ が変わるので、点のあいだを流れる熱を1つずつ数える工夫が要ります。興味があれば、AI にコードを書いてもらって確かめてみましょう）。

## 実例：土の中の温度

地面の温度は、地表で、夏は高く冬は低く、年周期で上下します。これが、土の中へ熱伝導で伝わるとき、どうなるでしょうか。まず $\sqrt{\alpha t}$ で見積もります。土の熱拡散率を、およそ $\alpha = 5\times10^{-7}\ \mathrm{m^2/s}$ とします（乾いた砂から湿った粘土までで、$3\times10^{-7}$ から $1\times10^{-6}\ \mathrm{m^2/s}$ ほどの範囲の目安）。$1$ 日では $\sqrt{\alpha t} = \sqrt{5\times10^{-7}\times86400} \approx 0.2\ \mathrm{m}$、$1$ 年では約 $4\ \mathrm{m}$ です。年変化が届くのは、数 $\mathrm{m}$ のあたりまで、と見当がつきます。

もう少し正確にします。地表の温度が、平均 $T_\mathrm{m}$ のまわりに、周期 $\tau$（角振動数 $\omega = 2\pi/\tau$）、振幅 $A$ で、$T_\mathrm{m} - A\cos\omega t$ のように変わるとします。熱伝導方程式の解は（SymPy で確かめます）、

$$T(z, t) = T_\mathrm{m} - A\,\mathrm{e}^{-z/d}\cos\!\left(\omega t - \frac{z}{d}\right),\qquad d = \sqrt{\frac{2\alpha}{\omega}} = \sqrt{\frac{\alpha\tau}{\pi}}$$

です（$z$ は地表からの深さ）。深さ $z$ では、振幅が $\mathrm{e}^{-z/d}$ 倍に小さくなり、変化の山と谷が、$z/d$（ラジアン）だけ、時間にして $\tau\,z/(2\pi d)$ だけ**遅れます**。

```python
z_s, A_s = sp.symbols("z A", positive=True)
w_s, a_s = sp.symbols("omega alpha", positive=True)
d_s = sp.sqrt(2 * a_s / w_s)
T_year = -A_s * sp.exp(-z_s / d_s) * sp.cos(w_s * t_s - z_s / d_s)     # 平均からのずれ
res = sp.simplify(sp.diff(T_year, t_s) - a_s * sp.diff(T_year, z_s, 2))
print("∂T/∂t - α ∂²T/∂z² =", res)
```

$0$ になるので、この式は熱伝導方程式を満たしています。数値を入れてみます。地表を、平均 $16\ ^\circ\mathrm{C}$、振幅 $10\ \mathrm{K}$ とします（東京の月平均気温が、1月で約 $5\ ^\circ\mathrm{C}$、8月で約 $26\ ^\circ\mathrm{C}$ なので、それに近い値です。気象庁の平年値の概数）。式と、差分法の結果を並べます。

```python
alpha_soil = 5e-7                              # 土の熱拡散率 [m^2/s]（目安）
year, day = 365.25 * 86400.0, 86400.0          # 周期 [s]
T_mean, A_surf = 16.0, 10.0                    # 地表の平均 [℃]と振幅 [K]
d_year = np.sqrt(alpha_soil * year / np.pi)
d_day = np.sqrt(alpha_soil * day / np.pi)
print(f"d（年変化）= {d_year:.2f} m、d（日変化）= {d_day:.3f} m")

# 差分法：深さ方向に 0.1 m 刻み、0.1 日刻み、地表の温度を年周期で動かして 6 年進める
dz, nz, dt_z = 0.1, 300, 8640.0
r_z = alpha_soil * dt_z / dz**2
print(f"r = {r_z:.2f}（0.5 以下なので安定）")
steps_year = int(round(year / dt_z))
T_z = np.full(nz, T_mean)
t_now = 0.0
t_max, t_min = np.full(nz, -np.inf), np.full(nz, np.inf)
for yr in range(6):
    for _ in range(steps_year):
        T_z[0] = T_mean - A_surf * np.cos(2 * np.pi * t_now / year)
        T_z[1:-1] += r_z * (T_z[:-2] - 2 * T_z[1:-1] + T_z[2:])
        T_z[-1] = T_z[-2]                      # 深いところは、熱が出入りしない
        t_now += dt_z
        if yr == 5:                            # 最後の 1 年の、最高・最低を記録
            t_max, t_min = np.maximum(t_max, T_z), np.minimum(t_min, T_z)

print("深さ [m]   振幅（差分法）[K]   振幅（式）[K]   山の遅れ（式）[月]")
for depth in [0.5, 1, 2, 3, 5, 10]:
    i = int(round(depth / dz))
    amp_num = (t_max[i] - t_min[i]) / 2
    amp_formula = A_surf * np.exp(-depth / d_year)
    delay_month = 12 * depth / d_year / (2 * np.pi)
    print(f"{depth:>6.1f}   {amp_num:>14.2f}   {amp_formula:>12.2f}   {delay_month:>12.1f}")
```

結果を読みましょう。

- 深さ $d \approx 2.2\ \mathrm{m}$ ごとに、振幅が $1/\mathrm{e}$（約 $0.37$）倍になります。$5\ \mathrm{m}$ で約 $1\ \mathrm{K}$、$10\ \mathrm{m}$ で約 $0.1\ \mathrm{K}$ です。**地下 $10\ \mathrm{m}$ では、年間を通じて、ほぼ一定の温度**（年平均の気温に近い値）です
- 深さ $5\ \mathrm{m}$ では、山が約 $4$ か月遅れます。8月に暖かくなった熱が、12月ごろに届く、という意味です。地下室や洞窟が、夏は涼しく、冬は暖かく感じるのは、まず、深い所ほど温度が年平均に近く、変化が小さいからです。それに加えて、山の時期が遅れて、季節とずれるからです
- 日変化は、$d \approx 0.12\ \mathrm{m}$ なので、$0.5\ \mathrm{m}$ 掘れば、振幅は約 $1.4\ \%$ に減ります。日変化は、年変化より、ずっと浅い所にしか届きません。周期が $365$ 分の1だと、$d$ は $\sqrt{365}\approx19$ 分の1です

地中の安定した温度は、第8回「熱を低い所から高い所へ運ぶ（冷蔵庫とヒートポンプ）」のヒートポンプ（地中熱を使う）の熱源としても使われます。ただし、雨水や地下水の流れで熱が運ばれると、この計算からずれます。

## 実例：ステーキの焼け方

厚さのあるステーキを、フライパンで焼くとき、中心がちょうどよい温度（たとえば $55\ ^\circ\mathrm{C}$、ミディアムレア）になるまでに、表面は焦げすぎないか。肉の中を熱が伝わる時間が決めています。肉は、ほとんど水なので、$k \approx 0.5\ \mathrm{W/(m\,K)}$、$\rho \approx 1050\ \mathrm{kg/m^3}$、$c \approx 3500\ \mathrm{J/(kg\,K)}$ とします（概数）。$\alpha \approx 1.4\times10^{-7}\ \mathrm{m^2/s}$ で、木とほとんど同じです。

計算を簡単にするために、厚さ $L$ の肉を、**両面から**、表面が $180\ ^\circ\mathrm{C}$ に保たれるように加熱するとします（実際は、フライパンは片面ずつ当てて裏返しますし、表面の水分が蒸発するあいだは、肉の表面はほぼ $100\ ^\circ\mathrm{C}$ にとどまるので、表面温度は、もっと複雑に変わります。ここでは、熱の伝わる時間のおよその様子を見る、簡単な設定です）。はじめの温度は冷蔵庫から出した $5\ ^\circ\mathrm{C}$ とします。両面から同じように加熱するので、半分の厚さ $L/2$ で、中心側は、熱が出入りしない境界として計算できます。

```python
k_meat, rho_meat, c_meat = 0.5, 1050.0, 3500.0
alpha_meat = k_meat / (rho_meat * c_meat)       # 肉の熱拡散率 [m^2/s]

def cook(thickness, T_surface=180.0, T_start=5.0, T_target=55.0, n=61):
    """厚さ thickness [m] の肉を両面から焼く。中心が T_target [℃] になる時間 [s] と、そのときの温度分布を返す"""
    half = thickness / 2
    dx_c = half / (n - 1)
    dt_c = 0.4 * dx_c**2 / alpha_meat
    r_c = 0.4
    T = np.full(n, T_start)
    T[0] = T_surface                             # T[0] が表面、T[-1] が中心
    t = 0.0
    while T[-1] < T_target:
        T_new = T.copy()
        T_new[1:-1] = T[1:-1] + r_c * (T[:-2] - 2 * T[1:-1] + T[2:])
        T_new[-1] = T[-1] + 2 * r_c * (T[-2] - T[-1])    # 中心：反対側は対称なので、同じ値の点がある
        T, t = T_new, t + dt_c
    return t, T, dx_c

for thick_cm in [1.5, 3.0, 4.5]:
    t_c, T_c, dx_c = cook(thick_cm / 100)
    hot_mm = (T_c > 70.0).sum() * dx_c * 1000     # 70 ℃ を超えた、表面側の層の厚さ [mm]
    print(f"厚さ {thick_cm} cm: 中心が 55 ℃ になるまで {t_c / 60:.1f} 分、"
          f"そのとき 70 ℃ 超の層は片側 {hot_mm:.0f} mm（半分の厚さ {thick_cm * 5:.1f} mm のうち）")
```

結果を読みましょう。

- 厚さを $1.5$ 倍にすると、時間は約 $2.25$ 倍、$3$ 倍にすると $9$ 倍。**時間は厚さの2乗に比例します**（$L^2/\alpha$ の目安どおり）。分厚い肉は、同じ火力では、中心までとても時間がかかります
- 中心が $55\ ^\circ\mathrm{C}$ になったとき、表面のほうは、すでに $70\ ^\circ\mathrm{C}$ を超えた層が、厚さ $3\ \mathrm{cm}$ で片側 $10\ \mathrm{mm}$ ほどあります（半分の厚さの約 $2/3$。この割合は、厚さによりません）。表面を $180\ ^\circ\mathrm{C}$ に保つという設定の結果で、実際はもう少し小さいでしょうが、強火で一気に焼くと、外側が焼けすぎる理由は、これです。分厚い肉を、低めの温度でゆっくり火を通したり、焼いたあとに休ませたり（熱が中へ伝わって、温度のむらがならされる）するのは、この拡散の遅さに合わせた工夫です

表面温度を $180$ から $120\ ^\circ\mathrm{C}$ に変えて（`cook` の `T_surface`）、厚さ $3\ \mathrm{cm}$ の時間を調べてみましょう。約 $9$ 分で、$1.4$ 倍にしかなりません（表面の温度を下げても、時間はそれほど延びません。時間を決めているのは、表面の温度より、肉の中を熱が伝わる遅さだからです）。

## もう1つの伝わり方：放射を一言

物は、温度があると、電磁波（光や赤外線）を出します。熱い物ほど、強く出します。表面の、単位面積から単位時間に出る放射のエネルギーは、**シュテファン・ボルツマンの法則**で、

$$\text{出る放射} = \varepsilon\,\sigma T^4\quad[\mathrm{W/m^2}]$$

です。$T$ は絶対温度、$\varepsilon$ は**放射率**（$0$ から $1$ で、黒い物は $1$ に近く、磨いた金属は小さい）、$\sigma$ はシュテファン・ボルツマン定数で、`scipy.constants.Stefan_Boltzmann`（約 $5.67\times10^{-8}\ \mathrm{W/(m^2\,K^4)}$）です。温度の**4乗**に比例するので、温度が少し上がると、急に強くなります。同じように、まわりからも受け取るので、まわり（温度 $T_\mathrm{env}$）との正味は $\varepsilon\sigma(T^4 - T_\mathrm{env}^4)$ です。

```python
T0_k = 293.15                                   # 室温 20 ℃ [K]
print(f"σ = {Stefan_Boltzmann:.4e} W/(m^2 K^4)")
print(f"20 ℃ の面（ε = 1）が出す放射: {Stefan_Boltzmann * T0_k**4:.0f} W/m^2")
h_rad = 4 * Stefan_Boltzmann * T0_k**3          # 温度差が小さいとき、差に比例する形にした係数
print(f"室温付近、温度差が小さいとき: 正味の放射 ≈ {h_rad:.1f} W/(m^2 K) × ΔT")
```

温度差 $\Delta T$ が、$T$ にくらべて小さいとき、$T^4 - T_\mathrm{env}^4 \approx 4T^3\,\Delta T$ と近似できるので、正味の放射は温度差に比例する形になり、$4\sigma T^3 \approx 5.7\ \mathrm{W/(m^2\,K)}$（$\varepsilon = 1$）です。窓の内側の表面の熱抵抗 $0.11\ \mathrm{m^2\,K/W}$ は、$1/0.11 \approx 9\ \mathrm{W/(m^2\,K)}$ にあたるので、そのうちの半分ほどは、放射の効果です。表面の熱抵抗が、伝導だけでは決まらない理由です。放射は、真空でも伝わり、太陽が地球を温めるのも、この放射です。詳しくは、教材6 第14回「熱い物が出す光（黒体放射）」で扱います。

## 例題

### 問1

外壁 $12\ \mathrm{m^2}$（窓なし）、室内 $22\ ^\circ\mathrm{C}$、外 $2\ ^\circ\mathrm{C}$ の部屋で、壁の作りは、本文と同じです（内側から、石膏ボード $12\ \mathrm{mm}$、グラスウール、合板 $12\ \mathrm{mm}$。表面の熱抵抗も入れます）。グラスウールの厚さが $50\ \mathrm{mm}$、$100\ \mathrm{mm}$、$200\ \mathrm{mm}$ のとき、壁から逃げる熱 $P$ を、それぞれ求めましょう。厚さを2倍にしても、$P$ がちょうど半分にならない理由も、ことばで説明しましょう。

詰まったら AI にこう聞いてみよう：

```text
答えは言わずに、ヒントを1つだけください。
壁の熱の逃げを、層ごとの熱抵抗 L/k の足し算で出したいです。
グラスウールの厚さだけを変えたとき、全体の熱抵抗のどの部分が変わるでしょうか。
```

```python
# ここに書いてみよう
```

### 問2

長さ $10\ \mathrm{cm}$ の棒の一端を熱湯に入れたとき、他端に熱が届くおよその時間を $L^2/\alpha$ で見積もります。銅、アルミ、ステンレス、木の棒で比べましょう（`materials` の値を使う）。棒の長さを $20\ \mathrm{cm}$ にすると、時間は何倍になるでしょうか。空気に逃げる熱は無視します。

詰まったら AI にこう聞いてみよう：

```text
答えは言わずに、ヒントを1つだけください。
熱が距離 L を伝わるのにかかる時間の目安は L^2/α です。
α は、材料ごとの k、ρ、c から、どうやって出せるでしょうか。
```

```python
# ここに書いてみよう
```

### 問3

長さ $20\ \mathrm{cm}$ の鉄の棒（全体が $20\ ^\circ\mathrm{C}$）の左端を、$100\ ^\circ\mathrm{C}$ に保ちます。左端から $3\ \mathrm{cm}$ の位置の温度が、はじめて $60\ ^\circ\mathrm{C}$（上がり分の半分）になるまでの時間を、(1) 本文の `solve_heat`（$\Delta x = 1\ \mathrm{mm}$、$r = 0.4$）で求め、(2) 十分長い棒の解 $T = 20 + 80\,\mathrm{erfc}\!\left(x/(2\sqrt{\alpha t})\right)$ から出した値と比べましょう（$\mathrm{erfc}(u) = 0.5$ になる $u$ は `scipy.special.erfcinv(0.5)`。$\mathrm{erfc}(u)$ は相補誤差関数といい、$u = 0$ で $1$、$u$ が大きくなると $0$ に近づく関数で、値は SciPy で計算できます）。右端（`solve_heat` では $20\ ^\circ\mathrm{C}$ に固定）は遠いので、この時間のあいだ、ほとんど影響しません。

詰まったら AI にこう聞いてみよう：

```text
答えは言わずに、ヒントを1つだけください。
差分法で、各時刻の温度分布を全部保存した配列から、
x = 3 cm にあたる点の温度が、はじめて 60 ℃ 以上になる時刻を探したいです。
配列のどこを見て、どう探せばよいでしょうか。
```

```python
# ここに書いてみよう
```

### 問4

土の熱拡散率を $5\times10^{-7}\ \mathrm{m^2/s}$ として、(1) 地表の温度変化の振幅が、日変化（周期 $1$ 日）と年変化（周期 $1$ 年）のそれぞれで、地表の $1/10$ になる深さを求めましょう（$\mathrm{e}^{-z/d} = 0.1$ から $z = d\ln10$）。(2) 深さ $5\ \mathrm{m}$ のワインセラーでは、地表の年変化の振幅 $10\ \mathrm{K}$ が何 $\mathrm{K}$ になり、いちばん暖かくなるのは、地表でいちばん暖かい8月の、何か月後でしょうか。

詰まったら AI にこう聞いてみよう：

```text
答えは言わずに、ヒントを1つだけください。
土の中の温度の、年周期の変化の振幅は、深さ z で exp(-z/d) 倍になり、
山が z/d ラジアンだけ遅れる、という式があります。d はどの式で出すのでしょうか。
```

```python
# ここに書いてみよう
```

## この回のポイント

- 熱の伝わり方は、伝導・対流・放射の3つ。伝導は、フーリエの法則 $q = -k\,\mathrm{d}T/\mathrm{d}x$ で決まり、平らな壁では $P = kA\Delta T/L$。直列の熱抵抗は足し算で、一番大きい抵抗が全体を決める
- 熱伝導方程式 $\partial T/\partial t = \alpha\,\partial^2T/\partial x^2$（$\alpha = k/(\rho c)$）は、切片のエネルギーの出入りから出る。陽解法の差分では、$\alpha\Delta t/\Delta x^2 \le 1/2$ が必要で、破ると暴れる
- 温度が広がる距離は $\sqrt{\alpha t}$（拡散）。距離が2倍になると時間は4倍。冬の床の冷たさは $\sqrt{k\rho c}$ で決まり、地下 $10\ \mathrm{m}$ で温度が一定なのは、年変化が約 $2\ \mathrm{m}$ ごとに $1/\mathrm{e}$ になるため

## 解答

### 問1の解答

```python
area_q1, dT_q1 = 12.0, 20.0
for wool_mm in [50, 100, 200]:
    layers = [board, (wool_mm / 1000, 0.040), plywood]
    R_total = R_in + layers_R(layers) + R_out
    P = area_q1 * dT_q1 / R_total
    print(f"グラスウール {wool_mm} mm: R = {R_total:.2f} m^2 K/W、P = {P:.0f} W")
```

約 $157\ \mathrm{W}$、$86\ \mathrm{W}$、$45\ \mathrm{W}$ です。$P$ は、全体の熱抵抗に反比例します。厚さを2倍にしても、増えるのはグラスウールの抵抗だけで、石膏ボード、合板、表面の抵抗の合計（約 $0.28\ \mathrm{m^2\,K/W}$）は変わりません。そのため、全体の抵抗は2倍にならず（$50\to100\ \mathrm{mm}$ で約 $1.8$ 倍）、$P$ は半分より少し大きくなります（約 $0.55$ 倍）。厚さを増やすほど、その効き目は小さくなります（費用との兼ね合いで、厚さを決めます）。

### 問2の解答

```python
L_rod = 0.10
for name in ["銅", "アルミ", "ステンレス", "木"]:
    k, rho, c = materials[name]
    a = k / (rho * c)
    t_rod = L_rod**2 / a
    print(f"{name:<8}: L^2/α = {t_rod:.0f} s（{t_rod / 60:.1f} 分）、20 cm なら {(2 * L_rod)**2 / a:.0f} s")
```

銅は約 $86\ \mathrm{s}$、アルミは約 $100\ \mathrm{s}$、ステンレスは約 $2500\ \mathrm{s}$（約 $42$ 分）、木は約 $7\times10^4\ \mathrm{s}$（約 $20$ 時間）です。長さを2倍にすると、時間は**4倍**です。本文のスプーンの話（$1$ 分で届く距離）と同じ関係を、時間の側から見たものです。ステンレスの鍋の取っ手が、しばらくしてから熱くなるのは、この遅れのためです。実際は、空気へ熱が逃げるので、これより温度の上がりは小さくなります。

### 問3の解答

```python
dx_q3 = 1e-3
nx_q3 = int(round(0.20 / dx_q3)) + 1
T0_q3 = np.full(nx_q3, 20.0)
T0_q3[0] = 100.0                                   # 左端を 100 ℃ に保つ（solve_heat は端を固定）
dt_q3 = 0.4 * dx_q3**2 / alpha_iron
n_q3 = int(round(100.0 / dt_q3))                    # 100 s まで調べる
hist_q3 = solve_heat(T0_q3, alpha_iron, dx_q3, dt_q3, n_q3)
i_x = int(round(0.03 / dx_q3))                      # x = 3 cm の点の番号
i_hit = np.argmax(hist_q3[:, i_x] >= 60.0)          # はじめて 60 ℃ 以上になる時刻の番号
t_num = i_hit * dt_q3

u_half = erfcinv(0.5)                               # erfc(u) = 0.5 になる u
t_exact = (0.03 / (2 * u_half))**2 / alpha_iron     # x = 2 u √(αt) から
print(f"差分法: {t_num:.1f} s、erfc の式: {t_exact:.1f} s")
i_15 = int(round(0.15 / dx_q3))                     # x = 15 cm の点（右端の 5 cm 手前）
print(f"x = 15 cm の温度の上がり: {hist_q3[i_hit, i_15] - 20.0:.2e} K")
```

差分法も、式も、約 $44\ \mathrm{s}$ です。$x = 2u\sqrt{\alpha t}$（$u \approx 0.477$）から $x \approx 0.95\sqrt{\alpha t}$ となり、本文の目安と同じです。この時間、右端の 5 cm 手前（$x = 15\ \mathrm{cm}$）でも、温度はほとんど上がっていません（広がる距離 $2\sqrt{\alpha t} \approx 6\ \mathrm{cm}$ より、ずっと遠い）。そのため、右端を $20\ ^\circ\mathrm{C}$ に固定した `solve_heat` の答えが、十分長い棒の式と合うのです。なお、差分法の時刻は、刻み $\Delta t$ ごとの値なので、$\Delta t \approx 0.018\ \mathrm{s}$ 程度の差があります。

### 問4の解答

```python
d_y, d_d = np.sqrt(alpha_soil * year / np.pi), np.sqrt(alpha_soil * day / np.pi)
print(f"(1) 1/10 になる深さ: 日変化 {d_d * np.log(10):.2f} m、年変化 {d_y * np.log(10):.2f} m")
amp5 = 10.0 * np.exp(-5.0 / d_y)
delay_m = 12 * (5.0 / d_y) / (2 * np.pi)
print(f"(2) 深さ 5 m の振幅: {amp5:.2f} K、山の遅れ: {delay_m:.1f} か月（8月の約 {delay_m:.0f} か月後 = 12月ごろ）")
```

(1) 日変化は約 $0.27\ \mathrm{m}$、年変化は約 $5.2\ \mathrm{m}$ です。深さの比は $\sqrt{365} \approx 19$ 倍で、周期の $\sqrt{\ }$ に比例します。(2) 振幅は、約 $1.1\ \mathrm{K}$（$10\ \mathrm{K}$ の約 $11\ \%$）で、一番暖かくなるのは、地表の一番暖かい8月から約 $4$ か月後（$12$月ごろ）です。地表では寒い冬に、セラーの中が一番暖かく、夏に一番冷たくなります。年間の変化も約 $\pm1\ \mathrm{K}$ なので、ほぼ一定です。ただし、土の $\alpha$ は、水分で大きく変わるので、これは目安です。

次の回：第15回「通してやってみる」
