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

# 教材4「電磁気学」第2部 第24回　電磁波が運ぶエネルギー、光の反射と偏光

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/4_electromagnetism/part2/24_energy_reflection_polarization.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

## この回でできるようになること

- 電磁波のエネルギー密度 $u=\tfrac12\varepsilon_0E^2+B^2/(2\mu_0)$ とポインティングベクトル $\vec S=\vec E\times\vec B/\mu_0$ から、波の強さ（時間平均）$I=\tfrac12c\varepsilon_0E_0^2$ を出し、太陽の光・スマホの電波・レーザーポインタの電場の大きさと、光が物を押す力（放射圧）を見積もれる
- 境目にまっすぐ当たるときに跳ね返る割合 $R=\left(\frac{n_1-n_2}{n_1+n_2}\right)^2$ を境界の条件から導き、ガラスで約 $4$ % になることを、第23回の FDTD 法の計算でも確かめられる
- 直線偏光と円偏光を絵で区別し、偏光板の式（マリュスの法則）$I=I_0\cos^2\theta$ と、斜めに当たるときの跳ね返り（フレネルの式、結果だけ）から、ブルースター角で p 偏光が跳ね返らないことと、偏光サングラスのしくみを説明できる

## 先に済ませておく回

第22回「電磁波が生まれる：方程式から波動方程式を出す」（平面波、$|\vec B|=|\vec E|/c$、進む向きは $\vec E\times\vec B$）、第23回「電磁波を動かして見る」（FDTD 法、誘電体の中で速さ $c/\sqrt{\varepsilon_r}$、屈折率 $n=\sqrt{\varepsilon_r}$）。

エネルギー密度は、第8回「導体とコンデンサ、電場にたまるエネルギー」（電場）と第17回「コイルと磁場にたまるエネルギー」（磁場）で出したものを使います。波の反射と屈折は、教材3 第12回「波の反射と屈折」でも扱っています（読んでいなくても進めます）。

```python
# 先頭のセル：グラフで日本語を使うための準備
!pip install -q matplotlib-fontja
```

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib_fontja  # 日本語をグラフに出すため
from matplotlib import animation
from IPython.display import HTML
import sympy as sp
from scipy import constants as const  # 物理定数（CODATA という国際的な推奨値）

eps0 = const.epsilon_0     # 真空の誘電率 [F/m]
mu0 = const.mu_0           # 真空の透磁率 [T m/A]
c = const.c                # 光の速さ [m/s]
```

## 問い：光は、何を、どれだけ運んでくるか

日なたに立つと、顔が温かくなります。太陽から地球まで、約 $1.5\times10^{11}\ \mathrm m$ の何もない空間を、光がエネルギーを運んできたからです。電子レンジは、マイクロ波で食べ物にエネルギーを送り込みます。

第22回で、電磁波は電場と磁場が組になって速さ $c$ で進む波だと分かりました。この回では、次の3つを順に考えます。

- 電磁波はエネルギーをどれだけ運ぶか。太陽の光の電場は、何 V/m くらいか
- 光がガラスや水に当たると、どれだけ跳ね返るか。窓ガラスに自分の顔がうっすら映るのはなぜか
- 光の電場は、どの向きに揺れているか（偏光）。偏光サングラスは、なぜ水面のぎらつきを消せるのか

この回では、物質の中を、屈折率 $n$ が一定の数で、光を吸わない物として扱います（第23回と同じ近似）。本当の $n$ は周波数で少し変わり、物質は光を少し吸いますが、それは入れません。また、物質は磁石にならない（$\mu\approx\mu_0$）とします。ガラスや水は、これでよく近似できます。

## 電磁波のエネルギー密度：電場と磁場が半分ずつ

第8回では、電場のある空間には単位体積あたり $\tfrac12\varepsilon_0E^2$、第17回では、磁場のある空間には $B^2/(2\mu_0)$ のエネルギーがある、と分かりました。真空の電磁波では、この2つを足したものが、単位体積あたりのエネルギー（**エネルギー密度**）です。

$$u=\frac12\varepsilon_0E^2+\frac{1}{2\mu_0}B^2\qquad[\mathrm{J/m^3}]$$

第22回の平面波 $\vec E=E_0\cos(kx-\omega t)\,\hat y$、$\vec B=(E_0/c)\cos(kx-\omega t)\,\hat z$ を入れます。$B=E/c$ と $c^2=1/(\mu_0\varepsilon_0)$ を使うと、

$$\frac{1}{2\mu_0}B^2=\frac{1}{2\mu_0}\frac{E^2}{c^2}=\frac{\mu_0\varepsilon_0}{2\mu_0}E^2=\frac12\varepsilon_0E^2$$

で、**磁場のエネルギーは電場のエネルギーとぴったり同じ**です。第22回で、テスラで測ると磁場がとても小さく見えても、磁場が「弱い」わけではない、と述べたのはこのことです。合わせると

$$u=\varepsilon_0E^2=\varepsilon_0E_0^2\cos^2(kx-\omega t)$$

です。$u$ は、場所と時刻によって $0$ と $\varepsilon_0E_0^2$ の間を揺れます。光の周波数は $10^{14}\ \mathrm{Hz}$ を超えるので、ふつうは速い揺れを均した**時間平均**を使います。$\cos^2$ の1周期の平均は $\tfrac12$ なので（SymPy で確かめます）、

$$\langle u\rangle=\frac12\varepsilon_0E_0^2$$

です（$\langle\ \rangle$ は時間平均の印）。この $\tfrac12$ は、振幅 $E_0$（揺れの一番大きな値）を使って書いたために出たものです。

```python
w, T_s, E0s = sp.symbols("omega T E_0", positive=True)
t_s = sp.symbols("t", real=True)
avg_cos2 = sp.integrate(sp.cos(w * t_s) ** 2, (t_s, 0, 2 * sp.pi / w)) / (2 * sp.pi / w)
print("cos²(ωt) の1周期の平均 =", sp.simplify(avg_cos2))

# 平面波の u_E と u_B が同じになることを、記号で確かめる
eps0_s, mu0_s = sp.symbols("varepsilon_0 mu_0", positive=True)
c_s = 1 / sp.sqrt(mu0_s * eps0_s)
E_val = E0s * sp.cos(w * t_s)
uE = eps0_s * E_val ** 2 / 2
uB = (E_val / c_s) ** 2 / (2 * mu0_s)
print("u_B − u_E =", sp.simplify(uB - uE))
```

ある時刻の様子を、$x$ に沿って描きます（$E_0=1\ \mathrm{V/m}$、波長 $1\ \mathrm m$ の例）。

```python
E0 = 1.0                         # 電場の振幅 [V/m]
lam = 1.0                        # 波長 [m]
k = 2 * np.pi / lam
X = np.linspace(0, 2 * lam, 400)
Ey = E0 * np.cos(k * X)          # t = 0 の電場 [V/m]
Bz = Ey / c                      # 磁場 [T]
uE = 0.5 * eps0 * Ey ** 2
uB = Bz ** 2 / (2 * mu0)

plt.figure(figsize=(8, 3.5))
plt.plot(X, uE * 1e12, label="電場のエネルギー密度 ½ε0E²")
plt.plot(X, uB * 1e12, "--", label="磁場のエネルギー密度 B²/(2μ0)")
plt.plot(X, (uE + uB) * 1e12, label="合計 u")
plt.axhline(0.5 * eps0 * E0 ** 2 * 1e12, color="gray", ls=":", label="u の時間平均 ½ε0E0²")
plt.xlabel("位置 x [m]")
plt.ylabel("エネルギー密度 [pJ/m³]")
plt.title("平面波のエネルギー密度（E0 = 1 V/m、t = 0）")
plt.legend(fontsize=8)
plt.show()
print(f"E0 = 1 V/m のときの u の時間平均 = {0.5 * eps0 * E0 ** 2:.2e} J/m³")
```

電場と磁場のエネルギー密度の線は、ぴったり重なっています（実線と破線が1本に見えます）。$E_0=1\ \mathrm{V/m}$ では、時間平均のエネルギー密度は約 $4.4\times10^{-12}\ \mathrm{J/m^3}$ と、とても小さな値です。それでも、次の節で見るように、それが速さ $c$ で運ばれるので、運ばれるエネルギーはそれなりの大きさになります。

物質の中でも、$\varepsilon_0$ を $\varepsilon_r\varepsilon_0$ に置きかえ、$B=nE/c$（速さが $c/n$ になるので、第22回の $B=E/c$ の $c$ が $c/n$ に変わる）を使うと、$B^2/(2\mu_0)=n^2\varepsilon_0E^2/2=\tfrac12\varepsilon_r\varepsilon_0E^2$ で、やはり半分ずつです（$n^2=\varepsilon_r$）。

### やってみよう

`X` の範囲を `np.linspace(0, lam / 2, 400)` にし、`np.mean(uE + uB)` を計算して、$\tfrac12\varepsilon_0E_0^2$ と比べましょう（ある時刻に場所で均しても、半波長にわたって均すと時間平均と同じ値になります）。

## エネルギーの流れ：ポインティングベクトル

エネルギーがどれだけ流れているかを表すには、「進む向きに垂直な面 $1\ \mathrm{m^2}$ を、$1$ 秒間に通り過ぎるエネルギー」を使います。単位は $\mathrm{J/(s\,m^2)}=\mathrm{W/m^2}$ で、これを波の**強さ**（強度）と呼びます。

真空の平面波で考えます。断面積 $A$、長さ $c\,\Delta t$ の筒を、進む向きに置きます。筒の中のエネルギー $u\cdot Ac\,\Delta t$ は、時間 $\Delta t$ の間にすべて、筒の先の面 $A$ を通り抜けます。面 $A$ を通るエネルギーを $A\,\Delta t$ で割ると、

$$(\text{面 }1\ \mathrm{m^2}\text{ を 1 秒に通るエネルギー})=c\,u$$

です。これを、向きも含めたベクトルで書いたものが**ポインティングベクトル**です（1884年にポインティングが導いた）。

$$\vec S=\frac{1}{\mu_0}\vec E\times\vec B\qquad[\mathrm{W/m^2}]$$

平面波では、$\vec E\times\vec B=E\,(E/c)\,(\hat y\times\hat z)=(E^2/c)\,\hat x$ なので、$\vec S=\dfrac{E^2}{\mu_0c}\hat x=c\varepsilon_0E^2\,\hat x=cu\,\hat x$ で、上の筒の考えと合います。向きは $\vec E\times\vec B$、つまり**波の進む向き**です。

ポインティングベクトルは平面波だけのものではありません。マクスウェル方程式から、どんな場でも

$$-\frac{\partial u}{\partial t}=\nabla\cdot\vec S+\vec J\cdot\vec E$$

という式（**ポインティングの定理**）が導けます。「ある場所のエネルギーが減る分は、まわりへ流れ出す分（$\nabla\cdot\vec S$、発散は第20回）と、電流に仕事をして熱などに変わる分（$\vec J\cdot\vec E$）の和」という、エネルギーの保存の式です。この回では、導き方は扱わず、結果だけ使います。

単位を確かめます。$\mathrm{(V/m)\cdot T/(T\,m/A)}=\mathrm{V\,A/m^2}=\mathrm{W/m^2}$ で、そろっています。SymPy で、平面波の $\vec S$ とその時間平均を計算します。

```python
xs, ks = sp.symbols("x k", real=True)
phase = ks * xs - w * t_s
E_vec = sp.Matrix([0, E0s * sp.cos(phase), 0])
B_vec = sp.Matrix([0, 0, E0s / c_s * sp.cos(phase)])
S_vec = sp.simplify(E_vec.cross(B_vec) / mu0_s)
print("S =", S_vec.T)
S_avg = sp.simplify(sp.integrate(S_vec[0], (t_s, 0, 2 * sp.pi / w)) / (2 * sp.pi / w))
print("S_x の時間平均 =", S_avg)
print("½ c ε0 E0² との差 =", sp.simplify(S_avg - c_s * eps0_s * E0s ** 2 / 2))
```

$\vec S$ は $x$ 成分だけで、時間平均は

$$I=\langle S\rangle=\frac12c\varepsilon_0E_0^2=c\,\langle u\rangle\qquad\text{（真空）}$$

です。これが、ふつう「光の強さ」と言うときの値です。逆に、強さ $I$ から電場の振幅を出すと $E_0=\sqrt{2I/(c\varepsilon_0)}$ です。$\tfrac12$ を嫌って、**実効値** $E_{\mathrm{rms}}=E_0/\sqrt2$（2乗の平均の平方根、第18回「交流回路と共振（RLC 回路）」の交流の実効値と同じ考え）を使うこともあり、そのときは $I=c\varepsilon_0E_{\mathrm{rms}}^2$ です。数を見るときは、どちらを使っているかに気をつけます。

**屈折率 $n$ の物質の中**では、速さが $c/n$、エネルギー密度の時間平均が $\tfrac12\varepsilon_r\varepsilon_0E_0^2=\tfrac12n^2\varepsilon_0E_0^2$ なので、

$$I=\frac{c}{n}\cdot\frac12n^2\varepsilon_0E_0^2=\frac12\,n\,c\,\varepsilon_0E_0^2\qquad\text{（屈折率 }n\text{ の物質の中。}\mu\approx\mu_0\text{、吸収なし）}$$

になります。同じ電場の振幅でも、物質の中のほうが $n$ 倍のエネルギーを運びます。この $n$ が、あとで跳ね返りと通り抜けの割合を計算するときに効いてきます。

### やってみよう

$E_0=1\ \mathrm{V/m}$ の電磁波の強さ $I$ を、真空とガラス（$n=1.5$）の中で計算しましょう（`0.5 * c * eps0 * E0**2` など）。電場の振幅が $10$ 倍になると、強さは何倍になるでしょうか。

## 太陽の光の強さから電場を見積もる

地球の大気の外で、太陽の光にまっすぐ向けた面 $1\ \mathrm{m^2}$ が受けるエネルギーは、約 $1361\ \mathrm{W/m^2}$ です。これを**太陽定数**と呼びます。人工衛星で長年測った値で、国際天文学連合（IAU）も2015年に、太陽の明るさの基準の値の1つとしてこの値を使っています（「定数」という名前ですが、太陽の活動で $0.1$ % ほど変わり、地球と太陽の距離が1年の間に変わるので、地球で受ける値は数 % 変わります。$1361$ は、平均の距離 $1\ \mathrm{au}$ での値です）。

太陽が毎秒出すエネルギー（光度）$L_\odot\approx3.828\times10^{26}\ \mathrm W$（これも IAU の基準の値）を、半径 $1\ \mathrm{au}$ の球面の面積で割っても、同じ値が出ます。光が球面に均等に広がるからです。

```python
L_sun = 3.828e26                 # 太陽の光度 [W]（IAU 2015 の基準の値）
au = const.au                    # 天文単位 [m]（地球と太陽の平均の距離）
I_sun = 1361.0                   # 太陽定数 [W/m²]
print(f"L / (4π au²) = {L_sun / (4 * np.pi * au ** 2):.0f} W/m²（太陽定数 {I_sun:.0f} W/m²）")

E0_sun = np.sqrt(2 * I_sun / (c * eps0))      # 1つの周波数の波とみなしたときの振幅
Erms_sun = np.sqrt(I_sun / (c * eps0))        # 実効値
print(f"太陽の光（大気の外）：E_rms = {Erms_sun:.0f} V/m、"
      f"1つの正弦波とみなしたときの振幅 E0 = {E0_sun:.0f} V/m、B0 = E0/c = {E0_sun / c:.1e} T")
```

太陽の光の電場は、実効値で約 $700\ \mathrm{V/m}$ です。磁場は約 $3\times10^{-6}\ \mathrm T$ で、地球の磁場（約 $5\times10^{-5}\ \mathrm T$）の十数分の1です。ただし、太陽の光はいろいろな周波数の光がでたらめに混ざったもので、1つの正弦波ではありません。「振幅 $1000\ \mathrm{V/m}$ の正弦波」は「同じ強さの1つの正弦波なら」という目安で、意味がはっきりしているのは実効値（2乗の平均）のほうです。

身近なものと比べます。どれも目安で、場所や機種で大きく変わります。

- 晴れた日の昼の地面：約 $1000\ \mathrm{W/m^2}$（大気で一部が吸われ、散らされるため。太陽電池の性能を測るときの基準もこの値）
- レーザーポインタ：日本で売ってよいものは出力 $1\ \mathrm{mW}$ 未満（消費生活用製品安全法の決まり）。それが直径 約 $1\ \mathrm{mm}$ の点に集まる（出口の近く）
- 電子レンジのすき間からの漏れ：米国の規則の上限は、扉から $5\ \mathrm{cm}$ の所で新品は $1\ \mathrm{mW/cm^2}=10\ \mathrm{W/m^2}$（使い始めた後は $5\ \mathrm{mW/cm^2}$ まで。ふつうはこれよりずっと少ない）
- スマホの電波：出力は最大で $0.2\ \mathrm W$ ほど。それがすべての向きに均等に広がるとして、$1\ \mathrm m$ 離れた所（本当は向きによって違い、ふつうは出力を絞っている）

```python
cases = {
    "太陽の光（大気の外）": I_sun,
    "太陽の光（晴れた昼の地面）": 1000.0,
    "レーザーポインタ 1 mW（直径 1 mm）": 1e-3 / (np.pi * 0.5e-3 ** 2),
    "電子レンジの漏れの上限（新品、5 cm）": 10.0,
    "スマホ 0.2 W から 1 m": 0.2 / (4 * np.pi * 1.0 ** 2),
}
names = list(cases)
I_vals = np.array([cases[nm] for nm in names])
for nm, I in cases.items():
    print(f"{nm:24s}：I = {I:9.3g} W/m²、E_rms = {np.sqrt(I / (c * eps0)):7.3g} V/m")

plt.figure(figsize=(8, 3.5))
plt.barh(names, I_vals, color="tab:orange")
plt.xscale("log")
plt.xlabel("強さ I [W/m²]（対数の目盛り）")
plt.title("身近な電磁波の強さ（目安）")
plt.gca().invert_yaxis()
plt.show()
```

結果を読みます。

- $1\ \mathrm{mW}$ のレーザーポインタでも、細く絞られているので、強さは太陽の光と同じくらい（$10^3\ \mathrm{W/m^2}$ の桁）になる。目に入ると、さらに目のレンズで網膜の小さな点に集まる。太陽を直接見てはいけないのと同じで、人の目に向けてはいけない
- 電子レンジの漏れの上限やスマホの電波は、太陽の光より2〜5桁小さい。電場の実効値で言うと、数 V/m〜数十 V/m
- 強さは電場の2乗に比例するので、強さが $100$ 倍違っても、電場は $10$ 倍しか違わない

### やってみよう

スマホからの距離を $1\ \mathrm m$ から $10\ \mathrm m$ にすると、強さと電場の実効値はそれぞれ何倍になるでしょうか。予想してから、`cases` に行を足して確かめましょう。

## 光は押す：運動量と放射圧

電磁波は、エネルギーだけでなく**運動量**も運びます。マクスウェル方程式から、真空の電磁波が運ぶ運動量の大きさは、エネルギー $U$ に対して $U/c$ であることが導けます（この回では結果だけ使います。光の粒（光子）で考えても、エネルギー $U$ の光子の運動量は $U/c$ で同じ形になります）。

光が物に当たって吸われると、物は運動量をもらい、押されます。強さ $I$ の光が、面積 $A$ の面にまっすぐ当たると、1秒に届くエネルギーは $IA$、運動量は $IA/c$ です。運動量の変わる割合が力なので、

- すべて吸う面：力 $F=IA/c$、圧力（**放射圧**）$P=I/c$
- すべて跳ね返す鏡：跳ね返った光が逆向きの運動量をもって出ていくので、もらう運動量は2倍で、$P=2I/c$

単位は $\mathrm{(W/m^2)/(m/s)}=\mathrm{(J/s)\cdot s/m^3}=\mathrm{J/m^3}=\mathrm{N\,m/m^3}=\mathrm{N/m^2}=\mathrm{Pa}$ で、圧力の単位になっています（エネルギー密度と同じ単位でもあります）。

```python
P_absorb = I_sun / c
P_mirror = 2 * I_sun / c
print(f"太陽の光（1 au）の放射圧：吸う面 {P_absorb:.2e} Pa、鏡 {P_mirror:.2e} Pa")
print(f"大気の圧力 {const.atm:.3e} Pa の {P_absorb / const.atm:.1e} 倍")

A_sail = 14.0 * 14.0             # 一辺 14 m の正方形の帆 [m²]
F_sail = P_mirror * A_sail
print(f"一辺 14 m の完全な鏡の帆に、太陽の光がまっすぐ当たるときの力 = {F_sail * 1e3:.2f} mN")
```

太陽の光の放射圧は、吸う面で約 $4.5\times10^{-6}\ \mathrm{Pa}$ と、大気の圧力の約 $4.5\times10^{-11}$ 倍しかありません。日なたで押されるのを感じないのは、このためです。

それでも、空気の抵抗も摩擦もない宇宙では、この小さな力を長い時間かけ続けると、燃料なしで速さを変えられます。大きく薄い膜の帆で光を受けて進む宇宙船を、**ソーラーセイル**と呼びます。日本の宇宙航空研究開発機構（JAXA）の小型ソーラー電力セイル実証機「IKAROS（イカロス）」は、2010年に打ち上げられ、一辺 約 $14\ \mathrm m$ の正方形の帆を広げて、太陽の光の圧力で軌道を変えることを惑星の間の宇宙で初めて確かめました。上の計算では、一辺 $14\ \mathrm m$ の完全な鏡に光がまっすぐ当たっても、力は約 $1.8\ \mathrm{mN}$（$1$ 円玉 $1\ \mathrm g$ にかかる重力 約 $10\ \mathrm{mN}$ の5分の1以下）です。本物の帆は光を斜めに受け、すべては跳ね返さないので、力はこれより小さくなります。

### やってみよう

$1\ \mathrm{mW}$ のレーザーポインタの光を、すべて跳ね返す小さな鏡に当てたときの力を計算しましょう（光の強さではなく、出力 $P_{\mathrm{laser}}$ から、力 $=2P_{\mathrm{laser}}/c$ と出せます）。$1\ \mathrm{mg}$ の物にかかる重力と比べると、どれくらいでしょうか。

## 境目で跳ね返る割合：まっすぐ当たるとき

窓ガラスには、昼でも自分の姿がうっすら映ります。光の一部が、ガラスの表面で跳ね返っているからです。第23回の FDTD 法の計算でも、物質の境目で山の一部が跳ね返り、電場の向きが逆になりました。その割合を式で出します。

屈折率 $n_1$ の物質（$x<0$）から、屈折率 $n_2$ の物質（$x>0$）へ、平面波が境目にまっすぐ（境目の面に垂直に）当たるとします。境目の両側には、次の3つの波があります（どれも電場は $y$ の向き、磁場は $z$ の向き。振幅は符号つきの数）。

- 来る波（$+x$ へ進む）：電場 $E_{\mathrm i}$、磁場 $cB=n_1E_{\mathrm i}$
- 跳ね返る波（$-x$ へ進む）：電場 $E_{\mathrm r}$、磁場 $cB=-n_1E_{\mathrm r}$
- 通り抜ける波（$+x$ へ進む）：電場 $E_{\mathrm t}$、磁場 $cB=n_2E_{\mathrm t}$

物質の中では速さが $c/n$ なので、$B=E/(c/n)=nE/c$ です。跳ね返る波の磁場にマイナスが付くのは、進む向きが $\vec E\times\vec B$ の向きで、$-x$ へ進むには $\hat y\times(-\hat z)=-\hat x$ でなければならないからです（第23回で、壁で跳ね返った山の電場と磁場の向きを見たのと同じです）。

境目では、次の2つの条件が成り立ちます。

- **境目の面に沿った電場は、両側で同じ**：境目をまたぐ細長い長方形の道でファラデーの法則（第19回「電場が変わっても磁場ができる（変位電流）と、マクスウェル方程式（積分の形）」の積分の形）を使い、長方形の幅を $0$ に近づけると、長方形を貫く磁束が $0$ になるので、両側の長い辺に沿った電場の線積分が打ち消し合う必要がある
- **境目の面に沿った磁場は、両側で同じ**：同じ長方形でアンペール・マクスウェルの法則を使うと、幅を $0$ にしたとき、電場の流束も、長方形を貫く電流も $0$ になる。物質が磁石にならず（$\mu\approx\mu_0$）、境目の面そのものに電流が流れていないときに成り立つ（電気抵抗が $0$ の理想的な金属の表面では、面に電流が流れるので成り立たない）

$x=0$ で、左側は来る波と跳ね返る波の和、右側は通り抜ける波だけなので、

$$E_{\mathrm i}+E_{\mathrm r}=E_{\mathrm t},\qquad n_1E_{\mathrm i}-n_1E_{\mathrm r}=n_2E_{\mathrm t}$$

です。2つの式から $E_{\mathrm r}$ と $E_{\mathrm t}$ を求めます。

```python
n1, n2 = sp.symbols("n_1 n_2", positive=True)
Ei, Er, Et = sp.symbols("E_i E_r E_t")
sol = sp.solve([sp.Eq(Ei + Er, Et), sp.Eq(n1 * (Ei - Er), n2 * Et)], [Er, Et])
r_amp = sp.simplify(sol[Er] / Ei)
t_amp = sp.simplify(sol[Et] / Ei)
print("r = E_r / E_i =", r_amp)
print("t = E_t / E_i =", t_amp)

# 強さの割合。物質の中の強さは ½ n c ε0 E0² なので、通り抜ける側には n2/n1 が付く
R_n = sp.simplify(r_amp ** 2)
T_n = sp.simplify(n2 / n1 * t_amp ** 2)
print("R =", sp.factor(R_n), "、T =", sp.factor(T_n), "、R + T =", sp.simplify(R_n + T_n))
```

電場の振幅の比は

$$r=\frac{E_{\mathrm r}}{E_{\mathrm i}}=\frac{n_1-n_2}{n_1+n_2},\qquad t=\frac{E_{\mathrm t}}{E_{\mathrm i}}=\frac{2n_1}{n_1+n_2}$$

です。跳ね返る強さの割合（**反射率**）$R$ と、通り抜ける強さの割合（**透過率**）$T$ は、強さの比です。強さは $\tfrac12nc\varepsilon_0E_0^2$ なので、跳ね返る側は同じ物質で $R=r^2$、通り抜ける側は物質が違うので $n_2/n_1$ が付いて $T=\dfrac{n_2}{n_1}t^2$ です。

$$R=\left(\frac{n_1-n_2}{n_1+n_2}\right)^2,\qquad T=\frac{4n_1n_2}{(n_1+n_2)^2},\qquad R+T=1$$

$R+T=1$ は、境目でエネルギーが増えも減りもしないことを表しています（吸収を入れていないので）。$T$ を $t^2$ だと思うと、$R+t^2\ne1$ になってしまいます。物質の中の強さの式に $n$ が付くことが、ここで効いています。

式から読み取れることです。

- $n_1<n_2$（空気からガラスへのように、遅い物質に入る）では $r<0$ で、跳ね返る波の電場の向きが逆になる。$n_1>n_2$（ガラスから空気へ）では $r>0$ で、向きはそのまま。第23回の例題4で、板の前の面と後ろの面で跳ね返った山の向きが逆だったのは、このため
- $R$ は $n_1$ と $n_2$ を入れかえても同じ。空気からガラスに入るときも、ガラスから空気に出るときも、まっすぐ当たるなら同じ割合で跳ね返る
- $n_1=n_2$ なら $R=0$。屈折率が違うことが跳ね返りの原因

```python
def R_normal(n1, n2):
    """まっすぐ当たるときの反射率"""
    return ((n1 - n2) / (n1 + n2)) ** 2


for name, nn in [("水", 1.33), ("ガラス", 1.5), ("ダイヤモンド", 2.42)]:
    print(f"空気 → {name}（n = {nn}）：R = {R_normal(1.0, nn) * 100:.1f} %")

n_list = np.linspace(1, 4, 300)
plt.figure(figsize=(6, 3.5))
plt.plot(n_list, R_normal(1.0, n_list) * 100)
for name, nn in [("水", 1.33), ("ガラス", 1.5), ("ダイヤモンド", 2.42)]:
    plt.plot(nn, R_normal(1.0, nn) * 100, "o")
    plt.annotate(name, (nn, R_normal(1.0, nn) * 100), textcoords="offset points", xytext=(5, -12))
plt.xlabel("物質の屈折率 n2（空気 n1 = 1 から入る）")
plt.ylabel("反射率 R [%]")
plt.title("まっすぐ当たるときの反射率")
plt.show()
```

ふつうのガラス（目に見える光で $n\approx1.5$）では、1つの面で約 $4$ % が跳ね返ります。窓ガラスには表と裏の2つの面があるので、合わせて約 $8$ % です。昼は外からの光のほうがずっと強いので、映った姿はうっすらとしか見えません。夜に部屋の中が明るいと、窓が鏡のようになります。ダイヤモンドは屈折率が大きいので約 $17$ % 跳ね返り、よく光ります（ダイヤモンドの輝きには、中での全反射も効いています）。眼鏡やカメラのレンズには、この跳ね返りを減らす薄い膜（反射防止の膜）をつけたものが多くあります。

ここでの屈折率は、目に見える光での値です。第23回で述べたように、屈折率は周波数で変わるので、たとえば電子レンジのマイクロ波に対する水は、まったく違う値になります。

### やってみよう

`R_normal(1.5, 1.0)`（ガラスから空気へ）を計算して、`R_normal(1.0, 1.5)` と同じになることを確かめましょう。電場の振幅の比 $r$ の符号は、どちらの向きで負になるでしょうか。

## FDTD 法で確かめる：計算でも 4 % になるか

第23回の1次元の FDTD 法（電場と磁場を半刻みずらして交互に進める計算）を、この回でも使います。境界の条件も反射の式も使わず、2つの回転の式を進めるだけで、跳ね返る割合が $R=\left(\frac{n_1-n_2}{n_1+n_2}\right)^2$ になるかを確かめます。

第23回と同じく、磁場は $c$ を掛けた $cB$（単位 V/m）で持ちます。屈折率 $n(x)$ の物質では、電場の更新の式の $S$ を $S/\varepsilon_r=S/n^2$ にします。最初の山は、$+x$ へ進む形（物質の中なら $cB=nE$）で置きます。エネルギーは、1次元なので断面 $1\ \mathrm{m^2}$ あたりで、エネルギー密度 $\tfrac12\varepsilon_r\varepsilon_0E^2+\tfrac12\varepsilon_0(cB)^2$（$B^2/(2\mu_0)=\varepsilon_0(cB)^2/2$）を $x$ で足します。

```python
def fdtd_1d(L, dx, S, t_end, shape, n_of_x):
    """1次元の FDTD（Yee の格子、第23回と同じ）。E_y は x_j = j dx、cB_z は x_{j+1/2}（どちらも V/m）。
    両端は E_y = 0（金属の壁）。S = c dt / dx。shape(x)：最初の電場の山 [V/m]。
    n_of_x(x)：場所ごとの屈折率（ε_r = n²）。最初の山は +x へ進む形で置く。
    戻り値：E の位置、cB の位置、最後の E、最後の cB、E の点での ε_r"""
    X_E = np.arange(0.0, L + dx / 2, dx)
    X_B = X_E[:-1] + dx / 2
    epsr_E = n_of_x(X_E) ** 2
    n_B = n_of_x(X_B)
    dt = S * dx / c
    E = shape(X_E)
    E[0] = E[-1] = 0.0
    cB = n_B * shape(X_B + c * dt / (2 * n_B))     # 時刻 −dt/2 の、+x へ進む山（物質の中では cB = nE）
    for _ in range(int(round(t_end / dt))):
        cB -= S * (E[1:] - E[:-1])                              # ファラデーの法則
        E[1:-1] -= (S / epsr_E[1:-1]) * (cB[1:] - cB[:-1])      # アンペール・マクスウェルの法則
    return X_E, X_B, E, cB, epsr_E


def field_energy(E, cB, epsr_E, dx, mask_E, mask_B):
    """断面 1 m² あたりの場のエネルギー [J/m²]（mask で選んだ範囲だけ足す）"""
    return (np.sum(0.5 * eps0 * epsr_E[mask_E] * E[mask_E] ** 2) + np.sum(0.5 * eps0 * cB[mask_B] ** 2)) * dx


x_b = 3.0                       # 境目の位置 [m]


def pulse(xx):
    """幅 σ = 10 cm、中心 1.5 m、高さ 1 V/m の電場の山"""
    return np.exp(-(xx - 1.5) ** 2 / (2 * 0.1 ** 2))


def reflection_test(n1, n2, dx, t_end=9e-9):
    """n1 の物質から n2 の物質へ山を送り、跳ね返った山の高さと、跳ね返り・通り抜けたエネルギーの割合を返す"""
    n_of_x = lambda xx: np.where(xx > x_b, n2, n1)
    X_E, X_B, E, cB, epsr_E = fdtd_1d(6.0, dx, 0.5, 0.0, pulse, n_of_x)         # 最初の様子
    U0 = field_energy(E, cB, epsr_E, dx, X_E >= 0, X_B >= 0)
    X_E, X_B, E, cB, epsr_E = fdtd_1d(6.0, dx, 0.5, t_end, pulse, n_of_x)       # 分かれた後
    left_E, left_B = X_E < x_b, X_B < x_b
    peak_r = E[left_E][np.argmax(np.abs(E[left_E]))]
    R_num = field_energy(E, cB, epsr_E, dx, left_E, left_B) / U0
    T_num = field_energy(E, cB, epsr_E, dx, ~left_E, ~left_B) / U0
    return X_E, E, peak_r, R_num, T_num


X_E, E_end, peak_r, R_num, T_num = reflection_test(1.0, 1.5, 0.005)
plt.figure(figsize=(9, 3.5))
plt.axvspan(x_b, 6.0, color="lightblue", alpha=0.5, label="n = 1.5 の物質")
plt.plot(X_E, pulse(X_E), "--", color="gray", label="t = 0")
plt.plot(X_E, E_end, label="t = 9 ns")
plt.xlabel("位置 x [m]")
plt.ylabel("電場 E_y [V/m]")
plt.title("空気からガラス（n = 1.5）へ：跳ね返った山と通り抜けた山")
plt.legend(fontsize=8)
plt.show()

print(f"跳ね返った山の高さ = {peak_r:+.4f} V/m（r = (n1−n2)/(n1+n2) = {(1 - 1.5) / 2.5:+.4f}）")
print(f"跳ね返ったエネルギーの割合 = {R_num:.4f}（R = {R_normal(1.0, 1.5):.4f}）")
print(f"通り抜けたエネルギーの割合 = {T_num:.4f}、合計 = {R_num + T_num:.4f}")
```

跳ね返った山は、高さが約 $-0.2\ \mathrm{V/m}$（向きが逆で、高さは $1/5$）で、エネルギーの割合は約 $0.04$ です。式から出した $r=-0.2$、$R=0.04$ に合います。通り抜けた山は高さ $t=0.8$ ですが、エネルギーの割合は $0.96$ で、合計は $1$ です（$T=\frac{n_2}{n_1}t^2=1.5\times0.64=0.96$）。

数値で解いたので、刻みを変えて答えがどう変わるかも見ておきます。

```python
for dx in [0.02, 0.01, 0.005]:
    _, _, peak_r, R_num, T_num = reflection_test(1.0, 1.5, dx)
    print(f"dx = {dx * 100:3.1f} cm：r = {peak_r:+.5f}、R = {R_num:.5f}（式の値 0.04000）、R + T = {R_num + T_num:.5f}")
```

刻みを細かくするほど、$R$ は式の値 $0.04$ に近づきます（$\Delta x=2\ \mathrm{cm}$ でも、ずれは $0.0006$ ほど）。山の幅（$10\ \mathrm{cm}$）や物質の中の山の幅（その $1/n$）に比べて刻みが十分細かければ、差分の計算は境界の条件の式と同じ答えを出す、ということです。

### やってみよう

`reflection_test(1.0, 1.33, 0.005)`（空気から水へ）で、$R$ が約 $2$ % になるかを確かめましょう。`reflection_test(1.0, 10.0, 0.005)` のように $n_2$ を大きくすると、どうなるでしょうか。物質の中の山の幅は $1/n$ に縮むので、$n_2$ が大きいと、刻みに対して山が細くなりすぎて、答えがずれ始めます。`dx` を小さくして確かめてみましょう（計算に少し時間がかかります）。

## 金属で跳ね返る

鏡は、ガラスの裏に銀やアルミニウムの薄い膜をつけたものです。磨いた銀やアルミニウムは、目に見える光の9割以上を跳ね返します。

電気抵抗が $0$ の理想的な金属では、第23回で見たように、表面に沿った電場が $0$ になります（金属の中の電子がすぐに動いて、打ち消すため）。上の式で、$n_2$ をとても大きくすると、$r=\frac{n_1-n_2}{n_1+n_2}\to-1$、$R\to1$ で、「電場の向きが逆になってすべて跳ね返る」という第23回の結果と同じになります（これは極限の形として見るもので、金属の中の電場は、本当は屈折率が一定の物質の式では表せません）。

```python
for n_big in [10, 100, 1000]:
    print(f"n2 = {n_big:5d}：r = {(1 - n_big) / (1 + n_big):+.4f}、R = {R_normal(1.0, n_big):.4f}")
```

本物の金属では、光は表面のごく薄い層（目に見える光で厚さ 10〜数十 nm ほど）までしか入りこめず、そこに入った光の一部を、電子の動きを通して熱に変えます。そのため、跳ね返るのは $100$ % より少し少なくなります。この吸収は、この回では扱いません。

身近な例として、電子レンジの扉の窓には、細かい穴の開いた金属の網があります。穴の大きさ（数 mm）は、マイクロ波の波長（約 $12\ \mathrm{cm}$）よりずっと小さいので、マイクロ波にとっては金属の板と同じように働き、跳ね返します。一方、波長 $0.5\ \mathrm{\mu m}$ ほどの目に見える光は穴を通るので、中が見えます。

## 偏光：電場はどの向きに揺れているか

ここまでは、電場がずっと $y$ の向きだけに揺れる波を考えてきました。進む向き（$x$）に垂直な向きは $y$ と $z$ の2つがあるので、一般には電場は

$$E_y=E_{0y}\cos(kx-\omega t),\qquad E_z=E_{0z}\cos(kx-\omega t+\delta)$$

のように、2つの向きの揺れの重ね合わせです（$\delta$ は2つの揺れの位相のずれ）。電場がどの向きにどう揺れるかを、**偏光**と言います。

- **直線偏光**：$\delta=0$（または $\pi$）。電場はいつも同じ1本の線の上で揺れる
- **円偏光**：$E_{0y}=E_{0z}$、$\delta=\pm\pi/2$。電場の大きさは変わらず、向きが1周期で1回転する
- **楕円偏光**：それ以外。電場の先は楕円を描く

ある1点（$x=0$）で、電場の矢印の先が時間とともにどう動くかを描きます。図は、$y$ を右、$z$ を上にとっているので、波の進む向き（$+x$）は紙面から手前に向かう向き、つまり「向かってくる波を正面から見た」図です。

```python
ts = np.linspace(0, 1, 200)                     # 1周期を 1 とした時刻
cases_pol = [("直線偏光（δ = 0、45° の向き）", 1.0, 1.0, 0.0),
             ("円偏光（δ = π/2）", 1.0, 1.0, np.pi / 2),
             ("楕円偏光（δ = π/4）", 1.0, 1.0, np.pi / 4)]

fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
for ax, (name, Ay, Az, d) in zip(axes, cases_pol):
    Ey_t = Ay * np.cos(-2 * np.pi * ts)          # x = 0 で cos(kx − ωt) = cos(−ωt)
    Ez_t = Az * np.cos(-2 * np.pi * ts + d)
    ax.plot(Ey_t, Ez_t, color="lightgray")
    for tk, col in zip([0, 0.1, 0.2], ["tab:blue", "tab:orange", "tab:green"]):
        ey, ez = Ay * np.cos(-2 * np.pi * tk), Az * np.cos(-2 * np.pi * tk + d)
        ax.annotate("", xy=(ey, ez), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=col, lw=2))
        ax.plot([], [], color=col, label=f"t = {tk:.1f} 周期")
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-1.3, 1.3)
    ax.set_aspect("equal")
    ax.set_xlabel("E_y [V/m]")
    ax.set_ylabel("E_z [V/m]")
    ax.set_title(name, fontsize=10)
axes[0].legend(fontsize=8, loc="lower right")
plt.tight_layout()
plt.show()
```

直線偏光では、矢印は斜め $45^\circ$ の線の上を行ったり来たりし、長さが変わります。円偏光では、矢印の長さは変わらず、この図では反時計回りに回ります。円偏光の「右回り」「左回り」の呼び方は、どちらから見るかで分野によって逆の決まりがあるので、使うときはどちらから見た回り方かを確かめる必要があります。

動きで見ておきます（この回のアニメーションはこれだけです）。

```python
fig, axes = plt.subplots(1, 2, figsize=(7, 3.6))
arrows = []
for ax, (name, Ay, Az, d) in zip(axes, [cases_pol[0], cases_pol[1]]):
    ax.plot(Ay * np.cos(-2 * np.pi * ts), Az * np.cos(-2 * np.pi * ts + d), color="lightgray")
    arr = ax.annotate("", xy=(Ay, Az * np.cos(d)), xytext=(0, 0),
                      arrowprops=dict(arrowstyle="->", color="tab:blue", lw=2.5))
    arrows.append((arr, Ay, Az, d))
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-1.3, 1.3)
    ax.set_aspect("equal")
    ax.set_xlabel("E_y [V/m]")
    ax.set_ylabel("E_z [V/m]")
    ax.set_title(name, fontsize=9)
plt.tight_layout()


def update_pol(i):
    tt = i / 40
    for arr, Ay, Az, d in arrows:
        arr.xy = (Ay * np.cos(-2 * np.pi * tt), Az * np.cos(-2 * np.pi * tt + d))
    return [a[0] for a in arrows]


anim = animation.FuncAnimation(fig, update_pol, frames=40, interval=80)
plt.close(fig)   # 止まった図を別に出さないため
HTML(anim.to_jshtml())
```

太陽や電球の光は、たくさんの原子がばらばらに出した光の集まりで、偏光の向きが短い時間ででたらめに変わります。どの向きにもかたよっていないこのような光を、**偏光していない光**（自然光）と呼びます。一方、レーザーの多くや、液晶の画面から出る光は、直線偏光になっています。

### やってみよう

`cases_pol` の円偏光の $\delta$ を `-np.pi / 2` にして、回る向きが逆になることを確かめましょう。$E_{0z}$ を `0.5` にした円偏光（$\delta=\pi/2$）は、どんな形になるでしょうか。

## 偏光板とマリュスの法則

**偏光板**は、ある1つの向き（**透過軸**）の電場の揺れだけを通し、それに垂直な向きの揺れを吸う板です。理想的な偏光板を考えます。

直線偏光の光（電場の振幅 $E_0$）が、偏光の向きと透過軸が角度 $\theta$ をなす偏光板に当たると、電場を透過軸の向きとそれに垂直な向きに分けたうちの、透過軸の向きの成分 $E_0\cos\theta$ だけが通ります。強さは電場の2乗に比例するので、

$$I=I_0\cos^2\theta$$

です。これを**マリュスの法則**と呼びます（1809年ごろにマリュスが見つけた）。通った光は、透過軸の向きの直線偏光になります。

偏光していない光を通すと、偏光の向きがでたらめなので、$\cos^2\theta$ をいろいろな角度で平均することになり、強さは $\tfrac12$ になります。乱数で、たくさんの向きの光を作って確かめます。

```python
rng = np.random.default_rng(0)
angles = rng.uniform(0, 2 * np.pi, 100_000)      # でたらめな偏光の向き [rad]
print(f"偏光していない光が1枚目を通る割合 = {np.mean(np.cos(angles) ** 2):.4f}（理論 0.5）")


def through_polarizers(axes_deg, I0=1.0):
    """偏光していない強さ I0 の光を、透過軸の角度が axes_deg [°] の偏光板に順に通したときの強さ"""
    I = I0 / 2                                     # 1枚目：半分
    for a_prev, a_next in zip(axes_deg[:-1], axes_deg[1:]):
        I *= np.cos(np.radians(a_next - a_prev)) ** 2   # 2枚目から：マリュスの法則
    return I


print(f"2枚（0°, 90°）：I/I0 = {through_polarizers([0, 90]):.3f}")
print(f"3枚（0°, 45°, 90°）：I/I0 = {through_polarizers([0, 45, 90]):.3f}")

theta_mid = np.linspace(0, 90, 181)
plt.figure(figsize=(6, 3.5))
plt.plot(theta_mid, [through_polarizers([0, th, 90]) for th in theta_mid])
plt.xlabel("真ん中の偏光板の角度 θ [°]（1枚目 0°、3枚目 90°）")
plt.ylabel("通った強さ I / I0")
plt.title("直交した2枚の偏光板の間に、もう1枚はさむ")
plt.show()
```

- 透過軸が直交した2枚（$0^\circ$ と $90^\circ$）では、光はまったく通らない
- その間に3枚目を $45^\circ$ ではさむと、$\tfrac12\cos^245^\circ\cos^245^\circ=\tfrac18$ が通る。板を足したのに、明るくなる。真ん中の板が、偏光の向きを $45^\circ$ 回した直線偏光を作り直すため
- 真ん中の板の角度 $\theta$ を変えると、$\tfrac12\cos^2\theta\cos^2(90^\circ-\theta)=\tfrac18\sin^22\theta$ で、$45^\circ$ のときに一番明るい

本物の偏光板は、透過軸の向きの光も少し吸うので、偏光していない光を通す割合は半分より少し少なくなります。

身近な確かめ方として、偏光サングラスを通してスマホやパソコンの液晶の画面を見ながら、サングラスを回すと、ある向きで画面が暗くなることがあります（多くの液晶の画面の光が直線偏光のため。画面の種類や向きによって違います）。

### やってみよう

`through_polarizers([0, 30, 60, 90])`（4枚を $30^\circ$ ずつ）の値を予想してから計算しましょう。3枚（$45^\circ$ ずつ）より明るくなるでしょうか。

## 斜めに当たるとき：フレネルの式とブルースター角

光が境目に斜めに当たるときは、跳ね返る割合が、電場の向きによって変わります。言葉を決めます。

- **入射面**：来る光の進む向きと、境目の面に立てた垂線とを含む平面（来る光・跳ね返る光・通り抜ける光は、みなこの面の中を進む）
- **入射角** $\theta_{\mathrm i}$：来る光の進む向きと、垂線とのなす角。屈折の角 $\theta_{\mathrm t}$ は、スネルの法則 $n_1\sin\theta_{\mathrm i}=n_2\sin\theta_{\mathrm t}$ で決まる（教材3 第12回）
- **s 偏光**：電場が入射面に**垂直**な直線偏光（ドイツ語の senkrecht＝垂直、の頭文字）。境目の面に沿った向きになる
- **p 偏光**：電場が入射面に**平行**（parallel）な直線偏光

どんな偏光も、s 偏光と p 偏光の重ね合わせで書けるので、この2つを別々に考えれば十分です。

まっすぐ当たるときと同じ境界の条件（面に沿った電場と磁場が両側で同じ）を、斜めの場合に使うと、振幅の比として次の**フレネルの式**が出ます（物質が磁石にならない場合。導き方は扱わず、結果だけ使います）。

$$r_{\mathrm s}=\frac{n_1\cos\theta_{\mathrm i}-n_2\cos\theta_{\mathrm t}}{n_1\cos\theta_{\mathrm i}+n_2\cos\theta_{\mathrm t}},\qquad r_{\mathrm p}=\frac{n_2\cos\theta_{\mathrm i}-n_1\cos\theta_{\mathrm t}}{n_2\cos\theta_{\mathrm i}+n_1\cos\theta_{\mathrm t}}$$

反射率は $R_{\mathrm s}=r_{\mathrm s}^2$、$R_{\mathrm p}=r_{\mathrm p}^2$ です。$r_{\mathrm p}$ の符号は、本によって逆の決め方のものがあります（跳ね返った光の電場の向きをどちらに取るかの約束の違い）。この回の式の決め方では、まっすぐ当たるときに $r_{\mathrm p}=-r_{\mathrm s}$ になります。反射率 $R$ は2乗なので、決め方によりません。まっすぐ当たるとき（$\theta_{\mathrm i}=\theta_{\mathrm t}=0$）は、どちらも $R=\left(\frac{n_1-n_2}{n_1+n_2}\right)^2$ になります。

空気からガラス（$n=1.5$）への反射率を、入射角に対して描きます。コードでは、あとでガラスから空気への場合（ある角度より先で、$\sin\theta_{\mathrm t}>1$ になって屈折の角がなくなる）も扱えるように、$\cos\theta_{\mathrm t}$ を複素数で計算します（複素数は、教材1 第12回「複素数と、指数関数と三角関数をつなぐ式（オイラーの公式）」）。そのときも、反射率は $|r|^2$ で求まります。

```python
def fresnel_R(theta_i, n1, n2):
    """入射角 theta_i [rad] のときの s 偏光と p 偏光の反射率（磁石にならない物質、吸収なし）"""
    theta_i = np.asarray(theta_i, dtype=float)
    cos_i = np.cos(theta_i)
    sin_t = n1 * np.sin(theta_i) / n2                     # スネルの法則
    cos_t = np.sqrt(np.asarray(1 - sin_t ** 2, dtype=complex))   # sin_t > 1 のときは複素数になる
    rs = (n1 * cos_i - n2 * cos_t) / (n1 * cos_i + n2 * cos_t)
    rp = (n2 * cos_i - n1 * cos_t) / (n2 * cos_i + n1 * cos_t)
    return np.abs(rs) ** 2, np.abs(rp) ** 2


n_air, n_glass = 1.0, 1.5
th_deg = np.linspace(0, 89.9, 900)
Rs, Rp = fresnel_R(np.radians(th_deg), n_air, n_glass)
theta_B = np.degrees(np.arctan(n_glass / n_air))

plt.figure(figsize=(7, 4))
plt.plot(th_deg, Rs * 100, label="s 偏光（電場が入射面に垂直）")
plt.plot(th_deg, Rp * 100, label="p 偏光（電場が入射面に平行）")
plt.plot(th_deg, (Rs + Rp) / 2 * 100, "--", color="gray", label="偏光していない光（平均）")
plt.axvline(theta_B, color="k", ls=":", label=f"ブルースター角 {theta_B:.1f}°")
plt.xlabel("入射角 θi [°]")
plt.ylabel("反射率 R [%]")
plt.title("空気からガラス（n = 1.5）へ当たるときの反射率")
plt.legend(fontsize=8)
plt.show()

print(f"θi = 0°：Rs = {Rs[0] * 100:.2f} %、Rp = {Rp[0] * 100:.2f} %")
k_min = np.argmin(Rp)
print(f"Rp が一番小さくなる角度 = {th_deg[k_min]:.1f}°（Rp = {Rp[k_min]:.1e}）、arctan(n2/n1) = {theta_B:.2f}°")
```

グラフから読み取れることです。

- まっすぐ（$0^\circ$）では、s 偏光も p 偏光も $4$ %
- 角度を大きくすると、s 偏光の反射率は増え続ける。p 偏光の反射率はいったん減り、約 $56.3^\circ$ で $0$ になる。この角度を**ブルースター角**と呼ぶ
- すれすれ（$90^\circ$ 近く）では、どちらも $100$ % に近づく。水面や机の面を低い角度から見ると、景色がよく映るのはこのため

ブルースター角は

$$\tan\theta_{\mathrm B}=\frac{n_2}{n_1}$$

で決まります。このとき、跳ね返る向きと屈折して進む向きが直角になります（$\theta_{\mathrm B}+\theta_{\mathrm t}=90^\circ$）。SymPy で、$\tan\theta_{\mathrm i}=n_2/n_1$ のとき $r_{\mathrm p}=0$ になることを確かめます。

```python
th = sp.atan(n2 / n1)                              # tan θ = n2/n1 の角度
sin_t_s = n1 * sp.sin(th) / n2                     # スネルの法則
cos_t_s = sp.sqrt(1 - sin_t_s ** 2)
rp_B = (n2 * sp.cos(th) - n1 * cos_t_s) / (n2 * sp.cos(th) + n1 * cos_t_s)
print("ブルースター角での r_p =", sp.simplify(rp_B))
print("sin θt − cos θB（0 なら θt = 90° − θB）=", sp.simplify(sin_t_s - sp.cos(th)))
```

ブルースター角で偏光していない光を当てると、跳ね返った光には s 偏光しか含まれません。跳ね返りが、偏光を作るのです。

### やってみよう

`fresnel_R` で、ガラスから空気へ（`n1 = 1.5`、`n2 = 1.0`）の反射率を描きましょう。約 $42^\circ$ より先で、s 偏光も p 偏光も $100$ % になります。これが**全反射**で、その角度（**臨界角**）は $\sin\theta_{\mathrm c}=n_2/n_1$ で決まります。光ファイバーは、これを使って光を閉じこめています。ガラスから空気へのブルースター角 $\arctan(1/1.5)$ も、グラフで確かめましょう。

## 実例：水面の照り返しと偏光サングラス

晴れた日の水面や、濡れた道路のぎらつきは、太陽の光が水面で跳ね返ったものです。水（$n\approx1.33$）のブルースター角は約 $53^\circ$ です。水面は水平なので、入射面は鉛直な面になり、s 偏光は電場が**水平**な光です。ブルースター角の近くでは、跳ね返った光はほとんどが電場が水平な光になります。

**偏光サングラス**は、透過軸を縦（鉛直）にした偏光板です。電場が水平な光を吸うので、水面の照り返しを大きく減らします。釣りや運転で、水の中や前がよく見えるようになるのはこのためです。

```python
n_water = 1.33
theta_B_w = np.degrees(np.arctan(n_water))
print(f"水のブルースター角 = {theta_B_w:.1f}°")

th_list = np.array([20, 40, 53, 70, 85])
Rs_w, Rp_w = fresnel_R(np.radians(th_list), 1.0, n_water)
print(" 入射角   水面で跳ね返る割合   跳ね返った光のうち s 偏光   偏光サングラスを通る割合")
for th_i, rs, rp in zip(th_list, Rs_w, Rp_w):
    R_avg = (rs + rp) / 2                         # 偏光していない光：s と p が半分ずつ
    print(f"  {th_i:3d}°        {R_avg * 100:5.1f} %              {rs / (rs + rp) * 100:5.1f} %"
          f"                 {rp / (rs + rp) * 100:5.1f} %")

th_deg_w = np.linspace(0, 89.5, 600)
Rs_w, Rp_w = fresnel_R(np.radians(th_deg_w), 1.0, n_water)
plt.figure(figsize=(7, 3.8))
plt.plot(th_deg_w, (Rs_w + Rp_w) / 2 * 100, label="サングラスなし（偏光していない太陽の光）")
plt.plot(th_deg_w, Rp_w / 2 * 100, label="偏光サングラスあり（p 偏光だけが通る）")
plt.axvline(theta_B_w, color="k", ls=":", label=f"ブルースター角 {theta_B_w:.0f}°")
plt.xlabel("入射角 θi [°]（水面の垂線からの角度）")
plt.ylabel("目に届く照り返し [来た光の %]")
plt.yscale("log")
plt.ylim(1e-3, 100)
plt.title("水面の照り返しと偏光サングラス（理想的な偏光板）")
plt.legend(fontsize=8)
plt.show()
```

- 入射角 $53^\circ$ 前後（水面から見上げて $37^\circ$ くらいの高さの太陽の照り返しを、同じ角度で見るとき）では、跳ね返った光はほぼすべて s 偏光で、偏光サングラスでほとんど消える
- それより大きな入射角（すれすれ）や小さな入射角では、p 偏光も跳ね返るので、消える割合は下がる。それでも、跳ね返った光の半分以上は s 偏光なので（$85^\circ$ でも約6割）、サングラスで照り返しは減る
- 偏光サングラスがない場合でも、照り返しの量は入射角で大きく変わり、まっすぐ見下ろすときは約 $2$ % だが、すれすれでは数十 % になる

空の青い光も、偏光しています。太陽の光が空気の分子で散らされるとき、太陽から $90^\circ$ の向きの空の光が、一番強く直線偏光になります。偏光サングラスをかけて首をかしげると、空の明るさが変わって見えるのはこのためです（くわしい理由はこの回では扱いません）。

## 例題

### 例題1

ダイヤモンド（目に見える光で $n=2.42$）について、空気からまっすぐ当たるときの反射率と、ブルースター角を求めてください。`fresnel_R` で反射率を描いて、p 偏光の反射率が $0$ になる角度を確かめましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。NumPy で、配列 Rp が一番小さくなる所の角度を取り出すには、どの関数を使えばよいですか」

### 例題2

透過軸が直交した2枚の偏光板（$0^\circ$ と $90^\circ$）の間に、何枚かの偏光板を等しい角度ずつずらしてはさみます。全部で $N$ 枚（両端を含む）のとき、偏光していない光の強さ $I_0$ のうち通る割合を、`through_polarizers` を使って $N=2,3,5,11,101$ で計算し、$N$ を増やすとどうなるかを答えてください。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。0° から 90° まで、両端を含めて N 個の等しい間隔の角度を NumPy で作るには、どう書けばよいですか」

### 例題3

一辺 $14\ \mathrm m$ の正方形で、光をすべて跳ね返す帆に、太陽の光がまっすぐ当たるとします。帆と宇宙船の質量を、仮に合わせて $300\ \mathrm{kg}$ とします。(a) 地球の近く（$1\ \mathrm{au}$）での加速度を求め、その加速度で $1$ 日、$1$ 年押し続けると速さがどれだけ変わるかを計算してください（向きは変わらないとする）。(b) 火星の近く（太陽から約 $1.52\ \mathrm{au}$）では、力は何倍になるでしょうか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。太陽からの距離が 1.52 倍になると、太陽の光の強さはどう変わりますか。どんな理由からですか」

### 例題4

FDTD 法で、ガラス（$n=1.5$）の中から空気へ、山を送ります。`reflection_test` と同じやり方で、$x<3\ \mathrm m$ をガラス、$x>3\ \mathrm m$ を空気にし（`reflection_test(1.5, 1.0, 0.005, t_end=...)`）、跳ね返った山の高さとエネルギーの割合を求めてください。ガラスの中では山が遅いので、境目に着いて十分に分かれるまでの時刻 `t_end` を、自分で見積もってから決めます。空気からガラスのときと比べて、跳ね返った山の向きと、跳ね返るエネルギーの割合は、どう違うでしょうか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。屈折率 1.5 のガラスの中を、光の山が 1.5 m 進むのにかかる時間を求めるには、どう計算すればよいですか」

## この回のポイント

- 電磁波のエネルギー密度は $u=\tfrac12\varepsilon_0E^2+B^2/(2\mu_0)$ で、平面波では電場と磁場が半分ずつ。流れはポインティングベクトル $\vec S=\vec E\times\vec B/\mu_0$ で、向きは進む向き、強さ（時間平均）は真空で $I=\tfrac12c\varepsilon_0E_0^2$、屈折率 $n$ の物質の中で $\tfrac12nc\varepsilon_0E_0^2$。太陽の光（$1361\ \mathrm{W/m^2}$）の電場は実効値で約 $700\ \mathrm{V/m}$。光は運動量 $U/c$ を運び、放射圧は吸う面で $I/c$、鏡で $2I/c$
- まっすぐ当たるときの反射率は $R=\left(\frac{n_1-n_2}{n_1+n_2}\right)^2$（境目に沿った電場と磁場が両側で同じ、という条件から）。ガラスで約 $4$ %、遅い物質に入るときは電場の向きが逆になる。FDTD 法の計算も同じ値を出す
- 偏光には直線・円・楕円がある。偏光板を通る強さは $I_0\cos^2\theta$（マリュスの法則）。斜めに当たるとき、p 偏光（電場が入射面に平行）の反射率は、ブルースター角 $\tan\theta_{\mathrm B}=n_2/n_1$ で $0$ になる。水面の照り返しは s 偏光（電場が水平）が多いので、縦の偏光板（偏光サングラス）で減らせる

## 解答

### 例題1の解答

```python
n_dia = 2.42
print(f"まっすぐ当たるときの反射率 = {R_normal(1.0, n_dia) * 100:.1f} %")
print(f"ブルースター角 = arctan(2.42) = {np.degrees(np.arctan(n_dia)):.1f}°")

th_deg_d = np.linspace(0, 89.9, 2000)
Rs_d, Rp_d = fresnel_R(np.radians(th_deg_d), 1.0, n_dia)
print(f"Rp が一番小さくなる角度 = {th_deg_d[np.argmin(Rp_d)]:.1f}°")

plt.figure(figsize=(6, 3.5))
plt.plot(th_deg_d, Rs_d * 100, label="s 偏光")
plt.plot(th_deg_d, Rp_d * 100, label="p 偏光")
plt.xlabel("入射角 θi [°]")
plt.ylabel("反射率 R [%]")
plt.title("空気からダイヤモンド（n = 2.42）へ")
plt.legend()
plt.show()
```

まっすぐ当たるときは約 $17$ % で、ガラスの4倍ほど跳ね返ります。ブルースター角は約 $67.5^\circ$ で、グラフでも p 偏光の反射率がその角度で $0$ になります。屈折率が大きいほど、ブルースター角は $90^\circ$ に近づきます。

### 例題2の解答

```python
for N in [2, 3, 5, 11, 101]:
    axes_deg = np.linspace(0, 90, N)
    print(f"N = {N:3d}（{90 / (N - 1):5.1f}° ずつ）：I/I0 = {through_polarizers(axes_deg):.4f}")
```

$N=2$ では $0$、$N=3$ では $0.125$、$N=5$ では約 $0.27$、$N=11$ では約 $0.39$、$N=101$ では約 $0.49$ です。1枚あたりの角度 $90^\circ/(N-1)$ が小さいほど、各板で減る割合 $\cos^2$ が $1$ に近づき、$N$ を増やすと、通る割合は1枚目を通った $\tfrac12$ に近づいていきます。偏光の向きを、少しずつ $90^\circ$ 回したことになります。

### 例題3の解答

```python
A_sail = 14.0 * 14.0               # 帆の面積 [m²]
m_ship = 300.0                     # 仮の質量 [kg]
F_1au = 2 * I_sun / c * A_sail     # 完全な鏡、まっすぐ当たる
a_1au = F_1au / m_ship
day, year = 86400.0, 365.25 * 86400.0
print(f"(a) 力 = {F_1au * 1e3:.2f} mN、加速度 = {a_1au:.2e} m/s²")
print(f"    1日で {a_1au * day:.2f} m/s、1年で {a_1au * year:.0f} m/s 速さが変わる")
print(f"(b) 1.52 au では、力は 1/1.52² = {1 / 1.52 ** 2:.2f} 倍（{F_1au / 1.52 ** 2 * 1e3:.2f} mN）")
```

(a) 力は約 $1.8\ \mathrm{mN}$、加速度は約 $6\times10^{-6}\ \mathrm{m/s^2}$ です。1日では約 $0.5\ \mathrm{m/s}$ しか変わりませんが、1年押し続けると約 $190\ \mathrm{m/s}$ になります。燃料が要らないので、長く押し続けられるのがソーラーセイルの強みです（本当は、軌道を回る間に太陽からの距離や帆の向きが変わるので、この計算は目安です）。(b) 光は球面に広がるので、強さは距離の2乗に反比例し、$1/1.52^2\approx0.43$ 倍になります。太陽から遠いほど、ソーラーセイルは押す力が弱くなります。

### 例題4の解答

```python
# ガラスの中の速さは c/1.5 = 2.0e8 m/s。山（中心 1.5 m）が境目（3 m）まで 1.5 m 進むのに 7.5 ns。
# 跳ね返った山が境目から十分離れるまで、さらに 3 ns ほど待つ
X_E4, E4, peak_r4, R4, T4 = reflection_test(1.5, 1.0, 0.005, t_end=11e-9)
print(f"跳ね返った山の高さ = {peak_r4:+.4f} V/m（r = (n1−n2)/(n1+n2) = {(1.5 - 1.0) / 2.5:+.4f}）")
print(f"跳ね返ったエネルギーの割合 = {R4:.4f}、通り抜けた割合 = {T4:.4f}、合計 = {R4 + T4:.4f}")

plt.figure(figsize=(9, 3.5))
plt.axvspan(0, x_b, color="lightblue", alpha=0.5, label="n = 1.5 の物質")
plt.plot(X_E4, pulse(X_E4), "--", color="gray", label="t = 0")
plt.plot(X_E4, E4, label="t = 11 ns")
plt.xlabel("位置 x [m]")
plt.ylabel("電場 E_y [V/m]")
plt.title("ガラスから空気へ：跳ね返った山は向きがそのまま")
plt.legend(fontsize=8)
plt.show()
```

跳ね返った山は高さ約 $+0.2\ \mathrm{V/m}$ で、向きは逆になりません（空気からガラスのときは $-0.2$）。跳ね返るエネルギーの割合は、どちらの向きでも約 $0.04$ で同じです。$r=\frac{n_1-n_2}{n_1+n_2}$ は $n_1$ と $n_2$ を入れかえると符号だけが変わり、$R=r^2$ は変わらないためです。通り抜けた山は、空気の中では速いので、ガラスの中のときより幅が $1.5$ 倍に広がり、高さは $t=2n_1/(n_1+n_2)=1.2$ です。高さが $1$ を超えても、エネルギーの割合は $T=\frac{n_2}{n_1}t^2=\frac{1}{1.5}\times1.44=0.96$ で、合計は $1$ になります。

次の回：第25回「通してやってみる」
