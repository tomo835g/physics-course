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

# 教材5「熱力学」第3回　気体の状態を表す式（理想気体の状態方程式）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/5_thermodynamics/03_ideal_gas.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

## この回でできるようになること

- 圧力・物質量・絶対温度を使って、気体の状態を $pV = nRT$ で計算できる（ゲージ圧と絶対圧の区別を含む）
- ボイルの法則・シャルルの法則を、データから確かめ、1つの式にまとまることを説明できる
- 理想気体が近似であることを、ファンデルワールスの式との比較で、数で示せる

## 先に済ませておく回

教材2「力学」第1部（力・エネルギーの考え方を使います）。この教材の第2回「温度と熱、熱がつりあうとき」（絶対温度 K を使います）も読んでおくと、すぐに進めます。

## タイヤの空気とペットボトルから始める

自転車のタイヤは、空気を入れると固くなります。夏の炎天下に置いた車のタイヤは、朝より張っています。ペットボトルに息を吹き込んでふたを閉め、冷蔵庫に入れると、ぺこっとへこみます。山のてっぺんに持っていったお菓子の袋は、ぱんぱんに膨らみます。

どれも「閉じ込めた気体の**圧力・体積・温度**が、結びついて変わる」現象です。この回では、次の3つの問いに答えます。

1. 気体の圧力・体積・温度・量のあいだには、どんな関係があるのか
2. その関係は、どんな気体でも、どんなときでも成り立つのか
3. 身のまわりの現象は、その関係でどこまで説明できるのか

分子の運動から圧力を出す話は、第4回「気体の圧力を分子の衝突から出す」に回します。この回は、**測れる量だけ**（圧力・体積・温度・量）で関係を作ります。

## 圧力と、気体の量（mol）

### 圧力

**圧力**は、面を垂直に押す力を、その面の面積で割ったものです。

$$p = \frac{F}{A}$$

単位は $\mathrm{N/m^2}$ で、これを **Pa**（パスカル）といいます。次元を確かめると、$\mathrm{N/m^2} = \mathrm{kg/(m\,s^2)}$ です。

気圧の単位は、場面によっていろいろ使われます。

- 大気圧の天気予報では hPa（$1\ \mathrm{hPa} = 100\ \mathrm{Pa}$）
- 標準の大気圧 $1\ \mathrm{atm} = 101325\ \mathrm{Pa}$（定義された値）
- $1\ \mathrm{bar} = 10^5\ \mathrm{Pa}$

私たちの頭の上には、空気の重さによる大気圧がかかっています。$1\ \mathrm{m^2}$ あたり約 $10^5\ \mathrm{N}$、質量にして約 $10$ トンぶんです。それでもつぶれないのは、体の中からも同じ圧力で押し返しているからです。

### ゲージ圧と絶対圧

タイヤの空気圧計が「$240\ \mathrm{kPa}$」と示すとき、それは**大気圧との差**（ゲージ圧）です。

$$p_\text{絶対} = p_\text{ゲージ} + p_\text{大気}$$

気体の式に入れるのは、**絶対圧**です。ゲージ圧のまま式に入れると、答えがずれます。タイヤの中の空気の絶対圧は、$240 + 101 \approx 341\ \mathrm{kPa}$ です。

```python
import numpy as np
from scipy.constants import atm, bar   # atm = 101325 Pa、bar = 1e5 Pa

p_atm = atm                      # 大気圧 [Pa]（標準の値。実際の天気で数％動く）
p_gauge = 240e3                  # 空気圧計の値（ゲージ圧）[Pa]
p_abs = p_gauge + p_atm          # 絶対圧 [Pa]

print(f"絶対圧: {p_abs/1e3:.0f} kPa = {p_abs/atm:.2f} atm")
print(f"天気予報の hPa なら: 1 atm = {atm/100:.2f} hPa")
```

### 物質量 mol とアボガドロ定数

気体の量は、質量ではなく、**分子の数**で数えると式がきれいになります。ただし分子の数はとても大きいので、$6.02 \times 10^{23}$ 個をひとまとめにして **1 mol**（モル）と数えます。この数を**アボガドロ定数** $N_\mathrm{A}$ といい、2019年からは、きっかり $6.02214076 \times 10^{23}\ \mathrm{mol^{-1}}$ と決められています。物質量 $n$ の単位が mol です。

$$N = n\,N_\mathrm{A}$$

（$N$ は分子の個数）

空気 $1\ \mathrm{mol}$ の質量は約 $29\ \mathrm{g}$ です（窒素 $28\ \mathrm{g/mol}$ が約 $78\ \%$、酸素 $32\ \mathrm{g/mol}$ が約 $21\ \%$ の平均）。1 mol の分子の個数がどれだけ大きいか、見てみましょう。

```python
from scipy.constants import N_A

print(f"アボガドロ定数 = {N_A:.6e} /mol")
M_air = 0.029   # 空気 1 mol の質量 [kg/mol]（約 29 g/mol）
print(f"空気 1 分子の質量: {M_air / N_A:.2e} kg")
```

## 同じ量の気体で、圧力と体積と温度を調べる

気体の性質は、17世紀からいろいろな人が調べました。ここでは、**空気を閉じ込めた注射器**で測ったような、次の2つの実験のデータをその場で作って、確かめます。測定値に見える小さなばらつきは、乱数（固定）で付けます。

### ボイルの法則：温度を一定にして、体積を変える

温度 $27\ ^\circ\mathrm{C}$（$300\ \mathrm{K}$）で、注射器の体積を $50\ \mathrm{mL}$ から $10\ \mathrm{mL}$ まで押し縮めて、圧力を測ったデータです。本当の関係（注射器の空気の量 $n$ を、あとで推定するので、式はここでは隠しておきます）に、1 % ほどの測定のばらつきを付けて作ります。

```python
!pip install matplotlib-fontja
```

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib_fontja
from scipy.constants import R, atm, zero_Celsius

rng = np.random.default_rng(0)           # 乱数を固定して、毎回同じデータにする

# --- 測ったことにするデータ（温度一定 300 K） ---
n_true = 2.03e-3                          # 本当の物質量 [mol]（学習者には分からないことにする）
T_boyle = 300.0                           # 温度 [K]
volume_ml = np.array([50, 40, 30, 25, 20, 15, 12, 10], dtype=float)   # 体積 [mL]
volume = volume_ml * 1e-6                 # [m^3]（1 mL = 1e-6 m^3）
pressure = n_true * R * T_boyle / volume * (1 + 0.01 * rng.standard_normal(volume.size))  # 絶対圧 [Pa]

for v, p in zip(volume_ml, pressure):
    print(f"V = {v:4.0f} mL   p = {p/1e3:6.1f} kPa   p*V = {p*v*1e-6:.4f} J")
```

体積を小さくすると圧力は大きくなります。**圧力と体積の積** $pV$ を見ると、どれもほぼ同じ値です（単位は $\mathrm{Pa \cdot m^3} = \mathrm{N \cdot m} = \mathrm{J}$）。これが**ボイルの法則**で、

$$pV = \text{一定}\qquad(\text{温度と量が一定のとき})$$

です。グラフにして確かめましょう。$p$ を $1/V$ に対して描くと、原点を通る直線になるはずです。

```python
inv_v = 1 / volume                        # 1/V [1/m^3]
slope, intercept = np.polyfit(inv_v, pressure, 1)   # p = slope * (1/V) + intercept

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].plot(volume_ml, pressure / 1e3, "o")
axes[0].set_xlabel("体積 V [mL]")
axes[0].set_ylabel("圧力 p [kPa]")
axes[0].set_title("p は V が小さいほど大きい")

axes[1].plot(inv_v * 1e-6, pressure / 1e3, "o", label="データ")
axes[1].plot(inv_v * 1e-6, (slope * inv_v + intercept) / 1e3, "-", label="直線でフィット")
axes[1].set_xlabel("1/V [1/mL]")
axes[1].set_ylabel("圧力 p [kPa]")
axes[1].legend()
axes[1].set_title("p は 1/V に比例する")
plt.tight_layout()
plt.show()

print(f"切片: {intercept/1e3:.2f} kPa（0 に近いほど、p が 1/V にきれいに比例）")
print(f"傾き（= pV の値）: {slope:.4f} J")
```

結果を読みましょう。直線は原点の近くを通り、データはよく乗っています。傾きが $pV$ の値で、約 $5.1\ \mathrm{J}$ です（$1\ \mathrm{atm} \approx 10^5\ \mathrm{Pa}$ と $50\ \mathrm{mL} = 5 \times 10^{-5}\ \mathrm{m^3}$ の積と同じくらい、と見積もれます）。このように、グラフで「直線になる」形（ここでは $1/V$ に対して）にして調べるのは、関係を確かめるときの基本の手です。

### シャルルの法則：圧力を一定にして、温度を変える

次に、圧力を $1\ \mathrm{atm}$ に保ったまま（ピストンが自由に動く）温度を $0\ ^\circ\mathrm{C}$ から $100\ ^\circ\mathrm{C}$ まで変えて、体積を測ったデータを作ります。

```python
t_celsius = np.array([0, 20, 40, 60, 80, 100], dtype=float)   # 温度 [℃]
vol_charles = n_true * R * (t_celsius + zero_Celsius) / atm   # 本当の体積 [m^3]
vol_charles = vol_charles * (1 + 0.003 * rng.standard_normal(t_celsius.size))  # 0.3 % の測定のばらつき

a, b = np.polyfit(t_celsius, vol_charles, 1)     # V = a t + b（t は ℃）
t_zero = -b / a                                  # 直線が V = 0 になる温度 [℃]

t_line = np.linspace(-300, 100, 100)
fig, ax = plt.subplots()
ax.plot(t_celsius, vol_charles * 1e6, "o", label="データ")
ax.plot(t_line, (a * t_line + b) * 1e6, "-", label="直線を延ばしたもの")
ax.axhline(0, color="gray", linestyle=":")
ax.set_xlabel("温度 t [℃]")
ax.set_ylabel("体積 V [mL]")
ax.legend()
plt.show()

print(f"直線が V = 0 になる温度: {t_zero:.0f} ℃")
```

体積は、温度に対して直線的に増えます。この直線を延ばして、体積が $0$ になる温度を求めると、約 $-273\ ^\circ\mathrm{C}$ が出ます（測定のばらつきが大きいと、数 ℃ ずれることもあります）。これが、絶対温度の $0\ \mathrm{K}$ のもとになった考えです。つまり**絶対温度** $T$ を使えば、体積が $T$ に比例する、というきれいな形になります。これが**シャルルの法則**です。

$$\frac{V}{T} = \text{一定}\qquad(\text{圧力と量が一定のとき})$$

**注意：** 直線を $V = 0$ まで延ばすのは、あくまで延長です。実際の気体は、それよりずっと高い温度で液体になり（空気は約 $-195\ ^\circ\mathrm{C}$）、直線からはずれます。$V = 0$ まで縮むわけではありません。

## 1つの式にまとめる：理想気体の状態方程式

ボイルの法則（$T$ と $n$ 一定のとき $pV$ が一定）とシャルルの法則（$p$ と $n$ 一定のとき $V/T$ が一定）を合わせると、$pV/T$ が一定です。さらに、同じ圧力・温度では、気体の量 $n$ が2倍になれば体積も2倍になる（**アボガドロの法則**。これも、薄い気体でよく確かめられている性質です）ので、$pV/(nT)$ が、気体の種類によらない値になります。この値を**気体定数** $R$ と書きます。

$$pV = nRT$$

これが**理想気体の状態方程式**です。$p$ は絶対圧 [Pa]、$V$ は体積 [m³]、$n$ は物質量 [mol]、$T$ は**絶対温度** [K] です。

単位の確かめをします。左辺は $\mathrm{Pa \cdot m^3 = J}$、右辺は $\mathrm{mol \cdot [R] \cdot K}$ なので、$[R] = \mathrm{J/(mol\,K)}$ です。$R$ の値を、`scipy.constants` から取りましょう。

```python
from scipy.constants import R, N_A, k   # k はボルツマン定数

print(f"気体定数 R = {R:.4f} J/(mol K)")
print(f"ボルツマン定数 k = {k:.6e} J/K")
print(f"R / N_A = {R / N_A:.6e} J/K   （k と一致）")
```

$R$ を、分子 1 個あたりにした値が、ボルツマン定数 $k = R/N_\mathrm{A}$ です。分子の個数 $N = nN_\mathrm{A}$ を使うと、状態方程式は

$$pV = N k T$$

とも書けます。こちらの形の意味は、第4回「気体の圧力を分子の衝突から出す」で分かります。

先ほどの注射器のデータから、空気の量 $n$ を推定してみましょう。傾き $= nRT$ だったので、$n = \text{傾き}/(RT)$ です。

```python
n_est = slope / (R * T_boyle)
print(f"推定した物質量: {n_est:.2e} mol（本当の値: {n_true:.2e} mol）")
print(f"分子の数: {n_est * N_A:.2e} 個")
```

約 $2 \times 10^{-3}\ \mathrm{mol}$ が出て、本当の値とよく合います。分子の数は $10^{21}$ 個のオーダーです。

### モル体積

$1\ \mathrm{mol}$ の気体の体積を**モル体積** $V_\mathrm{m} = V/n = RT/p$ といいます。理想気体なら、気体の種類によらず、$p$ と $T$ だけで決まります。

```python
def molar_volume(p, T):
    """理想気体のモル体積 [m^3/mol]。p は絶対圧 [Pa]、T は [K]"""
    return R * T / p

for t_c in [0, 25]:
    vm = molar_volume(atm, t_c + zero_Celsius)
    print(f"{t_c:3d} ℃、1 atm: モル体積 = {vm*1e3:.2f} L/mol")
```

$0\ ^\circ\mathrm{C}$・$1\ \mathrm{atm}$ で約 $22.4\ \mathrm{L/mol}$、$25\ ^\circ\mathrm{C}$ では約 $24.5\ \mathrm{L/mol}$ です。教科書の「22.4 L」は、$0\ ^\circ\mathrm{C}$・$1\ \mathrm{atm}$ のときの値で、室温では使えません。（化学の分野では、標準の圧力を $1\ \mathrm{bar} = 10^5\ \mathrm{Pa}$ とすることもあり、そのときの $0\ ^\circ\mathrm{C}$ でのモル体積は約 $22.7\ \mathrm{L/mol}$ です。どの条件の値かを確かめましょう。）

### やってみよう

`molar_volume` に、$20\ ^\circ\mathrm{C}$、$1\ \mathrm{atm}$ を入れて、$1\ \mathrm{L}$ の空気に何個の分子があるか（$N = pV N_\mathrm{A}/(RT)$）を計算してみましょう。

## p-V 図と等温線

横軸に体積 $V$、縦軸に圧力 $p$ をとったグラフを **p-V 図**といいます。温度 $T$ が一定のまま体積を変えたときの $p$ の変化を表す曲線を**等温線**といいます。理想気体では、$p = nRT/V$ なので、反比例の曲線です。温度が高いほど、曲線は上にあります。

```python
n = 1.0                                       # 物質量 [mol]
volume_range = np.linspace(0.005, 0.1, 300)   # 体積 [m^3]（5 L から 100 L）

fig, ax = plt.subplots()
for T in [250, 300, 400]:
    p_ideal = n * R * T / volume_range        # 理想気体の等温線 [Pa]
    ax.plot(volume_range * 1e3, p_ideal / 1e3, label=f"T = {T} K")
ax.set_xlabel("体積 V [L]")
ax.set_ylabel("圧力 p [kPa]")
ax.set_ylim(0, 1000)
ax.set_title("理想気体 1 mol の等温線")
ax.legend()
plt.show()
```

同じ体積で比べると、温度が高い線ほど圧力が高い（絶対温度に比例）ことが分かります。第6回「気体の膨らみ方と仕事（等温変化と断熱変化）」では、この p-V 図の線の下の面積が、気体のする仕事になることを見ます。

## 実例：身近な現象を式で読む

状態方程式は「$p$・$V$・$T$ のうち、変わらない量が何か」を決めると、使い道が広がります。2つの状態（添字 1 と 2）を比べると、量 $n$ が変わらないとき、

$$\frac{p_1 V_1}{T_1} = \frac{p_2 V_2}{T_2}$$

です（$R$ と $n$ が消えるので、$R$ の値を知らなくても使えます）。

### タイヤの空気圧：体積がほぼ一定

走ると、タイヤの温度が上がります。タイヤの体積を一定と近似し、$15\ ^\circ\mathrm{C}$ でゲージ圧 $240\ \mathrm{kPa}$ だったタイヤが、$45\ ^\circ\mathrm{C}$ になったとします。**絶対圧と K** を使うのがポイントです。

```python
p1_abs = 240e3 + atm                    # はじめの絶対圧 [Pa]
T1 = 15 + zero_Celsius                  # はじめの温度 [K]
T2 = 45 + zero_Celsius                  # あとの温度 [K]

p2_abs = p1_abs * T2 / T1               # V 一定なので p/T が一定
print(f"あとの絶対圧: {p2_abs/1e3:.0f} kPa、ゲージ圧: {(p2_abs - atm)/1e3:.0f} kPa")

# 間違い例：ゲージ圧のまま比で計算すると
print(f"（誤）ゲージ圧のまま計算: {240e3 * T2 / T1 / 1e3:.0f} kPa")
```

ゲージ圧は約 $275\ \mathrm{kPa}$ に上がります。絶対圧は約 $10\ \%$ 増えます。ゲージ圧のまま比をとると、$265\ \mathrm{kPa}$ と、増え方を小さく見積もってしまいます。空気圧は、冷えているときに測って、決まった値に合わせるのが基本です。（実際のタイヤは、体積もわずかに変わります。）

### ペットボトルがへこむ

$30\ ^\circ\mathrm{C}$ の部屋で、空気だけを入れてふたを閉めたペットボトルを、$5\ ^\circ\mathrm{C}$ の冷蔵庫に入れます。体積が変わらないとすると、中の圧力は

```python
p_in = atm * (5 + zero_Celsius) / (30 + zero_Celsius)   # 体積一定：p は T に比例
print(f"冷蔵庫の中の圧力: {p_in/1e3:.1f} kPa（外は {atm/1e3:.1f} kPa）")
print(f"へこむ向きの圧力差: {(atm - p_in)/1e3:.1f} kPa")
```

中の圧力が、外より約 $8\ \mathrm{kPa}$（約 8 %）低くなります。外から強く押されるので、薄いボトルはへこみます。圧力差を $F = \Delta p\,A$ で力にすると、ボトルの側面（たとえば $200\ \mathrm{cm^2} = 0.02\ \mathrm{m^2}$）で約 $170\ \mathrm{N}$ にもなります。（実際には、へこんで体積が小さくなる分、圧力差は少し縮みます。また、息を吹き込んだボトルや湯気が入ったボトルでは、中の水蒸気が冷えて水になり、気体の量 $n$ そのものが減ることも、へこみを大きくします。）

### 高い山で袋が膨らむ

標高約 $3000\ \mathrm{m}$ では、気圧が地上の約 $70\ \%$（約 $700\ \mathrm{hPa}$）です。地上で $1\ \mathrm{atm}$ で封をしたお菓子の袋を持っていくと、中の空気が外より高い圧力になり、袋が膨らみます。袋の温度は変わらない（$T_1 = T_2$）と近似して、

```python
p_ground = 1013.25e2     # 地上の気圧 [Pa]
p_mountain = 700e2       # 標高約 3000 m の気圧 [Pa]（標準大気の値に近い。天気で変わる）

# 温度一定なので p1 V1 = p2 V2 -> V2 / V1 = p1 / p2
ratio = p_ground / p_mountain
print(f"体積は地上の約 {ratio:.2f} 倍")
```

体積が約 $1.4$ 倍になります。袋が破れそうになるのは、このためです。

### 熱気球：温めた空気は軽い

状態方程式を変形すると、空気 $1\ \mathrm{m^3}$ の質量（密度 $\rho$）が分かります。空気 $1\ \mathrm{mol}$ の質量を $M$ とすると、$n = m/M$ なので、$pV = (m/M)RT$ から

$$\rho = \frac{m}{V} = \frac{pM}{RT}$$

です。同じ圧力で、温度 $T$ が高いほど、密度は小さくなります。熱気球は、中の空気を温めて、外の空気より軽くして浮きます。

```python
M_air = 0.02897      # 空気 1 mol の質量 [kg/mol]（乾いた空気の平均）

def air_density(T):
    return atm * M_air / (R * T)       # 1 atm での空気の密度 [kg/m^3]

rho_out = air_density(20 + zero_Celsius)    # 外の空気（20 ℃）
rho_in = air_density(100 + zero_Celsius)    # 気球の中の空気（100 ℃、外と同じ圧力）
volume_balloon = 2800.0                     # 気球の体積 [m^3]（有人の気球の例）

lift_mass = (rho_out - rho_in) * volume_balloon   # 浮力 - 中の空気の重さ を質量に直したもの [kg]
print(f"外の空気: {rho_out:.3f} kg/m^3、中の空気: {rho_in:.3f} kg/m^3")
print(f"持ち上げられる質量（気球の布や人を含めて）: {lift_mass:.0f} kg")
```

外の空気より、中の空気の密度は約 $0.26\ \mathrm{kg/m^3}$ 小さく、気球全体では、約 $700\ \mathrm{kg}$ ぶんの質量を持ち上げられます。（アルキメデスの原理で、押しのけた外の空気の重さが浮力です。ここでは、気球の口が開いていて、中と外の圧力が等しいとしています。）

### 天気の高気圧と低気圧

天気図の高気圧は、まわりより気圧が高い所で、たとえば $1030\ \mathrm{hPa}$ ほど、低気圧は $990\ \mathrm{hPa}$ ほどです。差は $40\ \mathrm{hPa}$、約 4 % です。式 $\rho = pM/(RT)$ で、同じ温度なら、空気の密度もだいたい 4 % ほど違う、ということです。気圧のわずかな差が天気をつくることは、この教材では詳しく扱いません。

## 理想気体は近似：どんなときにずれるか

ここまでは、状態方程式が成り立つとして計算しました。しかし、**これは近似**です。理想気体は、次の2つを仮定した、理想化された気体です。

- 分子の大きさは無視できる（点とみなす）
- 分子どうしの力は、衝突のとき以外は働かない

実際の分子には大きさがあり、遠くでは引き合い、近づきすぎると強く反発します。気体が薄い（圧力が低い、温度が高い）ときは、分子の間隔が広く、この仮定がよく成り立ちます。気体が濃い（圧力が高い）ときや、温度が低くて液体になる近くでは、成り立ちません。

ずれを測るのに、**圧縮率因子** $Z = \dfrac{pV}{nRT} = \dfrac{pV_\mathrm{m}}{RT}$ を使います。理想気体なら、いつでも $Z = 1$ です。

### ファンデルワールスの式

ずれを数で見るために、理想気体を少し改良した、**ファンデルワールスの式**を使います（結果だけ使います。導出は行いません）。

$$\left(p + \frac{a}{V_\mathrm{m}^2}\right)(V_\mathrm{m} - b) = RT$$

- $b$：分子の大きさのために、分子が動ける体積が小さくなることを表す補正（$V_\mathrm{m}$ から $b$ を引く）
- $a$：分子どうしの引き合いのために、壁を押す圧力が小さくなることを表す補正

$a$ と $b$ は物質ごとの定数で、ここでは、**気体と液体の区別がなくなる臨界点**の温度 $T_\mathrm{c}$・圧力 $p_\mathrm{c}$ から決める、次の式（結果だけ使います）を使います。

$$a = \frac{27 R^2 T_\mathrm{c}^2}{64\,p_\mathrm{c}},\qquad b = \frac{R T_\mathrm{c}}{8\,p_\mathrm{c}}$$

臨界点の値は、二酸化炭素 $T_\mathrm{c} = 304.13\ \mathrm{K}$、$p_\mathrm{c} = 7.3773\ \mathrm{MPa}$、窒素 $T_\mathrm{c} = 126.2\ \mathrm{K}$、$p_\mathrm{c} = 3.396\ \mathrm{MPa}$ の、よく知られた値（NIST Chemistry WebBook の値）を使います。

なお、教科書や便覧の表に載っている $a$・$b$（二酸化炭素で $a \approx 0.364\ \mathrm{Pa\,m^6/mol^2}$、$b \approx 42.7\ \mathrm{cm^3/mol}$ など）は、ここで臨界点から出す値と少し違います。ファンデルワールスの式は近似なので、1組の $a$・$b$ ですべての測定に合わせることはできず、何に合わせて決めたかで値が少し変わるためです。

この式は、あくまで**簡単なモデル**で、実際の気体を細かく再現するものではありません。ただ、ずれが出る向きと大きさの目安は、よく教えてくれます。

```python
def vdw_constants(Tc, pc):
    """臨界点の値から、ファンデルワールスの a [Pa m^6/mol^2] と b [m^3/mol] を出す"""
    a = 27 * (R * Tc) ** 2 / (64 * pc)
    b = R * Tc / (8 * pc)
    return a, b

gases = {"二酸化炭素 CO2": (304.13, 7.3773e6), "窒素 N2": (126.2, 3.396e6)}
for name, (Tc, pc) in gases.items():
    a, b = vdw_constants(Tc, pc)
    print(f"{name}: a = {a:.4f} Pa m^6/mol^2, b = {b*1e6:.1f} cm^3/mol")
```

$b$ は約 $40\ \mathrm{cm^3/mol}$ で、$1\ \mathrm{mol}$ の分子が液体のようにぎっしり詰まったときのおおよその体積と同じオーダーです（水の $1\ \mathrm{mol}$ は $18\ \mathrm{cm^3}$）。

### 圧力 p を決めたときの Z を求める

圧力 $p$ と温度 $T$ が決まったとき、ファンデルワールスの式から $V_\mathrm{m}$ を求めます。$p + a/V_\mathrm{m}^2 = (pV_\mathrm{m}^2 + a)/V_\mathrm{m}^2$ なので、式の両辺に $V_\mathrm{m}^2$ を掛けると $(pV_\mathrm{m}^2 + a)(V_\mathrm{m} - b) = RT\,V_\mathrm{m}^2$ です。左辺を展開して、すべてを左辺に集めると 3 次方程式

$$p V_\mathrm{m}^3 - (pb + RT)V_\mathrm{m}^2 + a V_\mathrm{m} - ab = 0$$

になります。展開が合っているかを、SymPy（式を文字のまま計算する Python の道具）で確かめておきます。

```python
import sympy as sp

p_s, Vm_s, a_s, b_s, R_s, T_s = sp.symbols("p V_m a b R T", positive=True)
lhs = (p_s + a_s / Vm_s**2) * (Vm_s - b_s) - R_s * T_s   # ファンデルワールスの式（右辺を移したもの）
cubic = p_s * Vm_s**3 - (p_s * b_s + R_s * T_s) * Vm_s**2 + a_s * Vm_s - a_s * b_s
print(sp.simplify(lhs * Vm_s**2 - cubic))   # 0 なら、上の3次方程式と同じ
```

3 次方程式は `np.roots`（多項式の係数を、次数の高い順に並べて渡すと、解をすべて返す NumPy の関数）で解きます。実数の解は1つか3つ出ます。3つ出るときは、いちばん大きい解が気体の状態に対応します（小さいほうは液体に近い状態）。臨界温度より低い温度で圧力を上げていくと、ある所から実数の解が1つだけになり、それは液体に近い状態の解です。

```python
def z_vdw(p, T, a, b):
    """ファンデルワールス気体の圧縮率因子 Z = p Vm / (R T)。p は絶対圧 [Pa]"""
    p = np.atleast_1d(p)
    z = []
    for p_i in p:
        # p Vm^3 - (p b + R T) Vm^2 + a Vm - a b = 0 の解（Vm）
        roots = np.roots([p_i, -(p_i * b + R * T), a, -a * b])
        vm = roots[np.abs(roots.imag) < 1e-9].real.max()   # 実数の解のうち最大のもの
        z.append(p_i * vm / (R * T))
    return np.array(z)

a_co2, b_co2 = vdw_constants(*gases["二酸化炭素 CO2"])
a_n2, b_n2 = vdw_constants(*gases["窒素 N2"])

print("二酸化炭素、300 K（室温ほど）")
for p_atm in [1, 10, 30, 50]:
    print(f"  {p_atm:4d} atm: Z = {z_vdw(p_atm * atm, 300, a_co2, b_co2)[0]:.3f}")

print("窒素、300 K")
for p_atm in [1, 10, 100, 300, 1000]:
    print(f"  {p_atm:4d} atm: Z = {z_vdw(p_atm * atm, 300, a_n2, b_n2)[0]:.3f}")
```

結果を読みましょう。

- $1\ \mathrm{atm}$ では、どちらも $Z$ が $1$ から $0.5\ \%$ 以内です。日常の空気には、理想気体で十分です
- 二酸化炭素は、$50\ \mathrm{atm}$ で $Z \approx 0.73$ と、理想気体より $27\ \%$ もずれます（分子どうしが引き合って、同じ圧力でも体積が小さくなる）。室温の $300\ \mathrm{K}$ は、臨界温度（$304\ \mathrm{K}$）に近く、液体になりやすい状態です
- 窒素は、$100\ \mathrm{atm}$ くらいまでは近く、さらに圧力が高くなると、$Z$ が $1$ を**超えます**。分子の大きさ（$b$ の効果）が効いて、これ以上縮みにくくなるからです

### 温度を下げると、どうなるか

窒素で、温度が $300\ \mathrm{K}$ と、臨界温度に近い $150\ \mathrm{K}$（$-123\ ^\circ\mathrm{C}$）のときを、圧力に対して描いてみましょう。

```python
p_atm_range = np.linspace(1, 400, 300)      # [atm]
fig, ax = plt.subplots()
for T in [300, 150]:
    z = z_vdw(p_atm_range * atm, T, a_n2, b_n2)
    ax.plot(p_atm_range, z, label=f"窒素 T = {T} K")
ax.axhline(1, color="gray", linestyle=":", label="理想気体 Z = 1")
ax.set_xlabel("圧力 p [atm]")
ax.set_ylabel("圧縮率因子 Z = pV/(nRT)")
ax.set_title("ファンデルワールスの式による、理想気体からのずれ")
ax.legend()
plt.show()

print(f"150 K、10 atm: Z = {z_vdw(10 * atm, 150, a_n2, b_n2)[0]:.3f}")
print(f"150 K、100 atm: Z = {z_vdw(100 * atm, 150, a_n2, b_n2)[0]:.3f}")
```

温度が低い $150\ \mathrm{K}$ のほうが、$Z$ が $1$ から大きくはずれます。$100\ \mathrm{atm}$ では $Z$ が $0.6$ ほどで、同じ圧力での体積が、理想気体の見積もりより 4 割ほど小さい、ということです。分子の運動エネルギーが小さいと、分子どうしの引き合いの効果が、相対的に大きくなるためです。さらに温度を下げると、引き合いに負けて気体は**液体**になります（第13回「水が氷や水蒸気になる（相転移）」）。理想気体の式は、液体になることを、決して表せません。

まとめると、理想気体の状態方程式がよく成り立つのは、

- 圧力が低い（分子の間隔が、分子の大きさに比べてずっと広い）
- 温度が、その気体が液体になる温度よりずっと高い

ときです。

### やってみよう

`z_vdw` の温度 $T$ を $400\ \mathrm{K}$ や $200\ \mathrm{K}$ に変えて、二酸化炭素で $Z$ がどう変わるかを見てみましょう。二酸化炭素は $T_\mathrm{c} = 304\ \mathrm{K}$ なので、$T$ がそれより低いと、ある圧力を超えた所で $Z$ が急に $0.2$ ほどまで下がります。上で見たとおり、気体の解がなくなって液体に近い解に切り替わったためで、気体が液体になることにあたります（ただし、どの圧力で液体になるかを、この式は正確には出せません）。気体だけを見たいときは、$p$ の範囲を小さくしましょう。

## 例題

### 問1

冬の朝 $5\ ^\circ\mathrm{C}$ に、空気圧計でゲージ圧 $80\ \mathrm{kPa}$ に合わせたサッカーボールの中の空気が、夏の日なたで $45\ ^\circ\mathrm{C}$ になったとします。体積は変わらないとして、新しいゲージ圧を求めましょう。大気圧は $101.3\ \mathrm{kPa}$ とします。

詰まったら AI にこう聞いてみよう：

```text
答えは言わずに、ヒントを1つだけください。
ゲージ圧と絶対圧、℃ と K のどれを使えば p/T = 一定 の式が使えるか、
その理由も含めて教えてください。
```

```python
# ここに書いてみよう
```

### 問2

$25\ ^\circ\mathrm{C}$、$1\ \mathrm{atm}$ の部屋（広さ $5\ \mathrm{m} \times 4\ \mathrm{m}$、高さ $2.5\ \mathrm{m}$）の空気について、理想気体として次を求めましょう。（1）物質量 $n$ [mol]、（2）空気の質量 [kg]（$M = 0.02897\ \mathrm{kg/mol}$）、（3）温度を $35\ ^\circ\mathrm{C}$ にしたとき、$1\ \mathrm{atm}$ のまま（窓が開いていて、空気が出入りできる）なら、部屋の中の空気の質量は何 kg 減るか。

詰まったら AI にこう聞いてみよう：

```text
答えは言わずに、ヒントを1つだけください。
部屋の体積 V が変わらないとき、温度が上がったら、
空気の量 n は増えるでしょうか、減るでしょうか。pV = nRT から考えたいです。
```

```python
# ここに書いてみよう
```

### 問3

二酸化炭素 $1\ \mathrm{mol}$ を、$300\ \mathrm{K}$ で、容積 $1.0\ \mathrm{L}$ の容器に入れました。（1）理想気体として圧力を求める。（2）ファンデルワールスの式 $p = \dfrac{RT}{V_\mathrm{m} - b} - \dfrac{a}{V_\mathrm{m}^2}$ で圧力を求める（`vdw_constants` を使う）。（3）2つの差は何 % か。どちらが低いか、その理由を、分子どうしの引き合いから説明する。

詰まったら AI にこう聞いてみよう：

```text
答えは言わずに、ヒントを1つだけください。
ファンデルワールスの式に入れる V_m の単位は m^3/mol です。
1.0 L・1 mol のとき、V_m はいくつ [m^3/mol] になりますか。
```

```python
# ここに書いてみよう
```

## この回のポイント

- 気体の式に入れる圧力は絶対圧、温度は K。物質量 mol は分子の個数を $N_\mathrm{A}$ 個ずつ数えたもの
- ボイル（$pV$ 一定）とシャルル（$V/T$ 一定）を合わせると $pV = nRT$（$R = 8.314\ \mathrm{J/(mol\,K)}$）。$pV = NkT$ とも書ける
- 理想気体は近似。圧力が高い・温度が低い（液体になる近く）と、分子の大きさと引き合いが効いて、$Z = pV/(nRT)$ が 1 からずれる

## 解答

### 問1の解答

```python
from scipy.constants import zero_Celsius

p1 = 80e3 + 101.3e3                       # はじめの絶対圧 [Pa]
T1, T2 = 5 + zero_Celsius, 45 + zero_Celsius    # [K]
p2 = p1 * T2 / T1                         # 体積一定：p/T 一定
print(f"新しいゲージ圧: {(p2 - 101.3e3)/1e3:.0f} kPa")
```

約 $106\ \mathrm{kPa}$ です（絶対圧は $181\ \mathrm{kPa}$ から $207\ \mathrm{kPa}$ へ約 14 % 増え、ゲージ圧は $80\ \mathrm{kPa}$ から約 33 % 増えます）。ゲージ圧のまま比をとると、$80 \times 318/278 \approx 92\ \mathrm{kPa}$ になり、誤りです。

### 問2の解答

```python
from scipy.constants import R, atm, zero_Celsius

M = 0.02897
V = 5 * 4 * 2.5                            # 部屋の体積 [m^3]
T1, T2 = 25 + zero_Celsius, 35 + zero_Celsius

n1 = atm * V / (R * T1)                    # （1）[mol]
n2 = atm * V / (R * T2)
print(f"（1）n = {n1:.0f} mol")
print(f"（2）質量 = {n1 * M:.1f} kg")
print(f"（3）減る質量 = {(n1 - n2) * M:.2f} kg")
```

（1）約 $2040\ \mathrm{mol}$、（2）約 $59\ \mathrm{kg}$、（3）約 $1.9\ \mathrm{kg}$ 減ります。温度が上がると、同じ圧力・体積では、空気の量 $n$ は $1/T$ に比例して減り、空気が窓から出ていきます。

### 問3の解答

```python
V_m = 1.0e-3                                 # 1.0 L / 1 mol = 1.0e-3 m^3/mol
T = 300.0
a, b = vdw_constants(304.13, 7.3773e6)

p_ideal = R * T / V_m
p_vdw = R * T / (V_m - b) - a / V_m**2
print(f"理想気体: {p_ideal/1e6:.3f} MPa")
print(f"ファンデルワールス: {p_vdw/1e6:.3f} MPa")
print(f"差: {(p_vdw - p_ideal)/p_ideal*100:.1f} %")
```

（1）約 $2.49\ \mathrm{MPa}$、（2）約 $2.24\ \mathrm{MPa}$、（3）ファンデルワールスのほうが約 10 % 低くなります。分子どうしが引き合うために、壁を押す力が弱まるからです（$-a/V_\mathrm{m}^2$ の項）。分子の大きさの補正（$V_\mathrm{m} - b$）は、圧力を上げる向きに効きますが、この条件では引き合いの効果のほうが大きく、全体では低くなります。ただし、ファンデルワールスの式は簡単なモデルなので、実際の二酸化炭素の圧力と、細かい数値までは一致しません。

次の回：第4回「気体の圧力を分子の衝突から出す」
