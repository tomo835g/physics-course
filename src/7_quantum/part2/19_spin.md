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

# 教材7「量子力学」第2部 第19回　小さな磁石としての電子（スピン）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/7_quantum/part2/19_spin.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

**この回でできるようになること**

- 回る電荷は小さな磁石で、磁気モーメントが角運動量に比例すること（ボーア磁子 $\mu_B$）を説明し、シュテルン・ゲルラッハの実験で原子の流れが2本に分かれたことが、なぜ軌道角運動量では説明できず、スピン $1/2$（$S_z = \pm\hbar/2$）を必要とするのかを、計算と図で説明できる
- スピンをパウリ行列と2成分の状態で表し、固有値・交換関係を NumPy で確かめ、$z$ で測ってから $x$ で測るときの確率を、ボルンの規則と乱数のまねで計算できる
- 磁場の中のスピンの時間発展を行列の指数関数（`scipy.linalg.expm`）で計算して首振り（ラーモアの歳差）を描き、$g \approx 2$ を使って、MRI や電子スピン共鳴で使う電波の振動数を求められる

**先に済ませておく回**：第17回「量子の角運動量：とびとびの値と、向きによる波動関数の形（球面調和関数）」（$L_z = m\hbar$、$2\ell + 1$ 個、交換関係、ベクトル模型）、第18回「水素原子」（量子数 $n$・$\ell$・$m$、状態の数 $2n^2$）。第1部 第12回「数学：行列と固有値を急ぎ足で」（パウリ行列、固有ベクトルによる展開と時間の変化）、第1部 第13回「状態をベクトルで表す（重ね合わせと測定）」（ケット、ボルンの規則、測った後の状態、3枚の偏光板）も使います。磁場が電流に及ぼす力は教材4 第11回「磁場と、動く電荷が受ける力（ローレンツ力）」にあります（読んでいなくても進められます）

```python
# 先頭のセル：グラフで日本語を使うための準備
!pip install -q matplotlib-fontja
```

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib_fontja  # 日本語をグラフに出すため
from scipy import constants as const
from scipy.linalg import expm                      # 行列の指数関数（この回の後半で説明します）

# 物理定数は scipy.constants の値（CODATA という国際的にまとめられた値）を使う
hbar = const.hbar    # ディラック定数 ħ [J·s]
h = const.h          # プランク定数 [J·s]
e = const.e          # 電気素量 [C]（1 eV = e ジュール）
m_e = const.m_e      # 電子の質量 [kg]
k_B = const.k        # ボルツマン定数 [J/K]
c = const.c          # 真空中の光の速さ [m/s]
u_mass = const.atomic_mass                          # 原子質量単位 1 u [kg]
mu_B = const.physical_constants["Bohr magneton"][0]            # ボーア磁子 [J/T]（下で説明します）
g_e = abs(const.physical_constants["electron g factor"][0])    # 電子の g 因子（下で説明します。表の値は負の符号付き）
print(f"ħ = {hbar:.6e} J·s")
```

## この回の問い：電子は小さな磁石

冷蔵庫に貼る磁石や、方位磁針の針は、なぜ磁石なのでしょうか。鉄の原子の中の電子が、1個1個小さな磁石になっていて、それが同じ向きにそろっているからです。そして、その電子の磁石の大部分は、電子が原子核のまわりを回る運動からではなく、電子が生まれつきもっている **スピン** という性質から来ています。

第17回「量子の角運動量：とびとびの値と、向きによる波動関数の形（球面調和関数）」で、「角運動量には、$\hbar/2$ のような半整数倍の値をとるもの（電子のスピン）もある」と予告しました。第18回「水素原子」では、状態の数を数えたとき、スピンのために $n^2$ ではなく $2n^2$ になる、と結果だけ書きました。この回では、そのスピンを扱います。問いは次の4つです。

- 電荷が回ると、なぜ磁石になるのか。その磁石の強さは、角運動量とどう関係するのか
- 原子の流れを磁場に通すと2本に分かれた（シュテルン・ゲルラッハの実験）。これは、なぜ第17回の角運動量では説明できないのか
- スピンはどんな式（行列）で表され、測るとどんな値が、どんな確率で出るのか。電子は本当に回っているのか
- 磁場の中で、スピンは時間とともにどう変わるのか。それが MRI（病院の磁気共鳴画像）にどうつながるのか

**記号について**：第18回と同じく、電子の質量は $m_e$、$m$ は磁気量子数（$L_z = m\hbar$ の整数）です。磁場は $\vec B$（単位はテスラ T）、磁石の強さと向きを表す **磁気モーメント** は $\vec\mu$ と書きます（第18回の換算質量の $\mu$ とは別のものです。この回では換算質量は出てきません）。スピンの角運動量は $\vec S$ と書きます。

## 電流の輪は小さな磁石

### 磁気モーメント $\mu = IA$

導線を輪にして電流 $I$ を流すと、その輪は、短い棒磁石と同じようにふるまいます。磁場の中に置くと、輪の面が磁場に垂直になる向きに回されます（電流が磁場から受ける力。教材4 第11回「磁場と、動く電荷が受ける力（ローレンツ力）」）。この「磁石としての強さと向き」を表すのが **磁気モーメント** で、平らな輪では

$$
\vec\mu = I\,A\,\hat n
$$

です（$A$ は輪の面積、$\hat n$ は輪の面に垂直な長さ 1 のベクトルで、向きは「電流の向きに右ねじを回したとき、ねじが進む向き」）。単位は $\mathrm{A\,m^2}$ で、これは $\mathrm{J/T}$ と同じです（下で確かめます）。

磁気モーメント $\vec\mu$ を磁場 $\vec B$ の中に置いたときの位置エネルギーは

$$
U = -\vec\mu\cdot\vec B = -\mu B\cos\alpha
$$

です（$\alpha$ は $\vec\mu$ と $\vec B$ の間の角。ここでは結果だけ使います）。$\vec\mu$ が $\vec B$ と同じ向き（$\alpha = 0$）のときにエネルギーがいちばん低いので、方位磁針は磁場（地球の磁場）の向きを向きます。

### 回る電荷：磁気モーメントと角運動量の比

電荷 $q$、質量 $M$ の粒子が、半径 $r$ の円を速さ $v$ で回っているとします。1周の時間は $2\pi r/v$ なので、円の上のある点を1秒あたりに通る電荷、つまり電流は $I = qv/(2\pi r)$ です。面積は $A = \pi r^2$ なので

$$
\mu = IA = \frac{qv}{2\pi r}\cdot\pi r^2 = \frac{qvr}{2}
$$

です。一方、角運動量の大きさは $L = Mvr$ です（教材2 第14回「物を回そうとする働き（トルク）と角運動量の保存（数学：外積）」）。比をとると、$v$ と $r$ が消えて

$$
\frac{\mu}{L} = \frac{q}{2M}, \qquad \text{向きも含めて}\quad \vec\mu = \frac{q}{2M}\,\vec L
$$

となります。**磁気モーメントは角運動量に比例し、比は電荷と質量だけで決まります**（どんな大きさの円を、どんな速さで回っても同じです）。回る向きと $\vec L$ の向き、電流の向きと $\vec\mu$ の向きは、どちらも同じ右ねじの決まりなので、$q > 0$ なら同じ向きです。

電子は $q = -e$ なので、$\vec\mu = -\dfrac{e}{2m_e}\vec L$ と、角運動量と **逆向き** の磁石になります。量子力学では $L_z = m\hbar$ なので（第17回）

$$
\mu_z = -\frac{e}{2m_e}\,m\hbar = -m\,\mu_B, \qquad \mu_B = \frac{e\hbar}{2m_e}
$$

です。$\mu_B$ を **ボーア磁子** といい、原子の中の電子の磁石の強さの目安になる量です。単位を確かめます。$\mathrm{T} = \mathrm{N/(A\,m)} = \mathrm{kg/(C\,s)}$ なので、$e\hbar/m_e$ の単位 $\mathrm{C\cdot J\,s/kg}$ は $\mathrm{J}\cdot(\mathrm{C\,s/kg}) = \mathrm{J/T}$ です。また $\mathrm{A\,m^2} = \mathrm{C\,m^2/s}$ に $\mathrm{T} = \mathrm{kg/(C\,s)}$ を掛けると $\mathrm{kg\,m^2/s^2} = \mathrm{J}$ なので、$\mathrm{A\,m^2} = \mathrm{J/T}$ です。

```python
mu_B_calc = e * hbar / (2 * m_e)                   # ボーア磁子 eħ/(2m_e) [J/T]
print(f"eħ/(2m_e) = {mu_B_calc:.6e} J/T（scipy.constants の値 {mu_B:.6e} J/T）")

# 1 T の磁場の中で、μ_B の磁石の向きを変えたときのエネルギーの差の大きさ（の半分）
B = 1.0                                            # [T]
print(f"μ_B × 1 T = {mu_B * B:.3e} J = {mu_B * B / e:.3e} eV")
print(f"室温（300 K）の熱のエネルギー k_B T = {k_B * 300 / e:.4f} eV")
print(f"水素原子の段の差（10.2 eV）と比べると {mu_B * B / e / 10.2:.1e} 倍")
```

ボーア磁子は約 $9.27\times10^{-24}$ J/T です。1 T（MRI の磁石くらいの強い磁場）の中でも、磁石のエネルギーの大きさは $\mu_B B \approx 5.8\times10^{-5}$ eV ほど（磁場と同じ向きと逆向きの差は、その2倍）で、水素の段の差（eV の大きさ）の 18 万分の 1 ほど、室温の熱のエネルギー（約 0.026 eV）の 400 分の 1 ほどです。原子の中の磁石は、とても弱い磁石です。

これで、第17回で $m$ が **磁気量子数** と呼ばれた理由が分かります。磁場を $z$ の向きにかけると、軌道の磁気モーメントによるエネルギーは $U = -\mu_zB = m\,\mu_BB$ で、$m$ ごとに段が分かれます（**ゼーマン効果**。実際の原子では、この後で見るスピンの磁石も加わるので、分かれ方はもっと複雑になります）。

### やってみよう

上のセルで `B` を、地球の磁場くらい（約 $5\times10^{-5}$ T。よく知られたおおよその値）や、冷蔵庫に貼る磁石の表面くらい（約 0.01 T）に変えて、$\mu_BB$ が何 eV になるかを見ましょう。

## シュテルン・ゲルラッハの実験：2本に分かれた

### 坂のある磁場が、磁石を押す

一様な磁場（どこでも同じ強さと向き）の中では、磁石は回されるだけで、全体として動かされることはありません（N 極と S 極が受ける力が打ち消し合います）。ところが、場所によって強さが変わる磁場の中では、位置エネルギー $U = -\mu_zB_z(z)$ が場所によって違うので、坂を下る向きに力がはたらきます。

$$
F_z = -\frac{dU}{dz} = \mu_z\,\frac{dB_z}{dz}
$$

（ここでは、磁場が主に $z$ の向きで、強さが $z$ によって変わるときの、簡単にした式を使います。）$\mu_z$ が正の原子と負の原子は、逆の向きに曲げられます。曲がり方を見れば、$\mu_z$、つまり角運動量の $z$ 成分が分かります。

1922 年、シュテルンとゲルラッハは、炉で熱して蒸発させた **銀の原子** の細い流れを、片方の磁極をとがらせて強さに坂をつけた磁場の中に通し、ガラスの板に当てて、原子がどこに着いたかを調べました。

### 古典なら帯、軌道角運動量なら奇数本、実験は2本

もし原子の磁石が古典的なもので、向きがでたらめなら、$\mu_z = \mu\cos\alpha$ は $-\mu$ から $\mu$ までのどんな値もとれるので、板の上には1本の連続した **帯** ができるはずです。

量子力学で、磁石が第17回の軌道角運動量から来るなら、$\mu_z = -m\mu_B$ で、$m$ は $-\ell, \dots, \ell$ の $2\ell + 1$ 個です。$2\ell + 1$ は **いつも奇数** なので、流れは1本、3本、5本、…に分かれるはずです（$\ell = 0$ なら曲がらずに1本）。

実際の結果は、**2本** でした。

銀の原子がどれくらい曲がるかを、実験に近いおおよその値で見積もります。銀の原子の質量は 107.87 u、磁場の坂は $dB_z/dz \approx 1000$ T/m（1 mm 進むと磁場の強さが 1 T 変わる）、磁場の中を通る長さ 3.5 cm、原子の速さ 550 m/s とします（炉の温度 1300 K ほどの熱の速さ。どれもおおよその値で、1922 年の装置をそのまま写したものではありません。磁場の中を通る長さ 3.5 cm は当時の論文の値、炉の温度は 1000 °C ほどだったとされます）。磁場の中を通る時間 $t = L/v$ の間、一定の力で押されるとして、ずれは $z = \frac12(F/M)t^2$ です。

```python
M_Ag = 107.87 * u_mass                              # 銀の原子の質量 [kg]
dBdz = 1000.0                                      # 磁場の坂 [T/m]
L_mag = 0.035                                      # 磁場の中を通る長さ [m]
v_Ag = 550.0                                       # 原子の速さ [m/s]
t_mag = L_mag / v_Ag                               # 磁場の中にいる時間 [s]

def deflection(mu_z):
    """磁気モーメントの z 成分 mu_z [J/T] の原子が、磁場を出るまでにずれる距離 [m]"""
    a = mu_z * dBdz / M_Ag                         # 加速度 F/M [m/s²]
    return 0.5 * a * t_mag**2

print(f"磁場の中にいる時間 = {t_mag * 1e6:.1f} μs")
print(f"μ_z = μ_B の原子のずれ = {deflection(mu_B) * 1e3:.3f} mm（上下に分かれると、間は約 {2 * deflection(mu_B) * 1e3:.2f} mm）")
```

単位は $(\mathrm{J/T})(\mathrm{T/m})/\mathrm{kg}\cdot\mathrm{s^2} = (\mathrm{N})/\mathrm{kg}\cdot\mathrm{s^2} = \mathrm{m}$ です。ずれは 0.1 mm ほどで、上下の間は約 0.2 mm です。1922 年の実験で見えた分かれ方も 0.2 mm ほどでした。とても小さいので、実験は大変でした。

3つの場合に、板の上にどう原子が着くかを、乱数でまねます。原子の流れには、はじめから 0.03 mm ほどの幅があるとします。

- 古典：磁石の向きがでたらめ（$\cos\alpha$ が $-1$ から $1$ まで均等。球の上で向きをでたらめに選ぶと、こうなることが知られています）
- 軌道角運動量 $\ell = 1$：$\mu_z = -m\mu_B$（$m = -1, 0, 1$ が同じ割合）
- 実験：$\mu_z = \pm\mu_B$ の2つ（下で見るとおり、これが電子のスピンです）

```python
rng = np.random.default_rng(0)                     # 乱数を固定する
n_atoms = 20000
width = 0.03e-3                                    # はじめの流れの幅（標準偏差）[m]
z0 = rng.normal(0, width, n_atoms)                 # 磁場がないときに着く位置

cases = {
    "古典（向きがでたらめ）": mu_B * rng.uniform(-1, 1, n_atoms),
    "軌道角運動量 ℓ = 1（3本）": -mu_B * rng.choice([-1, 0, 1], n_atoms),
    "実験：銀の原子（2本）": mu_B * rng.choice([-1, 1], n_atoms),
}
fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), sharey=True)
for ax, (name, mu_z) in zip(axes, cases.items()):
    z_screen = (z0 + deflection(mu_z)) * 1e3        # 板の上の位置 [mm]
    ax.hist(z_screen, bins=240, range=(-0.5, 0.5))
    ax.set_title(name)
    ax.set_xlabel("板の上の位置 z [mm]")
axes[0].set_ylabel("着いた原子の数")
plt.tight_layout()
plt.show()
```

古典の場合は、広がった1つの山（帯）になります。$\ell = 1$ なら3つの山で、真ん中（$m = 0$、曲がらない）にも原子が着きます。実験は、真ん中に何も着かず、上下に2つの山だけでした。

さらに困ったことに、銀の原子は電子を 47 個もちますが、そのうち 46 個は、角運動量も磁石も打ち消し合う組になっていて、残りの1個（いちばん外側の電子）は $\ell = 0$ の s の状態にあることが、今では分かっています（第23回「たくさんの電子をもつ原子と周期表」で扱います）。つまり、銀の原子の軌道角運動量は全体で 0 で、第17回の角運動量だけなら、**流れは曲がらず1本** のはずです。それなのに、$\mu_B$ ほどの磁石をもっていて、2本に分かれたのです。

歴史を一言だけ書きます。実験をした当時は、まだ量子力学が完成しておらず、結果は、量子力学の前の古い理論（ボーアとゾンマーフェルトの原子の模型）が予言した「原子の磁石の向きは、磁場に対してとびとびの向きしかとれない（方向の量子化）」を確かめたもの、と受けとられました（その模型では、軌道の角運動量で2本になると考えられていました。今から見ると、この説明は正しくありません）。電子のスピンという考えは、1925 年にウーレンベックとハウトスミットが、原子の光のスペクトルの細かい分かれを説明するために出したもので、シュテルン・ゲルラッハの2本が電子のスピンによるものだと理解されたのは、その後です。

### やってみよう

`cases` の2つ目を $\ell = 2$（`rng.choice([-2, -1, 0, 1, 2], n_atoms)`）に変えて、山がいくつになるかを見ましょう。次に、2つ目を $\ell = 1$ に戻してから、1つ前のセルの `v_Ag` を 300 m/s や 800 m/s に変えて、2つのセルを順に動かし直すと、ずれはどう変わるでしょうか（$t^2$ に比例するので、$1/v^2$ に比例するはずです）。

## スピン $1/2$：$S_z$ は $\pm\hbar/2$ の2つだけ

### 2本から、$s = 1/2$ を読みとる

第17回の角運動量では、大きさの2乗が $\ell(\ell+1)\hbar^2$ のとき、$z$ 成分は $-\ell\hbar$ から $\ell\hbar$ まで $\hbar$ ずつ、$2\ell + 1$ 個の値をとりました。同じ決まりが、整数でない量子数にも当てはまると考えて、$2s + 1 = 2$ とおくと

$$
s = \frac12, \qquad S_z = +\frac{\hbar}{2}\ \text{または}\ -\frac{\hbar}{2}, \qquad S^2 = s(s+1)\hbar^2 = \frac34\hbar^2
$$

となります。電子は、場所を動き回る運動とは別に、大きさ $s = 1/2$ の角運動量を、いつも生まれつきもっています。これが **スピン** です。$S_z = +\hbar/2$ の状態を **上向き**（$|\!\uparrow\rangle$）、$-\hbar/2$ の状態を **下向き**（$|\!\downarrow\rangle$）と呼びます。

第17回で見たように、「1周すると元に戻る」波動関数 $e^{im\phi}$ からは、整数の $m$ しか出てきません。スピンは、場所の波動関数 $\psi(x, y, z)$ の形から出てくる角運動量ではなく、電子の状態に **もう1つ付いている向きの自由度** です。電子の状態は、場所の波動関数と、上向き・下向きのどちらか（またはその重ね合わせ）の両方で決まります。第18回で水素の状態の数が $n^2$ ではなく $2n^2$ になったのは、各 $(n, \ell, m)$ に、スピンの上向きと下向きの2つがあるからです。

電子だけでなく、陽子や中性子もスピン $1/2$ をもちます（後の MRI で使います）。

### 本当に回っているのか

「スピン」は英語で「回る」という意味で、電子が地球の自転のように自分の軸のまわりに回っている、と思い描くと分かりやすい名前です。ただし、**文字どおりに回っているわけではありません**。数で確かめます。

電子に大きさがあるとして、その目安として **古典電子半径** $r_e \approx 2.8\times10^{-15}$ m（電子の電気のエネルギーがおよそ $m_ec^2$ になる大きさ。電子の本当の大きさではなく、ただの目安です）を使います。質量がすべて半径 $r_e$ の輪の上にあるとき、同じ速さでいちばん大きな角運動量 $L = m_evr_e$ が得られます。これが $\hbar/2$ になるための速さを、相対論を考えないふつうの力学の式 $L = m_evr_e$ で求めると

```python
r_e = const.physical_constants["classical electron radius"][0]   # 古典電子半径 [m]
v_needed = (hbar / 2) / (m_e * r_e)                # m_e v r_e = ħ/2 となる速さ [m/s]
print(f"r_e = {r_e:.3e} m")
print(f"必要な速さ v = {v_needed:.2e} m/s = 光の速さの {v_needed / c:.0f} 倍")
```

で、光の速さの 70 倍ほどにもなります。物は光より速く動けないので、この絵は成り立ちません。しかも、実験では電子の大きさは見つかっておらず、もし大きさがあるとしても $r_e$ よりずっと小さい（点のようにふるまう）ので、必要な速さはもっと大きくなります。

それでも、スピンは **角運動量としては本物** です。電子の磁石が向きをそろえると、それに見合う角運動量が出入りします。鉄の棒を急に磁化すると、棒がわずかに回り出す現象（アインシュタイン・ド・ハース効果、1915 年）がその例です。スピンは「回っている物」ではなく、**回る運動に置きかえることのできない、電子が生まれつきもつ角運動量** だと考えるのが正しい言い方です。なぜそういう性質があるのかは、相対論と量子力学を合わせた理論（1928 年のディラックの方程式）で、電子がスピン $1/2$ をもつことが自然に出てくる、というところまで分かっていますが、この教材では扱いません。

## $g$ 因子：スピンの磁石は、軌道の約2倍強い

軌道の運動では $\vec\mu = -\dfrac{e}{2m_e}\vec L$ でした。スピンも角運動量なので、同じ形に書けると思うかもしれません。ところが、スピンの磁石は、その約 **2倍** の強さです。この比を **$g$ 因子** と呼び

$$
\vec\mu_{\text{スピン}} = -g\,\frac{e}{2m_e}\,\vec S, \qquad g \approx 2
$$

と書きます（軌道の運動では $g = 1$ です）。ディラックの方程式からは、ちょうど $g = 2$ が出てきます。さらに精密には、$g$ は 2 からわずかに（0.1 % ほど）ずれていて、そのずれは光と電子のやり取りの理論で非常に精密に計算され、測定と合っています。

$S_z = \pm\hbar/2$ を入れると、スピンの磁気モーメントの $z$ 成分は

$$
\mu_z = -g\,\frac{e}{2m_e}\left(\pm\frac{\hbar}{2}\right) = \mp\frac{g}{2}\,\mu_B \approx \mp\mu_B
$$

です。角運動量は $\hbar/2$ と軌道の最小（$\hbar$）の半分なのに、$g \approx 2$ のおかげで、磁石の強さはちょうど $\mu_B$ くらいになります。シュテルン・ゲルラッハの実験で、銀の原子が $\pm\mu_B$ ほどの磁石として曲がったことと合います。

```python
print(f"電子の g 因子 = {g_e:.11f}（scipy.constants の値）")
print(f"g - 2 = {g_e - 2:.6f}")
mu_spin = g_e / 2 * mu_B                           # スピンの磁気モーメントの z 成分の大きさ [J/T]
mu_e_table = abs(const.physical_constants["electron mag. mom."][0])
print(f"(g/2) μ_B = {mu_spin:.6e} J/T、表の電子の磁気モーメント {mu_e_table:.6e} J/T")
print(f"μ_B との比 = {mu_spin / mu_B:.5f}")
```

$(g/2)\mu_B$ は、表の「電子の磁気モーメント」とぴったり同じです（表の値は、$S_z = +\hbar/2$ の状態の $\mu_z$ を、符号付きで載せたものです）。

なお、古典力学で、電荷と質量が同じ割合で広がった物体が回るときは、どんな形でも $\mu/L = q/(2M)$、つまり $g = 1$ になります（輪をたくさん集めたものと考えればよいからです）。$g \approx 2$ であることも、スピンが「ふつうに回っている物」ではないことを示しています。

## パウリ行列と、2成分の状態

### 状態は2つの成分のベクトル

スピンの $z$ 成分を測ると、出る値は $+\hbar/2$ か $-\hbar/2$ の2つだけです。第1部 第13回「状態をベクトルで表す（重ね合わせと測定）」の言葉で言うと、スピンの状態は、2つの成分の複素数のベクトルで表せます。

$$
|\chi\rangle = a\,|\!\uparrow\rangle + b\,|\!\downarrow\rangle = \begin{pmatrix} a \\ b \end{pmatrix}, \qquad |\!\uparrow\rangle = \begin{pmatrix} 1 \\ 0 \end{pmatrix},\ |\!\downarrow\rangle = \begin{pmatrix} 0 \\ 1 \end{pmatrix}, \qquad |a|^2 + |b|^2 = 1
$$

（スピンの状態は $\chi$（カイ）と書くことが多いです。）$S_z$ を測ると $+\hbar/2$ が確率 $|a|^2$、$-\hbar/2$ が確率 $|b|^2$ で出ます（ボルンの規則）。2つの成分の状態は、第1部 第13回の光子の偏光と同じ形で、第20回「2つの状態だけの系と量子ビット」でまとめて扱います（量子コンピュータの「量子ビット」も、この形です）。

測れる量はエルミート行列でした。スピンの3つの成分は、第1部 第12回「数学：行列と固有値を急ぎ足で」で一言だけ紹介した **パウリ行列** を使って

$$
S_x = \frac{\hbar}{2}\sigma_x = \frac{\hbar}{2}\begin{pmatrix} 0 & 1 \\ 1 & 0 \end{pmatrix}, \quad
S_y = \frac{\hbar}{2}\sigma_y = \frac{\hbar}{2}\begin{pmatrix} 0 & -i \\ i & 0 \end{pmatrix}, \quad
S_z = \frac{\hbar}{2}\sigma_z = \frac{\hbar}{2}\begin{pmatrix} 1 & 0 \\ 0 & -1 \end{pmatrix}
$$

と表されます。$S_z$ が対角で $\pm\hbar/2$ が並ぶのは、$|\!\uparrow\rangle$、$|\!\downarrow\rangle$ を基準に選んだからです。$S_x$、$S_y$ の形は、第17回の $\ell = 1$ の $3\times3$ の行列と同じく、角運動量の交換関係 $[S_x, S_y] = i\hbar S_z$ などを満たすように決まります（ここでは結果だけ使い、下で確かめます）。

### NumPy で確かめる

$\hbar$ を単位にして（$\hbar = 1$ として）行列を作り、固有値と交換関係、$S^2$ を確かめます。

```python
sx = np.array([[0, 1], [1, 0]], dtype=complex)    # パウリ行列
sy = np.array([[0, -1j], [1j, 0]])
sz = np.array([[1, 0], [0, -1]], dtype=complex)
Sx, Sy, Sz = sx / 2, sy / 2, sz / 2                # スピンの成分（ħ を単位にする）
I2 = np.eye(2)

for name, S in [("Sx", Sx), ("Sy", Sy), ("Sz", Sz)]:
    vals = np.linalg.eigvalsh(S)
    print(f"{name}：エルミートか → {np.allclose(S, S.conj().T)}、固有値 = {vals} ħ")

def comm(A, B):
    """交換子 [A, B] = AB - BA"""
    return A @ B - B @ A

print("[Sx, Sy] = i Sz か →", np.allclose(comm(Sx, Sy), 1j * Sz))
print("[Sy, Sz] = i Sx か →", np.allclose(comm(Sy, Sz), 1j * Sx))
print("[Sz, Sx] = i Sy か →", np.allclose(comm(Sz, Sx), 1j * Sy))
S2 = Sx @ Sx + Sy @ Sy + Sz @ Sz
print("S² = Sx² + Sy² + Sz² =\n", S2.real, "（ħ² を単位）")
```

- どの成分も固有値は $\pm\frac12\hbar$ です。$z$ の向きは特別ではなく、**どの向きの成分を測っても、出る値は $+\hbar/2$ か $-\hbar/2$** です
- 交換関係は、第17回の $\hat L_x$、$\hat L_y$、$\hat L_z$ とまったく同じ形 $[S_x, S_y] = i\hbar S_z$ です。だからスピンも「角運動量」の仲間で、3つの成分は同時に決まりません
- $S^2 = \frac34\hbar^2$ の単位行列で、どの状態でも $s(s+1)\hbar^2 = \frac34\hbar^2$ です。第17回のベクトル模型で描くと、長さ $\frac{\sqrt3}{2}\hbar \approx 0.87\,\hbar$ の矢が、$z$ 成分 $\pm0.5\,\hbar$ の円錐の上にある絵になります（矢と $z$ 軸の角は約 $55°$）

$S_x$ と $S_y$ の固有ベクトル（$+\hbar/2$ と $-\hbar/2$ の状態）も見ておきます。

```python
for name, S in [("Sx", Sx), ("Sy", Sy)]:
    vals, vecs = np.linalg.eigh(S)                 # 固有値の小さい順（-1/2, +1/2）
    for k in range(2):
        v = vecs[:, k] * np.exp(-1j * np.angle(vecs[0, k]))   # 1つ目の成分が正の実数になるように全体の位相をそろえる
        print(f"{name} = {vals[k]:+.1f} ħ の状態：{np.round(v, 4)}")
```

$S_x = \pm\hbar/2$ の状態は $(1, \pm1)/\sqrt2 = (|\!\uparrow\rangle \pm |\!\downarrow\rangle)/\sqrt2$、$S_y = \pm\hbar/2$ の状態は $(1, \pm i)/\sqrt2$ です（全体の位相は測れないので、どれか1つの成分が正の実数になるようにそろえました。第1部 第13回）。$x$ の向きの上向きは、$z$ の上向きと下向きを同じ大きさで重ねた状態です。

### どの向きでも $\pm\hbar/2$：向き $\vec n$ のスピン

長さ 1 のベクトル $\vec n = (\sin\theta\cos\phi, \sin\theta\sin\phi, \cos\theta)$（$z$ 軸から角 $\theta$、$z$ 軸のまわりに角 $\phi$ の向き）の成分は $S_n = n_xS_x + n_yS_y + n_zS_z$ です。その $+\hbar/2$ の状態は

$$
|\!\uparrow_{\vec n}\rangle = \begin{pmatrix} \cos(\theta/2) \\ e^{i\phi}\sin(\theta/2) \end{pmatrix}
$$

です（角が **半分** の $\theta/2$ になっていることに注意してください）。でたらめな向きでいくつか確かめます。

```python
def S_along(theta, phi):
    """向き n = (sinθ cosφ, sinθ sinφ, cosθ) のスピンの成分 S_n（ħ を単位）"""
    n = [np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)]
    return n[0] * Sx + n[1] * Sy + n[2] * Sz

def up_along(theta, phi):
    """S_n = +ħ/2 の状態 (cos(θ/2), e^{iφ} sin(θ/2))"""
    return np.array([np.cos(theta / 2), np.exp(1j * phi) * np.sin(theta / 2)])

rng = np.random.default_rng(1)
for _ in range(3):
    theta, phi = np.arccos(rng.uniform(-1, 1)), rng.uniform(0, 2 * np.pi)   # でたらめな向き
    Sn = S_along(theta, phi)
    chi = up_along(theta, phi)
    print(f"θ = {np.degrees(theta):6.1f}°, φ = {np.degrees(phi):6.1f}°：固有値 {np.round(np.linalg.eigvalsh(Sn), 6)}、"
          f"S_n χ = +½ χ か → {np.allclose(Sn @ chi, 0.5 * chi)}")
```

どの向きでも固有値は $\pm\frac12$ で、上の式の状態が $+\frac12$ の固有ベクトルになっています。

では、$z$ の上向き $|\!\uparrow\rangle$ の電子で、向き $\vec n$ の成分を測ると、$+\hbar/2$ はどんな確率で出るでしょうか。ボルンの規則から $P(+) = |\langle\uparrow_{\vec n}|\!\uparrow\rangle|^2 = \cos^2(\theta/2)$ です。平均は

$$
\langle S_n\rangle = \frac{\hbar}{2}\cos^2\frac{\theta}{2} - \frac{\hbar}{2}\sin^2\frac{\theta}{2} = \frac{\hbar}{2}\cos\theta
$$

で、長さ $\hbar/2$ の矢を向き $\vec n$ に映した影（射影）と同じです。**平均は古典のベクトルのようにふるまいますが、1回1回の測定で出るのは、いつも $+\hbar/2$ か $-\hbar/2$ のどちらか** です。

```python
thetas = np.linspace(0, np.pi, 200)
P_up = np.cos(thetas / 2)**2
plt.figure(figsize=(6.5, 4))
plt.plot(np.degrees(thetas), P_up, label=r"$+\hbar/2$ が出る確率 $\cos^2(\theta/2)$")
plt.plot(np.degrees(thetas), np.cos(thetas) / 2, "--", label=r"平均 $\langle S_n\rangle$ [ħ] $= \frac{1}{2}\cos\theta$")
plt.axhline(0, color="gray", lw=0.5)
plt.xlabel("測る向きと z 軸の角 θ [°]")
plt.ylabel("確率（単位なし）／平均 [ħ]")
plt.title("z の上向きの電子で、向き n の成分を測る")
plt.legend()
plt.grid(True)
plt.show()
```

$\theta = 0$（同じ $z$ の向き）では必ず $+\hbar/2$、$\theta = 180°$（逆向き）では必ず $-\hbar/2$、$\theta = 90°$（$x$ や $y$ の向き）ではちょうど半々です。

### やってみよう

`up_along` で $\theta = 360°$（`2 * np.pi`）、$\phi = 0$ を計算してみましょう。向き $\vec n$ は1周して $z$ の向きに戻ったのに、状態は $|\!\uparrow\rangle$ の $-1$ 倍になります。全体に掛かる $-1$ は測れない（第1部 第13回の全体の位相）ので、この状態だけを測っても違いは出ませんが、この性質は後の節でもう一度出てきます。

## 続けて測る：$z$ で測ってから $x$ で測る

シュテルン・ゲルラッハの装置は、スピンの成分を測る装置です。原子が上に曲がったか下に曲がったかが、記録として残ります。片方の道をふさいで、もう片方だけを次の装置に送れば、「測って、ある値が出たものだけを選ぶ」ことができます（第1部 第13回の偏光板と同じ役割です）。

第1部 第13回の決まりを、スピンでもう一度書きます。

- $A$ を測ると、固有値 $a_n$ のどれかが確率 $|\langle v_n|\chi\rangle|^2$ で出る（ボルンの規則）
- 記録が残った後の状態は、出た値の固有ベクトル $|v_n\rangle$ にして計算する（射影。理想的な測り方の決まり）

第1部 第13回と同じ、1回の測定を乱数でまねる関数を作ります（この回だけで動くように、もう一度書きます）。

```python
def measure(chi, A, rng):
    """状態 chi で A を1回測る。出た値と、測った後の状態（射影して長さ 1 に直したもの）を返す"""
    vals, vecs = np.linalg.eigh(A)
    probs = np.abs(vecs.conj().T @ chi)**2         # ボルンの規則 |<v_n|χ>|²（スピンでは縮退がない）
    k = rng.choice(len(vals), p=probs / probs.sum())
    return vals[k], vecs[:, k]                     # 出た値と、その固有ベクトル

up = np.array([1, 0], dtype=complex)               # z の上向き |↑>
```

次の実験をまねます。1台目の装置（$z$ の向き）で上に曲がった原子だけを選びます。それを、

- (A) もう一度 $z$ の向きの装置に通す
- (B) $x$ の向きの装置に通し、$+$ に曲がったものだけを選んで、もう一度 $z$ の向きの装置に通す

```python
rng = np.random.default_rng(0)
n_trial = 10000

# (A) z → z
res_A = np.array([measure(up, Sz, rng)[0] for _ in range(n_trial)])
print(f"(A) z の上向きを、もう一度 z で測る：+½ が出た割合 {np.mean(res_A > 0):.4f}")

# (B) z → x → z
res_x, res_z = [], []
for _ in range(n_trial):
    sx_val, chi_after = measure(up, Sx, rng)       # x で測る
    res_x.append(sx_val)
    if sx_val > 0:                                 # x で + が出たものだけを、次の装置へ
        res_z.append(measure(chi_after, Sz, rng)[0])
res_x, res_z = np.array(res_x), np.array(res_z)
print(f"(B) x で測る：+½ が出た割合 {np.mean(res_x > 0):.4f}（ボルンの規則 {abs(np.vdot(up_along(np.pi / 2, 0), up))**2:.2f}）")
print(f"    x で + だったものを z で測る：+½ の割合 {np.mean(res_z > 0):.4f}、-½ の割合 {np.mean(res_z < 0):.4f}（{len(res_z)} 個のうち）")
```

- (A)：$z$ の上向きを選んだ後に、すぐもう一度 $z$ で測ると、必ず上向きです（第1部 第13回の「すぐに同じ量を測り直すと、必ず同じ値」）
- (B)：$x$ で測ると $+$ と $-$ が半々です（$\theta = 90°$ なので $\cos^2 45° = 1/2$）。そして、$x$ で $+$ だったものを $z$ で測ると、**また半々** になります。1台目で上向きだけを選んだのに、下向きが半分出てきます

(B) で何が起きたかを、状態で追います。1台目の後は $|\!\uparrow\rangle$ です。$x$ で $+$ が出ると、状態は $|\!+x\rangle = (|\!\uparrow\rangle + |\!\downarrow\rangle)/\sqrt2$ に変わります（射影）。この状態は $z$ については上向きと下向きを同じ大きさで重ねたものなので、$z$ で測ると半々です。$S_x$ と $S_z$ は交換しないので、$x$ の値が決まった状態では $z$ の値は決まっていない、ということです。

これは、第1部 第13回の **3枚の偏光板** と同じ形です。縦と横の偏光板の間に斜めの板を入れると光が通るようになったのと同じく、「$z$ の上向きだけ」→「$z$ の下向きだけ」と続けると1個も通りませんが、間に $x$ の装置を入れると通るようになります（例題3で調べます）。

### やってみよう

(B) の2台目を $x$ ではなく $y$ の向き（`Sy`）に変えてみましょう。結果は変わるでしょうか。また、2台目を $z$ から $30°$ だけ傾けた向き（`S_along(np.pi / 6, 0)`）にすると、2台目で $+$ が出る割合と、3台目で下向きが出る割合はどうなるでしょうか。

## 磁場の中でスピンは首を振る（ラーモアの歳差）

### 磁場の中のスピンのハミルトニアン

電子のスピンの磁気モーメントは $\vec\mu = -g\dfrac{e}{2m_e}\vec S = -\dfrac{g\mu_B}{\hbar}\vec S$ でした。$z$ の向きの磁場 $B$ の中では、エネルギー $U = -\vec\mu\cdot\vec B$ を行列にした

$$
H = -\vec\mu\cdot\vec B = \frac{g\mu_B B}{\hbar}\,S_z = \frac{g\mu_BB}{2}\,\sigma_z = \frac{\hbar\omega}{2}\,\sigma_z, \qquad \omega = \frac{g\mu_BB}{\hbar}
$$

が、スピンのハミルトニアン（エネルギーを表す行列）です。固有値は $\pm\hbar\omega/2$ で、上向き（$\mu_z$ は負、磁場と逆向きの磁石）のほうがエネルギーが高く、下向きのほうが低くなります。段の差は $\Delta E = \hbar\omega = g\mu_BB$ です（スピンによるゼーマン効果）。$\omega$ は角振動数（単位 1/s）で、ふつうの振動数にすると $f = \omega/(2\pi)$ です。

```python
gamma_e = g_e * mu_B / hbar                        # ω = γB の比例係数 [1/(s·T)]
print(f"電子：f / B = {gamma_e / (2 * np.pi) / 1e9:.4f} GHz/T"
      f"（scipy.constants の値 {const.physical_constants['electron gyromag. ratio in MHz/T'][0] / 1e3:.4f} GHz/T）")
B = 1.0                                            # 磁場 [T]
omega = gamma_e * B                                # [1/s]
print(f"B = {B} T：f = {omega / (2 * np.pi) / 1e9:.2f} GHz、周期 T = {2 * np.pi / omega * 1e12:.1f} ps、ΔE = {hbar * omega / e * 1e6:.1f} μeV")
```

1 T の中の電子では、$f \approx 28$ GHz（マイクロ波）、周期は約 36 ps（ピコ秒、$10^{-12}$ 秒）です。

### 時間発展を、行列の指数関数で求める

第1部 第12回で、2つの井戸の時間の変化を、ハミルトニアンの固有ベクトルで展開し、各成分に $e^{-iE_nt/\hbar}$ を掛けて戻して求めました。これを1つの式で書くと

$$
|\chi(t)\rangle = e^{-iHt/\hbar}\,|\chi(0)\rangle
$$

です。行列の **指数関数** $e^{A}$ は、ふつうの指数関数の級数 $e^x = 1 + x + x^2/2! + \cdots$ の $x$ に行列 $A$ を入れたもの $I + A + A^2/2! + \cdots$ で決めます。$A$ が対角行列なら、対角の各成分を指数関数にしたものになり、一般には、固有ベクトルの行列 $V$ を使って

$$
e^{-iHt/\hbar} = V\begin{pmatrix} e^{-iE_1t/\hbar} & 0 \\ 0 & e^{-iE_2t/\hbar} \end{pmatrix}V^\dagger
$$

と、第1部 第12回の「展開して、掛けて、戻す」と同じことになります（ここでは結果だけ使います）。SciPy の `scipy.linalg.expm` は、行列の指数関数を計算する関数です。2つのやり方が一致するかを確かめます。

```python
H = hbar * omega / 2 * sz                          # ハミルトニアン [J]
t_test = 7.3e-12                                   # 適当な時刻 [s]
U_expm = expm(-1j * H * t_test / hbar)             # 行列の指数関数で
E_vals, V = np.linalg.eigh(H)
U_eig = V @ np.diag(np.exp(-1j * E_vals * t_test / hbar)) @ V.conj().T   # 固有ベクトルで展開して
print("2つのやり方の差の最大 =", np.abs(U_expm - U_eig).max())
print("e^{-iHt/ħ} =\n", np.round(U_expm, 4))
```

差はほぼ 0 です。$H$ が対角なので、$e^{-iHt/\hbar}$ も対角で、上向きの成分に $e^{-i\omega t/2}$、下向きの成分に $e^{+i\omega t/2}$ が掛かるだけです。

### $x$ の向きのスピンが、$z$ 軸のまわりを回る

$x$ の上向き $|\!+x\rangle = (1, 1)/\sqrt2$ から始めて、スピンの3つの成分の期待値 $\langle S_x\rangle$、$\langle S_y\rangle$、$\langle S_z\rangle$ が時間とともにどう変わるかを計算します。

```python
T_L = 2 * np.pi / omega                            # 周期 [s]
times = np.linspace(0, 2 * T_L, 400)
chi0 = np.array([1, 1], dtype=complex) / np.sqrt(2)   # x の上向き
expS = []
for t in times:
    chi_t = expm(-1j * H * t / hbar) @ chi0
    expS.append([np.vdot(chi_t, S @ chi_t).real for S in (Sx, Sy, Sz)])
expS = np.array(expS)                              # 期待値 [ħ]

fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
for k, name in enumerate(["x", "y", "z"]):
    axes[0].plot(times * 1e12, expS[:, k], label=fr"$\langle S_{name}\rangle$")
axes[0].set_xlabel("時間 t [ps]")
axes[0].set_ylabel("スピンの期待値 [ħ]")
axes[0].set_title(f"B = {B} T の中の電子のスピン")
axes[0].legend()
axes[0].grid(True)
axes[1].plot(expS[:, 0], expS[:, 1])
axes[1].plot(expS[0, 0], expS[0, 1], "ro", label="t = 0")
axes[1].plot(expS[20, 0], expS[20, 1], "g^", label="少し後")
axes[1].set_aspect("equal")
axes[1].set_xlabel(r"$\langle S_x\rangle$ [ħ]")
axes[1].set_ylabel(r"$\langle S_y\rangle$ [ħ]")
axes[1].set_title("上（+z）から見た向き")
axes[1].legend()
axes[1].grid(True)
plt.tight_layout()
plt.show()
```

$\langle S_z\rangle$ は 0 のまま変わらず、$\langle S_x\rangle$ と $\langle S_y\rangle$ が、長さ $\hbar/2$ のまま、角振動数 $\omega$ で回ります（$\langle S_x\rangle = \frac{\hbar}{2}\cos\omega t$、$\langle S_y\rangle = \frac{\hbar}{2}\sin\omega t$）。スピンの平均の向きが、磁場の向き（$z$ 軸）のまわりを首を振るように回る、この運動を **ラーモアの歳差**（首振り運動）、$\omega$ を **ラーモアの角振動数** といいます。$S_z$ が変わらないのは、$H \propto S_z$ と $S_z$ が交換するからです（エネルギーの固有状態の成分の大きさは変わりません）。

古典力学でも、同じことが起きます。磁場は磁石にトルク $\vec\mu\times\vec B$ を及ぼし、それが角運動量の向きを変えます。傾いたこまが、重力のトルクで倒れずに首を振るのと同じ形です（教材2 第22回「こまの首振り（歳差運動：トルクが角運動量の向きを変える。難しいので飛ばしてもよい）」）。古典の計算でも、首振りの角振動数は同じ $\omega = g\mu_BB/\hbar$ で、傾きの角によりません。期待値は古典の式に従って動くのです。これは第1部 第11回「測れる量と演算子、期待値」のエーレンフェストの定理と同じ考え方で、そこで出てきた式 $\dfrac{d\langle A\rangle}{dt} = \dfrac{1}{i\hbar}\langle[A, H]\rangle$ を $A = S_x, S_y, S_z$ に使い、交換関係 $[S_x, S_y] = i\hbar S_z$ などを使うと、古典の首振りと同じ式が出てきます（結果だけ使います）。第11回では、力が位置の1次式でないと平均が古典の道すじからずれましたが、ここでは $H$ が $\vec S$ の1次式なので、ずれずに古典の式どおりに動きます。ただし、1回1回スピンの成分を測ると、出るのはやはり $\pm\hbar/2$ のどちらかです。

最後に、ちょうど1周期 $T = 2\pi/\omega$ たった後の状態を見ます。

```python
chi_T = expm(-1j * H * T_L / hbar) @ chi0
print("χ(0) =", np.round(chi0, 4))
print("χ(T) =", np.round(chi_T, 4))
print("χ(2T) =", np.round(expm(-1j * H * 2 * T_L / hbar) @ chi0, 4))
```

1周期（スピンの向きが $360°$ 回って元に戻った）後の状態は、元の **$-1$ 倍** で、2周期（$720°$）でやっと元に戻ります。前の節の「やってみよう」で見た、$\theta/2$ の半分の角から来る性質で、角運動量が半整数のときに特有のものです。全体に掛かる $-1$ は、この電子だけを測っても見えませんが、2つの道に分けた中性子（中性子もスピン $1/2$ です）の片方だけを磁場の中で首振りさせてから干渉させる実験で、この符号の変化が確かめられています（1975 年、ラウホらのグループと、ワーナーらのグループ）。

### 刻みを変えると：シュレーディンガー方程式を少しずつ解く

行列の指数関数を使わずに、シュレーディンガー方程式 $i\hbar\,d\chi/dt = H\chi$ を、オイラー法（短い時間 $\Delta t$ ごとに $\chi \to \chi - \frac{i}{\hbar}H\chi\,\Delta t$）で解くとどうなるかを、比べておきます。

```python
for n_step in [50, 500, 5000]:
    dt = T_L / n_step
    chi = chi0.copy()
    for _ in range(n_step):
        chi = chi - 1j * (H @ chi) / hbar * dt     # オイラー法の1歩
    print(f"1周期を {n_step:5d} 歩：長さ |χ| = {np.linalg.norm(chi):.5f}、χ(T) = {np.round(chi, 4)}")
```

オイラー法では、1歩ごとに状態の長さが少しずつ伸び、長さ 1（確率の合計が 1）が守られません。刻みを 10 倍細かくすると、ずれはおよそ 10 分の 1 になります。`expm` は長さを正しく保つので（$e^{-iHt/\hbar}$ は長さを変えない行列です）、この回では `expm` を使います。

### やってみよう

`B` を 0.1 T や 3 T に変えて、周期がどう変わるかを見ましょう（$\omega \propto B$）。また、`chi0` を $z$ から $30°$ 傾けた向きの上向き `up_along(np.pi / 6, 0)` にすると、$\langle S_z\rangle$ と、$\langle S_x\rangle$・$\langle S_y\rangle$ の回る円の大きさはどうなるでしょうか。

## 実例：MRI と電子スピン共鳴

### MRI：体の中の水の陽子が、ラジオの電波の振動数で首を振る

病院の MRI（磁気共鳴画像）は、体の中の **陽子**（水素の原子核）のスピンを使います。体の大部分は水と脂肪で、水素の原子がたくさんあります。陽子もスピン $1/2$ をもち、小さな磁石です。ただし、陽子は電子より約 1840 倍重いので、磁石はずっと弱く、ラーモアの振動数もずっと低くなります（陽子の g 因子は約 5.6 なので、電子との比は 1840 倍ではなく、下で見るとおり約 660 倍です）。陽子の $f/B$ は約 42.58 MHz/T です（scipy.constants の値）。

```python
gamma_p_MHz = const.physical_constants["proton gyromag. ratio in MHz/T"][0]          # 陽子の f/B [MHz/T]
gamma_e_MHz = const.physical_constants["electron gyromag. ratio in MHz/T"][0]        # 電子の f/B [MHz/T]
print(f"陽子：f/B = {gamma_p_MHz:.3f} MHz/T、電子：f/B = {gamma_e_MHz:.1f} MHz/T、比 = {gamma_e_MHz / gamma_p_MHz:.0f}")
for B_mri in [1.5, 3.0]:
    print(f"MRI の磁場 {B_mri} T：陽子のラーモアの振動数 = {gamma_p_MHz * B_mri:.1f} MHz")
```

ふつうの MRI の磁場 1.5 T や 3 T では、約 64 MHz、128 MHz で、ラジオやテレビの電波と同じくらいの振動数です。MRI は、この振動数の電波を体に当ててスピンを傾け、スピンが首を振りながら出す電波を受けとります。磁場の強さを場所によって少しずつ変えておくと、場所ごとにラーモアの振動数が違うので、返ってくる電波の振動数から、どこから来た信号かが分かり、画像が作れます。X 線を使わずに体の中を見られます。

どれくらいの陽子が「低いエネルギーの向き」にそろっているかを見積もります。熱の中では、エネルギーの差 $\Delta E$ の2つの状態の数の比は $e^{-\Delta E/(k_BT)}$ です（ボルツマン因子。教材6 第5回「エネルギーの分かれ方（ボルツマン分布）」。ここでは結果だけ使います）。2つの状態の数の差の割合は $\tanh(\Delta E/(2k_BT))$ になります。

```python
B_mri = 1.5                                        # [T]
T_body = 310.0                                     # 体温 [K]
dE = h * gamma_p_MHz * 1e6 * B_mri                 # 陽子のスピンの段の差 ΔE = h f [J]
excess = np.tanh(dE / (2 * k_B * T_body))          # (低い向きの数 - 高い向きの数) / 全体
print(f"ΔE = {dE:.3e} J、k_B T = {k_B * T_body:.3e} J、ΔE/(k_B T) = {dE / (k_B * T_body):.2e}")
print(f"数の差の割合 = {excess:.2e}（100 万個のうち約 {excess * 1e6:.0f} 個）")
n_H_per_mL = 1.0 / 18.015 * 2 * const.N_A          # 水 1 mL（1 g）の中の水素の原子核の数
print(f"水 1 mL の陽子 {n_H_per_mL:.1e} 個のうち、そろっている分 {n_H_per_mL * excess:.1e} 個")
```

エネルギーの差は熱のエネルギーの 10 万分の 1 ほどで、低い向きの陽子が多いのは 100 万個のうち 5 個ほどです。それでも、水 1 mL には陽子が $7\times10^{22}$ 個ほどあるので、そろった分が $3\times10^{17}$ 個ほどになり、信号として受けとれます。磁場を強くすると、そろう割合も、首振りの振動数も上がり、信号が強くなります。

### 電子スピン共鳴

同じことを電子のスピンでするのが **電子スピン共鳴**（ESR）です。電子の $f/B$ は陽子の約 660 倍なので、0.34 T ほどの磁場で、約 9.5 GHz のマイクロ波（電子レンジの 2.45 GHz より高い振動数）を吸います。ふつうの分子では、電子は上向きと下向きが組になって磁石が打ち消し合っているので、信号が出ません。組になっていない電子をもつもの（フリーラジカルと呼ばれる反応しやすい分子や、一部の金属のイオンなど）だけが信号を出すので、それらを見つけて調べるのに使われています。

磁場と、吸う電波の振動数の関係を、電子と陽子で図にします。

```python
B_range = np.logspace(-5, 1, 200)                  # 磁場 [T]（10 μT から 10 T）
plt.figure(figsize=(7, 4.5))
plt.loglog(B_range, gamma_e_MHz * 1e6 * B_range, label="電子（電子スピン共鳴）")
plt.loglog(B_range, gamma_p_MHz * 1e6 * B_range, label="陽子（MRI）")
plt.plot([0.34], [gamma_e_MHz * 1e6 * 0.34], "o", color="C0")
plt.annotate("ESR：0.34 T、約 9.5 GHz", (0.34, gamma_e_MHz * 1e6 * 0.34), textcoords="offset points", xytext=(-150, 10))
for B_mri in [1.5, 3.0]:
    plt.plot([B_mri], [gamma_p_MHz * 1e6 * B_mri], "s", color="C1")
plt.annotate("MRI：1.5 T・3 T", (1.5, gamma_p_MHz * 1e6 * 1.5), textcoords="offset points", xytext=(-110, 12))
plt.axvline(5e-5, color="gray", ls=":", lw=1)
plt.text(6e-5, 2e9, "地球の磁場（約 50 μT）", fontsize=9)
plt.xlabel("磁場 B [T]")
plt.ylabel("ラーモアの振動数 f [Hz]")
plt.title("スピンの首振りの振動数は、磁場に比例する")
plt.legend(loc="lower right")
plt.grid(True, which="both", alpha=0.3)
plt.show()
```

どちらも振動数は磁場に比例し（図の上では傾き 1 の直線）、電子の線は陽子の線の約 660 倍上にあります。

## 例題

### 例題1

地球の磁場（約 $5\times10^{-5}$ T）、1.5 T、3 T のそれぞれで、陽子と電子のラーモアの振動数 [Hz] と、スピンの段の差 $\Delta E = hf$ [eV] を求めましょう。地球の磁場の中の陽子の振動数は、人の耳に聞こえる音（約 20 Hz から 20 kHz）の範囲に入るでしょうか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。f/B が MHz/T で与えられているとき、B [T] での振動数を Hz で出すには、何を掛ければよいですか。」

### 例題2

$z$ の上向きの電子で、$x$–$z$ の面の中で $z$ 軸から角 $\theta$ だけ傾けた向きのスピンの成分を測ります。$\theta = 0°, 30°, 60°, 90°, 120°, 180°$ のそれぞれで、`measure` を使って 2000 回の測定をまね、$+\hbar/2$ が出た割合を式 $\cos^2(\theta/2)$ と比べましょう。出た値の平均も $\frac{\hbar}{2}\cos\theta$ と比べてください。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。x–z の面の中で z 軸から θ 傾けた向きのスピンの行列は、Sx と Sz を使ってどう書けますか。」

### 例題3

3台のシュテルン・ゲルラッハの装置を並べます。1台目は $z$ の向きで上向きだけを通し、2台目は $x$–$z$ の面の中で $z$ 軸から角 $\theta$ の向きで $+$ だけを通し、3台目は $z$ の向きで **下向き** だけを通します。1台目を通った原子のうち、3台目まで通る割合を $\theta$ の式で書き、$0° \le \theta \le 180°$ でグラフに描きましょう。いちばん多く通るのは $\theta$ がいくつのときで、その割合はいくつですか。2台目を取り去ると、どうなるでしょうか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。続けて測るとき、通る割合は、それぞれの装置で通る確率をどう組み合わせればよいですか。」

### 例題4

磁場を $x$ の向きにかけると、電子のスピンのハミルトニアンは $H = \frac{\hbar\omega}{2}\sigma_x$ になります。$z$ の上向き $|\!\uparrow\rangle$ から始めて、`expm` で時間発展を計算し、$z$ の上向きが見つかる確率 $|\langle\uparrow|\chi(t)\rangle|^2$ を、$B = 0.01$ T で、時間 [ns] を横軸にして描きましょう。スピンが初めてちょうど下向きになる（確率が 0 になる）のは何 ns 後ですか。それは周期 $T = 2\pi/\omega$ の何倍でしょうか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。磁場が x の向きのとき、スピンの平均の向きは、どの軸のまわりを回りますか。」

## この回のポイント

- 回る電荷は小さな磁石で、$\vec\mu = \frac{q}{2M}\vec L$。電子の軌道では $\mu_z = -m\mu_B$（$\mu_B = e\hbar/2m_e \approx 9.27\times10^{-24}$ J/T）。シュテルン・ゲルラッハの実験（1922 年、銀の原子）で流れが2本に分かれたことは、奇数本（$2\ell + 1$）になる軌道角運動量では説明できず、電子が生まれつきもつ角運動量 **スピン $1/2$**（$S_z = \pm\hbar/2$、$S^2 = \frac34\hbar^2$）で説明される。スピンは本当に回っている運動ではなく（表面が光より速くなってしまう）、角運動量としては本物
- スピンの状態は2成分のベクトル、成分は $S_i = \frac{\hbar}{2}\sigma_i$（パウリ行列）。どの向きで測っても $\pm\hbar/2$ が出て、$z$ の上向きを $\theta$ 傾けた向きで測ると $+$ の確率は $\cos^2(\theta/2)$。$z$ → $x$ → $z$ と続けて測ると、$x$ の後の $z$ は半々になる
- 磁場の中では $H = \frac{g\mu_BB}{2}\sigma_z$（$g \approx 2$。さらに精密にはわずかにずれる）で、$e^{-iHt/\hbar}$（`expm`）で時間発展を計算すると、スピンの平均の向きが角振動数 $\omega = g\mu_BB/\hbar$ で首を振る（ラーモアの歳差）。陽子では 1 T あたり約 42.6 MHz で MRI に、電子では約 28 GHz で電子スピン共鳴に使われる

## 解答

### 例題1の解答

```python
for B_ex in [5e-5, 1.5, 3.0]:
    f_p = gamma_p_MHz * 1e6 * B_ex                 # 陽子 [Hz]
    f_e = gamma_e_MHz * 1e6 * B_ex                 # 電子 [Hz]
    print(f"B = {B_ex:g} T：陽子 {f_p:.4g} Hz（ΔE = {h * f_p / e:.2e} eV）、電子 {f_e:.4g} Hz（ΔE = {h * f_e / e:.2e} eV）")
```

地球の磁場の中の陽子は約 2.1 kHz で、耳に聞こえる音の範囲に入ります（空気の振動ではなく磁場の振動なので、そのまま耳に聞こえるわけではありません。コイルで電気の信号にしてスピーカーにつなげば、音として聞けます）。この振動数を測って地球の磁場の強さを求める装置（プロトン磁力計）が、地下の資源や遺跡の調査に使われています。1.5 T では陽子 64 MHz（$\Delta E \approx 2.6\times10^{-7}$ eV）、電子 42 GHz、3 T では陽子 128 MHz、電子 84 GHz です。どの $\Delta E$ も、室温の熱のエネルギー（約 0.026 eV）よりずっと小さく、電子でも $10^{-4}$ eV ほどです。

### 例題2の解答

```python
rng = np.random.default_rng(0)
for deg in [0, 30, 60, 90, 120, 180]:
    th = np.radians(deg)
    S_theta = np.sin(th) * Sx + np.cos(th) * Sz    # x–z の面の中で z から θ 傾けた向きの成分
    results = np.array([measure(up, S_theta, rng)[0] for _ in range(2000)])
    print(f"θ = {deg:3d}°：+½ の割合 {np.mean(results > 0):.3f}（cos²(θ/2) = {np.cos(th / 2)**2:.3f}）、"
          f"平均 {np.mean(results):+.3f} ħ（½cosθ = {0.5 * np.cos(th):+.3f} ħ）")
```

割合は $\cos^2(\theta/2)$ と、平均は $\frac12\cos\theta\,\hbar$ と、2000 回のまねのばらつき（0.01 ほど）の範囲で合います。$\theta = 0°$ と $180°$ では、まねでも必ず同じ値が出ます。$\theta = 90°$ では半々です。

### 例題3の解答

```python
thetas_deg = np.linspace(0, 180, 181)
th = np.radians(thetas_deg)
P_pass = np.cos(th / 2)**2 * np.sin(th / 2)**2     # 2台目を通る cos²(θ/2) × 3台目（z の下向き）を通る sin²(θ/2)

# 行列でも確かめる（θ = 90°）
th_c = np.pi / 2
vals, vecs = np.linalg.eigh(np.sin(th_c) * Sx + np.cos(th_c) * Sz)
v_plus = vecs[:, 1]                                # 2台目の + の状態
down = np.array([0, 1], dtype=complex)
print(f"θ = 90°：行列で {abs(np.vdot(v_plus, up))**2 * abs(np.vdot(down, v_plus))**2:.4f}、式で {np.sin(th_c)**2 / 4:.4f}")

plt.figure(figsize=(6.5, 4))
plt.plot(thetas_deg, P_pass)
plt.xlabel("2台目の向きと z 軸の角 θ [°]")
plt.ylabel("3台目まで通る割合（単位なし）")
plt.title("z の上向き → θ の向きの + → z の下向き")
plt.grid(True)
plt.show()
print(f"いちばん多いのは θ = {thetas_deg[np.argmax(P_pass)]:.0f}° で、割合 {P_pass.max():.3f}")
```

2台目で $+$ が出る確率は $\cos^2(\theta/2)$、その後の状態 $|\!\uparrow_{\vec n}\rangle$ で $z$ の下向きが出る確率は $\sin^2(\theta/2)$ なので、通る割合は

$$
P = \cos^2\frac{\theta}{2}\,\sin^2\frac{\theta}{2} = \frac{\sin^2\theta}{4}
$$

です。いちばん多いのは $\theta = 90°$（$x$ の向き）で、$1/4$ です。2台目を取り去ると、$z$ の上向きを $z$ の下向きで選ぶことになり、1個も通りません（$\theta = 0°$ と同じ）。$\theta = 180°$ でも 0 です（2台目で $+$ が出る確率が 0）。第1部 第13回の3枚の偏光板（間の板 $45°$ で $1/4$）と同じ形ですが、偏光では $45°$、スピンでは $90°$ で最大になります。偏光の確率が $\cos^2(\text{角})$、スピンの確率が $\cos^2(\text{角}/2)$ と、スピンでは角が半分になるからです。

### 例題4の解答

```python
B4 = 0.01                                          # [T]
omega4 = gamma_e * B4                              # [1/s]
H4 = hbar * omega4 / 2 * sx                        # x の向きの磁場のハミルトニアン [J]
T4 = 2 * np.pi / omega4                            # 周期 [s]
times4 = np.linspace(0, 2 * T4, 400)
P_up4 = [abs(np.vdot(up, expm(-1j * H4 * t / hbar) @ up))**2 for t in times4]

plt.figure(figsize=(7, 4))
plt.plot(times4 * 1e9, P_up4)
plt.xlabel("時間 t [ns]")
plt.ylabel("z の上向きが見つかる確率（単位なし）")
plt.title(f"x の向きの磁場 {B4} T の中の電子")
plt.grid(True)
plt.show()
print(f"周期 T = {T4 * 1e9:.3f} ns、初めて下向きになるのは T/2 = {T4 / 2 * 1e9:.3f} ns 後")
```

確率は $\cos^2(\omega t/2)$ の形で 1 と 0 の間を行き来します。0.01 T では $f \approx 280$ MHz、周期 $T \approx 3.57$ ns で、初めてちょうど下向きになるのは半周期 $T/2 \approx 1.78$ ns 後です。スピンの平均の向きが、磁場の向き（$x$ 軸）のまわりを首を振り、$y$–$z$ の面の中を回るので、半周で $+z$ から $-z$ に移ります。

次の回：第20回「2つの状態だけの系と量子ビット」
