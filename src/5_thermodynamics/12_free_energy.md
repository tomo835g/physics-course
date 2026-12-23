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

# 教材5「熱力学」第12回　自由エネルギーと、変化の向き

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/5_thermodynamics/12_free_energy.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

## この回でできるようになること

- 身のまわりの変化（まわりと熱をやり取りする系）で、変化の向きを「系だけの量」で判定する理由を説明できる。温度 $T$ の熱浴の中では、まわりの $\Delta S$ が $-Q/T$ なので、全体の $\Delta S \ge 0$ が、温度と体積が一定なら $\Delta F \le 0$（$F = U - TS$）、温度と圧力が一定なら $\Delta G \le 0$（$G = H - TS$、$H = U + pV$）と書き直せる。条件（系の始めと終わりの温度が熱浴の温度と同じ、体積または圧力が一定、体積が変わる仕事のほかに仕事が無い）を言える
- $\Delta G = \Delta H - T\Delta S$ の「エネルギーを下げたい」と「エントロピーを上げたい」の綱引きで、温度によってどちらが勝つかが変わることを、氷が融ける・水が蒸発する・ゴムを伸ばす・冷却パックの例で、数とグラフで説明できる。$F$ が、温度一定で取り出せる仕事の最大であること（「自由」の意味）を、理想気体で確かめられる
- 第11回の $\mathrm{d}U = T\,\mathrm{d}S - p\,\mathrm{d}V$ から $\mathrm{d}F = -S\,\mathrm{d}T - p\,\mathrm{d}V$、$\mathrm{d}G = -S\,\mathrm{d}T + V\,\mathrm{d}p$ を導き、$\left(\dfrac{\partial G}{\partial T}\right)_p = -S$ などを SymPy で確かめられる

## 先に済ませておく回

この教材の第5回「熱もエネルギー（熱力学第1法則）と、気体の温まりにくさ（比熱）」、第6回「気体の膨らみ方と仕事（等温変化と断熱変化）」、第10回「エントロピー」、第11回「数学：変数が2つ以上の関数と偏微分」（第1法則 $\Delta U = Q + W$（$W$ は系が**された**仕事）、孤立した系で $\Delta S \ge 0$、$\mathrm{d}U = T\,\mathrm{d}S - p\,\mathrm{d}V$、偏微分の読み方を使います）。

## 孤立していない系では、どう判定するか

第10回「エントロピー」で、第2法則を「**孤立した系では $\Delta S \ge 0$**」と言い直しました。ところが、身のまわりの変化のほとんどは、孤立していません。机の上のコップの氷は、部屋の空気と熱をやり取りしながら融けます。鍋のお湯は、ガスの火から熱をもらいます。化学反応も、生き物の体の中の変化も、まわりと熱をやり取りします。

孤立していない系に第2法則を使うには、第10回の最後で見たように、**系とまわりを合わせて1つの孤立した系とみなし**、

$$\Delta S_\text{全体} = \Delta S_\text{系} + \Delta S_\text{まわり} \ge 0$$

を調べます。でも、まわりの $\Delta S$ まで毎回数えるのは大変です。まわりが、次のように単純なら、数えなくて済みます。

**まわりが、温度 $T$ の熱浴**（とても大きくて、熱をやり取りしても温度が変わらないもの。部屋の空気、大きな水槽、など）だとします。系が熱浴から熱 $Q$ を**受け取った**（$Q > 0$ なら受け取る）とき、熱浴は $Q$ を失うので、熱浴の $\Delta S$ は第10回の「熱を受け取る温度で割る」の式から

$$\Delta S_\text{まわり} = -\frac{Q}{T}$$

です（熱浴は大きく、熱が出入りしても温度は $T$ のままなので、この式のとおりになります）。これを入れると、

$$\Delta S_\text{全体} = \Delta S_\text{系} - \frac{Q}{T} \ge 0$$

です。ここには、系の量（$\Delta S_\text{系}$ と、系が受け取る熱 $Q$）と、熱浴の温度 $T$ しかありません。**まわりのことを、$T$ の1つの数にまとめられた**わけです。

たとえば、系が $T = 300\ \mathrm{K}$ の熱浴から $Q = 1000\ \mathrm{J}$ を受け取る変化は、まわりが $-1000/300 \approx -3.3\ \mathrm{J/K}$ 減るので、系の $\Delta S$ が $3.3\ \mathrm{J/K}$ 以上でないと、起きません。

この回では、次の問いに答えます。

1. 系の量だけで、変化の向きを判定する式は、どう作るか（体積が一定のとき、圧力が一定のとき）
2. 「エネルギーを下げたい」と「エントロピーを上げたい」は、どちらが勝つのか。氷が融ける、水が蒸発する、ゴムが縮む、は、それで説明できるか
3. 自由エネルギーの「自由」とは何か。$S$ や $V$ を変えたときの変化は、どう書けるか

```python
!pip install matplotlib-fontja
```

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib_fontja
import sympy as sp
from scipy.constants import R, k          # 気体定数 [J/(mol K)]、ボルツマン定数 [J/K]
```

## 温度と体積が一定のとき：ヘルムホルツの自由エネルギー

条件を、はっきり決めます。

- まわりは、温度 $T$ の熱浴
- 系は、始めも終わりも、温度が $T$（途中は何でもよい）
- 系の体積は一定で、体積が変わる仕事のほかの仕事（電気の仕事など）は無い

体積が変わらず、ほかの仕事も無いので、$W = 0$ です。第1法則 $\Delta U = Q + W$ から $Q = \Delta U$ になります。これを $\Delta S_\text{系} - Q/T \ge 0$ に入れると

$$\Delta S_\text{系} - \frac{\Delta U}{T} \ge 0$$

です。$T > 0$ なので、$T$ をかけて符号を入れ替えると $\Delta U - T\Delta S \le 0$ です。ここで、

$$\boxed{\,F = U - TS\,}$$

を**ヘルムホルツの自由エネルギー**と呼びます。系の始めと終わりの温度が、どちらも熱浴と同じ $T$ なので、$\Delta F = \Delta(U - TS) = \Delta U - T\Delta S$ です（途中で温度が変わっても、$F$ は状態の量なので、始めと終わりだけで決まります）。したがって、

$$\boxed{\,\Delta F \le 0\qquad(\text{温度・体積が一定、ほかの仕事が無い})\,}$$

です。**温度と体積が一定なら、系の $F$ は、減る向きにしか変化しません**（等号は可逆なとき。$F$ が最小になったところで、変化が止まります）。$F$ は、$U$、$T$、$S$ という状態の量でできているので、$F$ も状態の量です。

## 温度と圧力が一定のとき：ギブズの自由エネルギー

実験室や台所、化学反応、生き物の体は、体積が一定というより、**圧力が一定**（大気圧）の中にあります。条件は次のとおりです。

- まわりは、温度 $T$、圧力 $p$ の熱浴（空気など）
- 系は、始めも終わりも、温度 $T$、圧力 $p$（途中は何でもよい）
- 体積が変わる仕事のほかの仕事は無い

体積が $\Delta V$ だけ変わると、系は圧力 $p$ のまわりを押し返しながら変化するので、系がされる仕事は $W = -p\,\Delta V$（第5回）です。第1法則から $Q = \Delta U - W = \Delta U + p\,\Delta V$ です。この、$U + pV$ という組み合わせに名前を付けます。

$$\boxed{\,H = U + pV\,}$$

を**エンタルピー**と呼びます。系の始めと終わりの圧力が、どちらもまわりと同じ $p$ なら $\Delta H = \Delta U + \Delta(pV) = \Delta U + p\,\Delta V$ なので、

$$Q = \Delta H\qquad(\text{圧力が一定}、\text{体積が変わる仕事のほかの仕事が無い})$$

です。**一定の圧力のもとで受け取る熱が、$\Delta H$** です。第5回で見た、水が蒸発するときの蒸発熱や、氷が融けるときの融解熱（第10回）は、どれも大気圧のもとで測った熱なので、$\Delta H$ です。（$nC_p\,\Delta T$ も、同じ理由で $\Delta H$ です。）

$Q = \Delta H$ を $\Delta S_\text{系} - Q/T \ge 0$ に入れて、体積一定のときと同じように整理すると（始めと終わりの温度が同じ $T$ なので $\Delta G = \Delta H - T\Delta S$）、

$$\boxed{\,G = H - TS,\qquad \Delta G = \Delta H - T\Delta S \le 0\qquad(\text{温度・圧力が一定、ほかの仕事が無い})\,}$$

になります。$G$ を**ギブズの自由エネルギー**と呼びます。**温度と圧力が一定なら、系の $G$ は、減る向きにしか変化しません。** 全体のエントロピーとの関係は、$\Delta S_\text{全体} = -\Delta G/T$ です（$\Delta S_\text{系} - \Delta H/T = -\Delta G/T$）。$\Delta G < 0$ は、全体の $\Delta S > 0$ と、同じことを言っています。

### 「エネルギーが低い方へ進む」だけでは、間違い

ここで、よくある言い方への注意です。「物は、エネルギーが低い方へ進む」と覚えると、間違えます。

- $\Delta G \le 0$ の $G$ は、$H - TS$ で、エネルギー $H$ だけではありません。**$-TS$ の項があるので、エネルギーが上がる変化（$\Delta H > 0$）でも、$T\Delta S$ が大きければ起きます**。氷が融けるのは、熱を吸う（$\Delta H > 0$）変化です
- この判定が使えるのは、**温度と圧力が一定で、体積が変わる仕事のほかの仕事が無い**ときです。温度と体積が一定なら、$F$ を使います。孤立した系なら、第10回の $\Delta S \ge 0$ です。条件が違うと、減る量が違います
- 分かるのは、変化の**向き**（起きてよいかどうか）だけです。**どれだけ速いか**は分かりません。たとえば、ダイヤモンドは、黒鉛（鉛筆の芯）より、$G$ が約 $2.9\ \mathrm{kJ/mol}$ 高い（$25\ ^\circ\mathrm{C}$、$1$ 気圧）ので、黒鉛に変わる向きは $\Delta G < 0$ ですが、実際には、ほとんど変わりません（変わる速さが、ものすごく遅いためです）

## 綱引き：$\Delta G = \Delta H - T\Delta S$

$\Delta G = \Delta H - T\Delta S$ は、2つの項の綱引きです。

- $\Delta H$：まわりに熱を出して $\Delta H < 0$ なら、有利（まわりのエントロピーが増える）。熱を吸って $\Delta H > 0$ なら、不利
- $-T\Delta S$：系のエントロピーが増える（$\Delta S > 0$）なら、有利

$\Delta H$ と $\Delta S$ の符号の組で、まとめます。

| $\Delta H$ | $\Delta S$ | $\Delta G$ の符号 | 起きる温度 |
|---|---|---|---|
| 負 | 正 | いつも負 | どの温度でも起きる向き |
| 正 | 負 | いつも正 | どの温度でも起きない（逆向きは起きる） |
| 負 | 負 | 低温で負 | 低温で起きる（水が凍る、など） |
| 正 | 正 | 高温で負 | 高温で起きる（氷が融ける、水が蒸発する、など） |

下の2行は、$\Delta G = 0$ になる温度 $T^* = \Delta H/\Delta S$ で、符号が入れ替わります（$\Delta H$ と $\Delta S$ が、温度によらないと近似したとき）。$T^*$ では、$\Delta G = 0$ で、どちら向きにも進まない（つりあっている）ので、$T^*$ が、**状態が変わる温度**です。

## 例1：氷が融ける

水 $1\ \mathrm{mol}$（$18.015\ \mathrm{g}$）の氷が、$1$ 気圧で融ける変化を考えます。$0\ ^\circ\mathrm{C}$（$T_m = 273.15\ \mathrm{K}$）での融解熱は、第10回と同じ $334\ \mathrm{kJ/kg}$（測定値で約 $333.5\ \mathrm{kJ/kg}$）で、一定の圧力で吸う熱なので $\Delta H$ です。$0\ ^\circ\mathrm{C}$ で氷と水が共存してつりあうなら $\Delta G = 0$ なので、

$$\Delta S = \frac{\Delta H}{T_m}$$

です（第10回の $\Delta S = mL/T_m$ と同じ式が、$\Delta G = 0$ から出ました）。この $\Delta H$ と $\Delta S$ を、温度によらない一定の値とみなすと、

$$\Delta G(T) = \Delta H - T\Delta S = \Delta H\left(1 - \frac{T}{T_m}\right)$$

です。$T > T_m$ なら負（融ける向き）、$T < T_m$ なら正（凍る向き）です。グラフにします。

```python
M_water = 18.015e-3                 # 水のモル質量 [kg/mol]
L_fus = 334e3                       # 氷の融解熱 [J/kg]（0 ℃・1 気圧、第10回と同じ値）
T_m = 273.15                        # 融ける温度 [K]

dH_fus = L_fus * M_water            # 1 mol あたりの ΔH [J/mol]
dS_fus = dH_fus / T_m               # 1 mol あたりの ΔS [J/(mol K)]（ΔG = 0 から）
print(f"ΔH = {dH_fus / 1e3:.2f} kJ/mol、ΔS = {dS_fus:.1f} J/(mol K)")

def plot_dG(ax, T_C, dH, dS, T_star_C, title):
    """ΔH、TΔS、ΔG を温度の関数として描く（ΔH、ΔS は一定とみなす）"""
    T_K = T_C + 273.15
    ax.plot(T_C, np.full_like(T_C, dH) / 1e3, label="ΔH（エネルギーの項）")
    ax.plot(T_C, T_K * dS / 1e3, label="TΔS（エントロピーの項）")
    ax.plot(T_C, (dH - T_K * dS) / 1e3, "k", lw=2.5, label="ΔG = ΔH − TΔS")
    ax.axhline(0, color="gray", lw=0.8)
    ax.axvline(T_star_C, color="gray", ls=":")
    ax.set_xlabel("温度 [℃]")
    ax.set_ylabel("[kJ/mol]")
    ax.set_title(title)
    ax.legend()

fig, ax = plt.subplots(figsize=(6, 4))
plot_dG(ax, np.linspace(-30, 30, 200), dH_fus, dS_fus, 0.0, "氷が融ける（1 mol、1 気圧）")
plt.show()
```

$\Delta H$（一定、約 $6.0\ \mathrm{kJ/mol}$）と $T\Delta S$（温度に比例して増える）の2本の線が、$0\ ^\circ\mathrm{C}$ で交わり、そこで $\Delta G = 0$ です。**低温では $\Delta H$ が大きいので、$\Delta G > 0$ で、融けません（凍る側が有利）。高温では $T\Delta S$ が大きくなって、$\Delta G < 0$ で、融けます。** 「熱を吸うので、エネルギーは上がるのに、融ける」のは、温度が高いと、エントロピーの項が勝つからです。

温度を変えると、まわり（熱浴）も含めた全体のエントロピーが、どうなるかも見ます。$T$ の熱浴の中で、$1\ \mathrm{mol}$ の氷が融けると、系は $\Delta S_\text{系} \approx 22.0\ \mathrm{J/K}$ で、熱浴は $Q = \Delta H$ を失うので $-\Delta H/T$ です。

また、**$\Delta H$ と $\Delta S$ が、温度によらず一定というのは近似**です。実際は、水と氷の比熱が違う（水が約 $76\ \mathrm{J/(mol\,K)}$、氷が約 $38\ \mathrm{J/(mol\,K)}$、0 ℃ 付近。値は物性表の概数）ので、$\Delta H$ は温度で少し変わります。比熱の差 $\Delta C_p = C_{p,\text{水}} - C_{p,\text{氷}}$ を入れると、$\Delta H(T) = \Delta H_m + \Delta C_p(T - T_m)$、$\Delta S(T) = \Delta S_m + \Delta C_p\ln(T/T_m)$ です（圧力一定で受け取る熱が $nC_p\,\mathrm{d}T$（第5回）で、これが $\mathrm{d}H$ なので $\mathrm{d}H = nC_p\,\mathrm{d}T$、また第10回の $\mathrm{d}S = nC_p\,\mathrm{d}T/T$ を、$T_m$ から $T$ まで、水と氷それぞれで足して差をとったものです）。両方で計算して比べます。

```python
Cp_water, Cp_ice = 76.0, 38.0            # 定圧モル比熱 [J/(mol K)]（0 ℃ 付近の概数）
dCp = Cp_water - Cp_ice                  # 融けたときの比熱の変化 [J/(mol K)]

print("T[℃]  ΔG一定近似[J/mol]  ΔCp入り[J/mol]   全体のΔS [J/K]   -ΔG/T [J/K]")
for T_C in [-10.0, -1.0, 1.0, 10.0]:
    T = T_C + 273.15
    dG_const = dH_fus - T * dS_fus                                 # ΔH、ΔS を一定とした ΔG
    dH_T = dH_fus + dCp * (T - T_m)
    dS_T = dS_fus + dCp * np.log(T / T_m)
    dG_cp = dH_T - T * dS_T                                        # 比熱の差を入れた ΔG
    dS_total = dS_T - dH_T / T                                     # 系 + 熱浴の ΔS
    print(f"{T_C:5.1f}  {dG_const:15.1f}  {dG_cp:15.1f}  {dS_total:15.3f}  {-dG_cp / T:12.3f}")
```

$\Delta G$ は、$\Delta H$ や $\Delta S$ 自体が変わるのに比べると、**変わり方が小さい**ことが読めます（$\pm 10\ \mathrm{K}$ で、ずれは数 $\%$）。$\Delta H$ と $\Delta S$ の温度による変化が、$\Delta H - T\Delta S$ の中で、ほとんど打ち消し合うためです（$T_m$ の近くでは、$\Delta G \approx -\Delta S_m (T - T_m)$ で、1次の範囲では $\Delta C_p$ が出てきません）。そこで、この回では、$T_m$ から $\pm 10\ \mathrm{K}$ ほどの範囲を、$\Delta H$、$\Delta S$ を一定とした式で見ます。

右の2列は一致し、**全体の $\Delta S$ が正になる温度（$T > T_m$）で $\Delta G < 0$、融けます**。逆に、$-10\ ^\circ\mathrm{C}$ では全体の $\Delta S$ が負で、氷は水にならず、（水があれば）氷になる向きです。ただし、これは、「そちらの向きに進んでよい」という判定で、速さは別です。ほこりも核も無い、きれいな水は、$0\ ^\circ\mathrm{C}$ より低くなっても凍らないことがあります（過冷却）。

### やってみよう

`T_C` の値を $0.5$、$-0.5$ などに変えて、全体の $\Delta S$ がどう変わるか見てみましょう。$0\ ^\circ\mathrm{C}$ に近づくほど、全体の $\Delta S$ が $0$ に近づきます（$0\ ^\circ\mathrm{C}$ ちょうどでは、$0$ で、可逆な変化です）。

## 例2：水が蒸発する

$1$ 気圧で、水 $1\ \mathrm{mol}$ が、同じ $1$ 気圧の水蒸気になる変化を同じように見ます。$100\ ^\circ\mathrm{C}$（$373.15\ \mathrm{K}$）での蒸発熱は、第5回では約 $2257\ \mathrm{kJ/kg}$（理科年表などの値）でした。モルあたりでは約 $40.7\ \mathrm{kJ/mol}$ です。これが $\Delta H$ で、沸点で $\Delta G = 0$ なので、$\Delta S = \Delta H/T_b$ です。

```python
L_vap = 2257e3                       # 100 ℃ での水の蒸発熱 [J/kg]（第5回と同じ値）
T_b = 373.15                         # 沸点（1 気圧）[K]
dH_vap = L_vap * M_water             # [J/mol]
dS_vap = dH_vap / T_b                # [J/(mol K)]
print(f"ΔH = {dH_vap / 1e3:.1f} kJ/mol、ΔS = {dS_vap:.1f} J/(mol K)")
print(f"（融けるときの ΔS は {dS_fus:.1f} J/(mol K)。蒸発は、その {dS_vap / dS_fus:.1f} 倍）")

fig, axs = plt.subplots(1, 2, figsize=(11, 4))
plot_dG(axs[0], np.linspace(-30, 30, 200), dH_fus, dS_fus, 0.0, "氷が融ける（1 mol、1 気圧）")
plot_dG(axs[1], np.linspace(60, 140, 200), dH_vap, dS_vap, 100.0, "水が 1 気圧の水蒸気になる（1 mol）")
plt.show()
```

融ける場合と同じ形のグラフで、$100\ ^\circ\mathrm{C}$ で $\Delta G = 0$、それより高いと $\Delta G < 0$（蒸発する側が有利）です。蒸発の $\Delta S$ は、約 $109\ \mathrm{J/(mol\,K)}$ で、融ける場合の約 $5$ 倍です。液体が気体になると、分子が動ける体積が大きく広がるためです。

注意が2つあります。第1に、ここで言う「蒸発」は、**$1$ 気圧の水蒸気（水蒸気だけの $1$ 気圧）になる**変化です。部屋の中で $20\ ^\circ\mathrm{C}$ の水が蒸発するのは、これとは別の、空気に混じった圧力の低い水蒸気になる変化です。それが起きるのは、**空気中の水蒸気の圧力（分圧）が、その温度の飽和水蒸気圧（$20\ ^\circ\mathrm{C}$ で約 $2.3\ \mathrm{kPa}$、$1$ 気圧の約 $2\ \%$）より低い**からです（洗濯物が乾く理由です）。湿度 $100\ \%$（分圧が飽和水蒸気圧に等しい）なら、つりあっていて、正味では蒸発しません。その場合に、水蒸気の圧力で $G$ がどう変わるかは、第13回「水が氷や水蒸気になる（相転移）」で扱います。第2に、蒸発の $\Delta H$ の約 $40.7\ \mathrm{kJ/mol}$ のうち、約 $3.1\ \mathrm{kJ/mol}$（$pV = RT$）は、まわりの空気を押しのける仕事に使われます（第5回で見ました）。

## 「自由」エネルギーの「自由」：取り出せる仕事の最大

$F$ や $G$ を「自由エネルギー」と呼ぶのは、「系が持つエネルギーのうち、仕事として**自由に**取り出せる分」という意味があるためです。この節で、それを式で見ます。

温度 $T$ の熱浴の中で、系が、状態 A から状態 B に変わるとします（A、B とも温度 $T$）。系が熱浴から受け取る熱を $Q$、系がされる仕事を $W$ とします（体積が変わる仕事も含めた、すべての仕事）。第1法則から $\Delta U = Q + W$、熱浴との合計の第2法則から $\Delta S - Q/T \ge 0$、つまり $Q \le T\Delta S$ です。したがって、

$$W = \Delta U - Q \ge \Delta U - T\Delta S = \Delta F$$

です。系が**する**仕事（$-W$）は、符号を逆にして

$$\boxed{\,-W \le -\Delta F\,}$$

です。**温度一定で、系が外にできる仕事は、$F$ の減少分 $-\Delta F$ が上限**で、可逆（ゆっくり）なときだけ、その上限に届きます。不可逆な変化では、上限より少なくしか取り出せません。

ことばで言うと、温度一定で取り出せる仕事の上限は、$U$ の減少分 $-\Delta U$ そのものではなく、熱浴と出入りする熱 $T\Delta S$（可逆なときの $Q$）の分だけ違う $-\Delta U + T\Delta S = -\Delta F$ です。$F = U - TS$ は、この「仕事に回せる分」を数える量です。圧力一定で、体積が変わる仕事以外の仕事（電池が取り出す電気の仕事など）を考えるときは、同じ形で、$G$ の減少分 $-\Delta G$ が、その仕事の上限です。

理想気体で確かめます。$n = 1\ \mathrm{mol}$、$T = 300\ \mathrm{K}$ の気体が、$10\ \mathrm{L}$ から $15\ \mathrm{L}$ に、温度 $300\ \mathrm{K}$ の熱浴の中で膨らみます。理想気体の $U$ は温度だけで決まる（第5回）ので $\Delta U = 0$、$\Delta S = nR\ln(V_2/V_1)$（第10回）で、

$$\Delta F = \Delta U - T\Delta S = -nRT\ln\frac{V_2}{V_1}$$

です。一方、準静的な等温膨張で、気体がする仕事は、第6回の式 $nRT\ln(V_2/V_1)$ です。

```python
n_mol = 1.0
T_bath = 300.0                          # 熱浴の温度 [K]
V1, V2 = 10e-3, 15e-3                   # 体積 [m^3]

dU = 0.0                                # 理想気体の等温変化では ΔU = 0
dS = n_mol * R * np.log(V2 / V1)        # 気体の ΔS [J/K]（第10回）
dF = dU - T_bath * dS                   # ΔF = ΔU - TΔS [J]
work_by_rev = n_mol * R * T_bath * np.log(V2 / V1)    # 可逆な等温膨張で、気体がする仕事 [J]（第6回）

print(f"ΔF = {dF:.1f} J、取り出せる最大の仕事 -ΔF = {-dF:.1f} J")
print(f"可逆な等温膨張で、気体が実際にする仕事 = {work_by_rev:.1f} J")

# 真空へ急に膨らむ（自由膨張）場合：外にする仕事は 0 だが、始めと終わりの状態は同じ
work_free = 0.0
dS_total_free = dS                      # Q = 0 なので、熱浴の ΔS は 0。全体の ΔS = 気体の ΔS
print(f"自由膨張：外にする仕事 {work_free:.1f} J、全体の ΔS = {dS_total_free:.2f} J/K（>0、不可逆）")
```

$\Delta F \approx -1010\ \mathrm{J}$ で、可逆な等温膨張でする仕事（約 $1010\ \mathrm{J}$）と、ぴったり一致します。上限に届いたわけです。同じ A から B への変化でも、真空に向けて急に膨らませると、外にする仕事は $0$ です。上限の $1010\ \mathrm{J}$ を、使わずに捨てたことになり、そのぶん全体のエントロピーが増えています（$\Delta S \approx 3.4\ \mathrm{J/K}$）。$\Delta F$ 自体は、状態の量の差なので、どちらの道でも同じです。

## $F$ と $G$ の小さな変化：$\mathrm{d}F$、$\mathrm{d}G$

第11回の $\mathrm{d}U = T\,\mathrm{d}S - p\,\mathrm{d}V$ から、$F$ と $G$ の全微分を出します。まず、$F = U - TS$ の小さな変化は、積の微分（$\mathrm{d}(TS) = T\,\mathrm{d}S + S\,\mathrm{d}T$）を使って、

$$\mathrm{d}F = \mathrm{d}U - T\,\mathrm{d}S - S\,\mathrm{d}T = (T\,\mathrm{d}S - p\,\mathrm{d}V) - T\,\mathrm{d}S - S\,\mathrm{d}T$$

なので

$$\boxed{\,\mathrm{d}F = -S\,\mathrm{d}T - p\,\mathrm{d}V\,}$$

です。$T\,\mathrm{d}S$ が打ち消されて、変数が $(T, V)$ になりました（$U$ の変数は $(S, V)$ でした）。$F$ を $(T, V)$ の関数と見て、第11回と同じように $\mathrm{d}T$ と $\mathrm{d}V$ の係数を比べると、

$$\left(\frac{\partial F}{\partial T}\right)_V = -S,\qquad \left(\frac{\partial F}{\partial V}\right)_T = -p$$

です。次に、$H = U + pV$ の小さな変化は $\mathrm{d}H = \mathrm{d}U + p\,\mathrm{d}V + V\,\mathrm{d}p = T\,\mathrm{d}S + V\,\mathrm{d}p$ です。$G = H - TS$ は、

$$\mathrm{d}G = \mathrm{d}H - T\,\mathrm{d}S - S\,\mathrm{d}T$$

で、同じように $T\,\mathrm{d}S$ が打ち消されて、

$$\boxed{\,\mathrm{d}G = -S\,\mathrm{d}T + V\,\mathrm{d}p\,}$$

です。変数は $(T, p)$ で、**圧力一定の実験で自然な変数**です。係数を比べて、

$$\boxed{\,\left(\frac{\partial G}{\partial T}\right)_p = -S,\qquad \left(\frac{\partial G}{\partial p}\right)_T = V\,}$$

です。これらの式は、可逆な変化で導きましたが、$F$、$G$、$S$、$V$、$p$ は状態の量なので、平衡の状態の間の関係として、いつでも成り立ちます（第11回で見たのと同じ理由です）。

**$\left(\partial G/\partial T\right)_p = -S$ の意味**は、「温度を上げると、$G$ は、$S$ に比例した傾きで減る」です。$S > 0$ なので、$G$ はいつも温度とともに減ります。しかも、エントロピーの大きな状態ほど、傾きが急です。同じ物質のエントロピーは、気体 $>$ 液体 $>$ 固体（例1、例2のように、融けるときも、蒸発するときも $\Delta S > 0$）なので、温度を上げるにつれ、固体から液体、液体から気体と、**$G$ が最も低い状態が入れ替わっていきます**。この見方は、第13回「水が氷や水蒸気になる（相転移）」で使います。例1と例2のグラフの $\Delta G$ の傾きは、$-\Delta S$ です。

また、$F$ の全微分の2階の偏微分の順番を入れ替えて等しいとおくと（第11回）、$\left(\dfrac{\partial S}{\partial V}\right)_T = \left(\dfrac{\partial p}{\partial T}\right)_V$ が出ます。第11回の「やってみよう」で、理想気体で $nR/V$ と一致した、マクスウェルの関係式の1つです。

理想気体で、これらを SymPy で確かめます。$S$ は第11回の $S(T, V) = nC_V\ln T + nR\ln V + S_0$ と、それを $(T, p)$ で書いた $S(T, p) = nC_p\ln T - nR\ln p + S_0'$、$U = nC_VT$、$H = nC_pT$ を使います。

```python
n_s, R_s, T_s, V_s, p_s = sp.symbols("n R T V p", positive=True)
Cv_s, S0 = sp.symbols("C_V S_0", positive=True)
Cp_s = Cv_s + R_s                                   # C_p = C_V + R（第5回）

S_TV = n_s * Cv_s * sp.log(T_s) + n_s * R_s * sp.log(V_s) + S0       # S(T, V)
F = n_s * Cv_s * T_s - T_s * S_TV                                    # F = U - TS
print("(∂F/∂T)_V + S =", sp.simplify(sp.diff(F, T_s) + S_TV))        # → 0：(∂F/∂T)_V = -S
print("(∂F/∂V)_T + p =", sp.simplify(sp.diff(F, V_s) + n_s * R_s * T_s / V_s))   # → 0：(∂F/∂V)_T = -p

S_Tp = n_s * Cp_s * sp.log(T_s) - n_s * R_s * sp.log(p_s) + S0       # S(T, p)
G = n_s * Cp_s * T_s - T_s * S_Tp                                    # G = H - TS
print("(∂G/∂T)_p + S =", sp.simplify(sp.diff(G, T_s) + S_Tp))        # → 0：(∂G/∂T)_p = -S
print("(∂G/∂p)_T - V =", sp.simplify(sp.diff(G, p_s) - n_s * R_s * T_s / p_s))   # → 0：(∂G/∂p)_T = V = nRT/p

# マクスウェルの関係式：(∂S/∂V)_T と (∂p/∂T)_V
print("(∂S/∂V)_T =", sp.diff(S_TV, V_s), "、(∂p/∂T)_V =", sp.diff(n_s * R_s * T_s / V_s, T_s))
```

どれも $0$ になり（最後の2つは、どちらも $nR/V$）、4つの式が、理想気体で確かめられました。

### やってみよう

$G(T, p)$ を $p$ について偏微分した結果が $V = nRT/p$ だったので、$G$ を、$p_1$ から $p_2$ まで積分すると、$\Delta G = nRT\ln(p_2/p_1)$（温度一定）になります。$1\ \mathrm{mol}$、$300\ \mathrm{K}$ の理想気体を、$1$ 気圧から $2$ 気圧に圧縮するときの $\Delta G$ を、SymPy の `sp.integrate` か、手計算で出してみましょう（圧縮は、気体の $G$ が上がる変化です。熱浴と仕事をする相手があれば、起きます）。

## 例3：ゴムを伸ばす、温める

輪ゴムを、急に伸ばして、唇に当てると、温かく感じます。伸ばしたまま、ドライヤーで温めると、力が強くなり、ゴムが縮もうとします（輪ゴムに重りをつるして温めると、縮んで、重りが上がります）。ふつうの固体（金属など）は、温めると伸びるのに、逆です。これも、自由エネルギーの綱引きで説明できます。

### 引っ張る仕事を入れる

ゴムを長さ $L$ にして、引く力 $f$ で、長さを $\mathrm{d}L$ だけ伸ばすと、系がされる仕事は $\delta W = f\,\mathrm{d}L$ です（気体の $-p\,\mathrm{d}V$ の代わりです。ゴムは体積がほとんど変わらないので、$p\,\mathrm{d}V$ は無視します）。$-p\,\mathrm{d}V$ を $f\,\mathrm{d}L$ に置き換えれば、上と同じ導き方で、

$$\mathrm{d}F = -S\,\mathrm{d}T + f\,\mathrm{d}L,\qquad f = \left(\frac{\partial F}{\partial L}\right)_T = \left(\frac{\partial U}{\partial L}\right)_T - T\left(\frac{\partial S}{\partial L}\right)_T$$

です。**力は、エネルギーの変化の項と、エントロピーの変化の項の和**です。

### ゴムの分子：絡まった長い鎖

ゴムは、長い鎖状の分子（高分子）が、絡まって網のようになったものです。鎖は、$N$ 個の短い部分（長さ $a$）が、自由な向きにつながったものとみなします。鎖の両端の間の距離を $L$ にすると、$L$ が大きい（鎖がまっすぐに近い）ほど、**その形になれる並べ方が、ずっと少なくなります**（まっすぐは、1通りに近く、丸まった形は、ほとんど無数にあります）。このことから、鎖の $S$ は、$L \ll Na$ のとき、

$$S(L) = S_0 - \frac{3k L^2}{2Na^2}$$

となります（$k$ はボルツマン定数。この式は、鎖の形の並べ方を数えて出すもので、高校の数学を超えるので、ここでは結果だけ使います）。$L$ が増えると $S$ が減る、つまり、**伸ばすと、エントロピーが下がる**ことが読めます。もう1つの近似として、鎖を伸ばしても、鎖の部分のつながり方（エネルギー）は、ほとんど変わらないので、$\left(\partial U/\partial L\right)_T \approx 0$ とします（理想的なゴムの近似で、実際のゴムでは、少しだけ $U$ も変わります）。すると、

$$f = -T\left(\frac{\partial S}{\partial L}\right)_T = \frac{3kT}{Na^2}\,L$$

です。**力は、$L$ に比例（フックの法則）で、ばね定数が、温度 $T$ に比例します。** ゴムを縮めようとする力は、エネルギーが下がるためではなく、**エントロピーを増やそうとする**ためです。温度が高いほど、$-TS$ の項が効くので、縮もうとする力が強くなります。

```python
# 1本の鎖の例（値は、考え方を見るための仮の値）
N_seg = 200                              # 鎖の部分の数
a_seg = 0.40e-9                          # 1 つの部分の長さ [m]（0.4 nm）
L_ext = 15e-9                            # 鎖の両端の距離 [m]（15 nm。L << N a = 80 nm を満たす）

def chain_force(T, L, N=N_seg, a=a_seg):
    return 3 * k * T * L / (N * a**2)    # f = 3kT L /(N a^2) [N]

for T in [280.0, 300.0, 320.0]:
    print(f"T = {T:.0f} K：f = {chain_force(T, L_ext) * 1e12:.2f} pN")

# 力と温度のグラフ（長さ L を固定）
T_arr = np.linspace(250.0, 350.0, 50)
fig, ax = plt.subplots(figsize=(5.5, 3.8))
for L in [5e-9, 10e-9, 15e-9]:
    ax.plot(T_arr, chain_force(T_arr, L) * 1e12, label=f"L = {L * 1e9:.0f} nm")
ax.set_xlabel("温度 T [K]")
ax.set_ylabel("引く力 f [pN]")
ax.set_title("長さを固定したゴムの鎖：温めると力が増える")
ax.legend()
plt.show()
```

$300\ \mathrm{K}$ で、約 $5.8\ \mathrm{pN}$（ピコニュートン、$10^{-12}\ \mathrm{N}$）です。$T$ が $10\ \%$ 上がると、$f$ も $10\ \%$ 上がります。**長さを固定して温めると、力が増える**（逆に、同じ力でつるして温めれば、縮んで重りが上がる）という、さきほどの実験が、これで説明できました。ふつうの固体で温めると伸びるのは、エネルギーの項（原子の間の力）が効くためで、ゴムでは、エントロピーの項が主役です。ただし、ゴムを少ししか（元の長さの $1$ 割ほど以下）伸ばしていないときは、ふつうの熱膨張が勝って、温めると伸びてしまいます。実験するときは、十分に伸ばした状態で行ってください。

### 急に伸ばすと温かくなる

伸ばすと $S$ が下がるので、**温度を一定のまま伸ばすと**、熱 $Q = T\Delta S < 0$、つまり、熱が、まわりに出ていきます（$\Delta U \approx 0$ なので、された仕事 $W = \Delta F = -T\Delta S$ が、そのまま熱になって出ます）。**急に伸ばして、熱が逃げる暇が無い**（断熱）なら、その熱の分、ゴムの温度が上がります（エントロピーは、ほぼ一定のまま、伸びで下がった分を、温度の上昇で補います）。唇に当てて温かいのは、これです。

大きさを見積もります。ゴム全体（網目）では、体積が変わらないと近似したとき、体積あたりの $\Delta F$ は、元の長さの $\lambda$ 倍に伸ばしたとき、$\dfrac{\mu}{2}\left(\lambda^2 + \dfrac{2}{\lambda} - 3\right)$ になります（理想的なゴムの理論の結果で、ここでは使うだけです。$\mu$ は、ゴムの硬さを表す量で、ふつうのゴムで $0.1$〜$1\ \mathrm{MPa}$ ほど）。

```python
# 輪ゴムの見積もり（値は仮の例。桁を見るもの）
mass = 2.0e-3                            # 輪ゴムの質量 [kg]（2 g）
density = 920.0                          # ゴムの密度 [kg/m^3]（天然ゴムは約 900〜1000）
mu = 0.4e6                               # ゴムの硬さ [Pa]（0.1〜1 MPa の中の仮の値）
c_rubber = 1.9e3                         # ゴムの比熱 [J/(kg K)]（約 2 kJ/(kg K) の桁）
lam = 3.0                                # 元の長さの 3 倍に伸ばす

V_rubber = mass / density                                  # ゴムの体積 [m^3]
dF_total = V_rubber * mu / 2 * (lam**2 + 2 / lam - 3)      # 伸ばすのにされた仕事 = ΔF（ΔU ≈ 0）[J]
dT_adiabatic = dF_total / (mass * c_rubber)                # 急に伸ばしたときの温度上昇 [K]
print(f"伸ばす仕事 ΔF ≈ {dF_total:.2f} J → 急に伸ばしたときの温度上昇 ≈ {dT_adiabatic:.2f} K")
```

約 $0.8\ \mathrm{K}$ の上昇です（仮の値による見積もりで、桁として、$1\ \mathrm{K}$ 前後です。実際の輪ゴムは、ゆっくり伸ばすと熱が逃げるので、もっと小さくなります）。人の唇は、$1\ \mathrm{K}$ 以下の温度差でも感じるので、急に伸ばして、すぐ唇に当てると、温かく感じます。逆に、伸ばしておいた輪ゴムを、急に戻すと、冷たく感じます。

気体も、同じ見方ができます。理想気体の $U$ は $V$ によらない（第5回）ので、$p = -\left(\partial F/\partial V\right)_T = T\left(\partial S/\partial V\right)_T = nRT/V$ で、**気体の圧力も、エントロピー（体積が広がるとエントロピーが増える）から来ています**。ゴムが縮む力と、気体が膨らむ力は、同じ種類の力です。

## 例4：化学反応（冷却パック）

化学反応でも、圧力一定の中では $\Delta G = \Delta H - T\Delta S$ で、向きを決めます。1つだけ、例を見ます。冷却パックには、硝酸アンモニウム $\mathrm{NH_4NO_3}$ が入っていて、水に溶かすと、冷たくなります（まわりから熱を吸っています）。

$$\mathrm{NH_4NO_3(固体)} \longrightarrow \mathrm{NH_4^+(水溶液)} + \mathrm{NO_3^-(水溶液)}$$

熱を吸う（$\Delta H > 0$）のに、溶けます。何が勝っているのでしょうか。標準的な値（$25\ ^\circ\mathrm{C}$、$1$ 気圧、溶けた成分の濃度が $1\ \mathrm{mol/kg}$ の基準の値。化学便覧などの熱力学の表の概数で、教材の中では、桁と符号を見るのに使います）は、$\Delta H \approx +28\ \mathrm{kJ/mol}$、$\Delta S \approx +109\ \mathrm{J/(mol\,K)}$ です（イオンごとの生成熱の表から出した値。うすい水溶液に溶かして熱量計で測った溶解熱は約 $+25.7\ \mathrm{kJ/mol}$ で、どちらでも結論は同じです）。

```python
dH_nh4no3 = 28.1e3                       # 溶解の ΔH [J/mol]（表の値の概数、25 ℃）
dS_nh4no3 = 108.7                        # 溶解の ΔS [J/(mol K)]（表の値の概数）
T_room = 298.15                          # 25 ℃ [K]

dG_nh4no3 = dH_nh4no3 - T_room * dS_nh4no3
print(f"ΔH = {dH_nh4no3 / 1e3:.1f} kJ/mol、TΔS = {T_room * dS_nh4no3 / 1e3:.1f} kJ/mol、ΔG = {dG_nh4no3 / 1e3:.1f} kJ/mol")
```

$\Delta H = +28\ \mathrm{kJ/mol}$ を、$T\Delta S = 32\ \mathrm{kJ/mol}$ が上回り、$\Delta G \approx -4\ \mathrm{kJ/mol}$ で、溶ける向きです。固体の結晶が、水の中で、バラバラのイオンになるので、$\Delta S$ が大きいのです。「エネルギーが上がるのに、溶ける」ことと、冷たくなることが、両方説明できます。熱を吸う分、水が冷えます。ただし、この $\Delta G$ は、濃度 $1\ \mathrm{mol/kg}$ の溶液になる変化についての値です。溶けるかどうかは濃度でも変わり（蒸発で、水蒸気の圧力によって向きが変わるのと同じ種類の話です）、$\Delta G$ が正の塩でも、もっとうすい濃度までは溶けます。

## 実例：電池と、生き物と、氷や水

この回で作った $G$ は、さまざまな場面で使われます。

- **電池**：圧力一定で、電池が取り出せる電気の仕事の上限は、反応の $-\Delta G$ です（体積が変わる仕事のほかの仕事の上限）。電池の電圧は、この $\Delta G$ から決まります
- **生き物**：体の中の化学反応は、体温と大気圧のもとで起きるので、$\Delta G < 0$ の向きにしか進みません。$\Delta G > 0$ の反応（体を作る反応）は、$\Delta G < 0$ の反応（食べ物の分解など）と組み合わせて、全体の $\Delta G$ を負にすることで進みます。第10回で見た、「生き物は、系のエントロピーを下げてよい」ことと、同じ話の別の見方です
- **氷が融ける、水が蒸発する**：例1、例2のとおり、$\Delta G = 0$ の温度で、状態が変わります。これが「相転移」で、第13回「水が氷や水蒸気になる（相転移）」の主題です

## 例題

### 問1

氷 $0.50\ \mathrm{kg}$ が、$+3\ ^\circ\mathrm{C}$（$276.15\ \mathrm{K}$）の部屋（熱浴）の中で、$1$ 気圧のもと、融けて水になります。融解熱は $334\ \mathrm{kJ/kg}$、融ける温度は $273.15\ \mathrm{K}$ で、$\Delta H$ と $\Delta S$ は、$0\ ^\circ\mathrm{C}$ の値で一定とみなします。（1）$\Delta H$ と $\Delta S$（氷 $0.50\ \mathrm{kg}$ あたり）、（2）$276.15\ \mathrm{K}$ での $\Delta G$（融ける向きか、凍る向きか）、（3）系と部屋を合わせた $\Delta S$ を $-\Delta H/T + \Delta S$ で計算して、$-\Delta G/T$ と一致することを確かめましょう。

詰まったら AI にこう聞いてみよう：

```text
答えは言わずに、ヒントを1つだけください。
ΔG = ΔH - TΔS を、融ける温度での ΔG = 0 の条件から、
ΔS を ΔH と T_m で書き直すところを確かめたいです。
```

```python
# ここに書いてみよう
```

### 問2

エタノールの沸点は、$1$ 気圧で $351.5\ \mathrm{K}$（$78.4\ ^\circ\mathrm{C}$）で、そのときの蒸発熱は約 $38.6\ \mathrm{kJ/mol}$ です（NIST などの物性表の概数）。$\Delta H$ と $\Delta S$ は一定とみなします。（1）$\Delta S$ を $\mathrm{J/(mol\,K)}$ で求めましょう。（2）エタノールが $1$ 気圧の蒸気になる変化の $\Delta G$ を、$25\ ^\circ\mathrm{C}$ と $100\ ^\circ\mathrm{C}$ で計算し、それぞれ、どちら向きか言いましょう。（3）$\Delta G$ が $0$ になる温度が、沸点になることを確かめましょう。

詰まったら AI にこう聞いてみよう：

```text
答えは言わずに、ヒントを1つだけください。
沸点では蒸発と凝縮がつりあっていて ΔG = 0 になるので、
そこから ΔS を決める考え方を確かめたいです。
```

```python
# ここに書いてみよう
```

### 問3

$n = 0.50\ \mathrm{mol}$ の理想気体が、$T = 400\ \mathrm{K}$ の熱浴の中で、$2.0\ \mathrm{L}$ から $5.0\ \mathrm{L}$ まで膨らみます。（1）$\Delta F$ を求め、これが、温度一定で取り出せる仕事の最大であることから、**最大で何 $\mathrm{J}$ の仕事を外にできるか**を答えましょう。（2）真空へ急に膨らむ（自由膨張）とき、外にする仕事は $0$ です。このときの、系と熱浴を合わせた $\Delta S$ を求めましょう。（3）（2）で捨ててしまった仕事は、いくらでしょうか。$T\Delta S_\text{全体}$ と比べましょう。

詰まったら AI にこう聞いてみよう：

```text
答えは言わずに、ヒントを1つだけください。
理想気体の等温変化で ΔU = 0 になる理由と、
ΔF = -TΔS の符号を、確かめたいです。
```

```python
# ここに書いてみよう
```

### 問4

ゴムの鎖（例3）で、$N = 200$、$a = 0.40\ \mathrm{nm}$、両端の距離 $L = 15\ \mathrm{nm}$ とします（$L \ll Na$ を満たします）。（1）$300\ \mathrm{K}$ と $330\ \mathrm{K}$ での引く力 $f$ を $\mathrm{pN}$ で求めましょう。（2）長さ $0$ から $L$ まで、温度一定で伸ばしたときの $\Delta S$（$S(L) = S_0 - 3kL^2/(2Na^2)$）と、まわりに出る熱 $-T\Delta S$ を $300\ \mathrm{K}$ で求めましょう。（3）伸ばすのに必要な仕事 $\int_0^L f\,\mathrm{d}L'$ が、（2）の熱と等しいことを確かめましょう（$\Delta U = 0$ なので、された仕事が、そのまま熱になります）。

詰まったら AI にこう聞いてみよう：

```text
答えは言わずに、ヒントを1つだけください。
f = 3kT L/(N a^2) を L について 0 から L まで積分するときの結果が、
どんな形になるかを確かめたいです。
```

```python
# ここに書いてみよう
```

## この回のポイント

- 孤立していない系は、系とまわりの $\Delta S$ の合計で考える。まわりが温度 $T$ の熱浴なら、まわりの $\Delta S = -Q/T$ なので、全体の $\Delta S \ge 0$ が系の量だけで書ける。**温度と体積が一定**（ほかの仕事が無い）なら $\Delta F \le 0$（$F = U - TS$）、**温度と圧力が一定**（体積が変わる仕事のほかの仕事が無い）なら $\Delta G \le 0$（$G = H - TS$、$H = U + pV$、一定の圧力のもとで受け取る熱が $\Delta H$）。向きだけが分かり、速さは分からない
- $\Delta G = \Delta H - T\Delta S$ は、エネルギーの項とエントロピーの項の綱引きで、温度によって勝つ方が変わる。$\Delta H > 0$ でも、$T\Delta S$ が上回れば起きる（氷が融ける、水が蒸発する、冷却パック）。$\Delta G = 0$ になる温度が、状態が変わる温度。「エネルギーが低い方へ進む」とだけ覚えない。ゴムの縮む力は、エントロピーから来る（力は温度に比例し、急に伸ばすと温かくなる）
- $F$ は、温度一定で系が外にできる仕事の上限（$-\Delta F$）で、ゆっくり変えたときだけ届く。$\mathrm{d}F = -S\,\mathrm{d}T - p\,\mathrm{d}V$、$\mathrm{d}G = -S\,\mathrm{d}T + V\,\mathrm{d}p$ で、$\left(\partial G/\partial T\right)_p = -S$。エントロピーが大きい状態ほど、$G$ が温度とともに急に下がる。これを使って、第13回「水が氷や水蒸気になる（相転移）」で相転移を考える

## 解答

### 問1の解答

```python
m_ice2 = 0.50
T_bath2 = 276.15                          # 3 ℃ [K]

dH2 = m_ice2 * L_fus                      # ΔH [J]
dS2 = dH2 / T_m                           # ΔS [J/K]（0 ℃ の値で一定）
dG2 = dH2 - T_bath2 * dS2                 # ΔG [J]
dS_total2 = dS2 - dH2 / T_bath2           # 系 + 熱浴の ΔS [J/K]
print(f"(1) ΔH = {dH2 / 1e3:.1f} kJ、ΔS = {dS2:.1f} J/K")
print(f"(2) ΔG = {dG2:.1f} J → {'融ける向き' if dG2 < 0 else '凍る向き'}")
print(f"(3) 全体の ΔS = {dS_total2:.3f} J/K、-ΔG/T = {-dG2 / T_bath2:.3f} J/K")
```

（1）$\Delta H = 0.50 \times 334 = 167\ \mathrm{kJ}$、$\Delta S = \Delta H/T_m \approx 611\ \mathrm{J/K}$。（2）$\Delta G = \Delta H(1 - T/T_m) \approx -1.8\times10^3\ \mathrm{J}$ で、負なので、融ける向きです。（3）全体の $\Delta S$ は約 $+6.6\ \mathrm{J/K}$ で、$-\Delta G/T$ と一致します。全体の $\Delta S > 0$ と、$\Delta G < 0$ は、同じことを言っています。

### 問2の解答

```python
dH_eth = 38.6e3                           # [J/mol]
T_b_eth = 351.5                           # [K]
dS_eth = dH_eth / T_b_eth                 # (1) 沸点で ΔG = 0 から
print(f"(1) ΔS = {dS_eth:.1f} J/(mol K)")

for T_C in [25.0, 100.0]:
    T = T_C + 273.15
    dG = dH_eth - T * dS_eth
    print(f"(2) {T_C:5.1f} ℃：ΔG = {dG / 1e3:6.2f} kJ/mol → {'蒸発する向き' if dG < 0 else '凝縮する向き（液体のまま）'}")

print(f"(3) ΔG = 0 になる温度 = {dH_eth / dS_eth:.1f} K（沸点と同じ。ΔS を沸点で決めたので、当然）")
```

（1）$\Delta S = 38.6\times10^3/351.5 \approx 110\ \mathrm{J/(mol\,K)}$。（2）$25\ ^\circ\mathrm{C}$ では $\Delta G \approx +5.9\ \mathrm{kJ/mol}$（$1$ 気圧の蒸気にする変化は、起きない側。液体のまま）、$100\ ^\circ\mathrm{C}$ では $\Delta G \approx -2.4\ \mathrm{kJ/mol}$（蒸発する側）。（3）$\Delta G = 0$ の温度は、$\Delta H/\Delta S = T_b$ です（$\Delta S$ を沸点での $\Delta G = 0$ から決めたので、一致して当然です）。**ただし**、$25\ ^\circ\mathrm{C}$ でも、エタノールの蒸気の圧力が低い（まわりに蒸気がほとんど無い）と、蒸発します。ここで言っているのは、$1$ 気圧の蒸気になる変化の $\Delta G$ です（第13回で扱います）。

### 問3の解答

```python
n3, T3 = 0.50, 400.0
V_a, V_b = 2.0e-3, 5.0e-3

dS3 = n3 * R * np.log(V_b / V_a)          # 気体の ΔS [J/K]
dF3 = -T3 * dS3                           # ΔF = ΔU - TΔS、ΔU = 0
print(f"(1) ΔF = {dF3:.0f} J → 最大で {-dF3:.0f} J の仕事")
print(f"(2) 自由膨張：Q = 0、全体の ΔS = {dS3:.3f} J/K")
print(f"(3) 捨てた仕事 = {-dF3:.0f} J、T ΔS全体 = {T3 * dS3:.0f} J（等しい）")
```

（1）$\Delta F = -nRT\ln(V_2/V_1) \approx -1.5\times10^3\ \mathrm{J}$ なので、最大で約 $1.5\ \mathrm{kJ}$ の仕事を外にできます（可逆な等温膨張のとき）。（2）自由膨張は、$Q = 0$ なので熱浴の $\Delta S = 0$ で、全体の $\Delta S = nR\ln(V_2/V_1) \approx +3.8\ \mathrm{J/K}$ です（正なので、起きてよい、不可逆な変化）。（3）捨てた仕事は、上限の約 $1.5\ \mathrm{kJ}$ で、$T\Delta S_\text{全体}$ と等しいです。**全体のエントロピーが増えた分に $T$ をかけた値が、使えたはずの仕事を、捨てた量**になります。

### 問4の解答

```python
T1, T2 = 300.0, 330.0
print(f"(1) f(300 K) = {chain_force(T1, L_ext) * 1e12:.2f} pN、f(330 K) = {chain_force(T2, L_ext) * 1e12:.2f} pN")

dS_chain = -3 * k * L_ext**2 / (2 * N_seg * a_seg**2)       # (2) 伸ばしたときの ΔS [J/K]
heat_out = -T1 * dS_chain                                    # まわりに出る熱 [J]
print(f"(2) ΔS = {dS_chain:.3e} J/K、まわりに出る熱 = {heat_out:.3e} J")

# (3) 仕事 ∫ f dL を数値で
L_grid = np.linspace(0.0, L_ext, 10001)
f_grid = chain_force(T1, L_grid)
work = np.sum(0.5 * (f_grid[1:] + f_grid[:-1]) * np.diff(L_grid))   # 台形則 [J]
print(f"(3) 仕事 ∫f dL = {work:.3e} J（(2) の熱 = {heat_out:.3e} J）")
```

（1）$300\ \mathrm{K}$ で約 $5.8\ \mathrm{pN}$、$330\ \mathrm{K}$ で約 $6.4\ \mathrm{pN}$（温度に比例して $10\ \%$ 増え、長さは同じ）。（2）$\Delta S \approx -1.5\times10^{-22}\ \mathrm{J/K}$（$k$ が約 $1.4\times10^{-23}\ \mathrm{J/K}$ で、$L^2/(Na^2)$ が約 $7$ なので）。まわりに出る熱は $-T\Delta S \approx 4.4\times10^{-20}\ \mathrm{J}$ です。（3）仕事は $\int_0^L \dfrac{3kT}{Na^2}L'\,\mathrm{d}L' = \dfrac{3kTL^2}{2Na^2}$ で、（2）の熱と、完全に一致します（$\Delta U = 0$ なので、された仕事が、そのまま熱として出ていくためです）。

次の回：第13回「水が氷や水蒸気になる（相転移）」
