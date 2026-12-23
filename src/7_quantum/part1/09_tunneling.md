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

# 教材7「量子力学」第1部 第9回　壁をすり抜ける（トンネル効果）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/7_quantum/part1/09_tunneling.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

**この回でできるようになること**

- 四角い壁に当たる電子について、つなぎ目の条件から連立方程式を立てて SymPy で解き、通り抜ける割合（透過率）とはね返る割合（反射率）を計算する
- 厚い壁では透過率が $e^{-2\kappa a}$ でとても急に小さくなること（近似の成り立つ範囲も）と、壁より高いエネルギーでもはね返りが起こり、ある条件ではまったくはね返らない（共鳴）ことを、数とグラフで確かめる
- 第8回の方法で波束を壁に当てて一部が通り抜ける様子を数値で見て、走査トンネル顕微鏡やアルファ崩壊などの実例の数の大きさを見積もる

**先に済ませておく回**：第4回「シュレーディンガー方程式」（例題3 の壁の中へのしみ込み $e^{-\kappa x}$）、第7回「波の固まりが動き、広がる」（波束）、第8回「シュレーディンガー方程式をコンピュータで解く」（クランク・ニコルソン法。この回でも同じ関数をもう一度書くので、読んでいなくても動かせます）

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
from scipy import constants as const
from scipy.integrate import trapezoid, quad, solve_ivp   # 数値積分と、微分方程式を解く関数
from scipy import sparse                                 # 0 の多い行列を扱う道具
from scipy.sparse.linalg import splu                     # その行列で連立一次方程式を速く解く道具

# 物理定数は scipy.constants の値（CODATA という国際的にまとめられた値）を使う
hbar = const.hbar    # ディラック定数 ħ [J·s]
e = const.e          # 電気素量 [C]（1 eV = e ジュール）
m_e = const.m_e      # 電子の質量 [kg]
m_p = const.m_p      # 陽子の質量 [kg]
nm, fs = 1e-9, 1e-15 # 1 nm [m]、1 fs（フェムト秒）[s]

# 第8回と同じく、長さは nm、エネルギーは eV、時間は fs で測る
C_e = hbar**2 / (2 * m_e) / e / nm**2   # ħ²/(2m_e) [eV·nm²]
hbar_eVfs = hbar / e / fs               # ħ [eV·fs]
print(f"ħ²/(2m_e) = {C_e:.6f} eV·nm²")
print(f"ħ = {hbar_eVfs:.6f} eV·fs")
```

## この回の問い：越えられないはずの坂を、電子は越える

ボールを坂に向かって転がすと、坂の高さまで上るだけの運動エネルギーがなければ、途中で止まって戻ってきます。坂の向こうが下りになっていても、越えられないものは越えられません。

電子ではどうでしょうか。第4回「シュレーディンガー方程式」の例題3 と第8回「シュレーディンガー方程式をコンピュータで解く」では、電子のエネルギー $E$ が位置エネルギー $V_0$ より低い所（古典の粒子なら入れない所）にも、波動関数が $e^{-\kappa x}$ の形でしみ込むことを見ました。しみ込む距離 $1/\kappa$ は、第4回の例題3 で約 0.04 nm、第8回の井戸で 0.15〜0.45 nm ほど（原子1個から数個ぶんか、それより短い距離）でした。では、壁の厚さがそれと同じくらい薄くて、その向こうがまた低くなっていたら？　しみ込んだ波は壁の向こう側に届き、そこから先は再びふつうの波として進んでいきます。つまり、電子はある確率で壁をすり抜けます。これを **トンネル効果** といいます（山にトンネルを掘ったように向こうへ抜ける、というたとえです。実際に穴が開くわけではありません）。

この回では、次の順に進みます。

- いちばん簡単な四角い壁で、通り抜ける割合を式で出す（連立方程式は SymPy に解かせる）
- 厚い壁での近似式と、壁より高いエネルギーで起こる意外なこと
- 第8回の数値計算で、波束が壁に当たる様子を見る
- 実例：走査トンネル顕微鏡、アルファ崩壊、フラッシュメモリー

## 四角い壁：つなぎ目の条件から通り抜ける割合を出す

位置エネルギーが、幅 $a$ の所だけ $V_0$ の高さになっている壁を考えます。

$$
V(x) = \begin{cases} 0 & (x < 0) \\ V_0 & (0 \le x < a) \\ 0 & (x \ge a) \end{cases}
$$

左からエネルギー $E$（$0 < E < V_0$）の電子がやってきます。第8回と同じく $C = \hbar^2/(2m)$ と書くと、時間を含まない式は $\varphi'' = -(E - V)\varphi/C$ です。3つの区間それぞれで、$V$ は一定なので、解は第4回で見た形になります。

- 壁の左（$x < 0$）：$\varphi = A\,e^{ikx} + B\,e^{-ikx}$、$k = \sqrt{E/C}$
- 壁の中（$0 \le x < a$）：$\varphi = C_1\,e^{\kappa x} + D\,e^{-\kappa x}$、$\kappa = \sqrt{(V_0 - E)/C}$
- 壁の右（$x \ge a$）：$\varphi = F\,e^{ikx}$

時間の因子 $e^{-iEt/\hbar}$ を掛けると、$e^{ikx}$ は右へ進む波、$e^{-ikx}$ は左へ進む波です（第7回の平面波）。左には「やってくる波 $A$」と「はね返った波 $B$」があり、右には「通り抜けた波 $F$」だけがあります（右から来る電子はないので、$e^{-ikx}$ は入れません）。壁の中は厚さが有限なので、第4回の例題3 では捨てた $e^{+\kappa x}$ も残しておきます。

### つなぎ目の条件

区間の境目 $x = 0$ と $x = a$ では、次の2つが成り立つ必要があります。

- $\varphi$ がつながっている（$\varphi$ がとぶと、そこで傾き $\varphi'$ が限りなく大きくなり、$\varphi''$ はさらに極端になって、右辺が有限の式 $\varphi'' = -(E - V)\varphi/C$ と合わなくなるため）
- 傾き $\varphi'$ もつながっている。式 $\varphi'' = -(E - V)\varphi/C$ の右辺は、$V$ が有限の高さでとぶだけなら有限なので、$\varphi''$ は有限で、それを境目のまわりのごく短い区間で足し合わせた $\varphi'$ の変化は 0 になる（第6回の限りなく高い壁では、この理由が使えなかったので、傾きがとんでもよかった）

境目が2つで条件が2つずつ、合わせて4つの式です。やってくる波の大きさを $A = 1$ と決めると、分からないのは $B, C_1, D, F$ の4つなので、ちょうど解けます。4つの連立一次方程式を手で解くのは大変なので、SymPy に解かせます。

```python
k, kap, a = sp.symbols("k kappa a", positive=True)   # 波数 k、減り方 κ、壁の厚さ a（どれも正）
x = sp.symbols("x", real=True)
B, C1, D, F = sp.symbols("B C1 D F")                # 分からない係数

phi_L = sp.exp(sp.I * k * x) + B * sp.exp(-sp.I * k * x)   # 壁の左（A = 1）
phi_in = C1 * sp.exp(kap * x) + D * sp.exp(-kap * x)        # 壁の中
phi_R = F * sp.exp(sp.I * k * x)                            # 壁の右

eqs = [sp.Eq(phi_L.subs(x, 0), phi_in.subs(x, 0)),                            # x = 0 で φ がつながる
       sp.Eq(sp.diff(phi_L, x).subs(x, 0), sp.diff(phi_in, x).subs(x, 0)),    # x = 0 で φ' がつながる
       sp.Eq(phi_in.subs(x, a), phi_R.subs(x, a)),                            # x = a で φ がつながる
       sp.Eq(sp.diff(phi_in, x).subs(x, a), sp.diff(phi_R, x).subs(x, a))]    # x = a で φ' がつながる
sol = sp.solve(eqs, [B, C1, D, F], dict=True)[0]
F_sol = sp.simplify(sol[F])
print("F =", F_sol)
```

$F$ は複素数で、少し込み入った形です。通り抜ける割合として意味があるのは、その大きさの2乗です。

### 透過率と反射率

壁の左右では $V = 0$ で同じなので、やってくる電子と通り抜けた電子の速さは同じです。そのため、「やってきた電子のうち何割が通り抜けたか」は、振幅の大きさの2乗の比になります（確率がどれだけ流れるかは「密度 × 速さ」で決まる、という結果だけ使います）。

$$
T = \frac{|F|^2}{|A|^2} = |F|^2 \quad(\text{透過率}), \qquad R = \frac{|B|^2}{|A|^2} = |B|^2 \quad(\text{反射率})
$$

電子はどこかへ消えたりしないので、$R + T = 1$ のはずです。これを確かめ、$T$ を見やすい形に直します。教科書によく載っている形

$$
T = \left[\,1 + \frac{V_0^2\,\sinh^2(\kappa a)}{4E(V_0 - E)}\,\right]^{-1}
$$

と同じになるかを確かめます。$\sinh y = (e^y - e^{-y})/2$ は **双曲線正弦**（ハイパボリック・サイン）という関数で、$y$ が大きいと $e^y/2$ にほぼ等しくなります。$k$ と $\kappa$ で書くと $V_0 = C(k^2 + \kappa^2)$、$E(V_0 - E) = C^2k^2\kappa^2$ なので、$V_0^2/(4E(V_0 - E)) = (k^2 + \kappa^2)^2/(4k^2\kappa^2)$ です。

```python
T_sym = sp.simplify(sp.expand_complex(F_sol * sp.conjugate(F_sol)))     # |F|²
R_sym = sp.simplify(sp.expand_complex(sol[B] * sp.conjugate(sol[B])))   # |B|²
print("R + T - 1 =", sp.simplify((R_sym + T_sym - 1).rewrite(sp.exp)))

T_textbook = 1 / (1 + (k**2 + kap**2)**2 * sp.sinh(kap * a)**2 / (4 * k**2 * kap**2))
print("1/T と教科書の形の 1/T の差 =", sp.simplify((1 / T_sym - 1 / T_textbook).rewrite(sp.exp)))
```

どちらも 0 になりました。SymPy で出した $|F|^2$ は、教科書の形と同じです。$R + T = 1$ も成り立っています。

単位も確かめておきます。$\kappa a$ は [1/nm]×[nm] で単位なし、$V_0^2/(E(V_0 - E))$ も [eV²]/[eV²] で単位なしなので、$T$ は単位のない数（割合）になっていて、つじつまが合っています。

### 数を入れる：壁を厚くすると

電子のエネルギー $E = 1$ eV、壁の高さ $V_0 = 2$ eV として、壁の厚さ $a$ を変えます。式を NumPy の関数にしておきます。後で $E > V_0$ の場合も使うので、その場合の式（後で出します）も入れておきます。

```python
def T_rect(E, V0, a, C=C_e):
    """四角い壁（高さ V0 [eV]、厚さ a [nm]）を、エネルギー E [eV] の粒子が通り抜ける割合。
    C = ħ²/(2m) [eV·nm²]（はじめは電子の値）。E < V0 と E > V0 で式を分ける"""
    E, a = np.broadcast_arrays(np.asarray(E, dtype=float), np.asarray(a, dtype=float))  # E と a のどちらが配列でもよいように
    T = np.empty(E.shape)
    lo, hi, eq = E < V0, E > V0, E == V0
    kappa = np.sqrt((V0 - E[lo]) / C)
    T[lo] = 1 / (1 + V0**2 * np.sinh(kappa * a[lo])**2 / (4 * E[lo] * (V0 - E[lo])))
    kp = np.sqrt((E[hi] - V0) / C)
    T[hi] = 1 / (1 + V0**2 * np.sin(kp * a[hi])**2 / (4 * E[hi] * (E[hi] - V0)))
    T[eq] = 1 / (1 + V0 * a[eq]**2 / (4 * C))   # E = V0 ちょうどのとき（両側の式の行き着く値）
    return T[()]                                 # 数1つを入れたときは、数1つを返す

E1, V01 = 1.0, 2.0                       # 電子のエネルギー [eV] と壁の高さ [eV]
kappa1 = np.sqrt((V01 - E1) / C_e)       # [1/nm]
print(f"κ = {kappa1:.4f} /nm、しみ込む距離 1/κ = {1 / kappa1:.4f} nm")
for a_try in [0.1, 0.2, 0.3, 0.5, 1.0, 2.0]:
    print(f"厚さ {a_try:3.1f} nm：κa = {kappa1 * a_try:5.2f}、T = {T_rect(E1, V01, a_try):.3e}")

a_list = np.linspace(0.01, 2.0, 300)
plt.semilogy(a_list, T_rect(E1, V01, a_list), lw=2)
plt.xlabel("壁の厚さ a [nm]")
plt.ylabel("透過率 T")
plt.title("1 eV の電子が、高さ 2 eV の壁を通り抜ける割合")
plt.grid(True, which="both", alpha=0.4)
plt.show()
```

厚さ 0.1 nm（原子1個ほど）の壁なら 8 割近くが通り抜け、0.5 nm で約 2.4 %、1 nm で約 0.014 %、2 nm では $5 \times 10^{-9}$（2 億個に1個）です。縦軸を対数にしたグラフでは、厚くなるところがほぼまっすぐな線になっていて、$T$ が厚さに対して指数関数的に減っていることが分かります。電子の世界では、0.1 nm の違いが大きな差になるのです。

### やってみよう

`E1` を 0.5 eV や 1.8 eV にして（`V01` は 2 eV のまま）、表とグラフを作り直してみましょう。壁の高さに近いエネルギーの電子ほど、厚い壁でも通り抜けやすいことを確かめてください。

## 厚い壁の近似：指数関数で急に減る

$\kappa a$ が大きい（壁が $1/\kappa$ より十分厚い）ときは、$\sinh(\kappa a) \approx e^{\kappa a}/2$ で、$T$ の式の分母の 1 も、もう一方の項に比べて無視できます。すると

$$
T \approx \frac{16E(V_0 - E)}{V_0^2}\,e^{-2\kappa a} = 16\,\frac{E}{V_0}\left(1 - \frac{E}{V_0}\right)e^{-2\kappa a}, \qquad \kappa = \frac{\sqrt{2m(V_0 - E)}}{\hbar}
$$

となります。前に付く $16(E/V_0)(1 - E/V_0)$ は 0 から 4 の間の数で、大事なのは後ろの $e^{-2\kappa a}$ です。壁の中で波動関数は $e^{-\kappa x}$ で減り、確率はその2乗の $e^{-2\kappa x}$ で減るので、厚さ $a$ を抜けたときに $e^{-2\kappa a}$ 倍になっている、と読めます。

この近似がどこまで使えるかを、正確な式と比べます。

```python
def T_thick(E, V0, a, C=C_e):
    """厚い壁の近似 T ≈ 16(E/V0)(1 - E/V0) e^(-2κa)。E < V0 で、κa が大きいときだけ使える"""
    kappa = np.sqrt((V0 - E) / C)
    return 16 * (E / V0) * (1 - E / V0) * np.exp(-2 * kappa * a)

print(" κa     正確な T       近似の T      近似 / 正確")
for ka in [0.5, 1.0, 1.5, 2.0, 3.0, 5.0]:
    a_try = ka / kappa1
    T_ex, T_ap = T_rect(E1, V01, a_try), T_thick(E1, V01, a_try)
    print(f"{ka:4.1f}   {T_ex:.4e}   {T_ap:.4e}   {T_ap / T_ex:.4f}")

ka_list = np.linspace(0.2, 5, 200)
for E_try, style in [(0.1, "-"), (0.5, "--"), (1.0, ":")]:
    kap_try = np.sqrt((V01 - E_try) / C_e)
    a_try = ka_list / kap_try
    plt.plot(ka_list, T_thick(E_try, V01, a_try) / T_rect(E_try, V01, a_try), style, lw=2, label=f"E = {E_try} eV")
plt.axhline(1, color="k", lw=0.8)
plt.xlabel(r"壁の厚さとしみ込む距離の比 $\kappa a$")
plt.ylabel("近似の T / 正確な T")
plt.title("厚い壁の近似と正確な式の比（高さ 2 eV）")
plt.ylim(0.5, 2)
plt.legend(loc="upper right")
plt.grid(True)
plt.show()
```

表（$E = 1$ eV）では、$\kappa a = 1$ で近似が 3 割近く大きすぎますが、$\kappa a = 2$ で約 4 %、$\kappa a = 3$ で 1 % 以下の違いになり、$\kappa a = 5$ ではほとんど同じです。グラフを見ると、$\kappa a$ が小さいところでは、近似が大きすぎるか小さすぎるかは $E$ によって違いますが、どの $E$ でも $\kappa a$ が 2 を超えると比は 1 の数 % 以内に収まり、3 を超えると 1 % ほど以内になります。つまり、この近似は **壁の厚さがしみ込む距離 $1/\kappa$ の2倍ほどより厚いとき（$T$ がもともと小さいとき）だけ** 使えます。$E$ が $V_0$ に近いと $\kappa$ が小さくなり、同じ厚さでも $\kappa a$ が小さくなるので、近似は悪くなります。$E \ge V_0$ ではまったく使えません。

この式から、トンネル効果の「急さ」が読み取れます。

- **厚さ**：厚さを 2 倍にすると $e^{-2\kappa a}$ は2乗になる。$T = 10^{-4}$ の壁を2倍の厚さにすると、ほぼ $10^{-8}$
- **質量**：$\kappa \propto \sqrt{m}$ なので、重い粒子ほど通りにくい。陽子は電子の約 1836 倍重いので、$\kappa$ は約 43 倍。電子が楽に抜ける壁でも、陽子はほとんど抜けない（例題1）
- **高さ**：$\kappa \propto \sqrt{V_0 - E}$ なので、エネルギーの足りない分が大きいほど通りにくい

ボールや人がトンネル効果で壁を抜けるのを見ないのも、これで分かります。質量が $10^{30}$ 倍近く違えば、$\kappa$ は $10^{15}$ 倍近くになり、$e^{-2\kappa a}$ はとんでもなく小さな数になるからです。

### 四角くない壁

実際の壁は四角いとは限りません。壁の高さ $V(x)$ がゆっくり変わり、しかも十分厚いときは、壁を薄い板に切り分けて、板1枚ごとに $e^{-2\kappa\,\Delta x}$ 倍になると考えて掛け合わせると、

$$
T \approx \exp\left(-2\int \kappa(x)\,dx\right), \qquad \kappa(x) = \frac{\sqrt{2m\,(V(x) - E)}}{\hbar}
$$

（積分は $V(x) > E$ の所だけ）が目安になります（前に付く数は省いた、桁を見積もるための式です。きちんとした導き方は **WKB 近似** と呼ばれ、ここでは結果だけ使います）。この式は、後のアルファ崩壊の実例で使います。

### やってみよう

`T_thick` と `T_rect` の比のグラフで、`V01` を 5 eV にし、`E_try` の値も 5 eV より小さい値（たとえば 0.2、1.0、2.5）に変えてみましょう。比が 1 の数 % 以内に収まる $\kappa a$ の目安は変わりますか。（`E_try` を $V_0 - E$ に置きかえても曲線が同じになることにも気づくでしょうか。式の $E(V_0 - E)$ を見ると理由が分かります。）

## エネルギーが壁より高くても、はね返る

古典の粒子なら、$E > V_0$ のときは必ず壁を越えます（壁の上で遅くなるだけです）。量子力学ではどうでしょうか。

$E > V_0$ では、壁の中の解も波 $e^{\pm ik'x}$（$k' = \sqrt{(E - V_0)/C}$）になります。これは、上の解で $\kappa$ を $ik'$ に置きかえたものなので（$e^{\kappa x} \to e^{ik'x}$）、SymPy で出した $F$ にそのまま $\kappa = ik'$ を入れれば使えます。教科書の形では $\sinh(\kappa a) \to i\sin(k'a)$、$V_0 - E \to -(E - V_0)$ となり、

$$
T = \left[\,1 + \frac{V_0^2\,\sin^2(k'a)}{4E(E - V_0)}\,\right]^{-1} \qquad (E > V_0)
$$

です（上の `T_rect` の後半がこの式です）。SymPy の $F$ に $\kappa = ik'$ を入れた値と比べてから、$E$ を 0 から 8 eV まで変えたグラフを描きます。壁は高さ 2 eV、厚さ 1 nm とします。

```python
F_num = sp.lambdify((k, kap, a), F_sol, "numpy")    # SymPy の式を NumPy の関数にする
V02, a2 = 2.0, 1.0                                  # 壁の高さ [eV] と厚さ [nm]
for E_try in [3.0, 5.0, 7.0]:
    k_try = np.sqrt(E_try / C_e)
    kp_try = np.sqrt((E_try - V02) / C_e)
    T_from_F = np.abs(F_num(k_try, 1j * kp_try, a2))**2
    print(f"E = {E_try} eV：SymPy の F から {T_from_F:.6f}、sin の式から {T_rect(E_try, V02, a2):.6f}")

E_list = np.linspace(0.01, 8, 1500)
T_list = T_rect(E_list, V02, a2)
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.plot(E_list, T_list, lw=2, label="透過率 T（量子力学）")
ax.plot(E_list, 1 - T_list, lw=1.5, label="反射率 R = 1 - T")
ax.plot(E_list, (E_list > V02).astype(float), "k:", lw=1.5, label="古典の粒子（越えるか、はね返るか）")
for n in range(1, 4):
    E_res = V02 + C_e * (n * np.pi / a2)**2       # k'a = nπ になるエネルギー
    ax.axvline(E_res, color="gray", lw=0.8, ls="--")
ax.axvline(V02, color="k", lw=1)
ax.set_xlabel("電子のエネルギー E [eV]")
ax.set_ylabel("割合")
ax.set_title("高さ 2 eV・厚さ 1 nm の壁（灰色の破線は k'a = nπ）")
ax.legend(loc="center right")
ax.grid(True)
plt.show()
print("T = 1 になるエネルギー（k'a = nπ）：", [f"{V02 + C_e * (n * np.pi / a2)**2:.3f} eV" for n in range(1, 4)])
```

SymPy の式と sin の式は一致しました。グラフから、次のことが分かります。

- $E < V_0 = 2$ eV でも $T$ は 0 ではない（厚さ 1 nm でも、2 eV の近くでは数 % 通り抜ける）
- $E > V_0$ でも $T$ は 1 にならず、2.0〜2.2 eV あたりでは半分以上が、2.85 eV あたりでも 3 割ほどがはね返る。古典の粒子なら必ず越えるエネルギーなのに、はね返りが起こる
- ところが、2.376 eV、3.504 eV、5.384 eV のところでは $T$ がちょうど 1 になり、はね返りがまったくなくなる

$T = 1$ になるのは、式の $\sin(k'a) = 0$、つまり $k'a = n\pi$ のときです。壁の中の波長 $\lambda' = 2\pi/k'$ で書くと $a = n\lambda'/2$、**壁の厚さが、壁の中の波長の半分のちょうど整数倍** のときです。このとき、壁の入口ではね返る波と出口ではね返る波が、ちょうど打ち消し合います。カメラのレンズやメガネに付ける反射防止の薄い膜で、膜の表と裏ではね返る光を打ち消し合わせるのと同じ、波の干渉です。これを **共鳴** による透過といいます。$E$ が大きくなるほど $T$ の谷は浅くなり、$T$ は 1 に近づいていきます（壁の高さが、電子のエネルギーに比べて小さく見えるようになるため）。

ここで、第6回「箱に閉じこめた粒子」を思い出しましょう。$k'a = n\pi$ は、幅 $a$ の箱にちょうど定常波が入る条件と同じです。共鳴のエネルギー $V_0 + C(n\pi/a)^2$ は、「幅 $a$ の箱のエネルギー $E_n$ を、$V_0$ だけ持ち上げたもの」になっています。

### やってみよう

`a2` を 0.5 nm や 2 nm にして、グラフを描き直しましょう。$T = 1$ になるエネルギーの間隔は、厚さを半分にすると何倍になりますか。（第6回の $E_n \propto 1/a^2$ を思い出しましょう。）

## 波束を壁に当てる

ここまでは、どこまでも続く平面波で考えてきました。しかし第7回「波の固まりが動き、広がる」で見たように、実際の電子は波束で表されます。第8回の「やってみよう」では、波束を壁に当てると一部が向こうへ抜けるのを見ました（あの設定では、抜けた分のほとんどは山より高いエネルギーの成分が越えたものでした）。今度はその割合をきちんと測り、平面波の計算 $T$ と比べます。

第8回のクランク・ニコルソン法をもう一度書きます。時間を含むシュレーディンガー方程式を、場所を間隔 $\Delta x$ の点に区切って行列 $H$ にし、

$$
\left(1 + \frac{i\Delta t}{2\hbar}H\right)\boldsymbol{\psi}(t + \Delta t) = \left(1 - \frac{i\Delta t}{2\hbar}H\right)\boldsymbol{\psi}(t)
$$

を1歩ずつ解いて時刻を進める方法でした（確率の合計が保たれます）。

波束は、はじめの幅 $\sigma_0 = 1.5$ nm、中心の波数 $k_0 = 10$ /nm（中心のエネルギー $Ck_0^2 \approx 3.81$ eV）、はじめの中心 $x_0 = -15$ nm とします。壁は高さ 5 eV、厚さ 0.3 nm で、$x = 0$ から置きます。波束のエネルギーは壁より低いので、古典の粒子なら全部はね返ります。

```python
def make_H(x, V, C=C_e):
    """等間隔の点 x [nm] の上の V [eV] について、ハミルトニアンの行列 H を疎行列で作る"""
    dx = x[1] - x[0]
    N = len(x)
    return sparse.diags([np.full(N - 1, -C / dx**2), 2 * C / dx**2 + V, np.full(N - 1, -C / dx**2)],
                        [-1, 0, 1], format="csc")

def crank_nicolson(psi_start, H, dt, n_steps, record_every=None):
    """クランク・ニコルソン法で n_steps 歩進める（第8回と同じ）。record_every 歩ごとの ψ も返す"""
    I = sparse.identity(H.shape[0], format="csc")
    A = splu((I + 1j * dt / (2 * hbar_eVfs) * H).tocsc())   # 左辺の行列を準備しておく
    Bm = (I - 1j * dt / (2 * hbar_eVfs) * H).tocsr()        # 右辺の行列
    psi = psi_start.copy()
    saved = [psi.copy()]
    for step in range(1, n_steps + 1):
        psi = A.solve(Bm @ psi)
        if record_every and step % record_every == 0:
            saved.append(psi.copy())
    return psi, saved

def gaussian_packet(x, x0, sigma0, k0):
    """はじめの中心 x0 [nm]、幅 sigma0 [nm]、中心の波数 k0 [1/nm] のガウス波束（規格化してある）"""
    return (2 * np.pi * sigma0**2)**(-0.25) * np.exp(-(x - x0)**2 / (4 * sigma0**2) + 1j * k0 * x)

V0_b, a_b = 5.0, 0.3                  # 壁の高さ [eV] と厚さ [nm]
x0_p, sigma0_p, k0_p = -15.0, 1.5, 10.0
dx_p, dt_p = 0.01, 0.01               # 点の間隔 [nm] と時間の刻み [fs]
x_p = np.arange(-40, 40 + dx_p / 2, dx_p)
V_p = np.where((x_p >= 0) & (x_p < a_b), V0_b, 0.0)
H_p = make_H(x_p, V_p)
psi_p0 = gaussian_packet(x_p, x0_p, sigma0_p, k0_p)

E0_p = C_e * k0_p**2
v_p = 2 * C_e * k0_p / hbar_eVfs      # 群速度 ħk0/m [nm/fs]
print(f"中心のエネルギー {E0_p:.3f} eV、群速度 {v_p:.3f} nm/fs")
_, frames = crank_nicolson(psi_p0, H_p, dt_p, n_steps=2500, record_every=50)   # 0〜25 fs、0.5 fs ごと
print(f"記録した場面の数 {len(frames)}")
```

```python
fig, ax = plt.subplots(figsize=(10, 4))
ax.axvspan(0, a_b, color="gray", alpha=0.6)
ax.text(1.0, 0.85, "壁（5 eV、0.3 nm）", color="dimgray")
line, = ax.plot([], [], lw=2, label=r"$|\psi|^2$")
line10, = ax.plot([], [], "--", lw=1.5, color="tab:red", label="壁の右側だけ 10 倍に拡大")
right = x_p >= a_b
ax.set_xlim(-30, 30)
ax.set_ylim(0, 0.95)          # 壁に当たっている間は、しまの山が 0.86 ほどまで高くなる
ax.set_xlabel("位置 x [nm]")
ax.set_ylabel(r"$|\psi|^2$ [1/nm]")
ax.legend(loc="upper right")
ax.grid(True)
title = ax.set_title("")

def update(i):
    rho = np.abs(frames[i])**2
    P_right = trapezoid(np.where(right, rho, 0.0), x_p)
    line.set_data(x_p, rho)
    line10.set_data(x_p[right], 10 * rho[right])
    title.set_text(f"t = {i * 0.5:4.1f} fs　壁の右側にある確率 {P_right:.3f}")
    return line, line10, title

anim = animation.FuncAnimation(fig, update, frames=len(frames), interval=100)
plt.close(fig)               # 静止画が重ねて出ないように閉じる
HTML(anim.to_jshtml())
```

再生すると、波束は右へ進んで壁に当たり、壁の手前でやってくる波とはね返る波が重なって細かいしまができます（しまの山は、壁に当たる前の波束の山の3倍以上の高さになります）。その後、大部分ははね返って左へ戻り、小さな波束が壁の右側に現れて、右へ進んでいきます（とても低いので、赤い破線で 10 倍に拡大して見せています）。最後に残る右側の確率と、平面波の $T$ を比べます。

```python
rho_end = np.abs(frames[-1])**2
P_right = trapezoid(np.where(x_p >= a_b, rho_end, 0.0), x_p)
P_left = trapezoid(np.where(x_p < 0, rho_end, 0.0), x_p)
print(f"25 fs 後：壁の右 {P_right:.4f}、壁の左 {P_left:.4f}、合計 {trapezoid(rho_end, x_p):.6f}")
print(f"平面波の T（中心のエネルギー {E0_p:.2f} eV だけ）：{T_rect(E0_p, V0_b, a_b):.4f}")

# 波束には波数 k が少しずつ違う成分が含まれる。その分布（幅 1/(2σ0) のガウス関数）で T を平均する
sigma_k = 1 / (2 * sigma0_p)                                  # [1/nm]
weight = lambda kk: np.exp(-(kk - k0_p)**2 / (2 * sigma_k**2)) / np.sqrt(2 * np.pi * sigma_k**2)
T_avg, _ = quad(lambda kk: weight(kk) * T_rect(C_e * kk**2, V0_b, a_b), k0_p - 8 * sigma_k, k0_p + 8 * sigma_k)
print(f"波束の波数の分布で平均した T：{T_avg:.4f}")
print(f"エネルギーの広がりの目安 2Ck0σk = {2 * C_e * k0_p * sigma_k:.2f} eV")
```

波束の約 10 % が壁を通り抜けました。中心のエネルギーだけで計算した平面波の $T$（約 0.098）より少し大きく、波束に含まれる波数の分布で $T$ を平均した値（約 0.101）とよく合います。波束には 3.81 eV を中心に ±0.25 eV ほどのエネルギーの成分が含まれていて、エネルギーの高い成分ほど通り抜けやすいので、平均すると少し大きくなるのです。

### 刻みを変えると

数値の答えを信じる前に、刻みを変えて確かめます。

```python
def P_transmitted(dx, dt, T_end=25.0):
    """点の間隔 dx [nm]、時間の刻み dt [fs] で計算したときの、T_end 後に壁の右にある確率"""
    x = np.arange(-40, 40 + dx / 2, dx)
    V = np.where((x >= 0) & (x < a_b), V0_b, 0.0)
    psi_end, _ = crank_nicolson(gaussian_packet(x, x0_p, sigma0_p, k0_p), make_H(x, V), dt, int(round(T_end / dt)))
    return trapezoid(np.where(x >= a_b, np.abs(psi_end)**2, 0.0), x)

print("  Δx [nm]   Δt [fs]   壁の右の確率")
for dx_try, dt_try in [(0.01, 0.02), (0.01, 0.01), (0.01, 0.005), (0.02, 0.01), (0.005, 0.01)]:
    print(f"   {dx_try:.3f}     {dt_try:.3f}     {P_transmitted(dx_try, dt_try):.5f}")
print(f"波数の分布で平均した T：{T_avg:.5f}")
```

時間の刻み $\Delta t$ を変えても、通り抜けた確率は小数第5位まで変わりません。第8回で見たように、クランク・ニコルソン法では、各エネルギーの成分の大きさが正確に保たれ（ずれるのは位相だけ）、通り抜ける割合はエネルギーだけで決まるからです。一方、点の間隔 $\Delta x$ を変えると $H$ そのものが変わるので、答えも少し変わります。$\Delta x$ を小さくするほど（0.02 → 0.01 → 0.005 nm）、平均した $T$（0.1007）に近づいていきます。

### 1個の電子が分かれるのではない

アニメーションでは波束が2つに分かれましたが、電子が 9 対 1 に割れたわけではありません。どこにいるかを測れば、電子は丸ごと1個、左か右のどちらかに見つかります。右に見つかる確率が約 10 % だ、ということです（第5回「波動関数と確率（数学：確率の平均とばらつき）」）。同じように用意した電子をたくさん送ると、そのうち約 1 割が壁の向こうで見つかります。

### 通り抜けにかかる時間は？

「壁を通り抜けるのに何秒かかるか」は、すっきりした答えのない問題で、時間をどう定義するかについて、今も議論があります。定義によっては、壁を厚くしても時間がほとんど伸びないという計算結果があり、「トンネルは光より速い」と言われたこともありますが、これで信号や情報を光より速く送れるわけではない、というのが広く受け入れられた見方です。そもそも、この回で使っているシュレーディンガー方程式は相対論を含まないので、光の速さとの比べは、この式の扱える範囲の外の話です。この教材では深入りしません。

### やってみよう

`V0_b` を 3.5 eV（波束のエネルギーより低い）にして、アニメーションと右側の確率のセルを動かし直しましょう。古典の粒子なら全部越えるはずなのに、何割かがはね返ります。逆に `a_b` を 0.6 nm にすると、通り抜ける割合は何分の一になりますか。

## 実例

### 走査トンネル顕微鏡（STM）：原子1個ずつを見る

**走査トンネル顕微鏡**（STM）は、先のとがった金属の針を、調べたい表面に 1 nm 以下まで近づけ、針と表面の間に小さな電圧をかけて、すき間（真空）をトンネル効果で流れる電流を測る道具です。1980 年代のはじめにスイスの IBM チューリッヒ研究所のゲルト・ビーニッヒとハインリッヒ・ローラーが作り、2人は 1986 年のノーベル物理学賞を受けました（電子顕微鏡を作ったエルンスト・ルスカとの共同受賞）。

すき間の真空が壁で、壁の高さは、金属から電子を取り出すのに要るエネルギー（**仕事関数**、第2回の光電効果に出てきた量）くらいで、ふつうの金属で 4〜5 eV ほどです。すき間の幅を $d$ とすると、電流はおよそ $e^{-2\kappa d}$ に比例します（厚い壁の近似。前に付く数はここでは考えません）。仕事関数 4.5 eV を目安にして、すき間が変わると電流が何倍になるかを計算します。

```python
W = 4.5                                 # 壁の高さの目安 [eV]（金属の仕事関数くらい）
kappa_stm = np.sqrt(W / C_e)            # [1/nm]
print(f"κ = {kappa_stm:.2f} /nm（しみ込む距離 1/κ = {1 / kappa_stm * 1000:.0f} pm）")
for dd in [0.01, 0.05, 0.1, 0.2]:
    print(f"すき間が {dd:.2f} nm 広がると、電流は {np.exp(-2 * kappa_stm * dd):.3g} 倍（1/{np.exp(2 * kappa_stm * dd):.3g}）")

dd_list = np.linspace(0, 0.3, 100)
plt.semilogy(dd_list, np.exp(-2 * kappa_stm * dd_list), lw=2)
plt.xlabel("すき間の広がり [nm]")
plt.ylabel("電流（はじめを 1 とした比）")
plt.title("STM の電流は、すき間にとても敏感（壁の高さ 4.5 eV の目安）")
plt.grid(True, which="both", alpha=0.4)
plt.show()
```

すき間が 0.1 nm（原子の大きさのおよそ半分）広がるだけで、電流は約 1/9 になります。0.01 nm の違いでも電流は 2 割ほど変わります。そこで、針で表面をなぞりながら、電流が一定になるように針の高さを調整し、その高さを記録していくと、表面の原子1個ずつの凸凹が地図のように描けます。電流が距離にこれほど敏感なのは、トンネル効果が厚さに対して指数関数的だからです。

### アルファ崩壊：ガモフの考え

ウランやラジウムなどの重い原子核は、ヘリウムの原子核（**アルファ粒子**、陽子2個と中性子2個）を放り出して、別の原子核に変わります。これを **アルファ崩壊** といいます。不思議なのは、半減期（半分の原子核が崩壊するまでの時間）の幅の広さです。ポロニウム212 は 0.3 マイクロ秒ほどなのに、ウラン238 は約 45 億年で、$10^{23}$ 倍以上も違います。ところが、出てくるアルファ粒子のエネルギーは 4〜9 MeV と、2倍ほどしか違いません。エネルギーが高いほど半減期が短いという関係は、1911 年にガイガーとヌッタルが実験から見つけていましたが、理由は分かっていませんでした。

1928 年、ジョージ・ガモフと、それとは別にロナルド・ガーニーとエドワード・コンドンが、これをトンネル効果で説明しました。アルファ粒子は、原子核の中では強い力で引き止められていますが、原子核の外へ出ると、残りの原子核（陽子 $Z$ 個）から電気の反発 $V(r) = 2Ze^2/(4\pi\varepsilon_0 r)$ を受けます。原子核の縁（半径 $R$、およそ 10 fm $= 10^{-14}$ m）でのこの反発の位置エネルギーは 26〜28 MeV ほどあり、アルファ粒子のエネルギー（4〜9 MeV）よりずっと高い壁になっています。古典の粒子なら出られませんが、トンネル効果でわずかに抜けられるのです。

上の「四角くない壁」の式 $T \approx \exp(-2\int\kappa\,dr)$ で $T$ を計算し、アルファ粒子が核の中を行き来して壁に当たる回数（1秒あたり $f \approx v/(2R)$ 回、$v$ はアルファ粒子の速さ）を掛けると、1秒あたりに抜け出る確率 $fT$、半減期 $\ln 2/(fT)$ の目安が出ます。核の半径は $R = 1.2\,(A_d^{1/3} + 4^{1/3})$ fm（$A_d$ は残る原子核の質量数）という大まかな値を使います。とても大ざっぱなモデルです。

```python
# アルファ崩壊の目安の計算（長さは fm、エネルギーは MeV）
hbarc = const.hbar * const.c / const.e / 1e6 / 1e-15                         # ħc [MeV·fm]
mc2_alpha = const.physical_constants["alpha particle mass energy equivalent in MeV"][0]   # アルファ粒子の mc² [MeV]
alpha_fs = const.alpha                                                       # 微細構造定数 e²/(4πε0ħc)
year = 365.25 * 24 * 3600                                                    # 1 年 [s]

# 崩壊する原子核、残る原子核の陽子の数 Z、質量数 A、アルファ粒子の運動エネルギー [MeV]、半減期 [s]
# （核データの表の値を丸めた目安）
nuclei = [("Th-232", 88, 228, 4.01, 1.40e10 * year), ("U-238", 90, 234, 4.20, 4.47e9 * year),
          ("Ra-226", 86, 222, 4.78, 1600 * year), ("Po-210", 82, 206, 5.30, 138 * 86400),
          ("Rn-222", 84, 218, 5.49, 3.82 * 86400), ("Po-214", 82, 210, 7.69, 164e-6),
          ("Po-212", 82, 208, 8.78, 0.30e-6)]

E_a, t_real, t_model = [], [], []
print(" 原子核   E [MeV]   壁の高さ V(R) [MeV]   T            半減期：モデル / 実際")
for name, Z, A_d, E, t_half in nuclei:
    R = 1.2 * (A_d**(1 / 3) + 4**(1 / 3))                    # 核の縁 [fm]
    V = lambda r: 2 * Z * alpha_fs * hbarc / r               # 電気の反発の位置エネルギー [MeV]
    b = 2 * Z * alpha_fs * hbarc / E                         # V(b) = E になる所（壁の出口）[fm]
    kappa_r = lambda r: np.sqrt(2 * mc2_alpha * max(V(r) - E, 0.0)) / hbarc   # [1/fm]
    integral, _ = quad(kappa_r, R, b)
    T_alpha = np.exp(-2 * integral)
    v_over_c = np.sqrt(2 * E / mc2_alpha)
    f = v_over_c * const.c / (2 * R * 1e-15)                 # 1秒あたり壁に当たる回数 [1/s]
    t_mod = np.log(2) / (f * T_alpha)
    E_a.append(E); t_real.append(t_half); t_model.append(t_mod)
    print(f"{name:7s}  {E:5.2f}      {V(R):5.1f}             {T_alpha:.1e}    {t_mod / t_half:6.2f}")

plt.semilogy(E_a, t_real, "o", ms=8, label="実際の半減期（目安）")
plt.semilogy(E_a, t_model, "s--", ms=6, label="トンネル効果のモデル")
for name, E, t in zip([n[0] for n in nuclei], E_a, t_real):
    plt.annotate(name, (E, t), textcoords="offset points", xytext=(6, 4), fontsize=9)
plt.xlabel("アルファ粒子の運動エネルギー [MeV]")
plt.ylabel("半減期 [s]")
plt.title("エネルギーが2倍で、半減期は $10^{24}$ 倍ほど変わる")
plt.legend(loc="upper right")
plt.grid(True, which="both", alpha=0.4)
plt.show()
```

壁の高さ $V(R)$ は 26〜28 MeV ほどで、アルファ粒子のエネルギーの 3〜7 倍あります。それでも抜けられる確率 $T$ は、ウラン238 で $10^{-39}$ ほど、ポロニウム212 で $10^{-15}$ ほどです。アルファ粒子は1秒に $10^{21}$ 回ほど壁に当たるので、ウラン238 でも、およそ $10^{18}$ 秒（数百億年）に1回くらい抜け出せる、という計算になります。

こんな大ざっぱなモデルなのに、半減期が $10^{24}$ 倍も違う原子核のすべてについて、ほぼ 10 倍以内の違いで実際の値と合っています。エネルギーが2倍になると、壁の出口 $b$ が近づいて壁が薄く低くなり、$\int\kappa\,dr$ が半分以下になります。それが指数の肩に乗るので、半減期が何十桁も変わるのです。トンネル効果の「急さ」が、そのまま見えています。（核の半径の決め方や、アルファ粒子が核の中でできる確率などで、10 倍ほどのずれは簡単に動きます。ここで合わせられるのは桁までです。）

### フラッシュメモリーと、薄すぎる絶縁膜

スマホや USB メモリー、SSD に使われているフラッシュメモリーは、絶縁膜（電気を通さない薄い膜）で囲まれた小さな場所に電子をためるかどうかで、0 と 1 を覚えます。多くの方式では、書きこむときや消すときに強い電圧をかけ、壁（絶縁膜）を斜めに傾けて実質的に薄くし、電子をトンネル効果で通り抜けさせます（**ファウラー・ノルドハイムのトンネル** と呼ばれます）。電圧をかけていないときは、10 nm 近い厚さの膜では通り抜けはほとんど起きないので、電源を切っても何年も覚えていられます。$e^{-2\kappa a}$ が厚さでとても急に変わることを、両方の向きにうまく使っているわけです。

逆に、トンネル効果がじゃまになる場面もあります。コンピュータの中のトランジスタは小さくするほど速く省電力になりますが、電気を止めるための絶縁膜が 1〜2 nm ほどまで薄くなると、電子がトンネル効果で漏れて、電気がむだに流れるようになりました。そこで 2000 年代に、同じはたらきを厚めの膜で得られる別の絶縁材料に切りかえる工夫が広まりました（例題2で、厚さによる漏れの違いを見積もります）。

壁を2枚並べると、その間が井戸になり、井戸の中のエネルギーに合う電子だけがよく通り抜けるようになります。この「共鳴トンネル」は、例題4で数値で見ます。固体の中の電子が原子の並びの中を動いていけるのも、隣の原子へのトンネル効果のおかげで、第2部 第24回「固体の中の電子（バンドと半導体）」につながります。

## 例題

### 例題1

本文の壁（高さ 2 eV、厚さ 0.5 nm）に、エネルギー 1 eV の電子ではなく陽子が当たったとします。透過率は電子のときの何分の一ですか。`T_rect` の `C` に陽子の値 $\hbar^2/(2m_p)$ を入れて計算し、厚い壁の近似 `T_thick` とも比べましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。ħ²/(2m) を eV·nm² の単位で計算するとき、電子の値から陽子の値へは、何を掛ければよいですか。」

### 例題2

トランジスタの絶縁膜を、高さ（電子のエネルギーとの差）$V_0 - E = 3$ eV の壁として、膜の中の電子の質量を $0.5\,m_e$ とします（どちらも大まかな目安です）。厚い壁の近似で、膜の厚さを 3 nm から 1.5 nm に薄くすると、漏れる電子の割合（透過率）は何倍になりますか。2 nm から 1 nm ではどうですか。前に付く $16(E/V_0)(1 - E/V_0)$ は厚さによらないので、比を取ると消えることを使いましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。e^(-2κa) で、厚さが a1 のときと a2 のときの比はどう書けますか。質量が 0.5 倍になると κ は何倍になりますか。」

### 例題3

高さ 2 eV、厚さ 1 nm の壁で、$E > V_0$ の透過率が極大になるエネルギーを、2〜8 eV の範囲で数値で探しましょう（細かく区切った `E_list` で `T_rect` を計算し、両隣より大きい所を探すなど）。見つけたエネルギーと $T$ の値を、本文の $V_0 + C(n\pi/a)^2$ と比べてください。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。NumPy の配列で、両隣の値より大きい点（極大）の番号を見つけるには、どう書けばよいですか。」

### 例題4

どんな形の壁でも透過率を計算できる関数を作りましょう。考え方：壁の右側では $\varphi = e^{ikx}$（通り抜けた波だけ、$F = 1$）なので、壁の右の端 $x_R$ で $\varphi = e^{ikx_R}$、$\varphi' = ike^{ikx_R}$ から出発して、`solve_ivp` で式 $\varphi'' = -(E - V)\varphi/C$ を左へ（$x$ が減る向きに）解きます。壁の左の端 $x_L$ では $\varphi = Ae^{ikx} + Be^{-ikx}$ なので、$A = (\varphi + \varphi'/(ik))\,e^{-ikx_L}/2$ と分けられ、$T = |F|^2/|A|^2 = 1/|A|^2$ です。

(1) 本文の四角い壁（2 eV、0.5 nm、$E$ = 1 eV と 3 eV）で `T_rect` と同じ値になることを確かめ、(2) 高さ 1 eV・厚さ 0.3 nm の壁を、1 nm のすき間をあけて2枚並べた形で、$E$ を 0.01〜0.99 eV に変えた $T$ のグラフを描きましょう。壁1枚のときと比べて、何が起きますか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。solve_ivp で、x の大きいほうから小さいほうへ解くには、積分の範囲をどう指定すればよいですか。複素数の初期値は使えますか。」

## この回のポイント

- 四角い壁では、3つの区間の解を、境目で $\varphi$ と $\varphi'$ がつながるようにつなぐと、透過率 $T = [1 + V_0^2\sinh^2(\kappa a)/(4E(V_0 - E))]^{-1}$ が出る。$E < V_0$ でも $T > 0$（トンネル効果）で、$R + T = 1$
- 壁が厚い（$\kappa a \gtrsim 2$）ときは $T \approx 16(E/V_0)(1 - E/V_0)e^{-2\kappa a}$。厚さ・質量・足りないエネルギーに対して指数関数的に急に減るので、STM は距離にとても敏感で、アルファ崩壊の半減期は何十桁も違う
- $E > V_0$ でもはね返りが起こり、壁の厚さが壁の中の波長の半分の整数倍のとき（共鳴）だけ $T = 1$。波束で計算すると、通り抜ける確率は平面波の $T$ を波束の波数の分布で平均したものに合う

## 解答

### 例題1の解答

```python
C_p = hbar**2 / (2 * m_p) / e / nm**2      # ħ²/(2m_p) [eV·nm²]
T_e = T_rect(1.0, 2.0, 0.5)
T_p = T_rect(1.0, 2.0, 0.5, C=C_p)
kappa_p = np.sqrt((2.0 - 1.0) / C_p)
print(f"陽子の ħ²/(2m) = {C_p:.3e} eV·nm²、κ = {kappa_p:.1f} /nm（電子の {np.sqrt(m_p / m_e):.1f} 倍）、κa = {kappa_p * 0.5:.1f}")
print(f"電子 T = {T_e:.3e}、陽子 T = {T_p:.3e}（近似 {T_thick(1.0, 2.0, 0.5, C=C_p):.3e}）、比 {T_p / T_e:.1e}")
```

陽子では $\kappa$ が電子の $\sqrt{1836} \approx 43$ 倍の約 220 /nm になり、$\kappa a \approx 110$ です。透過率は $10^{-95}$ ほど、電子のとき（約 0.024）の $10^{-93}$ 倍ほどしかありません。$\kappa a$ がとても大きいので、厚い壁の近似は正確な式と区別がつきません。同じ壁でも、質量が違うだけでトンネル効果はまったく起きなくなります。

### 例題2の解答

```python
m_ratio = 0.5                                # 膜の中の電子の質量 / m_e（目安）
kappa_ox = np.sqrt(3.0 / (C_e / m_ratio))    # [1/nm]
print(f"κ = {kappa_ox:.2f} /nm")
for a_thick, a_thin in [(3.0, 1.5), (2.0, 1.0)]:
    ratio = np.exp(-2 * kappa_ox * a_thin) / np.exp(-2 * kappa_ox * a_thick)
    print(f"{a_thick} nm → {a_thin} nm：漏れる割合は {ratio:.2e} 倍")
```

$\kappa \approx 6.3$ /nm で、厚い壁の近似の比は $e^{2\kappa(a_1 - a_2)}$ です。3 nm から 1.5 nm では約 $1.5 \times 10^8$ 倍、2 nm から 1 nm では約 $2.8 \times 10^5$ 倍になります。わずか 1 nm 薄くするだけで、漏れが何十万倍にもなるので、絶縁膜を薄くし続けることができなくなったのです（1 nm の膜では $\kappa a \approx 6$ なので、近似はまだ使えます）。

### 例題3の解答

```python
E_fine = np.linspace(2.001, 8, 60000)
T_fine = T_rect(E_fine, 2.0, 1.0)
peaks = np.where((T_fine[1:-1] > T_fine[:-2]) & (T_fine[1:-1] > T_fine[2:]))[0] + 1   # 両隣より大きい点
for n, i in enumerate(peaks, start=1):
    E_formula = 2.0 + C_e * (n * np.pi / 1.0)**2
    print(f"n = {n}：数値 E = {E_fine[i]:.4f} eV（T = {T_fine[i]:.6f}）、式 V0 + C(nπ/a)² = {E_formula:.4f} eV")
```

極大は 2.376、3.504、5.384 eV の3つで、どれも $T$ はほぼ 1 です。式 $V_0 + C(n\pi/a)^2$ の値と、区切りの細かさの範囲で一致します。次の $n = 4$ は $2 + 0.0381 \times (4\pi)^2 \approx 8.02$ eV で、範囲の外です。

### 例題4の解答

```python
def T_any(E, V_func, x_L, x_R, C=C_e):
    """位置エネルギー V_func(x) [eV] の壁（x_L〜x_R の外では V = 0）を、
    エネルギー E [eV] の粒子が通り抜ける割合。右から左へ式を解いて求める"""
    kk = np.sqrt(E / C)
    rhs = lambda xx, y: [y[1], -(E - V_func(xx)) / C * y[0]]
    y_start = np.array([np.exp(1j * kk * x_R), 1j * kk * np.exp(1j * kk * x_R)])   # 右端：φ = e^{ikx}
    sol = solve_ivp(rhs, (x_R, x_L), y_start, rtol=1e-9, atol=1e-12, max_step=0.01)
    phi, dphi = sol.y[0, -1], sol.y[1, -1]
    A = (phi + dphi / (1j * kk)) * np.exp(-1j * kk * x_L) / 2
    return 1 / np.abs(A)**2

# (1) 四角い壁で確かめる
V_rect = lambda xx: 2.0 if 0 <= xx < 0.5 else 0.0
for E_try in [1.0, 3.0]:
    print(f"E = {E_try} eV：T_any = {T_any(E_try, V_rect, -0.2, 0.7):.6f}、T_rect = {T_rect(E_try, 2.0, 0.5):.6f}")

# (2) 壁を2枚並べる（高さ 1 eV、厚さ 0.3 nm、すき間 1 nm）
b, gap, Vb = 0.3, 1.0, 1.0
V_double = lambda xx: Vb if (0 <= xx < b) or (b + gap <= xx < 2 * b + gap) else 0.0
E_scan = np.linspace(0.01, 0.99, 300)
T_double = np.array([T_any(E_try, V_double, -0.2, 2 * b + gap + 0.2) for E_try in E_scan])
peaks = np.where((T_double[1:-1] > T_double[:-2]) & (T_double[1:-1] > T_double[2:]))[0] + 1   # 山の所
for i in peaks:
    print(f"山：E ≈ {E_scan[i]:.3f} eV で T = {T_double[i]:.4f}（壁1枚なら {T_rect(E_scan[i], Vb, b):.3f}）")

plt.semilogy(E_scan, T_double, lw=2, label="壁2枚（すき間 1 nm）")
plt.semilogy(E_scan, T_rect(E_scan, Vb, b), "--", label="壁1枚")
plt.xlabel("電子のエネルギー E [eV]")
plt.ylabel("透過率 T")
plt.title("高さ 1 eV・厚さ 0.3 nm の壁")
plt.legend(loc="lower right")
plt.grid(True, which="both", alpha=0.4)
plt.show()
```

(1) 四角い壁では、`T_rect` と小数第6位まで同じ値になります。(2) 壁を2枚にすると、ほとんどのエネルギーでは壁1枚より透過率がずっと小さくなりますが、0.18 eV と 0.73 eV のあたりでだけ鋭い山ができ、そこでは $T$ がほぼ 1 になります（山はとても細いので、$E$ の区切りが粗いと頂上を外して低く見えることがあります）。0.18 eV では壁1枚でも 0.15 ほどしか通らないのに、壁を2枚にすると全部通り抜けるのです。2枚の壁の間が有限の深さの井戸になっていて（第8回）、そこに閉じこめられそうな状態のエネルギーに合う電子だけが、壁の間で行き来する波が強め合って通り抜けます。これが **共鳴トンネル** で、特定の電圧でだけ電流がよく流れる「共鳴トンネルダイオード」という素子に使われています。

次の回：第10回「量子の振動（調和振動子）：エネルギーが等間隔に並ぶ」
