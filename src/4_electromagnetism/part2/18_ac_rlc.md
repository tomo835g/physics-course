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

# 教材4「電磁気学」第2部 第18回　交流回路と共振（RLC 回路）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/4_electromagnetism/part2/18_ac_rlc.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

## この回でできるようになること

- 家庭の交流（$50/60\ \mathrm{Hz}$、実効値 $100\ \mathrm{V}$）を式で書き、実効値と振幅の関係を言える。抵抗・コイル・コンデンサに交流をかけたときの、電流と電圧の位相のずれと、リアクタンス $\omega L$、$1/(\omega C)$ を説明できる
- 直列 RLC 回路の微分方程式を立て、ばねの振動と対応させ、`solve_ivp` で解いて、減衰振動と、交流をかけたときの過渡（はじめの乱れ）と定常（落ち着いた振動）を見られる。刻みで答えがどう変わるかも確かめられる
- 複素数の指数関数（フェーザ）とインピーダンスで定常の電流を割り算で求め、共振周波数 $1/(2\pi\sqrt{LC})$、Q 値、帯域、電力と力率を計算し、ラジオの選局に使える

## 先に済ませておく回

第8回「導体とコンデンサ、電場にたまるエネルギー」（$Q=CV$、$\tfrac12CV^2$）、第9回「電流と抵抗、回路の決まり（オームの法則とキルヒホッフの法則）」（電圧則、$P=VI$）、第10回「コンデンサの充電と放電（RC 回路）」（微分方程式、`solve_ivp`、刻みと誤差）、第16回「磁場が変わると電流が流れる（電磁誘導）」（発電機が作る交流）、第17回「コイルと磁場にたまるエネルギー」（$-L\,dI/dt$、コイルの入った回路の電圧則の読み替え、$\tfrac12LI^2$）。

複素数は、この回の中で使う直前に急ぎ足で教えます。

```python
# 先頭のセル：グラフで日本語を使うための準備
!pip install -q matplotlib-fontja
```

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib_fontja  # 日本語をグラフに出すため
import sympy as sp
from scipy.constants import c   # 光の速さ [m/s]（SciPy の値、CODATA）
from scipy.integrate import solve_ivp
```

## 問い：コンセントの電気は、1秒に50回（60回）行ったり来たりする

第16回「磁場が変わると電流が流れる（電磁誘導）」で、磁場の中でコイルを回すと、起電力が正弦波になり、向きが行ったり来たりすることを見ました。これが**交流**で、発電所から家庭まで届く電気は交流です。日本では、1秒あたりに行ったり来たりをくり返す回数（**周波数**）が、東日本で $50\ \mathrm{Hz}$、西日本で $60\ \mathrm{Hz}$ です（境目は、おおよそ静岡県の富士川と新潟県の糸魚川を結ぶあたり）。明治時代に、東京ではドイツ製の $50\ \mathrm{Hz}$ の発電機を、大阪ではアメリカ製の $60\ \mathrm{Hz}$ の発電機を入れたのが始まりで、今も東と西で電気をやりとりするときは、周波数を変える設備（周波数変換所）を通しています。

コンセントの電圧は「$100\ \mathrm{V}$」と言いますが、交流の電圧は時間で変わり続けます。では、この $100$ は何の値でしょうか。そして、コイルやコンデンサのつながった回路に交流をかけると、電流はどう流れるでしょうか。第10回の RC 回路や第17回の RL 回路では、電池（向きの変わらない電圧、**直流**）をつないだときの、時間とともに落ち着いていく変化を見ました。この回では、ずっと揺れ続ける電圧をかけます。

## 交流の電圧の表し方と実効値

交流の電圧は、

$$v(t)=V_0\cos\omega t,\qquad\omega=2\pi f$$

と書けます。$V_0$ は**振幅**（電圧の山の高さ）、$f$ は周波数（$1$ 秒あたりの振動の回数、単位 $\mathrm{Hz}=1/\mathrm{s}$）、$\omega$ は**角周波数**（$1$ 秒あたりに進む角度、単位 $\mathrm{rad/s}$）、周期は $T=1/f$ です。第16回では $\sin$ で書きましたが、時刻の原点をずらせば同じことなので、この回では $\cos$ で書きます。$\omega t$ の部分を**位相**といいます。

「$100\ \mathrm{V}$」は振幅ではなく、**実効値**です。実効値は、

> 抵抗につないだときに、同じ平均の電力（熱）を出す直流の電圧

として決めます。抵抗 $R$ に $v(t)$ をかけると、瞬間の電力は $v^2/R$ です（第9回）。$\cos^2\omega t=\tfrac12(1+\cos2\omega t)$ で、$\cos2\omega t$ の平均は1周期で $0$ なので、$\cos^2$ の平均は $\tfrac12$ です。平均の電力は $V_0^2/(2R)$ で、これが直流 $V_\text{e}$ の電力 $V_\text{e}^2/R$ と等しいので、

$$V_\text{e}=\frac{V_0}{\sqrt2}\qquad\left(=\sqrt{v^2\text{ の1周期の平均}}\right)$$

です。実効値 $100\ \mathrm{V}$ のコンセントの電圧の山は $100\sqrt2\approx141\ \mathrm{V}$、山から谷までは約 $283\ \mathrm{V}$ です。$\sqrt2$ の関係は、正弦波の形のときだけ成り立ちます（形が違えば、$v^2$ の平均を計算し直します）。電流の実効値も、同じく $I_\text{e}=I_0/\sqrt2$ です。交流の電圧計や電流計が示すのは、ふつうは実効値です。

数値で確かめます。

```python
V_e = 100.0                     # 実効値 [V]（日本の家庭の標準の電圧）
V0 = np.sqrt(2) * V_e           # 振幅 [V]

t = np.linspace(0, 0.04, 2001)  # 0〜40 ms
plt.figure(figsize=(7, 3.8))
for f in [50, 60]:
    plt.plot(t * 1e3, V0 * np.cos(2 * np.pi * f * t), label=f"{f} Hz（周期 {1000 / f:.1f} ms）")
plt.axhline(V_e, color="gray", linestyle="--", label="実効値 100 V")
plt.axhline(-V_e, color="gray", linestyle="--")
plt.xlabel("時刻 t [ms]")
plt.ylabel("電圧 v [V]")
plt.title("家庭のコンセントの電圧（振幅 141 V、実効値 100 V）")
plt.legend(loc="lower right")
plt.show()

f = 50.0
T = 1 / f
t1 = np.linspace(0, T, 10001)                       # 1周期
v1 = V0 * np.cos(2 * np.pi * f * t1)
print(f"振幅 V0 = {V0:.2f} V")
print(f"電圧の1周期の平均 = {np.trapezoid(v1, t1) / T:.2e} V（ほぼ 0）")
print(f"v^2 の平均の平方根 = {np.sqrt(np.trapezoid(v1**2, t1) / T):.4f} V（実効値）")

R_kettle = 10.0                                     # 電気ケトルの発熱体の抵抗の目安 [Ω]
P_mean = np.trapezoid(v1**2 / R_kettle, t1) / T
print(f"R = {R_kettle} Ω の平均の電力：{P_mean:.1f} W（直流 100 V なら {V_e**2 / R_kettle:.1f} W）")
```

電圧そのものの平均は $0$ なので、交流の「大きさ」には、2乗の平均の平方根（実効値）を使うわけです。$10\ \Omega$ の発熱体（電気ケトルくらい）には、平均で $1000\ \mathrm{W}$ の電力が入り、直流 $100\ \mathrm{V}$ をつないだときと同じです。ただし、瞬間の電力は $0$ と $2000\ \mathrm{W}$ のあいだを、1秒に $100$ 回（$60\ \mathrm{Hz}$ なら $120$ 回）行き来しています。

なお、家庭に届く電圧は、ちょうど $100\ \mathrm{V}$ ではなく、$101\pm6\ \mathrm{V}$ の範囲に保つように法令（電気事業法の施行規則）で決められています。

### やってみよう

`V_e` を $200\ \mathrm{V}$（エアコンなどに使う家庭の $200\ \mathrm{V}$）にすると、振幅は何 V になるでしょうか。`v1` を $\cos$ ではなく、$+V_0$ と $-V_0$ を半周期ずつくり返す四角い波（`V0 * np.sign(np.cos(2 * np.pi * f * t1))`）にすると、2乗の平均の平方根は $V_0/\sqrt2$ になるでしょうか。

## 抵抗・コイル・コンデンサに交流をかける

交流の電源（内部抵抗は無視）に、抵抗・コイル・コンデンサを1つずつつなぎます。電源の電圧を $v(t)=V_0\cos\omega t$ とし、電流 $I$ の正の向きを、電源の $+$ 側（$v>0$ のとき電位が高い側）から部品に流れ込む向きにとります。どの場合も、部品の両端の電圧は電源の電圧 $v(t)$ に等しくなります。

**抵抗**：$v=RI$ なので、

$$I(t)=\frac{V_0}{R}\cos\omega t$$

で、電流は電圧と**同じ時刻に**山になります（位相が同じ）。

**コイル**（巻き線の抵抗は $0$）：第17回「コイルと磁場にたまるエネルギー」の電圧則の読み替えで、コイルの両端の電圧は $L\,dI/dt$ なので、$L\,dI/dt=V_0\cos\omega t$ です。両辺を積分すると

$$I(t)=\frac{V_0}{\omega L}\sin\omega t=\frac{V_0}{\omega L}\cos\left(\omega t-\frac{\pi}{2}\right)$$

です。電流は電圧より $\pi/2$（$90^\circ$、周期の $1/4$）**遅れて**山になります。電圧は「電流の変わる速さ」に比例するので、電流が $0$ を通って一番速く増えているときに、電圧が山になるからです。（積分するとき、定数が足せます。抵抗が本当に $0$ なら、その定数の分の直流の電流は、つないだ時刻で決まり、ずっと残ります。実際のコイルには小さな抵抗があるので、その分は時定数 $L/R$（第17回）で消えます。ここでは、消えたあとの様子だけを見ています。）

**コンデンサ**：電気量は $Q=Cv$（第8回）で、電流は $I=dQ/dt$ なので、

$$I(t)=C\frac{dv}{dt}=-\omega CV_0\sin\omega t=\omega CV_0\cos\left(\omega t+\frac{\pi}{2}\right)$$

です。電流は電圧より $\pi/2$ **進んで**山になります。電流が流れ込んでたまったあとで、電圧が最大になるからです。直流ではコンデンサに電流は流れ続けませんが（第10回）、交流では、充電と放電をくり返すので、電流が行ったり来たりし続けます（電荷がコンデンサの板のすき間を渡るわけではありません）。

### リアクタンス：コイルとコンデンサの「交流の通しにくさ」

電圧の振幅と電流の振幅の比は、

- 抵抗：$R$
- コイル：$X_L=\omega L$
- コンデンサ：$X_C=\dfrac{1}{\omega C}$

です。$X_L$、$X_C$ を**リアクタンス**といいます。単位を確かめると、$\omega L$ は $(1/\mathrm{s})\cdot(\mathrm{V\,s/A})=\mathrm{V/A}=\Omega$、$1/(\omega C)$ は $1/((1/\mathrm{s})\cdot(\mathrm{C/V}))=\mathrm{V\,s/C}=\mathrm{V/A}=\Omega$ で、どちらも抵抗と同じ $\Omega$ です。

- コイルは、周波数が高いほど電流を通しにくい（電流を速く変えるほど、大きな起電力が逆らう）。直流（$\omega=0$）は、そのまま通す
- コンデンサは、周波数が高いほど電流を通しやすい（速く充電と放電をくり返すほど、たくさん出入りする）。直流は通さない

ただし、リアクタンスは抵抗とは違い、電流と電圧の山の時刻が $1/4$ 周期ずれています。そのため、次に見るように、平均の電力を使いません。

$R=100\ \Omega$、$L=0.10\ \mathrm{H}$、$C=10\ \mu\mathrm{F}$ のそれぞれに、実効値 $100\ \mathrm{V}$、$50\ \mathrm{Hz}$ をかけてみます。グラフは、電圧と電流の山の時刻を比べやすいように、それぞれの振幅を $1$ にそろえて描きます。

```python
R_ex, L_ex, C_ex = 100.0, 0.10, 10e-6     # 抵抗 [Ω]、インダクタンス [H]、電気容量 [F]
f = 50.0
omega = 2 * np.pi * f
T = 1 / f
t = np.linspace(0, 2 * T, 1001)
v = V0 * np.cos(omega * t)

I_R = V0 / R_ex * np.cos(omega * t)
I_L = V0 / (omega * L_ex) * np.sin(omega * t)
I_C = -omega * C_ex * V0 * np.sin(omega * t)

fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
for ax, I, name in zip(axes, [I_R, I_L, I_C], ["抵抗：位相が同じ", "コイル：電流が 1/4 周期遅れる", "コンデンサ：電流が 1/4 周期進む"]):
    ax.plot(t * 1e3, v / V0, label="電圧 v / V0")
    ax.plot(t * 1e3, I / np.max(np.abs(I)), label="電流 I / I0")
    ax.set_title(name)
    ax.set_xlabel("時刻 t [ms]")
axes[0].set_ylabel("振幅を 1 にそろえた値")
axes[0].legend()
plt.tight_layout()
plt.show()

for I, name in zip([I_R, I_L, I_C], ["抵抗", "コイル", "コンデンサ"]):
    I0 = np.max(np.abs(I))
    P_avg = np.trapezoid(v * I, t) / (2 * T)                 # 2周期の平均の電力
    print(f"{name}：電流の振幅 {I0:.3f} A，実効値 {I0 / np.sqrt(2):.3f} A，V0/I0 = {V0 / I0:6.1f} Ω，平均の電力 {P_avg:8.3f} W")
print(f"ωL = {omega * L_ex:.1f} Ω，1/(ωC) = {1 / (omega * C_ex):.1f} Ω")
```

抵抗には平均 $100\ \mathrm{W}$ が入りますが、コイルとコンデンサの平均の電力は（数値の誤差を除いて）$0$ です。コイルとコンデンサは、1/4 周期のあいだエネルギーをため（第17回の $\tfrac12LI^2$、第8回の $\tfrac12CV^2$）、次の 1/4 周期で電源に返す、をくり返すからです。

リアクタンスが周波数でどう変わるかを描きます。

```python
f_arr = np.logspace(0, 4, 400)                       # 1 Hz〜10 kHz
plt.figure(figsize=(6, 4))
plt.loglog(f_arr, 2 * np.pi * f_arr * L_ex, label="コイル ωL（L = 0.10 H）")
plt.loglog(f_arr, 1 / (2 * np.pi * f_arr * C_ex), label="コンデンサ 1/(ωC)（C = 10 μF）")
plt.axhline(R_ex, color="gray", linestyle=":", label="抵抗 R = 100 Ω")
plt.xlabel("周波数 f [Hz]")
plt.ylabel("リアクタンス [Ω]")
plt.title("周波数が上がると、コイルは通しにくく、コンデンサは通しやすくなる")
plt.legend()
plt.grid(alpha=0.3, which="both")
plt.show()
print(f"ωL = 1/(ωC) になる周波数：{1 / (2 * np.pi * np.sqrt(L_ex * C_ex)):.1f} Hz")
```

2本の線は、約 $159\ \mathrm{Hz}$ で交わります。この周波数が、あとで見る**共振**の周波数です。

### やってみよう

`f` を $60\ \mathrm{Hz}$ にすると、コイルとコンデンサの電流の振幅はそれぞれ何倍になるか、予想してから確かめましょう。スピーカーで、低い音をコイルを通して大きいスピーカー（ウーファー）に、高い音をコンデンサを通して小さいスピーカー（ツイーター）に分けて送るしくみがあります。上のグラフから、なぜそう分けられるのかを説明してみましょう。

## 直列 RLC 回路の式：ばねの振動と同じ形

電源 $v(t)$、抵抗 $R$、コイル $L$、コンデンサ $C$ を直列に1つの輪につなぎます。電流 $I$ の正の向きを、電源の $+$ 側から出て、$R$、$L$ を通り、コンデンサの片方の板に入る向きにとり、その板の電気量を $Q$ とします。$I=dQ/dt$ です（第10回）。

第17回の電圧則の読み替えで、電流の向きに一周すると、

$$v(t)-RI-L\frac{dI}{dt}-\frac{Q}{C}=0$$

です。$I=dQ/dt$ を入れて並べ替えると、

$$L\frac{d^2Q}{dt^2}+R\frac{dQ}{dt}+\frac{1}{C}Q=v(t)$$

となります。各項の単位は、$\mathrm{H}\cdot\mathrm{C/s^2}=(\mathrm{V\,s/A})\cdot(\mathrm{A/s})=\mathrm{V}$、$\Omega\cdot\mathrm{A}=\mathrm{V}$、$\mathrm{C}/\mathrm{F}=\mathrm{V}$ で、そろっています。

この式は、ばねにつけたおもりに、速さに比例する抵抗力 $-bv$ と、外からの力 $F(t)$ がはたらくときの運動方程式

$$m\frac{d^2x}{dt^2}+b\frac{dx}{dt}+kx=F(t)$$

と、文字を入れ替えただけの同じ形です（教材3 第4回「だんだん弱まる振動（減衰振動）」、教材3 第5回「外から揺らす振動と共振」で詳しく扱っています。この回だけでも読めるように書きます）。

| ばねとおもり | 直列 RLC 回路 |
|---|---|
| 位置 $x$ | 電気量 $Q$ |
| 速度 $dx/dt$ | 電流 $I=dQ/dt$ |
| 質量 $m$（速度の変化を嫌う） | インダクタンス $L$（電流の変化を嫌う） |
| 抵抗力の係数 $b$（エネルギーを熱にする） | 抵抗 $R$（エネルギーを熱にする） |
| ばね定数 $k$ | $1/C$ |
| 外からの力 $F(t)$ | 電源の電圧 $v(t)$ |
| 運動エネルギー $\tfrac12mv^2$ | コイルのエネルギー $\tfrac12LI^2$ |
| ばねのエネルギー $\tfrac12kx^2$ | コンデンサのエネルギー $Q^2/(2C)$ |
| 固有の角振動数 $\sqrt{k/m}$ | $\omega_0=1/\sqrt{LC}$ |

だから、ばねで起こることは、そのまま回路でも起こります。抵抗がなければ $Q$ は角振動数 $\omega_0=1/\sqrt{LC}$ で振動し、抵抗があれば振動はだんだん弱まり、外から揺らすと、$\omega_0$ の近くで大きく揺れます（共振）。$\omega_0$ の単位は $1/\sqrt{\mathrm{H\,F}}=1/\sqrt{(\mathrm{V\,s/A})(\mathrm{A\,s/V})}=1/\mathrm{s}$ で、そろっています。

**成り立つ範囲**：この式は、回路の各部品を「$R$、$L$、$C$ がそれぞれ1か所にまとまっている」ものとして扱っています（これを**集中定数**の回路といいます）。これがよい近似なのは、回路の大きさが、その周波数の電磁波の波長 $c/f$ より十分小さいときです。$50\ \mathrm{Hz}$ なら波長は $6000\ \mathrm{km}$ で、まったく問題ありません。周波数が数百 MHz から GHz になると、波長が $1\ \mathrm{m}$ から数十 cm 以下になって回路の大きさに近づき、配線の長さや形そのものが効いてきます（電磁波は第22回「電磁波が生まれる：方程式から波動方程式を出す」から扱います）。また、$L$ と $C$ は電流や電圧によらない定数とします（鉄心のコイルでは、第17回で見たように近似です）。

## 電源のない RLC 回路：電気の減衰振動

まず $v(t)=0$ とします。コンデンサを $V_\text{init}=10\ \mathrm{V}$ に充電しておき、$t=0$ に $R$、$L$ とつなぎます（$Q(0)=CV_\text{init}$、$I(0)=0$。コイルの電流は急には変われないので、つないだ瞬間の電流は $0$）。$L=0.10\ \mathrm{H}$、$C=10\ \mu\mathrm{F}$ とすると、$\omega_0=1/\sqrt{LC}=1000\ \mathrm{rad/s}$、$f_0=\omega_0/(2\pi)\approx159\ \mathrm{Hz}$ です。

2階の微分方程式を `solve_ivp` で解くには、$Q$ と $I$ の2つを並べて、1階の式の組にします（第10回では1つでした。2つ以上でも、リストで並べれば同じように解けます）。

$$\frac{dQ}{dt}=I,\qquad\frac{dI}{dt}=\frac{v(t)-RI-Q/C}{L}$$

抵抗が小さく、$R<2\sqrt{L/C}$ のとき、解は

$$Q(t)=Q(0)\,e^{-\gamma t}\left(\cos\omega_1t+\frac{\gamma}{\omega_1}\sin\omega_1t\right),\qquad\gamma=\frac{R}{2L},\quad\omega_1=\sqrt{\omega_0^2-\gamma^2}$$

であることが知られています（導き方は教材1 第13回「振動の式を解く（2階の線形微分方程式）」。ここでは結果を使い、SymPy と数値で確かめます）。振幅が $e^{-\gamma t}$ で弱まりながら、$\omega_0$ より少し小さい角振動数 $\omega_1$ で振動します。$R\ge2\sqrt{L/C}$ では振動しなくなります（$R=2\sqrt{L/C}$ を**臨界減衰**といい、振動せずに一番速く $0$ に近づきます）。

```python
L_c, C_c = 0.10, 10e-6                    # インダクタンス [H]、電気容量 [F]
omega0 = 1 / np.sqrt(L_c * C_c)
R_crit = 2 * np.sqrt(L_c / C_c)
V_init = 10.0
print(f"ω0 = {omega0:.1f} rad/s，f0 = {omega0 / (2 * np.pi):.2f} Hz，周期 {2 * np.pi / omega0 * 1e3:.2f} ms，臨界減衰の R = {R_crit:.0f} Ω")

# SymPy で、上の式が微分方程式と初期条件を満たすかを確かめる
t_s = sp.symbols("t", positive=True)
L_s, C_s, R_s, Q0_s = sp.symbols("L C R Q_0", positive=True)
g_s = R_s / (2 * L_s)
w1_s = sp.sqrt(1 / (L_s * C_s) - g_s**2)
Q_s = Q0_s * sp.exp(-g_s * t_s) * (sp.cos(w1_s * t_s) + g_s / w1_s * sp.sin(w1_s * t_s))
print("L Q'' + R Q' + Q/C を簡単にすると：", sp.simplify(L_s * Q_s.diff(t_s, 2) + R_s * Q_s.diff(t_s) + Q_s / C_s))
print("Q(0) =", Q_s.subs(t_s, 0), "，I(0) =", sp.simplify(Q_s.diff(t_s).subs(t_s, 0)))


def rlc_rhs(t, y, R, L, C, source):
    """直列 RLC 回路：y = [Q, I]。source(t) は電源の電圧 [V]"""
    Q, I = y
    return [I, (source(t) - R * I - Q / C) / L]


no_source = lambda t: 0.0
t_end = 0.06
t_eval = np.linspace(0, t_end, 3001)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for R in [10.0, R_crit, 600.0]:
    sol = solve_ivp(rlc_rhs, (0, t_end), [C_c * V_init, 0.0], args=(R, L_c, C_c, no_source),
                    t_eval=t_eval, rtol=1e-9, atol=1e-12)
    axes[0].plot(sol.t * 1e3, sol.y[0] / C_c, label=f"R = {R:.0f} Ω")
    if R == 10.0:
        sol10 = sol
axes[0].set_xlabel("時刻 t [ms]")
axes[0].set_ylabel("コンデンサの電圧 Q/C [V]")
axes[0].set_title("電源のない RLC：R が小さいと振動しながら弱まる")
axes[0].legend()

U_C = sol10.y[0] ** 2 / (2 * C_c)                 # コンデンサのエネルギー [J]
U_L = 0.5 * L_c * sol10.y[1] ** 2                 # コイルのエネルギー [J]
axes[1].plot(sol10.t * 1e3, U_C * 1e3, label="コンデンサ Q²/(2C)")
axes[1].plot(sol10.t * 1e3, U_L * 1e3, label="コイル LI²/2")
axes[1].plot(sol10.t * 1e3, (U_C + U_L) * 1e3, "k", label="和")
axes[1].set_xlabel("時刻 t [ms]")
axes[1].set_ylabel("エネルギー [mJ]")
axes[1].set_title("R = 10 Ω：エネルギーが C と L を行き来しながら熱になる")
axes[1].legend()
plt.tight_layout()
plt.show()

gamma = 10.0 / (2 * L_c)
omega1 = np.sqrt(omega0**2 - gamma**2)
Q_formula = C_c * V_init * np.exp(-gamma * t_eval) * (np.cos(omega1 * t_eval) + gamma / omega1 * np.sin(omega1 * t_eval))
print(f"R = 10 Ω：γ = {gamma:.0f} /s（振幅が 1/e になる時間 1/γ = {1 / gamma * 1e3:.0f} ms），ω1 = {omega1:.2f} rad/s")
print(f"solve_ivp と式の差の最大：{np.max(np.abs(sol10.y[0] - Q_formula)) / C_c:.2e} V")
```

結果を読みます。

- $R=10\ \Omega$ では、コンデンサの電圧が $+10\ \mathrm{V}$ と $-10\ \mathrm{V}$ のあいだを、周期約 $6.3\ \mathrm{ms}$ で行き来しながら、$1/\gamma=2L/R=20\ \mathrm{ms}$ ごとに振幅が $1/e$ 倍になっていきます。電荷がコイルを通って、片方の板からもう片方の板へ、行ったり来たりしています
- 右の図で、エネルギーはコンデンサ（電場）とコイル（磁場）のあいだを、周期の半分ごとに行き来し、和は抵抗の熱の分だけ減っていきます。ばねで、運動エネルギーとばねのエネルギーが行き来するのと同じです
- $R=200\ \Omega$（臨界減衰）では振動せずに $0$ に近づき、それより大きい $600\ \Omega$ では、さらにゆっくり $0$ に近づきます

### 刻みを変えて比べる

振動する解では、数値で解くときの刻みの選び方が、第10回の RC 回路より厳しくなります。オイラー法（$Q_{n+1}=Q_n+\Delta t\,I_n$、$I_{n+1}=I_n+\Delta t\,(dI/dt)_n$）と `solve_ivp` の `rtol` を変えて、$t=50\ \mathrm{ms}$ の電圧を、上の式の値と比べます。

```python
def euler_rlc(dt, t_end, R, L, C, Q0):
    """オイラー法で、電源のない直列 RLC 回路を解く"""
    n_steps = int(round(t_end / dt))
    Q, I = Q0, 0.0
    for n in range(n_steps):
        Q, I = Q + dt * I, I + dt * (-R * I - Q / C) / L
    return Q


t_chk = 0.050
Q_exact = C_c * V_init * np.exp(-gamma * t_chk) * (np.cos(omega1 * t_chk) + gamma / omega1 * np.sin(omega1 * t_chk))
period = 2 * np.pi / omega0
print(f"式：t = 50 ms の電圧 {Q_exact / C_c:+.5f} V")
for div in [20, 200, 2000, 20000]:
    Q_e = euler_rlc(period / div, t_chk, 10.0, L_c, C_c, C_c * V_init)
    print(f"オイラー法 刻み 周期/{div:<5d}：{Q_e / C_c:+12.5f} V")
for rtol in [1e-3, 1e-6, 1e-9]:
    res = solve_ivp(rlc_rhs, (0, t_chk), [C_c * V_init, 0.0], args=(10.0, L_c, C_c, no_source), rtol=rtol, atol=1e-14)
    print(f"solve_ivp rtol = {rtol:.0e}：{res.y[0, -1] / C_c:+.5f} V（使った刻みの数 {len(res.t) - 1}）")
```

オイラー法で刻みが周期の $1/20$ だと、弱まるはずの振動が、逆に大きくなっていきます（答えが何百 V にもなります）。オイラー法は、振動のたびにエネルギーを少しずつ増やしてしまう性質があり、刻みが粗いと、それが抵抗で減る分を上回るからです。刻みを細かくするとようやく式に近づきますが、周期の $1/20000$ でもまだ約 $1\ \%$ ずれます（誤差は刻みにほぼ比例し、刻みを $1/10$ にすると誤差もおよそ $1/10$ になります）。`solve_ivp` は、`rtol` を小さくすると、刻みの数を自分で増やして、式の値に近づきます。この回では、これからも `solve_ivp` を `rtol` を小さめにして使います。

### やってみよう

上のセルの `R` のリストに $100\ \Omega$ と $300\ \Omega$ を足して、振動のしかたを比べましょう。`C_c` を $40\ \mu\mathrm{F}$（4倍）にすると、振動の周期は何倍になるか、$\omega_0=1/\sqrt{LC}$ から予想してから確かめましょう。

## 交流電源をつなぐ：過渡と定常

今度は、$Q(0)=0$、$I(0)=0$ から、$t=0$ に交流の電源 $v(t)=V_0\cos\omega t$（$V_0=10\ \mathrm{V}$）をつなぎます。$R=10\ \Omega$ で、電源の周波数を、共振から外れた $100\ \mathrm{Hz}$ と、$f_0\approx159\ \mathrm{Hz}$ の2つにします。

```python
R_d, V0_d = 10.0, 10.0
t_end_d = 0.25
t_eval_d = np.linspace(0, t_end_d, 25001)
f0 = omega0 / (2 * np.pi)

driven = {}
fig, axes = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
for ax, f_d in zip(axes, [100.0, f0]):
    w_d = 2 * np.pi * f_d
    source = lambda t, w_d=w_d: V0_d * np.cos(w_d * t)
    sol = solve_ivp(rlc_rhs, (0, t_end_d), [0.0, 0.0], args=(R_d, L_c, C_c, source),
                    t_eval=t_eval_d, rtol=1e-9, atol=1e-12)
    driven[f_d] = sol
    ax.plot(sol.t * 1e3, sol.y[1], lw=0.8)
    ax.set_ylabel("電流 I [A]")
    ax.set_title(f"電源の周波数 {f_d:.1f} Hz（R = {R_d:.0f} Ω、L = 0.10 H、C = 10 μF、V0 = {V0_d:.0f} V）")
axes[1].set_xlabel("時刻 t [ms]")
axes[0].set_xlim(0, 150)
plt.tight_layout()
plt.show()

for f_d, sol in driven.items():
    late = sol.t > 0.2
    print(f"{f_d:6.1f} Hz：t > 200 ms の電流の振幅 {np.max(np.abs(sol.y[1][late])):.4f} A")
```

結果を読みます。

- $100\ \mathrm{Hz}$ では、はじめの数十 ms は、電源の周波数の振動と、回路自身の周波数（約 $159\ \mathrm{Hz}$）の振動が重なって、形が乱れます。この乱れを**過渡**（かと）といいます。回路自身の振動は、上の減衰振動と同じく $e^{-\gamma t}$（$1/\gamma=20\ \mathrm{ms}$）で消え、$100\ \mathrm{ms}$ ほどたつと、電源と同じ $100\ \mathrm{Hz}$ で、一定の振幅（約 $0.10\ \mathrm{A}$）の振動だけが残ります。これを**定常**の状態といいます
- 共振の周波数 $f_0$ で揺らすと、電流は $0$ からだんだん大きくなり、約 $1\ \mathrm{A}$ に落ち着きます。同じ $10\ \mathrm{V}$ の電源なのに、$100\ \mathrm{Hz}$ のときの約 $10$ 倍です。ぶらんこを、ちょうど揺れの周期に合わせて押すと大きく揺れるのと同じです

定常の状態は、つないだときの $Q(0)$、$I(0)$ によらず、電源だけで決まります（過渡の部分が、どんな初めの値から出発しても $e^{-\gamma t}$ で消えるからです。抵抗が $0$ でないことが大事です）。家の電気製品の多くは、スイッチを入れてから定常になるまでが、一瞬（数十 ms 以下）です。そこで、交流の回路では、たいてい**定常の状態だけ**を知りたくなります。その振幅と、電源とのずれを、微分方程式を解かずに割り算で求める方法を、次に見ます。

`solve_ivp` の刻みも確かめておきます。

```python
ref = driven[100.0]
w_d = 2 * np.pi * 100.0
for rtol in [1e-3, 1e-6]:
    res = solve_ivp(rlc_rhs, (0, t_end_d), [0.0, 0.0], args=(R_d, L_c, C_c, lambda t: V0_d * np.cos(w_d * t)),
                    t_eval=t_eval_d, rtol=rtol, atol=1e-12)
    print(f"rtol = {rtol:.0e}：rtol = 1e-9 との差の最大 {np.max(np.abs(res.y[1] - ref.y[1])):.2e} A（電流の振幅は約 0.1 A）")
```

`rtol` が既定の値 $10^{-3}$ のままだと、差が電流の振幅の約 $0.5\ \%$ あります（グラフでは見分けにくい大きさですが、長い時間を解くと、ずれが積み重なることがあります）。$10^{-6}$ にすると、差は振幅の $10^{-5}$ 倍以下になります。

### やってみよう

`R_d` を $40\ \Omega$ にすると、過渡が消えるまでの時間と、共振のときの定常の振幅はどう変わるか、予想してから確かめましょう（$1/\gamma=2L/R$ と、共振のときの電流 $V_0/R$ を思い出しましょう）。

## 数学：複素数と、指数関数と三角関数をつなぐ式（急ぎ足）

交流の定常の計算は、複素数を使うと、驚くほど簡単になります。そのための道具を急ぎ足で用意します（詳しくは、教材1 第12回「複素数と、指数関数と三角関数をつなぐ式（オイラーの公式）」）。

**複素数**は、$i^2=-1$ となる数 $i$（**虚数単位**）を使って、$z=a+ib$（$a$、$b$ は実数）と書ける数です。$a$ を**実部**（$\mathrm{Re}\,z$）、$b$ を**虚部**（$\mathrm{Im}\,z$）といいます。$z$ を平面の点 $(a,b)$ と考えると（**複素平面**）、

- 原点からの距離 $|z|=\sqrt{a^2+b^2}$ を**絶対値**
- 実軸（横軸）から測った角 $\theta$ を**偏角**（$\arg z$）

といい、$z=|z|(\cos\theta+i\sin\theta)$ と書けます。

2つの複素数 $\cos\alpha+i\sin\alpha$ と $\cos\beta+i\sin\beta$ をかけると、$i^2=-1$ と三角関数の加法定理（高校の数学）から

$$\begin{aligned}(\cos\alpha+i\sin\alpha)(\cos\beta+i\sin\beta)&=(\cos\alpha\cos\beta-\sin\alpha\sin\beta)+i(\sin\alpha\cos\beta+\cos\alpha\sin\beta)\\&=\cos(\alpha+\beta)+i\sin(\alpha+\beta)\end{aligned}$$

です。**かけると角が足される**ので、複素数のかけ算は「絶対値をかけ、偏角を足す」ことになります。特に、$i=\cos\frac{\pi}{2}+i\sin\frac{\pi}{2}$ をかけるのは、**$90^\circ$ 回す**ことです。

「かけると、肩に乗った数が足される」のは、指数関数 $e^{\alpha}e^{\beta}=e^{\alpha+\beta}$ と同じ性質です。さらに $f(\theta)=\cos\theta+i\sin\theta$ を $\theta$ で微分すると、$-\sin\theta+i\cos\theta=i(\cos\theta+i\sin\theta)=i\,f(\theta)$ で、「微分すると $i$ 倍になる」という、$e^{i\theta}$ に期待される性質をもちます。そこで、

$$e^{i\theta}=\cos\theta+i\sin\theta$$

と書きます（**オイラーの公式**。テイラー展開で両辺が一致することでも確かめられます）。$e^{i\theta}$ は、複素平面の半径 $1$ の円の上の、角 $\theta$ の点です。時間とともに $\theta=\omega t$ と増やすと、$e^{i\omega t}$ は円の上を角速度 $\omega$ で回り、その実部（横軸への影）が $\cos\omega t$ です。

この回で使うのは、次の1つだけです。

$$\frac{d}{dt}e^{i\omega t}=i\omega\,e^{i\omega t}$$

**微分は $i\omega$ をかけるだけ、積分は $i\omega$ で割るだけ**になります。

Python では、虚数単位を `1j` と書きます（数学では $i$ ですが、電気の分野では、電流の $i$ と区別するために $j$ と書くことが多く、Python もそれに合わせています）。

```python
z = 3 + 4j
print("z =", z, "，実部", z.real, "，虚部", z.imag, "，絶対値", abs(z), "，偏角", np.degrees(np.angle(z)), "度")

theta = 0.7
print("e^{iθ} =", np.exp(1j * theta), "，cosθ + i sinθ =", np.cos(theta) + 1j * np.sin(theta))
print("i をかけると偏角が 90 度増える：", np.degrees(np.angle(1j * z)) - np.degrees(np.angle(z)))

x = sp.symbols("x", real=True)
print("SymPy：e^{ix} を実部と虚部に分けると", sp.expand(sp.exp(sp.I * x), complex=True))
w_s = sp.symbols("omega", positive=True)
print("SymPy：d/dt e^{iωt} ÷ e^{iωt} =", sp.simplify(sp.diff(sp.exp(sp.I * w_s * t_s), t_s) / sp.exp(sp.I * w_s * t_s)))
```

## フェーザとインピーダンス：交流の計算を割り算にする

電源の電圧を、複素数の実部として $v(t)=\mathrm{Re}\left[V_0e^{i\omega t}\right]$ と書きます。定常の電流は、電源と同じ角周波数で振動するので、

$$I(t)=\mathrm{Re}\left[\hat I\,e^{i\omega t}\right]$$

と書けるはずです。$\hat I$ は複素数で、$|\hat I|$ が電流の振幅、$\arg\hat I$ が電源とのずれ（位相）を表します（$\hat I=|\hat I|e^{i\alpha}$、$\alpha=\arg\hat I$ と書くと、$\hat Ie^{i\omega t}=|\hat I|e^{i(\omega t+\alpha)}$ なので、その実部は $|\hat I|\cos(\omega t+\alpha)$ です）。$\hat I$ のような、振幅と位相をまとめた複素数を**フェーザ**といいます。

回路の式は、$R$、$L$、$C$ が実数の定数の**線形**の式（$Q$ と $I$ について1次）です。このような式では、「複素数の電源 $V_0e^{i\omega t}$ に対する複素数の解」を求めて、その実部をとれば、実際の電源 $\mathrm{Re}[V_0e^{i\omega t}]$ に対する解になります（実部と虚部が、まざらずに別々に式を満たすからです）。そこで、複素数のまま計算します。電流が $\hat Ie^{i\omega t}$ のとき、

- 抵抗の電圧：$R\hat Ie^{i\omega t}$
- コイルの電圧：$L\dfrac{d}{dt}\hat Ie^{i\omega t}=i\omega L\,\hat Ie^{i\omega t}$
- コンデンサの電圧：電気量は電流を積分したもので $\dfrac{\hat I}{i\omega}e^{i\omega t}$、電圧はそれを $C$ で割って $\dfrac{1}{i\omega C}\hat Ie^{i\omega t}$

です。どれも「電流のフェーザ × 複素数」になります。この複素数を**インピーダンス**といい、$Z$ と書きます。

$$Z_R=R,\qquad Z_L=i\omega L,\qquad Z_C=\frac{1}{i\omega C}=-\frac{i}{\omega C}$$

（最後の書き換えは、$i\times(-i)=-i^2=1$ なので $\dfrac1i=-i$ だからです。）

単位はどれも $\Omega$ です。直列につなぐと、電圧則で電圧が足されるので、インピーダンスも足されます。

$$Z=R+i\left(\omega L-\frac{1}{\omega C}\right),\qquad\hat I=\frac{V_0}{Z}$$

微分方程式が、**直流のオームの法則と同じ割り算**になりました。複素数の割り算は「絶対値で割り、偏角を引く」なので、

$$I(t)=\frac{V_0}{|Z|}\cos(\omega t-\varphi),\qquad|Z|=\sqrt{R^2+\left(\omega L-\frac{1}{\omega C}\right)^2},\qquad\tan\varphi=\frac{\omega L-1/(\omega C)}{R}$$

です（$\varphi=\arg Z$）。$\varphi>0$ なら電流は電圧より遅れ（コイルが勝っている）、$\varphi<0$ なら進みます（コンデンサが勝っている）。1つずつの部品で見た「コイルは $90^\circ$ 遅れる」は、$Z_L=i\omega L=\omega L\,e^{i\pi/2}$ で割ると偏角が $90^\circ$ 引かれる、ということです。

上で `solve_ivp` で解いた $100\ \mathrm{Hz}$ の電流と比べます。

```python
def Z_series(omega, R, L, C):
    """直列 RLC のインピーダンス [Ω]（複素数）"""
    return R + 1j * omega * L + 1 / (1j * omega * C)


w_d = 2 * np.pi * 100.0
Z = Z_series(w_d, R_d, L_c, C_c)
I_hat = V0_d / Z
print(f"Z = {Z.real:.2f} + ({Z.imag:.2f}) i Ω，|Z| = {abs(Z):.2f} Ω，φ = {np.degrees(np.angle(Z)):.2f} 度")
print(f"電流の振幅 |Î| = {abs(I_hat):.4f} A，電流の位相 arg Î = {np.degrees(np.angle(I_hat)):.2f} 度（正なので電流が進む）")

sol = driven[100.0]
I_phasor = np.real(I_hat * np.exp(1j * w_d * sol.t))
late = sol.t > 0.2
print(f"t > 200 ms で、solve_ivp とフェーザの式の差の最大：{np.max(np.abs(sol.y[1][late] - I_phasor[late])):.2e} A")

plt.figure(figsize=(9, 3.6))
plt.plot(sol.t * 1e3, sol.y[1], label="solve_ivp（過渡を含む）")
plt.plot(sol.t * 1e3, I_phasor, "--", label="フェーザの式（定常だけ）")
plt.plot(sol.t * 1e3, V0_d * np.cos(w_d * sol.t) / abs(Z), ":", color="gray", label="電源の電圧 / |Z|（位相を比べるため）")
plt.xlim(0, 80)
plt.xlabel("時刻 t [ms]")
plt.ylabel("電流 I [A]")
plt.ylim(-0.2, 0.34)
plt.title("100 Hz：過渡が消えると、フェーザの式と重なる")
plt.legend(loc="upper right", ncol=2, fontsize=9)
plt.show()
```

$100\ \mathrm{Hz}$ では、コンデンサのリアクタンス（約 $159\ \Omega$）がコイル（約 $63\ \Omega$）より大きいので、電流は電圧より約 $84^\circ$ 進みます。過渡が消えたあとの `solve_ivp` の解は、フェーザの割り算で出した式とぴったり重なります。

### やってみよう

`Z_series` を使って、電源の周波数を $50\ \mathrm{Hz}$、$159\ \mathrm{Hz}$、$500\ \mathrm{Hz}$ にしたときの、電流の振幅と位相を求めましょう。位相の符号が、どの周波数で入れ替わるでしょうか。

## 共振：周波数を変えると、電流が大きくなる所がある

電流の振幅 $V_0/|Z|$ は、$\omega L-\dfrac{1}{\omega C}=0$ のとき、$|Z|$ が一番小さい $R$ になって、一番大きく $V_0/R$ になります。そのときの周波数が**共振周波数**です。

$$\omega_0=\frac{1}{\sqrt{LC}},\qquad f_0=\frac{1}{2\pi\sqrt{LC}}$$

電源のない回路が自分で振動する角振動数 $\omega_0$ と同じです（抵抗があるときの減衰振動の $\omega_1$ とは、少し違います）。共振のときは、コイルとコンデンサの電圧がちょうど打ち消し合い、電源から見ると抵抗だけがつながっているように見えます。電流と電圧の位相も同じになります。

いろいろな $R$ で、電流の振幅と位相を周波数の関数として描きます。

```python
f_scan = np.logspace(np.log10(30), np.log10(800), 2000)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for R in [5.0, 10.0, 20.0, 50.0]:
    Zs = Z_series(2 * np.pi * f_scan, R, L_c, C_c)
    Q_val = omega0 * L_c / R
    axes[0].semilogx(f_scan, V0_d / np.abs(Zs), label=f"R = {R:.0f} Ω（Q = {Q_val:.0f}）")
    axes[1].semilogx(f_scan, -np.degrees(np.angle(Zs)), label=f"R = {R:.0f} Ω")
axes[0].axvline(f0, color="gray", linestyle=":")
axes[0].set_xlabel("周波数 f [Hz]")
axes[0].set_ylabel("電流の振幅 [A]（V0 = 10 V）")
axes[0].set_title("共振曲線：f0 = 159 Hz で山になる")
axes[0].legend()
axes[1].axvline(f0, color="gray", linestyle=":")
axes[1].set_xlabel("周波数 f [Hz]")
axes[1].set_ylabel("電流の位相（電源との差）[度]")
axes[1].set_title("低い周波数では進み、高い周波数では遅れる")
axes[1].legend()
for ax in axes:
    ax.set_xticks([30, 50, 100, 159, 300, 500, 800], ["30", "50", "100", "159", "300", "500", "800"])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())    # 細かい目盛りの数字は消す
plt.tight_layout()
plt.show()
```

$R$ が小さいほど、山は高く鋭くなります。位相は、$f_0$ より低い所では電流が進み（コンデンサが勝つ）、高い所では遅れ（コイルが勝つ）、$f_0$ でちょうど $0$ を横切ります。

### Q 値と帯域

山の鋭さを数で表します。電流の振幅が山の頂上の $1/\sqrt2$ 倍になる2つの周波数（平均の電力が頂上の半分になる所）のあいだの幅を、**帯域**（帯域幅）といいます。振幅が $1/\sqrt2$ 倍になるのは、$|Z|=\sqrt2R$、つまり $\omega L-\dfrac{1}{\omega C}=\pm R$ のときです。これを $\omega$ について解くと（2次方程式）、2つの解の差がちょうど

$$\Delta\omega=\frac{R}{L}\qquad\left(\Delta f=\frac{R}{2\pi L}\right)$$

になります。SymPy で確かめます。

```python
w_sym = sp.symbols("omega", positive=True)
trial = {R_s: 1, L_s: 1, C_s: 1}                  # 正の解を選ぶために、試しに数を入れて符号を見る
w_plus = [s for s in sp.solve(sp.Eq(w_sym * L_s - 1 / (w_sym * C_s), R_s), w_sym) if s.subs(trial) > 0][0]
w_minus = [s for s in sp.solve(sp.Eq(w_sym * L_s - 1 / (w_sym * C_s), -R_s), w_sym) if s.subs(trial) > 0][0]
print("ωL − 1/(ωC) = +R の正の解：", w_plus)
print("ωL − 1/(ωC) = −R の正の解：", w_minus)
print("2つの差 Δω =", sp.simplify(w_plus - w_minus))
print("2つの積の平方根 =", sp.simplify(sp.sqrt(sp.expand(w_plus * w_minus))), "（ω0 = 1/√(LC) と同じ）")
```

2つの解の差は $R/L$ で、$C$ によりません。また、2つの解の積は $1/(LC)=\omega_0^2$ で、帯域の両端は、$\omega_0$ を「かけ算の意味での真ん中」にはさんでいます（$Q$ が大きいと、ほぼ $\omega_0\pm\Delta\omega/2$）。

共振周波数と帯域の比を、**Q 値**（クオリティ・ファクター、共振の鋭さ）といいます。

$$Q=\frac{\omega_0}{\Delta\omega}=\frac{\omega_0L}{R}=\frac{1}{R}\sqrt{\frac{L}{C}}$$

（電気量の $Q$ と同じ文字ですが、別の量です。）$Q$ は単位のない数です（$\omega_0L$ も $R$ も $\Omega$）。上の例では、$\omega_0L=100\ \Omega$ なので $Q=100\ \Omega/R$ で、$R=10\ \Omega$ なら $Q=10$、帯域は $\Delta f=f_0/Q\approx16\ \mathrm{Hz}$ です。

$Q$ には、ほかに2つの見方があります。

- **エネルギーの見方**：共振のときに回路にたまっているエネルギー（共振のときは $\tfrac12LI_0^2$ で一定）と、1周期に抵抗で熱になるエネルギー（$\tfrac12RI_0^2\times2\pi/\omega_0$）の比に $2\pi$ をかけたものが、ちょうど $\omega_0L/R=Q$ になります。$Q$ が大きいほど、1周期に失うエネルギーの割合が小さい
- **電源のない振動の見方**：減衰振動の振幅は $e^{-\gamma t}$（$\gamma=R/(2L)$）で減るので、1周期 $2\pi/\omega_0$ で $e^{-\pi/Q}$ 倍になります。振幅が $1/e$ になるまでに、およそ $Q/\pi$ 回振動します（$Q$ が大きいとき）。上の $R=10\ \Omega$（$Q=10$）の減衰振動は、約 $3$ 回の振動で $1/e$ になっていました。音叉やよく響く鐘が長く鳴り続けるのは、$Q$ が大きい（数千以上）からです

共振のときの、コイルとコンデンサの電圧も見ておきます。電流が $V_0/R$ なので、コンデンサの電圧の振幅は

$$\frac{V_0}{R}\cdot\frac{1}{\omega_0C}=\frac{V_0}{R}\sqrt{\frac LC}=QV_0$$

で、電源の電圧の $Q$ 倍です（コイルも同じ大きさで、向きが逆）。

```python
for R in [5.0, 10.0, 20.0, 50.0]:
    I_res = V0_d / R
    V_C_res = I_res / (omega0 * C_c)
    print(f"R = {R:4.0f} Ω：Q = {omega0 * L_c / R:5.1f}，帯域 Δf = {R / (2 * np.pi * L_c):5.1f} Hz，"
          f"共振のときの電流 {I_res:.2f} A，コンデンサの電圧の振幅 {V_C_res:6.1f} V（電源は {V0_d:.0f} V）")
```

$R=5\ \Omega$ では、$10\ \mathrm{V}$ の電源なのに、コンデンサには $200\ \mathrm{V}$ の振幅の電圧がかかります。電源から入ったエネルギーが、1周期ごとに少しずつたまって大きく揺れている（ぶらんこと同じ）ためで、エネルギーの保存に反してはいません。共振の回路を作るときは、部品がこの電圧に耐えられるかに気をつける必要があります。逆に、この「小さな電圧を $Q$ 倍にする」働きが、次の実例のラジオで役に立ちます。

なお、電流の振幅はちょうど $\omega_0$ で最大になりますが、コンデンサの電圧の振幅が最大になる周波数は、$\omega_0$ より少しだけ低くなります（$Q$ が大きいと、ほぼ $\omega_0$）。

### やってみよう

$L$ を $4$ 倍、$C$ を $1/4$ 倍にすると、$f_0$ と $Q$（$R=10\ \Omega$）はどう変わるでしょうか。共振曲線を描いて確かめましょう。

## 交流の電力と力率

電源が回路に入れる瞬間の電力は $p(t)=v(t)I(t)$ です（第9回の $P=VI$）。定常の状態で $v=V_0\cos\omega t$、$I=I_0\cos(\omega t-\varphi)$ なら、三角関数の積を和に直す式から

$$p(t)=V_0I_0\cos\omega t\cos(\omega t-\varphi)=\frac{V_0I_0}{2}\left[\cos\varphi+\cos(2\omega t-\varphi)\right]$$

で、2つ目の項の平均は $0$ なので、平均の電力は

$$P=\frac{V_0I_0}{2}\cos\varphi=V_\text{e}I_\text{e}\cos\varphi$$

です。$\cos\varphi$ を**力率**といいます。直列 RLC では $\cos\varphi=R/|Z|$ で、$P=I_\text{e}^2R$ とも書けます（電力を使うのは抵抗だけ）。

- 抵抗だけなら $\varphi=0$、力率 $1$ で、$P=V_\text{e}I_\text{e}$（電気ケトルなど）
- コイルやコンデンサだけなら $\varphi=\pm90^\circ$、力率 $0$ で、電流が流れても平均の電力は $0$

$V_\text{e}I_\text{e}$ を**皮相電力**といい、単位を $\mathrm{VA}$（ボルトアンペア）と書いて、平均の電力 $\mathrm{W}$ と区別します。

モーターのように、コイルを含む機器を考えます。目安として、抵抗 $8.0\ \Omega$ とコイル $20\ \mathrm{mH}$ の直列を、実効値 $100\ \mathrm{V}$、$50\ \mathrm{Hz}$ につなぎます（実際のモーターは、回る速さで電流が変わるので、これは形だけのモデルです）。

```python
R_m, L_m = 8.0, 20e-3
f_m = 50.0
w_m = 2 * np.pi * f_m
Z_m = R_m + 1j * w_m * L_m
I_e = V_e / abs(Z_m)
phi = np.angle(Z_m)
print(f"|Z| = {abs(Z_m):.2f} Ω，電流の実効値 {I_e:.2f} A，φ = {np.degrees(phi):.1f} 度，力率 cos φ = {np.cos(phi):.3f}")
print(f"平均の電力 P = Ve Ie cos φ = {V_e * I_e * np.cos(phi):.1f} W（Ie^2 R = {I_e**2 * R_m:.1f} W），皮相電力 {V_e * I_e:.1f} VA")

T_m = 1 / f_m
t = np.linspace(0, 2 * T_m, 2001)
v_t = np.sqrt(2) * V_e * np.cos(w_m * t)
I_t = np.sqrt(2) * I_e * np.cos(w_m * t - phi)
p_t = v_t * I_t
print(f"数値で求めた2周期の平均の電力：{np.trapezoid(p_t, t) / (2 * T_m):.1f} W")

plt.figure(figsize=(8, 3.8))
plt.plot(t * 1e3, p_t, label="瞬間の電力 p = vI")
plt.axhline(np.trapezoid(p_t, t) / (2 * T_m), color="C3", linestyle="--", label="平均の電力")
plt.axhline(0, color="gray", lw=0.8)
plt.xlabel("時刻 t [ms]")
plt.ylabel("電力 [W]")
plt.title("コイルを含む負荷：ときどき電力が負（エネルギーが電源に戻る）")
plt.legend()
plt.show()
```

瞬間の電力は、ときどき負になります。そのあいだは、コイルにたまっていたエネルギーが電源に戻っています。この例の力率は約 $0.79$ で、$773\ \mathrm{W}$ を使うのに、$983\ \mathrm{VA}$ 分（約 $9.8\ \mathrm{A}$）の電流が流れています。力率 $1$ なら $7.7\ \mathrm{A}$ で済むので、余分な電流が、送電線や配線で $RI^2$ のむだな熱を出します（第9回）。そこで、モーターをたくさん使う工場などでは、機器と並列にコンデンサ（進相コンデンサ）をつないで、コイルによる電流の遅れを打ち消し、力率を $1$ に近づけます（例題4）。

### やってみよう

`L_m` を $0$ にすると、力率と、瞬間の電力のグラフはどう変わるでしょうか。`L_m` を $60\ \mathrm{mH}$ にするとどうでしょうか。

## 実例：ラジオの選局

ラジオのアンテナには、いろいろな放送局の電波が同時に届き、それぞれの周波数の小さな起電力が生じています。日本の AM ラジオは、$531\ \mathrm{kHz}$ から $1602\ \mathrm{kHz}$ のあいだに $9\ \mathrm{kHz}$ おきに局の周波数が割り当てられています。その中から1つの局を選ぶのが、コイルとコンデンサの共振です。

簡単なモデルとして、アンテナに生じた起電力が、コイル $L$、コンデンサ $C$、損失を表す抵抗 $R$ の直列回路にかかるとします。コンデンサの電気容量を変えて（昔のラジオの選局のつまみは、向かい合う金属の板の重なりを変える**可変コンデンサ**を回していました）、$f_0$ を聞きたい局に合わせると、その局の起電力にだけ大きな電流が流れ、コンデンサには起電力の $Q$ 倍の電圧が出ます。ほかの局は共振から外れているので、小さくしか響きません。

コイルを $L=300\ \mu\mathrm{H}$（目安の値）として、AM の範囲に合わせるのに要る $C$ と、$1000\ \mathrm{kHz}$ に合わせたときの、$9\ \mathrm{kHz}$ 隣の局の響き方を見ます。

```python
L_r = 300e-6                                       # コイル [H]（目安の値）
for f_station in [531e3, 1000e3, 1602e3]:
    C_need = 1 / ((2 * np.pi * f_station) ** 2 * L_r)
    print(f"{f_station / 1e3:6.0f} kHz に合わせる C = {C_need * 1e12:6.1f} pF，電波の波長 c/f = {c / f_station:5.0f} m")

f_tune = 1000e3
C_r = 1 / ((2 * np.pi * f_tune) ** 2 * L_r)
f_rf = np.linspace(960e3, 1040e3, 2001)
plt.figure(figsize=(7, 4))
for Q_r in [30, 100, 300]:
    R_r = 2 * np.pi * f_tune * L_r / Q_r            # Q = ω0 L / R から R を決める
    resp = R_r / np.abs(Z_series(2 * np.pi * f_rf, R_r, L_r, C_r))     # 共振のときを 1 とした電流の比
    plt.plot(f_rf / 1e3, resp, label=f"Q = {Q_r}（R = {R_r:.1f} Ω，帯域 {f_tune / Q_r / 1e3:.1f} kHz）")
    r_next = R_r / abs(Z_series(2 * np.pi * (f_tune + 9e3), R_r, L_r, C_r))
    print(f"Q = {Q_r:3d}：9 kHz 隣の局の電流は、合わせた局の {r_next:.3f} 倍（電力では {r_next**2:.3f} 倍）")
for df in [-9, 9]:
    plt.axvline(1000 + df, color="gray", linestyle=":")
plt.xlabel("周波数 f [kHz]")
plt.ylabel("電流の比（共振のときを 1）")
plt.ylim(0, 1.4)
plt.title("1000 kHz に合わせたラジオ：点線が 9 kHz 隣の局")
plt.legend(loc="upper center", fontsize=8)
plt.show()
```

結果を読みます。

- $300\ \mu\mathrm{H}$ のコイルなら、可変コンデンサを約 $33\ \mathrm{pF}$ から $300\ \mathrm{pF}$ まで変えると、AM の範囲全体に合わせられます（$f_0\propto1/\sqrt C$ なので、周波数の範囲 $3$ 倍に、$C$ は約 $9$ 倍の範囲が要る）
- AM の電波の波長は数百 m で、ラジオの中の回路（数 cm）よりずっと長いので、集中定数の扱いで十分です
- $Q=100$ でも、$9\ \mathrm{kHz}$ 隣の局は、電流で約半分（電力で約 $1/4$）までしか弱まりません。1段の共振回路だけで隣の局をきれいに分けるのは難しいのです。そのため、実際のラジオ（スーパーヘテロダイン方式）は、選んだ電波をいったん決まった周波数（AM では $455\ \mathrm{kHz}$ が多い）に変換し、そこで何段もの共振回路やフィルタを使って選び分けています

逆に、帯域を狭くしすぎると、放送の音そのもの（$f_0$ のまわりに数 kHz の幅で広がっている）まで削ってしまいます。$Q$ は、大きければよいわけではありません。

このほかにも、共振は身近な所で使われています。第17回で見たスマホのワイヤレス充電は、コイルにコンデンサをつないで共振させ、決まった周波数で効率よく電力を送ります。IH 調理器も、コイルとコンデンサの共振回路で、人の耳に聞こえない $20\ \mathrm{kHz}$ 以上の交流を作っています（周波数は製品で違います）。

## 例題

### 例題1

$L=50\ \mathrm{mH}$ のコイルと、$C=20\ \mu\mathrm{F}$ のコンデンサがあります。(a) $50\ \mathrm{Hz}$ と $60\ \mathrm{Hz}$ のそれぞれで、リアクタンス $\omega L$ と $1/(\omega C)$ を求めましょう。(b) それぞれを1つだけ、実効値 $100\ \mathrm{V}$ のコンセントにつなぐと、電流の実効値はいくらですか（コイルの抵抗は無視します）。東日本から西日本に引っ越すと、それぞれの電流は増えますか、減りますか。(c) $\omega L=1/(\omega C)$ となる周波数を求めましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。周波数が 50 Hz から 60 Hz に上がると、コイルのリアクタンス ωL とコンデンサのリアクタンス 1/(ωC) は、それぞれ何倍になりますか」

### 例題2

AM ラジオの選局の回路を、$L=300\ \mu\mathrm{H}$、損失の抵抗 $R=15\ \Omega$ の直列 RLC とします。(a) $594\ \mathrm{kHz}$ と $1134\ \mathrm{kHz}$ に合わせるための $C$ を求めましょう。(b) それぞれの周波数で、Q 値と帯域 $\Delta f$ を求めましょう。帯域が周波数によらないのはなぜか、式から説明しましょう。(c) $594\ \mathrm{kHz}$ に合わせたとき、$9\ \mathrm{kHz}$ 上の局の電流は、合わせた局の何倍ですか（どちらの局の起電力も同じ大きさとします）。本文の `Z_series` を使いましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。直列 RLC の帯域 Δf = R/(2πL) と、Q = f0/Δf の関係から、R と L が同じで f0 だけが変わると、Q はどう変わりますか」

### 例題3

$L=0.20\ \mathrm{H}$、$C=2.0\ \mu\mathrm{F}$ のコンデンサを $20\ \mathrm{V}$ に充電してから、抵抗 $R$ とコイルにつなぎます（電源なし）。(a) $f_0$ と、臨界減衰の抵抗 $2\sqrt{L/C}$ を求めましょう。(b) 本文の `rlc_rhs` と `solve_ivp` で、$R=50\ \Omega$、$632\ \Omega$、$2000\ \Omega$ のそれぞれについて、$0$ から $30\ \mathrm{ms}$ までのコンデンサの電圧を描き、違いを言葉で言いましょう。(c) $R=50\ \Omega$ のとき、$Q$ 値を求め、電圧の振幅が最初の $1/e$ になるまでの時間 $2L/R$ のあいだに、およそ何回振動するかを、グラフと $Q/\pi$ で比べましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。RLC 回路の減衰振動で、振幅が e^{-γt} で減るとき、γ は R と L でどう書けますか。1/γ を周期で割ると何が分かりますか」

### 例題4

（自分で考えて書く問題）本文のモーターのモデル（$R=8.0\ \Omega$ と $L=20\ \mathrm{mH}$ の直列）を、実効値 $100\ \mathrm{V}$、$50\ \mathrm{Hz}$ につなぎ、さらに、この機器と**並列**にコンデンサ $C$ をつなぎます。(a) 並列につないだ2つの枝を流れる電流のフェーザは、それぞれ $V/Z$ で、電源から出る電流はその和です。$C$ を $0$ から $400\ \mu\mathrm{F}$ まで変えて、電源から出る電流の実効値を描きましょう。(b) 電流が一番小さくなる $C$ と、そのときの力率を求めましょう。式 $C=\dfrac{L}{R^2+(\omega L)^2}$ とも比べましょう。(c) コンデンサをつける前と後で、機器の平均の電力は変わりますか。電源から機器までの配線の抵抗で出る熱は、何倍になりますか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。並列につないだ枝の電流を足すとき、複素数のインピーダンス Z の代わりに 1/Z を使うと、何が足し算になりますか」

## この回のポイント

- 交流は $v=V_0\cos\omega t$ で、実効値は $V_0/\sqrt2$（正弦波のとき。家庭の $100\ \mathrm{V}$ は実効値で、山は約 $141\ \mathrm{V}$）。コイルの電流は電圧より $90^\circ$ 遅れ、コンデンサの電流は $90^\circ$ 進み、リアクタンスは $\omega L$、$1/(\omega C)$。どちらも平均の電力を使わない
- 直列 RLC 回路は $L\,d^2Q/dt^2+R\,dQ/dt+Q/C=v(t)$ で、ばねの振動と同じ形。電源なしでは減衰振動、交流をかけると過渡が $e^{-Rt/(2L)}$ で消えて定常になる。振動を数値で解くときは、オイラー法は粗い刻みで振幅を増やしてしまうので、`solve_ivp` を `rtol` を小さくして使う
- 定常はフェーザで $\hat I=V_0/Z$、$Z=R+i(\omega L-1/(\omega C))$。共振周波数 $f_0=1/(2\pi\sqrt{LC})$、$Q=\omega_0L/R=f_0/\Delta f$、共振のときコンデンサの電圧は電源の $Q$ 倍。平均の電力は $V_\text{e}I_\text{e}\cos\varphi$ で、ラジオの選局や力率の改善に使われる

## 解答

### 例題1の解答

```python
L1, C1, V1_e = 50e-3, 20e-6, 100.0
for f in [50.0, 60.0]:
    w = 2 * np.pi * f
    X_L, X_C = w * L1, 1 / (w * C1)
    print(f"(a)(b) {f:.0f} Hz：ωL = {X_L:6.2f} Ω（電流 {V1_e / X_L:.3f} A），1/(ωC) = {X_C:6.1f} Ω（電流 {V1_e / X_C:.3f} A）")
print(f"(c) f = 1/(2π√(LC)) = {1 / (2 * np.pi * np.sqrt(L1 * C1)):.1f} Hz")
```

(a) $50\ \mathrm{Hz}$ では $\omega L\approx15.7\ \Omega$、$1/(\omega C)\approx159\ \Omega$、$60\ \mathrm{Hz}$ では $\omega L\approx18.8\ \Omega$、$1/(\omega C)\approx133\ \Omega$ です。(b) コイルの電流は $50\ \mathrm{Hz}$ で約 $6.37\ \mathrm{A}$、$60\ \mathrm{Hz}$ で約 $5.31\ \mathrm{A}$（$5/6$ 倍に減る）、コンデンサの電流は約 $0.628\ \mathrm{A}$ と約 $0.754\ \mathrm{A}$（$1.2$ 倍に増える）です。(c) $f=1/(2\pi\sqrt{LC})\approx159\ \mathrm{Hz}$ です（$LC=10^{-6}\ \mathrm{s^2}$ で、本文の例と同じ値なので、同じ周波数になります）。

### 例題2の解答

```python
L2, R2 = 300e-6, 15.0
C2 = {}
for f in [594e3, 1134e3]:
    w0 = 2 * np.pi * f
    C2[f] = 1 / (w0**2 * L2)
    print(f"(a)(b) {f / 1e3:.0f} kHz：C = {C2[f] * 1e12:.1f} pF，Q = ω0 L/R = {w0 * L2 / R2:.1f}，帯域 Δf = {R2 / (2 * np.pi * L2) / 1e3:.2f} kHz")

f_t = 594e3
Z_on = Z_series(2 * np.pi * f_t, R2, L2, C2[f_t])
Z_next = Z_series(2 * np.pi * (f_t + 9e3), R2, L2, C2[f_t])
print(f"(c) 9 kHz 上の局の電流 / 合わせた局の電流 = {abs(Z_on) / abs(Z_next):.3f}")
```

(a) $594\ \mathrm{kHz}$ では約 $239\ \mathrm{pF}$、$1134\ \mathrm{kHz}$ では約 $65.7\ \mathrm{pF}$ です。(b) $Q$ は約 $75$ と約 $143$ で、帯域はどちらも約 $7.96\ \mathrm{kHz}$ です。直列 RLC の帯域は $\Delta f=R/(2\pi L)$ で、$C$（つまり $f_0$）を含まないので、$R$ と $L$ が同じなら、どの局に合わせても同じです。その代わり $Q=f_0/\Delta f$ は $f_0$ に比例して大きくなります。(c) 約 $0.41$ 倍です。$\Delta f/2\approx4\ \mathrm{kHz}$ より遠く離れているので、半分以下に弱まりますが、ゼロにはなりません。

### 例題3の解答

```python
L3, C3, V3 = 0.20, 2.0e-6, 20.0
f0_3 = 1 / (2 * np.pi * np.sqrt(L3 * C3))
R_crit3 = 2 * np.sqrt(L3 / C3)
print(f"(a) f0 = {f0_3:.1f} Hz（周期 {1 / f0_3 * 1e3:.2f} ms），臨界減衰の R = {R_crit3:.0f} Ω")

t3 = np.linspace(0, 0.030, 3001)
plt.figure(figsize=(7, 4))
for R in [50.0, 632.0, 2000.0]:
    s3 = solve_ivp(rlc_rhs, (0, 0.030), [C3 * V3, 0.0], args=(R, L3, C3, no_source), t_eval=t3, rtol=1e-9, atol=1e-12)
    plt.plot(s3.t * 1e3, s3.y[0] / C3, label=f"R = {R:.0f} Ω")
plt.axhline(V3 / np.e, color="gray", linestyle=":", label="20 V / e")
plt.xlabel("時刻 t [ms]")
plt.ylabel("コンデンサの電圧 [V]")
plt.legend()
plt.show()

R = 50.0
Q3 = 2 * np.pi * f0_3 * L3 / R
print(f"(c) Q = {Q3:.2f}，2L/R = {2 * L3 / R * 1e3:.1f} ms，その間の振動の回数 ≈ (2L/R) × f0 = {2 * L3 / R * f0_3:.2f}，Q/π = {Q3 / np.pi:.2f}")
```

(a) $f_0\approx252\ \mathrm{Hz}$（周期約 $3.97\ \mathrm{ms}$）、臨界減衰の抵抗は約 $632\ \Omega$ です。(b) $R=50\ \Omega$ では振動しながら弱まり、$632\ \Omega$ では振動せずに一番速く $0$ に近づき、$2000\ \Omega$ では振動せずに、もっとゆっくり $0$ に近づきます（抵抗が大きすぎると、電流が流れにくく、かえって放電が遅くなります）。(c) $Q\approx6.3$、$2L/R=8\ \mathrm{ms}$ のあいだに約 $2.0$ 回振動し、$Q/\pi\approx2.0$ と合います。

### 例題4の解答

```python
R4, L4, V4_e, f4 = 8.0, 20e-3, 100.0, 50.0
w4 = 2 * np.pi * f4
Z_RL = R4 + 1j * w4 * L4
C_arr = np.linspace(0, 400e-6, 4001)
I_total = np.abs(V4_e / Z_RL + V4_e * 1j * w4 * C_arr)      # 2つの枝の電流（実効値のフェーザ）の和の大きさ

plt.figure(figsize=(6, 4))
plt.plot(C_arr * 1e6, I_total)
plt.xlabel("並列のコンデンサ C [μF]")
plt.ylabel("電源から出る電流の実効値 [A]")
plt.title("力率の改善：電流が一番小さくなる C がある")
plt.show()

k = np.argmin(I_total)
C_best = C_arr[k]
I_load = V4_e / Z_RL
print(f"(b) 電流が一番小さい C = {C_best * 1e6:.1f} μF（式 L/(R^2+(ωL)^2) = {L4 / (R4**2 + (w4 * L4) ** 2) * 1e6:.1f} μF）")
I_src = V4_e / Z_RL + V4_e * 1j * w4 * C_best
print(f"    そのときの電流 {abs(I_src):.3f} A，電源から見た力率 cos φ = {np.cos(np.angle(I_src)):.4f}")
print(f"(c) 機器の平均の電力：前 {abs(I_load)**2 * R4:.1f} W，後 {abs(I_load)**2 * R4:.1f} W（機器の電流は変わらない）")
print(f"    配線を流れる電流：前 {abs(I_load):.2f} A，後 {abs(I_src):.2f} A，配線の熱は {(abs(I_src) / abs(I_load))**2:.3f} 倍")
```

(a) 電源から出る電流は、$C=0$ の約 $9.83\ \mathrm{A}$ から、$C$ を増やすと減り、ある所で一番小さくなってから、また増えます（コンデンサの電流が大きくなりすぎると、今度は電流が進みすぎるため）。(b) 一番小さいのは $C\approx193\ \mu\mathrm{F}$ で、式の値と合います。このとき、電源から見た力率はほぼ $1$、電流は約 $7.73\ \mathrm{A}$ です。式は、2つの枝の電流の虚部が打ち消し合う条件 $\omega C=\mathrm{Im}\left[-1/Z_{RL}\right]=\dfrac{\omega L}{R^2+(\omega L)^2}$ から出ます。(c) 機器には同じ $100\ \mathrm{V}$ がかかっているので、機器の電流も電力（約 $773\ \mathrm{W}$）も変わりません。コンデンサは平均の電力を使わないので、電源が出す平均の電力も同じです。配線を流れる電流が $9.83\ \mathrm{A}$ から $7.73\ \mathrm{A}$ に減るので、配線の熱は約 $0.62$ 倍になります。

次の回：第19回「電場が変わっても磁場ができる（変位電流）と、マクスウェル方程式（積分の形）」
