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

# 教材10「宇宙と星」第12回　フリードマン方程式を数値で解く：宇宙の年齢と、膨らみ続けるか縮むか（数学：微分方程式を少しずつ解く）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/10_universe/12_solving_friedmann.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

**この回でできるようになること**

- 微分方程式を「今の値と変わる速さから、少し先の値を出す」ことのくり返し（オイラー法）で解くコードを自分で書き、刻みを細かくすると答えがどう変わるかを確かめられる
- 物だけの宇宙のフリードマン方程式を `solve_ivp` で解き、$\Omega_\mathrm{m} = 1$ で $a \propto t^{2/3}$ と合うこと、$\Omega_\mathrm{m} > 1$ で膨らんで止まって縮むこと、$\Omega_\mathrm{m} < 1$ で膨らみ続けることを図で示せる。止まって縮む所では、$\dot a$ の式ではなく加速度の式（2階の式）を使う理由を言える
- 物だけの宇宙の年齢を出し、空間が平らなら $2/(3H_0) \approx 97$ 億年で、いちばん古い星より若くなってしまう食い違いを説明できる

**先に済ませておく回**：第11回「膨らむ宇宙の式を、膨らむ球の中の物のエネルギーの保存から出す（フリードマン方程式）」（スケール因子 $a$、$H = \dot a/a$、$\Omega_\mathrm{m}$、$\rho \propto a^{-3}$、加速度の式 $\ddot a/a = -(4\pi G/3)\rho$）。第9回「遠ざかる銀河：赤方偏移とハッブルの法則（遠くの銀河までの距離を測る物差し）」（ハッブル時間 $1/H_0$）。微分方程式を数値で解くことは教材1 第1部 第10回「微分方程式をコンピュータで少しずつ解く（オイラー法）」、教材2 第1部 第6回「運動方程式をコンピュータで解く」でも扱いますが、この回だけで読めるように説明します

```python
# 先頭のセル：グラフで日本語を使うための準備
!pip install -q matplotlib-fontja
```

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib_fontja  # 日本語をグラフに出すため
import scipy.constants as const  # 万有引力定数・パーセク・1 年の長さなど（CODATA の値）
import sympy as sp  # 式変形をコードで確かめるため
from scipy.integrate import solve_ivp, quad  # 微分方程式を数値で解く関数、積分を数値で計算する関数
from scipy.optimize import brentq  # 式 = 0 となる値を探す関数（例題で使う）

G = const.G                # 万有引力定数 [N m^2 kg^-2]
pc = const.parsec          # 1 パーセク [m]
Mpc = 1e6 * pc             # 1 メガパーセク [m]
year = const.Julian_year   # 1 年 = 365.25 日 [s]


def H_si(H0_kms_Mpc):
    """ハッブル定数を km/s/Mpc から 1/s に直す（第9回・第11回と同じ直し方）"""
    return H0_kms_Mpc * 1e3 / Mpc


H0_kms_Mpc = 67.4                          # プランク衛星の 2018 年の結果（第9回・第11回と同じ）
t_H = 1 / H_si(H0_kms_Mpc) / year / 1e8    # ハッブル時間 1/H0 [億年]
print(f"H0 = {H0_kms_Mpc} km/s/Mpc のとき、ハッブル時間 1/H0 = {t_H:.1f} 億年")
```

## 解く式を、時間を $1/H_0$ で測って書く

### 物だけの宇宙のフリードマン方程式

第11回「膨らむ宇宙の式を、膨らむ球の中の物のエネルギーの保存から出す（フリードマン方程式）」で、物（ふつうの物質とダークマター）だけの宇宙では、スケール因子 $a(t)$（今 $a = 1$）が

$$
\left(\frac{\dot a}{a}\right)^2 = H_0^2\left(\frac{\Omega_\mathrm{m}}{a^3} + \frac{1 - \Omega_\mathrm{m}}{a^2}\right)
$$

に従うことを出しました。$H_0$ は今のハッブル定数、$\Omega_\mathrm{m}$ は今の物の密度が臨界密度の何倍かを表す数です。第11回では、$\Omega_\mathrm{m} = 1$ のときだけ手で解いて $a \propto t^{2/3}$ を出し、ほかの $\Omega_\mathrm{m}$ では「膨らみ続けるか、止まって縮むか」を、$\dot a^2$ のグラフから読むところまででした。この回は、この式を **時間を追って解き**、$a(t)$ の形と宇宙の年齢を出します。

### 時間を $1/H_0$ で測る

$H_0$ は [1/s] の量なので、$1/H_0$ は時間です（**ハッブル時間**。第9回）。上で計算したとおり、$H_0 = 67.4$ km/s/Mpc なら約 145 億年です。時間を秒ではなく、この $1/H_0$ を 1 とした単位で測ることにして、

$$
\tau = H_0\, t
$$

と書きます（$\tau$ はギリシャ文字のタウ）。$\tau = 1$ は 145 億年、$\tau = 0.1$ は 14.5 億年です。$dt = d\tau/H_0$ なので $\dot a = da/dt = H_0\, da/d\tau$ で、上の式に $a^2$ をかけて $H_0^2$ で割ると

$$
\left(\frac{da}{d\tau}\right)^2 = \frac{\Omega_\mathrm{m}}{a} + (1 - \Omega_\mathrm{m})
$$

になります。$a$ も $\tau$ も単位の無い数なので、両辺とも単位の無い数で、そろっています。$H_0$ が式から消え、残る数は $\Omega_\mathrm{m}$ だけになりました。$H_0$ は、最後に $\tau$ を年に直すときにだけ使います。

こうすると、コンピュータの中の数が 1 くらいの大きさにそろい（秒で測ると $10^{17}$ ほどの数になる）、どの $H_0$ にも同じ計算が使えます。$\tau$ の結果に 145 億年をかければ、年になります。

膨らんでいる間は $da/d\tau > 0$ なので、

$$
\frac{da}{d\tau} = \sqrt{\frac{\Omega_\mathrm{m}}{a} + 1 - \Omega_\mathrm{m}}
$$

です。これは「今の $a$ が分かれば、$a$ が変わる速さが分かる」という形の式で、**1階の微分方程式** といいます（1階は、1回の微分だけが入っていること）。

## 微分方程式を少しずつ解く：オイラー法

### 考え方

$a$ が変わる速さ $da/d\tau$ が分かっていれば、短い時間 $\Delta\tau$ の後の $a$ は、

$$
a(\tau + \Delta\tau) \approx a(\tau) + \frac{da}{d\tau}\,\Delta\tau
$$

と見積もれます。車の速さが時速 60 km なら、1 分後には 1 km 先にいる、という見積もりと同じです。その間に速さが変わる分は無視しているので近似ですが、$\Delta\tau$ を小さくすれば正しい答えに近づきます。この「少し進める」をくり返して $a$ を追っていくのが **オイラー法** です（18 世紀の、スイス生まれの数学者オイラーの名前から）。$\Delta\tau$ を **刻み** といいます。

数で1回やってみます。下の $\Omega_\mathrm{m} = 1$ の場合、速さの式は $da/d\tau = 1/\sqrt{a}$ です。今 $a = 1$ なので速さは $1/\sqrt{1} = 1$、刻み $\Delta\tau = 0.1$ なら 1 歩目で $a = 1 + 1 \times 0.1 = 1.1$ です。2 歩目は、新しい $a = 1.1$ で速さを計算し直して $1/\sqrt{1.1} \approx 0.953$、$a = 1.1 + 0.953 \times 0.1 \approx 1.195$ です。「今の $a$ から速さを出す → 刻みの分だけ進める」を、コンピュータにくり返させます。

### $\Omega_\mathrm{m} = 1$ で、答えの分かっている場合と比べる

$\Omega_\mathrm{m} = 1$ なら、式は $da/d\tau = a^{-1/2}$ です。第11回で出した $a \propto t^{2/3}$ を、今 $a = 1$、$da/d\tau = 1$ となるように $\tau$（今を $\tau = 0$）で書くと

$$
a(\tau) = \left(1 + \frac{3}{2}\tau\right)^{2/3}
$$

です（$\tau = 0$ で $a = 1$。微分すると $(2/3)(3/2)(1 + 3\tau/2)^{-1/3}$ で、$\tau = 0$ では 1、どの $\tau$ でも $a^{-1/2}$ に等しい）。今から $\tau = 1$（145 億年後）まで、オイラー法で進めて、この答えと比べます。

```python
def euler_future(Om, dtau, tau_end):
    """物だけの宇宙を、今（a = 1）から未来へオイラー法で進める（1階の式）"""
    n_steps = int(round(tau_end / dtau))
    taus = [0.0]
    a_list = [1.0]
    a = 1.0
    for i in range(n_steps):
        dadtau = np.sqrt(Om / a + 1 - Om)   # 今の a で、a が変わる速さ
        a = a + dadtau * dtau                # 少し先の a
        taus.append((i + 1) * dtau)
        a_list.append(a)
    return np.array(taus), np.array(a_list)


def a_exact_EdS(tau):
    """Ω_m = 1 のときの答え（今を τ = 0、a = 1）"""
    return (1 + 1.5 * tau) ** (2 / 3)


print("刻み Δτ     τ = 1 での a（オイラー法）   答え        ずれ")
for dtau in [0.2, 0.1, 0.01, 0.001]:
    taus, a_num = euler_future(1.0, dtau, 1.0)
    print(f"{dtau:7.3f}      {a_num[-1]:.6f}               {a_exact_EdS(1.0):.6f}    {a_num[-1] - a_exact_EdS(1.0):.2e}")

tau_fine = np.linspace(0, 1, 200)
plt.plot(tau_fine * t_H, a_exact_EdS(tau_fine), "k-", label="答え $(1 + 3\\tau/2)^{2/3}$")
for dtau in [0.2, 0.1]:
    taus, a_num = euler_future(1.0, dtau, 1.0)
    plt.plot(taus * t_H, a_num, "o--", label=f"オイラー法（刻み Δτ = {dtau}）")
plt.xlabel("今からの時間 [億年]")
plt.ylabel("スケール因子 a（今 = 1）")
plt.title("物だけで Ω_m = 1 の宇宙を、今から未来へ少しずつ進める")
plt.grid(True)
plt.legend()
plt.show()
```

結果を読みます。オイラー法の点は、どれも答えの曲線より少し上にずれています。膨らむ速さ $da/d\tau = a^{-1/2}$ は $a$ が大きくなるほど落ちるのに、各区間の初めの（大きめの）速さのまま進めてしまうからです。刻みを 1/10 にすると、ずれもおよそ 1/10 になります。ずれが刻みに比例して減るのが、オイラー法の特徴です。答えを知らないときも、**刻みを変えて、答えが変わらなくなるか** を見れば、どれくらい信用できるかが分かります。

### やってみよう

`euler_future` で `Om` を 0.3 にして、`tau_end` を 3（約 435 億年後）まで進めましょう。刻みを 0.1 と 0.01 で比べて、答えがどれくらい変わるか見ましょう。

## 過去へ戻って宇宙の年齢を出す

### 今から $a = 0$ まで戻る

オイラー法は、刻みを負にすれば過去へも進めます。今（$a = 1$）から $a$ が 0 になるまで戻れば、その時間が宇宙の年齢（$a = 0$ の始まりから今までの時間）です。ここでの「宇宙の始まり」は、この式をそのまま昔へ伸ばしたときに $a$ が 0 になる時刻のことです。とても昔の宇宙で、この式（物だけ）がそのまま使えるわけではありませんが、そのころにかかる時間はとても短いので、年齢の計算にはほとんど効きません（下の「ダークエネルギーを入れると」で、光を入れた場合と比べて確かめます）。

```python
def euler_age(Om, dtau):
    """今（a = 1）から過去へオイラー法で戻り、a が 0 以下になるまでの時間（τ の単位）を返す"""
    a = 1.0
    n = 0
    while a > 0:
        dadtau = np.sqrt(Om / a + 1 - Om)
        a = a - dadtau * dtau    # 過去へ戻るので、引く
        n += 1
    return n * dtau


print("刻み Δτ      年齢（τ の単位）   年齢 [億年]     2/3 とのずれ")
for dtau in [0.1, 0.01, 0.001, 0.0001]:
    age = euler_age(1.0, dtau)
    print(f"{dtau:8.4f}      {age:.4f}           {age * t_H:6.1f}        {age - 2 / 3:+.4f}")
print(f"答え：2/(3H0) = {2 / 3 * t_H:.1f} 億年")
```

結果を読みます。刻みを細かくするほど、年齢は $\tau = 2/3$、つまり $2/(3H_0) \approx 97$ 億年に近づきます。第11回で手で出した、物だけで $\Omega_\mathrm{m} = 1$ の宇宙の年齢です。刻みを細かくするほど、ずれは刻みにおおむね比例して小さくなります。

昔へ戻るほど、$da/d\tau = a^{-1/2}$ は大きくなり、$a = 0$ の近くでは限りなく大きくなります。過去へ戻る1歩ごとに、その歩の初めの（小さめの）速さを使うので、$a$ の減り方が実際より遅くなり、年齢は長めに出ます（ずれが正）。$a = 0$ の近くでは速さが急に変わるので、このずれが特に大きくなります。また、最後の1歩では $a$ が 0 を飛び越して負になって止まるので、その分（刻み1つ分以下）もずれに入ります。

### やってみよう

`euler_age` の `Om` を 0.3 と 2 に変えて、刻み 0.0001 で年齢を求めましょう。同じ $H_0$ でも、物が多い宇宙ほど年齢は短くなるでしょうか、長くなるでしょうか。

## 止まって縮む宇宙では、1階の式が詰まる

### $\Omega_\mathrm{m} = 2$ を未来へ進めると

第11回で見たように、$\Omega_\mathrm{m} > 1$ の宇宙は $a_\mathrm{max} = \Omega_\mathrm{m}/(\Omega_\mathrm{m} - 1)$ で膨張が止まり、その後は縮みます。$\Omega_\mathrm{m} = 2$ なら $a_\mathrm{max} = 2$ です。同じオイラー法で未来へ進めてみます。$a$ が $a_\mathrm{max}$ を少しでも越えると、ルートの中が負になって計算が止まる（`nan` という「数でない」値になる）ので、ルートの中が負のときは 0 とします。

```python
def euler_future_clip(Om, dtau, tau_end):
    """1階の式をオイラー法で進める。ルートの中が負なら 0 とする"""
    n_steps = int(round(tau_end / dtau))
    a = 1.0
    a_list = [a]
    for i in range(n_steps):
        dadtau = np.sqrt(max(Om / a + 1 - Om, 0.0))
        a = a + dadtau * dtau
        a_list.append(a)
    return np.arange(n_steps + 1) * dtau, np.array(a_list)


taus, a_num = euler_future_clip(2.0, 0.01, 5.0)
plt.plot(taus * t_H, a_num)
plt.axhline(2.0, color="gray", ls=":", label="$a_{max}$ = 2")
plt.xlabel("今からの時間 [億年]")
plt.ylabel("スケール因子 a（今 = 1）")
plt.title("Ω_m = 2 を、1階の式でオイラー法で進めると、止まったまま動かない")
plt.grid(True)
plt.legend()
plt.show()
print(f"{taus[-1] * t_H:.0f} 億年後の a = {a_num[-1]:.5f}")
```

$a$ は 2 に近づいたまま、いつまでたっても縮みません。これは刻みのせいではなく、**1階の式そのものの限界** です。

- 1階の式に入っているのは $(da/d\tau)^2$ で、そのルートの符号（膨らむ $+$ か、縮む $-$ か）は、私たちが手で決めています。止まった後に $-$ に切りかえることを、式は教えてくれません
- しかも、$a = a_\mathrm{max}$ のままずっと止まっている $a(\tau)$ も、$(da/d\tau)^2 = 0$ なので、1階の式を満たしてしまいます。止まった点から先の答えが1つに決まらないので、計算はそこで動けなくなります

ボールを真上に投げ上げたときを考えると分かりやすいです。いちばん上で速さは 0 になりますが、そこで止まったままにならないのは、**重力による加速度** が働き続けて、速さを下向きにするからです。速さの大きさだけを表す式（エネルギーの保存）からは、このことが読み取れません。加速度の式（運動方程式）を使えば、止まった所でも「次は下向きに動き出す」ことが自然に出てきます。

## 加速度の式（2階の式）を使う

### 宇宙の加速度の式

第11回で、運動方程式から $\ddot a / a = -(4\pi G/3)\rho$ を出しました（$\ddot a$ は $a$ の時間の2回微分で、膨らむ速さの変わり方、つまり加速度）。物の密度 $\rho = \Omega_\mathrm{m}\,\rho_\mathrm{c0}/a^3$（$\rho_\mathrm{c0} = 3H_0^2/(8\pi G)$ は今の臨界密度）を入れると $\ddot a = -\dfrac{1}{2}\Omega_\mathrm{m} H_0^2/a^2$ で、時間を $\tau$ で測ると（$\ddot a = H_0^2\, d^2a/d\tau^2$）

$$
\frac{d^2 a}{d\tau^2} = -\frac{\Omega_\mathrm{m}}{2a^2}
$$

です。右辺はいつも負で、物の重力は膨張にいつもブレーキをかけます。速さ $da/d\tau$ が 0 になった所でも加速度は負のままなので、速さは負になり、縮みに転じます。

この式は、1階の式を $\tau$ で微分しても出てきます。SymPy で確かめます。

```python
tau_s = sp.symbols("tau")
Om_s = sp.symbols("Omega_m", positive=True)
a_f = sp.Function("a")(tau_s)

first_order = sp.diff(a_f, tau_s) ** 2 - (Om_s / a_f + 1 - Om_s)   # 1階の式（= 0）
d_first = sp.diff(first_order, tau_s)                               # 両辺を τ で微分
second = sp.solve(d_first, sp.diff(a_f, tau_s, 2))[0]               # d²a/dτ² について解く
print("d²a/dτ² =", sp.simplify(second))
```

両辺を微分すると $2\,\dfrac{da}{d\tau}\dfrac{d^2a}{d\tau^2} = -\dfrac{\Omega_\mathrm{m}}{a^2}\dfrac{da}{d\tau}$ で、$da/d\tau$ で割ると上の式です（$da/d\tau = 0$ の所では割れませんが、加速度の式は運動方程式から直接出るので、そこでも成り立ちます）。

逆に、2階の式は1階の式より多くのこと（止まった後の向き）を知っています。1階の式の右辺 $(1 - \Omega_\mathrm{m})$ の分は、2階の式を解くときには **今の速さ** $da/d\tau = 1$（今の膨らむ速さが $H_0$）として入ります。物の位置と速さを決めれば、運動方程式で先が決まる、というのと同じです。

### 速さも一緒に追う

2階の式は、速さ $v = da/d\tau$ を一緒に追えば、1階の式2本の組になります。

$$
\frac{da}{d\tau} = v, \qquad \frac{dv}{d\tau} = -\frac{\Omega_\mathrm{m}}{2a^2}
$$

オイラー法なら、$a$ と $v$ を同時に少しずつ進めます。今（$\tau = 0$）の値は $a = 1$、$v = 1$ です。

```python
def euler_2nd(Om, dtau, tau_end):
    """2階の式を、a と v = da/dτ の組にしてオイラー法で進める"""
    n_steps = int(round(tau_end / dtau))
    a, v = 1.0, 1.0
    a_list = [a]
    for i in range(n_steps):
        acc = -Om / (2 * a**2)               # 今の a での加速度
        a, v = a + v * dtau, v + acc * dtau  # 今の値から、同時に少し先へ
        a_list.append(a)
        if a <= 0.01:                        # つぶれる直前で止める
            break
    return np.arange(len(a_list)) * dtau, np.array(a_list)


for dtau in [0.05, 0.01, 0.001]:
    taus, a_num = euler_2nd(2.0, dtau, 7.0)
    plt.plot(taus * t_H, a_num, label=f"オイラー法（刻み Δτ = {dtau}）")
    print(f"刻み {dtau}：いちばん大きい a = {a_num.max():.4f}、a が 0.01 になる時刻 {taus[-1] * t_H:.0f} 億年後")
plt.axhline(2.0, color="gray", ls=":", label="$a_{max}$ = 2（第11回）")
plt.xlabel("今からの時間 [億年]")
plt.ylabel("スケール因子 a（今 = 1）")
plt.title("Ω_m = 2：加速度の式で解くと、止まった後に縮む")
plt.grid(True)
plt.legend()
plt.show()
```

今度は、$a$ が 2 くらいまで膨らんで止まり、その後縮んでいきます。刻みが粗いと、いちばん大きい $a$ が 2 からずれ、縮み終わる時刻もずれますが、刻みを細かくすると $a_\mathrm{max} = 2$ に近づきます。

## `solve_ivp` で解く

### 使い方

オイラー法は考え方が分かりやすい反面、精度を上げるには刻みをとても細かくする必要があります。SciPy の `solve_ivp` は、もっと工夫したやり方（ルンゲ・クッタ法という、1歩の中で何か所かの傾きを調べて平均する方法）で、刻みの大きさも自動で調整しながら解いてくれます。

```text
solve_ivp(関数, [始めの τ, 終わりの τ], [始めの a, 始めの v], args=(Ω_m,), rtol=..., atol=..., events=...)
```

- 関数：`f(tau, y, Om)` の形で、`y = [a, v]` を受け取り、`[da/dτ, dv/dτ]` を返す
- 終わりの τ を始めの τ より小さくすると、過去へ解く
- `rtol`, `atol`：許す誤差の大きさ（割合と絶対の大きさ）。小さいほど正確で、時間がかかる
- `events`：「この関数が 0 になったら知らせる（止める）」という関数。ここでは $a$ が小さくなったら止めるのに使う。関数に `.terminal = True`（そこで止める）という印を付ける

結果の `sol.t` に $\tau$ の値、`sol.y[0]` に $a$、`sol.y[1]` に $v$ が入ります。`sol.t_events[0]` に、`events` の関数が 0 になった $\tau$ が入ります。`dense_output=True` を付けると、`sol.sol(τ の配列)` で、途中の好きな $\tau$ での値を出せます（グラフを滑らかに描くため）。

```python
a_small = 1e-4   # a がこれより小さくなったら「始まり（またはつぶれる時）」とみなす


def friedmann_rhs(tau, y, Om):
    """物だけの宇宙：y = [a, v]、v = da/dτ。加速度の式（2階の式）"""
    a, v = y
    return [v, -Om / (2 * a**2)]


def hit_small_a(tau, y, Om):
    """a が a_small になったら 0 になる関数"""
    return y[0] - a_small


hit_small_a.terminal = True   # 0 になったら、そこで計算を止める


def solve_universe(Om, tau_past=-3.0, tau_future=8.0, rtol=1e-10):
    """今（τ = 0、a = 1、v = 1）から、過去と未来へ解く"""
    past = solve_ivp(friedmann_rhs, [0, tau_past], [1.0, 1.0], args=(Om,),
                     events=hit_small_a, rtol=rtol, atol=1e-12, dense_output=True)
    future = solve_ivp(friedmann_rhs, [0, tau_future], [1.0, 1.0], args=(Om,),
                       events=hit_small_a, rtol=rtol, atol=1e-12, dense_output=True)
    return past, future


past, future = solve_universe(1.0)
age_tau = -past.t_events[0][0]
print(f"Ω_m = 1：年齢 τ = {age_tau:.8f}（答え 2/3 = {2 / 3:.8f}）、{age_tau * t_H:.2f} 億年")
tau_check = np.array([-0.5, -0.2, 0.5, 1.0, 3.0])
for tc in tau_check:
    sol = past if tc < 0 else future
    print(f"τ = {tc:5.1f}：solve_ivp の a = {sol.sol(tc)[0]:.8f}、答え {a_exact_EdS(tc):.8f}")
```

$a$ が $10^{-4}$ になった所で止めているので、本当の $a = 0$ までの分が抜けています。その時間は、$a \propto \tau^{2/3}$ から $\tau \approx \dfrac{2}{3}a^{3/2} \approx 7 \times 10^{-7}$（約 1 万年）で、年齢（約 97 億年）に比べて無視できます。途中の $a$ は答えと 8 桁ほど合い、年齢の $2/3$ とのずれ（約 $-7 \times 10^{-7}$）は、ちょうどこの止めた分です。

### 許す誤差を変えて確かめる

`solve_ivp` でも、答えを鵜呑みにせず、許す誤差 `rtol` を変えて結果が変わらないかを見ます。

```python
for rtol in [1e-3, 1e-6, 1e-10]:
    past, future = solve_universe(1.0, rtol=rtol)
    age_tau = -past.t_events[0][0]
    print(f"rtol = {rtol:.0e}：年齢 τ = {age_tau:.8f}（2/3 とのずれ {age_tau - 2 / 3:+.1e}）、計算した点の数 {len(past.t)}")
```

`rtol` を `1e-3` から `1e-6` に小さくすると、計算する点は増え、ずれは小さくなります。`1e-6` より先でずれが変わらないのは、残りのずれ（約 $-7 \times 10^{-7}$）が、上で見た $a = 10^{-4}$ で止めた分だからです。このように、刻みや許す誤差を変えたときに **何で答えが決まっているか** を見分けることも大切です。オイラー法で刻み 0.0001（約 7000 歩）のずれ（約 $2 \times 10^{-4}$）より、ずっと正確です。

## 3つの宇宙を比べる

### $\Omega_\mathrm{m} = 0.3$、$1$、$2$

今の $a = 1$ と今の膨らむ速さ $H_0$ は同じで、物の量だけが違う3つの宇宙を、過去と未来へ解いて並べます。

```python
fig, ax = plt.subplots(figsize=(9, 5))
results = {}
for Om, color in [(0.3, "tab:blue"), (1.0, "tab:green"), (2.0, "tab:red")]:
    past, future = solve_universe(Om)
    tau_start = past.t_events[0][0]                     # a が始まりの値になった τ（負）
    tau_end = future.t_events[0][0] if len(future.t_events[0]) > 0 else future.t[-1]
    tp = np.linspace(tau_start, 0, 300)
    tf = np.linspace(0, tau_end, 600)
    ax.plot(tp * t_H, past.sol(tp)[0], color=color, label=f"$\\Omega_m$ = {Om}")
    ax.plot(tf * t_H, future.sol(tf)[0], color=color)
    results[Om] = (past, future)
    print(f"Ω_m = {Om}：年齢 {-tau_start:.4f} / H0 = {-tau_start * t_H:.0f} 億年", end="")
    if len(future.t_events[0]) > 0:
        print(f"、今から {tau_end * t_H:.0f} 億年後につぶれる")
    else:
        print("、膨らみ続ける")
ax.plot(0, 1, "ko")
ax.annotate("今（a = 1、膨らむ速さ H0 はどれも同じ）", (0, 1), (50, 0.3), arrowprops=dict(arrowstyle="->"))
ax.axvline(0, color="gray", lw=1)
ax.set_xlabel("今からの時間 [億年]（$H_0$ = 67.4 km/s/Mpc）")
ax.set_ylabel("スケール因子 a（今 = 1）")
ax.set_title("物だけの宇宙：Ω_m で、膨らみ続けるか、止まって縮むかが分かれる")
ax.set_xlim(-200, 1000)
ax.set_ylim(0, 6)
ax.grid(True)
ax.legend()
plt.show()
```

結果を読みます。

- 3本とも、今（黒い点）で同じ傾き（膨らむ速さ $H_0$）で接しています。違うのは、物の重力のブレーキの強さです
- $\Omega_\mathrm{m} = 0.3$（青）：膨らみ続けます。ブレーキが弱いので、遠い未来には膨らむ速さ $da/d\tau$ が $\sqrt{1 - \Omega_\mathrm{m}} \approx 0.84$ に近づき、ほぼ直線になります
- $\Omega_\mathrm{m} = 1$（緑）：膨らみ続けますが、速さは 0 に近づいていきます（$a \propto t^{2/3}$）
- $\Omega_\mathrm{m} = 2$（赤）：今から 370 億年ほど後に $a = 2$ で止まり、その後縮んで、今から 830 億年ほど後に $a = 0$ に戻ります（第11回の $a_\mathrm{max} = \Omega_\mathrm{m}/(\Omega_\mathrm{m} - 1) = 2$）
- 過去の側：線が $a = 0$ に届く時刻（左端）が、宇宙の始まりです。物が多いほどブレーキが強く、昔は今よりずっと速く膨らんでいたことになるので、始まりは今に近く（年齢が短く）なります。$\Omega_\mathrm{m} = 0.3$ で約 117 億年、$1$ で約 97 億年、$2$ で約 83 億年です

### 答え合わせ：$\Omega_\mathrm{m} > 1$ の式

$\Omega_\mathrm{m} > 1$ の物だけの宇宙には、角度のような数 $\theta$ を使って書ける答えがあることが知られています（ここでは結果だけ使います）。

$$
a = \frac{\Omega_\mathrm{m}}{2(\Omega_\mathrm{m} - 1)}(1 - \cos\theta), \qquad
\tau_\mathrm{BB} = H_0 t = \frac{\Omega_\mathrm{m}}{2(\Omega_\mathrm{m} - 1)^{3/2}}(\theta - \sin\theta)
$$

$\tau_\mathrm{BB}$ は始まり（$\theta = 0$、$a = 0$）から測った時間です。$\theta$ が 0 から $\pi$ まで進む間に $a$ は 0 から $a_\mathrm{max}$ まで膨らみ、$\pi$ から $2\pi$ で 0 に戻ります。円を転がしたときの円周上の1点の軌跡（サイクロイド）と同じ形です。この式が1階の式を満たすことを SymPy で確かめ、$\Omega_\mathrm{m} = 2$ の数値と比べます。

```python
theta = sp.symbols("theta", positive=True)
Om_s = sp.symbols("Omega_m", positive=True)
A = Om_s / (2 * (Om_s - 1))
B = Om_s / (2 * (Om_s - 1) ** sp.Rational(3, 2))
a_par = A * (1 - sp.cos(theta))
tau_par = B * (theta - sp.sin(theta))
dadtau_par = sp.diff(a_par, theta) / sp.diff(tau_par, theta)          # da/dτ = (da/dθ)/(dτ/dθ)
print("(da/dτ)² - (Ω/a + 1 - Ω) =", sp.simplify(dadtau_par**2 - (Om_s / a_par + 1 - Om_s)))

# Ω_m = 2 の数値：今は a = 1 なので 1 - cos θ = 1、θ = π/2
Om_val = 2.0
B_val = Om_val / (2 * (Om_val - 1) ** 1.5)
age_formula = B_val * (np.pi / 2 - 1)             # 今の τ_BB
past, future = results[2.0]
print(f"年齢：式 {age_formula * t_H:.2f} 億年、solve_ivp {-past.t_events[0][0] * t_H:.2f} 億年")
print(f"止まるまで（今から）：式 {(B_val * np.pi - age_formula) * t_H:.1f} 億年")
print(f"つぶれるまで（今から）：式 {(B_val * 2 * np.pi - age_formula) * t_H:.1f} 億年、"
      f"solve_ivp {future.t_events[0][0] * t_H:.1f} 億年")
print(f"始まりからつぶれるまでの一生：{B_val * 2 * np.pi * t_H:.0f} 億年")
```

差は 0 で、式は1階の式を満たしています。数値で出した年齢とつぶれる時刻も、式と合っています（$a = 10^{-4}$ で止めた分の差は、表示した桁より小さい）。

### 縮むのは、物だけのときの話

ここで見た「$\Omega_\mathrm{m} > 1$ なら止まって縮む」は、**物だけの宇宙** の話です。第11回で見たように、今の宇宙では物は $\Omega_\mathrm{m} \approx 0.31$ しかなく、残りの7割ほどをダークエネルギーが占めていると考えられています。ダークエネルギーがあると、加速度の式に膨張を速める項が加わり、物の量と行き先の関係が変わります（たとえば、空間が閉じていても膨らみ続けることがあります）。今の観測では、私たちの宇宙はずっと膨らみ続けると考えられていますが、ダークエネルギーの正体が分かっていないので、遠い将来のことは確かには言えません（第13回「加速する膨張と、正体の分からないダークエネルギー（物・光・ダークエネルギーの薄まり方の違い）」）。

### やってみよう

上の3つの宇宙のコードで、`Om` を 0.05（物がとても少ない）や 5（とても多い）に変えて、描き加えましょう。$\Omega_\mathrm{m} = 0.05$ の線は、今の点を通る直線（ずっと今の速さで膨らむ）にどれくらい近いでしょうか。

## 宇宙の年齢と、いちばん古い星

### 年齢は $\Omega_\mathrm{m}$ でどう変わるか

いろいろな $\Omega_\mathrm{m}$ で、物だけの宇宙の年齢を出して並べます。年齢は、1階の式を変形した積分

$$
\tau_0 = \int_0^1 \frac{da}{da/d\tau} = \int_0^1 \frac{da}{\sqrt{\Omega_\mathrm{m}/a + 1 - \Omega_\mathrm{m}}}
$$

でも出せます（$d\tau = da/(da/d\tau)$ を、$a = 0$ から 1 まで足し合わせる。過去は膨らむ一方なので、ルートの符号に迷いません）。`quad` は、このような積分を数値で計算する関数です。`solve_ivp` の結果と比べます。

```python
def age_solve_ivp(Om):
    """solve_ivp で過去へ解いて、年齢（τ の単位）を返す"""
    past = solve_ivp(friedmann_rhs, [0, -3.0], [1.0, 1.0], args=(Om,),
                     events=hit_small_a, rtol=1e-10, atol=1e-12)
    return -past.t_events[0][0]


def age_quad(Om):
    """積分で年齢（τ の単位）を出す"""
    value, error = quad(lambda a: 1 / np.sqrt(Om / a + 1 - Om), 0, 1)
    return value


Om_grid = np.linspace(0.02, 3, 60)
ages = np.array([age_solve_ivp(Om) for Om in Om_grid]) * t_H
print(f"Ω_m = 0.3 の年齢：solve_ivp {age_solve_ivp(0.3) * t_H:.2f} 億年、積分 {age_quad(0.3) * t_H:.2f} 億年")

plt.plot(Om_grid, ages, label="物だけの宇宙の年齢")
plt.axhline(t_H, color="gray", ls="--", label=f"ハッブル時間 1/H0 = {t_H:.0f} 億年")
plt.axhspan(110, 130, color="orange", alpha=0.3, label="球状星団の星の年齢の見積もり（約110〜130億年）")
plt.axhline(138, color="k", ls=":", label="観測から出された宇宙の年齢（約138億年）")
plt.axvline(1.0, color="tab:green", lw=1)
plt.plot(1.0, 2 / 3 * t_H, "o", color="tab:green")
plt.annotate("Ω_m = 1：2/(3H0) ≈ 97 億年", (1.0, 2 / 3 * t_H), (1.3, 120), arrowprops=dict(arrowstyle="->"))
plt.xlabel("物の密度パラメータ $\\Omega_m$")
plt.ylabel("宇宙の年齢 [億年]")
plt.title("物だけの宇宙の年齢（$H_0$ = 67.4 km/s/Mpc）")
plt.ylim(60, 160)
plt.grid(True)
plt.legend(fontsize=8, loc="lower left")
plt.show()
```

結果を読みます。

- 物だけの宇宙の年齢は、どの $\Omega_\mathrm{m}$ でもハッブル時間 $1/H_0 \approx 145$ 億年より短くなります。物の重力は膨張を遅くする一方なので、昔は今より速く膨らんでいて、今の速さのままさかのぼるよりも早く $a = 0$ に着くからです。$\Omega_\mathrm{m}$ が 0 に近いほどブレーキが無くなり、$1/H_0$ に近づきます
- 空間が平らな $\Omega_\mathrm{m} = 1$ では $2/(3H_0) \approx 97$ 億年です

### 食い違い

この 97 億年を、星の年齢と比べます。第5回「星の明るさと色を1枚の図に並べる（HR図）」で見たように、球状星団（天の川銀河の古い星の集まり）の年齢は、星の模型の計算から、星団によって約 110〜130 億年と見積もられています。いちばん古いものは 120 億年を超えます（第11回）。いちばん若い見積もりの 110 億年と比べても、97 億年は短すぎます。宇宙が、その中の星より若いことはありえないので、**物だけで空間が平らな宇宙は、観測と合いません**。

それなら物を減らせばよいかというと、

- 観測される物の量 $\Omega_\mathrm{m} \approx 0.31$（第11回）を物だけの宇宙に入れると、年齢は約 117 億年で、まだ古い星と同じくらいか少し若い
- そのうえ、物だけで $\Omega_\mathrm{m} < 1$ なら空間は曲がっている（$k < 0$）はずですが、宇宙マイクロ波背景放射などの観測からは、空間はほぼ平らと分かっています（第11回）

という2つの問題が残ります。空間が平らで、物は3割ほどで、年齢は古い星より長い。この3つを同時に満たすには、物でない何か、**膨張を速めるもの** が必要です。膨張が最近になって速くなっているなら、昔は今より **遅く** 膨らんでいた時期があるので、同じ $H_0$ でも年齢は長くなります。これが、第13回で扱うダークエネルギーです（ダークエネルギーの考えが受け入れられた決め手は、1998 年の遠くの Ia 型超新星の観測で、膨張が加速していると分かったことです。第13回）。

### 予告：ダークエネルギーを入れると

くわしくは第13回で扱いますが、空間が平らで、物とダークエネルギー（宇宙定数という、薄まらないもの）があるときの加速度の式は

$$
\frac{d^2 a}{d\tau^2} = -\frac{\Omega_\mathrm{m}}{2a^2} + \Omega_\Lambda\, a
$$

になります（ここでは結果だけ使います。$\Omega_\Lambda$ は今のダークエネルギーの密度が臨界密度の何倍か）。値は、プランク衛星の 2018 年の結果を丸めた $\Omega_\mathrm{m} = 0.315$、$\Omega_\Lambda = 0.685$（足して 1 で、空間は平ら）を使います。同じ `solve_ivp` で解いて、物だけの宇宙と並べます。

```python
def lcdm_rhs(tau, y, Om, OL):
    """空間が平らで、物とダークエネルギー（宇宙定数）がある宇宙の加速度の式（くわしくは第13回）"""
    a, v = y
    return [v, -Om / (2 * a**2) + OL * a]


def hit_small_a_lcdm(tau, y, Om, OL):
    return y[0] - a_small


hit_small_a_lcdm.terminal = True

Om_P, OL_P = 0.315, 0.685     # プランク衛星 2018 年の結果を丸めた値
past_L = solve_ivp(lcdm_rhs, [0, -3.0], [1.0, 1.0], args=(Om_P, OL_P),
                   events=hit_small_a_lcdm, rtol=1e-10, atol=1e-12, dense_output=True)
future_L = solve_ivp(lcdm_rhs, [0, 1.5], [1.0, 1.0], args=(Om_P, OL_P), rtol=1e-10, atol=1e-12, dense_output=True)
age_L = -past_L.t_events[0][0]
print(f"物 + ダークエネルギー（Ω_m = {Om_P}、Ω_Λ = {OL_P}）：年齢 {age_L * t_H:.1f} 億年")

# 光（宇宙マイクロ波背景放射など）も入れて、年齢がどれくらい変わるかを積分で確かめる（Ω_r ≈ 9e-5。第13回・第14回）
# 光の密度は a^-4 で薄まるので、1階の式に Ω_r/a^2 の項が加わる（加速度の式なら -Ω_r/a^3 の項）
# 空間を平らに保つため、ダークエネルギーを光の分だけ減らす
Om_r = 9e-5
OL_r = 1 - Om_P - Om_r
age_with_light = quad(lambda a: 1 / np.sqrt(Om_r / a**2 + Om_P / a + OL_r * a**2), 0, 1)[0]
print(f"光も入れると：{age_with_light * t_H:.1f} 億年（光の分の違いはわずか）")

tp = np.linspace(past_L.t_events[0][0], 0, 300)
tf = np.linspace(0, 1.5, 300)
plt.plot(np.concatenate([tp, tf]) * t_H, np.concatenate([past_L.sol(tp)[0], future_L.sol(tf)[0]]),
         "k-", label=f"物 + ダークエネルギー（年齢 {age_L * t_H:.0f} 億年）")
for Om, color in [(0.315, "tab:blue"), (1.0, "tab:green")]:
    past, future = solve_universe(Om, tau_future=1.5)
    tp = np.linspace(past.t_events[0][0], 0, 300)
    plt.plot(np.concatenate([tp, tf]) * t_H, np.concatenate([past.sol(tp)[0], future.sol(tf)[0]]),
             color=color, label=f"物だけ $\\Omega_m$ = {Om}（年齢 {-past.t_events[0][0] * t_H:.0f} 億年）")
plt.plot(0, 1, "ko")
plt.xlabel("今からの時間 [億年]")
plt.ylabel("スケール因子 a（今 = 1）")
plt.title("予告：ダークエネルギーを入れると、年齢が長くなる（くわしくは第13回）")
plt.grid(True)
plt.legend(fontsize=9)
plt.show()
```

ダークエネルギーを入れると、年齢は約 138 億年になり、プランク衛星の結果（約 138 億年。第1回）と合い、球状星団の星より長くなります。黒い線は、昔は上に凸（膨張が遅くなる）で、最近は下に凸（膨張が速くなる）に変わっています。光を入れても年齢はほとんど変わらないので、物だけの宇宙の年齢で光を無視したのも問題ありません。

ただし、プランク衛星の年齢は、この形の模型（物とダークエネルギーと光）を観測にあてはめて出したものです。ダークエネルギーの正体は分かっておらず、本当に薄まらないのか、時間とともに変わるのかは、今も調べられています（第13回）。

## 実例：地球から真上に打ち上げた物

この回の「加速度の式を少しずつ解く」やり方は、宇宙でなくても同じです。地球から真上に打ち上げた物（空気の抵抗、地球の自転、月や太陽の引力は無視）の、地球の中心からの距離 $r$ は、

$$
\ddot r = -\frac{GM_\oplus}{r^2}
$$

に従います（$M_\oplus$ は地球の質量）。宇宙の加速度の式 $d^2a/d\tau^2 = -\Omega_\mathrm{m}/(2a^2)$ と全く同じ形です（第11回で、宇宙の式を膨らむ球の表面の銀河の運動方程式から出したので、同じ形なのは当然です）。打ち上げる速さを、脱出速度 $\sqrt{2GM_\oplus/R_\oplus} \approx 11.2$ km/s の 0.9 倍、1 倍、1.1 倍にして、同じ `solve_ivp` で解きます。

```python
M_earth = 5.972e24   # 地球の質量 [kg]（よく知られた値）
R_earth = 6.371e6    # 地球の平均半径 [m]（よく知られた値）
v_esc = np.sqrt(2 * G * M_earth / R_earth)
print(f"脱出速度 = {v_esc / 1e3:.2f} km/s")


def rocket_rhs(t, y):
    """y = [r, v]：地球の中心からの距離 r [m] と速さ v [m/s]"""
    r, v = y
    return [v, -G * M_earth / r**2]


def hit_ground(t, y):
    return y[0] - R_earth


hit_ground.terminal = True
hit_ground.direction = -1   # 下向きに地面を通るときだけ止める（打ち上げの瞬間では止めない）

t_end = 24 * 3600   # 1 日 [s]
for factor in [0.9, 1.0, 1.1]:
    sol = solve_ivp(rocket_rhs, [0, t_end], [R_earth, factor * v_esc], events=hit_ground,
                    rtol=1e-10, dense_output=True)
    ts = np.linspace(0, sol.t[-1], 400)
    plt.plot(ts / 3600, sol.sol(ts)[0] / R_earth, label=f"脱出速度の {factor} 倍")
    if len(sol.t_events[0]) > 0:
        print(f"{factor} 倍：いちばん高い所は地球の中心から {sol.y[0].max() / R_earth:.2f} 倍の距離、"
              f"{sol.t_events[0][0] / 3600:.1f} 時間後に戻ってくる")
    else:
        print(f"{factor} 倍：1 日後には地球の半径の {sol.y[0][-1] / R_earth:.0f} 倍の所にいて、まだ離れていく")
plt.xlabel("打ち上げてからの時間 [時間]")
plt.ylabel("地球の中心からの距離（地球の半径 = 1）")
plt.title("真上に打ち上げた物：宇宙の Ω_m > 1、= 1、< 1 と同じ3つの場合")
plt.grid(True)
plt.legend()
plt.show()
```

脱出速度より遅い（0.9 倍）と、地球の半径の約 5.3 倍の距離まで上がって止まり、約 6 時間で戻ってきます。これが $\Omega_\mathrm{m} > 1$ の宇宙に当たります。ちょうど脱出速度なら、速さが 0 に近づきながら離れ続け（$\Omega_\mathrm{m} = 1$）、それより速ければ、速さが 0 にならずに離れ続けます（$\Omega_\mathrm{m} < 1$）。いちばん高い所で戻ってくるのも、加速度の式で解いたからです。

## 例題

### 例題1

物だけで $\Omega_\mathrm{m} = 1$ の宇宙の年齢を、オイラー法の `euler_age` で、刻み 0.05、0.005、0.0005 の3つで求め、答え $2/3$ とのずれを並べましょう。刻みを 1/10 にすると、ずれは何分の1になるでしょうか。さらに、$H_0 = 73$ km/s/Mpc（第9回の、近くの距離の梯子で測った値）なら、この宇宙の年齢は何億年でしょうか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。時間を 1/H0 を 1 とした単位で測って出した年齢 τ を、H0 = 73 km/s/Mpc のときの億年に直すには、何をかければよいですか。」

### 例題2

$\Omega_\mathrm{m} = 3$ の物だけの宇宙を `solve_universe` で解き、(1) 年齢、(2) いちばん大きい $a$ と、それが今から何億年後か、(3) つぶれるのが今から何億年後か、を求めましょう。(2) は、$v = da/d\tau$ が 0 になる時刻を `events` で探すとよいでしょう。答え合わせの式（$a_\mathrm{max} = \Omega_\mathrm{m}/(\Omega_\mathrm{m} - 1)$、始まりから止まるまで $\tau_\mathrm{BB} = \pi\Omega_\mathrm{m}/(2(\Omega_\mathrm{m} - 1)^{3/2})$）と比べましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。scipy の solve_ivp で、y = [a, v] の v が 0 になる時刻を知るには、events にどんな関数を渡せばよいですか。」

### 例題3

物だけの宇宙で、年齢がちょうど 120 億年（古い星の年齢の見積もりくらい）になるのは、$\Omega_\mathrm{m}$ がいくつのときでしょうか。`age_quad` と `brentq`（関数が 0 になる値を、2つの値の間から探す関数。`brentq(関数, 左, 右)`）を使って求めましょう。その $\Omega_\mathrm{m}$ のとき、空間は平らでしょうか。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。年齢が 120 億年になる Ω_m を brentq で探すとき、0 になる関数はどう書けばよいですか。」

### 例題4

赤方偏移 $z = 1$ の銀河の光は、$a = 1/(1 + z) = 0.5$ のときに出ました（第11回）。物だけの宇宙で $\Omega_\mathrm{m} = 0.3$、$1$、$2$ のそれぞれについて、(1) この光が出たのは今から何億年前か、(2) それは宇宙が始まって何億年のときか、を求めましょう。$\Omega_\mathrm{m} = 1$ の (2) は、第11回の例題3の答え（約 34 億年）と比べましょう。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。今から過去へ solve_ivp で解いて、a がちょうど 0.5 になる τ を知るには、どうすればよいですか。」

## この回のポイント

- 微分方程式は「今の値と変わる速さから、少し先を出す」ことのくり返し（オイラー法）で解ける。ずれは刻みにほぼ比例するので、刻みや許す誤差を変えて答えが変わらないかを確かめる。`solve_ivp` はもっと正確なやり方で、`events` で「$a$ が小さくなったら止める」などができる
- 時間を $1/H_0$（約 145 億年）で測ると、物だけの宇宙の式は $\Omega_\mathrm{m}$ だけで決まる。$(da/d\tau)^2$ の式（1階の式）は止まって縮む所で詰まるので、加速度の式 $d^2a/d\tau^2 = -\Omega_\mathrm{m}/(2a^2)$（2階の式）を、今の $a = 1$、$da/d\tau = 1$ から解く。物だけなら $\Omega_\mathrm{m} \le 1$ で膨らみ続け、$> 1$ で止まって縮む（ダークエネルギーがあると話が変わる）
- 物だけの宇宙の年齢はいつも $1/H_0$ より短く、空間が平らなら $2/(3H_0) \approx 97$ 億年で、球状星団の星（約 110〜130 億年）より若い。この食い違いは、膨張を速めるダークエネルギーを入れると解ける（約 138 億年。第13回）

## 解答

### 例題1の解答

```python
errors = []
for dtau in [0.05, 0.005, 0.0005]:
    age = euler_age(1.0, dtau)
    errors.append(age - 2 / 3)
    print(f"刻み {dtau}：年齢 τ = {age:.5f}、ずれ {age - 2 / 3:+.5f}")
print(f"ずれの比：{errors[0] / errors[1]:.1f}、{errors[1] / errors[2]:.1f}")

t_H_73 = 1 / H_si(73.0) / year / 1e8
print(f"H0 = 73 km/s/Mpc：1/H0 = {t_H_73:.1f} 億年、年齢 2/(3H0) = {2 / 3 * t_H_73:.1f} 億年")
```

ずれは約 $+0.083$、$+0.0083$、$+0.00083$ で、刻みを 1/10 にするとずれも 1/10 になります（オイラー法のずれは刻みに比例する）。ずれが正（年齢が長めに出る）なのは、過去へ戻る1歩ごとに、その歩の初めの（後の時刻の、小さめの）速さを使うので、$a$ の減り方が遅すぎて、$a = 0$ に着くまでに歩数が多くかかるためです。$H_0 = 73$ km/s/Mpc なら、$1/H_0 \approx 134$ 億年、年齢は約 89 億年で、$H_0$ が大きいほど年齢は短くなり（$\propto 1/H_0$）、古い星との食い違いはさらに大きくなります。

### 例題2の解答

```python
def v_zero(tau, y, Om):
    """v = da/dτ が 0 になったら 0 になる関数（止めない）"""
    return y[1]


Om_val = 3.0
past = solve_ivp(friedmann_rhs, [0, -3.0], [1.0, 1.0], args=(Om_val,),
                 events=hit_small_a, rtol=1e-10, atol=1e-12)
future = solve_ivp(friedmann_rhs, [0, 8.0], [1.0, 1.0], args=(Om_val,),
                   events=[hit_small_a, v_zero], rtol=1e-10, atol=1e-12)
age = -past.t_events[0][0]
tau_max = future.t_events[1][0]          # v = 0 になった τ
a_max_num = future.y_events[1][0][0]     # そのときの a
tau_crunch = future.t_events[0][0]
print(f"(1) 年齢：{age * t_H:.1f} 億年")
print(f"(2) いちばん大きい a = {a_max_num:.6f}（式 {Om_val / (Om_val - 1):.6f}）、今から {tau_max * t_H:.1f} 億年後")
tau_max_formula = np.pi * Om_val / (2 * (Om_val - 1) ** 1.5) - age   # 始まりから止まるまで − 年齢
print(f"    式では今から {tau_max_formula * t_H:.1f} 億年後")
print(f"(3) つぶれるのは今から {tau_crunch * t_H:.1f} 億年後（式 {(2 * tau_max_formula + age) * t_H:.1f} 億年後）")
```

`events` にはリストで複数の関数を渡せ、`t_events[1]` に2つ目の関数が 0 になった時刻、`y_events[1]` にそのときの `[a, v]` が入ります。(1) 年齢は約 74.5 億年、(2) $a_\mathrm{max} = 1.5$ で、今から約 167 億年後に止まります。(3) 膨らむ時間と縮む時間は同じ（サイクロイドの形は左右対称）なので、つぶれるのは始まりから「止まるまでの時間の2倍」、今からは約 409 億年後です（$a = 10^{-4}$ で止めた分は、表示した桁より小さい）。$\Omega_\mathrm{m} = 2$ のときより、物が多いぶん早く止まり、早くつぶれます。

### 例題3の解答

```python
def age_minus_target(Om, target=120.0):
    return age_quad(Om) * t_H - target


Om_120 = brentq(age_minus_target, 0.01, 1.0)
print(f"年齢 120 億年になる Ω_m = {Om_120:.3f}")
print(f"確かめ：年齢 = {age_quad(Om_120) * t_H:.1f} 億年")
```

$\Omega_\mathrm{m} \approx 0.25$ です。物だけの宇宙で古い星より長い年齢にするには、物が臨界密度の 4 分の 1 くらいまで少なくなければなりません。そのときは $\Omega_\mathrm{m} < 1$ なので $k < 0$ で、空間は平らではありません。空間がほぼ平らという観測と合わないので、物だけの宇宙では「年齢」と「平らさ」を両方は満たせません（ダークエネルギーで両方満たせることは第13回）。

### 例題4の解答

```python
def hit_half(tau, y, Om):
    """a = 0.5 で 0 になる関数"""
    return y[0] - 0.5


for Om_val in [0.3, 1.0, 2.0]:
    past = solve_ivp(friedmann_rhs, [0, -3.0], [1.0, 1.0], args=(Om_val,),
                     events=[hit_small_a, hit_half], rtol=1e-10, atol=1e-12)
    age = -past.t_events[0][0]
    tau_half = -past.t_events[1][0]     # 今から a = 0.5 まで戻った時間
    print(f"Ω_m = {Om_val}：(1) {tau_half * t_H:.1f} 億年前、(2) 始まってから {(age - tau_half) * t_H:.1f} 億年"
          f"（年齢 {age * t_H:.1f} 億年）")
```

$\Omega_\mathrm{m} = 0.3$ では約 69 億年前（始まって約 49 億年）、$\Omega_\mathrm{m} = 1$ では約 63 億年前（始まって約 34 億年。第11回の例題3と一致）、$\Omega_\mathrm{m} = 2$ では約 56 億年前（始まって約 26 億年）です。同じ $z = 1$ の銀河でも、光が旅してきた時間や、そのときの宇宙の年齢は、宇宙の模型によって変わります。遠くの銀河の「何億年前の姿」という値は、宇宙の模型（今はダークエネルギーを入れた模型）を使って $z$ から計算したものです。

次の回：第13回「加速する膨張と、正体の分からないダークエネルギー（物・光・ダークエネルギーの薄まり方の違い）」
