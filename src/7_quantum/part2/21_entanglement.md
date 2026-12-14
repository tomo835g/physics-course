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

# 教材7「量子力学」第2部 第21回　離れていてもつながる状態（量子もつれ）と量子コンピュータの入り口

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomo835g/physics-course/blob/main/7_quantum/part2/21_entanglement.ipynb)

作者：紺野友彦（Tomohiko KONNO） ／ 出典：https://github.com/tomo835g/physics-course ／ ライセンス：文章 CC BY 4.0、コード MIT

分からないところは AI に聞いてみよう（やり方は、この教材の第1回「この教材での AI の使い方」）

**この回でできるようになること**

- 2つの量子ビットの状態を4成分のベクトル（テンソル積、`np.kron`）で表し、「1つずつに分けて書ける状態」と「分けて書けない状態（量子もつれ）」を数で見分け、$H$ ゲートと CNOT ゲートでベル状態を作れる
- もつれた2つを測ると結果がそろうことを乱数でまね、それでも片方だけの結果の割合は相手が何をしても変わらない（だから信号は送れない）ことを計算で確かめ、「光より速く何かが伝わる」という言い方のどこが誤解を招くのかを説明できる
- ベルの不等式（CHSH）で、答えが前もって決まっているという考えでは $S \le 2$、量子力学では最大 $S = 2\sqrt2$ になることを計算し、量子ビットを $n$ 個並べると $2^n$ 成分になることと、ドイチュのアルゴリズムを行列で動かして、量子コンピュータが「何でも速くなるわけではない」ことを説明できる

**先に済ませておく回**：第20回「2つの状態だけの系と量子ビット」（$|0\rangle$・$|1\rangle$、ブロッホ球、ゲート $X$・$Z$・$H$・位相、測定のまね、「全体の位相を除いて」）、第19回「小さな磁石としての電子（スピン）」（パウリ行列、向き $\vec n$ のスピンを測る、続けての測定）。第1部 第13回「状態をベクトルで表す（重ね合わせと測定）」（ボルンの規則、測った後の状態（射影）と「測ると状態が変わる」の言い方、BB84）も使います

```python
# 先頭のセル：グラフで日本語を使うための準備
!pip install -q matplotlib-fontja
```

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib_fontja  # 日本語をグラフに出すため
from scipy import constants as const
from scipy.optimize import minimize
import sympy as sp
import itertools

np.set_printoptions(precision=4, suppress=True)   # ベクトルや行列を見やすく表示する

# 1つの量子ビットの道具（第19回・第20回と同じ）
I2 = np.eye(2, dtype=complex)
sx = np.array([[0, 1], [1, 0]], dtype=complex)
sy = np.array([[0, -1j], [1j, 0]])
sz = np.array([[1, 0], [0, -1]], dtype=complex)
X, Z = sx, sz
Had = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)   # アダマールゲート（第20回）
ket0 = np.array([1, 0], dtype=complex)             # |0>
ket1 = np.array([0, 1], dtype=complex)             # |1>

def ket_angles(theta, phi):
    """ブロッホ球の角 θ, φ [rad] の状態 (cos(θ/2), e^{iφ} sin(θ/2))（第20回）"""
    return np.array([np.cos(theta / 2), np.exp(1j * phi) * np.sin(theta / 2)])
```

## この回の問い：2つの量子ビットを合わせると、何が新しいか

第20回「2つの状態だけの系と量子ビット」では、1つの量子ビットを見ました。状態はブロッホ球の上の点で、ゲートは球の上の回転、測ると 0 か 1 のどちらかが出ました。第20回の最後に書いたように、量子ビットの本当に新しい性質は、**2つ以上を合わせたとき** に出てきます。

この回の問いは次の4つです。

- 2つの量子ビットを合わせた状態は、どう書くのか（成分はいくつか）
- 「1つずつの状態」に分けて書けない状態（**量子もつれ**）とは何か。どう作るのか
- もつれた2つを遠く離して測ると、何が起きるのか。それは「光より速く何かが伝わる」ことなのか
- 量子ビットをたくさん並べると、何ができて、何ができないのか（量子コンピュータの入り口）

**記号について**：2つの量子ビットを A と B と呼びます（遠く離れた2人が1つずつ持つ場面では、A を持つ人をアリス、B を持つ人をボブと呼ぶのがならわしです）。$|01\rangle$ は「A が $|0\rangle$、B が $|1\rangle$」で、左が A、右が B です。ゲートの $H$ はアダマールゲートで、コードでは `Had` と書きます（第20回と同じ）。

## 2つの量子ビットの状態は4成分

### 組み合わせは4通り、状態はその重ね合わせ

ふつうのビットが2つあると、値の組は 00、01、10、11 の4通りです。量子ビットが2つあれば、それぞれの組 $|00\rangle$、$|01\rangle$、$|10\rangle$、$|11\rangle$ が「測ったらそうなる」4つの状態で、一般の状態はその重ね合わせです。

$$
|\psi\rangle = c_{00}|00\rangle + c_{01}|01\rangle + c_{10}|10\rangle + c_{11}|11\rangle = (c_{00},\ c_{01},\ c_{10},\ c_{11}),\qquad \sum |c_{ab}|^2 = 1
$$

2つを両方とも 0/1 で測ったとき、A が $a$、B が $b$ になる確率は $|c_{ab}|^2$ です（第1部 第13回のボルンの規則を、4成分のベクトルに使ったもの）。

### A と B が別々の状態のとき：テンソル積

A が $\alpha_0|0\rangle + \alpha_1|1\rangle$、B が $\beta_0|0\rangle + \beta_1|1\rangle$ で、2つが無関係に用意されたとします。ふつうの確率では、無関係な2つのことが両方起きる確率は掛け算でした。量子力学では、**成分（確率の振幅）どうしを掛け算** します。

$$
(\alpha_0, \alpha_1) \otimes (\beta_0, \beta_1) = (\alpha_0\beta_0,\ \alpha_0\beta_1,\ \alpha_1\beta_0,\ \alpha_1\beta_1)
$$

この掛け方を **テンソル積** と呼び、記号 $\otimes$ で書きます。成分の並びが $|00\rangle, |01\rangle, |10\rangle, |11\rangle$ の順になっていることを確かめてください（A の成分ごとに、B の2成分を並べる）。NumPy では `np.kron` で計算できます。

```python
labels = ["|00>", "|01>", "|10>", "|11>"]
psi_A = ket_angles(np.radians(60), 0)                      # A：0 の確率 cos²30° = 0.75
psi_B = ket_angles(np.radians(90), np.radians(90))         # B：|+i>、0 と 1 が半々
psi_AB = np.kron(psi_A, psi_B)                             # 2つを合わせた状態（テンソル積）
for lab, c in zip(labels, psi_AB):
    print(f"{lab} の成分 {c:.4f}、確率 {abs(c)**2:.4f}")
print("確率の合計：", round(np.sum(abs(psi_AB)**2), 6))
print("A が 0 の確率 × B が 0 の確率 =", round(abs(psi_A[0])**2 * abs(psi_B[0])**2, 4), "（|00> の確率と同じ）")
```

$|00\rangle$ の確率 0.375 は、A が 0 の確率 0.75 と B が 0 の確率 0.5 の積です。別々に用意した2つは、確率も掛け算になります。

### 片方にだけゲートを掛ける

A にだけゲート $G$ を掛け、B には何もしないときは、4行4列の行列 $G \otimes I$（B には単位行列 $I$）を掛けます。B にだけなら $I \otimes G$ です。これも `np.kron` で作れます。$(G\otimes I)(\alpha\otimes\beta) = (G\alpha)\otimes\beta$ になることを確かめます。

```python
G_A = np.kron(Had, I2)                             # A にだけ H を掛ける 4×4 の行列
print(np.round(G_A.real, 4))
print("(H⊗I)(α⊗β) = (Hα)⊗β か →", np.allclose(G_A @ psi_AB, np.kron(Had @ psi_A, psi_B)))
print("(I⊗X)(α⊗β) = α⊗(Xβ) か →", np.allclose(np.kron(I2, X) @ psi_AB, np.kron(psi_A, X @ psi_B)))
```

### やってみよう

`psi_A` と `psi_B` の角を変えて、4つの確率がいつも「A の確率 × B の確率」になっていることを確かめましょう。`np.kron(psi_B, psi_A)`（順番を逆にしたもの）は、成分の並びがどう変わるでしょうか。

## 分けて書けない状態：量子もつれ

### ベル状態

次の状態を考えます。

$$
|\Phi^+\rangle = \frac{1}{\sqrt2}\big(|00\rangle + |11\rangle\big) = \frac{1}{\sqrt2}(1,\ 0,\ 0,\ 1)
$$

両方を 0/1 で測ると、「両方 0」か「両方 1」が半々で、「01」や「10」は出ません。これを、A の状態 $\otimes$ B の状態 の形に書けるでしょうか。$\alpha_0\beta_0 = 1/\sqrt2$、$\alpha_0\beta_1 = 0$、$\alpha_1\beta_0 = 0$、$\alpha_1\beta_1 = 1/\sqrt2$ が必要ですが、2つ目から $\alpha_0 = 0$ か $\beta_1 = 0$ で、どちらでも1つ目か4つ目が 0 になってしまいます。**書けません**。

このように、2つの部分の状態の積に分けて書けない状態を、**量子もつれ**（英語で entanglement）の状態、またはもつれた状態と呼びます。$|\Phi^+\rangle$ と、その仲間の4つ

$$
|\Phi^\pm\rangle = \frac{1}{\sqrt2}\big(|00\rangle \pm |11\rangle\big),\qquad |\Psi^\pm\rangle = \frac{1}{\sqrt2}\big(|01\rangle \pm |10\rangle\big)
$$

を **ベル状態** と呼びます（後で出てくる物理学者ベルにちなむ名前です）。

### 分けて書けるかを、数で見分ける

テンソル積の成分は $(\alpha_0\beta_0, \alpha_0\beta_1, \alpha_1\beta_0, \alpha_1\beta_1)$ なので、いつも

$$
c_{00}\,c_{11} - c_{01}\,c_{10} = \alpha_0\beta_0\alpha_1\beta_1 - \alpha_0\beta_1\alpha_1\beta_0 = 0
$$

です。逆に、これが 0 なら分けて書けることも示せます（成分を $2\times2$ に並べた行列 $\begin{pmatrix} c_{00} & c_{01} \\ c_{10} & c_{11}\end{pmatrix}$ の行列式が 0 なので、2つの行が比例していて、比例の係数を A の成分、行の形を B の成分にとれます）。そこで、

$$
C = 2\,|c_{00}\,c_{11} - c_{01}\,c_{10}|
$$

を「もつれの目安」にします。分けて書ける状態で 0、ベル状態で最大の 1 になります（この量はコンカレンスと呼ばれ、ここで書いた式は、1本の状態ベクトルで書ける状態のときの形です）。

```python
def concurrence(psi):
    """2つの量子ビットの状態の、もつれの目安 2|c00 c11 - c01 c10|（0 なら分けて書ける、最大 1）"""
    C = psi.reshape(2, 2)                          # 行が A の 0/1、列が B の 0/1
    return 2 * abs(np.linalg.det(C))

ket00, ket01, ket10, ket11 = (np.kron(a, b) for a in (ket0, ket1) for b in (ket0, ket1))
phi_plus = (ket00 + ket11) / np.sqrt(2)
th = np.radians(20)
examples = {
    "上の psi_A ⊗ psi_B": psi_AB,
    "(|00>+|01>)/√2": (ket00 + ket01) / np.sqrt(2),
    "(|00>+|01>+|10>+|11>)/2": (ket00 + ket01 + ket10 + ket11) / 2,
    "(|00>+|01>+|10>-|11>)/2": (ket00 + ket01 + ket10 - ket11) / 2,
    "cos20°|00> + sin20°|11>": np.cos(th) * ket00 + np.sin(th) * ket11,
    "ベル状態 (|00>+|11>)/√2": phi_plus,
}
for name, psi in examples.items():
    print(f"{name:28s} もつれの目安 C = {concurrence(psi):.3f}")
```

結果を読みます。

- $(|00\rangle + |01\rangle)/\sqrt2$ は重ね合わせですが、$|0\rangle \otimes |+\rangle$ と書けるので、もつれていません（$C = 0$）。「重ね合わせ」と「もつれ」は別のことです
- 4つを均等に重ねた状態は $|+\rangle\otimes|+\rangle$ で、もつれていません。ところが、$|11\rangle$ の符号を1つ変えただけで $C = 1$ の、ベル状態と同じだけもつれた状態になります。もつれは、確率（成分の大きさ）だけでなく、**位相** にもよります
- $\cos20°|00\rangle + \sin20°|11\rangle$ は、少しだけもつれた状態です（$C = \sin40° \approx 0.64$）

### もつれた片方だけを見ると、向きが決まっていない

A だけを見たときのブロッホベクトル（第20回の $(\langle\sigma_x\rangle, \langle\sigma_y\rangle, \langle\sigma_z\rangle)$）は、4成分の状態で $\sigma\otimes I$ の期待値をとれば求まります。B なら $I\otimes\sigma$ です。

```python
def bloch_A(psi):
    """2つの量子ビットの状態で、A だけのブロッホベクトル (<σx⊗I>, <σy⊗I>, <σz⊗I>)"""
    return np.array([np.vdot(psi, np.kron(s, I2) @ psi).real for s in (sx, sy, sz)])

def bloch_B(psi):
    """B だけのブロッホベクトル (<I⊗σx>, <I⊗σy>, <I⊗σz>)"""
    return np.array([np.vdot(psi, np.kron(I2, s) @ psi).real for s in (sx, sy, sz)])

for name in ["上の psi_A ⊗ psi_B", "cos20°|00> + sin20°|11>", "ベル状態 (|00>+|11>)/√2"]:
    psi = examples[name]
    rA, rB = bloch_A(psi), bloch_B(psi)
    print(f"{name:26s} A：{rA}（長さ {np.linalg.norm(rA):.3f}）  B：{rB}（長さ {np.linalg.norm(rB):.3f}）")
```

分けて書ける状態では、A も B も長さ 1 で、球の表面の決まった点にいます。ベル状態では、A も B もブロッホベクトルが $\vec 0$、つまり **球の中心** です。どの向きで測っても、+ と − が半々に出るということです。全体は1つの決まった状態なのに、部分を見ると決まった向きをもちません。第20回で一言だけ触れた「球の内側の点（混合状態）」が、ここで、もつれの片方として出てきました。少しだけもつれた状態では、長さは 0 と 1 の間です。

### $H$ と CNOT でベル状態を作る

もつれた状態は、2つの量子ビットをつなぐゲートで作ります。いちばんよく使うのが **CNOT ゲート**（制御つき NOT）です。「A が $|1\rangle$ のときだけ、B に $X$（0 と 1 の入れかえ）を掛ける」ゲートで、行列は

$$
\mathrm{CNOT} = \begin{pmatrix} 1&0&0&0 \\ 0&1&0&0 \\ 0&0&0&1 \\ 0&0&1&0 \end{pmatrix}
$$

です（$|00\rangle \to |00\rangle$、$|01\rangle \to |01\rangle$、$|10\rangle \to |11\rangle$、$|11\rangle \to |10\rangle$）。A を「制御」、B を「標的」と呼びます。

$|00\rangle$ から始めて、A に $H$ を掛け、次に CNOT を掛けます。

$$
|00\rangle \xrightarrow{H\otimes I} \frac{1}{\sqrt2}\big(|00\rangle + |10\rangle\big) \xrightarrow{\mathrm{CNOT}} \frac{1}{\sqrt2}\big(|00\rangle + |11\rangle\big) = |\Phi^+\rangle
$$

$H$ が A を「0 と 1 の重ね合わせ」にし、CNOT が「A が 1 の部分だけ B を 1 にする」ので、A と B がそろった重ね合わせになります。

```python
CNOT = np.array([[1, 0, 0, 0],
                 [0, 1, 0, 0],
                 [0, 0, 0, 1],
                 [0, 0, 1, 0]], dtype=complex)
print("CNOT はユニタリか →", np.allclose(CNOT.conj().T @ CNOT, np.eye(4)))
for lab, v in zip(labels, [ket00, ket01, ket10, ket11]):
    print(f"CNOT {lab} → {labels[np.argmax(abs(CNOT @ v))]}")

step1 = np.kron(Had, I2) @ ket00                  # 先に A に H
step2 = CNOT @ step1                               # 次に CNOT（右から順に掛かる）
print("H⊗I の後：", step1.real, "  もつれの目安", round(concurrence(step1), 3))
print("CNOT の後：", step2.real, "  もつれの目安", round(concurrence(step2), 3))
print("|Φ+> と同じか →", np.allclose(step2, phi_plus))
```

$H$ を掛けた後はまだもつれていません（$C = 0$）。CNOT で初めて $C = 1$ になります。**1つずつの量子ビットにゲートを掛けるだけでは、もつれは生まれません**（$G_A\otimes G_B$ は積の状態を積の状態に移すため）。2つをつなぐゲート、物理で言えば2つの間の相互作用が必要です。実物の装置では、超伝導回路やイオン（第20回の実例）で、2つの量子ビットの間の相互作用を短い時間だけ働かせて、CNOT と同じ働きの操作を作っています。

逆に、ベル状態に CNOT と $H\otimes I$ をこの順に掛けると、$|00\rangle$ に戻ります。ゲートはユニタリなので、逆向きにたどれるからです。

```python
back = np.kron(Had, I2) @ CNOT @ phi_plus          # 先に CNOT、次に H⊗I
print("戻した状態：", np.round(back.real, 4), "→ |00>")
```

### やってみよう

$|00\rangle$ の代わりに、$|01\rangle$、$|10\rangle$、$|11\rangle$ から始めて、$H\otimes I$ と CNOT を掛けると、どのベル状態になるかを確かめましょう（例題1でも使います）。$H$ を掛けずに CNOT だけを掛けると、もつれは生まれるでしょうか。

## 測る：片方を測ると、もう片方の結果がそろう

### 両方を 0/1 で測るまね

$|\Phi^+\rangle$ の2つを、それぞれ 0/1 で測るまねをします。4つの組の確率 $|c_{ab}|^2$ に従って、乱数で組を選びます（`rng.choice` は、確率 `p` に従って番号を選ぶ関数です）。

```python
def measure_z_both(psi, n, rng):
    """2つの量子ビットの状態 psi を、両方 0/1 で n 回測るまね。A の結果と B の結果（0 か 1）の配列を返す"""
    p = abs(psi)**2
    idx = rng.choice(4, size=n, p=p / p.sum())     # 0,1,2,3 が |00>,|01>,|10>,|11>
    return idx // 2, idx % 2                       # // は割り算の商、% は余り

rng = np.random.default_rng(0)
a, b = measure_z_both(phi_plus, 20, rng)
print("A：", a)
print("B：", b)

n = 10000
for name, psi in [("ベル状態 |Φ+>", phi_plus), ("|+>⊗|+>（もつれていない）", examples["(|00>+|01>+|10>+|11>)/2"])]:
    a, b = measure_z_both(psi, n, rng)
    print(f"{name}：A が 0 の割合 {np.mean(a == 0):.3f}、B が 0 の割合 {np.mean(b == 0):.3f}、A と B がそろった割合 {np.mean(a == b):.3f}")
```

A の結果だけを見ても、B の結果だけを見ても、0 と 1 がでたらめに半々で並んでいます。ところが、2つを並べると **毎回そろっています**。もつれていない $|+\rangle\otimes|+\rangle$ では、どちらも半々なのは同じですが、そろうのは半分だけです。

### 先に A を測ったときの計算

第1部 第13回の射影の決まりで、A だけを先に測る計算をします。A で 0 が出るのは、4成分のうち A が 0 の部分（$|00\rangle$ と $|01\rangle$）を取り出すことで、行列 $P_0\otimes I$（$P_0 = |0\rangle\langle0|$）を掛けることです。

```python
P0 = np.outer(ket0, ket0.conj())                   # |0><0|
P1 = np.outer(ket1, ket1.conj())                   # |1><1|
for a_out, P in [(0, P0), (1, P1)]:
    proj = np.kron(P, I2) @ phi_plus               # A が a_out の部分だけ取り出す
    prob = np.vdot(proj, proj).real                # A で a_out が出る確率
    after = proj / np.sqrt(prob)                   # 長さを 1 に直す（測った後の状態）
    pB0 = abs(after[0])**2 + abs(after[2])**2      # B で 0 が出る確率（|00> と |10> の成分）
    print(f"A で {a_out} が出る確率 {prob:.2f}、その後の状態 {after.real}、続けて B で 0 が出る確率 {pB0:.2f}")
```

A で 0 が出たら、その後の状態は $|00\rangle$ で、B は必ず 0、A で 1 なら B は必ず 1 です。

ここまでなら、ふつうの世界にも似た話があります。1組の手袋を、左右を見ずに2つの箱に分け、1つを遠くへ送ります。手元の箱を開けて右手なら、遠くの箱は左手だと瞬時に分かりますが、何も伝わってはいません。初めから決まっていたことを知っただけです。量子もつれも、そういうことなのでしょうか。次に、ほかの向きで測ってみます。

### ほかの向きで測っても、そろう

第19回で見たように、スピンは $z$ 以外の向きでも測れます。ここでは、$x$–$z$ の面の中で、$z$ 軸から角 $\theta$ の向きの成分 $\cos\theta\,\sigma_z + \sin\theta\,\sigma_x$ を測ることにし、出る値を $+1$、$-1$ で表します（$\theta = 0$ が $z$ で、$+1$ が量子ビットの 0、$-1$ が 1 に当たります。$\theta = 90°$ が $x$ です）。$+1$ と $-1$ の状態は

$$
|{+}_\theta\rangle = \big(\cos\tfrac{\theta}{2},\ \sin\tfrac{\theta}{2}\big),\qquad |{-}_\theta\rangle = \big(-\sin\tfrac{\theta}{2},\ \cos\tfrac{\theta}{2}\big)
$$

で（第20回のブロッホ球で、$\phi = 0$ の点と、その正反対の点）、A を角 $\theta_a$、B を角 $\theta_b$ で測ったときに、それぞれ状態 $|u_a\rangle$、$|u_b\rangle$ に当たる値が出る確率は、$|u_a\rangle\otimes|u_b\rangle$ と $|\psi\rangle$ の内積の絶対値の2乗 $\big|(\langle u_a|\otimes\langle u_b|)\,|\psi\rangle\big|^2$ です（ボルンの規則）。

```python
def dir_basis(theta):
    """x–z の面で z 軸から角 theta [rad] の向きを測るときの、+1 の状態と -1 の状態"""
    return (np.array([np.cos(theta / 2), np.sin(theta / 2)], dtype=complex),
            np.array([-np.sin(theta / 2), np.cos(theta / 2)], dtype=complex))

pairs = np.array([(1, 1), (1, -1), (-1, 1), (-1, -1)])
def joint_probs(psi, theta_a, theta_b):
    """A を角 theta_a、B を角 theta_b で測ったとき、(+1,+1), (+1,-1), (-1,+1), (-1,-1) が出る確率"""
    ua, ub = dir_basis(theta_a), dir_basis(theta_b)
    return np.array([abs(np.vdot(np.kron(va, vb), psi))**2 for va in ua for vb in ub])

def measure_pair(psi, theta_a, theta_b, n, rng):
    """A を角 theta_a、B を角 theta_b で n 回測るまね。A と B の結果（+1 か -1）の配列を返す"""
    p = joint_probs(psi, theta_a, theta_b)
    idx = rng.choice(4, size=n, p=p / p.sum())
    return pairs[idx, 0], pairs[idx, 1]

# 確かめ：+1 の状態は cosθ σz + sinθ σx の固有値 +1 の固有ベクトルか
t = np.radians(30)
up, dn = dir_basis(t)
sigma_t = np.cos(t) * sz + np.sin(t) * sx
print("固有値 +1 か →", np.allclose(sigma_t @ up, up), "／ 固有値 -1 か →", np.allclose(sigma_t @ dn, -dn))

rng = np.random.default_rng(1)
for deg in [0, 90, 30, 137]:
    A, B = measure_pair(phi_plus, np.radians(deg), np.radians(deg), 10000, rng)
    print(f"両方とも {deg:3d}° の向きで測る：A が +1 の割合 {np.mean(A == 1):.3f}、そろった割合 {np.mean(A == B):.3f}")
```

$|\Phi^+\rangle$ では、**2人が同じ向きを選びさえすれば、$x$–$z$ の面のどの向きでも結果が必ずそろいます**。それぞれの結果はいつも半々でたらめです（$y$ の向きでは、逆に必ず反対の結果になります。この回では $x$–$z$ の面の向きだけを使います）。

手袋の話で説明するなら、1組ごとに、どの向きで聞かれても答えられるように「向き $\theta$ で聞かれたら +1、$\theta'$ なら −1、…」という答えの表を、初めから2つとも同じものを持たせておけばよい、ということになります。このような「測る前から答えが決まっていて、まだ私たちが知らないだけ」の量を **隠れた変数** と呼びます。1935 年、アインシュタイン、ポドルスキー、ローゼンは、もつれた状態を使って、量子力学の記述は（隠れた変数を含まないので）不完全ではないかと問いました（3人の頭文字で EPR と呼ばれます）。「もつれ」という言葉を使ったのは、同じ 1935 年のシュレーディンガーです。この問いに、実験で白黒をつける方法を見つけたのがベル（1964 年）で、それを次の節で計算します。その前に、まず「信号は送れない」ことを確かめます。

### 片方だけの割合は、相手が何をしても変わらない

A を持つアリスと、B を持つボブが遠く離れているとします。アリスが向きを選んで測ると、射影の計算ではボブの側の状態も変わりました。では、アリスが向きの選び方で、ボブに何かを伝えられるでしょうか。

ボブにできるのは、自分の B を測ることだけです。ボブが角 $\theta_b$ で測って $+1$ が出る確率を、アリスが角 $\theta_a$ で測った場合（アリスの結果は分からないので、$+1$ と $-1$ の両方を足す）と、アリスが何もしない場合とで比べます。もつれたベル状態のほか、でたらめに作った、少しもつれた状態でも確かめます。

```python
rng = np.random.default_rng(2)
psi_rand = rng.normal(size=4) + 1j * rng.normal(size=4)
psi_rand /= np.linalg.norm(psi_rand)               # でたらめに作った 2 量子ビットの状態
theta_b = np.radians(30)                           # ボブは 30° の向きで測る
up_b, _ = dir_basis(theta_b)
PB_plus = np.kron(I2, np.outer(up_b, up_b.conj())) # 「B が +1」を取り出す行列

for name, psi in [("ベル状態 |Φ+>", phi_plus), ("でたらめな状態", psi_rand)]:
    print(f"{name}（もつれの目安 {concurrence(psi):.3f}）")
    print(f"  アリスは何もしない      ：ボブが +1 の確率 {np.vdot(psi, PB_plus @ psi).real:.4f}")
    for deg in [0, 45, 90, 160]:
        p = joint_probs(psi, np.radians(deg), theta_b)
        print(f"  アリスが {deg:3d}° の向きで測る：ボブが +1 の確率 {p[0] + p[2]:.4f}")
```

どの場合も、ボブの確率はまったく同じです。理由は短く書けます。アリスの2つの結果を足し合わせると、$|{+}_{\theta_a}\rangle\langle{+}_{\theta_a}| + |{-}_{\theta_a}\rangle\langle{-}_{\theta_a}| = I$（どの向きの2つの状態も、合わせると全部の成分をそろえる）なので、ボブの確率は $\langle\psi|\,I\otimes P_{b}\,|\psi\rangle$ になり、アリスの選んだ向きが式から消えます。ボブの手元の結果の並びは、アリスが何を測っても、測らなくても、同じ確率のでたらめな並びです。だから、**もつれを使って信号（情報）を送ることはできません**（このことは、信号を送れない定理と呼ばれます）。

そろっていることが分かるのは、アリスとボブが、あとで自分の結果の表を **ふつうの通信**（電話や光ファイバー。光より速くはない）で持ち寄って、1組ずつ比べたときだけです。例題3で、これを乱数で確かめます。

もつれを使った有名な仕組みに、**量子テレポーテーション**（1993 年にベネットらが提案）があります。もつれた1組と、ふつうの通信で送る2ビットを使って、1つの量子ビットの状態を相手の量子ビットに移す方法です。ふつうの通信の2ビットが届くまで相手は状態を取り出せないので、これも光より速く何かを送るものではありません。

### 測る順番によらない

遠く離れた2つの測定では、光でも連絡が間に合わないほど短い時間の差で測ると、相対論（教材8「特殊相対論」）によると、どちらが先かは見る人によって変わります。量子力学の予言は、それと食い違わないでしょうか。A を先に測ってから B、B を先に測ってから A、のそれぞれで、射影を続けて使って4つの組の確率を計算し、比べます。

```python
def sequential_probs(psi, theta_a, theta_b, first):
    """先に first（'A' か 'B'）を測り、射影してから、もう一方を測る。4つの組の確率を返す"""
    ua, ub = dir_basis(theta_a), dir_basis(theta_b)
    probs = []
    for va in ua:
        for vb in ub:
            PA = np.kron(np.outer(va, va.conj()), I2)
            PB = np.kron(I2, np.outer(vb, vb.conj()))
            P_first, P_second = (PA, PB) if first == "A" else (PB, PA)
            s = P_first @ psi
            p1 = np.vdot(s, s).real                # 先に測ったほうの確率
            if p1 < 1e-15:
                probs.append(0.0)
                continue
            s = P_second @ (s / np.sqrt(p1))       # 射影した後の状態で、もう一方を測る
            probs.append(p1 * np.vdot(s, s).real)
    return np.array(probs)

ta, tb = np.radians(20), np.radians(75)
print("A が先：", sequential_probs(phi_plus, ta, tb, "A"))
print("B が先：", sequential_probs(phi_plus, ta, tb, "B"))
print("同時に：", joint_probs(phi_plus, ta, tb))
```

3つは同じです。どちらを「先に測って状態を変えた」と計算しても、確かめられる結果（4つの組の確率）は同じになります。

### 「光より速く伝わる」ではない

もつれは、「片方を測ると、その瞬間に遠くのもう片方が変わる。だから何かが光より速く伝わる」と説明されることがあります。この言い方は誤解を招きます。この節の計算で言えることは、次のとおりです。

- 2人の結果の間の **相関**（そろい方）は、どれだけ離れていても量子力学の予言どおりに現れる。光でも連絡が間に合わないほど離して測った実験でも、そうなっている（後の実例）
- けれども、片方だけの結果の割合は、相手が何を測っても、測らなくても変わらない。**信号は送れない**ので、相対論の「光より速く情報は送れない」とは食い違わない
- 相関は、2人の結果をふつうの通信で持ち寄って、初めて見える
- 「A を測ったので B の状態が変わった」という射影の計算は、A の結果を知った人が、B の結果を予言するための計算の仕方で、どちらを先に測ったとして計算しても、確かめられる結果は同じ。その裏で実際に何が起きているのかの描き方は、第1部 第13回で見た測定問題と同じく、解釈によって違い、今も議論がある

### やってみよう

上の `sequential_probs` で、状態を `psi_rand` に、角をいろいろに変えて、A が先でも B が先でも同じ確率になることを確かめましょう。

## ベルの不等式：答えは測る前から決まっているのか

### 答えが前もって決まっているなら、$S \le 2$

アリスは2つの向き $a$、$a'$ のどちらかを、ボブは2つの向き $b$、$b'$ のどちらかを、1組ごとにでたらめに選んで測ります。結果は $\pm1$ です。向きの組ごとに、結果の積の平均（**相関**）

$$
E(a, b) = (\text{そろった割合}) - (\text{そろわなかった割合}) = \langle s_a\, s_b\rangle
$$

を求め、次の組み合わせを作ります（クラウザー、ホーン、シモニー、ホルトが 1969 年に、ベルの考えを実験しやすい形にしたもので、頭文字から **CHSH** の不等式と呼ばれます）。

$$
S = E(a, b) + E(a, b') + E(a', b) - E(a', b')
$$

ここで、手袋のように「1組ごとに、4つの向きへの答え $A, A', B, B'$（どれも $\pm1$）が前もって決まっている」と考えます。さらに、アリスの答えはボブがどちらの向きを選んだかによらない（**局所性**。遠くの選び方に影響されない）、向きの選び方と答えの表は無関係（でたらめに選ぶ）、とします。すると1組ごとに

$$
AB + AB' + A'B - A'B' = A(B + B') + A'(B - B')
$$

で、$B$ と $B'$ は $\pm1$ なので、$B + B'$ と $B - B'$ の片方は 0、もう片方は $\pm2$ です。つまり1組ごとの値は $+2$ か $-2$ で、その平均の $S$ は、どんな表の配り方をしても

$$
-2 \le S \le 2
$$

です。これが **ベルの不等式**（CHSH の形）です。16 通りの表を全部試して確かめます。

```python
values = set()
for A0, A1, B0, B1 in itertools.product([1, -1], repeat=4):   # A, A', B, B' の 16 通り
    values.add(A0 * B0 + A0 * B1 + A1 * B0 - A1 * B1)
print("1組ごとの値としてありうるもの：", sorted(values))
```

### 量子力学では $S = 2\sqrt2$

$|\Phi^+\rangle$ で、A を角 $\theta_a$、B を角 $\theta_b$ で測ったときの相関は、$(\cos\theta_a\sigma_z + \sin\theta_a\sigma_x)\otimes(\cos\theta_b\sigma_z + \sin\theta_b\sigma_x)$ の期待値です。SymPy で計算します（`TensorProduct` は、記号の行列のテンソル積を作る関数です）。

```python
from sympy.physics.quantum import TensorProduct
t_a, t_b = sp.symbols("theta_a theta_b", real=True)
sz_s, sx_s = sp.Matrix([[1, 0], [0, -1]]), sp.Matrix([[0, 1], [1, 0]])
def sigma_dir_sym(t):
    return sp.cos(t) * sz_s + sp.sin(t) * sx_s
phi_plus_sym = sp.Matrix([1, 0, 0, 1]) / sp.sqrt(2)
E_sym = (phi_plus_sym.T * TensorProduct(sigma_dir_sym(t_a), sigma_dir_sym(t_b)) * phi_plus_sym)[0]
print("E(θa, θb) =", sp.simplify(sp.trigsimp(E_sym)))
```

$E = \cos(\theta_a - \theta_b)$ で、2人の向きの差だけで決まります。差が 0 なら $E = 1$（必ずそろう）、$90°$ なら 0（無関係）、$180°$ なら $-1$（必ず逆）です。

$a = 0°$、$a' = 90°$、$b = 45°$、$b' = -45°$ と選ぶと、4つの差は $-45°$、$45°$、$45°$、$135°$ なので

$$
S = \cos45° + \cos45° + \cos45° - \cos135° = 4\times\frac{1}{\sqrt2} = 2\sqrt2 \approx 2.83
$$

で、古典の上限 2 を超えます。

比べるために、隠れた変数の模型を1つ作ります。1組ごとに、でたらめな角 $\lambda$ を2つに同じだけ持たせ、向き $\theta$ で聞かれたら $\cos(\theta - \lambda)$ の符号を答える模型です（同じ向きなら必ずそろい、どの向きでも $\pm1$ が半々、という点は $|\Phi^+\rangle$ と同じです）。相関の曲線を比べます。

```python
rng = np.random.default_rng(4)
lam = rng.uniform(0, 2 * np.pi, 200000)            # 1組ごとの隠れた変数（角）
def hidden_answer(theta, lam):
    """隠れた変数の模型：向き theta で聞かれたら cos(theta - λ) の符号を答える"""
    return np.sign(np.cos(theta - lam))

diff_deg = np.linspace(0, 180, 181)
E_qm = np.cos(np.radians(diff_deg))
E_hv = np.array([np.mean(hidden_answer(0.0, lam) * hidden_answer(np.radians(d), lam)) for d in diff_deg])

plt.figure(figsize=(7.5, 4.2))
plt.plot(diff_deg, E_qm, lw=2, label="量子力学（|Φ+>）：cos(θa − θb)")
plt.plot(diff_deg, E_hv, "--", lw=2, label="隠れた変数の模型（乱数）")
plt.axhline(0, color="gray", lw=0.8)
for d in [45, 135]:
    plt.axvline(d, color="gray", ls=":", lw=1)
plt.xlabel("2人の向きの差 θa − θb [°]")
plt.ylabel("相関 E（単位なし）")
plt.title("向きの差と、結果の相関")
plt.legend()
plt.grid(alpha=0.3)
plt.show()

a, a2, b, b2 = np.radians([0, 90, 45, -45])
def S_value(E):
    """相関の関数 E(θa, θb) から CHSH の S を作る"""
    return E(a, b) + E(a, b2) + E(a2, b) - E(a2, b2)
S_qm = S_value(lambda x, y: np.cos(x - y))
S_hv = S_value(lambda x, y: np.mean(hidden_answer(x, lam) * hidden_answer(y, lam)))
print(f"量子力学：S = {S_qm:.4f}（2√2 = {2 * np.sqrt(2):.4f}）")
print(f"隠れた変数の模型：S = {S_hv:.4f}")
```

模型の相関は直線（$1 - 2|\theta_a - \theta_b|/\pi$）で、差が $0°$、$90°$、$180°$ では量子力学と同じですが、その間では量子力学の曲線のほうが「強く」そろいます。点線の $45°$ と $135°$ で差が出て、模型の $S$ はちょうど 2、量子力学は $2\sqrt2$ です。ベルの不等式の大事な点は、この模型に限らず、**前もって答えが決まっている（局所的な隠れた変数の）どんな模型でも $S \le 2$** だということです（上の 16 通りの計算）。

### 4つの向きを選び直しても、$2\sqrt2$ を超えない

4つの角をいろいろ変えて、量子力学の $S$ の最大を数値で探します（`scipy.optimize.minimize` は、関数が小さくなる所を探す関数です。$-S$ を小さくして $S$ の最大を探します）。

```python
def minus_S(angles):
    a_, a2_, b_, b2_ = angles
    E = lambda x, y: np.cos(x - y)
    return -(E(a_, b_) + E(a_, b2_) + E(a2_, b_) - E(a2_, b2_))

rng = np.random.default_rng(5)
best = max(-minimize(minus_S, rng.uniform(0, 2 * np.pi, 4)).fun for _ in range(20))
print(f"S の最大（数値で探したもの）：{best:.4f}、2√2 = {2 * np.sqrt(2):.4f}")
```

量子力学でも $S$ は $2\sqrt2$ を超えません（チレルソンが 1980 年に示した上限です）。古典の 2、量子の $2\sqrt2$、そして数学的には $S$ は最大 4 までありえますが、自然はその間の $2\sqrt2$ で止まっています。

### 乱数で実験をまねる

実際の実験では、相関は数えた割合から求めるので、ばらつきがあります。4つの向きの組をそれぞれ 2000 組ずつ測るまねをして、$S$ を求めます。$E$ の推定のばらつきは、1組の値 $s_a s_b$ のばらつきから $\sqrt{(1 - E^2)/N}$ ほどです（第20回の割合のばらつきと同じ考え方）。

```python
rng = np.random.default_rng(6)
n_each = 2000
settings = [(+1, a, b), (+1, a, b2), (+1, a2, b), (-1, a2, b2)]   # S の符号と向きの組
S_est, var = 0.0, 0.0
for sign, ta_, tb_ in settings:
    A, B = measure_pair(phi_plus, ta_, tb_, n_each, rng)
    E = np.mean(A * B)
    S_est += sign * E
    var += (1 - E**2) / n_each
    print(f"向き ({np.degrees(ta_):4.0f}°, {np.degrees(tb_):4.0f}°)：相関 E = {E:+.3f}（量子力学の予言 {np.cos(ta_ - tb_):+.3f}）")
print(f"S = {S_est:.3f} ± {np.sqrt(var):.3f}（2 を超えた量は、ばらつきの {(S_est - 2) / np.sqrt(var):.0f} 倍）")
```

2000 組ずつでも、$S$ は 2 をはっきり超えます。

### 何が否定されたのか

実験で $S > 2$ になれば、「答えは測る前から決まっていた（隠れた変数）」「遠くの選び方に影響されない（局所性）」「向きはでたらめに選べる」をすべて保った説明は成り立ちません。言い切れるのはここまでです。

- ベルの不等式の破れは、**信号が光より速く送れることを意味しない**（前の節で見たとおり、信号は送れない）
- どの仮定を捨てるべきか（答えが前もって決まっていない、と考えるのか、別の見方をするのか）は、解釈によって違い、今も議論がある。どの解釈でも、実験の結果と、量子力学の確率の計算は同じ

### やってみよう

上の `a, a2, b, b2` を、$a = 0°$、$a' = 90°$、$b = 30°$、$b' = -30°$ などに変えて、量子力学と隠れた変数の模型の $S$ がどう変わるかを見ましょう。模型の $S$ は 2 を超えるでしょうか。

## 量子コンピュータの入り口

### $n$ 個の量子ビットは、$2^n$ 成分

量子ビットが3つなら、組は $|000\rangle$ から $|111\rangle$ の 8 通りで、状態は8成分のベクトルです。$n$ 個なら $2^n$ 成分です。ふつうのコンピュータでこの状態をそのまま覚えるには、複素数1つに 16 バイト（実部と虚部に 8 バイトずつ）として、$16\times 2^n$ バイトが必要です。

```python
for n_q in [1, 2, 10, 20, 30, 40, 50]:
    nbytes = 16 * 2.0**n_q
    print(f"量子ビット {n_q:2d} 個：成分 2^{n_q} = {2.0**n_q:.3g} 個、メモリ {nbytes:.3g} バイト（{nbytes / 1e9:.3g} GB）")
print(f"量子ビット 300 個：成分 2^300 = {2.0**300:.3g} 個")
```

30 個で約 17 GB（大きめのパソコンのメモリ）、50 個で約 $1.8\times10^{16}$ バイト（18 ペタバイト。とても大きな計算機でも難しい）、300 個では成分の数が、観測できる宇宙の原子の数（よく言われる見積もりで $10^{80}$ ほど）を超えます。もつれていない状態なら、1つずつの2成分を並べるだけ（$2n$ 個の数）で済みますが、もつれた状態はそうはいきません。量子コンピュータの考えは、この大きな状態を、自然に計算させようというものです（量子の系をまねるには量子の系を使えばよい、という 1982 年のファインマンの提案が出発点の1つです）。

### 回路を行列で動かす

$n$ 個の量子ビットのうち1つにゲートを掛ける行列と、CNOT の行列を作る関数を用意します。ゲートを並べたもの（**量子回路**）は、行列を順に掛けるだけで動かせます。

CNOT の関数では、整数をビットの並びとして扱います。`i >> k` は2進数で右へ $k$ 桁ずらす、`& 1` は一番下の桁を取り出す、`1 << k` は 1 を左へ $k$ 桁ずらした数（$2^k$）、`^` は排他的論理和（ここでは、決まった桁の 0 と 1 を入れかえるのに使います）です。左の量子ビット（0 番）が、2進数の一番上の桁です。

```python
def on_qubit(gate, k, n):
    """n 個の量子ビットのうち k 番目（左が 0 番）にだけ gate を掛ける 2^n×2^n の行列"""
    out = np.array([[1]], dtype=complex)
    for j in range(n):
        out = np.kron(out, gate if j == k else I2)
    return out

def cnot_n(n, c, t):
    """n 個の量子ビットで、c 番目が 1 のときだけ t 番目を反転する CNOT の行列"""
    dim = 2**n
    U = np.zeros((dim, dim), dtype=complex)
    for i in range(dim):
        bit_c = (i >> (n - 1 - c)) & 1                 # c 番目の量子ビットの値
        j = i ^ (1 << (n - 1 - t)) if bit_c else i     # 1 なら t 番目を反転
        U[j, i] = 1
    return U

def basis_label(i, n):
    return "|" + format(i, f"0{n}b") + ">"            # 番号 i を n 桁の2進数で書く

print("2 個のときの CNOT と同じか →", np.allclose(cnot_n(2, 0, 1), CNOT))

# 3 個すべてに H を掛ける：8 通りが均等に重なる
n_q = 3
psi = np.zeros(2**n_q, dtype=complex)
psi[0] = 1                                         # |000>
for k in range(n_q):
    psi = on_qubit(Had, k, n_q) @ psi
for i, c in enumerate(psi):
    print(f"{basis_label(i, n_q)} の成分 {c.real:+.4f}")
rng = np.random.default_rng(7)
shots = rng.choice(2**n_q, size=10, p=abs(psi)**2)
print("10 回測った結果：", [basis_label(i, n_q) for i in shots])
```

$H$ を3つ掛けると、8通りが同じ大きさで重なった状態になります。「8通りを同時に持っている」とも言えますが、**測ると、8通りのうち1つがでたらめに出るだけ** です。これだけでは、8通りの答えを一度に読み出すことはできません。量子コンピュータの計算は、ゲートで位相をうまく操り、**干渉**（第20回の「$H$、位相、$H$」で 0 の確率が $\cos^2(\varphi/2)$ になったもの）で、欲しい答えの確率を大きく、ほかを小さくするように組み立てます。その一番小さな例を見ます。

### ドイチュのアルゴリズム

0 か 1 を入れると 0 か 1 を返す関数 $f$ が、中の見えない箱に入っているとします。ありうる関数は4つです。

| 関数 | $f(0)$ | $f(1)$ | 種類 |
|---|---|---|---|
| $f(x) = 0$ | 0 | 0 | 一定 |
| $f(x) = 1$ | 1 | 1 | 一定 |
| $f(x) = x$ | 0 | 1 | つり合い |
| $f(x) = 1 - x$ | 1 | 0 | つり合い |

問いは「$f$ は一定か、つり合い（$f(0) \ne f(1)$）か」です（ドイチュが 1985 年に考えた問題です）。ふつうのやり方では、$f(0)$ と $f(1)$ の両方を聞かないと分からないので、箱を **2回** 使います。

量子の箱は、2つの量子ビットに $|x\rangle|y\rangle \to |x\rangle|y \oplus f(x)\rangle$（$\oplus$ は 2 で割った余りの足し算、つまり $f(x) = 1$ なら $y$ を反転）とはたらくユニタリな行列 $U_f$ だとします。量子の方法（ドイチュのアルゴリズム）は次のとおりです。ここで使うのは、1998 年にクリーブらが示した、必ず答えが出る形です（1985 年のドイチュの元の方法は、半分の確率でしか答えが出ませんでした。1992 年には、ドイチュとジョサが、入力が $n$ ビットの関数に広げています）。

1. $|0\rangle|1\rangle$ から始め、両方に $H$ を掛ける
2. 箱 $U_f$ を **1回だけ** 使う
3. A に $H$ を掛けて、A を測る。0 なら一定、1 ならつり合い

```python
def U_box(f):
    """|x>|y> を |x>|y XOR f(x)> に移す 4×4 の行列"""
    U = np.zeros((4, 4), dtype=complex)
    for x in (0, 1):
        for y in (0, 1):
            U[2 * x + (y ^ f(x)), 2 * x + y] = 1
    return U

funcs = {"f(x) = 0（一定）": lambda x: 0,
         "f(x) = 1（一定）": lambda x: 1,
         "f(x) = x（つり合い）": lambda x: x,
         "f(x) = 1 - x（つり合い）": lambda x: 1 - x}
for name, f in funcs.items():
    psi = np.kron(Had, Had) @ np.kron(ket0, ket1)  # 1. 両方に H
    psi = U_box(f) @ psi                           # 2. 箱を 1 回だけ使う
    rA = bloch_A(psi)                              # このときの A のブロッホベクトル
    psi = np.kron(Had, I2) @ psi                   # 3. A に H
    p0 = abs(psi[0])**2 + abs(psi[1])**2           # A で 0 が出る確率
    print(f"{name:22s} 箱の後の A のブロッホベクトル {rA}、最後に A で 0 が出る確率 {p0:.3f}")
```

一定の関数では必ず 0、つり合いの関数では必ず 1 が出て、箱を1回使うだけで見分けられました。

しくみは干渉です。B を $|-\rangle = (|0\rangle - |1\rangle)/\sqrt2$ にしておくと、$f(x) = 1$ のとき B の反転は $|-\rangle \to -|-\rangle$ で、符号 $(-1)^{f(x)}$ が A の成分 $|x\rangle$ のほうに付きます。A は $\big((-1)^{f(0)}|0\rangle + (-1)^{f(1)}|1\rangle\big)/\sqrt2$ になり、一定なら（全体の位相を除いて）$|+\rangle$、つり合いなら $|-\rangle$ です。上の出力で、箱の後の A のブロッホベクトルが $+x$ か $-x$ になっていることがそれです。最後の $H$ が $x$ 軸と $z$ 軸を入れかえるので、0 か 1 かで読めます（第20回の「$H$ を掛けてから測ると $x$ の成分を測ったことになる」）。$f(0)$ と $f(1)$ のそれぞれの値は分からないままで、**分かるのは「同じか違うか」という全体の性質だけ** です。

### 何でも速くなるわけではない

ドイチュの方法は、2回が1回になるだけの、考え方を見せるための例です。量子コンピュータについては、次のことを正しく押さえておきます。

- **$2^n$ 通りを同時に計算して、全部の答えを読み出せるわけではない**。測って出るのは $n$ ビットだけ。干渉をうまく使える問題でだけ、速くなる
- 速くなることが知られているのは、特別な形の問題。例えば、大きな数の素因数分解（ショアの方法、1994 年）は、知られている最も速いふつうの方法よりもけた違いに速い（ただし、ふつうのコンピュータで速く解く方法が無いことは、証明されていない）。並びの無いデータから1つを探す問題（グローバーの方法、1996 年）は、$N$ 個に対して約 $N$ 回が約 $\sqrt N$ 回になる（けた違いではなく、平方根の速さ）。量子の系（分子や物質）をまねる計算も、速くなると期待されている
- 表計算や文書作り、ふつうの足し算・掛け算のような多くの仕事は、速くならない
- 量子コンピュータで計算できることは、この回でしたように、ふつうのコンピュータでも行列の計算で（時間とメモリをかければ）まねられる。違うのは「計算できるか」ではなく、「どれくらいの時間で計算できるか」
- 実物の量子ビットは、まわりとのやり取りで重ね合わせやもつれがくずれる（第20回の実例）。大きな計算には、誤りを見つけて直すしくみ（量子誤り訂正）が要り、そのために多くの量子ビットが必要になる。役に立つ規模の計算は、今も研究と開発の途中

### やってみよう

ドイチュの方法で、手順3の $H$ を掛けずに A を測ると、一定とつり合いを見分けられるでしょうか（コードの `psi = np.kron(Had, I2) @ psi` の行を消して、`p0` を見てください）。見分けられないなら、それはなぜでしょうか。

## 実例：ベルの不等式を実験で確かめる

ベルの不等式は、思考実験ではなく、実際に確かめられてきました。主なものだけ書きます。

- 1972 年、フリードマンとクラウザーが、カルシウムの原子から出る光子の組の偏光で、ベルの不等式の破れを初めて確かめた
- 1982 年、アスペらは、光子が飛んでいる間に、測る偏光の向きを切り替える実験をした。ただし、向きの切り替えが本当にでたらめではなかったことや、光子の多くが検出されなかったことなど、隠れた変数で説明する余地（**抜け穴**）が残っていた
- 2015 年、オランダのデルフトのチーム（ダイヤモンドの中の欠陥の電子のスピン。第20回の実例で名前を挙げたもの）と、ウィーンと米国 NIST のチーム（光子）が、2つの主な抜け穴を同時にふさいだ実験を発表した。1つは **連絡の抜け穴**（向きを選んでから結果が出るまでに、光の速さで相手に連絡が届いてしまう）、もう1つは **検出の抜け穴**（検出された一部の組だけで数えると、選ばれ方によっては隠れた変数でも $S > 2$ に見えうる）
- 2022 年のノーベル物理学賞は、アスペ、クラウザー、ツァイリンガーの3人に、「もつれた光子を使った実験で、ベルの不等式の破れを確かめ、量子情報科学を切り開いた」ことに対して贈られた

偏光では、偏光板の角の差 $\alpha$ に対して相関が $\cos 2\alpha$ になり、この回のスピンの式の角をちょうど半分にしたものです（第20回で、偏光の向き $\alpha$ がブロッホ球の角 $2\alpha$ に当たったのと同じ）。

デルフトの実験（Hensen ら、Nature 526, 682 (2015)）では、2つの電子のスピンを約 1.3 km 離して置き、245 組を測って $S = 2.42 \pm 0.20$ でした。数を確かめます。

```python
c = const.c                                        # 光の速さ [m/s]（scipy.constants）
L = 1.3e3                                          # 2つの場所の距離 [m]（およそ）
print(f"1.3 km を光が進む時間：{L / c * 1e6:.1f} μs")
S_exp, dS = 2.42, 0.20
print(f"S = {S_exp} ± {dS}：2 を超えた量は、ばらつきの {(S_exp - 2) / dS:.1f} 倍。量子力学の上限 2√2 = {2 * np.sqrt(2):.2f}")
```

1.3 km を光が進むのに約 4.3 μs かかるので、その間に向きを選んで結果を記録し終えれば、片方の選び方が光の速さでもう片方に伝わることはありません。$S = 2.42$ は 2 を超えていますが、ばらつきの約2倍で、この1つの実験だけでは十分に確かとは言えません。同じ年の光子の2つの実験は、ずっと多くの組を測り、はるかに確かな破れを得ています。$2\sqrt2 \approx 2.83$ に届かないのは、装置の不完全さ（もつれた状態がくずれていることなど）のためです。

もつれは暗号にも使われます。第1部 第13回の BB84 は1つずつの光子の偏光を使いましたが、もつれた光子の組を2人に配り、ベルの不等式の破れで盗み見が無いことを確かめる方法も、1991 年にエカートが提案しています。

## 例題

### 例題1

$|01\rangle$、$|10\rangle$、$|11\rangle$ のそれぞれから始めて、$H\otimes I$、CNOT をこの順に掛けた状態を求め、4つのベル状態 $|\Phi^\pm\rangle$、$|\Psi^\pm\rangle$ のどれになるかを答えましょう。それぞれの `concurrence` を求め、両方を 0/1 で 1000 回測るまね（`measure_z_both`）をして、A と B がそろった割合を求めてください。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。NumPy で、4成分の状態ベクトルに、A にだけ H を掛ける 4×4 の行列はどう作りますか。」

### 例題2

$|\Phi^+\rangle$ の量子力学の相関 $\cos\Delta$ と、隠れた変数の模型の相関 $1 - 2\Delta/\pi$（$0 \le \Delta \le \pi$、$\Delta$ は2人の向きの差）の差 $\cos\Delta - (1 - 2\Delta/\pi)$ を、$0° \le \Delta \le 90°$ でグラフに描きましょう。差がいちばん大きくなる $\Delta$ と、そのときの差を、(1) 数値で、(2) 微分して 0 になる所から式で、求めてください。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。cos Δ − 1 + 2Δ/π を Δ で微分すると、何になりますか。」

### 例題3

$|\Phi^+\rangle$ の組を 20000 組用意し、アリスは1組ごとにでたらめに $z$（$0°$）か $x$（$90°$）を選んで測り、ボブはいつも $z$（$0°$）で測ります（`measure_pair` を使う）。(1) アリスが $z$ を選んだ組と $x$ を選んだ組のそれぞれで、ボブが $+1$ を得た割合を求めましょう。(2) さらに、それぞれをアリスの結果（$+1$ か $-1$）で分けて、ボブが $+1$ を得た割合を求めましょう。(1) と (2) の結果から、ボブが自分の結果だけで、アリスがどちらの向きを選んだかを知ることができるかを説明してください。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。NumPy で、配列のうち条件を満たす要素だけを選ぶには、どう書けばよいですか。」

### 例題4

3つの量子ビットを $|000\rangle$ から始め、0 番に $H$、次に CNOT（0 番が制御、1 番が標的）、次に CNOT（0 番が制御、2 番が標的）をこの順に掛けます（`on_qubit` と `cnot_n` を使う）。(1) できた8成分の状態のうち、0 でない成分を書き出しましょう。(2) 1000 回測るまねをして、出た結果の種類と回数を数えましょう。(3) 0 番の量子ビットだけのブロッホベクトル（$\langle\sigma\otimes I\otimes I\rangle$）を求め、この状態が「0 番の状態 $\otimes$ 残り2つの状態」に分けて書けるかを答えてください。

```python
# ここに書いてみよう
```

詰まったら AI にこう聞いてみよう：「答えは言わずに、ヒントを1つだけください。量子ビットが1つだけ決まった状態にあるとき、そのブロッホベクトルの長さはいくつですか。」

## この回のポイント

- 2つの量子ビットの状態は4成分（$n$ 個なら $2^n$ 成分）で、別々に用意した2つはテンソル積（`np.kron`）。積の形に分けて書けない状態が量子もつれで、$2|c_{00}c_{11} - c_{01}c_{10}|$ で見分けられる。重ね合わせともつれは別のことで、もつれを作るには2つをつなぐゲート（CNOT など）が要る。ベル状態の片方だけはブロッホ球の中心で、決まった向きをもたない
- $|\Phi^+\rangle$ の2つは、（$x$–$z$ の面の）同じ向きで測れば離れていても必ずそろう。けれども片方だけの結果の割合は、相手が何をしても変わらないので、信号は送れない。そろい方はふつうの通信で結果を持ち寄って初めて分かる。「光より速く何かが伝わる」と言うのは誤解を招く
- 答えが前もって決まっている局所的な模型では CHSH の $S \le 2$、量子力学では最大 $2\sqrt2$ で、実験（1972 年から、2015 年に抜け穴をふさいだもの、2022 年のノーベル賞）は量子力学に合う。量子コンピュータは干渉ともつれを使って一部の問題を速く解くが（ドイチュ、ショア、グローバー）、何でも速くなるわけではない

## 解答

### 例題1の解答

```python
rng = np.random.default_rng(11)
bells = {"Φ+": (ket00 + ket11) / np.sqrt(2), "Φ-": (ket00 - ket11) / np.sqrt(2),
         "Ψ+": (ket01 + ket10) / np.sqrt(2), "Ψ-": (ket01 - ket10) / np.sqrt(2)}
for lab, v in zip(labels, [ket00, ket01, ket10, ket11]):
    out = CNOT @ np.kron(Had, I2) @ v              # 先に H⊗I、次に CNOT
    name = [k for k, bv in bells.items() if np.allclose(out, bv)][0]
    a, b = measure_z_both(out, 1000, rng)
    print(f"{lab} から：{out.real} = |{name}>、もつれの目安 {concurrence(out):.3f}、そろった割合 {np.mean(a == b):.3f}")
```

$|00\rangle \to |\Phi^+\rangle$、$|01\rangle \to |\Psi^+\rangle$、$|10\rangle \to |\Phi^-\rangle$、$|11\rangle \to |\Psi^-\rangle$ です。どれも `concurrence` は 1 で、同じだけもつれています。0/1 で測ると、$|\Phi^\pm\rangle$ は必ずそろい（割合 1）、$|\Psi^\pm\rangle$ は必ず逆になります（割合 0）。始めの B の値が、そろうか逆かを決め、始めの A の値が、$H$ を通って $\pm$ の符号を決めています。

### 例題2の解答

```python
D = np.linspace(0, np.pi / 2, 9001)
gap = np.cos(D) - (1 - 2 * D / np.pi)
k = np.argmax(gap)
D_formula = np.arcsin(2 / np.pi)
gap_formula = np.cos(D_formula) - 1 + 2 * D_formula / np.pi

plt.figure(figsize=(7, 3.8))
plt.plot(np.degrees(D), gap, lw=2)
plt.axvline(np.degrees(D_formula), color="gray", ls=":", label=f"Δ = arcsin(2/π) = {np.degrees(D_formula):.1f}°")
plt.xlabel("2人の向きの差 Δ [°]")
plt.ylabel("相関の差（量子 − 模型、単位なし）")
plt.title("量子力学と隠れた変数の模型の、相関の差")
plt.legend()
plt.grid(alpha=0.3)
plt.show()
print(f"(1) 数値：Δ = {np.degrees(D[k]):.2f}°、差 {gap[k]:.4f}")
print(f"(2) 式  ：Δ = {np.degrees(D_formula):.2f}°、差 {gap_formula:.4f}")
```

微分すると $-\sin\Delta + 2/\pi$ で、これが 0 になるのは $\sin\Delta = 2/\pi$、つまり $\Delta = \arcsin(2/\pi) \approx 39.5°$ です。そのときの差は約 0.21 です。CHSH で使った $45°$ はこの近くで、差は $\cos45° - 1/2 \approx 0.21$ とほぼ同じ大きさです。CHSH では、この差が3つの項と、引き算の項（$135°$ で、符号が逆の同じ大きさの差）で4回たまり、$2 + 4\times0.207 \approx 2.83$ になります。

### 例題3の解答

```python
rng = np.random.default_rng(13)
n3 = 20000
choice = rng.integers(0, 2, n3)                    # 0 なら z（0°）、1 なら x（90°）
A3, B3 = np.zeros(n3, dtype=int), np.zeros(n3, dtype=int)
for k, theta in enumerate([0.0, np.pi / 2]):
    sel = choice == k
    A3[sel], B3[sel] = measure_pair(phi_plus, theta, 0.0, sel.sum(), rng)

for k, name in enumerate(["z", "x"]):
    sel = choice == k
    print(f"(1) アリスが {name} を選んだ組（{sel.sum()} 組）：ボブが +1 の割合 {np.mean(B3[sel] == 1):.3f}")
    for a_out in (1, -1):
        sub = sel & (A3 == a_out)
        print(f"(2)    そのうちアリスが {a_out:+d}：ボブが +1 の割合 {np.mean(B3[sub] == 1):.3f}")
```

(1) ボブが $+1$ を得た割合は、アリスが $z$ を選んでも $x$ を選んでも、約 0.5 で、区別できません。(2) アリスの結果で分けると、アリスが $z$ のときは、アリスが $+1$ ならボブも必ず $+1$（割合 1）、$-1$ なら必ず $-1$（割合 0）で、強い相関があります。アリスが $x$ のときは、どちらでも約 0.5 で相関はありません（$E = \cos90° = 0$）。

(2) の分け方をするには、1組ごとのアリスの向きと結果の表が必要で、それはふつうの通信で送ってもらうしかありません。ボブが自分の結果だけで見られるのは (1) で、そこには違いが無いので、アリスの選んだ向きを知ることはできません。

### 例題4の解答

```python
n4 = 3
psi4 = np.zeros(2**n4, dtype=complex)
psi4[0] = 1                                        # |000>
psi4 = on_qubit(Had, 0, n4) @ psi4                 # 0 番に H
psi4 = cnot_n(n4, 0, 1) @ psi4                     # CNOT（0 → 1）
psi4 = cnot_n(n4, 0, 2) @ psi4                     # CNOT（0 → 2）
print("(1) 0 でない成分：")
for i, c in enumerate(psi4):
    if abs(c) > 1e-12:
        print(f"    {basis_label(i, n4)}：{c.real:+.4f}")

rng = np.random.default_rng(14)
shots = rng.choice(2**n4, size=1000, p=abs(psi4)**2)
counts = np.bincount(shots, minlength=2**n4)       # 番号ごとの回数を数える
print("(2)", {basis_label(i, n4): int(cnt) for i, cnt in enumerate(counts) if cnt > 0})

r0 = np.array([np.vdot(psi4, on_qubit(s, 0, n4) @ psi4).real for s in (sx, sy, sz)])
print("(3) 0 番だけのブロッホベクトル：", r0, "長さ", round(np.linalg.norm(r0), 4))
```

(1) $(|000\rangle + |111\rangle)/\sqrt2$ で、成分は $|000\rangle$ と $|111\rangle$ に $1/\sqrt2 \approx 0.707$ ずつです（3つの量子ビットのもつれた状態で、GHZ 状態と呼ばれます）。(2) 出るのは 000 と 111 だけで、およそ半々です。3つの結果は必ずそろいます。(3) 0 番のブロッホベクトルは $\vec 0$（長さ 0）です。もし「0 番の状態 $\otimes$ 残りの状態」と分けて書けるなら、0 番は1つの決まった状態にあり、ブロッホベクトルの長さは 1 になるはずです。長さが 0 なので、分けて書けません。0 番は、残りの2つともつれています。

次の回：第22回「同じ粒子が2つ以上あるとき（フェルミ粒子とボース粒子、パウリの原理）」
