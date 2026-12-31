---
n: 12
title: Position encoding and length generalisation
blurb: Attention sees a set of tokens, not a sequence. Six ways to tell it about order, and what happens when the text gets longer than anything seen in training.
part: Long context and inference
weeks: Weeks 2 and 12
pdf: ["Week 12/Week12_LLM_Notes.pdf", "Week 2/week2_notes_improved.pdf"]
---
## Why attention needs positions

:::idea
Attention compares every token with every other token and adds up the results. Adding does not care about order, so "dog bites man" and "man bites dog" produce the same vectors for each word. Position encoding is how order gets in.
:::

Let $P$ be a permutation matrix that shuffles the rows of $X$. Then $Q'=PQ$, $K'=PK$, $V'=PV$ and

$$\text{softmax}\!\left(\frac{PQK^\top P^\top}{\sqrt d}\right)PV = P\,\text{softmax}\!\left(\frac{QK^\top}{\sqrt d}\right)P^\top P V = PO .$$

A row-wise softmax commutes with permuting rows and columns, and $P^\top P=I$. The output is the old output, shuffled. This property is called **permutation equivariance**: no order information was used anywhere.

:::intuition
Think of a meeting where everyone hands in a written note at once. You know who said what, but not who spoke first. Position encoding is a timestamp on each note. The analogy stops at one point: most methods here do not stamp the note, they change how strongly two people listen to each other depending on how far apart they sit.
:::

## Absolute position encoding

The original Transformer gives each position its own vector and adds it once, at the input:

$$h_i = x_i + p_i,\qquad PE(i,2k)=\sin(i\,\omega_k),\quad PE(i,2k{+}1)=\cos(i\,\omega_k),\quad \omega_k=10000^{-2k/d_{model}} .$$

Dimensions $2k$ and $2k+1$ share a frequency. Frequencies fall geometrically from $\omega_0=1$ (wavelength $2\pi$) to about $1/10000$ (wavelength about $2\pi\cdot10^4$).

::viz{name=12-sinusoid}

:::intuition[a binary clock made of waves]
Count in binary: the last bit flips every step, the next every two steps, the next every four. Sinusoids are a smooth version. Fast waves separate neighbours, slow waves separate distant positions, and together they give every position a unique, bounded code.
:::

**Why not simpler ideas?** Using the raw index $i$ makes values grow without limit and swamps the word embedding. Dividing by the length makes the step size depend on the sentence. One-hot vectors make every pair of positions equally far apart, so "next to" and "far from" look identical.

:::derive[shifting by k is a rotation]
For one frequency pair and a shift $k$:

$$\begin{bmatrix}\sin((i+k)\omega)\\\cos((i+k)\omega)\end{bmatrix}=\begin{bmatrix}\cos k\omega&\sin k\omega\\-\sin k\omega&\cos k\omega\end{bmatrix}\begin{bmatrix}\sin i\omega\\\cos i\omega\end{bmatrix}$$

So $p_{i+k}$ is a fixed linear map of $p_i$ that depends only on $k$. The authors hoped this would let the model attend by relative position. For additive encodings that hope did not work out. RoPE makes the same rotation do the real work.
:::

The squared norm is constant: each pair contributes $\sin^2+\cos^2=1$, so $\lVert p_i\rVert^2=d/2$. The dot product $p_i\cdot p_{i+k}=\sum_k\cos(k\omega)$ depends only on the offset, but it **oscillates**. It does not fall steadily with distance.

::viz{name=f12-clocks}

### Learned absolute encoding

BERT, RoBERTa, the GPT series, BART and OPT replace the formula with a trainable table $P\in\mathbb R^{T\times d_{model}}$ and use $h_i=x_i+P[i]$. BERT's table is $512\times768$. Nothing links row 3 to row 4; they are independent parameters.

## What can be changed

| Choice in the original | Alternative | Where it leads |
|---|---|---|
| encode absolute positions $(0,1,2,3)$ | encode offsets $(-2,-1,0,1)$ | Shaw, T5, Transformer-XL, RoPE, ALiBi |
| add $p_i$ to $x_i$ | multiply | RoPE, complex embeddings |
| inject at the input | inject into the attention score | T5 bias, ALiBi |
| fixed formula | learn the values | BERT, GPT, BART, OPT |

| | Fixed formula | Learned |
|---|---|---|
| **Absolute** | original Transformer | BERT, GPT-1/2/3, BART, OPT |
| **Relative** | LLaMA, GPT-J, PaLM (RoPE); BLOOM (ALiBi) | T5, Transformer-XL (its $u,v$) |

## Three limits of absolute encoding

**1. It does not really learn relative position.** Take a trained model and start the sentence at position $k$ instead of 0. Every distance between words is unchanged, so a model that had learned distances would not notice. Sinha et al. (2022) found that accuracy on a grammaticality test falls as $k$ grows, for RoBERTa, BART, GPT-2 and OPT.

**2. It cannot go past the trained length.** Train with $T=512$ and ask for a 1024-token story: rows 513 to 1024 of the table do not exist.

**3. It generalises poorly even inside the window.** Train on 4-digit addition and test on 12 digits. Everything fits in 128 tokens, but the rule "add the digit below, carry from the right" was only learned at the positions seen in training.

::viz{name=12-shift}

:::summary[two different failures]
**Extrapolation** means going past the context length $T$. **Length generalisation** means handling longer inputs than those seen in training, even when they fit inside $T$. Learned APE is bad at both, for different reasons.
:::

## Relative position encoding

With absolute encoding a token has one position. With relative encoding it has $T$ of them, one per other token. The matrix of offsets $j-i$ is constant along every diagonal (a Toeplitz matrix), and it holds $2T-1$ distinct values from $-(T-1)$ to $T-1$.

::viz{name=12-offsets}

**The naive version is slow and lossy.** Adding all offset vectors into the token, $h_i=x_i+\sum_j p_{j-i}$, costs $T^2$ additions instead of $T$. Worse, the sum collapses everything into one vector, so token $i$ no longer knows *which* neighbour sits at which distance. The fix is to use the offset inside the score of each pair.

:::derive[what absolute encoding does to the score]
$$e_{ij}=(x_i+p_i)W_QW_K^\top(x_j+p_j)^\top=\underbrace{x_iW_QW_K^\top x_j^\top}_{\text{word–word}}+\underbrace{x_iW_QW_K^\top p_j^\top}_{\text{word–position}}+\underbrace{p_iW_QW_K^\top x_j^\top}_{\text{position–word}}+\underbrace{p_iW_QW_K^\top p_j^\top}_{\text{position–position}}$$
When these four terms are plotted for BERT, the two mixed ones are almost uniform: words and positions show no correlation, so they add noise. Only the last term shows a strong diagonal band.
:::

So keep the word–word term and add something that depends on $j-i$. Three methods, from most to least expressive:

**Shaw et al. (2018)** add a learned vector per offset to the key, and another to the value:

$$e_{ij}=x_iW_Q\,(x_jW_K+p^K_{ij})^\top,\qquad z_i=\sum_j\alpha_{ij}(x_jW_V+p^V_{ij}),\qquad p_{ij}=w_{\text{clip}(j-i,k)}$$

Clipping, $\text{clip}(d,k)=\max(-k,\min(d,k))$, means only $2k+1$ vectors are needed whatever the length. Knowing a word is 57 rather than 58 tokens away is rarely useful, while 1 versus 2 matters a lot. The vectors have the head dimension $d$, not $d_{model}$. They are shared across heads but not across layers. With $k=16$, $d=64$ that is $2\cdot33\cdot64=4224$ parameters per layer, against $512\cdot512=262{,}144$ for a learned absolute table.

| Model | Position | EN–DE BLEU | EN–FR BLEU |
|---|---|---|---|
| Transformer base | absolute | 26.5 | 38.2 |
| Transformer base | relative | 26.8 | 38.7 |
| Transformer big | absolute | 27.9 | 41.2 |
| Transformer big | relative | 29.2 | 41.5 |

**Transformer-XL** replaces the query-side position with two learned vectors $u,v$ that do not depend on position:

$$e_{ij}=x_iW_QW_K^\top x_j^\top+x_iW_QR_{j-i}^\top+uW_K^\top x_j^\top+vW_K^\top R_{j-i}^\top$$

$R_{j-i}$ is sinusoidal, so it is not learned. The model needed relative positions because it caches hidden states from the previous segment: position 0 of this segment and position 0 of the cached one would otherwise look the same. (The paper uses a separate projection for $R$.)

**T5** asks why not add just a number: $e_{ij}=x_iW_QW_K^\top x_j^\top+r_{j-i}$, with $r_{j-i}$ a learned scalar per head, shared across layers. Distances fall into 32 buckets: exact when small, wider on a log scale up to 128, and one last bucket beyond that.

## RoPE: rotate the query and key

:::idea
Turn each query and key by an angle proportional to its position. If both words move by the same amount, both turn by the same extra angle, and the angle between them does not change. The dot product depends on that angle, so it depends only on the distance between the words.
:::

What we want is a score that depends on position only through the difference: $\langle f_q(x_i,i),f_k(x_j,j)\rangle=g(x_i,x_j,j-i)$. Adding a position vector fails this. "the book", "read the book" and "you read the book" all have the two words one apart, yet with additive encoding the angle between them comes out as 57.8°, 53.1° and 49.4°. With rotation it is 12.3° every time.

::viz{name=12-rope}

:::derive[only the offset survives]
In 2-D, $f_q(x_m,m)=R(m\theta)W_Qx_m$ and $f_k(x_n,n)=R(n\theta)W_Kx_n$ with $R(\alpha)=\begin{bmatrix}\cos\alpha&-\sin\alpha\\\sin\alpha&\cos\alpha\end{bmatrix}$.

Rotations satisfy $R(a)^\top=R(-a)$ and $R(a)R(b)=R(a+b)$, so

$$\langle f_q,f_k\rangle=x_m^\top W_Q^\top R(m\theta)^\top R(n\theta)W_Kx_n=x_m^\top W_Q^\top\,R\big((n-m)\theta\big)\,W_Kx_n .$$

The complex version is the same argument: multiply by $e^{\mathrm jm\theta}$ and $e^{\mathrm jn\theta}$, take the Hermitian product, and the exponents combine to $e^{\mathrm j(m-n)\theta}$.
:::

**More than two dimensions.** Split the vector into $d/2$ pairs and rotate each pair at its own speed, $\theta_i=10000^{-2(i-1)/d}$. For $d=8$ the speeds are $1, 0.1, 0.01, 0.001$. If $\theta$ were 0 there would be no position information. With a single $\theta$, positions $m$ and $m+2\pi/\theta$ would look identical. Many speeds remove the ambiguity.

::viz{name=f12-rope}

**Fast implementation.** The rotation matrix is mostly zeros, so nobody multiplies by it. Pair by pair,

$$R_mv=v\odot(\cos m\theta_1,\cos m\theta_1,\cos m\theta_2,\dots)+(-v_2,v_1,-v_4,v_3,\dots)\odot(\sin m\theta_1,\sin m\theta_1,\sin m\theta_2,\dots)$$

which costs $O(d)$ per vector, and the tables can be computed once.

```python
import torch

def rope(x, pos, base=10000.0):            # x: (..., T, d), pos: (T,)
    d = x.shape[-1]
    theta = base ** (-torch.arange(0, d, 2) / d)
    ang = pos[:, None] * theta             # (T, d/2)
    cos, sin = ang.cos(), ang.sin()
    a, b = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = a * cos - b * sin
    out[..., 1::2] = a * sin + b * cos
    return out
```

**Properties:** relative by construction, keeps vector lengths, no parameters, applied in every layer, applied to $Q$ and $K$ but never $V$. The RoFormer paper also shows that an upper bound on the score shrinks as distance grows.

:::trap
Rotate **after** the projections $W_Q,W_K$ and before the dot product. Use radians. Use $R_{n-m}$ on the key, not $R_{m-n}$.
:::

## ALiBi: subtract a penalty for distance

:::idea
Do not encode position at all. After computing the score, subtract something proportional to how far apart the tokens are. Far tokens need a stronger match to be noticed.
:::

T5's bias was learned. ALiBi hard-codes it:

$$\text{softmax}\big(q_iK^\top+m\cdot(-(i-1),\dots,-2,-1,0)\big),\qquad m_h=2^{-8h/n_h}$$

For 8 heads the slopes are $\tfrac12,\tfrac14,\dots,\tfrac1{256}$. For 16 heads they start at $2^{-0.5}$. They are **fixed**, not learned.

::viz{name=12-alibi}

After the softmax the penalty multiplies a key's weight by $e^{-m(i-j)}$, so each head has a soft local window. A key is effectively ignored once its bias reaches about $-10$, a distance of $10/m$: 20 tokens for the steepest of 8 heads, 2560 for the shallowest. Longer text looks familiar because the model never relied on far-away positions.

::viz{name=f12-alibi}

## Which one extrapolates?

The Transformer paper picked sinusoids over a learned table "because it may allow the model to extrapolate", but ran no experiment. Press et al. did: train with $T=512$, test up to 16,000 tokens, change only the encoding.

::viz{name=12-compare}

Sinusoidal collapses almost at once, rotary a little later, T5's bias degrades slowly, and ALiBi stays flat. Training with $T=1024$ helps all of them, and T5's bias most, which is what suggested ALiBi.

### No position encoding at all

A causal mask leaks order. Row $i$ has exactly $i$ visible keys. Suppose a head scores all visible keys equally and the value is 1 for the first token and 0 for the rest. Then

$$z_i=\frac1i\sum_{j\le i}v_j=\frac1i,$$

which encodes the absolute position. A bidirectional encoder would give every token the same average, so encoders do need explicit positions.

| Validation perplexity | WikiText-103 | The Pile |
|---|---|---|
| No position encoding | 20.97 | 13.10 |
| Learned | 20.42 | 13.05 |
| Sinusoidal | 20.16 | 12.93 |
| ALiBi | 19.71 | 12.51 |

Perplexity hides failures on tasks where one wrong token ruins the answer. Kazemnejad et al. (2023) tested sorting, addition and reversing. By mean reciprocal rank: no encoding 0.69, T5 0.55, ALiBi 0.50, rotary 0.33, absolute 0.22. They also show that a decoder without positions can represent both absolute and relative schemes, and learns relative ones in practice.

A 2024 DeepMind study found that Transformers *can* generalise to longer addition with the right encoding and data format, but the result depends on the random seed and the order of training data. The problem is still open.

## All methods in one table

| Method | Shape | Learned | Combined by | Injected | Extra parameters | Past $T$ |
|---|---|---|---|---|---|---|
| Sinusoidal | vector | no | add | input only | 0 | poor |
| Learned APE | vector | yes | add | input only | $T\,d_{model}$ | impossible |
| Shaw | vector | yes | add | every layer | $2(2k+1)d$ per layer | works, clipped |
| Transformer-XL | vector | only $u,v$ | add | every layer | small | works |
| T5 bias | scalar | yes | add | every layer | buckets × heads | moderate |
| RoPE | rotation | no | multiply | every layer | 0 | degrades |
| ALiBi | scalar | no | add | every layer | 0 | good |
| None | – | no | – | – | 0 | best on some tasks |

Others you may meet: SHAPE and CAPE (absolute, fixed), FLOATER (absolute, learned), complex embeddings (absolute, multiplied), KERPLE and FIRE (learned biases), SANDWICH (fixed), xPOS (RoPE with an exponential decay). The clearest dividing line is the injection point: absolute methods act once at the input, relative ones in every layer.

:::formula
Offsets: $2T-1$, clipped $2k+1$ · pairs at offset $k$: $T-k$ · ordered pairs changed by clipping: $(T-k)(T-k-1)$

RoPE: $q_m^\top k_n=x_m^\top W_Q^\top R_{n-m}W_Kx_n$, $\theta_i=10000^{-2(i-1)/d}$

ALiBi: $q_i\cdot k_j-m|i-j|$, $m_h=2^{-8h/n_h}$
:::

:::trap
- ALiBi slopes are **not** learned.
- "The sinusoidal dot product strictly decreases with distance" is false. It oscillates.
- Read whether the question defines $d=i-j$ or $d=j-i$.
- Removing positions does not make a *causal* model order-blind, because the mask leaks order.
:::
