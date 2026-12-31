---
n: 1
title: Attention from scratch
blurb: Why recurrent networks hit a wall, and how a dot product, a softmax and three matrices replaced them.
part: The Transformer
weeks: Week 1
pdf: ["Week 1/Week1_LLM_Notes.pdf"]
---
## Three tools you need first

### Dot product: how aligned are two vectors?

$$a\cdot b=\sum_i a_ib_i=\lVert a\rVert\lVert b\rVert\cos\theta$$

It is large when two vectors point the same way, zero when they are perpendicular, negative when they point apart. So "how related are these two words?" can become "how aligned are their vectors?"

Divide by both lengths and you get **cosine similarity**, which ignores length: 1 for the same direction, 0 for perpendicular, −1 for opposite. Attention uses the plain dot product.

::viz{name=1-dot}

### Matrices: change every vector at once

If $W\in\mathbb R^{m\times n}$ then $Wh$ moves $h$ from an $n$-dimensional space to an $m$-dimensional one. In a product $AB$ the inner sizes must match and the outer sizes give the shape of the result. Stack vectors as columns and one product transforms them all: $W[h_1,\dots,h_T]=[Wh_1,\dots,Wh_T]$. That one fact is what makes Transformers parallel.

### Softmax: scores to shares

$$\text{softmax}(e)_j=\frac{e^{e_j}}{\sum_k e^{e_k}}$$

::viz{name=1-softmax}

- Every output is positive and they add up to 1.
- Order is kept: the biggest score gets the biggest share.
- Adding a constant to every score changes nothing.
- Multiplying the scores does change things: larger gaps give a sharper result.
- When one score is far ahead the output is almost one-hot and the gradient is almost zero. This is **saturation**.

:::intuition
Argmax picks one winner. Softmax gives most to the winner and leaves something for the rest. Because it is smooth, you can train through it.
:::

### Embeddings

A network cannot read the string "movie". Each word is looked up as a vector $h_j\in\mathbb R^{d_{model}}$. In the original Transformer $d_{model}=512$.

## What was wrong with recurrent networks

An RNN reads one word at a time: $h_t=f(Wh_{t-1}+Ux_t+b)$. For translation, an encoder RNN reads "I enjoyed the movie transformers" and hands its last state $h_5$ to a decoder RNN, which writes the Tamil sentence "Naan transfarmar padaththai rasiththen".

**Problem 1: everything goes through one vector.** The decoder sees the source only through $h_5$. When it writes "padaththai" (movie) it cannot look at "movie".

:::intuition
Read a paragraph once, close the book, and translate from memory. You lose details, especially early ones. A human translator keeps the book open and glances back.
:::

**Attention is the glance back.** Keep all encoder states. At output step $t$, score each one against the decoder state and take a weighted average:

$$\alpha_{ti}=\text{softmax}_i\big(\text{score}(s_{t-1},h_i)\big),\qquad c_t=\sum_i\alpha_{ti}h_i$$

$\alpha_{ti}$ answers "while writing word $t$, how much should I look at source word $i$?" Laid out in a grid, these weights line up translated words, even when the word order differs, and nobody told the model how. This is called **alignment**.

::viz{name=f1-rnn}

**Problem 2: it cannot be parallelised.** The scores for one step can all be computed at once. But $h_5$ needs $h_4$, which needs $h_3$, and so on. A 100-word sentence takes 100 steps while the GPU sits mostly idle. Gradients also pass through all those steps and can shrink to nothing or blow up.

::viz{name=1-rnn}

The wish list: keep attention, allow parallel computation, lose the long gradient path. The Transformer drops the recurrence and keeps only attention.

## Self-attention

"The animal didn't cross the street because **it** was too tired." Here *it* is the animal. Change *tired* to *congested* and *it* is the street. A fixed vector for "it" cannot be right in both sentences. Each word must look at the other words **in its own sentence** and update itself.

:::idea
Every word asks a question, shows a label and carries some content. A word compares its question with everyone's label, and collects content in proportion to how well they match.
:::

Each word vector is multiplied by three learned matrices, shared by all positions:

$$q_j=W_Qh_j,\qquad k_j=W_Kh_j,\qquad v_j=W_Vh_j$$

- **Query**: what this word is looking for. "it" asks *which noun am I?*
- **Key**: how this word can be found. "animal" says *I am a living thing that can be tired*.
- **Value**: what it hands over once chosen.

:::intuition[why not use h for all three?]
Then the score of $i$ for $j$ would always equal the score of $j$ for $i$, and every word would match itself strongly. Language is not symmetric: "it" needs "animal" more than "animal" needs "it". Separate matrices give $q_i^\top k_j=h_i^\top W_Q^\top W_Kh_j$, which can differ in each direction. A separate $V$ lets a word be *found* by one feature and *contribute* another.
:::

::viz{name=1-attention}

In words: score, scale, softmax, average.

$$e_{ij}=\frac{q_i\cdot k_j}{\sqrt{d_k}},\qquad \alpha_{ij}=\text{softmax}_j(e_{ij}),\qquad z_i=\sum_j\alpha_{ij}v_j$$

:::example[the lecture's numbers]
Take only "I" and "transformers", with $q_1=[-0.1,0.25]$, $k_1=[0.3,0.2]$, $k_5=[0.11,0.89]$, $v_1=[0.1,0.5]$, $v_5=[0,0.4]$.

Scores: $0.02$ and $0.2115$. Softmax: $0.452$ and $0.548$. So $z_1\approx[0.045,0.445]$. "I" looks slightly more at "transformers" than at itself.
:::

::viz{name=f1-self}

**Nothing here waits.** $z_2$ does not need $z_1$. With one word per row, all outputs come from one line:

$$Z=\text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V,\qquad (T\times d_k)(d_k\times T)\to T\times T,\quad (T\times T)(T\times d_v)\to T\times d_v$$

:::note[two conventions]
The lecture writes words as columns, which gives $\text{softmax}(Q^\top K/\sqrt{d_k})V^\top$. Papers and code write words as rows. Same calculation. Match whatever the question uses.
:::

::viz{name=f1-matrix}

### Why divide by √d_k?

:::derive
Let the components of $q$ and $k$ be independent with mean 0 and variance 1. Each product $q_ik_i$ has mean 0 and variance $E[q_i^2]E[k_i^2]=1$. Adding $d_k$ of them gives $\text{Var}(q\cdot k)=d_k$, a standard deviation of $\sqrt{d_k}$. With $d_k=64$ that is 8, so scores of ±16 are common and the softmax saturates. Dividing by $\sqrt{d_k}$ brings the variance back to 1.
:::

:::intuition
Longer vectors have more terms to add up, so their dot products are bigger for no good reason. The division removes "bigger because longer" and leaves "bigger because similar".
:::

::viz{name=f1-scale}

## Multi-head attention

One softmax row has one unit of attention to give out. If "it" must track both its verb ("was") and its noun ("animal"), it has to compromise. So run several attentions side by side, each with its own $W_Q,W_K,W_V$, like several filters in a convolutional layer.

::viz{name=1-multihead}

$$\text{MultiHead}(H)=\text{Concat}(\text{head}_1,\dots,\text{head}_h)\,W_O$$

With $d_{model}=512$ and $h=8$, each head works in $512/8=64$ dimensions. Eight outputs of width 64 join to width 512, and $W_O\in\mathbb R^{512\times512}$ mixes them. The cost is about that of one big head, with eight different attention patterns.

::viz{name=f1-heads}

## The encoder

An encoder layer has two parts:

1. **Multi-head attention**, where words exchange information.
2. **A feed-forward network** applied to each word separately, with the same weights: $\text{FFN}(z)=\max(0,zW_1+b_1)W_2+b_2$, going $512\to2048\to512$.

:::intuition
Attention is the meeting. The feed-forward network is everyone going back to their desk to think about what they heard. Attention is the **only** place where positions interact. Without the ReLU, the two matrices would collapse into one.
:::

Stack $N=6$ identical layers, each with its own weights. Every layer maps $T\times512$ to $T\times512$, which is why they stack. Work is parallel across words and sequential across layers, so there are 6 sequential steps, not $T$.

::viz{name=1-encoder}

| Part | Weights | With biases |
|---|---|---|
| $W_Q,W_K,W_V$, 8 heads: $8\cdot3\cdot(64\cdot512)$ | 786,432 | + 1,536 |
| $W_O$ | 262,144 | + 512 |
| Feed-forward: $2\cdot512\cdot2048$ | 2,097,152 | + 2,560 |
| **One layer** | **3,145,728** | **3,150,336** |
| **Six layers** | **18.87M** | **18.90M** |

Two thirds of each layer sits in the feed-forward network.

**Cross-attention, briefly.** In a decoder, the queries come from the text being written and the keys and values from the encoder. The attention matrix is then target length × source length. [Chapter 2](/ch/02-transformer/) covers it.

## RNN and Transformer side by side

| | RNN with attention | Transformer encoder |
|---|---|---|
| Building word vectors | one after another | all at once |
| Sequential steps | $T$ | $N$, the number of layers |
| Score | $v^\top\tanh(Us+Wh)$ | $q^\top k/\sqrt{d_k}$ |
| Distance between two words | up to $T$ steps | 1 step |
| Gradients through time | shrink or explode | no recurrence |
| Views of the context | one | several heads |
| Attention cost | – | $O(T^2d_k)$ per head |

The last row is the price. [Chapter 10](/ch/10-long-sequences/) is about paying less.

:::formula
$Z=\text{softmax}(QK^\top/\sqrt{d_k})V$ · $d_k=d_{model}/h$ · $QK^\top$ is $T\times T$ · output $B\times T\times d$ · scores per layer $B\,h\,T^2$

Softmax derivative: $\partial\alpha_i/\partial e_j=\alpha_i(\delta_{ij}-\alpha_j)$
:::

:::trap
- $d_k$ must equal $d_q$. $d_v$ is free.
- Softmax runs along each **row**.
- More heads do not mean more parameters: the matrices are only sliced.
- Reordering the words only reorders the rows and columns of the attention matrix. See [chapter 12](/ch/12-position-encoding/).
:::
