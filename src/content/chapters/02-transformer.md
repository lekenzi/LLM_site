---
n: 2
title: The full Transformer
blurb: The decoder, the mask that hides the future, and the two tricks that make a 42-layer network trainable.
part: The Transformer
weeks: Week 2
pdf: ["Week 2/week2_notes_improved.pdf"]
---
## The decoder's job

:::idea
The encoder reads, the decoder writes. The encoder may look at the whole source sentence. The decoder writes one word at a time and may only use the source and the words it has already written.
:::

At each target position the decoder outputs one probability per word in the vocabulary: a row of 37,000 numbers in the lecture's example. A target of $T_t$ words gives a $T_t\times|V|$ matrix whose rows each sum to 1.

Each of the $N=6$ decoder layers has three parts, one more than an encoder layer:

1. **Masked self-attention** over the target words so far.
2. **Cross-attention** to the encoder's output $E$.
3. **A feed-forward network**, applied to each position.

Every layer takes $T_t\times512$ and returns $T_t\times512$. The same $E$, from the top encoder layer, goes to all six decoder layers.

## Teacher forcing

Why feed the target sentence into a network that is supposed to predict it?

The probability of a sentence is a product, $p(y_1..y_T\mid x)=\prod_tp(y_t\mid y_{<t},x)$, so every prediction depends on the words before it. If the model learns from its own output, one early mistake spoils every later input. At the start of training nearly every prefix is wrong, and later positions learn nothing useful.

**Teacher forcing** feeds the true previous word, whatever the model predicted.

::viz{name=2-teacher}

:::intuition
A driving instructor corrects the wheel after each mistake. You still hear about the mistake (the loss), but you do not spend the rest of the lesson in the wrong neighbourhood. The analogy also shows the weakness: you never practise getting back on the road by yourself.
:::

That weakness is **exposure bias**. At inference there is no true prefix, so the model must continue from its own output, including its own errors, which it never saw in training. One remedy is to start with teacher forcing and gradually switch to the model's own predictions.

**The bonus:** since the whole input is known in advance, all positions train in a single pass. One thing has to be prevented: position $t$ must not see the words after it, because they contain the answer.

## The causal mask

$$Z=\text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}+M\right)V,\qquad M_{ij}=\begin{cases}0&j\le i\\-\infty&j>i\end{cases}$$

::viz{name=2-mask}

:::derive[why there, and why −∞?]
**On the input?** Setting future embeddings to zero gives a score of 0, and $e^0=1$ still gets a share. Not removed.

**After the softmax?** Setting weights to zero leaves rows that no longer add up to 1. You would have to normalise again.

**Just before the softmax, with $-\infty$?** $e^{-\infty}=0$ exactly, and the softmax normalises over what is left. One addition does everything.
:::

:::intuition
The mask gives each row the view it would have during generation. One parallel pass then computes the same thing as $T$ separate steps. That is a large part of why Transformers train so much faster than recurrent decoders.
:::

:::example[a masked row overrides content]
Scaled scores for position 2 of 4: $(2,1,3,0.5)$. After the mask: $(2,1,-\infty,-\infty)$. Softmax: $(0.731,0.269,0,0)$. Position 3 had the highest score and still gets nothing.
:::

**Padding masks** are different. Sentences in a batch are padded to equal length, and $-\infty$ goes into the *columns* of pad tokens so nobody attends to them. The encoder uses this one. The decoder uses both. In code $-\infty$ is often a large negative number, because a row that is entirely masked would give $0/0$.

::viz{name=f2-mask}

## Cross-attention

$$Q=S\,W_Q\ \text{(decoder)},\qquad K=E\,W_K,\ V=E\,W_V\ \text{(encoder)}$$

::viz{name=2-cross}

:::intuition
The encoder's output is a library. Each source word has a catalogue card (key) and a book (value). While writing "rasiththen" (enjoyed), the decoder asks for a verb of liking, and the card for "enjoyed" matches. The side that asks supplies the queries. The side being searched supplies keys and values.
:::

The weight matrix is $T_t\times T_s$, usually not square. No causal mask is needed, since the whole source is known. The output has one row per query, so $T_t$ rows.

## From vectors to words

The top layer's output goes through $W_D\in\mathbb R^{512\times|V|}$ and a softmax. With 37,000 words that one matrix has 18.9 million weights. The original model **ties** it to the two embedding tables: a word's input vector and its output column are the same.

Training minimises $-\sum_t\log P(y_t^*)$ in one pass. Inference loops: predict, append, repeat until `<eos>`. The encoder runs once, the decoder once per word.

## Counting parameters

::viz{name=2-params}

| Part | Exact | Rounded |
|---|---|---|
| Attention block, $4d^2$ + biases | 1,050,624 | 1M |
| Feed-forward, $2dd_{ff}+d_{ff}+d$ | 2,099,712 | 2M |
| Encoder layer | 3,152,384 | 3M |
| Decoder layer (two attention blocks) | 4,204,032 | 4M |
| Encoder, 6 layers | 18,914,304 | 19M |
| Decoder, 6 layers | 25,224,192 | 25M |
| Shared embedding, $37000\times512$ | 18,944,000 | 19M |
| **Total, shared** | **63,082,496** | **about 65M in the paper** |

With three separate embedding matrices the total would be 101M.

## Making a deep network trainable

Count each attention block as one layer and each feed-forward network as two. That gives $6\cdot3+6\cdot4=42$ layers. Two problems follow: gradients fade, and training is slow.

### Residual connections

Every block computes $x+F(x)$ instead of $F(x)$.

::viz{name=2-residual}

:::derive
With $x_{k+1}=x_k+F_k(x_k)$, the derivative of one step is $I+\partial F_k/\partial x_k$. Multiply over many layers and one term is always $I$: a path from the loss straight back that passes through no weights. Without it the product is $\prod\partial F_k$. If each factor is about 0.5, then after 42 layers $0.5^{42}\approx2\times10^{-13}$.
:::

:::intuition
Each block learns an *edit*, not a whole new document. A block with nothing to say outputs roughly zero and passes its input on.
:::

### Layer normalisation

$$\text{LN}(x)_i=\gamma_i\frac{x_i-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta_i,\qquad\mu,\sigma^2\text{ over the features of this one token}$$

::viz{name=2-norm}

| | Batch norm | Layer norm |
|---|---|---|
| Averages over | samples, one feature | features, one sample |
| Batch size 1 | useless: variance is 0 | works |
| Training vs test | differs (running averages) | the same |
| In Transformers | no | yes |

Why batch statistics suit text badly: sentences have different lengths, so padding pollutes them, and "position 5" is a noun in one sentence and a verb in the next. In images, a feature means roughly the same thing everywhere. A study confirmed that naive batch norm hurts in language tasks and proposed a variant, PowerNorm.

::viz{name=f2-norm}

### Add & Norm

The original order is $\text{LayerNorm}(x+F(x))$, called **post-norm**: two per encoder layer, three per decoder layer. Nearly all modern models use **pre-norm**, $x+F(\text{LayerNorm}(x))$, which leaves the residual path untouched and trains more stably. [Chapter 8](/ch/08-landscape-scaling/) compares them.

## The whole model, by shape

| Stage | Output shape |
|---|---|
| Source tokens | $T_s$ |
| Embedding + position | $T_s\times512$ |
| Encoder self-attention, per head | $T_s\times T_s$ |
| Encoder output $E$ | $T_s\times512$ |
| Target tokens, shifted right | $T_t$ |
| Masked self-attention, per head | $T_t\times T_t$ |
| Cross-attention, per head | $T_t\times T_s$ |
| Decoder output | $T_t\times512$ |
| Linear + softmax | $T_t\times37000$ |

::viz{name=f2-model}

Three details that are easy to miss. Embeddings are learned from scratch, not taken from Word2Vec. Position vectors are added to them and could also be learned. The top encoder output feeds **every** decoder layer. [Chapter 12](/ch/12-position-encoding/) covers positions in full.

:::formula
Attention $4d^2$ (+$4d$) · FFN $2dd_{ff}$ (+$d_{ff}+d$) · LayerNorm $2d$ · causal links $T(T+1)/2$

LayerNorm uses the population variance (divide by $d$). With two features the output is always $\pm\gamma+\beta$.
:::

:::trap
- The mask is **added** to scores, not multiplied into weights.
- Queries in cross-attention come from the **decoder**.
- Teacher forcing is for training only.
- Batch norm with one sample outputs $\beta$, not NaN, thanks to $\epsilon$.
- Splitting into heads does not change the parameter count.
:::
