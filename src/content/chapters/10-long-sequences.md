---
n: 10
title: Long sequences and fast attention
blurb: Why doubling the context makes attention four times more expensive, and six ways to pay less by skipping, hashing, compressing or reordering the work.
part: Long context and inference
weeks: Week 11
pdf: ["Week 11/Week11_LLM_Notes.pdf"]
---
## Why long context matters

BERT and GPT-1 see 512 tokens, GPT-2 sees 1024. Anything outside the window does not exist for the model.

- A 10-second audio clip at 8 kHz is 80,000 samples.
- A 100 × 100 colour image is 30,000 values.
- A 64,000-word book is more than 80,000 tokens, at about 1.3 tokens per word.
- A 1000-page manual may hold the answer on page 734.

:::intuition
A context window works like short-term memory. With 512 tokens, reading a book means reading one page, forgetting it, then reading the next.
:::

Context lengths quoted in the lecture: LLaMA-2 4K, Mistral-7B 8K, GPT-4 and Gemini 1.0 32K, MPT 65K, Claude 100K, Gemini 1.5 Pro and GPT-4 Turbo 128K, Claude 2.1 200K, Gemini 1.5 Pro up to 2M (10M experimental). Newer models go further. The techniques in this chapter and the next are how that happened.

## The cost of attention

:::idea
Every token compares itself with every other token. With $T$ tokens that is $T^2$ comparisons. Twice the text, four times the work.
:::

:::derive[time]
**Scores** $Z=QK^\top$. One entry is a dot product of length $d$: $d$ multiplications and $d-1$ additions. There are $T^2$ entries, so about $2T^2d$ operations: $O(T^2d)$.

**Softmax.** Scale, exponentiate, sum and divide: about $4T$ operations per row, so $O(T^2)$ in total.

**Output** $O=AV$. There are $Td$ entries, each a dot product of length $T$: $O(T^2d)$.

$$O(T^2d)+O(T^2)+O(T^2d)=O(T^2d)$$
:::

The rest of a layer grows only linearly in $T$. The projections cost $4Td_{model}^2$ and the feed-forward network $2Td_{model}d_{ff}=8Td_{model}^2$ multiply-adds. Attention costs $2T^2d_{model}$, so the two are equal at $T=6d_{model}$, about 4.6K tokens when $d_{model}=768$.

::viz{name=10-cost}

:::derive[memory]
$Q$, $K$ and $V$ hold $3\,B\,T\,d_{model}$ numbers: linear in $T$. The score and attention matrices hold $B\,n_h\,T^2$ numbers each: quadratic in $T$, linear in the batch size.
:::

:::example[how bad is T²?]
$B=8$, $n_h=12$, fp32. At $T=1024$ the attention matrix takes $8\cdot12\cdot1024^2\cdot4\approx403$ MB per layer. At $T=8192$ it takes $64\times$ more, about 25.8 GB per layer. Storing both $Z$ and $A$ for 12 layers needs about 619 GB. $Q,K,V$ at the same length need only 0.6 GB per layer.
:::

Training memory has four parts: parameters, gradients, optimizer state and activations. Only activations depend on $T$, and only the attention matrices depend on $T^2$.

## Sparse patterns

A study of BERT (Clark et al.) found that neighbouring tokens matter most and that attention maps are mostly near zero. If most entries are nearly zero, skip them. Each query then looks at $c<T$ keys and the cost falls to $O(cTd)$.

::viz{name=10-sparse}

**Strided (sliding window).** Attend to $\lfloor c/2\rfloor$ tokens on each side plus yourself: $M_{ij}=1$ if $|i-j|\le\lfloor c/2\rfloor$. Windows can grow with depth, for example 3, 5, 7, then one full layer at the top.

:::intuition[receptive field]
One layer with window $c$ sees $c$ positions. After $L$ layers information has travelled across $L(c-1)+1$ tokens, as in a convolutional network. Three layers with $c=3$ cover 7 tokens. That is why local attention can still model longer structure, and why one global layer at the top helps so much.
:::

**Dilated.** Skip positions: attend to $i, i\pm\delta, i\pm2\delta,\dots$ Same cost, wider span. Different heads can use different dilation rates.

**Global + local (Longformer).** A few chosen tokens see everything and are seen by everyone, such as [CLS] for classification or the question tokens in QA. The rest use a window. The cost is about $(c+2g)Td$.

**Global + random + local (BigBird).** Add a few random links per query.

:::intuition[why random links help]
Think of tokens as towns and allowed attention as roads. With local roads only, crossing the map takes about $T/c$ steps. A few random highways cut that to about $\log T$. A global token is a hub: any two towns are at most two steps apart.
:::

**Block attention.** Cut the sequence into $n$ blocks and attend within pairs of blocks. Each block pair costs $(T/n)^2d$ and there are $n$ of them, so the total is $O(T^2d/n)$.

:::trap[n fixed or block size fixed?]
With a fixed **number** of blocks, block attention is still quadratic in $T$. With a fixed block **size** $B$ the cost is $O(TBd)$, which is linear.
:::

::viz{name=f10-sparse}

### Pairing blocks with a permutation

Query block $r$ does not have to look at key block $r$. Let a permutation $\pi$ choose the partner:

$$M_{ij}=1\iff\pi\!\left(\left\lfloor\tfrac{in}{T}\right\rfloor\right)=\left\lfloor\tfrac{jn}{T}\right\rfloor$$

::viz{name=10-block}

The mask has $T^2/n$ non-zeros, so the sparsity is $1-1/n$. There are $n!$ permutations. (The lecture slide says 16 for $n=4$; that is $n^2$, the number of blocks in the grid. The number of permutations is $4!=24$.) Giving each head a different permutation lets the heads together cover every pair of blocks, while each head costs only $1/n$. In experiments the identity permutation matters most, which matches the finding that neighbours matter most. Perplexity rises as $n$ grows.

:::trap[multiplying by a 0/1 mask is not masking]
$\text{softmax}(QK^\top\odot M)$ sets a score to 0, and $e^0=1$ still receives weight. Real code adds $-\infty$ to blocked scores. And computing the full $QK^\top$ before masking saves nothing.
:::

## Reformer: hash similar tokens together

After the softmax only a few keys matter for each query. Finding them is a nearest-neighbour search, and there is a tool for that: a hash that makes similar vectors **collide on purpose**.

$$h(x)=\arg\max\big[xR\,;\,-xR\big],\qquad R\in\mathbb R^{d\times b/2}\ \text{random}$$

The vector is projected onto $b/2$ random directions and their opposites. The bucket is the direction it points to most.

::viz{name=10-lsh}

The full procedure:

1. Hash every token with one matrix multiplication and an argmax. Repeat with other random rotations if needed.
2. Sort by bucket, then by position inside each bucket.
3. Cut the sorted sequence into equal chunks.
4. Attend inside each chunk and the one before it, only to tokens in the same bucket. In a decoder the causal mask still applies.

After sorting, the scattered pattern becomes block-diagonal, which hardware likes. The cost is $O(T\log T)$ from the sort.

- Queries and keys must be hashed into one space, so $W_Q=W_K$. Otherwise a query and its best key could land in different buckets and never meet.
- Keys are normalised, so only the angle counts.
- A token's best match is always itself, so self-attention is not allowed unless there is no other choice.
- For the two-bucket case the collision probability is exactly $1-\theta/\pi$ for vectors at angle $\theta$.
- Reformer also uses reversible layers and chunked feed-forward layers. Those save memory, not attention cost.

::viz{name=f10-lsh}

## Linformer: attention is low rank

Take RoBERTa's $512\times512$ attention matrices, compute their singular values and average over 10,000 sentences. A few large values carry most of the total, especially in the top layers. A matrix like that is nearly **low rank**: its 512 rows are mixtures of a small number of patterns.

So compress the *length* of the keys and values from $T$ to $k$ with learned matrices $E,F\in\mathbb R^{k\times T}$:

$$\text{softmax}\!\left(\frac{Q\,(EK)^\top}{\sqrt d}\right)FV$$

::viz{name=10-linformer}

Every step is $O(kTd)$ and the score matrix is $T\times k$. There are limits. $E$ and $F$ fix the maximum length. They mix positions, so a compressed key contains future tokens and plain Linformer does not suit a decoder. Sharing $E=F$ works almost as well.

## Performer: change the order of multiplication

:::idea
Matrix multiplication can be done in any order. $(QK^\top)V$ builds a huge $T\times T$ matrix. $Q(K^\top V)$ never does. The softmax stands in the way, so replace it with features that let you reorder.
:::

::viz{name=10-performer}

Write the unnormalised weight as a kernel, $\exp(q^\top k)=\mathbb E[\phi(q)^\top\phi(k)]$, with positive random features

$$\phi(x)=\frac{1}{\sqrt r}\,e^{-\lVert x\rVert^2/2}\big(e^{w_1^\top x},\dots,e^{w_r^\top x}\big),\qquad w_i\sim\mathcal N(0,I)$$

:::derive[why this is unbiased]
For Gaussian $w$ and fixed $u$, $w^\top u\sim\mathcal N(0,\lVert u\rVert^2)$, so $\mathbb E[e^{w^\top u}]=e^{\lVert u\rVert^2/2}$. Take $u=q+k$:

$$\mathbb E\big[e^{w^\top q}e^{w^\top k}\big]=e^{\lVert q\rVert^2/2+\lVert k\rVert^2/2+q^\top k}.$$

The factors $e^{-\lVert q\rVert^2/2}$ and $e^{-\lVert k\rVert^2/2}$ cancel the first two terms and leave $e^{q^\top k}$. Averaging $r$ features keeps the mean and shrinks the variance like $1/r$. For the usual $\sqrt d$ scaling, feed in $q/d^{1/4}$ and $k/d^{1/4}$.
:::

Then $\text{Att}=D^{-1}Q'(K'^\top V)$ with $D=\text{diag}(Q'(K'^\top\mathbf 1))$, at cost $O(rTd)$. It is fine for $r$ to be larger than $d$; what matters is $r\ll T$. Exponential features stay positive, which keeps the normaliser stable; earlier sine and cosine features could give negative "probabilities". Making the $w_i$ orthogonal reduces the variance. In a decoder, replace $K'^\top V$ with a running sum, which gives a constant-size state.

::viz{name=f10-lowrank}

## Fewer FLOPs is not the same as less time

Halving the operations does not halve the training time. Attention on a GPU spends more time moving data than computing, and scattered memory access makes that worse.

:::intuition
A chef chops a vegetable in one second but walks to a distant storeroom for each one. A faster knife hardly helps. The next chapter moves the storeroom.
:::

## Everything compared

| Method | Time | Score memory | Exact? |
|---|---|---|---|
| Full | $O(T^2d)$ | $O(T^2)$ | yes |
| Strided or dilated, window $c$ | $O(cTd)$ | $O(cT)$ | no |
| Global + local | $O((c+2g)Td)$ | $O((c+2g)T)$ | no |
| BigBird | $O((c+2g+r)Td)$ | $O((c+2g+r)T)$ | no |
| Block, $n$ blocks | $O(T^2d/n)$ | $O(T^2/n)$ | no |
| Reformer | $O(T\log T)$ | $O(T\cdot\text{chunk})$ | no |
| Linformer, rank $k$ | $O(kTd)$ | $O(kT)$ | no |
| Performer, $r$ features | $O(rTd)$ | $O(rT)$ | no, but unbiased |
| FlashAttention | $O(T^2d)$ | $O(T)$ extra | yes |

:::formula
Exact strided count: $Tc-2\sum_{k=1}^{\lfloor c/2\rfloor}k$ · receptive field $L(c-1)+1$ · block non-zeros $T^2/n$ · linear attention $O(Td^2)$

$T\to2T$: attention ×4, feed-forward ×2, local attention ×2
:::
