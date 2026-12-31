---
n: 11
title: FlashAttention and fast inference
blurb: Moving data costs more than arithmetic. How to compute exact attention with far fewer memory trips, and how to generate text without redoing old work.
part: Long context and inference
weeks: Week 11
pdf: ["Week 11/Week11_LLM_Notes.pdf"]
---
## Attention is limited by memory, not arithmetic

:::idea
A GPU can calculate much faster than it can fetch numbers. Ordinary attention writes huge $T\times T$ tables to slow memory and reads them back several times. FlashAttention does the same sums in small pieces that fit in fast memory, so it rarely needs the slow one.
:::

Every operation is *read, compute, write*. To compute $c=ab$ and $d=\sqrt c$ step by step, the GPU writes $c$ to main memory and immediately reads it back. **Kernel fusion** combines both steps into one program that keeps $c$ on the chip: one read, one write, two computations.

A standard attention layer is a chain of separate steps: scores, add mask, softmax, dropout, multiply by $V$. Each one writes a $T\times T$ matrix and reads it back. Measured on GPT-2, masking, softmax and dropout take *longer* than the matrix multiplications, although they do far fewer operations.

:::intuition[arithmetic intensity]
Count operations per byte moved. Multiplying two $n\times n$ matrices does about $2n^3$ operations on $3n^2$ numbers, so it keeps the processor busy: **compute-bound**. An element-wise step does about one operation per number: **memory-bound**. An A100 does roughly 300 trillion operations per second but moves only 1.5–2 TB per second, so it needs over 100 operations per byte to stay busy.
:::

| Memory | Size | Speed |
|---|---|---|
| SRAM, on the chip | about 20 MB in total, 100–200 KB per core | 19 TB/s |
| HBM, what `nvidia-smi` shows | 40–80 GB | 1.5–2 TB/s |
| CPU DRAM | over 1 TB | about 12.8 GB/s |

SRAM is about ten times faster than HBM and a thousand times smaller. For $N=1024$, $d=64$ in fp32, $Q$ and $K$ take 524 KB, already more than one core's SRAM.

## Tiling

Cut $Q$ into blocks of $B_r$ rows and $K,V$ into blocks of $B_c$ rows. Load one tile of each, compute $S_{ij}=Q_iK_j^\top$ on the chip, update the output, discard the tile.

::viz{name=11-tiling}

Four $B\times d$ tiles ($Q,K,V,O$) must fit in memory $M$, so $B_c\approx M/4d$, and $B_r=\min(M/4d,d)$. With $M=100$ KB, $d=64$ and 4 bytes per number, $B_c=100$ and $B_r=64$.

There is one problem. The softmax needs the sum over a **whole row**, and we only have one tile of it.

## Online softmax

**Safe softmax first.** Subtract the maximum before exponentiating: $e^{x_i-m}/\sum_je^{x_j-m}$. The factor $e^{-m}$ cancels, so the result is the same, but no exponential exceeds 1. In fp16 $e^{12}$ already overflows.

**Then do it in blocks.** For each row keep two numbers: the largest score so far, $m$, and the sum of exponentials so far, $l$. When a new block arrives with its own $\tilde m,\tilde l$:

$$m'=\max(m,\tilde m),\qquad l'=e^{m-m'}\,l+e^{\tilde m-m'}\,\tilde l$$

$$o'=\frac{1}{l'}\Big(l\,e^{m-m'}\,o+e^{\tilde m-m'}\,\tilde p\,V_{\text{new}}\Big),\qquad \tilde p=e^{\tilde s-\tilde m}$$

::viz{name=11-online}

:::derive[why rescaling is exact]
$e^{m-m'}\,l=e^{m-m'}\sum_{old}e^{x-m}=\sum_{old}e^{x-m'}$. The same holds for the new block, so their sum is the full normaliser. For the output, multiplying $o$ by $l$ undoes the old normalisation, $e^{m-m'}$ replaces the old maximum with the new one, and dividing by $l'$ applies the new normalisation.
:::

:::example[two blocks]
$x_A=[-1.02,-1.09,0.24,0.87,-1.32]$ gives $m_1=0.87$, $l_1=1.94$. $x_B=[-0.60,-5.04,-2.00,1.03,-0.14]$ gives $m_2=1.03$, $l_2=1.56$. Combined: $m=1.03$, $\beta_1=e^{-0.16}=0.85$, $\beta_2=1$, $l=0.85\cdot1.94+1.56=3.21$. The result equals the softmax of all ten numbers.
:::

## The algorithm

```text
split Q into Tr blocks, K and V into Tc blocks
O = 0, l = 0, m = -inf
for j in 1..Tc:                      # key/value blocks
    load K_j, V_j
    for i in 1..Tr:                  # query blocks
        load Q_i, O_i, l_i, m_i
        S = Q_i K_j^T                # stays on the chip
        new_m = max(m_i, rowmax(S))
        P = exp(S - rowmax(S));  new_l = e^(m_i-new_m) l_i + e^(rowmax(S)-new_m) rowsum(P)
        O_i = (l_i e^(m_i-new_m) O_i + e^(rowmax(S)-new_m) P V_j) / new_l
        write O_i, l_i = new_l, m_i = new_m
```

With $N=128$, $B_r=32$, $B_c=16$ there are $4\times8=32$ tile steps. Every output block is refined 8 times and is exact after the last.

:::derive[memory traffic]
Each $K_j,V_j$ is loaded once: $O(Nd)$. For each of the $N/B_c=\Theta(Nd/M)$ outer steps, all of $Q$ and $O$ stream through: $O(Nd)$ each. Total $\Theta(N^2d^2/M)$, against $\Theta(Nd+N^2)$ for standard attention. Since $d^2$ is usually much smaller than $M$, this is several times less. For $N=4096$, $d=64$, $M=25{,}600$ numbers: 2.7M against 17.0M, about 6 times fewer.
:::

::viz{name=f11-flash}

**The backward pass** needs $S$ and $P$ again, but they were never stored. So recompute them tile by tile from $Q,K,V$ and the saved $m,l$. That is more arithmetic and still faster, because arithmetic was not the bottleneck.

| | Standard | FlashAttention |
|---|---|---|
| Operations | $O(N^2d)$ | $O(N^2d)$, plus recomputation |
| Extra memory | $O(N^2)$ | $O(N)$ |
| HBM accesses | $\Theta(Nd+N^2)$ | $\Theta(N^2d^2/M)$ |
| Exact | yes | yes |

GPT-2 with FlashAttention at 4K context trained faster than a standard implementation at 1K.

:::trap
FlashAttention is **exact**. It uses tiling, recomputation and kernel fusion. It does not use low-rank approximation or skip any scores.
:::

## Generation without a cache

Text is generated one token at a time. A naive loop feeds the whole sequence back in at each step and recomputes every key and value.

:::intuition
In a causal model the past cannot see the future. So the keys and values of old tokens never change when a new one is added. Computing them again gives the same numbers. Write them down once.
:::

::viz{name=11-kvcache}

At step $t$ only $q_t,k_t,v_t$ are new. Load the cached $k_{<t},v_{<t}$, attend, append the new pair.

:::derive[what is saved]
Projections without a cache: $\sum_{t=1}^n t=\frac{n(n+1)}2$ token-projections, so $O(n^2)$. With one: $n$. Attention without a cache recomputes a $t\times t$ matrix at every step, $\sum t^2d=O(n^3d)$; with one it is $\sum td=O(n^2d)$.
:::

::viz{name=f11-cache}

**The trade:** less computation, more memory. The cache lives in the same HBM as the weights and grows with every token and every sequence in the batch. It is only for inference, and only for causal models. In BERT every token sees every other, so nothing stays fixed.

## How big is the cache?

$$\text{bytes}=2\cdot L\cdot n_{kv}\cdot d_{head}\cdot\text{bytes per number}\cdot n\cdot B$$

The 2 is for keys and values. For standard attention $n_{kv}d_{head}=d_{model}$.

::viz{name=11-gqa}

:::example[GPT-3 in fp32]
$2\cdot96\cdot12288\cdot4=9.44$ MB per token. A sequence of 2048 tokens needs 19.3 GB for the cache alone, before the weights.
:::

Two ways to shrink it: drop old entries (a sliding-window cache, which forgets distant text), or store fewer heads.

**Multi-query attention (MQA).** Every head keeps its own query projection, but all share **one** key head and one value head. The cache shrinks $n_h$ times. Quality drops noticeably.

**Grouped-query attention (GQA).** Split the $n_h$ query heads into $g$ groups with one K/V head each. The cache shrinks $n_h/g$ times. Quality is close to full attention, speed is close to MQA. LLaMA-2-70B uses 64 query heads and 8 K/V heads.

An existing model can be converted by averaging K/V heads within each group and training for about 5% of the original compute.

::viz{name=f11-share}

:::example[70B-class model, fp16]
$L=80$, $d_{head}=128$. Full: 2.62 MB per token, 10.7 GB at 4K. GQA with $g=8$: 0.33 MB, 1.3 GB. MQA: 0.04 MB, 0.17 GB.
:::

:::trap
Use the number of **K/V heads**, not query heads. MB here means $2^{20}$ bytes. MQA does not mean "one head": there are still many query heads.
:::

## Paged attention

A server does not know how long each answer will be. Reserving the maximum length for every request wastes most of it.

::viz{name=11-paging}

:::intuition[virtual memory]
Tokens are like bytes, cache blocks like pages, a request like a process, and the block table like a page table. Blocks can sit anywhere. Waste is at most one part-filled block per request. Two requests with the same prompt can share blocks and copy one only when it changes.
:::

This is the idea behind vLLM. The attention itself is unchanged.

::viz{name=f11-pages}

**Flash-Decoding** covers a different gap. FlashAttention parallelises over queries, but decoding has one query per step. Flash-Decoding splits the long cache into chunks, processes them in parallel and merges the partial results with the same online-softmax rescaling.

:::beyond[speculative decoding]
The big model is slow because it writes one token per pass, but **checking** several tokens takes only one pass too. So a small, fast model guesses the next few tokens, and the big model checks them all at once. It keeps the guesses up to the first mistake and corrects that one. With greedy decoding the text is exactly what the big model would have written alone. For sampling, an accept-or-reject rule keeps the distribution unchanged ([Leviathan et al. 2022](https://arxiv.org/abs/2211.17192)).
:::

::viz{name=f11-spec}

:::summary
| Technique | Saves | Price |
|---|---|---|
| KV cache | recomputing old keys and values | memory grows with length and batch |
| Sliding window | bounds memory | forgets distant text |
| MQA | cache ÷ $n_h$ | quality drops, needs training |
| GQA | cache ÷ $(n_h/g)$ | small quality loss, needs training |
| Paged attention | wasted reservations | a kernel that follows a block table |
:::
