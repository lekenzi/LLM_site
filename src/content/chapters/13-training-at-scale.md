---
n: 13
title: Training at scale
blurb: A 7B model does not fit on one GPU while it trains. Number formats, trading time for memory, and splitting a model over thousands of chips.
part: Training and using large models
weeks: Course week 10
pdf: []
---
:::note[mostly new text]
The course notes cover this topic only as a one-page summary. That summary is in [I01–I02](/exam/i01-i02/) and [I05–I06](/exam/i05-i06/). The explanations here are added, with links to the original papers.
:::

## Where the memory goes

:::idea
The weights are only a small part. While training you also store gradients, two running averages per weight for Adam, and every intermediate result until the backward pass has used it.
:::

With mixed-precision Adam, per parameter:

| | Bytes |
|---|---|
| Weights, 16-bit | 2 |
| Gradients, 16-bit | 2 |
| Master copy of the weights, 32-bit | 4 |
| Adam's $m$ and $v$, 32-bit | 8 |
| **Total** | **16** |

A 7B model needs $16\cdot7=112$ GB before any activations. An 80 GB GPU cannot hold it. For **inference** the same model needs only 14 GB.

## Number formats

A floating-point number has a sign, an exponent (how large) and a fraction (how exact).

::viz{name=13-float}

| | Exponent bits | Fraction bits | Largest value | Smallest normal value |
|---|---|---|---|---|
| FP32 | 8 | 23 | $3.4\times10^{38}$ | $1.2\times10^{-38}$ |
| FP16 | 5 | 10 | 65,504 | $6\times10^{-5}$ |
| BF16 | 8 | 7 | $3.4\times10^{38}$ | $1.2\times10^{-38}$ |

**The FP16 problem.** Many gradients are smaller than $10^{-7}$ and round to zero. **Loss scaling** helps: multiply the loss by a large number, say 65,536, so all gradients grow by the same factor, and divide before the update. If something overflows, skip the step and lower the factor.

**BF16** keeps FP32's exponent and gives up precision. Small gradients survive, so no loss scaling is needed. It is the usual choice for large models.

:::intuition
FP16 is a precise ruler that is too short. BF16 is a rough ruler as long as you need. Gradients vary over a huge range, and training tolerates rough numbers better than missing ones.
:::

**Why keep a 32-bit master copy?** An update is often a thousand times smaller than the weight. In 16 bits, $1+0.001$ is still 1 in BF16, and the update is lost. Small updates have to add up in high precision ([Micikevicius et al. 2017](https://arxiv.org/abs/1710.03740)).

::viz{name=f13-number}

## Activation checkpointing

The backward pass needs the intermediate results of the forward pass. Keeping all of them costs memory proportional to depth. Instead, keep a few and recompute the rest when needed.

::viz{name=13-checkpoint}

With $L$ layers and a checkpoint every $\sqrt L$ layers, memory falls from $O(L)$ to $O(\sqrt L)$. The price is about one extra forward pass. A forward pass costs 1 and a backward pass 2, so the total goes from 3 to 4: **33% more compute** ([Chen et al. 2016](https://arxiv.org/abs/1604.06174)).

::viz{name=f13-checkpoint}

## Three ways to split the work

::viz{name=13-parallel}

**Data parallelism.** Every GPU holds the whole model and handles a different part of the batch. Then all gradients are averaged (**all-reduce**). Simple, but the model must fit on each GPU.

**Tensor parallelism.** Split the matrices inside a layer. Each GPU computes part of every layer, and they exchange results twice per layer. That needs very fast links, so it stays within one machine ([Megatron-LM](https://arxiv.org/abs/1909.08053)).

**Pipeline parallelism.** Give each GPU a group of consecutive layers. To avoid waiting, cut the batch into $m$ micro-batches that flow through like an assembly line. At the start and the end some GPUs are still idle. With $p$ stages the idle share, the **bubble**, is

$$\frac{p-1}{m+p-1}$$

With $p=4$, $m=8$ it is $3/11=27\%$; with $m=32$, $8.6\%$.

:::intuition
Data parallelism: several cooks each make the whole dish for different tables. Tensor parallelism: several cooks chop the same onion together, constantly talking. Pipeline: an assembly line, where the last cook waits for the first plate.
:::

**3D parallelism** combines all three: tensor parallelism inside a machine, pipeline between nearby machines, data parallelism across groups.

::viz{name=f13-parallel}

## ZeRO: stop storing everything N times

In data parallelism, $N$ GPUs hold $N$ identical copies of the gradients and optimizer states. **ZeRO** ([Rajbhandari et al. 2019](https://arxiv.org/abs/1910.02054)) gives each GPU only its share.

::viz{name=13-zero}

For $\Psi$ billion parameters, in GB per GPU:

| Stage | Shares out | Memory per GPU |
|---|---|---|
| 0 (plain) | nothing | $16\Psi$ |
| 1 | optimizer states | $4\Psi+12\Psi/N$ |
| 2 | + gradients | $2\Psi+14\Psi/N$ |
| 3 | + weights | $16\Psi/N$ |

:::example
7B, 8 GPUs, stage 3: $112/8=14$ GB each. 13B, 16 GPUs, stage 1: $52+9.75=61.75$ GB.
:::

::viz{name=f13-zero}

Stages 1 and 2 cost about the same communication as plain data parallelism. Stage 3 must fetch each layer's weights before using them, about 50% more traffic. PyTorch's **FSDP** does the same as stage 3. **ZeRO-Offload** moves optimizer states and the update step to the CPU.

## A real run: BLOOM-176B

384 A100 GPUs of 80 GB. Tensor parallelism 4 × pipeline 12 × data parallelism 8 = 384. ZeRO stage 1 for the optimizer, BF16, ALiBi positions, a vocabulary of about 250,000, and the ROOTS data in 46 languages ([paper](https://arxiv.org/abs/2211.05100)).

:::beyond[what else breaks at this size]
Hardware. With thousands of GPUs something fails every few hours or days, so checkpoints must be saved often and restarts must be quick. Meta's public OPT logbook records dozens of restarts. A slow GPU slows all others, because each step waits for everyone.
:::

:::formula
Training memory 16 B per parameter · ZeRO-1 $4\Psi+12\Psi/N$ · ZeRO-2 $2\Psi+14\Psi/N$ · ZeRO-3 $16\Psi/N$ · bubble $(p-1)/(m+p-1)$ · GPUs = DP × TP × PP
:::

:::trap
- These totals leave out activations.
- BF16 has the **range** of FP32, not its precision.
- Gradient accumulation gives a larger batch without more memory. It is not parallelism.
- More micro-batches shrink the bubble but also make each one smaller.
:::
