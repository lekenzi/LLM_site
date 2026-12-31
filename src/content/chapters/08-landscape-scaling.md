---
n: 8
title: The model landscape and scaling laws
blurb: How hundreds of models come down to a short menu of choices, how big to make one, and what every option on the menu does.
part: Scaling and data
weeks: Week 8.1
pdf: ["Week 8/Week8.1_LLM_Notes.pdf"]
---
## Three branches

| Encoder-only | Encoder–decoder | Decoder-only |
|---|---|---|
| sees both sides | reads both ways, writes left to right | sees the past |
| masked words | denoising | next word |
| BERT, RoBERTa, DeBERTa | T5, BART, UL2 | GPT, PaLM, LLaMA |

::viz{name=8-timeline}

Encoders dominated for about a year after BERT. Then GPT-2 argued for decoders and T5 for encoder–decoders. In 2020 scaling laws set off a race for size, and decoder-only models took over.

:::intuition[why decoders won]
One model does every task you can phrase as text. One simple stack is easy to scale. Every token gives a training signal. And chat needs open-ended writing, which is what a causal model does anyway. T5's finding that encoder–decoders score slightly better at equal compute still stands. The field chose simplicity and generality.
:::

What the encoder variants changed: **RoBERTa** trained BERT properly (more data, dynamic masks, no NSP). **ALBERT** shares weights across layers and factorises the embedding. **DistilBERT** is a smaller student. **ELECTRA** detects replaced words, so every position gives a signal. **ERNIE** masks whole entities. **DeBERTa** treats content and relative position separately.

::viz{name=f8-tree}

## Scaling laws

Two questions after GPT-2 and T5: scale the model, the data, or both? In what proportion?

:::idea
Test loss falls along a smooth, predictable curve as you add parameters, data or compute. So you can train small models, fit the curve, and predict the big one before paying for it.
:::

**Kaplan et al. (2020)** found power laws, for example $L(N)=(N_c/N)^{0.076}$ when data is plentiful. On log–log axes that is a straight line. Doubling $N$ multiplies the loss by $2^{-0.076}=0.949$: 5% lower, again and again. For a fixed budget they advised putting most of it into **size**: $N\propto C^{0.73}$, $D\propto C^{0.27}$. That started the race.

### The budget

A forward pass costs about 2 operations per parameter per token, the backward pass about 4:

$$C\approx6ND$$

GPT-3: $6\cdot175\text{B}\cdot300\text{B}\approx3.15\times10^{23}$ operations.

### Chinchilla: grow both

**Hoffmann et al. (2022)** fitted

$$L(N,D)=1.69+\frac{406.4}{N^{0.34}}+\frac{410.7}{D^{0.28}}$$

The first number is the unpredictability of text itself. The other two are the price of a finite model and of finite data. For a fixed $C$, a bigger $N$ means a smaller $D$, so there is a best point.

::viz{name=8-chinchilla}

:::derive[the best split]
Put $D=C/(6N)$ into the loss: $L(N)=E+AN^{-\alpha}+B(6/C)^\beta N^\beta$. Set the derivative to zero:

$$\alpha AN^{-\alpha-1}=\beta B(6/C)^\beta N^{\beta-1}\ \Rightarrow\ N\propto C^{\beta/(\alpha+\beta)},\quad D\propto C^{\alpha/(\alpha+\beta)}$$

With $\alpha=0.34$, $\beta=0.28$ the exponents are 0.45 and 0.55. The paper's other two methods gave close to one half each. So parameters and tokens should grow together, at about **20 tokens per parameter**.

With $D=20N$: $C=120N^2$, so $N=\sqrt{C/120}$.
:::

:::example[Gopher against Chinchilla]
Gopher's budget is about $5.8\times10^{23}$. Then $N\approx70$B and $D\approx1.4$T tokens. That model is Chinchilla, and it beat Gopher, which was four times larger but saw only 300B tokens. By the same rule GPT-3's budget suited about 51B parameters and 1T tokens.
:::

:::note[the fitted formula and the rule of thumb differ]
Minimising the printed formula exactly at Gopher's budget gives about 32B parameters and 3.0T tokens, not 70B and 1.4T. The loss is nearly flat between the two, and the 20:1 rule comes from all three of the paper's methods together. In an exam, use whichever the question gives.
:::

:::twist[why LLaMA trained small models for longer]
Chinchilla minimises **training** cost for a given loss. A model used by millions pays for inference on every request. A smaller model trained far past 20 tokens per parameter costs more to train and much less to run. LLaMA-7B saw 1T tokens, about 140 per parameter.
:::

::viz{name=f8-scaling}

| Model | Parameters | Tokens per parameter | Note |
|---|---|---|---|
| GPT-3 (2020) | 175B | 1.7 | few-shot prompting |
| GPT-J (2021) | 6B | – | open, trained on The Pile |
| Jurassic-1 (2021) | 178B | – | 256K vocabulary |
| Gopher (2021) | 280B | 1.1 | |
| GLaM (2021) | 1,200B | – | mixture of experts, 97B active |
| Chinchilla (2022) | 70B | 20 | |
| PaLM (2022) | 540B | 1.4 | |
| OPT (2022) | 175B | about 1 | open, with a public logbook |

**Open and closed.** GPT-3, Gopher, PaLM, GPT-4 and Claude can be used only through a service. GPT-J, OPT, BLOOM, LLaMA and Mistral publish their weights, so anyone can study, fine-tune or compress them.

## Alignment in brief

This alignment recipe is called **RLHF**, reinforcement learning from human feedback.

A raw language model continues text; it does not follow instructions. Ask "Explain RoPE to a student" and it may add more exam questions. **InstructGPT** closed the gap in three steps:

1. **Supervised fine-tuning** on answers written by people.
2. A **reward model** trained on rankings: $-\log\sigma(r(x,y_w)-r(x,y_l))$.
3. **Reinforcement learning** (PPO) to raise the reward, with a penalty for drifting from step 1.

:::intuition[why rankings]
People disagree on whether an answer is a 6 or a 7, but mostly agree which of two is better. People preferred the 1.3B aligned model to the raw 175B GPT-3.
:::

[Chapter 16](/ch/16-evaluation-advances/) goes further into alignment.

## The menu

Dozens of decoder-only models share one skeleton. They differ in their data and in one choice per row.

::viz{name=8-menu}

### Activation and feed-forward

::viz{name=8-activations}

| Name | Formula | Used in |
|---|---|---|
| ReLU | $\max(0,x)$ | original Transformer, T5, OPT |
| GELU | $x\Phi(x)$ | BERT, GPT-1 to 3, BLOOM |
| Swish, SiLU | $x\sigma(x)$ | inside SwiGLU |
| GeGLU | $\text{GELU}(xW)\odot xV$ | T5 v1.1, Gemma |
| SwiGLU | $\text{Swish}(xW)\odot xV$ | PaLM, LLaMA, Mistral |

In the gated versions one projection decides how much of the other gets through, for each feature and each token. A plain activation cannot do such a product.

:::derive[where 8/3 comes from]
A plain feed-forward layer has $2\cdot d\cdot4d=8d^2$ weights. SwiGLU has three matrices, $3d\,d_{ff}$. Equal size needs $d_{ff}=\frac83d$. For $d=4096$ that is 10,923, which LLaMA-7B rounds up to 11,008. PaLM kept $4d$ and accepted 1.5 times the parameters.
:::

### Normalisation: which, and where

- **LayerNorm** subtracts the mean, divides by the deviation, then scales and shifts.
- **RMSNorm** only divides by $\sqrt{\frac1d\sum x_i^2}$ and scales. Cheaper, and just as good. Used in LLaMA.
- **Placement** can be post-norm, pre-norm or **sandwich**, which also normalises a block's output before adding it.
- **DeepNorm** is post-norm with a stronger skip path, $\text{LN}(\alpha x+F(x))$ with $\alpha>1$, plus smaller initial weights. It trains 1,000 layers. For a decoder with $N$ layers, $\alpha=(2N)^{1/4}$ and the initial weights are scaled by $(8N)^{-1/4}$. GLM-130B uses it.

::viz{name=8-norm}

:::derive[why pre-norm is stable]
Unroll it: $x_L=x_0+\sum_lF_l(\text{LN}(x_l))$. The derivative with respect to an early layer contains the identity, whatever the depth. In post-norm, every skip path runs through a LayerNorm, so no clean path exists and training needs careful warm-up.
:::

### Mixture of experts

Replace one feed-forward layer by $E$ of them and a small **router** that sends each token to its best $k$.

::viz{name=8-moe}

$$y=\sum_{i\in\text{top-}k}G_i(x)\,E_i(x)$$

Total parameters grow with $E$, the work per token only with $k$. GLaM has 1.2T parameters in 64 experts but uses about 97B (8%) per token. A balancing loss, $\alpha E\sum_if_iP_i$, stops the router from sending everything to a few favourites. The price is memory, since all experts must be loaded, and communication between devices.

:::intuition
A hospital with 64 specialists: each patient sees two. The hospital knows far more than any one doctor, and a visit costs the same. You still have to pay for the building.
:::

::viz{name=f8-moe}

### Attention, positions, optimizer, data

- **Attention**: full, sparse, multi-query, grouped-query, and faster ways to compute or store it. See [chapter 10](/ch/10-long-sequences/) and [chapter 11](/ch/11-flash-inference/).
- **Positions**: absolute, relative, RoPE, ALiBi or none. See [chapter 12](/ch/12-position-encoding/).
- **Optimizer**: AdamW, Adafactor, LION. See [chapter 14](/ch/14-optimizers/).
- **Data**: mostly built from Common Crawl. See [chapter 9](/ch/09-pretraining-data/).

## Three models, one table

| | GPT-1 | GPT-3 | PaLM |
|---|---|---|---|
| Layers, width | 12, 768 | 96, 12288 | 118, 18432 |
| Norm | LayerNorm, post | LayerNorm, pre | LayerNorm, pre, parallel block |
| Activation | GELU | GELU | SwiGLU |
| Attention | full | full and local alternating | multi-query |
| Positions | learned | learned | RoPE |
| Optimizer | Adam(W) | Adam(W) | Adafactor |
| Tokens | about 1B words | 300B | 780B |

:::note[where the slides differ]
The slide marks multi-head attention for PaLM; the paper uses multi-query. It also runs attention and feed-forward **in parallel** from the same normalised input, which was about 15% faster.
:::

:::derive[PaLM's 540 billion]
Per layer: $W_Q,W_O$ $2\cdot18432\cdot12288=453$M, shared $W_K,W_V$ $2\cdot18432\cdot256=9.4$M, SwiGLU $3\cdot18432\cdot73728=4077$M. Times 118 is 535.6B, plus 4.7B embeddings: **540B**. The feed-forward part is 90% of each layer.
:::

:::formula
$C\approx6ND$ · $L=1.69+406.4N^{-0.34}+410.7D^{-0.28}$ · $D\approx20N$, $N=\sqrt{C/120}$ · SwiGLU $d_{ff}=\frac83d$ · active share of an MoE layer $=k/E$
:::

:::trap
- Compare **active** parameters when one model is sparse.
- Kaplan's advice favours size; Chinchilla's says grow both.
- Chinchilla-optimal is about training cost, not serving cost.
- RMSNorm does not subtract the mean.
:::
