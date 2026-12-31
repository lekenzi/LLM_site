---
n: 3
title: Language modelling and GPT
blurb: Predicting the next word turns out to teach a network most of a language. How GPT is built, trained and reused.
part: The Transformer
weeks: Week 3
pdf: ["Week 3/week3_notes.pdf"]
---
## Why learn from raw text?

Training a new Transformer for every task has two problems: starting from random weights is slow, and labelled data is expensive. Unlabelled text is almost free. So train in two stages:

1. **Pre-training** on a huge amount of raw text, to learn language in general.
2. **Fine-tuning** on a small labelled set, to learn the task.

Early evidence came in 2017. A model trained only to predict the next byte of Amazon reviews had grown a single neuron whose value separated positive from negative reviews. It is known as the *sentiment neuron*. A linear classifier on its representation reached 91.8% accuracy, and matched supervised systems with 30–100 times fewer labels.

:::intuition
To predict the last word of "I waited two hours and the food was cold, so I left a ___ review", you need grammar, a sense of cause and effect, and some idea of how people feel about cold food. Nobody labels any of that. The next word is the label.
:::

## What a language model is

A **language model** gives a probability to a sequence of tokens. "I ate an apple" should score higher than "An apple ate I".

The number of possible sequences is astronomical, so we cannot store a table. The chain rule splits the job up:

$$P(x_1,\dots,x_T)=\prod_{i=1}^{T}P(x_i\mid x_1,\dots,x_{i-1})$$

This is exact; nothing has been assumed. One huge distribution has become $T$ next-token questions.

::viz{name=3-chain}

:::trap[assuming independence]
Writing $P(x_1..x_T)=\prod P(x_i)$ throws the context away. "I enjoyed reading a **thermometer**" would then be judged only by how common the word "thermometer" is.
:::

One network with a fixed number of weights computes all these conditionals: $P(x_i\mid x_{<i})=f_\theta(x_i\mid x_{<i})$. This is **causal language modelling**.

### Three ways to use a Transformer

| | Encoder only | Decoder only | Encoder–decoder |
|---|---|---|---|
| Sees | both sides | the past | encoder both, decoder the past |
| Trained to | fill in masked words | predict the next word | rebuild or translate |
| Family | BERT ([chapter 5](/ch/05-bert/)) | GPT | T5, BART ([chapter 7](/ch/07-bart-t5/)) |

## Inside GPT

GPT stacks modified decoder layers called Transformer blocks. There is no encoder, so **cross-attention is gone**. What is left is masked self-attention and a feed-forward network, each with a residual connection and a layer norm.

$$h_0=X,\qquad h_l=\text{block}(h_{l-1}),\qquad P(x_{i+1}\mid x_{\le i})=\text{softmax}(h_n[i]\,W_v)$$

| GPT-1 | |
|---|---|
| Blocks | 12 |
| Context $T$ | 512 |
| Width $d_{model}$ | 768 |
| Heads, head width | 12, 64 |
| Feed-forward width | 3072 |
| Activation | GELU |
| Positions | learned |
| Vocabulary | 40,478 (BPE) |
| Training text | BookCorpus: 7,000 books, about 1 billion words, 16 genres |
| Optimizer | Adam with a cosine schedule, batch 64 |

**Why books?** The 1B Word benchmark is just as large, but its sentences are shuffled. Books have long unbroken passages, so the model can learn links across sentences.

**GELU** is $x\,\Phi(x)$, where $\Phi$ is the normal distribution function. It is a smooth version of ReLU that lets small negative inputs through a little, with a minimum near $-0.17$. [Chapter 8](/ch/08-landscape-scaling/) plots it.

::viz{name=3-batch}

:::derive[117 million parameters]
Token embeddings: $40478\cdot768=31{,}087{,}104$. Positions: $512\cdot768=393{,}216$.

Attention per block: $4\cdot768^2=2{,}359{,}296$. Feed-forward per block: $2\cdot768\cdot3072+3072+768=4{,}722{,}432$.

$$31{,}087{,}104+393{,}216+12\,(2{,}359{,}296+4{,}722{,}432)=116{,}461{,}056$$

Embeddings are 27%, attention 24%, feed-forward 49%. The output layer adds nothing because it reuses the token embeddings.

**Rule of thumb:** about $12\,n\,d^2$ parameters outside the embeddings. For $n=96$, $d=12288$ that is 174 billion, which is GPT-3.
:::

::viz{name=f3-gpt}

## Pre-training

The loss is the cross-entropy between the predicted and the true next token, summed over positions:

$$\mathcal L=-\sum_i\log P(x_i\mid x_{<i})$$

Minimising it is the same as maximising the likelihood of the text. True previous tokens are fed in ([teacher forcing](/ch/02-transformer/#teacher-forcing)) and the causal mask hides the rest, so one pass gives all $T$ predictions.

:::note[all weights start random]
At the start of **pre-training** every weight is random. At the start of **fine-tuning** only the new task head is.
:::

::viz{name=f3-train}

## Fine-tuning

Change as little as possible:

1. Start from the pre-trained weights.
2. Wrap the input in special tokens: start ⟨s⟩, end ⟨e⟩ and a delimiter ⟨\$⟩ between two texts, such as the premise and hypothesis of an entailment task.
3. Replace the word-prediction head $W_v$ with a new task head $W_y$.

::viz{name=3-heads}

:::intuition[why read the last position?]
Attention is causal, so position $i$ has only seen tokens up to $i$. The last token is the only one that has seen everything. BERT can use its first token because it looks both ways.
:::

$$\hat y=\text{softmax}(W_y\,h^{last}_{12}),\qquad W_y\in\mathbb R^{c\times768}$$

GPT-1 also kept the language-modelling loss as a helper: $\mathcal L_{task}+0.5\,\mathcal L_{LM}$.

For multiple choice, run the model once per option with shared weights, get one score each, and apply a single softmax over the scores. That way one model handles any number of options.

## Generating text

Feed a prompt, predict, choose a token, append, repeat until ⟨e⟩ or a length limit. How to choose is the subject of [chapter 4](/ch/04-decoding/). What we want:

- **No degenerate text**: neither loops ("I like to think that I like to think…") nor word salad.
- **Variety**: the same prompt can lead to different good continuations.
- **Speed**: token $i+1$ cannot start before token $i$ is known. The KV cache in [chapter 11](/ch/11-flash-inference/) helps.

The input and the output share the context window: with 1024 positions and a 712-token input there is room for at most 312 new tokens.

## From GPT-1 to GPT-3

| | GPT-1 | GPT-2 | GPT-3 |
|---|---|---|---|
| Parameters | 117M | 1.5B | 175B |
| Context | 512 | 1024 | 2048 |
| Data | BookCorpus | WebText | a weighted mix of sources |
| How it is used | fine-tune with a new head | prompt, no examples (zero-shot) | prompt with a few examples (few-shot) |
| Weights change per task? | yes | no | no |

[Chapter 7](/ch/07-bart-t5/) covers GPT-2's prompting in detail.

:::trap
- GPT blocks have no cross-attention but still need the mask.
- Fine-tuning needs labels and updates weights. Prompting does neither.
- The lecture's slide labels the feed-forward width 3042. It is 3072.
:::

:::formula
$P(x_{1:T})=\prod_iP(x_i\mid x_{<i})$ · parameters outside embeddings $\approx12nd^2$ · new tokens $\le$ context − input
:::
