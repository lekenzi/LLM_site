---
n: 7
title: BART, GPT-2 and T5
blurb: Combining a reader with a writer, steering a model with plain words, and the big controlled study that asked which design choices matter.
part: Pre-training families
weeks: Week 7
pdf: ["Week 7/Week7_LLM_Notes.pdf"]
---
## BART: read like BERT, write like GPT

BERT understands well because it looks both ways. GPT writes well because it is trained exactly the way text is produced. **BART** joins them: a bidirectional encoder, a causal decoder, and cross-attention between them.

:::idea
Damage a document in some way. The encoder reads the damaged version. The decoder writes out the whole original.
:::

::viz{name=7-noise}

$$\mathcal L_{BART}=-\sum_{i=1}^{T}\log P(x_i\mid x_{<i},\tilde x)$$

The part $x_{<i}$ is the decoder at work, the part $\tilde x$ is the encoder. Compared with BERT, there is a loss at **every** position. Compared with GPT, each prediction also sees a damaged view of the whole document.

:::intuition[why several kinds of damage?]
Each kind teaches something else. Masking: which word fits. Deletion: *where* something is missing. Infilling: *how many* words are missing. Shuffled sentences and rotation: how a document is ordered. To repair all of them you have to understand grammar, meaning and structure.
:::

BART is a denoising autoencoder. It uses GELU, and since it has a decoder it can summarise and translate directly.

::viz{name=f7-bart}

:::beyond[sizes and best noise]
BART-base has 6 + 6 layers, BART-large 12 + 12 with width 1024 and about 400M parameters. The paper found text infilling the most useful noise, combined with sentence shuffling for the large model.
:::

## GPT-2: say what you want

With BERT, GPT or BART, each task needs its own fine-tuned copy. That costs compute and thousands of labels, and some tasks have few. People do not work like that: if you know a language, you can be handed a page and asked to summarise it.

**The change is in the input, not the weights:** from $p(\text{output}\mid\text{input})$ to $p(\text{output}\mid\text{input},\text{task})$, where the task is written in plain words. Give the model an article followed by `TL;DR:` and the most likely continuation is a summary. This is **zero-shot transfer**.

:::intuition[why this works at all]
The web is full of articles followed by "TL;DR:" and a summary, of French sentences next to their translation, of questions followed by answers. To predict the next word well, the model must learn these small tasks on the way. A prompt puts it into the right situation.
:::

| Size | Parameters | Layers | Width |
|---|---|---|---|
| Small | 117M (really 124M) | 12 | 768 |
| Medium | 345M | 24 | 1024 |
| Large | 762M | 36 | 1280 |
| XL | 1,542M | 48 | 1600 |

- **Data:** WebText, 40 GB from 8 million pages linked on Reddit with at least 3 karma. The votes act as a cheap quality filter. Wikipedia was left out because many tests are built from it.
- **Tokenizer:** byte-level BPE, 50,257 tokens. Context 1024, batch 512.

:::derive[1.5 billion]
$12Ld^2+|V|d+Td=12\cdot48\cdot1600^2+50257\cdot1600+1024\cdot1600=1.475\text{B}+80.4\text{M}+1.6\text{M}\approx1.56$B.
:::

**Results without any fine-tuning.** It beat specialised models on several language-modelling tests and reached 63% on LAMBADA, where the last word can only be guessed from the whole passage. It did worse on the One Billion Word test, whose sentences are shuffled. On summarising, translation and question answering it was still far behind fine-tuned models. But the biggest model **still underfitted** its data: training and test loss were almost equal and both kept falling with size. That was the hint that led to GPT-3.

**Perplexity** is $\exp(\text{average loss in nats})$. A perplexity of 20 means the model is as unsure as if choosing evenly among 20 tokens. For characters, bits per character use $\log_2$ instead.

## Which choice matters?

BERT-base beats GPT on every GLUE task at nearly the same size. Why? They differ in data (about 4.5 times more text), objective, training time, and the way they are fine-tuned, all at once. One score cannot tell you which one did it.

The **T5** paper fixed this with a controlled study: change one thing, hold the rest.

### Everything is text in, text out

| Task | Input | Output |
|---|---|---|
| Translation | `translate English to German: That is good.` | `Das ist gut.` |
| Summary | `summarize: state authorities…` | `six people hospitalized…` |
| Similarity score | `stsb sentence1: … sentence2: …` | `3.8` |
| Classification | `sst2 sentence: …` | `positive` |

One model, one loss, one way to decode. Even numbers are written as text. That is what makes a fair comparison possible.

::viz{name=f7-t5}

### The data: C4

750 GB of filtered web text, about 300M documents and 156 billion tokens, SentencePiece vocabulary of 32,000. The filters keep lines that end in punctuation and remove pages with fewer than three sentences, bad words, code braces, "lorem ipsum", and any three-sentence span that appears more than once.

### The baseline

12 + 12 layers, width 768, about **220M** parameters: twice BERT-base, because there are two stacks.

$$12\cdot(12d^2)+12\cdot(16d^2)+32000d\approx85+113+25=223\text{M}$$

**The objective is span corruption.** Remove whole spans, replace each with one numbered marker, and predict only what was removed.

::viz{name=7-spans}

:::derive[how long are the sequences?]
With $n$ tokens, corruption rate $r$ and mean span length $\ell$ there are $s=rn/\ell$ spans.

Input: $n-rn+s$. Target: $rn+s+1$ (removed tokens, one marker per span, one final marker).

For $n=512$, $r=0.15$, $\ell=3$: input 461, target 104. BART's decoder would have to write all 512, so T5's does about 20% of that work.
:::

::viz{name=f7-spans}

**Training:** $2^{19}$ steps of $2^{16}$ tokens $=2^{35}\approx34$ billion tokens, about 22% of C4, so nothing is repeated. **AdaFactor** saves memory: for a matrix of $n\times m$ it stores row and column sums ($n+m$ numbers) instead of Adam's two values per weight ($2nm$). The learning rate is $1/\sqrt{\max(n,10^4)}$: constant at 0.01, then falling. Fine-tuning takes $2^{18}$ steps at a constant 0.001, and the best checkpoint per task is reported.

## What the study found

Every number has noise. The authors trained the baseline **10 times** to measure it: on GLUE the standard deviation is 0.24 points, on SuperGLUE 0.42. Gaps smaller than about two of these mean nothing.

Pre-training itself helped most where labels are few: without it SQuAD falls from 80.9 to 50.3. For English to French, with 40 million sentence pairs, it made no difference (39.8 both times).

::viz{name=7-study}

### Architecture

Three candidates, which differ only in who may look at whom.

::viz{name=7-masks}

**A fair comparison is impossible on both counts at once.** An encoder–decoder with $L+L$ layers has about as many parameters as a language model with $2L$ layers, but costs about as much compute as one with $L$ layers.

:::derive
Let $L$ layers hold $P$ parameters, and let cost be 2 FLOPs per parameter per token. The encoder's parameters touch only the $n_x$ input tokens, the decoder's only the $n_y$ output tokens: $2Pn_x+2Pn_y=2P(n_x+n_y)$. An $L$-layer language model runs all $n_x+n_y$ tokens through $P$ parameters: the same. A $2L$-layer one costs twice as much.
:::

- The encoder–decoder was best. Sharing weights between the two stacks costs almost nothing. Halving the depth costs more.
- A plain causal model was worst at understanding (SQuAD 61 against 81), because the question cannot be read in the light of the later passage. Letting it see its input both ways (**prefix LM**) repairs most of it.
- Denoising beat plain next-word prediction for (nearly) every architecture.

### Objective

BERT-style denoising was better than prefix language modelling, and deshuffling was clearly worse. Among denoising variants the results are close, so T5 chose the **cheapest**: span corruption with short targets. A rate of 10–25% makes little difference (15% kept). Mean span length 3 worked best.

### Data

- **Quality beats quantity.** Unfiltered C4 is eight times bigger and worse on every task.
- **Similar text helps.** Wikipedia plus books, only 20 GB, gave the best SuperGLUE, which is built from similar text.
- **Repetition hurts eventually.** With the total fixed at $2^{35}$ tokens, 64 passes over a smaller set were nearly harmless, 256 began to hurt, and 1,024 or more hurt a lot. The training loss falls very low: the model memorises.

### Fine-tuning

- Updating **all** weights is best.
- **Adapters** add a small block to each layer, $h+W_{up}\,\text{ReLU}(W_{down}h)$, and train only that. With $d=768$ and an inner size of 64 that is 99,136 parameters, 1.4% of a layer. Small sizes suffice for small tasks; translation needs far more.
- **Gradual unfreezing** trains the top layer first and adds one more every $2^{18}/12$ steps. Slightly worse, but cheaper.

[Chapter 15](/ch/15-peft/) continues from adapters to LoRA.

### Several tasks at once

Mix C4 and all tasks into one training stream. How often should each be drawn? With $e_m$ examples in task $m$ and a cap $K$:

$$r_m=\frac{\min(e_m,K)}{\sum_n\min(e_n,K)},\qquad\text{then flatten: }r_m^{1/T}\text{, renormalised}$$

::viz{name=7-mixing}

Without the cap, C4 would drown everything else. $T$ takes the $T$-th root of every ratio, so 9 : 1 becomes 3 : 1 at $T=2$. Drawing all tasks equally was worst: small tasks overfit and large ones starve.

Training on the mixture alone was worse than pre-training and then fine-tuning. Mixture **followed by** fine-tuning came out level. Even leaving the target task out of the mixture cost little, so the model really adapts to new tasks.

### Four times the compute: how to spend it?

Training longer, a bigger batch, a bigger model, or four models averaged: all help. **Twice the size with twice the steps** was best overall. A bigger model also costs more every time it is used, so the choice depends on how often it will run.

## The final T5

Encoder–decoder, span corruption (15%, length 3), C4, multi-task pre-training, then fine-tuning. $2^{20}$ steps of $2^{11}\times2^9$ tokens $=2^{40}\approx1.1$ trillion tokens, 32 times the baseline.

| | Parameters | Layers per stack | $d_{model}$ | $d_{ff}$ | Heads × width |
|---|---|---|---|---|---|
| Small | 60M | 6 | 512 | 2048 | 8 × 64 |
| Base | 220M | 12 | 768 | 3072 | 12 × 64 |
| Large | 770M | 24 | 1024 | 4096 | 16 × 64 |
| 3B | 3B | 24 | 1024 | 16384 | 32 × 128 |
| 11B | 11B | 24 | 1024 | 65536 | 128 × 128 |

In the two largest, heads × width is **not** $d_{model}$: $128\cdot128=16384$, sixteen times wider.

It set records on GLUE, SQuAD, SuperGLUE and CNN/DM (SuperGLUE 88.9, humans 89.8). Translation stayed below the best systems, which used large bilingual data while C4 is English.

:::trap
- BART reconstructs **everything**; T5 predicts **only the removed spans**.
- The final target ends with one extra marker.
- "Zero-shot" means no examples **and** no weight updates.
- In the paper's adapter table the row for 2048 repeats the row for 128, probably by mistake. Do not read a trend into it.
:::

:::formula
Span corruption: input $n-rn+s$, target $rn+s+1$, $s=rn/\ell$ · causal links $T(T+1)/2$, with prefix $p$: add $p(p-1)/2$ · mixing $r_m\propto\min(e_m,K)^{1/T}$ · PPL $=e^{\text{loss}}$
:::
