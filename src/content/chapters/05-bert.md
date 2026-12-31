---
n: 5
title: BERT and masked language modelling
blurb: Hide a few words, look both ways, fill them in. How an encoder learns from raw text, and how one model is reused for many tasks.
part: Pre-training families
weeks: Week 4
pdf: ["Week 4/Week4_BERT_Notes.pdf"]
---
## Why look both ways?

GPT reads left to right. That suits writing, but not always understanding. In "I ___ to read", the words after the blank narrow it down just as much as the word before it. To tag the first word of "Nothing Phone 2 is out", you need the words that follow to see that *Nothing* is a brand.

:::idea
Take a sentence, hide some words, and ask the network to restore them using the words on **both** sides. No labels needed: the hidden words are the answers.
:::

This is **masked language modelling** (MLM). A decoder cannot do it, because its causal mask blocks the right-hand side. So BERT uses the Transformer **encoder**.

For each hidden position $i$, with $\tilde x$ the damaged sentence:

$$P(y_i\mid\tilde x)=\text{softmax}(W_vh_i+b)$$

**An assumption to notice.** If several words are hidden, BERT predicts each one separately, as if they were independent: $P(\{y_i\}\mid\tilde x)\approx\prod_iP(y_i\mid\tilde x)$. A causal model's chain rule is exact; this product is not.

:::intuition[what is lost]
"[MASK] [MASK] is a city in the US." The first blank may say "New" and the second "Angeles". Each is fine alone, but together they are wrong, because the two predictions never talk to each other. This hardly matters for learning representations. It is one reason BERT is a poor writer.
:::

## How to hide a word

**The tempting way:** copy the causal mask and put $-\infty$ in the *columns* of the hidden words, so nobody can attend to them. This fails.

::viz{name=5-leak}

:::derive[why blocking attention leaks the answer]
The input at position 4 is still the vector of the true word "movie". The residual connection computes $h_4=x_4+\text{Attention}(x)_4$, so the true word goes straight to the output. The model copies it, reaches zero loss and learns nothing.

A causal model does not have this problem, because position $i$ predicts the **next** token, never its own input.
:::

**The right way:** damage the input itself. Replace the word with a special token [MASK] that has its own learned embedding, query, key and value. The true word is then nowhere in the network. Its query learns to say "I am a hole, show me what helps to fill me." This is a **denoising** objective: damage the text, then restore it.

## What to hide: 15%, and the 80/10/10 rule

::viz{name=5-mlm}

About 15% of positions are picked for prediction. Of those:

- **80%** become [MASK]
- **10%** become a random word
- **10%** stay as they are

In all three cases the model must predict the **original** word, and the position counts in the loss.

**Why 15%?** Hide too much and there is no context left. Hide too little and each sentence gives few training signals. At $T=512$, 15% gives about 77 targets, whereas GPT gets 512 from the same text. Later work found that larger models can gain from hiding up to 40%.

:::intuition[why not always use the mask token?]
[MASK] never appears in real tasks. A model that had only seen [MASK] at the positions it must predict could be lazy everywhere else. The random words teach it not to trust what it sees. The unchanged words teach it that what it sees is often right. It cannot tell which case it is in, so it has to build a good representation for every token.
:::

:::trap
Random replacement affects 10% **of the 15%**, so 1.5% of all tokens. [MASK] covers 12%, and unchanged targets another 1.5%.
:::

::viz{name=f5-mlm}

### The loss

$$\mathcal L_{MLM}=-\frac1{|\mathcal M|}\sum_{i\in\mathcal M}\log\hat p_{i,y_i}$$

This is ordinary cross-entropy with a one-hot target. Only the chosen positions count. The gradient at the logits is $\hat p_i-t_i$ for them and zero for all the others.

## Next sentence prediction

MLM never asks how two pieces of text relate. So BERT adds a second task. The input is a pair:

`[CLS] sentence A [SEP] sentence B [SEP]`

Half the time B really follows A (**IsNext**), half the time it is a random sentence (**NotNext**). A two-way classifier reads the final vector of [CLS]. That token has no meaning of its own, so training turns it into a summary of the pair.

::viz{name=5-input}

$$e_t=E_{token}[x_t]+E_{segment}[s_t]+E_{position}[t]$$

The three are **added**, not concatenated, so the width stays at 768. All are learned. The first [SEP] belongs to segment A.

The total loss is simply $\mathcal L_{MLM}+\mathcal L_{NSP}$, from the same forward pass.

:::beyond[what happened to NSP]
RoBERTa dropped NSP and did as well or better. A random sentence usually comes from another topic, so NSP mostly tests topic matching. ALBERT replaced it with sentence **order** prediction: the same two sentences, possibly swapped.
:::

## Architecture and size

| | BERT-base | BERT-large |
|---|---|---|
| Layers | 12 | 24 |
| Width | 768 | 1024 |
| Heads (each 64 wide) | 12 | 16 |
| Feed-forward width | 3072 | 4096 |
| Parameters | about 110M | about 340M |

Data: BookCorpus (800M words) and English Wikipedia (2,500M words). Vocabulary about 30,000 WordPiece tokens (exactly 30,522). Context up to 512.

:::beyond[the training recipe]
One million steps of 256 sequences, Adam with a learning rate of $10^{-4}$ after 10,000 warm-up steps, dropout 0.1. For 90% of the steps the sequences were only 128 tokens long, to save compute. BERT fixed its masks in advance. RoBERTa draws new ones each time a sequence is used (**dynamic masking**), which is simpler and slightly better.
:::


:::derive[counting BERT-base]
**Embeddings**, with the slides' $|V|=30000$: tokens $30000\cdot768=23.04$M, segments $2\cdot768=1536$, positions $512\cdot768=0.39$M. About 23.4M.

**Each layer**: $Q,K,V$ $3\cdot768^2=1.77$M, output projection $0.59$M, feed-forward $4.72$M. About 7.08M.

**Total**: $23.4+12\cdot7.08\approx108$M. Counting every bias, layer norm, the exact vocabulary and the pooler gives **109,482,240**.
:::

The general shape is $12Ld^2+(|V|+T_{max}+2)d$. The number of heads does not appear: heads only divide the width.

## Using BERT for a task

Think of a **body** (the pre-trained encoder) and a **head** (a small task model).

| | Feature extraction | Fine-tuning |
|---|---|---|
| Body | frozen | updated |
| Head | any model: logistic regression, Naive Bayes, a small network | usually one linear layer, random start |
| What is trained | about 1,500 numbers | all 110M plus the head |
| Labels needed | more | fewer, and it converges quickly |
| Compute | low: vectors can be saved and reused | full backward pass |

For $C$ classes the head is $\hat p=\text{softmax}(W_ch_{[CLS]}+b)$, which is only $2\cdot768+2=1538$ new parameters for sentiment. **No words are masked during fine-tuning.** That is where the 80/10/10 rule pays off.

**Why this beats word2vec.** Word2vec gives "bank" one vector for both the river and the loan. BERT computes each vector from the whole sentence, so the two differ, and "not good" is already combined before the head sees it.

### Extractive question answering

The answer is a stretch of the given paragraph. The model does not write anything. It **points** to where the answer starts and ends.

$$s_i=\text{softmax}_i(S\cdot h_i),\qquad e_i=\text{softmax}_i(E\cdot h_i)$$

$S$ and $E$ are two learned vectors of width 768, so the head has only 1,536 parameters. The softmax runs over **positions** in the paragraph, not over the vocabulary.

::viz{name=5-qa}

If the best end comes before the best start, the lecture's rule is to return an empty string: the answer is not in the paragraph.

:::beyond[better decoding]
In practice you pick the best **valid pair**: maximise $S\cdot h_i+E\cdot h_j$ with $i\le j\le i+L_{max}$. For questions without an answer, compare with the score of [CLS]. Long paragraphs are split into overlapping windows.
:::

::viz{name=f5-heads}

| Task | Input | Head reads |
|---|---|---|
| Sentiment | [CLS] sentence [SEP] | [CLS] |
| Entailment, paraphrase | [CLS] A [SEP] B [SEP] | [CLS] |
| Named entities, part of speech | [CLS] sentence [SEP] | every token |
| Extractive QA | [CLS] question [SEP] paragraph [SEP] | paragraph tokens, with $S$ and $E$ |

:::formula
$\mathcal L=\mathcal L_{MLM}+\mathcal L_{NSP}$ · share of all tokens: 12% [MASK], 1.5% random, 1.5% unchanged · parameters $\approx12Ld^2+(|V|+T_{max}+2)d$ · QA head $2d$
:::
