---
n: 6
title: Tokenizers
blurb: Before a model sees text, something cuts it into pieces. BPE, WordPiece and unigram models, worked by hand and run live.
part: Pre-training families
weeks: Week 5
pdf: ["Week 5/Week5_Tokenizers_Notes.pdf"]
---
## What is a good token?

A model works on integers. A **tokenizer** cuts text into pieces and gives each piece a number. There are three natural sizes.

::viz{name=6-granularity}

| | Characters | Sub-words | Words |
|---|---|---|---|
| Sequence length | very long | medium | short |
| Vocabulary | about 100 (or 256 bytes) | 30K–250K | millions |
| Unknown words | none | none, if built well | many |
| Meaning per token | almost none | good | best |
| Related forms (*enjoy*, *enjoyed*) | shared | shared | unrelated |

:::intuition
Think of a compression dictionary. Common strings get their own short code, rare ones are spelled out in smaller pieces. That is where BPE comes from: it was a 1994 compression algorithm.
:::

**What we want**: a moderate vocabulary, a way to handle any new word, and no dependence on one language.

**Why size matters.** The embedding table has $|V|d$ parameters and the output layer computes $|V|$ scores at every position. With $|V|=250$K and $d=4096$ that is a billion parameters per matrix. Text brings more trouble: typos, names, numbers, and languages such as Tamil or Finnish that build long words freely. Replacing unknown words with a single `<UNK>` throws the information away.

### The pipeline

1. **Normalise**: Unicode form, spaces, maybe lower-case.
2. **Pre-tokenise**: split into words, usually at spaces and punctuation.
3. **Learn** the vocabulary from word counts. This happens once.
4. At use time, apply the learned rules. After the model runs, join the pieces back together.

**Special tokens** such as `<go>`, `<stop>`, `[CLS]`, `[SEP]`, `[MASK]` and padding are added to the vocabulary by hand, depending on the model. They are never split or merged.

:::trap[normalisation is permanent]
If the tokenizer lower-cases, the model can never tell *Apple* from *apple*. Removing accents destroys words in many languages. Modern tokenizers normalise very little.
:::

## Byte pair encoding

:::idea
Start with single characters. Find the pair of neighbours that occurs most often. Glue it together. Repeat.
:::

1. Split each word into characters and add `</w>` to mark its end.
2. Count every neighbouring pair, weighted by how often the word occurs.
3. Merge the most frequent pair everywhere and add it to the vocabulary.
4. Repeat for a chosen number of merges.

::viz{name=6-bpe}

:::example[the lecture's corpus]
"knowing the name of something is different from knowing something. knowing something about everything isn't bad"

13 distinct words, 16 in total, 22 starting symbols, 112 symbols of text. The pairs (i, n) and (n, g) tie at 7. The slides take (i, n) → `in`. Next (in, g) → `ing`, count 7. Then (ing, `</w>`), 6; (t, h), 5; (m, e), 4.

A merge with count $c$ shortens the text by exactly $c$ symbols, as long as its occurrences do not overlap: 112, 105, 98, 92.
:::

$$|V_{final}|=|V_{start}|+\text{number of merges}$$

Nothing is removed. *i* and *n* stay in the vocabulary even after `in` exists, so any string can still be written.

:::trap[ties]
BPE has no rule for ties. Code usually takes the first pair it found; exam questions usually state a rule, such as alphabetical order. A different rule gives a different tokenizer. The animation lets you switch.
:::

::viz{name=f6-bpe}

### Using it

Split the new word into characters and **replay the merges in the order they were learned**. With merges *lo* then *he*: `h e l l o` → `h e l lo` → `he l lo`.

The result is always the same for the same word. **BPE-dropout** skips merges at random during training, so the model sees several cuts of a word and gets used to them.

:::intuition[why not just take the longest match?]
The model was trained on text cut by these merges in this order. Replaying them gives the same cuts at test time. A longest-match rule could produce splits the model has never seen.
:::

:::beyond[bytes instead of characters]
GPT-2 runs BPE on UTF-8 **bytes**. The starting vocabulary is exactly 256, so any text in any script can be encoded and `<UNK>` disappears. Its vocabulary is 256 + 50,000 merges + 1 end-of-text = **50,257**. A character such as த takes three bytes, which is one reason Indian languages often cost more tokens than English.
:::

**Languages without spaces.** BPE needs words first. Japanese or Chinese would need a separate segmenter such as Juman++ or MeCab. That does not scale to many languages, which motivates SentencePiece below.

## WordPiece

Two very common symbols end up next to each other often, just by chance. WordPiece asks whether a pair occurs more often **than its parts would suggest**:

$$\text{score}(a,b)=\frac{\text{count}(ab)}{\text{count}(a)\,\text{count}(b)}$$

::viz{name=6-wordpiece}

:::derive[this is mutual information]
With $N$ symbols, $\dfrac{P(ab)}{P(a)P(b)}\approx\dfrac{c(ab)/N}{c(a)c(b)/N^2}=N\cdot\text{score}$. $N$ is the same for every pair, so ranking by score is ranking by pointwise mutual information.
:::

On the lecture's corpus (i, n) scores $7/130=0.054$ and (n, g) scores $7/91=0.077$, so the tie is broken: *g* is rarer, and every *g* follows an *n*. The slide's table shows (a, d) on top with $1/6$. Over **all** pairs, though, the best is (r, y) with $1/3$: *y* occurs once and follows *r*. WordPiece likes to glue rare symbols first.

:::intuition
BPE asks "which pair is most common?" WordPiece asks "which pair is *surprisingly* common?"
:::

WordPiece marks pieces that continue a word with `##`: `k ##n ##o ##w`. At use time it does not replay merges. It takes the **longest matching prefix**, then continues with `##` pieces: *unaffable* → `un ##aff ##able`. If nothing matches, the whole word becomes [UNK].

::viz{name=f6-wordpiece}

## The unigram model and SentencePiece

A word can be cut in many ways. With $V=\{h,e,l,o,he,el,lo,ll,hell\}$, *hello* has 9 possible cuts. BPE's answer depends on merge order, not on which is best. The **unigram model** gives every piece a probability and picks the cut with the highest product:

$$x^*=\arg\max_{x\in S(X)}\sum_i\log p(x_i)$$

:::example
For *knowing* with $p(k)=p(now)=p(know)=p(knowing)=\frac3{16}$ and $p(ing)=\frac7{16}$: k·now·ing gives 0.015, know·ing gives 0.082, knowing gives **0.1875**. Every extra piece multiplies by something below 1, so fewer pieces usually win.
:::

A word of length $n$ has $2^{n-1}$ possible cuts. **Viterbi** finds the best one without listing them. Let $\alpha(t)$ be the best score for the first $t$ characters:

$$\alpha(0)=0,\qquad\alpha(t)=\max_{s<t}\big[\alpha(s)+\log p(X_{s+1..t})\big]$$

::viz{name=6-viterbi}

:::intuition[why it is right]
The best cut of the whole word ends with some last piece. Whatever comes before it must be the best cut of that shorter part, or we could swap in a better one. So it is enough to remember one score per position.
:::

::viz{name=f6-unigram}

### Training: shrink instead of grow

1. Start with a large vocabulary, for example all frequent substrings.
2. Estimate each piece's probability from counts.
3. Segment the corpus with Viterbi and count again.
4. Remove the pieces whose loss hurts the likelihood least, but never single characters.
5. Repeat until the target size.

This is expectation–maximisation: the segmentation is hidden, so we alternate between guessing it and re-estimating the probabilities. (The slides call the counting step E and the segmenting step M. Many textbooks name them the other way round.)

**SentencePiece** is the library. It reads raw text and treats the space as an ordinary symbol, `▁`. No word splitter is needed, so it works for any language, and joining the pieces gives back the exact text. It supports both unigram **and** BPE models: LLaMA 1 and 2 use its BPE mode.

:::note[Morfessor]
The unigram model maximises likelihood, $P(D\mid\theta)$. Morfessor adds a prior, $P(D\mid\theta)P(\theta)$, that prefers a small set of word parts and can use a few hand-labelled examples. It might cut *Ses-qui-pedalo-phobia* where the unigram model gives *Ses-qui-ped-alo-phobia*. It is useful for languages with rich word formation, such as Finnish.
:::

## Side by side

| | BPE | WordPiece | Unigram |
|---|---|---|---|
| Direction | grows | grows | shrinks |
| Chooses by | pair count | count ÷ parts | corpus likelihood |
| Stores | ordered merges | vocabulary | pieces with log-probabilities |
| Cuts new text by | replaying merges | longest match | Viterbi, or sampling |
| Used by | GPT-2/3/4, RoBERTa, LLaMA | BERT, ELECTRA | T5, ALBERT, XLNet |

:::formula
BPE: merge $\arg\max c(ab)$ · WordPiece: $c(ab)/(c(a)c(b))$ · $|V|=|V_0|+$ merges · Viterbi: $\alpha(t)=\max_s[\alpha(s)+\log p(X_{s+1..t})]$
:::

:::trap
- Weight pair counts by **word frequency**.
- Do not remove the old symbols from the vocabulary after a merge.
- WordPiece's denominator uses counts of the **current** tokens, which change after each merge.
- SentencePiece is a library, unigram is an algorithm.
:::
