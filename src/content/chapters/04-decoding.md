---
n: 4
title: Decoding strategies
blurb: The model gives probabilities. Something still has to pick a word. Why the safest choice every time makes dull text, and how to add risk with control.
part: The Transformer
weeks: Week 3
pdf: ["Week 3/week3_notes.pdf"]
---
## Two families

At each step the model outputs $P(x_i\mid x_{<i})$ over the whole vocabulary. **Decoding** is the rule that turns it into a token. The rule is separate from the model.

- **Deterministic**: exhaustive, greedy and beam search. Same prompt, same output, every time.
- **Stochastic**: top-k, top-p, temperature. Randomness on purpose, inside limits.

:::idea
Greedy always takes the most likely next word. Beam search keeps a few half-finished sentences and picks the best at the end. Sampling rolls dice, but only among words that make sense.
:::

## Searching for the best sentence

**Exhaustive search** scores every sequence of length $T$ and returns the best. At step $t$ that takes $|V|^{t-1}$ runs of the model, and $|V|^T$ candidates at the end. With GPT-1's vocabulary the count passes the number of atoms in the observable universe at about 18 tokens.

**Greedy search** takes the best token at each step: $T$ runs in total. It is short-sighted.

**Beam search** keeps the best $k$ partial sequences. Each step costs $k$ runs and $k|V|$ candidate scores.

::viz{name=4-search}

:::example[greedy is not optimal]
Let $p(A)=0.5$, $p(B)=0.4$, and suppose the best word after $A$ has probability 0.5 and the best after $B$ has 0.8. Greedy starts with $A$ and ends at $0.5\cdot0.5=0.25$. Starting with $B$ gives $0.4\cdot0.8=0.32$. The word that looked best first was not the start of the best sequence.
:::

:::trap[a decoding table is not a fixed grid]
Only the first column is fixed. Every later column is $P(\cdot\mid\text{prefix})$ and changes when the prefix does. You cannot pick the best path through a table that was computed for a different prefix.
:::

**Beam width 1 is greedy.** A wider beam explores more, at proportional cost. It keeps *sequences*, not tokens: a token pruned as a first word can still appear later.

**Reading off the answer.** Each kept sequence stores a pointer to the prefix it came from. At the end, take the best finished sequence and follow the pointers back (backtracking).

**Length normalisation.** Every factor is below 1, so longer sentences always score lower. Compare the average log-probability instead: $\frac1T\sum_i\log P(x_i\mid x_{<i})$.

::viz{name=f4-beam}

### Why search gives dull text

The surprise of a word is $-\log p$. Holtzman et al. compared the probability of each chosen token in human text and in beam-search output. Beam search sits near 1 almost all the time. Human text jumps around, and often uses unlikely words.

:::intuition
A person who always says the most predictable thing is boring, and never wrong. For translation that is what you want: there is roughly one right answer. For a story it is not.
:::

Search methods also fall into loops. Once a phrase has appeared, repeating it becomes more likely, and nothing breaks the cycle.

## Sampling

Drawing from the full distribution has the opposite problem. Each rare token is unlikely, but there are tens of thousands, and together they hold real probability. Sooner or later one is picked and the text derails. So cut the tail first.

::viz{name=4-sampling}

**Top-k.** Keep the $k$ most likely tokens, renormalise, sample. $k=1$ is greedy.

The trouble is that one $k$ does not fit all situations. After "She said, 'I never ___'" dozens of words are fine, and $k=5$ cuts good ones. After "I ate the pizza while it was still ___" the answer is almost surely "hot", and $k=5$ lets nonsense in.

**Temperature.** Divide the logits by $T$ first:

$$p_i=\frac{e^{u_i/T}}{\sum_je^{u_j/T}}$$

$T\to0$ gives greedy. $T=1$ changes nothing. $T\to\infty$ gives a uniform distribution. The **order** never changes, so temperature alone never affects greedy or which tokens are in the top $k$.

**Top-p (nucleus).** Fix the probability mass instead of the count. Sort, add up from the top, stop at the first token where the total reaches $p$ (that token is included), renormalise, sample. The set grows when the model is unsure and shrinks when it is confident.

:::example[top-p on both cases, p = 0.6]
Flat: $0.16,0.30,0.42,0.52,0.61$: five tokens. Peaked: $0.55,0.65$: two tokens, "hot" with $0.55/0.65=0.85$ and "cooling" with $0.15$.
:::

**In practice** these are combined: temperature, then top-k or top-p, then renormalise and sample. Many systems add a repetition penalty, which lowers the logits of tokens already used.

::viz{name=f4-sample}

:::beyond[contrastive decoding and min-p]
**Contrastive decoding** scores a token by how much more a strong model likes it than a weak one, which removes generic choices. **Min-p** keeps tokens whose probability is at least a fraction of the top token's, so the cut-off adapts to confidence.
:::

## Summary

| Method | Runs per step | Random? | Best for | Weakness |
|---|---|---|---|---|
| Exhaustive | $\lvert V\rvert^{t-1}$ | no | nothing practical | exponential |
| Greedy | 1 | no | short factual answers | short-sighted, loops |
| Beam, $k$ | $k$ | no | translation, summaries | bland, slower |
| Top-k | 1 | yes | variety | one $k$ does not fit all steps |
| Top-p | 1 | yes | open-ended text | needs tuning with $T$ |
| Temperature | 1 | modifier | – | does not remove the tail |

:::formula
$p_i=e^{z_i/T}/\sum_je^{z_j/T}$ · top-p: keep up to the first cumulative sum $\ge p$ · renormalised $p_i/\sum_{kept}p$ · beam: $k$ runs and $k|V|$ scores per step
:::

:::trap
- Include the token that **crosses** $p$.
- Turn logits into probabilities before applying top-p.
- Temperature changes which tokens top-p keeps, but not which ones top-k keeps.
- Greedy after any temperature is still deterministic. So is top-k with $k=1$.
:::
