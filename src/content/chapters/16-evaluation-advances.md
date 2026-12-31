---
n: 16
title: Evaluation and recent advances
blurb: How to tell whether a model is good, how preferences are trained into it, and where the field has gone since.
part: Training and using large models
weeks: Course weeks 9 and 12
pdf: []
---
:::note[mostly new text]
The notes have a short summary in [I08](/exam/i08/), one line on recent advances in [I09–I10](/exam/i09-i10/), and an RLHF section in week 8.1. The rest is added here, with links to the original papers.
:::

## Perplexity

A language model gives every next token a probability. Good models give the real next token a high one.

$$\text{PPL}=\exp\left(-\frac1N\sum_{i=1}^{N}\ln p(x_i\mid x_{<i})\right)$$

::viz{name=16-ppl}

:::intuition
Perplexity is the number of equally likely options the model is hesitating between. A perplexity of 5 feels like rolling a five-sided die at every token.
:::

:::example
$p=0.5,0.25,0.125,0.125$: the average of $-\ln p$ is 1.559, so $\text{PPL}=e^{1.559}=4.76$. It is the geometric mean of $1/p$.
:::

::viz{name=f16-ppl}

**Limits.** You can compare perplexities only with the same tokenizer and the same text. And it measures prediction, not usefulness: a model tuned for chat often has a *worse* perplexity on web text.

## Benchmarks

| Name | What it tests | Form |
|---|---|---|
| GLUE, SuperGLUE | language understanding | classification |
| MMLU | knowledge in 57 subjects | multiple choice |
| BIG-bench, BBH | over 200 varied tasks; the hard subset | mixed |
| HellaSwag, Winogrande | common sense | multiple choice |
| ARC | school science | multiple choice |
| TruthfulQA | common misconceptions | multiple choice or free |
| GSM8K | school maths in words | final number |
| HumanEval | small programs | run the tests |
| HELM | many scenarios × 7 measures | accuracy, calibration, robustness, fairness, bias, toxicity, efficiency |

**Scoring multiple choice.** Usually you do not ask for a letter. You compare the probability the model gives to each answer text, often divided by its length. That choice alone can move a score by several points.

:::trap[why scores mislead]
**Contamination**: test questions appear in the training data. **Saturation**: everyone scores 95%. **Prompt sensitivity**: another template, another ranking. **Small samples**: on 200 questions, a 3-point gap is noise. For an accuracy $p$ on $n$ questions the standard error is $\sqrt{p(1-p)/n}$: 2.8 points at $p=0.8$, $n=200$.
:::

::viz{name=f16-noise}

### Judging open answers

- **BLEU and ROUGE** count shared word groups with a reference. Cheap, but blind to meaning.
- **People** compare two answers. The gold standard, slow and expensive. Chatbot Arena turns millions of votes into a ranking ([paper](https://arxiv.org/abs/2403.04132)).
- **A strong model as judge** is fast and agrees well with people, with known weaknesses: it favours the first answer, longer answers and its own style ([Zheng et al. 2023](https://arxiv.org/abs/2306.05685)). Swap the order and average.

:::beyond[the evaluation that matters]
Collect 100 to 200 real examples from your own application, write down what a good answer needs, and score every change on them. That tells you more than any public leaderboard.
:::

## Training on preferences

[Instruction tuning](/ch/15-peft/#instruction-tuning) teaches by example. But for many questions it is much easier to say which of two answers is better than to write the perfect one.

::viz{name=16-align}

### RLHF

1. **SFT**: fine-tune on demonstrations.
2. **Reward model**: from pairs with a preferred $y_w$ and a rejected $y_l$, learn a score. The Bradley–Terry model says $P(y_w\succ y_l)=\sigma(r_w-r_l)$, so
$$\mathcal L_{RM}=-\log\sigma\big(r(x,y_w)-r(x,y_l)\big)$$
3. **Reinforcement learning** (PPO): generate, score, adjust, while staying close to the starting model:
$$\max_\pi\ \mathbb E\big[r(x,y)\big]-\beta\,KL(\pi\,\Vert\,\pi_{ref})$$

It works, but it needs up to four models in memory (policy, reference, reward, value) and careful tuning.

::viz{name=f16-rlhf}

### DPO: skip the reward model

Direct preference optimisation ([Rafailov et al. 2023](https://arxiv.org/abs/2305.18290)) trains on the pairs directly:

$$\mathcal L_{DPO}=-\log\sigma\left(\beta\left[\log\frac{\pi(y_w\mid x)}{\pi_{ref}(y_w\mid x)}-\log\frac{\pi(y_l\mid x)}{\pi_{ref}(y_l\mid x)}\right]\right)$$

:::derive[from RLHF to DPO]
**1.** The RLHF objective has a known best solution: $\pi^*(y\mid x)=\frac1{Z(x)}\pi_{ref}(y\mid x)\,e^{r(x,y)/\beta}$.

**2.** Solve for the reward: $r(x,y)=\beta\log\frac{\pi^*(y\mid x)}{\pi_{ref}(y\mid x)}+\beta\log Z(x)$. So every policy corresponds to a reward.

**3.** Put it into Bradley–Terry. The unknown $Z(x)$ is the same for both answers and **cancels** in the difference.

What remains is a loss in $\pi$ alone: ordinary supervised training.
:::

:::intuition
Raise the preferred answer and lower the rejected one, both measured against the old model. Once the gap is large, the gradient fades, so settled pairs stop pulling.
:::

::viz{name=f16-dpo}

| | RLHF with PPO | DPO |
|---|---|---|
| Models in memory | up to 4 | 2 |
| Learns from | new samples it generates | a fixed set of pairs |
| Training | reinforcement learning, delicate | like classification |
| Weak point | exploiting the reward model | pairs unlike its own output |

:::trap[reward hacking]
The reward model is only an estimate. Push hard enough and the policy finds its mistakes: longer answers, flattery, confident tone. Measured reward goes up while real quality falls. That is why the KL penalty is there.
:::

## Where the field has gone

**Mixture of experts.** More parameters, same work per token. See [chapter 8](/ch/08-landscape-scaling/#mixture-of-experts).

**Long context.** Positions can be stretched by rescaling RoPE's angles ([chapter 12](/ch/12-position-encoding/)). Memory is handled by grouped-query attention, FlashAttention and paging ([chapter 11](/ch/11-flash-inference/)). Having a long window and using it are different things: models find facts at the start and end of a long prompt more reliably than in the middle ([Liu et al. 2023](https://arxiv.org/abs/2307.03172)).

:::beyond[reasoning models]
Asking a model to write out its steps improves maths and logic (**chain of thought**, [Wei et al. 2022](https://arxiv.org/abs/2201.11903)). Reasoning models go further: reinforcement learning on problems whose answers can be **checked**, such as maths and code, rewards long and correct trains of thought. DeepSeek-R1 ([2025](https://arxiv.org/abs/2501.12948)) showed that behaviour such as re-checking a step can emerge from this. The effect is a third way to spend compute: not only on size or data, but on thinking time per question.

**GRPO**, the algorithm used there, drops the value model. It samples several answers to one question and rewards those that beat the group's average.
:::

::viz{name=f16-grpo}

:::beyond[retrieval and tools]
A model's knowledge stops at its training date. **Retrieval** puts fresh documents into the prompt. **Tool use** lets it call a calculator, a search or a program. **Agents** do this in a loop, where small error rates add up: 95% per step over 20 steps leaves 36%.
:::

:::formula
$\text{PPL}=e^{-\frac1N\sum\ln p}=2^{\text{bits per token}}$ · Bradley–Terry $\sigma(r_w-r_l)$ · DPO $-\log\sigma(\beta[\Delta_w-\Delta_l])$ with $\Delta=\log\pi/\pi_{ref}$ · standard error $\sqrt{p(1-p)/n}$
:::

:::trap
- Average the **logs**, then exponentiate. Do not average the probabilities.
- DPO has no separate reward model, but it still needs the reference model.
- MMLU has 57 subjects; HELM has 7 measures.
:::
