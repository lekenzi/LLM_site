---
n: 15
title: PEFT and instruction tuning
blurb: Teach a huge model something new by training a tiny part of it. LoRA, adapters and prompts, and how a text predictor learns to follow instructions.
part: Training and using large models
weeks: Course week 8
pdf: []
---
:::note[mostly new text]
The notes cover this in [I04](/exam/i04/) and a section on adapters in week 7. The rest is added here, with links to the original papers.
:::

## Why not train everything?

Full fine-tuning of a 7B model needs about 112 GB for weights, gradients and optimizer states, and it leaves you with a complete 14 GB copy for every task. **Parameter-efficient fine-tuning** (PEFT) freezes the model and trains a small addition, often well under 1%.

:::idea
The model already knows the language and the world. A new task needs a small correction, and a small correction can be stored in few numbers.
:::

## LoRA

Freeze the weight matrix $W$ and learn a change that is forced to be simple ([Hu et al. 2021](https://arxiv.org/abs/2106.09685)):

$$W'=W+\frac{\alpha}{r}BA,\qquad B\in\mathbb R^{d\times r},\ A\in\mathbb R^{r\times k},\ r\ll d$$

::viz{name=15-lora}

A full update of a $4096\times4096$ matrix has 16.8M numbers. With $r=8$, $A$ and $B$ together have $8\cdot(4096+4096)=65{,}536$: 0.4%.

:::example
$r=8$ on $W_Q$ and $W_V$ in 32 layers with $d=4096$: $2\cdot32\cdot65{,}536=4{,}194{,}304$ parameters, 0.06% of 7B. The file is a few megabytes.
:::

**Why start with $B=0$?** Then $BA=0$ and the model starts exactly where pre-training left it. $A$ is random, so that $B$ gets a useful gradient. If both were zero, neither would ever move.

:::intuition[why low rank is enough]
A matrix of rank $r$ can only act along $r$ directions. Adapting to a task means strengthening or weakening a handful of features the model already has, not inventing thousands. Measurements agree: fine-tuning can succeed in a surprisingly small subspace ([Aghajanyan et al. 2020](https://arxiv.org/abs/2012.13255)).
:::

**At inference** add $BA$ to $W$ once and throw the two away. No extra time. Or keep them separate and switch between many tasks over one base model.

**The scale $\alpha/r$** keeps the size of the update about the same when you change $r$.

::viz{name=f15-lora}

### QLoRA

Store the frozen weights in **4 bits** and train LoRA on top in 16 bits ([Dettmers et al. 2023](https://arxiv.org/abs/2305.14314)). A 7B model shrinks from 14 GB to about 3.5 GB, so it can be tuned on a gaming GPU. The 4-bit format, NF4, places its 16 levels where normally distributed weights are dense. Gradients flow **through** the frozen weights but never change them.

## Where else can you attach something?

::viz{name=15-attach}

| Method | What is trained | Where | Parameters | Slower at inference? |
|---|---|---|---|---|
| LoRA | $A$, $B$ | beside weight matrices | $r(d+k)$ each | no, once merged |
| Adapter | small down-up network with a skip | after attention and feed-forward | $2dr+r+d$ each | a little |
| Prompt tuning | $k$ soft tokens | in front of the input | $kd$ | uses context |
| Prefix tuning | keys and values | in front, in **every** layer | $2Lkd$ | uses context |
| BitFit | only the biases | everywhere | about 0.1% | no |

**Adapters** ([Houlsby et al. 2019](https://arxiv.org/abs/1902.00751)) compute $h+W_{up}\sigma(W_{down}h)$. In T5's study a small size was enough for small tasks, while translation needed far more.

**Prompt tuning** ([Lester et al. 2021](https://arxiv.org/abs/2104.08691)) learns vectors that are not words. It matches full fine-tuning only for very large models, around 10B parameters and up. **Prefix tuning** ([Li & Liang 2021](https://arxiv.org/abs/2101.00190)) steers every layer and is therefore stronger.

:::intuition
Full fine-tuning rebuilds the engine. LoRA bolts a small part onto it. Prompt tuning leaves the engine alone and finds the best thing to whisper to the driver.
:::

::viz{name=f15-attach}

## Instruction tuning

A raw model continues text. Ask "What is the capital of France?" and it may answer "What is the capital of Spain?", because quizzes look like that.

**Instruction tuning** trains on many tasks written as instruction and answer. The surprise is that it helps on tasks **not** in the training set: the model learns the general idea of following an instruction.

- **FLAN** ([Wei et al. 2021](https://arxiv.org/abs/2109.01652)): 62 data sets with several templates each. It tested on whole groups of tasks that had been held out.
- **T0** ([Sanh et al. 2021](https://arxiv.org/abs/2110.08207)): the same idea with an 11B encoder–decoder and prompts written by many people.
- **Super-NaturalInstructions**: over 1,600 tasks with written definitions.

Tasks are mixed with caps or temperatures, as in [chapter 7](/ch/07-bart-t5/#several-tasks-at-once).

:::beyond[practical details]
**Loss mask.** Compute the loss only on the answer. Otherwise the model spends effort learning to write users' questions.

**Quality over quantity.** LIMA reached good chat behaviour with 1,000 carefully chosen examples ([Zhou et al. 2023](https://arxiv.org/abs/2305.11206)).

**Chat template.** Special tokens mark who is speaking. Training and serving must use exactly the same template.
:::

## Choosing a method

:::beyond
| Situation | Try first |
|---|---|
| The model can do it but needs direction | a better prompt with examples |
| It lacks facts that change or are private | retrieval: put documents into the prompt |
| It needs a style, a format or a narrow skill | LoRA |
| It needs a large new ability, with plenty of data | full fine-tuning |
| It must learn a new language or domain | continued pre-training, then the above |
:::

:::formula
LoRA $W+\frac\alpha rBA$, $r(d+k)$ parameters per matrix · adapter $2dr+r+d$ · prompt tuning $kd$ · prefix tuning $2Lkd$
:::

:::trap
- LoRA's $B$ starts at zero, $A$ does not.
- LoRA saves **training** memory. The merged model is as large as before.
- Prompt tuning learns vectors, not words. Writing a good prompt is a different thing.
- Instruction tuning is judged on **unseen** tasks.
:::
