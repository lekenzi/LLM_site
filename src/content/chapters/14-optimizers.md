---
n: 14
title: Optimizers and stability
blurb: From plain gradient descent to AdamW and LION, why training starts slowly on purpose, and what to do when the loss suddenly jumps.
part: Training and using large models
weeks: Course week 7
pdf: []
---
:::note[mostly new text]
The notes have a one-page summary of this topic, in [I09–I10](/exam/i09-i10/), and short sections in weeks 7 and 8.1. The rest is added here, with links to the original papers.
:::

## The job of an optimizer

:::idea
The gradient says which way is uphill. The optimizer decides how far to step the other way, for each weight, using what it remembers of earlier gradients.
:::

**Gradient descent**, $\theta\leftarrow\theta-\eta g$, uses one step size for every weight. If the loss is a narrow valley, a step that suits the steep walls is far too small for the gentle floor.

::viz{name=14-race}

**Momentum** averages past gradients. Zigzags across the valley cancel and movement along it adds up.

**Adam** ([Kingma & Ba 2014](https://arxiv.org/abs/1412.6980)) also tracks how large each weight's gradients usually are, and divides by that:

$$m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\qquad v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2$$

$$\hat m_t=\frac{m_t}{1-\beta_1^t},\quad\hat v_t=\frac{v_t}{1-\beta_2^t},\qquad\theta_t=\theta_{t-1}-\eta\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}$$

:::intuition
Think of $\hat m/\sqrt{\hat v}$ as signal over noise. If the gradients agree, the ratio is near ±1 and the weight moves a full step $\eta$. If they keep changing sign, it is near 0 and the weight waits. Every weight gets its own step size.
:::

:::derive[why the correction]
Start with $m_0=0$. After one step $m_1=(1-\beta_1)g_1$: with $\beta_1=0.9$ only a tenth of the gradient. For steady gradients, $E[m_t]=(1-\beta_1^t)E[g]$, so dividing by $1-\beta_1^t$ removes the bias. For $v$ with $\beta_2=0.999$ it matters for thousands of steps. On the very first step the update is exactly $\eta\cdot\text{sign}(g)$.
:::

### AdamW: decay done properly

Weight decay pulls weights towards zero. Adding $\lambda\theta$ to the gradient, as in classic L2, goes wrong in Adam: the term is then divided by $\sqrt{\hat v}$, so weights with large gradients are hardly decayed. **AdamW** ([Loshchilov & Hutter 2017](https://arxiv.org/abs/1711.05101)) applies the decay directly to the weight, outside the scaling:

$$\theta_t=\theta_{t-1}-\eta\left(\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}+\lambda\theta_{t-1}\right)$$

Now every weight shrinks at the same relative rate. This is the default for large models. GPT-3 used $\beta_2=0.95$, LLaMA $\lambda=0.1$. Norm parameters and biases are usually not decayed.

### Less memory: Adafactor and LION

Adam stores two extra numbers per weight. For 7B parameters in 32 bits that is 56 GB.

**Adafactor** keeps row and column sums of $v$ instead of the full matrix: $n+m$ numbers instead of $nm$. T5 and PaLM used it.

**LION** ([Chen et al. 2023](https://arxiv.org/abs/2302.06675)), found by automated search, keeps only momentum and uses only the **sign**:

$$c_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\qquad\theta_t=\theta_{t-1}-\eta\,(\text{sign}(c_t)+\lambda\theta_{t-1}),\qquad m_t=\beta_2m_{t-1}+(1-\beta_2)g_t$$

Every weight moves by exactly $\eta$, so it needs a smaller learning rate (3 to 10 times below AdamW's) and a larger weight decay.

| | Extra numbers per weight | Step size per weight | Used in |
|---|---|---|---|
| SGD | 0 | same for all | vision |
| Momentum | 1 | same for all | vision |
| Adam, AdamW | 2 | adapted | most LLMs |
| Adafactor | near 0 (1 with momentum) | adapted, approximate | T5, PaLM |
| LION | 1 | exactly $\eta$ | some recent models |

::viz{name=f14-race}

## Learning-rate schedules

::viz{name=14-schedule}

**Warm-up** raises the rate from 0 over the first few thousand steps. At the start Adam's $v$ rests on a handful of gradients and is unreliable, and a wrong large step can do lasting damage.

**Decay** then lowers it, usually along a cosine:

$$\eta_t=\tfrac12\eta_{max}\left(1+\cos\frac{\pi(t-t_w)}{T-t_w}\right)$$

:::example
Warm-up over 1,000 steps to $10^{-3}$, then cosine over 9,000. At step 5,500 the cosine is halfway: $5\times10^{-4}$.
:::

Other shapes: $1/\sqrt t$ (the original Transformer and T5), linear, or constant with a short drop at the end.

:::intuition
Large steps early to find a good region, small steps late to settle into it. A constant rate keeps bouncing around the bottom because each batch is noisy.
:::

::viz{name=f14-schedule}

## Gradient clipping

If the norm of the whole gradient exceeds $c$, shrink it to length $c$:

$$g\leftarrow g\cdot\min\left(1,\frac{c}{\lVert g\rVert}\right)$$

$g=[3,4]$ with $c=1$ becomes $[0.6,0.8]$. The direction stays, only the length changes. Clipping each entry separately would change the direction. Most large models use $c=1$.

## When training goes wrong

::viz{name=14-spike}

**What you see:** the loss jumps, then recovers or runs away to NaN. The gradient norm often rises a few hundred steps earlier, so watch it.

**Common causes:** a bad batch (repeated or corrupt text), a learning rate too high for the current region, attention scores that grow until the softmax saturates, FP16 overflow.

**What to do, in order:**

1. Go back to a checkpoint from before the jump and skip the batches around it.
2. Lower the learning rate, for a while or for good.
3. Clip harder.
4. For next time: BF16, longer warm-up, pre-norm, **QK-norm** (normalise queries and keys), and a **z-loss** that keeps output logits small.

::viz{name=f14-spike}

:::beyond[scaling the learning rate]
With a larger batch, gradients are less noisy, so the rate can rise: roughly in proportion for SGD, with the square root for Adam. The gain stops at a critical batch size. When the model gets wider, the best rate changes too. **μP** ([Yang et al. 2022](https://arxiv.org/abs/2203.03466)) is a set of scaling rules that lets you tune on a small model and carry the rate over.
:::

:::formula
Adam $\theta-\eta\hat m/(\sqrt{\hat v}+\epsilon)$ · AdamW adds $-\eta\lambda\theta$ · LION $\theta-\eta\,(\text{sign}(c)+\lambda\theta)$ · clip $g\min(1,c/\lVert g\rVert)$ · cosine $\frac12\eta_{max}(1+\cos\pi p)$, with $p$ the progress after warm-up
:::

:::trap
- Warm-up steps do not count in the cosine's progress.
- Clip by the norm of **all** gradients together.
- L2 regularisation and weight decay are the same for SGD, not for Adam.
:::
