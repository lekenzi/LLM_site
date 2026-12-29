---
order: 28
title: "C-GPT: language modelling, GPT family, fine-tuning vs prompting, decoding"
group: Concept types
chapter: 3
---
:::idea
GPT is a decoder-only Transformer trained to predict the next token. GPT-1: pre-train, then fine-tune with a task head (needs labels). GPT-2 (1.5B, WebText, 1024 context): zero-shot by phrasing the task as text, no weight updates. GPT-3 (175B, 2048 context, learned APE, composite data): few-shot in-context learning. Decoding: greedy and beam are deterministic; sampling (top-$k$, top-$p$) is random.
:::

:::facts
- GPT = <b class="ans">Generative Pre-trained Transformer</b> <b class="pq">Apr24 AN Q3</b>. GPT-3: <b class="ans">✓</b> absolute PE, <b class="ans">✓</b> composite dataset, <span class="no"><strong>✗</strong></span> encoder-decoder <b class="pq">Dec24 Q7</b>.
- <b class="ans">✓</b> All parameters are random at the start of pre-training; <b class="ans">✓</b> fine-tuning generally needs labels; <span class="no"><strong>✗</strong></span> fine-tuning minimises only the CLM loss; <span class="no"><strong>✗</strong></span> all parameters are random during fine-tuning <b class="pq">Dec24 Q8</b>.
- Fine-tuning updates weights (often with a new head); zero-shot freezes weights and uses the prompt; <span class="no"><strong>✗</strong></span> zero-shot beats fine-tuning when labels are abundant <b class="pq">May26 Q6</b>.
- GPT-2 zero-shot = natural-language prompts, no weight updates <b class="pq">Sep26 S1 Q10</b>.
- Same output every run → <b class="ans">greedy, beam</b> <b class="pq">Apr24 Q9/Q8</b>. Different outputs → <b class="ans">top-$p$ at any T, top-$K$ with $K\ge2$</b> <b class="pq">Dec25(18) Q14, Dec25(21) Q23, Dec24 Q10</b>. Top-$K$ with $K=1$, temperature 0, or greedy after temperature stays deterministic.
- <b class="ans">✓</b> beam $k=1$ = greedy; <b class="ans">✓</b> greedy is repetitive and deterministic; <b class="ans">✓</b> top-$p$ has a dynamic candidate set; <span class="no"><strong>✗</strong></span> top-$k$ guarantees grammaticality <b class="pq">Sep26 S2 Q14</b>.
- Translation, consider a few hypotheses cheaply → <b class="ans">beam search</b> <b class="pq">Sep26 S1 Q3</b>. Degenerate outputs = loops and repeats <b class="pq">Apr25 Q13</b>.
- Causal models: <b class="ans">✓</b> cannot condition on future tokens; <b class="ans">✓</b> identical prefixes give identical distributions; <span class="no"><strong>✗</strong></span> causal masking makes training cost linear. Disputed: “removing PE makes GPT permutation-invariant” (keyed true; really false) <b class="pq">Dec25(21) Q22</b>.
:::

:::trap
Temperature does not make greedy random. “Beam width $<1$” is a nonsense option.
:::
