---
order: 27
title: "C-ARCH: architecture, masks, normalisation, teacher forcing"
group: Concept types
chapter: 2
---
:::idea
An encoder layer is self-attention (every token sees every token) followed by an FFN, each wrapped in add & LayerNorm. A decoder layer adds a <em>masked</em> self-attention (no peeking ahead) and cross-attention (queries from the decoder, keys and values from the encoder). Training feeds the true previous tokens (teacher forcing), so all positions train in parallel. Inference must feed the model's own outputs.
:::

:::facts
- <b class="ans">✓</b> Encoder: each token attends to every other token. <span class="no"><strong>✗</strong></span> “because the encoder uses a causal mask” <b class="pq">Sep26 S1 Q1 → C</b>
- <b class="ans">✓</b> The decoder mask preserves the auto-regressive property (prediction at $t$ depends only on $<t$) <b class="pq">May26 Q1</b>. It is <span class="no"><strong>not</strong></span> for padding or \[CLS\]/\[SEP\].
- <b class="ans">✓</b> MHSA is part of the encoder; <b class="ans">✓</b> teacher forcing speeds up MT training <b class="pq">Dec24 Q4</b>; <span class="no"><strong>✗</strong></span> “a self-attention block (in general) uses a mask”.
- <b class="ans">✓</b> Teacher forcing converges faster than autoregressive training; <b class="ans">✓</b> start with teacher forcing then switch <b class="pq">Apr25 Q9</b>.
- <b class="ans">✓</b> CLM predicts $x_{t+1}$ from $x_1..x_t$; teacher forcing conditions on the ground-truth prefix; at inference there is no ground truth → <strong>exposure bias</strong>; the <strong>masked self-attention</strong> enforces CLM <b class="pq">Dec25(18) Q22–25</b>.
- <b class="ans">✓</b> BatchNorm with batch size 1: the statistics are meaningless <b class="pq">Dec25(21) Q1</b>. LN normalises per sample across features.
- Position information can be injected into the attention layer instead of the input embeddings: <b class="ans">TRUE</b> <b class="pq">Apr24 FN Q4</b>.
:::

:::trap
“Masked” always means causal (future) masking in these questions, not padding. Cross-attention's Q comes from the decoder.
:::
