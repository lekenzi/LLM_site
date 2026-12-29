---
order: 31
title: "C-T5: encoder-decoder, BART, T5 objectives and fine-tuning"
group: Concept types
chapter: 7
---
:::idea
BART: a bidirectional encoder reads corrupted text; an autoregressive decoder rebuilds the original (great for denoising and OCR correction). T5 casts every task as text in, text out (labels become words, so no new head). The T5 paper compared objectives (prefix LM → target is the suffix; BERT-style/MASS → target is the whole text; span corruption → sentinels + the missing spans) and architectures (encoder-decoder best; decoder-only prefix LM close).
:::

:::facts
- Matching: prefix LM → suffix; masked seq2seq → entire text; random spans → sentinels + missing text <b class="pq">Sep26 S1 Q11 → D</b>. Prefix input “The quick brown fox” → target <b class="ans">jumps over the lazy dog</b> <b class="pq">Sep26 S1 Q12</b>.
- Span corruption “Thank you for &lt;X&gt; me to your &lt;Y&gt; last week.” → <b class="ans">&lt;X&gt; inviting &lt;Y&gt; party &lt;Z&gt;</b> <b class="pq">May26 Q2</b>. A sentinel target must end with the final sentinel <b class="pq">Apr25 Q14 → A, D</b>.
- T5 sentiment: map labels to “negative/positive” <em>or</em> “0/1” strings; <span class="no"><strong>✗</strong></span> update the vocab; <span class="no"><strong>✗</strong></span> add a linear layer <b class="pq">Dec24 Q9</b>. Regression: the objective need not change <b class="pq">Apr24 AN Q5</b>.
- Architecture study: <b class="ans">✓</b> enc-dec best for seq2seq; <b class="ans">✓</b> decoder + prefix-LM can match; <span class="no"><strong>✗</strong></span> sharing parameters always helps; <b class="ans">✓</b> encoder-only is weak at generation <b class="pq">Sep26 S2 Q12</b>.
- Big model, many epochs, small data → <b class="ans">overfitting, degrades</b> <b class="pq">Sep26 S2 Q6</b>.
- Gradual unfreezing goes <b class="ans">top → bottom</b> and <b class="ans">reduces forgetting</b>; multi-task pre-train + fine-tune <b class="ans">beats</b> multi-task alone; <span class="no"><strong>✗</strong></span> multi-task helps uniformly (site key wrong) <b class="pq">May26 Q18</b>.
- Adapters go <b class="ans">after the attention and/or FFN blocks</b> <b class="pq">May26 Q12</b>. BART = <b class="ans">enc-dec, corrupted input, autoregressive reconstruction</b> <b class="pq">Sep26 S2 Q17, Dec25(21) Q6</b>.
:::
