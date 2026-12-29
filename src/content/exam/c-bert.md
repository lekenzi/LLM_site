---
order: 29
title: "C-BERT: masked LM, NSP, inputs, downstream heads"
group: Concept types
chapter: 5
---
:::idea
BERT is encoder-only and bidirectional. Pre-training: mask 15% of tokens (80% \[MASK\], 10% random, 10% unchanged) and predict them; NSP predicts whether sentence B really follows A (50% real, 50% random). Input $=$ token + segment + learned position embedding, with \[CLS\] at the start and \[SEP\] between sentences, max 512 tokens, WordPiece vocabulary. Use \[CLS\] for classification and per-token outputs for tagging.
:::

:::facts
- BERT = Bidirectional Encoder Representations from Transformers <b class="pq">Apr24 FN Q3</b>.
- The two NSP sentences are distinguished by <b class="ans">learnable segment embeddings</b> <b class="pq">Sep26 S1 Q4</b>; negatives are <b class="ans">random corpus sentences (50%)</b> <b class="pq">Sep26 S2 Q5</b>.
- <b class="ans">✓</b> 512 max length, <b class="ans">✓</b> contiguous text, <b class="ans">✓</b> \[CLS\]/\[SEP\] added, <span class="no"><strong>✗</strong></span> BPE vocabulary (it is WordPiece) <b class="pq">May26 Q5</b>.
- 4-class: <b class="ans">\[CLS\] → classifier</b> <b class="pq">Dec25(18) Q4</b>; multi-label: <b class="ans">\[CLS\] → linear → sigmoid per label</b> <b class="pq">Dec25(21) Q5</b>; disease names: <b class="ans">NER</b> <b class="pq">Dec25(18) Q5</b>.
- Feature-based MCQ-QA: <b class="ans">✓</b> pairs \[CLS\] Q \[SEP\] choice; <b class="ans">✓</b> frozen features → trainable linear + softmax; <span class="no"><strong>✗</strong></span> BERT weights updated; <span class="no"><strong>✗</strong></span> autoregressive generation <b class="pq">Sep26 S2 Q15</b>.
- BERT vs GPT: <b class="ans">✓</b> bidirectional vs causal, <b class="ans">✓</b> MLM vs next token; <span class="no"><strong>✗</strong></span> “BERT autoregressive, GPT autoencoding” (swapped) <b class="pq">Sep26 S2 Q11</b>.
- Preprocessing: <b class="ans">✓</b> special tokens, <b class="ans">✓</b> subword tokenizer, <b class="ans">✓</b> positions; <span class="no"><strong>✗</strong></span> remove punctuation <b class="pq">Aug25 Q5</b>. KV cache is useless for BERT: <b class="ans">TRUE</b> <b class="pq">Apr25 Q5</b>.
:::

:::trap
BERT uses WordPiece, not BPE. “Feature-based” means frozen.
:::
