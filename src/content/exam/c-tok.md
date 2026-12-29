---
order: 30
title: "C-TOK: tokenizer concepts"
group: Concept types
chapter: 6
---
:::facts
- Character-level: <b class="ans">✓</b> the vocab does not grow with new English text; <b class="ans">✓</b> no unknown English tokens; <span class="no"><strong>✗</strong></span> bigger than a word vocab for Harry Potter <b class="pq">Apr25 Q10</b>.
- A bigger vocab: <b class="ans">✓</b> fewer tokens per sentence, <b class="ans">✓</b> a bigger embedding matrix and more compute; <span class="no"><strong>✗</strong></span> longer context $T$ <b class="pq">Dec24 Q5</b>.
- Pipeline: tokenizer → IDs → model → prediction → tokenizer decodes <b class="pq">Dec24 Q11 → C</b>.
- BPE merges the most frequent pair; WordPiece merges the max $f(ab)/(f(a)f(b))$; Unigram starts big and prunes; SentencePiece treats spaces as symbols (▁), is language-agnostic, and runs BPE or Unigram (+Viterbi).
:::
