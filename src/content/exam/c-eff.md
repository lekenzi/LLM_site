---
order: 33
title: "C-EFF: efficient attention and FlashAttention"
group: Concept types
chapter: 10
---
:::facts
- A single local layer has a <b class="ans">limited receptive field</b> <b class="pq">May26 Q3</b>. Stacking layers grows it; global tokens (BigBird) help; local is linear-ish; <span class="no"><strong>✗</strong></span> “always outperforms full attention” <b class="pq">May26 Q19</b>.
- <b class="ans">✓</b> strided is $O(cTd)$; <b class="ans">✓</b> global+random+local handles long sequences; <span class="no"><strong>✗</strong></span> dilated costs much more; <span class="no"><strong>✗</strong></span> random permutations matter more than identity <b class="pq">Dec25(18) Q18</b>.
- Long-sequence fixes: <b class="ans">sparse patterns, low-rank</b>; <span class="no"><strong>✗</strong></span> wider FFN, <span class="no"><strong>✗</strong></span> replace softmax <b class="pq">Aug25 Q6</b>. Mask pictures: strided, local+global, random, sparse block <b class="pq">Aug25 Q4 → B</b>.
- FlashAttention is IO-aware: it minimises HBM ↔ SRAM traffic <b class="pq">Sep26 S2 Q18</b>. Techniques: <b class="ans">tiling, recomputation, kernel fusion</b>; <span class="no"><strong>✗</strong></span> low-rank approximation <b class="pq">May26 Q20</b>. It is exact.
:::
