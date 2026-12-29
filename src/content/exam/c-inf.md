---
order: 34
title: "C-INF: KV cache, MQA, GQA, PagedAttention"
group: Concept types
chapter: 11
---
:::facts
- KV cache trade-off: <b class="ans">less compute, more memory</b> <b class="pq">Sep26 S1 Q14</b>; <b class="ans">✓</b> avoids recomputing K/V; <b class="ans">✓</b> memory linear in length and batch; <span class="no"><strong>✗</strong></span> needed in training <b class="pq">Sep26 S2 Q13</b>. Unlimited growth → <b class="ans">GPU memory exhaustion</b> <b class="pq">Dec25(21) Q8</b>.
- MQA: many query heads share <b class="ans">one K/V head</b> <b class="pq">May26 Q15</b>; GQA with $G$ groups: <b class="ans">$G$ K/V heads</b> <b class="pq">May26 Q14</b>.
- PagedAttention fixes <b class="ans">KV-cache fragmentation from contiguous pre-allocation</b> <b class="pq">Sep26 S2 Q7</b>. With a cache, MQA/GQA/Paged are full attention at $O(T)$ per step <b class="pq">Apr24 AN Q17</b>.
:::
