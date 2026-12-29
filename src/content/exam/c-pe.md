---
order: 35
title: "C-PE: positional encoding and length generalisation (the biggest concept block)"
group: Concept types
chapter: 12
---
:::idea
Attention alone ignores order, so position must be added. APE: one vector per absolute position (learned, which fails beyond the trained length; or sinusoidal, a fixed formula). RPE: one bias/vector per relative offset (needs $2T-1$, clipped to $2k+1$). RoPE: rotate $q,k$ by position, so the score depends on the offset; no parameters. ALiBi: subtract slope×distance after $QK^T$; no parameters; best extrapolation. NoPE: nothing; works in causal decoders because the mask leaks order.
:::

:::facts
- Sinusoidal: <b class="ans">✓</b> unique per position; <b class="ans">✓</b> distance between positions 3 and 4 independent of length; <b class="ans">✓</b> constant norm; <span class="no"><strong>✗</strong></span> non-deterministic; <span class="no"><strong>✗</strong></span> dot product strictly increases with distance (it oscillates) <b class="pq">Apr25 Q8, Sep26 S1 Q2 → A</b>. One-hot: distinct positions are orthogonal and equidistant, so it cannot express relative distance.
- APE scheme that extrapolates $512\to1024$: <b class="ans">fixed sinusoidal</b> <b class="pq">Apr25 Q7</b>. Crashes beyond max length: <b class="ans">APE</b> <b class="pq">Dec25(18) Q12</b>. APE $100\to1000$: <b class="ans">900 new vectors</b> <b class="pq">Dec25(21) Q11</b>; RoPE: <b class="ans">none</b> <b class="pq">Dec25(18) Q9</b>; ALiBi $1K\to8K$: <b class="ans">0</b> <b class="pq">Dec25(21) Q16</b>.
- Best out-of-the-box $512\to4096$: <b class="ans">ALiBi</b> <b class="pq">Dec25(21) Q15</b>; “farther apart, less attention”: <b class="ans">ALiBi</b> <b class="pq">Dec25(21) Q14</b>; modifies scores after $QK^T$: <b class="ans">ALiBi</b> <b class="pq">Dec25(18) Q15</b>; ALiBi stays well-shaped $128\to512$ because the bias is linear in distance <b class="pq">May26 Q4</b>.
- RoPE is applied to <b class="ans">Q and K independently, after projection, before the dot product</b> <b class="pq">Sep26 S2 Q9</b>. Extrapolation with minimum weights: <b class="ans">RoPE and ALiBi are fixed transforms; APE/RPE learn weights</b> (ALiBi slopes are <em>not</em> learned) <b class="pq">Sep26 S2 Q20</b>.
- Matching (APE B, RPE D, RoPE C, ALiBi A, NoPE E) <b class="pq">Dec25(18) Q7</b>. Clipping: maps large distances to $\pm k$, needed for long sequences, <span class="no"><strong>✗</strong></span> increases precision <b class="pq">Aug25 Q7</b>.
- Explicit PE despite the causal mask: <b class="ans">a stronger inductive bias for distance/structure</b> <b class="pq">May26 Q13</b>. Length generalisation: <b class="ans">✓</b> performance beyond training lengths; <b class="ans">✓</b> depends on architecture/PE/training/task; <b class="ans">✓</b> varied training lengths help; <span class="no"><strong>✗</strong></span> “about efficiency” <b class="pq">Sep26 S1 Q16</b>.
- GPT-2 with positions shifted by $k$: <b class="ans">$k=0$ performs better than $k=400$</b> (learned APE is not shift-invariant) <b class="pq">Dec24 Q14</b>.
:::

:::trap
ALiBi slopes are fixed, not learned. “Strictly increases” about sinusoids is false. RoPE never touches V.
:::
