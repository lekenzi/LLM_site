---
order: 3
title: "Conventions the keys reveal"
group: Start here
---
- <strong>MB $=2^{20}$ bytes.</strong> Sep26 S1 states it; Sep26 S2's 192 MB only works with $2^{20}$ ($201{,}326{,}592/2^{20}=192$; with $10^6$ you get 201.3).
- <strong>Billion $=10^9$</strong> (tokens: $10^6\times2048\times512=1048.6$B, key 1046–1050). Lecture data sizes use TiB $=2^{40}$.
- <strong>Top-$p$</strong>: include the token that crosses $p$ (“first cumsum $\ge p$”); Sep26, May26, Aug25, Dec25 keys all agree.
- <strong>Scaling by $\sqrt{d_k}$</strong>: only when stated. Aug25 uses it (its given $A$ matches $\sqrt2$); Apr24 writes $A=\text{softmax}(QK^T)$ (no scaling).
- <strong>“Representation of a word”</strong> (Apr24): keys equal the sum of $z_i=\sum_ja_{ij}v_j$, with $W_O$ <em>not</em> applied. Aug25 explicitly says “after applying $W_O$” and its key includes it.
- <strong>WordPiece in this course</strong>: no <code>##</code> prefixes; append <code>&lt;/w&gt;</code>; score $f(ab)/(f(a)f(b))$; ties go to the pair whose token appears first in the original vocabulary.
- <strong>Strided window $c$</strong>: $\lfloor c/2\rfloor$ on each side plus itself, with edges clipped (exact counts). The “multiplications” template (May26) ignores edges: $Tcd$.
- NAT instructions: “take at least two digits” and “enter $-1$ if information is insufficient”. Ranges in keys are wide, so carry 3 decimals.
