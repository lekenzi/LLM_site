---
order: 2
title: "Disputed answer keys"
group: Start here
---
These published keys do not survive recomputation. Learn the corrected answers.

**Apr25 Q15.** Strided attention, $c=5$, $T=32$: key <strong>164</strong> is wrong. With the lecture definition ($|i-j|\le\lfloor c/2\rfloor$), entries $=Tc-2(1+2)=160-6=$ <b class="ans">154</b>. The same method gives Dec24 Q23's key 74 for $T=16$, so the paper contradicts itself.

**Apr24 AN Q7.** Greedy decoding: key “something somewhere incredible is waiting \[end\]” is wrong. Row 5 is $[0.14,0.03,0.13,0.08,0.01,0.03,0.06,\mathbf{0.23},0.08,0.22]$, so greedy picks “be” (0.23) over \[end\] (0.22). Correct: <b class="ans">something somewhere incredible is waiting be</b>. The FN twin paper's key (same row) ends in “be”.

**Sep26 S1 Q20.** RoPE score: key $-22\ldots-19$ is wrong. With its own Q17 ($W_Qx_1=[5,3,-1,-1]$), Q18 ($W_Kx_3=[4,6,-2,-2]$) and Q19 ($\theta_1=1,\theta_2=0.01$, offset 2): $q^\top R_2k=$ <b class="ans">$-28.18$</b>. No natural convention gives $-20$.

**May26 Q18.** Key A,B,D is wrong. B (“multi-task improves all tasks uniformly”) is false in the T5 study. Correct: <b class="ans">A, C, D</b>.

**Dec25(21) Q22.** Key A,B,C is disputed. C (“removing PE makes GPT permutation-invariant”) is false for causal models: the mask itself leaks order (NoPE works; May26 Q13). Defensible answer: <b class="ans">A, B</b>. In the exam, if it reappears word for word, the examiners probably still expect A,B,C.

**Apr25 Q16.** Convention, not an error: “minimum P so that <em>hilly</em> can be selected” is keyed as the cumulative sum <em>through</em> hilly (0.83). Every other top-$p$ question uses “stop at the first cumsum $\ge p$”. Enter the cumsum through the word.

**Apr24 Q10/11 (FN Q11).** Parameter count key 2566 (thousands) cannot be checked: the vocabulary size is missing from the saved paper. With standard counting it implies $V\approx781$–$784$.
