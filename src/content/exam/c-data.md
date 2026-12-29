---
order: 32
title: "C-DATA: pre-training data and design choices"
group: Concept types
chapter: 9
---
:::facts
- C4 removes: non-English (German/Spanish), code (no terminal punctuation, braces), “lorem ipsum”, JavaScript/boilerplate, duplicated 3-sentence spans. It keeps clean English factual sentences <b class="pq">Dec24 Q6, Apr25 Q11 → A–E</b>.
- Repeated examples are harmless: <b class="ans">FALSE</b> <b class="pq">Dec24 Q12</b>. Design choices: activation, data, PE and attention are all valid <b class="pq">Apr25 Q12</b>.
- Pipeline (lecture): Common Crawl WARC/WAT/WET → language ID → quality filters → dedup (exact + MinHash) → toxicity/PII. CCNet, C4, Pile-CC, RefinedWeb (web-only, strict), SETU/Sangraha (Indic).
:::
