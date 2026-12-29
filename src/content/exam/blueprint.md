---
order: 4
title: "Blueprint: every question of every paper"
group: Start here
---
Cells are question numbers. Papers: A24F/A24A = 28 Apr 2024 FN/AN (QDB1=QDB2, QDB3=QDB4, identical pairs); D24 = 22 Dec 2024 improvement; A25 = 13 Apr 2025 (QDB1=QDB2); G25 = 31 Aug 2025 (degree, diploma and improvement sets are identical); D25a/D25b = 18 and 21 Dec 2025; M26 = 10 May 2026; S26a/S26b = 13 Sep 2026 sessions 1 and 2. No file contained two different sets. “Recent” = the last five papers (D25a to S26b, 250 marks). Weeks follow the official course page.

| Type | Wk | A24F | A24A | D24 | A25 | G25 | D25a | D25b | M26 | S26a | S26b | All | Recent |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| <strong>T01</strong> Parameter counting | W1–2 | 11, 12 | 10, 11 | – | – | – | 2, 19 | – | – | – | 1, 2 | 22 | 8 |
| <strong>T02</strong> Tensor shapes and counts | W1–2 | 15, 16 | 14, 15 | – | – | – | – | 17 | – | – | 3 | 20 | 6 |
| <strong>T03</strong> KV-cache memory | W6 | – | – | – | – | – | 21 | 20 | – | 15 | 4 | 11 | 11 |
| <strong>T04</strong> LayerNorm by hand | W1 | – | – | – | – | – | – | – | – | 5 | – | 3 | 3 |
| <strong>T05</strong> Unigram / Viterbi segmentation | W4 | – | – | – | – | 2 | – | – | – | 6 | – | 6 | 3 |
| <strong>T06</strong> WordPiece vocabulary building | W4 | – | – | 16, 17, 18, 19, 20 | 18, 19, 20, 21, 22 | – | 3 | 4 | – | – | – | 32 | 4 |
| <strong>T07</strong> BPE tokenisation | W4 | 9, 10 | 6 | – | – | – | – | – | – | – | – | 9 | 0 |
| <strong>T08</strong> Sampling: top-p, top-k, temperature | W3 | – | – | – | 16, 17 | 8 | 1 | 2, 3 | 7, 10 | 8, 9 | – | 21 | 15 |
| <strong>T09</strong> Greedy decoding from a table | W3 | 6 | 7 | – | – | – | – | – | – | – | – | 8 | 0 |
| <strong>T10</strong> Attention by hand | W1 | 13, 14, 17 | 12, 13, 16 | 3 | – | 9, 10 | – | – | – | – | – | 32 | 0 |
| <strong>T11</strong> Masks, links and context budget | W1/W5 | 7 | 8 | – | – | 3 | 20 | 18 | – | – | 16 | 15 | 7 |
| <strong>T12</strong> Sparse, local and block attention | W6 | 5 | 4 | 13, 23 | 15 | – | 6, 16, 17 | 7, 9, 19, 21, 24 | 9, 11 | 13 | 8 | 41 | 27 |
| <strong>T13</strong> Block-permutation masks | W6 | – | – | 21, 22 | 23, 24 | 11, 12, 13 | – | – | – | – | – | 13 | 0 |
| <strong>T14</strong> Relative positional encoding numerics | W6 | – | – | 15 | 6 | 14, 15, 16, 17 | 10, 11 | 12, 13 | 16 | 7 | 19 | 32 | 19 |
| <strong>T15</strong> RoPE numerics | W6 | – | – | – | – | – | 8 | 10 | – | 17, 18, 19, 20 | – | 11 | 11 |
| <strong>T16</strong> ALiBi numerics | W6 | – | – | – | – | 18 | 13 | – | 17 | – | 10 | 11 | 8 |
| <strong>T17</strong> Tokens seen and scaling formula | W6/W11 | – | – | – | 3 | – | – | – | 8 | – | – | 4 | 2 |
| <strong>C-ARCH</strong> Transformer architecture, masks, normalization, teacher forcing | W1 | – | – | 4 | 9 | – | 22, 23, 24, 25 | 1 | 1 | 1 | – | 13 | 9 |
| <strong>C-GPT</strong> GPT, LM objective, fine-tune vs prompting, decoding | W3 | 8 | 3, 9 | 7, 8, 10 | 13 | – | 14 | 22, 23 | 6 | 3, 10 | 14 | 38 | 19 |
| <strong>C-BERT</strong> BERT: MLM/NSP, inputs, downstream heads | W4 | 3 | – | – | – | 5 | 4, 5 | 5 | 5 | 4 | 5, 11, 15 | 23 | 18 |
| <strong>C-TOK</strong> Tokenizer concepts | W4 | – | – | 5, 11 | 10 | – | – | – | – | – | – | 6 | 0 |
| <strong>C-T5</strong> Encoder-decoder, BART, T5 objectives & fine-tuning | W5 | – | 5 | 9 | 14 | – | – | 6 | 2, 12, 18 | 11, 12 | 12, 17 | 29 | 20 |
| <strong>C-DATA</strong> Pre-training data: C4 filters, dedup, design choices | W6 | – | – | 6, 12 | 11, 12 | – | – | – | – | – | – | 8 | 0 |
| <strong>C-EFF</strong> Efficient attention & FlashAttention | W6 | – | – | – | – | 4, 6 | 18 | – | 3, 19, 20 | – | 18 | 16 | 11 |
| <strong>C-INF</strong> KV cache, MQA, GQA, PagedAttention | W6 | – | 17 | – | 5 | – | – | 8 | 14, 15 | 14 | 7, 13 | 19 | 15 |
| <strong>C-PE</strong> Positional encoding & length generalisation | W6 | 4 | – | 14 | 7, 8 | 7 | 7, 9, 12, 15 | 11, 14, 15, 16 | 4, 13 | 2, 16 | 9, 20 | 43 | 32 |
| <strong>C-SCALE</strong> Scaling laws / data repetition | W11 | – | – | – | 4 | – | – | – | – | – | 6 | 4 | 2 |
| <strong>SA (numeric entry) marks</strong> |  | 32 | 29 | 17 | 12 | 18 | 8 | 12 | 12 | 22 | 10 |  |  |
| <strong>MCQ marks</strong> |  | 8 | 6 | 19 | 18 | 13 | 32 | 30 | 26 | 25 | 27 |  |  |
| <strong>MSQ marks</strong> |  | 10 | 15 | 14 | 20 | 9 | 10 | 8 | 12 | 3 | 13 |  |  |
| <strong>Computational (T-types)</strong> |  | 43 | 40 | 27 | 28 | 29 | 28 | 31 | 18 | 27 | 20 |  |  |
| <strong>Concept (C-types)</strong> |  | 7 | 10 | 23 | 22 | 11 | 22 | 19 | 32 | 23 | 30 |  |  |
