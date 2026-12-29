## Compare tables

### BERT, GPT and T5

| | BERT | GPT | T5 |
|---|---|---|---|
| Part of the Transformer | encoder | decoder | both |
| Attention | every token sees every token | past only | encoder full, decoder causal, plus cross-attention |
| Objective | fill in masked words (+ NSP) | next token | rebuild corrupted spans |
| Good at | understanding, embeddings, tagging | generation, prompting | sequence to sequence |
| Tokenizer | WordPiece | BPE | SentencePiece (Unigram) |
| Position | learned, 512 | learned | relative bias |

### BatchNorm, LayerNorm and RMSNorm

| | BatchNorm | LayerNorm | RMSNorm |
|---|---|---|---|
| Averages over | the batch, per feature | features, per token | features, per token |
| Subtracts the mean | yes | yes | no |
| Learned | scale and shift | scale and shift | scale |
| Works with batch size 1 | no | yes | yes |
| Different at test time | yes, running averages | no | no |

### Position encodings

| | Learned APE | T5 bias | RoPE | ALiBi |
|---|---|---|---|---|
| Where | input | score | Q and K | score |
| Learned | yes | yes | no | no |
| Past the trained length | impossible | moderate | degrades, can be rescaled | good perplexity |
| Used by | BERT, GPT-2/3 | T5 | LLaMA, PaLM, Mistral | BLOOM, MPT |

### Attention heads and the cache

| | Full (MHA) | Grouped (GQA) | Multi-query (MQA) |
|---|---|---|---|
| Key–value heads | $n_h$ | $g$ | 1 |
| Cache size | 1 | $g/n_h$ | $1/n_h$ |
| Quality | best | close to best | noticeably lower |

### Ways to adapt a model

| | Full fine-tuning | LoRA | Adapters | Prompt tuning | RAG |
|---|---|---|---|---|---|
| Trains | everything | low-rank updates | small new layers | soft tokens | nothing |
| Extra latency | none | none after merging | some | a few tokens | retrieval + longer prompt |
| Best for | large shifts, much data | most tasks | many tasks at once | very large models | facts that change |

### RLHF and DPO

| | RLHF with PPO | DPO |
|---|---|---|
| Reward model | trained separately | implicit |
| Models in memory | policy, reference, reward, value | policy, reference |
| Data | generated during training | a fixed set of preference pairs |
| Main risk | reward hacking, instability | limited by the fixed data |
