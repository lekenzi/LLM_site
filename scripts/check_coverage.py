"""Topics from the headings of the weekly notes, and the chapter that must mention each one."""
import pathlib, re, sys
C = pathlib.Path(__file__).parent.parent / "src/content/chapters"
T = {
 "01": "dot product|cosine|softmax|saturat|embedding|RNN|h_5|parallel|glance|score|query|key|value|z_1|column|row|sqrt{d_k}|multi-head|convolution|W_O|feed-forward|encoder|3,145,728|cross-attention|alignment|Tamil",
 "02": "teacher forcing|exposure bias|causal mask|padding mask|cross-attention|37,000|4,204,032|<eos>|42 layers|batch norm|layer norm|PowerNorm|residual|Add & Norm|post-norm|pre-norm|63,082,496|tie|Word2Vec|shifted right",
 "03": "sentiment|91.8%|chain rule|thermometer|causal language|encoder–decoder|cross-attention|GELU|BookCorpus|1B Word|116{,}461{,}056|cosine|teacher forcing|delimiter|multiple choice|last position|entail|degenerate|12\\,n\\,d^2|KV cache",
 "04": "exhaustive|greedy|beam|length normal|surprise|loop|top-k|temperature|top-p|flat|peaked|nucleus|contrastive|repetition penalty|backtrack",
 "05": "Nothing Phone|independen|residual|denois|80%|15%|random word|cross-entropy|\\mathcal L_{MLM}|next sentence|[CLS]|[SEP]|segment|RoBERTa|ALBERT|110M|340M|109,482,240|feature extraction|fine-tuning|word2vec|extractive|start|empty string|named entit|30,522|WordPiece|dynamic|learning rate",
 "06": "<UNK>|typo|normalis|pre-tokenis|</w>|merge|112|byte|50,257|Juman|WordPiece|mutual information|##|longest|unigram|Viterbi|expectation|SentencePiece|Morfessor|Japanese|special token|dropout",
 "07": "BART|denoising autoencoder|GELU|deletion|infilling|rotation|zero-shot|TL;DR|WebText|karma|LAMBADA|perplexity|bits per character|underfit|text in, text out|C4|220M|span corruption|AdaFactor|prefix|deshuffl|quality|repeat|adapter|unfreez|multi-task|flatten|leaving the target task|averaged|2^{40}|SuperGLUE|standard deviation|Pre-training itself",
 "08": "encoder-only|RoBERTa|ELECTRA|Kaplan|6ND|Chinchilla|GLaM|Jurassic|OPT|RLHF|reward model|open|closed|SwiGLU|GeGLU|RMSNorm|DeepNorm|sandwich|mixture of experts|router|PaLM|AdamW|LION|RoPE|ALiBi|instruct",
 "09": "WebText|Kaplan|0.936|2.83|N^{0.8}|synapse|WARC|WAT|WET|fastText|IndicLID|toxic|Perspective|perplexity|phone numbers|suffix array|shingle|MinHash|SimHash|bands|CCNet|head, middle|C3|lorem ipsum|jusText|Trafilatura|11.67|OSCAR|Setu|60,000|1,000 times|Pythia|Gopher|The Pile|The Stack|RedPajama|DOLMA|mC4|ROOTS|Sangraha|SlimPajama|synthetic|Minerva|collapse|BookCorpus2|OpenWebText|copyright",
 "10": "strided|dilated|global|random|BigBird|Longformer|block|Reformer|hash|Linformer|Performer|kernel|less time|memory|low rank|orthogonal",
 "11": "tiling|SRAM|HBM|online softmax|kernel fusion|recomput|KV cache|MQA|GQA|Paged|wasted reservations|copy one|memory-bound|safe softmax",
 "12": "one-hot|constant|sinusoid|rotation|extrapolat|shift|Shaw|clip|Transformer-XL|T5|RoPE|complex|ALiBi|No position encoding|extrapolates|wavelength|Kerple|FIRE|angle",
}
miss = 0
for n, terms in T.items():
    s = next(C.glob(n + "-*.md")).read_text().lower()
    m = [t for t in terms.split("|") if t.lower() not in s]
    miss += len(m); print(n, "missing:", ", ".join(m) or "none")
sys.exit(bool(miss))
