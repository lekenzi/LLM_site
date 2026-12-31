---
n: 9
title: Pre-training data
blurb: From 100 petabytes of messy web to a clean training stream. Why data must grow with the model, and how to filter, deduplicate and mix it.
part: Scaling and data
weeks: Week 8.2
pdf: ["Week 10/Week8.2_Data_for_Pretraining_Notes.pdf"]
---
## Why more data?

| Model | Data | Size | Parameters |
|---|---|---|---|
| GPT | BookCorpus | 0.8B words | 117M |
| BERT | + Wikipedia | 3.3B words | 110M, 340M |
| GPT-2 | WebText | about 19B tokens | 1.5B |
| T5 | C4 | 156B tokens (this lecture's table says 175B) | up to 11B |

:::idea
If the model is an engine, data is the fuel. A bigger engine needs more of it. The web is crude oil and has to be refined. Different fuels give different abilities, so you blend them.
:::

**Units.** Words, tokens and bytes are not the same. In English one word is about 1.3 tokens, and one token is 4 to 5 bytes. The same data set gets different token counts from different tokenizers.

**Evidence 1: repeating data.** In [T5's experiment](/ch/07-bart-t5/#data) the total was fixed and the unique data shrunk. 64 repeats were nearly harmless, 1,024 hurt badly. The model memorises rather than generalises.

**Evidence 2: a scaling law with both parts.** Kaplan et al. (2020), with $N$ non-embedding parameters and $D$ tokens:

$$L(N,D)=\left[\left(\frac{N_c}{N}\right)^{0.8}+\frac{D_c}{D}\right]^{0.095},\qquad N_c=8.8\times10^{13},\ D_c=5.4\times10^{13}$$

::viz{name=9-scaling}

:::derive[the two limits]
**Unlimited data:** the second term vanishes and $L=(N_c/N)^{0.076}$. This is the **floor** for a model of that size, because $0.8\cdot0.095=0.076$.

**Unlimited model:** $L=(D_c/D)^{0.095}$. Doubling the data multiplies the loss by $2^{-0.095}=0.936$, or 6.4% less.
:::

:::example[100M parameters, 10M tokens]
First term: $(8.8\times10^5)^{0.8}\approx56{,}962$. Second: $5.4\times10^6$. Sum to the power 0.095: **4.37**. The data term is 95 times larger, so the model is starved of data. It can memorise the training set (training loss near 0) and still fail on new text. Its floor is 2.83, reached around $10^{10}$ tokens.
:::

More data always lowers the loss, but by less and less. To keep the overfitting gap constant, data must grow as $D\propto N^{0.8}$: ten times the parameters need 6.3 times the data.

**A popular comparison.** Parameter counts are often plotted next to the number of synapses in brains, from fruit fly to human. It is a loose picture, not neuroscience, and sparse models such as Switch (1.6T) use only a small part of their parameters per token.

**Three axes**: scale, quality, diversity. They pull against each other. Strict filtering costs scale. Filtering towards one "good" reference costs diversity.

## Where it comes from

The web holds over 100 PB. About 100 TB is fetched, 1 to 11 TB survives cleaning, and that yields 1 to 3 trillion training tokens.

**Common Crawl** publishes 3 to 5 billion pages every month, free, in three formats:

| Format | Content | One snapshot, compressed |
|---|---|---|
| WARC | full HTML with headers | 86.8 TiB |
| WAT | metadata as JSON | 21.1 TiB |
| WET | extracted plain text | 8.7 TiB |

WET is cheap to use, but menus and footers are still in it (CCNet, C4). WARC lets you choose a better extractor (Pile-CC, RefinedWeb).

## Five jobs of a cleaning pipeline

1. **Identify the language.** fastText averages vectors of character groups and applies a linear classifier over 176 languages. Fragments such as "sch" or "-tion" give a language away. IndicLID also handles Indian languages written in Latin letters.
2. **Remove duplicates.** See below.
3. **Remove toxic content.** A word list is cheap and blunt: it also removes medical pages and pages by minority groups. Classifiers are finer but carry their own bias. Google's Perspective API is a well-known one.
4. **Judge quality.** Rules, or a small language model trained on Wikipedia: low perplexity means the text looks like the reference.
5. **Remove personal data.** Patterns for emails, phone numbers and IP addresses. They miss names and postal addresses.

:::trap[quality is not one number]
A quality classifier answers "does this look like my reference?" Dialects, informal text and mixed languages do not, so they get thrown out. Gopher's authors avoided such filters for this reason.
:::

### Rules in action: C4

::viz{name=9-clean}

Keep lines ending in punctuation. Drop short lines and pages with few sentences, pages with bad words, `lorem ipsum` or a `{`, and lines about JavaScript or cookies. Remove any three-sentence span seen before. This cut 6 TB to 750 GB. (The 6 TB version with only language filtering and deduplication is called C3.) Keeping only certain domains gave two smaller sets, RealNews-like (35 GB) and WebText-like (17 GB).

:::note[the notes disagree with each other]
Week 7 says at least 3 sentences per page and 5 words per line. Week 8.2 says 5 sentences and 3 words. The released C4 code uses **3 sentences and 5 words**. In an exam, follow the question.
:::

::viz{name=f9-pipeline}

## Removing duplicates

A single 61-word sentence appeared 60,000 times in C4.

**Why it matters.** A sequence that occurs 10 times is generated about 1,000 times more often than one that occurs once. If copies land in both training and test sets, scores look too good (3.4% of RealNews' validation set had copies in training). And personal data becomes extractable. Larger models memorise sooner.

### Exact copies

**Hashing**: normalise a line, paragraph or page, hash it, keep the first of each hash. With 64-bit hashes and $10^{10}$ items, expect about $n^2/2^{65}\approx2.7$ false matches.

**Suffix arrays** find repeated passages inside otherwise different documents: sort all suffixes of the corpus, and repeats end up next to each other. A shared prefix of 50 or more tokens marks a copy.

### Near copies: shingles, MinHash, LSH

Cut each document into overlapping $k$-word pieces (**shingles**) and compare the sets: $J=\dfrac{|A\cap B|}{|A\cup B|}$.

::viz{name=9-dedup}

Comparing all pairs of billions of documents is impossible, so two tricks are combined.

:::derive[MinHash]
Hash every shingle and keep only the smallest value. Among all shingles in $A\cup B$, each is equally likely to be the smallest. The two minima agree exactly when that shingle lies in both sets:

$$P[\min h(A)=\min h(B)]=\frac{|A\cap B|}{|A\cup B|}=J$$

With $k$ hash functions the share of agreements estimates $J$ with error $\sqrt{J(1-J)/k}$: 0.04 for $k=100$, $J=0.8$.
:::

**Locality-sensitive hashing** avoids comparing all pairs. Split the $k$ values into $b$ bands of $r$. Two documents are compared only if one whole band matches:

$$P(\text{compared})=1-(1-s^r)^b,\qquad\text{steepest near }s\approx(1/b)^{1/r}$$

::viz{name=9-lsh}

More rows per band: stricter. More bands: more chances.

::viz{name=f9-minhash}

**SimHash** gives each document one short fingerprint. Similar documents differ in only a few bits. $P(\text{bit agrees})=1-\theta/\pi$ for an angle $\theta$ between their feature vectors.

## Real pipelines

| Pipeline | Starts from | Steps | Covers |
|---|---|---|---|
| fastText | WET | language, line hashing | 2 of 5 |
| CCNet | WET | paragraph hashing, language, Wikipedia-model perplexity | 3 of 5 |
| C4 | WET | language, rules, exact duplicates | rules and word list |
| Pile-CC | WARC | jusText, language, quality classifier, MinHash | |
| RefinedWeb | WARC | Trafilatura, language, rules, MinHash, then exact spans | most |
| Setu (Sangraha) | web, PDFs, videos | OCR, speech recognition, cleaning, MinHash | 22 Indian languages |

**OSCAR** is another web set, built line by line; removing exact copies of lines cut it by about 55%.

CCNet sorts documents into head, middle and tail by perplexity; many users keep head and middle. (The slide draws this as three parts of one page. In the paper they are three groups of **documents**.) It removes duplicates first, so that repeated menus do not confuse the language detector.

::viz{name=9-funnel}

**RefinedWeb** (used for Falcon) wanted to show that web data alone is enough if cleaned hard. Of one snapshot, **11.67%** survives.

:::note[no pipeline is watertight]
Repeating just 0.1% of the data 100 times made an 800M model as weak as a 400M one. On the other hand, the Pythia models gained little from a deduplicated Pile. The evidence is mixed on benchmarks and clear on memorisation.
:::

## Data sets

| Name | Tokens | What is in it |
|---|---|---|
| C4 | 156B | English web |
| The Pile | 170B | 22 sources, chosen for diversity |
| The Stack | > 1T | code with permissive licences |
| RefinedWeb | 5T (600B public) | English web, strictly filtered |
| RedPajama v1 / v2 | 1.2T / 30T | copy of LLaMA's mix / 5 languages with quality signals |
| DOLMA | 3T | web, code, papers, books |
| mC4 | 418B | 101 languages |
| ROOTS | 341B | 46 languages and 13 programming languages |
| Sangraha | 251B | 22 Indian languages |

Deduplicating RedPajama v1 left 670B of 1,210B tokens (SlimPajama).

**Availability.** BookCorpus was withdrawn over copyright, and OpenAI never released WebText. Others rebuilt them from the published recipes: BookCorpus2 and OpenWebText. C4, RefinedWeb and mC4 are web only; The Pile, DOLMA and ROOTS are curated mixtures.

**Size in bytes misleads.** A Tamil or Hindi letter takes 3 bytes in UTF-8, an English one 1. Count tokens instead. Coverage is uneven too: one CCNet snapshot held about 550B tokens of English and 1.5B of Hebrew.

## Mixing

Each step draws its tokens from the sources with fixed probabilities $p_i$. Over a run of $T$ tokens, source $i$ is seen

$$E_i=\frac{p_iT}{D_i}\ \text{times}$$

::viz{name=9-mix}

Small, good sources are drawn more than their size suggests, so they repeat. Large noisy ones are not even used up. LLaMA read Wikipedia 2.45 times and GitHub 0.64 times.

| | Web | Books | Wikipedia | Code | Other |
|---|---|---|---|---|---|
| GPT-3 | 60% + WebText2 22% | 16% | 3% | – | – |
| LLaMA | 82% | 4.5% | 4.5% | 4.5% | ArXiv 2.5%, StackExchange 2% |
| PaLM | 27% | 13% | 4% | 5% | conversations 50%, news 1% |

The mix shapes the model. LaMDA and PaLM (half conversations) chat well, AlphaCode is all code, Minerva and Galactica are mostly scientific papers.

:::beyond[open questions from the lecture]
**Are we running out?** Good human text is limited, hence more passes, more languages, audio, scans and synthetic data.

**Synthetic data?** It works when targeted, filtered and mixed with real text (phi-1 used generated textbooks). Training again and again on a model's own output narrows the distribution, known as model collapse.

**Small but excellent?** Good for small models and narrow skills. Quality shifts the curve; quantity moves along it.
:::

:::formula
$L=[(N_c/N)^{0.8}+D_c/D]^{0.095}$ · $D\propto N^{0.8}$ · $J=|A\cap B|/|A\cup B|$ · MinHash error $\sqrt{J(1-J)/k}$ · LSH $1-(1-s^r)^b$ · collisions $n^2/2^{b+1}$ · epochs $p_iT/D_i$
:::

:::trap
- $N$ in Kaplan's law excludes embeddings.
- RefinedWeb's 50%, 24% and 12% are points of the **original** data, not of each step's input.
- MinHash estimates Jaccard similarity; SimHash estimates the angle.
- LSH only proposes candidates. They still have to be checked.
:::
