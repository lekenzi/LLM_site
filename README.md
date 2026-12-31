# LLMs, animated

Large language models explained with interactive animations, full derivations, solved past papers and interview questions.

**Site:** https://lekenzi.github.io/LLM_site/

Unofficial study material based on the LLM course by Prof. Mitesh M. Khapra (AI4Bharat, IIT Madras).

```bash
npm install
npm run dev      # http://localhost:4321/LLM_site/
npm test         # maths against past-paper answers, and every animation at every step
VIZ=f3,f4 node --test tests/viz.test.ts   # only some chapters, to run parts side by side
npm run build
```

- `src/content/chapters` chapters, `src/content/interview` interview questions, `src/content/exam` exam pages
- `src/viz` animations: each is a function of its inputs and the current step
- `src/viz/f*.ts` moving films, built with `src/viz/motion.ts`; `ch*.ts` step-by-step animations. All films are listed on the Animations page
- `src/lib/tiny*.ts`, `lm*.ts` three tiny trained models and the code that runs them; `scripts/train-transformer.py` and `scripts/train-lm.py` train them again
- `src/lib/math.ts` the maths every animation uses
- `scripts/tex2md.py` builds the exam pages from the LaTeX notes; do not edit those pages by hand
- `scripts/check_links.py`, `check_coverage.py`, `check_code.py` check internal links, topics from the notes, and the code snippets
