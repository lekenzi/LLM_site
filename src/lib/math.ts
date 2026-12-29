/** Every number an animation shows comes from here, and tests/ checks these against the solved past papers. */
export type Mat = number[][];
export const sum = (a: number[]) => a.reduce((x, y) => x + y, 0);
export const dot = (a: number[], b: number[]) => sum(a.map((x, i) => x * b[i]));
export const norm = (a: number[]) => Math.sqrt(dot(a, a));
export const matmul = (A: Mat, B: Mat): Mat => A.map((r) => B[0].map((_, j) => sum(r.map((x, k) => x * B[k][j]))));
export const transpose = (A: Mat): Mat => A[0].map((_, j) => A.map((r) => r[j]));
export const softmax = (z: number[], T = 1) => { const m = Math.max(...z); const e = z.map((x) => (x === -Infinity ? 0 : Math.exp((x - m) / T))); const s = sum(e); return e.map((x) => x / s); };
export const argmax = (a: number[]) => a.indexOf(Math.max(...a));
export const range = (n: number) => Array.from({ length: n }, (_, i) => i);
export function rng(seed: number) { let a = seed >>> 0; return () => { a = (a + 0x6d2b79f5) >>> 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
export const gauss = (r: () => number) => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());

export function attention(X: Mat, WQ: Mat, WK: Mat, WV: Mat, scale = 1, causal = false) {
  const Q = matmul(X, WQ), K = matmul(X, WK), V = matmul(X, WV);
  const S = matmul(Q, transpose(K)).map((r, i) => r.map((x, j) => (causal && j > i ? -Infinity : x / scale)));
  const A = S.map((r) => softmax(r));
  return { Q, K, V, S, A, Z: matmul(A, V) };
}
export const layerNorm = (x: number[], g = 1, b = 0) => { const m = sum(x) / x.length; const s = Math.sqrt(sum(x.map((v) => (v - m) ** 2)) / x.length); return x.map((v) => (s ? (g * (v - m)) / s : 0) + b); };
export const batchNorm = (X: Mat, g = 1, b = 0): Mat => transpose(transpose(X).map((c) => layerNorm(c, g, b)));

/* parameters, memory */
export const mhaParams = (d: number, bias = false) => 4 * d * d + (bias ? 4 * d : 0);
export const ffnParams = (d: number, f: number, bias = false) => 2 * d * f + (bias ? d + f : 0);
export const kvBytes = (o: { L: number; kv: number; dh: number; bytes: number; n?: number; B?: number }) => 2 * o.L * o.kv * o.dh * o.bytes * (o.n ?? 1) * (o.B ?? 1);
export const zero = (stage: 0 | 1 | 2 | 3, psi: number, N: number) => [16 * psi, 4 * psi + (12 * psi) / N, 2 * psi + (14 * psi) / N, (16 * psi) / N][stage];
export const loraParams = (r: number, din: number, dout: number, matrices: number) => r * (din + dout) * matrices;
export const pipelineBubble = (p: number, m: number) => (p - 1) / (m + p - 1);
export const perplexity = (p: number[]) => Math.exp(-sum(p.map(Math.log)) / p.length);
export const lrSchedule = (t: number, warm: number, total: number, max: number) => (t < warm ? (max * t) / warm : 0.5 * max * (1 + Math.cos((Math.PI * (t - warm)) / (total - warm))));
export const clipGrad = (g: number[], c: number) => { const s = Math.min(1, c / norm(g)); return g.map((x) => x * s); };
export const chinchillaLoss = (N: number, D: number) => 1.69 + 406.4 / N ** 0.34 + 410.7 / D ** 0.28;

/* sampling and decoding */
export function topP(p: number[], P: number) { const o = p.map((v, i) => [v, i] as const).sort((a, b) => b[0] - a[0]); const keep: number[] = []; let c = 0; for (const [v, i] of o) { keep.push(i); c += v; if (c >= P - 1e-12) break; } return { keep, mass: c }; }
export const topK = (p: number[], k: number) => p.map((v, i) => [v, i] as const).sort((a, b) => b[0] - a[0]).slice(0, k).map((x) => x[1]);

/* masks */
export const causalLinks = (T: number, prefix = 0) => (T * (T + 1)) / 2 + (prefix * (prefix - 1)) / 2;
export type Pattern = 'full' | 'causal' | 'strided' | 'dilated' | 'global' | 'random' | 'bigbird' | 'block';
export function mask(p: Pattern, T: number, o: { c?: number; dil?: number; g?: number; r?: number; n?: number; perm?: number[]; seed?: number } = {}): boolean[][] {
  const { c = 3, dil = 2, g = 1, r = 1, n = 2, seed = 7 } = o, h = Math.floor(c / 2), R = rng(seed);
  const rnd = range(T).map(() => new Set(range(r).map(() => Math.floor(R() * T))));
  const perm = o.perm ?? range(n);
  return range(T).map((i) => range(T).map((j) => {
    const d = Math.abs(i - j), local = d <= h, glob = i < g || j < g;
    switch (p) {
      case 'full': return true;
      case 'causal': return j <= i;
      case 'strided': return local;
      case 'dilated': return d % dil === 0 && d / dil <= h;
      case 'global': return local || glob;
      case 'random': return i === j || rnd[i].has(j);
      case 'bigbird': return local || glob || rnd[i].has(j);
      case 'block': return perm[Math.floor((i * n) / T)] === Math.floor((j * n) / T);
    }
  }));
}
export const nnz = (M: boolean[][]) => sum(M.map((r) => r.filter(Boolean).length));

/* positions */
export const sinPE = (p: number, d: number) => range(d).map((i) => { const w = p / 10000 ** ((2 * Math.floor(i / 2)) / d); return i % 2 ? Math.cos(w) : Math.sin(w); });
export const ropeThetas = (d: number, base = 10000) => range(d / 2).map((i) => base ** ((-2 * i) / d));
export const rot = ([x, y]: number[], a: number) => [x * Math.cos(a) - y * Math.sin(a), x * Math.sin(a) + y * Math.cos(a)];
export const rope = (v: number[], pos: number, base = 10000) => ropeThetas(v.length, base).flatMap((t, i) => rot([v[2 * i], v[2 * i + 1]], pos * t));
export const alibiSlope = (k: number, h: number) => 2 ** ((-8 * k) / h);
export const clip = (d: number, k: number) => Math.max(-k, Math.min(k, d));

/* tokenizers */
export const EOW = '</w>';
export type Corpus = Record<string, number>;
export type Split = { word: string; f: number; t: string[] };
export const initSplits = (c: Corpus, eow = true): Split[] => Object.entries(c).map(([word, f]) => ({ word, f, t: [...word, ...(eow ? [EOW] : [])] }));
export function countTokens(s: Split[]) { const m = new Map<string, number>(); for (const w of s) for (const t of w.t) m.set(t, (m.get(t) ?? 0) + w.f); return m; }
export function countPairs(s: Split[]) { const m = new Map<string, number>(); for (const w of s) for (let i = 0; i + 1 < w.t.length; i++) { const k = w.t[i] + '\u0000' + w.t[i + 1]; m.set(k, (m.get(k) ?? 0) + w.f); } return m; }
export const applyMerge = (t: string[], a: string, b: string) => { const o: string[] = []; for (let i = 0; i < t.length; i++) if (t[i] === a && t[i + 1] === b) { o.push(a + b); i++; } else o.push(t[i]); return o; };
export function rankPairs(s: Split[], how: 'bpe' | 'wordpiece') {
  const tok = countTokens(s), order = [...tok.keys()];
  return [...countPairs(s)].map(([k, f]) => { const [a, b] = k.split('\u0000'); return { a, b, f, score: how === 'bpe' ? f : f / (tok.get(a)! * tok.get(b)!) }; })
    .sort((x, y) => (Math.abs(y.score - x.score) > 1e-12 ? y.score - x.score : order.indexOf(x.a) - order.indexOf(y.a) || order.indexOf(x.b) - order.indexOf(y.b)));
}
export function trainMerges(c: Corpus, n: number, how: 'bpe' | 'wordpiece') { let s = initSplits(c); const merges: { a: string; b: string; f: number; score: number }[] = [], states = [s]; for (let i = 0; i < n; i++) { const p = rankPairs(s, how)[0]; if (!p) break; merges.push(p); s = s.map((w) => ({ ...w, t: applyMerge(w.t, p.a, p.b) })); states.push(s); } return { merges, states }; }
export function viterbi(word: string, lp: Record<string, number>) {
  const n = word.length, best = [0, ...Array(n).fill(-Infinity)], back = Array(n + 1).fill(-1), cand: { i: number; j: number; piece: string; score: number }[] = [];
  for (let i = 1; i <= n; i++) for (let j = 0; j < i; j++) { const piece = word.slice(j, i); if (!(piece in lp) || best[j] === -Infinity) continue; const score = best[j] + lp[piece]; cand.push({ i, j, piece, score }); if (score > best[i] + 1e-12) { best[i] = score; back[i] = j; } }
  const path: string[] = []; for (let i = n; i > 0 && back[i] >= 0; i = back[i]) path.unshift(word.slice(back[i], i));
  return { best, back, cand, path };
}

/* near-duplicate detection */
export const shingles = (s: string, k = 3) => { const w = s.toLowerCase().replace(/[^\p{L}\p{N} ]/gu, '').split(/\s+/).filter(Boolean); return new Set(w.length < k ? [w.join(' ')] : range(w.length - k + 1).map((i) => w.slice(i, i + k).join(' '))); };
export const jaccard = (a: Set<string>, b: Set<string>) => { const i = [...a].filter((x) => b.has(x)).length; return i / (a.size + b.size - i || 1); };
export const hash = (s: string, seed = 0) => { let h = (2166136261 ^ Math.imul(seed + 1, 0x9e3779b1)) >>> 0; for (const c of s) h = Math.imul(h ^ c.codePointAt(0)!, 16777619) >>> 0; h ^= h >>> 16; h = Math.imul(h, 0x85ebca6b) >>> 0; h ^= h >>> 13; h = Math.imul(h, 0xc2b2ae35) >>> 0; return (h ^ (h >>> 16)) >>> 0; };
export const minhash = (s: Set<string>, n: number) => range(n).map((i) => Math.min(...[...s].map((x) => hash(x, i))));
export const lshProb = (s: number, b: number, r: number) => 1 - (1 - s ** r) ** b;
export const simhash = (s: Set<string>, bits = 16) => range(bits).map((i) => (sum([...s].map((x) => ((hash(x, 99) >>> i) & 1 ? 1 : -1))) > 0 ? 1 : 0));

/* floating point: round x to 1 sign bit, e exponent bits, m fraction bits (ties to even) */
export function toFloat(x: number, e: number, m: number): number {
  if (!isFinite(x) || x === 0) return x;
  const bias = 2 ** (e - 1) - 1, a = Math.abs(x), ex = Math.max(Math.floor(Math.log2(a)), 1 - bias), u = 2 ** (ex - m), q = a / u, fl = Math.floor(q), r = q - fl, n = r > 0.5 || (r === 0.5 && fl % 2 === 1) ? fl + 1 : fl, y = n * u;
  return (y >= 2 ** (bias + 1) ? Infinity : y) * Math.sign(x);
}
/** sign, exponent and fraction bit strings of an already rounded value */
export function floatBits(v: number, e: number, m: number): [string, string, string] {
  const bias = 2 ** (e - 1) - 1, s = v < 0 ? '1' : '0', a = Math.abs(v), pad = (n: number, w: number) => n.toString(2).padStart(w, '0');
  if (a === Infinity) return [s, '1'.repeat(e), '0'.repeat(m)];
  if (a === 0) return [s, '0'.repeat(e), '0'.repeat(m)];
  const ex = Math.floor(Math.log2(a));
  return ex < 1 - bias ? [s, '0'.repeat(e), pad(Math.round(a / 2 ** (1 - bias - m)), m)] : [s, pad(ex + bias, e), pad(Math.round((a / 2 ** ex - 1) * 2 ** m), m)];
}
/** DPO loss for a margin between the chosen and rejected log-ratios */
export const dpoLoss = (dw: number, dl: number, beta: number) => Math.log(1 + Math.exp(-beta * (dw - dl)));
export type Opt = 'sgd' | 'momentum' | 'adam' | 'adamw' | 'lion';
/** run an optimizer on a 2-D function given its gradient; returns every point visited */
export function descend(o: Opt, grad: (p: number[]) => number[], p0: number[], lr: number, steps: number, wd = 0, noise: () => number = () => 0) {
  let p = [...p0], m = [0, 0], v = [0, 0]; const out = [p];
  for (let t = 1; t <= steps; t++) {
    const g = grad(p).map((x) => x + noise());
    if (o === 'sgd') p = p.map((x, i) => x - lr * g[i]);
    else if (o === 'momentum') { m = m.map((x, i) => 0.9 * x + g[i]); p = p.map((x, i) => x - lr * m[i]); }
    else if (o === 'lion') { const c = m.map((x, i) => Math.sign(0.9 * x + 0.1 * g[i])); m = m.map((x, i) => 0.99 * x + 0.01 * g[i]); p = p.map((x, i) => x - lr * (c[i] + wd * x)); }
    else { m = m.map((x, i) => 0.9 * x + 0.1 * g[i]); v = v.map((x, i) => 0.999 * x + 0.001 * g[i] ** 2); p = p.map((x, i) => x - lr * (m[i] / (1 - 0.9 ** t) / (Math.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8) + (o === 'adamw' ? wd * x : 0))); }
    out.push(p);
  }
  return out;
}
