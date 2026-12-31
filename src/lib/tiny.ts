/** The tiny transformer: forward pass with everything the films show. Weights come from scripts/train-transformer.py. No drawing code. */
import { dot, range, sinPE as pe, softmax, sum, type Mat } from './math';
type Vec = number[];
import { SRC_WORDS, TGT_WORDS, TINY as P } from './tiny-weights';
export const D = 16, H = 2, DK = 8, STOP = 15;
const row = (x: Vec, W: Mat): Vec => W[0].map((_, j) => sum(x.map((v, i) => v * W[i][j])));
const add = (a: Vec, b: Vec) => a.map((v, i) => v + b[i]);
const norm = (x: Vec, k: number) => { const m = sum(x) / x.length, s = Math.sqrt(sum(x.map((v) => (v - m) ** 2)) / x.length + 1e-5); return x.map((v, i) => ((v - m) / s) * P['g' + k][i] + P['n' + k][i]); };
const ffn = (x: Vec, n: string) => add(row(add(row(x, P[n + '1']), P[n + 'b']).map((v) => Math.max(0, v)), P[n + '2']), P[n + 'c']);
export interface Heads { q: Mat[]; k: Mat[]; v: Mat[]; s: Mat[]; a: Mat[]; z: Mat[]; out: Mat }
/** Rows are tokens. X asks, M answers. First index of every part is the head. */
export function heads(n: string, X: Mat, M: Mat, causal = false): Heads {
  const cut = (Y: Mat, m: string) => { const R = Y.map((x) => row(x, P[n + m])); return range(H).map((h) => R.map((r) => r.slice(h * DK, (h + 1) * DK))); }, q = cut(X, 'Q'), k = cut(M, 'K'), v = cut(M, 'V');
  const s = q.map((Q, h) => Q.map((x, i) => k[h].map((y, j) => (causal && j > i ? -Infinity : dot(x, y) / Math.sqrt(DK))))), a = s.map((S) => S.map((r) => softmax(r))), z = a.map((A, h) => A.map((w) => range(DK).map((c) => sum(w.map((p, j) => p * v[h][j][c])))));
  return { q, k, v, s, a, z, out: X.map((_, i) => row([...z[0][i], ...z[1][i]], P[n + 'O'])) };
}
export function encode(x: number[]) { const emb: Mat = x.map((w) => P.src[w]), pos = x.map((_, i) => pe(i, D)), x0 = emb.map((e, i) => add(e, pos[i])), att = heads('enc', x0, x0), a = x0.map((e, i) => norm(add(e, att.out[i]), 0)), f = a.map((e) => ffn(e, 'eff')); return { emb, pos, x0, att, a, f, out: a.map((e, i) => norm(add(e, f[i]), 1)) }; }
export function decode(y: number[], E: Mat) { const emb: Mat = y.map((w) => P.tgt[w]), x0 = emb.map((e, i) => add(e, pe(i, D))), self = heads('self', x0, x0, true), a = x0.map((e, i) => norm(add(e, self.out[i]), 2)), cross = heads('cross', a, E), b = a.map((e, i) => norm(add(e, cross.out[i]), 3)), c = b.map((e) => norm(add(e, ffn(e, 'dff')), 4)), z = c.map((e) => row(e, P.out)); return { emb, x0, self, a, cross, b, c, z, p: z.map((r) => softmax(r)) }; }
/** Greedy translation, one word per run of the decoder. */
export function translate(x: number[]) { const E = encode(x), y = [0], steps: ReturnType<typeof decode>[] = []; while (y.at(-1) !== STOP && y.length < 9) { const d = decode(y, E.out); steps.push(d); y.push(d.z.at(-1)!.indexOf(Math.max(...d.z.at(-1)!))); } return { E, y, steps }; }
export const read = (t: string) => t.split(' ').map((w) => SRC_WORDS.indexOf(w));
export const wordsOf = (y: number[]) => y.map((i) => TGT_WORDS[i]);
