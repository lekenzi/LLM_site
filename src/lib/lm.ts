/** The tiny GPT and BERT: forward pass with everything the films show. Weights come from scripts/train-lm.py. No drawing code. */
import { argmax, dot, range, softmax, sum, type Mat } from './math';
export type Weights = Record<string, any>;
export const D = 16, H = 2, DK = 8, LAYERS = 2;
const row = (x: number[], W: Mat) => W[0].map((_, j) => sum(x.map((v, i) => v * W[i][j])));
const add = (a: number[], b: number[]) => a.map((v, i) => v + b[i]);
const gelu = (x: number) => 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x ** 3)));
const norm = (x: number[], g: number[], n: number[]) => { const m = sum(x) / x.length, s = Math.sqrt(sum(x.map((v) => (v - m) ** 2)) / x.length + 1e-5); return x.map((v, i) => ((v - m) / s) * g[i] + n[i]); };
export interface Block { x: Mat; q: Mat[]; k: Mat[]; v: Mat[]; a: Mat[]; z: Mat; mid: Mat; out: Mat }
export interface Run { emb: Mat; x0: Mat; blocks: Block[]; h: Mat; z: Mat; p: Mat }
/** Rows are tokens. a[head][asking][answering] is the attention. */
export function run(P: Weights, ids: number[], causal: boolean): Run {
  const emb: Mat = ids.map((i) => P.tok[i]), x0 = emb.map((e, i) => add(e, P.pos[i])), blocks: Block[] = []; let x = x0;
  for (let l = 0; l < LAYERS; l++) {
    const cut = (m: string) => { const R = x.map((r) => row(r, P[m + l])); return range(H).map((h) => R.map((r) => r.slice(h * DK, (h + 1) * DK))); }, q = cut('Q'), k = cut('K'), v = cut('V');
    const a = q.map((Q, h) => Q.map((r, i) => softmax(k[h].map((c, j) => (causal && j > i ? -Infinity : dot(r, c) / Math.sqrt(DK))))));
    const z = x.map((_, i) => row(range(H).flatMap((h) => range(DK).map((c) => sum(a[h][i].map((p, j) => p * v[h][j][c])))), P['O' + l]));
    const mid = x.map((r, i) => norm(add(r, z[i]), P['ga' + l], P['na' + l])), out = mid.map((r) => norm(add(r, add(row(add(row(r, P['f' + l]), P['fb' + l]).map(gelu), P['h' + l]), P['hb' + l])), P['gb' + l], P['nb' + l]));
    blocks.push({ x, q, k, v, a, z, mid, out }); x = out;
  }
  const z = x.map((r) => P.tok.map((t: number[]) => dot(r, t)));
  return { emb, x0, blocks, h: x, z, p: z.map((r) => softmax(r)) };
}
/** Greedy continuation, one run per new token. */
export function write(P: Weights, ids: number[], stop: number, max = 17) { const y = [...ids], runs: Run[] = []; while (y.length <= max && y.at(-1) !== stop) { const r = run(P, y, true); runs.push(r); y.push(argmax(r.z.at(-1)!.slice(0, 24))); } return { y, runs }; }
