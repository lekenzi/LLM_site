import { C, at, f, g, grid, mix, path, rect, svg, text, type Viz } from './kit';
import { attention, range } from '../lib/math';
const W = ['the', 'cat', 'sat', 'because', 'it', 'was', 'tired'];
const X = [[0.2, 0.1, 0.9], [1.6, 0.2, 0.1], [0.3, 1.4, 0.2], [0.1, 0.5, 0.8], [1.3, 0.1, 0.4], [0.2, 0.9, 0.7], [0.9, 1.1, 0.1]];
const I = [[1.3, 0, 0], [0, 1.1, 0], [0, 0, 0.9]];
export default {
  'home-attention': {
    title: 'Each word decides who to listen to', ms: 1300, start: 4, steps: () => W.length,
    controls: [{ k: 'c', type: 'check', label: 'Causal mask, as in GPT', v: false }],
    draw: (s, i, t) => { const { A } = attention(X, I, I, I, 0.8, s.c), x = (j: number) => 48 + j * 97; return svg(680, 330, W.map((w, j) => { const a = A[i][j], op = Math.min(1, t * 1.5); return (a > 0.005 ? path(`M${x(i)} 158C${x(i)} 110 ${x(j)} 118 ${x(j)} 74`, C.a, { 'stroke-width': 1 + a * 26 * t, opacity: 0.25 + a * op }) : '') + rect(x(j) - 42, 34, 84, 40, mix(C.k, 0.1 + a * 1.3 * t), { rx: 5 }) + text(x(j), 59, w) + text(x(j), 22, f(a * t), { sz: 13, m: 1, c: C.mut }) + rect(x(j) - 42, 158, 84, 40, j === i ? C.q : C.soft, { rx: 5 }) + text(x(j), 183, w, { c: j === i ? C.bg : C.ink }); }).join('') + grid(0, 226, 1, 7, 97, 34, (_, j) => ({ s: f(A[i][j]), p: A[i][j] * 1.6 })) + text(4, 286, `“${W[i]}” becomes a weighted mix of the words above. The seven weights add up to 1.`, { an: 'start', c: C.mut }), 'Attention from one word to the others'); },
    say: (s, i) => (s.c ? `“${W[i]}” can only look at itself and earlier words.` : `Query: “${W[i]}”. Thicker lines mean more attention. These use small made-up vectors, not a trained model.`),
  },
} satisfies Record<string, Viz>;
