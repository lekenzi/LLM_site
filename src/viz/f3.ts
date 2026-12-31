import { C, clamp, f, lerp, line, memo, mix, plot, rect, text, type State } from './kit';
import { film, lin, n2, seg, stage, trail, view, type Scene } from './motion';
import { HC, arcs, barRow, layout, note, print, tag } from './parts';
import { run, write } from '../lib/lm';
import { GPT, HIST, SNAPS, VOCAB } from '../lib/lm-gpt';
import { argmax, range, sum } from '../lib/math';

const ids = (t: string) => t.split(' ').map((w) => VOCAB.indexOf(w)), word = (i: number) => VOCAB[i];
const PROMPT: [string, string][] = [['<s> the cat avoided the road because it was tired . what was tired ?', 'the cat avoided the road because it was tired . what was tired ?'], ['<s> the dog left the river because it was wide . what was wide ?', 'the dog left the river because it was wide . what was wide ?'], ['<s> the horse crossed the', 'the horse crossed the'], ['<s> the dog left the bridge because it', 'the dog left the bridge because it']];
export const story = memo((p: string) => { const x = ids(p), r = write(GPT, x, 23, Math.min(18, x.length + 3)); return { n: x.length, w: r.y.map(word), runs: r.runs }; }, 6);
const top = (p: number[], n = 5) => p.map((v, i) => [v, i] as const).slice(0, 24).sort((a, b) => b[0] - a[0]).slice(0, n);
/** The word that block 2 looks at most, over both heads, when it writes the next word. */
export const looksAt = (p: string, q: number) => { const S = story(p), a = S.runs[q].blocks[1].a.map((h) => h.at(-1)!), m = a.map((r) => Math.max(...r)), h = argmax(m); return { h, j: argmax(a[h]), p: m[h] }; };
const Y = { tok: 482, emb: 442, a1: 372, n1: 316, a2: 222, n2: 166 };
const gptDraw = (s: State, k: number, t: number) => {
  const S = story(s.p), q = k < 5 ? 0 : k - 4, N = S.n + q, R = S.runs[q], L = layout(S.w, 14, 9, 116), xs = L.xs, W = Math.max(740, L.end + 60), last = N - 1, x = xs[last]; let o = '';
  const u = k === 0 ? 0.13 * t : k === 1 ? 0.13 + 0.22 * t : k === 2 ? 0.35 + 0.1 * t : k === 3 ? 0.45 + 0.27 * t : k === 4 ? 0.72 + 0.28 * t : 0.05 + 0.95 * t;
  const ph = (a: number, b: number) => seg(u, a, b), half = (view(s, W, 1).r - view(s, W, 1).l) / 2, end = Math.max(half, x + 74 - half), pan = (b: number, j: number) => ph(b - 0.02, b + 0.03) * (1 - ph(b + 0.13, b + 0.17)) * Math.max(0, end - half + 40 - Math.max(0, xs[j])), fx = Math.max(half, end - pan(0.5, looksAt(s.p, q).j)), V = view(s, W, fx), lit = (a: number, b: number) => ph(a, a + 0.02) * (1 - ph(b, b + 0.02));
  [[Y.a1, Y.n1, 0.13, 0.35, 0.45], [Y.a2, Y.n2, 0.45, 0.62, 0.72]].forEach(([a, n, b0, b1, b2], l) => { o += rect(96, n - 22, W - 116, a - n + 62, mix(C.v, 0.05), { rx: 8, stroke: C.v }) + rect(104, a + 16, W - 132, 4, mix(C.a, 0.2 + 0.6 * lit(b0, b1)), { rx: 2 }) + rect(104, n + 26, W - 132, 4, mix(C.q, 0.2 + 0.6 * lit(b1, b2)), { rx: 2 }); o += note(Math.max(V.l + 10, 106), n - 5, `block ${l + 1}: look back, then a small network`, { an: 'start', c: lit(b0, b2) > 0.3 ? C.ink : C.mut }); });
  const stops: [number, number, number[][]][] = [[0.04, Y.tok - 14, R.emb], [0.1, Y.emb, R.x0], [0.13, Y.emb, R.x0], [0.17, Y.a1, R.x0], [0.3, Y.a1, R.x0], [0.35, Y.n1 + 34, R.blocks[0].mid], [0.42, Y.n1 + 12, R.blocks[0].out], [0.45, Y.n1 + 12, R.blocks[0].out], [0.5, Y.a2, R.blocks[0].out], [0.6, Y.a2, R.blocks[0].out], [0.64, Y.n2 + 34, R.blocks[1].mid], [0.7, Y.n2 + 12, R.blocks[1].out], [1.1, Y.n2 + 12, R.blocks[1].out]]; let a = 0; while (a < stops.length - 2 && u >= stops[a + 1][0]) a++;
  const v = seg(u, stops[a][0], stops[a + 1][0]), y = lerp(stops[a][1], stops[a + 1][1], v), M = stops[v > 0.6 ? a + 1 : a][2];
  range(N).forEach((j) => { const fresh = q > 0 && j === last; o += tag(xs[j], fresh ? lerp(Y.tok - 22, Y.tok, seg(t, 0, 0.05)) : Y.tok, S.w[j], { w: L.W[j], hi: j === last, c: j >= S.n ? C.v : C.ink }) + (u > 0.03 ? print(M[j], xs[j], y, 25, C.v, 2, j === last ? 1 : 0.55) : ''); });
  [0, 1].forEach((l) => { const b = [0.17, 0.5][l], yy = [Y.a1, Y.a2][l], e = ph(b, b + 0.03) * (1 - ph(b + 0.12, b + 0.15)); if (e > 0.02) [0, 1].forEach((h) => { o += arcs(R.blocks[l].a[h][last], xs, last, yy + (h ? 14 : -14), h ? 1 : -1, HC[h], lin(u, b + 0.02, b + 0.12), { op: e, k: h ? 0.03 : 0.045, h: 8 }); }); });
  const so = ph(0.73, 0.82), T = top(R.p[last]), bx = clamp(x - 150, V.l + 10, V.r - 270); if (so > 0) { o += line(x, Y.n2 - 2, x, 108, C.v, { opacity: so }) + barRow(bx, 88, T.map((z) => z[0]), { w: 52, h: 54 * so, max: 1, c: (i) => (i ? C.mut : C.v), num: (z) => f(z), lab: T.map((z) => word(z[1])) }); }
  const pop = ph(0.88, 1); if (pop > 0 && q < S.runs.length) o += tag(lerp(bx + 26, xs[N], pop), pop < 1 ? lerp(100, Y.tok - 22, pop) : Y.tok - 22, S.w[N], { w: L.W[N], c: C.v, hi: true });
  return stage(s, W, 508, o, fx, 'A small GPT writes one word at a time');
};
const gptScenes = (s: State): Scene[] => { const S = story(s.p), a = looksAt(s.p, 0), P = S.runs[0].p.at(-1)!; return [
  [3, 'The prompt is cut into tokens. Every token becomes 16 numbers, and its position is added. There is no encoder.'],
  [5, 'Block 1: every token looks back at itself and the tokens before it. The arcs show the last one, in blue for head 1 and orange for head 2.'],
  [3, 'Then a small network works on each token alone.'],
  [5, `Block 2 does the same with the new vectors. Head ${a.h + 1} now gives a weight of ${f(a.p)} to “${S.w[a.j]}”.`],
  [4.5, `The last vector is compared with every word of the vocabulary. “${S.w[S.n]}” gets ${f(P[argmax(P)])}, and goes to the end of the text.`],
  ...S.runs.slice(1).map((r, i): Scene => { const w = S.w[S.n + 1 + i], p = Math.max(...r.p.at(-1)!), z = looksAt(s.p, i + 1); return [5.5, w === '<e>' ? 'The same steps again. The most likely token is <e>, the end. The model stops.' : `The longer text goes in, and the whole model runs again. In block 2 the last token looks most at “${S.w[z.j]}” (${f(z.p)}). The next token is “${w}”, with ${f(p)}.`]; })]; };

/* ---- training ---- */
export const FLOOR = (() => { const H = (p: number[]) => -sum(p.map((x) => x * Math.log(x))); return (3 * H([0.5, 0.3, 0.2]) + H([0.28, 0.14, 0.08, 0.25, 0.15, 0.1])) / 17; })();
const EX = 'the dog avoided the river because it was wet . what was wet ? the river <e>'.split(' '), EXP = memo(() => { const r = run(GPT, ids('<s> ' + EX.slice(0, -1).join(' ')), true); return EX.map((w, i) => -Math.log(r.p[i][VOCAB.indexOf(w)])); });
const trainDraw = (s: State, k: number, t: number) => {
  let o = ''; if (k === 0) { const inp = ['<s>', ...EX.slice(0, -1)], L = layout(EX.map((w, i) => (w.length > inp[i].length ? w : inp[i])), 14, 10, 60), W = L.end + 20, loss = EXP(), e = seg(t, 0.1, 0.3), fx = lerp(190, W - 190, seg(t, 0.4, 0.95)); o += L.xs.map((x, i) => tag(x, 236, inp[i], { w: L.W[i] }) + line(x, 220, x, n2(lerp(220, 176, e)), C.mut) + tag(x, 160, EX[i], { w: L.W[i], c: C.v, op: e }) + (t > 0.45 ? rect(x - 11, n2(130 - 52 * loss[i] * seg(t, 0.45, 0.7) / 1.6), 22, n2(1 + (52 * loss[i] * seg(t, 0.45, 0.7)) / 1.6), C.bad, { rx: 2 }) + text(x, n2(123 - (52 * loss[i]) / 1.6), f(loss[i], 1), { sz: 12, m: 1, opacity: seg(t, 0.65, 0.75) }) : '')).join('');
    const V = view(s, W, fx); o += note(V.l + 8, 28, 'error of each guess: −ln p(right word)', { an: 'start', c: C.bad, op: seg(t, 0.45, 0.6) }) + note(V.l + 8, 272, 'input: the true text. Above it: the word to guess.', { an: 'start' }); return stage(s, W, 286, o, fx, 'One pass gives a guess, and an error, at every position'); }
  const W = s.nw ? 380 : 740, pw = s.nw ? 316 : 400, X0 = 46, last = SNAPS.length - 1, u = lin(t, 0.02, 0.96) * last, a = Math.min(last - 1, Math.floor(u)), lg = (q: number) => Math.log10(q + 10), now = lerp(lg(SNAPS[a].t), lg(SNAPS[a + 1].t), u - a), q = Math.floor(u + 0.02), P = plot(X0, 34, pw, 190, [1, lg(SNAPS[last].t)], [0, 4.4], { yl: 'error per word (training text)', xt: SNAPS.map((z): [number, string] => [lg(z.t), String(z.t)]), yt: [[0, '0'], [2, '2'], [4, '4']], xl: 'training steps (log scale)' }), H = HIST.filter((h) => lg(h[0]) <= now + 1e-9), e = H.at(-1)!;
  o += P.axes + line(X0, P.Y(FLOOR), X0 + pw, P.Y(FLOOR), C.ok, { 'stroke-dasharray': '5 4' }) + note(X0 + pw, P.Y(FLOOR) - 6, `${f(FLOOR)}: no model can do better`, { an: 'end', c: C.ok }) + trail(H.map((h) => [P.X(lg(h[0])), P.Y(h[1])]), C.bad, 3) + `<circle cx="${n2(P.X(lg(e[0])))}" cy="${n2(P.Y(e[1]))}" r="5" fill="${C.bad}"/>`;
  const Z = SNAPS[q], tx = s.nw ? 14 : 478, ty = s.nw ? 306 : 60, lines: string[] = []; Z.text.split(' ').forEach((w) => { const m = lines.at(-1); if (m !== undefined && (m + ' ' + w).length < (s.nw ? 44 : 31)) lines[lines.length - 1] = m + ' ' + w; else lines.push(w); });
  o += note(tx, ty, `step ${Z.t}: continue “the dog”`, { an: 'start', c: C.ink, sz: 14.5, b: 1 }) + lines.slice(0, 5).map((w, i) => text(tx, ty + 24 + i * 20, w, { sz: 13.5, an: 'start', m: 1 })).join('') + text(tx, ty + 136, `new questions answered: ${Z.right} of 30`, { sz: 14, an: 'start', c: Z.right === 30 ? C.ok : C.bad, b: 1 });
  return stage(s, W, s.nw ? 454 : 290, o, 0, 'The error falls while the model learns to write');
};
export default {
  'f3-gpt': film({ title: 'Inside a GPT while it writes', src: 'Week 3, slides 19 to 34 and 43. The tiny GPT (2 blocks, 2 heads, 16 features) was trained for this page and is not from the slides', controls: [{ k: 'p', type: 'select', label: 'Prompt', v: PROMPT[0][0], opts: PROMPT }], scenes: gptScenes, draw: gptDraw }),
  'f3-train': film({ title: 'Learning to write by guessing the next word', src: 'Week 3, slides 18 to 22 and 36. The curve and the texts were recorded while the tiny GPT was trained', scenes: [[7, 'In training the whole text is known, so one pass gives a guess at every position. The error is large only where the text can really go several ways.'], [14, `At first it repeats one word. Then it finds the common words, then the grammar. Only after that does it learn to answer: the last word depends on what “it” was. The dashed line is the randomness of the text itself.`]], draw: trainDraw }),
};
