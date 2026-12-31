import { C, big as big0, circle, clamp, f, g, lerp, line, memo, mix, plot, rect, text, type State } from './kit';
import { comet, film, lin, n2, seg, stage, trail, view, type P, type Scene } from './motion';
import { note, tag, ten } from './parts';
import { M } from './ch8';
import { argmax, chinchillaLoss, dot, gauss, range, rng, softmax, sum, topK } from '../lib/math';

const big = (x: number) => big0(x).replace('.0', '');
/* ---- the family tree ---- */
const BX = [160, 360, 590], BC = [C.k, C.a, C.q], BN = ['encoder only', 'encoder–decoder', 'decoder only'], TY = (y: number) => 418 - (y - 2017.4) * 57;
const LEAF = (() => { const L = [...M].sort((a, b) => a[1] - b[1]).map(([n, y, p, b]) => ({ n, y, p, b, side: 1, ly: 0 })), c = [0, 0, 0]; L.forEach((l) => { l.side = c[l.b]++ % 2 ? 1 : -1; }); for (const b of [0, 1, 2]) for (const sd of [-1, 1]) { let last = 1e9; L.filter((l) => l.b === b && l.side === sd).forEach((l) => { l.ly = Math.min(TY(l.y), last - 19); last = l.ly; }); } return L; })();
const YEARS = [2018, 2019, 2020, 2021, 2022, 2023];
export const biggest = (y: number) => { const l = M.filter((m) => Math.floor(m[1]) === y); return l.reduce((a, b) => (b[2] > a[2] ? b : a)); };
const treeDraw = (s: State, k: number, t: number) => {
  const u = lin(t, 0, 0.75), now = (k === 0 ? lerp(2017.4, 2019.15, u) : 2018.15 + k + u), W = 750, fx = k === 0 ? lerp(360, 310, t) : k === 1 ? lerp(230, 360, t) : 570, V = view(s, W, fx); let o = '';
  o += YEARS.map((y) => (now > y - 0.3 ? line(20, TY(y), W - 10, TY(y), C.line, { 'stroke-dasharray': '2 5' }) + text(V.l + 8, TY(y) - 4, y, { sz: 12, m: 1, an: 'start', c: C.mut }) : '')).join('');
  BX.forEach((x, b) => { const p: P[] = [[360, 418], [360, 408], ...range(9).map((i): P => { const e = i / 8; return [lerp(360, x, e * e * (3 - 2 * e)), 408 - 32 * e]; })], up = clamp((now - 2017.4) / 0.75), top = Math.max(TY(now), TY(b === 0 ? 2020.2 : b === 1 ? 2022.8 : 2024)); o += trail(p.slice(0, Math.max(2, Math.round(up * p.length))), BC[b], 7) + (up >= 1 ? line(x, 376, x, n2(Math.min(376, top)), BC[b], { 'stroke-width': 7, 'stroke-linecap': 'round' }) : '') + note(x, 440, BN[b], { c: BC[b], b: 1, sz: 13.5, op: x - 45 < V.l || x + 45 > V.r ? 0 : seg(now, 2017.9, 2018.2) }); });
  LEAF.forEach((l) => { const e = seg(now, l.y, l.y + 0.18); if (!e) return; const r = (3 + 4.2 * (Math.log10(l.p) - 7.8)) * e, x0 = BX[l.b], x = x0 + l.side * 34; o += g({ opacity: n2(e) }, line(x0, TY(l.y), n2(lerp(x0, x, e)), n2(l.ly), BC[l.b], { 'stroke-width': 2 }) + circle(n2(lerp(x0, x, e)), n2(l.ly), n2(r), mix(BC[l.b], 0.45), { stroke: BC[l.b] }) + text(x + l.side * (r + 5), l.ly + 4.5, l.n.endsWith('B') ? l.n : `${l.n} ${big(l.p)}`, { sz: 12.2, an: l.side > 0 ? 'start' : 'end' })); });
  return stage(s, W, 452, o, fx, 'Models grow on three branches of one tree');
};
const TREE: Scene[] = [
  [6, 'One paper, three branches. BERT keeps the encoder, GPT keeps the decoder. A bigger circle is a bigger model.'],
  [5, 'The encoder branch is busy for a short time. GPT-2 argues for decoders, T5 for encoder–decoders with 11 billion parameters.'],
  [4.5, `Scaling laws promise that size pays. GPT-3 has ${big(biggest(2020)[2])} parameters, over a hundred times GPT-2.`],
  [5.5, `The race. ${biggest(2021)[0]} reaches ${big(biggest(2021)[2])}, but as a mixture of experts: only a part of it works on each token.`],
  [6, 'Chinchilla has a quarter of Gopher’s parameters, more data, and wins. OPT and BLOOM open their weights. The decoder branch is the only one still growing fast.'],
  [5, 'Smaller models, trained for longer, with open weights. Size is no longer the only way up.']];

/* ---- scaling laws ---- */
const E0 = 1.69, PN = (n: number) => 406.4 / 10 ** (0.34 * n), PD = (d: number) => 410.7 / 10 ** (0.28 * d), dOf = (n: number, c: number) => c - Math.log10(6) - n;
/** Best size for a budget, by the printed formula. */
export const bestN = memo((c: number) => { const xs = range(601).map((i) => 6 + i * 0.012); let b = xs[0]; for (const x of xs) if (chinchillaLoss(10 ** x, 10 ** dOf(x, c)) < chinchillaLoss(10 ** b, 10 ** dOf(b, c))) b = x; return b; }, 80);
const scaleDraw = (s: State, k: number, t: number) => {
  const W = s.nw ? 380 : 700, pw = s.nw ? 308 : 610, lo = k === 0 ? 8 : 7, hi = k === 0 ? 14 : 12, Pl = plot(52, 34, pw, 190, [lo, hi], [1.5, 5], { xt: range(s.nw ? Math.ceil((hi - lo + 1) / 2) : hi - lo + 1).map((i) => { const x = lo + i * (s.nw ? 2 : 1); return [x, big(10 ** x)] as [number, string]; }), yt: [[2, '2'], [3, '3'], [4, '4'], [5, '5']], yl: 'test loss', xl: k === 0 ? 'tokens to learn from' : k === 1 ? 'parameters' : 'parameters, tokens = budget / (6 × parameters)' }), Y = (v: number) => Pl.Y(Math.min(5, v)); let o = Pl.axes, n = 9, d = 11, c = +s.c;
  const curve = (F: (x: number) => number, a: number, b: number, col: string, w = 3, op = 1) => { const p: P[] = range(61).map((i): [number, number] => { const x = lerp(a, b, i / 60); return [x, F(x)]; }).filter((q) => q[1] <= 5).map((q) => [Pl.X(q[0]), Y(q[1])]); return p.length > 1 ? g({ opacity: +op.toFixed(2) }, trail(p, col, w)) : ''; };
  o += line(52, Y(E0), 52 + pw, Y(E0), C.mut, { 'stroke-dasharray': '4 4' }) + note(56, Y(E0) - 5, 'the text itself: 1.69', { an: 'start', sz: 12.5 });
  if (k < 2) { const u = lin(t, 0.05, 0.8), SZ = [8, 9, 10.5], T0 = [8.5, 10, 12], cs = [C.k, C.q, C.v]; range(3).forEach((i) => { const F = (x: number) => (k === 0 ? E0 + PN(SZ[i]) + PD(x) : E0 + PN(x) + PD(T0[i])), x = lerp(lo, hi, u); o += curve(F, lo, x, cs[i]) + (F(x) <= 5 ? circle(n2(Pl.X(x)), n2(Y(F(x))), 5, cs[i]) : ''); }); const l = k === 0 ? SZ.map((x) => `${big(10 ** x)} parameters`) : T0.map((x) => `${big(10 ** x)} tokens`); o += l.map((q, i) => rect(s.nw ? 130 : 420, 40 + i * 21, 13, 13, cs[i], { rx: 3 }) + text(s.nw ? 149 : 439, 51 + i * 21, q, { sz: 13.5, an: 'start' })).join(''); if (k === 0) { n = 9; d = lerp(8, 14, u); } else { d = 10; n = lerp(7, 12, u); } }
  else { const grow = k === 3 ? lin(t, 0.05, 0.85) * 4 : 0; if (k === 3) { c = 21 + grow; range(5).forEach((i) => { if (21 + i <= c + 0.01) o += curve((x) => chinchillaLoss(10 ** x, 10 ** dOf(x, 21 + i)), 7, 12, C.mut, 1.5, 0.55); }); const b: P[] = range(41).map((i) => 21 + i * 0.1).filter((q) => q <= c + 1e-9).map((q) => { const m = bestN(+q.toFixed(1)); return [Pl.X(m), Y(chinchillaLoss(10 ** m, 10 ** dOf(m, q)))]; }); o += trail(b, C.ok, 3); }
    const best = bestN(+c.toFixed(1)); n = k === 2 ? lerp(8, 12, lin(t, 0.06, 0.6)) : best; if (k === 2 && t > 0.68) n = lerp(12, best, seg(t, 0.68, 0.9)); d = dOf(n, c); const v = chinchillaLoss(10 ** n, 10 ** d); o += curve((x) => chinchillaLoss(10 ** x, 10 ** dOf(x, c)), 7, k === 2 ? (t < 0.6 ? n : 12) : 12, C.q) + circle(n2(Pl.X(n)), n2(Y(v)), 7, k === 3 || t > 0.9 ? C.ok : C.q) + note(52 + pw, 28, `budget ${ten(f(c, 1))} operations`, { an: 'end', c: C.ink, sz: 14, b: 1 }); }
  /* the loss, cut into its three parts */
  const y = 292, x0 = s.nw ? 14 : 52, bw = (s.nw ? 352 : 610) / 5, parts: [number, string, string][] = [[E0, C.mut, 'text'], [PN(n), C.k, 'model too small'], [PD(d), C.a, 'too little data']]; let x = x0; const tot = E0 + PN(n) + PD(d); o += note(x0, y - 9, `${big(10 ** n)} parameters, ${big(10 ** d)} tokens: loss ${f(tot)}`, { an: 'start', c: C.ink, sz: 14 }); parts.forEach(([v, col, l], i) => { const w = Math.max(1, v * bw * Math.min(1, 5 / tot)); o += rect(n2(x), y, n2(w - 1), 28, mix(col, 0.55), { rx: 2 }) + (w > 40 ? text(n2(x + w / 2), y + 19, f(v), { sz: 13, m: 1 }) : ''); x += w; o += rect(x0 + (s.nw ? [0, 62, 206][i] : i * 170), y + 40, 12, 12, mix(col, 0.55)) + text(x0 + (s.nw ? [0, 62, 206][i] : i * 170) + 17, y + 51, l, { sz: 13, an: 'start' }); });
  return stage(s, W, 352, o, 0, 'Loss falls when the model and the data grow');
};
const scaleScenes = (s: State): Scene[] => { const c = +s.c, b = bestN(+c.toFixed(1)); return [
  [7, 'Three sizes of model, more and more data. Every curve goes flat: then the model is the limit, and the orange part stays.'],
  [7, 'The other way round. A bigger model helps until the data is the limit. Now the purple part stays.'],
  [8, `A fixed budget joins them: twice the parameters means half the tokens. Too small and too big are both bad. By this formula the bottom is at ${big(10 ** b)} parameters and ${big(10 ** dOf(b, c))} tokens.`],
  [8, 'With more budget the valley sinks and moves to the right. The best model and its data grow together.']]; };

/* ---- mixture of experts ---- */
const TOK = ['def', 'cos(x)', 'Paris', '∑', 'loves', 'return', '42', 'the'], NE = 8;
export const router = memo((bal: string) => { const r = rng(5), X = range(48).map(() => range(6).map(() => gauss(r))), G = range(NE).map(() => range(6).map(() => 0.9 * gauss(r))); return X.map((x) => softmax(G.map((q, e) => dot(q, x) + (bal === 'y' ? 0 : e < 2 ? 3 : 0)))); }, 2);
export const loads = (bal: string, K: number, n = 48) => { const c = Array(NE).fill(0); router(bal).slice(0, n).forEach((p) => topK(p, K).forEach((e) => c[e]++)); return c as number[]; };
const moeDraw = (s: State, k: number, t: number) => {
  const G = router(s.b), W = s.nw ? 380 : 700, K = +s.k, gap = (W - 20) / NE, X = (e: number) => 10 + gap * (e + 0.5), many = k === 4, u = many ? lin(t, 0.02, 0.95) * 44 + 4 : 0, i = many ? Math.min(47, Math.floor(u)) : k === 3 ? 1 : 0, p = G[i], T = topK(p, K), z = sum(T.map((e) => p[e])), v = many ? u - Math.floor(u) : 0, cx = W / 2; let o = '';
  const w = TOK[i % TOK.length], a = k === 0 ? seg(t, 0.35, 0.8) : k === 3 ? seg(t, 0.1, 0.25) : 1, pick = k === 1 ? seg(t, 0.1, 0.4) : k === 0 ? 0 : k === 3 ? seg(t, 0.25, 0.35) : 1, go = k === 1 ? lin(t, 0.35, 0.85) : k === 3 ? lin(t, 0.35, 0.55) : many ? v : 0, back = k === 2 ? lin(t, 0.1, 0.6) : k === 3 ? lin(t, 0.6, 0.85) : 0;
  o += tag(cx, k === 0 ? lerp(-10, 24, seg(t, 0, 0.15)) : 24, w, { c: C.q, hi: true, h: 30, sz: 15 }) + rect(cx - 70, 58, 140, 30, mix(C.a, 0.25), { rx: 6, stroke: C.a }) + note(cx, 78, 'router', { c: C.ink, sz: 14 }) + (k === 0 ? comet([[cx, 40], [cx, 58]], lin(t, 0.15, 0.3), C.q) : '');
  range(NE).forEach((e) => { const use = T.includes(e), dim = pick * (use ? 0 : 1), on_ = use && (go > 0.45 || k === 2 || (k === 3 && t > 0.45)); o += rect(n2(X(e) - gap * 0.3), n2(140 - 36 * p[e] * a), n2(gap * 0.6), n2(1 + 36 * p[e] * a), use && pick > 0.5 ? C.a : C.mut, { rx: 2 }) + (many ? '' : text(n2(X(e)), n2(134 - 36 * p[e] * a), f(p[e] * a), { sz: 12, m: 1 })) + g({ opacity: n2(1 - 0.72 * dim) }, rect(n2(X(e) - gap / 2 + 3), 156, n2(gap - 6), 62, mix(C.v, on_ ? 0.45 : 0.1), { rx: 6, stroke: C.v, 'stroke-width': on_ ? 2.5 : 1.2 }) + text(n2(X(e)), 174, 'E' + (e + 1), { sz: 13.5, b: 1 }) + range(3).map((q) => range(2).map((r) => line(n2(X(e) - 10), 186 + q * 11, n2(X(e) + 10), 192 + r * 11, C.v, { opacity: 0.6, 'stroke-width': 1 })).join('') + circle(n2(X(e) - 10), 186 + q * 11, 2.6, C.v)).join('') + range(2).map((r) => circle(n2(X(e) + 10), 192 + r * 11, 2.6, C.v)).join('')); if (use) o += comet([[cx, 88], [cx, 98], [X(e), 98], [X(e), 156]], go, C.q, 3 + 4 * p[e]) + (many ? '' : comet([[X(e), 218], [X(e), 240], [cx, 262]], back, C.v, 2 + (6 * p[e]) / z)); });
  if (!many) { const out = k === 2 ? seg(t, 0.55, 0.7) : k === 3 ? seg(t, 0.8, 0.95) : 0; if (k >= 2) o += T.map((e) => note(X(e), 236, '×' + f(p[e] / z), { c: C.ink, op: k === 2 ? seg(t, 0.05, 0.2) : seg(t, 0.5, 0.6) })).join(''); o += rect(cx - 90, 264, 180, 30, mix(C.v, 0.1 + 0.3 * out), { rx: 6, stroke: C.v }) + note(cx, 284, 'weighted sum', { c: C.ink, sz: 14 }) + note(cx, 322, `${K} of ${NE} experts worked: ${f((100 * K) / NE, 0)}% of their weights`, { sz: 14, c: C.ink, op: k > 1 ? 1 : 0 }); }
  else { const c = loads(s.b, K, i + 1), mx = Math.max(...loads(s.b, K)); o += c.map((q, e) => rect(n2(X(e) - gap * 0.32), n2(318 - (74 * q) / mx), n2(gap * 0.64), n2(1 + (74 * q) / mx), e === argmax(c) ? C.bad : C.v, { rx: 2 }) + text(n2(X(e)), n2(312 - (74 * q) / mx), q, { sz: 12.5, m: 1 })).join('') + note(cx, 338, `tokens per expert, after ${i + 1} tokens`, { c: C.ink }); }
  return stage(s, W, 348, o, 0, 'A router sends each token to a few experts');
};
export default {
  'f8-tree': film({ title: 'The family tree grows', src: 'Week 8.1, slides 2 to 10. Sizes and dates are those of the chapter', scenes: TREE, draw: treeDraw }),
  'f8-scaling': film({ title: 'Loss falls as model and data grow', src: 'Week 8.2, slides 4 to 6, with the later formula of Hoffmann et al. (2022) instead of the one on the slide', controls: [{ k: 'c', type: 'range', label: 'Budget', min: 20, max: 26, step: 0.1, v: 23.8, f: (v) => ten(v.toFixed(1)) }], scenes: scaleScenes, draw: scaleDraw }),
  'f8-moe': film({ title: 'Inside a mixture of experts', src: 'Not on a slide. After Shazeer et al. (2017) and Mixtral (2024). The router’s weights are random', controls: [{ k: 'k', type: 'range', label: 'Experts per token', min: 1, max: 4, v: 2 }, { k: 'b', type: 'select', label: 'Router', v: 'y', opts: [['y', 'no favourites'], ['n', 'with two favourites']] }], scenes: (s) => { const p = router(s.b)[0], T = topK(p, +s.k), L = loads(s.b, +s.k); return [
    [4, 'A token arrives. The router is one small matrix. It gives every expert a score, and softmax turns the scores into shares.'],
    [4, `The best ${+s.k > 1 ? s.k + ' are' : 'one is'} kept: ${T.map((e) => 'E' + (e + 1)).join(', ')}. Only there the token is computed. The others do nothing.`],
    [4, 'The kept shares are scaled so that they add up to 1. The outputs are added with these weights.'],
    [5, `The next token takes its own way: ${topK(router(s.b)[1], +s.k).map((e) => 'E' + (e + 1)).join(', ')}.`],
    [8, `After 48 tokens the busiest expert has had ${Math.max(...L)} and the quietest ${Math.min(...L)}. ${s.b === 'y' ? 'Even this router is far from fair. Training adds a balancing loss against it.' : 'The favourites get most of the work, so the others hardly learn. That is why training adds a balancing loss.'}`]]; }, draw: moeDraw }),
};
