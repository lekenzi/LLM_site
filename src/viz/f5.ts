import { C, clamp, f, lerp, line, memo, mix, plot, rect, text, type State } from './kit';
import { film, hump, lin, n2, seg, stage, trail, view, type Scene } from './motion';
import { HC, arcs, barRow, layout, note, print, tag } from './parts';
import { run } from '../lib/lm';
import { GPT, VOCAB } from '../lib/lm-gpt';
import { BERT, CLS, CURVES, QA } from '../lib/lm-bert';
import { argmax, range, softmax, sum } from '../lib/math';

const ids = (w: string[]) => w.map((q) => VOCAB.indexOf(q)), top = (p: number[], n: number) => p.map((v, i) => [v, i] as const).slice(0, 24).sort((a, b) => b[0] - a[0]).slice(0, n);
const TEXT = '[CLS] the cat avoided the river because it was tired . [SEP] what was tired ? the cat [SEP]'.split(' ');
export const look = memo((m: number) => { const w = TEXT.map((q, i) => (i === m ? '[MASK]' : q)), B = run(BERT, ids(w), false), left = TEXT.slice(1, m).filter((q) => q !== '[SEP]'), G = run(GPT, ids(['<s>', ...left]), true); return { w, B, p: B.p[m], g: G.p.at(-1)!, pre: left }; }, 4);
/** How much of the attention of the masked word goes to the right, over both heads of a block. */
export const right = (m: number, l: number) => { const a = look(m).B.blocks[l].a; return (sum(a[0][m].slice(m + 1)) + sum(a[1][m].slice(m + 1))) / 2; };
const mlmDraw = (s: State, k: number, t: number) => {
  const m = +s.m, R = look(m), L = layout(TEXT.map((q, i) => (i === m && q.length < 6 ? '[MASK]' : q)), 14, 7, 14), xs = L.xs, W = L.end + 14, x = xs[m], fx = k === 1 ? lerp(clamp(x - 130, 190, W), x + 60, seg(t, 0.2, 0.7)) : x, V = view(s, W, fx), y = 316, y1 = 230, y2 = 130; let o = '';
  const flip = k === 0 ? t : 1, up = k === 0 ? 0 : k === 1 ? t : 1, off = k === 3 ? 0.35 : 1;
  TEXT.forEach((q, i) => { const hid = i === m, e = hid ? seg(flip, 0.45, 0.75) : 0, w = hid ? Math.max(6, L.W[i] * Math.abs(1 - 2 * e)) : L.W[i], left = k === 3 && i > m ? 1 - 0.85 * seg(t, 0.1, 0.35) : 1; o += tag(xs[i], y, hid && w < 30 ? '' : hid && e > 0.5 ? '[MASK]' : q, { w, hi: hid, c: hid && e > 0.5 ? C.bad : C.ink, op: left }); });
  const B = R.B.blocks, a = up, stops: [number, number, number[][]][] = [[0, y - 14, R.B.x0], [0.12, y1, R.B.x0], [0.45, y1, R.B.x0], [0.58, y2, B[0].out], [0.9, y2, B[0].out], [1.2, y2, B[1].out]]; let i = 0; while (i < 4 && a >= stops[i + 1][0]) i++; const v = seg(a, stops[i][0], stops[i + 1][0]);
  if (k === 0) { const X0 = run(BERT, ids(TEXT), false).x0; range(TEXT.length).forEach((j) => { const e = seg(t, 0.05, 0.35), hid = j === m && flip > 0.6; o += line(xs[j], y - 14, xs[j], n2(lerp(y - 14, y1 + 12, e)), C.line) + print((hid ? R.B.x0 : X0)[j], xs[j], lerp(y - 14, y1, e), 25, hid ? C.bad : C.q, 2, (j === m ? 1 : 0.55) * e); }); o += note(x, y1 - 26, flip > 0.6 ? 'the vector of [MASK]' : `the vector of “${TEXT[m]}”`, { op: seg(t, 0.35, 0.45), c: C.ink }); }
  if (k > 0) range(TEXT.length).forEach((j) => { o += print(k > 1 ? B[1].out[j] : stops[v > 0.5 ? i + 1 : i][2][j], xs[j], lerp(stops[i][1], stops[i + 1][1], v), 25, j === m ? C.bad : C.q, 2, (j === m ? 1 : 0.55) * off); });
  if (k === 1) [0, 1].forEach((l) => { const b = [0.13, 0.58][l], e = hump(t, b, b + 0.05, b + 0.28, b + 0.32); if (e > 0.02) [0, 1].forEach((h) => { o += arcs(B[l].a[h][m], xs, m, [y1, y2][l] + (h ? 14 : -14), h ? 1 : -1, HC[h], lin(t, b + 0.04, b + 0.26), { op: e, k: 0.05, h: 10 }); }); });
  if (k > 1) { const e = k === 2 ? seg(t, 0.1, 0.5) : 1, T = top(R.p, 6), G = top(R.g, 6), n = 6, bw = s.nw && k === 3 ? 30 : 54, bx = k === 3 ? (s.nw ? V.l + 8 : clamp(x - 330, 10, W - 700)) : clamp(x - 160, V.l + 8, V.r - 330), gx = bx + n * bw + (s.nw ? 10 : 40);
    o += rect(bx - 6, 0, n * bw + 12, 112, C.bg) + line(x, y2 - 14, x, 112, C.bad, { opacity: 0.6 }) + barRow(bx, 82, T.map((q) => q[0] * e), { w: bw, h: 46, max: 1, c: (q) => (q ? C.mut : C.ok), num: (q) => f(q).replace(s.nw ? '0.' : '\0', '.'), lab: T.map((q) => VOCAB[q[1]]), rot: s.nw && k === 3 }) + note(bx, 14, 'BERT reads both sides', { an: 'start', c: C.ink });
    if (k === 3) { const z = seg(t, 0.35, 0.7); o += rect(gx - 6, 0, n * bw + 12, 112, C.bg) + barRow(gx, 82, G.map((q) => q[0] * z), { w: bw, h: 46, max: 1, c: () => C.k, num: (q) => f(q).replace(s.nw ? '0.' : '\0', '.'), lab: G.map((q) => VOCAB[q[1]]), rot: s.nw }) + note(gx, 14, 'GPT reads the left only', { an: 'start', c: C.ink }); } }
  return stage(s, W, 340, o, fx, 'A hidden word is restored from the words on both sides');
};
const HID: [string, string][] = [['9', 'tired'], ['2', 'cat (first)'], ['17', 'cat (answer)']];
const mlmScenes = (s: State): Scene[] => { const m = +s.m, R = look(m), T = top(R.p, 1)[0], G = top(R.g, 1)[0], r = right(m, 0), r1 = right(m, 1); return [
  [3.5, `One word is taken out: “${TEXT[m]}” becomes [MASK]. The true word is nowhere in the input any more.`],
  [8, `The hole asks, and words on both sides may answer. In block 1, ${Math.round(100 * r)}% of its attention goes to the right, in block 2 ${Math.round(100 * r1)}%.`],
  [4, `Its last vector is compared with every word. “${VOCAB[T[1]]}” gets ${f(T[0])}${VOCAB[T[1]] === TEXT[m] ? ', and that is right' : ', and that is wrong'}.`],
  [5.5, `A GPT trained on the same text sees only what comes before. Its best guess is “${VOCAB[G[1]]}” with ${f(G[0])}. ${G[0] < T[0] - 0.1 ? 'The words after the gap make the difference.' : 'Here the left side already says enough.'}`]]; };

/* ---- one body, many heads ---- */
const SEN: [string, string][] = [['the cat avoided the road because it was tired .', 'the cat avoided the road because it was tired'], ['the cat avoided the road because it was wet .', 'the cat avoided the road because it was wet'], ['the horse left the bridge because it was broken .', 'the horse left the bridge because it was broken']];
export const tasks = memo((x: string) => { const w = ['[CLS]', ...x.split(' '), '[SEP]'], h = run(CLS, ids(w), false).h[0], p = softmax([0, 1].map((c) => sum(h.map((v, i) => v * CLS.W[i][c])) + CLS.b[c])), q = ['[CLS]', 'what', 'was', w[9], '?', '[SEP]', ...w.slice(1)], H = run(QA, ids(q), false).h, at = (S: number[]) => softmax(H.map((r) => sum(r.map((v, i) => v * S[i])))); return { w, h, p, q, H, S: at(QA.S), E: at(QA.E) }; }, 4);
const headDraw = (s: State, k: number, t: number) => {
  const R = tasks(s.x), qa = k === 2, w = qa ? R.q : R.w, L = layout(w, 14, 7, 14), W = Math.max(740, L.end + 14), sh = (W - L.end - 14) / 2, xs = L.xs.map((x) => x + sh), y = 330; let o = '';
  if (k < 3) {
    const st = argmax(R.S), en = argmax(R.E), fx = qa ? lerp(200, xs[st] + 40, seg(t, 0.3, 0.6)) : k === 1 ? 200 : lerp(200, 420, t), V = view(s, W, fx), up = seg(t, 0.05, 0.4), H = qa ? R.H : null;
    o += rect(8, 168, W - 16, 112, mix(C.q, 0.08), { rx: 10, stroke: C.q, 'stroke-width': 1.5 }) + [186, 236].map((yy) => rect(18, yy, W - 36, 34, mix(C.q, 0.12 + 0.35 * hump(up, yy === 236 ? 0.2 : 0.55, yy === 236 ? 0.4 : 0.7, yy === 236 ? 0.5 : 0.8, yy === 236 ? 0.7 : 0.95)), { rx: 6 })).join('') + note(V.m, 228, 'pre-trained body: 2 encoder blocks', { sz: 14, c: C.ink });
    w.forEach((q, i) => { const yy = lerp(y - 20, 150, up); o += tag(xs[i], y, q, { w: L.W[i], hi: k === 1 && !i }) + (up < 0.97 || k !== 0 ? print(H ? H[i] : i ? run0(s.x)[i] : R.h, xs[i], yy, 22, C.q, 2, up > 0 ? (k === 1 && i ? 0.35 : 1) : 0) : print(run0(s.x)[i], xs[i], 150, 22, C.q, 2)); });
    if (k === 0) { const lift = seg(t, 0.62, 0.95), yy = 96 - 90 * lift; o += rect(16, yy, W - 32, 34, mix(C.k, 0.2), { rx: 6, stroke: C.k, opacity: 1 - lift }) + note(V.m, yy + 22, 'word head: which word was hidden?', { c: C.ink, sz: 14, op: 1 - lift }); }
    if (k === 1) { const e = seg(t, 0.45, 0.6), b = seg(t, 0.62, 0.85); o += tag(xs[0] + 34, 96, 'class head', { c: C.v, op: e, hi: true, w: 100 }) + line(xs[0], 138, xs[0] + 20, 112, C.v, { opacity: e }) + barRow(xs[0] + 96, 104, R.p.map((q) => q * b), { w: 92, h: 70, max: 1, c: (i) => (i === argmax(R.p) ? C.v : C.mut), num: (q) => f(q), lab: ['“it” = animal', '“it” = place'] }); }
    if (qa) { const e = seg(t, 0.45, 0.8); o += w.map((_, i) => rect(n2(xs[i] - 11), n2(128 - 66 * R.S[i] * e), 10, n2(1 + 66 * R.S[i] * e), C.v) + rect(n2(xs[i] + 1), n2(128 - 66 * R.E[i] * e), 10, n2(1 + 66 * R.E[i] * e), C.a)).join('') + note(V.l + 12, 30, 'start', { an: 'start', c: C.v, b: 1, sz: 14 }) + note(V.l + 54, 30, 'and end of the answer', { an: 'start', c: C.a, b: 1, sz: 14 }) + (t > 0.8 ? rect(n2(xs[st] - L.W[st] / 2 - 4), y - 19, n2(xs[en] - xs[st] + (L.W[st] + L.W[en]) / 2 + 8), 38, 'none', { stroke: C.v, 'stroke-width': 3, rx: 8 }) : ''); }
    return stage(s, W, 354, o, fx, 'The same encoder body carries different task heads');
  }
  const PW = s.nw ? 380 : 740, n = CURVES.tuned.length - 1, u = lin(t, 0.05, 0.85) * n, P = plot(48, 40, s.nw ? 316 : 460, 210, [0, 120], [0, 1], { xt: [[0, '0'], [40, '40'], [80, '80'], [120, '120']], yt: [[0, '0'], [0.5, '0.5'], [1, '1']], xl: 'training steps on 16 labelled sentences', yl: 'right answers on new words' });
  o += P.axes + [['tuned', C.v, 'pre-trained, all weights trained'], ['frozen', C.k, 'pre-trained, only the head trained'], ['scratch', C.bad, 'random start, all weights trained']].map(([c, col, l], i) => { const v = CURVES[c], m = Math.floor(u), e = lerp(v[m], v[Math.min(n, m + 1)], u - m); return trail([...v.slice(0, m + 1).map((q, j): [number, number] => [P.X(j * 4), P.Y(q)]), [P.X(u * 4), P.Y(e)]], col, 3) + rect(s.nw ? 48 : 530, (s.nw ? 312 : 90) + i * (s.nw ? 24 : 46), 14, 14, col, { rx: 3 }) + text(s.nw ? 70 : 552, (s.nw ? 324 : 102) + i * (s.nw ? 24 : 46), `${f(e)}  ${s.nw ? l : ''}`, { sz: 13.5, an: 'start', b: 1 }) + (s.nw ? '' : note(552, 120 + i * 46, l.replace('trained, ', 'trained, '), { an: 'start', sz: 12.5 })); }).join('');
  return stage(s, PW, s.nw ? 384 : 300, o, 0, 'Fine-tuning compared with a frozen body and with a random start');
};
const run0 = memo((x: string) => run(BERT, ids(['[CLS]', ...x.split(' '), '[SEP]']), false).h, 4);
export default {
  'f5-mlm': film({ title: 'BERT fills a gap from both sides', src: 'Week 4.2, slides 4 to 13. The tiny BERT and GPT were trained for this page on the same small language', controls: [{ k: 'm', type: 'select', label: 'Hide', v: '9', opts: HID }], scenes: mlmScenes, draw: mlmDraw }),
  'f5-heads': film({ title: 'One body, a new head for each task', src: 'Week 4.2, slides 24 to 34. The tiny BERT was trained and fine-tuned for this page; the comparison at the end is the mean of 10 runs', controls: [{ k: 'x', type: 'select', label: 'Sentence', v: SEN[0][0], opts: SEN }], scenes: (s) => { const R = tasks(s.x), w = R.q, a = w.slice(argmax(R.S), argmax(R.E) + 1).join(' '); return [
    [5, 'After pre-training, the head that guesses hidden words is taken off. The body stays, with everything it has learned.'],
    [5, `A class head reads only the vector of [CLS]. It has 34 numbers. Here it says: “it” is the ${R.p[0] > R.p[1] ? 'animal' : 'place'}, ${f(Math.max(...R.p))}.`],
    [6, `Question answering needs just two vectors, one for the start and one for the end. Both point into the text: “${a}”.`],
    [8, `The test uses two words that no labelled sentence contains. Only the pre-trained body has met them, and only if it may adapt does it use that: ${f(CURVES.tuned.at(-1)!)} against ${f(CURVES.scratch.at(-1)!)} from a random start. Guessing gives 0.5.`]]; }, draw: headDraw }),
};
