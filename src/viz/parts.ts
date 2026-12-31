/** Pieces shared by several films. */
import { C, clamp, g, lerp, memo, mix, rect, text, type State } from './kit';
import { comet, flat, n2, tex, trail, type P, type Vec } from './motion';
import { read, translate } from '../lib/tiny';
import { range } from '../lib/math';
export const SENT: [string, string][] = ['main kal ghar gaya', 'tum kal ghar jaoge', 'woh kal bazaar aaya', 'main kal school jaunga', 'woh school aayega'].map((x) => [x, x]);
export const pickS = { k: 'x', type: 'select' as const, label: 'Hindi sentence', v: SENT[0][0], opts: SENT };
export const hindi = memo((x: string) => translate(read(x)), 6);
export const HC = [C.q, C.k];
export const chip = (x: number, y: number, s: string, c: string = C.ink, op = 1, hi = false) => g({ opacity: +op.toFixed(2) }, rect(n2(x - 38), n2(y - 15), 76, 30, mix(c, hi ? 0.35 : 0.1), { rx: 5, stroke: c, 'stroke-width': hi ? 2.5 : 1.3 }) + text(n2(x), n2(y + 5), s, { sz: 14.5 }));
/** 16 numbers as a 4 x 4 fingerprint */
export const print = (v: Vec, x: number, y: number, s: number, c: string = C.q, mx = 2, op = 1) => tex(range(4).map((i) => v.slice(i * 4, i * 4 + 4)), flat(n2(x - s / 2), n2(y - s / 2), s), { c, max: mx, op });
export const strip = (v: Vec, x: number, y: number, c: string, o: { w?: number; h?: number; mx?: number; op?: number } = {}) => { const w = o.w ?? 9, h = o.h ?? 16; return g({ opacity: +(o.op ?? 1).toFixed(2) }, v.map((q, i) => rect(n2(x + (i - v.length / 2) * w), n2(y - h / 2), w - 1, h, mix(q < 0 ? C.ink : c, 0.1 + 0.85 * clamp(Math.abs(q) / (o.mx ?? 2)), C.bg))).join('') + rect(n2(x - (v.length / 2) * w - 1.5), n2(y - h / 2 - 1.5), v.length * w + 2, h + 3, 'none', { stroke: c, 'stroke-width': 1.2, rx: 2 })); };

/** A word in a box of its own width. */
export const tag = (x: number, y: number, s: string, o: { c?: string; w?: number; h?: number; op?: number; p?: number; sz?: number; hi?: boolean; dash?: boolean; tc?: string } = {}) => { const w = o.w ?? s.length * (o.sz ?? 14) * 0.58 + 16, h = o.h ?? 28, c = o.c ?? C.ink, op = o.op ?? 1; return op <= 0.01 ? '' : g({ opacity: +op.toFixed(2) }, rect(n2(x - w / 2), n2(y - h / 2), n2(w), h, mix(c, o.p ?? (o.hi ? 0.35 : 0.1)), { rx: 5, stroke: c, 'stroke-width': o.hi ? 2.5 : 1.3, ...(o.dash ? { 'stroke-dasharray': '4 3' } : {}) }) + text(n2(x), n2(y + (o.sz ?? 14) * 0.35), s, { sz: o.sz ?? 14, c: o.tc ?? C.ink })); };
/** Bars that grow from a base line, with a label under and a number over each. */
export const barRow = (x: number, y: number, v: number[], o: { w: number; h: number; max?: number; lab?: string[]; c?: (i: number) => string; op?: (i: number) => number; num?: (v: number) => string; sz?: number; rot?: boolean }) => { const mx = o.max ?? Math.max(...v, 1e-9); return v.map((q, i) => { const X = x + i * o.w, H = (clamp(q / mx) * o.h); return g({ opacity: +(o.op?.(i) ?? 1).toFixed(2) }, rect(n2(X + 2), n2(y - H), n2(o.w - 4), n2(H + 1), o.c?.(i) ?? C.q, { rx: 2 }) + (o.num ? text(n2(X + o.w / 2), n2(y - H - 5), o.num(q), { sz: o.sz ?? 12, m: 1 }) : '') + (o.lab ? text(n2(X + o.w / 2 + (o.rot ? 4 : 0)), y + 15, o.lab[i], { sz: o.sz ?? 12, c: C.mut, ...(o.rot ? { an: 'end' as const, transform: `rotate(-40 ${n2(X + o.w / 2 + 4)} ${y + 15})` } : {}) }) : '')); }).join(''); };
/** An arc between two places on a row. d = -1 bends up, 1 down. */
export const arc = (a: number, b: number, y: number, d: number, h: number): P[] => Math.abs(a - b) < 1 ? range(13).map((q) => { const e = (q / 12) * 2 * Math.PI; return [a + 14 * Math.sin(e), y + d * (h * 0.25) * (1 - Math.cos(e))]; }) : range(17).map((q) => { const e = q / 16; return [lerp(a, b, e), y + d * h * 4 * e * (1 - e)]; });
/** Attention as arcs whose thickness is the weight, with lights travelling along them. */
export const arcs = (p: number[], xs: number[], i: number, y: number, d: number, c: string, u: number, o: { h?: number; k?: number; min?: number; op?: number } = {}) => p.map((w, j) => { if (w < (o.min ?? 0.04)) return ''; const a = arc(xs[j], xs[i], y, d, (o.h ?? 14) + Math.abs(xs[j] - xs[i]) * (o.k ?? 0.14)); return g({ opacity: +((o.op ?? 1) * (0.2 + 0.7 * w)).toFixed(2) }, trail(a, c, 0.8 + 6 * w)) + comet(a, u, c, 1.8 + 3.6 * w, 0.18); }).join('');
/** Text over a picture that names a place. */
export const note = (x: number, y: number, s: string, o: { c?: string; an?: 'start' | 'middle' | 'end'; sz?: number; op?: number; b?: 1 } = {}) => ((o.op ?? 1) <= 0.01 ? '' : text(n2(x), n2(y), s, { sz: o.sz ?? 13, c: o.c ?? C.mut, an: o.an ?? 'middle', b: o.b, opacity: +(o.op ?? 1).toFixed(2) }));
/** A value for a phone and one for a wider screen. */
export const nw = <T,>(s: State, phone: T, wide: T): T => (s.nw ? phone : wide);
export type { Vec };
/** Words side by side, each as wide as it needs. Returns the middle of every word, its width and the total. */
export const layout = (w: string[], sz = 14, gap = 8, x0 = 0) => { let x = x0; const W = w.map((q) => q.length * sz * 0.58 + 14), xs = W.map((q) => { const m = x + q / 2; x += q + gap; return m; }); return { xs, W, end: x - gap }; };
/** 10 to the power e, written with raised digits. */
export const ten = (e: number | string) => '10' + String(e).replace(/[-−.0-9]/g, (c) => ({ '-': '⁻', '−': '⁻', '.': '·' })[c] ?? '⁰¹²³⁴⁵⁶⁷⁸⁹'[+c]);
