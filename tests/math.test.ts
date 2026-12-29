import test from 'node:test';
import assert from 'node:assert/strict';
import * as m from '../src/lib/math.ts';
const near = (a: number, b: number, e = 0.0051) => assert.ok(Math.abs(a - b) <= e, `${a} vs ${b}`);

test('T01 parameters', () => { assert.equal(m.mhaParams(256), 262144); assert.equal(m.mhaParams(512), 1048576); assert.equal(m.mhaParams(512, true), 1050624); assert.equal(m.ffnParams(768, 3072), 4718592); assert.equal(m.ffnParams(1024, 4096, true), 8393728); assert.equal(3 * (m.mhaParams(256) + m.ffnParams(256, 1024, true) + 4 * 256) + 256000, 2622208); });
test('T03 KV cache', () => { const MB = 2 ** 20; assert.equal(m.kvBytes({ L: 32, kv: 8, dh: 128, bytes: 2, n: 1024, B: 4 }) / MB, 512); assert.equal(m.kvBytes({ L: 24, kv: 16, dh: 64, bytes: 2, n: 2048 }) / MB, 192); assert.equal(m.kvBytes({ L: 32, kv: 16, dh: 128, bytes: 2 }), 262144); assert.equal(m.kvBytes({ L: 24, kv: 12, dh: 96, bytes: 2 }), 110592); assert.equal(m.kvBytes({ L: 80, kv: 8, dh: 128, bytes: 2, n: 4096, B: 2 }) / MB, 2560); near(m.kvBytes({ L: 96, kv: 96, dh: 128, bytes: 4, n: 2048 }) / 1e9, 19.3, 0.05); });
test('T04 LayerNorm', () => { assert.equal(m.layerNorm([7, 5], 2, 1)[0], 3); near(m.layerNorm([2, 4, 6])[2], 1.225); near(m.layerNorm([1, 2, 3, 6], 0.5, 1)[3], 1.802); near(m.batchNorm([[1, 5], [4, 8], [7, 5]])[2][0], 1.225); });
test('T05 Viterbi', () => { assert.deepEqual(m.viterbi('lion', { l: -0.5, li: -2, lio: -3, lion: -6, i: -0.5, io: -2.5, n: -1.5, on: -3 }).path, ['l', 'i', 'on']); assert.deepEqual(m.viterbi('unhappy', { un: -1, h: -2, ha: -2.2, hap: -2.5, happy: -3.2, py: -1.4, p: -1.5, y: -1, u: -1.3, n: -1.1, unhappy: -6.5, a: -0.8 }).path, ['un', 'happy']); });
test('T06 WordPiece', () => {
  const A = { taught: 2, laughter: 1, drought: 4, tough: 5 }, s = m.initSplits(A), t = m.countTokens(s);
  assert.equal(t.size, 11); assert.equal(t.get('t'), 14); assert.equal(t.get('u'), 12);
  const r = m.rankPairs(s, 'wordpiece'); assert.equal(r[0].a + r[0].b, 'la'); near(r[0].score, 1 / 3); near(r.at(-1)!.score, 1 / 60, 1e-9);
  assert.deepEqual(m.trainMerges(A, 2, 'wordpiece').merges.map((x) => x.a + x.b), ['la', 'er']);
  assert.equal(m.trainMerges({ is: 3, noblest: 1, we: 1 }, 1, 'wordpiece').merges[0].b, 'o');
  const c = m.rankPairs(m.initSplits({ cat: 4, cut: 2, cute: 3, at: 5 }), 'wordpiece'); assert.equal(c[0].a + c[0].b, 'cu'); near(c[0].score, 0.111, 0.001);
  assert.deepEqual(m.trainMerges({ low: 5, lower: 2, newest: 6, widest: 3 }, 2, 'wordpiece').merges.map((x) => x.a + x.b), ['id', 'lo']);
});
test('T07 BPE replay', () => { const M = ['i n', 't h', 'l o', 'in g', 'e t', 'v e', 'es t', 's t', '1 0'].map((x) => x.split(' ')); const tok = (w: string) => M.reduce((t, [a, b]) => m.applyMerge(t, a, b), [...w.toLowerCase()]); assert.equal(tok('SomeThing').length, 6); assert.equal(tok('1000000').length, 6); assert.equal(tok('10010').length, 3); });
test('T08 sampling', () => { const p = m.softmax([2.5, 1.8, 1.2, 0.5, -0.2]); near(p[0], 0.507, 0.001); const k = m.topP(p, 0.8); assert.equal(k.keep.length, 3); near(p[0] / k.mass, 0.565, 0.001); near(m.softmax([2, 1, 0, -1], 2)[0], 0.455, 0.001); assert.equal(m.topP(m.softmax([2.5, 1.8, 1.2, 0.5, -0.2], 2), 0.8).keep.length, 4); assert.equal(m.topP([0.35, 0.25, 0.2, 0.1, 0.06, 0.04], 0.6).keep.length, 2); near(m.softmax([1.5, 1, 0.2, -0.5], 0.5)[0], 0.685, 0.001); });
test('T11 masks', () => { assert.equal(m.causalLinks(10, 2), 56); assert.equal(m.causalLinks(15, 2), 121); assert.equal(m.causalLinks(20, 5), 220); });
test('T12 sparse', () => { assert.equal(m.nnz(m.mask('strided', 16, { c: 5 })), 74); assert.equal(m.nnz(m.mask('strided', 32, { c: 5 })), 154); assert.equal(m.nnz(m.mask('strided', 20, { c: 7 })), 128); });
test('T13 block permutation', () => { const M = m.mask('block', 32, { n: 4, perm: [2, 0, 3, 1] }); assert.equal(m.nnz(M), 256); assert.equal([M[0][0], M[9][7], M[4][20], M[18][31]].filter(Boolean).length, 3); const N = m.mask('block', 24, { n: 4, perm: [1, 3, 0, 2] }); assert.equal(m.nnz(N), 144); assert.equal([N[2][8], N[7][20], N[13][3], N[20][15]].filter(Boolean).length, 4); });
test('T15 RoPE', () => { const q = [5, 3, -1, -1], k = [4, 6, -2, -2]; near(m.dot(m.rope(q, 1), m.rope(k, 3)), -28.18); near(m.dot(q, m.rope(k, 2)), -28.18); near(m.dot(m.rope(q, 1), m.rope(k, 2)), 9.38); near(m.dot(m.rope(q, 7), m.rope(k, 7)), 42, 1e-9); const r = m.rot([1, 0], Math.PI / 3); near(r[0], 0.5); near(r[1], 0.866); });
test('T16 ALiBi', () => { assert.equal(m.alibiSlope(1, 8), 0.5); assert.equal(m.alibiSlope(3, 8), 0.125); assert.equal(m.alibiSlope(8, 8), 1 / 256); });
test('insurance', () => { near(m.zero(2, 13, 16), 37.375); near(m.zero(1, 13, 16), 61.75); assert.equal(m.loraParams(16, 4096, 4096, 64), 8388608); near(m.pipelineBubble(8, 24), 0.226, 0.001); near(m.sinPE(3, 4)[1], -0.99, 0.001); near(m.perplexity([0.5, 0.25, 0.125, 0.125]), 4.76); near(m.clipGrad([3, 4], 1)[1], 0.8); near(m.lrSchedule(5500, 1000, 10000, 1e-3) * 1e4, 5); });
test('MinHash estimates Jaccard', () => { const a = new Set(m.range(60).map((i) => 'x' + i)), b = new Set(m.range(60).map((i) => 'x' + (i + 20))); const A = m.minhash(a, 2000), B = m.minhash(b, 2000); near(A.filter((x, i) => x === B[i]).length / 2000, m.jaccard(a, b), 0.04); });
