import test from 'node:test';
import assert from 'node:assert/strict';
import { registerHooks } from 'node:module';
registerHooks({ resolve: (s, c, n) => (/^\.{1,2}\//.test(s) && !s.endsWith('.ts') ? n(s + '.ts', c) : n(s, c)) });
const { decode, encode, translate } = await import('../src/lib/tiny.ts'), { CHECK, HELD_OUT } = await import('../src/lib/tiny-weights.ts');
test('the page computes the same scores as the NumPy model', () => { const z = decode(CHECK.y, encode(CHECK.x).out).z.at(-1)!; z.forEach((v: number, i: number) => assert.ok(Math.abs(v - CHECK.z[i]) < 2e-3, `${i}: ${v} vs ${CHECK.z[i]}`)); });
test('all sentences that were kept out of training are translated correctly', () => { for (const [x, y] of HELD_OUT) assert.deepEqual(translate(x).y, y); });
test('the mask hides the future, and every row of attention sums to 1', () => { const E = encode([0, 3, 4, 7]), d = decode([0, 1, 4], E.out); for (const A of d.self.a) A.forEach((r: number[], i: number) => { r.forEach((v, j) => j > i && assert.equal(v, 0)); }); for (const A of [...d.self.a, ...d.cross.a, ...E.att.a]) for (const r of A) assert.ok(Math.abs(r.reduce((a: number, b: number) => a + b, 0) - 1) < 1e-9); });
test('kal looks mostly at the verb in head 2, except in "main ... jaunga" and "main ... aaunga"', () => { const V = [[7, 9, 12, 14], [8, 10, 13, 15], [7, 11, 12, 16]]; for (const s of [0, 1, 2]) for (const v of V[s]) for (const o of [4, 5]) { const a = encode([s, 3, o, v]).att.a[1][1]; assert.equal(a.indexOf(Math.max(...a)) === 3, ![9, 14].includes(v), `${s} ${v}: ${a}`); } });
