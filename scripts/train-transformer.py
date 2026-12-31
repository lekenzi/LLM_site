"""Trains the tiny transformer that the films in chapters 1 and 2 show, and writes src/lib/tiny-weights.ts.
uv run --no-project --with numpy scripts/train-transformer.py
One encoder layer, one decoder layer, 2 heads, 16 features, layer norm after each sub-layer (as in the lecture).
Task: translate short romanised Hindi sentences. 'kal' means yesterday or tomorrow, and only the verb tells which.
Several seeds were tried; the one whose attention is easiest to read was kept (all of them translate correctly).
"""
import numpy as np, json, itertools, sys
D, H, F = 16, 2, 32
SRC = ['main', 'tum', 'woh', 'kal', 'ghar', 'school', 'bazaar', 'gaya', 'gaye', 'jaunga', 'jaoge', 'jaayega', 'aaya', 'aaye', 'aaunga', 'aaoge', 'aayega']
TGT = ['<start>', 'I', 'you', 'he', 'went', 'came', 'will', 'go', 'come', 'home', 'to', 'school', 'market', 'yesterday', 'tomorrow', '<stop>']
PAST = [['gaya', 'gaye', 'gaya'], ['aaya', 'aaye', 'aaya']]; FUT = [['jaunga', 'jaoge', 'jaayega'], ['aaunga', 'aaoge', 'aayega']]
rows = []
for s, o, v, past, k in itertools.product(range(3), range(3), range(2), (1, 0), (1, 0)):
    src = [SRC[s]] + ['kal'] * k + [SRC[4 + o]] + [(PAST if past else FUT)[v][s]]
    tgt = ['<start>', TGT[1 + s]] + ([['went'], ['came']][v] if past else ['will', ['go', 'come'][v]]) + [['home'], ['to', 'school'], ['to', 'market']][o] + (['yesterday' if past else 'tomorrow'] if k else []) + ['<stop>']
    rows.append(([SRC.index(w) for w in src], [TGT.index(w) for w in tgt]))
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 20
r = np.random.default_rng(100); order = r.permutation(len(rows)); test = [rows[i] for i in order[:12]]; train = [rows[i] for i in order[12:]]; r = np.random.default_rng(SEED)

class T:                                   # a small reverse-mode autograd
    def __init__(s, v, par=(), back=None): s.v, s.par, s.back, s.g = np.asarray(v, float), par, back, 0
    def grad(s):
        seen, out = set(), []
        def go(t):
            if id(t) in seen: return
            seen.add(id(t)); [go(p) for p in t.par]; out.append(t)
        go(s); [setattr(t, 'g', np.zeros_like(t.v)) for t in out]; s.g = np.ones_like(s.v)
        for t in reversed(out):
            if t.back: t.back(t.g)
def fit(g, shape):
    while g.ndim > len(shape): g = g.sum(0)
    for i, n in enumerate(shape):
        if n == 1 and g.shape[i] != 1: g = g.sum(i, keepdims=True)
    return g
def acc(t, g): t.g = t.g + fit(g, t.v.shape)
def add(a, b): return T(a.v + b.v, (a, b), lambda g: (acc(a, g), acc(b, g)))
def mul(a, b): return T(a.v * b.v, (a, b), lambda g: (acc(a, g * b.v), acc(b, g * a.v)))
def mat(a, b): return T(a.v @ b.v, (a, b), lambda g: (acc(a, g @ np.swapaxes(b.v, -1, -2)), acc(b, np.swapaxes(a.v, -1, -2) @ g)))
def relu(a): return T(np.maximum(a.v, 0), (a,), lambda g: acc(a, g * (a.v > 0)))
def take(a, i): 
    def back(g): z = np.zeros_like(a.v); np.add.at(z, i, g); acc(a, z)
    return T(a.v[i], (a,), back)
def resh(a, s): return T(a.v.reshape(s), (a,), lambda g: acc(a, g.reshape(a.v.shape)))
def swap(a, i, j): return T(np.swapaxes(a.v, i, j), (a,), lambda g: acc(a, np.swapaxes(g, i, j)))
def soft(a):
    e = np.exp(a.v - a.v.max(-1, keepdims=True)); p = e / e.sum(-1, keepdims=True)
    return T(p, (a,), lambda g: acc(a, p * (g - (g * p).sum(-1, keepdims=True))))
def norm(a, eps=1e-5):
    m = a.v.mean(-1, keepdims=True); sd = np.sqrt(a.v.var(-1, keepdims=True) + eps); z = (a.v - m) / sd
    return T(z, (a,), lambda g: acc(a, (g - g.mean(-1, keepdims=True) - z * (g * z).mean(-1, keepdims=True)) / sd))
def ce(a, y):
    e = np.exp(a.v - a.v.max(-1, keepdims=True)); p = e / e.sum(-1, keepdims=True); I = np.indices(y.shape); n = y.size
    q = p.copy(); q[(*I, y)] -= 1
    return T(-np.log(p[(*I, y)]).mean(), (a,), lambda g: acc(a, g * q / n))
pe = np.array([[np.cos(p / 10000 ** (2 * (k // 2) / D)) if k % 2 else np.sin(p / 10000 ** (2 * (k // 2) / D)) for k in range(D)] for p in range(10)])
P = {}
def par(n, *s, sc=None): P[n] = T(r.normal(0, sc or 1 / np.sqrt(s[0]), s))
par('src', len(SRC), D, sc=.5); par('tgt', len(TGT), D, sc=.5); par('out', D, len(TGT))
for b in ('enc', 'self', 'cross'): [par(f'{b}{m}', D, D) for m in 'QKVO']
for b in ('eff', 'dff'): par(b + '1', D, F); P[b + 'b'] = T(np.zeros(F)); par(b + '2', F, D); P[b + 'c'] = T(np.zeros(D))
for i in range(5): P[f'g{i}'] = T(np.ones(D)); P[f'n{i}'] = T(np.zeros(D))
def attend(n, x, m, mask=None):
    B, t, u = x.v.shape[0], x.v.shape[1], m.v.shape[1]
    sp = lambda a, k: swap(resh(a, (B, k, H, D // H)), 1, 2)
    q, k, v = sp(mat(x, P[n + 'Q']), t), sp(mat(m, P[n + 'K']), u), sp(mat(m, P[n + 'V']), u)
    s = mul(mat(q, swap(k, 2, 3)), T(1 / np.sqrt(D / H)))
    if mask is not None: s = add(s, T(mask))
    A = soft(s); LAST[n] = A.v
    return mat(resh(swap(mat(A, v), 1, 2), (B, t, D)), P[n + 'O'])
def ln(i, a): return add(mul(norm(a), P[f'g{i}']), P[f'n{i}'])
def ffn(n, x): return add(mat(relu(add(mat(x, P[n + '1']), P[n + 'b'])), P[n + '2']), P[n + 'c'])
def logits(X, Y):
    e = add(take(P['src'], X), T(pe[:X.shape[1]])); e = ln(0, add(e, attend('enc', e, e))); e = ln(1, add(e, ffn('eff', e)))
    d = add(take(P['tgt'], Y), T(pe[:Y.shape[1]])); n = Y.shape[1]
    d = ln(2, add(d, attend('self', d, d, np.triu(np.full((n, n), -1e9), 1)))); d = ln(3, add(d, attend('cross', d, e))); d = ln(4, add(d, ffn('dff', d)))
    return mat(d, P['out'])
LAST = {}
def SHOW():
    logits(np.array([[0, 3, 4, 7]]), np.array([[0, 1, 4, 9, 13]])); a = LAST['enc'][0]; d, c = LAST['self'][0], LAST['cross'][0]; return 'kal->verb %s  self yesterday<-went %s  cross yesterday->(kal, verb) %s went->verb %s home->ghar %s' % (a[:, 1, 3].round(2), d[:, 3, 2].round(2), c[:, 3][:, [1, 3]].round(2).tolist(), c[:, 1, 3].round(2), c[:, 2, 2].round(2))
groups = lambda rs: [(np.array([a for a, b in rs if (len(a), len(b)) == n]), np.array([b for a, b in rs if (len(a), len(b)) == n])) for n in sorted({(len(a), len(b)) for a, b in rs})]
def right(rs):
    ok = 0
    for a, b in rs:
        y = [0]
        while y[-1] != 15 and len(y) < 9: y.append(int(logits(np.array([a]), np.array([y])).v[0, -1].argmax()))
        ok += y == b
    return ok
WD = 0
m = {k: 0 for k in P}; v = {k: 0 for k in P}; t = 0; hist = []
for epoch in range(300):
    for X, Y in groups(train):
        L = ce(logits(X, Y[:, :-1]), Y[:, 1:]); L.grad(); t += 1; lr = .012 * min(t ** -.5, t * 60 ** -1.5) * 60 ** .5 * max(.02, 1 - epoch / 300)
        for k, p in P.items():
            g = p.g + WD * p.v * (p.v.ndim > 1); m[k] = .9 * m[k] + .1 * g; v[k] = .99 * v[k] + .01 * g * g
            p.v = p.v - lr * (m[k] / (1 - .9 ** t)) / (np.sqrt(v[k] / (1 - .99 ** t)) + 1e-8)
    hist.append(float(L.v))
    if epoch % 100 == 99 and len(sys.argv) < 3: print(epoch + 1, round(hist[-1], 4), right(train), '/', len(train), right(test), '/', len(test))
for p in P.values(): p.v = np.round(p.v, 2)
a, b = right(train), right(test)
print('seed', SEED, 'rounded', a, b, SHOW()); assert a == len(train) and b == len(test)
X, Y = np.array([test[0][0]]), np.array([test[0][1][:-1]]); chk = logits(X, Y).v[0, -1].round(4).tolist()
if len(sys.argv) > 2: sys.exit()
open('src/lib/tiny-weights.ts', 'w').write('/** Written by scripts/train-transformer.py. Do not edit. */\nexport const SRC_WORDS = %s, TGT_WORDS = %s;\nexport const HELD_OUT: [number[], number[]][] = %s;\nexport const CHECK = %s;\nexport const TINY: Record<string, any> = %s;\n' % (
    json.dumps(SRC), json.dumps(TGT), json.dumps([[a, b] for a, b in test]), json.dumps({'x': X[0].tolist(), 'y': Y[0].tolist(), 'z': chk}), json.dumps({k: p.v.tolist() for k, p in P.items()}, separators=(',', ':'))))
