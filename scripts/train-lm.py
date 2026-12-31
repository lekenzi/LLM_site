"""Trains the tiny GPT and the tiny BERT that the films open up, and writes src/lib/lm-gpt.ts and src/lib/lm-bert.ts.
uv run --no-project --with torch --with numpy scripts/train-lm.py
Both: 2 blocks, 2 heads, 16 features, layer norm after each sub-layer, GELU, learned positions, output tied to the token table.
Language: "the cat avoided the road because it was tired . what was tired ? the cat". The last word depends on what "it" was.
"""
import json, itertools, torch, torch.nn.functional as F
torch.set_num_threads(4)
D, H, FF, L = 16, 2, 32, 2
V = ['<s>', 'the', 'cat', 'dog', 'horse', 'avoided', 'left', 'crossed', 'road', 'river', 'bridge', 'because', 'it', 'was', 'tired', 'hungry', 'scared', 'wet', 'wide', 'broken', '.', 'what', '?', '<e>', '[CLS]', '[SEP]', '[MASK]']
I = {w: i for i, w in enumerate(V)}
A, B, C = dict(cat=.5, dog=.3, horse=.2), dict(avoided=.5, left=.3, crossed=.2), dict(road=.5, river=.3, bridge=.2)
R = dict(tired=.28, hungry=.14, scared=.08, wet=.25, wide=.15, broken=.10)
ALL = []
for a, b, c, r in itertools.product(A, B, C, R):
    who = a if r in ('tired', 'hungry', 'scared') else c
    ALL.append((f'the {a} {b} the {c} because it was {r} .', f'what was {r} ? the {who}', A[a] * B[b] * C[c] * R[r], who == a))
g = torch.Generator().manual_seed(4); order = torch.randperm(len(ALL), generator=g).tolist()
TEST, TRAIN = [ALL[i] for i in order[:30]], [ALL[i] for i in order[30:]]
W = torch.tensor([t[2] for t in TRAIN]); W /= W.sum()
ids = lambda s: [I[w] for w in s.split()]
class LM(torch.nn.Module):
    def __init__(s, causal):
        super().__init__(); n = lambda *q, sc=1.: torch.nn.Parameter(torch.randn(*q) * sc); s.causal = causal
        s.P = torch.nn.ParameterDict({'tok': n(len(V), D, sc=.3), 'pos': n(20, D, sc=.1)})
        for l in range(L):
            for m in 'QKVO': s.P[f'{m}{l}'] = n(D, D, sc=.25)
            s.P[f'f{l}'] = n(D, FF, sc=.25); s.P[f'fb{l}'] = torch.nn.Parameter(torch.zeros(FF)); s.P[f'h{l}'] = n(FF, D, sc=.18); s.P[f'hb{l}'] = torch.nn.Parameter(torch.zeros(D))
            for k in 'ab': s.P[f'g{k}{l}'] = torch.nn.Parameter(torch.ones(D)); s.P[f'n{k}{l}'] = torch.nn.Parameter(torch.zeros(D))
    def body(s, x):
        P, (N, T) = s.P, x.shape; h = P['tok'][x] + P['pos'][:T]
        for l in range(L):
            q, k, v = [(h @ P[f'{m}{l}']).view(N, T, H, D // H).transpose(1, 2) for m in 'QKV']
            a = q @ k.transpose(2, 3) / (D // H) ** .5
            if s.causal: a = a + torch.triu(torch.full((T, T), float('-inf')), 1)
            z = (a.softmax(-1) @ v).transpose(1, 2).reshape(N, T, D) @ P[f'O{l}']
            h = F.layer_norm(h + z, (D,)) * P[f'ga{l}'] + P[f'na{l}']
            h = F.layer_norm(h + F.gelu(h @ P[f'f{l}'] + P[f'fb{l}'], approximate='tanh') @ P[f'h{l}'] + P[f'hb{l}'], (D,)) * P[f'gb{l}'] + P[f'nb{l}']
        return h
    def forward(s, x): return s.body(x) @ s.P['tok'].T
    def round(s):
        with torch.no_grad(): [p.copy_((p * 100).round() / 100) for p in s.P.values()]
    def dump(s): return {k: [[round(v, 2) for v in r] if isinstance(r, list) else round(r, 2) for r in p.detach().tolist()] for k, p in s.P.items()}
def fit(m, params, steps, lr, loss, at=()):
    o = torch.optim.AdamW(params, lr=lr, weight_decay=.01); out = []
    for t in range(steps + 1):
        l = loss()
        if t in at or t == steps: out.append((t, m, float(l)))
        yield t, float(l)
        o.param_groups[0]['lr'] = lr * min(1, (t + 1) / 50) * max(.02, 1 - t / steps); o.zero_grad(); l.backward(); o.step()
# ---------------- GPT
torch.manual_seed(3); gpt = LM(True)
S = lambda t: ids('<s> ' + t[0] + ' ' + t[1] + ' <e>')
X, XT = torch.tensor([S(t) for t in TRAIN]), torch.tensor([S(t) for t in TEST])
def gl(x): return F.cross_entropy(gpt(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten())
def write(prompt, n=17):
    y = ids(prompt)
    while len(y) < n + 1 and y[-1] != I['<e>']: y.append(int(gpt(torch.tensor([y]))[0, -1, :24].argmax()))
    return ' '.join(V[i] for i in y[1:])
def ans(): return int((gpt(XT[:, :-1])[:, 15].argmax(-1) == XT[:, 16]).sum())
hist, snaps, SN = [], [], (0, 20, 60, 150, 400, 800)
for t, l in fit(gpt, gpt.parameters(), 800, .012, lambda: gl(X[torch.multinomial(W, 64, True)])):
    if t % 5 == 0 and t <= 100 or t % 10 == 0: hist.append([t, round(l, 3)])
    if t in SN: snaps.append({'t': t, 'loss': round(float(gl(XT)), 3), 'text': write('<s> the dog'), 'right': ans()})
gpt.round(); print('gpt', hist[-1], 'held-out answers', ans(), '/ 30'); [print(s) for s in snaps]
x = XT[:1, :-1]; chkg = {'x': x[0].tolist(), 'z': [round(v, 3) for v in gpt(x)[0, -1].tolist()]}
bi = torch.zeros(24, 24)
for p, r in zip(W.tolist(), X.tolist()):
    for a, b in zip(r, r[1:]): bi[a, b] += p
bi = bi / bi.sum(1, keepdim=True).clamp(min=1e-9)
json_ = lambda o: json.dumps(o, separators=(',', ':'))
open('src/lib/lm-gpt.ts', 'w').write('/** Written by scripts/train-lm.py. Do not edit. */\nexport const VOCAB: string[] = %s;\nexport const HELD: string[] = %s;\nexport const HIST: [number, number][] = %s;\nexport const SNAPS: { t: number; loss: number; text: string; right: number }[] = %s;\nexport const CHECK = %s;\n/** next word given only the last one, counted in the training text */\nexport const BIGRAM: number[][] = %s;\nexport const GPT: Record<string, any> = %s;\n' % (json_(V), json_([t[0] + ' ' + t[1] for t in TEST]), json_(hist), json_(snaps), json_(chkg), json_([[round(v, 3) for v in r] for r in bi.tolist()]), json_(gpt.dump())))
# ---------------- BERT
torch.manual_seed(1); bert = LM(False)
P2 = lambda t: ids('[CLS] ' + t[0] + ' [SEP] ' + t[1] + ' [SEP]')
Y, YT = torch.tensor([P2(t) for t in TRAIN]), torch.tensor([P2(t) for t in TEST])
word = lambda x: x < 24
def hide(x, p=.2):
    pick = (torch.rand(x.shape) < p) & word(x); r = torch.rand(x.shape); y = x.clone()
    y[pick & (r < .8)] = I['[MASK]']; q = pick & (r >= .8) & (r < .9); y[q] = torch.randint(1, 23, (int(q.sum()),)); return y, pick
def bl():
    x = Y[torch.multinomial(W, 96, True)]
    if torch.rand(1) < .35: x = x[:, :12]
    y, m = hide(x); return F.cross_entropy(bert(y)[m], x[m]) if m.any() else bert(y).sum() * 0
for t, l in fit(bert, bert.parameters(), 5000, .01, bl): pass
bert.round()
def filled(pos): z = YT.clone(); z[:, pos] = I['[MASK]']; return int((bert(z)[:, pos].argmax(-1) == YT[:, pos]).sum())
print('bert loss', round(l, 3), 'held-out: animal', filled(2), 'place', filled(5), 'reason', filled(9), 'answer', filled(17), '/ 30')
z = YT[:1].clone(); z[0, 9] = I['[MASK]']; chkb = {'x': z[0].tolist(), 'z': [round(v, 3) for v in bert(z)[0, 9].tolist()]}
base = {k: p.detach().clone() for k, p in bert.P.items()}
def restore():
    with torch.no_grad(): [p.copy_(base[k]) for k, p in bert.P.items()]
# task 1: is "it" the animal or the place? only 16 labelled sentences, and none of them contains 'scared' or 'broken'. Tested on sentences with those two words
lab = lambda ts: (torch.tensor([ids('[CLS] ' + t[0] + ' [SEP]') for t in ts]), torch.tensor([0 if t[3] else 1 for t in ts]))
new = lambda t: 'scared' in t[0] or 'broken' in t[0]
pool_a, pool_p = [[t for t in TRAIN if not new(t) and t[3] == z] for z in (True, False)]; xb, yb = lab([t for t in TEST + TRAIN if new(t)]); curves = {}
def tune(full, scratch=False, seed=5):
    torch.manual_seed(seed); restore(); k = torch.randperm(len(pool_a), generator=torch.Generator().manual_seed(seed)).tolist(); j = torch.randperm(len(pool_p), generator=torch.Generator().manual_seed(seed + 50)).tolist()
    xa, ya = lab([pool_a[i] for i in k[:8]] + [pool_p[i] for i in j[:8]])
    if scratch:
        with torch.no_grad(): [p.copy_(q) for p, q in zip(bert.P.values(), LM(False).P.values())]
    w = torch.nn.Parameter(torch.randn(D, 2) * .02); b = torch.nn.Parameter(torch.zeros(2)); c = []
    f = lambda x: bert.body(x)[:, 0] @ w + b
    for t, l in fit(bert, [w, b] + (list(bert.parameters()) if full else []), 120, .01 if full else .05, lambda: F.cross_entropy(f(xa), ya)):
        if t % 4 == 0: c.append(float((f(xb).argmax(-1) == yb).float().mean()))
    return w, b, c, f
for n, a in dict(frozen=(False,), scratch=(True, True), tuned=(True,)).items():
    R_ = [tune(*a, seed=q) if len(a) == 2 else tune(a[0], False, q) for q in range(10)]; curves[n] = [round(sum(r[2][i] for r in R_) / 10, 3) for i in range(31)]; print(n, curves[n][::6], 'last, per run', [round(r[2][-1], 2) for r in R_])
w, b, _, f = tune(True, False, 0)
bert.round(); w.data = (w.data * 100).round() / 100; b.data = (b.data * 100).round() / 100; print('cls after rounding', float((f(xb).argmax(-1) == yb).float().mean()))
CLS = {**bert.dump(), 'W': w.tolist(), 'b': b.tolist()}
# task 2: point to the answer inside the sentence
q = lambda ts: (torch.tensor([ids('[CLS] what was ' + t[0].split()[-2] + ' ? [SEP] ' + t[0] + ' [SEP]') for t in ts]), torch.tensor([6 if t[3] else 9 for t in ts]))
(xa, ya), (xb, yb) = q(TRAIN[:48]), q(TEST + TRAIN[48:]); restore(); torch.manual_seed(2); se = torch.nn.Parameter(torch.randn(D, 2) * .02)
def ql(x, y): z = bert.body(x) @ se; return F.cross_entropy(z[..., 0], y) + F.cross_entropy(z[..., 1], y + 1)
for t, l in fit(bert, [se, *bert.parameters()], 300, .008, lambda: ql(xa, ya)): pass
bert.round(); se.data = (se.data * 100).round() / 100; z = bert.body(xb) @ se; print('qa', float(((z[..., 0].argmax(-1) == yb) & (z[..., 1].argmax(-1) == yb + 1)).float().mean()), 'of', len(yb))
QA = {**bert.dump(), 'S': se[:, 0].tolist(), 'E': se[:, 1].tolist()}
r2 = lambda o: {k: ([[round(v, 2) for v in r] if isinstance(r, list) else round(r, 2) for r in p]) for k, p in o.items()}
restore()
open('src/lib/lm-bert.ts', 'w').write('/** Written by scripts/train-lm.py. Do not edit. */\nexport const CHECK = %s;\n/** mean of 10 runs: share of 54 test sentences answered correctly, every 4 steps. Trained on 16 labelled ones without the words scared and broken; every test sentence has one of them */\nexport const CURVES: Record<string, number[]> = %s;\nexport const BERT: Record<string, any> = %s;\nexport const CLS: Record<string, any> = %s;\nexport const QA: Record<string, any> = %s;\n' % (json_(chkb), json_(curves), json_(bert.dump()), json_(r2(CLS)), json_(r2(QA))))
