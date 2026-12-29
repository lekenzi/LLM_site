"""Convert the end-term LaTeX notes into exam pages. Usage: python3 scripts/tex2md.py <notes.tex>"""
import pathlib, re, sys
root = pathlib.Path(__file__).parent.parent
src = pathlib.Path(sys.argv[1]).read_text()
FIX = [("t 13, a 3, u 12", "t 14, a 3, u 12"), ("in your PYQ files", "in circulating answer files"), ("in your ten papers", "in the ten papers"), ("in your papers", "in past papers"), (" missing from your saved copy", " missing from the saved copy"), ("in the trainer (untick ``past-paper types only'')", "in the trainer"), ("As delivered (your notes folder)", "As delivered")]
for a, b in FIX:
    assert a in src, a
    src = src.replace(a, b)
VIZ = {"T01": "2-params", "T02": "1-encoder", "T03": "11-gqa", "T04": "2-norm", "T05": "6-viterbi", "T06": "6-wordpiece", "T07": "6-bpe", "T08": "4-sampling", "T09": "4-search", "T10": "1-attention", "T11": "7-masks", "T12": "10-sparse", "T13": "10-block", "T14": "12-offsets", "T15": "12-rope", "T16": "12-alibi", "T17": "8-chinchilla"}
have = set(re.findall(r"^  '([\w-]+)': \{", "\n".join(f.read_text() for f in (root / "src/viz").glob("ch*.ts")), re.M))
CH = dict(T01=2, T02=1, T03=11, T04=2, T05=6, T06=6, T07=6, T08=4, T09=4, T10=1, T11=2, T12=10, T13=10, T14=12, T15=12, T16=12, T17=8)
CC = {"C-ARCH": 2, "C-GPT": 3, "C-BERT": 5, "C-TOK": 6, "C-T5": 7, "C-DATA": 9, "C-EFF": 10, "C-INF": 11, "C-PE": 12, "C-SCALE": 8, "I01--I02": 13, "I03": 8, "I04": 15, "I05--I06": 13, "I07": 12, "I08": 16, "I09--I10": 14}

def arg(s, i):
    """s[i] == '{' -> (content, index after the closing brace)"""
    d = 0
    for j in range(i, len(s)):
        if s[j] == "\\": continue
        if s[j] == "{" and s[j-1] != "\\": d += 1
        if s[j] == "}" and s[j-1] != "\\":
            d -= 1
            if d == 0: return s[i+1:j], j + 1
    raise ValueError("unbalanced: " + s[i:i+80])

WRAP = {"textbf": ("<strong>", "</strong>"), "emph": ("<em>", "</em>"), "texttt": ("<code>", "</code>"), "ans": ('<b class="ans">', "</b>"), "pq": ('<b class="pq">', "</b>"), "text": ("", "")}
def inline(s):
    out, i = [], 0
    while i < len(s):
        c = s[i]
        if s.startswith("$$", i):
            j = s.index("$$", i + 2); out.append("\n\n$$\n" + s[i+2:j].strip() + "\n$$\n\n"); i = j + 2; continue
        if c == "$":
            j = i + 1
            while s[j] != "$" or s[j-1] == "\\": j += 1
            out.append("$" + re.sub(r"\s+", " ", s[i+1:j]) + "$"); i = j + 1; continue
        if s.startswith("\\begin{align*}", i):
            j = s.index("\\end{align*}", i); body = s[i+14:j].strip(); out.append("\n\n$$\n\\begin{aligned}\n" + body + "\n\\end{aligned}\n$$\n\n"); i = j + 12; continue
        if c == "\\":
            m = re.match(r"\\([A-Za-z]+)\*?", s[i:])
            if m:
                n, k = m[1], i + m.end()
                if n in WRAP and s[k:k+1] == "{":
                    b, k = arg(s, k); out.append(WRAP[n][0] + inline(b) + WRAP[n][1]); i = k; continue
                if n == "textcolor":
                    _, k = arg(s, k); b, k = arg(s, k); out.append('<span class="no">' + inline(b) + "</span>"); i = k; continue
                if n == "color": _, k = arg(s, k); i = k; continue
                if n == "tw": out.append("<code>&lt;/w&gt;</code>"); i = k; continue
                if n == "par": out.append("\n\n"); i = k; continue
                if n in ("quad", "qquad"): out.append(" "); i = k; continue
                if n in ("small", "footnotesize", "noindent"): i = k; continue
                if n == "ldots": out.append("…"); i = k; continue
                raise ValueError("unknown command " + n + ": " + s[i:i+80])
            n = s[i+1]
            if n == "\\":
                i += 2
                if s[i:i+1] == "[": i = s.index("]", i) + 1
                out.append("<br>\n"); continue
            out.append({" ": " ", ",": " "}.get(n, n)); i += 2; continue
        if c in "{}": i += 1; continue
        if c == "~": out.append(" "); i += 1; continue
        if s.startswith("``", i): out.append("“"); i += 2; continue
        if s.startswith("''", i): out.append("”"); i += 2; continue
        if s.startswith("--", i): out.append("–"); i += 2; continue
        out.append({"<": "&lt;", ">": "&gt;", "*": "\\*", "_": "\\_", "[": "\\[", "]": "\\]", "`": "‘"}.get(c, c)); i += 1
    return "".join(out)
def tidy(s): return re.sub(r"\n{3,}", "\n\n", re.sub(r"[ \t]+\n", "\n", re.sub(r"\n[ \t]+", "\n", s))).strip()
def items(b):
    b = re.sub(r"^\s*\[[^\]]*(?:\\\w+[^\]]*)?\]", "", b, count=1)
    b = re.sub(r"\\setcounter\{enumi\}\{\d+\}", "", b)
    return [x.strip() for x in b.split("\\item")[1:]]
def lists(b):
    b = re.sub(r"\\begin\{itemize\}(.*?)\\end\{itemize\}", lambda m: "\0" + "\1".join(items(m[1])) + "\0", b, flags=re.S)
    parts = b.split("\0"); out = []
    for i, p in enumerate(parts):
        if i % 2: out.append("\n".join("- " + re.sub(r"\s*\n\s*", " ", tidy(inline(x))) for x in p.split("\1")))
        elif p.strip(): out.append(tidy(inline(p)))
    return "\n\n".join(out)

ANS = {m[1]: tidy(inline(m[2])) for m in re.finditer(r"\\item \\textbf\{(P\d+)\} \(\w+\): (.*)", src)}
assert len(ANS) == 76, len(ANS)
BOX = {"idea": "idea", "formula": "formula", "pastpaper": "past", "twist": "twist", "trap": "trap", "facts": "facts", "practice": "practice"}
used = set(); pages = {}
def blocks(b):
    out, i = [], 0
    b = re.sub(r"\\begin\{center\}\\begin\{tikzpicture\}.*?\\end\{center\}", "", b, flags=re.S)
    b = re.sub(r"\\begin\{center\}.*?\\end\{center\}", "", b, flags=re.S)
    b = re.sub(r"\\part\{.*", "", b, flags=re.S)
    for m in re.finditer(r"\\begin\{(idea|formula|pastpaper|twist|trap|facts|practice)\}(\[[^\]]*\])?(.*?)\\end\{\1\}", b, re.S):
        gap = tidy(inline(b[i:m.start()])); i = m.end()
        if gap: out.append(gap)
        kind, title, body = m[1], (m[2] or "")[1:-1], m[3]
        if kind == "practice":
            ns = [int(x) + 1 for x in re.findall(r"\\setcounter\{enumi\}\{(\d+)\}", body)]
            its = items(re.search(r"\\begin\{enumerate\}(\[.*?\])?\s*(\\setcounter.*?)\\end\{enumerate\}", body, re.S)[2])
            assert len(ns) == len(its), (ns, len(its))
            out.append("## Practice\n\n" + "\n\n".join(f"**P{n}.** {tidy(inline(t))}\n\n:::answer[Answer]\n{ANS[f'P{n}']}\n:::" for n, t in zip(ns, its))); used.update(ns)
        else:
            t = f"[{title}]" if title and title != "Tested statements" else ""
            out.append(f":::{BOX[kind]}{t}\n{lists(body)}\n:::")
    gap = tidy(inline(b[i:]))
    if gap: out.append(gap)
    return "\n\n".join(out)
def page(slug, order, title, group, body, ch=None):
    title = title.replace("--", "–").replace("\\&", "&"); pages[slug] = f'---\norder: {order}\ntitle: "{title}"\ngroup: {group}\n' + (f"chapter: {ch}\n" if ch else "") + f"---\n{body}\n"

main = src[src.index("\\part{Exam question types"):src.index("\\section*{Answers to all practice")]
secs = re.split(r"^\\section\{", main, flags=re.M)[1:]
for o, s in enumerate(secs):
    title, k = arg("{" + s, 0); body = re.sub(r"^\\label\{.*?\}", "", s[k-1:])
    code = title.split(":")[0]; body = re.sub(r"\{\\small\\color\{mut\} (.*?)\}\s*\n", lambda m: "\n" + m[1] + "\n\n", body, count=1)
    g, ch = ("Numerical types", CH[code]) if code[0] == "T" else ("Concept types", CC[code]) if code[0] == "C" else ("Not examined yet", CC[code])
    v = VIZ.get(code); md = blocks(body)
    if v in have:
        cut = md.find(":::past"); md = md[:cut] + f"::viz{{name={v}}}\n\n" + md[cut:]
    page(code.lower().replace("--", "-"), 10 + o, title, g, md, ch)
assert used == set(range(1, 77)), set(range(1, 77)) - used

def rows(b): return [[tidy(inline(c)).replace("\n", " ") for c in re.split(r"(?<!\\)&", r)] for r in re.split(r"\\\\(?:\[.*?\])?|\\midrule|\\toprule|\\bottomrule|\\endhead", b) if r.strip()]
warn = re.search(r"\\begin\{warn\}\[.*?\]\s*\\begin\{tabularx\}\{\\linewidth\}\{@\{\}lX@\{\}\}(.*?)\\end\{tabularx\}", src, re.S)[1]
page("disputed-keys", 2, "Disputed answer keys", "Start here", "These published keys do not survive recomputation. Learn the corrected answers.\n\n" + "\n\n".join(f"**{re.sub('<.*?>', '', a)}.** {b}" for a, b in rows(warn)))
conv = re.search(r"\\begin\{facts\}\[Unit and wording.*?\](.*?)\\end\{facts\}", src, re.S)[1]
page("conventions", 3, "Conventions the keys reveal", "Start here", lists(conv))
look = src[src.index("\\section*{What the paper looks like}"):src.index("\\tableofcontents")]
look = re.sub(r"\\section\*\{.*?\}|\\addcontentsline\{.*?\}\{.*?\}\{.*?\}", "", look)
page("the-paper", 1, "What the paper looks like", "Start here", lists(look))
lt = re.search(r"\\begin\{longtable\}\{.*?\}rr@\{\}\}(.*?)\\end\{longtable\}", src, re.S)[1]
R = rows(lt); cap = re.search(r"\{\\footnotesize (.*?)\}\\par", src, re.S)[1]
tb = "| " + " | ".join(R[0]) + " |\n|" + "---|" * len(R[0]) + "\n" + "\n".join("| " + " | ".join(r) + " |" for r in R[1:])
page("blueprint", 4, "Blueprint: every question of every paper", "Start here", tidy(inline(cap)) + "\n\n" + tb)
out = root / "src/content/exam"
for f in out.glob("*.md"): f.unlink()
for k, v in pages.items(): (out / f"{k}.md").write_text(v)
print(len(pages), "pages;", len(R) - 1, "blueprint rows; practice", len(used))
