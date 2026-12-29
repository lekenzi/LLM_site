"""Every internal link and #anchor in dist/ must exist. Run after `npm run build`."""
import pathlib, re, sys, html
from urllib.parse import unquote
root = pathlib.Path(__file__).parent.parent / "dist"
pages = {p: p.read_text() for p in root.rglob("*.html")}
ids = {p: set(map(html.unescape, re.findall(r'\sid="([^"]+)"', t))) for p, t in pages.items()}
bad, n = [], 0
for p, t in pages.items():
    for h in re.findall(r'(?:href|src)="([^"]+)"', re.sub(r"<script.*?</script>", "", t, flags=re.S)):
        h = unquote(html.unescape(h))
        if re.match(r"(https?:|mailto:|data:)", h): continue
        n += 1
        path, _, a = h.partition("#")
        if path and not path.startswith("/LLM_site"): bad.append((p, h)); continue
        f = root / path.removeprefix("/LLM_site").lstrip("/") if path else p
        if f.is_dir(): f = f / "index.html"
        if not f.exists() or (a and f in ids and a not in ids[f]): bad.append((p, h))
for p, h in bad: print(p.relative_to(root), "->", h)
print(f"{n} internal links, {len(bad)} broken"); sys.exit(bool(bad))
