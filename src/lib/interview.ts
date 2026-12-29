import { md as html } from './md';
export type Q = { id: string; ch: number; q: string; plain: string; level: string; kind: string; short: string; deep: string; next: string; wrong: string };
const raw = import.meta.glob<string>('../content/interview/*.md', { query: '?raw', import: 'default', eager: true });
const LEVELS = ['Core', 'Deep', 'Expert'], KINDS = ['Explain', 'Derive', 'Compare', 'Estimate', 'Debug', 'Code'];
let cache: Promise<Q[]> | undefined;
export const questions = () => (cache ??= build());
async function build() {
  const out: Q[] = [];
  for (const [file, src] of Object.entries(raw).sort()) {
    const ch = +file.match(/(\d+)\.md$/)![1];
    for (const [i, part] of src.split(/^## /m).slice(1).entries()) {
      const [, title, level, kind] = part.match(/^(.*) \{(\w+), (\w+)\}\s*$/m) ?? [];
      if (!LEVELS.includes(level) || !KINDS.includes(kind)) throw new Error(`${file}: bad heading in question ${i + 1}: ${part.slice(0, 80)}`);
      const sec = (k: string) => { const m = part.match(new RegExp(`^@${k}\\s+([\\s\\S]*?)(?=^@\\w+\\s|(?![\\s\\S]))`, 'm')); if (!m) throw new Error(`${file}: @${k} missing in "${title}"`); return m[1].trim(); };
      out.push({ id: `q${ch}-${i + 1}`, ch, level, kind, plain: title.replace(/[$\\{}]/g, ''), q: (await html(title)).replace(/^<p>|<\/p>\s*$/g, ''), short: await html(sec('short')), deep: await html(sec('deep')), next: await html(sec('next')), wrong: await html(sec('wrong')) });
    }
  }
  return out;
}
