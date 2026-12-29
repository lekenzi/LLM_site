import { defaults, ease, esc, type Viz } from './kit';
const packs = import.meta.glob<{ default: Record<string, Viz> }>('./ch*.ts');
let index: Promise<Record<string, Viz>> | undefined;
const load = (name: string) => { const own = packs[`./ch${name.split('-')[0]}.ts`]; return own ? own().then((m) => m.default) : (index ??= Promise.resolve({} as Record<string, Viz>)); };
const still = matchMedia('(prefers-reduced-motion: reduce)');
let uid = 0;

export function mount(el: HTMLElement, z: Viz) {
  const s = defaults(z), id = 'v' + ++uid;
  let step = z.start ?? 0, t = 1, playing = false, raf = 0, last = 0;
  const n = () => Math.max(1, z.steps?.(s) ?? 1), many = !!z.steps;
  el.innerHTML = `<h4>${esc(z.title)}</h4>${z.controls ? `<form class="ctl">${z.controls.map((c) => {
    const i = `${id}-${c.k}`;
    if (c.type === 'range') return `<label for="${i}">${esc(c.label)} <output>${esc(c.f ? c.f(c.v) : c.v)}</output><input id="${i}" name="${c.k}" type="range" min="${c.min}" max="${c.max}" step="${c.step ?? 1}" value="${c.v}"></label>`;
    if (c.type === 'select') return `<label for="${i}">${esc(c.label)}<select id="${i}" name="${c.k}">${c.opts.map(([v, l]) => `<option value="${esc(v)}"${v === c.v ? ' selected' : ''}>${esc(l)}</option>`).join('')}</select></label>`;
    if (c.type === 'check') return `<label class="chk" for="${i}"><input id="${i}" name="${c.k}" type="checkbox"${c.v ? ' checked' : ''}> ${esc(c.label)}</label>`;
    return `<label class="${c.wide ? 'wide' : ''}" for="${i}">${esc(c.label)}<input id="${i}" name="${c.k}" type="text" value="${esc(c.v)}" autocomplete="off" spellcheck="false"></label>`;
  }).join('')}</form>` : ''}<div class="stage" tabindex="0" role="group" aria-label="${esc(z.title)}"></div><p class="say"${many ? ' aria-live="polite"' : ''}></p>${many ? `<div class="bar"><button data-a="play">Play</button><button data-a="back">Back</button><button data-a="next">Next</button><button data-a="reset">Reset</button><input type="range" min="0" value="0" aria-label="Step"><output></output></div>` : ''}`;
  const stage = el.querySelector<HTMLElement>('.stage')!, say = el.querySelector<HTMLElement>('.say')!, bar = el.querySelector('.bar');
  const draw = () => {
    step = Math.min(step, n() - 1);
    try { stage.innerHTML = z.draw(s, step, ease(t)); } catch (e) { console.error(z.title, e); stage.innerHTML = '<p>That input can’t be drawn. Change it, or press Reset.</p>'; }
    const line = z.say?.(s, step) ?? ''; if (say.textContent !== line) say.textContent = line; say.hidden = !line;
    if (bar) { const r = bar.querySelector('input')!; r.max = String(n() - 1); r.value = String(step); bar.querySelector('output')!.textContent = `${step + 1} / ${n()}`; bar.querySelector('[data-a=play]')!.textContent = playing ? 'Pause' : 'Play'; }
  };
  const tick = (now: number) => {
    if (!el.isConnected) return; t = Math.min(1, t + (now - last) / ((z.ms ?? 900) * 0.62)); last = now; hold = t < 1 ? 0 : hold + 1; draw();
    if (t < 1) raf = requestAnimationFrame(tick);
    else if (playing) { if (step < n() - 1) wait = window.setTimeout(() => go(step + 1), (z.ms ?? 900) * (still.matches ? 1 : 0.38)); else { playing = false; draw(); } }
  };
  let wait = 0, hold = 0;
  const go = (k: number, anim = true) => { clearTimeout(wait); cancelAnimationFrame(raf); step = Math.max(0, Math.min(n() - 1, k)); t = anim && !still.matches ? 0 : 1; last = performance.now(); draw(); raf = requestAnimationFrame(tick); };
  const pause = () => { playing = false; clearTimeout(wait); };
  bar?.addEventListener('click', (e) => { const a = (e.target as HTMLElement).dataset.a; if (!a) return; if (a === 'play') { if (playing) { pause(); draw(); } else { playing = true; go(step >= n() - 1 ? 0 : step + 1); } } else { pause(); if (a === 'reset') { Object.assign(s, defaults(z)); el.querySelector('form')?.reset(); outs(); go(z.start ?? 0, false); } else go(step + (a === 'next' ? 1 : -1), a === 'next'); } });
  bar?.querySelector('input')!.addEventListener('input', (e) => { pause(); go(+(e.target as HTMLInputElement).value, false); });
  const outs = () => z.controls?.forEach((c) => { if (c.type === 'range') el.querySelector(`#${id}-${c.k}`)!.closest('label')!.querySelector('output')!.textContent = String(c.f ? c.f(s[c.k]) : s[c.k]); });
  const form = el.querySelector('form');
  form?.addEventListener('submit', (e) => e.preventDefault());
  form?.addEventListener('input', (e) => { const i = e.target as HTMLInputElement, c = z.controls!.find((c) => c.k === i.name)!; s[c.k] = c.type === 'range' ? +i.value : c.type === 'check' ? i.checked : i.value; outs(); pause(); t = 1; draw(); });
  if (z.drag) { let on = false; const mv = (e: PointerEvent, first: boolean) => { const v = stage.querySelector('svg'); if (!v) return; const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(v.getScreenCTM()!.inverse()); z.drag!(s, p.x, p.y, first); draw(); }; stage.classList.add('drag'); stage.addEventListener('pointerdown', (e) => { on = true; stage.setPointerCapture(e.pointerId); mv(e, true); }); stage.addEventListener('pointermove', (e) => on && mv(e, false)); for (const x of ['pointerup', 'pointercancel']) stage.addEventListener(x, () => (on = false)); }
  draw();
}
const io = new IntersectionObserver((es) => es.forEach((e) => { if (!e.isIntersecting) return; io.unobserve(e.target); const el = e.target as HTMLElement, name = el.dataset.viz!; load(name).then((p: Record<string, Viz>) => { if (!p[name]) throw new Error('No animation ' + name); mount(el, p[name]); }).catch((err) => { console.error(err); el.innerHTML = '<p class="viz-wait">This animation failed to load. Reload the page to try again.</p>'; }); }), { rootMargin: '600px' });
document.querySelectorAll('.viz').forEach((e) => io.observe(e));
