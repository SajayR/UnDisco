(() => {
  const $ = s => document.querySelector(s), $$ = s => [...document.querySelectorAll(s)];
  const D = Disco, data = JSON.parse($('#data').textContent), F = data.fleet, net = D.makeNet(D.f32(data.weights));
  const calm = matchMedia('(prefers-reduced-motion: reduce)');
  const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
  const lin = (a, b, n) => Array.from({ length: n }, (_, i) => a + (b - a) * i / (n - 1));
  const range = n => Array.from({ length: n }, (_, i) => i);
  const minus = s => s.replace('-', '\u2212');
  const num = (x, d = 1) => minus((Math.abs(x) < 0.5 * 10 ** -d ? 0 : x).toFixed(d));
  const sgn = (x, d = 1) => (x >= 0.5 * 10 ** -d ? '+' : '') + num(x, d);
  const pct = (x, d = x < 0.0995 ? 1 : 0) => (100 * x).toFixed(d) + '%';
  const int = x => Math.round(x).toLocaleString('en');

  const el = (tag, at = {}, ...kids) => {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(at)) k === 'text' ? e.textContent = v : k in e && k !== 'list' && typeof v !== 'string' ? e[k] = v : e.setAttribute(k, v);
    e.append(...kids.filter(x => x != null));
    return e;
  };
  const sv = (tag, at = {}, ...kids) => {
    const e = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [k, v] of Object.entries(at)) k === 'text' ? e.textContent = v : e.setAttribute(k, v);
    e.append(...kids);
    return e;
  };
  const set = (e, at) => { for (const [k, v] of Object.entries(at)) e.setAttribute(k, v); };
  const once = f => { let on = false; return () => { if (!on) { on = true; requestAnimationFrame(() => { on = false; f(); }); } }; };
  const rich = (e, s) => {
    e.textContent = '';
    s.split(/(\*[^*]+\*|_[^_]+_)/).forEach(x => e.append(x[0] === '*' ? el('b', { text: x.slice(1, -1) }) : x[0] === '_' ? el('i', { text: x.slice(1, -1) }) : x));
  };
  const radios = (box, name, items, pick, chosen = 0) => {
    box.querySelector('.row')?.remove();
    const row = el('div', { class: 'row' });
    items.forEach((it, i) => {
      const inp = el('input', { type: 'radio', name, value: String(i) });
      inp.checked = i === chosen;
      inp.addEventListener('change', () => pick(i));
      row.append(el('label', { class: box.classList.contains('chips') ? 'chip' : '' }, inp, el('span', { text: it[0] }, it[1] ? el('small', { text: it[1] }) : null)));
    });
    box.append(row);
  };

  // ---------------------------------------------------------------- theme, tooltip, sliders
  const theme = $('#theme'), themeLbl = $('#theme-lbl');
  const dark = () => (document.documentElement.dataset.theme || (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light')) === 'dark';
  const nameTheme = () => { const isD = dark(); theme.dataset.mode = isD ? 'dark' : 'light'; themeLbl.textContent = isD ? 'Light mode' : 'Dark mode'; theme.setAttribute('aria-label', isD ? 'Switch to light mode' : 'Switch to dark mode'); };
  theme.addEventListener('click', () => { document.documentElement.dataset.theme = dark() ? 'light' : 'dark'; nameTheme(); });
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', nameTheme);
  nameTheme();

  const tip = $('#tip'), hide = () => { tip.hidden = true; };
  function show(title, rows, x, y) {
    tip.textContent = '';
    tip.append(el('div', { text: title }));
    for (const [cls, v, label] of rows) tip.append(el('div', {}, cls ? el('i', { class: 'k ' + cls }) : null, el('b', { text: v }), ' ' + label));
    tip.hidden = false;
    const w = tip.offsetWidth, h = tip.offsetHeight;
    tip.style.left = clamp(x + 14, 8, document.documentElement.clientWidth - w - 8) + scrollX + 'px';
    tip.style.top = (y - h - 12 < 4 ? y + 18 : y - h - 12) + scrollY + 'px';
  }
  const hover = (e, f) => {
    e.addEventListener('pointermove', v => f(v.clientX, v.clientY));
    e.addEventListener('focus', () => { const b = e.getBoundingClientRect(); f(b.left + b.width / 2, b.top); });
    e.addEventListener('pointerleave', hide);
    e.addEventListener('blur', hide);
  };
  addEventListener('keydown', e => { if (e.key === 'Escape') hide(); });

  const sweeps = [];
  function slider(box, { id, label, why, lo, hi, step, band, fmt, on, reach = false, tone = 'net', onStart }) {
    const inp = el('input', { type: 'range', id, min: String(lo), max: String(hi), step: String(step) });
    const out = el('output', { for: id }), lab = el('label', { for: id }), was = el('i', { class: 'was' }), slot = el('div', { class: 'slot' });
    const go = el('button', { type: 'button', class: 'btn sweep', text: '\u25B6' }), text = el('p', { class: 'why' });
    let reachEl = null, reachFill = null, reachVal = null;
    if (reach) {
      reachFill = el('i', { class: 'reach-fill' });
      reachVal = el('b', { class: 'reach-val', text: '0.0%' });
      reachEl = el('div', { class: 'reach', 'data-tone': tone },
        el('span', { class: 'reach-lbl', text: 'Max reach' }),
        el('span', { class: 'reach-track', 'aria-hidden': 'true' }, reachFill),
        reachVal
      );
    }
    if (band) { const b = el('i', { class: 'band' }); slot.append(b); s0(b, band, [lo, hi]); }
    slot.append(was, inp);
    const wrap = el('div', { class: 'sl', 'data-tone': tone }, el('div', { class: 'head' }, lab, out), el('div', { class: 'rail' }, slot, go), reachEl, text);
    box.append(wrap);
    function s0(b, [p, q], [l, h]) {
      const a = clamp((p - l) / (h - l), 0, 1), c = clamp((q - l) / (h - l), 0, 1);
      b.style.setProperty('--lo', a); b.style.setProperty('--w', c - a);
    }
    const s = {
      lo, hi, step, value: null, at: 0, label, why, input: inp, el: wrap,
      get now() { return s.value ?? s.at; },
      draw() {
        const l = Math.min(lo, Math.floor(s.at / step) * step), h = Math.max(s.top ?? hi, Math.ceil(s.at / step) * step);
        s.lo = l; s.hi = h; inp.min = l; inp.max = h; inp.value = s.now;
        rich(lab, s.label); rich(text, s.why);
        go.setAttribute('aria-label', 'Sweep ' + s.label.replace(/[*_]/g, ''));
        out.textContent = fmt(s.now, s.value == null);
        out.dataset.moved = s.value == null ? '0' : '1';
        inp.setAttribute('aria-valuetext', out.textContent);
        was.style.setProperty('--at', (s.at - l) / (h - l));
        if (band) s0(slot.querySelector('.band'), band, [l, h]);
      },
      setReach(v) {
        if (!reachEl) return;
        reachFill.style.setProperty('--r', clamp(v, 0, 1));
        reachVal.textContent = pct(v);
        reachEl.dataset.low = v < 0.08 ? '1' : '0';
        reachEl.dataset.reach = v.toFixed(4);
      },
      put(v) { s.value = v; s.draw(); on(); },
      clear() { stop(); s.value = null; s.draw(); }
    };
    let raf = 0;
    const stop = () => { cancelAnimationFrame(raf); raf = 0; go.textContent = '\u25B6'; wrap.classList.remove('demo-active'); };
    sweeps.push(stop);
    inp.addEventListener('input', () => { onStart?.(); stop(); s.put(+inp.value); });
    go.addEventListener('click', () => {
      onStart?.();
      if (raf) { stop(); return; }
      go.textContent = '\u25A0';
      wrap.classList.add('demo-active');
      const from = s.now, was0 = s.value, way = [from, s.hi, s.lo, from];
      const len = way.slice(1).map((x, i) => Math.abs(x - way[i])), all = D.sum(len);
      const t0 = performance.now(), ms = calm.matches ? 1200 : 3200;
      const tick = t => {
        let d = clamp((t - t0) / ms, 0, 1) * all, i = 0;
        if (calm.matches) d = Math.round(d / all * 6) / 6 * all;
        if (t - t0 >= ms) { stop(); s.value = was0; s.draw(); on(); return; }
        while (i < 2 && d > len[i]) d -= len[i++];
        const v = way[i] + (way[i + 1] - way[i]) * (len[i] ? d / len[i] : 0);
        s.put(Math.round(v / step) * step);
        raf = requestAnimationFrame(tick);
      };
      raf = requestAnimationFrame(tick);
    });
    return s;
  }

  // ---------------------------------------------------------------- SVG plot helper
  function plot(box, pad, label, build) {
    const svg = sv('svg', { role: 'img', 'aria-label': label });
    box.append(svg);
    let w = 0;
    const go = () => {
      const cw = box.clientWidth, ch = box.clientHeight;
      if (!cw || !ch) { w = 0; return; }
      w = cw;
      svg.setAttribute('viewBox', `0 0 ${cw} ${ch}`);
      svg.textContent = '';
      build(svg, { w: cw, h: ch, l: pad.l, r: cw - pad.r, t: pad.t, b: ch - pad.b });
    };
    new ResizeObserver(() => { if (box.clientWidth !== w) go(); }).observe(box);
    return { svg, go };
  }
  const scale = (a, b, p, q) => { const f = x => p + (x - a) / (b - a) * (q - p); f.inv = y => a + (y - p) / (q - p) * (b - a); return f; };
  function axes(svg, f, X, Y, xt, yt, xl, yl, fx = x => minus(String(x)), fy = fx, { grid = false } = {}) {
    if (grid) {
      for (const y of yt) {
        if (y === yt[0]) continue;
        svg.append(sv('line', { class: 'gl', x1: f.l, x2: f.r, y1: Y(y), y2: Y(y) }));
      }
    }
    svg.append(
      sv('line', { class: 'ax', x1: f.l, x2: f.l, y1: f.t, y2: f.b }),
      sv('line', { class: 'ax', x1: f.l, x2: f.r, y1: f.b, y2: f.b })
    );
    for (const y of yt) {
      const yy = Y(y);
      svg.append(
        sv('line', { class: 'tk', x1: f.l - 4, x2: f.l, y1: yy, y2: yy }),
        sv('text', { class: 'tick', x: f.l - 8, y: yy + 3.5, 'text-anchor': 'end', text: fy(y) })
      );
    }
    for (const x of xt) {
      const xx = X(x);
      svg.append(
        sv('line', { class: 'tk', x1: xx, x2: xx, y1: f.b, y2: f.b + 4 }),
        sv('text', { class: 'tick', x: xx, y: f.b + 17, 'text-anchor': 'middle', text: fx(x) })
      );
    }
    svg.append(
      sv('text', { class: 'axis-l', x: f.r, y: f.b + 35, 'text-anchor': 'end', text: xl }),
      sv('text', { class: 'axis-l', x: f.l - 34, y: 13, text: yl })
    );
  }
  const path = pts => pts.map(([x, y], i) => (i ? 'L' : 'M') + x.toFixed(1) + ' ' + y.toFixed(1)).join('');

  // ---------------------------------------------------------------- Tab 1: What it listens to
  const one = data.one.map(s => ({ ...s, u: D.decode(s.r) })), S1 = { i: 1, act: 0, aq: {}, g: {}, ret: null };
  let cur, demoRaf = 0;
  const demoBtn = $('#demo1');
  function stopDemo() {
    if (!demoRaf) return;
    cancelAnimationFrame(demoRaf);
    demoRaf = 0;
    [ret, aq, gs].forEach(s => s.el.classList.remove('demo-active'));
    demoBtn.textContent = '\u25B6 Auto-demo';
    demoBtn.dataset.playing = '0';
    demoBtn.setAttribute('aria-pressed', 'false');
  }
  sweeps.push(stopDemo);

  const ret = slider($('#sliders1'), { id: 'ret', label: '', why: '', lo: -4, hi: 4, step: 0.05, band: F.ends.seen.ret, fmt: v => sgn(v) + ' SD', reach: true, tone: 'inert', onStart: stopDemo, on: () => { S1.ret = ret.value; paint1(); } });
  const aq = slider($('#sliders1'), { id: 'aq', label: '', why: '', lo: -4, hi: 4, step: 0.05, band: F.ends.seen.crit, fmt: v => sgn(v) + ' SD', reach: true, tone: 'net', onStart: stopDemo, on: () => { S1.aq[S1.act] = aq.value; paint1(); } });
  const gs = slider($('#sliders1'), { id: 'g', label: '', why: '', lo: -1.2, hi: 1.2, step: 0.02, band: F.ends.seen.g, fmt: v => sgn(v, 2), reach: true, tone: 'rule', onStart: stopDemo, on: () => { S1.g[S1.act] = gs.value; paint1(); } });
  $('#sliders1').append(el('p', { class: 'note', text: '1 SD = running SD of sampled advantage. Tick: logged value. Band: middle 98% of logs. \u25B6 sweeps full range.' }));

  const clean = o => Object.fromEntries(Object.entries(o).filter(([, v]) => v != null));
  const run1 = e => { const w = D.edit(cur.u, e); return { net: D.softmax(net.first(w, cur.G, cur.tail)), rule: D.softmax(D.policyTarget(w)[0]) }; };

  function sweepMaxTV(editFn, lo, hi, n = 17) {
    let best = 0;
    for (let k = 0; k < n; k++) {
      const v = lo + (hi - lo) * k / (n - 1);
      const p = D.softmax(net.first(D.edit(cur.u, editFn(v)), cur.G, cur.tail));
      const d = D.tv(p, cur.base.net);
      if (d > best) best = d;
    }
    return best;
  }

  function paint1Now() {
    const e = { ret: S1.ret, aq: clean(S1.aq), g: clean(S1.g) }, now = cur.now = run1(e);
    const put = (l, p) => { l.b.style.setProperty('--p', p); l.v.textContent = pct(p, 1); };
    cur.rows.forEach((r, a) => {
      put(r.n, now.net[a]); put(r.r, now.rule[a]);
      r.p.setAttribute('aria-label', `Action ${a + 1}: network ${pct(now.net[a])}, formula ${pct(now.rule[a])}, current policy ${pct(cur.u.pi[0][a])}`);
    });
    $('#tv-net').textContent = pct(D.tv(now.net, cur.base.net), 1);
    $('#tv-rule').textContent = pct(D.tv(now.rule, cur.base.rule), 1);
  }
  const paint1 = once(paint1Now);

  function knobs1() {
    const u = cur.u, a = S1.act;
    ret.clear(); ret.at = u.nadv[0]; ret.value = S1.ret;
    ret.label = `Sampled return \u00B7 action ${u.a[0] + 1}`;
    ret.why = 'Single-step Retrace return advantage of the taken action.';
    aq.clear(); aq.at = u.nqv[0][a]; aq.value = S1.aq[a] ?? null;
    aq.label = `Critic _Q_ \u00B7 action ${a + 1}`;
    aq.why = `Critic advantage Q(s, a) \u2212 V(s) for action ${a + 1}.`;
    gs.clear(); gs.at = u.g[0][a]; gs.value = S1.g[a] ?? null;
    gs.label = `Memory _g_ \u00B7 action ${a + 1}`;
    gs.why = `Slow action-value trace for action ${a + 1}.`;
    ret.draw(); aq.draw(); gs.draw();
    cur.reach.ret ??= sweepMaxTV(v => ({ ret: v }), ret.lo, ret.hi);
    cur.reach['aq_' + a] ??= sweepMaxTV(v => ({ aq: { [a]: v } }), aq.lo, aq.hi);
    cur.reach['g_' + a] ??= sweepMaxTV(v => ({ g: { [a]: v } }), gs.lo, gs.hi);
    ret.setReach(cur.reach.ret);
    aq.setReach(cur.reach['aq_' + a]);
    gs.setReach(cur.reach['g_' + a]);
  }

  function startDemo() {
    const wasPlaying = !!demoRaf;
    sweeps.forEach(stop => stop());
    if (wasPlaying) return;
    S1.aq = {}; S1.g = {}; S1.ret = null;
    knobs1(); paint1Now();
    demoBtn.textContent = '\u25A0 Stop demo';
    demoBtn.dataset.playing = '1';
    demoBtn.setAttribute('aria-pressed', 'true');
    const a = S1.act, reduced = calm.matches;
    const ease = t => 0.5 - 0.5 * Math.cos(Math.PI * clamp(t, 0, 1));
    const wave = (u, s) => {
      let v;
      if (reduced) v = u < 0.35 ? s.hi : u < 0.72 ? s.lo : s.at;
      else if (u < 0.30) v = s.at + (s.hi - s.at) * ease(u / 0.30);
      else if (u < 0.74) v = s.hi + (s.lo - s.hi) * ease((u - 0.30) / 0.44);
      else v = s.lo + (s.at - s.lo) * ease((u - 0.74) / 0.26);
      return clamp(Math.round(v / s.step) * s.step, s.lo, s.hi);
    };
    const phases = reduced
      ? [[0, 700, ret, 'ret'], [700, 1400, aq, 'aq'], [1400, 2100, gs, 'g']]
      : [[0, 1600, ret, 'ret'], [1700, 3300, aq, 'aq'], [3400, 5200, gs, 'g']];
    const total = reduced ? 2250 : 5500, t0 = performance.now();
    const tick = now => {
      const dt = now - t0;
      if (dt >= total) {
        S1.aq = {}; S1.g = {}; S1.ret = null;
        knobs1(); paint1Now(); stopDemo();
        return;
      }
      S1.ret = null; S1.aq = {}; S1.g = {};
      ret.value = null; aq.value = null; gs.value = null;
      let active = null;
      for (const [s0, s1, sl, key] of phases) {
        if (dt >= s0 && dt < s1) {
          active = sl;
          const v = wave((dt - s0) / (s1 - s0), sl);
          sl.value = v;
          if (key === 'ret') S1.ret = v;
          else if (key === 'aq') S1.aq[a] = v;
          else S1.g[a] = v;
          break;
        }
      }
      for (const sl of [ret, aq, gs]) {
        sl.el.classList.toggle('demo-active', sl === active);
        sl.draw();
      }
      paint1Now();
      demoRaf = requestAnimationFrame(tick);
    };
    demoRaf = requestAnimationFrame(tick);
  }

  function load1(i) {
    stopDemo();
    S1.i = i; S1.aq = {}; S1.g = {}; S1.ret = null;
    const s = one[i], u = s.u, G = net.gate(u.h);
    cur = { s, u, G, tail: net.tail(u), reach: {} };
    cur.base = run1({});
    S1.act = u.a[0];
    $('#about1').textContent = s.worst
      ? `${s.env} \u00B7 update ${int(s.upd)} \u00B7 V = ${num(s.v)} \u00B7 ${u.A} actions \u2014 largest return sensitivity across all ${int(F.states)} logged states.`
      : `${s.env} \u00B7 update ${int(s.upd)} \u00B7 avg score ${num(s.ret)} \u00B7 V = ${num(s.v)} \u00B7 ${u.A} actions (median of ${s.of} undecided states${s.vmin ? ` with V > ${s.vmin}` : ''}).`;
    radios($('#acts'), 'act', range(u.A).map(a => [a === u.a[0] ? `${a + 1} (sampled)` : String(a + 1)]), a => { stopDemo(); S1.act = a; knobs1(); }, S1.act);
    const box = $('#bars'); box.textContent = '';
    cur.rows = range(u.A).map(a => {
      const lane = c => { const g = el('i', { class: c + ' g' }), b = el('i', { class: c }), v = el('b'); return { e: el('div', { class: 'lane' }, g, b, v), g, b, v }; };
      const n = lane('net'), r = lane('rule'), m = el('i', { class: 'mark' });
      const p = el('div', { class: 'pair hit', tabindex: '0', role: 'img' }, n.e, r.e, m);
      m.style.setProperty('--p', u.pi[0][a]); n.g.style.setProperty('--p', cur.base.net[a]); r.g.style.setProperty('--p', cur.base.rule[a]);
      hover(p, (x, y) => show(`Action ${a + 1}`, [
        ['net', pct(cur.now.net[a], 1), 'real network'],
        ['rule', pct(cur.now.rule[a], 1), 'formula'],
        ['', pct(u.pi[0][a], 1), 'current policy'],
        ['', pct(cur.base.net[a], 1) + ' / ' + pct(cur.base.rule[a], 1), 'logged (net / formula)']
      ], x, y));
      box.append(el('div', { class: 'act' }, el('div', { class: 'name' }, `Action ${a + 1}`, a === u.a[0] ? el('span', { class: 'badge', text: 'sampled' }) : null), p));
      return { n, r, p };
    });
    knobs1(); paint1Now();
  }
  demoBtn.addEventListener('click', startDemo);
  $('#reset1').addEventListener('click', () => { stopDemo(); S1.aq = {}; S1.g = {}; S1.ret = null; knobs1(); paint1Now(); });
  radios($('#states1'), 'state1', one.map(s => [s.worst ? 'Max return reaction' : s.env, s.worst ? `${s.env}, upd ${int(s.upd)}` : `upd ${int(s.upd)} \u00B7 V ${num(s.v)}`]), load1, 1);
  {
    const w = F.all, o = F.open;
    rich($('#takeaway1'),
      `Across *${int(F.states)}* logged states (8 tasks): sweeping sampled return shifts the real network by *${pct(w.ret.q[0], 1)}* median (*${pct(o.ret.q[0], 1)}* undecided; raises the taken action *${pct(o.up.ret, 0)}* of the time) vs *${pct(w.crit.q[0], 0)}* for critic _Q_ and *${pct(w.g.q[0], 0)}* for memory _g_ (*${pct(Math.min(o.up.crit, o.up.g), 0)}* consistent).`
    );
  }

  // ---------------------------------------------------------------- Tab 2: The moving bar
  const two = data.two.map(s => ({ ...s, u: D.decode(s.r) }));
  const entropy = p => { let h = 0; for (const x of p) if (x > 1e-12) h -= x * Math.log(x); return h; };
  let c2, n2;
  const sV = slider($('#sliders2'), { id: 'v', label: 'State value _V(s)_', why: 'Shifts V and every Q together.', lo: D.slog(-1), hi: D.slog(30), step: 0.01, fmt: v => num(D.unslog(v)), on: () => draw2() });
  const sE = slider($('#sliders2'), { id: 'end', label: 'Steps left', why: 'Steps until episode termination.', lo: 1, hi: 28, step: 1, fmt: v => v >= c2.far ? (c2.ends ? `${c2.far} (logged)` : `${c2.far}+`) : String(v), on: () => draw2() });

  function calc2(dV, end) {
    const { u, G, quiet } = c2, w = D.edit(u, { dV, end }), tail = net.tail(w), sc = D.score(w, 0), bend = D.bends(w)[0];
    const line = sc.map(x => D.hinge(x, bend)), raw = net.first(w, G, tail), up = D.mean(line) - D.mean(raw);
    const p = D.softmax(raw), q = D.softmax(line);
    const trace = lin(-1.2, 1.2, 25).map(g => {
      const e = D.edit(w, { g: { [quiet]: g } }), y = net.first(e, G, tail);
      const others = range(u.A).filter(a => a !== quiet), back = D.mean(others.map(a => raw[a] - y[a]));
      return [D.score(e, 0)[quiet], y[quiet] + back + up];
    });
    return { sc, bend, line, net: raw.map(x => x + up), trace, p, q, kl: D.kl(p, q) / D.kl(p, u.pi[0]) };
  }

  function paintPolicy2() {
    if (!c2?.pcols || !n2) return;
    const hNow = entropy(n2.p), dh = hNow - c2.baseH, topP = Math.max(...n2.p);
    $('#p2-h').textContent = hNow.toFixed(2);
    const hd = $('#p2-hd'), moved = sV.value != null || (sE.value != null && sE.value < c2.far);
    if (!moved || Math.abs(dh) < 0.005) {
      hd.textContent = '(logged)';
      hd.dataset.dir = '0';
    } else {
      hd.textContent = `(${sgn(dh, 2)})`;
      hd.dataset.dir = dh < 0 ? 'down' : 'up';
    }
    $('#p2-top').textContent = pct(topP, 0);
    c2.pcols.forEach((c, a) => {
      c.nb.style.setProperty('--p', n2.p[a]);
      c.rb.style.setProperty('--p', n2.q[a]);
      c.col.dataset.below = n2.sc[a] < n2.bend ? '1' : '0';
      if (c.pctSpan) c.pctSpan.textContent = pct(n2.p[a], 0);
      c.col.setAttribute('aria-label', `Action ${a + 1}: network ${pct(n2.p[a], 1)}, formula ${pct(n2.q[a], 1)}`);
    });
  }

  function draw2Now() {
    if (!c2) return;
    const end = sE.value == null || sE.value >= c2.far ? null : sE.value;
    n2 = calc2(sV.value == null ? 0 : D.unslog(sV.value) - c2.u.v[0], end);
    mark2();
    paintPolicy2();
    $('#bend').textContent = n2.bend.toFixed(2);
    $('#klr').textContent = n2.kl.toFixed(2);
  }
  const draw2 = once(draw2Now);

  const P2 = plot($('#plot2'), { l: 42, r: 16, t: 26, b: 44 }, 'Target logit against evidence score', (svg, f) => {
    if (!c2) return;
    const X = scale(0, c2.x, f.l, f.r), Y = scale(c2.y[0], c2.y[1], f.b, f.t);
    const zoneL = sv('rect', { class: 'zone-crush' }), zoneR = sv('rect', { class: 'zone-keep' });
    svg.append(zoneL, zoneR);
    axes(svg, f, X, Y, range(c2.x + 1), range(20).map(i => -20 + 2 * i).concat(range(6).map(i => 20 + 2 * i)).filter(y => y >= c2.y[0] && y <= c2.y[1]), 'evidence score', 'target logit', undefined, undefined, { grid: false });
    const g = {
      X, Y, f, zoneL, zoneR,
      zoneLt: sv('text', { class: 'zlabel crush halo' }),
      zoneRt: sv('text', { class: 'zlabel keep halo' }),
      ghostRef: sv('line', { class: 'ref ghost-bar', y1: f.t, y2: f.b, visibility: 'hidden', 'data-active': '0' }),
      ghostReft: sv('text', { class: 'ghost-bar-lbl halo', y: f.b - 10, visibility: 'hidden', text: 'logged' }),
      ref: sv('line', { class: 'ref bar-line', y1: f.t, y2: f.b }),
      reft: sv('text', { class: 'bar-lbl halo', y: f.b - 10 }),
      line: sv('path', { class: 'ln rule' }),
      lo: sv('text', { class: 'slope-lbl halo', 'text-anchor': 'end' }),
      hi: sv('text', { class: 'slope-lbl halo' }),
      tr: range(25).map(() => sv('circle', { class: 'tiny net', r: 2.4 })),
      err: [], rings: [], dots: [], names: []
    };
    range(c2.u.A).forEach(a => {
      g.err.push(sv('line', { class: 'err' }));
      g.rings.push(sv('circle', { class: 'pt-ring', r: 8.8 }));
      const d = sv('circle', { class: 'pt net', r: 6 });
      const hit = sv('circle', { r: 13, fill: 'transparent', tabindex: '0', role: 'img', class: 'hitdot', 'aria-label': `Action ${a + 1}` });
      g.dots.push([d, hit]);
      g.names.push(sv('text', { class: 'dot-lbl halo', 'text-anchor': 'middle', text: c2.u.A <= 6 ? String(a + 1) : '' }));
      hover(hit, (x, y) => show(`Action ${a + 1}, score ${num(n2.sc[a], 2)}`, [
        ['net', num(n2.net[a], 2), `network (${pct(n2.p[a], 1)})`],
        ['rule', num(n2.line[a], 2), `formula (${pct(n2.q[a], 1)})`]
      ], x, y));
    });
    svg.append(g.zoneLt, g.zoneRt, g.ghostRef, g.ref, ...g.err, g.line, ...g.tr, ...g.rings, ...g.dots.map(d => d[0]), g.lo, g.hi, ...g.names, g.ghostReft, g.reft, ...g.dots.map(d => d[1]));
    c2.g = g;
    if (n2) mark2();
  });

  function mark2() {
    const g = c2?.g;
    if (!g || !n2 || g.dots.length !== c2.u.A) return;
    const { X, Y, f } = g, b = n2.bend, L = x => D.hinge(x, b), x0 = clamp(X(b), f.l, f.r), right = x0 > f.r - 92;
    const lw = Math.max(0, x0 - f.l), rw = Math.max(0, f.r - x0), zh = f.b - f.t;
    set(g.zoneL, { x: f.l, y: f.t, width: lw.toFixed(1), height: zh.toFixed(1) });
    set(g.zoneR, { x: x0.toFixed(1), y: f.t, width: rw.toFixed(1), height: zh.toFixed(1) });
    g.zoneLt.textContent = lw >= 165 ? '3.2\u00D7 steep \u00B7 push down' : lw >= 110 ? '3.2\u00D7 push down' : '';
    set(g.zoneLt, { x: f.l + 8, y: f.t + 13, 'text-anchor': 'start' });
    g.zoneRt.textContent = rw >= 220 ? '0.8\u00D7 gentle \u00B7 keep open' : rw >= 110 ? '0.8\u00D7 keep open' : '';
    set(g.zoneRt, { x: x0 + 8, y: f.t + 13, 'text-anchor': 'start' });
    const showGhost = Math.abs(b - c2.loggedBend) > 0.04;
    if (showGhost) {
      const xg = clamp(X(c2.loggedBend), f.l, f.r);
      const putLeft = xg < x0 ? (xg - f.l >= 50) : (f.r - xg < 50);
      const gx = xg + (putLeft ? -6 : 6);
      const crowd = Math.abs(x0 - xg) < 64 || (!putLeft && right && x0 - xg < 120) || (putLeft && !right && xg - x0 < 120);
      set(g.ghostRef, { x1: xg, x2: xg, visibility: 'visible', 'data-active': '1' });
      set(g.ghostReft, { x: gx, y: crowd ? f.b - 26 : f.b - 10, 'text-anchor': putLeft ? 'end' : 'start', visibility: 'visible' });
    } else {
      set(g.ghostRef, { visibility: 'hidden', 'data-active': '0' });
      set(g.ghostReft, { visibility: 'hidden' });
    }
    set(g.ref, { x1: x0, x2: x0 });
    set(g.reft, { x: x0 + (right ? -8 : 8), y: f.b - 10, 'text-anchor': right ? 'end' : 'start' });
    g.reft.textContent = 'bar ' + b.toFixed(2);
    g.line.setAttribute('d', path(lin(0, c2.x, 100).map(x => [X(x), Y(L(x))]).filter(p => p[1] <= f.b + 0.5 && p[1] >= f.t - 0.5)));
    const xl = Math.max(b * 0.42, 0.12), xh = b + (c2.x - b) * 0.72;
    const showLo = X(xl) - f.l > 72 && Y(L(xl)) > f.t + 26 && Y(L(xl)) < f.b - 16;
    set(g.lo, { x: X(xl) - 10, y: Y(L(xl)) - 6, 'text-anchor': 'end' });
    g.lo.textContent = showLo ? 'slope 3.2' : '';
    set(g.hi, { x: Math.min(X(xh), f.r - 60), y: clamp(Y(L(xh)) + 24, f.t + 28, f.b - 10) });
    g.hi.textContent = 'slope 0.8';
    n2.trace.forEach(([x, y], i) => set(g.tr[i], { cx: X(x), cy: Y(y) }));
    range(c2.u.A).forEach(a => {
      const x = X(n2.sc[a]), y = Y(n2.net[a]), below = n2.sc[a] < b;
      set(g.rings[a], { cx: x, cy: y });
      g.rings[a].classList.toggle('on', below);
      for (const d of g.dots[a]) set(d, { cx: x, cy: y });
      set(g.err[a], { x1: x, x2: x, y1: y, y2: Y(n2.line[a]) });
      set(g.names[a], { x, y: y - 12 });
      g.dots[a][1].setAttribute('aria-label', `Action ${a + 1}: score ${num(n2.sc[a], 2)}, network ${num(n2.net[a], 2)}, formula ${num(n2.line[a], 2)}`);
    });
    P2.svg.setAttribute('aria-label', `Target logit against evidence score. Bar at ${b.toFixed(2)}. Formula KL error ${n2.kl.toFixed(2)}.`);
  }

  function load2(i) {
    const s = two[i], u = s.u, z = u.cont.indexOf(0), far = z < 0 ? u.T : z + 1;
    let quiet = -1; n2 = null;
    range(u.A).forEach(a => { if (a !== u.a[0] && (quiet < 0 || u.pi[0][a] < u.pi[0][quiet])) quiet = a; });
    c2 = { s, u, G: net.gate(u.h), far, ends: z >= 0, quiet };
    $('#about2').textContent = `${s.env}${s.env === 'Nav 18' ? ' (18-action grid)' : ''} \u00B7 update ${int(s.upd)} \u00B7 V = ${num(s.v)} \u00B7 ${u.A} actions \u00B7 small dots sweep g for low-probability action ${quiet + 1}.`;
    sV.clear(); sE.clear(); sV.at = D.slog(u.v[0]); sE.at = far; sE.top = far;
    const r = [D.slog(-1), sV.at, D.slog(30)].map(v => calc2(D.unslog(v) - u.v[0], null));
    c2.base = r[1]; c2.loggedBend = r[1].bend; c2.baseH = entropy(r[1].p);
    const ys = r.flatMap(o => [...o.net, ...o.trace.map(p => p[1]), ...o.sc.map(x => D.hinge(x, o.bend)), D.hinge(0, o.bend)]);
    const xs = r.flatMap(o => [...o.sc, ...o.trace.map(p => p[0])]);
    c2.y = [Math.floor(Math.min(...ys) - 0.3), Math.ceil(Math.max(...ys) + 0.7)];
    c2.x = Math.ceil(Math.max(...xs) + 0.1);
    const pb = $('#p2-bars');
    pb.textContent = '';
    pb.style.setProperty('--cols', u.A);
    pb.dataset.many = u.A > 6 ? '1' : '0';
    c2.pcols = range(u.A).map(a => {
      const nb = el('i', { class: 'pbar net' }), rb = el('i', { class: 'pbar rule' });
      const pctSpan = u.A <= 6 ? el('span', { class: 'pcol-pct' }) : null;
      const col = el('div', { class: 'pcol', tabindex: '0', role: 'img', 'aria-label': `Action ${a + 1}` },
        el('div', { class: 'pcol-track' }, nb, rb),
        el('div', { class: 'pcol-lbl' }, el('span', { text: String(a + 1) }), pctSpan)
      );
      hover(col, (x, y) => {
        if (!n2) return;
        const below = n2.sc[a] < n2.bend;
        show(`Action ${a + 1} \u00B7 ${below ? 'below bar' : 'above bar'}`, [
          ['net', pct(n2.p[a], 1), `real network (logged ${pct(c2.base.p[a], 1)})`],
          ['rule', pct(n2.q[a], 1), `formula (logged ${pct(c2.base.q[a], 1)})`]
        ], x, y);
      });
      pb.append(col);
      return { col, nb, rb, pctSpan };
    });
    sV.draw(); sE.draw(); draw2Now(); P2.go();
  }
  $('#reset2').addEventListener('click', () => { sV.clear(); sE.clear(); draw2Now(); });
  radios($('#states2'), 'state2', two.map(s => [s.env, `${s.u.A} actions \u00B7 V ${num(s.v)}`]), load2, 0);
  {
    const s = F.slopes;
    rich($('#takeaway2'),
      `Across *${int(s.states)}* swept states, the real network bends steeper below the bar in *${pct(s.steeper_below, 0)}* of states (median slope *${s.below[1].toFixed(1)}* below vs *${s.above[1].toFixed(1)}* above; formula 3.2 vs 0.8).`
    );
    $('#consts').textContent = '14 fitted constants: ' + Object.entries(D.C).map(([k, v]) => `${k} = ${minus(String(v))}`).join(', ') + '. Fixed structural constants: upper slope 0.8, hinge width 0.15, look-ahead \u00BC, floor width 0.2, end decay \u00BD.';
  }

  // ---------------------------------------------------------------- Tab 3: The early stall (live 5x5 gridworld)
  const LAST = 1500, WIN = 25, speeds = [['Slow', 0.001], ['Medium', 0.01], ['Fast', 0.5]];
  const S4 = { speed: 0, on: !calm.matches, seen: false, seed: 1, prev: null, flips: [] };
  const refCache = {};
  let toy, log, g4, rays, refTimer = 0;

  function getRef(speed) {
    return refCache[speed] ??= {
      toy: makeToy({ seed: 1, rate: speeds[speed][1], pg: 0 }),
      ring: [], sum: 0, y: [], done: false
    };
  }

  function stepRef(e, maxSteps, maxMs) {
    const t0 = performance.now();
    let n = 0;
    while (!e.done && n < maxSteps && (n === 0 || performance.now() - t0 < maxMs)) {
      const r = e.toy.step();
      e.ring.push(r.goals);
      e.sum += r.goals;
      if (e.ring.length > WIN) e.sum -= e.ring.shift();
      e.y.push(e.sum / e.ring.length);
      n++;
      if (e.y.length >= LAST) { e.done = true; e.toy = null; e.ring = null; }
    }
  }

  function drawRef4() {
    if (!g4) return;
    const e = refCache[S4.speed];
    if (!e || !e.y.length) { g4.ghost.setAttribute('d', ''); return; }
    const { X, Y } = g4, y = e.y, pts = [];
    for (let i = 0; i < y.length; i += 3) pts.push([X(i + 1), Y(Math.min(50, y[i]))]);
    if ((y.length - 1) % 3 !== 0) pts.push([X(y.length), Y(Math.min(50, y[y.length - 1]))]);
    g4.ghost.setAttribute('d', path(pts));
  }

  function pumpRef() {
    refTimer = 0;
    const e = getRef(S4.speed);
    if (e.done) { drawRef4(); return; }
    const onTab3 = activeTab === 'stall';
    stepRef(e, onTab3 ? 20 : 6, onTab3 ? 12 : 4);
    if (onTab3) drawRef4();
    if (!e.done) refTimer = setTimeout(pumpRef, onTab3 ? 4 : 20);
  }

  function startRef(immediate = false) {
    const e = getRef(S4.speed);
    if (immediate && e.y.length < 12) stepRef(e, 12, 12);
    drawRef4();
    if (!e.done && !refTimer) refTimer = setTimeout(pumpRef, immediate ? 4 : 60);
  }

  function build4() {
    const n = 5, c = 60, svg = sv('svg', { viewBox: '-2 -2 304 304', role: 'img', 'aria-label': '5 by 5 gridworld showing learned policy rays' });
    const m = makeToy(); rays = [];
    for (const s of range(n * n)) {
      const x = s % n * c, y = Math.floor(s / n) * c, goal = s === m.goal;
      svg.append(sv('rect', { class: 'cell' + (goal ? ' goal' : ''), x: x + 2, y: y + 2, width: c - 4, height: c - 4, rx: 8 }));
      if (goal) {
        svg.append(sv('text', { class: 'goal-lbl', x: x + c / 2, y: y + c / 2 + 4, 'text-anchor': 'middle', text: 'GOAL' }));
      } else {
        const p = sv('path', { class: 'ray' }), d = sv('circle', { class: 'stay', cx: x + c / 2, cy: y + c / 2 });
        svg.append(p, d);
        rays[s] = [p, d, x + c / 2, y + c / 2];
      }
    }
    $('#grid').append(svg);
  }

  function reset4(keep) {
    if (keep && log?.length > 40) S4.prev = log.map(r => r.y);
    toy = makeToy({ seed: S4.seed++, rate: speeds[S4.speed][1], pg: $('#pg').checked ? 1 : 0 });
    log = []; S4.flips = []; S4.on = true;
    $('#run').textContent = 'Pause';
    startRef(activeTab === 'stall');
    tick4(1);
  }

  function tick4(k) {
    for (let i = 0; i < k && toy.updates < LAST; i++) {
      const r = toy.step();
      log.push(r);
      const w = log.slice(-WIN);
      r.y = D.mean(w.map(x => x.goals));
      r.gap = D.mean(w.map(x => x.spread));
      r.far = D.mean(w.map(x => x.pull));
    }
    if (toy.updates >= LAST && S4.on) { S4.on = false; $('#run').textContent = 'Done'; }
    mark4();
  }

  const P4 = plot($('#plot4'), { l: 40, r: 14, t: 24, b: 42 }, 'Goals per 100 moves over updates', (svg, f) => {
    const X = scale(0, LAST, f.l, f.r), Y = scale(0, 50, f.b, f.t);
    axes(svg, f, X, Y, f.w < 420 ? [0, 500, 1000, 1500] : [0, 250, 500, 750, 1000, 1250, 1500], [0, 10, 20, 30, 40, 50], 'updates', 'goals / 100 moves', int, undefined, { grid: true });
    g4 = { X, Y, f, ghost: sv('path', { class: 'ln ghost-ref' }), prev: sv('path', { class: 'ln prev' }), line: sv('path', { class: 'ln rule' }), dot: sv('circle', { class: 'pt rule', r: 5 }), flips: sv('g'), n: -1 };
    svg.append(g4.ghost, g4.prev, g4.flips, g4.line, g4.dot);
    drawRef4();
    if (log) mark4();
  });

  function mark4() {
    if (!log?.length) return;
    const z = log[log.length - 1];
    if (toy.updates % 25 === 1 || toy.updates === 1) P4.svg.setAttribute('aria-label', `Goals per 100 moves after ${int(toy.updates)} updates: ${num(z.y)}`);
    const P = toy.policy();
    rays.forEach((r, s) => {
      if (!r) return;
      let d = '';
      toy.moves.forEach(([dx, dy], a) => {
        if (!dx && !dy) return r[1].setAttribute('r', (1.6 + 8.5 * P[s][a]).toFixed(2));
        const l = Math.min(25, 3 + 58 * P[s][a]) / Math.hypot(dx, dy);
        if (P[s][a] > 0.004) d += `M${r[2]} ${r[3]}l${(dx * l).toFixed(1)} ${(dy * l).toFixed(1)}`;
      });
      r[0].setAttribute('d', d);
    });
    $('#t-upd').textContent = int(toy.updates);
    $('#t-gap').textContent = z.gap.toFixed(2);
    $('#t-pull').textContent = pct(z.far, 1);
    if (!g4) return;
    const { X, Y, f } = g4, line = y => path(y.map((v, i) => [X(i + 1), Y(Math.min(50, v))]));
    g4.line.setAttribute('d', line(log.map(r => r.y)));
    g4.prev.setAttribute('d', S4.prev ? line(S4.prev) : '');
    set(g4.dot, { cx: X(toy.updates), cy: Y(Math.min(50, z.y)) });
    if (g4.n !== S4.flips.length) {
      g4.n = S4.flips.length; g4.flips.textContent = '';
      S4.flips.forEach(([u, on], i) => {
        const x = X(u), end = x > f.r - 68;
        g4.flips.append(
          sv('line', { class: 'ref ' + (on ? 'pg-on' : 'pg-off'), x1: x, x2: x, y1: f.t, y2: f.b }),
          sv('text', { class: 'flip-lbl halo' + (on ? '' : ' off'), x: x + (end ? -6 : 6), y: f.t + 12 + 16 * (i % 3), 'text-anchor': end ? 'end' : 'start', text: on ? 'PG on' : 'PG off' })
        );
      });
    }
  }

  $('#pg').addEventListener('change', e => {
    $('#pg-state').textContent = e.target.checked ? 'on' : 'off';
    toy.pg = e.target.checked ? 1 : 0;
    if (toy.updates < LAST) S4.flips.push([toy.updates, e.target.checked]);
    else reset4(true);
    mark4();
  });
  $('#run').addEventListener('click', () => {
    if (toy.updates >= LAST) return reset4(true);
    S4.on = !S4.on;
    $('#run').textContent = S4.on ? 'Pause' : 'Run';
  });
  $('#restart').addEventListener('click', () => reset4(true));
  radios($('#speed'), 'speed', speeds.map(s => [s[0]]), i => { S4.speed = i; reset4(true); }, 0);

  // ---------------------------------------------------------------- Tabs, keyboard nav, hash sync
  const TABS = ['inputs', 'bar', 'stall'];
  const tabBtns = $$('.tab'), tablist = $('.tabs');
  let activeTab = null, was = 0, owed = 0;

  function checkGridSeen() {
    const b = $('#grid').getBoundingClientRect();
    S4.seen = b.width > 0 && b.height > 0 && b.bottom > 0 && b.top < innerHeight;
  }

  function activate(name, { focus = false, hash = true } = {}) {
    if (!TABS.includes(name)) name = 'inputs';
    if (activeTab !== name) {
      hide();
      sweeps.forEach(stop => stop());
      activeTab = name;
      tabBtns.forEach(btn => {
        const on = btn.dataset.tab === name;
        btn.setAttribute('aria-selected', on ? 'true' : 'false');
        btn.tabIndex = on ? 0 : -1;
        $('#panel-' + btn.dataset.tab).hidden = !on;
      });
      if (hash) history.replaceState(null, '', '#' + name);
      if (name === 'bar') P2.go();
      if (name === 'stall') { P4.go(); startRef(true); checkGridSeen(); was = performance.now(); owed = 0; }
      else S4.seen = false;
    }
    if (focus) $('#tab-' + name).focus();
  }

  tabBtns.forEach(btn => btn.addEventListener('click', () => activate(btn.dataset.tab)));
  tablist.addEventListener('keydown', e => {
    const i = TABS.indexOf(activeTab);
    if (e.key === 'ArrowRight') { e.preventDefault(); activate(TABS[(i + 1) % TABS.length], { focus: true }); }
    else if (e.key === 'ArrowLeft') { e.preventDefault(); activate(TABS[(i + TABS.length - 1) % TABS.length], { focus: true }); }
    else if (e.key === 'Home') { e.preventDefault(); activate(TABS[0], { focus: true }); }
    else if (e.key === 'End') { e.preventDefault(); activate(TABS[TABS.length - 1], { focus: true }); }
  });
  addEventListener('hashchange', () => { const h = location.hash.slice(1); if (TABS.includes(h)) activate(h, { hash: false }); });

  new IntersectionObserver(e => { S4.seen = activeTab === 'stall' && e[0].isIntersecting; }, { threshold: 0.1 }).observe($('#grid'));
  const loop = t => {
    const dt = was ? Math.min(100, t - was) : 0;
    was = t;
    if (activeTab === 'stall' && S4.on && S4.seen && !document.hidden) {
      owed += dt * 0.06;
      const k = Math.floor(owed);
      owed -= k;
      if (k) tick4(Math.min(k, 6));
    }
    requestAnimationFrame(loop);
  };

  // ---------------------------------------------------------------- init
  $('#net-w').textContent = $('#foot-w').textContent = int(net.size);
  load1(1); load2(0); build4(); reset4(false);
  if (calm.matches) { S4.on = false; $('#run').textContent = 'Run'; }
  activate(location.hash.slice(1), { hash: false });
  requestAnimationFrame(loop);
  document.documentElement.dataset.ready = '1';
})();
