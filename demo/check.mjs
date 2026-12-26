// Runs the JavaScript that ships inside demo/index.html and compares it with precomputed Python/JAX reference numbers in demo/reference.json.   usage: node demo/check.mjs
import fs from 'node:fs'; import path from 'node:path'; import { fileURLToPath } from 'node:url';
const here = path.dirname(fileURLToPath(import.meta.url)), html = fs.readFileSync(path.join(here, 'index.html'), 'utf8'), ref = JSON.parse(fs.readFileSync(path.join(here, 'reference.json'), 'utf8'));
const block = id => { const m = html.match(new RegExp(`<script id="${id}"[^>]*>([\\s\\S]*?)</script>`)); if (!m) throw Error('no script block ' + id); return m[1]; };
const D = new Function(block('engine') + '\nreturn Disco;')(), data = JSON.parse(block('data')), net = D.makeNet(D.f32(data.weights)), LIMIT = 1e-5;
const worst = {}, cen = x => { const m = D.mean(x); return x.map(v => v - m); }, gap = (x, y) => Math.max(...x.map((v, i) => Math.abs(v - y[i]))), note = (k, v) => { worst[k] = Math.max(worst[k] ?? 0, v); if (!Number.isFinite(v)) throw Error('not a number: ' + k); };
const both = (k, js, py) => { note(k + ', probabilities', gap(D.softmax(js), D.softmax(py))); note(k + ', logits', gap(js, py)); };
let cases = 0, steps = 0, moved = []; const t0 = performance.now();
for (const s of ref.states) {
  const u = D.decode(s.r), G = net.gate(u.h), tail = net.tail(u), base = net.first(u, G, tail);
  for (const c of s.cases) {
    const w = D.edit(u, c.edit), late = c.edit.dV || c.edit.end != null, y = net.first(w, G, late ? undefined : tail); cases++;      // the shortcut used while a slider moves is what gets tested
    both(Object.keys(c.edit).length ? 'network vs JAX reference, edited inputs' : 'network vs JAX reference, logged inputs', y, c.net); both('formula vs disco_rule.py', D.policyTarget(w)[0], c.rule);
    if (Object.keys(c.edit).length) moved.push(D.tv(D.softmax(y), D.softmax(base)));
    if (c.net_all) { const all = net.all(u, G); all.forEach((l, t) => { steps++; both('network vs JAX reference, every step', l, c.net_all.slice(t * u.A, (t + 1) * u.A)); both('network vs target logged in training (float32)', l, c.logged.slice(t * u.A, (t + 1) * u.A)); }); }
  }
}
const e = ref.extra; note('Retrace vs rlax', gap(D.retrace(e.retrace.q, e.retrace.v, e.retrace.r, e.retrace.disc, e.retrace.c), e.retrace.out)); note('g target vs disco_rule.py', gap(e.g.ga.map((x, i) => D.gTarget(x, e.g.adv[i], e.g.vg[i], e.g.vn[i], e.g.disc[i])), e.g.out)); note('policy-gradient term vs disco_rule.py', gap(e.pg.lp.map((x, i) => -D.pgWeight(x, e.pg.lm[i], e.pg.adv[i]) * x), e.pg.out));
// the state with the largest reaction to the return: the page must reproduce the number measured in Python over all logged states
{ const s = data.one.find(x => x.worst), u = D.decode(s.r), G = net.gate(u.h), tail = net.tail(u), p = D.softmax(net.first(u, G, tail)); let top = 0; for (let v = -4; v <= 4; v++) top = Math.max(top, D.tv(D.softmax(net.first(D.edit(u, { ret: v }), G, tail)), p)); note('largest reaction to the return vs the Python survey', Math.abs(top - data.fleet.worst[5])); }
// the toy really stalls, and the extra line really ends the stall
const makeToy = new Function(block('engine') + block('toy-code') + '\nreturn makeToy;')(), toy = (rate, on) => D.mean([1, 2, 3].map(seed => { const t = makeToy({ seed, rate, pg: on === 0 ? 1 : 0 }), y = []; for (let i = 0; i < 600; i++) { if (i === on) t.pg = 1; y.push(t.step().goals); } return D.mean(y.slice(-50)); })), T = { slow: toy(0.001), slowPG: toy(0.001, 300), fast: toy(0.5), fastPG: toy(0.5, 300) };
if (!(T.slow < 8 && T.slowPG > 3 * T.slow && T.fast > 2 * T.slow)) throw Error('the toy no longer shows the stall: ' + JSON.stringify(T));
if (JSON.stringify([D.C, D.CG]) !== JSON.stringify([ref.C, ref.CG])) throw Error('constants differ from disco_rule.py');
console.log(`${ref.states.length} logged states (${steps} steps), 2 to 18 actions, ${cases} cases, ${net.size.toLocaleString('en')} weights, ${((performance.now() - t0) / 1e3).toFixed(1)} s`); console.log(`the edits move the network's target by ${D.mean(moved).toFixed(3)} on average (total variation), so the comparison is not trivial\n\nlargest absolute difference`);
for (const [k, v] of Object.entries(worst)) console.log(`  ${v.toExponential(1).padEnd(9)} ${k}`);
console.log(`\ntoy, goals per 100 moves around update 575, 3 seeds: slow critic ${T.slow.toFixed(1)}, slow critic with the extra line from update 300 ${T.slowPG.toFixed(1)}, fast critic ${T.fast.toFixed(1)}, fast critic with the line ${T.fastPG.toFixed(1)}`);
const bad = Object.entries(worst).filter(([k, v]) => !(v < (k.endsWith('logits') ? 1e-4 : LIMIT))); if (bad.length) { console.error('\nFAILED: ' + bad.map(x => x[0]).join('; ')); process.exit(1); } console.log(`\nall below ${LIMIT} on probabilities: passed`);
