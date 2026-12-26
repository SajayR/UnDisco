/* Disco103's policy-target path and its readable stand-in, in plain JavaScript. No dependencies, works in browsers and in node.
   Net    : DeepMind's policy-target network (embedding, input builder, backward LSTM, head).
   Rule   : the 14-constant formula, matching disco_rule.py.
   Sign   : g is positive = good. The network's own scalar z is negative = good, so g = -z.
   An "unroll" u is one stretch of experience, first step first:
     T, A                          number of steps and actions
     pi, mu, pt, g, gt, q, qv, nqv [T][A]   online / behaviour / target policy, g and its target-network copy, target critic Q, Q - V, (Q - V) in running sds
     v [T+1]                       state value of the online critic
     a, rew, cont, adv, nadv [T]   action taken, reward, 0 where the episode ends, sampled (Retrace) advantage, the same in running sds
     y, yt [T+1]                   scalar read-out of the network's y prediction (online, target copy)
     last                          {g, gmin, gt, gtmin}: policy mean and minimum of g one step after the unroll                                              */
const Disco = (() => {
  const slog = x => Math.sign(x) * Math.log1p(Math.abs(x)), unslog = x => Math.sign(x) * Math.expm1(Math.abs(x));
  const sigmoid = x => 1 / (1 + Math.exp(-x)), softplus = x => x > 0 ? x + Math.log1p(Math.exp(-x)) : Math.log1p(Math.exp(x));
  const sum = x => { let s = 0; for (const v of x) s += v; return s; }, mean = x => sum(x) / x.length, dot = (x, y) => { let s = 0; for (let i = 0; i < x.length; i++) s += x[i] * y[i]; return s; };
  const softmax = l => { const m = Math.max(...l), e = Array.from(l, x => Math.exp(x - m)), s = sum(e); return e.map(x => x / s); };
  const tv = (p, q) => { let s = 0; for (let i = 0; i < p.length; i++) s += Math.abs(p[i] - q[i]); return s / 2; };          // share of probability that changes hands
  const kl = (p, q) => { let s = 0; for (let i = 0; i < p.length; i++) if (p[i] > 0) s += p[i] * Math.log(p[i] / Math.max(q[i], 1e-300)); return s; };

  // ---------------------------------------------------------------- the formula: 14 constants, 5 more for g
  const C = { k: 0.60, a: 1.40, m: 0.52, d: 0.78, b: 0.55, q: 0.32, G: 2.38, K: 5.50, g0: -1.65, v: 0.36, zeta: 0.66, e: 0.58, c1: 0.11, c2: 0.14 };
  const CG = { adv: 0.178, keep: 0.881, base: 0.092, boot: 0.035, const: 0.004 };
  function score(u, t, c = C) {
    const m = mean(u.nqv[t]);
    return Array.from({ length: u.A }, (_, a) => 0.2 * softplus((c.k + c.a * (u.pi[t][a] + u.pt[t][a]) + c.m * u.mu[t][a] + c.d * (u.g[t][a] + u.gt[t][a]) + c.b * (u.nqv[t][a] - m) + c.q * slog(u.q[t][a])) / 0.2));
  }
  function bends(u, c = C) {                                              // one number per step: the bar every action is compared with
    const out = []; let good = 0, left = 0;
    for (let t = u.T - 1; t >= 0; t--) {
      const on = t < u.T - 1 && u.cont[t] > 0 ? 1 : 0, G2 = u.pi[t].map((_, a) => u.g[t][a] + u.gt[t][a]);
      good = c.v * slog(u.v[t]) + c.zeta * dot(u.pi[t], G2) + 0.25 * on * good; left = 1 + on * left;
      const spread = Math.min(Math.max(...u.nqv[t]) - Math.min(...u.nqv[t]), 8);
      out[t] = c.K * sigmoid(c.g0 + 0.75 * good + c.e * 0.5 ** left + c.c1 * spread + c.c2 * G2[u.a[t]]);
    }
    return out;
  }
  const hinge = (s, bend, c = C) => 0.8 * s - c.G * 0.15 * softplus((bend - s) / 0.15);
  function policyTarget(u, c = C) { const b = bends(u, c); return b.map((bend, t) => score(u, t, c).map(s => hinge(s, bend, c))); }          // logits [T][A]
  const gTarget = (gA, adv, vg, vgNext, disc, c = CG) => c.keep * gA + c.adv * Math.min(4, Math.max(-4, adv)) + c.base * vg - c.boot * disc * vgNext + c.const;
  const pgWeight = (logp, logmu, adv) => Math.min(1, Math.exp(logp - logmu)) * adv;                 // the policy-gradient loss is -pgWeight * log pi(a)
  function retrace(qa, v, r, disc, c) {                                   // targets for Q(s_t, a_t). disc = gamma * cont, c = lambda * min(1, pi / mu)
    const T = r.length, y = new Array(T); y[T - 1] = r[T - 1] + disc[T - 1] * v[T];
    for (let t = T - 1; t > 0; t--) y[t - 1] = r[t - 1] + disc[t - 1] * (v[t] + c[t] * (y[t] - qa[t])); return y;
  }

  // ---------------------------------------------------------------- the network
  const SHAPES = [['e1w', 18, 16], ['e1b', 16], ['e2w', 32, 2], ['e2b', 2], ['Lw', 283, 1024], ['Lb', 1024], ['Gw', 128, 256], ['Gb', 256], ['Cx', 256, 16], ['U', 2, 16], ['Ub', 2, 16], ['Cb', 16], ['w', 16], ['b0', 1]];
  function makeNet(buf) {
    const P = {}; let o = 0; for (const [n, ...s] of SHAPES) { const k = s.reduce((x, y) => x * y); P[n] = buf.subarray(o, o += k); } if (o !== buf.length) throw Error('weight count ' + buf.length + ' instead of ' + o);
    const lin = (x, w, b, n, out = new Float64Array(n), skip = 0) => { out.set(b); for (let i = 0; i < x.length; i++) { const v = x[i]; if (v !== 0) for (let j = 0, k = (i + skip) * n; j < n; j++, k++) out[j] += v * w[k]; } return out; };      // b + x w[skip:]
    const relu = x => x.map(v => v > 0 ? v : 0);
    const conv = (rows, w, b, n) => { const m = rows[0].map((_, i) => rows.reduce((s, r) => s + r[i], 0) / rows.length); return rows.map(r => lin([...r, ...m], w, b, n)); };     // every action sees itself and the mean over actions
    const embed = S => conv(conv(S.map(r => Array.from(r)), P.e1w, P.e1b, 16).map(relu).map(r => Array.from(r)), P.e2w, P.e2b, 2).map(relu);
    function features(u, t) {                                             // 9 numbers per action, 27 per step
      const a = u.a[t], z = u.g[t].map(x => -x), zt = u.gt[t].map(x => -x), end = t === u.T - 1, L = u.last;
      const S = Array.from({ length: u.A }, (_, i) => [u.pi[t][i], u.mu[t][i], u.pt[t][i], z[i], zt[i], slog(u.q[t][i]), slog(u.qv[t][i]), u.nqv[t][i], i === a ? 1 : 0]), e = embed(S);
      const n = (k, l, m) => end ? [-L[l], -L[m]] : [-dot(u.pi[t + 1], u[k][t + 1]), -Math.min(...u[k][t + 1])], [z1, zm1] = n('g', 'g', 'gmin'), [zt1, ztm1] = n('gt', 'gt', 'gtmin');
      const X = [u.pi[t][a], u.mu[t][a], slog(u.rew[t]), u.cont[t], slog(u.v[t]), slog(u.v[t + 1]), slog(u.adv[t]), u.nadv[t], u.pt[t][a], u.y[t], u.y[t + 1], u.yt[t], u.yt[t + 1], z[a], dot(u.pi[t], z), z1, Math.max(...z), zm1,
        zt[a], dot(u.pi[t], zt), zt1, Math.max(...zt), ztm1, mean(e.map(x => x[0])), mean(e.map(x => x[1])), e[a][0], e[a][1]];
      return { S, X, e };
    }
    const gate = h => lin(h, P.Gw, P.Gb, 256), zero = () => ({ h: new Float64Array(256), c: new Float64Array(256) }), buf4 = new Float64Array(1024);
    function step(u, t, next) {                                           // the LSTM reads the unroll backwards and forgets at episode ends
      const f = features(u, t), keep = u.cont[t], out = zero();
      const g = lin(f.X, P.Lw, keep ? next.rec ??= lin(next.h, P.Lw, P.Lb, 1024, undefined, 27) : P.Lb, 1024, buf4);      // rec: the part that comes from later steps, kept because a slider usually changes step 0 only
      for (let i = 0; i < 256; i++) { const c = sigmoid(g[512 + i] + 1) * next.c[i] * keep + sigmoid(g[i]) * Math.tanh(g[256 + i]); out.c[i] = c; out.h[i] = sigmoid(g[768 + i]) * Math.tanh(c); }
      return { state: out, e: f.e };
    }
    function head(state, G, e) {                                          // 16 bent lines, one weighted sum
      const x = state.h.map((v, i) => v * G[i]), c = lin(x, P.Cx, P.Cb, 16), m = [mean(e.map(r => r[0])), mean(e.map(r => r[1]))]; for (let k = 0; k < 16; k++) c[k] += m[0] * P.Ub[k] + m[1] * P.Ub[16 + k];
      return e.map(r => { let s = P.b0[0]; for (let k = 0; k < 16; k++) { const v = c[k] + r[0] * P.U[k] + r[1] * P.U[16 + k]; if (v > 0) s += v * P.w[k]; } return s; });
    }
    const tail = u => { const z = u.cont.indexOf(0); let s = zero(); for (let t = z < 0 ? u.T - 1 : z; t > 0; t--) s = step(u, t, s).state; return s; };          // LSTM state just after step 0 (nothing after an episode end can matter); reusable while only step 0 changes
    const first = (u, G, s = tail(u)) => { const o = step(u, 0, s); return head(o.state, G, o.e); };                     // logits of step 0
    const all = (u, G) => { const out = []; let s = zero(); for (let t = u.T - 1; t >= 0; t--) { const o = step(u, t, s); s = o.state; out[t] = head(s, G, o.e); } return out; };
    return { gate, tail, first, all, size: buf.length };
  }

  // ---------------------------------------------------------------- logged states and what-if edits
  const f32 = s => { const b = typeof Buffer !== 'undefined' ? Uint8Array.from(Buffer.from(s, 'base64')) : Uint8Array.from(atob(s), c => c.charCodeAt(0)); return new Float32Array(b.buffer); };
  function decode(r) {                                                    // {T, A, S, X, h, sd, m}: the network's logged inputs, turned back into plain quantities
    const { T, A } = r, S = f32(r.S), X = f32(r.X), col = (i, f = x => x) => Array.from({ length: T }, (_, t) => Array.from({ length: A }, (_, a) => f(S[(t * A + a) * 9 + i]))), row = (i, f = x => x) => Array.from({ length: T }, (_, t) => f(X[t * 27 + i])), end = i => X[(T - 1) * 27 + i], neg = x => -x;
    return { T, A, sd: r.sd, m: r.m, h: f32(r.h), pi: col(0), mu: col(1), pt: col(2), g: col(3, neg), gt: col(4, neg), q: col(5, unslog), qv: col(6, unslog), nqv: col(7), a: col(8).map(x => x.indexOf(1)), rew: row(2, unslog), cont: row(3), v: [...row(4, unslog), unslog(end(5))],
      adv: row(6, unslog), nadv: row(7), y: [...row(9), end(10)], yt: [...row(11), end(12)], last: { g: -end(15), gmin: -end(17), gt: -end(20), gtmin: -end(22) } };
  }
  const copy = u => ({ ...u, ...Object.fromEntries(['pi', 'mu', 'pt', 'g', 'gt', 'q', 'qv', 'nqv'].map(k => [k, u[k].map(x => x.slice())])), ...Object.fromEntries(['rew', 'cont', 'v', 'adv', 'nadv'].map(k => [k, u[k].slice()])) });
  /* edits of step 0:  ret = new sampled advantage of the taken action (running sds) | aq = {action: new critic advantage (running sds)}, V stays | g = {action: new g}, the target-network copy moves along
     edits from step 0 on:  dV = added to V and to every Q | end = n: the episode ends after n more steps */
  function edit(u, { ret, aq = {}, g = {}, dV, end } = {}) {
    const w = copy(u);
    if (ret != null) { w.nadv[0] = ret; w.adv[0] = ret * u.sd + u.m; }
    for (const [a, x] of Object.entries(aq)) { const n = x * u.sd + u.m; w.q[0][a] += n - w.qv[0][a]; w.qv[0][a] = n; w.nqv[0][a] = x; }
    for (const [a, x] of Object.entries(g)) { w.gt[0][a] += x - w.g[0][a]; w.g[0][a] = x; }
    if (dV) { w.v = w.v.map(x => x + dV); w.q = w.q.map(r => r.map(x => x + dV)); }
    if (end != null) w.cont[end - 1] = 0; return w;
  }
  return { C, CG, slog, unslog, sigmoid, softplus, softmax, tv, kl, sum, mean, dot, score, bends, hinge, policyTarget, gTarget, pgWeight, retrace, makeNet, decode, edit, f32, SHAPES };
})();
