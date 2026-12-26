/* A toy that runs the real update: a 5 x 5 grid, 9 moves (8 directions and "stay"), +1 for reaching the goal, at most 20 moves per try, random starts.
   Tables instead of networks. Policy target, g target, Retrace critic, running sd, target copies and the policy-gradient term are the same functions as above.
   Nothing is scripted: whether it stalls depends only on how fast the critic and g learn (rate) and on the policy-gradient weight (pg). Both may change while it runs. */
function makeToy({ seed = 1, rate = 0.001, pg = 0, n = 5, goal = [3, 1], envs = 16, T = 20, limit = 20, lr = 0.3 } = {}) {
  let r0 = seed >>> 0; const rnd = () => { r0 = (r0 + 0x6D2B79F5) >>> 0; let t = r0; t = Math.imul(t ^ t >>> 15, t | 1); t ^= t + Math.imul(t ^ t >>> 7, t | 61); return ((t ^ t >>> 14) >>> 0) / 4294967296; };
  const A = 9, S = n * n, D = Disco, table = () => Array.from({ length: S }, () => new Array(A).fill(0)), clip = x => Math.max(-2.5, Math.min(2.5, x));
  const L = table(), Q = table(), G = table(), Lt = table(), Qt = table(), Gt = table(), moves = []; for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) moves.push([dx, dy]);
  const end = goal[1] * n + goal[0], go = (s, a) => { const x = s % n + moves[a][0], y = Math.floor(s / n) + moves[a][1], c = v => Math.min(n - 1, Math.max(0, v)); return c(y) * n + c(x); };
  const start = () => { for (;;) { const s = Math.floor(rnd() * S); if (s !== end) return s; } }, agents = Array.from({ length: envs }, () => ({ s: start(), t: 0 })); let m1 = 0, m2 = 0, dp = 1;
  const toy = { rate, pg, updates: 0, n, A, S, goal: end, moves, policy: () => L.map(D.softmax), step };
  function step() {
    const P = L.map(D.softmax), Pt = Lt.map(D.softmax), V = P.map((p, s) => D.dot(p, Q[s])), Vt = P.map((p, s) => D.dot(p, Qt[s])), Vg = P.map((p, s) => D.dot(p, G[s])), dL = table(), dQ = table(), dG = table(), all = []; let hits = 0, spread = 0, pull = 0;
    const runs = agents.map(e => {                                        // 16 agents act for 20 moves
      const r = { s: [], a: [], rew: [], cont: [] };
      for (let t = 0; t < T; t++) { let u = rnd(), a = 0; while (a < A - 1 && (u -= P[e.s][a]) > 0) a++; const to = go(e.s, a), win = to === end, over = win || ++e.t >= limit; r.s.push(e.s); r.a.push(a); r.rew.push(win ? 1 : 0); r.cont.push(over ? 0 : 1); hits += win; e.s = over ? start() : to; if (over) e.t = 0; }
      r.s.push(e.s); r.y = D.retrace(r.a.map((a, t) => Qt[r.s[t]][a]), r.s.map(s => Vt[s]), r.rew, r.cont.map(c => 0.997 * c), r.a.map(() => 0.95)); r.adv = r.y.map((y, t) => y - Vt[r.s[t]]); all.push(...r.adv); return r;
    });
    m1 = 0.99 * m1 + 0.01 * D.mean(all); m2 = 0.99 * m2 + 0.01 * D.mean(all.map(x => x * x)); dp *= 0.99; const m = m1 / (1 - dp), sd = Math.sqrt(Math.max(0, m2 / (1 - dp) - m * m) + 1e-12) + 1e-6;      // running sd of the sampled advantage
    for (const r of runs) {
      const at = k => r.a.map((_, t) => k[r.s[t]]), nqv = r.a.map((_, t) => Qt[r.s[t]].map(q => (q - Vt[r.s[t]] - m) / sd)), target = D.policyTarget({ T, A, pi: at(P), mu: at(P), pt: at(Pt), g: at(G), gt: at(Gt), q: at(Qt), nqv, v: r.s.map(s => V[s]), a: r.a, cont: r.cont });
      r.a.forEach((a, t) => {
        const s = r.s[t], y = D.softmax(target[t]), adv = (r.adv[t] - m) / sd, w = toy.pg * D.pgWeight(0, 0, adv); spread += Math.max(...nqv[t]) - Math.min(...nqv[t]); pull += D.tv(y, y.map(() => 1 / A));
        for (let i = 0; i < A; i++) dL[s][i] += y[i] - P[s][i] + w * ((i === a ? 1 : 0) - P[s][i]);              // cross-entropy to the target, plus the one extra line
        dQ[s][a] += r.y[t] - Q[s][a]; dG[s][a] += clip(D.gTarget(G[s][a], adv, Vg[s], Vg[r.s[t + 1]], r.cont[t])) - G[s][a];
      });
    }
    const k = S / (envs * T); for (let s = 0; s < S; s++) for (let i = 0; i < A; i++) { L[s][i] += lr * k * dL[s][i]; Q[s][i] += toy.rate * k * dQ[s][i]; G[s][i] += toy.rate * k * dG[s][i]; Lt[s][i] += 0.1 * (L[s][i] - Lt[s][i]); Qt[s][i] += 0.1 * (Q[s][i] - Qt[s][i]); Gt[s][i] += 0.1 * (G[s][i] - Gt[s][i]); }
    toy.updates++; return { goals: 100 * hits / (envs * T), spread: spread / (envs * T), pull: pull / (envs * T) };      // goals per 100 moves | max - min critic advantage in running sds | distance of the target from uniform
  }
  return toy;
}
