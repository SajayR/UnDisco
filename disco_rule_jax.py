"""Closed-form extraction of DeepMind's Disco103 update rule (JAX).

Plain-JAX twin of `disco_rule.py` with identical function names, signatures,
and 19 fitted constants covering discrete action spaces of 2 to 18 actions.

Usage (from the repository root):
    from disco_rule_jax import policy_target, g_target, g_value, g_loss, policy_gradient

`policy_target` produces target logits; wrap them in `jax.lax.stop_gradient`
and train the policy toward `softmax(logits)` by cross-entropy. `g_target`
produces a regression target for `g(s, a)`, a learned per-action scalar tracking
how good that action has been lately (positive is good). Represent `g` with a
600-bin categorical head (`g_value`, `g_loss`) rather than a scalar head: a
scalar head kept most of its Breakout score but lost roughly a third of its
Space Invaders score regardless of loss weight.

    score(a) = k + a (pi + pi_tgt) + m mu + d (g + g_tgt) + b (adv - mean adv) + q slog Q
               (soft-floored at 0)
    good(s)  = v slog V + zeta E_pi[g + g_tgt],
               smoothed backwards: good_bar[t] = 3/4 good[t] + 1/4 cont[t] good_bar[t+1]
    bend(s)  = K sigmoid(g0 + good_bar + e 2^-(steps left)
                         + c1 (max adv - min adv) + c2 (g + g_tgt)(a_taken))
    logit(a) = 0.8 score(a) - G * hinge(bend(s) - score(a))

Each action's score is compared against a state-dependent bar `bend(s)` that
rises when things are going well. Below the bar the slope is `0.8 + G ≈ 3.2`,
and above it the slope is `0.8`, so actions below the bar are pushed down about
four times harder than actions above it are pulled up.

Constants and inputs:
- The 14 policy constants (`C`) and 5 memory constants (`CG`) were fitted to
  imitate Disco103's logged targets across 8 environments (not directly to
  maximise return). Five structural constants were fixed by hand: upper slope
  0.8, hinge width 0.15, look-ahead 1/4, floor width 0.2, and end decay 1/2.
- Key inputs are a Retrace critic and an EMA target network (rate 0.1).
  `adv = (Q - V) / sd`, where `Q` and `V` come from the target critic and `sd`
  is the running standard deviation of the sampled Retrace advantage (decay
  0.99), not of `Q - V`. While the critic is flat, `Q - V` stays small relative
  to `sd` so `adv` stays near 0. `v = E_pi[Q]` comes from the online critic,
  and `adv_retrace = (Retrace target - V - running mean) / sd`.
- Shapes are `[..., T, A]` per action and `[..., T]` per step, with `T` along
  the unroll. `cont` is 0 where the episode ends after the step and 1 otherwise.
  Every function accepts arbitrary leading batch dimensions and works under
  `jax.jit`, `jax.vmap`, and `jax.grad`.
"""
import jax, jax.numpy as jnp

C = dict(k=0.60, a=1.40, m=0.52, d=0.78, b=0.55, q=0.32, G=2.38, K=5.50, g0=-1.65, v=0.36, zeta=0.66, e=0.58, c1=0.11, c2=0.14)
CG = dict(adv=0.178, keep=0.881, base=0.092, boot=0.035, const=0.004)
slog = lambda x: jnp.sign(x) * jnp.log1p(jnp.abs(x))

def backward(x, cont, w):
    """Backward recursion y[t] = x[t] + w * cont[t] * y[t+1], reset at episode ends."""
    def step(y, xc): y = xc[0] + w * (xc[1] > 0) * y; return y, y
    x = jnp.moveaxis(x, -1, 0); return jnp.moveaxis(jax.lax.scan(step, jnp.zeros_like(x[0]), (x, jnp.moveaxis(cont, -1, 0)), reverse=True)[1], 0, -1)

def policy_target(pi, pi_tgt, mu, g, g_tgt, q, v, adv, a, cont, c=C):
    """Compute target policy logits [..., T, A].

    pi, pi_tgt, mu: online, target-network, and behaviour policies.
    q: target critic Q(s, a); v: online critic E_pi[Q].
    adv: (q - E_pi[q]) / running std of the Retrace advantage; a: taken actions.
    """
    G2 = g + g_tgt; s = c['k'] + c['a'] * (pi + pi_tgt) + c['m'] * mu + c['d'] * G2 + c['b'] * (adv - adv.mean(-1, keepdims=True)) + c['q'] * slog(q); s = 0.2 * jax.nn.softplus(s / 0.2)
    good = 0.75 * backward(c['v'] * slog(v) + c['zeta'] * (pi * G2).sum(-1), cont, 0.25); left = backward(jnp.ones_like(v), cont, 1.0)
    bend = c['K'] * jax.nn.sigmoid(c['g0'] + good + c['e'] * 0.5 ** left + c['c1'] * jnp.minimum(adv.max(-1) - adv.min(-1), 8) + c['c2'] * jnp.take_along_axis(G2, a[..., None], -1)[..., 0])
    return 0.8 * s - c['G'] * 0.15 * jax.nn.softplus((bend[..., None] - s) / 0.15)

def g_target(g_a, adv_retrace, v_g, v_g_next, disc, c=CG):
    """Compute the leaky running-average target for g(s, a_taken).

    g_a: g(s, a_taken); adv_retrace: Retrace advantage in running stds;
    v_g: E_pi[g(s)]; v_g_next: E_pi[g(s')]; disc: discount * cont.
    """
    return c['keep'] * g_a + c['adv'] * jnp.clip(adv_retrace, -4, 4) + c['base'] * v_g - c['boot'] * disc * v_g_next + c['const']

GMAX, BINS, SIGMA = 2.5, 600, 0.5
def g_value(logits):
    """Expected value of the 600-bin g-head logits [..., BINS]."""
    return jax.nn.softmax(logits, -1) @ jnp.linspace(-GMAX, GMAX, BINS, dtype=logits.dtype)

def g_loss(logits_a, target):
    """KL divergence from a Gaussian target around `target` to the taken action's bin logits."""
    x = jnp.linspace(-GMAX, GMAX, BINS, dtype=logits_a.dtype); t = jax.nn.log_softmax(-(x - jnp.clip(jax.lax.stop_gradient(target), -GMAX, GMAX)[..., None]) ** 2 / (2 * SIGMA ** 2), -1)
    return (jnp.exp(t) * (t - jax.nn.log_softmax(logits_a, -1))).sum(-1)

def policy_gradient(logp_a, logmu_a, adv_retrace):
    """Importance-weighted policy-gradient loss (add with weight 1).

    Without this term Disco103 still solves Catch and CartPole, but needs 2-3x
    as many updates and can exhaust the step budget at low replay ratios.
    adv_retrace is the Retrace advantage in running standard deviations.
    """
    return -jax.lax.stop_gradient(jnp.minimum(jnp.exp(logp_a - logmu_a), 1.) * adv_retrace) * logp_a

def constants(path):
    import json, pathlib; J = json.loads(pathlib.Path(path).read_text()); z = J['gz']; return dict(zip(C, J['theta'])), dict(adv=z[0], keep=z[1], base=z[2], boot=z[3], const=-z[4])
