"""Verify that disco_rule_jax.py matches disco_rule.py (PyTorch): every public
function, values and gradients, 2 to 18 actions, and episode boundaries.

Usage: python tests/test_disco_rule_jax.py   (or pytest tests/test_disco_rule_jax.py)
"""
import ast, functools, os, pathlib, sys
os.environ.update(JAX_PLATFORMS='cpu', HIP_VISIBLE_DEVICES='', CUDA_VISIBLE_DEVICES='')
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
NAMES = ('pi', 'pi_tgt', 'mu', 'g', 'g_tgt', 'q', 'v', 'adv', 'a', 'cont')


def random_case(A, seed, B=6, T=29):
    r = np.random.default_rng(seed)
    soft = lambda x: np.exp(x) / np.exp(x).sum(-1, keepdims=True)
    n = lambda *s: r.normal(size=s)
    sc = r.choice([.3, 1., 5.])
    return dict(
        pi=soft(sc * n(B, T, A)), pi_tgt=soft(sc * n(B, T, A)), mu=soft(sc * n(B, T, A)),
        g=.8 * n(B, T, A), g_tgt=.8 * n(B, T, A), q=4 * n(B, T, A), v=4 * n(B, T),
        adv=2.5 * n(B, T, A), a=r.integers(0, A, (B, T)), cont=(r.random((B, T)) > .15) * 1.,
    )


def cases():
    return {f'random, {A} actions': random_case(A, A) for A in (2, 3, 4, 6, 9, 13, 18)}


def head_case(seed=0, n=64):
    r = np.random.default_rng(seed)
    return dict(
        z=3 * r.normal(size=(n, 600)), t=2 * r.normal(size=n),
        l=-r.exponential(size=n), lm=-r.exponential(size=n), adv=2 * r.normal(size=n),
        ga=r.normal(size=n), gv=r.normal(size=n), gn=r.normal(size=n),
        disc=(r.random(n) > .2) * .997,
    )


def run_torch(dt):
    import torch, disco_rule as R
    torch.set_num_threads(4)
    dt = getattr(torch, dt)
    T = lambda v: torch.tensor(v) if v.dtype.kind == 'i' else torch.tensor(v, dtype=dt)
    o = {}
    for n, x in cases().items():
        w = [T(x[k]).requires_grad_(x[k].dtype.kind == 'f') for k in NAMES]
        y = R.policy_target(*w)
        o[f'policy_target|default|{n}'] = y
        o[f'backward|0.25|{n}'] = R.backward(w[6], w[9], .25)
        o[f'backward|1|{n}'] = R.backward(w[6], w[9], 1.)
        for k, gr in zip(NAMES, torch.autograd.grad((torch.cos(y)).sum(), [w[i] for i in range(8)])):
            o[f'grad policy_target|{k}|{n}'] = gr
        z = torch.log(T(x['pi']) + 1e-6).requires_grad_()
        L = -(torch.softmax(y, -1).detach() * torch.log_softmax(z, -1)).sum(-1)
        o[f'cross-entropy|value|{n}'] = L
        o[f'cross-entropy|gradient|{n}'] = torch.autograd.grad(L.sum(), z)[0]
    h = {k: T(v) for k, v in head_case().items()}
    o['g_target|default|random'] = R.g_target(h['ga'], h['adv'], h['gv'], h['gn'], h['disc'])
    z, l = h['z'].requires_grad_(), h['l'].requires_grad_()
    L = R.g_loss(z, h['t'])
    o['g_value|value|random'] = R.g_value(z)
    o['g_value|gradient|random'] = torch.autograd.grad(torch.cos(R.g_value(z)).sum(), z)[0]
    o['g_loss|value|random'] = L
    o['g_loss|gradient|random'] = torch.autograd.grad(L.sum(), z)[0]
    L = R.policy_gradient(l, h['lm'], h['adv'])
    o['policy_gradient|value|random'] = L
    o['policy_gradient|gradient|random'] = torch.autograd.grad(L.sum(), l)[0]
    return {k: v.detach().numpy() for k, v in o.items()}


def run_jax(dt):
    import jax
    jax.config.update('jax_enable_x64', dt == 'float64')
    import jax.numpy as jnp, disco_rule_jax as R
    T = lambda v: jnp.asarray(v, dtype=None if v.dtype.kind == 'i' else dt)
    sg = jax.lax.stop_gradient
    ce = lambda z, y: -(sg(jax.nn.softmax(y, -1)) * jax.nn.log_softmax(z, -1)).sum(-1)
    obj = lambda w, a, cont: jnp.cos(R.policy_target(*w, a, cont)).sum()

    @jax.jit
    def per_case(w):
        y = R.policy_target(*w)
        z = jnp.log(w[0] + 1e-6)
        return (
            y, R.backward(w[6], w[9], .25), R.backward(w[6], w[9], 1.),
            jax.vmap(lambda *u: R.policy_target(*u))(*w),
            ce(z, y), jax.grad(lambda z: ce(z, y).sum())(z),
            jax.grad(obj)(tuple(w[:8]), w[8], w[9]),
        )

    o = {}
    for n, x in cases().items():
        y, b1, b2, yv, L, G, gt = per_case([T(x[k]) for k in NAMES])
        assert np.abs(yv - y).max() < (1e-12 if dt == 'float64' else 2e-5), 'vmap differs from batching'
        o.update({
            f'policy_target|default|{n}': y, f'backward|0.25|{n}': b1, f'backward|1|{n}': b2,
            f'cross-entropy|value|{n}': L, f'cross-entropy|gradient|{n}': G,
        })
        o.update({f'grad policy_target|{k}|{n}': gr for k, gr in zip(NAMES, gt)})
    h = {k: T(v) for k, v in head_case().items()}
    o['g_target|default|random'] = jax.jit(R.g_target)(h['ga'], h['adv'], h['gv'], h['gn'], h['disc'])
    o['g_value|value|random'] = R.g_value(h['z'])
    o['g_value|gradient|random'] = jax.grad(lambda z: jnp.cos(R.g_value(z)).sum())(h['z'])
    o['g_loss|value|random'] = jax.jit(R.g_loss)(h['z'], h['t'])
    o['g_loss|gradient|random'] = jax.grad(lambda z: R.g_loss(z, h['t']).sum())(h['z'])
    o['policy_gradient|value|random'] = R.policy_gradient(h['l'], h['lm'], h['adv'])
    o['policy_gradient|gradient|random'] = jax.grad(lambda l: R.policy_gradient(l, h['lm'], h['adv']).sum())(h['l'])
    o = {k: np.asarray(v) for k, v in o.items()}
    assert all(v.dtype == dt for v in o.values()), 'a result left the requested precision'
    return o


@functools.lru_cache
def deviations(dt):
    """Largest absolute difference per function, against PyTorch in float64."""
    r, j = run_torch('float64'), run_jax(dt)
    assert r.keys() == j.keys()
    d = {}
    for k in r:
        assert r[k].shape == j[k].shape and np.isfinite(j[k]).all(), k
        f = k.split('|')[0] + ('' if k.split('|')[1] != 'gradient' else ', gradient')
        d[f] = max(d.get(f, 0.), float(np.abs(r[k] - j[k]).max()))
    sm = lambda x: np.exp(x - x.max(-1, keepdims=True)) / np.exp(x - x.max(-1, keepdims=True)).sum(-1, keepdims=True)
    p = [k for k in r if k.startswith('policy_target')]
    d['softmax(policy_target)'] = max(float(np.abs(sm(r[k]) - sm(j[k].astype(np.float64))).max()) for k in p)
    return d


def test_float64_matches_pytorch():
    bad = {k: v for k, v in deviations('float64').items() if not v < 1e-6}
    assert not bad, bad


def test_float32_is_close():
    d = deviations('float32')
    assert d['softmax(policy_target)'] < 1e-5 and max(d.values()) < 1e-3, d


def test_constants_and_names():
    import disco_rule_jax as R
    src = pathlib.Path(ROOT, 'disco_rule.py').read_text()
    t = ast.parse(src)
    fn = lambda tree: {n.name: [a.arg for a in n.args.args] for n in tree.body if isinstance(n, ast.FunctionDef)}
    u = ast.parse(pathlib.Path(ROOT, 'disco_rule_jax.py').read_text())
    assert fn(t) == fn(u)
    val = {
        n.targets[0].id: eval(compile(ast.Expression(n.value), '', 'eval'))
        for n in t.body
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id in ('C', 'CG')
    }
    assert val == dict(C=R.C, CG=R.CG)


def test_episode_end_blocks_information():
    """Nothing after an episode end may change the target before it."""
    import disco_rule_jax as R
    x = random_case(5, 1)
    x['cont'][:, 10] = 0
    y = np.asarray(R.policy_target(*[x[k] for k in NAMES]))
    x['v'][:, 11:] += 3
    x['g'][:, 11:] -= 1
    z = np.asarray(R.policy_target(*[x[k] for k in NAMES]))
    assert np.array_equal(y[:, :11], z[:, :11]) and np.abs(y[:, 11:] - z[:, 11:]).max() > .1


if __name__ == '__main__':
    import jax
    test_constants_and_names()
    test_episode_end_blocks_information()
    a, b = deviations('float64'), deviations('float32')
    C = cases()
    print(
        f'JAX {jax.__version__}: {len(C)} input sets, {sum(x["v"].size for x in C.values()):,} states, '
        f'2 to 18 actions, {int(sum((x["cont"] == 0).sum() for x in C.values())):,} episode ends\n'
        f'largest absolute difference from PyTorch float64{"":8s}JAX float64   JAX float32'
    )
    for k in a:
        print(f'  {k:52s} {a[k]:.1e}       {b[k]:.1e}')
    test_float64_matches_pytorch()
    test_float32_is_close()
    print('all passed')
