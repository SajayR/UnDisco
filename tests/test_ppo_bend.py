"""Tests for ppo_bend.py: python tests/test_ppo_bend.py [fast]   (CPU only)"""
import os, sys, warnings
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import disco_rule as D
import ppo_bend as P


def roll(A, seed, T=48, E=5):
    r = torch.Generator().manual_seed(seed)
    n = lambda *s: torch.randn(*s, generator=r, dtype=torch.float64)
    return (
        torch.softmax(n(T, E, A) * 2, -1), n(T, E, A) * 3, n(T, E, A),
        torch.randint(0, A, (T, E), generator=r), n(T, E),
        (torch.rand(T, E, generator=r) < .06).double(),
    )


def test_same_rule_as_disco_rule():
    """bend_logits and memory target match disco_rule when online, target, and acting policies coincide."""
    C = dict(
        k=P.K, a=P.POLICY / 3, m=P.POLICY / 3, d=P.MEMORY, b=P.ADV, q=P.Q,
        G=P.DROP, K=P.BAR, g0=P.BAR0, v=P.V, zeta=P.GOOD, e=P.END, c1=P.RANGE, c2=P.TAKEN,
    )
    G = dict(adv=P.NEW, keep=P.KEEP, base=P.BASE, boot=P.BOOT, const=P.CONST)
    # 4-digit constants in ppo_bend.py match the 2/3-digit defaults in disco_rule.py
    assert abs(P.POLICY - (2 * D.C['a'] + D.C['m'])) < 0.01
    for k in ('k', 'd', 'b', 'q', 'G', 'K', 'g0', 'v', 'zeta', 'e', 'c1', 'c2'):
        assert abs(C[k] - D.C[k]) < 0.01, k
    for k in G:
        assert abs(G[k] - D.CG[k]) < 0.001, k

    t = lambda x: x.transpose(0, 1)
    for A in (2, 3, 6, 18):
        pi, q, g, a, adv, d = roll(A, A)
        sd = adv.std(unbiased=False) + 1e-6
        v = (pi * q).sum(-1)
        vg = (pi * g).sum(-1)
        z = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
        x = torch.softmax(P.bend_logits(pi, q, g, a, sd, 1 - d), -1)
        y = t(torch.softmax(D.policy_target(
            t(pi), t(pi), t(pi), t(g), t(g), t(q), t(v), t((q - v[..., None]) / sd), t(a), t(1 - d), C,
        ), -1))
        assert (x - y).abs().max() < 1e-12, (x - y).abs().max()
        b = P.Bend(4, A).double()
        m = b.targets(pi, q, g, a, adv, d)[1]
        w = D.g_target(g.gather(-1, a[..., None])[..., 0], z, vg, torch.cat([vg[1:], vg[-1:]]), 1 - d, G).clamp(-2.5, 2.5)
        assert (m - w).abs().max() < 1e-7, (m - w).abs().max()


def test_bend_is_asymmetric():
    """Slope 0.8 above the bar and 3.18 below it: four times steeper."""
    s = torch.linspace(0, 6, 601, dtype=torch.float64)
    y = P.bend(s, 3.)
    r = torch.diff(y) / torch.diff(s)
    assert abs(r[50] - 3.176) < 1e-3 and abs(r[-50] - .8) < 1e-3 and (torch.diff(r) < 1e-9).all()


def test_episode_ends_cut_the_look_ahead():
    pi, q, g, a, adv, d = roll(4, 1)
    d[:] = 0
    d[20] = 1
    x = P.bend_logits(pi, q, g, a, 1., 1 - d)
    q2, g2 = q.clone(), g.clone()
    q2[21:] += 5
    g2[21:] += 1
    y = P.bend_logits(pi, q2, g2, a, 1., 1 - d)
    assert torch.equal(x[:21], y[:21]) and not torch.equal(x[21:], y[21:])


def test_loss_moves_the_policy_to_the_target():
    torch.manual_seed(0)
    b = P.Bend(8, 3)
    lg = torch.zeros(6, 3, requires_grad=True)
    tg = torch.log_softmax(torch.randn(6, 3), -1)
    o = torch.optim.Adam([lg, *b.parameters()], .05)
    h, a, ret, mem = torch.randn(6, 8), torch.tensor([0, 1, 2, 0, 1, 2]), torch.randn(6), torch.randn(6).clamp(-2, 2)
    for _ in range(600):
        l = b.loss(h, torch.log_softmax(lg, -1), a, ret, tg, mem)
        o.zero_grad()
        l.backward()
        o.step()
    q, g = b(h)
    i = torch.arange(6)
    assert (torch.softmax(lg, -1) - tg.exp()).abs().max() < .01
    assert (q[i, a] - ret).abs().max() < .05
    assert (g[i, a] - mem).abs().max() < .1


def test_one_sided_only_sharpens():
    """one_sided=True: no pull where target is flatter than policy, same pull elsewhere."""
    torch.manual_seed(1)
    sharp, flat = torch.tensor([3., 0., 0.]), torch.tensor([.5, 0., 0.])
    tg = torch.log_softmax(torch.stack([sharp, flat]), -1)
    h, a, z = torch.zeros(2, 8), torch.tensor([0, 1]), torch.zeros(2)
    G = []
    for one in (False, True):
        b = P.Bend(8, 3, one_sided=one)
        lg = torch.tensor([[1., 0., 0.], [1., 0., 0.]], requires_grad=True)
        b.loss(h, torch.log_softmax(lg, -1), a, z, tg, z).backward()
        G.append(lg.grad)
    assert torch.equal(G[0][0], G[1][0]) and G[0][1].abs().max() > .01 and (G[1][1] == 0).all()


def test_no_warnings():
    """Also with vector environments that return read-only arrays, as JAX does."""
    import gymnasium as gym
    E = gym.make_vec('CartPole-v1', num_envs=4, vectorization_mode='sync',
                     vector_kwargs=dict(autoreset_mode=gym.vector.AutoresetMode.SAME_STEP))
    ro = lambda x: (lambda y: (y.setflags(write=False), y)[1])(np.array(x))

    class ReadOnly:
        single_observation_space, single_action_space = E.single_observation_space, E.single_action_space
        def reset(s, seed): return ro(E.reset(seed=seed)[0]), {}
        def step(s, a): o, r, d, t, i = E.step(a); return ro(o), ro(r), ro(d), ro(t), i

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert len(P.train(ReadOnly(), 2048, envs=4, log=False)) > 10


def test_plain_ppo_is_untouched():
    """Without the bend no extra parameter exists; policy and value weights start identical."""
    torch.manual_seed(3)
    a = P.Agent(4, 2, use_bend=False)
    torch.manual_seed(3)
    b = P.Agent(4, 2, use_bend=True)
    s = b.state_dict()
    assert all(torch.equal(v, s[k]) for k, v in a.state_dict().items())
    assert not any('bend' in k for k in a.state_dict())


def test_cartpole():
    """Sanity check: both versions leave random play (~22) far behind within 60k steps."""
    for bend in (False, True):
        r = P.train('CartPole-v1', 60_000, bend, seed=1, log=False, lr=1e-3, envs=4)
        r = [y for _, y in r]
        print(f'      CartPole, 60k steps, {"PPO-Bend" if bend else "PPO     "}: last 20 episodes {np.mean(r[-20:]):.0f}')
        assert np.mean(r[-20:]) > 100


if __name__ == '__main__':
    torch.set_num_threads(2)
    for n, f in list(globals().items()):
        if n.startswith('test_') and not (n == 'test_cartpole' and 'fast' in sys.argv):
            f()
            print('ok  ', n, flush=True)
