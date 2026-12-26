"""PPO-Bend: standard PPO augmented with the closed-form Disco103 policy rule (PyTorch).

For discrete action spaces, PPO-Bend adds three pieces to PPO:
  1. A Q head `q(s, a)` trained on the same returns as the value head.
  2. A memory head `g(s, a)` tracking a leaky running average of the advantage
     ("how good has this action been lately").
  3. The bend rule, which scores every action from `q`, `g`, and the current
     policy and compares it against a state-dependent bar that rises when
     things go well. Actions below the bar are pushed down about four times
     harder than actions above it are pulled up.

Together they define a target policy for every state in the rollout, and PPO's
objective adds `weight * cross_entropy(target, policy)`. Nothing is meta-learned
at runtime; the 19 constants were fitted once to imitate Disco103 and are used
unchanged.

Empirical summary (score relative to tuned PPO with 95% bootstrap intervals;
see `RESULTS.md` for details): sticky MinAtar 1.19 [1.04, 1.43]
(1.44 [1.26, 1.62] with a ConvNet), three Atari games 1.07 [0.94, 1.24].
Retune the learning rate — at PPO's default Atari settings it scored 0.85 —
and do not use it for continuous control. On average a linear slope matched
the bend, whereas removing the memory head caused performance to drop sharply.

Drop-in usage (see `train` below for a complete loop):
    from ppo_bend import Bend

    bend = Bend(features=512, actions=n)                                   # alongside policy and value heads; include in optimizer
    q, g = bend(h)                                                         # rollout torso features h: [T, E, features]
    target, memory = bend.targets(pi, q, g, actions, advantages, dones)    # once per rollout, after GAE; all [T, E, ...]
    loss = ppo_loss + bend.loss(h, logp_all, actions, returns, target, memory)  # per minibatch

CLI usage (from the repository root):
    python ppo_bend.py CartPole-v1 --steps 100000
    python ppo_bend.py CartPole-v1 --plain     # plain PPO baseline through the same loop
"""
import argparse, math, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

K, POLICY, MEMORY, ADV, Q, SLOPE, DROP = 0.5989, 3.3151, 0.7766, 0.5466, 0.3208, 0.8, 2.376      # score of an action; slope above the bar; extra slope below it
BAR, BAR0, V, GOOD, END, RANGE, TAKEN = 5.504, -1.652, 0.3563, 0.6621, 0.5751, 0.1061, 0.1431     # height of the bar
KEEP, NEW, BASE, BOOT, CONST = 0.8813, 0.1780, 0.0922, 0.0348, 0.0042                              # leaky memory
GMAX, BINS, WIDTH = 2.5, 600, 0.5                                                                  # memory head: a histogram over [-2.5, 2.5]
slog = lambda x: torch.sign(x) * torch.log1p(x.abs())


def backward(x, cont, w):
    """Backward recursion y[t] = x[t] + w * cont[t] * y[t+1] along axis 0, reset at episode ends."""
    y = torch.zeros_like(x[0]); out = []
    for t in range(len(x) - 1, -1, -1): y = x[t] + w * cont[t] * y; out.append(y)
    return torch.stack(out[::-1])


def bend(score, bar):
    """Asymmetric hinge with a smooth corner: slope 0.8 above `bar`, ~3.2 below."""
    return SLOPE * score - DROP * 0.15 * F.softplus((bar - score) / 0.15)


def bend_logits(pi, q, g, a, sd, cont):
    """Compute target policy logits [T, E, A] for an on-policy rollout.

    pi, q, g: [T, E, A]; a: taken actions [T, E]; sd: std of sampled GAE
    advantages; cont: 0 where an episode ends after the step, else 1.
    """
    v = (pi * q).sum(-1); n = (q - v[..., None]) / sd; g2 = 2 * g
    score = K + POLICY * pi + MEMORY * g2 + ADV * (n - n.mean(-1, keepdim=True)) + Q * slog(q); score = 0.2 * F.softplus(score / 0.2)
    good = 0.75 * backward(V * slog(v) + GOOD * (pi * g2).sum(-1), cont, 0.25); left = backward(torch.ones_like(v), cont, 1.0)
    bar = BAR * torch.sigmoid(BAR0 + good + END * 0.5 ** left + RANGE * (n.amax(-1) - n.amin(-1)).clamp(max=8) + TAKEN * g2.gather(-1, a[..., None])[..., 0])
    return bend(score, bar[..., None])


class Bend(nn.Module):
    """Auxiliary Q and memory heads plus target and loss computation for PPO-Bend.

    If `one_sided=True`, the cross-entropy term is masked to states where the
    target policy is sharper than the current policy so it never pulls back
    toward uniform (see `RESULTS.md` before enabling).
    """
    def __init__(self, features, actions, weight=0.3, q_weight=0.25, one_sided=False):
        super().__init__(); self.actions, self.weight, self.q_weight, self.one_sided = actions, weight, q_weight, one_sided; self.q = nn.Linear(features, actions); self.g = nn.Linear(features, actions * BINS)
        for m in (self.q, self.g): nn.init.orthogonal_(m.weight, 0.01); nn.init.zeros_(m.bias)
        self.register_buffer('bins', torch.linspace(-GMAX, GMAX, BINS))

    def forward(self, h): return self.q(h), torch.softmax(self.g(h).unflatten(-1, (self.actions, BINS)), -1) @ self.bins

    @torch.no_grad()
    def targets(self, pi, q, g, a, adv, done):
        """Compute target log-probabilities [T, E, A] and taken-action memory targets [T, E].

        pi, q, g: [T, E, A] recorded during the rollout; a, adv (GAE), done: [T, E].
        """
        cont = 1.0 - done.float(); z = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8); v = (pi * g).sum(-1); v_next = torch.cat([v[1:], v[-1:]])
        memory = KEEP * g.gather(-1, a[..., None])[..., 0] + NEW * z.clamp(-4, 4) + BASE * v - BOOT * cont * v_next + CONST
        return torch.log_softmax(bend_logits(pi, q, g, a, adv.std(unbiased=False) + 1e-6, cont), -1), memory.clamp(-GMAX, GMAX)

    def loss(self, h, logp, a, ret, target, memory):
        """Return combined policy cross-entropy, Q regression, and memory histogram loss for a minibatch.

        h and logp (all-action log-probs) have gradients; a, ret, target, and memory are matching minibatch rows.
        """
        row = torch.arange(len(a), device=a.device); q_loss = (self.q(h)[row, a] - ret).pow(2).mean(); ce = -(target.exp() * logp).sum(-1)
        if self.one_sided: ce = ce * ((target.exp() * target).sum(-1) > (logp.exp() * logp).sum(-1).detach())
        bump = torch.log_softmax(-(self.bins - memory[:, None]) ** 2 / (2 * WIDTH ** 2), -1); g_loss = (bump.exp() * (bump - torch.log_softmax(self.g(h).unflatten(-1, (self.actions, BINS))[row, a], -1))).sum(-1).mean()
        return self.weight * ce.mean() + self.q_weight * q_loss + g_loss


class Agent(nn.Module):
    def __init__(self, obs, actions, width=128, use_bend=True, weight=0.3, one_sided=False):
        super().__init__(); layer = lambda i, o, gain: (lambda m: (nn.init.orthogonal_(m.weight, gain), nn.init.zeros_(m.bias), m)[-1])(nn.Linear(i, o))
        self.torso = nn.Sequential(layer(obs, width, math.sqrt(2)), nn.ReLU(), layer(width, width, math.sqrt(2)), nn.ReLU()); self.pi, self.v = layer(width, actions, 0.01), layer(width, 1, 1.0); self.bend = Bend(width, actions, weight, one_sided=one_sided) if use_bend else None

    def forward(self, x): h = self.torso(x); return h, torch.log_softmax(self.pi(h), -1), self.v(h)[..., 0]


def train(env_id, steps=100_000, use_bend=True, seed=0, envs=8, T=128, epochs=4, minibatches=4, lr=2.5e-4, gamma=0.99, lam=0.95, clip=0.2, entropy=0.01, value=0.5, weight=0.3, width=128, log=True, device='cpu', one_sided=False):
    """Compact discrete-action PPO for vector observations; returns `(step, episode_return)` pairs in completion order.

    `env_id` may be a Gymnasium environment name or a vector environment using same-step autoreset.
    """
    import gymnasium as gym
    torch.manual_seed(seed); np.random.seed(seed); env = gym.make_vec(env_id, num_envs=envs, vectorization_mode='sync', vector_kwargs=dict(autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)) if isinstance(env_id, str) else env_id
    ag = Agent(int(np.prod(env.single_observation_space.shape)), int(env.single_action_space.n), width, use_bend, weight, one_sided).to(device); opt = torch.optim.Adam(ag.parameters(), lr, eps=1e-5)
    ten = lambda o: torch.as_tensor(np.array(o, copy=True), dtype=torch.float32, device=device); f = lambda o: ten(o).reshape(envs, -1); x = f(env.reset(seed=seed)[0]); score, returns, n, t0 = np.zeros(envs), [], steps // (envs * T), time.time()
    for it in range(n):
        opt.param_groups[0]['lr'] = lr * (1 - it / n); D = {k: [] for k in ('x', 'a', 'lp', 'pi', 'v', 'r', 'done', 'q', 'g')}
        with torch.no_grad():
            for t_ in range(T):
                h, lp, v = ag(x); a = torch.distributions.Categorical(logits=lp).sample(); o, r, term, trunc, _ = env.step(a.cpu().numpy()); d = term | trunc; score += r; returns += [((it * T + t_ + 1) * envs, y) for y in score[d].tolist()]; score[d] = 0; q, g = ag.bend(h) if use_bend else (lp, lp)
                [D[k].append(w) for k, w in dict(x=x, a=a, lp=lp.gather(-1, a[:, None])[:, 0], pi=lp.exp(), v=v, r=ten(r), done=ten(d), q=q, g=g).items()]; x = f(o)
            D = {k: torch.stack(w) for k, w in D.items()}; nv, gae, adv = ag(x)[2], torch.zeros(envs, device=device), torch.zeros(T, envs, device=device)
            for t in range(T - 1, -1, -1): cont = 1 - D['done'][t]; gae = D['r'][t] + gamma * nv * cont - D['v'][t] + gamma * lam * cont * gae; adv[t] = gae; nv = D['v'][t]
            D['adv'], D['ret'] = adv, adv + D['v']
            if use_bend: D['target'], D['memory'] = ag.bend.targets(D['pi'], D['q'], D['g'], D['a'], adv, D['done'])      # <- the only extra work per rollout
        B = {k: w.flatten(0, 1) for k, w in D.items()}
        for _ in range(epochs):
            for i in torch.randperm(envs * T, device=device).chunk(minibatches):
                h, lp, v = ag(B['x'][i]); la = lp.gather(-1, B['a'][i, None])[:, 0]; ratio = torch.exp(la - B['lp'][i]); z = B['adv'][i]; z = (z - z.mean()) / (z.std() + 1e-8)
                loss = -torch.minimum(ratio * z, ratio.clamp(1 - clip, 1 + clip) * z).mean() + value * 0.5 * (v - B['ret'][i]).pow(2).mean() + entropy * (lp.exp() * lp).sum(-1).mean()
                if use_bend: loss = loss + ag.bend.loss(h, lp, B['a'][i], B['ret'][i], B['target'][i], B['memory'][i])      # <- the only extra term
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(ag.parameters(), 0.5); opt.step()
        if log and (it + 1) % max(1, n // 10) == 0: print(f'{(it + 1) * envs * T:8d} steps  {time.time() - t0:5.0f} s  mean return of the last 20 episodes {np.mean([y for _, y in returns[-20:]]):.1f}', flush=True)
    return returns


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('env', nargs='?', default='CartPole-v1'); p.add_argument('--steps', type=int, default=100_000); p.add_argument('--seed', type=int, default=0); p.add_argument('--weight', type=float, default=0.3); p.add_argument('--lr', type=float, default=2.5e-4); p.add_argument('--entropy', type=float, default=0.01); p.add_argument('--plain', action='store_true', help='plain PPO'); p.add_argument('--one-sided', action='store_true', help='use the target only where it is sharper than the policy')
    a = p.parse_args(); train(a.env, a.steps, not a.plain, a.seed, weight=a.weight, lr=a.lr, entropy=a.entropy, one_sided=a.one_sided)
