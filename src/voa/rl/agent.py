"""Recurrent actor-critic networks, and the policy that runs one inside ``fastsim.simulate``.

Two tasks, each acting as Stage 1's schedules do, so that Stage 1's scenario-known schedules remain
the ceiling for the learned policies:
- cadence (one site): each operating day, screen the full roster or not. Every record of such a
  policy is a calendar. The actor chooses a gap, in operating days, that it wants between screens
  (one of ``GAPS``, the last meaning never), and screens today if the operating days since its
  last screen (``RecordFeatures.counter``) reach it: the probability of screening today is the
  chosen distribution's mass on gaps at most the counter. Greedy, it screens once that mass
  passes one half (the counter reaches the median gap). A fixed cadence is one fixed gap.
- allocation (several sites): at the start of each week, the share of each day's capacity to
  spend (one of ``FRACTIONS``) and a tilt for every county (one of ``TILTS``), held for the week;
  the spend is shared among the counties in proportion to tilt x population. Every record of such a
  policy is a weekly county schedule. Stage 1's schedules (``allocmap.LEVELS`` per county) whose
  asks fill the capacity are the policies whose tilts are their levels, at full spend, and a level
  held by every county below 1 is that spend; the scenario-known schedules, on Stage 1's grid of
  levels, bound the learned ones up to that grid's resolution. (A level per county, capped with
  the others at the capacity, left no single choice able to change the spend while the others
  asked for more than the capacity, so PPO could not learn the spend in the pilot.)
The actor sees ``features.RecordFeatures`` only, and the allocation actor also which county is which
(plus ``features.scenario_features`` in the oracle check). The critic also sees
``scenario_features``; it is used only in training.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .. import policies as P
from ..fastsim import INT, Scenarios
from .features import N_GLOBAL, N_SITE, RecordFeatures, feature_masks, scenario_features

FRACTIONS = np.array([0.0, 0.125, 0.25, 0.5, 0.75, 1.0])  # of the day's capacity, spent each operating day
TILTS = np.array([0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0])  # county weights, times population (powers of 2: exact)
N_FRACTIONS, N_TILTS = len(FRACTIONS), len(TILTS)
DECIDE_EVERY = 7  # the allocation network decides, and steps, once a week (Stage 1's schedules are weekly)
GAPS = np.array([1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 30, np.inf])  # operating days; inf: never


def screen_prob(logits, counter):
    """Probability of screening today: the mass of the gap distribution (softmax of ``logits``,
    (..., len(GAPS))) on gaps at most ``counter`` (...). NumPy or torch, matching the inputs."""
    if isinstance(logits, torch.Tensor):
        within = (torch.as_tensor(GAPS, dtype=logits.dtype) <= counter[..., None]).to(logits.dtype)
        return (torch.softmax(logits, -1) * within).sum(-1)
    z = logits - logits.max(-1, keepdims=True)
    prob = np.exp(z) / np.exp(z).sum(-1, keepdims=True)
    return (prob * (GAPS <= counter[..., None])).sum(-1)


class CadenceNet(nn.Module):
    """One site. Actor: features -> tanh layer -> GRU -> logits over ``GAPS``. Critic: the same
    shape, with the scenario's description added to its input; it outputs a value."""

    kind = "cadence"

    def __init__(self, n_static_actor: int, n_static_critic: int, hidden: int = 64, init_gap: float = 5.0,
                 control: str | None = None):
        super().__init__()
        n_obs = N_SITE + N_GLOBAL
        self.n_static_actor, self.n_static_critic, self.hidden = n_static_actor, n_static_critic, hidden
        _set_control(self, input_mask("cadence", 1, control), control)
        self.a_in = nn.Linear(n_obs + n_static_actor, hidden)
        self.a_gru = nn.GRU(hidden, hidden)
        self.a_out = nn.Linear(hidden, len(GAPS))
        self.c_in = nn.Linear(n_obs + n_static_critic, hidden)
        self.c_gru = nn.GRU(hidden, hidden)
        self.c_out = nn.Linear(hidden, 1)
        with torch.no_grad():
            self.a_out.weight.mul_(0.01)
            self.a_out.bias.zero_()
            self.a_out.bias[int(np.flatnonzero(GAPS == init_gap)[0])] = 2.0
            self.c_out.weight.mul_(0.01)
            self.c_out.bias.zero_()

    @staticmethod
    def inputs(site: np.ndarray, glob: np.ndarray) -> np.ndarray:
        """(..., B, 1, Fs) and (..., B, Fg) -> (..., B, Fs + Fg)."""
        return np.concatenate([site[..., 0, :], glob], axis=-1)

    @staticmethod
    def static(s: np.ndarray) -> np.ndarray:
        """(B, 1, F) scenario description -> (B, F)."""
        return s[:, 0, :]

    def actor_step(self, x, s, h):
        x = _masked(self, x)
        z = torch.tanh(self.a_in(torch.cat([x, s], -1)))[None]
        y, h = self.a_gru(z, h)
        return self.a_out(y[0]), h

    def actor_seq(self, X, S):
        """X (T, B, F), S (B, Fa) -> gap logits (T, B, len(GAPS))."""
        X = _masked(self, X)
        z = torch.tanh(self.a_in(torch.cat([X, S.expand(X.shape[0], -1, -1)], -1)))
        y, _ = self.a_gru(z)
        return self.a_out(y)

    def critic_seq(self, X, S):
        z = torch.tanh(self.c_in(torch.cat([X, S.expand(X.shape[0], -1, -1)], -1)))
        y, _ = self.c_gru(z)
        return self.c_out(y)[..., 0]

    @staticmethod
    def log_prob(logits, a, counter):
        """Log-probability of the screening decision a (1 screened, 0 not), given the counter."""
        p = screen_prob(logits, counter).clamp(1e-6, 1.0 - 1e-6)
        return a * torch.log(p) + (1.0 - a) * torch.log1p(-p)

    @staticmethod
    def entropy(logits, counter=None):
        """Entropy of the gap distribution (it keeps the timing of screens varied)."""
        lp = torch.log_softmax(logits, -1)
        return -(lp.exp() * lp).sum(-1)


class AllocationNet(nn.Module):
    """M counties, weights shared across counties. Each county's input is its own features, the
    season's, the mean of all counties' features, a one-hot code of which county it is, and (for
    the critic, or the oracle actor) its scenario description; a GRU per county (shared weights)
    keeps its memory. The code lets the shared weights treat counties differently, as a programme
    that knows its counties can, and as Stage 1's fixed schedules do: in the registered design a
    county's seasonal timing is set by its place in the list, the same in every season (its phase,
    up to a small jitter, in the independent and sparse regimes; its lag in the travelling wave).
    A county's tilt
    logits come from its own memory and the mean memory over counties; the spend logits, one choice
    per season, from the mean memory. The critic's value is read from the mean memory. The memory
    steps once a week, on decision days (``DECIDE_EVERY``): the inputs of a decision day summarize
    the past week (last week's positivity and confirmations, the last result and its age), and
    training then credits 16 weekly decisions rather than 112 days. Logits are a pair (spend
    (..., N_FRACTIONS), tilts (..., M, N_TILTS)); an action is (spend, tilt of each county)."""

    kind = "allocation"

    def __init__(self, n_sites: int, n_static_actor: int, n_static_critic: int, hidden: int = 64,
                 init_fraction: float = 1.0, init_tilt: float = 1.0, control: str | None = None):
        super().__init__()
        self.n_sites, self.hidden = n_sites, hidden
        self.n_static_actor, self.n_static_critic = n_static_actor, n_static_critic
        _set_control(self, input_mask("allocation", n_sites, control), control)
        n_in = 2 * N_SITE + N_GLOBAL + n_sites
        self.a_in = nn.Linear(n_in + n_static_actor, hidden)
        self.a_gru = nn.GRU(hidden, hidden)
        self.a_mix = nn.Linear(2 * hidden, hidden)
        self.a_out = nn.Linear(hidden, N_TILTS)
        self.a_spend = nn.Linear(hidden, hidden)
        self.a_frac = nn.Linear(hidden, N_FRACTIONS)
        self.c_in = nn.Linear(n_in + n_static_critic, hidden)
        self.c_gru = nn.GRU(hidden, hidden)
        self.c_out = nn.Linear(hidden, 1)
        with torch.no_grad():  # start near the full spend shared by population (Stage 1's level 1)
            for head, values, init in ((self.a_out, TILTS, init_tilt), (self.a_frac, FRACTIONS, init_fraction)):
                head.weight.mul_(0.01)
                head.bias.zero_()
                head.bias[int(np.flatnonzero(values == init)[0])] = 2.0
            self.c_out.weight.mul_(0.01)
            self.c_out.bias.zero_()

    def inputs(self, site: np.ndarray, glob: np.ndarray) -> np.ndarray:
        """(..., B, M, Fs) and (..., B, Fg) -> (..., B, M, 2 Fs + Fg + M): each county's features,
        the mean over counties, the season's, and the county's one-hot code."""
        M = site.shape[-2]
        if M != self.n_sites:
            raise ValueError("site count differs from the network's")
        mean = np.repeat(site.mean(axis=-2, keepdims=True), M, axis=-2)
        g = np.repeat(glob[..., None, :], M, axis=-2)
        code = np.broadcast_to(np.eye(M), site.shape[:-1] + (M,))
        return np.concatenate([site, mean, g, code], axis=-1)

    @staticmethod
    def static(s: np.ndarray) -> np.ndarray:
        return s

    def _encode(self, lin, gru, X, S, h=None):
        """X (T, B, M, F), S (B, M, Fs) -> memories (T, B, M, H)."""
        T, B, M, _ = X.shape
        z = torch.tanh(lin(torch.cat([X, S.expand(T, -1, -1, -1)], -1)))
        y, h = gru(z.reshape(T, B * M, -1), h)
        return y.reshape(T, B, M, -1), h

    def _logits(self, y):
        mean = y.mean(dim=-2, keepdim=True)
        tilt = self.a_out(torch.tanh(self.a_mix(torch.cat([y, mean.expand_as(y)], -1))))
        frac = self.a_frac(torch.tanh(self.a_spend(mean[..., 0, :])))
        return frac, tilt

    def actor_step(self, x, s, h):
        y, h = self._encode(self.a_in, self.a_gru, _masked(self, x)[None], s, h)
        frac, tilt = self._logits(y)
        return (frac[0], tilt[0]), h

    def actor_seq(self, X, S):
        y, _ = self._encode(self.a_in, self.a_gru, _masked(self, X), S)
        return self._logits(y)

    def critic_seq(self, X, S):
        y, _ = self._encode(self.c_in, self.c_gru, X, S)
        return self.c_out(y.mean(dim=-2))[..., 0]

    @staticmethod
    def log_prob(logits, a, counter=None):
        """Log-probability of the spend plus each county's tilt: a (..., 1 + M)."""
        frac, tilt = logits
        a = a.long()
        lf = torch.log_softmax(frac, -1).gather(-1, a[..., :1])[..., 0]
        lt = torch.log_softmax(tilt, -1).gather(-1, a[..., 1:, None])[..., 0].sum(-1)
        return lf + lt

    @staticmethod
    def entropy(logits, counter=None):
        """The spend's entropy plus the mean over counties of each tilt's: each kind of choice
        weighs as one cadence decision does. (A sum over ten counties of their choices' entropy
        made the bonus ten times stronger, and flattened the choices, in the pilot.)"""
        frac, tilt = logits

        def h(lg):
            lp = torch.log_softmax(lg, -1)
            return -(lp.exp() * lp).sum(-1)

        return h(frac) + h(tilt).mean(-1)


def _draw(logits: np.ndarray, rng) -> np.ndarray:
    """One draw per row of a categorical with these logits (last axis)."""
    z = np.exp(logits - logits.max(-1, keepdims=True))
    p = z / z.sum(-1, keepdims=True)
    u = rng.random(p.shape[:-1] + (1,))
    return np.minimum((np.cumsum(p, -1) < u).sum(-1), p.shape[-1] - 1).astype(INT)


def allocation_asks(frac_idx: np.ndarray, tilt_idx: np.ndarray, capacity: np.ndarray, population: np.ndarray):
    """Tests asked per county (B, M) for spend indices (B,), tilt indices (B, M), the day's capacity
    (B,) and county populations (B, M): the spend, shared in proportion to tilt x population."""
    w = TILTS[tilt_idx] * population
    tot = w.sum(axis=-1, keepdims=True)
    share = np.divide(w, tot, out=np.zeros_like(w), where=tot > 0)
    return (FRACTIONS[frac_idx] * capacity)[:, None] * share


def cap_site_volumes(asked: np.ndarray, obs) -> np.ndarray:
    """Asked volumes (B, M) -> screened volumes, as ``policies.SiteVolumes``: each site at most its
    roster (the ask rounded), and the total within the day's capacity and the kits left, shared in
    proportion to the asks (largest remainders)."""
    want = np.minimum(np.rint(asked).astype(INT), obs["roster"])
    limit = np.minimum(obs["capacity"], obs["kits"])
    over = want.sum(axis=1) > limit
    if over.any():
        want = want.copy()
        want[over] = P.capped_largest_remainder(want[over].astype(float), want[over], limit[over])
    return want


class LearnedPolicy:
    """A network's actor as a ``fastsim`` policy. mode "greedy" takes the most likely action
    (evaluation); "sample" draws actions with ``rng`` (training). With ``record`` it keeps the
    inputs, actions and decision masks for PPO, at every step of the network: each day for the
    cadence network, each decision day for the allocation network. ``oracle`` gives the actor the
    scenario's description (the oracle check); the critic's description is recorded in any case.
    ``play`` (allocation only; weeks x (1 + M) action indices, spend then tilts) plays those
    actions in every season instead of the network's, recording what the network would have seen:
    the demonstrations of ``warmstart``."""

    def __init__(self, net, mode: str = "greedy", rng: np.random.Generator | None = None,
                 oracle: bool = False, record: bool = False, play: np.ndarray | None = None):
        if mode not in ("greedy", "sample") or (mode == "sample" and rng is None):
            raise ValueError("mode 'greedy', or 'sample' with an rng")
        if play is not None and net.kind != "allocation":
            raise ValueError("played actions are for the allocation network")
        self.net, self.mode, self.rng, self.oracle, self.record = net, mode, rng, oracle, record
        self.play = None if play is None else np.asarray(play, INT)

    def reset(self, sc: Scenarios):
        B, T, M = sc.shape
        if self.net.kind == "cadence" and M != 1:
            raise ValueError("the cadence network takes one site")
        if self.net.kind == "allocation" and M != self.net.n_sites:
            raise ValueError("site count differs from the network's")
        self.feat = RecordFeatures(sc)
        desc = scenario_features(sc)
        self.static_critic = self.net.static(desc)
        self.static_actor = self.net.static(desc if self.oracle else desc[..., :0])
        self._sa = torch.as_tensor(self.static_actor, dtype=torch.float32)
        self.h = None
        if self.net.kind == "allocation":
            self.capacity = sc.capacity.astype(float)
            self.population = sc.population.astype(float)
            self.frac, self.tilts = np.zeros(B, INT), np.zeros((B, M), INT)
            if self.play is not None and self.play.shape != (-(-T // DECIDE_EVERY), 1 + M):
                raise ValueError("played actions must be weeks x (1 + sites)")
        self.inputs, self.actions, self.masks, self.counters = [], [], [], []

    def act(self, d: int, obs):
        site, glob = self.feat(d, obs)
        x = self.net.inputs(site, glob)
        step = self.net.kind == "cadence" or d % DECIDE_EVERY == 0  # the network steps today
        if step and self.play is None:
            with torch.no_grad():
                logits, self.h = self.net.actor_step(torch.as_tensor(x, dtype=torch.float32), self._sa, self.h)
            logits = (tuple(lg.numpy().astype(float) for lg in logits) if isinstance(logits, tuple)
                      else logits.numpy().astype(float))
        counter = self.feat.counter[:, 0].copy()
        if self.net.kind == "cadence":
            mask = (obs["opday"] >= 0) & (np.minimum(obs["capacity"], obs["kits"]) > 0)
            p = screen_prob(logits, counter)
            a = (self.rng.random(p.shape) < p) if self.mode == "sample" else (p > 0.5)
            a = a & mask
            n = P._full_roster(a, obs)
            act = a.astype(np.int8)
        else:
            mask = np.ones(x.shape[0], bool)  # recorded on decision days only
            if step and self.play is not None:
                row = self.play[d // DECIDE_EVERY]
                self.frac = np.full(x.shape[0], row[0], INT)
                self.tilts = np.tile(row[1:], (x.shape[0], 1)).astype(INT)
            elif step:
                frac_l, tilt_l = logits
                if self.mode == "sample":
                    self.frac, self.tilts = _draw(frac_l, self.rng), _draw(tilt_l, self.rng)
                else:
                    self.frac, self.tilts = frac_l.argmax(-1).astype(INT), tilt_l.argmax(-1).astype(INT)
            n = cap_site_volumes(allocation_asks(self.frac, self.tilts, self.capacity[:, d], self.population), obs)
            act = np.concatenate([self.frac[:, None], self.tilts], axis=1).astype(np.int8)
        self.feat.record(n)
        if self.record and step:
            self.inputs.append(x.astype(np.float32))
            self.actions.append(act)
            self.masks.append(mask)
            self.counters.append(counter.astype(np.float32))
        return n


def make_net(kind: str, n_sites: int, oracle: bool, hidden: int = 64, control: str | None = None):
    """The network of a task; its scenario descriptions have width ``scenario_width(n_sites)``.
    ``control`` (``features.CONTROLS``) masks part of the actor's input; the oracle actor sees all."""
    if control is not None and oracle:
        raise ValueError("a control's actor is not told the scenario")
    width = scenario_width(n_sites)
    if kind == "cadence":
        return CadenceNet(width if oracle else 0, width, hidden, control=control)
    return AllocationNet(n_sites, width if oracle else 0, width, hidden, control=control)


def input_mask(kind: str, n_sites: int, control: str | None):
    """0/1 mask over a network's observation input (``CadenceNet.inputs``: site then season
    features; ``AllocationNet.inputs``: the county's, the mean over counties, the season's, the
    county code), or None when the actor sees everything (the registered policies)."""
    if control is None:
        return None
    site, glob = feature_masks(control)
    if kind == "cadence":
        return np.concatenate([site, glob])
    return np.concatenate([site, site, glob, np.ones(n_sites)])


def _set_control(net, mask, control):
    """Keep the control's input mask as a buffer, so a saved policy carries it; registered networks
    have none, and their state, computations and saved weights stay as they were."""
    net.control = control
    if mask is None:
        net.obs_mask = None
    else:
        net.register_buffer("obs_mask", torch.as_tensor(mask, dtype=torch.float32))


def _masked(net, x):
    return x if net.obs_mask is None else x * net.obs_mask


def scenario_width(n_sites: int, T: int = 112) -> int:
    return 2 * ((T + 6) // 7) + 4
