"""The capacity scale (``voa.capacity``; second pre-submission review). The registered scale divides a day's capacity by the
season's largest daily capacity, which in the ten-county task is known only when the season ends; the pre-season scale
uses the largest daily capacity the design can draw. Under the pre-season scale no policy's action on a day depends on
a later day's capacity; under the registered scale the county policies' inputs and the daily rules' spend do."""

import dataclasses

import numpy as np
import pytest

from voa import allocmap, capacity, freshbank, regimemap
from voa import policies as P
from voa.fastsim import simulate


def _county(sid="a00", n=3):
    return freshbank.alloc_bank(allocmap.design()[sid], n, 4_321_000)


def _single(n=3):
    return freshbank.single_bank(regimemap.design()[0]["p000"], n, 4_321_000)


def _future_changed(bank, day, seed=0):
    """The same seasons with every operating day's capacity after ``day`` redrawn between zero and the design's ceiling,
    and the last operating day at the ceiling (so the season's largest capacity changes)."""
    rng = np.random.default_rng(seed)
    cap = bank.capacity.copy()
    ceil = int(capacity.ceiling(bank)[0])
    later = np.flatnonzero(bank.operating & (np.arange(cap.shape[1]) > day))
    cap[:, later] = rng.integers(0, ceil + 1, size=(cap.shape[0], later.size))
    cap[:, later[-1]] = ceil
    return dataclasses.replace(bank, capacity=cap.astype(bank.capacity.dtype))


class Recorder:
    """Any ``fastsim`` policy, keeping the tests it asks for each day."""

    def __init__(self, inner):
        self.inner, self.asks = inner, []

    def reset(self, sc):
        self.asks = []
        self.inner.reset(sc)

    def act(self, d, obs):
        n = self.inner.act(d, obs)
        self.asks.append(np.array(n, copy=True))
        return n


def _asks(bank, policy, seed=7):
    rec = Recorder(policy)
    simulate(bank, rec, np.random.default_rng(seed))
    return rec.asks


def test_registered_scale_is_the_seasons_largest_capacity():
    """By default the scales are the registered ones, bit for bit."""
    assert capacity.mode() == "season_max"
    for bank in (_county(), _county("a10"), _single()):
        assert np.array_equal(capacity.feature_scale(bank), np.maximum(bank.capacity.max(axis=1).astype(float), 1.0))
        assert np.array_equal(capacity.spend_scale(bank), bank.capacity[:, bank.operating].max(axis=1))


def test_ceiling_bounds_every_day_and_single_site_is_unchanged():
    """The ceiling is the same for every season of a setting, at least every day's capacity, and scaled with the
    county budget; at one site the capacity is the same every operating day, so the two scales agree."""
    for sid in ("a00", "a01", "a10"):
        bank = _county(sid)
        c = capacity.ceiling(bank)
        assert np.all(c == c[0]) and np.all(bank.capacity <= c[:, None])
    half, full = _county("a00"), _county("a01")
    assert allocmap.design()["a00"].capacity_scale == 0.5 and allocmap.design()["a01"].capacity_scale == 1.0
    assert capacity.ceiling(half)[0] == np.rint(capacity.ceiling(full)[0] * 0.5)
    one = _single()
    with capacity.scale("preseason"):
        pre_f, pre_s = capacity.feature_scale(one), capacity.spend_scale(one)
    assert np.array_equal(pre_f, capacity.feature_scale(one)) and np.array_equal(pre_s, capacity.spend_scale(one))


def test_scale_is_restored_and_checked():
    with capacity.scale("preseason"):
        assert capacity.mode() == "preseason"
    assert capacity.mode() == "season_max"
    with pytest.raises(ValueError):
        with capacity.scale("hindsight"):
            pass


RULES = (P.Hotspot(0.5, 2.0, 1.0, 1.0, 0.5), P.HotspotWhen(1.0, 2.0, 1.0, 1.0, 0.125, 0.75, 0.004))


@pytest.mark.parametrize("rule", RULES, ids=("hotspot", "hotspot_when"))
@pytest.mark.parametrize("day", (14, 56))
def test_rules_ignore_future_capacity_before_the_season(rule, day):
    """Pre-season scale: changing only later days' capacities leaves every ask up to ``day`` unchanged."""
    a, b = _county(), None
    b = _future_changed(a, day)
    with capacity.scale("preseason"):
        x, y = _asks(a, rule), _asks(b, rule)
    for d in range(day + 1):
        assert np.array_equal(x[d], y[d]), f"day {d}"


@pytest.mark.parametrize("rule", RULES, ids=("hotspot", "hotspot_when"))
def test_registered_rules_read_future_capacity(rule):
    """The registered scale lets a later day's capacity change today's spend: what the review found."""
    a = _county()
    b = _future_changed(a, 14)
    x, y = _asks(a, rule), _asks(b, rule)
    assert any(not np.array_equal(x[d], y[d]) for d in range(15))


@pytest.mark.parametrize("control", (None, "calendar", "volume"))
def test_learned_actions_ignore_future_capacity_before_the_season(control):
    """Pre-season scale: a county actor's inputs and actions up to ``day`` do not depend on later capacities, for the
    registered actor and both controls; under the registered scale its inputs do."""
    torch = pytest.importorskip("torch")
    from voa.rl import agent

    torch.manual_seed(3)
    a = _county()
    net = agent.make_net("allocation", a.shape[2], False, control=control)
    day = 56
    b = _future_changed(a, day)

    def run(bank):
        pol = agent.LearnedPolicy(net, mode="greedy", record=True)
        asks = _asks(bank, pol)
        return asks, pol.inputs, pol.actions

    with capacity.scale("preseason"):
        (xa, ia, aa), (xb, ib, ab) = run(a), run(b)
    steps = day // agent.DECIDE_EVERY + 1  # the decision days up to ``day``
    for k in range(steps):
        assert np.array_equal(ia[k], ib[k]) and np.array_equal(aa[k], ab[k]), f"decision {k}"
    for d in range(day + 1):
        assert np.array_equal(xa[d], xb[d]), f"day {d}"
    (_, ia, _), (_, ib, _) = run(a), run(b)
    assert not np.array_equal(ia[0], ib[0])
