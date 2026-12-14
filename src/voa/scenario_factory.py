"""Synthetic scenario banks, ported from the rebuilt project's factory.

This module reproduces ``covid_rl.scenarios.factory`` (design manifest and
fingerprint, BLAKE2b named seed paths, Philox streams, the five network regimes,
initial states and daily capacity) without its validation and record layers, so
that the study runs without the original 100k-line code base. For the same
design it yields the same random draws, integer initial states and capacities,
and the same hazard paths up to the platform's last-bit sin/cos rounding.
``tests/test_scenario_factory.py`` checks this against stored checksums.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from dataclasses import dataclass, field

import numpy as np

from .fastsim import INT, Scenarios

REGIMES = ("independent", "synchronized", "traveling_wave", "sparse", "heterogeneous")
SPLITS = ("training", "validation", "test")
_PERSONALIZATION = b"covid-rl-seed-v1"


# ------------------------------------------------------------------ seeds


def _encoded_token(token) -> bytes:
    if isinstance(token, bool):
        raise TypeError("boolean seed-path tokens are not allowed")
    if isinstance(token, int):
        payload = f"i:{token}".encode("ascii")
    elif isinstance(token, str):
        payload = b"s:" + token.encode("utf-8")
    else:
        raise TypeError("seed-path tokens must be str or int")
    return len(payload).to_bytes(4, "big") + payload


def derive_seed(master_seed: int, *path) -> int:
    """Stable 128-bit seed from a master seed and a named path (legacy rule)."""
    digest = hashlib.blake2b(digest_size=16, person=_PERSONALIZATION)
    digest.update(int(master_seed).to_bytes(16, "big", signed=False))
    for token in path:
        digest.update(_encoded_token(token))
    return int.from_bytes(digest.digest(), "big", signed=False)


@dataclass(frozen=True)
class Streams:
    master_seed: int
    path: tuple = ("covid_rl",)

    def seed(self, name, *components) -> int:
        return derive_seed(self.master_seed, *self.path, name, *components)

    def generator(self, name, *components) -> np.random.Generator:
        seq = np.random.SeedSequence(self.seed(name, *components))
        return np.random.Generator(np.random.Philox(seq))


# ------------------------------------------------------------------ design


def _canonical_json(value) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(",", ":"))


@dataclass(frozen=True)
class Design:
    site_ids: tuple
    populations: tuple
    horizon_days: int
    confirmation_delay_days: int
    episode_kit_budget: int
    master_seed: int = 0
    training_cases_per_regime: int = 1
    validation_cases_per_regime: int = 1
    test_cases_per_regime: int = 1
    regimes: tuple = REGIMES
    operating_weekdays: tuple = (0, 1, 2, 3, 4)
    beta_level_range: tuple = (0.15, 0.55)
    external_hazard_range: tuple = (0.001, 0.03)
    coupling_range: tuple = (0.2, 0.8)
    capacity_fraction_range: tuple = (0.05, 0.15)
    initial_exposed_fraction_range: tuple = (0.005, 0.02)
    initial_infectious_fraction_range: tuple = (0.002, 0.01)
    initial_recovered_fraction: float = 0.0
    temporal_amplitude: float = 0.25
    sparse_in_degree: int = 1
    schema_version: str = "1"
    extras: dict = field(default_factory=dict, compare=False)

    def __post_init__(self):
        # normalize types exactly as the legacy validators do (the fingerprint
        # hashes the canonical JSON, so 1 and 1.0 must not be confused)
        fl = lambda pair: tuple(float(x) for x in pair)  # noqa: E731
        object.__setattr__(self, "site_ids", tuple(str(s) for s in self.site_ids))
        object.__setattr__(self, "populations", tuple(int(p) for p in self.populations))
        object.__setattr__(self, "regimes", tuple(str(r) for r in self.regimes))
        object.__setattr__(self, "operating_weekdays", tuple(int(d) for d in self.operating_weekdays))
        for name in ("beta_level_range", "external_hazard_range", "coupling_range",
                     "capacity_fraction_range", "initial_exposed_fraction_range",
                     "initial_infectious_fraction_range"):
            object.__setattr__(self, name, fl(getattr(self, name)))
        object.__setattr__(self, "initial_recovered_fraction", float(self.initial_recovered_fraction))
        object.__setattr__(self, "temporal_amplitude", float(self.temporal_amplitude))
        if any(r not in REGIMES for r in self.regimes):
            raise ValueError(f"unknown regime in {self.regimes}")
        if len(self.site_ids) != len(self.populations):
            raise ValueError("site_ids and populations differ in length")

    @property
    def total_population(self) -> int:
        return sum(self.populations)

    def case_count(self, split: str) -> int:
        return {"training": self.training_cases_per_regime,
                "validation": self.validation_cases_per_regime,
                "test": self.test_cases_per_regime}[split]

    def manifest(self) -> dict:
        return {
            "schema_version": self.schema_version,
            "site_ids": list(self.site_ids),
            "populations": list(self.populations),
            "horizon_days": self.horizon_days,
            "confirmation_delay_days": self.confirmation_delay_days,
            "episode_kit_budget": self.episode_kit_budget,
            "master_seed": self.master_seed,
            "cases_per_regime": {s: self.case_count(s) for s in SPLITS},
            "regimes": list(self.regimes),
            "operating_weekdays": list(self.operating_weekdays),
            "beta_level_range": list(self.beta_level_range),
            "external_hazard_range": list(self.external_hazard_range),
            "coupling_range": list(self.coupling_range),
            "capacity_fraction_range": list(self.capacity_fraction_range),
            "initial_exposed_fraction_range": list(self.initial_exposed_fraction_range),
            "initial_infectious_fraction_range": list(self.initial_infectious_fraction_range),
            "initial_recovered_fraction": self.initial_recovered_fraction,
            "temporal_amplitude": self.temporal_amplitude,
            "sparse_in_degree": self.sparse_in_degree,
        }

    @property
    def fingerprint(self) -> str:
        payload = _canonical_json(self.manifest()).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:16]

    def replace(self, **changes) -> "Design":
        return dataclasses.replace(self, **changes)

    @classmethod
    def from_registered(cls, record: dict) -> "Design":
        sd = dict(record)
        cases = sd.pop("cases_per_regime")
        return cls(
            site_ids=tuple(sd["site_ids"]), populations=tuple(sd["populations"]),
            horizon_days=sd["horizon_days"], confirmation_delay_days=sd["confirmation_delay_days"],
            episode_kit_budget=sd["episode_kit_budget"], master_seed=sd["master_seed"],
            training_cases_per_regime=cases["training"],
            validation_cases_per_regime=cases["validation"],
            test_cases_per_regime=cases["test"], regimes=tuple(sd["regimes"]),
            operating_weekdays=tuple(sd["operating_weekdays"]),
            beta_level_range=tuple(sd["beta_level_range"]),
            external_hazard_range=tuple(sd["external_hazard_range"]),
            coupling_range=tuple(sd["coupling_range"]),
            capacity_fraction_range=tuple(sd["capacity_fraction_range"]),
            initial_exposed_fraction_range=tuple(sd["initial_exposed_fraction_range"]),
            initial_infectious_fraction_range=tuple(sd["initial_infectious_fraction_range"]),
            initial_recovered_fraction=sd["initial_recovered_fraction"],
            temporal_amplitude=sd["temporal_amplitude"],
            sparse_in_degree=sd["sparse_in_degree"], schema_version=str(sd["schema_version"]),
        )


# ------------------------------------------------------------------ generation


def _independent_paths(design: Design, gen: np.random.Generator):
    m = len(design.site_ids)
    days = np.arange(design.horizon_days, dtype=np.float64)
    phases = 2.0 * math.pi * (np.arange(m, dtype=np.float64) / m)
    phases += gen.uniform(-0.2, 0.2, size=m)
    beta_levels = gen.uniform(*design.beta_level_range, size=m)
    external_levels = gen.uniform(*design.external_hazard_range, size=m)
    angle = 2.0 * math.pi * days[:, None] / max(design.horizon_days, 2)
    beta = beta_levels[None, :] * (1.0 + design.temporal_amplitude * np.sin(angle + phases[None, :]))
    external = external_levels[None, :] * (
        1.0 + 0.5 * design.temporal_amplitude * np.cos(angle + phases[None, :] + math.pi / 5.0))
    return beta, external


def _regime_inputs(design: Design, regime: str, streams: Streams):
    m = len(design.site_ids)
    T = design.horizon_days
    path_gen = streams.generator("path_parameters")
    net_gen = streams.generator("network_parameters")
    raw = np.zeros((m, m), dtype=np.float64)
    if regime == "independent":
        beta, external = _independent_paths(design, path_gen)
        coupling = np.zeros(m, dtype=np.float64)
    elif regime == "synchronized":
        raw[:] = 1.0
        np.fill_diagonal(raw, 0.0)
        coupling = np.full(m, float(net_gen.uniform(*design.coupling_range)), dtype=np.float64)
        angle = 2.0 * math.pi * np.arange(T, dtype=np.float64) / max(T, 2)
        beta_level = float(path_gen.uniform(*design.beta_level_range))
        external_level = float(path_gen.uniform(*design.external_hazard_range))
        beta_driver = beta_level * (1.0 + design.temporal_amplitude * np.sin(angle))
        external_driver = external_level * (1.0 + 0.5 * design.temporal_amplitude * np.cos(angle))
        beta = np.repeat(beta_driver[:, None], m, axis=1)
        external = np.repeat(external_driver[:, None], m, axis=1)
    elif regime == "traveling_wave":
        for row in range(m):
            raw[row, (row - 1) % m] = 1.0
        coupling = np.full(m, float(net_gen.uniform(*design.coupling_range)), dtype=np.float64)
        angle = 2.0 * math.pi * np.arange(T, dtype=np.float64) / T
        beta_level = float(path_gen.uniform(*design.beta_level_range))
        external_level = float(path_gen.uniform(*design.external_hazard_range))
        beta_driver = beta_level * (1.0 + design.temporal_amplitude * np.cos(angle))
        external_driver = external_level * (1.0 + 0.5 * design.temporal_amplitude * np.cos(angle))
        offsets = [int(i * T // m) for i in range(m)]
        beta = np.column_stack([np.roll(beta_driver, o) for o in offsets])
        external = np.column_stack([np.roll(external_driver, o) for o in offsets])
    elif regime == "sparse":
        for row in range(m):
            candidates = np.delete(np.arange(m), row)
            selected = net_gen.choice(candidates, size=design.sparse_in_degree, replace=False)
            raw[row, selected] = net_gen.uniform(0.5, 1.5, size=design.sparse_in_degree)
        coupling = net_gen.uniform(*design.coupling_range, size=m)
        beta, external = _independent_paths(design, path_gen)
    elif regime == "heterogeneous":
        raw = net_gen.lognormal(0.0, 0.8, size=(m, m))
        np.fill_diagonal(raw, 0.0)
        ordering = net_gen.permutation(m)
        coupling = np.empty(m, dtype=np.float64)
        coupling[ordering] = np.linspace(design.coupling_range[0], design.coupling_range[1], m)
        beta_mult = np.empty(m, dtype=np.float64)
        beta_mult[ordering] = np.linspace(0.65, 1.35, m)
        external_mult = beta_mult[::-1].copy()
        angle = 2.0 * math.pi * np.arange(T, dtype=np.float64) / max(T, 2)
        beta_level = float(path_gen.uniform(*design.beta_level_range))
        external_level = float(path_gen.uniform(*design.external_hazard_range))
        beta = beta_level * (1.0 + design.temporal_amplitude * np.sin(angle[:, None])) * beta_mult[None, :]
        external = (external_level * (1.0 + 0.5 * design.temporal_amplitude * np.cos(angle[:, None]))
                    * external_mult[None, :])
    else:
        raise ValueError(regime)
    return beta, external, raw, coupling


def _initial_state(design: Design, streams: Streams):
    rows = []
    for site_id, pop in zip(design.site_ids, design.populations, strict=True):
        gen = streams.generator("initial_state", site_id)
        pe = float(gen.uniform(*design.initial_exposed_fraction_range))
        pi = float(gen.uniform(*design.initial_infectious_fraction_range))
        ps = 1.0 - (pe + pi + design.initial_recovered_fraction)
        rows.append([int(x) for x in gen.multinomial(pop, [ps, pe, pi, design.initial_recovered_fraction])])
    return np.asarray(rows, dtype=INT)  # (M, 4): S, E, I, R


def _daily_capacity(design: Design, streams: Streams):
    fractions = streams.generator("daily_capacity").uniform(*design.capacity_fraction_range,
                                                           size=design.horizon_days)
    cap = np.rint(fractions * design.total_population).astype(INT)
    for day in range(design.horizon_days):
        if day % 7 not in design.operating_weekdays:
            cap[day] = 0
    return cap


def build_bank(design: Design, split: str, fingerprint: str | None = None) -> Scenarios:
    """All cases of one split, regime-major then case index (legacy order).

    ``fingerprint`` defaults to the design's own fingerprint; pass the registered
    value to rebuild a registered bank whose design record was hashed elsewhere.
    """
    fp = fingerprint or design.fingerprint
    root = Streams(design.master_seed, ("covid_rl", "synthetic_scenario_banks", fp))
    T, M = design.horizon_days, len(design.site_ids)
    beta, xi, raw, W, coupling, init, cap, ids, regimes = [], [], [], [], [], [], [], [], []
    for regime in design.regimes:
        for k in range(design.case_count(split)):
            gseed = root.seed("generation", split, regime, k)
            streams = Streams(gseed, ("synthetic_scenario_factory",))
            b, x, r, c = _regime_inputs(design, regime, streams)
            sums = r.sum(axis=1)
            w = np.divide(r, sums[:, None], out=np.zeros_like(r), where=sums[:, None] > 0.0)
            beta.append(b)
            xi.append(x)
            raw.append(r)
            W.append(w)
            coupling.append(c)
            init.append(_initial_state(design, streams))
            cap.append(_daily_capacity(design, streams))
            ids.append(f"synthetic.{fp}.{split}.{regime}.{k:04d}")
            regimes.append(regime)
    init = np.stack(init)
    B = len(ids)
    pop = np.broadcast_to(np.asarray(design.populations, INT), (B, M)).copy()
    operating = np.array([(d % 7) in design.operating_weekdays for d in range(T)])
    return Scenarios(
        beta=np.stack(beta), xi=np.stack(xi), W=np.stack(W), coupling=np.stack(coupling),
        population=pop, S0=init[:, :, 0], E0=init[:, :, 1], I0=init[:, :, 2], R0=init[:, :, 3],
        capacity=np.stack(cap), kits=np.full(B, design.episode_kit_budget, INT),
        operating=operating, scenario_index=np.arange(B), raw_influence=np.stack(raw),
        meta={"scenario_ids": ids, "regimes": regimes, "design_fingerprint": fp, "split": split,
              # the largest daily capacity the design can draw, known before the season (voa.capacity)
              "capacity_ceiling": float(np.rint(design.capacity_fraction_range[1] * design.total_population))},
    )


def bank_checksums(sc: Scenarios) -> dict:
    """Exact hashes of integer arrays; rounded sums of float paths (which can
    differ in the last bit across platforms' sin/cos)."""
    def h(a):
        return hashlib.sha256(np.ascontiguousarray(a, dtype="<i8").tobytes()).hexdigest()[:16]
    return {
        "initial_state": h(np.stack([sc.S0, sc.E0, sc.I0, sc.R0])),
        "capacity": h(sc.capacity),
        "network_edges": h((sc.raw_influence > 0).astype(INT)),
        "beta_sum": round(float(sc.beta.sum()), 6),
        "xi_sum_e6": round(float(sc.xi.sum()) * 1e6, 6),
        "raw_influence_sum": round(float(sc.raw_influence.sum()), 6),
        "coupling_sum": round(float(sc.coupling.sum()), 9),
    }
