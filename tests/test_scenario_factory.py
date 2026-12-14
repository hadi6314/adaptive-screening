"""The ported scenario factory must rebuild the registered study banks."""

import json
from importlib import resources

import numpy as np
import pytest

from voa import NUMPY_VERSION
from voa.scen import registered_bank, registered_design
from voa.scenario_factory import bank_checksums, derive_seed

EXPECTED = json.loads(resources.files("voa").joinpath("data/registered_bank_checksums.json").read_text())
# Other NumPy releases draw some binomial variates differently, which changes a few
# initial states (e.g. one allocation test scenario under NumPy 2.1.3).
VERSION_HINT = (
    "" if np.__version__ == NUMPY_VERSION else
    f" (the registered banks were drawn with numpy {NUMPY_VERSION}; this is numpy {np.__version__}, "
    f"so install numpy=={NUMPY_VERSION} to reproduce them)"
)


def test_registered_design_fingerprints():
    assert registered_design("cadence").fingerprint == "cff7e8ab7262afb4"
    assert registered_design("allocation").fingerprint == "f2bf2da6e01e6550"


@pytest.mark.parametrize("task", ["cadence", "allocation"])
@pytest.mark.parametrize("split", ["training", "validation", "test"])
def test_registered_bank_checksums(task, split):
    got = bank_checksums(registered_bank(task, split))
    exp = EXPECTED[task][split]
    for key in ("initial_state", "capacity", "network_edges"):
        assert got[key] == exp[key], key + VERSION_HINT
    for key in ("beta_sum", "xi_sum_e6", "raw_influence_sum", "coupling_sum"):
        assert got[key] == pytest.approx(exp[key], rel=1e-9, abs=1e-9), key + VERSION_HINT


def test_scenario_ids_and_order():
    sc = registered_bank("allocation", "test")
    ids = sc.meta["scenario_ids"]
    assert ids[0] == "synthetic.f2bf2da6e01e6550.test.independent.0000"
    assert ids[-1] == "synthetic.f2bf2da6e01e6550.test.heterogeneous.0019"
    assert len(ids) == 100


def test_seed_derivation_is_path_sensitive():
    a = derive_seed(1, "x", 1)
    assert a == derive_seed(1, "x", 1)
    assert a != derive_seed(1, "x", 2) != derive_seed(1, "x1")
    assert 0 <= a < 2**128


def test_influence_rows_normalized():
    sc = registered_bank("allocation", "validation")
    sums = sc.W.sum(axis=2)
    nonzero = sc.raw_influence.sum(axis=2) > 0
    assert np.allclose(sums[nonzero], 1.0)
    assert np.all(sums[~nonzero] == 0.0)
