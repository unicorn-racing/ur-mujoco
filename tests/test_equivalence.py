"""ur-mujoco's car model gives the same trajectories as sim-isaac's numpy model (reference made by tools/make_reference.py)."""
import os

import numpy as np
import pytest

from ur_mujoco.vehicle import SingleTrackModel
from tests.reference_cases import cases, rollout

REF = os.path.join(os.path.dirname(__file__), "data", "reference_sim_isaac.npz")
TOL = 1e-9


@pytest.fixture(scope="module")
def ref():
    return np.load(REF)


@pytest.mark.parametrize("name", list(cases()))
def test_same_as_sim_isaac(ref, name):
    case = cases()[name]
    np.testing.assert_allclose(case["cmd"], ref[f"{name}/cmd"], rtol=1e-14, atol=0)     # the commands did not change (last bit of sin: differs on Windows)
    got = rollout(SingleTrackModel(condition=case["condition"]), case)
    want = ref[f"{name}/states"]
    assert got.shape == want.shape
    assert np.max(np.abs(got - want)) <= TOL


def test_reference_covers_every_case(ref):
    assert sorted(str(n) for n in ref["meta_cases"]) == sorted(cases())
