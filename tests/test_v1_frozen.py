"""Compare the installed environments against the frozen trajectories."""

import json
import os
import platform
from importlib.metadata import version
from pathlib import Path

import pytest

import reacher_delivery  # noqa: F401

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "v1_trajectory_hashes.json").read_text())


def _script():
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "scripts" / "v1_trajectory_hashes.py"
    spec = importlib.util.spec_from_file_location("v1_trajectory_hashes", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_fixture_was_written_by_v1_0_0():
    assert FIXTURE["package_version"] == "1.0.0"
    assert len(FIXTURE["digests"]) == 5 * 5 * 2


V2 = json.loads((Path(__file__).parent / "fixtures" / "v2_trajectory_hashes.json").read_text())
assert len(V2["digests"]) == 100
STACK = {
    "machine": platform.machine(),
    "python": platform.python_version(),
    **{name: version(name) for name in ("gymnasium", "mujoco", "numpy")},
}


@pytest.mark.parametrize("key", sorted(FIXTURE["digests"] | V2["digests"]))
def test_frozen_trajectory(key):
    fixture = FIXTURE if key in FIXTURE["digests"] else V2
    if platform.system() != "Linux" or any(fixture[k] != v for k, v in STACK.items()):
        if os.getenv("REACHER_REQUIRE_FROZEN") == "1":
            pytest.fail(f"Expected the frozen Linux stack, got {platform.system()} {STACK}")
        pytest.skip("No frozen fixture for this platform and dependency stack")
    env_id, seed, policy = key.split("|")
    assert _script().episode_digest(env_id, int(seed.split("=")[1]), policy) == fixture["digests"][key]
