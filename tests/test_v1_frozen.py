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


def _expected(fixture, key, simd):
    """The recorded digest for this NumPy SIMD level, or None if none was recorded.

    The fixtures were recorded where NumPy dispatches AVX-512 kernels. Without AVX-512 some oracle digests differ in
    floating-point rounding; ``numpy_simd_variants`` records those digests, and every other digest is shared.
    """
    if simd == fixture["numpy_simd"] or simd in fixture.get("numpy_simd_equivalents", ()):
        return fixture["digests"][key]
    variant = fixture["numpy_simd_variants"].get(simd)
    return None if variant is None else variant.get(key, fixture["digests"][key])


def test_simd_selection_preserves_exact_references():
    for fixture in (FIXTURE, V2):
        for key, digest in fixture["digests"].items():
            assert _expected(fixture, key, "X86_V3 X86_V4 AVX512_ICL AVX512_SPR") == digest
            assert _expected(fixture, key, "X86_V3 X86_V4 AVX512_ICL") == digest
            assert _expected(fixture, key, "X86_V3") == fixture["numpy_simd_variants"]["X86_V3"].get(key, digest)
            assert _expected(fixture, key, "unknown") is None


def test_simd_variants_cover_only_oracle_episodes():
    for fixture in (FIXTURE, V2):
        for variant in fixture["numpy_simd_variants"].values():
            assert variant and all(k.endswith("|oracle") and k in fixture["digests"] for k in variant)


@pytest.mark.parametrize("key", sorted(FIXTURE["digests"] | V2["digests"]))
def test_frozen_trajectory(key):
    fixture = FIXTURE if key in FIXTURE["digests"] else V2
    simd = _script().numpy_simd()
    expected = _expected(fixture, key, simd) if platform.system() == "Linux" else None
    if expected is None or any(fixture[k] != v for k, v in STACK.items()):
        if os.getenv("REACHER_REQUIRE_FROZEN") == "1":
            pytest.fail(f"Expected the frozen Linux stack, got {platform.system()} {STACK}, NumPy SIMD {simd!r}")
        pytest.skip("No frozen fixture for this platform, dependency stack and NumPy SIMD level")
    env_id, seed, policy = key.split("|")
    assert _script().episode_digest(env_id, int(seed.split("=")[1]), policy) == expected
