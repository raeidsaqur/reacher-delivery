"""Check the complete release pair before publication."""

import sys
import tarfile
import zipfile
from pathlib import Path

version = sys.argv[1]
root = f"reacher_delivery-{version}"
dist = Path("dist")
wheel = dist / f"{root}-py3-none-any.whl"
sdist = dist / f"{root}.tar.gz"
assert set(dist.glob("*.whl")) | set(dist.glob("*.tar.gz")) == {wheel, sdist}
asset = "reacher_delivery/assets/reacher_delivery.xml"
with zipfile.ZipFile(wheel) as z:
    files = set(z.namelist())
    assert {p.split("/")[0] for p in files} == {"reacher_delivery", root + ".dist-info"}
    assert asset in files
with tarfile.open(sdist) as t:
    names = {p.removeprefix(root + "/") for p in t.getnames()}
    assert {
        "src/" + asset,
        "pyproject.toml",
        "scripts/v1_trajectory_hashes.py",
        "tests/fixtures/v1_trajectory_hashes.json",
        "tests/fixtures/v2_trajectory_hashes.json",
        "NOTICE",
        "LICENSE",
        "README.md",
        "CITATION.cff",
    } <= names
for file in files | names:
    assert not any(
        p.startswith((".dev", ".venv", "DESIGN_", "baselines", "demo", "__pycache__", "..")) for p in Path(file).parts
    ), file
print("Verified", wheel, sdist)
